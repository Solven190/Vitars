//! Import a picked title into the library: probe it, decrypt it, write a
//! decrypted-dump tree the boot path mounts. Mirrors the desktop import
//! flow (probe first, refuse add-ons and updates, require the licence for
//! a pkg), with the directory-backed source and sink living here because
//! the desktop ones belong to the desktop shell.

use std::collections::HashSet;
use std::fs;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use vitars_frontend::meta::{AddonMeta, RepatchMeta, UpdateMeta};
use vitars_package::pipeline::{
    DUMP_MAGIC, DUMP_MANIFEST, LEGACY_DUMP_MANIFEST, is_dump_magic,
};
use vitars_package::rif::{decode_zrif, zrif_shape_hint};
use vitars_package::stream::{self, ByteSource, DumpSink};
use vitars_package::{Error, validate_relative_path};

/// Live import state shared with the JNI progress and cancel entries.
pub struct ImportControl {
    active: AtomicBool,
    cancelled: AtomicBool,
    done: AtomicU64,
    total: AtomicU64,
    stage: AtomicU8,
}

impl ImportControl {
    fn new() -> Self {
        Self {
            active: AtomicBool::new(false),
            cancelled: AtomicBool::new(false),
            done: AtomicU64::new(0),
            total: AtomicU64::new(0),
            stage: AtomicU8::new(0),
        }
    }

    fn claim(&self) -> Result<ImportClaim<'_>, String> {
        let claim = self
            .try_claim()
            .ok_or_else(|| "another import is already running".to_string())?;
        self.done.store(0, Ordering::Release);
        self.total.store(0, Ordering::Release);
        self.stage.store(0, Ordering::Release);
        Ok(claim)
    }

    /// The single-flight slot without touching progress: recovery borrows it
    /// so an import cannot start under it, and an import already holding it
    /// is never raced.
    fn try_claim(&self) -> Option<ImportClaim<'_>> {
        self.active
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .ok()
            .map(|_| ImportClaim { control: self })
    }

    fn check(&self) -> Result<(), Error> {
        if self.cancelled.load(Ordering::Acquire) {
            Err(Error::Cancelled)
        } else {
            Ok(())
        }
    }

    fn report(&self, progress: stream::Progress<'_>) -> Result<(), Error> {
        self.done.store(progress.done, Ordering::Release);
        self.total.store(progress.total, Ordering::Release);
        self.stage.store(
            match progress.stage {
                "decrypt" => 2,
                "unwrap" => 3,
                "copy" => 1,
                _ => 0,
            },
            Ordering::Release,
        );
        self.check()
    }
}

struct ImportClaim<'a> {
    control: &'a ImportControl,
}

impl Drop for ImportClaim<'_> {
    fn drop(&mut self) {
        self.control.cancelled.store(false, Ordering::Release);
        self.control.active.store(false, Ordering::Release);
    }
}

/// The process-wide import control.
pub fn control() -> &'static Arc<ImportControl> {
    static CONTROL: OnceLock<Arc<ImportControl>> = OnceLock::new();
    CONTROL.get_or_init(|| Arc::new(ImportControl::new()))
}

/// Ask the running import to stop at its next chunk.
pub fn cancel_import() {
    control().cancelled.store(true, Ordering::Release);
}

/// Clear a cancellation left by a previous import attempt.
pub fn clear_import_cancel() {
    let control = control();
    if !control.active.load(Ordering::Acquire) {
        control.cancelled.store(false, Ordering::Release);
    }
}

/// Stage, bytes done, bytes total and whether an import is active.
pub fn import_progress() -> (&'static str, u64, u64, bool) {
    let control = control();
    (
        match control.stage.load(Ordering::Acquire) {
            1 => "copy",
            2 => "decrypt",
            3 => "unwrap",
            _ => "reading",
        },
        control.done.load(Ordering::Acquire),
        control.total.load(Ordering::Acquire),
        control.active.load(Ordering::Acquire),
    )
}

/// A directory (or a set of files) as a ByteSource, read with `std::fs`.
pub struct DirSource {
    files: Vec<(String, PathBuf)>,
    control: Arc<ImportControl>,
}

impl DirSource {
    /// Every file under `path` (a directory), or the file itself plus any
    /// `work.bin` beside it (a picked `.pkg`, `.zip` or `.vpk`).
    pub fn open(path: &Path) -> std::io::Result<DirSource> {
        let mut files = Vec::new();
        if path.is_dir() {
            walk(path, path, &mut files)?;
        } else {
            let name = path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            files.push((name, path.to_path_buf()));
            if let Some(dir) = path.parent() {
                let w = dir.join("work.bin");
                if w.exists() && !path.ends_with("work.bin") {
                    files.push(("work.bin".to_string(), w));
                }
            }
        }
        Ok(DirSource {
            files,
            control: control().clone(),
        })
    }

    /// A picked `.pkg` and its licence, which goes in as `work.bin`
    /// whatever the file was called.
    pub fn pkg_and_licence(pkg: &Path, work: &Path) -> DirSource {
        let name = pkg
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "game.pkg".into());
        DirSource {
            files: vec![
                (name, pkg.to_path_buf()),
                ("work.bin".to_string(), work.to_path_buf()),
            ],
            control: control().clone(),
        }
    }
}

fn walk(root: &Path, dir: &Path, out: &mut Vec<(String, PathBuf)>) -> std::io::Result<()> {
    for e in fs::read_dir(dir)? {
        let e = e?;
        let p = e.path();
        // Symlinks are never followed.
        if e.file_type()?.is_symlink() {
            continue;
        }
        if p.is_dir() {
            // A folder that was already played carries a compile cache; it is not the game's.
            if dir == root
                && p.file_name()
                    .is_some_and(|n| n == vitars_native::compile_cache::DIR)
            {
                continue;
            }
            walk(root, &p, out)?;
        } else {
            let rel = p
                .strip_prefix(root)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/");
            out.push((rel, p));
        }
    }
    Ok(())
}

impl ByteSource for DirSource {
    fn list(&self) -> Vec<String> {
        self.files.iter().map(|(n, _)| n.clone()).collect()
    }

    fn size(&self, path: &str) -> Option<u64> {
        let p = &self.files.iter().find(|(n, _)| n == path)?.1;
        fs::metadata(p).ok().map(|m| m.len())
    }

    fn read_at(&self, path: &str, off: u64, buf: &mut [u8]) -> Result<usize, Error> {
        self.control.check()?;
        let p = &self
            .files
            .iter()
            .find(|(n, _)| n == path)
            .ok_or_else(|| Error::MissingFile(path.to_string()))?
            .1;
        let mut f = fs::File::open(p).map_err(|e| Error::Io(e.to_string()))?;
        f.seek(SeekFrom::Start(off))
            .map_err(|e| Error::Io(e.to_string()))?;
        let mut got = 0;
        while got < buf.len() {
            let n = f
                .read(&mut buf[got..])
                .map_err(|e| Error::Io(e.to_string()))?;
            if n == 0 {
                break;
            }
            got += n;
        }
        Ok(got)
    }
}

/// A dump tree on disk as a DumpSink. Every path is confined below the root:
/// unsafe, duplicate and case-duplicate paths are refused, symlinked
/// components are never followed, and files are created, never truncated.
pub struct DirSink {
    root: PathBuf,
    cur: Option<(std::io::BufWriter<fs::File>, u64, u64)>,
    seen: HashSet<String>,
    dirs: HashSet<String>,
    control: Arc<ImportControl>,
    since_space_check: u64,
}

impl DirSink {
    pub fn new(root: PathBuf) -> DirSink {
        let root = fs::canonicalize(&root).unwrap_or(root);
        DirSink {
            root,
            cur: None,
            seen: HashSet::new(),
            dirs: HashSet::new(),
            control: control().clone(),
            since_space_check: 0,
        }
    }

    fn confined(&mut self, path: &str) -> Result<PathBuf, Error> {
        validate_relative_path(path)?;
        let lower = path.to_ascii_lowercase();
        if self.seen.contains(&lower) || self.dirs.contains(&lower) {
            return Err(Error::UnsafePath(path.to_string()));
        }
        let parts: Vec<&str> = path.split('/').collect();
        let mut current = self.root.clone();
        for (index, part) in parts.iter().enumerate() {
            let prefix = parts[..=index].join("/").to_ascii_lowercase();
            if index + 1 < parts.len() {
                if self.seen.contains(&prefix) {
                    return Err(Error::UnsafePath(path.to_string()));
                }
                current.push(part);
                match fs::symlink_metadata(&current) {
                    Ok(meta) if meta.file_type().is_symlink() || !meta.is_dir() => {
                        return Err(Error::UnsafePath(path.to_string()));
                    }
                    Ok(_) => {}
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                        fs::create_dir(&current).map_err(|e| Error::Io(e.to_string()))?;
                    }
                    Err(e) => return Err(Error::Io(e.to_string())),
                }
                self.dirs.insert(prefix);
            } else {
                current.push(part);
            }
        }
        if fs::symlink_metadata(&current).is_ok() {
            return Err(Error::UnsafePath(path.to_string()));
        }
        self.seen.insert(lower);
        Ok(current)
    }
}

impl DumpSink for DirSink {
    fn begin(&mut self, path: &str, size: u64) -> Result<(), Error> {
        self.control.check()?;
        if self.cur.is_some() {
            self.finish()?;
        }
        let p = self.confined(path)?;
        let mut options = fs::OpenOptions::new();
        options.write(true).create_new(true);
        let f = options
            .open(&p)
            .map_err(|e| Error::Io(format!("{}: {e}", p.display())))?;
        reserve_file(&f, size)?;
        self.cur = Some((std::io::BufWriter::new(f), size, 0));
        Ok(())
    }

    fn write(&mut self, bytes: &[u8]) -> Result<(), Error> {
        self.control.check()?;
        let (writer, size, written) = self
            .cur
            .as_mut()
            .ok_or_else(|| Error::Io("write before begin".into()))?;
        if written.saturating_add(bytes.len() as u64) > *size {
            return Err(Error::Io("import wrote more than the declared size".into()));
        }
        writer
            .write_all(bytes)
            .map_err(|e| Error::Io(e.to_string()))?;
        *written += bytes.len() as u64;
        self.since_space_check += bytes.len() as u64;
        if self.since_space_check >= 32 << 20 {
            self.since_space_check = 0;
            ensure_space(&self.root, 16 << 20)?;
        }
        Ok(())
    }

    fn finish(&mut self) -> Result<(), Error> {
        self.control.check()?;
        let (mut writer, size, written) = self
            .cur
            .take()
            .ok_or_else(|| Error::Io("finish before begin".into()))?;
        if written != size {
            return Err(Error::Io(format!(
                "import wrote {written} of {size} declared bytes"
            )));
        }
        writer.flush().map_err(|e| Error::Io(e.to_string()))?;
        writer
            .get_ref()
            .sync_data()
            .map_err(|e| Error::Io(e.to_string()))
    }
}

#[cfg(any(target_os = "android", target_os = "linux"))]
fn reserve_file(file: &fs::File, size: u64) -> Result<(), Error> {
    use std::os::unix::io::AsRawFd;
    if size == 0 {
        return Ok(());
    }
    let result = unsafe { libc::fallocate(file.as_raw_fd(), 0, 0, size as libc::off_t) };
    if result != 0 {
        let error = std::io::Error::last_os_error();
        if error.kind() == std::io::ErrorKind::StorageFull {
            return Err(Error::Io(format!(
                "not enough free space for import: {error}"
            )));
        }
    }
    Ok(())
}

#[cfg(not(any(target_os = "android", target_os = "linux")))]
fn reserve_file(_file: &fs::File, _size: u64) -> Result<(), Error> {
    Ok(())
}

/// Free bytes available to this app on the filesystem holding `path`.
#[cfg(unix)]
fn available_bytes(path: &Path) -> Option<u64> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    let path = CString::new(path.as_os_str().as_bytes()).ok()?;
    let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statvfs(path.as_ptr(), &mut stat) } != 0 {
        return None;
    }
    Some((stat.f_bavail as u128 * stat.f_frsize as u128).min(u64::MAX as u128) as u64)
}

#[cfg(not(unix))]
fn available_bytes(_path: &Path) -> Option<u64> {
    None
}

fn ensure_space(path: &Path, required: u64) -> Result<(), Error> {
    if let Some(available) = available_bytes(path)
        && available < required
    {
        return Err(Error::Io(format!(
            "not enough free space for import: need {required} bytes, {available} available"
        )));
    }
    Ok(())
}

fn remove_path(path: &Path) -> std::io::Result<()> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.is_dir() && !meta.file_type().is_symlink() => fs::remove_dir_all(path),
        Ok(_) => fs::remove_file(path),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
    }
}

fn sync_dir(path: &Path) {
    if let Ok(dir) = fs::File::open(path) {
        let _ = dir.sync_all();
    }
}

/// Recover a swap interrupted by process death and clear orphan staging.
/// Runs under the single-flight import claim.
fn recover_library(library_root: &Path) {
    let Ok(entries) = fs::read_dir(library_root) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some(rest) = name.strip_prefix('.') else {
            continue;
        };
        if let Some(id) = rest.strip_suffix(".importing") {
            if !id.is_empty() {
                let _ = remove_path(&entry.path());
            }
        } else if let Some(id) = rest.strip_suffix(".old") {
            if id.is_empty() {
                continue;
            }
            let title = library_root.join(id);
            if !title.exists()
                && (entry.path().join(DUMP_MANIFEST).exists()
                    || entry.path().join(LEGACY_DUMP_MANIFEST).exists())
                && fs::rename(entry.path(), &title).is_ok()
            {
                sync_dir(library_root);
                continue;
            }
            if title.exists() {
                let _ = remove_path(&entry.path());
            }
        }
    }
}

/// Recover content swaps below each parent, unless an import is running:
/// its staging and swap folders are live work, not orphans. Skipped
/// recovery is not lost; the next boot or content import runs it once the
/// slot is free. Returns whether recovery ran.
pub(crate) fn recover_parents_if_idle(parents: &[(&Path, &str)]) -> bool {
    recover_parents_if_idle_with(control(), parents)
}

fn recover_parents_if_idle_with(control: &ImportControl, parents: &[(&Path, &str)]) -> bool {
    let Some(_claim) = control.try_claim() else {
        return false;
    };
    for (parent, marker) in parents {
        recover_parent(parent, marker);
    }
    true
}

/// Recover any content swap below `parent`. The caller holds the import
/// claim, or recovery would race the import that does.
fn recover_parent(parent: &Path, marker: &str) {
    let Ok(entries) = fs::read_dir(parent) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some(rest) = name.strip_prefix('.') else {
            continue;
        };
        if let Some(id) = rest.strip_suffix(".importing") {
            if !id.is_empty() {
                let _ = remove_path(&entry.path());
            }
        } else if let Some(id) = rest.strip_suffix(".old") {
            if id.is_empty() {
                continue;
            }
            let dest = parent.join(id);
            if !dest.exists()
                && entry.path().join(marker).exists()
                && fs::rename(entry.path(), &dest).is_ok()
            {
                sync_dir(parent);
                continue;
            }
            if dest.exists() {
                let _ = remove_path(&entry.path());
            }
        }
    }
}

fn valid_title_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn confined_dir(root: &Path, parts: &[&str]) -> Result<PathBuf, String> {
    fs::create_dir_all(root).map_err(|e| e.to_string())?;
    if fs::symlink_metadata(root)
        .map_err(|e| e.to_string())?
        .file_type()
        .is_symlink()
    {
        return Err("content folder is a symlink".into());
    }
    let mut dir = root.to_path_buf();
    for part in parts {
        if part.is_empty() || part.contains(['/', '\\', '\0']) || *part == "." || *part == ".." {
            return Err("invalid content path".into());
        }
        dir.push(part);
        match fs::symlink_metadata(&dir) {
            Ok(meta) if meta.file_type().is_symlink() || !meta.is_dir() => {
                return Err("content folder is not a plain directory".into());
            }
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                fs::create_dir(&dir).map_err(|e| e.to_string())?;
            }
            Err(e) => return Err(e.to_string()),
        }
    }
    Ok(dir)
}

fn swap_in(parent: &Path, name: &str, tmp: &Path) -> Result<PathBuf, String> {
    let dir = parent.join(name);
    let old = parent.join(format!(".{name}.old"));
    if let Err(e) = remove_path(&old) {
        let _ = remove_path(tmp);
        return Err(e.to_string());
    }
    let had_old = dir.exists();
    if had_old && let Err(e) = fs::rename(&dir, &old) {
        let _ = remove_path(tmp);
        return Err(e.to_string());
    }
    sync_dir(parent);
    if let Err(e) = fs::rename(tmp, &dir) {
        if had_old {
            let _ = fs::rename(&old, &dir);
            sync_dir(parent);
        }
        let _ = remove_path(tmp);
        return Err(e.to_string());
    }
    sync_dir(parent);
    if let Err(e) = remove_path(&old) {
        tracing::warn!(target: "vitars::android", "old content cleanup: {e}");
    }
    Ok(dir)
}

fn write_record(path: &Path, text: &str) -> Result<(), String> {
    use std::io::Write;
    let mut file = fs::File::create(path).map_err(|e| e.to_string())?;
    file.write_all(text.as_bytes()).map_err(|e| e.to_string())?;
    file.sync_all().map_err(|e| e.to_string())
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// What an import filed into the library.
pub struct Imported {
    pub title_id: String,
    pub title: String,
    pub app_version: String,
    pub bytes: u64,
}

/// Resolve a picked licence to a binary `work.bin` path.
fn licence_path(work: &Path) -> Result<PathBuf, String> {
    let metadata = fs::metadata(work).map_err(|e| e.to_string())?;
    let forced_text = work.file_name().is_some_and(|n| n == "zrif.txt");
    let text_file = forced_text
        || work
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("txt"));
    if metadata.len() > 8192 {
        if text_file {
            return Err("invalid zRIF licence".into());
        }
        return Ok(work.to_path_buf());
    }
    let bytes = fs::read(work).map_err(|e| e.to_string())?;
    let text = licence_text(&bytes);
    let Some(text) = text else {
        if forced_text {
            return Err("invalid zRIF licence".into());
        }
        return Ok(work.to_path_buf());
    };
    let decoded = decode_zrif(&text).map_err(|_| match zrif_shape_hint(&text) {
        Some(hint) => format!("invalid zRIF licence: {hint}"),
        None => "invalid zRIF licence".to_string(),
    })?;
    let decoded_path = work.with_extension("zrif-decoded.bin");
    fs::write(&decoded_path, decoded).map_err(|e| e.to_string())?;
    Ok(decoded_path)
}

fn licence_text(bytes: &[u8]) -> Option<String> {
    let bytes = bytes.strip_prefix(&[0xef, 0xbb, 0xbf]).unwrap_or(bytes);
    if let Some(rest) = bytes.strip_prefix(&[0xff, 0xfe]) {
        return utf16_text(rest, true);
    }
    if let Some(rest) = bytes.strip_prefix(&[0xfe, 0xff]) {
        return utf16_text(rest, false);
    }
    if bytes.is_empty() {
        return None;
    }
    let text = std::str::from_utf8(bytes).ok()?;
    if !text
        .chars()
        .all(|c| c.is_ascii_graphic() || c.is_whitespace() || matches!(c, '\u{200b}' | '\u{feff}'))
    {
        return None;
    }
    Some(text.to_owned())
}

fn utf16_text(bytes: &[u8], little_endian: bool) -> Option<String> {
    if bytes.is_empty() || !bytes.len().is_multiple_of(2) {
        return None;
    }
    let units: Vec<u16> = bytes
        .chunks_exact(2)
        .map(|pair| {
            if little_endian {
                u16::from_le_bytes([pair[0], pair[1]])
            } else {
                u16::from_be_bytes([pair[0], pair[1]])
            }
        })
        .collect();
    String::from_utf16(&units).ok()
}

/// Import `source` (a picked folder, `.pkg`, `.zip` or `.vpk`) into
/// `library_root/<titleId>/`, writing the cover art beside the dump tree.
/// `work_bin` is the licence for a `.pkg`, `None` otherwise.
pub fn run_import(
    source: &Path,
    work_bin: Option<&Path>,
    library_root: &Path,
) -> Result<Imported, String> {
    let control = control().clone();
    let _claim = control.claim()?;
    fs::create_dir_all(library_root).map_err(|e| e.to_string())?;
    recover_library(library_root);
    let licence = work_bin.map(licence_path).transpose()?;
    let src = match licence.as_deref() {
        Some(work) => DirSource::pkg_and_licence(source, work),
        None => DirSource::open(source).map_err(|e| e.to_string())?,
    };
    let src: Rc<dyn ByteSource> = Rc::new(src);
    control.check().map_err(|e| e.to_string())?;
    let p = stream::probe(src.clone()).map_err(|e| e.to_string())?;
    control.check().map_err(|e| e.to_string())?;
    control.total.store(p.bytes, Ordering::Release);
    let id = p
        .title_id
        .clone()
        .ok_or("no param.sfo, so no title id to file this under")?;
    if id.is_empty()
        || id.len() > 64
        || !id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err("invalid title id".into());
    }
    // Filed under its title's id, an add-on or an update would replace the game itself.
    if let Some(why) = p.refused_as_title() {
        return Err(why);
    }
    if p.missing_work_bin {
        return Err("this pkg has no licence and none was found beside it".into());
    }
    let required = p
        .output_bytes
        .saturating_add(p.output_bytes / 20)
        .saturating_add(16 << 20);
    ensure_space(library_root, required).map_err(|e| e.to_string())?;
    let dir = library_root.join(&id);
    let tmp = library_root.join(format!(".{id}.importing"));
    let old = library_root.join(format!(".{id}.old"));
    remove_path(&tmp).map_err(|e| e.to_string())?;
    fs::create_dir(&tmp).map_err(|e| e.to_string())?;
    let result = (|| -> Result<(), String> {
        let mut sink = DirSink::new(tmp.clone());
        let report_control = control.clone();
        let mut report = move |progress: stream::Progress<'_>| report_control.report(progress);
        stream::import(src, &mut sink, &mut report).map_err(|e| e.to_string())?;
        control.check().map_err(|e| e.to_string())?;
        if let Some(bytes) = &p.icon0 {
            fs::write(tmp.join("icon0.png"), bytes).map_err(|e| e.to_string())?;
        }
        if let Some(bytes) = &p.pic0 {
            fs::write(tmp.join("pic0.png"), bytes).map_err(|e| e.to_string())?;
        }
        verify_dump(&tmp)?;
        control.check().map_err(|e| e.to_string())?;
        sync_dir(&tmp);
        Ok(())
    })();
    if let Err(message) = result {
        let _ = remove_path(&tmp);
        return Err(message);
    }
    // Swap the verified tree in, keeping the old one until the new one is in place.
    if let Err(e) = remove_path(&old) {
        let _ = remove_path(&tmp);
        return Err(e.to_string());
    }
    let had_old = dir.exists();
    if had_old && let Err(e) = fs::rename(&dir, &old) {
        let _ = remove_path(&tmp);
        return Err(e.to_string());
    }
    sync_dir(library_root);
    if let Err(e) = fs::rename(&tmp, &dir) {
        if had_old {
            let _ = fs::rename(&old, &dir);
            sync_dir(library_root);
        }
        let _ = remove_path(&tmp);
        return Err(e.to_string());
    }
    sync_dir(library_root);
    if let Err(e) = remove_path(&old) {
        tracing::warn!(target: "vitars::android", "old import cleanup: {e}");
    }
    if let Some(files_root) = library_root.parent()
        && let Ok(text) = fs::read_to_string(files_root.join("patch").join(&id).join("update.json"))
        && let Ok(old) = serde_json::from_str::<UpdateMeta>(&text)
        && let (Some(base), Some(patch)) = (
            version_key(p.app_version.as_deref().unwrap_or_default()),
            version_key(&old.version),
        )
        && patch <= base
    {
        let _ = remove_path(&files_root.join("patch").join(&id));
    }
    control.done.store(p.bytes, Ordering::Release);
    Ok(Imported {
        title_id: id,
        title: p
            .title
            .clone()
            .unwrap_or_else(|| p.title_id.clone().unwrap_or_default()),
        app_version: p.app_version.clone().unwrap_or_default(),
        bytes: p.bytes,
    })
}

/// Re-read the written dump and require the boot's entry point to be there:
/// a manifest with the right magic naming `eboot.bin`, a non-empty
/// `modules/eboot.bin`, a `param.sfo`, and a non-empty file for every
/// `module=` line. A tree without those boots nowhere, so it is not
/// a successful import.
fn verify_dump(dir: &Path) -> Result<(), String> {
    let manifest =
        fs::read_to_string(dir.join(DUMP_MANIFEST))
            .or_else(|_| fs::read_to_string(dir.join(LEGACY_DUMP_MANIFEST)))
            .map_err(|e| format!("no manifest: {e}"))?;
    if !is_dump_magic(manifest.lines().next()) {
        return Err("manifest has the wrong magic".to_string());
    }
    if !manifest.lines().any(|line| line == "module=eboot.bin") {
        return Err("manifest names no eboot.bin module".to_string());
    }
    for line in manifest.lines() {
        let Some(m) = line
            .strip_prefix("module=")
            .or_else(|| line.strip_prefix("exec="))
        else {
            continue;
        };
        validate_relative_path(m).map_err(|e| e.to_string())?;
        let path = dir.join("modules").join(m);
        match fs::metadata(&path) {
            Ok(meta) if meta.len() > 0 => {}
            Ok(_) => return Err(format!("module {m} is empty")),
            Err(e) => return Err(format!("no module {m}: {e}")),
        }
    }
    // An imported title stores param.sfo under files/, a raw dump at the root.
    let sfo = [
        dir.join("sce_sys/param.sfo"),
        dir.join("files/sce_sys/param.sfo"),
    ]
    .into_iter()
    .find(|p| p.exists());
    match sfo.and_then(|p| fs::metadata(p).ok()) {
        Some(meta) if meta.len() > 0 => Ok(()),
        Some(_) => Err("param.sfo is empty".to_string()),
        None => Err("no param.sfo".to_string()),
    }
}

fn verify_content_dump(dir: &Path, expected_cid: &str) -> Result<(), String> {
    let manifest =
        fs::read_to_string(dir.join(DUMP_MANIFEST))
            .or_else(|_| fs::read_to_string(dir.join(LEGACY_DUMP_MANIFEST)))
            .map_err(|e| format!("no manifest: {e}"))?;
    if !is_dump_magic(manifest.lines().next()) {
        return Err("manifest has the wrong magic".into());
    }
    let cids: Vec<&str> = manifest
        .lines()
        .filter_map(|line| line.strip_prefix("content_id="))
        .collect();
    if cids.len() != 1 || cids[0] != expected_cid {
        return Err("manifest content id does not match the package".into());
    }
    for line in manifest.lines() {
        let Some(m) = line
            .strip_prefix("module=")
            .or_else(|| line.strip_prefix("exec="))
        else {
            continue;
        };
        validate_relative_path(m).map_err(|e| e.to_string())?;
        match fs::metadata(dir.join("modules").join(m)) {
            Ok(meta) if meta.len() > 0 => {}
            _ => return Err(format!("module {m} is missing or empty")),
        }
    }
    match fs::metadata(dir.join("files/sce_sys/param.sfo")) {
        Ok(meta) if meta.len() > 0 => Ok(()),
        _ => Err("no param.sfo".into()),
    }
}

fn version_key(version: &str) -> Option<Vec<u64>> {
    let parts: Vec<&str> = version.trim().trim_start_matches('v').split('.').collect();
    if parts.is_empty()
        || parts
            .iter()
            .any(|p| p.is_empty() || !p.bytes().all(|b| b.is_ascii_digit()))
    {
        return None;
    }
    parts.iter().map(|p| p.parse().ok()).collect()
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ContentKind {
    Addon,
    Update,
    Repatch,
}

/// Import add-on, update or rePatch content for an installed title.
pub fn run_content_import(
    source: &Path,
    work_bin: Option<&Path>,
    files_root: &Path,
    title_id: &str,
    kind: ContentKind,
    source_name: &str,
) -> Result<Imported, String> {
    if !valid_title_id(title_id) {
        return Err("invalid title id".into());
    }
    let control = control().clone();
    let _claim = control.claim()?;
    let (parent, marker) = match kind {
        ContentKind::Addon => (
            confined_dir(files_root, &["addons", title_id])?,
            "addon.json",
        ),
        ContentKind::Update => (confined_dir(files_root, &["patch"])?, "update.json"),
        ContentKind::Repatch => (confined_dir(files_root, &["repatch"])?, "repatch.json"),
    };
    recover_parent(&parent, marker);
    let licence = work_bin.map(licence_path).transpose()?;
    let src = match licence.as_deref() {
        Some(work) => DirSource::pkg_and_licence(source, work),
        None => DirSource::open(source).map_err(|e| e.to_string())?,
    };
    let src: Rc<dyn ByteSource> = Rc::new(src);
    control.check().map_err(|e| e.to_string())?;

    if kind == ContentKind::Repatch {
        let game_dir = files_root.join("library").join(title_id);
        let top: Vec<String> = fs::read_dir(game_dir.join("files"))
            .map(|rd| {
                rd.flatten()
                    .map(|e| e.file_name().to_string_lossy().into_owned())
                    .collect()
            })
            .unwrap_or_default();
        let addons: Vec<String> = fs::read_dir(files_root.join("addons").join(title_id))
            .map(|rd| {
                rd.flatten()
                    .map(|e| e.file_name().to_string_lossy().into_owned())
                    .collect()
            })
            .unwrap_or_default();
        let game = vitars_package::repatch::GameIndex::new(
            top.iter().map(String::as_str),
            addons.iter().map(String::as_str),
        );
        let tmp = parent.join(format!(".{title_id}.importing"));
        remove_path(&tmp).map_err(|e| e.to_string())?;
        fs::create_dir(&tmp).map_err(|e| e.to_string())?;
        let result = (|| -> Result<Imported, String> {
            let mut sink = DirSink::new(tmp.clone());
            let report_control = control.clone();
            let mut report = move |progress: stream::Progress<'_>| report_control.report(progress);
            let got = vitars_package::repatch::import(
                src,
                title_id,
                false,
                &game,
                &mut sink,
                &mut report,
            )?;
            control.check().map_err(|e| e.to_string())?;
            let meta = RepatchMeta {
                title_id: title_id.to_string(),
                source: source_name.to_string(),
                bytes: got.bytes,
                files: got.files,
                code: got.code,
                addcont: got.addcont,
                app_files: got.app_files,
                inferred: got.inferred,
                code_hash: got.code_hash,
                imported_at: now_ms(),
                disabled: false,
            };
            write_record(
                &tmp.join(vitars_package::repatch::RECORD),
                &serde_json::to_string_pretty(&meta).map_err(|e| e.to_string())?,
            )?;
            sync_dir(&tmp);
            Ok(Imported {
                title_id: title_id.to_string(),
                title: source_name.to_string(),
                app_version: String::new(),
                bytes: got.bytes,
            })
        })();
        let imported = match result {
            Ok(v) => v,
            Err(e) => {
                let _ = remove_path(&tmp);
                return Err(e);
            }
        };
        swap_in(&parent, title_id, &tmp)?;
        return Ok(imported);
    }

    let p = stream::probe(src.clone()).map_err(|e| e.to_string())?;
    control.check().map_err(|e| e.to_string())?;
    control.total.store(p.bytes, Ordering::Release);
    let owner = p.title_id.clone().unwrap_or_default();
    if owner != title_id {
        return Err(format!("this content belongs to {owner}, not {title_id}"));
    }
    if p.content_id.as_deref().unwrap_or_default().is_empty() {
        return Err("this content has no content id".into());
    }
    if let Some(cid) = p.content_id.as_deref()
        && vitars_package::addcont::title_id(cid) != Some(title_id)
    {
        return Err(format!(
            "this content belongs to another title, not {title_id}"
        ));
    }
    let name = match kind {
        ContentKind::Addon => {
            if !p.is_addcont() {
                return Err(
                    "this is not an add-on (its param.sfo does not say CATEGORY ac)".into(),
                );
            }
            let cid = p.content_id.clone().unwrap_or_default();
            vitars_package::addcont::dir_name(&cid)
                .ok_or_else(|| format!("content id {cid:?} names no add-on directory"))?
                .to_string()
        }
        ContentKind::Update => {
            if !p.is_update() {
                return Err(
                    "this is not a game update (its param.sfo does not say CATEGORY gp)".into(),
                );
            }
            if version_key(p.app_version.as_deref().unwrap_or_default()).is_none() {
                return Err("this update has no readable version".into());
            }
            if let Ok(text) =
                fs::read_to_string(files_root.join("library").join(title_id).join("meta.json"))
                && let Ok(base) = serde_json::from_str::<serde_json::Value>(&text)
                && let (Some(new), Some(base_key)) = (
                    version_key(p.app_version.as_deref().unwrap_or_default()),
                    version_key(
                        base.get("appVersion")
                            .and_then(|v| v.as_str())
                            .unwrap_or_default(),
                    ),
                )
                && new <= base_key
            {
                return Err("this update is not newer than the installed game".into());
            }
            if let Ok(text) = fs::read_to_string(parent.join(title_id).join("update.json"))
                && let Ok(old) = serde_json::from_str::<UpdateMeta>(&text)
                && let (Some(new), Some(old_key)) = (
                    version_key(p.app_version.as_deref().unwrap_or_default()),
                    version_key(&old.version),
                )
                && new < old_key
            {
                return Err(format!(
                    "this update is older than the installed update ({})",
                    old.version
                ));
            }
            title_id.to_string()
        }
        ContentKind::Repatch => unreachable!(),
    };
    if p.missing_work_bin {
        return Err("this pkg has no licence and none was found beside it".into());
    }
    let required = p
        .output_bytes
        .saturating_add(p.output_bytes / 20)
        .saturating_add(16 << 20);
    ensure_space(&parent, required).map_err(|e| e.to_string())?;
    let tmp = parent.join(format!(".{name}.importing"));
    remove_path(&tmp).map_err(|e| e.to_string())?;
    fs::create_dir(&tmp).map_err(|e| e.to_string())?;
    let result = (|| -> Result<Imported, String> {
        let mut sink = DirSink::new(tmp.clone());
        let report_control = control.clone();
        let mut report = move |progress: stream::Progress<'_>| report_control.report(progress);
        let imported_id = stream::import(src, &mut sink, &mut report).map_err(|e| e.to_string())?;
        let content_id = if imported_id.is_empty() {
            p.content_id.clone().unwrap_or_default()
        } else {
            imported_id
        };
        control.check().map_err(|e| e.to_string())?;
        if !content_id.is_empty() && content_id != p.content_id.clone().unwrap_or_default() {
            return Err("content id changed during import".into());
        }
        verify_content_dump(&tmp, &p.content_id.clone().unwrap_or_default())?;
        let title = p.title.clone().unwrap_or_else(|| name.clone());
        let version = p.app_version.clone().unwrap_or_default();
        match kind {
            ContentKind::Addon => {
                let meta = AddonMeta {
                    title_id: title_id.to_string(),
                    dir: name.clone(),
                    content_id,
                    title: title.clone(),
                    version: version.clone(),
                    source_kind: p.kind.to_string(),
                    bytes: p.bytes,
                    files: p.files as u32,
                    imported_at: now_ms(),
                    disabled: false,
                };
                write_record(
                    &tmp.join("addon.json"),
                    &serde_json::to_string_pretty(&meta).map_err(|e| e.to_string())?,
                )?;
            }
            ContentKind::Update => {
                let mut code = Vec::new();
                if let Ok(manifest) = fs::read_to_string(tmp.join(DUMP_MANIFEST))
                    .or_else(|_| fs::read_to_string(tmp.join(LEGACY_DUMP_MANIFEST)))
                {
                    for line in manifest.lines() {
                        if let Some(m) = line
                            .strip_prefix("module=")
                            .or_else(|| line.strip_prefix("exec="))
                        {
                            let bytes =
                                fs::read(tmp.join("modules").join(m)).map_err(|e| e.to_string())?;
                            code.push((m.to_string(), bytes));
                        }
                    }
                }
                let code_hash = if code.is_empty() {
                    String::new()
                } else {
                    vitars_package::repatch::code_hash(
                        code.iter().map(|(p, b)| (p.as_str(), b.as_slice())),
                    )
                };
                let meta = UpdateMeta {
                    title_id: title_id.to_string(),
                    content_id,
                    title: title.clone(),
                    version: version.clone(),
                    source_kind: p.kind.to_string(),
                    bytes: p.bytes,
                    files: p.files as u32,
                    code_hash,
                    imported_at: now_ms(),
                    disabled: false,
                };
                write_record(
                    &tmp.join("update.json"),
                    &serde_json::to_string_pretty(&meta).map_err(|e| e.to_string())?,
                )?;
            }
            ContentKind::Repatch => unreachable!(),
        }
        sync_dir(&tmp);
        Ok(Imported {
            title_id: title_id.to_string(),
            title,
            app_version: version,
            bytes: p.bytes,
        })
    })();
    let imported = match result {
        Ok(v) => v,
        Err(e) => {
            let _ = remove_path(&tmp);
            return Err(e);
        }
    };
    swap_in(&parent, &name, &tmp)?;
    control.done.store(p.bytes, Ordering::Release);
    Ok(imported)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "vitars-import-{name}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn sink_confines_paths_and_rejects_duplicates() {
        let root = temp_dir("sink");
        let mut sink = DirSink::new(root.clone());
        for path in [
            "../outside",
            "/outside",
            "a/../../outside",
            "a//b",
            "a/./b",
            "a\\b",
        ] {
            assert!(sink.begin(path, 0).is_err(), "{path}");
        }
        sink.begin("Data/File.bin", 3).unwrap();
        sink.write(b"abc").unwrap();
        sink.finish().unwrap();
        assert!(sink.begin("data/file.bin", 0).is_err());
        assert!(sink.begin("Data", 0).is_err());
        assert_eq!(fs::read(root.join("Data/File.bin")).unwrap(), b"abc");
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn sink_never_follows_a_symlinked_parent() {
        let root = temp_dir("symlink");
        let outside = temp_dir("outside");
        std::os::unix::fs::symlink(&outside, root.join("link")).unwrap();
        let mut sink = DirSink::new(root.clone());
        assert!(sink.begin("link/evil", 0).is_err());
        assert!(!outside.join("evil").exists());
        let _ = fs::remove_dir_all(root);
        let _ = fs::remove_dir_all(outside);
    }

    #[test]
    fn recovery_restores_old_and_clears_staging() {
        let root = temp_dir("recover");
        let old = root.join(".ABCD12345.old");
        fs::create_dir_all(&old).unwrap();
        fs::write(old.join(DUMP_MANIFEST), DUMP_MAGIC).unwrap();
        fs::create_dir_all(root.join(".ABCD12345.importing")).unwrap();
        recover_library(&root);
        assert!(root.join("ABCD12345").join(DUMP_MANIFEST).exists());
        assert!(!root.join(".ABCD12345.importing").exists());
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn failed_import_preserves_the_installed_copy() {
        let root = temp_dir("preserve");
        let library = root.join("library");
        let title = library.join("ABCD12345");
        fs::create_dir_all(&title).unwrap();
        fs::write(title.join("keep.bin"), b"old").unwrap();
        let source = root.join("broken.zip");
        fs::write(&source, b"not a zip").unwrap();
        assert!(run_import(&source, None, &library).is_err());
        assert_eq!(fs::read(title.join("keep.bin")).unwrap(), b"old");
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn control_reports_progress_and_cancellation() {
        let control = ImportControl::new();
        let claim = control.claim().unwrap();
        assert!(control.claim().is_err());
        control
            .report(stream::Progress {
                stage: "copy",
                file: "a.bin",
                done: 4,
                total: 10,
            })
            .unwrap();
        assert_eq!(control.done.load(Ordering::Acquire), 4);
        control.cancelled.store(true, Ordering::Release);
        assert!(matches!(control.check(), Err(Error::Cancelled)));
        drop(claim);
        assert!(control.claim().is_ok());
    }

    #[test]
    fn space_check_names_the_shortfall() {
        let root = temp_dir("space");
        assert!(available_bytes(&root).is_some_and(|bytes| bytes > 0));
        let error = ensure_space(&root, u64::MAX).unwrap_err().to_string();
        assert!(error.contains("not enough free space"), "{error}");
        let _ = fs::remove_dir_all(root);
    }
    #[test]
    fn content_recovery_and_version_order() {
        let root = temp_dir("content-recover");
        let old = root.join(".ABCD12345.old");
        fs::create_dir_all(&old).unwrap();
        fs::write(old.join("update.json"), "{}").unwrap();
        fs::create_dir_all(root.join(".ABCD12345.importing")).unwrap();
        recover_parent(&root, "update.json");
        assert!(root.join("ABCD12345/update.json").exists());
        assert!(!root.join(".ABCD12345.importing").exists());
        assert!(version_key("01.10") > version_key("01.02"));
        assert!(version_key("1.0-beta").is_none());
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn recovery_skips_a_running_import_then_runs_when_idle() {
        let root = temp_dir("recover-race");
        let old = root.join(".ABCD12345.old");
        fs::create_dir_all(&old).unwrap();
        fs::write(old.join("update.json"), "{}").unwrap();
        fs::create_dir_all(root.join(".ABCD12345.importing")).unwrap();

        let control = ImportControl::new();
        let claim = control.claim().unwrap();
        assert!(!recover_parents_if_idle_with(
            &control,
            &[(&root, "update.json")]
        ));
        assert!(
            root.join(".ABCD12345.importing").exists(),
            "staging untouched"
        );
        assert!(old.exists(), "swap folder untouched");
        assert!(!root.join("ABCD12345").exists());
        drop(claim);

        assert!(recover_parents_if_idle_with(
            &control,
            &[(&root, "update.json")]
        ));
        assert!(root.join("ABCD12345/update.json").exists());
        assert!(!root.join(".ABCD12345.importing").exists());
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn failed_content_import_preserves_installed_copy() {
        let root = temp_dir("content-preserve");
        let installed = root.join("patch/ABCD12345");
        fs::create_dir_all(&installed).unwrap();
        fs::write(installed.join("keep.bin"), b"old").unwrap();
        fs::write(installed.join("update.json"), "{}").unwrap();
        let source = root.join("broken.zip");
        fs::write(&source, b"not a zip").unwrap();
        assert!(
            run_content_import(
                &source,
                None,
                &root,
                "ABCD12345",
                ContentKind::Update,
                "broken.zip"
            )
            .is_err()
        );
        assert_eq!(fs::read(installed.join("keep.bin")).unwrap(), b"old");
        let _ = fs::remove_dir_all(root);
    }
}
