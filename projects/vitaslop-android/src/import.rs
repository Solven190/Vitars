//! Import a picked title into the library: probe it, decrypt it, write a
//! decrypted-dump tree the boot path mounts. Mirrors the desktop import
//! flow (probe first, refuse add-ons and updates, require the licence for
//! a pkg), with the directory-backed source and sink living here because
//! the desktop ones belong to the desktop shell.

use std::fs;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::rc::Rc;

use vitaslop_ingest::Error;
use vitaslop_ingest::pipeline::{DUMP_MAGIC, DUMP_MANIFEST};
use vitaslop_ingest::rif::decode_zrif;
use vitaslop_ingest::stream::{self, ByteSource, DumpSink};

/// A directory (or a set of files) as a ByteSource, read with `std::fs`.
pub struct DirSource {
    files: Vec<(String, PathBuf)>,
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
        Ok(DirSource { files })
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
                    .is_some_and(|n| n == vitaslop_native::compile_cache::DIR)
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

/// A dump tree on disk as a DumpSink.
pub struct DirSink {
    root: PathBuf,
    cur: Option<std::io::BufWriter<fs::File>>,
}

impl DirSink {
    pub fn new(root: PathBuf) -> DirSink {
        DirSink { root, cur: None }
    }
}

impl DumpSink for DirSink {
    fn begin(&mut self, path: &str, _size: u64) -> Result<(), Error> {
        if self.cur.is_some() {
            self.finish()?;
        }
        let p = self.root.join(path);
        if let Some(d) = p.parent() {
            fs::create_dir_all(d).map_err(|e| Error::Io(e.to_string()))?;
        }
        let f = fs::File::create(&p).map_err(|e| Error::Io(format!("{}: {e}", p.display())))?;
        self.cur = Some(std::io::BufWriter::new(f));
        Ok(())
    }

    fn write(&mut self, bytes: &[u8]) -> Result<(), Error> {
        self.cur
            .as_mut()
            .ok_or_else(|| Error::Io("write before begin".into()))?
            .write_all(bytes)
            .map_err(|e| Error::Io(e.to_string()))
    }

    fn finish(&mut self) -> Result<(), Error> {
        let mut w = self
            .cur
            .take()
            .ok_or_else(|| Error::Io("finish before begin".into()))?;
        w.flush().map_err(|e| Error::Io(e.to_string()))
    }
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
    let decoded = decode_zrif(&text).map_err(|_| "invalid zRIF licence".to_string())?;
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
    if bytes.is_empty()
        || !bytes
            .iter()
            .all(|b| b.is_ascii_graphic() || b.is_ascii_whitespace())
    {
        return None;
    }
    std::str::from_utf8(bytes).ok().map(str::to_owned)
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
    let licence = work_bin.map(licence_path).transpose()?;
    let src = match licence.as_deref() {
        Some(work) => DirSource::pkg_and_licence(source, work),
        None => DirSource::open(source).map_err(|e| e.to_string())?,
    };
    let src: Rc<dyn ByteSource> = Rc::new(src);
    let p = stream::probe(src.clone()).map_err(|e| e.to_string())?;
    let id = p
        .title_id
        .clone()
        .ok_or("no param.sfo, so no title id to file this under")?;
    // Filed under its title's id, an add-on or an update would replace the game itself.
    if let Some(why) = p.refused_as_title() {
        return Err(why);
    }
    if p.missing_work_bin {
        return Err("this pkg has no licence and none was found beside it".into());
    }
    let dir = library_root.join(&id);
    let tmp = library_root.join(format!(".{id}.importing"));
    let old = library_root.join(format!(".{id}.old"));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).map_err(|e| e.to_string())?;
    let mut sink = DirSink::new(tmp.clone());
    let mut report = |_pr: stream::Progress<'_>| {};
    if let Err(e) = stream::import(src, &mut sink, &mut report).map_err(|e| e.to_string()) {
        let _ = fs::remove_dir_all(&tmp);
        return Err(e);
    }
    if let Err(message) = verify_dump(&tmp) {
        let _ = fs::remove_dir_all(&tmp);
        return Err(message);
    }
    // Swap the verified tree in, keeping the old one until the new one is in place.
    let _ = fs::remove_dir_all(&old);
    if dir.exists() && let Err(e) = fs::rename(&dir, &old) {
        let _ = fs::remove_dir_all(&tmp);
        return Err(e.to_string());
    }
    if let Err(e) = fs::rename(&tmp, &dir) {
        let _ = fs::rename(&old, &dir);
        let _ = fs::remove_dir_all(&tmp);
        return Err(e.to_string());
    }
    let _ = fs::remove_dir_all(&old);
    if let Some(b) = &p.icon0
        && let Err(e) = fs::write(dir.join("icon0.png"), b)
    {
        tracing::warn!(target: "vitaslop::android", "icon write: {e}");
    }
    if let Some(b) = &p.pic0
        && let Err(e) = fs::write(dir.join("pic0.png"), b)
    {
        tracing::warn!(target: "vitaslop::android", "pic write: {e}");
    }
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
        fs::read_to_string(dir.join(DUMP_MANIFEST)).map_err(|e| format!("no manifest: {e}"))?;
    if manifest.lines().next() != Some(DUMP_MAGIC) {
        return Err("manifest has the wrong magic".to_string());
    }
    if !manifest.lines().any(|line| line == "module=eboot.bin") {
        return Err("manifest names no eboot.bin module".to_string());
    }
    for line in manifest.lines() {
        let Some(m) = line.strip_prefix("module=") else {
            continue;
        };
        let path = dir.join("modules").join(m);
        match fs::metadata(&path) {
            Ok(meta) if meta.len() > 0 => {}
            Ok(_) => return Err(format!("module {m} is empty")),
            Err(e) => return Err(format!("no module {m}: {e}")),
        }
    }
    // An imported title stores param.sfo under files/, a raw dump at the root.
    let sfo = [dir.join("sce_sys/param.sfo"), dir.join("files/sce_sys/param.sfo")]
        .into_iter()
        .find(|p| p.exists());
    match sfo.and_then(|p| fs::metadata(p).ok()) {
        Some(meta) if meta.len() > 0 => Ok(()),
        Some(_) => Err("param.sfo is empty".to_string()),
        None => Err("no param.sfo".to_string()),
    }
}
