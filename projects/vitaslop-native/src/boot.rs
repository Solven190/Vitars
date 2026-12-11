//! Boot a decrypted retail title into the threaded scheduler - the one path every native
//! front end and tool shares.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::path::{Path, PathBuf};

use vitaslop_ingest::pipeline::{
    GameModule, decrypt_container, dump_root, exec_rel_path, mount_dump_lazy,
};
use vitaslop_ingest::vfs::{DirVfs, MemVfs, Vfs};
use vitaslop_loader as loader;
use vitaslop_runtime::host_calls::{FileBacking, vfs_key};
use vitaslop_runtime::link::link;

use crate::{ThreadedScheduler, VitaEnv};

/// Installed game content laid over a title at boot.
#[derive(Clone, Debug, Default)]
pub struct BootContent {
    pub title_id: String,
    pub addons: Option<PathBuf>,
    pub update: Option<PathBuf>,
    pub repatch: Option<PathBuf>,
}

struct ContentOverlay {
    addons_only: bool,
    content_id: String,
    app_files: Vec<(String, PathBuf)>,
    addcont: Vec<(String, Vec<(String, PathBuf)>)>,
    code: Vec<GameModule>,
}

/// Boot a decrypted retail title from its extracted app dir, wired to `world` for
/// input. Shared by the desktop front-end, the boot probe, the resident session and the tools.
pub fn boot_retail(
    dir: &str,
    world: Box<dyn vitaslop_runtime::World + Send>,
    quantum_fuel: u64,
) -> Result<ThreadedScheduler<VitaEnv>, String> {
    boot_retail_exec(dir, world, quantum_fuel, None, None)
}

/// [`boot_retail`] with `main_exec` - an `sceAppMgrLoadExec` path - in the main executable's
/// place: the process a title's launcher exec'd into. A tool that boots a launcher-style title
/// takes `state.exec_request` when the run finishes and boots again through this.
///
/// `cache` reuses the compiled modules from a previous run of this exact build; `None`
/// retranspiles and recompiles every module on every boot.
pub fn boot_retail_exec(
    dir: &str,
    world: Box<dyn vitaslop_runtime::World + Send>,
    quantum_fuel: u64,
    main_exec: Option<&str>,
    cache: Option<&crate::compile_cache::CompileCache>,
) -> Result<ThreadedScheduler<VitaEnv>, String> {
    boot_retail_exec_content(dir, world, quantum_fuel, main_exec, cache, None)
}

/// [`boot_retail_exec`] with installed add-ons, an official update and a
/// rePatch overlay. Precedence is rePatch, then update, then the base title;
/// rePatch add-on files likewise win over installed add-ons.
pub fn boot_retail_exec_content(
    dir: &str,
    world: Box<dyn vitaslop_runtime::World + Send>,
    quantum_fuel: u64,
    main_exec: Option<&str>,
    cache: Option<&crate::compile_cache::CompileCache>,
    content: Option<&BootContent>,
) -> Result<ThreadedScheduler<VitaEnv>, String> {
    // A decrypted dump mounts lazily: the manifest and the modules are read, and the data
    // files are served a read at a time from disk. Anything else keeps the eager path
    // below, which has to hold its output anyway.
    let disk = DirVfs::new(dir);
    let lazy = dump_root(&disk).and_then(|root| mount_dump_lazy(&disk, &root).ok());
    let (mut modules, mut execs, files) = match lazy {
        Some(dump) => {
            let backing = DumpBacking::new(
                dump.files
                    .into_iter()
                    .map(|(rel, vfs_path)| (rel, Path::new(dir).join(vfs_path)))
                    .collect(),
            );
            (dump.modules, dump.execs, BootFiles::Backed(backing))
        }
        None => {
            let game =
                decrypt_container(&mut DirVfs::new(dir)).map_err(|e| format!("decrypt: {e:?}"))?;
            (game.modules, game.execs, BootFiles::Resident(game.files))
        }
    };
    let overlays = load_content(content)?;
    for overlay in &overlays {
        vitaslop_ingest::repatch::apply_code(
            &mut modules,
            &mut execs,
            overlay
                .code
                .iter()
                .map(|m| GameModule {
                    path: m.path.clone(),
                    elf: m.elf.clone(),
                })
                .collect(),
        );
    }
    if let Some(path) = main_exec {
        let rel = exec_rel_path(path);
        let Some(i) = execs.iter().position(|m| m.path == rel) else {
            return Err(format!(
                "sceAppMgrLoadExec(\"{path}\"): the app carries no such executable"
            ));
        };
        let exec = GameModule {
            path: execs[i].path.clone(),
            elf: execs[i].elf.clone(),
        };
        match modules.iter().position(|m| m.path == "eboot.bin") {
            Some(slot) => modules[slot] = exec,
            None => modules.push(exec),
        }
    }
    let modules: Vec<loader::Module> = modules
        .iter()
        .map(|m| loader::load(&m.elf).map_err(|e| format!("load module: {e:?}")))
        .collect::<Result<_, _>>()?;
    // This run stands up the THREADED scheduler, so the host mirror block exists and is
    // refreshed at its resume point - which is what lets the RTC tick be read inline.
    // See `vitaslop_runtime::vita::set_preemptive_linking`.
    vitaslop_runtime::vita::set_preemptive_linking(true);
    // Parallel guest threads (`VITASLOP_SMP`) refuse the inline forms that assume one
    // thread runs at a time; the link and the scheduler must agree. See `crate::smp`.
    let smp = crate::smp::enabled();
    vitaslop_runtime::vita::set_smp_linking(smp);
    let linked = link(modules);
    // Reset at once: the flag is process-wide and read only by `link`, so left set it would
    // make a later link in this process (a test, a second title) inline a clock read its
    // scheduler does not refresh.
    vitaslop_runtime::vita::set_preemptive_linking(false);
    vitaslop_runtime::vita::set_smp_linking(false);
    let linked = linked.map_err(|e| format!("link: {e:?}"))?;
    let mut env = VitaEnv::new(linked.imports.clone(), linked.base, linked.mem_bytes, world);
    // >>> EVERY NATIVE TOOL DECODES VIDEO, because the one that did not could not SEE the
    // movie path at all.
    //
    // Only the desktop front-end installed this, so `bench`, `session`, `explore` and
    // the boot probe all ran with no decoder. That is not a missing feature in a measurement
    // tool, it is a measurement tool that answers the wrong question: `bench` exists to say
    // where a frame's guest CPU goes, and on a movie screen it reported the cost of a title
    // spinning against a decoder that had refused to be created. The refusal was a `warn` in a
    // log nobody reads when they are reading a phase table.
    env.state.video = Box::new(vitaslop_platform::video::H264Factory);
    env.state.audio_dec = Box::new(vitaslop_platform::audio_dec::AacFactory);
    env.state.set_alloc_base(linked.alloc_base);
    env.state.set_process_param(linked.process_param);
    env.state
        .set_main_thread_request(linked.main_thread_request());
    env.state.set_modules(linked.loaded_modules.clone());
    env.state
        .set_unhandled_imports(linked.unhandled_imports.clone());
    // The TLS template seeds each thread's thread-local block; without it an early
    // thread-local access reads uninitialized memory and traps (MemoryOutOfBounds at
    // boot). The boot probe sets this too - keep the shared helper in parity.
    env.state.set_tls_template(linked.tls_template);
    env.state.set_preemptive(true);
    let mut overlaid = HashSet::new();
    for overlay in overlays.iter().rev() {
        overlaid.extend(overlay.app_files.iter().map(|(p, _)| vfs_key(p)));
        if !overlay.app_files.is_empty() {
            env.state
                .set_file_backing(Box::new(DumpBacking::new(overlay.app_files.clone())));
        }
    }
    match files {
        BootFiles::Resident(files) => {
            for path in files.list() {
                if overlaid.contains(&vfs_key(&path)) {
                    continue;
                }
                if let Ok(bytes) = files.read(&path) {
                    env.state.add_file(&path, bytes);
                }
            }
        }
        // The dump directory stays alive for the run: the backing holds its
        // files open and reads them from disk, never loading them into memory.
        BootFiles::Backed(backing) => {
            env.state.set_file_backing(Box::new(backing));
        }
    }
    for (name, files) in addcont_mounts(&overlays) {
        env.state
            .add_addcont(name, Box::new(DumpBacking::new(files.clone())));
    }
    let (sched, _stubs) = if smp {
        tracing::info!(
            target: "vitaslop::status",
            "boot: PARALLEL guest threads on {} worker(s) (VITASLOP_SMP) - not deterministic",
            crate::smp::worker_count()
        );
        ThreadedScheduler::from_linked_smp(&linked, env, quantum_fuel, cache)
    } else {
        ThreadedScheduler::from_linked_with_cache(&linked, env, quantum_fuel, cache)
    }
    .map_err(|e| format!("scheduler: {e:?}"))?;
    Ok(sched)
}

/// Add-on mounts in serving order: a rePatch addcont directory is present in
/// its own right, ahead of an installed add-on of the same name, whose own
/// spelling it then takes. No other add-on gains presence from it.
fn addcont_mounts(overlays: &[ContentOverlay]) -> Vec<(&str, &Vec<(String, PathBuf)>)> {
    let installed: Vec<&str> = overlays
        .iter()
        .filter(|o| o.addons_only)
        .flat_map(|o| o.addcont.iter().map(|(name, _)| name.as_str()))
        .collect();
    let mut mounts = Vec::new();
    for overlay in overlays {
        for (name, files) in &overlay.addcont {
            let canonical = if overlay.addons_only {
                name.as_str()
            } else {
                installed
                    .iter()
                    .copied()
                    .find(|enabled| enabled.eq_ignore_ascii_case(name))
                    .unwrap_or(name.as_str())
            };
            mounts.push((canonical, files));
        }
    }
    mounts
}

fn read_record(dir: &Path, record: &str) -> Result<serde_json::Value, String> {
    let path = dir.join(record);
    let text = std::fs::read_to_string(&path)
        .map_err(|e| format!("content record {}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("content record {}: {e}", path.display()))
}

fn record_disabled(dir: &Path, record: &str) -> Result<bool, String> {
    match read_record(dir, record) {
        Ok(value) => match value.get("disabled") {
            Some(v) => Ok(v.as_bool().unwrap_or(true)),
            None if value.is_object() => Ok(false),
            None => Ok(true),
        },
        Err(e) => {
            tracing::warn!(target: "vitaslop::native", "skipping unreadable content: {e}");
            Ok(true)
        }
    }
}

fn record_strings(dir: &Path, record: &str, field: &str) -> Result<Vec<String>, String> {
    Ok(read_record(dir, record)?
        .get(field)
        .and_then(|v| v.as_array())
        .map(|values| {
            values
                .iter()
                .filter_map(|v| v.as_str().map(str::to_owned))
                .collect()
        })
        .unwrap_or_default())
}

fn walk_files(root: &Path, prefix: &str) -> Result<Vec<(String, PathBuf)>, String> {
    // A half of an overlay the import never wrote is empty, not an error:
    // an addcont-only overlay has no app/, and the reverse holds too.
    match std::fs::symlink_metadata(root) {
        Ok(meta) if meta.file_type().is_symlink() => {
            return Err(format!("content {}: symlinks are refused", root.display()));
        }
        Ok(meta) if !meta.is_dir() => {
            return Err(format!("content {}: not a directory", root.display()));
        }
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(format!("content {}: {e}", root.display())),
    }
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let entries =
            std::fs::read_dir(&dir).map_err(|e| format!("content {}: {e}", dir.display()))?;
        for entry in entries {
            let entry = entry.map_err(|e| format!("content {}: {e}", dir.display()))?;
            let kind = entry
                .file_type()
                .map_err(|e| format!("content {}: {e}", entry.path().display()))?;
            if kind.is_symlink() {
                return Err(format!(
                    "content {}: symlinks are refused",
                    entry.path().display()
                ));
            }
            let path = entry.path();
            if kind.is_dir() {
                stack.push(path);
            } else if kind.is_file() {
                let rel = path
                    .strip_prefix(root)
                    .map_err(|e| format!("content {}: {e}", path.display()))?
                    .components()
                    .map(|c| c.as_os_str().to_string_lossy().into_owned())
                    .collect::<Vec<_>>()
                    .join("/");
                let rel = format!("{prefix}{rel}");
                vitaslop_ingest::validate_relative_path(&rel)
                    .map_err(|e| format!("content {rel}: {e}"))?;
                if !seen.insert(rel.to_ascii_lowercase()) {
                    return Err(format!("content {rel}: duplicate path"));
                }
                out.push((rel, path));
            }
        }
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(out)
}

fn dump_overlay(dir: &Path, label: &str) -> Result<ContentOverlay, String> {
    let disk = DirVfs::new(dir.to_string_lossy().as_ref());
    let root =
        dump_root(&disk).ok_or_else(|| format!("{label} {}: no finished import", dir.display()))?;
    let dump =
        mount_dump_lazy(&disk, &root).map_err(|e| format!("{label} {}: {e:?}", dir.display()))?;
    let mut code = dump.modules;
    code.extend(dump.execs);
    Ok(ContentOverlay {
        addons_only: false,
        content_id: dump.content_id,
        app_files: dump
            .files
            .into_iter()
            .map(|(rel, vfs_path)| (rel, dir.join(vfs_path)))
            .collect(),
        addcont: Vec::new(),
        code,
    })
}

fn load_content(content: Option<&BootContent>) -> Result<Vec<ContentOverlay>, String> {
    let Some(content) = content else {
        return Ok(Vec::new());
    };
    let mut overlays = Vec::new();
    if let Some(update) = &content.update
        && update.is_dir()
        && !record_disabled(update, "update.json")?
    {
        let overlay = dump_overlay(update, "update")?;
        if !content.title_id.is_empty()
            && vitaslop_ingest::addcont::title_id(&overlay.content_id)
                != Some(content.title_id.as_str())
        {
            tracing::warn!(target: "vitaslop::native", "skipping update for another title");
        } else {
            overlays.push(overlay);
        }
    }
    if let Some(repatch) = &content.repatch
        && repatch.is_dir()
        && !record_disabled(repatch, vitaslop_ingest::repatch::RECORD)?
    {
        let code_names = record_strings(repatch, vitaslop_ingest::repatch::RECORD, "code")?;
        let code = vitaslop_ingest::repatch::read_code(&code_names, |p| {
            std::fs::read(repatch.join(p)).map_err(|e| format!("rePatch {p}: {e}"))
        })?;
        let mut addcont = Vec::new();
        for name in record_strings(repatch, vitaslop_ingest::repatch::RECORD, "addcont")? {
            if name.is_empty() || !name.bytes().all(|b| b.is_ascii_alphanumeric()) {
                return Err(format!("rePatch: invalid add-on directory {name:?}"));
            }
            let dir = repatch
                .join(vitaslop_ingest::repatch::ADDCONT_DIR)
                .join(&name);
            addcont.push((name, walk_files(&dir, "")?));
        }
        overlays.push(ContentOverlay {
            addons_only: false,
            content_id: String::new(),
            app_files: walk_files(&repatch.join(vitaslop_ingest::repatch::APP_DIR), "")?,
            addcont,
            code,
        });
    }
    if let Some(addons) = &content.addons
        && addons.is_dir()
    {
        let mut dirs: Vec<PathBuf> = std::fs::read_dir(addons)
            .map_err(|e| format!("add-ons {}: {e}", addons.display()))?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect();
        dirs.sort();
        let mut addcont = Vec::new();
        for dir in dirs {
            if !dir.join("addon.json").is_file() || record_disabled(&dir, "addon.json")? {
                continue;
            }
            let name = dir
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            if name.len() != 16 || !name.bytes().all(|b| b.is_ascii_alphanumeric()) {
                return Err(format!("add-on {}: invalid directory name", dir.display()));
            }
            let overlay = dump_overlay(&dir, "add-on")?;
            if (!content.title_id.is_empty()
                && vitaslop_ingest::addcont::title_id(&overlay.content_id)
                    != Some(content.title_id.as_str()))
                || vitaslop_ingest::addcont::dir_name(&overlay.content_id) != Some(name.as_str())
            {
                return Err(format!(
                    "add-on {}: content id does not name its directory",
                    dir.display()
                ));
            }
            addcont.push((name, overlay.app_files));
        }
        if !addcont.is_empty() {
            overlays.push(ContentOverlay {
                addons_only: true,
                content_id: String::new(),
                app_files: Vec::new(),
                addcont,
                code: Vec::new(),
            });
        }
    }
    Ok(overlays)
}

/// A title's data files: resident in memory, or served from disk by a backing.
enum BootFiles {
    Resident(MemVfs),
    Backed(DumpBacking),
}

/// The title's data files, served a read at a time from handles opened once.
struct DumpBacking {
    /// normalised key -> (storage spelling, open handle, length, host mtime)
    entries: HashMap<String, (String, File, usize, Option<std::time::SystemTime>)>,
}

impl DumpBacking {
    /// `files` is `(app-relative path, path on disk)`, as [`mount_dump_lazy`] returns it.
    ///
    /// A file that cannot be opened is DROPPED with a warning rather than failing the mount: a
    /// title that will not boot because one asset is unreadable is a worse outcome than one that
    /// reports the asset missing where it is actually read.
    fn new(files: Vec<(String, PathBuf)>) -> DumpBacking {
        let mut entries = HashMap::with_capacity(files.len());
        for (rel, path) in files {
            let Ok(f) = File::open(&path) else {
                tracing::warn!(
                    target: "vitaslop::err",
                    path = %path.display(),
                    "game file could not be opened - the title will read it as missing"
                );
                continue;
            };
            let meta = f.metadata().ok();
            let len = meta.as_ref().map(|m| m.len() as usize).unwrap_or(0);
            let mtime = meta.and_then(|m| m.modified().ok());
            entries.insert(vfs_key(&rel), (rel, f, len, mtime));
        }
        DumpBacking { entries }
    }
}

impl FileBacking for DumpBacking {
    fn len(&self, key: &str) -> Option<usize> {
        self.entries.get(key).map(|(_, _, n, _)| *n)
    }

    fn read_at(&self, key: &str, off: usize, buf: &mut [u8]) -> usize {
        let Some((_, f, n, _)) = self.entries.get(key) else {
            return 0;
        };
        if off >= *n {
            return 0;
        }
        let want = buf.len().min(*n - off);
        positional_read(f, off as u64, &mut buf[..want])
    }

    fn keys(&self) -> Vec<String> {
        self.entries
            .values()
            .map(|(rel, _, _, _)| rel.clone())
            .collect()
    }

    fn mtime(&self, key: &str) -> Option<std::time::SystemTime> {
        self.entries.get(key).and_then(|(_, _, _, t)| *t)
    }
}

/// Read into `buf` from `f` at `off` without touching a shared cursor.
fn positional_read(f: &File, off: u64, buf: &mut [u8]) -> usize {
    #[cfg(unix)]
    use std::os::unix::fs::FileExt;
    #[cfg(windows)]
    use std::os::windows::fs::FileExt;
    let mut done = 0usize;
    while done < buf.len() {
        #[cfg(windows)]
        let r = f.seek_read(&mut buf[done..], off + done as u64);
        #[cfg(unix)]
        let r = f.read_at(&mut buf[done..], off + done as u64);
        match r {
            Ok(0) | Err(_) => break,
            Ok(n) => done += n,
        }
    }
    done
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "vitaslop-boot-{name}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_dump(dir: &Path, content_id: &str, file: &str, bytes: &[u8]) {
        std::fs::create_dir_all(dir.join("files")).unwrap();
        std::fs::write(
            dir.join(vitaslop_ingest::pipeline::DUMP_MANIFEST),
            format!(
                "{}\ncontent_id={content_id}\n",
                vitaslop_ingest::pipeline::DUMP_MAGIC
            ),
        )
        .unwrap();
        std::fs::write(dir.join("files").join(file), bytes).unwrap();
    }

    #[test]
    fn content_order_is_update_then_repatch_then_addons() {
        let root = temp_dir("order");
        let update = root.join("patch/ABCD12345");
        write_dump(
            &update,
            "XX0000-ABCD12345_00-UPDATE0000000001",
            "data.bin",
            b"update",
        );
        std::fs::write(update.join("update.json"), "{\"disabled\":false}").unwrap();
        let repatch = root.join("repatch/ABCD12345");
        std::fs::create_dir_all(repatch.join("app")).unwrap();
        std::fs::create_dir_all(repatch.join("addcont/LABEL01234567890")).unwrap();
        std::fs::write(repatch.join("app/data.bin"), b"repatch").unwrap();
        std::fs::write(repatch.join("addcont/LABEL01234567890/x.bin"), b"overlay").unwrap();
        std::fs::write(
            repatch.join("repatch.json"),
            "{\"disabled\":false,\"code\":[],\"addcont\":[\"LABEL01234567890\"]}",
        )
        .unwrap();
        let addon = root.join("addons/ABCD12345/LABEL01234567890");
        write_dump(
            &addon,
            "XX0000-ABCD12345_00-LABEL01234567890",
            "x.bin",
            b"dlc",
        );
        std::fs::write(addon.join("addon.json"), "{\"disabled\":false}").unwrap();

        let overlays = load_content(Some(&BootContent {
            title_id: "ABCD12345".into(),
            addons: Some(root.join("addons/ABCD12345")),
            update: Some(update),
            repatch: Some(repatch),
        }))
        .unwrap();
        assert_eq!(overlays.len(), 3);
        assert_eq!(overlays[0].app_files[0].0, "data.bin");
        assert_eq!(overlays[1].app_files[0].0, "data.bin");
        assert_eq!(overlays[1].addcont[0].0, "LABEL01234567890");
        assert_eq!(overlays[2].addcont[0].0, "LABEL01234567890");
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn addcont_only_repatch_without_app_dir_loads_and_is_present() {
        let root = temp_dir("addcont-only");
        let repatch = root.join("repatch/ABCD12345");
        std::fs::create_dir_all(repatch.join("addcont/LABEL01234567890")).unwrap();
        std::fs::write(repatch.join("addcont/LABEL01234567890/x.bin"), b"overlay").unwrap();
        std::fs::write(
            repatch.join("repatch.json"),
            "{\"disabled\":false,\"code\":[],\"addcont\":[\"LABEL01234567890\",\"MISSING000000001\"]}",
        )
        .unwrap();

        let overlays = load_content(Some(&BootContent {
            title_id: "ABCD12345".into(),
            repatch: Some(repatch),
            ..Default::default()
        }))
        .unwrap();
        assert_eq!(overlays.len(), 1);
        assert!(overlays[0].app_files.is_empty(), "no app/ is empty");
        assert_eq!(overlays[0].addcont[0].1.len(), 1);
        assert!(
            overlays[0].addcont[1].1.is_empty(),
            "a listed addcont directory that is absent is empty"
        );
        // Present in its own right: no installed add-on backs either name,
        // and no other name appears.
        let mounts: Vec<&str> = addcont_mounts(&overlays).iter().map(|(n, _)| *n).collect();
        assert_eq!(mounts, ["LABEL01234567890", "MISSING000000001"]);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn repatch_addcont_takes_installed_spelling_and_serves_first() {
        let overlay = |addons_only: bool, name: &str| ContentOverlay {
            addons_only,
            content_id: String::new(),
            app_files: Vec::new(),
            addcont: vec![(name.to_string(), Vec::new())],
            code: Vec::new(),
        };
        let overlays = vec![
            overlay(false, "label01234567890"),
            overlay(true, "LABEL01234567890"),
        ];
        let mounts: Vec<&str> = addcont_mounts(&overlays).iter().map(|(n, _)| *n).collect();
        assert_eq!(mounts, ["LABEL01234567890", "LABEL01234567890"]);
    }

    #[test]
    fn disabled_content_is_skipped() {
        let root = temp_dir("disabled");
        let update = root.join("patch/ABCD12345");
        write_dump(
            &update,
            "XX0000-ABCD12345_00-UPDATE0000000001",
            "data.bin",
            b"update",
        );
        std::fs::write(update.join("update.json"), "{\"disabled\":true}").unwrap();
        let overlays = load_content(Some(&BootContent {
            update: Some(update),
            ..Default::default()
        }))
        .unwrap();
        assert!(overlays.is_empty());
        let _ = std::fs::remove_dir_all(root);
    }
}
