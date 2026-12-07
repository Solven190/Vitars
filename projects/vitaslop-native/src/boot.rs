//! Boot a decrypted retail title into the threaded scheduler - the one path every native
//! front end and tool shares.

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use vitaslop_loader as loader;
use vitaslop_runtime::host::{FileBacking, vfs_key};
use vitaslop_runtime::ingest::pipeline::{
    GameModule, decrypt_container, dump_root, exec_rel_path, mount_dump_lazy,
};
use vitaslop_runtime::ingest::vfs::{DirVfs, MemVfs, Vfs};
use vitaslop_runtime::link::link;

use crate::{ThreadedScheduler, VitaEnv};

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
    // A decrypted dump mounts lazily: the manifest and the modules are read, and the data
    // files are served a read at a time from disk. Anything else keeps the eager path
    // below, which has to hold its output anyway.
    let disk = DirVfs::new(dir);
    let lazy = dump_root(&disk).and_then(|root| mount_dump_lazy(&disk, &root).ok());
    let (modules, files) = match lazy {
        Some(dump) => {
            let mut modules = dump.modules;
            if let Some(path) = main_exec {
                let rel = exec_rel_path(path);
                let Some(i) = dump.execs.iter().position(|m| m.path == rel) else {
                    return Err(format!(
                        "sceAppMgrLoadExec(\"{path}\"): the app carries no such executable"
                    ));
                };
                let exec = GameModule {
                    path: dump.execs[i].path.clone(),
                    elf: dump.execs[i].elf.clone(),
                };
                match modules.iter().position(|m| m.path == "eboot.bin") {
                    Some(slot) => modules[slot] = exec,
                    None => modules.push(exec),
                }
            }
            let backing = DumpBacking::new(
                dump.files
                    .into_iter()
                    .map(|(rel, vfs_path)| (rel, Path::new(dir).join(vfs_path)))
                    .collect(),
            );
            (modules, BootFiles::Backed(backing))
        }
        None => {
            let mut game =
                decrypt_container(&mut DirVfs::new(dir)).map_err(|e| format!("decrypt: {e:?}"))?;
            if let Some(path) = main_exec
                && !game.with_main_exec(path)
            {
                return Err(format!("sceAppMgrLoadExec(\"{path}\"): the app carries no such executable"));
            }
            (game.modules, BootFiles::Resident(game.files))
        }
    };
    let modules: Vec<loader::Module> = modules
        .iter()
        .map(|m| loader::load(&m.elf).map_err(|e| format!("load module: {e:?}")))
        .collect::<Result<_, _>>()?;
    // This run stands up the THREADED scheduler, so the host mirror block exists and is
    // refreshed at its resume point - which is what lets the RTC tick be read inline.
    // See `vitaslop_runtime::vita::set_preemptive_linking`.
    vitaslop_runtime::vita::set_preemptive_linking(true);
    let linked = link(modules);
    // Reset at once: the flag is process-wide and read only by `link`, so left set it would
    // make a later link in this process (a test, a second title) inline a clock read its
    // scheduler does not refresh.
    vitaslop_runtime::vita::set_preemptive_linking(false);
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
    env.state.set_main_thread_request(linked.main_thread_request());
    env.state.set_modules(linked.loaded_modules.clone());
    env.state.set_unhandled_imports(linked.unhandled_imports.clone());
    // The TLS template seeds each thread's thread-local block; without it an early
    // thread-local access reads uninitialized memory and traps (MemoryOutOfBounds at
    // boot). The boot probe sets this too - keep the shared helper in parity.
    env.state.set_tls_template(linked.tls_template);
    env.state.set_preemptive(true);
    match files {
        BootFiles::Resident(files) => {
            for path in files.list() {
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
    let (sched, _stubs) = ThreadedScheduler::from_linked_with_cache(&linked, env, quantum_fuel, cache)
        .map_err(|e| format!("scheduler: {e:?}"))?;
    Ok(sched)
}

/// A title's data files: resident in memory, or served from disk by a backing.
enum BootFiles {
    Resident(MemVfs),
    Backed(DumpBacking),
}

/// The title's data files, served a read at a time from handles opened once.
struct DumpBacking {
    /// normalised key -> (storage spelling, open handle, length)
    entries: HashMap<String, (String, File, usize)>,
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
            let len = f.metadata().map(|m| m.len() as usize).unwrap_or(0);
            entries.insert(vfs_key(&rel), (rel, f, len));
        }
        DumpBacking { entries }
    }
}

impl FileBacking for DumpBacking {
    fn len(&self, key: &str) -> Option<usize> {
        self.entries.get(key).map(|(_, _, n)| *n)
    }

    fn read_at(&self, key: &str, off: usize, buf: &mut [u8]) -> usize {
        let Some((_, f, n)) = self.entries.get(key) else { return 0 };
        if off >= *n {
            return 0;
        }
        let want = buf.len().min(*n - off);
        positional_read(f, off as u64, &mut buf[..want])
    }

    fn keys(&self) -> Vec<String> {
        self.entries.values().map(|(rel, _, _)| rel.clone()).collect()
    }
}

/// Read into `buf` from `f` at `off` without touching a shared cursor.
fn positional_read(f: &File, off: u64, buf: &mut [u8]) -> usize {
    #[cfg(windows)]
    use std::os::windows::fs::FileExt;
    #[cfg(unix)]
    use std::os::unix::fs::FileExt;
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
