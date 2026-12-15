// A release build is a WINDOWS program, not a console one: double-clicking it opens the shell and
// no terminal beside it. The terminal entry points re-attach their parent's console - see
// `console`. Debug builds and tests stay console programs, where a console is wanted.
#![cfg_attr(all(windows, not(debug_assertions), not(test)), windows_subsystem = "windows")]

//! Native desktop app: the shell (library, settings, play) and the direct
//! `--game` window, running retail titles through the threaded scheduler.

/// >>> EVERY ALLOCATION IS COUNTED, on the desktop as in the browser.
///
/// The number that decides whether a title runs in a browser at all is the size of the
/// emulator's linear memory, and the desktop is where it is cheap to watch: same Rust, same
/// caches, same transpiler, an RSS the OS will report. Wrapping the system allocator here means
/// `heap::live_bytes` reads the same subject on both sides, so a desktop A/B on a cache's
/// residency transfers to the phone instead of having to be re-measured there.
#[global_allocator]
static ALLOC: vitaslop_platform::heap::Counting<std::alloc::System> =
    vitaslop_platform::heap::Counting(std::alloc::System);

mod audio_out;
mod bindings;
mod console;
mod diskvfs;
mod gfx;
mod icon;
mod input;
mod library;
mod log;
mod navpad;
mod retail;
mod serve;
mod session;
mod shell;
mod controller_diagram;

fn main() {
    // `--game <dir>` plays a real extracted retail title (decrypt -> link -> transpile
    // -> preemptive scheduler -> general GXM renderer) in a live window. With no
    // argument, the shell opens.
    let args: Vec<String> = std::env::args().collect();
    // Before anything prints: a terminal entry point's output goes where it was started from.
    console::attach_parent(args.len() > 1);
    // >>> THE PLAYING PRODUCTS RUN THE PARALLEL ENGINE BY DEFAULT, as the browser page does: the
    // shell and the `--game` window take `VITASLOP_SMP=1` unless the caller set it. Without it a
    // title runs every guest thread on one, and the flip's draw resolve on the drawing thread -
    // MEASURED (an action title's ruins, window): 80% of the wall where the parallel engine holds 100%.
    // `--headless` keeps the one-baton engine: it is the deterministic render and timing oracle.
    let plays = args.get(1).is_none() || (args.iter().any(|a| a == "--game" || a == "-g") && !args.iter().any(|a| a == "--headless"));
    if plays && std::env::var_os("VITASLOP_SMP").is_none() {
        // SAFETY: first statement of `main` after reading the arguments - no other thread
        // exists yet to read the environment concurrently.
        unsafe { std::env::set_var("VITASLOP_SMP", "1") };
    }
    // >>> A PLAYBOOK OR TAPE RUN PACES AUDIO ON THE GUEST CLOCK unless told otherwise. Wall-paced
    // audio is a wall-clock input: it makes two runs of one playbook differ, and a headless clock
    // races the wall so a movie's audio never drains and the movie never ends.
    let drives = args.iter().any(|a| a == "--playbook" || a == "--tape");
    if drives && args.iter().any(|a| a == "--headless") && std::env::var_os("VITASLOP_AUDIO_WALL").is_none() {
        // SAFETY: as above - still before any thread exists.
        unsafe { std::env::set_var("VITASLOP_AUDIO_WALL", "0") };
    }
    // Subcommands. With no arguments the native shell opens (library, settings, play);
    // `--game <dir>` is the direct window the rigs drive.
    //
    // >>> THE SUBSCRIBER IS CHOSEN BY THE ENTRY POINT, and that is the whole quiet-shell
    // >>> change: a rig invocation keeps stderr exactly as it was, and the shell captures
    // >>> the same events into the diagnostics rings instead of printing them at a player.
    // >>> See `log` for why this is an audience decision and not a level one.
    if args.len() > 1 {
        log::init_verbose();
    }
    match args.get(1).map(String::as_str) {
        None => {
            log::init_quiet();
            // The shell keeps a log on disk and never dies silently - see `log`.
            if let Err(e) = log::open_log_file(&library::logs_dir()) {
                eprintln!("could not open a run log under {}: {e}", library::logs_dir().display());
            }
            log::install_panic_hook(true);
            if let Err(e) = shell::run() {
                log::file_line(&format!("error: {e}"));
                eprintln!("error: {e}");
                let _ = rfd::MessageDialog::new()
                    .set_level(rfd::MessageLevel::Error)
                    .set_title("vitaslop")
                    .set_description(format!(
                        "vitaslop could not start: {e}\n\nThe log is at {}",
                        log::log_path().map_or_else(|| "(no log file)".into(), |p| p.display().to_string())
                    ))
                    .show();
                std::process::exit(1);
            }
            return;
        }
        Some("serve") => {
            let port = args.iter().position(|a| a == "--port").and_then(|i| args.get(i + 1)).and_then(|p| p.parse().ok()).unwrap_or(8080u16);
            let host = args.iter().position(|a| a == "--host").and_then(|i| args.get(i + 1)).cloned().unwrap_or_else(|| "0.0.0.0".into());
            if let Err(e) = serve::run(&host, port) {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
            return;
        }
        Some("import") => {
            let Some(path) = args.get(2) else {
                eprintln!("usage: vitaslop import <pkg|zip|folder>");
                std::process::exit(2);
            };
            let progress = std::sync::Arc::new(std::sync::Mutex::new(library::ImportProgress::default()));
            match library::import(std::path::Path::new(path), &progress) {
                Ok(m) => println!("imported {} ({}) into {}", m.title, m.title_id, library::title_dir(&m.title_id).display()),
                Err(e) => {
                    eprintln!("error: {e}");
                    std::process::exit(1);
                }
            }
            return;
        }
        Some("list") => {
            for t in library::list_titles() {
                println!("{}  {}  v{}  {} MB", t.title_id, t.title, t.app_version, t.bytes / 1_000_000);
            }
            return;
        }
        Some("--help") | Some("-h") => {
            println!("vitaslop                         open the shell (library, settings, play)");
            println!("vitaslop import <pkg|zip|folder> add a title to the library ({})", library::library_dir().display());
            println!("vitaslop list                    list the library");
            println!("vitaslop serve [--port N]        host the web front end from this binary");
            println!("vitaslop --game <dir> [--headless <shot-dir>] [--save-dir <dir>] [--addons <dir>] [--repatch <dir>]");
            println!("vitaslop --game <dir> --headless <out> (--playbook <file.lua> | --tape <file>) [--discover]");
            return;
        }
        _ => {}
    }
    if let Some(i) = args.iter().position(|a| a == "--game" || a == "-g") {
        let Some(dir) = args.get(i + 1).cloned() else {
            eprintln!("usage: vitaslop --game <extracted-app-dir> [--headless <shot-dir>] [--save-dir <dir>]");
            std::process::exit(2);
        };
        // `--headless <dir>` validates the retail path without opening a window (drive
        // the tutorial + render one frame to a PNG); useful on a display-less box.
        // `--save-dir <root>` keeps the guest's OWN saved state across runs, under
        // `<root>/<title>/gamedata.zip` - the same container the browser stores in OPFS.
        // Off unless asked for: a headless run is this project's render and timing oracle,
        // and a title that starts from a save draws a different frame than one that does
        // not, so persistence must never arrive by default in a measurement.
        let save_dir = args
            .iter()
            .position(|a| a == "--save-dir")
            .and_then(|i| args.get(i + 1))
            .map(std::path::PathBuf::from);
        // `--addons <root>`: install the add-ons under it - one decrypted add-on per
        // subdirectory, as an add-on import writes them. Off unless asked for, like saves.
        let addons = args
            .iter()
            .position(|a| a == "--addons")
            .and_then(|i| args.get(i + 1))
            .map(std::path::PathBuf::from);
        // `--repatch <path>`: lay a rePatch overlay over the title - an installed one (a directory
        // with `repatch.json`, as the shell keeps them), or a folder or `.zip` as a player has it
        // (`rePatch/<title id>/...`), which is copied in beside the game first.
        let repatch = match args.iter().position(|a| a == "--repatch").and_then(|i| args.get(i + 1)) {
            Some(p) => match repatch_arg(std::path::Path::new(p), std::path::Path::new(&dir)) {
                Ok(d) => Some(d),
                Err(e) => {
                    eprintln!("--repatch {p}: {e}");
                    std::process::exit(2);
                }
            },
            None => None,
        };
        // `--playbook <file.lua>` plays the title by a playbook; `--tape <file>` replays a tape a
        // playbook run recorded; `--discover` adds the call/string-argument table cues are
        // found from. Headless only. See `vitaslop-playbook`.
        let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
        let play = match (flag("--playbook"), flag("--tape")) {
            (Some(_), Some(_)) => {
                eprintln!("--playbook and --tape are two ways to drive one run - pass one");
                std::process::exit(2);
            }
            (Some(p), None) => Some(retail::Play::Playbook(p.into())),
            (None, Some(t)) => Some(retail::Play::Tape(t.into())),
            (None, None) => None,
        };
        let discover = args.iter().any(|a| a == "--discover");
        if (play.is_some() || discover) && !args.iter().any(|a| a == "--headless") {
            eprintln!("--playbook, --tape and --discover run under --headless <shot-dir>");
            std::process::exit(2);
        }
        let result = match args.iter().position(|a| a == "--headless") {
            Some(h) => match args.get(h + 1) {
                Some(shot) => retail::headless_check(dir.into(), shot.into(), save_dir, addons, repatch, play, discover),
                None => {
                    eprintln!("--headless requires a shot directory");
                    std::process::exit(2);
                }
            },
            None => retail::run(dir.into(), save_dir, addons, repatch),
        };
        if let Err(e) = result {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
        return;
    }

    eprintln!("unknown arguments; try --help");
    std::process::exit(2);
}

/// `--repatch <path>`: the installed overlay directory to use. A path that is not one already is
/// imported to `<game dir>.repatch` (beside the game, never inside it) for the title the game's
/// dump names.
fn repatch_arg(path: &std::path::Path, game: &std::path::Path) -> Result<std::path::PathBuf, String> {
    if path.join(vitaslop_ingest::repatch::RECORD).is_file() {
        return Ok(path.to_path_buf());
    }
    let manifest = std::fs::read_to_string(game.join(vitaslop_ingest::pipeline::DUMP_MANIFEST))
        .map_err(|e| format!("the game at {} has no dump manifest to name its title ({e})", game.display()))?;
    let id = manifest
        .lines()
        .find_map(|l| l.strip_prefix("content_id="))
        .and_then(vitaslop_ingest::addcont::title_id)
        .ok_or("the game's dump manifest names no title id")?
        .to_string();
    let mut dest = game.as_os_str().to_owned();
    dest.push(".repatch");
    let dest = std::path::PathBuf::from(dest);
    let src = library::DirSource::open(path).map_err(|e| e.to_string())?;
    let source = path.file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    let progress = std::sync::Arc::new(std::sync::Mutex::new(library::ImportProgress::default()));
    let m = library::import_repatch_into(&id, src, &source, &dest, &progress)?;
    println!(
        "rePatch: {} file(s), {:.1} MB copied to {} (code: {})",
        m.files,
        m.bytes as f64 / 1e6,
        dest.display(),
        if m.code.is_empty() { "none".to_string() } else { m.code.join(", ") }
    );
    Ok(dest)
}
