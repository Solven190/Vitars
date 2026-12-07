//! Run log for the Android port: every tracing event, every guest print and
//! every panic goes to one file the Diagnostics screen can share, so a fault
//! that kills the process still leaves its cause behind.
//!
//! The file lives in the app files dir (`vitaslop.log`), capped at
//! [`MAX_LOG_BYTES`]: on install the head is dropped when it grows past the
//! cap, keeping the tail (the most recent run, panic included). Logcat keeps
//! receiving the same events.

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use tracing_subscriber::fmt::MakeWriter;

/// Log file name inside the app files dir.
pub const LOG_FILE_NAME: &str = "vitaslop.log";

/// Cap on the log file; past it the head is dropped on the next install,
/// keeping the tail.
const MAX_LOG_BYTES: u64 = 512 * 1024;

/// Bytes kept when the file is trimmed.
const KEEP_TAIL_BYTES: usize = 256 * 1024;

/// The shared log file, set once by [`install`].
static LOG_FILE: OnceLock<Arc<Mutex<File>>> = OnceLock::new();

/// Append bytes to the run log; a no-op before install or on any write error.
/// Logging must never break the run, so a contended lock drops the write
/// instead of blocking.
pub fn write_bytes(bytes: &[u8]) {
    if bytes.is_empty() {
        return;
    }
    if let Some(file) = LOG_FILE.get()
        && let Ok(mut file) = file.try_lock()
    {
        let _ = file.write_all(bytes);
    }
}

/// Trim the log file to its tail when it grows past the cap, starting at a
/// line boundary so the kept text starts with a whole line.
fn trim_log(path: &Path) {
    let Ok(bytes) = std::fs::read(path) else {
        return;
    };
    if (bytes.len() as u64) <= MAX_LOG_BYTES {
        return;
    }
    let start = bytes.len().saturating_sub(KEEP_TAIL_BYTES);
    let start = bytes[start..]
        .iter()
        .position(|b| *b == b'\n')
        .map(|p| start + p + 1)
        .unwrap_or(start);
    let _ = std::fs::write(path, &bytes[start..]);
}

/// Write every panic, with its backtrace, to the run log before the default
/// handling. With `panic = "abort"` the process dies right after, so the file
/// is the only record of what happened. Follows the desktop hook, minus the
/// message box: the phone has no window to show it in.
fn install_panic_hook() {
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let thread = std::thread::current();
        let name = thread.name().unwrap_or("unnamed");
        let what = info
            .payload()
            .downcast_ref::<&str>()
            .copied()
            .or_else(|| info.payload().downcast_ref::<String>().map(String::as_str))
            .unwrap_or("(no message)");
        let at = info
            .location()
            .map(|l| format!(" at {}:{}", l.file(), l.line()))
            .unwrap_or_default();
        let backtrace = std::backtrace::Backtrace::force_capture();
        let text = format!("\npanic on thread '{name}': {what}{at}\n{backtrace}\n");
        write_bytes(text.as_bytes());
        previous(info);
    }));
}

/// Install the run log: trim the old file, open it for append, tee the
/// tracing subscriber to logcat and the file, and hook panics into the file.
/// Inert after the first call.
pub fn install(files_dir: &str) {
    if files_dir.is_empty() {
        return;
    }
    static INSTALL: std::sync::Once = std::sync::Once::new();
    INSTALL.call_once(|| {
        let path = PathBuf::from(files_dir).join(LOG_FILE_NAME);
        trim_log(&path);
        if let Ok(file) = File::options().create(true).append(true).open(&path) {
            let _ = LOG_FILE.set(Arc::new(Mutex::new(file)));
        }
        install_panic_hook();
        init_subscriber();
    });
}

/// Install the fmt subscriber writing to logcat and the run log; inert after
/// the first call.
fn init_subscriber() {
    let _ = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::INFO)
        .with_writer(MakeTeeWriter)
        .try_init();
}

/// Writer that tees one event to logcat and to the run log file. The fmt
/// layer drops the writer at the end of each event, so the logcat side flushes
/// on drop like before; the file side writes straight through.
struct TeeWriter {
    #[cfg(target_os = "android")]
    logcat: logcat::LogcatWriter,
    file: Option<Arc<Mutex<File>>>,
}

impl Write for TeeWriter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        #[cfg(target_os = "android")]
        let _ = self.logcat.write(bytes);
        if let Some(file) = &self.file
            && let Ok(mut file) = file.try_lock()
        {
            let _ = file.write_all(bytes);
        }
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        #[cfg(target_os = "android")]
        let _ = self.logcat.flush();
        Ok(())
    }
}

impl Drop for TeeWriter {
    fn drop(&mut self) {
        let _ = self.flush();
    }
}

struct MakeTeeWriter;

impl<'a> MakeWriter<'a> for MakeTeeWriter {
    type Writer = TeeWriter;

    fn make_writer(&'a self) -> TeeWriter {
        TeeWriter {
            #[cfg(target_os = "android")]
            logcat: logcat::LogcatWriter {
                buf: Vec::new(),
                prio: logcat::LOG_INFO,
            },
            file: LOG_FILE.get().cloned(),
        }
    }

    fn make_writer_for(&'a self, _meta: &tracing::Metadata<'_>) -> TeeWriter {
        TeeWriter {
            #[cfg(target_os = "android")]
            logcat: logcat::LogcatWriter {
                buf: Vec::new(),
                prio: logcat::level_prio(_meta.level()),
            },
            file: LOG_FILE.get().cloned(),
        }
    }
}

/// Logcat writer for the tracing subscriber: one event line per
/// `__android_log_write` call. Mirrors the desktop capture writer:
/// line-buffered, flushed on drop because the fmt layer drops the
/// writer at the end of each event rather than flushing it.
#[cfg(target_os = "android")]
mod logcat {
    use std::io::Write;

    // Android log priorities (android/log.h); libc exposes no constants
    // for them.
    pub(super) const LOG_VERBOSE: libc::c_int = 2;
    pub(super) const LOG_DEBUG: libc::c_int = 3;
    pub(super) const LOG_INFO: libc::c_int = 4;
    pub(super) const LOG_WARN: libc::c_int = 5;
    pub(super) const LOG_ERROR: libc::c_int = 6;

    #[link(name = "log")]
    unsafe extern "C" {
        // NOT in libc 0.2.186: declared here like gfx.rs declares the
        // native-window functions.
        fn __android_log_write(
            prio: libc::c_int,
            tag: *const libc::c_char,
            text: *const libc::c_char,
        ) -> libc::c_int;
    }

    pub(super) fn level_prio(level: &tracing::Level) -> libc::c_int {
        match *level {
            tracing::Level::ERROR => LOG_ERROR,
            tracing::Level::WARN => LOG_WARN,
            tracing::Level::INFO => LOG_INFO,
            tracing::Level::DEBUG => LOG_DEBUG,
            tracing::Level::TRACE => LOG_VERBOSE,
        }
    }

    pub(super) struct LogcatWriter {
        pub(super) buf: Vec<u8>,
        pub(super) prio: libc::c_int,
    }

    impl Write for LogcatWriter {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.buf.extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            if self.buf.is_empty() {
                return Ok(());
            }
            let text = String::from_utf8_lossy(&self.buf);
            let text = text.trim_end();
            if !text.is_empty() {
                let line = std::ffi::CString::new(text)
                    .unwrap_or_else(|_| std::ffi::CString::new("invalid log line").unwrap());
                unsafe {
                    __android_log_write(self.prio, c"vitaslop".as_ptr(), line.as_ptr());
                }
            }
            self.buf.clear();
            Ok(())
        }
    }

    impl Drop for LogcatWriter {
        fn drop(&mut self) {
            let _ = self.flush();
        }
    }
}
