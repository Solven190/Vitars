//! Run log for the Android port: every tracing event, every guest print and
//! every panic goes to one file the Diagnostics screen can share, so a fault
//! that kills the process still leaves its cause behind.
//!
//! The file lives in the app files dir (`vitaslop.log`), capped at
//! [`MAX_LOG_BYTES`]: on install and during the run the head is dropped when
//! it grows past the cap, keeping the tail (the most recent run, panic
//! included). Logcat keeps receiving the same events.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use tracing_subscriber::fmt::MakeWriter;

/// Log file name inside the app files dir.
pub const LOG_FILE_NAME: &str = "vitaslop.log";

/// Cap on the log file; past it the head is dropped, keeping the tail.
const MAX_LOG_BYTES: u64 = 512 * 1024;

/// Bytes kept when the file is trimmed.
const KEEP_TAIL_BYTES: usize = 256 * 1024;

// Log file and its tracked length.
struct LogState {
    file: File,
    len: u64,
}

/// The shared log file, set once by [`install`].
static LOG_FILE: OnceLock<Arc<Mutex<LogState>>> = OnceLock::new();

/// Append bytes to the run log; a no-op before install or on any write error.
/// Logging must never break the run, so a contended lock drops the write
/// instead of blocking.
pub fn write_bytes(bytes: &[u8]) {
    if bytes.is_empty() {
        return;
    }
    if let Some(file) = LOG_FILE.get()
        && let Ok(mut state) = file.try_lock()
    {
        append_capped(&mut state, bytes);
    }
}

// First whole-line offset.
fn line_boundary(bytes: &[u8]) -> usize {
    bytes
        .iter()
        .position(|b| *b == b'\n')
        .map(|p| p + 1)
        .unwrap_or(0)
}

// Tail read.
fn read_tail(file: &mut File, len: u64) -> std::io::Result<Vec<u8>> {
    let keep = len.min(KEEP_TAIL_BYTES as u64) as usize;
    let mut tail = vec![0; keep];
    file.seek(SeekFrom::Start(len - keep as u64))?;
    file.read_exact(&mut tail)?;
    Ok(tail)
}

// In-place rotation to the tail.
fn rotate_to_tail(state: &mut LogState) -> std::io::Result<()> {
    let tail = read_tail(&mut state.file, state.len)?;
    let tail = &tail[line_boundary(&tail)..];
    state.file.seek(SeekFrom::Start(0))?;
    state.file.write_all(tail)?;
    state.file.set_len(tail.len() as u64)?;
    state.file.seek(SeekFrom::Start(tail.len() as u64))?;
    state.len = tail.len() as u64;
    Ok(())
}

// Rotation past the cap.
fn rotate_log(state: &mut LogState) -> std::io::Result<()> {
    if state.len <= MAX_LOG_BYTES {
        return Ok(());
    }
    rotate_to_tail(state)
}

// Length resync after an error.
fn resync_log(state: &mut LogState) {
    if let Ok(len) = state.file.seek(SeekFrom::End(0)) {
        state.len = len;
    }
}

// Capped append; caller holds the lock.
fn append_capped(state: &mut LogState, bytes: &[u8]) {
    if bytes.is_empty() {
        return;
    }
    // Only the tail of a huge write can survive rotation.
    let sliced = state.len.saturating_add(bytes.len() as u64) > MAX_LOG_BYTES
        && bytes.len() > KEEP_TAIL_BYTES;
    let bytes = if sliced {
        &bytes[bytes.len() - KEEP_TAIL_BYTES..]
    } else {
        bytes
    };
    if state.file.write_all(bytes).is_err() {
        resync_log(state);
        return;
    }
    state.len = state.len.saturating_add(bytes.len() as u64);
    if (sliced || state.len > MAX_LOG_BYTES) && rotate_to_tail(state).is_err() {
        resync_log(state);
    }
}

/// Trim the log file to its tail when it grows past the cap, starting at a
/// line boundary so the kept text starts with a whole line. Only the tail
/// is read, however large the file grew.
fn trim_log(path: &Path) {
    let Ok(file) = File::options().read(true).write(true).open(path) else {
        return;
    };
    let Ok(len) = file.metadata().map(|meta| meta.len()) else {
        return;
    };
    let mut state = LogState { file, len };
    let _ = rotate_log(&mut state);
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
        // Read/write, not append: rotation rewrites the head in place.
        if let Ok(mut file) = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            && let Ok(len) = file.seek(SeekFrom::End(0))
        {
            let mut state = LogState { file, len };
            if rotate_log(&mut state).is_err() {
                resync_log(&mut state);
            }
            let _ = LOG_FILE.set(Arc::new(Mutex::new(state)));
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
    file: Option<Arc<Mutex<LogState>>>,
}

impl Write for TeeWriter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        #[cfg(target_os = "android")]
        let _ = self.logcat.write(bytes);
        if let Some(file) = &self.file
            && let Ok(mut state) = file.try_lock()
        {
            append_capped(&mut state, bytes);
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

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_path(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "vitaslop-logging-{name}-{}-{}.log",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ))
    }

    fn line(index: usize) -> String {
        format!("line {index:06} {}\n", "x".repeat(48))
    }

    fn lines(count: usize) -> String {
        (0..count).map(line).collect()
    }

    fn open_state(path: &Path) -> LogState {
        let mut file = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)
            .unwrap();
        let len = file.seek(SeekFrom::End(0)).unwrap();
        LogState { file, len }
    }

    // Bounded tail at a line boundary.
    fn assert_tail(path: &Path, count: usize, cap: u64) {
        let bytes = std::fs::read(path).unwrap();
        assert!(
            bytes.len() as u64 <= cap,
            "size {} over cap {cap}",
            bytes.len()
        );
        assert!(bytes.starts_with(b"line "), "kept text starts mid-line");
        assert!(
            bytes.ends_with(line(count - 1).as_bytes()),
            "last line lost"
        );
        assert!(
            !bytes
                .windows(line(0).len())
                .any(|window| window == line(0).as_bytes()),
            "first line kept"
        );
    }

    #[test]
    fn append_past_cap_stays_bounded_and_keeps_tail() {
        let path = temp_path("append");
        let count = 20_000;
        let mut state = open_state(&path);
        for chunk in lines(count).as_bytes().chunks(4096) {
            append_capped(&mut state, chunk);
            assert!(state.len <= MAX_LOG_BYTES, "len {} over cap", state.len);
        }
        assert_eq!(state.len, std::fs::metadata(&path).unwrap().len());
        drop(state);
        assert_tail(&path, count, MAX_LOG_BYTES);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn huge_single_append_stays_bounded_and_keeps_tail() {
        let path = temp_path("huge-append");
        let count = 40_000;
        let mut state = open_state(&path);
        append_capped(&mut state, lines(count).as_bytes());
        assert!(state.len <= KEEP_TAIL_BYTES as u64);
        drop(state);
        assert_tail(&path, count, KEEP_TAIL_BYTES as u64);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn trim_huge_file_keeps_tail() {
        let path = temp_path("trim");
        let count = 100_000;
        std::fs::write(&path, lines(count)).unwrap();
        assert!(std::fs::metadata(&path).unwrap().len() > MAX_LOG_BYTES);
        trim_log(&path);
        assert_tail(&path, count, KEEP_TAIL_BYTES as u64);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn trim_under_cap_keeps_file() {
        let path = temp_path("trim-small");
        std::fs::write(&path, lines(10)).unwrap();
        trim_log(&path);
        assert_eq!(std::fs::read(&path).unwrap(), lines(10).as_bytes());
        let _ = std::fs::remove_file(&path);
    }
}
