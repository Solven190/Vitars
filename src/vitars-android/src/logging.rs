//! Run log for the Android port: every tracing event, every guest print,
//! every panic and (on Android) everything written to native stderr goes
//! to one file the Diagnostics screen can share, so a fault that kills
//! the process still leaves its cause behind. Native stderr matters
//! because Dynarmic diagnostics and C/C++ asserts write there, where
//! only logcat would otherwise see them.
//!
//! The file lives in the app files dir (`vitars.log`), capped at
//! [`MAX_LOG_BYTES`]: on install and during the run the head is dropped when
//! it grows past the cap, keeping the tail (the most recent run, panic
//! included). Records use the structured format in
//! `vitars_platform::logfmt` - stable columns, no terminal colour codes,
//! guest output, native stderr and panics filed under their own
//! categories. Logcat keeps receiving the same tracing events in its
//! usual plain layout.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use tracing_subscriber::Layer;
use tracing_subscriber::filter::LevelFilter;
use tracing_subscriber::fmt::format::{FormatEvent, Writer};
use tracing_subscriber::fmt::{FmtContext, MakeWriter};
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::registry::LookupSpan;
use tracing_subscriber::util::SubscriberInitExt;
use vitars_platform::logfmt;

/// Log file name inside the app files dir.
pub const LOG_FILE_NAME: &str = "vitars.log";

/// Cap on the log file; past it the head is dropped, keeping the tail.
const MAX_LOG_BYTES: u64 = 512 * 1024;

/// Bytes kept when the file is trimmed.
const KEEP_TAIL_BYTES: usize = 256 * 1024;

// Log file, its tracked length, and guest output not yet line-complete.
struct LogState {
    file: File,
    len: u64,
    guest_pending: Vec<u8>,
}

/// The shared log file, set once by [`install`].
static LOG_FILE: OnceLock<Arc<Mutex<LogState>>> = OnceLock::new();

/// Append already-formatted records to the run log; a no-op before
/// install or on any write error. Logging must never break the run, so a
/// contended lock drops the write instead of blocking.
fn write_records(bytes: &[u8]) {
    if bytes.is_empty() {
        return;
    }
    if let Some(file) = LOG_FILE.get()
        && let Ok(mut state) = file.try_lock()
    {
        append_capped(&mut state, bytes);
    }
}

// One guest-output line as a structured record.
fn guest_record(line: &[u8], partial: bool) -> String {
    let fields = if partial {
        vec![("partial".to_string(), "true".to_string())]
    } else {
        Vec::new()
    };
    logfmt::format_now(
        tracing::Level::INFO,
        "guest",
        "guest-output",
        &String::from_utf8_lossy(line),
        &fields,
    )
}

/// File guest console output as structured records, one per line. A
/// partial line is held until its newline arrives or
/// [`flush_guest_bytes`] is called, so a print split across scheduler
/// chunks still lands as one record.
pub fn write_guest_bytes(bytes: &[u8]) {
    if bytes.is_empty() {
        return;
    }
    if let Some(file) = LOG_FILE.get()
        && let Ok(mut state) = file.try_lock()
    {
        let lines = drain_lines(&mut state.guest_pending, bytes);
        let mut records = String::new();
        for line in &lines {
            records.push_str(&guest_record(line, false));
        }
        append_capped(&mut state, records.as_bytes());
    }
}

/// File any partial guest line still held, marked `partial=true`. Called
/// before the fault summary and a panic record, so the guest's last words
/// are in the file ahead of the verdict on them.
pub fn flush_guest_bytes() {
    if let Some(file) = LOG_FILE.get()
        && let Ok(mut state) = file.try_lock()
        && !state.guest_pending.is_empty()
    {
        let pending = std::mem::take(&mut state.guest_pending);
        let record = guest_record(&pending, true);
        append_capped(&mut state, record.as_bytes());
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
    let mut state = LogState {
        file,
        len,
        guest_pending: Vec::new(),
    };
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
        flush_guest_bytes();
        let text = format!("panic: {what}{at}\n{backtrace}");
        write_records(
            logfmt::format_now(
                tracing::Level::ERROR,
                "panic",
                name,
                text.trim_end(),
                &[],
            )
            .as_bytes(),
        );
        previous(info);
    }));
}

/// Install the run log: trim the old file, open it for append, write the
/// session header, send tracing events to logcat and structured records
/// to the file, and hook panics into the file. Inert after the first call.
pub fn install(files_dir: &str, version: &str) {
    if files_dir.is_empty() {
        return;
    }
    static INSTALL: std::sync::Once = std::sync::Once::new();
    let version = version.to_string();
    INSTALL.call_once(move || {
        logfmt::mark_session_start();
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
            let mut state = LogState {
                file,
                len,
                guest_pending: Vec::new(),
            };
            if rotate_log(&mut state).is_err() {
                resync_log(&mut state);
            }
            let header = logfmt::session_header(
                logfmt::unix_ms_now(),
                if version.is_empty() { "unknown" } else { &version },
                std::process::id(),
                std::env::consts::OS,
                std::env::consts::ARCH,
                &[
                    ("max_level".to_string(), "info".to_string()),
                    ("cap_bytes".to_string(), MAX_LOG_BYTES.to_string()),
                ],
            );
            append_capped(&mut state, header.as_bytes());
            let _ = LOG_FILE.set(Arc::new(Mutex::new(state)));
        }
        install_panic_hook();
        init_subscriber();
        install_stderr_capture();
    });
}

/// Longest guest or stderr line held before it is flushed in pieces, so
/// a writer that never emits a newline cannot grow the buffer without
/// bound.
const LINE_CAP: usize = 8192;

/// Split `chunk` (appended to `pending`) into complete lines without
/// their terminators. A partial tail stays in `pending`, capped at
/// [`LINE_CAP`] by flushing full pieces as lines of their own.
fn drain_lines(pending: &mut Vec<u8>, chunk: &[u8]) -> Vec<Vec<u8>> {
    pending.extend_from_slice(chunk);
    let mut lines = Vec::new();
    while let Some(pos) = pending.iter().position(|b| *b == b'\n') {
        let mut line: Vec<u8> = pending.drain(..=pos).collect();
        line.pop();
        if line.last() == Some(&b'\r') {
            line.pop();
        }
        lines.push(line);
    }
    while pending.len() > LINE_CAP {
        lines.push(pending.drain(..LINE_CAP).collect());
    }
    lines
}

/// Redirect native stderr into the run log: fd 2 becomes a pipe whose
/// reader thread files each line under the `stderr` category, appends it to the
/// log file and forwards it to logcat. Idempotent; any failure leaves
/// stderr as it was and is reported in the log. C stderr is made
/// unbuffered so an assert message reaches the pipe before an abort
/// instead of dying in a stdio buffer.
#[cfg(target_os = "android")]
fn install_stderr_capture() {
    use std::os::fd::FromRawFd;

    static INSTALL: std::sync::Once = std::sync::Once::new();
    INSTALL.call_once(|| {
        let mut fds = [0 as libc::c_int; 2];
        // SAFETY: pipe2 writes two fresh fds into `fds` on success.
        if unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) } != 0 {
            tracing::warn!(
                target: "vitars::status",
                "stderr capture: pipe failed ({})",
                std::io::Error::last_os_error()
            );
            return;
        }
        let (read_fd, write_fd) = (fds[0], fds[1]);
        // The reader first: if it cannot start, stderr stays untouched
        // (dropping the closure closes the read end).
        // SAFETY: read_fd is the fresh pipe read end, owned here.
        let reader = unsafe { File::from_raw_fd(read_fd) };
        let spawned = std::thread::Builder::new()
            .name("stderr-capture".to_string())
            .stack_size(256 * 1024)
            .spawn(move || stderr_reader(reader));
        if let Err(error) = spawned {
            // SAFETY: write_fd is still ours and not yet dup2'd.
            unsafe { libc::close(write_fd) };
            tracing::warn!(
                target: "vitars::status",
                "stderr capture: reader spawn failed ({error})"
            );
            return;
        }
        // SAFETY: write_fd is a valid fd; dup2 atomically replaces
        // fd 2, and the original is closed right after.
        if unsafe { libc::dup2(write_fd, libc::STDERR_FILENO) } < 0 {
            let error = std::io::Error::last_os_error();
            // Closing the write end gives the reader EOF, so it exits.
            unsafe { libc::close(write_fd) };
            tracing::warn!(target: "vitars::status", "stderr capture: dup2 failed ({error})");
            return;
        }
        unsafe { libc::close(write_fd) };
        // If the reader ever dies, stderr writes must fail quietly
        // instead of killing the process with SIGPIPE.
        unsafe { libc::signal(libc::SIGPIPE, libc::SIG_IGN) };
        // libc exposes no `stderr` stream for Android; bionic declares
        // it as a plain extern FILE*.
        unsafe extern "C" {
            static stderr: *mut libc::FILE;
        }
        // SAFETY: stderr is the C stream for fd 2; _IONBF with a null
        // buffer is the documented unbuffered mode.
        unsafe { libc::setvbuf(stderr, std::ptr::null_mut(), libc::_IONBF, 0) };
        tracing::info!(target: "vitars::status", "stderr captured into run log");
    });
}

#[cfg(not(target_os = "android"))]
fn install_stderr_capture() {}

/// Pipe reader: lines land in the run log as they arrive. A contended
/// log lock drops a line instead of blocking, like every other log
/// write; the reader itself never blocks a stderr writer beyond the
/// pipe buffer.
#[cfg(target_os = "android")]
fn stderr_reader(mut reader: File) {
    let mut pending: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        match reader.read(&mut chunk) {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                for line in drain_lines(&mut pending, &chunk[..n]) {
                    emit_stderr_line(&line);
                }
            }
        }
    }
    if !pending.is_empty() {
        emit_stderr_line(&pending);
    }
}

#[cfg(target_os = "android")]
fn emit_stderr_line(line: &[u8]) {
    if line.is_empty() {
        return;
    }
    let text = String::from_utf8_lossy(line);
    write_records(
        logfmt::format_now(
            tracing::Level::ERROR,
            "stderr",
            &logfmt::current_thread_label(),
            &text,
            &[],
        )
        .as_bytes(),
    );
    logcat::write_line(logcat::LOG_ERROR, c"vitars-stderr", &text);
}

/// Install the subscriber: structured records to the run log file, the
/// plain layout to logcat, both capped at INFO. Inert after the first
/// call.
fn init_subscriber() {
    let file_layer = tracing_subscriber::fmt::layer()
        .event_format(FileFormat)
        .with_ansi(false)
        .with_writer(MakeFileWriter)
        .with_filter(LevelFilter::INFO);
    let logcat_layer = tracing_subscriber::fmt::layer()
        .with_ansi(false)
        .with_writer(MakeLogcatWriter)
        .with_filter(LevelFilter::INFO);
    let _ = tracing_subscriber::registry()
        .with(file_layer)
        .with(logcat_layer)
        .try_init();
}

// Structured file records.
struct FileFormat;

impl<S, N> FormatEvent<S, N> for FileFormat
where
    S: tracing::Subscriber + for<'a> LookupSpan<'a>,
    N: for<'a> tracing_subscriber::fmt::FormatFields<'a> + 'static,
{
    fn format_event(
        &self,
        _ctx: &FmtContext<'_, S, N>,
        mut writer: Writer<'_>,
        event: &tracing::Event<'_>,
    ) -> std::fmt::Result {
        writer.write_str(&logfmt::format_tracing_event(event))
    }
}

/// Writer buffering one event's record and appending it whole, so
/// records from concurrent threads never interleave inside a line. The
/// fmt layer drops the writer at the end of each event, which is where
/// the record lands.
#[derive(Default)]
struct FileWriter {
    buf: Vec<u8>,
}

impl Write for FileWriter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.buf.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        if !self.buf.is_empty() {
            write_records(&self.buf);
            self.buf.clear();
        }
        Ok(())
    }
}

impl Drop for FileWriter {
    fn drop(&mut self) {
        let _ = self.flush();
    }
}

struct MakeFileWriter;

impl<'a> MakeWriter<'a> for MakeFileWriter {
    type Writer = FileWriter;

    fn make_writer(&'a self) -> FileWriter {
        FileWriter::default()
    }
}

/// Logcat side of the subscriber; a no-op off Android, where the host
/// build only needs the file records.
struct LogcatWriter {
    #[cfg(target_os = "android")]
    inner: logcat::LogcatWriter,
}

impl Write for LogcatWriter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        #[cfg(target_os = "android")]
        let _ = self.inner.write(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        #[cfg(target_os = "android")]
        let _ = self.inner.flush();
        Ok(())
    }
}

impl Drop for LogcatWriter {
    fn drop(&mut self) {
        let _ = self.flush();
    }
}

struct MakeLogcatWriter;

impl<'a> MakeWriter<'a> for MakeLogcatWriter {
    type Writer = LogcatWriter;

    fn make_writer(&'a self) -> LogcatWriter {
        LogcatWriter {
            #[cfg(target_os = "android")]
            inner: logcat::LogcatWriter {
                buf: Vec::new(),
                prio: logcat::LOG_INFO,
            },
        }
    }

    fn make_writer_for(&'a self, _meta: &tracing::Metadata<'_>) -> LogcatWriter {
        LogcatWriter {
            #[cfg(target_os = "android")]
            inner: logcat::LogcatWriter {
                buf: Vec::new(),
                prio: logcat::level_prio(_meta.level()),
            },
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

    pub(super) fn write_line(prio: libc::c_int, tag: &std::ffi::CStr, text: &str) {
        if text.is_empty() {
            return;
        }
        let line = std::ffi::CString::new(text)
            .unwrap_or_else(|_| std::ffi::CString::new("invalid log line").unwrap());
        // SAFETY: both pointers are valid NUL-terminated strings for
        // the duration of the call.
        unsafe {
            __android_log_write(prio, tag.as_ptr(), line.as_ptr());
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
            write_line(self.prio, c"vitars", text.trim_end());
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
            "vitars-logging-{name}-{}-{}.log",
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
        LogState {
            file,
            len,
            guest_pending: Vec::new(),
        }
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
    fn stderr_lines_split_across_chunks_and_cap() {
        let mut pending = Vec::new();
        assert!(drain_lines(&mut pending, b"partial").is_empty());
        assert_eq!(
            drain_lines(&mut pending, b" line\r\nnext\nrest"),
            vec![b"partial line".to_vec(), b"next".to_vec()]
        );
        assert_eq!(pending, b"rest");
        // A newline-free flood flushes in capped pieces, never grows.
        let flood = vec![b'x'; LINE_CAP * 2 + 10];
        let lines = drain_lines(&mut pending, &flood);
        assert!(lines.iter().all(|line| line.len() <= LINE_CAP));
        assert!(pending.len() <= LINE_CAP);
    }

    #[test]
    fn guest_lines_are_structured_records() {
        let record = guest_record(b"hello \x1b[31mworld\x1b[0m", false);
        assert!(record.contains("INFO  [guest] [guest-output] hello world"), "{record}");
        assert!(!record.contains('\u{1b}'));
        assert!(guest_record(b"tail", true).contains("tail partial=true"));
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
