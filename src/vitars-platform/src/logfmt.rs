//! The structured run-log file format shared by the native front ends.
//!
//! One record is one physical line:
//!
//! `2026-12-17T18:12:47.806Z +000012.345 INFO  [status] [vitars-guest] message key=value`
//!
//! The columns are UTC time, elapsed seconds since the session header,
//! level, category, emitting thread, message, then any structured fields.
//! A multi-line message keeps its line breaks as continuation records with
//! the same columns and a `|` before the continued text, so a fault summary
//! or backtrace stays readable without breaking line-oriented tools.
//! Terminal colour codes are removed and other control characters are
//! escaped: a log file is evidence to share and search, not a terminal.

use std::fmt::Write as _;
use std::sync::OnceLock;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use tracing::field::{Field, Visit};

/// Version of the file format written in every session header.
pub const FORMAT_VERSION: u32 = 1;

static SESSION_START: OnceLock<Instant> = OnceLock::new();

/// Mark the start of this process's log session. Later calls are ignored,
/// so the elapsed column keeps one origin for the whole run.
pub fn mark_session_start() {
    let _ = SESSION_START.set(Instant::now());
}

/// Milliseconds since [`mark_session_start`], or zero before it is called.
pub fn elapsed_ms() -> u64 {
    SESSION_START
        .get()
        .map_or(0, |start| start.elapsed().as_millis() as u64)
}

/// Current Unix time in milliseconds, for a record being written now.
pub fn unix_ms_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

/// One structured log record. `fields` are written after the message in
/// the order given, as `key=value` pairs.
pub struct Record<'a> {
    pub unix_ms: u64,
    pub elapsed_ms: u64,
    pub level: tracing::Level,
    pub category: &'a str,
    pub thread: &'a str,
    pub message: &'a str,
    pub fields: &'a [(String, String)],
}

/// Format one record, ending with a newline. Multi-line messages become
/// one first line plus `|` continuation lines with the same columns.
pub fn format_record(record: &Record<'_>) -> String {
    let prefix = format!(
        "{} +{:06}.{:03} {:<5} [{}] [{}]",
        utc_timestamp(record.unix_ms),
        record.elapsed_ms / 1000,
        record.elapsed_ms % 1000,
        record.level,
        category_token(record.category),
        thread_token(record.thread),
    );
    let message = clean_text(record.message);
    let mut lines = message.trim_end_matches('\n').split('\n');
    let first = lines.next().unwrap_or_default();
    let mut out = String::new();
    out.push_str(&prefix);
    if !first.is_empty() {
        out.push(' ');
        out.push_str(first);
    }
    for (key, value) in record.fields {
        out.push(' ');
        out.push_str(&field_token(key));
        out.push('=');
        out.push_str(&field_value(value));
    }
    out.push('\n');
    for line in lines {
        out.push_str(&prefix);
        out.push_str(" |");
        if !line.is_empty() {
            out.push(' ');
            out.push_str(line);
        }
        out.push('\n');
    }
    out
}

/// Format a record stamped with the current time and session elapsed time.
pub fn format_now(
    level: tracing::Level,
    category: &str,
    thread: &str,
    message: &str,
    fields: &[(String, String)],
) -> String {
    format_record(&Record {
        unix_ms: unix_ms_now(),
        elapsed_ms: elapsed_ms(),
        level,
        category,
        thread,
        message,
        fields,
    })
}

/// The header that opens a session in the log file: two comment lines
/// naming the format and columns, then the session record itself. The
/// file may append across launches, so every session writes its own.
pub fn session_header(
    unix_ms: u64,
    version: &str,
    pid: u32,
    platform: &str,
    arch: &str,
    fields: &[(String, String)],
) -> String {
    let mut all = vec![
        ("version".to_string(), version.to_string()),
        ("pid".to_string(), pid.to_string()),
        ("platform".to_string(), platform.to_string()),
        ("arch".to_string(), arch.to_string()),
    ];
    all.extend(fields.iter().cloned());
    let mut out = format!(
        "# vitars run log format {FORMAT_VERSION}\n\
         # columns: utc elapsed_s level [category] [thread] message fields\n"
    );
    out.push_str(&format_record(&Record {
        unix_ms,
        elapsed_ms: 0,
        level: tracing::Level::INFO,
        category: "session",
        thread: &current_thread_label(),
        message: "session started",
        fields: &all,
    }));
    out
}

/// Category for a `tracing` target: the project's own targets lose their
/// prefix (`vitars::gxm` files as `gxm`); anything else keeps its full
/// name with `::` folded to dots.
pub fn category_for_target(target: &str) -> String {
    let name = target.strip_prefix("vitars::").unwrap_or(target);
    if name.is_empty() {
        "host".to_string()
    } else {
        name.replace("::", ".")
    }
}

/// Label for the calling thread: its name when it has one, else its id.
pub fn current_thread_label() -> String {
    let thread = std::thread::current();
    match thread.name() {
        Some(name) if !name.is_empty() => name.to_string(),
        _ => {
            let id = format!("{:?}", thread.id());
            let digits: String = id.chars().filter(char::is_ascii_digit).collect();
            if digits.is_empty() {
                "unnamed".to_string()
            } else {
                format!("thread-{digits}")
            }
        }
    }
}

/// Format a `tracing` event as one structured record. The event's
/// `message` field becomes the message column; every other field follows
/// as a `key=value` pair in declaration order.
pub fn format_tracing_event(event: &tracing::Event<'_>) -> String {
    let mut collected = Collected::default();
    event.record(&mut collected);
    let meta = event.metadata();
    format_now(
        *meta.level(),
        &category_for_target(meta.target()),
        &current_thread_label(),
        &collected.message,
        &collected.fields,
    )
}

#[derive(Default)]
struct Collected {
    message: String,
    fields: Vec<(String, String)>,
}

impl Collected {
    fn push(&mut self, field: &Field, value: String) {
        if field.name() == "message" {
            self.message = value;
        } else {
            self.fields.push((field.name().to_string(), value));
        }
    }
}

impl Visit for Collected {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        self.push(field, format!("{value:?}"));
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        self.push(field, value.to_string());
    }

    fn record_i64(&mut self, field: &Field, value: i64) {
        self.push(field, value.to_string());
    }

    fn record_u64(&mut self, field: &Field, value: u64) {
        self.push(field, value.to_string());
    }

    fn record_bool(&mut self, field: &Field, value: bool) {
        self.push(field, value.to_string());
    }

    fn record_f64(&mut self, field: &Field, value: f64) {
        self.push(field, value.to_string());
    }

    fn record_error(&mut self, field: &Field, value: &(dyn std::error::Error + 'static)) {
        self.push(field, value.to_string());
    }
}

/// `YYYY-MM-DDTHH:MM:SS.mmmZ`, UTC, from Unix milliseconds.
pub fn utc_timestamp(unix_ms: u64) -> String {
    let secs = unix_ms / 1000;
    let (h, m, s) = ((secs / 3600) % 24, (secs / 60) % 60, secs % 60);
    // Days since 1970-01-01 to a civil date (Howard Hinnant's algorithm).
    let z = (secs / 86_400) as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let mo = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(mo <= 2);
    format!(
        "{y:04}-{mo:02}-{d:02}T{h:02}:{m:02}:{s:02}.{:03}Z",
        unix_ms % 1000
    )
}

// Category as one bracketed token.
fn category_token(category: &str) -> String {
    let token: String = category
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '-'
            }
        })
        .collect();
    if token.is_empty() {
        "host".to_string()
    } else {
        token
    }
}

// Thread label as one bracketed token.
fn thread_token(thread: &str) -> String {
    category_token(thread)
}

// Field key as one token.
fn field_token(key: &str) -> String {
    let token: String = key
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect();
    if token.is_empty() {
        "field".to_string()
    } else {
        token
    }
}

// Field value, quoted when it could blur the key=value shape.
fn field_value(value: &str) -> String {
    let clean = strip_terminal_codes(value);
    let bare = !clean.is_empty()
        && clean
            .chars()
            .all(|c| {
                !c.is_whitespace() && !c.is_control() && !matches!(c, '"' | '\\' | '=' | '[' | ']')
            });
    if bare {
        return clean;
    }
    let mut out = String::with_capacity(clean.len() + 2);
    out.push('"');
    for c in clean.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {
                let _ = write!(out, "\\u{{{:x}}}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Text with terminal colour codes removed and other control characters
/// escaped. Newlines survive: they become continuation lines. Carriage
/// returns at line ends are dropped, elsewhere escaped.
fn clean_text(text: &str) -> String {
    let stripped = strip_terminal_codes(text);
    let mut out = String::with_capacity(stripped.len());
    let mut chars = stripped.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\n' => out.push('\n'),
            '\r' => {
                if chars.peek() != Some(&'\n') {
                    out.push_str("\\r");
                }
            }
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {
                let _ = write!(out, "\\u{{{:x}}}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

// Terminal colour/style and string sequences removed; everything else
// kept as written.
fn strip_terminal_codes(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '\u{1b}' {
            out.push(c);
            continue;
        }
        match chars.peek() {
            // Colour/style sequence: ESC [ ... <letter>.
            Some('[') => {
                chars.next();
                for c in chars.by_ref() {
                    if c.is_ascii_alphabetic() {
                        break;
                    }
                }
            }
            // String sequence: ESC ] ... BEL or ESC \.
            Some(']') => {
                chars.next();
                let mut escaped = false;
                for c in chars.by_ref() {
                    if c == '\u{7}' || (escaped && c == '\\') {
                        break;
                    }
                    escaped = c == '\u{1b}';
                }
            }
            _ => out.push_str("\\u{1b}"),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(message: &str, fields: &[(String, String)]) -> String {
        format_record(&Record {
            unix_ms: 1_791_035_486_827,
            elapsed_ms: 12_345,
            level: tracing::Level::INFO,
            category: "status",
            thread: "vitars-guest",
            message,
            fields,
        })
    }

    #[test]
    fn a_record_has_stable_columns() {
        assert_eq!(
            record("guest worker ready", &[]),
            "2026-10-03T13:51:26.827Z +000012.345 INFO  [status] [vitars-guest] guest worker ready\n"
        );
        assert_eq!(utc_timestamp(0), "1970-01-01T00:00:00.000Z");
    }

    #[test]
    fn multiline_messages_continue_with_the_same_columns() {
        let out = record("fault summary: 1 fault(s)\nfault [system] at app0:/x", &[]);
        let lines: Vec<&str> = out.lines().collect();
        assert_eq!(lines.len(), 2);
        assert!(lines[0].ends_with("fault summary: 1 fault(s)"));
        assert!(lines[1].contains("INFO  [status] [vitars-guest] | fault [system]"));
    }

    #[test]
    fn colour_codes_and_controls_never_reach_the_file() {
        let out = record("\u{1b}[31mred\u{1b}[0m\ttext\u{7}\r\nnext", &[]);
        assert!(!out.contains('\u{1b}'));
        assert!(out.contains("red\\ttext\\u{7}"));
        assert!(out.contains("| next"));
    }

    #[test]
    fn fields_keep_their_shape() {
        let fields = vec![
            ("handle".to_string(), "0x10".to_string()),
            ("path".to_string(), "app0:/a b.txt".to_string()),
            ("empty".to_string(), String::new()),
            ("note".to_string(), "a\tb\u{7}".to_string()),
        ];
        let out = record("opened", &fields);
        assert!(
            out.ends_with(
                "opened handle=0x10 path=\"app0:/a b.txt\" empty=\"\" note=\"a\\tb\\u{7}\"\n"
            ),
            "{out}"
        );
    }

    #[test]
    fn categories_come_from_targets() {
        assert_eq!(category_for_target("vitars::gxm"), "gxm");
        assert_eq!(category_for_target("vitars_gpu::device"), "vitars_gpu.device");
        assert_eq!(category_for_target(""), "host");
    }

    #[test]
    fn a_session_header_names_the_format_and_the_run() {
        let header = session_header(
            0,
            "0.1.0",
            42,
            "android",
            "aarch64",
            &[("max_level".to_string(), "info".to_string())],
        );
        assert!(header.starts_with("# vitars run log format 1\n# columns:"));
        assert!(header.contains("[session]"));
        assert!(header.contains("session started version=0.1.0 pid=42 platform=android arch=aarch64 max_level=info"));
    }

    #[test]
    fn tracing_fields_become_message_and_pairs() {
        struct Capture(std::sync::Mutex<Vec<String>>);
        impl tracing::Subscriber for Capture {
            fn enabled(&self, _: &tracing::Metadata<'_>) -> bool {
                true
            }
            fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
                tracing::span::Id::from_u64(1)
            }
            fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
            fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
            fn event(&self, event: &tracing::Event<'_>) {
                self.0.lock().unwrap().push(format_tracing_event(event));
            }
            fn enter(&self, _: &tracing::span::Id) {}
            fn exit(&self, _: &tracing::span::Id) {}
        }
        let capture = std::sync::Arc::new(Capture(std::sync::Mutex::new(Vec::new())));
        tracing::subscriber::with_default(capture.clone(), || {
            tracing::warn!(target: "vitars::gxm", handle = "0x10", count = 3, "drawn {}", "frame");
        });
        let lines = capture.0.lock().unwrap();
        assert_eq!(lines.len(), 1);
        assert!(lines[0].contains("WARN  [gxm]"), "{}", lines[0]);
        assert!(lines[0].contains("drawn frame handle=0x10 count=3"), "{}", lines[0]);
    }
}
