//! The index of `VITARS_*` environment knobs - GENERATED from the source that
//! reads them, and checked against it by a test.
//!
//! # Why generated
//! There are well over a hundred of these knobs spread across six crates, and until
//! now the only way to find one was to grep the source, repeatedly, having first
//! guessed what it might be called. A hand-written index would answer that once and
//! then rot: the next knob added would not be in it, and an index that is silently
//! incomplete is worse than none, because you stop grepping and conclude the knob
//! does not exist.
//!
//! So the index is DERIVED. [`scan_sources`] finds every `VITARS_*` literal in the
//! workspace and pairs it with the doc comment above the function that reads it (the
//! house style is one small documented helper per knob), and
//! [`index_is_current`](tests::index_is_current) fails if the checked-in `knobs.md`
//! does not match what the source says today. Adding a knob therefore *requires*
//! regenerating the index, and the index cannot describe a knob that no longer
//! exists.
//!
//! Regenerate after adding or removing a knob:
//!
//! ```text
//! VITARS_BLESS_KNOBS=1 cargo test -p vitars-core --lib knobs
//! ```

/// The generated knob index, embedded so any binary can print it (`--list-knobs`)
/// without needing the repository on disk.
pub const INDEX: &str = include_str!("../../../../docs/knobs.md");

// The override table itself lives in `vitars-platform`, the crate BELOW this one:
// the renderer reads `VITARS_GXP_LIVE` from there, and it cannot reach a table owned
// by the runtime. Re-exported here so the name `knobs::set_override` still resolves and
// this module stays the single place to look for anything knob-shaped.
pub use vitars_platform::knobs::{
    OVERRIDABLE, flag, flag_or, log_filter, set_override, var, var_os,
};

/// One environment knob: its name, where it is read, and the first line of the doc
/// comment attached to the code that reads it.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Knob {
    pub name: String,
    /// Workspace-relative path of the first file that reads it. The FILE and not a line: a
    /// line number goes stale whenever anything above the read moves, which made the index
    /// fail (and CI with it) on edits that changed no knob at all. The name is unique, so a
    /// grep finds the read in one step anyway.
    pub file: String,
    /// A one-line summary lifted from the nearest preceding doc comment, or empty
    /// when the read site carries none.
    pub summary: String,
    /// How well this site documents the knob, best first, as
    /// (the read's own doc names it, some doc names it, it is a read, it has any
    /// summary). Only used to pick between several sites mentioning the same knob.
    tier: (bool, bool, bool, bool),
}

/// Every `VITARS_*` knob read anywhere under `root`, sorted by name.
///
/// A knob is a `VITARS_`-prefixed identifier appearing in the source. Prefix
/// fragments (a name built by concatenation, e.g. a `VITARS_WATCH_` stem) are kept
/// as-is and marked by their trailing underscore rather than dropped - a reader
/// hunting for the knob needs to know the stem exists.
pub fn scan_sources(root: &std::path::Path) -> Vec<Knob> {
    let mut found: std::collections::BTreeMap<String, Knob> = std::collections::BTreeMap::new();
    let mut best_doc: std::collections::BTreeMap<String, Knob> =
        std::collections::BTreeMap::new();
    for path in rust_sources(root) {
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        let rel = path
            .strip_prefix(root)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");
        let lines: Vec<&str> = text.lines().collect();
        for (i, line) in lines.iter().enumerate() {
            // The index describes knobs, not the machinery that indexes them - and the
            // override table names every routed knob as a bare literal, which would
            // otherwise index each one to a line that does not read it.
            if rel.ends_with("vitars-core/src/host/knobs.rs")
                || rel.ends_with("src/vitars-platform/src/knobs.rs")
            {
                continue;
            }
            for name in knob_names(line) {
                let block = doc_block(&lines, i);
                let summary = summary_clean(&block, &name);
                // A knob is often mentioned in several places (the code that reads
                // it, a host that forwards it, a comment that refers to it). Keep the
                // site whose own documentation actually talks about THIS knob - that
                // is the definition - over one that merely happens to sit under some
                // other doc comment, and prefer the read itself over a mention.
                let block_raw = block.join(" ");
                let block_names = names_knob(&block_raw, &name);
                let is_read = is_read_line(line, &name);
                let tier = (
                    is_read && block_names,
                    block_names,
                    is_read,
                    !summary.is_empty(),
                );
                let cand = Knob {
                    name: name.clone(),
                    file: rel.clone(),
                    summary,
                    tier,
                };
                match found.get(&name) {
                    Some(prev) if prev.tier >= tier => {}
                    _ => {
                        found.insert(name.clone(), cand.clone());
                    }
                }
                if !cand.summary.is_empty() {
                    match best_doc.get(&name) {
                        Some(prev) if prev.tier >= tier => {}
                        _ => {
                            best_doc.insert(name.clone(), cand);
                        }
                    }
                }
            }
        }
    }
    // A winning site with no doc at all is worse than a documented one: take the
    // summary from the best documented candidate for that knob, but keep the
    // winner's file - that is where the knob is read.
    for (name, knob) in found.iter_mut() {
        if knob.summary.is_empty()
            && let Some(doc) = best_doc.get(name)
        {
            knob.summary = doc.summary.clone();
        }
    }
    found.into_values().collect()
}

/// Whether `line` is the read of `name`: the quoted name next to a knob read call.
fn is_read_line(line: &str, name: &str) -> bool {
    if !line.contains(&format!("\"{name}\"")) {
        return false;
    }
    [
        "knobs::var(",
        "knobs::flag(",
        "knobs::flag_or(",
        "knobs::var_os(",
        "std::env::var(",
        "std::env::var_os(",
    ]
    .iter()
    .any(|call| line.contains(call))
}

/// Every `VITARS_*` identifier on one line.
fn knob_names(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = line.as_bytes();
    let mut i = 0;
    while let Some(at) = line[i..].find("VITARS_") {
        let start = i + at;
        let mut end = start;
        while end < bytes.len()
            && (bytes[end].is_ascii_uppercase()
                || bytes[end].is_ascii_digit()
                || bytes[end] == b'_')
        {
            end += 1;
        }
        // `VITARS_` with NOTHING after the underscore is not a knob name - it is the
        // wildcard `VITARS_*` a doc comment uses to talk about knobs in general. Indexing
        // it produced a phantom row in `knobs.md` named `VITARS_`, whose summary was
        // whatever doc comment happened to sit above the mention. The comment that warns
        // about this hazard was itself the thing generating it.
        if end > start + "VITARS_".len() {
            out.push(line[start..end].to_string());
        }
        i = end.max(start + 1);
    }
    out
}

/// The doc comment above the item containing line `at`: the contiguous `///` block
/// the line sits in or under. Walks back over code to the nearest `///` block; in this
/// codebase that block is the knob's own documentation.
fn doc_block<'a>(lines: &[&'a str], at: usize) -> Vec<&'a str> {
    // Do not wander more than a small item's worth of lines: a match arm deep inside
    // a long function would otherwise inherit a doc comment from far above and
    // describe the wrong thing.
    const MAX_LOOKBACK: usize = 40;
    let lo = at.saturating_sub(MAX_LOOKBACK);
    let mut doc_end = None;
    for i in (lo..=at).rev() {
        if lines[i].trim_start().starts_with("///") {
            doc_end = Some(i);
            break;
        }
    }
    let Some(end) = doc_end else {
        return Vec::new();
    };
    // A mention can sit in the middle of its own block, with the sentence it names
    // continuing below it: take the whole contiguous block, not just the part above.
    let mut end = end;
    while end + 1 < lines.len() && lines[end + 1].trim_start().starts_with("///") {
        end += 1;
    }
    let mut start = end;
    while start > 0 && lines[start - 1].trim_start().starts_with("///") {
        start -= 1;
    }
    lines[start..=end].to_vec()
}

/// One `///` line without its marker, or any other line trimmed.
fn strip_doc(line: &str) -> &str {
    let t = line.trim_start();
    match t.strip_prefix("///") {
        Some(rest) => rest.trim(),
        None => line.trim(),
    }
}

/// Split joined doc text into sentences on `.`, `!` or `?` outside backtick spans.
/// A run of 3+ backticks opens or closes a fence (no splitting inside it); a run of
/// 1-2 backticks toggles an inline code span once.
fn split_sentences(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut out: Vec<String> = Vec::new();
    let mut cur: Vec<char> = Vec::new();
    let mut in_tick = false;
    let mut in_fence = false;
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        if ch == '`' {
            let mut j = i;
            while j < chars.len() && chars[j] == '`' {
                j += 1;
            }
            let run = j - i;
            cur.extend_from_slice(&chars[i..j]);
            if run >= 3 {
                in_fence = !in_fence;
            } else {
                in_tick = !in_tick;
            }
            i = j;
            continue;
        }
        if !in_tick && !in_fence && (ch == '.' || ch == '!' || ch == '?') && i + 1 < chars.len()
        {
            // Abbreviations are not sentence ends: "e.g. 0x1a" stays one sentence.
            if ch == '.' {
                let mut k = i;
                while k > 0 && (chars[k - 1].is_alphabetic() || chars[k - 1] == '.') {
                    k -= 1;
                }
                let word: String = chars[k..i].iter().collect::<String>().to_lowercase();
                if word == "e.g" || word == "i.e" || word == "vs" {
                    cur.push(ch);
                    i += 1;
                    continue;
                }
            }
            // A sentence can end inside closers, e.g. "(... the old reading.)  The ..."
            let mut j = i + 1;
            while j < chars.len()
                && (chars[j] == ')'
                    || chars[j] == ']'
                    || chars[j] == '}'
                    || chars[j] == '\''
                    || chars[j] == '"')
            {
                j += 1;
            }
            if j < chars.len() && chars[j] == ' ' {
                cur.extend_from_slice(&chars[i..j]);
                let s: String = cur.iter().collect::<String>().trim().to_string();
                out.push(s);
                cur.clear();
                i = j + 1;
                while i < chars.len() && chars[i] == ' ' {
                    i += 1;
                }
                continue;
            }
        }
        cur.push(ch);
        i += 1;
    }
    let tail: String = cur.iter().collect::<String>().trim().to_string();
    if !tail.is_empty() {
        out.push(tail);
    }
    out.retain(|s| !s.is_empty());
    out
}

/// Whether `sentence` names `name` as a whole token: `DEST` does not match
/// `DEST_BLEND`.
fn names_knob(sentence: &str, name: &str) -> bool {
    let mut start = 0;
    while let Some(at) = sentence[start..].find(name) {
        let after = start + at + name.len();
        let ok = match sentence[after..].chars().next() {
            None => true,
            Some(c) => !(c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_'),
        };
        if ok {
            return true;
        }
        start += at + 1;
    }
    false
}

/// The knob names in `sentence`, in order, without duplicates.
fn named_knobs(sentence: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for name in knob_names(sentence) {
        if !out.contains(&name) {
            out.push(name);
        }
    }
    out
}

/// Whether `sentence` is an "arm back" note: after removing the knob name, its value
/// and parentheticals, it starts with "is the arm back" or "the arm back". Such a
/// sentence says which way the arm goes, not what the knob does.
fn is_arm_back_sentence(sentence: &str, name: &str) -> bool {
    let mut s = sentence.replace(name, "");
    // Remove `=value` runs.
    let mut cleaned = String::new();
    let mut rest = s.as_str();
    while let Some(at) = rest.find('=') {
        let after = &rest[at + 1..];
        let cut = after
            .find(|c: char| c.is_whitespace())
            .unwrap_or(after.len());
        if cut == 0 {
            // A bare `=` with no value is not a `=value` run; keep it.
            cleaned.push_str(&rest[..at + 1]);
            rest = after;
        } else {
            cleaned.push_str(&rest[..at]);
            rest = &after[cut..];
        }
    }
    cleaned.push_str(rest);
    s = cleaned;
    // Remove parentheticals, leftmost first.
    let mut no_parens = String::new();
    let mut rest = s.as_str();
    while let Some(open) = rest.find('(') {
        match rest[open..].find(')') {
            Some(close) => {
                no_parens.push_str(&rest[..open]);
                rest = &rest[open + close + 1..];
            }
            None => break,
        }
    }
    no_parens.push_str(rest);
    s = no_parens.replace('`', "");
    let s = s
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .trim_matches(|c: char| c.is_whitespace() || c == '.' || c == ',' || c == ':' || c == ';')
        .to_lowercase();
    s == "is the arm back"
        || s.starts_with("is the arm back ")
        || s.starts_with("is the arm back,")
        || s.starts_with("is the arm back:")
        || s.starts_with("is the arm back;")
        || s.starts_with("the arm back")
}

/// The block's first line, through its first sentence end.
fn summary_v0(block: &[&str]) -> String {
    let Some(first) = block.first() else {
        return String::new();
    };
    let text = strip_doc(first);
    match text.find(". ") {
        Some(p) => text[..p + 1].to_string(),
        None => text.to_string(),
    }
}

/// The block's summary for `name`: the first sentence naming the knob (a sentence
/// can span lines; the first line alone can end mid-sentence). A naming sentence
/// that is an "arm back" note takes the first sentence of its segment instead - a
/// segment ends at each arm-back sentence naming a knob, so a block documenting two
/// knobs yields each knob's own opening sentence. When no sentence names the knob,
/// the block's first sentence.
fn summary_clean(block: &[&str], name: &str) -> String {
    if block.is_empty() {
        return String::new();
    }
    let text = block
        .iter()
        .map(|ln| strip_doc(ln))
        .collect::<Vec<_>>()
        .join(" ");
    let sentences = split_sentences(&text);
    for (idx, sent) in sentences.iter().enumerate() {
        if names_knob(sent, name) {
            if is_arm_back_sentence(sent, name) {
                let mut seg_start = 0;
                for j in (0..idx).rev() {
                    let prev_names = named_knobs(&sentences[j]);
                    if let Some(first) = prev_names.first()
                        && is_arm_back_sentence(&sentences[j], first)
                    {
                        seg_start = j + 1;
                        break;
                    }
                }
                return sentences[seg_start].clone();
            }
            return sent.clone();
        }
    }
    match sentences.first() {
        Some(first) => first.clone(),
        None => summary_v0(block),
    }
}

/// Every `.rs` file under `root`, excluding build output.
pub fn rust_sources(root: &std::path::Path) -> Vec<std::path::PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for e in entries.flatten() {
            let p = e.path();
            let name = e.file_name().to_string_lossy().to_string();
            if p.is_dir() {
                if name != "target" && name != "third_party" && name != "android" && !name.starts_with('.') {
                    stack.push(p);
                }
            } else if p.extension().map(|x| x == "rs").unwrap_or(false) {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

/// Render the knob index as the markdown checked in at `docs/knobs.md`.
pub fn render_index(knobs: &[Knob]) -> String {
    let mut s = String::new();
    s.push_str("# VITARS_* environment knobs\n\n");
    s.push_str(
        "GENERATED - do not edit by hand. Regenerate with:\n\n\
         ```text\n\
         VITARS_BLESS_KNOBS=1 cargo test -p vitars-core --lib knobs\n\
         ```\n\n\
         Every knob the workspace reads, with the file that reads it and the first\n\
         line of that code's own documentation. A knob read only when a run starts\n\
         (or when its shader or pipeline is built) must be set for the whole run,\n\
         not just the frame you care about.\n\n",
    );
    s.push_str(&format!("{} knobs.\n\n", knobs.len()));
    s.push_str("| knob | read in | what it does |\n|---|---|---|\n");
    for k in knobs {
        let summary = if k.summary.is_empty() {
            "-"
        } else {
            k.summary.as_str()
        };
        // Pipes would break the table; the summaries are prose, so this is enough.
        s.push_str(&format!(
            "| `{}` | {} | {} |\n",
            k.name,
            k.file,
            summary.replace('|', "/")
        ));
    }
    s
}

/// The repository root, derived from this crate's manifest directory.
pub fn workspace_root() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(std::path::Path::parent)
        .expect("crate dir is under src/")
        .to_path_buf()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The checked-in index must describe exactly the knobs the source reads today.
    /// This is what stops the index from rotting into a confident lie - and a stale
    /// index is worse than none, because it makes a real knob look nonexistent.
    #[test]
    fn index_is_current() {
        let root = workspace_root();
        let knobs = scan_sources(&root);
        assert!(
            knobs.len() > 50,
            "the knob scan found only {} knobs - it is broken",
            knobs.len()
        );
        let rendered = render_index(&knobs);
        let path = root.join("docs/knobs.md");
        if std::env::var("VITARS_BLESS_KNOBS").is_ok() {
            std::fs::write(&path, &rendered).expect("write docs/knobs.md");
            return;
        }
        let current = std::fs::read_to_string(&path).unwrap_or_default();
        assert_eq!(
            current.replace("\r\n", "\n"),
            rendered,
            "docs/knobs.md is out of date. Regenerate it with \
             VITARS_BLESS_KNOBS=1 cargo test -p vitars-core --lib knobs"
        );
    }

    /// A knob whose reader ALREADY goes through this module must be in [`OVERRIDABLE`].
    ///
    /// # This has been forgotten four times, and it fails on the one engine it matters to
    /// Android has no environment to set knobs from, so a knob reaches it
    /// only through the override table. Routing a reader through `knobs::var`/`flag` and then
    /// leaving the name out of `OVERRIDABLE` produces the worst possible pairing: the knob looks
    /// override-ready in every way a reader can check, and the Android entry point
    /// warn-skips it as not overridable - so the setting silently does nothing on
    /// the phone. It happened to the call-site profiler, the inline-imports switch,
    /// `VITARS_GXM_NO_MULTISAMPLE`, and then to all four compressed-texture knobs at once -
    /// on a feature whose entire purpose was the phone.
    ///
    /// The condition is exactly checkable: the scanner already knows where each knob is READ,
    /// so a read that names this module is a knob that has earned its place. `EXEMPT` is for the
    /// handful that are routed for a different reason (a shared helper, a desktop-only path) and
    /// each entry needs a stated one - it is not a place to put a knob that was simply
    /// forgotten.
    #[test]
    fn a_knob_routed_through_this_module_is_override_reachable() {
        /// Routed, but deliberately not override-reachable. Add with a REASON or not at all.
        const EXEMPT: &[(&str, &str)] = &[];
        let root = workspace_root();
        let mut missing = Vec::new();
        // LOOK AT EVERY LINE OF EVERY SOURCE, NOT AT THE LINE THE INDEX RECORDED.
        // `scan_sources` keeps ONE site per knob and prefers the best-DOCUMENTED one, which is
        // usually the doc comment above the read rather than the read itself. Checking only
        // that line asks "is this doc comment a call?", the answer is no for every well
        // documented knob, and the check silently passes. That is how `VITARS_PERF_CONSOLE`
        // - read on `vitars-web/src/lib.rs:1050`, indexed at its doc comment on 1042 - got
        // through this test and then panicked the first browser run that set it, which is the
        // SIXTH instance of the omission this test exists to catch.
        for path in rust_sources(&root) {
            let rel = path
                .strip_prefix(&root)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            // The override table itself names every routed knob as a bare literal.
            if rel.ends_with("src/vitars-platform/src/knobs.rs") {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(&path) else {
                continue;
            };
            for (i, line) in text.lines().enumerate() {
                // The READ itself, not a mention: `knobs::var("NAME")` on one line. A doc
                // comment that merely says the word "knobs" is not a read, which is why this
                // looks for the call and the name together.
                if !["knobs::var(", "knobs::flag(", "knobs::flag_or(", "knobs::var_os("]
                    .iter()
                    .any(|call| line.contains(call))
                {
                    continue;
                }
                for name in knob_names(line) {
                    if OVERRIDABLE.contains(&name.as_str())
                        || EXEMPT.iter().any(|(n, _)| *n == name)
                    {
                        continue;
                    }
                    missing.push(format!("{name} ({rel}:{})", i + 1));
                }
            }
        }
        missing.sort();
        missing.dedup();
        assert!(
            missing.is_empty(),
            "these knobs are read through vitars_platform::knobs but are NOT in OVERRIDABLE, so \
             setting one through the override table is warn-skipped on Android:\n  {}",
            missing.join("\n  ")
        );
    }

    /// The reverse of the check above: every [`OVERRIDABLE`] entry must still
    /// have a reader. When a knob's reader is retired its table entry usually
    /// survives, and a settable knob that nothing reads is worse than a
    /// missing one - the override is accepted, so the run looks configured
    /// and is not. A quoted name anywhere in the Rust sources counts (a read,
    /// a forwarder, a setter), except the bare table entries themselves and
    /// this file, whose exemption list below names readerless knobs on
    /// purpose. The platform module's own readers count: several knobs are
    /// read only by its helpers (`gxp_guest_attrs_in_link` and friends).
    #[test]
    fn every_overridable_knob_has_a_reader() {
        /// Readerless, but deliberately kept: the parallel-guest (SMP) arms
        /// and their resolve/heap companions are reserved ahead of their
        /// readers. Named one by one so a new stale entry cannot hide
        /// behind a prefix; add with a REASON or not at all.
        const EXEMPT: &[(&str, &str)] = &[
            ("VITARS_HEAP_OWNERS", "heap owner ledger, reader not landed"),
            ("VITARS_SMP_ASYNC_RESOLVE", "SMP arm, reader not landed"),
            ("VITARS_SMP_EARLY_PAUSE_ALL", "SMP arm, reader not landed"),
            ("VITARS_SMP_FIBER_NEAR", "SMP arm, reader not landed"),
            ("VITARS_SMP_GUEST_SLOW", "SMP arm, reader not landed"),
            ("VITARS_SMP_LATE_PRESENT", "SMP arm, reader not landed"),
            ("VITARS_SMP_LOCKSTEP", "SMP arm, reader not landed"),
            ("VITARS_SMP_OVERLAP", "SMP arm, reader not landed"),
            ("VITARS_SMP_PLACE", "SMP arm, reader not landed"),
            ("VITARS_SMP_RT_THROUGH_GATE", "SMP arm, reader not landed"),
            ("VITARS_SMP_SPIN_CAP_US", "SMP arm, reader not landed"),
            ("VITARS_SMP_SPIN_US", "SMP arm, reader not landed"),
            ("VITARS_SMP_TIMEOUT_YIELDS", "SMP arm, reader not landed"),
            ("VITARS_SMP_TRACE", "SMP arm, reader not landed"),
            ("VITARS_SMP_UNPIN_STARVED", "SMP arm, reader not landed"),
            ("VITARS_SMP_WORKERS", "SMP arm, reader not landed"),
            (
                "VITARS_SYNC_RESOLVE_ON_WORKER",
                "SMP resolve arm, reader not landed",
            ),
        ];
        for (name, _) in EXEMPT {
            assert!(
                OVERRIDABLE.contains(name),
                "exempt knob {name} is not in OVERRIDABLE - drop the exemption"
            );
        }
        let root = workspace_root();
        let mut quoted: std::collections::HashSet<String> = std::collections::HashSet::new();
        for path in rust_sources(&root) {
            let rel = path
                .strip_prefix(&root)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            // This file names the exemptions above; it must not vouch for them.
            if rel.ends_with("vitars-core/src/host/knobs.rs") {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(&path) else {
                continue;
            };
            for line in text.lines() {
                for name in knob_names(line) {
                    // The bare table entry `"NAME",` is the claim, not a reader.
                    if line.contains(&format!("\"{name}\""))
                        && line.trim() != format!("\"{name}\",")
                    {
                        quoted.insert(name);
                    }
                }
            }
        }
        let stale: Vec<&str> = OVERRIDABLE
            .iter()
            .copied()
            .filter(|name| !quoted.contains(*name) && !EXEMPT.iter().any(|(n, _)| n == name))
            .collect();
        assert!(
            stale.is_empty(),
            "these OVERRIDABLE knobs have no quoted reader anywhere in the Rust \
             sources, so setting one is accepted and does nothing - remove the \
             entry, or name it in EXEMPT with a reason:\n  {}",
            stale.join("\n  ")
        );
    }

    #[test]
    fn knob_names_are_read_out_of_a_line() {
        assert_eq!(
            knob_names("std::env::var(\"VITARS_GXP_LIVE\")"),
            vec!["VITARS_GXP_LIVE"]
        );
        assert_eq!(
            knob_names("// VITARS_A2 and VITARS_B"),
            vec!["VITARS_A2".to_string(), "VITARS_B".to_string()]
        );
        assert!(knob_names("nothing here").is_empty());
        // The WILDCARD a doc comment uses to talk about knobs in general is not a knob.
        // It used to index as one, under the empty name, and take over a row of the table.
        assert!(knob_names("/// every `VITARS_*` identifier").is_empty());
        assert!(knob_names("// VITARS_ on its own").is_empty());
        // ...but a real name on the same line as a wildcard still lands.
        assert_eq!(
            knob_names("/// `VITARS_*` - see VITARS_REAL_ONE"),
            vec!["VITARS_REAL_ONE".to_string()]
        );
    }

    #[test]
    fn a_doc_comment_above_the_read_becomes_the_summary() {
        let lines = vec![
            "/// Turn the thing on. More detail here.",
            "/// A second line nobody wants in a table.",
            "fn thing() -> bool {",
            "    std::env::var(\"VITARS_THING\").is_ok()",
        ];
        let block = doc_block(&lines, 3);
        assert_eq!(summary_clean(&block, "VITARS_THING"), "Turn the thing on.");
        assert!(
            block.join(" ").contains("second line"),
            "the whole block is kept for matching"
        );
    }

    #[test]
    fn a_sentence_spanning_lines_is_not_cut_at_the_first_line() {
        let lines = vec![
            "/// Diagnostic (`VITARS_THING`): report the viewport rectangle every recompiled draw is",
            "/// actually given, beside the guest viewport it was derived from.",
            "fn thing() {}",
        ];
        // The mention sits in the middle of its own block, with the sentence
        // continuing below it.
        let block = doc_block(&lines, 0);
        assert_eq!(block.len(), 2);
        assert_eq!(
            summary_clean(&block, "VITARS_THING"),
            "Diagnostic (`VITARS_THING`): report the viewport rectangle every recompiled draw is actually given, beside the guest viewport it was derived from."
        );
    }

    #[test]
    fn a_block_documenting_two_knobs_gives_each_its_own_sentence() {
        let block = vec![
            "/// `VITARS_ALPHA=1` turns on the alpha path. `VITARS_ALPHA=0` is the arm back to the old path.",
            "/// `VITARS_BETA=1` turns on the beta path. `VITARS_BETA=0` is the arm back to the old path.",
        ];
        assert_eq!(
            summary_clean(&block, "VITARS_ALPHA"),
            "`VITARS_ALPHA=1` turns on the alpha path."
        );
        assert_eq!(
            summary_clean(&block, "VITARS_BETA"),
            "`VITARS_BETA=1` turns on the beta path."
        );
    }

    #[test]
    fn an_arm_back_sentence_takes_its_segments_first_sentence() {
        let block = vec![
            "/// The alpha path is the new default. `VITARS_ALPHA=0` is the arm back to the old path.",
            "/// The beta path is the new default. `VITARS_BETA=0` is the arm back to the old path.",
        ];
        assert_eq!(
            summary_clean(&block, "VITARS_ALPHA"),
            "The alpha path is the new default."
        );
        assert_eq!(
            summary_clean(&block, "VITARS_BETA"),
            "The beta path is the new default."
        );
        // The arm-back note can open its clause with a comma or a colon.
        let block = vec![
            "/// Whether the arena upload goes through the STAGING BELT. `VITARS_GXM_STAGING=0` is the arm back, so the two paths can be compared from ONE build.",
            "/// Whether the stencil loads from the mirror. `VITARS_GXM_GUEST_STENCIL=0` is the arm back: the stencil starts at the background value.",
        ];
        assert_eq!(
            summary_clean(&block, "VITARS_GXM_STAGING"),
            "Whether the arena upload goes through the STAGING BELT."
        );
        assert_eq!(
            summary_clean(&block, "VITARS_GXM_GUEST_STENCIL"),
            "Whether the stencil loads from the mirror."
        );
    }

    #[test]
    fn sentences_split_on_questions_fences_and_closers_but_not_abbreviations() {
        assert_eq!(
            split_sentences("Set `VITARS_GXP_GROUP` to the 5-bit `opcode1` value in hex (e.g. `0f` for VTSTMSK)."),
            vec!["Set `VITARS_GXP_GROUP` to the 5-bit `opcode1` value in hex (e.g. `0f` for VTSTMSK)."]
        );
        assert_eq!(
            split_sentences("WHERE DID THIS DRAW'S VERTICES GO? Draw the mesh."),
            vec!["WHERE DID THIS DRAW'S VERTICES GO?", "Draw the mesh."]
        );
        assert_eq!(
            split_sentences("A code fence: ```text x. y ``` and then a sentence. Another one."),
            vec![
                "A code fence: ```text x. y ``` and then a sentence.",
                "Another one."
            ]
        );
        assert_eq!(
            split_sentences("(`VITARS_X=1` halves it - the old reading.) The two steps sum."),
            vec![
                "(`VITARS_X=1` halves it - the old reading.)",
                "The two steps sum."
            ]
        );
    }

    /// Two files under a temp dir: a mention in the file that sorts first, a read in
    /// the file that sorts later. The read wins despite sorting later.
    #[test]
    fn the_read_wins_over_a_mention() {
        let dir = std::env::temp_dir()
            .join(format!("vitars-knobs-read-wins-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("a.rs"),
            "/// The mention's own doc names the knob (`VITARS_TEST_ONE`).\nfn a() {}\n// VITARS_TEST_ONE\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("b.rs"),
            "/// The read's own doc names the knob (`VITARS_TEST_ONE`).\nfn b() -> bool {\n    std::env::var(\"VITARS_TEST_ONE\").is_ok()\n}\n",
        )
        .unwrap();
        let knobs = scan_sources(&dir);
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(knobs.len(), 1);
        assert_eq!(knobs[0].name, "VITARS_TEST_ONE");
        assert_eq!(knobs[0].file, "b.rs");
        assert_eq!(
            knobs[0].summary,
            "The read's own doc names the knob (`VITARS_TEST_ONE`)."
        );
    }

    /// A winning read with no doc at all still gets a summary from the best
    /// documented candidate - but keeps the read's file.
    #[test]
    fn a_read_without_a_doc_falls_back_to_the_best_documented_site() {
        let dir = std::env::temp_dir().join(format!(
            "vitars-knobs-fallback-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("a.rs"),
            "/// Print every host call that passes one of these guest addresses.\nfn a() {}\n// VITARS_TEST_TWO\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("b.rs"),
            "fn b() -> bool {\n    std::env::var(\"VITARS_TEST_TWO\").is_ok()\n}\n",
        )
        .unwrap();
        let knobs = scan_sources(&dir);
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(knobs.len(), 1);
        assert_eq!(knobs[0].name, "VITARS_TEST_TWO");
        assert_eq!(knobs[0].file, "b.rs");
        assert_eq!(
            knobs[0].summary,
            "Print every host call that passes one of these guest addresses."
        );
    }
}

/// Device-memory scaling lives in `vitars-platform` because BOTH crates' budgets need it and
/// that is the one they share - this crate depends on it, and it cannot depend back. Re-exported
/// here so a reader following a budget in this crate finds the explanation without a hop.
pub use vitars_platform::knobs::{
    device_memory_gb, memory_scale, scale_budget, set_device_memory_gb,
};
