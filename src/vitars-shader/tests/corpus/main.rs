//! Offline analysis of a captured `.gxp` corpus.
//!
//! Point `VITARS_GXP_CORPUS` at a directory of `vert_*.gxp` / `frag_*.gxp` blobs (what
//! `VITARS_DUMP_GXP_BIN` writes) and run:
//!
//! ```text
//! VITARS_GXP_CORPUS=<dir> cargo test -p vitars-shader --test corpus -- --ignored
//! --nocapture
//! ```
//!
//! # Why this exists
//!
//! Every question about why a shader will not recompile was costing a full replay of the
//! title - minutes per question, for an answer that depends on nothing but the blob. This
//! answers the same questions in under a second, over the WHOLE corpus at once, which also
//! turns "why does this one fail" into "how many fail, and on what" - the ranking that says
//! what to implement next.
//!
//! It is `#[ignore]`d because the corpus is captured game bytes: it never exists in CI, and
//! a test that needs it must not fail there.

use std::collections::BTreeMap;
use std::path::PathBuf;

use vitars_shader::ir::{Bank, Op, TestAlu, TestCmp};
use vitars_shader::wgsl::{HALF_HI_FN, HALF_LO_FN, HALF_PK_FN, HALF_QUANT_FN};
use vitars_shader::{link_programs, recompile_fragment, recompile_vertex, Program, ProgramKind};

/// Every allocation this test binary makes, counted - `profile_slow_pairs` reports a link's
/// allocations next to its time, because in the threaded browser build each one takes the one
/// global allocator lock every worker contends on.
struct CountingAlloc;
static ALLOCS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ALLOC_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
// SAFETY: forwards to `System` unchanged; the counters are the only addition.
unsafe impl std::alloc::GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, l: std::alloc::Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(l.size() as u64, std::sync::atomic::Ordering::Relaxed);
        unsafe { std::alloc::System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: std::alloc::Layout) {
        unsafe { std::alloc::System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: std::alloc::Layout, n: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed);
        unsafe { std::alloc::System.realloc(p, l, n) }
    }
}
#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn corpus_dir() -> Option<PathBuf> {
    std::env::var_os("VITARS_GXP_CORPUS").map(PathBuf::from)
}

/// Every blob in the corpus, as `(file stem, bytes)`.
fn blobs(dir: &PathBuf) -> Vec<(String, Vec<u8>)> {
    let mut out = Vec::new();
    let Ok(rd) = std::fs::read_dir(dir) else { return out };
    for e in rd.flatten() {
        let p = e.path();
        if p.extension().and_then(|s| s.to_str()) != Some("gxp") {
            continue;
        }
        if let Ok(b) = std::fs::read(&p) {
            out.push((p.file_stem().unwrap_or_default().to_string_lossy().into_owned(), b));
        }
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

/// Does `want` name this blob - either by file stem (`vert_867062a0`) or by the CONTENT hash
/// the live renderer prints (`gxp pair <key>: vprog hash <h>, fprog hash <h>`)?
///
/// The file stem is a guest ADDRESS, which differs between the run that captured the corpus and
/// the run that printed the key. The hash does not, so it is the only reliable way to take a
/// pair seen in a frame back to the two blobs an offline test can open.
fn blob_matches(name: &str, bytes: &[u8], want: &str) -> bool {
    // An empty selector means EVERY blob, so a question that has to be asked of the whole
    // corpus at once - "which program contains this idiom" - costs one command rather than one
    // per blob.
    if want.is_empty() || name == want {
        return true;
    }
    let want = want.trim_start_matches("0x");
    u64::from_str_radix(want, 16)
        .ok()
        .is_some_and(|h| Program::parse(bytes).is_ok_and(|p| p.hash == h))
}

/// `n!`, for sizing the permutation search. `n` is a varying count, so it is small.
fn factorial(n: usize) -> usize {
    (1..=n).product()
}

/// [`vitars_shader::link::LinkOptions`] with everything at its default but `dual_source`.
fn crate_link_options(dual_source: bool) -> vitars_shader::link::LinkOptions {
    vitars_shader::link::LinkOptions { dual_source, ..Default::default() }
}

/// The function-local register STORAGE a module declares, in 32-bit words.
///
/// The unpacked half-register file buys conversions with SPACE: a half pair that was one `u32`
/// becomes two `f32`. On a phone that is not free - a program that needs more registers runs
/// fewer threads at once, and the bank SIZING that cut one title's warm render from 10.13 to
/// 4.08 ms is the same lever pointing the other way. Counted here so the trade is visible in the
/// same table as the win rather than discovered on a device.
fn declared_register_words(w: &str) -> usize {
    let mut words = 0usize;
    for line in w.lines() {
        let t = line.trim();
        let Some(rest) = t.strip_prefix("var ").and_then(|r| r.split_once(": array<")) else {
            continue;
        };
        let (ty, count) = rest.1.split_once(", ").unwrap_or(("", ""));
        let n: usize = count.trim_end_matches(">;").trim().parse().unwrap_or(0);
        words += n * match ty {
            "u32" | "i32" | "f32" => 1,
            "vec2<f32>" => 2,
            "vec4<f32>" => 4,
            // `array<bool, 4>` and anything else: not register-file storage worth counting.
            _ => 0,
        };
    }
    words
}

/// Every f16 conversion a linked module EXECUTES: the reads (`unpack2x16float`), the STORES
/// (the `gxp_h*` helpers) and the rounding the unpacked half-register file does.
///
/// >>> IT COUNTS THE HELPER CALLS, NOT `pack2x16float`, AND THE DIFFERENCE IS THE WHOLE VALUE
/// >>> OF THIS FUNCTION. Until the rounding fix a store WAS a `pack2x16float` spelled inline,
/// and counting that call was counting stores. It is now a call to `gxp_hlo`/`gxp_hhi`/
/// `gxp_hpk`, whose DEFINITIONS live in the preamble - so a counter still looking for the
/// builtin reads the preamble's own two or three occurrences and reports essentially ZERO
/// conversions for every program in the corpus. An instrument that silently reads zero is
/// worse than none, because the number it prints looks like an improvement
/// [[vitaslop-a-drop-count-needs-its-draw-count]].
///
/// A DEFINITION is not a call, so each helper's own `fn` line is subtracted. `gxp_q2` is two
/// roundings behind one name and is weighed as two; `gxp_hpk` is two narrowings behind one name
/// and is weighed the same way, because what this ranks is the arithmetic a fragment runs and
/// not the source lines it is spelled in.
fn count_conversions(w: &str) -> usize {
    // A call minus its own definition, for a helper named `f`.
    let calls = |f: &str| {
        w.matches(&format!("{f}(")).count() - usize::from(w.contains(&format!("fn {f}(")))
    };
    // `unpack2x16float(` contains `pack2x16float(`, so the reads are counted on the longer name
    // and the two-halves-at-once store helper is counted separately.
    let reads = w.matches("unpack2x16float(").count() - usize::from(w.contains("fn gxp_hq("));
    // A single-half store is one narrowing; a folded pair is two.
    let stores = calls(HALF_LO_FN) + calls(HALF_HI_FN) + calls(HALF_PK_FN) * 2;
    // The unpacked-half-register arm rounds without packing: `gxp_q2` is two, `gxp_hq` one.
    // `gxp_hq` is also called from inside `gxp_q2`'s body, which is a definition, not a site.
    let q2 = calls("gxp_q2");
    // `gxp_q2`'s BODY spells `gxp_hq` twice, and a body is not a call site. Its CALL sites are
    // spelled `gxp_q2(` and contain no `gxp_hq(` at all, so what comes off here is those two
    // occurrences once - not two per call, which would undercount every module that uses both.
    let hq = calls(HALF_QUANT_FN).saturating_sub(usize::from(w.contains("fn gxp_q2(")) * 2);
    reads + stores + q2 * 2 + hq
}

/// Bytes in a form a reader can compare at a glance.
fn human_bytes(n: usize) -> String {
    if n >= 1 << 20 {
        format!("{:.1} MB", n as f64 / (1 << 20) as f64)
    } else {
        format!("{:.1} KB", n as f64 / 1024.0)
    }
}


mod varyings;
mod link;
mod decode;
mod profile;
