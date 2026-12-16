//! Where the SYSTEM font comes from, when there is one.
//!
//! # The problem this exists for
//! `sceFontOpen` / `scePvfOpen` open one of the console's own installed fonts by INDEX. Those
//! fonts are the vendor's assets and are not shipped here, so both calls used to refuse - and
//! refuse SILENTLY. A title that renders its strings through the system font therefore drew
//! every one of them from an all-zero glyph atlas, which reaches the screen as blank or BLACK
//! areas where dynamic text belongs. MEASURED on a golf title: one `sceFontOpen(0)` at boot, a
//! 1024x512 8-bit atlas at `0x8f8b4c00` that the guest zeroes and nothing ever fills, and two
//! UI quads sampling it as a flat black rectangle over the club list.
//!
//! # What this does, and what it does NOT do
//! It resolves the bytes of a font to STAND IN for the console's, from two places in order:
//!
//! 1. `VITASLOP_SYSTEM_FONT=<path>`, an explicit choice;
//! 2. the first of a short list of well-known host font paths (desktop or Android).
//!
//! It does not ship a font, and it does not pretend a substitute is the real thing. The glyph
//! SHAPES will differ from the console's, and so will the metrics, so text may wrap or centre
//! slightly differently - which is why [`describe`] exists and why the callers report it once.
//! A substitute that says so is better than a black rectangle that says nothing; a substitute
//! that claims to be the console's font would be worse than both.
//!
//! # Why bytes and not a path all the way down
//! The interface below the knob is bytes, and the host file read is just one of the two
//! ways to get them, so the guest layer never deals in host paths.

use std::sync::{Arc, OnceLock};

/// The pixels-per-em the stand-in is rasterized at.
///
/// ScePgf has no set-char-size call at all - a PGF font's size is intrinsic to the file - so a
/// substitute has to be rasterized at SOMETHING, and this is it. 16 is the Vita system font's
/// working size for UI text; a title that drives ScePvf sets its own size over this immediately
/// and never sees it.
///
/// The number matters much less than it looks: a title sizes its glyph CELLS from the maxima
/// `sceFontGetFontInfo` reports, so text scales with this rather than overflowing or shrinking.
/// What made the text tiny was the maxima, not the size - see [`super::FontLibrary::face_metrics`].
pub const SUBSTITUTE_PX: f32 = 16.0;

/// The resolved substitute: its bytes and a human-readable account of where they came from.
struct Resolved {
    bytes: Arc<Vec<u8>>,
    source: String,
}

fn resolve() -> &'static Option<Resolved> {
    static CELL: OnceLock<Option<Resolved>> = OnceLock::new();
    CELL.get_or_init(|| {
        // An explicit path wins over any probe: someone who names a font means that font.
        if let Some(path) = crate::knobs::var("VITASLOP_SYSTEM_FONT")
            .ok()
            .filter(|p| !p.is_empty())
        {
            return match read_file(&path) {
                Some(bytes) => Some(Resolved {
                    bytes: Arc::new(bytes),
                    source: path,
                }),
                None => {
                    // A named path that does not load is a MISTAKE, not a fallback: silently
                    // probing past it would hide the typo and leave the run looking as though
                    // no font was ever asked for.
                    tracing::warn!(
                        target: "vitaslop::cb",
                        path,
                        "VITASLOP_SYSTEM_FONT names a file that could not be read - no system \
                         font is available and the probe below is NOT tried, because a path \
                         given explicitly is a choice, not a hint"
                    );
                    None
                }
            };
        }
        probe_host_fonts()
    })
}

fn read_file(path: &str) -> Option<Vec<u8>> {
    std::fs::read(path).ok()
}

/// The first readable font from a short list of standard host locations.
///
/// Deliberately SHORT and deliberately generic faces. The point is to have letterforms at all,
/// not to guess at a match for the console's own face; a longer list would only make which font
/// a run used less predictable. Nothing here is installed by this project, so on a host with
/// none of them the answer is `None` and the caller reports the refusal.
#[cfg(not(target_os = "android"))]
fn probe_host_fonts() -> Option<Resolved> {
    const CANDIDATES: &[&str] = &[
        // Windows
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/tahoma.ttf",
        // macOS
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
        // Linux
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/noto/NotoSans-Regular.ttf",
    ];
    for path in CANDIDATES {
        if let Some(bytes) = read_file(path) {
            return Some(Resolved {
                bytes: Arc::new(bytes),
                source: (*path).to_string(),
            });
        }
    }
    None
}

/// Android system fonts.
#[cfg(target_os = "android")]
fn probe_host_fonts() -> Option<Resolved> {
    const CANDIDATES: &[&str] = &[
        "/system/fonts/Roboto-Regular.ttf",
        "/system/fonts/RobotoStatic-Regular.ttf",
        "/system/fonts/RobotoFlex-Regular.ttf",
        "/product/fonts/Roboto-Regular.ttf",
        "/product/fonts/RobotoStatic-Regular.ttf",
        "/product/fonts/RobotoFlex-Regular.ttf",
        "/system/fonts/DroidSans.ttf",
        "/system/fonts/NotoSans-Regular.ttf",
        "/product/fonts/NotoSans-Regular.ttf",
    ];
    for path in CANDIDATES {
        if let Some(bytes) = read_file(path) {
            return Some(Resolved {
                bytes: Arc::new(bytes),
                source: (*path).to_string(),
            });
        }
    }
    None
}

/// The substitute's bytes, or `None` when this host has nothing to stand in with.
pub fn bytes() -> Option<Arc<Vec<u8>>> {
    resolve().as_ref().map(|r| r.bytes.clone())
}

/// Where the substitute came from, for the report the callers make once.
pub fn describe() -> Option<&'static str> {
    resolve().as_ref().map(|r| r.source.as_str())
}
