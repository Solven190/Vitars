//! The neutral seam between the engine and the native front ends: the GPU-free
//! scene types the runtime captures into ([`gpu`]), the video/audio decoder
//! contracts, diagnostics, heap accounting, and the knob override table a front
//! end with no environment (Android) sets knobs through.
//!
//! This crate stays dependency-light and pulls in no OS-specific crates, so the
//! runtime can depend on it for the neutral types without pulling in Vulkan or a
//! decoder. The renderer itself lives in `vitars-gpu`.

pub mod diag;
/// What the RUST HEAP holds right now, and the most it has ever held - see [`heap`].
pub mod heap;
/// A fast, non-cryptographic hasher for the per-draw maps on both sides of the seam. Here rather
/// than in the runtime because the renderer's own caches are hit just as often as the capture's,
/// and two copies of a hash function is exactly the kind of duplicate that drifts.
pub mod fasthash;
pub mod gpu;
pub mod knobs;
/// The structured run-log file format the front ends write.
pub mod logfmt;
// The video seam's TYPES are always compiled - the engine holds a `dyn VideoDecode` and
// must not link a decoder to do it. Only the H.264-backed implementation is behind the
// feature, which the front-ends enable.
pub mod video;
// The AUDIO seam, on the same terms as the video one above: the types are always
// compiled because the engine holds a `dyn AudioDecode`, and only the AAC-backed
// implementation is behind a feature.
pub mod audio_dec;
