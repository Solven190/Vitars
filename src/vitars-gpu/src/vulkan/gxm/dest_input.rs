//! Destination reads through an input attachment.
//!
//! A fragment program that reads the destination colour used
//! to split the pass at every such draw: end the pass, copy
//! the whole attachment, resume loading both attachments -
//! on a tiler a tile store, a full-surface copy and a tile
//! reload a draw, however many destination readers the scene
//! holds. The colour attachment is already in tile memory,
//! so the same read is an input attachment: attachment 0
//! named again as the subpass's input, a by-region
//! self-dependency, and a barrier between the draws that
//! wrote colour and the draw that reads it. No copy, no
//! pass restart, and the depth surface is never stored and
//! reloaded to serve a colour read.
//!
//! WGSL has no subpass-input type, so the linked module
//! still declares the destination as a sampled texture at
//! set 3 binding 1 and loads it at the fragment coordinate.
//! The SPIR-V naga emits for that declaration is rewritten
//! here, after translation and before shader creation: the
//! variable's type becomes a `SubpassData` image, its loads
//! become image reads, and it gains the input-attachment
//! index decoration. The sampled-image type is shared with
//! every other texture in the module, so the rewrite clones
//! the two types it changes instead of mutating the shared
//! ones. Anything the rewrite does not recognise exactly
//! fails it whole and the scene refuses by name rather than
//! binding a guessed shader.

use super::*;

/// Whether destination reads take the input-attachment path
/// at all: the opt-out knob restores the split-and-copy
/// serving whole, for a device whose feedback loop misbehaves.
pub(super) fn dest_input_enabled() -> bool {
    use std::sync::OnceLock;
    static OFF: OnceLock<bool> = OnceLock::new();
    !*OFF.get_or_init(|| vitars_platform::knobs::flag("VITARS_GXM_NO_INPUT_DEST"))
}

/// Whether this device can create the colour image with
/// input-attachment usage beside every use the retained
/// and pooled colour images already carry. A format that
/// cannot keeps the split path whole.
pub(super) fn dest_input_format(device: &Device, colour: ColourKind) -> bool {
    device
        .image_format_properties(
            colour.format(),
            vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::INPUT_ATTACHMENT
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::SAMPLED,
            vk::ImageCreateFlags::empty(),
        )
        .is_some()
}

/// Name the path once in the log, so a phone log proves
/// whether destination reads split the pass or read the
/// attachment in place.
pub(super) fn note_dest_input() {
    use std::sync::Once;
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        tracing::info!(
            target: "vitars::gxm",
            "gxm vulkan: destination input attachment ON (no pass split)"
        );
    });
}

// The SPIR-V rewrite itself, with its tests, lives in
// `crate::vulkan::shader`; the pipeline cache calls it
// there.
