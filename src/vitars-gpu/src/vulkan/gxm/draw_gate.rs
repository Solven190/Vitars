//! The gates one draw passes before any planning: its
//! primitive family, the empty draw that skips whole,
//! and the fragment store windows no mirror serves yet.

use super::*;

/// `Ok(None)` where the draw assembles no whole
/// primitive and planning skips it; a refusal where its
/// primitive family or fragment store windows have no
/// exact spelling here.
pub(super) fn draw_gate(draw: &GxmDraw, gxp: &GxpRecompile) -> PlanResult<Option<()>> {
    if !matches!(
        gxp.primitive,
        0x0000_0000 | 0x0400_0000 | 0x0800_0000 | 0x0C00_0000 | 0x1000_0000 | 0x1400_0000
    ) {
        return refuse_detail(
            IneligibleReason::Primitive,
            format!("primitive {:#x}", gxp.primitive),
        );
    }
    // A draw assembling no whole primitive rasterises,
    // samples and stores nothing, whatever its state:
    // skip it before every gate below can refuse it.
    if whole_index_count(draw) == Some(0) {
        return Ok(None);
    }
    if !gxp.frag_store_windows.is_empty() {
        // The linked spec resolves from the fragment
        // blob alone, as the capture resolved it, so
        // the refusal names both counts and the values
        // a mirror would validate without linking first
        // and changing which family refuses. No mirror
        // exists on this path yet; every class refuses.
        let linked = vitars_shader::store_windows_for_fragment_blob(&gxp.fprog);
        let (key, detail) = store_window_detail(&gxp.frag_store_windows, &linked);
        return refuse_detail_keyed(IneligibleReason::StoreWindow, key, || detail);
    }
    Ok(Some(()))
}
