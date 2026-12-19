//! A draw sampling a window of its own pass's colour
//! target: which contents the window holds, judged the
//! way the wgpu chain judges it.
//!
//! Guest memory under the window is unwritten - the
//! target lives in the attachment - so the binding is
//! served by converting the attachment window through
//! the colour-conversion shader. Which attachment the
//! reader sees depends on the pass so far:
//!
//! - an earlier surface already answers the descriptor
//!   and this pass neither wrote the window nor reads it
//!   under its own pixels: the earlier answer stands;
//! - the window lies under the reader's own pixels: the
//!   attachment as the pass found it (seed or clear),
//!   the tile GPU's answer, unless the scene-start knob
//!   is off;
//! - an earlier draw in this pass wrote the window: the
//!   live attachment, converted in a cut before the
//!   reader, refilled before every such reader;
//! - nothing wrote it and nothing earlier answers: the
//!   attachment as found.
//!
//! Only an exact translated window converts: the same
//! proof a retained-surface conversion demands, so row
//! pitch, texel seam, mip, cube, float-seam and
//! multisample shapes refuse by name as before.

use super::*;

/// Which attachment contents a self window converts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum SelfWindowSource {
    /// As the pass found it, converted before the pass.
    Start,
    /// As the earlier draws left it, converted in a cut
    /// before each reader.
    Live,
}

/// What one self-window binding is served by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SelfDecision {
    /// An earlier surface's answer stands.
    KeepEarlier,
    /// Convert the attachment window from `source`.
    Convert(SelfWindowSource),
}

/// Judge one window from what the pass did to it:
/// `written` by an earlier non-skipped draw, `under` the
/// reader's own pixels, `earlier` answered by a surface
/// before this pass, `scene_start` the knob's state.
pub(super) fn classify(
    written: bool,
    under: bool,
    earlier: bool,
    scene_start: bool,
) -> SelfDecision {
    if under && scene_start {
        SelfDecision::Convert(SelfWindowSource::Start)
    } else if written {
        SelfDecision::Convert(SelfWindowSource::Live)
    } else if earlier {
        SelfDecision::KeepEarlier
    } else {
        SelfDecision::Convert(SelfWindowSource::Start)
    }
}

/// Whether converting this pass's own attachment wins
/// over any earlier answer, judged without knowing
/// whether one exists: a written window, or one under
/// the reader with the scene-start knob on, is the
/// newest contents either way. Substitution and the
/// chain-shape judgement ask this before an earlier
/// answer can claim the binding.
pub(super) fn self_wins(written: bool, under: bool, scene_start: bool) -> bool {
    written || (under && scene_start)
}

/// A pixel rectangle: x, y, width, height.
pub(super) type PixelRect = (f32, f32, f32, f32);

/// A draw's viewport rectangle in a `width` x `height`
/// target, the whole target where no viewport narrows it.
pub(super) fn viewport_pixel_rect(draw: &GxmDraw, width: u32, height: u32) -> PixelRect {
    // The recompiled payload's viewport is the one
    // planning rasterises with; the draw's own is the
    // fixed-function capture of the same state.
    let (enable, viewport) = match &draw.gxp {
        Some(gxp) => (gxp.viewport_enable, &gxp.viewport),
        None => (draw.viewport_enable, &draw.viewport),
    };
    vitars_platform::gpu::viewport_rect(enable, viewport, width, height)
        .unwrap_or((0.0, 0.0, width as f32, height as f32))
}

/// The reader's own writable rectangle: its viewport,
/// narrowed by an OUTSIDE region clip. An INSIDE clip
/// does not narrow it, matching the wgpu judgement this
/// adapts.
pub(super) fn own_pixel_rect(draw: &GxmDraw, width: u32, height: u32) -> PixelRect {
    let own = viewport_pixel_rect(draw, width, height);
    if draw.region_clip.mode & 0xC000_0000 != vitars_platform::gpu::RegionClip::OUTSIDE {
        return own;
    }
    let Some((x, y, w, h)) = draw.region_clip.rect_in(width, height) else {
        return own;
    };
    let left = own.0.max(x as f32);
    let top = own.1.max(y as f32);
    let right = (own.0 + own.2).min((x + w) as f32);
    let bottom = (own.1 + own.3).min((y + h) as f32);
    (
        left,
        top,
        (right - left).max(0.0),
        (bottom - top).max(0.0),
    )
}

/// Whether `rect` covers any of the window at
/// (`x`, `y`) of `width` x `height` texels. Touching
/// edges do not overlap.
pub(super) fn rect_covers_window(
    rect: PixelRect,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
) -> bool {
    rect.2 > 0.0
        && rect.3 > 0.0
        && rect.0 < (x + width) as f32
        && (x as f32) < rect.0 + rect.2
        && rect.1 < (y + height) as f32
        && (y as f32) < rect.1 + rect.3
}

/// The exact conversion spelling of `texture` as a
/// window of `target`, where this pass may serve it
/// from its own attachment: single-sample, a blending
/// colour kind the conversion shader reads back, no
/// cube sampler, and the retained-conversion proof
/// whole. A square window converts where the sampler
/// is not a cube: the square refusal elsewhere guards
/// cube replication, which this binding rules out.
pub(super) fn self_window_spec(
    texture: &GxmTexture,
    target: &RttTarget,
    samples: u32,
    kind: ColourKind,
    cube_sampler: bool,
) -> Option<ColourConvertSpec> {
    if !self_window_sampling()
        || samples != 1
        || cube_sampler
        || !matches!(kind, ColourKind::Unorm8 | ColourKind::Float16)
    {
        return None;
    }
    convert_spec_window(texture, &TargetSurface::from(target))
}

/// What the earlier draws of one scene wrote, for the
/// self-window judgement of each reader in turn: the
/// viewport rectangles of the non-skipped draws planned
/// or scanned so far.
#[derive(Default)]
pub(super) struct DrawnRects {
    rects: Vec<PixelRect>,
}

impl DrawnRects {
    pub(super) fn push_draw(&mut self, draw: &GxmDraw, width: u32, height: u32) {
        if effective_index_count(draw) != 0
            && !draw
                .region_clip
                .rect_in(width, height)
                .is_some_and(|(_, _, w, h)| w == 0 || h == 0)
        {
            self.rects.push(viewport_pixel_rect(draw, width, height));
        }
    }

    /// Whether any earlier draw's viewport covers part
    /// of the window.
    pub(super) fn wrote(&self, x: u32, y: u32, width: u32, height: u32) -> bool {
        self.rects
            .iter()
            .any(|rect| rect_covers_window(*rect, x, y, width, height))
    }
}

/// Judge one binding against its own target: the exact
/// window spelling and the decision, where the
/// descriptor names a window of the target at all.
/// `earlier` states whether a surface before this pass
/// answers it; callers that cannot know yet ask
/// [`self_wins`] on the written/under pair instead.
pub(super) fn judge_self_window(
    texture: &GxmTexture,
    target: &RttTarget,
    samples: u32,
    kind: ColourKind,
    cube_sampler: bool,
    drawn: &DrawnRects,
    reader: &GxmDraw,
    earlier: bool,
) -> Option<(ColourConvertSpec, SelfDecision)> {
    let spec = self_window_spec(texture, target, samples, kind, cube_sampler)?;
    let (x, y) = spec.src_offset;
    let written = drawn.wrote(x, y, texture.width, texture.height);
    let under = rect_covers_window(
        own_pixel_rect(reader, target.width, target.height),
        x,
        y,
        texture.width,
        texture.height,
    );
    Some((
        spec,
        classify(written, under, earlier, self_window_scene_start()),
    ))
}

/// Whether converting the own attachment wins over any
/// earlier answer for this binding, for the passes that
/// judge before an earlier answer is known.
pub(super) fn self_window_wins(
    texture: &GxmTexture,
    target: &RttTarget,
    samples: u32,
    kind: ColourKind,
    cube_sampler: bool,
    drawn: &DrawnRects,
    reader: &GxmDraw,
) -> bool {
    let Some(spec) = self_window_spec(texture, target, samples, kind, cube_sampler) else {
        return false;
    };
    let (x, y) = spec.src_offset;
    let written = drawn.wrote(x, y, texture.width, texture.height);
    let under = rect_covers_window(
        own_pixel_rect(reader, target.width, target.height),
        x,
        y,
        texture.width,
        texture.height,
    );
    self_wins(written, under, self_window_scene_start())
}
