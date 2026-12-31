//! Orientation and viewport transform, written from zero
//! for the refounded renderer (`docs/vulkan-restructure.md`,
//! restart 2026-12-27).
//!
//! Every geometric sense a draw carries is decided here,
//! once, as plain values the recording judgement binds:
//! the guest viewport rectangle, the region-clip scissor,
//! the clip-space correction the vertex stage applies, and
//! the presentation orientation the present quad inverts.
//! Nothing downstream re-derives a sign, a magnitude or an
//! axis swap: a second derivation is how a picture ends up
//! flipped twice, or not at all, with each site locally
//! reasonable.
//!
//! The rules, re-derived from GXM semantics and the proven
//! renderer's measured behaviour:
//!
//! - GXM states a viewport as offset and scale per axis,
//!   `screen = offset + scale * ndc`, the scale a
//!   half-extent. The Vulkan rectangle is therefore
//!   `(offset - |scale|, 2 * |scale|)` per axis, positive
//!   height always. A disabled viewport, the all-zero
//!   never-set sentinel, a non-finite component and a zero
//!   x or y scale all cover the whole target; only a
//!   rectangle the opened device cannot spell refuses,
//!   under the viewport family: the recorded rectangle,
//!   resolution scale included, stands whole inside the
//!   device's viewport dimensions and bounds range, far
//!   edge included, never origin and extent alone. The
//!   rectangle may leave the
//!   framebuffer; the scissor clips it, so it is exact
//!   where a clamped spelling would move the picture.
//! - The vertical sense lives in the clip correction, not
//!   the rectangle. Vulkan's positive-height viewport puts
//!   ndc +1 at the bottom; the guest's ordinary negative
//!   yScale puts it at the top, so clip y is negated once,
//!   scaled by the yScale sense: a positive yScale (ndc +1
//!   at the bottom of its rectangle, a mirrored pass)
//!   negates the negation. The xScale sign carries no
//!   sense: its magnitude alone spells the rectangle.
//! - A disabled viewport means the position already stands
//!   in window pixels, x right and y down, divided by w
//!   like any clip position. The correction maps pixels
//!   onto clip space projectively (`x * 2/W - w`,
//!   `w - y * 2/H` over the scaled target), the flip
//!   spelled in the mapping itself: the yScale sense
//!   does not apply a second time over window pixels.
//! - Depth is the guest's own viewport mapping applied
//!   projectively, `z * zScale + w * zOffset`, never a
//!   divide: a vertex behind the eye has no `z/w`, and
//!   deciding the remap per vertex bends the depth plane
//!   of every triangle straddling the camera. The
//!   identity stands where the guest set no viewport or a
//!   degenerate zScale, and the judgement says so
//!   (`depth_assumed`) instead of guessing quietly. The
//!   viewport's own min/max depth stay 0 and 1: the
//!   mapping is applied in clip space, and handing it to
//!   the viewport as well would apply it twice. The
//!   per-fragment depth clamp is a shader-pipeline
//!   judgement in `shader`; the clip-w sign word rides
//!   these factors, patched there once the pass verdict
//!   is measured, so a changed sign rebinds here.
//! - The region clip is the hardware scissor. Both enabled
//!   modes keep the inside of the inclusive rectangle,
//!   pixel-exact; clip-all scissors everything away and
//!   no-clip the whole target. A rectangle whose far edge
//!   leaves this target, yet names a surface GXM can
//!   address, was written for another target (region clip
//!   is context state and outlives its scene) and is not
//!   honoured, flagged so the caller logs it once. A bound
//!   past every addressable surface is a wrapped
//!   coordinate, not a foreign rectangle, and clamps into
//!   the target as the hardware truncates it.
//! - Orientation is presentation geometry, judged apart
//!   from guest geometry: a guest scene records into its
//!   own target unrotated, and the present quad inverts
//!   the surface transform exactly once when it spells
//!   its vertices against the display extent. Quarter
//!   turns swap the image axes (a portrait image under a
//!   landscape display); `INHERIT` names no geometry and
//!   refuses to spell.
//!
//! Resolution scale multiplies the guest rectangles
//! whole: eligibility and the foreign scissor test read
//! guest extents, recording binds scaled ones, and the
//! window-pixel factors read the scaled target the pixels
//! were written against. The viewport limits judge the
//! scaled rectangle recording binds, so a rectangle the
//! guest spelling carries can still refuse at the scale
//! the scene records; eligibility reads the unscaled
//! rectangle against the same limits, a necessary
//! condition the scaled judgement then decides whole.

use vitars_platform::gpu::{MAX_SURFACE_EXTENT, RegionClip, SCE_GXM_VIEWPORT_DISABLED};

/// The geometric transform the presentation engine applies
/// to a swapchain image on its way to the display: the
/// eight surface-transform values that name a rotation or
/// mirror.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Orientation {
    #[default]
    Identity,
    Rotate90,
    Rotate180,
    Rotate270,
    Mirror,
    MirrorRotate90,
    MirrorRotate180,
    MirrorRotate270,
}

impl Orientation {
    /// Every geometric orientation, in flag order.
    pub const ALL: [Self; 8] = [
        Self::Identity,
        Self::Rotate90,
        Self::Rotate180,
        Self::Rotate270,
        Self::Mirror,
        Self::MirrorRotate90,
        Self::MirrorRotate180,
        Self::MirrorRotate270,
    ];

    /// The surface-transform flag bit this orientation
    /// declares as `preTransform`.
    pub fn flag_bits(self) -> u32 {
        match self {
            Self::Identity => 0x0000_0001,
            Self::Rotate90 => 0x0000_0002,
            Self::Rotate180 => 0x0000_0004,
            Self::Rotate270 => 0x0000_0008,
            Self::Mirror => 0x0000_0010,
            Self::MirrorRotate90 => 0x0000_0020,
            Self::MirrorRotate180 => 0x0000_0040,
            Self::MirrorRotate270 => 0x0000_0080,
        }
    }

    /// The orientation one flag word names, or `None` where
    /// it names none: `INHERIT` (0x100) is not geometry,
    /// and a combination of bits is not one transform.
    pub fn from_flag_bits(bits: u32) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|orientation| orientation.flag_bits() == bits)
    }

    /// Whether the transform exchanges the image's axes, so
    /// the image extent is the display extent swapped.
    pub fn swaps_axes(self) -> bool {
        matches!(
            self,
            Self::Rotate90 | Self::Rotate270 | Self::MirrorRotate90 | Self::MirrorRotate270
        )
    }

    /// The image extent that presents on a display of
    /// `display` extent under this orientation.
    pub fn image_extent(self, display: (u32, u32)) -> (u32, u32) {
        if self.swaps_axes() {
            (display.1, display.0)
        } else {
            display
        }
    }

    /// The display extent an image of `image` extent
    /// presents as under this orientation.
    pub fn display_extent(self, image: (u32, u32)) -> (u32, u32) {
        // Swapping is its own inverse, as every mirror
        // combination is below.
        self.image_extent(image)
    }

    /// Where the presentation engine places an image clip
    /// point on the display, clip x right and y down.
    /// `preTransform` names the transform the content has
    /// already undergone, so the engine undoes it: content
    /// declared rotated 90 degrees clockwise turns back
    /// counter-clockwise. Mirrors are horizontal first and
    /// then rotated, as the flag names state.
    pub fn apply_clip(self, [x, y]: [f32; 2]) -> [f32; 2] {
        match self {
            Self::Identity => [x, y],
            Self::Rotate90 => [y, -x],
            Self::Rotate180 => [-x, -y],
            Self::Rotate270 => [-y, x],
            Self::Mirror => [-x, y],
            Self::MirrorRotate90 => [-y, -x],
            Self::MirrorRotate180 => [x, -y],
            Self::MirrorRotate270 => [y, x],
        }
    }

    /// The image clip point that presents at display clip
    /// point `point`. The present quad spells its vertices
    /// here, once, and the picture lands upright and
    /// unmirrored; applying it anywhere else as well would
    /// turn the picture by the transform instead.
    pub fn inverse_clip(self, point: [f32; 2]) -> [f32; 2] {
        // Quarter turns invert to the opposite quarter
        // turn; every mirror combination is its own
        // inverse.
        match self {
            Self::Rotate90 => Self::Rotate270.apply_clip(point),
            Self::Rotate270 => Self::Rotate90.apply_clip(point),
            _ => self.apply_clip(point),
        }
    }
}

/// The clip-space correction one draw's vertex stage
/// applies, as plain factors: the vertical sense, the
/// window-pixel mapping where the viewport stands
/// disabled, and the guest's depth mapping. Compared by
/// bits in the recording judgement, so a changed sense
/// rebinds exactly where it changed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClipTransform {
    /// +1 for the ordinary negative yScale, -1 where a
    /// positive yScale mirrors the pass.
    pub y_sense: f32,
    /// `2/W` and `2/H` over the scaled target where the
    /// position stands in window pixels (viewport
    /// disabled), `None` in clip space.
    pub window: Option<[f32; 2]>,
    pub depth_scale: f32,
    pub depth_offset: f32,
    /// The identity depth mapping stands assumed, not
    /// read: no viewport set, or a degenerate zScale.
    pub depth_assumed: bool,
    /// The clip-w sign word `shader` patches in once the
    /// pass verdict is measured: 1 uncorrected, -1
    /// negate the whole vector, 2 flip `w` alone. The
    /// transform judgement leaves it uncorrected; the
    /// measurement is shader work, not geometry.
    pub w_sign: f32,
}

impl ClipTransform {
    /// The same factors with the measured clip-w sign
    /// word patched in, as `shader` judges it.
    pub fn with_w_sign(self, w_sign: f32) -> Self {
        Self { w_sign, ..self }
    }

    /// The corrected clip position, spelled as the vertex
    /// stage spells it: the clip-w sign correction first,
    /// because the depth mapping reads the corrected `w`,
    /// then depth projectively, y negated once against
    /// the positive-height viewport and scaled by the
    /// guest sense, window pixels mapped onto clip space
    /// where the viewport stands disabled.
    pub fn apply(self, position: [f32; 4]) -> [f32; 4] {
        let [x, y, z, w] =
            super::shader::ClipW::from_sign_word(self.w_sign).apply(position);
        let mut out = [
            x,
            -y * self.y_sense,
            z * self.depth_scale + w * self.depth_offset,
            w,
        ];
        if let Some([x_factor, y_factor]) = self.window {
            out[0] = x * x_factor - w;
            out[1] = -(w - y * y_factor);
        }
        out
    }

    /// Whether two corrections spell the same factors,
    /// bit for bit: the recording judgement's comparison,
    /// where -0.0 and 0.0 are different spellings.
    pub fn same(self, other: Self) -> bool {
        self.y_sense.to_bits() == other.y_sense.to_bits()
            && self.window.map(|f| f.map(f32::to_bits)) == other.window.map(|f| f.map(f32::to_bits))
            && self.depth_scale.to_bits() == other.depth_scale.to_bits()
            && self.depth_offset.to_bits() == other.depth_offset.to_bits()
            && self.w_sign.to_bits() == other.w_sign.to_bits()
        // `depth_assumed` is a diagnostic about the
        // factors, not a factor: equal factors bind equal
        // however they were arrived at.
    }
}

/// The viewport limits the opened device carries, as
/// plain values from its limit query: the widest
/// rectangle it spells and the bounds range both edges
/// stand inside. Bounds stand whole: the caller rounds
/// the device's float range inward, so a rectangle this
/// judgement admits stands inside the range the device
/// named, never past a fractional edge it spelled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ViewportLimits {
    pub max_width: u32,
    pub max_height: u32,
    pub bounds_min: i32,
    pub bounds_max: i32,
}

impl ViewportLimits {
    /// The floor spelling eligibility judges against
    /// where no device stands stated: the rectangle the
    /// proven gate admitted, far edge now included.
    pub const FLOOR: Self = Self {
        max_width: 16384,
        max_height: 16384,
        bounds_min: -16384,
        bounds_max: 16384,
    };

    /// Whether one recorded rectangle stands whole
    /// inside these limits: extent within the device's
    /// dimensions, origin and far edge alike within its
    /// bounds range.
    pub fn carries(self, rect: [f32; 4]) -> bool {
        let [x, y, width, height] = rect;
        width > 0.0
            && height > 0.0
            && width <= self.max_width as f32
            && height <= self.max_height as f32
            && x >= self.bounds_min as f32
            && y >= self.bounds_min as f32
            && x + width <= self.bounds_max as f32
            && y + height <= self.bounds_max as f32
    }

    /// Whether the whole-extent rectangle at the origin
    /// stands inside these limits, as the auxiliary
    /// passes and the present quad record it: extent
    /// within the device's dimensions and its far edge
    /// within the bounds range, judged in integers so
    /// an extent one past the bounds edge never rounds
    /// inside it.
    pub fn carries_extent(self, width: u32, height: u32) -> bool {
        width > 0
            && height > 0
            && width <= self.max_width
            && height <= self.max_height
            && self.bounds_min <= 0
            && i64::from(width) <= i64::from(self.bounds_max)
            && i64::from(height) <= i64::from(self.bounds_max)
    }
}

/// The scene-wide half of the transform: the orientation
/// the scene presents under, the guest extent it records
/// at, the resolution scale and the viewport limits the
/// opened device carries. Fixed for the scene; a draw
/// judged against another context refuses in the scene
/// lifecycle rather than recording turned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SceneTransform {
    pub orientation: Orientation,
    pub guest_extent: (u32, u32),
    pub scale: u32,
    pub viewport_limits: ViewportLimits,
}

impl SceneTransform {
    /// The scaled target extent recording binds against.
    pub fn target_extent(self) -> (u32, u32) {
        (
            self.guest_extent.0.saturating_mul(self.scale),
            self.guest_extent.1.saturating_mul(self.scale),
        )
    }
}

/// One draw's guest geometry state, as captured: the
/// viewport registers with their enable word, and the
/// region clip.
#[derive(Clone, Copy, Debug)]
pub struct GuestGeometry {
    pub viewport_enable: u32,
    /// `[xOffset, xScale, yOffset, yScale, zOffset,
    /// zScale]`, offset and half-extent scale in pixels.
    pub viewport: [f32; 6],
    pub region_clip: RegionClip,
}

/// The judged transform one draw records with: the scaled
/// viewport rectangle and scissor the dynamic state binds,
/// the clip correction the vertex stage applies, and the
/// scene context it was judged under.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DrawTransform {
    pub context: SceneTransform,
    /// `(x, y, width, height)` in scaled target pixels,
    /// positive height; min/max depth are 0 and 1, the
    /// depth mapping living in `clip` alone.
    pub viewport: [f32; 4],
    /// `(x, y, width, height)` in scaled target pixels.
    pub scissor: [i32; 4],
    pub clip: ClipTransform,
    /// The region clip named another target and was not
    /// honoured; the caller logs it once per rectangle.
    pub scissor_foreign: bool,
}

/// Why judging a transform refused. Named so the log
/// spells the condition; a refused draw records nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransformRefusal {
    /// The recorded viewport rectangle stands past the
    /// opened device's viewport limits. `detail` is the
    /// largest component magnitude, the viewport family's
    /// detail word.
    ViewportOutOfBounds { detail: u64 },
    /// The scene context names no target: a zero guest
    /// extent or a zero scale records nowhere.
    NoTarget,
}

/// The viewport family's refusal detail where the guest
/// rectangle stands past `limits`, or `None` where it
/// spells (whole-target shapes included). Eligibility
/// reads the unscaled rectangle here, a necessary
/// condition at any scale at or past one; the transform
/// judgement reads the scaled rectangle recording binds
/// against the same limits whole.
pub fn viewport_refusal_detail(
    enable: u32,
    viewport: &[f32; 6],
    limits: ViewportLimits,
) -> Option<u64> {
    if !viewport_spelled(enable, viewport) {
        return None;
    }
    let (x, y, width, height) = guest_viewport_rect(enable, viewport, (0, 0));
    if limits.carries([x, y, width, height]) {
        return None;
    }
    Some(viewport_detail(viewport))
}

/// The viewport family's detail word: the largest
/// register magnitude, as extraction spells it.
fn viewport_detail(viewport: &[f32; 6]) -> u64 {
    viewport
        .iter()
        .map(|value| value.abs() as u64)
        .max()
        .unwrap_or(0)
}

/// The guest viewport rectangle in guest pixels, or the
/// whole guest target where the registers spell no
/// narrowing. A spelled rectangle still passes the bounds
/// judgement in [`viewport_refusal_detail`] before the
/// caller scales it.
fn guest_viewport_rect(
    enable: u32,
    viewport: &[f32; 6],
    guest_extent: (u32, u32),
) -> (f32, f32, f32, f32) {
    if !viewport_spelled(enable, viewport) {
        return (0.0, 0.0, guest_extent.0 as f32, guest_extent.1 as f32);
    }
    (
        viewport[0] - viewport[1].abs(),
        viewport[2] - viewport[3].abs(),
        2.0 * viewport[1].abs(),
        2.0 * viewport[3].abs(),
    )
}

/// Whether the registers spell a rectangle of their own,
/// against covering the whole target.
fn viewport_spelled(enable: u32, viewport: &[f32; 6]) -> bool {
    enable != SCE_GXM_VIEWPORT_DISABLED
        && !viewport.iter().all(|value| *value == 0.0)
        && viewport.iter().all(|value| value.is_finite())
        && viewport[1] != 0.0
        && viewport[3] != 0.0
}

/// The guest scissor in guest pixels and whether the
/// region clip was foreign to this target.
fn guest_scissor(clip: &RegionClip, guest_extent: (u32, u32)) -> ((u32, u32, u32, u32), bool) {
    let (width, height) = guest_extent;
    let whole = (0, 0, width, height);
    match clip.mode & 0xc000_0000 {
        RegionClip::NONE => (whole, false),
        RegionClip::ALL => ((0, 0, 0, 0), false),
        // Both enabled modes keep the inside. A far edge
        // outside this target but inside every surface GXM
        // can address names another target: not honoured.
        // A bound past that cap is a wrapped coordinate
        // and clamps below instead.
        _ if (clip.rect[2] >= width || clip.rect[3] >= height)
            && clip.rect[2] < MAX_SURFACE_EXTENT
            && clip.rect[3] < MAX_SURFACE_EXTENT =>
        {
            (whole, true)
        }
        _ => {
            let [x0, y0, x1, y1] = clip.rect;
            let x = x0.min(width);
            let y = y0.min(height);
            // Inclusive far edges; saturating so a wrapped
            // bound clamps instead of wrapping to empty.
            let right = x1.saturating_add(1).min(width);
            let bottom = y1.saturating_add(1).min(height);
            (
                (x, y, right.saturating_sub(x), bottom.saturating_sub(y)),
                false,
            )
        }
    }
}

/// Judge one draw's transform whole, once: viewport
/// rectangle, scissor and clip correction from the guest
/// geometry under the scene context, scaled for recording.
/// Pure: the same inputs always answer the same transform.
pub fn judge(
    context: SceneTransform,
    guest: &GuestGeometry,
) -> Result<DrawTransform, TransformRefusal> {
    if context.guest_extent.0 == 0 || context.guest_extent.1 == 0 || context.scale == 0 {
        return Err(TransformRefusal::NoTarget);
    }
    let scale = context.scale as f32;
    let (vx, vy, vw, vh) =
        guest_viewport_rect(guest.viewport_enable, &guest.viewport, context.guest_extent);
    let viewport = [vx * scale, vy * scale, vw * scale, vh * scale];
    // The recorded rectangle whole against the opened
    // device's limits: a spelled rectangle eligibility
    // carried unscaled can still stand past them at the
    // scene's scale, and a whole-target rectangle stands
    // under the same limits as any other.
    if !context.viewport_limits.carries(viewport) {
        let detail = if viewport_spelled(guest.viewport_enable, &guest.viewport) {
            viewport_detail(&guest.viewport)
        } else {
            u64::from(context.target_extent().0.max(context.target_extent().1))
        };
        return Err(TransformRefusal::ViewportOutOfBounds { detail });
    }

    let ((sx, sy, sw, sh), scissor_foreign) =
        guest_scissor(&guest.region_clip, context.guest_extent);
    let scissor = [
        sx.saturating_mul(context.scale) as i32,
        sy.saturating_mul(context.scale) as i32,
        sw.saturating_mul(context.scale) as i32,
        sh.saturating_mul(context.scale) as i32,
    ];

    let values = guest.viewport;
    let (depth_scale, depth_offset, depth_assumed) = if values.iter().all(|value| *value == 0.0)
        || !values[5].is_finite()
        || !values[4].is_finite()
        || values[5] == 0.0
    {
        (1.0, 0.0, true)
    } else {
        (values[5], values[4], false)
    };
    let target = context.target_extent();
    let clip = ClipTransform {
        y_sense: if values[3] > 0.0 { -1.0 } else { 1.0 },
        window: (guest.viewport_enable == SCE_GXM_VIEWPORT_DISABLED)
            .then(|| [2.0 / target.0 as f32, 2.0 / target.1 as f32]),
        depth_scale,
        depth_offset,
        depth_assumed,
        w_sign: 1.0,
    };
    Ok(DrawTransform {
        context,
        viewport,
        scissor,
        clip,
        scissor_foreign,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn context() -> SceneTransform {
        SceneTransform {
            orientation: Orientation::Identity,
            guest_extent: (8, 4),
            scale: 1,
            viewport_limits: ViewportLimits::FLOOR,
        }
    }

    fn guest(viewport: [f32; 6]) -> GuestGeometry {
        GuestGeometry {
            viewport_enable: 0,
            viewport,
            region_clip: RegionClip {
                mode: RegionClip::NONE,
                rect: [0; 4],
            },
        }
    }

    #[test]
    fn every_orientation_round_trips_its_flag_and_its_inverse() {
        for orientation in Orientation::ALL {
            assert_eq!(
                Orientation::from_flag_bits(orientation.flag_bits()),
                Some(orientation)
            );
            for point in [[-1.0, -1.0], [1.0, -1.0], [0.25, 0.75]] {
                assert_eq!(
                    orientation.apply_clip(orientation.inverse_clip(point)),
                    point,
                    "{orientation:?} {point:?}"
                );
            }
            assert_eq!(
                orientation.display_extent(orientation.image_extent((8, 4))),
                (8, 4)
            );
        }
        // INHERIT and combined bits name no geometry.
        assert_eq!(Orientation::from_flag_bits(0x100), None);
        assert_eq!(Orientation::from_flag_bits(0x3), None);
        assert_eq!(Orientation::from_flag_bits(0), None);
        // Quarter turns are portrait under a landscape
        // display; mirrors keep the axes.
        assert_eq!(Orientation::Rotate90.image_extent((8, 4)), (4, 8));
        assert_eq!(Orientation::MirrorRotate270.image_extent((8, 4)), (4, 8));
        assert_eq!(Orientation::Mirror.image_extent((8, 4)), (8, 4));
        // The drawn corner lands where the display wants
        // it: top-left under a clockwise quarter turn is
        // spelled toward the image's top-right, since the
        // engine undoes the declared turn counter-clockwise.
        assert_eq!(
            Orientation::Rotate90.inverse_clip([-1.0, -1.0]),
            [1.0, -1.0]
        );
        assert_eq!(Orientation::Mirror.inverse_clip([-1.0, -1.0]), [1.0, -1.0]);
    }

    #[test]
    fn the_viewport_rectangle_is_offset_and_half_extent() {
        // The oracle spelling: whole 8x4 target.
        let whole = judge(context(), &guest([4.0, 4.0, 2.0, -2.0, 0.5, 0.5])).expect("whole");
        assert_eq!(whole.viewport, [0.0, 0.0, 8.0, 4.0]);
        assert_eq!(whole.scissor, [0, 0, 8, 4]);
        assert_eq!(whole.clip.y_sense, 1.0);
        assert_eq!(
            (whole.clip.depth_scale, whole.clip.depth_offset),
            (0.5, 0.5)
        );
        assert!(!whole.clip.depth_assumed);
        assert_eq!(whole.clip.window, None);

        // A quarter rectangle at the top-left, ordinary
        // negative yScale.
        let quarter = judge(context(), &guest([2.0, 2.0, 1.0, -1.0, 0.0, 1.0])).expect("quarter");
        assert_eq!(quarter.viewport, [0.0, 0.0, 4.0, 2.0]);

        // Positive yScale: same rectangle, mirrored sense.
        let mirrored = judge(context(), &guest([2.0, 2.0, 1.0, 1.0, 0.0, 1.0])).expect("mirrored");
        assert_eq!(mirrored.viewport, quarter.viewport);
        assert_eq!(mirrored.clip.y_sense, -1.0);

        // Negative xScale: magnitude spells the rectangle,
        // no horizontal sense rides along.
        let negative_x = judge(context(), &guest([2.0, -2.0, 1.0, -1.0, 0.0, 1.0])).expect("neg x");
        assert_eq!(negative_x.viewport, quarter.viewport);
        assert_eq!(negative_x.clip.y_sense, 1.0);

        // A rectangle leaving the framebuffer stands exact;
        // the scissor clips it.
        let leaving = judge(context(), &guest([0.0, 8.0, 2.0, -2.0, 0.0, 1.0])).expect("leaving");
        assert_eq!(leaving.viewport, [-8.0, 0.0, 16.0, 4.0]);
    }

    #[test]
    fn whole_target_shapes_and_the_bounds_refusal() {
        for (enable, viewport) in [
            (SCE_GXM_VIEWPORT_DISABLED, [4.0, 4.0, 2.0, -2.0, 0.5, 0.5]),
            (0, [0.0; 6]),
            (0, [f32::NAN, 4.0, 2.0, -2.0, 0.5, 0.5]),
            (0, [4.0, 0.0, 2.0, -2.0, 0.5, 0.5]),
            (0, [4.0, 4.0, 2.0, 0.0, 0.5, 0.5]),
        ] {
            let mut shape = guest(viewport);
            shape.viewport_enable = enable;
            let judged = judge(context(), &shape).expect("whole target");
            assert_eq!(judged.viewport, [0.0, 0.0, 8.0, 4.0], "{viewport:?}");
            assert_eq!(viewport_refusal_detail(enable, &viewport, ViewportLimits::FLOOR), None);
        }
        // Past the floor refuses with the largest magnitude
        // as detail, exactly the extraction spelling.
        let huge = [20000.0, 20000.0, 20000.0, -20000.0, 0.5, 0.5];
        assert_eq!(viewport_refusal_detail(0, &huge, ViewportLimits::FLOOR), Some(20000));
        assert_eq!(
            judge(context(), &guest(huge)),
            Err(TransformRefusal::ViewportOutOfBounds { detail: 20000 })
        );
        // A narrow rectangle far past the floor's far
        // edge refuses too: origin and extent alone
        // passing never spelled its far edge inside.
        let far = [20000.0, 4.0, 20000.0, -2.0, 0.5, 0.5];
        assert_eq!(viewport_refusal_detail(0, &far, ViewportLimits::FLOOR), Some(20000));
        assert_eq!(
            judge(context(), &guest(far)),
            Err(TransformRefusal::ViewportOutOfBounds { detail: 20000 })
        );
        // At the floor it spells: extent 16384, origin
        // -16384.
        let edge = judge(context(), &guest([0.0, 8192.0, 0.0, -8192.0, 0.0, 1.0])).expect("edge");
        assert_eq!(edge.viewport, [-8192.0, -8192.0, 16384.0, 16384.0]);
        // The device's own limits decide, not the floor:
        // a wider device carries the far rectangle whole,
        // a narrower one refuses a rectangle the floor
        // carried.
        let wide = ViewportLimits {
            max_width: 32768,
            max_height: 32768,
            bounds_min: -32768,
            bounds_max: 32767,
        };
        assert_eq!(viewport_refusal_detail(0, &far, wide), None);
        let mut wide_context = context();
        wide_context.viewport_limits = wide;
        assert_eq!(
            judge(wide_context, &guest(far)).expect("wide").viewport,
            [19996.0, 19998.0, 8.0, 4.0]
        );
        let narrow = ViewportLimits {
            max_width: 8192,
            max_height: 8192,
            bounds_min: -8192,
            bounds_max: 8191,
        };
        assert_eq!(
            viewport_refusal_detail(0, &[0.0, 8192.0, 0.0, -8192.0, 0.0, 1.0], narrow),
            Some(8192)
        );
        // Resolution scale judges the recorded rectangle:
        // a guest width the floor carries doubles past
        // it, and the same scene at scale one spells.
        let scaled_guest = [0.0, 4500.0, 2.0, -2.0, 0.5, 0.5];
        assert_eq!(
            viewport_refusal_detail(0, &scaled_guest, ViewportLimits::FLOOR),
            None
        );
        let mut scaled = context();
        scaled.scale = 2;
        assert_eq!(
            judge(scaled, &guest(scaled_guest)),
            Err(TransformRefusal::ViewportOutOfBounds { detail: 4500 })
        );
        assert!(judge(context(), &guest(scaled_guest)).is_ok());
        // The whole-extent rectangle the auxiliary and
        // present passes record stands under the same
        // limits whole: an extent at the device's
        // dimension but one past its bounds edge - the
        // 8192-wide destination on a device bounding
        // viewports at 8191 - spells nowhere, one inside
        // spells, and a zero extent or an origin the
        // bounds range stands past spells nowhere either.
        assert!(!narrow.carries_extent(8192, 4));
        assert!(narrow.carries_extent(8191, 8191));
        assert!(!narrow.carries_extent(0, 4));
        assert!(!narrow.carries_extent(4, 0));
        assert!(!ViewportLimits {
            bounds_min: 1,
            ..narrow
        }
        .carries_extent(4, 4));
        assert!(wide.carries_extent(32767, 32767));
        assert!(!wide.carries_extent(32768, 4));
        // No target refuses by name.
        let mut no_target = context();
        no_target.scale = 0;
        assert_eq!(
            judge(no_target, &guest([4.0, 4.0, 2.0, -2.0, 0.5, 0.5])),
            Err(TransformRefusal::NoTarget)
        );
    }

    #[test]
    fn the_clip_correction_applies_each_sense_once() {
        // Ordinary: y negated once, depth projective.
        let ordinary = judge(context(), &guest([4.0, 4.0, 2.0, -2.0, 0.5, 0.5])).expect("ordinary");
        assert_eq!(
            ordinary.clip.apply([0.5, 0.25, 0.0, 1.0]),
            [0.5, -0.25, 0.5, 1.0]
        );
        // Behind the eye the depth plane stays projective:
        // no divide, no guard, same formula.
        assert_eq!(
            ordinary.clip.apply([0.0, 0.0, -2.0, -1.0])[2],
            -1.5
        );
        // Mirrored pass: the negation negates.
        let mirrored = judge(context(), &guest([4.0, 4.0, 2.0, 2.0, 0.0, 1.0])).expect("mirrored");
        assert_eq!(mirrored.clip.apply([0.5, 0.25, 0.0, 1.0])[1], 0.25);
        // Disabled: window pixels map onto clip space,
        // top-left pixel corner to (-1, -1), centre to 0.
        let mut disabled = guest([4.0, 4.0, 2.0, -2.0, 0.5, 0.5]);
        disabled.viewport_enable = SCE_GXM_VIEWPORT_DISABLED;
        let window = judge(context(), &disabled).expect("window");
        assert_eq!(window.clip.window, Some([0.25, 0.5]));
        assert_eq!(
            window.clip.apply([0.0, 0.0, 0.0, 1.0]),
            [-1.0, -1.0, 0.5, 1.0]
        );
        assert_eq!(
            window.clip.apply([4.0, 2.0, 0.0, 1.0]),
            [0.0, 0.0, 0.5, 1.0]
        );
        assert_eq!(
            window.clip.apply([8.0, 4.0, 0.0, 1.0]),
            [1.0, 1.0, 0.5, 1.0]
        );
        // No viewport set: identity depth, said assumed.
        let unset = judge(context(), &guest([0.0; 6])).expect("unset");
        assert!(unset.clip.depth_assumed);
        assert_eq!(
            (unset.clip.depth_scale, unset.clip.depth_offset),
            (1.0, 0.0)
        );
        // Degenerate zScale assumes identity too.
        let degenerate = judge(context(), &guest([4.0, 4.0, 2.0, -2.0, 0.5, 0.0])).expect("degen");
        assert!(degenerate.clip.depth_assumed);
    }

    #[test]
    fn the_scissor_keeps_the_inside_and_tells_foreign_from_wrapped() {
        let scissored = |mode: u32, rect: [u32; 4]| {
            let mut shape = guest([4.0, 4.0, 2.0, -2.0, 0.5, 0.5]);
            shape.region_clip = RegionClip { mode, rect };
            judge(context(), &shape).expect("scissor")
        };
        // Inclusive rectangle, both enabled modes alike.
        for mode in [RegionClip::INSIDE, RegionClip::OUTSIDE] {
            let judged = scissored(mode, [1, 1, 6, 2]);
            assert_eq!(judged.scissor, [1, 1, 6, 2], "{mode:#x}");
            assert!(!judged.scissor_foreign);
        }
        assert_eq!(
            scissored(RegionClip::ALL, [0, 0, 7, 3]).scissor,
            [0, 0, 0, 0]
        );
        assert_eq!(
            scissored(RegionClip::NONE, [1, 1, 2, 2]).scissor,
            [0, 0, 8, 4]
        );
        // Written for a larger target: not honoured, flagged.
        let foreign = scissored(RegionClip::INSIDE, [0, 0, 1023, 127]);
        assert_eq!(foreign.scissor, [0, 0, 8, 4]);
        assert!(foreign.scissor_foreign);
        // A wrapped bound names no surface: clamped, kept.
        let wrapped = scissored(RegionClip::INSIDE, [0, 1, u32::MAX - 714, 2]);
        assert_eq!(wrapped.scissor, [0, 1, 8, 2]);
        assert!(!wrapped.scissor_foreign);
        // Inverted and past-the-edge origins clamp to empty
        // where the far edge still names this target.
        assert_eq!(
            scissored(RegionClip::INSIDE, [6, 0, 2, 3]).scissor,
            [6, 0, 0, 4]
        );
    }

    #[test]
    fn scale_multiplies_the_judged_rectangles_whole() {
        let mut scaled = context();
        scaled.scale = 2;
        scaled.orientation = Orientation::Rotate90;
        let mut shape = guest([2.0, 2.0, 1.0, -1.0, 0.0, 1.0]);
        shape.region_clip = RegionClip {
            mode: RegionClip::INSIDE,
            rect: [1, 1, 6, 2],
        };
        let judged = judge(scaled, &shape).expect("scaled");
        assert_eq!(judged.viewport, [0.0, 0.0, 8.0, 4.0]);
        assert_eq!(judged.scissor, [2, 2, 12, 4]);
        assert_eq!(judged.context.target_extent(), (16, 8));
        // Orientation rides the context untouched: guest
        // geometry is judged unrotated, the present quad
        // inverts the orientation once.
        assert_eq!(judged.context.orientation, Orientation::Rotate90);
        // Window factors read the scaled target.
        shape.viewport_enable = SCE_GXM_VIEWPORT_DISABLED;
        let window = judge(scaled, &shape).expect("window scaled");
        assert_eq!(window.clip.window, Some([2.0 / 16.0, 2.0 / 8.0]));
    }

    /// Speed shape, run explicitly. Synthetic: judging one
    /// transform whole against re-deriving the viewport
    /// rectangle, scissor and clip factors at three sites
    /// per draw, on this host only. It prices the judgement
    /// shape, not either renderer or a phone frame.
    #[test]
    #[ignore = "bench: run with --ignored"]
    fn bench_transform_judgement_synthetic() {
        let rounds = 100_000u64;
        let mut shape = guest([2.0, 2.0, 1.0, -1.0, 0.5, 0.5]);
        shape.region_clip = RegionClip {
            mode: RegionClip::INSIDE,
            rect: [1, 1, 6, 2],
        };
        let start = std::time::Instant::now();
        let mut judged = 0.0f32;
        for _ in 0..rounds {
            judged += judge(context(), &shape).expect("judge").viewport[2];
        }
        let once = start.elapsed();
        let start = std::time::Instant::now();
        let mut rederived = 0.0f32;
        for _ in 0..rounds {
            // Three sites each re-reading the registers:
            // rectangle, scissor, sense and depth.
            for _ in 0..3 {
                let rect = guest_viewport_rect(0, &shape.viewport, (8, 4));
                let (scissor, _) = guest_scissor(&shape.region_clip, (8, 4));
                rederived += rect.2 + scissor.2 as f32;
            }
        }
        eprintln!(
            "transform judgement x{rounds} (synthetic): once {once:?}, re-derived {:?}",
            start.elapsed()
        );
        assert!(judged > 0.0 && rederived > 0.0);
    }
}
