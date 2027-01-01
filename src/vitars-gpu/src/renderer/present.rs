//! Present judgement, written from zero for the
//! refounded renderer (`docs/vulkan-restructure.md`,
//! restart 2026-12-27).
//!
//! Present is decided here once, as plain values the
//! recorder spells into a swapchain and one textured
//! quad: which surface terms stand (format, present
//! mode, orientation, extents, image count, alpha),
//! where the picture lands on the display under the
//! scaling setting, the quad vertices that invert the
//! orientation exactly once, the filter words the
//! fragment stage reads, whether a retained picture
//! uploads again, and what an acquire/present cycle
//! concluded. Recording re-derives none of it: a second
//! derivation is how a picture ends up letterboxed
//! against the stored image extent under a quarter
//! turn, or turned twice.
//!
//! The rules, re-derived from the proven present path's
//! measured behaviour:
//!
//! - The guest picture is already sRGB-encoded bytes, so
//!   an UNORM surface in the sRGB colour space shows it
//!   unchanged and an sRGB surface format would encode
//!   it a second time: UNORM first, then sRGB, then
//!   whatever the surface offers first. One undefined
//!   entry means any format is allowed.
//! - FIFO is the one mode every surface must offer and
//!   matches vsync; with vsync off, mailbox then
//!   immediate win where offered.
//! - The surface's current transform is preferred:
//!   declaring it is pre-rotation, so the swapchain
//!   terms match the surface as it stands and no
//!   compositor rotation pass stands between. Identity
//!   next, then the first supported geometric
//!   orientation in flag order; inherit alone names no
//!   geometry and refuses.
//! - The surface's current extent is authoritative
//!   where it states one. Under a quarter turn a
//!   driver may state it in display orientation or
//!   in the image's native one; the wanted display's
//!   shape decides which, and the stored image extent
//!   is the display extent turned by the orientation. Where the surface leaves the extent
//!   to the swapchain, the wanted display extent turns
//!   into image orientation and clamps to the surface's
//!   allowed range there.
//! - One image past the minimum, so presenting never
//!   waits on the image being drawn; the picture is
//!   opaque, so no compositing is preferred.
//! - Scaling judges against the display extent, never
//!   the stored image extent: fit is the largest
//!   aspect-keeping rectangle, integer the largest
//!   whole multiple (falling back to fit where the
//!   picture is larger than the display, since a
//!   multiple below one does not exist), stretch the
//!   whole display. The quad spells that rectangle in
//!   display clip space, top edge at v=0 because the
//!   first uploaded row is the picture's top, and each
//!   vertex crosses the orientation inverse once.
//! - The fragment words carry the source extent, the
//!   filter mode and the seam scale's inverse: the
//!   texel footprint one output pixel covers, per
//!   source axis, capped at one texel so a downscale
//!   spells plain bilinear. The footprint is constant
//!   over an affine quad, so it is judged here instead
//!   of by derivatives a pixel; a quad whose triangles
//!   disagree answers zero and the shader falls back
//!   to its derivatives.
//! - A retained picture uploads only where its identity
//!   is not the one the texture already holds, and it
//!   counts as held only where the cycle actually
//!   presented: an out-of-date or failed cycle uploads
//!   again rather than sampling whatever stands there.

use vitars_platform::knobs::PresentFilter;

use super::transform::{Orientation, ViewportLimits};

/// How the picture is fitted to the display. Mirrors
/// the frontend scaling setting the shell passes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Scaling {
    /// Largest size that fits, aspect kept.
    #[default]
    Fit,
    /// Largest integer multiple that fits.
    Integer,
    /// Fill the display, aspect ignored.
    Stretch,
}

/// What one acquire and present cycle concluded.
/// `Suboptimal` presented but the swapchain no longer
/// matches the surface, and `OutOfDate` presented
/// nothing; both ask the caller to resize before the
/// next frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PresentOutcome {
    Presented,
    Suboptimal,
    OutOfDate,
}

/// One surface format as plain values: the channel
/// order and encoding the quad pipeline must match,
/// and whether the colour space is the sRGB one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurfaceFormat {
    Rgba8Unorm,
    Bgra8Unorm,
    Rgba8Srgb,
    Bgra8Srgb,
    /// The surface allows any format; the caller
    /// spells the RGBA8 UNORM default.
    Undefined,
    /// A format outside the preferred spellings,
    /// carried by its raw value so the recorder can
    /// spell it back exactly.
    Other(i32),
}

/// One offered surface format with its colour space.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OfferedFormat {
    pub format: SurfaceFormat,
    pub srgb_colour_space: bool,
    /// The colour space by its raw value, so the
    /// recorder spells the offered pair back exactly
    /// even where one format stands in two spaces.
    pub colour_space: i32,
}

/// A present mode the surface offers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PresentMode {
    Fifo,
    Mailbox,
    Immediate,
    Other(i32),
}

/// A composite-alpha mode the surface supports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompositeAlpha {
    Opaque,
    PreMultiplied,
    PostMultiplied,
    Inherit,
}

/// The surface capabilities present judgement reads,
/// as plain values read off the driver once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SurfaceCaps {
    /// The extent the surface states, or `None` where
    /// it leaves the extent to the swapchain. Under a
    /// quarter turn it may stand in either orientation;
    /// `choose_extents` reads it against the wanted
    /// display's shape.
    pub current_extent: Option<(u32, u32)>,
    pub min_extent: (u32, u32),
    pub max_extent: (u32, u32),
    pub min_images: u32,
    /// Zero means no upper bound.
    pub max_images: u32,
    /// The transform the surface stands in now, where
    /// it names geometry.
    pub current_transform: Option<Orientation>,
    /// Supported transform flag bits, inherit included
    /// where offered.
    pub supported_transforms: u32,
    pub colour_attachment: bool,
}

/// The swapchain terms one surface stands on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SwapchainTerms {
    pub format: OfferedFormat,
    pub mode: PresentMode,
    pub orientation: Orientation,
    /// The stored image extent, in the image's own
    /// orientation.
    pub image_extent: (u32, u32),
    /// The extent as the display shows it; scaling
    /// judges against this.
    pub display_extent: (u32, u32),
    pub image_count: u32,
    pub alpha: CompositeAlpha,
}

/// Why present judgement refused. Named so the log
/// spells the condition; a refused present records
/// and acquires nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PresentRefusal {
    /// The surface cannot take a colour attachment.
    NoColourAttachment,
    /// Only inherit is offered: no geometry to draw
    /// against.
    UnsupportedTransform,
    /// The judged extent is zero: the surface is not
    /// sized yet, retry when a real size arrives.
    SurfaceUnsized,
    /// The clear colour is not finite.
    NonFiniteClear,
    /// The picture extent is zero, past the device
    /// limit, or its bytes do not match its extent.
    PictureShape,
    /// The display extent names nowhere to present.
    NoDisplay,
    /// The stored image extent the quad rasterises at
    /// whole stands past the opened device's viewport
    /// limits: its dimensions, or the bounds range its
    /// far edge stands inside.
    ViewportOutOfBounds,
    /// The guest final image named for present no
    /// longer stands at the generation it was handed
    /// back at: a later scene wrote or sampled it, or
    /// retention retired it.
    FinalImageGone,
}

/// Judge the swapchain terms whole for a surface at
/// the wanted display size. Pure: the same surface
/// always answers the same terms.
pub fn judge_terms(
    caps: &SurfaceCaps,
    formats: &[OfferedFormat],
    modes: &[PresentMode],
    alphas: &[CompositeAlpha],
    wanted_display: (u32, u32),
    vsync: bool,
) -> Result<SwapchainTerms, PresentRefusal> {
    if !caps.colour_attachment {
        return Err(PresentRefusal::NoColourAttachment);
    }
    let orientation =
        choose_orientation(caps).ok_or(PresentRefusal::UnsupportedTransform)?;
    let (image_extent, display_extent) = choose_extents(caps, wanted_display, orientation);
    if image_extent.0 == 0 || image_extent.1 == 0 {
        return Err(PresentRefusal::SurfaceUnsized);
    }
    Ok(SwapchainTerms {
        format: choose_format(formats),
        mode: choose_mode(modes, vsync),
        orientation,
        image_extent,
        display_extent,
        image_count: choose_image_count(caps),
        alpha: choose_alpha(alphas),
    })
}

fn choose_format(formats: &[OfferedFormat]) -> OfferedFormat {
    let default = OfferedFormat {
        format: SurfaceFormat::Rgba8Unorm,
        srgb_colour_space: true,
        // SRGB_NONLINEAR, the default pair's space.
        colour_space: 0,
    };
    if formats.len() == 1 && formats[0].format == SurfaceFormat::Undefined {
        return default;
    }
    for want in [
        SurfaceFormat::Rgba8Unorm,
        SurfaceFormat::Bgra8Unorm,
        SurfaceFormat::Rgba8Srgb,
        SurfaceFormat::Bgra8Srgb,
    ] {
        if let Some(found) = formats
            .iter()
            .find(|offered| offered.format == want && offered.srgb_colour_space)
        {
            return *found;
        }
    }
    formats.first().copied().unwrap_or(default)
}

fn choose_mode(modes: &[PresentMode], vsync: bool) -> PresentMode {
    if !vsync {
        for mode in [PresentMode::Mailbox, PresentMode::Immediate] {
            if modes.contains(&mode) {
                return mode;
            }
        }
    }
    if modes.contains(&PresentMode::Fifo) {
        PresentMode::Fifo
    } else {
        modes.first().copied().unwrap_or(PresentMode::Fifo)
    }
}

fn choose_orientation(caps: &SurfaceCaps) -> Option<Orientation> {
    if let Some(current) = caps.current_transform
        && caps.supported_transforms & current.flag_bits() != 0
    {
        return Some(current);
    }
    if caps.supported_transforms & Orientation::Identity.flag_bits() != 0 {
        return Some(Orientation::Identity);
    }
    Orientation::ALL
        .into_iter()
        .find(|orientation| caps.supported_transforms & orientation.flag_bits() != 0)
}

fn choose_extents(
    caps: &SurfaceCaps,
    wanted_display: (u32, u32),
    orientation: Orientation,
) -> ((u32, u32), (u32, u32)) {
    if let Some(current) = caps.current_extent {
        // Drivers disagree on the stated extent under a
        // quarter turn: some state it in display
        // orientation, some in the image's native one.
        // The wanted display's shape decides: where the
        // stated shape disagrees with it, the stated
        // extent already stands in image orientation
        // and turns back to the display.
        let stated_in_image = orientation.swaps_axes()
            && current.0 != 0
            && current.1 != 0
            && current.0 != current.1
            && wanted_display.0 != wanted_display.1
            && (current.0 > current.1) != (wanted_display.0 > wanted_display.1);
        let display = if stated_in_image {
            orientation.display_extent(current)
        } else {
            current
        };
        return (orientation.image_extent(display), display);
    }
    let wanted = orientation.image_extent(wanted_display);
    let image = (
        wanted.0.clamp(caps.min_extent.0, caps.max_extent.0),
        wanted.1.clamp(caps.min_extent.1, caps.max_extent.1),
    );
    (image, orientation.display_extent(image))
}

fn choose_image_count(caps: &SurfaceCaps) -> u32 {
    let wanted = caps.min_images.saturating_add(1);
    if caps.max_images == 0 {
        wanted
    } else {
        wanted.min(caps.max_images)
    }
}

fn choose_alpha(alphas: &[CompositeAlpha]) -> CompositeAlpha {
    [
        CompositeAlpha::Opaque,
        CompositeAlpha::PreMultiplied,
        CompositeAlpha::PostMultiplied,
        CompositeAlpha::Inherit,
    ]
    .into_iter()
    .find(|mode| alphas.contains(mode))
    .unwrap_or(CompositeAlpha::Opaque)
}

/// Where the picture lands on the display, in display
/// pixels: `(x, y, width, height)`, centred where the
/// scaling leaves bars.
pub fn scale_rect(scaling: Scaling, picture: (u32, u32), display: (u32, u32)) -> (u32, u32, u32, u32) {
    let (dw, dh) = (picture.0.max(1), picture.1.max(1));
    let (fw, fh) = display;
    match scaling {
        Scaling::Stretch => (0, 0, fw, fh),
        Scaling::Integer => {
            let multiple = ((fw / dw).min(fh / dh)).max(1);
            let (w, h) = (dw.saturating_mul(multiple), dh.saturating_mul(multiple));
            if w > fw || h > fh {
                fit_rect((dw, dh), display)
            } else {
                ((fw - w) / 2, (fh - h) / 2, w, h)
            }
        }
        Scaling::Fit => fit_rect((dw, dh), display),
    }
}

fn fit_rect(picture: (u32, u32), display: (u32, u32)) -> (u32, u32, u32, u32) {
    let scale = (f64::from(display.0) / f64::from(picture.0.max(1)))
        .min(f64::from(display.1) / f64::from(picture.1.max(1)));
    let w = (f64::from(picture.0) * scale) as u32;
    let h = (f64::from(picture.1) * scale) as u32;
    (
        display.0.saturating_sub(w) / 2,
        display.1.saturating_sub(h) / 2,
        w,
        h,
    )
}

/// One present-quad vertex: clip position at one
/// depth, and the texture coordinate sampled there.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PresentVertex {
    pub position: [f32; 3],
    pub uv: [f32; 2],
}

/// The quad covering `rect` on the display, spelled
/// into image clip space: each display clip point
/// crosses the orientation inverse exactly once, so
/// the presentation engine's turn lands the picture
/// upright and unmirrored.
pub fn quad_vertices(
    rect: (u32, u32, u32, u32),
    display: (u32, u32),
    orientation: Orientation,
) -> [PresentVertex; 6] {
    let (x, y, w, h) = rect;
    let (fw, fh) = (display.0.max(1) as f32, display.1.max(1) as f32);
    let left = -1.0 + 2.0 * x as f32 / fw;
    let right = -1.0 + 2.0 * (x + w) as f32 / fw;
    let top = -1.0 + 2.0 * y as f32 / fh;
    let bottom = -1.0 + 2.0 * (y + h) as f32 / fh;
    let vertex = |px: f32, py: f32, u: f32, v: f32| {
        let [px, py] = orientation.inverse_clip([px, py]);
        PresentVertex {
            position: [px, py, 0.5],
            uv: [u, v],
        }
    };
    [
        vertex(left, top, 0.0, 0.0),
        vertex(right, top, 1.0, 0.0),
        vertex(left, bottom, 0.0, 1.0),
        vertex(right, top, 1.0, 0.0),
        vertex(right, bottom, 1.0, 1.0),
        vertex(left, bottom, 0.0, 1.0),
    ]
}

/// One judged picture present, whole: the clear, the
/// source extent, where it lands, the quad, and the
/// fragment words. Recording spells exactly this.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PresentPlan {
    pub clear: [f32; 4],
    pub source: (u32, u32),
    pub display_extent: (u32, u32),
    pub image_extent: (u32, u32),
    pub rect: (u32, u32, u32, u32),
    pub vertices: [PresentVertex; 6],
    pub filter: PresentFilter,
    /// Source extent, filter mode, spare, then the
    /// seam scale's inverse and the source extent's.
    pub words: [f32; 8],
}

/// Judge one picture present whole against the
/// display it lands on. `picture_bytes` is the byte
/// count the caller holds; the bytes themselves are
/// recording's to upload.
#[allow(clippy::too_many_arguments)]
pub fn judge_picture(
    clear: [f32; 4],
    source: (u32, u32),
    picture_bytes: usize,
    display_extent: (u32, u32),
    orientation: Orientation,
    scaling: Scaling,
    filter: PresentFilter,
    max_image_dimension_2d: u32,
    viewport_limits: ViewportLimits,
) -> Result<PresentPlan, PresentRefusal> {
    if !clear.iter().all(|channel| channel.is_finite()) {
        return Err(PresentRefusal::NonFiniteClear);
    }
    if display_extent.0 == 0 || display_extent.1 == 0 {
        return Err(PresentRefusal::NoDisplay);
    }
    // The quad rasterises at the stored image extent
    // whole, turned by the orientation: that extent,
    // not the display's, is the viewport recording
    // binds, and it stands judged against the opened
    // device's viewport limits whole before anything
    // acquires or uploads.
    let image_extent = orientation.image_extent(display_extent);
    if !viewport_limits.carries_extent(image_extent.0, image_extent.1) {
        return Err(PresentRefusal::ViewportOutOfBounds);
    }
    let wanted = u64::from(source.0)
        .checked_mul(u64::from(source.1))
        .and_then(|texels| texels.checked_mul(4));
    if source.0 == 0
        || source.1 == 0
        || source.0 > max_image_dimension_2d
        || source.1 > max_image_dimension_2d
        || wanted != Some(picture_bytes as u64)
    {
        return Err(PresentRefusal::PictureShape);
    }
    Ok(judge_plan(
        clear,
        source,
        display_extent,
        orientation,
        scaling,
        filter,
    ))
}

/// Judge one guest final image present whole against
/// the display it lands on. The picture already stands
/// in its retained GPU image, so no byte count spells
/// it; the extent, clear and display judge exactly as
/// a CPU picture's do, and the quad plan is the same.
#[allow(clippy::too_many_arguments)]
pub fn judge_final_image(
    clear: [f32; 4],
    source: (u32, u32),
    display_extent: (u32, u32),
    orientation: Orientation,
    scaling: Scaling,
    filter: PresentFilter,
    max_image_dimension_2d: u32,
    viewport_limits: ViewportLimits,
) -> Result<PresentPlan, PresentRefusal> {
    if !clear.iter().all(|channel| channel.is_finite()) {
        return Err(PresentRefusal::NonFiniteClear);
    }
    if display_extent.0 == 0 || display_extent.1 == 0 {
        return Err(PresentRefusal::NoDisplay);
    }
    // The quad's whole-extent viewport stands judged
    // at the stored image extent, as a picture
    // present's does beside it.
    let image_extent = orientation.image_extent(display_extent);
    if !viewport_limits.carries_extent(image_extent.0, image_extent.1) {
        return Err(PresentRefusal::ViewportOutOfBounds);
    }
    if source.0 == 0
        || source.1 == 0
        || source.0 > max_image_dimension_2d
        || source.1 > max_image_dimension_2d
    {
        return Err(PresentRefusal::PictureShape);
    }
    Ok(judge_plan(
        clear,
        source,
        display_extent,
        orientation,
        scaling,
        filter,
    ))
}

fn judge_plan(
    clear: [f32; 4],
    source: (u32, u32),
    display_extent: (u32, u32),
    orientation: Orientation,
    scaling: Scaling,
    filter: PresentFilter,
) -> PresentPlan {
    let rect = scale_rect(scaling, source, display_extent);
    let vertices = quad_vertices(rect, display_extent, orientation);
    let image_extent = orientation.image_extent(display_extent);
    let inv_scale = seam_inv_scale(&vertices, image_extent, source);
    PresentPlan {
        clear,
        source,
        display_extent,
        image_extent,
        rect,
        vertices,
        filter,
        words: [
            source.0 as f32,
            source.1 as f32,
            filter.mode(),
            0.0,
            inv_scale[0],
            inv_scale[1],
            1.0 / source.0 as f32,
            1.0 / source.1 as f32,
        ],
    }
}

/// Judge a clear present: finite colour or nothing.
pub fn judge_clear(clear: [f32; 4]) -> Result<[f32; 4], PresentRefusal> {
    if clear.iter().all(|channel| channel.is_finite()) {
        Ok(clear)
    } else {
        Err(PresentRefusal::NonFiniteClear)
    }
}

/// The inverse seam scale the quad spells whole: the
/// texel footprint one output pixel covers, per
/// source axis, capped at one texel and inverted.
/// The footprint is constant over an affine triangle,
/// so the quad's two triangles agree; a quad whose
/// triangles disagree, or name no area, answers zero
/// and the shader takes its derivatives instead.
/// Position is clip space at w=1, so a pixel is the
/// image extent's share of the clip span, and a
/// quarter turn or mirror only exchanges or negates
/// the gradient components, leaving each axis's
/// footprint length unchanged.
pub fn seam_inv_scale(
    vertices: &[PresentVertex],
    image_extent: (u32, u32),
    source: (u32, u32),
) -> [f32; 2] {
    let (width, height) = (f64::from(image_extent.0), f64::from(image_extent.1));
    let (src_w, src_h) = (f64::from(source.0.max(1)), f64::from(source.1.max(1)));
    let mut footprint: Option<[f64; 2]> = None;
    for triangle in vertices.chunks_exact(3) {
        let pixel = |v: &PresentVertex| {
            [
                (f64::from(v.position[0]) + 1.0) * 0.5 * width,
                (f64::from(v.position[1]) + 1.0) * 0.5 * height,
            ]
        };
        let texel = |v: &PresentVertex| [f64::from(v.uv[0]) * src_w, f64::from(v.uv[1]) * src_h];
        let (p0, p1, p2) = (pixel(&triangle[0]), pixel(&triangle[1]), pixel(&triangle[2]));
        let (t0, t1, t2) = (texel(&triangle[0]), texel(&triangle[1]), texel(&triangle[2]));
        let e1 = [p1[0] - p0[0], p1[1] - p0[1]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1]];
        let det = e1[0] * e2[1] - e1[1] * e2[0];
        if det == 0.0 || !det.is_finite() {
            continue;
        }
        let f1 = [t1[0] - t0[0], t1[1] - t0[1]];
        let f2 = [t2[0] - t0[0], t2[1] - t0[1]];
        let grad = |axis: usize| {
            let dx = (f1[axis] * e2[1] - f2[axis] * e1[1]) / det;
            let dy = (f2[axis] * e1[0] - f1[axis] * e2[0]) / det;
            dx.hypot(dy)
        };
        let here = [grad(0), grad(1)];
        if !here.iter().all(|v| v.is_finite()) {
            return [0.0, 0.0];
        }
        match footprint {
            None => footprint = Some(here),
            Some(held) => {
                let agrees = held
                    .iter()
                    .zip(&here)
                    .all(|(held, here)| (held - here).abs() <= 1e-6 * held.max(*here).max(1.0));
                if !agrees {
                    return [0.0, 0.0];
                }
            }
        }
    }
    match footprint {
        Some(footprint) => footprint.map(|v| (1.0 / v.clamp(1e-6, 1.0)) as f32),
        None => [0.0, 0.0],
    }
}

/// Which shader variant a filter draws through: the
/// simple filters share one module with no heavy body
/// in it, FXAA and FSR each get their own, so a filter
/// the setting never names never compiles.
pub fn filter_variant(filter: PresentFilter) -> usize {
    match filter {
        PresentFilter::SharpBilinear | PresentFilter::Bilinear | PresentFilter::Nearest => 0,
        PresentFilter::Fxaa => 1,
        PresentFilter::Fsr => 2,
    }
}

/// Whether the retained texture must upload this
/// picture: only where its identity is not the one
/// already held. An unnamed picture always uploads.
pub fn picture_uploads(held: Option<u64>, picture: Option<u64>) -> bool {
    !(picture.is_some() && picture == held)
}

/// What the retained texture holds after a cycle: the
/// picture only where the cycle actually presented
/// it. An out-of-date or failed cycle that uploaded
/// holds nothing, so the next present uploads again;
/// one that did not upload keeps what it held.
pub fn picture_held_after(
    held: Option<u64>,
    picture: Option<u64>,
    uploaded: bool,
    outcome: Option<PresentOutcome>,
) -> Option<u64> {
    match outcome {
        Some(PresentOutcome::Presented | PresentOutcome::Suboptimal) => picture,
        _ if uploaded => None,
        _ => held,
    }
}

/// What the present call itself answered, as plain
/// values recording folds with the acquire verdict.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PresentAnswer {
    Presented { suboptimal: bool },
    OutOfDate,
}

/// Fold the acquire and present verdicts into one
/// outcome: either side reporting suboptimal asks
/// for a resize after this frame, and a present out
/// of date presented nothing.
pub fn fold_outcome(acquire_suboptimal: bool, answer: PresentAnswer) -> PresentOutcome {
    match answer {
        PresentAnswer::Presented { suboptimal } => {
            if acquire_suboptimal || suboptimal {
                PresentOutcome::Suboptimal
            } else {
                PresentOutcome::Presented
            }
        }
        PresentAnswer::OutOfDate => PresentOutcome::OutOfDate,
    }
}
