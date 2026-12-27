//! Gate 4 dual-run comparison (`docs/vulkan-restructure.md`).
//!
//! Honest shape of what is compared: there is one renderer
//! today. The target-tree modules (`translate`, `refusal`,
//! `device`, `frame`, `scene`, `draw`, `shader`,
//! `surface_cache`, `texture_cache`, `pipeline_cache`,
//! `descriptors`, `screen`) stand beside the old `gxm` tree
//! and are called through its re-exports, so no second
//! renderer exists to run a scene through, and comparing
//! `draw_scene` against itself would prove nothing. What
//! does exist, and is compared here pixel for pixel and
//! refusal for refusal, is every genuinely independent
//! spelling of the same guest work the tree carries:
//!
//! - one scene through the single-scene entry (colour
//!   always cleared, nothing retained, direct plan and
//!   submit) against the same scene as a one-pass chain
//!   (chain pass judgement, substitution, overlap seed,
//!   retained registration and commit, final-target
//!   readback);
//! - the same scene cold on a fresh renderer against warm
//!   on the same renderer, so pipeline, SPIR-V, texture
//!   and sampler cache hits answer where misses answered
//!   first;
//! - multi-pass chains (sampling an earlier target,
//!   composing onto it, a depth hand-off) against the
//!   single-scene spelling of the same final picture
//!   (guest texture upload, in-pass draws, in-pass depth).
//!
//! Families with no independent spelling yet are named in
//! the restructure document, not silently skipped here:
//! planning and judging a scene and the record sequencing
//! inside each command half still have exactly one
//! spelling, now in the target tree, until the swap
//! deletes the old tree around them. The sampled-surface
//! cases the substitution scan answers - direct, window
//! and self-window earlier answers - are compared below
//! against their uploaded-bytes spelling. This harness
//! is the comparison a second renderer will be held to:
//! it plugs into `DualOutcome` without the scene list
//! changing.

use std::sync::Arc;

use vitars_platform::gpu::{DrawSpace, RegionClip, RenderScene, Texels};

use super::{GxmChainOutcome, GxmSceneOutcome, GxmSceneRenderer, IneligibleReason};
use crate::vulkan::Device;
use crate::vulkan::oracle_fixtures::{
    colour_fragment, cube_draw, dest_fragment, dest_kill_fragment, draw, dual_dest_fragment,
    knob_read_lock, mem_fragment_program, mem_vertex_program, modulate_dest_fragment, open_device,
    sampler_vertex_program, sampler_vertex_program_coords, scene, textured_draw, uniform_pair,
    vertices_at,
};
use crate::vulkan::refusal::{RefusalCounts, record_refusal};

/// One spelling's answer for one scene: the final
/// picture's tight-row bytes, or the refusal that kept it
/// from drawing. Exactly one of the two stands.
#[derive(Debug, Clone, PartialEq, Eq)]
enum DualOutcome {
    Drawn(Vec<u8>),
    Refused(IneligibleReason),
}

/// What one comparison found: differing bytes over the
/// longer picture (a length difference counts every byte
/// past the shorter one), and whether the refusals
/// disagree, drawn against refused included.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct DualDiff {
    pixel_bytes: usize,
    refusal: bool,
}

fn compare(left: &DualOutcome, right: &DualOutcome) -> DualDiff {
    match (left, right) {
        (DualOutcome::Drawn(a), DualOutcome::Drawn(b)) => DualDiff {
            pixel_bytes: a.iter().zip(b.iter()).filter(|(x, y)| x != y).count()
                + a.len().abs_diff(b.len()),
            refusal: false,
        },
        (DualOutcome::Refused(a), DualOutcome::Refused(b)) => DualDiff {
            pixel_bytes: 0,
            refusal: a != b,
        },
        _ => DualDiff {
            pixel_bytes: 0,
            refusal: true,
        },
    }
}

/// The running gate tally: comparisons made, pixel bytes
/// that differed, refusal disagreements, and the refusal
/// counts each side accumulated scene by scene, in the
/// refusal contract's own count slots.
#[derive(Default)]
struct DualRun {
    comparisons: usize,
    pixel_bytes: usize,
    refusal_diffs: usize,
    left_refusals: RefusalCounts,
    right_refusals: RefusalCounts,
}

impl DualRun {
    fn check(&mut self, name: &str, left: DualOutcome, right: DualOutcome) {
        let diff = compare(&left, &right);
        self.comparisons += 1;
        self.pixel_bytes += diff.pixel_bytes;
        self.refusal_diffs += usize::from(diff.refusal);
        if let DualOutcome::Refused(reason) = left {
            record_refusal(&mut self.left_refusals, reason);
        }
        if let DualOutcome::Refused(reason) = right {
            record_refusal(&mut self.right_refusals, reason);
        }
        assert_eq!(
            diff,
            DualDiff::default(),
            "dual-run {name}: {diff:?} between {left:?} and {right:?}"
        );
    }

    /// The gate itself: zero pixel differences, zero
    /// refusal differences, and the two sides' refusal
    /// counts identical slot by slot.
    fn assert_zero(&self, comparisons: usize) {
        assert_eq!(self.comparisons, comparisons, "dual-run scene count");
        assert_eq!(self.pixel_bytes, 0, "dual-run pixel byte differences");
        assert_eq!(self.refusal_diffs, 0, "dual-run refusal differences");
        assert_eq!(
            self.left_refusals, self.right_refusals,
            "dual-run refusal counts by family"
        );
    }
}

fn single(
    renderer: &mut GxmSceneRenderer,
    device: &Device,
    scene: &RenderScene,
    clear: [f32; 4],
) -> DualOutcome {
    match renderer
        .draw_scene(device, scene, clear)
        .expect("dual-run scene")
    {
        GxmSceneOutcome::Drawn(pixels) => DualOutcome::Drawn(pixels),
        GxmSceneOutcome::Ineligible(reason) => DualOutcome::Refused(reason),
    }
}

/// A chain's answer is its final target's picture: the
/// one entry whose bytes the caller presents. A drawn
/// chain whose final entry carries no bytes is a harness
/// error named here, never a silent empty picture.
fn chain(
    renderer: &mut GxmSceneRenderer,
    device: &Device,
    scenes: &[RenderScene],
    clear: [f32; 4],
) -> DualOutcome {
    match renderer
        .draw_chain(device, scenes, clear, 32)
        .expect("dual-run chain")
    {
        GxmChainOutcome::Drawn(targets) => {
            let last = targets.last().expect("dual-run chain drew no target");
            assert!(
                !last.rgba.is_empty(),
                "dual-run chain final target carries no bytes"
            );
            DualOutcome::Drawn(last.rgba.to_vec())
        }
        GxmChainOutcome::Ineligible(reason) => DualOutcome::Refused(reason),
    }
}

/// Fail-before proof for the harness itself, no device
/// needed: an injected pixel difference, a length
/// difference, a refusal-family difference and a drawn
/// against refused pair are each caught with their exact
/// count, so a zero tally below is the harness agreeing,
/// not the harness blind.
#[test]
fn dual_run_harness_catches_injected_differences() {
    let picture = DualOutcome::Drawn(vec![255, 0, 0, 255]);
    assert_eq!(compare(&picture, &picture.clone()), DualDiff::default());
    let mut mutated = vec![255, 0, 0, 255];
    mutated[1] = 1;
    assert_eq!(
        compare(&picture, &DualOutcome::Drawn(mutated)),
        DualDiff {
            pixel_bytes: 1,
            refusal: false
        }
    );
    assert_eq!(
        compare(&picture, &DualOutcome::Drawn(vec![255, 0, 0])),
        DualDiff {
            pixel_bytes: 1,
            refusal: false
        }
    );
    assert_eq!(
        compare(
            &DualOutcome::Refused(IneligibleReason::Texture),
            &DualOutcome::Refused(IneligibleReason::Texture)
        ),
        DualDiff::default()
    );
    assert_eq!(
        compare(
            &DualOutcome::Refused(IneligibleReason::Texture),
            &DualOutcome::Refused(IneligibleReason::SamplerState)
        ),
        DualDiff {
            pixel_bytes: 0,
            refusal: true
        }
    );
    assert_eq!(
        compare(&picture, &DualOutcome::Refused(IneligibleReason::Texture)),
        DualDiff {
            pixel_bytes: 0,
            refusal: true
        }
    );
}

/// The drawn oracle scenes, each spelled once here and
/// run through every independent path below. One scene
/// per family the fixtures can spell as a single pass:
/// solid, blend, cull, stencil, viewport, region clip,
/// SA uniforms, texture address modes and border, cube,
/// gamma, the eight-byte kinds, multisample, depth order,
/// colour mask, destination reads in their three
/// spellings, guest-memory windows in both stages, a
/// vertex sampler, generated mips and a line list.
fn drawn_scenes() -> Vec<(&'static str, RenderScene, [f32; 4])> {
    let clear = [0.0, 0.0, 0.0, 1.0];
    let mut scenes: Vec<(&'static str, RenderScene, [f32; 4])> = Vec::new();
    let mut push = |name: &'static str, scene: RenderScene| scenes.push((name, scene, clear));

    push("solid", scene(vec![draw([1.0, 0.0, 0.0, 1.0])]));

    let mut blended = draw([0.0, 1.0, 0.0, 0.5]);
    blended.gxp.as_mut().expect("gxp").blend_state = [15, 1, 1, 4, 5, 4, 5];
    push("blend", scene(vec![draw([1.0, 0.0, 0.0, 1.0]), blended]));

    let mut culled = draw([1.0, 0.0, 0.0, 1.0]);
    culled.space = DrawSpace::Mvp([0.0; 16]);
    culled.gxp.as_mut().expect("gxp").cull_mode = 2;
    push("cull", scene(vec![culled]));

    let mut mark = draw([1.0, 0.0, 0.0, 1.0]);
    {
        let gxp = mark.gxp.as_mut().expect("gxp");
        gxp.blend_state[0] = 0;
        gxp.depth_write = false;
        gxp.stencil = [0, 2, 0, 0, 0xff, 0xff, 1, 0, 2, 0, 0, 0xff, 0xff, 1];
    }
    let mut paint = draw([0.0, 1.0, 0.0, 1.0]);
    paint.gxp.as_mut().expect("gxp").stencil = [
        2 << 25,
        0,
        0,
        0,
        0xff,
        0xff,
        1,
        2 << 25,
        0,
        0,
        0,
        0xff,
        0xff,
        1,
    ];
    push("stencil", scene(vec![mark, paint]));

    let mut half = draw([1.0, 0.0, 0.0, 1.0]);
    half.gxp.as_mut().expect("gxp").viewport = [2.0, 2.0, 2.0, -2.0, 0.5, 0.5];
    half.viewport = half.gxp.as_ref().expect("gxp").viewport;
    push("viewport half", scene(vec![half]));

    let mut clipped = draw([1.0, 0.0, 0.0, 1.0]);
    clipped.region_clip = RegionClip {
        mode: RegionClip::INSIDE,
        rect: [0, 0, 1, 3],
    };
    push("region clip", scene(vec![clipped]));

    let (vprog, fprog) = uniform_pair();
    let mut uniform = draw([1.0, 0.0, 0.0, 1.0]);
    {
        let gxp = uniform.gxp.as_mut().expect("gxp");
        gxp.vprog = vprog.into();
        gxp.fprog = fprog.into();
        let mut sa = vec![0u8; 128];
        for (i, value) in [0.0f32, 1.0, 0.0, 1.0].into_iter().enumerate() {
            sa[64 + i * 4..68 + i * 4].copy_from_slice(&value.to_le_bytes());
        }
        gxp.vert_sa = sa.clone().into();
        gxp.frag_sa = sa.into();
    }
    push("sa uniform", scene(vec![uniform]));

    push("textured clamp", scene(vec![textured_draw(2, 0.25, 0.75)]));
    push(
        "textured repeat",
        scene(vec![textured_draw(1, -0.75, 1.75)]),
    );
    push(
        "textured border",
        scene(vec![textured_draw(5, -0.75, 1.75)]),
    );
    push("cube", scene(vec![cube_draw([1.0, 0.0, 0.0])]));

    let mut gamma = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    gamma.target.as_mut().expect("target").gamma = true;
    push("gamma", gamma);

    let mut float = scene(vec![draw([1.0, 0.5, 0.25, 1.0])]);
    float.target.as_mut().expect("target").format = 0x4100_0000;
    push("float target", float);

    let mut raw = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    raw.target.as_mut().expect("target").format = 0x1100_0000;
    push("raw64 target", raw);

    let mut msaa = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    msaa.target.as_mut().expect("target").multisample = 2;
    push("msaa 2x", msaa);

    let far = |colour: [f32; 4], z: f32| {
        let mut d = draw(colour);
        d.gxp.as_mut().expect("gxp").vertices = vertices_at(
            [
                [-1.0, -1.0, z, 1.0],
                [3.0, -1.0, z, 1.0],
                [-1.0, 3.0, z, 1.0],
            ],
            colour,
        )
        .into();
        d
    };
    push(
        "depth order",
        scene(vec![
            far([0.0, 1.0, 0.0, 1.0], -1.0),
            far([1.0, 0.0, 0.0, 1.0], 1.0),
        ]),
    );

    let mut masked = draw([1.0, 1.0, 1.0, 0.0]);
    masked.gxp.as_mut().expect("gxp").blend_state[0] = 0x2;
    push("colour mask", scene(vec![masked]));

    for (name, fprog) in [
        ("destination read", dest_fragment()),
        ("destination dual source", dual_dest_fragment()),
        ("destination modulate", modulate_dest_fragment()),
    ] {
        let mut over = draw([0.0, 1.0, 0.0, 0.0]);
        over.gxp.as_mut().expect("gxp").fprog = fprog.into();
        push(name, scene(vec![draw([1.0, 0.0, 0.0, 1.0]), over]));
    }

    let mut window_bytes = vec![0u8; 64];
    for (i, value) in [0.0f32, 1.0, 0.0, 1.0].into_iter().enumerate() {
        window_bytes[i * 4..i * 4 + 4].copy_from_slice(&value.to_le_bytes());
    }
    let window: Arc<[u8]> = window_bytes.into();
    let mut vertex_window = draw([1.0, 0.0, 0.0, 1.0]);
    {
        let gxp = vertex_window.gxp.as_mut().expect("gxp");
        gxp.vprog = mem_vertex_program().into();
        gxp.mem_windows = vec![(0x8000, window.clone())];
    }
    push("vertex memory window", scene(vec![vertex_window]));
    let mut fragment_window = draw([1.0, 0.0, 0.0, 1.0]);
    {
        let gxp = fragment_window.gxp.as_mut().expect("gxp");
        gxp.fprog = mem_fragment_program().into();
        gxp.frag_mem_windows = vec![(0x9000, window)];
    }
    push("fragment memory window", scene(vec![fragment_window]));

    let mut vertex_sampler = textured_draw(2, 0.75, 0.75);
    {
        let gxp = vertex_sampler.gxp.as_mut().expect("gxp");
        gxp.vprog = sampler_vertex_program().into();
        gxp.fprog = colour_fragment().into();
        gxp.vertex_textures = gxp.textures.clone();
        gxp.textures = Arc::from([]);
    }
    push("vertex sampler", scene(vec![vertex_sampler]));

    let mut mip = textured_draw(2, 0.0, 1.0);
    {
        let gxp = mip.gxp.as_mut().expect("gxp");
        gxp.viewport = [0.5, 0.5, 0.5, -0.5, 0.5, 0.5];
        let tex = &mut Arc::make_mut(&mut gxp.textures)[0].tex;
        tex.width = 4;
        tex.rgba = Texels::ready(vec![
            255, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255, 0, 255, 0, 255,
        ]);
        tex.min_filter_linear = true;
        tex.levels = 3;
        tex.mip_filter = 1;
    }
    mip.viewport = mip.gxp.as_ref().expect("gxp").viewport;
    push("generated mips", scene(vec![mip]));

    let mut lines = draw([1.0, 0.0, 0.0, 1.0]);
    lines.gxp.as_mut().expect("gxp").primitive = 0x0400_0000;
    push("line list", scene(vec![lines]));

    // Self windows, live and start: a reader sampling the
    // 4x2 window at its own target's base, unwritten in
    // guest memory, beside the writer that painted it and
    // under its own pixels. Single against chain judges
    // the window through substitution on one side and the
    // direct plan on the other.
    let viewport = |draw: &mut vitars_platform::gpu::GxmDraw, x: f32, width: f32| {
        let viewport = [x + width / 2.0, width / 2.0, 2.0, -2.0, 0.5, 0.5];
        draw.viewport = viewport;
        draw.gxp.as_mut().expect("gxp").viewport = viewport;
    };
    let window_reader = |x: f32| {
        let mut reader = textured_draw(2, 0.0, 1.0);
        {
            let tex = &mut Arc::make_mut(&mut reader.gxp.as_mut().expect("gxp").textures)[0].tex;
            tex.data_addr = 0x1000;
            tex.width = 4;
            tex.height = 2;
            tex.base_format = 0x0c;
            tex.row_bytes = 32;
            tex.guest_bytes_unwritten = true;
            tex.rgba = Texels::ready(vec![0; 4 * 2 * 4]);
        }
        viewport(&mut reader, x, 4.0);
        reader
    };
    let mut writer = draw([1.0, 0.0, 0.0, 1.0]);
    viewport(&mut writer, 0.0, 4.0);
    push(
        "self window live",
        scene(vec![writer.clone(), window_reader(4.0)]),
    );
    push("self window start", scene(vec![writer, window_reader(0.0)]));

    scenes
}

/// The refusal scenes a guest descriptor alone decides,
/// with the family each must name on both spellings.
/// ClipFixup and DiagnosticKnob have no such scene (the
/// linker always spells the clip assignment, and the
/// diagnostic judgement is process-cached), and NoTarget
/// and DestinationBlend are spelled only by the single
/// entry: a chain skips or reclassifies those passes
/// whole, so they are compared cold against warm below
/// instead of against a chain that never judges them.
fn refused_scenes() -> Vec<(&'static str, RenderScene, IneligibleReason)> {
    let mut scenes = Vec::new();

    let mut primitive = draw([1.0, 0.0, 0.0, 1.0]);
    primitive.gxp.as_mut().expect("gxp").primitive = 0x1800_0000;
    scenes.push((
        "primitive",
        scene(vec![primitive]),
        IneligibleReason::Primitive,
    ));

    let mut blend = draw([1.0, 0.0, 0.0, 1.0]);
    blend.gxp.as_mut().expect("gxp").blend_state = [15, 1, 1, 11, 5, 4, 5];
    scenes.push((
        "blend state",
        scene(vec![blend]),
        IneligibleReason::BlendState,
    ));

    let mut without_gxp = draw([1.0, 0.0, 0.0, 1.0]);
    without_gxp.gxp = None;
    without_gxp.index_count = 3;
    scenes.push((
        "draw without gxp",
        scene(vec![without_gxp]),
        IneligibleReason::DrawWithoutGxp,
    ));

    scenes.push((
        "sampler state",
        scene(vec![textured_draw(8, 0.25, 0.75)]),
        IneligibleReason::SamplerState,
    ));

    let mut attribute = draw([1.0, 0.0, 0.0, 1.0]);
    Arc::make_mut(&mut attribute.gxp.as_mut().expect("gxp").attributes)[0].gxm_format = 11;
    scenes.push((
        "attribute",
        scene(vec![attribute]),
        IneligibleReason::Attribute,
    ));

    let mut index = draw([1.0, 0.0, 0.0, 1.0]);
    index.gxp.as_mut().expect("gxp").index_count = 6;
    scenes.push(("index", scene(vec![index]), IneligibleReason::Index));

    let mut viewport = draw([1.0, 0.0, 0.0, 1.0]);
    viewport.gxp.as_mut().expect("gxp").viewport = [20000.0, 20000.0, 20000.0, -20000.0, 0.5, 0.5];
    viewport.viewport = viewport.gxp.as_ref().expect("gxp").viewport;
    scenes.push((
        "viewport",
        scene(vec![viewport]),
        IneligibleReason::Viewport,
    ));

    let mut huge = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    let target = huge.target.as_mut().expect("target");
    target.width = 1_000_000;
    target.stride_px = 1_000_000;
    scenes.push(("resource limit", huge, IneligibleReason::ResourceLimit));

    let mut unlinked = draw([1.0, 0.0, 0.0, 1.0]);
    unlinked.gxp.as_mut().expect("gxp").vprog = vec![0u8; 64].into();
    scenes.push((
        "link failed",
        scene(vec![unlinked]),
        IneligibleReason::LinkFailed,
    ));

    let mut volume = textured_draw(2, 0.0, 1.0);
    {
        let gxp = volume.gxp.as_mut().expect("gxp");
        gxp.vprog = sampler_vertex_program_coords(3, false).into();
        gxp.fprog = colour_fragment().into();
        gxp.vertex_textures = gxp.textures.clone();
        gxp.textures = Arc::from([]);
    }
    scenes.push((
        "vertex sampler",
        scene(vec![volume]),
        IneligibleReason::VertexSampler,
    ));

    let mut missing_window = draw([1.0, 0.0, 0.0, 1.0]);
    missing_window.gxp.as_mut().expect("gxp").vprog = mem_vertex_program().into();
    scenes.push((
        "memory window",
        scene(vec![missing_window]),
        IneligibleReason::MemoryWindow,
    ));

    let mut unknown_msaa = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    unknown_msaa.target.as_mut().expect("target").multisample = 3;
    scenes.push(("target msaa", unknown_msaa, IneligibleReason::TargetMsaa));

    scenes
}

/// Every drawn oracle scene through the single entry cold,
/// the same entry warm, and a one-pass chain on a fresh
/// renderer: three spellings, one picture, zero pixel
/// differences, and no refusal on any spelling.
#[test]
fn dual_run_drawn_scenes_agree_pixel_for_pixel() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let scenes = drawn_scenes();
    assert_eq!(scenes.len(), 27, "dual-run drawn scene count");
    let mut run = DualRun::default();
    for (name, scene, clear) in &scenes {
        let mut renderer = GxmSceneRenderer::new(&device);
        let cold = single(&mut renderer, &device, scene, *clear);
        assert!(
            matches!(cold, DualOutcome::Drawn(_)),
            "dual-run {name} refused cold: {cold:?}"
        );
        let warm = single(&mut renderer, &device, scene, *clear);
        run.check(&format!("{name} cold against warm"), cold.clone(), warm);
        let mut chain_renderer = GxmSceneRenderer::new(&device);
        let chained = chain(
            &mut chain_renderer,
            &device,
            std::slice::from_ref(scene),
            *clear,
        );
        run.check(&format!("{name} single against chain"), cold, chained);
    }
    run.assert_zero(scenes.len() * 2);
}

/// Every refused oracle scene through the single entry
/// and a one-pass chain: the same family named scene by
/// scene, and the refusal counts each side accumulated
/// identical slot by slot. The two families only the
/// single entry spells are compared cold against warm,
/// so their counts still stand in the tally.
#[test]
fn dual_run_refused_scenes_agree_family_for_family() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let clear = [0.0, 0.0, 0.0, 1.0];
    let scenes = refused_scenes();
    assert_eq!(scenes.len(), 12, "dual-run refused scene count");
    let mut run = DualRun::default();
    for (name, scene, family) in &scenes {
        let mut renderer = GxmSceneRenderer::new(&device);
        let single_outcome = single(&mut renderer, &device, scene, clear);
        assert_eq!(
            single_outcome,
            DualOutcome::Refused(*family),
            "dual-run {name} family"
        );
        let mut chain_renderer = GxmSceneRenderer::new(&device);
        let chain_outcome = chain(
            &mut chain_renderer,
            &device,
            std::slice::from_ref(scene),
            clear,
        );
        run.check(
            &format!("{name} single against chain"),
            single_outcome,
            chain_outcome,
        );
    }

    // No colour target: the single entry refuses it by
    // name; a chain skips a pass naming no surface, so
    // the honest second spelling is cold against warm.
    let mut no_target = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    no_target.target = None;
    let mut renderer = GxmSceneRenderer::new(&device);
    let cold = single(&mut renderer, &device, &no_target, clear);
    assert_eq!(cold, DualOutcome::Refused(IneligibleReason::NoTarget));
    let warm = single(&mut renderer, &device, &no_target, clear);
    run.check("no target cold against warm", cold, warm);

    // An empty scene is exactly its clear through the
    // single entry; a chain skips the pass and presents
    // nothing of its own, so cold against warm again.
    let empty = scene(vec![]);
    let mut renderer = GxmSceneRenderer::new(&device);
    let cold = single(&mut renderer, &device, &empty, [1.0, 0.0, 0.0, 1.0]);
    let warm = single(&mut renderer, &device, &empty, [1.0, 0.0, 0.0, 1.0]);
    run.check("empty cold against warm", cold, warm);

    // A depth-only pass reading the destination and
    // killing: the single entry refuses it by name; a
    // chain's pass judgement reclassifies depth-only
    // passes before planning, so cold against warm.
    let mut dest_kill = draw([1.0, 0.0, 0.0, 1.0]);
    dest_kill.gxp.as_mut().expect("gxp").fprog = dest_kill_fragment().into();
    let mut depth_only = scene(vec![dest_kill]);
    depth_only.target = None;
    depth_only.depth_addr = 0x4000;
    depth_only.stencil_addr = 0x5000;
    depth_only.depth_extent = Some((8, 4));
    depth_only.zls_control = 0x0006_6000 | 0x4;
    let mut renderer = GxmSceneRenderer::new(&device);
    let cold = single(&mut renderer, &device, &depth_only, clear);
    assert_eq!(
        cold,
        DualOutcome::Refused(IneligibleReason::DestinationBlend)
    );
    let warm = single(&mut renderer, &device, &depth_only, clear);
    run.check("destination blend cold against warm", cold, warm);

    run.assert_zero(scenes.len() + 3);
}

/// Multi-pass chains against the single-scene spelling of
/// the same final picture: sampling an earlier target
/// against uploading its bytes as a guest texture,
/// composing onto a retained target against drawing both
/// passes in one scene, and a depth hand-off against
/// in-pass depth. These are the spellings whose retained
/// surfaces the surface cache owns, the window and
/// self-window earlier answers substitution spells, and
/// the mixed and dest-input cases still named in the
/// document as one spelling each.
#[test]
fn dual_run_chains_agree_with_their_single_scene_spelling() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let clear = [0.0, 0.0, 0.0, 1.0];
    let mut run = DualRun::default();

    // Sample an earlier target: the chain's second pass
    // names the first target by address with stale black
    // guest bytes; the single scene uploads the red the
    // first pass painted as an ordinary guest texture.
    let red = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    let mut composite = textured_draw(2, 0.25, 0.75);
    {
        let tex = &mut Arc::make_mut(&mut composite.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x1000;
        tex.width = 8;
        tex.height = 4;
        tex.rgba = Texels::ready(vec![0; 8 * 4 * 4]);
        tex.row_bytes = 32;
        tex.base_format = 0x0c;
        tex.guest_bytes_unwritten = true;
    }
    let mut display = scene(vec![composite]);
    display.target.as_mut().expect("target").data_addr = 0x3000;
    let mut uploaded = textured_draw(2, 0.25, 0.75);
    {
        let tex = &mut Arc::make_mut(&mut uploaded.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x7000;
        tex.width = 8;
        tex.height = 4;
        tex.rgba = Texels::ready([255, 0, 0, 255].repeat(32));
        tex.row_bytes = 32;
    }
    let mut uploaded_scene = scene(vec![uploaded]);
    uploaded_scene.target.as_mut().expect("target").data_addr = 0x3000;
    let mut renderer = GxmSceneRenderer::new(&device);
    let chained = chain(&mut renderer, &device, &[red.clone(), display], clear);
    let mut renderer = GxmSceneRenderer::new(&device);
    let single_outcome = single(&mut renderer, &device, &uploaded_scene, clear);
    run.check("sample earlier target", chained, single_outcome);

    // Compose onto the same target: a clipped green strip
    // over the retained red, against both draws in one
    // scene over the clear.
    let mut strip = draw([0.0, 1.0, 0.0, 1.0]);
    strip.region_clip = RegionClip {
        mode: RegionClip::INSIDE,
        rect: [0, 0, 1, 3],
    };
    let mut renderer = GxmSceneRenderer::new(&device);
    let chained = chain(
        &mut renderer,
        &device,
        &[red.clone(), scene(vec![strip.clone()])],
        clear,
    );
    let mut renderer = GxmSceneRenderer::new(&device);
    let single_outcome = single(
        &mut renderer,
        &device,
        &scene(vec![draw([1.0, 0.0, 0.0, 1.0]), strip]),
        clear,
    );
    run.check("compose onto retained target", chained, single_outcome);

    // Compose into the presented target over its backdrop:
    // two strips in two passes, the blue clear standing
    // where neither paints, against one scene.
    let blue = [0.0, 0.0, 1.0, 1.0];
    let strip_at = |colour: [f32; 4], rect: [u32; 4]| {
        let mut strip = draw(colour);
        strip.region_clip = RegionClip {
            mode: RegionClip::INSIDE,
            rect,
        };
        let mut scene = scene(vec![strip]);
        scene.target.as_mut().expect("target").data_addr = 0x4000;
        scene
    };
    let mut renderer = GxmSceneRenderer::new(&device);
    let chained = chain(
        &mut renderer,
        &device,
        &[
            strip_at([0.0, 1.0, 0.0, 1.0], [0, 0, 1, 3]),
            strip_at([1.0, 0.0, 0.0, 1.0], [2, 0, 3, 3]),
        ],
        blue,
    );
    let mut both = strip_at([0.0, 1.0, 0.0, 1.0], [0, 0, 1, 3]);
    both.draws
        .push(strip_at([1.0, 0.0, 0.0, 1.0], [2, 0, 3, 3]).draws.remove(0));
    let mut renderer = GxmSceneRenderer::new(&device);
    let single_outcome = single(&mut renderer, &device, &both, blue);
    run.check("compose over backdrop", chained, single_outcome);

    // Depth hand-off: a near pass stores its depth, a far
    // pass loads it and is occluded whole over the blue
    // clear; the single scene writes the same depth with
    // colour masked off, then draws the far pass in-pass.
    let at_depth = |colour: [f32; 4], z: f32| {
        let mut d = draw(colour);
        d.gxp.as_mut().expect("gxp").vertices = vertices_at(
            [
                [-1.0, -1.0, z, 1.0],
                [3.0, -1.0, z, 1.0],
                [-1.0, 3.0, z, 1.0],
            ],
            colour,
        )
        .into();
        d
    };
    let mut store = scene(vec![at_depth([1.0, 0.0, 0.0, 1.0], -1.0)]);
    store.depth_addr = 0x8000;
    store.zls_control = 0x4;
    let mut load = scene(vec![at_depth([0.0, 1.0, 0.0, 1.0], 1.0)]);
    load.target.as_mut().expect("target").data_addr = 0x3000;
    load.depth_addr = 0x8000;
    load.zls_control = 0x2;
    let mut masked_near = at_depth([1.0, 0.0, 0.0, 1.0], -1.0);
    masked_near.gxp.as_mut().expect("gxp").blend_state[0] = 0;
    let mut in_pass = scene(vec![masked_near, at_depth([0.0, 1.0, 0.0, 1.0], 1.0)]);
    in_pass.target.as_mut().expect("target").data_addr = 0x3000;
    let mut renderer = GxmSceneRenderer::new(&device);
    let chained = chain(&mut renderer, &device, &[store, load], blue);
    let mut renderer = GxmSceneRenderer::new(&device);
    let single_outcome = single(&mut renderer, &device, &in_pass, blue);
    run.check("depth hand-off", chained, single_outcome);

    // Sample a window of an earlier target: the second
    // pass names a 4x2 window at the first target's base
    // with the target's own row pitch and stale black
    // guest bytes, so substitution answers it from the
    // standing surface; the single scene uploads the red
    // window as an ordinary guest texture.
    let mut windowed = textured_draw(2, 0.25, 0.75);
    {
        let tex = &mut Arc::make_mut(&mut windowed.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x1000;
        tex.width = 4;
        tex.height = 2;
        tex.rgba = Texels::ready(vec![0; 4 * 2 * 4]);
        tex.row_bytes = 32;
        tex.base_format = 0x0c;
        tex.guest_bytes_unwritten = true;
    }
    let mut window_display = scene(vec![windowed]);
    window_display.target.as_mut().expect("target").data_addr = 0x3000;
    let mut uploaded_window = textured_draw(2, 0.25, 0.75);
    {
        let tex = &mut Arc::make_mut(&mut uploaded_window.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x7000;
        tex.width = 4;
        tex.height = 2;
        tex.rgba = Texels::ready([255, 0, 0, 255].repeat(8));
        tex.row_bytes = 16;
    }
    let mut uploaded_window_scene = scene(vec![uploaded_window]);
    uploaded_window_scene.target.as_mut().expect("target").data_addr = 0x3000;
    let mut renderer = GxmSceneRenderer::new(&device);
    let chained = chain(&mut renderer, &device, &[red.clone(), window_display], clear);
    let mut renderer = GxmSceneRenderer::new(&device);
    let single_outcome = single(&mut renderer, &device, &uploaded_window_scene, clear);
    run.check("sample earlier window", chained, single_outcome);

    // A self window an earlier pass answers: the second
    // pass paints blue over the right half and reads the
    // window at its own base neither written nor under
    // itself, so the earlier red stands; the single scene
    // spells the same picture with the red uploaded.
    let viewport = |draw: &mut vitars_platform::gpu::GxmDraw, x: f32, width: f32| {
        let viewport = [x + width / 2.0, width / 2.0, 2.0, -2.0, 0.5, 0.5];
        draw.viewport = viewport;
        draw.gxp.as_mut().expect("gxp").viewport = viewport;
    };
    let mut painter = draw([0.0, 0.0, 1.0, 1.0]);
    viewport(&mut painter, 4.0, 4.0);
    let mut reader = textured_draw(2, 0.0, 1.0);
    {
        let tex = &mut Arc::make_mut(&mut reader.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x1000;
        tex.width = 4;
        tex.height = 2;
        tex.base_format = 0x0c;
        tex.row_bytes = 32;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready(vec![0; 4 * 2 * 4]);
    }
    viewport(&mut reader, 4.0, 4.0);
    let mut renderer = GxmSceneRenderer::new(&device);
    let chained = chain(
        &mut renderer,
        &device,
        &[red.clone(), scene(vec![painter.clone(), reader])],
        clear,
    );
    let mut uploaded_reader = textured_draw(2, 0.0, 1.0);
    {
        let tex = &mut Arc::make_mut(&mut uploaded_reader.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x7000;
        tex.width = 4;
        tex.height = 2;
        tex.rgba = Texels::ready([255, 0, 0, 255].repeat(8));
        tex.row_bytes = 16;
    }
    viewport(&mut uploaded_reader, 4.0, 4.0);
    let mut renderer = GxmSceneRenderer::new(&device);
    let single_outcome = single(
        &mut renderer,
        &device,
        &scene(vec![draw([1.0, 0.0, 0.0, 1.0]), painter, uploaded_reader]),
        clear,
    );
    run.check("self window earlier answer", chained, single_outcome);

    run.assert_zero(6);
}

/// Fail-before on a real device: two scenes that differ
/// by one colour channel, and a drawn scene against a
/// refused one, are caught by the same comparison the
/// gate asserts zero on, with the exact byte count.
#[test]
fn dual_run_catches_a_real_difference_on_device() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let clear = [0.0, 0.0, 0.0, 1.0];
    let mut renderer = GxmSceneRenderer::new(&device);
    let red = single(
        &mut renderer,
        &device,
        &scene(vec![draw([1.0, 0.0, 0.0, 1.0])]),
        clear,
    );
    let green = single(
        &mut renderer,
        &device,
        &scene(vec![draw([0.0, 1.0, 0.0, 1.0])]),
        clear,
    );
    // 8x4 texels, two channels differing in every one.
    assert_eq!(
        compare(&red, &green),
        DualDiff {
            pixel_bytes: 8 * 4 * 2,
            refusal: false
        }
    );
    let mut no_target = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    no_target.target = None;
    let refused = single(&mut renderer, &device, &no_target, clear);
    assert_eq!(
        compare(&red, &refused),
        DualDiff {
            pixel_bytes: 0,
            refusal: true
        }
    );
}
