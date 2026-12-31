use super::*;

/// The real loader, where the host has one: authored guest shader
/// pairs draw through Vulkan pipelines, with depth, blend, cull,
/// stencil, viewport, region clip, texture and SA uniforms each
/// deciding a readback. Hosts without Vulkan skip.
#[test]
fn the_host_draws_guest_scenes_on_vulkan_pipelines() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];

    // A solid guest-shader triangle, then the same scene again:
    // the pipeline cache must not grow.
    let red = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    let pixels = drawn(
        renderer
            .draw_scene(&device, &red, clear)
            .expect("red scene"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [255, 0, 0, 255]));
    assert_eq!(renderer.cached_pipelines(), 1);
    // The eight-byte kinds read back whole: a float target's
    // halves and a raw64 target's register words, at eight
    // bytes a texel, never the four-byte truncation.
    let mut float = scene(vec![draw([1.0, 0.5, 0.25, 1.0])]);
    float.target.as_mut().expect("target").format = 0x4100_0000;
    match renderer
        .draw_scene(&device, &float, clear)
        .expect("float scene")
    {
        GxmSceneOutcome::Drawn(pixels) => {
            assert_eq!(pixels.len(), 8 * 4 * 8);
            let halves: Vec<u8> = [0x3c00u16, 0x3804, 0x3404, 0x3c00]
                .iter()
                .flat_map(|half| half.to_le_bytes())
                .collect();
            assert!(pixels.chunks_exact(8).all(|t| t == halves));
        }
        GxmSceneOutcome::Ineligible(reason) => {
            eprintln!("device cannot draw the float target ({}) - skipping", reason.as_str());
        }
    }
    let mut raw = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    raw.target.as_mut().expect("target").format = 0x1100_0000;
    match renderer.draw_scene(&device, &raw, clear).expect("raw scene") {
        GxmSceneOutcome::Drawn(pixels) => {
            assert_eq!(pixels.len(), 8 * 4 * 8);
            assert!(pixels.chunks_exact(8).all(|t| t == &pixels[..8]));
        }
        GxmSceneOutcome::Ineligible(reason) => {
            eprintln!("device cannot draw the raw64 target ({}) - skipping", reason.as_str());
        }
    }
    let pipelines = renderer.cached_pipelines();
    let pixels = drawn(
        renderer
            .draw_scene(&device, &red, clear)
            .expect("red scene again"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [255, 0, 0, 255]));
    assert_eq!(renderer.cached_pipelines(), pipelines);

    // Blend over the first draw at equal depth.
    let mut blended = draw([0.0, 1.0, 0.0, 0.5]);
    blended.gxp.as_mut().expect("gxp").blend_state = [15, 1, 1, 4, 5, 4, 5];
    let pixels = drawn(
        renderer
            .draw_scene(
                &device,
                &scene(vec![draw([1.0, 0.0, 0.0, 1.0]), blended]),
                clear,
            )
            .expect("blend scene"),
    );
    assert_eq!(texel(&pixels, 0, 0), [127, 128, 0, 191]);

    // Cull: an MVP draw's winding is kept by guest CW
    // and discarded by CCW; the same draw in NDC space
    // (a fullscreen pass) keeps both windings, as the
    // software rasteriser spells it.
    let mut cw = draw([1.0, 0.0, 0.0, 1.0]);
    cw.space = DrawSpace::Mvp([0.0; 16]);
    cw.gxp.as_mut().expect("gxp").cull_mode = 1;
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![cw]), clear)
            .expect("cw scene"),
    );
    assert_eq!(texel(&pixels, 0, 0), [255, 0, 0, 255]);
    let mut ccw = draw([1.0, 0.0, 0.0, 1.0]);
    ccw.space = DrawSpace::Mvp([0.0; 16]);
    ccw.gxp.as_mut().expect("gxp").cull_mode = 2;
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![ccw]), clear)
            .expect("ccw scene"),
    );
    assert_eq!(texel(&pixels, 0, 0), [0, 0, 0, 255]);
    let mut fullscreen = draw([1.0, 0.0, 0.0, 1.0]);
    fullscreen.gxp.as_mut().expect("gxp").cull_mode = 2;
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![fullscreen]), clear)
            .expect("fullscreen cull scene"),
    );
    assert_eq!(texel(&pixels, 0, 0), [255, 0, 0, 255]);

    // Stencil: a masked-off NEVER draw replaces the reference,
    // then an EQUAL draw paints only where it landed.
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
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![mark, paint]), clear)
            .expect("stencil scene"),
    );
    assert_eq!(texel(&pixels, 0, 0), [0, 255, 0, 255]);

    // Viewport half width, then a region clip inside it.
    let mut half = draw([1.0, 0.0, 0.0, 1.0]);
    half.gxp.as_mut().expect("gxp").viewport = [2.0, 2.0, 2.0, -2.0, 0.5, 0.5];
    half.viewport = half.gxp.as_ref().expect("gxp").viewport;
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![half]), clear)
            .expect("half scene"),
    );
    assert_eq!(texel(&pixels, 0, 0), [255, 0, 0, 255]);
    assert_eq!(texel(&pixels, 7, 0), [0, 0, 0, 255]);
    let mut clipped = draw([1.0, 0.0, 0.0, 1.0]);
    clipped.region_clip = RegionClip {
        mode: RegionClip::INSIDE,
        rect: [0, 0, 1, 3],
    };
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![clipped]), clear)
            .expect("clipped scene"),
    );
    assert_eq!(texel(&pixels, 1, 0), [255, 0, 0, 255]);
    assert_eq!(texel(&pixels, 2, 0), [0, 0, 0, 255]);

    // SA uniforms: the fragment packs its SA colour.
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
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![uniform]), clear)
            .expect("uniform scene"),
    );
    assert_eq!(texel(&pixels, 0, 0), [0, 255, 0, 255]);

    // A textured quad: left texel red, right texel green. The same
    // quad stretched past both edges separates repeat, clamp and
    // mirror address modes.
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![textured_draw(2, 0.25, 0.75)]), clear)
            .expect("textured scene"),
    );
    assert_eq!(texel(&pixels, 0, 0), [255, 0, 0, 255]);
    assert_eq!(texel(&pixels, 7, 0), [0, 255, 0, 255]);
    for (addr_mode, left, right) in [
        (0, [255, 0, 0, 255], [0, 255, 0, 255]),
        (2, [255, 0, 0, 255], [0, 255, 0, 255]),
        (1, [0, 255, 0, 255], [255, 0, 0, 255]),
    ] {
        let pixels = drawn(
            renderer
                .draw_scene(
                    &device,
                    &scene(vec![textured_draw(addr_mode, -0.75, 1.75)]),
                    clear,
                )
                .expect("address mode scene"),
        );
        assert_eq!(texel(&pixels, 0, 0), left, "addr mode {addr_mode} left");
        assert_eq!(texel(&pixels, 7, 0), right, "addr mode {addr_mode} right");
    }

    // Full-border clamp (5) reads the border colour
    // outside; ignore-border (6) and half-border (7)
    // keep the edge texels. Pinned exactly.
    for (addr_mode, left, right) in [
        (5, [0, 0, 0, 0], [0, 0, 0, 0]),
        (6, [255, 0, 0, 255], [0, 255, 0, 255]),
        (7, [255, 0, 0, 255], [0, 255, 0, 255]),
    ] {
        let pixels = drawn(
            renderer
                .draw_scene(
                    &device,
                    &scene(vec![textured_draw(addr_mode, -0.75, 1.75)]),
                    clear,
                )
                .expect("border address mode scene"),
        );
        assert_eq!(texel(&pixels, 0, 0), left, "border mode {addr_mode} left");
        assert_eq!(texel(&pixels, 7, 0), right, "border mode {addr_mode} right");
    }

    // A minified mip-filtered texture samples the generated chain:
    // red, black, black, green in one pixel averages to a quarter
    // of each end colour, where the base level alone is black.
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
    let staged_before = renderer.state.texture_upload_bytes;
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![mip]), clear)
            .expect("mip scene"),
    );
    assert_eq!(texel(&pixels, 0, 0), [64, 64, 0, 255]);
    // Where the device blits linearly, staging carried
    // level 0 alone (16 bytes) and the GPU generated the
    // chain the sample just read; building it on the CPU
    // staged every level (28 bytes) and paid the box
    // filter in planning. A device that cannot blit the
    // format keeps the CPU chain, staged whole.
    let blits = device.format_features(vk::Format::R8G8B8A8_UNORM).contains(
        vk::FormatFeatureFlags::BLIT_SRC
            | vk::FormatFeatureFlags::BLIT_DST
            | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR,
    );
    assert_eq!(
        renderer.state.texture_upload_bytes - staged_before,
        if blits { 16 } else { 28 },
        "mip staging bytes"
    );

    // Guest-authored levels upload as written, never
    // regenerated from level 0: level 0 is red, the
    // guest's level 1 green and level 2 blue, and the
    // LOD floor pins the sample to level 2. A generated
    // chain reads red there. Staging carries every
    // level (16 + 8 + 4 bytes) even where the device
    // blits, because the bytes are the guest's.
    let mut guest = textured_draw(2, 0.0, 1.0);
    {
        let gxp = guest.gxp.as_mut().expect("gxp");
        gxp.viewport = [0.5, 0.5, 0.5, -0.5, 0.5, 0.5];
        let tex = &mut Arc::make_mut(&mut gxp.textures)[0].tex;
        tex.key = 0x600d;
        tex.width = 4;
        tex.rgba = Texels::ready([255, 0, 0, 255].repeat(4));
        tex.guest_mips = Some(GuestMips {
            levels: 3,
            bytes: 12,
            texels: Texels::ready([[0, 255, 0, 255].repeat(2), vec![0, 0, 255, 255]].concat()),
        });
        tex.min_filter_linear = true;
        tex.levels = 3;
        tex.mip_filter = 1;
        tex.lod_min = 2;
    }
    guest.viewport = guest.gxp.as_ref().expect("gxp").viewport;
    let staged_before = renderer.state.texture_upload_bytes;
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![guest]), clear)
            .expect("guest mip scene"),
    );
    assert_eq!(texel(&pixels, 0, 0), [0, 0, 255, 255], "guest level 2");
    assert_eq!(
        renderer.state.texture_upload_bytes - staged_before,
        28,
        "guest mip staging bytes"
    );

    // Orientation: a guest triangle in the top-left NDC quadrant
    // lands top-left under the ordinary negative yScale and
    // bottom-left when yScale is positive.
    let quadrant = [
        [-1.0, 1.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0, 1.0],
    ];
    let mut upright = draw([1.0, 0.0, 0.0, 1.0]);
    upright.gxp.as_mut().expect("gxp").vertices =
        vertices_at(quadrant, [1.0, 0.0, 0.0, 1.0]).into();
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![upright]), clear)
            .expect("upright scene"),
    );
    assert_eq!(texel(&pixels, 0, 0), [255, 0, 0, 255]);
    assert_eq!(texel(&pixels, 0, 3), [0, 0, 0, 255]);
    let mut flipped = draw([1.0, 0.0, 0.0, 1.0]);
    {
        let gxp = flipped.gxp.as_mut().expect("gxp");
        gxp.vertices = vertices_at(quadrant, [1.0, 0.0, 0.0, 1.0]).into();
        gxp.viewport = [4.0, 4.0, 2.0, 2.0, 0.5, 0.5];
    }
    flipped.viewport = flipped.gxp.as_ref().expect("gxp").viewport;
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![flipped]), clear)
            .expect("positive yScale scene"),
    );
    assert_eq!(texel(&pixels, 0, 0), [0, 0, 0, 255]);
    assert_eq!(texel(&pixels, 0, 3), [255, 0, 0, 255]);

    // A disabled viewport means window pixels, y down.
    let mut window = draw([1.0, 0.0, 0.0, 1.0]);
    {
        let gxp = window.gxp.as_mut().expect("gxp");
        gxp.vertices = vertices_at(
            [
                [0.0, 0.0, 0.0, 1.0],
                [8.0, 0.0, 0.0, 1.0],
                [0.0, 4.0, 0.0, 1.0],
            ],
            [1.0, 0.0, 0.0, 1.0],
        )
        .into();
        gxp.viewport_enable = SCE_GXM_VIEWPORT_DISABLED;
    }
    window.viewport_enable = SCE_GXM_VIEWPORT_DISABLED;
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![window]), clear)
            .expect("window pixel scene"),
    );
    assert_eq!(texel(&pixels, 0, 0), [255, 0, 0, 255]);
    assert_eq!(texel(&pixels, 6, 0), [255, 0, 0, 255]);
    assert_eq!(texel(&pixels, 7, 0), [0, 0, 0, 255]);
    assert_eq!(texel(&pixels, 7, 3), [0, 0, 0, 255]);

    // Depth order both ways, and the colour mask's alpha-low-bit
    // order.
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
    let pixels = drawn(
        renderer
            .draw_scene(
                &device,
                &scene(vec![
                    far([1.0, 0.0, 0.0, 1.0], 1.0),
                    far([0.0, 1.0, 0.0, 1.0], -1.0),
                ]),
                clear,
            )
            .expect("near over far scene"),
    );
    assert_eq!(texel(&pixels, 0, 0), [0, 255, 0, 255]);
    let pixels = drawn(
        renderer
            .draw_scene(
                &device,
                &scene(vec![
                    far([0.0, 1.0, 0.0, 1.0], -1.0),
                    far([1.0, 0.0, 0.0, 1.0], 1.0),
                ]),
                clear,
            )
            .expect("far behind near scene"),
    );
    assert_eq!(texel(&pixels, 0, 0), [0, 255, 0, 255]);
    let mut masked = draw([1.0, 1.0, 1.0, 0.0]);
    masked.gxp.as_mut().expect("gxp").blend_state[0] = 0x2;
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![masked]), [0.0, 0.0, 0.0, 1.0])
            .expect("colour mask scene"),
    );
    assert_eq!(texel(&pixels, 0, 0), [255, 0, 0, 255]);

    // The reversed winding swaps which cull mode keeps the draw.
    for (cull_mode, want) in [(1, [0, 0, 0, 255]), (2, [255, 0, 0, 255])] {
        let mut reversed = draw([1.0, 0.0, 0.0, 1.0]);
        reversed.space = DrawSpace::Mvp([0.0; 16]);
        {
            let gxp = reversed.gxp.as_mut().expect("gxp");
            gxp.cull_mode = cull_mode;
            gxp.indices = [0u32, 2, 1]
                .iter()
                .flat_map(|i| i.to_le_bytes())
                .collect::<Vec<_>>()
                .into();
        }
        let pixels = drawn(
            renderer
                .draw_scene(&device, &scene(vec![reversed]), clear)
                .expect("reversed winding scene"),
        );
        assert_eq!(texel(&pixels, 0, 0), want, "cull mode {cull_mode}");
    }

    // An empty scene is exactly its clear.
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![]), [1.0, 0.0, 0.0, 1.0])
            .expect("empty scene"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [255, 0, 0, 255]));

    // A gamma target draws through its sRGB attachment.
    let mut gamma = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    gamma.target.as_mut().expect("target").gamma = true;
    let pixels = drawn(
        renderer
            .draw_scene(&device, &gamma, clear)
            .expect("gamma scene"));
    assert!(pixels.chunks_exact(4).all(|t| t == [255,
        0, 0, 255])
    );
    // A line list draws as lines; a primitive encoding past
    // the guest's six refuses whole and names its reason.
    let mut primitive = draw([1.0, 0.0, 0.0, 1.0]);
    primitive.gxp.as_mut().expect("gxp").primitive = 0x0400_0000;
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![primitive]), clear)
            .expect("primitive scene"),
    );
    assert_eq!(texel(&pixels, 0, 3), [255, 0, 0, 255]);
    assert_eq!(texel(&pixels, 0, 0), [0, 0, 0, 255]);
    let mut primitive = draw([1.0, 0.0, 0.0, 1.0]);
    primitive.gxp.as_mut().expect("gxp").primitive = 0x1800_0000;
    assert_eq!(
        renderer
            .draw_scene(&device, &scene(vec![primitive]), clear)
            .expect("unknown primitive scene"),
        GxmSceneOutcome::Ineligible(IneligibleReason::Primitive)
    );
    // Whole-scene refusals name their reason and draw nothing.
    let mut blend = draw([1.0, 0.0, 0.0, 1.0]);
    blend.gxp.as_mut().expect("gxp").blend_state = [15, 1, 1, 11, 5, 4, 5];
    assert_eq!(
        renderer
            .draw_scene(&device, &scene(vec![blend]), clear)
            .expect("blend scene"),
        GxmSceneOutcome::Ineligible(IneligibleReason::BlendState)
    );
    let mut index = draw([1.0, 0.0, 0.0, 1.0]);
    index.gxp.as_mut().expect("gxp").indices = [0u32, 1, 9]
        .iter()
        .flat_map(|i| i.to_le_bytes())
        .collect::<Vec<_>>()
        .into();
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![index]), clear)
            .expect("index scene"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [0, 0, 0, 255]));
    let mut no_target = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    no_target.target = None;
    assert_eq!(
        renderer
            .draw_scene(&device, &no_target, clear)
            .expect("no target scene"),
        GxmSceneOutcome::Ineligible(IneligibleReason::NoTarget)
    );
    let mut msaa = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    msaa.target.as_mut().expect("target").multisample = 2;
    let pixels = drawn(
        renderer
            .draw_scene(&device, &msaa, clear)
            .expect("msaa scene"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [255, 0, 0, 255]));
    // A FORCE_LOAD naming no depth surface loads nothing and
    // starts cleared, as on the wgpu chain; it is not refused.
    let mut depth_load = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    depth_load.zls_control = 0x2;
    let pixels = drawn(
        renderer
            .draw_scene(&device, &depth_load, clear)
            .expect("depth load scene"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [255, 0, 0, 255]));
    let mut without_gxp = draw([1.0, 0.0, 0.0, 1.0]);
    without_gxp.gxp = None;
    without_gxp.index_count = 3;
    assert_eq!(
        renderer
            .draw_scene(&device, &scene(vec![without_gxp]), clear)
            .expect("draw without gxp scene"),
        GxmSceneOutcome::Ineligible(IneligibleReason::DrawWithoutGxp)
    );
    // A zero-scale viewport spells as the whole target,
    // as the shared fallback helper spells it.
    let mut zero_viewport = draw([1.0, 0.0, 0.0, 1.0]);
    zero_viewport.gxp.as_mut().expect("gxp").viewport = [4.0, 0.0, 2.0, -2.0, 0.5, 0.5];
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![zero_viewport]), clear)
            .expect("zero viewport scene"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [255, 0, 0, 255]));
    // Full-border clamp reads the border colour outside
    // and draws; past the guest's eight modes refuses.
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![textured_draw(5, -1.25, 1.75)]), clear)
            .expect("border sampler scene"),
    );
    assert_eq!(texel(&pixels, 0, 0), [0, 0, 0, 0]);
    assert_eq!(
        renderer
            .draw_scene(&device, &scene(vec![textured_draw(8, 0.25, 0.75)]), clear)
            .expect("unknown sampler scene"),
        GxmSceneOutcome::Ineligible(IneligibleReason::SamplerState)
    );
    // A zero-index draw contributes nothing and is skipped, and a
    // scene whose draws all skip is exactly its clear even over a
    // gamma target.
    let mut zero_index = draw([1.0, 0.0, 0.0, 1.0]);
    zero_index.index_count = 0;
    zero_index.gxp.as_mut().expect("gxp").index_count = 0;
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![zero_index]), [0.0, 1.0, 0.0, 1.0])
            .expect("zero index scene"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [0, 255, 0, 255]));
    let mut clipped = draw([1.0, 0.0, 0.0, 1.0]);
    clipped.region_clip = RegionClip {
        mode: 0x4000_0000,
        rect: [0, 0, 0, 0],
    };
    let mut gamma_clipped = scene(vec![clipped]);
    gamma_clipped.target.as_mut().expect("target").gamma = true;
    let pixels = drawn(
        renderer
            .draw_scene(&device, &gamma_clipped, [0.0, 0.0, 1.0, 1.0])
            .expect("all clipped scene"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [0, 0, 255, 255]));
    // A gamma target's clear stores the wanted bytes, not
    // their sRGB encoding: the backdrop (16, 16, 24) must
    // read back as itself, alpha unencoded, exactly as a
    // plain target stores it.
    let backdrop = [16.0 / 255.0, 16.0 / 255.0, 24.0 / 255.0, 128.0 / 255.0];
    let pixels = drawn(
        renderer
            .draw_scene(&device, &gamma_clipped, backdrop)
            .expect("gamma backdrop scene"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [16, 16, 24, 128]));
    let mut plain_clipped = gamma_clipped.clone();
    plain_clipped.target.as_mut().expect("target").gamma = false;
    let pixels = drawn(
        renderer
            .draw_scene(&device, &plain_clipped, backdrop)
            .expect("plain backdrop scene"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [16, 16, 24, 128]));

    // A chain: the first pass paints its target red, the second
    // samples that target by address - its guest bytes are stale
    // black, so red out proves the substitution.
    let mut renderer = GxmSceneRenderer::new(&device);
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
    match renderer
        .draw_chain(&device, &[red.clone(), display], clear, 32)
        .expect("chain")
    {
        GxmChainOutcome::Drawn(targets) => {
            assert_eq!(targets.len(), 2);
            assert_eq!(targets[0].data_addr, 0x1000);
            assert_eq!(targets[1].data_addr, 0x3000);
            assert_eq!(targets[1].rgba.len(), 8 * 4 * 4);
            assert!(
                targets[1]
                    .rgba
                    .chunks_exact(4)
                    .all(|t| t == [255, 0, 0, 255]),
                "composite sampled the rendered target, not stale bytes"
            );
        }
        GxmChainOutcome::Ineligible(reason) => {
            panic!("chain refused: {}", reason.as_str())
        }
    }
    // Composition: a second pass into the same target loads the
    // first pass's image. Its clipped green strip paints over
    // the red, the rest stays red rather than clearing, and a
    // strict LESS depth test at the first pass's own depth
    // still paints because depth clears per scene. A third
    // pass sampling the composed target sees both colours.
    let mut strip = draw([0.0, 1.0, 0.0, 1.0]);
    strip.region_clip = RegionClip {
        mode: RegionClip::INSIDE,
        rect: [0, 0, 1, 3],
    };
    strip.gxp.as_mut().expect("gxp").depth_func = 1 << 22;
    // A textured strip beside it, so the composition seed is
    // staged after texture bytes rather than at offset zero:
    // a seed copied from the wrong offset would load this
    // blue staging over the red the strip leaves alone.
    let mut blue = textured_draw(2, 0.0, 1.0);
    blue.region_clip = RegionClip {
        mode: RegionClip::INSIDE,
        rect: [2, 0, 3, 3],
    };
    {
        let tex = &mut Arc::make_mut(&mut blue.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.width = 8;
        tex.height = 4;
        tex.rgba = Texels::ready([0, 0, 255, 255].repeat(32));
        tex.row_bytes = 32;
    }
    let mut sample_composed = textured_draw(2, 0.0, 1.0);
    {
        let tex =
            &mut Arc::make_mut(&mut sample_composed.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x1000;
        tex.width = 8;
        tex.height = 4;
        tex.rgba = Texels::ready(vec![0; 8 * 4 * 4]);
        tex.row_bytes = 32;
        tex.base_format = 0x0c;
        tex.guest_bytes_unwritten = true;
    }
    let mut display = scene(vec![sample_composed]);
    display.target.as_mut().expect("target").data_addr = 0x3000;
    match renderer
        .draw_chain(
            &device,
            &[red.clone(), scene(vec![strip, blue]), display],
            clear,
            32,
        )
        .expect("same target chain")
    {
        GxmChainOutcome::Drawn(targets) => {
            assert_eq!(targets.len(), 3);
            assert_eq!(targets[1].data_addr, 0x1000);
            assert!(targets[0].rgba.is_empty());
            assert_eq!(targets[1].rgba.len(), 8 * 4 * 4);
            assert_eq!(texel(&targets[2].rgba, 0, 0), [0, 255, 0, 255]);
            assert_eq!(texel(&targets[2].rgba, 2, 0), [0, 0, 255, 255]);
            assert_eq!(texel(&targets[2].rgba, 7, 0), [255, 0, 0, 255]);
        }
        GxmChainOutcome::Ineligible(reason) => {
            panic!("same target chain refused: {}", reason.as_str())
        }
    }

    // Composition into the presented target itself: its first
    // pass clears to the frame clear, not transparent black,
    // so where neither strip paints the backdrop stands.
    let mut green_strip = draw([0.0, 1.0, 0.0, 1.0]);
    green_strip.region_clip = RegionClip {
        mode: RegionClip::INSIDE,
        rect: [0, 0, 1, 3],
    };
    let mut red_strip = draw([1.0, 0.0, 0.0, 1.0]);
    red_strip.region_clip = RegionClip {
        mode: RegionClip::INSIDE,
        rect: [2, 0, 3, 3],
    };
    let strip_scene = |draw| {
        let mut scene = scene(vec![draw]);
        scene.target.as_mut().expect("target").data_addr = 0x4000;
        scene
    };
    match renderer
        .draw_chain(
            &device,
            &[strip_scene(green_strip), strip_scene(red_strip)],
            [0.0, 0.0, 1.0, 1.0],
            32,
        )
        .expect("composed final target")
    {
        GxmChainOutcome::Drawn(targets) => {
            let last = targets.last().expect("targets");
            assert_eq!(texel(&last.rgba, 0, 0), [0, 255, 0, 255]);
            assert_eq!(texel(&last.rgba, 2, 0), [255, 0, 0, 255]);
            assert_eq!(texel(&last.rgba, 7, 0), [0, 0, 255, 255]);
        }
        GxmChainOutcome::Ineligible(reason) => {
            panic!("composed final target refused: {}", reason.as_str())
        }
    }

    // A refusal draws nothing and leaves the renderer usable.
    let pixels = drawn(
        renderer
            .draw_scene(&device, &red, clear)
            .expect("red scene after refusals"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [255, 0, 0, 255]));

    // Depth-stencil retention, on a fresh renderer so no
    // earlier retained surface answers. A near red pass
    // FORCE_STOREs its depth; a far green pass into another
    // target FORCE_LOADs it under a strict LESS test, so the
    // green is occluded whole and the blue clear stands -
    // where a cleared depth would let it paint.
    let mut renderer = GxmSceneRenderer::new(&device);
    let blue = [0.0, 0.0, 1.0, 1.0];
    let mut store_scene = scene(vec![far([1.0, 0.0, 0.0, 1.0], -1.0)]);
    store_scene.depth_addr = 0x8000;
    store_scene.zls_control = 0x4;
    let load_scene = |target: u32, depth: u32| {
        let mut green = far([0.0, 1.0, 0.0, 1.0], 1.0);
        green.gxp.as_mut().expect("gxp").depth_func = 3 << 22;
        let mut load = scene(vec![green]);
        load.target.as_mut().expect("target").data_addr = target;
        load.depth_addr = depth;
        load.zls_control = 0x2;
        load
    };
    // Within one chain the staged store is already visible
    // to the load pass behind it.
    match renderer
        .draw_chain(
            &device,
            &[store_scene.clone(), load_scene(0x3000, 0x8000)],
            blue,
            32,
        )
        .expect("depth hand-off chain")
    {
        GxmChainOutcome::Drawn(targets) => {
            assert!(
                targets[0]
                    .rgba
                    .chunks_exact(4)
                    .all(|t| t == [255, 0, 0, 255])
            );
            assert!(
                targets[1]
                    .rgba
                    .chunks_exact(4)
                    .all(|t| t == [0, 0, 255, 255]),
                "far pass occluded by the depth stored earlier in the chain"
            );
        }
        GxmChainOutcome::Ineligible(IneligibleReason::DepthLoad) => {
            eprintln!("depth format cannot transfer on this host - skipping");
            return;
        }
        GxmChainOutcome::Ineligible(reason) => {
            panic!("depth hand-off chain refused: {}", reason.as_str())
        }
    }
    // Across frames the committed store still occludes.
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[load_scene(0x3000, 0x8000)], blue, 32)
            .expect("depth load next frame"),
    );
    assert!(
        targets[0]
            .rgba
            .chunks_exact(4)
            .all(|t| t == [0, 0, 255, 255]),
        "far pass occluded by the depth retained across frames"
    );
    // A load with nothing retained starts cleared and paints.
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[load_scene(0x3000, 0x9000)], blue, 32)
            .expect("depth load with nothing saved"),
    );
    assert!(
        targets[0]
            .rgba
            .chunks_exact(4)
            .all(|t| t == [0, 255, 0, 255])
    );
    // A single scene commits its own store for the next.
    let mut single_store = store_scene.clone();
    single_store.depth_addr = 0x9000;
    drawn(
        renderer
            .draw_scene(&device, &single_store, clear)
            .expect("single store scene"),
    );
    let pixels = drawn(
        renderer
            .draw_scene(&device, &load_scene(0x3000, 0x9000), blue)
            .expect("single load scene"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [0, 0, 255, 255]));
    // A split load surface loads from the stored address and
    // stores to its own, which the next load then reads.
    let mut split = load_scene(0x5000, 0xa000);
    split.depth_load_addr = 0x8000;
    split.zls_control = 0x2 | 0x4;
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[split], blue, 32)
            .expect("split depth load"),
    );
    assert!(
        targets[0]
            .rgba
            .chunks_exact(4)
            .all(|t| t == [0, 0, 255, 255]),
        "split load occluded by the depth at its load address"
    );
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[load_scene(0x5000, 0xa000)], blue, 32)
            .expect("load of the split store"),
    );
    assert!(
        targets[0]
            .rgba
            .chunks_exact(4)
            .all(|t| t == [0, 0, 255, 255])
    );
    // A refused chain naming the depth surface invalidates
    // the retained depth: the next load starts cleared.
    let mut refused = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    refused.target.as_mut().expect("target").data_addr = 0x3000;
    refused.draws[0].gxp.as_mut().expect("gxp").primitive = 0x1800_0000;
    refused.depth_addr = 0x8000;
    assert_eq!(
        renderer
            .draw_chain(&device, &[refused], blue, 32)
            .expect("refused chain"),
        GxmChainOutcome::Ineligible(IneligibleReason::Primitive)
    );
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[load_scene(0x3000, 0x8000)], blue, 32)
            .expect("depth load after invalidation"),
    );
    assert!(
        targets[0]
            .rgba
            .chunks_exact(4)
            .all(|t| t == [0, 255, 0, 255]),
        "invalidated depth no longer occludes"
    );
    // A store staged in a chain that later refuses is
    // discarded, never committed.
    let mut staged_store = store_scene.clone();
    staged_store.depth_addr = 0xc000;
    let mut refused = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    refused.target.as_mut().expect("target").data_addr = 0x3000;
    refused.draws[0].gxp.as_mut().expect("gxp").primitive = 0x1800_0000;
    assert_eq!(
        renderer
            .draw_chain(&device, &[staged_store, refused], blue, 32)
            .expect("chain refusing after a store"),
        GxmChainOutcome::Ineligible(IneligibleReason::Primitive)
    );
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[load_scene(0x6000, 0xc000)], blue, 32)
            .expect("load after discarded store"),
    );
    assert!(
        targets[0]
            .rgba
            .chunks_exact(4)
            .all(|t| t == [0, 255, 0, 255]),
        "discarded pending store does not occlude"
    );

    // Depth sampling: a near strip leaves depth 0 on the
    // left half and the clear's 1 on the right, and a later
    // pass binding that plane as an F32 texture reads the
    // values back as colour - black where near, red where
    // cleared. The writer never FORCE_STOREs in the first
    // chain, so the surface is kept for the sample alone
    // and a reader alone next frame reads only its zero
    // guest bytes; a FORCE_STORE
    // writer then makes the same reader draw across frames.
    'sampling: {
        let plane_reader = |addr: u32, base: u32, selector: u32, row: u32| {
            let mut bound = textured_draw(2, 0.0, 1.0);
            let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
            tex.data_addr = addr;
            tex.width = 8;
            tex.height = 4;
            tex.rgba = Texels::ready(vec![0; 8 * 4 * 4]);
            tex.guest_bytes_unwritten = true;
            tex.base_format = base;
            tex.swizzle = selector << 12;
            tex.row_bytes = row;
            let mut reader = scene(vec![bound]);
            reader.target.as_mut().expect("target").data_addr = 0x3000;
            reader
        };
        let depth_writer = |zls: u32| {
            let mut strip = far([1.0, 0.0, 0.0, 1.0], -1.0);
            strip.region_clip = RegionClip {
                mode: RegionClip::INSIDE,
                rect: [0, 0, 3, 3],
            };
            let mut writer = scene(vec![strip]);
            writer.depth_addr = 0x4000;
            writer.stencil_addr = 0x5000;
            writer.zls_control = zls;
            writer
        };
        let sampled = |targets: &[GxmChainTarget]| {
            assert_eq!(texel(&targets[0].rgba, 0, 0), [0, 0, 0, 255]);
            assert_eq!(texel(&targets[0].rgba, 7, 0), [255, 0, 0, 255]);
        };
        match renderer
            .draw_chain(
                &device,
                &[depth_writer(0), plane_reader(0x4000, 0x12, 0, 32)],
                clear,
                32,
            )
            .expect("depth sampling chain")
        {
            GxmChainOutcome::Drawn(targets) => sampled(&targets[1..]),
            GxmChainOutcome::Ineligible(IneligibleReason::DepthLoad) => {
                eprintln!("depth format cannot be sampled on this host - skipping");
                break 'sampling;
            }
            GxmChainOutcome::Ineligible(reason) => {
                panic!("depth sampling chain refused: {}", reason.as_str())
            }
        }
        // Kept for the sample alone: nothing committed, so
        // the reader alone binds its unwritten guest bytes
        // exactly - all zero, alpha included - rather than
        // the depth a store never named. A committed surface
        // would paint the cleared half red, as below.
        let targets = chain_drawn(
            renderer
                .draw_chain(&device, &[plane_reader(0x4000, 0x12, 0, 32)], clear, 32)
                .expect("depth reader alone"),
        );
        assert_eq!(targets.len(), 1);
        assert_eq!(&*targets[0].rgba, &[0; 8 * 4 * 4]);
        chain_drawn(
            renderer
                .draw_chain(&device, &[depth_writer(0x4)], clear, 32)
                .expect("depth store for sampling"),
        );
        let targets = chain_drawn(
            renderer
                .draw_chain(&device, &[plane_reader(0x4000, 0x12, 0, 32)], clear, 32)
                .expect("depth reader across frames"),
        );
        sampled(&targets);
        // The stencil plane samples by its own address: a
        // masked-off NEVER draw replaces the reference with
        // 255, and a U8 binding reads it back white.
        let mut mark = draw([1.0, 0.0, 0.0, 1.0]);
        {
            let gxp = mark.gxp.as_mut().expect("gxp");
            gxp.blend_state[0] = 0;
            gxp.depth_write = false;
            gxp.stencil = [0, 2, 0, 0, 0xff, 0xff, 0xff, 0, 2, 0, 0, 0xff, 0xff, 0xff];
        }
        let mut mark_writer = scene(vec![mark]);
        mark_writer.depth_addr = 0x6000;
        mark_writer.stencil_addr = 0x6800;
        match renderer
            .draw_chain(
                &device,
                &[mark_writer, plane_reader(0x6800, 0x00, 5, 8)],
                clear,
                32,
            )
            .expect("stencil sampling chain")
        {
            GxmChainOutcome::Drawn(targets) => {
                assert!(
                    targets[1]
                        .rgba
                        .chunks_exact(4)
                        .all(|t| t == [255, 255, 255, 255]),
                    "stencil plane reads back through its U8 binding"
                );
            }
            GxmChainOutcome::Ineligible(IneligibleReason::StencilState) => {
                eprintln!("no stencil attachment on this host - skipping stencil sample");
                break 'sampling;
            }
            GxmChainOutcome::Ineligible(reason) => {
                panic!("stencil sampling chain refused: {}", reason.as_str())
            }
        }
        // X8U24 reads both planes in one texel: DS order
        // puts the strip's depth in red and the marked
        // stencil in green.
        let mut strip = far([1.0, 0.0, 0.0, 1.0], -1.0);
        strip.region_clip = RegionClip {
            mode: RegionClip::INSIDE,
            rect: [0, 0, 3, 3],
        };
        let mut mark = draw([1.0, 0.0, 0.0, 1.0]);
        {
            let gxp = mark.gxp.as_mut().expect("gxp");
            gxp.blend_state[0] = 0;
            gxp.depth_write = false;
            gxp.stencil = [0, 2, 0, 0, 0xff, 0xff, 0xff, 0, 2, 0, 0, 0xff, 0xff, 0xff];
        }
        let mut combined = scene(vec![strip, mark]);
        combined.depth_addr = 0x8000;
        combined.stencil_addr = 0x8800;
        let targets = chain_drawn(
            renderer
                .draw_chain(
                    &device,
                    &[combined, plane_reader(0x8000, 0x15, 1, 32)],
                    clear,
                    32,
                )
                .expect("combined depth-stencil sampling chain"),
        );
        assert_eq!(texel(&targets[1].rgba, 0, 0), [0, 255, 0, 255]);
        assert_eq!(texel(&targets[1].rgba, 7, 0), [255, 255, 0, 255]);
    }

    // An overlapping staged store retires the committed
    // surface it overwrote: the load behind it in the same
    // chain starts cleared and paints, never resurrecting
    // the near depth committed under the overlapped key.
    let mut near_store = store_scene.clone();
    near_store.target.as_mut().expect("target").data_addr = 0x18000;
    near_store.depth_addr = 0x10000;
    chain_drawn(
        renderer
            .draw_chain(&device, &[near_store], blue, 32)
            .expect("near depth store"),
    );
    let mut overlap_store = store_scene.clone();
    overlap_store.target.as_mut().expect("target").data_addr = 0x18800;
    overlap_store.depth_addr = 0x10040;
    let targets = chain_drawn(
        renderer
            .draw_chain(
                &device,
                &[overlap_store, load_scene(0x19000, 0x10000)],
                blue,
                32,
            )
            .expect("overlapping store then load"),
    );
    assert!(
        targets[1]
            .rgba
            .chunks_exact(4)
            .all(|t| t == [0, 255, 0, 255]),
        "load behind an overlapping store starts cleared"
    );
    // A colour pass over a retained depth surface retires
    // it within the chain and across frames: the load
    // behind it, and the next frame's, both paint.
    let mut near_store = store_scene.clone();
    near_store.target.as_mut().expect("target").data_addr = 0x19800;
    near_store.depth_addr = 0x11000;
    chain_drawn(
        renderer
            .draw_chain(&device, &[near_store], blue, 32)
            .expect("near depth store"),
    );
    let mut colour_over = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    colour_over.target.as_mut().expect("target").data_addr = 0x11000;
    let targets = chain_drawn(
        renderer
            .draw_chain(
                &device,
                &[colour_over, load_scene(0x1a000, 0x11000)],
                blue,
                32,
            )
            .expect("colour over depth then load"),
    );
    assert!(
        targets[1]
            .rgba
            .chunks_exact(4)
            .all(|t| t == [0, 255, 0, 255]),
        "load behind a colour write over its surface starts cleared"
    );
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[load_scene(0x1a000, 0x11000)], blue, 32)
            .expect("depth load after colour commit"),
    );
    assert!(
        targets[0]
            .rgba
            .chunks_exact(4)
            .all(|t| t == [0, 255, 0, 255]),
        "colour commit retired the depth it overwrote"
    );
    // A depth store over a colour target supersedes its
    // image: the composition behind it clears instead of
    // loading the red pass. That composition is the later
    // write over the store, so it stands recorded and the
    // next frame loads it. A closing pass elsewhere keeps
    // it from being the final composite; as an intermediate
    // it clears transparent, not blue.
    let mut red_target = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    red_target.target.as_mut().expect("target").data_addr = 0x13000;
    let mut depth_over = store_scene.clone();
    depth_over.target.as_mut().expect("target").data_addr = 0x14000;
    depth_over.depth_addr = 0x13000;
    let strip = |rect: [u32; 4]| {
        let mut strip = draw([0.0, 1.0, 0.0, 1.0]);
        strip.region_clip = RegionClip {
            mode: RegionClip::INSIDE,
            rect,
        };
        let mut strip_scene = scene(vec![strip]);
        strip_scene.target.as_mut().expect("target").data_addr = 0x13000;
        strip_scene
    };
    let mut closing = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    closing.target.as_mut().expect("target").data_addr = 0x15000;
    let targets = chain_drawn(
        renderer
            .draw_chain(
                &device,
                &[red_target, depth_over, strip([0, 0, 1, 3]), closing],
                blue,
                32,
            )
            .expect("depth over colour then composition"),
    );
    assert_eq!(targets.len(), 4);
    assert!(
        targets[3]
            .rgba
            .chunks_exact(4)
            .all(|t| t == [255, 0, 0, 255])
    );
    assert_eq!(texel(&targets[2].rgba, 0, 0), [0, 255, 0, 255]);
    assert_eq!(
        texel(&targets[2].rgba, 7, 0),
        [0, 0, 0, 0],
        "composition behind a depth store clears, not loads"
    );
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[strip([7, 0, 7, 3])], blue, 32)
            .expect("first pass after composition over a store"),
    );
    assert_eq!(
        texel(&targets[0].rgba, 0, 0),
        [0, 255, 0, 255],
        "colour written after the store stands recorded"
    );
    assert_eq!(texel(&targets[0].rgba, 3, 0), [0, 0, 0, 0]);
    assert_eq!(texel(&targets[0].rgba, 7, 0), [0, 255, 0, 255]);
    // With no colour pass behind it, the store commits and
    // retires the colour recorded at the same commit: the
    // next frame's first pass at that address clears blue
    // instead of loading the red pass the store replaced.
    let mut red_target = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    red_target.target.as_mut().expect("target").data_addr = 0x22000;
    let mut depth_over = store_scene.clone();
    depth_over.target.as_mut().expect("target").data_addr = 0x23000;
    depth_over.depth_addr = 0x22000;
    let mut closing = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    closing.target.as_mut().expect("target").data_addr = 0x24000;
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[red_target, depth_over, closing], blue, 32)
            .expect("depth store over colour, no composition"),
    );
    assert_eq!(targets.len(), 3);
    assert!(
        targets[2]
            .rgba
            .chunks_exact(4)
            .all(|t| t == [255, 0, 0, 255])
    );
    let mut strip_scene = strip([7, 0, 7, 3]);
    strip_scene.target.as_mut().expect("target").data_addr = 0x22000;
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[strip_scene], blue, 32)
            .expect("first pass after depth commit"),
    );
    assert_eq!(
        texel(&targets[0].rgba, 0, 0),
        [0, 0, 255, 255],
        "depth commit retired the recorded colour"
    );
    assert_eq!(texel(&targets[0].rgba, 7, 0), [0, 255, 0, 255]);
    // A superseded image is not recorded even when a later
    // colour write retires the depth store that superseded
    // it before commit: the red target the overlapping store
    // replaced does not resurrect behind the colour pass
    // that killed the store, so its next first pass clears.
    let mut red_target = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    red_target.target.as_mut().expect("target").data_addr = 0x20000;
    let mut depth_over = store_scene.clone();
    depth_over.target.as_mut().expect("target").data_addr = 0x21000;
    depth_over.depth_addr = 0x20040;
    let mut colour_over = scene(vec![draw([0.0, 1.0, 0.0, 1.0])]);
    colour_over.target.as_mut().expect("target").data_addr = 0x20080;
    chain_drawn(
        renderer
            .draw_chain(&device, &[red_target, depth_over, colour_over], blue, 32)
            .expect("superseded colour behind a retired store"),
    );
    let mut strip_scene = strip([7, 0, 7, 3]);
    strip_scene.target.as_mut().expect("target").data_addr = 0x20000;
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[strip_scene], blue, 32)
            .expect("first pass after superseded colour"),
    );
    assert_eq!(
        texel(&targets[0].rgba, 0, 0),
        [0, 0, 255, 255],
        "superseded colour was not recorded at commit"
    );
    assert_eq!(texel(&targets[0].rgba, 7, 0), [0, 255, 0, 255]);
    // Empty and all-skipped scenes part ways exactly as on
    // the wgpu chain: an empty scene stores nothing, an
    // all-skipped scene loads and stores as named, and an
    // all-skipped store alone replaces the near depth with
    // its clear.
    let mut near_store = store_scene.clone();
    near_store.target.as_mut().expect("target").data_addr = 0x1b000;
    near_store.depth_addr = 0x16000;
    chain_drawn(
        renderer
            .draw_chain(&device, &[near_store], blue, 32)
            .expect("near depth store"),
    );
    let mut empty = scene(vec![]);
    empty.target.as_mut().expect("target").data_addr = 0x17000;
    empty.depth_addr = 0x16000;
    empty.zls_control = 0x4;
    let pixels = drawn(
        renderer
            .draw_scene(&device, &empty, blue)
            .expect("empty scene"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [0, 0, 255, 255]));
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[load_scene(0x17800, 0x16000)], blue, 32)
            .expect("depth load after empty scene"),
    );
    assert!(
        targets[0]
            .rgba
            .chunks_exact(4)
            .all(|t| t == [0, 0, 255, 255]),
        "an empty scene stored nothing over the near depth"
    );
    let skipped_scene = |zls_control: u32| {
        let mut zero = draw([1.0, 0.0, 0.0, 1.0]);
        zero.index_count = 0;
        zero.gxp.as_mut().expect("gxp").index_count = 0;
        let mut skipped = scene(vec![zero]);
        skipped.target.as_mut().expect("target").data_addr = 0x17000;
        skipped.depth_addr = 0x16000;
        skipped.zls_control = zls_control;
        skipped
    };
    let pixels = drawn(
        renderer
            .draw_scene(&device, &skipped_scene(0x2 | 0x4), blue)
            .expect("all-skipped load and store"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [0, 0, 255, 255]));
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[load_scene(0x17800, 0x16000)], blue, 32)
            .expect("depth load after all-skipped hand-off"),
    );
    assert!(
        targets[0]
            .rgba
            .chunks_exact(4)
            .all(|t| t == [0, 0, 255, 255]),
        "all-skipped load and store kept the near depth"
    );
    drawn(
        renderer
            .draw_scene(&device, &skipped_scene(0x4), blue)
            .expect("all-skipped store alone"),
    );
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[load_scene(0x17800, 0x16000)], blue, 32)
            .expect("depth load after all-skipped store"),
    );
    assert!(
        targets[0]
            .rgba
            .chunks_exact(4)
            .all(|t| t == [0, 255, 0, 255]),
        "all-skipped store alone kept its cleared depth"
    );

    // Stencil rides the same retained image: a masked-off
    // NEVER draw replaces the reference and stores it, then
    // an EQUAL draw in another target paints only because
    // the stencil loaded; a different reference does not.
    let mut mark = draw([1.0, 0.0, 0.0, 1.0]);
    {
        let gxp = mark.gxp.as_mut().expect("gxp");
        gxp.blend_state[0] = 0;
        gxp.depth_write = false;
        gxp.stencil = [0, 2, 0, 0, 0xff, 0xff, 1, 0, 2, 0, 0, 0xff, 0xff, 1];
    }
    let mut mark_scene = scene(vec![mark]);
    mark_scene.depth_addr = 0xb000;
    mark_scene.zls_control = 0x4;
    let paint_scene = |target: u32, reference: u32| {
        let mut paint = draw([0.0, 1.0, 0.0, 1.0]);
        let gxp = paint.gxp.as_mut().expect("gxp");
        gxp.depth_write = false;
        gxp.stencil = [
            2 << 25,
            32,
            32,
            32,
            0xff,
            0xff,
            reference,
            2 << 25,
            32,
            32,
            32,
            0xff,
            0xff,
            reference,
        ];
        let mut paint = scene(vec![paint]);
        paint.target.as_mut().expect("target").data_addr = target;
        paint.depth_addr = 0xb000;
        paint.zls_control = 0x2;
        paint
    };
    match renderer
        .draw_chain(&device, &[mark_scene, paint_scene(0x7000, 1)], blue, 32)
        .expect("stencil hand-off chain")
    {
        GxmChainOutcome::Drawn(targets) => {
            assert!(
                targets[1]
                    .rgba
                    .chunks_exact(4)
                    .all(|t| t == [0, 255, 0, 255]),
                "stencil loaded from the stored surface paints"
            );
            let targets = chain_drawn(
                renderer
                    .draw_chain(&device, &[paint_scene(0x7800, 2)], blue, 32)
                    .expect("stencil mismatch load"),
            );
            assert!(
                targets[0]
                    .rgba
                    .chunks_exact(4)
                    .all(|t| t == [0, 0, 255, 255]),
                "a different stencil reference does not paint"
            );
        }
        GxmChainOutcome::Ineligible(IneligibleReason::StencilState) => {
            eprintln!("no stencil attachment on this host - skipping stencil");
        }
        GxmChainOutcome::Ineligible(reason) => {
            panic!("stencil hand-off chain refused: {}", reason.as_str())
        }
    }
}

#[test]
fn written_texture_over_own_depth_plane_draws() {
    // The measured refusal: a 720x408 written texture at the
    // scene's own depth address, colour target elsewhere.
    let mut tex = textured_draw(2, 0.0, 1.0)
        .gxp
        .expect("gxp")
        .textures[0]
        .tex
        .clone();
    tex.data_addr = 0x8ac5_fec0;
    tex.width = 720;
    tex.height = 408;
    tex.row_bytes = 720 * 4;
    tex.guest_bytes_unwritten = false;
    assert!(!own_surface_sample_refused(&tex, 0x8a1c_0000, 720 * 408 * 4));
    // Unwritten bytes alone draw (an unclaimed placeholder
    // is guest truth); the scene's own colour target still
    // refuses.
    tex.guest_bytes_unwritten = true;
    assert!(!own_surface_sample_refused(&tex, 0x8a1c_0000, 720 * 408 * 4));
    tex.guest_bytes_unwritten = false;
    assert!(own_surface_sample_refused(&tex, 0x8ac5_fec0, 720 * 408 * 4));
}

#[test]
fn pooled_scene_resources_fit_only_their_exact_shape() {
    let shape = SceneShape {
        width: 720,
        height: 408,
        colour_format: vk::Format::R8G8B8A8_UNORM,
        colour_mutable: false,
        depth_format: vk::Format::D32_SFLOAT_S8_UINT,
        samples: 1,
        colour_usage: vk::ImageUsageFlags::COLOR_ATTACHMENT,
        depth_usage: vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
        msaa_usage: vk::ImageUsageFlags::COLOR_ATTACHMENT,
        seed: false,
        seed_width: 720,
        seed_height: 408,
        dest: false,
        depth_only: false,
        render_pass: vk::RenderPass::null(),
    };
    let meta = ScenePoolMeta {
        shape,
        buffers: [4096, 8192, 720 * 408 * 4],
        descriptors: [8, 2, 16, 16, 0, 0, 0],
        sets: 20,
    };
    let needs = SceneNeeds {
        shape,
        buffers: [1024, 8192, 720 * 408 * 4],
        descriptors: [8, 0, 4, 4, 0, 0, 0],
        sets: 12,
    };
    assert!(meta.fits(&needs));
    // A larger arena, descriptor count or set count than the
    // pooled resources hold never fits: reuse must not shrink
    // what a scene binds.
    assert!(!meta.fits(&SceneNeeds {
        buffers: [8192, 0, 0],
        ..needs
    }));
    assert!(!meta.fits(&SceneNeeds {
        descriptors: [9, 0, 0, 0, 0, 0, 0],
        ..needs
    }));
    assert!(!meta.fits(&SceneNeeds { sets: 21, ..needs }));
    // Any shape difference - extent, usage, a seed or dest
    // image the pooled set lacks - never fits either.
    assert!(!meta.fits(&SceneNeeds {
        shape: SceneShape {
            width: 960,
            ..shape
        },
        ..needs
    }));
    assert!(!meta.fits(&SceneNeeds {
        shape: SceneShape {
            colour_usage: vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::TRANSFER_DST,
            ..shape
        },
        ..needs
    }));
    assert!(!meta.fits(&SceneNeeds {
        shape: SceneShape { dest: true, ..shape },
        ..needs
    }));
    // Mutable format is the one asymmetry: a plain
    // pooled image never serves a GPU-seeded sRGB
    // scene, whose UNORM view it cannot spell, while
    // a mutable set serves a plain scene whole.
    assert!(!meta.fits(&SceneNeeds {
        shape: SceneShape {
            colour_mutable: true,
            ..shape
        },
        ..needs
    }));
    let mutable_meta = ScenePoolMeta {
        shape: SceneShape {
            colour_mutable: true,
            ..shape
        },
        ..meta
    };
    assert!(mutable_meta.fits(&needs));
    assert!(mutable_meta.fits(&SceneNeeds {
        shape: SceneShape {
            colour_mutable: true,
            ..shape
        },
        ..needs
    }));
}

#[test]
fn planned_texture_dedup_keeps_per_binding_refusals() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let intent = PassIntent {
        retain_depth_sample: false,
        readback: true,
        retain_colour: false,
        adopt_colour: false,
        scale: 1,
    };
    let bound = textured_draw(2, 0.25, 0.75);
    // The same texture bound by two draws plans once: the
    // second binding dedupes before the device proofs.
    let planned = renderer
        .plan_scene(
            &device,
            &scene(vec![bound.clone(), bound.clone()]),
            ColourStart::Clear([0.0; 4]),
            intent,
            &Vec::new(),
            &Vec::new(),
        )
        .expect("repeated texture plans");
    assert_eq!(planned.textures.len(), 1);
    assert_eq!(planned.draws.len(), 2);
    // The same identity under an unknown address mode is
    // the second binding's own refusal, not a dedup hit:
    // per-binding checks run before the dedup.
    let mut refused = bound.clone();
    Arc::make_mut(&mut refused.gxp.as_mut().expect("gxp").textures)[0]
        .tex
        .addr_mode_u = 8;
    match renderer.plan_scene(
        &device,
        &scene(vec![bound, refused]),
        ColourStart::Clear([0.0; 4]),
        intent,
        &Vec::new(),
        &Vec::new(),
    ) {
        Err(PlanError::Ineligible(IneligibleReason::SamplerState)) => {}
        Err(PlanError::Ineligible(reason)) => {
            panic!("refused as {}, not sampler state", reason.as_str())
        }
        Err(PlanError::Vulkan(error)) => panic!("plan failed: {error}"),
        Ok(_) => panic!("unknown address mode planned through the dedup"),
    }
}

/// A linear ask over a wide-float texture draws whether or
/// not this device filters R32G32_SFLOAT linearly: where it
/// cannot, the sampler downgrades to nearest instead of
/// refusing the scene. An all-linear byte texture under a
/// raised anisotropy cap draws too. Hosts without Vulkan
/// skip, as the scene test above does.
#[test]
fn linear_float_ask_and_anisotropy_draw_instead_of_refusing() {
    let _knob = knob_write_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];

    // Two RG32F texels, (1, 0) and (0, 1), every filter
    // linear. Sampled as (r, g, 0, 1) either way the device
    // answers, so blue stays 0, alpha 255 and r + g is 255
    // up to the interpolation rounding.
    let mut float = textured_draw(2, 0.0, 1.0);
    {
        let tex = &mut Arc::make_mut(&mut float.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.texel = TexelSeam::Rg32Float;
        tex.base_format = 0x1e;
        tex.row_bytes = 16;
        tex.min_filter_linear = true;
        tex.mag_filter_linear = true;
        tex.mip_filter = 1;
        let mut bytes = Vec::new();
        for value in [1.0f32, 0.0, 0.0, 1.0] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        tex.rgba = Texels::ready(bytes);
    }
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![float]), clear)
            .expect("float texture scene"),
    );
    for texel in pixels.chunks_exact(4) {
        assert_eq!(texel[2], 0, "blue from an RG texel");
        assert_eq!(texel[3], 255, "alpha from an RG texel");
        let sum = u32::from(texel[0]) + u32::from(texel[1]);
        assert!((254..=256).contains(&sum), "r + g = {sum}");
    }

    // All-linear byte texture with the anisotropy cap
    // raised: drawn, red at the left texel centre and green
    // at the right, whatever the device ceiling clamps to.
    let flip = flip_knob("VITARS_TEXTURE_ANISOTROPY", "16", "1");
    let mut aniso = textured_draw(2, 0.25, 0.75);
    {
        let tex = &mut Arc::make_mut(&mut aniso.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.min_filter_linear = true;
        tex.mag_filter_linear = true;
        tex.mip_filter = 1;
    }
    let outcome = renderer.draw_scene(&device, &scene(vec![aniso]), clear);
    drop(flip);
    let pixels = drawn(outcome.expect("anisotropy scene"));
    // Linear across the quad: red-dominant at the left
    // edge, green-dominant at the right, blue never.
    let left = texel(&pixels, 0, 0);
    let right = texel(&pixels, 7, 0);
    assert!(left[0] > left[1] && left[2] == 0 && left[3] == 255, "{left:?}");
    assert!(right[1] > right[0] && right[2] == 0 && right[3] == 255, "{right:?}");
}

/// Geometry sightings paint one picture however they
/// arrive: a static blob direct into the arena, then
/// inserted, then resident; a dynamic blob as a fresh
/// allocation every scene, never inserted; and a dynamic
/// blob redrawn inside one scene, repacked once.
#[test]
fn geometry_sightings_paint_the_same_pixels() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    let green = draw([0.0, 1.0, 0.0, 1.0]);
    let want = drawn(
        renderer
            .draw_scene(&device, &scene(vec![green.clone()]), clear)
            .expect("first sighting scene"),
    );
    assert!(want.chunks_exact(4).all(|t| t == [0, 255, 0, 255]));
    // The same allocation again: second sighting inserts,
    // the next hit promotes resident, the next binds it.
    for round in 0..3 {
        let pixels = drawn(
            renderer
                .draw_scene(&device, &scene(vec![green.clone()]), clear)
                .expect("static scene"),
        );
        assert_eq!(pixels, want, "static round {round}");
    }
    // A fresh allocation of the same bytes every scene:
    // dynamic geometry, direct into the arena each time.
    for round in 0..3 {
        let mut dynamic = green.clone();
        let gxp = dynamic.gxp.as_mut().expect("gxp");
        gxp.vertices = Arc::from(&*gxp.vertices);
        gxp.indices = Arc::from(&*gxp.indices);
        let pixels = drawn(
            renderer
                .draw_scene(&device, &scene(vec![dynamic]), clear)
                .expect("dynamic scene"),
        );
        assert_eq!(pixels, want, "dynamic round {round}");
    }
    // One dynamic blob drawn twice in a scene: the
    // second draw reuses the arena copy.
    let mut dynamic = green.clone();
    let gxp = dynamic.gxp.as_mut().expect("gxp");
    gxp.vertices = Arc::from(&*gxp.vertices);
    gxp.indices = Arc::from(&*gxp.indices);
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![dynamic.clone(), dynamic]), clear)
            .expect("redrawn dynamic scene"),
    );
    assert_eq!(pixels, want, "redrawn dynamic blob");
}

/// An RG32F texture sampled at the exact midpoint of
/// (1, 0) and (0, 1) blends to half in both lanes where
/// the device filters either spelling - the exact lanes
/// or the half respelling - and steps to one whole texel
/// under point filtering, the control. Where neither
/// spelling filters, the linear ask downgrades to that
/// same whole texel instead of refusing.
#[test]
fn rg32_linear_midpoint_blends_and_point_steps() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    let (format, _) = rg32_upload_format(true, |format| device.format_features(format));
    let filters = linear_filter_supported(&device, format);
    let rg32 = |linear: bool| {
        // Constant u at the texel boundary: every pixel
        // samples the midpoint itself.
        let mut draw = textured_draw(2, 0.5, 0.5);
        let tex = &mut Arc::make_mut(&mut draw.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.texel = TexelSeam::Rg32Float;
        tex.base_format = 0x1e;
        tex.row_bytes = 16;
        tex.min_filter_linear = linear;
        tex.mag_filter_linear = linear;
        let mut bytes = Vec::new();
        for value in [1.0f32, 0.0, 0.0, 1.0] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        tex.rgba = Texels::ready(bytes);
        draw
    };
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![rg32(true)]), clear)
            .expect("linear rg32 scene"),
    );
    for texel in pixels.chunks_exact(4) {
        assert_eq!(texel[2], 0, "blue from an RG texel");
        assert_eq!(texel[3], 255, "alpha from an RG texel");
        if filters {
            assert!(
                (126..=129).contains(&texel[0]) && (126..=129).contains(&texel[1]),
                "midpoint blends both lanes to half: {texel:?}"
            );
        } else {
            assert!(
                [texel[0], texel[1]] == [255, 0] || [texel[0], texel[1]] == [0, 255],
                "unfilterable linear downgrades whole: {texel:?}"
            );
        }
    }
    // The point control at the same midpoint: one whole
    // texel, never the blend.
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![rg32(false)]), clear)
            .expect("point rg32 scene"),
    );
    for texel in pixels.chunks_exact(4) {
        assert!(
            [texel[0], texel[1], texel[2], texel[3]] == [255, 0, 0, 255]
                || [texel[0], texel[1], texel[2], texel[3]] == [0, 255, 0, 255],
            "point steps to a whole texel: {texel:?}"
        );
    }
}

/// Internal resolution 2x: the chain's final pass renders
/// at twice the guest extent and box-resolves back, so a
/// diagonal edge gains intermediate texels the native pass
/// cannot spell, at the guest readback size. A second
/// chain over the same target seeds from the retained CPU
/// surface upscaled and resolves the same. Hosts without
/// Vulkan skip.
#[test]
fn internal_resolution_double_resolves_the_final_pass() {
    let _knob = knob_write_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    // A red right triangle: the diagonal crosses texels.
    let mut tri = draw([1.0, 0.0, 0.0, 1.0]);
    tri.gxp.as_mut().expect("gxp").vertices = vertices_at(
        [
            [-1.0, -1.0, 0.0, 1.0],
            [1.0, -1.0, 0.0, 1.0],
            [-1.0, 1.0, 0.0, 1.0],
        ],
        [1.0, 0.0, 0.0, 1.0],
    )
    .into();
    let intermediate = |pixels: &[u8]| {
        pixels
            .chunks_exact(4)
            .any(|t| t[0] > 0 && t[0] < 255 && t[1] == 0 && t[3] == 255)
    };
    // Native: every texel is pure red or pure black.
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[scene(vec![tri.clone()])], clear, 1024)
            .expect("native chain"),
    );
    assert_eq!(targets[0].rgba.len(), 8 * 4 * 4);
    assert!(!intermediate(&targets[0].rgba), "native edge is aliased");

    let flip = flip_knob("VITARS_INTERNAL_RESOLUTION", "2", "1");
    let first = renderer.draw_chain(&device, &[scene(vec![tri.clone()])], clear, 1024);
    // Second chain: composition seed from the retained
    // surface, upscaled, then the same resolve.
    let second = renderer.draw_chain(&device, &[scene(vec![tri])], clear, 1024);
    // A GPU-seeded scaled pass: the first pass leaves a
    // hard red/black texel edge in the retained image, the
    // scaled final pass composes onto it and paints one
    // green texel. The seed is the surface the guest left,
    // exact: no texel the draw did not touch may gain an
    // intermediate value from the upscale.
    let mut half = draw([1.0, 0.0, 0.0, 1.0]);
    half.region_clip = RegionClip {
        mode: RegionClip::INSIDE,
        rect: [0, 0, 3, 3],
    };
    let mut corner = draw([0.0, 1.0, 0.0, 1.0]);
    corner.region_clip = RegionClip {
        mode: RegionClip::INSIDE,
        rect: [7, 0, 7, 0],
    };
    let seeded_scene = |draws| {
        let mut seeded = scene(draws);
        seeded.target.as_mut().expect("target").data_addr = 0x2000;
        seeded
    };
    let gpu_seeded = renderer.draw_chain(
        &device,
        &[seeded_scene(vec![half]), seeded_scene(vec![corner])],
        clear,
        1024,
    );
    drop(flip);
    for (label, outcome) in [("first", first), ("second", second)] {
        let targets = chain_drawn(outcome.expect("scaled chain"));
        assert_eq!(targets[0].rgba.len(), 8 * 4 * 4, "{label} guest extent");
        assert_eq!((targets[0].width, targets[0].height), (8, 4));
        assert!(
            intermediate(&targets[0].rgba),
            "{label} scaled edge resolves to intermediate texels"
        );
        assert!(targets[0].final_image.is_none(), "{label} presents from bytes");
    }
    let targets = chain_drawn(gpu_seeded.expect("gpu-seeded scaled chain"));
    let pixels = &targets[1].rgba;
    assert_eq!(pixels.len(), 8 * 4 * 4, "gpu-seeded guest extent");
    for y in 0..4 {
        assert_eq!(texel(pixels, 3, y), [255, 0, 0, 255], "seed edge row {y}");
        assert_eq!(texel(pixels, 4, y), [0, 0, 0, 255], "seed edge row {y}");
    }
    assert!(
        pixels
            .chunks_exact(4)
            .all(|t| t.iter().all(|&c| c == 0 || c == 255)),
        "gpu seed upscaled without intermediate texels: {pixels:?}"
    );
}

/// Internal resolution 2x on a gamma target: the scaled
/// attachment holds sRGB bytes, so the box resolve
/// averages in linear space. A white diagonal edge over
/// black covers one, two or three of a guest texel's four
/// scaled texels, resolving to 137, 188 or 225 - never
/// the byte means 64, 128 or 191. Alpha stays plain.
/// Hosts without Vulkan skip.
#[test]
fn internal_resolution_gamma_resolve_averages_in_linear_space() {
    let _knob = knob_write_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    let mut tri = draw([1.0, 1.0, 1.0, 1.0]);
    tri.gxp.as_mut().expect("gxp").vertices = vertices_at(
        [
            [-1.0, -1.0, 0.0, 1.0],
            [1.0, -1.0, 0.0, 1.0],
            [-1.0, 1.0, 0.0, 1.0],
        ],
        [1.0, 1.0, 1.0, 1.0],
    )
    .into();
    let mut gamma_scene = scene(vec![tri]);
    gamma_scene.target.as_mut().expect("target").gamma = true;
    let flip = flip_knob("VITARS_INTERNAL_RESOLUTION", "2", "1");
    let outcome = renderer.draw_chain(&device, &[gamma_scene], clear, 1024);
    drop(flip);
    let targets = chain_drawn(outcome.expect("scaled gamma chain"));
    let pixels = &targets[0].rgba;
    assert_eq!(pixels.len(), 8 * 4 * 4, "guest extent");
    let mut seen = [false; 3];
    for texel in pixels.chunks_exact(4) {
        assert_eq!(texel[0], texel[1], "grey edge {texel:?}");
        assert_eq!(texel[1], texel[2], "grey edge {texel:?}");
        assert_eq!(texel[3], 255, "alpha plain {texel:?}");
        match texel[0] {
            0 | 255 => {}
            137 => seen[0] = true,
            188 => seen[1] = true,
            225 => seen[2] = true,
            other => panic!("byte-averaged resolve texel {other} in {pixels:?}"),
        }
    }
    assert!(seen[0] && seen[2], "quarter and three-quarter edge: {pixels:?}");
}

/// A scaled CPU composition seed stages its upscaled
/// bytes, four times the guest surface: the staging
/// buffer the pool sizes for the pass must hold the
/// upscaled seed whole, beside the texture staging,
/// because the submit copies it into the mapping
/// unchecked. Hosts without Vulkan skip.
#[test]
fn scaled_cpu_seed_staging_buffer_holds_the_upscale() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let mut solid = draw([1.0, 0.0, 0.0, 1.0]);
    solid.viewport = [64.0, 64.0, 64.0, -64.0, 0.5, 0.5];
    solid.gxp.as_mut().expect("gxp").viewport = solid.viewport;
    let mut big = scene(vec![solid]);
    {
        let target = big.target.as_mut().expect("target");
        target.width = 128;
        target.height = 128;
        target.stride_px = 128;
    }
    let planned = renderer
        .plan_scene(
            &device,
            &big,
            ColourStart::LoadCpu(vec![0u8; 128 * 128 * 4].into()),
            PassIntent {
                retain_depth_sample: false,
                readback: true,
                retain_colour: false,
                adopt_colour: false,
                scale: 2,
            },
            &Vec::new(),
            &Vec::new(),
        )
        .expect("scaled cpu-seeded scene plans");
    assert_eq!(planned.scale, 2, "the shape scales");
    let needs = scene_needs(
        &planned,
        vk::RenderPass::null(),
        false,
        &SceneSetPlan {
            groups: Vec::new(),
            draw_group: Vec::new(),
            texture_sets: Vec::new(),
            draw_texture_set: Vec::new(),
            offsets: Vec::new(),
            descriptors: [0; 7],
            sets: 1,
            writes: 0,
            arena_pad: 0,
            fallback_groups: 0,
            fallback_draws: 0,
        },
    );
    assert!(
        needs.buffers[1] >= planned.staging_len as u64 + 128 * 128 * 16,
        "staging buffer {} holds texture staging {} plus the upscaled seed {}",
        needs.buffers[1],
        planned.staging_len,
        128 * 128 * 16
    );
}

/// Internal resolution 2x stays native where a draw's
/// fragment reads its window POSITION (x/y would double)
/// or takes an explicit derivative (dsx/dsy would halve):
/// the scaled pass cannot spell either at the guest
/// extent. A plain colour fragment still scales. Hosts
/// without Vulkan skip.
#[test]
fn internal_resolution_stays_native_for_position_and_derivatives() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let fragment = |code: Vec<u64>, interpolants: Vec<InterpolantSpec>| {
        gxpwrite::write(
            &ProgramSpec::fragment(code)
                .with_interpolants(interpolants)
                .with_default_uniform_regs(16)
                .with_containers(vec![
                    ContainerSpec {
                        index: 14,
                        base_sa: 0,
                        size_regs: 16,
                    },
                    ContainerSpec {
                        index: 16,
                        base_sa: 16,
                        size_regs: 4,
                    },
                ])
                .with_registers(4, 20, 8),
        )
    };
    let pack_from = |bank: Bank, base: u8| {
        asm::pack(
            Dest::new(Bank::Output, 0),
            asm::PackFmt::U8,
            bank,
            base,
            asm::PackFmt::F32,
            [0, 1, 2, 3],
            [true; 4],
            true,
        )
        .expect("pack")
    };
    // POSITION is usage nibble 0xd: window x/y/z/1-w in
    // pa0..pa3, packed straight to colour.
    let position = fragment(
        vec![pack_from(Bank::PrimaryAttr, 0)],
        vec![InterpolantSpec {
            usage: 0xd,
            registers: 4,
            half: false,
        }],
    );
    let derivative = fragment(
        vec![
            asm::alu(
                vitars_shader::ir::Op::Dsx,
                false,
                Dest::new(Bank::Temp, 0),
                [true; 4],
                Src::reg(Bank::PrimaryAttr, 0),
                Src::reg(Bank::PrimaryAttr, 0),
            )
            .expect("dsx"),
            pack_from(Bank::Temp, 0),
        ],
        vec![InterpolantSpec::texcoord(0, 4)],
    );
    let planned_scale = |renderer: &mut GxmSceneRenderer, fprog: Vec<u8>| {
        let mut draw = draw([1.0, 0.0, 0.0, 1.0]);
        draw.gxp.as_mut().expect("gxp").fprog = fprog.into();
        renderer
            .plan_scene(
                &device,
                &scene(vec![draw]),
                ColourStart::Clear([0.0, 0.0, 0.0, 1.0]),
                PassIntent {
                    retain_depth_sample: false,
                    readback: true,
                    retain_colour: false,
                    adopt_colour: false,
                    scale: 2,
                },
                &Vec::new(),
                &Vec::new(),
            )
            .expect("scene plans")
            .scale
    };
    assert_eq!(planned_scale(&mut renderer, colour_fragment()), 2, "plain scales");
    assert_eq!(planned_scale(&mut renderer, position), 1, "POSITION stays native");
    assert_eq!(
        planned_scale(&mut renderer, derivative),
        1,
        "explicit derivative stays native"
    );
}

/// The face passes the builder emits for a two-sided draw
/// whose back depth and fragment state diverge: each pass
/// is culled to its own face and carries that face's
/// state, so a back triangle the front depth function
/// would reject still paints, and a back triangle whose
/// fragment program is disabled paints nothing. Hosts
/// without Vulkan skip.
#[test]
fn two_sided_face_passes_apply_each_face_state() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    // Both windings of the authored triangle in one draw,
    // as a double-sided mesh submits them.
    let both_windings = |d: &mut GxmDraw| {
        d.space = DrawSpace::Mvp([0.0; 16]);
        let gxp = d.gxp.as_mut().expect("gxp");
        gxp.indices = [0u32, 1, 2, 0, 2, 1]
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect::<Vec<_>>()
            .into();
        gxp.index_count = 6;
    };
    // Front depth NEVER, back depth ALWAYS: only the back
    // pass paints. Under the front state alone the whole
    // draw would stay black.
    let mut front = draw([1.0, 0.0, 0.0, 1.0]);
    both_windings(&mut front);
    {
        let gxp = front.gxp.as_mut().expect("gxp");
        gxp.cull_mode = 1;
        gxp.depth_func = 0;
    }
    let mut back = draw([1.0, 0.0, 0.0, 1.0]);
    both_windings(&mut back);
    {
        let gxp = back.gxp.as_mut().expect("gxp");
        gxp.cull_mode = 2;
        gxp.depth_func = 7 << 22;
    }
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![front, back]), clear)
            .expect("back depth scene"),
    );
    assert_eq!(texel(&pixels, 0, 0), [255, 0, 0, 255]);
    // Front fragment enabled, back fragment disabled, back
    // geometry only: nothing paints. Under the front state
    // alone the back triangle would paint red.
    let mut front = draw([1.0, 0.0, 0.0, 1.0]);
    both_windings(&mut front);
    front.gxp.as_mut().expect("gxp").cull_mode = 1;
    let mut back = draw([1.0, 0.0, 0.0, 1.0]);
    both_windings(&mut back);
    {
        let gxp = back.gxp.as_mut().expect("gxp");
        gxp.cull_mode = 2;
        gxp.fragment_program_enabled = false;
    }
    // Keep only the back triangle in both passes.
    for d in [&mut front, &mut back] {
        let gxp = d.gxp.as_mut().expect("gxp");
        gxp.indices = [0u32, 2, 1]
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect::<Vec<_>>()
            .into();
        gxp.index_count = 3;
    }
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![front, back]), clear)
            .expect("back fragment scene"),
    );
    assert_eq!(texel(&pixels, 0, 0), [0, 0, 0, 255]);
}

/// Draws sharing one SA bank allocation - the identity the
/// capture now hands every draw whose bank provably did not
/// change - place that bank in the scene arena ONCE: every
/// draw binds the same offset, the arena carries one copy,
/// and the picture is the bank's colour. The same bytes in
/// distinct allocations still place per draw, so the dedup
/// keys on identity, never on content.
#[test]
fn shared_sa_banks_place_once_in_the_scene_arena() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let (vprog, fprog) = uniform_pair();
    let mut sa = vec![0u8; 128];
    for (i, value) in [0.0f32, 1.0, 0.0, 1.0].into_iter().enumerate() {
        sa[64 + i * 4..68 + i * 4].copy_from_slice(&value.to_le_bytes());
    }
    let shared: Arc<[u8]> = sa.clone().into();
    let make = |vert: Arc<[u8]>, frag: Arc<[u8]>| {
        let mut d = draw([1.0, 0.0, 0.0, 1.0]);
        let gxp = d.gxp.as_mut().expect("gxp");
        gxp.vprog = vprog.clone().into();
        gxp.fprog = fprog.clone().into();
        gxp.vert_sa = vert;
        gxp.frag_sa = frag;
        d
    };
    let intent = PassIntent {
        retain_depth_sample: false,
        readback: true,
        retain_colour: false,
        adopt_colour: false,
        scale: 1,
    };
    let shared_scene = scene(vec![
        make(shared.clone(), shared.clone()),
        make(shared.clone(), shared.clone()),
        make(shared.clone(), shared.clone()),
    ]);
    let planned = renderer
        .plan_scene(
            &device,
            &shared_scene,
            ColourStart::Clear([0.0; 4]),
            intent,
            &Vec::new(),
            &Vec::new(),
        )
        .expect("shared SA scene plans");
    let sa_offsets: Vec<Vec<u64>> = planned
        .draws
        .iter()
        .map(|d| {
            d.uniforms
                .iter()
                .filter(|binding| binding.binding == 0 && binding.set < 2)
                .map(|binding| binding.offset)
                .collect()
        })
        .collect();
    assert_eq!(sa_offsets.len(), 3);
    assert!(
        sa_offsets.iter().all(|o| o == &sa_offsets[0]),
        "shared SA bank placed per draw: {sa_offsets:?}"
    );
    // One bank, one placement: both stages name the same
    // allocation at the same declared extent.
    assert_eq!(sa_offsets[0].len(), 2);
    assert_eq!(sa_offsets[0][0], sa_offsets[0][1]);
    // Arena families exact: geometry per draw (packed
    // 48 + zero vertex 16 + indices 12), one SA bank,
    // one shared depth block, no windows, and the five
    // families sum to the arena whole.
    let sa_range = planned.draws[0]
        .uniforms
        .iter()
        .find(|binding| binding.set == 0 && binding.binding == 0)
        .map(|binding| binding.range)
        .expect("vertex SA binding");
    assert_eq!(planned.arena_bytes.geometry, 3 * 76);
    assert_eq!(planned.arena_bytes.sa, sa_range);
    assert_eq!(planned.arena_bytes.window, 0);
    assert_eq!(planned.arena_bytes.depth, 112);
    assert_eq!(planned.arena_bytes.total(), planned.arena.len() as u64);
    let shared_arena = planned.arena.len();
    drop(planned);
    // Distinct allocations of the same bytes place per draw:
    // identity is the proof, content is never compared.
    let distinct_scene = scene(vec![
        make(sa.clone().into(), sa.clone().into()),
        make(sa.clone().into(), sa.clone().into()),
        make(sa.clone().into(), sa.clone().into()),
    ]);
    let planned = renderer
        .plan_scene(
            &device,
            &distinct_scene,
            ColourStart::Clear([0.0; 4]),
            intent,
            &Vec::new(),
            &Vec::new(),
        )
        .expect("distinct SA scene plans");
    assert_eq!(planned.arena_bytes.sa, 6 * sa_range);
    assert_eq!(planned.arena_bytes.depth, 112);
    assert_eq!(planned.arena_bytes.total(), planned.arena.len() as u64);
    assert!(
        planned.arena.len() > shared_arena,
        "distinct SA allocations deduped by content: {} vs {shared_arena}",
        planned.arena.len()
    );
    drop(planned);
    // And the shared placement draws the bank's colour.
    let pixels = drawn(
        renderer
            .draw_scene(&device, &shared_scene, [0.0, 0.0, 0.0, 1.0])
            .expect("shared SA scene draws"),
    );
    assert_eq!(texel(&pixels, 0, 0), [0, 255, 0, 255]);
}

/// A stage's SA bank probes the scene's dedup map
/// once, hit or miss: the logged chain's banks are
/// distinct allocations a draw (no sa-dedup hits), so
/// every bank missed the lookup and then hashed its
/// identity key a second time to insert the placement
/// the lookup had just proved absent - two SipHash
/// probes of one key a stage a draw in plan rest. A
/// shared bank still dedups exact, and distinct
/// allocations of one content still place apart.
/// Hosts without Vulkan skip.
#[test]
fn sa_bank_probes_the_dedup_map_once_a_stage() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let (vprog, fprog) = uniform_pair();
    let make = |vert: Arc<[u8]>, frag: Arc<[u8]>| {
        let mut d = draw([1.0, 0.0, 0.0, 1.0]);
        let gxp = d.gxp.as_mut().expect("gxp");
        gxp.vprog = vprog.clone().into();
        gxp.fprog = fprog.clone().into();
        gxp.vert_sa = vert;
        gxp.frag_sa = frag;
        d
    };
    let intent = PassIntent {
        retain_depth_sample: false,
        readback: true,
        retain_colour: false,
        adopt_colour: false,
        scale: 1,
    };
    let plan = |renderer: &mut GxmSceneRenderer, draws: Vec<GxmDraw>| {
        renderer
            .plan_scene(
                &device,
                &scene(draws),
                ColourStart::Clear([0.0; 4]),
                intent,
                &Vec::new(),
                &Vec::new(),
            )
            .expect("scene plans")
    };
    let sa_offsets = |planned: &PlannedScene| -> Vec<Vec<u64>> {
        planned
            .draws
            .iter()
            .map(|d| {
                d.uniforms
                    .iter()
                    .filter(|binding| binding.binding == 0 && binding.set < 2)
                    .map(|binding| binding.offset)
                    .collect()
            })
            .collect()
    };
    // Distinct allocations a stage a draw, the logged
    // shape: six banks, six probes, six placements,
    // no dedup hit.
    let bank = || -> Arc<[u8]> { vec![0u8; 128].into() };
    reset_sa_probes();
    let planned = plan(
        &mut renderer,
        vec![
            make(bank(), bank()),
            make(bank(), bank()),
            make(bank(), bank()),
        ],
    );
    assert_eq!(sa_probe_count(), 6, "one probe a distinct bank");
    assert_eq!(planned.sa_dedup_hits, 0);
    let offsets = sa_offsets(&planned);
    assert!(offsets.iter().all(|o| o.len() == 2 && o[0] != o[1]));
    assert_ne!(offsets[0], offsets[1]);
    assert_ne!(offsets[1], offsets[2]);
    drop(planned);
    // One allocation both stages and every draw: six
    // stage banks, six probes, one placement, five
    // dedup hits.
    let shared = bank();
    reset_sa_probes();
    let planned = plan(
        &mut renderer,
        vec![
            make(shared.clone(), shared.clone()),
            make(shared.clone(), shared.clone()),
            make(shared.clone(), shared.clone()),
        ],
    );
    assert_eq!(sa_probe_count(), 6, "one probe a shared bank");
    assert_eq!(planned.sa_dedup_hits, 5);
    let offsets = sa_offsets(&planned);
    assert!(
        offsets.iter().all(|o| o == &offsets[0] && o[0] == o[1]),
        "shared SA bank placed per draw: {offsets:?}"
    );
}

/// Draws sharing one captured memory-window allocation
/// under one spec place its packed block once, and draws
/// whose depth blocks are identical place that block
/// once: every draw binds the same offset, the arena
/// carries one copy, and the picture is exact. Distinct
/// window allocations, a different guest address, a
/// different depth word and a different program pair
/// (whose clip patch may rewrite the sign) still place
/// apart. Hosts without Vulkan skip.
#[test]
fn shared_windows_and_depth_blocks_place_once_in_the_scene_arena() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let intent = PassIntent {
        retain_depth_sample: false,
        readback: true,
        retain_colour: false,
        adopt_colour: false,
        scale: 1,
    };
    let plan = |renderer: &mut GxmSceneRenderer, draws: Vec<GxmDraw>| {
        renderer
            .plan_scene(
                &device,
                &scene(draws),
                ColourStart::Clear([0.0; 4]),
                intent,
                &Vec::new(),
                &Vec::new(),
            )
            .expect("scene plans")
    };
    let window_offsets = |planned: &PlannedScene| -> Vec<u64> {
        planned
            .draws
            .iter()
            .filter_map(|d| {
                d.uniforms
                    .iter()
                    .find(|binding| binding.binding == 1)
                    .map(|binding| binding.offset)
            })
            .collect()
    };
    let mut bytes = vec![0u8; 64];
    for (i, value) in [0.0f32, 1.0, 0.0, 1.0].into_iter().enumerate() {
        bytes[i * 4..i * 4 + 4].copy_from_slice(&value.to_le_bytes());
    }
    let shared: Arc<[u8]> = bytes.clone().into();
    let window_draw = |captured: Arc<[u8]>| {
        let mut d = draw([1.0, 0.0, 0.0, 1.0]);
        let gxp = d.gxp.as_mut().expect("gxp");
        gxp.vprog = mem_vertex_program().into();
        gxp.mem_windows = vec![(0x8000, captured)];
        d
    };
    let shared_scene = scene(vec![
        window_draw(shared.clone()),
        window_draw(shared.clone()),
        window_draw(shared.clone()),
    ]);
    reset_window_probes();
    let planned = plan(&mut renderer, shared_scene.draws.clone());
    // One miss probing the early lookup and the entry it
    // places through, then one probe a dedup hit: the
    // phone logs 103-117 such hits a chain, and a miss
    // re-probing get, entry and get_mut pays three.
    assert_eq!(window_probe_count(), 4, "window probes, shared");
    let offsets = window_offsets(&planned);
    assert_eq!(offsets.len(), 3);
    assert!(
        offsets.iter().all(|o| *o == offsets[0]),
        "shared window placed per draw: {offsets:?}"
    );
    assert_eq!(planned.arena_bytes.window, 80);
    assert_eq!(planned.window_dedup_hits, 2);
    assert_eq!(planned.window_dedup_bytes, 2 * 80);
    assert_eq!(planned.arena_bytes.total(), planned.arena.len() as u64);
    drop(planned);
    // Distinct allocations of the same bytes place apart,
    // two probes a miss and no third to fetch the bucket
    // the entry already opened.
    reset_window_probes();
    let planned = plan(
        &mut renderer,
        vec![
            window_draw(bytes.clone().into()),
            window_draw(bytes.clone().into()),
            window_draw(bytes.clone().into()),
        ],
    );
    assert_eq!(window_probe_count(), 6, "window probes, distinct");
    let offsets = window_offsets(&planned);
    assert!(offsets[0] != offsets[1] && offsets[1] != offsets[2]);
    assert_eq!(planned.arena_bytes.window, 3 * 80);
    drop(planned);
    // The same allocation at a different guest address
    // packs a different header: placed apart.
    let mut fragment_window = draw([1.0, 0.0, 0.0, 1.0]);
    {
        let gxp = fragment_window.gxp.as_mut().expect("gxp");
        gxp.fprog = mem_fragment_program().into();
        gxp.frag_mem_windows = vec![(0x9000, shared.clone())];
    }
    let planned = plan(
        &mut renderer,
        vec![window_draw(shared.clone()), fragment_window],
    );
    let offsets = window_offsets(&planned);
    assert_eq!(offsets.len(), 2);
    assert_ne!(offsets[0], offsets[1]);
    assert_eq!(planned.arena_bytes.window, 2 * 80);
    drop(planned);
    // And the shared placement draws the window's colour.
    let pixels = drawn(
        renderer
            .draw_scene(&device, &shared_scene, [0.0, 0.0, 0.0, 1.0])
            .expect("shared window scene draws"),
    );
    assert_eq!(texel(&pixels, 0, 0), [0, 255, 0, 255]);

    // Identical depth blocks place once.
    let red = draw([1.0, 0.0, 0.0, 1.0]);
    let depth_scene = scene(vec![red.clone(), red.clone(), red.clone()]);
    let planned = plan(&mut renderer, depth_scene.draws.clone());
    let offsets: Vec<u64> = planned.draws.iter().map(|d| d.depth_block_offset).collect();
    assert!(
        offsets.iter().all(|o| *o == offsets[0]),
        "identical depth block placed per draw: {offsets:?}"
    );
    assert_eq!(planned.arena_bytes.depth, 112);
    assert_eq!(planned.depth_dedup_hits, 2);
    assert_eq!(planned.depth_dedup_bytes, 2 * 112);
    assert_eq!(planned.arena_bytes.total(), planned.arena.len() as u64);
    drop(planned);
    // A different depth word places apart.
    let mut shifted = red.clone();
    shifted.gxp.as_mut().expect("gxp").viewport[4] = 0.25;
    let planned = plan(&mut renderer, vec![red.clone(), shifted]);
    assert_ne!(
        planned.draws[0].depth_block_offset,
        planned.draws[1].depth_block_offset
    );
    assert_eq!(planned.arena_bytes.depth, 2 * 112);
    drop(planned);
    // Identical words under a different program pair
    // place apart: the clip patch may rewrite one sign.
    let (vprog, fprog) = uniform_pair();
    let mut other_pair = red.clone();
    {
        let gxp = other_pair.gxp.as_mut().expect("gxp");
        gxp.vprog = vprog.into();
        gxp.fprog = fprog.into();
    }
    let planned = plan(&mut renderer, vec![red.clone(), other_pair]);
    assert_ne!(
        planned.draws[0].depth_block_offset,
        planned.draws[1].depth_block_offset
    );
    assert_eq!(planned.arena_bytes.depth, 2 * 112);
    drop(planned);
    let pixels = drawn(
        renderer
            .draw_scene(&device, &depth_scene, [0.0, 0.0, 0.0, 1.0])
            .expect("shared depth scene draws"),
    );
    assert_eq!(texel(&pixels, 0, 0), [255, 0, 0, 255]);
}

/// A draw state repeated in a scene probes the
/// depth-block dedup map once: the block's head, pair
/// and viewport verdict are the state's own, so a
/// repeat at the same texture biases spells the key
/// the first draw already probed - a 28-word SipHash
/// key a draw in plan rest. A different bias tail
/// under one state, and a different state spelling
/// one block, still probe and dedup exact. Hosts
/// without Vulkan skip.
#[test]
fn repeated_draw_state_probes_depth_block_once() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let intent = PassIntent {
        retain_depth_sample: false,
        readback: true,
        retain_colour: false,
        adopt_colour: false,
        scale: 1,
    };
    let plan = |renderer: &mut GxmSceneRenderer, draws: Vec<GxmDraw>| {
        renderer
            .plan_scene(
                &device,
                &scene(draws),
                ColourStart::Clear([0.0; 4]),
                intent,
                &Vec::new(),
                &Vec::new(),
            )
            .expect("scene plans")
    };
    let offsets = |planned: &PlannedScene| -> Vec<u64> {
        planned.draws.iter().map(|d| d.depth_block_offset).collect()
    };
    // Ten repeats of one state: one probe, one
    // placement, nine dedup hits.
    let red = draw([1.0, 0.0, 0.0, 1.0]);
    reset_depth_probes();
    let planned = plan(&mut renderer, vec![red.clone(); 10]);
    assert_eq!(depth_probe_count(), 1, "one probe a repeated state");
    assert!(offsets(&planned).iter().all(|o| *o == offsets(&planned)[0]));
    assert_eq!(planned.arena_bytes.depth, 112);
    assert_eq!(planned.depth_dedup_hits, 9);
    drop(planned);
    // A different state spelling the same block still
    // probes, and the map dedups it exact.
    let mut restencilled = red.clone();
    restencilled.gxp.as_mut().expect("gxp").stencil[6] = 5;
    reset_depth_probes();
    let planned = plan(&mut renderer, vec![red.clone(), restencilled, red.clone()]);
    assert_eq!(depth_probe_count(), 2, "one probe a distinct state");
    assert_eq!(offsets(&planned)[0], offsets(&planned)[1]);
    assert_eq!(offsets(&planned)[0], offsets(&planned)[2]);
    assert_eq!(planned.arena_bytes.depth, 112);
    assert_eq!(planned.depth_dedup_hits, 2);
    drop(planned);
    // One state at two bias tails places apart, each
    // tail probing once however often it repeats.
    let textured = textured_draw(2, 0.0, 1.0);
    let biased = |bias: f32| {
        let mut d = textured.clone();
        Arc::make_mut(&mut d.gxp.as_mut().expect("gxp").textures)[0].lod_bias = bias;
        d
    };
    reset_depth_probes();
    let planned = plan(&mut renderer, vec![biased(1.0), biased(2.0), biased(1.0)]);
    assert_eq!(depth_probe_count(), 2, "one probe a bias tail");
    assert_ne!(offsets(&planned)[0], offsets(&planned)[1]);
    assert_eq!(offsets(&planned)[0], offsets(&planned)[2]);
    assert_eq!(planned.arena_bytes.depth, 2 * 112);
    assert_eq!(planned.depth_dedup_hits, 1);
}

/// A sampler state repeated in a scene probes the
/// sampler index once: the key is a bound texture's
/// filter, address modes, LOD floor, chain length and
/// anisotropy alone, so every draw binding that state
/// re-hashed an eight-field SipHash key a texture in
/// plan rest. A different state still probes and
/// creates apart, and every repeat stamps the
/// eviction tick its probe stamped - a refusal after
/// repeats leaves the last repeat's tick standing.
/// Hosts without Vulkan skip.
#[test]
fn repeated_sampler_state_probes_index_once_a_scene() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let intent = PassIntent {
        retain_depth_sample: false,
        readback: true,
        retain_colour: false,
        adopt_colour: false,
        scale: 1,
    };
    let plan = |renderer: &mut GxmSceneRenderer, draws: Vec<GxmDraw>| {
        renderer.plan_scene(
            &device,
            &scene(draws),
            ColourStart::Clear([0.0; 4]),
            intent,
            &Vec::new(),
            &Vec::new(),
        )
    };
    let samplers = |planned: &PlannedScene| -> Vec<vk::Sampler> {
        planned
            .draws
            .iter()
            .map(|d| d.textures[0].sampler)
            .collect()
    };
    // Ten repeats of one state: one probe, one
    // creation, one sampler bound ten times.
    reset_sampler_probes();
    let planned = plan(&mut renderer, vec![textured_draw(2, 0.0, 1.0); 10])
        .expect("repeated sampler scene plans");
    assert_eq!(sampler_probe_count(), 1, "one probe a repeated state");
    assert!(samplers(&planned).iter().all(|s| *s == samplers(&planned)[0]));
    assert_eq!(renderer.state.samplers_created, 1);
    drop(planned);
    // Two states alternating probe once each, however
    // often each repeats, and bind apart exact.
    reset_sampler_probes();
    let planned = plan(
        &mut renderer,
        vec![
            textured_draw(2, 0.0, 1.0),
            textured_draw(3, 0.0, 1.0),
            textured_draw(2, 0.0, 1.0),
            textured_draw(3, 0.0, 1.0),
        ],
    )
    .expect("alternating sampler scene plans");
    assert_eq!(sampler_probe_count(), 2, "one probe a distinct state");
    let bound = samplers(&planned);
    assert_eq!(bound[0], bound[2]);
    assert_eq!(bound[1], bound[3]);
    assert_ne!(bound[0], bound[1]);
    assert_eq!(renderer.state.samplers_created, 2);
    assert_eq!(
        renderer.state.mirror_clamp_exact,
        u64::from(device.sampler_mirror_clamp_to_edge())
    );
    assert_eq!(
        renderer.state.mirror_clamp_fallback,
        u64::from(!device.sampler_mirror_clamp_to_edge())
    );
    drop(planned);
    // A refusal after repeats: the unknown address
    // mode refuses whole, and the repeated state's
    // eviction tick is its last repeat's, newer than
    // the state probed before it.
    reset_sampler_probes();
    let refused = plan(
        &mut renderer,
        vec![
            textured_draw(3, 0.0, 1.0),
            textured_draw(2, 0.0, 1.0),
            textured_draw(2, 0.0, 1.0),
            textured_draw(9, 0.0, 1.0),
        ],
    );
    assert!(refused.is_err(), "unknown address mode refuses");
    assert_eq!(sampler_probe_count(), 2, "repeats before a refusal");
    let tick_of = |addr_u: u32| {
        renderer
            .state
            .samplers
            .iter()
            .find(|(key, _, _)| key.addr_u == addr_u)
            .map(|(_, _, last_used)| *last_used)
            .expect("sampler held")
    };
    assert!(
        tick_of(2) > tick_of(3),
        "last repeat stamps the eviction tick: {} vs {}",
        tick_of(2),
        tick_of(3)
    );
    assert_eq!(renderer.state.samplers_created, 2);
}

/// Mirror clamp far past either edge saturates at
/// the far texel where creation enabled it, and wraps
/// to the near texel under the mirrored-repeat
/// fallback where it did not. Either spelling is
/// valid whole on the device that granted it.
#[test]
fn mirror_clamp_pixels_follow_the_enabled_device_mode() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let exact = device.sampler_mirror_clamp_to_edge();
    for uv in [-1.75, 1.75] {
        let pixels = drawn(
            renderer
                .draw_scene(
                    &device,
                    &scene(vec![textured_draw(3, uv, uv)]),
                    [0.0, 0.0, 1.0, 1.0],
                )
                .expect("mirror clamp scene draws"),
        );
        let want = if exact {
            [0, 255, 0, 255]
        } else {
            [255, 0, 0, 255]
        };
        assert!(
            pixels.chunks_exact(4).all(|pixel| pixel == want),
            "u={uv} exact={exact} pixels {pixels:?}"
        );
    }
    assert_eq!(renderer.state.mirror_clamp_exact, u64::from(exact));
    assert_eq!(renderer.state.mirror_clamp_fallback, u64::from(!exact));
}

/// Pipeline variants of one linked program - blend state,
/// then depth write - are separate pipelines over one
/// SPIR-V translation: the words depend on the program,
/// the depth-clamp spelling and the destination-input
/// shape alone, never on blend or depth state. The split
/// counters name each outcome. Hosts without Vulkan skip.
#[test]
fn pipeline_variants_share_one_spirv_translation() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];

    // Base and blend variants in one scene: two pipelines,
    // one translation, the blended pixel exact.
    let mut blended = draw([0.0, 1.0, 0.0, 0.5]);
    blended.gxp.as_mut().expect("gxp").blend_state = [15, 1, 1, 4, 5, 4, 5];
    let pixels = drawn(
        renderer
            .draw_scene(
                &device,
                &scene(vec![draw([1.0, 0.0, 0.0, 1.0]), blended]),
                clear,
            )
            .expect("blend variant scene"),
    );
    assert_eq!(texel(&pixels, 0, 0), [127, 128, 0, 191]);
    let stats = renderer.state.pipeline.stats;
    assert_eq!((stats.hits, stats.misses), (0, 2));
    assert_eq!((stats.spirv_hits, stats.spirv_new), (1, 1));
    assert!(!stats.naga.is_zero() && !stats.driver_create.is_zero());

    // A depth variant is a third pipeline over the same
    // words; its picture is the base picture exact.
    let mut depth_variant = draw([1.0, 0.0, 0.0, 1.0]);
    depth_variant.gxp.as_mut().expect("gxp").depth_write = false;
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![depth_variant]), clear)
            .expect("depth variant scene"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [255, 0, 0, 255]));
    let stats = renderer.state.pipeline.stats;
    assert_eq!((stats.hits, stats.misses), (0, 3));
    assert_eq!((stats.spirv_hits, stats.spirv_new), (2, 1));

    // The base variant again is a pipeline hit whole: no
    // miss, no translation.
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![draw([1.0, 0.0, 0.0, 1.0])]), clear)
            .expect("base variant again"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [255, 0, 0, 255]));
    let stats = renderer.state.pipeline.stats;
    assert_eq!((stats.hits, stats.misses), (1, 3));
    assert_eq!((stats.spirv_hits, stats.spirv_new), (2, 1));

    // The spellings that do divide the words each
    // translate once: destination input none, single and
    // multisample, and the depth-clamp spelling over the
    // single destination shape. A repeat of a spelling
    // is a hit serving the identical module.
    let vprog: Arc<[u8]> = vertex_program().into();
    let fprog: Arc<[u8]> = dest_fragment().into();
    let dest_linked = vitars_shader::link_programs_memo_arc(
        &vprog,
        &fprog,
        vitars_shader::LinkOptions {
            dual_source: false,
            raw_units: 0,
            raw64_output: false,
            dest_multisampled: false,
            guest_attrs: std::sync::Arc::default(),
            colour_output_masked_off: false,
            alpha_to_red: false,
            zero_bias_units: 0,
            patched_against: None,
        },
    )
    .expect("destination pair links");
    let before = renderer.state.pipeline.stats;
    let plain = renderer.state.pipeline.spirv_module(
        device.handle(),
        &mut renderer.state.cache_tick,
        &dest_linked,
        false,
        DestInput::None,
        false,
    )
        .expect("plain module");
    let single = renderer.state.pipeline.spirv_module(
        device.handle(),
        &mut renderer.state.cache_tick,
        &dest_linked,
        false, DestInput::Single,
        false,
    )
        .expect("single destination module");
    let multi = renderer.state.pipeline.spirv_module(
        device.handle(),
        &mut renderer.state.cache_tick,
        &dest_linked,
        false, DestInput::Multisample,
        false,
    )
        .expect("multisample destination module");
    let clamped = renderer.state.pipeline.spirv_module(
        device.handle(),
        &mut renderer.state.cache_tick,
        &dest_linked,
        true, DestInput::Single,
        false,
    )
        .expect("depth-clamp module");
    let stats = renderer.state.pipeline.stats;
    assert_eq!(stats.spirv_new, before.spirv_new + 4);
    assert_eq!(stats.spirv_hits, before.spirv_hits);
    assert_ne!(plain, single);
    assert_ne!(single, multi);
    assert_ne!(single, clamped);
    let again = renderer.state.pipeline.spirv_module(
        device.handle(),
        &mut renderer.state.cache_tick,
        &dest_linked,
        false, DestInput::Single,
        false,
    )
        .expect("single destination module again");
    assert_eq!(single, again);
    let stats = renderer.state.pipeline.stats;
    assert_eq!(stats.spirv_new, before.spirv_new + 4);
    assert_eq!(stats.spirv_hits, before.spirv_hits + 1);
}

/// The refusal families a guest descriptor alone decides
/// are named whole through the public seam: each scene
/// below is the drawn fixture with one guest fact changed
/// to a shape this renderer cannot spell exactly, and the
/// outcome names that fact's family, never a neighbour.
/// (ClipFixup and DiagnosticKnob have no such scene: the
/// linker always spells the clip assignment the fixup
/// rewrites, and the diagnostic judgement is cached for
/// the process, so neither can be staged honestly here.)
#[test]
fn refusal_families_are_named_through_the_scene_seam() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else {
        return;
    };
    let clear = [0.0, 0.0, 0.0, 1.0];
    let refused = |scene: RenderScene| {
        let mut renderer = GxmSceneRenderer::new(&device);
        match renderer.draw_scene(&device, &scene, clear) {
            Ok(GxmSceneOutcome::Ineligible(reason)) => reason,
            Ok(GxmSceneOutcome::Drawn(_)) => panic!("scene drew, expected a refusal"),
            Err(error) => panic!("scene errored, expected a refusal: {error}"),
        }
    };

    // A guest attribute format past the formats fed here.
    let mut unknown_attr = draw([1.0, 0.0, 0.0, 1.0]);
    Arc::make_mut(&mut unknown_attr.gxp.as_mut().expect("gxp").attributes)[0].gxm_format = 11;
    assert_eq!(
        refused(scene(vec![unknown_attr])),
        IneligibleReason::Attribute
    );

    // An index count naming more indices than the bytes carry.
    let mut short_indices = draw([1.0, 0.0, 0.0, 1.0]);
    short_indices.gxp.as_mut().expect("gxp").index_count = 6;
    assert_eq!(
        refused(scene(vec![short_indices])),
        IneligibleReason::Index
    );

    // A viewport rectangle past every device's bounds.
    let mut wide_viewport = draw([1.0, 0.0, 0.0, 1.0]);
    wide_viewport.gxp.as_mut().expect("gxp").viewport =
        [20000.0, 20000.0, 20000.0, -20000.0, 0.5, 0.5];
    wide_viewport.viewport = wide_viewport.gxp.as_ref().expect("gxp").viewport;
    assert_eq!(
        refused(scene(vec![wide_viewport])),
        IneligibleReason::Viewport
    );

    // A colour target past the device's framebuffer extent.
    let mut huge_target = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    let target = huge_target.target.as_mut().expect("target");
    target.width = 1_000_000;
    target.stride_px = 1_000_000;
    assert_eq!(refused(huge_target), IneligibleReason::ResourceLimit);

    // A vertex program that is not a program at all: the
    // pair does not link.
    let mut unlinked = draw([1.0, 0.0, 0.0, 1.0]);
    unlinked.gxp.as_mut().expect("gxp").vprog = vec![0u8; 64].into();
    assert_eq!(refused(scene(vec![unlinked])), IneligibleReason::LinkFailed);

    // A three-coordinate vertex sampler the container does
    // not declare cube: a volume read in the vertex stage.
    let mut volume_vertex = textured_draw(2, 0.0, 1.0);
    {
        let gxp = volume_vertex.gxp.as_mut().expect("gxp");
        gxp.vprog = sampler_vertex_program_coords(3, false).into();
        gxp.fprog = colour_fragment().into();
        gxp.vertex_textures = gxp.textures.clone();
        gxp.textures = Arc::from([]);
    }
    assert_eq!(
        refused(scene(vec![volume_vertex])),
        IneligibleReason::VertexSampler
    );

    // A depth-only pass whose fragment reads the
    // destination colour and kills, so its body cannot be
    // elided and no colour attachment stands for the read.
    let mut dest_kill = draw([1.0, 0.0, 0.0, 1.0]);
    dest_kill.gxp.as_mut().expect("gxp").fprog = dest_kill_fragment().into();
    let mut depth_only = scene(vec![dest_kill]);
    depth_only.target = None;
    depth_only.depth_addr = 0x4000;
    depth_only.stencil_addr = 0x5000;
    depth_only.depth_extent = Some((8, 4));
    depth_only.zls_control = 0x0006_6000 | 0x4;
    assert_eq!(
        refused(depth_only),
        IneligibleReason::DestinationBlend
    );
}
