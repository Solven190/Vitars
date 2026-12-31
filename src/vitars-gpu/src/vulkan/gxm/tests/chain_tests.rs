use super::*;

#[test]
fn chain_readbacks_name_only_final_and_small_writebacks() {
    let at = |addr: u32, width: u32, height: u32| {
        let mut pass = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
        let target = pass.target.as_mut().expect("target");
        target.data_addr = addr;
        target.width = width;
        target.height = height;
        target.stride_px = width;
        pass
    };
    // No cap: the final picture alone crosses.
    let chain = [at(0x1000, 8, 4), at(0x2000, 8, 4), at(0x3000, 8, 4)];
    assert_eq!(chain_readbacks(&chain, 0), [false, false, true]);
    // A cap covering each target names every latest surface.
    assert_eq!(chain_readbacks(&chain, 32), [true, true, true]);
    // A superseded surface at one address does not read
    // back behind its replacement; the replacement does.
    let chain = [at(0x1000, 8, 4), at(0x1000, 8, 4), at(0x3000, 8, 4)];
    assert_eq!(chain_readbacks(&chain, 32), [false, true, true]);
    // A large target painting only a small clipped region
    // is a region writeback candidate; painting it whole
    // is not.
    let mut strip = draw([0.0, 1.0, 0.0, 1.0]);
    strip.region_clip = RegionClip {
        mode: RegionClip::OUTSIDE,
        rect: [0, 0, 7, 3],
    };
    let mut large = scene(vec![strip]);
    {
        let target = large.target.as_mut().expect("target");
        target.width = 720;
        target.height = 408;
        target.stride_px = 720;
    }
    let chain = [large, at(0x3000, 8, 4)];
    assert_eq!(chain_readbacks(&chain, 32), [true, true]);
    let mut whole = at(0x1000, 720, 408);
    whole.draws[0].gxp.as_mut().expect("gxp").viewport = [360.0, 360.0, 204.0, -204.0, 0.5, 0.5];
    whole.draws[0].viewport = [360.0, 360.0, 204.0, -204.0, 0.5, 0.5];
    let chain = [whole, at(0x3000, 8, 4)];
    assert_eq!(chain_readbacks(&chain, 32), [false, true]);
    // A fixed-function draw carries its viewport on the draw
    // itself; a small one is a region candidate too.
    let mut fixed = at(0x1000, 720, 408);
    fixed.draws[0].gxp = None;
    fixed.draws[0].viewport = [4.0, 4.0, 2.0, -2.0, 0.5, 0.5];
    let chain = [fixed, at(0x3000, 8, 4)];
    assert_eq!(chain_readbacks(&chain, 32), [true, true]);
}

#[test]
fn chain_retains_name_standing_and_later_read_surfaces() {
    let mut final_pass = scene(vec![draw([0.0, 1.0, 0.0, 1.0])]);
    final_pass.target.as_mut().expect("target").data_addr = 0x3000;
    // A depth store over its own colour supersedes the
    // surface: unread behind it, no image is retained.
    let mut stored = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    stored.depth_addr = 0x1000;
    stored.zls_control = 0x4;
    assert_eq!(
        chain_retains(&[stored.clone(), final_pass.clone()]),
        [false, true]
    );
    // A later pass sampling the superseded surface reads
    // it, so its image is retained for the sample.
    let mut reader_draw = textured_draw(2, 0.0, 1.0);
    {
        let tex = &mut Arc::make_mut(&mut reader_draw.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x1000;
        tex.width = 8;
        tex.height = 4;
        tex.row_bytes = 32;
        tex.guest_bytes_unwritten = true;
    }
    let mut reader = scene(vec![reader_draw]);
    reader.target.as_mut().expect("target").data_addr = 0x3000;
    assert_eq!(chain_retains(&[stored, reader]), [true, true]);
    // Standing surfaces retain whether or not a later pass
    // reads them: the next frame composes onto them.
    let first = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    assert_eq!(chain_retains(&[first, final_pass]), [true, true]);
}

#[test]
fn colour_store_unread_names_only_the_unretained_unread_pass() {
    // The chain judgement the counter composes: a pass a
    // depth store superseded, which no later pass reads
    // and no writeback names, stores its colour for no
    // reader; the final pass retains and reads back, so
    // its store is read twice over.
    let mut final_pass = scene(vec![draw([0.0, 1.0, 0.0, 1.0])]);
    final_pass.target.as_mut().expect("target").data_addr = 0x3000;
    let mut stored = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    stored.depth_addr = 0x1000;
    stored.zls_control = 0x4;
    let chain = [stored, final_pass];
    let retains = chain_retains(&chain);
    let readbacks = chain_readbacks(&chain, 0);
    assert_eq!(retains, [false, true]);
    assert_eq!(readbacks, [false, true]);
    let unread: Vec<bool> = retains
        .iter()
        .zip(&readbacks)
        .map(|(retain, readback)| colour_store_unread(false, *retain, *readback))
        .collect();
    assert_eq!(unread, [true, false]);
    // A writeback alone reads the store, a retention alone
    // reads it, and a depth-only pass stores no colour
    // however its other flags stand.
    assert!(!colour_store_unread(false, false, true));
    assert!(!colour_store_unread(false, true, false));
    assert!(!colour_store_unread(true, false, false));
    assert!(colour_store_unread(false, false, false));
}

#[test]
fn unread_attachments_are_spelled_depthless_and_discard_store() {
    let depth = vk::Format::D32_SFLOAT;
    let colour = ColourKind::Unorm8;
    // Depth no reader touches: no depth attachment at
    // all, colour alone at one sample.
    let attachments =
        pass_attachments(depth, colour, 1, false, false, false, false, false, true, true);
    assert_eq!(attachments.len(), 1);
    assert_eq!(attachments[0].format, colour.format());
    assert_eq!(attachments[0].store_op, vk::AttachmentStoreOp::STORE);
    // Colour no reader touches: the store discards.
    let attachments =
        pass_attachments(depth, colour, 1, false, false, false, false, false, false, false);
    assert_eq!(attachments.len(), 2);
    assert_eq!(attachments[0].store_op, vk::AttachmentStoreOp::DONT_CARE);
    // Multisampled and depthless: colour samples and the
    // resolve target, both discarding where unread, and
    // the samples still store under preserve (a split or
    // expansion reads them) while the resolve discards.
    let attachments =
        pass_attachments(depth, colour, 4, false, false, false, false, false, true, false);
    assert_eq!(attachments.len(), 2);
    assert_eq!(attachments[0].samples, vk::SampleCountFlags::TYPE_4);
    assert_eq!(attachments[0].store_op, vk::AttachmentStoreOp::DONT_CARE);
    assert_eq!(attachments[1].samples, vk::SampleCountFlags::TYPE_1);
    assert_eq!(attachments[1].store_op, vk::AttachmentStoreOp::DONT_CARE);
    let attachments =
        pass_attachments(depth, colour, 4, false, false, false, true, false, true, false);
    assert_eq!(attachments[0].store_op, vk::AttachmentStoreOp::STORE);
    assert_eq!(attachments[1].store_op, vk::AttachmentStoreOp::DONT_CARE);
    // The ordinary spelling stands whole: colour and
    // depth, colour stored, depth discarded unstored.
    let attachments =
        pass_attachments(depth, colour, 1, false, false, false, false, false, false, true);
    assert_eq!(attachments.len(), 2);
    assert_eq!(attachments[0].store_op, vk::AttachmentStoreOp::STORE);
    assert_eq!(attachments[1].format, depth);
    assert_eq!(attachments[1].store_op, vk::AttachmentStoreOp::DONT_CARE);
}

#[test]
fn depthless_unread_pass_draws_beside_a_stored_final() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else {
        return;
    };
    // A red pass no draw tests depth in, superseded by
    // the next pass's depth store over its surface, so
    // neither its depth nor its colour store has a
    // reader; the final green pass stores and reads back
    // whole. Exact pixels, twice: the second round reuses
    // the pooled depthless set and its pipelines.
    let mut red = draw([1.0, 0.0, 0.0, 1.0]);
    {
        let gxp = red.gxp.as_mut().expect("gxp");
        gxp.depth_write = false;
        gxp.depth_func = 7 << 22;
    }
    let first = scene(vec![red]);
    let mut stored = scene(vec![draw([0.0, 0.0, 1.0, 1.0])]);
    stored.target.as_mut().expect("target").data_addr = 0x3000;
    stored.depth_addr = 0x1000;
    stored.zls_control = 0x0244_4000 | 0x4;
    let mut final_pass = scene(vec![draw([0.0, 1.0, 0.0, 1.0])]);
    final_pass.target.as_mut().expect("target").data_addr = 0x5000;
    let chain = [first, stored, final_pass];
    let mut renderer = GxmSceneRenderer::new(&device);
    // The depthless spelling alone, read back exact.
    let mut lone = draw([1.0, 0.0, 0.0, 1.0]);
    {
        let gxp = lone.gxp.as_mut().expect("gxp");
        gxp.depth_write = false;
        gxp.depth_func = 7 << 22;
    }
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![lone.clone()]), [0.0, 0.0, 0.0, 1.0])
            .expect("depthless scene"),
    );
    assert_eq!(texel(&pixels, 0, 0), [255, 0, 0, 255]);
    assert_eq!(texel(&pixels, 7, 3), [255, 0, 0, 255]);
    // Multisampled depthless: colour samples resolve
    // into attachment 1, no depth beside them.
    let mut sampled = scene(vec![lone]);
    {
        let target = sampled.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = true;
    }
    match renderer
        .draw_scene(&device, &sampled, [0.0, 0.0, 0.0, 1.0])
        .expect("depthless msaa scene")
    {
        GxmSceneOutcome::Drawn(pixels) => {
            assert_eq!(texel(&pixels, 0, 0), [255, 0, 0, 255]);
            assert_eq!(texel(&pixels, 7, 3), [255, 0, 0, 255]);
        }
        GxmSceneOutcome::Ineligible(IneligibleReason::TargetMsaa) => {
            eprintln!("device cannot carry msaa colour - skipping that arm");
        }
        GxmSceneOutcome::Ineligible(reason) => {
            panic!("depthless msaa scene refused: {}", reason.as_str())
        }
    }
    for round in 0..2 {
        let targets = chain_drawn(
            renderer
                .draw_chain(&device, &chain, [0.0, 0.0, 0.0, 1.0], 16)
                .expect("depthless chain"),
        );
        let last = targets.last().expect("final target");
        assert!(last.final_image.is_some(), "round {round}: no final image");
        let timing = &renderer.chain_timing;
        assert!(
            timing.depth_unused_passes >= 1,
            "round {round}: no depthless pass counted"
        );
        assert!(
            timing.colour_store_unread_passes >= 1,
            "round {round}: no unread colour store counted"
        );
    }
}

#[test]
fn unread_pass_with_two_self_refills_stores_its_resume_colour() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else {
        return;
    };
    // An unread single-sample pass cut twice by live
    // self windows: the second cut ends a resumed
    // segment and copies the colour attachment into the
    // next window, so the resumed pass must store its
    // colour even though no reader touches the pass's
    // final store. A driver may retain a discarded
    // attachment, so the variant spelled is the proof,
    // not the picture.
    let viewport = |draw: &mut GxmDraw, x: f32, width: f32| {
        let viewport = [x + width / 2.0, width / 2.0, 2.0, -2.0, 0.5, 0.5];
        draw.viewport = viewport;
        draw.gxp.as_mut().expect("gxp").viewport = viewport;
    };
    let mut writer = draw([1.0, 0.0, 0.0, 1.0]);
    viewport(&mut writer, 0.0, 4.0);
    let reader = || {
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
        reader
    };
    let first = scene(vec![writer, reader(), reader()]);
    // Superseded by the next pass's depth store over its
    // surface and read by no later pass, as in the
    // depthless chain above: its colour store is unread.
    let mut stored = scene(vec![draw([0.0, 0.0, 1.0, 1.0])]);
    stored.target.as_mut().expect("target").data_addr = 0x3000;
    stored.depth_addr = 0x1000;
    stored.zls_control = 0x0244_4000 | 0x4;
    let mut final_pass = scene(vec![draw([0.0, 1.0, 0.0, 1.0])]);
    final_pass.target.as_mut().expect("target").data_addr = 0x5000;
    let mut renderer = GxmSceneRenderer::new(&device);
    let targets = chain_drawn(
        renderer
            .draw_chain(
                &device,
                &[first, stored, final_pass],
                [0.0, 0.0, 0.0, 1.0],
                0,
            )
            .expect("unread self refill chain"),
    );
    assert!(targets.last().expect("final target").final_image.is_some());
    assert!(
        renderer.chain_timing.colour_store_unread_passes >= 1,
        "no unread colour store counted"
    );
    // The resumed variant loads colour and depth under
    // preserve; its last index is the colour store. The
    // storing spelling exists and the discarding one
    // was never created for this set.
    let set = renderer
        .state
        .render_passes
        .iter()
        .find(|passes| passes.samples == 1 && !passes.depth_only && !passes.depthless)
        .expect("single-sample pass set");
    for store_depth in 0..2 {
        assert!(
            set.passes[1][1][store_depth][1][0][0].is_none(),
            "resumed pass discards the colour the next cut copies"
        );
    }
    assert!(
        (0..2).any(|store_depth| set.passes[1][1][store_depth][1][0][1].is_some()),
        "resumed pass stores its colour"
    );
}

#[test]
fn direct_sample_is_exact_or_cpu() {
    let surface = TargetSurface {
        addr: 0x1000,
        width: 8,
        height: 4,
        stride_px: 8,
        format: 0,
        gamma: false,
    };
    let mut draw = textured_draw(2, 0.0, 1.0);
    let tex = &mut Arc::make_mut(&mut draw.gxp.as_mut().expect("gxp").textures)[0].tex;
    tex.data_addr = 0x1000;
    tex.width = 8;
    tex.height = 4;
    tex.base_format = 0x0c;
    tex.row_bytes = 32;
    tex.guest_bytes_unwritten = true;
    assert!(direct_sample(tex, &surface));
    // Gamma alone binds the opposite view of the same
    // texels, either way across.
    tex.gamma = true;
    assert!(direct_sample(tex, &surface));
    let mut srgb = surface;
    srgb.gamma = true;
    tex.gamma = false;
    assert!(direct_sample(tex, &srgb));
    // Each other inexactness keeps the CPU reconstruction:
    // pitch, a mip chain, a selector swizzle, a window.
    tex.row_bytes = 64;
    assert!(!direct_sample(tex, &surface));
    tex.row_bytes = 32;
    tex.levels = 2;
    assert!(!direct_sample(tex, &surface));
    tex.levels = 1;
    tex.swizzle = 0x1000;
    assert!(!direct_sample(tex, &surface));
    tex.swizzle = 0;
    tex.width = 4;
    assert!(!direct_sample(tex, &surface));
    // A raw64 surface sampled in its own word spelling
    // binds through a reinterpretation view; the crossed
    // spelling and the byte view reconstruct on the CPU.
    tex.width = 8;
    tex.row_bytes = 64;
    let mut raw = surface;
    raw.format = 0x0100_0000;
    tex.base_format = 0x1b;
    tex.texel = TexelSeam::Rgba16Float;
    assert!(direct_sample(tex, &raw));
    tex.base_format = 0x1e;
    tex.texel = TexelSeam::Rg32Float;
    assert!(!direct_sample(tex, &raw));
    raw.format = 0x1100_0000;
    assert!(direct_sample(tex, &raw));
    tex.base_format = 0x0c;
    tex.texel = TexelSeam::Rgba8;
    tex.width = 16;
    tex.row_bytes = 64;
    assert!(!direct_sample(tex, &raw));
    // A float surface sampled in its own spelling binds
    // its RGBA16F attachment whole: U2F10F10F10 (the
    // logged 0x9a fullscreen link), F11F11F10 and
    // SE5M9M9M9, whose alpha the view forces to one.
    // A crossed spelling, gamma, or a selector the
    // surface was not written under keeps the exact
    // conversion/reconstruction fallback.
    tex.width = 8;
    tex.row_bytes = 32;
    tex.gamma = false;
    tex.swizzle = 0;
    for (surface_format, base_format) in [
        (0x4100_0000, 0x9a),
        (0x2100_0000, 0x1a),
        (0x3100_0000, 0x19),
    ] {
        let mut float = surface;
        float.format = surface_format;
        tex.base_format = base_format;
        tex.texel = TexelSeam::Rgba16Float;
        assert!(direct_sample(tex, &float), "{base_format:#x}");
        tex.gamma = true;
        assert!(!direct_sample(tex, &float), "gamma {base_format:#x}");
        tex.gamma = false;
        tex.swizzle = 0x1000;
        assert!(!direct_sample(tex, &float), "selector {base_format:#x}");
        tex.swizzle = 0;
    }
    let mut float = surface;
    float.format = 0x4100_0000;
    tex.base_format = 0x1a;
    assert!(!direct_sample(tex, &float), "crossed float spelling");
    // The surface's own selector spelling binds whole:
    // encode and decode under one selector cancel, for
    // the byte and raw64 identities alike.
    let mut selected = surface;
    selected.format = 0x0010_0000;
    tex.base_format = 0x0c;
    tex.texel = TexelSeam::Rgba8;
    tex.swizzle = 0x1000;
    assert!(direct_sample(tex, &selected));
    tex.swizzle = 0;
    assert!(!direct_sample(tex, &selected));
}

#[test]
fn direct_bind_wins_over_a_neighbouring_priced_claim() {
    // The latest standing surface claims the descriptor
    // through its priced padding alone; the earlier
    // surface spells it exactly and no later tight row
    // touches it, so its image binds directly instead of
    // materialising through the overlay.
    let mut reader_draw = textured_draw(2, 0.0, 1.0);
    {
        let tex = &mut Arc::make_mut(&mut reader_draw.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x1000;
        tex.width = 8;
        tex.height = 4;
        tex.base_format = 0x0c;
        tex.row_bytes = 32;
        tex.guest_bytes_unwritten = true;
    }
    let mut reader = scene(vec![reader_draw]);
    reader.target.as_mut().expect("target").data_addr = 0x3000;
    let slot = |addr: u32, height: u32, stride_px: u32| {
        let mut slot = LiveColour::new(TargetSurface {
            addr,
            width: 8,
            height,
            stride_px,
            format: 0,
            gamma: false,
        });
        slot.gpu = Some(null_colour(8, height).reference(0));
        slot
    };
    let mut live = [slot(0x1000, 4, 8), slot(0x0fc0, 1, 64)];
    let (scene_out, direct) = substitute_rendered(
        &reader,
        &mut live,
        &mut RetainedTargets::new(),
        &|_| panic!("direct bind must not materialise"),
        &mut |_| false,
        ConvertSupport::default(),
        &[],
        &|_| Ok(None),
    )
    .expect("direct sample");
    assert!(matches!(scene_out, std::borrow::Cow::Borrowed(_)));
    assert_eq!(direct.len(), 1);
    assert!(matches!(direct[0].bind, SampleBind::Direct(_)));
}

#[test]
fn a_plane_spelling_at_a_colour_base_refuses_named() {
    // A U8 descriptor at a live colour surface's base
    // names that surface, not a stencil plane: where no
    // exact answer spells it, substitution refuses
    // instead of leaving the stale guest bytes standing.
    let mut reader_draw = textured_draw(2, 0.0, 1.0);
    {
        let tex = &mut Arc::make_mut(&mut reader_draw.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x1000;
        tex.width = 64;
        tex.height = 4;
        tex.base_format = 0x00;
        tex.row_bytes = 64;
        tex.rgba = Texels::ready(vec![0; 64 * 4 * 4]);
        tex.guest_bytes_unwritten = true;
    }
    let mut reader = scene(vec![reader_draw]);
    reader.target.as_mut().expect("target").data_addr = 0x3000;
    let mut slot = LiveColour::new(TargetSurface {
        addr: 0x1000,
        width: 8,
        height: 4,
        stride_px: 8,
        format: 0,
        gamma: false,
    });
    slot.gpu = Some(null_colour(8, 4).reference(0));
    let result = substitute_rendered(
        &reader,
        &mut [slot],
        &mut RetainedTargets::new(),
        &|_| panic!("refusal must not materialise"),
        &mut |_| false,
        ConvertSupport::default(),
        &[],
        &|_| Ok(None),
    );
    assert!(matches!(
        result,
        Err(PlanError::Ineligible(IneligibleReason::Texture))
    ));
}

/// Substitution carries the chain judgements the shape
/// preflight used to make: a memory window over an
/// earlier surface, a plane-shaped descriptor touching
/// live colour away from its base, and a sample of a
/// superseded surface each refuse here, where the
/// captured guest bytes would otherwise stand.
#[test]
fn substitution_refuses_window_plane_colour_and_superseded_claims() {
    let slot = |addr: u32, width: u32, standing: bool| {
        let mut slot = LiveColour::new(TargetSurface {
            addr,
            width,
            height: 4,
            stride_px: width,
            format: 0,
            gamma: false,
        });
        slot.standing = standing;
        slot.cpu = Some(Arc::from(vec![0u8; (width * 4 * 4) as usize].as_slice()));
        slot
    };
    let window_reader = |addr: u32| {
        let mut bound = draw([0.0, 1.0, 0.0, 1.0]);
        bound.gxp.as_mut().expect("gxp").mem_windows =
            vec![(addr, Arc::from(vec![0u8; 32].as_slice()))];
        let mut pass = scene(vec![bound]);
        pass.target.as_mut().expect("target").data_addr = 0x3000;
        pass
    };
    let tex_reader = |addr: u32, base_format: u32, row_bytes: u32| {
        let mut bound = textured_draw(2, 0.0, 1.0);
        let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = addr;
        tex.width = 8;
        tex.height = 4;
        tex.base_format = base_format;
        tex.row_bytes = row_bytes;
        tex.rgba = Texels::ready(vec![0; 8 * 4 * 4]);
        tex.guest_bytes_unwritten = true;
        let mut pass = scene(vec![bound]);
        pass.target.as_mut().expect("target").data_addr = 0x3000;
        pass
    };
    let substitute = |reader: &RenderScene,
                      live: &mut [LiveColour],
                      writers: &[ByteWriter],
                      planes: &[EarlierPlane]| {
        substitute_rendered_with_specs(
            reader,
            live,
            &mut RetainedTargets::new(),
            &|_| panic!("refusal must not materialise"),
            &mut |_| false,
            ConvertSupport::default(),
            writers,
            planes,
            &|_| Ok(None),
            &mut |_, _| None,
            &mut |_| false,
            &mut |_| false,
            &mut SelfWindowSpecCache::default(),
        )
        .map(|_| ())
    };
    // A window over an earlier non-raw64 colour surface
    // reads bytes only the GPU holds.
    assert!(matches!(
        substitute(&window_reader(0x1000), &mut [slot(0x1000, 8, true)], &[], &[]),
        Err(PlanError::Ineligible(IneligibleReason::MemoryWindow))
    ));
    // The D16 plane ends at 0x4200: a window there reads
    // no rendered bytes, a window inside it refuses.
    let mut writer = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    writer.target.as_mut().expect("target").width = 64;
    writer.target.as_mut().expect("target").stride_px = 64;
    writer.depth_addr = 0x4000;
    writer.stencil_addr = 0x4200;
    writer.zls_control = 0x0244_4000 | (1 << 3) | 0x4;
    let (_, writers) = byte_writers(std::slice::from_ref(&writer), &[true], &[true], &[false]);
    let planes = earlier_planes(std::slice::from_ref(&writer));
    assert!(
        substitute(&window_reader(0x4200), &mut [slot(0x1000, 64, true)], &writers, &planes).is_ok(),
        "window beside the D16 plane end"
    );
    assert!(matches!(
        substitute(&window_reader(0x41c0), &mut [slot(0x1000, 64, true)], &writers, &planes),
        Err(PlanError::Ineligible(IneligibleReason::MemoryWindow))
    ));
    // A U16 descriptor tight-touching live colour away
    // from its base names the colour bytes, not a plane:
    // leaving it to the depth conversion would bind a
    // surface those bytes replaced.
    assert!(matches!(
        substitute(&tex_reader(0x1010, 0x09, 16), &mut [slot(0x1000, 8, true)], &[], &[]),
        Err(PlanError::Ineligible(IneligibleReason::Texture))
    ));
    // A plane-shaped descriptor priced-claimed by live
    // colour whose tight rows sit in its pitch padding
    // is no exact plane sample either: it refuses
    // rather than leaving stale guest bytes standing.
    let mut padded = slot(0x1000, 8, true);
    padded.surface.stride_px = 64;
    assert!(matches!(
        substitute(&tex_reader(0x1040, 0x09, 16), &mut [padded], &[], &[]),
        Err(PlanError::Ineligible(IneligibleReason::Texture))
    ));
    // A sample of a superseded surface has no standing
    // answer: the guest bytes are not what it rendered.
    assert!(matches!(
        substitute(&tex_reader(0x1000, 0x0c, 32), &mut [slot(0x1000, 8, false)], &[], &[]),
        Err(PlanError::Ineligible(IneligibleReason::Texture))
    ));
}

#[test]
fn a_depth_only_store_does_not_supersede_through_its_stencil_address() {
    // DF32 writes no stencil plane: a stencil address
    // aliasing the colour surface must not end its
    // standing. The format-aware store ranges say so.
    let mut stored = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    stored.depth_addr = 0x9000;
    stored.stencil_addr = 0x1000;
    stored.zls_control = 0x0004_4000 | 0x4;
    let mut final_pass = scene(vec![draw([0.0, 1.0, 0.0, 1.0])]);
    final_pass.target.as_mut().expect("target").data_addr = 0x3000;
    assert_eq!(chain_retains(&[stored, final_pass]), [true, true]);
    // S8 writes no depth plane, D16 writes two bytes a
    // sample, and a stride under the width never shrinks
    // a range below the tight extent.
    let ranges = |format: u32| {
        let mut pass = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
        pass.depth_addr = 0x9000;
        pass.stencil_addr = 0xa000;
        pass.zls_control = format | 0x4;
        depth_store_ranges(&pass, true).expect("store ranges")
    };
    assert_eq!(ranges(0x0004_4000)[1].1, 0, "DF32 stencil");
    assert_eq!(ranges(0x0002_2000)[0].1, 0, "S8 depth");
    // The stride spelling floors at 32 samples a row.
    assert_eq!(ranges(0x0244_4000)[0].1, 32 * 4 * 2, "D16 depth");
    assert_eq!(ranges(0x0006_6000)[1].1, 32 * 4, "DF32_S8 stencil");
}

#[test]
fn d16_plane_claim_prices_two_bytes_a_sample() {
    // The phone shape, shrunk: a D16 plane at 0x4000,
    // 64x4 at a 64-sample stride, is 512 bytes and ends
    // exactly where the next surface begins. Pricing it
    // at four bytes a sample claimed that surface whole
    // and refused the chain; its stencil address names
    // no plane a D16 surface writes, either.
    let writer = |zls: u32| {
        let mut pass = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
        let target = pass.target.as_mut().expect("target");
        target.width = 64;
        target.stride_px = 64;
        pass.depth_addr = 0x4000;
        pass.stencil_addr = 0x4200;
        pass.zls_control = zls;
        pass
    };
    let reader = |addr: u32| {
        let mut bound = textured_draw(2, 0.0, 1.0);
        let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = addr;
        tex.width = 8;
        tex.height = 4;
        tex.base_format = 0x0c;
        tex.row_bytes = 32;
        tex.rgba = Texels::ready(vec![0; 8 * 4 * 4]);
        tex.guest_bytes_unwritten = true;
        let mut pass = scene(vec![bound]);
        pass.target.as_mut().expect("target").data_addr = 0x3000;
        pass
    };
    // Stored or merely retained, the plane ends at
    // 0x4200 and the descriptor there is no plane's.
    for store in [0x4, 0] {
        assert_eq!(
            chain_verdict(&[writer(0x0244_4000 | (1 << 3) | store), reader(0x4200)]),
            Ok(()),
            "store bit {store:#x}"
        );
    }
    // Inside the plane still refuses, and a DF32 plane
    // of the same extent really does reach 0x4200.
    assert_eq!(
        chain_verdict(&[writer(0x0244_4000 | (1 << 3) | 0x4), reader(0x41c0)]),
        Err(IneligibleReason::Texture)
    );
    assert_eq!(
        chain_verdict(&[writer(0x0004_4000 | (1 << 3) | 0x4), reader(0x4200)]),
        Err(IneligibleReason::Texture)
    );
    // A colour surface standing exactly where the plane
    // ends samples through the overlay: the plane never
    // wrote its bytes, so nothing is unoverwritten.
    let mut colour = scene(vec![draw([0.0, 1.0, 0.0, 1.0])]);
    colour.target.as_mut().expect("target").data_addr = 0x4200;
    let mut depth_only = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    depth_only.target = None;
    depth_only.depth_addr = 0x4000;
    depth_only.depth_extent = Some((64, 4));
    depth_only.zls_control = 0x0244_4000 | (1 << 3) | 0x4;
    assert_eq!(chain_verdict(&[colour, depth_only, reader(0x4200)]), Ok(()));
}

#[test]
fn window_beside_a_plane_prices_the_plane_exactly() {
    // The claim test's writer, read through a memory
    // window instead of a descriptor: a D16 plane at
    // 0x4000, 64x4 at a 64-sample stride, ends at
    // 0x4200, where its stencil address also stands.
    // Pricing the planes at four bytes a texel plus a
    // stencil texel claimed the window there and
    // refused the chain whole.
    let writer = |zls: u32| {
        let mut pass = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
        let target = pass.target.as_mut().expect("target");
        target.width = 64;
        target.stride_px = 64;
        pass.depth_addr = 0x4000;
        pass.stencil_addr = 0x4200;
        pass.zls_control = zls;
        pass
    };
    let reader = |addr: u32| {
        let mut bound = draw([0.0, 1.0, 0.0, 1.0]);
        bound.gxp.as_mut().expect("gxp").mem_windows =
            vec![(addr, Arc::from(vec![0u8; 32].as_slice()))];
        let mut pass = scene(vec![bound]);
        pass.target.as_mut().expect("target").data_addr = 0x3000;
        pass
    };
    // Exactly at the D16 plane's end passes, stored or
    // merely retained; inside it still refuses, and a
    // DF32 plane of the same extent really does reach
    // the window.
    for store in [0x4, 0] {
        assert_eq!(
            chain_verdict(&[writer(0x0244_4000 | (1 << 3) | store), reader(0x4200)]),
            Ok(()),
            "store bit {store:#x}"
        );
    }
    assert_eq!(
        chain_verdict(&[writer(0x0244_4000 | (1 << 3) | 0x4), reader(0x41c0)]),
        Err(IneligibleReason::MemoryWindow)
    );
    assert_eq!(
        chain_verdict(&[writer(0x0004_4000 | (1 << 3) | 0x4), reader(0x4200)]),
        Err(IneligibleReason::MemoryWindow)
    );
    // An S8 surface writes no depth plane, so the
    // window at its depth address reads no rendered
    // bytes; its stencil plane is 256 bytes at 0x4200,
    // ending at 0x4300.
    assert_eq!(
        chain_verdict(&[writer(0x0002_2000 | (1 << 3) | 0x4), reader(0x4000)]),
        Ok(())
    );
    assert_eq!(
        chain_verdict(&[writer(0x0002_2000 | (1 << 3) | 0x4), reader(0x4300)]),
        Ok(())
    );
    assert_eq!(
        chain_verdict(&[writer(0x0002_2000 | (1 << 3) | 0x4), reader(0x42c0)]),
        Err(IneligibleReason::MemoryWindow)
    );
}

/// The phone chain, shrunk with its arithmetic exact: a
/// raw64 colour surface 8x4 at 0x1000 (64-byte rows,
/// ending at 0x1100), a D16 depth-only pass at 0x1100,
/// and a descriptor at 0x1004, 16x4 at the same 64-byte
/// pitch, whose tight rows the colour overlay covers
/// whole except the last texel: its four bytes are the
/// plane's first two D16 samples.
fn mixed_colour(addr: u32) -> RenderScene {
    let mut quad = draw([1.0, 0.0, 0.0, 1.0]);
    quad.viewport = [4.0, 4.0, 2.0, -2.0, 0.5, 0.5];
    quad.gxp.as_mut().expect("gxp").viewport = quad.viewport;
    let mut colour = scene(vec![quad]);
    let target = colour.target.as_mut().expect("target");
    target.data_addr = addr;
    target.width = 8;
    target.height = 4;
    target.stride_px = 8;
    target.format = 0x0100_0000;
    colour
}

fn mixed_depth(zls: u32) -> RenderScene {
    let mut depth_only = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    depth_only.target = None;
    depth_only.depth_addr = 0x1100;
    depth_only.stencil_addr = 0;
    depth_only.depth_extent = Some((32, 4));
    depth_only.zls_control = zls;
    depth_only
}

fn mixed_reader() -> RenderScene {
    let mut bound = textured_draw(2, 0.0, 1.0);
    bound.viewport = [4.0, 4.0, 2.0, -2.0, 0.5, 0.5];
    bound.gxp.as_mut().expect("gxp").viewport = bound.viewport;
    {
        let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x1004;
        tex.width = 16;
        tex.height = 4;
        tex.base_format = 0x0d;
        tex.texel = TexelSeam::Rgba16Float;
        tex.row_bytes = 64;
        tex.rgba = Texels::ready(vec![0; 16 * 4 * 8]);
        tex.guest_bytes_unwritten = true;
    }
    let mut reader = scene(vec![bound]);
    reader.target.as_mut().expect("target").data_addr = 0x3000;
    reader
}

/// The shrunk mixed tail with a caller-spelled writer:
/// a green 16x4 colour surface at 0x1000 ending at
/// 0x1100, the writer's plane there, and a 16x1 reader
/// four bytes into the colour's last row, so its last
/// texel is the plane's first four guest bytes.
fn mixed_tail_chain(writer: RenderScene) -> [RenderScene; 3] {
    let mut quad = draw([0.0, 1.0, 0.0, 1.0]);
    quad.viewport = [8.0, 8.0, 2.0, -2.0, 0.5, 0.5];
    quad.gxp.as_mut().expect("gxp").viewport = quad.viewport;
    let mut colour = scene(vec![quad]);
    {
        let target = colour.target.as_mut().expect("target");
        target.data_addr = 0x1000;
        target.width = 16;
        target.height = 4;
        target.stride_px = 16;
    }
    let mut reader = mixed_reader();
    {
        let tex =
            &mut Arc::make_mut(&mut reader.draws[0].gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x10c4;
        tex.height = 1;
        tex.base_format = 0x0c;
        tex.texel = TexelSeam::Rgba8;
        tex.rgba = Texels::ready(vec![0; 16 * 4]);
    }
    [colour, writer, reader]
}

/// The mixed tail scaled past the old patch bound: a
/// green 2048x8 colour surface at 0x1_0000 ending at
/// 0x2_0000, a D16 plane there, and a 4096x1 reader
/// four bytes into the colour's last row, so 8196 of
/// its guest bytes are the plane's.
fn mixed_large_patch_chain() -> [RenderScene; 3] {
    let mut quad = draw([0.0, 1.0, 0.0, 1.0]);
    quad.viewport = [1024.0, 1024.0, 4.0, -4.0, 0.5, 0.5];
    quad.gxp.as_mut().expect("gxp").viewport = quad.viewport;
    let mut colour = scene(vec![quad]);
    {
        let target = colour.target.as_mut().expect("target");
        target.data_addr = 0x1_0000;
        target.width = 2048;
        target.height = 8;
        target.stride_px = 2048;
    }
    let mut writer_draw = draw([1.0, 0.0, 0.0, 1.0]);
    writer_draw.viewport = [2048.0, 2048.0, 4.0, -4.0, 0.5, 0.5];
    writer_draw.gxp.as_mut().expect("gxp").viewport = writer_draw.viewport;
    let mut writer = scene(vec![writer_draw]);
    writer.target = None;
    writer.depth_addr = 0x2_0000;
    writer.stencil_addr = 0;
    writer.depth_extent = Some((4096, 8));
    writer.zls_control = 0x0244_4000 | 0x4;
    let mut reader = mixed_reader();
    reader.target.as_mut().expect("target").data_addr = 0x4_0000;
    {
        let tex =
            &mut Arc::make_mut(&mut reader.draws[0].gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x1_e004;
        tex.width = 4096;
        tex.height = 1;
        tex.base_format = 0x0c;
        tex.texel = TexelSeam::Rgba8;
        tex.row_bytes = 4096 * 4;
        tex.rgba = Texels::ready(vec![0; 4096 * 4]);
    }
    [colour, writer, reader]
}

#[test]
fn mixed_colour_depth_tail_is_exact() {
    let chain = |zls: u32| [mixed_colour(0x1000), mixed_depth(zls), mixed_reader()];
    // D16 at a 32-sample stride, FORCE_STORE: retained
    // in-chain, its guest form known, so the mixed byte
    // space reconstructs exactly and the chain draws.
    assert_eq!(chain_verdict(&chain(0x0244_4000 | 0x4)), Ok(()));
    // The same plane under a format field no guest form
    // spells refuses as it always has.
    assert_eq!(
        chain_verdict(&chain(0x0200_0000 | 0x4)),
        Err(IneligibleReason::Texture)
    );
    // Without the store the mixed reader retains the
    // writer for the chain, as an exact plane sample
    // does: skipping it would leave the tail reading the
    // overlay's zero grace instead of the plane's bytes.
    assert_eq!(chain_verdict(&chain(0x0244_4000)), Ok(()));
    // A later colour surface over the tail overwrites
    // the plane byte whole: the overlay alone answers,
    // even where the plane format is unknown.
    assert_eq!(
        chain_verdict(&[
            mixed_colour(0x1000),
            mixed_depth(0x0200_0000 | 0x4),
            mixed_colour(0x1100),
            mixed_reader(),
        ]),
        Ok(())
    );
}

#[test]
fn mixed_tiled_depth_tail_is_exact_at_the_origin_only() {
    let chain = |zls: u32| [mixed_colour(0x1000), mixed_depth(zls), mixed_reader()];
    // The phone writer: D16, TILED type 0x11000,
    // FORCE_STORE. The descriptor's last texel is the
    // plane's first four guest bytes, samples (0,0) and
    // (1,0), so the chain draws; without the store the
    // mixed reader retains the writer the same way.
    assert_eq!(chain_verdict(&chain(0x0244_4000 | 0x0001_1000 | 0x4)), Ok(()));
    assert_eq!(chain_verdict(&chain(0x0244_4000 | 0x0001_1000)), Ok(()));
    // A type value neither LINEAR (0) nor TILED
    // (0x11000) has no established spelling and refuses.
    for unknown in [0x0000_1000, 0x0001_0000] {
        assert_eq!(
            chain_verdict(&chain(0x0244_4000 | unknown | 0x4)),
            Err(IneligibleReason::Texture),
            "type {unknown:#x}"
        );
        assert_eq!(plane_writer(&mixed_depth(0x0244_4000 | unknown | 0x4)), None);
    }
    // The substituted last texel is the tiled plane's
    // first two samples exact, crossed as the origin
    // range alone.
    let reader = mixed_reader();
    let mut slot = LiveColour::new(TargetSurface {
        addr: 0x1000,
        width: 8,
        height: 4,
        stride_px: 8,
        format: 0x0100_0000,
        gamma: false,
    });
    slot.standing = true;
    slot.cpu = Some((0..256u32).map(|at| at as u8).collect::<Vec<u8>>().into());
    let earlier = [mixed_colour(0x1000), mixed_depth(0x0244_4000 | 0x0001_1000 | 0x4)];
    let (_, writers) = byte_writers(&earlier, &[true, false], &[true, true], &[false, false]);
    let (scene_out, _) = substitute_rendered(
        &reader,
        &mut [slot],
        &mut RetainedTargets::new(),
        &|_| panic!("mixed reconstruction must not materialise"),
        &mut |_| false,
        ConvertSupport::default(),
        &writers,
        &|request: &PlaneRequest<'_>| {
            assert_eq!(request.writer.layout, PlaneLayout::Tiled);
            assert_eq!(
                request.ranges,
                [PlaneRange {
                    stencil: false,
                    offset: 0,
                    len: 4,
                }]
            );
            Ok(Some(PlaneBytes {
                segments: vec![PlaneSegment {
                    stencil: false,
                    offset: 0,
                    // Samples 0x1234 and 0x5678, little-endian.
                    bytes: vec![0x34, 0x12, 0x78, 0x56],
                }],
                copied_bytes: 8,
            }))
        },
    )
    .expect("tiled mixed sample");
    let tex = &scene_out.draws[0].gxp.as_ref().expect("gxp").textures[0].tex;
    let lanes = |at: usize| -> [u16; 4] {
        tex.rgba[at * 8..at * 8 + 8]
            .chunks_exact(2)
            .map(|half| u16::from_le_bytes(half.try_into().expect("half")))
            .collect::<Vec<u16>>()
            .try_into()
            .expect("lanes")
    };
    assert_eq!(
        lanes(62),
        [-4.0, -3.0, -2.0, -1.0].map(|lane| crate::gxm::f32_to_half(lane / 127.0))
    );
    assert_eq!(
        lanes(63),
        [52.0, 18.0, 120.0, 86.0].map(|lane| crate::gxm::f32_to_half(lane / 127.0)),
        "the last texel is samples (0,0) and (1,0) of the tiled plane"
    );
    // Past the origin segment the guest offset of a
    // texel is not established, so the plan refuses: a
    // tail at samples 30..32, the segment's last two,
    // injects; a tail crossing its end or standing
    // wholly past it refuses, unless a later colour
    // write over the tail answers instead. The writer
    // is the phone plane's shape: D16 1024x1024 at a
    // 1024-sample stride, segment 64 guest bytes.
    let writer = PlaneWriter {
        depth_addr: 0x1_0000,
        stencil_addr: 0,
        width: 1024,
        height: 1024,
        stride_samples: 1024,
        guest_format: 0x0244_4000,
        layout: PlaneLayout::Tiled,
    };
    let plan_at = |desc: u32, colour: u32| {
        let mut reader = mixed_reader();
        {
            let tex = &mut Arc::make_mut(&mut reader.draws[0].gxp.as_mut().expect("gxp").textures)
                [0]
            .tex;
            tex.data_addr = desc;
            tex.height = 1;
        }
        let tex = &reader.draws[0].gxp.as_ref().expect("gxp").textures[0].tex;
        let surface = TargetSurface {
            addr: colour,
            width: 8,
            height: 1,
            stride_px: 8,
            format: 0x0100_0000,
            gamma: false,
        };
        let writers = [
            ByteWriter::Plane {
                ranges: writer.ranges(),
                writer: Some(writer),
            },
            ByteWriter::Colour(0),
        ];
        mixed_overlay_plan(tex, &[surface], &writers)
    };
    let (plan, _) = plan_at(0x1_0000, 0xfffc).expect("segment tail");
    assert_eq!(plan.injections.len(), 1);
    assert_eq!(plan.injections[0].segments, [(60, 60, 4)]);
    assert!(plan_at(0x1_0002, 0xfffe).is_none(), "crossing the segment end");
    assert!(plan_at(0x1_0004, 0x1_0000).is_none(), "past the segment");
    let (plan, _) = plan_at(0x1_0004, 0x1_0004).expect("later colour over the tail");
    assert!(plan.injections.iter().all(|held| held.segments.is_empty()));
    // The provider's rect guard spells the same rule:
    // origin ranges copy row 0's texels, a range past
    // the segment refuses instead of naming a texel.
    let rects = |offset: usize| {
        plane_copy_rects(
            &writer,
            &[PlaneRange {
                stencil: false,
                offset,
                len: 4,
            }],
        )
    };
    assert_eq!(
        rects(0),
        Some(vec![PlaneRect {
            stencil: false,
            x: 0,
            y: 0,
            width: 2,
            height: 1,
        }])
    );
    assert_eq!(rects(60).expect("segment end")[0].x, 30);
    assert_eq!(rects(62), None);
    assert_eq!(rects(64), None);
    // A separate stencil plane's segment is 32 bytes:
    // one byte a sample over the same tile row.
    let stencil_writer = PlaneWriter {
        stencil_addr: 0x3_0000,
        guest_format: 0x0006_6000,
        ..writer
    };
    let stencil_rects = |offset: usize| {
        plane_copy_rects(
            &stencil_writer,
            &[PlaneRange {
                stencil: true,
                offset,
                len: 4,
            }],
        )
    };
    assert_eq!(stencil_rects(28).expect("stencil segment")[0].x, 28);
    assert_eq!(stencil_rects(32), None);
    // Whole-plane paths are unchanged: the depth
    // writeback still refuses a tiled plane whole, and
    // an exact U16 sample of it still serves from the
    // retained image, where the guest layout never
    // enters.
    assert!(depth_writeback_plan(&mixed_depth(0x0244_4000 | 0x4), true, 65536).is_some());
    assert_eq!(
        depth_writeback_plan(&mixed_depth(0x0244_4000 | 0x0001_1000 | 0x4), true, 65536),
        None
    );
    let mut bound = textured_draw(2, 0.0, 1.0);
    {
        let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x1100;
        tex.width = 32;
        tex.height = 4;
        tex.base_format = 0x09;
        tex.row_bytes = 64;
    }
    let mut reader = scene(vec![bound]);
    reader.target.as_mut().expect("target").data_addr = 0x3000;
    assert_eq!(
        chain_verdict(&[mixed_depth(0x0244_4000 | 0x0001_1000 | 0x4), reader]),
        Ok(()),
        "exact U16 sample of a tiled plane"
    );
}

/// The substituted image is exact texel for texel: the
/// colour overlay shifted by the descriptor's four
/// bytes, and the last texel from the plane - a clear
/// at depth 1.0 quantises to 0xffff D16 samples, whose
/// bytes the S8S8S8S8 descriptor reads as -1 lanes. A
/// later colour write over the tail wins over the
/// plane, and an intersection past the cap refuses.
#[test]
fn mixed_tail_substitutes_plane_bytes_exactly() {
    let reader = mixed_reader();
    let slot = |addr: u32, first: u8| {
        let mut slot = LiveColour::new(TargetSurface {
            addr,
            width: 8,
            height: 4,
            stride_px: 8,
            format: 0x0100_0000,
            gamma: false,
        });
        slot.standing = true;
        slot.cpu = Some(
            (0..256u32)
                .map(|at| first.wrapping_add(at as u8))
                .collect::<Vec<u8>>()
                .into(),
        );
        slot
    };
    // The crossing asks for the injected range alone -
    // the plane's first four tight bytes - not the
    // whole 32x4 plane behind it.
    let plane = |request: &PlaneRequest<'_>| {
        assert_eq!(
            request.ranges,
            [PlaneRange {
                stencil: false,
                offset: 0,
                len: 4,
            }]
        );
        Ok(Some(PlaneBytes {
            segments: vec![PlaneSegment {
                stencil: false,
                offset: 0,
                bytes: vec![0xff; 4],
            }],
            copied_bytes: 8,
        }))
    };
    let earlier = [mixed_colour(0x1000), mixed_depth(0x0244_4000 | 0x4)];
    let (_, writers) = byte_writers(&earlier, &[true, false], &[true, true], &[false, false]);
    let (scene_out, direct) = substitute_rendered(
        &reader,
        &mut [slot(0x1000, 0)],
        &mut RetainedTargets::new(),
        &|_| panic!("mixed reconstruction must not materialise"),
        &mut |_| false,
        ConvertSupport::default(),
        &writers,
        &plane,
    )
    .expect("mixed sample");
    assert!(direct.iter().all(|held| matches!(held.bind, SampleBind::Earlier)));
    let tex = &scene_out.draws[0].gxp.as_ref().expect("gxp").textures[0].tex;
    let lanes = |at: usize| -> [u16; 4] {
        tex.rgba[at * 8..at * 8 + 8]
            .chunks_exact(2)
            .map(|half| u16::from_le_bytes(half.try_into().expect("half")))
            .collect::<Vec<u16>>()
            .try_into()
            .expect("lanes")
    };
    // Texel 62 reads colour bytes 252..256, snorm lanes.
    assert_eq!(
        lanes(62),
        [-4.0, -3.0, -2.0, -1.0].map(|lane| crate::gxm::f32_to_half(lane / 127.0))
    );
    // The last texel is the plane's first two samples:
    // 0xff bytes as snorm lanes, -1/127 each.
    assert_eq!(lanes(63), [crate::gxm::f32_to_half(-1.0 / 127.0); 4]);
    // A later colour surface at the plane's address
    // wrote the tail last: its bytes answer, and the
    // plane is never crossed.
    let earlier = [
        mixed_colour(0x1000),
        mixed_depth(0x0244_4000 | 0x4),
        mixed_colour(0x1100),
    ];
    let (_, writers) = byte_writers(
        &earlier,
        &[true, false, true],
        &[true, true, true],
        &[false, false, false],
    );
    let (scene_out, _) = substitute_rendered(
        &reader,
        &mut [slot(0x1000, 0), slot(0x1100, 0x40)],
        &mut RetainedTargets::new(),
        &|_| panic!("overlay must not materialise"),
        &mut |_| false,
        ConvertSupport::default(),
        &writers,
        &|_| panic!("overwritten plane must not cross"),
    )
    .expect("later colour wins");
    let tex = &scene_out.draws[0].gxp.as_ref().expect("gxp").textures[0].tex;
    let last: [u16; 4] = tex.rgba[63 * 8..63 * 8 + 8]
        .chunks_exact(2)
        .map(|half| u16::from_le_bytes(half.try_into().expect("half")))
        .collect::<Vec<u16>>()
        .try_into()
        .expect("lanes");
    // Colour bytes 0x40..0x44 as snorm lanes.
    assert_eq!(
        last,
        [64.0, 65.0, 66.0, 67.0].map(|lane| crate::gxm::f32_to_half(lane / 127.0))
    );
    // The stencil plane injects through the same seam:
    // a DF32_S8 writer whose stencil plane stands where
    // the colour surface ends, its depth plane elsewhere.
    let mut depth = mixed_depth(0x0006_6000 | 0x4);
    depth.depth_addr = 0x2000;
    depth.stencil_addr = 0x1100;
    let earlier = [mixed_colour(0x1000), depth];
    let (_, writers) = byte_writers(&earlier, &[true, false], &[true, true], &[false, false]);
    let (scene_out, _) = substitute_rendered(
        &reader,
        &mut [slot(0x1000, 0)],
        &mut RetainedTargets::new(),
        &|_| panic!("mixed reconstruction must not materialise"),
        &mut |_| false,
        ConvertSupport::default(),
        &writers,
        &|request: &PlaneRequest<'_>| {
            assert_eq!(
                request.ranges,
                [PlaneRange {
                    stencil: true,
                    offset: 0,
                    len: 4,
                }]
            );
            Ok(Some(PlaneBytes {
                segments: vec![PlaneSegment {
                    stencil: true,
                    offset: 0,
                    bytes: vec![64, 65, 66, 67],
                }],
                copied_bytes: 4,
            }))
        },
    )
    .expect("stencil tail");
    let tex = &scene_out.draws[0].gxp.as_ref().expect("gxp").textures[0].tex;
    let last: [u16; 4] = tex.rgba[63 * 8..63 * 8 + 8]
        .chunks_exact(2)
        .map(|half| u16::from_le_bytes(half.try_into().expect("half")))
        .collect::<Vec<u16>>()
        .try_into()
        .expect("lanes");
    assert_eq!(
        last,
        [64.0, 65.0, 66.0, 67.0].map(|lane| crate::gxm::f32_to_half(lane / 127.0))
    );
    // Past the injection cap the plan refuses: a plane
    // over the colour surface whole, every descriptor
    // row reading it last, is a plane sample in
    // disguise, not a boundary sliver.
    let surface = TargetSurface {
        addr: 0x1000,
        width: 8,
        height: 4096,
        stride_px: 8,
        format: 0x0100_0000,
        gamma: false,
    };
    let mut tall = mixed_reader();
    {
        let tex = &mut Arc::make_mut(&mut tall.draws[0].gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.height = 4096;
    }
    let tex = &tall.draws[0].gxp.as_ref().expect("gxp").textures[0].tex;
    let writer = PlaneWriter {
        depth_addr: 0x1020,
        stencil_addr: 0,
        width: 32,
        height: 4096,
        stride_samples: 32,
        guest_format: 0x0244_4000,
        layout: PlaneLayout::Linear,
    };
    let writers = [
        ByteWriter::Colour(0),
        ByteWriter::Plane {
            ranges: writer.ranges(),
            writer: Some(writer),
        },
    ];
    assert!(mixed_overlay_plan(tex, &[surface], &writers).is_none());
}

/// A four-byte intersection in the middle of a
/// 1024x1024 D16 plane - row 512, samples 100..102,
/// where a later colour pass repainted the descriptor
/// row over the plane except its last texel - injects
/// exactly those bytes, and the copy covering them is
/// the two texels named: 8 aspect bytes at the
/// preferred D32 device format, against the 4 MiB
/// whole-plane copy (2 MiB of guest bytes) the
/// crossing used to move for the same sliver.
#[test]
fn mixed_mid_plane_intersection_copies_only_its_texels() {
    let writer = PlaneWriter {
        depth_addr: 0x1_0000,
        stencil_addr: 0,
        width: 1024,
        height: 1024,
        stride_samples: 2048,
        guest_format: 0x0244_4000,
        layout: PlaneLayout::Linear,
    };
    // Row 512's tight bytes start at
    // 0x10000 + 512 * 4096 = 0x210000; sample 100 sits
    // 200 bytes in, and the descriptor's last texel
    // lands there.
    let mut reader = mixed_reader();
    {
        let tex = &mut Arc::make_mut(&mut reader.draws[0].gxp.as_mut().expect("gxp").textures)[0]
            .tex;
        tex.data_addr = 0x21_008c;
        tex.height = 1;
    }
    let tex = &reader.draws[0].gxp.as_ref().expect("gxp").textures[0].tex;
    let surface = TargetSurface {
        addr: 0x21_0088,
        width: 8,
        height: 1,
        stride_px: 8,
        format: 0x0100_0000,
        gamma: false,
    };
    let writers = [
        ByteWriter::Plane {
            ranges: writer.ranges(),
            writer: Some(writer),
        },
        ByteWriter::Colour(0),
    ];
    let (plan, _) = mixed_overlay_plan(tex, &[surface], &writers).expect("mixed plan");
    assert_eq!(plan.injections.len(), 1);
    assert_eq!(
        plan.injections[0].segments,
        [(60, (512 * 1024 + 100) * 2, 4)],
        "the last texel alone, from mid-plane"
    );
    // The request the plan spells copies two texels.
    let ranges: Vec<PlaneRange> = plan.injections[0]
        .segments
        .iter()
        .map(|&(_, src, len)| PlaneRange {
            stencil: false,
            offset: src,
            len,
        })
        .collect();
    let rects = plane_copy_rects(&writer, &ranges).expect("rects");
    assert_eq!(
        rects,
        [PlaneRect {
            stencil: false,
            x: 100,
            y: 512,
            width: 2,
            height: 1,
        }]
    );
    let copied_bytes: u64 = rects
        .iter()
        .map(|rect| rect.width as u64 * rect.height as u64 * 4)
        .sum();
    assert_eq!(copied_bytes, 8, "two D32 aspect texels");
    assert_eq!(
        1024u64 * 1024 * 4,
        4_194_304,
        "the whole-plane copy this replaces"
    );
    // The injected bytes are the plane's own at that
    // offset, exact beside the colour overlay's.
    let colour: Vec<u8> = (0..64u32).map(|at| at as u8).collect();
    let crossed = PlaneBytes {
        segments: vec![PlaneSegment {
            stencil: false,
            offset: (512 * 1024 + 100) * 2,
            bytes: vec![10, 20, 30, 40],
        }],
        copied_bytes,
    };
    assert!(crossed.missing_ranges(&ranges).is_empty());
    let bytes = mixed_overlay_sample_bytes(tex, &[(surface, &colour)], &plan, &[(writer, crossed)])
        .expect("mixed bytes");
    let lanes = |at: usize| -> [u16; 4] {
        bytes[at * 8..at * 8 + 8]
            .chunks_exact(2)
            .map(|half| u16::from_le_bytes(half.try_into().expect("half")))
            .collect::<Vec<u16>>()
            .try_into()
            .expect("lanes")
    };
    assert_eq!(
        lanes(14),
        [60.0, 61.0, 62.0, 63.0].map(|lane| crate::gxm::f32_to_half(lane / 127.0))
    );
    assert_eq!(
        lanes(15),
        [10.0, 20.0, 30.0, 40.0].map(|lane| crate::gxm::f32_to_half(lane / 127.0))
    );
    // A range past the tight plane, or naming the
    // stencil plane this writer does not write, refuses
    // instead of copying outside the retained image.
    assert!(plane_copy_rects(
        &writer,
        &[PlaneRange {
            stencil: false,
            offset: 1024 * 1024 * 2 - 2,
            len: 4,
        }]
    )
    .is_none());
    assert!(plane_copy_rects(
        &writer,
        &[PlaneRange {
            stencil: true,
            offset: 0,
            len: 4,
        }]
    )
    .is_none());
}

#[test]
fn logged_depth_overlap_chain_is_exact() {
    // The logged chain at its own addresses and extents,
    // not shrunk: the raw64 surface at 0x8ac5fec0 ends
    // where the tiled D16 plane at 0x8ae9dac0 begins
    // (720x408 at eight bytes, zls 0x025550fd: D16,
    // tiled, 1024-sample stride, FORCE_STORE), and the
    // plane's two bytes a sample end at 0x8b09dac0. The
    // reader binds all four descriptors the refusal
    // named: the word view four bytes into the raw64
    // surface, whose last texel is the plane's first two
    // samples; the U8 view of the 0x8b2108c0 surface
    // past the plane's end; the U16 view of the plane
    // whole; and the view standing exactly where the
    // plane ends. Priced at four bytes a sample the
    // plane claimed the last three, and with no mixed
    // reconstruction the first refused the chain whole.
    let colour = |addr: u32,
                  width: u32,
                  height: u32,
                  stride_px: u32,
                  format: u32,
                  gamma: bool,
                  depth_addr: u32,
                  zls_control: u32| {
        let mut pass = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
        let target = pass.target.as_mut().expect("target");
        target.data_addr = addr;
        target.width = width;
        target.height = height;
        target.stride_px = stride_px;
        target.format = format;
        target.gamma = gamma;
        pass.depth_addr = depth_addr;
        pass.stencil_addr = 0;
        pass.zls_control = zls_control;
        pass
    };
    let mut depth_only = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    depth_only.target = None;
    depth_only.depth_addr = 0x8ae9_dac0;
    depth_only.stencil_addr = 0;
    depth_only.depth_extent = Some((1024, 1024));
    depth_only.zls_control = 0x0255_50fd;
    let bound = |addr: u32,
                 width: u32,
                 height: u32,
                 base_format: u32,
                 swizzle: u32,
                 row_bytes: u32,
                 texel: TexelSeam| {
        let mut bound = textured_draw(2, 0.0, 1.0);
        let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = addr;
        tex.width = width;
        tex.height = height;
        tex.faces = 1;
        tex.levels = 1;
        tex.base_format = base_format;
        tex.swizzle = swizzle;
        tex.row_bytes = row_bytes;
        tex.texel = texel;
        tex.gamma = false;
        tex.guest_bytes_unwritten = true;
        tex.mip_filter = 0;
        tex.compressed = None;
        tex.planar_yuv = None;
        tex.raw = None;
        tex.rgba = Texels::ready(vec![
            0;
            width as usize * height as usize * texel.bytes_per_texel()
        ]);
        bound
    };
    let mut reader = scene(vec![
        bound(
            0x8ac5_fec4,
            1440,
            408,
            0x0d,
            0,
            5760,
            TexelSeam::Rgba16Float,
        ),
        bound(0x8b21_08c0, 360, 204, 0x00, 0x1000, 360, TexelSeam::Rgba8),
        bound(
            0x8ae9_dac0,
            1024,
            1024,
            0x09,
            0,
            2048,
            TexelSeam::Rgba8,
        ),
        bound(
            0x8b09_dac0,
            720,
            408,
            0x12,
            0x1000,
            2880,
            TexelSeam::Rgba16Float,
        ),
    ]);
    {
        let target = reader.target.as_mut().expect("target");
        target.data_addr = 0x8a7c_0000;
        target.width = 720;
        target.height = 408;
        target.stride_px = 720;
        target.format = 0x4100_0000;
    }
    reader.depth_addr = 0x8a8d_ee00;
    reader.stencil_addr = 0;
    reader.zls_control = 0x0136_60b7;
    let chain = [
        colour(
            0x8ac5_fec0,
            720,
            408,
            720,
            0x1100_0000,
            true,
            0x8a8d_ee00,
            0x0136_60b5,
        ),
        colour(0x8aa0_9e00, 720, 408, 736, 0x0100_0000, false, 0, 0),
        colour(0x8b21_08c0, 360, 204, 360, 0x8080_0000, false, 0, 0),
        depth_only,
        reader,
    ];
    assert_eq!(chain_verdict(&chain), Ok(()));
}

/// The shrunk phone chain on the device, in a byte
/// spelling whose pixels name their source: a green
/// colour surface 16x4 at 0x1000 (64-byte rows, ending
/// at 0x1100), a D16 depth-only FORCE_STORE at 0x1100
/// clearing to depth 1.0, and a reader sampling the
/// surface's last row shifted four bytes, so its last
/// texel is the plane's first two D16 samples. Colour
/// texels read green; the plane tail reads the depth
/// the pass drew there, window depth 0.5 quantised to
/// 0x8000 samples, where the zero grace read black -
/// and the chain draws at all where it refused whole
/// before.
#[test]
fn mixed_tail_chain_draws_on_device() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else {
        return;
    };
    // Linear and tiled writers alike: the tail is
    // the origin segment both spell the same way.
    // The third spelling crosses alpha under gamma, so
    // no byte view spells it: the patch lands the plane
    // bytes in scratch and the guest decode permutes
    // them before the sRGB view, alpha linear.
    for (zls, sel, gamma, first, tail) in [
        (
            0x0244_4000 | 0x4,
            0,
            false,
            [0, 255, 0, 255],
            [0, 128, 0, 128],
        ),
        (
            0x0244_4000 | 0x0001_1000 | 0x4,
            0,
            false,
            [0, 255, 0, 255],
            [0, 128, 0, 128],
        ),
        (
            0x0244_4000 | 0x4,
            2,
            true,
            [255, 0, 255, 0],
            [55, 0, 55, 0],
        ),
    ] {
        let mut renderer = GxmSceneRenderer::new(&device);
        let mut quad = draw([0.0, 1.0, 0.0, 1.0]);
        quad.viewport = [8.0, 8.0, 2.0, -2.0, 0.5, 0.5];
        quad.gxp.as_mut().expect("gxp").viewport = quad.viewport;
        let mut colour = scene(vec![quad]);
        {
            let target = colour.target.as_mut().expect("target");
            target.data_addr = 0x1000;
            target.width = 16;
            target.height = 4;
            target.stride_px = 16;
        }
        let mut reader = mixed_reader();
        {
            let tex = &mut Arc::make_mut(&mut reader.draws[0].gxp.as_mut().expect("gxp").textures)[0]
                .tex;
            tex.data_addr = 0x10c4;
            tex.height = 1;
            tex.base_format = 0x0c;
            tex.texel = TexelSeam::Rgba8;
            tex.swizzle = sel << 12;
            tex.gamma = gamma;
            tex.rgba = Texels::ready(vec![0; 16 * 4]);
        }
        let chain = [colour, mixed_depth(zls), reader];
        match renderer
            .draw_chain(&device, &chain, [0.0, 0.0, 1.0, 1.0], 32)
            .expect("mixed tail chain")
        {
            GxmChainOutcome::Drawn(targets) => {
                assert_eq!(targets.len(), 2, "depth-only pass returns no entry");
                assert_eq!(texel(&targets[1].rgba, 1, 0), first);
                // The reader's last pixel: the plane tail,
                // two 0x8000 samples as bytes.
                assert_eq!(texel(&targets[1].rgba, 7, 0), tail);
            }
            GxmChainOutcome::Ineligible(IneligibleReason::DepthLoad) => {
                eprintln!("depth format cannot transfer on this host - skipping");
            }
            GxmChainOutcome::Ineligible(reason) => {
                panic!("mixed tail chain refused: {}", reason.as_str())
            }
        }
    }
}

/// The mixed tail on the GPU whole: the byte view copies
/// the colour surface and the plane patch writes the
/// tail's guest bytes from the retained depth image, so
/// nothing materialises, no CPU reconstruction runs and
/// no reconstructed image uploads - the counters the
/// phone log prices at 22.8ms of recon and a 4.6MB
/// upload a chain. Pixels stay exact, tiled writer
/// included, and a second identical chain reuses the
/// patch pipeline instead of creating another.
#[test]
fn mixed_tail_converts_and_patches_on_gpu() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else {
        return;
    };
    // As the device chain above: linear, tiled, and
    // the gamma alpha-crossing decode over the patch.
    for (zls, sel, gamma, first, tail) in [
        (
            0x0244_4000 | 0x4,
            0,
            false,
            [0, 255, 0, 255],
            [0, 128, 0, 128],
        ),
        (
            0x0244_4000 | 0x0001_1000 | 0x4,
            0,
            false,
            [0, 255, 0, 255],
            [0, 128, 0, 128],
        ),
        (
            0x0244_4000 | 0x4,
            2,
            true,
            [255, 0, 255, 0],
            [55, 0, 55, 0],
        ),
    ] {
        let mut renderer = GxmSceneRenderer::new(&device);
        let mut quad = draw([0.0, 1.0, 0.0, 1.0]);
        quad.viewport = [8.0, 8.0, 2.0, -2.0, 0.5, 0.5];
        quad.gxp.as_mut().expect("gxp").viewport = quad.viewport;
        let mut colour = scene(vec![quad]);
        {
            let target = colour.target.as_mut().expect("target");
            target.data_addr = 0x1000;
            target.width = 16;
            target.height = 4;
            target.stride_px = 16;
        }
        let mut reader = mixed_reader();
        {
            let tex = &mut Arc::make_mut(&mut reader.draws[0].gxp.as_mut().expect("gxp").textures)[0]
                .tex;
            tex.data_addr = 0x10c4;
            tex.height = 1;
            tex.base_format = 0x0c;
            tex.texel = TexelSeam::Rgba8;
            tex.swizzle = sel << 12;
            tex.gamma = gamma;
            tex.rgba = Texels::ready(vec![0; 16 * 4]);
        }
        let chain = [colour, mixed_depth(zls), reader];
        for round in 0..2 {
            match renderer
                .draw_chain(&device, &chain, [0.0, 0.0, 1.0, 1.0], 32)
                .expect("mixed tail chain")
            {
                GxmChainOutcome::Drawn(targets) => {
                    assert_eq!(texel(&targets[1].rgba, 1, 0), first);
                    assert_eq!(texel(&targets[1].rgba, 7, 0), tail);
                }
                GxmChainOutcome::Ineligible(IneligibleReason::DepthLoad) => {
                    eprintln!("depth format cannot transfer on this host - skipping");
                    return;
                }
                GxmChainOutcome::Ineligible(reason) => {
                    panic!("mixed tail chain refused: {}", reason.as_str())
                }
            }
            let timing = &renderer.chain_timing;
            assert_eq!(timing.cpu_distinct, 0, "round {round}: CPU reconstruction ran");
            assert_eq!(timing.mat_live, 0, "round {round}: colour materialised");
            assert_eq!(timing.mat_plane, 0, "round {round}: plane crossed to CPU");
            assert_eq!(timing.materialisations, 0, "round {round}");
            assert!(
                timing.byte_conversions >= 1,
                "round {round}: no byte conversion"
            );
        }
    }
}

/// The packed S8D24 tail on the GPU whole: the patch
/// loads both aspects of the retained image and spells
/// the guest word as the CPU crossing does - stencil
/// 0xa5 over the 24-bit depth window 0.5 quantises to,
/// bytes [0, 0, 128, 0xa5] - with no materialisation
/// and no CPU reconstruction, linear and tiled alike.
#[test]
fn mixed_s8d24_tail_patches_on_gpu() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else {
        return;
    };
    for zls in [0x0126_6000 | 0x4, 0x0126_6000 | 0x0001_1000 | 0x4] {
        let mut renderer = GxmSceneRenderer::new(&device);
        let mut writer = mixed_depth(zls);
        writer.stencil_clear = 0xa5;
        let chain = mixed_tail_chain(writer);
        for round in 0..2 {
            match renderer
                .draw_chain(&device, &chain, [0.0, 0.0, 1.0, 1.0], 32)
                .expect("mixed S8D24 tail chain")
            {
                GxmChainOutcome::Drawn(targets) => {
                    assert_eq!(texel(&targets[1].rgba, 1, 0), [0, 255, 0, 255]);
                    assert_eq!(texel(&targets[1].rgba, 7, 0), [0, 0, 128, 0xa5]);
                }
                GxmChainOutcome::Ineligible(IneligibleReason::DepthLoad) => {
                    eprintln!("depth format cannot transfer on this host - skipping");
                    return;
                }
                GxmChainOutcome::Ineligible(reason) => {
                    panic!("mixed S8D24 tail chain refused: {}", reason.as_str())
                }
            }
            let timing = &renderer.chain_timing;
            assert_eq!(
                timing.cpu_distinct, 0,
                "round {round}: CPU reconstruction ran"
            );
            assert_eq!(timing.mat_live, 0, "round {round}: colour materialised");
            assert_eq!(timing.mat_plane, 0, "round {round}: plane crossed to CPU");
            assert_eq!(timing.materialisations, 0, "round {round}");
            assert!(
                timing.byte_conversions >= 1,
                "round {round}: no byte conversion"
            );
        }
    }
}

/// The separate stencil plane's tail on the GPU whole:
/// a DF32_S8 writer whose stencil plane stands where
/// the colour surface ends and whose depth plane stands
/// elsewhere, so the patch group loads the stencil
/// aspect alone and spells its 0xa5 bytes exact, with
/// no materialisation, linear and tiled alike.
#[test]
fn mixed_stencil_tail_patches_on_gpu() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else {
        return;
    };
    for zls in [0x0006_6000 | 0x4, 0x0006_6000 | 0x0001_1000 | 0x4] {
        let mut renderer = GxmSceneRenderer::new(&device);
        let mut writer = mixed_depth(zls);
        writer.depth_addr = 0x2000;
        writer.stencil_addr = 0x1100;
        writer.stencil_clear = 0xa5;
        let chain = mixed_tail_chain(writer);
        for round in 0..2 {
            match renderer
                .draw_chain(&device, &chain, [0.0, 0.0, 1.0, 1.0], 32)
                .expect("mixed stencil tail chain")
            {
                GxmChainOutcome::Drawn(targets) => {
                    assert_eq!(texel(&targets[1].rgba, 1, 0), [0, 255, 0, 255]);
                    assert_eq!(texel(&targets[1].rgba, 7, 0), [0xa5, 0xa5, 0xa5, 0xa5]);
                }
                GxmChainOutcome::Ineligible(IneligibleReason::DepthLoad) => {
                    eprintln!("depth format cannot transfer on this host - skipping");
                    return;
                }
                GxmChainOutcome::Ineligible(reason) => {
                    panic!("mixed stencil tail chain refused: {}", reason.as_str())
                }
            }
            let timing = &renderer.chain_timing;
            assert_eq!(
                timing.cpu_distinct, 0,
                "round {round}: CPU reconstruction ran"
            );
            assert_eq!(timing.mat_live, 0, "round {round}: colour materialised");
            assert_eq!(timing.mat_plane, 0, "round {round}: plane crossed to CPU");
            assert_eq!(timing.materialisations, 0, "round {round}");
            assert!(
                timing.byte_conversions >= 1,
                "round {round}: no byte conversion"
            );
        }
    }
}

/// A patch past the old 8192-byte bound on the GPU
/// whole: 8196 injected D16 guest bytes spell the
/// reader's plane half exact - window depth 0.5 as
/// 0x8000 samples - with no materialisation and no
/// CPU reconstruction.
#[test]
fn mixed_large_patch_patches_on_gpu() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else {
        return;
    };
    let mut renderer = GxmSceneRenderer::new(&device);
    let chain = mixed_large_patch_chain();
    for round in 0..2 {
        match renderer
            .draw_chain(&device, &chain, [0.0, 0.0, 1.0, 1.0], 32)
            .expect("mixed large patch chain")
        {
            GxmChainOutcome::Drawn(targets) => {
                assert_eq!(texel(&targets[1].rgba, 1, 0), [0, 255, 0, 255]);
                assert_eq!(texel(&targets[1].rgba, 7, 0), [0, 128, 0, 128]);
            }
            GxmChainOutcome::Ineligible(IneligibleReason::DepthLoad) => {
                eprintln!("depth format cannot transfer on this host - skipping");
                return;
            }
            GxmChainOutcome::Ineligible(reason) => {
                panic!("mixed large patch chain refused: {}", reason.as_str())
            }
        }
        let timing = &renderer.chain_timing;
        assert_eq!(
            timing.cpu_distinct, 0,
            "round {round}: CPU reconstruction ran"
        );
        assert_eq!(timing.mat_live, 0, "round {round}: colour materialised");
        assert_eq!(timing.mat_plane, 0, "round {round}: plane crossed to CPU");
        assert_eq!(timing.materialisations, 0, "round {round}");
        assert!(
            timing.byte_conversions >= 1,
            "round {round}: no byte conversion"
        );
    }
}

/// The patch bound itself: a judged injection of the
/// mixed plan's whole 64 KiB cap groups for the GPU,
/// and one byte past it keeps the CPU reconstruction.
/// The stencil and S8D24 spellings group too, naming
/// the aspects their shaders load.
#[test]
fn plane_patch_groups_cover_stencil_s8d24_and_the_whole_cap() {
    let reader = mixed_reader();
    let mut texture = reader.draws[0].gxp.as_ref().expect("gxp").textures[0]
        .tex
        .clone();
    texture.base_format = 0x0c;
    texture.texel = TexelSeam::Rgba8;
    texture.width = 16384;
    texture.height = 1;
    texture.row_bytes = 16384 * 4;
    let writer = |guest_format: u32| PlaneWriter {
        depth_addr: 0x2_0000,
        stencil_addr: 0x3_0000,
        width: 32768,
        height: 4,
        stride_samples: 32768,
        guest_format,
        layout: PlaneLayout::Linear,
    };
    let groups = |guest_format: u32, stencil: bool, len: usize| {
        let plan = MixedPlan {
            injections: vec![PlaneInjection {
                writer: writer(guest_format),
                stencil,
                segments: vec![(0, 0, len)],
            }],
        };
        plane_patch_groups(&texture, &plan, 0, &mut |_, _| {
            Some(PlaneSource {
                image: vk::Image::null(),
                format: vk::Format::D32_SFLOAT_S8_UINT,
            })
        })
    };
    // The whole mixed cap patches; past it does not.
    let whole = groups(0x0244_4000, false, 65536).expect("64 KiB patch groups");
    assert_eq!(whole.len(), 1);
    assert_eq!(whole[0].bytes.len(), 65536);
    assert!(groups(0x0244_4000, false, 65537).is_none());
    // A separate stencil plane loads the stencil aspect
    // alone; packed S8D24 loads both.
    let stencil = groups(0x0006_6000, true, 4).expect("stencil patch groups");
    assert!(!stencil[0].spec().needs_depth());
    assert!(stencil[0].spec().needs_stencil());
    let s8d24 = groups(0x0126_6000, false, 4).expect("S8D24 patch groups");
    assert!(s8d24[0].spec().needs_depth());
    assert!(s8d24[0].spec().needs_stencil());
    // A stencil-only writer's plane groups the same way.
    let s8 = groups(0x0002_2000, true, 4).expect("S8 patch groups");
    assert!(!s8[0].spec().needs_depth());
    assert!(s8[0].spec().needs_stencil());
}

/// One- and two-lane byte descriptors over an identity
/// colour surface: the texel width differs from the
/// surface's, so no conversion shader spells them, and
/// the byte view copies the guest bytes into an R8/RG8
/// image whose view routes the lanes, signed lanes
/// through SNORM, with no materialisation and no CPU
/// reconstruction. A gamma narrow descriptor has no
/// narrow sRGB image to route through and decodes
/// from the guest bytes instead, alpha linear.
#[test]
fn narrow_byte_descriptors_convert_on_gpu() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else {
        return;
    };
    // (writer colour, base, seam, selector, width, height,
    // row bytes, gamma, on GPU, expected reader texels)
    let cases: &[(
        [f32; 4],
        u32,
        TexelSeam,
        u32,
        u32,
        u32,
        u32,
        bool,
        bool,
        &[(usize, [u8; 4])],
    )] = &[
        // U8 under gamma, selector 5: no narrow sRGB
        // spelling, so the guest decode answers and
        // the lane still decodes sRGB.
        (
            [0.5, 0.0, 0.0, 1.0],
            0x00,
            TexelSeam::Rgba8,
            5,
            8,
            2,
            16,
            true,
            true,
            &[(0, [55, 55, 55, 255])],
        ),
        // U8 under gamma, selector 3: alpha is the lane
        // itself and stays raw, as the reconstruction
        // spells it.
        (
            [0.5, 0.0, 0.0, 1.0],
            0x00,
            TexelSeam::Rgba8,
            3,
            8,
            2,
            16,
            true,
            true,
            &[(0, [55, 55, 55, 128])],
        ),
        // S8 under gamma: no sRGB spelling, the decode
        // answers.
        (
            [0.5, 0.0, 0.0, 1.0],
            0x01,
            TexelSeam::Rgba16Float,
            5,
            8,
            2,
            16,
            true,
            true,
            &[(0, [0, 0, 0, 255])],
        ),
    ];
    for &(colour, base, seam, sel, width, height, row_bytes, gamma, on_gpu, expected) in cases {
        let mut renderer = GxmSceneRenderer::new(&device);
        let mut quad = draw(colour);
        quad.viewport = [8.0, 8.0, 2.0, -2.0, 0.5, 0.5];
        quad.gxp.as_mut().expect("gxp").viewport = quad.viewport;
        let mut writer = scene(vec![quad]);
        {
            let target = writer.target.as_mut().expect("target");
            target.data_addr = 0x1000;
            target.width = 16;
            target.height = 4;
            target.stride_px = 16;
        }
        let mut bound = textured_draw(2, 0.0, 1.0);
        bound.viewport = [4.0, 4.0, 2.0, -2.0, 0.5, 0.5];
        bound.gxp.as_mut().expect("gxp").viewport = bound.viewport;
        {
            let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
            tex.data_addr = 0x1000;
            tex.width = width;
            tex.height = height;
            tex.base_format = base;
            tex.texel = seam;
            tex.swizzle = sel << 12;
            tex.row_bytes = row_bytes;
            tex.gamma = gamma;
            tex.guest_bytes_unwritten = true;
            let seam_bytes = match seam {
                TexelSeam::Rgba16Float => 8,
                _ => 4,
            };
            tex.rgba = Texels::ready(vec![0; (width * height) as usize * seam_bytes]);
        }
        let mut reader = scene(vec![bound]);
        reader.target.as_mut().expect("target").data_addr = 0x3000;
        let chain = [writer, reader];
        for round in 0..2 {
            let targets = chain_drawn(
                renderer
                    .draw_chain(&device, &chain, [0.0, 0.0, 1.0, 1.0], 32)
                    .expect("narrow byte descriptor chain"),
            );
            for &(x, pixel) in expected {
                assert_eq!(
                    texel(&targets[1].rgba, x, 0),
                    pixel,
                    "base {base:#x} selector {sel} gamma {gamma} round {round} x {x}"
                );
            }
            let timing = &renderer.chain_timing;
            if on_gpu {
                assert_eq!(
                    timing.cpu_distinct, 0,
                    "base {base:#x} round {round}: CPU reconstruction ran"
                );
                assert_eq!(
                    timing.materialisations, 0,
                    "base {base:#x} round {round}: colour materialised"
                );
                assert!(
                    timing.byte_conversions >= 1,
                    "base {base:#x} round {round}: no byte conversion"
                );
            } else {
                assert!(
                    timing.cpu_distinct >= 1,
                    "base {base:#x} round {round}: CPU reconstruction expected"
                );
                assert_eq!(
                    timing.byte_conversions, 0,
                    "base {base:#x} round {round}: byte conversion spelled it"
                );
            }
        }
    }
}

/// Signed and float 16-bit lane descriptors over a raw64
/// surface: their texel width differs from the surface's,
/// so no conversion shader spells them, and the byte view
/// copies the guest words into an R16/RG16/RGBA16 SNORM or
/// SFLOAT image whose view routes the lanes, with no
/// materialisation and no CPU reconstruction. Gamma and
/// the unsigned word spelling decode from the guest
/// bytes: gamma is a byte spelling, and U16's
/// established seam quantises to a byte the UNORM
/// image would not.
#[test]
fn word_lane_descriptors_convert_on_gpu() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else {
        return;
    };
    // (base, seam, selector, width, gamma, on GPU,
    // expected reader texels at x 0 and x 2). The writer
    // guest words a texel are 0x3800, 0x3400, 0, 0:
    // halves [0.5, 0.25, 0, 0].
    let cases: &[(u32, TexelSeam, u32, u32, bool, bool, [[u8; 4]; 2])] = &[
        // F16, SWIZZLE1 selector 5: the lane in RGB.
        (
            0x0b,
            TexelSeam::Rgba16Float,
            5,
            8,
            false,
            true,
            [[128, 128, 128, 255], [0, 0, 0, 255]],
        ),
        // S16, selector 5: 0x3800 as SNORM, then a zero word.
        (
            0x0a,
            TexelSeam::Rgba16Float,
            5,
            8,
            false,
            true,
            [[112, 112, 112, 255], [0, 0, 0, 255]],
        ),
        // F16F16, SWIZZLE2 selector 2: [r, r, r, g].
        (
            0x11,
            TexelSeam::Rgba16Float,
            2,
            4,
            false,
            true,
            [[128, 128, 128, 64], [0, 0, 0, 0]],
        ),
        // S16S16, selector 0: [r, g, 0, 1] as SNORM.
        (
            0x10,
            TexelSeam::Rgba16Float,
            0,
            4,
            false,
            true,
            [[112, 104, 0, 255], [0, 0, 0, 255]],
        ),
        // S16S16S16S16, SWIZZLE4 selector 1 swaps the
        // outer lanes.
        (
            0x1d,
            TexelSeam::Rgba16Float,
            1,
            2,
            false,
            true,
            [[0, 104, 112, 0], [0, 104, 112, 0]],
        ),
        // F16F16F16F16, selector 3 rotates the lanes.
        (
            0x1b,
            TexelSeam::Rgba16Float,
            3,
            2,
            false,
            true,
            [[64, 0, 0, 128], [64, 0, 0, 128]],
        ),
        // F16F16 under gamma decodes, pixels exact.
        (
            0x11,
            TexelSeam::Rgba16Float,
            2,
            4,
            true,
            true,
            [[128, 128, 128, 64], [0, 0, 0, 0]],
        ),
        // U16 decodes: its byte seam quantises 0x3800
        // to 56, where an R16 UNORM image would sample
        // the whole 16-bit lane.
        (
            0x09,
            TexelSeam::Rgba8,
            5,
            8,
            false,
            true,
            [[56, 56, 56, 255], [0, 0, 0, 255]],
        ),
    ];
    for &(base, seam, sel, width, gamma, on_gpu, expected) in cases {
        let mut renderer = GxmSceneRenderer::new(&device);
        // The colour fragment packs U8, so the raw64
        // guest bytes are [0, 56, 0, 52, 0, 0, 0, 0] a
        // texel: the words 0x3800, 0x3400, 0, 0.
        let mut quad = draw([0.0, 56.0 / 255.0, 0.0, 52.0 / 255.0]);
        quad.viewport = [1.0, 1.0, 2.0, -2.0, 0.5, 0.5];
        quad.gxp.as_mut().expect("gxp").viewport = quad.viewport;
        let mut writer = scene(vec![quad]);
        {
            let target = writer.target.as_mut().expect("target");
            target.data_addr = 0x1000;
            target.width = 2;
            target.height = 4;
            target.stride_px = 2;
            target.format = 0x0100_0000;
        }
        let mut bound = textured_draw(2, 0.0, 1.0);
        bound.viewport = [4.0, 4.0, 2.0, -2.0, 0.5, 0.5];
        bound.gxp.as_mut().expect("gxp").viewport = bound.viewport;
        {
            let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
            tex.data_addr = 0x1000;
            tex.width = width;
            tex.height = 4;
            tex.base_format = base;
            tex.texel = seam;
            tex.swizzle = sel << 12;
            tex.row_bytes = 16;
            tex.gamma = gamma;
            tex.guest_bytes_unwritten = true;
            let seam_bytes = match seam {
                TexelSeam::Rgba16Float => 8,
                _ => 4,
            };
            tex.rgba = Texels::ready(vec![0; (width * 4) as usize * seam_bytes]);
        }
        let mut reader = scene(vec![bound]);
        reader.target.as_mut().expect("target").data_addr = 0x3000;
        let chain = [writer, reader];
        for round in 0..2 {
            let targets = chain_drawn(
                renderer
                    .draw_chain(&device, &chain, [0.0, 0.0, 1.0, 1.0], 32)
                    .expect("word lane descriptor chain"),
            );
            for (x, pixel) in [(0usize, expected[0]), (2, expected[1])] {
                assert_eq!(
                    texel(&targets[1].rgba, x, 0),
                    pixel,
                    "base {base:#x} selector {sel} gamma {gamma} round {round} x {x}"
                );
            }
            let timing = &renderer.chain_timing;
            if on_gpu {
                assert_eq!(
                    timing.cpu_distinct, 0,
                    "base {base:#x} round {round}: CPU reconstruction ran"
                );
                assert_eq!(
                    timing.materialisations, 0,
                    "base {base:#x} round {round}: colour materialised"
                );
                assert!(
                    timing.byte_conversions >= 1,
                    "base {base:#x} round {round}: no byte conversion"
                );
            } else {
                assert!(
                    timing.cpu_distinct >= 1,
                    "base {base:#x} round {round}: CPU reconstruction expected"
                );
                assert_eq!(
                    timing.byte_conversions, 0,
                    "base {base:#x} round {round}: byte conversion spelled it"
                );
            }
        }
    }
}

/// Single-float word descriptors over a raw64
/// surface: their texel width differs from the
/// surface's, so no conversion shader spells them, and
/// the byte view copies the guest word into an R32
/// float image whose view routes the lane under
/// SWIZZLE1, with no materialisation and no CPU
/// reconstruction. Gamma and the magnitude spelling
/// decode from the guest bytes: gamma is a byte
/// spelling, and no image format takes a lane's
/// magnitude.
#[test]
fn float32_descriptors_convert_on_gpu() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else {
        return;
    };
    // (writer colour, base, selector, gamma, on GPU,
    // expected reader texels at x 0 and x 2). The colour
    // fragment packs U8, so the writer colour's bytes
    // are the first guest word a raw64 texel and the
    // second word is zero: x 0 reads that word, x 2 the
    // zero word beside it.
    let cases: &[([f32; 4], u32, u32, bool, bool, [[u8; 4]; 2])] = &[
        // F32 word 0x3f000000: one lane of 0.5 under
        // SWIZZLE1 selectors 5, 0, 2 and 6, alpha a fill
        // at 5, 0 and 2 and the lane itself at 6.
        (
            [0.0, 0.0, 0.0, 63.0 / 255.0],
            0x12,
            5,
            false,
            true,
            [[128, 128, 128, 255], [0, 0, 0, 255]],
        ),
        (
            [0.0, 0.0, 0.0, 63.0 / 255.0],
            0x12,
            0,
            false,
            true,
            [[128, 0, 0, 255], [0, 0, 0, 255]],
        ),
        (
            [0.0, 0.0, 0.0, 63.0 / 255.0],
            0x12,
            2,
            false,
            true,
            [[128, 255, 255, 255], [0, 255, 255, 255]],
        ),
        (
            [0.0, 0.0, 0.0, 63.0 / 255.0],
            0x12,
            6,
            false,
            true,
            [[0, 0, 0, 128], [0, 0, 0, 0]],
        ),
        // F32 under gamma decodes, pixels exact.
        (
            [0.0, 0.0, 0.0, 63.0 / 255.0],
            0x12,
            5,
            true,
            true,
            [[128, 128, 128, 255], [0, 0, 0, 255]],
        ),
        // F32M decodes: the magnitude of -0.5, where
        // an R32 image would sample the signed lane
        // whole.
        (
            [0.0, 0.0, 0.0, 191.0 / 255.0],
            0x13,
            5,
            false,
            true,
            [[128, 128, 128, 255], [0, 0, 0, 255]],
        ),
    ];
    for &(colour, base, sel, gamma, on_gpu, expected) in cases {
        let mut renderer = GxmSceneRenderer::new(&device);
        let mut quad = draw(colour);
        quad.viewport = [1.0, 1.0, 2.0, -2.0, 0.5, 0.5];
        quad.gxp.as_mut().expect("gxp").viewport = quad.viewport;
        let mut writer = scene(vec![quad]);
        {
            let target = writer.target.as_mut().expect("target");
            target.data_addr = 0x1000;
            target.width = 2;
            target.height = 4;
            target.stride_px = 2;
            target.format = 0x0100_0000;
        }
        let mut bound = textured_draw(2, 0.0, 1.0);
        bound.viewport = [4.0, 4.0, 2.0, -2.0, 0.5, 0.5];
        bound.gxp.as_mut().expect("gxp").viewport = bound.viewport;
        {
            let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
            tex.data_addr = 0x1000;
            tex.width = 4;
            tex.height = 4;
            tex.base_format = base;
            tex.texel = TexelSeam::Rgba16Float;
            tex.swizzle = sel << 12;
            tex.row_bytes = 16;
            tex.gamma = gamma;
            tex.guest_bytes_unwritten = true;
            tex.rgba = Texels::ready(vec![0; 4 * 4 * 8]);
        }
        let mut reader = scene(vec![bound]);
        reader.target.as_mut().expect("target").data_addr = 0x3000;
        let chain = [writer, reader];
        for round in 0..2 {
            let targets = chain_drawn(
                renderer
                    .draw_chain(&device, &chain, [0.0, 0.0, 1.0, 1.0], 32)
                    .expect("float32 descriptor chain"),
            );
            for (x, pixel) in [(0usize, expected[0]), (2, expected[1])] {
                assert_eq!(
                    texel(&targets[1].rgba, x, 0),
                    pixel,
                    "base {base:#x} selector {sel} gamma {gamma} round {round} x {x}"
                );
            }
            let timing = &renderer.chain_timing;
            if on_gpu {
                assert_eq!(
                    timing.cpu_distinct, 0,
                    "base {base:#x} round {round}: CPU reconstruction ran"
                );
                assert_eq!(
                    timing.materialisations, 0,
                    "base {base:#x} round {round}: colour materialised"
                );
                assert!(
                    timing.byte_conversions >= 1,
                    "base {base:#x} round {round}: no byte conversion"
                );
            } else {
                assert!(
                    timing.cpu_distinct >= 1,
                    "base {base:#x} round {round}: CPU reconstruction expected"
                );
                assert_eq!(
                    timing.byte_conversions, 0,
                    "base {base:#x} round {round}: byte conversion spelled it"
                );
            }
        }
    }
}

/// Descriptors no image format spells whole over a
/// raw64 surface: gamma narrow lanes (whose alpha the
/// sRGB view must not decode), three-lane, the unsigned
/// and signed words, the magnitude float and the
/// packed-float words (whose all-ones exponent the
/// established decode spells finite, where their image
/// formats spell infinity or NaN). The byte view's
/// copies land the guest byte space in scratch and a
/// decode pass replays the CPU decode per texel, so
/// none of them materialises or reconstructs on the
/// CPU, and the pixels are the reconstruction's exact.
#[test]
fn guest_decode_descriptors_convert_on_gpu() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else {
        return;
    };
    // (writer colour, base, seam, selector, width,
    // gamma, expected reader texels at x 0 and x 2). The
    // colour fragment packs U8, so the writer colour's
    // bytes are the first four guest bytes a raw64 texel
    // and the last four are zero; the row is two texels.
    let plain = [10.0 / 255.0, 56.0 / 255.0, 100.0 / 255.0, 52.0 / 255.0];
    let cases: &[([f32; 4], u32, TexelSeam, u32, u32, bool, [[u8; 4]; 2])] = &[
        // U8 under gamma, SWIZZLE1 selector 6: the lane
        // lands in alpha, which the sRGB view leaves
        // linear - 10, not the decoded 1 a narrow sRGB
        // image routed to alpha would spell.
        (plain, 0x00, TexelSeam::Rgba8, 6, 8, true, [[0, 0, 0, 10], [0, 0, 0, 100]]),
        // U8U8 under gamma, selector 2: [r, r, r, g]
        // decoded as bytes first, so alpha stays the
        // raw 56 and the colour lanes decode 10 to 1.
        (plain, 0x07, TexelSeam::Rgba8, 2, 8, true, [[1, 1, 1, 56], [0, 0, 0, 0]]),
        // U8U8U8, selector 1 swaps the outer lanes.
        (plain, 0x98, TexelSeam::Rgba8, 1, 4, false, [[100, 56, 10, 255], [0, 0, 52, 255]]),
        // S8S8S8 on the half seam, selector 0: signed
        // lanes keep their scale, opaque.
        (
            plain,
            0x99,
            TexelSeam::Rgba16Float,
            0,
            4,
            false,
            [[20, 112, 201, 255], [104, 0, 0, 255]],
        ),
        // U16, selector 5: the byte seam quantises the
        // lane to 56, as every other path spells it.
        (plain, 0x09, TexelSeam::Rgba8, 5, 8, false, [[56, 56, 56, 255], [0, 0, 0, 255]]),
        // U16U16U16U16, selector 1 swaps the outer
        // quantised lanes; the reader's second named
        // texel is the same first texel at this width.
        (plain, 0x1c, TexelSeam::Rgba8, 1, 2, false, [[0, 52, 56, 0], [0, 52, 56, 0]]),
        // U32 and S32, selector 5: the one word scaled
        // by its whole range, quantised or half-held.
        (plain, 0x17, TexelSeam::Rgba8, 5, 4, false, [[52, 52, 52, 255], [0, 0, 0, 255]]),
        (
            plain,
            0x18,
            TexelSeam::Rgba16Float,
            5,
            4,
            false,
            [[104, 104, 104, 255], [0, 0, 0, 255]],
        ),
        // F32M: the magnitude of -0.5.
        (
            [0.0, 0.0, 0.0, 191.0 / 255.0],
            0x13,
            TexelSeam::Rgba16Float,
            5,
            4,
            false,
            [[128, 128, 128, 255], [0, 0, 0, 255]],
        ),
        // F11F11F10 and SE5M9M9M9 over an all-ones word:
        // exponent 31 spells a large finite lane in the
        // established decode, saturating the half seam,
        // where the packed image formats spell NaN.
        (
            [1.0, 1.0, 1.0, 1.0],
            0x1a,
            TexelSeam::Rgba16Float,
            0,
            4,
            false,
            [[255, 255, 255, 255], [0, 0, 0, 255]],
        ),
        (
            [1.0, 1.0, 1.0, 1.0],
            0x19,
            TexelSeam::Rgba16Float,
            0,
            4,
            false,
            [[255, 255, 255, 255], [0, 0, 0, 255]],
        ),
    ];
    for &(colour, base, seam, sel, width, gamma, expected) in cases {
        let mut renderer = GxmSceneRenderer::new(&device);
        let mut quad = draw(colour);
        quad.viewport = [1.0, 1.0, 2.0, -2.0, 0.5, 0.5];
        quad.gxp.as_mut().expect("gxp").viewport = quad.viewport;
        let mut writer = scene(vec![quad]);
        {
            let target = writer.target.as_mut().expect("target");
            target.data_addr = 0x1000;
            target.width = 2;
            target.height = 4;
            target.stride_px = 2;
            target.format = 0x0100_0000;
        }
        let mut bound = textured_draw(2, 0.0, 1.0);
        bound.viewport = [4.0, 4.0, 2.0, -2.0, 0.5, 0.5];
        bound.gxp.as_mut().expect("gxp").viewport = bound.viewport;
        {
            let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
            tex.data_addr = 0x1000;
            tex.width = width;
            tex.height = 4;
            tex.base_format = base;
            tex.texel = seam;
            tex.swizzle = sel << 12;
            tex.row_bytes = 16;
            tex.gamma = gamma;
            tex.guest_bytes_unwritten = true;
            let seam_bytes = match seam {
                TexelSeam::Rgba16Float => 8,
                _ => 4,
            };
            tex.rgba = Texels::ready(vec![0; (width * 4) as usize * seam_bytes]);
        }
        let mut reader = scene(vec![bound]);
        reader.target.as_mut().expect("target").data_addr = 0x3000;
        let chain = [writer, reader];
        for round in 0..2 {
            let targets = chain_drawn(
                renderer
                    .draw_chain(&device, &chain, [0.0, 0.0, 1.0, 1.0], 32)
                    .expect("guest decode descriptor chain"),
            );
            for (x, pixel) in [(0usize, expected[0]), (2, expected[1])] {
                assert_eq!(
                    texel(&targets[1].rgba, x, 0),
                    pixel,
                    "base {base:#x} selector {sel} gamma {gamma} round {round} x {x}"
                );
            }
            let timing = &renderer.chain_timing;
            assert_eq!(
                timing.cpu_distinct, 0,
                "base {base:#x} round {round}: CPU reconstruction ran"
            );
            assert_eq!(
                timing.materialisations, 0,
                "base {base:#x} round {round}: colour materialised"
            );
            assert!(
                timing.byte_conversions >= 1,
                "base {base:#x} round {round}: no byte conversion"
            );
        }
    }
}

/// A three-lane descriptor at the phone shape's size:
/// a 720x408 raw64 surface read as a 1920x408 U8U8U8
/// descriptor at its pitch, so the CPU reconstruction
/// and its upload price against the GPU guest decode
/// on the same workload.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_guest_decode_descriptor_chain() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else {
        return;
    };
    let mut renderer = GxmSceneRenderer::new(&device);
    let mut quad = draw([0.5, 0.25, 0.0, 1.0]);
    quad.viewport = [360.0, 204.0, 2.0, -2.0, 0.5, 0.5];
    quad.gxp.as_mut().expect("gxp").viewport = quad.viewport;
    let mut colour = scene(vec![quad]);
    {
        let target = colour.target.as_mut().expect("target");
        target.data_addr = 0x10_0000;
        target.width = 720;
        target.height = 408;
        target.stride_px = 720;
        target.format = 0x1100_0000;
    }
    let mut bound = textured_draw(2, 0.0, 1.0);
    bound.viewport = [4.0, 4.0, 2.0, -2.0, 0.5, 0.5];
    bound.gxp.as_mut().expect("gxp").viewport = bound.viewport;
    {
        let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x10_0000;
        tex.width = 1920;
        tex.height = 408;
        tex.base_format = 0x98;
        tex.texel = TexelSeam::Rgba8;
        tex.swizzle = 0;
        tex.row_bytes = 5760;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready(vec![0; 1920 * 408 * 4]);
    }
    let mut reader = scene(vec![bound]);
    reader.target.as_mut().expect("target").data_addr = 0x40_0000;
    let chain = [colour, reader];
    let rounds = 30;
    let mut started = std::time::Instant::now();
    for round in 0..rounds + 3 {
        match renderer
            .draw_chain(&device, &chain, [0.0, 0.0, 1.0, 1.0], 32)
            .expect("bench chain")
        {
            GxmChainOutcome::Drawn(_) => {}
            GxmChainOutcome::Ineligible(reason) => {
                panic!("bench chain refused: {}", reason.as_str())
            }
        }
        if round == 2 {
            started = std::time::Instant::now();
        }
    }
    let timing = &renderer.chain_timing;
    eprintln!(
        "bench_guest_decode_descriptor_chain: {} rounds in {:.1}ms ({:.2}ms/chain), \
         cpu_distinct {}, materialisations {}, byte_conversions {}, \
         tex_misses {}, tex_upload_kb {}",
        rounds,
        started.elapsed().as_secs_f64() * 1000.0,
        started.elapsed().as_secs_f64() * 1000.0 / rounds as f64,
        timing.cpu_distinct,
        timing.materialisations,
        timing.byte_conversions,
        timing.texture_misses,
        timing.texture_upload_bytes / 1024
    );
}

/// A single-float descriptor at the phone shape's
/// size: a 720x408 raw64 surface read as a 1440x408
/// F32 descriptor at its pitch, so the CPU
/// reconstruction and its upload price against the
/// GPU byte view on the same workload.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_float32_descriptor_chain() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else {
        return;
    };
    let mut renderer = GxmSceneRenderer::new(&device);
    let mut quad = draw([0.5, 0.25, 0.0, 1.0]);
    quad.viewport = [360.0, 204.0, 2.0, -2.0, 0.5, 0.5];
    quad.gxp.as_mut().expect("gxp").viewport = quad.viewport;
    let mut colour = scene(vec![quad]);
    {
        let target = colour.target.as_mut().expect("target");
        target.data_addr = 0x10_0000;
        target.width = 720;
        target.height = 408;
        target.stride_px = 720;
        target.format = 0x1100_0000;
    }
    let mut bound = textured_draw(2, 0.0, 1.0);
    bound.viewport = [4.0, 4.0, 2.0, -2.0, 0.5, 0.5];
    bound.gxp.as_mut().expect("gxp").viewport = bound.viewport;
    {
        let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x10_0000;
        tex.width = 1440;
        tex.height = 408;
        tex.base_format = 0x12;
        tex.texel = TexelSeam::Rgba16Float;
        tex.swizzle = 5 << 12;
        tex.row_bytes = 5760;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready(vec![0; 1440 * 408 * 8]);
    }
    let mut reader = scene(vec![bound]);
    reader.target.as_mut().expect("target").data_addr = 0x40_0000;
    let chain = [colour, reader];
    let rounds = 30;
    let mut started = std::time::Instant::now();
    for round in 0..rounds + 3 {
        match renderer
            .draw_chain(&device, &chain, [0.0, 0.0, 1.0, 1.0], 32)
            .expect("bench chain")
        {
            GxmChainOutcome::Drawn(_) => {}
            GxmChainOutcome::Ineligible(reason) => {
                panic!("bench chain refused: {}", reason.as_str())
            }
        }
        if round == 2 {
            started = std::time::Instant::now();
        }
    }
    let timing = &renderer.chain_timing;
    eprintln!(
        "bench_float32_descriptor_chain: {} rounds in {:.1}ms ({:.2}ms/chain), \
         cpu_distinct {}, materialisations {}, byte_conversions {}, \
         tex_misses {}, tex_upload_kb {}",
        rounds,
        started.elapsed().as_secs_f64() * 1000.0,
        started.elapsed().as_secs_f64() * 1000.0 / rounds as f64,
        timing.cpu_distinct,
        timing.materialisations,
        timing.byte_conversions,
        timing.texture_misses,
        timing.texture_upload_bytes / 1024
    );
}

/// A word-lane descriptor at the phone shape's size: a
/// 720x408 raw64 surface read as a 1440x408 F16F16
/// descriptor at its pitch, so the CPU reconstruction
/// and its upload price against the GPU byte view on the
/// same workload.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_word_lane_descriptor_chain() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else {
        return;
    };
    let mut renderer = GxmSceneRenderer::new(&device);
    let mut quad = draw([0.5, 0.25, 0.0, 1.0]);
    quad.viewport = [360.0, 204.0, 2.0, -2.0, 0.5, 0.5];
    quad.gxp.as_mut().expect("gxp").viewport = quad.viewport;
    let mut colour = scene(vec![quad]);
    {
        let target = colour.target.as_mut().expect("target");
        target.data_addr = 0x10_0000;
        target.width = 720;
        target.height = 408;
        target.stride_px = 720;
        target.format = 0x1100_0000;
    }
    let mut bound = textured_draw(2, 0.0, 1.0);
    bound.viewport = [4.0, 4.0, 2.0, -2.0, 0.5, 0.5];
    bound.gxp.as_mut().expect("gxp").viewport = bound.viewport;
    {
        let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x10_0000;
        tex.width = 1440;
        tex.height = 408;
        tex.base_format = 0x11;
        tex.texel = TexelSeam::Rgba16Float;
        tex.swizzle = 0;
        tex.row_bytes = 5760;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready(vec![0; 1440 * 408 * 8]);
    }
    let mut reader = scene(vec![bound]);
    reader.target.as_mut().expect("target").data_addr = 0x40_0000;
    let chain = [colour, reader];
    let rounds = 30;
    let mut started = std::time::Instant::now();
    for round in 0..rounds + 3 {
        match renderer
            .draw_chain(&device, &chain, [0.0, 0.0, 1.0, 1.0], 32)
            .expect("bench chain")
        {
            GxmChainOutcome::Drawn(_) => {}
            GxmChainOutcome::Ineligible(reason) => {
                panic!("bench chain refused: {}", reason.as_str())
            }
        }
        if round == 2 {
            started = std::time::Instant::now();
        }
    }
    let timing = &renderer.chain_timing;
    eprintln!(
        "bench_word_lane_descriptor_chain: {} rounds in {:.1}ms ({:.2}ms/chain), \
         cpu_distinct {}, materialisations {}, byte_conversions {}, \
         tex_misses {}, tex_upload_kb {}",
        rounds,
        started.elapsed().as_secs_f64() * 1000.0,
        started.elapsed().as_secs_f64() * 1000.0 / rounds as f64,
        timing.cpu_distinct,
        timing.materialisations,
        timing.byte_conversions,
        timing.texture_misses,
        timing.texture_upload_bytes / 1024
    );
}


/// A square descriptor over an earlier surface converts
/// on the GPU, 2D and cube alike: substitution cannot
/// know the sampler, so planning replicates the one
/// converted face over a cube image's six layers where
/// the sampler is a cube, exactly as the CPU
/// reconstruction's upload replicated it. No
/// materialisation, no CPU reconstruction, pixels exact
/// on every face direction named.
#[test]
fn square_descriptors_convert_on_gpu() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else {
        return;
    };
    // (writer format, writer colour, base, selector,
    // gamma, cube direction, expected texel)
    let cases: &[(u32, [f32; 4], u32, u32, bool, Option<[f32; 3]>, [u8; 4])] = &[
        // Byte view, 2D: selector 1 swaps the outer lanes.
        (
            0,
            [1.0, 0.0, 0.0, 1.0],
            0x0c,
            1,
            false,
            None,
            [0, 0, 255, 255],
        ),
        // Byte view on a cube sampler, two face directions.
        (
            0,
            [1.0, 0.0, 0.0, 1.0],
            0x0c,
            1,
            false,
            Some([1.0, 0.0, 0.0]),
            [0, 0, 255, 255],
        ),
        (
            0,
            [1.0, 0.0, 0.0, 1.0],
            0x0c,
            1,
            false,
            Some([0.0, 0.0, -1.0]),
            [0, 0, 255, 255],
        ),
        // Byte view under gamma with lane routing on a
        // cube sampler: the sRGB cube view routes after
        // the decode, alpha uncrossed at selector 1.
        (
            0,
            [0.5, 0.0, 0.0, 1.0],
            0x0c,
            1,
            true,
            Some([0.0, 1.0, 0.0]),
            [0, 0, 55, 255],
        ),
        // Guest decode under gamma with an alpha-crossing
        // selector on a cube sampler: the bytes permute
        // before the sRGB view decodes, alpha linear,
        // replicated over the cube layers whole.
        (
            0,
            [0.5, 0.0, 0.0, 1.0],
            0x0c,
            2,
            true,
            Some([0.0, 1.0, 0.0]),
            [255, 0, 0, 128],
        ),
        // Single-float byte view on a cube sampler: the
        // writer bytes spell one F32 word of 0.5 a
        // texel, replicated over the cube layers whole.
        (
            0,
            [0.0, 0.0, 0.0, 63.0 / 255.0],
            0x12,
            5,
            false,
            Some([0.0, 1.0, 0.0]),
            [128, 128, 128, 255],
        ),
        // Shader conversion over a packed-float surface,
        // 2D and cube: selector 1 crosses the surface's
        // own spelling, so no direct view binds it.
        (
            0x4100_0000,
            [1.0, 0.0, 0.0, 1.0],
            0x9a,
            1,
            false,
            None,
            [0, 0, 255, 255],
        ),
        (
            0x4100_0000,
            [1.0, 0.0, 0.0, 1.0],
            0x9a,
            1,
            false,
            Some([-1.0, 0.0, 0.0]),
            [0, 0, 255, 255],
        ),
    ];
    for &(format, colour, base, sel, gamma, cube, expected) in cases {
        let mut renderer = GxmSceneRenderer::new(&device);
        let mut quad = draw(colour);
        quad.viewport = [2.0, 2.0, 2.0, -2.0, 0.5, 0.5];
        quad.gxp.as_mut().expect("gxp").viewport = quad.viewport;
        let mut writer = scene(vec![quad]);
        {
            let target = writer.target.as_mut().expect("target");
            target.data_addr = 0x1000;
            target.width = 4;
            target.height = 4;
            target.stride_px = 4;
            target.format = format;
        }
        let mut bound = match cube {
            Some(direction) => cube_draw(direction),
            None => textured_draw(2, 0.5, 0.5),
        };
        {
            let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
            tex.data_addr = 0x1000;
            tex.width = 4;
            tex.height = 4;
            tex.faces = 1;
            tex.base_format = base;
            tex.texel = TexelSeam::Rgba8;
            tex.swizzle = sel << 12;
            tex.row_bytes = 16;
            tex.gamma = gamma;
            tex.levels = 1;
            tex.guest_bytes_unwritten = true;
            tex.rgba = Texels::ready(vec![0; 4 * 4 * 4]);
        }
        let mut reader = scene(vec![bound]);
        reader.target.as_mut().expect("target").data_addr = 0x3000;
        let chain = [writer, reader];
        for round in 0..2 {
            let targets = chain_drawn(
                renderer
                    .draw_chain(&device, &chain, [0.0, 0.0, 1.0, 1.0], 32)
                    .expect("square descriptor chain"),
            );
            assert!(
                targets[1].rgba.chunks_exact(4).all(|t| t == expected),
                "format {format:#x} base {base:#x} sel {sel} gamma {gamma} \
                 cube {cube:?} round {round}: {:?}",
                texel(&targets[1].rgba, 0, 0)
            );
            let timing = &renderer.chain_timing;
            assert_eq!(
                timing.cpu_distinct, 0,
                "base {base:#x} cube {cube:?} round {round}: CPU reconstruction ran"
            );
            assert_eq!(
                timing.materialisations, 0,
                "base {base:#x} cube {cube:?} round {round}: colour materialised"
            );
            assert!(
                timing.conversions >= 1,
                "base {base:#x} cube {cube:?} round {round}: no GPU conversion"
            );
        }
    }
}

/// A square descriptor at size, read on a cube sampler:
/// a 1024x1024 identity surface sampled as its own
/// square spelling under selector 1, so the CPU
/// reconstruction, its upload and the cube replication
/// price against the GPU byte view and layer copy.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_square_cube_descriptor_chain() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else {
        return;
    };
    let mut renderer = GxmSceneRenderer::new(&device);
    let mut quad = draw([0.5, 0.25, 0.0, 1.0]);
    quad.viewport = [512.0, 512.0, 512.0, -512.0, 0.5, 0.5];
    quad.gxp.as_mut().expect("gxp").viewport = quad.viewport;
    let mut writer = scene(vec![quad]);
    {
        let target = writer.target.as_mut().expect("target");
        target.data_addr = 0x10_0000;
        target.width = 1024;
        target.height = 1024;
        target.stride_px = 1024;
    }
    let mut bound = cube_draw([1.0, 0.0, 0.0]);
    {
        let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x10_0000;
        tex.width = 1024;
        tex.height = 1024;
        tex.faces = 1;
        tex.base_format = 0x0c;
        tex.swizzle = 1 << 12;
        tex.row_bytes = 4096;
        tex.levels = 1;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready(vec![0; 1024 * 1024 * 4]);
    }
    let mut reader = scene(vec![bound]);
    reader.target.as_mut().expect("target").data_addr = 0x80_0000;
    let chain = [writer, reader];
    let rounds = 30;
    let mut started = std::time::Instant::now();
    for round in 0..rounds + 3 {
        match renderer
            .draw_chain(&device, &chain, [0.0, 0.0, 1.0, 1.0], 32)
            .expect("bench chain")
        {
            GxmChainOutcome::Drawn(_) => {}
            GxmChainOutcome::Ineligible(reason) => {
                panic!("bench chain refused: {}", reason.as_str())
            }
        }
        if round == 2 {
            started = std::time::Instant::now();
        }
    }
    let timing = &renderer.chain_timing;
    eprintln!(
        "bench_square_cube_descriptor_chain: {} rounds in {:.1}ms ({:.2}ms/chain), \
         cpu_distinct {}, materialisations {}, byte_conversions {}, \
         tex_misses {}, tex_upload_kb {}",
        rounds,
        started.elapsed().as_secs_f64() * 1000.0,
        started.elapsed().as_secs_f64() * 1000.0 / rounds as f64,
        timing.cpu_distinct,
        timing.materialisations,
        timing.byte_conversions,
        timing.texture_misses,
        timing.texture_upload_bytes / 1024
    );
}

/// A narrow descriptor at the phone shape's size: a
/// 720x408 raw64 surface read as a 2880x408 U8 descriptor
/// at its pitch, so the CPU reconstruction and its upload
/// price against the GPU byte view on the same workload.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_narrow_byte_descriptor_chain() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else {
        return;
    };
    let mut renderer = GxmSceneRenderer::new(&device);
    let mut quad = draw([0.5, 0.0, 0.0, 1.0]);
    quad.viewport = [360.0, 204.0, 2.0, -2.0, 0.5, 0.5];
    quad.gxp.as_mut().expect("gxp").viewport = quad.viewport;
    let mut colour = scene(vec![quad]);
    {
        let target = colour.target.as_mut().expect("target");
        target.data_addr = 0x10_0000;
        target.width = 720;
        target.height = 408;
        target.stride_px = 720;
        target.format = 0x1100_0000;
    }
    let mut bound = textured_draw(2, 0.0, 1.0);
    bound.viewport = [4.0, 4.0, 2.0, -2.0, 0.5, 0.5];
    bound.gxp.as_mut().expect("gxp").viewport = bound.viewport;
    {
        let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x10_0000;
        tex.width = 2880;
        tex.height = 408;
        tex.base_format = 0x00;
        tex.texel = TexelSeam::Rgba8;
        tex.swizzle = 5 << 12;
        tex.row_bytes = 5760;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready(vec![0; 2880 * 408 * 4]);
    }
    let mut reader = scene(vec![bound]);
    reader.target.as_mut().expect("target").data_addr = 0x40_0000;
    let chain = [colour, reader];
    let rounds = 30;
    let mut started = std::time::Instant::now();
    for round in 0..rounds + 3 {
        match renderer
            .draw_chain(&device, &chain, [0.0, 0.0, 1.0, 1.0], 32)
            .expect("bench chain")
        {
            GxmChainOutcome::Drawn(_) => {}
            GxmChainOutcome::Ineligible(reason) => {
                panic!("bench chain refused: {}", reason.as_str())
            }
        }
        if round == 2 {
            started = std::time::Instant::now();
        }
    }
    let timing = &renderer.chain_timing;
    eprintln!(
        "bench_narrow_byte_descriptor_chain: {} rounds in {:.1}ms ({:.2}ms/chain), \
         cpu_distinct {}, materialisations {}, byte_conversions {}, \
         tex_misses {}, tex_upload_kb {}",
        rounds,
        started.elapsed().as_secs_f64() * 1000.0,
        started.elapsed().as_secs_f64() * 1000.0 / rounds as f64,
        timing.cpu_distinct,
        timing.materialisations,
        timing.byte_conversions,
        timing.texture_misses,
        timing.texture_upload_bytes / 1024
    );
}

/// The phone log's mixed shape at full size: a 720x408
/// raw64 colour surface, a tiled D16 plane where it
/// ends, and a 1440x408 S8 descriptor four bytes into
/// the surface whose last texel is the plane's first
/// two samples. Timed whole-chain so the CPU
/// reconstruction and its upload price against the
/// GPU byte view and patch on the same workload.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_mixed_tail_chain() {
    bench_mixed_phone_tail(0x0255_50fd, 0, "bench_mixed_tail_chain");
}

/// The phone shape with a tiled S8D24 writer instead:
/// the same descriptor tail is the packed word's first
/// sample, so the CPU reconstruction and the GPU patch
/// price the stencil-aspect load on the same workload.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_mixed_s8d24_tail_chain() {
    bench_mixed_phone_tail(0x0137_70fd, 0xa5, "bench_mixed_s8d24_tail_chain");
}

/// The large patch timed whole-chain: 8196 injected
/// bytes over a 16 KiB descriptor, so the CPU
/// reconstruction prices against the GPU patch past
/// the old bound on the same workload.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_mixed_large_patch_chain() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else {
        return;
    };
    let mut renderer = GxmSceneRenderer::new(&device);
    let chain = mixed_large_patch_chain();
    let rounds = 100;
    let mut started = std::time::Instant::now();
    for round in 0..rounds + 3 {
        match renderer
            .draw_chain(&device, &chain, [0.0, 0.0, 1.0, 1.0], 32)
            .expect("bench chain")
        {
            GxmChainOutcome::Drawn(_) => {}
            GxmChainOutcome::Ineligible(reason) => {
                panic!("bench chain refused: {}", reason.as_str())
            }
        }
        if round == 2 {
            started = std::time::Instant::now();
        }
    }
    let timing = &renderer.chain_timing;
    eprintln!(
        "bench_mixed_large_patch_chain: {} rounds in {:.1}ms ({:.2}ms/chain), \
         cpu_distinct {}, materialisations {}, byte_conversions {}",
        rounds,
        started.elapsed().as_secs_f64() * 1000.0,
        started.elapsed().as_secs_f64() * 1000.0 / rounds as f64,
        timing.cpu_distinct,
        timing.materialisations,
        timing.byte_conversions
    );
}

fn bench_mixed_phone_tail(zls: u32, stencil_clear: u8, label: &str) {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else {
        return;
    };
    let mut renderer = GxmSceneRenderer::new(&device);
    let mut quad = draw([0.0, 1.0, 0.0, 1.0]);
    quad.viewport = [360.0, 204.0, 2.0, -2.0, 0.5, 0.5];
    quad.gxp.as_mut().expect("gxp").viewport = quad.viewport;
    let mut colour = scene(vec![quad]);
    {
        let target = colour.target.as_mut().expect("target");
        target.data_addr = 0x10_0000;
        target.width = 720;
        target.height = 408;
        target.stride_px = 720;
        target.format = 0x1100_0000;
    }
    let mut depth_only = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    depth_only.target = None;
    depth_only.depth_addr = 0x10_0000 + 720 * 408 * 8;
    depth_only.stencil_addr = 0;
    depth_only.depth_extent = Some((720, 408));
    depth_only.zls_control = zls;
    depth_only.stencil_clear = stencil_clear;
    let mut reader = mixed_reader();
    {
        let tex = &mut Arc::make_mut(&mut reader.draws[0].gxp.as_mut().expect("gxp").textures)[0]
            .tex;
        tex.data_addr = 0x10_0004;
        tex.width = 1440;
        tex.height = 408;
        tex.base_format = 0x0d;
        tex.texel = TexelSeam::Rgba16Float;
        tex.row_bytes = 5760;
        tex.rgba = Texels::ready(vec![0; 1440 * 408 * 8]);
    }
    let chain = [colour, depth_only, reader];
    let rounds = 30;
    let mut started = std::time::Instant::now();
    for round in 0..rounds + 3 {
        match renderer
            .draw_chain(&device, &chain, [0.0, 0.0, 1.0, 1.0], 32)
            .expect("bench chain")
        {
            GxmChainOutcome::Drawn(_) => {}
            GxmChainOutcome::Ineligible(reason) => {
                panic!("bench chain refused: {}", reason.as_str())
            }
        }
        if round == 2 {
            // Warmup done: pipelines and pools are warm.
            started = std::time::Instant::now();
        }
    }
    // The timing window holds the last chains whole:
    // its counters are the steady per-window totals.
    let timing = &renderer.chain_timing;
    let (cpu_distinct, materialisations, byte_conversions) = (
        timing.cpu_distinct,
        timing.materialisations,
        timing.byte_conversions,
    );
    let tex_misses = timing.texture_misses;
    let tex_upload_kb = timing.texture_upload_bytes / 1024;
    eprintln!(
        "{label}: {} rounds in {:.1}ms ({:.2}ms/chain), cpu_distinct {cpu_distinct}, \
         materialisations {materialisations}, byte_conversions {byte_conversions}, \
         tex_misses {tex_misses}, tex_upload_kb {tex_upload_kb}",
        rounds,
        started.elapsed().as_secs_f64() * 1000.0,
        started.elapsed().as_secs_f64() * 1000.0 / rounds as f64
    );
}

#[test]
fn cull_and_sampler_follow_the_software_and_wide_rules() {
    // Only MVP-space draws cull, as the software
    // rasteriser spells it; a fullscreen/2D draw keeps
    // both windings whatever the sticky guest mode says.
    assert_eq!(effective_cull_mode(&DrawSpace::Ndc, 1), 0);
    assert_eq!(effective_cull_mode(&DrawSpace::Pixel, 2), 0);
    assert_eq!(effective_cull_mode(&DrawSpace::Mvp([0.0; 16]), 1), 1);
    assert_eq!(effective_cull_mode(&DrawSpace::Mvp([0.0; 16]), 3), 3);
    // A wide descriptor the guest filters linearly asks
    // for linear; the device format proof decides.
    let mut bound = textured_draw(2, 0.0, 1.0);
    let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
    tex.base_format = 0x9a;
    tex.texel = TexelSeam::Rgba16Float;
    tex.min_filter_linear = true;
    tex.mag_filter_linear = true;
    assert!(texture_filter_linear(tex, 1));
    tex.base_format = 0x0c;
    tex.texel = TexelSeam::Rgba8;
    assert!(texture_filter_linear(tex, 1));
}

#[test]
fn exact_sample_binds_the_gpu_image_and_inexact_materialises_once() {
    let reader = |width: u32, row_bytes: u32| {
        let mut bound = textured_draw(2, 0.0, 1.0);
        let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x1000;
        tex.width = width;
        tex.height = 4;
        tex.base_format = 0x0c;
        tex.row_bytes = row_bytes;
        tex.rgba = Texels::ready(vec![0; (width * 4 * 4) as usize]);
        tex.guest_bytes_unwritten = true;
        let mut reader = scene(vec![bound]);
        reader.target.as_mut().expect("target").data_addr = 0x3000;
        reader
    };
    let slot = || {
        let mut slot = LiveColour::new(TargetSurface {
            addr: 0x1000,
            width: 8,
            height: 4,
            stride_px: 8,
            format: 0,
            gamma: false,
        });
        slot.standing = true;
        slot.gpu = Some(null_colour(8, 4).reference(0));
        slot
    };
    // Exact: the retained image binds directly, the scene
    // is borrowed whole, and nothing crosses to the CPU.
    let exact = reader(8, 32);
    let (scene_out, direct) = substitute_rendered(
        &exact,
        &mut [slot()],
        &mut RetainedTargets::new(),
        &|_| panic!("exact sample must not materialise"),
        &mut |_| false,
        ConvertSupport::default(),
        &[],
        &|_| Ok(None),
    )
    .expect("exact sample");
    assert!(matches!(scene_out, std::borrow::Cow::Borrowed(_)));
    assert_eq!(direct.len(), 1);
    assert_eq!((direct[0].draw, direct[0].vertex, direct[0].unit), (0, false, 0));
    // Inexact window: bytes materialise once and cache on
    // the live surface, so a second reader reuses them.
    let window = reader(4, 16);
    let mut live = [slot()];
    let calls = std::cell::Cell::new(0);
    let materialize = |colours: &[ColourRef]| {
        calls.set(calls.get() + 1);
        Ok::<Vec<Arc<[u8]>>, VulkanError>(
            colours
                .iter()
                .map(|_| [255, 0, 0, 255].repeat(32).into())
                .collect(),
        )
    };
    for pass in 0..2 {
        let (scene_out, direct, _, claimed) = substitute_rendered_with_specs(
            &window,
            &mut live,
            &mut RetainedTargets::new(),
            &materialize,
            &mut |_| false,
            ConvertSupport::default(),
            &[],
            &[],
            &|_| Ok(None),
            &mut |_, _| None,
            &mut |_| false,
            &mut |_| false,
            &mut SelfWindowSpecCache::default(),
        )
        .expect("window sample");
        // The split names this scene's costs: one live
        // materialisation on the first pass alone, one
        // distinct CPU action and one cloned draw a pass.
        assert_eq!(
            (
                claimed.split.mat_live,
                claimed.split.cpu_distinct,
                claimed.split.clone_draws
            ),
            (u64::from(pass == 0), 1, 1),
            "substitute split counts"
        );
        assert!(direct.iter().all(|held| matches!(held.bind, SampleBind::Earlier)));
        let tex = &scene_out.draws[0].gxp.as_ref().expect("gxp").textures[0].tex;
        assert!(tex.rgba.chunks_exact(4).all(|t| t == [255, 0, 0, 255]));
    }
    assert_eq!(calls.get(), 1);
    // Two draws binding the same inexact descriptor share
    // the one reconstruction handle, so planning dedupes
    // them by identity instead of comparing bytes again.
    let mut twice = window.clone();
    twice.draws.push(twice.draws[0].clone());
    let (scene_out, _) = substitute_rendered(
        &twice,
        &mut live,
        &mut RetainedTargets::new(),
        &materialize,
        &mut |_| false,
        ConvertSupport::default(),
        &[],
        &|_| Ok(None),
    )
    .expect("twice sample");
    let first = &scene_out.draws[0].gxp.as_ref().expect("gxp").textures[0].tex;
    let second = &scene_out.draws[1].gxp.as_ref().expect("gxp").textures[0].tex;
    assert!(first.rgba.same_decode(&second.rgba));
    assert_eq!(calls.get(), 1);
}

#[test]
fn float_sample_binds_directly_and_a_crossed_spelling_falls_back_to_the_cpu() {
    // A U2F10F10F10 surface sampled in its own form binds
    // the half attachment whole, ahead of the conversion
    // shader that read zero on the phone.
    let mut bound = textured_draw(2, 0.0, 1.0);
    {
        let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x1000;
        tex.width = 8;
        tex.height = 4;
        tex.base_format = 0x9a;
        tex.row_bytes = 32;
        tex.rgba = Texels::ready(vec![0; 8 * 4 * 4]);
        tex.guest_bytes_unwritten = true;
    }
    let mut reader = scene(vec![bound]);
    reader.target.as_mut().expect("target").data_addr = 0x3000;
    let slot = || {
        let mut slot = LiveColour::new(TargetSurface {
            addr: 0x1000,
            width: 8,
            height: 4,
            stride_px: 8,
            format: 0x4100_0000,
            gamma: false,
        });
        slot.standing = true;
        let mut gpu = null_colour(8, 4).reference(0x4100_0000);
        gpu.kind = ColourKind::Float16;
        slot.gpu = Some(gpu);
        slot
    };
    let (scene_out, direct) = substitute_rendered(
        &reader,
        &mut [slot()],
        &mut RetainedTargets::new(),
        &|_| panic!("converted sample must not materialise"),
        &mut |_| true,
        ConvertSupport {
            shader: true,
            float_shader: true,
            byte: false,
            byte_lane: false,
            byte_word_snorm: false,
            byte_word_float: false,
            byte_float32: false,
            byte_decode: false,
            byte_decode_range: 0,
            byte_encode: false,
            byte_encode_raw: false,
            raw_seed: false,
            mip_unorm: true,
            mip_srgb: true,
            mip_half: true,
        },
        &[],
        &|_| Ok(None),
    )
    .expect("direct sample");
    assert!(matches!(scene_out, std::borrow::Cow::Borrowed(_)));
    assert_eq!(direct.len(), 1);
    assert_eq!((direct[0].draw, direct[0].vertex, direct[0].unit), (0, false, 0));
    match &direct[0].bind {
        SampleBind::Direct(source) => {
            assert_eq!((source.width, source.height), (8, 4));
            assert_eq!(source.kind, ColourKind::Float16);
        }
        _ => panic!("float sample binds directly"),
    }
    // A gamma spelling no view spells keeps the CPU
    // reconstruction whole: the materialised halves
    // encode to the guest word and decode back to half
    // texels on the float seam, never clamped bytes.
    let mut reader = reader;
    Arc::make_mut(&mut reader.draws[0].gxp.as_mut().expect("gxp").textures)[0]
        .tex
        .gamma = true;
    let readback: Arc<[u8]> = [0x3c00u16, 0x3800, 0x3400, 0x3c00]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect::<Vec<_>>()
        .repeat(32)
        .into();
    let (scene_out, direct) = substitute_rendered(
        &reader,
        &mut [slot()],
        &mut RetainedTargets::new(),
        &|colours: &[ColourRef]| {
            Ok(colours.iter().map(|_| readback.clone()).collect())
        },
        &mut |_| false,
        ConvertSupport::default(),
        &[],
        &|_| Ok(None),
    )
    .expect("cpu sample");
    assert!(matches!(scene_out, std::borrow::Cow::Owned(_)));
    assert!(direct.iter().all(|held| matches!(held.bind, SampleBind::Earlier)));
    let tex = &scene_out.draws[0].gxp.as_ref().expect("gxp").textures[0].tex;
    assert_eq!(tex.texel, TexelSeam::Rgba16Float);
    assert!(!tex.gamma);
    assert_eq!(tex.rgba.len(), 8 * 4 * 8);
    let texel: Vec<u8> = [0x3c00u16, 0x3800, 0x3400, 0x3c00]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect();
    assert!(tex.rgba.chunks_exact(8).all(|held| held == texel));
}

#[test]
fn logged_byte_view_overlay_converts_on_the_gpu() {
    // The logged chain: a 720x408 raw64 pass, a later pass
    // reformatting the same address as gamma U8U8U8U8, then
    // the 1440x408 word view. The reformatted surface's
    // pitch is half the descriptor's, so its rows overwrite
    // the first half of the guest byte space contiguously;
    // the copies spell that by landing each surface at its
    // own pitch, in pass order, with no materialisation.
    let mut bound = textured_draw(2, 0.25, 0.75);
    {
        let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x8ac5_fec0;
        tex.width = 1440;
        tex.height = 408;
        tex.faces = 1;
        tex.rgba = Texels::ready(vec![0; 1440 * 408 * 4]);
        tex.texel = TexelSeam::Rgba8;
        tex.base_format = 0x0c;
        tex.swizzle = 0;
        tex.guest_bytes_unwritten = true;
        tex.row_bytes = 5760;
        tex.gamma = true;
        tex.levels = 1;
        tex.mip_filter = 0;
        tex.compressed = None;
        tex.planar_yuv = None;
        tex.raw = Some(GpuRawExpand {
            src: vec![0; 5760 * 408].into(),
            width: 1440,
            height: 408,
            levels: 1,
            swizzle: 0,
            src_levels: vec![SrcLevel {
                byte_offset: 0,
                width: 1440,
                height: 408,
                blocks_x: 5760 / 4,
                blocks_y: 408,
                padded_x: 1440,
                padded_y: 408,
                swizzled: false,
            }],
            codec: None,
        });
    }
    let mut reader = scene(vec![bound]);
    reader.target.as_mut().expect("target").data_addr = 0x8a1c_0000;
    let slot = |format: u32, gamma: bool, kind: ColourKind| {
        let mut slot = LiveColour::new(TargetSurface {
            addr: 0x8ac5_fec0,
            width: 720,
            height: 408,
            stride_px: 720,
            format,
            gamma,
        });
        slot.standing = true;
        let mut gpu = null_colour(720, 408).reference(format);
        gpu.kind = kind;
        slot.gpu = Some(gpu);
        slot
    };
    let (scene_out, direct) = substitute_rendered(
        &reader,
        &mut [
            slot(0x1100_0000, false, ColourKind::Raw64),
            slot(0, true, ColourKind::Srgb8),
        ],
        &mut RetainedTargets::new(),
        &|_| panic!("byte view must not materialise"),
        &mut |_| true,
        ConvertSupport {
            shader: false,
            float_shader: false,
            byte: true,
            byte_lane: true,
            byte_word_snorm: true,
            byte_word_float: true,
            byte_float32: true,
            byte_decode: false,
            byte_decode_range: 0,
            byte_encode: true,
            byte_encode_raw: true,
            raw_seed: true,
            mip_unorm: true,
            mip_srgb: true,
            mip_half: true,
        },
        &[],
        &|_| Ok(None),
    )
    .expect("byte view sample");
    assert!(matches!(scene_out, std::borrow::Cow::Borrowed(_)));
    assert_eq!(direct.len(), 1);
    match &direct[0].bind {
        SampleBind::Convert(ConvertBind::Byte {
                copies,
                row_bytes,
                components,
                offset,
                ..
            }) => {
                assert_eq!(*offset, 0);
            assert_eq!(*components, 0);
            assert_eq!(*row_bytes, 5760);
            assert_eq!(copies.len(), 2);
            assert_eq!(
                copies
                    .iter()
                    .map(|copy| (copy.guest_bpp, copy.pitch_px, copy.rows))
                    .collect::<Vec<_>>(),
                [(8, 720, 408), (4, 720, 408)]
            );
            assert_eq!(copies[0].source.kind, ColourKind::Raw64);
            assert_eq!(copies[1].source.kind, ColourKind::Srgb8);
        }
        _ => panic!("byte view binds a conversion"),
    }
}

#[test]
fn logged_offset_and_padded_pitch_views_convert_on_the_gpu() {
    // The two materialisations the log still named: the
    // word view four bytes into the raw64 and reformatted
    // surfaces, and the half view at the tight pitch over
    // the padded-pitch raw64 surface. Both spell guest
    // byte rows the copies build in scratch, so neither
    // materialises.
    let reader = |addr: u32, width: u32, base_format: u32, texel: TexelSeam, row_bytes: u32| {
        let mut bound = textured_draw(2, 0.25, 0.75);
        {
            let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
            tex.data_addr = addr;
            tex.width = width;
            tex.height = 408;
            tex.faces = 1;
            tex.rgba = Texels::ready(vec![0; width as usize * 408 * texel.bytes_per_texel()]);
            tex.texel = texel;
            tex.base_format = base_format;
            tex.swizzle = 0;
            tex.guest_bytes_unwritten = true;
            tex.row_bytes = row_bytes;
            tex.gamma = false;
            tex.levels = 1;
            tex.mip_filter = 0;
            tex.compressed = None;
            tex.planar_yuv = None;
            tex.raw = None;
        }
        let mut reader = scene(vec![bound]);
        reader.target.as_mut().expect("target").data_addr = 0x8a1c_0000;
        reader
    };
    let slot = |addr: u32, stride_px: u32, format: u32, gamma: bool, kind: ColourKind| {
        let mut slot = LiveColour::new(TargetSurface {
            addr,
            width: 720,
            height: 408,
            stride_px,
            format,
            gamma,
        });
        slot.standing = true;
        let mut gpu = null_colour(720, 408).reference(format);
        gpu.kind = kind;
        slot.gpu = Some(gpu);
        slot
    };
    let support = ConvertSupport {
        shader: true,
        float_shader: true,
        byte: true,
        byte_lane: true,
        byte_word_snorm: true,
        byte_word_float: true,
        byte_float32: true,
        byte_decode: false,
        byte_decode_range: 0,
        byte_encode: true,
        byte_encode_raw: true,
        raw_seed: true,
        mip_unorm: true,
        mip_srgb: true,
        mip_half: true,
    };
    // The logged offset view spelled S8S8S8S8: the
    // copied byte space samples as SNORM, the signed
    // decode whole, so it binds a byte conversion and
    // never materialises.
    let offset_reader = reader(0x8ac5_fec4, 1440, 0x0d, TexelSeam::Rgba16Float, 5760);
    let (scene_out, direct) = substitute_rendered(
        &offset_reader,
        &mut [
            slot(0x8ac5_fec0, 720, 0x1100_0000, true, ColourKind::Raw64),
            slot(0x8ac5_fec0, 720, 0, true, ColourKind::Srgb8),
        ],
        &mut RetainedTargets::new(),
        &|_| panic!("signed view must not materialise"),
        &mut |_| true,
        support,
        &[],
        &|_| Ok(None),
    )
    .expect("offset view sample");
    assert!(matches!(scene_out, std::borrow::Cow::Borrowed(_)));
    match &direct[0].bind {
        SampleBind::Convert(ConvertBind::Byte {
            offset,
            texel_bytes,
            format,
            ..
        }) => {
            assert_eq!((*offset, *texel_bytes), (4, 4));
            assert_eq!(*format, vk::Format::R8G8B8A8_SNORM);
        }
        _ => panic!("signed view binds a SNORM byte conversion"),
    }
    let half_reader = reader(0x8aa0_9e00, 720, 0x1b, TexelSeam::Rgba16Float, 5760);
    let (scene_out, direct) = substitute_rendered(
        &half_reader,
        &mut [slot(
            0x8aa0_9e00,
            736,
            0x0100_0000,
            false,
            ColourKind::Raw64,
        )],
        &mut RetainedTargets::new(),
        &|_| panic!("half view must not materialise"),
        &mut |_| true,
        support,
        &[],
        &|_| Ok(None),
    )
    .expect("half view sample");
    assert!(matches!(scene_out, std::borrow::Cow::Borrowed(_)));
    match &direct[0].bind {
        SampleBind::Convert(ConvertBind::Byte {
            copies,
            offset,
            texel_bytes,
            format,
            ..
        }) => {
            assert_eq!((*offset, *texel_bytes), (0, 8));
            assert_eq!(*format, vk::Format::R16G16B16A16_SFLOAT);
            assert_eq!(
                copies
                    .iter()
                    .map(|copy| (copy.guest_bpp, copy.pitch_px, copy.rows, copy.shift))
                    .collect::<Vec<_>>(),
                [(8, 736, 400, 0)]
            );
        }
        _ => panic!("half view binds a byte conversion"),
    }
}

#[test]
fn retained_gpu_images_recycle_through_every_retirement() {
    let mut destroyed = 0;
    let mut retained = RetainedTargets::new();
    let key = retained_surface(0x1000, 2, 1, 2, 0, false);
    retained.record(key, Some(null_colour(2, 1)), None, 8, &mut |_| {
        destroyed += 1;
    });
    // The held image seeds composition on the GPU.
    assert!(matches!(
        retained.start(key, [0.0; 4], false),
        ColourStart::LoadGpu(_)
    ));
    // Re-recording retires the replaced image exactly once.
    retained.record(key, Some(null_colour(2, 1)), None, 8, &mut |_| {
        destroyed += 1;
    });
    assert_eq!(destroyed, 1);
    // Invalidation retires what it drops.
    retained.invalidate(
        &RttTarget {
            data_addr: 0x1000,
            width: 2,
            height: 1,
            format: 0,
            gamma: false,
            msaa_downscale: false,
            multisample: 0,
            stride_px: 2,
        },
        &mut |_| destroyed += 1,
    );
    assert_eq!(destroyed, 2);
    assert_eq!(retained.bytes, 0);
    // An untouched image ages out through the same path.
    retained.record(key, Some(null_colour(2, 1)), None, 8, &mut |_| {
        destroyed += 1;
    });
    for _ in 0..=RETAINED_TTL_FRAMES {
        retained.begin_frame(&mut |_| destroyed += 1);
    }
    assert_eq!(destroyed, 3);
    // The alpha-not-stored kind seeds from the GPU image:
    // the seed forces its alpha lane on the GPU, where a
    // CPU seed once crossed a fence wait for it.
    let f11 = retained_surface(0x2000, 2, 1, 2, 0x2100_0000, false);
    retained.record(
        f11,
        Some(null_colour(2, 1)),
        Some([0; 16].into()),
        16,
        &mut |_| destroyed += 1,
    );
    assert!(matches!(
        retained.start(f11, [0.0; 4], false),
        ColourStart::LoadGpu(_)
    ));
    retained.discard(&mut |_| destroyed += 1);
    assert_eq!(destroyed, 4);
}

#[test]
fn pipeline_key_equality_is_exact() {
    let key = |vprog: Arc<[u8]>, samples: u32| PipelineKey {
        vprog,
        fprog: Arc::from([2u8; 8]),
        patched: Arc::from([]),
        colour_masked_off: false,
        attr_interface: 0,
        vertex_layout: vec![VertexLayoutAttr {
            location: 0,
            offset: 0,
            format: vk::Format::R32G32B32A32_SFLOAT,
        }],
        sampler_units: vec![0],
        vertex_sampler_units: Vec::new(),
        mem_windows: [None, None],
        vsa_lanes: 4,
        fsa_lanes: 4,
        blend_state: [0; 7],
        fragment_program_enabled: true,
        depth_write: true,
        depth_func: 0,
        depth_bias: (0, 0),
        cull_mode: 0,
        stencil: [0; 14],
        two_sided: false,
        depth_format: vk::Format::D32_SFLOAT_S8_UINT,
        colour: ColourKind::Unorm8,
        alpha_single: false,
        needs_dest: false,
        dest_input: false,
        dual_source: false,
        dest_blend: None,
        primitive: 0,
        samples,
        depth_clamp: false,
        depth_only: false,
        depthless: false,
        fragment_elided: false,
        zero_bias_units: 0,
    };
    let shared: Arc<[u8]> = Arc::from([1u8; 64]);
    // Same shared blob, same state: equal. Equal content in
    // another allocation: still equal. A scalar difference
    // or different content: not equal.
    assert!(key(shared.clone(), 1) == key(shared, 1));
    assert!(key(Arc::from([1u8; 64]), 1) == key(Arc::from([1u8; 64]), 1));
    assert!(key(Arc::from([1u8; 64]), 1) != key(Arc::from([1u8; 64]), 2));
    assert!(key(Arc::from([1u8; 64]), 1) != key(Arc::from([9u8; 64]), 1));
    // The depth-clamp capability is pipeline state and
    // shader text both: keys differing only there never
    // share a cached pipeline across devices.
    let mut clamped = key(Arc::from([1u8; 64]), 1);
    clamped.depth_clamp = true;
    assert!(clamped != key(Arc::from([1u8; 64]), 1));
    // The guest layout's fold is module text: keys
    // differing only there never share a pipeline.
    let mut folded = key(Arc::from([1u8; 64]), 1);
    folded.attr_interface = 7;
    assert!(folded != key(Arc::from([1u8; 64]), 1));
    // A depthless pipeline is built against another pass
    // spelling: keys differing only there never share.
    let mut depthless = key(Arc::from([1u8; 64]), 1);
    depthless.depthless = true;
    assert!(depthless != key(Arc::from([1u8; 64]), 1));
    // Canonicalised, depthless keys differing only in the
    // depth state creation never reads share whole.
    let mut other = key(Arc::from([1u8; 64]), 1);
    other.depthless = true;
    other.depth_format = vk::Format::D16_UNORM;
    other.depth_bias = (3, 5);
    depthless.canonicalize();
    other.canonicalize();
    assert!(depthless == other);
    assert_eq!(depthless.index_hash(), other.index_hash());
}

/// Independent passes queue back to back and a composing
/// pass seeds from the retained GPU image: intermediate
/// targets read nothing back, and the final picture is
/// exactly the composition.
#[test]
fn independent_chain_passes_pipeline_and_compose() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    let red = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    let mut green = scene(vec![draw([0.0, 1.0, 0.0, 1.0])]);
    green.target.as_mut().expect("target").data_addr = 0x2000;
    // Composes onto the first target from its retained
    // GPU image, queued behind the writer.
    let mut blue_draw = draw([0.0, 0.0, 1.0, 1.0]);
    blue_draw.region_clip = RegionClip {
        mode: RegionClip::INSIDE,
        rect: [0, 0, 3, 3],
    };
    let blue = scene(vec![blue_draw]);
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[red, green, blue], clear, 16)
            .expect("pipelined chain"),
    );
    assert_eq!(targets.len(), 3);
    // No writeback cap was named, so only the final
    // picture crossed to the CPU.
    assert!(targets[0].rgba.is_empty());
    assert!(targets[1].rgba.is_empty());
    assert_eq!(targets[2].rgba.len(), 8 * 4 * 4);
    assert!(
        targets[2]
            .rgba
            .chunks_exact(4)
            .any(|t| t == [255, 0, 0, 255])
    );
    assert!(
        targets[2]
            .rgba
            .chunks_exact(4)
            .any(|t| t == [0, 0, 255, 255])
    );
}

#[test]
fn viewport_past_the_target_is_exact() {
    // A viewport extending past the target draws: Vulkan
    // clips it by scissor, so the guest rectangle stands
    // instead of refusing the scene whole.
    let mut gxp = draw([1.0, 0.0, 0.0, 1.0]).gxp.expect("gxp");
    gxp.viewport = [2.0, 4.0, 2.0, -4.0, 0.5, 0.5];
    assert_eq!(
        planned_viewport(&gxp, 8, 4),
        Some((-2.0, -2.0, 8.0, 8.0))
    );
}

#[test]
fn viewport_scale_sign_and_degenerate_match_fallback() {
    // The shared fallback helper spells a negative xScale
    // by its magnitude and a degenerate or non-finite
    // viewport as the whole target; refusing those shapes
    // here only loses the frame to that same picture.
    let mut gxp = draw([1.0, 0.0, 0.0, 1.0]).gxp.expect("gxp");
    gxp.viewport = [4.0, -2.0, 2.0, -2.0, 0.5, 0.5];
    assert_eq!(planned_viewport(&gxp, 8, 4), Some((2.0, 0.0, 4.0, 4.0)));
    for viewport in [
        [4.0, 0.0, 2.0, -2.0, 0.5, 0.5],
        [4.0, 4.0, 2.0, 0.0, 0.5, 0.5],
        [f32::NAN, 4.0, 2.0, -2.0, 0.5, 0.5],
        [4.0, f32::INFINITY, 2.0, -2.0, 0.5, 0.5],
    ] {
        gxp.viewport = viewport;
        assert_eq!(
            planned_viewport(&gxp, 8, 4),
            Some((0.0, 0.0, 8.0, 4.0)),
            "{viewport:?}"
        );
    }
    // Past every device's viewport bounds still refuses.
    gxp.viewport = [0.0, 9000.0, 2.0, -2.0, 0.5, 0.5];
    assert_eq!(planned_viewport(&gxp, 8, 4), None);
}

#[test]
fn negative_x_scale_viewport_draws_like_its_magnitude() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else {
        return;
    };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 1.0, 1.0];
    let mut positive = draw([1.0, 0.0, 0.0, 1.0]);
    positive.viewport = [4.0, 2.0, 2.0, -2.0, 0.5, 0.5];
    positive.gxp.as_mut().expect("gxp").viewport = positive.viewport;
    let want = drawn(
        renderer
            .draw_scene(&device, &scene(vec![positive]), clear)
            .expect("positive xScale scene"),
    );
    let mut negative = draw([1.0, 0.0, 0.0, 1.0]);
    negative.viewport = [4.0, -2.0, 2.0, -2.0, 0.5, 0.5];
    negative.gxp.as_mut().expect("gxp").viewport = negative.viewport;
    let got = drawn(
        renderer
            .draw_scene(&device, &scene(vec![negative]), clear)
            .expect("negative xScale scene"),
    );
    assert_eq!(got, want, "exact pixels, magnitude spelling");
    assert_eq!(texel(&got, 3, 1), [255, 0, 0, 255]);
    assert_eq!(texel(&got, 0, 1), [0, 0, 255, 255]);
}

/// Full-border clamp (guest address mode 5) returns the
/// border colour outside the texture, not the edge texel:
/// a projected light or shadow lookup past its map reads
/// black there, where clamp-to-edge smears the map's edge
/// across everything outside it. The ignore-border clamp
/// (6) and the plain clamp (2) keep the edge texel.
#[test]
fn full_border_clamp_reads_border_colour_outside() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else {
        return;
    };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 1.0, 1.0];
    // The 2x1 red|green texture, point sampled, u running
    // -1..2 across the quad: pixel centres land at u
    // -0.8125, -0.4375, -0.0625, 0.3125, 0.6875, 1.0625,
    // 1.4375, 1.8125, so three pixels sit outside each side.
    let border = [0, 0, 0, 0];
    let red = [255, 0, 0, 255];
    let green = [0, 255, 0, 255];
    for (mode, want) in [
        (5, [border, border, border, red, green, border, border, border]),
        (6, [red, red, red, red, green, green, green, green]),
        (2, [red, red, red, red, green, green, green, green]),
    ] {
        let pixels = drawn(
            renderer
                .draw_scene(&device, &scene(vec![textured_draw(mode, -1.0, 2.0)]), clear)
                .expect("border clamp scene"),
        );
        for (x, want) in want.iter().enumerate() {
            assert_eq!(&texel(&pixels, x, 1), want, "mode {mode} pixel {x}");
        }
    }
}

/// Ignored: a bench, run explicitly, median of repeated
/// full-border textured scenes on the sampler path.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_full_border_textured_scenes() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else {
        return;
    };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    let scene = scene(vec![textured_draw(5, -1.0, 2.0); 64]);
    for _ in 0..3 {
        drawn(
            renderer
                .draw_scene(&device, &scene, clear)
                .expect("warm scene"),
        );
    }
    let mut ms = Vec::new();
    for _ in 0..15 {
        let started = std::time::Instant::now();
        drawn(
            renderer
                .draw_scene(&device, &scene, clear)
                .expect("bench scene"),
        );
        ms.push(started.elapsed().as_secs_f64() * 1000.0);
    }
    ms.sort_by(f64::total_cmp);
    eprintln!(
        "bench full-border 64 draws: median {:.3}ms",
        ms[ms.len() / 2]
    );
}

#[test]
fn cube_and_float_texture_shapes_are_exact() {
    let limits = vk::PhysicalDeviceLimits {
        max_image_dimension2_d: 4096,
        max_image_dimension_cube: 4096,
        max_image_array_layers: 256,
        ..Default::default()
    };
    let mut tex = textured_draw(2, 0.0, 1.0)
        .gxp
        .expect("gxp")
        .textures[0]
        .tex
        .clone();
    // A cube: six square RGBA8 faces stacked in the source,
    // carrying the generated chain the guest's declared
    // levels allow, as the wgpu path builds per face.
    tex.width = 4;
    tex.height = 4;
    tex.faces = 6;
    tex.levels = 3;
    tex.rgba = Texels::ready(vec![0; 4 * 4 * 4 * 6]);
    let shape = texture_shape(&tex, true, &limits).expect("cube shape");
    assert_eq!(shape.format, vk::Format::R8G8B8A8_UNORM);
    assert_eq!((shape.layers, shape.cube, shape.levels), (6, true, 3));
    assert_eq!(shape.expected_bytes, 4 * 4 * 4 * 6);
    // The same texture on a 2D sampler binds face 0, chain
    // and all; a non-square cube and another face count
    // refuse. A flat square texture on a cube sampler
    // replicates into six faces, as on the wgpu path: the
    // source carries one face, the image six, and the one
    // chain serves every replicated face. A cube the guest
    // gave one level stays one level.
    let shape = texture_shape(&tex, false, &limits).expect("cube face 0 shape");
    assert_eq!(
        (shape.layers, shape.faces, shape.cube, shape.levels),
        (1, 6, false, 3)
    );
    let mut flat = tex.clone();
    flat.faces = 1;
    flat.rgba = Texels::ready(vec![0; 4 * 4 * 4]);
    let shape = texture_shape(&flat, true, &limits).expect("flat cube shape");
    assert_eq!(
        (shape.layers, shape.faces, shape.cube, shape.levels),
        (6, 1, true, 3)
    );
    assert_eq!(shape.expected_bytes, 4 * 4 * 4);
    let mut mipless = tex.clone();
    mipless.levels = 1;
    assert_eq!(
        texture_shape(&mipless, true, &limits)
            .expect("mipless cube shape")
            .levels,
        1
    );
    let mut oblong = tex.clone();
    oblong.height = 2;
    assert!(texture_shape(&oblong, true, &limits).is_none());
    let mut three = tex.clone();
    three.faces = 3;
    assert!(texture_shape(&three, true, &limits).is_none());
    // The float seams upload at eight bytes a texel in
    // their exact Vulkan formats. One declared level
    // stays one; a declared chain is the shape's
    // candidate, capped at the declaration, for the
    // planner to keep where the device generates it and
    // drop to one level where it cannot.
    for (seam, format) in [
        (TexelSeam::Rgba16Float, vk::Format::R16G16B16A16_SFLOAT),
        (TexelSeam::Rg32Float, vk::Format::R32G32_SFLOAT),
    ] {
        let mut float = flat.clone();
        float.width = 2;
        float.height = 1;
        float.levels = 1;
        float.texel = seam;
        float.rgba = Texels::ready(vec![0; 2 * 8]);
        let shape = texture_shape(&float, false, &limits).expect("float shape");
        assert_eq!(shape.format, format);
        assert_eq!((shape.layers, shape.cube, shape.levels), (1, false, 1));
        assert_eq!(shape.bytes_per_texel, 8);
        assert_eq!(shape.expected_bytes, 16);
        float.width = 64;
        float.height = 64;
        float.rgba = Texels::ready(vec![0; 64 * 64 * 8]);
        for (guest_levels, want) in [(2, 2), (99, 7)] {
            float.levels = guest_levels;
            let shape = texture_shape(&float, false, &limits).expect("float chain shape");
            assert_eq!(shape.levels, want, "{seam:?} guest levels {guest_levels}");
        }
        // A float cube carries the candidate per face.
        float.width = 4;
        float.height = 4;
        float.faces = 6;
        float.levels = 3;
        float.rgba = Texels::ready(vec![0; 4 * 4 * 8 * 6]);
        let shape = texture_shape(&float, true, &limits).expect("float cube shape");
        assert_eq!((shape.layers, shape.cube, shape.levels), (6, true, 3));
    }
    // Generation needs the whole blit-and-filter set: any
    // one missing drops a float chain to one level.
    let generation = vk::FormatFeatureFlags::BLIT_SRC
        | vk::FormatFeatureFlags::BLIT_DST
        | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR;
    assert!(mip_generation_supported(generation));
    for missing in [
        vk::FormatFeatureFlags::BLIT_SRC,
        vk::FormatFeatureFlags::BLIT_DST,
        vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR,
    ] {
        assert!(!mip_generation_supported(generation & !missing));
    }
    // Gamma still selects the sRGB spelling for RGBA8 alone.
    let mut gamma = flat.clone();
    gamma.gamma = true;
    assert_eq!(
        texture_shape(&gamma, false, &limits).expect("gamma").format,
        vk::Format::R8G8B8A8_SRGB
    );
    // A generated chain stops at the guest's declared level
    // count: the device never samples past it, so a partial
    // chain must not grow to 1x1. A declaration past the
    // extent still ends at 1x1, and one level stays one.
    for (guest_levels, want) in [(2, 2), (99, 7), (1, 1)] {
        let mut partial = flat.clone();
        partial.width = 64;
        partial.height = 64;
        partial.levels = guest_levels;
        partial.rgba = Texels::ready(vec![0; 64 * 64 * 4]);
        let shape = texture_shape(&partial, false, &limits).expect("partial chain shape");
        assert_eq!(shape.levels, want, "guest levels {guest_levels}");
    }
    // Linear filtering is required only where it can happen:
    // a mip-linear sampler clamped to one level filters
    // nothing between levels.
    let mut mip_linear = flat.clone();
    mip_linear.mip_filter = 1;
    assert!(!texture_filter_linear(&mip_linear, 1));
    assert!(texture_filter_linear(&mip_linear, 2));
    mip_linear.mag_filter_linear = true;
    assert!(texture_filter_linear(&mip_linear, 1));
    // Format features: sampled and transfer-destination
    // always, linear filtering only when asked.
    let plain = vk::FormatFeatureFlags::SAMPLED_IMAGE
        | vk::FormatFeatureFlags::TRANSFER_DST;
    assert!(texture_format_usable(plain, false));
    assert!(!texture_format_usable(plain, true));
    assert!(texture_format_usable(
        plain | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR,
        true
    ));
    assert!(!texture_format_usable(
        vk::FormatFeatureFlags::SAMPLED_IMAGE,
        false
    ));
    // Image properties must carry the whole shape: a cube
    // past the format's layer or mip-level cap refuses at
    // planning.
    let properties = vk::ImageFormatProperties {
        max_extent: vk::Extent3D {
            width: 4096,
            height: 4096,
            depth: 1,
        },
        max_mip_levels: 3,
        max_array_layers: 6,
        ..Default::default()
    };
    assert!(texture_format_fits(&properties, &tex, &shape));
    let capped = vk::ImageFormatProperties {
        max_array_layers: 1,
        ..properties
    };
    assert!(!texture_format_fits(&capped, &tex, &shape));
    let capped = vk::ImageFormatProperties {
        max_mip_levels: 1,
        ..properties
    };
    assert!(!texture_format_fits(&capped, &tex, &shape));
}

/// The RG32F upload spelling across device shapes: half
/// lanes only where a linear ask cannot filter the exact
/// lanes but can filter the half ones.
#[test]
fn rg32_upload_format_spells_half_only_for_unfilterable_linear() {
    let sampled_dst = vk::FormatFeatureFlags::SAMPLED_IMAGE
        | vk::FormatFeatureFlags::TRANSFER_DST;
    let linear = sampled_dst | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR;
    // Mali-like: exact lanes sample but do not filter,
    // half lanes do all three - a linear ask respells.
    let mali = |format| match format {
        vk::Format::R16G16_SFLOAT => linear,
        _ => sampled_dst,
    };
    assert_eq!(
        rg32_upload_format(true, mali),
        (vk::Format::R16G16_SFLOAT, true)
    );
    // A point ask on the same device keeps exact lanes.
    assert_eq!(
        rg32_upload_format(false, mali),
        (vk::Format::R32G32_SFLOAT, false)
    );
    // Lavapipe-like: the exact lanes filter, so a linear
    // ask keeps them whole.
    assert_eq!(
        rg32_upload_format(true, |_| linear),
        (vk::Format::R32G32_SFLOAT, false)
    );
    // Neither filters: exact lanes stand and the sampler
    // downgrades, never a half image that still steps.
    assert_eq!(
        rg32_upload_format(true, |_| sampled_dst),
        (vk::Format::R32G32_SFLOAT, false)
    );
    // Half lanes that filter but cannot receive an upload
    // do not respell either.
    let no_dst = |format| match format {
        vk::Format::R16G16_SFLOAT => {
            vk::FormatFeatureFlags::SAMPLED_IMAGE
                | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR
        }
        _ => sampled_dst,
    };
    assert_eq!(
        rg32_upload_format(true, no_dst),
        (vk::Format::R32G32_SFLOAT, false)
    );
    // The conversion writes each lane's half bits in
    // order, at half the source length.
    let src: Vec<u8> = [1.0f32, 0.0, 0.0, 1.0, 0.5, -0.25]
        .iter()
        .flat_map(|lane| lane.to_le_bytes())
        .collect();
    let mut dst = vec![0u8; src.len() / 2];
    rg32_to_half_into(&mut dst, &src);
    let halves: Vec<u16> = dst
        .chunks_exact(2)
        .map(|half| u16::from_le_bytes(half.try_into().expect("two bytes")))
        .collect();
    assert_eq!(halves, [0x3c00, 0x0000, 0x0000, 0x3c00, 0x3800, 0xb400]);
}

/// The filled arena reservation the half conversion
/// stages through: alignment padding zeroed, the filled
/// bytes exact at the returned offset, the planning budget
/// refusing whole, and the zeroed reservation beside it
/// still zero where a writer leaves gaps.
#[test]
fn arena_reserve_filled_spells_exact_bytes() {
    let mut arena = vec![9u8; 3];
    // SAFETY: the fill writes every byte it is given.
    let offset = unsafe {
        arena_reserve_filled(&mut arena, 6, 4, |dst| dst.copy_from_slice(&[1, 2, 3, 4, 5, 6]))
    }
    .expect("filled reserve");
    assert_eq!(offset, 4);
    assert_eq!(arena, [9, 9, 9, 0, 1, 2, 3, 4, 5, 6]);
    // A fill over a fresh allocation, grown past capacity.
    let mut fresh: Vec<u8> = Vec::new();
    // SAFETY: the fill writes every byte it is given.
    let offset = unsafe {
        arena_reserve_filled(&mut fresh, 5, 8, |dst| {
            for (at, byte) in dst.iter_mut().enumerate() {
                *byte = at as u8;
            }
        })
    }
    .expect("fresh filled reserve");
    assert_eq!(offset, 0);
    assert_eq!(fresh, [0, 1, 2, 3, 4]);
    // Past the planning budget the reservation refuses and
    // the arena stands as it was, padding included.
    let mut refused = vec![7u8; 3];
    // SAFETY: the fill is never reached past the budget.
    let outcome = unsafe { arena_reserve_filled(&mut refused, 512 * 1024 * 1024, 4, |_| {}) };
    assert!(outcome.is_err());
    assert_eq!(refused, [7, 7, 7]);
    // The zeroed reservation keeps its zeros for writers
    // that leave gaps or a tail.
    let mut zeroed = vec![9u8; 3];
    assert_eq!(arena_reserve(&mut zeroed, 6, 4).expect("zeroed"), 4);
    assert_eq!(zeroed, [9, 9, 9, 0, 0, 0, 0, 0, 0, 0]);
}

/// The geometry writers the arena and the cache share:
/// exact bytes for a bound lane, a fill lane, an unbound
/// attribute and no attributes, and the index clamp at
/// both widths.
#[test]
fn geometry_writers_spell_exact_bytes() {
    let vertices: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
        .iter()
        .flat_map(|lane| lane.to_le_bytes())
        .collect();
    let guest = GxpAttr {
        reg_index: 0,
        offset: 0,
        gxm_format: 9,
        components: 2,
    };
    // Two vertices at stride 8, one bound attribute of
    // two lanes and one unbound: fill above the guest
    // lanes, the fill whole where nothing is bound.
    let attrs = [
        GuestAttr {
            guest: Some(guest),
            fill: [0.0, 0.0, 0.5, 1.0],
            observed: [true; 4],
            int_fetch: None,
            guest_components: None,
        },
        GuestAttr {
            guest: None,
            fill: [0.25, 0.5, 0.75, 1.0],
            observed: [true; 4],
            int_fetch: None,
            guest_components: None,
        },
    ];
    let (packed, stride) = pack_vertex_layout(&attrs, |_| true);
    assert_eq!(stride, 32, "a surplus fill keeps both lanes repacked");
    let mut dst = vec![0xffu8; 2 * 32];
    repack_vertices_into(&mut dst, &vertices, 8, &attrs, &packed, stride);
    let lanes: Vec<f32> = dst
        .chunks_exact(4)
        .map(|lane| f32::from_le_bytes(lane.try_into().expect("four bytes")))
        .collect();
    assert_eq!(
        lanes,
        [
            1.0, 2.0, 0.5, 1.0, 0.25, 0.5, 0.75, 1.0, //
            3.0, 4.0, 0.5, 1.0, 0.25, 0.5, 0.75, 1.0,
        ]
    );
    // No linked attribute: a zero vec4 a vertex, over
    // whatever the reservation held.
    let mut dst = vec![0xffu8; 32];
    repack_vertices_into(&mut dst, &vertices, 8, &[], &[], 16);
    assert!(dst.iter().all(|byte| *byte == 0));

    // The clamp at both widths: in-range indices copy
    // whole, past-the-stream indices name the appended
    // zero vertex, and the flag says which happened.
    let indices: Vec<u8> = [0u32, 2, 3, 99]
        .iter()
        .flat_map(|index| index.to_le_bytes())
        .collect();
    let mut dst = vec![0xffu8; indices.len()];
    assert!(clamp_indices_into(&mut dst, &indices, true, 3));
    let clamped: Vec<u32> = dst
        .chunks_exact(4)
        .map(|index| u32::from_le_bytes(index.try_into().expect("four bytes")))
        .collect();
    assert_eq!(clamped, [0, 2, 3, 3]);
    let indices: Vec<u8> = [0u16, 1, 7]
        .iter()
        .flat_map(|index| index.to_le_bytes())
        .collect();
    let mut dst = vec![0xffu8; indices.len()];
    assert!(clamp_indices_into(&mut dst, &indices, false, 2));
    let clamped: Vec<u16> = dst
        .chunks_exact(2)
        .map(|index| u16::from_le_bytes(index.try_into().expect("two bytes")))
        .collect();
    assert_eq!(clamped, [0, 1, 2]);
    let mut dst = vec![0xffu8; indices.len()];
    assert!(!clamp_indices_into(&mut dst, &indices, false, 8));
    assert_eq!(dst, indices);

    // The indexed-index limit judges the values whole
    // primitives submit, the clamped zero vertex
    // included; a trailing partial index submits
    // nothing and refuses nothing.
    let wide: Vec<u8> = [0u32, 7, 99, 8]
        .iter()
        .flat_map(|index| index.to_le_bytes())
        .collect();
    assert_eq!(indexed_index_past_limit(&wide, 3, 8, 7), Some(8));
    assert_eq!(indexed_index_past_limit(&wide, 3, 8, 8), None);
    let partial: Vec<u8> = [0u32, 1, 2, 99]
        .iter()
        .flat_map(|index| index.to_le_bytes())
        .collect();
    assert_eq!(indexed_index_past_limit(&partial, 3, 8, 7), None);
    assert_eq!(indexed_index_past_limit(&wide, 3, 7, 7), None);
}

/// The real loader, where the host has one: a triangle
/// whose colour attribute the guest binds as `u8n x4`
/// and whose position it binds `f32x3` draws the exact
/// pixels the same triangle spelled `f32x4`/`f32x4`
/// draws - the vertex stage fetches the guest formats
/// natively, surplus lanes and all, and no repacked lane
/// stands between the guest bytes and the picture.
#[test]
fn native_vertex_fetch_draws_the_repacked_pixels() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    let colour = [128.0 / 255.0, 64.0 / 255.0, 1.0, 1.0];
    let reference = drawn(
        renderer
            .draw_scene(&device, &scene(vec![draw(colour)]), clear)
            .expect("reference scene"),
    );
    assert!(reference.chunks_exact(4).all(|t| t == [128, 64, 255, 255]));
    let mut native = draw(colour);
    {
        let gxp = native.gxp.as_mut().expect("gxp");
        let mut bytes = Vec::new();
        for position in [[-1.0f32, -1.0, 0.0], [3.0, -1.0, 0.0], [-1.0, 3.0, 0.0]] {
            for value in position {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            bytes.extend_from_slice(&[128, 64, 255, 255]);
        }
        gxp.vertices = bytes.into();
        gxp.vertex_stride = 16;
        gxp.attributes = Arc::from([
            GxpAttr {
                reg_index: 0,
                offset: 0,
                gxm_format: 9,
                components: 3,
            },
            GxpAttr {
                reg_index: 4,
                offset: 12,
                gxm_format: 4,
                components: 4,
            },
        ]);
    }
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![native]), clear)
            .expect("native scene"),
    );
    assert_eq!(pixels, reference, "native fetch moved a pixel");
}

/// The real loader, where the host has one: a colour
/// attribute the guest binds narrower than the shader
/// declares, at a surplus fill the hardware fetch cannot
/// spell, still fetches natively - the link was told the
/// guest layout, so the surplus lanes are baked constants
/// in the module and a plain-integer colour is fetched as
/// an integer. The packed row is the guest row's width,
/// no repacked lane stands in it, and the pixels are the
/// repack's exact pixels, fill lanes included. One pair
/// under three guest layouts in one renderer: a pipeline
/// or draw state spelled for one layout must never serve
/// another.
#[test]
fn guest_layout_in_the_link_fetches_narrow_and_integer_attrs_natively() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    // The colour squared in the vertex stage: a surplus
    // colour lane reaches a multiply, so the linker fills
    // it with the identity 1.0 - a fill the hardware
    // fetch, which supplies 0.0 there, cannot spell.
    let square = {
        let (pa, o) = (Bank::PrimaryAttr, Bank::Output);
        let mv = asm::mov(false, Dest::new(o, 0), [true; 4], Src::reg(pa, 0)).expect("mov");
        let mul = asm::alu(
            vitars_shader::ir::Op::Mul,
            false,
            Dest::new(o, 4),
            [true; 4],
            Src::reg(pa, 4),
            Src::reg(pa, 4),
        )
        .expect("mul");
        gxpwrite::write(
            &ProgramSpec::vertex(vec![mv, mul])
                .with_parameters(vec![
                    ParamSpec::attribute("IN.position", 0, 4),
                    ParamSpec::attribute("IN.color", 4, 4),
                ])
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
                .with_registers(8, 20, 8)
                .with_outputs(VertexOutputs {
                    color0: false,
                    texcoords: vec![(0, 4)],
                }),
        )
    };
    // Position f32x3, then the colour bytes as bound.
    let spelled = |gxm_format: u8, components: u8, colour: &[u8], squared: bool| {
        let mut draw = draw([0.0; 4]);
        let gxp = draw.gxp.as_mut().expect("gxp");
        if squared {
            gxp.vprog = square.clone().into();
        }
        let mut bytes = Vec::new();
        for position in [[-1.0f32, -1.0, 0.0], [3.0, -1.0, 0.0], [-1.0, 3.0, 0.0]] {
            for value in position {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            bytes.extend_from_slice(colour);
        }
        gxp.vertex_stride = (12 + colour.len()) as u32;
        gxp.vertices = bytes.into();
        gxp.attributes = Arc::from([
            GxpAttr {
                reg_index: 0,
                offset: 0,
                gxm_format: 9,
                components: 3,
            },
            GxpAttr {
                reg_index: 4,
                offset: 12,
                gxm_format,
                components,
            },
        ]);
        draw
    };
    let packed_of_last = |renderer: &GxmSceneRenderer| {
        let entry = renderer
            .state
            .draw_states
            .entries
            .last()
            .expect("the draw planned a state");
        (
            entry
                .state
                .packed
                .iter()
                .map(|attr| attr.format)
                .collect::<Vec<_>>(),
            entry.state.packed_stride,
        )
    };
    // Colour f32x2: the blue and alpha lanes are the
    // linker's fill, baked, so the row fetches two lanes.
    let colour: Vec<u8> = [128.0f32 / 255.0, 64.0 / 255.0]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![spelled(9, 2, &colour, true)]), clear)
            .expect("narrow float scene"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [64, 16, 255, 255]), "{pixels:?}");
    assert_eq!(
        packed_of_last(&renderer),
        (
            vec![vk::Format::R32G32B32_SFLOAT, vk::Format::R32G32_SFLOAT],
            20
        ),
        "a baked surplus lane keeps the narrow native row"
    );
    // Colour plain U8 x2: fetched as an integer, the
    // shader converting, the surplus lanes baked.
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![spelled(0, 2, &[1, 0], false)]), clear)
            .expect("integer scene"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [255, 0, 0, 255]), "{pixels:?}");
    assert_eq!(
        packed_of_last(&renderer),
        (
            vec![vk::Format::R32G32B32_SFLOAT, vk::Format::R8G8_UINT],
            16
        ),
        "a plain-integer attribute fetches as an integer"
    );
    // Colour plain S16 x2, signed: -1 packs to zero.
    let colour: Vec<u8> = [1i16, -1]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![spelled(3, 2, &colour, false)]), clear)
            .expect("signed integer scene"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [255, 0, 0, 255]), "{pixels:?}");
    assert_eq!(
        packed_of_last(&renderer),
        (
            vec![vk::Format::R32G32B32_SFLOAT, vk::Format::R16G16_SINT],
            16
        ),
        "a signed plain-integer attribute fetches signed"
    );
    // The first layout again, served by its held state:
    // the integer pipelines above must not have displaced
    // or respelled it.
    let colour: Vec<u8> = [128.0f32 / 255.0, 64.0 / 255.0]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![spelled(9, 2, &colour, true)]), clear)
            .expect("narrow float scene again"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [64, 16, 255, 255]), "{pixels:?}");
}

/// The real loader, where the host has one: a cube map
/// samples the face its direction names, and the float
/// seams sample their exact texels. Hosts without Vulkan
/// skip; a device that cannot sample a float format
/// skips that seam alone.
#[test]
fn the_host_draws_cube_and_float_textures() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    for (direction, face) in [
        ([1.0, 0.0, 0.0], [255, 0, 0, 255]),
        ([-1.0, 0.0, 0.0], [0, 255, 0, 255]),
        ([0.0, 0.0, -1.0], [255, 0, 255, 255]),
    ] {
        let pixels = drawn(
            renderer
                .draw_scene(&device, &scene(vec![cube_draw(direction)]), clear)
                .expect("cube scene"),
        );
        assert!(
            pixels.chunks_exact(4).all(|t| t == face),
            "direction {direction:?} sampled another face"
        );
    }
    // A flat texture on the cube sampler refuses whole.
    let mut flat = cube_draw([1.0, 0.0, 0.0]);
    Arc::make_mut(&mut flat.gxp.as_mut().expect("gxp").textures)[0]
        .tex
        .faces = 1;
    assert_eq!(
        renderer
            .draw_scene(&device, &scene(vec![flat]), clear)
            .expect("flat on cube"),
        GxmSceneOutcome::Ineligible(IneligibleReason::Texture)
    );
    // Both float seams: left texel red, right green, at
    // eight bytes a texel.
    let half = |value: u16| value.to_le_bytes();
    let seams: [(TexelSeam, Vec<u8>); 2] = [
        (
            TexelSeam::Rgba16Float,
            [
                half(0x3c00),
                half(0),
                half(0),
                half(0x3c00),
                half(0),
                half(0x3c00),
                half(0),
                half(0x3c00),
            ]
            .concat(),
        ),
        (
            TexelSeam::Rg32Float,
            [1.0f32, 0.0, 0.0, 1.0]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
        ),
    ];
    for (seam, bytes) in seams {
        let mut draw = textured_draw(2, 0.25, 0.75);
        let tex = &mut Arc::make_mut(&mut draw.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.texel = seam;
        tex.row_bytes = 16;
        tex.rgba = Texels::ready(bytes);
        match renderer.draw_scene(&device, &scene(vec![draw]), clear) {
            Ok(GxmSceneOutcome::Drawn(pixels)) => {
                assert_eq!(texel(&pixels, 0, 0), [255, 0, 0, 255], "{seam:?}");
                assert_eq!(texel(&pixels, 7, 0), [0, 255, 0, 255], "{seam:?}");
            }
            Ok(GxmSceneOutcome::Ineligible(IneligibleReason::Texture)) => {
                eprintln!("device cannot sample {seam:?} - skipping that seam");
            }
            other => panic!("float scene failed: {other:?}"),
        }
    }
}

/// The real loader, where the host has one: a flat
/// one-level texture replicated onto a cube sampler stages
/// its one face once and every layer's copy reads that
/// staging, as the mip branches already stage a replicated
/// chain once. A distinct six-face cube still stages every
/// face. Staging the replication per layer would move six
/// faces through planning and the staging write for one
/// face of source.
#[test]
fn the_host_stages_a_replicated_cube_face_once() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    for (at, direction) in [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]
        .into_iter()
        .enumerate()
    {
        let mut draw = cube_draw(direction);
        let tex = &mut Arc::make_mut(&mut draw.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.key = 0xc0be + at as u64;
        tex.width = 4;
        tex.height = 4;
        tex.faces = 1;
        tex.row_bytes = 16;
        tex.levels = 1;
        tex.rgba = Texels::ready([255, 0, 0, 255].repeat(16));
        let staged_before = renderer.state.texture_upload_bytes;
        let pixels = drawn(
            renderer
                .draw_scene(&device, &scene(vec![draw]), clear)
                .expect("replicated cube scene"),
        );
        assert!(
            pixels.chunks_exact(4).all(|t| t == [255, 0, 0, 255]),
            "direction {direction:?} sampled another face"
        );
        assert_eq!(
            renderer.state.texture_upload_bytes - staged_before,
            64,
            "one 4x4 face staged once for six layers"
        );
    }
    // The distinct cube beside it stages all six faces.
    let mut draw = cube_draw([1.0, 0.0, 0.0]);
    Arc::make_mut(&mut draw.gxp.as_mut().expect("gxp").textures)[0]
        .tex
        .key = 0xc0c0;
    let staged_before = renderer.state.texture_upload_bytes;
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![draw]), clear)
            .expect("distinct cube scene"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [255, 0, 0, 255]));
    assert_eq!(
        renderer.state.texture_upload_bytes - staged_before,
        96,
        "six 2x2 faces staged whole"
    );
}

/// The real loader, where the host has one: a cube map
/// samples the GENERATED mip chain on every face, as the
/// wgpu path uploads per face. Each 4x4 face is its colour
/// at the border and black at the centre, and the sampler's
/// LOD floor pins sampling to the 1x1 level, whose texel is
/// the border-weighted average (12 of 16 texels coloured).
/// A level-0-only upload samples the black centre instead,
/// and a chain uploaded to layer 0 alone leaves the other
/// faces' coarse levels unwritten. The flat texture
/// replicated onto a cube sampler and the cube bound to a
/// 2D sampler take the same chain.
#[test]
fn the_host_samples_generated_cube_mips_on_every_face() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    // One face: border coloured, centre 2x2 black.
    let face = |colour: [u8; 4]| -> Vec<u8> {
        (0..16)
            .flat_map(|i| {
                let (x, y) = (i % 4, i / 4);
                if (1..3).contains(&x) && (1..3).contains(&y) {
                    [0, 0, 0, 255]
                } else {
                    colour
                }
            })
            .collect()
    };
    let colours: [[u8; 4]; 6] = [
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [255, 255, 0, 255],
        [0, 255, 255, 255],
        [255, 0, 255, 255],
    ];
    // The 1x1 mip: 12 border texels of 16 at full colour.
    let mip = |colour: [u8; 4]| {
        [
            (colour[0] as u32 * 12 / 16) as u8,
            (colour[1] as u32 * 12 / 16) as u8,
            (colour[2] as u32 * 12 / 16) as u8,
            255,
        ]
    };
    // A GPU-blitted chain rounds its averages where the CPU
    // chain truncates, so a channel may land one step off;
    // an unwritten or level-0 face is nowhere near.
    let near_mip = |texel: &[u8], colour: [u8; 4]| {
        texel
            .iter()
            .zip(mip(colour))
            .all(|(got, want)| (*got as i32 - want as i32).abs() <= 1)
    };
    let pin_to_coarsest = |draw: &mut GxmDraw, faces: u32, rgba: Vec<u8>| {
        let tex = &mut Arc::make_mut(&mut draw.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.width = 4;
        tex.height = 4;
        tex.faces = faces;
        tex.row_bytes = 16;
        tex.levels = 3;
        tex.lod_min = 2;
        tex.mip_filter = 1;
        tex.min_filter_linear = true;
        tex.mag_filter_linear = true;
        tex.rgba = Texels::ready(rgba);
    };
    let cube_rgba: Vec<u8> = colours.iter().flat_map(|c| face(*c)).collect();
    for (direction, colour) in [
        ([1.0, 0.0, 0.0], colours[0]),
        ([-1.0, 0.0, 0.0], colours[1]),
        ([0.0, 1.0, 0.0], colours[2]),
        ([0.0, -1.0, 0.0], colours[3]),
        ([0.0, 0.0, 1.0], colours[4]),
        ([0.0, 0.0, -1.0], colours[5]),
    ] {
        let mut draw = cube_draw(direction);
        pin_to_coarsest(&mut draw, 6, cube_rgba.clone());
        let pixels = drawn(
            renderer
                .draw_scene(&device, &scene(vec![draw]), clear)
                .expect("cube mip scene"),
        );
        assert!(
            pixels.chunks_exact(4).all(|t| near_mip(t, colour)),
            "direction {direction:?} sampled {:?}, not the face's 1x1 mip {:?}",
            &pixels[..4],
            mip(colour)
        );
    }
    // A flat texture replicated over the cube faces: the
    // one generated chain lands on every layer.
    for direction in [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0]] {
        let mut draw = cube_draw(direction);
        pin_to_coarsest(&mut draw, 1, face(colours[0]));
        Arc::make_mut(&mut draw.gxp.as_mut().expect("gxp").textures)[0]
            .tex
            .key = 0x5eef;
        let pixels = drawn(
            renderer
                .draw_scene(&device, &scene(vec![draw]), clear)
                .expect("flat cube mip scene"),
        );
        assert!(
            pixels.chunks_exact(4).all(|t| near_mip(t, colours[0])),
            "replicated direction {direction:?} sampled {:?}",
            &pixels[..4]
        );
    }
    // The cube on a 2D sampler binds face 0 with its chain.
    let mut draw = textured_draw(2, 0.5, 0.5);
    pin_to_coarsest(&mut draw, 6, cube_rgba);
    Arc::make_mut(&mut draw.gxp.as_mut().expect("gxp").textures)[0]
        .tex
        .key = 0x5ef0;
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![draw]), clear)
            .expect("cube face 0 mip scene"),
    );
    assert!(
        pixels.chunks_exact(4).all(|t| near_mip(t, colours[0])),
        "face 0 on a 2D sampler sampled {:?}",
        &pixels[..4]
    );
}

/// The real loader, where the host has one: a float texture
/// the guest declared levels for samples the GENERATED
/// chain, as RGBA8 does. Each 4x4 face is its colour at the
/// border and the centre colour in the middle 2x2, and the
/// sampler's LOD floor pins sampling to the 1x1 level, whose
/// texel is the border-weighted average (12 of 16 texels).
/// Where the device cannot blit the upload format linearly
/// the image stays one level and the same pin lands on the
/// centre texel instead: the downgrade is exact, never a
/// refusal and never an unwritten chain. The cube spelling
/// generates per face like the flat one.
#[test]
fn the_host_samples_generated_float_mips() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    let centre = |i: usize| (1..3).contains(&(i % 4)) && (1..3).contains(&(i / 4));
    let half = |value: f32| crate::gxm::f32_to_half(value).to_le_bytes();
    let rgba16_face: Vec<u8> = (0..16)
        .flat_map(|i| {
            if centre(i) {
                [half(0.0), half(0.0), half(0.0), half(1.0)].concat()
            } else {
                [half(1.0), half(0.0), half(0.0), half(1.0)].concat()
            }
        })
        .collect();
    let rg32_face: Vec<u8> = (0..16)
        .flat_map(|i| {
            let lanes: [f32; 2] = if centre(i) { [0.0, 1.0] } else { [1.0, 0.0] };
            lanes.into_iter().flat_map(f32::to_le_bytes).collect::<Vec<_>>()
        })
        .collect();
    let generation =
        |format: vk::Format| mip_generation_supported(device.format_features(format));
    let near = |texel: &[u8], want: [u8; 4]| {
        texel
            .iter()
            .zip(want)
            .all(|(got, want)| (*got as i32 - want as i32).abs() <= 1)
    };
    // (seam, face bytes, upload format, 1x1 mip, centre texel)
    let seams: [(TexelSeam, Vec<u8>, vk::Format, [u8; 4], [u8; 4]); 2] = [
        (
            TexelSeam::Rgba16Float,
            rgba16_face.clone(),
            vk::Format::R16G16B16A16_SFLOAT,
            [191, 0, 0, 255],
            [0, 0, 0, 255],
        ),
        (
            TexelSeam::Rg32Float,
            rg32_face,
            // The spelling a linear ask uploads in on this
            // device: exact lanes, or half where only the
            // half lanes filter.
            rg32_upload_format(true, |format| device.format_features(format)).0,
            [191, 64, 0, 255],
            [0, 255, 0, 255],
        ),
    ];
    for (index, (seam, face, format, mip, centre_texel)) in seams.into_iter().enumerate() {
        let mut draw = textured_draw(2, 0.5, 0.5);
        let tex = &mut Arc::make_mut(&mut draw.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.key = 0xf10a + index as u64;
        tex.width = 4;
        tex.height = 4;
        tex.faces = 1;
        tex.texel = seam;
        tex.row_bytes = 32;
        tex.levels = 3;
        tex.lod_min = 2;
        tex.mip_filter = 1;
        tex.min_filter_linear = true;
        tex.mag_filter_linear = true;
        tex.rgba = Texels::ready(face);
        let want = if generation(format) { mip } else { centre_texel };
        match renderer.draw_scene(&device, &scene(vec![draw]), clear) {
            Ok(GxmSceneOutcome::Drawn(pixels)) => assert!(
                pixels.chunks_exact(4).all(|t| near(t, want)),
                "{seam:?} sampled {:?}, not {want:?} (generation {})",
                &pixels[..4],
                generation(format)
            ),
            Ok(GxmSceneOutcome::Ineligible(IneligibleReason::Texture)) => {
                eprintln!("device cannot sample {seam:?} - skipping that seam");
            }
            other => panic!("float mip scene failed: {other:?}"),
        }
    }
    // The float cube: every face carries the generated chain.
    let mut draw = cube_draw([1.0, 0.0, 0.0]);
    let tex = &mut Arc::make_mut(&mut draw.gxp.as_mut().expect("gxp").textures)[0].tex;
    tex.key = 0xf10c;
    tex.width = 4;
    tex.height = 4;
    tex.faces = 6;
    tex.texel = TexelSeam::Rgba16Float;
    tex.row_bytes = 32;
    tex.levels = 3;
    tex.lod_min = 2;
    tex.mip_filter = 1;
    tex.min_filter_linear = true;
    tex.mag_filter_linear = true;
    tex.rgba = Texels::ready(rgba16_face.repeat(6));
    let want = if generation(vk::Format::R16G16B16A16_SFLOAT) {
        [191, 0, 0, 255]
    } else {
        [0, 0, 0, 255]
    };
    match renderer.draw_scene(&device, &scene(vec![draw]), clear) {
        Ok(GxmSceneOutcome::Drawn(pixels)) => assert!(
            pixels.chunks_exact(4).all(|t| near(t, want)),
            "float cube sampled {:?}, not {want:?}",
            &pixels[..4]
        ),
        Ok(GxmSceneOutcome::Ineligible(IneligibleReason::Texture)) => {
            eprintln!("device cannot sample a float cube - skipping");
        }
        other => panic!("float cube mip scene failed: {other:?}"),
    }
}

/// A descriptor declaring a mip chain over an earlier
/// pass's surface converts on the GPU and generates the
/// chain there, as the reconstructed upload generated
/// it: the exact spelling at three levels, pinned to
/// the coarsest, samples the generated average with no
/// materialisation or CPU reconstruction. Gamma takes
/// the byte view whose sRGB image blits in linear
/// light, as the upload's did. A guest-authored chain
/// keeps the CPU reconstruction whole: its lower levels
/// are the guest's bytes, not a generated average.
#[test]
fn mip_declaring_sample_converts_and_generates_on_gpu() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let writer = || {
        let mut red = draw([1.0, 0.0, 0.0, 1.0]);
        red.region_clip = RegionClip {
            mode: RegionClip::INSIDE,
            rect: [0, 0, 3, 3],
        };
        let mut blue = draw([0.0, 0.0, 1.0, 1.0]);
        blue.region_clip = RegionClip {
            mode: RegionClip::INSIDE,
            rect: [4, 0, 7, 3],
        };
        scene(vec![red, blue])
    };
    let reader = |gamma: bool, guest_chain: bool| {
        let mut bound = textured_draw(2, 0.0, 1.0);
        let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x1000;
        tex.width = 8;
        tex.height = 4;
        tex.base_format = 0x0c;
        tex.row_bytes = 32;
        tex.levels = 3;
        tex.lod_min = 2;
        tex.mip_filter = 1;
        tex.min_filter_linear = true;
        tex.mag_filter_linear = true;
        tex.gamma = gamma;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready(vec![0; 8 * 4 * 4]);
        if guest_chain {
            // Level 1 (4x2) and level 2 (2x1), all green:
            // the chain the guest authored below level 0.
            let green: Vec<u8> = [0, 255, 0, 255].repeat(4 * 2 + 2);
            tex.guest_mips = Some(GuestMips {
                levels: 3,
                bytes: green.len(),
                texels: Texels::ready(green),
            });
        }
        let mut pass = scene(vec![bound]);
        pass.target.as_mut().expect("target").data_addr = 0x3000;
        pass
    };
    let run = |chain: &[RenderScene]| {
        let mut renderer = GxmSceneRenderer::new(&device);
        let targets = chain_drawn(
            renderer
                .draw_chain(&device, chain, [0.0, 0.0, 0.0, 1.0], 32)
                .expect("mip chain"),
        );
        let timing = &renderer.chain_timing;
        (
            targets,
            (
                timing.materialisations,
                timing.mat_live,
                timing.cpu_distinct,
                timing.conversions,
            ),
        )
    };
    for gamma in [false, true] {
        let (targets, counters) = run(&[writer(), reader(gamma, false)]);
        assert_eq!(counters.0, 0, "gamma {gamma} materialised: {counters:?}");
        assert_eq!(counters.1, 0, "gamma {gamma} live materialised: {counters:?}");
        assert_eq!(counters.2, 0, "gamma {gamma} reconstructed: {counters:?}");
        assert!(counters.3 >= 1, "gamma {gamma} conversion: {counters:?}");
        for y in 0..4 {
            assert_eq!(texel(&targets[1].rgba, 0, y), [255, 0, 0, 255], "gamma {gamma} left {y}");
            assert_eq!(texel(&targets[1].rgba, 7, y), [0, 0, 255, 255], "gamma {gamma} right {y}");
            // The coarsest level's two texels blend
            // across the middle: at x=3 the sample sits
            // three eighths of the way from the red
            // texel's centre to the blue one's.
            let mid = texel(&targets[1].rgba, 3, y);
            assert!(
                (152..=168).contains(&mid[0]) && mid[1] == 0 && (88..=104).contains(&mid[2]),
                "gamma {gamma} middle {y}: {mid:?}"
            );
        }
    }
    // The guest-authored chain keeps the CPU path and
    // samples its own green lower levels whole.
    let (targets, counters) = run(&[writer(), reader(false, true)]);
    assert!(counters.0 >= 1, "guest chain keeps CPU: {counters:?}");
    for y in 0..4 {
        for x in 0..8 {
            assert_eq!(texel(&targets[1].rgba, x, y), [0, 255, 0, 255], "guest {x},{y}");
        }
    }
}

/// A fullscreen surface sampled back at its own extent
/// under a declared mip chain, the phone shape: the
/// CPU reconstruction and its generated-chain upload
/// price against the GPU conversion on the same
/// workload.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_mip_declaring_sample_chain() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let mut bound = textured_draw(2, 0.0, 1.0);
    bound.viewport = [480.0, 272.0, 2.0, -2.0, 0.5, 0.5];
    bound.gxp.as_mut().expect("gxp").viewport = bound.viewport;
    {
        let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x10_0000;
        tex.width = 960;
        tex.height = 544;
        tex.base_format = 0x0c;
        tex.row_bytes = 960 * 4;
        tex.levels = 10;
        tex.mip_filter = 1;
        tex.min_filter_linear = true;
        tex.mag_filter_linear = true;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready(vec![0; 960 * 544 * 4]);
    }
    let mut reader = scene(vec![bound]);
    {
        let target = reader.target.as_mut().expect("target");
        target.data_addr = 0x40_0000;
        target.width = 960;
        target.height = 544;
        target.stride_px = 960;
    }
    let rounds = 30;
    let mut started = std::time::Instant::now();
    for round in 0..rounds + 3 {
        // The writer's colour moves a step a round, as
        // a game's surface changes a frame: no round's
        // bytes repeat, so neither path rides a cache.
        let mut quad = draw([round as f32 / 40.0, 0.25, 0.0, 1.0]);
        quad.viewport = [480.0, 272.0, 2.0, -2.0, 0.5, 0.5];
        quad.gxp.as_mut().expect("gxp").viewport = quad.viewport;
        let mut colour = scene(vec![quad]);
        {
            let target = colour.target.as_mut().expect("target");
            target.data_addr = 0x10_0000;
            target.width = 960;
            target.height = 544;
            target.stride_px = 960;
        }
        let chain = [colour, reader.clone()];
        match renderer
            .draw_chain(&device, &chain, [0.0, 0.0, 1.0, 1.0], 32)
            .expect("bench chain")
        {
            GxmChainOutcome::Drawn(_) => {}
            GxmChainOutcome::Ineligible(reason) => {
                panic!("bench chain refused: {}", reason.as_str())
            }
        }
        if round == 2 {
            started = std::time::Instant::now();
        }
    }
    let timing = &renderer.chain_timing;
    eprintln!(
        "bench_mip_declaring_sample_chain: {} rounds in {:.1}ms ({:.2}ms/chain), \
         cpu_distinct {}, materialisations {}, mat_live {}, conversions {}, \
         tex_misses {}, tex_upload_kb {}",
        rounds,
        started.elapsed().as_secs_f64() * 1000.0,
        started.elapsed().as_secs_f64() * 1000.0 / rounds as f64,
        timing.cpu_distinct,
        timing.materialisations,
        timing.mat_live,
        timing.conversions,
        timing.texture_misses,
        timing.texture_upload_bytes / 1024
    );
}

/// The authored window/sampler pairs link to the bindings the
/// Vulkan layouts spell: window at group 0/1 binding 1, vertex
/// samplers in group 2 after the fragment pairs, and the
/// module compiles to SPIR-V whole. This runs where the host
/// draw below cannot.
#[test]
fn authored_window_and_sampler_pairs_link_to_their_bindings() {
    let linked = vitars_shader::link_programs_memo(
        &mem_vertex_program(),
        &mem_fragment_program(),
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
    .expect("window pair links");
    assert_eq!(linked.vertex_bindings.mem_windows.len(), 1);
    assert_eq!(linked.vertex_bindings.mem_windows[0].bytes, 64);
    assert_eq!(linked.fragment_bindings.mem_windows.len(), 1);
    assert!(linked.wgsl.contains("@group(0) @binding(1)"));
    assert!(linked.wgsl.contains("@group(1) @binding(1)"));
    let wgsl = inject_clip_fixup(&linked.wgsl, ZFix::Viewport, true, false, None, true, Some(true))
        .expect("clip fixup");
    wgsl_to_spirv(&vitars_shader::wgsl::hoist_diagnostics(&wgsl)).expect("window module compiles");
    let linked = vitars_shader::link_programs_memo(
        &sampler_vertex_program(),
        &texture_fragment(),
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
    .expect("sampler pair links");
    assert_eq!(linked.fragment_bindings.samplers.len(), 1);
    assert_eq!(linked.vertex_bindings.samplers.len(), 1);
    assert_eq!(linked.vertex_bindings.samplers[0].unit, 0);
    for binding in 0..4 {
        assert!(
            linked
                .wgsl
                .contains(&format!("@group(2) @binding({binding})")),
            "group 2 binding {binding} declared"
        );
    }
    let wgsl = inject_clip_fixup(&linked.wgsl, ZFix::Viewport, true, false, None, true, Some(true))
        .expect("clip fixup");
    wgsl_to_spirv(&vitars_shader::wgsl::hoist_diagnostics(&wgsl)).expect("sampler module compiles");
}

/// An authored destination-reading pair links to the
/// destination texture at group 3 binding 1 and compiles to
/// SPIR-V whole; the host draw below is the device proof.
#[test]
fn authored_destination_pair_links_to_its_binding() {
    let linked = vitars_shader::link_programs_memo(
        &vertex_program(),
        &dest_fragment(),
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
    assert!(linked.reads_dest_color);
    assert!(!linked.dual_source);
    assert!(linked.dest_blend.is_none());
    assert!(linked.wgsl.contains("@group(3) @binding(1)"));
    let wgsl = inject_clip_fixup(&linked.wgsl, ZFix::Viewport, true, false, None, true, Some(true))
        .expect("clip fixup");
    let words = wgsl_to_spirv(&vitars_shader::wgsl::hoist_diagnostics(&wgsl))
        .expect("destination module compiles");
    // The same module rewrites to a subpass input whole:
    // the input-attachment serving takes the exact shape
    // the linker declares, Pack and all.
    assert!(dest_input_spirv(&words, false).is_some());
}

/// A non-linear destination read (the Pack shape) draws
/// through the input attachment: red, then destination
/// plus green packed, is yellow, with no pass split or
/// attachment copy. Hosts without Vulkan skip.
#[test]
fn the_host_draws_destination_reads_through_the_input_attachment() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    let red = draw([1.0, 0.0, 0.0, 1.0]);
    let mut over = draw([0.0, 1.0, 0.0, 0.0]);
    over.gxp.as_mut().expect("gxp").fprog = dest_fragment().into();
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![red, over]), clear)
            .expect("destination scene"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [255, 255, 0, 255]));
    assert!(
        renderer
            .state
            .pipeline.pipelines
            .iter()
            .any(|p| p.key.needs_dest && p.key.dest_input),
        "input-attachment pipeline built"
    );
}

/// The same pair asked for the dual-source lowering links
/// to two blend sources and no destination texture, and the
/// module compiles to SPIR-V whole: the plan the direct
/// chain now makes on a dual-source device, where before it
/// always took the pass split and its whole-attachment copy.
#[test]
fn authored_destination_pair_links_dual_source() {
    vitars_shader::module::set_dual_source_blend(true);
    let linked = vitars_shader::link_programs_memo(
        &vertex_program(),
        &dual_dest_fragment(),
        vitars_shader::LinkOptions {
            dual_source: true,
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
    assert!(linked.dual_source, "plan {:?}", vitars_shader::fragment_dual_source_plan(&dual_dest_fragment()));
    assert!(!linked.reads_dest_color);
    assert!(linked.wgsl.contains("@blend_src(1)"));
    assert!(!linked.wgsl.contains("@group(3) @binding(1)"));
    let wgsl = inject_clip_fixup(&linked.wgsl, ZFix::Viewport, true, false, None, true, Some(true))
        .expect("clip fixup");
    wgsl_to_spirv(&vitars_shader::wgsl::hoist_diagnostics(&wgsl))
        .expect("dual-source module compiles");
}

/// A destination-reading draw composites over the attachment
/// as the earlier draw left it: red, then destination plus
/// green, is yellow. The authored program is linear in the
/// destination, so a dual-source device blends it in the
/// ROP with no pass split or copy; the rest take the copy.
/// Hosts without Vulkan skip.
#[test]
fn the_host_draws_destination_reads() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    let red = draw([1.0, 0.0, 0.0, 1.0]);
    let mut over = draw([0.0, 1.0, 0.0, 0.0]);
    over.gxp.as_mut().expect("gxp").fprog = dual_dest_fragment().into();
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![red, over]), clear)
            .expect("destination scene"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [255, 255, 0, 255]));
    // The lowering, not just the picture: on a dual-source
    // device the destination draw's pipeline is the dual
    // one and no pipeline carries a destination copy.
    if device.dual_src_blend() {
        assert!(
            renderer.state.pipeline.pipelines.iter().any(|p| p.key.dual_source),
            "dual-source pipeline built"
        );
        assert!(
            renderer.state.pipeline.pipelines.iter().all(|p| !p.key.needs_dest),
            "no destination-copy pipeline built"
        );
    }
}

/// A destination-reading fragment and a plain one draw
/// exactly in BOTH orders, each scene's blobs dropped
/// before the next scene allocates its own. The two
/// programs are the same length, so a dropped blob's
/// allocation is exactly what the next scene's blob can
/// reuse - and the per-blob verdict memos (destination
/// read, dual-source plan, fold, window, blend width)
/// must answer for the blob in hand, never for the one
/// whose address it inherited: plain-then-destination
/// inheriting a plain verdict loses the destination read
/// and paints green where yellow belongs. Hosts without
/// Vulkan skip.
#[test]
fn dest_and_plain_fragments_draw_exactly_in_both_orders_after_drops() {
    let _knob = knob_read_lock();
    assert_eq!(
        dual_dest_fragment().len(),
        colour_fragment().len(),
        "the reuse hazard needs same-length blobs"
    );
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    // Red, then the second draw's fragment over it:
    // destination plus green is yellow, plain green
    // replaces. Every texel, exact bytes.
    let over_red = |renderer: &mut GxmSceneRenderer, fprog: Vec<u8>, colour: [f32; 4]| {
        let red = draw([1.0, 0.0, 0.0, 1.0]);
        let mut over = draw(colour);
        over.gxp.as_mut().expect("gxp").fprog = fprog.into();
        let scene = scene(vec![red, over]);
        let pixels = drawn(renderer.draw_scene(&device, &scene, clear).expect("scene draws"));
        drop(scene);
        pixels
    };
    let yellow = [255u8, 255, 0, 255].repeat(32);
    let green = [0u8, 255, 0, 255].repeat(32);
    // Destination first, its blob dropped, then plain.
    assert_eq!(over_red(&mut renderer, dual_dest_fragment(), [0.0, 1.0, 0.0, 0.0]), yellow);
    assert_eq!(over_red(&mut renderer, colour_fragment(), [0.0, 1.0, 0.0, 1.0]), green);
    // Plain first, its blob dropped, then destination.
    assert_eq!(over_red(&mut renderer, colour_fragment(), [0.0, 1.0, 0.0, 1.0]), green);
    assert_eq!(over_red(&mut renderer, dual_dest_fragment(), [0.0, 1.0, 0.0, 0.0]), yellow);
}

/// Factor 11 (`DST_ALPHA_SATURATE`) has no exact Vulkan
/// spelling and a plain draw carrying it refuses by name
/// (the host draw test). Where the guest blend equations
/// are not the ones the pipeline blends with - a
/// dual-source or recovered dest blend replacing them,
/// blending disabled on a raw64 target, no channel
/// written, the fragment program disabled, or an
/// alpha-single target blending by its alpha equation
/// alone - the factor is never evaluated and the scene
/// draws. Each scene below refused whole as blend state
/// before. Hosts without Vulkan skip.
#[test]
fn the_host_draws_unused_factor11_blend_state() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    // Factor 11 in both equations, both functions ADD.
    let factor11 = [15, 1, 1, 11, 11, 11, 11];

    // Dual-source: destination plus green is yellow, the
    // ROP blending `G + dst * F` over the guest equations.
    if device.dual_src_blend() {
        let red = draw([1.0, 0.0, 0.0, 1.0]);
        let mut over = draw([0.0, 1.0, 0.0, 0.0]);
        {
            let gxp = over.gxp.as_mut().expect("gxp");
            gxp.fprog = dual_dest_fragment().into();
            gxp.blend_state = factor11;
        }
        let pixels = drawn(
            renderer
                .draw_scene(&device, &scene(vec![red, over]), clear)
                .expect("dual-source factor11 scene"),
        );
        assert!(pixels.chunks_exact(4).all(|t| t == [255, 255, 0, 255]));
        assert!(
            renderer.state.pipeline.pipelines.iter().any(|p| p.key.dual_source),
            "dual-source pipeline built"
        );
    }

    // Dest blend: yellow modulated by red is red, the
    // recovered equation blending over the guest one.
    let yellow = draw([1.0, 1.0, 0.0, 1.0]);
    let mut over = draw([1.0, 0.0, 0.0, 1.0]);
    {
        let gxp = over.gxp.as_mut().expect("gxp");
        gxp.fprog = modulate_dest_fragment().into();
        gxp.blend_state = factor11;
    }
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![yellow, over]), clear)
            .expect("dest-blend factor11 scene"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [255, 0, 0, 255]));
    assert!(
        renderer
            .state
            .pipeline.pipelines
            .iter()
            .any(|p| p.key.dest_blend.is_some()),
        "dest-blend pipeline built: {:?}",
        renderer
            .state
            .pipeline.pipelines
            .iter()
            .map(|p| (p.key.dual_source, p.key.dest_blend, p.key.needs_dest))
            .collect::<Vec<_>>()
    );

    // Raw64: blending is disabled, so the equations are
    // never evaluated and the register words draw.
    let mut raw_draw = draw([1.0, 0.0, 0.0, 1.0]);
    raw_draw.gxp.as_mut().expect("gxp").blend_state = factor11;
    let mut raw = scene(vec![raw_draw]);
    raw.target.as_mut().expect("target").format = 0x1100_0000;
    match renderer.draw_scene(&device, &raw, clear).expect("raw64 factor11 scene") {
        GxmSceneOutcome::Drawn(pixels) => {
            assert_eq!(pixels.len(), 8 * 4 * 8);
            assert!(pixels.chunks_exact(8).all(|t| t == &pixels[..8]));
        }
        GxmSceneOutcome::Ineligible(IneligibleReason::BlendState) => {
            panic!("raw64 factor11 scene refused as blend state")
        }
        GxmSceneOutcome::Ineligible(reason) => {
            eprintln!(
                "device cannot draw the raw64 target ({}) - skipping that scene",
                reason.as_str()
            );
        }
    }

    // No channel written: the blend result lands nowhere.
    let mut masked = draw([1.0, 0.0, 0.0, 1.0]);
    masked.gxp.as_mut().expect("gxp").blend_state = [0, 1, 1, 11, 11, 11, 11];
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![masked]), clear)
            .expect("mask-0 factor11 scene"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [0, 0, 0, 255]));

    // Fragment program disabled: the write mask is empty
    // whatever the guest mask says.
    let mut disabled = draw([1.0, 0.0, 0.0, 1.0]);
    {
        let gxp = disabled.gxp.as_mut().expect("gxp");
        gxp.blend_state = factor11;
        gxp.fragment_program_enabled = false;
    }
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![disabled]), clear)
            .expect("fragment-disabled factor11 scene"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [0, 0, 0, 255]));

    // Alpha-single: the one stored channel blends by the
    // alpha equation alone, so factor 11 in the colour
    // equation is never evaluated.
    let mut single = draw([0.0, 0.0, 0.0, 1.0]);
    single.gxp.as_mut().expect("gxp").blend_state = [15, 1, 1, 11, 11, 4, 5];
    let mut alpha_scene = scene(vec![single]);
    alpha_scene.target.as_mut().expect("target").format = 0x8090_0000;
    let pixels = drawn(
        renderer
            .draw_scene(&device, &alpha_scene, clear)
            .expect("alpha-single factor11 scene"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [255, 0, 0, 255]));
}

/// Factor 11 (`DST_ALPHA_SATURATE`) in the alpha
/// equation alone: a saturate factor's alpha component
/// is one, so the alpha equation spells it `ONE` exact
/// and the scene stays on direct Vulkan in either
/// factor position. The colour equation keeps refusing
/// it by name. Hosts without Vulkan skip.
#[test]
fn the_host_blends_alpha_equation_factor11_as_one() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 1.0, 0.0];

    // Source position: alpha takes the drawn alpha whole.
    let mut src = draw([0.0, 1.0, 0.0, 0.5]);
    src.gxp.as_mut().expect("gxp").blend_state = [15, 1, 1, 1, 0, 11, 0];
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![src]), clear)
            .expect("alpha factor11 source scene"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [0, 255, 0, 128]));

    // Destination position: alpha takes the clear alpha
    // whole, which is zero here.
    let mut dst = draw([0.0, 1.0, 0.0, 0.5]);
    dst.gxp.as_mut().expect("gxp").blend_state = [15, 1, 1, 1, 0, 0, 11];
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![dst]), clear)
            .expect("alpha factor11 destination scene"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [0, 255, 0, 0]));

    // Colour equation: still no exact spelling.
    let mut colour = draw([0.0, 1.0, 0.0, 0.5]);
    colour.gxp.as_mut().expect("gxp").blend_state = [15, 1, 1, 11, 0, 1, 0];
    assert!(matches!(
        renderer
            .draw_scene(&device, &scene(vec![colour]), clear)
            .expect("colour factor11 scene"),
        GxmSceneOutcome::Ineligible(IneligibleReason::BlendState)
    ));
}

/// `SRC_ALPHA_SATURATE` in the alpha equation of an
/// alpha-single target: the factor's alpha component is
/// one, so the stored channel takes the term whole. The
/// host colour equation the alpha equation is copied into
/// would instead read the host destination alpha (one,
/// under the red-only write mask) and zero the term.
/// Both factor positions, the canonical pipeline the
/// `ONE` spelling shares, and the native factor on a
/// plain target are pinned exact. Hosts without Vulkan
/// skip.
#[test]
fn the_host_blends_alpha_single_saturate_as_one() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    let single = |draws| {
        let mut pass = scene(draws);
        pass.target.as_mut().expect("target").format = 0x8090_0000;
        pass
    };
    let alpha_blend = |colour: [f32; 4], src: u8, dst: u8| {
        let mut one = draw(colour);
        one.gxp.as_mut().expect("gxp").blend_state = [15, 1, 1, 1, 0, src, dst];
        one
    };

    // Source position: alpha one under saturate/zero
    // stores 255, not the zero the host factor gives.
    let pixels = drawn(
        renderer
            .draw_scene(&device, &single(vec![alpha_blend([0.0, 0.0, 0.0, 1.0], 10, 0)]), clear)
            .expect("alpha-single saturate source scene"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [255, 0, 0, 255]));
    // The ONE spelling is the same canonical pipeline.
    let pipelines = renderer.state.pipeline.len();
    let pixels = drawn(
        renderer
            .draw_scene(&device, &single(vec![alpha_blend([0.0, 0.0, 0.0, 1.0], 1, 0)]), clear)
            .expect("alpha-single one source scene"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [255, 0, 0, 255]));
    assert_eq!(renderer.state.pipeline.len(), pipelines);

    // Destination position: a seeded 128 under zero/
    // saturate is kept whole by a zero-alpha draw.
    let pixels = drawn(
        renderer
            .draw_scene(
                &device,
                &single(vec![
                    alpha_blend([0.0, 0.0, 0.0, 0.5], 1, 0),
                    alpha_blend([0.0, 0.0, 0.0, 0.0], 0, 10),
                ]),
                clear,
            )
            .expect("alpha-single saturate destination scene"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [128, 0, 0, 255]));

    // A plain target keeps the native factor in its
    // colour equation: destination alpha one zeroes the
    // red term, destination alpha zero passes it whole.
    let mut colour_blend = draw([1.0, 0.0, 0.0, 1.0]);
    colour_blend.gxp.as_mut().expect("gxp").blend_state = [15, 1, 1, 10, 0, 1, 0];
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![colour_blend.clone()]), clear)
            .expect("plain saturate scene"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [0, 0, 0, 255]));
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![colour_blend]), [0.0, 0.0, 0.0, 0.0])
            .expect("plain saturate clear-alpha scene"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [255, 0, 0, 255]));
}

/// Replace spelled NONE, ADD one/zero and SUBTRACT
/// one/zero draws the source whole over any destination
/// and shares the one pipeline: the spellings are one
/// host equation, and a second pipeline for the second
/// spelling is a driver compile for nothing. A real
/// blend beside them still blends and still splits.
/// Hosts without Vulkan skip.
#[test]
fn the_host_shares_one_pipeline_across_replace_spellings() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 1.0, 0.5];
    let spelled = |renderer: &mut GxmSceneRenderer, blend_state: [u8; 7]| {
        let mut one = draw([1.0, 0.0, 0.0, 0.25]);
        one.gxp.as_mut().expect("gxp").blend_state = blend_state;
        drawn(
            renderer
                .draw_scene(&device, &scene(vec![one]), clear)
                .expect("replace spelling scene"),
        )
    };
    let pixels = spelled(&mut renderer, [15, 0, 0, 0, 0, 0, 0]);
    assert!(pixels.chunks_exact(4).all(|t| t == [255, 0, 0, 64]));
    let pipelines = renderer.state.pipeline.len();
    for blend_state in [[15, 1, 1, 1, 0, 1, 0], [15, 2, 2, 1, 0, 1, 0]] {
        let pixels = spelled(&mut renderer, blend_state);
        assert!(pixels.chunks_exact(4).all(|t| t == [255, 0, 0, 64]));
        assert_eq!(
            renderer.state.pipeline.len(),
            pipelines,
            "replace spelling {blend_state:?} built a second pipeline"
        );
    }
    // Source-alpha blending over the blue clear is a
    // different equation and a different picture.
    let pixels = spelled(&mut renderer, [15, 1, 1, 4, 5, 1, 0]);
    assert!(pixels.chunks_exact(4).all(|t| t == [64, 0, 191, 64]));
    assert_eq!(renderer.state.pipeline.len(), pipelines + 1);
}

/// State variants of one program share the objects their
/// shape alone decides: the four descriptor set layouts,
/// the pipeline layout built from them and the shader
/// module built from the shared words. A variant that
/// remade them paid four layout creations, a pipeline
/// layout and a module parse beside its driver compile,
/// and its descriptor sets could never reuse a pooled
/// scene's held sets, whose layouts spelled another
/// pipeline's handles. The pictures still differ by
/// equation. Hosts without Vulkan skip.
#[test]
fn the_host_shares_layouts_across_state_variants() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 1.0, 0.5];
    let spelled = |renderer: &mut GxmSceneRenderer, blend_state: [u8; 7]| {
        let mut one = draw([1.0, 0.0, 0.0, 0.25]);
        one.gxp.as_mut().expect("gxp").blend_state = blend_state;
        drawn(
            renderer
                .draw_scene(&device, &scene(vec![one]), clear)
                .expect("variant scene"),
        )
    };
    let pixels = spelled(&mut renderer, [15, 0, 0, 0, 0, 0, 0]);
    assert!(pixels.chunks_exact(4).all(|t| t == [255, 0, 0, 64]));
    let pixels = spelled(&mut renderer, [15, 1, 1, 4, 5, 1, 0]);
    assert!(pixels.chunks_exact(4).all(|t| t == [64, 0, 191, 64]));
    assert_eq!(renderer.state.pipeline.len(), 2);
    let (first, second) = (&renderer.state.pipeline.pipelines[0], &renderer.state.pipeline.pipelines[1]);
    assert_eq!(first.layouts, second.layouts, "set layouts remade per variant");
    assert_eq!(first.layout, second.layout, "pipeline layout remade per variant");
}

/// Guest-memory windows and vertex samplers draw on the real
/// loader: a vertex window, a fragment window, a vertex
/// sampler, and an unbound fragment unit's zero texel. Each
/// refused whole before - memory window and vertex sampler by
/// name - so a drawn readback is the pass-after proof. Hosts
/// without Vulkan skip.
#[test]
fn the_host_draws_memory_windows_and_vertex_samplers() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    let window = |colour: [f32; 4]| {
        let mut bytes = vec![0u8; 64];
        for (i, value) in colour.iter().enumerate() {
            bytes[i * 4..i * 4 + 4].copy_from_slice(&value.to_le_bytes());
        }
        vec![(0x8000u32, Arc::from(bytes.as_slice()))]
    };
    // Vertex window: green from guest memory, not the attribute.
    let mut vertex_window = draw([1.0, 0.0, 0.0, 1.0]);
    {
        let gxp = vertex_window.gxp.as_mut().expect("gxp");
        gxp.vprog = mem_vertex_program().into();
        gxp.mem_windows = window([0.0, 1.0, 0.0, 1.0]);
    }
    // The window block counts exact: header 16 + the
    // captured 64, beside geometry 140 and depth 112.
    let planned = renderer
        .plan_scene(
            &device,
            &scene(vec![vertex_window.clone()]),
            ColourStart::Clear([0.0; 4]),
            PassIntent {
                retain_depth_sample: false,
                readback: true,
                retain_colour: false,
                adopt_colour: false,
                scale: 1,
            },
            &Vec::new(),
            &Vec::new(),
        )
        .expect("vertex window scene plans");
    assert_eq!(planned.arena_bytes.window, 80);
    assert_eq!(planned.arena_bytes.geometry, 140);
    assert_eq!(planned.arena_bytes.depth, 112);
    assert_eq!(planned.arena_bytes.total(), planned.arena.len() as u64);
    drop(planned);
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![vertex_window]), clear)
            .expect("vertex window scene"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [0, 255, 0, 255]));
    // Fragment window: blue from its own table.
    let mut fragment_window = draw([1.0, 0.0, 0.0, 1.0]);
    {
        let gxp = fragment_window.gxp.as_mut().expect("gxp");
        gxp.fprog = mem_fragment_program().into();
        gxp.frag_mem_windows = window([0.0, 0.0, 1.0, 1.0]);
    }
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![fragment_window]), clear)
            .expect("fragment window scene"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [0, 0, 255, 255]));
    // A capture that carried no window bytes refuses whole
    // rather than feeding the loads zeroes.
    let mut missing = draw([1.0, 0.0, 0.0, 1.0]);
    missing.gxp.as_mut().expect("gxp").vprog = mem_vertex_program().into();
    assert_eq!(
        renderer
            .draw_scene(&device, &scene(vec![missing]), clear)
            .expect("missing window scene"),
        GxmSceneOutcome::Ineligible(IneligibleReason::MemoryWindow)
    );
    // Vertex sampler: the colour attribute's xy names the
    // green texel of the two-texel texture.
    let mut vertex_sampler = textured_draw(2, 0.75, 0.75);
    {
        let gxp = vertex_sampler.gxp.as_mut().expect("gxp");
        gxp.vprog = sampler_vertex_program().into();
        gxp.fprog = colour_fragment().into();
        gxp.vertex_textures = gxp.textures.clone();
        gxp.textures = Arc::from([]);
    }
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![vertex_sampler]), clear)
            .expect("vertex sampler scene"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [0, 255, 0, 255]));
    // An unbound fragment unit - the unreadable descriptor the
    // builder left empty - binds the zero texel and draws.
    let mut unbound = textured_draw(2, 0.25, 0.75);
    unbound.gxp.as_mut().expect("gxp").textures = Arc::from([]);
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![unbound]), clear)
            .expect("unbound unit scene"),
    );
    assert!(pixels.chunks_exact(4).all(|t| t == [0, 0, 0, 0]));
}

#[test]
fn eligibility_predicates_are_exact() {
    let kind = |format, gamma| {
        ColourKind::of(&RttTarget {
            data_addr: 0x1000,
            width: 8,
            height: 4,
            format,
            gamma,
            msaa_downscale: false,
            multisample: 0,
            stride_px: 8,
        })
    };
    assert_eq!(kind(0, false), ColourKind::Unorm8);
    assert_eq!(kind(0, true), ColourKind::Srgb8);
    assert_eq!(kind(0x4100_0000, false), ColourKind::Float16);
    assert_eq!(kind(0x1100_0000, false), ColourKind::Raw64);
    assert_eq!(kind(0x0100_0000, false), ColourKind::Raw64);
    // The readback is the attachment's own bytes: eight a
    // texel for the float and raw64 kinds, four for the
    // byte kinds. Sizing it at four for every kind truncated
    // the logged 720x408 half-float target's readback to
    // half its surface, and its exact sample then refused
    // on length alone.
    assert_eq!(kind(0, false).readback_size(720, 408), 1_175_040);
    assert_eq!(kind(0, true).readback_size(720, 408), 1_175_040);
    assert_eq!(kind(0x4100_0000, false).readback_size(720, 408), 2_350_080);
    assert_eq!(kind(0x0100_0000, false).readback_size(720, 408), 2_350_080);
    assert_eq!(kind(0x1100_0000, false).readback_size(720, 408), 2_350_080);
    assert_eq!(effective_lod_min(15, 1), 0);
    assert_eq!(effective_lod_min(2, 4), 2);
    assert_eq!(effective_lod_min(15, 4), 3);
}

/// Memory-window packing is the wgpu chain's layout exactly:
/// headers, placements, storage past a uniform binding,
/// per-draw union sharing, and the raw-target fill that keeps
/// row padding. A count disagreement or an over-range block
/// packs nothing, so planning refuses whole.
#[test]
fn memory_window_blocks_pack_exactly() {
    use vitars_shader::module::MemWindow;
    let spec = |bytes, per_draw| MemWindow {
        buffer_index: 0,
        bytes,
        base_sa: 20,
        base_offset: 0,
        per_draw,
    };
    let captured = vec![
        (0x8000u32, Arc::from([1u8; 64].as_slice())),
        (0x9000, Arc::from([2u8; 32].as_slice())),
    ];
    let block = pack_windows(&[spec(64, false), spec(32, false)], &captured, None, 65536)
        .expect("fixed block");
    assert!(!block.storage);
    assert_eq!(block.bytes.len(), 32 + 64 + 32);
    assert_eq!(&block.bytes[0..4], &0x8000u32.to_le_bytes());
    assert_eq!(&block.bytes[16..20], &0x9000u32.to_le_bytes());
    assert!(block.bytes[32..96].iter().all(|b| *b == 1));
    assert!(block.bytes[96..128].iter().all(|b| *b == 2));
    // Count disagreement and an over-range block pack nothing.
    assert!(pack_windows(&[spec(64, false)], &captured, None, 65536).is_none());
    assert!(pack_windows(&[spec(64, false)], &captured[..1], None, 32).is_none());
    // Past 64 KiB the linked module declares storage.
    let big = vec![(0x8000u32, Arc::from(vec![7u8; 70000].as_slice()))];
    let block = pack_windows(&[spec(70000, false)], &big, None, 1 << 20).expect("storage");
    assert!(block.storage);
    // Per-draw: overlapping windows share one union copy, and
    // each header names its words and first word.
    let overlapping = vec![
        (0x1000u32, Arc::from([3u8; 64].as_slice())),
        (0x1010, Arc::from([4u8; 64].as_slice())),
    ];
    let block = pack_windows(
        &[spec(1 << 20, true), spec(1 << 20, true)],
        &overlapping,
        Some(&[64, 64]),
        1 << 20,
    )
    .expect("per-draw block");
    assert!(block.storage);
    assert_eq!(block.bytes.len(), 32 + 80);
    let header = |i: usize| {
        let at = i * 16;
        [
            u32::from_le_bytes(block.bytes[at..at + 4].try_into().expect("base")),
            u32::from_le_bytes(block.bytes[at + 4..at + 8].try_into().expect("words")),
            u32::from_le_bytes(block.bytes[at + 8..at + 12].try_into().expect("first")),
        ]
    };
    assert_eq!(header(0), [0x1000, 16, 8]);
    assert_eq!(header(1), [0x1010, 16, 12]);
    // Eight-byte-texel GPU fills land their window data on
    // an eight-byte boundary in every span: a first span
    // padded for its fill must not leave a second filled
    // span four bytes past one.
    let filled = vec![
        (0x1004u32, Arc::from([5u8; 64].as_slice())),
        (0x1008, Arc::from([6u8; 64].as_slice())),
        (0x2000, Arc::from([7u8; 64].as_slice())),
    ];
    let plan = plan_windows(
        &[spec(1 << 20, true), spec(1 << 20, true), spec(1 << 20, true)],
        &filled,
        Some(&[64, 64, 64]),
        1 << 20,
        &[false, true, true],
    )
    .expect("filled per-draw plan");
    assert_eq!(plan.data[1].0 % 8, 0, "first filled span aligns");
    assert_eq!(plan.data[2].0 % 8, 0, "second filled span aligns");
    // The second window's bytes win where they overlap the
    // first's, as one snapshot of the same memory.
    assert!(block.bytes[32..48].iter().all(|b| *b == 3));
    assert!(block.bytes[48..112].iter().all(|b| *b == 4));
    // Raw fill: texel rows land, pitch padding keeps its bytes.
    let mut window = (0x2000u32, Arc::from([9u8; 64].as_slice()));
    let readback: Vec<u8> = (0..32).collect();
    assert!(fill_window_from_raw(
        &mut window,
        0x2000,
        2,
        2,
        4,
        &readback
    ));
    assert_eq!(&window.1[0..16], &readback[0..16]);
    assert!(window.1[16..32].iter().all(|b| *b == 9));
    assert_eq!(&window.1[32..48], &readback[16..32]);
    assert!(window.1[48..64].iter().all(|b| *b == 9));
    assert!(!fill_window_from_raw(
        &mut window,
        0x8000,
        2,
        2,
        4,
        &readback
    ));
}

/// A block texture's guest range is its blocks, not its decoded
/// seam: pricing PVRTC/BC per texel row claimed four to eight
/// times the bytes and refused by false overlap with a nearby
/// surface. Border modes spell as the wgpu chain spells them,
/// and the float seam never demands linear filtering.
#[test]
fn block_texture_guest_ranges_are_exact() {
    let mut tex = textured_draw(2, 0.0, 1.0).gxp.expect("gxp").textures[0]
        .tex
        .clone();
    // PVRTC 4bpp 512x512: 128x128 blocks of 8 bytes.
    tex.base_format = 0x83;
    tex.width = 512;
    tex.height = 512;
    tex.row_bytes = 1024;
    tex.levels = 1;
    assert_eq!(texture_guest_bytes(&tex), 128 * 128 * 8);
    // Its chain adds each level's blocks, not a seam estimate.
    tex.levels = 3;
    assert_eq!(
        texture_guest_bytes(&tex),
        (128 * 128 + 64 * 64 + 32 * 32) * 8
    );
    // BC3 256x256: 64x64 blocks of 16 bytes.
    tex.base_format = 0x87;
    tex.width = 256;
    tex.height = 256;
    tex.row_bytes = 1024;
    tex.levels = 1;
    assert_eq!(texture_guest_bytes(&tex), 64 * 64 * 16);
    // A strided RGBA8 window keeps its wider pitch.
    tex.base_format = 0x0c;
    tex.width = 64;
    tex.height = 32;
    tex.row_bytes = 512;
    assert_eq!(texture_guest_bytes(&tex), 512 * 32);
    // The measured G-buffer neighbours: a 720x408 depth
    // plane at stride 736 and the 720x408 half-float target
    // beside it. Both pitches sit under the Morton-padded
    // stride (1024 texels), so both are linear and priced
    // at their rows; Morton pricing claimed the next
    // allocation and refused the chain whole.
    tex.base_format = 0x15;
    tex.width = 720;
    tex.height = 408;
    tex.row_bytes = 2944;
    assert_eq!(texture_guest_bytes(&tex), 2944 * 408);
    tex.base_format = 0x1b;
    tex.row_bytes = 5760;
    assert_eq!(texture_guest_bytes(&tex), 5760 * 408);
    // A pitch at the padded stride can spell the swizzled
    // layout, so it keeps the Morton price.
    tex.base_format = 0x15;
    tex.row_bytes = 4096;
    assert_eq!(texture_guest_bytes(&tex), 1024 * 512 * 4);
    for (mode, want) in [
        (4, vk::SamplerAddressMode::REPEAT),
        (5, vk::SamplerAddressMode::CLAMP_TO_BORDER),
        (6, vk::SamplerAddressMode::CLAMP_TO_EDGE),
        (7, vk::SamplerAddressMode::CLAMP_TO_EDGE),
    ] {
        assert_eq!(address_mode(mode), Some(want), "mode {mode}");
    }
    assert_eq!(address_mode(8), None);
    tex.texel = TexelSeam::Rg32Float;
    tex.min_filter_linear = true;
    tex.mag_filter_linear = true;
    // Guest linear is honoured where the device format
    // carries it; the proof is per format, not per seam.
    assert!(texture_filter_linear(&tex, 1));
}

#[test]
fn in_place_load_gates_and_ownership_takes_are_exact() {
    let colour = |sampleable: bool| ColourRef {
        image: vk::Image::null(),
        view: vk::ImageView::null(),
        present_view: vk::ImageView::null(),
        sample_views: [vk::ImageView::null(); 2],
        width: 2,
        height: 1,
        kind: ColourKind::Unorm8,
        guest_format: 0,
        sampleable,
    };
    // Only a multisampled load of a sampleable retained
    // image binds it directly as the seed texture.
    assert!(ColourStart::LoadGpu(colour(true)).seed_direct(4));
    assert!(!ColourStart::LoadGpu(colour(true)).seed_direct(1));
    assert!(!ColourStart::LoadGpu(colour(false)).seed_direct(4));
    assert!(!ColourStart::Clear([0.0; 4]).seed_direct(4));
    assert!(!ColourStart::LoadCpu(Arc::from(&[][..])).seed_direct(4));

    // An in-place load takes its image out of the retained
    // store by handle, once; the entry's CPU snapshot and
    // byte accounting stay for commit to replace.
    let mut retained = RetainedTargets::new();
    let key = retained_surface(0x1000, 2, 1, 2, 0, false);
    retained.record(
        key,
        Some(ColourImage {
            image: vk::Image::null(),
            memory: vk::DeviceMemory::null(),
            view: vk::ImageView::null(),
            present_view: vk::ImageView::null(),
            sample_views: [vk::ImageView::null(); 2],
            width: 2,
            height: 1,
            kind: ColourKind::Unorm8,
            sampleable: true,
            initialized: true,
        }),
        Some(Arc::from(&[0u8; 8][..])),
        8,
        &mut |_| {},
    );
    assert!(retained.take_gpu(vk::Image::null()).is_some());
    assert!(retained.take_gpu(vk::Image::null()).is_none());
    assert_eq!(retained.bytes, 8);

    // A depth surface taken for an in-place load leaves
    // the store whole, bytes included.
    let mut depth: DepthStore<u32> = DepthStore::new();
    let depth_key = depth_key(0x2000, 2, 1, vk::Format::D32_SFLOAT);
    depth.stage(depth_key, 0, 7, 16, &mut |_| {});
    assert_eq!(depth.take(&depth_key), Some(7));
    assert_eq!(depth.take(&depth_key), None);
    assert_eq!(depth.bytes, 0);
}

#[test]
fn deferral_gate_refuses_what_cannot_cross_late() {
    // A presentable final, no depth writeback owed, commit
    // under the cap: the chain may be held across the
    // guest frame. A colour readback is not a gate input
    // at all: its copy queued with the pass that painted
    // it, so it harvests at the deferred finish and the
    // caller writes it back one frame late.
    assert_eq!(defer_refusal(true, true, false, 0, 1024), None);
    // A final that does not present directly crosses by
    // readback at the fence, held or not: the picture
    // itself is owed, not just a writeback.
    assert_eq!(
        defer_refusal(false, false, false, 0, 0),
        Some(DeferRefusal::NotPresentable)
    );
    assert_eq!(
        defer_refusal(true, false, false, 0, 0),
        Some(DeferRefusal::NotPresentable)
    );
    // A depth writeback plan still refuses: its copy is
    // not queued at submission, so deferring it would
    // serialise a fresh fence wait at the finish.
    assert_eq!(
        defer_refusal(true, true, true, 0, 0),
        Some(DeferRefusal::DepthWriteback)
    );
    // A commit that could clear the retained store past
    // its cap could evict the final image being presented.
    assert_eq!(
        defer_refusal(true, true, false, RETAINED_CAP, 1),
        Some(DeferRefusal::CommitCap)
    );
    assert_eq!(
        defer_refusal(true, true, false, RETAINED_CAP - 1, 1),
        None
    );
}

/// Submit then finish is the synchronous chain whole: the
/// same targets, the predicted final image the one the
/// finish confirms, and no second chain or scene submits
/// while the first is held. Hosts without Vulkan skip.
#[test]
fn submitted_chain_finishes_as_the_synchronous_chain() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    let red = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    let mut green = scene(vec![draw([0.0, 1.0, 0.0, 1.0])]);
    green.target.as_mut().expect("target").data_addr = 0x2000;
    let chain = [red, green];
    let synchronous = chain_drawn(
        renderer
            .draw_chain(&device, &chain, clear, 0)
            .expect("synchronous chain"),
    );
    let pending = match renderer
        .submit_chain(&device, &chain, clear, 0)
        .expect("submitted chain")
    {
        ChainSubmission::Drawn(pending) => pending,
        ChainSubmission::Ineligible(reason) => {
            panic!("submitted chain refused: {}", reason.as_str())
        }
    };
    // One chain unfinished at a time, scene draws included.
    assert!(
        renderer.submit_chain(&device, &chain, clear, 0).is_err(),
        "second submit refused while held"
    );
    assert!(
        renderer.draw_scene(&device, &chain[0], clear).is_err(),
        "scene draw refused while held"
    );
    let predicted = pending.predicted_final_image();
    let finished = renderer
        .finish_chain(&device, pending, true)
        .expect("finished chain");
    assert_eq!(finished.len(), synchronous.len());
    for (held, sync) in finished.iter().zip(&synchronous) {
        assert_eq!(
            (held.data_addr, held.width, held.height, &held.rgba),
            (sync.data_addr, sync.width, sync.height, &sync.rgba)
        );
        assert_eq!(held.depth_writeback, sync.depth_writeback);
    }
    // The prediction is the finished final image itself,
    // where the chain was deferrable at all.
    if let Some(predicted) = predicted {
        assert_eq!(finished.last().expect("targets").final_image, Some(predicted));
    }
    // The finish releases the renderer for the next chain.
    let _ = chain_drawn(
        renderer
            .draw_chain(&device, &chain, clear, 0)
            .expect("chain after finish"),
    );
}

/// The overlap seed: a pass whose target overlaps a
/// standing surface without naming it exactly loads the
/// overlay's bytes under its own descriptor, as the
/// tiler load holds them.
#[test]
fn overlap_targets_seed_from_the_standing_overlay() {
    let _knob = knob_read_lock();
    let target = |addr: u32, width: u32, height: u32, stride_px: u32, format: u32| RttTarget {
        data_addr: addr,
        width,
        height,
        format,
        gamma: false,
        msaa_downscale: false,
        multisample: 0,
        stride_px,
    };
    let slot = |surface: TargetSurface, cpu: Option<Vec<u8>>| {
        let mut slot = LiveColour::new(surface);
        slot.standing = true;
        slot.cpu = cpu.map(Into::into);
        slot
    };
    let surface = |addr: u32, width: u32, height: u32, stride_px: u32, format: u32| {
        TargetSurface {
            addr,
            width,
            height,
            stride_px,
            format,
            gamma: false,
        }
    };
    // Texel i of the 8x4 pattern is [i, i + 100, 7, 255].
    let pattern: Vec<u8> = (0..32u8).flat_map(|i| [i, i + 100, 7, 255]).collect();
    let texels = |indices: &[u8]| -> Vec<u8> {
        indices
            .iter()
            .flat_map(|&i| [i, i + 100, 7, 255])
            .collect()
    };
    let no_materialise = |_: &[ColourRef]| -> Result<Vec<Arc<[u8]>>, VulkanError> {
        panic!("seed bytes are already on the CPU")
    };
    let writer = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    let pass = |target: RttTarget| {
        let mut pass = scene(vec![draw([0.0, 1.0, 0.0, 1.0])]);
        pass.target = Some(target);
        pass
    };
    // Same base, smaller extent.
    let smaller = target(0x1000, 4, 2, 8, 0);
    assert_eq!(chain_verdict(&[writer.clone(), pass(smaller)]), Ok(()));
    let seed = overlap_seed(
        &smaller,
        &mut [slot(surface(0x1000, 8, 4, 8, 0), Some(pattern.clone()))],
        &no_materialise,
    )
    .expect("seed")
    .bytes()
    .expect("smaller extent seeds");
    assert_eq!(&*seed, texels(&[0, 1, 2, 3, 8, 9, 10, 11]).as_slice());
    // A shifted sub-rectangle: one pitch and two texels in.
    let shifted = target(0x1000 + 40, 4, 2, 8, 0);
    assert_eq!(chain_verdict(&[writer.clone(), pass(shifted)]), Ok(()));
    let seed = overlap_seed(
        &shifted,
        &mut [slot(surface(0x1000, 8, 4, 8, 0), Some(pattern.clone()))],
        &no_materialise,
    )
    .expect("seed")
    .bytes()
    .expect("shifted seeds");
    assert_eq!(
        &*seed,
        texels(&[10, 11, 12, 13, 18, 19, 20, 21]).as_slice()
    );
    // A pitch change: the narrower descriptor's odd rows
    // name the wider surface's pitch padding, which the
    // anchored grace reads as zero.
    let repitched = target(0x1000, 8, 4, 8, 0);
    let mut wide_writer = writer.clone();
    wide_writer.target.as_mut().expect("target").stride_px = 16;
    assert_eq!(chain_verdict(&[wide_writer, pass(repitched)]), Ok(()));
    let seed = overlap_seed(
        &repitched,
        &mut [slot(surface(0x1000, 8, 4, 16, 0), Some(pattern.clone()))],
        &no_materialise,
    )
    .expect("seed")
    .bytes()
    .expect("repitched seeds");
    let mut expected = texels(&[0, 1, 2, 3, 4, 5, 6, 7]);
    expected.extend([0; 32]);
    expected.extend(texels(&[8, 9, 10, 11, 12, 13, 14, 15]));
    expected.extend([0; 32]);
    assert_eq!(&*seed, expected.as_slice());
    // A format change at the same extent and pitch is
    // exempt and never seeds: the pass loads its own
    // retained image, not the earlier kind's bytes
    // reinterpreted, and materialises nothing.
    let float_target = target(0x1000, 8, 4, 8, 0x2100_0000);
    assert_eq!(
        chain_verdict(&[writer.clone(), pass(float_target)]),
        Ok(())
    );
    for cpu in [Some(pattern.clone()), None] {
        let seed = overlap_seed(
            &float_target,
            &mut [slot(surface(0x1000, 8, 4, 8, 0), cpu)],
            &no_materialise,
        )
        .expect("seed");
        assert!(
            matches!(seed, OverlapSeed::NotNeeded),
            "exempt reformat never seeds: {seed:?}"
        );
    }
    // A multisampled overlap seeds on the CPU: the load
    // is not the direct GPU seed a multisampled exact
    // image may bind.
    let mut msaa = target(0x1000, 4, 2, 8, 0);
    msaa.multisample = 1;
    msaa.msaa_downscale = true;
    assert_eq!(chain_verdict(&[writer.clone(), pass(msaa)]), Ok(()));
    let seed = overlap_seed(
        &msaa,
        &mut [slot(surface(0x1000, 8, 4, 8, 0), Some(pattern.clone()))],
        &no_materialise,
    )
    .expect("seed")
    .bytes()
    .expect("msaa seeds");
    let start = ColourStart::LoadCpu(seed);
    assert!(start.loads() && !start.seed_direct(2));
    // An F11F11F10 seed carries alpha one in its bytes:
    // the GPU alpha fix only fires on a GPU seed.
    let f11_cpu: Vec<u8> = [0x3c00u16, 0, 0, 0]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect::<Vec<_>>()
        .repeat(32);
    let f11_smaller = target(0x1000, 4, 2, 8, 0x2100_0000);
    let seed = overlap_seed(
        &f11_smaller,
        &mut [slot(
            surface(0x1000, 8, 4, 8, 0x2100_0000),
            Some(f11_cpu),
        )],
        &no_materialise,
    )
    .expect("seed")
    .bytes()
    .expect("f11 seeds");
    for texel in seed.chunks_exact(8) {
        assert_eq!(&texel[0..2], &0x3c00u16.to_le_bytes());
        assert_eq!(&texel[6..8], &0x3c00u16.to_le_bytes());
    }
    // A depth store superseding the surface ends its
    // standing: the overlap refuses whole, and no seed
    // reads the superseded image.
    let mut stored = pass(target(0x3000, 8, 4, 8, 0));
    stored.depth_addr = 0x1000;
    stored.zls_control = 0x4;
    assert_eq!(
        chain_verdict(&[writer.clone(), stored, pass(smaller)]),
        Err(IneligibleReason::ChainShape)
    );
    let mut superseded = slot(surface(0x1000, 8, 4, 8, 0), Some(pattern.clone()));
    superseded.standing = false;
    let seed = overlap_seed(&smaller, &mut [superseded], &no_materialise).expect("seed");
    assert!(
        matches!(seed, OverlapSeed::Refused),
        "a superseded surface refuses, never falls back: {seed:?}"
    );
    // Rows no standing surface covers refuse.
    let taller = target(0x1000, 8, 8, 8, 0);
    assert_eq!(
        chain_verdict(&[writer.clone(), pass(taller)]),
        Err(IneligibleReason::ChainShape)
    );
    let seed = overlap_seed(
        &taller,
        &mut [slot(surface(0x1000, 8, 4, 8, 0), Some(pattern.clone()))],
        &no_materialise,
    )
    .expect("seed");
    assert!(
        matches!(seed, OverlapSeed::Refused),
        "uncovered rows refuse: {seed:?}"
    );
    // The exact image is superseded by the seed where
    // another overlapping surface wrote over it: the
    // 4x4 surface's tight rows land across the exact
    // surface's first two rows in byte space.
    let exact = target(0x1000, 8, 4, 8, 0);
    let over: Vec<u8> = [200, 201, 202, 255].repeat(16);
    let seed = overlap_seed(
        &exact,
        &mut [
            slot(surface(0x1000, 8, 4, 8, 0), Some(pattern.clone())),
            slot(surface(0x1000, 4, 4, 4, 0), Some(over)),
        ],
        &no_materialise,
    )
    .expect("seed")
    .bytes()
    .expect("the overlay supersedes the exact image");
    let mut expected = [200, 201, 202, 255].repeat(16);
    expected.extend(texels(&[
        16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
    ]));
    assert_eq!(&*seed, expected.as_slice());
    // Only the standing slots the descriptor touches
    // materialise, and their bytes cache in the slot.
    let mut touching = slot(surface(0x1000, 8, 4, 8, 0), None);
    touching.gpu = Some(null_colour(8, 4).reference(0));
    let mut elsewhere = slot(surface(0x5000, 2, 2, 2, 0), None);
    elsewhere.gpu = Some(null_colour(2, 2).reference(0));
    let mut live = [touching, elsewhere];
    let calls = std::cell::Cell::new(0);
    let seed = overlap_seed(&smaller, &mut live, &|colours: &[ColourRef]| {
        calls.set(calls.get() + 1);
        Ok::<Vec<Arc<[u8]>>, VulkanError>(
            colours.iter().map(|_| pattern.clone().into()).collect(),
        )
    })
    .expect("seed")
    .bytes()
    .expect("materialised seed");
    assert_eq!(&*seed, texels(&[0, 1, 2, 3, 8, 9, 10, 11]).as_slice());
    assert_eq!(calls.get(), 1);
    assert!(live[0].cpu.is_some() && live[1].cpu.is_none());
}

/// A later overlap target reads the earlier image for
/// its seed, so the image retains even where a depth
/// store superseded it at the chain's end.
#[test]
fn chain_retains_names_the_overlap_seed_reader() {
    let mut stored = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    stored.depth_addr = 0x1000;
    stored.zls_control = 0x4;
    let mut overlap = scene(vec![draw([0.0, 1.0, 0.0, 1.0])]);
    {
        let target = overlap.target.as_mut().expect("target");
        target.width = 4;
        target.height = 2;
    }
    assert_eq!(chain_retains(&[stored, overlap]), [true, true]);
}

/// A refused chain names the refusals its first one
/// masks: the dry-run collects the store window and the
/// unknown multisample mode behind an unseedable
/// overlap, bounded to its scene cap.
#[test]
fn dry_run_names_masked_refusal_families() {
    let _knob = knob_read_lock();
    let writer = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    let mut unseedable = scene(vec![draw([0.0, 1.0, 0.0, 1.0])]);
    unseedable.target.as_mut().expect("target").height = 8;
    let mut storing = draw([0.0, 0.0, 1.0, 1.0]);
    storing
        .gxp
        .as_mut()
        .expect("gxp")
        .frag_store_windows = vec![(0x9000, Arc::from(&[][..]))];
    let mut store_pass = scene(vec![storing]);
    store_pass.target.as_mut().expect("target").data_addr = 0x3000;
    let mut msaa_pass = scene(vec![draw([1.0, 1.0, 0.0, 1.0])]);
    {
        let target = msaa_pass.target.as_mut().expect("target");
        target.data_addr = 0x4000;
        target.multisample = 3;
        target.msaa_downscale = true;
    }
    msaa_pass.depth_addr = 0x5000;
    msaa_pass.zls_control = 0x4;
    let chain = [writer, unseedable, store_pass, msaa_pass];
    assert_eq!(
        chain_verdict(&chain),
        Err(IneligibleReason::ChainShape),
        "the first refusal is the verdict"
    );
    let families = dry_run_refusals(&chain, &[false; 4], 0);
    assert!(
        families
            .iter()
            .any(|(reason, _, detail)| *reason == IneligibleReason::StoreWindow
                && detail.contains("scene 2")
                && detail.contains("class count-mismatch")
                && detail.contains("captured 1 linked 0")
                && detail.contains("union 0x9000..0x9000 span 0")
                && detail.contains("windows [0x9000+0 a4 0 l4 0]")),
        "store window named with values: {families:?}"
    );
    assert!(
        families
            .iter()
            .any(|(reason, _, detail)| *reason == IneligibleReason::TargetMsaa
                && detail.contains("scene 3")),
        "unknown msaa mode named: {families:?}"
    );
    // The scan is bounded: past its scene cap nothing is
    // judged, however the later scenes spell.
    let many: Vec<RenderScene> = (0..100)
        .map(|index| {
            let mut storing = draw([0.0, 0.0, 1.0, 1.0]);
            storing
                .gxp
                .as_mut()
                .expect("gxp")
                .frag_store_windows = vec![(0x9000, Arc::from(&[][..]))];
            let mut pass = scene(vec![storing]);
            pass.target.as_mut().expect("target").data_addr = 0x1_0000 + index * 0x1000;
            pass
        })
        .collect();
    let families = dry_run_refusals(&many, &[false; 100], 0);
    // One line for the family, counted, past no scene
    // cap: indices and addresses are not in the key.
    assert_eq!(families.len(), 1, "{families:?}");
    assert!(families[0].2.contains("count 64"), "{families:?}");
    assert!(!families[0].1.contains("scene"), "{families:?}");
}

/// A pass painting half an overlapping smaller target
/// keeps the seed's colour where it does not paint: the
/// uncovered texels are the earlier surface's, loaded.
#[test]
fn overlap_seed_preserves_unpainted_texels() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let red = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    let mut green_draw = draw([0.0, 1.0, 0.0, 1.0]);
    green_draw.region_clip = RegionClip {
        mode: RegionClip::INSIDE,
        rect: [0, 0, 3, 1],
    };
    let mut green = scene(vec![green_draw]);
    green.target.as_mut().expect("target").height = 2;
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[red, green], [0.0, 0.0, 0.0, 1.0], 16)
            .expect("seeded chain"),
    );
    assert_eq!(targets.len(), 2);
    assert_eq!(targets[1].rgba.len(), 8 * 2 * 4);
    for y in 0..2 {
        for x in 0..8 {
            let expected = if x < 4 {
                [0, 255, 0, 255]
            } else {
                [255, 0, 0, 255]
            };
            assert_eq!(texel(&targets[1].rgba, x, y), expected, "texel {x},{y}");
        }
    }
}

/// The overlap seed composes on the GPU: composite
/// latest-writer, offset, pitch-padding zero grace,
/// gamma bytes carried raw and the F11 alpha lane all
/// land byte-identical to the CPU seed, with no
/// materialisation, seed fence or CPU reconstruction.
/// A multisampled overlap keeps the CPU seed whole.
#[test]
fn overlap_seed_composes_on_gpu() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    // A pass painting its left half green over the seed.
    let paint_left = |height: u32| {
        let mut green_draw = draw([0.0, 1.0, 0.0, 1.0]);
        green_draw.region_clip = RegionClip {
            mode: RegionClip::INSIDE,
            rect: [0, 0, 3, height - 1],
        };
        scene(vec![green_draw])
    };
    let run = |chain: &[RenderScene]| {
        let mut renderer = GxmSceneRenderer::new(&device);
        let targets = chain_drawn(
            renderer
                .draw_chain(&device, chain, [0.0, 0.0, 0.0, 1.0], 16)
                .expect("seeded chain"),
        );
        let timing = &renderer.chain_timing;
        (
            targets,
            (
                timing.materialisations,
                timing.mat_seed,
                timing.cpu_distinct,
                timing.overlay_seeds,
            ),
        )
    };
    let red = [255, 0, 0, 255];
    let green = [0, 255, 0, 255];
    // Composite: the 4x4 blue surface wrote last over
    // the 8x4 red one's first two rows in byte space.
    let mut blue = scene(vec![draw([0.0, 0.0, 1.0, 1.0])]);
    {
        let target = blue.target.as_mut().expect("target");
        target.width = 4;
        target.stride_px = 4;
    }
    let (targets, counters) = run(&[scene(vec![draw([1.0, 0.0, 0.0, 1.0])]), blue, paint_left(4)]);
    assert_eq!(counters, (0, 0, 0, 2), "composite seed counters");
    for y in 0..4 {
        for x in 0..8 {
            let expected = if x < 4 {
                green
            } else if y < 2 {
                [0, 0, 255, 255]
            } else {
                red
            };
            assert_eq!(texel(&targets[2].rgba, x, y), expected, "composite {x},{y}");
        }
    }
    // Offset: the target names row 1, texel 2 of the
    // red surface, at its pitch.
    let mut offset = paint_left(2);
    {
        let target = offset.target.as_mut().expect("target");
        target.data_addr = 0x1000 + 40;
        target.height = 2;
    }
    let (targets, counters) = run(&[scene(vec![draw([1.0, 0.0, 0.0, 1.0])]), offset]);
    assert_eq!(counters, (0, 0, 0, 1), "offset seed counters");
    for y in 0..2 {
        for x in 0..8 {
            let expected = if x < 4 { green } else { red };
            assert_eq!(texel(&targets[1].rgba, x, y), expected, "offset {x},{y}");
        }
    }
    // Pitch padding: the writer's rows sit at stride
    // 16, the target reads at stride 8, so its odd rows
    // name pitch padding and seed as the zero grace.
    let mut wide = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    wide.target.as_mut().expect("target").stride_px = 16;
    let (targets, counters) = run(&[wide, paint_left(4)]);
    assert_eq!(counters, (0, 0, 0, 1), "padding seed counters");
    for y in 0..4 {
        for x in 4..8 {
            let expected = if y % 2 == 0 { red } else { [0, 0, 0, 0] };
            assert_eq!(texel(&targets[1].rgba, x, y), expected, "padding {x},{y}");
        }
    }
    // Gamma: the seed carries the sRGB bytes the
    // writer stored, never re-encoded.
    let mut gamma_writer = scene(vec![draw([0.5, 0.25, 0.0, 1.0])]);
    gamma_writer.target.as_mut().expect("target").gamma = true;
    let mut gamma_final = paint_left(2);
    {
        let target = gamma_final.target.as_mut().expect("target");
        target.height = 2;
        target.gamma = true;
    }
    let (targets, counters) = run(&[gamma_writer, gamma_final]);
    assert_eq!(counters, (0, 0, 0, 1), "gamma seed counters");
    for y in 0..2 {
        for x in 0..8 {
            let expected = if x < 4 { green } else { [188, 137, 0, 255] };
            assert_eq!(texel(&targets[1].rgba, x, y), expected, "gamma {x},{y}");
        }
    }
    // F11F11F10: the float lanes survive the seed and
    // the unstored alpha lane seeds as one, whatever
    // alpha the writer's fragment left in the
    // attachment.
    let mut f11_writer = scene(vec![draw([0.75, 0.5, 0.25, 0.25])]);
    f11_writer.target.as_mut().expect("target").format = 0x2100_0000;
    let mut f11_final = paint_left(2);
    {
        let target = f11_final.target.as_mut().expect("target");
        target.height = 2;
        target.format = 0x2100_0000;
    }
    let (targets, counters) = run(&[f11_writer, f11_final]);
    assert_eq!(counters, (0, 0, 0, 1), "f11 seed counters");
    let halves = |x: usize, y: usize| -> [u16; 4] {
        let at = (y * 8 + x) * 8;
        std::array::from_fn(|lane| {
            u16::from_le_bytes([
                targets[1].rgba[at + lane * 2],
                targets[1].rgba[at + lane * 2 + 1],
            ])
        })
    };
    for y in 0..2 {
        assert_eq!(halves(0, y), [0, 0x3c00, 0, 0x3c00], "f11 painted {y}");
        assert_eq!(
            halves(4, y),
            [0x3a00, 0x3800, 0x3400, 0x3c00],
            "f11 seeded {y}"
        );
    }
    // Multisampled: the CPU seed answers whole, as
    // before, materialisation and all.
    let mut msaa = paint_left(2);
    {
        let target = msaa.target.as_mut().expect("target");
        target.height = 2;
        target.multisample = 2;
        target.msaa_downscale = true;
    }
    let (targets, counters) = run(&[scene(vec![draw([1.0, 0.0, 0.0, 1.0])]), msaa]);
    assert!(
        counters.0 >= 1 && counters.1 >= 1 && counters.3 == 1,
        "msaa keeps the CPU seed: {counters:?}"
    );
    for y in 0..2 {
        for x in 0..8 {
            let expected = if x < 4 { green } else { red };
            assert_eq!(texel(&targets[1].rgba, x, y), expected, "msaa {x},{y}");
        }
    }
}

/// A composite overlay whose later writer is packed,
/// permuted, single-channel or packed-float encodes
/// that writer's guest bytes on the GPU into the
/// scratch byte space, in pass order over the identity
/// writer beneath it: exact pixels through a sample
/// and through an overlap seed, with no materialisation
/// or CPU reconstruction. A NaN-capable float writer
/// encodes from its raw half bits, so a NaN's sign
/// and payload land whole.
#[test]
fn composite_packed_overlay_encodes_on_gpu() {
    // One thread a scratch word for one- and two-byte
    // texels, a thread a texel wider, partial groups
    // at a row's end included.
    assert_eq!(guest_encode_dispatch(720, 408, 2), (6, 408));
    assert_eq!(guest_encode_dispatch(8, 4, 1), (1, 4));
    assert_eq!(guest_encode_dispatch(3, 4, 2), (1, 4));
    assert_eq!(guest_encode_dispatch(6, 4, 1), (1, 4));
    assert_eq!(guest_encode_dispatch(8, 4, 3), (1, 4));
    assert_eq!(guest_encode_dispatch(8, 4, 4), (1, 4));
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let writer = |colour: [f32; 4], width: u32, stride_px: u32, format: u32| {
        let mut pass = scene(vec![draw(colour)]);
        let target = pass.target.as_mut().expect("target");
        target.width = width;
        target.stride_px = stride_px;
        target.format = format;
        pass
    };
    let reader = || {
        let mut bound = textured_draw(2, 0.0, 1.0);
        let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x1000;
        tex.width = 8;
        tex.height = 1;
        tex.base_format = 0x0c;
        tex.row_bytes = 32;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready(vec![0; 8 * 4]);
        let mut pass = scene(vec![bound]);
        pass.target.as_mut().expect("target").data_addr = 0x3000;
        pass
    };
    let run = |chain: &[RenderScene]| {
        let mut renderer = GxmSceneRenderer::new(&device);
        let targets = chain_drawn(
            renderer
                .draw_chain(&device, chain, [0.0, 0.0, 0.0, 1.0], 32)
                .expect("composite chain"),
        );
        let timing = &renderer.chain_timing;
        (
            targets,
            (
                timing.materialisations,
                timing.mat_seed,
                timing.cpu_distinct,
                timing.overlay_seeds,
                timing.byte_conversions,
                timing.encode_parts,
            ),
        )
    };
    let red = [255, 0, 0, 255];
    let identity = writer([1.0, 0.0, 0.0, 1.0], 8, 8, 0);
    // Packed U5U6U5 blue at width 4, stride 8: its
    // tight rows land at byte offsets 0, 16, 32, 48 in
    // the identity byte space, each eight bytes of
    // [0x00, 0xf8] texels over the red beneath.
    let packed = writer([0.0, 0.0, 1.0, 1.0], 4, 8, 0x3000_0000);
    let (targets, counters) = run(&[identity.clone(), packed.clone(), reader()]);
    assert_eq!(counters.0, 0, "packed composite materialised: {counters:?}");
    assert_eq!(counters.2, 0, "packed composite reconstructed: {counters:?}");
    assert!(counters.4 >= 1, "packed composite byte conversion: {counters:?}");
    assert_eq!(counters.5, 1, "packed composite encode parts: {counters:?}");
    for y in 0..4 {
        for x in 0..8 {
            let expected = if x % 4 < 2 { [0, 248, 0, 248] } else { red };
            assert_eq!(texel(&targets[2].rgba, x, y), expected, "packed {x},{y}");
        }
    }
    // The same composite as an overlap seed: the final
    // pass paints its left half green over the seeded
    // composite, whose right half keeps the packed
    // writer's bytes and the red past them.
    let mut green_draw = draw([0.0, 1.0, 0.0, 1.0]);
    green_draw.region_clip = RegionClip {
        mode: RegionClip::INSIDE,
        rect: [0, 0, 3, 3],
    };
    let (targets, counters) = run(&[identity.clone(), packed, scene(vec![green_draw])]);
    assert_eq!(counters.0, 0, "packed seed materialised: {counters:?}");
    assert_eq!(counters.1, 0, "packed seed fence: {counters:?}");
    assert_eq!(counters.3, 2, "packed seed count: {counters:?}");
    assert_eq!(counters.5, 1, "packed seed encode parts: {counters:?}");
    for y in 0..4 {
        for x in 0..8 {
            let expected = if x < 4 {
                [0, 255, 0, 255]
            } else if x < 6 && y < 2 {
                [0, 248, 0, 248]
            } else {
                red
            };
            assert_eq!(texel(&targets[2].rgba, x, y), expected, "packed seed {x},{y}");
        }
    }
    // Permuted four-lane, packed-float and
    // single-channel writers at stride 8: each tight
    // row overwrites the descriptor row's first half.
    for (label, pass, first) in [
        (
            "permuted",
            writer([0.25, 0.5, 0.75, 1.0], 4, 8, 0x0010_0000),
            [191, 128, 64, 255],
        ),
        (
            "packed-float",
            writer([0.75, 0.5, 0.25, 0.25], 4, 8, 0x2100_0000),
            [0xa0, 0x03, 0x1c, 0x68],
        ),
    ] {
        let (targets, counters) = run(&[identity.clone(), pass, reader()]);
        assert_eq!(counters.0, 0, "{label} composite materialised: {counters:?}");
        assert_eq!(counters.2, 0, "{label} composite reconstructed: {counters:?}");
        assert_eq!(counters.5, 1, "{label} composite encode parts: {counters:?}");
        for y in 0..4 {
            for x in 0..8 {
                let expected = if x < 4 { first } else { red };
                assert_eq!(texel(&targets[2].rgba, x, y), expected, "{label} {x},{y}");
            }
        }
    }
    // Single-channel U8 at width 8, stride 8: its 32
    // guest bytes cover the descriptor's first row
    // whole and nothing past it.
    let single = writer([0.5, 0.0, 0.0, 1.0], 8, 8, 0x8080_0000);
    let (targets, counters) = run(&[identity.clone(), single, reader()]);
    assert_eq!(counters.0, 0, "single composite materialised: {counters:?}");
    assert_eq!(counters.2, 0, "single composite reconstructed: {counters:?}");
    assert_eq!(counters.5, 1, "single composite encode parts: {counters:?}");
    for y in 0..4 {
        for x in 0..8 {
            let expected = [128, 128, 128, 128];
            assert_eq!(texel(&targets[2].rgba, x, y), expected, "single {x},{y}");
        }
    }
    // An sRGB packed writer encodes from its UNORM
    // view: grey 0.5 stored as the sRGB byte 188
    // quantises to 23, where the decoded 128 the sRGB
    // view would spell quantises to 16.
    let mut srgb_packed = writer([0.5, 0.0, 0.0, 1.0], 4, 8, 0x3000_0000);
    srgb_packed.target.as_mut().expect("target").gamma = true;
    let (targets, counters) = run(&[identity.clone(), srgb_packed, reader()]);
    assert_eq!(counters.0, 0, "srgb composite materialised: {counters:?}");
    assert_eq!(counters.5, 1, "srgb composite encode parts: {counters:?}");
    for y in 0..4 {
        for x in 0..8 {
            let expected = if x % 4 < 2 { [23, 0, 23, 0] } else { red };
            assert_eq!(texel(&targets[2].rgba, x, y), expected, "srgb {x},{y}");
        }
    }
    // Odd widths end a group partway: a packed writer
    // three texels wide and a single-channel writer
    // six wide write only their own bytes, the red
    // beneath keeping the rest of each word.
    let odd_packed = writer([0.0, 0.0, 1.0, 1.0], 3, 8, 0x3000_0000);
    let (targets, counters) = run(&[identity.clone(), odd_packed, reader()]);
    assert_eq!(counters.0, 0, "odd packed materialised: {counters:?}");
    assert_eq!(counters.5, 1, "odd packed encode parts: {counters:?}");
    for y in 0..4 {
        for x in 0..8 {
            let expected = match x % 4 {
                0 => [0, 248, 0, 248],
                1 => [0, 248, 0, 255],
                _ => red,
            };
            assert_eq!(texel(&targets[2].rgba, x, y), expected, "odd packed {x},{y}");
        }
    }
    let odd_single = writer([0.5, 0.0, 0.0, 1.0], 6, 8, 0x8080_0000);
    let (targets, counters) = run(&[identity.clone(), odd_single, reader()]);
    assert_eq!(counters.0, 0, "odd single materialised: {counters:?}");
    assert_eq!(counters.5, 1, "odd single encode parts: {counters:?}");
    for y in 0..4 {
        for x in 0..8 {
            let expected = if x % 2 == 0 {
                [128, 128, 128, 128]
            } else {
                [128, 128, 0, 255]
            };
            assert_eq!(texel(&targets[2].rgba, x, y), expected, "odd single {x},{y}");
        }
    }
    // NaN-capable float writers encode from their raw
    // half bits: F16 and F16F16 carry the halves whole,
    // F32 widens the red half as the CPU encode widens
    // it, a NaN landing on the CPU's canonical spelling
    // with its sign. The writers land in an earlier
    // chain, so the reader chain's counters name the
    // composite alone: seeding the float writer's own
    // pass is the target-side spelling, judged apart.
    let run_reader = |under: RenderScene, pass: RenderScene| {
        let mut renderer = GxmSceneRenderer::new(&device);
        chain_drawn(
            renderer
                .draw_chain(
                    &device,
                    &[under, pass],
                    [0.0, 0.0, 0.0, 1.0],
                    32,
                )
                .expect("writer chain"),
        );
        let before = (
            renderer.chain_timing.materialisations,
            renderer.chain_timing.cpu_distinct,
            renderer.chain_timing.encode_parts,
        );
        let targets = chain_drawn(
            renderer
                .draw_chain(&device, &[reader()], [0.0, 0.0, 0.0, 1.0], 32)
                .expect("reader chain"),
        );
        let timing = &renderer.chain_timing;
        (
            targets,
            (
                timing.materialisations - before.0,
                timing.cpu_distinct - before.1,
                timing.encode_parts - before.2,
            ),
        )
    };
    for (label, pass, first, drift) in [
        (
            "f16",
            writer([1.0, 0.0, 0.0, 1.0], 4, 8, 0xF000_0000),
            [0, 60, 0, 60],
            true,
        ),
        (
            "f16f16",
            writer([1.0, 1.0, 0.0, 1.0], 4, 8, 0x0080_0000),
            [0, 60, 0, 60],
            false,
        ),
        (
            "f32",
            writer([1.0, 0.0, 0.0, 1.0], 4, 8, 0x1080_0000),
            [0, 0, 128, 63],
            false,
        ),
    ] {
        let (targets, counters) = run_reader(identity.clone(), pass);
        assert_eq!(counters.0, 0, "{label} composite materialised: {counters:?}");
        assert_eq!(counters.1, 0, "{label} composite reconstructed: {counters:?}");
        assert_eq!(counters.2, 1, "{label} composite encode parts: {counters:?}");
        for y in 0..4 {
            for x in 0..8 {
                let covered = if drift { x % 4 < 2 } else { x < 4 };
                let expected = if covered { first } else { red };
                assert_eq!(texel(&targets[0].rgba, x, y), expected, "{label} {x},{y}");
            }
        }
    }
    // A NaN half seeded from guest bytes keeps its
    // sign and payload whole through the raw encode:
    // the identity bytes [1, 126, 0, 255] spell the
    // half 0x7e01, which the CPU seed lands in the
    // F16 attachment and the encode copies back byte
    // for byte, where a float load and repack could
    // canonicalise it. The F16F16 writer over the
    // same bytes carries both halves whole, the NaN
    // payload and the -inf 0xff00 beside it. The F32
    // writer widens its seeded red half in integer
    // arithmetic: -inf widens signed, and the
    // smallest subnormal half 0x0001 and the negative
    // subnormal 0x83ff widen normalised, each landing
    // back on the guest word it seeded from. A NaN
    // half itself cannot be seeded here: the CPU
    // seed's f32-to-half conversion saturates a NaN
    // guest word to signed infinity, so the f32-nan
    // case lands -inf, and the widening's NaN branch
    // - the CPU encode's signed canonical spelling -
    // is for a NaN half a shader leaves in the
    // attachment, which this harness's output pack
    // clamps to zero. In
    // every case x0 is the painted texel, x1..x3 the
    // seeded encode, and x4..x7 the identity bytes
    // past the writer (the F16 row repeats, its
    // pitch covering the row twice).
    for (label, under, format, row) in [
        (
            "f16-nan",
            [1, 126, 0, 255],
            0xF000_0000,
            [
                [0, 60, 0, 255],
                [1, 126, 0, 255],
                [1, 126, 0, 255],
                [1, 126, 0, 255],
                [0, 60, 0, 255],
                [1, 126, 0, 255],
                [1, 126, 0, 255],
                [1, 126, 0, 255],
            ],
        ),
        (
            "f16f16-nan",
            [1, 126, 0, 255],
            0x0080_0000,
            [
                [0, 60, 0, 0],
                [1, 126, 0, 255],
                [1, 126, 0, 255],
                [1, 126, 0, 255],
                [1, 126, 0, 255],
                [1, 126, 0, 255],
                [1, 126, 0, 255],
                [1, 126, 0, 255],
            ],
        ),
        (
            "f32-nan",
            [1, 0, 192, 255],
            0x1080_0000,
            [
                [0, 0, 128, 63],
                [0, 0, 128, 255],
                [0, 0, 128, 255],
                [0, 0, 128, 255],
                [1, 0, 192, 255],
                [1, 0, 192, 255],
                [1, 0, 192, 255],
                [1, 0, 192, 255],
            ],
        ),
        (
            "f32-inf",
            [0, 0, 128, 255],
            0x1080_0000,
            [
                [0, 0, 128, 63],
                [0, 0, 128, 255],
                [0, 0, 128, 255],
                [0, 0, 128, 255],
                [0, 0, 128, 255],
                [0, 0, 128, 255],
                [0, 0, 128, 255],
                [0, 0, 128, 255],
            ],
        ),
        (
            "f32-subnormal",
            [0, 0, 128, 51],
            0x1080_0000,
            [
                [0, 0, 128, 63],
                [0, 0, 128, 51],
                [0, 0, 128, 51],
                [0, 0, 128, 51],
                [0, 0, 128, 51],
                [0, 0, 128, 51],
                [0, 0, 128, 51],
                [0, 0, 128, 51],
            ],
        ),
        (
            "f32-subnormal-neg",
            [0, 192, 127, 184],
            0x1080_0000,
            [
                [0, 0, 128, 63],
                [0, 192, 127, 184],
                [0, 192, 127, 184],
                [0, 192, 127, 184],
                [0, 192, 127, 184],
                [0, 192, 127, 184],
                [0, 192, 127, 184],
                [0, 192, 127, 184],
            ],
        ),
    ] {
        let under: [u8; 4] = under;
        let under = writer(
            [
                f32::from(under[0]) / 255.0,
                f32::from(under[1]) / 255.0,
                f32::from(under[2]) / 255.0,
                f32::from(under[3]) / 255.0,
            ],
            8,
            8,
            0,
        );
        let mut pass = writer([1.0, 0.0, 0.0, 1.0], 4, 8, format);
        pass.draws[0].region_clip = RegionClip {
            mode: RegionClip::INSIDE,
            rect: [0, 0, 0, 3],
        };
        let (targets, counters) = run_reader(under, pass);
        assert_eq!(counters.0, 0, "{label} composite materialised: {counters:?}");
        assert_eq!(counters.1, 0, "{label} composite reconstructed: {counters:?}");
        assert_eq!(counters.2, 1, "{label} composite encode parts: {counters:?}");
        for y in 0..4 {
            for x in 0..8 {
                assert_eq!(texel(&targets[0].rgba, x, y), row[x], "{label} {x},{y}");
            }
        }
    }
}

/// A phone-shaped composite seed: a 720x408 identity
/// surface and a 360x408 writer of `format` over it
/// seeding the identity target again, so the CPU
/// seed's fences, reconstruction and upload price
/// against the GPU encode on the same workload.
fn bench_composite_seed_chain(label: &str, format: u32) {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else {
        return;
    };
    let mut renderer = GxmSceneRenderer::new(&device);
    let mut quad = draw([0.5, 0.25, 0.0, 1.0]);
    quad.viewport = [360.0, 204.0, 2.0, -2.0, 0.5, 0.5];
    quad.gxp.as_mut().expect("gxp").viewport = quad.viewport;
    let pass = |width: u32, stride_px: u32, format: u32, tiny: bool| {
        let mut draw = quad.clone();
        if tiny {
            draw.region_clip = RegionClip {
                mode: RegionClip::INSIDE,
                rect: [0, 0, 0, 0],
            };
        }
        let mut scene = scene(vec![draw]);
        let target = scene.target.as_mut().expect("target");
        target.data_addr = 0x10_0000;
        target.width = width;
        target.height = 408;
        target.stride_px = stride_px;
        target.format = format;
        scene
    };
    let chain = [
        pass(720, 720, 0, false),
        pass(360, 720, format, false),
        pass(720, 720, 0, true),
    ];
    let rounds = 30;
    let mut started = std::time::Instant::now();
    for round in 0..rounds + 3 {
        match renderer
            .draw_chain(&device, &chain, [0.0, 0.0, 1.0, 1.0], 32)
            .expect("bench chain")
        {
            GxmChainOutcome::Drawn(_) => {}
            GxmChainOutcome::Ineligible(reason) => {
                panic!("bench chain refused: {}", reason.as_str())
            }
        }
        if round == 2 {
            started = std::time::Instant::now();
        }
    }
    let timing = &renderer.chain_timing;
    eprintln!(
        "bench_composite_{label}_seed_chain: {} rounds in {:.1}ms ({:.2}ms/chain), \
         materialisations {}, mat_seed {}, cpu_distinct {}, overlay_seeds {}, encode_parts {}",
        rounds,
        started.elapsed().as_secs_f64() * 1000.0,
        started.elapsed().as_secs_f64() * 1000.0 / rounds as f64,
        timing.materialisations,
        timing.mat_seed,
        timing.cpu_distinct,
        timing.overlay_seeds,
        timing.encode_parts
    );
}

#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_composite_packed_seed_chain() {
    bench_composite_seed_chain("packed", 0x3000_0000);
}

#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_composite_f16_seed_chain() {
    bench_composite_seed_chain("f16", 0xF000_0000);
}

#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_composite_s16_seed_chain() {
    bench_composite_seed_chain("s16", 0x2080_0000);
}

/// The GPU seed judgement: one touching surface
/// converts, a composite decodes with its packed
/// writers encoded into the scratch, and every shape
/// it cannot spell whole - multisample, raw64, a
/// CPU-only surface, a
/// device without the support - leaves the CPU seed
/// to answer, never a refusal of its own.
#[test]
fn gpu_seed_judgement_falls_back_whole() {
    let _knob = knob_read_lock();
    let target = |width: u32, height: u32, format: u32| RttTarget {
        data_addr: 0x1000,
        width,
        height,
        format,
        gamma: false,
        msaa_downscale: false,
        multisample: 0,
        stride_px: width,
    };
    let slot = |width: u32, height: u32, stride_px: u32, format: u32| {
        let mut slot = LiveColour::new(TargetSurface {
            addr: 0x1000,
            width,
            height,
            stride_px,
            format,
            gamma: false,
        });
        slot.gpu = Some(null_colour(width, height).reference(format));
        slot
    };
    let support = ConvertSupport {
        shader: true,
        float_shader: true,
        byte: true,
        byte_lane: true,
        byte_word_snorm: true,
        byte_word_float: true,
        byte_float32: true,
        byte_decode: true,
        byte_decode_range: u64::MAX,
        byte_encode: true,
        byte_encode_raw: true,
        raw_seed: true,
        mip_unorm: true,
        mip_srgb: true,
        mip_half: true,
    };
    let judge = |target: &RttTarget, live: &[LiveColour], support: ConvertSupport| {
        gpu_seed(target, live, support, &mut |_| true, &mut |_| true, &mut |_| true)
    };
    // One touching surface converts; an identity
    // composite decodes.
    let smaller = target(4, 2, 0);
    assert!(matches!(
        judge(&smaller, &[slot(8, 4, 8, 0)], support),
        Some(SeedPlan::Convert { .. })
    ));
    let whole = target(8, 4, 0);
    assert!(matches!(
        judge(&whole, &[slot(8, 4, 8, 0), slot(4, 4, 4, 0)], support),
        Some(SeedPlan::Decode { .. })
    ));
    // A packed writer in the composite encodes its
    // guest bytes into the scratch beside the identity
    // writer's copy; without the encode support, or a
    // pipeline the probe cannot build, the CPU seed
    // answers whole.
    let packed = [slot(8, 4, 8, 0), slot(4, 4, 8, 0x3000_0000)];
    assert!(matches!(
        judge(&whole, &packed, support),
        Some(SeedPlan::Decode { copies, .. })
            if copies.iter().filter(|copy| copy.encode.is_some()).count() == 1
    ));
    let mut no_encode = support;
    no_encode.byte_encode = false;
    assert!(judge(&whole, &packed, no_encode).is_none());
    assert!(gpu_seed(
        &whole,
        &packed,
        support,
        &mut |_| true,
        &mut |_| true,
        &mut |_| false,
    )
    .is_none());
    // A NaN-capable float writer in the composite
    // encodes from its raw halves beside the identity
    // copy; without the raw support, or the integer
    // view it reads, the CPU seed answers whole.
    let mut half = slot(4, 4, 8, 0xF000_0000);
    half.gpu.as_mut().expect("gpu").sample_views[1] =
        <vk::ImageView as ash::vk::Handle>::from_raw(1);
    let nan_writer = [slot(8, 4, 8, 0), half];
    assert!(matches!(
        judge(&whole, &nan_writer, support),
        Some(SeedPlan::Decode { copies, .. })
            if copies.iter().filter(|copy| {
                copy.encode.is_some_and(|spec| spec.raw_halves)
            }).count() == 1
    ));
    let mut no_raw = support;
    no_raw.byte_encode_raw = false;
    assert!(judge(&whole, &nan_writer, no_raw).is_none());
    assert!(judge(
        &whole,
        &[slot(8, 4, 8, 0), slot(4, 4, 8, 0xF000_0000)],
        support
    )
    .is_none());
    // Multisampled and raw64 targets keep the CPU seed.
    let mut msaa = smaller;
    msaa.multisample = 2;
    msaa.msaa_downscale = true;
    assert!(judge(&msaa, &[slot(8, 4, 8, 0)], support).is_none());
    let raw = target(4, 2, 0x0100_0000);
    assert!(judge(&raw, &[slot(8, 4, 8, 0x0100_0000)], support).is_none());
    // A signed-wide descriptor over a byte attachment
    // seeds through the byte decode, single surface
    // and identity composite alike: its byte decode
    // spells the CPU seed's bytes exact, where the
    // half-texel decode a sampled wide descriptor
    // spells would not land in a byte attachment. The
    // conversion arm never spells it, so the decode
    // composite answers even one touching surface.
    for format in [0xE080_0000, 0x2080_0000, 0x9080_0000, 0xC080_0000, 0x3080_0000, 0xA080_0000] {
        assert!(
            matches!(
                judge(&target(4, 2, format), &[slot(8, 4, 8, format)], support),
                Some(SeedPlan::Decode { spec, .. }) if spec.byte_texels
            ),
            "signed-wide single {format:#x} seeds byte texels"
        );
        assert!(
            matches!(
                judge(
                    &target(8, 4, format),
                    &[slot(8, 4, 8, 0), slot(4, 4, 4, 0)],
                    support
                ),
                Some(SeedPlan::Decode { spec, .. }) if spec.byte_texels
            ),
            "signed-wide composite {format:#x} seeds byte texels"
        );
    }
    // S5S5U6 seeds with the signed spellings above:
    // its signed lanes decode by their tabled CPU
    // bytes, ties included. A device without the
    // byte decode, or an encode pipeline the probe
    // cannot build for the S16 writer, likewise leaves
    // the CPU seed whole.
    let mut no_decode = support;
    no_decode.byte_decode = false;
    assert!(judge(
        &target(4, 2, 0x2080_0000),
        &[slot(8, 4, 8, 0x2080_0000)],
        no_decode
    )
    .is_none());
    assert!(gpu_seed(
        &target(4, 2, 0x2080_0000),
        &[slot(8, 4, 8, 0x2080_0000)],
        support,
        &mut |_| true,
        &mut |_| true,
        &mut |_| false,
    )
    .is_none());
    // A float descriptor whose guest texels can spell
    // a NaN - F16, F16F16, F32 - seeds through the
    // raw-half decode, single surface and composite
    // alike: the CPU seed carries the NaN's sign and
    // payload spelling, a fragment store of the same
    // NaN canonicalises it, so the conversion arm
    // never spells it. A device without the raw
    // spelling keeps the CPU seed whole.
    for format in [0xF000_0000, 0x0080_0000, 0x1080_0000] {
        // The writer encodes from its raw halves, so
        // its slot carries the integer view.
        let mut writer = slot(8, 4, 8, format);
        writer.gpu.as_mut().expect("gpu").sample_views[1] =
            <vk::ImageView as ash::vk::Handle>::from_raw(1);
        let mut no_raw_seed = support;
        no_raw_seed.raw_seed = false;
        assert!(
            judge(&target(4, 2, format), std::slice::from_ref(&writer), no_raw_seed).is_none(),
            "nan-capable float {format:#x} without raw support keeps the CPU seed"
        );
        assert!(
            matches!(
                judge(&target(4, 2, format), &[writer], support),
                Some(SeedPlan::Decode { spec, .. }) if spec.raw_texels
            ),
            "nan-capable float single {format:#x} seeds raw texels"
        );
        assert!(
            matches!(
                judge(
                    &target(8, 4, format),
                    &[slot(8, 4, 8, 0), slot(4, 4, 4, 0)],
                    support
                ),
                Some(SeedPlan::Decode { spec, .. }) if spec.raw_texels
            ),
            "nan-capable float composite {format:#x} seeds raw texels"
        );
    }
    // A CPU-only surface and a device without the
    // support leave the CPU seed whole.
    let mut cpu_only = slot(8, 4, 8, 0);
    cpu_only.gpu = None;
    cpu_only.cpu = Some(vec![0; 128].into());
    assert!(judge(&smaller, &[cpu_only], support).is_none());
    assert!(judge(&smaller, &[slot(8, 4, 8, 0)], ConvertSupport::default()).is_none());
}

/// A signed-wide overlap seed over its byte
/// attachment seeds on the GPU through the byte
/// decode, single surface and composite alike: exact
/// pixels as the CPU decode spelled them, with no
/// materialisation, seed fence or reconstruction.
#[test]
fn overlap_seed_signed_wide_seeds_on_gpu() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let paint_left = |height: u32, format: u32| {
        let mut green_draw = draw([0.0, 1.0, 0.0, 1.0]);
        green_draw.region_clip = RegionClip {
            mode: RegionClip::INSIDE,
            rect: [0, 0, 3, height - 1],
        };
        let mut pass = scene(vec![green_draw]);
        let target = pass.target.as_mut().expect("target");
        target.height = height;
        target.format = format;
        pass
    };
    let writer = |colour: [f32; 4], width: u32, format: u32| {
        let mut pass = scene(vec![draw(colour)]);
        let target = pass.target.as_mut().expect("target");
        target.width = width;
        target.stride_px = width;
        target.format = format;
        pass
    };
    let run = |chain: &[RenderScene]| {
        let mut renderer = GxmSceneRenderer::new(&device);
        let targets = chain_drawn(
            renderer
                .draw_chain(&device, chain, [0.0, 0.0, 0.0, 1.0], 16)
                .expect("seeded chain"),
        );
        let timing = &renderer.chain_timing;
        (
            targets,
            (
                timing.materialisations,
                timing.mat_seed,
                timing.cpu_distinct,
                timing.overlay_seeds,
            ),
        )
    };
    let green = [0, 255, 0, 255];
    let red = [255, 0, 0, 255];
    // S8S8S8S8 seeds its raw signed bytes whole; the
    // narrower signed formats seed the red lane's
    // signed value decoded back to the byte, and the
    // blue writer's zero red lane as black with the
    // fill alpha.
    for (label, format, composite_top, mid) in [
        ("s8s8s8s8", 0xE080_0000, [0, 0, 255, 255], [128, 64, 32, 255]),
        ("s16", 0x2080_0000, [0, 0, 0, 255], [128, 0, 0, 255]),
        ("s8", 0x9080_0000, [0, 0, 0, 255], [128, 0, 0, 255]),
        // S8S8 mid red lands a byte past its writer:
        // the signed byte 64 decodes to 129, as the CPU
        // seed's lane spelled it.
        ("s8s8", 0xC080_0000, [0, 0, 0, 255], [129, 64, 0, 255]),
        ("s16s16", 0x3080_0000, [0, 0, 0, 255], [128, 64, 0, 255]),
        // S5S5U6 mid lanes land the CPU decode's bytes:
        // the signed lanes -11 and -7 decode to 34 and
        // 68, the 6-bit lane 32 truncates to 129.
        ("s5s5u6", 0xA080_0000, [0, 0, 255, 255], [129, 68, 34, 255]),
    ] {
        let (targets, counters) = run(&[
            writer([1.0, 0.0, 0.0, 1.0], 8, format),
            paint_left(2, format),
        ]);
        assert_eq!(counters, (0, 0, 0, 1), "{label} single seed counters");
        for y in 0..2 {
            for x in 0..8 {
                let expected = if x < 4 { green } else { red };
                assert_eq!(
                    texel(&targets[1].rgba, x, y),
                    expected,
                    "{label} single {x},{y}"
                );
            }
        }
        // A mid-lane writer seeds the exact byte the
        // CPU decode of its signed guest lanes spells,
        // not the writer's own byte where they differ.
        let (targets, counters) = run(&[
            writer(
                [128.0 / 255.0, 64.0 / 255.0, 32.0 / 255.0, 1.0],
                8,
                format,
            ),
            paint_left(2, format),
        ]);
        assert_eq!(counters, (0, 0, 0, 1), "{label} mid seed counters");
        for y in 0..2 {
            for x in 4..8 {
                assert_eq!(
                    texel(&targets[1].rgba, x, y),
                    mid,
                    "{label} mid {x},{y}"
                );
            }
        }
        let (targets, counters) = run(&[
            writer([1.0, 0.0, 0.0, 1.0], 8, format),
            writer([0.0, 0.0, 1.0, 1.0], 4, format),
            paint_left(4, format),
        ]);
        // Two GPU seeds and no materialisation: the
        // second writer seeds from the first surface
        // and the composite seed decodes both writers'
        // guest bytes where they rest.
        assert_eq!(counters, (0, 0, 0, 2), "{label} composite seed counters");
        for y in 0..4 {
            for x in 0..8 {
                let expected = if x < 4 {
                    green
                } else if y < 2 {
                    composite_top
                } else {
                    red
                };
                assert_eq!(
                    texel(&targets[2].rgba, x, y),
                    expected,
                    "{label} composite {x},{y}"
                );
            }
        }
    }
}

/// A NaN-capable float overlap seed seeds on the GPU
/// through the raw-half decode, single surface: the
/// seeded NaN half keeps its sign and payload whole,
/// where a fragment store of the float lane would
/// canonicalise it, and no materialisation, seed fence
/// or reconstruction is paid. The reader chain then
/// encodes the seeded surface back to the guest bytes
/// it seeded from, byte for byte.
#[test]
fn overlap_seed_nan_float_seeds_on_gpu() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let writer = |colour: [f32; 4], width: u32, stride_px: u32, format: u32| {
        let mut pass = scene(vec![draw(colour)]);
        let target = pass.target.as_mut().expect("target");
        target.width = width;
        target.stride_px = stride_px;
        target.format = format;
        pass
    };
    let reader = || {
        let mut bound = textured_draw(2, 0.0, 1.0);
        let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x1000;
        tex.width = 8;
        tex.height = 1;
        tex.base_format = 0x0c;
        tex.row_bytes = 32;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready(vec![0; 8 * 4]);
        let mut pass = scene(vec![bound]);
        pass.target.as_mut().expect("target").data_addr = 0x3000;
        pass
    };
    for (label, under, format, row) in [
        (
            "f16-nan",
            [1, 126, 0, 255],
            0xF000_0000,
            [
                [0, 60, 0, 255],
                [1, 126, 0, 255],
                [1, 126, 0, 255],
                [1, 126, 0, 255],
                [0, 60, 0, 255],
                [1, 126, 0, 255],
                [1, 126, 0, 255],
                [1, 126, 0, 255],
            ],
        ),
        (
            "f16f16-nan",
            [1, 126, 0, 255],
            0x0080_0000,
            [
                [0, 60, 0, 0],
                [1, 126, 0, 255],
                [1, 126, 0, 255],
                [1, 126, 0, 255],
                [1, 126, 0, 255],
                [1, 126, 0, 255],
                [1, 126, 0, 255],
                [1, 126, 0, 255],
            ],
        ),
        // The F32 seed spells the CPU seed's
        // f32-to-half conversion whole: a NaN guest
        // word saturates to signed infinity, the
        // smallest subnormal word rounds to the
        // smallest subnormal half and widens back.
        (
            "f32-nan",
            [1, 0, 192, 255],
            0x1080_0000,
            [
                [0, 0, 128, 63],
                [0, 0, 128, 255],
                [0, 0, 128, 255],
                [0, 0, 128, 255],
                [1, 0, 192, 255],
                [1, 0, 192, 255],
                [1, 0, 192, 255],
                [1, 0, 192, 255],
            ],
        ),
        (
            "f32-subnormal",
            [0, 0, 128, 51],
            0x1080_0000,
            [
                [0, 0, 128, 63],
                [0, 0, 128, 51],
                [0, 0, 128, 51],
                [0, 0, 128, 51],
                [0, 0, 128, 51],
                [0, 0, 128, 51],
                [0, 0, 128, 51],
                [0, 0, 128, 51],
            ],
        ),
    ] {
        let under: [u8; 4] = under;
        let under = writer(
            [
                f32::from(under[0]) / 255.0,
                f32::from(under[1]) / 255.0,
                f32::from(under[2]) / 255.0,
                f32::from(under[3]) / 255.0,
            ],
            8,
            8,
            0,
        );
        let mut pass = writer([1.0, 0.0, 0.0, 1.0], 4, 8, format);
        pass.draws[0].region_clip = RegionClip {
            mode: RegionClip::INSIDE,
            rect: [0, 0, 0, 3],
        };
        let mut renderer = GxmSceneRenderer::new(&device);
        chain_drawn(
            renderer
                .draw_chain(&device, &[under, pass], [0.0, 0.0, 0.0, 1.0], 32)
                .expect("seeded chain"),
        );
        let timing = &renderer.chain_timing;
        assert_eq!(
            (
                timing.materialisations,
                timing.mat_seed,
                timing.cpu_distinct,
                timing.overlay_seeds
            ),
            (0, 0, 0, 1),
            "{label} seed counters"
        );
        let targets = chain_drawn(
            renderer
                .draw_chain(&device, &[reader()], [0.0, 0.0, 0.0, 1.0], 32)
                .expect("reader chain"),
        );
        for y in 0..4 {
            for x in 0..8 {
                assert_eq!(texel(&targets[0].rgba, x, y), row[x], "{label} {x},{y}");
            }
        }
    }
}


/// The scratch a fill clears is a whole number of
/// words: `vkCmdFillBuffer` takes a size multiple of
/// four, so both scratch spellings - the byte
/// conversion's and the GPU seed decode's - round
/// their byte space up, descriptor-dominant and
/// copy-dominant alike, and the buffer the pool sizes
/// from the same number holds the rounded fill.
/// Scratch parts sharing a word race even where their
/// bytes are disjoint: an encode rewrites its word
/// whole by atomic read-modify-write, so a copy in the
/// word's other bytes must paint in pass order with
/// it. Parts in disjoint words commute.
#[test]
fn scratch_parts_sharing_a_word_race() {
    assert!(scratch_spans_race((0, 3), (3, 6)));
    assert!(scratch_spans_race((3, 6), (0, 3)));
    assert!(scratch_spans_race((2, 6), (6, 8)));
    assert!(!scratch_spans_race((0, 3), (4, 8)));
    assert!(!scratch_spans_race((0, 4), (4, 8)));
}

#[test]
fn scratch_fill_size_is_whole_words() {
    let copy = |shift: u64| ByteCopy {
        source: null_colour(3, 1).reference(0),
        guest_bpp: 1,
        pitch_px: 3,
        rows: 1,
        shift,
        encode: None,
    };
    let byte = |decode: Option<PlannedGuestDecode>| ColourSamplePlan::Byte {
        copies: vec![copy(0)],
        row_bytes: 3,
        components: 0,
        offset: 0,
        texel_bytes: 1,
        patch: Vec::new(),
        decode,
        encodes: vec![None],
    };
    // Three tight bytes, no decode word: one word.
    assert_eq!(byte(None).scratch_bytes(3, 1), 4);
    // A decode reads the word its last byte names:
    // three bytes plus the word's tail, two words.
    assert_eq!(
        byte(Some(PlannedGuestDecode {
            spec: GuestDecodeSpec {
                base_format: 0,
                selector: 0,
                float_texels: false,
                byte_texels: false,
                raw_texels: false,
            },
            pipeline: 0,
        }))
        .scratch_bytes(3, 1),
        8
    );
    // A copy landing past the descriptor's space at an
    // unaligned end rounds the same way.
    let shifted = ColourSamplePlan::Byte {
        copies: vec![copy(2)],
        row_bytes: 1,
        components: 0,
        offset: 0,
        texel_bytes: 1,
        patch: Vec::new(),
        decode: None,
        encodes: vec![None],
    };
    assert_eq!(shifted.scratch_bytes(1, 1), 8);
    // The seed decode's spelling: fifteen bytes of
    // descriptor space and its decode word, four words.
    let seed = SeedPlan::Decode {
        copies: vec![copy(0)],
        row_bytes: 5,
        offset: 1,
        texel_bytes: 2,
        spec: GuestDecodeSpec {
            base_format: 0,
            selector: 0,
            float_texels: false,
            byte_texels: false,
            raw_texels: false,
        },
    };
    assert_eq!(seed.scratch_bytes(3, 2), 16);
    assert_eq!(seed.scratch_bytes(3, 2) % 4, 0);
}

/// A phone-shaped overlap seed: a 720x408 surface
/// seeding alternating 720x204 and 720x408 passes over
/// it that draw nothing, so the CPU seed's fence,
/// reconstruction and upload price against the GPU
/// seed on the same workload.
fn bench_overlap_seed_chain_format(label: &str, format: u32) {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else {
        return;
    };
    let mut renderer = GxmSceneRenderer::new(&device);
    let mut quad = draw([0.5, 0.25, 0.0, 1.0]);
    quad.viewport = [360.0, 204.0, 2.0, -2.0, 0.5, 0.5];
    quad.gxp.as_mut().expect("gxp").viewport = quad.viewport;
    let mut writer = scene(vec![quad.clone()]);
    {
        let target = writer.target.as_mut().expect("target");
        target.data_addr = 0x10_0000;
        target.width = 720;
        target.height = 408;
        target.stride_px = 720;
    }
    let mut chain = vec![writer];
    for height in [204, 408, 204, 408, 204, 408, 204] {
        let mut tiny = quad.clone();
        tiny.region_clip = RegionClip {
            mode: RegionClip::INSIDE,
            rect: [0, 0, 0, 0],
        };
        let mut seeded = scene(vec![tiny]);
        let target = seeded.target.as_mut().expect("target");
        target.data_addr = 0x10_0000;
        target.width = 720;
        target.height = height;
        target.stride_px = 720;
        target.format = format;
        chain.push(seeded);
    }
    let rounds = 30;
    let mut started = std::time::Instant::now();
    for round in 0..rounds + 3 {
        match renderer
            .draw_chain(&device, &chain, [0.0, 0.0, 1.0, 1.0], 32)
            .expect("bench chain")
        {
            GxmChainOutcome::Drawn(_) => {}
            GxmChainOutcome::Ineligible(reason) => {
                panic!("bench chain refused: {}", reason.as_str())
            }
        }
        if round == 2 {
            started = std::time::Instant::now();
        }
    }
    let timing = &renderer.chain_timing;
    eprintln!(
        "bench_overlap_seed_{label}_chain: {} rounds in {:.1}ms ({:.2}ms/chain), \
         materialisations {}, mat_seed {}, cpu_distinct {}, overlay_seeds {}",
        rounds,
        started.elapsed().as_secs_f64() * 1000.0,
        started.elapsed().as_secs_f64() * 1000.0 / rounds as f64,
        timing.materialisations,
        timing.mat_seed,
        timing.cpu_distinct,
        timing.overlay_seeds
    );
}

#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_overlap_seed_chain() {
    bench_overlap_seed_chain_format("identity", 0);
}

#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_overlap_seed_f16_chain() {
    bench_overlap_seed_chain_format("f16", 0xF000_0000);
}

/// A far composite two surfaces cover between them -
/// top half one, bottom half the next, contained in
/// neither priced range and anchored at neither base -
/// binds the CPU overlay the shape approved, instead
/// of refusing the chain at substitution.
#[test]
fn far_composite_sample_binds_the_cpu_overlay() {
    let writer = |addr: u32, height: u32| {
        let mut pass = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
        let target = pass.target.as_mut().expect("target");
        target.data_addr = addr;
        target.width = 64;
        target.height = height;
        target.stride_px = 64;
        pass
    };
    // Top surface rows 0..48, bottom rows 48..80 in
    // byte space; the descriptor names rows 32..64.
    let top = writer(0x1_0000, 48);
    let bottom = writer(0x1_0000 + 48 * 256, 32);
    let mut bound = textured_draw(2, 0.0, 1.0);
    {
        let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x1_0000 + 32 * 256;
        tex.width = 64;
        tex.height = 32;
        tex.base_format = 0x0c;
        tex.row_bytes = 256;
        tex.rgba = Texels::ready(vec![0; 64 * 32 * 4]);
        tex.guest_bytes_unwritten = true;
    }
    let mut reader = scene(vec![bound]);
    reader.target.as_mut().expect("target").data_addr = 0x4_0000;
    assert_eq!(
        chain_verdict(&[top, bottom, reader.clone()]),
        Ok(()),
        "the composite is exact under the overlay"
    );
    let slot = |addr: u32, height: u32, colour: [u8; 4]| {
        let mut slot = LiveColour::new(TargetSurface {
            addr,
            width: 64,
            height,
            stride_px: 64,
            format: 0,
            gamma: false,
        });
        slot.standing = true;
        slot.cpu = Some(colour.repeat((64 * height) as usize).into());
        slot
    };
    let (scene_out, direct) = substitute_rendered(
        &reader,
        &mut [
            slot(0x1_0000, 48, [255, 0, 0, 255]),
            slot(0x1_0000 + 48 * 256, 32, [0, 255, 0, 255]),
        ],
        &mut RetainedTargets::new(),
        &|_| panic!("composite bytes are already on the CPU"),
        &mut |_| false,
        ConvertSupport::default(),
        &[],
        &|_| Ok(None),
    )
    .expect("composite sample");
    assert!(
        direct
            .iter()
            .all(|held| matches!(held.bind, SampleBind::Earlier)),
        "the CPU overlay binds"
    );
    let tex = &scene_out.draws[0].gxp.as_ref().expect("gxp").textures[0].tex;
    for (row, texels) in tex.rgba.chunks_exact(64 * 4).enumerate() {
        let expected = if row < 16 {
            [255, 0, 0, 255]
        } else {
            [0, 255, 0, 255]
        };
        assert!(
            texels.chunks_exact(4).all(|texel| texel == expected),
            "row {row} is the {} surface's",
            if row < 16 { "top" } else { "bottom" }
        );
    }
}

/// A neighbour overlapping in pitch padding alone wrote
/// nothing the target reads: it neither supersedes the
/// exact image with a materialised seed nor demands
/// seedability where the retained start is correct. A
/// writer the exact surface composed over is held by
/// that image the same way. A required seed with no
/// image to materialise refuses instead of falling
/// back.
#[test]
fn padding_overlap_and_held_writers_owe_no_seed() {
    let target = |addr: u32, width: u32, height: u32, stride_px: u32| RttTarget {
        data_addr: addr,
        width,
        height,
        format: 0,
        gamma: false,
        msaa_downscale: false,
        multisample: 0,
        stride_px,
    };
    let surface = |addr: u32, width: u32, height: u32, stride_px: u32| TargetSurface {
        addr,
        width,
        height,
        stride_px,
        format: 0,
        gamma: false,
    };
    let slot = |surface: TargetSurface, cpu: Option<Vec<u8>>| {
        let mut slot = LiveColour::new(surface);
        slot.standing = true;
        slot.cpu = cpu.map(Into::into);
        slot
    };
    let no_materialise = |_: &[ColourRef]| -> Result<Vec<Arc<[u8]>>, VulkanError> {
        panic!("no seed is owed, so nothing materialises")
    };
    // The target's tight rows sit at pitch 64 with 32
    // bytes of padding; the neighbour's tight rows are
    // exactly that padding.
    let exact = target(0x1000, 8, 4, 16);
    let mut neighbour = slot(surface(0x1000 + 32, 8, 4, 16), None);
    neighbour.gpu = Some(null_colour(8, 4).reference(0));
    let seed = overlap_seed(
        &exact,
        &mut [slot(surface(0x1000, 8, 4, 16), None), neighbour],
        &no_materialise,
    )
    .expect("seed");
    assert!(
        matches!(seed, OverlapSeed::NotNeeded),
        "padding alone does not supersede the exact image: {seed:?}"
    );
    // No exact surface: the retained start answers, and
    // the shape does not demand a seed for padding.
    let mut neighbour_pass = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    neighbour_pass.target = Some(target(0x1000 + 32, 8, 4, 16));
    let mut pass = scene(vec![draw([0.0, 1.0, 0.0, 1.0])]);
    pass.target = Some(exact);
    assert_eq!(chain_verdict(&[neighbour_pass, pass]), Ok(()));
    let seed = overlap_seed(
        &exact,
        &mut [slot(surface(0x1000 + 32, 8, 4, 16), None)],
        &no_materialise,
    )
    .expect("seed");
    assert!(
        matches!(seed, OverlapSeed::NotNeeded),
        "padding alone owes no seed: {seed:?}"
    );
    // A tight writer before the exact surface is held
    // by the exact image it composed over.
    let flat = target(0x1000, 8, 4, 8);
    let seed = overlap_seed(
        &flat,
        &mut [
            slot(surface(0x1000, 4, 4, 4), None),
            slot(surface(0x1000, 8, 4, 8), None),
        ],
        &no_materialise,
    )
    .expect("seed");
    assert!(
        matches!(seed, OverlapSeed::NotNeeded),
        "the exact image holds the earlier writer: {seed:?}"
    );
    // A required seed whose writer holds no image
    // refuses: the cleared or retained fallback would
    // render bytes the writer replaced.
    let smaller = target(0x1000, 4, 2, 8);
    let seed = overlap_seed(
        &smaller,
        &mut [slot(surface(0x1000, 8, 4, 8), None)],
        &no_materialise,
    )
    .expect("seed");
    assert!(
        matches!(seed, OverlapSeed::Refused),
        "a required seed without an image refuses: {seed:?}"
    );
    // The seed descriptor's pitch is the guest pitch,
    // a stride under the width included.
    let descriptor = target_descriptor(&target(0x1000, 8, 4, 4)).expect("descriptor");
    assert_eq!(descriptor.row_bytes, 32);
}

/// The dry-run bounds its work in draws and bindings,
/// not scenes alone, and its sampler family carries
/// planning's label without judging a disabled
/// fragment program's units.
#[test]
fn dry_run_bounds_work_and_labels_samplers() {
    // Bindings: one draw binding past the cap names the
    // family once, counted to the cap.
    let mut bound = textured_draw(2, 0.0, 1.0);
    {
        let gxp = bound.gxp.as_mut().expect("gxp");
        let tex = gxp.textures[0].clone();
        gxp.textures = (0..40_000)
            .map(|unit| {
                let mut bound = tex.clone();
                bound.unit = (unit % 16) as u8;
                bound.tex.addr_mode_u = 99;
                bound
            })
            .collect::<Vec<_>>()
            .into();
    }
    let families = dry_run_refusals(&[scene(vec![bound])], &[false], 0);
    assert_eq!(families.len(), 1, "{families:?}");
    assert_eq!(families[0].0, IneligibleReason::SamplerState);
    assert!(families[0].2.contains("count 32768"), "{families:?}");
    // A vertex unit's modes carry the sampler state's
    // label, as planning spells it; a disabled fragment
    // program's units are not judged.
    let mut vertex_bound = textured_draw(2, 0.0, 1.0);
    {
        let gxp = vertex_bound.gxp.as_mut().expect("gxp");
        let mut tex = gxp.textures[0].clone();
        tex.tex.addr_mode_v = 99;
        gxp.vertex_textures = Arc::from([tex]);
        gxp.fragment_program_enabled = false;
        Arc::make_mut(&mut gxp.textures)[0].tex.addr_mode_u = 99;
    }
    let families = dry_run_refusals(&[scene(vec![vertex_bound])], &[false], 0);
    assert_eq!(families.len(), 1, "{families:?}");
    assert_eq!(families[0].0, IneligibleReason::SamplerState);
    assert!(families[0].2.contains("vertex true"), "{families:?}");
}

/// An empty or no-effective-draw pass leaves its surface
/// untouched, so the chain skips it where presenting the
/// last drawn pass is exact: intermediate passes, and
/// trailing passes naming that same surface or no surface
/// at all. A trailing pass naming a different surface, a
/// depth hand-off a skipped pass would have stored, an
/// unnamed pass that would have drawn, and a chain with
/// nothing drawn refuse whole by name instead.
#[test]
fn exact_empty_chain_passes_skip_and_inexact_ones_refuse() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    let red = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    let empty_same = scene(vec![]);
    let mut empty_unnamed = scene(vec![]);
    empty_unnamed.target.as_mut().expect("target").data_addr = 0;
    let mut no_effective_same = scene(vec![draw([0.0, 1.0, 0.0, 1.0])]);
    no_effective_same.draws[0]
        .gxp
        .as_mut()
        .expect("gxp")
        .index_count = 0;
    for chain in [
        vec![empty_same.clone(), red.clone()],
        vec![red.clone(), empty_same.clone()],
        vec![red.clone(), empty_same.clone(), empty_unnamed.clone()],
        vec![red.clone(), no_effective_same.clone()],
    ] {
        let targets = chain_drawn(
            renderer
                .draw_chain(&device, &chain, clear, 16)
                .expect("exact-skip chain"),
        );
        assert_eq!(targets.len(), 1, "only the drawn pass returns a target");
        assert_eq!(targets[0].data_addr, 0x1000);
        assert!(
            targets[0]
                .rgba
                .chunks_exact(4)
                .all(|texel| texel == [255, 0, 0, 255]),
            "the drawn picture stands whole: {:?}",
            &targets[0].rgba[..16]
        );
    }
    // The shape judgement itself skips the exact passes:
    // no binding or surface of theirs is judged.
    assert_eq!(
        chain_verdict(&[empty_same.clone(), red.clone(), no_effective_same.clone()]),
        Ok(())
    );
    let mut empty_other = scene(vec![]);
    empty_other.target.as_mut().expect("target").data_addr = 0x3000;
    let mut storing_skip = no_effective_same.clone();
    storing_skip.depth_addr = 0x9000;
    storing_skip.zls_control = 0x4;
    let mut unnamed_drawn = scene(vec![draw([0.0, 1.0, 0.0, 1.0])]);
    unnamed_drawn.target.as_mut().expect("target").data_addr = 0;
    for chain in [
        vec![red.clone(), empty_other],
        vec![red.clone(), storing_skip],
        vec![red.clone(), unnamed_drawn],
        vec![empty_same],
    ] {
        assert_eq!(
            renderer
                .draw_chain(&device, &chain, clear, 16)
                .expect("refused chain"),
            GxmChainOutcome::Ineligible(IneligibleReason::ChainShape),
            "inexact skip refuses whole"
        );
    }
}

/// A draw whose indices assemble no whole primitive - a
/// two-index triangle, a one-index line - rasterises
/// nothing on hardware, so planning skips it instead of
/// refusing the chain whole; a trailing partial primitive
/// past a whole one still draws the whole one.
#[test]
fn partial_primitive_draws_skip_instead_of_refusing() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    let red = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    let partial = |primitive: u32, index_count: u32| {
        let mut green = draw([0.0, 1.0, 0.0, 1.0]);
        let gxp = green.gxp.as_mut().expect("gxp");
        gxp.primitive = primitive;
        gxp.index_count = index_count;
        scene(vec![green])
    };
    for chain in [
        vec![red.clone(), partial(0, 2)],
        vec![red.clone(), partial(0x0400_0000, 1)],
    ] {
        let targets = chain_drawn(
            renderer
                .draw_chain(&device, &chain, clear, 16)
                .expect("partial-primitive chain"),
        );
        let last = targets.last().expect("targets");
        assert!(
            last.rgba
                .chunks_exact(4)
                .all(|texel| texel == [255, 0, 0, 255]),
            "the partial draw paints nothing: {:?}",
            &last.rgba[..16]
        );
    }
    // Four indices are one whole triangle and a trailing
    // partial: the whole one draws.
    let mut green = draw([0.0, 1.0, 0.0, 1.0]);
    {
        let gxp = green.gxp.as_mut().expect("gxp");
        gxp.indices = [0u32, 1, 2, 0]
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect::<Vec<_>>()
            .into();
        gxp.index_count = 4;
    }
    let mut green_scene = scene(vec![green]);
    green_scene.target.as_mut().expect("target").data_addr = 0x2000;
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[green_scene], clear, 16)
            .expect("whole-plus-partial chain"),
    );
    assert!(
        targets[0]
            .rgba
            .chunks_exact(4)
            .all(|texel| texel == [0, 255, 0, 255]),
        "the whole triangle draws: {:?}",
        &targets[0].rgba[..16]
    );
    // A partial-only pass is no effective draw, so the
    // guards a no-effective-draw pass answers to apply to
    // it whole: trailing on a different surface it leaves
    // that surface's old contents presented, and with a
    // depth FORCE_STORE skipping it would lose the store.
    // Treating it as drawn presented its clear instead.
    let mut partial_other = partial(0, 2);
    partial_other.target.as_mut().expect("target").data_addr = 0x3000;
    let mut partial_storing = partial(0, 2);
    partial_storing.depth_addr = 0x9000;
    partial_storing.zls_control = 0x4;
    for chain in [
        vec![red.clone(), partial_other],
        vec![red.clone(), partial_storing],
    ] {
        assert_eq!(
            renderer
                .draw_chain(&device, &chain, clear, 16)
                .expect("refused partial-only chain"),
            GxmChainOutcome::Ineligible(IneligibleReason::ChainShape),
            "partial-only pass answers the no-effective-draw guards"
        );
    }
    // The dry-run names no refusal for a draw that skips:
    // its store window never stores.
    let mut storing_partial = partial(0, 2);
    storing_partial.draws[0]
        .gxp
        .as_mut()
        .expect("gxp")
        .frag_store_windows = vec![(0x9000, Arc::from(&[0u8; 16][..]))];
    let families = dry_run_refusals(&[storing_partial], &[false], 0);
    assert!(
        families
            .iter()
            .all(|(reason, _, _)| *reason != IneligibleReason::StoreWindow),
        "partial draw names no store window: {families:?}"
    );
}

/// A depth-only pass with no stated depth extent has
/// no raster extent to draw at. A later pass sampling
/// its plane exactly makes skipping it lose the depth
/// it wrote: the chain refuses whole instead of
/// guessing an extent or sampling stale guest bytes.
/// (With the extent stated it draws depth-only; see
/// `depth_only_tests`.)
#[test]
fn extentless_depth_only_pass_sampled_later_refuses() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    let mut writer = scene(vec![draw([0.0, 1.0, 0.0, 1.0])]);
    writer.target = None;
    writer.depth_addr = 0x3000;
    writer.depth_extent = None;
    let mut reader = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    reader.draws[0].gxp.as_mut().expect("gxp").textures = Arc::from([GxpTex {
        unit: 0,
        lod_bias: 0.0,
        tex: GxmTexture {
            key: 1,
            data_addr: 0x3000,
            width: 8,
            height: 4,
            faces: 1,
            rgba: Texels::ready(vec![0; 8 * 4 * 4]),
            texel: TexelSeam::Rgba8,
            base_format: 0x12,
            swizzle: 0,
            guest_bytes_unwritten: false,
            row_bytes: 8 * 4,
            min_filter_linear: false,
            mag_filter_linear: false,
            addr_mode_u: 2,
            addr_mode_v: 2,
            lod_min: 0,
            gamma: false,
            levels: 1,
            mip_filter: 0,
            compressed: None,
            raw: None,
            planar_yuv: None,
            guest_mips: None,
        },
    }]);
    assert_eq!(
        renderer
            .draw_chain(&device, &[writer, reader], clear, 16)
            .expect("refused depth-only chain"),
        GxmChainOutcome::Ineligible(IneligibleReason::ChainShape),
        "an extentless sampled depth-only pass cannot skip"
    );
}

/// The store-window refusal names the validation a mirror
/// would run first, with the captured and linked counts,
/// window addresses, lengths, alignment and union span;
/// the dedup key carries the shape without addresses.
/// Every class still refuses - no mirror is faked here.
#[test]
fn store_window_detail_classifies_and_names_values() {
    use vitars_shader::module::MemWindow;
    let spec = |bytes: u32| MemWindow {
        buffer_index: 0,
        bytes,
        base_sa: 0,
        base_offset: 0,
        per_draw: false,
    };
    let captured = |windows: &[(u32, usize)]| -> Vec<(u32, Arc<[u8]>)> {
        windows
            .iter()
            .map(|(addr, len)| (*addr, Arc::from(vec![0u8; *len])))
            .collect()
    };
    let (key, detail) = store_window_detail(
        &captured(&[(0x9000, 16), (0x9010, 32)]),
        &[spec(16), spec(32)],
    );
    assert!(detail.contains("class valid-no-mirror"), "{detail}");
    assert!(detail.contains("captured 2 linked 2"), "{detail}");
    assert!(detail.contains("union 0x9000..0x9030 span 48"), "{detail}");
    assert!(
        detail.contains("windows [0x9000+16 a4 0 l4 0 0x9010+32 a4 0 l4 0]"),
        "{detail}"
    );
    assert!(detail.contains("linked_bytes [16 32]"), "{detail}");
    assert!(!key.contains("0x9000"), "key drops addresses: {key}");
    for (windows, linked, class) in [
        (vec![(0x9000, 16)], vec![spec(16), spec(32)], "count-mismatch"),
        (vec![(0, 16)], vec![spec(16)], "addr-zero"),
        (vec![(0x9002, 16)], vec![spec(16)], "unaligned"),
        (vec![(0x9000, 14)], vec![spec(14)], "unaligned"),
        (vec![(0x9000, 16)], vec![spec(32)], "length-mismatch"),
        // Count wins over alignment: the pairing a length
        // or alignment judgement reads does not exist.
        (vec![(0x9002, 16)], vec![], "count-mismatch"),
        (vec![], vec![spec(16)], "count-mismatch"),
    ] {
        let (_, detail) = store_window_detail(&captured(&windows), &linked);
        assert!(
            detail.contains(&format!("class {class}")),
            "{class}: {detail}"
        );
    }
    let (_, detail) = store_window_detail(&captured(&[(0x9002, 14)]), &[spec(14)]);
    assert!(detail.contains("windows [0x9002+14 a4 2 l4 2]"), "{detail}");
    let (_, detail) = store_window_detail(&[], &[spec(16)]);
    assert!(detail.contains("union none span 0"), "{detail}");
}

/// A draw assembling or clipping to nothing samples,
/// reads and stores nothing, so no sibling judgement may
/// refuse the chain for its binding or window: the shape
/// judgement, substitution and the memory-window overlap
/// all skip it exactly as planning does. The same binding
/// or window on a draw that rasterises still refuses, and
/// an unknown primitive stays effective, judged whole.
#[test]
fn non_rasterising_draws_judge_no_binding_or_window() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let blue = [0.0, 0.0, 1.0, 1.0];
    let mut writer = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    writer.target.as_mut().expect("target").data_addr = 0x2000;
    // A descriptor claiming the writer at a pitch no
    // spelling covers: judged, it refuses whole.
    let inexact = || {
        let mut bound = textured_draw(2, 0.0, 1.0);
        let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x2000;
        tex.width = 8;
        tex.height = 4;
        tex.row_bytes = 64;
        tex.rgba = Texels::ready([0u8, 255, 0, 255].repeat(8 * 4));
        bound
    };
    let partial = |mut d: GxmDraw| {
        d.gxp.as_mut().expect("gxp").index_count = 2;
        d
    };
    let clip_all = |mut d: GxmDraw| {
        d.region_clip = RegionClip {
            mode: RegionClip::ALL,
            rect: [0; 4],
        };
        d
    };
    let clip_zero = |mut d: GxmDraw| {
        d.region_clip = RegionClip {
            mode: RegionClip::INSIDE,
            rect: [8, 0, 7, 3],
        };
        d
    };
    let reader = |draws: Vec<GxmDraw>| {
        let mut reader = scene(draws);
        reader.target.as_mut().expect("target").data_addr = 0x3000;
        reader
    };
    let green = || draw([0.0, 1.0, 0.0, 1.0]);
    for variant in [
        partial(inexact()),
        clip_all(inexact()),
        clip_zero(inexact()),
    ] {
        let chain = [writer.clone(), reader(vec![variant, green()])];
        assert_eq!(chain_verdict(&chain), Ok(()), "no binding judged");
        let targets = chain_drawn(
            renderer
                .draw_chain(&device, &chain, blue, 32)
                .expect("non-rasterising binding chain"),
        );
        assert_eq!(targets.len(), 2);
        assert!(
            targets[1]
                .rgba
                .chunks_exact(4)
                .all(|t| t == [0, 255, 0, 255]),
            "the rasterising draw paints green whole"
        );
    }
    // A memory window over the writer in a draw that
    // rasterises nothing reads no rendered bytes.
    let windowed = || {
        let mut d = draw([0.0, 1.0, 0.0, 1.0]);
        d.gxp.as_mut().expect("gxp").mem_windows =
            vec![(0x2000, Arc::from(vec![0u8; 32].as_slice()))];
        d
    };
    for variant in [
        partial(windowed()),
        clip_all(windowed()),
        clip_zero(windowed()),
    ] {
        let targets = chain_drawn(
            renderer
                .draw_chain(
                    &device,
                    &[writer.clone(), reader(vec![variant, green()])],
                    blue,
                    32,
                )
                .expect("non-rasterising window chain"),
        );
        assert!(
            targets[1]
                .rgba
                .chunks_exact(4)
                .all(|t| t == [0, 255, 0, 255]),
            "the rasterising draw paints green whole"
        );
    }
    // Guards: the same binding on a draw that rasterises
    // refuses whole, as does a texel-splitting window no
    // GPU fill spells and an unknown primitive, whose
    // assembly is not guessed away. The aligned window
    // above fills on the GPU where it rasterises.
    let mut unknown = inexact();
    unknown.gxp.as_mut().expect("gxp").primitive = 0x2000_0000;
    unknown.gxp.as_mut().expect("gxp").index_count = 2;
    let mut splitting = windowed();
    splitting.gxp.as_mut().expect("gxp").mem_windows =
        vec![(0x2002, Arc::from(vec![0u8; 32].as_slice()))];
    for (draws, reason) in [
        (vec![inexact(), green()], IneligibleReason::Texture),
        (vec![splitting, green()], IneligibleReason::MemoryWindow),
        (vec![unknown, green()], IneligibleReason::Texture),
    ] {
        assert_eq!(
            renderer
                .draw_chain(&device, &[writer.clone(), reader(draws)], blue, 32)
                .expect("guard chain"),
            GxmChainOutcome::Ineligible(reason),
            "a rasterising draw is judged whole"
        );
    }
    // Substitution alone: a non-rasterising binding is
    // not touched, and a non-rasterising window over a
    // raw64 surface is not filled where a rasterising
    // window in the same scene is.
    let mut slot = LiveColour::new(TargetSurface {
        addr: 0x2000,
        width: 8,
        height: 4,
        stride_px: 8,
        format: 0,
        gamma: false,
    });
    slot.cpu = Some(Arc::from([255u8, 0, 0, 255].repeat(8 * 4).as_slice()));
    let skipped_scene = reader(vec![partial(inexact()), green()]);
    let (scene_out, direct) = substitute_rendered(
        &skipped_scene,
        &mut [slot],
        &mut RetainedTargets::new(),
        &|_| panic!("no materialisation for a skipped binding"),
        &mut |_| false,
        ConvertSupport::default(),
        &[],
        &|_| Ok(None),
    )
    .expect("substitution skips the binding");
    assert!(matches!(scene_out, std::borrow::Cow::Borrowed(_)));
    assert!(direct.is_empty());
    let mut raw_slot = LiveColour::new(TargetSurface {
        addr: 0x2000,
        width: 8,
        height: 4,
        stride_px: 8,
        format: 0x1100_0000,
        gamma: false,
    });
    raw_slot.cpu = Some(Arc::from(vec![0x5au8; 8 * 4 * 8].as_slice()));
    let window_scene = reader(vec![windowed(), partial(windowed())]);
    let (scene_out, _) = substitute_rendered(
        &window_scene,
        &mut [raw_slot],
        &mut RetainedTargets::new(),
        &|_| panic!("cpu bytes already stand"),
        &mut |_| false,
        ConvertSupport::default(),
        &[],
        &|_| Ok(None),
    )
    .expect("window fill substitution");
    let windows: Vec<&[u8]> = scene_out
        .draws
        .iter()
        .map(|d| &*d.gxp.as_ref().expect("gxp").mem_windows[0].1)
        .collect();
    assert!(
        windows[0].iter().all(|byte| *byte == 0x5a),
        "the rasterising window fills from the surface"
    );
    assert!(
        windows[1].iter().all(|byte| *byte == 0),
        "the non-rasterising window keeps its captured bytes"
    );
}

/// A later draw that rasterises nothing retains no depth
/// and reads no colour clear: a dead depth-only writer
/// whose only plane reader is such a draw skips exact,
/// and a no-effective colour pass whose only reader is
/// clipped away skips instead of drawing its clear. A
/// rasterising reader still retains and reads whole.
#[test]
fn non_rasterising_readers_retain_and_read_nothing() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let blue = [0.0, 0.0, 1.0, 1.0];
    // Dead depth-only writer: no store, and a draw
    // planning refuses, so retaining it refuses whole.
    let mut writer = scene(vec![textured_draw(99, 0.0, 1.0)]);
    writer.target = None;
    writer.depth_addr = 0x4000;
    writer.stencil_addr = 0x5000;
    writer.depth_extent = Some((8, 4));
    writer.zls_control = 0x0006_6000;
    let plane = || {
        let mut bound = textured_draw(2, 0.0, 1.0);
        let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x4000;
        tex.width = 8;
        tex.height = 4;
        tex.rgba = Texels::ready(vec![0; 8 * 4 * 4]);
        tex.guest_bytes_unwritten = true;
        tex.base_format = 0x12;
        tex.row_bytes = 32;
        bound
    };
    let partial = |mut d: GxmDraw| {
        d.gxp.as_mut().expect("gxp").index_count = 2;
        d
    };
    let clip_all = |mut d: GxmDraw| {
        d.region_clip = RegionClip {
            mode: RegionClip::ALL,
            rect: [0; 4],
        };
        d
    };
    let clip_zero = |mut d: GxmDraw| {
        d.region_clip = RegionClip {
            mode: RegionClip::INSIDE,
            rect: [8, 0, 7, 3],
        };
        d
    };
    let reader = |draws: Vec<GxmDraw>| {
        let mut reader = scene(draws);
        reader.target.as_mut().expect("target").data_addr = 0x3000;
        reader
    };
    let red = || draw([1.0, 0.0, 0.0, 1.0]);
    for variant in [partial(plane()), clip_all(plane()), clip_zero(plane())] {
        let targets = chain_drawn(
            renderer
                .draw_chain(
                    &device,
                    &[writer.clone(), reader(vec![variant, red()])],
                    blue,
                    32,
                )
                .expect("dead writer, non-rasterising plane reader"),
        );
        assert_eq!(targets.len(), 1, "only the colour pass returns a target");
        assert!(
            targets[0]
                .rgba
                .chunks_exact(4)
                .all(|t| t == [255, 0, 0, 255]),
            "the rasterising draw paints red whole"
        );
    }
    // Guard: a rasterising plane reader retains the
    // writer, and its refusal stands.
    assert_eq!(
        renderer
            .draw_chain(&device, &[writer, reader(vec![plane(), red()])], blue, 32)
            .expect("retained writer chain"),
        GxmChainOutcome::Ineligible(IneligibleReason::SamplerState),
        "a rasterising plane reader retains the writer"
    );
    // The colour clear a no-effective pass owes is read
    // only by a draw that rasterises.
    let mut clear_writer = scene(vec![draw([0.0, 1.0, 0.0, 1.0])]);
    clear_writer.draws[0].gxp.as_mut().expect("gxp").index_count = 0;
    clear_writer.target.as_mut().expect("target").data_addr = 0x2000;
    let exact = || {
        let mut bound = textured_draw(2, 0.0, 1.0);
        let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x2000;
        tex.width = 8;
        tex.height = 4;
        tex.rgba = Texels::ready([0u8, 255, 0, 255].repeat(8 * 4));
        tex.row_bytes = 32;
        bound
    };
    for variant in [partial(exact()), clip_all(exact()), clip_zero(exact())] {
        let targets = chain_drawn(
            renderer
                .draw_chain(
                    &device,
                    &[clear_writer.clone(), reader(vec![variant, red()])],
                    blue,
                    32,
                )
                .expect("clear writer, non-rasterising reader"),
        );
        assert_eq!(targets.len(), 1, "the unread clear pass skips");
        assert_eq!(texel(&targets[0].rgba, 0, 0), [255, 0, 0, 255]);
    }
    // Guard: a rasterising reader draws the clear pass.
    let targets = chain_drawn(
        renderer
            .draw_chain(
                &device,
                &[clear_writer, reader(vec![exact(), red()])],
                blue,
                32,
            )
            .expect("clear writer, rasterising reader"),
    );
    assert_eq!(targets.len(), 2, "the read clear pass draws");
    assert_eq!(texel(&targets[1].rgba, 0, 0), [255, 0, 0, 255]);
}

/// raw64 surface fills on the GPU: the writer's texel
/// bytes spell f32 1.0 in every lane the window reads,
/// so a filled window paints white (magenta through
/// the raw64 word spacing) where the captured zeroes
/// paint black, and no materialisation, window fence
/// or scene clone stands between the passes. A
/// composite's latest writer wins, pitch padding keeps
/// the captured bytes, and a packed or texel-splitting
/// window keeps its refusal whole.
#[test]
fn memory_window_fills_on_gpu() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    // Texel bytes [0, 0, 128, 63] are f32 1.0 little-endian.
    let one = [0.0, 0.0, 128.0 / 255.0, 63.0 / 255.0];
    let reader = |addr: u32| {
        let mut bound = draw([1.0, 0.0, 0.0, 1.0]);
        {
            let gxp = bound.gxp.as_mut().expect("gxp");
            gxp.fprog = mem_fragment_program().into();
            gxp.frag_mem_windows = vec![(addr, Arc::from(vec![0u8; 64].as_slice()))];
        }
        let mut pass = scene(vec![bound]);
        pass.target.as_mut().expect("target").data_addr = 0x3000;
        pass
    };
    let run = |chain: &[RenderScene]| {
        let mut renderer = GxmSceneRenderer::new(&device);
        let targets = chain_drawn(
            renderer
                .draw_chain(&device, chain, [0.0, 0.0, 0.0, 1.0], 16)
                .expect("window fill chain"),
        );
        let timing = &renderer.chain_timing;
        (
            targets,
            (
                timing.materialisations,
                timing.mat_window,
                timing.clone_draws,
                timing.window_fills,
            ),
        )
    };
    // Identity byte surface: refused whole before.
    let (targets, counters) = run(&[scene(vec![draw(one)]), reader(0x1000)]);
    assert_eq!(counters, (0, 0, 0, 1), "identity window counters");
    assert!(
        targets[1]
            .rgba
            .chunks_exact(4)
            .all(|t| t == [255, 255, 255, 255]),
        "identity window fills white"
    );
    // Raw64: the same bytes a word apart, no fence.
    let mut raw = scene(vec![draw(one)]);
    raw.target.as_mut().expect("target").format = 0x1100_0000;
    let (targets, counters) = run(&[raw, reader(0x1000)]);
    assert_eq!(counters, (0, 0, 0, 1), "raw64 window counters");
    assert!(
        targets[1]
            .rgba
            .chunks_exact(4)
            .all(|t| t == [255, 0, 255, 0]),
        "raw64 window fills magenta"
    );
    // Composite: a 1x1 black writer over the first texel
    // wins that lane alone.
    let mut black = scene(vec![draw([0.0, 0.0, 0.0, 0.0])]);
    {
        let target = black.target.as_mut().expect("target");
        target.width = 1;
        target.height = 1;
        target.stride_px = 1;
    }
    let (targets, counters) = run(&[scene(vec![draw(one)]), black, reader(0x1000)]);
    assert_eq!(counters, (0, 0, 0, 1), "composite window counters");
    assert!(
        targets[2]
            .rgba
            .chunks_exact(4)
            .all(|t| t == [0, 255, 255, 255]),
        "composite window latest writer wins"
    );
    // Pitch padding keeps the captured bytes: the window
    // starts in row 0's padding, so its first vec4 is
    // the captured zeroes however row 1 fills behind it.
    let mut wide = scene(vec![draw(one)]);
    wide.target.as_mut().expect("target").stride_px = 16;
    let (targets, counters) = run(&[wide, reader(0x1000 + 32)]);
    assert_eq!(counters, (0, 0, 0, 1), "padding window counters");
    assert!(
        targets[1].rgba.chunks_exact(4).all(|t| t == [0, 0, 0, 0]),
        "padding window keeps captured bytes"
    );
    // Vertex window over the identity surface, and a
    // multisampled writer whose resolve the window reads.
    let mut vertex_reader = draw([1.0, 0.0, 0.0, 1.0]);
    {
        let gxp = vertex_reader.gxp.as_mut().expect("gxp");
        gxp.vprog = mem_vertex_program().into();
        gxp.mem_windows = vec![(0x1000, Arc::from(vec![0u8; 64].as_slice()))];
    }
    let mut vertex_pass = scene(vec![vertex_reader]);
    vertex_pass.target.as_mut().expect("target").data_addr = 0x3000;
    let (targets, counters) = run(&[scene(vec![draw(one)]), vertex_pass]);
    assert_eq!(counters, (0, 0, 0, 1), "vertex window counters");
    assert!(
        targets[1]
            .rgba
            .chunks_exact(4)
            .all(|t| t == [255, 255, 255, 255]),
        "vertex window fills white"
    );
    let mut msaa_writer = scene(vec![draw(one)]);
    {
        let target = msaa_writer.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = true;
    }
    let (targets, counters) = run(&[msaa_writer, reader(0x1000)]);
    assert_eq!(counters, (0, 0, 0, 1), "msaa window counters");
    assert!(
        targets[1]
            .rgba
            .chunks_exact(4)
            .all(|t| t == [255, 255, 255, 255]),
        "msaa window fills white"
    );
    // Packed and texel-splitting windows refuse whole.
    let mut packed = scene(vec![draw(one)]);
    packed.target.as_mut().expect("target").format = 0x3000_0000;
    for chain in [
        vec![packed, reader(0x1000)],
        vec![scene(vec![draw(one)]), reader(0x1002)],
    ] {
        let mut renderer = GxmSceneRenderer::new(&device);
        assert_eq!(
            renderer
                .draw_chain(&device, &chain, [0.0, 0.0, 0.0, 1.0], 16)
                .expect("refused window chain"),
            GxmChainOutcome::Ineligible(IneligibleReason::MemoryWindow),
            "packed or splitting window refuses"
        );
    }
}

/// A 720x408 raw64 surface read through a 64-byte
/// fragment window: the CPU fill materialised the whole
/// surface behind a fence to spell those bytes in a
/// cloned scene, the GPU fill copies the rows the
/// packed block can read.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_memory_window_fill_chain() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else {
        return;
    };
    let mut renderer = GxmSceneRenderer::new(&device);
    // The writer moves each round, so no retained CPU
    // bytes answer the next chain: the old fill pays its
    // fence and readback every round, as a title whose
    // surface the chain renders fresh does.
    let chain = |round: u32| {
        let addr = 0x10_0000 + round * 0x40_0000;
        let mut quad = draw([0.0, 0.0, 128.0 / 255.0, 63.0 / 255.0]);
        quad.viewport = [360.0, 204.0, 2.0, -2.0, 0.5, 0.5];
        quad.gxp.as_mut().expect("gxp").viewport = quad.viewport;
        let mut colour = scene(vec![quad]);
        {
            let target = colour.target.as_mut().expect("target");
            target.data_addr = addr;
            target.width = 720;
            target.height = 408;
            target.stride_px = 720;
            target.format = 0x1100_0000;
        }
        let mut bound = draw([1.0, 0.0, 0.0, 1.0]);
        {
            let gxp = bound.gxp.as_mut().expect("gxp");
            gxp.fprog = mem_fragment_program().into();
            gxp.frag_mem_windows = vec![(addr, Arc::from(vec![0u8; 64].as_slice()))];
        }
        let mut reader = scene(vec![bound]);
        reader.target.as_mut().expect("target").data_addr = addr + 0x30_0000;
        [colour, reader]
    };
    let rounds = 10;
    let mut started = std::time::Instant::now();
    for round in 0..rounds + 3 {
        match renderer
            .draw_chain(&device, &chain(round), [0.0, 0.0, 1.0, 1.0], 32)
            .expect("bench chain")
        {
            GxmChainOutcome::Drawn(_) => {}
            GxmChainOutcome::Ineligible(reason) => {
                panic!("bench chain refused: {}", reason.as_str())
            }
        }
        if round == 2 {
            started = std::time::Instant::now();
        }
    }
    let timing = &renderer.chain_timing;
    eprintln!(
        "bench_memory_window_fill_chain: {} rounds in {:.1}ms ({:.2}ms/chain), \
         materialisations {}, mat_window {}, clone_draws {}",
        rounds,
        started.elapsed().as_secs_f64() * 1000.0,
        started.elapsed().as_secs_f64() * 1000.0 / rounds as f64,
        timing.materialisations,
        timing.mat_window,
        timing.clone_draws
    );
}
