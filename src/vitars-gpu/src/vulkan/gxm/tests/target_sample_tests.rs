use super::*;

#[test]
fn chain_verdict_and_substitution_are_exact() {
    let first = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    // A second pass into the exact same target composes onto
    // the first pass's image instead of clearing over it.
    let same = scene(vec![draw([0.0, 1.0, 0.0, 1.0])]);
    assert_eq!(chain_verdict(&[first.clone(), same]), Ok(()));
    // A smaller extent at the same address seeds from the
    // standing overlay. A wider pitch names rows the
    // surface never wrote: refused. Under another format
    // at the same extent and pitch it is a new surface
    // over the same bytes and clears instead of composing.
    let mut smaller = scene(vec![draw([0.0, 1.0, 0.0, 1.0])]);
    smaller.target.as_mut().expect("target").height = 2;
    assert_eq!(chain_verdict(&[first.clone(), smaller]), Ok(()));
    let mut repitched = scene(vec![draw([0.0, 1.0, 0.0, 1.0])]);
    repitched.target.as_mut().expect("target").stride_px = 16;
    assert_eq!(
        chain_verdict(&[first.clone(), repitched]),
        Err(IneligibleReason::ChainShape)
    );
    let mut reformatted = scene(vec![draw([0.0, 1.0, 0.0, 1.0])]);
    reformatted.target.as_mut().expect("target").format = 0x1100_0000;
    assert_eq!(chain_verdict(&[first.clone(), reformatted]), Ok(()));
    // The measured reinterpreted samples: a 720-wide raw64
    // surface read as 1440 RGBA8 texels, and a 720-wide raw64
    // surface at stride 736 read as 720 RGBA16F texels.
    let sample = |width: u32, texel: TexelSeam, row: u32| {
        let mut draw = textured_draw(2, 0.25, 0.75);
        let mut tex = Arc::make_mut(&mut draw.gxp.as_mut().expect("gxp").textures)[0]
            .tex
            .clone();
        tex.data_addr = 0x1000;
        tex.width = width;
        tex.height = 408;
        tex.texel = texel;
        tex.base_format = match texel {
            TexelSeam::Rgba8 => 0x0c,
            TexelSeam::Rgba16Float => 0x1b,
            TexelSeam::Rg32Float => 0x1e,
        };
        tex.row_bytes = row;
        tex.guest_bytes_unwritten = true;
        tex
    };
    assert!(exact_sample(
        &sample(1440, TexelSeam::Rgba8, 5760),
        0x1000,
        720,
        408,
        720,
        0x1100_0000,
        false
    ));
    assert!(exact_sample(
        &sample(720, TexelSeam::Rgba16Float, 5760),
        0x1000,
        720,
        408,
        720,
        0x0100_0000,
        false
    ));
    // At a padded guest pitch the descriptor's row is that
    // pitch, and the tight rows still match.
    assert!(exact_sample(
        &sample(720, TexelSeam::Rgba16Float, 5888),
        0x1000,
        720,
        408,
        736,
        0x0100_0000,
        false
    ));
    // A narrower window of the surface is exact too; a row
    // pitch under the descriptor's own tight row is not a
    // spelling of anything and refuses.
    assert!(exact_sample(
        &sample(720, TexelSeam::Rgba8, 2880),
        0x1000,
        720,
        408,
        720,
        0x1100_0000,
        false
    ));
    assert!(!exact_sample(
        &sample(720, TexelSeam::Rgba8, 1440),
        0x1000,
        720,
        408,
        720,
        0x1100_0000,
        false
    ));
    // An empty intermediate pass leaves its surface untouched on
    // hardware; the chain skips it exactly rather than
    // clearing it and inventing pixels.
    let mut empty = scene(vec![]);
    empty.target.as_mut().expect("target").data_addr = 0x3000;
    assert_eq!(chain_verdict(&[empty, first.clone()]), Ok(()));
    // Sampling the earlier target substitutes an exact
    // spelling of it - the whole surface or a window of it.
    // Written guest bytes do not refuse: the earlier pass
    // in this chain rendered the surface, so the chain
    // proves which surface the address names.
    let composite = |width: u32, height: u32, unwritten: bool| {
        let mut draw = textured_draw(2, 0.25, 0.75);
        let tex = &mut Arc::make_mut(&mut draw.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x1000;
        tex.width = width;
        tex.height = height;
        tex.rgba = Texels::ready(vec![0; width as usize * height as usize * 4]);
        tex.guest_bytes_unwritten = unwritten;
        tex.base_format = 0x0c;
        tex.row_bytes = width * 4;
        tex.gamma = true;
        let mut scene = scene(vec![draw]);
        scene.target.as_mut().expect("target").data_addr = 0x3000;
        scene
    };
    assert_eq!(chain_verdict(&[first.clone(), composite(2, 1, true)]), Ok(()));
    assert_eq!(
        chain_verdict(&[first.clone(), composite(8, 4, false)]),
        Ok(())
    );
    let chain = [first.clone(), composite(8, 4, true)];
    assert_eq!(chain_verdict(&chain), Ok(()));
    // Substitution carries the rendered pixels and clears the
    // stale-bytes witness, keeping the binding's gamma mode.
    let rendered = [GxmChainTarget {
        data_addr: 0x1000,
        width: 8,
        height: 4,
        stride_px: 8,
        format: 0,
        gamma: false,
        raw_msaa: false,
        rgba: [255, 0, 0, 255].repeat(32).into(),
        depth_writeback: Vec::new(),
        final_image: None,
    }];
    let substituted =
        substitute_cpu(&chain[1], &rendered, &[true], &mut RetainedTargets::new())
            .expect("exact");
    let tex = &substituted.draws[0]
        .gxp
        .as_ref()
        .expect("gxp")
        .textures[0]
        .tex;
    assert_eq!(&tex.rgba[..4], &[255, 0, 0, 255]);
    assert!(!tex.guest_bytes_unwritten);
    assert!(tex.gamma);
    // A target composed into twice substitutes its latest
    // image, never the first pass's.
    let composed = [
        rendered[0].clone(),
        GxmChainTarget {
            rgba: [0, 255, 0, 255].repeat(32).into(),
            ..rendered[0].clone()
        },
    ];
    let substituted = substitute_cpu(
        &chain[1],
        &composed,
        &[true, true],
        &mut RetainedTargets::new(),
    )
            .expect("exact");
    let tex = &substituted.draws[0]
        .gxp
        .as_ref()
        .expect("gxp")
        .textures[0]
        .tex;
    assert_eq!(&tex.rgba[..4], &[0, 255, 0, 255]);
    // A later pass reformatting the same address overwrites
    // its tight rows over the older surface: a spelling of
    // the older format reads the overlay, the reformatted
    // pass's bytes where it wrote and the older bytes
    // elsewhere, never the replaced image whole.
    let reformatted_rendered = [
        rendered[0].clone(),
        GxmChainTarget {
            format: 0x1100_0000,
            rgba: [0, 255, 0, 255, 9, 9, 9, 9].repeat(32).into(),
            ..rendered[0].clone()
        },
    ];
    let substituted = substitute_cpu(
        &chain[1],
        &reformatted_rendered,
        &[true, true],
        &mut RetainedTargets::new(),
    )
    .expect("overlay exact");
    let tex = &substituted.draws[0]
        .gxp
        .as_ref()
        .expect("gxp")
        .textures[0]
        .tex;
    assert_eq!(&tex.rgba[..], &[0, 255, 0, 255, 9, 9, 9, 9].repeat(16)[..]);
    // A target a later depth store superseded no longer
    // substitutes, and no standing answer spells the
    // sample: substitution refuses rather than binding
    // the guest bytes its render replaced.
    assert_eq!(
        substitute_cpu(&chain[1], &rendered, &[false], &mut RetainedTargets::new())
            .map(|_| ()),
        Err(IneligibleReason::Texture)
    );
    // Across frames, a sample of a target an earlier frame
    // rendered substitutes its retained image when the guest
    // bytes were never written; written guest bytes stand.
    let mut retained = RetainedTargets::new();
    record_cpu(
        &mut retained,
        retained_surface(0x1000, 8, 4, 8, 0, false),
        [0, 0, 255, 255].repeat(32).into(),
    );
    let substituted = substitute_cpu(&chain[1], &[], &[], &mut retained).expect("exact");
    let tex = &substituted.draws[0]
        .gxp
        .as_ref()
        .expect("gxp")
        .textures[0]
        .tex;
    assert_eq!(&tex.rgba[..4], &[0, 0, 255, 255]);
    assert!(!tex.guest_bytes_unwritten);
    let written = composite(8, 4, false);
    let substituted = substitute_cpu(&written, &[], &[], &mut retained).expect("exact");
    assert!(
        substituted.draws[0]
            .gxp
            .as_ref()
            .expect("gxp")
            .textures[0]
            .tex
            .rgba
            .iter()
            .all(|byte| *byte == 0)
    );
    // The measured G-buffer chain: a raw64 pass with its
    // depth plane, the half-float target allocated beside
    // that plane, then a pass sampling both. Neither sample
    // is claimed by the neighbouring surface allocated after
    // it; the latest pass that claims each texture is the
    // one that answers it exactly.
    let mut gbuffer = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    {
        let target = gbuffer.target.as_mut().expect("target");
        target.data_addr = 0x8ac5_fec0;
        target.width = 720;
        target.height = 408;
        target.stride_px = 720;
        target.format = 0x1100_0000;
    }
    gbuffer.depth_addr = 0x8a8d_ee00;
    let mut neighbour = scene(vec![draw([0.0, 1.0, 0.0, 1.0])]);
    {
        let target = neighbour.target.as_mut().expect("target");
        target.data_addr = 0x8aa0_9e00;
        target.width = 720;
        target.height = 408;
        target.stride_px = 736;
        target.format = 0x0100_0000;
    }
    let mut reader = composite(720, 408, true);
    reader.target.as_mut().expect("target").data_addr = 0x8a1c_0000;
    {
        let gxp = reader.draws[0].gxp.as_mut().expect("gxp");
        let mut textures = gxp.textures.to_vec();
        let depth_tex = &mut textures[0].tex;
        depth_tex.data_addr = 0x8a8d_ee00;
        depth_tex.base_format = 0x15;
        depth_tex.row_bytes = 2944;
        depth_tex.gamma = false;
        let mut colour = textures[0].clone();
        colour.tex.data_addr = 0x8aa0_9e00;
        colour.tex.base_format = 0x1b;
        colour.tex.texel = TexelSeam::Rgba16Float;
        colour.tex.row_bytes = 5760;
        textures.push(colour);
        gxp.textures = textures.into();
    }
    assert_eq!(chain_verdict(&[gbuffer, neighbour, reader]), Ok(()));
    // Sampling an earlier depth plane through a colour
    // descriptor is not the plane sample: refused.
    let mut depth_first = first.clone();
    depth_first.depth_addr = 0x4000;
    let mut depth_sample = composite(8, 4, true);
    Arc::make_mut(&mut depth_sample.draws[0].gxp.as_mut().expect("gxp").textures)[0]
        .tex
        .data_addr = 0x4000;
    assert_eq!(
        chain_verdict(&[depth_first, depth_sample]),
        Err(IneligibleReason::Texture)
    );
    // A texture offset into the earlier depth plane refuses too.
    let mut depth_offset = composite(8, 4, true);
    Arc::make_mut(&mut depth_offset.draws[0].gxp.as_mut().expect("gxp").textures)[0]
        .tex
        .data_addr = 0x4040;
    let mut depth_first = first.clone();
    depth_first.depth_addr = 0x4000;
    assert_eq!(
        chain_verdict(&[depth_first, depth_offset]),
        Err(IneligibleReason::Texture)
    );
    // Distinct but overlapping targets compose: refused.
    let mut tile = scene(vec![draw([0.0, 1.0, 0.0, 1.0])]);
    tile.target.as_mut().expect("target").data_addr = 0x1040;
    assert_eq!(
        chain_verdict(&[first.clone(), tile]),
        Err(IneligibleReason::ChainShape)
    );
    // A swizzled spelling reconstructs through the guest
    // byte space: the selector permutes the decoded lanes,
    // and a swizzle word whose selector is zero is the
    // identity spelling whatever its other bits hold.
    for swizzle in [1, 1 << 12] {
        let mut reinterpreted = composite(8, 4, true);
        Arc::make_mut(&mut reinterpreted.draws[0].gxp.as_mut().expect("gxp").textures)[0]
            .tex
            .swizzle = swizzle;
        assert_eq!(
            chain_verdict(&[first.clone(), reinterpreted]),
            Ok(()),
            "swizzle {swizzle:#x}"
        );
    }
    // A narrower base format is a spelling of the same
    // bytes at another texel width, and a padded
    // descriptor pitch walks the guest byte space: both
    // exact while their span stays in the surface. A row
    // pitch under the descriptor's tight row, or a span
    // past the surface and one guest row, names bytes the
    // target does not hold. Refused.
    let mut narrower = composite(8, 4, true);
    Arc::make_mut(&mut narrower.draws[0].gxp.as_mut().expect("gxp").textures)[0]
        .tex
        .base_format = 0x07;
    assert_eq!(chain_verdict(&[first.clone(), narrower]), Ok(()));
    let mut padded = composite(8, 4, true);
    Arc::make_mut(&mut padded.draws[0].gxp.as_mut().expect("gxp").textures)[0]
        .tex
        .row_bytes = 40;
    assert_eq!(chain_verdict(&[first.clone(), padded]), Ok(()));
    for mutate in [
        (|tex: &mut GxmTexture| tex.row_bytes = 64) as fn(&mut GxmTexture),
        |tex: &mut GxmTexture| tex.row_bytes = 16,
    ] {
        let mut bound = composite(8, 4, true);
        mutate(&mut Arc::make_mut(&mut bound.draws[0].gxp.as_mut().expect("gxp").textures)[0].tex);
        assert_eq!(
            chain_verdict(&[first.clone(), bound]),
            Err(IneligibleReason::Texture)
        );
    }
    // A scene whose draws all skip paints nothing and, with
    // no depth store to lose, skips exactly in a chain; it
    // is never drawn or written back as a target. Presenting
    // it alone is the submit gate's refusal, not the shape's.
    let mut skipped = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    skipped.draws[0].gxp.as_mut().expect("gxp").index_count = 0;
    assert_eq!(chain_verdict(&[skipped]), Ok(()));
    // The live builder leaves the fixed-function count at zero
    // for shader draws; the GXP count is the draw's own.
    assert_eq!(effective_index_count(&first.draws[0]), 3);
    assert!(scene_draws_anything(&first, 8, 4));
}

/// One surface's exact spelling, through the overlay
/// predicate the chain judges with.
fn exact_sample(
    texture: &GxmTexture,
    addr: u32,
    width: u32,
    height: u32,
    stride_px: u32,
    format: u32,
    gamma: bool,
) -> bool {
    exact_overlay_sample(
        texture,
        &[TargetSurface {
            addr,
            width,
            height,
            stride_px,
            format,
            gamma,
        }],
    )
}

/// The descriptor the core builder actually builds for the
/// measured word view of a 720x408 F32F32 G-buffer: a
/// 1440x408 U8U8U8U8 texture at the surface's address and
/// pitch. Every field is the builder's, not an idealised
/// spelling: `decoded_texture_shape` gives the extent and
/// the RGBA8 seam for base format 0x0c, `row_bytes` is the
/// capture stride, `compressed` and `planar_yuv` are `None`
/// because 0x0c is neither a block/PVRTC nor a YUV format,
/// and `raw` is the identity linear expansion `raw_source`
/// attaches to every single-face 0x0c texture - guest bytes
/// in, same bytes out, at the descriptor's own pitch.
fn builder_word_view() -> GxmTexture {
    let mut tex = textured_draw(2, 0.25, 0.75).gxp.expect("gxp").textures[0]
        .tex
        .clone();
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
    tex.gamma = false;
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
    tex
}

#[test]
fn a_reformatted_surface_overlays_the_bytes_it_replaced() {
    // The logged chain: a 720x408 raw64 pass, a later pass
    // reformatting the same address, extent and stride as
    // gamma U8U8U8U8, then a reader sampling the old
    // 1440x408 word view. The reformatted pass overwrites
    // the first half of the guest byte space; the raw64
    // bytes remain in the second half, and the descriptor
    // reads the overlay of the two in pass order.
    let surface = |format: u32, gamma: bool| {
        let mut scene = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
        let target = scene.target.as_mut().expect("target");
        target.data_addr = 0x8ac5_fec0;
        target.width = 720;
        target.height = 408;
        target.stride_px = 720;
        target.format = format;
        target.gamma = gamma;
        scene
    };
    let raw = surface(0x1100_0000, false);
    let reformatted = surface(0, true);
    let mut reader_draw = textured_draw(2, 0.25, 0.75);
    let mut tex = builder_word_view();
    tex.gamma = true;
    Arc::make_mut(&mut reader_draw.gxp.as_mut().expect("gxp").textures)[0].tex = tex;
    let mut reader = scene(vec![reader_draw]);
    reader.target.as_mut().expect("target").data_addr = 0x8a1c_0000;
    assert_eq!(
        chain_verdict(&[raw.clone(), reformatted.clone(), reader.clone()]),
        Ok(())
    );
    // Without the raw64 pass under it the descriptor's
    // second half names bytes no surface wrote: refused.
    assert_eq!(
        chain_verdict(&[reformatted.clone(), reader.clone()]),
        Err(IneligibleReason::Texture)
    );
    let raw_bytes: Vec<u8> = (0..720 * 408 * 8).map(|i| (i * 7 + 3) as u8).collect();
    let reformatted_bytes: Vec<u8> = (0..720 * 408 * 4).map(|i| (i * 5 + 1) as u8).collect();
    let rendered = [
        GxmChainTarget {
            data_addr: 0x8ac5_fec0,
            width: 720,
            height: 408,
            stride_px: 720,
            format: 0x1100_0000,
            gamma: false,
            raw_msaa: false,
            rgba: raw_bytes.clone().into(),
            depth_writeback: Vec::new(),
            final_image: None,
        },
        GxmChainTarget {
            data_addr: 0x8ac5_fec0,
            width: 720,
            height: 408,
            stride_px: 720,
            format: 0,
            gamma: true,
            raw_msaa: false,
            rgba: reformatted_bytes.clone().into(),
            depth_writeback: Vec::new(),
            final_image: None,
        },
    ];
    let substituted = substitute_cpu(
        &reader,
        &rendered,
        &[true, true],
        &mut RetainedTargets::new(),
    )
    .expect("overlay exact");
    let tex = &substituted.draws[0].gxp.as_ref().expect("gxp").textures[0].tex;
    let mut expected = reformatted_bytes;
    expected.extend_from_slice(&raw_bytes[720 * 408 * 4..]);
    assert_eq!(&tex.rgba[..], &expected[..]);
    assert!(!tex.guest_bytes_unwritten);
    // The reformatted surface alone cannot answer the
    // descriptor, in substitution as in chain shape.
    assert!(matches!(
        substitute_cpu(
            &reader,
            &rendered[1..],
            &[true],
            &mut RetainedTargets::new()
        ),
        Err(IneligibleReason::Texture)
    ));
}

#[test]
fn overlay_keeps_earlier_bytes_where_a_later_surface_did_not_write() {
    // An 8x2 surface, then a narrower 4x2 surface at the
    // same address and pitch: the later tight rows cover
    // the first half of each guest row, and the earlier
    // bytes remain in the second half, which is the later
    // surface's pitch padding.
    let tex = byte_view(0x1000, 8, 2, 0x0c, 0, 32);
    let earlier = TargetSurface {
        addr: 0x1000,
        width: 8,
        height: 2,
        stride_px: 8,
        format: 0,
        gamma: false,
    };
    let later = TargetSurface {
        width: 4,
        ..earlier
    };
    assert!(exact_overlay_sample(&tex, &[earlier, later]));
    let earlier_bytes: Vec<u8> = (0..64).collect();
    let later_bytes: Vec<u8> = (200..232).collect();
    let bytes = overlay_sample_bytes(
        &tex,
        &[(earlier, &earlier_bytes), (later, &later_bytes)],
    )
    .expect("overlay exact");
    let mut expected = Vec::new();
    expected.extend_from_slice(&later_bytes[..16]);
    expected.extend_from_slice(&earlier_bytes[16..32]);
    expected.extend_from_slice(&later_bytes[16..]);
    expected.extend_from_slice(&earlier_bytes[48..]);
    assert_eq!(bytes, expected);
    // A descriptor reaching past every surface and the one
    // guest row of zero grace past each end names bytes
    // nothing wrote: refused, in predicate and bytes alike.
    let mut taller = tex.clone();
    taller.height = 4;
    assert!(!exact_overlay_sample(&taller, &[earlier, later]));
    assert!(overlay_sample_bytes(
        &taller,
        &[(earlier, &earlier_bytes), (later, &later_bytes)]
    )
    .is_none());
    // Written guest bytes are the overlay's to replace:
    // the surfaces are this chain's own earlier passes.
    let mut written = tex;
    written.guest_bytes_unwritten = false;
    assert!(exact_overlay_sample(&written, &[earlier, later]));
}

#[test]
fn a_float_descriptor_overlay_preserves_hdr_and_small_values() {
    // A U2F10F10F10 surface sampled in its own form: the
    // reconstruction is half texels, so a lane above one
    // and a lane far below a byte step survive whole, and
    // alpha is the format's 2-bit lane over three. The
    // byte reconstruction clamped the first to one and
    // quantised the second away, which is the black
    // post chain a tone-map then reads.
    let mut tex = byte_view(0x1000, 2, 1, 0x9a, 0, 8);
    tex.gamma = true;
    let surface = TargetSurface {
        addr: 0x1000,
        width: 2,
        height: 1,
        stride_px: 2,
        format: 0x4100_0000,
        gamma: false,
    };
    let mut readback = Vec::new();
    for lanes in [
        [4.0f32, 0.001_953_125, 0.5, 0.25],
        [0.0, 16.0, 1.0 / 16384.0, 1.0],
    ] {
        for lane in lanes {
            readback.extend_from_slice(&crate::gxm::f32_to_half(lane).to_le_bytes());
        }
    }
    let bytes = overlay_sample_bytes(&tex, &[(surface, &readback)]).expect("overlay exact");
    let halves: Vec<f32> = bytes
        .chunks_exact(2)
        .map(|half| crate::gxm::half_to_f32(u16::from_le_bytes([half[0], half[1]])))
        .collect();
    assert_eq!(
        halves,
        vec![
            4.0,
            0.001_953_125,
            0.5,
            crate::gxm::half_to_f32(crate::gxm::f32_to_half(1.0 / 3.0)),
            0.0,
            16.0,
            1.0 / 16384.0,
            1.0
        ]
    );
    assert!(descriptor_is_wide(0x9a));
    assert!(descriptor_is_wide(0x1a));
    assert!(descriptor_is_wide(0x0b));
    assert!(!descriptor_is_wide(0x0c));
    assert!(!descriptor_is_wide(0x0e));
}

#[test]
fn a_float_target_sample_needs_its_whole_readback() {
    // The logged neighbour: a 720x408 F16F16F16F16 surface
    // at stride 736, sampled as 720 RGBA16F texels at a
    // tight row. Its attachment is eight bytes a texel, so
    // the readback the sample reconstructs from is the
    // whole 2,350,080 bytes; half of it, the size a
    // four-byte assumption allocated, is not its surface.
    let tex = byte_view(0x8aa0_9e00, 720, 408, 0x1b, 0, 5760);
    assert!(exact_sample(
        &tex, 0x8aa0_9e00, 720, 408, 736, 0x0100_0000, false
    ));
    let readback: Vec<u8> = (0..720 * 408 * 8).map(|i| (i * 3 + 1) as u8).collect();
    let bytes = target_sample_bytes(
        &tex,
        0x8aa0_9e00,
        720,
        408,
        736,
        0x0100_0000,
        false,
        &readback,
    )
    .expect("whole readback");
    // The descriptor's tight rows walk the guest pitch:
    // row one reads the first row's padding as zero, then
    // the second row, as the single-surface spelling has.
    assert_eq!(&bytes[..5760], &readback[..5760]);
    assert!(bytes[5760..5760 + 128].iter().all(|byte| *byte == 0));
    assert_eq!(&bytes[5760 + 128..5760 * 2], &readback[5760..5760 + 5632]);
    assert!(target_sample_bytes(
        &tex,
        0x8aa0_9e00,
        720,
        408,
        736,
        0x0100_0000,
        false,
        &readback[..720 * 408 * 4],
    )
    .is_none());
}

#[test]
fn exact_target_sample_accepts_the_descriptor_the_builder_builds() {
    let tex = builder_word_view();
    // The F32F32 surface it views: 720x408 at stride 720,
    // eight guest bytes a pixel, so its guest pitch and the
    // texture's row are the same 5760 bytes.
    assert!(exact_sample(
        &tex,
        0x8ac5_fec0,
        720,
        408,
        720,
        0x1100_0000,
        false
    ));
    // The same view at a padded pitch against a surface
    // pitch that holds its span: the descriptor's rows run
    // at their own pitch through the guest byte space, and
    // reconstruction maps each byte to the surface row and
    // column it names.
    let mut padded = tex.clone();
    padded.row_bytes = 8192;
    padded.raw.as_mut().expect("raw").src_levels[0].blocks_x = 8192 / 4;
    assert!(exact_sample(
        &padded,
        0x8ac5_fec0,
        720,
        408,
        1024,
        0x1100_0000,
        false
    ));
    // Against the tighter surface pitch the same padded
    // descriptor spans past the surface and one guest row:
    // its later rows name memory the target does not hold,
    // so it refuses rather than inventing zeroes for them.
    assert!(!exact_sample(
        &padded,
        0x8ac5_fec0,
        720,
        408,
        720,
        0x1100_0000,
        false
    ));
    assert!(exact_sample(
        &tex,
        0x8ac5_fec0,
        720,
        408,
        1024,
        0x1100_0000,
        false
    ));
    // The two spellings a phone log refused whole: the
    // second word of the same G-buffer at base+4, spelled
    // S8S8S8S8, and the float view at a tight row against
    // the surface's padded guest pitch.
    let mut word = tex.clone();
    word.data_addr += 4;
    word.base_format = 0x0d;
    assert!(exact_sample(
        &word,
        0x8ac5_fec0,
        720,
        408,
        720,
        0x1100_0000,
        false
    ));
    let mut float = tex.clone();
    float.width = 720;
    float.texel = TexelSeam::Rgba16Float;
    float.base_format = 0x1b;
    float.raw = None;
    assert!(exact_sample(
        &float,
        0x8ac5_fec0,
        720,
        408,
        736,
        0x0100_0000,
        false
    ));
    // Past the slack, or wider in bytes than the surface, is
    // another allocation, not this target.
    let mut far = word.clone();
    far.data_addr += TARGET_SAMPLE_SLACK;
    assert!(!exact_sample(
        &far,
        0x8ac5_fec0,
        720,
        408,
        720,
        0x1100_0000,
        false
    ));
    // A raw payload spelling anything but the identity
    // linear layout refuses: Morton addressing, a channel
    // permutation, or a block codec would each read the
    // surface's bytes as different texels.
    for mutate in [
        (|tex: &mut GxmTexture| {
            tex.raw.as_mut().expect("raw").src_levels[0].swizzled = true;
        }) as fn(&mut GxmTexture),
        |tex: &mut GxmTexture| tex.raw.as_mut().expect("raw").swizzle = 1,
        |tex: &mut GxmTexture| {
            tex.raw.as_mut().expect("raw").codec = Some(SourceCodec::Bc { base_format: 0x85 });
        },
        |tex: &mut GxmTexture| tex.raw.as_mut().expect("raw").src_levels[0].blocks_x = 720,
    ] {
        let mut bound = tex.clone();
        mutate(&mut bound);
        assert!(!exact_sample(
            &bound,
            0x8ac5_fec0,
            720,
            408,
            720,
            0x1100_0000,
            false
        ));
    }
    // Substitution replaces the guest-byte payloads with
    // the rendered image: nothing downstream may expand
    // the stale guest bytes the raw plan still names.
    let mut draw = textured_draw(2, 0.25, 0.75);
    Arc::make_mut(&mut draw.gxp.as_mut().expect("gxp").textures)[0].tex = tex;
    let mut composite = scene(vec![draw]);
    composite.target.as_mut().expect("target").data_addr = 0x3000;
    let rendered = [GxmChainTarget {
        data_addr: 0x8ac5_fec0,
        width: 720,
        height: 408,
        stride_px: 720,
        format: 0x1100_0000,
        gamma: false,
        raw_msaa: false,
        rgba: vec![7; 720 * 408 * 8].into(),
        depth_writeback: Vec::new(),
        final_image: None,
    }];
    let substituted =
        substitute_cpu(&composite, &rendered, &[true], &mut RetainedTargets::new())
            .expect("exact");
    let tex = &substituted.draws[0]
        .gxp
        .as_ref()
        .expect("gxp")
        .textures[0]
        .tex;
    assert!(tex.raw.is_none());
    assert!(tex.compressed.is_none());
    assert!(tex.planar_yuv.is_none());
    assert_eq!(tex.rgba.len(), 1440 * 408 * 4);
    assert!(tex.rgba.iter().all(|byte| *byte == 7));
    assert_eq!(tex.row_bytes, 5760);
}

#[test]
fn target_sample_bytes_reconstructs_offset_and_padded_views() {
    // A 4x2 raw64 surface, tight rows of 32 bytes.
    let readback: Vec<u8> = (0..64).collect();
    let mut word = builder_word_view();
    word.data_addr = 0x1004;
    word.width = 8;
    word.height = 2;
    word.base_format = 0x0d;
    word.row_bytes = 32;
    let raw = word.raw.as_mut().expect("raw");
    raw.width = 8;
    raw.height = 2;
    raw.src_levels[0].width = 8;
    raw.src_levels[0].height = 2;
    raw.src_levels[0].blocks_x = 8;
    raw.src_levels[0].blocks_y = 2;
    raw.src_levels[0].padded_x = 8;
    raw.src_levels[0].padded_y = 2;
    // At base+4 each row is the surface row shifted one
    // texel, its last texel the next row's first word; the
    // final texel lies past the surface and reads zero.
    // S8S8S8S8 lanes are signed: the reconstruction is
    // half texels of the snorm values, never the raw
    // bytes a byte view would permute.
    let bytes = target_sample_bytes(&word, 0x1000, 4, 2, 4, 0x1100_0000, false, &readback)
        .expect("word view");
    assert_eq!(bytes.len(), 8 * 2 * 8);
    let lane = |i: usize| {
        vitars_platform::gpu::half_to_f32(u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]))
    };
    assert!((lane(0) - 4.0 / 127.0).abs() < 0.001);
    assert!((lane(3) - 7.0 / 127.0).abs() < 0.001);
    assert!(bytes[bytes.len() - 8..].iter().all(|b| *b == 0));
    // The float view at a tight row against a padded guest
    // pitch (stride 5, pitch 40): its second row reads the
    // first row's padding as zero, then the second row.
    let mut float = word.clone();
    float.data_addr = 0x1000;
    float.width = 4;
    float.texel = TexelSeam::Rgba16Float;
    float.base_format = 0x1b;
    float.raw = None;
    let bytes = target_sample_bytes(&float, 0x1000, 4, 2, 5, 0x0100_0000, false, &readback)
        .expect("float view");
    let mut expected: Vec<u8> = (0..32).collect();
    expected.extend([0; 8]);
    expected.extend(32..56);
    assert_eq!(bytes, expected);
}

/// A descriptor over `addr` with the builder's fields,
/// spelled as the arguments name it and carrying no raw
/// plan: the shapes the byte-space reconstruction serves
/// beyond the identity word view.
fn byte_view(
    addr: u32,
    width: u32,
    height: u32,
    base_format: u32,
    swizzle: u32,
    row_bytes: u32,
) -> GxmTexture {
    let mut tex = builder_word_view();
    tex.data_addr = addr;
    tex.width = width;
    tex.height = height;
    tex.base_format = base_format;
    tex.swizzle = swizzle;
    tex.row_bytes = row_bytes;
    tex.texel = match base_format {
        0x1b => TexelSeam::Rgba16Float,
        0x1e => TexelSeam::Rg32Float,
        _ => TexelSeam::Rgba8,
    };
    tex.raw = None;
    tex
}

#[test]
fn target_sample_bytes_reconstructs_the_logged_shapes() {
    // A 720x408 U2F10F10F10 target sampled as its own
    // texture form: the guest pixel is four bytes under an
    // eight-byte float attachment, so the identity readback
    // could never spell it. The attachment holds
    // (x parity, 1/2, 1/4, 1) in halves; the packed guest
    // word decodes back to those values as half texels.
    let tex = byte_view(0x8a7c_0000, 720, 408, 0x9a, 0, 2880);
    assert!(exact_sample(
        &tex, 0x8a7c_0000, 720, 408, 720, 0x4100_0000, false
    ));
    let mut readback = Vec::with_capacity(720 * 408 * 8);
    for _y in 0..408 {
        for x in 0..720 {
            let r: u16 = if x % 2 == 0 { 0x3c00 } else { 0 };
            for half in [r, 0x3800, 0x3400, 0x3c00] {
                readback.extend_from_slice(&half.to_le_bytes());
            }
        }
    }
    let bytes = target_sample_bytes(
        &tex, 0x8a7c_0000, 720, 408, 720, 0x4100_0000, false, &readback,
    )
    .expect("packed float view");
    let mut expected = Vec::with_capacity(720 * 408 * 8);
    for _y in 0..408 {
        for x in 0..720 {
            let r: u16 = if x % 2 == 0 { 0x3c00 } else { 0 };
            for half in [r, 0x3800, 0x3400, 0x3c00] {
                expected.extend_from_slice(&half.to_le_bytes());
            }
        }
    }
    assert_eq!(bytes, expected);

    // The same packed-float view at quarter extent with
    // written guest bytes: an earlier pass in this chain
    // rendered the surface, so the chain proves which
    // surface the address names and the stale guest bytes
    // (a previous frame's writeback) do not refuse it.
    let mut tex = byte_view(0x8b22_27c0, 180, 102, 0x9a, 0, 736);
    tex.guest_bytes_unwritten = false;
    assert!(exact_sample(
        &tex, 0x8b22_27c0, 180, 102, 184, 0x4100_0000, false
    ));

    // A 360x204 U8 target sampled as U8 with selector 1
    // (000R): one guest byte a pixel under a four-byte
    // attachment, the value in red and zero elsewhere.
    // Only the attachment's red channel is the guest byte;
    // the other channels are not part of the surface.
    let tex = byte_view(0x8b21_08c0, 360, 204, 0x00, 0x1000, 360);
    assert!(exact_sample(
        &tex, 0x8b21_08c0, 360, 204, 360, 0x8080_0000, false
    ));
    let mut readback = Vec::with_capacity(360 * 204 * 4);
    for y in 0..204u32 {
        for x in 0..360u32 {
            readback.extend_from_slice(&[((x + y) % 256) as u8, 9, 9, 9]);
        }
    }
    let bytes = target_sample_bytes(
        &tex, 0x8b21_08c0, 360, 204, 360, 0x8080_0000, false, &readback,
    )
    .expect("single channel view");
    let mut expected = Vec::with_capacity(360 * 204 * 4);
    for y in 0..204u32 {
        for x in 0..360u32 {
            expected.extend_from_slice(&[((x + y) % 256) as u8, 0, 0, 0]);
        }
    }
    assert_eq!(bytes, expected);
}

#[test]
fn target_sample_bytes_crosses_texel_widths_and_swizzles() {
    // Wider descriptor texels than guest pixels: an 8x2 U8
    // surface read as 2x2 U8U8U8U8, each texel four
    // consecutive guest bytes.
    let tex = byte_view(0x1000, 2, 2, 0x0c, 0, 8);
    let readback: Vec<u8> = (1..=16).flat_map(|v| [v, 0, 0, 255]).collect();
    let bytes = target_sample_bytes(&tex, 0x1000, 8, 2, 8, 0x8080_0000, false, &readback)
        .expect("wide view");
    assert_eq!(
        bytes,
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
    );
    // Narrower descriptor texels: a 2x1 U8U8U8U8 surface
    // read as 8x1 U8 RRRR, each guest byte its own texel.
    let tex = byte_view(0x1000, 8, 1, 0x00, 3 << 12, 8);
    let readback = vec![10, 20, 30, 40, 50, 60, 70, 80];
    let bytes = target_sample_bytes(&tex, 0x1000, 2, 1, 2, 0, false, &readback)
        .expect("narrow view");
    let expected: Vec<u8> = [10, 20, 30, 40, 50, 60, 70, 80]
        .iter()
        .flat_map(|v| [*v, *v, *v, *v])
        .collect();
    assert_eq!(bytes, expected);
    // SWIZZLE4 permutes the decoded lanes: selector 1
    // (ARGB) swaps red and blue of the guest bytes.
    let tex = byte_view(0x1000, 2, 1, 0x0c, 1 << 12, 8);
    let bytes = target_sample_bytes(&tex, 0x1000, 2, 1, 2, 0, false, &readback)
        .expect("swizzled view");
    assert_eq!(bytes, [30, 20, 10, 40, 70, 60, 50, 80]);
    // The colour selector permutes the guest bytes the
    // other way: an ARGB surface's memory is BGRA order,
    // so its own texture form reads the rendered colour
    // and the ABGR form reads it swapped.
    let readback = vec![10, 20, 30, 40];
    let argb = 0x0010_0000;
    let tex = byte_view(0x1000, 1, 1, 0x0c, 1 << 12, 4);
    let bytes = target_sample_bytes(&tex, 0x1000, 1, 1, 1, argb, false, &readback)
        .expect("argb surface, argb view");
    assert_eq!(bytes, [10, 20, 30, 40]);
    let tex = byte_view(0x1000, 1, 1, 0x0c, 0, 4);
    let bytes = target_sample_bytes(&tex, 0x1000, 1, 1, 1, argb, false, &readback)
        .expect("argb surface, abgr view");
    assert_eq!(bytes, [30, 20, 10, 40]);
    // The three-byte surface: U8U8U8 at a 12-byte guest
    // pitch, sampled as its own texture form.
    let tex = byte_view(0x1000, 4, 2, 0x98, 0, 12);
    let readback: Vec<u8> = (0..8).flat_map(|i| [i * 3, i * 3 + 1, i * 3 + 2, 9]).collect();
    let bytes =
        target_sample_bytes(&tex, 0x1000, 4, 2, 4, 0x1000_0000, false, &readback)
            .expect("three byte view");
    let expected: Vec<u8> = (0..8).flat_map(|i| [i * 3, i * 3 + 1, i * 3 + 2, 255]).collect();
    assert_eq!(bytes, expected);
    // A descriptor taller than the surface whose span
    // still fits: the row past the surface reads zero.
    let tex = byte_view(0x1000, 8, 5, 0x0c, 0, 32);
    let readback = vec![7u8; 8 * 4 * 4];
    let bytes = target_sample_bytes(&tex, 0x1000, 8, 4, 8, 0, false, &readback)
        .expect("taller view");
    assert_eq!(&bytes[..8 * 4 * 4], &readback[..]);
    assert!(bytes[8 * 4 * 4..].iter().all(|byte| *byte == 0));
    // Any byte offset within the slack, not only a texel
    // boundary: one byte into the surface.
    let tex = byte_view(0x1001, 1, 1, 0x0c, 0, 4);
    let bytes = target_sample_bytes(&tex, 0x1000, 2, 1, 2, 0, false, &[10, 20, 30, 40, 50, 60, 70, 80])
        .expect("offset view");
    assert_eq!(bytes, [20, 30, 40, 50]);
}

#[test]
fn exact_target_sample_refuses_what_reconstruction_cannot_honour() {
    // The base spelling every mutation breaks: 8x4
    // U8U8U8U8 over the same surface.
    let base = byte_view(0x1000, 8, 4, 0x0c, 0, 32);
    assert!(exact_sample(&base, 0x1000, 8, 4, 8, 0, false));
    for mutate in [
        // A cube, a pitch under the tight row.
        (|tex: &mut GxmTexture| tex.faces = 6) as fn(&mut GxmTexture),
        |tex: &mut GxmTexture| tex.row_bytes = 16,
        // A span past the surface and one guest row.
        |tex: &mut GxmTexture| tex.height = 6,
        // Block, paletted, planar and unknown descriptor
        // formats are not a byte space.
        |tex: &mut GxmTexture| tex.base_format = 0x85,
        |tex: &mut GxmTexture| tex.base_format = 0x94,
        |tex: &mut GxmTexture| tex.base_format = 0x90,
        |tex: &mut GxmTexture| tex.base_format = 0x20,
        // A seam the builder never decodes the format onto.
        |tex: &mut GxmTexture| tex.texel = TexelSeam::Rgba16Float,
        |tex: &mut GxmTexture| {
            tex.base_format = 0x1b;
            tex.row_bytes = 64;
        },
        |tex: &mut GxmTexture| {
            tex.base_format = 0x1e;
            tex.texel = TexelSeam::Rg32Float;
            tex.swizzle = 1 << 12;
            tex.row_bytes = 64;
        },
    ] {
        let mut bound = base.clone();
        mutate(&mut bound);
        assert!(
            !exact_sample(&bound, 0x1000, 8, 4, 8, 0, false),
            "format {:#x} faces {} row {} height {}",
            bound.base_format,
            bound.faces,
            bound.row_bytes,
            bound.height
        );
    }
    // An unknown colour format has no guest layout to
    // encode into.
    assert!(!exact_sample(
        &base, 0x1000, 8, 4, 8, 0x2000_0000, false
    ));
    // The slack's edge: a 1x1 view a full slack into a
    // surface that holds it is exact, and one byte
    // further is exact too - the surface's tight row
    // covers it, and coverage is its own witness. Past
    // the surface's tight rows whole, a far view refuses:
    // the grace past the end belongs to the anchored
    // spelling alone.
    let mut edge = byte_view(0x1000 + TARGET_SAMPLE_SLACK, 1, 1, 0x00, 0, 1);
    assert!(exact_sample(
        &edge, 0x1000, 720, 408, 720, 0x1100_0000, false
    ));
    edge.data_addr += 1;
    assert!(exact_sample(
        &edge, 0x1000, 720, 408, 720, 0x1100_0000, false
    ));
    edge.data_addr = 0x1000 + 720 * 408 * 8;
    assert!(!exact_sample(
        &edge, 0x1000, 720, 408, 720, 0x1100_0000, false
    ));
    // A raw plan carrying the descriptor's own selector is
    // the builder's identity plan; one carrying another
    // selector would permute differently and refuses.
    let mut swizzled = byte_view(0x1000, 8, 4, 0x0c, 1 << 12, 32);
    swizzled.raw = Some(GpuRawExpand {
        src: vec![0; 32 * 4].into(),
        width: 8,
        height: 4,
        levels: 1,
        swizzle: 1,
        src_levels: vec![SrcLevel {
            byte_offset: 0,
            width: 8,
            height: 4,
            blocks_x: 8,
            blocks_y: 4,
            padded_x: 8,
            padded_y: 4,
            swizzled: false,
        }],
        codec: None,
    });
    assert!(exact_sample(&swizzled, 0x1000, 8, 4, 8, 0, false));
    swizzled.raw.as_mut().expect("raw").swizzle = 0;
    assert!(!exact_sample(&swizzled, 0x1000, 8, 4, 8, 0, false));
}

#[test]
fn a_plane_shaped_colour_sample_substitutes_its_target() {
    // The logged single-channel shape in a chain: a U8
    // descriptor is the stencil plane's shape too, but at
    // the colour target's own address it names that
    // surface, and substitution must claim it there rather
    // than leaving it for a depth conversion that holds
    // no such plane.
    let mut textured = textured_draw(2, 0.25, 0.75);
    let tex = &mut Arc::make_mut(&mut textured.gxp.as_mut().expect("gxp").textures)[0].tex;
    tex.data_addr = 0x1000;
    tex.width = 8;
    tex.height = 4;
    tex.base_format = 0x00;
    tex.swizzle = 0x1000;
    tex.row_bytes = 8;
    tex.rgba = Texels::ready(vec![0; 8 * 4 * 4]);
    tex.guest_bytes_unwritten = true;
    tex.raw = None;
    tex.compressed = None;
    tex.planar_yuv = None;
    let mut composite = scene(vec![textured]);
    composite.target.as_mut().expect("target").data_addr = 0x3000;
    let mut first = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    first.target.as_mut().expect("target").format = 0x8080_0000;
    assert_eq!(chain_verdict(&[first, composite.clone()]), Ok(()));
    let rendered = [GxmChainTarget {
        data_addr: 0x1000,
        width: 8,
        height: 4,
        stride_px: 8,
        format: 0x8080_0000,
        gamma: false,
        raw_msaa: false,
        rgba: (0..32).flat_map(|v| [v, 9, 9, 9]).collect::<Vec<u8>>().into(),
        depth_writeback: Vec::new(),
        final_image: None,
    }];
    let substituted =
        substitute_cpu(&composite, &rendered, &[true], &mut RetainedTargets::new())
            .expect("exact");
    let tex = &substituted.draws[0]
        .gxp
        .as_ref()
        .expect("gxp")
        .textures[0]
        .tex;
    assert!(!tex.guest_bytes_unwritten);
    let expected: Vec<u8> = (0..32).flat_map(|v| [v, 0, 0, 0]).collect();
    assert_eq!(&tex.rgba[..], &expected[..]);
    // The same descriptor at another address tight-touches
    // the live colour away from its base: it reads those
    // bytes, not a plane, and substitution refuses rather
    // than leaving it to a depth conversion that would
    // bind a surface they replaced.
    let mut plane = composite;
    Arc::make_mut(&mut plane.draws[0].gxp.as_mut().expect("gxp").textures)[0]
        .tex
        .data_addr = 0x1010;
    assert_eq!(
        substitute_cpu(&plane, &rendered, &[true], &mut RetainedTargets::new()).map(|_| ()),
        Err(IneligibleReason::Texture)
    );
}

#[test]
fn depth_sampling_shape_and_conversion_are_exact() {
    // A reader naming the writer's planes by exact descriptor.
    let plane_draw = |addr: u32, base_format: u32, selector: u32, row_bytes: u32| {
        let mut draw = textured_draw(2, 0.0, 1.0);
        let tex = &mut Arc::make_mut(&mut draw.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = addr;
        tex.width = 8;
        tex.height = 4;
        tex.rgba = Texels::ready(vec![0; 8 * 4 * 4]);
        tex.guest_bytes_unwritten = true;
        tex.base_format = base_format;
        tex.swizzle = selector << 12;
        tex.row_bytes = row_bytes;
        draw
    };
    let reader = |draw: GxmDraw| {
        let mut scene = scene(vec![draw]);
        scene.target.as_mut().expect("target").data_addr = 0x3000;
        scene
    };
    let mut writer = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    writer.depth_addr = 0x4000;
    writer.stencil_addr = 0x5000;
    // F32 and F32M depth, X8U24 depth-stencil, a U16
    // depth plane (the D16 surface's own spelling) and
    // a U8 stencil plane each sample exactly.
    for (addr, base, selector, row) in [
        (0x4000, 0x12, 0, 32),
        (0x4000, 0x13, 5, 32),
        (0x4000, 0x15, 1, 32),
        (0x4000, 0x09, 0, 16),
        (0x4000, 0x09, 5, 16),
        (0x5000, 0x00, 5, 8),
    ] {
        assert_eq!(
            chain_verdict(&[
                writer.clone(),
                reader(plane_draw(addr, base, selector, row))
            ]),
            Ok(()),
            "base {base:#x} selector {selector}"
        );
    }
    // A padded pitch is the plane's own stride spelling: the
    // guest rows carry padding the tight converted image
    // replaces, so the texel grid is still exact. Written
    // guest bytes do not refuse a sample of a plane an
    // earlier pass in this chain wrote: the chain itself
    // proves which surface the address names, whatever an
    // earlier frame or allocation left in guest memory.
    for mutate in [
        (|tex: &mut GxmTexture| tex.guest_bytes_unwritten = false) as fn(&mut GxmTexture),
        |tex: &mut GxmTexture| tex.row_bytes = 64,
    ] {
        let mut bound = plane_draw(0x4000, 0x15, 1, 32);
        mutate(&mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex);
        assert_eq!(
            chain_verdict(&[writer.clone(), reader(bound)]),
            Ok(())
        );
    }
    // The U16 spelling alike: written guest bytes and a
    // padded pitch both keep the exact sample.
    for mutate in [
        (|tex: &mut GxmTexture| tex.guest_bytes_unwritten = false) as fn(&mut GxmTexture),
        |tex: &mut GxmTexture| tex.row_bytes = 32,
    ] {
        let mut bound = plane_draw(0x4000, 0x09, 0, 16);
        mutate(&mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex);
        assert_eq!(
            chain_verdict(&[writer.clone(), reader(bound)]),
            Ok(())
        );
    }
    // Every inexact spelling refuses whole: gamma decode, a
    // mip chain, a cube, a pitch narrower than the extent,
    // an unestablished X8U24 selector, another extent, and
    // a colour format at the plane.
    for mutate in [
        (|tex: &mut GxmTexture| tex.gamma = true) as fn(&mut GxmTexture),
        |tex: &mut GxmTexture| tex.levels = 2,
        |tex: &mut GxmTexture| tex.faces = 6,
        |tex: &mut GxmTexture| tex.row_bytes = 16,
        |tex: &mut GxmTexture| tex.height = 2,
        |tex: &mut GxmTexture| tex.base_format = 0x0c,
    ] {
        let mut bound = plane_draw(0x4000, 0x12, 0, 32);
        mutate(&mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex);
        assert_eq!(
            chain_verdict(&[writer.clone(), reader(bound)]),
            Err(IneligibleReason::Texture)
        );
    }
    assert_eq!(
        chain_verdict(&[writer.clone(), reader(plane_draw(0x4000, 0x15, 2, 32))]),
        Err(IneligibleReason::Texture)
    );
    // A U16 pitch under its tight row is no plane sample.
    assert_eq!(
        chain_verdict(&[writer.clone(), reader(plane_draw(0x4000, 0x09, 0, 8))]),
        Err(IneligibleReason::Texture)
    );
    // The plane address inside the writer's colour range
    // still samples the plane: exact depth identity is
    // judged before the colour range that contains it.
    let mut beside = writer.clone();
    beside.depth_addr = 0x1040;
    assert_eq!(
        chain_verdict(&[beside, reader(plane_draw(0x1040, 0x12, 0, 32))]),
        Ok(())
    );
    // Colour and depth at one address is ambiguous and
    // refuses, whichever image the binding meant.
    let mut aliased = writer.clone();
    aliased.depth_addr = 0x1000;
    assert_eq!(
        chain_verdict(&[aliased, reader(plane_draw(0x1000, 0x12, 0, 32))]),
        Err(IneligibleReason::Texture)
    );
    // The spec table itself: plane, format and selector are
    // read off the descriptor, nothing else.
    let bound = plane_draw(0x5000, 0x00, 7, 8);
    assert_eq!(
        depth_sample_shape(&bound.gxp.as_ref().expect("gxp").textures[0].tex, true),
        Some(DepthSampleSpec {
            plane: DepthPlane::Stencil,
            base_format: 0x00,
            selector: 7,
        })
    );
    // Every conversion shader translates, and the routing
    // spells the guest texel: SWIZZLE1 for the single lanes,
    // SD/DS over a 24-bit depth for X8U24, and SWIZZLE1
    // over a 16-bit depth for U16.
    for (plane, base, selector, routing) in [
        (DepthPlane::Depth, 0x12, 0, "vec4<f32>(d, 0.0, 0.0, 1.0)"),
        (DepthPlane::Depth, 0x13, 5, "vec4<f32>(d, d, d, 1.0)"),
        (DepthPlane::Depth, 0x09, 0, "vec4<f32>(d16, 0.0, 0.0, 1.0)"),
        (DepthPlane::Depth, 0x09, 5, "vec4<f32>(d16, d16, d16, 1.0)"),
        (DepthPlane::Depth, 0x15, 0, "vec4<f32>(s, d24, 0.0, 1.0)"),
        (DepthPlane::Depth, 0x15, 1, "vec4<f32>(d24, s, 0.0, 1.0)"),
        (DepthPlane::Stencil, 0x00, 6, "vec4<f32>(0.0, 0.0, 0.0, s)"),
    ] {
        let spec = DepthSampleSpec {
            plane,
            base_format: base,
            selector,
        };
        assert_eq!(depth_convert_routing(spec), routing);
        assert!(
            wgsl_to_spirv(&depth_convert_wgsl(spec, 1, false)).is_ok(),
            "conversion for base {base:#x} selector {selector} translates"
        );
    }
}

#[test]
fn sampled_depth_lookup_and_invalidation_are_exact() {
    let format = vk::Format::D32_SFLOAT_S8_UINT;
    let key = depth_key(0x4000, 8, 4, format);
    let mut destroyed: Vec<u32> = Vec::new();
    let mut sampled: DepthStore<u32> = DepthStore::new();
    let mut pending: DepthStore<u32> = DepthStore::new();
    let mut committed: DepthStore<u32> = DepthStore::new();
    let mut retained = RetainedTargets::new();
    committed.record(key, 0x5000, 3, 256, &mut |p| destroyed.push(p));
    pending.stage(key, 0x5000, 2, 256, &mut |p| destroyed.push(p));
    sampled.stage(key, 0x5000, 1, 256, &mut |p| destroyed.push(p));
    // Newest first: the sampled surface, then the staged
    // store, then the committed one, by either plane.
    for plane in [DepthPlane::Depth, DepthPlane::Stencil] {
        let addr = if plane == DepthPlane::Depth {
            0x4000
        } else {
            0x5000
        };
        assert_eq!(
            depth_sample_lookup(&sampled, &pending, &committed, addr, 8, 4, plane)
                .map(|(source, _, payload)| (source, *payload)),
            Some((DepthSampleSource::Sampled, 1))
        );
    }
    // Another extent at the plane is another surface.
    assert_eq!(
        depth_sample_lookup(
            &sampled,
            &pending,
            &committed,
            0x4000,
            4,
            4,
            DepthPlane::Depth
        ),
        None
    );
    sampled.discard(&mut |p| destroyed.push(p));
    assert_eq!(
        depth_sample_lookup(
            &sampled,
            &pending,
            &committed,
            0x4000,
            8,
            4,
            DepthPlane::Depth
        )
        .map(|(source, _, payload)| (source, *payload)),
        Some((DepthSampleSource::Pending, 2))
    );
    // A colour write over the stencil plane alone retires
    // every store's surface, so no older depth resurrects
    // behind the plane the colour replaced.
    colour_written(
        &mut pending,
        &mut committed,
        &mut sampled,
        &mut retained,
        0x5000,
        32,
        None,
        None,
        &mut |p| destroyed.push(p),
        &mut |_| {},
    );
    assert_eq!(
        depth_sample_lookup(
            &sampled,
            &pending,
            &committed,
            0x4000,
            8,
            4,
            DepthPlane::Depth
        ),
        None
    );
    // Keeping a surface for a sample does not retire the
    // committed hand-off at its address, and a later store
    // retires the sampled surface it supersedes.
    committed.record(key, 0x5000, 3, 256, &mut |p| destroyed.push(p));
    sampled.stage(key, 0x5000, 1, 256, &mut |p| destroyed.push(p));
    assert_eq!(committed.peek(&key), Some(&3));
    stage_depth(
        &mut pending,
        &mut committed,
        &mut sampled,
        &mut retained,
        key,
        0x5000,
        4,
        256,
        &mut |p| destroyed.push(p),
        &mut |_| {},
    );
    assert_eq!(sampled.peek(&key), None);
    assert_eq!(
        depth_sample_lookup(
            &sampled,
            &pending,
            &committed,
            0x5000,
            8,
            4,
            DepthPlane::Stencil
        )
        .map(|(source, _, payload)| (source, *payload)),
        Some((DepthSampleSource::Pending, 4))
    );
}

#[test]
fn conversion_predicates_are_exact_or_cpu() {
    let surface = |addr: u32, width: u32, height: u32, stride_px: u32, format: u32| TargetSurface {
        addr,
        width,
        height,
        stride_px,
        format,
        gamma: false,
    };
    // A float surface in its own form converts, at a tight
    // or padded pitch, carrying both selectors into the
    // spelling the shader routes by.
    let tex = byte_view(0x1000, 8, 4, 0x9a, 0, 32);
    assert_eq!(
        convert_spec(&tex, &surface(0x1000, 8, 4, 8, 0x4100_0000)),
        Some(ColourConvertSpec {
            surface_base: 0x4100_0000,
            colour_selector: 0,
            descriptor_base: 0x9a,
            descriptor_selector: 0,
            float_source: true,
            src_offset: (0, 0),
            byte_map: [0; 4],
            float_output: false,
        })
    );
    let padded = byte_view(0x1000, 8, 4, 0x9a, 0, 40);
    assert!(convert_spec(&padded, &surface(0x1000, 8, 4, 10, 0x4100_0000)).is_some());
    let selected = byte_view(0x1000, 8, 4, 0x9a, 1 << 12, 32);
    assert_eq!(
        convert_spec(&selected, &surface(0x1000, 8, 4, 8, 0x4110_0000)),
        Some(ColourConvertSpec {
            surface_base: 0x4100_0000,
            colour_selector: 1,
            descriptor_base: 0x9a,
            descriptor_selector: 1,
            float_source: true,
            src_offset: (0, 0),
            byte_map: [0; 4],
            float_output: false,
        })
    );
    // An offset or pitch that is no translated window
    // still converts as a byte-space map where anchored;
    // a declared mip chain converts where the converted
    // image can generate it, judged apart, and a square
    // extent converts whole, planning replicating it
    // over a cube sampler's layers.
    let mut offset = tex.clone();
    offset.data_addr += 4;
    assert_eq!(
        convert_spec(&offset, &surface(0x1000, 8, 4, 8, 0x4100_0000))
            .map(|spec| (spec.src_offset, spec.byte_map)),
        Some(((1, 0), [8, 8, 8, 4]))
    );
    let wrong_pitch = byte_view(0x1000, 8, 4, 0x9a, 0, 36);
    assert_eq!(
        convert_spec(&wrong_pitch, &surface(0x1000, 8, 4, 8, 0x4100_0000))
            .map(|spec| spec.byte_map),
        Some([9, 8, 8, 4])
    );
    // The logged gameplay materialisation: a 360x204
    // tight-row 0x9a descriptor over its own 360x204
    // surface at stride 384, format 0x41000000. It paid
    // a fence wait and CPU overlay every chain; the
    // byte map converts it on the GPU instead.
    let logged = byte_view(0x8b1b_c8c0, 360, 204, 0x9a, 0, 1440);
    assert_eq!(
        convert_spec(&logged, &surface(0x8b1b_c8c0, 360, 204, 384, 0x4100_0000))
            .map(|spec| (spec.src_offset, spec.byte_map, spec.float_source)),
        Some(((0, 0), [360, 384, 360, 204], true))
    );
    // Unanchored byte drift keeps the reconstruction:
    // padding bytes past the slack are not proven zero.
    let mut drifted = logged.clone();
    drifted.data_addr += 8192;
    assert!(
        convert_spec(&drifted, &surface(0x8b1b_c8c0, 360, 204, 384, 0x4100_0000)).is_none()
    );
    let mut mips = tex.clone();
    mips.levels = 2;
    assert!(convert_spec(&mips, &surface(0x1000, 8, 4, 8, 0x4100_0000)).is_some());
    // The chain judgement apart: the half image this
    // wide spelling writes generates where the device
    // blits it, and keeps the CPU reconstruction where
    // it cannot or the image is another format.
    let blits = ConvertSupport {
        mip_half: true,
        ..ConvertSupport::default()
    };
    assert_eq!(
        convert_chain_levels(&mips, vk::Format::R16G16B16A16_SFLOAT, blits),
        Some(2)
    );
    assert_eq!(
        convert_chain_levels(
            &mips,
            vk::Format::R16G16B16A16_SFLOAT,
            ConvertSupport::default()
        ),
        None
    );
    assert_eq!(
        convert_chain_levels(&mips, vk::Format::R8G8B8A8_UNORM, blits),
        None
    );
    let square = byte_view(0x1000, 4, 4, 0x9a, 0, 16);
    assert!(convert_spec(&square, &surface(0x1000, 4, 4, 4, 0x4100_0000)).is_some());
    // A crossed spelling converts: the shader encodes the
    // surface's guest bytes and decodes the descriptor's,
    // whatever pair of formats names the one byte space.
    let crossed = byte_view(0x1000, 8, 4, 0x1a, 0, 32);
    assert_eq!(
        convert_spec(&crossed, &surface(0x1000, 8, 4, 8, 0x4100_0000)),
        Some(ColourConvertSpec {
            surface_base: 0x4100_0000,
            colour_selector: 0,
            descriptor_base: 0x1a,
            descriptor_selector: 0,
            float_source: true,
            src_offset: (0, 0),
            byte_map: [0; 4],
            float_output: false,
        })
    );
    assert_eq!(
        convert_spec(&tex, &surface(0x1000, 8, 4, 8, 0x2100_0000)),
        Some(ColourConvertSpec {
            surface_base: 0x2100_0000,
            colour_selector: 0,
            descriptor_base: 0x9a,
            descriptor_selector: 0,
            float_source: true,
            src_offset: (0, 0),
            byte_map: [0; 4],
            float_output: false,
        })
    );
    // A byte-kind surface converts from its byte lanes: a
    // U8 surface under a U8 descriptor, and a packed
    // U5U6U5 surface under its own descriptor, neither of
    // which a view spells where the selector permutes.
    let single = byte_view(0x1000, 8, 4, 0x00, 0x1000, 8);
    assert_eq!(
        convert_spec(&single, &surface(0x1000, 8, 4, 8, 0x8080_0000)),
        Some(ColourConvertSpec {
            surface_base: 0x8080_0000,
            colour_selector: 0,
            descriptor_base: 0x00,
            descriptor_selector: 1,
            float_source: false,
            src_offset: (0, 0),
            byte_map: [0; 4],
            float_output: false,
        })
    );
    let packed = byte_view(0x1000, 8, 4, 0x05, 0, 16);
    assert_eq!(
        convert_spec(&packed, &surface(0x1000, 8, 4, 8, 0x3000_0000)),
        Some(ColourConvertSpec {
            surface_base: 0x3000_0000,
            colour_selector: 0,
            descriptor_base: 0x05,
            descriptor_selector: 0,
            float_source: false,
            src_offset: (0, 0),
            byte_map: [0; 4],
            float_output: false,
        })
    );

    // A SWIZZLE4 selector past 3 is the identity routing
    // the CPU decode spells, never selector 3's.
    let past = byte_view(0x1000, 8, 4, 0x0c, 5 << 12, 32);
    assert_eq!(
        convert_spec(&past, &surface(0x1000, 8, 4, 8, 0))
            .map(|spec| spec.descriptor_selector),
        Some(0)
    );
    // A half surface under a word descriptor keeps the
    // reconstruction: its NaN payload would not survive
    // the load and repack. Its own float descriptor
    // converts.
    let word = byte_view(0x1000, 8, 4, 0x09, 0, 16);
    assert!(convert_spec(&word, &surface(0x1000, 8, 4, 8, 0xF000_0000)).is_none());
    let half = byte_view(0x1000, 8, 4, 0x0b, 0, 16);
    assert!(convert_spec(&half, &surface(0x1000, 8, 4, 8, 0xF000_0000)).is_some());

    // The logged byte view: the reformatted surface's
    // pitch differs from the descriptor's, and that is the
    // shape the copies exist for.
    let mut word = builder_word_view();
    word.gamma = true;
    let raw = surface(0x8ac5_fec0, 720, 408, 720, 0x1100_0000);
    let mut reformatted = surface(0x8ac5_fec0, 720, 408, 720, 0);
    reformatted.gamma = true;
    let (parts, components, offset, texel_bytes) =
        byte_view_parts(&word, &[raw, reformatted]).expect("logged byte view");
    assert_eq!((offset, texel_bytes), (0, 4));
    assert_eq!(components, 0);
    assert_eq!(
        parts
            .iter()
            .map(|part| (part.index, part.guest_bpp, part.pitch_px, part.rows))
            .collect::<Vec<_>>(),
        [(0, 8, 720, 408), (1, 4, 720, 408)]
    );
    // A SWIZZLE4 selector rides the sample view's lane
    // permutation over the same copies.
    let mut selected = word.clone();
    selected.swizzle = 1 << 12;
    if let Some(raw) = &mut selected.raw {
        raw.swizzle = 1;
    }
    let (selected_parts, selected_components, _, _) =
        byte_view_parts(&selected, &[raw, reformatted]).expect("selected byte view");
    // Selector 1 routes [B, G, R, A], packed past the
    // identity routing's zero.
    assert_eq!(selected_components, 1 + (5 | 4 << 3 | 3 << 6 | 6 << 9));
    assert_eq!(selected_parts.len(), parts.len());
    // Under gamma a selector moving alpha has no byte
    // view: Vulkan decodes sRGB before the view
    // permutes, the overlay permutes bytes first. The
    // guest decode permutes the bytes itself and
    // samples through the sRGB view after, so it
    // spells the same copies whole. Selector 1 and a
    // past-3 identity selector stay exact as a byte
    // view under gamma.
    let mut gamma_two = word.clone();
    gamma_two.swizzle = 2 << 12;
    if let Some(raw) = &mut gamma_two.raw {
        raw.swizzle = 2;
    }
    assert!(byte_view_parts(&gamma_two, &[raw, reformatted]).is_none());
    assert!(guest_decode_parts(&gamma_two, &[raw, reformatted]).is_some());
    let mut gamma_one = word.clone();
    gamma_one.swizzle = 1 << 12;
    if let Some(raw) = &mut gamma_one.raw {
        raw.swizzle = 1;
    }
    assert_eq!(
        byte_view_parts(&gamma_one, &[raw, reformatted]).map(|(_, components, _, _)| components),
        Some(1 + (5 | 4 << 3 | 3 << 6 | 6 << 9))
    );
    let mut gamma_past = word.clone();
    gamma_past.swizzle = 6 << 12;
    if let Some(raw) = &mut gamma_past.raw {
        raw.swizzle = 6;
    }
    assert_eq!(
        byte_view_parts(&gamma_past, &[raw, reformatted]).map(|(_, components, _, _)| components),
        Some(0)
    );
    // The logged offset view: the descriptor starts four
    // bytes into the surfaces, so the copies land at the
    // surfaces' base and the upload reads the byte space
    // shifted by the offset. Spelled S8S8S8S8 the same
    // copies serve it, sampled as SNORM.
    let mut signed = word.clone();
    signed.data_addr += 4;
    signed.base_format = 0x0d;
    signed.texel = TexelSeam::Rgba16Float;
    signed.gamma = false;
    assert!(byte_view_parts(&signed, &[raw, reformatted]).is_some());
    let mut offset = word.clone();
    offset.data_addr += 4;
    offset.gamma = false;
    let (offset_parts, _, offset_at, _) =
        byte_view_parts(&offset, &[raw, reformatted]).expect("offset byte view");
    assert_eq!(offset_at, 4);
    assert_eq!(
        offset_parts
            .iter()
            .map(|part| (part.index, part.rows, part.shift))
            .collect::<Vec<_>>(),
        [(0, 408, 0), (1, 408, 0)]
    );
    // The logged half view: descriptor rows at the tight
    // pitch over a raw64 surface at a padded pitch, so
    // the copies land at the surface pitch and the upload
    // reads across its row padding; only the rows
    // starting inside the descriptor's byte space copy.
    let half = byte_view(0x8aa0_9e00, 720, 408, 0x1b, 0, 5760);
    let (half_parts, _, half_offset, half_texel) = byte_view_parts(
        &half,
        &[surface(0x8aa0_9e00, 720, 408, 736, 0x0100_0000)],
    )
    .expect("padded pitch half view");
    assert_eq!((half_offset, half_texel), (0, 8));
    assert_eq!(
        half_parts
            .iter()
            .map(|part| (part.index, part.guest_bpp, part.pitch_px, part.rows, part.shift))
            .collect::<Vec<_>>(),
        [(0, 8, 736, 400, 0)]
    );
    // A declared mip chain spells level 0 as before;
    // the chain itself is judged against the converted
    // image apart. A square extent spells its byte
    // view whole. A
    // packed-float writer over the raw surface encodes
    // its guest bytes into the byte space, and a
    // NaN-capable F16 writer encodes from its raw half
    // bits, never a float repack.
    let mut mips = word.clone();
    mips.levels = 2;
    assert!(byte_view_parts(&mips, &[raw, reformatted]).is_some());
    assert!(guest_decode_parts(&mips, &[raw, reformatted]).is_some());
    let square = byte_view(0x1000, 4, 4, 0x0c, 0, 16);
    assert!(byte_view_parts(&square, &[surface(0x1000, 4, 4, 4, 0)]).is_some());
    let float_over = surface(0x8ac5_fec0, 720, 408, 720, 0x4100_0000);
    let (float_parts, _, _, _) =
        byte_view_parts(&word, &[raw, float_over]).expect("packed-float byte view");
    assert_eq!(
        float_parts
            .iter()
            .map(|part| part.encode.map(|spec| spec.surface_base))
            .collect::<Vec<_>>(),
        [None, Some(0x4100_0000)]
    );
    assert!(guest_decode_parts(&word, &[raw, float_over]).is_some());
    let half_over = surface(0x8ac5_fec0, 720, 408, 720, 0xF000_0000);
    let (half_parts, _, _, _) =
        byte_view_parts(&word, &[raw, half_over]).expect("raw-half byte view");
    assert_eq!(
        half_parts
            .iter()
            .map(|part| part.encode.map(|spec| (spec.surface_base, spec.raw_halves)))
            .collect::<Vec<_>>(),
        [None, Some((0xF000_0000, true))]
    );
    assert!(guest_decode_parts(&word, &[raw, half_over]).is_some());
    // A copied row running past the descriptor's byte
    // space lands in scratch the upload never reads.
    let short = byte_view(0x1000, 8, 2, 0x0c, 0, 32);
    assert!(byte_view_parts(&short, &[surface(0x1000, 12, 4, 12, 0)]).is_some());
    // The signed and float 16-bit lanes spell their byte
    // view at their own texel width under their selector
    // routing; gamma and the unsigned word lane have no
    // byte view and decode from the guest bytes.
    for (base, width, row, texel_bytes) in [
        (0x0a, 16, 32, 2),
        (0x0b, 16, 32, 2),
        (0x10, 8, 32, 4),
        (0x11, 8, 32, 4),
        (0x1b, 4, 32, 8),
        (0x1d, 4, 32, 8),
    ] {
        let mut word_lane = byte_view(0x1000, width, 4, base, 1 << 12, row);
        word_lane.texel = TexelSeam::Rgba16Float;
        let (_, components, _, spelled) =
            byte_view_parts(&word_lane, &[surface(0x1000, 8, 4, 8, 0)])
                .expect("word lane byte view");
        assert_eq!(spelled, texel_bytes, "base {base:#x}");
        assert_ne!(components, 0, "base {base:#x} selector 1 routes");
        word_lane.gamma = true;
        assert!(
            byte_view_parts(&word_lane, &[surface(0x1000, 8, 4, 8, 0)]).is_none(),
            "base {base:#x} gamma has no byte view"
        );
        assert!(
            guest_decode_parts(&word_lane, &[surface(0x1000, 8, 4, 8, 0)]).is_some(),
            "base {base:#x} gamma decodes"
        );
    }
    let unsigned = byte_view(0x1000, 16, 4, 0x09, 0, 32);
    assert!(byte_view_parts(&unsigned, &[surface(0x1000, 8, 4, 8, 0)]).is_none());
    assert!(guest_decode_parts(&unsigned, &[surface(0x1000, 8, 4, 8, 0)]).is_some());
    // The three-lane spellings likewise: no RGB8 image
    // format spells them, the decode reads their bytes.
    for base in [0x98, 0x99] {
        let mut three = byte_view(0x1000, 8, 4, base, 1 << 12, 32);
        if base == 0x99 {
            three.texel = TexelSeam::Rgba16Float;
        }
        assert!(
            byte_view_parts(&three, &[surface(0x1000, 8, 4, 8, 0)]).is_none(),
            "base {base:#x} has no byte view"
        );
        assert!(
            guest_decode_parts(&three, &[surface(0x1000, 8, 4, 8, 0)]).is_some(),
            "base {base:#x} decodes"
        );
    }
    // The single-float word spells its byte view at
    // four bytes a texel under SWIZZLE1, on either
    // seam a wide descriptor carries; gamma, the
    // magnitude, unsigned and signed 32-bit words,
    // the packed-float words and the alpha-carrying
    // packed float have no byte view - no image
    // format spells their decodes whole, the packed
    // exponent-31 lane finite where the packed
    // formats spell NaN - and decode from the guest
    // bytes instead.
    {
        let mut word = byte_view(0x1000, 8, 4, 0x12, 1 << 12, 32);
        word.texel = TexelSeam::Rgba16Float;
        let (_, components, _, spelled) =
            byte_view_parts(&word, &[surface(0x1000, 8, 4, 8, 0)])
                .expect("float32 byte view");
        assert_eq!(spelled, 4);
        assert_ne!(components, 0, "selector 1 routes");
        word.gamma = true;
        assert!(
            byte_view_parts(&word, &[surface(0x1000, 8, 4, 8, 0)]).is_none(),
            "gamma has no byte view"
        );
        assert!(
            guest_decode_parts(&word, &[surface(0x1000, 8, 4, 8, 0)]).is_some(),
            "gamma decodes"
        );
        word.gamma = false;
        word.texel = TexelSeam::Rgba8;
        assert!(
            byte_view_parts(&word, &[surface(0x1000, 8, 4, 8, 0)]).is_some(),
            "byte seam spells"
        );
    }
    for base in [0x13, 0x17, 0x18, 0x19, 0x1a, 0x9a] {
        let mut word = byte_view(0x1000, 8, 4, base, 0, 32);
        if base != 0x17 {
            word.texel = TexelSeam::Rgba16Float;
        }
        assert!(
            byte_view_parts(&word, &[surface(0x1000, 8, 4, 8, 0)]).is_none(),
            "base {base:#x} has no byte view"
        );
        assert!(
            guest_decode_parts(&word, &[surface(0x1000, 8, 4, 8, 0)]).is_some(),
            "base {base:#x} decodes"
        );
    }
    // The two-float word is the one spelling the
    // decode does not take: its exact lanes no decode
    // output holds, and its byte view serves selector
    // zero, the only selector the seam admits.
    let two_float = byte_view(0x1000, 4, 4, 0x1e, 0, 32);
    assert!(guest_decode_spec(&two_float).is_none());
    assert!(guest_decode_parts(&two_float, &[surface(0x1000, 8, 4, 8, 0)]).is_none());
}

#[test]
fn colour_conversion_shaders_translate() {
    // The encode half routes packed lanes by the surface
    // selector and the decode half by the descriptor
    // selector, as the CPU encode and decode spell them:
    // selector 1 swaps the outer lanes, selector 2 keeps
    // the rendered order.
    let spec = |colour_selector, descriptor_selector| ColourConvertSpec {
        surface_base: 0x2100_0000,
        colour_selector,
        descriptor_base: 0x1a,
        descriptor_selector,
        float_source: true,
        src_offset: (0, 0),
        byte_map: [0; 4],
        float_output: false,
    };
    let unswapped = colour_convert_wgsl(spec(2, 0));
    assert!(unswapped.contains("packed_word(c.r, 6u) | (packed_word(c.g, 6u) << 11u)"));
    assert!(unswapped.contains("vec4<f32>(f11_value(w32 & 0x7ffu, 6u)"));
    assert!(!unswapped.contains("/ 255.0;\n}"));
    let swapped = colour_convert_wgsl(spec(1, 1));
    assert!(swapped.contains("packed_word(c.b, 6u) | (packed_word(c.g, 6u) << 11u)"));
    assert!(swapped.contains("vec4<f32>(f11_value((w32 >> 22u) & 0x3ffu, 5u)"));
    // Every surface family the gate builds, float and
    // byte, against every descriptor base and selector:
    // the shader the pipeline cache builds from the spec
    // must translate whole.
    let float_surfaces = [0xF000_0000, 0x0080_0000, 0x1080_0000, 0x2100_0000, 0x4100_0000];
    let byte_surfaces = [
        0x0000_0000, 0x1000_0000, 0x3000_0000, 0x4000_0000, 0x5000_0000, 0x6000_0000,
        0xF000_0000, 0x0080_0000, 0x1080_0000, 0x2080_0000, 0x3080_0000, 0x4080_0000,
        0x5080_0000, 0x6080_0000, 0x8080_0000, 0xA080_0000, 0xB080_0000, 0xC080_0000,
        0x2100_0000, 0x3100_0000, 0xD080_0000, 0xE080_0000, 0x9080_0000, 0x4100_0000,
    ];
    for (surfaces, float_source) in [(&float_surfaces[..], true), (&byte_surfaces[..], false)] {
        for &surface_base in surfaces {
            for descriptor_base in (0x00..=0x1f).chain([0x98, 0x99, 0x9a]) {
                for (colour_selector, descriptor_selector) in [(0, 0), (1, 1), (0, 7), (1, 2)] {
                        let spec = ColourConvertSpec {
                            surface_base,
                            colour_selector,
                            descriptor_base,
                            descriptor_selector,
                            float_source,
                            src_offset: (0, 0),
                            byte_map: [0; 4],
                            float_output: false,
                        };
                        assert!(
                            wgsl_to_spirv(&colour_convert_wgsl(spec)).is_ok(),
                            "conversion for surface {surface_base:#x} descriptor {descriptor_base:#x} selectors {colour_selector}/{descriptor_selector} float {float_source} translates"
                        );
                }
            }
        }
    }
    // Every guest decode spelling the gate builds, at
    // every selector its normalisation can spell: the
    // shader the pipeline cache builds from the spec
    // must translate whole, the two-float word
    // included, whose decode the gate never builds.
    for base_format in (0x00..=0x1f).chain([0x98, 0x99, 0x9a]) {
        for selector in 0..=7 {
            let spec = GuestDecodeSpec {
                base_format,
                selector,
                float_texels: false,
                byte_texels: false,
                raw_texels: false,
            };
            assert!(
                wgsl_to_spirv(&guest_decode_wgsl(spec)).is_ok(),
                "guest decode for descriptor {base_format:#x} selector {selector} translates"
            );
        }
    }
    // The raw-half decode spellings a NaN-capable
    // float seed builds translate whole too.
    for base_format in [0x0b, 0x11, 0x12] {
        let spec = GuestDecodeSpec {
            base_format,
            selector: 0,
            float_texels: false,
            byte_texels: false,
            raw_texels: true,
        };
        assert!(
            wgsl_to_spirv(&guest_decode_wgsl(spec)).is_ok(),
            "raw guest decode for descriptor {base_format:#x} translates"
        );
    }
    // Every guest encode spelling the composite gate
    // builds, at every normalised colour selector: the
    // packed-float float sources, the NaN-capable
    // float sources encoding from their raw halves,
    // and every byte surface family, whose float
    // spellings encode from their bytes exact.
    for (surfaces, float_source, raw_halves) in [
        (&[0x2100_0000, 0x3100_0000, 0x4100_0000][..], true, false),
        (&[0xF000_0000, 0x0080_0000, 0x1080_0000][..], true, true),
        (&byte_surfaces[..], false, false),
    ] {
        for &surface_base in surfaces {
            for colour_selector in 0..=3 {
                let spec = GuestEncodeSpec {
                    surface_base,
                    colour_selector,
                    float_source,
                    raw_halves,
                };
                assert!(
                    wgsl_to_spirv(&guest_encode_wgsl(spec)).is_ok(),
                    "guest encode for surface {surface_base:#x} selector {colour_selector} float {float_source} translates"
                );
                if raw_halves {
                    // Raw halves load as integers, never
                    // through a float load a repack could
                    // canonicalise; F32 widens in integer
                    // arithmetic to the CPU's canonical
                    // signed NaN.
                    let wgsl = guest_encode_wgsl(spec);
                    assert!(wgsl.contains("texture_2d<u32>"), "{wgsl}");
                    if surface_base == 0x1080_0000 {
                        assert!(wgsl.contains("sign | 0x7fc00000u"), "{wgsl}");
                    }
                }
            }
        }
    }
}

#[test]
fn claimed_memo_counts_claimed_bindings() {
    let first = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    // An exact spelling of the first pass's surface, as the
    // composite above spells it.
    let mut reader_draw = textured_draw(2, 0.25, 0.75);
    {
        let tex = &mut Arc::make_mut(&mut reader_draw.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x1000;
        tex.width = 8;
        tex.height = 4;
        tex.rgba = Texels::ready(vec![0; 8 * 4 * 4]);
        tex.guest_bytes_unwritten = true;
        tex.base_format = 0x0c;
        tex.row_bytes = 32;
        tex.gamma = true;
    }
    let reader = |addr: u32, draws: Vec<GxmDraw>| {
        let mut scene = scene(draws);
        scene.target.as_mut().expect("target").data_addr = addr;
        scene
    };
    // Eight draws sharing one textures Arc: eight claimed
    // bindings, one distinct binding set served.
    let shared = reader(0x3000, vec![reader_draw.clone(); 8]);
    assert_eq!(
        chain_verdict_counted(&[first.clone(), shared.clone()]),
        Ok(ClaimedStats {
            claimed_bindings: 8,
            distinct_claimed: 1,
            ..Default::default()
        })
    );
    // The same Arc in a later scene is served against
    // that scene's earlier surfaces, not the first
    // scene's verdict: substitution runs a scene.
    let third = reader(0x5000, vec![reader_draw.clone(); 8]);
    assert_eq!(
        chain_verdict_counted(&[first.clone(), shared, third]),
        Ok(ClaimedStats {
            claimed_bindings: 16,
            distinct_claimed: 2,
            ..Default::default()
        })
    );
    // A second Arc spelling the same descriptor is its own
    // entry: identity never conflates two binding sets.
    let mut other_draw = reader_draw.clone();
    Arc::make_mut(&mut other_draw.gxp.as_mut().expect("gxp").textures);
    let mut draws = vec![reader_draw.clone(); 4];
    draws.extend(vec![other_draw; 4]);
    assert_eq!(
        chain_verdict_counted(&[first.clone(), reader(0x3000, draws)]),
        Ok(ClaimedStats {
            claimed_bindings: 8,
            distinct_claimed: 2,
            ..Default::default()
        })
    );
    // A texture no earlier surface claims counts neither.
    let plain = reader(0x3000, vec![textured_draw(2, 0.25, 0.75); 4]);
    assert_eq!(
        chain_verdict_counted(&[first.clone(), plain]),
        Ok(ClaimedStats::default())
    );
    // A claimed descriptor no exact spelling serves still
    // refuses whole, however many draws share it.
    let mut bound_draw = reader_draw;
    Arc::make_mut(&mut bound_draw.gxp.as_mut().expect("gxp").textures)[0]
        .tex
        .row_bytes = 16;
    assert_eq!(
        chain_verdict_counted(&[first, reader(0x3000, vec![bound_draw; 8])]),
        Err(IneligibleReason::Texture)
    );
}

/// A folded refusal's detail names its claimer whole:
/// the seed's tight writer with address, standing and
/// delta beside the later target, and the mixed
/// overlap's plane range and writer beside the
/// descriptor. Counts alone left both unnamed.
#[test]
fn refusal_details_name_their_claimers() {
    let target = RttTarget {
        data_addr: 0x2000,
        width: 8,
        height: 4,
        format: 0,
        gamma: false,
        msaa_downscale: false,
        multisample: 0,
        stride_px: 8,
    };
    let writer = TargetSurface {
        addr: 0x1f80,
        width: 8,
        height: 8,
        stride_px: 8,
        format: 0,
        gamma: false,
    };
    // The writer's rows run through the target's: a
    // required seed's claimer, standing, delta named.
    let detail = seed_claimer_detail(&target, &[(writer, true)]);
    assert!(detail.contains("claimers 1"), "{detail}");
    assert!(detail.contains("0x1f80"), "{detail}");
    assert!(detail.contains("standing true"), "{detail}");
    assert!(detail.contains("delta 128"), "{detail}");
    let standing = standing_detail(&[(writer, true), (writer, false)]);
    assert!(standing.contains("standing 1"), "{standing}");
    assert!(standing.contains("0x1f80"), "{standing}");

    let mut bound = textured_draw(2, 0.0, 1.0);
    let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
    tex.data_addr = 0x3000;
    tex.width = 8;
    tex.height = 4;
    tex.base_format = 0x0c;
    tex.row_bytes = 32;
    let writers = [ByteWriter::Plane {
        ranges: [(0x3000, 128), (0, 0)],
        writer: Some(PlaneWriter {
            depth_addr: 0x3000,
            stencil_addr: 0x4000,
            width: 8,
            height: 4,
            stride_samples: 8,
            guest_format: 0x0244_4000,
            layout: PlaneLayout::Linear,
        }),
    }];
    let detail = mixed_plane_detail(tex, 128, &writers);
    assert!(detail.contains("planes 1"), "{detail}");
    assert!(detail.contains("range 0x3000+128"), "{detail}");
    assert!(detail.contains("delta 0"), "{detail}");
    assert!(detail.contains("depth 0x3000"), "{detail}");
    assert!(detail.contains("stencil 0x4000"), "{detail}");
}

/// The logged sub-rectangle: a 128x64 F11F11F10 descriptor
/// 393728 bytes into the 256x512 surface it samples, at
/// x 128, y 384, its row the surface's pitch. Far past
/// the alias slack, its tight rows sit wholly inside the
/// surface's, and that coverage is exact.
#[test]
fn logged_subrectangle_samples_and_converts_exactly() {
    // The nine standing surfaces the log named, in order.
    let surfaces = [
        (0x8ac5_fec0, 720, 408, 720, 0x1100_0000, true),
        (0x8aa0_9e00, 720, 408, 736, 0x0100_0000, false),
        (0x8b21_08c0, 360, 204, 360, 0x8080_0000, false),
        (0x8a7c_0000, 720, 408, 720, 0x4100_0000, false),
        (0x8b1b_c8c0, 360, 204, 384, 0x4100_0000, false),
        (0x8a7c_0000, 720, 408, 720, 0x4100_0000, false),
        (0x8b22_27c0, 180, 102, 184, 0x4100_0000, false),
        (0x8b23_6d00, 32, 32, 32, 0x1080_0000, false),
        (0x8b23_7d00, 256, 512, 256, 0x2100_0000, false),
    ]
    .map(|(addr, width, height, stride_px, format, gamma)| TargetSurface {
        addr,
        width,
        height,
        stride_px,
        format,
        gamma,
    });
    let tex = byte_view(0x8b29_7f00, 128, 64, 0x1a, 0, 1024);
    assert!(tex.guest_bytes_unwritten);
    assert!(exact_overlay_sample(&tex, &surfaces));
    // The writer's halves: red by column, green by row,
    // blue one half, alpha unstored.
    let lane = [0x0000u16, 0x3400, 0x3800, 0x3a00];
    let mut readback = Vec::with_capacity(256 * 512 * 8);
    for y in 0..512usize {
        for x in 0..256usize {
            for half in [lane[x % 4], lane[y % 4], 0x3800, 0] {
                readback.extend_from_slice(&half.to_le_bytes());
            }
        }
    }
    let mut with_bytes: Vec<(TargetSurface, &[u8])> =
        surfaces.iter().map(|surface| (*surface, &[][..])).collect();
    with_bytes[8].1 = &readback;
    let bytes = overlay_sample_bytes(&tex, &with_bytes).expect("sub-rectangle bytes");
    let mut expected = Vec::with_capacity(128 * 64 * 8);
    for y in 384..448usize {
        for x in 128..256usize {
            for half in [lane[x % 4], lane[y % 4], 0x3800, 0x3c00] {
                expected.extend_from_slice(&half.to_le_bytes());
            }
        }
    }
    assert_eq!(bytes, expected);
    // The conversion shader spells the same window as a
    // translated load, its offset pushed per conversion
    // so every offset shares the one pipeline.
    let spec = convert_spec(&tex, &surfaces[8]).expect("sub-rectangle converts");
    assert_eq!(
        spec,
        ColourConvertSpec {
            surface_base: 0x2100_0000,
            colour_selector: 0,
            descriptor_base: 0x1a,
            descriptor_selector: 0,
            float_source: true,
            src_offset: (128, 384),
            byte_map: [0; 4],
            float_output: false,
        }
    );
    assert!(colour_convert_wgsl(spec).contains(
        "textureLoad(src_tex, vec2<i32>(pos.xy) + vec2<i32>(push.offset), 0)"
    ));
    let whole = ColourConvertSpec {
        src_offset: (0, 0),
        byte_map: [0; 4],
        float_output: false,
        ..spec
    };
    assert_eq!(colour_convert_wgsl(whole), colour_convert_wgsl(spec));
    // The logged byte-mapped shape divides its texel
    // index by the surface stride - the reciprocal
    // pushed beside it, corrected whole - and zeroes
    // padding.
    let mapped = ColourConvertSpec {
        src_offset: (0, 0),
        byte_map: [360, 384, 360, 204],
        float_output: false,
        ..spec
    };
    let wgsl = colour_convert_wgsl(mapped);
    assert!(wgsl.contains("push.inv_stride"), "{wgsl}");
    assert!(wgsl.contains("if (!inside)"), "{wgsl}");
    assert!(wgsl_to_spirv(&wgsl).is_ok(), "{wgsl}");
    // Chain level: the reader's shape is eligible, the
    // shader bind answers without materialising, and the
    // CPU fallback reconstructs the same window.
    let mut writer = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    {
        let target = writer.target.as_mut().expect("target");
        target.data_addr = 0x8b23_7d00;
        target.width = 256;
        target.height = 512;
        target.stride_px = 256;
        target.format = 0x2100_0000;
    }
    let mut bound = textured_draw(2, 0.0, 1.0);
    {
        let bound_tex =
            &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
        *bound_tex = tex.clone();
        bound_tex.rgba = Texels::ready(vec![0; 128 * 64 * 4]);
    }
    let mut reader = scene(vec![bound]);
    reader.target.as_mut().expect("target").data_addr = 0x8d00_0000;
    assert_eq!(chain_verdict(&[writer, reader.clone()]), Ok(()));
    let slot = || {
        let mut slot = LiveColour::new(surfaces[8]);
        slot.standing = true;
        let mut gpu = null_colour(256, 512).reference(0x2100_0000);
        gpu.kind = ColourKind::Float16;
        slot.gpu = Some(gpu);
        slot
    };
    let (_, direct) = substitute_rendered(
        &reader,
        &mut [slot()],
        &mut RetainedTargets::new(),
        &|_| panic!("converted sub-rectangle must not materialise"),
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
    .expect("converted sub-rectangle");
    assert_eq!(direct.len(), 1);
    match &direct[0].bind {
        SampleBind::Convert(ConvertBind::Shader { spec, source }) => {
            assert_eq!(spec.src_offset, (128, 384));
            assert_eq!((source.width, source.height), (256, 512));
        }
        _ => panic!("sub-rectangle binds a conversion"),
    }
    let readback: Arc<[u8]> = readback.into();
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
    .expect("reconstructed sub-rectangle");
    assert!(direct.iter().all(|held| matches!(held.bind, SampleBind::Earlier)));
    let bound_tex = &scene_out.draws[0].gxp.as_ref().expect("gxp").textures[0].tex;
    assert!(bound_tex
        .rgba
        .chunks_exact(4)
        .eq(expected.chunks_exact(4)));
}

/// The far spellings coverage does not save, and the
/// windows only the CPU overlay spells.
#[test]
fn far_and_composite_windows_keep_their_refusals() {
    let surface = TargetSurface {
        addr: 0x8b23_7d00,
        width: 256,
        height: 512,
        stride_px: 256,
        format: 0x2100_0000,
        gamma: false,
    };
    // Rows in the pitch padding, far into the surface:
    // no tight row covers them and no grace applies.
    let padded = TargetSurface {
        stride_px: 288,
        ..surface
    };
    let in_padding = byte_view(surface.addr + 10 * 1152 + 1024, 32, 8, 0x1a, 0, 1152);
    assert!(!exact_overlay_sample(&in_padding, &[padded]));
    assert!(overlay_sample_bytes(&in_padding, &[(padded, &vec![0; 256 * 512 * 8])]).is_none());
    // Rows running past the tight rows, far into the
    // surface: the past-end grace is the anchored
    // spelling's alone.
    let past_end = byte_view(surface.addr + 500 * 1024, 128, 64, 0x1a, 0, 1024);
    assert!(!exact_overlay_sample(&past_end, &[surface]));
    // A descriptor pitch under the surface's: the overlay
    // covers the contiguous rows, no single translated
    // load spells them.
    let narrow = byte_view(0x8b29_7f00, 128, 64, 0x1a, 0, 512);
    assert!(exact_overlay_sample(&narrow, &[surface]));
    assert!(convert_spec(&narrow, &surface).is_none());
    // Two surfaces each covering half the window: exact
    // as an overlay, a conversion of neither.
    let top = TargetSurface {
        height: 416,
        ..surface
    };
    let bottom = TargetSurface {
        addr: 0x8b29_7f00 + 32 * 1024,
        width: 128,
        height: 32,
        stride_px: 256,
        format: 0x2100_0000,
        gamma: false,
    };
    let tex = byte_view(0x8b29_7f00, 128, 64, 0x1a, 0, 1024);
    assert!(exact_overlay_sample(&tex, &[top, bottom]));
    assert!(convert_spec(&tex, &top).is_none());
    assert!(convert_spec(&tex, &bottom).is_none());
    // A window running past the surface's width keeps
    // the CPU reconstruction.
    let wide = byte_view(surface.addr + 384 * 1024 + 800, 128, 64, 0x1a, 0, 1024);
    assert!(convert_spec(&wide, &surface).is_none());
}

/// Synthetic bench, debug profile: one 960x544 mixed
/// reconstruction a round - a float surface encoded to
/// guest rows, a plane tail injected row by row, the
/// descriptor decoded wide to halves - the shape the
/// phone log's single distinct CPU action prices.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_mixed_reconstruction() {
    let (width, height) = (960u32, 544u32);
    let texels = (width * height) as usize;
    // Halves near 0.5 in every lane.
    let readback: Vec<u8> = (0..texels * 8)
        .map(|i| if i % 2 == 0 { 0x00 } else { 0x38 })
        .collect();
    let surface = TargetSurface {
        addr: 0x1000_0000,
        width,
        height,
        stride_px: width,
        format: 0x2100_0000,
        gamma: false,
    };
    let mut draw = textured_draw(2, 0.0, 1.0);
    let mut tex = Arc::make_mut(&mut draw.gxp.as_mut().expect("gxp").textures)[0]
        .tex
        .clone();
    tex.data_addr = surface.addr;
    tex.width = width;
    tex.height = height;
    tex.texel = TexelSeam::Rgba8;
    tex.base_format = 0x1a;
    tex.swizzle = 0;
    tex.row_bytes = width * 4;
    tex.guest_bytes_unwritten = true;
    tex.gamma = false;
    // The plane tail: the last 64 rows' guest bytes,
    // crossed as one piece a row.
    let writer = PlaneWriter {
        depth_addr: surface.addr,
        stencil_addr: 0,
        width,
        height,
        stride_samples: width,
        guest_format: 0x0244_4000,
        layout: PlaneLayout::Linear,
    };
    let tail_rows = 64usize;
    let row = width as usize * 4;
    let plan = MixedPlan {
        injections: vec![PlaneInjection {
            writer,
            stencil: false,
            segments: (0..tail_rows)
                .map(|r| {
                    let at = (height as usize - tail_rows + r) * row;
                    (at, at, row)
                })
                .collect(),
        }],
    };
    let planes = vec![(
        writer,
        PlaneBytes {
            segments: (0..tail_rows)
                .map(|r| PlaneSegment {
                    stencil: false,
                    offset: (height as usize - tail_rows + r) * row,
                    bytes: vec![0x40; row],
                })
                .collect(),
            copied_bytes: 0,
        },
    )];
    let surfaces = [(surface, readback.as_slice())];
    let rounds = 30;
    for (name, mixed) in [("mixed", true), ("overlay", false)] {
        let mut times = Vec::new();
        for _ in 0..rounds {
            let started = std::time::Instant::now();
            let bytes = if mixed {
                mixed_overlay_sample_bytes(&tex, &surfaces, &plan, &planes)
            } else {
                overlay_sample_bytes(&tex, &surfaces)
            }
            .expect("reconstruction");
            assert_eq!(bytes.len(), texels * 8);
            times.push(started.elapsed());
        }
        times.sort();
        eprintln!(
            "bench {name} reconstruction 960x544: median {:.3}ms",
            times[rounds / 2].as_secs_f64() * 1000.0
        );
    }
}

/// Mixed injection exactness: crossed pieces out of
/// order and split across two crossings land byte for
/// byte, and a gap in the pieces refuses whole.
#[test]
fn mixed_injection_lands_exact_from_split_pieces() {
    let (width, height) = (8u32, 4u32);
    // Identity-encode raw64 surface: guest rows are the
    // readback's first half of each row pair spelled as
    // 4-byte texels under the descriptor below.
    let surface = TargetSurface {
        addr: 0x1000_0000,
        width,
        height,
        stride_px: width,
        format: 0x0000_0000,
        gamma: false,
    };
    let readback: Vec<u8> = (0..width * height * 4).map(|i| i as u8).collect();
    let mut draw = textured_draw(2, 0.0, 1.0);
    let mut tex = Arc::make_mut(&mut draw.gxp.as_mut().expect("gxp").textures)[0]
        .tex
        .clone();
    tex.data_addr = surface.addr;
    tex.width = width;
    tex.height = height;
    tex.texel = TexelSeam::Rgba8;
    tex.base_format = 0x0c;
    tex.swizzle = 0;
    tex.row_bytes = width * 4;
    tex.guest_bytes_unwritten = true;
    tex.gamma = false;
    let writer = PlaneWriter {
        depth_addr: surface.addr,
        stencil_addr: 0,
        width,
        height,
        stride_samples: width,
        guest_format: 0x0244_4000,
        layout: PlaneLayout::Linear,
    };
    // Inject bytes 40..72 (row 1 tail into row 2 head).
    let plan = MixedPlan {
        injections: vec![PlaneInjection {
            writer,
            stencil: false,
            segments: vec![(40, 40, 32)],
        }],
    };
    let piece = |offset: usize, len: usize| PlaneSegment {
        stencil: false,
        offset,
        bytes: (0..len).map(|i| 100 + (offset + i) as u8).collect(),
    };
    let surfaces = [(surface, readback.as_slice())];
    // Pieces split and out of order.
    let planes = vec![(
        writer,
        PlaneBytes {
            segments: vec![piece(56, 16), piece(40, 16)],
            copied_bytes: 0,
        },
    )];
    let bytes = mixed_overlay_sample_bytes(&tex, &surfaces, &plan, &planes)
        .expect("mixed reconstruction");
    let mut expected = readback.clone();
    for i in 40..72 {
        expected[i] = 100 + i as u8;
    }
    assert_eq!(bytes, expected);
    // A gap refuses whole.
    let planes = vec![(
        writer,
        PlaneBytes {
            segments: vec![piece(40, 16)],
            copied_bytes: 0,
        },
    )];
    assert!(mixed_overlay_sample_bytes(&tex, &surfaces, &plan, &planes).is_none());
}
