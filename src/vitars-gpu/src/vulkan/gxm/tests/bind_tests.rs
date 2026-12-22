use super::*;

/// The real loader, where the host has one; hosts without
/// Vulkan skip, as the other host tests spell it.
fn open_device() -> Option<Device> {
    match Device::open() {
        Ok(device) => Some(device),
        Err(VulkanError::LoaderUnavailable(why)) => {
            eprintln!("no usable Vulkan on this host - skipping: {why}");
            None
        }
        Err(VulkanError::NoGraphicsDevice) => {
            eprintln!("Vulkan present but no graphics device - skipping");
            None
        }
        Err(other) => panic!("Vulkan device open failed: {other}"),
    }
}

/// Record cost of the measured shape: 561 draws, every
/// vertex and index blob a distinct allocation, one
/// pipeline. Distinct allocations land at distinct arena
/// offsets, so a joint buffer bind rebinds vertex and
/// index 561 times; the split bind holds the arena
/// buffer whole for both, moving only `firstIndex` and
/// the whole-row `vertexOffset` row-aligned placements
/// spell.
/// Ignored: a bench, run explicitly, median of the
/// chain's record and submit-record splits.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_561_distinct_allocations_bind_index_once() {
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    // Warm the pipeline and caches the bench then reuses.
    chain_drawn(
        renderer
            .draw_chain(
                &device,
                &[scene(vec![draw([1.0, 0.0, 0.0, 1.0])])],
                clear,
                16,
            )
            .expect("warm chain"),
    );
    let mut index_binds = Vec::new();
    let mut vertex_binds = Vec::new();
    let mut record_ms = Vec::new();
    let mut submit_record_ms = Vec::new();
    for _ in 0..15 {
        let draws: Vec<GxmDraw> = (0..561)
            .map(|i| draw([i as f32 / 561.0, 0.0, 0.0, 1.0]))
            .collect();
        let binds_before = renderer.chain_timing.binds;
        let record_before = renderer.chain_timing.record;
        let submit_record_before = renderer.chain_timing.submit_record;
        let targets = chain_drawn(
            renderer
                .draw_chain(&device, &[scene(draws)], clear, 16)
                .expect("bench chain"),
        );
        assert_eq!(targets.len(), 1);
        let binds = renderer.chain_timing.binds;
        eprintln!(
            "bench binds: desc-full {} desc-tex {} vertex {} index {} pipeline {} \
             viewport {} scissor {} stencil {}",
            binds.descriptor_full - binds_before.descriptor_full,
            binds.descriptor_texture - binds_before.descriptor_texture,
            binds.vertex - binds_before.vertex,
            binds.index - binds_before.index,
            binds.pipeline - binds_before.pipeline,
            binds.viewport - binds_before.viewport,
            binds.scissor - binds_before.scissor,
            binds.stencil - binds_before.stencil,
        );
        index_binds.push(binds.index - binds_before.index);
        vertex_binds.push(binds.vertex - binds_before.vertex);
        record_ms.push((renderer.chain_timing.record - record_before).as_secs_f64() * 1000.0);
        submit_record_ms.push(
            (renderer.chain_timing.submit_record - submit_record_before).as_secs_f64() * 1000.0,
        );
    }
    let median = |values: &mut Vec<f64>| {
        values.sort_by(f64::total_cmp);
        values[values.len() / 2]
    };
    eprintln!(
        "bench 561 draws: record median {:.3}ms, submit-record median {:.3}ms",
        median(&mut record_ms),
        median(&mut submit_record_ms),
    );
    assert!(
        vertex_binds.iter().all(|binds| *binds == 1),
        "561 row-aligned vertex placements in one arena bind the vertex buffer once: {vertex_binds:?}"
    );
    assert!(
        index_binds.iter().all(|binds| *binds == 1),
        "561 distinct index allocations in one arena bind the index buffer once: {index_binds:?}"
    );
}

fn binds_since(renderer: &GxmSceneRenderer, before: BindCounts) -> BindCounts {
    let now = renderer.chain_timing.binds;
    BindCounts {
        descriptor_full: now.descriptor_full - before.descriptor_full,
        descriptor_texture: now.descriptor_texture - before.descriptor_texture,
        vertex: now.vertex - before.vertex,
        index: now.index - before.index,
        pipeline: now.pipeline - before.pipeline,
        viewport: now.viewport - before.viewport,
        scissor: now.scissor - before.scissor,
        stencil: now.stencil - before.stencil,
    }
}

/// The bind decisions whole: divisible placements bind
/// the base, non-divisible bind their remainder, and a
/// placement neither spelling can carry binds whole.
/// Every spelled pair fetches the placement exact.
#[test]
fn bind_decisions_spell_every_placement_exact() {
    for (offset, stride, bound, rows) in [
        (0, 32, 0, 0),
        (64, 32, 0, 2),
        (80, 32, 16, 2),
        (144, 48, 0, 3),
        (160, 48, 16, 3),
        (176, 48, 32, 3),
        (48, 16, 0, 3),
        (100, 0, 100, 0),
    ] {
        assert_eq!(
            vertex_bind(offset, stride),
            (bound, rows),
            "{offset}/{stride}"
        );
        assert_eq!(
            bound + rows as u64 * u64::from(stride.max(1)),
            offset.max(bound)
        );
    }
    let past_i32 = (i32::MAX as u64 + 1) * 16;
    assert_eq!(vertex_bind(past_i32, 16), (past_i32, 0));
    for (offset, index_type, bound, first) in [
        (0, vk::IndexType::UINT16, 0, 0),
        (12, vk::IndexType::UINT16, 0, 6),
        (12, vk::IndexType::UINT32, 0, 3),
        (6, vk::IndexType::UINT32, 6, 0),
        (8, vk::IndexType::UINT8_EXT, 8, 0),
    ] {
        assert_eq!(
            index_bind(offset, index_type),
            (bound, first),
            "{offset}/{index_type:?}"
        );
    }
    let past_u32 = (u32::MAX as u64 + 1) * 2;
    assert_eq!(index_bind(past_u32, vk::IndexType::UINT16), (past_u32, 0));
}

/// One column of the 8x4 target, quad indices at the
/// named width, a distinct allocation a call.
fn column_draw(column: usize, colour: [f32; 4], index_u32: bool) -> GxmDraw {
    let x0 = -1.0 + column as f32 * 0.25;
    let x1 = x0 + 0.25;
    let mut draw = draw(colour);
    let gxp = draw.gxp.as_mut().expect("gxp");
    gxp.vertices = vertices_at(
        [
            [x0, -1.0, 0.0, 1.0],
            [x1, -1.0, 0.0, 1.0],
            [x1, 1.0, 0.0, 1.0],
            [x0, 1.0, 0.0, 1.0],
        ],
        colour,
    )
    .into();
    let indices = [0u32, 1, 2, 0, 2, 3];
    gxp.indices = if index_u32 {
        indices
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect::<Vec<_>>()
            .into()
    } else {
        indices
            .iter()
            .flat_map(|i| (*i as u16).to_le_bytes())
            .collect::<Vec<_>>()
            .into()
    };
    gxp.index_count = 6;
    gxp.index_u32 = index_u32;
    draw
}

const COLUMN_COLOURS: [[f32; 4]; 8] = [
    [1.0, 0.0, 0.0, 1.0],
    [0.0, 1.0, 0.0, 1.0],
    [0.0, 0.0, 1.0, 1.0],
    [1.0, 1.0, 0.0, 1.0],
    [0.0, 1.0, 1.0, 1.0],
    [1.0, 0.0, 1.0, 1.0],
    [1.0, 1.0, 1.0, 1.0],
    [1.0, 0.0, 0.0, 1.0],
];

fn assert_columns(pixels: &[u8]) {
    for (column, colour) in COLUMN_COLOURS.iter().enumerate() {
        let expected = [
            (colour[0] * 255.0) as u8,
            (colour[1] * 255.0) as u8,
            (colour[2] * 255.0) as u8,
            255,
        ];
        assert_eq!(texel(pixels, column, 0), expected, "column {column} top");
        assert_eq!(texel(pixels, column, 3), expected, "column {column} bottom");
    }
}

/// Distinct arena placements draw exact at both index
/// widths, resident and arena buffers interleave exact,
/// a clamped index fetches the zero vertex, and the
/// buffer state stands across destination and self
/// refill cuts: one index and vertex bind a scene
/// wherever the buffer and width stand. Hosts without
/// Vulkan skip.
#[test]
fn arena_and_resident_binds_draw_exact_across_cuts() {
    let _knob = msaa_knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];

    // Alternating index widths: every placement fetches
    // its own column, the index bind moves with the
    // width alone, and the vertex bind stands.
    let before = renderer.chain_timing.binds;
    let draws: Vec<GxmDraw> = COLUMN_COLOURS
        .iter()
        .enumerate()
        .map(|(column, colour)| column_draw(column, *colour, column % 2 == 0))
        .collect();
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[scene(draws)], clear, 32)
            .expect("alternating-width chain"),
    );
    assert_columns(&targets[0].rgba);
    let binds = binds_since(&renderer, before);
    assert_eq!(binds.vertex, 1, "one arena vertex bind: {binds:?}");
    assert_eq!(
        binds.index, 8,
        "the width alternates the index bind: {binds:?}"
    );
    assert_eq!(binds.pipeline, 1, "{binds:?}");

    // One width throughout: both binds stand whole.
    let before = renderer.chain_timing.binds;
    let draws: Vec<GxmDraw> = COLUMN_COLOURS
        .iter()
        .enumerate()
        .map(|(column, colour)| column_draw(column, *colour, true))
        .collect();
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[scene(draws)], clear, 32)
            .expect("one-width chain"),
    );
    assert_columns(&targets[0].rgba);
    let binds = binds_since(&renderer, before);
    assert_eq!((binds.vertex, binds.index), (1, 1), "{binds:?}");

    // Resident geometry interleave: the third sighting
    // promotes each blob, then resident and fresh arena
    // draws alternate columns exact, rebinding only
    // where the buffer itself changes.
    let resident = [
        column_draw(0, COLUMN_COLOURS[0], true),
        column_draw(1, COLUMN_COLOURS[1], true),
    ];
    for _ in 0..3 {
        chain_drawn(
            renderer
                .draw_chain(
                    &device,
                    &[scene(vec![resident[0].clone(), resident[1].clone()])],
                    clear,
                    32,
                )
                .expect("resident sighting chain"),
        );
    }
    let before = renderer.chain_timing.binds;
    let targets = chain_drawn(
        renderer
            .draw_chain(
                &device,
                &[scene(vec![
                    resident[0].clone(),
                    column_draw(2, COLUMN_COLOURS[2], true),
                    resident[1].clone(),
                    column_draw(3, COLUMN_COLOURS[3], false),
                    resident[0].clone(),
                ])],
                clear,
                32,
            )
            .expect("resident interleave chain"),
    );
    for column in 0..4 {
        let colour = COLUMN_COLOURS[column];
        assert_eq!(
            texel(&targets[0].rgba, column, 0),
            [
                (colour[0] * 255.0) as u8,
                (colour[1] * 255.0) as u8,
                (colour[2] * 255.0) as u8,
                255
            ],
            "interleaved column {column}"
        );
    }
    let binds = binds_since(&renderer, before);
    assert_eq!(
        (binds.vertex, binds.index),
        (5, 5),
        "each buffer change rebinds, no placement does: {binds:?}"
    );

    // A clamped index fetches the appended zero vertex:
    // the second triangle clips away whole and the red
    // first triangle stands, at both widths. The masked
    // cyan draw behind it is the allocation an overshoot
    // past the zero row would fetch its first vertex
    // from, spelling a cyan triangle over the red.
    for index_u32 in [true, false] {
        let mut clamped = draw([1.0, 0.0, 0.0, 1.0]);
        {
            let gxp = clamped.gxp.as_mut().expect("gxp");
            let indices = [0u32, 1, 2, 0, 1, 99];
            gxp.indices = if index_u32 {
                indices
                    .iter()
                    .flat_map(|i| i.to_le_bytes())
                    .collect::<Vec<_>>()
                    .into()
            } else {
                indices
                    .iter()
                    .flat_map(|i| (*i as u16).to_le_bytes())
                    .collect::<Vec<_>>()
                    .into()
            };
            gxp.index_count = 6;
            gxp.index_u32 = index_u32;
        }
        let mut masked = draw([0.0, 1.0, 1.0, 1.0]);
        {
            let gxp = masked.gxp.as_mut().expect("gxp");
            gxp.vertices = vertices_at(
                [
                    [-1.0, 3.0, 0.0, 1.0],
                    [-1.0, -1.0, 0.0, 1.0],
                    [3.0, -1.0, 0.0, 1.0],
                ],
                [0.0, 1.0, 1.0, 1.0],
            )
            .into();
            gxp.blend_state[0] = 0;
        }
        let targets = chain_drawn(
            renderer
                .draw_chain(&device, &[scene(vec![clamped, masked])], clear, 32)
                .expect("clamped chain"),
        );
        assert!(
            targets[0]
                .rgba
                .chunks_exact(4)
                .all(|texel| texel == [255, 0, 0, 255]),
            "clamped zero vertex at u32={index_u32}: {:?}",
            &targets[0].rgba[..16]
        );
    }

    // A multisampled destination read cuts the pass for
    // its copy; the buffer binds stand across the cut.
    let mut dest = draw([0.0, 1.0, 0.0, 0.0]);
    dest.gxp.as_mut().expect("gxp").fprog = dest_fragment().into();
    let mut cut_scene = scene(vec![
        draw([1.0, 0.0, 0.0, 1.0]),
        dest,
        column_draw(0, [0.0, 0.0, 1.0, 1.0], true),
    ]);
    {
        let target = cut_scene.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = true;
    }
    let before = renderer.chain_timing.binds;
    match renderer.draw_chain(&device, &[cut_scene], clear, 32) {
        Ok(GxmChainOutcome::Drawn(targets)) => {
            assert_eq!(texel(&targets[0].rgba, 0, 0), [0, 0, 255, 255]);
            assert_eq!(texel(&targets[0].rgba, 7, 0), [255, 255, 0, 255]);
            let binds = binds_since(&renderer, before);
            assert_eq!(
                (binds.vertex, binds.index),
                (1, 1),
                "binds stand across the destination cut: {binds:?}"
            );
        }
        Ok(GxmChainOutcome::Ineligible(IneligibleReason::TargetMsaa)) => {
            eprintln!("device cannot attach 4x - skipping destination cut");
        }
        Ok(GxmChainOutcome::Ineligible(reason)) => {
            panic!("destination cut refused: {}", reason.as_str())
        }
        Err(error) => panic!("destination cut failed: {error}"),
    }

    // A live self window refills in a cut before its
    // reader; the buffer binds stand across that cut
    // too, where the conversion rebinds pipeline, sets,
    // viewport and scissor alone.
    let viewport = |draw: &mut GxmDraw, x: f32, width: f32| {
        let viewport = [x + width / 2.0, width / 2.0, 2.0, -2.0, 0.5, 0.5];
        draw.viewport = viewport;
        draw.gxp.as_mut().expect("gxp").viewport = viewport;
    };
    let mut writer = draw([1.0, 0.0, 0.0, 1.0]);
    viewport(&mut writer, 0.0, 4.0);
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
    let mut last = draw([0.0, 1.0, 0.0, 1.0]);
    viewport(&mut last, 7.0, 1.0);
    let before = renderer.chain_timing.binds;
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[scene(vec![writer, reader, last])], clear, 32)
            .expect("self refill chain"),
    );
    assert_eq!(texel(&targets[0].rgba, 0, 0), [255, 0, 0, 255]);
    assert_eq!(
        texel(&targets[0].rgba, 4, 0),
        [255, 0, 0, 255],
        "live window"
    );
    assert_eq!(texel(&targets[0].rgba, 7, 0), [0, 255, 0, 255]);
    let binds = binds_since(&renderer, before);
    assert_eq!(
        (binds.vertex, binds.index),
        (1, 1),
        "binds stand across the self refill cut: {binds:?}"
    );
}
