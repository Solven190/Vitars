use super::*;

/// A gamma target's destination read decodes sRGB exactly
/// once. Grey 0.5 lands as the sRGB byte 188; the second
/// draw squares the destination it reads and adds nothing,
/// so a single decode reads 0.503, squares to 0.253 and
/// re-encodes as 137.7, the byte 138. The neighbouring
/// wrong answers are far away: a destination view that
/// never decodes (the UNORM spelling) reads 0.737 and
/// lands 195, and a double decode reads 0.215 and lands
/// 61. Lavapipe's ROP lands the exact value a byte low
/// (137, in every serving below), so the pin takes either
/// rounding of 137.7 and still excludes both wrong
/// answers by a wide margin. The single-sample scene
/// takes the input-attachment serving; the 4x scene keeps
/// the per-sample copy. Hosts without Vulkan skip.
#[test]
fn gamma_destination_read_decodes_exactly_once() {
    let _knob = msaa_knob_read_lock();
    let device = match Device::open() {
        Ok(device) => device,
        Err(VulkanError::LoaderUnavailable(why)) => {
            eprintln!("no usable Vulkan on this host - skipping: {why}");
            return;
        }
        Err(VulkanError::NoGraphicsDevice) => {
            eprintln!("Vulkan present but no graphics device - skipping");
            return;
        }
        Err(other) => panic!("Vulkan device open failed: {other}"),
    };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    for (multisample, samples) in [(0, 1), (2, 4)] {
        let grey = draw([0.5, 0.5, 0.5, 1.0]);
        let mut square = draw([0.0, 0.0, 0.0, 0.0]);
        square.gxp.as_mut().expect("gxp").fprog = dest_fragment().into();
        let mut gamma = scene(vec![grey, square]);
        {
            let target = gamma.target.as_mut().expect("target");
            target.gamma = true;
            target.multisample = multisample;
        }
        let pixels = drawn(
            renderer
                .draw_scene(&device, &gamma, clear)
                .expect("gamma destination scene"),
        );
        assert!(
            pixels.chunks_exact(4).all(|t| {
                t[0] == t[1] && t[1] == t[2] && (137..=138).contains(&t[0]) && t[3] == 255
            }),
            "multisample {multisample}: {:?}",
            texel(&pixels, 0, 0)
        );
        // The serving, not just the byte: single-sample
        // reads the attachment in place, multisampled keeps
        // its per-sample copy.
        assert!(
            renderer.state.pipelines.iter().any(|p| {
                p.key.needs_dest
                    && p.key.colour == ColourKind::Srgb8
                    && p.key.samples == samples
                    && p.key.dest_input == (samples == 1)
            }),
            "multisample {multisample}: destination pipeline shape"
        );
    }
}

/// One face's stencil words in guest order: function,
/// fail, depth-fail and depth-pass operations, compare
/// mask, write mask, reference. Function codes are the
/// guest compare order (0 NEVER, 2 EQUAL, 7 ALWAYS) and
/// operation codes the guest stencil order (0 KEEP,
/// 1 ZERO, 2 REPLACE).
fn face(
    func: u32,
    fail: u32,
    depth_fail: u32,
    depth_pass: u32,
    compare_mask: u32,
    write_mask: u32,
    reference: u32,
) -> [u32; 7] {
    [
        func << 25,
        fail,
        depth_fail,
        depth_pass,
        compare_mask,
        write_mask,
        reference,
    ]
}

fn stencil_words(front: [u32; 7], back: [u32; 7]) -> [u32; 14] {
    let mut words = [0; 14];
    words[..7].copy_from_slice(&front);
    words[7..].copy_from_slice(&back);
    words
}

/// A fullscreen triangle in MVP space, where facing is
/// meaningful: the authored winding is the front face (the
/// cull scenes pin that sense) and reversing the indices
/// makes it the back face. Culling stays off so both
/// windings rasterise and only the stencil state can tell
/// them apart.
fn facing_draw(colour: [f32; 4], back: bool, two_sided: bool, stencil: [u32; 14]) -> GxmDraw {
    let mut d = draw(colour);
    d.space = DrawSpace::Mvp([0.0; 16]);
    d.stencil = stencil;
    d.two_sided = two_sided;
    let gxp = d.gxp.as_mut().expect("gxp");
    gxp.cull_mode = 0;
    gxp.stencil = stencil;
    gxp.two_sided = two_sided;
    gxp.depth_write = false;
    if back {
        gxp.indices = [0u32, 2, 1]
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect::<Vec<_>>()
            .into();
    }
    d
}

/// Two-sided stencil applies each face's own function,
/// operations, masks and reference, and with two-sided
/// off the front state governs both windings. Every scene
/// marks the stencil under one face's state, probes it
/// with the other face's expectation first (blue, which
/// must not paint) and then its own (green), so swapped
/// faces, swapped references or a dropped two-sided flag
/// each land blue instead. Hosts without Vulkan skip.
#[test]
fn two_sided_stencil_applies_each_face_state() {
    let device = match Device::open() {
        Ok(device) => device,
        Err(VulkanError::LoaderUnavailable(why)) => {
            eprintln!("no usable Vulkan on this host - skipping: {why}");
            return;
        }
        Err(VulkanError::NoGraphicsDevice) => {
            eprintln!("Vulkan present but no graphics device - skipping");
            return;
        }
        Err(other) => panic!("Vulkan device open failed: {other}"),
    };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    let green = [0, 255, 0, 255];
    // A colour-masked mark: only its stencil operation lands.
    let mark = |back: bool, two_sided: bool, stencil: [u32; 14]| {
        let mut d = facing_draw([1.0, 0.0, 0.0, 1.0], back, two_sided, stencil);
        d.gxp.as_mut().expect("gxp").blend_state[0] = 0;
        d
    };
    let run = |renderer: &mut GxmSceneRenderer, draws: Vec<GxmDraw>, what: &str| {
        let pixels = drawn(
            renderer
                .draw_scene(&device, &scene(draws), clear)
                .expect(what),
        );
        texel(&pixels, 0, 0)
    };

    for back in [false, true] {
        // Function, fail operation and reference per face:
        // NEVER replaces the face's own reference (front 1,
        // back 2) through the fail operation.
        let marked = stencil_words(
            face(0, 2, 1, 1, 0xff, 0xff, 1),
            face(0, 2, 1, 1, 0xff, 0xff, 2),
        );
        let wrong = stencil_words(
            face(2, 0, 0, 0, 0xff, 0xff, 2),
            face(2, 0, 0, 0, 0xff, 0xff, 1),
        );
        let right = stencil_words(
            face(2, 0, 0, 0, 0xff, 0xff, 1),
            face(2, 0, 0, 0, 0xff, 0xff, 2),
        );
        let got = run(
            &mut renderer,
            vec![
                mark(back, true, marked),
                facing_draw([0.0, 0.0, 1.0, 1.0], back, true, wrong),
                facing_draw([0.0, 1.0, 0.0, 1.0], back, true, right),
            ],
            "per-face reference scene",
        );
        assert_eq!(got, green, "back={back} reference");

        // Write mask and depth-pass operation per face:
        // ALWAYS replaces 0xff through the pass operation,
        // landing 0x0f from the front and 0xf0 from the back.
        let marked = stencil_words(
            face(7, 1, 1, 2, 0xff, 0x0f, 0xff),
            face(7, 1, 1, 2, 0xff, 0xf0, 0xff),
        );
        let wrong = stencil_words(
            face(2, 0, 0, 0, 0xff, 0xff, 0xf0),
            face(2, 0, 0, 0, 0xff, 0xff, 0x0f),
        );
        let right = stencil_words(
            face(2, 0, 0, 0, 0xff, 0xff, 0x0f),
            face(2, 0, 0, 0, 0xff, 0xff, 0xf0),
        );
        let got = run(
            &mut renderer,
            vec![
                mark(back, true, marked),
                facing_draw([0.0, 0.0, 1.0, 1.0], back, true, wrong),
                facing_draw([0.0, 1.0, 0.0, 1.0], back, true, right),
            ],
            "per-face write mask scene",
        );
        assert_eq!(got, green, "back={back} write mask");

        // Compare mask per face, over the same marks: the
        // other face's nibble must not match 0xff, its own
        // must.
        let wrong = stencil_words(
            face(2, 0, 0, 0, 0xf0, 0xff, 0xff),
            face(2, 0, 0, 0, 0x0f, 0xff, 0xff),
        );
        let right = stencil_words(
            face(2, 0, 0, 0, 0x0f, 0xff, 0xff),
            face(2, 0, 0, 0, 0xf0, 0xff, 0xff),
        );
        let got = run(
            &mut renderer,
            vec![
                mark(back, true, marked),
                facing_draw([0.0, 0.0, 1.0, 1.0], back, true, wrong),
                facing_draw([0.0, 1.0, 0.0, 1.0], back, true, right),
            ],
            "per-face compare mask scene",
        );
        assert_eq!(got, green, "back={back} compare mask");

        // Depth-fail operation per face: a near draw writes
        // depth, a far draw fails depth under ALWAYS and
        // replaces its face's reference (front 3, back 4)
        // through the depth-fail operation; the pass
        // operation would zero it instead.
        let mut near = facing_draw(
            [0.0, 0.0, 0.0, 1.0],
            back,
            true,
            stencil_words(
                face(7, 0, 0, 0, 0xff, 0xff, 0),
                face(7, 0, 0, 0, 0xff, 0xff, 0),
            ),
        );
        {
            let gxp = near.gxp.as_mut().expect("gxp");
            gxp.depth_write = true;
            gxp.vertices = vertices_at(
                [
                    [-1.0, -1.0, -1.0, 1.0],
                    [3.0, -1.0, -1.0, 1.0],
                    [-1.0, 3.0, -1.0, 1.0],
                ],
                [0.0, 0.0, 0.0, 1.0],
            )
            .into();
        }
        let mut far = facing_draw(
            [1.0, 0.0, 0.0, 1.0],
            back,
            true,
            stencil_words(
                face(7, 1, 2, 1, 0xff, 0xff, 3),
                face(7, 1, 2, 1, 0xff, 0xff, 4),
            ),
        );
        far.gxp.as_mut().expect("gxp").vertices = vertices_at(
            [
                [-1.0, -1.0, 1.0, 1.0],
                [3.0, -1.0, 1.0, 1.0],
                [-1.0, 3.0, 1.0, 1.0],
            ],
            [1.0, 0.0, 0.0, 1.0],
        )
        .into();
        // Probes ignore the near depth (ALWAYS) so only
        // the stencil decides them.
        let probe = |colour: [f32; 4], stencil: [u32; 14]| {
            let mut d = facing_draw(colour, back, true, stencil);
            d.gxp.as_mut().expect("gxp").depth_func = 7 << 22;
            d
        };
        let wrong = stencil_words(
            face(2, 0, 0, 0, 0xff, 0xff, 4),
            face(2, 0, 0, 0, 0xff, 0xff, 3),
        );
        let right = stencil_words(
            face(2, 0, 0, 0, 0xff, 0xff, 3),
            face(2, 0, 0, 0, 0xff, 0xff, 4),
        );
        let got = run(
            &mut renderer,
            vec![
                near,
                far,
                probe([0.0, 0.0, 1.0, 1.0], wrong),
                probe([0.0, 1.0, 0.0, 1.0], right),
            ],
            "per-face depth-fail scene",
        );
        assert_eq!(got, green, "back={back} depth-fail operation");
    }

    // Two-sided off: the back winding obeys the front
    // state whole, back words poisoned to the opposite
    // answer at every step.
    let marked = stencil_words(
        face(0, 2, 1, 1, 0xff, 0xff, 1),
        face(7, 0, 0, 0, 0xff, 0xff, 2),
    );
    let wrong = stencil_words(
        face(2, 0, 0, 0, 0xff, 0xff, 2),
        face(2, 0, 0, 0, 0xff, 0xff, 1),
    );
    let right = stencil_words(
        face(2, 0, 0, 0, 0xff, 0xff, 1),
        face(2, 0, 0, 0, 0xff, 0xff, 2),
    );
    let got = run(
        &mut renderer,
        vec![
            mark(true, false, marked),
            facing_draw([0.0, 0.0, 1.0, 1.0], true, false, wrong),
            facing_draw([0.0, 1.0, 0.0, 1.0], true, false, right),
        ],
        "two-sided off scene",
    );
    assert_eq!(got, green, "two-sided off keeps the front state");

    // The enable itself: a default front face beside a
    // NEVER back face paints the back winding with
    // two-sided off, refuses it with two-sided on, and
    // still paints the front winding either way.
    let poisoned = stencil_words(
        face(7, 0, 0, 0, 0xff, 0xff, 0),
        face(0, 2, 2, 2, 0xff, 0xff, 9),
    );
    for (back, two_sided, want) in [
        (true, false, [255, 0, 0, 255]),
        (true, true, [0, 0, 0, 255]),
        (false, true, [255, 0, 0, 255]),
    ] {
        let got = run(
            &mut renderer,
            vec![facing_draw([1.0, 0.0, 0.0, 1.0], back, two_sided, poisoned)],
            "stencil enable scene",
        );
        assert_eq!(got, want, "back={back} two_sided={two_sided}");
    }
}
