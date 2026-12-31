use super::*;
use crate::capture::{BoundTexture, Scene};
use std::sync::Arc;
use vitars_platform::gpu::{BlockFormat, CompressedUpload};

#[cfg(test)]
mod yuv_tests {
    use super::*;

    /// The table-driven bulk path and the written-out reference must agree EXACTLY.
    ///
    /// The bulk path exists because a video frame is re-converted every frame and the naive
    /// loop was the largest render cost on a phone. A faster path that is not the same
    /// arithmetic is a different picture, and the difference would be a colour shift nobody
    /// would trace back to a lookup table.
    #[test]
    fn the_fast_path_matches_the_reference_conversion() {
        for profile in 0..4 {
            let tables = &YUV_TABLES[profile];
            for y in (0..=255u8).step_by(5) {
                for cb in (0..=255u8).step_by(17) {
                    for cr in (0..=255u8).step_by(17) {
                        let want = yuv_to_rgb(profile, y, cb, cr);
                        let luma = tables.luma[y as usize];
                        let got = [
                            clamp8(luma + tables.cr_r[cr as usize]),
                            clamp8(luma + tables.cb_g[cb as usize] + tables.cr_g[cr as usize]),
                            clamp8(luma + tables.cb_b[cb as usize]),
                        ];
                        assert_eq!(got, want, "profile={profile} y={y} cb={cb} cr={cr}");
                    }
                }
            }
        }
    }

    /// Studio swing: video black is 16 and video white is 235, not 0 and 255.
    #[test]
    fn studio_swing_endpoints_map_to_full_range() {
        for profile in [0, 1] {
            assert_eq!(yuv_to_rgb(profile, 16, 128, 128), [0, 0, 0]);
            assert_eq!(yuv_to_rgb(profile, 235, 128, 128), [255, 255, 255]);
        }
    }

    /// Full range: black is 0 and white is 255, so a studio-swing black (16) is NOT black.
    #[test]
    fn full_range_endpoints_are_the_byte_range() {
        for profile in [2, 3] {
            assert_eq!(yuv_to_rgb(profile, 0, 128, 128), [0, 0, 0]);
            assert_eq!(yuv_to_rgb(profile, 255, 128, 128), [255, 255, 255]);
            assert_eq!(yuv_to_rgb(profile, 16, 128, 128), [16, 16, 16]);
        }
    }

    /// The two matrices differ where they should: pure red (Cr high) is redder under BT.601's
    /// smaller Cr->R weight than ... no - BT.709's Cr->R weight is the LARGER, so the same Cr
    /// gives more red under 709, and less green taken away.
    fn yuv_texture(base_format: u32, swizzle: u32, pixels: Vec<u8>) -> BoundTexture {
        BoundTexture {
            pixels_id: crate::capture::next_pixels_id(),
            unit: 0,
            base_format,
            swizzle,
            tex_type: 0,
            width: 4,
            height: 2,
            stride: 8,
            faces: 1,
            face_bytes: pixels.len() as u32,
            levels: 1,
            declared_levels: 1,
            data_addr: 0x1000,
            pixels: pixels.into(),
            u_addr_mode: 0,
            v_addr_mode: 0,
            lod_bias: 0,
            lod_min: 0,
            min_filter: 0,
            mag_filter: 0,
            mip_filter: 0,
            gamma: 0,
            yuv_profile: 0,
        }
    }

    /// YUV420P3 is three planes (Y, then Cb, then Cr at half resolution in both axes;
    /// the swizzle's YVU form swaps the chroma planes) and YUV422 is packed pairs whose
    /// swizzle names the byte order. Both convert with the same profile arithmetic as
    /// the two-plane form.
    #[test]
    fn three_plane_and_packed_yuv_decode_with_their_swizzles() {
        // 4x2: luma rows of stride 8, then one Cb row and one Cr row of stride 8.
        let mut p3 = vec![0u8; 32];
        p3[..16].fill(100);
        p3[16..24].fill(90);
        p3[24..32].fill(160);
        assert_eq!(level_layout(0x91, 0, 4, 2, 0).map(|l| l.bytes), Some(32));
        let mut work = BuildWork::default();
        let (_, _, rgba, _) =
            decode_texture_rgba8_counted(&yuv_texture(0x91, 0, p3.clone()), &mut work);
        let want = yuv_to_rgb(0, 100, 90, 160);
        assert_eq!(&rgba[..4], &[want[0], want[1], want[2], 255]);
        let (_, _, rgba, _) =
            decode_texture_rgba8_counted(&yuv_texture(0x91, 0x1000, p3), &mut work);
        let want = yuv_to_rgb(0, 100, 160, 90);
        assert_eq!(&rgba[..4], &[want[0], want[1], want[2], 255], "YVU swaps planes");

        // Packed 4:2:2: one chroma pair serves two luma samples in a row.
        assert_eq!(level_layout(0x92, 1, 4, 2, 0).map(|l| l.bytes), Some(32));
        let mut yuyv = vec![0u8; 32];
        yuyv[..8].copy_from_slice(&[100, 90, 110, 160, 100, 90, 110, 160]);
        let (_, _, rgba, _) =
            decode_texture_rgba8_counted(&yuv_texture(0x92, 0, yuyv), &mut work);
        let (a, b) = (yuv_to_rgb(0, 100, 90, 160), yuv_to_rgb(0, 110, 90, 160));
        assert_eq!(&rgba[..4], &[a[0], a[1], a[2], 255]);
        assert_eq!(&rgba[4..8], &[b[0], b[1], b[2], 255]);
        let mut uyvy = vec![0u8; 32];
        uyvy[..8].copy_from_slice(&[90, 100, 160, 110, 90, 100, 160, 110]);
        let (_, _, rgba, _) =
            decode_texture_rgba8_counted(&yuv_texture(0x92, 0x2000, uyvy), &mut work);
        assert_eq!(&rgba[..4], &[a[0], a[1], a[2], 255], "UYVY byte order");
        assert_eq!(&rgba[4..8], &[b[0], b[1], b[2], 255]);
        // The remaining two orders swap which chroma byte is Cb.
        let mut yvyu = vec![0u8; 32];
        yvyu[..8].copy_from_slice(&[100, 160, 110, 90, 100, 160, 110, 90]);
        let (_, _, rgba, _) =
            decode_texture_rgba8_counted(&yuv_texture(0x92, 0x1000, yvyu), &mut work);
        assert_eq!(&rgba[..4], &[a[0], a[1], a[2], 255], "YVYU byte order");
        let mut vyuy = vec![0u8; 32];
        vyuy[..8].copy_from_slice(&[160, 100, 90, 110, 160, 100, 90, 110]);
        let (_, _, rgba, _) =
            decode_texture_rgba8_counted(&yuv_texture(0x92, 0x3000, vyuy), &mut work);
        assert_eq!(&rgba[..4], &[a[0], a[1], a[2], 255], "VYUY byte order");
        assert_eq!(&rgba[4..8], &[b[0], b[1], b[2], 255]);
    }

    #[test]
    fn bt709_weights_red_more_and_green_less_than_bt601() {
        let a = yuv_to_rgb(0, 100, 128, 200);
        let b = yuv_to_rgb(1, 100, 128, 200);
        assert!(b[0] > a[0] && b[1] > a[1], "601 {a:?} vs 709 {b:?}");
    }
}

#[cfg(test)]
mod geometry_tests {
    //! Content-free tests for the geometry-stage logic the render output depends on:
    //! triangle-strip winding normalization, per-`SceGxmCullMode` back-face culling, and
    //! the depth-compare function. No game data. These pin the decisions the software
    //! rasterizer and the GPU builder ([`RenderSceneBuilder::build`]) both make, so the two
    //! paths stay in lockstep.
    use super::*;
    use crate::capture::RenderState;

    fn strip_draw(indices: &[u16]) -> Draw {
        Draw {
            fragment_program_header: 0,
            primitive: PRIM_TRIANGLE_STRIP,
            index_format: 0,
            index_count: indices.len() as u32,
            vertices: Arc::from(&[][..]),
            vertex_stride: 1,
            attributes: vec![].into(),
            indices: indices
                .iter()
                .flat_map(|i| i.to_le_bytes())
                .collect::<Vec<u8>>()
                .into(),
            uniforms: vec![],
            textures: vec![].into(),
            vertex_textures: std::sync::Arc::from(&[][..]),
            render_state: std::sync::Arc::new(RenderState::default()),
            blend: crate::capture::BlendState::default(),
            exposure: 1.0,
            material: crate::capture::FragmentMaterial::default(),
            world: [
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ],
            vprog: crate::capture::no_program(),
            fprog: crate::capture::no_program(),
            fprog_patched_vprog: crate::capture::no_program(),
            vert_sa: std::sync::Arc::from(&[][..]),
            frag_sa: std::sync::Arc::from(&[][..]),
            frag_sa_addr: 0,
            mem_windows: Vec::new(),
            frag_mem_windows: Vec::new(),
            frag_store_windows: Vec::new(),
            shader_expanded: false,
        }
    }

    /// A minimal MVP triangle-list draw placed at `world`, with a position-only vertex
    /// stream and a per-vertex colour (so `interpret_draw` does not skip it).
    fn located_draw(world: [f32; 3], verts: &[[f32; 3]], mvp: [f32; 16]) -> Draw {
        let mut d = strip_draw(&[0, 1, 2]);
        d.primitive = PRIM_TRIANGLES;
        d.vertex_stride = 16;
        d.vertices = verts
            .iter()
            .flat_map(|p| {
                let mut b: Vec<u8> = p.iter().flat_map(|c| c.to_le_bytes()).collect();
                b.extend_from_slice(&[255, 255, 255, 255]); // colour, at offset 12
                b
            })
            .collect();
        d.attributes = vec![
            crate::capture::VertexAttribute {
                stream_index: 0,
                offset: 0,
                format: 3, // F32
                component_count: 3,
                reg_index: 0,
            },
            crate::capture::VertexAttribute {
                stream_index: 0,
                offset: 12,
                format: 0, // U8N
                component_count: 4,
                reg_index: 1,
            },
        ]
        .into();
        d.uniforms = mvp.to_vec();
        d.world[12] = world[0];
        d.world[13] = world[1];
        d.world[14] = world[2];
        d
    }

    #[test]
    fn recompiled_ndc_quad_with_large_bank_is_not_mvp() {
        // A post/composite quad: positions already clip-space, parameter bank
        // sixteen floats. Bank size alone must not make it MVP space, or the
        // sticky guest cull mode culls the whole quad.
        let quad = [
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
        ];
        let mut d = located_draw([0.0; 3], &quad, [0.25; 16]);
        d.indices = [0u16, 1, 2, 0, 2, 3]
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect::<Vec<u8>>()
            .into();
        d.index_count = 6;
        assert!(matches!(
            interpret_draw_for(&d, true).space,
            Space::Ndc
        ));
        // Fixed-function placement keeps the bank-size heuristic.
        assert!(matches!(
            interpret_draw_for(&d, false).space,
            Space::Mvp(_)
        ));
        // Object-space positions stay MVP even when recompiled.
        let mesh = [
            [-2.0, -2.0, 0.0],
            [2.0, -2.0, 0.0],
            [2.0, 2.0, 0.0],
            [-2.0, 2.0, 0.0],
        ];
        let mut d = located_draw([0.0; 3], &mesh, [0.25; 16]);
        d.indices = [0u16, 1, 2, 0, 2, 3]
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect::<Vec<u8>>()
            .into();
        d.index_count = 6;
        assert!(matches!(
            interpret_draw_for(&d, true).space,
            Space::Mvp(_)
        ));
        // A pixel-space post quad (depth write off) is likewise not MVP.
        let pixels = [
            [0.0, 0.0, 0.0],
            [720.0, 0.0, 0.0],
            [720.0, 408.0, 0.0],
            [0.0, 408.0, 0.0],
        ];
        let mut d = located_draw([0.0; 3], &pixels, [0.25; 16]);
        d.indices = [0u16, 1, 2, 0, 2, 3]
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect::<Vec<u8>>()
            .into();
        d.index_count = 6;
        std::sync::Arc::make_mut(&mut d.render_state).front_depth_write =
            SCE_GXM_DEPTH_WRITE_DISABLED;
        assert!(matches!(
            interpret_draw_for(&d, true).space,
            Space::Ndc
        ));
    }

    #[test]
    fn two_sided_back_state_splits_into_face_passes() {
        // Front faces never pass depth and write no colour; back
        // faces always pass and shade. One draw carrying only the
        // front state renders the back triangles wrong.
        let mesh = [
            [-2.0, -2.0, 0.0],
            [2.0, -2.0, 0.0],
            [2.0, 2.0, 0.0],
            [-2.0, 2.0, 0.0],
        ];
        let mut mvp = [0f32; 16];
        mvp[0] = 1.0;
        mvp[5] = 1.0;
        mvp[10] = 1.0;
        mvp[15] = 1.0;
        let mut d = located_draw([0.0; 3], &mesh, mvp);
        d.indices = [0u16, 1, 2, 0, 2, 1]
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect::<Vec<u8>>()
            .into();
        d.index_count = 6;
        d.vprog = Arc::from(&[1u8][..]);
        d.fprog = Arc::from(&[1u8][..]);
        {
            let rs = std::sync::Arc::make_mut(&mut d.render_state);
            rs.two_sided = 1;
            rs.cull_mode = 0;
            rs.front_depth_func = 0; // NEVER
            rs.back_depth_func = 7 << 22; // ALWAYS
            rs.front_depth_write = SCE_GXM_DEPTH_WRITE_DISABLED;
            rs.back_depth_write = 0;
            rs.front_fragment_program_enable = SCE_GXM_FRAGMENT_PROGRAM_DISABLED;
            rs.back_fragment_program_enable = 0;
            rs.front_stencil_ref = 3;
            rs.back_stencil_ref = 5;
        }
        let scene = Scene {
            completed_early: false,
            notifications: [None; 2],
            deferred_id: 0,
            precompile: Default::default(),
            color: None,
            depth: None,
            multisample: 0,
            target_extent: None,
            draws: vec![d],
        };
        let built = RenderSceneBuilder::new().build(&scene);
        assert_eq!(built.draws.len(), 2, "one pass per face");
        let (front, back) = (&built.draws[0], &built.draws[1]);
        let fg = front.gxp.as_ref().expect("front gxp");
        let bg = back.gxp.as_ref().expect("back gxp");
        assert_eq!(
            (fg.cull_mode, fg.depth_func, fg.depth_write, fg.fragment_program_enabled),
            (1, 0, false, false),
            "front pass keeps front faces under front state"
        );
        assert_eq!(
            (bg.cull_mode, bg.depth_func, bg.depth_write, bg.fragment_program_enabled),
            (2, 7 << 22, true, true),
            "back pass keeps back faces under back state"
        );
        assert!(!front.two_sided && !back.two_sided);
        assert_eq!(front.stencil[6], 3);
        assert_eq!(front.stencil[13], 3, "front stencil on both faces");
        assert_eq!(back.stencil[6], 5, "back stencil on both faces");
        assert_eq!(back.stencil[13], 5);
        assert!(!front.opaque && back.opaque, "opaque follows face depth write");
    }

    #[test]
    fn locate_groups_draws_by_placement_and_projects_them() {
        // An MVP that just translates z into w, so a vertex at z=1 lands at the centre
        // of the raster: the projection is exercised without inventing a camera.
        let mut mvp = [0f32; 16];
        mvp[0] = 1.0;
        mvp[5] = 1.0;
        mvp[10] = 1.0;
        mvp[11] = 1.0; // w = z
        let tri = [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]];
        let scene = Scene {
            completed_early: false,
            notifications: [None; 2],
            deferred_id: 0,
            precompile: Default::default(),
            color: None,
            depth: None,
            multisample: 0,
            target_extent: None,
            draws: vec![
                located_draw([10.0, 0.0, 5.0], &tri, mvp),
                // Same placement as the first: one object drawn in two passes.
                located_draw([10.0, 0.0, 5.0], &tri, mvp),
                located_draw([-3.0, 1.0, 2.0], &tri, mvp),
            ],
        };
        let found = locate_scene(&scene, 100, 100);
        assert_eq!(found.len(), 2, "draws sharing a placement are ONE object");
        assert_eq!(found[0].draws, vec![0, 1]);
        assert_eq!(found[0].world, [10.0, 0.0, 5.0]);
        assert_eq!(found[1].world, [-3.0, 1.0, 2.0]);
        // Ordering is the scene's own submission order, so two reports line up.
        assert!(found[0].draws[0] < found[1].draws[0]);
        // x=0,y=0 with w=z projects to the centre of the raster.
        assert_eq!(found[0].centroid, Some([50.0, 50.0]));
        assert_eq!(found[0].distance, Some(1.0));
    }

    #[test]
    fn locate_reports_object_heading_in_pad_bearing_convention() {
        let mut mvp = [0f32; 16];
        mvp[0] = 1.0;
        mvp[5] = 1.0;
        mvp[10] = 1.0;
        mvp[11] = 1.0;
        let tri = [[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]];

        // Identity rotation: local +X lies along world +X (bearing 0) and local +Z
        // along world +Z (bearing -90, since bearings increase toward world -Z). Same
        // convention as the `lang=` stick directive, so a commanded bearing and a
        // measured heading are directly comparable numbers.
        let d = located_draw([0.0, 0.0, 0.0], &tri, mvp);
        let found = locate_scene(
            &Scene {
                completed_early: false,
                notifications: [None; 2],
                deferred_id: 0,
                precompile: Default::default(),
                color: None,
                depth: None,
                multisample: 0,
                target_extent: None,
                draws: vec![d.clone()],
            },
            100,
            100,
        );
        let h = found[0]
            .heading
            .expect("an identity rotation has a heading");
        assert!(
            (h[0] - 0.0).abs() < 1e-3,
            "local +X is bearing 0, got {}",
            h[0]
        );
        assert!(
            (h[1] + 90.0).abs() < 1e-3,
            "local +Z is bearing -90, got {}",
            h[1]
        );

        // Rotate 90 degrees so local +X points along world -Z: bearing 90.
        let mut turned = d.clone();
        turned.world[0] = 0.0;
        turned.world[2] = -1.0;
        turned.world[8] = 1.0;
        turned.world[10] = 0.0;
        let found = locate_scene(
            &Scene {
                completed_early: false,
                notifications: [None; 2],
                deferred_id: 0,
                precompile: Default::default(),
                color: None,
                depth: None,
                multisample: 0,
                target_extent: None,
                draws: vec![turned],
            },
            100,
            100,
        );
        let h = found[0].heading.unwrap();
        assert!(
            (h[0] - 90.0).abs() < 1e-3,
            "expected bearing 90, got {}",
            h[0]
        );

        // A world matrix with no in-plane rotation at all reports no heading rather
        // than a fabricated zero.
        let mut flat = d;
        flat.world[0] = 0.0;
        flat.world[2] = 0.0;
        let found = locate_scene(
            &Scene {
                completed_early: false,
                notifications: [None; 2],
                deferred_id: 0,
                precompile: Default::default(),
                color: None,
                depth: None,
                multisample: 0,
                target_extent: None,
                draws: vec![flat],
            },
            100,
            100,
        );
        assert_eq!(found[0].heading, None);
    }

    #[test]
    fn locate_ids_track_geometry_not_draw_index() {
        // The identity has to survive the draw list being rebuilt, because that is what
        // happens every frame: a delta matched on draw index reports huge motion for a
        // world that barely moved.
        let mut mvp = [0f32; 16];
        mvp[0] = 1.0;
        mvp[5] = 1.0;
        mvp[10] = 1.0;
        mvp[11] = 1.0;
        let car = [[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]];
        let other = [[0.0, 0.0, 2.0], [5.0, 0.0, 2.0], [0.0, 5.0, 2.0]];

        let before = Scene {
            completed_early: false,
            notifications: [None; 2],
            deferred_id: 0,
            precompile: Default::default(),
            color: None,
            depth: None,
            multisample: 0,
            target_extent: None,
            draws: vec![located_draw([0.0, 0.0, 0.0], &car, mvp)],
        };
        // Next frame: something new is submitted first, and the car has moved.
        let after = Scene {
            completed_early: false,
            notifications: [None; 2],
            deferred_id: 0,
            precompile: Default::default(),
            color: None,
            depth: None,
            multisample: 0,
            target_extent: None,
            draws: vec![
                located_draw([99.0, 0.0, 0.0], &other, mvp),
                located_draw([1.0, 0.0, 0.0], &car, mvp),
            ],
        };
        let a = locate_scene(&before, 100, 100);
        let b = locate_scene(&after, 100, 100);
        assert_eq!(a.len(), 1);
        assert_eq!(b.len(), 2);
        // The car is at draw 0 in one frame and draw 1 in the next, but keeps its id.
        assert_eq!(a[0].draws, vec![0]);
        assert_eq!(b[1].draws, vec![1]);
        assert_eq!(a[0].id, b[1].id, "same geometry, same identity");
        assert_ne!(a[0].id, b[0].id, "different geometry, different identity");
    }

    #[test]
    fn strip_winding_is_normalized_per_triangle() {
        // A strip's triangles alternate winding; `tri_indices` un-flips the odd ones so
        // every triangle presents the facing a triangle-list triangle would - the premise
        // the cull test relies on.
        let d = strip_draw(&[0, 1, 2, 3, 4]);
        assert_eq!(tri_indices(&d, 0), [0, 1, 2]); // even: as-is
        assert_eq!(tri_indices(&d, 1), [1, 3, 2]); // odd: [1,2,3] with last two swapped
        assert_eq!(tri_indices(&d, 2), [2, 3, 4]); // even: as-is
    }

    #[test]
    fn list_and_fan_indices() {
        let mut d = strip_draw(&[0, 1, 2, 3, 4, 5]);
        d.primitive = PRIM_TRIANGLES;
        assert_eq!(tri_indices(&d, 0), [0, 1, 2]);
        assert_eq!(tri_indices(&d, 1), [3, 4, 5]);
        d.primitive = PRIM_TRIANGLE_FAN;
        assert_eq!(tri_indices(&d, 0), [0, 1, 2]);
        assert_eq!(tri_indices(&d, 1), [0, 2, 3]);
        assert_eq!(tri_indices(&d, 2), [0, 3, 4]);
    }

    #[test]
    fn triangle_count_by_topology() {
        let mut d = strip_draw(&[0, 1, 2, 3, 4]); // 5 indices
        assert_eq!(triangle_count(&d), 3); // strip / fan: idx - 2
        d.primitive = PRIM_TRIANGLE_FAN;
        assert_eq!(triangle_count(&d), 3);
        d.primitive = PRIM_TRIANGLES;
        d.index_count = 6;
        assert_eq!(triangle_count(&d), 2); // list: idx / 3
        d.primitive = PRIM_LINES;
        assert_eq!(triangle_count(&d), 0, "a line list emits no TRIANGLES");
    }

    /// A line or point list emits no triangles, and used to be dropped for it. It is now
    /// carried to the recompiled path with the guest's OWN index order and the matching
    /// Vulkan topology - see `direct_topology_stride` and `gpu::gxm_topology`.
    ///
    /// The truncation half is the one that would fail silently: Vulkan draws exactly the
    /// index count it is given, so a trailing half-line would make it read a vertex the
    /// guest never named.
    #[test]
    fn a_line_or_point_list_is_carried_through_at_its_own_stride() {
        assert_eq!(direct_topology_stride(PRIM_LINES), Some(2));
        assert_eq!(direct_topology_stride(PRIM_POINTS), Some(1));
        for p in [PRIM_TRIANGLES, PRIM_TRIANGLE_STRIP, PRIM_TRIANGLE_FAN] {
            assert_eq!(
                direct_topology_stride(p),
                None,
                "a triangle topology is EXPANDED, not passed through"
            );
        }
        // Five indices of a line list are two whole lines and a leftover; the leftover is
        // dropped rather than read as half of a line that has no second vertex.
        let d = strip_draw(&[0, 1, 2, 3, 4]);
        let n = direct_topology_stride(PRIM_LINES).expect("lines have a stride");
        assert_eq!((d.index_count as usize / n) * n, 4);
    }

    /// The edge-list encoding is groups of four index words - three vertex indices and a
    /// `SceGxmEdgeEnableFlags` word (see `PRIM_TRIANGLE_EDGES` for the measurement). The
    /// validity test is what keeps a buffer that CONTRADICTS that reading from being drawn
    /// under it.
    #[test]
    fn an_edge_list_is_validated_against_the_packed_reading() {
        // The measured buffer shape: [i0, i1, i2, flags] x groups, flags in {0x100..0x700}.
        let mut d = strip_draw(&[0, 1, 2, 0x700, 3, 4, 5, 0x500, 6, 7, 8, 0x300]);
        d.primitive = PRIM_TRIANGLE_EDGES;
        assert!(edge_list_matches_packed_reading(&d));
        // A fourth word with a bit outside the three flag bits refuses the reading.
        let mut bad = strip_draw(&[0, 1, 2, 0x701]);
        bad.primitive = PRIM_TRIANGLE_EDGES;
        assert!(!edge_list_matches_packed_reading(&bad));
        // Flags of ZERO are a valid (empty) triangle, not a refusal.
        let mut none = strip_draw(&[0, 1, 2, 0]);
        none.primitive = PRIM_TRIANGLE_EDGES;
        assert!(edge_list_matches_packed_reading(&none));
        // A trailing partial group is outside the whole-group count and does not refuse.
        let mut tail = strip_draw(&[0, 1, 2, 0x700, 9, 9]);
        tail.primitive = PRIM_TRIANGLE_EDGES;
        assert!(edge_list_matches_packed_reading(&tail));
    }

    /// A screen triangle (Y-down, as `project` emits) with a chosen facing. `[a,b,c]` here
    /// has POSITIVE `edge` area (the front face by the convention pinned in `cull_backface`
    /// and validated against the title's ground plane); swapping the last two flips it.
    fn tri(front: bool) -> [[f32; 4]; 3] {
        let a = [0.0, 0.0, 0.0, 1.0];
        let b = [1.0, 0.0, 0.0, 1.0];
        let c = [0.0, 1.0, 0.0, 1.0];
        if front { [a, b, c] } else { [a, c, b] }
    }

    #[test]
    fn cull_mode_discards_the_back_face_only() {
        let (f, b) = (tri(true), tri(false));
        let (af, ab) = (edge(&f[0], &f[1], &f[2]), edge(&b[0], &b[1], &b[2]));
        assert!(
            af > 0.0 && ab < 0.0,
            "front area positive, back negative: {af} {ab}"
        );
        // CCW-cull discards the back face (area < 0), keeps the front.
        assert!(!cull_backface(af, SCE_GXM_CULL_CCW));
        assert!(cull_backface(ab, SCE_GXM_CULL_CCW));
        // CW-cull is the mirror image.
        assert!(cull_backface(af, SCE_GXM_CULL_CW));
        assert!(!cull_backface(ab, SCE_GXM_CULL_CW));
        // NONE keeps both faces (the double-sided body panels).
        assert!(!cull_backface(af, SCE_GXM_CULL_NONE));
        assert!(!cull_backface(ab, SCE_GXM_CULL_NONE));
    }

    #[test]
    fn depth_func_semantics() {
        const NEVER: u32 = 0x0000_0000;
        const LESS: u32 = 0x0040_0000;
        const EQUAL: u32 = 0x0080_0000;
        const LESS_EQUAL: u32 = 0x00C0_0000;
        const GREATER: u32 = 0x0100_0000;
        const ALWAYS: u32 = 0x01C0_0000;
        // LESS_EQUAL (GXM default + this title's opaque draws): nearer passes AND a
        // coincident later face ties and repaints.
        assert!(depth_passes(4.0, 5.0, LESS_EQUAL));
        assert!(depth_passes(5.0, 5.0, LESS_EQUAL));
        assert!(!depth_passes(6.0, 5.0, LESS_EQUAL));
        // LESS is strict: a coincident face does NOT repaint (first-drawn wins).
        assert!(depth_passes(4.0, 5.0, LESS));
        assert!(!depth_passes(5.0, 5.0, LESS));
        // The rest of the enum reproduces rather than collapsing to LESS.
        assert!(depth_passes(6.0, 5.0, GREATER) && !depth_passes(4.0, 5.0, GREATER));
        assert!(depth_passes(5.0, 5.0, EQUAL) && !depth_passes(4.0, 5.0, EQUAL));
        assert!(depth_passes(9.0, 5.0, ALWAYS) && !depth_passes(9.0, 5.0, NEVER));
        // The +inf-cleared buffer: any finite fragment passes LESS_EQUAL.
        assert!(depth_passes(100.0, f32::INFINITY, LESS_EQUAL));
    }

    /// [`project`] must resolve visibility from the projected view distance `w`, not the clip
    /// `z` - see its doc comment for the measurement that established this. The two properties
    /// that matter are pinned here: a nearer surface must produce a SMALLER depth (so the
    /// guest's LESS/LESS_EQUAL func means "nearer wins"), and the clip `z` must not influence
    /// it at all (this title emits a clip `z` that is a combination of the x/y/w rows, so
    /// `z/w` is constant per screen position and carries no depth).
    #[test]
    fn depth_comes_from_w_not_clip_z() {
        // A projection whose z row is a copy of the w row plus an x/y mix - the degenerate
        // shape this title's vertex programs emit, where z/w depends only on screen position.
        // Column-major, as `transform` reads it: m[2],m[6],m[10],m[14] is the z column.
        let mut m = [0.0f32; 16];
        m[0] = 1.0; // x = X
        m[5] = 1.0; // y = Y
        m[11] = 1.0; // w = Z  (view distance)
        m[2] = 0.5; // z = 0.5*X + 0.25*Y + Z  -> z/w = 0.5*(x/w) + 0.25*(y/w) + 1
        m[6] = 0.25;
        m[10] = 1.0;
        let space = Space::Mvp(m);
        let at = |x: f32, y: f32, z: f32| {
            let v = Vertex {
                pos: [x, y, z],
                uv: [0.0; 2],
                color: [255; 4],
                normal: [0.0; 3],
            };
            project(&v, &space, 100, 100, 1.0, None).expect("in front of the eye")
        };

        // Same screen position (x/w, y/w equal), different distances.
        let near = at(2.0, 4.0, 10.0);
        let far = at(4.0, 8.0, 20.0);
        assert!(
            (near[0] - far[0]).abs() < 1e-5 && (near[1] - far[1]).abs() < 1e-5,
            "same pixel"
        );
        assert!(
            near[2] < far[2],
            "nearer must be smaller: {} vs {}",
            near[2],
            far[2]
        );
        assert!(
            depth_passes(near[2], far[2], 0x00C0_0000),
            "nearer wins under LESS_EQUAL"
        );

        // The clip z of both is identical (the degenerate case), so a z/w depth would tie and
        // let submission order decide - which is exactly the failure this model removes.
        let zw = |x: f32, y: f32, z: f32| {
            let c = transform(&m, x, y, z);
            c[2] / c[3]
        };
        assert!(
            (zw(2.0, 4.0, 10.0) - zw(4.0, 8.0, 20.0)).abs() < 1e-6,
            "the fixture's clip z/w carries no depth, by construction"
        );

        // Depth is screen-linear (affine in 1/w), so it interpolates exactly across a triangle:
        // the midpoint in screen space of two vertices has the mean of their depths.
        let mid = at(3.0, 6.0, 15.0);
        let half = 0.5 * (1.0 / 10.0 + 1.0 / 20.0);
        assert!((mid[3] - 1.0 / 15.0).abs() < 1e-6);
        assert!((-half - (near[2] + far[2]) / 2.0).abs() < 1e-6);
    }

    // the top-down map, and the travelling-origin correction

    /// An axis-aligned quad on the XZ plane at height `y`, spanning `[x0,x1] x [z0,z1]`,
    /// as a two-triangle list whose vertices are already in world space (identity world
    /// matrix). `depth_write` off marks it an overlay - a skydome, in the case that
    /// matters.
    fn ground_quad(y: f32, x0: f32, z0: f32, x1: f32, z1: f32, depth_write: bool) -> Draw {
        let mut d = located_draw(
            [0.0, 0.0, 0.0],
            &[[x0, y, z0], [x1, y, z0], [x1, y, z1], [x0, y, z1]],
            {
                let mut m = [0f32; 16];
                m[0] = 1.0;
                m[5] = 1.0;
                m[10] = 1.0;
                m[11] = 1.0;
                m
            },
        );
        d.primitive = PRIM_TRIANGLES;
        d.index_count = 6;
        d.indices = [0u16, 1, 2, 0, 2, 3]
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect();
        // The REAL GXM attribute format codes, so `layout_of` recognizes the position and
        // the colour and `interpret_draw` therefore does not skip the draw as having no
        // colour source. (`located_draw` predates the map and gets away with placeholder
        // codes because `locate_scene` never consults `DrawInterp::skip`.)
        // Through a fresh list rather than in place: the field is a shared `Arc` now (see
        // `capture::Draw::attributes`), which is exactly the point - a draw does not own its
        // layout, the vertex program does.
        let mut attrs = d.attributes.to_vec();
        attrs[0].format = FORMAT_F32;
        attrs[1].format = FORMAT_U8N;
        d.attributes = attrs.into();
        if !depth_write {
            // The state is shared now, so a test that wants a variant makes its own.
            let mut rs = *d.render_state;
            rs.front_depth_write = SCE_GXM_DEPTH_WRITE_DISABLED;
            d.render_state = std::sync::Arc::new(rs);
        }
        d
    }

    fn square_view(extent: [f32; 4], n: u32) -> MapView {
        MapView {
            extent,
            width: n,
            height: n,
        }
    }

    #[test]
    fn map_view_round_trips_and_puts_minus_z_up_the_image() {
        let v = square_view([-100.0, -50.0, 100.0, 150.0], 200);
        // Round trip: a pixel centre maps to a world position and back.
        for (px, py) in [(0.0, 0.0), (57.0, 133.0), (199.0, 199.0)] {
            let w = v.world_of(px, py);
            let back = v.pixel_of(w[0], w[1]);
            assert!(
                (back[0] - px).abs() < 1e-3 && (back[1] - py).abs() < 1e-3,
                "{px},{py}"
            );
        }
        // Orientation, which is the part a caller cannot check by eye without a title in
        // front of it: +X is right, and world -Z is UP the image (smaller y).
        let origin = v.pixel_of(0.0, 0.0);
        assert!(v.pixel_of(50.0, 0.0)[0] > origin[0], "+X goes right");
        assert!(
            v.pixel_of(0.0, -40.0)[1] < origin[1],
            "-Z goes up the image"
        );
        // Scale is world units per pixel on each axis, independently.
        assert!((v.scale()[0] - 1.0).abs() < 1e-6 && (v.scale()[1] - 1.0).abs() < 1e-6);
    }

    /// The whole point of [`origin_drift`]: a frame in which the coordinate origin moved
    /// must not be read as a frame in which the scenery moved.
    #[test]
    fn origin_drift_finds_the_shared_shift_and_leaves_the_real_mover() {
        let obj = |id: u64, w: [f32; 3]| ObjectLoc {
            id,
            draws: vec![0],
            world: w,
            heading: None,
            screen: None,
            centroid: None,
            distance: None,
            triangles: 1,
            sprites: false,
        };
        let shift = [-11.7, -0.66, -19.92];
        let mut prev = Vec::new();
        let mut now = Vec::new();
        for i in 0..20u64 {
            let p = [i as f32 * 3.0, 0.0, i as f32 * 7.0];
            prev.push(obj(i, p));
            // Bolted down: its coordinates change by the origin's displacement alone.
            now.push(obj(i, [p[0] + shift[0], p[1] + shift[1], p[2] + shift[2]]));
        }
        // One object that genuinely moved, by a completely different vector.
        let car = [500.0, -50.0, 300.0];
        prev.push(obj(999, car));
        now.push(obj(
            999,
            [
                car[0] + shift[0] + 12.0,
                car[1] + shift[1],
                car[2] + shift[2] + 8.0,
            ],
        ));

        let d = origin_drift(&prev, &now, 0.05).expect("a match");
        assert!(
            d.reliable(),
            "a scene that is 20/21 static must yield a majority"
        );
        for k in 0..3 {
            assert!(
                (d.delta[k] - shift[k]).abs() < 1e-3,
                "axis {k}: {:?}",
                d.delta
            );
        }
        assert_eq!(d.agreed, 20, "the mover must not be counted in the cluster");
        assert_eq!(d.matched, 21);

        // And with the drift removed, the mover's residual is its TRUE motion while every
        // static object reads zero - the property navigation depends on.
        for (p, n) in prev.iter().zip(now.iter()) {
            let resid: Vec<f32> = (0..3)
                .map(|k| n.world[k] - p.world[k] - d.delta[k])
                .collect();
            let mag = (resid[0] * resid[0] + resid[1] * resid[1] + resid[2] * resid[2]).sqrt();
            if n.id == 999 {
                assert!(
                    (mag - (12.0f32 * 12.0 + 8.0 * 8.0).sqrt()).abs() < 1e-2,
                    "mover {mag}"
                );
            } else {
                assert!(mag < 1e-3, "static object read as moving: {mag}");
            }
        }
    }

    #[test]
    fn origin_drift_refuses_to_guess_when_nothing_agrees() {
        let obj = |id: u64, w: [f32; 3]| ObjectLoc {
            id,
            draws: vec![0],
            world: w,
            heading: None,
            screen: None,
            centroid: None,
            distance: None,
            triangles: 1,
            sprites: false,
        };
        // Every object moved by a different amount: there is no origin displacement to
        // find, and inventing one would silently corrupt every delta in the report.
        let prev: Vec<ObjectLoc> = (0..12u64).map(|i| obj(i, [0.0, 0.0, 0.0])).collect();
        let now: Vec<ObjectLoc> = (0..12u64)
            .map(|i| obj(i, [i as f32 * 5.0, 0.0, i as f32 * -3.0]))
            .collect();
        let d = origin_drift(&prev, &now, 0.05).expect("objects did match");
        assert!(
            !d.reliable(),
            "no majority must be reported as unreliable, not as a vector"
        );
        // Too small a sample is also not a majority worth trusting.
        let d2 = origin_drift(&prev[..3], &now[..3], 0.05).unwrap();
        assert!(!d2.reliable());
    }

    /// A row of identical fence posts drifting further than their own spacing. Matching on
    /// raw proximity pairs each post with its NEIGHBOUR and reports the fence as moving;
    /// matching against the drift-corrected expectation pairs each post with itself.
    #[test]
    fn world_motion_matches_a_repeated_mesh_to_itself_not_its_neighbour() {
        let post = |w: [f32; 3]| ObjectLoc {
            id: 0xfeed_face,
            draws: vec![0],
            world: w,
            heading: None,
            screen: None,
            centroid: None,
            distance: None,
            triangles: 143,
            sprites: false,
        };
        let spacing = 20.0;
        let drift = [-23.0, 0.0, 0.0];
        let prev: Vec<ObjectLoc> = (0..8)
            .map(|i| post([i as f32 * spacing, 0.0, 0.0]))
            .collect();
        let now: Vec<ObjectLoc> = (0..8)
            .map(|i| post([i as f32 * spacing + drift[0], 0.0, 0.0]))
            .collect();
        for o in &now {
            let (_, mag) = world_motion(&prev, o, drift).expect("matched");
            assert!(
                mag < 1e-3,
                "a static post must read 0, got {mag} at {:?}",
                o.world
            );
        }
        // The naive version this replaced: nearest RAW candidate, i.e. drift of zero.
        // Kept as a test so the bug cannot come back quietly.
        let naive: Vec<f32> = now
            .iter()
            .filter_map(|o| world_motion(&prev, o, [0.0; 3]).map(|(_, m)| m))
            .collect();
        assert!(
            naive.iter().any(|m| *m > 1.0),
            "the uncorrected match should mis-pair posts - if it no longer does, this \
             fixture stopped exercising the bug: {naive:?}"
        );
    }

    #[test]
    fn map_keeps_the_higher_surface_and_measures_its_height() {
        // A wide floor with a small block standing on it.
        let scene = Scene {
            completed_early: false,
            notifications: [None; 2],
            deferred_id: 0,
            precompile: Default::default(),
            color: None,
            depth: None,
            multisample: 0,
            target_extent: None,
            draws: vec![
                ground_quad(0.0, -50.0, -50.0, 50.0, 50.0, true),
                ground_quad(8.0, 0.0, 0.0, 20.0, 20.0, true),
            ],
        };
        let view = square_view([-50.0, -50.0, 50.0, 50.0], 100);
        let map = render_map(&scene, view, [0, 0, 0, 255], 1, None, [0.0; 3]);
        // Looking down keeps the block, not the floor beneath it.
        assert_eq!(map.height_at(10.0, 10.0), Some(8.0), "the block is on top");
        assert_eq!(
            map.height_at(-25.0, -25.0),
            Some(0.0),
            "open floor reads the floor"
        );
        // The floor is the bulk of the covered area, so it is the ground level.
        assert_eq!(map.ground_level(0.25), Some(0.0));
        // Densest band first: the floor, then the block.
        let bins = map.height_bins(2.0);
        assert_eq!(bins[0].0, 0.0);
        assert!(
            bins.iter().any(|(h, _)| *h == 8.0),
            "the block has its own band: {bins:?}"
        );
        // In the grid the block is an obstacle and the open floor is drivable.
        let grid = map.height_grid(10, 10, 0.0, 1.0);
        let g: Vec<&str> = grid.lines().collect();
        // Grid row 0 is the TOP of the image, which is the most negative Z; the block
        // occupies world x 0..20, z 0..20, so it lands below and right of centre.
        assert_eq!(g[0].chars().next(), Some('.'), "a corner of open floor");
        assert!(
            g.iter().any(|row| row.contains('#')),
            "the block reads as an obstacle"
        );
        let blocked = g
            .iter()
            .map(|r| r.chars().filter(|c| *c == '#').count())
            .sum::<usize>();
        assert_eq!(
            blocked, 4,
            "a 20x20 block over a 100x100 map is 2x2 of a 10x10 grid"
        );
    }

    /// The failure that made the first map of this title a picture of the inside of the
    /// sky: a skydome is above everything at every pixel, so it wins the whole height
    /// field. The guest's own depth-write state is the filter.
    #[test]
    fn map_excludes_geometry_that_does_not_write_depth() {
        let sky = ground_quad(5000.0, -50.0, -50.0, 50.0, 50.0, false);
        let scene = Scene {
            completed_early: false,
            notifications: [None; 2],
            deferred_id: 0,
            precompile: Default::default(),
            color: None,
            depth: None,
            multisample: 0,
            target_extent: None,
            draws: vec![ground_quad(0.0, -50.0, -50.0, 50.0, 50.0, true), sky],
        };
        let map = render_map(
            &scene,
            square_view([-50.0, -50.0, 50.0, 50.0], 40),
            [0, 0, 0, 255],
            1,
            None,
            [0.0; 3],
        );
        assert_eq!(map.height_at(0.0, 0.0), Some(0.0), "the floor, not the sky");
        assert_eq!(map.ground_level(0.25), Some(0.0));
    }

    #[test]
    fn map_ceiling_drops_geometry_above_it_and_reveals_the_floor_below() {
        // A depth-WRITING roof over half the floor: the ceiling option is the only way to
        // see what is under it.
        let scene = Scene {
            completed_early: false,
            notifications: [None; 2],
            deferred_id: 0,
            precompile: Default::default(),
            color: None,
            depth: None,
            multisample: 0,
            target_extent: None,
            draws: vec![
                ground_quad(0.0, -50.0, -50.0, 50.0, 50.0, true),
                ground_quad(30.0, -50.0, -50.0, 0.0, 50.0, true),
            ],
        };
        let view = square_view([-50.0, -50.0, 50.0, 50.0], 40);
        let roofed = render_map(&scene, view, [0, 0, 0, 255], 1, None, [0.0; 3]);
        assert_eq!(
            roofed.height_at(-25.0, 0.0),
            Some(30.0),
            "without a ceiling, the roof wins"
        );
        let under = render_map(&scene, view, [0, 0, 0, 255], 1, Some(10.0), [0.0; 3]);
        assert_eq!(
            under.height_at(-25.0, 0.0),
            Some(0.0),
            "with a ceiling, the floor shows"
        );
        assert_eq!(
            under.height_at(25.0, 0.0),
            Some(0.0),
            "the open half is unaffected"
        );
    }

    #[test]
    fn map_origin_shifts_every_coordinate_into_the_anchored_frame() {
        let scene = Scene {
            completed_early: false,
            notifications: [None; 2],
            deferred_id: 0,
            precompile: Default::default(),
            color: None,
            depth: None,
            multisample: 0,
            target_extent: None,
            draws: vec![ground_quad(4.0, -10.0, -10.0, 10.0, 10.0, true)],
        };
        let origin = [100.0, 4.0, -200.0];
        // The same geometry, asked for in a frame measured from `origin`: the quad now
        // lives at x -110..-90, z 190..210, and its height is 0 rather than 4.
        let view = square_view([-160.0, 140.0, -40.0, 260.0], 120);
        let map = render_map(&scene, view, [0, 0, 0, 255], 1, None, origin);
        assert_eq!(
            map.height_at(-100.0, 200.0),
            Some(0.0),
            "shifted in x, z AND y"
        );
        assert_eq!(
            map.height_at(0.0, 0.0),
            None,
            "nothing at the raw position any more"
        );
    }

    // 2D sprite locating

    /// A textured screen-space quad: the shape a 2D title draws everything with. `Pixel`
    /// space (a texcoord present and no MVP uniform) is what `interpret_draw` infers for it.
    fn sprite_quad(x0: f32, y0: f32, x1: f32, y1: f32, u0: f32, v0: f32, tex_byte: u8) -> Draw {
        let mut d = located_draw([0.0, 0.0, 0.0], &[], [0f32; 16]);
        d.primitive = PRIM_TRIANGLES;
        d.index_count = 6;
        d.indices = [0u16, 1, 2, 0, 2, 3]
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect();
        // pos.xy at 0, uv.xy at 8, colour at 16.
        d.vertex_stride = 20;
        let corners = [
            (x0, y0, u0, v0),
            (x1, y0, u0 + 0.1, v0),
            (x1, y1, u0 + 0.1, v0 + 0.1),
            (x0, y1, u0, v0 + 0.1),
        ];
        d.vertices = corners
            .iter()
            .flat_map(|(x, y, u, v)| {
                let mut b: Vec<u8> = Vec::new();
                for f in [x, y, &0.0, u, v] {
                    b.extend_from_slice(&f.to_le_bytes());
                }
                b.truncate(16);
                b.extend_from_slice(&[255, 255, 255, 255]);
                b
            })
            .collect();
        d.attributes = vec![
            crate::capture::VertexAttribute {
                stream_index: 0,
                offset: 0,
                format: FORMAT_F32,
                component_count: 3,
                reg_index: 0,
            },
            crate::capture::VertexAttribute {
                stream_index: 0,
                offset: 12,
                format: FORMAT_F32,
                component_count: 2,
                reg_index: 1,
            },
            crate::capture::VertexAttribute {
                stream_index: 0,
                offset: 16,
                format: FORMAT_U8N,
                component_count: 4,
                reg_index: 2,
            },
        ]
        .into();
        // No uniforms: that is what makes this 2D rather than MVP, which is the whole point.
        d.uniforms = vec![];
        d.textures = [BoundTexture {
            // A fixture: a DISTINCT buffer, so a distinct identity - two fixtures sharing
            // one id would collide in every cache keyed on it.
            pixels_id: crate::capture::next_pixels_id(),
            unit: 0,
            base_format: 0x0c,
            swizzle: 0,
            tex_type: 0,
            width: 4,
            height: 4,
            stride: 16,
            faces: 1,
            face_bytes: 64,
            levels: 1,
            declared_levels: 1,
            data_addr: 0x1000,
            pixels: vec![tex_byte; 64].into(),
            u_addr_mode: 0,
            v_addr_mode: 0,
            lod_bias: 0,
            lod_min: 0,
            min_filter: 0,
            mag_filter: 0,
            mip_filter: 0,
            gamma: 0,
            yuv_profile: 0,
        }]
        .into();
        d
    }

    #[test]
    fn sprites_are_located_on_screen_and_keep_their_identity_when_they_move() {
        let scene = Scene {
            completed_early: false,
            notifications: [None; 2],
            deferred_id: 0,
            precompile: Default::default(),
            color: None,
            depth: None,
            multisample: 0,
            target_extent: None,
            draws: vec![sprite_quad(100.0, 200.0, 180.0, 280.0, 0.0, 0.0, 7)],
        };
        let found = locate_sprites(&scene, 960, 544);
        assert_eq!(found.len(), 1, "one 2D quad is one sprite: {found:?}");
        let s = &found[0];
        assert_eq!(s.centroid, [140.0, 240.0]);
        assert_eq!(s.size, [80.0, 80.0]);
        assert!(s.textured);

        // The SAME sprite 300 pixels along keeps its id - which a 3D geometry hash could
        // not do, because a 2D sprite's position IS its vertex data.
        let moved = Scene {
            completed_early: false,
            notifications: [None; 2],
            deferred_id: 0,
            precompile: Default::default(),
            color: None,
            depth: None,
            multisample: 0,
            target_extent: None,
            draws: vec![sprite_quad(400.0, 200.0, 480.0, 280.0, 0.0, 0.0, 7)],
        };
        let after = locate_sprites(&moved, 960, 544);
        assert_eq!(after[0].id, s.id, "identity must survive motion");
        // A different region of the same sheet is a DIFFERENT sprite.
        let other = Scene {
            completed_early: false,
            notifications: [None; 2],
            deferred_id: 0,
            precompile: Default::default(),
            color: None,
            depth: None,
            multisample: 0,
            target_extent: None,
            draws: vec![sprite_quad(100.0, 200.0, 180.0, 280.0, 0.5, 0.5, 7)],
        };
        assert_ne!(
            locate_sprites(&other, 960, 544)[0].id,
            s.id,
            "another atlas region"
        );
    }

    #[test]
    fn sprite_motion_removes_the_scene_scroll() {
        // A backdrop of many sprites panning left by 6px, and one that moves against it.
        let build = |shift: f32, hero_extra: f32| Scene {
            completed_early: false,
            notifications: [None; 2],
            deferred_id: 0,
            precompile: Default::default(),
            color: None,
            depth: None,
            multisample: 0,
            target_extent: None,
            draws: (0..12)
                .map(|i| {
                    let x = 40.0 * i as f32 + shift;
                    sprite_quad(x, 100.0, x + 30.0, 130.0, 0.05 * i as f32, 0.0, i as u8)
                })
                .chain(std::iter::once(sprite_quad(
                    500.0 + shift + hero_extra,
                    300.0,
                    540.0 + shift + hero_extra,
                    340.0,
                    0.9,
                    0.9,
                    99,
                )))
                .collect(),
        };
        let before = locate_sprites(&build(0.0, 0.0), 960, 544);
        let after = locate_sprites(&build(-6.0, 20.0), 960, 544);
        let drift = scroll_drift(&before, &after, 0.75).expect("matched");
        assert!(
            drift.reliable(),
            "12 of 13 sprites agree, so this is a majority"
        );
        assert!(
            (drift.delta[0] + 6.0).abs() < 1e-3,
            "the pan is -6px: {:?}",
            drift.delta
        );

        for s in &after {
            let (_, mag) = sprite_motion(&before, s, drift.delta).expect("matched");
            if s.size[0] == 40.0 {
                // The hero moved 20px through the world on top of the scroll.
                assert!((mag - 20.0).abs() < 1e-2, "hero motion {mag}");
            } else {
                assert!(
                    mag < 1e-2,
                    "a backdrop sprite must read as still, got {mag}"
                );
            }
        }
    }

    #[test]
    fn sprites_ignore_3d_draws_and_locate_ignores_2d_ones() {
        // The two locators must partition the scene, or an object gets counted twice - or,
        // worse, a title gets an empty report from the one that does not apply to it.
        let scene = Scene {
            completed_early: false,
            notifications: [None; 2],
            deferred_id: 0,
            precompile: Default::default(),
            color: None,
            depth: None,
            multisample: 0,
            target_extent: None,
            draws: vec![
                sprite_quad(10.0, 10.0, 50.0, 50.0, 0.0, 0.0, 1),
                ground_quad(0.0, -10.0, -10.0, 10.0, 10.0, true),
            ],
        };
        let two_d = locate_sprites(&scene, 960, 544);
        let three_d = locate_scene(&scene, 960, 544);
        assert_eq!(two_d.len(), 1, "only the quad with no MVP is a sprite");
        assert_eq!(two_d[0].draw, 0);
        assert_eq!(three_d.len(), 1, "only the MVP draw is a placed object");
        assert_eq!(three_d[0].draws, vec![1]);
    }

    // traversability and route planning

    /// A 200x200 floor with a wall across it at z = 0, with a gap. The wall is a tall thin
    /// quad, so on the height field it is a fast rise, which is what stops a vehicle.
    fn walled_scene(gap: Option<(f32, f32)>) -> Scene {
        let mut draws = vec![ground_quad(0.0, -100.0, -100.0, 100.0, 100.0, true)];
        match gap {
            None => draws.push(ground_quad(20.0, -100.0, -4.0, 100.0, 4.0, true)),
            Some((g0, g1)) => {
                draws.push(ground_quad(20.0, -100.0, -4.0, g0, 4.0, true));
                draws.push(ground_quad(20.0, g1, -4.0, 100.0, 4.0, true));
            }
        }
        Scene {
            completed_early: false,
            notifications: [None; 2],
            deferred_id: 0,
            precompile: Default::default(),
            color: None,
            depth: None,
            multisample: 0,
            target_extent: None,
            draws,
        }
    }

    fn walled_map(gap: Option<(f32, f32)>) -> WorldMap {
        render_map(
            &walled_scene(gap),
            MapView {
                extent: [-100.0, -100.0, 100.0, 100.0],
                width: 200,
                height: 200,
            },
            [0, 0, 0, 255],
            1,
            None,
            [0.0; 3],
        )
    }

    #[test]
    fn traversable_blocks_a_wall_and_keeps_the_open_floor() {
        let map = walled_map(Some((10.0, 30.0)));
        let mask = Traversable::from_map(&map, 1.0, 0);
        let open_at = |wx: f32, wz: f32| {
            let p = map.view.pixel_of(wx, wz);
            mask.is_open(p[0] as i64, p[1] as i64)
        };
        assert!(open_at(-50.0, -50.0), "open floor is drivable");
        assert!(open_at(20.0, 0.0), "the gap in the wall is drivable");
        // The wall's FOOT is blocked, which is the property that stops a vehicle crossing
        // it. Its flat top is not distinguishable from floor by slope alone - so it stays
        // "open" here, as an island nothing can reach. `plan_route` is what must not be
        // fooled by that, and it flood-fills from the goal rather than trusting a snap.
        assert!(!open_at(-50.0, -4.5), "the foot of the wall is blocked");
        assert!(!open_at(-50.0, 4.5), "and so is the far foot");
        // A mask that came out almost entirely closed means the slope limit is wrong, and
        // the caller needs to be able to see that rather than just get "no route".
        let f = mask.open_fraction();
        assert!(
            f > 0.5 && f < 1.0,
            "most of a mostly-open floor should be open, got {f}"
        );
    }

    #[test]
    fn traversable_calls_a_ramp_drivable_and_a_step_not() {
        // Two surfaces rising the same total height: one over 60 world units, one abruptly.
        let mut draws = vec![ground_quad(0.0, -100.0, -100.0, 100.0, 100.0, true)];
        for i in 0..60 {
            let x = -80.0 + i as f32;
            draws.push(ground_quad(i as f32 * 0.1, x, -50.0, x + 1.0, -20.0, true));
        }
        draws.push(ground_quad(6.0, 20.0, -50.0, 60.0, -20.0, true));
        let scene = Scene {
            completed_early: false,
            notifications: [None; 2],
            deferred_id: 0,
            precompile: Default::default(),
            color: None,
            depth: None,
            multisample: 0,
            target_extent: None,
            draws,
        };
        let map = render_map(
            &scene,
            MapView {
                extent: [-100.0, -100.0, 100.0, 100.0],
                width: 200,
                height: 200,
            },
            [0, 0, 0, 255],
            1,
            None,
            [0.0; 3],
        );
        let mask = Traversable::from_map(&map, 0.5, 0);
        let open_at = |wx: f32, wz: f32| {
            let p = map.view.pixel_of(wx, wz);
            mask.is_open(p[0] as i64, p[1] as i64)
        };
        assert!(open_at(-50.0, -35.0), "a gentle ramp is drivable ground");
        // The abrupt slab's own top is flat, but its EDGE is not passable - which is the
        // property that matters, since a route has to cross the edge to get on it.
        let p = map.view.pixel_of(20.0, -35.0);
        assert!(
            !mask.is_open(p[0] as i64, p[1] as i64),
            "the foot of a step is blocked"
        );
    }

    #[test]
    fn plan_route_goes_through_the_gap_and_stays_on_open_ground() {
        let map = walled_map(Some((10.0, 30.0)));
        let mask = Traversable::from_map(&map, 1.0, 2);
        let route = plan_route(&map, &mask, [-60.0, -60.0], [-60.0, 60.0], 20)
            .expect("a gap exists, so a route must be found");
        assert!(
            route.len() >= 3,
            "a route around a wall has turns in it: {route:?}"
        );
        // Every straight leg must stay on open ground - the property that makes a route
        // followable rather than a set of suggestions.
        for pair in route.windows(2) {
            let (a, b) = (
                map.view.pixel_of(pair[0][0], pair[0][1]),
                map.view.pixel_of(pair[1][0], pair[1][1]),
            );
            let steps = ((b[0] - a[0]).abs().max((b[1] - a[1]).abs()).max(1.0)) as i64;
            for s in 0..=steps {
                let t = s as f32 / steps as f32;
                let x = (a[0] + (b[0] - a[0]) * t).round() as i64;
                let y = (a[1] + (b[1] - a[1]) * t).round() as i64;
                assert!(
                    mask.is_open(x, y),
                    "leg {pair:?} crosses blocked ground at ({x},{y})"
                );
            }
        }
        // And it must actually pass through the gap, not teleport across the wall.
        assert!(
            route
                .iter()
                .any(|p| p[0] > 5.0 && p[0] < 35.0 && p[1].abs() < 20.0),
            "the route should thread the gap at x 10..30: {route:?}"
        );
    }

    #[test]
    fn plan_route_admits_when_the_goal_is_walled_off() {
        let map = walled_map(None);
        let mask = Traversable::from_map(&map, 1.0, 1);
        // A solid wall: the honest answer is that there is no route, not a path through it.
        assert!(plan_route(&map, &mask, [-60.0, -60.0], [-60.0, 60.0], 10).is_none());
        // The same two points on the SAME side are still connected.
        assert!(plan_route(&map, &mask, [-60.0, -60.0], [60.0, -60.0], 10).is_some());
    }

    #[test]
    fn plan_route_simplifies_open_ground_to_two_points() {
        let scene = Scene {
            completed_early: false,
            notifications: [None; 2],
            deferred_id: 0,
            precompile: Default::default(),
            color: None,
            depth: None,
            multisample: 0,
            target_extent: None,
            draws: vec![ground_quad(0.0, -100.0, -100.0, 100.0, 100.0, true)],
        };
        let map = render_map(
            &scene,
            MapView {
                extent: [-100.0, -100.0, 100.0, 100.0],
                width: 200,
                height: 200,
            },
            [0, 0, 0, 255],
            1,
            None,
            [0.0; 3],
        );
        let mask = Traversable::from_map(&map, 1.0, 0);
        let route = plan_route(&map, &mask, [-60.0, -60.0], [60.0, 60.0], 10).expect("open ground");
        assert_eq!(
            route.len(),
            2,
            "nothing in the way means start and finish: {route:?}"
        );
        assert!((route[1][0] - 60.0).abs() < 3.0 && (route[1][1] - 60.0).abs() < 3.0);
    }

    #[test]
    fn plan_route_snaps_an_endpoint_that_sits_on_blocked_ground() {
        let map = walled_map(Some((10.0, 30.0)));
        let mask = Traversable::from_map(&map, 1.0, 2);
        // Start pressed against the wall's foot, where the clearance erosion has blocked
        // the vehicle's own pixel. Refusing to plan from there would fail exactly when the
        // planner is needed.
        let route = plan_route(&map, &mask, [-50.0, -5.0], [-60.0, 60.0], 30)
            .expect("a start beside an obstacle must snap to open ground");
        assert!(route.len() >= 2);
        // Snapping must land on ground the goal can actually be reached from. The flat top
        // of the wall is open, is nearer to a point on the wall than the floor is, and is
        // an island - so a planner that snapped first and searched afterwards would either
        // fail here or route along the wall.
        let on_wall = plan_route(&map, &mask, [-50.0, 0.0], [-60.0, 60.0], 30);
        if let Some(r) = &on_wall {
            for p in r {
                let q = map.view.pixel_of(p[0], p[1]);
                assert!(
                    map.height_at(p[0], p[1]).is_some_and(|h| h < 10.0),
                    "route point {p:?} (pixel {q:?}) is on top of the wall"
                );
            }
        }
        // And a snap radius of zero must not silently invent a start position.
        assert!(plan_route(&map, &mask, [-50.0, -5.0], [-60.0, 60.0], 0).is_none());
    }

    #[test]
    fn world_extent_lets_vertex_density_decide_and_ignores_a_sparse_shell() {
        // A densely tessellated small floor, plus a distant 4-vertex backdrop. A strict
        // min/max would size the map to the backdrop and leave the floor sub-pixel.
        let mut draws = vec![ground_quad(1000.0, -9000.0, -9000.0, 9000.0, 9000.0, true)];
        for i in 0..60 {
            let x = -30.0 + i as f32;
            draws.push(ground_quad(0.0, x, -30.0, x + 1.0, 30.0, true));
        }
        let scene = Scene {
            completed_early: false,
            notifications: [None; 2],
            deferred_id: 0,
            precompile: Default::default(),
            color: None,
            depth: None,
            multisample: 0,
            target_extent: None,
            draws,
        };
        let strict = world_extent(&scene, 1.0).unwrap();
        assert!(
            strict[0] < -8000.0,
            "at keep=1.0 the backdrop sets the extent"
        );
        let dense = world_extent(&scene, 0.90).unwrap();
        assert!(
            dense[0] > -200.0 && dense[2] < 200.0,
            "the tessellated floor should set the extent, got {dense:?}"
        );
    }
}

#[cfg(test)]
mod supersample_tests {
    //! Content-free tests for the supersample antialiasing path: the box-downsample resolve,
    //! Pixel-space scaling under supersampling, and that supersampling actually reduces the
    //! per-pixel variance a sub-pixel-triangle mesh produces. No game data.
    use super::*;
    use crate::capture::{Draw, RenderState, Scene, VertexAttribute};

    /// A 2x2 block of four solid colours box-downsamples to their exact integer average.
    #[test]
    fn downsample_box_averages() {
        let mut fb = Framebuffer::new(2, 2, [0, 0, 0, 0]);
        fb.rgba = vec![
            40, 0, 0, 255, 80, 0, 0, 255, // row 0: two reds
            0, 40, 0, 255, 0, 80, 0, 255, // row 1: two greens
        ];
        let d = fb.downsampled(2);
        assert_eq!((d.width, d.height), (1, 1));
        // avg of (40,0,0),(80,0,0),(0,40,0),(0,80,0) = (30,30,0), alpha 255.
        assert_eq!(d.pixel(0, 0), [30, 30, 0, 255]);
    }

    /// `downsampled(1)` is the identity, and a solid uniform image is unchanged by any factor.
    #[test]
    fn downsample_identity_and_uniform() {
        let fb = Framebuffer::new(4, 4, [11, 22, 33, 255]);
        assert_eq!(fb.downsampled(1).rgba, fb.rgba);
        let d = fb.downsampled(2);
        assert_eq!((d.width, d.height), (2, 2));
        assert!(d.rgba.chunks(4).all(|p| p == [11, 22, 33, 255]));
    }

    /// A full-frame Pixel-space quad must cover the frame identically at ssaa 1 and 2: the
    /// Pixel projection scales native coords by the factor, so supersampling then downsampling
    /// reproduces the same solid fill (not a quarter-size sprite in the corner).
    #[test]
    fn pixel_space_scales_under_supersample() {
        let (w, h) = (16u32, 12u32);
        // A pixel-space quad covering [0,w]x[0,h]: pos.xy f32 @0, uv.xy f32 @8, no color.
        let mut verts = Vec::new();
        for (x, y, u, v) in [
            (0.0, 0.0, 0.0, 0.0),
            (w as f32, 0.0, 1.0, 0.0),
            (w as f32, h as f32, 1.0, 1.0),
            (0.0, h as f32, 0.0, 1.0),
        ] {
            for f in [x, y, u, v] {
                verts.extend_from_slice(&f.to_le_bytes());
            }
        }
        let tex = BoundTexture {
            // A fixture: a DISTINCT buffer, so a distinct identity - two fixtures sharing
            // one id would collide in every cache keyed on it.
            pixels_id: crate::capture::next_pixels_id(),
            unit: 0,
            base_format: 0x0c,
            swizzle: 0,
            tex_type: 0,
            width: 1,
            height: 1,
            stride: 4,
            faces: 1,
            face_bytes: 4,
            levels: 1,
            declared_levels: 1,
            pixels: vec![200, 100, 50, 255].into(),
            data_addr: 0,
            u_addr_mode: 0,
            v_addr_mode: 0,
            lod_bias: 0,
            lod_min: 0,
            min_filter: 0,
            mag_filter: 0,
            mip_filter: 0,
            gamma: 0,
            yuv_profile: 0,
        };
        let draw = Draw {
            fragment_program_header: 0,
            primitive: PRIM_TRIANGLES,
            index_format: 0,
            index_count: 6,
            vertices: verts.into(),
            vertex_stride: 16,
            attributes: vec![
                VertexAttribute {
                    stream_index: 0,
                    offset: 0,
                    format: FORMAT_F32,
                    component_count: 2,
                    reg_index: 0,
                },
                VertexAttribute {
                    stream_index: 0,
                    offset: 8,
                    format: FORMAT_F32,
                    component_count: 2,
                    reg_index: 1,
                },
            ]
            .into(),
            indices: [0u16, 1, 2, 0, 2, 3]
                .iter()
                .flat_map(|i| i.to_le_bytes())
                .collect(),
            uniforms: vec![],
            textures: vec![tex].into(),
            vertex_textures: std::sync::Arc::from(&[][..]),
            render_state: std::sync::Arc::new(RenderState::default()),
            blend: crate::capture::BlendState::default(),
            exposure: 1.0,
            material: Default::default(),
            world: [0.0; 16],
            vprog: crate::capture::no_program(),
            fprog: crate::capture::no_program(),
            fprog_patched_vprog: crate::capture::no_program(),
            vert_sa: std::sync::Arc::from(&[][..]),
            frag_sa: std::sync::Arc::from(&[][..]),
            frag_sa_addr: 0,
            mem_windows: Vec::new(),
            frag_mem_windows: Vec::new(),
            frag_store_windows: Vec::new(),
            shader_expanded: false,
        };
        let scene = Scene {
            completed_early: false,
            notifications: [None; 2],
            deferred_id: 0,
            precompile: Default::default(),
            color: None,
            depth: None,
            multisample: 0,
            target_extent: None,
            draws: vec![draw],
        };
        let a = render_scene_supersampled(&scene, w, h, [0, 0, 0, 255], 1);
        let b = render_scene_supersampled(&scene, w, h, [0, 0, 0, 255], 2);
        assert_eq!((b.width, b.height), (w, h));
        // Center pixel is the (blend-modulated) texel in both; supersampling must not shrink it.
        assert_eq!(a.pixel(w / 2, h / 2), b.pixel(w / 2, h / 2));
        // The whole interior is covered (not a corner quarter): a mid pixel is not the clear.
        assert_ne!(b.pixel(w / 2, h / 2), [0, 0, 0, 255]);
    }

    /// Supersampling reduces the per-pixel high-frequency variance minified high-detail content
    /// produces - the aliasing "speckle" the car's fine textures and sub-pixel-triangle body
    /// show at 1x. A fine black/white checker texture minified onto a quad point-samples to a
    /// harsh scatter at 1x and averages toward a smooth mid-grey at 4x; assert the 4x frame's
    /// neighbouring-pixel variance is far lower.
    #[test]
    fn supersample_reduces_speckle_variance() {
        // A 96x96 1-bit checker as a U8U8U8U8 texture: alternating black/white texels. Minified
        // 3x onto the 32px frame it point-samples to a per-pixel black/white checker (maximal
        // adjacent-pixel variance) at 1x - the aliasing a single sample per pixel cannot resolve.
        let (tw, th) = (96u32, 96u32);
        let mut pixels = Vec::with_capacity((tw * th * 4) as usize);
        for y in 0..th {
            for x in 0..tw {
                let c = if (x + y) % 2 == 0 { 255 } else { 0 };
                pixels.extend_from_slice(&[c, c, c, 255]);
            }
        }
        let tex = BoundTexture {
            // A fixture: a DISTINCT buffer, so a distinct identity - two fixtures sharing
            // one id would collide in every cache keyed on it.
            pixels_id: crate::capture::next_pixels_id(),
            unit: 0,
            base_format: 0x0c,
            swizzle: 0,
            tex_type: 0,
            width: tw,
            height: th,
            stride: tw * 4,
            faces: 1,
            face_bytes: tw * th * 4,
            levels: 1,
            declared_levels: 1,
            pixels: pixels.into(),
            data_addr: 0,
            u_addr_mode: 0,
            v_addr_mode: 0,
            lod_bias: 0,
            lod_min: 0,
            min_filter: 0,
            mag_filter: 0,
            mip_filter: 0,
            gamma: 0,
            yuv_profile: 0,
        };
        // A full-frame Pixel-space quad over a 32px frame, uv 0..1 across the 64px checker, so
        // it is minified 2x - the aliasing regime one sample per pixel cannot resolve.
        let (w, h) = (32u32, 32u32);
        let mut verts = Vec::new();
        for (x, y, u, v) in [
            (0.0f32, 0.0, 0.0, 0.0),
            (w as f32, 0.0, 1.0, 0.0),
            (w as f32, h as f32, 1.0, 1.0),
            (0.0, h as f32, 0.0, 1.0),
        ] {
            for f in [x, y, u, v] {
                verts.extend_from_slice(&f.to_le_bytes());
            }
        }
        let draw = Draw {
            fragment_program_header: 0,
            primitive: PRIM_TRIANGLES,
            index_format: 0,
            index_count: 6,
            vertices: verts.into(),
            vertex_stride: 16,
            attributes: vec![
                VertexAttribute {
                    stream_index: 0,
                    offset: 0,
                    format: FORMAT_F32,
                    component_count: 2,
                    reg_index: 0,
                },
                VertexAttribute {
                    stream_index: 0,
                    offset: 8,
                    format: FORMAT_F32,
                    component_count: 2,
                    reg_index: 1,
                },
            ]
            .into(),
            indices: [0u16, 1, 2, 0, 2, 3]
                .iter()
                .flat_map(|i| i.to_le_bytes())
                .collect(),
            uniforms: vec![],
            textures: vec![tex].into(),
            vertex_textures: std::sync::Arc::from(&[][..]),
            render_state: std::sync::Arc::new(RenderState::default()),
            blend: crate::capture::BlendState::default(),
            exposure: 1.0,
            material: Default::default(),
            world: [0.0; 16],
            vprog: crate::capture::no_program(),
            fprog: crate::capture::no_program(),
            fprog_patched_vprog: crate::capture::no_program(),
            vert_sa: std::sync::Arc::from(&[][..]),
            frag_sa: std::sync::Arc::from(&[][..]),
            frag_sa_addr: 0,
            mem_windows: Vec::new(),
            frag_mem_windows: Vec::new(),
            frag_store_windows: Vec::new(),
            shader_expanded: false,
        };
        let s = Scene {
            completed_early: false,
            notifications: [None; 2],
            deferred_id: 0,
            precompile: Default::default(),
            color: None,
            depth: None,
            multisample: 0,
            target_extent: None,
            draws: vec![draw],
        };
        // Mean absolute difference between horizontally-adjacent pixels (a speckle proxy).
        fn h_variance(fb: &Framebuffer) -> f64 {
            let mut acc = 0f64;
            let mut n = 0f64;
            for y in 0..fb.height {
                for x in 1..fb.width {
                    acc += (fb.pixel(x, y)[0] as f64 - fb.pixel(x - 1, y)[0] as f64).abs();
                    n += 1.0;
                }
            }
            acc / n.max(1.0)
        }
        let one = h_variance(&render_scene_supersampled(&s, w, h, [0, 0, 0, 255], 1));
        let four = h_variance(&render_scene_supersampled(&s, w, h, [0, 0, 0, 255], 4));
        // 4x must markedly smooth the aliased checker: adjacent-pixel jumps shrink substantially.
        assert!(
            four < one * 0.6,
            "supersampling should reduce speckle variance: 1x={one:.1} 4x={four:.1}"
        );
    }
}

#[cfg(test)]
mod texture_tests {
    //! Content-free decode conformance for the GXM texture formats a 2D title
    //! uses. Each builds a tiny texture with known bytes and asserts the sampled,
    //! swizzled RGBA - no game data, no fixture. These pin the format/swizzle
    //! decode that the render output depends on.
    use super::*;

    /// SWIZZLE2 names read high to low like every other GXM swizzle: `GRRR` is grey from the
    /// low lane with coverage from the high one, so a black, opaque silhouette (low 0, high 255)
    /// stays black AND opaque instead of turning transparent.
    #[test]
    fn swizzle2_reads_high_to_low() {
        let (lo, hi) = (0x10, 0xf0);
        assert_eq!(
            swizzle2(0, 255, 2),
            [0, 0, 0, 255],
            "GRRR: a black, opaque texel"
        );
        assert_eq!(swizzle2(lo, hi, 2), [lo, lo, lo, hi], "GRRR");
        assert_eq!(swizzle2(lo, hi, 3), [hi, hi, hi, lo], "RGGG");
        assert_eq!(swizzle2(lo, hi, 4), [lo, hi, lo, hi], "GRGR");
        assert_eq!(swizzle2(lo, hi, 1), [lo, hi, 0, 0], "00GR");
        assert_eq!(swizzle2(lo, hi, 5), [hi, lo, 0, 0], "00RG");
        assert_eq!(
            swizzle2(lo, hi, 0),
            [lo, hi, 0, 255],
            "GR: red is the low lane, as in ABGR"
        );
    }

    /// `transcoded_source`, driven to COMPLETION the way a run drives it.
    ///
    /// The encode is resumable (see `PartialEncode`), so a single call can legitimately return
    /// `None` having encoded part of the chain - which in a debug-profile test is the common
    /// case, because the encoder is unoptimised and the default budget is 2 ms. `None` therefore
    /// no longer means "refused"; it means "refused OR suspended", and only the caller that keeps
    /// asking can tell those apart. Every test that wants the finished texture goes through here;
    /// the tests that assert a PERMANENT refusal call `transcoded_source` directly, because one
    /// call is exactly what they mean.
    fn transcode_done(t: &BoundTexture) -> Option<CompressedUpload> {
        // Bounded: a permanent refusal returns `None` from the first call with nothing held, and
        // the loop is what separates that from a suspension. 4,096 frames of encoding is far
        // more than the largest chain needs and still terminates.
        for _ in 0..4096 {
            super::reset_inline_encode_budget();
            if let Some(c) = transcoded_source(t, None) {
                return Some(c);
            }
            if !super::texture::PARTIAL_ENCODE.with(|c| c.borrow().is_some()) {
                // Nothing was held, so this was a refusal rather than a suspension.
                return None;
            }
        }
        panic!("a resumable encode that never finishes is a leak, not a defer");
    }

    /// [`transcode_done`] through `compressed_source` - the passthrough first, then the transcode
    /// driven to completion. One call can SUSPEND on the 2 ms wall-clock budget, and on a busy CI
    /// runner a tiny encode did (Windows, PR #4: `None` read as a refusal).
    fn compressed_done(t: &BoundTexture) -> Option<CompressedUpload> {
        for _ in 0..4096 {
            super::reset_inline_encode_budget();
            if let Some(c) = compressed_source(t, None) {
                return Some(c);
            }
            if !super::texture::PARTIAL_ENCODE.with(|c| c.borrow().is_some()) {
                return None;
            }
        }
        panic!("a resumable encode that never finishes is a leak, not a defer");
    }

    /// A SUSPENDED ENCODE, RESUMED, IS THE ONE-SHOT ENCODE.
    ///
    /// `chunked_matches_whole` proves the block RANGE is bit-identical to the whole image; this
    /// proves the thing built out of those ranges is, through the real function, with the real
    /// budget doing the suspending. The two arms are the same call with a different budget, which
    /// is the only difference a resumable encode is allowed to make.
    #[test]
    fn a_resumed_encode_is_the_one_shot_encode() {
        let (w, h) = (64u32, 64u32);
        let level0 = level_layout(0x83, 0, w, h, 0).unwrap();
        let mut t = tex(
            0x83,
            0,
            w,
            h,
            level0.stride,
            vec![0x5Au8; level0.bytes as usize],
        );
        t.tex_type = 0;
        t.levels = 1;
        t.face_bytes = level0.bytes;
        // The budget is read ONCE per process (a `OnceLock`), so the arms cannot be set by the
        // knob here. The suspension is provoked instead by spending the frame's budget down to
        // nothing before each call, which is the same code path a transition takes.
        // ONE SHOT: the frame is given an unreachable budget, so the in-loop check never fires
        // and the whole chain is encoded in one call. Done by spending NEGATIVE time rather than
        // by the knob, because `inline_encode_budget_ms` is a `OnceLock` read once per process -
        // a test that set the environment variable would be setting it for whichever test ran
        // first, which is the kind of A/B that reports one arm twice.
        super::reset_inline_encode_budget();
        super::note_inline_encode(-1.0e9);
        let one_shot =
            transcoded_source(&t, None).expect("an unreachable budget cannot suspend anything");
        let resumed = {
            super::texture::PARTIAL_ENCODE.with(|c| *c.borrow_mut() = None);
            let mut got = None;
            for _ in 0..4096 {
                super::reset_inline_encode_budget();
                // Leave the frame with essentially no budget, so the encode stops after its
                // first chunk every time.
                super::note_inline_encode(super::inline_encode_budget_ms() * 0.999);
                if let Some(c) = transcode_done(&t) {
                    got = Some(c);
                    break;
                }
            }
            got.expect("a suspended encode must finish eventually")
        };
        assert_eq!(one_shot.format, resumed.format);
        assert_eq!(one_shot.levels, resumed.levels);
        assert_eq!(
            one_shot.cpu_bytes().unwrap(),
            resumed.cpu_bytes().unwrap(),
            "a resumed encode must be the one-shot encode, byte for byte",
        );
    }

    fn tex(
        base_format: u32,
        swizzle: u32,
        w: u32,
        h: u32,
        stride: u32,
        pixels: Vec<u8>,
    ) -> BoundTexture {
        BoundTexture {
            // A fixture: a DISTINCT buffer, so a distinct identity - two fixtures sharing
            // one id would collide in every cache keyed on it.
            pixels_id: crate::capture::next_pixels_id(),
            unit: 0,
            base_format,
            // sample_texture reads bits 12..14; pass the swizzle in that field.
            swizzle: swizzle << 12,
            tex_type: 3,
            width: w,
            height: h,
            stride,
            faces: 1,
            face_bytes: pixels.len() as u32,
            levels: 1,
            declared_levels: 1,
            data_addr: 0,
            pixels: pixels.into(),
            u_addr_mode: 0,
            v_addr_mode: 0,
            lod_bias: 0,
            lod_min: 0,
            min_filter: 0,
            mag_filter: 0,
            mip_filter: 0,
            gamma: 0,
            yuv_profile: 0,
        }
    }

    // u that lands squarely in texel `i` of a `w`-wide row.
    fn u_of(i: u32, w: u32) -> f32 {
        (i as f32 + 0.5) / w as f32
    }

    /// U2F10F10F10 (base format 0x9a): three unsigned 10-bit FLOATS under a 2-bit unorm
    /// alpha. Until this was decoded, every draw sampling one was painted the magenta
    /// missing-format marker - a golf title's club shaft, on every frame.
    ///
    /// Pinned on exact values rather than "not magenta": a 10-bit float is five bits of
    /// exponent over five of mantissa at bias 15, and getting the split wrong still produces
    /// a plausible colour.
    #[test]
    fn u2f10f10f10_decodes_its_three_packed_floats_and_two_bit_alpha() {
        // Lane at bit 20 = 1.0 (exp 15, mant 0), at bit 10 = 0.5 (exp 14), at bit 0 = 0.0,
        // alpha = 3 (full).
        let w: u32 = (3 << 30) | (0x1e0 << 20) | (0x1c0 << 10);
        let px = w.to_le_bytes().to_vec();
        // swizzle 1 is ARGB: the top colour lane first.
        let t = tex(0x9a, 1, 1, 1, 4, px.clone());
        assert_eq!(texel_rgba_face(&t, 0, 0, 0), [255, 128, 0, 255]);
        // swizzle 0 is ABGR: the same three lanes in the opposite order.
        let t = tex(0x9a, 0, 1, 1, 4, px);
        assert_eq!(texel_rgba_face(&t, 0, 0, 0), [0, 128, 255, 255]);
        // A zero word is transparent black, not magenta - the marker must be gone.
        let t = tex(0x9a, 1, 1, 1, 4, vec![0, 0, 0, 0]);
        assert_eq!(texel_rgba_face(&t, 0, 0, 0), [0, 0, 0, 0]);
    }

    /// The UNCOMPRESSED fast path must produce EXACTLY what the per-texel path produces.
    ///
    /// Same contract as the block-compressed case below, over the one-texel-per-block
    /// formats - which are the LARGER half of what a mid-race frame decodes. Covers every
    /// lane width the decoder distinguishes (8/16/24/32/64-bit), both addressing modes, and
    /// non-power-of-two sizes, where a swizzled texture's padding is not the image.
    /// The integer 16-bit reductions are the float ones, over every input there is.
    ///
    /// Not a spot check: both are total functions of a `u16`, so the whole domain is 65,536
    /// cases and costs microseconds to enumerate. This is what makes the substitution a
    /// REWRITE OF THE COST rather than of the answer [[vitars-identical-output-is-evidence]]
    /// - the largest texture family a retail title decodes goes through it, and a
    /// one-in-65,536 disagreement would show up as a single wrong texel nobody could find.
    #[test]
    fn the_integer_sixteen_bit_reductions_match_the_float_ones() {
        for raw in 0..=u16::MAX {
            let unorm = ((raw as f32 / 65535.0).clamp(0.0, 1.0) * 255.0).round() as u8;
            assert_eq!(unorm16_to_u8(raw), unorm, "U16 raw {raw}");
            let snorm =
                ((((raw as i16) as f32 / 32767.0).max(0.0)).clamp(0.0, 1.0) * 255.0).round() as u8;
            assert_eq!(snorm16_to_u8(raw), snorm, "S16 raw {raw}");
        }
    }

    /// The block decoder is the per-texel one, for every BC family and every block.
    ///
    /// The per-texel path is the ORACLE: it is what a single sampler read still goes through,
    /// and it is the code the block decoder hoists work out of. So this enumerates blocks
    /// rather than arguing - including the two modes that are decided by the ENDPOINT ORDER
    /// (BC1's punch-through when `c0 <= c1`, and BC3's six-entry alpha ramp when `a0 <= a1`),
    /// which are exactly the branches a hoist can get backwards.
    #[test]
    fn the_block_decoder_matches_the_per_texel_one() {
        // A deterministic spread: a counter run through a cheap mixer, so the endpoints land
        // on both sides of both order tests and the index bits take every value.
        let mut state = 0x243f_6a88_85a3_08d3u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for fmt in [0x84u32, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x8b] {
            for case in 0..2000 {
                let mut block = [0u8; 16];
                for b in block.iter_mut() {
                    *b = (next() >> 24) as u8;
                }
                // Force both endpoint orders to be exercised rather than left to chance.
                if case % 2 == 0 {
                    block[1] = 0x00;
                    block[3] = 0xff;
                    block[9] = 0x00;
                }
                let whole = decode_bc_block(&block, fmt);
                for t in 0..16usize {
                    let (px, py) = ((t % 4) as u32, (t / 4) as u32);
                    assert_eq!(
                        whole[t],
                        decode_bc_texel(&block, fmt, px, py),
                        "format {fmt:#x} case {case} texel {t} of {block:02x?}"
                    );
                }
                // A SHORT block: both paths read zeros past the end, and the walker hands one
                // in whenever the guest buffer ends inside the last row of blocks.
                let short = &block[..5];
                let whole_short = decode_bc_block(short, fmt);
                for t in 0..16usize {
                    let (px, py) = ((t % 4) as u32, (t / 4) as u32);
                    assert_eq!(
                        whole_short[t],
                        decode_bc_texel(short, fmt, px, py),
                        "format {fmt:#x} short block texel {t}"
                    );
                }
            }
        }
    }

    /// BC4/BC5 decode to their one/two channels, routed by SWIZZLE1/SWIZZLE2.
    ///
    /// The palettes below are worked by hand from the published RGTC rules (Khronos
    /// `EXT_texture_compression_rgtc`, the same encoding DirectX calls BC4/BC5): two
    /// endpoints and a 3-bit code per texel; `e0 > e1` interpolates six values over
    /// sevenths, otherwise four over fifths plus the range ends as codes 6 and 7. The
    /// signed forms compare and interpolate as `i8` (with -128 reading as -127), then
    /// reduce onto the unsigned seam the way S16 does: negatives clamp to zero.
    #[test]
    fn bc4_and_bc5_decode_their_channels() {
        // One BC4 block whose texel `t` carries code `t % 8`, so the first two rows
        // read the whole palette in order.
        let block = |e0: u8, e1: u8| {
            let mut b = [0u8; 8];
            b[0] = e0;
            b[1] = e1;
            for t in 0..16usize {
                let bit = t * 3;
                let code = (t % 8) as u32;
                let packed = code << (bit % 8);
                b[2 + bit / 8] |= packed as u8;
                if bit % 8 > 5 {
                    b[3 + bit / 8] |= (packed >> 8) as u8;
                }
            }
            b
        };
        let palette = |b: &[u8], fmt: u32| -> Vec<[u8; 4]> {
            (0..8u32)
                .map(|t| decode_bc_texel(b, fmt, t % 4, t / 4))
                .collect()
        };
        // UBC4, e0 > e1: 200, 100, then (6*200+100)/7=185 down to (200+6*100)/7=114.
        let b = block(200, 100);
        let want: Vec<[u8; 4]> = [200u8, 100, 185, 171, 157, 142, 128, 114]
            .iter()
            .map(|&r| [r, 0, 0, 255])
            .collect();
        assert_eq!(palette(&b, 0x88), want, "UBC4 interpolated palette");
        // UBC4, e0 <= e1: fifths, with codes 6/7 pinned to 0/255.
        let b = block(0, 255);
        let want: Vec<[u8; 4]> = [0u8, 255, 51, 102, 153, 204, 0, 255]
            .iter()
            .map(|&r| [r, 0, 0, 255])
            .collect();
        assert_eq!(palette(&b, 0x88), want, "UBC4 pinned-end palette");
        // SBC4, e0 > e1 as i8: 127, -127, 90, 54, 18, -18, -54, -90, reduced with
        // negatives clamped (90 -> 181, 54 -> 108, 18 -> 36 on the 255/127 scale).
        let b = block(127, (-127i8) as u8);
        let want: Vec<[u8; 4]> = [255u8, 0, 181, 108, 36, 0, 0, 0]
            .iter()
            .map(|&r| [r, 0, 0, 255])
            .collect();
        assert_eq!(palette(&b, 0x89), want, "SBC4 interpolated palette");
        // SBC4, e0 <= e1: -64, 64, -38, -12, 12, 38, then -127/127 pinned.
        let b = block((-64i8) as u8, 64);
        let want: Vec<[u8; 4]> = [0u8, 129, 0, 0, 24, 76, 0, 255]
            .iter()
            .map(|&r| [r, 0, 0, 255])
            .collect();
        assert_eq!(palette(&b, 0x89), want, "SBC4 pinned-end palette");
        // Equal endpoints take the fifths branch too: every interpolant is the
        // endpoint, codes 6/7 still pin to the range ends.
        let b = block(100, 100);
        let want: Vec<[u8; 4]> = [100u8, 100, 100, 100, 100, 100, 0, 255]
            .iter()
            .map(|&r| [r, 0, 0, 255])
            .collect();
        assert_eq!(palette(&b, 0x88), want, "UBC4 equal-endpoint palette");
        // A signed endpoint of -128 reads as -127: -127, 127, then fifths
        // -76, -25, 25, 76 reduced (25 -> 50, 76 -> 153), ends pinned.
        let b = block((-128i8) as u8, 127);
        let want: Vec<[u8; 4]> = [0u8, 255, 0, 0, 50, 153, 0, 255]
            .iter()
            .map(|&r| [r, 0, 0, 255])
            .collect();
        assert_eq!(palette(&b, 0x89), want, "SBC4 -128 endpoint palette");
        // UBC5 is two BC4 blocks back to back: red first, then green.
        let mut b5 = [0u8; 16];
        b5[..8].copy_from_slice(&block(200, 100));
        b5[8..].copy_from_slice(&block(0, 255));
        assert_eq!(
            decode_bc_texel(&b5, 0x8a, 2, 0),
            [185, 51, 0, 255],
            "UBC5 texel"
        );
        // SBC5 likewise, each channel signed.
        let mut b5 = [0u8; 16];
        b5[..8].copy_from_slice(&block(127, (-127i8) as u8));
        b5[8..].copy_from_slice(&block((-64i8) as u8, 64));
        assert_eq!(
            decode_bc_texel(&b5, 0x8b, 1, 0),
            [0, 129, 0, 255],
            "SBC5 texel"
        );

        // The channel swizzle is SWIZZLE1 for BC4 and SWIZZLE2 for BC5, in both the
        // per-texel read and the whole-face decode: UBC4_1RRR (selector 5) is opaque
        // greyscale, UBC5_GRRR (selector 2) is luminance plus coverage.
        let t = tex(0x88, 5, 4, 4, 8, block(200, 100).to_vec());
        assert_eq!(texel_rgba_face(&t, 0, 0, 0), [200, 200, 200, 255]);
        let (_, _, face) = decode_texture_rgba8(&t);
        assert_eq!(&face[..4], &[200, 200, 200, 255], "whole-face UBC4_1RRR");
        let mut b5 = [0u8; 16];
        b5[..8].copy_from_slice(&block(200, 100));
        b5[8..].copy_from_slice(&block(0, 255));
        let t = tex(0x8a, 2, 4, 4, 16, b5.to_vec());
        assert_eq!(texel_rgba_face(&t, 0, 0, 0), [200, 200, 200, 0]);
        let (_, _, face) = decode_texture_rgba8(&t);
        assert_eq!(&face[..4], &[200, 200, 200, 0], "whole-face UBC5_GRRR");
    }

    /// Signed BC4/BC5 widen to the half seam, negatives intact.
    ///
    /// A signed sample runs -1..1, the way S8/S8S8 already widen; on the byte
    /// seam every negative clamped to zero and the positive half stretched
    /// over 0..255, so a normal map's negative lanes read as black. The
    /// unsigned forms keep the byte seam, where their values are exact.
    #[test]
    fn signed_bc4_and_bc5_widen_to_half_lanes() {
        // One channel block whose texel `t` carries code `t % 8`.
        let block = |e0: i8, e1: i8| {
            let mut b = [0u8; 8];
            b[0] = e0 as u8;
            b[1] = e1 as u8;
            for t in 0..16usize {
                let bit = t * 3;
                let packed = ((t % 8) as u32) << (bit % 8);
                b[2 + bit / 8] |= packed as u8;
                if bit % 8 > 5 {
                    b[3 + bit / 8] |= (packed >> 8) as u8;
                }
            }
            b
        };
        let lanes = |data: &[u8], texel: usize| -> [f32; 4] {
            std::array::from_fn(|i| {
                let at = texel * 8 + i * 2;
                half_to_f32(u16::from_le_bytes([data[at], data[at + 1]]))
            })
        };
        let want = |v: i32| vitars_platform::gpu::f32_to_half(v as f32 / 127.0);
        let got = |data: &[u8], texel: usize, lane: usize| {
            let at = texel * 8 + lane * 2;
            u16::from_le_bytes([data[at], data[at + 1]])
        };

        // SBC4, e0 > e1: 127, -127, 90, 54, 18, -18, -54, -90 over 127,
        // routed SWIZZLE1 selector 0 as [r, 0, 0, 1].
        let t = tex(0x89, 0, 4, 4, 8, block(127, -127).to_vec());
        let (w, h, data, seam) = decode_texture_seam(&t);
        assert_eq!((w, h, seam), (4, 4, vitars_platform::gpu::TexelSeam::Rgba16Float));
        assert_eq!(data.len(), 4 * 4 * 8);
        for (texel, v) in [127, -127, 90, 54, 18, -18, -54, -90].iter().enumerate() {
            assert_eq!(got(&data, texel, 0), want(*v), "SBC4 texel {texel}");
            assert_eq!(lanes(&data, texel)[1..], [0.0, 0.0, 1.0]);
        }
        // Selector 5 (1RRR) is opaque greyscale, sign included.
        let t = tex(0x89, 5, 4, 4, 8, block(127, -127).to_vec());
        let (_, _, data, _) = decode_texture_seam(&t);
        assert_eq!(lanes(&data, 1), [-1.0, -1.0, -1.0, 1.0]);

        // SBC5: red 127/-127, green -64/64 (fifths, ends pinned), selector 0.
        let mut b5 = [0u8; 16];
        b5[..8].copy_from_slice(&block(127, -127));
        b5[8..].copy_from_slice(&block(-64, 64));
        let t = tex(0x8b, 0, 4, 4, 16, b5.to_vec());
        let (_, _, data, seam) = decode_texture_seam(&t);
        assert_eq!(seam, vitars_platform::gpu::TexelSeam::Rgba16Float);
        for (texel, r, g) in [
            (0usize, 127, -64),
            (1, -127, 64),
            (6, -54, -127),
            (7, -90, 127),
        ] {
            assert_eq!(got(&data, texel, 0), want(r), "SBC5 red texel {texel}");
            assert_eq!(got(&data, texel, 1), want(g), "SBC5 green texel {texel}");
            assert_eq!(lanes(&data, texel)[2..], [0.0, 1.0]);
        }
        // Selector 2 (GRRR): luminance from red, coverage from green.
        let t = tex(0x8b, 2, 4, 4, 16, b5.to_vec());
        let (_, _, data, _) = decode_texture_seam(&t);
        assert_eq!(got(&data, 1, 3), want(64));
        assert_eq!(lanes(&data, 1)[..3], [-1.0, -1.0, -1.0]);

        // A width past one block clips the trailing block, and the second
        // block's own endpoints decide its texels.
        let mut wide = block(127, -127).to_vec();
        wide.extend_from_slice(&block(-127, 127));
        let t = tex(0x89, 0, 6, 4, 16, wide);
        let (_, _, data, _) = decode_texture_seam(&t);
        assert_eq!(data.len(), 6 * 4 * 8);
        assert_eq!(lanes(&data, 4)[0], -1.0, "second block, code 0");
        assert_eq!(got(&data, 5, 0), want(127), "second block, code 1");

        // Cube faces stack in order: face 5's block is its own.
        let mut cube = Vec::new();
        for f in 0..6i8 {
            cube.extend_from_slice(&block(-127 + f * 10, 127));
        }
        let mut t = tex(0x89, 0, 4, 4, 8, cube);
        t.faces = 6;
        t.face_bytes = 8;
        let (_, _, data, _) = decode_texture_seam(&t);
        assert_eq!(data.len(), 6 * 4 * 4 * 8);
        assert_eq!(got(&data, 5 * 16, 0), want(-77), "face 5, code 0");

        // A swizzled image addresses blocks in Morton order, as the
        // byte block walk does: y's bit is the low one, so block (0, 1)
        // is the second block stored and block (1, 0) the third.
        let mut swz = Vec::new();
        for e in [127i8, -127, 64, -64] {
            swz.extend_from_slice(&block(e, -e));
        }
        let mut t = tex(0x89, 0, 8, 8, 16, swz);
        t.tex_type = 0;
        let (_, _, data, _) = decode_texture_seam(&t);
        assert_eq!(lanes(&data, 0)[0], 1.0, "block (0, 0)");
        assert_eq!(got(&data, 4, 0), want(64), "block (1, 0)");
        assert_eq!(lanes(&data, 4 * 8)[0], -1.0, "block (0, 1)");

        // Guest mip levels decode on the same seam: an 8x8 SBC5 with a
        // declared second level carries half texels below level 0.
        let mut chain = vec![0u8; 64];
        let mut level1 = [0u8; 16];
        level1[..8].copy_from_slice(&block(-127, 127));
        level1[8..].copy_from_slice(&block(127, -127));
        chain.extend_from_slice(&level1);
        let mut t = tex(0x8b, 0, 8, 8, 32, chain);
        t.levels = 2;
        t.declared_levels = 2;
        t.face_bytes = 80;
        let mips = guest_mips(&t, 0x1234).expect("the declared chain is held");
        assert_eq!(mips.levels, 2);
        // The chain carries a decode identity derived
        // from level 0's key, never zero and never level
        // 0's own: a resident cache proves a rebuilt
        // chain by it without staging to compare, and
        // changed contents - a new key - derive another.
        assert_ne!(mips.texels.decode_id(), 0);
        assert_ne!(mips.texels.decode_id(), 0x1234);
        assert_eq!(
            guest_mips(&t, 0x1234).expect("same chain").texels.decode_id(),
            mips.texels.decode_id(),
            "the same key derives the same chain identity"
        );
        assert_ne!(
            guest_mips(&t, 0x5678).expect("changed chain").texels.decode_id(),
            mips.texels.decode_id(),
            "changed contents derive a new chain identity"
        );
        assert_eq!(
            guest_mips(&t, 0).expect("identity-less chain").texels.decode_id(),
            0,
            "no level-0 identity proves no chain identity"
        );
        let bytes = &mips.texels[..];
        assert_eq!(bytes.len(), 4 * 4 * 8);
        assert_eq!(lanes(bytes, 0), [-1.0, 1.0, 0.0, 1.0]);

        // The unsigned forms stay on the byte seam.
        for fmt in [0x88, 0x8a] {
            assert_eq!(seam_for_format(fmt), vitars_platform::gpu::TexelSeam::Rgba8, "{fmt:#x}");
        }
    }

    /// ETC1 (`0x84`) decodes as opaque RGB in both the per-texel and whole-face paths.
    ///
    /// The vectors are worked from the published ETC1 layout: individual mode stores two
    /// 4-bit base colours, differential mode a 5-bit base plus a 3-bit signed delta, and
    /// selector 0 in modifier table 0 adds 2 to every channel. A differential sum outside
    /// 0..31 is undefined in ETC1 (ETC2 reuses it for other modes); the decoder clamps it
    /// rather than wrapping to the opposite end of the range.
    #[test]
    fn etc1_decodes_opaque_rgb() {
        assert_eq!(block_layout(0x84), Some((4, 4, 8)));
        // Individual, flip 0: left base (15, 0, 8), right base (0, 15, 8), table 0,
        // selector 0 (+2) everywhere.
        let b = [0xf0, 0x0f, 0x88, 0, 0, 0, 0, 0];
        let t = tex(0x84, 0, 4, 4, 8, b.to_vec());
        assert_eq!(texel_rgba_face(&t, 0, 0, 0), [255, 2, 138, 255]);
        assert_eq!(texel_rgba_face(&t, 0, 3, 0), [2, 255, 138, 255]);
        let (_, _, face) = decode_texture_rgba8(&t);
        assert_eq!(&face[..4], &[255, 2, 138, 255], "whole-face ETC1 left");
        assert_eq!(&face[12..16], &[2, 255, 138, 255], "whole-face ETC1 right");

        // Differential with both sums out of range: R 31+3 and G 0-4 clamp to 31 and 0,
        // so the right half matches the left instead of wrapping.
        let b = [0xfb, 0x04, 0x80, 0x02, 0, 0, 0, 0];
        let t = tex(0x84, 0, 4, 4, 8, b.to_vec());
        assert_eq!(texel_rgba_face(&t, 0, 0, 0), [255, 2, 134, 255]);
        assert_eq!(texel_rgba_face(&t, 0, 3, 0), [255, 2, 134, 255]);
    }

    #[test]
    fn uncompressed_fast_path_matches_per_texel() {
        // One format from each width family the match arms distinguish.
        // Wide float/signed formats are absent, as 0x1e
        // is: they decode unclamped onto the half seam,
        // and the narrowed byte reading is by design not
        // the per-texel RGBA8 oracle.
        let formats = [
            0x00u32, // 8-bit single channel
            0x02, 0x03, 0x04, 0x05, 0x07, // 16-bit
            0x09, // 16-bit single channel
            0x0c, 0x0e, 0x0f, 0x15, 0x17, // 32-bit
            0x1c, 0x1f,
            0x98, // 24-bit
        ];
        for fmt in formats {
            let Some((bw, bh, bytes)) = block_layout(fmt) else {
                continue;
            };
            assert_eq!(
                (bw, bh),
                (1, 1),
                "format {fmt:#x} is not one texel per block"
            );
            for &(w, h) in &[(4u32, 4u32), (8, 4), (5, 3)] {
                for &tex_type in &[3u32 /* linear */, 0 /* swizzled */] {
                    for &chan_swizzle in &[0u32, 1, 2, 3] {
                        let pw = w.next_power_of_two() as usize;
                        let ph = h.next_power_of_two() as usize;
                        let n = (pw * ph + w as usize * h as usize + 8) * bytes as usize;
                        let pixels: Vec<u8> = (0..n).map(|i| ((i * 53 + 7) % 251) as u8).collect();
                        let mut t = tex(fmt, chan_swizzle, w, h, w * bytes, pixels);
                        t.tex_type = tex_type;
                        let (_, _, fast) = decode_texture_rgba8(&t);
                        let mut slow = Vec::with_capacity(fast.len());
                        for y in 0..h {
                            for x in 0..w {
                                slow.extend_from_slice(&texel_rgba_face(&t, 0, x, y));
                            }
                        }
                        assert_eq!(
                            fast, slow,
                            "fast path differs from per-texel for format {fmt:#x} {w}x{h} \
                             tex_type {tex_type} swizzle {chan_swizzle}"
                        );
                    }
                }
            }
        }
    }

    /// A mip chain's levels are consecutive and largest-first, and every level is laid out
    /// exactly the way level 0 is.
    ///
    /// This is the arithmetic the snapshot sizes its read from and the passthrough finds its
    /// blocks with, so it is asserted against hand-computed numbers rather than against a
    /// second copy of itself. The SWIZZLED case is the one worth spelling out: a level's grid is
    /// padded to a power of two in BLOCKS, so a 12x12 BC3 level is 3x3 blocks stored as 4x4.
    #[test]
    fn a_mip_level_is_laid_out_like_a_level_zero_of_its_own_size() {
        // BC3 (16-byte 4x4 blocks), LINEAR: level l is w>>l wide, block-packed rows.
        let l0 = level_layout(0x87, 3, 64, 32, 0).unwrap();
        assert_eq!(
            (l0.width, l0.height, l0.blocks_x, l0.blocks_y),
            (64, 32, 16, 8)
        );
        assert_eq!((l0.stride, l0.bytes), (16 * 16, 16 * 8 * 16));
        let l2 = level_layout(0x87, 3, 64, 32, 2).unwrap();
        assert_eq!(
            (l2.width, l2.height, l2.blocks_x, l2.blocks_y),
            (16, 8, 4, 2)
        );
        assert_eq!(l2.bytes, 4 * 2 * 16);
        // Offsets accumulate, so level 2 sits after levels 0 and 1.
        let l1 = level_layout(0x87, 3, 64, 32, 1).unwrap();
        assert_eq!(
            level_offset(0x87, 3, 64, 32, 2).unwrap(),
            l0.bytes + l1.bytes
        );
        // SWIZZLED: the stored grid is padded to a power of two IN BLOCKS, which is why a
        // level's size is not simply its block count times the block size.
        let s = level_layout(0x87, 0, 12, 12, 0).unwrap();
        assert_eq!((s.blocks_x, s.blocks_y), (3, 3));
        assert_eq!(s.bytes, 4 * 4 * 16, "a 3x3 block grid is STORED as 4x4");
        // The chain bottoms out at 1x1, which is still one whole block.
        let last = level_layout(0x87, 3, 64, 32, 5).unwrap();
        assert_eq!((last.width, last.height, last.bytes), (2, 1, 16));
        assert_eq!(max_mip_levels(64, 32), 7);
    }

    /// The compressed passthrough must hand the GPU blocks that decode to the SAME image the
    /// decoder produces from the guest's own bytes.
    ///
    /// A swizzled texture stores its blocks in Morton order and Vulkan wants linear block rows,
    /// so the passthrough permutes them - and a permutation is exactly the kind of change that
    /// produces a plausible picture with its 4x4 tiles shuffled. The check is therefore end to
    /// end: decode the guest texture, then decode a LINEAR texture built from the passthrough
    /// bytes, and require the two images to be identical. Nothing here trusts `morton_index`
    /// twice over - the reference decode reaches its blocks by the decoder's own addressing.
    #[test]
    fn the_passthrough_preserves_the_image_it_hands_over() {
        for &(fmt, bb) in &[(0x85u32, 8u32), (0x86, 16), (0x87, 16)] {
            for &tex_type in &[0u32 /* swizzled */, 3 /* linear */] {
                let (w, h) = (16u32, 8u32);
                let levels = max_mip_levels(w, h);
                let total = level_offset(fmt, tex_type, w, h, levels).unwrap() as usize;
                let pixels: Vec<u8> = (0..total).map(|i| ((i * 37 + 11) % 251) as u8).collect();
                let mut t = tex(fmt, 0, w, h, w.div_ceil(4) * bb, pixels);
                t.tex_type = tex_type;
                t.levels = levels;
                t.declared_levels = levels;
                t.face_bytes = total as u32;
                let c = compressed_source(&t, None)
                    .expect("a mipped, identity-swizzled, block-aligned texture");
                assert_eq!(c.levels, levels);
                let bytes = c
                    .cpu_bytes()
                    .expect("a passthrough is always built on the CPU");
                assert_eq!(
                    bytes.len(),
                    (0..levels)
                        .map(|l| {
                            let ll = level_layout(fmt, tex_type, w, h, l).unwrap();
                            (ll.blocks_x * ll.blocks_y * bb) as usize
                        })
                        .sum::<usize>()
                );
                // Level 0 of the passthrough, read back as a LINEAR texture of the same size.
                let l0 = level_layout(fmt, tex_type, w, h, 0).unwrap();
                let n0 = (l0.blocks_x * l0.blocks_y * bb) as usize;
                let linear = tex(fmt, 0, w, h, l0.blocks_x * bb, bytes[..n0].to_vec());
                let (_, _, want) = decode_texture_rgba8(&t);
                let (_, _, got) = decode_texture_rgba8(&linear);
                assert_eq!(
                    got, want,
                    "passthrough changed the image for {fmt:#x} type {tex_type}"
                );
            }
        }
    }

    /// Every condition that refuses a LOSSLESS passthrough refuses it, and a texture meeting all
    /// of them is accepted.
    ///
    /// Each condition is a different WRONG PICTURE rather than a slow one, so the temptation to
    /// let one through "just this once" has to fail here. The mip condition is the subtle one:
    /// dropping the chain trades a memory defect for the white-speckle image defect.
    ///
    /// Asserted against `passthrough_source`, NOT `compressed_source` - a refusal is not a
    /// decision to decode, it is a decision to re-encode instead (see the test below). Pointing
    /// this at the outer function would silently stop testing anything the day the fallback
    /// landed, because every refusal would still come back `Some`.
    #[test]
    fn a_passthrough_is_refused_for_each_stated_reason() {
        let build = |fmt: u32, tex_type: u32, w: u32, h: u32| {
            let levels = max_mip_levels(w, h);
            let total = level_offset(fmt, tex_type, w, h, levels).unwrap() as usize;
            let mut t = tex(fmt, 0, w, h, w.div_ceil(4) * 16, vec![7u8; total]);
            t.tex_type = tex_type;
            t.levels = levels;
            t.declared_levels = levels;
            t.face_bytes = total as u32;
            t
        };
        assert!(
            passthrough_source(&build(0x87, 3, 16, 8)).is_some(),
            "the accepted case"
        );
        // A format Vulkan does not have.
        assert!(
            passthrough_source(&build(0x83, 3, 16, 8)).is_none(),
            "PVRTC has no Vulkan format"
        );
        assert!(
            passthrough_source(&build(0x88, 3, 16, 8)).is_none(),
            "BC4 is not a four-channel format"
        );
        // A non-identity channel swizzle - applied during the decode, with no shader path.
        let mut s = build(0x87, 3, 16, 8);
        s.swizzle = 1 << 12;
        assert!(
            passthrough_source(&s).is_none(),
            "a permuted texture must not pass through raw"
        );
        // A size that is not a multiple of the 4x4 block: Vulkan refuses to create it.
        assert!(
            passthrough_source(&build(0x87, 3, 14, 8)).is_none(),
            "14 is not a multiple of 4"
        );
        // No guest mip chain on a texture big enough to need one, while the guest asks the
        // hardware to FILTER between levels - so the device really is reading levels we would
        // not be supplying.
        let mut m = build(0x87, 3, 16, 8);
        m.levels = 1;
        m.mip_filter = 1;
        assert!(
            passthrough_source(&m).is_none(),
            "level 0 alone is the white-speckle failure"
        );
        // The same texture with mip filtering OFF is one the DEVICE samples from its base level
        // alone, so one level is the faithful answer and not a dropped chain. This is the
        // largest single texture in a measured race frame - 42.7 MB as RGBA8, 8 MB as blocks.
        m.mip_filter = 0;
        assert!(
            passthrough_source(&m).is_some(),
            "a texture the hardware itself samples mipless has no chain to lose"
        );
        // ... but a 4x4 texture HAS no chain to have, so one level is the whole truth.
        let mut tiny = build(0x87, 3, 4, 4);
        tiny.levels = 1;
        assert!(
            passthrough_source(&tiny).is_some(),
            "a 4x4 texture's chain is one level"
        );
    }

    /// A cube passes through as six chains, face after face, each read from `face_bytes` apart -
    /// the order the uploader gives Vulkan its layers in.
    #[test]
    fn a_cube_passes_through_every_face_in_layer_order() {
        let (w, h) = (64u32, 64u32);
        let levels = max_mip_levels(w, h);
        let chain = level_offset(0x87, 2, w, h, levels).unwrap();
        let stride = cube_face_stride(0x87, 2, w, h).unwrap();
        assert_eq!(chain, 5488);
        assert_eq!(stride, 6144, "a 64x64 UBC3 chain rounded up to 2 KB");
        // Each face's bytes carry its face number, so the output says where it read from.
        let mut pixels = vec![0xeeu8; (stride * 6) as usize];
        for f in 0..6 {
            let at = (f * stride) as usize;
            pixels[at..at + chain as usize].fill(f as u8);
        }
        let mut t = tex(0x87, 0, w, h, w.div_ceil(4) * 16, pixels);
        t.tex_type = 2;
        t.faces = 6;
        t.levels = levels;
        t.declared_levels = levels;
        t.face_bytes = stride;
        let c = passthrough_source(&t).expect("a cube with its chains passes through");
        let vitars_platform::gpu::CompressedData::Cpu(data) = &c.data else {
            panic!("CPU bytes")
        };
        assert_eq!(data.len(), (chain * 6) as usize);
        for f in 0..6u32 {
            let face = &data[(f * chain) as usize..((f + 1) * chain) as usize];
            assert!(
                face.iter().all(|&b| b == f as u8),
                "face {f} read its own chain"
            );
        }
    }

    /// The two measured cubes - see [`cube_face_stride`]: 128x128 UBC3 faces 22528 apart (chain
    /// 21872) and 128x128 UBC1 faces 12288 apart (chain 10936, which 1 KB rounding gets wrong).
    #[test]
    fn a_cube_face_stride_is_its_full_chain_rounded_to_two_kilobytes() {
        assert_eq!(level_offset(0x87, 2, 128, 128, 8), Some(21872));
        assert_eq!(cube_face_stride(0x87, 2, 128, 128), Some(22528));
        assert_eq!(level_offset(0x85, 2, 128, 128, 8), Some(10936));
        assert_eq!(cube_face_stride(0x85, 2, 128, 128), Some(12288));
        assert_eq!(cube_face_stride(0x85, 2, 64, 64), Some(4096));
        assert_eq!(cube_face_stride(0x85, 2, 16, 16), Some(128));
    }

    /// A refusal falls through to the TRANSCODE, not to the plain decode.
    ///
    /// This is where the megabytes actually are. Two 4096x2048 UBC2 surfaces in a measured race
    /// frame declare one mip level while asking the hardware to filter between levels - the
    /// passthrough must refuse them, and letting them land as RGBA8 costs 45.3 MB against the
    /// 11.3 MB a re-encode with a generated chain costs. The distinction the test protects is
    /// that a refusal is a decision about WHICH compressed path, never a decision to expand.
    #[test]
    fn a_refused_passthrough_falls_through_to_the_transcode() {
        let (w, h) = (16u32, 8u32);
        let levels = max_mip_levels(w, h);
        let total = level_offset(0x87, 3, w, h, levels).unwrap() as usize;
        let mut t = tex(0x87, 0, w, h, w.div_ceil(4) * 16, vec![7u8; total]);
        t.tex_type = 3;
        t.levels = 1;
        t.mip_filter = 1;
        t.face_bytes = total as u32;
        assert!(
            passthrough_source(&t).is_none(),
            "the passthrough must refuse this"
        );
        let c = compressed_done(&t).expect("but it must still reach the GPU compressed");
        assert!(
            c.transcoded,
            "and it must be labelled as re-encoded, not as guest blocks"
        );
        assert_eq!(
            c.levels, levels,
            "the transcode owns the encode, so it supplies the chain"
        );
    }

    /// The PVRTC transcode must produce a texture the GPU can actually be given: one block
    /// format for the whole chain, a FULL chain down to 1x1, and each level exactly its own
    /// block count in bytes.
    ///
    /// The chain length is the part worth pinning. The passthrough carries the guest's levels
    /// and refuses when there are none; this path owns the encode, so it can and must build the
    /// rest - a transcode that quietly shipped one level would be the white-speckle failure with
    /// a different cause. Here the source declares ONE level, and the result must still be the
    /// full seven.
    #[test]
    fn a_transcode_builds_a_full_chain_even_from_a_mipless_source() {
        // A PVRTC1 4bpp (0x83) source. The bytes are arbitrary - what is under test is the
        // chain's SHAPE, and the decoder's own correctness has its own tests.
        let (w, h) = (64u32, 64u32);
        let level0 = level_layout(0x83, 0, w, h, 0).unwrap();
        let mut t = tex(
            0x83,
            0,
            w,
            h,
            level0.stride,
            vec![0x5Au8; level0.bytes as usize],
        );
        t.tex_type = 0;
        t.levels = 1;
        t.face_bytes = level0.bytes;
        let c = transcode_done(&t).expect("PVRTC is exactly what this path is for");
        assert_eq!(c.levels, max_mip_levels(w, h), "the chain must reach 1x1");
        assert_eq!(c.levels, 7);
        let bb = c.format.block_bytes();
        let want: usize = (0..c.levels)
            .map(|l| {
                let (lw, lh) = ((w >> l).max(1), (h >> l).max(1));
                (lw.div_ceil(4) * lh.div_ceil(4) * bb) as usize
            })
            .sum();
        let bytes = c
            .cpu_bytes()
            .expect("the BC target is always encoded on the CPU");
        assert_eq!(
            bytes.len(),
            want,
            "every level is its own block count, no more and no less"
        );
    }

    /// The transcode picks ONE format for the whole texture, and picks it by whether any level
    /// has alpha.
    ///
    /// A mip chain is a single GPU texture, so a level that happens to be opaque cannot be BC1
    /// while its neighbour is BC3 - and the decision has to look at every level, because a
    /// box-filtered level can carry alpha that level 0's corner texels only hinted at.
    #[test]
    fn a_transcode_picks_one_format_for_the_whole_chain() {
        let (w, h) = (16u32, 16u32);
        let l0 = level_layout(0x83, 0, w, h, 0).unwrap();
        // An all-ones PVRTC block decodes opaque, so this exercises the BC1 arm; the point of
        // the assert is that the format does not vary level to level, whichever arm it takes.
        let mut t = tex(0x83, 0, w, h, l0.stride, vec![0xFFu8; l0.bytes as usize]);
        t.tex_type = 0;
        t.levels = 1;
        t.face_bytes = l0.bytes;
        let c = transcode_done(&t).unwrap();
        let bb = c.format.block_bytes();
        assert!(matches!(c.format, BlockFormat::Bc1 | BlockFormat::Bc3));
        // Consistency check: the byte total is only reachable with ONE block size throughout.
        let want: usize = (0..c.levels)
            .map(|l| (((w >> l).max(1).div_ceil(4)) * ((h >> l).max(1).div_ceil(4)) * bb) as usize)
            .sum();
        assert_eq!(
            c.cpu_bytes()
                .expect("the BC target is always encoded on the CPU")
                .len(),
            want
        );
    }

    /// A COMPRESSED UPLOAD IS ALWAYS THE GUEST'S OWN RESOLUTION. NEVER SMALLER.
    ///
    /// # The test that would have caught the worst regression in this file's history
    /// A previous version served a REDUCED-resolution encode while a full one was built over
    /// later frames, so a screen transition would not freeze. On the target device the reduced
    /// version never got past 128 texels a side, so a 2048x2048 atlas rendered at a sixteenth of
    /// its resolution per axis - for the whole run. It shipped, because every test asked whether
    /// the encode was well FORMED and none asked whether it was the right SIZE.
    ///
    /// Compression may change how bytes are stored. It may not change how much of the picture
    /// there is. If an encode cannot be afforded it is refused and the texture is decoded at full
    /// resolution instead - `None` here, never a smaller texture.
    #[test]
    fn a_compressed_upload_is_never_smaller_than_the_guests_texture() {
        for (w, h, levels) in [
            (64u32, 64u32, 6u32),
            (256, 256, 8),
            (512, 256, 8),
            (1024, 1024, 10),
        ] {
            let total = level_offset(0x83, 0, w, h, levels).unwrap() as usize;
            let pixels: Vec<u8> = (0..total).map(|i| ((i * 31 + 7) % 251) as u8).collect();
            let mut t = tex(0x83, 0, w, h, w.div_ceil(4), pixels);
            t.tex_type = 0;
            t.levels = levels;
            t.declared_levels = levels;
            t.face_bytes = total as u32;

            // A refusal is allowed. A SMALLER texture is not.
            if let Some(c) = transcode_done(&t) {
                assert_eq!(
                    (c.width, c.height),
                    (w, h),
                    "{w}x{h} was encoded at a reduced size"
                );
                assert_eq!(
                    c.levels, levels,
                    "{w}x{h} must carry its declared chain, no level past it"
                );
                // And the bytes must actually be there for every level of that full chain - a
                // correct header over a short buffer is the same defect wearing a disguise.
                let bb = c.format.block_bytes();
                let want: usize = (0..c.levels)
                    .map(|l| {
                        let (lw, lh) = ((w >> l).max(1), (h >> l).max(1));
                        (lw.div_ceil(4) * lh.div_ceil(4) * bb) as usize
                    })
                    .sum();
                let bytes = c
                    .cpu_bytes()
                    .expect("the BC target is always encoded on the CPU");
                assert_eq!(
                    bytes.len(),
                    want,
                    "{w}x{h} is short of its own declared chain"
                );
            }
        }
    }

    /// The passthrough carries the guest's blocks, so it is full resolution by construction - but
    /// assert it, because `CompressedUpload::width` is a field somebody could fill in wrongly.
    #[test]
    fn a_passthrough_reports_the_guests_own_size() {
        let (w, h, levels) = (256u32, 256u32, 9u32);
        let bb = 8u32;
        let total = level_offset(0x85, 0, w, h, levels).unwrap() as usize;
        let pixels: Vec<u8> = (0..total).map(|i| ((i * 17 + 3) % 249) as u8).collect();
        let mut t = tex(0x85, 0, w, h, w.div_ceil(4) * bb, pixels);
        t.tex_type = 0;
        t.levels = levels;
        t.declared_levels = levels;
        t.face_bytes = total as u32;
        if let Some(c) = passthrough_source(&t) {
            assert_eq!((c.width, c.height), (w, h));
            assert!(!c.transcoded, "the guest's own blocks are not a re-encode");
        }
    }

    /// A format that is neither a Vulkan block format nor PVRTC is left alone entirely.
    #[test]
    fn an_ordinary_uncompressed_texture_is_not_transcoded() {
        let t = tex(0x0c, 0, 16, 16, 64, vec![9u8; 16 * 16 * 4]);
        assert!(
            transcoded_source(&t, None).is_none(),
            "U8U8U8U8 has nothing to transcode"
        );
        assert!(compressed_source(&t, None).is_none());
    }

    /// The block-wise decode path must produce EXACTLY what the per-texel path produces.
    ///
    /// [`decode_face_fast`] exists only to stop re-decoding each 4x4 block sixteen
    /// times; it is not allowed to be a different decoder. The per-texel function is the
    /// oracle, so this compares the two over every block-compressed format, both swizzled
    /// (Morton) and linear addressing, and at sizes that are NOT multiples of the block -
    /// the partial trailing blocks are where a block walker goes wrong.
    #[test]
    fn blockwise_decode_matches_per_texel() {
        // BC1/BC4 (8-byte blocks) and BC2/BC3/BC5 (16-byte blocks), both signs of the
        // one/two-channel pair included: their SWIZZLE1/SWIZZLE2 routing is applied in
        // both paths and must not drift between them.
        for &(fmt, block_bytes) in &[
            (0x85u32, 8usize),
            (0x86, 16),
            (0x87, 16),
            (0x88, 8),
            (0x89, 8),
            (0x8a, 16),
            (0x8b, 16),
        ] {
            for &(w, h) in &[(4u32, 4u32), (8, 8), (16, 8), (7, 5), (13, 3)] {
                for &tex_type in &[3u32 /* linear */, 0 /* swizzled */] {
                    for &chan_swizzle in &[0u32, 1, 3, 5] {
                        let bx = w.div_ceil(4).next_power_of_two() as usize;
                        let by = h.div_ceil(4).next_power_of_two() as usize;
                        // Enough bytes for the padded Morton grid, filled with a pattern
                        // that varies per byte so every endpoint and index bit differs.
                        let n = bx * by * block_bytes + block_bytes;
                        let pixels: Vec<u8> = (0..n).map(|i| ((i * 37 + 11) % 251) as u8).collect();
                        let mut t = tex(
                            fmt,
                            chan_swizzle,
                            w,
                            h,
                            w.div_ceil(4) * block_bytes as u32,
                            pixels,
                        );
                        t.tex_type = tex_type;
                        let (_, _, fast) = decode_texture_rgba8(&t);
                        let mut slow = Vec::with_capacity(fast.len());
                        for y in 0..h {
                            for x in 0..w {
                                slow.extend_from_slice(&texel_rgba_face(&t, 0, x, y));
                            }
                        }
                        if matches!(fmt, 0x89 | 0x8b) {
                            // Signed forms decode onto the half seam and this
                            // byte view narrows it back: a lane can land one
                            // step from the byte oracle's rounding. The half
                            // lanes themselves are exact, pinned separately.
                            assert!(
                                fast.iter()
                                    .zip(&slow)
                                    .all(|(a, b)| a.abs_diff(*b) <= 1),
                                "signed block-wise decode differs from per-texel by \
                                 more than the narrowing step for format {fmt:#x} \
                                 {w}x{h} tex_type {tex_type} swizzle {chan_swizzle}"
                            );
                        } else {
                            assert_eq!(
                                fast, slow,
                                "block-wise decode differs from per-texel for format {fmt:#x} \
                                 {w}x{h} tex_type {tex_type} swizzle {chan_swizzle}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// The whole-image PVRTC decode must produce EXACTLY what the per-texel path produces.
    ///
    /// Same contract as the two above, over the family that carries 47% of everything a race
    /// frame decodes. PVRTC is the awkward one: a texel reads five blocks, the upscale wraps
    /// at the edges, and the whole-image pass walks the SHIFTED grid rather than the texel
    /// grid - so an off-by-half-a-block there would still fill every texel, just with its
    /// neighbour's colours. Only a comparison against the oracle catches that.
    ///
    /// Covers both variants (PVRTC1 `0x80`/`0x81`, PVRTC2 `0x82`/`0x83`), both bit rates
    /// (whose blocks are 4x4 and 8x4), both addressing modes, and sizes that are not
    /// multiples of the block, including one narrower than a single block.
    #[test]
    fn pvrtc_whole_image_matches_per_texel() {
        for fmt in [0x80u32, 0x81, 0x82, 0x83] {
            for &(w, h) in &[(8u32, 8u32), (16, 16), (32, 8), (8, 4), (12, 6), (5, 3)] {
                for &tex_type in &[3u32 /* linear */, 0 /* swizzled */] {
                    let variant = crate::pvrtc::Variant::from_base_format(fmt).unwrap();
                    let (bw, bh) = variant.block_size();
                    // Enough bytes for the padded Morton block grid, filled with a pattern
                    // that varies per byte so the colours, the flags and every modulation
                    // code differ block to block.
                    let bx = w.div_ceil(bw).next_power_of_two() as usize;
                    let by = h.div_ceil(bh).next_power_of_two() as usize;
                    let n = (bx * by + 2) * 8;
                    let pixels: Vec<u8> = (0..n).map(|i| ((i * 41 + 17) % 251) as u8).collect();
                    let mut t = tex(fmt, 0, w, h, w, pixels);
                    t.tex_type = tex_type;
                    let (_, _, fast) = decode_texture_rgba8(&t);
                    let mut slow = Vec::with_capacity(fast.len());
                    for y in 0..h {
                        for x in 0..w {
                            slow.extend_from_slice(&texel_rgba_face(&t, 0, x, y));
                        }
                    }
                    assert_eq!(
                        fast, slow,
                        "whole-image PVRTC decode differs from per-texel for format \
                         {fmt:#x} {w}x{h} tex_type {tex_type}"
                    );
                }
            }
        }
    }

    #[test]
    fn u8u8u8u8_swizzles() {
        // Memory bytes per texel: b0,b1,b2,b3. The swizzle names channels MSB->LSB,
        // and the texel MSB is byte b3 (little-endian).
        let px = vec![10, 20, 30, 40, /* t1 */ 50, 60, 70, 80];
        // ABGR (0): b3=A,b2=B,b1=G,b0=R -> RGBA = [b0,b1,b2,b3].
        let t = tex(0x0c, 0, 2, 1, 8, px.clone());
        assert_eq!(sample_texture(&t, u_of(0, 2), 0.0), [10, 20, 30, 40]);
        assert_eq!(sample_texture(&t, u_of(1, 2), 0.0), [50, 60, 70, 80]);
        // ARGB (1): b3=A,b2=R,b1=G,b0=B -> RGBA = [b2,b1,b0,b3].
        let t = tex(0x0c, 1, 2, 1, 8, px.clone());
        assert_eq!(sample_texture(&t, u_of(0, 2), 0.0), [30, 20, 10, 40]);
        // RGBA (2): b3=R,b2=G,b1=B,b0=A -> RGBA = [b3,b2,b1,b0].
        let t = tex(0x0c, 2, 2, 1, 8, px.clone());
        assert_eq!(sample_texture(&t, u_of(0, 2), 0.0), [40, 30, 20, 10]);
        // BGRA (3): b3=B,b2=G,b1=R,b0=A -> RGBA = [b1,b2,b3,b0].
        let t = tex(0x0c, 3, 2, 1, 8, px);
        assert_eq!(sample_texture(&t, u_of(0, 2), 0.0), [20, 30, 40, 10]);
    }

    #[test]
    fn argb_keeps_low_alpha_translucent_not_a_color() {
        // The regression that motivated the swizzle fix: a "Loading" text
        // highlight is an ARGB U8U8U8U8 texel [ff ff ff 40] = white at 25% alpha.
        // A wrong swizzle turned the 0x40 alpha byte into a color -> opaque yellow.
        let t = tex(0x0c, 1, 1, 1, 4, vec![0xff, 0xff, 0xff, 0x40]);
        assert_eq!(sample_texture(&t, 0.5, 0.0), [0xff, 0xff, 0xff, 0x40]);
    }

    #[test]
    fn u8u8u8_is_24bit_opaque_rgb() {
        // 0x98 must not be read as 32-bit (it aliases S32 under a 5-bit field).
        let t = tex(0x98, 0, 2, 1, 6, vec![1, 2, 3, 4, 5, 6]);
        assert_eq!(sample_texture(&t, u_of(0, 2), 0.0), [1, 2, 3, 255]);
        assert_eq!(sample_texture(&t, u_of(1, 2), 0.0), [4, 5, 6, 255]);
    }

    #[test]
    fn u1u5u5u5_alpha_and_channels() {
        // ABGR: high 5 bits map to B (output[0]=c2=low 5), 1-bit alpha at 0x8000.
        // Opaque with only the low 5 bits set -> red 255 in ABGR order.
        let w: u16 = 0x8000 | 0x001f;
        let t = tex(0x04, 0, 1, 1, 2, w.to_le_bytes().to_vec());
        assert_eq!(sample_texture(&t, 0.5, 0.0), [255, 0, 0, 255]);
        // Alpha bit clear -> transparent.
        let t = tex(0x04, 0, 1, 1, 2, 0x001fu16.to_le_bytes().to_vec());
        assert_eq!(sample_texture(&t, 0.5, 0.0)[3], 0);
    }

    #[test]
    fn u5u6u5_opaque_565() {
        // Middle 6 bits are green in either channel order.
        let t = tex(0x05, 0, 1, 1, 2, 0x07e0u16.to_le_bytes().to_vec());
        assert_eq!(sample_texture(&t, 0.5, 0.0), [0, 255, 0, 255]);
        // BGR (swizzle 0): top 5 bits = blue.
        let t = tex(0x05, 0, 1, 1, 2, 0xf800u16.to_le_bytes().to_vec());
        assert_eq!(sample_texture(&t, 0.5, 0.0), [0, 0, 255, 255]);
        // RGB (swizzle 1): top 5 bits = red.
        let t = tex(0x05, 1, 1, 1, 2, 0xf800u16.to_le_bytes().to_vec());
        assert_eq!(sample_texture(&t, 0.5, 0.0), [255, 0, 0, 255]);
    }

    #[test]
    fn u8_single_channel_swizzle1() {
        // A single-channel U8 (base 0x00) coverage texel routes to RGBA per SWIZZLE1.
        // Regression guard: the selector must be read once (not double-shifted), or a
        // font atlas's RRRR coverage would decode to red [r,0,0,255] instead of grey.
        let c = 200u8;
        // The three modes retail titles are MEASURED to use, and the roles that make them
        // meaningful. These are what pin the high-to-low reading of the selector name; see
        // `swizzle1`'s own doc for the measurement and for why the header cannot settle it.
        //
        // R111 (7): white RGB with the byte as ALPHA - a glyph atlas. Decoding this as
        // `[c,255,255,255]` is what painted a golf title's every string as a cyan box.
        let t = tex(0x00, 7, 1, 1, 1, vec![c]);
        assert_eq!(sample_texture(&t, 0.5, 0.5), [255, 255, 255, c]);
        // R000 (6): black with the byte as alpha - a mask. The mirror of R111, and the mode
        // this title binds a thousand times a frame; the other reading makes every one of
        // those bindings alpha-zero.
        let t = tex(0x00, 6, 1, 1, 1, vec![c]);
        assert_eq!(sample_texture(&t, 0.5, 0.5), [0, 0, 0, c]);
        // 1RRR (5): opaque greyscale - a luminance/detail map.
        let t = tex(0x00, 5, 1, 1, 1, vec![c]);
        assert_eq!(sample_texture(&t, 0.5, 0.5), [c, c, c, 255]);
        // RRRR (3): the byte in all four channels. Symmetric - it reads the same either way
        // round, which is why it could never have caught the mirrored table.
        let t = tex(0x00, 3, 1, 1, 1, vec![c]);
        assert_eq!(sample_texture(&t, 0.5, 0.5), [c, c, c, c]);
        // R (0): one named channel, so also direction-free - the byte in red, opaque.
        let t = tex(0x00, 0, 1, 1, 1, vec![c]);
        assert_eq!(sample_texture(&t, 0.5, 0.5), [c, 0, 0, 255]);
    }

    #[test]
    fn linear_filter_bilerps() {
        // A 2x1 U8 RRRR texture [0, 200] with LINEAR magnify: sampling the midpoint
        // between the two texel centers yields the average, not a nearest texel.
        let mut t = tex(0x00, 3, 2, 1, 2, vec![0, 200]);
        t.mag_filter = 1; // SCE_GXM_TEXTURE_FILTER_LINEAR
        // Texel centers at u=0.25 and u=0.75; the midpoint u=0.5 averages to ~100.
        let mid = sample_texture(&t, 0.5, 0.0);
        assert!(
            (mid[0] as i32 - 100).abs() <= 1,
            "expected ~100, got {}",
            mid[0]
        );
        // POINT (default) at the same point snaps to one texel (0 or 200), not ~100.
        let p = tex(0x00, 3, 2, 1, 2, vec![0, 200]);
        assert!(sample_texture(&p, 0.5, 0.0)[0] == 0 || sample_texture(&p, 0.5, 0.0)[0] == 200);
    }

    #[test]
    fn repeat_wrap_is_fractional() {
        let t = tex(0x0c, 0, 2, 1, 8, vec![10, 0, 0, 255, 20, 0, 0, 255]);
        // u = 1.25 wraps to 0.25 -> texel 0; u = -0.25 wraps to 0.75 -> texel 1.
        assert_eq!(sample_texture(&t, 1.0 + u_of(0, 2), 0.0)[0], 10);
        assert_eq!(sample_texture(&t, -1.0 + u_of(1, 2), 0.0)[0], 20);
    }

    #[test]
    fn second_row_uses_stride() {
        // 1x2 texture, stride 8 (padded): row 1 begins at byte 8.
        let t = tex(0x0c, 0, 1, 2, 8, vec![1, 2, 3, 4, 0, 0, 0, 0, 9, 8, 7, 6]);
        assert_eq!(sample_texture(&t, 0.5, u_of(0, 2)), [1, 2, 3, 4]);
        assert_eq!(sample_texture(&t, 0.5, u_of(1, 2)), [9, 8, 7, 6]);
    }

    // Build a texture with an explicit `SceGxmTextureType` selector (LINEAR = 3,
    // SWIZZLED = 0), so the block-compressed / swizzled paths can be exercised.
    fn tex_typed(
        base_format: u32,
        tex_type: u32,
        w: u32,
        h: u32,
        stride: u32,
        pixels: Vec<u8>,
    ) -> BoundTexture {
        let face_bytes = pixels.len() as u32;
        BoundTexture {
            pixels_id: crate::capture::next_pixels_id(),
            unit: 0,
            base_format,
            swizzle: 0,
            tex_type,
            width: w,
            height: h,
            stride,
            faces: 1,
            face_bytes,
            levels: 1,
            declared_levels: 1,
            data_addr: 0,
            pixels: pixels.into(),
            u_addr_mode: 0,
            v_addr_mode: 0,
            lod_bias: 0,
            lod_min: 0,
            min_filter: 0,
            mag_filter: 0,
            mip_filter: 0,
            gamma: 0,
            yuv_profile: 0,
        }
    }

    #[test]
    fn bc2_block_alpha_and_color() {
        // One BC2 (DXT3) 4x4 block: 8 bytes 4-bit alpha, then a BC1 color sub-block.
        // Color endpoint c0 = white 565 with all-zero indices, so every texel is
        // white; alpha byte 0 holds texel 0 (low nibble = 15) and texel 1 (high
        // nibble = 0). This is the common menu-font case: white RGB, glyph coverage
        // carried entirely in the 4-bit alpha.
        let mut block = vec![0u8; 16];
        block[0] = 0x0F; // texel0 alpha=15 (opaque), texel1 alpha=0 (transparent)
        block[8] = 0xFF; // c0 low byte
        block[9] = 0xFF; // c0 high byte -> 0xFFFF = white
        let t = tex_typed(0x86, 3, 4, 4, 16, block); // LINEAR layout
        assert_eq!(
            sample_texture(&t, u_of(0, 4), u_of(0, 4)),
            [255, 255, 255, 255]
        );
        assert_eq!(
            sample_texture(&t, u_of(1, 4), u_of(0, 4)),
            [255, 255, 255, 0]
        );
    }

    #[test]
    fn bc1_punchthrough_alpha() {
        // BC1 with c0 <= c1 selects the 3-color + punch-through mode: index 3 is
        // transparent black. c0 = 0, c1 = white, index 3 for texel 0.
        let mut block = vec![0u8; 8];
        block[0] = 0x00;
        block[1] = 0x00; // c0 = 0
        block[2] = 0xFF;
        block[3] = 0xFF; // c1 = white (c0 <= c1 -> punch-through)
        block[4] = 0x03; // texel 0 index = 3 -> transparent
        let t = tex_typed(0x85, 3, 4, 4, 8, block);
        assert_eq!(sample_texture(&t, u_of(0, 4), u_of(0, 4)), [0, 0, 0, 0]);
    }

    #[test]
    fn morton_zorder_matches_reference() {
        // Z-order over a square power-of-two block grid: bit(2i)=y_i, bit(2i+1)=x_i.
        assert_eq!(morton_index(0, 0, 4, 4), 0);
        assert_eq!(morton_index(1, 0, 4, 4), 2);
        assert_eq!(morton_index(0, 1, 4, 4), 1);
        assert_eq!(morton_index(1, 1, 4, 4), 3);
        assert_eq!(morton_index(2, 1, 4, 4), 9);
        // Wider-than-tall grid: leftover columns tile as whole 4x4 squares to the
        // right, so block (4,0) begins the second square at index 16.
        assert_eq!(morton_index(4, 0, 8, 4), 16);
    }

    #[test]
    fn bc2_swizzled_block_addressing() {
        // A 16x16-texel swizzled BC2 texture = a 4x4 grid of 16-byte blocks. Block
        // (2,1) is at Morton index 9 (vs linear index 6), so a correct swizzle read
        // must fetch from byte 9*16. Mark that block white-transparent and the rest
        // opaque, then sample a texel inside block (2,1) and require alpha 0.
        let mut px = vec![0u8; 16 * 16]; // 16 blocks
        for b in 0..16 {
            px[b * 16] = 0xFF; // both low texels opaque
            px[b * 16 + 8] = 0xFF;
            px[b * 16 + 9] = 0xFF; // c0 white
        }
        let target = morton_index(2, 1, 4, 4) as usize; // = 9
        assert_eq!(target, 9);
        px[target * 16] = 0x00; // block (2,1): texel 0 alpha 0
        let t = tex_typed(0x86, 0, 16, 16, 0, px); // SWIZZLED
        // Texel (8,4) is texel 0 of block (2,1).
        assert_eq!(sample_texture(&t, u_of(8, 16), u_of(4, 16))[3], 0);
        // A neighboring block (texel (0,0), block (0,0)) stays opaque.
        assert_eq!(sample_texture(&t, u_of(0, 16), u_of(0, 16))[3], 255);
    }

    /// UNCOMPRESSED textures are Morton-addressed when swizzled too, which the decoder once
    /// applied only to the block-compressed path. The failure it caused is worth naming: a
    /// retail title's small cyan-on-black UI panels rendered as blocky two-colour static,
    /// which reads as deliberate "data readout" art rather than a bug, because a permutation
    /// preserves every colour and only moves it. Nothing else on those screens showed it -
    /// the rest were LINEAR, solid 8x8 fills, or block-compressed.
    #[test]
    fn u8x4_swizzled_texel_addressing() {
        // An 8x8 U8U8U8U8 swizzled texture. Texel (2,1) sits at Morton index 9 but linear
        // index 1*8+2 = 10, so the two readings disagree and the test can tell them apart.
        let (w, h) = (8u32, 8u32);
        let mut px = vec![0u8; (w * h * 4) as usize];
        let target = morton_index(2, 1, w, h) as usize;
        assert_eq!(target, 9);
        assert_ne!(
            target,
            (1 * w + 2) as usize,
            "row-major and Morton must differ here"
        );
        px[target * 4] = 0xFF; // mark that texel's first channel
        let t = tex_typed(0x0c, 0, w, h, w * 4, px);
        assert_eq!(sample_texture(&t, u_of(2, 8), u_of(1, 8))[0], 0xFF);
        // The texel a row-major reader would have returned instead must stay clear, so a
        // regression cannot pass by marking everything.
        assert_eq!(sample_texture(&t, u_of(1, 8), u_of(1, 8))[0], 0x00);
    }

    /// The LINEAR path must stay row-major - the swizzle fix above applies only to swizzled
    /// types, and most correctly-rendering UI textures are LINEAR.
    #[test]
    fn u8x4_linear_texel_addressing_is_row_major() {
        let (w, h) = (8u32, 8u32);
        let mut px = vec![0u8; (w * h * 4) as usize];
        px[((1 * w + 2) * 4) as usize] = 0xFF;
        let t = tex_typed(0x0c, 3, w, h, w * 4, px); // LINEAR
        assert_eq!(sample_texture(&t, u_of(2, 8), u_of(1, 8))[0], 0xFF);
    }
}

#[cfg(test)]
mod morton_table_tests {
    use super::*;

    /// The tables are an OPTIMISATION of `morton_index`, so the only thing worth asserting is
    /// that they are the SAME FUNCTION - over both leftover-tiling branches (wider-than-tall
    /// and taller-than-wide), the square case, and non-power-of-two extents where the padded
    /// grid is larger than the level.
    #[test]
    fn morton_tables_reproduce_morton_index_exactly() {
        for &(w, h) in &[
            (1u32, 1u32),
            (8, 8),
            (16, 4),
            (4, 16),
            (32, 8),
            (5, 3),
            (13, 27),
            (64, 64),
            (128, 32),
            (7, 1),
            (1, 7),
        ] {
            let (pw, ph) = (w.next_power_of_two(), h.next_power_of_two());
            let (xs, ys) = morton_tables(pw, ph, w, h);
            for y in 0..h {
                for x in 0..w {
                    assert_eq!(
                        xs[x as usize] + ys[y as usize],
                        morton_index(x, y, pw, ph),
                        "level {w}x{h} (padded {pw}x{ph}) at ({x}, {y})"
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod png_tests {
    use super::*;

    /// The decoder exists to read this module's own output, so the round trip is the
    /// whole specification.
    #[test]
    fn png_round_trips_through_encode_and_decode() {
        let (w, h) = (7u32, 3u32);
        let rgba: Vec<u8> = (0..(w * h * 4)).map(|i| (i * 7 % 251) as u8).collect();
        let png = rgba_to_png(w, h, &rgba);
        let (dw, dh, out) = png_to_rgba(&png).expect("decode");
        assert_eq!((dw, dh), (w, h));
        assert_eq!(out, rgba);
    }

    /// A big image spans several 64 KiB stored blocks; the block walk must not stop
    /// at the first one.
    #[test]
    fn png_round_trips_across_multiple_stored_blocks() {
        let (w, h) = (200u32, 120u32); // 200*4+1 per row * 120 = 96120 bytes > 65535
        let rgba: Vec<u8> = (0..(w * h * 4)).map(|i| (i % 256) as u8).collect();
        let (dw, dh, out) = png_to_rgba(&rgba_to_png(w, h, &rgba)).expect("decode");
        assert_eq!((dw, dh), (w, h));
        assert_eq!(out, rgba);
    }

    /// The F16 encoder against the decoder that already reads real guest data, over EVERY
    /// finite half - so the round trip is exhaustive rather than sampled.
    ///
    /// Exhaustive matters here because the interesting cases are the ones a hand-picked list
    /// misses: the subnormal range below 2^-14 (where the implicit leading one has to be
    /// shifted back in) and the rounding ties, which is where a plausible-looking encoder
    /// quietly loses a bit.
    #[test]
    fn every_finite_half_survives_a_round_trip_through_f32() {
        for h in 0u16..=0xffff {
            if (h >> 10) & 0x1f == 0x1f {
                continue; // Inf/NaN: not a value equality holds for
            }
            let back = f32_to_half(half_to_f32(h));
            assert_eq!(
                back,
                h,
                "half {h:#06x} -> {} -> {back:#06x}",
                half_to_f32(h)
            );
        }
    }

    /// The encoder's edges, stated as values rather than as bit patterns.
    #[test]
    fn f32_to_half_saturates_and_rounds() {
        assert_eq!(f32_to_half(1.0), 0x3c00);
        assert_eq!(f32_to_half(0.25), 0x3400);
        assert_eq!(f32_to_half(-0.25), 0xb400);
        // Past the half range, in both directions.
        assert_eq!(f32_to_half(1.0e6), 0x7c00);
        assert_eq!(f32_to_half(-1.0e6), 0xfc00);
        // Below the smallest subnormal: flushes to a signed zero, not to a wrong tiny value.
        assert_eq!(f32_to_half(1.0e-12), 0x0000);
        assert_eq!(f32_to_half(-1.0e-12), 0x8000);
        // Round to nearest, ties to even, on the first bit the half cannot hold.
        assert_eq!(half_to_f32(f32_to_half(0.3)), half_to_f32(0x34cd));
    }

    /// Anything outside the narrow supported shape must NAME what it found rather
    /// than decode part of an image.
    #[test]
    fn png_decode_rejects_what_it_cannot_read() {
        assert!(
            png_to_rgba(b"not a png at all")
                .unwrap_err()
                .contains("signature")
        );
        let mut png = rgba_to_png(2, 2, &[0u8; 16]);
        // Flip the colour type to greyscale (0) in IHDR: byte 8+8+4+4+1 = 25.
        png[25] = 0;
        let err = png_to_rgba(&png).unwrap_err();
        assert!(
            err.contains("color=0"),
            "error should name the field: {err}"
        );
    }
}

#[cfg(test)]
mod declared_levels_tests {
    use super::*;

    /// **THE RENDERER READS THE DECLARATION, NOT THE SNAPSHOT.** A texture whose snapshot
    /// came up short still declares the guest's mip count to the builder, and two bindings
    /// of one image differing only in that declaration do not share a decode-cache entry:
    /// the second would inherit the first binding's chain decision.
    #[test]
    fn the_builder_carries_declared_levels_not_snapshotted_ones() {
        let mut t = BoundTexture {
            pixels_id: crate::capture::next_pixels_id(),
            unit: 0,
            base_format: 0x0c,
            swizzle: 0,
            tex_type: 3,
            width: 16,
            height: 16,
            stride: 64,
            faces: 1,
            face_bytes: 16 * 16 * 4,
            levels: 1,
            declared_levels: 5,
            data_addr: 0x1000,
            pixels: Arc::from(vec![7u8; 16 * 16 * 4]),
            u_addr_mode: 0,
            v_addr_mode: 0,
            lod_bias: 0,
            lod_min: 0,
            min_filter: 1,
            mag_filter: 1,
            mip_filter: 1,
            gamma: 0,
            yuv_profile: 0,
        };
        let mut builder = RenderSceneBuilder::new();
        let mut work = BuildWork::default();
        let g = builder.texture(&t, &mut work);
        assert_eq!(g.levels, 5, "the guest's declaration reaches the renderer");
        assert_eq!(
            g.raw.as_ref().map(|r| r.levels),
            Some(5),
            "and the GPU expansion builds the chain it declares"
        );
        t.declared_levels = 1;
        let g = builder.texture(&t, &mut work);
        assert_eq!(
            g.levels, 1,
            "a one-level binding of the same image stays one level"
        );
        assert_eq!(g.raw.as_ref().map(|r| r.levels), Some(1));
    }
    /// Guest levels decode as authored, level for
    /// level, and the GPU expansion plan names every
    /// one as a source level instead of generating.
    #[test]
    fn guest_levels_decode_as_authored() {
        // 8x8 linear U8U8U8U8, four declared levels,
        // each a solid colour the box filter of level 0
        // (red) could never produce below it.
        let colours = [
            [255, 0, 0, 255],
            [0, 255, 0, 255],
            [0, 0, 255, 255],
            [255, 255, 0, 255],
        ];
        let mut pixels = vec![0u8; 256 + 128 + 64 + 32];
        let mut at = 0usize;
        for (level, colour) in colours.iter().enumerate() {
            let (w, h) = (8 >> level, 8 >> level);
            for y in 0..h {
                for x in 0..w {
                    let off = at + y * 32 + x * 4;
                    pixels[off..off + 4].copy_from_slice(colour);
                }
            }
            at += 32 * h;
        }
        let t = BoundTexture {
            pixels_id: crate::capture::next_pixels_id(),
            unit: 0,
            base_format: 0x0c,
            swizzle: 0,
            tex_type: 3,
            width: 8,
            height: 8,
            stride: 32,
            faces: 1,
            face_bytes: pixels.len() as u32,
            levels: 4,
            declared_levels: 4,
            data_addr: 0x2000,
            pixels: Arc::from(pixels),
            u_addr_mode: 0,
            v_addr_mode: 0,
            lod_bias: 0,
            lod_min: 0,
            min_filter: 1,
            mag_filter: 1,
            mip_filter: 1,
            gamma: 0,
            yuv_profile: 0,
        };
        let mut builder = RenderSceneBuilder::new();
        let mut work = BuildWork::default();
        let g = builder.texture(&t, &mut work);
        let mips = g.guest_mips.as_ref().expect("guest chain");
        assert_eq!(mips.levels, 4);
        assert_eq!(mips.bytes, (16 + 4 + 1) * 4);
        assert_eq!(&mips.texels[..64], [0, 255, 0, 255].repeat(16).as_slice());
        assert_eq!(&mips.texels[64..80], [0, 0, 255, 255].repeat(4).as_slice());
        assert_eq!(&mips.texels[80..84], &[255, 255, 0, 255]);
        assert_eq!(
            g.raw.as_ref().map(|r| r.src_levels.len()),
            Some(4),
            "the expansion decodes the guest levels"
        );
    }

    /// `VITARS_GXP_MIPS_GUEST_LEVELS=0` restores the
    /// generated chain: level 0 alone is decoded from
    /// the guest and the full chain is built from it,
    /// whatever the guest declared or snapshotted.
    #[test]
    fn guest_levels_knob_off_generates_the_chain() {
        // 16x16 declares three levels; the full chain is five.
        assert_eq!(expanded_levels_rule(3, 16, 16, true), 3);
        assert_eq!(expanded_levels_rule(3, 16, 16, false), 5);
        assert_eq!(expanded_levels_rule(1, 16, 16, true), 1);
        assert_eq!(expanded_levels_rule(1, 16, 16, false), 5);
        assert_eq!(transcoded_levels_rule(3, 16, 16, true), 3);
        assert_eq!(transcoded_levels_rule(3, 16, 16, false), 5);
        assert_eq!(guest_src_levels_rule(3, 3, true), 3);
        assert_eq!(guest_src_levels_rule(3, 5, false), 1);
        assert_eq!(guest_src_levels_rule(1, 3, true), 1);
    }
}
