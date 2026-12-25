//! Planning one draw of a scene: its pipeline, textures,
//! geometry and bindings, before any Vulkan object for the
//! draw is created.

use super::*;

impl GxmSceneRenderer {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn plan_draw(
        &mut self,
        device: &Device,
        scene: &RenderScene,
        target: &RttTarget,
        draw: &GxmDraw,
        draw_index: usize,
        direct: &HashMap<(usize, bool, u32), &SampleBind>,
        anisotropy: u32,
        depth_format: vk::Format,
        render_pass: vk::RenderPass,
        uniform_align: usize,
        limits: &vk::PhysicalDeviceLimits,
        planned: &mut PlannedScene,
        dedup: &mut TextureDedup,
        drawn: &DrawnRects,
        state_scene: DrawStateScene,
        draw_state: &mut DrawStateCache,
        window_fills: &WindowFills,
    ) -> PlanResult<Option<PlannedDraw>> {
        let Some(gxp) = draw.gxp.as_ref() else {
            return refuse(IneligibleReason::DrawWithoutGxp);
        };
        if !matches!(
            gxp.primitive,
            0x0000_0000 | 0x0400_0000 | 0x0800_0000 | 0x0C00_0000 | 0x1000_0000 | 0x1400_0000
        ) {
            return refuse_detail(
                IneligibleReason::Primitive,
                format!("primitive {:#x}", gxp.primitive),
            );
        }
        // A draw assembling no whole primitive rasterises,
        // samples and stores nothing, whatever its state:
        // skip it before every gate below can refuse it.
        if whole_index_count(draw) == Some(0) {
            return Ok(None);
        }
        if !gxp.frag_store_windows.is_empty() {
            // The linked spec resolves from the fragment
            // blob alone, as the capture resolved it, so
            // the refusal names both counts and the values
            // a mirror would validate without linking first
            // and changing which family refuses. No mirror
            // exists on this path yet; every class refuses.
            let linked = vitars_shader::store_windows_for_fragment_blob(&gxp.fprog);
            let (key, detail) = store_window_detail(&gxp.frag_store_windows, &linked);
            return refuse_detail_keyed(IneligibleReason::StoreWindow, key, || detail);
        }
        // The draw-state cache: a state this scene has
        // already planned answers whole - pipeline,
        // linked module, attribute lists, viewport,
        // scissor and depth head - and only the per-draw
        // geometry, uniforms, windows and textures plan
        // again. The key is every field the miss below
        // reads through pipeline selection; see
        // `DrawStateKey`. The dual-source verdict rides
        // the entry, proved false by a fragment with no
        // plan and read from the gate bytes otherwise.
        let mut dual_source = None;
        let mut hit = None;
        for &candidate in draw_state.candidates(DrawStateKey::hash_of(draw, gxp, state_scene)) {
            let entry = &draw_state.entries[candidate];
            if !entry.key.matches(draw, gxp, state_scene) {
                continue;
            }
            let dual = if entry.dual_possible {
                *dual_source.get_or_insert_with(|| draw_dual_source(gxp))
            } else {
                false
            };
            if dual == entry.dual_source {
                dual_source = Some(dual);
                hit = Some(candidate);
                break;
            }
        }
        let PlannedDrawState {
            linked,
            mut guest_attrs,
            mut packed,
            layout_key,
            pipeline,
            pair_key,
            viewport,
            stencil_refs,
            viewport_enabled,
            needs_dest,
            depth_head,
            packed_stride,
        } = if let Some(candidate) = hit {
            self.state.draw_state_hits += 1;
            let entry = &draw_state.entries[candidate];
            // The pipeline hit the selection would have
            // counted, and its eviction tick, exactly as
            // `pipeline` counts a hit.
            self.state.cache_tick += 1;
            self.state.pipelines[entry.state.pipeline].last_used = self.state.cache_tick;
            self.state.pipe_stats.hits += 1;
            let mut guest_attrs = std::mem::take(&mut self.state.spares.guest_attrs);
            guest_attrs.extend_from_slice(&entry.state.guest_attrs);
            let mut packed = std::mem::take(&mut self.state.spares.packed);
            packed.extend_from_slice(&entry.state.packed);
            let mut layout_key = std::mem::take(&mut self.state.spares.layout_key);
            layout_key.extend_from_slice(&entry.state.layout_key);
            PlannedDrawState {
                linked: entry.state.linked.clone(),
                guest_attrs,
                packed,
                layout_key,
                pipeline: entry.state.pipeline,
                pair_key: entry.state.pair_key,
                viewport: entry.state.viewport,
                stencil_refs: entry.state.stencil_refs,
                viewport_enabled: entry.state.viewport_enabled,
                needs_dest: entry.state.needs_dest,
                depth_head: entry.state.depth_head,
                packed_stride: entry.state.packed_stride,
            }
        } else {
            self.state.draw_state_misses += 1;
            self.plan_draw_state(
                device,
                scene,
                draw,
                gxp,
                depth_format,
                render_pass,
                limits,
                planned,
                state_scene,
                DrawStateKey::of(draw, gxp, state_scene),
                dual_source,
                draw_state,
            )?
        };
        let mem_specs = [
            &linked.vertex_bindings.mem_windows,
            &linked.fragment_bindings.mem_windows,
        ];
        // Vertices, packed native where exact.
        let guest_stride = gxp.vertex_stride as usize;
        if guest_stride == 0 {
            return refuse(IneligibleReason::Attribute);
        }
        let vertex_count = gxp.vertices.len() / guest_stride;
        // Arena placements align to the row stride, so
        // recording binds the arena base and spells the
        // placement as a whole-row `vertexOffset` instead
        // of rebinding per draw; the pad is under one row.
        if packed_stride > limits.max_vertex_input_binding_stride
            || packed
                .iter()
                .any(|attr| attr.offset > limits.max_vertex_input_attribute_offset)
        {
            return refuse(IneligibleReason::ResourceLimit);
        }
        let packed_len = vertex_count
            .checked_mul(packed_stride as usize)
            .filter(|len| *len <= u32::MAX as usize)
            .ok_or_else(|| refuse_err(IneligibleReason::ResourceLimit))?;
        // Identity first: a cache hit binds resident or
        // copies once into the arena, a second sighting
        // builds and inserts, and a first sighting - the
        // dynamic geometry a title streams - repacks
        // straight into its arena reservation, with the
        // zero vertex a clamped index fetches reserved
        // after it. No temporary, owned blob or cache
        // insert stands between a dynamic mesh and the
        // arena, and it evicts no static entry.
        let geometry_started = std::time::Instant::now();
        let probe = self.state.vertices.probe_packed(
            device,
            &gxp.vertices,
            gxp.vertex_stride,
            packed_stride as usize,
            layout_key,
        );
        let (vertex_buffer, vertex_offset, layout_key) = match probe {
            PackedProbe::Hit {
                packed,
                buffer,
                layout,
            } => {
                // Resident geometry binds its own buffer
                // at zero; the rest lands in the arena
                // once per scene however many draws name
                // the same blob.
                let offset = if buffer.is_some() {
                    0
                } else if let Some((_, offset)) =
                    planned.geometry.get(&(packed.as_ptr() as usize, packed.len()))
                {
                    *offset
                } else {
                    // SAFETY: the copy writes every
                    // reserved byte and reads none of it.
                    let offset = unsafe {
                        planned.arena_reserve_filled(
                            ArenaFamily::Geometry,
                            packed.len(),
                            packed_stride as usize,
                            |dst| dst.copy_from_slice(&packed),
                        )?
                    };
                    planned.arena_append_zero(ArenaFamily::Geometry, packed_stride as usize);
                    planned.geometry.insert(
                        (packed.as_ptr() as usize, packed.len()),
                        (packed.clone(), offset),
                    );
                    offset
                };
                (buffer, offset, layout)
            }
            PackedProbe::Miss { layout } => {
                let dynamic_key =
                    RepackKey::new(&gxp.vertices, gxp.vertex_stride, layout.clone());
                if let Some((_, offset)) = planned.dynamic_packed.get(&dynamic_key) {
                    // Redrawn in this scene: the arena
                    // copy already stands, and the repeat
                    // is not the second sighting.
                    let offset = *offset;
                    let mut layout = layout;
                    layout.clear();
                    (None, offset, layout)
                } else if packed_len <= VERTEX_CACHE_CAP
                    && self.state.vertices.note_packed_sighting(
                        &gxp.vertices,
                        gxp.vertex_stride,
                        &layout,
                    )
                {
                    // The second sighting proves the blob
                    // static enough to hold: build it once
                    // and insert, for the next hit to
                    // promote resident.
                    let mut built: Vec<u8> = Vec::new();
                    // SAFETY: the repack writes every
                    // packed byte - a lane a component, the
                    // fill whole where nothing is bound -
                    // and reads none of the reservation.
                    unsafe {
                        arena_reserve_filled(&mut built, packed_len, 1, |dst| {
                            repack_vertices_into(
                                dst,
                                &gxp.vertices,
                                guest_stride,
                                &guest_attrs,
                                &packed,
                                packed_stride,
                            )
                        })
                        .expect("packed length priced by the arena budget");
                    }
                    let (packed, layout) = self.state.vertices.insert_packed(
                        &gxp.vertices,
                        gxp.vertex_stride,
                        layout,
                        built,
                    );
                    // SAFETY: the copy writes every
                    // reserved byte and reads none of it.
                    let offset = unsafe {
                        planned.arena_reserve_filled(
                            ArenaFamily::Geometry,
                            packed.len(),
                            packed_stride as usize,
                            |dst| dst.copy_from_slice(&packed),
                        )?
                    };
                    planned.arena_append_zero(ArenaFamily::Geometry, packed_stride as usize);
                    planned.geometry.insert(
                        (packed.as_ptr() as usize, packed.len()),
                        (packed.clone(), offset),
                    );
                    (None, offset, layout)
                } else {
                    // The zero vertex's tail priced with
                    // the packed bytes, as the one zeroed
                    // reservation priced them: past the
                    // planning budget the scene refuses
                    // whole, tail included.
                    if planned
                        .arena
                        .len()
                        .next_multiple_of(packed_stride as usize)
                        + packed_len
                        + packed_stride as usize
                        > 512 * 1024 * 1024
                    {
                        return refuse(IneligibleReason::ResourceLimit);
                    }
                    // SAFETY: as the second sighting's
                    // build, the repack writes every
                    // packed byte whole; the zero vertex a
                    // clamped index fetches appends after
                    // it, zeroed as before.
                    let offset = unsafe {
                        planned.arena_reserve_filled(
                            ArenaFamily::Geometry,
                            packed_len,
                            packed_stride as usize,
                            |dst| {
                                repack_vertices_into(
                                    dst,
                                    &gxp.vertices,
                                    guest_stride,
                                    &guest_attrs,
                                    &packed,
                                    packed_stride,
                                )
                            },
                        )?
                    };
                    planned.arena_append_zero(ArenaFamily::Geometry, packed_stride as usize);
                    planned
                        .dynamic_packed
                        .insert(dynamic_key, (gxp.vertices.clone(), offset));
                    let mut layout = layout;
                    layout.clear();
                    (None, offset, layout)
                }
            }
        };
        self.state.plan_split.geometry += geometry_started.elapsed();
        // The layout list comes back cleared where the
        // cache did not keep it; the guest list is spent.
        if layout_key.capacity() >= self.state.spares.layout_key.capacity() {
            self.state.spares.layout_key = layout_key;
        }
        guest_attrs.clear();
        if guest_attrs.capacity() >= self.state.spares.guest_attrs.capacity() {
            self.state.spares.guest_attrs = guest_attrs;
        }
        packed.clear();
        if packed.capacity() >= self.state.spares.packed.capacity() {
            self.state.spares.packed = packed;
        }

        // Indices: whole primitives, exact bytes, every index in
        // range (robust buffer access is not enabled on this
        // device). A trailing partial primitive assembles
        // nothing on hardware; draw the whole primitives and
        // ignore it. A draw with no whole primitive skipped
        // above, before any gate could refuse it.
        let index_count = whole_index_count(draw).expect("known primitive gated above");
        debug_assert!(index_count > 0);
        let index_bytes = if gxp.index_u32 { 4 } else { 2 };
        if gxp.indices.len() != gxp.index_count as usize * index_bytes {
            return refuse(IneligibleReason::Index);
        }
        // An index past the captured stream fetches zero
        // attributes under robust access on the wgpu chain;
        // clamp it to an appended zero vertex for the same
        // fetch instead of refusing the scene whole.
        // Identity first, as the vertices: a hit binds
        // resident or copies once, a second sighting
        // builds and inserts, and a first sighting
        // clamps straight into its arena reservation.
        let geometry_started = std::time::Instant::now();
        let probe = self.state.vertices.probe_clamped(
            device,
            &gxp.indices,
            gxp.index_u32,
            vertex_count,
        );
        let (index_buffer, index_offset, clamped) = match probe {
            ClampedProbe::Hit {
                clamped: indices,
                any_clamped,
                buffer,
            } => {
                // The zero vertex a clamped index fetches
                // already follows the packed vertices, in
                // the resident upload's tail or the arena
                // append alike.
                let offset = if buffer.is_some() {
                    0
                } else if let Some((_, offset)) =
                    planned.geometry.get(&(indices.as_ptr() as usize, indices.len()))
                {
                    *offset
                } else {
                    // SAFETY: the copy writes every
                    // reserved byte and reads none of it.
                    let offset = unsafe {
                        planned.arena_reserve_filled(
                            ArenaFamily::Geometry,
                            indices.len(),
                            4,
                            |dst| dst.copy_from_slice(&indices),
                        )?
                    };
                    planned.geometry.insert(
                        (indices.as_ptr() as usize, indices.len()),
                        (indices.clone(), offset),
                    );
                    offset
                };
                (buffer, offset, any_clamped)
            }
            ClampedProbe::Miss => {
                let dynamic_key =
                    ClampKey::new(&gxp.indices, gxp.index_u32, vertex_count);
                if let Some((_, offset, any_clamped)) =
                    planned.dynamic_clamped.get(&dynamic_key)
                {
                    (None, *offset, *any_clamped)
                } else if gxp.indices.len() <= VERTEX_CACHE_CAP
                    && self.state.vertices.note_clamped_sighting(
                        &gxp.indices,
                        gxp.index_u32,
                        vertex_count,
                    )
                {
                    let mut built: Vec<u8> = Vec::new();
                    let mut any_clamped = false;
                    // SAFETY: the clamp writes every
                    // index byte whole from the guest
                    // bytes and reads none of the
                    // reservation.
                    unsafe {
                        arena_reserve_filled(&mut built, gxp.indices.len(), 1, |dst| {
                            any_clamped =
                                clamp_indices_into(dst, &gxp.indices, gxp.index_u32, vertex_count)
                        })
                        .expect("index length priced by the arena budget");
                    }
                    let indices = self.state.vertices.insert_clamped(
                        &gxp.indices,
                        gxp.index_u32,
                        vertex_count,
                        built,
                        any_clamped,
                    );
                    // SAFETY: the copy writes every
                    // reserved byte and reads none of it.
                    let offset = unsafe {
                        planned.arena_reserve_filled(
                            ArenaFamily::Geometry,
                            indices.len(),
                            4,
                            |dst| dst.copy_from_slice(&indices),
                        )?
                    };
                    planned.geometry.insert(
                        (indices.as_ptr() as usize, indices.len()),
                        (indices.clone(), offset),
                    );
                    (None, offset, any_clamped)
                } else {
                    let mut any_clamped = false;
                    // SAFETY: as the second sighting's
                    // build, the clamp writes every index
                    // byte whole.
                    let offset = unsafe {
                        planned.arena_reserve_filled(
                            ArenaFamily::Geometry,
                            gxp.indices.len(),
                            4,
                            |dst| {
                                any_clamped = clamp_indices_into(
                                    dst,
                                    &gxp.indices,
                                    gxp.index_u32,
                                    vertex_count,
                                )
                            },
                        )?
                    };
                    planned.dynamic_clamped.insert(
                        dynamic_key,
                        (gxp.indices.clone(), offset, any_clamped),
                    );
                    (None, offset, any_clamped)
                }
            }
        };
        self.state.plan_split.geometry += geometry_started.elapsed();
        if clamped && !gxp.index_u32 && vertex_count > u16::MAX as usize {
            return refuse(IneligibleReason::Index);
        }

        // Uniforms: vertex SA, fragment SA, each stage's
        // memory window at binding 1, then the depth block.
        let mut uniforms = Vec::with_capacity(5);
        for (set, lanes, source) in [
            (0, linked.vertex_bindings.sa_lane_count, &gxp.vert_sa),
            (1, linked.fragment_bindings.sa_lane_count, &gxp.frag_sa),
        ] {
            if lanes == 0 {
                continue;
            }
            if (lanes.div_ceil(4) as u64) * 16 > limits.max_uniform_buffer_range as u64 {
                return refuse(IneligibleReason::ResourceLimit);
            }
            // The guest's bank, zero-padded or truncated
            // to the declared lane extent, in place - once
            // per allocation this scene, however many draws
            // bind it (see `PlannedScene::sa_banks`).
            let len = (lanes.div_ceil(4) as usize) * 16;
            let key = (Arc::as_ptr(source) as *const u8 as usize, len);
            let offset = match planned.sa_banks.get(&key) {
                Some((held, offset)) if Arc::ptr_eq(held, source) => {
                    planned.sa_dedup_hits += 1;
                    planned.sa_dedup_bytes += len as u64;
                    *offset
                }
                _ => {
                    let offset = planned.arena_reserve(ArenaFamily::Sa, len, uniform_align)?;
                    let take = source.len().min(len);
                    planned.arena[offset as usize..offset as usize + take]
                        .copy_from_slice(&source[..take]);
                    planned.sa_banks.insert(key, (source.clone(), offset));
                    offset
                }
            };
            uniforms.push((set, 0, offset, len as u64,
                vk::DescriptorType::UNIFORM_BUFFER,
            ));
        }
        for (set, spec, captured) in [
            (0u32, mem_specs[0], &gxp.mem_windows),
            (1, mem_specs[1], &gxp.frag_mem_windows),
        ] {
            if spec.is_empty() {
                continue;
            }
            // A window over this scene's own colour or depth
            // surface reads pixels the GPU holds, not the
            // captured guest bytes; no fill can supply a pass
            // still in flight, so it refuses whole. The
            // planes price at their guest format and stride,
            // as every claim judgement prices them: beside
            // a D16 plane the window reads guest bytes.
            for window in captured {
                let overlaps = window_overlaps(window, target.data_addr, target_bytes(target))
                    || depth_plane_ranges_or_sample(scene)
                        .into_iter()
                        .any(|(addr, bytes)| window_overlaps(window, addr, bytes));
                if overlaps {
                    return refuse_detail(
                        IneligibleReason::MemoryWindow,
                        format!(
                            "stage {set} window {:#x}+{} overlaps own target {:#x} depth {:#x} stencil {:#x}",
                            window.0,
                            window.1.len(),
                            target.data_addr,
                            scene.depth_addr,
                            scene.stencil_addr
                        ),
                    );
                }
            }
            let storage = vitars_shader::module::mem_window_storage(spec);
            if storage
                && (limits.max_per_stage_descriptor_storage_buffers < 1
                    || limits.max_descriptor_set_storage_buffers < 1)
            {
                return refuse_detail(
                    IneligibleReason::ResourceLimit,
                    format!(
                        "stage {set} storage window, device storage descriptors per-stage {} set {}",
                        limits.max_per_stage_descriptor_storage_buffers,
                        limits.max_descriptor_set_storage_buffers
                    ),
                );
            }
            let max_bytes = if storage {
                limits.max_storage_buffer_range as u64
            } else {
                limits.max_uniform_buffer_range as u64
            };
            // A per-draw fragment set is sized from this
            // draw's own inputs, as on the wgpu chain.
            let extents = vitars_shader::module::mem_window_per_draw(spec).then(|| {
                let addrs: Vec<u32> = captured.iter().map(|(addr, _)| *addr).collect();
                vitars_shader::reach::per_draw_extents(
                    &gxp.fprog,
                    spec,
                    &gxp.frag_sa,
                    &addrs,
                    (planned.width, planned.height),
                )
            });
            let align8: Vec<bool> = captured
                .iter()
                .map(|window| {
                    window_fills.iter().any(|fill| {
                        Arc::ptr_eq(&fill.captured, &window.1)
                            && fill.addr == window.0
                            && fill.copies.iter().any(|copy| copy.texel_bytes == 8)
                    })
                })
                .collect();
            let Some(window_plan) =
                plan_windows(spec, captured, extents.as_deref(), max_bytes, &align8)
            else {
                return refuse_detail(
                    IneligibleReason::MemoryWindow,
                    format!(
                        "stage {set} {} window(s) declared {:?} bytes storage {storage} past {max_bytes}-byte binding range",
                        spec.len(),
                        spec.iter().map(|w| w.bytes).collect::<Vec<_>>()
                    ),
                );
            };
            debug_assert_eq!(window_plan.storage, storage);
            let align = if storage {
                uniform_align.max(limits.min_storage_buffer_offset_alignment as usize)
            } else {
                uniform_align
            };
            // Pack straight into the arena reservation: no
            // intermediate block allocated and copied again.
            // A block this scene already placed for the
            // same captured allocations under the same
            // spec binds its offset instead, as an SA bank
            // does; identity is the proof, never content.
            let hash = window_block_hash(spec, captured, extents.as_deref(), align);
            let placed = planned.window_blocks.get(&hash).and_then(|bucket| {
                bucket
                    .iter()
                    .find(|held| held.matches(spec, captured, extents.as_deref(), align))
                    .map(|held| held.offset)
            });
            let (offset, fresh) = match placed {
                Some(offset) => {
                    planned.window_dedup_hits += 1;
                    planned.window_dedup_bytes += window_plan.len as u64;
                    (offset, false)
                }
                None => {
                    let offset =
                        planned.arena_reserve(ArenaFamily::Window, window_plan.len, align)?;
                    pack_windows_into(
                        &window_plan,
                        spec,
                        captured,
                        extents.as_deref(),
                        &mut planned.arena[offset as usize..offset as usize + window_plan.len],
                    );
                    if let std::collections::hash_map::Entry::Vacant(entry) =
                        planned.window_blocks.entry(hash)
                    {
                        let bucket = planned.window_buckets.pop().unwrap_or_default();
                        entry.insert(bucket);
                    }
                    planned
                        .window_blocks
                        .get_mut(&hash)
                        .expect("bucket inserted")
                        .push(WindowPlacement {
                            spec: spec.to_vec(),
                            captured: captured.to_vec(),
                            extents: extents.clone(),
                            align,
                            offset,
                        });
                    (offset, true)
                }
            };
            if fresh {
                // The copies land after the host bytes they
                // overwrite, in the consuming scene's
                // command buffer: a deduped block fills
                // once, a second spelling of one captured
                // window fills its own. A destination no
                // copy can align refuses the scene whole,
                // the verdict substitution already promised
                // this window.
                for (window, &(data, packed)) in
                    captured.iter().zip(window_plan.data.iter())
                {
                    let Some(fill) = window_fills.iter().find(|fill| {
                        Arc::ptr_eq(&fill.captured, &window.1) && fill.addr == window.0
                    }) else {
                        continue;
                    };
                    for copy in &fill.copies {
                        // Only the bytes packing landed are
                        // readable in this block: a capture
                        // longer than its declared or
                        // per-draw window clips here, as the
                        // CPU fill's longer write clipped at
                        // packing.
                        let texel = u64::from(copy.texel_bytes);
                        let row_bytes = u64::from(copy.width) * texel;
                        let pitch_bytes = u64::from(copy.row_pitch_px) * texel;
                        for row in 0..copy.rows {
                            let start = copy.dst + u64::from(row) * pitch_bytes;
                            let end = (start + row_bytes).min(packed);
                            if start >= end {
                                continue;
                            }
                            if (end - start) % texel != 0 {
                                return refuse(IneligibleReason::MemoryWindow);
                            }
                            let dst = offset + data + start;
                            if dst % texel != 0 {
                                return refuse(IneligibleReason::MemoryWindow);
                            }
                            let planned_fill = PlannedWindowFill {
                                source: copy.source,
                                x: copy.x,
                                y: copy.y + row,
                                width: ((end - start) / texel) as u32,
                                rows: 1,
                                dst,
                                row_pitch_px: copy.row_pitch_px,
                                texel_bytes: copy.texel_bytes,
                            };
                            let held = planned.window_fills.iter().any(|held| {
                                held.source.image == planned_fill.source.image
                                    && held.x == planned_fill.x
                                    && held.y == planned_fill.y
                                    && held.width == planned_fill.width
                                    && held.dst == planned_fill.dst
                            });
                            if !held {
                                planned.window_fills.push(planned_fill);
                            }
                        }
                    }
                }
            }
            uniforms.push((
                set,
                1,
                offset,
                window_plan.len as u64,
                if storage {
                    vk::DescriptorType::STORAGE_BUFFER
                } else {
                    vk::DescriptorType::UNIFORM_BUFFER
                },
            ));
        }
        // The depth block's head is the draw state's,
        // cached with it; the texture biases are this
        // draw's bindings and spell per draw.
        let mut words = [0u32; 28];
        words[..12].copy_from_slice(&depth_head);
        for bound in gxp.textures.iter() {
            if let Some(slot) = words[12..].get_mut(bound.unit as usize) {
                *slot = bound.lod_bias.to_bits();
            }
        }
        // Identical depth blocks bind one placement, as
        // SA banks do; the key carries the pair and
        // viewport verdict the clip patch reads, so a
        // shared block patches to one sign exact.
        let depth_key = DepthBlockKey {
            words,
            pair_key,
            viewport_enabled,
        };
        let depth_block_offset = match planned.depth_blocks.get(&depth_key) {
            Some(offset) => {
                planned.depth_dedup_hits += 1;
                planned.depth_dedup_bytes += 28 * 4;
                *offset
            }
            None => {
                // SAFETY: the twenty-eight words write
                // every reserved byte whole.
                let offset = unsafe {
                    planned.arena_reserve_filled(
                        ArenaFamily::Depth,
                        28 * 4,
                        uniform_align,
                        |dst| {
                            for (chunk, word) in dst.chunks_exact_mut(4).zip(words) {
                                chunk.copy_from_slice(&word.to_le_bytes());
                            }
                        },
                    )?
                };
                planned.depth_blocks.insert(depth_key, offset);
                offset
            }
        };
        uniforms.push((3, 0, depth_block_offset, 28 * 4,
            vk::DescriptorType::UNIFORM_BUFFER));

        // Textures, in linked sampler order: fragment pairs
        // first, vertex pairs after them in set 2, as the
        // linked module declares. A unit the capture left
        // unbound - its descriptor named unreadable guest
        // memory - binds the 1x1 zero texel the null-texture
        // substitute spells, replicated over a cube unit's
        // faces, instead of refusing the scene whole.
        let fragment_samplers = &linked.fragment_bindings.samplers;
        let mut textures =
            Vec::with_capacity(fragment_samplers.len() + linked.vertex_bindings.samplers.len());
        let mut self_refills: Vec<usize> = Vec::new();
        for (stage, units, bound_textures) in [
            (0usize, fragment_samplers, &gxp.textures),
            (1, &linked.vertex_bindings.samplers, &gxp.vertex_textures),
        ] {
            let base = if stage == 0 {
                0
            } else {
                fragment_samplers.len() as u32 * 2
            };
            for (i, binding) in units.iter().enumerate() {
                let (unit, cube_sampler) = (&binding.unit, &(binding.cube && binding.coords >= 3));
                let bound = bound_textures.iter().find(|t| t.unit == *unit);
                let (texture, key) = match bound {
                    Some(bound) => {
                        let direct_colour = direct
                            .get(&(draw_index, stage == 1, *unit as u32))
                            .copied();
                        let texture_started = std::time::Instant::now();
                        let texture = self.plan_texture(
                            device,
                            scene,
                            target,
                            &bound.tex,
                            *cube_sampler,
                            limits,
                            planned,
                            dedup,
                            direct_colour,
                            drawn,
                            draw,
                        );
                        self.state.plan_split.texture += texture_started.elapsed();
                        let texture = texture?;
                        if matches!(
                            planned.textures[texture].colour_sample,
                            Some(ColourSamplePlan::SelfWindow {
                                source: SelfWindowSource::Live,
                                ..
                            })
                        ) && !self_refills.contains(&texture)
                        {
                            self_refills.push(texture);
                        }
                        let key = sampler_key(
                            bound.tex.min_filter_linear,
                            bound.tex.mag_filter_linear,
                            bound.tex.mip_filter,
                            linear_filter_supported(
                                device,
                                planned.textures[texture].format,
                            ),
                            anisotropy,
                            bound.tex.addr_mode_u,
                            bound.tex.addr_mode_v,
                            effective_lod_min(
                                bound.tex.lod_min,
                                planned.textures[texture].levels,
                            ),
                            planned.textures[texture].levels,
                        );
                        (texture, key)
                    }
                    None => {
                        // A linked unit the capture left unbound while
                        // it bound others is a silent black path: name
                        // it once per stage and unit instead of
                        // painting zero, and count every bind in a
                        // counter nothing evicts, so a diagnostic
                        // chain names its dummy total even where
                        // this line fell outside the excerpt.
                        {
                            let total = note_dummy_bind();
                            static LOGGED: std::sync::OnceLock<
                                std::sync::Mutex<std::collections::HashSet<(usize, u8)>>,
                            > = std::sync::OnceLock::new();
                            let first = LOGGED
                                .get_or_init(Default::default)
                                .lock()
                                .map(|mut logged| logged.insert((stage, *unit)))
                                .unwrap_or(false);
                            if first {
                                let captured: Vec<String> =
                                    bound_textures.iter().map(|t| t.unit.to_string()).collect();
                                tracing::info!(
                                    target: "vitars::gxm",
                                    "gxm vulkan: dummy texture bound: stage {stage} linked unit {unit} draw {draw_index} captured units [{}] dummy-total {total}",
                                    captured.join(",")
                                );
                            }
                        }
                        let texture = plan_dummy_texture(planned, *cube_sampler)?;
                        let key = SamplerKey {
                            min_linear: false,
                            mag_linear: false,
                            mip_linear: false,
                            addr_u: 2,
                            addr_v: 2,
                            lod_min: 0,
                            max_lod_bits: 0.0f32.to_bits(),
                            anisotropy: 1,
                        };
                        (texture, key)
                    }
                };
                let sampler = self.sampler(device, key)?;
                textures.push((base + i as u32 * 2, texture, sampler));
        }
        }

        // The viewport and scissor are the draw
        // state's, cached with it; a degenerate
        // rectangle refuses here, where a miss refused,
        // after geometry and textures planned.
        let Some((viewport, scissor)) = viewport else {
            return refuse(IneligibleReason::Viewport);
        };

        Ok(Some(PlannedDraw {
            pipeline,
            vertex_buffer,
            vertex_offset,
            packed_stride,
            index_buffer,
            index_offset,
            index_count,
            index_type: if gxp.index_u32 {
                vk::IndexType::UINT32
            } else {
                vk::IndexType::UINT16
            },
            uniforms,
            textures,
            viewport,
            scissor,
            stencil_refs,
            depth_block_offset,
            pair_key,
            viewport_enabled,
            needs_dest,
            self_refills,
        }))
    }
}
