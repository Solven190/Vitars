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
        direct: &vitars_platform::fasthash::FxHashMap<DirectBindKey, &SampleBind>,
        anisotropy: u32,
        depth_format: vk::Format,
        render_pass: vk::RenderPass,
        uniform_align: usize,
        limits: &vk::PhysicalDeviceLimits,
        planned: &mut PlannedScene,
        dedup: &mut TextureDedup,
        drawn: &DrawnRects,
        state_scene: DrawStateScene,
        state_scene_hash: u64,
        draw_state: &mut DrawStateCache,
        window_fills: &WindowFills,
    ) -> PlanResult<Option<PlannedDraw>> {
        let Some(gxp) = draw.gxp.as_ref() else {
            return refuse(IneligibleReason::DrawWithoutGxp);
        };
        if draw_gate(draw, gxp)?.is_none() {
            return Ok(None);
        }
        let PlannedDrawState {
        state_id,
        linked,
        guest_attrs,
        packed,
        layout_key,
        layout_hash,
        pipeline,
        pair_key,
        viewport,
        stencil_refs,
        viewport_enabled,
        needs_dest,
        depth_head,
        packed_stride,
        } = self.draw_state_for(
            device,
            scene,
            draw,
            gxp,
            depth_format,
            render_pass,
            limits,
            planned,
            state_scene,
            state_scene_hash,
            draw_state,
        )?;
        let mem_specs = [
            &linked.vertex_bindings.mem_windows,
            &linked.fragment_bindings.mem_windows,
        ];
        let (vertex_buffer, vertex_offset, vertex_count) = self.plan_draw_vertices(
            device,
            gxp,
            guest_attrs,
            packed,
            layout_key,
            layout_hash,
            packed_stride,
            limits,
            planned,
        )?;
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
        // The list refills a pooled allocation a submitted
        // scene handed back cleared;
        // only a scene the pools cannot cover allocates.
        let mut uniforms = planned
            .uniform_lists
            .pop()
            .unwrap_or_else(|| Vec::with_capacity(5));
        uniforms.clear();
        uniforms.reserve(5);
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
            // bind it (see `PlannedScene::sa_banks`). One
            // entry probe a stage: a miss places the bank
            // through the entry the probe already opened,
            // never hashing the identity key a second time
            // to insert what the lookup proved absent. The
            // fields stand apart so the arena reserve runs
            // while the entry stands; a refused reserve
            // leaves the map and its accounting untouched,
            // as the lookup-then-insert spelling did.
            let len = (lanes.div_ceil(4) as usize) * 16;
            let key = (Arc::as_ptr(source) as *const u8 as usize, len);
            #[cfg(test)]
            note_sa_probe();
            let offset = {
                let PlannedScene {
                    sa_banks,
                    arena,
                    arena_bytes,
                    sa_dedup_hits,
                    sa_dedup_bytes,
                    ..
                } = planned;
                match sa_banks.entry(key) {
                    std::collections::hash_map::Entry::Occupied(entry)
                        if Arc::ptr_eq(&entry.get().0, source) =>
                    {
                        *sa_dedup_hits += 1;
                        *sa_dedup_bytes += len as u64;
                        entry.get().1
                    }
                    entry => {
                        let before = arena.len() as u64;
                        let offset = arena_reserve(arena, len, uniform_align)?;
                        arena_bytes.pad += offset - before;
                        arena_bytes.add(ArenaFamily::Sa, len as u64);
                        let take = source.len().min(len);
                        arena[offset as usize..offset as usize + take]
                            .copy_from_slice(&source[..take]);
                        match entry {
                            std::collections::hash_map::Entry::Occupied(mut entry) => {
                                *entry.get_mut() = (source.clone(), offset);
                            }
                            std::collections::hash_map::Entry::Vacant(entry) => {
                                entry.insert((source.clone(), offset));
                            }
                        }
                        offset
                    }
                }
            };
            uniforms.push(Binding {
                set,
                binding: 0,
                offset,
                range: len as u64,
                ty: vk::DescriptorType::UNIFORM_BUFFER,
            });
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
            let per_draw = vitars_shader::module::mem_window_per_draw(spec);
            let extents = per_draw.then(|| {
                let addrs: Vec<u32> = captured.iter().map(|(addr, _)| *addr).collect();
                vitars_shader::reach::per_draw_extents(
                    &gxp.fprog,
                    spec,
                    &gxp.frag_sa,
                    &addrs,
                    (planned.width, planned.height),
                )
            });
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
            // A fixed-size block already placed binds
            // before the align8 scan and the plan's lists:
            // its length is the spec's bind bytes exact,
            // the length the plan spells, so a hit needs
            // neither list. A per-draw block's length
            // rides the align8 padding, so it probes
            // through the entry after planning, as a
            // fixed miss does - one entry a placement,
            // never get, entry and get_mut apart.
            let hash = window_block_hash(spec, captured, extents.as_deref(), align);
            let fixed_len = (!per_draw && spec.len() == captured.len())
                .then(|| vitars_shader::module::mem_window_bind_bytes(spec))
                .filter(|len| *len <= max_bytes);
            let placed = fixed_len.and_then(|len| {
                #[cfg(test)]
                note_window_probe();
                planned.window_blocks.get(&hash).and_then(|bucket| {
                    bucket
                        .iter()
                        .find(|held| held.matches(spec, captured, extents.as_deref(), align))
                        .map(|held| (held.offset, len))
                })
            });
            let (offset, range, fresh_plan) = match placed {
                Some((offset, len)) => {
                    planned.window_dedup_hits += 1;
                    planned.window_dedup_bytes += len;
                    (offset, len, None)
                }
                None => {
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
                    let range = window_plan.len as u64;
                    // The fields stand apart so the arena
                    // reserve and pack run while the entry
                    // stands; a refused reserve leaves the
                    // map and its accounting untouched, as
                    // the lookup-then-insert spelling did.
                    let (offset, fresh) = {
                        let PlannedScene {
                            window_blocks,
                            window_buckets,
                            arena,
                            arena_bytes,
                            window_dedup_hits,
                            window_dedup_bytes,
                            ..
                        } = planned;
                        #[cfg(test)]
                        note_window_probe();
                        let entry = window_blocks.entry(hash);
                        let hit = match &entry {
                            std::collections::hash_map::Entry::Occupied(entry) => entry
                                .get()
                                .iter()
                                .find(|held| {
                                    held.matches(spec, captured, extents.as_deref(), align)
                                })
                                .map(|held| held.offset),
                            std::collections::hash_map::Entry::Vacant(_) => None,
                        };
                        match hit {
                            Some(offset) => {
                                *window_dedup_hits += 1;
                                *window_dedup_bytes += range;
                                (offset, false)
                            }
                            None => {
                                let before = arena.len() as u64;
                                let offset = arena_reserve(arena, window_plan.len, align)?;
                                arena_bytes.pad += offset - before;
                                arena_bytes.add(ArenaFamily::Window, range);
                                pack_windows_into(
                                    &window_plan,
                                    spec,
                                    captured,
                                    extents.as_deref(),
                                    &mut arena
                                        [offset as usize..offset as usize + window_plan.len],
                                );
                                let placement = WindowPlacement {
                                    spec: spec.to_vec(),
                                    captured: captured.to_vec(),
                                    extents: extents.clone(),
                                    align,
                                    offset,
                                };
                                match entry {
                                    std::collections::hash_map::Entry::Occupied(mut entry) => {
                                        entry.get_mut().push(placement);
                                    }
                                    std::collections::hash_map::Entry::Vacant(entry) => {
                                        let mut bucket =
                                            window_buckets.pop().unwrap_or_default();
                                        bucket.push(placement);
                                        entry.insert(bucket);
                                    }
                                }
                                (offset, true)
                            }
                        }
                    };
                    (offset, range, fresh.then_some(window_plan))
                }
            };
            if let Some(window_plan) = &fresh_plan {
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
            uniforms.push(Binding {
                set,
                binding: 1,
                offset,
                range,
                ty: if storage {
                    vk::DescriptorType::STORAGE_BUFFER
                } else {
                    vk::DescriptorType::UNIFORM_BUFFER
                },
            });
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
        // shared block patches to one sign exact. The
        // head, pair and verdict are the draw state's
        // own, so a state this scene already probed at
        // this bias tail spells the same key whole and
        // answers from the memo beside the map, never
        // re-hashing the 28 words; a state or tail new
        // to the scene probes the map, which still
        // dedups distinct states spelling one block.
        // The memo stands only while its scan stays
        // cheaper than the probe it replaces: past 64
        // entries a scene probes the map direct.
        let bias_tail: [u32; 16] = words[12..].try_into().expect("bias tail");
        let memoised = state_id != 0 && planned.depth_memo.len() < 64;
        let memo_hit = memoised.then(|| {
            planned
                .depth_memo
                .iter()
                .find(|(id, tail, _)| *id == state_id && *tail == bias_tail)
                .map(|(_, _, offset)| *offset)
        });
        let depth_block_offset = match memo_hit {
            Some(Some(offset)) => {
                planned.depth_dedup_hits += 1;
                planned.depth_dedup_bytes += 28 * 4;
                offset
            }
            _ => {
                let depth_key = DepthBlockKey {
                    words,
                    pair_key,
                    viewport_enabled,
                };
                #[cfg(test)]
                note_depth_probe();
                let offset = match planned.depth_blocks.get(&depth_key) {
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
                                    for (chunk, word) in
                                        dst.chunks_exact_mut(4).zip(words)
                                    {
                                        chunk.copy_from_slice(&word.to_le_bytes());
                                    }
                                },
                            )?
                        };
                        planned.depth_blocks.insert(depth_key, offset);
                        offset
                    }
                };
                if memoised {
                    planned.depth_memo.push((state_id, bias_tail, offset));
                }
                offset
            }
        };
        uniforms.push(Binding {
            set: 3,
            binding: 0,
            offset: depth_block_offset,
            range: 28 * 4,
            ty: vk::DescriptorType::UNIFORM_BUFFER,
        });

        // Textures, in linked sampler order: fragment pairs
        // first, vertex pairs after them in set 2, as the
        // linked module declares. A unit the capture left
        // unbound - its descriptor named unreadable guest
        // memory - binds the 1x1 zero texel the null-texture
        // substitute spells, replicated over a cube unit's
        // faces, instead of refusing the scene whole.
        let fragment_samplers = &linked.fragment_bindings.samplers;
        // The texture and refill lists refill pooled
        // allocations as the uniforms list above does;
        // a draw binding no sampler spends no pooled
        // list and allocates none.
        let sampler_count = fragment_samplers.len() + linked.vertex_bindings.samplers.len();
        let mut textures = if sampler_count == 0 {
            Vec::new()
        } else {
            let mut textures = planned.texture_lists.pop().unwrap_or_default();
            textures.clear();
            textures.reserve(sampler_count);
            textures
        };
        let mut self_refills: Vec<usize> = planned.refill_lists.pop().unwrap_or_default();
        self_refills.clear();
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
                            .get(&DirectBindKey {
                                draw: draw_index,
                                vertex: stage == 1,
                                unit: *unit as u32,
                            })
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
                let sampler = self.sampler(device, key, &mut planned.sampler_memo)?;
                textures.push(PlannedTextureBind {
                    binding: base + i as u32 * 2,
                    texture,
                    sampler,
                });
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
