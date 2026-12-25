//! Planning one draw's vertices: the packed layout
//! priced against the device, then identity first -
//! a cache hit binds resident or copies once into
//! the arena, a second sighting builds and inserts,
//! and a first sighting repacks straight into its
//! arena reservation.

use super::*;

impl GxmSceneRenderer {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn plan_draw_vertices(
        &mut self,
        device: &Device,
        gxp: &GxpRecompile,
        mut guest_attrs: Vec<GuestAttr>,
        mut packed: Vec<PackedAttr>,
        layout_key: LayoutKey,
        packed_stride: u32,
        limits: &vk::PhysicalDeviceLimits,
        planned: &mut PlannedScene,
    ) -> PlanResult<(Option<vk::Buffer>, u64, usize)> {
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
        Ok((vertex_buffer, vertex_offset, vertex_count))
    }
}
