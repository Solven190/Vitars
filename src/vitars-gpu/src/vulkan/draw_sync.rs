//! Per-draw recording: the state one guest draw
//! binds, synced against what the pass already
//! holds so a run of draws rebinds only what moved.
//! Sixth file of the renderer restructure
//! (`docs/vulkan-restructure.md`, gate 3), landed
//! beside the old renderer under this staging name
//! because `draw.rs` still carries the present quad
//! under the target draw name; at the swap the
//! present quad leaves for `screen.rs` and this
//! file takes the draw name whole. The old renderer
//! records every guest draw through here, so bind
//! order, bind counts and the draw call itself are
//! exactly what they were before the move, spelled
//! once.
//!
//! What stayed in the old tree: planning a draw,
//! the destination-read copy and self-window refill
//! that split the pass around it, and the seed,
//! conversion and expansion records, which bind
//! their own fixed state and are not guest draws.

use ash::vk;

/// A draw's stencil references, front face then back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StencilRefs {
    pub(crate) front: u32,
    pub(crate) back: u32,
}

/// One draw's dynamic offsets, in binding order, with
/// how many of the five slots bind: empty where its
/// layouts are not dynamic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DynamicOffsets {
    pub(crate) values: [u32; 5],
    pub(crate) count: usize,
}

/// Command binds one recording issued for guest draws,
/// by family: the record split's bind ledger, so a chain
/// log proves whether recording still rebinds per draw.
/// Seed, conversion and expansion binds are not guest
/// draws and stay uncounted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct BindCounts {
    pub(crate) descriptor_full: u64,
    pub(crate) descriptor_texture: u64,
    pub(crate) vertex: u64,
    pub(crate) index: u64,
    pub(crate) pipeline: u64,
    pub(crate) viewport: u64,
    pub(crate) scissor: u64,
    pub(crate) stencil: u64,
}

impl BindCounts {
    pub(crate) fn add(&mut self, other: BindCounts) {
        self.descriptor_full += other.descriptor_full;
        self.descriptor_texture += other.descriptor_texture;
        self.vertex += other.vertex;
        self.index += other.index;
        self.pipeline += other.pipeline;
        self.viewport += other.viewport;
        self.scissor += other.scissor;
        self.stencil += other.stencil;
    }
}

/// How a vertex placement binds: the offset remainder
/// under one row, and the whole rows before it as the
/// draw's `vertexOffset`. A placement on a row boundary
/// binds the buffer base; one between boundaries binds
/// its remainder, so arena placements at one stride
/// share a handful of bound offsets instead of rebinding
/// per draw. The clamped zero vertex keeps its slot:
/// bound remainder plus `(vertex_count + vertexOffset)`
/// rows is the zero row after the packed vertices,
/// exactly where binding the placement whole fetched it.
/// A stride of zero, or a row count past `i32`, binds
/// the placement whole as before.
pub(crate) fn vertex_bind(offset: u64, packed_stride: u32) -> (u64, i32) {
    if packed_stride == 0 {
        return (offset, 0);
    }
    let stride = u64::from(packed_stride);
    match i32::try_from(offset / stride) {
        Ok(rows) => (offset % stride, rows),
        Err(_) => (offset, 0),
    }
}

/// How an index placement binds: the buffer base, and
/// the placement in elements as the draw's `firstIndex`,
/// so arena placements share one index bind per element
/// width instead of rebinding per draw. Arena geometry
/// reserves four-aligned and a resident buffer binds at
/// zero, so the division is exact; a placement it cannot
/// spell - misaligned, or past `u32` elements - binds
/// whole as before.
pub(crate) fn index_bind(offset: u64, index_type: vk::IndexType) -> (u64, u32) {
    let bytes = match index_type {
        vk::IndexType::UINT16 => 2,
        vk::IndexType::UINT32 => 4,
        _ => return (offset, 0),
    };
    if !offset.is_multiple_of(bytes) {
        return (offset, 0);
    }
    match u32::try_from(offset / bytes) {
        Ok(first) => (0, first),
        Err(_) => (offset, 0),
    }
}

/// The vertex bind already issued: its buffer and the
/// bound offset under it.
#[derive(Clone, Copy, PartialEq, Eq)]
struct BoundVertex {
    buffer: vk::Buffer,
    offset: u64,
}

/// The index bind already issued: its buffer, the bound
/// offset under it and the element width it binds in.
#[derive(Clone, Copy, PartialEq, Eq)]
struct BoundIndex {
    buffer: vk::Buffer,
    offset: u64,
    ty: vk::IndexType,
}

/// The descriptor state already bound: the pipeline
/// layout the sets bind through, the four set handles,
/// and the dynamic offsets they bind with. Layouts are
/// shared by shape, so a pipeline change to a variant
/// of the same layout leaves the sets bound.
#[derive(Clone, Copy, PartialEq, Eq)]
struct BoundSets {
    layout: vk::PipelineLayout,
    sets: [vk::DescriptorSet; 4],
    offsets: DynamicOffsets,
}

/// What one draw's descriptor state asks of the sets
/// already bound: nothing, the texture set alone, or
/// all four sets with their dynamic offsets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SetsBind {
    None,
    TextureOnly,
    Full,
}

/// Shared sets rebind only where a handle or a
/// dynamic offset moved; a lone texture-set change
/// binds set 2 alone.
fn sets_bind(held: Option<BoundSets>, bound: BoundSets) -> SetsBind {
    if held == Some(bound) {
        return SetsBind::None;
    }
    let texture_only = held.is_some_and(|held| {
        held.layout == bound.layout
            && held.sets[0] == bound.sets[0]
            && held.sets[1] == bound.sets[1]
            && held.sets[3] == bound.sets[3]
            && held.offsets == bound.offsets
    });
    if texture_only {
        SetsBind::TextureOnly
    } else {
        SetsBind::Full
    }
}

/// The viewport as the sync compares it: the six
/// floats by their bits, so a sign-of-zero or NaN
/// spelling the guest chose rebinds rather than
/// comparing equal to what stands.
fn viewport_key(viewport: vk::Viewport) -> [u32; 6] {
    [
        viewport.x.to_bits(),
        viewport.y.to_bits(),
        viewport.width.to_bits(),
        viewport.height.to_bits(),
        viewport.min_depth.to_bits(),
        viewport.max_depth.to_bits(),
    ]
}

/// One guest draw as recording names it: the cached
/// pipeline and layout it binds through, its four
/// descriptor sets and dynamic offsets, its dynamic
/// state, and its vertex and index placements. The
/// buffers are the ones recording resolved - a
/// resident geometry buffer, or the scene arena
/// where the placement lives there.
pub(crate) struct DrawRecord<'a> {
    pub(crate) pipeline_index: usize,
    pub(crate) pipeline: vk::Pipeline,
    pub(crate) layout: vk::PipelineLayout,
    pub(crate) sets: &'a [vk::DescriptorSet; 4],
    pub(crate) offsets: DynamicOffsets,
    pub(crate) viewport: vk::Viewport,
    pub(crate) scissor: vk::Rect2D,
    pub(crate) stencil_refs: StencilRefs,
    pub(crate) vertex_buffer: vk::Buffer,
    pub(crate) vertex_offset: u64,
    pub(crate) packed_stride: u32,
    pub(crate) index_buffer: vk::Buffer,
    pub(crate) index_offset: u64,
    pub(crate) index_count: u32,
    pub(crate) index_type: vk::IndexType,
}

/// The bound state one pass recording carries from
/// draw to draw, and the binds it issued. Vertex and
/// index binds judge apart: an index placement moves
/// `firstIndex`, not the bind, and a vertex placement
/// moves `vertexOffset` past its bound remainder.
#[derive(Default)]
pub(crate) struct DrawSync {
    bound_pipeline: Option<usize>,
    bound_sets: Option<BoundSets>,
    bound_vertex: Option<BoundVertex>,
    bound_index: Option<BoundIndex>,
    bound_viewport: Option<[u32; 6]>,
    bound_scissor: Option<vk::Rect2D>,
    bound_stencil: Option<StencilRefs>,
    binds: BindCounts,
}

impl DrawSync {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// The binds recording issued so far, by family.
    pub(crate) fn binds(&self) -> BindCounts {
        self.binds
    }

    /// A conversion cut into the pass bound its own
    /// pipeline, sets and dynamic viewport and
    /// scissor, so those rebind on the next draw.
    /// Vertex, index and stencil binds stand: the
    /// conversion bound none of them.
    pub(crate) fn after_convert(&mut self) {
        self.bound_pipeline = None;
        self.bound_sets = None;
        self.bound_viewport = None;
        self.bound_scissor = None;
    }

    /// Record one draw: bind what moved, in pipeline,
    /// descriptor, viewport, scissor, stencil, vertex
    /// and index order, then the indexed draw itself.
    ///
    /// # Safety
    /// `command` is a live command buffer inside a
    /// begun render pass on `device`, and every handle
    /// `draw` names is live for the submission, as the
    /// caller's recording contract already proves.
    pub(crate) unsafe fn record(
        &mut self,
        device: &ash::Device,
        command: vk::CommandBuffer,
        draw: &DrawRecord<'_>,
    ) {
        // SAFETY: as this function's recording contract.
        unsafe {
            if self.bound_pipeline != Some(draw.pipeline_index) {
                device.cmd_bind_pipeline(
                    command,
                    vk::PipelineBindPoint::GRAPHICS,
                    draw.pipeline,
                );
                self.bound_pipeline = Some(draw.pipeline_index);
                self.binds.pipeline += 1;
            }
            let bound = BoundSets {
                layout: draw.layout,
                sets: *draw.sets,
                offsets: draw.offsets,
            };
            let sets_decision = sets_bind(self.bound_sets, bound);
            match sets_decision {
                SetsBind::None => {}
                SetsBind::TextureOnly => {
                    device.cmd_bind_descriptor_sets(
                        command,
                        vk::PipelineBindPoint::GRAPHICS,
                        draw.layout,
                        2,
                        &draw.sets[2..3],
                        &[],
                    );
                    self.binds.descriptor_texture += 1;
                }
                SetsBind::Full => {
                    device.cmd_bind_descriptor_sets(
                        command,
                        vk::PipelineBindPoint::GRAPHICS,
                        draw.layout,
                        0,
                        draw.sets,
                        &draw.offsets.values[..draw.offsets.count],
                    );
                    self.binds.descriptor_full += 1;
                }
            }
            if sets_decision != SetsBind::None {
                self.bound_sets = Some(bound);
            }
            let viewport = viewport_key(draw.viewport);
            if self.bound_viewport != Some(viewport) {
                device.cmd_set_viewport(command, 0, &[draw.viewport]);
                self.bound_viewport = Some(viewport);
                self.binds.viewport += 1;
            }
            if self.bound_scissor != Some(draw.scissor) {
                device.cmd_set_scissor(command, 0, &[draw.scissor]);
                self.bound_scissor = Some(draw.scissor);
                self.binds.scissor += 1;
            }
            if self.bound_stencil != Some(draw.stencil_refs) {
                device.cmd_set_stencil_reference(
                    command,
                    vk::StencilFaceFlags::FRONT,
                    draw.stencil_refs.front,
                );
                device.cmd_set_stencil_reference(
                    command,
                    vk::StencilFaceFlags::BACK,
                    draw.stencil_refs.back,
                );
                self.bound_stencil = Some(draw.stencil_refs);
                self.binds.stencil += 1;
            }
            let (vertex_bound, vertex_offset) =
                vertex_bind(draw.vertex_offset, draw.packed_stride);
            let vertex = BoundVertex {
                buffer: draw.vertex_buffer,
                offset: vertex_bound,
            };
            if self.bound_vertex != Some(vertex) {
                device.cmd_bind_vertex_buffers(
                    command,
                    0,
                    &[draw.vertex_buffer],
                    &[vertex_bound],
                );
                self.bound_vertex = Some(vertex);
                self.binds.vertex += 1;
            }
            let (index_bound, first_index) =
                index_bind(draw.index_offset, draw.index_type);
            let index = BoundIndex {
                buffer: draw.index_buffer,
                offset: index_bound,
                ty: draw.index_type,
            };
            if self.bound_index != Some(index) {
                device.cmd_bind_index_buffer(
                    command,
                    draw.index_buffer,
                    index_bound,
                    draw.index_type,
                );
                self.bound_index = Some(index);
                self.binds.index += 1;
            }
            device.cmd_draw_indexed(
                command,
                draw.index_count,
                1,
                first_index,
                vertex_offset,
                0,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use ash::vk;
    use ash::vk::Handle as _;

    use super::{
        BoundIndex, BoundSets, BoundVertex, DrawSync, DynamicOffsets, SetsBind, StencilRefs,
        sets_bind, viewport_key,
    };

    fn bound_sets() -> BoundSets {
        BoundSets {
            layout: vk::PipelineLayout::from_raw(1),
            sets: [
                vk::DescriptorSet::from_raw(2),
                vk::DescriptorSet::from_raw(3),
                vk::DescriptorSet::from_raw(4),
                vk::DescriptorSet::from_raw(5),
            ],
            offsets: DynamicOffsets {
                values: [16, 32, 0, 0, 0],
                count: 2,
            },
        }
    }

    #[test]
    fn shared_sets_rebind_only_where_they_moved() {
        let held = bound_sets();
        assert_eq!(sets_bind(None, held), SetsBind::Full);
        assert_eq!(sets_bind(Some(held), held), SetsBind::None);

        let mut texture = held;
        texture.sets[2] = vk::DescriptorSet::from_raw(9);
        assert_eq!(sets_bind(Some(held), texture), SetsBind::TextureOnly);

        // Anything beside the texture set binds whole:
        // the layout, a shared set, or a dynamic offset.
        let mut layout = texture;
        layout.layout = vk::PipelineLayout::from_raw(7);
        assert_eq!(sets_bind(Some(held), layout), SetsBind::Full);
        let mut shared = texture;
        shared.sets[3] = vk::DescriptorSet::from_raw(9);
        assert_eq!(sets_bind(Some(held), shared), SetsBind::Full);
        let mut offset = texture;
        offset.offsets.values[0] = 64;
        assert_eq!(sets_bind(Some(held), offset), SetsBind::Full);
    }

    #[test]
    fn a_convert_cut_drops_only_what_it_bound() {
        let mut sync = DrawSync::new();
        sync.bound_pipeline = Some(3);
        sync.bound_sets = Some(bound_sets());
        sync.bound_viewport = Some([0; 6]);
        sync.bound_scissor = Some(vk::Rect2D::default());
        sync.bound_vertex = Some(BoundVertex {
            buffer: vk::Buffer::from_raw(6),
            offset: 8,
        });
        sync.bound_index = Some(BoundIndex {
            buffer: vk::Buffer::from_raw(7),
            offset: 0,
            ty: vk::IndexType::UINT16,
        });
        sync.bound_stencil = Some(StencilRefs { front: 1, back: 2 });
        sync.after_convert();
        assert_eq!(sync.bound_pipeline, None);
        assert!(sync.bound_sets.is_none());
        assert_eq!(sync.bound_viewport, None);
        assert_eq!(sync.bound_scissor, None);
        assert!(sync.bound_vertex.is_some(), "the vertex bind stands");
        assert!(sync.bound_index.is_some(), "the index bind stands");
        assert_eq!(
            sync.bound_stencil,
            Some(StencilRefs { front: 1, back: 2 }),
            "the stencil references stand"
        );
    }

    #[test]
    fn the_viewport_key_spells_the_floats_by_bits() {
        let viewport = vk::Viewport {
            x: 0.0,
            y: -0.0,
            width: 960.0,
            height: 544.0,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let key = viewport_key(viewport);
        assert_ne!(key[0], key[1], "the sign of zero is a different bind");
        assert_eq!(key[2], 960.0f32.to_bits());
        assert_eq!(key[5], 1.0f32.to_bits());
    }
}
