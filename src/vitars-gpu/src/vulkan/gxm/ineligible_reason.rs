//! Why a scene was not drawn on direct Vulkan: the
//! whole-scene refusal reasons, their count order and
//! their stable log names.

/// Why a scene was not drawn on direct Vulkan. Every variant is a
/// whole-scene refusal: the caller falls back to the software picture
/// for the frame, never to a partial draw.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IneligibleReason {
    /// The scene names no colour target to draw into.
    NoTarget,

    /// The target's multisample mode has no exact spelling
    /// here: an unknown mode, a count this device cannot
    /// attach or sample per-sample, or a depth load naming
    /// a surface retained at another sample count.
    TargetMsaa,
    /// The scene loads, stores or samples depth-stencil, but
    /// this device cannot transfer or sample the chosen depth
    /// format, so the surface cannot be retained exactly.
    DepthLoad,
    /// A draw carries no recompiled guest shader pair.
    DrawWithoutGxp,
    /// A draw is not a triangle-family primitive.
    Primitive,
    /// A draw's guest-memory windows cannot bind exactly: the
    /// capture and the link disagree on their count, the block
    /// past a device limit, or a window naming a surface this
    /// frame rendered whose bytes no fill here can supply.
    MemoryWindow,
    /// A fragment program stores to guest memory.
    StoreWindow,
    /// A vertex sampler binding has no exact spelling here,
    /// as a fragment one under [`Self::Texture`].
    VertexSampler,
    /// A fragment program reads the destination colour on a
    /// device whose colour format cannot be sampled or copied
    /// into, so no exact destination copy can be bound.
    DestinationBlend,
    /// The guest shader pair does not link under this slice's options.
    LinkFailed,
    /// The linked module has no clip position to fix up.
    ClipFixup,
    /// A vertex attribute cannot be fed exactly as linked.
    Attribute,
    /// The index buffer does not name whole triangles in range.
    Index,
    /// A bound texture is not a 2D or cube image in a texel
    /// seam this slice uploads, its shape disagrees with the
    /// sampler that reads it, it samples the scene's own
    /// colour or depth target, or it names an earlier depth
    /// or stencil plane inexactly.
    Texture,
    /// A sampler state has no exact Vulkan spelling here.
    SamplerState,
    /// A blend factor or function has no exact Vulkan spelling here.
    BlendState,
    /// A stencil state needs a stencil attachment this device lacks.
    StencilState,
    /// The viewport rectangle passes every device's bounds.
    Viewport,
    /// A diagnostic knob would change the wgpu picture this path is
    /// measured against, so the scene stays on that path.
    DiagnosticKnob,
    /// The scene exceeds a device limit or a cache bound.
    ResourceLimit,
    /// A multi-scene chain carries a pass no exact skip
    /// serves, presents a surface no drawn pass wrote, or
    /// overlaps an earlier target in a shape the standing
    /// overlay cannot seed exactly: composition state this
    /// renderer does not preserve.
    ChainShape,
}

impl IneligibleReason {
    /// Every reason, in refusal-count order.
    pub(super) const ALL: [Self; 21] = [
        Self::NoTarget,
        Self::TargetMsaa,
        Self::DepthLoad,
        Self::DrawWithoutGxp,
        Self::Primitive,
        Self::MemoryWindow,
        Self::StoreWindow,
        Self::VertexSampler,
        Self::DestinationBlend,
        Self::LinkFailed,
        Self::ClipFixup,
        Self::Attribute,
        Self::Index,
        Self::Texture,
        Self::SamplerState,
        Self::BlendState,
        Self::StencilState,
        Self::Viewport,
        Self::DiagnosticKnob,
        Self::ResourceLimit,
        Self::ChainShape,
    ];

    /// This reason's slot in a refusal count.
    pub(super) fn index(self) -> usize {
        Self::ALL
            .iter()
            .position(|reason| *reason == self)
            .unwrap_or(Self::ALL.len())
    }

    /// Stable short name for bounded once-per-reason logging.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NoTarget => "no colour target",
            Self::TargetMsaa => "target msaa",
            Self::DepthLoad => "depth transfer",
            Self::DrawWithoutGxp => "draw without gxp",
            Self::Primitive => "primitive",
            Self::MemoryWindow => "memory window",
            Self::StoreWindow => "store window",
            Self::VertexSampler => "vertex sampler",
            Self::DestinationBlend => "destination blend",
            Self::LinkFailed => "link failed",
            Self::ClipFixup => "clip fixup",
            Self::Attribute => "attribute",
            Self::Index => "index",
            Self::Texture => "texture",
            Self::SamplerState => "sampler state",
            Self::BlendState => "blend state",
            Self::StencilState => "stencil state",
            Self::Viewport => "viewport",
            Self::DiagnosticKnob => "diagnostic knob",
            Self::ResourceLimit => "resource limit",
            Self::ChainShape => "chain shape",
        }
    }
}

