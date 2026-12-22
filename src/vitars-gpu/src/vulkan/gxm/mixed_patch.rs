//! Patching a byte-view conversion with plane guest
//! bytes on the GPU.
//!
//! A descriptor crossing from a colour surface into an
//! earlier depth or stencil plane reconstructs from the
//! mixed byte space: colour bytes where colour wrote
//! last, plane guest bytes where the plane did. The
//! measured crossing is a four-byte tail - the last
//! texel of a 1440x408 descriptor over a raw64 surface
//! is the first two D16 samples of the plane allocated
//! where the surface ends - yet the CPU reconstruction
//! rebuilt and re-uploaded the whole descriptor for it,
//! behind two fence waits. Where the colour part is a
//! byte view, the copies already land it in the scratch
//! buffer on the GPU; a compute dispatch then writes
//! exactly the injected guest bytes into that scratch,
//! reading the retained depth image the writer left and
//! encoding each byte as the CPU plane crossing encoded
//! it, before the scratch uploads as the descriptor
//! image. No fence waits, no surface crosses to the CPU
//! and no reconstructed image uploads. A spelling the
//! patch cannot spell - no byte view, no retained plane
//! image, a pipeline the cache cannot build, more patch
//! bytes than the bound - keeps the CPU mixed
//! reconstruction whole.

use super::*;

/// The most guest bytes one descriptor's patch writes.
/// The mixed plan already caps injections at 64 KiB;
/// past this bound the CPU reconstruction's per-texel
/// walk is the cheaper spelling and keeps the binding.
pub(super) const PLANE_PATCH_MAX_BYTES: usize = 8192;

/// The retained depth-stencil image a plane writer left,
/// named by handle as a colour conversion names its
/// source: the owner - a depth store, or the graveyard
/// once retired - outlives every submission naming it.
/// The image rests in transfer-source layout.
#[derive(Clone, Copy)]
pub(super) struct PlaneSource {
    pub(super) image: vk::Image,
    pub(super) format: vk::Format,
}

/// One guest byte the patch writes: where it lands in
/// the byte view's scratch space, and the plane sample
/// and byte lane of that sample's guest form it reads.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct PlanePatchByte {
    pub(super) dst: u32,
    pub(super) x: u32,
    pub(super) y: u32,
    pub(super) lane: u32,
}

/// One writer aspect's patch: the retained image to
/// read, the guest form its bytes encode under, and the
/// bytes themselves. Groups spell in injection order;
/// their bytes are disjoint, as the mixed plan's
/// latest-writer pieces are.
#[derive(Clone)]
pub(super) struct PlanePatchGroup {
    pub(super) writer: PlaneWriter,
    pub(super) stencil: bool,
    pub(super) source: PlaneSource,
    pub(super) bytes: Vec<PlanePatchByte>,
}

impl PlanePatchGroup {
    pub(super) fn spec(&self) -> PlanePatchSpec {
        PlanePatchSpec {
            guest_format: self.writer.guest_format,
            stencil: self.stencil,
        }
    }
}

/// A patch pipeline's spelling: the writer's guest
/// format and which plane the group reads. The shader
/// encodes the guest sample word exactly as the CPU
/// crossing's `encode_guest_depth` does, so the byte a
/// lane selects is the byte the reconstruction injected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct PlanePatchSpec {
    pub(super) guest_format: u32,
    pub(super) stencil: bool,
}

impl PlanePatchSpec {
    /// Whether the shader loads the depth aspect: every
    /// depth-plane group does, a separate stencil plane's
    /// group does not.
    pub(super) fn needs_depth(self) -> bool {
        !self.stencil
    }

    /// Whether the shader loads the stencil aspect: a
    /// separate stencil plane, or the packed S8D24 word
    /// whose stencil byte rides over its depth.
    pub(super) fn needs_stencil(self) -> bool {
        self.stencil || self.guest_format == 0x0126_6000
    }
}

/// The patch groups spelling `plan`'s injections over a
/// byte view whose descriptor rows start at `offset` in
/// the scratch and run at `row_bytes` pitch, or `None`
/// where a writer has no retained image to read or the
/// patch passes its byte bound. `desc_tight` is the
/// descriptor's tight row width: an injection segment's
/// destination is an offset in those tight rows, and
/// the scratch holds the same rows at the descriptor's
/// own pitch. A tiled writer's segment sits in its
/// origin row, where tight offset and sample column
/// spell the same bytes, as the CPU crossing read them.
pub(super) fn plane_patch_groups(
    texture: &GxmTexture,
    plan: &MixedPlan,
    offset: u64,
    plane_source: &mut dyn FnMut(&PlaneWriter, bool) -> Option<PlaneSource>,
) -> Option<Vec<PlanePatchGroup>> {
    let desc_bpp = descriptor_bytes(texture.base_format)?;
    let desc_tight = texture.width as usize * desc_bpp;
    if desc_tight == 0 {
        return None;
    }
    let mut groups: Vec<PlanePatchGroup> = Vec::new();
    let mut total = 0usize;
    for injection in &plan.injections {
        if injection.segments.is_empty() {
            continue;
        }
        let writer = injection.writer;
        // A group loading the stencil aspect - a separate
        // stencil plane, or the packed S8D24 word - keeps
        // the CPU reconstruction until a device test pins
        // the stencil load's byte whole; the depth groups
        // are the measured crossing and are proven exact.
        if injection.stencil || writer.guest_format == 0x0126_6000 {
            return None;
        }
        let sample = if injection.stencil {
            usize::from(writer.has_stencil_plane())
        } else {
            writer.depth_sample_bytes()
        };
        if sample == 0 || writer.width == 0 {
            return None;
        }
        let source = plane_source(&writer, injection.stencil)?;
        let mut bytes = Vec::new();
        for &(dst, src, len) in &injection.segments {
            total = total.checked_add(len)?;
            if total > PLANE_PATCH_MAX_BYTES {
                return None;
            }
            for at in 0..len {
                let dst = dst + at;
                let src = src + at;
                let scratch = offset
                    + (dst / desc_tight) as u64 * u64::from(texture.row_bytes)
                    + (dst % desc_tight) as u64;
                let sample_at = src / sample;
                bytes.push(PlanePatchByte {
                    dst: u32::try_from(scratch).ok()?,
                    x: u32::try_from(sample_at % writer.width as usize).ok()?,
                    y: u32::try_from(sample_at / writer.width as usize).ok()?,
                    lane: u32::try_from(src % sample).ok()?,
                });
            }
        }
        match groups
            .iter_mut()
            .find(|held| held.writer == writer && held.stencil == injection.stencil)
        {
            Some(held) => held.bytes.extend(bytes),
            None => groups.push(PlanePatchGroup {
                writer,
                stencil: injection.stencil,
                source,
                bytes,
            }),
        }
    }
    (!groups.is_empty()).then_some(groups)
}

/// The patch compute shader for one spec: one thread a
/// guest byte, encoding the sample word as the CPU
/// crossing spells it - D16 and S8D24 quantised with
/// `floor(x + 0.5)`, the round-half-away the CPU tables
/// use where WGSL `round` takes ties to even - and
/// writing the lane's byte into the scratch word under
/// atomics, so bytes of one word written by neighbouring
/// threads land whole beside each other.
pub(super) fn plane_patch_wgsl(spec: PlanePatchSpec) -> String {
    let mut wgsl = String::from(
        "@group(0) @binding(0) var<storage, read_write> scratch: array<atomic<u32>>;\n\
         @group(0) @binding(1) var<storage, read> entries: array<vec4<u32>>;\n",
    );
    if spec.needs_depth() {
        wgsl.push_str("@group(0) @binding(2) var depth_tex: texture_depth_2d;\n");
    }
    if spec.needs_stencil() {
        wgsl.push_str("@group(0) @binding(3) var stencil_tex: texture_2d<u32>;\n");
    }
    let word = if spec.stencil {
        "textureLoad(stencil_tex, at, 0).r".to_string()
    } else {
        match spec.guest_format {
            // D16: a 16-bit integer depth.
            0x0244_4000 => "u32(floor(clamp(d, 0.0, 1.0) * 65535.0 + 0.5))".to_string(),
            // S8D24: the stencil byte over a 24-bit depth.
            0x0126_6000 => "(textureLoad(stencil_tex, at, 0).r << 24u) \
                 | u32(floor(clamp(d, 0.0, 1.0) * 16777215.0 + 0.5))"
                .to_string(),
            // DF32/DF32M and their _S8 pair: the f32
            // window depth's bits, a stored depth never
            // negative so the mask bit reads clear.
            _ => "bitcast<u32>(d)".to_string(),
        }
    };
    let depth_load = if spec.needs_depth() {
        "let d = textureLoad(depth_tex, at, 0);\n"
    } else {
        ""
    };
    wgsl.push_str(&format!(
        "@compute @workgroup_size(64) fn cs(\
             @builtin(global_invocation_id) id: vec3<u32>) {{\n\
             if (id.x >= arrayLength(&entries)) {{ return; }}\n\
             let entry = entries[id.x];\n\
             let at = vec2<i32>(i32(entry.y), i32(entry.z));\n\
             {depth_load}\
             let guest = {word};\n\
             let byte = (guest >> (entry.w * 8u)) & 0xffu;\n\
             let shift = (entry.x & 3u) * 8u;\n\
             atomicAnd(&scratch[entry.x >> 2u], ~(0xffu << shift));\n\
             atomicOr(&scratch[entry.x >> 2u], byte << shift);\n\
         }}\n"
    ));
    wgsl
}

/// One cached patch pipeline, by spec.
pub(super) struct CachedPlanePatch {
    pub(super) spec: PlanePatchSpec,
    pub(super) set_layout: vk::DescriptorSetLayout,
    pub(super) module: vk::ShaderModule,
    pub(super) layout: vk::PipelineLayout,
    pub(super) pipeline: vk::Pipeline,
}

impl CachedPlanePatch {
    pub(super) fn destroy(&self, device: &ash::Device) {
        // SAFETY: the owner idled the device first, and
        // every handle here was created on it by
        // `plane_patch_pipeline`.
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_shader_module(self.module, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

impl GxmSceneRenderer {
    /// The cached patch pipeline for `spec`, creating it
    /// on a miss. Substitution probes this through the
    /// plane-source closure first, so by planning the
    /// pipeline is held and this only answers its index.
    pub(super) fn plane_patch(
        &mut self,
        device: &Device,
        spec: PlanePatchSpec,
    ) -> PlanResult<usize> {
        let held = self.state.plane_patches.len();
        let index = plane_patch_pipeline(
            &mut self.state.plane_patches,
            self.state.pipeline_cache,
            device,
            spec,
        )?;
        if self.state.plane_patches.len() > held {
            self.state.pipelines_created += 1;
        }
        Ok(index)
    }
}

/// The cached patch pipeline for `spec` in `patches`,
/// creating it on a miss. Creation failure frees exactly
/// what was made; the caller at substitution reads any
/// failure as "keep the CPU reconstruction", never a
/// refusal the reconstruction would not have made.
pub(super) fn plane_patch_pipeline(
    patches: &mut Vec<CachedPlanePatch>,
    pipeline_cache: vk::PipelineCache,
    device: &Device,
    spec: PlanePatchSpec,
) -> PlanResult<usize> {
    if let Some(index) = patches.iter().position(|patch| patch.spec == spec) {
        return Ok(index);
    }
    if patches.len() >= 32 {
        return refuse(IneligibleReason::ResourceLimit);
    }
    let words = wgsl_to_spirv(&plane_patch_wgsl(spec))
        .map_err(|_| refuse_err(IneligibleReason::LinkFailed))?;
    let d = device.handle().clone();
    let mut set_layout = vk::DescriptorSetLayout::null();
    let mut module = vk::ShaderModule::null();
    let mut layout = vk::PipelineLayout::null();
    let built = (|| -> PlanResult<vk::Pipeline> {
        let mut bindings = vec![
            (
                0,
                vk::DescriptorType::STORAGE_BUFFER,
                vk::ShaderStageFlags::COMPUTE,
            ),
            (
                1,
                vk::DescriptorType::STORAGE_BUFFER,
                vk::ShaderStageFlags::COMPUTE,
            ),
        ];
        if spec.needs_depth() {
            bindings.push((
                2,
                vk::DescriptorType::SAMPLED_IMAGE,
                vk::ShaderStageFlags::COMPUTE,
            ));
        }
        if spec.needs_stencil() {
            bindings.push((
                3,
                vk::DescriptorType::SAMPLED_IMAGE,
                vk::ShaderStageFlags::COMPUTE,
            ));
        }
        set_layout = descriptor_layout(&d, &bindings)?;
        let module_info = vk::ShaderModuleCreateInfo::default().code(&words);
        // SAFETY: module_info and the words it borrows outlive the call.
        module =
            unsafe { d.create_shader_module(&module_info, None) }.map_err(VulkanError::from)?;
        let set_layouts = [set_layout];
        let layout_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
        // SAFETY: layout_info and the layouts it borrows outlive the call.
        layout =
            unsafe { d.create_pipeline_layout(&layout_info, None) }.map_err(VulkanError::from)?;
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"cs");
        let pipeline_info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout);
        // SAFETY: pipeline_info and everything it borrows
        // outlive the call.
        let pipelines =
            unsafe { d.create_compute_pipelines(pipeline_cache, &[pipeline_info], None) }
                .map_err(|(_, e)| VulkanError::from(e))?;
        Ok(pipelines[0])
    })();
    match built {
        Ok(pipeline) => {
            patches.push(CachedPlanePatch {
                spec,
                set_layout,
                module,
                layout,
                pipeline,
            });
            Ok(patches.len() - 1)
        }
        Err(error) => {
            // SAFETY: creation failed partway; nothing was
            // submitted naming these handles.
            unsafe {
                if layout != vk::PipelineLayout::null() {
                    d.destroy_pipeline_layout(layout, None);
                }
                if module != vk::ShaderModule::null() {
                    d.destroy_shader_module(module, None);
                }
                if set_layout != vk::DescriptorSetLayout::null() {
                    d.destroy_descriptor_set_layout(set_layout, None);
                }
            }
            Err(error)
        }
    }
}
