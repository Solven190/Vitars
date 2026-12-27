//! The plane patch groups, shader spelling and cached pipeline a mixed descriptor crosses. Recorded split of `scene.rs` (the restructure's convert sub-plan slice, `docs/vulkan-restructure.md`, gate 3).

use super::Device;
use super::VulkanError;
use super::refusal::IneligibleReason;
use super::scene_aux::AuxShared;
use super::scene_gates::PlanResult;
use super::scene_gates::refuse;
use super::scene_mixed_overlay::MixedPlan;
use super::scene_plan_plane::PLANE_PATCH_MAX_BYTES;
use super::scene_plan_plane::PlanePatchByte;
use super::scene_plan_plane::PlanePatchGroup;
use super::scene_plan_plane::PlanePatchSpec;
use super::scene_plan_plane::PlaneSource;
use super::scene_plan_plane::PlaneWriter;
use super::scene_target_spelling::descriptor_bytes;
use ash::vk;
use vitars_platform::gpu::GxmTexture;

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
pub(crate) fn plane_patch_groups(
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
pub(crate) fn plane_patch_wgsl(spec: PlanePatchSpec) -> String {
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
pub(crate) struct CachedPlanePatch {
    pub(crate) spec: PlanePatchSpec,
    pub(crate) set_layout: vk::DescriptorSetLayout,
    pub(crate) layout: vk::PipelineLayout,
    pub(crate) pipeline: vk::Pipeline,
}

impl CachedPlanePatch {
    pub(crate) fn destroy(&self, device: &ash::Device) {
        // SAFETY: the owner idled the device first, and
        // the pipeline was created on it by
        // `plane_patch_pipeline`. The layouts and module
        // are shared auxiliary entries and outlive it.
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
        }
    }
}

/// The cached patch pipeline for `spec` in `patches`,
/// creating it on a miss through the shared auxiliary
/// objects; the caller at substitution reads any
/// failure as "keep the CPU reconstruction", never a
/// refusal the reconstruction would not have made.
pub(crate) fn plane_patch_pipeline(
    patches: &mut Vec<CachedPlanePatch>,
    aux: &std::cell::RefCell<AuxShared>,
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
    let d = device.handle().clone();
    let (set_layout, module, layout) = {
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
        let mut aux = aux.borrow_mut();
        let set_layout = aux.set_layout(&d, &bindings)?;
        let module = aux.module(&d, &plane_patch_wgsl(spec))?;
        let layout = aux.pipeline_layout(&d, set_layout, vk::ShaderStageFlags::COMPUTE, 0)?;
        (set_layout, module, layout)
    };
    let built = (|| -> PlanResult<vk::Pipeline> {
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
    let pipeline = built?;
    patches.push(CachedPlanePatch {
        spec,
        set_layout,
        layout,
        pipeline,
    });
    Ok(patches.len() - 1)
}
