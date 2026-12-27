//! The auxiliary pipelines' shared objects, staying in
//! the old tree until `descriptors.rs`: their set
//! layouts are descriptor work. The guest pipeline
//! cache itself lives in `crate::vulkan::pipeline_cache`
//! (the restructure's ninth slice) and is re-exported
//! by the parent module, so every old call site spells
//! it unchanged.

use super::*;

/// Which dependency spelling an auxiliary pass carries:
/// the colour conversion's, whose exit feeds vertex and
/// fragment reads, or the depth conversion's, whose exit
/// feeds fragment reads alone. The attachment spelling is
/// otherwise one: a single stored colour attachment the
/// fullscreen triangle writes whole.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum AuxPass {
    Convert,
    Depth,
}

/// The objects auxiliary pipelines share across variants
/// and families: set layouts by binding shape, pipeline
/// layouts by their set layout and push spelling, render
/// passes by format and dependency spelling, and shader
/// modules by their WGSL text, whose naga translation a
/// repeated spelling therefore pays once. A variant
/// creates its pipeline alone; before, every convert,
/// decode, encode, patch, depth, expand and seed variant
/// remade layouts its sibling held - breaking a scene's
/// held descriptor-set reuse wherever its conversion
/// spelling changed - a pass its format already had, and,
/// where the shader repeated across formats or kinds, the
/// translation and module whole. Shapes and spellings are
/// bounded by the auxiliary caches' caps, so the cache
/// stands whole until drop; a refused pipeline destroys
/// none of it. Interior-mutable in the state because the
/// substitution probes borrow it beside each family's
/// cache at once.
#[derive(Default)]
pub(super) struct AuxShared {
    set_layouts: Vec<(
        Vec<(u32, vk::DescriptorType, vk::ShaderStageFlags)>,
        vk::DescriptorSetLayout,
    )>,
    pipeline_layouts: Vec<(
        (vk::DescriptorSetLayout, vk::ShaderStageFlags, u32),
        vk::PipelineLayout,
    )>,
    passes: Vec<((vk::Format, AuxPass), vk::RenderPass)>,
    modules: Vec<(String, vk::ShaderModule)>,
}

impl AuxShared {
    /// The shared set layout for one binding shape.
    pub(super) fn set_layout(
        &mut self,
        device: &ash::Device,
        bindings: &[(u32, vk::DescriptorType, vk::ShaderStageFlags)],
    ) -> Result<vk::DescriptorSetLayout, VulkanError> {
        if let Some((_, layout)) = self
            .set_layouts
            .iter()
            .find(|(shape, _)| shape.as_slice() == bindings)
        {
            return Ok(*layout);
        }
        let layout = descriptor_layout(device, bindings)?;
        self.set_layouts.push((bindings.to_vec(), layout));
        Ok(layout)
    }

    /// The shared pipeline layout for one set layout and
    /// push spelling; no push bytes is no range.
    pub(super) fn pipeline_layout(
        &mut self,
        device: &ash::Device,
        set_layout: vk::DescriptorSetLayout,
        push_stage: vk::ShaderStageFlags,
        push_bytes: u32,
    ) -> Result<vk::PipelineLayout, VulkanError> {
        let key = (set_layout, push_stage, push_bytes);
        if let Some((_, layout)) =
            self.pipeline_layouts.iter().find(|(held, _)| *held == key)
        {
            return Ok(*layout);
        }
        let set_layouts = [set_layout];
        let push_ranges = [vk::PushConstantRange::default()
            .stage_flags(push_stage)
            .offset(0)
            .size(push_bytes)];
        let info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&set_layouts)
            .push_constant_ranges(if push_bytes == 0 {
                &[][..]
            } else {
                &push_ranges[..]
            });
        // SAFETY: info and the layouts it borrows outlive the call.
        let layout =
            unsafe { device.create_pipeline_layout(&info, None) }
                .map_err(VulkanError::from)?;
        self.pipeline_layouts.push((key, layout));
        Ok(layout)
    }

    /// The shared module for one shader spelling,
    /// translating it on a miss. A refused translation
    /// caches nothing, so the refusal repeats by name.
    pub(super) fn module(
        &mut self,
        device: &ash::Device,
        wgsl: &str,
    ) -> PlanResult<vk::ShaderModule> {
        if let Some((_, module)) =
            self.modules.iter().find(|(held, _)| held == wgsl)
        {
            return Ok(*module);
        }
        let words = wgsl_to_spirv(wgsl)
            .map_err(|_| refuse_err(IneligibleReason::LinkFailed))?;
        let module = create_shader_module(device, &words)?;
        self.modules.push((wgsl.to_string(), module));
        Ok(module)
    }

    /// The shared single-attachment pass for one format
    /// and dependency spelling. The fullscreen triangle
    /// writes every texel, so the load discards; the store
    /// leaves the attachment in attachment layout for the
    /// caller's barrier. Entry and exit dependencies state
    /// the edges the explicit barriers also state: the
    /// source's last write against the fragment read, and
    /// the conversion write against the sampling pass.
    pub(super) fn render_pass(
        &mut self,
        device: &ash::Device,
        format: vk::Format,
        kind: AuxPass,
    ) -> Result<vk::RenderPass, VulkanError> {
        let key = (format, kind);
        if let Some((_, pass)) =
            self.passes.iter().find(|(held, _)| *held == key)
        {
            return Ok(*pass);
        }
        let attachments = [vk::AttachmentDescription::default()
            .format(format)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::DONT_CARE)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
        let colour_refs = [vk::AttachmentReference::default()
            .attachment(0)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
        let subpasses = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&colour_refs)];
        let dependencies = [
            vk::SubpassDependency::default()
                .src_subpass(vk::SUBPASS_EXTERNAL)
                .dst_subpass(0)
                .src_stage_mask(
                    vk::PipelineStageFlags::FRAGMENT_SHADER
                        | vk::PipelineStageFlags::TRANSFER
                        | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                )
                .dst_stage_mask(
                    vk::PipelineStageFlags::FRAGMENT_SHADER
                        | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                )
                .src_access_mask(
                    vk::AccessFlags::SHADER_READ
                        | vk::AccessFlags::TRANSFER_WRITE
                        | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                )
                .dst_access_mask(
                    vk::AccessFlags::SHADER_READ
                        | vk::AccessFlags::COLOR_ATTACHMENT_READ
                        | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                ),
            vk::SubpassDependency::default()
                .src_subpass(0)
                .dst_subpass(vk::SUBPASS_EXTERNAL)
                .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
                .dst_stage_mask(match kind {
                    AuxPass::Convert => {
                        vk::PipelineStageFlags::VERTEX_SHADER
                            | vk::PipelineStageFlags::FRAGMENT_SHADER
                    }
                    AuxPass::Depth => vk::PipelineStageFlags::FRAGMENT_SHADER,
                })
                .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ),
        ];
        let info = vk::RenderPassCreateInfo::default()
            .attachments(&attachments)
            .subpasses(&subpasses)
            .dependencies(&dependencies);
        // SAFETY: info and everything it borrows outlive the call.
        let pass = unsafe { device.create_render_pass(&info, None) }
            .map_err(VulkanError::from)?;
        self.passes.push((key, pass));
        Ok(pass)
    }

    /// Shared modules held, one a distinct shader
    /// spelling: the count a variant that repeats a
    /// spelling leaves standing.
    #[cfg(test)]
    pub(super) fn module_count(&self) -> usize {
        self.modules.len()
    }

    /// Destroy every shared handle. The owner idled the
    /// device and destroyed the pipelines naming them.
    pub(super) fn destroy(&self, device: &ash::Device) {
        // SAFETY: as the caller's contract above; every
        // handle here was created on this device.
        unsafe {
            for (_, pass) in &self.passes {
                device.destroy_render_pass(*pass, None);
            }
            for (_, layout) in &self.pipeline_layouts {
                device.destroy_pipeline_layout(*layout, None);
            }
            for (_, module) in &self.modules {
                device.destroy_shader_module(*module, None);
            }
            for (_, layout) in &self.set_layouts {
                device.destroy_descriptor_set_layout(*layout, None);
            }
        }
    }
}

impl GxmState {
    /// The mid-run driver-cache persistence check, at a
    /// chain or scene begin.
    pub(super) fn save_driver_cache_if_due(&mut self) {
        self.pipeline
            .save_driver_cache_if_due(&self.device, self.pipelines_created);
    }
}

impl GxmSceneRenderer {
    /// The cached pipeline for `key`, through the
    /// pipeline cache beside the old renderer: a key
    /// the cache did not keep returns to the plan
    /// spares here, exactly as it was absorbed before
    /// the move.
    pub(super) fn pipeline(
        &mut self,
        device: &Device,
        key: PipelineKey,
        linked: &Arc<vitars_shader::LinkedProgram>,
        render_pass: vk::RenderPass,
    ) -> PlanResult<usize> {
        let (result, returned) = self.state.pipeline.pipeline(
            device,
            key,
            linked,
            render_pass,
            &mut self.state.cache_tick,
            &mut self.state.pipelines_created,
        );
        if let Some(key) = returned {
            self.state.spares.absorb_key(key);
        }
        result.map_err(PlanError::from)
    }
}
