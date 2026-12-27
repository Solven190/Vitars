//! Offscreen render pass attachments and the cached passes.
//! Recorded split of `scene.rs` (the restructure's
//! ownership and chain slice, `docs/vulkan-restructure.md`,
//! gate 3).

use super::Device;
use super::VulkanError;
use super::scene_plan::RenderPasses;
use super::scene_plan_scene::PlannedScene;
use super::scene_renderer::GxmSceneRenderer;
use super::scene_resources::colour_store_unread;
use super::translate::ColourKind;
use super::translate::sample_flags;
use ash::vk;

/// The attachments one offscreen pass spells, in
/// framebuffer order: colour, depth-stencil, and the
/// multisample resolve target. A depth-only pass carries
/// the depth-stencil attachment alone; a depthless pass
/// (no reader touches depth) carries no depth attachment
/// at all, and a colour store no reader touches discards
/// instead of storing, the resolve target included. A
/// multisampled colour attachment discards its samples
/// unless `preserve` keeps them for a split or an
/// expansion, whatever the resolve store does.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pass_attachments(
    depth_format: vk::Format,
    colour: ColourKind,
    samples: u32,
    load_colour: bool,
    load_depth: bool,
    store_depth: bool,
    preserve: bool,
    depth_only: bool,
    depthless: bool,
    store_colour: bool,
) -> Vec<vk::AttachmentDescription> {
    let load_or_clear = |load: bool| {
        if load {
            vk::AttachmentLoadOp::LOAD
        } else {
            vk::AttachmentLoadOp::CLEAR
        }
    };
    let multisampled = samples > 1;
    let mut attachments = Vec::new();
    if !depth_only {
        attachments.push(
            vk::AttachmentDescription::default()
                .format(colour.format())
                .samples(sample_flags(samples))
                .load_op(load_or_clear(load_colour))
                .store_op(
                    if (multisampled && preserve) || (!multisampled && store_colour) {
                        vk::AttachmentStoreOp::STORE
                    } else {
                        vk::AttachmentStoreOp::DONT_CARE
                    },
                )
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(if load_colour {
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
                } else {
                    vk::ImageLayout::UNDEFINED
                })
                .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
        );
    }
    if !depthless {
        attachments.push(
            vk::AttachmentDescription::default()
                .format(depth_format)
                .samples(sample_flags(samples))
                .load_op(load_or_clear(load_depth))
                .store_op(if store_depth || preserve {
                    vk::AttachmentStoreOp::STORE
                } else {
                    vk::AttachmentStoreOp::DONT_CARE
                })
                .stencil_load_op(load_or_clear(load_depth))
                .stencil_store_op(if store_depth || preserve {
                    vk::AttachmentStoreOp::STORE
                } else {
                    vk::AttachmentStoreOp::DONT_CARE
                })
                .initial_layout(if load_depth {
                    vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                } else {
                    vk::ImageLayout::UNDEFINED
                })
                .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
        );
    }
    if multisampled && !depth_only {
        // The resolve target: the single-sample image. The
        // resolve overwrites every texel, so nothing loads
        // into it; it stores only where a reader touches
        // the stored colour, and rests in attachment
        // layout for the readback barrier either way.
        attachments.push(
            vk::AttachmentDescription::default()
                .format(colour.format())
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::DONT_CARE)
                .store_op(if store_colour {
                    vk::AttachmentStoreOp::STORE
                } else {
                    vk::AttachmentStoreOp::DONT_CARE
                })
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
        );
    }
    attachments
}

impl GxmSceneRenderer {
    /// The offscreen render pass for `depth_format` at `samples`
    /// and one colour/depth start and end, created on first
    /// use. Colour clears or loads, and stores only where
    /// `store_colour` names a reader of the stored surface;
    /// a multisampled colour attachment instead discards its
    /// samples and resolves into the single-sample image, and
    /// a composition load seeds its samples inside the pass,
    /// so its load variant is the clear one. Depth-stencil
    /// clears or loads the retained surface the load copy
    /// seeded, and stores only when the store copy follows.
    /// A depth-only pass carries the depth-stencil attachment
    /// alone; a depthless pass, whose depth no reader
    /// touches, carries no depth attachment at all, so no
    /// tile depth is cleared, tested or stored beside the
    /// colour. `preserve` stores the multisampled colour
    /// samples and the depth-stencil surface at the pass
    /// end: a destination-read split ends and resumes the
    /// pass, so both must survive the boundary exactly.
    /// Every attachment is left in attachment layout for the
    /// caller's barriers, and a loaded attachment arrives in
    /// that layout from its seeding copy's barrier.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn render_pass_preserving(
        &mut self,
        device: &Device,
        depth_format: vk::Format,
        colour: ColourKind,
        samples: u32,
        load_colour: bool,
        load_depth: bool,
        store_depth: bool,
        preserve: bool,
        dest_input: bool,
        depth_only: bool,
        depthless: bool,
        store_colour: bool,
    ) -> Result<vk::RenderPass, VulkanError> {
        // Canonical spellings: a depthless pass names no
        // depth format, load or store, and a depth-only
        // pass is never depthless and stores no colour.
        let depthless = depthless && !depth_only;
        let depth_format = if depthless {
            vk::Format::D32_SFLOAT
        } else {
            depth_format
        };
        let load_depth = load_depth && !depthless;
        let store_depth = store_depth && !depthless;
        let store_colour = store_colour || depth_only;
        let variant = [
            load_colour as usize,
            load_depth as usize,
            store_depth as usize,
            preserve as usize,
            dest_input as usize,
            store_colour as usize,
        ];
        let set = |passes: &RenderPasses| {
            passes.depth_format == depth_format
                && passes.colour == colour
                && passes.samples == samples
                && passes.depth_only == depth_only
                && passes.depthless == depthless
        };
        // The clear, colour-storing variant is the set's
        // anchor: pipelines are planned against it, so it
        // exists before another variant joins it.
        let anchor = [0, 0, 0, 0, dest_input as usize, 1];
        if variant != anchor
            && !self
                .state
                .render_passes
                .iter()
                .find(|passes| set(passes))
                .is_some_and(|passes| {
                    passes.passes[anchor[0]][anchor[1]][anchor[2]][anchor[3]][anchor[4]][anchor[5]]
                        .is_some()
                })
        {
            self.render_pass_preserving(
                device,
                depth_format,
                colour,
                samples,
                false,
                false,
                false,
                false,
                dest_input,
                depth_only,
                depthless,
                true,
            )?;
        }
        if let Some(pass) = self
            .state
            .render_passes
            .iter()
            .find(|passes| set(passes))
            .and_then(|passes| {
                passes.passes[variant[0]][variant[1]][variant[2]][variant[3]][variant[4]]
                    [variant[5]]
            })
        {
            return Ok(pass);
        }
        let d = device.handle();
        let multisampled = samples > 1;
        let attachments = pass_attachments(
            depth_format,
            colour,
            samples,
            load_colour,
            load_depth,
            store_depth,
            preserve,
            depth_only,
            depthless,
            store_colour,
        );
        // A destination-reading scene names the colour
        // attachment as its own input attachment too: both
        // references take the general layout, the one layout
        // a feedback loop may spell without an extension,
        // and the self-dependency below lets a by-region
        // barrier order earlier colour writes before the
        // fragment read that consumes them in tile memory.
        let colour_layout = if dest_input {
            vk::ImageLayout::GENERAL
        } else {
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
        };
        let colour_refs = [vk::AttachmentReference::default()
            .attachment(0)
            .layout(colour_layout)];
        let input_refs = [vk::AttachmentReference::default()
            .attachment(0)
            .layout(colour_layout)];
        // The resolve target follows colour and, where one
        // stands, depth: attachment 1 depthless, else 2.
        let resolve_refs = [vk::AttachmentReference::default()
            .attachment(if depthless { 1 } else { 2 })
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
        let depth_ref = vk::AttachmentReference::default()
            .attachment(u32::from(!depth_only))
            .layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        let mut subpass =
            vk::SubpassDescription::default().pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS);
        if !depthless {
            subpass = subpass.depth_stencil_attachment(&depth_ref);
        }
        if !depth_only {
            subpass = subpass.color_attachments(&colour_refs);
        }
        if multisampled && !depth_only {
            subpass = subpass.resolve_attachments(&resolve_refs);
        }
        if dest_input {
            subpass = subpass.input_attachments(&input_refs);
        }
        let subpasses = [subpass];
        // Entry: texture uploads (fragment reads), the seeding
        // copies (transfer writes) and any earlier use of the
        // attachments must finish before the loads, clears and
        // draws. Exit: the attachment writes must be visible
        // to whatever reads them next, the readback and store
        // copies' transfer reads included. A depthless pass
        // names no fragment-test stage or depth access: no
        // depth surface stands for either to order.
        let depth_stages = if depthless {
            vk::PipelineStageFlags::empty()
        } else {
            vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS
        };
        let depth_write = if depthless {
            vk::AccessFlags::empty()
        } else {
            vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
        };
        let depth_read_write = if depthless {
            vk::AccessFlags::empty()
        } else {
            vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
        };
        let mut dependencies = vec![
            vk::SubpassDependency::default()
                .src_subpass(vk::SUBPASS_EXTERNAL)
                .dst_subpass(0)
                .src_stage_mask(
                    vk::PipelineStageFlags::FRAGMENT_SHADER
                        | vk::PipelineStageFlags::TRANSFER
                        | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                        | depth_stages,
                )
                .dst_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT | depth_stages)
                .src_access_mask(
                    vk::AccessFlags::SHADER_READ
                        | vk::AccessFlags::TRANSFER_WRITE
                        | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                        | depth_write,
                )
                .dst_access_mask(
                    vk::AccessFlags::COLOR_ATTACHMENT_READ
                        | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                        | depth_read_write,
                ),
            vk::SubpassDependency::default()
                .src_subpass(0)
                .dst_subpass(vk::SUBPASS_EXTERNAL)
                .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT | depth_stages)
                .dst_stage_mask(
                    vk::PipelineStageFlags::TRANSFER
                        | vk::PipelineStageFlags::VERTEX_SHADER
                        | vk::PipelineStageFlags::FRAGMENT_SHADER,
                )
                .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE | depth_write)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::SHADER_READ),
        ];
        if dest_input {
            dependencies.push(
                vk::SubpassDependency::default()
                    .src_subpass(0)
                    .dst_subpass(0)
                    .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
                    .dst_stage_mask(
                        vk::PipelineStageFlags::FRAGMENT_SHADER
                            | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    )
                    .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                    .dst_access_mask(
                        vk::AccessFlags::INPUT_ATTACHMENT_READ
                            | vk::AccessFlags::COLOR_ATTACHMENT_READ
                            | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    )
                    .dependency_flags(vk::DependencyFlags::BY_REGION),
            );
        }
        let pass_info = vk::RenderPassCreateInfo::default()
            .attachments(&attachments)
            .subpasses(&subpasses)
            .dependencies(&dependencies);
        // SAFETY: pass_info and everything it borrows outlive the call.
        let pass = unsafe { d.create_render_pass(&pass_info, None) }?;
        self.state.passes_created += 1;
        let index = match self.state.render_passes.iter().position(set) {
            Some(index) => index,
            None => {
                self.state.render_passes.push(RenderPasses {
                    depth_format,
                    colour,
                    samples,
                    depth_only,
                    depthless,
                    passes: [[[[[[None; 2]; 2]; 2]; 2]; 2]; 2],
                });
                self.state.render_passes.len() - 1
            }
        };
        let passes = &mut self.state.render_passes[index];
        debug_assert!(
            passes.passes[variant[0]][variant[1]][variant[2]][variant[3]][variant[4]][variant[5]]
                .is_none()
        );
        passes.passes[variant[0]][variant[1]][variant[2]][variant[3]][variant[4]][variant[5]] =
            Some(pass);
        Ok(pass)
    }

    /// The scene's render passes, judged whole: whether a
    /// destination read or a live self window cuts the
    /// pass, the pass itself, and the resumed pass a cut
    /// resumes in. Returns the destination judgement with
    /// them, for the resource needs.
    pub(crate) fn scene_render_passes(
        &mut self,
        device: &Device,
        planned: &PlannedScene,
    ) -> Result<(bool, vk::RenderPass, Option<vk::RenderPass>), VulkanError> {
        // A multisampled composition load clears its samples
        // and seeds them inside the pass, so it takes the clear
        // variant; only a single-sample load loads its image.
        // Only a destination read the input attachment does
        // not serve splits the pass and pays the preserve
        // stores; an input-attachment scene draws in one
        // pass and discards what nothing later reads, as an
        // ordinary scene does.
        let needs_dest = !planned.dest_input && planned.draws.iter().any(|draw| draw.needs_dest);
        // A live self window cuts the pass before its
        // reader, as a destination copy does, and resumes
        // loading both attachments.
        let needs_cut = needs_dest
            || planned
                .draws
                .iter()
                .any(|draw| !draw.self_refills.is_empty());
        // A raw expansion samples the multisampled
        // attachment per sample after the pass, so its
        // samples must be stored, not discarded.
        let preserve = needs_cut || planned.expand.is_some();
        // A colour store no reader touches discards, but
        // only uncut: every segment of a cut stores, since
        // the resumed pass loads the colour the split left
        // and a later cut copies the attachment a resumed
        // segment ended. Preserve alone does not store a
        // single-sample colour, so the store is spelled.
        let colour_unread =
            colour_store_unread(planned.depth_only, planned.retain_colour, planned.readback);
        let render_pass = self.render_pass_preserving(
            device,
            planned.depth_format,
            planned.colour,
            planned.samples,
            (planned.start.loads() || !planned.self_start.is_empty()) && planned.samples == 1,
            planned.depth_load.is_some(),
            planned.depth_store.is_some() || planned.depth_sample_store.is_some(),
            preserve,
            planned.dest_input,
            planned.depth_only,
            planned.depth_unused,
            !colour_unread || needs_cut,
        )?;
        // The resumed pass after a cut loads the attachments
        // exactly as the split left them.
        let resume_pass = if needs_cut {
            Some(self.render_pass_preserving(
                device,
                planned.depth_format,
                planned.colour,
                planned.samples,
                true,
                true,
                planned.depth_store.is_some() || planned.depth_sample_store.is_some(),
                true,
                planned.dest_input,
                planned.depth_only,
                planned.depth_unused,
                true,
            )?)
        } else {
            None
        };
        Ok((needs_dest, render_pass, resume_pass))
    }
}
