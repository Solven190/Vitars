//! The guest plan and its attachments, written from zero
//! for the refounded renderer: what one judged guest scene
//! hands the recorder, and the pass and attachment images
//! that plan stands. Split from `guest_record` by
//! responsibility: this file spells the plan whole and
//! owns the cached pass spellings and attachment target
//! (colour at the plan's sample count resolving in-pass
//! where multisampled, depth-stencil beside it where the
//! plan stands one, operations from the `msaa` and
//! `state` judgements); `guest_record` records draws into
//! them. Retained surfaces, raw multisample grids and
//! depth load or store to guest memory are not spelled
//! here and refuse upstream by name.

use std::sync::Arc;

use ash::vk;

use super::super::msaa::{colour_attachments, sample_flag_word};
use super::super::state::{
    DepthAttachmentFacts, DepthFormat, JudgedState, LoadOp, StoreOp, depth_attachment,
};
use super::super::texture::SamplerState;
use super::{PlanRefusal, Recorder, RecorderError};

/// One bound texture as the texture plan judged it: the
/// texels to upload whole and the sampler spelling.
#[derive(Clone, Debug, PartialEq)]
pub struct GuestTexturePlan {
    pub width: u32,
    pub height: u32,
    pub texels: Vec<u8>,
    pub sampler: SamplerState,
}

/// One guest draw as every governed plan judged it.
/// `words` are the guest module's SPIR-V (both entries,
/// `vs_main` and `fs_main`); `vertices` is the packed row
/// stream with the zero vertex's row appended, so a
/// clamped index fetches it; the SA banks stand padded to
/// the range their declared lanes bind, empty where the
/// program declares none; `clip_block` is the 112-byte
/// block the clip fixup reads.
#[derive(Clone, Debug, PartialEq)]
pub struct GuestDrawPlan {
    pub words: Arc<[u32]>,
    /// `(location, offset)` per attribute, each a vec4
    /// float fetch in the packed row.
    pub attributes: Vec<(u32, u32)>,
    pub stride: u32,
    pub vertices: Vec<u8>,
    pub indices: Vec<u32>,
    pub vert_sa: Vec<u8>,
    pub frag_sa: Vec<u8>,
    pub clip_block: [u8; 112],
    pub texture: Option<GuestTexturePlan>,
    pub viewport: [f32; 4],
    pub scissor: [i32; 4],
    pub state: JudgedState,
}

/// The depth-stencil attachment one guest scene stands,
/// as judged whole: the chosen format and the guest clear
/// values the pass loads. No load or store to guest
/// memory: a retained depth surface is a later slice and
/// refuses upstream by name.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GuestDepthPlan {
    pub format: DepthFormat,
    pub clear_depth: f32,
    pub clear_stencil: u32,
}

/// One guest scene as judged whole: extent, clear, the
/// sample count the colour attachment rasterises at (one,
/// two or four, resolving in-pass where multisampled),
/// the depth-stencil attachment where any draw needs one,
/// and draws in submission order.
#[derive(Clone, Debug, PartialEq)]
pub struct GuestScenePlan {
    pub width: u32,
    pub height: u32,
    pub clear: [f32; 4],
    pub samples: u32,
    pub depth: Option<GuestDepthPlan>,
    pub draws: Vec<GuestDrawPlan>,
}

/// Most guest draws one scene records: the descriptor
/// pool is sized from the draw count, and a scene past
/// this refuses whole instead of growing it without
/// bound.
pub const MAX_GUEST_DRAWS: usize = 64;

/// Most guest pipelines the cache holds before clearing
/// whole between scenes.
pub const MAX_GUEST_PIPELINES: usize = 256;

/// Judge a guest plan whole before recording: extent
/// inside the device limit, every count exact, a sample
/// count the pass spells, and state the attachments
/// spell (depth or stencil state only where the depth
/// attachment stands, stencil only where its format has
/// the plane, a blend attachment present). The guest
/// judgement upstream already proved these; this check
/// is the recorder refusing a plan it cannot spell,
/// whoever built it.
pub fn judge_guest_plan(
    plan: &GuestScenePlan,
    max_image_dimension_2d: u32,
) -> Result<(), PlanRefusal> {
    if plan.width == 0
        || plan.height == 0
        || plan.width > max_image_dimension_2d
        || plan.height > max_image_dimension_2d
    {
        return Err(PlanRefusal::Extent);
    }
    if plan.draws.len() > MAX_GUEST_DRAWS {
        return Err(PlanRefusal::TooManyTextured);
    }
    if !plan.clear.iter().all(|value| value.is_finite()) {
        return Err(PlanRefusal::NonFinite);
    }
    if !matches!(plan.samples, 1 | 2 | 4) {
        return Err(PlanRefusal::GuestShape);
    }
    if let Some(depth) = &plan.depth
        && (!depth.clear_depth.is_finite() || !(0.0..=1.0).contains(&depth.clear_depth))
    {
        return Err(PlanRefusal::GuestShape);
    }
    for draw in &plan.draws {
        let state = &draw.state;
        let depth_spelled = match &plan.depth {
            Some(depth) => !state.stencil.test_enable || depth.format.has_stencil(),
            None => {
                !state.depth.test_enable && !state.depth.write_enable && !state.stencil.test_enable
            }
        };
        if !depth_spelled || state.blend.is_none() {
            return Err(PlanRefusal::GuestShape);
        }
        if draw.words.is_empty()
            || draw.stride == 0
            || draw.vertices.is_empty()
            || !draw.vertices.len().is_multiple_of(draw.stride as usize)
            || draw.indices.is_empty()
            || !draw.indices.len().is_multiple_of(3)
            || draw
                .attributes
                .iter()
                .any(|(_, offset)| u64::from(*offset) + 16 > u64::from(draw.stride))
            || draw.viewport.iter().any(|value| !value.is_finite())
            || draw.scissor[2] < 0
            || draw.scissor[3] < 0
        {
            return Err(PlanRefusal::GuestShape);
        }
        if let Some(texture) = &draw.texture {
            let wanted = u64::from(texture.width)
                .checked_mul(u64::from(texture.height))
                .and_then(|count| count.checked_mul(4));
            if texture.width == 0
                || texture.height == 0
                || wanted != Some(texture.texels.len() as u64)
            {
                return Err(PlanRefusal::TexelCount);
            }
        }
    }
    Ok(())
}

/// One guest pass spelling, cached by the attachments it
/// names: sample count and depth format decide it whole,
/// because the operations are judged the same every scene
/// (colour cleared and resolved or stored, depth cleared
/// and discarded).
pub(super) struct GuestPass {
    pub(super) samples: u32,
    pub(super) depth_format: Option<DepthFormat>,
    pub(super) pass: vk::RenderPass,
}

/// The cached guest attachments at one extent and shape,
/// recreated only when any of the three changes. The
/// resolve image stands only where multisampled and is
/// the picture read back; single-sample reads the colour
/// image itself.
pub(super) struct GuestTarget {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) samples: u32,
    pub(super) depth_format: Option<DepthFormat>,
    pub(super) colour: (vk::Image, vk::DeviceMemory, vk::ImageView),
    pub(super) resolve: Option<(vk::Image, vk::DeviceMemory, vk::ImageView)>,
    pub(super) depth: Option<(vk::Image, vk::DeviceMemory, vk::ImageView)>,
    pub(super) framebuffer: vk::Framebuffer,
    pub(super) readback: vk::Buffer,
    pub(super) readback_memory: vk::DeviceMemory,
}

fn load_op(op: LoadOp) -> vk::AttachmentLoadOp {
    match op {
        LoadOp::Load => vk::AttachmentLoadOp::LOAD,
        LoadOp::Clear => vk::AttachmentLoadOp::CLEAR,
        LoadOp::DontCare => vk::AttachmentLoadOp::DONT_CARE,
    }
}

fn store_op(op: StoreOp) -> vk::AttachmentStoreOp {
    match op {
        StoreOp::Store => vk::AttachmentStoreOp::STORE,
        StoreOp::DontCare => vk::AttachmentStoreOp::DONT_CARE,
    }
}

/// One sample-count flag word as the mask the `msaa`
/// judgement reads: one bit per count, bit `count`.
fn count_mask(flags: vk::SampleCountFlags) -> u32 {
    let mut mask = 0;
    for (flag, count) in [
        (vk::SampleCountFlags::TYPE_1, 1),
        (vk::SampleCountFlags::TYPE_2, 2),
        (vk::SampleCountFlags::TYPE_4, 4),
    ] {
        if flags.contains(flag) {
            mask |= 1 << count;
        }
    }
    mask
}

impl Recorder {
    /// Whether one depth format attaches at `samples` on
    /// this device: the attachment feature, and the count
    /// the image query carries where multisampled. The
    /// guest judgement chooses among the offered formats;
    /// this only reads the device.
    pub(crate) fn depth_format_offered(&self, format: DepthFormat, samples: u32) -> bool {
        let vk_format = vk::Format::from_raw(format.word() as i32);
        let features = unsafe {
            self.instance
                .get_physical_device_format_properties(self.physical, vk_format)
        }
        .optimal_tiling_features;
        features.contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT)
            && (samples == 1
                || self
                    .image_sample_counts(vk_format, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
                    .is_some_and(|mask| mask & (1 << samples) != 0))
    }

    /// The counts the colour format attaches at, as the
    /// mask `msaa::judge_framebuffer` reads, or `None`
    /// where the device cannot attach it at all.
    pub(crate) fn colour_sample_counts(&self) -> Option<u32> {
        self.image_sample_counts(super::FORMAT, vk::ImageUsageFlags::COLOR_ATTACHMENT)
    }

    /// The framebuffer sample-count masks (colour, depth,
    /// stencil) the device limits name, in the same mask
    /// spelling.
    pub(crate) fn framebuffer_sample_counts(&self) -> (u32, u32, u32) {
        self.framebuffer_counts
    }

    fn image_sample_counts(&self, format: vk::Format, usage: vk::ImageUsageFlags) -> Option<u32> {
        let properties = unsafe {
            self.instance.get_physical_device_image_format_properties(
                self.physical,
                format,
                vk::ImageType::TYPE_2D,
                vk::ImageTiling::OPTIMAL,
                usage,
                vk::ImageCreateFlags::empty(),
            )
        }
        .ok()?;
        Some(count_mask(properties.sample_counts))
    }

    /// The guest pass for one plan shape, created once
    /// and cached: colour at the plan's count resolving
    /// in-pass where multisampled, depth beside it where
    /// the plan stands one, operations from the `msaa`
    /// and `state` judgements (cleared, nothing loaded,
    /// samples and depth discarded after the pass, the
    /// resolved or single-sample colour stored).
    fn guest_pass(&mut self, plan: &GuestScenePlan) -> Result<vk::RenderPass, RecorderError> {
        let depth_format = plan.depth.map(|depth| depth.format);
        if let Some(held) = self
            .guest_passes
            .iter()
            .find(|held| held.samples == plan.samples && held.depth_format == depth_format)
        {
            return Ok(held.pass);
        }
        let colour = colour_attachments(
            plan.samples,
            false,
            true,
            false,
            false,
            depth_format.is_none(),
        )
        .expect("colour pass");
        let depth_ops = depth_attachment(&DepthAttachmentFacts {
            depth_only: false,
            depthless: depth_format.is_none(),
            load_depth: false,
            store_depth: false,
            preserve: false,
        });
        let samples = vk::SampleCountFlags::from_raw(sample_flag_word(plan.samples));
        let mut attachments = vec![
            vk::AttachmentDescription::default()
                .format(super::FORMAT)
                .samples(samples)
                .load_op(load_op(colour.colour.load))
                .store_op(store_op(colour.colour.store))
                .stencil_load_op(load_op(colour.colour.stencil_load))
                .stencil_store_op(store_op(colour.colour.stencil_store))
                .initial_layout(if colour.colour.initial_attachment_layout {
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
                } else {
                    vk::ImageLayout::UNDEFINED
                })
                .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
        ];
        if let (Some(format), Some(ops)) = (depth_format, depth_ops) {
            attachments.push(
                vk::AttachmentDescription::default()
                    .format(vk::Format::from_raw(format.word() as i32))
                    .samples(samples)
                    .load_op(load_op(ops.load))
                    .store_op(store_op(ops.store))
                    .stencil_load_op(load_op(ops.stencil_load))
                    .stencil_store_op(store_op(ops.stencil_store))
                    .initial_layout(if ops.initial_attachment_layout {
                        vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                    } else {
                        vk::ImageLayout::UNDEFINED
                    })
                    .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
            );
        }
        if let Some(resolve) = colour.resolve {
            debug_assert_eq!(resolve.index as usize, attachments.len());
            attachments.push(
                vk::AttachmentDescription::default()
                    .format(super::FORMAT)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .load_op(load_op(resolve.ops.load))
                    .store_op(store_op(resolve.ops.store))
                    .stencil_load_op(load_op(resolve.ops.stencil_load))
                    .stencil_store_op(store_op(resolve.ops.stencil_store))
                    .initial_layout(vk::ImageLayout::UNDEFINED)
                    .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
            );
        }
        let colour_ref = [vk::AttachmentReference {
            attachment: 0,
            layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        }];
        let depth_ref = vk::AttachmentReference {
            attachment: 1,
            layout: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        };
        let resolve_ref = [vk::AttachmentReference {
            attachment: attachments.len() as u32 - 1,
            layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        }];
        let mut subpass = vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&colour_ref);
        if depth_format.is_some() {
            subpass = subpass.depth_stencil_attachment(&depth_ref);
        }
        if colour.resolve.is_some() {
            subpass = subpass.resolve_attachments(&resolve_ref);
        }
        let pass = unsafe {
            self.device.create_render_pass(
                &vk::RenderPassCreateInfo::default()
                    .attachments(&attachments)
                    .subpasses(&[subpass]),
                None,
            )
        }?;
        self.guest_passes.push(GuestPass {
            samples: plan.samples,
            depth_format,
            pass,
        });
        Ok(pass)
    }

    fn guest_image(
        &self,
        format: vk::Format,
        width: u32,
        height: u32,
        samples: u32,
        usage: vk::ImageUsageFlags,
        aspect: vk::ImageAspectFlags,
    ) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageView), RecorderError> {
        let image = unsafe {
            self.device.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::from_raw(sample_flag_word(samples)))
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(usage)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )
        }?;
        let memory = match self.allocate(
            unsafe { self.device.get_image_memory_requirements(image) },
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        ) {
            Ok(memory) => memory,
            Err(why) => {
                unsafe { self.device.destroy_image(image, None) };
                return Err(why);
            }
        };
        let bound =
            unsafe { self.device.bind_image_memory(image, memory, 0) }.and_then(|()| unsafe {
                self.device.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(format)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: aspect,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        }),
                    None,
                )
            });
        match bound {
            Ok(view) => Ok((image, memory, view)),
            Err(why) => {
                unsafe {
                    self.device.destroy_image(image, None);
                    self.device.free_memory(memory, None);
                }
                Err(why.into())
            }
        }
    }

    pub(super) fn destroy_guest_image(&self, image: (vk::Image, vk::DeviceMemory, vk::ImageView)) {
        unsafe {
            self.device.destroy_image_view(image.2, None);
            self.device.destroy_image(image.0, None);
            self.device.free_memory(image.1, None);
        }
    }

    pub(super) fn destroy_guest_target(&self, target: GuestTarget) {
        unsafe {
            self.device.destroy_framebuffer(target.framebuffer, None);
            self.device.destroy_buffer(target.readback, None);
            self.device.free_memory(target.readback_memory, None);
        }
        self.destroy_guest_image(target.colour);
        if let Some(resolve) = target.resolve {
            self.destroy_guest_image(resolve);
        }
        if let Some(depth) = target.depth {
            self.destroy_guest_image(depth);
        }
    }

    /// The guest attachments for one plan, cached at its
    /// extent and shape; the pass they framebuffer
    /// against comes back beside them.
    pub(super) fn ensure_guest_target(
        &mut self,
        plan: &GuestScenePlan,
    ) -> Result<vk::RenderPass, RecorderError> {
        let pass = self.guest_pass(plan)?;
        let depth_format = plan.depth.map(|depth| depth.format);
        if self.guest_target.as_ref().is_some_and(|target| {
            target.width == plan.width
                && target.height == plan.height
                && target.samples == plan.samples
                && target.depth_format == depth_format
        }) {
            return Ok(pass);
        }
        if let Some(target) = self.guest_target.take() {
            self.destroy_guest_target(target);
        }
        let (width, height) = (plan.width, plan.height);
        let colour = self.guest_image(
            super::FORMAT,
            width,
            height,
            plan.samples,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
            vk::ImageAspectFlags::COLOR,
        )?;
        let resolve = if plan.samples > 1 {
            match self.guest_image(
                super::FORMAT,
                width,
                height,
                1,
                vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
                vk::ImageAspectFlags::COLOR,
            ) {
                Ok(image) => Some(image),
                Err(why) => {
                    self.destroy_guest_image(colour);
                    return Err(why);
                }
            }
        } else {
            None
        };
        let depth = match depth_format {
            None => None,
            Some(format) => match self.guest_image(
                vk::Format::from_raw(format.word() as i32),
                width,
                height,
                plan.samples,
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
                vk::ImageAspectFlags::from_raw(format.aspect_word()),
            ) {
                Ok(image) => Some(image),
                Err(why) => {
                    self.destroy_guest_image(colour);
                    if let Some(resolve) = resolve {
                        self.destroy_guest_image(resolve);
                    }
                    return Err(why);
                }
            },
        };
        let mut views = vec![colour.2];
        if let Some(depth) = &depth {
            views.push(depth.2);
        }
        if let Some(resolve) = &resolve {
            views.push(resolve.2);
        }
        let framebuffer = unsafe {
            self.device.create_framebuffer(
                &vk::FramebufferCreateInfo::default()
                    .render_pass(pass)
                    .attachments(&views)
                    .width(width)
                    .height(height)
                    .layers(1),
                None,
            )
        };
        let built = framebuffer.and_then(|framebuffer| {
            match self.host_buffer(
                u64::from(width) * u64::from(height) * 4,
                vk::BufferUsageFlags::TRANSFER_DST,
            ) {
                Ok(readback) => Ok((framebuffer, readback)),
                Err(why) => {
                    unsafe { self.device.destroy_framebuffer(framebuffer, None) };
                    Err(match why {
                        RecorderError::Vulkan(result) => result,
                        _ => vk::Result::ERROR_INITIALIZATION_FAILED,
                    })
                }
            }
        });
        let (framebuffer, (readback, readback_memory)) = match built {
            Ok(built) => built,
            Err(why) => {
                self.destroy_guest_image(colour);
                if let Some(resolve) = resolve {
                    self.destroy_guest_image(resolve);
                }
                if let Some(depth) = depth {
                    self.destroy_guest_image(depth);
                }
                return Err(why.into());
            }
        };
        self.guest_target = Some(GuestTarget {
            width,
            height,
            samples: plan.samples,
            depth_format,
            colour,
            resolve,
            depth,
            framebuffer,
            readback,
            readback_memory,
        });
        Ok(pass)
    }
}
