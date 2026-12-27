//! Guest scene recording over the recorder, written from
//! zero for the refounded renderer: the ash half of guest
//! submission. `guest` judges one eligible guest scene
//! whole and hands this file a [`GuestScenePlan`]; this
//! file, as a child of `recorder`, is still the only place
//! Vulkan objects are created, and it records the plan
//! exactly as judged: guest SPIR-V words from the shader
//! plan, the packed vertex row and clamped indices from
//! the vertex plan, the uploaded texels and sampler from
//! the texture plan, and the pipeline state from the state
//! plan. Nothing is re-judged here beyond the plan's own
//! consistency, and a plan that fails that check records
//! nothing.
//!
//! Pipelines cache by the words' identity beside every
//! state word creation bakes, so a repeated scene rebinds
//! instead of rebuilding; descriptor sets, uniform buffers
//! and geometry are per-scene and die after the fence, as
//! the spelled-shape path's objects do. One scene in
//! flight is still the honest shape: the frame slot in
//! `guest` governs the submission, and pipelining joins
//! when present and chain finish wire.

use std::sync::Arc;

use ash::vk;

use super::super::shader::{BindingShape, DescriptorKind, Stage, guest_bindings};
use super::super::state::JudgedState;
use super::super::texture::{AddressMode, SamplerState};
use super::{PlanRefusal, Recorder, RecorderError, colour_range};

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

/// One guest scene as judged whole: extent, clear and
/// draws in submission order.
#[derive(Clone, Debug, PartialEq)]
pub struct GuestScenePlan {
    pub width: u32,
    pub height: u32,
    pub clear: [f32; 4],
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
/// inside the device limit, every count exact, and the
/// state the colour-only pass can spell (no depth or
/// stencil test, a blend attachment present). The guest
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
    for draw in &plan.draws {
        let state = &draw.state;
        if state.depth.test_enable
            || state.depth.write_enable
            || state.stencil.test_enable
            || state.blend.is_none()
            || state.colour_masked_off
        {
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

/// One cached guest pipeline with the set layouts it was
/// created against. The words' `Arc` stands in the entry
/// so the identity key can never name freed words.
pub(super) struct GuestPipeline {
    key: GuestPipelineKey,
    pub(super) words: Arc<[u32]>,
    pub(super) set_layouts: [vk::DescriptorSetLayout; 4],
    pub(super) layout: vk::PipelineLayout,
    pub(super) pipeline: vk::Pipeline,
}

#[derive(Clone, PartialEq, Eq)]
struct GuestPipelineKey {
    words_at: usize,
    words_len: usize,
    vert_sa: bool,
    frag_sa: bool,
    textured: bool,
    stride: u32,
    attributes: Vec<(u32, u32)>,
    cull_word: u32,
    clamp_enable: bool,
    blend_enable: bool,
    blend_words: [u32; 6],
    write_mask: u32,
}

impl GuestPipelineKey {
    fn of(draw: &GuestDrawPlan) -> Self {
        let blend = draw.state.blend.expect("judged plan");
        Self {
            words_at: draw.words.as_ptr() as usize,
            words_len: draw.words.len(),
            vert_sa: !draw.vert_sa.is_empty(),
            frag_sa: !draw.frag_sa.is_empty(),
            textured: draw.texture.is_some(),
            stride: draw.stride,
            attributes: draw.attributes.clone(),
            cull_word: draw.state.cull.word(),
            clamp_enable: draw.state.depth.clamp_enable,
            blend_enable: blend.enable,
            blend_words: draw.state.blend_words(),
            write_mask: blend.write_mask,
        }
    }
}

/// One draw's per-scene objects; all die after the fence.
struct GuestObjects {
    pipeline: usize,
    sets: [vk::DescriptorSet; 4],
    buffers: Vec<(vk::Buffer, vk::DeviceMemory)>,
    geometry: vk::Buffer,
    texture: Option<GuestTextureObjects>,
}

struct GuestTextureObjects {
    image: vk::Image,
    image_memory: vk::DeviceMemory,
    view: vk::ImageView,
    staging: vk::Buffer,
    staging_memory: vk::DeviceMemory,
    sampler: vk::Sampler,
}

fn address_mode(mode: AddressMode) -> vk::SamplerAddressMode {
    match mode {
        AddressMode::Repeat => vk::SamplerAddressMode::REPEAT,
        AddressMode::MirroredRepeat => vk::SamplerAddressMode::MIRRORED_REPEAT,
        AddressMode::ClampToEdge => vk::SamplerAddressMode::CLAMP_TO_EDGE,
        AddressMode::MirrorClampToEdge => vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
        AddressMode::ClampToBorder => vk::SamplerAddressMode::CLAMP_TO_BORDER,
    }
}

impl Recorder {
    /// Guest pipelines held in the cache, for the log and
    /// the speed shape: a repeated scene must not rebuild.
    pub fn guest_pipelines_cached(&self) -> usize {
        self.guest_pipelines.len()
    }

    fn guest_pipeline(&mut self, draw: &GuestDrawPlan) -> Result<usize, RecorderError> {
        // The cache is bounded: at the cap it clears whole
        // between scenes (execution is synchronous, so no
        // recorded work reads a cleared pipeline).
        if self.guest_pipelines.len() >= MAX_GUEST_PIPELINES {
            for entry in self.guest_pipelines.drain(..) {
                unsafe {
                    self.device.destroy_pipeline(entry.pipeline, None);
                    self.device.destroy_pipeline_layout(entry.layout, None);
                    for set_layout in entry.set_layouts {
                        self.device.destroy_descriptor_set_layout(set_layout, None);
                    }
                }
            }
        }
        let key = GuestPipelineKey::of(draw);
        if let Some(at) = self
            .guest_pipelines
            .iter()
            .position(|entry| entry.key == key && entry.words == draw.words)
        {
            return Ok(at);
        }
        // The binding layout the shader plan spells: SA
        // sets where lanes stand, one sampler pair where a
        // texture binds, the clip set always. Plain (not
        // dynamic) descriptors: sets are per-scene here.
        let bindings = guest_bindings(&BindingShape {
            vertex_sa_lanes: u32::from(!draw.vert_sa.is_empty()),
            fragment_sa_lanes: u32::from(!draw.frag_sa.is_empty()),
            mem_windows: [None, None],
            fragment_samplers: usize::from(draw.texture.is_some()),
            vertex_samplers: 0,
            needs_dest: false,
            dest_input: false,
            max_uniform_dynamic: 0,
            max_storage_dynamic: 0,
        });
        let mut set_layouts = [vk::DescriptorSetLayout::null(); 4];
        for (set, spelled) in bindings.sets.iter().enumerate() {
            let vk_bindings: Vec<vk::DescriptorSetLayoutBinding> = spelled
                .iter()
                .map(|binding| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(binding.binding)
                        .descriptor_type(match binding.kind {
                            DescriptorKind::Uniform | DescriptorKind::UniformDynamic => {
                                vk::DescriptorType::UNIFORM_BUFFER
                            }
                            DescriptorKind::Storage | DescriptorKind::StorageDynamic => {
                                vk::DescriptorType::STORAGE_BUFFER
                            }
                            DescriptorKind::SampledImage => vk::DescriptorType::SAMPLED_IMAGE,
                            DescriptorKind::Sampler => vk::DescriptorType::SAMPLER,
                            DescriptorKind::InputAttachment => vk::DescriptorType::INPUT_ATTACHMENT,
                        })
                        .descriptor_count(1)
                        .stage_flags(match binding.stage {
                            Stage::Vertex => vk::ShaderStageFlags::VERTEX,
                            Stage::Fragment => vk::ShaderStageFlags::FRAGMENT,
                            Stage::Both => {
                                vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT
                            }
                        })
                })
                .collect();
            set_layouts[set] = unsafe {
                self.device.create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&vk_bindings),
                    None,
                )
            }?;
        }
        // From here a failure destroys what this build made
        // on the way out; the cache only ever holds whole
        // pipelines.
        let destroy_layouts = |recorder: &Self, layout: vk::PipelineLayout| unsafe {
            if layout != vk::PipelineLayout::null() {
                recorder.device.destroy_pipeline_layout(layout, None);
            }
            for set_layout in set_layouts {
                if set_layout != vk::DescriptorSetLayout::null() {
                    recorder
                        .device
                        .destroy_descriptor_set_layout(set_layout, None);
                }
            }
        };
        let layout = match unsafe {
            self.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts),
                None,
            )
        } {
            Ok(layout) => layout,
            Err(why) => {
                destroy_layouts(self, vk::PipelineLayout::null());
                return Err(why.into());
            }
        };
        let module = match unsafe {
            self.device.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(&draw.words),
                None,
            )
        } {
            Ok(module) => module,
            Err(why) => {
                destroy_layouts(self, layout);
                return Err(why.into());
            }
        };
        let blend = draw.state.blend.expect("judged plan");
        let bindings_in = [vk::VertexInputBindingDescription::default()
            .binding(0)
            .stride(draw.stride)
            .input_rate(vk::VertexInputRate::VERTEX)];
        let attributes: Vec<vk::VertexInputAttributeDescription> = draw
            .attributes
            .iter()
            .map(|(location, offset)| {
                vk::VertexInputAttributeDescription::default()
                    .location(*location)
                    .binding(0)
                    .format(vk::Format::R32G32B32A32_SFLOAT)
                    .offset(*offset)
            })
            .collect();
        let created = unsafe {
            self.device.create_graphics_pipelines(
                vk::PipelineCache::null(),
                &[vk::GraphicsPipelineCreateInfo::default()
                    .stages(&[
                        vk::PipelineShaderStageCreateInfo::default()
                            .stage(vk::ShaderStageFlags::VERTEX)
                            .module(module)
                            .name(c"vs_main"),
                        vk::PipelineShaderStageCreateInfo::default()
                            .stage(vk::ShaderStageFlags::FRAGMENT)
                            .module(module)
                            .name(c"fs_main"),
                    ])
                    .vertex_input_state(
                        &vk::PipelineVertexInputStateCreateInfo::default()
                            .vertex_binding_descriptions(&bindings_in)
                            .vertex_attribute_descriptions(&attributes),
                    )
                    .input_assembly_state(
                        &vk::PipelineInputAssemblyStateCreateInfo::default()
                            .topology(vk::PrimitiveTopology::TRIANGLE_LIST),
                    )
                    .viewport_state(
                        &vk::PipelineViewportStateCreateInfo::default()
                            .viewport_count(1)
                            .scissor_count(1),
                    )
                    .dynamic_state(
                        &vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&[
                            vk::DynamicState::VIEWPORT,
                            vk::DynamicState::SCISSOR,
                        ]),
                    )
                    .rasterization_state(
                        &vk::PipelineRasterizationStateCreateInfo::default()
                            .depth_clamp_enable(draw.state.depth.clamp_enable)
                            .polygon_mode(vk::PolygonMode::FILL)
                            .cull_mode(vk::CullModeFlags::from_raw(draw.state.cull.word()))
                            .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
                            .line_width(1.0),
                    )
                    .multisample_state(
                        &vk::PipelineMultisampleStateCreateInfo::default()
                            .rasterization_samples(vk::SampleCountFlags::TYPE_1),
                    )
                    .color_blend_state(
                        &vk::PipelineColorBlendStateCreateInfo::default().attachments(&[
                            vk::PipelineColorBlendAttachmentState::default()
                                .blend_enable(blend.enable)
                                .src_color_blend_factor(vk::BlendFactor::from_raw(
                                    blend.colour.src.word() as i32,
                                ))
                                .dst_color_blend_factor(vk::BlendFactor::from_raw(
                                    blend.colour.dst.word() as i32,
                                ))
                                .color_blend_op(
                                    vk::BlendOp::from_raw(blend.colour.op.word() as i32),
                                )
                                .src_alpha_blend_factor(vk::BlendFactor::from_raw(
                                    blend.alpha.src.word() as i32,
                                ))
                                .dst_alpha_blend_factor(vk::BlendFactor::from_raw(
                                    blend.alpha.dst.word() as i32,
                                ))
                                .alpha_blend_op(vk::BlendOp::from_raw(blend.alpha.op.word() as i32))
                                .color_write_mask(vk::ColorComponentFlags::from_raw(
                                    blend.write_mask,
                                )),
                        ]),
                    )
                    .layout(layout)
                    .render_pass(self.render_pass)],
                None,
            )
        };
        unsafe { self.device.destroy_shader_module(module, None) };
        let pipeline = match created {
            Ok(pipelines) => pipelines[0],
            Err((pipelines, why)) => {
                for pipeline in pipelines {
                    if pipeline != vk::Pipeline::null() {
                        unsafe { self.device.destroy_pipeline(pipeline, None) };
                    }
                }
                destroy_layouts(self, layout);
                return Err(why.into());
            }
        };
        self.guest_pipelines.push(GuestPipeline {
            key,
            words: draw.words.clone(),
            set_layouts,
            layout,
            pipeline,
        });
        Ok(self.guest_pipelines.len() - 1)
    }

    fn guest_texture(&self, plan: &GuestTexturePlan) -> Result<GuestTextureObjects, RecorderError> {
        let (staging, staging_memory) =
            self.host_buffer(plan.texels.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC)?;
        self.write_host(staging_memory, &plan.texels)?;
        let image = unsafe {
            self.device.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(super::FORMAT)
                    .extent(vk::Extent3D {
                        width: plan.width,
                        height: plan.height,
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )
        }?;
        let image_memory = self.allocate(
            unsafe { self.device.get_image_memory_requirements(image) },
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        unsafe { self.device.bind_image_memory(image, image_memory, 0) }?;
        let view = unsafe {
            self.device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(super::FORMAT)
                    .subresource_range(colour_range()),
                None,
            )
        }?;
        let sampler = plan.sampler;
        let filter = |linear: bool| {
            if linear {
                vk::Filter::LINEAR
            } else {
                vk::Filter::NEAREST
            }
        };
        let vk_sampler = unsafe {
            self.device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(filter(sampler.mag_linear))
                    .min_filter(filter(sampler.min_linear))
                    .mipmap_mode(if sampler.mip_linear {
                        vk::SamplerMipmapMode::LINEAR
                    } else {
                        vk::SamplerMipmapMode::NEAREST
                    })
                    .address_mode_u(address_mode(sampler.addr_u))
                    .address_mode_v(address_mode(sampler.addr_v))
                    .address_mode_w(vk::SamplerAddressMode::REPEAT)
                    .min_lod(sampler.lod_min as f32)
                    .max_lod(f32::from_bits(sampler.max_lod_bits))
                    .border_color(vk::BorderColor::FLOAT_TRANSPARENT_BLACK),
                None,
            )
        }?;
        Ok(GuestTextureObjects {
            image,
            image_memory,
            view,
            staging,
            staging_memory,
            sampler: vk_sampler,
        })
    }

    fn destroy_guest_texture(&self, texture: GuestTextureObjects) {
        unsafe {
            self.device.destroy_sampler(texture.sampler, None);
            self.device.destroy_image_view(texture.view, None);
            self.device.destroy_image(texture.image, None);
            self.device.free_memory(texture.image_memory, None);
            self.device.destroy_buffer(texture.staging, None);
            self.device.free_memory(texture.staging_memory, None);
        }
    }

    /// Record one judged guest scene into the command pair,
    /// submit it behind the fence and read the picture back
    /// exact. A refused plan records and submits nothing.
    pub fn execute_guest(&mut self, plan: &GuestScenePlan) -> Result<Vec<u8>, RecorderError> {
        judge_guest_plan(plan, self.max_image_dimension_2d).map_err(RecorderError::Refused)?;
        self.ensure_target(plan.width, plan.height)?;

        let draws = plan.draws.len() as u32;
        let pool = unsafe {
            self.device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets((draws * 4).max(1))
                    .pool_sizes(&[
                        vk::DescriptorPoolSize {
                            ty: vk::DescriptorType::UNIFORM_BUFFER,
                            descriptor_count: (draws * 3).max(1),
                        },
                        vk::DescriptorPoolSize {
                            ty: vk::DescriptorType::SAMPLED_IMAGE,
                            descriptor_count: draws.max(1),
                        },
                        vk::DescriptorPoolSize {
                            ty: vk::DescriptorType::SAMPLER,
                            descriptor_count: draws.max(1),
                        },
                    ]),
                None,
            )
        }?;

        let mut objects: Vec<GuestObjects> = Vec::new();
        let mut built = Ok(());
        for draw in &plan.draws {
            match self.guest_objects(pool, draw) {
                Ok(built_draw) => objects.push(built_draw),
                Err(why) => {
                    built = Err(why);
                    break;
                }
            }
        }
        let outcome = built.and_then(|()| self.record_guest(plan, &objects));
        if outcome.is_err() {
            unsafe {
                let _ = self.device.device_wait_idle();
            }
        }
        for object in objects {
            if let Some(texture) = object.texture {
                self.destroy_guest_texture(texture);
            }
            for (buffer, memory) in object.buffers {
                unsafe {
                    self.device.destroy_buffer(buffer, None);
                    self.device.free_memory(memory, None);
                }
            }
        }
        unsafe {
            self.device.destroy_descriptor_pool(pool, None);
            let _ = self
                .device
                .reset_command_buffer(self.prerender, vk::CommandBufferResetFlags::empty());
            let _ = self
                .device
                .reset_command_buffer(self.render, vk::CommandBufferResetFlags::empty());
            let _ = self.device.reset_fences(&[self.fence]);
        }
        let pixels = outcome?;
        self.scenes_executed += 1;
        self.draws_executed += plan.draws.len() as u64;
        Ok(pixels)
    }

    fn guest_objects(
        &mut self,
        pool: vk::DescriptorPool,
        draw: &GuestDrawPlan,
    ) -> Result<GuestObjects, RecorderError> {
        let pipeline = self.guest_pipeline(draw)?;
        let set_layouts = self.guest_pipelines[pipeline].set_layouts;
        let sets: [vk::DescriptorSet; 4] = unsafe {
            self.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&set_layouts),
            )
        }?
        .try_into()
        .expect("four sets");
        let mut buffers = Vec::new();
        let mut uniform =
            |recorder: &Self, set: vk::DescriptorSet, bytes: &[u8]| -> Result<(), RecorderError> {
                if bytes.is_empty() {
                    return Ok(());
                }
                let (buffer, memory) = recorder
                    .host_buffer(bytes.len() as u64, vk::BufferUsageFlags::UNIFORM_BUFFER)?;
                buffers.push((buffer, memory));
                recorder.write_host(memory, bytes)?;
                let info = [vk::DescriptorBufferInfo::default()
                    .buffer(buffer)
                    .offset(0)
                    .range(bytes.len() as u64)];
                unsafe {
                    recorder.device.update_descriptor_sets(
                        &[vk::WriteDescriptorSet::default()
                            .dst_set(set)
                            .dst_binding(0)
                            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                            .buffer_info(&info)],
                        &[],
                    );
                }
                Ok(())
            };
        uniform(self, sets[0], &draw.vert_sa)?;
        uniform(self, sets[1], &draw.frag_sa)?;
        uniform(self, sets[3], &draw.clip_block)?;
        // Geometry: packed vertices then indices in one host
        // buffer; the index offset is the vertex byte count,
        // four-aligned by the row stride judgement.
        let mut geometry = draw.vertices.clone();
        for index in &draw.indices {
            geometry.extend_from_slice(&index.to_le_bytes());
        }
        let (buffer, memory) = self.host_buffer(
            geometry.len() as u64,
            vk::BufferUsageFlags::VERTEX_BUFFER | vk::BufferUsageFlags::INDEX_BUFFER,
        )?;
        self.write_host(memory, &geometry)?;
        buffers.push((buffer, memory));
        let geometry = buffer;

        let texture = match &draw.texture {
            None => None,
            Some(plan) => {
                let objects = self.guest_texture(plan)?;
                let image_info = [vk::DescriptorImageInfo::default()
                    .image_view(objects.view)
                    .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
                let sampler_info = [vk::DescriptorImageInfo::default().sampler(objects.sampler)];
                unsafe {
                    self.device.update_descriptor_sets(
                        &[
                            vk::WriteDescriptorSet::default()
                                .dst_set(sets[2])
                                .dst_binding(0)
                                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                                .image_info(&image_info),
                            vk::WriteDescriptorSet::default()
                                .dst_set(sets[2])
                                .dst_binding(1)
                                .descriptor_type(vk::DescriptorType::SAMPLER)
                                .image_info(&sampler_info),
                        ],
                        &[],
                    );
                }
                Some(objects)
            }
        };
        Ok(GuestObjects {
            pipeline,
            sets,
            buffers,
            geometry,
            texture,
        })
    }

    fn record_guest(
        &mut self,
        plan: &GuestScenePlan,
        objects: &[GuestObjects],
    ) -> Result<Vec<u8>, RecorderError> {
        let target = self.target.as_ref().expect("target ensured");
        let (width, height) = (plan.width, plan.height);
        let barrier = |image: vk::Image, from: vk::ImageLayout, to: vk::ImageLayout| {
            vk::ImageMemoryBarrier::default()
                .old_layout(from)
                .new_layout(to)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(colour_range())
        };
        self.scene.begin()?;
        let recorded = (|| -> Result<(), RecorderError> {
            unsafe {
                self.device
                    .begin_command_buffer(self.prerender, &vk::CommandBufferBeginInfo::default())?;
                for (draw, object) in plan.draws.iter().zip(objects) {
                    let (Some(texture_plan), Some(texture)) = (&draw.texture, &object.texture)
                    else {
                        continue;
                    };
                    self.device.cmd_pipeline_barrier(
                        self.prerender,
                        vk::PipelineStageFlags::TOP_OF_PIPE,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[barrier(
                            texture.image,
                            vk::ImageLayout::UNDEFINED,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        )
                        .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)],
                    );
                    self.device.cmd_copy_buffer_to_image(
                        self.prerender,
                        texture.staging,
                        texture.image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &[vk::BufferImageCopy::default()
                            .image_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: 0,
                                base_array_layer: 0,
                                layer_count: 1,
                            })
                            .image_extent(vk::Extent3D {
                                width: texture_plan.width,
                                height: texture_plan.height,
                                depth: 1,
                            })],
                    );
                    self.device.cmd_pipeline_barrier(
                        self.prerender,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::FRAGMENT_SHADER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[barrier(
                            texture.image,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        )
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)],
                    );
                    self.scene.note_prerender_op()?;
                }
                self.device.cmd_pipeline_barrier(
                    self.prerender,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[barrier(
                        target.image,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    )
                    .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)],
                );
                self.device.end_command_buffer(self.prerender)?;
            }
            self.scene.note_prerender_op()?;
            self.scene.finish_prerender()?;
            unsafe {
                self.device
                    .begin_command_buffer(self.render, &vk::CommandBufferBeginInfo::default())?;
                self.device.cmd_begin_render_pass(
                    self.render,
                    &vk::RenderPassBeginInfo::default()
                        .render_pass(self.render_pass)
                        .framebuffer(target.framebuffer)
                        .render_area(vk::Rect2D {
                            offset: vk::Offset2D { x: 0, y: 0 },
                            extent: vk::Extent2D { width, height },
                        })
                        .clear_values(&[vk::ClearValue {
                            color: vk::ClearColorValue {
                                float32: plan.clear,
                            },
                        }]),
                    vk::SubpassContents::INLINE,
                );
            }
            self.scene.begin_pass()?;
            for (draw, object) in plan.draws.iter().zip(objects) {
                let entry = &self.guest_pipelines[object.pipeline];
                let geometry = object.geometry;
                unsafe {
                    self.device.cmd_set_viewport(
                        self.render,
                        0,
                        &[vk::Viewport {
                            x: draw.viewport[0],
                            y: draw.viewport[1],
                            width: draw.viewport[2],
                            height: draw.viewport[3],
                            min_depth: 0.0,
                            max_depth: 1.0,
                        }],
                    );
                    self.device.cmd_set_scissor(
                        self.render,
                        0,
                        &[vk::Rect2D {
                            offset: vk::Offset2D {
                                x: draw.scissor[0],
                                y: draw.scissor[1],
                            },
                            extent: vk::Extent2D {
                                width: draw.scissor[2] as u32,
                                height: draw.scissor[3] as u32,
                            },
                        }],
                    );
                    self.device.cmd_bind_pipeline(
                        self.render,
                        vk::PipelineBindPoint::GRAPHICS,
                        entry.pipeline,
                    );
                    self.device.cmd_bind_descriptor_sets(
                        self.render,
                        vk::PipelineBindPoint::GRAPHICS,
                        entry.layout,
                        0,
                        &object.sets,
                        &[],
                    );
                    self.device
                        .cmd_bind_vertex_buffers(self.render, 0, &[geometry], &[0]);
                    self.device.cmd_bind_index_buffer(
                        self.render,
                        geometry,
                        draw.vertices.len() as u64,
                        vk::IndexType::UINT32,
                    );
                    self.device.cmd_draw_indexed(
                        self.render,
                        draw.indices.len() as u32,
                        1,
                        0,
                        0,
                        0,
                    );
                }
                self.scene.note_draw()?;
            }
            unsafe {
                self.device.cmd_end_render_pass(self.render);
            }
            self.scene.end_pass()?;
            unsafe {
                self.device.cmd_pipeline_barrier(
                    self.render,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[barrier(
                        target.image,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    )
                    .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ)],
                );
                self.device.cmd_copy_image_to_buffer(
                    self.render,
                    target.image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    target.readback,
                    &[vk::BufferImageCopy::default()
                        .image_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: 0,
                            base_array_layer: 0,
                            layer_count: 1,
                        })
                        .image_extent(vk::Extent3D {
                            width,
                            height,
                            depth: 1,
                        })],
                );
                self.device.end_command_buffer(self.render)?;
            }
            self.scene.end_scene()?;
            let order = self.scene.submit_order()?;
            debug_assert_eq!(order.len(), 2);
            unsafe {
                self.device.queue_submit(
                    self.queue,
                    &[vk::SubmitInfo::default().command_buffers(&[self.prerender, self.render])],
                    self.fence,
                )?;
                self.device.wait_for_fences(&[self.fence], true, u64::MAX)?;
            }
            self.scene.mark_submitted()?;
            Ok(())
        })();
        if let Err(why) = recorded {
            let _ = self.scene.abandon();
            return Err(why);
        }
        let size = (width * height * 4) as usize;
        let pixels = unsafe {
            let mapped = self.device.map_memory(
                target.readback_memory,
                0,
                size as u64,
                vk::MemoryMapFlags::empty(),
            )?;
            let pixels = std::slice::from_raw_parts(mapped.cast::<u8>(), size).to_vec();
            self.device.unmap_memory(target.readback_memory);
            pixels
        };
        Ok(pixels)
    }
}
