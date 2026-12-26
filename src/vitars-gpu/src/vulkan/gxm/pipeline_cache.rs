//! Cached graphics pipelines and their descriptor layouts.

use super::*;

/// Descriptor layout for one set: uniform bindings and sampled-image /
/// sampler pairs exactly as the linked module declares them. Empty
/// groups still get an (empty) layout, so set numbers never shift.
pub(super) fn descriptor_layout(
    device: &ash::Device,
    bindings: &[(u32, vk::DescriptorType, vk::ShaderStageFlags)],
) -> Result<vk::DescriptorSetLayout, VulkanError> {
    let entries: Vec<vk::DescriptorSetLayoutBinding> = bindings
        .iter()
        .map(|(binding, ty, stages)| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(*binding)
                .descriptor_type(*ty)
                .descriptor_count(1)
                .stage_flags(*stages)
        })
        .collect();
    let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&entries);
    // SAFETY: info and its entries outlive the call.
    Ok(unsafe { device.create_descriptor_set_layout(&info, None) }?)
}

/// How a pipeline's words spell the destination read:
/// no input-attachment rewrite, or the rewrite at a
/// single-sample or multisampled pass. The rewrite is
/// the only sample-count spelling in the words, and it
/// runs exactly where a destination reader's scene
/// serves the read in place.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum DestInput {
    None,
    Single,
    Multisample,
}

impl DestInput {
    fn of(key: &PipelineKey) -> Self {
        if key.needs_dest && key.dest_input {
            if key.samples > 1 {
                Self::Multisample
            } else {
                Self::Single
            }
        } else {
            Self::None
        }
    }
}

/// One shared SPIR-V translation. The words are a pure
/// function of the linked program, the depth-clamp
/// spelling and the destination-input shape - blend,
/// depth, stencil, cull and every other pipeline-state
/// variant of the program spells the same words - so
/// variants share this entry and the shader module made
/// from its words, each still creating its own pipeline.
/// The held `Arc` is the identity proof and keeps the
/// allocation from recycling under a different program.
pub(super) struct CachedSpirv {
    linked: Arc<vitars_shader::LinkedProgram>,
    depth_clamp: bool,
    dest: DestInput,
    /// The words carry the vertex entry alone: the
    /// fragment body was elided and never translated.
    fragment_elided: bool,
    words: Arc<[u32]>,
    /// The module made from `words`, null until a pipeline
    /// first names this entry. Destroyed with the entry:
    /// a pipeline already created from a module stands
    /// without it, so eviction never invalidates one.
    module: vk::ShaderModule,
    last_used: u64,
}

impl CachedSpirv {
    fn index_key(&self) -> (usize, bool, DestInput, bool) {
        (
            Arc::as_ptr(&self.linked) as usize,
            self.depth_clamp,
            self.dest,
            self.fragment_elided,
        )
    }

    /// Destroy the shared module, where one was made. The
    /// caller idled the device or evicted the entry, so no
    /// pipeline creation names the module again.
    pub(super) fn destroy_module(&self, device: &ash::Device) {
        if self.module != vk::ShaderModule::null() {
            // SAFETY: as the caller's contract above.
            unsafe { device.destroy_shader_module(self.module, None) };
        }
    }
}

/// Shared translations held before the coldest quarter
/// evicts at an insert. Eviction destroys the entry's
/// module mid-chain safely: a pipeline already created
/// from a module stands without it, and the pipeline
/// being built names the module this insert returns,
/// never an evicted one.
pub(super) const SPIRV_CACHE_CAP: usize = 256;

impl GxmState {
    /// The shared module for one program spelling,
    /// translating and creating it on a miss. A refused
    /// translation caches nothing, so the refusal repeats
    /// by name; a refused module creation caches the words
    /// with no module, so the next variant retries it.
    pub(super) fn spirv_module(
        &mut self,
        device: &ash::Device,
        linked: &Arc<vitars_shader::LinkedProgram>,
        depth_clamp: bool,
        dest: DestInput,
        fragment_elided: bool,
    ) -> PlanResult<vk::ShaderModule> {
        let index_key = (
            Arc::as_ptr(linked) as usize,
            depth_clamp,
            dest,
            fragment_elided,
        );
        if let Some(&index) = self.spirv_index.get(&index_key) {
            let entry = &mut self.spirv_cache[index];
            if Arc::ptr_eq(&entry.linked, linked)
                && entry.depth_clamp == depth_clamp
                && entry.dest == dest
                && entry.fragment_elided == fragment_elided
            {
                self.cache_tick += 1;
                entry.last_used = self.cache_tick;
                self.pipe_stats.spirv_hits += 1;
                return self.spirv_entry_module(device, index);
            }
        }
        // The clip fixup, spelled for Vulkan: the guest viewport depth
        // mapping, and clip Y negated against the positive-height
        // viewport (the wgpu path passes `yflip = false` because its
        // viewport already puts ndc +1 at the top; Vulkan's puts it at
        // the bottom, so the negation the guest's yScale sense needs
        // flips sign here). Where the device clamps depth in
        // the rasteriser the shader clamp drops: clamping each
        // vertex bends the depth plane, clamping each fragment
        // is the guest hardware's own behaviour. Without the
        // feature the shader clamp stays, forced here so the
        // wgpu path's unclipped-depth answer cannot leak in.
        let naga_started = std::time::Instant::now();
        let words = (|| -> PlanResult<Vec<u32>> {
            // An elided fragment is cut from the module
            // text at the fragment interface the linker
            // spells after the vertex entry whole, so
            // naga parses and validates the vertex stage
            // alone; a module without that spelling
            // translates whole and the entry selection
            // below still keeps the body from the words.
            let source = if fragment_elided {
                match linked.wgsl.find("\nstruct FsIn {") {
                    Some(at) => &linked.wgsl[..at],
                    None => &linked.wgsl,
                }
            } else {
                &linked.wgsl
            };
            let wgsl = inject_clip_fixup(
                source,
                ZFix::Viewport,
                true,
                false,
                None,
                true,
                Some(!depth_clamp),
            )
            .ok_or_else(|| refuse_err(IneligibleReason::ClipFixup))?;
            let wgsl = vitars_shader::wgsl::hoist_diagnostics(&wgsl);
            let words = wgsl_to_spirv_entry(
                &wgsl,
                fragment_elided.then_some("vs_main"),
            )
            .map_err(|_| refuse_err(IneligibleReason::LinkFailed))?;
            // A destination reader in an input-attachment scene
            // reads the colour attachment in place: its sampled
            // destination declaration becomes a subpass input.
            // A module the rewrite does not recognise refuses
            // whole rather than binding a guessed shader.
            match dest {
                DestInput::None => Ok(words),
                DestInput::Single | DestInput::Multisample => {
                    Ok(dest_input_spirv(&words, dest == DestInput::Multisample)
                        .ok_or_else(|| refuse_err(IneligibleReason::LinkFailed))?)
                }
            }
        })();
        self.pipe_stats.naga += naga_started.elapsed();
        let words: Arc<[u32]> = words?.into();
        self.pipe_stats.spirv_new += 1;
        let evict = eviction_count(self.spirv_cache.len(), SPIRV_CACHE_CAP);
        if evict > 0 {
            self.spirv_cache.sort_by_key(|entry| entry.last_used);
            for entry in self.spirv_cache.drain(..evict) {
                entry.destroy_module(device);
            }
            self.spirv_index.clear();
            for (index, entry) in self.spirv_cache.iter().enumerate() {
                self.spirv_index.insert(entry.index_key(), index);
            }
        }
        self.cache_tick += 1;
        let index = self.spirv_cache.len();
        self.spirv_cache.push(CachedSpirv {
            linked: linked.clone(),
            depth_clamp,
            dest,
            fragment_elided,
            words,
            module: vk::ShaderModule::null(),
            last_used: self.cache_tick,
        });
        self.spirv_index.insert(index_key, index);
        self.spirv_entry_module(device, index)
    }

    /// The entry's module, creating it from the shared
    /// words where no variant has yet.
    fn spirv_entry_module(
        &mut self,
        device: &ash::Device,
        index: usize,
    ) -> PlanResult<vk::ShaderModule> {
        let entry = &mut self.spirv_cache[index];
        if entry.module == vk::ShaderModule::null() {
            let started = std::time::Instant::now();
            let info = vk::ShaderModuleCreateInfo::default().code(&entry.words);
            // SAFETY: info and the words it borrows outlive the call.
            let created =
                unsafe { device.create_shader_module(&info, None) }.map_err(VulkanError::from);
            self.pipe_stats.driver_create += started.elapsed();
            entry.module = created?;
        }
        Ok(entry.module)
    }

    /// The shared trivial fragment module an elided
    /// draw binds: no inputs, no outputs, no body, so
    /// the draw's depth and stencil are its whole
    /// effect and no varying is interpolated for it.
    pub(super) fn trivial_fragment_module(
        &mut self,
        device: &ash::Device,
    ) -> PlanResult<vk::ShaderModule> {
        if self.trivial_fragment == vk::ShaderModule::null() {
            let words = wgsl_to_spirv("@fragment fn fs_main() {}")
                .map_err(|_| refuse_err(IneligibleReason::LinkFailed))?;
            let info = vk::ShaderModuleCreateInfo::default().code(&words);
            // SAFETY: info and the words it borrows outlive the call.
            self.trivial_fragment =
                unsafe { device.create_shader_module(&info, None) }
                    .map_err(VulkanError::from)?;
        }
        Ok(self.trivial_fragment)
    }

    /// The shared set layout for one binding shape,
    /// creating it on a miss.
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

    /// The shared pipeline layout for four set layouts,
    /// creating it on a miss.
    pub(super) fn pipeline_layout(
        &mut self,
        device: &ash::Device,
        layouts: [vk::DescriptorSetLayout; 4],
    ) -> Result<vk::PipelineLayout, VulkanError> {
        if let Some((_, layout)) = self
            .pipeline_layouts
            .iter()
            .find(|(shape, _)| *shape == layouts)
        {
            return Ok(*layout);
        }
        let info = vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts);
        // SAFETY: info and the layouts it borrows outlive the call.
        let layout =
            unsafe { device.create_pipeline_layout(&info, None) }.map_err(VulkanError::from)?;
        self.pipeline_layouts.push((layouts, layout));
        Ok(layout)
    }
}

impl GxmSceneRenderer {
    /// The cached pipeline for `key`, creating it through the
    /// shared module and layouts on a miss.
    pub(super) fn pipeline(
        &mut self,
        device: &Device,
        mut key: PipelineKey,
        linked: &Arc<vitars_shader::LinkedProgram>,
        render_pass: vk::RenderPass,
    ) -> PlanResult<usize> {
        // Creation reads the canonical key alone, so a
        // state spelling creation cannot tell from a
        // held one hits it instead of compiling again.
        key.canonicalize();
        let hash = key.index_hash();
        if let Some(index) = self.state.pipeline_index.get(&hash).and_then(|bucket| {
            bucket
                .iter()
                .copied()
                .find(|&index| self.state.pipelines[index].key == key)
        }) {
            self.state.cache_tick += 1;
            self.state.pipelines[index].last_used = self.state.cache_tick;
            self.state.pipe_stats.hits += 1;
            self.state.spares.absorb_key(key);
            return Ok(index);
        }
        self.state.pipe_stats.misses += 1;
        // Past the soft cap the cache grows until the next
        // chain begin evicts its coldest; only the hard
        // cap refuses.
        if self.state.pipelines.len() >= PIPELINE_CACHE_HARD_CAP {
            self.state.spares.absorb_key(key);
            return refuse(IneligibleReason::ResourceLimit);
        }
        // The module is shared across this program's
        // pipeline-state variants; only the depth-clamp
        // and destination-input spellings divide the words
        // it was made from. The set and pipeline layouts are
        // shared by binding shape likewise, so a variant
        // creates the pipeline alone.
        let d = device.handle().clone();
        let module = match self.state.spirv_module(
            &d,
            linked,
            key.depth_clamp,
            DestInput::of(&key),
            key.fragment_elided,
        ) {
            Ok(module) => module,
            Err(error) => {
                self.state.spares.absorb_key(key);
                return Err(error);
            }
        };
        let fragment_module = if key.fragment_elided {
            match self.state.trivial_fragment_module(&d) {
                Ok(module) => module,
                Err(error) => {
                    self.state.spares.absorb_key(key);
                    return Err(error);
                }
            }
        } else {
            module
        };
        let driver_started = std::time::Instant::now();
        let shared = (|| -> PlanResult<(
            [vk::DescriptorSetLayout; 4],
            vk::PipelineLayout,
            bool,
        )> {
            // Dynamic buffer descriptors where the device
            // carries the counts a set needs (two uniform, one
            // storage): the shader declares the same blocks,
            // only the layout type and bind offsets change.
            let limits = device.limits();
            let dynamic = limits.max_descriptor_set_uniform_buffers_dynamic >= 2
                && limits.max_descriptor_set_storage_buffers_dynamic >= 1;
            let uniform = if dynamic {
                vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC
            } else {
                vk::DescriptorType::UNIFORM_BUFFER
            };
            let vertex = vk::ShaderStageFlags::VERTEX;
            let fragment = vk::ShaderStageFlags::FRAGMENT;
            // Set 0/1: the stage's SA uniform at binding 0 when
            // it has lanes, its memory window at binding 1 when
            // its program loads guest memory, uniform or storage
            // as the linked module declared it.
            let stage_bindings = |lanes: u32, window: Option<bool>, stage| {
                let mut bindings = Vec::with_capacity(2);
                if lanes > 0 {
                    bindings.push((0, uniform, stage));
                }
                if let Some(storage) = window {
                    bindings.push((
                        1,
                        if storage {
                            if dynamic {
                                vk::DescriptorType::STORAGE_BUFFER_DYNAMIC
                            } else {
                                vk::DescriptorType::STORAGE_BUFFER
                            }
                        } else {
                            uniform
                        },
                        stage,
                    ));
                }
                bindings
            };
            let mut sampler_bindings = Vec::with_capacity(
                (key.sampler_units.len() + key.vertex_sampler_units.len()) * 2,
            );
            for i in 0..key.sampler_units.len() as u32 {
                sampler_bindings.push((i * 2, vk::DescriptorType::SAMPLED_IMAGE, fragment));
                sampler_bindings.push((i * 2 + 1, vk::DescriptorType::SAMPLER, fragment));
            }
            let vertex_base = key.sampler_units.len() as u32 * 2;
            for i in 0..key.vertex_sampler_units.len() as u32 {
                sampler_bindings.push((
                    vertex_base + i * 2,
                    vk::DescriptorType::SAMPLED_IMAGE,
                    vertex,
                ));
                sampler_bindings.push((
                    vertex_base + i * 2 + 1,
                    vk::DescriptorType::SAMPLER,
                    vertex,
                ));
            }
            let mut depth_bindings = vec![(0, uniform, vertex | fragment)];
            if key.needs_dest {
                depth_bindings.push((
                    1,
                    if key.dest_input {
                        vk::DescriptorType::INPUT_ATTACHMENT
                    } else {
                        vk::DescriptorType::SAMPLED_IMAGE
                    },
                    fragment,
                ));
            }
            let layouts = [
                self.state.set_layout(
                    &d,
                    &stage_bindings(key.vsa_lanes, key.mem_windows[0], vertex),
                )?,
                self.state.set_layout(
                    &d,
                    &stage_bindings(key.fsa_lanes, key.mem_windows[1], fragment),
                )?,
                self.state.set_layout(&d, &sampler_bindings)?,
                self.state.set_layout(&d, &depth_bindings)?,
            ];
            let layout = self.state.pipeline_layout(&d, layouts)?;
            Ok((layouts, layout, dynamic))
        })();
        let (layouts, layout, dynamic) = match shared {
            Ok(shared) => shared,
            Err(error) => {
                self.state.pipe_stats.driver_create += driver_started.elapsed();
                self.state.spares.absorb_key(key);
                return Err(error);
            }
        };
        let built = (|| -> PlanResult<vk::Pipeline> {
            let vertex = vk::ShaderStageFlags::VERTEX;
            let fragment = vk::ShaderStageFlags::FRAGMENT;
            let stages = [
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vertex)
                    .module(module)
                    .name(c"vs_main"),
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(fragment)
                    .module(fragment_module)
                    .name(c"fs_main"),
            ];
            // Every attribute reads as vec4<f32> in the
            // linked module; the packed row spells each in
            // the guest format the vertex stage converts
            // exactly, or the repacked lane where it cannot
            // (see `vertex_pack`). The key carries the
            // spelling whole, so creation derives the row
            // stride planning packed by.
            let stride = packed_stride_of(
                key.vertex_layout
                    .iter()
                    .map(|attr| (attr.offset, attr.format)),
            );
            let vertex_bindings = [vk::VertexInputBindingDescription::default()
                .binding(0)
                .stride(stride)
                .input_rate(vk::VertexInputRate::VERTEX)];
            let vertex_attributes: Vec<vk::VertexInputAttributeDescription> = key
                .vertex_layout
                .iter()
                .map(|attr| {
                    vk::VertexInputAttributeDescription::default()
                        .location(attr.location)
                        .binding(0)
                        .format(attr.format)
                        .offset(attr.offset)
                })
                .collect();
            let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
                .vertex_binding_descriptions(&vertex_bindings)
                .vertex_attribute_descriptions(&vertex_attributes);
            let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(
                match key.primitive {
                    // Lines, points and triangle edges rasterise
                    // as the wgpu chain spells them; the builder
                    // already expanded strips, fans and edges
                    // into the index list.
                    0x0400_0000 | 0x1400_0000 => vk::PrimitiveTopology::LINE_LIST,
                    0x0800_0000 => vk::PrimitiveTopology::POINT_LIST,
                    _ => vk::PrimitiveTopology::TRIANGLE_LIST,
                });
            // Viewport, scissor and stencil reference are per-draw.
            let viewport_state = vk::PipelineViewportStateCreateInfo::default()
                .viewport_count(1)
                .scissor_count(1);
            let has_faces = !matches!(key.primitive, 0x0400_0000 | 0x0800_0000 | 0x1400_0000);
            let cull = if has_faces {
                cull_flags(key.cull_mode).ok_or_else(|| refuse_err(IneligibleReason::BlendState))?
            } else {
                vk::CullModeFlags::NONE
            };
            let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
                .depth_clamp_enable(key.depth_clamp)
                .polygon_mode(vk::PolygonMode::FILL)
                .cull_mode(cull)
                // Counter-clockwise front, as under wgpu: the clip
                // fixup's Y flip already reverses winding before
                // this positive-height viewport, so the guest cull
                // mapping, the stencil faces and the shader's
                // front_facing keep the measured wgpu sense; a
                // clockwise front would flip them a second time.
                .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
                // Guest (factor, units) spelled as the wgpu path
                // spells them: slope factor, constant factor.
                .depth_bias_enable(
                    has_faces
                        && key.depth_bias != (0, 0)
                        && depth_test_needed(key.depth_func, key.depth_write),
                )
                .depth_bias_constant_factor(key.depth_bias.1 as f32)
                .depth_bias_slope_factor(key.depth_bias.0 as f32)
                .depth_bias_clamp(0.0)
                .line_width(1.0);
            // The guest's exact sample count, no
            // alpha-to-coverage, and per-sample shading only
            // where the fragment names its sample: a
            // multisampled destination read the dual-source
            // lowering did not take. Planning refuses that
            // draw where the device cannot shade per sample.
            let sample_shading =
                key.samples > 1 && key.needs_dest && !key.dual_source && !key.fragment_elided;
            let multisample = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(sample_flags(key.samples))
                .sample_shading_enable(sample_shading)
                .min_sample_shading(if sample_shading { 1.0 } else { 0.0 });
            let front = stencil_face(&key.stencil, 0);
            let back = if key.two_sided {
                stencil_face(&key.stencil, 7)
            } else {
                front
            };
            // ALWAYS with no write disables the test whole
            // (see `depth_test_needed`); the stencil test
            // beside it stands on its own state.
            let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(depth_test_needed(key.depth_func, key.depth_write))
                .depth_write_enable(key.depth_write)
                .depth_compare_op(compare_op(key.depth_func >> 22))
                .stencil_test_enable(!stencil_is_default(&key.stencil, key.two_sided))
                .front(front)
                .back(back);
            let [
                _mask,
                color_func,
                alpha_func,
                color_src,
                color_dst,
                alpha_src,
                alpha_dst,
            ] = key.blend_state;
            // Only an equation the pipeline blends with is
            // evaluated; an unused one takes replace, which
            // the overrides below overwrite or the write
            // mask and disabled blending discard.
            let (colour_used, alpha_used) = guest_blend_equations_used(
                key.blend_state[0],
                key.fragment_program_enabled,
                key.colour == ColourKind::Raw64,
                key.alpha_single,
                key.dual_source,
                key.dest_blend.is_some(),
            );
            let replace = (vk::BlendFactor::ONE, vk::BlendFactor::ZERO, vk::BlendOp::ADD);
            let (cs, cd, co) = if colour_used {
                blend_component(color_func, color_src, color_dst, false)
                    .ok_or_else(|| refuse_err(IneligibleReason::BlendState))?
            } else {
                replace
            };
            let (asrc, adst, ao) = if alpha_used {
                blend_component(alpha_func, alpha_src, alpha_dst, true)
                    .ok_or_else(|| refuse_err(IneligibleReason::BlendState))?
            } else {
                replace
            };
            // A dual-source lowering wins over both, as on
            // the wgpu chain: the shader emits `G` and `F`,
            // and the ROP makes them `G + dst * F`. An ALU
            // blend the linker recovered wins over the guest
            // blend info: the shader emits only the source
            // term.
            let (cs, cd, co, asrc, adst, ao) = if key.dual_source {
                (
                    vk::BlendFactor::ONE,
                    vk::BlendFactor::SRC1_COLOR,
                    vk::BlendOp::ADD,
                    vk::BlendFactor::ONE,
                    vk::BlendFactor::SRC1_ALPHA,
                    vk::BlendOp::ADD,
                )
            } else {
                match key.dest_blend {
                    Some(blend) => {
                        let factor = |f: vitars_shader::module::BlendFactor| match f {
                            vitars_shader::module::BlendFactor::Zero => vk::BlendFactor::ZERO,
                            vitars_shader::module::BlendFactor::One => vk::BlendFactor::ONE,
                            vitars_shader::module::BlendFactor::Src => vk::BlendFactor::SRC_COLOR,
                            vitars_shader::module::BlendFactor::SrcAlpha => {
                                vk::BlendFactor::SRC_ALPHA
                            }
                            vitars_shader::module::BlendFactor::OneMinusSrcAlpha => {
                                vk::BlendFactor::ONE_MINUS_SRC_ALPHA
                            }
                        };
                        (
                            factor(blend.color.src),
                            factor(blend.color.dst),
                            vk::BlendOp::ADD,
                            factor(blend.alpha.src),
                            factor(blend.alpha.dst),
                            vk::BlendOp::ADD,
                        )
                }
                    None => (cs, cd, co, asrc, adst, ao),
                }
            };
            // Raw64 words cannot blend; alpha-single blends its
            // one channel by the guest alpha equation, with
            // destination alpha read as that channel: copied
            // whole into the host colour equation it would
            // read the host destination alpha instead and lose
            // the term. The saturate factors already spell
            // one in the alpha equation (see `blend_factor`).
            let (cs, cd, co, asrc, adst, ao) = if key.alpha_single {
                let red = |f: vk::BlendFactor| match f {
                    vk::BlendFactor::DST_ALPHA => vk::BlendFactor::DST_COLOR,
                    vk::BlendFactor::ONE_MINUS_DST_ALPHA => vk::BlendFactor::ONE_MINUS_DST_COLOR,
                    other => other,
                };
                (red(asrc), red(adst), ao, red(asrc), red(adst), ao)
            } else {
                (cs, cd, co, asrc, adst, ao)
            };
            let mask = if key.alpha_single {
                alpha_single_write_mask(key.blend_state[0], key.fragment_program_enabled)
            } else {
                colour_write_mask(key.blend_state[0], key.fragment_program_enabled)
            };
            // A depth-only pipeline blends into no
            // attachment: the blend state list is empty
            // and the fragment colour output is discarded
            // by the pass.
            let blend_attachments = [vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(guest_blend_needed(
                    key.blend_state,
                    key.fragment_program_enabled,
                    key.colour,
                    key.alpha_single,
                    key.dual_source,
                    key.dest_blend,
                ))
                .src_color_blend_factor(cs)
                .dst_color_blend_factor(cd)
                .color_blend_op(co)
                .src_alpha_blend_factor(asrc)
                .dst_alpha_blend_factor(adst)
                .alpha_blend_op(ao)
                .color_write_mask(mask)];
            let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(
                if key.depth_only {
                    &[]
                } else {
                    &blend_attachments
                },
            );
            let dynamic_states = [
                vk::DynamicState::VIEWPORT,
                vk::DynamicState::SCISSOR,
                vk::DynamicState::STENCIL_REFERENCE,
            ];
            let dynamic =
                vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
            let pipeline_info = vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&vertex_input)
                .input_assembly_state(&input_assembly)
                .viewport_state(&viewport_state)
                .rasterization_state(&rasterizer)
                .multisample_state(&multisample)
                .depth_stencil_state(&depth_stencil)
                .color_blend_state(&blend)
                .dynamic_state(&dynamic)
                .layout(layout)
                .render_pass(render_pass)
                .subpass(0);
            // SAFETY: pipeline_info and everything it borrows outlive
            // the call; the pass is the cached offscreen pass.
            let pipelines = unsafe {
                d.create_graphics_pipelines(self.state.pipeline_cache, &[pipeline_info], None)
            }
            .map_err(|(_, e)| VulkanError::from(e))?;
            Ok(pipelines[0])
        })();
        self.state.pipe_stats.driver_create += driver_started.elapsed();
        match built {
            Ok(pipeline) => {
                self.state.cache_tick += 1;
                self.state.pipelines_created += 1;
                self.state.pipelines.push(CachedPipeline {
                    key,
                    last_used: self.state.cache_tick,
                    dynamic,
                    layouts,
                    layout,
                    pipeline,
                });
                let index = self.state.pipelines.len() - 1;
                self.state.pipeline_index.entry(hash).or_default().push(index);
                Ok(index)
            }
            Err(error) => {
                // The layouts and module are shared cache
                // entries; a refused pipeline destroys none
                // of them.
                self.state.spares.absorb_key(key);
                Err(error)
            }
        }
    }
}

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
        let info = vk::ShaderModuleCreateInfo::default().code(&words);
        // SAFETY: info and the words it borrows outlive the call.
        let module =
            unsafe { device.create_shader_module(&info, None) }
                .map_err(VulkanError::from)?;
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
