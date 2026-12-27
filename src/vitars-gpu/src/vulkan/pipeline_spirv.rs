//! The shared SPIR-V translations guest pipelines
//! stand on: one translation and shader module per
//! program spelling, shared by every pipeline-state
//! variant of the program. Ninth slice of the
//! renderer restructure (`docs/vulkan-restructure.md`,
//! gate 3), a recorded split from `pipeline_cache.rs`
//! so each file stays inside its budget; the old
//! renderer reaches it through the pipeline cache, so
//! what translates, what hits and what refuses are
//! exactly what they were. The clip fixup judgement
//! stays where it was, in the guest shader code this
//! calls; only its spelling at translation time is
//! here, as it was in the old cache.

use std::sync::Arc;

use ash::vk;

use super::pipeline_cache::{PipelineCache, PipelineResult, eviction_count, refuse_err};
use super::pipeline_key::PipelineKey;
use super::refusal::IneligibleReason;
use super::shader::{create_shader_module, dest_input_spirv, wgsl_to_spirv, wgsl_to_spirv_entry};
use crate::gxm::{ZFix, inject_clip_fixup};

/// How a pipeline's words spell the destination read:
/// no input-attachment rewrite, or the rewrite at a
/// single-sample or multisampled pass. The rewrite is
/// the only sample-count spelling in the words, and it
/// runs exactly where a destination reader's scene
/// serves the read in place.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum DestInput {
    None,
    Single,
    Multisample,
}

impl DestInput {
    pub(crate) fn of(key: &PipelineKey) -> Self {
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
pub(crate) struct CachedSpirv {
    pub(crate) linked: Arc<vitars_shader::LinkedProgram>,
    pub(crate) depth_clamp: bool,
    pub(crate) dest: DestInput,
    /// The words carry the vertex entry alone: the
    /// fragment body was elided and never translated.
    pub(crate) fragment_elided: bool,
    pub(crate) words: Arc<[u32]>,
    /// The module made from `words`, null until a pipeline
    /// first names this entry. Destroyed with the entry:
    /// a pipeline already created from a module stands
    /// without it, so eviction never invalidates one.
    pub(crate) module: vk::ShaderModule,
    pub(crate) last_used: u64,
}

impl CachedSpirv {
    /// Destroy the shared module, where one was made. The
    /// caller idled the device or evicted the entry, so no
    /// pipeline creation names the module again.
    pub(crate) fn destroy_module(&self, device: &ash::Device) {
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
pub(crate) const SPIRV_CACHE_CAP: usize = 256;

impl PipelineCache {
    /// The place a shared translation stands, by its
    /// spelling, where one is held: the index answers,
    /// identity by pointer proves.
    pub(crate) fn spirv_place(
        &self,
        linked: &Arc<vitars_shader::LinkedProgram>,
        depth_clamp: bool,
        dest: DestInput,
        fragment_elided: bool,
    ) -> Option<usize> {
        let place = *self.spirv_index.get(&(
            Arc::as_ptr(linked) as usize,
            depth_clamp,
            dest,
            fragment_elided,
        ))?;
        let entry = &self.spirv[place];
        (Arc::ptr_eq(&entry.linked, linked)
            && entry.depth_clamp == depth_clamp
            && entry.dest == dest
            && entry.fragment_elided == fragment_elided)
            .then_some(place)
    }

    /// Rebuild the SPIR-V index over the entries'
    /// places, after eviction renumbered them.
    fn rebuild_spirv_index(&mut self) {
        self.spirv_index.clear();
        for (place, entry) in self.spirv.iter().enumerate() {
            self.spirv_index.insert(
                (
                    Arc::as_ptr(&entry.linked) as usize,
                    entry.depth_clamp,
                    entry.dest,
                    entry.fragment_elided,
                ),
                place,
            );
        }
    }
}

impl PipelineCache {
    /// The shared module for one program spelling,
    /// translating and creating it on a miss. A refused
    /// translation caches nothing, so the refusal repeats
    /// by name; a refused module creation caches the words
    /// with no module, so the next variant retries it.
    pub(crate) fn spirv_module(
        &mut self,
        device: &ash::Device,
        tick: &mut u64,
        linked: &Arc<vitars_shader::LinkedProgram>,
        depth_clamp: bool,
        dest: DestInput,
        fragment_elided: bool,
    ) -> PipelineResult<vk::ShaderModule> {
        if let Some(index) = self.spirv_place(linked, depth_clamp, dest, fragment_elided) {
            *tick += 1;
            self.spirv[index].last_used = *tick;
            self.stats.spirv_hits += 1;
            return self.spirv_entry_module(device, index);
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
        let words = (|| -> PipelineResult<Vec<u32>> {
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
            let words = wgsl_to_spirv_entry(&wgsl, fragment_elided.then_some("vs_main"))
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
        self.stats.naga += naga_started.elapsed();
        let words: Arc<[u32]> = words?.into();
        self.stats.spirv_new += 1;
        let evict = eviction_count(self.spirv.len(), SPIRV_CACHE_CAP);
        if evict > 0 {
            self.spirv.sort_by_key(|entry| entry.last_used);
            for entry in self.spirv.drain(..evict) {
                entry.destroy_module(device);
            }
            self.rebuild_spirv_index();
        }
        *tick += 1;
        self.spirv.push(CachedSpirv {
            linked: linked.clone(),
            depth_clamp,
            dest,
            fragment_elided,
            words,
            module: vk::ShaderModule::null(),
            last_used: *tick,
        });
        self.spirv_index.insert(
            (
                Arc::as_ptr(linked) as usize,
                depth_clamp,
                dest,
                fragment_elided,
            ),
            self.spirv.len() - 1,
        );
        self.spirv_entry_module(device, self.spirv.len() - 1)
    }

    /// The entry's module, creating it from the shared
    /// words where no variant has yet.
    fn spirv_entry_module(
        &mut self,
        device: &ash::Device,
        index: usize,
    ) -> PipelineResult<vk::ShaderModule> {
        let entry = &mut self.spirv[index];
        if entry.module == vk::ShaderModule::null() {
            let started = std::time::Instant::now();
            let created = create_shader_module(device, &entry.words);
            self.stats.driver_create += started.elapsed();
            entry.module = created?;
        }
        Ok(entry.module)
    }

    /// The shared trivial fragment module an elided
    /// draw binds: no inputs, no outputs, no body, so
    /// the draw's depth and stencil are its whole
    /// effect and no varying is interpolated for it.
    pub(crate) fn trivial_fragment_module(
        &mut self,
        device: &ash::Device,
    ) -> PipelineResult<vk::ShaderModule> {
        if self.trivial_fragment == vk::ShaderModule::null() {
            let words = wgsl_to_spirv("@fragment fn fs_main() {}")
                .map_err(|_| refuse_err(IneligibleReason::LinkFailed))?;
            self.trivial_fragment = create_shader_module(device, &words)?;
        }
        Ok(self.trivial_fragment)
    }
}
