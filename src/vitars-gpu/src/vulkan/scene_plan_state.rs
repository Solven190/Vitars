//! Scene planning draw state: the scene-constant half
//! of every draw-state key, judged once a scene so a
//! repeated draw state skips the link, layout and
//! pipeline selection its first spelling ran.
//! Recorded split of `scene.rs` (the restructure's
//! plan_scene sequencing slice,
//! `docs/vulkan-restructure.md`, gate 3); the old
//! renderer calls it through its imports, so the key
//! spelling, its bucket hash and every cache hit are
//! exactly what they were before the move. The
//! per-draw half, the cache and the lookup stay in
//! the old tree with the draw planning they serve.

use ash::vk;

use super::translate::ColourKind;

/// The scene- and device-constant half of a draw-state
/// key: every scene or device value `plan_draw` reads
/// before pipeline selection, and the extent and depth
/// mapping its cached viewport, scissor and depth-block
/// head are spelled against. Constant across one scene,
/// so it is judged once a scene and copied into each
/// draw's key whole.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct DrawStateScene {
    pub(crate) colour: ColourKind,
    pub(crate) alpha_single: bool,
    pub(crate) samples: u32,
    pub(crate) depth_only: bool,
    pub(crate) dest_input: bool,
    pub(crate) depth_format: vk::Format,
    pub(crate) render_pass: u64,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) scale: u32,
    pub(crate) depth_min_bits: u32,
    pub(crate) depth_scale_bits: u32,
    pub(crate) colour_features: u32,
    pub(crate) dual_src_blend: bool,
    pub(crate) depth_clamp: bool,
    pub(crate) shader_float16: bool,
    pub(crate) sample_rate_shading: bool,
    /// The device limits the pre-pipeline gates read:
    /// vertex attributes, per-stage samplers, per-stage
    /// sampled images, descriptor-set samplers,
    /// descriptor-set sampled images, per-stage uniform
    /// buffers and descriptor-set uniform buffers.
    pub(crate) limits: [u32; 7],
}

/// The judged facts one scene's draw-state half
/// assembles from: the planned scene's own shape,
/// the render pass pipelines plan against, the
/// guest depth mapping before its bits are taken,
/// and the device answers planning read once. A
/// wrong arm here is a wrong cache hit whole - a
/// state spelled under another scene's extent,
/// depth mapping or limits answering for this one -
/// so the derivations live beside the key they
/// spell, not in the planner's tail.
pub(crate) struct DrawStateSceneFacts {
    pub(crate) colour: ColourKind,
    pub(crate) samples: u32,
    pub(crate) depth_only: bool,
    pub(crate) dest_input: bool,
    pub(crate) depth_format: vk::Format,
    pub(crate) render_pass: vk::RenderPass,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) scale: u32,
    pub(crate) depth_min: f32,
    pub(crate) depth_scale: f32,
    pub(crate) colour_features: vk::FormatFeatureFlags,
    pub(crate) dual_src_blend: bool,
    pub(crate) depth_clamp: bool,
    pub(crate) shader_float16: bool,
    pub(crate) sample_rate_shading: bool,
    pub(crate) limits: vk::PhysicalDeviceLimits,
}

impl DrawStateScene {
    /// Assemble the scene half from its judged
    /// facts. `alpha_single_target` answers whether
    /// the guest target is a single-channel alpha
    /// surface; it is asked only for the byte colour
    /// kind that can spell one, exactly as the
    /// planner asked it. The limits array keeps the
    /// order the pre-pipeline gates read it in:
    /// vertex attributes, per-stage samplers,
    /// per-stage sampled images, descriptor-set
    /// samplers, descriptor-set sampled images,
    /// per-stage uniform buffers, descriptor-set
    /// uniform buffers.
    pub(crate) fn assemble(
        facts: DrawStateSceneFacts,
        alpha_single_target: impl FnOnce() -> bool,
    ) -> Self {
        use ash::vk::Handle as _;
        Self {
            colour: facts.colour,
            alpha_single: facts.colour == ColourKind::Unorm8 && alpha_single_target(),
            samples: facts.samples,
            depth_only: facts.depth_only,
            dest_input: facts.dest_input,
            depth_format: facts.depth_format,
            render_pass: facts.render_pass.as_raw(),
            width: facts.width,
            height: facts.height,
            scale: facts.scale,
            depth_min_bits: facts.depth_min.to_bits(),
            depth_scale_bits: facts.depth_scale.to_bits(),
            colour_features: facts.colour_features.as_raw(),
            dual_src_blend: facts.dual_src_blend,
            depth_clamp: facts.depth_clamp,
            shader_float16: facts.shader_float16,
            sample_rate_shading: facts.sample_rate_shading,
            limits: [
                facts.limits.max_vertex_input_attributes,
                facts.limits.max_per_stage_descriptor_samplers,
                facts.limits.max_per_stage_descriptor_sampled_images,
                facts.limits.max_descriptor_set_samplers,
                facts.limits.max_descriptor_set_sampled_images,
                facts.limits.max_per_stage_descriptor_uniform_buffers,
                facts.limits.max_descriptor_set_uniform_buffers,
            ],
        }
    }

    /// This scene half's bucket hash, spelled once a
    /// scene and carried to every draw probe the
    /// scene answers: the half is constant across the
    /// scene, so mixing its eleven words a draw
    /// re-spelled what the scene already knew, a
    /// third of the probe hash's serial mixes. A held
    /// key spells it at insert, once a distinct
    /// state, and equal halves spell alike either
    /// way, so the bucket invariant stands.
    pub(crate) fn index_hash(self) -> u64 {
        #[cfg(test)]
        note_scene_hash_spelling();
        let pair = |a: u32, b: u32| u64::from(a) | (u64::from(b) << 32);
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        let mut mix = |value: u64| hash = mix_word(hash, value);
        mix(self.render_pass);
        mix(pair(self.width, self.height));
        mix(pair(self.samples, self.scale));
        mix(pair(self.depth_min_bits, self.depth_scale_bits));
        mix(pair(self.colour as u32, self.depth_format.as_raw() as u32));
        mix(pair(self.colour_features, self.limits[0]));
        mix(u64::from_le_bytes([
            u8::from(self.alpha_single),
            u8::from(self.depth_only),
            u8::from(self.dest_input),
            u8::from(self.dual_src_blend),
            u8::from(self.depth_clamp),
            u8::from(self.shader_float16),
            u8::from(self.sample_rate_shading),
            0,
        ]));
        for words in self.limits[1..].chunks_exact(2) {
            mix(pair(words[0], words[1]));
        }
        hash
    }
}

/// One word into a draw-state bucket hash: the mix
/// the scene half and the per-draw half share, so a
/// hash spelled in two sittings is the hash spelled
/// whole.
pub(crate) fn mix_word(hash: u64, value: u64) -> u64 {
    let hash = (hash ^ value).wrapping_mul(0x0000_0100_0000_01b3);
    hash ^ (hash >> 29)
}

#[cfg(test)]
thread_local! {
    static SCENE_HASH_SPELLINGS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn scene_hash_spelling_count() -> usize {
    SCENE_HASH_SPELLINGS.with(|spellings| spellings.get())
}

#[cfg(test)]
pub(crate) fn reset_scene_hash_spellings() {
    SCENE_HASH_SPELLINGS.with(|spellings| spellings.set(0));
}

#[cfg(test)]
fn note_scene_hash_spelling() {
    SCENE_HASH_SPELLINGS.with(|spellings| spellings.set(spellings.get() + 1));
}
