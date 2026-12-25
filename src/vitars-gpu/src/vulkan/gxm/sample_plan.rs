//! How one bound texture samples: the sampler state a
//! binding creates, the colour, depth, decode and patch
//! plans a scene carries for it, and the cached
//! conversion pipelines those plans name.

use super::*;

/// One sampler state, exactly as created.
#[derive(PartialEq, Eq, Hash, Clone, Copy, Debug)]
pub(super) struct SamplerKey {
    pub(super) min_linear: bool,
    pub(super) mag_linear: bool,
    pub(super) mip_linear: bool,
    pub(super) addr_u: u32,
    pub(super) addr_v: u32,
    pub(super) lod_min: u32,
    pub(super) max_lod_bits: u32,
    /// Anisotropy level, 1 unless Settings raised it and
    /// minification filters linearly through the mips.
    pub(super) anisotropy: u32,
}

/// The anisotropy ceiling a device offers: its limit
/// where the feature stands, floored at the single
/// sample every sampler may spell, and that floor
/// alone where the feature is absent whatever the
/// limit field carries.
pub(in crate::vulkan) fn anisotropy_ceiling(supported: bool, limit: f32) -> f32 {
    if supported { limit.max(1.0) } else { 1.0 }
}

/// The anisotropy cap one scene plans at: the
/// Settings ask clamped to the device ceiling, whole
/// samples only, so a ceiling between levels takes
/// the level below it and never a level the device
/// did not promise.
pub(in crate::vulkan) fn anisotropy_cap(settings: u32, ceiling: f32) -> u32 {
    (settings as f32).min(ceiling) as u32
}

/// The sampler for one bound texture, as a pure function of the
/// guest filter ask and what the planned format carries on this
/// device. Linear where the guest asked and the format filters
/// linearly; nearest otherwise, never a refusal, so a wide-float
/// surface samples on a device with no linear float filtering.
/// Anisotropy takes the Settings cap only where
/// minification survived linear through the mips: it is a
/// minification footprint technique, so a nearest
/// magnification leg never participates and does not
/// withhold it, while nearest minification or a disabled
/// mip filter is the guest's own ask and stays exact.
/// `lod_min` arrives already clamped to the chain (see
/// `effective_lod_min`); `levels` names the chain's last level.
#[allow(clippy::too_many_arguments)]
pub(super) fn sampler_key(
    min_filter_linear: bool,
    mag_filter_linear: bool,
    mip_filter: u32,
    linear_supported: bool,
    anisotropy_cap: u32,
    addr_u: u32,
    addr_v: u32,
    lod_min: u32,
    levels: u32,
) -> SamplerKey {
    let nearest = !linear_supported;
    let anisotropy_eligible = min_filter_linear && mip_filter != 0 && !nearest;
    SamplerKey {
        min_linear: min_filter_linear && !nearest,
        mag_linear: mag_filter_linear && !nearest,
        mip_linear: mip_filter != 0 && !nearest,
        addr_u,
        addr_v,
        lod_min,
        max_lod_bits: (levels.saturating_sub(1) as f32).to_bits(),
        anisotropy: if anisotropy_eligible { anisotropy_cap } else { 1 },
    }
}


/// One depth conversion planned whole: the guest texel shape,
/// the retained surface it reads (resting in transfer-source
/// layout, as a load source does) and the cached conversion
/// pipeline that writes it.
pub(super) struct DepthSamplePlan {
    pub(super) spec: DepthSampleSpec,
    pub(super) source: vk::Image,
    pub(super) source_format: vk::Format,
    pub(super) convert: usize,
}

/// One colour conversion planned whole: a surface through
/// its conversion pipeline, or a byte view through copies
/// via the scratch buffer, from retained images resting in
/// transfer-source layout.
pub(super) enum ColourSamplePlan {
    Shader {
        spec: ColourConvertSpec,
        source: ColourRef,
        gamma: bool,
        convert: usize,
    },
    /// A window of this scene's own colour target,
    /// converted out of the attachment: before the pass
    /// from its found contents, or in a cut before each
    /// reader from the live attachment.
    SelfWindow {
        spec: ColourConvertSpec,
        gamma: bool,
        convert: usize,
        source: SelfWindowSource,
    },
    Byte {
        copies: Vec<ByteCopy>,
        row_bytes: u32,
        components: u32,
        offset: u64,
        texel_bytes: u32,
        /// Plane patches over the copies, planned whole:
        /// each group's entries placed in the arena and
        /// its pipeline resolved, empty where the colour
        /// overlay alone spells the descriptor.
        patch: Vec<PlannedPlanePatch>,
        /// A guest decode pass over the scratch in
        /// place of the upload, planned whole: its
        /// spelling and cached pipeline.
        decode: Option<PlannedGuestDecode>,
        /// The encode pipeline each copy dispatches
        /// through, aligned with `copies`: `None` where
        /// the copy lands whole, the cached pipeline
        /// where its guest bytes encode into the
        /// scratch instead.
        encodes: Vec<Option<usize>>,
    },
}

/// One guest decode planned whole: the descriptor
/// spelling and the cached pipeline that decodes it.
#[derive(Clone, Copy)]
pub(super) struct PlannedGuestDecode {
    pub(super) spec: GuestDecodeSpec,
    pub(super) pipeline: usize,
}

/// One plane patch planned whole: the group to write,
/// its cached pipeline, and where its entries - one
/// `vec4<u32>` a guest byte, scratch offset and sample
/// column, row and lane - sit in the scene arena.
pub(super) struct PlannedPlanePatch {
    pub(super) group: PlanePatchGroup,
    pub(super) pipeline: usize,
    pub(super) entries_offset: u64,
    pub(super) entries_bytes: u64,
}

/// A scratch byte count rounded up to whole words:
/// the fill that zeroes the scratch is a
/// `vkCmdFillBuffer`, whose size must be a multiple
/// of four, and the buffer the pool sizes from the
/// same count must hold the rounded fill whole.
pub(super) fn scratch_fill_bytes(bytes: u64) -> u64 {
    bytes.div_ceil(4).saturating_mul(4)
}

/// Whether two scratch parts must paint in pass order:
/// their byte spans overlap, or merely share a word.
/// An encode part writes its bytes by atomic
/// read-modify-write of the whole word they sit in, so
/// a copy landing in the same word's other bytes races
/// it even where the spans themselves are disjoint;
/// ordering only true overlaps would let the copy and
/// the encode's word land in either order and lose
/// bytes. Parts in disjoint words commute.
pub(super) fn scratch_spans_race(a: (u64, u64), b: (u64, u64)) -> bool {
    let word = |span: (u64, u64)| (span.0 & !3, scratch_fill_bytes(span.1));
    let (a, b) = (word(a), word(b));
    a.0 < b.1 && b.0 < a.1
}

impl ColourSamplePlan {
    /// Scratch bytes the byte-view copies stage through, or
    /// zero for a shader conversion: the descriptor's byte
    /// space, or a copy's whole pitched rows where those
    /// run past it by their last row's padding, rounded
    /// up to whole words for the fill that zeroes it.
    pub(super) fn scratch_bytes(&self, width: u32, height: u32) -> u64 {
        match self {
            Self::Shader { .. } | Self::SelfWindow { .. } => 0,
            Self::Byte {
                copies,
                row_bytes,
                offset,
                texel_bytes,
                decode,
                ..
            } => {
                // A decode reads whole words at the
                // descriptor's last byte: pad its space
                // to the word it names.
                let descriptor = *offset
                    + u64::from(height.saturating_sub(1)) * u64::from(*row_bytes)
                    + u64::from(width) * u64::from(*texel_bytes)
                    + if decode.is_some() { 3 } else { 0 };
                scratch_fill_bytes(
                    copies
                        .iter()
                        .map(|copy| {
                            copy.shift
                                + u64::from(copy.rows)
                                    * u64::from(copy.pitch_px)
                                    * u64::from(copy.guest_bpp)
                        })
                        .max()
                        .unwrap_or(0)
                        .max(descriptor),
                )
            }
        }
    }

    /// Whether the byte-view copies write every byte the
    /// descriptor upload reads: its tight rows only, at
    /// `offset` and `row_bytes` pitch. Where they do, the
    /// scratch buffer needs no zeroing first - padding
    /// between tight rows is never read, and every read
    /// byte is a copy's write whatever the buffer held.
    /// A shape this cannot prove covered answers false
    /// and keeps the zeroing, so the check may refuse a
    /// covered shape but never claim an uncovered one.
    pub(super) fn byte_rows_covered(&self, width: u32, height: u32) -> bool {
        let Self::Byte {
            copies,
            row_bytes,
            offset,
            texel_bytes,
            ..
        } = self
        else {
            return false;
        };
        let tight = u128::from(width) * u128::from(*texel_bytes);
        if tight == 0 || height == 0 {
            return true;
        }
        // Walking interval ends across copy rows: bounded,
        // so a pathological shape falls back to zeroing
        // instead of spending recording time proving it.
        let mut steps = 0u32;
        for row in 0..height {
            let start = u128::from(*offset) + u128::from(row) * u128::from(*row_bytes);
            let end = start + tight;
            let mut at = start;
            while at < end {
                steps += 1;
                if steps > 8192 {
                    return false;
                }
                let mut reach = at;
                for copy in copies {
                    let pitch = u128::from(copy.pitch_px) * u128::from(copy.guest_bpp);
                    let copy_tight =
                        u128::from(copy.source.width) * u128::from(copy.guest_bpp);
                    if pitch == 0 || copy_tight == 0 || at < u128::from(copy.shift) {
                        continue;
                    }
                    let copy_row = (at - u128::from(copy.shift)) / pitch;
                    if copy_row >= u128::from(copy.rows) {
                        continue;
                    }
                    let row_start = u128::from(copy.shift) + copy_row * pitch;
                    if at < row_start + copy_tight {
                        reach = reach.max(row_start + copy_tight);
                    }
                }
                if reach == at {
                    return false;
                }
                at = reach;
            }
        }
        true
    }
}

/// One cached colour-conversion pipeline, by spec: its
/// descriptor layout, module, layout, pipeline and the
/// single-attachment render pass it draws through. The
/// output is always RGBA8 UNORM; gamma samples it through
/// an sRGB view of the same texels.
pub(super) struct CachedColourConvert {
    pub(super) spec: ColourConvertSpec,
    pub(super) set_layout: vk::DescriptorSetLayout,
    pub(super) module: vk::ShaderModule,
    pub(super) layout: vk::PipelineLayout,
    pub(super) pipeline: vk::Pipeline,
    pub(super) render_pass: vk::RenderPass,
}

impl CachedColourConvert {
    pub(super) fn destroy(&self, device: &ash::Device) {
        // SAFETY: the owner idled the device first, and every
        // handle here was created on it by `colour_convert`.
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_shader_module(self.module, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
            device.destroy_render_pass(self.render_pass, None);
        }
    }
}

/// One cached guest-decode pipeline, by spelling: its
/// descriptor layout, module, layout, pipeline and the
/// single-attachment render pass it draws through.
pub(super) struct CachedGuestDecode {
    pub(super) spec: GuestDecodeSpec,
    pub(super) set_layout: vk::DescriptorSetLayout,
    pub(super) module: vk::ShaderModule,
    pub(super) layout: vk::PipelineLayout,
    pub(super) pipeline: vk::Pipeline,
    pub(super) render_pass: vk::RenderPass,
}

impl CachedGuestDecode {
    pub(super) fn destroy(&self, device: &ash::Device) {
        // SAFETY: the owner idled the device first, and every
        // handle here was created on it by `guest_decode`.
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_shader_module(self.module, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
            device.destroy_render_pass(self.render_pass, None);
        }
    }
}

/// One cached depth-conversion pipeline, by spec and output
/// format: its descriptor layout, module, layout, pipeline
/// and the single-attachment render pass it draws through.
pub(super) struct CachedDepthConvert {
    pub(super) spec: DepthSampleSpec,
    pub(super) format: vk::Format,
    /// The source surface's sample count and whether the
    /// descriptor names its stored grid: both change the
    /// conversion shader's load.
    pub(super) samples: u32,
    pub(super) expand: bool,
    pub(super) set_layout: vk::DescriptorSetLayout,
    pub(super) module: vk::ShaderModule,
    pub(super) layout: vk::PipelineLayout,
    pub(super) pipeline: vk::Pipeline,
    pub(super) render_pass: vk::RenderPass,
}

impl CachedDepthConvert {
    pub(super) fn destroy(&self, device: &ash::Device) {
        // SAFETY: the owner idled the device first, and every
        // handle here was created on it by `depth_convert`.
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_shader_module(self.module, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
            device.destroy_render_pass(self.render_pass, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anisotropy_takes_the_settings_ask_only_to_the_device_ceiling() {
        // The ceiling: the limit where supported,
        // floored at one, and one alone unsupported.
        assert_eq!(anisotropy_ceiling(true, 16.0), 16.0);
        assert_eq!(anisotropy_ceiling(true, 0.5), 1.0);
        assert_eq!(anisotropy_ceiling(false, 16.0), 1.0);
        // The cap: the ask under the ceiling stands,
        // past it the ceiling decides, and a ceiling
        // between levels truncates to the level below.
        for (settings, ceiling, want) in [
            (1, 16.0, 1),
            (2, 16.0, 2),
            (16, 16.0, 16),
            (16, 8.0, 8),
            (16, 1.0, 1),
            (4, 2.5, 2),
            (2, 1.5, 1),
        ] {
            assert_eq!(
                anisotropy_cap(settings, ceiling),
                want,
                "settings {settings} ceiling {ceiling}"
            );
        }
    }
}
