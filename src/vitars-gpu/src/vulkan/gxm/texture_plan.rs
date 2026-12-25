//! Planning one texture binding: dedup against the
//! textures already planned, format and conversion
//! choice, and the upload the plan names.

use super::*;

impl GxmSceneRenderer {
    pub(super) fn plan_texture(
        &mut self,
        device: &Device,
        scene: &RenderScene,
        target: &RttTarget,
        texture: &GxmTexture,
        cube_sampler: bool,
        limits: &vk::PhysicalDeviceLimits,
        planned: &mut PlannedScene,
        dedup: &mut TextureDedup,
        direct: Option<&SampleBind>,
        drawn: &DrawnRects,
        reader: &GxmDraw,
    ) -> PlanResult<usize> {
        let mut keep_earlier = false;
        if let Some(index) = self.plan_texture_self_window(
            device,
            target,
            texture,
            cube_sampler,
            limits,
            planned,
            dedup,
            direct,
            drawn,
            reader,
            &mut keep_earlier,
        )? {
            return Ok(index);
        }
        if let Some(SampleBind::Direct(colour)) = &direct {
            return self.plan_direct_texture(
                device,
                target,
                texture,
                colour,
                cube_sampler,
                keep_earlier,
                planned,
                dedup,
            );
        }
        if let Some(SampleBind::Convert(convert)) = direct {
            return self.plan_convert_texture(
                device,
                target,
                texture,
                convert,
                cube_sampler,
                keep_earlier,
                limits,
                planned,
                dedup,
            );
        }
        // A depth or stencil plane descriptor a retained surface
        // answers converts from that surface, for a 2D sampler:
        // the converted image is one face, and binding it to a
        // cube sampler would name the wrong dimension. One
        // nothing retained answers falls through to the
        // ordinary path, which refuses its unwritten guest
        // bytes whole.
        if !cube_sampler
            && let Some(spec) = depth_sample_shape(texture, false)
            && let Some(index) = self
                .plan_depth_texture(device, scene, target, texture, spec, limits, planned, dedup)?
        {
            return Ok(index);
        }
        let mut shape =
            self.plan_texture_shape(scene, target, texture, cube_sampler, limits, keep_earlier)?;
        let (guest_chain, generate_mips) = judge_texture_mips(device, texture, &mut shape);
        let linear = texture_filter_linear(texture, shape.levels)
            && linear_filter_supported(device, shape.format);
        let identity = (
            texture.key,
            texture.width,
            texture.height,
            shape.format.as_raw(),
            shape.layers,
            shape.levels,
        );
        let cache_key = TextureCacheKey {
            identity: texture.key,
            width: texture.width,
            height: texture.height,
            format: shape.format.as_raw(),
            layers: shape.layers,
            levels: shape.levels,
        };
        if let Some(hit) = self.plan_texture_dedup_hit(
            device, texture, &shape, identity, cache_key, linear, planned, dedup,
        ) {
            return hit;
        }
        if !texture_format_usable(device.format_features(shape.format), linear) {
            note_texture_refusal(format!(
                "format {:?} not usable linear {linear}",
                shape.format
            ));
            return Err(IneligibleReason::Texture.into());
        }
        // Generating the chain on the GPU, where the
        // device blits it, is what keeps planning cheap:
        // building it on the CPU in planning was the
        // chain's whole plan cost on a title whose declared
        // levels had just started reaching this backend
        // (22 misses a chain, 158ms of texture plan, 32MB
        // staged, against 6 misses and 8MB before the
        // declaration arrived). The blit filters linearly
        // in the format's own space - sRGB levels average
        // in linear light, as the CPU chain's gamma table
        // did, and float levels average in float - and an
        // RGBA8 format the device cannot blit linearly
        // keeps the CPU chain whole.
        // The format's own image answer: a cube or float shape the
        // device cannot create refuses here, not at upload.
        let flags = if shape.cube {
            vk::ImageCreateFlags::CUBE_COMPATIBLE
        } else {
            vk::ImageCreateFlags::empty()
        };
        let fits = device
            .image_format_properties(
                shape.format,
                vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::TRANSFER_DST
                    | if generate_mips {
                        vk::ImageUsageFlags::TRANSFER_SRC
                    } else {
                        vk::ImageUsageFlags::empty()
                    },
                flags,
            )
            .is_some_and(|properties| texture_format_fits(&properties, texture, &shape));
        if !fits {
            note_texture_refusal(format!(
                "format {:?} cannot carry {}x{} layers {} levels {}",
                shape.format, texture.width, texture.height, shape.layers, shape.levels
            ));
            return Err(IneligibleReason::Texture.into());
        }
        if let Some(hit) = self
            .plan_texture_cache_hit(texture, &shape, identity, cache_key, linear, planned, dedup)
        {
            return hit;
        }
        // Miss path only: the upload reads these bytes
        // whole, so their length is judged here and
        // never in front of an identity hit.
        if texture.rgba.len() != shape.expected_bytes {
            note_texture_refusal(format!(
                "decoded {} bytes, shape expects {} ({}x{} faces {})",
                texture.rgba.len(),
                shape.expected_bytes,
                texture.width,
                texture.height,
                texture.faces
            ));
            return Err(IneligibleReason::Texture.into());
        }
        self.plan_texture_miss(
            texture,
            &shape,
            identity,
            cache_key,
            linear,
            guest_chain,
            generate_mips,
            planned,
            dedup,
        )
    }
}
