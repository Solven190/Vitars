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
        // A window of this pass's own target: converting
        // the attachment wins where the pass wrote the
        // window or reads it under its own pixels, an
        // earlier answer stands where it did neither, and
        // the attachment as found answers where nothing
        // earlier does. A shape no exact window spells
        // falls through to the refusals below.
        let mut keep_earlier = false;
        if own_surface_sample_refused(texture, target.data_addr, target_bytes(target)) {
            match judge_self_window(
                texture,
                target,
                planned.samples,
                planned.colour,
                cube_sampler,
                drawn,
                reader,
                direct.is_some(),
            ) {
                Some((spec, SelfDecision::Convert(source))) => {
                    // The single-scene path supplies no
                    // earlier answer: a retained surface
                    // other than this target's own claiming
                    // the unwritten window still refuses,
                    // where the chain's substitution would
                    // have answered or left it to convert.
                    if direct.is_none()
                        && source == SelfWindowSource::Start
                        && texture.guest_bytes_unwritten
                        && self.state.retained.images.keys().any(|key| {
                            *key != retained_key(target)
                                && ranges_overlap(
                                    texture.data_addr,
                                    texture_guest_bytes(texture),
                                    key.0,
                                    surface_bytes(key.3, key.1, key.2, key.4),
                                )
                        })
                    {
                        note_texture_refusal(format!(
                            "self-window retained claim addr {:#x} {}x{}",
                            texture.data_addr, texture.width, texture.height
                        ));
                        return Err(IneligibleReason::Texture.into());
                    }
                    return self.plan_self_window(
                        device, texture, spec, source, limits, planned, dedup,
                    );
                }
                Some((_, SelfDecision::KeepEarlier)) => keep_earlier = true,
                None => {
                    // Substitution judges without the cube
                    // state: a cube sampler over a window
                    // the own attachment wins has no exact
                    // conversion, and the earlier marker it
                    // left is not an answer. Refuse whole
                    // rather than bind stale guest bytes.
                    if cube_sampler
                        && matches!(
                            judge_self_window(
                                texture,
                                target,
                                planned.samples,
                                planned.colour,
                                false,
                                drawn,
                                reader,
                                direct.is_some(),
                            ),
                            Some((_, SelfDecision::Convert(_)))
                        )
                    {
                        note_texture_refusal(format!(
                            "cube self-window addr {:#x} {}x{} target {:#x}",
                            texture.data_addr, texture.width, texture.height, target.data_addr
                        ));
                        return Err(IneligibleReason::Texture.into());
                    }
                    // Substitution already judged the own
                    // attachment does not win and answered
                    // on the CPU, destroying the window
                    // geometry: its answer stands.
                    keep_earlier = matches!(direct, Some(&SampleBind::Earlier));
                }
            }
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
            && let Some(index) =
                self.plan_depth_texture(device, scene, target, texture, spec, limits, planned, dedup)?
        {
            return Ok(index);
        }
        let target_bytes =
            target_bytes(target);
        let Some(mut shape) = texture_shape(texture, cube_sampler, limits) else {
            note_texture_refusal(format!(
                "shape {}x{} faces {} cube_sampler {cube_sampler} format {:#x} texel {:?}",
                texture.width, texture.height, texture.faces, texture.base_format, texture.texel
            ));
            return Err(IneligibleReason::Texture.into());
        };
        if !keep_earlier
            && texture.guest_bytes_unwritten
            && self.state.retained.images.keys().any(|key| {
                ranges_overlap(
                    texture.data_addr,
                    texture_guest_bytes(texture),
                    key.0,
                    surface_bytes(key.3, key.1, key.2, key.4),
                )
            })
        {
            // A retained surface claims these unwritten bytes
            // and no substitution served it (the single-scene
            // path); uploading the snapshot would bind stale
            // guest bytes over pixels only the GPU holds.
            note_texture_refusal(format!(
                "unwritten retained claim addr {:#x} {}x{}",
                texture.data_addr, texture.width, texture.height
            ));
            return Err(IneligibleReason::Texture.into());
        }
        if !keep_earlier && own_surface_sample_refused(texture, target.data_addr, target_bytes) {
            note_texture_refusal(format!(
                "unwritten {} addr {:#x} {}x{} faces {} format {:#x} row {} texel {:?} target {:#x} depth {:#x} stencil {:#x}",
                texture.guest_bytes_unwritten,
                texture.data_addr,
                texture.width,
                texture.height,
                texture.faces,
                texture.base_format,
                texture.row_bytes,
                texture.texel,
                target.data_addr,
                scene.depth_addr,
                scene.stencil_addr
            ));
            return Err(IneligibleReason::Texture.into());
        }
        if address_mode(texture.addr_mode_u).is_none()
            || address_mode(texture.addr_mode_v).is_none()
        {
            return refuse_detail(
                IneligibleReason::SamplerState,
                format!(
                    "addr modes {} {} format {:#x}",
                    texture.addr_mode_u, texture.addr_mode_v, texture.base_format
                ),
            );
        }
        // An RG32F binding respells as half float where
        // its linear ask needs it, the ask judged at the
        // declared levels: a mip-linear ask over a chain
        // the half lanes can generate and filter takes
        // them, where the exact lanes would keep one
        // level and step. The format keys the dedup and
        // the retained cache below, so a point binding of
        // the same texels keeps its own exact image beside
        // the half one.
        if texture.texel == TexelSeam::Rg32Float {
            (shape.format, shape.half_convert) = rg32_upload_format(
                texture_filter_linear(texture, shape.levels),
                |format| device.format_features(format),
            );
        }
        // The guest's own levels, where the snapshot held
        // the whole declared chain, upload as written:
        // generating over them samples a chain the guest
        // never authored. Judged by level count and byte
        // length alone, so a cache hit never forces the
        // lazy decode to prove it.
        let guest_chain = guest_chain_selected(
            guest_levels_rule(),
            shape.levels,
            texture
                .guest_mips
                .as_ref()
                .map(|mips| (mips.levels, mips.bytes)),
            guest_mip_bytes(
                texture.width,
                texture.height,
                shape.levels,
                shape.bytes_per_texel,
                shape.faces,
            ),
        );
        // A chain the guest did not author is generated
        // on the GPU from level 0 where the device can
        // blit it. A float chain exists only that way or
        // as the guest's own - the CPU chain spells RGBA8
        // alone - so where neither holds, or the format's
        // image answer cannot carry the chain's levels
        // and layers, the float image keeps the one level
        // it always had instead of refusing a scene that
        // drew before the declaration was honoured.
        // Judged here, before the identity and cache keys
        // name the level count, so a downgraded binding
        // keys as the one-level image it uploads. RGBA8
        // keeps its CPU chain where the blit is missing.
        let mut generate_mips = shape.levels > 1
            && !guest_chain
            && mip_generation_supported(device.format_features(shape.format));
        if shape.levels > 1 && texture.texel != TexelSeam::Rgba8 {
            let flags = if shape.cube {
                vk::ImageCreateFlags::CUBE_COMPATIBLE
            } else {
                vk::ImageCreateFlags::empty()
            };
            let fits = (generate_mips || guest_chain)
                && device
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
                    .is_some_and(|properties| {
                        texture_format_fits(&properties, texture, &shape)
                    });
            if !fits {
                shape.levels = 1;
                generate_mips = false;
                // A half respelling the mip ask alone
                // forced buys nothing once the chain is
                // gone: the exact lanes stand again, rather
                // than point sampling narrower ones.
                if shape.half_convert && !texture_filter_linear(texture, 1) {
                    shape.format = vk::Format::R32G32_SFLOAT;
                    shape.half_convert = false;
                }
            }
        }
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
        if let Some(hit) = self.plan_texture_cache_hit(
            texture, &shape, identity, cache_key, linear, planned, dedup,
        ) {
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

/// Whether a deduped planned texture may serve a binding
/// filtering as `linear` asks: a nearest binding, or one
/// whose linear proof already ran, needs no device query;
/// a linear binding against an unproven entry runs that
/// one check and records it for the next repeat.
pub(super) fn linear_proof_holds(
    device: &Device,
    planned: &mut PlannedTexture,
    format: vk::Format,
    linear: bool,
) -> bool {
    if !linear || planned.linear_proven {
        return true;
    }
    if !linear_filter_supported(device, format) {
        return false;
    }
    planned.linear_proven = true;
    true
}
