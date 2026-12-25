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
        // A verified dedup hit has already passed the device
        // proofs below: the identity names the width, height,
        // format, layers and levels they judge. The
        // per-binding checks above still ran, and the decoded
        // length still answers for this spelling's faces.
        if let Some(&index) = dedup.identity.get(&identity) {
            // Identity first, without reading the texels:
            // a lazy decode the planned image or the
            // retained cache already answers by identity
            // is never forced to prove the hit, and its
            // length is the held image's, which already
            // passed the shape. Only where no identity
            // answers are the bytes read, for the exact
            // compare a hash collision owes: the key is a
            // hash of identity inputs, not a proof of
            // equal pixels.
            let existing = &planned.textures[index];
            let mut held_len = (existing.source_len != 0).then_some(existing.source_len);
            let identity_hit = existing
                .source_id
                .as_ref()
                .is_some_and(|id| id.same_decode(&texture.rgba))
                || existing.cached.is_some_and(|(_, view)| {
                    match self.state.textures.lookup(cache_key, &texture.rgba) {
                        Some((cached, len)) if cached.view == view => {
                            held_len = Some(len);
                            true
                        }
                        _ => false,
                    }
                });
            // The held decode's own resident bytes answer
            // the content compare: they are the immutable
            // level 0 the planned image uploads, so no
            // second copy is kept beside the handle. A
            // held decode not yet resident answers nothing
            // here rather than forcing its decode.
            let verified = identity_hit
                || planned.textures[index]
                    .source_id
                    .as_ref()
                    .and_then(Texels::resident_bytes)
                    .is_some_and(|held| held == texture.rgba.as_slice());
            if verified {
                if !linear_proof_holds(
                    device,
                    &mut planned.textures[index],
                    shape.format,
                    linear,
                ) {
                    note_texture_refusal(format!(
                        "format {:?} not usable linear {linear}",
                        shape.format
                    ));
                    return Err(IneligibleReason::Texture.into());
                }
                // The held length judges the shape: an
                // identity hit never reads its own bytes
                // to learn it, and a content hit compared
                // equal to the held source.
                if held_len.is_some_and(|len| len != shape.expected_bytes) {
                    note_texture_refusal(format!(
                        "decoded {} bytes, shape expects {} ({}x{} faces {})",
                        held_len.unwrap_or(0),
                        shape.expected_bytes,
                        texture.width,
                        texture.height,
                        texture.faces
                    ));
                    return Err(IneligibleReason::Texture.into());
                }
                self.state.texture_hits += 1;
                return Ok(index);
            }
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
        // A retained image with these exact bytes samples as
        // it stands: no staging, no mip chain, no upload.
        // Nothing between planning and execution evicts, and
        // eviction itself waits for a scene fence, so the
        // image outlives the submission that names it.
        if let Some((cached, held_len)) =
            self.state.textures.lookup(cache_key, &texture.rgba)
        {
            // The held length judges this spelling's
            // shape; reading the decode to learn it is
            // exactly the forced work the hit avoids.
            if held_len != shape.expected_bytes {
                note_texture_refusal(format!(
                    "decoded {held_len} bytes, shape expects {} ({}x{} faces {})",
                    shape.expected_bytes, texture.width, texture.height, texture.faces
                ));
                return Err(IneligibleReason::Texture.into());
            }
            let cached = (cached.image, cached.view);
            let index = planned.textures.len();
            planned.textures.push(PlannedTexture {
                width: texture.width,
                height: texture.height,
                levels: shape.levels,
                layers: shape.layers,
                cube: shape.cube,
                format: shape.format,
                source_len: held_len,
                source_id: Some(texture.rgba.clone()),
                copies: Vec::new(),
                depth_sample: None,
                colour_sample: None,
                cache_key: Some(cache_key),
                cached: Some(cached),
                direct: false,
                linear_proven: linear,
                upload_bytes: 0,
                generate_mips: false,
            });
            dedup.identity.entry(identity).or_insert(index);
            self.state.texture_hits += 1;
            return Ok(index);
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
        self.state.texture_misses += 1;
        self.state.textures.note_miss(cache_key, &texture.rgba);
        // Name each distinct miss once, under the shared
        // diagnostic cap: address and shape decide churn
        // against genuinely dynamic content, and a title
        // streaming endless distinct textures must not
        // grow the logged set or the log without bound.
        note_once_keyed(
            format!(
                "texture miss {:#x} {}x{} fmt {:#x}",
                texture.data_addr, texture.width, texture.height, texture.base_format
            ),
            || {
                format!(
                    "texture miss addr {:#x} {}x{} fmt {:#x} levels {} bytes {}",
                    texture.data_addr,
                    texture.width,
                    texture.height,
                    texture.base_format,
                    shape.levels,
                    shape.expected_bytes
                )
            },
        );
        let staging_start = planned.staging_len;
        // Reserve the filled staging a miss will produce
        // up front: a generated chain or a half
        // conversion. A plain copy stages direct from
        // its decode and reserves nothing. A mip chain
        // is under twice level 0. Growth at least
        // doubles the capacity: an exact reserve a miss
        // reallocates and copies the whole staging arena
        // again for nearly every miss in a scene.
        // Staging texels: four bytes under the half
        // respelling, the decoded width otherwise. That
        // is also the image's texel width in every
        // spelling, so the chain accounting below prices
        // a half-respelled chain at four bytes a texel,
        // not the decoded eight.
        let staging_bpt = if shape.half_convert {
            4
        } else {
            shape.bytes_per_texel
        };
        // Staging carries each face the image actually
        // samples once: every cube face, the one flat face
        // a cube sampler replicates over its six layers, or
        // face 0 of a cube on a 2D sampler. Every layer's
        // copy reads its face's one staging, replicated
        // layers included, in every branch below.
        let built_faces = if shape.cube { shape.faces } else { 1 };
        let cpu_chain = !(guest_chain && shape.levels > 1)
            && shape.levels > 1
            && !generate_mips;
        let want = if cpu_chain || (shape.half_convert && guest_chain && shape.levels > 1) {
            shape.expected_bytes * 2
        } else if shape.half_convert {
            shape.expected_bytes / shape.bytes_per_texel * staging_bpt * built_faces as usize
                / shape.faces.max(1) as usize
        } else {
            0
        };
        if planned.staging.capacity() - planned.staging.len() < want {
            planned
                .staging
                .reserve(want.max(planned.staging.capacity()));
        }
        let mut copies = Vec::with_capacity((shape.levels * shape.layers) as usize);
        // One face's chain bytes; the cache accounts the
        // chain whole over every layer however it is
        // produced, while staging below may carry level 0
        // alone where the GPU generates the rest.
        let chain_bytes: usize = (0..shape.levels)
            .map(|level| {
                (texture.width >> level).max(1) as usize
                    * (texture.height >> level).max(1) as usize
                    * staging_bpt
            })
            .sum();
        if guest_chain && shape.levels > 1 {
            // The guest's chain stages whole, level for
            // level per face the image samples; a
            // replicated flat face reads the one staged
            // chain from every layer. The decode is read
            // here, on the miss, and nowhere on a hit.
            let mips = texture.guest_mips.as_ref().expect("judged above");
            if mips.texels.len() != mips.bytes {
                note_texture_refusal(format!(
                    "guest mip bytes {} of {} declared",
                    mips.texels.len(),
                    mips.bytes
                ));
                return Err(IneligibleReason::Texture.into());
            }
            let face_bytes = shape.expected_bytes / shape.faces as usize;
            let guest_face_bytes = mips.bytes / shape.faces as usize;
            let mut offsets = Vec::with_capacity((built_faces * shape.levels) as usize);
            for face in 0..built_faces as usize {
                // Level 0 from the decode, the rest from
                // the guest chain, each piece converted
                // where the half respelling asks.
                let mut cursor = 0usize;
                for level in 0..shape.levels {
                    let w = (texture.width >> level).max(1) as usize;
                    let h = (texture.height >> level).max(1) as usize;
                    let piece = w * h * shape.bytes_per_texel;
                    let (source, range) = if level == 0 {
                        let at = face * face_bytes;
                        (texture.rgba.clone(), at..at + piece)
                    } else {
                        let at = face * guest_face_bytes + cursor;
                        cursor += piece;
                        (mips.texels.clone(), at..at + piece)
                    };
                    let offset = if shape.half_convert {
                        let staged = piece / shape.bytes_per_texel * staging_bpt;
                        let src = &source[range];
                        // SAFETY: the conversion writes every
                        // staged byte and reads none of it.
                        unsafe {
                            planned.staging_filled(staged, staging_bpt, |dst| {
                                rg32_to_half_into(dst, src)
                            })?
                        }
                    } else {
                        planned.staging_direct(source, range, staging_bpt)?
                    };
                    offsets.push(offset);
                }
            }
            for layer in 0..shape.layers {
                let face = (layer % shape.faces) as usize;
                for level in 0..shape.levels {
                    copies.push(PlannedCopy {
                        offset: offsets[face * shape.levels as usize + level as usize],
                        width: (texture.width >> level).max(1),
                        height: (texture.height >> level).max(1),
                        level,
                        layer,
                    });
                }
            }
        } else if shape.levels > 1 && !generate_mips {
            // The chains build straight into staging at
            // the alignment each level's copy would have
            // taken as separate pieces: every level is
            // a whole number of texels, so the levels sit
            // back to back at the same offsets, and the
            // planning budget refuses at the same size.
            // Layer-major, as the wgpu upload lays them out:
            // every level of one face, then the next face.
            let base = planned
                .staging_len
                .next_multiple_of(shape.bytes_per_texel.max(1));
            if base + chain_bytes * built_faces as usize > 512 * 1024 * 1024 {
                return Err(refuse_err(IneligibleReason::ResourceLimit).into());
            }
            let face_bytes = shape.expected_bytes / shape.faces as usize;
            let mut chain_levels = 0;
            let built = planned.staging_built(shape.bytes_per_texel, |staging| {
                chain_levels = build_mip_chain_into(
                    staging,
                    texture.width,
                    texture.height,
                    built_faces,
                    &texture.rgba[..face_bytes * built_faces as usize],
                    texture.gamma,
                    shape.levels,
                );
            });
            debug_assert_eq!(built as usize, base);
            debug_assert_eq!(chain_levels, shape.levels);
            debug_assert_eq!(
                planned.staging_len,
                base + chain_bytes * built_faces as usize
            );
            for layer in 0..shape.layers {
                // A replicated flat face reads the one built
                // chain from every layer; a cube face reads
                // its own.
                let mut cursor = base + (layer % shape.faces) as usize * chain_bytes;
                for level in 0..shape.levels {
                    let w = (texture.width >> level).max(1);
                    let h = (texture.height >> level).max(1);
                    copies.push(PlannedCopy {
                        offset: cursor as u64,
                        width: w,
                        height: h,
                        level,
                        layer,
                    });
                    cursor += w as usize * h as usize * shape.bytes_per_texel;
                }
            }
        } else {
            // Level 0 alone, staged per built face: a
            // replicated flat face stages once and every
            // layer's copy reads that staging, as the chain
            // branches above already stage it.
            let face_bytes = shape.expected_bytes / shape.faces as usize;
            let staging_face_bytes = face_bytes / shape.bytes_per_texel * staging_bpt;
            let mut offsets = Vec::with_capacity(built_faces as usize);
            for face in 0..built_faces as usize {
                let range = face * face_bytes..face * face_bytes + face_bytes;
                let offset = if shape.half_convert {
                    let src = &texture.rgba[range];
                    // Convert straight into the staging
                    // reservation: no half-sized temporary
                    // beside the decoded source, and no
                    // zero-fill under bytes the conversion
                    // overwrites whole.
                    // SAFETY: the conversion writes every
                    // staged byte and reads none of it.
                    unsafe {
                        planned.staging_filled(staging_face_bytes, staging_bpt, |dst| {
                            rg32_to_half_into(dst, src)
                        })?
                    }
                } else {
                    planned.staging_direct(
                        texture.rgba.clone(),
                        range,
                        shape.bytes_per_texel,
                    )?
                };
                offsets.push(offset);
            }
            for layer in 0..shape.layers {
                copies.push(PlannedCopy {
                    offset: offsets[(layer % shape.faces) as usize],
                    width: texture.width,
                    height: texture.height,
                    level: 0,
                    layer,
                });
            }
        }
        let index = planned.textures.len();
        planned.textures.push(PlannedTexture {
            width: texture.width,
            height: texture.height,
            levels: shape.levels,
            layers: shape.layers,
            cube: shape.cube,
            format: shape.format,
            source_len: texture.rgba.len(),
            source_id: Some(texture.rgba.clone()),
            copies,
            depth_sample: None,
            colour_sample: None,
            cache_key: Some(cache_key),
            cached: None,
            direct: false,
            linear_proven: linear,
            // The cache accounts the image whole - chain
            // over every layer, one level included - however
            // little staging carried it: a replicated face
            // staged once still lands in six layers.
            upload_bytes: (chain_bytes * shape.layers as usize) as u64,
            generate_mips,
        });
        self.state.texture_upload_bytes +=
            (planned.staging_len - staging_start) as u64;
        dedup.identity.entry(identity).or_insert(index);
        Ok(index)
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
