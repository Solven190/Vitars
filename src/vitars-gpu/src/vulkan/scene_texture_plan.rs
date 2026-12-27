//! Planning one texture binding whole: the self-window, direct, convert and depth answers first in their order, then the shape and refusal gates, the mip judgement, the dedup and retained-cache hits, the format gate and the miss. Recorded split of `scene.rs` (the restructure's texture sub-plan slice, `docs/vulkan-restructure.md`, gate 3).

use super::scene_self_window_plan::plan_texture_self_window;
use super::Device;
use super::refusal::IneligibleReason;
use super::refusal::note_texture_refusal;
use super::scene_convert_bind::own_surface_sample_refused;
use super::scene_convert_plan::plan_convert_texture;
use super::scene_depth_plan::plan_depth_texture;
use super::scene_direct_plan::plan_direct_texture;
use super::scene_draw_gate::linear_filter_supported;
use super::scene_draw_loop::DrawnRects;
use super::scene_gates::PlanResult;
use super::scene_gates::refuse_detail;
use super::scene_plan_scene::PlannedScene;
use super::scene_plan_shape::target_bytes;
use super::scene_plan_surface::SampleBind;
use super::scene_plan_texture::TextureDedup;
use super::scene_sample_plan::depth_sample_shape;
use super::scene_texture_hit::plan_texture_cache_hit;
use super::scene_texture_hit::plan_texture_dedup_hit;
use super::scene_texture_hit::plan_texture_miss;
use super::scene_texture_host::TexturePlanHost;
use super::scene_texture_shape::TextureShape;
use super::scene_texture_shape::mip_generation_supported;
use super::scene_texture_shape::rg32_upload_format;
use super::scene_texture_shape::texture_filter_linear;
use super::scene_texture_shape::texture_format_fits;
use super::scene_texture_shape::texture_format_usable;
use super::scene_texture_shape::texture_guest_bytes;
use super::scene_texture_shape::texture_shape;
use super::texture_cache::TextureCacheKey;
use super::translate::address_mode;
use crate::gxm::guest_chain_selected;
use crate::gxm::guest_levels_rule;
use crate::gxm::guest_mip_bytes;
use ash::vk;
use vitars_platform::gpu::GxmDraw;
use vitars_platform::gpu::GxmTexture;
use vitars_platform::gpu::RenderScene;
use vitars_platform::gpu::RttTarget;
use vitars_platform::gpu::TexelSeam;

pub(crate) fn plan_texture(
    host: &mut impl TexturePlanHost,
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
    if let Some(index) = plan_texture_self_window(
        host,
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
        return plan_direct_texture(
            host,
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
        return plan_convert_texture(
            host,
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
        && let Some(index) = plan_depth_texture(
            host, device, scene, target, texture, spec, limits, planned, dedup,
        )?
    {
        return Ok(index);
    }
    let mut shape = plan_texture_shape(
        host,
        scene,
        target,
        texture,
        cube_sampler,
        limits,
        keep_earlier,
    )?;
    let (guest_chain, generate_mips) = judge_texture_mips(device, texture, &mut shape);
    let linear = texture_filter_linear(texture, shape.levels)
        && linear_filter_supported(device, shape.format);
    let cache_key = TextureCacheKey {
        identity: texture.key,
        width: texture.width,
        height: texture.height,
        format: shape.format.as_raw(),
        layers: shape.layers,
        levels: shape.levels,
    };
    if let Some(hit) = plan_texture_dedup_hit(
        host, device, texture, &shape, cache_key, linear, planned, dedup,
    ) {
        return hit;
    }
    judge_texture_format(device, texture, &shape, linear, generate_mips)?;
    if let Some(hit) =
        plan_texture_cache_hit(host, texture, &shape, cache_key, linear, planned, dedup)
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
    plan_texture_miss(
        host,
        texture,
        &shape,
        cache_key,
        linear,
        guest_chain,
        generate_mips,
        planned,
        dedup,
    )
}

/// The planned shape for `texture`, refusing whole
/// where no shape spells it, a retained surface
/// claims its unwritten bytes, its own surface
/// refuses the sample, or an address mode has no
/// spelling.
pub(crate) fn plan_texture_shape(
    host: &impl TexturePlanHost,
    scene: &RenderScene,
    target: &RttTarget,
    texture: &GxmTexture,
    cube_sampler: bool,
    limits: &vk::PhysicalDeviceLimits,
    keep_earlier: bool,
) -> PlanResult<TextureShape> {
    let target_bytes = target_bytes(target);
    let Some(shape) = texture_shape(texture, cube_sampler, limits) else {
        note_texture_refusal(format!(
            "shape {}x{} faces {} cube_sampler {cube_sampler} format {:#x} texel {:?}",
            texture.width, texture.height, texture.faces, texture.base_format, texture.texel
        ));
        return Err(IneligibleReason::Texture.into());
    };
    if !keep_earlier
        && texture.guest_bytes_unwritten
        && host.retained_overlaps(texture.data_addr, texture_guest_bytes(texture))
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
    if address_mode(texture.addr_mode_u).is_none() || address_mode(texture.addr_mode_v).is_none() {
        return refuse_detail(
            IneligibleReason::SamplerState,
            format!(
                "addr modes {} {} format {:#x}",
                texture.addr_mode_u, texture.addr_mode_v, texture.base_format
            ),
        );
    }
    Ok(shape)
}

/// Whether `shape`'s format is usable as `linear` asks
/// and its image answer carries the shape's extent,
/// layers and levels, refusing whole where either
/// fails.
pub(crate) fn judge_texture_format(
    device: &Device,
    texture: &GxmTexture,
    shape: &TextureShape,
    linear: bool,
    generate_mips: bool,
) -> PlanResult<()> {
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
        .is_some_and(|properties| texture_format_fits(&properties, texture, shape));
    if !fits {
        note_texture_refusal(format!(
            "format {:?} cannot carry {}x{} layers {} levels {}",
            shape.format, texture.width, texture.height, shape.layers, shape.levels
        ));
        return Err(IneligibleReason::Texture.into());
    }
    Ok(())
}

/// The guest chain and GPU generation verdicts for
/// `shape`, respelling and downgrading it in place
/// where the format or the device cannot carry the
/// chain as declared.
pub(crate) fn judge_texture_mips(
    device: &Device,
    texture: &GxmTexture,
    shape: &mut TextureShape,
) -> (bool, bool) {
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
        (shape.format, shape.half_convert) =
            rg32_upload_format(texture_filter_linear(texture, shape.levels), |format| {
                device.format_features(format)
            });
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
                .is_some_and(|properties| texture_format_fits(&properties, texture, shape));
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
    (guest_chain, generate_mips)
}
