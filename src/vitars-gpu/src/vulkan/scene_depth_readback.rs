//! Reading depth and plane images back into guest bytes.
//! Recorded split of `scene.rs` (the restructure's
//! ownership and chain slice, `docs/vulkan-restructure.md`,
//! gate 3).

use super::Device;
use super::VulkanError;
use super::scene_depth_image::DepthImage;
use super::scene_depth_store::DepthStore;
use super::scene_depth_store::depth_copy_texel_bytes;
use super::scene_depth_store::encode_guest_depth;
use super::scene_plan_plane::PlaneWriter;
use super::scene_plan_surface::DepthKey;
use super::scene_plane_geometry::PlaneBytes;
use super::scene_plane_geometry::PlaneRect;
use super::scene_plane_geometry::PlaneRequest;
use super::scene_plane_geometry::PlaneSegment;
use super::scene_plane_geometry::plane_copy_rects;
use super::scene_readback::ReadbackPool;
use super::scene_readback::copy_depth_regions;
use super::scene_shape_detail::note_once;
use super::translate::has_stencil;
use ash::vk;

/// One aspect rectangle's copy region into `offset` of
/// the host buffer, its rows tight at the rectangle's
/// own width.
fn depth_copy_region(
    aspect: vk::ImageAspectFlags,
    rect: PlaneRect,
    offset: u64,
) -> vk::BufferImageCopy {
    vk::BufferImageCopy::default()
        .buffer_offset(offset)
        .buffer_row_length(rect.width)
        .buffer_image_height(rect.height)
        .image_subresource(vk::ImageSubresourceLayers {
            aspect_mask: aspect,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        })
        .image_offset(vk::Offset3D {
            x: rect.x as i32,
            y: rect.y as i32,
            z: 0,
        })
        .image_extent(vk::Extent3D {
            width: rect.width,
            height: rect.height,
            depth: 1,
        })
}

/// One retained depth-stencil image's guest plane bytes,
/// tight rows: the aspect copies encoded in the guest
/// form, depth and separate stencil. `None` where the
/// device format cannot carry a plane the guest named:
/// writing half a surface would leave the other plane
/// stale beside fresh bytes, so the whole read is held
/// back instead. The image rests in transfer-source
/// layout, its writer's fence waited by the caller.
#[allow(clippy::too_many_arguments)]
pub(crate) fn read_depth_image_guest(
    pool: &mut ReadbackPool,
    device: &Device,
    image: vk::Image,
    format: vk::Format,
    width: u32,
    height: u32,
    guest_format: u32,
    write_depth: bool,
    write_stencil: bool,
) -> Result<Option<(Vec<u8>, Vec<u8>)>, VulkanError> {
    let Some(texel_bytes) = depth_copy_texel_bytes(format) else {
        return Ok(None);
    };
    let texels = width as u64 * height as u64;
    let depth_bytes = if write_depth { texels * texel_bytes } else { 0 };
    let stencil_offset = depth_bytes.div_ceil(4) * 4;
    let stencil_bytes = if write_stencil { texels } else { 0 };
    let whole = PlaneRect {
        stencil: false,
        x: 0,
        y: 0,
        width,
        height,
    };
    let mut regions = Vec::new();
    if write_depth {
        regions.push(depth_copy_region(vk::ImageAspectFlags::DEPTH, whole, 0));
    }
    if write_stencil {
        regions.push(depth_copy_region(
            vk::ImageAspectFlags::STENCIL,
            whole,
            stencil_offset,
        ));
    }
    let copied = copy_depth_regions(
        pool,
        device,
        image,
        stencil_offset + stencil_bytes,
        &regions,
    )?;
    let copied_stencil =
        &copied[stencil_offset as usize..(stencil_offset + stencil_bytes) as usize];
    let depth = if write_depth {
        match encode_guest_depth(
            guest_format,
            format,
            &copied[..depth_bytes as usize],
            copied_stencil,
            texels as usize,
        ) {
            Some(depth) => depth,
            None => return Ok(None),
        }
    } else {
        Vec::new()
    };
    // A packed surface's stencil already rode into the
    // depth word; only a separate plane writes its own.
    let stencil = if write_stencil && guest_format != 0x0126_6000 {
        copied_stencil.to_vec()
    } else {
        Vec::new()
    };
    Ok(Some((depth, stencil)))
}

/// The retained depth image a plane writer left, newest
/// store first: kept for a sample, staged by its store,
/// then the committed surface an earlier frame stored
/// under the same key. The CPU crossing and the GPU
/// patch resolve the writer through this one lookup, so
/// neither can name a surface the other would not.
pub(crate) fn plane_source_image(
    sampled: &DepthStore<DepthImage>,
    pending: &DepthStore<DepthImage>,
    committed: &DepthStore<DepthImage>,
    writer: &PlaneWriter,
) -> Option<(DepthKey, vk::Image)> {
    [sampled, pending, committed]
        .iter()
        .flat_map(|store| store.entries.iter())
        .find(|(key, entry)| {
            key.addr == writer.depth_addr
                && key.width == writer.width
                && key.height == writer.height
                && key.samples == 1
                && (!writer.has_stencil_plane() || entry.stencil_addr == writer.stencil_addr)
        })
        .map(|(key, entry)| (*key, entry.payload.image))
}

/// One plane writer's requested guest bytes from the
/// retained depth surface it left in-chain, newest
/// store first: kept for a sample, staged by its store,
/// then the committed surface an earlier frame stored
/// under the same key. Only the texel rectangles
/// covering the request's ranges copy and encode - a
/// boundary sliver crosses as its own texels, not the
/// whole plane behind a fence drain - and the pieces
/// returned name their tight offsets, byte for byte
/// what the whole-plane read injected at those offsets.
/// `None` where no store holds it - a later write
/// retired it, or the device format cannot carry its
/// stencil - and the mixed reconstruction refuses
/// rather than injecting zeroes.
pub(crate) fn read_plane_guest_bytes(
    pool: &mut ReadbackPool,
    device: &Device,
    sampled: &DepthStore<DepthImage>,
    pending: &DepthStore<DepthImage>,
    committed: &DepthStore<DepthImage>,
    request: &PlaneRequest<'_>,
) -> Result<Option<PlaneBytes>, VulkanError> {
    let writer = request.writer;
    let Some((key, image)) = plane_source_image(sampled, pending, committed, writer) else {
        return Ok(None);
    };
    let format = vk::Format::from_raw(key.format);
    if writer.writes_stencil() && !has_stencil(format) {
        return Ok(None);
    }
    let Some(texel_bytes) = depth_copy_texel_bytes(format) else {
        return Ok(None);
    };
    let Some(rects) = plane_copy_rects(writer, request.ranges) else {
        return Ok(None);
    };
    if rects.is_empty() {
        return Ok(Some(PlaneBytes {
            segments: Vec::new(),
            copied_bytes: 0,
        }));
    }
    // Lay the aspect copies out in one host buffer,
    // each region four-aligned as a copy offset must
    // be: a depth rectangle's depth aspect, plus its
    // stencil aspect where the packed guest word
    // carries the stencil byte; a stencil rectangle's
    // stencil aspect alone.
    struct Laid {
        rect: PlaneRect,
        depth_at: u64,
        stencil_at: u64,
    }
    let mut regions = Vec::new();
    let mut laid = Vec::with_capacity(rects.len());
    let mut total = 0u64;
    let mut copied_bytes = 0u64;
    for rect in rects {
        let texels = rect.width as u64 * rect.height as u64;
        let (mut depth_at, mut stencil_at) = (0, 0);
        if rect.stencil {
            total = total.div_ceil(4) * 4;
            stencil_at = total;
            regions.push(depth_copy_region(
                vk::ImageAspectFlags::STENCIL,
                rect,
                total,
            ));
            total += texels;
            copied_bytes += texels;
        } else {
            total = total.div_ceil(4) * 4;
            depth_at = total;
            regions.push(depth_copy_region(vk::ImageAspectFlags::DEPTH, rect, total));
            total += texels * texel_bytes;
            copied_bytes += texels * texel_bytes;
            if writer.guest_format == 0x0126_6000 {
                total = total.div_ceil(4) * 4;
                stencil_at = total;
                regions.push(depth_copy_region(
                    vk::ImageAspectFlags::STENCIL,
                    rect,
                    total,
                ));
                total += texels;
                copied_bytes += texels;
            }
        }
        laid.push(Laid {
            rect,
            depth_at,
            stencil_at,
        });
    }
    let copied = copy_depth_regions(pool, device, image, total, &regions)?;
    // Encode each rectangle's texels in the guest form
    // and spell them as one tight piece a row, at the
    // offset that row holds in the whole plane.
    let mut segments = Vec::new();
    for laid in &laid {
        let rect = laid.rect;
        let texels = rect.width as usize * rect.height as usize;
        let guest = if rect.stencil {
            copied[laid.stencil_at as usize..laid.stencil_at as usize + texels].to_vec()
        } else {
            let depth = &copied
                [laid.depth_at as usize..laid.depth_at as usize + texels * texel_bytes as usize];
            let stencil = if writer.guest_format == 0x0126_6000 {
                &copied[laid.stencil_at as usize..laid.stencil_at as usize + texels]
            } else {
                &[][..]
            };
            match encode_guest_depth(writer.guest_format, format, depth, stencil, texels) {
                Some(guest) => guest,
                None => return Ok(None),
            }
        };
        let sample = if rect.stencil {
            1
        } else {
            writer.depth_sample_bytes()
        };
        let row_bytes = rect.width as usize * sample;
        for row in 0..rect.height as usize {
            segments.push(PlaneSegment {
                stencil: rect.stencil,
                offset: ((rect.y as usize + row) * writer.width as usize + rect.x as usize)
                    * sample,
                bytes: guest[row * row_bytes..(row + 1) * row_bytes].to_vec(),
            });
        }
    }
    // Price the crossing against the whole-plane read
    // it replaces, so the next phone log proves the
    // copy shrank and by how much.
    let whole_texels = writer.width as u64 * writer.height as u64;
    let whole_bytes = whole_texels
        * ((if writer.writes_depth() {
            texel_bytes
        } else {
            0
        }) + u64::from(writer.writes_stencil()));
    note_once(format!(
        "mixed plane subrect copy {}x{} guest_format {:#x} ranges {} range_bytes {} copied_bytes {} whole_bytes {}",
        writer.width,
        writer.height,
        writer.guest_format,
        request.ranges.len(),
        request.ranges.iter().map(|range| range.len).sum::<usize>(),
        copied_bytes,
        whole_bytes
    ));
    Ok(Some(PlaneBytes {
        segments,
        copied_bytes,
    }))
}
