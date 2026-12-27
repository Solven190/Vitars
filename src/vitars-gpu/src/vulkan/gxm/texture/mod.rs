//! Texture planning, retention and texel spelling.
//!
//! One bound texture's path through a scene: its planned
//! shape and gates, the dedup and retained-cache hits that
//! answer a repeat without an upload, the miss that stages
//! and uploads it, the images and upload recording that
//! land it on the GPU, and the guest texel encode and
//! decode its formats spell. Scene, chain and descriptor
//! planning stay in the parent module; this folder owns
//! only what a texture itself needs.

mod texel_codec;
pub(super) mod texel_decode;
mod texel_encode;
mod texture_cache;
mod texture_cache_hit;
mod texture_dedup;
mod texture_dedup_hit;
mod texture_entry;
mod texture_format_gate;
mod texture_images;
mod texture_mip_plan;
mod texture_miss;
mod texture_miss_charge;
mod texture_miss_plan;
mod texture_plan;
mod texture_shape;
mod texture_shape_gate;
mod texture_stage;
mod texture_upload_record;

pub(super) use texel_codec::*;
pub(super) use texel_encode::*;
pub(super) use texture_dedup::{TextureDedup, convert_dedup_hash, direct_bind_index};
pub(super) use texture_format_gate::*;
pub(super) use texture_mip_plan::*;
pub(super) use crate::vulkan::texture_cache::{
    CachedTextureImage, TEXTURE_CACHE_CAP_BYTES, TextureCache, TextureCacheKey,
    TextureMissReasons,
};
#[cfg(test)]
pub(super) use crate::vulkan::texture_cache::EVICTED_RING_CAP;
pub(super) use texture_shape::*;
pub(super) use texture_stage::*;
pub(super) use texture_upload_record::*;
