//! The scene gates, defined in
//! `crate::vulkan::scene_gates` and
//! `crate::vulkan::scene_surface_gates` (the
//! restructure's scene planning and judging slice)
//! and imported by the parent module, so every old
//! call site spells them through the new modules
//! unchanged. This shell stays until the swap
//! deletes the old tree, because push tooling cannot
//! delete it in the same commit.
