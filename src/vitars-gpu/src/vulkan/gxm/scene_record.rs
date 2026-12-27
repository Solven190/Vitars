//! Emptied shell: recording drives the renderer state
//! directly in `crate::vulkan::scene_record` (the
//! restructure's ownership and chain slice,
//! `docs/vulkan-restructure.md`, gate 3); the record
//! host seam is gone. The file stays until the swap
//! deletes the old tree, because push tooling cannot
//! delete it in the same commit.
