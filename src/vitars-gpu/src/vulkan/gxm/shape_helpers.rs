//! Emptied shell: the viewport and LOD judgements live in
//! `crate::vulkan::scene_draw_state_plan` (the restructure's sub-plan slice,
//! `docs/vulkan-restructure.md`, gate 3), called by
//! this tree through its imports. The file stays until
//! the swap deletes the old tree, because push tooling
//! cannot delete it in the same commit.
