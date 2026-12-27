//! The persisted driver pipeline cache, defined in
//! `crate::vulkan::driver_cache` (the restructure's
//! ninth slice) and re-exported by the parent module,
//! so every old call site spells it through the new
//! module unchanged. This shell stays until the swap
//! deletes the old tree, because push tooling cannot
//! delete it in the same commit.
