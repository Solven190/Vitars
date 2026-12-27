//! Descriptor sets for one scene, planned before
//! allocation, defined in
//! `crate::vulkan::descriptor_plan` (the
//! restructure's tenth slice) and re-exported by
//! the parent module, so every old call site
//! spells it through the new module unchanged.
//! This shell stays until the swap deletes the old
//! tree, because push tooling cannot delete it in
//! the same commit.
