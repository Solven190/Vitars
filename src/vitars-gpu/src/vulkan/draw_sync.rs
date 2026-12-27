//! Per-draw recording, defined in
//! `crate::vulkan::draw` (the restructure's sixth
//! slice, under this staging name until `screen.rs`
//! freed the draw name) and called through that
//! module by every old call site. This shell stays
//! until the swap deletes the old tree, because push
//! tooling cannot delete it in the same commit.
