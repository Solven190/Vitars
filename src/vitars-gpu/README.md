# vitars-gpu

The GPU backend: GXM rendering over wgpu, texture transcoding, the shared
cube pipeline, and present scaling.

- `gxm/` turns captured GXM scenes into wgpu render passes.
- `texenc.rs` and `texenc.wgsl` transcode guest textures on the GPU where
  the adapter cannot sample the guest format directly.
- `gpu_state.rs` owns device-facing renderer state and diagnostics.
- Neutral scene and seam types live in `vitars-platform`; guest service
  state and scene capture live in `vitars-core`. Keep guest structures out
  of this crate where the platform seam already carries the needed data.
- Shader translation belongs in `vitars-shader`. This crate binds and
  draws the translated programs; it does not decode GXP itself.
