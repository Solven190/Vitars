# vitars-gpu

The GPU backend: the direct Vulkan renderer.

- `renderer/` judges guest GXM chains whole and records eligible
  chains on Vulkan pipelines; a refused chain presents the
  whole-frame software picture through the same swapchain.
- Guest shading is recompiled to WGSL as an intermediate form and
  translated by naga to SPIR-V. WGSL names that intermediate form,
  not a graphics backend.
