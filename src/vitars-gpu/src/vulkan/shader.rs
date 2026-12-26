//! SPIR-V translation and module creation: the one
//! spelling every shader on the direct Vulkan path
//! goes through, guest recompiled modules, renderer
//! conversions and the present quad alike. Sixth
//! slice of the renderer restructure
//! (`docs/vulkan-restructure.md`, gate 3), landed
//! with the per-draw recording in `draw_sync`
//! because the old `draw.rs` still carries the
//! present quad under the target draw name; the old
//! renderer calls everything here, so the words a
//! driver compiles and the modules it creates are
//! exactly what they were before the move.
//!
//! What stayed in the old tree: the clip fixup
//! judgement, which names planned-draw types and
//! moves when those do, and the present filter
//! shaders, which are screen work and move with
//! `screen.rs`.

use ash::vk;

use super::VulkanError;

/// No forced loop bounding. Naga's default wraps
/// every loop in a 64-bit iteration counter - a
/// vec2 load, compare, decrement and store on
/// EVERY iteration, plus an extra break block -
/// as a WebGPU safety measure against shaders
/// that never terminate. These shaders are the
/// guest's own and the renderer's conversions:
/// a guest loop that never terminates hangs the
/// console's GPU too, and the counter's bound is
/// 2^64 iterations, which no watchdog lets a draw
/// reach, so the counter changes no terminating
/// program's result. It only taxes every
/// iteration of every guest tap, bone and
/// conversion loop, and its extra block stands
/// between the driver and unrolling a fixed-trip
/// loop.
const FORCE_LOOP_BOUNDING: bool = false;

/// The SPIR-V version one module's words carry:
/// float16 types need SPIR-V 1.3, which a device
/// offering shader float16 (Vulkan 1.1 or newer)
/// accepts; everything else stays at the 1.0 floor
/// every device here was opened against.
fn spirv_lang_version(wgsl: &str) -> (u8, u8) {
    if wgsl.contains("enable f16") {
        (1, 3)
    } else {
        (1, 0)
    }
}

/// Translate WGSL to the SPIR-V words a Vulkan shader module takes. The
/// module is validated before translation, so a shader the recompiler
/// would not have shipped is refused here with its reason, never handed
/// to the driver to reject opaquely. The direct shaders are authored in
/// Vulkan clip space, so Naga's WebGPU coordinate adjustment, which
/// negates position y by default, is off: left on it double-flipped
/// guest scenes against the clip fixup's own y negation, and the
/// present quad had to pre-flip to compensate.
pub(crate) fn wgsl_to_spirv(wgsl: &str) -> Result<Vec<u32>, VulkanError> {
    wgsl_to_spirv_entry(wgsl, None)
}

/// As [`wgsl_to_spirv`], translating one named entry
/// point alone where one is named: an elided fragment
/// never reaches the words, so neither the SPIR-V
/// writer nor the driver compiles its body.
pub(crate) fn wgsl_to_spirv_entry(
    wgsl: &str,
    entry: Option<&str>,
) -> Result<Vec<u32>, VulkanError> {
    let module =
        naga::front::wgsl::parse_str(wgsl).map_err(|e| VulkanError::Shader(e.to_string()))?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .map_err(|e| VulkanError::Shader(e.to_string()))?;
    let mut options = naga::back::spv::Options {
        lang_version: spirv_lang_version(wgsl),
        force_loop_bounding: FORCE_LOOP_BOUNDING,
        ..Default::default()
    };
    // No ADJUST_COORDINATE_SPACE, for the reason on
    // `wgsl_to_spirv`: the shaders are authored in
    // Vulkan clip space already.
    options
        .flags
        .remove(naga::back::spv::WriterFlags::ADJUST_COORDINATE_SPACE);
    let pipeline = entry.map(|entry_point| naga::back::spv::PipelineOptions {
        shader_stage: naga::ShaderStage::Vertex,
        entry_point: entry_point.to_string(),
    });
    naga::back::spv::write_vec(&module, &info, &options, pipeline.as_ref())
        .map_err(|e| VulkanError::Shader(e.to_string()))
}

/// Create the shader module one set of SPIR-V words
/// names. The words are borrowed for the call only;
/// the module is the caller's to destroy, as every
/// creation site spelled it before.
pub(crate) fn create_shader_module(
    device: &ash::Device,
    words: &[u32],
) -> Result<vk::ShaderModule, VulkanError> {
    let info = vk::ShaderModuleCreateInfo::default().code(words);
    // SAFETY: info and the words it borrows outlive the call.
    Ok(unsafe { device.create_shader_module(&info, None) }?)
}

#[cfg(test)]
mod tests {
    use super::{FORCE_LOOP_BOUNDING, spirv_lang_version, wgsl_to_spirv_entry};

    #[test]
    fn the_spirv_rules_stay_spelled_once() {
        // The restructure preserves these exactly; a
        // change here is a graphics change, not a move.
        assert!(!FORCE_LOOP_BOUNDING);
        assert_eq!(spirv_lang_version("@fragment fn fs_main() {}"), (1, 0));
        assert_eq!(
            spirv_lang_version("enable f16;\n@fragment fn fs_main() {}"),
            (1, 3)
        );
    }

    #[test]
    fn a_named_entry_translates_alone() {
        // The elided fragment never reaches the words:
        // translating the vertex entry of a pair whose
        // fragment names a uniform the vertex does not
        // carries no descriptor for it, where the whole
        // module would.
        let wgsl = "@group(0) @binding(0) var<uniform> n: f32;\n\
             @vertex fn vs_main() -> @builtin(position) vec4<f32> \
                 { return vec4<f32>(0.0); }\n\
             @fragment fn fs_main() -> @location(0) vec4<f32> \
                 { return vec4<f32>(n); }";
        let whole = wgsl_to_spirv_entry(wgsl, None).expect("the pair translates");
        let vertex =
            wgsl_to_spirv_entry(wgsl, Some("vs_main")).expect("the vertex entry translates");
        assert!(
            vertex.len() < whole.len(),
            "the elided fragment still reaches the words: {} against {}",
            vertex.len(),
            whole.len()
        );
    }
}
