//! SPIR-V translation and module creation: the one
//! spelling every shader on the direct Vulkan path
//! goes through, guest recompiled modules, renderer
//! conversions and the present quad alike. Sixth
//! slice of the renderer restructure
//! (`docs/vulkan-restructure.md`, gate 3), landed
//! with the per-draw recording, then under the
//! staging name `draw_sync` while the old `draw.rs`
//! carried the present quad; the quad and its
//! filter shaders moved to `screen_quad` with
//! `screen.rs`. The old renderer calls everything
//! here, so the words a driver compiles and the
//! modules it creates are exactly what they were
//! before the move.
//!
//! What stayed in the old tree: the clip fixup
//! judgement, which names planned-draw types and
//! moves when those do.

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
    use super::super::VulkanError;
    use super::{
        FORCE_LOOP_BOUNDING, spirv_lang_version, wgsl_to_spirv, wgsl_to_spirv_entry,
    };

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
    #[test]
    fn dual_source_wgsl_carries_the_index_decoration() {
        // The second blend source is SPIR-V `Index 1` on the
        // location-0 output; without it the driver blends the
        // wrong term however the pipeline is spelled.
        let words = wgsl_to_spirv(
            "enable dual_source_blending;\n\
             struct Out { @location(0) @blend_src(0) g: vec4<f32>, \
                          @location(0) @blend_src(1) f: vec4<f32> }\n\
             @vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }\n\
             @fragment fn fs_main() -> Out { return Out(vec4<f32>(1.0), vec4<f32>(0.5)); }",
        )
        .expect("dual-source WGSL translates");
        // OpDecorate (71), decoration Index (32), value 1.
        assert!(
            words.windows(4).any(|w| w[0] >> 16 == 4 && w[0] & 0xffff == 71 && w[2] == 32 && w[3] == 1),
            "no Index 1 decoration in {words:x?}"
        );
    }

    #[test]
    fn f16_wgsl_carries_the_float16_capability() {
        // The native narrowing arm is only usable if the
        // module the driver gets declares Float16; without
        // the capability the feature enablement is inert.
        let words = wgsl_to_spirv(
            "enable f16;\n\
             @vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }\n\
             @fragment fn fs_main(@location(0) v: f32) -> @location(0) vec4<f32> { \
                 return vec4<f32>(f32(f16(v))); }",
        )
        .expect("f16 WGSL translates");
        // OpCapability (17), capability Float16 (9).
        assert!(
            words.windows(2).any(|w| w[0] >> 16 == 2 && w[0] & 0xffff == 17 && w[1] == 9),
            "no Float16 capability in {words:x?}"
        );
    }

    #[test]
    fn spirv_version_word_follows_the_f16_enable() {
        // Float16 types need SPIR-V 1.3; everything else
        // stays at the 1.0 floor. The version is the
        // header's second word, major over minor.
        let plain = wgsl_to_spirv(
            "@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }\n\
             @fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }",
        )
        .expect("plain WGSL translates");
        assert_eq!(plain[1], 0x0001_0000, "SPIR-V 1.0 without f16");
        let f16 = wgsl_to_spirv(
            "enable f16;\n\
             @vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }\n\
             @fragment fn fs_main(@location(0) v: f32) -> @location(0) vec4<f32> { \
                 return vec4<f32>(f32(f16(v))); }",
        )
        .expect("f16 WGSL translates");
        assert_eq!(f16[1], 0x0001_0300, "SPIR-V 1.3 with f16");
    }

    #[test]
    fn a_translated_guest_module_carries_no_coordinate_adjustment() {
        // The guest module is authored in Vulkan clip
        // space and the clip fixup owns the y sense, so
        // Naga's WebGPU coordinate adjustment stays off.
        // It has no decoration or capability spelling: it
        // lands as an OpFNegate (127) on the position the
        // vertex stage returns. This pair negates nothing
        // of its own, so any OpFNegate in its words is the
        // adjustment, double-flipping the guest scene.
        let words = wgsl_to_spirv(
            "struct VsOut { @builtin(position) position: vec4<f32>, \
                            @location(0) colour: vec4<f32> }\n\
             @vertex fn vs_main(@location(0) position: vec4<f32>, \
                                @location(1) colour: vec4<f32>) -> VsOut { \
                 return VsOut(position, colour); }\n\
             @fragment fn fs_main(@location(0) colour: vec4<f32>) -> @location(0) vec4<f32> { \
                 return colour; }",
        )
        .expect("guest-shaped WGSL translates");
        let mut ops = Vec::new();
        let mut at = 5;
        while at < words.len() {
            ops.push(words[at] & 0xffff);
            at += ((words[at] >> 16).max(1)) as usize;
        }
        assert!(
            !ops.contains(&127),
            "a coordinate adjustment negates the guest position: {ops:?}"
        );
    }

    #[test]
    fn a_guest_loop_carries_no_iteration_counter() {
        // Naga's default loop bounding wraps the loop in
        // a 64-bit counter checked every iteration: an
        // OpIEqual (170) of the counter halves against
        // zero, an OpAll (155) over them, and the
        // decrement store. The guest loop below compares
        // nothing for equality, so either opcode in its
        // module is the counter. The loop itself must
        // survive: OpLoopMerge (246) stays.
        let words = wgsl_to_spirv(
            "@group(0) @binding(0) var<uniform> n: u32;\n\
             @vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }\n\
             @fragment fn fs_main(@location(0) v: f32) -> @location(0) vec4<f32> { \
                 var acc = v; var k = 0u; \
                 loop { if (k >= n) { break; } acc = acc * 1.0001 + v; k += 1u; } \
                 return vec4<f32>(acc); }",
        )
        .expect("loop WGSL translates");
        let mut ops = Vec::new();
        let mut at = 5;
        while at < words.len() {
            ops.push(words[at] & 0xffff);
            at += ((words[at] >> 16).max(1)) as usize;
        }
        assert!(ops.contains(&246), "the loop itself is gone: {ops:?}");
        assert!(
            !ops.contains(&155) && !ops.contains(&170),
            "a loop-bound counter rides every iteration: {ops:?}"
        );
    }

    #[test]
    fn broken_wgsl_is_refused_with_its_reason() {
        match wgsl_to_spirv("@fragment fn fs_main() -> @location(0) vec4<f32> { nope }") {
            Err(VulkanError::Shader(why)) => assert!(!why.is_empty()),
            other => panic!("expected the shader refused, got {other:?}"),
        }
    }

}

// Destination input-attachment rewrite

const OP_CAPABILITY: u32 = 17;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_IMAGE: u32 = 25;
const OP_CONSTANT: u32 = 43;
const OP_CONSTANT_COMPOSITE: u32 = 44;
const OP_TYPE_POINTER: u32 = 32;
const OP_FUNCTION: u32 = 54;
const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_DECORATE: u32 = 71;
const OP_COPY_OBJECT: u32 = 83;
const OP_IMAGE_FETCH: u32 = 95;
const OP_IMAGE_READ: u32 = 98;
const OP_IMAGE: u32 = 100;

const CAPABILITY_INPUT_ATTACHMENT: u32 = 40;
const DECORATION_NON_WRITABLE: u32 = 24;
const DECORATION_BINDING: u32 = 33;
const DECORATION_DESCRIPTOR_SET: u32 = 34;
const DECORATION_INPUT_ATTACHMENT_INDEX: u32 = 43;

/// One instruction's word range in a SPIR-V module.
struct Instr {
    start: usize,
    len: usize,
    opcode: u32,
}

fn instructions(words: &[u32]) -> Option<Vec<Instr>> {
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return None;
    }
    let mut out = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let len = (words[at] >> 16) as usize;
        if len == 0 || at + len > words.len() {
            return None;
        }
        out.push(Instr {
            start: at,
            len,
            opcode: words[at] & 0xffff,
        });
        at += len;
    }
    Some(out)
}

/// Rewrite the destination texture (set 3, binding 1) of a
/// translated module into an input attachment, or `None`
/// when the module does not spell it exactly as the linker
/// declares it. `multisampled` matches the pass's sample
/// count, as the declaration's type does.
pub(crate) fn dest_input_spirv(words: &[u32], multisampled: bool) -> Option<Vec<u32>> {
    let instrs = instructions(words)?;
    let operand = |instr: &Instr, index: usize| -> Option<u32> {
        (index < instr.len).then(|| words[instr.start + index])
    };

    // The destination variable, by its decorations.
    let mut set_of = std::collections::HashMap::new();
    let mut binding_of = std::collections::HashMap::new();
    for instr in &instrs {
        if instr.opcode == OP_DECORATE && instr.len >= 4 {
            match operand(instr, 2)? {
                DECORATION_DESCRIPTOR_SET => {
                    set_of.insert(operand(instr, 1)?, operand(instr, 3)?);
                }
                DECORATION_BINDING => {
                    binding_of.insert(operand(instr, 1)?, operand(instr, 3)?);
                }
                _ => {}
            }
        }
    }
    let var = *set_of
        .iter()
        .find(|(id, set)| **set == 3 && binding_of.get(id) == Some(&1))?
        .0;

    // Its pointer type, the sampled-image type behind it and
    // that type's texel component type.
    let var_instr = instrs
        .iter()
        .find(|instr| instr.opcode == OP_VARIABLE && operand(instr, 2) == Some(var))?;
    let pointer_type = operand(var_instr, 1)?;
    if operand(var_instr, 3)? != 0 {
        return None; // not UniformConstant
    }
    if var_instr.len != 4 {
        return None; // an initializer the re-emitted variable would drop
    }
    let pointer_instr = instrs
        .iter()
        .find(|instr| instr.opcode == OP_TYPE_POINTER && operand(instr, 1) == Some(pointer_type))?;
    if operand(pointer_instr, 2)? != 0 {
        return None;
    }
    // Naga spells a texture loaded without a sampler as a
    // bare image type; a sampled-image wrapper is the other
    // spelling the same declaration can take.
    let pointed_type = operand(pointer_instr, 3)?;
    let image_type = match instrs
        .iter()
        .find(|instr| instr.opcode == 27 && operand(instr, 1) == Some(pointed_type))
    {
        Some(sampled_instr) => operand(sampled_instr, 2)?,
        None => pointed_type,
    };
    let type_instr = instrs
        .iter()
        .find(|instr| instr.opcode == OP_TYPE_IMAGE && operand(instr, 1) == Some(image_type))?;
    // Dim 2D, and the texel component type the clone keeps.
    if operand(type_instr, 3)? != 1 {
        return None;
    }
    let component = operand(type_instr, 2)?;

    // Every load of the variable, and every image extraction
    // and fetch over those loads, must be the destination
    // read the linker spells; anything else fails whole.
    let mut load_ids = std::collections::HashSet::new();
    for instr in &instrs {
        if instr.opcode == OP_LOAD && operand(instr, 3) == Some(var) {
            if operand(instr, 1)? != pointed_type {
                return None;
            }
            load_ids.insert(operand(instr, 2)?);
        }
    }
    if load_ids.is_empty() {
        return None;
    }
    let mut image_ids = std::collections::HashSet::new();
    for instr in &instrs {
        if instr.opcode == OP_IMAGE && load_ids.contains(&operand(instr, 3)?) {
            if operand(instr, 1)? != image_type {
                return None;
            }
            image_ids.insert(operand(instr, 2)?);
        }
    }
    let mut fetches = 0;
    for instr in &instrs {
        if instr.opcode == OP_IMAGE_FETCH {
            let image = operand(instr, 3)?;
            if !image_ids.contains(&image) && !load_ids.contains(&image) {
                continue;
            }
            fetches += 1;
            // Only a Lod operand (single-sample) or a Sample
            // operand (multisampled) may ride the fetch; the
            // read keeps the sample and drops the level.
            if instr.len > 5 {
                let operands = operand(instr, 5)?;
                let known = 0x2 | 0x40;
                if operands & !known != 0 {
                    return None;
                }
                let mut at = 6;
                for bit in [0x1, 0x2, 0x4, 0x8, 0x10, 0x20, 0x40, 0x80] {
                    if operands & bit != 0 {
                        at += 1;
                    }
                }
                if at != instr.len {
                    return None;
                }
            }
        }
    }
    if fetches == 0 {
        return None;
    }

    // Clone the image and pointer types as SubpassData; the
    // shared sampled types stay for the module's textures.
    // A subpass read's coordinate is relative to the
    // fragment, so the read names a constant (0, 0), reusing
    // the module's integer types and zero where it has them.
    let find = |opcode: u32, operands: &[u32]| -> Option<u32> {
        instrs.iter().find_map(|instr| {
            (instr.opcode == opcode
                && instr.len == operands.len() + 2
                && operands
                    .iter()
                    .enumerate()
                    .all(|(i, want)| operand(instr, i + 2) == Some(*want)))
            .then(|| operand(instr, 1))
            .flatten()
        })
    };
    let bound = words[3];
    let mut next_id = bound;
    let mut fresh = || {
        let id = next_id;
        next_id += 1;
        id
    };
    let new_image_type = fresh();
    let new_pointer_type = fresh();
    let int_type = find(OP_TYPE_INT, &[32, 1]);
    let int_type_id = int_type.unwrap_or_else(&mut fresh);
    let zero = instrs.iter().find_map(|instr| {
        (instr.opcode == OP_CONSTANT
            && operand(instr, 1) == Some(int_type_id)
            && instr.len == 4
            && operand(instr, 3) == Some(0))
        .then(|| operand(instr, 2))
        .flatten()
    });
    let zero_id = zero.unwrap_or_else(&mut fresh);
    let vec_type = find(OP_TYPE_VECTOR, &[int_type_id, 2]);
    let vec_type_id = vec_type.unwrap_or_else(&mut fresh);
    let zero_coord = instrs.iter().find_map(|instr| {
        (instr.opcode == OP_CONSTANT_COMPOSITE
            && operand(instr, 1) == Some(vec_type_id)
            && instr.len == 5
            && operand(instr, 3) == Some(zero_id)
            && operand(instr, 4) == Some(zero_id))
        .then(|| operand(instr, 2))
        .flatten()
    });
    let zero_coord_id = zero_coord.unwrap_or_else(&mut fresh);
    let has_capability = instrs.iter().any(|instr| {
        instr.opcode == OP_CAPABILITY && operand(instr, 1) == Some(CAPABILITY_INPUT_ATTACHMENT)
    });
    let last_capability = instrs
        .iter()
        .rev()
        .find(|instr| instr.opcode == OP_CAPABILITY)
        .map(|instr| instr.start);
    let mut out: Vec<u32> = Vec::with_capacity(words.len() + 32);
    out.extend_from_slice(&words[..5]);
    out[3] = next_id;

    // The annotation section gains the input-attachment
    // index beside the variable's binding decoration. The
    // cloned types and the destination variable re-emitted
    // over them go just before the first function, at the
    // end of the type/global section: naga interleaves its
    // globals, so inserting at the first variable can put
    // the clones ahead of declarations they must follow.
    let first_function = instrs
        .iter()
        .find(|instr| instr.opcode == OP_FUNCTION)
        .map(|instr| instr.start)?;
    let mut types_inserted = false;
    for instr in &instrs {
        if instr.opcode == OP_VARIABLE && operand(instr, 2) == Some(var) {
            continue;
        }
        if !types_inserted && instr.start >= first_function {
            if int_type.is_none() {
                out.extend_from_slice(&[(4 << 16) | OP_TYPE_INT, int_type_id, 32, 1]);
            }
            if zero.is_none() {
                out.extend_from_slice(&[(4 << 16) | OP_CONSTANT, int_type_id, zero_id, 0]);
            }
            if vec_type.is_none() {
                out.extend_from_slice(&[(4 << 16) | OP_TYPE_VECTOR, vec_type_id, int_type_id, 2]);
            }
            if zero_coord.is_none() {
                out.extend_from_slice(&[
                    (5 << 16) | OP_CONSTANT_COMPOSITE,
                    vec_type_id,
                    zero_coord_id,
                    zero_id,
                    zero_id,
                ]);
            }
            // OpTypeImage: component, SubpassData, no depth,
            // not arrayed, multisampled as the pass is, sampled
            // operand 2 (input attachment), unknown format.
            out.extend_from_slice(&[
                (9 << 16) | OP_TYPE_IMAGE,
                new_image_type,
                component,
                6,
                0,
                0,
                multisampled as u32,
                2,
                0,
            ]);
            out.extend_from_slice(&[
                (4 << 16) | OP_TYPE_POINTER,
                new_pointer_type,
                0,
                new_image_type,
            ]);
            out.extend_from_slice(&[(4 << 16) | OP_VARIABLE, new_pointer_type, var, 0]);
            types_inserted = true;
        }
        let start = out.len();
        out.extend_from_slice(&words[instr.start..instr.start + instr.len]);
        match instr.opcode {
            OP_CAPABILITY if !has_capability && last_capability == Some(instr.start) => {
                out.extend_from_slice(&[(2 << 16) | OP_CAPABILITY, CAPABILITY_INPUT_ATTACHMENT]);
            }
            OP_LOAD if load_ids.contains(&operand(instr, 2)?) => {
                out[start + 1] = new_image_type;
            }
            OP_IMAGE if image_ids.contains(&operand(instr, 2)?) => {
                // The load already yields the image; the
                // extraction becomes a copy of it.
                out[start] = (instr.len as u32) << 16 | OP_COPY_OBJECT;
                out[start + 1] = new_image_type;
            }
            OP_IMAGE_FETCH => {
                let image = operand(instr, 3)?;
                if image_ids.contains(&image) || load_ids.contains(&image) {
                    // OpImageRead over the same coordinate,
                    // keeping only a Sample operand.
                    let mut read = vec![
                        0,
                        operand(instr, 1)?,
                        operand(instr, 2)?,
                        image,
                        zero_coord_id,
                    ];
                    if instr.len > 5 {
                        let operands = operand(instr, 5)?;
                        if operands & 0x40 != 0 {
                            let mut at = 6;
                            for bit in [0x1, 0x2, 0x4, 0x8, 0x10, 0x20] {
                                if operands & bit != 0 {
                                    at += 1;
                                }
                            }
                            read.push(0x40);
                            read.push(operand(instr, at)?);
                        }
                    }
                    read[0] = (read.len() as u32) << 16 | OP_IMAGE_READ;
                    out.truncate(start);
                    out.extend_from_slice(&read);
                }
            }
            OP_DECORATE
                if operand(instr, 1) == Some(var)
                    && operand(instr, 2) == Some(DECORATION_BINDING) =>
            {
                out.extend_from_slice(&[
                    (4 << 16) | OP_DECORATE,
                    var,
                    DECORATION_INPUT_ATTACHMENT_INDEX,
                    0,
                ]);
                out.extend_from_slice(&[(3 << 16) | OP_DECORATE, var, DECORATION_NON_WRITABLE]);
            }
            _ => {}
        }
    }
    if !types_inserted {
        return None;
    }
    Some(out)
}

#[cfg(test)]
mod dest_input_tests {
    use super::*;

    const WGSL: &str = "
        @group(2) @binding(0) var tex: texture_2d<f32>;
        @group(2) @binding(1) var samp: sampler;
        @group(3) @binding(1) var gxp_dst: texture_2d<f32>;
        @fragment fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
            let dst = textureLoad(gxp_dst, vec2<i32>(pos.xy), 0);
            let sampled = textureSample(tex, samp, pos.xy / 960.0);
            return dst + sampled;
        }";

    #[test]
    fn the_destination_becomes_a_subpass_input() {
        let words = wgsl_to_spirv(WGSL).expect("wgsl translates");
        let rewritten = dest_input_spirv(&words, false).expect("rewrite takes the shape");
        let instrs = instructions(&rewritten).expect("well-formed");
        let ops: Vec<u32> = instrs.iter().map(|instr| instr.opcode).collect();
        assert!(ops.contains(&OP_IMAGE_READ), "no image read: {ops:?}");
        assert!(!ops.contains(&OP_IMAGE_FETCH), "fetch survives: {ops:?}");
        // The sampled texture keeps its sampled-image type:
        // exactly one SubpassData image type exists, beside
        // the shared 2D one.
        let dims: Vec<u32> = instrs
            .iter()
            .filter(|instr| instr.opcode == OP_TYPE_IMAGE)
            .map(|instr| rewritten[instr.start + 3])
            .collect();
        assert_eq!(dims.iter().filter(|dim| **dim == 6).count(), 1, "{dims:?}");
        assert!(dims.contains(&1), "sampled 2D type lost: {dims:?}");
        // The input-attachment index decoration is present.
        assert!(instrs.iter().any(|instr| {
            instr.opcode == OP_DECORATE
                && rewritten[instr.start + 2] == DECORATION_INPUT_ATTACHMENT_INDEX
        }));
        assert!(rewritten[3] > words[3]);
        assert!(instrs.iter().any(|instr| {
            instr.opcode == OP_CAPABILITY
                && rewritten[instr.start + 1] == CAPABILITY_INPUT_ATTACHMENT
        }));
    }

    #[test]
    fn a_module_without_the_destination_is_refused() {
        let words = wgsl_to_spirv(
            "@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }",
        )
        .expect("wgsl translates");
        assert!(dest_input_spirv(&words, false).is_none());
        assert!(dest_input_spirv(&[0; 8], false).is_none());
    }
}
