//! Destination reads through an input attachment.
//!
//! A fragment program that reads the destination colour used
//! to split the pass at every such draw: end the pass, copy
//! the whole attachment, resume loading both attachments -
//! on a tiler a tile store, a full-surface copy and a tile
//! reload a draw, however many destination readers the scene
//! holds. The colour attachment is already in tile memory,
//! so the same read is an input attachment: attachment 0
//! named again as the subpass's input, a by-region
//! self-dependency, and a barrier between the draws that
//! wrote colour and the draw that reads it. No copy, no
//! pass restart, and the depth surface is never stored and
//! reloaded to serve a colour read.
//!
//! WGSL has no subpass-input type, so the linked module
//! still declares the destination as a sampled texture at
//! set 3 binding 1 and loads it at the fragment coordinate.
//! The SPIR-V naga emits for that declaration is rewritten
//! here, after translation and before shader creation: the
//! variable's type becomes a `SubpassData` image, its loads
//! become image reads, and it gains the input-attachment
//! index decoration. The sampled-image type is shared with
//! every other texture in the module, so the rewrite clones
//! the two types it changes instead of mutating the shared
//! ones. Anything the rewrite does not recognise exactly
//! fails it whole and the scene refuses by name rather than
//! binding a guessed shader.

use super::*;

/// Whether destination reads take the input-attachment path
/// at all: the opt-out knob restores the split-and-copy
/// serving whole, for a device whose feedback loop misbehaves.
pub(super) fn dest_input_enabled() -> bool {
    use std::sync::OnceLock;
    static OFF: OnceLock<bool> = OnceLock::new();
    !*OFF.get_or_init(|| vitars_platform::knobs::flag("VITARS_GXM_NO_INPUT_DEST"))
}

/// Whether this device can create the colour image with
/// input-attachment usage beside every use the retained
/// and pooled colour images already carry. A format that
/// cannot keeps the split path whole.
pub(super) fn dest_input_format(device: &Device, colour: ColourKind) -> bool {
    device
        .image_format_properties(
            colour.format(),
            vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::INPUT_ATTACHMENT
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::SAMPLED,
            vk::ImageCreateFlags::empty(),
        )
        .is_some()
}

/// Name the path once in the log, so a phone log proves
/// whether destination reads split the pass or read the
/// attachment in place.
pub(super) fn note_dest_input() {
    use std::sync::Once;
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        tracing::info!(
            target: "vitars::gxm",
            "gxm vulkan: destination input attachment ON (no pass split)"
        );
    });
}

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
pub(super) fn dest_input_spirv(words: &[u32], multisampled: bool) -> Option<Vec<u32>> {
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
                out.extend_from_slice(&[
                    (4 << 16) | OP_TYPE_VECTOR,
                    vec_type_id,
                    int_type_id,
                    2,
                ]);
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
            OP_CAPABILITY if !has_capability && last_capability == Some(instr.start) =>
            {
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
                out.extend_from_slice(&[
                    (3 << 16) | OP_DECORATE,
                    var,
                    DECORATION_NON_WRITABLE,
                ]);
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
mod tests {
    use super::*;
    use crate::vulkan::shader::wgsl_to_spirv;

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
