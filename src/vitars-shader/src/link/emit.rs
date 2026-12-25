use super::*;
/// Emit the statements of a program's SECONDARY code stream, which run before its primary body
/// and write the SA bank (see [`crate::usse::decode_secondary_shader`]). Empty string when the
/// program has no secondary code.
///
/// An instruction the emitter cannot translate is an error, exactly as in the primary stream: a
/// secondary program that half-runs leaves some SA registers computed and others stale, and the
/// primary reads both without distinction.
pub(super) fn emit_secondary_body(program: &Program) -> Result<String, EmitError> {
    if program.secondary_code.is_empty() {
        return Ok(String::new());
    }
    emit_body(&crate::usse::decode_secondary_shader(program))
}

/// Validate that every SA register a stage reads is either inside its default uniform buffer,
/// written by the program's own secondary code, or a container literal, and return the literal
/// initialisers to emit. A read the secondary never writes - uninitialised scratch, or a
/// texture-control word, which is GPU state rather than shader data - binds zero and
/// reports instead of refusing the pair whole.
///
/// BOTH streams are scanned for reads, and that is not a detail. The secondary program is where
/// a container literal is most likely to be consumed - its whole job is to fold constants into
/// the SA registers the primary then reads - so scanning only the primary makes exactly the
/// literals that matter invisible, emits no initialiser for them, and the secondary reads zero.
/// MEASURED: a title's separable-blur vertex program declares `sa[3] = 3.0h`, `sa[4] = 5.0h` -
/// the tap distances of a 6-tap kernel at +-1, +-3, +-5 texels - and reads them ONLY in its
/// secondary program. With them zeroed, all six taps collapse onto +-1 and the blur silently
/// stops blurring, with nothing in the log to say so.
/// The `VITARS_GXP_SA_UNCLAIMED` arm's value, as `(text, f32 bits)`, or `None` when it is off.
///
/// It takes a NUMBER (`zero`, `one`, or any float literal) rather than being a bare on/off,
/// because the first question to ask of a slot nobody has identified is whether its value
/// MATTERS: two runs at different constants that produce the same picture say the draws do not
/// depend on it, and two that differ say which readings are still live. An on/off arm can only
/// ever answer "does binding something help", which is the weaker half.
pub(super) fn unclaimed_arm_value() -> Option<(&'static str, u32)> {
    let v = arm("VITARS_GXP_SA_UNCLAIMED")?;
    let f = match v {
        "zero" => 0.0f32,
        "one" => 1.0f32,
        other => other.parse::<f32>().ok()?,
    };
    Some((v, f.to_bits()))
}

/// Report an uninitialised-scratch SA read, once per (register, extent) pair.
///
/// Deduped because it is emitted while EMITTING a shader, and a title binds the same pair
/// hundreds of times a frame; undeduped it is the log.
pub(super) fn report_unclaimed_scratch(reg: u32, declared_top: u32) {
    static SEEN: std::sync::OnceLock<std::sync::Mutex<std::collections::BTreeSet<(u32, u32)>>> =
        std::sync::OnceLock::new();
    let seen = SEEN.get_or_init(Default::default);
    if seen.lock().unwrap_or_else(|e| e.into_inner()).insert((reg, declared_top)) {
        eprintln!(
            "gxp link: sa[{reg}] is read but never written and lies ABOVE this program's whole declared layout (which ends at sa[{declared_top}]) - no container, literal or texture word places anything there, so on hardware it holds whatever the previous draw left and the guest cannot depend on it. Binding it as 0.0 and emitting the pair rather than dropping the draw."
        );
    }
}

/// Report a texture-control SA read bound as zero, once per (register, unit) pair.
///
/// The driver lays a bound texture's four control words in the SA file, so a primary read
/// of one names driver state, not shader data - what value the hardware hands back is not
/// established here. Binding zero is not a reading of the word; it is the choice that
/// keeps the frame on the GPU path, where refusing the pair dropped the whole frame to
/// the software path and its skipped colour and post passes painted black between
/// correct frames. It reports, so a picture that depends on the word is traceable.
pub(super) fn report_texture_control_read(reg: u32, unit: u32) {
    static SEEN: std::sync::OnceLock<std::sync::Mutex<std::collections::BTreeSet<(u32, u32)>>> =
        std::sync::OnceLock::new();
    let seen = SEEN.get_or_init(Default::default);
    if seen.lock().unwrap_or_else(|e| e.into_inner()).insert((reg, unit)) {
        eprintln!(
            "gxp link: sa[{reg}] is read but never written and holds texture-control words for unit {unit} - the driver value there is not established, so it is bound as 0.0 and the pair links rather than dropping the frame to the software path."
        );
    }
}

/// The SA-register initialiser list one program is linked with: its container literals plus
/// whatever an unclaimed-register arm binds.
///
/// Public because this is what a DECODER-INDEPENDENT change to `secondary_attr_init` moves, and
/// a per-blob WGSL hash cannot see it - the initialiser is built during LINKING, so a blob
/// recompiled on its own emits none of it. It takes a program's bytes alone because the list
/// depends only on that program and its own two streams, never on the stage it is paired with,
/// which is what makes a blob-level census of it exact rather than a sample.
pub fn sa_literal_init(program: &Program) -> Result<Vec<(u32, u32)>, LinkError> {
    let shader = crate::usse::decode_shader(program);
    secondary_attr_init(&shader, program)
}

/// Is a container literal laid down for EVERY read that names its register
/// (`VITARS_GXP_SA_LITERAL_ALWAYS=0` is the arm back to suppressing it wherever the secondary
/// program writes the register at all)?
///
/// An A/B ARM rather than a mode, so both readings are reachable from ONE build - the arms must
/// differ in one thing or the comparison is between two binaries
/// ([[vitars-browser-ab-needs-a-negative-control]]).
pub(super) fn sa_literal_always() -> bool {
    std::env::var("VITARS_GXP_SA_LITERAL_ALWAYS").as_deref() != Ok("0")
}

pub(crate) fn secondary_attr_init(
    shader: &Shader,
    program: &Program,
) -> Result<Vec<(u32, u32)>, LinkError> {
    // Every SA register the BINDING carries: the default uniform buffer plus any non-default
    // uniform buffer the driver copies into the register file. Reading `default_uniform_regs`
    // alone refused a program whose whole uniform block is a bound container-0 buffer, with a
    // message naming its "0-register default uniform buffer" - which was true and not the point.
    let uniform_regs = program.sa_carried_extent();
    let secondary = crate::usse::decode_secondary_shader(program);

    // The SA registers one instruction READS, addressed exactly as the emitter addresses them.
    let sa_sources = |instr: &Instr| -> Vec<u32> {
        let read = read_channels(instr);
        let mut out = Vec::new();
        for (i, src) in instr.srcs.iter().enumerate() {
            if src.bank != Bank::SecondaryAttr {
                continue;
            }
            // A texture sample's second source, when present, is its LOD/bias operand:
            // the sampler itself is resolved at decode and never enters `srcs`. Its
            // channel count is its own, not the coordinate count `read` carries.
            let channels: [bool; 4] = match (i, instr.op) {
                (1, Op::Tex { lod: crate::ir::TexLod::Bias | crate::ir::TexLod::Level, .. }) => {
                    [true, false, false, false]
                }
                (1, Op::Tex { lod: crate::ir::TexLod::Gradient, .. }) => [true; 4],
                _ => read,
            };
            for c in 0..4 {
                if !channels[c] {
                    continue;
                }
                let Some((reg, _)) = instr.source_register(src, c) else {
                    continue;
                };
                out.push(reg);
            }
        }
        out
    };
    // The SA registers one instruction WRITES, by the same addressing.
    let sa_dests = |instr: &Instr| -> Vec<u32> {
        let mut out = Vec::new();
        let Some(d) = instr.dest.as_ref() else { return out };
        if d.bank != Bank::SecondaryAttr {
            return out;
        }
        // A memory load is not a four-lane write: it fills `elements` CONSECUTIVE registers
        // from `dest.index`, which is how the emitter writes it (`emit_mem_load` stores
        // `dest.index + k` for k in 0..elements). Counting it as four left the rest of the
        // span looking unwritten, so a program that loads a 16-register matrix and then reads
        // its second row was refused for reading an SA register "outside its uniform buffer" -
        // a register its own prologue had just filled.
        if let crate::ir::Op::MemLoad { elements, .. } = instr.op {
            out.extend((0..u32::from(elements)).map(|k| d.index as u32 + k));
            return out;
        }
        for c in 0..4u32 {
            if instr.write_mask[c as usize] {
                out.push(d.index as u32 + if instr.half_precision { c >> 1 } else { c });
            }
        }
        out
    };

    // Registers the secondary program computes. For a PRIMARY read these are legitimate sources
    // even above the uniform buffer - that is the point of a secondary program - so they must
    // not be mistaken for reads of the texture-control region.
    //
    // A SECONDARY read is a different question, and conflating the two blacked out a whole
    // title's UI. The secondary program is a straight-line prologue, so a register it writes is
    // only "computed" for a reader that comes AFTER that write; its own earlier reads still see
    // the container literal. One title's UI vertex program declares `sa[8] = 0.5h`, multiplies
    // the screen extent by it, and only THEN reuses `sa[8]` as the scratch holding the NDC bias.
    // Suppressing that literal made the multiply read zero, the reciprocal that follows it
    // infinite and every clip position NaN - so no UI draw in the title covered a pixel, with
    // nothing refused and nothing in any log. Walk the stream in order instead.
    let mut written = std::collections::BTreeSet::new();
    // Reads that MUST be backed by the uniform buffer or a container literal: a secondary read
    // that no earlier secondary write has covered.
    let mut needed_strict = std::collections::BTreeSet::new();
    // A SECONDARY INSTRUCTION WHOSE SA RESULT NOTHING READS OWES NOTHING. Its inputs cannot
    // reach a pixel, so demanding a source for them refuses a program over a value it throws
    // away. MEASURED on a fighting title: its image-based-lighting program's
    // secondary computes the per-thread LOCAL-memory base `sa[0] = special * 2304 + sa[0]` from
    // the driver's thread-buffer slot - a base the local-memory model does not add (the area is
    // private to the invocation), so no instruction reads the result, and the pass that lights
    // every character was refused for the slot's unknown value.
    let primary_reads: std::collections::BTreeSet<u32> =
        shader.instrs.iter().flat_map(&sa_sources).collect();
    let is_dead = |at: usize, instr: &Instr| -> bool {
        let dests = sa_dests(instr);
        !dests.is_empty()
            && dests.iter().all(|d| {
                !primary_reads.contains(d)
                    && !secondary.instrs[at + 1..].iter().any(|later| sa_sources(later).contains(d))
            })
    };
    for (at, instr) in secondary.instrs.iter().enumerate() {
        if is_dead(at, instr) {
            continue;
        }
        for reg in sa_sources(instr) {
            if !written.contains(&reg) {
                needed_strict.insert(reg);
            }
        }
        written.extend(sa_dests(instr));
    }
    // Reads the secondary program may satisfy, wherever in it the write happens.
    let mut needed = std::collections::BTreeSet::new();
    for instr in &shader.instrs {
        needed.extend(sa_sources(instr));
    }
    // The mem-window base register is DRIVER data, not texture state: the module initialises
    // it from the bound window's own header (see `MemWindow::base_sa`), so a read of it is fed.
    // A store window's pointer is fed the same way, from its own header.
    let mem_base_sa: Vec<u32> = crate::module::resolve_mem_windows(program, shader)
        .unwrap_or_default()
        .iter()
        .chain(crate::module::resolve_store_windows(program, shader).unwrap_or_default().iter())
        .map(|w| w.base_sa)
        .collect();
    // The top of everything the program's own tables DECLARE: the SA-carried uniform extent,
    // the DATA container, and every literal and texture-control word. A register above all of
    // that is not driver data under any reading - see the `UninitialisedScratch` arm below.
    let declared_top = {
        let data_top = program
            .containers
            .iter()
            .map(|c| u32::from(c.base_sa) + u32::from(c.size_regs))
            .max()
            .unwrap_or(0);
        let lit_top = program.literals.iter().map(|&(r, _)| r + 1).max().unwrap_or(0);
        let tex_top = program.texture_control.iter().map(|&(b, _)| b + 4).max().unwrap_or(0);
        uniform_regs.max(data_top).max(lit_top).max(tex_top)
    };
    let mut literals = Vec::new();
    for reg in needed.union(&needed_strict).copied() {
        if reg < uniform_regs || mem_base_sa.contains(&reg) {
            continue;
        }
        // A CONTAINER LITERAL IS OWED WHENEVER A READ NAMES THE REGISTER, EVEN ONE THE
        // SECONDARY PROGRAM ALSO WRITES. The driver lays the literal table into the SA file
        // BEFORE the secondary runs - which is the order the emitter uses - so the secondary's
        // own write simply lands on top of it. Treating "the secondary writes it" as "the
        // secondary supplies it" is only true when the write covers the WHOLE register, and a
        // half-precision write covers ONE OF TWO LANES: `sa_dests` maps channel `c` to register
        // `index + (c >> 1)`, so a mask of channel 1 alone claims the register while leaving
        // its low lane untouched.
        //
        // MEASURED, and it is the whole of one title's black batter: its fragment secondary
        // packs a value into `sa[30]`'s HIGH lane only, and the LOW lane is the literal
        // `1.0h`. Suppressed, `pa[18].x = -shadow + sa[30].x` became `-0 + 0 = 0`, and 50
        // instructions later the material multiplies its entire lit colour by that lane - so
        // the draw covered 7,909 pixels at 100.0% pure black. Nothing refused and nothing
        // reported: the pair links, the pipeline builds, the pass encodes it.
        //
        // Emitting a literal for a register the secondary DOES fully overwrite costs one dead
        // store, which is the right price for never suppressing a live one.
        if let Some(&(r, v)) = program.literals.iter().find(|(r, _)| *r == reg)
            && (sa_literal_always() || !written.contains(&reg) || needed_strict.contains(&reg))
        {
            literals.push((r, v));
            continue;
        }
        let computed = written.contains(&reg) && !needed_strict.contains(&reg);
        if computed {
            continue;
        }
        {
            // DIAGNOSTIC ARM, off by default and never a default:
            // `VITARS_GXP_SA_UNCLAIMED=zero` binds an unclaimed register as 0.0 instead of
            // refusing the pair.
            //
            // It exists to SEPARATE TWO QUESTIONS that a dropped draw answers together. One
            // title's whole in-game world is 18 pairs refused here, and until the draws reach
            // the rasteriser nothing says whether these registers are the reason the world is
            // black or merely the reason it is absent - a pass that also has a wrong transform
            // would still paint nothing with them bound. Zero is not a reading of the slot and
            // is not claimed to be one; it is the perturbation that makes the pass draw, so the
            // next question can be asked of a picture.
            //
            // The unclaimed registers of this title are the DATA container's first two, which
            // no +0x78 entry and no literal names, in every program of four titles' corpora.
            // What the driver puts there is NOT established, so the default stays a refusal
            // [[vitars-recompile-or-fail-default]] and the arm SAYS what it did.
            // AN UNWRITTEN REGISTER ABOVE THE WHOLE DECLARED LAYOUT IS UNINITIALISED
            // SCRATCH, AND ZERO IS FAITHFUL TO IT.
            //
            // This is NOT the arm below and not a guess at a driver value. The registers it
            // covers are above the SA-carried uniforms, above the DATA container, and above
            // every literal and texture-control word - so no table places anything there and
            // the driver writes nothing there. On the hardware they hold whatever the PREVIOUS
            // draw left in the register file, which is a value the guest cannot know and
            // therefore cannot depend on: a program reading one is reading a value its own
            // compiler never defined, and whatever it computes from it must be dead.
            //
            // MEASURED, on the program this was found on: one title's world/shadow pair reads
            // sa[63] as the second lane of a two-lane add whose first lane is sa[62] - which
            // its prologue DOES write. Binding sa[63] to 0.0, 1.0 and 0.5 in turn leaves the
            // draw's clip bounding box BIT-IDENTICAL (x[7.78,8.70] y[-1.76,-1.73] every time),
            // which is the direct statement that nothing downstream depends on it.
            //
            // The alternative - refusing - drops the draw, and a dropped draw is definitely
            // wrong where an unread value is definitely harmless. It REPORTS, so a picture that
            // does turn out to depend on one is traceable [[vitars-fallback-must-report]].
            //
            // IT COVERS THE DATA CONTAINER'S UNNAMED SLOTS TOO, and the reason is a
            // MEASUREMENT that retired the reading those slots used to have. Across four
            // titles no +0x78 entry, literal or texture word ever lands on DATA slot 0 or 1,
            // and they were read as RESERVED DRIVER HEAD WORDS. They are not:
            //  * ONE TITLE'S WORLD PROGRAM WRITES BOTH OF THEM AS SCRATCH - its prologue moves
            //    `UVP_ShadowParameters.x/.y` into sa[2]/sa[1]. A compiler does not clobber a
            //    driver word it might need, so they are ordinary registers.
            //  * AND THE VALUE THAT BELONGS THERE IS ZERO, read out of the guest's own bound
            //    buffer rather than assumed: a sibling SKINNED program reads sa[1] without
            //    writing it, in the idiom `r[1] = max(worldY, sa[1])` - a ground-plane clamp -
            //    and that draw's `UVP_ShadowParameters` window holds
            //    (-0.20008333, 0, 0.4966981, 0.012345679). Its `.y` is 0.0, which is exactly
            //    what the world program puts in sa[1], and 0.0 is what a clamp to the ground
            //    plane wants. MEASURED on the capsule: at 0.0 the mesh covers pixels, at 1.0 it
            //    covers none.
            // A register that IS written but read earlier in the secondary than the write that
            // covers it is a different thing - an ordering problem - and still refuses.
            if !written.contains(&reg) {
                // A texture-control word is driver state the
                // shader was never meant to read as data, and
                // its value is not established - but refusing
                // the pair for it costs the whole frame, not
                // the one value. Zero, reported, as above.
                match program
                    .texture_control
                    .iter()
                    .find(|&&(b, _)| (b..b + 4).contains(&reg))
                {
                    Some(&(_, unit)) => report_texture_control_read(reg, unit),
                    None => report_unclaimed_scratch(reg, declared_top),
                }
                literals.push((reg, 0));
            } else if let Some((text, bits)) = unclaimed_arm_value() {
                eprintln!(
                    "gxp link: sa[{reg}] has no declared home and VITARS_GXP_SA_UNCLAIMED={text} is BINDING IT AS that constant - this is a diagnostic arm, not a reading of the slot, and any picture it produces is unverified"
                );
                literals.push((reg, bits));
            } else {
                let windows: Vec<String> =
                    crate::module::resolve_mem_windows(program, shader).unwrap_or_default().iter()
                        .map(|w| format!("buf{}@sa[{}]x{}B", w.buffer_index, w.base_sa, w.bytes))
                        .collect();
                let lits: Vec<String> =
                    program.literals.iter().map(|(r, _)| format!("sa[{r}]")).collect();
                let containers: Vec<String> = program
                    .containers
                    .iter()
                    .map(|c| format!("{}@{}x{}", c.index, c.base_sa, c.size_regs))
                    .collect();
                let controls: Vec<String> = program
                    .texture_control
                    .iter()
                    .map(|(b, u)| format!("sa[{b}]unit{u}"))
                    .collect();
                let provenance = format!(
                    "it is {} by the secondary program, and the read is {}; SA-carried extent sa[0..{uniform_regs}), header default {} secondary regs {} sa-base-from-container {}, containers [{}], texture-control [{}], container literals at [{}], memory windows [{}]",
                    if written.contains(&reg) { "WRITTEN" } else { "never written" },
                    if needed_strict.contains(&reg) {
                        "IN THE SECONDARY itself, ahead of any write that covers it"
                    } else {
                        "in the primary"
                    },
                    program.default_uniform_regs,
                    program.secondary_reg_count,
                    program.sa_base_from_container,
                    containers.join(" "),
                    controls.join(" "),
                    lits.join(" "),
                    windows.join(" "),
                );
                return Err(LinkError::SecondaryAttrOutOfRange { register: reg, uniform_regs, provenance });
            }
        }
    }
    // AN INDEXED READ NAMES NO REGISTER, so the walk above cannot see the literals it
    // reaches - and dropping one leaves a compile-time CONSTANT reading zero.
    //
    // `sa[idx[0] + 14]` is a register the shader picks at runtime; `sa_sources` only ever
    // reports the ones an operand spells out, so every literal only an indexed read can reach
    // fell out of this list. MEASURED on a particle vertex program: its four float2 corner
    // offsets are container literals at `sa[50..57]` - `(0,0) (0,1) (1,1) (1,0)`, the corners
    // of a unit quad - reached as `sa[cornerIndex*2 + 36 + 14]`. Only `sa[35..49]` were
    // emitted, so all four corners read (0,0), every particle quad collapsed to a point, and
    // the title's sparks, smoke and fire drew nothing at all. Nothing reported it: the draw is
    // prepared, the pipeline builds, the pass encodes it and it covers no pixels.
    //
    // The register cannot be narrowed - that is what "indexed" means - so every literal the
    // container carries goes in. They are constants out of the blob, so emitting one the
    // shader never reads costs a `let` the compiler drops; omitting one is a wrong picture.
    // The two exclusions above still apply: a literal inside the uniform buffer's own extent
    // would overwrite what the guest bound, and one naming a memory-window base would
    // overwrite the pointer the module puts there.
    let reads_indexed_sa = shader
        .instrs
        .iter()
        .chain(secondary.instrs.iter())
        .flat_map(|i| i.srcs.iter())
        .any(|s| s.bank == Bank::Indexed && crate::ir::indexed_sub_bank(s.index) == Bank::SecondaryAttr);
    if reads_indexed_sa {
        for &(r, v) in program.literals.iter() {
            if r >= uniform_regs && !mem_base_sa.contains(&r) {
                literals.push((r, v));
            }
        }
    }
    literals.sort_unstable();
    literals.dedup();
    Ok(literals)
}

/// The vector component letter for lane `c` (0..3 -> x/y/z/w).
pub(super) fn comp(c: u32) -> char {
    ['x', 'y', 'z', 'w'][(c & 3) as usize]
}

/// Assemble the linked WGSL module: both entry points sharing the `@location` varying
/// interface, with the non-colliding binding namespace documented on the module. `vbody`/
/// `fbody` are the verbatim [`emit_body`] statements for each stage.
#[allow(clippy::too_many_arguments)]
/// The pipeline-supplied depth state, and the two helpers that read it. See the call site in
/// [`build_linked_module`] for what each lane holds.
///
/// `gxp_guest_depth` is the single definition of "what a GXM depth surface holds", and it is
/// deliberately shared: the renderer's depth-conversion pass writes that value into a sampleable
/// texture, and a fragment reading its own POSITION.z reads it here. If those two ever disagree
/// the comparison a soft particle makes is between two different quantities - which renders as a
/// fade that is stuck at 0 or 1 with nothing to point at.
///
/// `tex_bias[u / 4][u % 4]` is fragment sampler unit `u`'s TEXTURE LOD bias, in mip levels - the
/// bias the guest set on the texture itself (`sceGxmTextureSetLodBias`), which the hardware adds
/// to every LOD it computes for that unit. See [`crate::wgsl::texture_bias`].
///
/// `vp.x` is the guest viewport's VERTICAL SENSE, +1 or -1. GXM maps ndc y to the framebuffer
/// as `screen = yOffset + yScale * ndc`, and a pass that sets `yScale > 0` therefore puts ndc
/// `+1` at the BOTTOM of its rectangle. A wgpu viewport requires a positive height and cannot
/// express that, so the flip is done here instead - which is the only place it can be done at
/// all, and it has to be per DRAW because the guest sets a viewport per draw.
pub(crate) const GXP_DEPTH_DECL: &str = r#"struct GxpDepth { range: vec4<f32>, fit: vec4<f32>, vp: vec4<f32>, tex_bias: array<vec4<f32>, 4> };
@group(3) @binding(0) var<uniform> gxp_depth: GxpDepth;

// The value the GUEST's depth buffer holds for a fragment at clip `w`. A projection makes clip
// `z` affine in clip `w` (`z = a*w + c`), so the window depth `z/w` is `a + c/w` - and `a`, `c`
// are MEASURED per pass by interpreting its own vertex programs, not guessed. Both `a` and `c`
// matter and for different reasons: a soft-particle fade takes a DIFFERENCE of two depths, where
// `a` cancels and `c` sets the scale, while a near-plane fade reads one depth on its own, where
// `a` is the whole answer.
fn gxp_guest_depth(w: f32) -> f32 {
  return select(gxp_depth.fit.x + gxp_depth.fit.y / w, 0.0, w == 0.0);
}

fn gxp_window_position(fc: vec4<f32>) -> vec4<f32> {
  // `fc` is WebGPU's fragment builtin: pixels in xy, OUR remapped depth in z, and 1/w of the
  // position this pipeline actually rasterised - which is the guest's clip position after
  // `gxp_clipfix`. Recover the guest's own clip w by undoing that fixup's sign correction
  // (both correcting modes negate w; only the value of w matters here, not x/y/z).
  var w = 1.0 / fc.w;
  if (gxp_depth.range.z != 1.0) { w = -w; }
  return vec4<f32>(fc.x, fc.y, gxp_guest_depth(w), 1.0 / w);
}

// The inverse of the whole chain above, for a fragment that WRITES its own depth (0xF8
// DEPTHF). A shader can only compute a depth in the GUEST's encoding - it builds one out of
// its POSITION interpolant, which is that encoding by construction - while the depth buffer
// holds OURS, so an unconverted write would sort against every interpolated depth at random.
// `range.w` names which forward map the vertex stage applied, because there is more than one
// and only the renderer knows which is in force.
fn gxp_depth_to_window(d: f32, interpolated: f32) -> f32 {
  // The guest's OWN viewport depth mapping was applied in the vertex stage, so a depth the
  // shader computes - which is already in the guest's window encoding - needs only the clamp
  // that mapping carries. Checked first because it is the default forward map.
  if (gxp_depth.range.w >= 2.5) { return clamp(d, 0.0, 1.0); }
  // The GL-style remap: the guest's own clip z, read in [-w, w], mapped into [0, w]. The
  // guest's window depth IS z/w there, so this is just the same affine map on it.
  if (gxp_depth.range.w > 0.5 && gxp_depth.range.w < 1.5) { return clamp((d + 1.0) * 0.5, 0.0, 1.0); }
  // No remap at all: the guest's clip z rasterised untouched, so its window depth is `d`.
  if (gxp_depth.range.w >= 1.5) { return d; }
  // The default: clip z was REPLACED by the projected view distance `-1/w`, mapped linearly
  // onto [0,1] over the scene's own range. Recover `w` from `d` by inverting
  // `gxp_guest_depth`, then apply that same map. `fit.y` is the `c` of `z = a*w + c`; with
  // c == 0 the guest's depth does not depend on `w` at all, so there is nothing to invert and
  // the interpolated depth stands.
  if (gxp_depth.fit.y == 0.0) { return interpolated; }
  let q = (gxp_depth.fit.x - d) / gxp_depth.fit.y;
  return clamp((q - gxp_depth.range.x) * gxp_depth.range.y, 0.0, 1.0);
}
"#;

pub(super) fn build_linked_module(
    vbody: &str,
    vplan: &VertexBindingPlan,
    vprog: &Program,
    vliterals: &[(u32, u32)],
    fbody: &str,
    fplan: &BindingPlan,
    fprog: &Program,
    fliterals: &[(u32, u32)],
    iface: &Interface,
    varying_locations: u32,
    // Whether the fragment program replaces the interpolated depth (0xF8 DEPTHF).
    writes_depth: bool,
) -> String {
    let varyings = &iface.components;
    let mut m = String::new();
    if fplan.dual_source {
        // `@blend_src` needs the extension enabled, and an `enable` must come first.
        m.push_str("enable dual_source_blending;\n");
    }

    // Pipeline-supplied depth state at group 3
    // Declared by the LINKER rather than injected by the renderer, because both stages depend
    // on it and a module that mentions it has to be independently compilable (the oracle
    // naga-validates linked modules with no renderer in the picture). The renderer fills it:
    //   x = depth_min, y = depth_scale  - the affine remap `gxp_clipfix` puts clip depth through
    //   z = the clip-`w` sign correction that same fixup applied (1 none, -1 negate, 2 flip w)
    //   w = which value the guest's own depth buffer holds (see `gxp_guest_depth`)
    m.push_str(GXP_DEPTH_DECL);
    // The destination-colour texture rides in the same group - see `module::GXP_DEST_DECL`.
    if fplan.reads_dest_color && !fplan.dual_source {
        m.push_str(if fplan.raw64_output {
            crate::module::GXP_DEST_DECL_RAW
        } else if fplan.dest_multisampled {
            crate::module::GXP_DEST_DECL_MS
        } else {
            crate::module::GXP_DEST_DECL
        });
    }

    // Vertex default-uniform buffer (SA bank) at group 0
    // The buffer is the guest's raw default-uniform-buffer bytes: a run of 32-bit registers,
    // NOT an array of floats, because a register may hold two packed F16 halves. It is bound
    // as `vec4<u32>` and copied verbatim into the register file.
    let vsa_regs = vprog.sa_carried_extent();
    let vsa_vec4 = vsa_regs.div_ceil(4);
    if vsa_vec4 > 0 {
        let _ = writeln!(m, "struct VsSa {{ data: array<vec4<u32>, {vsa_vec4}> }};");
        let _ = writeln!(m, "@group(0) @binding(0) var<uniform> vs_sa: VsSa;");
    }

    // The vertex stage's guest-memory window, beside its uniform in group 0
    // Only present when the program's 0xE8 loads resolved to one (see `MemWindow`): vec4 0
    // lane x is the window's own guest base address, the window's words follow.
    if !vplan.mem_windows.is_empty() {
        m.push_str(&crate::module::mem_window_decl(0, 1, "gxp_mem", &vplan.mem_windows));
        m.push_str(&crate::module::mem_window_helper(&vplan.mem_windows));
    }

    // Fragment default-uniform buffer (SA bank) at group 1
    let fsa_regs = fprog.sa_carried_extent();
    let fsa_vec4 = fsa_regs.div_ceil(4);
    if fsa_vec4 > 0 {
        let _ = writeln!(m, "struct FsSa {{ data: array<vec4<u32>, {fsa_vec4}> }};");
        let _ = writeln!(m, "@group(1) @binding(0) var<uniform> fs_sa: FsSa;");
    }

    // The fragment stage's guest-memory window, beside its uniform in group 1
    // The exact mirror of the vertex one in group 0, with its own name because WGSL has a
    // single global namespace and the two are different buffers.
    if !fplan.mem_windows.is_empty() {
        m.push_str(&crate::module::mem_window_decl(1, 1, "gxp_fmem", &fplan.mem_windows));
        m.push_str(&crate::module::mem_window_helper_named(&fplan.mem_windows, "gxp_fmem"));
    }
    // ...and the buffers its guest-memory STORES write through, in group 3
    // Group 3 because its bind group is already per draw state, and the mirror a draw writes is
    // per draw state - see `module::resolve_store_windows`.
    if !fplan.store_windows.is_empty() {
        m.push_str(&crate::module::store_window_decl(&fplan.store_windows));
        m.push_str(&crate::module::store_window_helper(&fplan.store_windows));
    }

    // Fragment sampled textures + samplers at group 2
    for (i, b) in fplan.samplers.iter().enumerate() {
        let (tb, sb) = (i as u32 * 2, i as u32 * 2 + 1);
        let ty = b.wgsl_type();
        let _ = writeln!(m, "@group(2) @binding({tb}) var t{}: {ty};", b.unit);
        let _ = writeln!(m, "@group(2) @binding({sb}) var s{}: sampler;", b.unit);
    }

    // Vertex sampled textures + samplers, AFTER the fragment ones in group 2
    // They share the group because the device guarantees only four bind groups and the other
    // three are taken; they keep their own NAMES (`vt{u}`/`vs{u}`) because the two stages number
    // their sampler units independently, so a linked module can carry a vertex unit 0 and a
    // fragment unit 0 that are different textures. A vertex fetch builds GEOMETRY from what it
    // reads, so conflating them would not shade a surface wrongly, it would draw the wrong mesh.
    let vsampler_base = fplan.samplers.len() as u32 * 2;
    for (i, b) in vplan.samplers.iter().enumerate() {
        let (tb, sb) = (vsampler_base + i as u32 * 2, vsampler_base + i as u32 * 2 + 1);
        let ty = b.wgsl_type();
        let (tex, samp) = crate::wgsl::sampler_names(ProgramKind::Vertex, b.unit);
        let _ = writeln!(m, "@group(2) @binding({tb}) var {tex}: {ty};");
        let _ = writeln!(m, "@group(2) @binding({sb}) var {samp}: sampler;");
    }

    // Vertex input attributes
    let has_inputs = !vplan.attributes.is_empty();
    if has_inputs {
        let _ = writeln!(m, "\nstruct VsIn {{");
        for a in &vplan.attributes {
            // The TYPE follows the fetch: an integer-fetched attribute is `vec4<u32>` or
            // `vec4<i32>`, because WebGPU requires a vertex input's base type to match the
            // format bound to it. See `VertexAttribute::int_fetch`.
            let ty = crate::module::attribute_wgsl_type(a);
            let _ = writeln!(m, "  @location({}) a{}: {ty},", a.location, a.location);
        }
        let _ = writeln!(m, "}};");
    }

    // Shared varying interface: vertex output struct
    let _ = writeln!(m, "\nstruct VsOut {{");
    let _ = writeln!(m, "  @builtin(position) position: vec4<f32>,");
    for j in 0..varying_locations {
        let _ = writeln!(m, "  @location({j}) v{j}: vec4<f32>,");
    }
    let _ = writeln!(m, "}};");

    // Vertex entry point
    // The position probe draws its OWN triangle (see [`POSPROBE_ARM`]) and needs the vertex
    // index to place the three corners; nothing else in this module reads it.
    // OFF unless asked for: `arm_on` DEFAULTS TO TRUE (it is for default-on arms), so gating
    // this on it armed the probe in every ordinary render - which replaces the clip position of
    // every vertex in the frame. A diagnostic that is on by default is not a diagnostic.
    let posprobe = posprobe_on();
    let vid = if posprobe { ", @builtin(vertex_index) gxp_vid: u32" } else { "" };
    let sig = vid.trim_start_matches(", ");
    if has_inputs {
        m.push_str(&crate::module::probe_globals());
        let _ = writeln!(m, "\n@vertex\nfn vs_main(in: VsIn{vid}) -> VsOut {{");
    } else {
        let _ = writeln!(m, "\n@vertex\nfn vs_main({sig}) -> VsOut {{");
    }
    emit_register_banks(&mut m);
    // Load PA registers from the vertex attributes (vertex inputs are plain f32 components).
    for a in &vplan.attributes {
        crate::module::emit_attribute_load(&mut m, a);
    }
    emit_secondary_attrs(&mut m, "vs_sa", vsa_regs, vliterals);
    // The driver-placed pointer register: the bound buffer's guest address, exactly as the
    // hardware's PDS would leave it, so the body's address arithmetic runs bit-exact. After
    // the SA-init marker and the literals, so `resolve_sa_init` sees it as a WRITE and keeps
    // the register a compacted local slot.
    for (i, w) in vplan.mem_windows.iter().enumerate() {
        let _ = writeln!(m, "  sa[{}] = gxp_mem[{i}u].x;", w.base_sa);
    }
    m.push_str(vbody);
    let _ = writeln!(m, "  var out: VsOut;");
    let _ = writeln!(
        m,
        "  out.position = vec4<f32>(bitcast<f32>(o[0]), bitcast<f32>(o[1]), bitcast<f32>(o[2]), bitcast<f32>(o[3]));"
    );
    // The vertex supplies one interpolated scalar per OUTPUT lane, in interface order - the
    // lanes its own varyings block places each usage at. A lane the program never writes stays
    // zero (the container reserves the slot; the hardware value would be undefined).
    for j in 0..varying_locations {
        let c = |k: usize| match varyings.get(j as usize * 4 + k) {
            Some(v) => format!("bitcast<f32>(o[{}])", v.vertex_lane),
            None => "0.0".to_string(),
        };
        let _ = writeln!(m, "  out.v{j} = vec4<f32>({}, {}, {}, {});", c(0), c(1), c(2), c(3));
    }
    // See [`POSPROBE_ARM`]. After the varyings, because it OVERWRITES `v0`; skipped when the
    // pair declares no varying to carry the answer.
    if varying_locations > 0 && posprobe {
        let _ = writeln!(m, "  {{");
        let _ = writeln!(m, "    let gxp_pp = out.position;");
        let _ = writeln!(m, "    let gxp_pw = max(abs(gxp_pp.w), 1e-9);");
        // The divisor is baked as a LITERAL rather than read through a uniform: the emitted
        // body is hashed and cached, so a probe run and an ordinary run must not be able to
        // produce the same module with different behaviour.
        let _ = writeln!(m, "    let gxp_nd = (gxp_pp.xy / gxp_pw) / {:?};", posprobe_divisor());
        // A COLLAPSED MESH CANNOT DRAW ITSELF: clamping a degenerate triangle leaves it
        // degenerate and a NaN survives every clamp. So the probe rasterises a triangle of
        // its OWN - one full-screen triangle per primitive - and carries the answer in `v0`.
        let _ = writeln!(m, "    let gxp_c = gxp_vid % 3u;");
        let _ = writeln!(m, "    out.position = vec4<f32>(select(-1.0, 3.0, gxp_c == 1u), select(-1.0, 3.0, gxp_c == 2u), 0.5, 1.0);");
        let _ = writeln!(m, "    let gxp_ok = gxp_pp.x == gxp_pp.x && gxp_pp.y == gxp_pp.y && gxp_pp.w == gxp_pp.w;");
        let _ = writeln!(m, "    out.v0 = vec4<f32>(select(0.0, clamp(gxp_nd.x * 0.5 + 0.5, 0.0, 1.0), gxp_ok), select(0.0, clamp(gxp_nd.y * 0.5 + 0.5, 0.0, 1.0), gxp_ok), select(0.0, 1.0, gxp_pp.w > 0.0), select(0.0, 1.0, gxp_ok));");
        let _ = writeln!(m, "  }}");
    }
    let _ = writeln!(m, "  return out;\n}}");

    // Fragment input struct (the same interface the vertex declares)
    // `front_facing` is declared unconditionally, even by a fragment stage with no varyings:
    // it is pipeline state rather than an interpolated value, so it costs no `@location`, and
    // making it always present keeps the entry signature (and every module builder here) the
    // same shape whether or not the body happens to read the facing GLOBAL register.
    let _ = writeln!(m, "\nstruct FsIn {{");
    for j in 0..varying_locations {
        let _ = writeln!(m, "  @location({j}) v{j}: vec4<f32>,");
    }
    // Both builtins are declared unconditionally, even by a fragment stage with no varyings:
    // they are rasteriser state rather than interpolated values, so they cost no `@location`,
    // and making them always present keeps the entry signature (and every module builder here)
    // the same shape whether or not the body happens to read them.
    let _ = writeln!(m, "  @builtin(position) frag_coord: vec4<f32>,");
    let _ = writeln!(m, "  @builtin(front_facing) front_facing: bool,");
    // The sample being shaded, for a destination read on a multisampled pass - see
    // `LinkOptions::dest_multisampled`. Only then: the builtin makes the draw shade per sample.
    if fplan.reads_dest_color && !fplan.dual_source && fplan.dest_multisampled {
        let _ = writeln!(m, "  @builtin(sample_index) gxp_sample: u32,");
    }
    let _ = writeln!(m, "}};");
    // A fragment that writes its own depth (0xF8 DEPTHF) returns a STRUCT carrying
    // `@builtin(frag_depth)` next to the colour. The struct is emitted only for such a
    // program: declaring the builtin unconditionally would defeat early-depth rejection on
    // every other pair in the title, which is a real cost paid for nothing.
    if writes_depth {
        let _ = writeln!(
            m,
            "\nstruct FsOut {{\n  @location(0) color: vec4<f32>,\n  @builtin(frag_depth) depth: f32,\n}};"
        );
    }
    // A RAW 64-bit attachment takes the colour register pair's words; the link refused the
    // depth-writing shape, so this is the plain entry only.
    let ret_ty = match (writes_depth, fplan.raw64_output) {
        (true, _) => "FsOut",
        (false, true) => "@location(0) vec2<u32>",
        (false, false) => "@location(0) vec4<f32>",
    };
    // A DUAL-SOURCE BODY IS CUT WHERE IT STARTS DEPENDING ON THE DESTINATION.
    //
    // The lowering needs the body at two destinations (`module::dual_source_plan` has the
    // algebra), and the straightforward way to get that is a function called twice. But the
    // PREFIX - everything before the first instruction that reads the output bank - reads
    // varyings, uniforms and textures and nothing that differs between the two calls, so
    // running it twice is pure waste. On a baseball title's world-family blend, which paints 78% of the
    // world pass's fragments, that prefix is most of the body.
    //
    // So when the body can be cut, `fs_main` IS the body: the prefix once, then the suffix
    // twice over a saved copy of the register file. [`split_dual_body`] decides.
    let dual_split = fplan.dual_source.then(|| split_dual_body(fbody, fplan.dual_split)).flatten();
    if fplan.dual_source && dual_split.is_none() {
        // The body becomes a FUNCTION OF THE DESTINATION and the entry point below calls it
        // twice - see `module::dual_source_eligible` for the algebra.
        let _ = writeln!(m, "\nfn gxp_body(in: FsIn, gxp_dstc_in: vec4<f32>) -> vec4<f32> {{");
    } else if fplan.dual_source {
        // The unsplit form gets this struct from `DUAL_SOURCE_ENTRY`; the split form IS the
        // entry point, so it declares it.
        m.push_str(GXP_DUAL_STRUCT);
        let _ = writeln!(m, "\n@fragment\nfn fs_main(in: FsIn) -> GxpDual {{");
    } else {
        let _ = writeln!(m, "\n@fragment\nfn fs_main(in: FsIn) -> {ret_ty} {{");
    }
    m.push_str(crate::wgsl::FRONT_FACING_DECL);
    emit_register_banks(&mut m);
    // A program that blends for ITSELF starts with the destination colour in the output bank,
    // because that is what the hardware seeds those registers with - see
    // `BindingPlan::reads_dest_color`. Before the body, and before anything else writes `o`.
    // A SPLIT body seeds the output bank inside each arm instead, at the cut - see
    // `split_dual_body`. Seeding here would put the destination in `o` before a prefix that
    // may write `o` itself, and then the second arm's reseed would erase that write.
    if fplan.reads_dest_color && fplan.raw64_output {
        m.push_str(&crate::module::dest_raw_init());
    } else if fplan.reads_dest_color && dual_split.is_none() {
        m.push_str(&crate::module::dest_color_init(
            fplan.color_precision,
            fplan.dual_source,
            fplan.alpha_to_red,
            fplan.dest_multisampled,
        ));
    }
    if writes_depth {
        let _ = writeln!(m, "  let gxp_interp_depth = in.frag_coord.z;");
        let _ = writeln!(m, "  var gxp_frag_depth: f32 = gxp_interp_depth;");
    }
    // The WINDOW coordinate a fragment's POSITION interpolant reads (see `plan_interface`).
    // `gxp_window_position` undoes what the pipeline did to the guest's clip position on the
    // way here - the clip-`w` sign correction and the depth remap - and re-encodes the depth
    // the way the guest's own depth buffer holds it, so that a shader comparing its own
    // POSITION against a sampled depth surface compares two values in ONE space.
    if let Some((base, count)) = iface.window_position {
        let _ = writeln!(m, "  let gxp_wpos = gxp_window_position(in.frag_coord);");
        for c in 0..count {
            let _ = writeln!(m, "  pa[{}] = bitcast<u32>(gxp_wpos.{});", base + c, comp(c));
        }
    }
    // Rebuild the PA register file from the interpolated components, repacking each F16 pair
    // exactly as the hardware interpolator delivers it (interpolate as floats, then pack). A
    // register carrying only one half of a pair (an odd-width varying) keeps 0 in the other.
    let at = |i: usize| format!("in.v{}.{}", i / 4, comp((i % 4) as u32));
    let mut done: Vec<u32> = Vec::new();
    for (i, v) in varyings.iter().enumerate() {
        let register = match v.dest {
            ComponentDest::Register(r) | ComponentDest::Half { register: r, .. } => r,
            ComponentDest::SampleCoord { .. } => continue, // consumed by the PDS, below
        };
        if done.contains(&register) {
            continue;
        }
        done.push(register);
        match v.dest {
            ComponentDest::Register(_) => {
                let _ = writeln!(m, "  pa[{register}] = bitcast<u32>({});", at(i));
            }
            _ => {
                let half_at = |slot: u32| {
                    varyings
                        .iter()
                        .position(|o| o.dest == ComponentDest::Half { register, slot })
                        .map(at)
                        .unwrap_or_else(|| "0.0".to_string())
                };
                let _ = writeln!(
                    m,
                    "  pa[{register}] = {HALF_PK_FN}({}, {});",
                    half_at(0),
                    half_at(1)
                );
            }
        }
    }
    // Registers the iterator fills with the texture-coordinate default because the vertex
    // program produces fewer components than the fragment allocated (see `Interface::defaults`).
    for &(register, halves, half) in &iface.defaults {
        if half {
            let _ = writeln!(
                m,
                "  pa[{register}] = {HALF_PK_FN}({:?}, {:?});",
                halves[0], halves[1]
            );
        } else {
            let _ = writeln!(m, "  pa[{register}] = bitcast<u32>({:?}f);", halves[0]);
        }
    }
    // Replay the samples the PDS took before the shader started. Each leaves four components in
    // two PA registers as packed F16 halves, which is how the code reads them - the instruction
    // stream contains no SMP for these, so without this the shader would read zeros.
    // The temporary is named by the prefetch's ORDINAL, not by its texture unit: one unit can be
    // prefetched more than once (the same texture sampled at two different interpolants), and
    // naming by unit emits two `let pf1` in one scope, which is a WGSL redefinition error that
    // fails the whole module - taking a pair that recompiled correctly straight to a hard stop.
    for (i, pf) in iface.prefetches.iter().enumerate() {
        // The texture-coordinate DEFAULT when the vertex produces no such texcoord - see
        // `PlannedPrefetch::coords_unfed`. Same constant the surplus-register fill uses, and
        // the same one a GXM texcoord defaults to: zero.
        let n = pf.coord_arity();
        let coord = if pf.coords_unfed {
            vec!["0.0"; usize::from(n)].join(", ")
        } else if pf.projective {
            // `xy / w` - see `PlannedPrefetch::projective`. Emitted as the whole vector so the
            // `vec2` the sample below wraps it in divides both lanes by the one `w`.
            let c: Vec<String> = pf.coords.iter().map(|&i| at(i)).collect();
            format!("vec2<f32>({}, {}) / {}", c[0], c[1], c[2])
        } else {
            pf.coords.iter().map(|&i| at(i)).collect::<Vec<_>>().join(", ")
        };
        if fplan.samplers.iter().any(|b| b.unit == pf.unit && b.raw) {
            // A RAW 64-bit texel: the two stored words, unconverted, into the first two of the
            // prefetch's registers. `textureLoad` at the nearest texel of level 0 - an integer
            // texture cannot be filtered, and the hardware hands raw data over unfiltered too.
            // The coordinate wraps (REPEAT), which is what a prefetch off a plain texcoord
            // does; the registers past the pair are what the allocation held, which nothing
            // established reads before writing (the one program in the corpus overwrites them).
            let _ = writeln!(
                m,
                "  let pf{i} = textureLoad(t{0}, vec2<i32>(clamp(vec2<f32>(fract(vec2<f32>({coord}))) * vec2<f32>(textureDimensions(t{0})), vec2<f32>(0.0), vec2<f32>(textureDimensions(t{0})) - vec2<f32>(1.0))), 0);",
                pf.unit
            );
            let _ = writeln!(m, "  pa[{}] = pf{i}.x;", pf.pa_base);
            if pf.regs > 1 {
                let _ = writeln!(m, "  pa[{}] = pf{i}.y;", pf.pa_base + 1);
            }
            continue;
        }
        // A unit bound at exactly zero LOD bias prefetches plain, as its own samples
        // spell - see `LinkOptions::zero_bias_units`.
        if pf.unit < 64 && fplan.zero_bias_units & (1u64 << pf.unit) != 0 {
            let _ = writeln!(
                m,
                "  let pf{i} = textureSample(t{0}, s{0}, vec{n}<f32>({coord}));",
                pf.unit
            );
        } else {
            let _ = writeln!(
                m,
                "  let pf{i} = textureSampleBias(t{0}, s{0}, vec{n}<f32>({coord}), {1});",
                pf.unit,
                crate::wgsl::texture_bias(pf.unit)
            );
        }
        if pf.regs == 4 {
            // Four registers: the same four components UNPACKED, one full-precision component
            // each. The one program in these corpora that asks for this reads them back with an
            // F32-granular four-component swizzle off its prefetch base, so packing them in
            // halves here would feed it two registers of packed pairs and two of whatever the
            // allocation held.
            for c in 0..4 {
                let _ = writeln!(
                    m,
                    "  pa[{}] = bitcast<u32>(pf{i}.{});",
                    pf.pa_base + c,
                    ["x", "y", "z", "w"][c as usize]
                );
            }
        } else if pf.regs > 1 {
            // Two registers: four F16 components, packed two per register.
            let _ = writeln!(m, "  pa[{}] = {HALF_PK_FN}(pf{i}.x, pf{i}.y);", pf.pa_base);
            let _ = writeln!(m, "  pa[{}] = {HALF_PK_FN}(pf{i}.z, pf{i}.w);", pf.pa_base + 1);
        } else {
            // One register: a single FULL-PRECISION component, not a packed pair.
            //
            // MEASURED on the corpus's own reads. A title's track material prefetches four
            // samples: its `DiffuseAlphaMap`, `lightmap` and `occlusionMap` descriptors each
            // span two registers and the code reads them with `unpack2x16float`, while its
            // one-register `shadowMap` descriptor is read with a full-precision `bitcast` -
            // the correlation is exact across the corpus. Packing halves into that register
            // instead makes the shadow compare read a denormal, every fragment tests as
            // shadowed, and the whole track surface shades black.
            //
            // UNLESS THE PROGRAM READS IT AS FOUR PACKED 8-BIT CHANNELS. The register holds
            // what the fetch returns in the TEXTURE's own format, which the descriptor does not
            // carry - a U8U8U8U8 texture fills the 32-bit register with four unorm bytes. MEASURED
            // on a 2D skater title (capsule cap-oo, its one textured pair `c35f99b20265f3d3`):
            // every sprite and parallax layer is a one-register prefetch read back only with
            // `unpack4x8unorm(pa[0])`, and taking the red channel's FLOAT BITS as those four
            // bytes drew every layer as a translucent yellow/blue wash. The program's own reads
            // settle which it is, the same evidence the full-precision case was measured on.
            // `VITARS_GXP_PREFETCH_U8=0` restores the full-precision reading everywhere.
            //
            // AND THE SAME FOR TWO PACKED HALVES. A one-channel F16 texture fills the register
            // with its texel as an F16 in the low half. MEASURED on a shooter's world fragments:
            // a one-register prefetch of an F16 lightmap-scale map, read back ONLY as packed
            // halves (`pa17.x` of an F16 multiply), with the float's BITS in the register read the
            // low 16 mantissa bits of the sample as a half - values swinging between +-1e4 and NaN
            // as the sample varied smoothly, which drew every lit world surface as moire contours.
            let reg = format!("pa[{}]", pf.pa_base);
            let read_u8 = fbody.contains(&format!("unpack4x8unorm({reg})"));
            let read_full = fbody.contains(&format!("bitcast<f32>({reg})"));
            let read_half = fbody.contains(&format!("unpack2x16float({reg})"));
            let read_f32 = read_full || read_half;
            if read_u8 && !read_f32 && arm(PREFETCH_U8_ARM) != Some("0") {
                let _ = writeln!(m, "  pa[{}] = pack4x8unorm(pf{i});", pf.pa_base);
            } else if read_half && !read_full && !read_u8 {
                let _ = writeln!(m, "  pa[{}] = {HALF_PK_FN}(pf{i}.x, pf{i}.y);", pf.pa_base);
            } else {
                let _ = writeln!(m, "  pa[{}] = bitcast<u32>(pf{i}.x);", pf.pa_base);
            }
        }
    }
    emit_secondary_attrs(&mut m, "fs_sa", fsa_regs, fliterals);
    // The driver-placed pointer register, exactly as the vertex entry does it: the bound
    // buffer's guest address in the SA register the DATA container names, so the body's own
    // address arithmetic runs bit-exact. After the literals, for the same reason.
    for (i, w) in fplan.mem_windows.iter().enumerate() {
        let _ = writeln!(m, "  sa[{}] = gxp_fmem[{i}u].x;", w.base_sa);
    }
    // A stored-through buffer's pointer likewise, from its store-window header.
    for (i, w) in fplan.store_windows.iter().enumerate() {
        let _ = writeln!(m, "  sa[{}] = gxp_sthdr[{i}u].x;", w.base_sa);
    }
    // The tile registers, for a body the sum proof admitted - see `wgsl::TILE_REGISTERS_DECL`.
    if crate::wgsl::body_reads_tile_registers(fbody) {
        m.push_str(crate::wgsl::TILE_REGISTERS_DECL);
    }
    // AND WHEN THE POSITION PROBE IS ARMED, THE FRAGMENT BODY DOES NOT RUN AT ALL.
    //
    // The probe exists to answer "where did this draw send its vertices" for a draw that
    // rasterises NOTHING, and the guest fragment can throw the answer away before it is seen:
    // an alpha test is a `discard`, and a discarded fragment leaves no pixel and is counted by
    // no occlusion query. `VITARS_GXP_SOLID` cannot help - it rewrites the final `return`
    // and everything above it, the `discard` included, still executes - which is why a crowd
    // pair came back empty under it and read as dead geometry when the question was open.
    //
    // Skipping the body makes the two outcomes distinguishable: geometry that exists now
    // paints (its own clip position as colour, per `POSPROBE_ARM`), and geometry that is
    // degenerate still paints nothing.
    if posprobe_on() && varying_locations > 0 {
        let _ = writeln!(m, "  return vec4<f32>(in.v0.x, in.v0.y, in.v0.z, 1.0);");
        let _ = writeln!(m, "}}");
        return finish_linked_module(&m);
    }
    m.push_str(dual_split.as_ref().map_or(fbody, |(head, _)| head.as_str()));
    let (ret, base) = match fplan.color {
        ColorOutput::NativeO0 => ("o", 0),
        ColorOutput::NonNativePa(base) => ("pa", base),
    };
    let color =
        crate::module::color_return_expr(ret, base, fplan.color_precision, varying_locations);
    // A single-channel ALPHA target stores the alpha - see `LinkOptions::alpha_to_red`. Splatted
    // here, before every return site, so the dual-source terms (`G`, `F`) carry it too.
    let color = if fplan.alpha_to_red { format!("({color}).aaaa") } else { color };
    if let Some((_, tail)) = dual_split.as_ref() {
        emit_dual_split_tail(&mut m, tail, &color, fplan.color_precision);
        return finish_linked_module(&m);
    }
    if fplan.raw64_output {
        // The register pair's bits, as the hardware stores them into a 64-bit surface. Whatever
        // precision the program wrote them at - packed halves, packed bytes, a float - the
        // surface holds the words, and a later raw sample reads them back unchanged.
        let base = raw64_pair_base(fplan.color);
        let _ = writeln!(m, "  return vec2<u32>({ret}[{base}], {ret}[{}]);\n}}", base + 1);
        return finish_linked_module(&m);
    }
    if let Some(spec) = depth_probe() {
        // `=<min>:<scale>` spreads the window `[min, min + 1/scale]` over the whole grey ramp.
        // A projection crams its whole scene into the far end of the depth buffer - one title's
        // sits above 0.99 - so the plain ramp saturates and answers nothing; this is what makes
        // the difference between two surfaces readable.
        let (lo, k) = match spec.split_once(':') {
            Some((a, b)) => (a.trim().parse::<f32>().unwrap_or(0.0), b.trim().parse::<f32>().unwrap_or(1.0)),
            None => (0.0, 1.0),
        };
        let d = format!("clamp((in.frag_coord.z - {lo:?}) * {k:?}, 0.0, 1.0)");
        let color = format!("vec4<f32>(vec3<f32>({d}), 1.0)");
        if writes_depth {
            let _ = writeln!(m, "  return FsOut({color}, gxp_frag_depth);
}}");
        } else {
            let _ = writeln!(m, "  return {color};
}}");
        }
        if fplan.dual_source {
            m.push_str(DUAL_SOURCE_ENTRY);
        }
        return finish_linked_module(&m);
    }
    let color = match dest_probe() {
        // `opaque` forces alpha to 1: a draw whose pipeline blend is `SrcAlpha` and whose
        // destination alpha is zero composites to NOTHING, so the plain probe cannot tell
        // "the copy is black" from "the copy is transparent and the blend discarded it".
        Some("opaque") if fplan.reads_dest_color => {
            "vec4<f32>(gxp_dstc.rgb, 1.0)".to_string()
        }
        // `mark` paints a flat MAGENTA. It answers the question that has to come first and
        // that the other two arms cannot: is this pixel painted by a destination reader at
        // all? A black rectangle where a blend should be looks the same whether the copy read
        // black or the draw that made it never read a destination.
        Some("mark") if fplan.reads_dest_color => "vec4<f32>(1.0, 0.0, 1.0, 1.0)".to_string(),
        Some(_) if fplan.reads_dest_color => "gxp_dstc".to_string(),
        _ => color,
    };
    if writes_depth {
        let _ = writeln!(m, "  return FsOut({color}, gxp_frag_depth);\n}}");
    } else {
        let _ = writeln!(m, "  return {color};\n}}");
    }
    if fplan.dual_source {
        m.push_str(DUAL_SOURCE_ENTRY);
    }

    // Last, and in this order: `resolve_sa_init` is what decides whether the SA bank is
    // subscripted dynamically at all, and `size_register_banks` sizes what comes out of it.
    finish_linked_module(&m)
}

/// Emit a stage's SA-bank initialisation: the default uniform buffer copied verbatim into
/// registers `0..uniform_regs`, then the container literals stored at their own registers.
/// Both are raw 32-bit register values - a register may hold an F32 or two packed F16 halves,
/// and only the instruction reading it decides which.
pub(super) fn emit_secondary_attrs(m: &mut String, binding: &str, uniform_regs: u32, literals: &[(u32, u32)]) {
    if uniform_regs > 0 {
        // A MARKER, resolved by [`resolve_sa_init`] once the stage's whole body exists - the
        // form this becomes depends on which SA registers the body reads and which it writes,
        // and neither is known here.
        let _ = writeln!(m, "  {SA_INIT_MARKER}{binding}:{uniform_regs}");
    }
    for &(reg, value) in literals {
        let _ = writeln!(m, "  sa[{reg}] = {value:#010x}u;");
    }
}

/// The marker [`emit_secondary_attrs`] leaves for [`resolve_sa_init`], carrying the stage's
/// uniform binding name and its default-uniform register count. It is a WGSL line comment, so
/// a module that somehow reached a driver with one unresolved still compiles.
pub(super) const SA_INIT_MARKER: &str = "//@@GXP_SA_INIT:";

/// Turn each stage's SA-bank marker into the reads the body actually needs.
///
/// # The bank was COPIED, and the copy was the bug
/// This used to emit one loop per stage:
///
/// ```text
///   for (var gxp_sa_k: u32 = 0u; gxp_sa_k < 78u; gxp_sa_k = gxp_sa_k + 1u)
///     { sa[gxp_sa_k] = vs_sa.data[gxp_sa_k / 4u][gxp_sa_k % 4u]; }
/// ```
///
/// - it runs per INVOCATION - 78 to 90 iterations for every vertex of every draw, to copy a
///   uniform that a constant subscript could have read directly, and
/// - `sa[gxp_sa_k]` is a DYNAMIC subscript into a function-local array, which is the one
///   construct that forces a driver to materialise the whole bank as indexable storage.
///
/// **The second point is not theoretical: it turned a retail race BLACK on an
/// Android PowerVR (img-tec D-series).** While the banks were declared at the full
/// [`BANK_REGS`] the driver had no choice but scratch memory and compiled it; once
/// [`size_register_banks`] cut them to their real extent, the four pairs with the largest
/// default-uniform banks (83, 95, 95 and 107 registers - every smaller pair in the title
/// compiled) failed pipeline creation outright with `CreateGraphicsPipelines failed with
/// VK_ERROR_UNKNOWN`, and ONE failed pipeline in a pass invalidates the whole command buffer,
/// so the frame drew nothing at all.
///
/// # What it emits instead
/// A read of an SA register the body never WRITES becomes a direct constant-subscript uniform
/// read - `vs_sa.data[8][3]` for `sa[35]` - which is what a hand-written shader would have said.
/// Only registers the body does write keep a local slot, initialised once at entry. On the four
/// pairs above that is 2 of 78 and 2 of 90: the loop and the bank both disappear.
///
/// # Where it refuses
/// A stage that subscripts `sa` DYNAMICALLY (an `indexed_element` register-indirect read) keeps
/// the loop verbatim: the index is not known here, so no substitution can be proved safe and
/// the bank has to hold every register the index could reach. That is the same boundary
/// [`bank_extent`] draws, and for the same reason.
/// The entry point of a DUAL-SOURCE module: `G` is the body at destination zero, `F` the body
/// at destination one minus `G`, and the pipeline blend `src0 + dst * src1` reassembles
/// `G + dst * F`. See `module::dual_source_eligible`.
/// Cut a dual-source fragment body into (prefix, suffix) at the first instruction that reads
/// the destination, or `None` when it cannot be cut and the body must be evaluated twice whole.
///
/// It refuses in four cases, each of which would make the shape below say something other than
/// what the body says:
///
/// * NO SPLIT INDEX, or a split at instruction 0 - there is no prefix to save.
/// * NO MARKER for that instruction: [`emit_body_marked`] marks only TOP-LEVEL boundaries, so a
///   blend that begins inside an `if` or a loop has none, and cutting anywhere else would put a
///   brace on one side of the cut and its match on the other.
/// * THE PREFIX TOUCHES THE OUTPUT BANK. It cannot READ it (that is what the split index
///   means), so any `o[` there is a WRITE, and the suffix's reseed would erase it. Rare enough
///   to refuse rather than model.
/// * A DIAGNOSTIC PROBE is armed (`VITARS_GXP_DEPTH_PROBE` / `VITARS_GXP_DEST_PROBE`): those
///   replace the returned colour, and a probe must not also change the shape of the module it
///   is probing [[vitars-instrument-failure-imitating-its-subject]].
pub(super) fn split_dual_body(fbody: &str, split: Option<usize>) -> Option<(String, String)> {
    if depth_probe().is_some() || dest_probe().is_some() {
        return None;
    }
    let at = fbody.find(&split_marker(split.filter(|&i| i > 0)?))?;
    let (head, tail) = fbody.split_at(at);
    if head.contains("o[") {
        return None;
    }
    Some((head.to_string(), tail.to_string()))
}

/// The two evaluations of a split dual-source body's SUFFIX, and the `GxpDual` return.
///
/// The register file is function-scope `var` arrays, so "run the suffix again from the state
/// the prefix left" is a save of every bank the suffix touches and a restore between the two
/// runs. Only those banks: a bank the suffix never subscripts is one the module may not even
/// declare, and naming it here would be a reference to nothing.
///
/// Each run is WRAPPED IN A BLOCK. The suffix carries `let` bindings of its own - a gather's
/// texels, a hoisted unpack, a staged store's temporary - and two copies of the same text in
/// one scope is a WGSL redefinition, which is a module the device refuses outright rather than
/// a shader that renders wrong.
pub(super) fn emit_dual_split_tail(m: &mut String, tail: &str, color: &str, precision: ColorPrecision) {
    // RE-RUNNING ONLY THE DESTINATION-DEPENDENT STATEMENTS WAS TRIED 2026-09-12g AND IS A
    // NULL ON THE PAIR IT WAS AIMED AT. The suffix is cut at the first instruction that
    // READS the destination, so "after the cut" is a POSITION and not a dependence, and on a baseball title's
    // world-family blend only three of its 82 statements touch the destination. But a second
    // evaluation that skips the other 79 is only correct if none of them overwrites a register a
    // dependent statement wrote - and this program reuses `r[]` heavily, so every one of them
    // does. Pulling those back in leaves nothing skipped. Shrinking this needs RENAMING (the
    // re-run writing its own copies), not a dependence walk.
    //
    // `p` and `idx` are declared unconditionally by `emit_register_banks`; the five register
    // banks are declared only if subscripted, which is exactly the test below.
    let banks: Vec<&str> = ["r", "o", "i", "pa", "sa", "p", "idx"]
        .into_iter()
        .filter(|b| tail.contains(&format!("{b}[")))
        .collect();
    let _ = writeln!(m, "  var gxp_g: vec4<f32>;");
    let _ = writeln!(m, "  var gxp_f: vec4<f32>;");
    for b in &banks {
        let _ = writeln!(m, "  let gxp_save_{b} = {b};");
    }
    for (pass, dst) in [("gxp_g", 0.0f32), ("gxp_f", 1.0f32)].iter().enumerate() {
        let (name, d) = *dst;
        if pass == 1 {
            for b in &banks {
                let _ = writeln!(m, "  {b} = gxp_save_{b};");
            }
        }
        let _ = writeln!(m, "  {{");
        let _ = writeln!(m, "  let gxp_dstc = vec4<f32>({d:?}, {d:?}, {d:?}, {d:?});");
        m.push_str(&crate::module::dest_seed(precision));
        m.push_str(tail);
        let _ = writeln!(m, "  {name} = {color};");
        let _ = writeln!(m, "  }}");
    }
    // `G` is the body at destination zero and `F` the CHANGE the destination makes, which is
    // what the pipeline's `src0 * 1 + dst * src1` multiplies the destination by.
    let _ = writeln!(m, "  return GxpDual(gxp_g, gxp_f - gxp_g);
}}");
}

/// The two-colour fragment output a dual-source blend takes: `g` is the source term and `f` the
/// factor the ROP multiplies the destination by. The unsplit entry below carries its own copy;
/// the SPLIT entry is `fs_main` itself, so it pushes this.
pub(super) const GXP_DUAL_STRUCT: &str = "
struct GxpDual {
  @location(0) @blend_src(0) g: vec4<f32>,
  @location(0) @blend_src(1) f: vec4<f32>,
};
";

pub(super) const DUAL_SOURCE_ENTRY: &str = "
struct GxpDual {
  @location(0) @blend_src(0) g: vec4<f32>,
  @location(0) @blend_src(1) f: vec4<f32>,
};
@fragment
fn fs_main(in: FsIn) -> GxpDual {
  let gxp_g = gxp_body(in, vec4<f32>(0.0, 0.0, 0.0, 0.0));
  let gxp_f = gxp_body(in, vec4<f32>(1.0, 1.0, 1.0, 1.0)) - gxp_g;
  return GxpDual(gxp_g, gxp_f);
}
";

/// Give every register the program only ever uses as a PACKED F16 PAIR an UNPACKED home, so
/// reading half of one stops being a conversion.
///
/// # The bill this exists to cut
/// WGSL has no 16-bit float without an extension, so a USSE 16-bit register is a `u32` holding
/// two halves and the emitter spells every read `unpack2x16float(r[n])[k]` and every write
/// `r[n] = gxp_hlo(r[n], ...)`, which is a narrowing plus a masked merge. Those are
/// CONVERSIONS, and a fragment
/// program runs them per fragment: a baseball title's world-family blend emits 466 of them, and that pair
/// paints 78% of the samples in the pass that is the phone's most expensive
/// [[vitars-f16-emulation-is-the-phones-world-pass]]. A desktop GPU's compiler folds most of
/// them away and prices this at zero [[vitars-desktop-cannot-price-a-count-win]]; a tiler
/// does not.
///
/// # What it does
/// A register whose every occurrence in a stage is one of the recognised F16 forms gets a
/// second home, `<bank>_h: array<vec2<f32>>`, holding the two halves ALREADY UNPACKED. Then
/// - a read `unpack2x16float(r[n])` becomes `r_h[n]` - no instruction at all;
/// - a paired write becomes `r_h[n] = gxp_q2(...)`, and a single half `r_h[n][k] = ...`, which
///   is a component STORE rather than a read-modify-write of the packed word;
/// - the `gxp_hq` rounding that survives is what keeps the ARITHMETIC honest: the hardware
///   register really is 16 bits, so every store still rounds to the value the guest reads back.
///   The conversions that disappear are the ones that only existed to move a value in and out
///   of a packed word.
///
/// # Why it is a TEXT pass, and why that is the safe way round
/// The same reason [`size_register_banks`] is: the emitted text is the only place where the
/// decoder's register doubling, the swizzle selectors, the write masks, the half-pair packing
/// and this file's own prologue have all already been applied. A second implementation of those
/// rules, walking the IR, would disagree somewhere and silently corrupt a shader.
///
/// And the direction of the fallback is what makes it safe: a register is rewritten only when
/// EVERY occurrence of it is recognised. An occurrence this pass does not understand - a
/// `bitcast<f32>` of the same register, a byte view, a raw integer store, an address
/// computation, a dynamic subscript - disqualifies that register, and a dynamic subscript
/// disqualifies its whole bank, because there is no telling which registers it reaches. An
/// unrecognised form therefore costs the OLD emission, never a wrong one.
///
/// `VITARS_GXP_HALF_REGS=1` turns it ON; it is OFF by default - see [`half_regs_on`].
pub(super) fn unpack_half_registers(module: &str) -> String {
    if !half_regs_on() {
        return module.to_string();
    }
    let mut out = String::with_capacity(module.len());
    let mut rest = module;
    while let Some(at) = rest.find(BANKS_MARKER) {
        let after = at + BANKS_MARKER.len();
        out.push_str(&rest[..after]);
        let body = &rest[after..];
        // A stage's body ends where the next stage's declarations begin - the same regions
        // [`resolve_sa_init`] and [`size_register_banks`] walk.
        let end = body.find(BANKS_MARKER).unwrap_or(body.len());
        out.push_str(&unpack_half_registers_region(&body[..end]));
        rest = &body[end..];
    }
    out.push_str(rest);
    out
}

/// The five register banks, as [`size_register_banks`] names them.
pub(super) const HALF_BANKS: [&str; 5] = ["r", "o", "i", "pa", "sa"];

/// The suffix an unpacked half-register array's name takes.
///
/// `_h` rather than `h` so that scanning for `r[` - which [`emit_dual_split_tail`] and
/// [`bank_extent`] both do - cannot match the half array by accident.
pub(super) const HALF_SUFFIX: &str = "_h";

/// One recognised statement shape, and what the rewrite makes of it.
pub(super) enum HalfStore<'a> {
    /// `X[n] = gxp_hpk(LO, HI);` - both halves at once (the `wgsl::fold_halves` shape). The
    /// slice is the two ARGUMENTS, comma-separated, not a `vec2` expression.
    Pair(&'a str),
    /// `X[n] = gxp_hlo(X[n], ARG);` - the low half.
    Low(&'a str),
    /// The same for the high half.
    High(&'a str),
    /// `X[n] = RHS;` for an RHS that does not mention `X[n]`: a uniform word, a container
    /// literal, a driver-placed pointer. Whatever those BITS mean, a register whose every other
    /// occurrence is a half read is a register whose halves are what is read back, so unpacking
    /// the word once at the store is exact and moves the conversion out of the body.
    Word(&'a str),
    /// `X[n] = Y[m];` or `X[n] = (Y[m] | 0u);` - a whole-WORD copy of one register into
    /// another, which is what a `mov` of a 16-bit PAIR emits. Called out from [`HalfStore::Word`]
    /// because both ends can then keep their unpacked homes and the copy becomes a plain
    /// assignment: a register copied this way is the one case where a raw word read is not
    /// evidence that the register is anything but two halves. See the fixpoint in
    /// [`unpack_half_registers_region`] for what happens when only one end qualifies.
    Copy(&'static str, usize),
}

/// `Y[m]` or `(Y[m] | 0u)` as a whole-word register read, and nothing else.
pub(super) fn parse_word_copy(rhs: &str) -> Option<(&'static str, usize)> {
    let inner = rhs.strip_prefix('(').and_then(|r| r.strip_suffix(" | 0u)")).unwrap_or(rhs);
    let (bank, reg, after) = parse_bank_subscript(inner)?;
    after.is_empty().then_some((bank, reg))
}

/// Split `line` into the store it performs, if it is one of the recognised shapes, and the
/// right-hand text that store did not account for.
pub(super) fn parse_half_store(line: &str) -> Option<(&'static str, usize, HalfStore<'_>)> {
    if std::env::var_os("VITARS_LINK_OLD_PARSE").is_some() {
        return parse_half_store_old(line);
    }
    let t = line.trim_start();
    let (bank, reg, after) = parse_bank_subscript(t)?;
    let rest = after.strip_prefix(" = ")?.trim_end().strip_suffix(';')?;
    // The destination as the line spells it - `X[n]`, which is how the emitter writes every
    // register - taken as a SLICE: this runs on every line of every module, and formatting the
    // name (and the two helper prefixes around it) per line was most of this pass's cost.
    let dest = &t[..t.len() - after.len()];
    // The two half forms, spelled exactly as `wgsl::half_stmt` writes them. These are the
    // emitter's own helper names rather than literal text, so a change to how a half store is
    // spelled cannot leave this pass silently matching nothing and quietly doing no work.
    let self_arg = |f: &str| {
        rest.strip_prefix(f)
            .and_then(|r| r.strip_prefix('('))
            .and_then(|r| r.strip_prefix(dest))
            .and_then(|r| r.strip_prefix(", "))
            .and_then(|r| r.strip_suffix(')'))
    };
    if let Some(inner) = self_arg(HALF_LO_FN) {
        return Some((bank, reg, HalfStore::Low(inner)));
    }
    if let Some(inner) = self_arg(HALF_HI_FN) {
        return Some((bank, reg, HalfStore::High(inner)));
    }
    if let Some(inner) = rest.strip_prefix(HALF_PK_FN).and_then(|r| r.strip_prefix('(')).and_then(|r| r.strip_suffix(')')) {
        return Some((bank, reg, HalfStore::Pair(inner)));
    }
    // A RAW half store (`wgsl::Dest::store_raw_half`) read-modify-writes the packed word with a
    // 16-bit BIT PATTERN, and there is no telling a bit pattern from a float here - so a store
    // whose right-hand side mentions its own destination and is not one of the two shapes above
    // is left alone, and its destination is disqualified by that self-reference.
    if rest.contains(dest) {
        return None;
    }
    if let Some(src) = parse_word_copy(rest) {
        return Some((bank, reg, HalfStore::Copy(src.0, src.1)));
    }
    Some((bank, reg, HalfStore::Word(rest)))
}

pub(super) fn parse_half_store_old(line: &str) -> Option<(&'static str, usize, HalfStore<'_>)> {
    let t = line.trim_start();
    let (bank, reg, after) = parse_bank_subscript(t)?;
    let rest = after.strip_prefix(" = ")?.trim_end().strip_suffix(';')?;
    let dest = format!("{bank}[{reg}]");
    let low_mid = format!("{HALF_LO_FN}({dest}, ");
    let high_mid = format!("{HALF_HI_FN}({dest}, ");
    if let Some(inner) = rest.strip_prefix(&low_mid).and_then(|r| r.strip_suffix(')')) {
        return Some((bank, reg, HalfStore::Low(inner)));
    }
    if let Some(inner) = rest.strip_prefix(&high_mid).and_then(|r| r.strip_suffix(')')) {
        return Some((bank, reg, HalfStore::High(inner)));
    }
    if let Some(inner) = rest.strip_prefix(&format!("{HALF_PK_FN}(")).and_then(|r| r.strip_suffix(')')) {
        return Some((bank, reg, HalfStore::Pair(inner)));
    }
    if rest.contains(&dest) {
        return None;
    }
    if let Some(src) = parse_word_copy(rest) {
        return Some((bank, reg, HalfStore::Copy(src.0, src.1)));
    }
    Some((bank, reg, HalfStore::Word(rest)))
}

/// `X[n]` at the START of `t`: the bank name, the literal index, and what follows the `]`.
pub(super) fn parse_bank_subscript(t: &str) -> Option<(&'static str, usize, &str)> {
    let bank = HALF_BANKS
        .into_iter()
        .find(|b| t.starts_with(b) && t.as_bytes().get(b.len()) == Some(&b'['))?;
    let sub = &t[bank.len() + 1..];
    let digits = sub.len() - sub.trim_start_matches(|c: char| c.is_ascii_digit()).len();
    if digits == 0 || sub.as_bytes().get(digits) != Some(&b']') {
        return None;
    }
    Some((bank, sub[..digits].parse().ok()?, &sub[digits + 1..]))
}

/// Every `unpack2x16float(X[n])` in `text`, as `(bank, reg, start, end)` byte offsets.
pub(super) fn half_reads(text: &str) -> Vec<(&'static str, usize, usize, usize)> {
    const CALL: &str = "unpack2x16float(";
    let mut out = Vec::new();
    let mut from = 0usize;
    while let Some(rel) = text[from..].find(CALL) {
        let at = from + rel + CALL.len();
        from = at;
        let Some((bank, reg, after)) = parse_bank_subscript(&text[at..]) else { continue };
        if !after.starts_with(')') {
            continue;
        }
        let end = text.len() - after.len() + 1;
        out.push((bank, reg, at - CALL.len(), end));
        from = end;
    }
    out
}

/// Every bank subscript in `text`: `Ok` names a register, `Err` a bank subscripted by something
/// that is not a literal and therefore reaches anywhere in it.
pub(super) fn stray_bank_refs(text: &str) -> Vec<Result<(&'static str, usize), &'static str>> {
    if std::env::var_os("VITARS_LINK_OLD_STRAY").is_some() {
        return stray_bank_refs_by_name(text);
    }
    // ONE pass over the subscripts: at every `[`, the identifier in front of it is either one of
    // the banks (whole - nothing identifier-like before it) or not a bank reference at all. The
    // per-bank form this replaced searched every line five times for the bank NAMES, three of
    // which are single letters, and so stopped at nearly every character; callers only collect
    // the answers into sets, so the order of the list does not matter.
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut from = 0usize;
    while let Some(rel) = text[from..].find('[') {
        let open = from + rel;
        from = open + 1;
        let mut start = open;
        while start > 0 && (bytes[start - 1].is_ascii_alphanumeric() || bytes[start - 1] == b'_') {
            start -= 1;
        }
        let Some(bank) = HALF_BANKS.into_iter().find(|b| *b == &text[start..open]) else { continue };
        match parse_bank_subscript(&text[start..]) {
            Some((b, reg, _)) => out.push(Ok((b, reg))),
            None => out.push(Err(bank)),
        }
    }
    out
}

/// The per-bank form [`stray_bank_refs`] replaced, kept as its test oracle.
pub(super) fn stray_bank_refs_by_name(text: &str) -> Vec<Result<(&'static str, usize), &'static str>> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    for bank in HALF_BANKS {
        let mut from = 0usize;
        while let Some(rel) = text[from..].find(bank) {
            let start = from + rel;
            from = start + bank.len();
            // A bank name is a whole identifier followed by its subscript - the same two
            // boundary tests [`bank_extent`] makes, for the same reason.
            if start > 0 {
                let p = bytes[start - 1];
                if p.is_ascii_alphanumeric() || p == b'_' {
                    continue;
                }
            }
            if bytes.get(from) != Some(&b'[') {
                continue;
            }
            match parse_bank_subscript(&text[start..]) {
                Some((b, reg, _)) => out.push(Ok((b, reg))),
                None => out.push(Err(bank)),
            }
        }
    }
    out
}

/// Whether a 16-bit register gets an UNPACKED home. **ON by default since 2026-09-27**
/// (`VITARS_GXP_HALF_REGS=0` is the arm back), and the reason is a PICTURE on the phone.
///
/// THE PACKED FORM IS COMPUTED WRONG ON THE POWERVR PHONE (img-tec d-series), DATA-DEPENDENTLY.
/// A baseball title's boot light-cell blur (`frag_842e7990`/`frag_842e875c`) replayed from one captured frame
/// halved the light on every pass on the phone (cell grid 8 -> 4 -> 2) while the desktop kept it
/// (8 -> 8 -> 8); this arm on the phone gave 8 -> 8 -> 8. That chain feeds the players' ambient
/// cubes through the game's own CPU-side colour pick, so the whole at-bat rendered warm and
/// washed out (grey road uniform khaki, grey buildings salmon). NOT `unpack2x16float` - probed
/// bit-exact on the phone (subnormals included) - and not texel-edge ties (nudged coordinates
/// changed nothing); the packed register file's code shape is what the phone's compiler gets
/// wrong. This arm keeps the SAME rounding (every computed value still rounds to f16, see
/// `f16_exact`), so it is the faithful form, and on the phone it cost nothing measurable at the
/// at-bat (31 fps at 91% speed either way, GPU 19.1 ms/frame).
///
/// The earlier measurements, kept because they are what the default used to rest on:
///
/// The pass removes 70% of the f16 conversions a corpus emits (a baseball title: 4,459 -> 1,330), and on the
/// only engine here that can price it - the DESKTOP BROWSER, whose shader compiler is the
/// phone's family - it is worth NOTHING: that title's world pass reads p50 0.91 and 0.88 ms across two
/// runs of the SAME arm, and both arms of the change land inside that. It also moves pixels on
/// five of seven titles (a mean of 0.02-0.07 of 255, on glyph edges and stipple, where a rounding
/// difference flips an edge blend) and grows a pair's declared register storage 228 -> 332 words,
/// which on a phone is occupancy.
///
/// A change that demonstrates nothing, alters the picture and costs registers is not one to ship
/// on a static count alone. What it IS is armed and ready for the device that can settle it: the
/// phone is ALU-bound on this title's world pass, which is exactly where ~60 conversions a
/// fragment over 3M fragments would be paid. `=1` takes it, `=noexact` takes it with every store
/// rounded.
pub(super) fn half_regs_on() -> bool {
    // (2026-09-18: a phone run read the world pass at 16.0 ms with it against 12.1 ms without,
    // and it went back to opt-in; 2026-09-27 it is the default for the picture - see above.)
    arm(HALF_REGS_ARM) != Some("0")
}

/// A register's occurrences, split into the LIVE RANGES a whole-register write separates.
///
/// A program reuses one register at two precisions: a baseball title's world blend keeps a prefetched texel
/// pair in `pa[2]` as two halves for fifty reads, then overwrites the whole register with an
/// `f32` and uses it as a texture coordinate. Under a per-REGISTER rule that one `f32` use costs
/// all fifty half reads their unpacked home. Under a per-RANGE rule it costs only its own range,
/// because a write of the WHOLE register ends the previous value's life: nothing after it can
/// read what was there before, so the two ranges can live in different homes.
///
/// The split is refused where it would not be sound:
/// * a region containing a LOOP is not split at all - a back edge means a line further down the
///   text can run before one above it, and then "the previous value is dead" is not a fact the
///   line order establishes;
/// * a whole-register write inside a CONDITIONAL block does not open a range, because the old
///   value survives the path that skips it. An unconditional `{ }` - the staging block the
///   emitter puts around one instruction - is not a conditional and does not stop a split.
pub(super) type Ranges = std::collections::HashMap<(&'static str, usize), usize>;

/// Whether a region has a back edge, and so cannot be range-split at all.
pub(super) fn has_back_edge(region: &str) -> bool {
    ["loop {", "for (", "while ("].iter().any(|k| region.contains(k))
}

/// Walk `region` line by line, handing each line the live-range id of every register at that
/// point. Both the classification pass and the rewrite pass go through this, so the two cannot
/// disagree about which occurrence belongs to which range.
pub(super) fn walk_half_ranges(region: &str, mut f: impl FnMut(&str, &Ranges)) {
    let split = !has_back_edge(region);
    let mut ranges: Ranges = Ranges::new();
    // One entry per open `{`: whether that block is conditional.
    let mut blocks: Vec<bool> = Vec::new();
    // THE DUAL-SOURCE SPLIT RUNS ITS TAIL TWICE OVER A SAVED REGISTER FILE, and the
    // ranges have to be rewound with it. The second copy's reads see what the PREFIX left,
    // not what the first copy wrote, so carrying the first copy's range ids into the second
    // would label a read with a range that never reached it - and if one of those two ranges
    // lives unpacked and the other packed, the second copy reads a word nothing wrote.
    // Snapshotting at the save and rewinding at the restore is what the emitted code itself
    // does to the registers.
    let mut saved: Option<Ranges> = None;
    for line in region.split_inclusive('\n') {
        let t = line.trim_start();
        if t.starts_with("let gxp_save_") {
            saved.get_or_insert_with(|| ranges.clone());
        } else if t.contains(" = gxp_save_")
            && !t.starts_with("let ")
            && let Some(snapshot) = saved.as_ref()
        {
            ranges.clone_from(snapshot);
        }
        let conditional = blocks.iter().any(|c| *c);
        if split
            && !conditional
            && let Some((b, r, st)) = parse_half_store(line)
            && matches!(st, HalfStore::Pair(_) | HalfStore::Word(_))
        {
            *ranges.entry((b, r)).or_insert(0) += 1;
        }
        f(line, &ranges);
        let cond = t.starts_with("if ") || t.starts_with("if(") || t.starts_with("} else")
            || t.starts_with("else") || t.starts_with("for ") || t.starts_with("while ")
            || t.starts_with("switch ");
        for c in line.chars() {
            match c {
                '{' => blocks.push(cond),
                '}' => {
                    blocks.pop();
                }
                _ => {}
            }
        }
    }
}

pub(super) fn unpack_half_registers_region(region: &str) -> String {
    use std::collections::BTreeSet;
    type Key = (&'static str, usize, usize);
    // A value earns an unpacked home by being read or written as a half somewhere...
    let mut half: BTreeSet<Key> = BTreeSet::new();
    // ...and loses it to any occurrence this pass does not recognise.
    let mut bad: BTreeSet<Key> = BTreeSet::new();
    let mut bad_bank: BTreeSet<&str> = BTreeSet::new();
    // A value the pass only ever sees STORED is left alone: moving it would convert at the
    // store and save nothing at all.
    let mut read: BTreeSet<Key> = BTreeSet::new();

    // `dest <- src` for every whole-word register copy, for the fixpoint below.
    let mut copies: Vec<(Key, Key)> = Vec::new();
    walk_half_ranges(region, |line, ranges| {
        let at = |b: &'static str, r: usize| (b, r, ranges.get(&(b, r)).copied().unwrap_or(0));
        let mut residue = line;
        if let Some((bank, reg, store)) = parse_half_store(line) {
            match store {
                HalfStore::Pair(inner) | HalfStore::Low(inner) | HalfStore::High(inner) => {
                    half.insert(at(bank, reg));
                    residue = inner;
                }
                // Not evidence of a half by itself, and not a disqualification either.
                HalfStore::Word(rhs) => residue = rhs,
                HalfStore::Copy(sb, sr) => {
                    half.insert(at(bank, reg));
                    half.insert(at(sb, sr));
                    read.insert(at(sb, sr));
                    copies.push((at(bank, reg), at(sb, sr)));
                    residue = "";
                }
            }
        }
        let reads = half_reads(residue);
        for (bank, reg, _, _) in &reads {
            half.insert(at(bank, *reg));
            read.insert(at(bank, *reg));
        }
        // Whatever is left once the store skeleton and the half reads are taken out - the
        // residue itself when it had no half reads, which is most lines (no copy).
        let left_owned;
        let left: &str = if reads.is_empty() {
            residue
        } else {
            let mut l = String::with_capacity(residue.len());
            let mut from = 0usize;
            for (_, _, s, e) in &reads {
                l.push_str(&residue[from..*s]);
                from = *e;
            }
            l.push_str(&residue[from..]);
            left_owned = l;
            &left_owned
        };
        for r in stray_bank_refs(left) {
            match r {
                Ok((b, reg)) => {
                    bad.insert(at(b, reg));
                }
                Err(b) => {
                    bad_bank.insert(b);
                }
            }
        }
    });

    // A COPY WHOSE DESTINATION STAYS PACKED READS ITS SOURCE AS A WORD.
    //
    // The classification above took both ends of `X[n] = Y[m];` to be halves, which is true only
    // if the statement is rewritten. If the destination turns out not to qualify - it is read as
    // an `f32` somewhere - the line stays as it is, and then it really does read `Y[m]`'s packed
    // word, so the source cannot live unpacked either. Marking the source bad can in turn sink
    // another copy's destination, so this runs to a fixpoint rather than once.
    loop {
        let settled = |k: &Key, bad: &BTreeSet<Key>| {
            half.contains(k) && read.contains(k) && !bad.contains(k) && !bad_bank.contains(k.0)
        };
        let mut changed = false;
        for (dest, src) in &copies {
            if !settled(dest, &bad) && bad.insert(*src) {
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let keep = |k: Key| half.contains(&k) && read.contains(&k) && !bad.contains(&k) && !bad_bank.contains(k.0);
    if !half.iter().any(|k| keep(*k)) {
        return region.to_string();
    }

    let mut out = String::with_capacity(region.len());
    let mut aliases = ExactAliases::default();
    walk_half_ranges(region, |line, ranges| {
        let live = |b: &str, r: usize| {
            // `walk_half_ranges` only ever yields the bank names in `HALF_BANKS`, which are
            // `'static`, so the lookup can take the caller's borrowed name.
            let Some(bank) = HALF_BANKS.into_iter().find(|x| *x == b) else { return false };
            keep((bank, r, ranges.get(&(bank, r)).copied().unwrap_or(0)))
        };
        let from = out.len();
        rewrite_half_line_into(&mut out, line, &live, &aliases);
        // Learned from the line AS WRITTEN, so a `let` whose read was just moved to its
        // unpacked home is classified in the form the module will actually hold.
        aliases.observe(&out[from..]);
    });
    fix_dual_split_saves(&out)
}

/// [`rewrite_half_line`] appended to `out` - and a line with nothing to rewrite (no kept store,
/// no half read at all) appended AS IS, with no allocation: most lines of a module.
pub(super) fn rewrite_half_line_into(
    out: &mut String,
    line: &str,
    keep: &impl Fn(&str, usize) -> bool,
    aliases: &ExactAliases,
) {
    if std::env::var_os("VITARS_LINK_OLD_REWRITE").is_some() {
        out.push_str(&rewrite_half_line(line, keep, aliases));
        return;
    }
    let body = line.trim_end_matches('\n');
    let kept_store = parse_half_store(body).is_some_and(|(b, r, _)| keep(b, r));
    if !kept_store && !body.contains("unpack2x16float(") {
        out.push_str(line);
        return;
    }
    out.push_str(&rewrite_half_line(line, keep, aliases));
}

/// One line with every qualified register moved to its unpacked home.
pub(super) fn rewrite_half_line(line: &str, keep: &impl Fn(&str, usize) -> bool, aliases: &ExactAliases) -> String {
    let nl = if line.ends_with('\n') { "\n" } else { "" };
    let body = line.trim_end_matches('\n');
    let indent: String = body.chars().take_while(|c| c.is_whitespace()).collect();
    // The store first: its right-hand side is rewritten for reads like any other text, and its
    // destination decides the statement's shape.
    if let Some((bank, reg, store)) = parse_half_store(body)
        && keep(bank, reg)
    {
            let h = format!("{bank}{HALF_SUFFIX}[{reg}]");
            let stmt = match store {
                // The pair helper takes its two halves as separate arguments (one native
                // instruction narrows both), so the unpacked home - a `vec2<f32>` - builds the
                // vector back up here rather than the emitter shipping one it would then strip.
                HalfStore::Pair(inner) => {
                    let e = format!("vec2<f32>({})", rewrite_half_reads(inner, keep));
                    if f16_exact(&e, aliases) { format!("{h} = {e};") } else { format!("{h} = gxp_q2({e});") }
                }
                HalfStore::Low(inner) => half_component_store(&h, 0, &rewrite_half_reads(inner, keep), aliases),
                HalfStore::High(inner) => half_component_store(&h, 1, &rewrite_half_reads(inner, keep), aliases),
                HalfStore::Word(rhs) => {
                    format!("{h} = unpack2x16float({});", rewrite_half_reads(rhs, keep))
                }
                // Both ends unpacked, and the copy is a plain assignment. A source that stayed
                // packed still has to be unpacked here, which is the form this line had anyway.
                HalfStore::Copy(sb, sr) if keep(sb, sr) => format!("{h} = {sb}{HALF_SUFFIX}[{sr}];"),
                HalfStore::Copy(sb, sr) => format!("{h} = unpack2x16float({sb}[{sr}]);"),
            };
        return format!("{indent}{stmt}{nl}");
    }
    format!("{}{nl}", rewrite_half_reads(body, keep))
}

/// One half of an unpacked register, rounded only where the value is not already a 16-bit one.
///
/// Through [`crate::wgsl::HALF_QUANT_FN`] rather than WGSL's `quantizeToF16`, whose rounding
/// mode the language leaves implementation-defined exactly as it does `pack2x16float`'s. A
/// register that keeps its halves unpacked must round the same way as one that keeps them
/// packed, or turning the pass on would change every 16-bit number in the frame.
pub(super) fn half_component_store(home: &str, component: usize, expr: &str, aliases: &ExactAliases) -> String {
    if f16_exact(expr, aliases) {
        format!("{home}[{component}] = {expr};")
    } else {
        format!("{home}[{component}] = {HALF_QUANT_FN}({expr});")
    }
}

/// `unpack2x16float(X[n])` -> `X_h[n]`, for every qualified register in `text`.
pub(super) fn rewrite_half_reads(text: &str, keep: &impl Fn(&str, usize) -> bool) -> String {
    let mut out = String::with_capacity(text.len());
    let mut at = 0usize;
    for (bank, reg, s, e) in half_reads(text) {
        if !keep(bank, reg) {
            continue;
        }
        out.push_str(&text[at..s]);
        let _ = write!(out, "{bank}{HALF_SUFFIX}[{reg}]");
        at = e;
    }
    out.push_str(&text[at..]);
    out
}

/// Whether `expr` can only ever hold a value that is ALREADY exactly a 16-bit float, so the
/// store rounding it would round nothing.
///
/// The unpacked home keeps a half as an `f32` and rounds on every store, because that is what
/// the hardware register does. But a great many USSE instructions only MOVE a value that is
/// already in a 16-bit register - `mov`, `abs`, `min`, `max`, a predicated select - and rounding
/// the output of one of those is two conversion instructions that cannot change a bit.
///
/// The test is structural and deliberately mean: an expression qualifies only if everything in
/// it is a half-register read, one of the operations that cannot introduce a value between two
/// f16 neighbours (`abs`, negation, `min`, `max`, `select`, vector construction), or one of the
/// two literals that are exactly representable at every precision. Anything else at all - an
/// add, a multiply, a texture sample, a transcendental, a literal this does not recognise -
/// fails the test and keeps its rounding. A false NEGATIVE costs two instructions; a false
/// positive would leave a value in a register at more precision than the guest's, so the bias
/// is all one way.
pub(super) fn f16_exact(expr: &str, aliases: &ExactAliases) -> bool {
    // `VITARS_GXP_HALF_REGS=noexact` keeps the unpacked home and rounds EVERY store, which is
    // the control for this peephole: it is the one piece of the pass that can leave a value in a
    // register at more precision than the guest would, so a picture difference has to be able to
    // ask it the question directly.
    if arm(HALF_REGS_ARM) == Some("noexact") {
        return false;
    }
    if std::env::var_os("VITARS_LINK_OLD_F16").is_some() {
        return f16_exact_strike(expr);
    }
    f16_exact_scan(expr, &|name| aliases.exact(name))
}

/// THE EMITTER'S BLOCK-LOCAL READS, AND WHICH OF THEM ARE ALREADY 16-BIT VALUES.
///
/// An instruction reads its half sources once into a `let` at the top of its block -
/// `let u_pa5 = pa_h[5];`, `let u_sa3 = unpack2x16float(sa[3]);` - and its store names the
/// alias, not the register. [`f16_exact`] recognised only the register form, so a plain `mov`
/// between two half registers still rounded: MEASURED on the phone's slowest fragment program,
/// 112 pair and 75 single roundings, and removing the rounding helpers entirely took its pipeline
/// build from 258 to 116 ms. MEASURED what this peephole actually removes: 3% of the corpus's
/// roundings - and it is OFF by default, see `exact`. Every alias is one of the forms below in the emitter as written,
/// but this does not assume it: each `let` is classified from its own right-hand side, and an
/// alias whose binding is anything else is not exact.
///
/// The exact forms: a half home (`X_h[n]`, which only ever holds a rounded or exact value), an
/// `unpack2x16float(..)` of anything (its result IS a half), and a vector of two literal words
/// that are both f16 values (a folded constant - checked on the bits).
///
/// Scoped by braces, so an alias does not outlive its block: shadowing can only make a name
/// look INEXACT where it is exact (a missed skip, two instructions), never the reverse.
#[derive(Default)]
pub(super) struct ExactAliases {
    /// (depth at the `let`, name, exact), innermost last.
    scope: Vec<(u32, String, bool)>,
    depth: u32,
}

impl ExactAliases {
    pub(super) fn exact(&self, name: &str) -> bool {
        // OFF UNLESS ASKED FOR (`VITARS_GXP_HALF_REGS=alias`). The native regression moved
        // a golf title's shots by ONE LEVEL on 762 and 1,822 pixels with it on (f1400/f2100 vs
        // the reference; off = byte-identical) - so re-rounding an alias this calls exact DID
        // change a value on that adapter (a flushed f16 denormal is the likeliest reading, not
        // yet proven). For ~3% fewer roundings that is not a trade to make by default.
        if arm(HALF_REGS_ARM) != Some("alias") {
            return false;
        }
        self.scope.iter().rev().find(|(_, n, _)| n == name).is_some_and(|(_, _, e)| *e)
    }

    /// Take in one emitted line: its `let u_*` binding (if any), then its braces.
    pub(super) fn observe(&mut self, text: &str) {
        for line in text.split_inclusive('\n') {
            let t = line.trim();
            if let Some(rest) = t.strip_prefix("let ")
                && let Some((name, rhs)) = rest.split_once(" = ")
                && name.starts_with("u_")
                && name.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
            {
                let rhs = rhs.trim_end_matches(';').trim();
                self.scope.push((self.depth, name.to_string(), exact_alias_rhs(rhs)));
            }
            for c in t.bytes() {
                match c {
                    b'{' => self.depth += 1,
                    b'}' => {
                        self.depth = self.depth.saturating_sub(1);
                        let d = self.depth;
                        self.scope.retain(|(at, _, _)| *at <= d);
                    }
                    _ => {}
                }
            }
        }
    }
}

/// Whether a `let u_*` right-hand side can only hold 16-bit values - see [`ExactAliases`].
pub(super) fn exact_alias_rhs(rhs: &str) -> bool {
    // `X_h[n]`: a half home.
    if let Some((bank, idx)) = rhs.split_once(HALF_SUFFIX)
        && !bank.is_empty()
        && bank.bytes().all(|c| c.is_ascii_lowercase())
        && let Some(n) = idx.strip_prefix('[').and_then(|r| r.strip_suffix(']'))
        && !n.is_empty()
        && n.bytes().all(|c| c.is_ascii_digit())
    {
        return true;
    }
    // `unpack2x16float(..)` as the WHOLE expression: the call's own parenthesis must close last.
    if let Some(arg) = rhs.strip_prefix("unpack2x16float(").and_then(|r| r.strip_suffix(')')) {
        let mut depth = 0i32;
        for c in arg.bytes() {
            match c {
                b'(' => depth += 1,
                b')' => {
                    depth -= 1;
                    if depth < 0 {
                        return false;
                    }
                }
                _ => {}
            }
        }
        return depth == 0;
    }
    // `vec2<f32>(bitcast<f32>(0x..u), bitcast<f32>(0x..u))` with both words 16-bit values.
    if let Some(args) = rhs.strip_prefix("vec2<f32>(").and_then(|r| r.strip_suffix(')')) {
        let words: Vec<Option<u32>> = args
            .split(", ")
            .map(|a| {
                a.strip_prefix("bitcast<f32>(0x")
                    .and_then(|h| h.strip_suffix("u)"))
                    .and_then(|h| u32::from_str_radix(h, 16).ok())
            })
            .collect();
        return words.len() == 2 && words.iter().all(|w| w.is_some_and(f32_bits_are_f16));
    }
    false
}

/// Whether an f32 bit pattern is exactly a binary16 value (NaN excluded: it is never "exact").
pub(super) fn f32_bits_are_f16(b: u32) -> bool {
    let v = f32::from_bits(b);
    !v.is_nan() && f16_bits_to_f32_bits(crate::fold::f32_to_f16_bits(v)) == b
}

/// [`f16_exact`]'s test as ONE allocation-free left-to-right scan. The strike-out form below
/// ([`f16_exact_strike`]) ran twenty-one `String::replace` passes per store, and this pass was
/// 35% of a whole link (480 of 1,370 ms over a 596-pair corpus). Same verdict by construction on
/// the text the emitter writes: every piece the strike-out removes is consumed here as a whole
/// token, and anything else - an identifier, a number or a character it would have left behind
/// - fails the scan exactly as it would have left the remainder non-empty. The strike-out stays
/// as the test oracle (`f16_exact_scan_agrees_with_the_strike_out`).
pub(super) fn f16_exact_scan(expr: &str, alias_exact: &dyn Fn(&str) -> bool) -> bool {
    let b = expr.as_bytes();
    let mut i = 0usize;
    // `[digits]` at `j`, returning the index after it.
    let sub = |j: usize| -> Option<usize> {
        if b.get(j) != Some(&b'[') {
            return None;
        }
        let close = expr[j..].find(']')? + j;
        Some(close + 1)
    };
    while i < b.len() {
        let c = b[i];
        match c {
            b' ' | b'\t' | b'(' | b')' | b',' | b'-' | b'<' | b'>' | b'=' | b'!' | b'&' | b'|' => {
                i += 1;
                continue;
            }
            _ => {}
        }
        let rest = &expr[i..];
        // Whole tokens the strike-out removes.
        if let Some(t) = ["vec2<f32>", "select", "false", "true", "abs", "min", "max", "0.0", "1.0"]
            .into_iter()
            .find(|t| rest.starts_with(t))
        {
            // A token glued to more identifier characters is not that token: the strike-out
            // would have left the tail behind, and the tail fails the verdict - so does this.
            let end = i + t.len();
            let glued = t.as_bytes()[t.len() - 1].is_ascii_alphanumeric()
                && b.get(end).is_some_and(|x| x.is_ascii_alphanumeric() || *x == b'_' || *x == b'.');
            if !glued {
                i = end;
                continue;
            }
        }
        // An exact block-local alias with a component selector: `u_pa5[0]` - see
        // [`ExactAliases`].
        if rest.starts_with("u_") {
            let mut j = i + 2;
            while j < b.len() && (b[j].is_ascii_alphanumeric() || b[j] == b'_') {
                j += 1;
            }
            if alias_exact(&expr[i..j])
                && let Some(end) = sub(j)
            {
                i = end;
                continue;
            }
            return false;
        }
        // A half-register read: lowercase letters, `_h`, `[..]`, optionally `[..]`.
        if c.is_ascii_lowercase() {
            let mut j = i;
            while j < b.len() && b[j].is_ascii_lowercase() {
                j += 1;
            }
            if expr[j..].starts_with(HALF_SUFFIX) {
                let Some(mut end) = sub(j + HALF_SUFFIX.len()) else { return false };
                if let Some(e2) = sub(end) {
                    end = e2;
                }
                i = end;
                continue;
            }
        }
        return false;
    }
    true
}

pub(super) fn f16_exact_strike(expr: &str) -> bool {
    // Anything left after the recognised pieces are struck out disqualifies the expression.
    let mut rest = expr.to_string();
    // Half-register reads, with or without a component selector: `pa_h[3]`, `r_h[0][1]`.
    while let Some(at) = rest.find(HALF_SUFFIX).filter(|at| {
        rest[..*at].chars().next_back().is_some_and(|c| c.is_ascii_lowercase())
    }) {
        let start = rest[..at].rfind(|c: char| !c.is_ascii_lowercase()).map_or(0, |i| i + 1);
        let after = &rest[at + HALF_SUFFIX.len()..];
        let Some(end) = after.strip_prefix('[').and_then(|r| r.find(']').map(|i| i + 2)) else {
            return false;
        };
        let mut end = at + HALF_SUFFIX.len() + end;
        if let Some(sel) = rest[end..].strip_prefix('[') {
            let Some(close) = sel.find(']') else { return false };
            end += close + 2;
        }
        rest.replace_range(start..end, " ");
    }
    for token in [
        "vec2<f32>", "abs", "min", "max", "select", "(", ")", ",", "-", " ", "\t",
        "<", ">", "=", "!", "&", "|", "0.0", "1.0", "true", "false",
    ] {
        rest = rest.replace(token, " ");
    }
    rest.trim().is_empty()
}

/// Keep the dual-source split's register-file save and restore in step with the rewrite.
///
/// [`emit_dual_split_tail`] decides which banks to save by scanning its tail for `<bank>[`, long
/// before this pass moves half registers out of those arrays. So a bank that has just lost its
/// last packed reference would be saved and restored by a name whose declaration is gone - a
/// module that does not compile - and an unpacked array the suffix writes would not be restored
/// at all, which is a WRONG PICTURE rather than a failure. Both are settled here, where the
/// final text says which arrays actually exist.
pub(super) fn fix_dual_split_saves(region: &str) -> String {
    if !region.contains("gxp_save_") {
        return region.to_string();
    }
    let mut out = String::with_capacity(region.len());
    for line in region.split_inclusive('\n') {
        let t = line.trim();
        let save = t
            .strip_prefix("let gxp_save_")
            .and_then(|r| r.split_once(" = "))
            .map(|(b, _)| b.trim());
        let restore = t
            .split_once(" = gxp_save_")
            .filter(|(lhs, _)| !lhs.contains("let "))
            .map(|(lhs, _)| lhs.trim());
        let Some(bank) = save.or(restore) else {
            out.push_str(line);
            continue;
        };
        if !HALF_BANKS.contains(&bank) {
            out.push_str(line);
            continue;
        }
        if region.contains(&format!("{bank}[")) {
            out.push_str(line);
        }
        if region.contains(&format!("{bank}{HALF_SUFFIX}[")) {
            let h = format!("{bank}{HALF_SUFFIX}");
            let _ = if save.is_some() {
                writeln!(out, "  let gxp_save_{h} = {h};")
            } else {
                writeln!(out, "  {h} = gxp_save_{h};")
            };
        }
    }
    out
}

/// Where a module's leading DIRECTIVES end, which is the earliest a declaration may appear.
pub(crate) fn directives_end(module: &str) -> usize {
    let mut at = 0usize;
    for line in module.lines() {
        let t = line.trim();
        if t.is_empty()
            || t.starts_with("//")
            || t.starts_with("enable ")
            || t.starts_with("requires ")
            || t.starts_with("diagnostic")
        {
            at += line.len() + 1;
            continue;
        }
        break;
    }
    at
}

/// The helper an unpacked pair store rounds through: the two halves as the hardware keeps them.
/// One function rather than two [`crate::wgsl::HALF_QUANT_FN`] calls at every site, so the text
/// stays readable. It is defined in terms of that one, so there is exactly one statement in the
/// module of how an f32 narrows to a half - see [`crate::wgsl::HALF_LO_FN`].
pub(super) const GXP_Q2: &str = "
fn gxp_q2(v: vec2<f32>) -> vec2<f32> {
  return vec2<f32>(gxp_hq(v.x), gxp_hq(v.y));
}
";

/// [`GXP_Q2`] ON THE NATIVE ARM: BOTH HALVES IN ONE CONVERSION, ONE PACK AND ONE UNPACK.
///
/// Two `gxp_hq` calls are two scalar clamps, two `f16` conversions, two packs, two masks and two
/// unpacks; this is one of each, vector-wide. The clamp is `gxp_f16c`'s componentwise (a finite
/// value past 65504 saturates; an infinity or a NaN goes through untouched).
///
/// THE PACK IS LOAD-BEARING, NOT DECORATION. `vec2<f32>(vec2<f16>(c))` with no pack
/// looks like the same round trip, and MEASURED on the phone (PowerVR, `f16-helper-equiv`
/// probe) it is not: the compiler drops the conversion and returns `c` UNROUNDED - 0x3f801001
/// came back 0x3f801001, not 0x3f802000. Through `pack2x16float` the conversion survives, and
/// the packed value is exact, so the pack itself rounds nothing.
///
/// PROVEN bit-identical to two `gxp_hq` calls under Chrome (Tint), on the phone and on the
/// desktop, for all 2^32 inputs (0 mismatches, NaN stays NaN) - see [`q2_vec_on`] for where it
/// is NOT proven - and it took 5.5% off the pipeline build of the eight slowest corpus fragment
/// programs on the phone (2,580 -> 2,438 ms). `VITARS_GXP_Q2_VEC=0` is the arm back.
///
/// The text lives in `src/f16rounding/q2vec.wgsl` so `probe-f16round.mjs` runs the SHIPPED bytes on
/// each CI device, like the other rounding helpers.
pub(super) const GXP_Q2_VEC: &str = concat!("
", include_str!("../f16rounding/q2vec.wgsl"));

pub(super) fn resolve_sa_init(module: &str) -> String {
    let mut out = String::with_capacity(module.len());
    let mut rest = module;
    while let Some(at) = rest.find(BANKS_MARKER) {
        let after = at + BANKS_MARKER.len();
        out.push_str(&rest[..after]);
        let body = &rest[after..];
        // A stage's body ends where the next stage's declarations begin - the same regions
        // `size_register_banks` walks, and this pass runs first so that one sees the result.
        let end = body.find(BANKS_MARKER).unwrap_or(body.len());
        out.push_str(&resolve_sa_init_region(&body[..end]));
        rest = &body[end..];
    }
    out.push_str(rest);
    out
}

pub(super) fn resolve_sa_init_region(region: &str) -> String {
    let Some(mark) = region.find(SA_INIT_MARKER) else {
        return region.to_string();
    };
    let line_start = region[..mark].rfind('\n').map_or(0, |i| i + 1);
    let line_end = region[mark..].find('\n').map_or(region.len(), |i| mark + i + 1);
    let spec = region[mark + SA_INIT_MARKER.len()..line_end].trim();
    let Some((binding, regs)) = spec.split_once(':') else {
        return region.to_string();
    };
    let Ok(uniform_regs) = regs.parse::<usize>() else {
        return region.to_string();
    };
    // Everything the marker precedes. Scanning from here rather than from the top of the region
    // keeps every byte offset below relative to ONE string: the text before the marker is the
    // bank declarations and the attribute loads, which name no SA register.
    let body = &region[line_end..];

    let loop_form = || {
        // `gxp_sa_k` is named, not `k`, because `bank_extent` has to recognise this exact
        // subscript: it is the one NON-constant index into a bank that is statically bounded by
        // its own literal, and every other non-constant subscript is not bounded at all.
        format!(
            "{}  for (var gxp_sa_k: u32 = 0u; gxp_sa_k < {uniform_regs}u; \
             gxp_sa_k = gxp_sa_k + 1u) {{ sa[gxp_sa_k] = {binding}.data[gxp_sa_k / 4u]\
             [gxp_sa_k % 4u]; }}\n{}",
            &region[..line_start],
            &region[line_end..]
        )
    };
    match arm("VITARS_GXP_SA_DIRECT") {
        // `0` - the copy loop, verbatim.
        Some("0") => return loop_form(),
        // `unroll` - copy every uniform register into the bank one constant subscript at a
        // time, and change NOTHING else: no read substitution, no compaction. This arm exists
        // to answer one question and it is not a perf arm. The direct form moves pixels on this
        // desktop GPU (0.47/255 mean over a race frame, concentrated on one material), and the
        // two candidate explanations - a value error in the substitution, or the driver
        // contracting differently once the copy shape changes - are told apart by an arm whose
        // EXPRESSIONS are identical to the loop form's and whose copy shape is not.
        Some("unroll") => {
            let mut init = String::new();
            for reg in 0..uniform_regs {
                let _ = writeln!(init, "  sa[{reg}] = {binding}.data[{}][{}];", reg / 4, reg % 4);
            }
            return format!("{}{init}{}", &region[..line_start], &region[line_end..]);
        }
        _ => {}
    }
    let Some(uses) = sa_uses(body) else {
        // Dynamically subscripted: the bank has to hold everything the index could reach.
        return loop_form();
    };
    // WRITTEN IS A PROPERTY OF THE REGISTER, NOT OF THE OCCURRENCE, and reading it per
    // occurrence is a silent wrong-value bug rather than a compile failure. A program that
    // computes `sa[39] = 1.0 / sa[39]` and reads `sa[39]` again later has one occurrence marked
    // written and two not; substituting THOSE hands the later read the register's original
    // uniform value and the shader carries on with it. MEASURED, on one title's on-track
    // run: the world came back correct in geometry and blown out in exposure, because the
    // reciprocal a lighting term divides by had reverted to the value it was taken from.
    let high = uses.iter().map(|u| u.reg).max().unwrap_or(0);
    let mut written = vec![false; high + 1];
    for u in &uses {
        written[u.reg] |= u.written;
    }
    // Rewrite every read of a NEVER-written uniform-backed register into the uniform read it is.
    let mut rewritten = String::with_capacity(body.len());
    let mut at = 0usize;
    for u in &uses {
        if written[u.reg] || u.reg >= uniform_regs {
            continue;
        }
        rewritten.push_str(&body[at..u.start]);
        let _ = write!(rewritten, "{binding}.data[{}][{}]", u.reg / 4, u.reg % 4);
        at = u.end;
    }
    rewritten.push_str(&body[at..]);

    // What survives keeps a local slot, loaded once at entry. A register the body writes may
    // also be READ before that write (the half-precision and 8-bit stores are read-modify-write
    // by construction, and the case above reads its own register), so the load is not optional.
    let mut init = String::new();
    for (reg, w) in written.iter().enumerate().take(uniform_regs) {
        if *w {
            let _ = writeln!(init, "  sa[{reg}] = {binding}.data[{}][{}];", reg / 4, reg % 4);
        }
    }
    // What is left is a SPARSE set of constant subscripts - the two or three registers the body
    // writes, plus the container literals, which sit at whatever high register the compiler that
    // built the blob chose (register 92 of 107 in one of the four pairs above). `bank_extent`
    // sizes an array by its HIGH WATER MARK, so a bank with fifteen live registers is declared
    // with a hundred, and the dead slots are exactly the storage this whole pass exists to stop
    // handing a driver. Every subscript here is a literal, so they can simply be renumbered.
    compact_sa_registers(&format!("{}{init}{rewritten}", &region[..line_start]))
}

/// Renumber a stage's surviving `sa[N]` subscripts onto `0..k`, in first-appearance order.
///
/// Only ever called on a region [`resolve_sa_init_region`] has already proved carries no dynamic
/// SA subscript, so the mapping is total: every reference is a literal this pass can see and
/// rewrite. A region it cannot prove that of is returned untouched.
pub(super) fn compact_sa_registers(region: &str) -> String {
    let Some(uses) = sa_uses(region) else {
        return region.to_string();
    };
    let mut map: Vec<(usize, usize)> = Vec::new();
    let mut out = String::with_capacity(region.len());
    let mut at = 0usize;
    for u in &uses {
        let slot = match map.iter().find(|(from, _)| *from == u.reg) {
            Some((_, to)) => *to,
            None => {
                let to = map.len();
                map.push((u.reg, to));
                to
            }
        };
        out.push_str(&region[at..u.start]);
        let _ = write!(out, "sa[{slot}]");
        at = u.end;
    }
    out.push_str(&region[at..]);
    out
}

/// One `sa[N]` occurrence in an emitted stage body.
pub(super) struct SaUse {
    reg: usize,
    /// Byte range of the whole `sa[N]` text, so a read can be replaced in place.
    start: usize,
    end: usize,
    /// Followed by ` = `, i.e. this occurrence is the DESTINATION of an assignment. A
    /// read-modify-write store names the same register on both sides and produces one use of
    /// each kind, which is exactly right: the register is written, so it keeps its slot.
    written: bool,
}

/// Every `sa[N]` in `body`, or `None` if any occurrence is subscripted dynamically.
pub(super) fn sa_uses(body: &str) -> Option<Vec<SaUse>> {
    let mut uses = Vec::new();
    let bytes = body.as_bytes();
    let mut from = 0usize;
    while let Some(rel) = body[from..].find("sa") {
        let start = from + rel;
        from = start + 2;
        // A bank name is a whole identifier followed immediately by its subscript, so `vs_sa`,
        // `fs_sa` and `gxp_sa_k` are excluded by the two boundary tests.
        if start > 0 {
            let p = bytes[start - 1];
            if p.is_ascii_alphanumeric() || p == b'_' {
                continue;
            }
        }
        if bytes.get(from) != Some(&b'[') {
            continue;
        }
        let sub = &body[from + 1..];
        let digits = sub.len() - sub.trim_start_matches(|c: char| c.is_ascii_digit()).len();
        if digits == 0 || sub.as_bytes().get(digits) != Some(&b']') {
            return None;
        }
        let end = from + 1 + digits + 1;
        uses.push(SaUse {
            reg: sub[..digits].parse().ok()?,
            start,
            end,
            // ` = ` and not ` == `: a comparison reads its left operand.
            written: body[end..].starts_with(" = "),
        });
        from = end;
    }
    Some(uses)
}
/// Diagnostic (`VITARS_GXP_DEPTH_PROBE=<lo>:<scale>`): EVERY fragment returns its own window
/// depth as a grey value, over the window `[lo, lo + 1/scale]`.
///
/// The question "why is this surface in front of that one" has no other instrument here: the
/// depth buffer is not readable, the CPU interpreter cannot run a skinned or texture-sampling
/// vertex program, and a picture only ever says WHICH draw won, never by how much. Render two
/// draw ranges with this and the two depths can be compared at the same pixel.
///
/// # It is a COMPARISON, not a number
/// The value goes through the display pass, which gamma-encodes and upscales it, so it is not a
/// depth to read off. That transform is MONOTONIC and identical for both renders, so the
/// comparison survives it - and the comparison is the whole question.
///
/// # Why it takes a window
/// A projection crams its whole scene into the far end of the depth buffer: one title's sits
/// above 0.98, where a plain 0..1 ramp saturates and answers nothing. `0.9:10` is what made a
/// character's depth and its floor's separable.
pub(super) fn depth_probe() -> Option<&'static str> {
    arm("VITARS_GXP_DEPTH_PROBE").filter(|v| *v != "0")
}

/// Diagnostic (`VITARS_GXP_DEST_PROBE=1|opaque|mark`): a fragment program that reads the
/// DESTINATION colour returns what it READ instead of what it computed.
///
/// The destination path has two halves that fail the same way on screen - the renderer's copy
/// of the attachment (wrong texture, wrong moment, wrong extent) and the shader's own
/// arithmetic over it - and a black rectangle where a blend should be is the symptom of either.
///
/// * `1` returns the seeded colour, so a draw that paints the scene behind it was fed a real
///   destination and the fault is downstream.
/// * `opaque` returns it with alpha forced to 1, because a draw whose pipeline blend is
///   `SrcAlpha` and whose destination alpha is zero composites to NOTHING - which reads exactly
///   like a black copy.
/// * `mark` returns flat MAGENTA. It answers the question that has to come FIRST and that
///   neither of the others can: is this pixel painted by a destination reader at all? A black
///   rectangle looks the same whether the copy read black or the draw that made it never read a
///   destination, and an hour went into that difference before this arm existed.
///
/// Opt-IN: an unset variable leaves the shader alone. [`arm_on`] defaults to ON, which is right
/// for a default this crate ships and wrong for a diagnostic.
pub(super) fn dest_probe() -> Option<&'static str> {
    arm("VITARS_GXP_DEST_PROBE").filter(|v| *v != "0")
}


/// `VITARS_GXP_SIZE_BANKS=0` restores the pre-2026-08-20b emission - every register bank
/// declared at the full [`BANK_REGS`] - and is the A/B arm for [`size_register_banks`].
///
/// VALUE-sensitive, because an arm has to be. Kept rather than deleted because the sizing is
/// the difference between a driver keeping a program's registers in registers and spilling them
/// to scratch, which is worth **10.13 -> 4.08 ms** of warm GPU render on one title's
/// on-track run here and is a bigger and less predictable number on a phone; a session that
/// measures a device needs to be able to take both arms without rebuilding.
pub(crate) fn arm_on(name: &str) -> bool {
    arm(name).map(|v| v != "0").unwrap_or(true)
}

/// An arm that has more than two positions, as a trimmed static string. `None` is the default.
///
/// # IT MUST BE READABLE WITHOUT AN ENVIRONMENT, AND THAT IS NOT A CONVENIENCE
/// A host embedder (the Android shell) supplies knobs through [`set_arm`] rather than
/// `std::env`, so an arm readable only from the environment would be hardwired ON there
/// and could not be taken at all. The bug that made this urgent - a phone whose driver
/// refused four pipelines and drew a BLACK RACE - would have been bisected in one run by
/// `VITARS_GXP_SIZE_BANKS=0`, and instead cost an offline hunt through the shader
/// corpus. The engine that ships is the engine that has to be A/B-able.
///
/// Leaked deliberately and once per distinct value: this is read while emitting a shader, the
/// set of values is the set of arms a human can type, and the alternative is threading a
/// configuration struct through the whole emitter for a diagnostic.
pub(crate) fn arm(name: &str) -> Option<&'static str> {
    if let Some(v) = arms().lock().unwrap_or_else(|e| e.into_inner()).get(name) {
        return Some(v);
    }
    // The environment is read ONCE per name and remembered. This is asked from the reference
    // interpreter's inner loop (every memory load, every integer multiply-add channel), and a
    // fresh `std::env::var` there cost an environment lookup per instruction - and, with the
    // variable set, leaked a new string every time.
    type EnvArms = std::collections::HashMap<String, Option<&'static str>>;
    static ENV: std::sync::OnceLock<std::sync::Mutex<EnvArms>> = std::sync::OnceLock::new();
    let mut env = ENV.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner());
    if let Some(v) = env.get(name) {
        return *v;
    }
    let v = std::env::var(name).ok().map(|v| &*Box::leak(v.trim().to_string().into_boxed_str()));
    env.insert(name.to_string(), v);
    v
}

pub(super) type Arms = std::collections::HashMap<String, &'static str>;

pub(super) fn arms() -> &'static std::sync::Mutex<Arms> {
    static ARMS: std::sync::OnceLock<std::sync::Mutex<Arms>> = std::sync::OnceLock::new();
    ARMS.get_or_init(Default::default)
}

/// Set one of this crate's emission arms from the host's knob table. Takes precedence
/// over `std::env`, so a harness can
/// pin an arm without the process's environment agreeing.
///
/// The names are [`SIZE_BANKS_ARM`] and [`SA_DIRECT_ARM`]; anything else is ignored on purpose,
/// because this is called from a generic knob table and a typo there must not become an arm.
pub fn set_arm(name: &str, value: &str) {
    if !matches!(
        name,
        SIZE_BANKS_ARM
            | BOUND_READS_ARM
            | SA_DIRECT_ARM
            | MEM_OFFSET16_ARM
            | STATIC_MEM_ARM
            | MEM_QUAD_ARM
            | HALF_REGS_ARM
            | IDX_REGDEST_ARM
            | PACK_COMP0_ARM
            | IDX_MUL_ARM
            | F16_ROUND_ARM
            | Q2_VEC_ARM
            | F16_FCMP_ARM
            | CASE_TEX_ARM
            | DP_MOE_BIT47_ARM
            | DP_B48_BOTH_ARM
            | VARYING_CODE_ORDER_ARM
            | IEEE_RCP_ARM
            | IMAD_SRC1_WHOLE_ARM
            | IMA32_STEP_SRC0_ARM
            | MEM_WINDOW_PER_DRAW_ARM
            | MEM_STORE_ARM
            | PREFETCH_U8_ARM
            | INDEXED_REACH_ARM
            // THE SHADER PROBES, for the same reason as the arms above and more urgently.
            //
            // These are the only instruments that can say WHICH term of a lit material is the
            // zero, and until now they were `std::env::var` reads - which means they could be
            // armed on the desktop and NOWHERE ELSE. That is backwards: the defect can be on
            // the phone while the desktop culls the same pixels, so the engine that can be
            // probed must be the engine that has the defect.
            | PROBE_ARM
            | PROBE_SCALE_ARM
            | VPROBE_ARM
    ) {
        return;
    }
    let v: &'static str = Box::leak(value.trim().to_string().into_boxed_str());
    let moved = arms()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(name.to_string(), v)
        != Some(v);
    if moved {
        crate::bump_emission_epoch();
    }
}

/// WHICH EMISSION ARMS THIS RUN IS ON, FOR THE DIAGNOSTIC TO SAY OUT LOUD.
///
/// A capture taken on a device is read hours later, against a capture taken from a different
/// build, and NOTHING in the file says which arm produced it - so an A/B run as two visits
/// rests entirely on remembering which visit was which. That is not a control. Every arm set
/// away from its default is named here, and the empty case says so rather than printing
/// nothing, because "no line" and "no arms" have to be distinguishable in a downloaded file.
pub fn arms_line() -> String {
    let g = arms().lock().unwrap_or_else(|e| e.into_inner());
    let mut set: Vec<String> = g.iter().map(|(k, v)| format!("{k}={v}")).collect();
    set.sort();
    if set.is_empty() {
        "no shader emission arm is set - this is the DEFAULT emitter".to_string()
    } else {
        format!("ARMED: {}", set.join(", "))
    }
}

/// `0` declares every register bank at the full [`BANK_REGS`] - see [`size_register_banks`].
pub const SIZE_BANKS_ARM: &str = "VITARS_GXP_SIZE_BANKS";
/// `0` keeps a bank read dynamically at the full [`BANK_REGS`] - the A/B arm for
/// [`bound_dynamic_reads`].
pub const BOUND_READS_ARM: &str = "VITARS_GXP_BOUND_READS";
/// `0` restores the SA copy loop, `unroll` the constant-subscript copy - see [`resolve_sa_init`].
pub const SA_DIRECT_ARM: &str = "VITARS_GXP_SA_DIRECT";
/// `1` gives a 16-bit register an UNPACKED home ([`unpack_half_registers`]); unset or `0` keeps
/// every half read and write a conversion, which is the default and what ships. `noexact` is the
/// middle position: the unpacked home with every store rounded (see [`f16_exact`]).
pub const HALF_REGS_ARM: &str = "VITARS_GXP_HALF_REGS";

/// `0` reads a one-register prefetch as one full-precision component even where the program
/// reads it as four packed 8-bit channels - see the one-register case in `build_linked_module`.
pub const PREFETCH_U8_ARM: &str = "VITARS_GXP_PREFETCH_U8";

/// `0` sizes an indexed table's window as declared again - see `module::indexed_reach`.
pub const INDEXED_REACH_ARM: &str = "VITARS_GXP_INDEXED_REACH";

/// HOW AN f32 NARROWS TO AN f16 - THE NEGATIVE CONTROL FOR THE ROUNDING FIX.
///
/// `VITARS_GXP_F16_RTE=0` restores the device's own implementation-defined f16 truncation; unset rounds stores to nearest even, like the guest's hardware.
///
/// `0` puts `pack2x16float` back under the store helpers, which is **exactly what every build
/// before 2026-09-21c shipped**: the device's own implementation-defined mode, measured here as
/// truncation. Unset (the default) is round-to-nearest-even, which is what the CPU reference
/// does and what the guest's hardware does.
///
/// It is the arm a picture A/B needs, and it is a ONE-HUNK arm by construction: the emitted
/// BODY is identical in both, and only the module preamble's definition of
/// [`crate::wgsl::HALF_BITS_FN`] changes. Nothing else can drift between the two arms, which is
/// what makes a pixel difference attributable [[vitars-knob-is-the-gate-not-the-level]].
///
/// `native` and `portable` FORCE one of the two round-to-nearest arms instead of letting the
/// adapter choose. They exist so a case harness can run both on one device: the two arms must
/// agree bit for bit, and the only thing that can say so is a run of each.
pub const F16_ROUND_ARM: &str = "VITARS_GXP_F16_RTE";

/// `1` narrows an unpacked PAIR store as one vector round trip instead of two scalar ones
/// - see [`GXP_Q2_VEC`]. Default OFF; `1` turns it on.
pub const Q2_VEC_ARM: &str = "VITARS_GXP_Q2_VEC";

/// `1`/`0`: the f16 SATURATION as a finite test and a `clamp` (`1`) or as a bit-pattern test
/// (`0`) - see [`crate::wgsl::f16_clamp_form`] and the measurement at `HALF_HELPERS_NATIVE`.
/// Default OFF, like [`Q2_VEC_ARM`] and for the same reason: the two forms are identical
/// for every input as helpers (0 mismatches over 2^32 on the phone, for the two-compare
/// float form and again for the clamp form) and the float forms build faster there
/// (two compares 13-21%, the clamp a further 17-19%), but a NATIVE replay moved ~11-13
/// thousand golf pixels by one level (naga's backends round differently around it), and
/// the native renderer is the oracle - it must not move.
pub const F16_FCMP_ARM: &str = "VITARS_GXP_F16_FCMP";

pub(crate) fn f16_fcmp_on() -> bool {
    matches!(arm(F16_FCMP_ARM), Some("1"))
}

/// Whether [`GXP_Q2_VEC`] is emitted.
///
/// OFF UNLESS ASKED. The equivalence is a measurement of a COMPILER, not an identity
/// of the language: `f16-helper-equiv` found 0 mismatches over all 2^32 inputs under
/// Chrome's Tint on the phone (PowerVR) AND on the desktop (D3D12), but the NATIVE
/// renderer compiles through naga, and a native frame replay moved 12 pixels by one level
/// (a football title's kickoff f2300, 2,089,727 bytes; the alias peephole alone left it
/// byte-identical). So the native renderer, which is the regression oracle, keeps the
/// scalar form unless asked.
pub(super) fn q2_vec_on() -> bool {
    matches!(arm(Q2_VEC_ARM), Some("1"))
}

/// `const` makes the execution rig's STAND-IN TEXTURE a constant again. It is a function of the
/// sample COORDINATE by default, which is the only thing in the differential that can see a
/// program computing the wrong UV; the constant arm is what every measurement before
/// 2026-09-21c used and is kept as the comparison. See [`crate::wgsl::case_tex_varies`].
pub const CASE_TEX_ARM: &str = "VITARS_GXP_CASE_TEX";

/// `0` reads a memory load's REGISTER offset full-width instead of as 16 bits - see
/// `wgsl::emit_mem_load`, which carries the measurement.
pub const MEM_OFFSET16_ARM: &str = "VITARS_GXP_MEM_OFFSET16";

/// `0` sends every memory load through the address-dispatching window helper instead of
/// resolving a load whose address is a window's own base register plus a constant at emit
/// time - see [`crate::module::resolve_static_mem_reads`], which carries the measurement.
pub const STATIC_MEM_ARM: &str = "VITARS_GXP_STATIC_MEM";

/// `0` keeps four consecutive word loads as four `_word` calls instead of one `_quad` read -
/// see [`crate::module::quad_mem_reads`], which carries the measurement.
pub const MEM_QUAD_ARM: &str = "VITARS_GXP_MEM_QUAD";


/// `<bank><idx>[@<instr>][:f32|:bits=<hex>]` - return that register AS the colour. See
/// [`crate::module::ProbeSpec`].
pub const PROBE_ARM: &str = "VITARS_GXP_PROBE";
/// Divide a probed value before it is written, so an HDR term reads back under the
/// attachment's [0,1] clamp.
pub const PROBE_SCALE_ARM: &str = "VITARS_GXP_PROBE_SCALE";
/// `<n>` - return interpolated varying `v<n>` AS the colour.
pub const VPROBE_ARM: &str = "VITARS_GXP_VPROBE";
/// `1` - WHERE DID THIS DRAW'S VERTICES GO? Draw the mesh at CLAMPED normalised coordinates and
/// report each vertex's real clip position through varying 0.
///
/// A draw that rasterises no fragment at all - `VITARS_GXM_DRAW_COVERAGE` counts them by the
/// thousand, and a capsule reproduces one offline - says nothing about WHY through any other
/// instrument: every colour arm is downstream of a triangle that never existed. `SOLID` and
/// `NODEPTH` separate shading from the depth test and both come back empty on such a draw,
/// which leaves the vertex stage - whose output is the one value nothing here could read.
///
/// `v0` carries it, where `VITARS_GXP_VPROBE=0` already knows how to show it: `x` and `y` are
/// the NDC mapped into [0,1] (0.5 is the centre, a saturated channel is off-screen in that
/// axis), `z` is 1.0 when clip `w` is POSITIVE (0.0 is behind the eye, which no perspective
/// divide brings back) and the alpha lane is 0.0 for a NaN. A collapsed mesh is then one flat
/// colour and a merely misplaced one is a picture of where it went.
pub const POSPROBE_ARM: &str = "VITARS_GXP_POSPROBE";

/// Whether the vertex POSITION PROBE is armed - see [`POSPROBE_ARM`]. OFF unless asked for:
/// `arm_on` defaults to TRUE, which is right for a default-on arm and catastrophic for a
/// diagnostic that replaces every vertex position in the frame.
pub(super) fn posprobe_on() -> bool {
    arm(POSPROBE_ARM).is_some_and(|v| v.trim() != "0")
}

/// HOW FAR OFF-SCREEN, NOT ONLY THAT IT IS OFF-SCREEN. The probe maps NDC into `[0, 1]` and
/// CLAMPS, so every vertex past the viewport paints the same saturated channel whether it
/// overshot by a tenth or by a thousand. A picture that cannot tell those apart cannot say
/// whether the cause is a wrong offset or a wrong scale.
///
/// `VITARS_GXP_POSPROBE_DIV=<d>` divides the NDC by `d` before the map, so the first divisor
/// at which a rail comes off names the OVERSHOOT'S ORDER OF MAGNITUDE. Run 1, 10, 100, 1000:
/// geometry that is merely outside the frustum comes back at 10, and geometry whose transform
/// has lost a scale does not come back at all.
///
/// It divides rather than taking a log because the sign has to survive - "above the viewport"
/// and "below it" are different defects, and a log of a negative number is not a picture.
pub const POSPROBE_DIV_ARM: &str = "VITARS_GXP_POSPROBE_DIV";

/// [`POSPROBE_DIV_ARM`]'s value, or 1.0. A zero or a negative divisor would turn every vertex
/// into an infinity or mirror the picture, so both fall back to 1.0 rather than being applied.
pub(super) fn posprobe_divisor() -> f32 {
    arm(POSPROBE_DIV_ARM)
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|d| d.is_finite() && *d > 0.0)
        .unwrap_or(1.0)
}


/// `0` sends EVERY group-0x14 index load to the index register, which is what this decoder did
/// before the `(b8,b51)` flag was read as naming the destination - see `decode_grp_i16mad`.
///
/// It exists so the whole-corpus WGSL census can be taken twice on ONE build: the words the
/// change touches live in a single title, and "no other corpus can move" is a claim that has to
/// be MEASURED rather than argued from which bits are set.
pub const IDX_REGDEST_ARM: &str = "VITARS_GXP_IDX_REGDEST";

/// `0` restores bit 1 as comp0's high selector bit for a 16-bit PACK source, which is what this
/// decoder read before the corpus said bit 7 - see `decode_grp_pack`. Here for the same reason
/// as [`IDX_REGDEST_ARM`]: one title's picture and another's regression have to be A/B-able on
/// ONE build.
pub const PACK_COMP0_ARM: &str = "VITARS_GXP_PACK_COMP0";

/// The multiplier the ORDINARY-REGISTER index load applies to its source, as a decimal string.
/// Default 1, which is what the corpus grammar decodes today.
///
/// IT IS A QUESTION, NOT A SETTING. A football title's matrix palette is THREE float4 rows per bone
/// (measured: rows 0,1,2 of the bound window are one affine transform, 3,4,5 the next, and so
/// on for every group), and its `IN.blendIndices` are plain consecutive BONE numbers - 31, 32,
/// 33 - so the row a bone's matrix starts at is `3 * index`, not `index`. No field of the
/// group-0x14 word has been shown to carry that 3. This arm is how the picture is asked whether
/// the factor is real before anything is claimed about where it is encoded.
pub const IDX_MUL_ARM: &str = "VITARS_GXP_IDX_MUL";

/// `0` sends every repeating DP back to the intrinsic four-register source walk, bit 47 or not
/// - the arm back for the bit-47 rule in `usse::decode::repeat_operands`.
pub const DP_MOE_BIT47_ARM: &str = "VITARS_GXP_DP_MOE_BIT47";
/// `0` holds a repeating DP's internal op2 when bit 47 is clear and bit 48 is set (the old
/// reading) instead of stepping it with op1 - see the 0x03 arm of `usse::decode::repeat_operands`.
pub const DP_B48_BOTH_ARM: &str = "VITARS_GXP_DP_B48_BOTH";
/// `0` emits `rcp`/`rsq` as the bare WGSL builtins instead of `gxp_rcp`/`gxp_rsq` - see
/// `wgsl::IEEE_HELPERS`.
pub const IEEE_RCP_ARM: &str = "VITARS_GXP_IEEE_RCP";
/// `0` keeps a vertex program's output varyings in the container's order (attribute order or
/// convention) instead of the order its own MOVES state - see `container::order_varyings_by_code`.
pub const VARYING_CODE_ORDER_ARM: &str = "VITARS_GXP_VARYING_CODE_ORDER";
/// `1` reads a 16-bit integer MAD's src1 as the WHOLE register when its half-select bit is clear
/// (the old reading) instead of its LOW half - see `wgsl::emit_int_mad`.
pub const IMAD_SRC1_WHOLE_ARM: &str = "VITARS_GXP_IMAD_SRC1_WHOLE";
/// `1` gives a group-0x1a IMA32 step's 16-bit multiplier input to `src0` (the old reading)
/// instead of `src1` - see `usse::decode::decode_grp_imad32_step`.
pub const IMA32_STEP_SRC0_ARM: &str = "VITARS_GXP_IMA32_STEP_SRC0";
/// `0` sizes a fragment program's statically unbounded memory windows at their DECLARED extent
/// instead of per draw from the draw's own inputs - see `reach::DrawReach`.
pub const MEM_WINDOW_PER_DRAW_ARM: &str = "VITARS_GXP_MEM_WINDOW_PER_DRAW";
/// `0` refuses a fragment program that STORES to guest memory (0xF0 in the absolute address
/// mode), which is what every build did before the store windows existed - see
/// `module::resolve_store_windows`.
pub const MEM_STORE_ARM: &str = "VITARS_GXP_MEM_STORE";

/// Whether a group-0x1a IMA32 step's 16-bit multiplier input is `src1` (the default) rather than
/// `src0` ([`IMA32_STEP_SRC0_ARM`]). Read by the emitter, the reference interpreter and the
/// window-reach analysis, which must all agree.
pub fn ima32_step_halves_src1() -> bool {
    arm(IMA32_STEP_SRC0_ARM) != Some("1")
}

/// [`IDX_MUL_ARM`]'s value as a multiplier, or `None` when it is unset - in which case the
/// stride the program itself carries (`usse::resolve_index_load_stride`) is used.
pub(crate) fn index_load_multiplier() -> Option<i32> {
    arm(IDX_MUL_ARM).and_then(|v| v.parse().ok()).filter(|n: &i32| *n > 0)
}

/// The marker a stage's register-bank declarations are emitted as, resolved to real sizes by
/// [`size_register_banks`] once the whole module is built and every subscript is known.
pub(super) const BANKS_MARKER: &str = "  //@@GXP_REGISTER_BANKS\n";

/// Emit the per-entry-point USSE register-file locals (raw 32-bit registers, matching the
/// emitter): the `r`/`o`/`i`/`pa`/`sa` banks plus the predicate registers.
///
/// Emits a MARKER, not the declarations. See [`size_register_banks`] for why the sizes cannot
/// be known here.
pub(super) fn emit_register_banks(m: &mut String) {
    m.push_str(BANKS_MARKER);
    let _ = writeln!(m, "  var p: array<bool, 4>;");
    // The INDEX register file, for register-INDIRECT operands. Two registers, because the
    // extension row names exactly two indexed banks (INDEXED1 -> i0, INDEXED2 -> i1).
    let _ = writeln!(m, "  var idx: array<i32, 2>;");
}

/// Replace each stage's bank marker with declarations sized to what that stage's emitted code
/// actually subscripts.
///
/// # Why this is a text pass and not a walk of the IR
/// [`BANK_REGS`] is 512 per bank, five banks, per entry point - 10 KB of function-local storage
/// in every module we hand a driver, where a real program touches at most a couple of dozen
/// registers. That is the shape the USSE register file has, not the shape the program has, and
/// the driver pays for it twice: once compiling (it has to prove 2,560 slots dead before it can
/// keep the live ones in registers) and once at runtime, where a bank it fails to promote
/// becomes per-invocation scratch memory. A phone GPU is where that second cost lands.
///
/// The bound is taken from the EMITTED TEXT rather than re-derived from the instruction stream
/// because the text is the only thing that cannot be wrong: register indices are resolved by
/// the emitter through the decoder's doubling, swizzle selectors, write masks, half-precision
/// pairing and the linker's own prologue/epilogue, and a second implementation of those rules
/// that disagreed by one would corrupt a shader silently. Scanning `bank[N]` counts exactly
/// what the module references.
///
/// # Why under-sizing cannot corrupt a shader
/// A constant subscript past the end of a WGSL array is a VALIDATION ERROR, so a reference this
/// scan missed fails the module loudly at `create_shader_module` rather than reading a
/// neighbour. The one form that would fail silently is a DYNAMIC subscript - `indexed_element`
/// clamps to `BANK_REGS - 1`, and a smaller array would fold every high index onto its last
/// element - so a bank with any dynamic subscript keeps its full size. That is the whole safety
/// argument: constant indices are checked by the compiler, dynamic ones are not shrunk.
/// The text passes every linked module ends with, in order - see each for what it does.
pub(super) fn finish_linked_module(m: &str) -> String {
    let mut prof = LinkPhase::start();
    let mut sub = LinkPhase::start();
    let a = strip_split_markers(m);
    sub.lap(5);
    let b = resolve_sa_init(&a);
    sub.lap(6);
    let c = unpack_half_registers(&b);
    sub.lap(7);
    let c = bound_dynamic_reads(&c);
    let d = size_register_banks(&c);
    sub.lap(8);
    let out = fold_literal_unpacks(&d);
    sub.lap(9);
    prof.lap(4);
    out
}

/// The exact f32 bit pattern of an IEEE binary16 value - every f16 (subnormals, infinities, NaN
/// payloads included) is representable in f32, so this is exact.
pub(super) fn f16_bits_to_f32_bits(h: u16) -> u32 {
    let sign = u32::from(h >> 15) << 31;
    let exp = u32::from((h >> 10) & 0x1f);
    let man = u32::from(h & 0x3ff);
    match (exp, man) {
        (0, 0) => sign,
        (0, _) => {
            // Subnormal: normalise the mantissa into f32's implicit-one form.
            let mut e: i32 = -14;
            let mut m = man;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (((e + 127) as u32) << 23) | ((m & 0x3ff) << 13)
        }
        (0x1f, _) => sign | 0x7f80_0000 | (man << 13),
        _ => sign | ((exp + 112) << 23) | (man << 13),
    }
}

/// `unpack2x16float` of a word known at translation time, as a WGSL `vec2<f32>` of the exact bits.
pub(super) fn folded_unpack(word: u32) -> String {
    format!(
        "vec2<f32>(bitcast<f32>({:#010x}u), bitcast<f32>({:#010x}u))",
        f16_bits_to_f32_bits(word as u16),
        f16_bits_to_f32_bits((word >> 16) as u16)
    )
}

/// A WORD KNOWN AT TRANSLATION TIME IS UNPACKED AT TRANSLATION TIME.
///
/// A program's container literals are written into its SA bank once, at the top of the stage
/// (`sa[59] = 0x3c002c00u;`), and the emitter read them back like any register -
/// `unpack2x16float(sa[59])` - so every invocation decoded a constant. Folding it is ordinary
/// constant folding: bit-identical by construction (every f16 is exact in f32, see
/// [`f16_bits_to_f32_bits`]) and fewer instructions in the shader.
///
/// It is also what a real device needs. MEASURED on the PowerVR phone (a football title's crowd,
/// `ae75f4bf0fc3cc0c`, replayed from one captured frame): the translated module is valid and
/// the desktop browser computes `unpack2x16float(0x3c002c00u)` as (0.0625, 1.0), while the phone
/// returned 0.0625 for component 1 too - its crowd texcoord came out at a quarter of its value,
/// every crowd card sampled the transparent part of the atlas and the alpha test discarded all
/// of them (the empty grey stands). Folding only that one read restored the crowd on the phone.
///
/// Folded: `unpack2x16float(0x...u)` anywhere, and `unpack2x16float(sa[N])` inside a stage whose
/// `sa[N]` is written exactly once, with a hex literal, and whose `sa` bank takes no dynamically
/// indexed store. `VITARS_GXP_FOLD_LITERALS=0` is the arm back.
pub(super) fn fold_literal_unpacks(module: &str) -> String {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("VITARS_GXP_FOLD_LITERALS").map(|v| v.trim() != "0").unwrap_or(true)) {
        return module.to_string();
    }
    const CALL: &str = "unpack2x16float(";
    // Per top-level item: a stage's literals are that stage's own.
    let mut out = String::with_capacity(module.len());
    let mut items: Vec<&str> = Vec::new();
    // Cut before every top-level `fn` or attribute line.
    let mut cuts: Vec<usize> = module.match_indices("\nfn ").chain(module.match_indices("\n@")).map(|(i, _)| i + 1).collect();
    cuts.sort_unstable();
    cuts.dedup();
    let mut prev = 0;
    for c in cuts {
        items.push(&module[prev..c]);
        prev = c;
    }
    items.push(&module[prev..]);
    for item in items {
        // Every store into `sa` in this item, IN TEXT ORDER: `(offset, Some(reg) | None for a
        // dynamically indexed store, the literal if this is a top-level `= 0x..u;`)`.
        let mut stores: Vec<(usize, Option<u32>, Option<u32>)> = Vec::new();
        let mut at = 0usize;
        while let Some(rel) = item[at..].find("sa[") {
            let p = at + rel;
            at = p + 3;
            if item[..p].chars().last().is_some_and(|c| c.is_ascii_alphanumeric() || c == '_') {
                continue;
            }
            // The MATCHING bracket - an index may itself subscript (`sa[idx[0] + 1]`).
            let mut depth = 1usize;
            let Some(close) = item[at..].char_indices().find_map(|(i, c)| {
                match c {
                    '[' => depth += 1,
                    ']' => depth -= 1,
                    _ => {}
                }
                (depth == 0).then_some(i)
            }) else {
                break;
            };
            let idx = &item[at..at + close];
            let after = item[at + close + 1..].trim_start();
            if !(after.starts_with('=') && !after.starts_with("==")) {
                continue;
            }
            // A literal counts only as a TOP-LEVEL statement of the stage - brace depth 1, the
            // function body itself: one inside a branch or a loop does not always run.
            let depth_here = item[..p].matches('{').count() as i64 - item[..p].matches('}').count() as i64;
            let top = depth_here == 1;
            let lit = after[1..]
                .trim_start()
                .strip_prefix("0x")
                .and_then(|h| h.split_once("u;"))
                .and_then(|(h, _)| u32::from_str_radix(h, 16).ok())
                .filter(|_| top);
            stores.push((p, idx.parse::<u32>().ok(), lit));
        }
        // reg -> (offset of its literal store, the literal): the LAST store to it is that literal,
        // and no dynamically indexed store comes after it.
        let mut literal: std::collections::HashMap<u32, (usize, u32)> = std::collections::HashMap::new();
        for (i, &(pos, reg, lit)) in stores.iter().enumerate() {
            let (Some(reg), Some(lit)) = (reg, lit) else { continue };
            let clobbered = stores[i + 1..].iter().any(|&(_, r, _)| r.is_none_or(|r| r == reg));
            if !clobbered {
                literal.insert(reg, (pos, lit));
            }
        }
        let mut s = item;
        while let Some(p) = s.find(CALL) {
            out.push_str(&s[..p]);
            let arg_start = p + CALL.len();
            let arg = &s[arg_start..];
            let folded = if let Some(h) = arg.strip_prefix("0x") {
                h.split_once("u)").and_then(|(hex, _)| u32::from_str_radix(hex, 16).ok().map(|w| (w, 2 + hex.len() + 2)))
            } else if let Some(r) = arg.strip_prefix("sa[") {
                // Only a read AFTER the literal's own store: before it the register holds
                // whatever the uniform bank loaded.
                let here = item.len() - s.len() + p;
                r.split_once("])").and_then(|(n, _)| {
                    n.parse::<u32>().ok().and_then(|n| {
                        literal.get(&n).filter(|&&(pos, _)| pos < here).map(|&(_, w)| (w, 3 + n.to_string().len() + 2))
                    })
                })
            } else {
                None
            };
            let ident_char = s[..p].chars().last().is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
            match folded {
                Some((w, len)) if !ident_char => {
                    out.push_str(&folded_unpack(w));
                    s = &s[arg_start + len..];
                }
                _ => {
                    out.push_str(CALL);
                    s = &s[arg_start..];
                }
            }
        }
        out.push_str(s);
    }
    out
}

pub(super) fn size_register_banks(module: &str) -> String {
    const BANKS: [&str; 5] = ["r", "o", "i", "pa", "sa"];
    let sized = arm_on("VITARS_GXP_SIZE_BANKS");
    let mut out = String::with_capacity(module.len());
    let mut rest = module;
    while let Some(at) = rest.find(BANKS_MARKER) {
        out.push_str(&rest[..at]);
        let body = &rest[at + BANKS_MARKER.len()..];
        // A stage's references end where the next stage's declarations begin.
        let region = match body.find(BANKS_MARKER) {
            Some(next) => &body[..next],
            None => body,
        };
        // The per-invocation LOCAL memory, when this stage's code addresses it.
        if region.contains(&format!("{}[", crate::wgsl::LOCAL_MEM_NAME)) {
            let _ = writeln!(
                out,
                "  var {}: array<u32, {}>;",
                crate::wgsl::LOCAL_MEM_NAME,
                crate::wgsl::LOCAL_MEM_WORDS
            );
        }
        for bank in BANKS {
            match if sized { bank_extent(region, bank) } else { None } {
                Some(0) => {} // never referenced - declaring it would be dead storage
                Some(n) => {
                    let _ = writeln!(out, "  var {bank}: array<u32, {n}>;");
                }
                None => {
                    let _ = writeln!(out, "  var {bank}: array<u32, {BANK_REGS}>;");
                }
            }
            // The UNPACKED half-register home, when [`unpack_half_registers`] gave this bank
            // one. Always sized, even with the sizing arm off: this array exists only because
            // that pass put literal subscripts in it, so it has no dynamic form to be safe
            // about, and declaring 512 unused `vec2<f32>` would undo the cut it is part of.
            if let Some(n @ 1..) = bank_extent(region, &format!("{bank}{HALF_SUFFIX}")) {
                let _ = writeln!(out, "  var {bank}{HALF_SUFFIX}: array<vec2<f32>, {n}>;");
            }
        }
        rest = body;
    }
    out.push_str(rest);
    // WGSL wants a function declared before it is called, so the rounding helper goes at the
    // TOP of the module rather than beside the pass that introduces its calls - but AFTER the
    // directives, because `enable`/`requires`/`diagnostic` must precede every declaration in the
    // module. Putting it at byte zero instead cost a whole title its picture: a dual-source pair
    // carries `enable dual_source_blending;`, the module then read as a directive after a
    // declaration, the device refused the pipeline, and the frame went BLACK.
    let mut q2_vec = false;
    if out.contains("gxp_q2(") {
        q2_vec = crate::wgsl::native_f16_arm() && q2_vec_on();
        let q2 = if q2_vec { crate::wgsl::f16_clamp_form(GXP_Q2_VEC) } else { std::borrow::Cow::Borrowed(GXP_Q2) };
        out.insert_str(directives_end(&out), &q2);
    }
    // ...and the f16 STORE helpers, which `gxp_q2` is itself written in terms of - so they must
    // be inserted AFTER it, because each insertion goes at the same place and the last one in
    // ends up first. This is the last pass every linked module goes through, which is what makes
    // it the one place the helpers can be added once rather than at each of the five returns.
    // The derivative directive last, so it lands at byte zero, above everything.
    let mut out = add_half_helpers(out);
    // The vector pair form names `f16` itself and calls no store helper, so a module whose ONLY
    // rounding is pair stores would otherwise reach the device without the extension enabled -
    // MEASURED: 83 of 596 corpus modules refused by Chrome.
    if q2_vec && !out.contains("enable f16;") {
        out.insert_str(0, "enable f16;
");
    }
    crate::wgsl::with_derivative_directive(out)
}

/// How many registers of `bank` the emitted `region` references: `Some(high_water + 1)`, or
/// `None` when it is subscripted dynamically and therefore cannot be bounded here.
pub(super) fn bank_extent(region: &str, bank: &str) -> Option<usize> {
    let mut high = 0usize;
    let mut any = false;
    let bytes = region.as_bytes();
    let mut from = 0usize;
    while let Some(rel) = region[from..].find(bank) {
        let start = from + rel;
        from = start + bank.len();
        // A bank name is a whole identifier followed immediately by its subscript, so `idx[`,
        // `in.`, `gxp_sa_k` and every other identifier containing these letters are excluded by
        // the two boundary tests.
        if start > 0 {
            let p = bytes[start - 1];
            if p.is_ascii_alphanumeric() || p == b'_' {
                continue;
            }
        }
        if bytes.get(from) != Some(&b'[') {
            continue;
        }
        let sub = &region[from + 1..];
        let digits = sub.len() - sub.trim_start_matches(|c: char| c.is_ascii_digit()).len();
        if digits > 0 && sub.as_bytes().get(digits) == Some(&b']') {
            let n: usize = sub[..digits].parse().ok()?;
            high = high.max(n);
            any = true;
            continue;
        }
        // A CLAMPED subscript, `min(<anything>, Ku)`, never exceeds K - the form
        // [`bound_dynamic_reads`] leaves and `indexed_element` emits.
        if let Some(k) = clamped_subscript_bound(sub) {
            high = high.max(k);
            any = true;
            continue;
        }
        // The default-uniform copy loop is bounded by its own literal; every other dynamic
        // subscript is not bounded at all.
        if let Some(tail) = sub.strip_prefix("gxp_sa_k]") {
            let _ = tail;
            if let Some(bound) = uniform_loop_bound(region) {
                high = high.max(bound.saturating_sub(1));
                any = true;
                continue;
            }
        }
        return None;
    }
    Some(if any { high + 1 } else { 0 })
}

/// The subscript text that starts at `sub` (just past a `[`), up to its matching `]`.
pub(super) fn subscript_text(sub: &str) -> Option<&str> {
    let mut depth = 0usize;
    for (i, c) in sub.char_indices() {
        match c {
            '[' | '(' => depth += 1,
            ')' => depth = depth.checked_sub(1)?,
            ']' if depth == 0 => return Some(&sub[..i]),
            ']' => depth -= 1,
            _ => {}
        }
    }
    None
}

/// `K` when the subscript starting at `sub` is `min(<expr>, Ku)` - bounded by K whatever `<expr>`.
pub(super) fn clamped_subscript_bound(sub: &str) -> Option<usize> {
    let text = subscript_text(sub)?;
    let inner = text.strip_prefix("min(")?.strip_suffix("u)")?;
    let comma = inner.rfind(", ")?;
    // The comma must be at the top level of `min(`, not inside `<expr>`.
    let (expr, k) = (&inner[..comma], &inner[comma + 2..]);
    let balanced = expr.chars().try_fold(0i32, |d, c| match c {
        '(' | '[' => Some(d + 1),
        ')' | ']' => (d > 0).then_some(d - 1),
        _ => Some(d),
    }) == Some(0);
    if !balanced {
        return None;
    }
    k.parse().ok()
}

/// A BANK READ DYNAMICALLY BUT WRITTEN ONLY AT KNOWN REGISTERS IS SIZED TO THOSE REGISTERS.
///
/// An indexed read (`indexed_element`) clamps its subscript to `BANK_REGS - 1`, so
/// [`size_register_banks`] had to keep that bank at all 512 registers - a 2 KB private array a
/// shader indexes at run time. MEASURED (a fighting title's fight shaders, one module compiled per pipeline on a
/// desktop GPU): every module slower than 140 ms had one - a skinned vertex program reading its
/// bone palette out of `sa` - and those compiles are the in-fight display freezes (the browser
/// declines presents until the pipeline exists: 234 ms desktop, ~500 ms on the phone).
///
/// When every WRITE to the bank is at a literal register (or the bounded uniform copy loop), the
/// registers past the highest one written are never written and hold zero, so a dynamic read
/// `bank[min(i, 511u)]` equals `select(0u, bank[min(i, (N-1)u)], i < Nu)` with `N` the written
/// extent - which only needs an array of N. A bank with any DYNAMIC write is left alone: what
/// it holds past N cannot be bounded from the text.
pub(super) fn bound_dynamic_reads(module: &str) -> String {
    if !arm_on(SIZE_BANKS_ARM) || !arm_on(BOUND_READS_ARM) {
        return module.to_string();
    }
    let mut out = String::with_capacity(module.len());
    let mut rest = module;
    // Region by region (stage by stage), as `size_register_banks` sizes them.
    loop {
        let (region, next) = match rest.find(BANKS_MARKER) {
            Some(at) => {
                let after = at + BANKS_MARKER.len();
                let end = rest[after..].find(BANKS_MARKER).map_or(rest.len(), |n| after + n);
                out.push_str(&rest[..after]);
                (&rest[after..end], &rest[end..])
            }
            None => {
                out.push_str(rest);
                break;
            }
        };
        let mut region = region.to_string();
        for bank in ["r", "o", "i", "pa", "sa"] {
            if let Some(r) = bound_bank_reads(&region, bank) {
                region = r;
            }
        }
        out.push_str(&region);
        rest = next;
    }
    out
}

/// [`bound_dynamic_reads`] for one bank of one stage region; `None` when it does not apply.
pub(super) fn bound_bank_reads(region: &str, bank: &str) -> Option<String> {
    const CLAMP: &str = "u32(max(";
    let full = format!(", {}u)", BANK_REGS - 1);
    let bytes = region.as_bytes();
    let mut written_high: Option<usize> = None;
    let mut reads: Vec<(usize, usize, String)> = Vec::new(); // (start of `bank[`, end past `]`, index expr)
    let mut from = 0usize;
    while let Some(rel) = region[from..].find(bank) {
        let start = from + rel;
        from = start + bank.len();
        if start > 0 && (bytes[start - 1].is_ascii_alphanumeric() || bytes[start - 1] == b'_') {
            continue;
        }
        if bytes.get(from) != Some(&b'[') {
            continue;
        }
        let sub = subscript_text(&region[from + 1..])?;
        let end = from + 1 + sub.len() + 1;
        let is_write = {
            let t = region[end..].trim_start();
            t.starts_with('=') && !t.starts_with("==")
        };
        if let Ok(n) = sub.parse::<usize>() {
            // A literal register: a read of it past every write is zero too, but it has to be
            // IN the array, so it counts toward the extent either way.
            written_high = Some(written_high.map_or(n, |h| h.max(n)));
            continue;
        }
        if sub == format!("gxp_{bank}_k") {
            let bound = uniform_loop_bound(region)?;
            if bound > 0 {
                written_high = Some(written_high.map_or(bound - 1, |h| h.max(bound - 1)));
            }
            continue;
        }
        // The only dynamic form handled: `indexed_element`'s full-bank clamp, READ.
        let expr = sub.strip_prefix("min(")?.strip_suffix(&full)?;
        if is_write || !expr.starts_with(CLAMP) {
            return None;
        }
        reads.push((start, end, expr.to_string()));
    }
    if reads.is_empty() {
        return None;
    }
    let n = written_high.map_or(0, |h| h + 1);
    if n >= BANK_REGS {
        return None;
    }
    let mut out = String::with_capacity(region.len());
    let mut at = 0usize;
    for (start, end, expr) in reads {
        out.push_str(&region[at..start]);
        if n == 0 {
            out.push_str("0u");
        } else {
            let _ = write!(out, "select(0u, {bank}[min({expr}, {}u)], {expr} < {n}u)", n - 1);
        }
        at = end;
    }
    out.push_str(&region[at..]);
    Some(out)
}

/// The literal register count the SA copy loop emitted by [`emit_secondary_attrs`] runs to.
pub(super) fn uniform_loop_bound(region: &str) -> Option<usize> {
    let at = region.find("gxp_sa_k < ")? + "gxp_sa_k < ".len();
    let sub = &region[at..];
    let digits = sub.len() - sub.trim_start_matches(|c: char| c.is_ascii_digit()).len();
    sub[..digits].parse().ok()
}
