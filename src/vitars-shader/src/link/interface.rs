use super::*;
pub fn link_programs(vbytes: &[u8], fbytes: &[u8]) -> Result<LinkedProgram, LinkError> {
    link_programs_with(vbytes, fbytes, LinkOptions::default())
}

pub fn link_programs_with(vbytes: &[u8], fbytes: &[u8], opts: LinkOptions) -> Result<LinkedProgram, LinkError> {
    let mut prof = LinkPhase::start();
    let vprog = Program::parse(vbytes).map_err(LinkError::VertexParse)?;
    let fprog = Program::parse(fbytes).map_err(LinkError::FragmentParse)?;
    if vprog.kind != ProgramKind::Vertex || fprog.kind != ProgramKind::Fragment {
        return Err(LinkError::WrongKind);
    }

    let vrc = recompile_memo(&VERTEX_RC_MEMO, vbytes, recompile_vertex).map_err(LinkError::VertexRecompile)?;
    let frc = recompile_memo(&FRAGMENT_RC_MEMO, fbytes, recompile_fragment).map_err(LinkError::FragmentRecompile)?;
    prof.lap(0);

    // Memory loads, in EITHER stage: each must resolve to a bindable window or the pair falls
    // back NAMING the gap (the plan's own resolver call swallows the reason, because a plan has
    // no error channel).
    crate::module::resolve_mem_windows(&vprog, &vrc.shader)
        .map_err(|why| LinkError::MemWindowUnresolved { why })?;
    let fmem_windows = crate::module::resolve_mem_windows(&fprog, &frc.shader)
        .map_err(|why| LinkError::FragmentMemWindowUnresolved { why })?;

    let mut vplan = plan_vertex_bindings(&vprog, &vrc.shader);
    let mut fplan =
        plan_bindings(&frc.shader, fprog.sa_carried_extent(), |u| fprog.sampler_is_cube(u as u32));
    fplan.mem_windows = fmem_windows;
    // Memory STORES, fragment stage only: each program that stores must resolve the buffers it
    // writes through, or the pair falls back naming why.
    fplan.store_windows = crate::module::resolve_store_windows(&fprog, &frc.shader)
        .map_err(|why| LinkError::FragmentMemWindowUnresolved { why })?;

    // The vertex must place clip POSITION in o0..o3 (what the rasteriser consumes) and its
    // varyings block must have VALIDATED - otherwise its varying placement is unknown.
    //
    // "Validated" is `varyings_error`, not "produced at least one varying". An empty output list
    // used to stand for both "the block did not decode" and "this program outputs clip position
    // and nothing else", and those are opposite situations: the first must fall back, the second
    // is a perfectly linkable DEPTH-ONLY program. Conflating them cost this title its whole
    // 1024x1024 shadow pass - 13 of its 16 draws fell back with a message naming a layout
    // problem that did not exist.
    let written = output_written_lanes(&vrc.shader);
    let clip: [bool; 4] = std::array::from_fn(|l| written.get(l).copied().unwrap_or(false));
    if !clip.iter().all(|w| *w) {
        return Err(LinkError::VertexClipPositionNotWritten { written: clip });
    }
    if let Some(why) = vprog.varyings_error {
        return Err(LinkError::VertexVaryingsUndecoded { why });
    }

    // Match the two stages' own statements of the interface, by usage - against the vertex
    // program the fragment was PATCHED against when the caller names one (see
    // `LinkOptions::patched_against`), whose lanes the bound program then fills by position.
    let iface = match opts.patched_against.as_deref() {
        Some(pbytes) if pbytes != vbytes => {
            let pprog = Program::parse(pbytes).map_err(LinkError::VertexParse)?;
            if pprog.kind != ProgramKind::Vertex {
                return Err(LinkError::WrongKind);
            }
            if let Some(why) = pprog.varyings_error {
                return Err(LinkError::VertexVaryingsUndecoded { why });
            }
            let iface = plan_interface(&pprog, &fprog, &frc.shader, opts.colour_output_masked_off)?;
            report_patched_against_link(vprog.hash, pprog.hash, fprog.hash, &iface, &written);
            iface
        }
        _ => plan_interface(&vprog, &fprog, &frc.shader, opts.colour_output_masked_off)?,
    };
    let varyings = &iface.components;

    // What each attribute lane is fed when the guest binds fewer components than the program
    // declares. It is answered HERE and not in the plan because the deciding use is often in the
    // FRAGMENT stage - a surplus lane forwarded into a varying that a modulate reads - so the
    // question needs both shaders and the interface between them. See [`crate::attrflow`].
    let lands: Vec<(u32, crate::attrflow::FragLand)> = varyings
        .iter()
        .map(|c| {
            (
                c.vertex_lane,
                match c.dest {
                    ComponentDest::Register(r) => crate::attrflow::FragLand::Register(r),
                    ComponentDest::Half { register, slot } => {
                        crate::attrflow::FragLand::Half { register, slot }
                    }
                    ComponentDest::SampleCoord { .. } => crate::attrflow::FragLand::SampleCoord,
                },
            )
        })
        .collect();
    for a in &mut vplan.attributes {
        for c in 0..4u32 {
            a.surplus_fill[c as usize] =
                crate::attrflow::lane_fill(&vrc.shader, &frc.shader, a.base_lane, c, &lands);
        }
    }

    // AND THEN, FOR EACH ATTRIBUTE THE CALLER TOLD US ABOUT, WHETHER IT CAN BE FETCHED AS
    // AN INTEGER. Both halves of that question are answered above: the guest's format comes
    // from the caller, and the fills come from the analysis that has just run. See
    // `VertexAttribute::int_fetch` for the measurement and for why the lane test is "unobserved"
    // rather than "wants zero".
    for a in &mut vplan.attributes {
        let Some(&(_, fmt, gcomps)) = opts.guest_attrs.iter().find(|(lane, ..)| *lane == a.base_lane)
        else {
            continue;
        };
        // WHAT THE GUEST ACTUALLY BINDS, so the module reads only those lanes and emits the
        // fill CONSTANT for the rest - see `VertexAttribute::guest_components`. Recorded for
        // every attribute the caller named, whatever its format: it is what takes a stream off
        // the repack, and it is independent of the integer question below.
        a.guest_components = Some((gcomps as u32).clamp(1, 4));
        // GXM 0..3 are U8 / S8 / U16 / S16 - the PLAIN integer family, delivered to the shader
        // as the value itself. 4..7 are the normalised twins and 8/9 are float: those already
        // have an exact float fetch and must keep it.
        let signed = match fmt {
            0 | 2 => false,
            1 | 3 => true,
            _ => continue,
        };
        // NO LANE TEST. The narrowest integer format is two or four components wide, so a
        // one- or three-component attribute is FETCHED wider than the guest bound - but the
        // module does not READ those lanes: `guest_components`, set just above, makes every one
        // of them a baked constant. The proof the gap needs is already made, once, for both
        // halves of this.
        a.int_fetch = Some(signed);
    }

    // A PASSTHROUGH fragment program emits the PDS-loaded primary attributes verbatim (see
    // `plan_interface`), so its colour is the primary-attribute bank at register 0 - never the
    // OUTPUT bank, which nothing in the program ever writes. `plan_bindings` infers the colour
    // register from what the stream WRITES and cannot answer for a stream that writes nothing;
    // its default (`NativeO0`) would read four registers the hardware never fills.
    //
    // The precision comes from the interpolant that lands there: a HALF descriptor packs four
    // components into two registers, which is the shape `ColorPrecision::F16` unpacks.
    //
    // When that interpolant carries NO data of its own (`register_count == 0`) and a sample prefetch
    // lands at register 0, the colour IS the prefetched texel - vita2d's plain texture
    // program, every sprite of every homebrew: a body of one PHAS word and nothing else.
    // Its precision is the prefetch's: two registers hold four packed F16 channels, four
    // hold F32 (`Interpolant::prefetch_regs`). The descriptor's `half` flag describes the
    // (empty) data part and says F32 here, which read the packed halves as raw floats and
    // painted every sprite black.
    if is_passthrough(&frc.shader, &pa_read_before_write(&frc.shader).0) {
        fplan.color = ColorOutput::NonNativePa(0);
        fplan.color_precision = match fprog.interpolants.iter().find(|it| it.pa_base == 0) {
            Some(it) if it.register_count == 0 && it.prefetch.is_some() && it.prefetch_base() == Some(0) => {
                if it.prefetch_regs >= 4 {
                    crate::module::ColorPrecision::F32
                } else {
                    crate::module::ColorPrecision::F16
                }
            }
            Some(it) if it.half => crate::module::ColorPrecision::F16,
            _ => crate::module::ColorPrecision::F32,
        };
    } else if let Some(reg) = crate::module::colour_copied_from_unwritten_pa(&frc.shader) {
        // THE SAME QUESTION ONE COPY LATER. A program whose colour is a plain MOVE of a
        // register the hardware filled (`o0 = pa0` over a prefetched texel) is not a passthrough,
        // so the rule above never ran, and the precision planner - which asks the instruction
        // that BUILT the colour - stops at the move, whose 32-bit width reads as F32. The packed
        // halves then went out as two raw floats (denormals): MEASURED on an action title's
        // post chain, whose first pass copies the lit frame with exactly such a program, and the
        // whole world behind its HUD was black. The register's format is the interface's: the
        // prefetch's (`prefetch_regs`) when a sample lands there, else the interpolant's `half`.
        let precision = fprog.interpolants.iter().find_map(|it| {
            if it.prefetch_base().map(u32::from) == Some(reg) {
                Some(if it.prefetch_regs >= 4 {
                    crate::module::ColorPrecision::F32
                } else {
                    crate::module::ColorPrecision::F16
                })
            } else if u32::from(it.pa_base) == reg && it.register_count > 0 {
                Some(if it.half {
                    crate::module::ColorPrecision::F16
                } else {
                    crate::module::ColorPrecision::F32
                })
            } else {
                None
            }
        });
        if let Some(p) = precision {
            fplan.color_precision = p;
        }
    }

    // A prefetched unit is usually sampled ONLY by the PDS, so the instruction walk that built
    // the binding plan never saw it. Merge those units in so the renderer binds them.
    for pf in &iface.prefetches {
        match fplan.samplers.iter_mut().find(|b| b.unit == pf.unit) {
            Some(b) => {
                b.coords = b.coords.max(pf.binding().coords);
                // A prefetch of a CUBE sampler types the texture, whatever the instruction walk
                // decided from the stream - the two describe the same unit.
                b.cube |= pf.cube;
            }
            None => fplan.samplers.push(pf.binding()),
        }
    }
    fplan.samplers.sort_unstable_by_key(|b| b.unit);

    // The units the caller has established hold a 64-bit RAW texture (see
    // `LinkOptions::raw_units`): their bindings become `texture_2d<u32>` and their prefetches
    // raw loads. The body was emitted from the instruction stream alone, so a unit the program
    // samples ITSELF cannot be re-typed here - refuse it by name rather than bind a uint texture
    // to a `textureSample`.
    for b in fplan.samplers.iter_mut() {
        if b.unit < 64 && opts.raw_units & (1u64 << b.unit) != 0 {
            if frc.shader.instrs.iter().any(|i| matches!(i.op, Op::Tex { unit, .. } | Op::TexGather { unit, .. } if unit == b.unit)) {
                return Err(LinkError::RawUnitSampledInProgram { unit: b.unit });
            }
            if b.coords != 2 || b.cube {
                return Err(LinkError::RawUnitNotTwoDimensional { unit: b.unit });
            }
            b.raw = true;
        }
    }

    // Container literals the driver preloads into SA registers above the uniform buffer. An SA
    // read that is neither a uniform nor a literal is unmodeled texture state and hard-fails.
    let vliterals = secondary_attr_init(&vrc.shader, &vprog)?;
    let fliterals = secondary_attr_init(&frc.shader, &fprog)?;
    fplan.dual_source = opts.dual_source
        && crate::module::dual_source_eligible(
            &crate::module::with_secondary(&fprog, &frc.shader),
            fprog.sa_carried_extent(),
            &fliterals,
        );
    // In the PRIMARY stream's index space, which is what `emit_body_marked` marks. The
    // secondary stream fills SA registers and cannot read the output bank, so a split can only
    // fall in the primary.
    fplan.dual_split = crate::module::first_dest_reader(&frc.shader);
    if opts.raw64_output {
        // A destination read is served from a copy of the attachment's WORDS (see
        // `module::dest_raw_init`). Not on a multisampled pass: no 64-bit surface rendered
        // here is one, and a per-sample copy of an integer attachment is not established.
        if fplan.reads_dest_color && opts.dest_multisampled {
            return Err(LinkError::Raw64OutputUnsupported {
                why: "it reads the destination colour of a MULTISAMPLED pass, and a per-sample copy of the raw words is not emitted",
            });
        }
        if frc.shader.instrs.iter().any(|i| i.op == Op::DepthF) {
            return Err(LinkError::Raw64OutputUnsupported { why: "it writes its own depth" });
        }
        fplan.dual_source = false;
        fplan.raw64_output = true;
    }
    fplan.alpha_to_red = opts.alpha_to_red && !opts.raw64_output;
    fplan.dest_multisampled = opts.dest_multisampled;
    fplan.zero_bias_units = opts.zero_bias_units;

    // Interpolated scalar components packed four per `@location` vec4. Both stages declare the
    // same interface, so the counts are equal by construction.
    prof.lap(1);
    let fragment_varyings = (varyings.len() as u32).div_ceil(4);
    let vertex_varyings = fragment_varyings;
    if vertex_varyings > MAX_VARYINGS {
        return Err(LinkError::TooManyVaryings { needed: vertex_varyings, limit: MAX_VARYINGS });
    }

    // Each stage's statements are its SECONDARY program followed by its primary one. The
    // secondary program runs first on the hardware and exists to leave values in SA registers
    // the primary reads, so skipping it does not lose a detail - it leaves those registers
    // holding whatever the default uniform buffer had, which is how an unrelated matrix element
    // ends up scaling a surface's colour to black.
    // Both bodies are functions of their own program (its secondary program and its decoded
    // IR) and the standing emission arms, so they are emitted once per distinct blob and
    // emission epoch - see `body_memo`.
    let vbody = body_memo(0, vbytes, || {
        Ok(format!(
            "{}{}",
            emit_secondary_body(&vprog).map_err(|e| LinkError::VertexRecompile(e.into()))?,
            emit_body(&vrc.shader).map_err(|e: EmitError| LinkError::VertexRecompile(e.into()))?
        ))
    })?;
    let fbody = body_memo(1, fbytes, || {
        // Both streams under the program's one tile-register verdict - see `tile`.
        let _tile = crate::tile::fragment_tile_scope(&fprog, &frc.shader);
        Ok(format!(
            "{}{}",
            emit_secondary_body(&fprog).map_err(|e| LinkError::FragmentRecompile(e.into()))?,
            // MARKED: the dual-source module builder cuts this body at a top-level instruction
            // boundary, and `build_linked_module` strips what it does not use.
            emit_body_marked(&frc.shader)
                .map_err(|e: EmitError| LinkError::FragmentRecompile(e.into()))?
        ))
    })?;
    // Loads at a window's own base plus a constant, resolved now rather than searched for in
    // the shader - see `resolve_static_mem_reads`.
    let vbody = crate::module::resolve_static_mem_reads(&vbody, &vplan.mem_windows, "gxp_mem");
    let fbody = crate::module::resolve_static_mem_reads(&fbody, &fplan.mem_windows, "gxp_fmem");
    // What stays dynamic, four words at a time where the body reads them so - `quad_mem_reads`.
    let vbody = crate::module::quad_mem_reads(&vbody, "gxp_mem");
    let fbody = crate::module::quad_mem_reads(&fbody, "gxp_fmem");
    // A unit bound at exactly zero LOD bias samples without the bias lane - see
    // `LinkOptions::zero_bias_units`. The memoised body keeps the standing spelling;
    // the draw's knowledge rewrites this link's copy alone.
    let fbody = crate::wgsl::elide_zero_texture_bias(&fbody, opts.zero_bias_units);

    prof.lap(2);
    let wgsl = build_linked_module(
        &vbody,
        &vplan,
        &vprog,
        &vliterals,
        &fbody,
        &fplan,
        &fprog,
        &fliterals,
        &iface,
        fragment_varyings,
        frc.shader.instrs.iter().any(|i| i.op == Op::DepthF),
    );

    prof.lap(3);
    let dual_source = fplan.dual_source;
    let reads_dest_color = fplan.reads_dest_color && !dual_source;
    let dest_blend = frc.dest_blend;
    Ok(LinkedProgram {
        wgsl,
        vertex_bindings: vplan,
        fragment_bindings: fplan,
        vertex_varyings,
        fragment_varyings,
        vertex_hash: vprog.hash,
        fragment_hash: fprog.hash,
        reads_dest_color,
        dual_source,
        dest_blend,
    })
}

/// The set of OUTPUT-bank scalar lanes a vertex shader writes (indexed by lane). A lane is
/// written if any instruction whose destination is the OUTPUT bank has that lane in its write
/// mask. Sized to [`BANK_REGS`] so every reachable lane is representable.
pub(super) fn output_written_lanes(shader: &Shader) -> Vec<bool> {
    let mut written = vec![false; BANK_REGS];
    for instr in &shader.instrs {
        let Some(d) = instr.dest.as_ref() else { continue };
        if d.bank != Bank::Output {
            continue;
        }
        for c in 0..4 {
            if instr.write_mask[c] {
                let lane = d.index as usize + c;
                if lane < written.len() {
                    written[lane] = true;
                }
            }
        }
    }
    written
}

/// The channels an instruction reads from its sources. The model itself lives on the
/// instruction ([`crate::ir::Instr::read_channels`]) so the linker, the module extent scan and
/// the corpus checks cannot drift apart; this is the linker's local name for it.
pub(crate) fn read_channels(instr: &crate::ir::Instr) -> [bool; 4] {
    instr.read_channels()
}

/// The first register of the PAIR a 64-bit colour surface stores, from the colour output
/// [`crate::module::ColorOutput`] names.
///
/// A 64-BIT COLOUR IS AN ALIGNED REGISTER PAIR, AND THE LAST WRITE CAN BE EITHER HALF.
///
/// `ColorOutput::NonNativePa` is the base of the program's LAST primary-attribute write, which
/// names the colour register when the colour is one register. A 64-bit colour is two, and a
/// program fills them in whichever order its arithmetic finishes - so the last write is the low
/// register in some programs and the HIGH one in others, and reading `(last, last + 1)` takes
/// the high half plus a register past the colour. Rounding down to the even register - the
/// register-PAIR unit every double-register operand field addresses in - is the reading that
/// closes on every 64-bit program of one title's deferred G-buffer pass:
///
///  * four programs write the pair `(pa0, pa1)` with `pa0` last; four more write it with `pa1`
///    last, and two of those then hold a SCRATCH F16 value in `pa2` (both halves the same
///    `x * k - k`, consumed by the next instruction) - read as `(pa1, pa2)` that scratch became
///    the G-buffer's second word, and a `pa0` pack the program spends four instructions on was
///    dead;
///  * a two-register passthrough (`primary_reg_count = 2`) writes `pa0` then copies it to
///    `pa1`; `(pa1, pa2)` reads a register the program does not allocate;
///  * two programs write `(pa2, pa3)` with `pa2` last - their pair is aligned and unchanged.
///
/// The output bank's pair is `o[0..1]` and is already aligned.
pub(crate) fn raw64_pair_base(color: crate::module::ColorOutput) -> u32 {
    match color {
        crate::module::ColorOutput::NativeO0 => 0,
        crate::module::ColorOutput::NonNativePa(base) => base & !1,
    }
}

/// The PA-bank REGISTERS a fragment shader reads before writing them, i.e. the registers whose
/// value must arrive from outside the shader. The fragment reuses the PA bank as general
/// scratch (a computed / dependent texture coordinate is written into PA and then sampled), so
/// a register written before it is read carries an intermediate value, not an interpolated
/// vertex output. Walks the stream in order (sources are evaluated before the destination is
/// assigned) and resolves each access to a 32-bit register at the accessing instruction's
/// precision: an F32 channel reads register `index + selector`, while the four F16 channels
/// share a register PAIR (`index + selector/2`).
///
/// Returns TWO answers, because the two questions the caller asks are genuinely different.
///
/// `.0` is per 16-bit HALF: register `r` is an input if ANY half of it is read before that half
/// is written. An F16 instruction writes ONE half and the emitter preserves the other (`pa[r] =
/// (pa[r] & 0xffff0000u) | ...`), so a register whose low half an early instruction fills is NOT
/// defined - a later read of its high half still needs the interpolated value. Counting the
/// whole register as written there made a material's interpolant look like scratch, so the
/// linker routed none of it and the shader read zeros for the components nothing wrote. On this
/// title's static-world material that component is the FOG FACTOR, so every wall and building
/// came out flat `fogColour` with correct textures bound and never sampled. This is the answer
/// that decides whether an interpolant's data has to be routed.
///
/// `.1` is per REGISTER: `r` is read at a point where NEITHER half has been written. That is
/// the strictly-untouched case, and it is what the unfed-varying check must use. A register the
/// shader itself partially filled and then read another lane of is reading its OWN scratch,
/// which the hardware leaves undefined too - real programs do it on lanes whose result is dead
/// (`frag_872e7aa0` computes a 4-channel MAD over a 3-channel product and discards the fourth),
/// and failing the link over one would refuse a shader that is perfectly translatable.
/// Which instructions are NOT guaranteed to run - the ones whose writes therefore cannot kill a
/// later read.
///
/// # Why the linear reading was wrong, and what it cost
/// The read-before-write analysis above walked the stream in order, so a write ANYWHERE earlier
/// counted as defining the register. In an if/else that is exactly backwards: the two arms are
/// mutually exclusive, so a write in one arm defines nothing for a read in the other. A retail
/// title's world material is that shape -
///
/// ```text
///   [1] test p0 = (g_CloudShadowAlpha > 0)
///   [2] br  p0 -> 6            ; skip the cheap arm
///   [3] pa[4] = pa[0]          ; cheap arm: no shadow lookup
///   [4] pa[5] = pa[1]
///   [5] br      -> 11          ; over the else arm
///   [6] pa[4] = sample(unit 13, coord = pa[4..5])   ; <-- reads the varying
/// ```
///
/// - and the writes at [3]/[4] made the linker treat `pa[4..5]` as the shader's own scratch. It
/// then routed no varying into them, so the shadow lookup sampled at a coordinate of ZERO on
/// every pixel. That is silent: the pair links, every draw renders, and the picture is wrong
/// only where the branch is taken - which is why this title's front end looked perfect and its
/// courses rendered black.
///
/// The rule is the ordinary dominance one, computed structurally because these programs are
/// forward skips and loops rather than an arbitrary graph: an instruction is conditional if it
/// carries a predicate, if some forward branch jumps over it, or if it sits in a loop body. Only
/// the writes of the rest may kill. This is CONSERVATIVE in the safe direction - it can only
/// make the linker route MORE of what a fragment declares, never less.
pub(crate) fn conditionally_executed(shader: &Shader) -> Vec<bool> {
    let n = shader.instrs.len();
    let mut conditional = vec![false; n];
    for (i, instr) in shader.instrs.iter().enumerate() {
        if instr.pred != Predicate::Always {
            conditional[i] = true;
        }
        let Op::Branch { rel } = instr.op else { continue };
        let target = i as i64 + rel as i64;
        let (lo, hi) = if rel > 0 {
            // The words the branch jumps over run only when it is NOT taken.
            (i + 1, target.min(n as i64) as usize)
        } else {
            // A back edge: everything from the loop head to the edge runs a number of times the
            // stream does not fix, so none of it is guaranteed to have run at the exit.
            (target.max(0) as usize, i + 1)
        };
        for c in conditional.iter_mut().take(hi).skip(lo) {
            *c = true;
        }
    }
    conditional
}

pub(super) fn pa_read_before_write(shader: &Shader) -> (Vec<bool>, Vec<bool>) {
    // Two entries per register: index `2*r + h` is half `h`. An F32 access covers both halves.
    // `written` is the LINEAR answer (any earlier write in stream order) and feeds the strict
    // `untouched` result; `written_must` counts only writes that are on EVERY path to a later
    // instruction, and is what decides which registers have to be routed - see
    // [`conditionally_executed`].
    let mut written = vec![false; BANK_REGS * 2];
    let mut written_must = vec![false; BANK_REGS * 2];
    let mut inputs = vec![false; BANK_REGS];
    let mut untouched = vec![false; BANK_REGS];
    let conditional = conditionally_executed(shader);
    for (index, instr) in shader.instrs.iter().enumerate() {
        // Sources and destination can be at DIFFERENT widths (a format convert), so each side
        // resolves its own registers - `source_register` answers for the sources and
        // `dest_register` for the destination. See [`crate::ir::Instr::source_half_precision`].
        let read = read_channels(instr);
        for src in &instr.srcs {
            if src.bank != Bank::PrimaryAttr {
                continue;
            }
            for c in 0..4 {
                if !read[c] {
                    continue;
                }
                let Some((reg, halves)) = instr.source_register(src, c) else {
                    continue; // a swizzle constant reads no register
                };
                let reg = reg as usize;
                if reg >= BANK_REGS {
                    continue;
                }
                if halves.clone().any(|h| !written_must[reg * 2 + h]) {
                    inputs[reg] = true;
                }
                if !written[reg * 2] && !written[reg * 2 + 1] {
                    untouched[reg] = true;
                }
            }
        }
        if let Some(d) = instr.dest.as_ref()
            && d.bank == Bank::PrimaryAttr {
                for c in 0..4 {
                    if !instr.write_mask[c] {
                        continue;
                    }
                    let (reg, halves) = instr.dest_register(d, c);
                    let reg = reg as usize;
                    if reg >= BANK_REGS {
                        continue;
                    }
                    for h in halves {
                        written[reg * 2 + h] = true;
                        if !conditional[index] {
                            written_must[reg * 2 + h] = true;
                        }
                    }
                }
            }
    }
    (inputs, untouched)
}

/// One interpolated scalar component crossing the stage boundary, in interface order. The
/// hardware interpolates in floats and only then packs, so an F16 varying's two halves are two
/// SEPARATE components here and are repacked in the fragment prologue - passing the packed
/// 32-bit pattern through an interpolator would blend two unrelated numbers as one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct VaryingComponent {
    /// OUTPUT-bank lane the vertex stage writes this component to.
    pub(super) vertex_lane: u32,
    /// What the fragment stage does with it.
    pub(super) dest: ComponentDest,
}

/// Where an interpolated component goes once it reaches the fragment stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ComponentDest {
    /// A whole 32-bit PA register (an F32 interpolant's component).
    Register(u32),
    /// One 16-bit half of a PA register (an F16 interpolant packs two components per register).
    Half { register: u32, slot: u32 },
    /// A coordinate of a prefetched texture sample. It never reaches a PA register: the PDS
    /// consumes it before the shader runs, and only the sample's RESULT is visible to the code.
    SampleCoord { prefetch: usize, coord: u32 },
}

/// A texture sample the PDS performs before the fragment program runs, resolved to everything
/// the prologue needs to reproduce it. See [`crate::container::SamplePrefetch`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct PlannedPrefetch {
    /// GXM texture unit sampled.
    pub(super) unit: u8,
    /// First PA register the packed F16 result components land in.
    pub(super) pa_base: u32,
    /// How many PA registers the result occupies: 4 (four unpacked F32 components), 2 (four
    /// packed F16 components) or 1 (two). See [`crate::container::Interpolant::prefetch_regs`].
    ///
    /// Writing two unconditionally is not a harmless over-write: the register after a
    /// one-register prefetch belongs to the NEXT interpolant, so it clobbers a varying the
    /// vertex stage fed correctly. That is invisible in the WGSL and shows up only as a
    /// surface shading black.
    pub(super) regs: u32,
    /// Interface component indices of the sample coordinates, in order. EMPTY when
    /// [`Self::coords_unfed`] - there is no varying to take them from.
    pub(super) coords: Vec<usize>,
    /// The sampler is a cube map, so the coordinate is a three-component direction.
    pub(super) cube: bool,
    /// A PROJECTIVE lookup ([`crate::container::PrefetchLookup::Projective`]): [`Self::coords`]
    /// holds the texcoord's `x`, `y` and its fourth component `w`, and the sample is taken at
    /// `xy / w`. The binding stays a flat 2D texture - it is the coordinate that is projective,
    /// not the texture.
    pub(super) projective: bool,
    /// THE VERTEX PROGRAM PRODUCES NO SUCH TEXCOORD AT ALL, so the coordinate is the
    /// texture-coordinate DEFAULT and the draw is emitted anyway.
    ///
    /// A PDS prefetch names its coordinate by TEXCOORD index alone, and that index need not be
    /// one of the fragment's own interpolants - a texcoord only the PDS reads costs no PA
    /// registers. Usually the paired vertex produces it. One pair of a baseball title's 128 does
    /// not: `vert_843374b8` writes exactly `[Color0, TexCoord(1)]` and its fragment's prefetch
    /// names TEXCOORD 0.
    ///
    /// That is not a decode error - it was checked. Read as an ORDINAL into the vertex's own
    /// texcoord list, `0` would be `TexCoord(1)` and the pair would link; but over that title's
    /// 278 real prefetches the ordinal reading resolves 4 that the semantic reading resolves and
    /// the ordinal cannot, and disagrees with it nowhere
    /// (`a_prefetch_source_texcoord_read_as_an_ordinal_agrees_wherever_the_semantic_reading_works`).
    /// The semantic reading is the right one and this pair really does ask the PDS for a
    /// coordinate its vertex never writes.
    ///
    /// On the hardware the interpolator then iterates lanes the vertex never filled, which is
    /// undefined - the same situation as an SA register that is read and never written, where
    /// this linker already binds 0.0 and emits the pair rather than dropping the draw. Refusing
    /// costs the whole draw: on the user's device it was SIX draws a scene, every scene, and a
    /// draw that renders nothing is indistinguishable from one that was never issued.
    /// `VITARS_GXP_PREFETCH_UNFED=0` restores the refusal.
    pub(super) coords_unfed: bool,
}

impl PlannedPrefetch {
    /// The binding this sample needs, which the shader's own SMP instructions may not mention -
    /// a prefetched unit is often sampled ONLY by the PDS.
    /// The coordinate ARITY the emitted sample uses. ONE answer, because the module's
    /// `textureSample` and the BINDING that types its texture have to agree or the module does
    /// not compile - and they did not.
    ///
    /// # The bug this replaced, which only TINT could see
    /// `binding()` reported `coords.len()`, and for an UNFED prefetch that list is EMPTY - there
    /// is no varying to take the coordinates from, which is the whole meaning of
    /// [`Self::coords_unfed`]. So an unfed CUBE prefetch declared `coords: 0`, the binding plan
    /// typed its texture `texture_2d<f32>`, and the emission (which asks the sampler's shape, not
    /// the list) wrote `textureSample(t1, s1, vec3<f32>(0.0, 0.0, 0.0))`. That is no overload at
    /// all: real Chrome answers `no matching call to 'textureSample(texture_2d<f32>, sampler,
    /// vec3<f32>)'`, the pipeline is refused, and a refused pipeline poisons its pair and drops
    /// every draw of it [[vitars-a-failed-submit-loses-the-whole-frame]]. Found by compiling
    /// every module a corpus can produce in Chrome itself
    /// (`corpus.rs::write_every_linked_pair_wgsl` + `vitars-web/e2e/tintcheck.mjs`) - 1 of 595 -
    /// which is the check the naga-based corpus tests cannot make
    /// [[vitars-tint-rejects-what-naga-accepts]].
    pub(super) fn coord_arity(&self) -> u8 {
        if self.coords_unfed || self.projective {
            if self.cube { 3 } else { 2 }
        } else {
            self.coords.len() as u8
        }
    }

    pub(super) fn binding(&self) -> TexBinding {
        TexBinding { unit: self.unit, coords: self.coord_arity(), cube: self.cube, raw: false }
    }
}

/// The complete stage interface: the interpolated components plus the samples the PDS performs
/// from them before the fragment code runs.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Interface {
    pub(super) components: Vec<VaryingComponent>,
    pub(super) prefetches: Vec<PlannedPrefetch>,
    /// PA registers the fragment reads for a varying the vertex program does not fill, and the
    /// CONSTANT the iterator supplies for them: `(register, [half0, half1], packed)`.
    ///
    /// A GXM iterator programmed for four components off a three-component vertex output does
    /// not read garbage - it produces the texture-coordinate default, `(0, 0, 0, 1)`, the same
    /// fill a vertex ATTRIBUTE gets for the components its format does not supply. One title's
    /// fog fragment declares a four-register `TexCoord(0)` against a three-component vertex
    /// output and reads all four.
    pub(super) defaults: Vec<(u32, [f32; 2], bool)>,
    /// First PA register of a `Position` interpolant the fragment reads, if it declares one.
    ///
    /// This is NOT an interpolated varying: it is the rasteriser's own WINDOW coordinate -
    /// pixels in x/y, the depth-buffer value in z, and `1/w` in w - which is what Sony's Cg
    /// front end gives a fragment program's `POSITION`/`WPOS` semantic. See
    /// [`plan_interface`] for the corpus measurement that settles it.
    /// ...and how many of its F32 registers the fragment declares: the window coordinate's
    /// PREFIX (x, y[, z[, 1/w]]), the same prefix rule a texcoord follows.
    pub(super) window_position: Option<(u32, u32)>,
}

/// Match the vertex's declared varying outputs to the fragment's declared interpolants BY
/// USAGE and produce the interface between them: the flat list of interpolated components, plus
/// the texture samples the PDS takes from them before the fragment code runs.
///
/// Each side computes its own layout from its own container - the vertex from the varyings
/// block's texcoord widths, the fragment from its interpolant descriptors - so the two are
/// independent statements about one interface and must agree exactly: `n` interpolated
/// components occupy `n` PA registers at F32 or `ceil(n/2)` at F16. Any disagreement is a hard
/// [`LinkError`].
///
/// A PA register the fragment reads before writing is fed either by an interpolant's own data or
/// by a prefetched sample's result; anything else read is a decode error, because emitting it
/// would silently read a zero-initialised register. An interpolant (or a prefetch) the code
/// never reads is skipped: it cannot affect the picture, and skipping it keeps a shader that
/// merely declares an unmodeled usage linkable.
/// Say, once per distinct shape, that a fragment allocated more registers to a varying than the
/// vertex fills, so the surplus was filled with the iterator's texture-coordinate default. That
/// default is a modelling decision about hardware, not a fact read off the blob, and a shader
/// that actually depends on the value would go wrong quietly. Naming it is what makes it
/// findable.
/// Whether a texcoord the vertex program does not write at all is fed the iterator's default
/// rather than refusing the pair. `VITARS_GXP_UNFED_TEXCOORD_DEFAULT=0` is the arm back.
pub(super) fn unfed_texcoord_default() -> bool {
    std::env::var("VITARS_GXP_UNFED_TEXCOORD_DEFAULT").map(|v| v.trim() != "0").unwrap_or(true)
}

/// Report, once per usage, that a fragment reads a texcoord no vertex output feeds and gets the
/// iterator's default for all of it.
pub(super) fn report_unfed_texcoord_defaulted(usage: VaryingUsage) {
    use std::collections::HashSet;
    use std::sync::Mutex;
    static SEEN: Mutex<Option<HashSet<VaryingUsage>>> = Mutex::new(None);
    let mut g = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !g.get_or_insert_with(HashSet::new).insert(usage) {
        return;
    }
    eprintln!(
        "gxp link: a fragment reads {usage:?}, which its vertex program does not write at all -          fed the iterator's default (0, 0, 0, 1) instead of refusing the pair"
    );
}

pub(super) fn report_unfilled_varying_registers(usage: VaryingUsage, vertex_components: u32, declared: u32) {
    use std::collections::HashSet;
    use std::sync::Mutex;
    static SEEN: Mutex<Option<HashSet<(VaryingUsage, u32, u32)>>> = Mutex::new(None);
    let mut g = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !g.get_or_insert_with(HashSet::new).insert((usage, vertex_components, declared)) {
        return;
    }
    // Only when a log filter was NAMED: this crate has no tracing, and a run nobody
    // configured prints nothing. The fill is the measured hardware value, so this is a
    // note, not a warning.
    if std::env::var_os("VITARS_LOG").is_some() || std::env::var_os("RUST_LOG").is_some() {
        eprintln!(
            "gxp link: {usage:?} is allocated {declared} fragment registers but the vertex program \
             fills only {vertex_components} components - the surplus is fed the iterator's default \
             (0, 0, 0, 1), the same fill a vertex attribute's missing components get"
        );
    }
}

/// Report, once per distinct shape, that a fragment consumes only a PREFIX of what the vertex
/// writes for a varying.
///
/// Unconditional and deduplicated, like every other approximation this renderer makes. It used
/// to be a hard link failure; it is now an accepted reading (see `plan_interface`), and an
/// accepted reading that turns out to be wrong has to be attributable to something. If a title
/// ever renders with a texcoord that looks truncated, this line is the first thing to check.
pub(super) fn report_varying_read_as_prefix(usage: VaryingUsage, vertex_components: u32, capacity: u32) {
    use std::collections::HashSet;
    use std::sync::Mutex;
    static SEEN: Mutex<Option<HashSet<(VaryingUsage, u32, u32)>>> = Mutex::new(None);
    let mut g = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !g.get_or_insert_with(HashSet::new).insert((usage, vertex_components, capacity)) {
        return;
    }
    eprintln!(
        "gxp link: the vertex program writes {vertex_components} components of {usage:?} but the \
         fragment declares room for {capacity} - the fragment reads that PREFIX and the surplus \
         is not iterated"
    );
}

/// Say, once per (unit, texcoord), that a PDS prefetch names a texcoord the paired vertex
/// program does not produce, so its coordinate is the texture-coordinate default.
///
/// A WARNING and not a status note: the sample lands at (0,0) for every pixel of the draw, which
/// is a flat texel where the title meant a lookup. It is still the right trade - the alternative
/// is the whole draw, and this at least paints geometry that can be seen and recognised - but it
/// is a fix we owe [[vitars-a-warning-means-we-owe-a-fix]].
pub(super) fn report_prefetch_coord_unfed(unit: u8, texcoord: u8) {
    use std::collections::HashSet;
    use std::sync::Mutex;
    static SEEN: Mutex<Option<HashSet<(u8, u8)>>> = Mutex::new(None);
    let mut g = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !g.get_or_insert_with(HashSet::new).insert((unit, texcoord)) {
        return;
    }
    eprintln!(
        "gxp link: unit {unit}'s PDS prefetch names TEXCOORD {texcoord}, which the paired VERTEX          program does not produce - the hardware would interpolate lanes the vertex never wrote,          so the coordinate is the texcoord DEFAULT (0,0) and the pair is emitted rather than the          draw dropped. The sample is one flat texel for the whole draw."
    );
}

/// `VITARS_GXP_PREFETCH_UNFED=0` - refuse the pair again instead, which drops the draw. See
/// [`PlannedPrefetch::coords_unfed`].
pub(super) fn prefetch_unfed_default() -> bool {
    std::env::var("VITARS_GXP_PREFETCH_UNFED").as_deref() != Ok("0")
}

/// Whether this fragment program is a PASSTHROUGH: its stream neither reads a primary-attribute
/// register nor writes a colour register, so it computes nothing and its result is whatever the
/// PDS loaded before it ran. In the corpus that is literally a single `Nop`.
///
/// BOTH halves matter. "Writes no colour register" alone is the condition
/// `RecompileError::ColorRegisterNeverWritten` names, and it is also true of a stream that reads
/// its varyings and leaves the answer in a temporary - a shape no real program has, but one the
/// unit fixtures use, and treating those as passthrough demands every declared interpolant be
/// routed whether the shader touches it or not.
pub(super) fn is_passthrough(fshader: &Shader, inputs: &[bool]) -> bool {
    crate::module::writes_no_color_register(fshader) && !inputs.iter().any(|&r| r)
}


/// The most varyings a permutation search will consider. 8! is 40,320 attempts, each a
/// cheap interface plan; beyond that the factorial makes the search itself the problem, and
/// a program with nine ambiguous varyings has never been seen.
pub(super) const MAX_PERMUTED_VARYINGS: usize = 8;

/// Re-lay `vout` in the order given by `perm` (indices into `vout`), recomputing each
/// varying's base lane from the origin the container established.
///
/// Only the SEQUENCE changes. The set, the widths and the lane the varying region starts
/// at are all statements the container really makes, and none of them is being re-guessed.
pub(super) fn permute_varyings(vout: &[OutputVarying], perm: &[usize]) -> Vec<OutputVarying> {
    let origin = vout.iter().map(|v| v.base_lane).min().unwrap_or(0);
    let mut lane = origin;
    perm.iter()
        .map(|&i| {
            let v = OutputVarying { usage: vout[i].usage, base_lane: lane, components: vout[i].components };
            lane += vout[i].components;
            v
        })
        .collect()
}

/// Every permutation of `0..n`, smallest-first (Heap's algorithm would do, but the counts
/// here are tiny and a plain recursive build keeps the order deterministic - which matters,
/// because a tie has to be reported as a tie rather than resolved by iteration order).
pub(super) fn permutations(n: usize) -> Vec<Vec<usize>> {
    if n == 0 {
        return vec![Vec::new()];
    }
    let mut out = Vec::new();
    for head in 0..n {
        for rest in permutations(n - 1) {
            let mut p = Vec::with_capacity(n);
            p.push(head);
            p.extend(rest.into_iter().map(|i| if i >= head { i + 1 } else { i }));
            out.push(p);
        }
    }
    out
}

/// Resolve a vertex program whose varying ORDER the container could not read
/// ([`VaryingOrder::Ambiguous`]) by trying every permutation against THIS fragment and
/// keeping the ones both stages' declarations admit.
///
/// # Why this is a reading and not a guess
/// The checks it filters on are not weak. Each fragment interpolant states how many PA
/// registers it spans and at what precision; the vertex states how many components it
/// produces for each usage; and the lane accounting has to close. A varying assigned to
/// the wrong slot generally lands a 2-component value where the fragment reads 4, which
/// [`plan_interface`] already rejects. So a permutation that survives is one the blobs
/// themselves permit, and if exactly ONE does, the order is determined by the data.
///
/// If several survive the pair is still refused, with the count - because "we could not
/// tell which of three" is a fact worth reporting, and picking one would be exactly the
/// confident wrong picture this whole path exists to avoid.
pub(super) fn resolve_ambiguous_order(
    vprog: &Program,
    fprog: &Program,
    fshader: &Shader,
    colour_masked_off: bool,
) -> Result<Vec<OutputVarying>, LinkError> {
    let vout = &vprog.output_varyings;
    if vout.len() > MAX_PERMUTED_VARYINGS {
        return Err(LinkError::VaryingOrderAmbiguous { varyings: vout.len(), surviving: 0 });
    }
    let mut survivors: Vec<Vec<OutputVarying>> = Vec::new();
    for perm in permutations(vout.len()) {
        let candidate = permute_varyings(vout, &perm);
        if plan_interface_with(fprog, fshader, &candidate, colour_masked_off).is_ok() {
            survivors.push(candidate);
        }
    }
    match survivors.len() {
        1 => Ok(survivors.pop().expect("checked")),
        n => Err(LinkError::VaryingOrderAmbiguous { varyings: vout.len(), surviving: n }),
    }
}

/// Which OUTPUT-bank scalar lanes a vertex program's code actually writes.
///
/// This is the vertex program's own statement about its lane layout, and it is the evidence
/// the containers do not carry. A varying occupies a contiguous run of lanes, so the set of
/// written lanes - and, more tellingly, the HOLES in it - shows where the runs begin and end.
pub(super) fn written_output_lanes(vshader: &Shader) -> Vec<bool> {
    let mut w = Vec::new();
    for instr in &vshader.instrs {
        let Some(d) = instr.dest.as_ref() else { continue };
        if d.bank != Bank::Output {
            continue;
        }
        for c in 0..4 {
            if instr.write_mask[c] {
                let lane = d.index as usize + c;
                if w.len() <= lane {
                    w.resize(lane + 1, false);
                }
                w[lane] = true;
            }
        }
    }
    w
}

/// Does the CONVENTION's lane layout agree with what the vertex program's code writes?
///
/// # Why this is the check that was missing
/// The varyings block states the SET of varyings and each one's width, but not their ORDER,
/// and the convention (colours, fog, then texcoords ascending) fills that in. Until now the
/// convention was either trusted outright (`Assumed`) or refused outright (`Ambiguous`, the
/// COLOR1 case) - and neither was ever checked against the one witness that can speak: the
/// program's own writes.
///
/// It can speak, and it is precise. MEASURED on `vert_82bfdfb0`, whose layout
/// the convention puts at `Fog@4..5, TexCoord(0)@6..10, TexCoord(1)@10..14, ...`: the code
/// writes lanes `[4, 6,7,8,9, 10..21]` - **lane 5 is not written**, exactly the reserved
/// second lane of a one-component Fog. A layout that placed anything else at lane 4 would
/// have to explain that hole. Across that program's siblings this hole falls where the
/// convention says every time, which is why that title renders correctly under it.
///
/// So: accept the convention when the code does not CONTRADICT it, using the same verdict the
/// corpus test `assumed_varying_orders_the_vertex_code_contradicts` established and asserts on
/// across 261 assumed-order programs of four titles - only one of the three things a layout can
/// be measured against refutes it:
///
/// * a lane the code writes that no declared run covers and that lies BELOW the top of the
///   layout REFUTES it. Only a wrong layout can produce one, because a wrong width or a wrong
///   position shifts every run after it and the writes then land in the gaps.
/// * a lane written at or ABOVE the top of the layout is not evidence about the order at all.
///   The output bank's top holds things that are not varyings - clip planes, point size, and
///   the reserved lane a varyings block can declare above its texcoords - and no run is placed
///   there for a permutation to get wrong.
/// * a declared run the program never STARTS is not evidence either. The hardware allows a
///   declared varying to go unproduced, and that is exactly what the corpus test's UNWRITTEN
///   verdict names; requiring every run to be started refuses a program for something the
///   layout does not claim. (This gate did require it, which is what refused a golf title's
///   three world vertex programs: each declares ten texture coordinates and fills eight.)
///
/// Trailing lanes of a run may legitimately be unwritten (a three-component colour in a
/// four-lane slot, a one-component fog in its two-lane slot), and those HOLES are the
/// convention's own corroboration where they fall exactly where it says.
pub(super) fn convention_agrees_with_the_code(vout: &[OutputVarying], vshader: &Shader) -> bool {
    let written = written_output_lanes(vshader);
    let in_a_run = |lane: usize| {
        // The clip position owns the first lanes and is not a varying.
        lane < crate::container::VERTEX_POSITION_LANES as usize
            || vout.iter().any(|v| {
                let lo = v.base_lane as usize;
                lane >= lo && lane < lo + v.components as usize
            })
    };
    let top = vout
        .iter()
        .map(|v| v.base_lane as usize + v.components as usize)
        .max()
        .unwrap_or(0);
    !written.iter().enumerate().any(|(lane, &w)| w && lane < top && !in_a_run(lane))
}

/// The vertex lane order the paired FRAGMENT's declaration implies, or `None` when the two
/// sides do not name the same set of varyings.
///
/// # The competing reading, spelled out so it can be MEASURED rather than argued
/// The convention orders a vertex's varyings `Color0, Color1, Fog, TexCoord0..9`. The
/// fragment states an order explicitly - its interpolant descriptors accumulate a PA base in
/// declaration order - and a texcoord consumed by a PDS PREFETCH takes its place in that
/// sequence even though it never lands in a PA register of its own. The two disagree on most
/// of one title's pairs, and neither reading had a witness that could settle it.
///
/// It has one now: one title's trackside billboard (`79d26abb534d2ea4`). Under the
/// convention its `Color1` is fed the vertex's UV attribute and the panel paints a
/// green-to-red ramp; the fragment's own order puts `TexCoord(0)` in that slot instead.
/// `VITARS_GXP_VARYING_ORDER=fragment` selects this reading so the two can be compared on
/// that frame. It is a DIAGNOSTIC and off by default - the convention still ships until the
/// oracle says otherwise.
pub(super) fn fragment_declared_order(vprog: &Program, fprog: &Program) -> Option<Vec<OutputVarying>> {
    let mut want: Vec<VaryingUsage> = Vec::new();
    for it in &fprog.interpolants {
        want.push(it.usage);
        // The prefetched texcoord is interpolated and delivered like any other varying; it is
        // simply consumed by the sampler rather than left in a register, so it occupies its
        // place in the sequence and must not be skipped.
        if let Some(pf) = &it.prefetch {
            want.push(VaryingUsage::TexCoord(pf.source_texcoord));
        }
    }
    let vout = &vprog.output_varyings;
    // All-or-nothing, for the same reason `attribute_order` is: a partial cover would order
    // some varyings by the fragment and the rest by the convention, which is neither reading.
    let mut a: Vec<String> = want.iter().map(|u| format!("{u:?}")).collect();
    let mut b: Vec<String> = vout.iter().map(|v| format!("{:?}", v.usage)).collect();
    a.sort();
    b.sort();
    if a != b {
        return None;
    }
    let perm: Vec<usize> = want
        .iter()
        .map(|u| vout.iter().position(|v| v.usage == *u).expect("cover checked above"))
        .collect();
    Some(permute_varyings(vout, &perm))
}

/// One vertex ATTRIBUTE copied straight into output lanes: `(the varying its semantic names,
/// the lanes it was copied to)`, one entry per attribute that is forwarded at all.
///
/// # Why a MOVE is evidence the varyings block is not
/// The block states the SET of varyings and each one's width; the order is the convention's to
/// fill in, and there has been no witness for it that is not itself a convention.
/// `mov Output[n] <- PrimaryAttr[m]` is one: register `m` belongs to a declared attribute, that
/// attribute's semantic names a varying, and lane `n` therefore carries that varying. It is a
/// statement about ONE lane, so unlike [`crate::container::attribute_order`] - which needs the
/// attributes to cover the declared set EXACTLY, i.e. a passthrough program - it survives the
/// other varyings being computed rather than forwarded. Almost no real program is a
/// passthrough; plenty forward one input.
///
/// Only `Mov` counts. A value that is computed with says nothing about which varying it IS.
pub(super) fn forwarding_claims(vprog: &Program, vshader: &Shader) -> Vec<(VaryingUsage, Vec<u32>)> {
    use crate::container::ParamCategory;
    let usage_of = attribute_varying;
    let mut by_attr: Vec<(i32, VaryingUsage, Vec<u32>)> = Vec::new();
    for instr in &vshader.instrs {
        if !matches!(instr.op, Op::Mov) {
            continue;
        }
        let (Some(d), Some(s)) = (instr.dest.as_ref(), instr.srcs.first()) else { continue };
        if d.bank != Bank::Output || s.bank != Bank::PrimaryAttr {
            continue;
        }
        for c in 0..4 {
            if !instr.write_mask[c] {
                continue;
            }
            let src_reg = s.index as u32 + s.swizzle[c] as u32;
            let Some(a) = vprog.parameters.iter().find(|a| {
                a.category == ParamCategory::Attribute
                    && a.resource_index >= 0
                    && src_reg >= a.resource_index as u32
                    && src_reg < a.resource_index as u32 + a.component_count as u32
            }) else {
                continue;
            };
            let Some(u) = usage_of(a) else { continue };
            let lane = d.index as u32 + c as u32;
            match by_attr.iter_mut().find(|(reg, _, _)| *reg == a.resource_index) {
                Some((_, _, lanes)) => {
                    if !lanes.contains(&lane) {
                        lanes.push(lane);
                    }
                }
                None => by_attr.push((a.resource_index, u, vec![lane])),
            }
        }
    }
    for (_, _, lanes) in &mut by_attr {
        lanes.sort_unstable();
    }
    by_attr.into_iter().map(|(_, u, lanes)| (u, lanes)).collect()
}

/// The varying an attribute's semantic names. POSITION, normals, tangents and blend weights are
/// consumed rather than forwarded and name no varying.
pub(super) fn attribute_varying(p: &crate::container::Parameter) -> Option<VaryingUsage> {
    use crate::container::{SEMANTIC_COLOR, SEMANTIC_FOGCOORD, SEMANTIC_TEXCOORD};
    match p.semantic {
        SEMANTIC_FOGCOORD => Some(VaryingUsage::Fog),
        SEMANTIC_COLOR => match p.semantic_index {
            0 => Some(VaryingUsage::Color0),
            1 => Some(VaryingUsage::Color1),
            _ => None,
        },
        SEMANTIC_TEXCOORD => Some(VaryingUsage::TexCoord(p.semantic_index)),
        _ => None,
    }
}

/// Is the DERIVATION reading in force (`VITARS_GXP_DERIVED_CLAIMS=0` turns it off)? An A/B
/// arm, so both layouts are reachable from one build.
pub(super) fn derived_claims_enabled() -> bool {
    std::env::var("VITARS_GXP_DERIVED_CLAIMS").as_deref() != Ok("0")
}

/// Output lanes whose value is COMPUTED from exactly one varying-naming attribute and nothing
/// else that varies per vertex: `(the varying that attribute's semantic names, the lanes)`.
///
/// # Why this is evidence where a computed value otherwise is not
/// [`forwarding_claims`] counts only `mov`s, because "a value that is computed with says nothing
/// about which varying it IS" - in general. It is asked here of ONE narrow case: a
/// [`VaryingOrder::Known`] layout, which was read off the attributes on the premise that the
/// program is a PASSTHROUGH (its outputs are its inputs, in `resource_index` order). A program
/// whose output run is built from the COLOR attribute alone, scaled by uniforms, and whose next
/// run is built from the TEXCOORD attribute alone, run through a uniform matrix, is not a
/// passthrough in the order the attributes sit - the premise is refuted by the code, and the
/// same derivations are then the best statement of the order.
///
/// MEASURED on a fighting title's 2D sprite program (`624410e18249e17f`, its logo, title and
/// menu layer): attributes `POSITION@pa0, TEXCOORD0@pa4, COLOR0@pa8`, so the attribute reading
/// put `TexCoord(0)` at lane 4. The code writes `o[4..8] = gColor * pa[8..12]` and
/// `o[8..12] = gUVTranslate * pa[4..8]`. Linked the attribute way, the fragment sampled its
/// texture at the vertex COLOUR (1,1) - a black corner texel - and multiplied by the UV, so the
/// company logo, the title screen and every menu drew as a flat black quad.
///
/// A lane counts only when its ancestry is exactly ONE attribute: POSITION, a normal or a
/// second attribute anywhere in it names no single varying, and an indexed read the walk cannot
/// resolve poisons the lane rather than guess.
pub(super) fn derivation_claims(vprog: &Program, vshader: &Shader) -> Vec<(VaryingUsage, Vec<u32>)> {
    use crate::container::ParamCategory;
    // Bit `i` = attribute `attrs[i]`; the top bit = "an unresolvable indexed read reached this".
    const UNKNOWN: u64 = 1 << 63;
    let attrs: Vec<&crate::container::Parameter> = vprog
        .parameters
        .iter()
        .filter(|p| p.category == ParamCategory::Attribute && p.resource_index >= 0)
        .take(63)
        .collect();
    let slot = |b: Bank| match b {
        Bank::Temp => Some(0usize),
        Bank::PrimaryAttr => Some(1),
        Bank::Output => Some(2),
        Bank::Internal => Some(3),
        _ => None,
    };
    let at = |bank: usize, reg: usize| (reg < BANK_REGS).then_some(bank * BANK_REGS + reg);
    let mut m = vec![0u64; 4 * BANK_REGS];
    for (i, a) in attrs.iter().enumerate() {
        let base = a.resource_index as usize;
        for r in base..base + (a.component_count as usize).max(1) {
            if let Some(k) = at(1, r) {
                m[k] |= 1 << i;
            }
        }
    }
    for instr in &vshader.instrs {
        let read = instr.read_channels();
        let mut acc = 0u64;
        for src in &instr.srcs {
            if src.bank == Bank::Indexed {
                if let Some(b) = slot(crate::ir::indexed_sub_bank(src.index))
                    && m[b * BANK_REGS..(b + 1) * BANK_REGS].iter().any(|&x| x != 0)
                {
                    acc |= UNKNOWN;
                }
                continue;
            }
            let Some(b) = slot(src.bank) else { continue };
            for c in 0..4 {
                if !read[c] {
                    continue;
                }
                if let Some((reg, _)) = instr.source_register(src, c)
                    && let Some(k) = at(b, reg as usize)
                {
                    acc |= m[k];
                }
            }
        }
        let Some(d) = instr.dest.as_ref() else { continue };
        let Some(db) = slot(d.bank) else { continue };
        // A conditional write leaves the old value live on the other path, and a half-precision
        // write fills one half of its register - both keep what was there.
        let keep = instr.pred != Predicate::Always || instr.half_precision;
        for c in 0..4 {
            if !instr.write_mask[c] {
                continue;
            }
            let reg = d.index as usize + if instr.half_precision { c >> 1 } else { c };
            if let Some(k) = at(db, reg) {
                m[k] = if keep { m[k] | acc } else { acc };
            }
        }
    }
    let mut by_attr: Vec<(usize, VaryingUsage, Vec<u32>)> = Vec::new();
    for lane in crate::container::VERTEX_POSITION_LANES as usize..BANK_REGS {
        let mask = m[2 * BANK_REGS + lane];
        if mask.count_ones() != 1 || mask & UNKNOWN != 0 {
            continue;
        }
        let i = mask.trailing_zeros() as usize;
        let Some(u) = attribute_varying(attrs[i]) else { continue };
        match by_attr.iter_mut().find(|(a, _, _)| *a == i) {
            Some((_, _, lanes)) => lanes.push(lane as u32),
            None => by_attr.push((i, u, vec![lane as u32])),
        }
    }
    by_attr.into_iter().map(|(_, u, lanes)| (u, lanes)).collect()
}

/// Does a candidate lane layout put a forwarded attribute into a varying that is not the one its
/// semantic names? Returns the first contradiction, spelled out.
///
/// # The bar this sets, and why it is set so high
/// A claim counts ONLY when the attribute's lanes are exactly one declared run - same first
/// lane, same length. Anything less is not an order question:
///
/// - A PARTIAL run is PACKING. One title writes `VertexColour1` into lane 9 of a four-lane
/// `TexCoord(0)@6..10` - a scalar tucked into a spare texcoord channel, which is a thing
/// shaders do and says nothing about where TexCoord(0) sits. - Lanes spanning SEVERAL runs is
/// DUPLICATION. One title's `uv1_uv2` is copied to `16..18` and `18..20` at once; one
/// attribute cannot name two varyings, so it names neither.
///
/// What is left is the shape that can only be an order statement: a whole run, filled by one
/// attribute, whose semantic names a different varying than the layout does. MEASURED across
/// four corpora, exactly that shape appears on one title's billboard family (`In.UV1` fills
/// the whole of what the convention calls `Color1`) and on ONE program of a second title, and
/// on NOTHING at all in a third - which is what makes it usable: that third renders correctly
/// under the convention today and any reading that moves its lanes is wrong.
pub(super) fn forwarding_contradicts(vout: &[OutputVarying], claims: &[(VaryingUsage, Vec<u32>)]) -> Option<String> {
    for (usage, lanes) in claims {
        let (Some(&first), Some(&last)) = (lanes.first(), lanes.last()) else { continue };
        // Contiguous, or it is not a run.
        if last + 1 - first != lanes.len() as u32 {
            continue;
        }
        let Some(run) = vout
            .iter()
            .find(|v| v.base_lane == first && v.components == lanes.len() as u32)
        else {
            continue;
        };
        if run.usage != *usage {
            return Some(format!(
                "lanes {first}..{} are filled by one attribute whose semantic is {usage:?}, but \
                 this layout puts {:?} there",
                last + 1,
                run.usage
            ));
        }
    }
    None
}

/// The lanes each declared varying is filled from, when the vertex program forwards EVERY one of
/// them straight from an attribute - a COMPLETE reading of the code rather than one claim plus a
/// convention. Returns `None` the moment anything is missing or inconsistent.
///
/// # Why this is a separate, much stricter reading than [`forwarding_claims`]
/// A single `mov Output[n] <- PrimaryAttr[m]` is weak evidence and MEASURED to be wrong on real
/// programs: a golf title's course family forwards a COLOR-semantic attribute into the four
/// lanes the convention calls `TexCoord(0)`, because passing a colour down a spare texcoord
/// channel is a thing shaders do. Acting on that one claim re-orders twelve varyings and takes
/// the sky, the course and the whole UI with it (MEASURED: the scripted golf hole at f001880, 89% of
/// pixels, world black and sky flat green).
///
/// What is not weak is a claim set that accounts for the WHOLE layout: every declared varying
/// named, each from one attribute, each run exactly its declared width, and the runs tiling the
/// lane budget with no gap and no overlap. There is nothing left for a convention to decide, and
/// nothing a channel-reuse can hide in - a program that packs a colour into a texcoord and
/// computes the rest never produces a complete cover at all, so it is refused rather than
/// mis-read.
///
/// PACKs count as forwards where `forwarding_claims` takes only moves: a float-to-float VPCK
/// changes a value's STORAGE width and not the value, which is how the fighting title's UI
/// program writes its vertex colour (`pack o[4].xy <- pa[8].zy`, `pack o[6].xy <- pa[8].xw` -
/// swizzled, but every lane from the one attribute).
pub(super) fn forwarding_cover(vprog: &Program, vshader: &Shader) -> Option<Vec<OutputVarying>> {
    use crate::container::{ParamCategory, SEMANTIC_COLOR, SEMANTIC_FOGCOORD, SEMANTIC_TEXCOORD};
    let usage_of = |p: &crate::container::Parameter| match p.semantic {
        SEMANTIC_FOGCOORD => Some(VaryingUsage::Fog),
        SEMANTIC_COLOR => match p.semantic_index {
            0 => Some(VaryingUsage::Color0),
            1 => Some(VaryingUsage::Color1),
            _ => None,
        },
        SEMANTIC_TEXCOORD => Some(VaryingUsage::TexCoord(p.semantic_index)),
        _ => None,
    };
    let declared = &vprog.output_varyings;
    if declared.len() < 2 {
        return None; // one varying cannot be mis-ordered
    }
    // Lane -> the usage the code puts there. A lane written twice, or written from two different
    // attributes, is not a cover.
    let mut at: Vec<Option<VaryingUsage>> = vec![None; BANK_REGS];
    for instr in &vshader.instrs {
        if !matches!(instr.op, Op::Mov | Op::Pack { .. }) || instr.pred != Predicate::Always {
            continue;
        }
        let (Some(d), Some(src)) = (instr.dest.as_ref(), instr.srcs.first()) else { continue };
        if d.bank != Bank::Output || src.bank != Bank::PrimaryAttr {
            continue;
        }
        // A half-precision destination packs two components per register, so its lanes are not
        // one per channel and this reading does not model it. Refuse rather than guess.
        if instr.half_precision {
            return None;
        }
        for c in 0..4 {
            if !instr.write_mask[c] {
                continue;
            }
            let sel = src.swizzle[c] as u32;
            if sel > 3 {
                continue;
            }
            let src_reg = src.index as u32 + sel;
            let Some(a) = vprog.parameters.iter().find(|a| {
                a.category == ParamCategory::Attribute
                    && a.resource_index >= 0
                    && src_reg >= a.resource_index as u32
                    && src_reg < a.resource_index as u32 + a.component_count as u32
            }) else {
                continue;
            };
            let Some(u) = usage_of(a) else { continue };
            let lane = d.index as usize + c;
            match at.get(lane) {
                // Written twice with different meanings: not a cover.
                Some(Some(prev)) if *prev != u => return None,
                Some(_) => at[lane] = Some(u),
                None => return None,
            }
        }
    }

    // Every declared varying must be covered by exactly its own contiguous run of its own width.
    let origin = declared.iter().map(|v| v.base_lane).min()?;
    let mut out: Vec<OutputVarying> = Vec::with_capacity(declared.len());
    for v in declared {
        let first = (0..at.len()).find(|&l| at[l] == Some(v.usage))?;
        let count = at[first..].iter().take_while(|u| **u == Some(v.usage)).count() as u32;
        if count != v.components || at[first..].iter().filter(|u| **u == Some(v.usage)).count() as u32 != count {
            return None;
        }
        out.push(OutputVarying { usage: v.usage, base_lane: first as u32, components: v.components });
    }
    out.sort_by_key(|v| v.base_lane);
    // The runs must TILE the budget: start at the same origin the container placed them at, and
    // abut with no gap. A gap is a lane the code never wrote, which is a varying this reading
    // did not see and therefore did not cover.
    let mut lane = origin;
    for v in &out {
        if v.base_lane != lane {
            return None;
        }
        lane += v.components;
    }
    (out != *declared).then_some(out)
}

/// Re-order a convention-placed layout so that every forwarded attribute's usage STARTS at the
/// lane that attribute actually fills. Returns `None` when no permutation does.
///
/// # Why this is a reading of the VERTEX and the two refused ones were not
/// A `mov Output[n] <- PrimaryAttr[m]` says lane `n` carries the varying that attribute's
/// semantic names ([`forwarding_claims`]). The convention says which usage sits where. When they
/// disagree, the move is the statement about THIS program and the convention is a statement about
/// programs in general, so the move wins - and it wins without consulting the paired fragment
/// (objection 1 of the history at the call site) and without changing any usage's declared WIDTH
/// (objection 2). Only the ORDER moves; every usage keeps the components the container gave it,
/// and the lane budget therefore still closes exactly.
///
/// **The rule is a START match, not a whole-run match.** A claim's width is the container's
/// declared component count, which for an attribute the guest binds narrower than it declares
/// spans more lanes than the usage's run - so requiring the run to have the claim's LENGTH is
/// what made the witness unusable. The first lane is the part the copy cannot be wrong about.
///
/// MEASURED on one title's sky/background family (five vertex programs, all identical in
/// shape): the convention gives `Color0@4x4 Color1@8x4 TexCoord(0)@12x2` while the code copies
/// `In.UV1` - a TEXCOORD - from lane 8. The permutation that starts `TexCoord(0)` at 8 is
/// `Color0@4x4 TexCoord(0)@8x2 Color1@10x4`, whose budget closes at 14 lanes exactly, and it is
/// what makes the sky sample its own gradient texture instead of a vertex colour, removes the
/// vertical seam across the road, and paints the trackside billboard its artwork. On the
/// billboard's own program (17 lanes, four varyings) the same permutation leaves the computed
/// reflection vector at `TexCoord(1)@14x3`, feeding the cube map coordinates the convention had
/// pointed at lanes nothing writes.
/// Is the claim WIDTH consistency test in force (`VITARS_GXP_CLAIM_WIDTH=0` turns it off)?
///
/// An A/B ARM rather than a mode, so both readings are reachable from ONE build - the arms must
/// differ in one thing or the comparison is between two binaries
/// ([[vitars-browser-ab-needs-a-negative-control]]).
pub(super) fn claim_width_test() -> bool {
    std::env::var("VITARS_GXP_CLAIM_WIDTH").as_deref() != Ok("0")
}

pub(super) fn layout_from_forwarding_claims(
    vout: &[OutputVarying],
    claims: &[(VaryingUsage, Vec<u32>)],
    // Whether the layout being refuted is the ATTRIBUTE reading (`VaryingOrder::Known`). Only
    // then may the ordering SEARCH below run - see `exhaustive_layout_from_claims`.
    passthrough_reading: bool,
) -> Option<Vec<OutputVarying>> {
    // Which usage each claimed START lane demands, and HOW MANY LANES that claim covers. A lane
    // claimed by two attributes is not a statement about either, so it is dropped rather than
    // resolved.
    let mut want: Vec<(u32, VaryingUsage, u32)> = Vec::new();
    for (usage, lanes) in claims {
        let (Some(&first), Some(&last)) = (lanes.first(), lanes.last()) else { continue };
        if last + 1 - first != lanes.len() as u32 {
            continue; // not one run, so it names no single varying
        }
        match want.iter().position(|(l, _, _)| *l == first) {
            Some(i) if want[i].1 != *usage => {
                want.remove(i);
            }
            Some(_) => {}
            None => want.push((first, *usage, lanes.len() as u32)),
        }
    }
    if want.is_empty() {
        return None;
    }
    // Walk the lanes in order. At each run boundary the evidence gets first refusal: if a claim
    // names a usage for THIS lane and that usage is still unplaced, it goes here. Otherwise the
    // convention's own order supplies the next one.
    //
    // Greedy rather than "satisfy every claim at once" because the two are not equally strong. A
    // claim's start lane is only reachable if the widths of what precedes it add up to it, and
    // whether they do is a fact about the container, not a choice - so a claim the walk never
    // arrives at is unsatisfiable by construction and ignoring it decides nothing. Requiring all
    // of them instead makes one unreachable claim throw away a layout the reachable ones settle,
    // which is exactly what happened on the family this was written for: `In.VColor` fills lanes
    // 12..14, no width arrangement puts a four-lane `Color0` there, and demanding it refused the
    // `TexCoord(0)@8` the same program states plainly.
    // The SLOT each usage occupies, taken from the convention's own layout rather than from its
    // component count - because the two are NOT the same and the difference is a whole lane.
    //
    // A one-component Fog sits in a TWO-lane slot (the second lane is reserved and the program
    // never writes it, which is the hole `convention_agrees_with_the_code` reads as the
    // convention's own corroboration). Re-walking the lanes at `lane += components` closes that
    // hole and shifts EVERY varying after it down by one, which is a width change - the one
    // thing this resolver's contract says it never makes. MEASURED on a golf title's
    // full-screen composite: the convention places `Fog@8x1 TexCoord(0)@10x4` and the walk
    // produced `Fog@8x1 TexCoord(0)@9x4`, so the passthrough fragment read its colour from
    // `o[9..12]` - one lane below the four the vertex writes - and the whole 960x544 world
    // scene came out BLACK behind an opaque quad whose alpha came from a lane nothing wrote.
    let mut stride: Vec<u32> = Vec::with_capacity(vout.len());
    for (i, v) in vout.iter().enumerate() {
        match vout.get(i + 1).map(|n| n.base_lane) {
            // The last run has no successor to measure against, so its own components are all
            // that is known; nothing is placed after it either way.
            None => stride.push(v.components),
            Some(n) if n >= v.base_lane + v.components => stride.push(n - v.base_lane),
            // Overlapping or descending runs are not a layout this can re-walk at all, and a
            // walk over one would invent lane numbers. Refuse instead.
            Some(_) => return None,
        }
    }
    let origin = vout.iter().map(|v| v.base_lane).min().unwrap_or(0);

    let mut placed = vec![false; vout.len()];
    let mut out: Vec<OutputVarying> = Vec::with_capacity(vout.len());
    let mut lane = origin;
    let mut satisfied = false;
    while out.len() < vout.len() {
        // A CLAIM MAY ONLY PLACE A VARYING WIDE ENOUGH TO HOLD THE WHOLE RUN IT NAMES, and
        // that is a consistency test on the evidence rather than an extra convention.
        //
        // The claim states that lanes `first..first+len` are ALL filled from one attribute whose
        // semantic is this usage. Putting a narrower varying at `first` hands the rest of that
        // run to a DIFFERENT varying - so the layout contradicts the very copy it was derived
        // from, and the start match is then honouring half a claim.
        //
        // The width comes from the attribute's DECLARED component count, which is wider than the
        // guest's binding whenever a title binds an attribute narrower than its shader declares
        // - the objection the notes on this function record. That case is exactly the one this
        // test removes: MEASURED on a baseball title's stadium family, `In.UV1` declares four
        // components and is bound `F16x2`, so its copy fills lanes 4..8 (the last two with the
        // missing-component fill) and the claim named the two-lane `TexCoord(1)`. Honouring the
        // start alone moved `TexCoord(1)` to lane 4 and pushed `Color0` to 6..10, which put the
        // ALBEDO prefetch's texcoord on lanes 10..12 - lanes the vertex program never writes -
        // so every stadium surface sampled its texture at a constant (0,0) and the frame came out
        // flat and banded. With this test the claim is unsatisfiable, the convention stands, and
        // the stadium's signage, brickwork and scoreboard are drawn from their own textures.
        //
        // It does NOT re-impose the whole-run match this function's notes rejected: a claim whose
        // run is exactly the width of the usage it names still places it, which is the shape the
        // racing title's sky/background family is resolved by.
        let claimed = want.iter().find(|(l, _, _)| *l == lane).and_then(|(_, u, len)| {
            let need = if claim_width_test() { *len } else { 0 };
            vout.iter()
                .position(|v| v.usage == *u && v.components >= need)
                .filter(|&i| !placed[i])
        });
        satisfied |= claimed.is_some();
        let i = claimed.or_else(|| (0..vout.len()).find(|&i| !placed[i]))?;
        placed[i] = true;
        out.push(OutputVarying {
            usage: vout[i].usage,
            base_lane: lane,
            components: vout[i].components,
        });
        lane += stride[i];
    }
    // A walk that satisfied no claim has resolved NOTHING, whatever it did to the lanes: the
    // claims are the entire evidence this function acts on, and a layout that answers none of
    // them is a re-ordering with no witness behind it. A walk that lands back on the convention
    // has likewise resolved nothing. (The claims are only consulted at all when
    // `forwarding_contradicts` has already fired, so both are the case where the contradiction
    // is real but the evidence cannot reach the lane that would fix it.)
    if satisfied && out != vout {
        return Some(out);
    }
    // THE GREEDY WALK CANNOT REACH A CLAIM THAT LIES PAST ITS OWN FIRST STEP, and that is
    // not a claim that decides nothing - it is one that decides the order of what comes
    // BEFORE it. Search the orderings.
    //
    // The walk above consults a claim only when it ARRIVES at the claimed lane, so it can never
    // discover that placing a different varying first is what makes that lane reachable.
    // MEASURED on a baseball title's menu pair (`27ef71ac110cd816`): the convention places
    // `TexCoord(0)@4x2 Color0@6x4`, and the vertex's own `mov o[8..10] <- PrimaryAttr(UV)`
    // claims `TexCoord(0)` at lane 8 - a lane the walk steps straight over (4, 6, 10). The one
    // ordering that satisfies the claim is `Color0@4x4 TexCoord(0)@8x2`, and under the
    // convention's layout the fragment read the UV where the colour belongs and sampled its
    // texture at the SQUARED VERTEX COLOUR: every menu came out a saturated green-to-cyan ramp
    // with the dialog text unreadable. With it, the menu is the real one.
    //
    // AND ONLY WHERE THE ATTRIBUTE READING'S OWN PREMISE IS REFUTED. `VaryingOrder::Known`
    // means the layout was read off the ATTRIBUTES, which is a reading of a PASSTHROUGH - the
    // program's outputs are its inputs, in `resource_index` order. A forwarding move that
    // contradicts it refutes exactly that premise, and the same moves are then the best evidence
    // for the real order, so searching the orderings that satisfy them reads the witness that
    // did the refuting. An `Ambiguous` layout has no such premise (the convention placed a
    // `Color1` no attribute confirms) and has its own reading downstream
    // (`convention_agrees_with_the_code`, then `resolve_ambiguous_order`); preempting it is a
    // MEASURED regression - on a racer's two `Ambiguous` world programs the search swaps
    // `Color0` and `Color1` and the grass comes back washed out in pale streaks with the
    // foliage unshaded, one shot of twelve.
    //
    // UNIQUE OR NOTHING, AND BOUNDED. Several orderings usually satisfy one claim (anything
    // after the last claimed lane is free), and picking one of them would be inventing a layout,
    // not reading one. So this acts only when EXACTLY ONE ordering satisfies EVERY claim - which
    // is what makes it a reading of the vertex - and only for a program with few enough varyings
    // to enumerate. A bigger program keeps exactly the behaviour it has today.
    if !passthrough_reading {
        return None;
    }
    exhaustive_layout_from_claims(vout, &stride, &want)
}

/// Every varying count this will enumerate orderings of. `6! = 720` layouts is nothing per
/// LINKED PAIR (which happens once per pair, not per draw), and above it the search is both
/// slow and useless: a program with ten varyings and one claim has hundreds of orderings that
/// satisfy it, so the uniqueness test refuses anyway.
pub(super) const EXHAUSTIVE_LAYOUT_MAX_VARYINGS: usize = 6;

/// The ONE ordering of `vout` that puts every claimed usage at the lane it is claimed at, or
/// `None` when there is no such ordering or more than one. `stride` is each ORIGINAL varying's
/// slot width (see the caller - a slot is not the component count).
pub(super) fn exhaustive_layout_from_claims(
    vout: &[OutputVarying],
    stride: &[u32],
    // `(claimed start lane, usage, lanes the claimed run covers)` - the same triples the greedy
    // walk takes, so both readings apply the width consistency test identically.
    want: &[(u32, VaryingUsage, u32)],
) -> Option<Vec<OutputVarying>> {
    // The ARM BACK, so the search can be A/B'd against the greedy walk alone on one build.
    // `VITARS_GXP_VARYING_RESOLVE=0` is the wider arm (it turns off the forwarding readings
    // entirely); this one keeps them and removes only the ordering search.
    if vout.len() > EXHAUSTIVE_LAYOUT_MAX_VARYINGS
        || want.is_empty()
        || std::env::var("VITARS_GXP_VARYING_RESOLVE").as_deref() == Ok("greedy")
    {
        return None;
    }
    let origin = vout.iter().map(|v| v.base_lane).min().unwrap_or(0);
    let mut found: Option<Vec<OutputVarying>> = None;
    let mut order: Vec<usize> = Vec::with_capacity(vout.len());
    let mut used = vec![false; vout.len()];
    // Depth-first over orderings, laying each one out as it goes so a partial layout that
    // already contradicts a claim is abandoned rather than completed.
    pub(super) fn walk(
        vout: &[OutputVarying],
        stride: &[u32],
        want: &[(u32, VaryingUsage, u32)],
        origin: u32,
        order: &mut Vec<usize>,
        used: &mut [bool],
        found: &mut Option<Vec<OutputVarying>>,
        second: &mut bool,
    ) {
        if *second {
            return;
        }
        if order.len() == vout.len() {
            // Lay it out and check every claim.
            let mut lane = origin;
            let mut out = Vec::with_capacity(vout.len());
            for &i in order.iter() {
                out.push(OutputVarying {
                    usage: vout[i].usage,
                    base_lane: lane,
                    components: vout[i].components,
                });
                lane += stride[i];
            }
            let need = |len: u32| if claim_width_test() { len } else { 0 };
            let ok = want.iter().all(|(l, u, len)| {
                out.iter().any(|v| v.base_lane == *l && v.usage == *u && v.components >= need(*len))
            });
            if ok {
                match found {
                    None => *found = Some(out),
                    Some(prev) if *prev != out => *second = true,
                    Some(_) => {}
                }
            }
            return;
        }
        for i in 0..vout.len() {
            if used[i] {
                continue;
            }
            used[i] = true;
            order.push(i);
            walk(vout, stride, want, origin, order, used, found, second);
            order.pop();
            used[i] = false;
        }
    }
    let mut second = false;
    walk(vout, stride, want, origin, &mut order, &mut used, &mut found, &mut second);
    if second {
        return None;
    }
    found.filter(|out| out != vout)
}

/// Say, once per distinct contradiction, that a vertex program's own forwarding moves refuse the
/// lane layout it was about to be linked with - and which layout was used instead.
pub(super) fn report_forwarding_contradiction(hash: u64, why: &str, resolution: &str) {
    use std::collections::HashSet;
    use std::sync::Mutex;
    static SEEN: Mutex<Option<HashSet<u64>>> = Mutex::new(None);
    let mut g = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !g.get_or_insert_with(HashSet::new).insert(hash) {
        return;
    }
    // Only when a log filter was NAMED (this crate has no tracing): it is a resolved layout
    // note, and a run nobody configured prints nothing.
    if std::env::var_os("VITARS_LOG").is_some() || std::env::var_os("RUST_LOG").is_some() {
        eprintln!("gxp link: vertex {hash:016x}: {why} - {resolution}");
    }
}

/// Diagnostic (`VITARS_GXP_VARYING_LAYOUT=<vhash>:<usage>@<lane>x<comps>,...`): plan ONE
/// vertex program against a lane layout typed by hand.
///
/// # Why a knob and not another reading
/// The container comment on `parse_vertex_output_varyings` ends "settling this needs a RENDER
/// ORACLE, not more container reading", and the candidate layouts a permutation can reach are
/// not the whole space: `permute_varyings` carries each usage's WIDTH with it, so a layout that
/// gives `TexCoord(0)` four lanes and `Color1` two is unreachable however the runs are reordered
/// - and that is exactly the shape a vertex whose forwarding moves fill a four-lane run from a
/// texcoord attribute is asking for. This types a layout directly so the frame can judge it.
///
/// Usages are spelled `c0`, `c1`, `fog`, `t0`..`t9`. The vertex hash is the one the
/// `gxp pair`/`gxp link` lines print. Anything unparsable is ignored with a report rather than
/// silently dropped - a diagnostic that quietly does nothing is worse than none.
pub(super) fn hand_typed_layout(vprog: &Program) -> Option<Vec<OutputVarying>> {
    let spec = std::env::var("VITARS_GXP_VARYING_LAYOUT").ok()?;
    // Several programs, separated by `;` - a family shares one defect and has to be judged as a
    // family, not one member at a time.
    let (hash, list) = spec.split(';').find_map(|one| {
        let (h, rest) = one.split_once(':')?;
        (u64::from_str_radix(h.trim().trim_start_matches("0x"), 16).ok()? == vprog.hash)
            .then_some((h, rest))
    })?;
    let _ = hash;
    let mut out = Vec::new();
    for item in list.split(',') {
        let item = item.trim();
        let (usage, rest) = item.split_once('@')?;
        let (lane, comps) = rest.split_once('x')?;
        let usage = match usage.trim() {
            "c0" => VaryingUsage::Color0,
            "c1" => VaryingUsage::Color1,
            "fog" => VaryingUsage::Fog,
            t if t.starts_with('t') => VaryingUsage::TexCoord(t[1..].parse().ok()?),
            other => {
                eprintln!("gxp link: VITARS_GXP_VARYING_LAYOUT: unknown usage {other:?}");
                return None;
            }
        };
        out.push(OutputVarying {
            usage,
            base_lane: lane.trim().parse().ok()?,
            components: comps.trim().parse().ok()?,
        });
    }
    let shown: Vec<String> = out
        .iter()
        .map(|v| format!("{:?}@{}..{}", v.usage, v.base_lane, v.base_lane + v.components))
        .collect();
    eprintln!(
        "gxp link: vertex {:016x}: HAND-TYPED lane layout {} (VITARS_GXP_VARYING_LAYOUT)",
        vprog.hash,
        shown.join(" ")
    );
    Some(out)
}

/// How many components of `iface` read a vertex output lane the vertex program NEVER WRITES.
///
/// # An unwritten lane is a FACT, and it decides layout questions the containers cannot
/// The vertex output ORDER is not stated by the varyings block ([`VaryingOrder`]), so the
/// linker has always had to choose between readings that the containers alone cannot separate -
/// which is why the notes on `VaryingOrder` ask for a render oracle. But one half of the
/// question needs no oracle at all: a candidate layout that routes a varying the FRAGMENT READS
/// onto a lane the VERTEX CODE never writes is refuted by the vertex program itself. The
/// hardware iterates whatever that lane held; the fragment then shades from a value the title
/// never produced.
///
/// MEASURED on a baseball title's stadium material, which is what this was written for: its
/// vertex program writes lanes 4..10 and 12..20 and leaves 10 and 11 alone, and BOTH readings
/// the linker could reach put a prefetch coordinate there - the convention put the LIGHTMAP's
/// texcoord on the dead pair, and the forwarding resolver put the ALBEDO's. Whichever won, one
/// of the two textures was sampled at a constant (0,0) for every fragment of every stadium
/// surface in the frame, which is a flat, banded, wrong picture that still looks like a
/// stadium.
///
/// This counts, rather than refusing: a layout with a dead read may still be the best available
/// (this title's is - no permutation of its declared widths avoids one), and the count is what
/// says so out loud instead of leaving it to be discovered from a picture.
pub(super) fn unwritten_lane_reads(iface: &Interface, written: &[bool]) -> usize {
    dead_lane_detail(iface, written).len()
}

/// The dead reads themselves: `(vertex lane, what the fragment does with it)`. A COUNT says a
/// layout is wrong; the LANES say which surface goes wrong and how, which is the difference
/// between "this pair is suspect" and "the tangent frame's third component is uninterpolated".
pub(super) fn dead_lane_detail(iface: &Interface, written: &[bool]) -> Vec<(u32, String)> {
    iface
        .components
        .iter()
        .filter(|c| !written.get(c.vertex_lane as usize).copied().unwrap_or(false))
        .map(|c| {
            let what = match c.dest {
                ComponentDest::Register(r) => format!("pa[{r}]"),
                ComponentDest::Half { register, slot } => format!("pa[{register}].h{slot}"),
                ComponentDest::SampleCoord { prefetch, coord } => {
                    format!("prefetch#{prefetch}.coord{coord}")
                }
            };
            (c.vertex_lane, what)
        })
        .collect()
}

/// Whether a projective prefetch divides by its `w` - see `container::PrefetchLookup::Projective`.
/// `VITARS_GXP_PREFETCH_PROJECTIVE=0` is the arm back to the plain lookup it used to get.
pub(super) fn projective_prefetch_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VITARS_GXP_PREFETCH_PROJECTIVE").as_deref() != Ok("0"))
}

/// A PREFETCH COORDINATE THAT LANDS ON LANES THE VERTEX NEVER WRITES IS RE-POINTED TO THE
/// LANES A FORWARDING CLAIM NAMES FOR ITS USAGE.
///
/// The PDS fetches a texture before the fragment program runs, and its coordinate is named by a
/// TEXCOORD index alone. When the declared lane widths put that texcoord on lanes the vertex
/// program demonstrably never writes, the sample is taken at whatever the allocation held -
/// which is one constant texel for the entire draw, and looks like a texture that "works" while
/// carrying none of its content.
///
/// MEASURED on a baseball title's stadium pair (`vert_71eebf0e9836ad22` + `frag_2a3e046eba8baf5e`):
/// `TexCoord(1)` feeds the LIGHTMAP prefetch - a 4096x1024 atlas - and lands on output lanes
/// 10 and 11, which none of that program's 23 instructions writes. Every world surface therefore
/// sampled the atlas at one texel, and the grandstand's seat rows, brick arches and signage were
/// flat bands of colour. The vertex COPIES its `In.UV1` attribute (semantic TEXCOORD/1) into
/// lanes 4..8, so a claim names lane 4 for that very usage, and re-pointing the coordinate there
/// draws the stand.
///
/// # Why this is not a layout change
/// It moves NO varying and changes no declared width: only the two lanes the PDS reads for one
/// sample. That matters because the declared widths of this family cannot be arranged to cover
/// the written lanes at all (see [`report_dead_lane_layout`]) - so there is no candidate ORDER
/// to switch to, and a rule that acts only on the provably dead coordinate cannot disturb a pair
/// whose coordinate is already live.
///
/// The gate is deliberately narrow: the coordinate must be dead, the claim must name the SAME
/// usage, and the claim's own lanes must all be written. `VITARS_GXP_PREFETCH_CLAIM=0` is the
/// arm back.
pub(super) fn repoint_dead_prefetch_coords(
    vprog: &Program,
    vshader: &Shader,
    fprog: &Program,
    iface: &mut Interface,
    written: &[bool],
) -> Vec<String> {
    let mut moved = Vec::new();
    if std::env::var("VITARS_GXP_PREFETCH_CLAIM").as_deref() == Ok("0") {
        return moved;
    }
    let live = |lane: u32| written.get(lane as usize).copied().unwrap_or(false);
    // Nothing to do unless a coordinate is actually dead - the common case, and the one this
    // must not touch.
    if !iface.components.iter().any(|c| {
        matches!(c.dest, ComponentDest::SampleCoord { .. }) && !live(c.vertex_lane)
    }) {
        return moved;
    }
    let claims = forwarding_claims(vprog, vshader);
    for pf in iface.prefetches.iter() {
        let dead = pf
            .coords
            .iter()
            .any(|&i| iface.components.get(i).is_some_and(|c| !live(c.vertex_lane)));
        if !dead {
            continue;
        }
        // The usage this unit's coordinate is named by, read back from the fragment's own
        // descriptor list - `PlannedPrefetch` carries the unit, not the texcoord index.
        let Some(usage) = fprog
            .interpolants
            .iter()
            .filter_map(|it| it.prefetch)
            .find(|s| s.unit == pf.unit)
            .map(|s| VaryingUsage::TexCoord(s.source_texcoord))
        else {
            continue;
        };
        // The WIDTH the coordinate spans, which for a projective lookup is four lanes (its `w`
        // is the fourth) even though it routes three.
        let n = if pf.projective { 4 } else { pf.coords.len() as u32 };
        let Some((_, lanes)) = claims
            .iter()
            .find(|(u, lanes)| *u == usage && lanes.len() as u32 >= n && lanes.iter().all(|&l| live(l)))
        else {
            continue;
        };
        let base = lanes[0];
        // The claim's run must be CONTIGUOUS from its first lane for the coordinate's width -
        // a coordinate is two (or three) adjacent lanes, and a claim assembled from scattered
        // writes names no such run.
        if (0..n).any(|c| !lanes.contains(&(base + c))) {
            continue;
        }
        for &i in pf.coords.iter() {
            if let Some(comp) = iface.components.get_mut(i)
                && let ComponentDest::SampleCoord { coord, .. } = comp.dest
            {
                comp.vertex_lane = base + coord;
            }
        }
        moved.push(format!("unit {} coord <- {usage:?}@{base}", pf.unit));
    }
    moved
}

/// Plan the interface, preferring a layout whose fragment reads all land on lanes the vertex
/// actually writes.
///
/// The precedence in [`layout_by_precedence`] is unchanged and still decides first. This only
/// acts when that choice reads a DEAD lane and another candidate does not - a case where the
/// first choice is known wrong, so replacing it cannot cost a pair that is right today.
pub(super) fn plan_interface(
    vprog: &Program,
    fprog: &Program,
    fshader: &Shader,
    colour_masked_off: bool,
) -> Result<Interface, LinkError> {
    let vshader = crate::usse::decode_shader(vprog);
    let chosen = layout_by_precedence(vprog, fprog, fshader, &vshader, colour_masked_off)?;
    let mut iface = plan_interface_with(fprog, fshader, &chosen, colour_masked_off)?;
    if hand_typed_layout(vprog).is_some() {
        return Ok(iface); // an explicitly typed layout is the answer, not a candidate
    }
    let written = output_written_lanes(&vshader);
    // THE RE-POINT RUNS ON THE WINNER, NEVER ON THE CANDIDATES. Applying it inside the
    // search below let a layout that is only reachable BECAUSE its coordinate was repaired win
    // on dead-lane count, which moved a racer's world family onto `fragment_declared_order` -
    // the reading `layout_by_precedence` records as MEASURED to break exactly that family. So
    // the layout is chosen exactly as it is today and the coordinate is repaired afterwards.
    let repoint = |iface: &mut Interface| {
        let moved = repoint_dead_prefetch_coords(vprog, &vshader, fprog, iface, &written);
        if !moved.is_empty() {
            report_repointed_prefetch(vprog.hash, &moved);
        }
    };
    let detail = dead_lane_detail(&iface, &written);
    let dead = detail.len();
    if dead == 0 {
        return Ok(iface);
    }
    // The other readings. Order is the TIE-BREAK only: a candidate wins here by reading strictly
    // FEWER dead lanes, so a pair that is right today (dead reads on neither reading) is never
    // moved, and the precedence in `layout_by_precedence` still decides everything else.
    let mut alternatives: Vec<(&str, Vec<OutputVarying>)> = Vec::new();
    if let Some(o) = forwarding_cover(vprog, &vshader) {
        alternatives.push(("the vertex's complete forwarding cover", o));
    }
    if let Some(o) = layout_from_forwarding_claims(
        &vprog.output_varyings,
        &forwarding_claims(vprog, &vshader),
        vprog.output_order == VaryingOrder::Known,
    ) {
        alternatives.push(("the vertex's forwarding claims", o));
    }
    alternatives.push(("the container's own order", vprog.output_varyings.clone()));
    if let Some(o) = fragment_declared_order(vprog, fprog) {
        alternatives.push(("the paired fragment's declaration order", o));
    }
    let mut best: Option<(usize, &str, Interface)> = None;
    for (why, order) in &alternatives {
        if *order == chosen {
            continue;
        }
        let Ok(alt) = plan_interface_with(fprog, fshader, order, colour_masked_off) else { continue };
        let n = unwritten_lane_reads(&alt, &written);
        if n < dead && best.as_ref().is_none_or(|(b, _, _)| n < *b) {
            best = Some((n, why, alt));
        }
    }
    match best {
        Some((n, why, mut alt)) => {
            report_dead_lane_layout(vprog.hash, &detail, Some((why, n)));
            repoint(&mut alt);
            Ok(alt)
        }
        None => {
            report_dead_lane_layout(vprog.hash, &detail, None);
            repoint(&mut iface);
            Ok(iface)
        }
    }
}

/// Report - once per (bound vertex, patched-against vertex, fragment) - a link planned against
/// the vertex the fragment was PATCHED against, and which of the lanes it reads the BOUND vertex
/// never writes (zero here, stale on hardware).
pub(super) fn report_patched_against_link(bound: u64, patched: u64, frag: u64, iface: &Interface, written: &[bool]) {
    use std::collections::HashSet;
    use std::sync::Mutex;
    static SEEN: Mutex<Option<HashSet<(u64, u64, u64)>>> = Mutex::new(None);
    let mut g = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !g.get_or_insert_with(HashSet::new).insert((bound, patched, frag)) {
        return;
    }
    if std::env::var_os("VITARS_LOG").is_none() && std::env::var_os("RUST_LOG").is_none() {
        return;
    }
    let dead = dead_lane_detail(iface, written);
    let lanes = dead.iter().map(|(l, w)| format!("o[{l}]->{w}")).collect::<Vec<_>>().join(" ");
    eprintln!(
        "gxp link: fragment {frag:016x} linked by the lane layout of vertex {patched:016x} (the one \
         it was PATCHED against) under bound vertex {bound:016x}; {} read(s) land on lanes the bound \
         vertex never writes{}",
        dead.len(),
        if dead.is_empty() { String::new() } else { format!(" [{lanes}]") }
    );
}

/// Report - once per vertex program - that a prefetch coordinate was re-pointed off dead lanes.
pub(super) fn report_repointed_prefetch(hash: u64, moved: &[String]) {
    use std::collections::HashSet;
    use std::sync::Mutex;
    static SEEN: Mutex<Option<HashSet<u64>>> = Mutex::new(None);
    let mut g = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !g.get_or_insert_with(HashSet::new).insert(hash) {
        return;
    }
    if std::env::var_os("VITARS_LOG").is_none() && std::env::var_os("RUST_LOG").is_none() {
        return;
    }
    eprintln!(
        "gxp link: vertex {hash:016x}: prefetch coordinate(s) landed on vertex output lanes the program never writes - RE-POINTED from the vertex's own forwarding claims: {}",
        moved.join("; ")
    );
}

/// Report - once per vertex program - that its chosen varying layout reads vertex output lanes
/// the program never writes, and whether another reading avoided them.
pub(super) fn report_dead_lane_layout(hash: u64, detail: &[(u32, String)], replaced_by: Option<(&str, usize)>) {
    use std::collections::HashSet;
    use std::sync::Mutex;
    static SEEN: Mutex<Option<HashSet<u64>>> = Mutex::new(None);
    let mut g = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !g.get_or_insert_with(HashSet::new).insert(hash) {
        return;
    }
    // This crate has no tracing subscriber of its own; the same rule as
    // `report_forwarding_contradiction` - print only when a log filter was named.
    if std::env::var_os("VITARS_LOG").is_none() && std::env::var_os("RUST_LOG").is_none() {
        return;
    }
    let dead = detail.len();
    let lanes = detail.iter().map(|(l, w)| format!("o[{l}]->{w}")).collect::<Vec<_>>().join(" ");
    match replaced_by {
        Some((why, n)) => eprintln!(
            "gxp link: vertex {hash:016x}: the preferred varying layout routed {dead} fragment read(s) onto vertex output lanes the program never writes [{lanes}] - SWITCHED to {why}, which reads {n}"
        ),
        None => eprintln!(
            "gxp link: vertex {hash:016x}: {dead} fragment read(s) land on vertex output lanes the program NEVER WRITES [{lanes}], and no other reading avoids them - this pair shades from values the title never produced. No arrangement of the declared widths covers the written lanes, so the SET or the WIDTHS are being read wrongly, not just the order"
        ),
    }
}

pub(super) fn layout_by_precedence(
    vprog: &Program,
    fprog: &Program,
    fshader: &Shader,
    vshader: &Shader,
    colour_masked_off: bool,
) -> Result<Vec<OutputVarying>, LinkError> {
    if let Some(order) = hand_typed_layout(vprog) {
        return Ok(order);
    }
    // A DIAGNOSTIC ARM, not the default: order the vertex's lanes the way the paired FRAGMENT
    // declares them. See `fragment_declared_order` for the two witnesses and for why the
    // default may not be this - a rule that gives one vertex program two lane orders depending
    // on its pairing is not a reading of anything. MEASURED as a default: it fixes a baseball
    // title's menus and BREAKS a racer's world (blocky foliage, striped road, banded terrain),
    // which is what a convention-vs-convention flip does. The vertex's own forwarding claims
    // settle both, and that is where the fix went - see `exhaustive_layout_from_claims`.
    if std::env::var("VITARS_GXP_VARYING_ORDER").as_deref() == Ok("fragment")
        && let Some(order) = fragment_declared_order(vprog, fprog) {
            return Ok(order);
        }
    // ASK THE VERTEX PROGRAM'S OWN FORWARDING MOVES FIRST, WHATEVER PLACED THE REST. See
    // `forwarding_claims` for why a move can answer the order question and the varyings block
    // cannot.
    //
    // THIS RUNS FOR A `Known` ORDER TOO, and that is a correction. `Known` means
    // `container::attribute_order` found an attribute carrying each declared varying's semantic
    // and took the attributes' `resource_index` order as the output order - which is a reading
    // of a PASSTHROUGH program, whose outputs are its inputs. A program that COMPUTES a varying
    // it also has an attribute for satisfies that cover without being a passthrough at all, and
    // then the inference is simply wrong. MEASURED on a retail title's UI pair
    // (`vert_81a7e8b8` + `frag_81a809b4`): the attributes are `aPosition`@0, `aTexCoord`@4,
    // `aColor`@8, so `attribute_order` places `TexCoord(0)@4x2 Color0@6x4` - while the code
    // moves `aColor` straight into lanes 4..8 and writes the texcoord it DIVIDES BY `uTexture`
    // into lanes 8..10. The fragment's prefetch then sampled the logo texture at the vertex
    // COLOUR (a constant 1,1), so every sprite came out one flat texel and the title screen
    // drew solid silhouettes.
    //
    // Consulting the moves here cannot disturb a program the attribute reading gets right: a
    // real passthrough forwards every attribute, so its claims AGREE with that order,
    // `layout_from_forwarding_claims` walks back onto the same layout and returns `None`. The
    // resolver is its own gate - it acts only where a claim names a usage the layout does not
    // put at that lane - which is why the contradiction report below is no longer what admits it.
    // A COMPLETE READING FIRST. When the code forwards every declared varying and the runs
    // tile the budget exactly, that IS the layout - see [`forwarding_cover`], and see the golf
    // regression recorded there for why the weaker one-claim reading below must not be
    // strengthened into this.
    if std::env::var("VITARS_GXP_VARYING_RESOLVE").as_deref() != Ok("0")
        && let Some(order) = forwarding_cover(vprog, vshader) {
            let shown: Vec<String> = order
                .iter()
                .map(|v| format!("{:?}@{}..{}", v.usage, v.base_lane, v.base_lane + v.components))
                .collect();
            report_forwarding_contradiction(
                vprog.hash,
                "the code forwards EVERY declared varying and the runs tile the budget",
                &format!("COVERED by the vertex alone -> {}", shown.join(" ")),
            );
            return Ok(order);
        }
    let claims = forwarding_claims(vprog, vshader);
    // Value-sensitive, because a knob used as an A/B ARM has to be: a presence-only reader
    // turns `=0` into an ON arm and both arms then measure the same build.
    if std::env::var("VITARS_GXP_VARYING_RESOLVE").as_deref() != Ok("0")
        && let Some(order) = layout_from_forwarding_claims(
            &vprog.output_varyings,
            &claims,
            vprog.output_order == VaryingOrder::Known,
        ) {
            let shown: Vec<String> = order
                .iter()
                .map(|v| format!("{:?}@{}..{}", v.usage, v.base_lane, v.base_lane + v.components))
                .collect();
            report_forwarding_contradiction(
                vprog.hash,
                &forwarding_contradicts(&vprog.output_varyings, &claims).unwrap_or_else(|| {
                    "a forwarded attribute starts at a lane this layout gives another varying"
                        .to_string()
                }),
                &format!("RESOLVED from the vertex alone -> {}", shown.join(" ")),
            );
            return Ok(order);
        }
    // A `Known` order's PASSTHROUGH PREMISE, tested against what the code COMPUTES. Only
    // when no move spoke at all - a move is the stronger witness and has already been heard.
    // See [`derivation_claims`].
    if vprog.output_order == VaryingOrder::Known
        && claims.is_empty()
        && derived_claims_enabled()
        && std::env::var("VITARS_GXP_VARYING_RESOLVE").as_deref() != Ok("0")
    {
        let derived = derivation_claims(vprog, vshader);
        if let Some(why) = forwarding_contradicts(&vprog.output_varyings, &derived)
            && let Some(order) = layout_from_forwarding_claims(&vprog.output_varyings, &derived, true)
        {
            let shown: Vec<String> = order
                .iter()
                .map(|v| format!("{:?}@{}..{}", v.usage, v.base_lane, v.base_lane + v.components))
                .collect();
            report_forwarding_contradiction(
                vprog.hash,
                &format!("COMPUTED, not forwarded: {why}"),
                &format!("RESOLVED from the vertex's derivations -> {}", shown.join(" ")),
            );
            return Ok(order);
        }
    }
    // WHAT EACH READING SAYS, for every pair that gets this far. A layout question is
    // settled by comparing the readings, and until now that comparison needed a rebuild with a
    // hand-typed layout: nothing printed the candidates.
    if let Some(order) = fragment_declared_order(vprog, fprog) {
        let show = |vs: &[OutputVarying]| {
            vs.iter()
                .map(|v| format!("{:?}@{}x{}", v.usage, v.base_lane, v.components))
                .collect::<Vec<_>>()
                .join(" ")
        };
        if order != vprog.output_varyings {
            report_forwarding_contradiction(
                vprog.hash,
                &format!("layout by {:?}: {}", vprog.output_order, show(&vprog.output_varyings)),
                &format!("the paired FRAGMENT declares: {}", show(&order)),
            );
        }
    }
    // A `Known` order was read off the attributes and the moves did not refute it.
    if vprog.output_order == VaryingOrder::Known {
        return Ok(vprog.output_varyings.clone());
    }
    // EVERYTHING BELOW IS A LAYOUT THE CONVENTION PLACED.
    if let Some(why) = forwarding_contradicts(&vprog.output_varyings, &claims) {
        // IT NOW ACTS, FROM THE VERTEX ALONE - see `layout_from_forwarding_claims`. The
        // history below is why it took three attempts, and every objection in it still stands
        // against the reading it refused; none of them applies to this one, which never consults
        // the fragment and never changes a usage's width.
        //
        // 2026-08-19b resolved a contradiction by switching that pair to
        // `fragment_declared_order`. It made that billboard paint its banner, and
        // it is still backed out, because a rule that gives ONE vertex program two different
        // lane orders depending on its pairing is not a reading of anything. (The lurid green
        // sky first blamed on this change was MEASURED not to be it - that title's world
        // frame is byte-identical with this resolution backed out - but the two structural
        // faults below stand on their own and the resolution goes anyway.)
        //
        // Two things are wrong with resolving it that way, and both are structural:
        //
        // 1. **It makes a vertex program's LANE ORDER depend on which fragment it is paired
        //    with.** The order is a property of the vertex program alone - it is baked into the
        //    code that writes those lanes - so a rule that gives one program two orders is not a
        //    reading of anything. MEASURED: of five vertex programs of one title with IDENTICAL
        //    contradiction evidence, two switched and three did not, decided by nothing but
        //    which fragments they happened to be paired with.
        // 2. **A claim's WIDTH is the container's declared component count, not the bound one.**
        //    `In.UV1` declares 4 components and the guest binds it `F16x2`, so PA[6] and PA[7]
        //    carry the (0,1) missing-component fill and no data - yet the claim spans four lanes
        //    and matches a four-lane run it has no business matching. The linker cannot see the
        //    bound layout; that is runtime state.
        //
        // So the witness stays, because what it FINDS is real and is the only statement about
        // lane order that is not itself a convention, and the convention stands until a reading
        // exists that resolves it from the VERTEX alone. Do not reconnect this to the fragment.
        //
        // Reaching HERE means the resolver above already declined: the contradiction is real but
        // no walk of the declared widths puts the forwarded attribute's usage at the lane it
        // fills, so there is nothing to act on and the convention stands.
        report_forwarding_contradiction(
            vprog.hash,
            &why,
            "the convention stands - no permutation puts the forwarded attribute's usage at \
             the lane it fills, so this pair's varyings may be routed wrongly",
        );
    }
    // A program whose order the container could read is planned directly against it - this
    // is every program that links today, and its behaviour is untouched.
    if vprog.output_order != VaryingOrder::Ambiguous {
        return Ok(vprog.output_varyings.clone());
    }
    // ASK THE VERTEX PROGRAM'S OWN CODE before refusing. `Ambiguous` means "the
    // convention placed a COLOR1 and no attribute confirms it" - which is a statement about
    // the CONTAINERS, and the containers are not the only witness. If the code's writes
    // agree with the convention's layout, the layout is read rather than assumed.
    if convention_agrees_with_the_code(&vprog.output_varyings, vshader) {
        return Ok(vprog.output_varyings.clone());
    }
    resolve_ambiguous_order(vprog, fprog, fshader, colour_masked_off)
}

/// [`plan_interface`] against an EXPLICIT vertex lane layout, so the permutation search can
/// try one without mutating the program.
pub(super) fn plan_interface_with(
    fprog: &Program,
    fshader: &Shader,
    vout: &[OutputVarying],
    // See [`LinkOptions::colour_output_masked_off`]. It reaches only the passthrough
    // treatment below, and it has to be threaded through the permutation search as well: a
    // candidate order must be judged under the same rule the winner will be linked under, or
    // the search answers a different question than the link does.
    colour_masked_off: bool,
) -> Result<Interface, LinkError> {
    let (mut inputs, untouched) = pa_read_before_write(fshader);
    let primary_regs = fprog.primary_reg_count as u32;

    // A PASSTHROUGH fragment program - one whose instruction stream writes NEITHER colour
    // register (very often a single `Nop`) - does not compute a colour. Its result is whatever
    // the PDS left in the primary-attribute registers before it ran: the iterated varyings and
    // any prefetched sample. That is not an inference from provenance, it is what the container
    // says out loud - such a program still declares its interpolants and a non-zero
    // `primary_reg_count`, which would be meaningless for a shader that reads nothing.
    //
    // Reading the body's own reads here (which are none) routed NO varyings and returned the
    // zero-initialised register file, so every such draw painted transparent black. On one title
    // that is the engine's 2D primitive-render path: it draws a fullscreen triangle with
    // `SCE_GXM_DEPTH_FUNC_ALWAYS` and depth WRITE, and a black one over the finished world is
    // the whole frame.
    //
    // So treat the whole primary-attribute allocation as read. Anything the interpolants then
    // fail to cover is a hard error below, not a silent zero.
    // A PROGRAM THAT DECLARES NO INTERPOLANTS AT ALL IS NOT A PASSTHROUGH, AND THAT IS A
    // STATEMENT THE SHADER MAKES BY ITSELF.
    //
    // The passthrough reading rests on the PDS having LOADED something into the primary
    // attribute registers before the program ran - "its result is whatever the PDS left". What
    // the PDS loads is precisely this program's DECLARED INTERPOLANTS. A program that declares
    // none has nothing loaded, so those registers are undefined ON THE HARDWARE TOO, and
    // demanding that every one of them be fed asks for a value that does not exist.
    //
    // MEASURED: a football title's `frag_90c054e0` is `Nop`, a `Test` on two constants, a
    // predicated `Kill`, `Nop`, `Nop` - an interpolant count of 0 that is TRUE, and no write to
    // any colour register. It was refused as "reads PA register 0 before writing it" and its
    // draws were DROPPED (168 fallback draws in one browser run of the scripted kickoff). A real
    // passthrough is the opposite shape: a racing title's flat vertex-coloured polygon is a
    // single `Nop` that DECLARES a Color0, and that declaration is exactly what makes its
    // register file meaningful. So the two are distinguishable after all.
    //
    // A FAILED DECODE IS NOT AN EMPTY DECLARATION. An interpolant list that is empty
    // because the varyings block did not PARSE must keep the old, conservative treatment -
    // otherwise a decode gap would quietly start emitting zero-initialised colour, which is the
    // silent-approximation failure this whole path exists to avoid. `varyings_error` separates
    // the two, and it is the same field `PaReadUnfed` carries for the same reason.
    let declares_no_interpolants = fprog.interpolants.is_empty() && fprog.varyings_error.is_none();
    // ...and a draw whose colour is MASKED OFF is not a passthrough either, whatever the
    // shader looks like - see [`LinkOptions::colour_output_masked_off`]. That one cannot be
    // read from the shader: it is the guest's own per-draw blend state.
    let passthrough = is_passthrough(fshader, &inputs) && !colour_masked_off && !declares_no_interpolants;
    if passthrough {
        inputs.resize(inputs.len().max(primary_regs as usize), false);
        inputs[..primary_regs as usize].fill(true);
    }

    // A read of a register the container does not allocate at all means the interpolant spans
    // or the operand decode are wrong - never route varyings on that.
    if let Some(reg) = (primary_regs..inputs.len() as u32).find(|&r| inputs[r as usize]) {
        return Err(LinkError::PaReadBeyondAllocation { register: reg, primary_regs });
    }
    let reads = |range: core::ops::Range<u32>| {
        range.into_iter().any(|r| inputs.get(r as usize).copied().unwrap_or(false))
    };
    // The POSITION a fragment can declare as an interpolant is the rasteriser's WINDOW
    // coordinate, not an interpolated copy of the vertex's clip position: pixels in x and y,
    // the value written to the depth buffer in z, and `1/w` in w. That is Cg's `WPOS`, and
    // Sony's shader front end for this hardware is Cg - but it is not assumed from provenance,
    // it is MEASURED on the corpus (`fragment_position_interpolant_usage`):
    //
    //   `frag_8151b0bc` computes `kDepthBias + Position.z` and writes the result as the
    //   FRAGMENT DEPTH (`0xF8 DEPTHF`). A depth write only type-checks against a value already
    //   in depth-buffer space, which the raw clip `z` is not - it still needs its `w` divide.
    //
    // The previous reading (route lanes 0..3 as an ordinary varying) differs from this one by
    // a perspective divide and a viewport scale, so it silently changed the arithmetic of
    // every shader that reprojects - soft particles, screen-space fades, depth fog.
    //
    // It is never a prefetch coordinate source (those are named by TEXCOORD index), so it only
    // has to be handled where an interpolant's own data registers are read.
    let vertex_output =
        |usage| vout.iter().find(|v| v.usage == usage).ok_or(LinkError::UnfedVarying { usage });

    let mut iface = Interface {
        components: Vec::new(),
        prefetches: Vec::new(),
        defaults: Vec::new(),
        window_position: None,
    };
    let mut fed = vec![false; inputs.len()];
    for it in &fprog.interpolants {
        let data_base = it.pa_base as u32;
        if it.usage == VaryingUsage::Position && reads(data_base..data_base + it.register_count as u32)
        {
            // Full precision, one register per component. A declaration of FEWER than four is
            // the coordinate's PREFIX - the rule a texcoord follows (see below): the iterator
            // fills what the fragment asked for. MEASURED: a fighting title's smoke and dust
            // fragments declare POSITION as TWO F32 registers (window x, y - a screen-space
            // lookup) and refusing them dropped 1-5 particle draws a scene for the whole fight,
            // leaving hard-edged white blobs. A HALF-precision declaration would pack two
            // components per register in a layout no corpus program establishes, so it still
            // refuses.
            if it.half || it.register_count == 0 || it.register_count > 4 {
                return Err(LinkError::VaryingSizeMismatch {
                    usage: it.usage,
                    fragment_registers: it.register_count as u32,
                    vertex_components: 4,
                    half: it.half,
                });
            }
            iface.window_position = Some((data_base, it.register_count as u32));
            for r in data_base..data_base + it.register_count as u32 {
                fed[r as usize] = true;
            }
        } else if reads(data_base..data_base + it.register_count as u32) {
            // A TEXCOORD THE VERTEX DOES NOT WRITE AT ALL IS THE ZERO-COMPONENT CASE OF THE
            // FILL BELOW: every register gets the iterator's default (0, 0, 0, 1).
            //
            // The fill for registers a vertex output does not reach is established below (a
            // shipping title's draws, correct on the device); a texcoord with NO vertex output is
            // that rule with nothing written. MEASURED need: a fighting title creates
            // a character-cloth fragment reading TEXCOORD5/9 against a vertex program declaring
            // neither - created by the title itself with that pairing - and refusing it dropped
            // the garment from every frame. Colours and fog keep the refusal: no default is
            // established for them. `VITARS_GXP_UNFED_TEXCOORD_DEFAULT=0` is the arm back.
            let vertex = match vertex_output(it.usage) {
                Ok(v) => *v,
                Err(_) if matches!(it.usage, VaryingUsage::TexCoord(_)) && unfed_texcoord_default() => {
                    report_unfed_texcoord_defaulted(it.usage);
                    OutputVarying { usage: it.usage, base_lane: 0, components: 0 }
                }
                Err(e) => return Err(e),
            };
            let n = vertex.components;
            let expected = if it.half { n.div_ceil(2) } else { n };
            let declared = it.register_count as u32;
            // The fragment may ALLOCATE more registers for a varying than the vertex fills. That
            // is only a contradiction if the code READS the surplus: the hardware iterates what
            // the vertex wrote and leaves the rest holding whatever the allocation held, so a
            // shader that reads it is reading undefined data on the console too. One title's fog
            // varying is declared four full-precision registers against a three-component vertex
            // output and never touches the fourth.
            //
            // The OPPOSITE case - the vertex writes more than the fragment declared - used to be
            // a hard failure, on the reasoning that "the surplus would land on the NEXT
            // interpolant's registers". That is true of THIS PLANNER, which copied all `n`
            // components into a smaller span, and it is what the clamp below fixes; it is not a
            // property of the hardware. The fragment reads a PREFIX.
            //
            // The evidence is a real draw plus a count. One title's tutorial pairs a vertex
            // writing four TexCoord(0) components with a fragment declaring ONE half register
            // (two components), and that draw is correct on the device - a shipping title's
            // shaders are. It is not a one-off either: across that title's 47 fragment blobs, 21
            // of 120 half-precision interpolants declare a single register while their texcoords
            // are three or four components wide
            // (`tabulate_interpolant_register_counts_by_precision`). A configuration that common
            // in a shipping title is one the hardware handles, and the only reading under which
            // it works is that the iterator fills what the fragment ASKED for.
            let capacity = if it.half { declared * 2 } else { declared };
            let n_used = n.min(capacity);
            if expected > declared {
                report_varying_read_as_prefix(it.usage, n, capacity);
            }
            // The fragment may allocate MORE registers than the vertex fills. The iterator then
            // supplies the texture-coordinate default for the trailing components - see
            // `Interface::defaults` - so those registers are fed with constants, not left zero
            // and not refused.
            if expected < declared {
                report_unfilled_varying_registers(it.usage, n, declared);
                let total = if it.half { declared * 2 } else { declared };
                let default_of = |c: u32| if c == 3 { 1.0 } else { 0.0 };
                let mut r = data_base + expected;
                while r < data_base + declared {
                    let c0 = if it.half { (r - data_base) * 2 } else { r - data_base };
                    let halves = [default_of(c0), default_of(c0 + 1)];
                    // A half-precision varying whose fill would start MID-register would need the
                    // register to mix an interpolated half with a default one. No corpus program
                    // does that, and inventing the packing would be a guess.
                    if it.half && c0 < n {
                        return Err(LinkError::VaryingSizeMismatch {
                            usage: it.usage,
                            fragment_registers: declared,
                            vertex_components: n,
                            half: it.half,
                        });
                    }
                    let _ = total;
                    iface.defaults.push((r, halves, it.half));
                    if let Some(slot) = fed.get_mut(r as usize) {
                        *slot = true;
                    }
                    r += 1;
                }
            }
            // `n_used`, not `n`: copying the vertex's surplus components would write PAST this
            // varying's declared span and into the next interpolant's registers.
            for c in 0..n_used {
                let register = data_base + if it.half { c / 2 } else { c };
                iface.components.push(VaryingComponent {
                    vertex_lane: vertex.base_lane + c,
                    dest: match it.half {
                        true => ComponentDest::Half { register, slot: c % 2 },
                        false => ComponentDest::Register(register),
                    },
                });
                fed[register as usize] = true;
            }
        }

        // The prefetched sample's packed F16 components sit in the register(s) after the data -
        // one or two, as the descriptor says (see `Interpolant::prefetch_regs`).
        let (Some(pf), Some(pa_base)) = (it.prefetch, it.prefetch_base().map(u32::from)) else {
            continue;
        };
        let prefetch_regs = u32::from(it.prefetch_regs);
        if !reads(pa_base..pa_base + prefetch_regs) {
            continue; // the PDS fetched it, but this shader never looks at the result
        }
        // The unit must be one the program itself declares, or the renderer would bind a
        // texture the shader never asked for.
        let Some(sampler) = fprog.sampler_at(pf.unit as u32) else {
            return Err(LinkError::PrefetchUnitNotDeclared { unit: pf.unit });
        };
        // The coordinate is a plain interpolated texcoord - that is what makes the fetch
        // non-dependent and lets the PDS issue it ahead of the shader. It is often NOT one of
        // this program's own interpolants: a texcoord only the PDS reads costs no PA registers.
        let usage = VaryingUsage::TexCoord(pf.source_texcoord);
        let cube = sampler.sampler_cube;
        // A PROJECTIVE PREFETCH READS THE TEXCOORD'S `w` TOO - see
        // `container::PrefetchLookup::Projective`. Never on a cube sampler: every projective
        // descriptor in every corpus names a flat one, and a projective cube is a shape nothing
        // here has seen.
        // `VITARS_GXP_PREFETCH_PROJECTIVE=0` is the arm back (the plain lookup).
        let projective = !cube
            && pf.lookup == crate::container::PrefetchLookup::Projective
            && projective_prefetch_enabled();
        let coords = if cube { 3 } else { 2 };
        // A COORDINATE THE VERTEX NEVER PRODUCES IS THE DEFAULT, NOT A REFUSAL. See
        // `PlannedPrefetch::coords_unfed` for the corpus closure behind that.
        let source = match vertex_output(usage) {
            Ok(v) => Some(v),
            Err(e) if prefetch_unfed_default() => {
                report_prefetch_coord_unfed(pf.unit, pf.source_texcoord);
                let _ = e;
                None
            }
            Err(e) => return Err(e),
        };
        if let Some(source) = source
            && source.components < coords
        {
            return Err(LinkError::PrefetchCoordTooNarrow {
                unit: pf.unit,
                needed: coords,
                available: source.components,
            });
        }
        let prefetch = iface.prefetches.len();
        let first = iface.components.len();
        // The divisor is the texcoord's FOURTH component. A vertex that writes fewer leaves the
        // iterator's texture-coordinate default there, `w = 1` (see `Interface::defaults`), and
        // dividing by one is the plain lookup - so only a four-component source routes a lane.
        let divisor = projective && source.is_some_and(|v| v.components >= 4);
        if let Some(source) = source {
            for c in 0..coords {
                iface.components.push(VaryingComponent {
                    vertex_lane: source.base_lane + c,
                    dest: ComponentDest::SampleCoord { prefetch, coord: c },
                });
            }
            if divisor {
                iface.components.push(VaryingComponent {
                    vertex_lane: source.base_lane + 3,
                    dest: ComponentDest::SampleCoord { prefetch, coord: 3 },
                });
            }
        }
        let routed = coords as usize + usize::from(divisor);
        iface.prefetches.push(PlannedPrefetch {
            unit: pf.unit,
            pa_base,
            regs: prefetch_regs,
            coords: match source {
                Some(_) => (first..first + routed).collect(),
                None => Vec::new(),
            },
            cube,
            projective: divisor,
            coords_unfed: source.is_none(),
        });
        for r in pa_base..pa_base + prefetch_regs {
            fed[r as usize] = true;
        }
    }

    // Every register the fragment reads with NOTHING of it written must now be fed. One that is
    // not would emit as a read of a zero-initialised register - a silently wrong picture rather
    // than a fallback - so it is a hard error, not a gap to paper over.
    //
    // The strict (`untouched`) half of the analysis is deliberate here: a register the shader
    // itself half-filled and then read another lane of is its own scratch, undefined on the
    // hardware too, and never a varying this linker failed to route.
    if let Some(reg) = (0..untouched.len()).find(|&r| untouched[r] && !fed[r]) {
        return Err(LinkError::PaReadUnfed { register: reg as u32, varyings_error: fprog.varyings_error });
    }
    // A passthrough program's colour IS its primary-attribute allocation, so a register in that
    // allocation that no interpolant feeds is a colour channel we would emit as zero. Fail
    // instead: for these programs the routing is the whole translation.
    if passthrough
        && let Some(reg) = (0..primary_regs).find(|&r| !fed.get(r as usize).copied().unwrap_or(false)) {
            return Err(LinkError::PaReadUnfed { register: reg, varyings_error: fprog.varyings_error });
        }
    Ok(iface)
}

