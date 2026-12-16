use super::*;

/// Print one blob's decoded USSE stream and its parameter table.
///
/// `VITARS_GXP_BLOB=vert_86473960` selects it. This is the reading step a blocked group
/// needs: the decoder refuses one instruction, and what settles what that instruction MEANS
/// is the arithmetic of the instructions around it against the container's own parameter
/// table - which is what this prints, side by side, with no recompile in the way.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS and VITARS_GXP_BLOB"]
fn print_one_blob_disassembly() {
    let Some(dir) = corpus_dir() else { return };
    let want = std::env::var("VITARS_GXP_BLOB").unwrap_or_default();
    for (name, bytes) in blobs(&dir) {
        if !blob_matches(&name, &bytes, &want) {
            continue;
        }
        let Ok(p) = Program::parse(&bytes) else { continue };
        println!("\n===== {name} =====");
        println!(
            "kind {:?}  pa_regs {}  sa_regs {}  temps {}  hash {:016x}",
            p.kind, p.primary_reg_count, p.secondary_reg_count, p.temp_reg_count, p.hash
        );
        println!("-- containers (index, base_sa, size_in_f32) --");
        for c in &p.containers {
            println!("  {c:?}");
        }
        println!("  sa_base_from_container = {}", p.sa_base_from_container);
        // The SA tables, printed BY REGISTER. A register the secondary neither writes nor
        // finds a literal for reads zero in the emitted WGSL, and nothing else in this listing
        // says whether that zero is a table the blob does carry or a genuine gap - which is
        // exactly the question a shader multiplying its colour by an uninitialised lane raises.
        println!("-- literals (sa register = value) --");
        for (r, v) in &p.literals {
            let (lo, hi) = (f16_to_f32(*v as u16), f16_to_f32((*v >> 16) as u16));
            println!("  sa[{r:<3}] = {v:#010x}   f32 {:<14}  f16 pair ({lo}, {hi})", f32::from_bits(*v));
        }
        println!("-- texture control (base sa register, unit) --");
        for (base, unit) in &p.texture_control {
            println!("  sa[{base:<3}] unit {unit}");
        }
        println!("-- parameters --");
        for prm in &p.parameters {
            println!(
                "  {:<28} {:?} {:?} comps {} array {} container {} resource_index {} semantic {}/{}",
                prm.name,
                prm.category,
                prm.ptype,
                prm.component_count,
                prm.array_size,
                prm.container_index,
                prm.resource_index,
                prm.semantic,
                prm.semantic_index
            );
        }
        // The VARYING INTERFACE, both directions. A fragment reads its interpolants out of the
        // PA bank by REGISTER, and which vertex output feeds each register is decided by the
        // usage tables below - a listing without them shows a program multiplying pa[4] with no
        // way to say whether pa[4] is a colour or a texture coordinate.
        println!("-- fragment interpolants (usage, pa_base, regs, span, half, prefetch) --");
        for it in &p.interpolants {
            println!("  {it:?}");
        }
        println!("-- vertex output varyings (usage, base_lane, components) order {:?} --", p.output_order);
        for v in &p.output_varyings {
            println!("  {v:?}");
        }
        if let Some(why) = p.varyings_error {
            println!("  varyings_error: {why}");
        }
        println!("-- raw code words ({} primary, {} secondary) --", p.code.len(), p.secondary_code.len());
        for (i, w) in p.code.iter().enumerate() {
            println!("  code[{i:<4}] {w:#018x}  grp {:#04x}", (w >> 59) & 0x1f);
        }
        // The SECONDARY stream first, because that is where a program that chases a bound
        // buffer's pointer puts its memory loads - and a listing that shows only the primary
        // shows a program with no loads at all.
        let secondary = vitars_shader::usse::decode_secondary_shader(&p);
        println!("-- decoded SECONDARY stream ({} instrs) --", secondary.instrs.len());
        for (i, ins) in secondary.instrs.iter().enumerate() {
            println!(
                "  s#{i:<4} {:#018x} grp {:#04x}  {:?}  dest {:?} mask {:?} srcs {:?}{}",
                ins.raw, ins.group, ins.op, ins.dest, ins.write_mask, ins.srcs,
                match ins.blocked { Some(b) => format!("  BLOCKED: {b}"), None => String::new() }
            );
        }
        let shader = vitars_shader::usse::decode_shader(&p);
        println!("-- decoded stream ({} instrs) --", shader.instrs.len());
        for (i, ins) in shader.instrs.iter().enumerate() {
            println!(
                "  #{i:<4} {:#018x} grp {:#04x}  {:?}  dest {:?} mask {:?} srcs {:?} half {} pred {:?}{}",
                ins.raw,
                ins.group,
                ins.op,
                ins.dest,
                ins.write_mask,
                ins.srcs,
                ins.half_precision,
                ins.pred,
                match ins.blocked {
                    Some(b) => format!("  BLOCKED: {b}"),
                    None => String::new(),
                }
            );
        }
    }
}

/// Which SMLSI slot governs a repeating VPCK's DESTINATION, decided by which assignment keeps
/// every shipped instance inside the register file.
///
/// The source slot is settled (slot 1, by the halves-to-floats closure in `repeat_operands`).
/// The destination's is not, because in every instance the closure was fitted to, slots 0 and 1
/// carry the SAME increment - so those words cannot tell the two apart. A fourth title supplies
/// a VPCK whose slots differ in SIGN (`[-10, -10, +6, +6]`) and whose destination field is 0, so
/// under slot 0 its second iteration writes register -10. That is not a register, and a rule
/// that produces one is wrong somewhere.
///
/// This walks every repeating VPCK in the corpus and, for each candidate destination slot,
/// counts the iterations that leave the file. A slot that never leaves it on any shipped
/// instruction is the one the hardware uses; one that does cannot be.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn vpck_repeat_destination_slot_census() {
    use vitars_shader::usse::decode::{decode_smlsi, is_smlsi, opcode1, SmlsiSlot};
    let Some(dir) = corpus_dir() else { return };
    let f = |w: u64, hi: u32, lo: u32| ((w >> lo) & ((1u64 << (hi - lo + 1)) - 1)) as u32;
    // Per candidate destination slot, how many iterations leave the 0..=255 register file.
    let mut escapes = [0usize; 4];
    let mut rows = 0usize;
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        for code in [&p.code, &p.secondary_code] {
            let mut state = [1i32; 4];
            let mut swizzle = [false; 4];
            for (i, w) in code.iter().enumerate() {
                if is_smlsi(*w) {
                    for (k, s) in decode_smlsi(*w).iter().enumerate() {
                        match s {
                            SmlsiSlot::Increment(n) => {
                                state[k] = i32::from(*n);
                                swizzle[k] = false;
                            }
                            SmlsiSlot::Swizzle(_) => swizzle[k] = true,
                        }
                    }
                    continue;
                }
                if opcode1(*w) != 0x08 {
                    continue;
                }
                let extra = f(*w, 47, 44);
                if extra == 0 {
                    continue;
                }
                let dest_n = f(*w, 27, 21) as i32;
                let src_n = f(*w, 13, 8) as i32;
                rows += 1;
                println!(
                    "  {name}#{i} {w:#018x} extra {extra} dest_n {dest_n} src_n {src_n} \
                     smlsi {state:?} swizzle {swizzle:?}"
                );
                // >>> WHICH CANDIDATE'S SECOND DESTINATION IS ACTUALLY READ.
                //
                // A repeated instruction whose later iterations write registers nothing ever
                // reads is a compiler emitting dead work; a candidate under which those
                // registers ARE read afterwards is the one the program was written against.
                // The IR's decoded destination gives the bank and the iteration-0 index, and
                // the step is in the destination field's own units (stride 1 for this group),
                // so the candidate destination is just `index + slot_step * iteration`.
                {
                    let decoded = vitars_shader::usse::decode::decode(*w);
                    if let Some(d0) = decoded.dest {
                        // Every source register read by a LATER instruction of this stream,
                        // in the same bank. Repeats are not unrolled here - the question is
                        // which registers the program mentions at all.
                        // LIVE, not merely mentioned: a register that is overwritten before it
                        // is read is dead however often the program names it later. The scan
                        // stops at the first instruction that writes the candidate.
                        let live = |idx: u8| -> bool {
                            for later in &code[i + 1..] {
                                let ins = vitars_shader::usse::decode::decode(*later);
                                if ins.srcs.iter().any(|s| s.bank == d0.bank && s.index == idx) {
                                    return true;
                                }
                                if ins.dest.is_some_and(|d| d.bank == d0.bank && d.index == idx) {
                                    return false;
                                }
                            }
                            false
                        };
                        let marks: Vec<String> = (0..4)
                            .map(|slot| {
                                let d = i32::from(d0.index) + state[slot] * extra as i32;
                                match u8::try_from(d) {
                                    Ok(idx) if live(idx) => format!("slot{slot}:{idx} LIVE"),
                                    Ok(idx) => format!("slot{slot}:{idx} -"),
                                    Err(_) => format!("slot{slot}:{d} OUT"),
                                }
                            })
                            .collect();
                        println!("      dest bank {:?} base {} -> {}", d0.bank, d0.index, marks.join("  "));
                    }
                }
                for slot in 0..4 {
                    for it in 1..=extra as i32 {
                        // The destination field is SEVEN bits (stride 1); the source is SIX
                        // (stride 2). Both are counted in their own field's units here.
                        let d = dest_n + state[slot] * it;
                        if !(0..128).contains(&d) {
                            escapes[slot] += 1;
                        }
                    }
                    let s = src_n + state[1] * extra as i32;
                    if !(0..64).contains(&s) {
                        println!("    (source slot 1 escapes: {s})");
                    }
                }
            }
        }
    }
    println!("\n-- {rows} repeating VPCKs; iterations leaving the register file per candidate destination slot --");
    for (slot, n) in escapes.iter().enumerate() {
        println!("  slot {slot}: {n}");
    }
}

/// Every blob whose LINK resolves a guest-memory window must also get one from the
/// draw-time scan, and the other way round.
///
/// These are two different functions with two different jobs - one runs at link time over a
/// decoded shader, the other once per registered program over raw bytes - and the renderer
/// requires them to agree exactly: a pipeline built with N windows drops any draw that arrives
/// with a different number, because feeding a memory load zeroes would paint a wrong picture
/// with nothing to say so. They disagreed, and the disagreement was invisible in every corpus
/// test until a title put its load in the SECONDARY stream: the link found it, the draw-time
/// scan looked only at the primary, and every world draw of that title was dropped.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn the_draw_time_window_scan_agrees_with_the_link() {
    let Some(dir) = corpus_dir() else { return };
    let mut checked = 0usize;
    let mut with_windows = 0usize;
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        if p.kind != vitars_shader::container::ProgramKind::Vertex {
            continue;
        }
        checked += 1;
        let shader = vitars_shader::usse::decode_shader(&p);
        let linked = vitars_shader::module::resolve_mem_windows(&p, &shader)
            .unwrap_or_default();
        let at_draw = vitars_shader::mem_windows_for_vertex_blob(&bytes);
        assert_eq!(
            linked.len(),
            at_draw.len(),
            "{name}: the link resolves {} window(s) and the draw-time scan finds {} - a draw \
             carrying the second number is DROPPED by a pipeline built from the first",
            linked.len(),
            at_draw.len()
        );
        if !linked.is_empty() {
            with_windows += 1;
            assert_eq!(linked, at_draw, "{name}: same count, different windows");
        }
    }
    println!("{checked} vertex blobs, {with_windows} of them with guest-memory windows");
    assert!(checked > 0, "no vertex blobs in the corpus");
}

/// Every vertex blob's guest-memory WINDOWS beside the uniform buffers its parameter table
/// declares, so a window that is too small to hold what the program reads through it is
/// visible without a run.
///
/// The window's byte count is what the emitted `gxp_mem_word` bounds-checks against, and an
/// address past it reads ZERO - silently, in the shader. A title whose world programs read a
/// bone matrix by index will miss most of its reads if the count is short, and the frame comes
/// out empty with nothing anywhere saying why.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn tabulate_memory_windows_against_the_declared_buffers() {
    let Some(dir) = corpus_dir() else { return };
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        if p.kind != vitars_shader::container::ProgramKind::Vertex {
            continue;
        }
        let shader = vitars_shader::usse::decode_shader(&p);
        let windows =
            vitars_shader::module::resolve_mem_windows(&p, &shader).unwrap_or_default();
        if windows.is_empty() {
            continue;
        }
        println!("\n{name}: temp_regs {} default_uniform_regs {}", p.secondary_reg_count, p.default_uniform_regs);
        for c in &p.containers {
            println!("  container {:>2} base_sa {:>3} size_regs {}", c.index, c.base_sa, c.size_regs);
        }
        for prm in &p.parameters {
            if matches!(prm.category, vitars_shader::container::ParamCategory::UniformBuffer) {
                println!(
                    "  UniformBuffer parameter: container {} resource_index {} comps {} array_size {}",
                    prm.container_index, prm.resource_index, prm.component_count, prm.array_size
                );
            }
        }
        for w in &windows {
            println!(
                "  WINDOW buffer_index {} bytes {} base_sa {} base_offset {}",
                w.buffer_index, w.bytes, w.base_sa, w.base_offset
            );
        }
    }
}

/// Every group-0xF8 LIMM in the corpus, with its field breakdown and its neighbourhood.
///
/// LIMM is the last blocked member of the flow group, and it blocks a shipped skinning vertex
/// program, so it stops a real draw. Its published field list cannot be read literally - the
/// reference puts `imm[31:26]` at bits 57:52, which is where `op2` (58:56) and `opcat` (53:52)
/// select the member, and those bits are what identify the instruction AS a LIMM. So the
/// encoding has to come off the words themselves, and this is the inventory that makes that
/// possible: what varies between two LIMMs in one program is the immediate and the destination,
/// and what does not vary is the member selector.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn tabulate_limm_words_and_their_neighbourhood() {
    use vitars_shader::usse::{bits, decode, opcode1};
    let Some(dir) = corpus_dir() else { return };
    let is_limm = |w: u64| {
        opcode1(w) == 0x1f && bits(w, 58, 56) == 0b100 && bits(w, 53, 52) == 0b10
    };
    let mut total = 0usize;
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        for (stream, code) in [("primary", &p.code), ("secondary", &p.secondary_code)] {
            for (i, &w) in code.iter().enumerate() {
                if !is_limm(w) {
                    continue;
                }
                total += 1;
                println!(
                    "\n{name} {stream} #{i}  {w:#018x}\n  \
                     [63:59]={:#07b} op2[58:56]={:#05b} b55={} extra[54]={} opcat[53:52]={:#04b} \
                     [51:48]={:#06b} [47:44]={:#06b} [43:40]={:#06b} [39:36]={:#06b} \
                     [35:32]={:#06b} [31:0]={:#010x}",
                    bits(w, 63, 59),
                    bits(w, 58, 56),
                    bits(w, 55, 55),
                    bits(w, 54, 54),
                    bits(w, 53, 52),
                    bits(w, 51, 48),
                    bits(w, 47, 44),
                    bits(w, 43, 40),
                    bits(w, 39, 36),
                    bits(w, 35, 32),
                    bits(w, 31, 0),
                );
                for j in i.saturating_sub(8)..(i + 10).min(code.len()) {
                    let marker = if j == i { ">>" } else { "  " };
                    let d = decode(code[j]);
                    println!(
                        "  {marker} #{j:<4} {:#018x} grp {:#04x} {:?} dest {:?} mask {:?} srcs {:?}",
                        code[j],
                        opcode1(code[j]),
                        d.op,
                        d.dest.map(|o| (o.bank, o.index)),
                        d.write_mask,
                        d.srcs.iter().map(|o| (o.bank, o.index, o.swizzle)).collect::<Vec<_>>(),
                    );
                }
            }
        }
    }
    println!("\n{total} LIMM word(s) in this corpus");
}

/// For every program that contains a LIMM, the writable-bank registers it READS before
/// anything writes them.
///
/// This is how the LIMM's destination is established without reading its disputed field list:
/// a Temp / Output / Internal register a program reads but never writes has to be written by
/// the one instruction the decoder cannot yet model, because those banks hold nothing on entry
/// (attributes and uniforms arrive in PrimaryAttr / SecondaryAttr, which are therefore excluded
/// here). If exactly one such register appears, the LIMM's destination is not a guess.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn registers_read_before_written_in_programs_carrying_a_limm() {
    use vitars_shader::usse::{bits, decode, opcode1};
    let Some(dir) = corpus_dir() else { return };
    let is_limm =
        |w: u64| opcode1(w) == 0x1f && bits(w, 58, 56) == 0b100 && bits(w, 53, 52) == 0b10;
    // `Bank` is not ordered, and only the three banks that hold nothing on entry matter here.
    let writable = |b: Bank| match b {
        Bank::Temp => Some(0u8),
        Bank::Output => Some(1),
        Bank::Internal => Some(2),
        _ => None,
    };
    let bank_name = |k: u8| ["Temp", "Output", "Internal"][k as usize];
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        if !p.code.iter().chain(p.secondary_code.iter()).any(|&w| is_limm(w)) {
            continue;
        }
        // The SECONDARY runs first and leaves its results in the register file, so a register it
        // writes is not "unwritten" when the primary reads it.
        let mut written: std::collections::BTreeSet<(u8, u8)> = Default::default();
        let mut first_read: BTreeMap<(u8, u8), String> = BTreeMap::new();
        for (stream, code) in [("secondary", &p.secondary_code), ("primary", &p.code)] {
            for (i, &w) in code.iter().enumerate() {
                let d = decode(w);
                for s in &d.srcs {
                    if let Some(k) = writable(s.bank)
                        && !written.contains(&(k, s.index)) {
                            first_read.entry((k, s.index)).or_insert(format!("{stream} #{i}"));
                        }
                }
                if let Some(dst) = d.dest
                    && let Some(k) = writable(dst.bank) {
                        written.insert((k, dst.index));
                    }
            }
        }
        let limms: Vec<String> = p
            .code
            .iter()
            .enumerate()
            .filter(|&(_, &w)| is_limm(w))
            .map(|(i, &w)| format!("#{i} {w:#018x}"))
            .collect();
        println!("
{name}: LIMMs at {}", limms.join(", "));
        if first_read.is_empty() {
            println!("  no writable-bank register is read before it is written");
        }
        for ((k, idx), at) in &first_read {
            println!("  READ-BEFORE-WRITE  {}[{idx}]  first read at {at}", bank_name(*k));
        }
    }
}

/// Every repeating 16-bit PACK and the group-0x15 IMAD32s that read what it wrote.
///
/// This is the closure that decides the repeating pack's destination MULTIPLIER for a 16-bit
/// destination, and it is a whole-program argument rather than a fit. A skinned mesh converts
/// its four float blend indices to integers with ONE `PackToInt` repeated twice over a
/// two-channel mask, then multiplies each by the bone-matrix stride. So the four IMAD32s that
/// follow must between them name FOUR DISTINCT index values - a mesh does not blend one bone
/// against itself - and the pack must have put four distinct values where they look.
///
/// The two readings differ exactly here:
///   * ONE VALUE PER REGISTER, multiplier 2: iteration k writes `dest+2k` and `dest+2k+1`.
///   * TWO VALUES PER REGISTER (packed halves), multiplier 1: iteration k writes the two
///     HALVES of `dest+k`, and `src0_high` (bit 56) is what picks one back out.
/// `src0_high` is the discriminator: a corpus where the consumers never set it cannot tell the
/// readings apart, and one where they do can only be explained by the packed form.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn repeating_16bit_packs_and_the_imads_that_read_them() {
    use vitars_shader::usse::{bits, decode, opcode1, repeat_extra_iterations};
    let Some(dir) = corpus_dir() else { return };
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        for (stream, code) in [("primary", &p.code), ("secondary", &p.secondary_code)] {
            // A repeating group-0x08 pack whose DESTINATION format is one of the 16-bit ones
            // (3 = U16, 4 = S16, 5 = F16).
            let packs: Vec<usize> = code
                .iter()
                .enumerate()
                .filter(|&(_, &w)| {
                    opcode1(w) == 0x08
                        && !matches!(repeat_extra_iterations(w), Some(0) | None)
                        && matches!(bits(w, 40, 38), 3..=5)
                })
                .map(|(i, _)| i)
                .collect();
            if packs.is_empty() {
                continue;
            }
            for i in packs {
                let w = code[i];
                let d = decode(w);
                let extra = repeat_extra_iterations(w).unwrap_or(0);
                let lanes = d.write_mask.iter().filter(|m| **m).count();
                let base = d.dest.map_or(255u8, |o| o.index);
                println!(
                    "\n{name} {stream} #{i} {w:#018x}: PACK dest_fmt {} dest {:?}[{base}] \
                     mask {lanes} lane(s), runs {} time(s)\n  \
                     one-per-register (x2) writes {:?}\n  packed halves (x1) writes {:?}",
                    bits(w, 40, 38),
                    d.dest.map(|o| o.bank),
                    extra + 1,
                    (0..=extra)
                        .flat_map(|k| (0..lanes as u32).map(move |l| base as u32 + 2 * k + l))
                        .collect::<Vec<_>>(),
                    (0..=extra)
                        .flat_map(|k| (0..lanes as u32)
                            .map(move |l| format!("{}.{}", base as u32 + k, if l == 0 { "lo" } else { "hi" })))
                        .collect::<Vec<_>>(),
                );
                // Every IMAD32 in the same stream, with the source register and half it names.
                for (j, &iw) in code.iter().enumerate() {
                    if opcode1(iw) != 0x15 {
                        continue;
                    }
                    println!(
                        "    #{j:<4} IMAD32 src0 = {}[{}] half {} (bit56={}), src1 {:?}, dest {:?}",
                        if bits(iw, 34, 34) == 0 { "Temp" } else { "PrimaryAttr" },
                        bits(iw, 20, 14),
                        if bits(iw, 56, 56) == 1 { "HIGH" } else { "low" },
                        bits(iw, 56, 56),
                        decode(iw).srcs.get(1).map(|o| (o.bank, o.index)),
                        decode(iw).dest.map(|o| (o.bank, o.index)),
                    );
                }
            }
        }
    }
}

/// Every group-0x15 IMAD32 in the corpus, and whether its `src0` register is one a 16-bit
/// PACK wrote. `src0_high` (bit 56) only means "the high half of a packed pair" if src0 is
/// always such a pair; a program whose src0 is a full 32-bit value would refute that.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn imad32_sources_against_the_packs_that_feed_them() {
    use vitars_shader::usse::{bits, opcode1};
    let Some(dir) = corpus_dir() else { return };
    let (mut total, mut fed, mut high) = (0usize, 0usize, 0usize);
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        for code in [&p.code, &p.secondary_code] {
            // Registers a 16-bit pack writes, under the PACKED-HALVES reading: one register
            // per iteration starting at the destination.
            let mut packed: std::collections::BTreeSet<(u8, u32)> = Default::default();
            for &w in code.iter() {
                if opcode1(w) != 0x08 || !matches!(bits(w, 40, 38), 3..=5) {
                    continue;
                }
                let d = vitars_shader::usse::decode(w);
                let Some(dst) = d.dest else { continue };
                let iters = vitars_shader::usse::repeat_extra_iterations(w).unwrap_or(0);
                let bank = if matches!(dst.bank, Bank::Temp) { 0u8 } else { 1 };
                for k in 0..=iters {
                    packed.insert((bank, dst.index as u32 + k));
                }
            }
            for &w in code.iter() {
                if opcode1(w) != 0x15 {
                    continue;
                }
                total += 1;
                if bits(w, 56, 56) == 1 {
                    high += 1;
                }
                let bank = if bits(w, 34, 34) == 0 { 0u8 } else { 1 };
                if packed.contains(&(bank, bits(w, 20, 14))) {
                    fed += 1;
                } else {
                    println!(
                        "  {name}: IMAD32 {w:#018x} src0 = {}[{}] half {} is NOT written by any \
                         16-bit pack in its stream",
                        if bank == 0 { "Temp" } else { "PrimaryAttr" },
                        bits(w, 20, 14),
                        bits(w, 56, 56),
                    );
                }
            }
        }
    }
    println!("IMAD32: {total} total, {fed} whose src0 a 16-bit pack wrote, {high} with src0_high set");
}

/// Programs whose parameter table names a PARTICLE input, and the group-0x14 LoadIndex
/// instructions they carry with the addend each decodes.
///
/// A particle vertex program expands one point into a quad by adding four corner offsets, so a
/// wrong offset does not make a small error - it makes a screen-sized quad in the particle's
/// own colour, appearing and vanishing with the particle. That is the shape of the stray solid
/// polygons, so this lists the programs that could produce one and the field that decides it.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn particle_programs_and_their_load_index_addends() {
    use vitars_shader::usse::{bits, decode, opcode1};
    let Some(dir) = corpus_dir() else { return };
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        let names: Vec<String> = p.parameters.iter().map(|q| q.name.clone()).collect();
        let particle = names.iter().any(|n| {
            let l = n.to_ascii_lowercase();
            l.contains("subuv") || l.contains("particle") || l.contains("corner")
                || l.contains("sprite")
        });
        let idx: Vec<String> = p
            .code
            .iter()
            .chain(p.secondary_code.iter())
            .enumerate()
            .filter(|&(_, &w)| matches!(decode(w).op, Op::LoadIndex { .. }) || opcode1(w) == 0x02)
            .map(|(i, &w)| format!("#{i} {:?} raw={w:#018x} [6:0]={}", decode(w).op, bits(w, 6, 0)))
            .collect();
        if !particle {
            continue;
        }
        println!("\n{name}  <-- PARTICLE parameters");
        println!("  params: {}", names.join(", "));
        for l in idx {
            println!("    {l}");
        }
    }
}

/// How many of a corpus's FRAGMENT programs still read the destination colour under each
/// lowering setting - which is exactly how many render-pass SPLITS a frame drawing each of
/// them once would pay.
///
/// A split ends the pass, copies the whole attachment and begins a new one with `LoadOp::Load`,
/// so on a tiling GPU it is a full store-and-reload of the framebuffer's tiles. The phone
/// measured 54 of them in a single frame. Every program the lowering recognises is one split
/// that never happens, so the question "what would turning the third shape on buy" has an exact
/// offline answer, and this is it.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn fragment_programs_that_still_read_the_destination_under_each_lowering() {
    use vitars_shader::module;
    let Some(dir) = corpus_dir() else { return };
    let all = blobs(&dir);
    let mut rows: Vec<(String, bool, bool, bool)> = Vec::new();
    for (name, bytes) in &all {
        let Ok(p) = Program::parse(bytes) else { continue };
        if p.kind != ProgramKind::Fragment {
            continue;
        }
        let reads = |forms: u32| {
            module::set_dest_blend_lowering(forms);
            vitars_shader::fragment_reads_dest_color(bytes)
        };
        let off = reads(0);
        let default = reads(module::FORM_DEFAULT);
        let all_forms = reads(module::FORM_ALL);
        if off {
            rows.push((name.clone(), off, default, all_forms));
        }
    }
    module::set_dest_blend_lowering(module::FORM_DEFAULT);
    let n_off = rows.len();
    let n_default = rows.iter().filter(|r| r.2).count();
    let n_all = rows.iter().filter(|r| r.3).count();
    println!(
        "\nfragment programs READING THE DESTINATION (each one a render-pass split per draw):\n  \
         lowering OFF      {n_off}\n  lowering DEFAULT  {n_default} (lerp + modulate)\n  \
         lowering ALL      {n_all} (+ additive)"
    );
    for (name, _, d, a) in &rows {
        if *d && !*a {
            println!("  the ADDITIVE shape would lower: {name}");
        }
    }
    for (name, _, d, a) in &rows {
        if *d && *a {
            println!("  still reads the destination under every shape: {name}");
        }
    }
}

/// The renderer's PASS SCAN (`fragment_reads_dest_color`) and the LINK must agree on whether a
/// program reads the destination. The scan decides whether the pass takes a copy of its
/// attachment; the link decides whether the module declares one. Where the link says yes and
/// the scan says no, every draw of that program is refused with "the pipeline declares a
/// DESTINATION texture and this pass has none".
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn the_pass_scan_and_the_link_agree_on_destination_readers() {
    use vitars_shader::module;
    let Some(dir) = corpus_dir() else { return };
    let mut disagree = Vec::new();
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        if p.kind != ProgramKind::Fragment {
            continue;
        }
        let Ok(rc) = recompile_fragment(&bytes) else { continue };
        let (scan, link) = (vitars_shader::fragment_reads_dest_color(&bytes), module::declares_dest_color(&rc.shader));
        if scan != link {
            disagree.push(format!("{name} (hash {:016x}): scan {scan}, link {link}", p.hash));
        }
    }
    assert!(disagree.is_empty(), "scan and link disagree:\n  {}", disagree.join("\n  "));
}

/// The fragment body of one blob under each dest-blend lowering setting, so a shape that is
/// about to be turned on can be READ before it is believed.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS and VITARS_GXP_BLOB"]
fn fragment_body_under_each_dest_blend_lowering() {
    use vitars_shader::module;
    let (Some(dir), Ok(want)) = (corpus_dir(), std::env::var("VITARS_GXP_BLOB")) else { return };
    for (name, bytes) in blobs(&dir) {
        if !blob_matches(&name, &bytes, &want) {
            continue;
        }
        for (label, forms) in [("OFF", 0), ("DEFAULT", module::FORM_DEFAULT), ("ALL", module::FORM_ALL)] {
            module::set_dest_blend_lowering(forms);
            match recompile_fragment(&bytes) {
                Ok(r) => println!(
                    "\n=== {name} lowering {label}: reads_dest={} blend={:?}\n{}",
                    vitars_shader::fragment_reads_dest_color(&bytes),
                    r.dest_blend,
                    r.wgsl_body
                ),
                Err(e) => println!("\n=== {name} lowering {label}: recompile failed: {e:?}"),
            }
        }
        module::set_dest_blend_lowering(module::FORM_DEFAULT);
    }
}

/// Whether the LIMM-carrying program's two words can be told apart field by field.
///
/// `0xF8 LIMM` is the last blocked member of the flow group and it stops a shipped skinning
/// pair mid-fight. Its published field list cannot be read literally - the reference puts
/// `imm[31:26]` at bits 57:52, which is where `op2` (58:56) and `opcat` (53:52) select the
/// member - so the encoding has to come off the words. This prints, for every LIMM in the
/// corpus, which bits VARY between them: a field that never varies cannot be separated from a
/// constant, and with only two words most of the layout is exactly that. It is the record of
/// what the evidence can and cannot decide, so the next corpus that carries a third LIMM can
/// be pointed straight at it.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn which_bits_separate_the_limm_words() {
    use vitars_shader::usse::{bits, opcode1};
    let Some(dir) = corpus_dir() else { return };
    let is_limm =
        |w: u64| opcode1(w) == 0x1f && bits(w, 58, 56) == 0b100 && bits(w, 53, 52) == 0b10;
    let mut words: Vec<(String, usize, u64)> = Vec::new();
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        for (i, &w) in p.code.iter().chain(p.secondary_code.iter()).enumerate() {
            if is_limm(w) {
                words.push((name.clone(), i, w));
            }
        }
    }
    println!("\n{} LIMM word(s):", words.len());
    for (n, i, w) in &words {
        println!("  {n} #{i} {w:#018x}");
    }
    if words.len() < 2 {
        println!("  fewer than two - nothing can be separated");
        return;
    }
    let (mut varies, mut fixed) = (Vec::new(), Vec::new());
    for b in (0..64).rev() {
        let v: Vec<u32> = words.iter().map(|(_, _, w)| bits(*w, b, b)).collect();
        if v.windows(2).any(|p| p[0] != p[1]) { varies.push(b) } else { fixed.push((b, v[0])) }
    }
    println!("\n  bits that VARY (the only ones any field can be read from): {varies:?}");
    println!(
        "  bits that are FIXED across every LIMM (a field here is indistinguishable from a \
         constant): {}",
        fixed.iter().map(|(b, v)| format!("{b}={v}")).collect::<Vec<_>>().join(" ")
    );
}

/// Programs whose parameters name a VELOCITY or MOTION-BLUR input.
///
/// A velocity pass writes a 2D motion vector into a render target AS COLOUR, so if one of its
/// draws reaches the display target the frame gets a smooth two-channel gradient over the
/// moving geometry - flat green with blue running across it, in polygon-shaped patches. That is
/// exactly the shape of this title's stray coloured masses, so this is the list of programs
/// that could produce one.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn programs_that_compute_a_velocity() {
    let Some(dir) = corpus_dir() else { return };
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        let names: Vec<String> = p.parameters.iter().map(|q| q.name.clone()).collect();
        if !names.iter().any(|n| {
            let l = n.to_ascii_lowercase();
            l.contains("velocity") || l.contains("blur") || l.contains("previous") || l.contains("motion")
        }) {
            continue;
        }
        println!("{name} ({:?}): {}", p.kind, names.join(", "));
    }
}

/// Which of this session's decoder changes can reach each corpus at all: programs carrying a
/// 16-bit PACK (whose destination is now half-granular), a group-0x15 IMAD32 (whose `src0` is
/// now a half), and an INDEXED read of the SA bank (which now pulls in every container
/// literal). A corpus with none of them cannot have moved, so a picture that did move names
/// the change that moved it.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn which_programs_this_sessions_changes_can_reach() {
    use vitars_shader::usse::{bits, decode, opcode1};
    let Some(dir) = corpus_dir() else { return };
    let (mut pack16, mut imad, mut indexed, mut total) = (0, 0, 0, 0);
    let mut indexed_names = Vec::new();
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        total += 1;
        let words: Vec<u64> = p.code.iter().chain(p.secondary_code.iter()).copied().collect();
        if words.iter().any(|&w| opcode1(w) == 0x08 && matches!(bits(w, 40, 38), 3 | 4)) {
            pack16 += 1;
        }
        if words.iter().any(|&w| opcode1(w) == 0x15) {
            imad += 1;
        }
        if words.iter().any(|&w| {
            decode(w).srcs.iter().any(|s| {
                s.bank == Bank::Indexed
                    && vitars_shader::ir::indexed_sub_bank(s.index) == Bank::SecondaryAttr
            })
        }) {
            indexed += 1;
            indexed_names.push(format!("{name} ({} literals)", p.literals.len()));
        }
    }
    println!(
        "\nof {total} blobs: {pack16} carry a 16-bit PACK, {imad} an IMAD32, {indexed} an \
         INDEXED SA read"
    );
    for n in &indexed_names {
        println!("  indexed SA read: {n}");
    }
}

/// What [`vitars_shader::attrflow`] decides for every attribute of every pair that links,
/// so the per-lane fill can be read off a corpus instead of a device.
///
/// One line per attribute whose analysis says ZERO for any lane, plus a census, because the
/// interesting answer is the CHANGE from the renderer's standing 1.0 - an attribute the walk
/// leaves at identity is the old behaviour and says nothing new.
///
/// `VITARS_GXP_ATTR_ALL=1` prints every attribute instead, which is what to use when the
/// question is "why is THIS one still 1.0".
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn tabulate_surplus_attribute_fills() {
    use vitars_shader::attrflow::Fill;
    let Some(dir) = corpus_dir() else {
        eprintln!("VITARS_GXP_CORPUS not set - nothing to analyse");
        return;
    };
    let all = blobs(&dir);
    let verts: Vec<_> = all
        .iter()
        .filter(|(_, b)| Program::parse(b).map(|p| p.kind == ProgramKind::Vertex).unwrap_or(false))
        .collect();
    let frags: Vec<_> = all
        .iter()
        .filter(|(_, b)| Program::parse(b).map(|p| p.kind == ProgramKind::Fragment).unwrap_or(false))
        .collect();
    let show_all = std::env::var_os("VITARS_GXP_ATTR_ALL").is_some();

    let (mut pairs, mut attrs, mut zeroed) = (0usize, 0usize, 0usize);
    for (vname, vbytes) in &verts {
        for (fname, fbytes) in &frags {
            let Ok(linked) = link_programs(vbytes, fbytes) else { continue };
            pairs += 1;
            for a in &linked.vertex_bindings.attributes {
                attrs += 1;
                let any_zero = a.surplus_fill.contains(&Fill::Zero);
                if any_zero {
                    zeroed += 1;
                }
                if !any_zero && !show_all {
                    continue;
                }
                let lanes: Vec<String> = (0..4)
                    .map(|c| format!("{}={}", ["x", "y", "z", "w"][c], a.surplus_fill[c].value()))
                    .collect();
                println!(
                    "{vname} + {fname}: @location {} {} ({} declared components, base lane {}) -> {}",
                    a.location,
                    a.name,
                    a.components,
                    a.base_lane,
                    lanes.join(" ")
                );
            }
        }
    }
    println!("\n{pairs} linked pairs, {attrs} attributes, {zeroed} with at least one ZERO lane");
}

/// The complete LINKED WGSL for one pair, selected by `VITARS_GXP_VERT` + `VITARS_GXP_FRAG`
/// (file stems or content hashes, the same selector `print_one_blob` takes).
///
/// The live renderer can write this with `VITARS_GXP_WGSL_DIR`, but that costs a replay to the
/// frame that binds the pair - minutes for a pair only a menu screen reaches. Two blob names and
/// a second is the same answer.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn print_linked_pair_wgsl() {
    let Some(dir) = corpus_dir() else { return };
    let (want_v, want_f) = (
        std::env::var("VITARS_GXP_VERT").unwrap_or_default(),
        std::env::var("VITARS_GXP_FRAG").unwrap_or_default(),
    );
    if want_v.is_empty() || want_f.is_empty() {
        eprintln!("set VITARS_GXP_VERT and VITARS_GXP_FRAG");
        return;
    }
    let all = blobs(&dir);
    let find = |want: &str| {
        all.iter().find(|(n, b)| blob_matches(n, b, want.trim())).map(|(n, b)| (n.clone(), b.clone()))
    };
    let (Some((vn, vb)), Some((fnm, fb))) = (find(&want_v), find(&want_f)) else {
        eprintln!("one of the two blobs is not in this corpus");
        return;
    };
    println!("===== {vn} + {fnm} =====");
    if let Ok(vp) = Program::parse(&vb) {
        println!("// vertex output order {:?}", vp.output_order);
        // WHICH OUTPUT LANES THE CODE ACTUALLY WRITES. The declared layout says where each
        // varying SITS; only this says which of those lanes carry a value at all, and a
        // fragment read that lands on a lane outside this set shades from whatever the
        // previous draw left. Printing them side by side is what makes a layout question
        // decidable by looking rather than by reasoning.
        let vsh = vitars_shader::usse::decode_shader(&vp);
        let mut w = [false; 64];
        for i in &vsh.instrs {
            let Some(d) = i.dest.as_ref() else { continue };
            if format!("{:?}", d.bank) != "Output" {
                continue;
            }
            for c in 0..4 {
                if i.write_mask[c] && (d.index as usize + c) < w.len() {
                    w[d.index as usize + c] = true;
                }
            }
        }
        let written: Vec<String> = (0..40).map(|l| if w[l] { "#".into() } else { ".".to_string() }).collect();
        println!("//   vertex WRITES lanes 0..40: {}", written.join(""));
        for v in &vp.output_varyings {
            println!("//   vertex output {:?} lanes {}..{}", v.usage, v.base_lane, v.base_lane + v.components);
        }
    }
    if let Ok(fp) = Program::parse(&fb) {
        for it in &fp.interpolants {
            println!("//   fragment interpolant {:?}", it);
        }
    }
    match link_programs(&vb, &fb) {
        Ok(l) => {
            for a in &l.vertex_bindings.attributes {
                println!(
                    "// attribute @location {} {} components {} base lane {} fill {:?}",
                    a.location, a.name, a.components, a.base_lane, a.surplus_fill
                );
            }
            println!("// dest_blend {:?}  reads_dest_color {}", l.dest_blend, l.reads_dest_color);
            println!("{}", l.wgsl);
        }
        Err(e) => println!("LINK FAILED: {e:?}"),
    }
}

/// Which VERTEX programs the forwarding resolver's lane RESERVATION moves, and where to.
///
/// The reservation (`layout_from_forwarding_claims`, and its `VITARS_GXP_VARYING_RESOLVE=
/// noreserve` arm) changes which varying sits in which lane, so it can change any title's
/// picture. This names the programs it can reach BEFORE a render run does, which is what turns
/// "check every title" into "check the titles that have one".
///
/// Run it twice, once per arm, and diff: a corpus whose output is identical under both cannot
/// have regressed, whatever its frames look like.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn tabulate_resolved_varying_layouts() {
    let Some(dir) = corpus_dir() else { return };
    let all = blobs(&dir);
    let frags: Vec<_> = all
        .iter()
        .filter(|(_, b)| Program::parse(b).map(|p| p.kind == ProgramKind::Fragment).unwrap_or(false))
        .collect();
    let mut lines: BTreeMap<String, String> = BTreeMap::new();
    for (vn, vb) in &all {
        let Ok(vp) = Program::parse(vb) else { continue };
        if vp.kind != ProgramKind::Vertex {
            continue;
        }
        // A layout is a property of the vertex program, but only a LINK exposes it - so pair it
        // with the first fragment it links against and read the vertex side.
        // The pairing must be one that actually WIRES varyings: a fragment that declares none
        // renders the layout invisible, and picking the first link that happens to be one of
        // those reports "nothing changed" for a program whose layout moved.
        let Some(l) = frags.iter().filter_map(|(_, fb)| link_programs(vb, fb).ok()).find(|l| {
            l.wgsl.lines().any(|s| s.trim_start().starts_with("out.v"))
        }) else {
            continue;
        };
        let declared: Vec<String> = vp
            .output_varyings
            .iter()
            .map(|v| format!("{:?}@{}x{}", v.usage, v.base_lane, v.components))
            .collect();
        // The linked module's own varying wiring is the layout that was actually used.
        let used: Vec<&str> = l
            .wgsl
            .lines()
            .filter(|s| s.trim_start().starts_with("out.v"))
            .map(|s| s.trim())
            .collect();
        lines.insert(
            vn.clone(),
            format!("{vn}  declared [{}]  wired {:?}", declared.join(" "), used),
        );
    }
    for l in lines.values() {
        println!("{l}");
    }
    println!("{} vertex programs", lines.len());
}

/// Every 0xE8 memory LOAD that carries a register offset, with the instruction that computed
/// that offset and - when its addend is a container LITERAL - the literal's value.
///
/// # The question this exists to answer
/// A load's address is `pointer + immediate + register offset`, and one title's particle
/// programs put a literal `0x00010000` into the register offset, which is 64 KB past a 512-byte
/// window (see `wgsl::emit_mem_load`). Whether that operand can be narrowed to 16 bits is a
/// question about EVERY program that has one, not about the one that misbehaves: this lists the
/// whole population so a candidate rule can be checked against it before a run rather than
/// after.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn mem_load_register_offsets_and_what_computes_them() {
    use vitars_shader::ir::Op;
    let Some(dir) = corpus_dir() else { return };
    let mut seen: BTreeMap<String, String> = BTreeMap::new();
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        for (stream, sh) in [
            ("primary", vitars_shader::usse::decode_shader(&p)),
            ("secondary", vitars_shader::usse::decode_secondary_shader(&p)),
        ] {
            for (i, ins) in sh.instrs.iter().enumerate() {
                let Op::MemLoad { elements, offset_bytes } = ins.op else { continue };
                let Some(base) = ins.srcs.first() else { continue };
                let offs: Vec<&vitars_shader::ir::Operand> = ins.srcs.iter().skip(1).collect();
                if offs.is_empty() {
                    continue;
                }
                for o in offs {
                    // What last wrote the offset register before this load, and - if it is an
                    // IMAD - what its addend actually holds.
                    let mut how = "(not written in this stream)".to_string();
                    for prev in sh.instrs[..i].iter().rev() {
                        let Some(d) = prev.dest else { continue };
                        if d.bank != o.bank || d.index != o.index {
                            continue;
                        }
                        how = format!("{:?}", prev.op);
                        if let Op::IntMad { .. } = prev.op
                            && let Some(s2) = prev.srcs.get(2)
                        {
                            let lit = p
                                .literals
                                .iter()
                                .find(|(r, _)| {
                                    s2.bank == vitars_shader::ir::Bank::SecondaryAttr
                                        && *r == u32::from(s2.index)
                                })
                                .map(|(_, v)| format!("{v:#010x}"))
                                .unwrap_or_else(|| "NOT a literal (driver-written)".into());
                            how = format!(
                                "{how} addend {:?}[{}] = {lit}",
                                s2.bank, s2.index as u32
                            );
                        }
                        break;
                    }
                    seen.insert(
                        format!("{how} | base {:?}[{}] +{offset_bytes} x{elements}", base.bank, base.index as u32),
                        format!("{name} {stream}#{i}: offset {:?}[{}] <- {how}", o.bank, o.index as u32),
                    );
                }
            }
        }
    }
    println!("\n-- {} distinct (offset producer, load shape) --", seen.len());
    for (k, v) in &seen {
        println!("  {v}\n      shape: {k}");
    }
}

/// Census: for every fragment blob that SOURCES the output bank, say whether that read can
/// see the DESTINATION at all - i.e. whether the program had already written the register.
///
/// `reads_output_bank` is deliberately conservative: any Output source anywhere counts, and a
/// program that uses `o[n]` as scratch after writing it therefore asks the renderer for a
/// full-attachment copy and a render-pass SPLIT it does not need. MEASURED on the phone, one
/// title's menu: `54.47 DESTINATION-COLOUR pass splits (108.51 MB copied)` over 56 draws.
/// This prints the split of genuine reads from scratch reads so the refinement is decided on
/// counts rather than on a guess.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn tabulate_output_bank_reads_before_and_after_a_write() {
    let Some(dir) = corpus_dir() else {
        eprintln!("VITARS_GXP_CORPUS not set - nothing to analyse");
        return;
    };
    let (mut frags, mut readers, mut genuine, mut scratch) = (0usize, 0usize, 0usize, 0usize);
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        if p.kind != ProgramKind::Fragment {
            continue;
        }
        frags += 1;
        let sh = vitars_shader::usse::decode_shader(&p);
        if !vitars_shader::module::reads_output_bank(&sh) {
            continue;
        }
        readers += 1;
        // Straight-line write-before-read, per register. A branch anywhere makes the order
        // unprovable from the instruction index, so such a program stays a genuine reader.
        let branches = sh.instrs.iter().any(|i| matches!(i.op, Op::Branch { .. }));
        let mut written: [bool; 256] = [false; 256];
        let mut first_unwritten: Option<(usize, u8)> = None;
        for (i, instr) in sh.instrs.iter().enumerate() {
            for s in &instr.srcs {
                if s.bank == Bank::Output && !written[s.index as usize] && first_unwritten.is_none()
                {
                    first_unwritten = Some((i, s.index));
                }
            }
            if let Some(d) = instr.dest
                && d.bank == Bank::Output
                && instr.write_mask.iter().all(|m| *m)
                && instr.pred == vitars_shader::ir::Predicate::Always
            {
                written[d.index as usize] = true;
            }
        }
        // What the RECOMPILE path actually does with it: `lower_dest_blend` rewrites the
        // recognised blend shapes into pipeline state, and only what is left pays a split.
        let lowered = vitars_shader::recompile_fragment(&bytes)
            .ok()
            .map(|r| r.dest_blend);
        let tag = match lowered {
            Some(Some(b)) => format!("LOWERED {b:?}"),
            Some(None) => "SPLIT (not lowered)".to_string(),
            None => "recompile FAILED".to_string(),
        };
        println!("           {name}: {tag}");
        match (branches, first_unwritten) {
            (false, None) => {
                scratch += 1;
                println!("  SCRATCH  {name} ({} instrs) - every Output source follows a full write", sh.instrs.len());
            }
            (b, fu) => {
                genuine += 1;
                println!(
                    "  DEST     {name} ({} instrs) branches={b} first unwritten read: {:?}",
                    sh.instrs.len(),
                    fu
                );
            }
        }
    }
    println!(
        "\n{frags} fragment blobs, {readers} source the output bank: {genuine} genuine destination reads, {scratch} scratch-only"
    );
}

/// The INDEX REGISTER counts REGISTER PAIRS, proved from the one program whose indexed table
/// is closed - see `wgsl::emit_load_index`.
///
/// A fighting title's particle-streak vertex program (`vert_869002f0`) holds EIGHT one-hot
/// `vec4` literals: the corner selection table of a quad. Two `LoadIndex` instructions (addends
/// 21 and 30) feed two indexed dot products against the SubUV extents `(umin, umax, vmin,
/// vmax)`, with a corner index shifted left by one in between.
///
/// Under the single-register reading the table is never touched: the reads land at SA 35..45,
/// which is the TAIL of the default uniform container followed by the DATA container's
/// uniform-buffer POINTERS. A pointer used as a texture-coordinate weight is a coordinate in
/// the millions, and the draw came out as a full-screen neon moire.
///
/// Under `idx = (src + addend) * 2` the two dots read SA `56 + 4c` and `72 + 4c`, which select
/// `(umin,vmin) (umin,vmax) (umax,vmax) (umax,vmin)` - a quad's winding, using all eight
/// entries of the table exactly once with no overrun. This test asserts that closure, which is
/// what makes the scale a measurement rather than a fit.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn the_indexed_corner_table_closes_only_when_the_index_counts_register_pairs() {
    let Some(dir) = corpus_dir() else {
        eprintln!("VITARS_GXP_CORPUS not set - nothing to analyse");
        return;
    };
    let Some((name, bytes)) = blobs(&dir).into_iter().find(|(n, b)| blob_matches(n, b, "e3a37124470fbb63")) else {
        eprintln!("this corpus does not hold vert e3a37124470fbb63 - nothing to check");
        return;
    };
    let p = Program::parse(&bytes).expect("parse");
    let sh = vitars_shader::usse::decode_shader(&p);
    // The literals, as the SA registers they land in.
    let lits: BTreeMap<u32, f32> =
        p.literals.iter().map(|&(r, w)| (r, f32::from_bits(w))).collect();
    let one_hot = |base: u32| -> Option<usize> {
        let w: Vec<f32> = (0..4).map(|k| lits.get(&(base + k)).copied().unwrap_or(f32::NAN)).collect();
        if w.iter().any(|x| !(*x == 0.0 || *x == 1.0)) || w.iter().sum::<f32>() != 1.0 {
            return None;
        }
        w.iter().position(|x| *x == 1.0)
    };
    let addends: Vec<i32> = sh
        .instrs
        .iter()
        .filter_map(|i| match i.op {
            Op::LoadIndex { addend, .. } => Some(addend),
            _ => None,
        })
        .collect();
    assert!(addends.contains(&21) && addends.contains(&30), "{name}: addends {addends:?}");
    let scale = vitars_shader::module::index_register_scale() as u32;
    // dot1 reads `idx + 14`; dot2 reads `idx + 12`. Corner `c` shifts the source by `2c`.
    let mut u = Vec::new();
    let mut v = Vec::new();
    for c in 0..4u32 {
        let i1 = (2 * c + 21) * scale + 14;
        let i2 = (2 * c + 30) * scale + 12;
        u.push(one_hot(i1).unwrap_or_else(|| panic!("{name}: corner {c} dot1 at sa[{i1}] is not one-hot")));
        v.push(one_hot(i2).unwrap_or_else(|| panic!("{name}: corner {c} dot2 at sa[{i2}] is not one-hot")));
    }
    // Lanes 0/1 are the U extents and 2/3 the V extents, so the first dot must choose a U and
    // the second a V - and together they must name four DISTINCT corners.
    assert!(u.iter().all(|l| *l < 2), "{name}: dot1 lanes {u:?} are not U extents");
    assert!(v.iter().all(|l| *l >= 2), "{name}: dot2 lanes {v:?} are not V extents");
    let corners: std::collections::BTreeSet<(usize, usize)> =
        u.iter().zip(v.iter()).map(|(a, b)| (*a, *b)).collect();
    assert_eq!(corners.len(), 4, "{name}: corners {u:?}/{v:?} are not four distinct ones");
    println!("{name}: scale {scale} -> corners u={u:?} v={v:?}");
}

/// Census: every float->float `Pack` that writes MORE THAN ONE component, with the source
/// swizzle it carries - and whether that swizzle is a consecutive run.
///
/// A VPCK that writes `n` contiguous destination lanes reads `n` source registers, and when the
/// instruction REPEATS the source advances by the same `n`. So a two-lane pack inside a repeat
/// of stride two must read two CONSECUTIVE source registers, or the repeat's stride and the
/// read width disagree and the iterations overlap. This prints the population that decides
/// whether the decoded `c1` field means what the emitter reads it as.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn multi_lane_float_pack_swizzles() {
    let Some(dir) = corpus_dir() else { return };
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut examples: BTreeMap<String, String> = BTreeMap::new();
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        for (i, ins) in vitars_shader::usse::decode_shader(&p).instrs.iter().enumerate() {
            if !matches!(ins.op, Op::Pack { .. }) {
                continue;
            }
            let lanes = ins.write_mask.iter().filter(|m| **m).count();
            if lanes < 2 {
                continue;
            }
            let Some(s) = ins.srcs.first() else { continue };
            let used: Vec<u8> = s.swizzle[..lanes].to_vec();
            let consecutive = used.windows(2).all(|w| w[1] == w[0] + 1);
            let key = format!(
                "{} lanes, src bank {:?}, swizzle {:?} -> {}",
                lanes,
                s.bank,
                used,
                if consecutive { "consecutive" } else { "NOT consecutive" }
            );
            *counts.entry(key.clone()).or_default() += 1;
            examples.entry(key).or_insert_with(|| format!("{name} #{i} raw {:#018x}", ins.raw));
        }
    }
    let mut ranked: Vec<_> = counts.iter().collect();
    ranked.sort_by_key(|(_, n)| std::cmp::Reverse(**n));
    for (k, n) in ranked {
        println!("  {n:>4}  {k}\n          e.g. {}", examples[k]);
    }
}

/// Every INDEXED source operand in the corpus, with the op that reads it and the swizzle it
/// decodes to - the population that says whether an indexed operand carries a swizzle at all.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn indexed_source_swizzles() {
    let Some(dir) = corpus_dir() else { return };
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for (_name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        let mut all = vitars_shader::usse::decode_shader(&p).instrs;
        all.extend(vitars_shader::usse::decode_secondary_shader(&p).instrs);
        for ins in &all {
            for s in &ins.srcs {
                if s.bank != Bank::Indexed {
                    continue;
                }
                let lanes = ins.write_mask.iter().filter(|m| **m).count().max(1);
                *counts
                    .entry(format!(
                        "{:?} lanes={lanes} swizzle {:?} abs={} neg={}",
                        ins.op, s.swizzle, s.abs, s.neg
                    ))
                    .or_default() += 1;
            }
        }
    }
    let mut ranked: Vec<_> = counts.iter().collect();
    ranked.sort_by_key(|(_, n)| std::cmp::Reverse(**n));
    for (k, n) in ranked {
        println!("  {n:>4}  {k}");
    }
}

/// Link every `<key>.vert.gxp` / `<key>.frag.gxp` PAIR in a directory and rank what stops them.
///
/// A blob that recompiles alone can still fail to LINK: the interface between the two stages is
/// where the varying layout, the uniform banks and the memory windows are decided, and none of
/// them is visible to a single-stage test. `recompile_every_blob_and_rank_the_failures` reports
/// the decoder's frontier; this reports the RENDERER's, which is the one a black frame is about.
///
/// The directory is built straight out of a run's dropped-pair reports, so the corpus is exactly
/// the pairs a frame lost: each report names a `<key>` and the two blobs behind it, and the two
/// are written as `<key>.vert.gxp` and `<key>.frag.gxp`. The extraction is a few lines against
/// that log format and belongs to whoever is holding the run - it is not part of this crate, and
/// naming a path outside the repository here would only go stale.
#[test]
#[ignore = "needs a captured pair corpus (game bytes); set VITARS_GXP_PAIR_CORPUS"]
fn link_every_pair_and_rank_the_failures() {
    let Some(dir) = std::env::var_os("VITARS_GXP_PAIR_CORPUS").map(PathBuf::from) else {
        eprintln!("VITARS_GXP_PAIR_CORPUS not set - nothing to analyse");
        return;
    };
    let mut keys: Vec<String> = std::fs::read_dir(&dir)
        .expect("pair corpus dir")
        .filter_map(|e| {
            let n = e.ok()?.file_name().to_string_lossy().into_owned();
            n.strip_suffix(".vert.gxp").map(str::to_string)
        })
        .collect();
    keys.sort();

    let mut ok = 0usize;
    let mut by_reason: BTreeMap<String, Vec<String>> = BTreeMap::new();
    // One VERBATIM example per class, kept beside the collapsed shape: the digits are what say
    // WHICH register and which extent, and a ranking that hides them cannot be acted on.
    let mut verbatim: BTreeMap<String, String> = BTreeMap::new();
    for key in &keys {
        let v = std::fs::read(dir.join(format!("{key}.vert.gxp"))).expect("vert");
        let f = std::fs::read(dir.join(format!("{key}.frag.gxp"))).expect("frag");
        match link_programs(&v, &f) {
            Ok(_) => ok += 1,
            Err(e) => {
                // Rank by the SHAPE of the failure, not the instance: the numbers in a message
                // are one pair's registers, and grouping on them hides that ten pairs are one
                // gap. Digits collapse to `N`.
                let msg = e.to_string();
                let msg: String = msg.split_whitespace().collect::<Vec<_>>().join(" ");
                let shape_of = |m: &str| -> String {
                    let mut sh = String::new();
                    let mut pd = false;
                    for c in m.chars() {
                        if c.is_ascii_digit() {
                            if !pd { sh.push('N'); }
                            pd = true;
                        } else { sh.push(c); pd = false; }
                    }
                    sh
                };
                let mut shape = String::new();
                let mut prev_digit = false;
                for c in msg.chars() {
                    if c.is_ascii_digit() {
                        if !prev_digit {
                            shape.push('N');
                        }
                        prev_digit = true;
                    } else {
                        shape.push(c);
                        prev_digit = false;
                    }
                }
                by_reason.entry(shape).or_default().push(key.clone());
                verbatim.entry(shape_of(&msg)).or_insert_with(|| format!("{key}: {msg}"));
            }
        }
    }

    println!("\n{} of {} pairs LINK", ok, keys.len());
    let mut ranked: Vec<_> = by_reason.into_iter().collect();
    ranked.sort_by_key(|(_, v)| std::cmp::Reverse(v.len()));
    for (reason, pairs) in &ranked {
        println!("\n{:3} pairs: {}", pairs.len(), reason);
        println!("        e.g. {}", pairs.iter().take(4).cloned().collect::<Vec<_>>().join(" "));
        if let Some(v) = verbatim.get(reason) {
            println!("        ONE: {v}");
        }
    }
}

/// Rank a pair corpus by the F16 EMULATION it emits: the `gxp_h*` stores and `unpack2x16float`.
///
/// WGSL without the `f16` extension has no half type, so every 16-bit register in the USSE file
/// is a packed `u32` and every read and write of one is a CONVERSION. A desktop GPU's compiler
/// folds most of them away and a desktop measurement therefore prices this at zero
/// [[vitaslop-desktop-cannot-price-a-count-win]]; a tiler does not, and a baseball title's world pass is
/// where that bill lands [[vitaslop-f16-emulation-is-the-phones-world-pass]].
///
/// This is the STATIC instrument for that bill: per pair, the conversions in the linked module
/// and the body's line count, ranked. It cannot say what a frame costs - a pair's price is its
/// conversions times its SAMPLES, and only a coverage run knows the second factor - but it is
/// what says whether an emitter change moved the count at all, on every pair at once and with
/// no device in the loop.
///
/// `VITARS_GXP_PAIR_CORPUS=<dir>` selects the corpus, the same `<key>.vert.gxp` /
/// `<key>.frag.gxp` directory [`link_every_pair_and_rank_the_failures`] reads.
#[test]
#[ignore = "needs a captured pair corpus (game bytes); set VITARS_GXP_PAIR_CORPUS"]
fn rank_pairs_by_emitted_f16_conversions() {
    let Some(dir) = std::env::var_os("VITARS_GXP_PAIR_CORPUS").map(PathBuf::from) else {
        eprintln!("VITARS_GXP_PAIR_CORPUS not set - nothing to analyse");
        return;
    };
    let mut keys: Vec<String> = std::fs::read_dir(&dir)
        .expect("pair corpus dir")
        .filter_map(|e| {
            let n = e.ok()?.file_name().to_string_lossy().into_owned();
            n.strip_suffix(".vert.gxp").map(str::to_string)
        })
        .collect();
    keys.sort();

    let count = |hay: &str, needle: &str| hay.matches(needle).count();
    let mut rows: Vec<(usize, usize, usize, usize, usize, usize, usize, usize, String)> =
        Vec::new();
    let (mut linked_ok, mut failed) = (0usize, 0usize);
    for key in &keys {
        let v = std::fs::read(dir.join(format!("{key}.vert.gxp"))).expect("vert");
        let f = std::fs::read(dir.join(format!("{key}.frag.gxp"))).expect("frag");
        let Ok(linked) = link_programs(&v, &f) else {
            failed += 1;
            continue;
        };
        linked_ok += 1;
        let w = &linked.wgsl;
        // VALIDATED, not merely emitted: a text pass over the emitted WGSL (the half-register
        // unpacking, the bank sizing) can produce a module that links and does not COMPILE, and
        // in a real run that surfaces a whole pass away from here as dropped draws. naga is the
        // same front end wgpu hands the device.
        match naga::front::wgsl::parse_str(w) {
            Ok(module) => {
                let mut v = naga::valid::Validator::new(
                    naga::valid::ValidationFlags::all(),
                    naga::valid::Capabilities::all(),
                );
                if let Err(e) = v.validate(&module) {
                    panic!("{key}: linked module failed validation: {e:?}
{w}");
                }
            }
            Err(e) => panic!("{key}: linked module failed to parse: {e:?}
{w}"),
        }
        // >>> STORES ARE THE `gxp_h*` HELPERS NOW, NOT `pack2x16float`. See
        // [`count_conversions`]: the builtin survives only in the preamble, so counting it here
        // would report near-zero conversions for the whole corpus and read as a win.
        let packs = count(w, &format!("{HALF_LO_FN}("))
            + count(w, &format!("{HALF_HI_FN}("))
            + count(w, &format!("{HALF_PK_FN}(")) * 2;
        let unpacks = count(w, "unpack2x16float(");
        // The unpacked half-register file's ROUNDING is a conversion too, and it is what that
        // pass trades the pack/unpack pairs for. Counting only the two calls it removes would
        // make that pass look free, which is the one way this instrument could flatter its
        // subject.
        let quant = count(w, "gxp_q2(") * 2;
        // The guest's own instruction count, beside the WGSL the fragment becomes: the ratio is
        // what says whether a body is big because the PROGRAM is big or because the emission is.
        let frag_instrs = vitars_shader::recompile_fragment(&f)
            .map(|r| r.shader.instrs.len())
            .unwrap_or(0);
        // Texture samples and per-fragment memory-window words are the two costs a conversion
        // cut does not touch, so they are ranked in the same table rather than looked up later.
        let samples = count(w, "textureSample") + count(w, "textureSampleLevel");
        rows.push((
            packs + unpacks + quant,
            packs,
            unpacks,
            quant,
            frag_instrs,
            samples,
            declared_register_words(w),
            w.lines().count(),
            key.clone(),
        ));
    }
    rows.sort_by_key(|r| std::cmp::Reverse(r.0));

    let total: usize = rows.iter().map(|r| r.0).sum();
    println!(
        "
{linked_ok} pairs linked ({failed} did not), {total} f16 conversions emitted in total"
    );
    println!(
        "  {:>6} {:>6} {:>6} {:>6} {:>6} {:>4} {:>5} {:>6}  pair",
        "conv", "pack", "unpack", "quant", "instrs", "smpl", "words", "lines"
    );
    for (conv, packs, unpacks, quant, instrs, samples, words, lines, key) in &rows {
        println!(
            "  {conv:>6} {packs:>6} {unpacks:>6} {quant:>6} {instrs:>6} {samples:>4} {words:>5}              {lines:>6}  {key}"
        );
    }
    // A corpus whose pairs emit NO conversions is one where this whole lever is absent, and
    // that is a result too - it is why the same change is inert on another title.
    if total == 0 {
        println!("  no pair in this corpus emits a single f16 conversion");
    }
}

/// >>> THE CONVERSION COUNTER IS ITSELF A THING THAT CAN SILENTLY READ ZERO, so it is checked
/// >>> against a module whose conversions were counted by hand.
///
/// It already did read zero once, for a whole session's worth of would-be measurements: it
/// counted `pack2x16float`, the emitter stopped spelling stores that way, and nothing failed.
/// The only defence against that is a case where the right answer is known independently of
/// the function, which is what this is.
#[test]
fn the_conversion_counter_counts_calls_and_not_definitions() {
    use vitars_shader::wgsl::add_half_helpers;

    // Three stores and one read, counted by hand: the PAIR helper is two narrowings, the
    // single-half helper one, and the read one. Total 4.
    let body = "  r[0] = gxp_hpk(a, b);
  r[1] = gxp_hlo(r[1], c);
  r[2] = gxp_hhi(r[2], d);
                   let x = unpack2x16float(r[3])[0];
";
    let bare = count_conversions(body);
    assert_eq!(bare, 2 + 1 + 1 + 1, "counted by hand from the body alone: {body}");

    // >>> AND ADDING THE HELPER DEFINITIONS MUST NOT CHANGE THE COUNT. The preamble spells
    // every helper name once more and `gxp_hq`'s body spells `unpack2x16float` - so a counter
    // that did not subtract definitions would charge a module for conversions it never runs,
    // and would charge a DIFFERENT amount depending on which rounding arm the device chose.
    let with_helpers = add_half_helpers(body.to_string());
    assert!(with_helpers.contains("fn gxp_hpk("), "the helpers were added:
{with_helpers}");
    assert_eq!(
        count_conversions(&with_helpers),
        bare,
        "the preamble is definitions, not call sites:
{with_helpers}"
    );

    // The unpacked half-register file's rounding: `gxp_q2` is two, `gxp_hq` one, and neither
    // the helper preamble nor `gxp_q2`'s own body may be counted as a site.
    let q = "fn gxp_q2(v: vec2<f32>) -> vec2<f32> {
  return vec2<f32>(gxp_hq(v.x), gxp_hq(v.y));
}
               r_h[0] = gxp_q2(vec2<f32>(a, b));
  r_h[1][0] = gxp_hq(c);
";
    assert_eq!(count_conversions(&add_half_helpers(q.to_string())), 2 + 1, "got:
{q}");

    // And a module with no half work at all is zero, not "one because the word appears".
    assert_eq!(count_conversions("  r[0] = bitcast<u32>(1.0);
"), 0);
}

/// Price the F16 emulation in CONVERSIONS PER FRAME, by weighing each pair's emitted count with
/// the SAMPLES it actually painted.
///
/// [`rank_pairs_by_emitted_f16_conversions`] ranks programs; a frame does not care about
/// programs, it cares about fragments. One pair painting 78% of a pass's samples decides the
/// bill and a dozen pairs with bigger bodies and a handful of fragments do not
/// [[vitaslop-f16-emulation-is-the-phones-world-pass]]. This joins the two halves:
///
/// * `VITARS_GXP_COVERAGE_LOG` - a run log with `VITARS_GXM_DRAW_COVERAGE=1`, which reports
///   each pass's painted pairs and their sample counts, and with the `gxp pair` lines that name
///   each key's vertex and fragment blob HASHES;
/// * `VITARS_GXP_CORPUS` - that title's blob corpus, so the pair can be linked here.
///
/// Run it with `VITARS_GXP_HALF_REGS` in each position to price an emitter change in the only
/// unit that means anything: conversions a frame stops executing. It is still a STATIC count -
/// it cannot know what a driver folds, and a tiler and a desktop fold differently - so it ranks
/// and bounds, it does not predict milliseconds.
#[test]
#[ignore = "needs a coverage log and that title's corpus; set VITARS_GXP_COVERAGE_LOG"]
fn weigh_f16_conversions_by_draw_coverage() {
    let (Some(dir), Ok(log)) = (corpus_dir(), std::env::var("VITARS_GXP_COVERAGE_LOG")) else {
        eprintln!("set VITARS_GXP_CORPUS and VITARS_GXP_COVERAGE_LOG");
        return;
    };
    let text = std::fs::read_to_string(&log).expect("coverage log");

    // key -> (vertex hash, fragment hash), from the `gxp pair` reports.
    let mut blob_of: BTreeMap<String, (String, String)> = BTreeMap::new();
    for line in text.lines() {
        let Some(at) = line.find("gxp pair ") else { continue };
        let rest = &line[at + "gxp pair ".len()..];
        let Some((key, rest)) = rest.split_once(": vprog hash ") else { continue };
        let Some((vh, rest)) = rest.split_once(", fprog hash ") else { continue };
        let fh: String = rest.chars().take_while(|c| c.is_ascii_hexdigit()).collect();
        if fh.is_empty() {
            continue;
        }
        blob_of.insert(key.trim().to_string(), (vh.trim().to_string(), fh));
    }

    // key -> samples painted, summed over every pass the log reports, and how many pass reports
    // that was - the divisor that turns a log total into a FRAME.
    let mut samples: BTreeMap<String, u64> = BTreeMap::new();
    let mut first_passes = 0u64;
    for line in text.lines() {
        let Some(at) = line.find("gxm draw coverage: pass #") else { continue };
        if line[at..].starts_with("gxm draw coverage: pass #0:") {
            first_passes += 1;
        }
        let Some(list) = line.split_once("PAINTED: [").map(|(_, r)| r) else { continue };
        let list = list.split(']').next().unwrap_or("");
        for entry in list.split(", ") {
            // `<key> xN (M samples) at i`
            let mut it = entry.split_whitespace();
            let (Some(key), Some(_times), Some(count)) = (it.next(), it.next(), it.next()) else {
                continue;
            };
            let Ok(n) = count.trim_start_matches('(').parse::<u64>() else { continue };
            *samples.entry(key.to_string()).or_default() += n;
        }
    }
    let frames = first_passes.max(1);

    let all = blobs(&dir);
    let find = |h: &str| all.iter().find(|(name, b)| blob_matches(name, b, h)).map(|(_, b)| b.clone());

    let mut rows: Vec<(u64, u64, usize, String, String)> = Vec::new();
    let (mut total, mut unknown) = (0u64, 0u64);
    for (key, n) in &samples {
        let Some((vh, fh)) = blob_of.get(key) else {
            unknown += n;
            continue;
        };
        let (Some(v), Some(f)) = (find(vh), find(fh)) else {
            unknown += n;
            continue;
        };
        let Ok(linked) = link_programs(&v, &f) else {
            unknown += n;
            continue;
        };
        let conv = count_conversions(&linked.wgsl);
        total += n * conv as u64;
        rows.push((n * conv as u64, *n, conv, key.clone(), String::new()));
    }
    rows.sort_by_key(|r| std::cmp::Reverse(r.0));

    println!("\n{} pass reports, taken as {frames} frames", first_passes);
    println!(
        "  >>> {:.1}M F16 CONVERSIONS PER FRAME over {:.2}M samples",
        total as f64 / frames as f64 / 1e6,
        samples.values().sum::<u64>() as f64 / frames as f64 / 1e6
    );
    if unknown > 0 {
        // A pair whose blobs are not in this corpus is not a zero - saying so is the difference
        // between "this is the whole bill" and "this is the part that could be priced".
        println!(
            "  ({:.2}M samples/frame could NOT be priced - their blobs are not in this corpus)",
            unknown as f64 / frames as f64 / 1e6
        );
    }
    println!("  {:>12} {:>12} {:>6}  pair", "conv/frame", "samples/fr", "conv");
    for (weighted, n, conv, key, _) in rows.iter().take(12) {
        println!(
            "  {:>12.0} {:>12.0} {conv:>6}  {key}",
            *weighted as f64 / frames as f64,
            *n as f64 / frames as f64
        );
    }
}

/// Census the RAW prefetch-bearing words of every fragment descriptor, unreduced to flags.
///
/// [`tabulate_varying_descriptor_flags`] asks whether three named BITS agree. When they do not,
/// the next question is not which bit is right but whether the field is one bit at all: a
/// two-bit field whose corpus has only ever shown its low value looks exactly like a flag until
/// a program uses the high one. This prints `attribute_info`'s bits 8..11 and `component_info`'s
/// bits 4..7 as VALUES, against the size word, so the shape of the field is read off the
/// population instead of assumed.
///
/// Point `VITARS_GXP_CORPUS` at each corpus in turn; the interesting rows are the ones that
/// appear in only one title, which is what says a reading was never measured rather than agreed.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn tabulate_prefetch_field_values() {
    let Some(dir) = corpus_dir() else { return };
    // key: (semantic nibble, info bits 11:8, component_info bits 7:4, size bits 7:6)
    let mut table: BTreeMap<(u32, u32, u32, u32), (usize, String)> = BTreeMap::new();
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        if p.kind != ProgramKind::Fragment {
            continue;
        }
        for d in vitars_shader::container::raw_varying_descriptors(&bytes) {
            let [info, res, size, comp] = d;
            let key = ((info >> 12) & 0xf, (info >> 8) & 0xf, (comp >> 4) & 0xf, (size >> 6) & 0x3);
            let e = table.entry(key).or_insert_with(|| {
                (0, format!("{name} info={info:#010x} res={res} size={size:#x} comp={comp:#x}"))
            });
            e.0 += 1;
        }
    }
    println!("sem info[11:8] comp[7:4] size[7:6]  count  example");
    for ((sem, i, c, s), (n, ex)) in &table {
        println!("  {sem:#x}   {i:#04x}      {c:#04x}      {s}          {n:<5}  {ex}");
    }
}

/// The prefetch LOOKUP-KIND field (`attribute_info` bits 10:8) against the sampler it names:
/// is the unit a CUBE, and how many components its name/semantics suggest. See
/// `container::PrefetchLookup` for the reading this census backs.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn census_prefetch_lookup_kind_against_the_sampler() {
    let Some(dir) = corpus_dir() else { return };
    let mut table: BTreeMap<(u32, bool), (usize, String)> = BTreeMap::new();
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        if p.kind != ProgramKind::Fragment {
            continue;
        }
        for d in vitars_shader::container::raw_varying_descriptors(&bytes) {
            let [info, res, _size, _comp] = d;
            let kind = (info >> 8) & 0x7;
            if kind == 0 {
                continue;
            }
            let sampler = p.parameters.iter().find(|q| {
                q.category == vitars_shader::container::ParamCategory::Sampler
                    && q.resource_index == res as i32
            });
            let cube = sampler.is_some_and(|s| s.sampler_cube);
            let e = table.entry((kind, cube)).or_insert_with(|| {
                (0, format!("{name} unit {res} {:?} info={info:#010x}", sampler.map(|s| s.name.as_str())))
            });
            e.0 += 1;
        }
    }
    println!("kind cube  count  example");
    for ((k, c), (n, ex)) in &table {
        println!("  {k}   {c:5}  {n:<5}  {ex}");
    }
}

/// For every blob, the SA registers its code READS that no declared home covers, classified by
/// where they fall: inside the DATA container, inside the default uniform buffer's span, or
/// past everything.
///
/// `secondary_attr_init` refuses these one at a time, naming a register. That is the right
/// behaviour and the wrong diagnostic for asking WHAT the register is: a single number cannot
/// say whether one title has one unexplained slot or every title has scattered ones, and those
/// are different defects - the first is a layout slot nobody has identified, the second is the
/// register-addressing model. Run it over each corpus in turn and compare.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn sa_reads_no_declared_home_covers() {
    let Some(dir) = corpus_dir() else { return };
    let mut total = 0usize;
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        // Every home a read can legitimately have, as the linker counts them.
        let lits: std::collections::BTreeSet<u32> = p.literals.iter().map(|&(r, _)| r).collect();
        let texc: std::collections::BTreeSet<u32> =
            p.texture_control.iter().flat_map(|&(b, _)| b..b + 4).collect();
        let ptrs: std::collections::BTreeSet<u32> = p
            .containers
            .iter()
            .find(|c| c.index == 19)
            .map(|c| {
                p.uniform_buffer_bindings
                    .iter()
                    .map(|b| u32::from(c.base_sa) + u32::from(b.data_slot))
                    .collect()
            })
            .unwrap_or_default();
        let carried = p.sa_carried_extent();
        let data = p.containers.iter().find(|c| c.index == 19).map(|c| {
            (u32::from(c.base_sa), u32::from(c.base_sa) + u32::from(c.size_regs))
        });

        // Registers the code reads, and registers it writes, by the linker's own addressing.
        let (mut reads, mut writes) = (std::collections::BTreeSet::new(), std::collections::BTreeSet::new());
        for stream in [
            vitars_shader::usse::decode_secondary_shader(&p),
            vitars_shader::usse::decode_shader(&p),
        ] {
            for i in &stream.instrs {
                for s in &i.srcs {
                    if s.bank == Bank::SecondaryAttr {
                        for c in 0..4 {
                            let sel = s.swizzle[c] as u32;
                            if sel < 4 {
                                reads.insert(s.index as u32 + sel);
                            }
                        }
                    }
                }
                if let Some(d) = i.dest.as_ref()
                    && d.bank == Bank::SecondaryAttr {
                        let n = match i.op {
                            Op::MemLoad { elements, .. } => u32::from(elements),
                            _ => 4,
                        };
                        writes.extend((0..n).map(|k| d.index as u32 + k));
                    }
            }
        }
        let orphans: Vec<u32> = reads
            .iter()
            .copied()
            .filter(|r| {
                *r >= carried
                    && !lits.contains(r)
                    && !texc.contains(r)
                    && !ptrs.contains(r)
                    && !writes.contains(r)
            })
            .collect();
        if orphans.is_empty() {
            continue;
        }
        total += orphans.len();
        let where_ = |r: u32| match data {
            Some((lo, hi)) if r >= lo && r < hi => format!("DATA+{}", r - lo),
            _ => "past-everything".to_string(),
        };
        println!(
            "{name}: {}",
            orphans.iter().map(|&r| format!("sa[{r}]({})", where_(r))).collect::<Vec<_>>().join(" ")
        );
    }
    println!("\n{total} orphan SA reads in this corpus");
}

/// Print a digest of every blob's recompiled WGSL, so two builds can be compared exactly.
///
/// A count of what recompiles cannot see a change that alters a REGISTER an instruction reads:
/// the blob still recompiles, and the picture is wrong. This turns "is this decoder change inert
/// on the titles that already work" into a diff of two text files, which is the only form of
/// that question that can actually be answered before a ten-minute replay.
/// [[vitaslop-identical-output-is-evidence]]
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn digest_every_blobs_wgsl() {
    let Some(dir) = corpus_dir() else { return };
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        let body = match p.kind {
            ProgramKind::Vertex => recompile_vertex(&bytes).map(|r| r.wgsl_body),
            ProgramKind::Fragment => recompile_fragment(&bytes).map(|r| r.wgsl_body),
        };
        match body {
            // FNV-1a over the emitted text: any changed register, swizzle or statement moves it.
            Ok(w) => {
                let mut h: u64 = 0xcbf2_9ce4_8422_2325;
                for b in w.as_bytes() {
                    h ^= u64::from(*b);
                    h = h.wrapping_mul(0x1000_0000_01b3);
                }
                println!("{name} {h:016x} {}", w.len());
            }
            Err(e) => println!("{name} FAILED {e}"),
        }
    }
}

/// For every fragment descriptor that declares a PREFETCH, print the texcoord it names beside
/// the TexCoord semantics the same program declares - the two candidate readings of the field
/// side by side.
///
/// `source_texcoord` is read as an ABSOLUTE `TexCoord(n)` semantic. The alternative is that it
/// INDEXES the program's own declared texcoords, and the two agree on every program whose
/// texcoords start at 0 - which is most of them. This prints the disagreements.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn prefetch_source_against_the_texcoords_the_program_declares() {
    let Some(dir) = corpus_dir() else { return };
    let (mut agree, mut differ) = (0usize, 0usize);
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        if p.kind != ProgramKind::Fragment {
            continue;
        }
        // The TexCoord semantics this program declares, in descriptor order.
        let declared: Vec<u32> = p
            .interpolants
            .iter()
            .filter_map(|i| match i.usage {
                vitars_shader::container::VaryingUsage::TexCoord(n) => Some(u32::from(n)),
                _ => None,
            })
            .collect();
        for it in &p.interpolants {
            let Some(pf) = it.prefetch else { continue };
            let src = u32::from(pf.source_texcoord);
            let absolute_ok = declared.contains(&src);
            let indexed = declared.get(src as usize).copied();
            if absolute_ok {
                agree += 1;
            } else {
                differ += 1;
                println!(
                    "{name}: prefetch source {src} - declared TexCoords {declared:?}; \
                     as an ABSOLUTE semantic it is NOT declared, as an INDEX it is {indexed:?}"
                );
            }
        }
    }
    println!("\n{agree} prefetches whose source is a declared TexCoord semantic, {differ} not");
}

/// IEEE half -> f32, so a literal table can be read in the width the program reads it in.
fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let man = u32::from(bits & 0x3ff);
    let out = match exp {
        0 if man == 0 => sign,
        0 => {
            // Subnormal: normalise it into an f32 exponent.
            let shift = man.leading_zeros() - 21;
            sign | ((127 - 15 - shift) << 23) | ((man << (shift + 1)) & 0x7f_ffff)
        }
        0x1f => sign | 0x7f80_0000 | (man << 13),
        _ => sign | ((exp + 127 - 15) << 23) | (man << 13),
    };
    f32::from_bits(out)
}

/// One line per blob: the SA-register INITIALISER list the linker would build for it.
///
/// The counterpart of [`hash_every_blob_wgsl`] for the LINK stage. A change to which container
/// literals survive into a program's prologue moves nothing in a blob's own WGSL body - that is
/// built before linking - so the WGSL hash census reads IDENTICAL across both arms of such a
/// change and says nothing at all. Run this under both arms and diff, and it names every blob
/// on disk whose uniform prologue moves, in seconds.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn hash_every_blob_sa_literals() {
    let Some(dir) = corpus_dir() else {
        eprintln!("VITARS_GXP_CORPUS not set - nothing to analyse");
        return;
    };
    let all = blobs(&dir);
    assert!(!all.is_empty(), "no .gxp blobs under {}", dir.display());
    for (name, bytes) in &all {
        let Ok(p) = Program::parse(bytes) else {
            println!("{name} PARSE-FAIL");
            continue;
        };
        match vitars_shader::link::sa_literal_init(&p) {
            Ok(mut l) => {
                l.sort_unstable();
                let regs: Vec<String> =
                    l.iter().map(|(r, v)| format!("sa[{r}]={v:#010x}")).collect();
                println!("{name} {}", regs.join(" "));
            }
            Err(e) => println!("{name} FAIL {e:?}"),
        }
    }
}

/// Every 32-bit group-0x00 MAD that writes LANE 2, by the swizzle-table entry of each source.
///
/// The 32-bit swizzle tables of this group are TWO lanes wide, but the mask can write a third
/// (see `mask_table_mad`), so what lane 2 reads is not in the tables at all. This names every
/// instruction that depends on that answer, with the entries it uses, so a reading of lane 2
/// can be checked against what each of those instructions computes.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn f32_mads_that_write_lane_2() {
    use vitars_shader::usse::decode::{field, GROUP_TABLES};
    let Some(dir) = corpus_dir() else {
        eprintln!("VITARS_GXP_CORPUS not set - nothing to analyse");
        return;
    };
    let g00 = GROUP_TABLES.iter().find(|(n, _, _)| *n == "grp00_mad").expect("grp00_mad");
    let mut tally: BTreeMap<(u32, u32, u32, u32, u32, u32, u32), usize> = BTreeMap::new();
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        for shader in [
            vitars_shader::usse::decode_shader(&p),
            vitars_shader::usse::decode_secondary_shader(&p),
        ] {
            for ins in &shader.instrs {
                if ins.group != 0x00 || ins.half_precision || !ins.write_mask[2] {
                    continue;
                }
                let (hi, lo) = ((ins.raw >> 32) as u32, ins.raw as u32);
                let f = |n: &str| field(hi, g00.1, n);
                let l = |n: &str| field(lo, g00.2, n);
                let mask = ins.write_mask.iter().enumerate().map(|(i, w)| u32::from(*w) << i).sum();
                let key = (
                    mask,
                    f("swz_alt_op1") << 2 | l("op1_swz"),
                    f("swz_alt_op2") << 2 | l("op2_swz"),
                    f("swz_alt_op3") << 2 | f("op3_swz"),
                    f("alt_opt2"),
                    f("alt_opt3"),
                    0,
                );
                *tally.entry(key).or_default() += 1;
                println!("{name} {:#018x} mask {mask:#06b} srcs {:?}", ins.raw,
                    ins.srcs.iter().map(|s| (s.bank, s.index, s.swizzle)).collect::<Vec<_>>());
            }
        }
    }
    println!("(mask, op1 entry, op2 entry, op3 entry, alt_opt2, alt_opt3) -> count:");
    for ((m, a, b, c, x2, x3, _), n) in &tally {
        println!("  mask {m:#06b} op1 {a} op2 {b} op3 {c} alt2 {x2} alt3 {x3}: {n}");
    }
}

/// Every instruction whose destination write mask decodes to NOTHING, by group and by the
/// mask-control bits that produced it.
///
/// **A shipped compiler does not emit an instruction that writes nothing.** So every row this
/// prints is either a decode gap or a form worth naming, and the emitter is SILENT about them -
/// it emits no statement and reports nothing, which is exactly how a lost lane in the middle of
/// a skinning chain leaves the rest of the chain reading a stale accumulator.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn instructions_whose_write_mask_is_empty() {
    use vitars_shader::usse::decode::{field, GROUP_TABLES};
    let Some(dir) = corpus_dir() else {
        eprintln!("VITARS_GXP_CORPUS not set - nothing to analyse");
        return;
    };
    let g00 = GROUP_TABLES.iter().find(|(n, _, _)| *n == "grp00_mad").expect("grp00_mad");
    // group -> count, and for group 0x00 the (data_format, swz_mask16, swz_mask32, swz_en) tally.
    let mut by_group: BTreeMap<u8, usize> = BTreeMap::new();
    let mut g00_bits: BTreeMap<(u32, u32, u32, u32), usize> = BTreeMap::new();
    let mut total = 0usize;
    let mut blobs_hit: std::collections::BTreeSet<String> = Default::default();
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        for shader in [
            vitars_shader::usse::decode_shader(&p),
            vitars_shader::usse::decode_secondary_shader(&p),
        ] {
            for ins in &shader.instrs {
                total += 1;
                if ins.dest.is_none() || ins.write_mask.iter().any(|w| *w) || ins.blocked.is_some() {
                    continue;
                }
                *by_group.entry(ins.group).or_default() += 1;
                blobs_hit.insert(name.clone());
                if ins.group == 0x00 {
                    let (hi, lo) = ((ins.raw >> 32) as u32, ins.raw as u32);
                    let f = |n: &str| field(hi, g00.1, n);
                    *g00_bits
                        .entry((f("data_format"), f("swz_mask16"), f("swz_mask32"), f("swz_en")))
                        .or_default() += 1;
                    let _ = lo;
                }
            }
        }
    }
    println!("{total} instructions decoded; {} blobs carry an empty-mask write", blobs_hit.len());
    for (g, n) in &by_group {
        println!("  group {g:#04x}: {n}");
    }
    println!("group 0x00 by (data_format, swz_mask16, swz_mask32, swz_en):");
    for ((df, m16, m32, en), n) in &g00_bits {
        println!("  df={df} m16={m16} m32={m32} en={en}: {n}");
    }
    // EVERY group-0x00 mad, not only the empty-mask ones, by the four adjacent control bits
    // (`unk0`, `swz_mask16`, `swz_mask32`, `swz_en`) and `unk4`: the census that says whether
    // `unk0` is the lane-3 bit of the same per-lane mask.
    let mut all_bits: BTreeMap<(u32, u32, u32, u32, u32, u32), usize> = BTreeMap::new();
    for (_, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        for shader in [
            vitars_shader::usse::decode_shader(&p),
            vitars_shader::usse::decode_secondary_shader(&p),
        ] {
            for ins in shader.instrs.iter().filter(|i| i.group == 0x00) {
                let hi = (ins.raw >> 32) as u32;
                let f = |n: &str| field(hi, g00.1, n);
                *all_bits
                    .entry((f("data_format"), f("unk4"), f("unk0"), f("swz_mask16"), f("swz_mask32"), f("swz_en")))
                    .or_default() += 1;
            }
        }
    }
    println!("every group 0x00 mad by (data_format, unk4, unk0, swz_mask16, swz_mask32, swz_en):");
    for ((df, u4, u0, m16, m32, en), n) in &all_bits {
        println!("  df={df} unk4={u4} unk0={u0} m16={m16} m32={m32} en={en}: {n}");
    }
}

/// Hash the LINKED WGSL of every vert x frag pairing in a corpus, so a LINK-STAGE change can be
/// censused the way `hash_every_blob_wgsl` censuses a DECODER change.
///
/// A per-blob hash is blind to anything the linker decides - the varying layout, the prefetch
/// coordinates, the SA literal initialiser - because none of it exists until two programs are
/// put together [[vitaslop-a-blob-recompiling-is-not-a-pair-linking]]. This links every
/// combination that links at all and prints one line per successful pairing, which turns
/// "what does this link change touch" into a diff of two text files.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn hash_every_pair_link() {
    let Some(dir) = corpus_dir() else { return };
    let all = blobs(&dir);
    let verts: Vec<_> = all
        .iter()
        .filter(|(_, b)| Program::parse(b).map(|p| p.kind == ProgramKind::Vertex).unwrap_or(false))
        .collect();
    let frags: Vec<_> = all
        .iter()
        .filter(|(_, b)| Program::parse(b).map(|p| p.kind == ProgramKind::Fragment).unwrap_or(false))
        .collect();
    let mut n = 0usize;
    for (vn, vb) in &verts {
        for (fnm, fb) in &frags {
            let Ok(l) = link_programs(vb, fb) else { continue };
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            for b in l.wgsl.as_bytes() {
                h ^= u64::from(*b);
                h = h.wrapping_mul(0x1000_0000_01b3);
            }
            println!("{vn}+{fnm} {h:016x} {}", l.wgsl.len());
            n += 1;
        }
    }
    println!("{n} linked pairings");
}

/// >>> WHICH OF A TITLE'S DESTINATION-READING FRAGMENT PROGRAMS STILL COST A PASS SPLIT, AND
/// WHAT SHAPE THE ONES THAT DO NOT LOWER ACTUALLY ARE.
///
/// A sports title measured **~230 destination-colour splits in one frame** on a phone, against
/// 9 for the title `lower_dest_blend` was built on. Each split is a full store and reload of
/// every tile on a tiling GPU, and that title is GPU-BOUND BY 2x - so the splits are the first
/// thing to price. The live renderer's `gxp dest colour` report says how many splits a pass took
/// and by which pair, but it FIRES ONCE and it can only name pairs it actually drew, so it
/// cannot say what the unlowered programs have in common.
///
/// This is the INVENTORY instead ([[an-inventory-beats-a-serial-hunt]]): every fragment blob in
/// the corpus, asked the same two questions the renderer asks, in the same order -
///   1. does it source the output bank at all (is it a destination reader), and
///   2. does `lower_dest_blend` turn it into pipeline state?
/// A program that answers yes then no is one split per draw, every frame, forever. The tail
/// instructions of each such program are printed because the ANSWER to "why did it not lower"
/// is a shape, and a shape has to be read to be added to `match_dest_blend`.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn rank_the_destination_readers_that_do_not_lower() {
    let Some(dir) = corpus_dir() else {
        eprintln!("VITARS_GXP_CORPUS not set - nothing to analyse");
        return;
    };
    let all = blobs(&dir);
    assert!(!all.is_empty(), "no .gxp blobs under {}", dir.display());

    let mut frags = 0usize;
    let mut readers = 0usize;
    let mut lowered: BTreeMap<String, usize> = BTreeMap::new();
    let mut stuck: Vec<(String, vitars_shader::Shader)> = Vec::new();

    for (name, bytes) in &all {
        let Ok(program) = Program::parse(bytes) else { continue };
        if program.kind != ProgramKind::Fragment {
            continue;
        }
        frags += 1;
        let mut shader = vitars_shader::usse::decode_shader(&program);
        // BEFORE the rewrite: is this a destination reader at all? Asking after would count a
        // lowered program as never having been one, which is the number we are trying to split.
        if !vitars_shader::module::declares_dest_color(&shader) {
            continue;
        }
        readers += 1;
        match vitars_shader::module::lower_dest_blend(&mut shader) {
            Some(b) => *lowered.entry(format!("{:?}/{:?}", b.color, b.alpha)).or_default() += 1,
            None => stuck.push((name.clone(), shader)),
        }
    }

    println!("\n{frags} fragment programs, {readers} read the DESTINATION colour");
    println!("  LOWERED to pipeline state: {}", readers - stuck.len());
    for (shape, n) in &lowered {
        println!("    x{n:<3} {shape}");
    }
    println!("  >>> STILL SPLIT THE PASS: {}", stuck.len());

    // The tail is where the blend is: `match_dest_blend` matches the last instructions of the
    // program. Twelve is enough to hold every shape the matcher knows and the context around it.
    for (name, shader) in &stuck {
        // >>> AND IS IT LINEAR IN THE DESTINATION? That is what decides whether a DUAL-SOURCE
        // lowering (`out = dst*F + G`, with F emitted as src1) can take the program, or
        // whether it keeps its render-pass split.
        let linear = vitars_shader::module::dest_is_linear(shader);
        println!(
            "
  --- {name}: {} instructions, LINEAR IN DEST: {}{}",
            shader.instrs.len(),
            linear,
            if linear { "  <- a dual-source lowering can take this" } else { "" }
        );
        println!("      tail:");
        let from = shader.instrs.len().saturating_sub(12);
        for (i, instr) in shader.instrs.iter().enumerate().skip(from) {
            println!(
                "    [{i:3}] {:?} dest={:?} srcs={:?} mask={:?} pred={:?} half={}",
                instr.op, instr.dest, instr.srcs, instr.write_mask, instr.pred, instr.half_precision
            );
        }
    }
}

