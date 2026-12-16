use super::*;

/// Print the DUAL-SOURCE plan (or the reason there is none) for every destination reader in
/// the corpus, with `VITARS_GXP_DUAL_TRACE=1` walking the analysis instruction by
/// instruction. A diagnostic, not an assertion.
#[test]
#[ignore]
fn print_dual_source_plans() {
    let Some(dir) = corpus_dir() else { return };
    vitars_shader::module::set_dual_source_blend(true);
    for (name, bytes) in &blobs(&dir) {
        let Ok(program) = Program::parse(bytes) else { continue };
        if program.kind != ProgramKind::Fragment {
            continue;
        }
        let mut shader = vitars_shader::usse::decode_shader(&program);
        if !vitars_shader::module::declares_dest_color(&shader) {
            continue;
        }
        if vitars_shader::module::lower_dest_blend(&mut shader).is_some() {
            continue;
        }
        eprintln!("== {name}");
        eprintln!("   {:?}", vitars_shader::fragment_dual_source_plan(bytes));
    }
}

/// EVERY blocked instruction in every blob, not just the first one the recompiler reports.
///
/// The recompiler stops at the first refusal, so a program with three unmodelled instructions
/// looks exactly like one with a single unmodelled instruction: wire the first and the next
/// appears. This walks the FULLY DECODED stream (`decode_shader` / `decode_secondary_shader`,
/// i.e. after repeat unrolling and every validation pass, which is where several refusals are
/// actually raised) and lists them all, so "what does this program still need" is one run
/// rather than one run per instruction.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn every_blocked_instruction_in_every_blob() {
    let Some(dir) = corpus_dir() else { return };
    let mut tally: BTreeMap<&'static str, usize> = BTreeMap::new();
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        let streams = [
            ("primary", vitars_shader::usse::decode_shader(&p)),
            ("secondary", vitars_shader::usse::decode_secondary_shader(&p)),
        ];
        let mut any = false;
        for (stream, shader) in &streams {
            for (i, instr) in shader.instrs.iter().enumerate() {
                let Some(why) = instr.blocked else { continue };
                if !any {
                    println!("\n{name}:");
                    any = true;
                }
                println!("  {stream} #{i:<4} {:#018x} {:?}\n      {why}", instr.raw, instr.op);
                *tally.entry(why).or_default() += 1;
            }
        }
        if !any {
            println!("\n{name}: nothing blocked");
        }
    }
    println!("\nby reason:");
    for (why, n) in &tally {
        println!("  {n:>4}  {why}");
    }
}

/// Every branch, its target, and every SMLSI / repeating instruction, in code-word numbering.
///
/// The per-instruction MOE (repeat) state is only readable off the stream when every path that
/// reaches a repeating instruction carries the SAME last SMLSI. That is a control-flow question,
/// so it needs the control-flow graph, and this is the listing the graph is read from.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn branch_targets_against_the_smlsis_and_repeats_they_span() {
    use vitars_shader::usse::{decode, is_smlsi, opcode1, repeat_extra_iterations};
    let Some(dir) = corpus_dir() else { return };
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        for (stream, code) in [("primary", &p.code), ("secondary", &p.secondary_code)] {
            let mut lines = Vec::new();
            for (i, &w) in code.iter().enumerate() {
                let d = decode(w);
                if is_smlsi(w) {
                    lines.push(format!("  #{i:<4} SMLSI {w:#018x}"));
                } else if let Op::Branch { rel } = d.op {
                    lines.push(format!(
                        "  #{i:<4} BRANCH rel {rel:+} -> #{} pred {:?}",
                        i as i64 + rel as i64,
                        d.pred
                    ));
                } else if repeat_extra_iterations(w).is_some_and(|e| e > 0) {
                    lines.push(format!(
                        "  #{i:<4} REPEAT grp {:#04x} x{}",
                        opcode1(w),
                        repeat_extra_iterations(w).unwrap() + 1
                    ));
                }
            }
            if !lines.is_empty() {
                println!("\n{name} {stream} ({} words):", code.len());
                for l in lines {
                    println!("{l}");
                }
            }
        }
    }
}

/// The four candidate LIMM destinations, scored by LIVENESS over every LIMM in the corpus.
///
/// A LIMM writes a constant. The register it writes must therefore be READ before anything
/// overwrites it - a compiler does not emit a load whose value nothing consumes. So for each
/// candidate (which field holds the NUMBER, and whether that number is double-register scaled)
/// this walks forward from the LIMM to the FIRST instruction that touches the candidate
/// register and reports whether that touch is a read (LIVE) or a write (DEAD). A reading under
/// which any LIMM in a shipped program is dead code is refuted.
///
/// The two number candidates are `[27:21]`, where every other group puts a destination number,
/// and the five upper bits `47,46,38,37,36` - which are the only upper bits that VARY across
/// the corpus once the always-set ones are excluded, and so the only ones that could hold a
/// number under the reading that spends the whole low word on the immediate.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn limm_layout_candidates_by_liveness() {
    use vitars_shader::usse::{bits, decode, opcode1};
    let Some(dir) = corpus_dir() else { return };
    let is_limm =
        |w: u64| opcode1(w) == 0x1f && bits(w, 58, 56) == 0b100 && bits(w, 53, 52) == 0b10;
    let bank = |sel: u32| ["Temp", "Output", "PrimaryAttr", "(index mode)"][(sel & 3) as usize];
    let mut tally: BTreeMap<&'static str, (usize, usize, usize)> = BTreeMap::new();
    let mut sweep: BTreeMap<(u32, u32), (usize, usize, usize)> = BTreeMap::new();
    let mut total = 0usize;
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        for (i, &w) in p.code.iter().enumerate() {
            if !is_limm(w) {
                continue;
            }
            total += 1;
            let sel = bits(w, 33, 32);
            let bn = bank(sel).to_string();
            let low = bits(w, 27, 21);
            let upper = (bits(w, 47, 47) << 4)
                | (bits(w, 46, 46) << 3)
                | (bits(w, 38, 38) << 2)
                | (bits(w, 37, 37) << 1)
                | bits(w, 36, 36);
            // A BRUTE-FORCE SWEEP over every 7-bit window in the word, scored the same way.
            // If one window is live everywhere and every other is dead somewhere, the field is
            // found rather than chosen.
            for b in 0..58u32 {
                let n = bits(w, b + 6, b);
                for (scale, idx) in [(1u32, n), (2, n * 2)] {
                    let idx = idx as u8;
                    let mut verdict = 2; // untouched
                    for &v in p.code.iter().skip(i + 1) {
                        let d = decode(v);
                        let same = |o: &vitars_shader::ir::Operand| {
                            o.index == idx && format!("{:?}", o.bank) == bn
                        };
                        if d.srcs.iter().any(same) {
                            verdict = 0;
                            break;
                        }
                        // A LATER LIMM IS A WRITE TOO. It decodes with `dest: None` because it
                        // is blocked, so a walk that only looks at `dest` cannot see the one
                        // thing that kills a constant's live range - another constant landing
                        // in the same register. Under the candidate being scored, a LIMM whose
                        // own bank and number match is exactly that write.
                        let later_limm = is_limm(v)
                            && bits(v, 33, 32) == sel
                            && (bits(v, b + 6, b) * scale) as u8 == idx;
                        if later_limm || d.dest.as_ref().is_some_and(same) {
                            verdict = 1;
                            break;
                        }
                    }
                    let e = sweep.entry((b, scale)).or_insert((0usize, 0usize, 0usize));
                    match verdict {
                        0 => e.0 += 1,
                        1 => e.1 += 1,
                        _ => e.2 += 1,
                    }
                }
            }
            let mut line = format!("{name} #{i} {w:#018x} bank {bn}");
            for (label, n) in [("low[27:21]", low), ("upper5", upper)] {
                for (scale, idx) in [("x1", n), ("x2", n * 2)] {
                    let key: &'static str = match (label, scale) {
                        ("low[27:21]", "x1") => "low[27:21] undoubled",
                        ("low[27:21]", _) => "low[27:21] doubled",
                        (_, "x1") => "upper5 undoubled",
                        _ => "upper5 doubled",
                    };
                    let idx = idx as u8;
                    let mut verdict = "untouched";
                    for &v in p.code.iter().skip(i + 1) {
                        let d = decode(v);
                        let same = |o: &vitars_shader::ir::Operand| {
                            o.index == idx && format!("{:?}", o.bank) == bn
                        };
                        if d.srcs.iter().any(same) {
                            verdict = "LIVE";
                            break;
                        }
                        if d.dest.as_ref().is_some_and(same) {
                            verdict = "DEAD";
                            break;
                        }
                    }
                    let e = tally.entry(key).or_default();
                    match verdict {
                        "LIVE" => e.0 += 1,
                        "DEAD" => e.1 += 1,
                        _ => e.2 += 1,
                    }
                    line.push_str(&format!("  | {key} -> {bn}[{idx}] {verdict}"));
                }
            }
            println!("{line}");
        }
    }
    println!("
{total} LIMMs. By candidate (live / dead / untouched):");
    for (k, (l, d, u)) in &tally {
        println!("  {k:<22} {l:>4} live  {d:>4} DEAD  {u:>4} untouched");
    }
    println!("
EVERY 7-bit window, no dead LIMM under it, fewest untouched first:");
    let mut rows: Vec<_> = sweep.iter().filter(|(_, v)| v.1 == 0).collect();
    rows.sort_by_key(|(_, v)| v.2);
    for ((b, scale), (l, d, u)) in rows.iter().take(14) {
        println!("  [{:>2}:{:>2}] x{scale}  {l:>4} live  {d:>4} DEAD  {u:>4} untouched", b + 6, b);
    }
}

/// For every LIMM in the corpus: the destination each candidate field reading names, and what
/// the program does with that register afterwards.
///
/// This is the evidence a LIMM decode has to rest on, collected so the next pass does not
/// re-derive it. A LIMM is `dest = <32-bit immediate>`, so the two questions are WHERE the
/// destination is encoded and HOW the immediate is assembled, and they are not equally
/// answerable from this corpus:
///
/// * THE DESTINATION BANK IS AT BITS[33:32], and this is as close to settled as two words can
///   make it. Every other group in this decoder reads a 2-bit destination bank selector there
///   (VPCK, VMOV, VTSTMSK all do), the corpus's two LIMMs carry 1 and 2, and 1/2 are OUTPUT and
///   PRIMATTR in the table every one of those groups uses. The first LIMM is followed two words
///   later by three reads of `Output[0]` - the ONLY writable-bank OUTPUT register the program
///   reads before anything writes it - so a LIMM with bank OUTPUT and destination number 0 is
///   exactly what that program is missing.
/// * THE IMMEDIATE IS NOT DERIVABLE HERE, and no part of this prints a decode. The two words
///   differ in only 31 bits, the ISA note says the 32-bit value is assembled from THREE fields
///   without saying which (its own field positions collide with the opcode discriminant, so it
///   is wrong on its face), and two mutually exclusive layouts fit both words:
///     - immediate = bits[31:0] verbatim, giving the two canonical constants `0x00000000` and
///       `0x00FFFFFF`, with the destination NUMBER then having to live in the five varying
///       upper bits (47, 46, 38, 37, 36) - which no 7-bit field covers;
///     - destination number at bits[27:21] (where every other group puts it), giving 0 and 7,
///       with the immediate's top 11 bits then living in the upper half - and the only varying
///       upper bits are those same five.
///   They cannot both be right, and the corpus has exactly TWO LIMM words in it (this listing
///   prints the count), both from one program, with no third to separate them. A LIMM decoded
///   under the wrong one writes a WRONG CONSTANT into a real register, silently, which is
///   strictly worse than the dropped draw it would replace - so it stays blocked.
///
/// >>> AND THE SECOND LIMM REFUTES BOTH NUMBER READINGS, which is why this is a negative result
/// rather than a near miss. Its `number[27:21]` is 7 and its bank is PRIMATTR:
///   * DOUBLED (`PrimaryAttr[14]`) is read six times after it and never written - a perfect
///     live range, except that two of those six readers are the moves that take BLEND INDEX 2
///     and BLEND INDEX 3 into the bone-matrix lookup. A skinned mesh does not blend against a
///     constant bone, so a LIMM that overwrites that register cannot be what the program means.
///   * UNDOUBLED (`PrimaryAttr[7]`) is read by NOTHING before the next instruction writes it,
///     so under that reading the LIMM is dead code - which no compiler emits either.
/// The FIRST LIMM, by contrast, closes under every reading at once (`Output[0]`, number 0,
/// doubled or not, read five times and written by nothing), so it cannot separate them. That is
/// the shape of the remaining gap: the BANK is evidenced, the NUMBER has two readings and the
/// corpus refutes both, and the immediate's assembly has no evidence at all.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn limm_destination_candidates_against_what_the_program_reads() {
    use vitars_shader::usse::{bits, decode, opcode1};
    let Some(dir) = corpus_dir() else { return };
    let is_limm =
        |w: u64| opcode1(w) == 0x1f && bits(w, 58, 56) == 0b100 && bits(w, 53, 52) == 0b10;
    let bank = |sel: u32| ["Temp", "Output", "PrimaryAttr", "(index mode)"][(sel & 3) as usize];
    let mut total = 0usize;
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        for (i, &w) in p.code.iter().enumerate() {
            if !is_limm(w) {
                continue;
            }
            total += 1;
            let sel = bits(w, 33, 32);
            let n = bits(w, 27, 21);
            println!("\n{name} primary #{i} {w:#018x}");
            println!("  bank[33:32] = {sel} -> {}", bank(sel));
            println!(
                "  number[27:21] = {n}  -> {}[{n}] undoubled, {}[{}] doubled",
                bank(sel),
                bank(sel),
                n * 2
            );
            println!("  low word [31:0] = {:#010x}", bits(w, 31, 0));
            println!(
                "  varying upper bits: b47={} b46={} b38={} b37={} b36={}",
                bits(w, 47, 47),
                bits(w, 46, 46),
                bits(w, 38, 38),
                bits(w, 37, 37),
                bits(w, 36, 36)
            );
            // What the program does with each candidate register AFTER the LIMM, which is the
            // only thing that can tell a live destination from a dead one.
            for (label, idx) in [("undoubled", n as u8), ("doubled", (n * 2) as u8)] {
                let mut reads = Vec::new();
                let mut writes = Vec::new();
                for (j, &v) in p.code.iter().enumerate().skip(i + 1).take(48) {
                    let d = decode(v);
                    let same = |o: &vitars_shader::ir::Operand| {
                        o.index == idx
                            && format!("{:?}", o.bank) == bank(sel).replace("(index mode)", "?")
                    };
                    if d.srcs.iter().any(same) {
                        reads.push(j);
                    }
                    if d.dest.as_ref().is_some_and(same) {
                        writes.push(j);
                    }
                }
                println!(
                    "  {label} {}[{idx}]: read at {reads:?}, written at {writes:?}",
                    bank(sel)
                );
            }
        }
    }
    println!("\n{total} LIMM word(s) in this corpus - the whole evidence base for its layout");
}

/// Every `LoadIndex` whose index register NOTHING in the stream then reads - and the two
/// instructions that follow it, raw.
///
/// An index register is loaded to be USED: the guest's compiler does not emit a
/// `LoadIndex` and then address nothing with it. So a program where `idx` is written and never
/// read is a program where the CONSUMER's indexed operand decoded as a plain register, and the
/// emitted body silently reads a fixed register where the hardware reads a computed one. That
/// is invisible to every other check here - the shader recompiles, links and draws.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn load_index_whose_index_register_nothing_reads() {
    use vitars_shader::ir::{Bank, Op};
    let Some(dir) = corpus_dir() else { return };
    let (mut progs, mut with_li, mut orphan) = (0usize, 0usize, 0usize);
    let mut shown = 0usize;
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        for (which, shader) in [
            ("primary", vitars_shader::usse::decode_shader(&p)),
            ("secondary", vitars_shader::usse::decode_secondary_shader(&p)),
        ] {
            if shader.instrs.is_empty() {
                continue;
            }
            progs += 1;
            let loads: Vec<usize> = shader
                .instrs
                .iter()
                .enumerate()
                .filter(|(_, i)| matches!(i.op, Op::LoadIndex { .. }))
                .map(|(at, _)| at)
                .collect();
            if loads.is_empty() {
                continue;
            }
            with_li += 1;
            let reads = shader
                .instrs
                .iter()
                .filter(|i| i.srcs.iter().any(|s| matches!(s.bank, Bank::Indexed)))
                .count();
            if reads > 0 {
                continue;
            }
            orphan += 1;
            if shown >= 12 {
                continue;
            }
            shown += 1;
            println!(
                "\n== {name} {which}: {} LoadIndex, 0 indexed reads",
                loads.len()
            );
            for at in loads.iter().take(2) {
                for k in 0..3usize {
                    let Some(i) = shader.instrs.get(at + k) else { continue };
                    println!(
                        "   #{:<4} raw={:#018x} grp {:#04x} {:<12} dst={:?} srcs={:?}",
                        at + k,
                        i.raw,
                        i.group,
                        i.op.mnemonic(),
                        i.dest.map(|d| (d.bank, d.index)),
                        i.srcs.iter().map(|s| (s.bank, s.index)).collect::<Vec<_>>()
                    );
                }
            }
        }
    }
    println!(
        "\n-- {orphan} of {with_li} programs that load an index register read NOTHING through it \
         ({progs} programs in corpus) --"
    );
}

/// Bit 55 of a group-0x15 IMAD32, against whether a `LoadIndex` sits just above it.
///
/// The field is not in the group's reserved-bit check and not in any of its decoded operands,
/// so if it correlates with an index load it is the operand mode the decode is missing.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn imad32_bit55_against_a_preceding_load_index() {
    use vitars_shader::ir::Op;
    let Some(dir) = corpus_dir() else { return };
    // (bit55, a LoadIndex within 3 instructions above) -> count
    let mut tally: BTreeMap<(u8, bool), usize> = BTreeMap::new();
    let mut example: BTreeMap<(u8, bool), String> = BTreeMap::new();
    let mut words: Vec<(bool, u64)> = Vec::new();
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        for shader in [
            vitars_shader::usse::decode_shader(&p),
            vitars_shader::usse::decode_secondary_shader(&p),
        ] {
            for (at, i) in shader.instrs.iter().enumerate() {
                if i.group != 0x15 {
                    continue;
                }
                let b55 = ((i.raw >> 55) & 1) as u8;
                let near = (1..=3usize).any(|k| {
                    at.checked_sub(k)
                        .and_then(|j| shader.instrs.get(j))
                        .is_some_and(|j| matches!(j.op, Op::LoadIndex { .. }))
                });
                words.push((near, i.raw));
                *tally.entry((b55, near)).or_default() += 1;
                example
                    .entry((b55, near))
                    .or_insert_with(|| format!("{name} #{at} raw={:#018x}", i.raw));
            }
        }
    }
    println!("\n-- group-0x15 IMAD32: bit 55 against a LoadIndex within 3 instructions above --");
    for ((b55, near), n) in &tally {
        println!(
            "  bit55={b55} load_index_above={near:<5} {n:<6} e.g. {}",
            example[&(*b55, *near)]
        );
    }
    println!("\n-- every bit that varies, near a LoadIndex vs not --");
    for bit in 0..64u32 {
        let mut c = [[0usize; 2]; 2];
        for (near, w) in &words {
            c[*near as usize][((w >> bit) & 1) as usize] += 1;
        }
        if c[0][0] + c[1][0] == 0 || c[0][1] + c[1][1] == 0 {
            continue;
        }
        let perfect = (c[0][0] == 0 && c[1][1] == 0) || (c[0][1] == 0 && c[1][0] == 0);
        println!(
            "  bit {bit:<2} near:[0={} 1={}] far:[0={} 1={}]{}",
            c[1][0],
            c[1][1],
            c[0][0],
            c[0][1],
            if perfect { "   <<< SPLITS PERFECTLY" } else { "" }
        );
    }
}

/// The group-0x14 index load against the group-0x15 IMAD32 that consumes it: does the load's
/// `[25:21]` field name the register the IMAD32 reads as `src0`, and does `[34:33]` name its
/// bank?
///
/// `decode_grp_i16mad` writes `Bank::Index` and the consumer reads a PLAIN register, so today
/// the index register is written and never read
/// ([`load_index_whose_index_register_nothing_reads`]). If these two fields line up with the
/// consumer on every occurrence, the load's destination is an ordinary register and the pairing
/// is closed by the corpus rather than assumed.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn the_index_load_destination_against_its_consumer() {
    use vitars_shader::ir::Op;
    let Some(dir) = corpus_dir() else { return };
    let f = |w: u64, hi: u32, lo: u32| ((w >> lo) & ((1u64 << (hi - lo + 1)) - 1)) as u32;
    let (mut pairs, mut idx_agree) = (0usize, 0usize);
    let mut bank_map: BTreeMap<(u32, String), usize> = BTreeMap::new();
    let mut disagree: Vec<String> = Vec::new();
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        for shader in [
            vitars_shader::usse::decode_shader(&p),
            vitars_shader::usse::decode_secondary_shader(&p),
        ] {
            for (at, li) in shader.instrs.iter().enumerate() {
                if !matches!(li.op, Op::LoadIndex { .. }) {
                    continue;
                }
                let Some(consumer) = (1..=3usize)
                    .filter_map(|k| shader.instrs.get(at + k))
                    .find(|i| i.group == 0x15)
                else {
                    continue;
                };
                let Some(src0) = consumer.srcs.first() else { continue };
                pairs += 1;
                let dest_field = f(li.raw, 25, 21);
                if dest_field == src0.index as u32 {
                    idx_agree += 1;
                } else if disagree.len() < 8 {
                    disagree.push(format!(
                        "{name} #{at}: load [25:21]={dest_field} but consumer src0 = {:?}[{}] (load raw {:#018x})",
                        src0.bank, src0.index, li.raw
                    ));
                }
                *bank_map.entry((f(li.raw, 34, 33), format!("{:?}", src0.bank))).or_default() += 1;
            }
        }
    }
    println!("\n-- {idx_agree} of {pairs} index loads have [25:21] == the consumer's src0 register --");
    for d in &disagree {
        println!("  {d}");
    }
    println!("-- load [34:33] -> consumer src0 bank --");
    for ((sel, bank), n) in &bank_map {
        println!("  [34:33]={sel} -> {bank:<14} {n}");
    }
}

/// The group-0x14 index load's undecoded variable bits, split by the `(b8,b51)` form flag -
/// what is left unexplained once `[19:18]`/`[17:14]` (source), `[25:21]`/`33` (destination) and
/// `[6:0]` (addend) are accounted for.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn index_load_leftover_bits_by_form() {
    use vitars_shader::ir::Op;
    let Some(dir) = corpus_dir() else { return };
    let f = |w: u64, hi: u32, lo: u32| ((w >> lo) & ((1u64 << (hi - lo + 1)) - 1)) as u32;
    let mut tally: BTreeMap<(u32, u32, u32, u32, u32), usize> = BTreeMap::new();
    for (_, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        for shader in [
            vitars_shader::usse::decode_shader(&p),
            vitars_shader::usse::decode_secondary_shader(&p),
        ] {
            for i in &shader.instrs {
                if !matches!(i.op, Op::LoadIndex { .. }) {
                    continue;
                }
                *tally
                    .entry((f(i.raw, 8, 8), f(i.raw, 51, 51), f(i.raw, 45, 45), f(i.raw, 54, 54), f(i.raw, 34, 34)))
                    .or_default() += 1;
            }
        }
    }
    println!("\n-- index load: (b8,b51) form vs the undecoded b45 / b54 / b34 --");
    for ((b8, b51, b45, b54, b34), n) in &tally {
        println!("  b8={b8} b51={b51} | b45={b45} b54={b54} b34={b34}  {n}");
    }
}

/// Does bit 34 of a group-0x14 index load SELECT A HALF of its source register?
///
/// The closure available is a collision: within one program, two loads with the SAME source
/// register and the SAME addend must fetch the same matrix row for the same bone - so if they
/// exist and feed DIFFERENT destinations, something in the word must tell them apart, and bit
/// 34 is the only field left. If every such collision is resolved by bit 34 and no pair agrees
/// on all four, the bit is a source selector; if collisions survive it, it is not.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn index_load_bit34_resolves_same_source_same_addend_collisions() {
    use vitars_shader::ir::Op;
    let Some(dir) = corpus_dir() else { return };
    let f = |w: u64, hi: u32, lo: u32| ((w >> lo) & ((1u64 << (hi - lo + 1)) - 1)) as u32;
    let (mut collisions, mut split_by_b34, mut unresolved) = (0usize, 0usize, 0usize);
    let mut examples: Vec<String> = Vec::new();
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        for shader in [
            vitars_shader::usse::decode_shader(&p),
            vitars_shader::usse::decode_secondary_shader(&p),
        ] {
            // (source bank, source reg, addend) -> the (bit34, destination) of each load
            let mut groups: BTreeMap<(u32, u32, u32), Vec<(u32, u32)>> = BTreeMap::new();
            for i in &shader.instrs {
                if !matches!(i.op, Op::LoadIndex { .. }) || f(i.raw, 8, 8) != 1 {
                    continue;
                }
                groups
                    .entry((f(i.raw, 19, 18), f(i.raw, 17, 14), f(i.raw, 6, 0)))
                    .or_default()
                    .push((f(i.raw, 34, 34), f(i.raw, 25, 21) | (f(i.raw, 33, 33) << 8)));
            }
            for (k, v) in &groups {
                if v.len() < 2 {
                    continue;
                }
                collisions += 1;
                let b34s: std::collections::BTreeSet<u32> = v.iter().map(|(b, _)| *b).collect();
                if b34s.len() == v.len() {
                    split_by_b34 += 1;
                } else {
                    unresolved += 1;
                    if examples.len() < 6 {
                        examples.push(format!("{name} src bank{}[{}] addend {} -> {v:?}", k.0, k.1, k.2));
                    }
                }
            }
        }
    }
    println!(
        "\n-- (source, addend) collisions among (b8=1) index loads: {collisions} groups, \
         {split_by_b34} told apart by bit 34, {unresolved} NOT --"
    );
    for e in &examples {
        println!("  {e}");
    }
}

/// Is bit 34 of a `b8=1` index load CONSTANT across the three rows of one bone?
///
/// The three loads that share a source register are the three rows of ONE bone
/// (addends 0,1,2), so whatever names the bone cannot change between them. A bit that VARIES
/// inside such a group is therefore not a source-half or bone selector at all.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn index_load_bit34_across_the_rows_of_one_bone() {
    use vitars_shader::ir::Op;
    let Some(dir) = corpus_dir() else { return };
    let f = |w: u64, hi: u32, lo: u32| ((w >> lo) & ((1u64 << (hi - lo + 1)) - 1)) as u32;
    let (mut groups_n, mut varies) = (0usize, 0usize);
    let mut examples: Vec<String> = Vec::new();
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        for shader in [
            vitars_shader::usse::decode_shader(&p),
            vitars_shader::usse::decode_secondary_shader(&p),
        ] {
            let mut groups: BTreeMap<(u32, u32), Vec<(u32, u32)>> = BTreeMap::new();
            for i in &shader.instrs {
                if !matches!(i.op, Op::LoadIndex { .. }) || f(i.raw, 8, 8) != 1 {
                    continue;
                }
                groups
                    .entry((f(i.raw, 19, 18), f(i.raw, 17, 14)))
                    .or_default()
                    .push((f(i.raw, 6, 0), f(i.raw, 34, 34)));
            }
            for (k, v) in &groups {
                if v.len() < 2 {
                    continue;
                }
                groups_n += 1;
                let set: std::collections::BTreeSet<u32> = v.iter().map(|(_, b)| *b).collect();
                if set.len() > 1 {
                    varies += 1;
                    if examples.len() < 6 {
                        examples.push(format!("{name} src bank{}[{}] (addend,b34) {v:?}", k.0, k.1));
                    }
                }
            }
        }
    }
    println!(
        "\n-- bit 34 across the rows of one bone: {groups_n} multi-row groups, \
         bit 34 VARIES inside {varies} of them --"
    );
    for e in &examples {
        println!("  {e}");
    }
}

/// Which reading of a `b8=1` index load's SOURCE names a register an earlier instruction wrote?
///
/// An index load reads a blend index the program packed a few instructions above it, so under
/// the right field reading every source is a register already written IN STREAM ORDER. Two
/// readings are compared: today's (`bank [19:18]`, number `[17:14]`) and the six-bit
/// (`bank` = bit 34, number `[19:14]`). A reading that names unwritten registers is refuted.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn index_load_source_readings_against_what_the_program_wrote() {
    use vitars_shader::ir::{Bank, Op};
    let Some(dir) = corpus_dir() else { return };
    let f = |w: u64, hi: u32, lo: u32| ((w >> lo) & ((1u64 << (hi - lo + 1)) - 1)) as u32;
    // Bank as a small ordinal, so a (bank, register) pair can live in a set.
    let ord = |b: Bank| match b {
        Bank::Temp => 0u8,
        Bank::Output => 1,
        Bank::PrimaryAttr => 2,
        Bank::SecondaryAttr => 3,
        _ => 9,
    };
    let bank4 = |s: u32| match s & 3 {
        0 => 0u8,
        1 => 1,
        2 => 2,
        _ => 3,
    };
    let (mut n, mut ok_old, mut ok_new) = (0usize, 0usize, 0usize);
    let mut bad_new: Vec<String> = Vec::new();
    let mut bad_old: Vec<String> = Vec::new();
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        for shader in [
            vitars_shader::usse::decode_shader(&p),
            vitars_shader::usse::decode_secondary_shader(&p),
        ] {
            // Every (bank ordinal, flat register) an instruction has written so far. A PA
            // register an attribute supplies counts as written from the start, so a PA source
            // is accepted under either reading and only TEMP/OUTPUT test stream order.
            let mut written: std::collections::BTreeSet<(u8, u32)> = Default::default();
            for i in &shader.instrs {
                if matches!(i.op, Op::LoadIndex { .. }) && f(i.raw, 8, 8) == 1 {
                    n += 1;
                    let old = (bank4(f(i.raw, 19, 18)), f(i.raw, 17, 14));
                    let new = (if f(i.raw, 34, 34) == 0 { 0u8 } else { 2 }, f(i.raw, 19, 14));
                    if old.0 == 2 || written.contains(&old) {
                        ok_old += 1;
                    } else if bad_old.len() < 6 {
                        bad_old.push(format!("{name}: OLD bank{}[{}] never written (raw {:#018x})", old.0, old.1, i.raw));
                    }
                    if new.0 == 2 || written.contains(&new) {
                        ok_new += 1;
                    } else if bad_new.len() < 6 {
                        bad_new.push(format!("{name}: SIX-BIT bank{}[{}] never written (raw {:#018x})", new.0, new.1, i.raw));
                    }
                }
                if let Some(d) = i.dest {
                    for c in 0..4usize {
                        if i.write_mask[c] {
                            written.insert((ord(d.bank), d.index as u32 + c as u32));
                        }
                    }
                }
            }
        }
    }
    println!(
        "
-- {n} b8=1 index loads: source already written under the OLD reading {ok_old},          under the SIX-BIT reading {ok_new} --"
    );
    for b in &bad_old {
        println!("  {b}");
    }
    for b in &bad_new {
        println!("  {b}");
    }
}

/// Which reading of a group-0x08 PACK's source register names one an earlier instruction wrote?
///
/// The source is decoded as an R6 number `[13:8]` scaled by two, so it can only name EVEN
/// registers and the component selector reaches the odd halves. A football title's blend-index
/// extraction says otherwise: two identical `PackIntCopy` words differ only in bits 8 and 7,
/// and the one with bit 7 set must read `r[17]` - a register the R6 reading cannot name at all
/// (it decodes it as `r[16]`, which nothing in the program has written).
///
/// This asks the whole corpus which reading survives: the R6 one, or a seven-bit `[13:7]`
/// register number. Only TEMP and OUTPUT sources test anything - a PA register an attribute
/// supplies is written from the start under either reading.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn pack_source_readings_against_what_the_program_wrote() {
    use vitars_shader::ir::Bank;
    let Some(dir) = corpus_dir() else { return };
    let f = |w: u64, hi: u32, lo: u32| ((w >> lo) & ((1u64 << (hi - lo + 1)) - 1)) as u32;
    let ord = |b: Bank| match b {
        Bank::Temp => 0u8,
        Bank::Output => 1,
        Bank::PrimaryAttr => 2,
        Bank::SecondaryAttr => 3,
        _ => 9,
    };
    let (mut n, mut ok_r6, mut ok_r7, mut bit7_set) = (0usize, 0usize, 0usize, 0usize);
    let mut bad_r6: Vec<String> = Vec::new();
    let mut bad_r7: Vec<String> = Vec::new();
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        for shader in [
            vitars_shader::usse::decode_shader(&p),
            vitars_shader::usse::decode_secondary_shader(&p),
        ] {
            let mut written: std::collections::BTreeSet<(u8, u32)> = Default::default();
            for i in &shader.instrs {
                // Only the wired pack group, only a plain register source (no extension row),
                // and only the source formats where bit 7 is not already the component's high
                // bit (`src_fmt == 6`).
                if i.group == 0x08 && f(i.raw, 49, 49) == 0 && f(i.raw, 43, 41) != 6
                    && let Some(s) = i.srcs.first()
                        && matches!(s.bank, Bank::Temp | Bank::Output) {
                            n += 1;
                            if f(i.raw, 7, 7) == 1 {
                                bit7_set += 1;
                            }
                            let b = ord(s.bank);
                            let r6 = s.index as u32;
                            let r7 = f(i.raw, 13, 7);
                            if written.contains(&(b, r6)) {
                                ok_r6 += 1;
                            } else if bad_r6.len() < 6 {
                                bad_r6.push(format!("{name}: R6 bank{b}[{r6}] unwritten (raw {:#018x})", i.raw));
                            }
                            if written.contains(&(b, r7)) {
                                ok_r7 += 1;
                            } else if bad_r7.len() < 6 {
                                bad_r7.push(format!("{name}: R7 bank{b}[{r7}] unwritten (raw {:#018x})", i.raw));
                            }
                        }
                if let Some(d) = i.dest {
                    for c in 0..4usize {
                        if i.write_mask[c] {
                            written.insert((ord(d.bank), d.index as u32 + c as u32));
                        }
                    }
                }
            }
        }
    }
    println!(
        "\n-- {n} pack sources in TEMP/OUTPUT ({bit7_set} with bit 7 set): already written under \
         the R6 reading {ok_r6}, under the seven-bit [13:7] reading {ok_r7} --"
    );
    for b in bad_r6.iter().chain(bad_r7.iter()) {
        println!("  {b}");
    }
}

/// Bits 1 and 7 of a group-0x08 PACK with a plain register source, split by source format -
/// the two candidates for comp0's HIGH selector bit.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn pack_comp0_high_bit_candidates_by_source_format() {
    let Some(dir) = corpus_dir() else { return };
    let f = |w: u64, hi: u32, lo: u32| ((w >> lo) & ((1u64 << (hi - lo + 1)) - 1)) as u32;
    let mut tally: BTreeMap<(u32, u32, u32), usize> = BTreeMap::new();
    for (_, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        for shader in [
            vitars_shader::usse::decode_shader(&p),
            vitars_shader::usse::decode_secondary_shader(&p),
        ] {
            for i in &shader.instrs {
                if i.group == 0x08 && f(i.raw, 49, 49) == 0 {
                    *tally
                        .entry((f(i.raw, 43, 41), f(i.raw, 1, 1), f(i.raw, 7, 7)))
                        .or_default() += 1;
                }
            }
        }
    }
    println!("\n-- pack (src_fmt, bit1, bit7) --");
    for ((fmt, b1, b7), n) in &tally {
        println!("  src_fmt={fmt} bit1={b1} bit7={b7}  {n}");
    }
}

/// The content hash of every blob that carries a `b8=1` index load - the SKINNING programs, in
/// the form a live run's `gxp pair <key>: vprog hash <h>` line names them by.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn hashes_of_every_blob_that_skins() {
    use vitars_shader::ir::Op;
    let Some(dir) = corpus_dir() else { return };
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        let n = vitars_shader::usse::decode_shader(&p)
            .instrs
            .iter()
            .filter(|i| matches!(i.op, Op::LoadIndex { .. }) && (i.raw >> 8) & 1 == 1)
            .count();
        if n > 0 {
            println!("{:016x}  {name}  {n} index loads", p.hash);
        }
    }
}

/// Do the `b8=1` index loads of ONE program agree on bit 34?
///
/// If a program mixes the two values, whatever bit 34 selects is a per-LOAD property; if every
/// program is uniform in it, it is a per-PROGRAM one, and a global arm over the whole title is
/// a fair test of what the factor should be.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn index_load_bit34_within_one_program() {
    use vitars_shader::ir::Op;
    let Some(dir) = corpus_dir() else { return };
    let (mut uniform0, mut uniform1, mut mixed) = (0usize, 0usize, 0usize);
    let mut examples: Vec<String> = Vec::new();
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        let mut seen = [false; 2];
        for shader in [
            vitars_shader::usse::decode_shader(&p),
            vitars_shader::usse::decode_secondary_shader(&p),
        ] {
            for i in &shader.instrs {
                if matches!(i.op, Op::LoadIndex { .. }) && (i.raw >> 8) & 1 == 1 {
                    seen[((i.raw >> 34) & 1) as usize] = true;
                }
            }
        }
        match seen {
            [true, true] => {
                mixed += 1;
                if examples.len() < 6 {
                    examples.push(name.clone());
                }
            }
            [true, false] => uniform0 += 1,
            [false, true] => uniform1 += 1,
            _ => {}
        }
    }
    println!(
        "\n-- programs with b8=1 index loads: {uniform0} all bit34=0, {uniform1} all bit34=1, \
         {mixed} MIXED --"
    );
    for e in &examples {
        println!("  mixed: {e}");
    }
}

/// The `b8=1` index loads of the programs whose bit 34 is SET, printed with what the two
/// readings of that bit would name and whether an earlier instruction wrote it.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn index_loads_of_the_bit34_set_programs() {
    use vitars_shader::ir::{Bank, Op};
    let Some(dir) = corpus_dir() else { return };
    let f = |w: u64, hi: u32, lo: u32| ((w >> lo) & ((1u64 << (hi - lo + 1)) - 1)) as u32;
    let ord = |b: Bank| match b {
        Bank::Temp => 0u8,
        Bank::Output => 1,
        Bank::PrimaryAttr => 2,
        Bank::SecondaryAttr => 3,
        _ => 9,
    };
    let mut shown = 0usize;
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        let shader = vitars_shader::usse::decode_shader(&p);
        if !shader
            .instrs
            .iter()
            .any(|i| matches!(i.op, Op::LoadIndex { .. }) && (i.raw >> 8) & 1 == 1 && (i.raw >> 34) & 1 == 1)
        {
            continue;
        }
        if shown >= 3 {
            continue;
        }
        shown += 1;
        println!("\n== {name} (declared pa_regs {})", p.primary_reg_count);
        let mut written: std::collections::BTreeSet<(u8, u32)> = Default::default();
        for i in &shader.instrs {
            if matches!(i.op, Op::LoadIndex { .. }) && (i.raw >> 8) & 1 == 1 {
                let n = f(i.raw, 19, 14);
                println!(
                    "   raw {:#018x} src n={n} as PA written={} as TEMP written={} addend={}",
                    i.raw,
                    written.contains(&(2, n)),
                    written.contains(&(0, n)),
                    f(i.raw, 6, 0)
                );
            }
            if let Some(d) = i.dest {
                for c in 0..4usize {
                    if i.write_mask[c] {
                        written.insert((ord(d.bank), d.index as u32 + c as u32));
                    }
                }
            }
        }
    }
}

/// The set of ADDENDS the `b8=1` index loads of one program use for ONE source register - the
/// rows of one bone's matrix, and therefore the STRIDE between bones.
///
/// A bone's matrix is a run of consecutive float4 rows, so the loads that share a source
/// register are that run, and the number of them is how far the NEXT bone's matrix starts. If
/// every group is exactly `{0, 1, ..., n-1}` the stride is readable off the program itself
/// rather than assumed.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn index_load_addend_sets_per_source() {
    use vitars_shader::ir::Op;
    let Some(dir) = corpus_dir() else { return };
    let f = |w: u64, hi: u32, lo: u32| ((w >> lo) & ((1u64 << (hi - lo + 1)) - 1)) as u32;
    let mut shapes: BTreeMap<String, usize> = BTreeMap::new();
    for (_, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        for shader in [
            vitars_shader::usse::decode_shader(&p),
            vitars_shader::usse::decode_secondary_shader(&p),
        ] {
            let mut groups: BTreeMap<(u32, u32), std::collections::BTreeSet<u32>> = BTreeMap::new();
            for i in &shader.instrs {
                if matches!(i.op, Op::LoadIndex { .. }) && f(i.raw, 8, 8) == 1 {
                    groups
                        .entry((f(i.raw, 34, 34), f(i.raw, 19, 14)))
                        .or_default()
                        .insert(f(i.raw, 6, 0));
                }
            }
            for set in groups.values() {
                let v: Vec<u32> = set.iter().copied().collect();
                *shapes.entry(format!("{v:?}")).or_default() += 1;
            }
        }
    }
    println!("\n-- addend sets per (source bank, source register), b8=1 loads --");
    for (shape, n) in &shapes {
        println!("  {shape}  x{n}");
    }
}

/// The MAXIMUM addend any `b8=1` index load of a program uses, per program - the candidate
/// for the stride between one index's block of rows and the next.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn index_load_max_addend_per_program() {
    use vitars_shader::ir::Op;
    let Some(dir) = corpus_dir() else { return };
    let mut tally: BTreeMap<u32, usize> = BTreeMap::new();
    let mut odd: Vec<String> = Vec::new();
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        let mut max: Option<u32> = None;
        for shader in [
            vitars_shader::usse::decode_shader(&p),
            vitars_shader::usse::decode_secondary_shader(&p),
        ] {
            for i in &shader.instrs {
                if matches!(i.op, Op::LoadIndex { .. }) && (i.raw >> 8) & 1 == 1 {
                    let a = (i.raw & 0x7f) as u32;
                    max = Some(max.map_or(a, |m: u32| m.max(a)));
                }
            }
        }
        if let Some(m) = max {
            *tally.entry(m).or_default() += 1;
            if m != 2 && odd.len() < 8 {
                odd.push(format!("{name}: max addend {m}"));
            }
        }
    }
    println!("\n-- max addend per program (b8=1 loads) --");
    for (m, n) in &tally {
        println!("  max {m}: {n} programs");
    }
    for o in &odd {
        println!("  {o}");
    }
}

/// >>> WHAT A COLOUR-NO-OP MEMO MISS COSTS, AND WHAT THE BLOB-ONLY PREAMBLE WAS OF IT.
///
/// # Why this is a test and not a browser arm
/// The fold was the largest single CPU item in a frame on a baseball title (`key` 62% of
/// `prepare`, `colour-fold` 5-11 ms) and TWO attempts to make it cheaper were reverted for
/// aiming at the wrong half. The census that finally named the halves
/// (`EncodeWork::fold_asks`) says the per-draw BYTE HASH reads **128-144 bytes an ask** and
/// that the asks MISS about 8 times a frame at gameplay - so the cost is a miss, and a miss
/// used to run `recompile_fragment`: a full USSE decode AND a full WGSL emission.
///
/// Proving that by running the browser twice costs an hour a pair of arms and compares two
/// windows that are never quite the same scene. This measures the thing itself, on the real
/// blobs, in seconds - and it is an A/B on ONE build, which a cross-session millisecond
/// comparison is not [[vitaslop-compare-against-the-same-build-twice]].
///
/// It PRINTS rather than asserts a speed-up: a timing threshold in a test suite is a flake on
/// a busy machine, and the number wanted here is the RATIO, which the reader can see.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn what_a_colour_fold_memo_miss_costs_with_and_without_the_prepared_program() {
    use std::time::Instant;
    use vitars_shader::fold::{
        fragment_colour_terms, fragment_colour_terms_prepared, DrawUniforms, FoldProgram,
    };
    let Some(dir) = corpus_dir() else { return };

    // The eligible programs are the only ones that reach the fold at all - everything else is
    // short-circuited by level one and pays none of this.
    let eligible: Vec<(String, Vec<u8>)> = blobs(&dir)
        .into_iter()
        .filter(|(_, b)| matches!(Program::parse(b).map(|p| p.kind), Ok(ProgramKind::Fragment)))
        .filter(|(_, b)| FoldProgram::prepare(b).is_some())
        .collect();
    if eligible.is_empty() {
        println!("  NO ELIGIBLE PROGRAM in this corpus - this run proves nothing either way");
        return;
    }

    let block = vec![0u8; 1024];
    let windows: Vec<(u32, &[u8])> = (0..4).map(|k| (0x1000_0000 + k * 0x1000, &block[..])).collect();
    let u = DrawUniforms { frag_sa: &block, windows: &windows };

    // Enough repeats that one program's answer is not a single clock tick. A MISS is what is
    // being priced, so the OLD path runs end to end every time - that is exactly what it did.
    const REPS: u32 = 20;
    let (mut old_ns, mut new_ns, mut prep_ns) = (0u128, 0u128, 0u128);
    let mut checked = 0usize;
    let mut disagreed: Vec<String> = Vec::new();

    for (name, bytes) in &eligible {
        // OLD: everything per miss.
        let t = Instant::now();
        let mut old_last = None;
        for _ in 0..REPS {
            old_last = fragment_colour_terms(bytes, &u);
        }
        old_ns += t.elapsed().as_nanos();

        // NEW: the blob-only preamble ONCE (which is what the renderer's per-blob memo holds),
        // then the per-draw evaluation per miss.
        let t = Instant::now();
        let fp = FoldProgram::prepare(bytes).expect("filtered to the eligible above");
        prep_ns += t.elapsed().as_nanos();
        let t = Instant::now();
        let mut new_last = None;
        for _ in 0..REPS {
            new_last = fragment_colour_terms_prepared(&fp, &u, &mut None);
        }
        new_ns += t.elapsed().as_nanos();

        // >>> AND THE ANSWERS MUST BE IDENTICAL. That is the whole claim of the split: it moves
        // work, it does not change a verdict. A speed-up that came with a different answer
        // would be a regression wearing a benchmark's clothes.
        checked += 1;
        if format!("{old_last:?}") != format!("{new_last:?}") {
            disagreed.push(format!("{name}: old {old_last:?} vs prepared {new_last:?}"));
        }
    }

    let per = |n: u128| n as f64 / (eligible.len() as f64 * REPS as f64) / 1000.0;
    println!(
        "-- a colour-fold MISS over {} eligible programs x{REPS}: OLD {:.1} us, PREPARED {:.1} us \
         (+{:.1} us ONCE per blob) = {:.1}x --",
        eligible.len(),
        per(old_ns),
        per(new_ns),
        prep_ns as f64 / eligible.len() as f64 / 1000.0,
        per(old_ns) / per(new_ns).max(1e-9),
    );
    for d in &disagreed {
        println!("  DISAGREED {d}");
    }
    assert!(
        disagreed.is_empty(),
        "{} of {checked} programs fold to a DIFFERENT answer through the prepared path - the \
         split was supposed to move work, not change a verdict",
        disagreed.len()
    );
}

#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn the_colour_no_op_fold_over_every_eligible_program() {
    use vitars_shader::fold::{
        fragment_can_be_identity, fragment_colour_is_destination, fragment_colour_terms, DrawUniforms,
    };
    let Some(dir) = corpus_dir() else { return };
    let (mut frags, mut eligible) = (0usize, 0usize);
    let mut shapes: BTreeMap<String, usize> = BTreeMap::new();
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        if p.kind != ProgramKind::Fragment {
            continue;
        }
        frags += 1;
        let can = fragment_can_be_identity(&bytes);
        if can {
            eligible += 1;
        }
        // Two blocks, neither of which needs a running game: all ZEROS, and all f16 ONES. A
        // window at four plausible base addresses, because the base is what the program's own
        // pointer register is seeded with and a wrong one simply leaves the loads unknown -
        // which is the conservative direction.
        for (label, fill) in [("zeros", 0u8), ("f16 ones", 0x3c)] {
            let mut block = vec![0u8; 1024];
            if fill != 0 {
                for (i, b) in block.iter_mut().enumerate() {
                    *b = if i % 2 == 1 { fill } else { 0 };
                }
            }
            let windows: Vec<(u32, &[u8])> =
                (0..4).map(|k| (0x1000_0000 + k * 0x1000, &block[..])).collect();
            let u = DrawUniforms { frag_sa: &block, windows: &windows };
            let verdict = fragment_colour_is_destination(&bytes, &u);
            assert!(
                !verdict || can,
                "{name}: folded to the identity under {label} but is not reported ELIGIBLE - the                  renderer short-circuits on eligibility, so such a program would never be asked"
            );
            if !can {
                continue;
            }
            let show = |v: [Option<f32>; 4]| {
                v.iter()
                    .map(|c| c.map_or_else(|| "?".into(), |x| format!("{x}")))
                    .collect::<Vec<String>>()
                    .join(",")
            };
            let shape = match fragment_colour_terms(&bytes, &u) {
                Some((g, f)) => format!("{label}: G=[{}] F=[{}]{}", show(g), show(f), if verdict { "  ELIDED" } else { "" }),
                None => format!("{label}: refused (not linear / control flow this fold does not model)"),
            };
            *shapes.entry(shape).or_default() += 1;
        }
    }
    println!("
-- colour-no-op fold over {frags} fragment blobs: {eligible} could EVER be an identity --");
    for (shape, n) in &shapes {
        println!("  {n:<4} {shape}");
    }
}

/// Write ONE linked WGSL module per FRAGMENT blob to `VITARS_GXP_WGSL_OUT` - the first vertex
/// in the corpus that links with it, which is enough for any question about the FRAGMENT entry.
///
/// # What this is for: the only Tint check that does not cost a play session
/// naga accepts WGSL that Tint refuses, and the difference is not academic - a `dpdx` in
/// non-uniform control flow compiles on the desktop and kills the browser's run worker
/// [[vitaslop-tint-rejects-what-naga-accepts]]. The corpus tests validate with naga, and the only
/// other Tint in reach is a whole browser replay of the title that binds the pair. This writes
/// every module to disk in a second, so a directory of them can be handed to Chrome's own
/// `createShaderModule` - one page, one device, `createShaderModule` per file and the
/// compilation info read back - and every emitted module checked at once, whether or not any
/// playbook reaches the draw that uses it.
///
/// The vertex is whichever one links, so the VERTEX entry in these files is not necessarily one
/// the title ever pairs with that fragment. That is deliberate and stated: this answers questions
/// about the fragment entry, and a pair a title really draws is `print_linked_pair_wgsl`.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS + VITARS_GXP_WGSL_OUT"]
fn write_every_linked_pair_wgsl() {
    let Some(dir) = corpus_dir() else { return };
    let Some(out) = std::env::var_os("VITARS_GXP_WGSL_OUT") else {
        println!("set VITARS_GXP_WGSL_OUT to a directory");
        return;
    };
    let out = PathBuf::from(out);
    std::fs::create_dir_all(&out).expect("create the output directory");
    let all = blobs(&dir);
    let verts: Vec<_> = all
        .iter()
        .filter(|(_, b)| matches!(Program::parse(b).map(|p| p.kind), Ok(ProgramKind::Vertex)))
        .collect();
    let (mut wrote, mut unlinkable) = (0usize, 0usize);
    for (fname, fb) in &all {
        if !matches!(Program::parse(fb).map(|p| p.kind), Ok(ProgramKind::Fragment)) {
            continue;
        }
        let linked = verts.iter().find_map(|(vn, vb)| link_programs(vb, fb).ok().map(|l| (vn, l)));
        match linked {
            Some((vn, l)) => {
                let path = out.join(format!("{fname}.wgsl"));
                std::fs::write(&path, format!("// {fname} linked with {vn}\n{}", l.wgsl))
                    .expect("write the module");
                wrote += 1;
            }
            None => {
                unlinkable += 1;
                println!("  no vertex in this corpus links with {fname}");
            }
        }
    }
    println!("\n-- wrote {wrote} linked modules to {}; {unlinkable} fragment blobs link with no vertex here --", out.display());
}

/// Which +0x78 entries name a container index that is NOT a guest-bindable uniform buffer?
///
/// # The question, and why the answer is a defect rather than a curiosity
/// `Container`'s own doc gives the format's fixed numbering: **0..13 are the ordinary uniform
/// buffers, 14 the DEFAULT uniform buffer, 15 TEXTURE, 16 LITERAL, 17 SCRATCH, 18 THREAD,
/// 19 DATA**. `sceGxmSet{Vertex,Fragment}UniformBuffer` takes an index in 0..13 - the runtime's
/// `MAX_UNIFORM_BUFFERS` - so an entry naming 15 or above names a block the DRIVER owns and the
/// guest cannot bind. A window resolved for one can therefore NEVER be fed: the capture reads
/// the guest's binding table at that index, finds nothing, withholds every window the program
/// has and drops the draw, for the whole life of the title.
///
/// `sa_uniform_buffers` already applies this rule (`if buffer_index >= 14 { continue }`, with
/// the comment "14 upward are the default buffer and the driver's own blocks").
/// `resolve_mem_windows` does not, which is the disagreement this measures.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn which_plus_78_entries_name_a_driver_block_not_a_guest_buffer() {
    let Some(dir) = corpus_dir() else {
        eprintln!("VITARS_GXP_CORPUS not set - nothing to analyse");
        return;
    };
    let name_of = |i: u32| match i {
        0..=13 => "ordinary uniform buffer",
        14 => "DEFAULT uniform buffer",
        15 => "TEXTURE (driver)",
        16 => "LITERAL (driver)",
        17 => "SCRATCH (driver)",
        18 => "THREAD (driver)",
        19 => "DATA (driver)",
        _ => "UNKNOWN",
    };
    let mut by_index: BTreeMap<u32, Vec<String>> = BTreeMap::new();
    let (mut parsed, mut with_windows) = (0usize, 0usize);
    for (name, bytes) in blobs(&dir) {
        let kind = if name.starts_with("frag") { ProgramKind::Fragment } else { ProgramKind::Vertex };
        let Ok(p) = Program::parse(&bytes) else { continue };
        parsed += 1;
        let windows = match kind {
            ProgramKind::Vertex => vitars_shader::mem_windows_for_vertex_blob(&bytes),
            ProgramKind::Fragment => vitars_shader::mem_windows_for_fragment_blob(&bytes),
        };
        if windows.is_empty() {
            continue;
        }
        with_windows += 1;
        for w in &windows {
            if w.buffer_index <= 14 {
                continue;
            }
            // Everything a fix would need to know, per offending window.
            let has_container = p.containers.iter().any(|c| u32::from(c.index) == w.buffer_index);
            by_index.entry(w.buffer_index).or_default().push(format!(
                "{name}: buffer {} = {}, {} bytes at sa[{}] (+{}), container present: {}, \
                 literals declared: {}, this blob's other windows: {:?}",
                w.buffer_index,
                name_of(w.buffer_index),
                w.bytes,
                w.base_sa,
                w.base_offset,
                has_container,
                p.literals.len(),
                windows.iter().map(|o| o.buffer_index).collect::<Vec<_>>()
            ));
        }
    }
    println!(
        "{parsed} blobs parsed, {with_windows} resolve at least one memory window.",
    );
    if by_index.is_empty() {
        println!("NONE of them names a driver block - every window is a guest-bindable buffer.");
        return;
    }
    let total: usize = by_index.values().map(|v| v.len()).sum();
    println!("{total} window(s) name a DRIVER block, which the guest cannot bind:");
    for (index, rows) in &by_index {
        println!("  index {index} ({}) - {} window(s)", name_of(*index), rows.len());
        for r in rows {
            println!("    {r}");
        }
    }
}

/// Everything a +0x78 entry naming a DRIVER block needs, for one named blob: the container
/// table, the raw +0x78 entries, the literal table, and every memory load with the SA register
/// it chases. `PROBE_BLOB=<stem>`.
///
/// # Why raw bytes and not a verdict
/// Two readings explain a window on container 16 equally well from the resolved form alone -
/// the driver really does hand the program a pointer to its own literal pool, or the +0x78
/// field this code reads as a buffer index is something else in these blobs. Only the entries
/// themselves, beside what the code loads through the register they place, separate them.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn probe_a_driver_block_binding() {
    let Some(dir) = corpus_dir() else { return };
    let want = std::env::var("PROBE_BLOB").unwrap_or_default();
    if want.is_empty() {
        eprintln!("set PROBE_BLOB=<file stem or content hash>");
        return;
    }
    for (name, bytes) in blobs(&dir) {
        if !blob_matches(&name, &bytes, &want) {
            continue;
        }
        let Ok(p) = Program::parse(&bytes) else {
            println!("{name}: PARSE FAILED");
            continue;
        };
        println!("\n===== {name} ({:?}) temp_regs {} default_uniform_regs {}",
            p.kind, p.temp_reg_count, p.default_uniform_regs);
        for c in &p.containers {
            println!("  container {:2} base_sa {:3} size_regs {:3}", c.index, c.base_sa, c.size_regs);
        }
        for b in &p.uniform_buffer_bindings {
            println!("  +0x78 entry: buffer_index {:2} data_slot {:2}", b.buffer_index, b.data_slot);
        }
        for pm in &p.parameters {
            println!("  param {:?} resource_index {} array_size {} name {:?}",
                pm.category, pm.resource_index, pm.array_size, pm.name);
        }
        println!("  literals ({}):", p.literals.len());
        for (reg, v) in &p.literals {
            println!("    sa[{reg}] = {v:#010x} ({})", f32::from_bits(*v));
        }
        for (reg, unit) in &p.texture_control {
            println!("  texture control sa[{reg}] -> unit {unit}");
        }
        // >>> THE SAME TWO DECODES `mem_windows_for_blob` RESOLVES AGAINST, not a recompiled
        // shader. The recompile REWRITES loads, so printing its instructions answers a
        // different question than the one the window resolution asked - and answering the
        // wrong one here read as "nothing loads through that pointer" when something does.
        let primary = vitars_shader::usse::decode_shader(&p);
        let secondary = vitars_shader::usse::decode_secondary_shader(&p);
        for (label, sh) in [("PRIMARY", &primary), ("SECONDARY", &secondary)] {
            for i in &sh.instrs {
                if let Op::MemLoad { elements, offset_bytes } = i.op {
                    println!(
                        "  {label} MemLoad ptr {:?} elements {elements} offset {offset_bytes} extra_srcs {} -> {:?}",
                        i.srcs.first().map(|s| (s.bank, s.index)),
                        i.srcs.len().saturating_sub(1),
                        i.dest.as_ref().map(|d| (d.bank, d.index))
                    );
                }
            }
        }
        for w in match p.kind {
            ProgramKind::Fragment => vitars_shader::mem_windows_for_fragment_blob(&bytes),
            ProgramKind::Vertex => vitars_shader::mem_windows_for_vertex_blob(&bytes),
        } {
            println!("  RESOLVED WINDOW {w:?}");
        }
    }
}

/// WHICH INDEX-REGISTER SCALE LANDS AN INDEXED SA READ ON A REGISTER THE PROGRAM POPULATES?
///
/// The index register counts REGISTER PAIRS (`idx = (src + addend) * 2`) on the evidence of one
/// title's corner table; a football title's CROWD needs 1, and both cannot be right. The
/// question is decidable without a render: an indexed read of `sa[idx + base]` can only be
/// meaningful if the register it names is one the driver actually loads - a container LITERAL,
/// a uniform register, or one a memory-window load fills. A scale that puts every reachable
/// index ABOVE everything the program declares is reading uninitialised scratch, which no
/// shipped shader does on purpose.
///
/// Prints, per program: the addend, the read's base, the literal register span, the uniform
/// register count, and where scale 1 and scale 2 land for `src = 0`.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn which_index_scale_lands_inside_the_declared_layout() {
    use vitars_shader::ir::{Bank, Op};
    let Some(dir) = corpus_dir() else { return };
    let (mut n, mut ok1, mut ok2) = (0usize, 0usize, 0usize);
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        let lit_lo = p.literals.iter().map(|(r, _)| *r).min();
        let lit_hi = p.literals.iter().map(|(r, _)| *r).max();
        let uni = p.secondary_reg_count as u32;
        for shader in [
            vitars_shader::usse::decode_shader(&p),
            vitars_shader::usse::decode_secondary_shader(&p),
        ] {
            let mut pending: Option<i32> = None;
            let mut load_word = 0u64;
            for i in &shader.instrs {
                if let Op::LoadIndex { addend, to_index: true, .. } = i.op {
                    pending = Some(addend);
                    load_word = i.raw;
                    continue;
                }
                let Some(addend) = pending else { continue };
                let Some(src) = i.srcs.iter().find(|o| o.bank == Bank::Indexed) else { continue };
                let base = vitars_shader::ir::indexed_offset(src.index);
                let sub = vitars_shader::ir::indexed_sub_bank(src.index);
                if sub != Bank::SecondaryAttr {
                    continue;
                }
                // The load-index WORD and the consuming GROUP too: a scale that differs between
                // programs has to be carried by something, and those are the places to look.
                print!("  load {load_word:#018x} reader grp {:#04x} number {}", i.group, src.index);
                let (s1, s2) = (addend + base as i32, addend * 2 + base as i32);
                let inside = |v: i32| {
                    v >= 0
                        && (lit_lo.is_some_and(|lo| v as u32 >= lo && v as u32 <= lit_hi.unwrap_or(0))
                            || (v as u32) < uni)
                };
                n += 1;
                ok1 += usize::from(inside(s1));
                ok2 += usize::from(inside(s2));
                println!(
                    "  {name}: addend {addend} base {base} literals {:?}..{:?} uniform_regs {uni} -> scale1 sa[{s1}] {} | scale2 sa[{s2}] {}",
                    lit_lo, lit_hi,
                    if inside(s1) { "INSIDE" } else { "outside" },
                    if inside(s2) { "INSIDE" } else { "outside" },
                );
                // EVERY reader of this load, not only the first: one load read through two
                // groups of different field widths is the comparison that settles the scale.
            }
        }
    }
    println!("
-- {n} indexed SA reads: scale 1 lands inside on {ok1}, scale 2 on {ok2} --");
}

/// EVERY INDEXED SA READ MUST NAME A REGISTER THE PROGRAM POPULATES. A GUARD, NOT A CENSUS.
///
/// This is the invariant the index-register decode broke, and it is checkable without a render,
/// without a game and without hardware: an indexed read of `sa[idx + base]` is meaningful only
/// if some index the program can produce names a register the driver actually loads - a
/// container LITERAL, a uniform, or one a memory-window load fills. When the SOURCE field was
/// read as four bits under a hardcoded bank, and again when the index was scaled by two, the
/// reachable range sat entirely ABOVE everything the program declares, which on hardware is
/// uninitialised scratch [[vitaslop-an-unwritten-sa-register-is-uninitialised-scratch]] and on
/// screen was a stadium of collapsed crowd sprites.
///
/// A title taking a whole session to surface that is the failure mode this test exists to end:
/// the corpus knows the answer in a second. Skipped (not failed) when no corpus is configured,
/// like every other test here.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn every_indexed_sa_read_names_a_register_the_program_populates() {
    use vitars_shader::ir::{Bank, Op};
    let Some(dir) = corpus_dir() else { return };
    let scale = vitars_shader::module::index_register_scale();
    let mut bad: Vec<String> = Vec::new();
    let mut checked = 0usize;
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        let lit_lo = p.literals.iter().map(|(r, _)| *r).min();
        let lit_hi = p.literals.iter().map(|(r, _)| *r).max();
        let uni = p.secondary_reg_count as u32;
        for shader in [
            vitars_shader::usse::decode_shader(&p),
            vitars_shader::usse::decode_secondary_shader(&p),
        ] {
            let mut pending: Option<i32> = None;
            for i in &shader.instrs {
                if let Op::LoadIndex { addend, to_index: true, .. } = i.op {
                    pending = Some(addend);
                    continue;
                }
                let Some(addend) = pending else { continue };
                let Some(src) = i.srcs.iter().find(|o| o.bank == Bank::Indexed) else { continue };
                if vitars_shader::ir::indexed_sub_bank(src.index) != Bank::SecondaryAttr {
                    continue;
                }
                let base = vitars_shader::ir::indexed_offset(src.index) as i32;
                // The READING operand's pair scale too (`ir::indexed_index_scale`): a six-bit
                // field counts register pairs, a seven-bit one single registers.
                let scale = scale * vitars_shader::ir::indexed_index_scale(src);
                // The index the program produces is not known statically, so the test asks the
                // weakest honest question: does the read land inside the layout for ANY index
                // the register file can hold? A reading that fails even that is reading nothing.
                let reachable = (0..=127i32).any(|src_v| {
                    let at = (src_v + addend) * scale + base;
                    at >= 0
                        && (lit_lo.is_some_and(|lo| at as u32 >= lo && at as u32 <= lit_hi.unwrap_or(0))
                            || (at as u32) < uni)
                });
                checked += 1;
                if !reachable {
                    bad.push(format!(
                        "{name}: indexed sa read base {base} addend {addend} scale {scale} reaches                          nothing the program declares (literals {lit_lo:?}..{lit_hi:?}, uniform regs {uni})"
                    ));
                }
                pending = None;
            }
        }
    }
    assert!(bad.is_empty(), "{checked} indexed SA reads checked, {} unreachable:
  {}", bad.len(), bad.join("
  "));
    println!("-- {checked} indexed SA reads, every one reaches the declared layout at scale {scale} --");
}

/// THE BLAST RADIUS of reading an index load's SOURCE as six bits under bit 34's bank: how many
/// index-register loads does it MOVE, and in which programs?
///
/// The old reading took four bits and hardcoded the PrimaryAttr bank, so the two agree wherever
/// bits [19:18] are 0 and bit 34 is 1 - which is every word the decode tests pin. A word with
/// bit 34 CLEAR names a temporary register instead, and that is the entire set this changes.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn which_index_loads_the_six_bit_source_reading_moves() {
    use vitars_shader::ir::Op;
    let Some(dir) = corpus_dir() else { return };
    let f = |w: u64, hi: u32, lo: u32| ((w >> lo) & ((1u64 << (hi - lo + 1)) - 1)) as u32;
    let (mut total, mut moved) = (0usize, 0usize);
    let mut names: Vec<String> = Vec::new();
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        for shader in [
            vitars_shader::usse::decode_shader(&p),
            vitars_shader::usse::decode_secondary_shader(&p),
        ] {
            for i in &shader.instrs {
                if !matches!(i.op, Op::LoadIndex { to_index: true, .. }) {
                    continue;
                }
                total += 1;
                let same_bank = f(i.raw, 34, 34) == 1;
                let same_number = f(i.raw, 19, 18) == 0;
                if !(same_bank && same_number) {
                    moved += 1;
                    if !names.contains(&name) {
                        names.push(name.clone());
                    }
                }
            }
        }
    }
    println!(
        "
-- {total} index-register loads, {moved} MOVED by the six-bit reading, in {} program(s): {:?} --",
        names.len(),
        names
    );
}

/// **WHERE THE SHADER PIPELINE'S CPU TIME GOES, PER PROGRAM, OVER THE WHOLE CORPUS.**
///
/// The pipeline runs once per program rather than once per draw, but "once" happens while a
/// title is drawing - which is why it shows up as a HITCH rather than as a frame rate, and why
/// a mean over a session hides it entirely.
///
/// # Why measure this at all, when the notes say the compile cost is the backend
///
/// They do, and that is the point: `shader-compile-cost-is-the-backend-not-the-parse` says the
/// expensive half is the WGSL compiler, not our parse. That claim has never been checked with a
/// number on OUR half - it was inferred from where the wall clock went - and "our half is small"
/// is exactly the kind of belief that quietly stops being true. This prints our half's
/// distribution so the next person can compare it against the backend's rather than assume.
///
/// # What it deliberately does NOT do
///
/// It does not rank programs by emitted operation COUNT as a stand-in for GPU cost.
/// `operator-count-is-not-browser-time` and `desktop-cannot-price-a-count-win` are both
/// measured refutations of that substitution, and a census that made it would read as a
/// performance finding while measuring nothing.
///
/// It also prints p50/p90/MAX rather than a mean: a mean cannot see the hitch, and the hitch is
/// the whole phenomenon (`a-mean-cannot-see-a-dip-fuel-names-its-owner`).
///
/// ```text
/// VITARS_GXP_CORPUS=<dir> cargo test --release -p vitars-shader \
///   --test corpus -- --ignored --nocapture where_the_shader_pipeline_spends
/// ```
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn where_the_shader_pipeline_spends_its_cpu_time_per_program() {
    use std::time::Instant;
    let Some(dir) = corpus_dir() else { return };

    // Enough repeats that one program's answer is not a single clock tick, and few enough that
    // a 1,151-blob corpus still finishes in seconds.
    const REPS: u32 = 10;

    /// One measured stage: every per-program sample, in nanoseconds.
    struct Stage {
        name: &'static str,
        ns: Vec<u128>,
        worst: (u128, String),
    }
    impl Stage {
        fn new(name: &'static str) -> Stage {
            Stage { name, ns: Vec::new(), worst: (0, String::new()) }
        }
        fn push(&mut self, ns: u128, who: &str) {
            if ns > self.worst.0 {
                self.worst = (ns, who.to_string());
            }
            self.ns.push(ns);
        }
        /// The percentile at `q` (0..1), in microseconds. Sorts in place.
        fn us(&mut self, q: f64) -> f64 {
            if self.ns.is_empty() {
                return 0.0;
            }
            self.ns.sort_unstable();
            let i = ((self.ns.len() - 1) as f64 * q).round() as usize;
            self.ns[i] as f64 / 1000.0
        }
        fn total_ms(&self) -> f64 {
            self.ns.iter().sum::<u128>() as f64 / 1_000_000.0
        }
    }

    let mut parse = Stage::new("Program::parse");
    let mut decode = Stage::new("usse::decode_shader");
    let mut emit = Stage::new("wgsl::emit_body");
    let mut whole = Stage::new("recompile_* (all three)");
    let (mut programs, mut refused) = (0usize, 0usize);
    let mut emitted_bytes = 0usize;

    for (name, bytes) in blobs(&dir) {
        let Ok(program) = Program::parse(&bytes) else { continue };
        let kind = program.kind;

        // The stages, each timed on its own so the split is measured rather than subtracted -
        // a subtracted stage carries every other stage's noise.
        let t = Instant::now();
        for _ in 0..REPS {
            let _ = std::hint::black_box(Program::parse(&bytes));
        }
        parse.push(t.elapsed().as_nanos() / u128::from(REPS), &name);

        let t = Instant::now();
        for _ in 0..REPS {
            let _ = std::hint::black_box(vitars_shader::usse::decode_shader(&program));
        }
        decode.push(t.elapsed().as_nanos() / u128::from(REPS), &name);

        let shader = vitars_shader::usse::decode_shader(&program);
        if vitars_shader::wgsl::emit_body(&shader).is_ok() {
            let t = Instant::now();
            for _ in 0..REPS {
                let _ = std::hint::black_box(vitars_shader::wgsl::emit_body(&shader));
            }
            emit.push(t.elapsed().as_nanos() / u128::from(REPS), &name);
            if let Ok(body) = vitars_shader::wgsl::emit_body(&shader) {
                emitted_bytes += body.len();
            }
        }

        let t = Instant::now();
        let mut ok = true;
        for _ in 0..REPS {
            let r = match kind {
                ProgramKind::Vertex => {
                    vitars_shader::recompile_vertex(&bytes).map(|r| r.wgsl_body.len())
                }
                ProgramKind::Fragment => {
                    vitars_shader::recompile_fragment(&bytes).map(|r| r.wgsl_body.len())
                }
            };
            ok = r.is_ok();
            let _ = std::hint::black_box(r);
        }
        if ok {
            whole.push(t.elapsed().as_nanos() / u128::from(REPS), &name);
        } else {
            refused += 1;
        }
        programs += 1;
    }

    println!("\n=== SHADER PIPELINE CPU COST over {programs} program(s) ({refused} the emitter refuses) ===");
    println!("    {} of emitted WGSL in total\n", human_bytes(emitted_bytes));
    println!("  {:<26} {:>10} {:>10} {:>10} {:>10}", "stage", "p50 us", "p90 us", "max us", "total ms");
    for s in [&mut parse, &mut decode, &mut emit, &mut whole] {
        let (p50, p90, max, total) = (s.us(0.50), s.us(0.90), s.us(1.0), s.total_ms());
        println!("  {:<26} {p50:>10.1} {p90:>10.1} {max:>10.1} {total:>10.1}", s.name);
    }
    for s in [&parse, &decode, &emit, &whole] {
        if !s.worst.1.is_empty() {
            println!("    worst {:<22} {:>8.1} us  {}", s.name, s.worst.0 as f64 / 1000.0, s.worst.1);
        }
    }
    println!(
        "\n  >>> READ THIS AGAINST THE BACKEND, NOT ON ITS OWN. These are OUR stages; the WGSL\n      \
         compiler that consumes the emitted text is a separate and (per the notes) larger cost.\n      \
         What this says is how much of a first-sight hitch is ours to remove."
    );
}

/// Census for the repeating-VPCK DESTINATION's SMLSI slot: every straight-line read of a PA or
/// TEMP lane that nothing earlier in the program wrote and no attribute declares. Run it once per
/// `VITARS_GXP_PACK_DEST_SLOT` and compare - a reading of the destination slot that is right
/// removes reads of unwritten registers (the consumer of the second iteration finds its value)
/// and never adds them. Coarse on purpose: lanes are 32-bit, a 16-bit half marks its whole lane,
/// and every swizzle entry of every source counts, so ONLY THE DIFFERENCE between two runs
/// means anything.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn census_reads_of_unwritten_registers() {
    use vitars_shader::ParamCategory;
    let Some(dir) = corpus_dir() else {
        eprintln!("VITARS_GXP_CORPUS not set - nothing to analyse");
        return;
    };
    let slot = std::env::var("VITARS_GXP_PACK_DEST_SLOT").unwrap_or_else(|_| "default".into());
    let (mut blobs_n, mut total) = (0usize, 0usize);
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        blobs_n += 1;
        let sh = vitars_shader::usse::decode_shader(&p);
        let mut pa_w = [false; 256];
        let mut t_w = [false; 256];
        for prm in &p.parameters {
            if prm.category == ParamCategory::Attribute && prm.resource_index >= 0 {
                let n = u32::from(prm.component_count.max(1)) * prm.array_size.max(1);
                for k in 0..n {
                    if let Some(w) = pa_w.get_mut(prm.resource_index as usize + k as usize) {
                        *w = true;
                    }
                }
            }
        }
        let mut bad = 0usize;
        for instr in &sh.instrs {
            let half = instr.half_precision
                || matches!(instr.op, Op::PackToInt { .. } | Op::PackIntCopy { .. } | Op::LoadIndex { .. });
            for s in &instr.srcs {
                let arr = match s.bank {
                    Bank::PrimaryAttr => &pa_w,
                    Bank::Temp => &t_w,
                    _ => continue,
                };
                let mut lanes = std::collections::BTreeSet::new();
                for c in 0..4 {
                    if !instr.write_mask[c] {
                        continue;
                    }
                    let sw = u32::from(s.swizzle[c].min(3));
                    let lane = u32::from(s.index) + if half { sw / 2 } else { sw };
                    lanes.insert(lane);
                }
                for l in lanes {
                    if !arr.get(l as usize).copied().unwrap_or(true) {
                        bad += 1;
                    }
                }
            }
            if let Some(d) = instr.dest {
                let arr = match d.bank {
                    Bank::PrimaryAttr => &mut pa_w,
                    Bank::Temp => &mut t_w,
                    _ => continue,
                };
                for c in 0..4 {
                    if instr.write_mask[c] {
                        let lane = u32::from(d.index) + if half { c as u32 / 2 } else { c as u32 };
                        if let Some(w) = arr.get_mut(lane as usize) {
                            *w = true;
                        }
                    }
                }
            }
        }
        if bad > 0 {
            println!("  {name}: {bad}");
        }
        total += bad;
    }
    println!("\nslot={slot}: {blobs_n} blobs, {total} reads of an unwritten PA/TEMP lane");
}

/// For every REPEATING pack (two or more consecutive unrolled copies of one code word), is each
/// later iteration's destination READ before anything overwrites it? Run once per
/// `VITARS_GXP_PACK_DEST_SLOT`: the slot that governs the destination is the one under which
/// those writes are live. A dead later iteration is a value the program computed for nothing -
/// or, when it lands on an attribute lane, one it destroyed.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn census_repeating_pack_destinations_live_or_dead() {
    let Some(dir) = corpus_dir() else {
        eprintln!("VITARS_GXP_CORPUS not set - nothing to analyse");
        return;
    };
    let slot = std::env::var("VITARS_GXP_PACK_DEST_SLOT").unwrap_or_else(|_| "default".into());
    let (mut live, mut dead) = (0usize, 0usize);
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        let sh = vitars_shader::usse::decode_shader(&p);
        let n = sh.instrs.len();
        let mut i = 0;
        while i < n {
            let w = sh.instrs[i].raw;
            let is_pack = matches!(
                sh.instrs[i].op,
                Op::Pack { .. } | Op::PackToInt { .. } | Op::PackIntCopy { .. } | Op::PackFromInt { .. } | Op::PackUnorm8 { .. }
            );
            let mut j = i + 1;
            while j < n && sh.instrs[j].raw == w {
                j += 1;
            }
            if is_pack && j - i >= 2 {
                for k in i + 1..j {
                    let Some(d) = sh.instrs[k].dest else { continue };
                    // Read before overwritten, scanning past the whole repeat.
                    let mut verdict = "DEAD(end)";
                    'scan: for later in &sh.instrs[j..] {
                        for s in &later.srcs {
                            if s.bank == d.bank && s.index.abs_diff(d.index) <= 1 {
                                verdict = "LIVE";
                                break 'scan;
                            }
                        }
                        if let Some(ld) = later.dest
                            && ld.bank == d.bank
                            && ld.index == d.index
                            && later.write_mask.iter().filter(|m| **m).count() >= 2
                        {
                            verdict = "DEAD(overwritten)";
                            break;
                        }
                    }
                    if verdict == "LIVE" {
                        live += 1;
                    } else {
                        dead += 1;
                    }
                    println!("  {name} #{k} {:?}[{}] {verdict}", d.bank, d.index);
                }
            }
            i = j;
        }
    }
    println!("\nslot={slot}: later pack iterations LIVE {live}, DEAD {dead}");
}

/// Time each pair a run dumped as a SLOW in-frame translation (`VITARS_DUMP_SLOW_PAIRS`:
/// `<key>_vert.gxp` + `<key>_frag.gxp`), one line per pair split by link phase, slowest first.
///
/// ```text
/// VITARS_SLOW_PAIRS=<dir> VITARS_LINK_PROFILE=1 \
///   cargo test --release -p vitars-shader --test corpus -- --ignored --nocapture profile_slow_pairs
/// ```
#[test]
#[ignore = "needs a VITARS_DUMP_SLOW_PAIRS output dir"]
fn profile_slow_pairs() {
    let Some(dir) = std::env::var_os("VITARS_SLOW_PAIRS").map(PathBuf::from) else { return };
    let mut keys: Vec<String> = std::fs::read_dir(&dir)
        .expect("read the dump dir")
        .flatten()
        .filter_map(|e| e.file_name().to_str()?.strip_suffix("_frag.gxp").map(str::to_string))
        .collect();
    keys.sort();
    let _ = vitars_shader::link::LINK_ALLOC_COUNTER.set(|| ALLOCS.load(std::sync::atomic::Ordering::Relaxed));
    let lap = || -> Vec<u64> {
        vitars_shader::link::LINK_PROFILE_US.iter().map(|a| a.load(std::sync::atomic::Ordering::Relaxed)).collect()
    };
    let lap_allocs = || -> Vec<u64> {
        vitars_shader::link::LINK_PROFILE_ALLOCS.iter().map(|a| a.load(std::sync::atomic::Ordering::Relaxed)).collect()
    };
    let mut rows = Vec::new();
    for k in keys {
        let (Ok(v), Ok(f)) = (std::fs::read(dir.join(format!("{k}_vert.gxp"))), std::fs::read(dir.join(format!("{k}_frag.gxp")))) else {
            continue;
        };
        let p0 = lap();
        let a0 = lap_allocs();
        let (n0, b0) = (ALLOCS.load(std::sync::atomic::Ordering::Relaxed), ALLOC_BYTES.load(std::sync::atomic::Ordering::Relaxed));
        let t = std::time::Instant::now();
        let r = vitars_shader::link_programs(&v, &f);
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        let allocs = ALLOCS.load(std::sync::atomic::Ordering::Relaxed) - n0;
        let alloc_kb = (ALLOC_BYTES.load(std::sync::atomic::Ordering::Relaxed) - b0) / 1024;
        let p: Vec<f64> = lap().iter().zip(&p0).map(|(a, b)| (a - b) as f64 / 1000.0).collect();
        let pa: Vec<u64> = lap_allocs().iter().zip(&a0).map(|(a, b)| a - b).collect();
        let n1 = ALLOCS.load(std::sync::atomic::Ordering::Relaxed);
        let _ = (Program::parse(&v), Program::parse(&f));
        let parse_allocs = ALLOCS.load(std::sync::atomic::Ordering::Relaxed) - n1;
        let wgsl = r.as_ref().map(|l| l.wgsl.len()).unwrap_or(0);
        rows.push((ms, format!(
            "{k} {ms:.1} ms ({}, vert {} B frag {} B, wgsl {wgsl} B, {allocs} allocations {alloc_kb} KB) | recompile {:.1} plans {:.1} emit {:.1} assemble {:.1} (post {:.1}: strip {:.1} sa-init {:.1} half {:.1} bank {:.1} fold {:.1})",
            if r.is_ok() { "ok" } else { "refused" },
            v.len(),
            f.len(),
            p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9]
        ) + &format!(" | allocations: (parse alone {parse_allocs}) recompile {} plans {} emit {} assemble {} (strip {} sa-init {} half {} bank {} fold {})", pa[0], pa[1], pa[2], pa[3], pa[5], pa[6], pa[7], pa[8], pa[9])));
    }
    rows.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (_, r) in rows {
        println!("{r}");
    }
}

/// Time the translation of every pair a corpus links - the in-frame cost of a first draw -
/// split by phase (`VITARS_LINK_PROFILE`). Reads the pairs from a
/// `write_every_linked_pair_wgsl` output directory (each module's first line names its pair).
///
/// ```text
/// VITARS_GXP_CORPUS=<dir> VITARS_GXP_WGSL_OUT=<that output> VITARS_LINK_PROFILE=1 \
///   cargo test --release -p vitars-shader --test corpus -- --ignored --nocapture profile_linked_pairs
/// ```
#[test]
#[ignore = "needs a corpus and a write_every_linked_pair_wgsl output dir"]
fn profile_linked_pairs() {
    let Some(dir) = corpus_dir() else { return };
    let Some(out) = std::env::var_os("VITARS_GXP_WGSL_OUT") else { return };
    let all: std::collections::HashMap<String, Vec<u8>> = blobs(&dir).into_iter().collect();
    let mut pairs = Vec::new();
    for e in std::fs::read_dir(&out).expect("read the output dir").flatten() {
        let text = std::fs::read_to_string(e.path()).unwrap_or_default();
        let Some(first) = text.lines().next() else { continue };
        let Some((f, v)) = first.trim_start_matches("// ").split_once(" linked with ") else { continue };
        if let (Some(fb), Some(vb)) = (all.get(f), all.get(v)) {
            pairs.push((vb.clone(), fb.clone()));
        }
    }
    let t = std::time::Instant::now();
    let mut ok = 0;
    for (v, f) in &pairs {
        if vitars_shader::link_programs(v, f).is_ok() {
            ok += 1;
        }
    }
    let ms = t.elapsed().as_secs_f64() * 1000.0;
    let p: Vec<f64> = vitars_shader::link::LINK_PROFILE_US
        .iter()
        .map(|a| a.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1000.0)
        .collect();
    println!(
        "{ok}/{} pairs linked in {ms:.0} ms ({:.2} ms each) | recompile both {:.0} ms, interface+plans {:.0}, emit bodies {:.0}, assemble module {:.0} (of which text post-passes {:.0}: strip {:.0}, sa-init {:.0}, half-regs {:.0}, bank-size {:.0}, fold {:.0})",
        pairs.len(),
        ms / pairs.len().max(1) as f64,
        p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9]
    );
}

/// For every REPEATING VPCK, the destination walk under each candidate MULTIPLIER (1 and 2) for
/// the slot-0 byte in force, against the registers the rest of the program READS - the closure
/// that decides what one unit of a 32-bit destination field steps. A secondary program's
/// destinations are SA registers the PRIMARY reads, so those count as readers too.
///
/// ```text
/// VITARS_GXP_CORPUS=<dir> cargo test --release -p vitars-shader --test corpus -- \
///   --ignored --nocapture repeating_pack_destination_walks_against_their_readers
/// ```
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn repeating_pack_destination_walks_against_their_readers() {
    use vitars_shader::usse::decode::{bits, decode, decode_smlsi, is_smlsi, opcode1, repeat_extra_iterations, SmlsiSlot};
    let Some(dir) = corpus_dir() else { return };
    // The registers of `bank` an instruction list reads, per lane.
    let readers = |instrs: &[vitars_shader::ir::Instr], bank: Bank| -> std::collections::BTreeSet<i32> {
        let mut out = std::collections::BTreeSet::new();
        for ins in instrs {
            let half = ins.source_half_precision();
            for s in ins.srcs.iter().filter(|s| s.bank == bank) {
                for c in 0..4 {
                    let sel = s.swizzle[c];
                    if sel > 3 {
                        continue;
                    }
                    out.insert(i32::from(s.index) + if half { i32::from(sel / 2) } else { i32::from(sel) });
                }
            }
        }
        out
    };
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        let sh = vitars_shader::usse::decode_shader(&p);
        let primary: Vec<_> = sh.instrs.clone();
        for (label, code) in [("primary", p.code.clone()), ("secondary", p.secondary_code.clone())] {
            let mut state = [SmlsiSlot::Increment(1); 4];
            for (i, &word) in code.iter().enumerate() {
                if is_smlsi(word) {
                    state = decode_smlsi(word);
                    continue;
                }
                if opcode1(word) != 0x08 {
                    continue;
                }
                let Some(extra) = repeat_extra_iterations(word) else { continue };
                if extra == 0 {
                    continue;
                }
                let ins = decode(word);
                let Some(d) = ins.dest else { continue };
                let bank = if label == "secondary" { Bank::SecondaryAttr } else { d.bank };
                // Everything after this word in its own stream, decoded one word at a time, and
                // for a secondary program the whole primary as well.
                let later: Vec<_> = code[i + 1..].iter().map(|&w| decode(w)).collect();
                let mut read = readers(&later, bank);
                if label == "secondary" {
                    read.extend(readers(&primary, Bank::SecondaryAttr));
                }
                let lanes = ins.write_mask.iter().filter(|m| **m).count() as i32;
                let dest_fmt = bits(word, 40, 38);
                let per_iter_regs = if matches!(dest_fmt, 3..=5) { (lanes + 1) / 2 } else { lanes };
                let SmlsiSlot::Increment(inc) = state[0] else {
                    println!("{name} {label}[{i}] {word:#018x}: dest slot in OFFSET mode - skipped");
                    continue;
                };
                let mut line = format!(
                    "{name} {label}[{i}] {word:#018x} dest {:?}[{}] fmt {dest_fmt} lanes {lanes} x{} slot0 {inc}:",
                    bank,
                    d.index,
                    extra + 1
                );
                for stride in [1i32, 2] {
                    let walk: Vec<i32> = (0..=extra as i32).map(|k| i32::from(d.index) + i32::from(inc) * stride * k).collect();
                    let escapes = walk.iter().any(|&r| !(0..=255).contains(&r));
                    let live = walk
                        .iter()
                        .filter(|&&r| (0..per_iter_regs).all(|o| read.contains(&(r + o))))
                        .count();
                    line += &format!(
                        "  x{stride} -> {walk:?}{} read {live}/{}",
                        if escapes { " ESCAPES" } else { "" },
                        walk.len()
                    );
                }
                println!("{line}");
            }
        }
    }
}

/// How every vertex program in the corpus READS each of its attributes, tabulated against the
/// attribute's declared `SceGxmParameterType` and the PA span the compiler allocated it (the gap
/// to the next attribute's `resource_index`).
///
/// The question it settles is what the vertex DMA leaves in the PA bank for a non-F32
/// attribute. The module feeds every attribute one F32 component per register; if the compiler
/// allocated an F16 vec4 TWO registers and the code reads it as packed halves, that feed is not
/// what the hardware does. The first instruction that reads a lane of the attribute before
/// anything writes it is classified by the width it reads at: `f32`, `f16` (packed halves),
/// `bytes` (four to a register) or `pack<src_fmt>` for a VPCK whose source format is neither
/// float (C10 is format 7).
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn attribute_read_width_by_declared_type() {
    use vitars_shader::ParamCategory;
    let Some(dir) = corpus_dir() else {
        eprintln!("set VITARS_GXP_CORPUS");
        return;
    };
    let mut tally: BTreeMap<String, (usize, String)> = BTreeMap::new();
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        if p.kind != ProgramKind::Vertex {
            continue;
        }
        let shader = vitars_shader::usse::decode_shader(&p);
        let mut attrs: Vec<_> =
            p.parameters.iter().filter(|a| a.category == ParamCategory::Attribute && a.resource_index >= 0).collect();
        attrs.sort_by_key(|a| a.resource_index);
        for (k, a) in attrs.iter().enumerate() {
            let lo = a.resource_index as u32;
            let span = attrs.get(k + 1).map_or("last".to_string(), |n| (n.resource_index as u32 - lo).to_string());
            let hi = attrs.get(k + 1).map_or(lo + 4, |n| n.resource_index as u32);
            let mut written = std::collections::HashSet::new();
            let mut how = "unread".to_string();
            'scan: for i in &shader.instrs {
                for s in i.srcs.iter().filter(|s| s.bank == Bank::PrimaryAttr) {
                    for c in 0..4 {
                        if !i.read_channels()[c] {
                            continue;
                        }
                        let Some((reg, _)) = i.source_register(s, c) else { continue };
                        if reg < lo || reg >= hi || written.contains(&reg) {
                            continue;
                        }
                        let src_fmt = (i.raw >> 41) & 7;
                        how = if matches!(i.op, Op::Pack { .. }) && i.blocked.is_some() {
                            format!("pack{src_fmt}")
                        } else if i.source_packed_bytes() {
                            "bytes".into()
                        } else if i.source_half_precision() {
                            "f16".into()
                        } else {
                            "f32".into()
                        };
                        how = format!("{how} ({} sel {:?})", i.op.mnemonic(), s.swizzle);
                        break 'scan;
                    }
                }
                if let Some(d) = i.dest.as_ref().filter(|d| d.bank == Bank::PrimaryAttr) {
                    for c in 0..4 {
                        if i.write_mask[c] {
                            written.insert(u32::from(d.index) + c as u32);
                        }
                    }
                }
            }
            let key = format!("{:?} comp {} span {span} read {}", a.ptype, a.component_count, how.split(" (").next().unwrap_or(""));
            let e = tally.entry(key).or_insert((0, String::new()));
            e.0 += 1;
            if e.1.is_empty() {
                e.1 = format!("{name} {} {how}", a.name);
            }
        }
    }
    for (k, (n, ex)) in &tally {
        println!("{n:5}  {k:<45}  e.g. {ex}");
    }
}

/// >>> A VERTEX PROGRAM'S POSITION SLICE COMPUTES THE SAME POSITION, bit for bit.
///
/// `module::output_slice` keeps only what can reach the position (`o0..o3`), so the renderer's
/// footprint interpretation can skip the rest of the program. This runs every vertex program of
/// the corpus whole and sliced, from the same seeded registers, the same texture fetch and the
/// same guest memory - each a function of its input, so a value that reaches the position through
/// a fetch or a load is still exercised - and requires the four position registers to agree
/// exactly. A program the whole run cannot interpret is skipped; one the slice refuses is counted.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn the_position_slice_computes_the_same_position() {
    use vitars_shader::interp::{run_watching_for_nan_with_env, RegFile, TexLodArg};
    let Some(dir) = corpus_dir() else {
        println!("set VITARS_GXP_CORPUS to a directory of .gxp blobs");
        return;
    };
    let (mut checked, mut refused, mut skipped, mut kept, mut total) = (0usize, 0usize, 0usize, 0usize, 0usize);
    let mut wrong: Vec<String> = Vec::new();
    for (name, bytes) in blobs(&dir) {
        let Ok(program) = Program::parse(&bytes) else { continue };
        if program.kind != ProgramKind::Vertex {
            continue;
        }
        let Ok(rc) = recompile_vertex(&bytes) else { continue };
        let Some(slice) = vitars_shader::module::output_slice(&rc.shader, 0..4) else {
            refused += 1;
            continue;
        };
        let tex = |unit: u8, c: [f32; 4], _lod: TexLodArg| -> Option<[f32; 4]> {
            let h = (c[0] * 37.0 + c[1] * 11.0 + unit as f32).sin();
            Some([h, h * 0.5 + 0.25, c[2] * 0.125 + h, 0.75])
        };
        let mem = |addr: u32| -> u32 {
            // A float of modest size, so loaded matrices transform rather than overflow.
            let x = (addr.wrapping_mul(2_654_435_761) >> 8) as f32 / 16_777_216.0;
            (x * 2.0 - 1.0).to_bits()
        };
        let mut same = true;
        let mut ran = true;
        for seed in 0..3u32 {
            let fill = |f: &mut RegFile| {
                let v = |i: usize, k: f32| ((i as f32 + 1.0) * k + seed as f32 * 0.37).sin();
                for (i, x) in f.pa.iter_mut().enumerate() { *x = v(i, 0.031); }
                for (i, x) in f.sa.iter_mut().enumerate() { *x = v(i, 0.027); }
                for (i, x) in f.r.iter_mut().enumerate() { *x = v(i, 0.019); }
                for (i, x) in f.i.iter_mut().enumerate() { *x = v(i, 0.023); }
            };
            let (mut a, mut b) = (RegFile::with_lanes(512), RegFile::with_lanes(512));
            fill(&mut a);
            fill(&mut b);
            if run_watching_for_nan_with_env(&rc.shader, &mut a, &tex, Some(&mem)).is_err() {
                ran = false;
                break;
            }
            if let Err(e) = run_watching_for_nan_with_env(&slice, &mut b, &tex, Some(&mem)) {
                wrong.push(format!("{name}: the slice did not run: {e:?}"));
                same = false;
                break;
            }
            for l in 0..4 {
                if a.o[l].to_bits() != b.o[l].to_bits() {
                    wrong.push(format!("{name} seed {seed}: o[{l}] {} vs sliced {}", a.o[l], b.o[l]));
                    same = false;
                }
            }
        }
        if !ran {
            skipped += 1;
            continue;
        }
        checked += 1;
        if same {
            kept += slice.instrs.len();
            total += rc.shader.instrs.len();
        }
    }
    println!(
        "position slice: {checked} programs checked, {} differ, {refused} not sliceable, {skipped} not interpretable; \
         the slices keep {kept} of {total} instructions ({:.0}%)",
        wrong.len(),
        100.0 * kept as f64 / total.max(1) as f64
    );
    for w in &wrong {
        println!("  {w}");
    }
    assert!(wrong.is_empty(), "{} position slices disagree with their whole program", wrong.len());
}
