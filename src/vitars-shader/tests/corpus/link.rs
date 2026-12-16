use super::*;

/// >>> How does a `SMP`'s sampler FIELD address the texture-control table? Ask the whole corpus.
///
/// `decode_shader` resolves it as `sa_register = 2 * field`. That rule is only ever exercised
/// where it cannot be told apart from `field + default_uniform_regs` or from `field + 2`,
/// because every program that uses it happens to sample its FIRST declared texture - and one
/// blob (`frag_866a1840`) breaks it. Three data points that agree only because they are all the
/// same case are one data point.
///
/// This prints, for every SMP in every blob, the raw field beside what each candidate rule would
/// resolve to and what the container's own texture-control table actually says. A rule that
/// reproduces the table on EVERY row is established; one that does not is dead. That is a
/// decision the corpus can make offline, where a live run can only ever show one program.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn how_a_smp_sampler_field_addresses_the_texture_control_table() {
    use vitars_shader::usse::decode;
    use vitars_shader::ir::Op;
    let Some(dir) = corpus_dir() else { return };
    // Candidate rules, each `field -> sa_register`.
    let rules: [(&str, fn(u32, u32) -> u32); 4] = [
        ("2*field", |f, _| 2 * f),
        ("field", |f, _| f),
        ("field+dubuf", |f, d| f + d),
        ("2*field+dubuf", |f, d| 2 * f + d),
    ];
    let mut hits = [0usize; 4];
    let mut rows = 0usize;
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        for (i, &w) in p.code.iter().enumerate() {
            let Op::Tex { unit: field, .. } = decode(w).op else { continue };
            rows += 1;
            let field = field as u32;
            let resolved: Vec<String> = rules
                .iter()
                .enumerate()
                .map(|(k, (label, f))| {
                    let sa = f(field, p.default_uniform_regs);
                    let ok = p.sampler_unit_at(sa).is_some();
                    if ok {
                        hits[k] += 1;
                    }
                    format!("{label}->sa{sa}{}", if ok { "*" } else { "" })
                })
                .collect();
            println!(
                "{name} #{i}: field={field} dubuf={} texctl={:?}  {}",
                p.default_uniform_regs,
                p.texture_control,
                resolved.join("  "),
            );
        }
    }
    println!("\n-- {rows} SMP instructions; how often each rule lands on a DECLARED texture --");
    for (k, (label, _)) in rules.iter().enumerate() {
        println!("  {label:<16} {}/{rows}", hits[k]);
    }
}

/// >>> THE VERTEX PROGRAM'S OWN CODE AS EVIDENCE FOR THE VARYING ORDER.
///
/// # The problem this attacks
/// A vertex program's varyings block states WHICH varyings it outputs and how wide each is,
/// but not their ORDER. Two candidate readings of the containers have each REFUTED the
/// other (see `VaryingOrder` and the two tabulate tests above), and a permutation search
/// over the linker's own consistency checks does not discriminate either - on one title
/// 126 pairings have all six orders surviving, because the varyings all have the same
/// width. So the order needs evidence from OUTSIDE the containers.
///
/// # The evidence this looks for
/// The vertex program's USSE code. Whatever a varying is called, the code has to COMPUTE
/// it, and what it computes it FROM is a fact the container does not carry. Concretely: run
/// the program, perturb ONE vertex attribute, and see which OUTPUT LANES change. A lane
/// that moves when TEXCOORD0 moves is carrying something derived from TEXCOORD0.
///
/// A sensitivity analysis rather than a static read of the operands, because it sees
/// THROUGH arbitrary arithmetic: a UV that arrives at an output lane via a matrix multiply,
/// a scale-and-bias, or a chain of temporaries is still a lane that moves when the UV
/// moves. A dataflow walk would have to model every op to say the same thing.
///
/// This test only REPORTS. It settles nothing on its own - it says whether the instrument
/// can be built at all, which is the question that has to be answered before anything is
/// built on it.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn tabulate_vertex_output_sensitivity_to_attributes() {
    use vitars_shader::container::{ParamCategory, VaryingOrder};
    use vitars_shader::interp::{run, RegFile};

    let Some(dir) = corpus_dir() else {
        println!("set VITARS_GXP_CORPUS to a directory of .gxp blobs");
        return;
    };

    // Enough lanes for any bank a captured program addresses; the interpreter indexes
    // `bank[base + lane]` directly and a short bank would fault rather than answer.
    const LANES: usize = 512;
    /// How far to move an attribute lane. Large and irrational-ish so a perturbation cannot
    /// coincidentally land back on the baseline through a wrap, a saturate or a fract.
    const KICK: f32 = 0.618_034;

    let mut interpretable = 0usize;
    let mut refused: BTreeMap<String, usize> = BTreeMap::new();
    let mut vertex_programs = 0usize;

    for (name, bytes) in blobs(&dir) {
        let Ok(program) = Program::parse(&bytes) else { continue };
        if program.kind != ProgramKind::Vertex {
            continue;
        }
        vertex_programs += 1;
        let Ok(rc) = recompile_vertex(&bytes) else {
            *refused.entry("recompile_vertex refused".into()).or_default() += 1;
            continue;
        };
        let shader = &rc.shader;

        // The attributes, each at its own PA base lane (`resource_index`).
        let attrs: Vec<_> = program
            .parameters
            .iter()
            .filter(|p| p.category == ParamCategory::Attribute)
            .collect();

        // Baseline: every PA lane distinct, so a lane that does not move is not merely
        // hidden by two inputs happening to be equal.
        let seed = |f: &mut RegFile| {
            for (i, v) in f.pa.iter_mut().enumerate() {
                *v = 0.125 + i as f32 * 0.0314159;
            }
            for (i, v) in f.sa.iter_mut().enumerate() {
                *v = 0.5 + i as f32 * 0.0271828;
            }
        };

        let mut base = RegFile::with_lanes(LANES);
        seed(&mut base);
        if let Err(e) = run(shader, &mut base) {
            *refused.entry(format!("interpreter: {e:?}")).or_default() += 1;
            continue;
        }
        interpretable += 1;

        // Which output lanes this program writes at all - the rest are not varyings.
        let mut written: Vec<usize> = Vec::new();
        for instr in &shader.instrs {
            let Some(d) = instr.dest.as_ref() else { continue };
            if d.bank != vitars_shader::ir::Bank::Output {
                continue;
            }
            for c in 0..4 {
                if instr.write_mask[c] {
                    written.push(d.index as usize + c);
                }
            }
        }
        written.sort_unstable();
        written.dedup();

        // One perturbed run per attribute; record which written output lanes moved.
        let mut moves: Vec<(String, Vec<usize>)> = Vec::new();
        for a in &attrs {
            let mut f = RegFile::with_lanes(LANES);
            seed(&mut f);
            let lo = a.resource_index.max(0) as usize;
            for c in 0..(a.component_count as usize).clamp(1, 4) {
                if lo + c < f.pa.len() {
                    f.pa[lo + c] += KICK;
                }
            }
            if run(shader, &mut f).is_err() {
                continue;
            }
            let moved: Vec<usize> = written
                .iter()
                .copied()
                .filter(|&l| l < f.o.len() && (f.o[l] - base.o[l]).abs() > 1e-6)
                .collect();
            moves.push((format!("{}[sem {}.{}]", a.name, a.semantic, a.semantic_index), moved));
        }

        let order = program.output_order;
        let tag = match order {
            VaryingOrder::Known => "KNOWN",
            VaryingOrder::Assumed => "assumed",
            VaryingOrder::Ambiguous => ">>> AMBIGUOUS",
        };
        println!("\n{name} {tag}  declared varyings:");
        for v in &program.output_varyings {
            println!(
                "    {:?} lanes {}..{}",
                v.usage,
                v.base_lane,
                v.base_lane + v.components
            );
        }
        println!("  written output lanes: {written:?}");
        for (who, moved) in &moves {
            println!("  moving {who:<34} -> lanes {moved:?}");
        }
        // The lanes NO attribute reaches: computed from uniforms or literals alone. A COLOR1
        // with no attribute evidence is expected to be exactly this, which is why it is
        // worth naming separately rather than leaving as an empty row.
        let reached: std::collections::BTreeSet<usize> =
            moves.iter().flat_map(|(_, m)| m.iter().copied()).collect();
        let unreached: Vec<usize> =
            written.iter().copied().filter(|l| !reached.contains(l)).collect();
        println!("  lanes NO attribute reaches: {unreached:?}");

        // >>> AND WHICH UNIFORM FEEDS THEM. A uniform-fed varying is not evidence-free: the
        // container NAMES its uniforms, and a lane group that moves when `diffuseColour`
        // moves is a colour whatever the varyings block calls it. This is the half of the
        // evidence that reaches the varyings an attribute never touches - which is exactly
        // the case (a declared COLOR1 with no attribute) that stops one of the titles.
        if !unreached.is_empty() {
            for u in program
                .parameters
                .iter()
                .filter(|p| p.category == ParamCategory::Uniform)
            {
                let mut f = RegFile::with_lanes(LANES);
                seed(&mut f);
                let lo = u.resource_index.max(0) as usize;
                let n = (u.component_count as usize).clamp(1, 4) * u.array_size.max(1) as usize;
                for c in 0..n {
                    if lo + c < f.sa.len() {
                        f.sa[lo + c] += KICK;
                    }
                }
                if run(shader, &mut f).is_err() {
                    continue;
                }
                let moved: Vec<usize> = unreached
                    .iter()
                    .copied()
                    .filter(|&l| l < f.o.len() && (f.o[l] - base.o[l]).abs() > 1e-6)
                    .collect();
                if !moved.is_empty() {
                    println!("    uniform {:<28} sa{lo}+{n} -> lanes {moved:?}", u.name);
                }
            }
        }
    }

    println!(
        "\n-- {vertex_programs} vertex programs; {interpretable} could be INTERPRETED --"
    );
    for (why, n) in &refused {
        println!("  {n:>4}  {why}");
    }
}

/// >>> AND THE FRAGMENT SIDE OF THE SAME QUESTION: WHICH VARYING IS A TEXTURE COORDINATE?
///
/// The vertex sensitivity test above says which output lane group each vertex ATTRIBUTE
/// reaches. That fixes the group boundaries but cannot label two groups of equal width -
/// on one title's ambiguous programs, Color0 and Color1 are four lanes each and nothing
/// on the vertex side tells them apart.
///
/// The fragment can. A varying used as a SAMPLER COORDINATE is a UV whatever the container
/// calls it, and the interpreter already has the hook to see it: [`interp::TexFetch`] is
/// handed the coordinate of every sample. So perturb one interpolant's PA registers, re-run,
/// and watch which sample COORDINATES move.
///
/// Together the two tests state a cross-stage constraint the containers do not: the vertex
/// lane group carrying the geometry's UV attribute has to arrive at the fragment interpolant
/// the fragment samples with. That is evidence about the ORDER, from the code, which is what
/// this whole question has been missing.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn tabulate_fragment_varyings_used_as_texture_coordinates() {
    use std::cell::RefCell;
    use vitars_shader::interp::{run_watching_for_nan_with_textures, RegFile};

    let Some(dir) = corpus_dir() else {
        println!("set VITARS_GXP_CORPUS to a directory of .gxp blobs");
        return;
    };

    const LANES: usize = 512;
    const KICK: f32 = 0.618_034;

    let mut interpretable = 0usize;
    let mut fragment_programs = 0usize;
    let mut refused: BTreeMap<String, usize> = BTreeMap::new();

    for (name, bytes) in blobs(&dir) {
        let Ok(program) = Program::parse(&bytes) else { continue };
        if program.kind != ProgramKind::Fragment {
            continue;
        }
        fragment_programs += 1;
        let Ok(rc) = recompile_fragment(&bytes) else {
            *refused.entry("recompile_fragment refused".into()).or_default() += 1;
            continue;
        };
        let shader = &rc.shader;

        let seed = |f: &mut RegFile| {
            for (i, v) in f.pa.iter_mut().enumerate() {
                *v = 0.125 + i as f32 * 0.0314159;
            }
            for (i, v) in f.sa.iter_mut().enumerate() {
                *v = 0.5 + i as f32 * 0.0271828;
            }
        };

        // Record every coordinate the shader samples with, and return a value DERIVED from
        // it - so a dependency does not stop at the sample, and a varying that only reaches
        // the output through a texture fetch is still visible downstream.
        fn sample(
            log: &RefCell<Vec<[f32; 4]>>,
        ) -> impl Fn(u8, [f32; 4], vitars_shader::interp::TexLodArg) -> Option<[f32; 4]> + '_ {
            move |_unit: u8, c: [f32; 4], _lod| {
                log.borrow_mut().push(c);
                Some([c[0] * 0.5 + 0.25, c[1] * 0.25 + 0.5, c[2] * 0.125, 0.75])
            }
        }

        let base_log = RefCell::new(Vec::new());
        let mut base = RegFile::with_lanes(LANES);
        seed(&mut base);
        let f = sample(&base_log);
        if let Err(e) = run_watching_for_nan_with_textures(shader, &mut base, &f) {
            *refused.entry(format!("interpreter: {e:?}")).or_default() += 1;
            continue;
        }
        interpretable += 1;
        let base_coords = base_log.borrow().clone();

        println!("\n{name}  interpolants:");
        let mut rows: Vec<String> = Vec::new();
        for it in &program.interpolants {
            // The interpolant's PA registers. `half` packs two components per register, but
            // the interpreter's register file has no packing anywhere, so perturbing the
            // register lanes is what moves the value either way.
            let lo = it.pa_base as usize;
            let hi = lo + it.register_count.max(1) as usize;

            let log = RefCell::new(Vec::new());
            let mut f2 = RegFile::with_lanes(LANES);
            seed(&mut f2);
            for l in lo..hi.min(f2.pa.len()) {
                f2.pa[l] += KICK;
            }
            let fetch = sample(&log);
            if run_watching_for_nan_with_textures(shader, &mut f2, &fetch).is_err() {
                rows.push(format!("    {:?} pa{lo}..{hi}: (re-run refused)", it.usage));
                continue;
            }
            let coords = log.borrow().clone();
            // Which SAMPLES moved. Same shader, same control flow (the seed only shifts
            // values), so the two logs line up index for index; a length change is itself
            // worth reporting rather than silently zipping to the shorter.
            let moved: Vec<usize> = if coords.len() != base_coords.len() {
                Vec::new()
            } else {
                base_coords
                    .iter()
                    .zip(coords.iter())
                    .enumerate()
                    .filter(|(_, (a, b))| {
                        a.iter().zip(b.iter()).any(|(x, y)| (x - y).abs() > 1e-6)
                    })
                    .map(|(i, _)| i)
                    .collect()
            };
            // The fragment's colour is whatever the program left in a FIXED register at the
            // end - `o0` when the stream writes the OUTPUT bank ("native colour"), else
            // `pa0`. Comparing the wrong one reports "nothing moved" for every non-native
            // shader, which is a silent zero, not a finding.
            //
            // When the colour is in `pa0` the comparison also has to skip the lanes this
            // perturbation WROTE: an interpolant at pa0 would otherwise register as
            // affecting the colour purely because it was the thing kicked.
            let native = shader.instrs.iter().any(|i| {
                i.dest.as_ref().is_some_and(|d| d.bank == vitars_shader::ir::Bank::Output)
            });
            let (a_bank, b_bank) =
                if native { (&base.o, &f2.o) } else { (&base.pa, &f2.pa) };
            let out_moved = (0..4usize)
                .filter(|&i| native || !(lo..hi).contains(&i))
                .filter(|&i| (a_bank[i] - b_bank[i]).abs() > 1e-6)
                .collect::<Vec<_>>();
            rows.push(format!(
                "    {:?} pa{lo}..{hi} {}-> samples {moved:?}, colour ({}) channels {out_moved:?}{}",
                it.usage,
                if it.half { "(f16) " } else { "" },
                if native { "o0" } else { "pa0" },
                if moved.is_empty() { "   [NOT a texture coordinate]" } else { "   <<< UV" },
            ));
        }
        for r in rows {
            println!("{r}");
        }
        println!("  samples taken: {}", base_coords.len());
    }

    println!("\n-- {fragment_programs} fragment programs; {interpretable} INTERPRETED --");
    for (why, n) in &refused {
        println!("  {n:>4}  {why}");
    }
}

/// >>> THE FALSIFIER FOR THE TWO INSTRUMENTS ABOVE: on every vertex program whose order the
/// >>> CONTAINER establishes independently, the code has to say the same thing.
///
/// A sensitivity analysis is only evidence if it agrees with the cases that are already
/// settled. `VaryingOrder::Known` means the program's own ATTRIBUTES named every declared
/// varying, so the lane layout is established without any of this - which makes those
/// programs the known-good arm. For each one, perturbing the attribute that carries a
/// varying's semantic must move exactly that varying's lanes and no other varying's.
///
/// If this fails, the instrument is wrong and nothing built on it may be believed. If it
/// passes over a whole corpus, the same instrument's answer on an AMBIGUOUS program is
/// evidence of the same kind.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn attribute_sensitivity_agrees_with_the_container_on_known_programs() {
    use vitars_shader::container::{
        ParamCategory, VaryingOrder, VaryingUsage, SEMANTIC_COLOR,
    };
    use vitars_shader::interp::{run, RegFile};

    let Some(dir) = corpus_dir() else {
        println!("set VITARS_GXP_CORPUS to a directory of .gxp blobs");
        return;
    };

    const LANES: usize = 512;
    const KICK: f32 = 0.618_034;
    /// `Parameter::semantic` for TEXCOORD - see `container::SEMANTIC_*`.
    const SEMANTIC_TEXCOORD: u8 = 14;

    let mut checked = 0usize;
    let mut agreed = 0usize;
    let mut disagreed: Vec<String> = Vec::new();
    let mut partial: Vec<String> = Vec::new();

    for (name, bytes) in blobs(&dir) {
        let Ok(program) = Program::parse(&bytes) else { continue };
        if program.kind != ProgramKind::Vertex || program.output_order != VaryingOrder::Known {
            continue;
        }
        // Fewer than two varyings is `Known` trivially and orders nothing.
        if program.output_varyings.len() < 2 {
            continue;
        }
        let Ok(rc) = recompile_vertex(&bytes) else { continue };

        let seed = |f: &mut RegFile| {
            for (i, v) in f.pa.iter_mut().enumerate() {
                *v = 0.125 + i as f32 * 0.0314159;
            }
            for (i, v) in f.sa.iter_mut().enumerate() {
                *v = 0.5 + i as f32 * 0.0271828;
            }
        };
        let mut base = RegFile::with_lanes(LANES);
        seed(&mut base);
        if run(&rc.shader, &mut base).is_err() {
            continue;
        }

        for v in &program.output_varyings {
            // The attribute carrying this varying's semantic, if there is one.
            let want = match v.usage {
                VaryingUsage::Color0 => Some((SEMANTIC_COLOR, 0u8)),
                VaryingUsage::Color1 => Some((SEMANTIC_COLOR, 1)),
                VaryingUsage::TexCoord(k) => Some((SEMANTIC_TEXCOORD, k)),
                _ => None,
            };
            let Some((sem, idx)) = want else { continue };
            let Some(a) = program.parameters.iter().find(|p| {
                p.category == ParamCategory::Attribute && p.semantic == sem && p.semantic_index == idx
            }) else {
                continue;
            };

            let mut f = RegFile::with_lanes(LANES);
            seed(&mut f);
            let lo = a.resource_index.max(0) as usize;
            for c in 0..(a.component_count as usize).clamp(1, 4) {
                if lo + c < f.pa.len() {
                    f.pa[lo + c] += KICK;
                }
            }
            if run(&rc.shader, &mut f).is_err() {
                continue;
            }
            let moved: Vec<usize> = (0..base.o.len())
                .filter(|&l| (f.o[l] - base.o[l]).abs() > 1e-6)
                .collect();
            let lanes: Vec<usize> =
                (v.base_lane as usize..(v.base_lane + v.components) as usize).collect();

            checked += 1;
            // The claim is that the varying STARTS where the container says: moving the
            // attribute that names it must move its BASE lane.
            //
            // Not "every lane of it", which was tried and is wrong: a shader legitimately
            // writes constants into some channels of a colour, and one title's
            // `vert_82c63d50` does exactly that - `in_colour` moves lanes 8 and 9 of a
            // Color0 declared at 8..12, with 10 and 11 written from literals. That is a
            // varying correctly placed at lane 8, not a disagreement about order.
            //
            // Nor is exclusivity asserted: an attribute legitimately reaches other outputs
            // too (a position built from a normal, a fog term derived from a UV).
            let base_moved = moved.contains(&(v.base_lane as usize));
            if base_moved {
                agreed += 1;
                if !lanes.iter().all(|l| moved.contains(l)) {
                    partial.push(format!(
                        "{name}: {:?} at lanes {lanes:?} - {} moves only {:?} (the rest are written from constants)",
                        v.usage,
                        a.name,
                        lanes.iter().filter(|l| moved.contains(l)).collect::<Vec<_>>(),
                    ));
                }
            } else {
                disagreed.push(format!(
                    "{name}: {:?} declared at lanes {lanes:?}, but moving {} moved {moved:?}",
                    v.usage, a.name
                ));
            }
        }
    }

    println!("-- container-established varyings checked against the code: {agreed}/{checked} agree --");
    for d in &disagreed {
        println!("  {d}");
    }
    for p in &partial {
        println!("  (partial, not a disagreement) {p}");
    }
    if checked == 0 {
        // A corpus can legitimately contain no multi-varying program whose attributes name
        // every varying. Say so rather than failing: this test proves nothing here, and a
        // green result would be the more misleading of the two outcomes.
        println!("  NOTHING CHECKABLE in this corpus - this run proves nothing either way");
        return;
    }
    assert!(
        disagreed.is_empty(),
        "{} of {checked} container-established varyings disagree with the code; the \
         sensitivity instrument cannot be trusted on the ambiguous ones",
        disagreed.len()
    );
}

/// >>> THE REFUTATION ABOVE WAS MEASURED OVER THE WRONG POPULATION. THIS RE-RUNS IT OVER
/// >>> THE PAIRS A TITLE ACTUALLY DRAWS.
///
/// `fragment_declaration_order_matches_attribute_established_vertex_order` and
/// `vertex_lane_order_agrees_with_the_fragment_declaration_order` both iterate the CROSS
/// PRODUCT of every vertex blob against every fragment blob, and count any combination the
/// linker does not reject. Most of those combinations are pairings the title never makes -
/// a shadow vertex program against a UI fragment - and a disagreement between two programs
/// that are never drawn together says nothing about the hardware.
///
/// The notes drew that conclusion themselves without acting on it: one title's world
/// renders correctly today under the convention, which it could not if 96% of its REAL
/// pairs were mis-ordered, "so its REAL pairs are among the ones that agree, and the
/// cross-product count overstates the problem".
///
/// So this takes the real pairs. `VITARS_GXP_REAL_PAIRS` points at a file of
/// `vprog hash <h>, fprog hash <h>` lines - exactly what a run prints with
/// `VITARS_GXP_PAIRS=1` - and only those pairings are compared. If they agree, the
/// fragment's declaration order IS a statement about vertex lanes for pairs that exist,
/// and it can supply the order a vertex container leaves unstated.
#[test]
#[ignore = "needs a captured corpus AND a run's real pair list"]
fn the_fragment_declaration_order_agrees_on_pairs_the_title_actually_draws() {
    let Some(dir) = corpus_dir() else {
        println!("set VITARS_GXP_CORPUS");
        return;
    };
    let Some(list) = std::env::var_os("VITARS_GXP_REAL_PAIRS") else {
        println!("set VITARS_GXP_REAL_PAIRS to a file of `vprog hash <h>, fprog hash <h>` lines");
        return;
    };
    let text = std::fs::read_to_string(PathBuf::from(list)).expect("read real-pair list");
    let wanted: Vec<(u64, u64)> = text
        .lines()
        .filter_map(|l| {
            let (v, f) = l.split_once(", fprog hash ")?;
            let v = v.trim().strip_prefix("vprog hash ")?;
            Some((u64::from_str_radix(v.trim(), 16).ok()?, u64::from_str_radix(f.trim(), 16).ok()?))
        })
        .collect();
    assert!(!wanted.is_empty(), "no pairs parsed - the list format changed");

    // Index the corpus by content hash, which is what a run prints and what survives the
    // guest addresses differing between runs.
    let mut by_hash: BTreeMap<u64, (String, Vec<u8>, Program)> = BTreeMap::new();
    for (name, bytes) in blobs(&dir) {
        if let Ok(p) = Program::parse(&bytes) {
            by_hash.insert(p.hash, (name, bytes, p));
        }
    }

    let (mut agree, mut disagree, mut few, mut missing) = (0usize, 0usize, 0usize, 0usize);
    let mut rows: Vec<String> = Vec::new();
    for (vh, fh) in &wanted {
        let (Some((vn, _, vp)), Some((fname, _, fp))) = (by_hash.get(vh), by_hash.get(fh)) else {
            missing += 1;
            continue;
        };
        let vorder: Vec<_> = vp.output_varyings.iter().map(|o| o.usage).collect();
        let forder: Vec<_> = fp.interpolants.iter().map(|it| it.usage).collect();
        let shared: Vec<_> = vorder.iter().filter(|u| forder.contains(u)).copied().collect();
        let fshared: Vec<_> = forder.iter().filter(|u| vorder.contains(u)).copied().collect();
        if shared.len() < 2 {
            few += 1;
            continue;
        }
        if shared == fshared {
            agree += 1;
        } else {
            disagree += 1;
            rows.push(format!(
                "    {vn} + {fname}\n vertex order   {shared:?}\n fragment order {fshared:?}"
            ));
        }
    }
    println!(
        "REAL pairs: {} agree, {} DISAGREE, {} had <2 shared varyings, {} not in this corpus \
         (of {} listed)",
        agree,
        disagree,
        few,
        missing,
        wanted.len()
    );
    for r in &rows {
        println!("{r}");
    }
}

/// Every (vertex, fragment) pairing in the corpus, tallied by whether it LINKS and - when it
/// does not - by the reason. One number per reason, so a change to the linker can be read as
/// "this many pairings moved" instead of by eye.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn tally_pair_link_outcomes() {
    let Some(dir) = corpus_dir() else {
        println!("set VITARS_GXP_CORPUS");
        return;
    };
    let all = blobs(&dir);
    let verts: Vec<_> = all
        .iter()
        .filter(|(_, b)| {
            Program::parse(b).map(|p| p.kind == ProgramKind::Vertex).unwrap_or(false)
        })
        .collect();
    let frags: Vec<_> = all
        .iter()
        .filter(|(_, b)| {
            Program::parse(b).map(|p| p.kind == ProgramKind::Fragment).unwrap_or(false)
        })
        .collect();

    let mut ok = 0usize;
    let mut by_reason: BTreeMap<String, usize> = BTreeMap::new();
    for (_, vb) in &verts {
        for (_, fb) in &frags {
            match link_programs(vb, fb) {
                Ok(_) => ok += 1,
                Err(e) => {
                    // Collapse the variant's payload so the tally groups by CAUSE.
                    let s = format!("{e}");
                    let head: String = s.chars().take(60).collect();
                    *by_reason.entry(head).or_default() += 1;
                }
            }
        }
    }
    println!(
        "{} vertex x {} fragment = {} pairings: {ok} LINK",
        verts.len(),
        frags.len(),
        verts.len() * frags.len()
    );
    let mut rows: Vec<_> = by_reason.into_iter().collect();
    rows.sort_by_key(|r| std::cmp::Reverse(r.1));
    for (why, n) in rows.iter().take(12) {
        println!("  {n:>6}  {why}");
    }
}

/// Which output lanes a vertex program copies STRAIGHT out of a named attribute, and whether
/// the varying sitting on those lanes carries that attribute's semantic.
///
/// # Why this witness, and why it is not `attribute_order`
/// `container::attribute_order` already reads an order off the attributes, but only when the
/// semantics cover the declared varying set EXACTLY - a passthrough program. Almost no real
/// program is one: it forwards two of its four inputs and computes the rest, so the cover
/// fails and the whole reading is discarded, convention or nothing.
///
/// A forwarding MOVE is evidence even when the cover is not exact. `mov Output[n] <-
/// PrimaryAttr[m]` says lane `n` receives the attribute holding register `m`, and that
/// attribute's semantic says which varying that is. It is a statement about ONE lane, so it
/// survives the other varyings being computed - and one such statement is enough to refuse a
/// layout that puts a TEXCOORD attribute into a COLOR varying.
///
/// This test does not change the linker. It counts how often each candidate order - the
/// canonical convention, and the paired fragment's declaration order - is CONTRADICTED by a
/// program's own forwarding moves, per corpus. That is the measurement the varying-order
/// question has been missing: both candidate readings have a render oracle that likes them and
/// a render oracle that does not, and neither has ever been asked what the vertex code says.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn forwarding_moves_that_contradict_a_varying_order() {
    use vitars_shader::container::{
        VaryingUsage, SEMANTIC_COLOR, SEMANTIC_FOGCOORD, SEMANTIC_TEXCOORD,
    };
    use vitars_shader::ir::{Bank, Op};

    let Some(dir) = corpus_dir() else {
        eprintln!("VITARS_GXP_CORPUS not set - nothing to analyse");
        return;
    };

    // The varying an attribute's semantic names, or `None` for one that is not a varying usage
    // (position, normals, blend weights - consumed rather than forwarded).
    fn attr_usage(p: &vitars_shader::container::Parameter) -> Option<VaryingUsage> {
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

    let (mut programs, mut with_evidence, mut convention_ok, mut convention_bad) =
        (0usize, 0usize, 0usize, 0usize);
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        if p.kind != ProgramKind::Vertex || p.output_varyings.len() < 2 {
            continue;
        }
        programs += 1;

        // PA register -> the attribute that holds it. An attribute occupies
        // `resource_index .. resource_index + component_count` registers of the PA bank.
        let attr_at = |reg: usize| {
            p.parameters.iter().find(|a| {
                a.category == vitars_shader::container::ParamCategory::Attribute
                    && a.resource_index >= 0
                    && reg >= a.resource_index as usize
                    && reg < a.resource_index as usize + a.component_count as usize
            })
        };

        // The forwarding moves: `Output[n].c <- PrimaryAttr[m]`, one claim per written channel.
        // Only a MOVE counts - anything that computes with the value says nothing about which
        // varying the value IS.
        let shader = vitars_shader::usse::decode_shader(&p);
        let mut claims: Vec<(usize, VaryingUsage, String)> = Vec::new();
        for instr in &shader.instrs {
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
                let src_reg = s.index as usize + s.swizzle[c] as usize;
                let Some(a) = attr_at(src_reg) else { continue };
                let Some(u) = attr_usage(a) else { continue };
                claims.push((d.index as usize + c, u, a.name.clone()));
            }
        }
        if claims.is_empty() {
            continue;
        }
        with_evidence += 1;

        // Judge the CONVENTION (the order the container placed) against them.
        let usage_at = |lane: usize| {
            p.output_varyings
                .iter()
                .find(|v| {
                    lane >= v.base_lane as usize
                        && lane < v.base_lane as usize + v.components as usize
                })
                .map(|v| v.usage)
        };
        let bad: Vec<String> = claims
            .iter()
            .filter_map(|(lane, want, aname)| match usage_at(*lane) {
                // A lane inside no declared run is not a varying claim at all (scratch use of
                // the output bank, which this corpus does contain), so it is not evidence.
                None => None,
                Some(got) if got == *want => None,
                Some(got) => Some(format!("lane {lane} <- {aname} ({want:?}) but the layout says {got:?}")),
            })
            .collect();
        if bad.is_empty() {
            convention_ok += 1;
            continue;
        }
        convention_bad += 1;
        let layout: Vec<String> = p
            .output_varyings
            .iter()
            .map(|v| format!("{:?}@{}..{}", v.usage, v.base_lane, v.base_lane + v.components))
            .collect();
        println!("{name} CONTRADICTED ({:?})  layout {}", p.output_order, layout.join(" "));
        for b in &bad {
            println!("    {b}");
        }
    }
    println!(
        "\nforwarding-move witness: {programs} vertex programs, {with_evidence} forward at least \
         one named attribute, {convention_ok} agree with the placed order, {convention_bad} \
         CONTRADICT it"
    );
}

/// Every instruction of the USSE MEMORY-ACCESS family in the corpus, with the fields the
/// distilled spec establishes - so the field that is NOT established can be looked at across
/// real shipped shaders instead of reasoned about.
///
/// # Why this is the next step and not an emitter
/// The USSE memory-access notes (reference material, held outside the repo) have the whole
/// 64-bit layout of group 0x1d (load) and 0x1e (store), which share one format, and it is
/// explicit that emit must stay blocked: the general case reads ARBITRARY GUEST MEMORY through
/// a register-held byte pointer, which WGSL cannot express without a storage-buffer binding,
/// and **the variant selector that would say which of the three address spaces (absolute /
/// local / thread) applies is not established.** The only unclaimed multi-value fields are
/// `mode` (41:40) and `addr_mode` (43:42). Resolving those comes BEFORE any emitter.
///
/// This is the cheapest evidence available for that: what values those two fields actually
/// take in shipped shaders, and what they co-vary with. A field that is constant across every
/// instruction in every title is not a selector; one that tracks the source BANK is a strong
/// hint about what it selects.
///
/// It asserts nothing. It is an instrument, and it prints a table.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn usse_memory_group_field_census() {
    let Some(dir) = corpus_dir() else {
        eprintln!("VITARS_GXP_CORPUS not set - nothing to analyse");
        return;
    };
    // The spec's bit table. Named here rather than imported because the decoder does not
    // decode this group's operands at all - that is the whole point of the census.
    let f = |w: u64, hi: u32, lo: u32| ((w >> lo) & ((1u64 << (hi - lo + 1)) - 1)) as u32;
    // `(direction, mode, addr_mode, data_type, src0 bank+ext, mask_count+1)` -> how many, and
    // one example name.
    let mut rows: BTreeMap<(u32, u32, u32, u32, u32, u32), (usize, String)> = BTreeMap::new();
    let mut programs = 0usize;
    // Second table, for the ONE field that still blocks this group on a shipped title:
    // `moe_expand` (bit 53) against the element count, and against whether ANY SMLSI has
    // executed earlier in the same program. "Expansion" can only be the identity while the
    // MOE state is its default `Increment(1)` and there is a single element to expand, so
    // those two columns are what decide whether the blocked case needs a semantics at all.
    let mut moe: BTreeMap<(u32, u32, u32, bool), (usize, String)> = BTreeMap::new();
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        // >>> BOTH STREAMS. This census walked the PRIMARY only, and every memory load of a
        // shipped baseball title's world materials is in the SECONDARY - the driver-run
        // program that fills the SA file from the bound uniform buffers. So the reading it
        // established for `moe_expand` ("set only ever with a single element, and only in
        // programs where no SMLSI has run") was measured on a domain that excluded the
        // instructions the question is actually about.
        let shader = vitars_shader::usse::decode_shader(&p);
        let secondary = vitars_shader::usse::decode_secondary_shader(&p);
        let mut hit = false;
        let mut smlsi_seen = false;
        for instr in secondary.instrs.iter().chain(shader.instrs.iter()) {
            if vitars_shader::usse::decode::is_smlsi(instr.raw) {
                smlsi_seen = true;
            }
            if instr.group != 0x1d && instr.group != 0x1e {
                continue;
            }
            hit = true;
            let w = instr.raw;
            let key = (
                f(w, 60, 59),                      // direction: 01 load, 10 store
                f(w, 41, 40),                      // mode - NOT ESTABLISHED
                f(w, 43, 42),                      // addr_mode - NOT ESTABLISHED
                f(w, 37, 36),                      // data_type
                f(w, 50, 50) * 2 + f(w, 34, 34),   // src0 bank ext:bank
                f(w, 47, 44) + 1,                  // elements
            );
            let e = rows.entry(key).or_insert((0, name.clone()));
            e.0 += 1;
            let mk = (f(w, 60, 59), f(w, 53, 53), f(w, 47, 44) + 1, smlsi_seen);
            let e = moe.entry(mk).or_insert((0, name.clone()));
            e.0 += 1;
        }
        if hit {
            programs += 1;
        }
    }
    println!(
        "\n-- USSE memory group census: {} distinct field combinations over {programs} programs --",
        rows.len()
    );
    println!("  dir mode addr type src0(ext:bank)  elems  count  example");
    for ((dir_, mode, addr_mode, ty, src0, elems), (n, example)) in &rows {
        let dirn = match dir_ {
            1 => "LD",
            2 => "ST",
            _ => "??",
        };
        let bank = match src0 {
            0 => "TEMP",
            1 => "PRIMATTR",
            2 => "OUTPUT",
            _ => "SECATTR",
        };
        println!(
            "  {dirn}  {mode}    {addr_mode}    {ty}    {bank:<9} {elems:<5}  {n:<5}  {example}"
        );
    }
    // >>> EVERY `moe_expand` LOAD'S IMMEDIATE OFFSET, against the program's own declared
    // parameters. The bit is allowed through on the argument that a SINGLE element has no
    // second iteration to step to; if that is right the offset it reads must land where a
    // parameter does, and if it is wrong the offsets will sit systematically beside one.
    {
        let mut off_rows: BTreeMap<(u32, bool), (usize, String)> = BTreeMap::new();
        for (name, bytes) in blobs(&dir) {
            let Ok(p) = Program::parse(&bytes) else { continue };
            // Every register a declared uniform STARTS at, in this program's own terms.
            let starts: std::collections::BTreeSet<i32> =
                p.parameters.iter().map(|q| q.resource_index).collect();
            let sec = vitars_shader::usse::decode_secondary_shader(&p);
            let pri = vitars_shader::usse::decode_shader(&p);
            for instr in sec.instrs.iter().chain(pri.instrs.iter()) {
                let w = instr.raw;
                if (instr.group != 0x1d && instr.group != 0x1e) || f(w, 53, 53) == 0 {
                    continue;
                }
                let off = f(w, 13, 7) + f(w, 6, 0);
                let on_start = starts.contains(&(off as i32));
                let prev_start = starts.contains(&(off as i32 - 1));
                let e = off_rows.entry((off, on_start || prev_start)).or_insert((0, name.clone()));
                e.0 += 1;
                let _ = prev_start;
            }
        }
    // >>> DOES A `moe_expand` LOAD CLOBBER A LITERAL THE PROGRAM STILL NEEDS?
    //
    // The destination of one of these is an SA register, and this title's DATA container also
    // places LITERALS in SA registers. If the load's destination lands on a literal that a LATER
    // instruction reads, then either the guest is deliberately reusing the register (legitimate
    // - the literal's last use is before the load) or the DESTINATION is mis-decoded the way the
    // offset was. The two are told apart by WHERE the literal is last read: after the load, the
    // program would be reading data it did not put there.
    {
        let mut rows: BTreeMap<(bool, bool), (usize, String)> = BTreeMap::new();
        for (name, bytes) in blobs(&dir) {
            let Ok(p) = Program::parse(&bytes) else { continue };
            let lits: std::collections::BTreeSet<u32> =
                p.literals.iter().map(|l| l.0).collect();
            if lits.is_empty() {
                continue;
            }
            let sec = vitars_shader::usse::decode_secondary_shader(&p);
            let pri = vitars_shader::usse::decode_shader(&p);
            for instr in sec.instrs.iter() {
                let w = instr.raw;
                if (instr.group != 0x1d && instr.group != 0x1e) || f(w, 53, 53) == 0 {
                    continue;
                }
                let Some(d) = instr.dest.as_ref() else { continue };
                let dst = d.index as u32;
                let on_literal = lits.contains(&dst);
                // Is that register read by the PRIMARY, i.e. after every secondary load?
                let read_later = pri.instrs.iter().any(|i| {
                    i.srcs.iter().any(|o| {
                        matches!(o.bank, vitars_shader::ir::Bank::SecondaryAttr)
                            && o.index as u32 == dst
                    })
                });
                let e = rows.entry((on_literal, read_later)).or_insert((0, name.clone()));
                e.0 += 1;
            }
        }
        println!("
-- moe_expand LOAD destinations: does the dest hold a LITERAL, and is it read by the PRIMARY? --");
        println!("  dest_is_a_literal  read_by_primary  count  example");
        for ((lit, later), (n, example)) in &rows {
            println!("  {lit:<18} {later:<16} {n:<6} {example}");
        }
    }
        println!("
-- moe_expand LOAD offsets (in registers): odd? on a declared parameter start? --");
        println!("  offset  odd    lands_on_or_after_a_param_start  count  example");
        for ((off, near), (n, example)) in &off_rows {
            println!("  {off:<7} {:<6} {near:<31} {n:<6} {example}", off % 2 == 1);
        }
    }
    println!("
-- moe_expand (bit 53) x elements x SMLSI-earlier-in-program --");
    println!("  dir  moe_expand  elems  smlsi_before  count  example");
    for ((dir_, m, elems, smlsi), (n, example)) in &moe {
        let dirn = match dir_ {
            1 => "LD",
            2 => "ST",
            _ => "??",
        };
        println!("  {dirn}   {m}           {elems:<5}  {smlsi:<12}  {n:<5}  {example}");
    }
}

/// >>> WHICH SAMPLER VARIANTS THE CORPUS ACTUALLY CONTAINS - by `lod_mode`, sub-behaviour,
/// >>> coordinate count and coordinate precision, straight off the WORDS.
///
/// The emitter picks a different WGSL builtin per LOD mode - `textureSample`,
/// `textureSampleBias`, `textureSampleLevel`, `textureSampleGrad` - and picking the wrong one
/// is a visibly wrong image rather than a compile error. Which of those four paths any test has
/// ever run was not recorded anywhere, so "the sampler group is covered" was a claim about the
/// group and not about its variants.
///
/// >>> IT COUNTS WORDS, NOT DECODED INSTRUCTIONS, and that distinction is the whole point. A
/// variant the decoder BLOCKS never becomes an `Op::Tex`, so a census over decoded programs
/// would report exactly zero of precisely the variants that are unimplemented - the ones worth
/// knowing about. The fields here are read at the positions `decode_grp_tex` documents.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn sampler_variant_census() {
    use std::collections::BTreeMap;
    let Some(dir) = corpus_dir() else { return };
    let f = |w: u64, hi: u32, lo: u32| (w >> lo) & ((1u64 << (hi - lo + 1)) - 1);
    let mut lod: BTreeMap<u64, usize> = BTreeMap::new();
    let mut sb: BTreeMap<u64, usize> = BTreeMap::new();
    let mut dim: BTreeMap<u64, usize> = BTreeMap::new();
    let mut blocked: BTreeMap<String, usize> = BTreeMap::new();
    let (mut words, mut progs) = (0usize, 0usize);
    for (_, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        let mut here = 0usize;
        for w in p.code.iter().chain(p.secondary_code.iter()) {
            if (w >> 59) & 0x1f != 0x1c {
                continue;
            }
            words += 1;
            here += 1;
            *lod.entry(f(*w, 41, 40)).or_default() += 1;
            *sb.entry(f(*w, 38, 37)).or_default() += 1;
            *dim.entry(f(*w, 43, 42) + 1).or_default() += 1;
            // What the DECODER makes of the same word - the other half of the question, and the
            // half that says whether a variant the corpus contains is one we can translate.
            if let Some(why) = vitars_shader::usse::decode(*w).blocked {
                *blocked.entry(why.to_string()).or_default() += 1;
            }
        }
        if here > 0 {
            progs += 1;
        }
    }
    let name = |m: u64| match m {
        0 => "implicit (textureSample)",
        1 => "bias     (textureSampleBias)",
        2 => "level    (textureSampleLevel)",
        _ => "gradient (textureSampleGrad)",
    };
    println!("\n=== SAMPLER VARIANTS IN THE CORPUS: {words} group-0xE0 words in {progs} programs ===");
    println!("  by lod_mode (41:40) - each is a DIFFERENT WGSL builtin:");
    for m in 0..4u64 {
        println!("    {} {:>6}", name(m), lod.get(&m).copied().unwrap_or(0));
    }
    println!("  by sb_mode (38:37) - 0 is the ordinary sample, 3 the gather:");
    for (k, n) in &sb {
        println!("    {k} {n:>6}");
    }
    println!("  by coordinate count (dim 43:42, base-1):");
    for (k, n) in &dim {
        println!("    {k}D {n:>6}");
    }
    println!("  of those words, the ones the DECODER refuses, by reason:");
    if blocked.is_empty() {
        println!("    (none - every sampler word in the corpus decodes)");
    }
    let mut rows: Vec<_> = blocked.iter().collect();
    rows.sort_by_key(|(_, n)| std::cmp::Reverse(**n));
    for (why, n) in rows {
        println!("    {n:>6}  {why}");
    }
    assert!(words > 0, "no sampler words in this corpus - the census measured nothing");
}

/// Census of the 0x18 DOT group's bits 47:44 - the four bits every group with a documented
/// `repeat_count` puts it at, and which this group's own field table names `unk7`, `abs_op2`,
/// `swz_en_strange1`, `swz_en_strange0`.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn dot_repeat_field_census() {
    use std::collections::BTreeMap;
    let Some(dir) = corpus_dir() else { return };
    let mut hist: BTreeMap<u64, usize> = BTreeMap::new();
    let mut blobs_with: BTreeMap<String, Vec<(usize, u64)>> = BTreeMap::new();
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        for (i, w) in p.code.iter().chain(p.secondary_code.iter()).enumerate() {
            if (w >> 59) & 0x1f != 0x03 {
                continue;
            }
            // opcode2 (word bit 53) splits DOT (0) from MAD (1).
            if (w >> 53) & 1 != 0 {
                continue;
            }
            let f = (w >> 44) & 0xf;
            *hist.entry(f).or_default() += 1;
            if f != 0 {
                blobs_with.entry(name.clone()).or_default().push((i, *w));
            }
        }
    }
    println!("0x18 DOT bits 47:44 histogram:");
    for (v, n) in &hist {
        println!("  {v:#04x} (unk7={} abs_op2={} strange1={} strange0={}): {n}", v >> 3, (v >> 2) & 1, (v >> 1) & 1, v & 1);
    }
    println!("blobs with a non-zero field: {}", blobs_with.len());
    for (name, ws) in blobs_with.iter().take(20) {
        let list: Vec<String> = ws.iter().map(|(i, w)| format!("#{i}={w:#018x}")).collect();
        println!("  {name}: {}", list.join(" "));
    }
}

/// Census of the 0xD0 `mad` group (opcode1 = 0x1a): every word in the corpus, every bit
/// position's set-count, and the distinct words with the programs they appear in.
///
/// The wiki gives this group's opcode1, its 3-bit predicate (58:56), a reserved-zero at bit 53,
/// a `modifier` at 52 (`s0`/`s1`) and a `data_format` at 41 (u32/i32) - and marks EVERY operand
/// byte "?". This is the raw material for settling the rest.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn group_d0_word_census() {
    let Some(dir) = corpus_dir() else { return };
    let mut hist: BTreeMap<u64, Vec<(String, usize)>> = BTreeMap::new();
    let mut bit_set = [0usize; 64];
    let mut total = 0usize;
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        for (i, w) in p.code.iter().chain(p.secondary_code.iter()).enumerate() {
            if (w >> 59) & 0x1f != 0x1a {
                continue;
            }
            total += 1;
            for b in 0..64 {
                if (w >> b) & 1 != 0 {
                    bit_set[b] += 1;
                }
            }
            hist.entry(*w).or_default().push((name.clone(), i));
        }
    }
    println!("\n-- 0xD0 group: {total} words, {} distinct --", hist.len());
    println!("bit set-counts (bit: count/total):");
    for b in (0..64).rev() {
        let c = bit_set[b];
        let tag = if c == 0 { "ZERO" } else if c == total { "ONE " } else { "vary" };
        println!("  bit {b:>2}: {c:>4}/{total}  {tag}");
    }
    println!("\ndistinct words:");
    for (w, uses) in &hist {
        let names: Vec<String> =
            uses.iter().take(6).map(|(n, i)| format!("{n}#{i}")).collect();
        println!("  {w:#018x}  x{:<4} {}", uses.len(), names.join(" "));
    }
}

/// Census of INTERNAL-REGISTER def-use across the corpus, split by the PRECISION of the
/// instruction that writes and the one that reads.
///
/// The emitter reads every bank at the instruction's own precision, so an F16 instruction
/// reading `i0` takes two 32-bit registers as four packed halves while an F32 one takes four
/// registers as four floats. If a single internal register is routinely written at one
/// precision and read at the other, that model cannot be what the hardware does - the two
/// readings do not even touch the same registers.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn internal_register_def_use_precision_census() {
    use vitars_shader::ir::{Bank, Op};
    let Some(dir) = corpus_dir() else { return };
    // (writer half, reader half) -> (uses, one example)
    let mut pairs: BTreeMap<(bool, bool), (usize, String)> = BTreeMap::new();
    let mut mixed_programs = 0usize;
    let mut programs = 0usize;
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        for shader in [
            vitars_shader::usse::decode_shader(&p),
            vitars_shader::usse::decode_secondary_shader(&p),
        ] {
            if shader.instrs.is_empty() {
                continue;
            }
            programs += 1;
            // The precision the last writer of each internal LANE used, or `None` if no
            // instruction has written it yet in stream order.
            let mut wrote: [Option<bool>; 16] = [None; 16];
            let mut mixed_here = false;
            for instr in &shader.instrs {
                if matches!(instr.op, Op::Branch { .. } | Op::Nop) {
                    continue;
                }
                for src in &instr.srcs {
                    if !matches!(src.bank, Bank::Internal) {
                        continue;
                    }
                    // Every lane this read touches under the CURRENT model, so the tally is
                    // about the model actually in the emitter and not an idealised one.
                    for c in 0..4usize {
                        if !instr.write_mask[c] {
                            continue;
                        }
                        let half = instr.source_half_precision();
                        let lane = src.index as usize
                            + if half { c >> 1 } else { c };
                        let Some(Some(w)) = wrote.get(lane).copied() else { continue };
                        let e = pairs.entry((w, half)).or_insert((0, name.clone()));
                        e.0 += 1;
                        if w != half {
                            mixed_here = true;
                        }
                    }
                }
                let Some(d) = instr.dest else { continue };
                if !matches!(d.bank, Bank::Internal) {
                    continue;
                }
                for c in 0..4usize {
                    if !instr.write_mask[c] {
                        continue;
                    }
                    let lane = d.index as usize
                        + if instr.half_precision { c >> 1 } else { c };
                    if let Some(slot) = wrote.get_mut(lane) {
                        *slot = Some(instr.half_precision);
                    }
                }
            }
            if mixed_here {
                mixed_programs += 1;
            }
        }
    }
    println!(
        "\n-- internal-register def-use precision over {programs} programs \
         ({mixed_programs} mix precisions on one lane) --"
    );
    for ((w, r), (n, example)) in &pairs {
        let name = |h: &bool| if *h { "f16" } else { "f32" };
        println!("  written {} -> read {}: {n:<6} e.g. {example}", name(w), name(r));
    }
}

/// Every instruction that touches an internal register, in the programs that read one at a
/// DIFFERENT precision from the one that wrote it - the whole evidence for what an internal
/// register's storage format is.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn internal_register_mixed_precision_programs() {
    use vitars_shader::ir::{Bank, Op};
    let Some(dir) = corpus_dir() else { return };
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        let shader = vitars_shader::usse::decode_shader(&p);
        let touches = |i: &vitars_shader::ir::Instr| {
            i.dest.is_some_and(|d| matches!(d.bank, Bank::Internal))
                || i.srcs.iter().any(|s| matches!(s.bank, Bank::Internal))
        };
        let halves: Vec<bool> = shader
            .instrs
            .iter()
            .filter(|i| touches(i) && !matches!(i.op, Op::Branch { .. } | Op::Nop))
            .map(|i| i.half_precision)
            .collect();
        if halves.iter().any(|&h| h) && halves.iter().any(|&h| !h) {
            println!("\n== {name}");
            for (at, instr) in shader.instrs.iter().enumerate() {
                if !touches(instr) {
                    continue;
                }
                println!(
                    "  #{at:<3} {:<10} half={} mask={:?} dst={:?} srcs={:?}",
                    instr.op.mnemonic(),
                    instr.half_precision,
                    instr.write_mask,
                    instr.dest.map(|d| (d.bank, d.index)),
                    instr
                        .srcs
                        .iter()
                        .map(|s| (s.bank, s.index, s.swizzle))
                        .collect::<Vec<_>>()
                );
            }
        }
    }
}

/// A digest of every blob's recompiled WGSL, so an emitter change can be diffed over the whole
/// corpus at once: run it before and after, and the blobs whose line differs are exactly the
/// ones the change touched.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn digest_every_blob_wgsl() {
    let Some(dir) = corpus_dir() else { return };
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else {
            println!("{name} PARSE-FAIL");
            continue;
        };
        let body = match p.kind {
            ProgramKind::Vertex => recompile_vertex(&bytes).map(|m| m.wgsl_body),
            _ => recompile_fragment(&bytes).map(|m| m.wgsl_body),
        };
        match body {
            Ok(w) => {
                // FNV-1a over the emitted text: stable, dependency-free, and enough to say
                // "this blob's output changed".
                let mut h: u64 = 0xcbf29ce484222325;
                for b in w.as_bytes() {
                    h ^= *b as u64;
                    h = h.wrapping_mul(0x100000001b3);
                }
                println!("{name} {h:016x} {}", w.len());
            }
            Err(e) => println!("{name} BLOCKED {e}"),
        }
    }
}

/// Every distinct word of one opcode group across the corpus, with the programs it appears in.
/// Set `VITARS_GXP_GROUP` to the 5-bit `opcode1` value in hex (e.g. `0f` for VTSTMSK).
///
/// Reads the parsed CODE region rather than the file, so string tables and parameter data
/// cannot masquerade as instructions - which a raw byte scan for a top-five-bit pattern
/// otherwise does, in quantity.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS and VITARS_GXP_GROUP"]
fn group_word_census() {
    let Some(dir) = corpus_dir() else { return };
    let Some(group) = std::env::var("VITARS_GXP_GROUP")
        .ok()
        .and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok())
    else {
        eprintln!("set VITARS_GXP_GROUP=<opcode1 in hex>");
        return;
    };
    let mut hist: BTreeMap<u64, Vec<(String, usize)>> = BTreeMap::new();
    let mut bit_set = [0usize; 64];
    let mut total = 0usize;
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        for (i, w) in p.code.iter().chain(p.secondary_code.iter()).enumerate() {
            if (w >> 59) & 0x1f != group {
                continue;
            }
            total += 1;
            for (b, slot) in bit_set.iter_mut().enumerate() {
                if (w >> b) & 1 != 0 {
                    *slot += 1;
                }
            }
            hist.entry(*w).or_default().push((name.clone(), i));
        }
    }
    println!("\n-- group {group:#04x}: {total} words, {} distinct --", hist.len());
    let varying: Vec<usize> =
        (0..64).rev().filter(|&b| bit_set[b] != 0 && bit_set[b] != total).collect();
    let ones: Vec<usize> = (0..64).rev().filter(|&b| bit_set[b] == total && total > 0).collect();
    println!("  always set: {ones:?}");
    println!("  varying:    {varying:?}");
    for (w, uses) in &hist {
        let names: Vec<String> = uses.iter().take(6).map(|(n, i)| format!("{n}#{i}")).collect();
        println!("  {w:#018x}  x{:<4} {}", uses.len(), names.join(" "));
    }
}

/// Every program that carries a 0xE8 memory load, with the uniform-buffer shape the memory
/// window resolves against - or the reason it does not.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn memory_window_resolution_census() {
    use vitars_shader::container::ParamCategory;
    use vitars_shader::ir::Op;
    let Some(dir) = corpus_dir() else { return };
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        let shader = vitars_shader::usse::decode_shader(&p);
        // BOTH streams: a program whose only loads are in its prologue resolves windows too.
        let secondary = vitars_shader::usse::decode_secondary_shader(&p);
        if !shader.instrs.iter().chain(secondary.instrs.iter()).any(|i| matches!(i.op, Op::MemLoad { .. })) {
            continue;
        }
        let sa_resident = p.sa_uniform_buffers();
        println!("\n== {name} ({:?})", p.kind);
        println!("  window: {:?}", vitars_shader::module::resolve_mem_windows(&p, &shader));
        println!("  sa-resident buffers: {sa_resident:?}");
        println!("  +0x78 bindings: {:?}", p.uniform_buffer_bindings);
        for c in &p.containers {
            println!("    CONTAINER {} @ sa[{}] x{}", c.index, c.base_sa, c.size_regs);
        }
        for par in &p.parameters {
            if par.category != ParamCategory::UniformBuffer {
                continue;
            }
            println!(
                "    UB param name={:?} resource_index={} array_size={} container={}",
                par.name, par.resource_index, par.array_size, par.container_index
            );
        }
    }
}

/// For every program with a 0xE8 memory load: which SA registers at or above the DATA
/// container it READS, and which instruction reads each. The +0x78 table places a bound
/// buffer's guest ADDRESS in one of those registers, so this is what says whether a table
/// entry is live.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn data_container_sa_reads_census() {
    use vitars_shader::ir::{Bank, Op};
    let Some(dir) = corpus_dir() else { return };
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        let shader = vitars_shader::usse::decode_shader(&p);
        if !shader.instrs.iter().any(|i| matches!(i.op, Op::MemLoad { .. })) {
            continue;
        }
        let Some(data) = p.containers.iter().find(|c| c.index == 19) else { continue };
        println!("\n== {name}: DATA @ sa[{}] x{}", data.base_sa, data.size_regs);
        let lo = u32::from(data.base_sa);
        let hi = lo + u32::from(data.size_regs);
        let mut seen: BTreeMap<u32, Vec<String>> = BTreeMap::new();
        for (at, instr) in shader.instrs.iter().enumerate() {
            for src in &instr.srcs {
                if src.bank != Bank::SecondaryAttr {
                    continue;
                }
                let r = u32::from(src.index);
                if r < lo || r >= hi {
                    continue;
                }
                seen.entry(r).or_default().push(format!("#{at} {}", instr.op.mnemonic()));
            }
        }
        for (r, who) in &seen {
            let lit = p.literals.iter().find(|(reg, _)| *reg == *r).map(|(_, v)| *v);
            println!("  sa[{r}] slot {} literal={lit:?} read by {}", r - lo, who.join(", "));
        }
    }
}

/// Every AMBIGUOUS-order vertex program with the two verdicts the linker's convention gate can
/// return: the STRICT one it uses today (every written lane inside a run AND every run's first
/// lane written) and the one `assumed_varying_orders_the_vertex_code_contradicts` established
/// (only a write BELOW the top of the layout that no run covers refutes a layout).
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn ambiguous_order_convention_gate_census() {
    use vitars_shader::container::VaryingOrder;
    
    const POSITION_LANES: usize = 4;
    let Some(dir) = corpus_dir() else { return };
    let (mut n, mut both, mut relaxed_only, mut neither) = (0usize, 0usize, 0usize, 0usize);
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        if p.kind != ProgramKind::Vertex || p.output_order != VaryingOrder::Ambiguous {
            continue;
        }
        n += 1;
        let shader = vitars_shader::usse::decode_shader(&p);
        let written = vitars_shader::usse::written_output_lanes(&shader);
        let in_a_run = |lane: usize| {
            lane < POSITION_LANES
                || p.output_varyings.iter().any(|v| {
                    let lo = v.base_lane as usize;
                    lane >= lo && lane < lo + v.components as usize
                })
        };
        let top = p
            .output_varyings
            .iter()
            .map(|v| v.base_lane as usize + v.components as usize)
            .max()
            .unwrap_or(0);
        let stray: Vec<usize> =
            written.iter().enumerate().filter(|&(l, &w)| w && !in_a_run(l)).map(|(l, _)| l).collect();
        let inside: Vec<usize> = stray.iter().copied().filter(|&l| l < top).collect();
        let above: Vec<usize> = stray.iter().copied().filter(|&l| l >= top).collect();
        let unstarted: Vec<String> = p
            .output_varyings
            .iter()
            .filter(|v| !written.get(v.base_lane as usize).copied().unwrap_or(false))
            .map(|v| format!("{:?}@{}", v.usage, v.base_lane))
            .collect();
        let strict = stray.is_empty() && unstarted.is_empty();
        let relaxed = inside.is_empty();
        match (strict, relaxed) {
            (true, _) => both += 1,
            (false, true) => relaxed_only += 1,
            (false, false) => neither += 1,
        }
        println!(
            "{name}: varyings={} strict={strict} relaxed={relaxed} inside={inside:?} \
             above={above:?} unstarted=[{}]",
            p.output_varyings.len(),
            unstarted.join(" ")
        );
    }
    println!(
        "\nambiguous-order vertex programs: {n}; {both} pass both gates, {relaxed_only} pass only \
         the established (relaxed) one, {neither} pass neither"
    );
}

/// The closure behind the group-0x1a reading: EVERY group-0x1a instruction in the corpus is
/// part of a well-formed multiply-add pair, so the step semantics are only ever used where the
/// pair's net result is the same under every reading of `sn` that survives (see
/// `decode_grp_imad32_step`).
///
/// This is the statement that would break first if a new title used the group differently, and
/// it is the one that makes the decode safe rather than merely plausible - so it ASSERTS.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn every_imad_step_is_part_of_a_pair() {
    use vitars_shader::ir::Op;
    let Some(dir) = corpus_dir() else { return };
    let (mut steps, mut programs) = (0usize, 0usize);
    let mut lone: Vec<String> = Vec::new();
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        let shader = vitars_shader::usse::decode_shader(&p);
        let mut here = 0usize;
        for (at, instr) in shader.instrs.iter().enumerate() {
            if !matches!(instr.op, Op::IntMadStep { .. }) {
                continue;
            }
            here += 1;
            steps += 1;
            if let Some(why) = instr.blocked {
                lone.push(format!("{name}#{at}: {why}"));
            }
        }
        if here > 0 {
            programs += 1;
        }
    }
    println!("group 0x1a: {steps} steps over {programs} programs, {} not in a pair", lone.len());
    assert!(lone.is_empty(), "a group-0x1a step outside a well-formed pair:\n{}", lone.join("\n"));
}

/// The closure behind the group-0xE0 GATHER reading: every gather in the corpus samples a
/// ONE-component texture, which is what fixes where its four bilinear coefficients land
/// (`dest + 4`, after the four gathered texels). A wider sampler would put them somewhere this
/// decode cannot name, so the day one appears is the day this fails and says so.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn every_gather4_samples_a_single_component_texture() {
    use vitars_shader::ir::Op;
    let Some(dir) = corpus_dir() else { return };
    let mut found = 0usize;
    let mut wrong: Vec<String> = Vec::new();
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        let shader = vitars_shader::usse::decode_shader(&p);
        for (at, instr) in shader.instrs.iter().enumerate() {
            let Op::TexGather { unit, .. } = instr.op else { continue };
            found += 1;
            let comps = p.sampler_at(u32::from(unit)).map_or(0, |s| s.component_count);
            if comps != 1 || instr.blocked.is_some() {
                wrong.push(format!("{name}#{at}: unit {unit} has {comps} component(s), blocked={:?}", instr.blocked));
            }
        }
    }
    println!("group 0xE0 gather4: {found} instructions, {} outside the established shape", wrong.len());
    assert!(wrong.is_empty(), "a gather4 outside the established shape:\n{}", wrong.join("\n"));
}

/// Every program that declares a uniform BUFFER neither path feeds: not SA-resident (the
/// driver copies it into the register file) and not a memory window (the program chases its
/// address). Such a program reads ZEROES where the guest put data, silently.
///
/// This is the offline form of the renderer's `report_unfed_uniforms`, so the same question
/// can be answered over the whole corpus instead of one run's pairs.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn uniform_buffers_neither_path_feeds() {
    use vitars_shader::container::ParamCategory;
    let Some(dir) = corpus_dir() else { return };
    let (mut declared, mut unfed_programs) = (0usize, 0usize);
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        let bufs: Vec<&vitars_shader::container::Parameter> = p
            .parameters
            .iter()
            .filter(|q| q.category == ParamCategory::UniformBuffer)
            .collect();
        if bufs.is_empty() {
            continue;
        }
        declared += 1;
        let resident = p.sa_uniform_buffers();
        let windows = vitars_shader::mem_windows_for_vertex_blob(&bytes);
        let unfed: Vec<String> = bufs
            .iter()
            .filter(|q| {
                q.resource_index < 0
                    || !(resident.iter().any(|b| b.buffer_index == q.resource_index as u32)
                        || windows.iter().any(|w| w.buffer_index == q.resource_index as u32))
            })
            .map(|q| format!("buffer {} ({} bytes, container {})", q.resource_index, q.array_size, q.container_index))
            .collect();
        if !unfed.is_empty() {
            unfed_programs += 1;
            println!("{name} ({:?}): {}", p.kind, unfed.join(", "));
        }
    }
    println!(
        "\n{declared} programs declare a uniform buffer; {unfed_programs} declare one neither \
         path feeds"
    );
}

/// The DEFAULT uniform buffer's SA container ends exactly on a PARAMETER boundary, over every
/// blob in the corpus that has both a container 14 and a pointer to the same buffer.
///
/// This is the oracle for [`MemWindow::base_offset`]. The reading it pins is that the driver
/// copies `container 14`'s `size_regs` into the SA file and points the DATA slot at the FIRST
/// REGISTER IT DID NOT COPY, so a program reaches its overflow parameters at small offsets from
/// that pointer. If that is right, the cut must fall between two parameters and never through
/// one - a container ending mid-`float4` would leave half a parameter in each address space and
/// no offset could name it.
///
/// It is what turns two hand-checked programs into a corpus statement. The two:
/// `vert_820d6730` carries 31 of 34 registers and its leftover is exactly `sunColor` (reg 31,
/// 3 components); `vert_81d72040` carries 14 of 28 and its leftover is exactly
/// `g_DiffuseRange` + `g_Material.{diffuse,fresnel,ambient}` (regs 14..28).
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn the_default_uniform_container_ends_on_a_parameter_boundary() {
    use vitars_shader::container::ParamCategory;
    let Some(dir) = corpus_dir() else { return };
    let mut checked = 0usize;
    let mut reached = 0usize;
    let mut fully_carried_with_a_pointer: Vec<String> = Vec::new();
    let mut straddled: Vec<String> = Vec::new();
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        let Some(c) = p.containers.iter().find(|c| c.index == 14) else { continue };
        let carried = u32::from(c.size_regs);
        // Only programs that actually reach past the copy - otherwise the boundary is the end
        // of the buffer and says nothing.
        //
        // But COUNT the other case, because it is where this change could newly REFUSE a
        // program that used to link: with nothing left past the copy the window is zero bytes,
        // and `resolve_mem_windows` treats a zero-size buffer whose pointer register is READ as
        // unestablished rather than guessing. If any program in a shipped title is that shape,
        // the fix would drop it to fixed-function and the sweep would have to catch it.
        if carried >= p.default_uniform_regs {
            let shader = vitars_shader::usse::decode_shader(&p);
            let points_at_default = p
                .uniform_buffer_bindings
                .iter()
                .any(|b| b.buffer_index == 14);
            let loads = shader
                .instrs
                .iter()
                .any(|i| matches!(i.op, vitars_shader::ir::Op::MemLoad { .. }));
            if points_at_default && loads {
                fully_carried_with_a_pointer.push(name.clone());
            }
            continue;
        }
        checked += 1;
        // A parameter STRADDLES the cut when it starts before `carried` and ends after it. Its
        // extent is components x array, in the register units `resource_index` is expressed in
        // for an F32 uniform - the only type any of these declare.
        let straddling: Vec<String> = p
            .parameters
            .iter()
            .filter(|q| {
                q.category == ParamCategory::Uniform
                    && q.container_index == 14
                    && q.resource_index >= 0
            })
            .filter_map(|q| {
                let start = q.resource_index as u32;
                // The extent in REGISTERS, not components: an F16 uniform packs TWO components
                // into one 32-bit register, so `float4` there is 2 registers and not 4. Counting
                // components reported two of this corpus's fragment programs as straddling a cut
                // that in fact falls exactly at the end of their only parameter.
                // [[vitaslop-uniform-extent-is-registers-not-components]]
                let width = q.ptype.component_bytes().unwrap_or(4);
                let regs = (u32::from(q.component_count.max(1)) * q.array_size.max(1) * width)
                    .div_ceil(4);
                (start < carried && start + regs > carried)
                    .then(|| format!("{} at reg {start} x{regs}", q.name))
            })
            .collect();
        // Whether the offset actually REACHES this program - i.e. whether it resolves a window
        // for buffer 14 at all. A program with a partly-carried buffer but no memory load never
        // chases the pointer, so the boundary above is true of it and inert for it, and the
        // no-regression claim for the other titles rests on this column rather than on a sweep.
        let shader = vitars_shader::usse::decode_shader(&p);
        let window = vitars_shader::module::resolve_mem_windows(&p, &shader)
            .unwrap_or_default()
            .into_iter()
            .find(|w| w.buffer_index == 14);
        if window.is_some() {
            reached += 1;
        }
        println!(
            "{name}: container 14 carries {carried} of {} declared registers - {}{}",
            p.default_uniform_regs,
            match &window {
                Some(w) => format!("pointer at +{} over {} bytes", w.base_offset, w.bytes),
                None => "NO window (it never chases the pointer)".to_string(),
            },
            if straddling.is_empty() { String::new() } else { format!("  STRADDLED BY {}", straddling.join(", ")) }
        );
        if !straddling.is_empty() {
            straddled.push(format!("{name}: {}", straddling.join(", ")));
        }
    }
    println!(
        "
{checked} programs keep part of their default uniform buffer past container 14;          {reached} of them actually chase the pointer, and only those are affected by          `MemWindow::base_offset`"
    );
    assert!(
        fully_carried_with_a_pointer.is_empty(),
        "these programs carry their WHOLE default uniform buffer in container 14 yet still take a pointer to it and load memory - nothing is left past the copy, so `base_offset` would make their window zero bytes and `resolve_mem_windows` would refuse them: {:#?}",
        fully_carried_with_a_pointer
    );
    assert!(
        straddled.is_empty(),
        "the default uniform container cuts THROUGH a parameter, so the pointer's offset cannot name it and `MemWindow::base_offset` is the wrong reading: {straddled:#?}"
    );
}

/// Every blob whose decoded stream contains a BACKWARD branch - i.e. every blob whose recompile
/// depends on the loop reconstruction rather than on the straight-line skip structuring.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn blobs_with_a_backward_branch() {
    use vitars_shader::ir::Op;
    let Some(dir) = corpus_dir() else { return };
    let mut n = 0usize;
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        let shader = vitars_shader::usse::decode_shader(&p);
        let back: Vec<usize> = shader
            .instrs
            .iter()
            .enumerate()
            .filter(|(at, i)| matches!(i.op, Op::Branch { rel } if *at as i64 + rel as i64 <= *at as i64))
            .map(|(at, _)| at)
            .collect();
        if !back.is_empty() {
            n += 1;
            println!("{name} ({:?}): backward branches at {back:?}", p.kind);
        }
    }
    println!("
{n} blob(s) carry a backward branch");
}

/// Every blob whose +0x78 uniform-buffer binding table has more than ONE entry - the only
/// blobs whose parse can differ between an 8-byte and a 16-byte entry stride - with the
/// SA-RESIDENT buffer list that table filters.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn multi_entry_uniform_buffer_binding_tables() {
    let Some(dir) = corpus_dir() else { return };
    let mut n = 0usize;
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        if p.uniform_buffer_bindings.len() < 2 {
            continue;
        }
        n += 1;
        println!(
            "{name} ({:?}): {:?} | sa-resident {:?}",
            p.kind, p.uniform_buffer_bindings, p.sa_uniform_buffers()
        );
    }
    println!("
{n} blob(s) have more than one +0x78 entry");
}

/// >>> THE WORD THAT PANICS THE RECOMPILER ON A REAL PHONE, REPRODUCED OFFLINE IN A TEST.
///
/// `gxp pair 7089f16e34be693f ... blocked USSE instruction #24 at code byte 0xc0
/// (raw 0x7802019271f6a839): 0x78 VTSTMSK mask type other than NUMERIC`, hit playing
/// CHALLENGE on the third course. The pair is in no local corpus and its word appears in no
/// file of the extracted container (the shaders are packed inside the `.xb` archives).
///
/// **It does not need to be.** The refusal is a DECODE refusal - `decode` sets `blocked` and
/// the emitter hard-fails on it, before any GPU work - so the whole crash reproduces from the
/// 64 bits, with no game, no device and no capture. That makes the turnaround on this a
/// second instead of a play session, and it is the reason to reach for the word rather than
/// the blob whenever the failure is in the decoder.
///
/// What the word CANNOT answer, and what a capture is still owed for, is the pair of open
/// questions below - both of which need the surrounding PROGRAM, not the instruction.
#[test]
fn the_word_that_blocks_the_recompiler_decodes_the_way_the_panic_says() {
    use vitars_shader::usse::decode::decode;
    const W: u64 = 0x7802019271f6a839;
    let i = decode(W);
    assert_eq!(i.group, 0x0f, "group 0x0f is the TEST family (0x78 VTSTMSK)");
    assert_eq!(i.raw, W);

    // Every field the panic rests on, read back from the word so a decoder change that moves
    // any of them fails HERE rather than on a phone. Bit positions are the group's documented
    // layout (see `decode_grp_test_mask`).
    let b = |hi: u32, lo: u32| ((W >> lo) & ((1u64 << (hi - lo + 1)) - 1)) as u32;
    assert_eq!(b(37, 36), 1, "tst_mask_type: 1, NOT the NUMERIC 2 - this is what blocks");
    assert_eq!(b(19, 18), 1, "alu_sel: the INTEGER family, not float");
    assert_eq!(b(17, 14), 10, "alu_op: the unsigned 16-bit SUBTRACT");
    assert_eq!((b(43, 42), b(41, 40), b(39, 39)), (0, 1, 1), "sign/zero/crcomb: the relation is == 0");
    assert_eq!(b(20, 20), 1, "test_wben: the destination IS written");
    assert_eq!(b(50, 50), 0, "test_flag_2 clear, so that open flag is not in play here");
    assert_eq!(b(58, 56), 0, "no predicate");
    // One operand is the special bank at index 16 - GLOBAL[16], which this project and the
    // vendor's own header independently name the BACK-FACE control register. So whatever the
    // mask turns out to be, this instruction is a FACING TEST.
    assert_eq!((b(31, 30), b(49, 49), b(13, 7)), (1, 1, 80), "src1: special bank, 64+16");

    // >>> AND THE TRANSLATION, WHICH IS NO LONGER BLOCKED.
    //
    // Both questions that held it are answered, and neither by guessing:
    //
    // 1. WHICH REGISTERS IT TOUCHES - settled by the CORPUS, not by either document. The two
    //    clean-room passes disagreed about operand doubling for the non-float families
    //    (`SA[57]`/`PA[15]` against `SA[114]`/`PA[30]`).
    //    `test_group_operand_numbering_evidence` finds 12 cases over 4 programs and two
    //    unrelated titles where a non-float TEST operand stays inside its program's declared
    //    register file ONLY if it is not doubled, and none the other way. Not doubled.
    // 2. WHAT `tst_mask_type = 1` WRITES - the two readings DISAGREE about the mechanism and
    //    AGREE about this combination's numbers. "A mask at the ALU precision" and "all-ones
    //    at the type width" both give 0xFFFF/0x0000 for the precision-mask form at an unsigned
    //    16-bit precision. The translation therefore does not depend on which rule is true,
    //    which is why it can ship while the mechanism stays open. The combinations where the
    //    two rules give DIFFERENT numbers are still refused - see `decode_grp_test_mask`.
    assert!(i.blocked.is_none(), "no longer blocked: {:?}", i.blocked);
    assert!(
        matches!(i.op, Op::TestMask { alu: TestAlu::IntSub16U, cmp: TestCmp::Eq, .. }),
        "an unsigned 16-bit equality test, got {:?}",
        i.op
    );
    // The operands, at the numbering the corpus established.
    let d = i.dest.as_ref().expect("a mask writes a destination");
    assert_eq!((d.bank, d.index), (Bank::PrimaryAttr, 15), "PA[15], not PA[30]");
    assert_eq!((i.srcs[0].bank, i.srcs[0].index), (Bank::Global, 16), "GLOBAL[16], the facing register");
    assert_eq!((i.srcs[1].bank, i.srcs[1].index), (Bank::SecondaryAttr, 57), "SA[57], not SA[114]");
    // ONE channel. The count comes from the ALU family, not the mask type: four channels for
    // the float form (whose consumer dots them against bilinear coefficients), one for this.
    assert_eq!(i.write_mask, [true, false, false, false], "channel x only");
}

/// The combinations where the two readings of the mask field give DIFFERENT numbers must stay
/// refused. This is the half of the fix that is easy to lose: unblocking the established case
/// is only correct while its neighbours remain blocked, and a later "tidy-up" that widens the
/// gate would ship a silently wrong shadow or facing term.
#[test]
fn the_mask_forms_whose_readings_disagree_are_still_refused() {
    use vitars_shader::usse::decode::decode;
    const W: u64 = 0x7802019271f6a839;
    // Rewrite ONLY `tst_mask_type` (bits 37:36) and check each other value is refused.
    for mt in [0u64, 2, 3] {
        let w = (W & !(3 << 36)) | (mt << 36);
        let i = decode(w);
        assert!(
            i.blocked.is_some(),
            "mask type {mt} with the u16 family must stay blocked - the 8-bit-mask form and the numeric form are where the vendor naming and the emulator rule diverge"
        );
    }
    // And the established word is still fine, so the loop above is not passing by accident.
    assert!(decode(W).blocked.is_none());
}

/// >>> CAN THE CORPUS SETTLE THE TEST-GROUP OPERAND NUMBERING WITHOUT THE CRASHING BLOB?
///
/// The two clean-room passes disagree about whether the TEST group's register fields are
/// DOUBLED for the non-float ALU families: one doubles only for float, the other says the
/// field counts 32-bit registers with the low bit always zero and doubles unconditionally.
/// The word that panics is integer, so the two readings name different registers and cannot
/// be translated between.
///
/// This is the cheap oracle to try before capturing anything: a program declares how many
/// PRIMARY and SECONDARY attribute registers it uses, so a TEST-group instruction naming an
/// index that only ONE rule keeps inside the declared file refutes the other - no device, no
/// capture, no gameplay. Census only; it asserts nothing, because what it finds is the input
/// to a decision rather than the decision.
#[test]
#[ignore = "census over a corpus dir; run with VITARS_GXP_CORPUS=<dir>"]
fn test_group_operand_numbering_evidence() {
    use vitars_shader::usse::decode::decode;
    let Some(dir) = corpus_dir() else {
        println!("no VITARS_GXP_CORPUS set");
        return;
    };
    // (alu_sel, alu_op) -> how many words, and one example with its context.
    let mut fams: BTreeMap<(u32, u32), usize> = BTreeMap::new();
    let mut masks: BTreeMap<u32, usize> = BTreeMap::new();
    let mut decisive = 0usize;
    let mut total = 0usize;
    let mut progs = 0usize;
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        progs += 1;
        let (pa, sa) = (p.primary_reg_count as u32, p.secondary_reg_count as u32);
        for (label, code) in [("primary", p.code.clone()), ("secondary", p.secondary_code.clone())] {
            for (i, &w) in code.iter().enumerate() {
                let g = ((w >> 59) & 0x1f) as u8;
                // 0x09 = VTST (predicate), 0x0f = VTSTMSK (per-channel mask).
                if g != 0x09 && g != 0x0f {
                    continue;
                }
                total += 1;
                let b = |hi: u32, lo: u32| ((w >> lo) & ((1u64 << (hi - lo + 1)) - 1)) as u32;
                let (alu_sel, alu_op) = (b(19, 18), b(17, 14));
                *fams.entry((alu_sel, alu_op)).or_default() += 1;
                if g == 0x0f {
                    *masks.entry(b(37, 36)).or_default() += 1;
                }
                // The evidence: a NON-FLOAT test whose doubled index leaves the declared file
                // while its undoubled one stays inside (or vice versa) decides the rule.
                if alu_sel == 0 {
                    continue;
                }
                let (s1b, s1n) = (b(31, 30), b(13, 7));
                let (s2b, s2n) = (b(29, 28), b(6, 0));
                for (banksel, n) in [(s1b, s1n), (s2b, s2n)] {
                    // bank 2 = pa (primary attr), 3 = sa (secondary attr) on this selector.
                    let limit = match banksel {
                        2 => pa,
                        3 => sa,
                        _ => continue,
                    };
                    if limit == 0 {
                        continue;
                    }
                    let (single, doubled) = (n < limit, n * 2 < limit);
                    if single != doubled {
                        decisive += 1;
                        println!(
                            "DECISIVE {name} {label}#{i} w={w:#018x} bank_sel={banksel} n={n} \
                             limit={limit} -> undoubled {}, doubled {}",
                            if single { "IN" } else { "OUT" },
                            if doubled { "IN" } else { "OUT" },
                        );
                    }
                }
                let _ = decode(w);
            }
        }
    }
    println!("\n{progs} programs, {total} TEST-group word(s)");
    println!("ALU (sel, op) populations: {fams:?}");
    println!("VTSTMSK tst_mask_type populations: {masks:?}");
    println!("decisive non-float operands found: {decisive}");
}

/// `0x48090881a00cc79f` - the BITWISE SHIFT-LEFT test that panicked a user's run one fix after
/// the VTSTMSK above. Decoded from the 64 bits alone: no game, no device, no capture.
///
/// Both spec sources give the BITWISE family's `alu_op` 3 as SHIFT LEFT and disagree about
/// nothing at or below 3, and the idiom refutes the only competing reading (the separate VBW
/// group's numbering, where 3 is XOR) because XOR makes the test unconditionally true and the
/// two complementary facing masks above it dead. See the arm in `decode_grp_test`.
#[test]
fn the_bitwise_shift_test_decodes_as_a_shift_of_the_facing_mask() {
    use vitars_shader::ir::{Bank, Op, TestAlu, TestCmp, TestReduce};
    use vitars_shader::usse::decode::decode;
    const W: u64 = 0x48090881a00cc79f;
    let i = decode(W);
    assert!(i.blocked.is_none(), "must translate: {:?}", i.blocked);
    assert_eq!(
        i.op,
        Op::Test {
            alu: TestAlu::BitShl,
            cmp: TestCmp::Gt,
            reduce: TestReduce::Channel(0),
            pdst: 0,
            write_back: false
        }
    );
    // src1 is pa[15] UNDOUBLED - the register the program's own VTSTMSK writes two
    // instructions earlier. A float decode would double it to pa[30], which this program does
    // not declare, and the census records that as one of its decisive cases.
    assert_eq!(i.srcs[0].bank, Bank::PrimaryAttr);
    assert_eq!(i.srcs[0].index, 15);
    // src2 is the inline immediate 31: the shift amount, not a register.
    assert_eq!(i.srcs[1].bank, Bank::Immediate);
    assert_eq!(i.srcs[1].index, 31);
    // The sibling word three instructions later is the same test on the complementary mask.
    let j = decode(0x48090881a00cc31f);
    assert!(j.blocked.is_none());
    assert_eq!(j.srcs[0].index, 6, "the NE mask's register");
}

/// A SHIFT whose amount is not provably in range stays REFUSED. WGSL leaves a shift of 32 or
/// more indeterminate and neither spec source says what the device does, so masking the amount
/// into range would be inventing a semantics - the one thing this decoder does not do.
///
/// Rewrites only the src2 fields of the real word, so what is being tested is the amount and
/// nothing else.
#[test]
fn a_shift_left_test_with_an_unprovable_amount_is_refused() {
    use vitars_shader::usse::decode::decode;
    const W: u64 = 0x48090881a00cc79f;
    // src2_n (bits 6:0) raised to 32 and to 127: both out of WGSL's defined range.
    for n in [32u64, 63, 127] {
        let w = (W & !0x7f) | n;
        assert!(
            decode(w).blocked.is_some(),
            "a shift by {n} must stay blocked - 32 or more is indeterminate"
        );
    }
    // src2_ext (bit 48) cleared makes src2 a REGISTER, whose value cannot be bounded here.
    assert!(
        decode(W & !(1 << 48)).blocked.is_some(),
        "a register shift amount must stay blocked"
    );
    // The real word, and every amount below 32, still translate - so the loop above is not
    // passing because the whole arm is refused.
    for n in [0u64, 1, 31] {
        let w = (W & !0x7f) | n;
        assert!(decode(w).blocked.is_none(), "a shift by {n} is in range");
    }
}

/// CENSUS: every TEST-group word in the BITWISE ALU family (`alu_sel` 3), with its operands
/// and the two words either side of it.
///
/// The family's `alu_op` numbering is the open question. `(3, 0)` is modelled as AND; the
/// corpus also carries `(3, 3)`, and nothing we hold states what 3 is. What decides it is not
/// a document but the IDIOM: these tests read a value the program itself just produced, so the
/// neighbours name what src1 holds, and an op that turns that value into a CONSTANT cannot be
/// the one the compiler emitted. Census only - it asserts nothing.
#[test]
#[ignore = "census over a corpus dir; run with VITARS_GXP_CORPUS=<dir>"]
fn bitwise_family_test_words_with_their_context() {
    use vitars_shader::usse::decode::decode;
    let Some(dir) = corpus_dir() else {
        println!("no VITARS_GXP_CORPUS set");
        return;
    };
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        for (label, code) in [("primary", p.code.clone()), ("secondary", p.secondary_code.clone())] {
            for (i, &w) in code.iter().enumerate() {
                let g = ((w >> 59) & 0x1f) as u8;
                if g != 0x09 && g != 0x0f {
                    continue;
                }
                let b = |hi: u32, lo: u32| ((w >> lo) & ((1u64 << (hi - lo + 1)) - 1)) as u32;
                if b(19, 18) != 3 {
                    continue;
                }
                let bank = |s: u32| match s {
                    0 => "temp",
                    1 => "out/global",
                    2 => "pa",
                    _ => "sa",
                };
                println!(
                    "{name} {label}#{i} w={w:#018x} alu_op={} cmp(sign={},zero={},and={}) \
                     chan_cc={} pdst={} wben={} prec={}",
                    b(17, 14),
                    b(43, 42),
                    b(41, 40),
                    b(39, 39),
                    b(38, 36),
                    b(35, 34),
                    b(20, 20),
                    b(47, 47),
                );
                println!(
                    "    src1 {}[{}] ext={}  src2 {}[{}] ext={} (ext+bank2 = IMMEDIATE {})",
                    bank(b(31, 30)),
                    b(13, 7),
                    b(49, 49),
                    bank(b(29, 28)),
                    b(6, 0),
                    b(48, 48),
                    b(6, 0),
                );
                for j in i.saturating_sub(2)..(i + 3).min(code.len()) {
                    let mark = if j == i { ">>" } else { "  " };
                    println!("    {mark} #{j} {:?}", decode(code[j]));
                }
            }
        }
    }
}

/// Census of the 0x14 (I16MAD) group: every word, its bit variation, and the instructions
/// around it.
///
/// The decoder models exactly one word of this group (an index-register load fixed by
/// arithmetic closure) and hard-fails on any other, which is what blocks four vertex programs
/// of a shipped title. The group has no published layout, so the only way to widen it is to
/// see what the OTHER words are and what surrounds them - a group-0x14 instruction whose
/// result is consumed by an indexed read is doing the same job as the modeled one whatever
/// its fields say, and the context is what establishes that.
#[test]
#[ignore = "needs a captured corpus (game bytes); set VITARS_GXP_CORPUS"]
fn group_14_word_census() {
    let Some(dir) = corpus_dir() else { return };
    let mut hist: BTreeMap<u64, Vec<(String, usize)>> = BTreeMap::new();
    let mut bit_set = [0usize; 64];
    let mut total = 0usize;
    // Per occurrence, the surrounding raw words so the job of the instruction can be read
    // off its neighbours.
    let mut context: Vec<(String, usize, u64, Vec<u64>, Vec<u64>)> = Vec::new();
    for (name, bytes) in blobs(&dir) {
        let Ok(p) = Program::parse(&bytes) else { continue };
        for (which, code) in [("primary", &p.code), ("secondary", &p.secondary_code)] {
            for (i, w) in code.iter().enumerate() {
                if (w >> 59) & 0x1f != 0x14 {
                    continue;
                }
                total += 1;
                for b in 0..64 {
                    if (w >> b) & 1 != 0 {
                        bit_set[b] += 1;
                    }
                }
                let tag = format!("{name}/{which}");
                hist.entry(*w).or_default().push((tag.clone(), i));
                let lo = i.saturating_sub(4);
                context.push((
                    tag,
                    i,
                    *w,
                    code[lo..i].to_vec(),
                    code[i + 1..(i + 5).min(code.len())].to_vec(),
                ));
            }
        }
    }
    println!("\n-- 0x14 group: {total} words, {} distinct --", hist.len());
    for b in (0..64).rev() {
        let c = bit_set[b];
        if c != 0 && c != total {
            println!("  bit {b:>2}: {c:>4}/{total}  vary");
        }
    }
    println!("\ndistinct words:");
    for (w, uses) in &hist {
        let names: Vec<String> = uses.iter().take(8).map(|(n, i)| format!("{n}#{i}")).collect();
        println!("  {w:#018x}  x{:<4} {}", uses.len(), names.join(" "));
    }
    println!("\ncontext (4 before, 4 after; group in brackets):");
    for (name, i, w, before, after) in &context {
        println!("  {name} #{i}  {w:#018x}  [grp {:#04x}]", (w >> 59) & 0x1f);
        for (k, b) in before.iter().enumerate() {
            println!("    -{}  {b:#018x}  [grp {:#04x}]", before.len() - k, (b >> 59) & 0x1f);
        }
        for (k, a) in after.iter().enumerate() {
            println!("    +{}  {a:#018x}  [grp {:#04x}]", k + 1, (a >> 59) & 0x1f);
        }
    }
}

