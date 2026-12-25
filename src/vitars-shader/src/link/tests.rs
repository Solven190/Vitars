
/// The bank sizing is a TEXT pass over emitted WGSL, and the one failure mode that would not
/// announce itself is shrinking a bank a DYNAMIC subscript still clamps to `BANK_REGS - 1`.
/// Every case here is about that boundary.
use super::*;

#[cfg(test)]
mod bank_sizing_tests {
    use super::*;

    fn one_stage(body: &str) -> String {
        let mut m = String::from("@vertex\nfn vs_main() -> VsOut {\n");
        emit_register_banks(&mut m);
        m.push_str(body);
        m.push_str("}\n");
        size_register_banks(&m)
    }

    #[test]
    fn a_bank_is_sized_to_its_highest_constant_subscript() {
        let out = one_stage("  r[3] = pa[0];\n  o[11] = r[3];\n");
        assert!(out.contains("var r: array<u32, 4>;"), "{out}");
        assert!(out.contains("var pa: array<u32, 1>;"), "{out}");
        assert!(out.contains("var o: array<u32, 12>;"), "{out}");
    }

    #[test]
    fn a_bank_nothing_subscripts_is_not_declared_at_all() {
        let out = one_stage("  r[0] = 1u;\n");
        assert!(out.contains("var r: array<u32, 1>;"), "{out}");
        assert!(!out.contains("var sa:"), "an unreferenced bank is dead storage: {out}");
        assert!(!out.contains("var i:"), "{out}");
    }

    #[test]
    fn a_dynamically_subscripted_bank_keeps_its_full_size() {
        // This is the emission of `wgsl::indexed_element`, whose clamp names `BANK_REGS - 1`:
        // a smaller array would fold every high index onto its last element SILENTLY.
        let out = one_stage("  r[0] = sa[min(u32(max(idx[0] + 2i, 0i)), 511u)];\n");
        assert!(out.contains(&format!("var sa: array<u32, {BANK_REGS}>;")), "{out}");
        assert!(out.contains("var r: array<u32, 1>;"), "the other banks still size: {out}");
    }

    /// A default-uniform register the body only READS never reaches the bank at all: it is read
    /// straight out of the uniform, so nineteen declared registers become none.
    #[test]
    fn a_read_only_uniform_register_is_read_from_the_uniform_and_not_copied() {
        let mut m = String::from("@vertex\nfn vs_main() -> VsOut {\n");
        emit_register_banks(&mut m);
        emit_secondary_attrs(&mut m, "vs_sa", 19, &[]);
        m.push_str("  o[0] = sa[2];\n}\n");
        let out = size_register_banks(&resolve_sa_init(&m));
        assert!(out.contains("o[0] = vs_sa.data[0][2];"), "{out}");
        assert!(!out.contains("gxp_sa_k"), "the copy loop is gone: {out}");
        assert!(!out.contains("var sa:"), "nothing subscripts the bank now: {out}");
    }

    /// One the body WRITES keeps a slot, loaded once - and the slot is renumbered, because the
    /// register it came from is only an index into the guest's uniform buffer.
    #[test]
    fn a_written_uniform_register_keeps_one_compacted_slot() {
        let mut m = String::from("@vertex\nfn vs_main() -> VsOut {\n");
        emit_register_banks(&mut m);
        emit_secondary_attrs(&mut m, "vs_sa", 19, &[]);
        m.push_str("  sa[17] = 1u;\n  o[0] = sa[17];\n  o[1] = sa[2];\n}\n");
        let out = size_register_banks(&resolve_sa_init(&m));
        assert!(out.contains("var sa: array<u32, 1>;"), "one live register: {out}");
        assert!(out.contains("sa[0] = vs_sa.data[4][1];"), "loaded before its write: {out}");
        assert!(out.contains("o[1] = vs_sa.data[0][2];"), "the read-only one is direct: {out}");
    }

    /// A register the body OVERWRITES with a function of itself keeps every one of its reads on
    /// the local slot - including the ones after the write.
    ///
    /// This is the case that made a retail race come back blown out: the
    /// substitution was decided per OCCURRENCE, so `sa[5]`'s later read was rewritten to the
    /// uniform and the reciprocal computed into it was thrown away. Nothing about that fails to
    /// compile.
    #[test]
    fn a_register_the_body_recomputes_is_not_substituted_after_its_write() {
        let mut m = String::from("@vertex\nfn vs_main() -> VsOut {\n");
        emit_register_banks(&mut m);
        emit_secondary_attrs(&mut m, "vs_sa", 19, &[]);
        m.push_str("  sa[5] = bitcast<u32>(1.0 / bitcast<f32>(sa[5]));\n  o[0] = sa[5];\n}\n");
        let out = size_register_banks(&resolve_sa_init(&m));
        assert!(out.contains("sa[0] = vs_sa.data[1][1];"), "{out}");
        assert!(out.contains("o[0] = sa[0];"), "the later read stays on the slot: {out}");
        assert_eq!(out.matches("vs_sa.data").count(), 1, "only the entry load reads it: {out}");
    }

    /// A stage that indexes the bank DYNAMICALLY cannot have either rewrite proved safe, so it
    /// keeps the copy loop and the loop's own literal bounds the bank.
    #[test]
    fn a_dynamically_indexed_stage_keeps_the_uniform_copy_loop() {
        let mut m = String::from("@vertex\nfn vs_main() -> VsOut {\n");
        emit_register_banks(&mut m);
        emit_secondary_attrs(&mut m, "vs_sa", 19, &[]);
        m.push_str("  o[0] = sa[min(u32(max(idx[0] + 2i, 0i)), 511u)];\n}\n");
        let out = size_register_banks(&resolve_sa_init(&m));
        assert!(out.contains("gxp_sa_k < 19u"), "{out}");
        // And the bank keeps its FULL size, because `indexed_element`'s clamp names
        // `BANK_REGS - 1` - the case `a_dynamically_subscripted_bank_keeps_its_full_size`
        // covers. The loop is what makes the copy correct for an index nothing here bounds.
        assert!(out.contains(&format!("var sa: array<u32, {BANK_REGS}>;")), "{out}");
    }

    /// The literals the CONTAINER carries are stored at whatever register the blob's own
    /// compiler chose, which in the retail corpus is register 92 of 107. They are live and must
    /// survive - compacted, like every other survivor.
    #[test]
    fn container_literals_survive_the_compaction() {
        let mut m = String::from("@vertex\nfn vs_main() -> VsOut {\n");
        emit_register_banks(&mut m);
        emit_secondary_attrs(&mut m, "vs_sa", 19, &[(92, 0x3f80_0000)]);
        m.push_str("  o[0] = sa[92];\n}\n");
        let out = size_register_banks(&resolve_sa_init(&m));
        assert!(out.contains("var sa: array<u32, 1>;"), "{out}");
        assert!(out.contains("sa[0] = 0x3f800000u;"), "{out}");
        assert!(out.contains("o[0] = sa[0];"), "{out}");
    }

    #[test]
    fn the_two_stages_of_a_module_are_sized_independently() {
        let mut m = String::from("@vertex\nfn vs_main() -> VsOut {\n");
        emit_register_banks(&mut m);
        m.push_str("  o[30] = 1u;\n}\n@fragment\nfn fs_main() -> @location(0) vec4<f32> {\n");
        emit_register_banks(&mut m);
        m.push_str("  o[1] = 1u;\n}\n");
        let out = size_register_banks(&m);
        assert!(out.contains("var o: array<u32, 31>;"), "{out}");
        assert!(out.contains("var o: array<u32, 2>;"), "the fragment must not inherit 31: {out}");
    }

    #[test]
    fn an_identifier_that_merely_contains_a_bank_name_is_not_one() {
        // `idx[..]` and `in.a0` both contain bank letters; neither is a bank subscript, and
        // reading one as a dynamic index would silently give up the sizing for that bank.
        let out = one_stage("  idx[0] = 2i;\n  pa[1] = bitcast<u32>(in.a0.x);\n");
        assert!(out.contains("var pa: array<u32, 2>;"), "{out}");
        assert!(!out.contains("var i:"), "`idx` is not the `i` bank: {out}");
    }
}

#[cfg(test)]
mod tests {
    /// A bank written only at literal registers and read dynamically is bounded to its writes,
    /// with a read past them returning zero; one written dynamically is left at full size.
    #[test]
    fn a_bank_read_dynamically_but_written_at_known_registers_is_sized_to_them() {
        use super::{bank_extent, bound_bank_reads};
        let region = "  sa[3] = 7u;\n  sa[10] = 1u;\n  o[0] = sa[min(u32(max(idx[0] + 2i, 0i)), 511u)];\n";
        let r = bound_bank_reads(region, "sa").expect("bounded");
        assert!(
            r.contains("o[0] = select(0u, sa[min(u32(max(idx[0] + 2i, 0i)), 10u)], u32(max(idx[0] + 2i, 0i)) < 11u);"),
            "{r}"
        );
        assert_eq!(bank_extent(&r, "sa"), Some(11));
        // A dynamic WRITE leaves the bank as it was.
        let written = "  sa[min(u32(max(idx[0], 0i)), 511u)] = 1u;\n  o[0] = sa[min(u32(max(idx[1], 0i)), 511u)];\n";
        assert!(bound_bank_reads(written, "sa").is_none());
        // Nothing written: every dynamic read is zero.
        let unwritten = "  o[0] = sa[min(u32(max(idx[0], 0i)), 511u)];\n";
        assert_eq!(bound_bank_reads(unwritten, "sa").unwrap(), "  o[0] = 0u;\n");
    }

    use super::*;
    use crate::container::{
        Interpolant, OutputVarying, ParamCategory, ParamType, Parameter, ProgramKind, SamplePrefetch,
    };

    #[test]
    fn stray_bank_refs_one_pass_matches_the_per_bank_search() {
        for t in [
            "  r[0] = gxp_hlo(r[0], unpack2x16float(pa[3])[1] * bitcast<f32>(sa[12]));",
            "  o[4] = bitcast<u32>(i[idx[0] + 2u]);",
            "  let x = gxp_mem[g0 >> 2u][g0 & 3u] + vs_sa.data[3][1] + r_h[2][0];",
            "  spa[1] = ior[2]; sa[x] = pa[01];",
            "",
        ] {
            let mut a = stray_bank_refs(t);
            let mut b = stray_bank_refs_by_name(t);
            let key = |r: &Result<(&str, usize), &str>| format!("{r:?}");
            a.sort_by_key(key);
            b.sort_by_key(key);
            assert_eq!(a, b, "{t:?}");
        }
    }

    /// The scan is the strike-out's verdict on the shapes the emitter writes - the oracle stays.
    #[test]
    fn f16_exact_scan_agrees_with_the_strike_out() {
        for e in [
            "vec2<f32>(pa_h[3][0], r_h[1][1])",
            "abs(pa_h[2][0])",
            "-(r_h[0][1])",
            "select(pa_h[1][0], pa_h[1][1], p[0])",
            "select(pa_h[1][0], pa_h[1][1], true)",
            "max(min(r_h[0][0], 1.0), 0.0)",
            "vec2<f32>(0.0, 1.0)",
            "pa_h[3][0] + 1.0",
            "pa_h[3][0] * r_h[0][1]",
            "gxp_q2(pa_h[0])",
            "bitcast<f32>(sa[2])",
            "pa_h[3].x",
            "10.0",
            "0.05",
            "min(r_h[0][0], sa_h[2][1])",
            "!(r_h[0][0] > 0.0)",
            "pf0.w",
            "",
            "(r_h[2])",
            "unpack2x16float(pa[1])[0]",
        ] {
            assert_eq!(f16_exact_scan(e, &|_| false), f16_exact_strike(e), "{e:?}");
        }
    }

    #[test]
    fn f16_bits_widen_exactly_to_f32() {
        for (h, want) in [
            (0x3c00u16, 1.0f32),
            (0x2c00, 0.0625),
            (0xba00, -0.75),
            (0x7bff, 65504.0),
            (0x0001, 2f32.powi(-24)),
            (0x03ff, 1023.0 * 2f32.powi(-24)),
            (0x0000, 0.0),
        ] {
            assert_eq!(f32::from_bits(f16_bits_to_f32_bits(h)), want, "{h:#06x}");
        }
        assert_eq!(f16_bits_to_f32_bits(0x8000), 0x8000_0000, "-0 keeps its sign");
        assert_eq!(f16_bits_to_f32_bits(0x7c00), 0x7f80_0000, "+inf");
        assert_eq!(f16_bits_to_f32_bits(0xfc00), 0xff80_0000, "-inf");
        assert!(f32::from_bits(f16_bits_to_f32_bits(0x7e00)).is_nan(), "NaN stays NaN");
    }

    /// A football title's crowd program: a literal SA register read through `unpack2x16float` folds to
    /// its exact halves; a register written twice, or a bank with a dynamic store, does not.
    #[test]
    fn a_literal_register_unpack_folds_and_nothing_else_does() {
        let m = "@vertex\nfn vs_main() {\n  sa[59] = 0x3c002c00u;\n  let u = unpack2x16float(sa[59]);\n  let w = unpack2x16float(pa[2]);\n  let k = unpack2x16float(0x0000ba00u);\n}\n";
        let f = fold_literal_unpacks(m);
        assert!(f.contains("let u = vec2<f32>(bitcast<f32>(0x3d800000u), bitcast<f32>(0x3f800000u));"), "{f}");
        assert!(f.contains("let w = unpack2x16float(pa[2]);"), "a register is not a literal:\n{f}");
        assert!(f.contains("let k = vec2<f32>(bitcast<f32>(0xbf400000u), bitcast<f32>(0x00000000u));"), "{f}");
        let twice = "fn vs_main() {\n  sa[59] = 0x3c002c00u;\n  sa[59] = bitcast<u32>(x);\n  let u = unpack2x16float(sa[59]);\n}\n";
        assert!(fold_literal_unpacks(twice).contains("unpack2x16float(sa[59])"), "rewritten after the literal");
        let dynamic = "fn vs_main() {\n  sa[59] = 0x3c002c00u;\n  sa[idx[0] + 1] = 0u;\n  let u = unpack2x16float(sa[59]);\n}\n";
        assert!(fold_literal_unpacks(dynamic).contains("unpack2x16float(sa[59])"), "an indexed store may hit it");
        // The bank's own INIT LOOP (a dynamic store) runs BEFORE the literal and cannot clobber
        // it - that crowd stage is exactly this shape; a read BEFORE the literal is not one.
        let init = "fn vs_main() {\n  let early = unpack2x16float(sa[59]);\n  for (var k: u32 = 0u; k < 56u; k = k + 1u) { sa[k] = vs_sa.data[k / 4u][k % 4u]; }\n  sa[59] = 0x3c002c00u;\n  let u = unpack2x16float(sa[59]);\n}\n";
        let f = fold_literal_unpacks(init);
        assert!(f.contains("let early = unpack2x16float(sa[59]);"), "{f}");
        assert!(f.contains("let u = vec2<f32>(bitcast<f32>(0x3d800000u), bitcast<f32>(0x3f800000u));"), "{f}");
        // A literal inside a branch does not always run.
        let branch = "fn vs_main() {\n  if (c) {\n  sa[59] = 0x3c002c00u;\n  }\n  let u = unpack2x16float(sa[59]);\n}\n";
        assert!(fold_literal_unpacks(branch).contains("unpack2x16float(sa[59])"), "{}", fold_literal_unpacks(branch));
        // A literal of ANOTHER stage does not fold this one's read.
        let two = "fn vs_main() {\n  sa[3] = 0x3c003c00u;\n}\nfn fs_main() {\n  let u = unpack2x16float(sa[3]);\n}\n";
        assert!(fold_literal_unpacks(two).contains("unpack2x16float(sa[3])"), "{}", fold_literal_unpacks(two));
    }
    use crate::ir::{Instr, Op, Operand, Predicate};

    /// Every vertex program in the captured corpora (`VITARS_GXP_CORPUS`, `;`-separated
    /// directories of `.gxp` blobs) that [`derivation_claims`] RE-LAYS OUT, with both layouts - so
    /// the titles a picture A/B has to cover are named by the containers, not guessed.
    #[test]
    #[ignore = "needs captured corpora (game bytes); set VITARS_GXP_CORPUS"]
    fn corpus_programs_the_derivation_reading_moves() {
        let Ok(dirs) = std::env::var("VITARS_GXP_CORPUS") else { return };
        let (mut known, mut moved) = (0usize, 0usize);
        for dir in dirs.split(';') {
            let Ok(rd) = std::fs::read_dir(dir) else { continue };
            let mut paths: Vec<_> = rd.flatten().map(|e| e.path()).collect();
            paths.sort();
            for p in paths {
                let Ok(b) = std::fs::read(&p) else { continue };
                let Ok(v) = Program::parse(&b) else { continue };
                if v.kind != ProgramKind::Vertex || v.output_order != VaryingOrder::Known {
                    continue;
                }
                known += 1;
                let sh = crate::usse::decode_shader(&v);
                if !forwarding_claims(&v, &sh).is_empty() {
                    continue;
                }
                let d = derivation_claims(&v, &sh);
                let Some(why) = forwarding_contradicts(&v.output_varyings, &d) else { continue };
                let Some(order) = layout_from_forwarding_claims(&v.output_varyings, &d, true) else {
                    eprintln!("CONTRADICTED, UNRESOLVED {} ({:016x}): {why}", p.display(), v.hash);
                    continue;
                };
                moved += 1;
                let show = |vs: &[OutputVarying]| {
                    vs.iter()
                        .map(|o| format!("{:?}@{}x{}", o.usage, o.base_lane, o.components))
                        .collect::<Vec<_>>()
                        .join(" ")
                };
                eprintln!(
                    "MOVED {} ({:016x}): {} -> {}",
                    p.display(),
                    v.hash,
                    show(&v.output_varyings),
                    show(&order)
                );
            }
        }
        eprintln!("{moved} of {known} Known-order vertex programs re-laid out");
    }

    /// A module region as [`unpack_half_registers`] sees one: the bank marker, then statements.
    ///
    /// The pass is OFF by default ([`half_regs_on`]), so a test of it has to ARM it. Every test
    /// here wants it on and none wants it off, so arming the process-wide table is enough and
    /// cannot race with a test that expects the other arm.
    fn half_region(body: &str) -> String {
        set_arm(HALF_REGS_ARM, "1");
        format!("{BANKS_MARKER}{body}")
    }

    /// A register whose every use is a 16-bit half moves to the unpacked home, and the two forms
    /// that cost the most - the read and the single-half store - stop converting entirely.
    #[test]
    fn a_register_used_only_as_halves_moves_to_its_unpacked_home() {
        let out = unpack_half_registers(&half_region(
            "  pa[0] = gxp_hpk(in.v0.x, in.v0.y);\n\
             \x20 r[1] = gxp_hlo(r[1], (unpack2x16float(pa[0])[0] * unpack2x16float(pa[0])[1]));\n\
             \x20 o[0] = gxp_hpk(unpack2x16float(r[1])[0], unpack2x16float(r[1])[1]);\n\
             \x20 let c = vec2<f32>(unpack2x16float(o[0])[0], unpack2x16float(o[0])[1]);\n",
        ));
        assert!(out.contains("pa_h[0] = gxp_q2(vec2<f32>(in.v0.x, in.v0.y));"), "{out}");
        assert!(out.contains("r_h[1][0] = gxp_hq((pa_h[0][0] * pa_h[0][1]));"), "{out}");
        // A store whose value is already a 16-bit one rounds nothing, so it does not round.
        assert!(out.contains("o_h[0] = vec2<f32>(r_h[1][0], r_h[1][1]);"), "{out}");
        assert!(!out.contains("unpack2x16float(pa[0])"), "no read may stay packed:\n{out}");
    }

    /// ...and a register the program ALSO reads as a 32-bit float does not, because the two
    /// views are one word and only the packed form can hold both.
    #[test]
    fn a_register_read_at_two_precisions_stays_packed() {
        let body = "  pa[0] = gxp_hpk(in.v0.x, in.v0.y);\n\
                    \x20 r[0] = bitcast<u32>(unpack2x16float(pa[0])[0] * bitcast<f32>(pa[0]));\n";
        let out = unpack_half_registers(&half_region(body));
        assert_eq!(out, half_region(body), "an f32 view disqualifies the register:\n{out}");
    }

    /// A WHOLE-register write ends the previous value's life, so an f32 use after one does not
    /// cost the half uses before it. This is the difference between moving one register and
    /// losing fifty reads to a scratch use at the end of a shader.
    #[test]
    fn a_whole_register_write_splits_the_live_range() {
        let out = unpack_half_registers(&half_region(
            "  pa[2] = gxp_hpk(in.v0.x, in.v0.y);\n\
             \x20 r[0] = gxp_hlo(r[0], unpack2x16float(pa[2])[1]);\n\
             \x20 pa[2] = bitcast<u32>(in.v1.x);\n\
             \x20 let c = bitcast<f32>(pa[2]);\n",
        ));
        assert!(out.contains("pa_h[2] = gxp_q2(vec2<f32>(in.v0.x, in.v0.y));"), "{out}");
        // `r[0]` is never read here, so it stays where it is - what moved is the READ of the
        // first range of `pa[2]`, which is the point.
        assert!(out.contains("gxp_hlo(r[0], pa_h[2][1])"), "{out}");
        // The second range keeps the packed word - it is the one the `f32` read needs.
        assert!(out.contains("pa[2] = bitcast<u32>(in.v1.x);"), "{out}");
        assert!(out.contains("let c = bitcast<f32>(pa[2]);"), "{out}");
    }

    /// A whole-register write inside a CONDITIONAL does not end anything: the path that skips it
    /// carries the old value past, so both uses are one range and the f32 read disqualifies it.
    #[test]
    fn a_conditional_write_does_not_split_a_live_range() {
        let body = "  pa[2] = gxp_hpk(in.v0.x, in.v0.y);\n\
                    \x20 if (p[0]) {\n\
                    \x20 pa[2] = bitcast<u32>(in.v1.x);\n\
                    \x20 }\n\
                    \x20 let c = bitcast<f32>(pa[2]) + unpack2x16float(pa[2])[0];\n";
        let out = unpack_half_registers(&half_region(body));
        assert_eq!(out, half_region(body), "a conditional write cannot open a range:\n{out}");
    }

    /// THE DUAL-SOURCE SPLIT RUNS ITS TAIL TWICE AND THE RANGES REWIND WITH IT.
    ///
    /// The second copy reads what the PREFIX left, not what the first copy wrote. Carrying the
    /// first copy's range ids into the second put a read in a range that never reached it, and
    /// when one of those ranges lived unpacked and the other packed, the second copy read a word
    /// nothing had written: a baseball title's whole frame came back BLACK.
    #[test]
    fn the_dual_source_split_rewinds_the_ranges_with_the_register_file() {
        let out = unpack_half_registers(&half_region(
            "  pa[0] = gxp_hpk(in.v0.x, in.v0.y);\n\
             \x20 let gxp_save_pa = pa;\n\
             \x20 {\n\
             \x20 r[0] = gxp_hlo(r[0], unpack2x16float(pa[0])[0]);\n\
             \x20 pa[0] = bitcast<u32>(in.v1.x);\n\
             \x20 }\n\
             \x20 pa = gxp_save_pa;\n\
             \x20 {\n\
             \x20 r[0] = gxp_hlo(r[0], unpack2x16float(pa[0])[0]);\n\
             \x20 pa[0] = bitcast<u32>(in.v1.x);\n\
             \x20 }\n",
        ));
        // Both copies read the same home - the prefix's - rather than one reading a word the
        // other never wrote.
        assert_eq!(out.matches("pa_h[0][0]").count(), 2, "{out}");
        // And the save/restore covers the home, not just the packed array it no longer uses.
        assert!(out.contains("let gxp_save_pa_h = pa_h;"), "{out}");
        assert!(out.contains("pa_h = gxp_save_pa_h;"), "{out}");
    }

    /// The rounding helper is a DECLARATION, and every WGSL directive has to precede those. A
    /// dual-source module carries `enable dual_source_blending;`, and putting the helper at byte
    /// zero made the module unparseable, the device refuse the pipeline, and the frame go black.
    #[test]
    fn the_rounding_helper_goes_after_the_directives() {
        let module = format!(
            "enable dual_source_blending;\n\n@group(0) @binding(0) var<uniform> u: vec4<u32>;\n{}",
            half_region("  pa[0] = gxp_hpk(in.v0.x, in.v0.y);\n  let a = unpack2x16float(pa[0])[0];\n")
        );
        let out = size_register_banks(&unpack_half_registers(&module));
        let (directive, helper) = (out.find("enable dual_source_blending;"), out.find("fn gxp_q2("));
        assert!(directive < helper, "the helper must follow the directives:\n{out}");
        assert!(helper.is_some(), "the helper must be emitted when it is called:\n{out}");
        assert!(out.contains("var pa_h: array<vec2<f32>, 1>;"), "the home is declared:\n{out}");
    }

    /// A bank with a DYNAMIC subscript keeps every one of its registers packed: there is no
    /// telling which of them the index reaches, so none of them can move.
    #[test]
    fn a_dynamic_subscript_keeps_its_whole_bank_packed() {
        let body = "  pa[0] = gxp_hpk(in.v0.x, in.v0.y);\n\
                    \x20 let a = unpack2x16float(pa[0])[0];\n\
                    \x20 let b = pa[idx[0]];\n";
        let out = unpack_half_registers(&half_region(body));
        assert_eq!(out, half_region(body), "a dynamic subscript disqualifies the bank:\n{out}");
    }

    fn instr(op: Op, dest: Option<Operand>, srcs: Vec<Operand>, mask: [bool; 4]) -> Instr {
        Instr { op, pred: Predicate::Always, dest, write_mask: mask, srcs, half_precision: false, raw: 0, group: 0, blocked: None }
    }

    fn shader(kind: ProgramKind, instrs: Vec<Instr>) -> Shader {
        Shader { kind, instrs }
    }

    /// A claim WIDER than the usage it names places nothing - the baseball title's stadium
    /// family, and the shape `claim_width_test` exists for.
    ///
    /// `In.UV1` declares four components and is bound `F16x2`, so its copy fills lanes 4..8 with
    /// the last two carrying the missing-component fill. The claim therefore spans four lanes
    /// and names the TWO-lane `TexCoord(1)`. Honouring the start alone gives
    /// `TexCoord(1)@4x2 Color0@6x10 TexCoord(0)@10x2` - which puts the ALBEDO prefetch's
    /// coordinate on lanes 10 and 11, lanes this vertex program never writes, so every stadium
    /// surface samples its texture at a constant (0,0). MEASURED against the frame: with the
    /// claim refused the same frame draws the stadium's signage, brickwork and scoreboard.
    #[test]
    fn a_claim_wider_than_the_usage_it_names_places_nothing() {
        let vout = vec![
            OutputVarying { usage: VaryingUsage::Color0, base_lane: 4, components: 4 },
            OutputVarying { usage: VaryingUsage::TexCoord(0), base_lane: 8, components: 2 },
            OutputVarying { usage: VaryingUsage::TexCoord(1), base_lane: 10, components: 2 },
            OutputVarying { usage: VaryingUsage::TexCoord(2), base_lane: 12, components: 2 },
        ];
        let claims = vec![(VaryingUsage::TexCoord(1), vec![4, 5, 6, 7])];
        assert_eq!(
            layout_from_forwarding_claims(&vout, &claims, false),
            None,
            "a four-lane claim cannot place a two-lane varying"
        );
        // The same claim over a run its usage CAN hold still places it, so the test is about the
        // width and not about refusing every claim that names a texcoord.
        let claims_fitting = vec![(VaryingUsage::TexCoord(1), vec![4, 5])];
        assert!(layout_from_forwarding_claims(&vout, &claims_fitting, false).is_some());
    }

    #[test]
    fn a_forwarding_claim_places_its_usage_at_the_lane_the_vertex_fills() {
        // One title's sky/background family. The convention gives
        // `Color0@4x4 Color1@8x4 TexCoord(0)@12x2`; the code copies `In.UV1` - a TEXCOORD - from
        // lane 8, and copies `In.VColor` into lanes 12..14, which no four-lane `Color0` can ever
        // start at. The reachable claim settles the order and the unreachable one is ignored: an
        // earlier version demanded BOTH and therefore refused the very layout this family states.
        //
        // THE CLAIM'S RUN IS THE WIDTH OF THE USAGE IT NAMES, and that is now REQUIRED - see
        // `claim_width_test`. The run recorded here was four lanes because the copy fills
        // four; the usage it names is two wide, and honouring the start alone hands the other
        // two to a different varying, contradicting the copy the claim was read from. A
        // baseball title's stadium family is that shape and comes out flat and banded under
        // the start-only rule (its albedo prefetch lands on lanes the vertex never writes).
        // The run here is two lanes, which is what the rule admits and what the resolution
        // below needs; `VITARS_GXP_CLAIM_WIDTH=0` is the arm back to the start-only reading
        // if this family is ever measured to need four.
        let vout = vec![
            OutputVarying { usage: VaryingUsage::Color0, base_lane: 4, components: 4 },
            OutputVarying { usage: VaryingUsage::Color1, base_lane: 8, components: 4 },
            OutputVarying { usage: VaryingUsage::TexCoord(0), base_lane: 12, components: 2 },
        ];
        let claims = vec![
            (VaryingUsage::TexCoord(0), vec![8, 9]),
            (VaryingUsage::Color0, vec![12, 13]),
        ];
        let got = layout_from_forwarding_claims(&vout, &claims, false)
            .expect("the TexCoord claim is reachable");
        assert_eq!(
            got,
            vec![
                OutputVarying { usage: VaryingUsage::Color0, base_lane: 4, components: 4 },
                OutputVarying { usage: VaryingUsage::TexCoord(0), base_lane: 8, components: 2 },
                OutputVarying { usage: VaryingUsage::Color1, base_lane: 10, components: 4 },
            ]
        );

        // No usage's WIDTH moves, so the lane budget still closes exactly - the objection that
        // sank the previous attempt at resolving this.
        assert_eq!(got.iter().map(|v| v.components).sum::<u32>(), 10);

        // A claim the convention already satisfies changes nothing, and "nothing" is reported as
        // no resolution rather than as a layout.
        assert!(
            layout_from_forwarding_claims(&vout, &[(VaryingUsage::Color0, vec![4, 5, 6, 7])], false)
                .is_none()
        );
    }

    #[test]
    fn a_forwarding_claim_overrules_a_layout_the_attributes_placed() {
        // THE ATTRIBUTE ORDER IS A READING OF A PASSTHROUGH PROGRAM, AND THIS PROGRAM IS NOT
        // ONE. MEASURED on a retail title's UI vertex program (`vert_81a7e8b8`): its
        // attributes are `aPosition`@0, `aTexCoord`@4, `aColor`@8, so
        // `container::attribute_order` covers the declared set exactly and reports
        // `TexCoord(0)@4x2 Color0@6x4` as `VaryingOrder::Known`. The CODE moves `aColor`
        // straight into lanes 4..8 and writes the texcoord it divides by `uTexture` into 8..10 -
        // so the cover is satisfied by a program that COMPUTES one of the two varyings, and the
        // inference is simply wrong.
        //
        // It cost the title its art: the paired fragment prefetches its sampler from TEXCOORD 0,
        // which under that layout is the vertex COLOUR (a constant 1,1), so every sprite sampled
        // one flat texel. `plan_interface` therefore asks the claims about a `Known` order too,
        // and this is the shape it has to resolve.
        let vout = vec![
            OutputVarying { usage: VaryingUsage::TexCoord(0), base_lane: 4, components: 2 },
            OutputVarying { usage: VaryingUsage::Color0, base_lane: 6, components: 4 },
        ];
        let got =
            layout_from_forwarding_claims(&vout, &[(VaryingUsage::Color0, vec![4, 5, 6, 7])], false)
            .expect("the colour attribute fills the lane the layout gives TexCoord(0)");
        assert_eq!(
            got,
            vec![
                OutputVarying { usage: VaryingUsage::Color0, base_lane: 4, components: 4 },
                OutputVarying { usage: VaryingUsage::TexCoord(0), base_lane: 8, components: 2 },
            ]
        );
        // The claim spans FOUR lanes and the run at lane 4 is two wide, so `forwarding_contradicts`
        // - which requires a whole-run match - says nothing about it. That is why the resolver,
        // not the contradiction report, is what admits a re-layout.
        assert!(forwarding_contradicts(&vout, &[(VaryingUsage::Color0, vec![4, 5, 6, 7])]).is_none());
    }

    #[test]
    fn pa_reads_are_read_before_write_only() {
        // PA[4] read as a 2D coord (registers 4,5) is a true input. PA[8] is WRITTEN by the
        // first instruction and then sampled - a computed / dependent coordinate, NOT an input.
        // PA[10] is read and never written, so it is an input.
        let sh = shader(
            ProgramKind::Fragment,
            vec![
                instr(Op::Mov, Some(Operand::plain(Bank::PrimaryAttr, 8, 1)), vec![Operand::plain(Bank::PrimaryAttr, 4, 1)], [true, true, false, false]),
                instr(Op::Tex { unit: 0, coords: 2, coord_half: false, lod: crate::ir::TexLod::Implicit }, Some(Operand::plain(Bank::Temp, 0, 0)), vec![Operand::plain(Bank::PrimaryAttr, 8, 1)], [true; 4]),
                instr(Op::Tex { unit: 1, coords: 2, coord_half: false, lod: crate::ir::TexLod::Implicit }, Some(Operand::plain(Bank::Temp, 4, 0)), vec![Operand::plain(Bank::PrimaryAttr, 10, 1)], [true; 4]),
            ],
        );
        let (inputs, _) = pa_read_before_write(&sh);
        let regs: Vec<usize> = (0..BANK_REGS).filter(|&r| inputs[r]).collect();
        assert_eq!(regs, vec![4, 5, 10, 11]);
    }

    #[test]
    fn a_packed_byte_read_is_one_register_not_four() {
        // `CopyFx8 o[0] <- pa[0]` reads FOUR CHANNELS out of ONE register - they are its four
        // bytes. Reading it at F32 marks `pa[0..4)` as inputs, and a fragment that declares one
        // primary register is then refused for reading `pa[1]`, which is exactly how a title's
        // two-instruction passthrough (`Nop`, then this) failed to link.
        let mut i = instr(
            Op::CopyFx8,
            Some(Operand::plain(Bank::Output, 0, 1)),
            vec![Operand::plain(Bank::PrimaryAttr, 0, 2)],
            [true; 4],
        );
        i.half_precision = false;
        let (inputs, _) = pa_read_before_write(&shader(ProgramKind::Fragment, vec![i]));
        let regs: Vec<usize> = (0..BANK_REGS).filter(|&r| inputs[r]).collect();
        assert_eq!(regs, vec![0], "four bytes of pa[0], not pa[0..4)");
    }

    #[test]
    fn f16_reads_resolve_to_a_register_pair() {
        // An F16 operand's four channels share a REGISTER PAIR (index + selector/2), so a
        // 4-channel read at index 6 touches registers 6 and 7 - not 6..9. Getting this wrong is
        // the factor-of-two that mis-routes every F16 varying.
        let mut i = instr(
            Op::Mov,
            Some(Operand::plain(Bank::Temp, 0, 0)),
            vec![Operand::plain(Bank::PrimaryAttr, 6, 1)],
            [true; 4],
        );
        i.half_precision = true;
        let (inputs, _) = pa_read_before_write(&shader(ProgramKind::Fragment, vec![i]));
        let regs: Vec<usize> = (0..BANK_REGS).filter(|&r| inputs[r]).collect();
        assert_eq!(regs, vec![6, 7]);
    }

    /// A fragment `Program` carrying the interpolant interface + PA allocation the linker reads.
    fn fragment_program(interpolants: Vec<Interpolant>, primary_reg_count: u16) -> Program {
        Program { kind: ProgramKind::Fragment, primary_reg_count, interpolants, ..vertex_program(0, Vec::new(), 0) }
    }

    /// A minimal vertex `Program` carrying only the fields the linker reads.
    fn vertex_program(secondary_reg_count: u16, attrs: Vec<Parameter>, hash: u64) -> Program {
        Program {
            // These fixtures set `output_varyings` explicitly, so their order IS the order
            // under test - it must not be re-derived from a fragment.
            output_order: crate::container::VaryingOrder::Known,
            varyings_error: None,
            default_uniform_regs: 0,
            sa_base_from_container: true,
            containers: Vec::new(),
            uniform_buffer_bindings: Vec::new(),
            secondary_code: Vec::new(),
            literals: Vec::new(),
            texture_control: Vec::new(),
            kind: ProgramKind::Vertex,
            major: 1,
            minor: 4,
            size: 0,
            primary_reg_count: 0,
            secondary_reg_count,
            temp_reg_count: 0,
            parameters: attrs,
            code: Vec::new(),
            interpolants: Vec::new(),
            output_varyings: Vec::new(),
            hash,
        }
    }

    /// A primary read of a texture-control register the secondary never writes binds zero
    /// and reports, instead of refusing the pair. MEASURED on a title's post pass: DATA
    /// container 19 at sa[0] x7, texture control for unit 10 at sa[2], one literal at sa[6],
    /// no default uniform buffer, and the primary reads sa[2]. Refusing it dropped the whole
    /// frame to the software path, which skips the colour and post passes that frame is made
    /// of - the black flicker - where binding zero keeps every other pass exact and names
    /// the one value nobody has established.
    #[test]
    fn a_texture_control_sa_read_binds_zero_instead_of_refusing() {
        let mut program = fragment_program(Vec::new(), 0);
        program.secondary_reg_count = 7;
        program.containers = vec![crate::container::Container {
            index: 19,
            base_sa: 0,
            size_regs: 7,
        }];
        program.texture_control = vec![(2, 10)];
        program.literals = vec![(6, 0x3f80_0000)];
        let read = instr(
            Op::Mov,
            Some(Operand::plain(Bank::Temp, 0, 0)),
            vec![Operand::plain(Bank::SecondaryAttr, 2, 3)],
            [true, false, false, false],
        );
        let literals = secondary_attr_init(&shader(ProgramKind::Fragment, vec![read]), &program)
            .expect("the pair links");
        assert!(literals.contains(&(2, 0)), "sa[2] binds zero: {literals:?}");
    }

    fn texcoord_out(index: u8, base_lane: u32, components: u32) -> OutputVarying {
        OutputVarying { usage: VaryingUsage::TexCoord(index), base_lane, components }
    }

    fn texcoord_in(index: u8, pa_base: u8, register_count: u8, half: bool) -> Interpolant {
        Interpolant {
            usage: VaryingUsage::TexCoord(index),
            pa_base,
            register_count,
            span: register_count,
            half,
            prefetch: None,
            prefetch_regs: 2,
        }
    }

    /// The same, plus a PDS-prefetched sample from `unit` coordinated by TEXCOORD `source` - so
    /// its span carries two more registers for the sample's four packed F16 components.
    fn texcoord_in_prefetched(
        index: u8,
        pa_base: u8,
        register_count: u8,
        unit: u8,
        source: u8,
    ) -> Interpolant {
        Interpolant {
            span: register_count + PREFETCH_REGS as u8,
            prefetch: Some(SamplePrefetch { unit, source_texcoord: source, last: true, lookup: crate::container::PrefetchLookup::Plain }),
            prefetch_regs: 2,
            ..texcoord_in(index, pa_base, register_count, true)
        }
    }

    fn sampler(unit: i32, cube: bool) -> Parameter {
        Parameter {
            name: String::new(),
            category: ParamCategory::Sampler,
            ptype: ParamType::F32,
            component_count: 4,
            container_index: 0,
            sampler_cube: cube,
            array_size: 1,
            resource_index: unit,
            semantic: 0,
            semantic_index: 0,
        }
    }

    /// The PA register each component of `plan` lands in, for assertions that only care about
    /// placement (a sample coordinate lands in no register and is reported as `None`).
    fn destinations(plan: &[VaryingComponent]) -> Vec<(u32, Option<u32>)> {
        plan.iter()
            .map(|c| match c.dest {
                ComponentDest::Register(r) => (r, None),
                ComponentDest::Half { register, slot } => (register, Some(slot)),
                ComponentDest::SampleCoord { .. } => (u32::MAX, None),
            })
            .collect()
    }

    /// A fragment that reads PA registers `regs` (F32, one channel each) - enough to mark them
    /// as live inputs for the interface planner.
    fn fragment_reading(regs: &[u8]) -> Shader {
        shader(
            ProgramKind::Fragment,
            regs.iter()
                .map(|&r| {
                    instr(
                        Op::Mov,
                        Some(Operand::plain(Bank::Temp, 0, 0)),
                        vec![Operand::plain(Bank::PrimaryAttr, r, 1)],
                        [true, false, false, false],
                    )
                })
                .collect(),
        )
    }

    #[test]
    fn f16_varying_costs_two_vertex_lanes_per_register() {
        // TEXCOORD1 is 4 components on the vertex (lanes 10..13) and arrives F16-packed in TWO
        // fragment PA registers. The interface must carry all four components - one vertex lane
        // each - and pair them into the two registers, not map register-to-register.
        let mut vprog = vertex_program(0, Vec::new(), 0);
        vprog.output_varyings = vec![texcoord_out(0, 6, 4), texcoord_out(1, 10, 4)];
        let fprog = fragment_program(vec![texcoord_in(1, 0, 2, true)], 4);
        let iface = plan_interface(&vprog, &fprog, &fragment_reading(&[0]), false).unwrap();
        assert_eq!(
            iface.components,
            vec![
                VaryingComponent { vertex_lane: 10, dest: ComponentDest::Half { register: 0, slot: 0 } },
                VaryingComponent { vertex_lane: 11, dest: ComponentDest::Half { register: 0, slot: 1 } },
                VaryingComponent { vertex_lane: 12, dest: ComponentDest::Half { register: 1, slot: 0 } },
                VaryingComponent { vertex_lane: 13, dest: ComponentDest::Half { register: 1, slot: 1 } },
            ]
        );
        assert!(iface.prefetches.is_empty());
    }

    #[test]
    fn f32_varying_costs_one_register_per_component() {
        let mut vprog = vertex_program(0, Vec::new(), 0);
        vprog.output_varyings = vec![texcoord_out(3, 6, 4)];
        let fprog = fragment_program(vec![texcoord_in(3, 0, 4, false)], 4);
        let plan = plan_interface(&vprog, &fprog, &fragment_reading(&[0]), false).unwrap().components;
        assert_eq!(plan.len(), 4);
        assert!(plan.iter().enumerate().all(|(c, v)| v.vertex_lane == 6 + c as u32
            && v.dest == ComponentDest::Register(c as u32)));
    }

    #[test]
    fn odd_width_f16_varying_half_fills_its_last_register() {
        // A 3-component F16 texcoord occupies ceil(3/2) = 2 registers; the second carries only
        // its low half.
        let mut vprog = vertex_program(0, Vec::new(), 0);
        vprog.output_varyings = vec![texcoord_out(2, 6, 3)];
        let fprog = fragment_program(vec![texcoord_in(2, 0, 2, true)], 2);
        let plan = plan_interface(&vprog, &fprog, &fragment_reading(&[0]), false).unwrap().components;
        assert_eq!(plan.len(), 3);
        assert_eq!(
            plan[2],
            VaryingComponent { vertex_lane: 8, dest: ComponentDest::Half { register: 1, slot: 0 } }
        );
    }

    /// A fragment that declares LESS room than the vertex writes reads a PREFIX, and the surplus
    /// is not routed anywhere.
    ///
    /// This used to be a hard failure on the reasoning that the surplus would land on the next
    /// interpolant. It would have - in this planner - which is why the routing is clamped. The
    /// test that matters is the second assertion: nothing is planned past the declared span.
    #[test]
    fn a_fragment_narrower_than_its_vertex_reads_a_prefix() {
        let mut vprog = vertex_program(0, Vec::new(), 0);
        vprog.output_varyings = vec![texcoord_out(1, 6, 4)];
        let fprog = fragment_program(vec![texcoord_in(1, 0, 2, false)], 2);
        let plan = plan_interface(&vprog, &fprog, &fragment_reading(&[0]), false).unwrap().components;
        assert_eq!(plan.len(), 2, "only the two components the fragment declared are routed");
        assert!(
            plan.iter().all(|c| matches!(c.dest, ComponentDest::Register(r) if r < 2)),
            "nothing may be routed past the declared span: {plan:?}"
        );
        assert_eq!(plan[0].vertex_lane, 6, "and it is the FIRST components that are taken");
        assert_eq!(plan[1].vertex_lane, 7);
    }

    /// The half-precision shape a real draw hits: the vertex writes four texcoord components and
    /// the fragment declares ONE half register, which holds two.
    #[test]
    fn a_half_precision_fragment_narrower_than_its_vertex_reads_two_components() {
        let mut vprog = vertex_program(0, Vec::new(), 0);
        vprog.output_varyings = vec![texcoord_out(0, 6, 4)];
        let fprog = fragment_program(vec![texcoord_in(0, 0, 1, true)], 1);
        let plan = plan_interface(&vprog, &fprog, &fragment_reading(&[0]), false).unwrap().components;
        assert_eq!(plan.len(), 2);
        assert!(
            plan.iter().all(|c| matches!(c.dest, ComponentDest::Half { register: 0, .. })),
            "both components share the one declared register: {plan:?}"
        );
    }

    #[test]
    fn a_declared_but_unread_interpolant_is_not_routed() {
        // The fragment declares FOG (whose vertex placement is not established) but never reads
        // it. It cannot affect the picture, so it must not block the link - while the texcoord
        // it does read still routes.
        let mut vprog = vertex_program(0, Vec::new(), 0);
        vprog.output_varyings = vec![texcoord_out(1, 6, 4)];
        let fprog = fragment_program(
            vec![
                texcoord_in(1, 0, 2, true),
                Interpolant {
                    usage: VaryingUsage::Fog,
                    pa_base: 2,
                    register_count: 1,
                    span: 1,
                    half: false,
                    prefetch: None,
                    prefetch_regs: 2,
                },
            ],
            4,
        );
        let plan = plan_interface(&vprog, &fprog, &fragment_reading(&[0]), false).unwrap().components;
        assert_eq!(destinations(&plan), vec![(0, Some(0)), (0, Some(1)), (1, Some(0)), (1, Some(1))]);
    }

    /// A PROGRAM THAT DECLARES NO INTERPOLANTS IS NOT A PASSTHROUGH - the football
    /// title's `frag_90c054e0`, whose draws were being DROPPED.
    ///
    /// The passthrough treatment exists for a program whose colour IS its primary-attribute
    /// file, loaded there by the PDS. What the PDS loads is the program's DECLARED
    /// interpolants, so a program that declares none has nothing loaded and those registers
    /// are undefined on the hardware too. Demanding they be fed asks for a value that does
    /// not exist, and refusing the pair drops the draw.
    #[test]
    fn a_program_declaring_no_interpolants_is_not_treated_as_a_passthrough() {
        let mut vprog = vertex_program(0, Vec::new(), 0);
        vprog.output_varyings = vec![texcoord_out(1, 6, 4)];
        // No interpolants and NO decode error - the count of 0 is true.
        let fprog = fragment_program(Vec::new(), 4);
        assert_eq!(fprog.varyings_error, None, "the fixture must be an empty DECLARATION, not a failed decode");
        let iface = plan_interface(&vprog, &fprog, &fragment_reading(&[]), false)
            .expect("a program that interpolates nothing has nothing that needs feeding");
        assert!(iface.components.is_empty(), "nothing declared, so nothing routed: {:?}", iface.components);
    }

    /// ...BUT AN EMPTY LIST THAT IS AN EMPTY LIST BECAUSE THE BLOCK DID NOT PARSE KEEPS
    /// THE OLD, CONSERVATIVE TREATMENT.
    ///
    /// This is the one that makes the rule above safe. Without it a varyings-block decode gap
    /// would quietly start emitting zero-initialised colour - a silently wrong picture with
    /// nothing in the log - which is the exact failure the whole refusal path exists to avoid.
    #[test]
    fn an_interpolant_list_empty_because_the_block_did_not_decode_is_still_refused() {
        let mut vprog = vertex_program(0, Vec::new(), 0);
        vprog.output_varyings = vec![texcoord_out(1, 6, 4)];
        let mut fprog = fragment_program(Vec::new(), 4);
        fprog.varyings_error = Some("fixture: the block did not decode");
        assert_eq!(
            plan_interface(&vprog, &fprog, &fragment_reading(&[]), false).unwrap_err(),
            LinkError::PaReadUnfed {
                register: 0,
                varyings_error: Some("fixture: the block did not decode"),
            },
            "an empty list from a FAILED decode must not be read as 'declares nothing'"
        );
    }

    /// A REAL PASSTHROUGH STILL DEMANDS ITS ROUTING, AND A MASKED-OFF DRAW STILL LIFTS IT.
    ///
    /// The program here DOES declare an interpolant, so the passthrough reading applies and
    /// every register of the primary allocation must be fed. The declared TexCoord covers
    /// PA0..1 and the allocation is 4, so PA2 is unfed and the pair is refused - which is the
    /// behaviour the titles that depend on the passthrough treatment rely on.
    ///
    /// The second arm is [`LinkOptions::colour_output_masked_off`]: a colour that cannot reach
    /// a pixel is exact whatever it holds, so the same program links.
    #[test]
    fn a_passthrough_that_declares_interpolants_is_refused_unless_the_colour_is_masked_off() {
        let mut vprog = vertex_program(0, Vec::new(), 0);
        vprog.output_varyings = vec![texcoord_out(1, 6, 4)];
        let fprog = fragment_program(vec![texcoord_in(1, 0, 2, true)], 4);
        let body = fragment_reading(&[]);

        assert_eq!(
            plan_interface(&vprog, &fprog, &body, false).unwrap_err(),
            LinkError::PaReadUnfed { register: 2, varyings_error: None },
            "a declared interpolant means the register file IS the colour, so it must be fed"
        );

        plan_interface(&vprog, &fprog, &body, true)
            .expect("a colour that cannot reach a pixel is exact whatever it holds");
    }

    /// A TEXCOORD the vertex does not write at all is the zero-component case of the iterator's
    /// default fill: every register the fragment declares for it gets (0, 0, 0, 1), as halves
    /// here - `(0, 0)` then `(0, 1)`.
    #[test]
    fn a_read_texcoord_the_vertex_does_not_produce_gets_the_iterator_default() {
        let mut vprog = vertex_program(0, Vec::new(), 0);
        vprog.output_varyings = vec![texcoord_out(1, 6, 4)];
        let fprog = fragment_program(vec![texcoord_in(4, 0, 2, true)], 4);
        let iface = plan_interface(&vprog, &fprog, &fragment_reading(&[0]), false)
            .expect("an unfed texcoord is fed the default");
        assert!(iface.components.is_empty());
        assert_eq!(iface.defaults, vec![(0, [0.0, 0.0], true), (1, [0.0, 1.0], true)]);
    }

    #[test]
    fn a_pa_read_nothing_feeds_is_a_hard_failure() {
        // The fragment reads PA[4] before writing it. That is inside the PA registers the
        // container allocates, but neither an interpolant's data nor a prefetched sample covers
        // it, so nothing in the pipeline supplies its value. It cannot be dismissed as scratch:
        // scratch is written before it is read. Emitting would read a zero-initialised register
        // and paint a silently wrong colour.
        let mut vprog = vertex_program(0, Vec::new(), 0);
        vprog.output_varyings = vec![texcoord_out(1, 6, 4)];
        let fprog = fragment_program(vec![texcoord_in(1, 0, 2, true)], 8);
        assert_eq!(
            plan_interface(&vprog, &fprog, &fragment_reading(&[0, 4]), false).unwrap_err(),
            LinkError::PaReadUnfed { register: 4, varyings_error: None }
        );
    }

    #[test]
    fn a_pa_register_written_before_it_is_read_is_scratch_not_a_varying() {
        // The complement of the case above: the shader writes PA[4] and only then reads it, so
        // it carries an intermediate value (a dependent texture coordinate, say) and needs no
        // vertex output. It must neither be routed nor block the link.
        let mut vprog = vertex_program(0, Vec::new(), 0);
        vprog.output_varyings = vec![texcoord_out(1, 6, 4)];
        let fprog = fragment_program(vec![texcoord_in(1, 0, 2, true)], 8);
        let mut fshader = fragment_reading(&[0]);
        fshader.instrs.insert(
            0,
            instr(Op::Mov, Some(Operand::plain(Bank::PrimaryAttr, 4, 0)), vec![], [true; 4]),
        );
        fshader.instrs.push(instr(
            Op::Mov,
            Some(Operand::plain(Bank::Temp, 0, 0)),
            vec![Operand::plain(Bank::PrimaryAttr, 4, 2)],
            [true; 4],
        ));
        let plan = plan_interface(&vprog, &fprog, &fshader, false).unwrap().components;
        assert_eq!(destinations(&plan), vec![(0, Some(0)), (0, Some(1)), (1, Some(0)), (1, Some(1))]);
    }

    #[test]
    fn a_pa_read_beyond_the_container_allocation_is_a_hard_failure() {
        let mut vprog = vertex_program(0, Vec::new(), 0);
        vprog.output_varyings = vec![texcoord_out(1, 6, 4)];
        let fprog = fragment_program(vec![texcoord_in(1, 0, 2, true)], 4);
        assert_eq!(
            plan_interface(&vprog, &fprog, &fragment_reading(&[0, 9]), false).unwrap_err(),
            LinkError::PaReadBeyondAllocation { register: 9, primary_regs: 4 }
        );
    }

    #[test]
    fn a_prefetched_sample_feeds_the_two_registers_after_the_data() {
        // TEXCOORD1's descriptor declares a sample from unit 13 coordinated by TEXCOORD0. Its
        // own data lands in PA[0..2] and the sample's four F16 components in PA[2..4] - which is
        // why the shader can read PA[2] without any SMP instruction ever naming unit 13.
        let mut vprog = vertex_program(0, Vec::new(), 0);
        vprog.output_varyings = vec![texcoord_out(0, 6, 4), texcoord_out(1, 10, 4)];
        let mut fprog = fragment_program(vec![texcoord_in_prefetched(1, 0, 2, 13, 0)], 4);
        fprog.parameters = vec![sampler(13, false)];

        let iface = plan_interface(&vprog, &fprog, &fragment_reading(&[0, 2]), false).unwrap();
        assert_eq!(
            iface.prefetches,
            vec![PlannedPrefetch { unit: 13, pa_base: 2, regs: 2, coords: vec![4, 5], cube: false, projective: false, coords_unfed: false }]
        );
        // The interface carries TEXCOORD1's four components, then the two sample coordinates
        // taken from TEXCOORD0 - which is NOT itself an interpolant of this fragment.
        assert_eq!(
            iface.components.iter().map(|c| c.vertex_lane).collect::<Vec<_>>(),
            vec![10, 11, 12, 13, 6, 7]
        );
        assert_eq!(
            iface.components[4].dest,
            ComponentDest::SampleCoord { prefetch: 0, coord: 0 }
        );
    }

    #[test]
    fn a_prefetched_sample_the_shader_never_reads_is_not_taken() {
        // The PDS fetched it, but this shader looks only at the interpolated data. Issuing the
        // sample anyway would bind a texture the pipeline does not need - and would fail the
        // link outright when that texture is missing.
        let mut vprog = vertex_program(0, Vec::new(), 0);
        vprog.output_varyings = vec![texcoord_out(0, 6, 4), texcoord_out(1, 10, 4)];
        let fprog = fragment_program(vec![texcoord_in_prefetched(1, 0, 2, 13, 0)], 4);
        let iface = plan_interface(&vprog, &fprog, &fragment_reading(&[0]), false).unwrap();
        assert!(iface.prefetches.is_empty());
        assert_eq!(iface.components.len(), 4);
    }

    #[test]
    fn a_prefetch_from_an_undeclared_sampler_is_a_hard_failure() {
        // Without a declared sampler the texture's dimensionality is unknown, so neither the
        // WGSL texture type nor the coordinate count can be derived. Fall back, never guess.
        let mut vprog = vertex_program(0, Vec::new(), 0);
        vprog.output_varyings = vec![texcoord_out(0, 6, 4), texcoord_out(1, 10, 4)];
        let fprog = fragment_program(vec![texcoord_in_prefetched(1, 0, 2, 13, 0)], 4);
        assert_eq!(
            plan_interface(&vprog, &fprog, &fragment_reading(&[0, 2]), false).unwrap_err(),
            LinkError::PrefetchUnitNotDeclared { unit: 13 }
        );
    }

    #[test]
    fn a_cube_prefetch_takes_three_coordinates() {
        let mut vprog = vertex_program(0, Vec::new(), 0);
        vprog.output_varyings = vec![texcoord_out(0, 6, 4), texcoord_out(1, 10, 4)];
        let mut fprog = fragment_program(vec![texcoord_in_prefetched(1, 0, 2, 15, 0)], 4);
        fprog.parameters = vec![sampler(15, true)];
        let iface = plan_interface(&vprog, &fprog, &fragment_reading(&[0, 2]), false).unwrap();
        assert_eq!(iface.prefetches[0].coords.len(), 3);
        assert!(iface.prefetches[0].cube);
        assert_eq!(iface.prefetches[0].binding().wgsl_type(), "texture_cube<f32>");
    }

    fn texcoord_in_projective(index: u8, pa_base: u8, register_count: u8, unit: u8, source: u8) -> Interpolant {
        let mut it = texcoord_in_prefetched(index, pa_base, register_count, unit, source);
        if let Some(pf) = it.prefetch.as_mut() {
            pf.lookup = crate::container::PrefetchLookup::Projective;
        }
        it
    }

    /// The fragment of `a_projective_prefetch_*`: TEXCOORD1's data in PA[0..2] and unit 4's
    /// sample in PA[2..4], coordinated by TEXCOORD0 - a baseball title's grass sampling `PlayerShadowsTarget`.
    fn projective_pair(texcoord0_width: u32) -> (Program, Program) {
        let mut vprog = vertex_program(0, Vec::new(), 0);
        vprog.output_varyings = vec![texcoord_out(0, 6, texcoord0_width), texcoord_out(1, 10, 4)];
        let mut fprog = fragment_program(vec![texcoord_in_projective(1, 0, 2, 4, 0)], 4);
        fprog.parameters = vec![sampler(4, false)];
        (vprog, fprog)
    }

    #[test]
    fn a_projective_prefetch_routes_the_texcoords_w_and_stays_a_2d_binding() {
        // TEXCOORD0 is the homogeneous screen position (x', y', z, w) at lanes 6..10, so the
        // coordinate is lanes 6 and 7 divided by lane 9 - and NOT lane 8, the depth.
        let (vprog, fprog) = projective_pair(4);
        let iface = plan_interface(&vprog, &fprog, &fragment_reading(&[0, 2]), false).unwrap();
        let pf = &iface.prefetches[0];
        assert!(pf.projective);
        let lanes: Vec<u32> = pf.coords.iter().map(|&i| iface.components[i].vertex_lane).collect();
        assert_eq!(lanes, vec![6, 7, 9]);
        assert_eq!(iface.components[pf.coords[2]].dest, ComponentDest::SampleCoord { prefetch: 0, coord: 3 });
        // The TEXTURE is flat: projection is a property of the coordinate.
        assert_eq!(pf.binding().wgsl_type(), "texture_2d<f32>");
        assert_eq!(pf.coord_arity(), 2);
    }

    #[test]
    fn a_projective_prefetch_off_a_three_component_texcoord_divides_by_the_iterators_one() {
        // The iterator fills a missing fourth component with the texcoord default w = 1, so a
        // vertex that writes three lanes gets the plain lookup - and no lane past its varying
        // is routed (lane 9 would be the NEXT varying's first component).
        let (vprog, fprog) = projective_pair(3);
        let iface = plan_interface(&vprog, &fprog, &fragment_reading(&[0, 2]), false).unwrap();
        let pf = &iface.prefetches[0];
        assert!(!pf.projective);
        let lanes: Vec<u32> = pf.coords.iter().map(|&i| iface.components[i].vertex_lane).collect();
        assert_eq!(lanes, vec![6, 7]);
    }

    #[test]
    fn a_projective_prefetch_samples_at_xy_over_w() {
        // The emitted sample, against the plain reading as its negative control: the same pair
        // with the descriptor's lookup field at 1 samples the raw (x', y') - which is what wrapped
        // `PlayerShadowsTarget` across that title's whole infield as a grid of dark dashes.
        let emit = |projective: bool| {
            let (vprog, mut fprog) = projective_pair(4);
            if !projective {
                fprog.interpolants[0].prefetch.as_mut().unwrap().lookup = crate::container::PrefetchLookup::Plain;
            }
            let fsh = fragment_reading(&[0, 2]);
            let vsh = shader(
                ProgramKind::Vertex,
                vec![instr(Op::Mov, Some(Operand::plain(Bank::Output, 6, 2)), vec![Operand::plain(Bank::PrimaryAttr, 0, 1)], [true; 4])],
            );
            let iface = plan_interface(&vprog, &fprog, &fsh, false).unwrap();
            let fplan = plan_bindings(&fsh, 0, |_| false);
            let mut fplan = fplan;
            for pf in &iface.prefetches {
                fplan.samplers.push(pf.binding());
            }
            let vplan = plan_vertex_bindings(&vprog, &vsh);
            let locations = (iface.components.len() as u32).div_ceil(4);
            build_linked_module(
                &emit_body(&vsh).unwrap(), &vplan, &vprog, &[], &emit_body(&fsh).unwrap(), &fplan, &fprog, &[],
                &iface, locations, false,
            )
        };
        let proj = emit(true);
        assert!(
            proj.contains("textureSampleBias(t4, s4, vec2<f32>(vec2<f32>(in.v1.x, in.v1.y) / in.v1.z), gxp_depth.tex_bias[1][0]);"),
            "{proj}"
        );
        let plain = emit(false);
        assert!(plain.contains("textureSampleBias(t4, s4, vec2<f32>(in.v1.x, in.v1.y), gxp_depth.tex_bias[1][0]);"), "{plain}");
        assert!(!plain.contains(") / in.v"), "{plain}");
    }

    #[test]
    fn a_zero_bias_unit_samples_and_prefetches_without_the_bias_lane() {
        // The guest default bias is exactly zero, and the standing spelling still
        // loads the per-draw lane into every sample. A unit the caller names zero
        // spells plain `textureSample`; a guest-biased sample keeps its own term
        // alone, and a unit not named keeps the lane whole.
        let body = "  let a = textureSampleBias(t0, s0, vec2<f32>(pa[0], pa[1]), gxp_depth.tex_bias[0][0]);\n\
                    let b = textureSampleBias(t0, s0, vec2<f32>(vec2<f32>(pa[0], pa[1]) / pa[3]), bitcast<f32>(r[2]) + gxp_depth.tex_bias[0][0]);\n\
                    let c = textureSampleBias(t5, s5, vec2<f32>(pa[0], pa[1]), gxp_depth.tex_bias[1][1]);\n";
        let elided = crate::wgsl::elide_zero_texture_bias(body, 1);
        assert!(
            elided.contains("let a = textureSample(t0, s0, vec2<f32>(pa[0], pa[1]));"),
            "{elided}"
        );
        assert!(
            elided.contains(
                "let b = textureSampleBias(t0, s0, vec2<f32>(vec2<f32>(pa[0], pa[1]) / pa[3]), bitcast<f32>(r[2]));"
            ),
            "{elided}"
        );
        assert!(
            elided.contains("let c = textureSampleBias(t5, s5, vec2<f32>(pa[0], pa[1]), gxp_depth.tex_bias[1][1]);"),
            "{elided}"
        );
        assert_eq!(crate::wgsl::elide_zero_texture_bias(body, 0), body);
        // The prefetch of a zero unit spells plain too; unnamed, it keeps the lane.
        let emit = |zero_bias_units: u64| {
            let (vprog, mut fprog) = projective_pair(4);
            fprog.interpolants[0].prefetch.as_mut().unwrap().lookup =
                crate::container::PrefetchLookup::Plain;
            let fsh = fragment_reading(&[0, 2]);
            let vsh = shader(
                ProgramKind::Vertex,
                vec![instr(Op::Mov, Some(Operand::plain(Bank::Output, 6, 2)), vec![Operand::plain(Bank::PrimaryAttr, 0, 1)], [true; 4])],
            );
            let iface = plan_interface(&vprog, &fprog, &fsh, false).unwrap();
            let mut fplan = plan_bindings(&fsh, 0, |_| false);
            for pf in &iface.prefetches {
                fplan.samplers.push(pf.binding());
            }
            fplan.zero_bias_units = zero_bias_units;
            let vplan = plan_vertex_bindings(&vprog, &vsh);
            let locations = (iface.components.len() as u32).div_ceil(4);
            build_linked_module(
                &emit_body(&vsh).unwrap(), &vplan, &vprog, &[], &emit_body(&fsh).unwrap(), &fplan, &fprog, &[],
                &iface, locations, false,
            )
        };
        let zero = emit(1 << 4);
        assert!(
            zero.contains("textureSample(t4, s4, vec2<f32>(in.v1.x, in.v1.y));"),
            "{zero}"
        );
        assert!(!zero.contains("textureSampleBias(t4"), "{zero}");
        let biased = emit(0);
        assert!(
            biased.contains("textureSampleBias(t4, s4, vec2<f32>(in.v1.x, in.v1.y), gxp_depth.tex_bias[1][0]);"),
            "{biased}"
        );
    }

    #[test]
    fn a_one_register_prefetch_read_as_four_bytes_is_packed_as_four_bytes() {
        // The one-register prefetch holds what the fetch returns in the TEXTURE's format; a
        // program that reads it only as `unpack4x8unorm` is reading four unorm bytes, so the
        // sample must be packed as four bytes - not the red channel's float bits (a 2D skater
        // title's every layer drew as a translucent wash, capsule cap-oo). A program that
        // reads it at full precision keeps the full-precision reading: the negative control.
        let emit = |body: &dyn Fn(u32) -> String| {
            let (vprog, mut fprog) = projective_pair(4);
            fprog.interpolants[0].prefetch.as_mut().unwrap().lookup = crate::container::PrefetchLookup::Plain;
            fprog.interpolants[0].prefetch_regs = 1;
            let fsh = fragment_reading(&[0, 2]);
            let vsh = shader(
                ProgramKind::Vertex,
                vec![instr(Op::Mov, Some(Operand::plain(Bank::Output, 6, 2)), vec![Operand::plain(Bank::PrimaryAttr, 0, 1)], [true; 4])],
            );
            let iface = plan_interface(&vprog, &fprog, &fsh, false).unwrap();
            let base = iface.prefetches[0].pa_base;
            let mut fplan = plan_bindings(&fsh, 0, |_| false);
            for pf in &iface.prefetches {
                fplan.samplers.push(pf.binding());
            }
            let vplan = plan_vertex_bindings(&vprog, &vsh);
            let locations = (iface.components.len() as u32).div_ceil(4);
            let module = build_linked_module(
                &emit_body(&vsh).unwrap(), &vplan, &vprog, &[], &body(base), &fplan, &fprog, &[],
                &iface, locations, false,
            );
            (module, base)
        };
        let (bytes, b) = emit(&|b| format!("  o[0] = pack4x8unorm(unpack4x8unorm(pa[{b}]));\n"));
        assert!(bytes.contains(&format!("pa[{b}] = pack4x8unorm(pf0);")), "{bytes}");
        let (full, b) = emit(&|b| format!("  r[0] = bitcast<u32>(bitcast<f32>(pa[{b}]) * 2.0);\n"));
        assert!(full.contains(&format!("pa[{b}] = bitcast<u32>(pf0.x);")), "{full}");
        // Read ONLY as packed halves (a one-channel F16 texture), it is packed as halves.
        let (half, b) = emit(&|b| format!("  r[0] = bitcast<u32>(unpack2x16float(pa[{b}]).x * 2.0);\n"));
        // (The register-home pass gives a register read only as halves a `vec2` home, so the
        // packed store arrives there as the quantised pair.)
        assert!(
            half.contains(&format!("pa[{b}] = {HALF_PK_FN}(pf0.x, pf0.y);"))
                || half.contains(&format!("pa_h[{b}] = gxp_q2(vec2<f32>(pf0.x, pf0.y));")),
            "{half}"
        );
        assert!(!half.contains("bitcast<u32>(pf0.x)"), "{half}");
    }

    #[test]
    fn a_prefetch_whose_texcoord_is_too_narrow_is_a_hard_failure() {
        // A cube sample needs a three-component direction; this texcoord carries two.
        let mut vprog = vertex_program(0, Vec::new(), 0);
        vprog.output_varyings = vec![texcoord_out(0, 6, 2), texcoord_out(1, 10, 4)];
        let mut fprog = fragment_program(vec![texcoord_in_prefetched(1, 0, 2, 15, 0)], 4);
        fprog.parameters = vec![sampler(15, true)];
        assert_eq!(
            plan_interface(&vprog, &fprog, &fragment_reading(&[0, 2]), false).unwrap_err(),
            LinkError::PrefetchCoordTooNarrow { unit: 15, needed: 3, available: 2 }
        );
    }

    /// The fighting title's sprite program (`624410e18249e17f`) in miniature: attributes
    /// `POSITION@pa0, TEXCOORD0@pa4, COLOR0@pa8`, so the attribute reading lays out
    /// `TexCoord(0)@4 Color0@8` - but the code COMPUTES `o[4..8] = uniform * COLOR` and
    /// `o[8..12]` from TEXCOORD through a temp. Linked the attribute way its logo sampled the
    /// vertex colour as a UV and drew black.
    #[test]
    fn a_computed_run_refutes_the_passthrough_reading() {
        use crate::container::{SEMANTIC_COLOR, SEMANTIC_POSITION, SEMANTIC_TEXCOORD};
        let with = |mut p: Parameter, s: u8| {
            p.semantic = s;
            p
        };
        let mut v = vertex_program(
            16,
            vec![
                with(attribute("aPos", 0, 3), SEMANTIC_POSITION),
                with(attribute("aUV", 4, 4), SEMANTIC_TEXCOORD),
                with(attribute("aColor", 8, 4), SEMANTIC_COLOR),
            ],
            0x6244,
        );
        v.output_varyings = vec![texcoord_out(0, 4, 4), OutputVarying { usage: VaryingUsage::Color0, base_lane: 8, components: 4 }];
        let sa = Operand::plain(Bank::SecondaryAttr, 0, 3);
        let code = |uv_extra: Option<Operand>| {
            let mut uv_srcs = vec![Operand::plain(Bank::PrimaryAttr, 4, 1), sa];
            uv_srcs.extend(uv_extra);
            shader(
                ProgramKind::Vertex,
                vec![
                    instr(Op::Mul, Some(Operand::plain(Bank::Output, 4, 2)), vec![sa, Operand::plain(Bank::PrimaryAttr, 8, 1)], [true; 4]),
                    instr(Op::Mad, Some(Operand::plain(Bank::Temp, 0, 0)), uv_srcs, [true; 4]),
                    instr(Op::Mov, Some(Operand::plain(Bank::Output, 8, 2)), vec![Operand::plain(Bank::Temp, 0, 0)], [true; 4]),
                ],
            )
        };
        let sh = code(None);
        assert!(forwarding_claims(&v, &sh).is_empty(), "nothing is MOVED from an attribute");
        let d = derivation_claims(&v, &sh);
        assert!(forwarding_contradicts(&v.output_varyings, &d).is_some(), "{d:?}");
        assert_eq!(
            layout_from_forwarding_claims(&v.output_varyings, &d, true),
            Some(vec![
                OutputVarying { usage: VaryingUsage::Color0, base_lane: 4, components: 4 },
                texcoord_out(0, 8, 4),
            ])
        );
        // A run whose ancestry is TWO attributes names neither: the UV mixed with the position
        // is no longer a claim, and the colour's claim alone is what is left.
        let mixed = derivation_claims(&v, &code(Some(Operand::plain(Bank::PrimaryAttr, 0, 1))));
        assert_eq!(mixed, vec![(VaryingUsage::Color0, vec![4, 5, 6, 7])]);
    }

    fn attribute(name: &str, resource_index: i32, component_count: u8) -> Parameter {
        Parameter {
            name: name.to_string(),
            category: ParamCategory::Attribute,
            ptype: ParamType::F32,
            component_count,
            container_index: 0,
            sampler_cube: false,
            array_size: 1,
            resource_index,
            semantic: 0,
            semantic_index: 0,
        }
    }

    #[test]
    fn build_linked_module_wires_shared_varyings_and_bindings() {
        // Vertex: position attr at pa0, uv attr at pa8. Writes clip position (o0..3) and one
        // varying group (o6..9) from the uv. Fragment: reads that varying (pa0..3), samples a
        // texture from pa lane 0, writes o0 colour.
        let vsh = shader(
            ProgramKind::Vertex,
            vec![
                instr(Op::Mad, Some(Operand::plain(Bank::Output, 0, 2)),
                    vec![Operand::plain(Bank::PrimaryAttr, 0, 1), Operand::plain(Bank::SecondaryAttr, 0, 3), Operand::plain(Bank::Constant, 2, 0)], [true; 4]),
                instr(Op::Mov, Some(Operand::plain(Bank::Output, 6, 2)),
                    vec![Operand::plain(Bank::PrimaryAttr, 8, 1)], [true; 4]),
            ],
        );
        let vprog = vertex_program(4, vec![attribute("position", 0, 4), attribute("uv", 8, 2)], 0xaa);
        let vplan = plan_vertex_bindings(&vprog, &vsh);
        let vbody = emit_body(&vsh).unwrap();

        let fsh = shader(
            ProgramKind::Fragment,
            vec![
                instr(Op::Tex { unit: 0, coords: 2, coord_half: false, lod: crate::ir::TexLod::Implicit }, Some(Operand::plain(Bank::Output, 0, 2)),
                    vec![Operand::plain(Bank::PrimaryAttr, 0, 1)], [true; 4]),
            ],
        );
        let fplan = plan_bindings(&fsh, 0, |_| false);
        let fbody = emit_body(&fsh).unwrap();

        let mut uprog = vertex_program(4, Vec::new(), 0);
        uprog.default_uniform_regs = 4;
        uprog.output_varyings = vec![texcoord_out(0, 6, 4)];
        let fprog = fragment_program(vec![texcoord_in(0, 0, 4, false)], 4);
        let iface = plan_interface(&uprog, &fprog, &fsh, false).unwrap();
        let locations = (iface.components.len() as u32).div_ceil(4);
        let wgsl = build_linked_module(
            &vbody, &vplan, &uprog, &[], &fbody, &fplan, &uprog, &[], &iface, locations, false,
        );

        // Vertex SA is group 0, samplers are group 2, and both stages share @location(0). Every
        // stage-crossing value moves as a raw register through the interpolated components.
        assert!(wgsl.contains("@group(0) @binding(0) var<uniform> vs_sa:"), "{wgsl}");
        assert!(wgsl.contains("@group(2) @binding(0) var t0: texture_2d<f32>;"), "{wgsl}");
        assert!(wgsl.contains("out.v0 = vec4<f32>(bitcast<f32>(o[6]), bitcast<f32>(o[7])"), "{wgsl}");
        assert!(wgsl.contains("pa[0] = bitcast<u32>(in.v0.x);"), "{wgsl}");
        assert!(wgsl.contains("fn vs_main(in: VsIn) -> VsOut"), "{wgsl}");
        assert!(wgsl.contains("fn fs_main(in: FsIn) -> @location(0) vec4<f32>"), "{wgsl}");
    }

    #[test]
    fn output_written_lanes_tracks_the_write_mask() {
        let sh = shader(
            ProgramKind::Vertex,
            vec![instr(
                Op::Mov,
                Some(Operand::plain(Bank::Output, 6, 2)),
                vec![Operand::plain(Bank::PrimaryAttr, 0, 1)],
                [true, true, false, false],
            )],
        );
        let w = output_written_lanes(&sh);
        assert!(w[6] && w[7] && !w[8]);
    }
}


#[cfg(test)]
mod identity_memo_tests {
    use super::*;
    use crate::gxpwrite::{
        self, ContainerSpec, InterpolantSpec, ParamSpec, ProgramSpec, VertexOutputs,
    };
    use crate::usse::asm::{self, Dest, Src};
    use std::sync::Arc;
    use std::sync::atomic::Ordering::Relaxed;

    fn pair() -> (Arc<[u8]>, Arc<[u8]>) {
        let (pa, o) = (Bank::PrimaryAttr, Bank::Output);
        let mv = |dest: u8, src: u8| {
            asm::mov(false, Dest::new(o, dest), [true; 4], Src::reg(pa, src)).expect("mov")
        };
        let containers = vec![
            ContainerSpec { index: 14, base_sa: 0, size_regs: 16 },
            ContainerSpec { index: 16, base_sa: 16, size_regs: 4 },
        ];
        let v = gxpwrite::write(
            &ProgramSpec::vertex(vec![mv(0, 0), mv(4, 4)])
                .with_parameters(vec![
                    ParamSpec::attribute("IN.position", 0, 4),
                    ParamSpec::attribute("IN.color", 4, 4),
                ])
                .with_default_uniform_regs(16)
                .with_containers(containers.clone())
                .with_registers(8, 20, 8)
                .with_outputs(VertexOutputs { color0: false, texcoords: vec![(0, 4)] }),
        );
        let pack = asm::pack(
            Dest::new(Bank::Output, 0),
            asm::PackFmt::U8,
            Bank::PrimaryAttr,
            0,
            asm::PackFmt::F32,
            [0, 1, 2, 3],
            [true; 4],
            true,
        )
        .expect("pack");
        let f = gxpwrite::write(
            &ProgramSpec::fragment(vec![pack])
                .with_interpolants(vec![InterpolantSpec::texcoord(0, 4)])
                .with_default_uniform_regs(16)
                .with_containers(containers)
                .with_registers(4, 20, 8),
        );
        (Arc::from(v), Arc::from(f))
    }

    // One test, sequentially: the hit counter is global, and
    // a neighbouring test flips the f16 arm, so an identity
    // hit is awaited over a few calls rather than assumed
    // of the very next one.
    #[test]
    fn identity_front_memo_answers_without_rehashing() {
        let _guard = crate::arm_test_guard();
        let (v, f) = pair();
        let hits = || IDENTITY_HITS.load(Relaxed);
        let call = |v: &Arc<[u8]>, f: &Arc<[u8]>, opts: LinkOptions| {
            link_programs_memo_arc(v, f, opts)
        };
        let identity_hit = |v: &Arc<[u8]>, f: &Arc<[u8]>, opts: &LinkOptions| {
            for _ in 0..16 {
                let before = hits();
                let r = call(v, f, opts.clone());
                if hits() == before + 1 {
                    return r;
                }
            }
            panic!("no identity hit in 16 calls");
        };

        let first = call(&v, &f, LinkOptions::default()).expect("pair links");
        let second = identity_hit(&v, &f, &LinkOptions::default()).expect("pair links");
        let before = hits();
        let third = call(&v, &f, LinkOptions::default()).expect("pair links");
        assert_eq!(hits(), before + 1, "same allocations answer from identity");
        assert!(Arc::ptr_eq(&second, &third));
        let _ = first;

        // Content-equal distinct allocations share the one
        // content-memo result.
        let v2: Arc<[u8]> = Arc::from(&*v);
        let f2: Arc<[u8]> = Arc::from(&*f);
        assert!(!Arc::ptr_eq(&v, &v2) && !Arc::ptr_eq(&f, &f2));
        let mut shared = false;
        for _ in 0..16 {
            let a = call(&v, &f, LinkOptions::default()).expect("pair links");
            let b = call(&v2, &f2, LinkOptions::default()).expect("pair links");
            if Arc::ptr_eq(&a, &b) {
                shared = true;
                break;
            }
        }
        assert!(shared, "distinct allocations, same content, same result");
        identity_hit(&v2, &f2, &LinkOptions::default()).expect("pair links");

        // Differing options are not conflated, and each
        // spelling then hits by identity.
        let masked = LinkOptions { colour_output_masked_off: true, ..Default::default() };
        let plain = call(&v, &f, LinkOptions::default()).expect("pair links");
        let other = call(&v, &f, masked.clone()).expect("pair links");
        assert!(!Arc::ptr_eq(&plain, &other), "options differ, results differ");
        let other_hit = identity_hit(&v, &f, &masked).expect("pair links");
        assert!(Arc::ptr_eq(&other, &other_hit));
        let dual = LinkOptions { dual_source: true, ..Default::default() };
        let dual_r = call(&v, &f, dual.clone()).expect("pair links");
        assert!(!Arc::ptr_eq(&plain, &dual_r));
        identity_hit(&v, &f, &dual).expect("pair links");

        // A patched-against allocation distinct from the
        // bound vertex but equal in content shares the
        // content result; the same allocation hits identity.
        let patched = LinkOptions { patched_against: Some(v.clone()), ..Default::default() };
        let patched2 = LinkOptions { patched_against: Some(v2.clone()), ..Default::default() };
        let mut shared = false;
        for _ in 0..16 {
            let a = call(&v, &f, patched.clone()).expect("patched pair links");
            let b = call(&v, &f, patched2.clone()).expect("patched pair links");
            if Arc::ptr_eq(&a, &b) {
                shared = true;
                break;
            }
        }
        assert!(shared, "patched content equality still answers");
        identity_hit(&v, &f, &patched).expect("patched pair links");

        // Errors cache by identity too.
        let bad_v: Arc<[u8]> = Arc::from(&[0u8; 16][..]);
        let bad_f: Arc<[u8]> = Arc::from(&[0u8; 16][..]);
        let e1 = call(&bad_v, &bad_f, LinkOptions::default()).unwrap_err();
        let e2 = identity_hit(&bad_v, &bad_f, &LinkOptions::default()).unwrap_err();
        assert_eq!(e1, e2);
    }

    // A memoised translation is spelled under the emission
    // arms standing when it linked. Flipping an arm, the
    // destination-read lowering or dual-source blending
    // after memoisation must relink, never serve the stale
    // WGSL - and the miss reason must say so. The arms are
    // process-wide and neighbouring tests flip some of
    // them, so a phase whose epoch moved under it for a
    // reason other than its own flip is retried, as above.
    #[test]
    fn flipping_an_emission_arm_after_memoisation_relinks() {
        let _guard = crate::arm_test_guard();
        // The pair's fragment packs through F16, so its
        // module carries the half helpers whose spelling
        // the rounding arm moves.
        let (v, _) = pair();
        let containers = vec![
            ContainerSpec { index: 14, base_sa: 0, size_regs: 16 },
            ContainerSpec { index: 16, base_sa: 16, size_regs: 4 },
        ];
        let to_half = asm::pack(
            Dest::new(Bank::Temp, 0),
            asm::PackFmt::F16,
            Bank::PrimaryAttr,
            0,
            asm::PackFmt::F32,
            [0, 1, 2, 3],
            [true; 4],
            false,
        )
        .expect("pack to half");
        let to_colour = asm::pack(
            Dest::new(Bank::Output, 0),
            asm::PackFmt::U8,
            Bank::Temp,
            0,
            asm::PackFmt::F16,
            [0, 1, 2, 3],
            [true; 4],
            true,
        )
        .expect("pack to colour");
        let f: Arc<[u8]> = Arc::from(gxpwrite::write(
            &ProgramSpec::fragment(vec![to_half, to_colour])
                .with_interpolants(vec![InterpolantSpec::texcoord(0, 4)])
                .with_default_uniform_regs(16)
                .with_containers(containers)
                .with_registers(4, 20, 8),
        ));
        let opts = LinkOptions::default();
        for _ in 0..16 {
            // `portable` and `0` are the same native-f16
            // answer (false) with different helper text, so
            // only the epoch can tell the spellings apart.
            set_arm(F16_ROUND_ARM, "portable");
            let epoch = crate::emission_epoch();
            let before = link_programs_memo_arc(&v, &f, opts.clone()).expect("pair links");
            if crate::emission_epoch() != epoch {
                continue;
            }
            set_arm(F16_ROUND_ARM, "0");
            let reason = memo_miss_reason(&v, &f, &opts);
            let after = link_programs_memo_arc(&v, &f, opts.clone()).expect("pair links");
            let fresh = link_programs_with(&v, &f, opts.clone()).expect("pair links");
            let repeat = link_programs_memo_arc(&v, &f, opts.clone()).expect("pair links");
            if crate::emission_epoch() != epoch + 1 {
                continue;
            }
            assert!(
                reason.as_deref().is_some_and(|r| r.contains("emission epoch")),
                "the miss names the moved epoch: {reason:?}"
            );
            assert!(!Arc::ptr_eq(&before, &after), "an arm flip relinks");
            assert_ne!(before.wgsl, after.wgsl, "the helper spelling moved");
            assert_eq!(after.wgsl, fresh.wgsl, "the memo serves the fresh spelling");
            assert!(Arc::ptr_eq(&after, &repeat), "the new spelling then hits");
            assert_eq!(memo_miss_reason(&v, &f, &opts), None);

            // The destination and dual-source setters move
            // the same epoch, so they relink on the same
            // terms even where this pair's text cannot move.
            let epoch = crate::emission_epoch();
            crate::module::set_dest_color_read(false);
            let dest = link_programs_memo_arc(&v, &f, opts.clone()).expect("pair links");
            crate::module::set_dest_color_read(true);
            if crate::emission_epoch() != epoch + 2 {
                continue;
            }
            assert!(!Arc::ptr_eq(&after, &dest), "a dest-read flip relinks");
            crate::module::set_dual_source_blend(true);
            let dual_on = link_programs_memo_arc(&v, &f, opts.clone()).expect("pair links");
            let epoch = crate::emission_epoch();
            crate::module::set_dual_source_blend(false);
            let dual_off = link_programs_memo_arc(&v, &f, opts.clone()).expect("pair links");
            crate::module::set_dual_source_blend(true);
            if crate::emission_epoch() != epoch + 2 {
                continue;
            }
            assert!(!Arc::ptr_eq(&dual_on, &dual_off), "a dual-source flip relinks");
            set_arm(F16_ROUND_ARM, "1");
            return;
        }
        panic!("no quiet epoch in 16 attempts");
    }
}
