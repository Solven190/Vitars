use super::*;
use crate::container::ProgramKind;
use crate::ir::{
    TexLod,
};

/// Wrap an emitted [`emit_body`] into a complete, self-contained WGSL VERTEX module: the
/// register banks as private scalar arrays, the body as the function statements, the clip
/// position (`o0..o3`) returned as `@builtin(position)`, and `varying_vec4s` interpolant
/// outputs (`o[4..]` grouped four lanes per `@location`). Standalone (pa/sa are zeroed
/// private storage) so the emitted vertex body validates as real WGSL in isolation - the
/// counterpart to [`wrap_module`] for the fragment side. The real pipeline builder binds pa
/// from the vertex attributes and sa from the uniform buffer instead of zeroing them.
pub fn wrap_vertex_module(body: &str, varying_vec4s: u32) -> String {
    let mut m = String::new();
    // A body with 0xE8 memory loads references the draw's memory window; here it is zeroed
    // private storage (like pa/sa), sized minimally - this wrapper only validates syntax and
    // typing, never runs.
    if body.contains("gxp_mem") {
        // A stand-in for the real binding, in the ONE-window shape (header vec4 + 16 bytes)
        // so a body emitted for a program with a window is still a complete module here.
        let _ = writeln!(m, "var<private> gxp_mem: array<vec4<u32>, 2>;");
        let _ = m.write_str(&crate::module::mem_window_helper(&[crate::module::MemWindow {
            buffer_index: 0,
            bytes: 16,
            base_sa: 0,
            base_offset: 0,
            per_draw: false,
        }]));
    }
    for bank in ["r", "pa", "sa", "o", "i"] {
        let _ = writeln!(m, "var<private> {bank}: array<u32, {BANK_REGS}>;");
    }
    let _ = writeln!(m, "var<private> p: array<bool, 4>;");
    // The INDEX register file, for register-INDIRECT operands. Two registers, because the
    // extension row names exactly two indexed banks (INDEXED1 -> i0, INDEXED2 -> i1).
    let _ = writeln!(m, "var<private> idx: array<i32, 2>;");
    let _ = writeln!(m, "var<private> {LOCAL_MEM_NAME}: array<u32, {LOCAL_MEM_WORDS}>;");
    // Output struct: clip position builtin + one vec4 per varying location.
    let _ = writeln!(m, "\nstruct VsOut {{");
    let _ = writeln!(m, "  @builtin(position) position: vec4<f32>,");
    for j in 0..varying_vec4s {
        let _ = writeln!(m, "  @location({j}) v{j}: vec4<f32>,");
    }
    let _ = writeln!(m, "}};");
    let _ = writeln!(m, "\n@vertex\nfn vs_main() -> VsOut {{");
    m.push_str(body);
    let f = |reg: u32| format!("bitcast<f32>(o[{reg}])");
    let _ = writeln!(m, "  var out: VsOut;");
    let _ = writeln!(m, "  out.position = vec4<f32>({}, {}, {}, {});", f(0), f(1), f(2), f(3));
    for j in 0..varying_vec4s {
        let b = 4 + j * 4;
        let _ = writeln!(
            m,
            "  out.v{j} = vec4<f32>({}, {}, {}, {});",
            f(b),
            f(b + 1),
            f(b + 2),
            f(b + 3)
        );
    }
    let _ = writeln!(m, "  return out;\n}}");
    with_derivative_directive(add_half_helpers(m))
}

/// The number of `u32` lanes one bank occupies in a [`wrap_compute_module`] case buffer.
pub const CASE_BANK_LANES: usize = BANK_REGS;

/// Rewrite every texture SAMPLE in `body` into a call on a constant-valued stand-in, returning
/// the rewritten body and the sampler units it replaced (ascending, deduplicated).
///
/// # Why a sample can be replaced by a constant and the check still means something
///
/// A texture unit bound to a texture whose every texel holds the SAME value returns that value
/// for any coordinate, at any mip level, under any filter and any wrap mode. So a constant
/// stand-in is not an approximation of that configuration - it is exactly it, and the reference
/// interpreter can be handed the identical constant through its own fetcher. Every piece of
/// arithmetic the sampled value feeds is then checked, across 230 corpus programs that had no
/// execution case at all because a compute dispatch cannot call `textureSample` (it needs the
/// implicit derivatives only a fragment stage has).
///
/// >>> AND WHAT IT DOES NOT CHECK, WHICH A READER MUST NOT FORGET. The coordinate is DISCARDED,
/// so the UV arithmetic that selected the texel is not verified - only everything downstream of
/// the fetch. A defect that computes the wrong UV is invisible here and needs a rig that varies
/// the texture with position (a real binding in a fragment stage), which this is not.
///
/// The parse is exact rather than heuristic: [`emit_tex`] writes one statement per sample, of
/// the form `let _texN = FUNC(tex, samp, vecK<f32>(...)EXTRA);`, and the coordinate always
/// begins at a `vec2<f32>(` or `vec3<f32>(`. Anything that does not match that shape is left
/// alone and the caller excludes the program rather than emit a module that samples a binding
/// this wrapper never declared.
pub(super) fn substitute_constant_samples(body: &str, kind: ProgramKind) -> (String, Vec<u8>) {
    let mut units: Vec<u8> = Vec::new();
    let mut out = String::with_capacity(body.len());
    for line in body.lines() {
        let rewritten = (|| {
            let eq = line.find("= texture")?;
            let call = &line[eq + 2..];
            let open = call.find('(')?;
            let func = &call[..open];
            if !matches!(
                func,
                "textureSample" | "textureSampleBias" | "textureSampleLevel" | "textureSampleGrad"
            ) {
                return None;
            }
            // The first argument is the texture binding, whose name carries the unit.
            let args = &call[open + 1..];
            let first = args.split(',').next()?.trim();
            let prefix = match kind {
                ProgramKind::Vertex => "vt",
                _ => "t",
            };
            let unit: u8 = first.strip_prefix(prefix)?.parse().ok()?;
            if !units.contains(&unit) {
                units.push(unit);
            }
            // >>> AND THE COORDINATE COMES WITH IT, when the varying stand-in is armed. The
            // constant one discards it, which is precisely the gap: a program that computes the
            // WRONG UV samples a constant texture and gets the right answer.
            if case_tex_varies() {
                let coord = coord_arg(args)?;
                // >>> AND SO DOES THE LOD OPERAND, which a one-mip rig could not otherwise see at
                // all - see `case_texture_value_at`. It is everything after the coordinate: one
                // scalar for a bias or a level, two `vec2` derivatives for a gradient, which a
                // `vec4` constructor takes as they stand.
                // Empty for an implicit sample, which has nothing after the coordinate.
                let (_, end, _) = coord_arg_span(args)?;
                let rest = args[end..].trim();
                let extra = rest.strip_prefix(',').map_or("", |r| r.trim().strip_suffix(");").unwrap_or(r).trim());
                // >>> THE TEXTURE'S OWN LOD BIAS IS NOT PART OF A CASE. A case binds a stand-in
                // with no texture state, so the per-draw `gxp_depth` block it is read from does
                // not exist here: a sample the emitter biased ONLY by it is the program's implicit
                // sample, and one it added to the program's own bias keeps the program's term.
                let tex_bias = texture_bias(unit);
                let (func, extra) = if extra == tex_bias {
                    ("textureSample", "")
                } else {
                    (func, extra.strip_suffix(&format!(" + {tex_bias}")).unwrap_or(extra))
                };
                let mode = match func {
                    "textureSampleBias" => TexLod::Bias,
                    "textureSampleLevel" => TexLod::Level,
                    "textureSampleGrad" => TexLod::Gradient,
                    _ => return Some(format!("{}= gxp_case_tex({unit}u, {coord});", &line[..eq])),
                };
                let lod = if mode == TexLod::Gradient {
                    format!("vec4<f32>({extra})")
                } else {
                    format!("vec4<f32>({extra}, 0.0, 0.0, 0.0)")
                };
                return Some(format!(
                    "{}= gxp_case_texl({unit}u, {coord}, {}u, {lod});",
                    &line[..eq],
                    case_tex_lod_tag(mode)
                ));
            }
            Some(format!("{}= gxp_case_tex({unit}u);", &line[..eq]))
        })();
        out.push_str(rewritten.as_deref().unwrap_or(line));
        out.push('\n');
    }
    units.sort_unstable();
    (out, units)
}

/// The COORDINATE argument of an emitted sample call, as WGSL text: the second comma-separated
/// argument, taken by balanced parentheses so a nested call inside it cannot end it early.
///
/// [`emit_tex`] always writes the coordinate as a `vecK<f32>(...)` constructor, and a sample may
/// carry a bias or level AFTER it - so the argument cannot be found by splitting on commas, and
/// the closing parenthesis cannot be found by searching for the first `)`.
///
/// Normalised to three components, because a 2-coord sample and a 3-coord one must reach the
/// same stand-in: the extra component is an exact literal zero, so it costs the comparison
/// nothing.
pub(super) fn coord_arg(args: &str) -> Option<String> {
    let (start, end, comps) = coord_arg_span(args)?;
    let text = &args[start..end];
    Some(if comps == 3 {
        text.to_string()
    } else {
        format!("vec3<f32>({text}, 0.0)")
    })
}

/// Where the coordinate argument BEGINS and ENDS within `args`, and how many components its
/// constructor names. One statement of the rule, read by [`coord_arg`] (which normalises the
/// text) and by [`rewrite_body_for_render`] (which splices around it and must not disturb a
/// trailing bias, level or gradient argument).
pub(super) fn coord_arg_span(args: &str) -> Option<(usize, usize, u8)> {
    // Past the texture and the sampler, both plain identifiers.
    let mut at = args.find(',')? + 1;
    at += args[at..].find(',')? + 1;
    at += args[at..].len() - args[at..].trim_start().len();
    let rest = &args[at..];
    let comps = if rest.starts_with("vec2<f32>(") {
        2
    } else if rest.starts_with("vec3<f32>(") {
        3
    } else {
        return None;
    };
    // The constructor's own parentheses, balanced, so a nested call inside the coordinate
    // cannot end it early.
    let ctor = &rest["vec2<f32>".len()..];
    let mut depth = 0i32;
    for (i, b) in ctor.as_bytes().iter().enumerate() {
        match b {
            b'(' => depth += 1,
            b')' => {
                depth -= 1;
                if depth == 0 {
                    return Some((at, at + "vec2<f32>".len() + i + 1, comps));
                }
            }
            _ => {}
        }
    }
    None
}

/// >>> DOES THE STAND-IN TEXTURE VARY WITH THE COORDINATE?
///
/// ON by default; `VITARS_GXP_CASE_TEX=const` restores the constant stand-in, which is what
/// every measurement before 2026-09-21c used.
///
/// # Why it is the default, measured rather than argued
/// It strictly covers more - it is the only thing in the rig that can see a program computing
/// the WRONG UV - and it was run BESIDE the constant arm in one session before being made the
/// default, because it changes the value every sample feeds and a stand-in change that moved
/// the divergence count would have to be attributed before it could be trusted. It did not:
/// **const 861 exact / 150 in tolerance / 18 diverged, vary 860 / 151 / 18, with the SAME 18
/// names - none new, none fixed.** 160 of the 1,029 modules sample something, so that is 160
/// programs whose UV arithmetic is now in the comparison and was not before.
///
/// It costs about four times the GPU minute (71 s against 266 s): the coordinate expression is
/// inlined at every sample site, so the modules Tint compiles are bigger.
pub fn case_tex_varies() -> bool {
    crate::link::arm(crate::link::CASE_TEX_ARM) != Some("const")
}

/// The stand-in texture's RGBA at a coordinate, for BOTH sides of the differential.
///
/// # Why this is EXACT on both sides rather than approximately equal
/// Every operation here is either a copy, a comparison against a literal, or a multiply/add of
/// two f32 values - all of which IEEE-754 fixes exactly, so the interpreter and the emitted
/// module compute the same bits without either transcribing the other's numbers. Nothing here
/// is a texture fetch: there is no filtering, no wrap mode and no mip selection to agree about,
/// which is the whole reason a stand-in can be exact where a real binding could not.
///
/// The coordinate is CLAMPED into `[-4, 4]` and scaled by a quarter before it is added to the
/// unit's constant, for the same reason the seeded register file is tame: a coordinate computed
/// from a seeded register can be 1e38 or a denormal, and a stand-in that fed that downstream
/// would report IEEE corner cases as translation defects. The clamp is `min`/`max` against
/// literals, which is exact and leaves a NaN as one of the two literals on both sides.
///
/// Channel 3 keeps the PURE constant for an implicit-LOD sample, so a sample whose coordinate is
/// garbage still carries one channel the comparison can read.
///
/// # The LOD operand, and why it is folded in here
/// Both rigs pin ONE mip, so at a real texture `textureSample`, `textureSampleBias` and
/// `textureSampleLevel` return the same texel and no case could tell which builtin was emitted,
/// or see a level read from the wrong register. So the stand-in answers the question itself:
///
/// ```text
///   ch3 += 0.0625 * mode + tame(lod[0])     mode = 0 implicit, 1 bias, 2 level, 3 gradient
///   ch2 += tame(lod[1])   ch1 += tame(lod[2])   ch0 += tame(lod[3])
/// ```
///
/// where `lod` is the channels of `src2` the mode reads (one for a bias or a level; `ddx.xy`,
/// `ddy.xy` for a gradient) and zero elsewhere. An implicit sample adds exact zeros, so its value
/// is bit-identical to the plain stand-in. Every term is a clamp against literals times a power of
/// two, so a fused multiply-add computes the same bits as the unfused form on either side.
///
/// What this gives up is the SAMPLER's reading of the level - which mip a bias of 0.5 selects.
/// That is the hardware's arithmetic, not the translation's; what the recompiler decides (which
/// builtin, which register, which channel in which slot) is what this checks.
pub fn case_texture_value_at(unit: u8, coord: [f32; 3], lod: crate::interp::TexLodArg) -> [f32; 4] {
    let k = case_texture_value(unit);
    // NOT `clamp`, and this is not a style choice: `f32::clamp` PROPAGATES a NaN while
    // `max().min()` returns a bound - and WGSL's `min(max(...))`, which the emitted helper
    // spells, returns a bound too. Taking clippy's suggestion here would make the reference
    // disagree with the module on exactly the coordinate no comparison can read.
    #[allow(clippy::manual_clamp)]
    let tame = |v: f32| v.max(-4.0).min(4.0) * 0.25;
    let l = lod.args.map(tame);
    let km = k[3] + 0.0625 * case_tex_lod_tag(lod.mode) as f32;
    [
        k[0] + tame(coord[0]) + l[3],
        k[1] + tame(coord[1]) + l[2],
        k[2] + tame(coord[2]) + l[1],
        km + l[0],
    ]
}

/// The stand-in's tag for a LOD mode - the number the WGSL twin receives as `mode`.
pub fn case_tex_lod_tag(mode: TexLod) -> u32 {
    match mode {
        TexLod::Implicit => 0,
        TexLod::Bias => 1,
        TexLod::Level => 2,
        TexLod::Gradient => 3,
    }
}

/// The constant RGBA the stand-in texture at `unit` returns, for BOTH sides of the differential.
///
/// A plain function of the unit so the interpreter's fetcher and the emitted module agree
/// without either transcribing the other's numbers. The values are tame and distinct per unit
/// and per channel, for the same reason the seeded register file is: a divergence should mean
/// a translation defect, not an IEEE corner case.
pub fn case_texture_value(unit: u8) -> [f32; 4] {
    let u = unit as f32;
    [
        0.125 + 0.0625 * u,
        0.375 - 0.03125 * u,
        0.625 + 0.015625 * u,
        0.5 + 0.0078125 * u,
    ]
}

/// Wrap an emitted body into a COMPUTE module that runs the program once over a register file
/// supplied in a storage buffer and writes the resulting register file back out.
///
/// # Why this exists
///
/// [`wrap_module`] and [`wrap_vertex_module`] prove an emitted body COMPILES. They cannot say
/// it COMPUTES THE RIGHT NUMBERS - and every graphics defect this project has chased one title
/// at a time was a wrong number, not a refused module. This wrapper closes that gap: the same
/// body, run on the real GPU through the real browser shader compiler, against the same inputs
/// [`crate::interp`] evaluates on the CPU. Two independent implementations of the same USSE
/// semantics (a string emitter and a numeric evaluator, written separately) disagreeing is a
/// defect in one of them, and it surfaces over the WHOLE corpus in one run rather than when
/// some title happens to draw the affected pair.
///
/// The buffer layout is flat and fixed so the runner needs no per-case metadata:
///
/// * input  `gxp_case_in`  - `pa[0..N]` then `sa[0..N]`, raw 32-bit lane bits.
/// * output `gxp_case_out` - `r[0..N]`, `o[0..N]`, `i[0..N]` then `pa[0..N]`, raw 32-bit bits,
///
/// >>> AND `pa` IS AN OUTPUT BANK, WHICH IS NOT A CURIOSITY. A fragment program's colour does
/// not have to land in `o`: `ColorOutput::NonNativePa` is a real shape and the module builder
/// reads the result out of `pa` for it. While this wrapper wrote only three banks, such a
/// program's ENTIRE effect was invisible - MEASURED as **176 of 1,025 cases whose expectation
/// was an all-zero register file**, 174 of them fragment programs, most of them one to four
/// instructions. They passed, and they checked nothing.
///
/// `pa` starts SEEDED rather than zero, so its baseline is the input rather than zero and the
/// case carries the lanes the program CHANGED. See `execcases::changed_pairs`.
///
/// with `N` = [`CASE_BANK_LANES`]. Lanes are BITS, not floats, because the register file is a
/// union of float and integer views (the bitwise ops read the integer one) and a comparison
/// that went through an `f32` would lose exactly the NaN payloads a pack/unpack bug produces.
///
/// The wrapper declares the pipeline lets a body may reference (`gxp_front_facing`, the depth
/// pair) as plain locals: a compute dispatch has no facing and no fragment depth, so a program
/// that genuinely depends on either is not a case this harness can judge, and the caller
/// excludes it rather than comparing against a substituted value.
pub fn wrap_compute_module(body: &str) -> String {
    wrap_compute_module_for(body, ProgramKind::Fragment, &[]).0
}

/// [`wrap_compute_module`], told the program's KIND - which names its sampler bindings - and the
/// guest-memory WINDOWS its 0xE8 loads read.
///
/// The windows' BYTES are not passed and are not baked in: they travel as DATA in the
/// `gxp_mem` storage binding this declares, uploaded by the runner from the caller's own slice
/// - so they exist in exactly one place and the reference interpreter is handed that same
/// slice rather than a second generator that would have to agree with this one. Baking them in
/// as literals is what this used to do, and it cost a 14-second corpus run 162 seconds in
/// Tint's compile (384 `vec4` assignments for one 6 KB window). The `mem_words` parameter
/// outlived that change by a session, unused, as a warning.
///
/// Returns the module and the sampler units whose samples were replaced by the constant stand-in
/// (see [`substitute_constant_samples`]).
pub fn wrap_compute_module_for(
    body: &str,
    kind: ProgramKind,
    mem_windows: &[crate::module::MemWindow],
) -> (String, Vec<u8>) {
    wrap_compute_module_facing(body, kind, mem_windows, true)
}

/// >>> [`wrap_compute_module_for`] WITH THE FACING FLAG THE CASE DECLARES.
///
/// `GLOBAL[16]` is the per-fragment FACING bit, and both rigs PIN it rather than reading the
/// real `@builtin(front_facing)`: neither side models a rasteriser, so a real facing would put
/// a value in the comparison that the reference cannot compute. Pinned, it is an ordinary case,
/// and 18 corpus programs read it.
///
/// >>> BUT EVERY ONE OF THOSE 18 RAN FRONT-FACING ONLY, so whichever way each program's facing
/// test branches, the other arm was never executed by anything. A SECOND case at `false` runs
/// it - and it is a second case rather than a second draw because the value is a pinned constant
/// on both sides, so there is nothing a draw would add that a constant does not already say.
///
/// What this still does NOT check is that the SHIPPED module wires `@builtin(front_facing)`
/// through correctly, because neither rig reads the builtin at all. That was true before this
/// existed and is unchanged by it.
pub fn wrap_compute_module_facing(
    body: &str,
    kind: ProgramKind,
    mem_windows: &[crate::module::MemWindow],
    facing: bool,
) -> (String, Vec<u8>) {
    let (body, units) = substitute_constant_samples(body, kind);
    let mut m = String::new();
    let n = CASE_BANK_LANES;
    // A program with 0xE8 loads resolves an ADDRESS through the bound windows. The helper is
    // the module builder's own, so the address arithmetic under test is the shipped one.
    // WGSL has ONE global namespace, so a linked pair that loads memory in both stages needs two
    // helpers with two names - and the fragment side's is `gxp_fmem`. The body decides which it
    // calls, so the binding is named after what the body actually references rather than after
    // the program kind: getting that wrong emits a helper nothing calls and leaves the call
    // unresolved, which fails the whole command buffer.
    let mem_binding = if body.contains("gxp_fmem_word") { "gxp_fmem" } else { "gxp_mem" };
    if !mem_windows.is_empty() {
        // >>> BOUND, NOT BAKED. Writing the window's words in as literals put 384 `vec4`
        // assignments at the top of a module for a 6 KB window, and Tint's compile of those took
        // a 14-second corpus run to 162 - with single batches at 42 and 48 seconds. The words
        // are the same either way, so they travel as data.
        let _ = writeln!(
            m,
            "@group(0) @binding(2) var<storage, read> {mem_binding}: array<vec4<u32>>;"
        );
        m.push_str(&crate::module::mem_window_helper_named(mem_windows, mem_binding));
    }
    // The stand-in sampler: one constant per unit, the same values [`case_texture_value`] hands
    // the reference interpreter.
    if !units.is_empty() {
        let varies = case_tex_varies();
        let sig = if varies { "unit: u32, c: vec3<f32>" } else { "unit: u32" };
        // The tame coordinate, computed ONCE and spelled exactly as
        // `case_texture_value_at` computes it - min/max against literals, then a quarter.
        let _ = writeln!(m, "fn gxp_case_tex({sig}) -> vec4<f32> {{");
        if varies {
            let _ = writeln!(
                m,
                "  let t = min(max(c, vec3<f32>(-4.0)), vec3<f32>(4.0)) * 0.25;"
            );
        }
        let _ = writeln!(m, "  switch unit {{");
        for &u in &units {
            let v = case_texture_value(u);
            let body = if varies {
                format!(
                    "vec4<f32>({:?} + t.x, {:?} + t.y, {:?} + t.z, {:?})",
                    v[0], v[1], v[2], v[3]
                )
            } else {
                format!("vec4<f32>({:?}, {:?}, {:?}, {:?})", v[0], v[1], v[2], v[3])
            };
            let _ = writeln!(m, "    case {u}u: {{ return {body}; }}");
        }
        let _ = writeln!(m, "    default: {{ return vec4<f32>(0.0); }}");
        let _ = writeln!(m, "  }}\n}}");
        // The LOD-carrying form, spelled term for term as `case_texture_value_at` adds them.
        if varies {
            let _ = writeln!(
                m,
                "fn gxp_case_texl(unit: u32, c: vec3<f32>, mode: u32, lod: vec4<f32>) -> vec4<f32> {{\n\
                 \x20 let b = gxp_case_tex(unit, c);\n\
                 \x20 let l = min(max(lod, vec4<f32>(-4.0)), vec4<f32>(4.0)) * 0.25;\n\
                 \x20 let km = b.w + 0.0625 * f32(mode);\n\
                 \x20 return vec4<f32>(b.x + l.w, b.y + l.z, b.z + l.y, km + l.x);\n\
                 }}"
            );
        }
    }
    let _ = writeln!(m, "@group(0) @binding(0) var<storage, read> gxp_case_in: array<u32>;");
    let _ = writeln!(
        m,
        "@group(0) @binding(1) var<storage, read_write> gxp_case_out: array<u32>;"
    );
    for bank in ["r", "pa", "sa", "o", "i"] {
        let _ = writeln!(m, "var<private> {bank}: array<u32, {BANK_REGS}>;");
    }
    let _ = writeln!(m, "var<private> p: array<bool, 4>;");
    let _ = writeln!(m, "var<private> idx: array<i32, 2>;");
    let _ = writeln!(m, "var<private> {LOCAL_MEM_NAME}: array<u32, {LOCAL_MEM_WORDS}>;");
    let _ = writeln!(m, "\n@compute @workgroup_size(1)\nfn cs_main() {{");
    let _ = writeln!(
        m,
        "  for (var n: u32 = 0u; n < {n}u; n = n + 1u) {{ pa[n] = gxp_case_in[n]; sa[n] = gxp_case_in[{n}u + n]; }}"
    );
    // The bound window's bytes, then its guest base address into the SA register the driver
    // places it in - the same two steps, in the same order, the shipped module builder emits.
    // The base must land AFTER the seeded register load or the seed would overwrite it.
    for (i, win) in mem_windows.iter().enumerate() {
        let _ = writeln!(m, "  sa[{}] = {mem_binding}[{i}u].x;", win.base_sa);
    }
    // A body emitted for a FRAGMENT program may read either of these. Neither exists in a
    // compute dispatch; they are declared so such a body still COMPILES here (the caller
    // excludes any program whose result depends on one - see the module doc).
    let _ = writeln!(m, "  let gxp_front_facing: bool = {facing};");
    let _ = writeln!(m, "  let gxp_interp_depth: f32 = 0.0;");
    let _ = writeln!(m, "  var gxp_frag_depth: f32 = gxp_interp_depth;");
    m.push_str(&body);
    let _ = writeln!(
        m,
        "  for (var n: u32 = 0u; n < {n}u; n = n + 1u) {{ gxp_case_out[n] = r[n]; gxp_case_out[{n}u + n] = o[n]; gxp_case_out[{}u + n] = i[n]; gxp_case_out[{}u + n] = pa[n]; }}",
        n * 2,
        n * 3
    );
    // Keep the declared-but-unread locals live: WGSL does not warn, but a future emitter change
    // that stops reading them must not silently turn this wrapper into a different program.
    let _ = writeln!(m, "  if (gxp_front_facing && gxp_frag_depth < -1.0e30) {{ gxp_case_out[0] = 1u; }}");
    let _ = writeln!(m, "}}");
    (add_half_helpers(m), units)
}

// =====================================================================================
// >>> THE FRAGMENT-STAGE CASE RIG
//
// Everything above runs an emitted body in a COMPUTE dispatch, which is what lets one
// differential cover a thousand programs cheaply. Three families of instruction cannot be run
// there at all, and they were excluded BY NAME rather than checked - 93 of the corpus's 1,151
// blobs, every one of them shader code that ships:
//
//  * `tex.gather4` (56 blobs). Its whole point is that four NEIGHBOURING TEXELS differ, so no
//    constant-valued or coordinate-valued stand-in can represent it: it needs a real texture.
//  * `dsx`/`dsy` (8 blobs). A screen-space derivative differences a value across the
//    rasteriser's 2x2 quad, which a compute dispatch has not got.
//  * `kill` and `depthf` (29 blobs). Discard and fragment depth are pipeline state.
//
// A RENDER pipeline has all three. This wrapper puts the same emitted body in a fragment
// entry point, drawing one triangle over a 1x1 target so exactly one invocation writes the
// register file back.
//
// >>> WHAT A REAL BINDING CAN AND CANNOT CHECK, because the difference decides the whole design.
//
// A sampler's result is NOT a pure function of the coordinate at the precision this
// differential compares at. Hardware quantises the texture coordinate to a few subtexel bits
// before it selects a texel, and WebGPU's own specification permits an implementation to
// APPROXIMATE the level-of-detail computation. So a rig that fed arbitrary coordinates to a
// filtered, mipped sampler and held the GPU to a CPU model of it would report the device's
// permitted freedom as a translation defect - on a corpus whose coordinates come from a seeded
// register file and therefore land on texel boundaries by chance.
//
// This rig pins the ONE configuration that is exact, and says plainly what that leaves out:
//
//  * NEAREST filtering, CLAMP-TO-EDGE addressing, ONE mip level. The sampled value is then the
//    texel at `floor(uv * size)` with the index clamped - an exact integer selection with no
//    interpolation, no wrap arithmetic and no level to choose.
//  * the coordinate is QUANTISED TO A TEXEL POSITION by [`CASE_UV_FNS`] before it reaches the
//    sampler, on both sides, so the selection is a quarter of a texel away from any boundary
//    the hardware's subtexel rounding could tip. Without it a coordinate that landed on a
//    boundary would flip a texel and the difference would be reported as a defect.
//  * FILTERING, WRAP MODES and MIP SELECTION are consequently NOT checked by this rig, and
//    cannot be by any rig that compares bit patterns. They are also not what this differential
//    is for: they are sampler state the runtime sets, not arithmetic the recompiler emits.
//    What IS checked is everything the recompiler decides - which unit, which coordinate
//    components in which order, the gather's footprint and its bilinear coefficients, and where
//    the four returned channels land.
//
// >>> AND THE UV SENSITIVITY IS COARSER HERE THAN ON THE STAND-IN, which is why the stand-in
// stays. Quantising to one of `CASE_TEX_SIZE` positions per axis means a UV error smaller than
// one texel is invisible, while [`case_texture_value_at`] varies continuously and sees every
// bit. So an ordinary sampling program stays on the compute rig, and only a program that needs
// a fragment stage comes here.
// =====================================================================================

/// The width and height of every stand-in texture the render rig binds, in texels.
///
/// A power of two, so `(i + k) / CASE_TEX_SIZE` and the sampler's own `uv * size` are EXACT
/// float operations and the coordinate the reference quantises to is the coordinate the
/// hardware receives, bit for bit.
pub const CASE_TEX_SIZE: u32 = 64;

/// How many sampler units the rig's texture set covers. The GXM unit numbering is 4 bits.
pub const CASE_TEX_UNITS: usize = 16;

/// One texel of the render rig's stand-in texture set, as its four stored bytes.
///
/// >>> NEIGHBOURING TEXELS MUST DIFFER, which is the one property a gather needs and the one
/// property a stand-in cannot have. An avalanche of `(unit, x, y)` gives it without any
/// structure a program could accidentally satisfy.
///
/// The bytes travel to the runner as a FILE (`casetex.bin`), not as a second generator to keep
/// in step - the same discipline the guest-memory windows follow.
/// `layer` is 0 for the flat 2D texture of a unit and 1..=6 for the six faces of its CUBE, so
/// one avalanche covers both sets and no two of them can collide.
pub fn case_texel(unit: u8, layer: u32, x: u32, y: u32) -> [u8; 4] {
    let mut h: u32 = 2166136261;
    for b in [u32::from(unit), layer, x, y] {
        h = (h ^ b).wrapping_mul(16777619);
        h ^= h >> 13;
    }
    h.to_le_bytes()
}

/// How many layers the texel file carries per unit: the flat texture and the cube's six faces.
pub const CASE_TEX_LAYERS: u32 = 7;

/// Every unit's texels, in the layout the runner uploads: the whole FLAT set first (unit-major,
/// row-major RGBA8), then the whole CUBE set (unit-major, then face 0..5, then row-major).
///
/// Two blocks rather than seven interleaved layers per unit, because the runner uploads them as
/// two different kinds of texture and a contiguous block per kind is one `subarray` each.
pub fn case_tex_bytes() -> Vec<u8> {
    let n = CASE_TEX_SIZE;
    let per = (n * n * 4) as usize;
    let mut out = Vec::with_capacity(CASE_TEX_UNITS * per * CASE_TEX_LAYERS as usize);
    let plane = |unit: usize, layer: u32, out: &mut Vec<u8>| {
        for y in 0..n {
            for x in 0..n {
                out.extend_from_slice(&case_texel(unit as u8, layer, x, y));
            }
        }
    };
    for unit in 0..CASE_TEX_UNITS {
        plane(unit, 0, &mut out);
    }
    // A cube's six faces are contiguous PER UNIT, so the runner uploads one unit's whole cube in
    // a single `writeTexture` of depth 6 rather than six of depth 1.
    for unit in 0..CASE_TEX_UNITS {
        for face in 0..6 {
            plane(unit, face + 1, &mut out);
        }
    }
    out
}

/// The texel index one coordinate component names, and the fraction left over inside it.
///
/// The Rust twin of `gxp_case_ti` in [`CASE_UV_FNS`]; every step is a copy, a comparison
/// against a literal, a multiply by a power of two or a `floor`, all of which IEEE-754 fixes
/// exactly, so the two compute the same bits.
///
/// A NaN is mapped to zero EXPLICITLY rather than left to `min`/`max`, whose result WGSL leaves
/// indeterminate when an operand is NaN - and a coordinate computed from a seeded register is
/// a NaN often enough for that to decide cases.
pub fn case_tex_index_frac(c: f32) -> (u32, f32) {
    let s = if c.is_nan() { 0.0 } else { c };
    #[allow(clippy::manual_clamp)]
    let t = (s.max(-4.0).min(4.0) + 4.0) * 0.125;
    let fi = t * CASE_TEX_SIZE as f32;
    let fl = fi.floor();
    let i = fl.min((CASE_TEX_SIZE - 1) as f32);
    (i as u32, fi - fl)
}

/// The texel at `(x, y)` of `unit` as the sampler delivers it: each stored byte divided by 255.
///
/// The unorm decode is `byte / 255`, correctly rounded, which is what a WebGPU `rgba8unorm`
/// fetch produces and what an f32 division of two exact values produces - the same number, not
/// two numbers within a tolerance.
pub fn case_texel_value(unit: u8, layer: u32, x: u32, y: u32) -> [f32; 4] {
    let t = case_texel(unit, layer, x.min(CASE_TEX_SIZE - 1), y.min(CASE_TEX_SIZE - 1));
    [
        f32::from(t[0]) / 255.0,
        f32::from(t[1]) / 255.0,
        f32::from(t[2]) / 255.0,
        f32::from(t[3]) / 255.0,
    ]
}

/// What a NEAREST sample of the rig's texture returns for a shader coordinate - the reference's
/// side of every `Op::Tex` in a render case.
pub fn case_render_sample(unit: u8, coord: [f32; 4]) -> [f32; 4] {
    let (x, _) = case_tex_index_frac(coord[0]);
    let (y, _) = case_tex_index_frac(coord[1]);
    case_texel_value(unit, 0, x, y)
}

/// What a NEAREST sample of the rig's CUBE texture returns for a shader coordinate.
///
/// >>> A CUBE COORDINATE IS A DIRECTION, and which face it names is the hardware's decision -
/// so the rig does not hand it an arbitrary one. `gxp_case_uv3c` turns the program's three
/// components into a FACE and a texel position, then builds the direction that selects exactly
/// that face and that texel, and this computes the same pair directly. The reference therefore
/// never has to model the major-axis selection or the face's `u = 0.5 * (sc / |ma| + 1)`: the
/// direction it constructs makes both exact, with the major component exactly +-1 and the other
/// two at most `1 - 1/size` - so no tie is possible and the recovered `u` is the one that went
/// in, bit for bit (every value is a small multiple of `1/size`, which f32 holds exactly).
///
/// What this gives up is the face-selection ARITHMETIC itself, which is the hardware's and not
/// this translation's. What it keeps is everything the recompiler decides: that all three
/// components reach the sampler, in order, and that the four channels land where they should.
pub fn case_render_sample_cube(unit: u8, coord: [f32; 4]) -> [f32; 4] {
    let (x, _) = case_tex_index_frac(coord[0]);
    let (y, _) = case_tex_index_frac(coord[1]);
    let (z, _) = case_tex_index_frac(coord[2]);
    case_texel_value(unit, z % 6 + 1, x, y)
}

/// The quantised GATHER coordinate, as the shader's `gxp_case_uv2g` computes it. The footprint
/// below is derived from this same uv rather than from a second reading of the rule.
pub(super) fn case_gather_uv(c: f32) -> f32 {
    let (i, f) = case_tex_index_frac(c);
    (i as f32 + 0.75 + f * 0.5) * (1.0 / CASE_TEX_SIZE as f32)
}

/// What `textureGather` returns for a shader coordinate, and the two bilinear fractions the
/// instruction's coefficients are built from.
///
/// >>> THE FOOTPRINT AND THE FRACTIONS COME FROM ONE QUANTISED uv, and the quantiser
/// deliberately lands it a quarter of a texel from the boundary `floor(uv * size - 0.5)` turns
/// on - the gather's own rounding - while leaving the FRACTION free to move over `[0.25, 0.75]`
/// so the bilinear coefficients still vary with the program's coordinate. A quantiser that
/// pinned the sample to a texel CENTRE (which is right for a nearest sample) would make every
/// coefficient the constant 0.75 and check nothing.
///
/// The returned order is the platform's: the texels at `(x0,y1)`, `(x1,y1)`, `(x1,y0)`,
/// `(x0,y0)`. `emit_tex_gather` states the same order and pairs coefficient `k` with texel
/// `3 - k`; both are read from that one statement of the rule.
pub fn case_render_gather(unit: u8, coord: [f32; 2]) -> ([f32; 4], [f32; 2]) {
    let n = CASE_TEX_SIZE as f32;
    let (ux, uy) = (case_gather_uv(coord[0]), case_gather_uv(coord[1]));
    // The emitted statement is `fract(uv * vec2<f32>(textureDimensions(t, 0u)) - vec2<f32>(0.5))`,
    // and the footprint the sampler takes is the same expression's floor. Spelled in that order
    // here so the two sides round identically.
    let (sx, sy) = (ux * n - 0.5, uy * n - 0.5);
    let (bx, by) = (sx.floor(), sy.floor());
    let (fx, fy) = (sx - bx, sy - by);
    let at = |x: f32, y: f32| {
        #[allow(clippy::manual_clamp)]
        let cl = |v: f32| v.max(0.0).min((CASE_TEX_SIZE - 1) as f32) as u32;
        // Gather reads ONE component, and `emit_tex_gather` asks for component 0.
        case_texel_value(unit, 0, cl(x), cl(y))[0]
    };
    (
        [
            at(bx, by + 1.0),
            at(bx + 1.0, by + 1.0),
            at(bx + 1.0, by),
            at(bx, by),
        ],
        [fx, fy],
    )
}

/// The coordinate quantisers the render rig's modules carry - the WGSL twins of
/// [`case_tex_index_frac`] and `case_gather_uv`. `CASE_TEX_SIZEf` is substituted with the
/// texture size as a float literal, so the constant exists once.
pub const CASE_UV_FNS: &str = "
fn gxp_case_ti(c: f32) -> vec2<f32> {
  let s = select(c, 0.0, c != c);
  let t = (min(max(s, -4.0), 4.0) + 4.0) * 0.125;
  let fi = t * CASE_TEX_SIZEf;
  let fl = floor(fi);
  return vec2<f32>(min(fl, CASE_TEX_SIZEf - 1.0), fi - fl);
}
fn gxp_case_uv2(c: vec2<f32>) -> vec2<f32> {
  let a = gxp_case_ti(c.x);
  let b = gxp_case_ti(c.y);
  return vec2<f32>((a.x + 0.5) * (1.0 / CASE_TEX_SIZEf), (b.x + 0.5) * (1.0 / CASE_TEX_SIZEf));
}
fn gxp_case_uv2g(c: vec2<f32>) -> vec2<f32> {
  let a = gxp_case_ti(c.x);
  let b = gxp_case_ti(c.y);
  return vec2<f32>((a.x + 0.75 + a.y * 0.5) * (1.0 / CASE_TEX_SIZEf),
                   (b.x + 0.75 + b.y * 0.5) * (1.0 / CASE_TEX_SIZEf));
}
fn gxp_case_uv3c(c: vec3<f32>) -> vec3<f32> {
  let a = gxp_case_ti(c.x);
  let b = gxp_case_ti(c.y);
  let f = gxp_case_ti(c.z);
  let sc = 2.0 * ((a.x + 0.5) * (1.0 / CASE_TEX_SIZEf)) - 1.0;
  let tc = 2.0 * ((b.x + 0.5) * (1.0 / CASE_TEX_SIZEf)) - 1.0;
  switch (u32(f.x) % 6u) {
CASE_CUBE_SWITCH  }
}
";

/// One term of a cube face's direction: a signed `1`, `sc` or `tc`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum CubeTerm {
    One,
    Sc,
    Tc,
}

/// >>> THE INVERSE OF THE CUBE MAPPING, STATED ONCE. For each face, the direction whose major
/// axis selects that face and whose face coordinates are exactly `(sc, tc)`.
///
/// The forward rule - which face a direction names, and the `sc`/`tc` it yields - is the
/// hardware's, and is the same in every graphics API:
///
/// ```text
///   +X: sc = -z  tc = -y  ma = x      -X: sc = +z  tc = -y  ma = x
///   +Y: sc = +x  tc = +z  ma = y      -Y: sc = +x  tc = -z  ma = y
///   +Z: sc = +x  tc = -y  ma = z      -Z: sc = -x  tc = -y  ma = z
///   u = 0.5 * (sc / |ma| + 1)         v = 0.5 * (tc / |ma| + 1)
/// ```
///
/// This table is that rule solved for the direction, with `|ma| = 1`. The WGSL helper is
/// GENERATED from it and `the_cube_direction_selects_the_face_and_texel_it_names` checks it
/// against the forward rule written out independently - so there is one statement of the
/// inverse and it is tested, rather than two transcriptions that agree until they do not.
pub(super) const CASE_CUBE_FACES: [[(i8, CubeTerm); 3]; 6] = [
    [(1, CubeTerm::One), (-1, CubeTerm::Tc), (-1, CubeTerm::Sc)],
    [(-1, CubeTerm::One), (-1, CubeTerm::Tc), (1, CubeTerm::Sc)],
    [(1, CubeTerm::Sc), (1, CubeTerm::One), (1, CubeTerm::Tc)],
    [(1, CubeTerm::Sc), (-1, CubeTerm::One), (-1, CubeTerm::Tc)],
    [(1, CubeTerm::Sc), (-1, CubeTerm::Tc), (1, CubeTerm::One)],
    [(-1, CubeTerm::Sc), (-1, CubeTerm::Tc), (-1, CubeTerm::One)],
];

/// The direction that selects `face` at face coordinates `(sc, tc)` - the Rust twin of the
/// generated `gxp_case_uv3c` switch, read from the same table.
pub fn case_cube_direction(face: usize, sc: f32, tc: f32) -> [f32; 3] {
    let mut d = [0.0f32; 3];
    for (k, (sign, term)) in CASE_CUBE_FACES[face % 6].iter().enumerate() {
        let v = match term {
            CubeTerm::One => 1.0,
            CubeTerm::Sc => sc,
            CubeTerm::Tc => tc,
        };
        d[k] = f32::from(*sign) * v;
    }
    d
}

/// The `switch` arms of `gxp_case_uv3c`, generated from [`CASE_CUBE_FACES`].
pub(super) fn case_cube_switch() -> String {
    let mut out = String::new();
    for (f, face) in CASE_CUBE_FACES.iter().enumerate() {
        let terms: Vec<String> = face
            .iter()
            .map(|(sign, term)| {
                let neg = if *sign < 0 { "-" } else { "" };
                match term {
                    CubeTerm::One => format!("{neg}1.0"),
                    CubeTerm::Sc => format!("{neg}sc"),
                    CubeTerm::Tc => format!("{neg}tc"),
                }
            })
            .collect();
        let label = if f == 5 { "default".to_string() } else { format!("case {f}u") };
        let _ = writeln!(out, "    {label}: {{ return vec3<f32>({}); }}", terms.join(", "));
    }
    out
}

/// [`CASE_UV_FNS`] with the texture size substituted in.
pub fn case_uv_fns() -> String {
    CASE_UV_FNS
        .replace("CASE_CUBE_SWITCH", &case_cube_switch())
        .replace("CASE_TEX_SIZEf", &format!("{:?}", CASE_TEX_SIZE as f32))
}

/// What a render case's wrapper had to rewrite, so the caller can require that it rewrote
/// EVERYTHING the program contains rather than trust a textual parse.
///
/// A sample left unrewritten is not a compile error - it is a real `textureSample` on an
/// unquantised coordinate, which would pass through boundary rounding and report the device as
/// wrong. The counts are checked against the instruction stream by the case writer.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct RenderRewrites {
    pub samples: usize,
    pub gathers: usize,
    pub kills: usize,
}

/// Wrap an emitted FRAGMENT body into a RENDER module whose fragment entry runs it once and
/// writes the register file back, with REAL texture bindings.
///
/// See the section comment above for what this rig can and cannot check. The output buffer
/// extends the compute rig's four banks with two words:
///
/// ```text
///   [4N]     1 if the program executed a `kill`, else 0
///   [4N + 1] the fragment depth, as bits
/// ```
///
/// >>> `kill` IS MODELLED, NOT EXECUTED, AND THAT IS THE ONLY HONEST CHOICE. WGSL's `discard`
/// demotes the invocation to a helper, and a helper's stores DO NOT LAND - so a case whose
/// program discards would read its output buffer back untouched and compare as "the GPU
/// computed zero" on every lane. The wrapper rewrites the discard into "record the kill, write
/// the register file, leave the shader", which is the state the hardware's pixel ends with, and
/// the reference's `Op::Kill` arm ends its walk at the same instruction.
///
/// >>> THE DEPTH REMAP IS PINNED TO ITS DEFAULT ARM. `gxp_depth_to_window` in a shipped module
/// chooses between four forward maps from a per-draw uniform the renderer fills; which one is
/// in force is a property of the DRAW, not of the translation, so the rig defines the helper as
/// the default (`range.w >= 2.5`) arm - a clamp - and the reference applies the same clamp.
/// What is under test is the value the program computed, not which map the renderer picked.
///
/// Returns `None` when a sampled unit is not a plain 2D float texture: a cube, a 3D or a raw
/// integer binding needs a texture set and a coordinate quantiser this rig does not have, and
/// emitting the module anyway would bind something else's texture. The caller skips the blob
/// and the skip is counted.
pub fn wrap_render_case_module_for(
    body: &str,
    kind: ProgramKind,
    mem_windows: &[crate::module::MemWindow],
    units: &[TexBinding],
) -> Result<(String, RenderRewrites), &'static str> {
    wrap_render_case_module_facing(body, kind, mem_windows, units, true)
}

/// [`wrap_render_case_module_for`] with the facing flag the case declares - see
/// [`wrap_compute_module_facing`], which makes the same substitution for the same reason.
pub fn wrap_render_case_module_facing(
    body: &str,
    kind: ProgramKind,
    mem_windows: &[crate::module::MemWindow],
    units: &[TexBinding],
    facing: bool,
) -> Result<(String, RenderRewrites), &'static str> {
    wrap_render_case_module_ramped(body, kind, mem_windows, units, facing, false)
}

/// The PA lane the render rig's optional SCREEN RAMP rides on - high enough that no program
/// under test reads it by accident, low enough that a doubled six-bit operand field can name it.
pub const CASE_RAMP_LANE: usize = 100;
/// The ramp's step per pixel in x and y. Powers of two far below the seeded lane's own
/// magnitude, so `x + step` stays in `x`'s binade and is EXACT, and the quad's difference is
/// exactly the step (Sterbenz) whether the device takes a coarse or a fine derivative.
pub const CASE_RAMP_DX: f32 = 1.0 / 1024.0;
pub const CASE_RAMP_DY: f32 = 1.0 / 2048.0;

/// [`wrap_render_case_module_facing`], optionally with the SCREEN RAMP on [`CASE_RAMP_LANE`] -
/// the one input that varies across the quad, so a derivative has something to measure. See
/// `interp::RegFile::ramp` for what the reference does with it. The ramp is zero at the real
/// pixel (`pos = (0.5, 0.5)`), so no value the program reads there changes.
pub fn wrap_render_case_module_ramped(
    body: &str,
    kind: ProgramKind,
    mem_windows: &[crate::module::MemWindow],
    units: &[TexBinding],
    facing: bool,
    ramp: bool,
) -> Result<(String, RenderRewrites), &'static str> {
    // NAME THE KIND. A census that says "an unsupported texture" 35 times tells a reader
    // nothing about what to build next, while naming the dimensionality turns the same census
    // into a ranked work list - the same rule the interpreter's refusals follow.
    if let Some(b) = units.iter().find(|b| b.raw || (b.coords >= 3 && !b.cube)) {
        return Err(if b.raw { "a raw 64-bit integer texture" } else { "a 3D texture" });
    }
    let (body, rewrites) = rewrite_body_for_render(body, kind);
    let n = CASE_BANK_LANES;
    let mut m = String::new();

    let mem_binding = if body.contains("gxp_fmem_word") { "gxp_fmem" } else { "gxp_mem" };
    if !mem_windows.is_empty() {
        let _ = writeln!(
            m,
            "@group(0) @binding(2) var<storage, read> {mem_binding}: array<vec4<u32>>;"
        );
        m.push_str(&crate::module::mem_window_helper_named(mem_windows, mem_binding));
    }
    let _ = writeln!(m, "@group(0) @binding(0) var<storage, read> gxp_case_in: array<u32>;");
    let _ = writeln!(
        m,
        "@group(0) @binding(1) var<storage, read_write> gxp_case_out: array<u32>;"
    );
    // Textures from binding 4 up, leaving 2 to the guest-memory window and 3 to the trace
    // buffer the compute rig uses - one binding numbering across both rigs, so a reader of the
    // runner does not have to hold two.
    for (k, b) in units.iter().enumerate() {
        let (tex, samp) = sampler_names(kind, b.unit);
        // The binding's TYPE is the one the shipped pipeline builder would declare
        // ([`TexBinding::wgsl_type`]), because the body was emitted against it: a cube sampled
        // with three components must be a `texture_cube` or the call does not type-check.
        let _ = writeln!(m, "@group(0) @binding({}) var {tex}: {};", 4 + 2 * k, b.wgsl_type());
        let _ = writeln!(m, "@group(0) @binding({}) var {samp}: sampler;", 5 + 2 * k);
    }
    for bank in ["r", "pa", "sa", "o", "i"] {
        let _ = writeln!(m, "var<private> {bank}: array<u32, {BANK_REGS}>;");
    }
    let _ = writeln!(m, "var<private> p: array<bool, 4>;");
    let _ = writeln!(m, "var<private> idx: array<i32, 2>;");
    let _ = writeln!(m, "var<private> {LOCAL_MEM_NAME}: array<u32, {LOCAL_MEM_WORDS}>;");
    // The two fragment-stage outputs. `gxp_frag_depth` is module scope rather than a local
    // because the emitted body assigns to it by name and the epilogue below must read it.
    let _ = writeln!(m, "var<private> gxp_killed: u32 = 0u;");
    let _ = writeln!(m, "var<private> gxp_frag_depth: f32 = 0.0;");
    if !units.is_empty() {
        m.push_str(&case_uv_fns());
    }
    // See the doc above: the default forward map, so the value under test is the one the
    // program computed.
    m.push_str(
        "fn gxp_depth_to_window(d: f32, interpolated: f32) -> f32 { return clamp(d, 0.0, 1.0); }\n",
    );
    let _ = writeln!(m, "fn gxp_case_store() {{");
    let _ = writeln!(
        m,
        "  for (var n: u32 = 0u; n < {n}u; n = n + 1u) {{ gxp_case_out[n] = r[n]; gxp_case_out[{n}u + n] = o[n]; gxp_case_out[{}u + n] = i[n]; gxp_case_out[{}u + n] = pa[n]; }}",
        n * 2,
        n * 3
    );
    let _ = writeln!(m, "  gxp_case_out[{}u] = gxp_killed;", n * 4);
    let _ = writeln!(m, "  gxp_case_out[{}u] = bitcast<u32>(gxp_frag_depth);", n * 4 + 1);
    let _ = writeln!(m, "}}");
    // ONE triangle over the whole clip square. The target is 1x1, so exactly one invocation is
    // real and the other three lanes of its quad are helpers - whose stores do not land, which
    // is what keeps the single output buffer unraced.
    m.push_str(
        "@vertex fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {\n  \
         var xy = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));\n  \
         return vec4<f32>(xy[vi], 0.0, 1.0);\n}\n",
    );
    if ramp {
        let _ = writeln!(m, "@fragment fn fs_main(@builtin(position) gxp_pos: vec4<f32>) -> @location(0) vec4<f32> {{");
    } else {
        let _ = writeln!(m, "@fragment fn fs_main() -> @location(0) vec4<f32> {{");
    }
    let _ = writeln!(
        m,
        "  for (var n: u32 = 0u; n < {n}u; n = n + 1u) {{ pa[n] = gxp_case_in[n]; sa[n] = gxp_case_in[{n}u + n]; }}"
    );
    if ramp {
        let _ = writeln!(
            m,
            "  pa[{CASE_RAMP_LANE}] = bitcast<u32>(bitcast<f32>(pa[{CASE_RAMP_LANE}]) + (gxp_pos.x - 0.5) * {:?} + (gxp_pos.y - 0.5) * {:?});",
            CASE_RAMP_DX, CASE_RAMP_DY
        );
    }
    for (i, win) in mem_windows.iter().enumerate() {
        let _ = writeln!(m, "  sa[{}] = {mem_binding}[{i}u].x;", win.base_sa);
    }
    // >>> FACING AND INTERPOLATED DEPTH ARE PINNED, exactly as the compute rig pins them, and
    // for the same reason: NEITHER SIDE MODELS THEM. The reference has no facing input and no
    // interpolated depth, so reading the real `@builtin(front_facing)` here would put a value
    // in the comparison that one side cannot compute. A program whose result depends on either
    // is still not a case this harness can judge.
    let _ = writeln!(m, "  let gxp_front_facing: bool = {facing};");
    let _ = writeln!(m, "  let gxp_interp_depth: f32 = 0.0;");
    let _ = writeln!(m, "  gxp_frag_depth = gxp_interp_depth;");
    m.push_str(&body);
    let _ = writeln!(m, "  gxp_case_store();");
    let _ = writeln!(m, "  return vec4<f32>(0.0);");
    let _ = writeln!(m, "}}");
    Ok((add_half_helpers(m), rewrites))
}

/// Quantise every sample coordinate and turn every `discard` into a recorded kill.
///
/// The parse is exact rather than heuristic, like [`substitute_constant_samples`]: `emit_tex`
/// writes one `FUNC(tex, samp, vecK<f32>(...)EXTRA)` per sample and `emit_tex_gather` writes
/// one `let _guvN = vec2<f32>(...);`, and anything not of that shape is left alone and NOT
/// counted, so the caller can refuse the blob rather than ship a module that samples an
/// unquantised coordinate.
pub(super) fn rewrite_body_for_render(body: &str, kind: ProgramKind) -> (String, RenderRewrites) {
    let mut n = RenderRewrites::default();
    let mut out = String::with_capacity(body.len());
    let prefix = match kind {
        ProgramKind::Vertex => "vt",
        _ => "t",
    };
    for line in body.lines() {
        // A gather's coordinate is bound to its own `let` and read twice - once by the gather
        // and once by the coefficients - so quantising it at the binding covers both.
        if line.trim_start().starts_with("let _guv")
            && let Some(eq) = line.find("= vec2<f32>(")
        {
            let (head, tail) = line.split_at(eq + 1);
            let _ = writeln!(out, "{head} gxp_case_uv2g({});", tail.trim().trim_end_matches(';'));
            n.gathers += 1;
            continue;
        }
        if line.trim() == "discard;" {
            out.push_str("  { gxp_killed = 1u; gxp_case_store(); return vec4<f32>(0.0); }\n");
            n.kills += 1;
            continue;
        }
        let rewritten = (|| {
            let eq = line.find("= texture")?;
            let call = &line[eq + 2..];
            let open = call.find('(')?;
            let func = &call[..open];
            if !matches!(
                func,
                "textureSample" | "textureSampleBias" | "textureSampleLevel" | "textureSampleGrad"
            ) {
                return None;
            }
            let args = &call[open + 1..];
            // The binding must be one this rig declared, or the rewrite would wrap a
            // coordinate for a texture nothing bound.
            let tex = args.split(',').next()?.trim();
            let _unit: u8 = tex.strip_prefix(prefix)?.parse().ok()?;
            let samp = args.split(',').nth(1)?.trim();
            let (start, end, comps) = coord_arg_span(args)?;
            // Two components go to the flat texture's quantiser and three to the cube's, which
            // is exactly the split the binding's own type makes - a 3D texture is refused
            // before this runs, so a three-component coordinate here is a cube direction.
            let quant = if comps == 3 { "gxp_case_uv3c" } else { "gxp_case_uv2" };
            let coord = &args[start..end];
            // >>> AN IMPLICIT OR BIASED SAMPLE BECOMES AN EXPLICIT LEVEL-0 ONE, AND NOT BECAUSE
            // >>> IT IS CONVENIENT.
            //
            // `textureSample` and `textureSampleBias` take the quad's derivatives, so WGSL
            // requires them in UNIFORM control flow - and this rig's prologue makes every
            // predicate non-uniform where the shipped module's is not. In the module the
            // product builds, `sa` is a UNIFORM BUFFER, so `if (!p[0])` on an `sa` value is
            // provably uniform and Tint accepts the sample inside it. Here `sa` is a
            // `var<private>` array filled per invocation from a storage buffer, so the same
            // condition is "possibly non-uniform" and Tint refuses the same sample.
            //
            // MEASURED, and the measurement is the whole point: `tintcheck` over all **596
            // shipped modules reports 0 failures**, while three of these cases were refused. So
            // the refusal was the RIG's, and "fixing" the emitter's hoisting would have been a
            // change to the product to satisfy an artefact of its test harness.
            //
            // The rig binds ONE mip level, so level 0 is the only level any of the four sample
            // forms can return - the substitution changes no value. What it gives up is the LOD
            // argument's plumbing, which a single-mip rig could not check either way, and the
            // UNIFORMITY property, which this rig cannot check at all and `tintcheck` over the
            // shipped modules can and does.
            if matches!(func, "textureSample" | "textureSampleBias") {
                return Some(format!(
                    "{}= textureSampleLevel({tex}, {samp}, {quant}({coord}), 0.0);",
                    &line[..eq]
                ));
            }
            let at = eq + 2 + open + 1;
            Some(format!(
                "{}{quant}({}){}",
                &line[..at + start],
                coord,
                &line[at + end..]
            ))
        })();
        match rewritten {
            Some(r) => {
                n.samples += 1;
                out.push_str(&r);
            }
            None => out.push_str(line),
        }
        out.push('\n');
    }
    (out, n)
}

/// The FNV-1a checksum of the whole register file, as a WGSL function and as a Rust one that
/// must agree with it bit for bit.
///
/// >>> WHY A CHECKSUM AND NOT THE REGISTERS THEMSELVES. A trace that carried the file at every
/// instruction would be `instrs * 4 * 512` words - about a megabyte for a 115-instruction
/// program, and a loop of 2,048 stores emitted per instruction, which is a module Tint spends
/// real time on. One word per checkpoint answers the question this instrument is for ("where do
/// the two sides first differ?"), and once the step is known the ordinary differential names
/// the lanes.
///
/// It hashes BIT PATTERNS in a fixed order with integer arithmetic only, so there is nothing
/// for the two implementations to round differently.
///
/// >>> AND IT COVERS THE PREDICATE AND INDEX REGISTERS, WHICH THE FIRST VERSION DID NOT.
/// A state a trace omits is a state whose disagreement the trace cannot see - and it does not
/// merely miss it, it MISLOCATES it. MEASURED on `cw-rr-corpus__frag_8668a340`: the two sides
/// disagreed about `p[0]`, set by the TEST at instruction 1, and the checksum covering only the
/// four register banks agreed at instruction 2 and first differed at 3 - so the trace named the
/// predicated MOVE, which is downstream and innocent. A predicate is one bit and it decides
/// which of two arms runs, so it is the most consequential state in the file per bit.
pub const GXP_TRACE_CK: &str = "
fn gxp_ck() -> u32 {
  var h: u32 = 2166136261u;
  for (var n: u32 = 0u; n < GXP_LANESu; n = n + 1u) {
    h = (h ^ r[n]) * 16777619u;
    h = (h ^ o[n]) * 16777619u;
    h = (h ^ i[n]) * 16777619u;
    h = (h ^ pa[n]) * 16777619u;
  }
  for (var k: u32 = 0u; k < 4u; k = k + 1u) {
    h = (h ^ select(0u, 1u, p[k])) * 16777619u;
  }
  for (var k: u32 = 0u; k < 2u; k = k + 1u) {
    h = (h ^ bitcast<u32>(idx[k])) * 16777619u;
  }
  return h;
}
";

/// The Rust twin of `gxp_ck`. The lane ORDER, the bank order and the trailing predicate and
/// index registers are all part of the agreement.
pub fn trace_checksum(
    r: &[f32],
    o: &[f32],
    i: &[f32],
    pa: &[f32],
    p: &[bool],
    idx: &[i32],
) -> u32 {
    let mut h: u32 = 2166136261;
    let at = |v: &[f32], n: usize| v.get(n).map(|x| x.to_bits()).unwrap_or(0);
    for n in 0..CASE_BANK_LANES {
        for bank in [r, o, i, pa] {
            h = (h ^ at(bank, n)).wrapping_mul(16777619);
        }
    }
    for k in 0..4 {
        h = (h ^ u32::from(p.get(k).copied().unwrap_or(false))).wrapping_mul(16777619);
    }
    for k in 0..2 {
        h = (h ^ idx.get(k).copied().unwrap_or(0) as u32).wrapping_mul(16777619);
    }
    h
}

/// Wrap a MARKED body into a compute module that records a register-file checksum at every
/// top-level instruction boundary, keyed by instruction index.
///
/// # What this is for
/// [`wrap_compute_module_for`] says WHETHER two register files agree at the end. On a
/// 183-instruction program that is not enough to fix anything: the disagreement has to be
/// located first, and reading a hundred instructions by eye is the guess-and-check this
/// project's notes keep recording as the expensive way.
///
/// # Keyed by INDEX, not by a step counter, and last write wins
/// The reference follows branches, so its execution ORDER is not the emitted order and a step
/// counter would put the two traces out of phase at the first taken branch. Indexing by the
/// instruction means both sides record "the state on last arriving at instruction k", which is
/// the same statement on both and needs no agreement about control flow. In a loop both record
/// the final iteration.
///
/// Only DEPTH-1 boundaries carry a marker ([`emit_range`]), so an instruction inside an `if`
/// or a loop body has no checkpoint of its own and the trace narrows to the enclosing top-level
/// region. That is a limit worth knowing, not a defect: it is where a body can be cut.
pub fn wrap_trace_module_for(
    marked_body: &str,
    kind: ProgramKind,
    mem_windows: &[crate::module::MemWindow],
) -> (String, Vec<u8>, Vec<usize>) {
    // The checkpoints, in place of the markers, and the indices they name.
    let mut indices = Vec::new();
    let mut body = String::with_capacity(marked_body.len());
    for line in marked_body.lines() {
        if let Some(rest) = line.strip_prefix(SPLIT_MARKER)
            && let Ok(index) = rest.trim().parse::<usize>()
        {
            indices.push(index);
            let _ = writeln!(body, "  gxp_trace[{index}u] = gxp_ck();");
            continue;
        }
        body.push_str(line);
        body.push('\n');
    }
    // One past the last instruction: the FINAL state, which is what the ordinary differential
    // compares. Without it a program whose only disagreement is in its last instruction traces
    // as identical the whole way.
    let end = indices.iter().copied().max().map(|m| m + 1).unwrap_or(0);
    let _ = writeln!(body, "  gxp_trace[{end}u] = gxp_ck();");
    indices.push(end);

    let (module, units) = wrap_compute_module_for(&body, kind, mem_windows);
    // The buffer and the checksum go in ahead of the entry point, after the directives.
    let decl = format!(
        "@group(0) @binding(3) var<storage, read_write> gxp_trace: array<u32>;\n{}",
        GXP_TRACE_CK.replace("GXP_LANES", &CASE_BANK_LANES.to_string())
    );
    let mut out = module;
    out.insert_str(crate::link::directives_end(&out), &decl);
    (out, units, indices)
}

