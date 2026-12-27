//! Clip-w measurement feed, written from zero for the
//! refounded renderer (`docs/vulkan-restructure.md`,
//! restart 2026-12-27).
//!
//! `shader` spells the correction; this file measures
//! whether a pass needs it. A guest projection can put
//! clip `w` negative in front of the camera, naming
//! every visible point on the half of the homogeneous
//! line Vulkan clips away, so an uncorrected pass is
//! black with every other part of the frame right. The
//! sign convention belongs to the projection a whole
//! pass shares, never to one draw: one draw wholly
//! behind the eye has the same signature as a negative
//! projection, and correcting it alone pulls
//! behind-camera geometry into the picture. So:
//!
//! - one pair is measured by interpreting its vertex
//!   program over its own mesh, sampled with an even
//!   stride, against exactly the inputs the linked
//!   module is given: the SA bank, the container
//!   literals under the driver pointer registers, the
//!   secondary program, the guest-memory windows and
//!   the vertex textures. A measurement fed anything
//!   else measures a different program from the one
//!   the frame runs. Vertices landing inside the
//!   frustum are counted under each sign of `w`, and
//!   the same samples fit `z = a*w + c`, the affine
//!   relation a projection makes exact, which is what
//!   gives the guest window depth `a + c/w` later;
//! - the verdict is taken over the pass. Only draws
//!   whose samples carry a `w` spread testify where
//!   any exist, because a screen-space quad's constant
//!   `w` says nothing about the perspective matrix
//!   and one such quad on the positive side would
//!   otherwise refute a negative world. Correction
//!   needs every testifying vertex on the negative
//!   side: one in front refutes it. The depth fit
//!   comes from the widest `w` spread, the
//!   best-conditioned asking of the same question;
//! - evidence is cached at the lifetime it belongs
//!   to: a pair's measurement by its published key, a
//!   settled verdict by target address and extent
//!   (a title recycles buffers between a front end
//!   and a world of another extent), and a pair that
//!   measured nothing is retried on a power-of-two
//!   backoff rather than interpreted every frame. A
//!   pass settles only once a draw produced evidence;
//! - the feed patches the verdict into each draw's
//!   clip factors and into the clip block words the
//!   shader reads, sign at word 2 and fit at words 4
//!   and 5, only where the scene, the pair and the
//!   viewport all take the correction. The fit
//!   patches into every draw either way. An empty
//!   plan measures and settles nothing.
//!
//! Findings stand as values the caller logs: a pair
//! covering nothing, a degenerate position, memory
//! reads landing in no window, a program that does
//! not interpret. Each names its condition with the
//! values beside it, because a correction this large
//! applying or failing silently is indistinguishable
//! from a faithful projection by looking at the frame.
//! No Vulkan handles live here; guest draws do not
//! record through this yet and the proven renderer
//! stays the Android default until the swap gates
//! pass. The exact-footprint interpretation a
//! destination-copy coalescing reads is not here: it
//! serves the fallback path, not this feed.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use vitars_platform::gpu::{GxpRecompile, SCE_GXM_VIEWPORT_DISABLED, TexelSeam, half_to_f32};
use vitars_shader::interp::{NanSite, RegFile, TexLodArg};

use super::shader::{ClipWMode, patch_clip_w};
use super::transform::ClipTransform;
use super::vertex::read_component;

/// The knob that chooses the correction mode. Named
/// here so the log and the judgement spell one word;
/// [`ClipWMode::from_knob`] judges its value.
pub const MODE_KNOB: &str = "VITARS_GXP_NEGW";

/// The knob that restores measuring an evidenceless
/// pair on every appearance, the identity check's
/// other arm against the retry backoff.
pub const RETRY_KNOB: &str = "VITARS_GXP_CLIP_RETRY_EVERY_FRAME";

/// Judge a [`RETRY_KNOB`] value: only the exact `1`
/// measures every appearance.
pub fn retry_every_frame(value: Option<&str>) -> bool {
    value == Some("1")
}

/// Vertices one pair measurement samples at most.
pub const MAX_SAMPLES: usize = 256;

/// Entries each memo holds before it clears whole.
/// Every entry rebuilds identically from its key, so
/// clearing costs re-measurement, never correctness.
pub const PAIR_CAP: usize = 4096;
pub const TARGET_CAP: usize = 1024;
pub const PLAN_CAP: usize = 1024;

/// The clip block word the sign correction rides.
pub const SIGN_WORD: usize = 2;
/// The clip block words the depth fit rides.
pub const FIT_WORDS: usize = 4;

/// The guest depth encoding `a + c/w`, measured from
/// `z_clip = a*w_clip + c` over a pass's samples.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DepthFit {
    pub a: f32,
    pub c: f32,
}

impl DepthFit {
    /// The encoding assumed where no draw could fit
    /// one: `-1/w`, with no projection in it, so a
    /// frame built on it reads as a fallback rather
    /// than a plausible guess.
    pub const RECIP_W: Self = Self { a: 0.0, c: -1.0 };

    /// The guest window depth at clip `w`.
    pub fn guest_depth(self, w: f32) -> f32 {
        self.a + self.c / w
    }
}

/// What interpreting one pair over its own mesh says
/// about the projection behind it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Stats {
    /// Sampled vertices inside the frustum with clip
    /// `w > 0`, and with `w < 0`.
    pub in_front: usize,
    pub behind: usize,
    pub sampled: usize,
    /// NDC bounding box under `x/|w|`, `y/|w|`:
    /// `[x_lo, x_hi, y_lo, y_hi]`, still at its
    /// extremes where no vertex had a nonzero `w`.
    pub bbox: [f32; 4],
    /// The fitted encoding, where two samples with a
    /// real `w` spread pin the line. A constant-`w`
    /// draw (an overlay, a billboard) fits nothing
    /// and inventing a line through it would put a
    /// wild `c` into the depth encoding.
    pub depth_fit: Option<DepthFit>,
    pub w_spread: f32,
    /// The first sampled vertex, model position in and
    /// clip vector out: separates a wrong position
    /// from a wrong transform by inspection.
    pub first_vertex: Option<([f32; 4], [f32; 4])>,
    /// Guest-memory reads the interpretation made and
    /// how many landed in no bound window and read
    /// zero, with the first address each way and the
    /// windows' bases: a transform read as zeroes
    /// collapses every vertex onto the origin, which
    /// the frame alone cannot tell from a draw never
    /// issued.
    pub mem_reads: u32,
    pub mem_misses: u32,
    pub first_miss: u32,
    pub first_hit: u32,
    pub window_bases: Vec<(u32, u32)>,
    /// The first non-finite value a sampled vertex
    /// produced, where one did.
    pub first_nan: Option<NanFinding>,
}

impl Stats {
    /// Whether this pair carries a projection at all.
    pub fn perspective(&self) -> bool {
        self.depth_fit.is_some()
    }

    /// Whether the pair produced evidence either way.
    pub fn evidence(&self) -> bool {
        self.in_front + self.behind > 0
    }
}

/// Where a sampled vertex first produced a value that
/// is not finite, named for the log.
#[derive(Clone, Debug, PartialEq)]
pub struct NanFinding {
    pub vertex: usize,
    pub index: usize,
    pub op: &'static str,
    pub dest: String,
    pub channel: usize,
    pub value: f32,
    pub sources: Vec<String>,
}

/// What one measurement found, as the caller logs it.
/// The quiet arms repeat freely; the loud ones are
/// named once per pair key, because a finding
/// repeated per frame buries the log under one
/// fact stated again and again.
#[derive(Clone, Debug, PartialEq)]
pub enum Finding {
    /// Measured, and nothing about it is a finding.
    Measured,
    /// Every sampled vertex projects outside the
    /// frustum with a finite box and a `w` spread: a
    /// valid position, off-screen at this sample,
    /// which the hardware culls too.
    OutsideFrustum,
    /// No sampled vertex lands inside under either
    /// sign and the position is degenerate: not a
    /// position, so the draw covers no pixel however
    /// it is shaded. An outside pair named once and
    /// measured again takes this arm too, as spelled
    /// in `measure`.
    Degenerate,
    /// The pair lands somewhere, but part of what it
    /// computes is zeroes no window supplied.
    MemMisses,
    /// The program does not interpret, so the pair
    /// carries no evidence and the pass is decided
    /// by its other draws. The reason stands whole:
    /// "could not be measured" alone leaves a title
    /// dark for a session.
    NotMeasured { why: String },
}

/// One pair measurement: the stats where the program
/// interpreted, and the finding either way.
#[derive(Clone, Debug, PartialEq)]
pub struct Measurement {
    pub stats: Option<Stats>,
    pub finding: Finding,
}

/// The register state a diagnostic dump reads: the
/// SA file after the secondary program filled it,
/// and the first sampled vertex's end state. Only
/// captured where the caller asks, because it is a
/// diagnostic, not evidence.
#[derive(Clone, Debug, PartialEq)]
pub struct Dump {
    pub sa_after_secondary: Vec<f32>,
    pub first_internal: Vec<f32>,
    pub first_temps: Vec<f32>,
}

/// What a measurement is asked for beyond evidence.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ask {
    pub dump: bool,
}

/// One draw as the verdict reads it: its pair where
/// it has one, and whether the pair's fragment
/// lowers to dual source, which the published key
/// folds in. The viewport stands on the pair.
#[derive(Clone, Copy)]
pub struct FeedDraw<'a> {
    pub gxp: Option<&'a GxpRecompile>,
    pub dual_source: bool,
}

/// The verdict one pass takes: whether it corrects,
/// the depth encoding it settled, how many programs
/// were interpreted to reach it (zero on a settled
/// pass, which is the point of the caches), and the
/// vote where the whole pass and its perspective
/// draws disagreed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Decision {
    pub corrected: bool,
    pub depth_fit: DepthFit,
    pub measured: usize,
    pub split: Option<Split>,
}

/// A pass whose whole vote and perspective vote
/// disagree, and which side was believed. The
/// perspective draws decide: a screen-space quad
/// cannot testify about the projection matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Split {
    pub in_front: usize,
    pub behind: usize,
    pub in_front_perspective: usize,
    pub behind_perspective: usize,
    pub perspective_negative: bool,
}

/// One planned draw as the feed patches it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlannedDraw {
    pub pair_key: u64,
    pub viewport_enabled: bool,
    pub block_offset: u64,
}

/// Identity of one pair plus the fixed-function state
/// the published key folds in, for memoising that
/// key. The entry keeps the blob `Arc`s, which is
/// what makes the pointers safe to identify by.
#[derive(Debug, PartialEq, Eq, Hash)]
struct PairIdentity {
    vptr: usize,
    vlen: usize,
    fptr: usize,
    flen: usize,
    pptr: usize,
    plen: usize,
    blend: [u8; 7],
    depth_write: bool,
    depth_func: u32,
    depth_bias: (i32, i32),
    fragment_program_enabled: bool,
    dual_source: bool,
}

/// The published pair key: FNV-1a over both
/// containers, the patched container, the blend
/// equation and the depth state. A published
/// identity, named in diagnostics and selected by
/// knobs, so the byte-at-a-time spelling stands.
fn published_key(gxp: &GxpRecompile, dual_source: bool) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let depth = [
        gxp.depth_write as u8,
        (gxp.depth_func >> 22) as u8 & 0x7,
        gxp.fragment_program_enabled as u8,
        dual_source as u8,
    ];
    for byte in gxp
        .vprog
        .iter()
        .chain(gxp.fprog.iter())
        .chain(gxp.fprog_patched_vprog.iter())
        .chain(gxp.blend_state.iter())
        .chain(depth.iter())
    {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// What interpreting a vertex blob needs that does
/// not depend on the draw: its decoded primary and
/// secondary programs, its container literals and
/// its memory-window layout.
#[derive(Debug)]
struct ProgramPlan {
    primary: vitars_shader::Shader,
    secondary: vitars_shader::Shader,
    literals: Vec<(u32, u32)>,
    windows: Vec<vitars_shader::module::MemWindow>,
}

/// The clip-w feed one renderer instance owns: the
/// mode, the pair measurements and retry backoff,
/// the settled verdicts by target, the published
/// keys, the decoded program plans, and the findings
/// already named. Nothing outside it measures.
#[derive(Debug)]
pub struct ClipFeed {
    mode: ClipWMode,
    retry_every_frame: bool,
    by_key: HashMap<u64, Option<Stats>>,
    retry: HashMap<u64, u32>,
    by_target: HashMap<(u32, u32, u32), (bool, DepthFit)>,
    fit_by_addr: HashMap<u32, DepthFit>,
    pair_keys: HashMap<PairIdentity, (u64, Arc<[u8]>, Arc<[u8]>, Arc<[u8]>)>,
    plans: HashMap<Arc<[u8]>, Result<Arc<ProgramPlan>, String>>,
    outside_seen: HashSet<u64>,
    degenerate_seen: HashSet<u64>,
}

impl Default for ClipFeed {
    fn default() -> Self {
        Self::new(ClipWMode::Auto, false)
    }
}

impl ClipFeed {
    pub fn new(mode: ClipWMode, retry_every_frame: bool) -> Self {
        Self {
            mode,
            retry_every_frame,
            by_key: HashMap::new(),
            retry: HashMap::new(),
            by_target: HashMap::new(),
            fit_by_addr: HashMap::new(),
            pair_keys: HashMap::new(),
            plans: HashMap::new(),
            outside_seen: HashSet::new(),
            degenerate_seen: HashSet::new(),
        }
    }

    pub fn mode(&self) -> ClipWMode {
        self.mode
    }

    /// The published key of one pair, memoised by
    /// identity. Two draws sharing a pair but
    /// differing in blend or depth state are
    /// different pipelines and different keys.
    pub fn pair_key(&mut self, gxp: &GxpRecompile, dual_source: bool) -> u64 {
        let identity = PairIdentity {
            vptr: gxp.vprog.as_ptr() as usize,
            vlen: gxp.vprog.len(),
            fptr: gxp.fprog.as_ptr() as usize,
            flen: gxp.fprog.len(),
            pptr: gxp.fprog_patched_vprog.as_ptr() as usize,
            plen: gxp.fprog_patched_vprog.len(),
            blend: gxp.blend_state,
            depth_write: gxp.depth_write,
            depth_func: gxp.depth_func,
            depth_bias: gxp.depth_bias,
            fragment_program_enabled: gxp.fragment_program_enabled,
            dual_source,
        };
        if let Some((key, _, _, _)) = self.pair_keys.get(&identity) {
            return *key;
        }
        if self.pair_keys.len() >= PAIR_CAP {
            self.pair_keys.clear();
        }
        let key = published_key(gxp, dual_source);
        self.pair_keys.insert(
            identity,
            (
                key,
                gxp.vprog.clone(),
                gxp.fprog.clone(),
                gxp.fprog_patched_vprog.clone(),
            ),
        );
        key
    }

    /// The decoded plan for one vertex blob, memoised
    /// by content and compared byte for byte on a
    /// hit: every draw carries its own copy of the
    /// blob, so an address key would miss every draw
    /// and re-decode the program each time.
    fn plan(&mut self, vprog: &Arc<[u8]>) -> Result<Arc<ProgramPlan>, String> {
        if let Some(plan) = self.plans.get(vprog) {
            return plan.clone();
        }
        let built = vitars_shader::recompile_vertex(vprog)
            .map_err(|why| format!("the vertex program does not recompile: {why}"))
            .map(|recompiled| {
                Arc::new(ProgramPlan {
                    secondary: vitars_shader::usse::decode_secondary_shader(&recompiled.program),
                    literals: recompiled.program.literals.clone(),
                    windows: vitars_shader::mem_windows_for_vertex_blob(vprog),
                    primary: recompiled.shader,
                })
            });
        if self.plans.len() >= PLAN_CAP {
            self.plans.clear();
        }
        self.plans.insert(vprog.clone(), built.clone());
        built
    }

    /// Measure one pair over its own mesh. The
    /// finding is classified here, once per key for
    /// the loud arms, so the caller logs values and
    /// never re-derives which arm a measurement took.
    pub fn measure(
        &mut self,
        gxp: &GxpRecompile,
        key: u64,
        ask: Ask,
    ) -> (Measurement, Option<Dump>) {
        let (stats, dump) = match self.interpret(gxp, ask) {
            Ok(pair) => pair,
            Err(why) => {
                return (
                    Measurement {
                        stats: None,
                        finding: Finding::NotMeasured { why },
                    },
                    None,
                );
            }
        };
        let degenerate = stats.w_spread == 0.0 || !stats.bbox.iter().all(|value| value.is_finite());
        let covering_nothing = stats.sampled >= 16 && !stats.evidence();
        // The arms in order, each loud one named once
        // per key: outside first where the position
        // is a position, then degenerate, then the
        // quieter memory finding on a pair that does
        // land somewhere. An outside pair measured
        // again reaches the degenerate arm, as
        // spelled: its stats were never cached, so
        // the second naming is the louder one.
        let finding = if covering_nothing && !degenerate && self.outside_seen.insert(key) {
            Finding::OutsideFrustum
        } else if covering_nothing && self.degenerate_seen.insert(key) {
            Finding::Degenerate
        } else if stats.mem_misses > 0 {
            Finding::MemMisses
        } else {
            Finding::Measured
        };
        (
            Measurement {
                stats: Some(stats),
                finding,
            },
            dump,
        )
    }

    /// Interpret the pair's vertex program over the
    /// sampled vertices and gather the stats. The
    /// register file starts exactly as the linked
    /// module starts it, in its order: SA bank,
    /// container literals, driver pointer registers,
    /// then the secondary program over all three.
    fn interpret(&mut self, gxp: &GxpRecompile, ask: Ask) -> Result<(Stats, Option<Dump>), String> {
        let plan = self.plan(&gxp.vprog)?;
        let mut base = RegFile::with_lanes(512);
        for (lane, word) in gxp.vert_sa.chunks_exact(4).enumerate() {
            if let Some(slot) = base.sa.get_mut(lane) {
                *slot = f32::from_le_bytes([word[0], word[1], word[2], word[3]]);
            }
        }
        // Literals before pointers: a literal naming
        // the same register as a buffer pointer loses
        // to the pointer, as it does in the module.
        for &(reg, value) in &plan.literals {
            if let Some(slot) = base.sa.get_mut(reg as usize) {
                *slot = f32::from_bits(value);
            }
        }
        for (window, (addr, _)) in plan.windows.iter().zip(&gxp.mem_windows) {
            if let Some(slot) = base.sa.get_mut(window.base_sa as usize) {
                *slot = f32::from_bits(*addr);
            }
        }
        // A program with memory loads and no window
        // bytes is not interpretable: reading zeroes
        // it was never given would fabricate the very
        // position this measurement exists to learn.
        if plan.windows.len() != gxp.mem_windows.len() {
            return Err(format!(
                "the program declares {} guest-memory window(s) and the draw carries {}",
                plan.windows.len(),
                gxp.mem_windows.len()
            ));
        }
        let mem = MemReads::default();
        let read_mem = |addr: u32| mem.read(&plan.windows, &gxp.mem_windows, addr);
        let fetch_mem: Option<vitars_shader::interp::MemFetch<'_>> =
            (!plan.windows.is_empty()).then_some(&read_mem);
        // The secondary overwrites SA registers the
        // primary reads, and loads through pointers
        // already in place, so it runs after them and
        // with the memory reader. It samples nothing:
        // it runs before any varying exists.
        let no_tex = |_unit: u8, _coord: [f32; 4], _lod: TexLodArg| -> Option<[f32; 4]> { None };
        vitars_shader::interp::run_watching_for_nan_with_env(
            &plan.secondary,
            &mut base,
            &no_tex,
            fetch_mem,
        )
        .map_err(|why| format!("its SECONDARY program does not interpret: {why}"))?;
        let mut dump = ask.dump.then(|| Dump {
            sa_after_secondary: base.sa.iter().take(80).copied().collect(),
            first_internal: Vec::new(),
            first_temps: Vec::new(),
        });

        let stride = gxp.vertex_stride.max(1) as usize;
        let vertices = gxp.vertices.len() / stride;
        if vertices == 0 {
            return Err(format!(
                "the draw carries no vertices ({} stream bytes at stride {stride})",
                gxp.vertices.len()
            ));
        }
        // An even stride through the mesh, not a
        // prefix: vertex 0 of a world mesh is
        // routinely behind the camera, so a prefix
        // answers a different question.
        let step = (vertices / MAX_SAMPLES).max(1);
        let fetch =
            |unit: u8, coord: [f32; 4], _lod: TexLodArg| fetch_vertex_texel(gxp, unit, coord);
        let claimed = claimed_lanes(gxp, base.pa.len());
        let mut gather = Gather::default();
        let mut regs = base.clone();
        for (count, vertex) in (0..vertices).step_by(step).enumerate() {
            if count > 0 {
                reset_regs(&mut regs, &base);
            }
            feed_attributes(gxp, stride, &claimed, &mut regs, vertex);
            // Before the run: the primary uses the PA
            // bank as scratch, so the attribute read
            // back afterwards is whatever it left there.
            let first_in = first_attribute(gxp, &regs);
            let site = vitars_shader::interp::run_watching_for_nan_with_env(
                &plan.primary,
                &mut regs,
                &fetch,
                fetch_mem,
            )
            .map_err(|why| why.to_string())?;
            if count == 0
                && let Some(dump) = &mut dump
            {
                dump.first_internal = regs.i.iter().take(12).copied().collect();
                dump.first_temps = regs.r.iter().take(8).copied().collect();
            }
            gather.visit(vertex, first_in, &regs, site.as_ref());
        }
        Ok((gather.finish(mem, &plan.windows, &gxp.mem_windows), dump))
    }

    /// Whether one pair takes the pass correction: a
    /// measured pair with a projection, or one
    /// entirely behind the eye, does; an unmeasured
    /// pair follows the pass.
    pub fn pair_takes(&self, key: u64) -> bool {
        match self.by_key.get(&key) {
            Some(Some(stats)) => stats.perspective() || stats.in_front == 0,
            _ => true,
        }
    }

    /// Decide one pass's verdict and depth fit.
    /// `target` is the colour surface's address and
    /// extent, where the pass has one.
    pub fn decide(&mut self, target: Option<(u32, u32, u32)>, draws: &[FeedDraw<'_>]) -> Decision {
        let unmeasured = |corrected| Decision {
            corrected,
            depth_fit: DepthFit::RECIP_W,
            measured: 0,
            split: None,
        };
        match self.mode {
            ClipWMode::Off => return unmeasured(false),
            ClipWMode::Force => return unmeasured(true),
            ClipWMode::Auto | ClipWMode::Negate => {}
        }
        let target = target.unwrap_or((0, 0, 0));
        if let Some(&(corrected, depth_fit)) = self.by_target.get(&target) {
            return Decision {
                corrected,
                depth_fit,
                measured: 0,
                split: None,
            };
        }
        let mut vote = Vote::default();
        for draw in draws {
            let Some(gxp) = draw.gxp else { continue };
            // A viewport-disabled draw writes window
            // pixels, not a clip position: it carries
            // no projection to vote on.
            if gxp.viewport_enable == SCE_GXM_VIEWPORT_DISABLED {
                continue;
            }
            let key = self.pair_key(gxp, draw.dual_source);
            let stats = match self.by_key.get(&key) {
                Some(stats) => stats.clone(),
                None => {
                    if self.retry.len() >= PAIR_CAP {
                        self.retry.clear();
                    }
                    let seen = self.retry.entry(key).or_insert(0);
                    *seen = seen.saturating_add(1);
                    // Appearances 1, 2, 4, 8... measure;
                    // the rest contribute zero, which is
                    // what an empty measurement
                    // contributes anyway, without paying
                    // the interpretation every frame.
                    if !seen.is_power_of_two() && !self.retry_every_frame {
                        continue;
                    }
                    vote.measured += 1;
                    let (measurement, _) = self.measure(gxp, key, Ask::default());
                    let stats = measurement.stats;
                    // Only remember an answer the
                    // measurement supports: a draw
                    // entirely off screen decides
                    // nothing, and a later draw of the
                    // pair may see the geometry that
                    // settles it.
                    let empty = stats.as_ref().is_some_and(|stats| !stats.evidence());
                    if !empty {
                        if self.by_key.len() >= PAIR_CAP {
                            self.by_key.clear();
                        }
                        self.by_key.insert(key, stats.clone());
                    }
                    stats
                }
            };
            if let Some(stats) = stats {
                vote.count(&stats);
            }
        }
        let evidence = vote.evidence();
        let decision = vote.decide();
        // Settle on the first pass that produced any
        // evidence. Waiting for a perspective draw
        // instead leaves a pass whose fit comes from
        // a draw covering nothing re-deciding, and
        // re-interpreting, every frame.
        if evidence {
            if self.by_target.len() >= TARGET_CAP {
                self.by_target.clear();
            }
            self.by_target
                .insert(target, (decision.corrected, decision.depth_fit));
            self.fit_by_addr.insert(target.0, decision.depth_fit);
        }
        decision
    }

    /// The measured encoding of the pass that
    /// renders into `addr`, for a later pass that
    /// samples its depth. Keyed by address rather
    /// than taken from the current decision, because
    /// the pass being recorded is not necessarily
    /// the pass that wrote the surface.
    pub fn depth_fit_for(&self, addr: u32) -> DepthFit {
        self.fit_by_addr
            .get(&addr)
            .copied()
            .unwrap_or(DepthFit::RECIP_W)
    }

    /// Whether one draw takes the correction under
    /// a decision: the scene, its pair and its
    /// viewport must all take it.
    pub fn draw_takes(&self, decision: &Decision, pair_key: u64, viewport_enabled: bool) -> bool {
        decision.corrected && self.pair_takes(pair_key) && viewport_enabled
    }

    /// Patch the verdict into one draw's clip
    /// factors, with the depth fit beside them. A
    /// changed sign rebinds exactly at the clip
    /// entry; an unchanged one records nothing.
    pub fn feed(
        &self,
        decision: &Decision,
        pair_key: u64,
        viewport_enabled: bool,
        clip: ClipTransform,
    ) -> (ClipTransform, DepthFit) {
        let corrected = self.draw_takes(decision, pair_key, viewport_enabled);
        (patch_clip_w(clip, self.mode, corrected), decision.depth_fit)
    }

    /// Patch the verdict into every planned draw's
    /// clip block in the arena: the sign word and
    /// the fit words, nothing beside them. Draws
    /// sharing one block share its pair and viewport
    /// by the block's key, so the repeated patch
    /// spells the same words. An empty plan measures
    /// and settles nothing, and answers `None`.
    pub fn patch_plan(
        &mut self,
        target: Option<(u32, u32, u32)>,
        draws: &[FeedDraw<'_>],
        planned: &[PlannedDraw],
        arena: &mut [u8],
    ) -> Option<Decision> {
        if planned.is_empty() {
            return None;
        }
        let decision = self.decide(target, draws);
        for draw in planned {
            let corrected = self.draw_takes(&decision, draw.pair_key, draw.viewport_enabled);
            let sign = self.mode.sign_word(corrected);
            let base = draw.block_offset as usize;
            let word = |arena: &mut [u8], at: usize, value: f32| {
                arena[at..at + 4].copy_from_slice(&value.to_le_bytes());
            };
            word(arena, base + SIGN_WORD * 4, sign);
            word(arena, base + FIT_WORDS * 4, decision.depth_fit.a);
            word(arena, base + (FIT_WORDS + 1) * 4, decision.depth_fit.c);
        }
        Some(decision)
    }
}

/// The pass vote as it accumulates: both counts
/// whole and over perspective draws alone, and the
/// widest-spread fit.
#[derive(Default)]
struct Vote {
    in_front: usize,
    behind: usize,
    in_front_perspective: usize,
    behind_perspective: usize,
    fit: Option<DepthFit>,
    best_spread: f32,
    measured: usize,
}

impl Vote {
    fn count(&mut self, stats: &Stats) {
        self.in_front += stats.in_front;
        self.behind += stats.behind;
        if let Some(fit) = stats.depth_fit {
            self.in_front_perspective += stats.in_front;
            self.behind_perspective += stats.behind;
            // Not averaged: the relation is exact for
            // every draw sharing the projection, so a
            // wider spread is simply better
            // conditioned, and an average would let a
            // near-degenerate draw drag the answer.
            if stats.w_spread > self.best_spread {
                self.best_spread = stats.w_spread;
                self.fit = Some(fit);
            }
        }
    }

    fn evidence(&self) -> bool {
        self.in_front + self.behind > 0
    }

    fn decide(self) -> Decision {
        // A negative projection leaves nothing on
        // the positive side; requiring that, rather
        // than a majority, keeps behind-camera draws
        // from turning an ordinary pass.
        let whole = self.behind > 0 && self.in_front == 0;
        let perspective = self.behind_perspective > 0 && self.in_front_perspective == 0;
        let has_perspective = self.in_front_perspective + self.behind_perspective > 0;
        let corrected = if has_perspective { perspective } else { whole };
        let split = (whole != perspective && has_perspective && self.evidence()).then_some(Split {
            in_front: self.in_front,
            behind: self.behind,
            in_front_perspective: self.in_front_perspective,
            behind_perspective: self.behind_perspective,
            perspective_negative: perspective,
        });
        Decision {
            corrected,
            depth_fit: self.fit.unwrap_or(DepthFit::RECIP_W),
            measured: self.measured,
            split,
        }
    }
}

/// Guest-memory reads through the bound windows,
/// counted. An address inside no window reads zero,
/// in the shader and here alike, and the count is
/// what separates a wrong base from geometry
/// somewhere else.
struct MemReads {
    reads: std::cell::Cell<u32>,
    misses: std::cell::Cell<u32>,
    first_miss: std::cell::Cell<u32>,
    first_hit: std::cell::Cell<u32>,
}

impl Default for MemReads {
    fn default() -> Self {
        Self {
            reads: std::cell::Cell::new(0),
            misses: std::cell::Cell::new(0),
            first_miss: std::cell::Cell::new(u32::MAX),
            first_hit: std::cell::Cell::new(u32::MAX),
        }
    }
}

impl MemReads {
    fn read(
        &self,
        windows: &[vitars_shader::module::MemWindow],
        bound: &[(u32, Arc<[u8]>)],
        addr: u32,
    ) -> u32 {
        self.reads.set(self.reads.get() + 1);
        // Resolved by address as the emitted helper
        // resolves it: first window containing the
        // address wins, whole words only.
        for (window, (base, bytes)) in windows.iter().zip(bound) {
            let Some(offset) = addr.checked_sub(*base) else {
                continue;
            };
            if offset >= window.bytes {
                continue;
            }
            let at = (offset & !3) as usize;
            if let Some(word) = bytes.get(at..at + 4) {
                if self.first_hit.get() == u32::MAX {
                    self.first_hit.set(addr);
                }
                return u32::from_le_bytes([word[0], word[1], word[2], word[3]]);
            }
        }
        self.misses.set(self.misses.get() + 1);
        if self.first_miss.get() == u32::MAX {
            self.first_miss.set(addr);
        }
        0
    }
}

/// The sampled vertices as they gather: counts,
/// bounding box and the least-squares fit in `f64`,
/// because the fit's `c` is a small difference
/// between two large dot products and `f32` loses
/// most of its digits there.
#[derive(Default)]
struct Gather {
    in_front: usize,
    behind: usize,
    sampled: usize,
    bbox: [f32; 4],
    sum_w: f64,
    sum_z: f64,
    sum_ww: f64,
    sum_wz: f64,
    w_lo: f32,
    w_hi: f32,
    first_vertex: Option<([f32; 4], [f32; 4])>,
    first_nan: Option<NanFinding>,
}

impl Gather {
    fn visit(&mut self, vertex: usize, first_in: [f32; 4], regs: &RegFile, nan: Option<&NanSite>) {
        if self.sampled == 0 {
            self.bbox = [f32::MAX, f32::MIN, f32::MAX, f32::MIN];
            self.w_lo = f32::MAX;
            self.w_hi = f32::MIN;
        }
        if self.first_nan.is_none()
            && let Some(site) = nan
        {
            self.first_nan = Some(NanFinding {
                vertex,
                index: site.index,
                op: site.op,
                dest: site.dest.clone(),
                channel: site.channel,
                value: site.value,
                sources: site.sources.clone(),
            });
        }
        self.sampled += 1;
        let (x, y, z, w) = (regs.o[0], regs.o[1], regs.o[2], regs.o[3]);
        if self.first_vertex.is_none() {
            self.first_vertex = Some((first_in, [x, y, z, w]));
        }
        // Inside the frustum on the side being
        // tested, not the sign alone: a mesh
        // straddling the camera plane has both
        // signs, and a vote on the sign alone clips
        // away exactly the half in view.
        let inside = x.abs() <= w.abs() && y.abs() <= w.abs();
        if w > 0.0 && inside {
            self.in_front += 1;
        } else if w < 0.0 && inside {
            self.behind += 1;
        }
        if w != 0.0 {
            let (nx, ny) = (x / w.abs(), y / w.abs());
            self.bbox = [
                self.bbox[0].min(nx),
                self.bbox[1].max(nx),
                self.bbox[2].min(ny),
                self.bbox[3].max(ny),
            ];
        }
        if w.is_finite() && z.is_finite() {
            let (w, z) = (f64::from(w), f64::from(z));
            self.sum_w += w;
            self.sum_z += z;
            self.sum_ww += w * w;
            self.sum_wz += w * z;
            self.w_lo = self.w_lo.min(w as f32);
            self.w_hi = self.w_hi.max(w as f32);
        }
    }

    fn finish(
        self,
        mem: MemReads,
        windows: &[vitars_shader::module::MemWindow],
        bound: &[(u32, Arc<[u8]>)],
    ) -> Stats {
        let n = self.sampled as f64;
        let denom = n * self.sum_ww - self.sum_w * self.sum_w;
        let depth_fit = (self.sampled >= 2
            && denom.abs() > 1e-9
            && (self.w_hi - self.w_lo).abs() > 1e-3)
            .then(|| {
                let a = (n * self.sum_wz - self.sum_w * self.sum_z) / denom;
                let c = (self.sum_z - a * self.sum_w) / n;
                DepthFit {
                    a: a as f32,
                    c: c as f32,
                }
            });
        Stats {
            in_front: self.in_front,
            behind: self.behind,
            sampled: self.sampled,
            bbox: self.bbox,
            depth_fit,
            w_spread: if self.w_hi > self.w_lo {
                self.w_hi - self.w_lo
            } else {
                0.0
            },
            first_vertex: self.first_vertex,
            mem_reads: mem.reads.get(),
            mem_misses: mem.misses.get(),
            first_miss: mem.first_miss.get(),
            first_hit: mem.first_hit.get(),
            window_bases: windows
                .iter()
                .zip(bound)
                .map(|(window, (addr, _))| (*addr, window.bytes))
                .collect(),
            first_nan: self.first_nan,
        }
    }
}

/// Which PA lanes an attribute actually supplies.
fn claimed_lanes(gxp: &GxpRecompile, lanes: usize) -> Vec<bool> {
    let mut claimed = vec![false; lanes];
    for attribute in gxp.attributes.iter() {
        for component in 0..attribute.components as usize {
            if let Some(slot) = claimed.get_mut(attribute.reg_index as usize + component) {
                *slot = true;
            }
        }
    }
    claimed
}

/// Feed one vertex's attributes into the PA bank,
/// all four lanes of each register: the linked
/// module reads `in.aN.xyzw` and the fetch fills the
/// components a narrower format does not supply
/// with `(0, 0, 0, 1)`. Zero-filling instead reads
/// `w = 0` where the GPU reads 1 and drops the
/// projection's translation term, measuring a
/// different clip `w` than the frame runs. A lane
/// another attribute owns is never overwritten.
fn feed_attributes(
    gxp: &GxpRecompile,
    stride: usize,
    claimed: &[bool],
    regs: &mut RegFile,
    vertex: usize,
) {
    for attribute in gxp.attributes.iter() {
        let base = vertex * stride + attribute.offset as usize;
        for component in 0..4usize {
            let lane = attribute.reg_index as usize + component;
            if lane >= regs.pa.len() {
                continue;
            }
            if component < attribute.components as usize {
                regs.pa[lane] =
                    read_component(&gxp.vertices, base, attribute.gxm_format, component);
            } else if !claimed[lane] {
                regs.pa[lane] = if component == 3 { 1.0 } else { 0.0 };
            }
        }
    }
}

fn first_attribute(gxp: &GxpRecompile, regs: &RegFile) -> [f32; 4] {
    gxp.attributes.first().map_or([0.0; 4], |attribute| {
        let base = attribute.reg_index as usize;
        std::array::from_fn(|component| regs.pa.get(base + component).copied().unwrap_or(0.0))
    })
}

/// One vertex texture texel as the measurement reads
/// it: nearest, wrapped, level 0 whatever the LOD
/// operand says, through the seam the texture was
/// decoded onto. This is where the geometry lands,
/// and a filter would change nothing about that
/// while costing four reads a sample.
fn fetch_vertex_texel(gxp: &GxpRecompile, unit: u8, coord: [f32; 4]) -> Option<[f32; 4]> {
    let texture = &gxp.vertex_textures.iter().find(|tex| tex.unit == unit)?.tex;
    let (width, height) = (texture.width.max(1), texture.height.max(1));
    let wrap = |value: f32, extent: u32| {
        let extent = extent as f32;
        (value * extent).floor().rem_euclid(extent) as u32
    };
    let (x, y) = (wrap(coord[0], width), wrap(coord[1], height));
    let bytes = texture.texel.bytes_per_texel();
    let at = (y * width + x) as usize * bytes;
    let texel = texture.rgba.get(at..at + bytes)?;
    Some(match texture.texel {
        TexelSeam::Rgba8 => [
            f32::from(texel[0]) / 255.0,
            f32::from(texel[1]) / 255.0,
            f32::from(texel[2]) / 255.0,
            f32::from(texel[3]) / 255.0,
        ],
        TexelSeam::Rgba16Float => {
            let half = |lane: usize| {
                half_to_f32(u16::from_le_bytes([texel[lane * 2], texel[lane * 2 + 1]]))
            };
            [half(0), half(1), half(2), half(3)]
        }
        TexelSeam::Rg32Float => {
            let word = |at: usize| {
                f32::from_le_bytes([texel[at], texel[at + 1], texel[at + 2], texel[at + 3]])
            };
            [word(0), word(4), 0.0, 1.0]
        }
    })
}

/// `*dst = src.clone()` without allocating: every
/// sampled vertex starts from the same register
/// file, and five fresh banks a vertex were a third
/// of the interpretation. Exhaustive on purpose: a
/// field added to the register file fails to compile
/// here rather than leaking one vertex's value into
/// the next.
fn reset_regs(dst: &mut RegFile, src: &RegFile) {
    let RegFile {
        r,
        pa,
        sa,
        o,
        i,
        p,
        idx,
        killed,
        facing,
        frag_depth,
        ramp,
        tile_pixel,
        stores,
    } = src;
    dst.r.clone_from(r);
    dst.pa.clone_from(pa);
    dst.sa.clone_from(sa);
    dst.o.clone_from(o);
    dst.i.clone_from(i);
    dst.p = *p;
    dst.idx = *idx;
    dst.killed = *killed;
    dst.facing = *facing;
    dst.frag_depth = *frag_depth;
    dst.ramp = *ramp;
    dst.tile_pixel = *tile_pixel;
    dst.stores.clone_from(stores);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stats(in_front: usize, behind: usize, fit: Option<DepthFit>, spread: f32) -> Stats {
        Stats {
            in_front,
            behind,
            sampled: in_front + behind,
            depth_fit: fit,
            w_spread: spread,
            ..Stats::default()
        }
    }

    #[test]
    fn the_retry_knob_judges_only_the_exact_one() {
        assert!(retry_every_frame(Some("1")));
        assert!(!retry_every_frame(Some("0")));
        assert!(!retry_every_frame(Some("true")));
        assert!(!retry_every_frame(None));
    }

    #[test]
    fn the_vote_believes_perspective_draws_over_quads() {
        // The golf shape: perspective draws wholly
        // behind, screen-space quads in front. The
        // quads cannot refute the projection.
        let mut vote = Vote::default();
        vote.count(&stats(0, 2058, Some(DepthFit { a: 0.5, c: -1.0 }), 40.0));
        vote.count(&stats(4, 0, None, 0.0));
        let decision = vote.decide();
        assert!(decision.corrected);
        assert_eq!(decision.depth_fit, DepthFit { a: 0.5, c: -1.0 });
        let split = decision.split.expect("split");
        assert!(split.perspective_negative);
        assert_eq!(
            (split.in_front, split.behind),
            (4, 2058),
            "whole vote named beside the perspective one"
        );
        // One perspective vertex in front refutes.
        let mut vote = Vote::default();
        vote.count(&stats(1, 99, Some(DepthFit::RECIP_W), 2.0));
        assert!(!vote.decide().corrected);
        // No perspective draw: the whole pass votes.
        let mut vote = Vote::default();
        vote.count(&stats(0, 4, None, 0.0));
        let decision = vote.decide();
        assert!(decision.corrected);
        assert_eq!(decision.depth_fit, DepthFit::RECIP_W);
        assert!(decision.split.is_none());
        // No evidence at all corrects nothing.
        assert!(!Vote::default().decide().corrected);
    }

    #[test]
    fn the_fit_comes_from_the_widest_spread_not_the_last() {
        let mut vote = Vote::default();
        vote.count(&stats(3, 0, Some(DepthFit { a: 1.0, c: 2.0 }), 10.0));
        vote.count(&stats(3, 0, Some(DepthFit { a: 3.0, c: 4.0 }), 10.0));
        vote.count(&stats(3, 0, Some(DepthFit { a: 5.0, c: 6.0 }), 9.0));
        assert_eq!(vote.decide().depth_fit, DepthFit { a: 1.0, c: 2.0 });
    }

    #[test]
    fn pair_takes_follows_the_measured_shape() {
        let mut feed = ClipFeed::default();
        feed.by_key.insert(1, Some(stats(3, 0, None, 0.0)));
        feed.by_key
            .insert(2, Some(stats(3, 0, Some(DepthFit::RECIP_W), 1.0)));
        feed.by_key.insert(3, Some(stats(0, 3, None, 0.0)));
        feed.by_key.insert(4, None);
        assert!(!feed.pair_takes(1), "measured in front, no projection");
        assert!(feed.pair_takes(2), "measured with a projection");
        assert!(feed.pair_takes(3), "entirely behind the eye");
        assert!(feed.pair_takes(4), "unmeasured follows the pass");
        assert!(feed.pair_takes(5), "never seen follows the pass");
    }

    #[test]
    fn off_and_force_decide_without_measuring() {
        for (mode, corrected) in [(ClipWMode::Off, false), (ClipWMode::Force, true)] {
            let mut feed = ClipFeed::new(mode, false);
            let decision = feed.decide(Some((0x1000, 8, 4)), &[]);
            assert_eq!(decision.corrected, corrected);
            assert_eq!(decision.depth_fit, DepthFit::RECIP_W);
            assert_eq!(decision.measured, 0);
            assert!(feed.by_target.is_empty(), "nothing settles unmeasured");
        }
    }

    /// Speed shape, run explicitly. Synthetic: the
    /// vote over spelled stats on this host only.
    /// The interpretation bench stands in the
    /// dual-run shapes, over a real pair.
    #[test]
    #[ignore = "bench: run with --ignored"]
    fn bench_vote_synthetic() {
        let rounds = 100_000;
        let start = std::time::Instant::now();
        for round in 0..rounds {
            let mut vote = Vote::default();
            for draw in 0..64 {
                vote.count(&stats(
                    (draw + round) % 3,
                    (draw + round) % 5,
                    Some(DepthFit {
                        a: 0.5 + (round % 7) as f32,
                        c: -1.0,
                    }),
                    (draw + round % 11) as f32,
                ));
            }
            std::hint::black_box(vote.decide());
        }
        eprintln!("clip vote (synthetic): x{rounds} {:?}", start.elapsed());
    }
}

#[cfg(test)]
#[path = "clip_dual_run_test.rs"]
mod dual_run_test;
