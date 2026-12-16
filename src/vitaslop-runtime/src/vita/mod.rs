//! Vita host-call implementations, grouped by module (one file per Sce* module,
//! mirroring the vita-headers layout). Each module holds the handler bodies; the
//! single [`dispatch`] match below routes a function NID straight to its handler.

pub mod at9;
pub mod audio;
pub mod audiodec;
pub mod audioenc;
pub mod audioin;
pub mod avcdec;
pub mod avplayer;
pub mod camera;
pub mod cfmt;
pub mod ctrl;
pub mod dbg;
pub mod display;
pub mod fiber;
pub mod fios2;
pub mod gesture;
pub mod gxm;
pub mod gxmctx;
pub mod gxmprog;
pub mod gxmstate;
pub mod hevag;
pub mod http;
pub mod ime;
pub mod iofilemgr;
pub mod jpeg;
pub mod jpegenc;
pub mod kmutex;
pub mod libkernel;
pub mod livearea;
pub mod location;
pub mod lwsync;
pub mod lwwork;
pub mod mirror;
pub mod net;
pub mod ngs;
pub mod np;
pub mod pgf;
pub mod processmgr;
pub mod pvf;
pub mod sce_xml;
pub mod services;
pub mod sync;
pub mod sysmem;
pub mod threadmgr;
pub mod touch;
pub mod video;
pub mod voice;

use crate::host_calls::{GuestCtx, HttpSwitch, VitaState};
use crate::nid::paf as paf_nid;
use crate::nid::{
    atomic as at_nid, audio as audio_nid, audiodec as ad_nid, audioenc as ae_nid,
    audioin as audioin_nid,
    avplayer as avp_nid, coredump as cd_nid, ctrl as ctrl_nid, dbg as dbg_nid,
    display as display_nid, dmac as dmac_nid, fiber as fiber_nid, fios2 as fios2_nid,
    gxm as gxm_nid, http as http_nid, ime as ime_nid, iofilemgr as io_nid, json as json_nid,
    libkernel as lk_nid, livearea as livearea_nid, lwsync as lw_nid, net as net_nid,
    ngs as ngs_nid, np as np_nid, np_party as party_nid, pgf as pgf_nid, processmgr as pm_nid,
    pvf as pvf_nid, razor as razor_nid, rudp as rudp_nid, services as sv_nid, sync as sync_nid,
    sysmem as sm_nid,
    threadmgr as tm_nid, videodec as vd_nid, voice as voice_nid, xml as xml_nid,
};
use crate::{SvcOutcome, nid};

use std::collections::BTreeMap;
use std::sync::{LazyLock, Mutex};

/// >>> THE HOST CALLS THAT MUST RUN ON THE WORKER THAT OWNS THEIR BACKING OBJECT.
///
/// Under a parallel scheduler a host call normally runs on the worker whose guest thread
/// made it, under the host mutex. These cannot: their handlers reach an object that exists
/// on ONE worker - a media decoder, the storage reader, the location relay. From anywhere
/// else the handle names a different object, or none. So the calling thread is suspended
/// and the call is FORWARDED to the owning worker, which dispatches it and hands the
/// registers back.
///
/// Chosen by LIBRARY rather than call by call: the whole family shares the backing object,
/// the calls are rare next to a frame's GXM traffic, and a family member left off would be a
/// wrong object rather than a slow call. The owning backends also check the worker they run on
/// and fail loudly, so a miss here is a panic that names itself, never silent corruption.
pub fn smp_owner_only(func_nid: u32) -> bool {
    smp_forwarded(func_nid, false)
}

/// [`smp_owner_only`] for a run that knows whether its guest workers each hold their own view
/// of the title's storage ring: when they do, the pure file families (`sceIo`, `sceFios`) run
/// where they are made. `VITASLOP_SMP_FORWARD` still wins - it is the bisection override.
///
/// MEASURED why (`tel25h`, a baseball title): with audio off the forward list, `sceIoPread` was the only
/// per-frame forward left, and each one parked its thread and held the idle clock for the
/// length of a present.
pub fn smp_forwarded(func_nid: u32, storage_on_workers: bool) -> bool {
    const FAMILIES: &[&str] = &[
        "sceIo",
        "sceFios",
        "sceAvcdec",
        "sceVideodec",
        "sceMp4",
        // The whole-movie player decodes through the same decoder the owning worker
        // holds. MEASURED: an SMP guest worker's GetVideoData reached it and panicked.
        "sceAvPlayer",
        "sceAudiodec",
        // NOT sceAudioOut: its sink writes a shared ring through per-WORKER views, so it
        // runs on whichever worker calls it.
        // MEASURED forwarded (tel25f/g): it was the per-frame forward that parked a baseball and
        // a football title's audio threads behind every present.
        "sceAudioIn",
        "sceLocation",
        "sceAppUtil",
        "sceSaveData",
        "sceNpTrophy",
        "scePvf",
        "sceLiveArea",
        "scePlayer",
    ];
    let name = crate::nid::name(func_nid);
    // `VITASLOP_SMP_FORWARD=<prefix>[,<prefix>...]`: forward these too - the bisection knob for
    // a defect that appears when a family STOPS being forwarded.
    static EXTRA: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    let extra = EXTRA.get_or_init(|| {
        crate::knobs::var("VITASLOP_SMP_FORWARD")
            .map(|v| {
                v.split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect()
            })
            .unwrap_or_default()
    });
    if extra.iter().any(|p| name.starts_with(p.as_str())) {
        return true;
    }
    // A family's COMMON DIALOG calls (`sceSaveDataDialog*`, `sceNpTrophySetupDialog*`) are the
    // dialog state machine in `services` - host state only, no file - and a
    // title polls their status once a frame. Forwarded, each poll parked its thread until the
    // run worker's present was over (a football title: 62 of 158 forwards a window).
    if name.contains("Dialog") {
        return false;
    }
    // The system/app PARAMETER getters answer constants (`services::app_util::apputil_*_param_get_*`) -
    // no state, no file - and a title may poll them every frame: MEASURED a fighting
    // title (`sw25r`) 96 forwards a window of `sceAppUtilSystemParamGetInt`.
    if name.starts_with("sceAppUtilSystemParam") || name.starts_with("sceAppUtilAppParam") {
        return false;
    }
    // The families whose only owner-only backing is the storage reader. The others that
    // read files (`sceAppUtil`, `sceSaveData`, `sceNpTrophy`, `scePvf`, `sceLiveArea`) stay
    // forwarded: they are rare, and not every call in them has been audited.
    if storage_on_workers && (name.starts_with("sceIo") || name.starts_with("sceFios")) {
        return false;
    }
    FAMILIES.iter().any(|f| name.starts_with(f))
}

/// The forwarded calls whose route is decided per CALL rather than per NID: the scheduler asks
/// [`crate::host_calls::VitaEnv::smp_call_is_self_contained`] under the host lock, runs the call
/// locally when it says so, and forwards it otherwise.
///
/// `sceAudiodecDecode` serves two codecs under one NID: AT9 (pure Rust) and a movie's AAC
/// (the owning worker's decoder). MEASURED (`sw25r`): 200 AT9 decodes a window were
/// forwarded, each parking its audio thread until the owner's present was over.
pub fn smp_forward_per_call(func_nid: u32) -> bool {
    matches!(func_nid, ad_nid::DECODE | ad_nid::DECODE_N_FRAMES)
}

// The NIDs the `dispatch` table has an arm for, DERIVED from the table itself by
// `build.rs`: `dispatch_handles`. See that script for why the set is generated, not written.
include!(concat!(env!("OUT_DIR"), "/dispatch_handles.rs"));

/// Host functions that never return to their guest caller: the handler always ends the run
/// (or the calling thread for good), so the instructions after a call to one are never reached
/// from it. Kept to calls whose handler can ONLY stop:
/// `__stack_chk_fail` ([`libkernel::stack_chk_fail`]) is a fatal check by definition, and
/// `sceLibSspStackChkFail` is its SceLibSsp alias, the same entry point.
pub fn never_returns(func_nid: u32) -> bool {
    matches!(
        func_nid,
        lk_nid::STACK_CHK_FAIL | lk_nid::LIBSSP_STACK_CHK_FAIL
    )
}

/// >>> THE CALLS WHOSE HANDLER READS OR WRITES THE VFP ARGUMENT FILE: a `float`/`double`
/// parameter (AAPCS-VFP passes it in s0.., not r0..r3) or a float return (s0).
///
/// A frontend that marshals only the core argument registers across a host call - reading
/// r0..r3, sp, lr and pc and leaving every other lane ZERO, because a getter per lane on
/// every call is most of what a call costs - has to widen the read for exactly these, or
/// the handler sees 0.0 for every float it is passed. MEASURED on an action title:
/// `sceGxmDepthStencilSurfaceSetBackgroundDepth(1.0)` arrived as 0.0, every world pass
/// cleared its depth to 0 under a LESS test, every draw failed it, and the picture was its
/// sky alone and then black, forever - while the same module with the whole file passed
/// drew the world.
///
/// The return direction needs it too: a handler RETURNING 0.0 into a lane the frontend
/// never read compares equal to the zero it started from, so the write-back skips it and the
/// guest reads whatever s0 held before the call.
///
/// `every_float_handler_is_listed` (below) scans the handlers' signatures and fails when one
/// takes or returns a float and its NID is missing here, so a new float handler cannot be
/// added silently.
pub fn float_abi(func_nid: u32) -> bool {
    matches!(
        func_nid,
        gxm_nid::SET_VIEWPORT
            | gxm_nid::SET_W_CLAMP_VALUE
            | gxm_nid::DEPTH_STENCIL_SURFACE_SET_BACKGROUND_DEPTH
            | gxm_nid::DEPTH_STENCIL_SURFACE_GET_BACKGROUND_DEPTH
            | ngs_nid::VOICE_PATCH_SET_VOLUME
            | pvf_nid::SET_EM
            | pvf_nid::SET_RESOLUTION
            | pvf_nid::SET_CHAR_SIZE
            | pvf_nid::SET_SKEW_VALUE
            | pvf_nid::PIXEL_TO_POINT_H
            | pvf_nid::PIXEL_TO_POINT_V
            | pvf_nid::POINT_TO_PIXEL_H
            | pvf_nid::POINT_TO_PIXEL_V
            | pgf_nid::SET_RESOLUTION
            | pgf_nid::PIXEL_TO_POINT_H
            | pgf_nid::PIXEL_TO_POINT_V
            | pgf_nid::POINT_TO_PIXEL_H
            | pgf_nid::POINT_TO_PIXEL_V
            | sv_nid::MOTION_ROTATE_YAW
            | sv_nid::MOTION_SET_ANGLE_THRESHOLD
            | sv_nid::MOTION_GET_ANGLE_THRESHOLD
            | voice_nid::SET_VOLUME
    )
}

/// Diagnostic call-site profiler (`VITASLOP_DBG_CALLSITES`): counts host calls
/// keyed by (function NID, guest return address). A busy-wait spin shows up as one
/// (nid, lr) pair with an enormous count - the exact instruction to investigate.
///
/// Read through [`crate::knobs`], not `std::env`. The browser has no environment
/// [[vitaslop-browser-has-no-env]], so an `env` read here made this profiler
/// unreachable on the one engine whose host-call cost is in question: a phone spends
/// ~16 ms of a 56 ms guest frame on ~4,950 host calls, and "which NIDs are those"
/// could only be asked of the desktop.
/// Also SAMPLABLE at runtime, for the same reason the browser's host-call timer is: the guest
/// stack scan it does per call costs roughly as much as the call, so pinning it on for a whole
/// run means the only way to learn which NIDs are hot is to run at half speed for as long as you
/// want to watch. A caller that samples it for a window at a time gets the same histogram at a
/// fraction of the cost - the counts are cumulative, so a sampled window is a fair sample of
/// the calls made during it.
static DBG_CALLSITES: LazyLock<bool> =
    LazyLock::new(|| crate::knobs::flag("VITASLOP_DBG_CALLSITES"));

/// Sampling override for [`DBG_CALLSITES`], set by a frontend that profiles in bursts.
static DBG_CALLSITES_SAMPLED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Turn the call-site profiler on or off for the next stretch of the run.
pub fn set_callsite_profiling(on: bool) {
    DBG_CALLSITES_SAMPLED.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the profiler is recording right now, for an observer OUTSIDE the run - a watchdog
/// that reports nothing has to be able to say whether that is "nothing happened" or "nothing
/// was being recorded", and those are opposite readings.
pub fn callsite_profiling_on() -> bool {
    callsite_profiling()
}

/// Whether the profiler is recording right now - the knob forces it on permanently, and a
/// frontend can sample it on top of that.
#[inline]
fn callsite_profiling() -> bool {
    *DBG_CALLSITES || DBG_CALLSITES_SAMPLED.load(std::sync::atomic::Ordering::Relaxed)
}

/// The guest code range scanned for the game-level caller in [`dispatch`] (env
/// `VITASLOP_CODE_RANGE=lo-hi`, hex). A title's executable module is not always in
/// the same place, so the profiler's "skip the libc/lock veneer, find the first
/// return address in the game's own code" heuristic needs the right window. Default
/// covers a typical executable's .text just above IMAGE_BASE.
static CALLSITE_CODE_RANGE: LazyLock<(u32, u32)> = LazyLock::new(|| {
    std::env::var("VITASLOP_CODE_RANGE")
        .ok()
        .and_then(|s| {
            let (lo, hi) = s.split_once('-')?;
            let p = |x: &str| u32::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok();
            Some((p(lo)?, p(hi)?))
        })
        .unwrap_or((0x8110_0000, 0x8130_0000))
});
static CALLSITE_HIST: Mutex<BTreeMap<(u32, u32), u64>> = Mutex::new(BTreeMap::new());

/// Print the guest call chain the first time a chosen NID is called from each thread
/// (env `VITASLOP_BACKTRACE=<func-nid-hex>[@LO-HI]`, the frame window optional). The
/// scan range is [`CALLSITE_CODE_RANGE`], so `VITASLOP_CODE_RANGE` widens it to a
/// title whose own code sits outside the default window.
static BACKTRACE_AT: LazyLock<Option<(u32, u64, u64)>> = LazyLock::new(|| {
    let s = std::env::var("VITASLOP_BACKTRACE").ok()?;
    let (nid_s, win) = match s.split_once('@') {
        Some((n, w)) => (n, parse_frame_window(w)),
        None => (s.as_str(), (0, u64::MAX)),
    };
    let nid_ = u32::from_str_radix(nid_s.trim().trim_start_matches("0x"), 16).ok()?;
    Some((nid_, win.0, win.1))
});
/// (nid, thread, CALL SITE) triples already reported, so the backtrace prints once per
/// distinct site instead of every frame.
///
/// >>> THE SITE BELONGS IN THE KEY, and leaving it out cost a whole investigation. Keyed on
/// (nid, thread) alone, the diagnostic reports whichever call a thread happens to make FIRST -
/// and for a call as common as `sceKernelGetSemaInfo` that is almost never the one being
/// hunted. The line it prints looks exactly like the line it would print for the right call,
/// so its registers get read as the right object's.
///
/// >>> AND THE IMMEDIATE `lr` IS NOT THE SITE when the title routes the call through a
/// WRAPPER, which is the normal shape: one game wraps every semaphore operation in a
/// `GetSemaInfo`-then-`SignalSema` helper, so every signal a thread makes - nine different
/// semaphores, from nine unrelated subsystems - shares the one `lr` and the key collapses to
/// (nid, thread). MEASURED: a run hunting which site signals one particular uid got exactly
/// ONE line for the whole main thread, naming a different uid, and the collapse is invisible
/// because a single plausible line is what a working instrument prints too. So the key is a
/// fold of the whole CHAIN, which separates callers that share a wrapper; the cost is one
/// stack scan per call of the chosen NID, which is env-gated to begin with.
static BACKTRACE_DONE: Mutex<std::collections::BTreeSet<(u32, i32, u64)>> =
    Mutex::new(std::collections::BTreeSet::new());

/// How many distinct chains one `VITASLOP_BACKTRACE` run may print. A stack SCAN can pick up
/// stale slots, so two calls from one site can fold differently and the report is no longer
/// bounded by the number of sites; past this it stops and says so rather than filling the log.
const BACKTRACE_CAP: usize = 200;

/// Ordered-timeline trace (env `VITASLOP_TRACE_ORDER`): print every *meaningful*
/// host call live, in global order, with a monotonic index and thread id. Unlike
/// the counting profiler this shows the boot NARRATIVE and the exact point it
/// flatlines into a pure lock/poll spin. The high-frequency lock/unlock, shader-
/// reflection and per-draw GXM state calls are filtered so the interesting sequence
/// is not drowned out (a single front-end frame issues thousands of `sceGxmSet*`).
///
/// The value is a DISPLAY-FRAME WINDOW, because the interesting moment is usually
/// thousands of frames into a boot and tracing from frame 0 costs hundreds of
/// megabytes and minutes of wall time to reach it: `1`/`all` traces everything,
/// `LO-HI` traces an inclusive range, `LO-` traces from `LO` to the end. Anything
/// outside the window costs one integer compare.
static TRACE_ORDER: LazyLock<Option<(u64, u64)>> = LazyLock::new(|| {
    std::env::var("VITASLOP_TRACE_ORDER")
        .ok()
        .map(|s| parse_frame_window(&s))
});
static TRACE_ORDER_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `VITASLOP_HOSTCALL_WATCH=<hex addr>[,<hex addr>...]` - print every host call that passes one
/// of these guest addresses in any of its first four arguments.
///
/// This is the "what was ever done to this object" watch, and it is the one of the three that
/// can see an ABSENCE. A `SceGxmTexture` that reads as sixteen zero bytes at bind time was
/// either never initialised or initialised somewhere else, and no watchpoint on WRITES can tell
/// those apart - neither fires. A complete list of the calls that did name the struct settles
/// it: if `sceGxmTextureInitLinear` is not in it, the guest never called it.
static HOSTCALL_WATCH: LazyLock<Option<std::collections::HashSet<u32>>> = LazyLock::new(|| {
    let spec = std::env::var("VITASLOP_HOSTCALL_WATCH").ok()?;
    let set: std::collections::HashSet<u32> = spec
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            u32::from_str_radix(s.trim_start_matches("0x"), 16).unwrap_or_else(|e| {
                panic!("VITASLOP_HOSTCALL_WATCH: {s:?} is not a hex address: {e}")
            })
        })
        .collect();
    (!set.is_empty()).then_some(set)
});

/// Parse a diagnostic's display-frame window: `LO-HI` inclusive, `LO-` open-ended,
/// and anything else (including `1` and `all`) the whole run. A malformed bound is
/// the whole run rather than silently a different window.
fn parse_frame_window(spec: &str) -> (u64, u64) {
    let spec = spec.trim();
    match spec.split_once('-') {
        Some((lo, hi)) => {
            let lo = lo.trim().parse::<u64>().unwrap_or(0);
            let hi = if hi.trim().is_empty() {
                u64::MAX
            } else {
                hi.trim().parse::<u64>().unwrap_or(u64::MAX)
            };
            (lo, hi)
        }
        None => (0, u64::MAX),
    }
}

/// Describe a host call exactly as the guest made it: `r0`-`r3`, `lr`/`sp`, the first
/// few stack words (arguments five and up, under AAPCS), and a short dump of whatever
/// each pointer-looking argument points at.
///
/// This is the RE tool for a library with NO PUBLISHED PROTOTYPE. The NID database gives
/// a name and nothing else, and the title's own call is then the only evidence for the
/// signature: which arguments are pointers, how big a work area is, what a descriptor's
/// leading fields hold. Printed by the unimplemented-NID hard-fail, which is the moment
/// that evidence is on the wire.
///
/// A "pointer" here is any value inside the guest address space; that over-selects (a
/// large integer looks like one), so the dump is EVIDENCE, never a decoded signature.
fn describe_call_args(ctx: &mut crate::host_calls::GuestCtx) -> String {
    use core::fmt::Write;
    let base = ctx.base;
    let lo = base;
    let hi = base.saturating_add(0x2000_0000);
    let sp = ctx.regs[13];
    let mut s = String::new();
    let _ = writeln!(
        s,
        "  call: r0={:#010x} r1={:#010x} r2={:#010x} r3={:#010x} lr={:#010x} sp={sp:#010x}",
        ctx.regs[0], ctx.regs[1], ctx.regs[2], ctx.regs[3], ctx.regs[14],
    );
    let stack: Vec<String> = (0..4)
        .map(|i| format!("{:#010x}", ctx.read_u32(sp.wrapping_add(i * 4))))
        .collect();
    let _ = writeln!(s, "  stack args (sp+0..12): [{}]", stack.join(" "));
    for (i, &v) in [ctx.regs[0], ctx.regs[1], ctx.regs[2], ctx.regs[3]]
        .iter()
        .enumerate()
    {
        if !(lo..hi).contains(&v) {
            continue;
        }
        let words: Vec<String> = (0..8)
            .map(|k| format!("{:#010x}", ctx.read_u32(v.wrapping_add(k * 4))))
            .collect();
        let _ = writeln!(s, "  *r{i} ({v:#010x}): [{}]", words.join(" "));
    }
    s
}

/// The plausible RETURN ADDRESSES on the calling thread's stack, innermost first.
///
/// A host call has no guest backtrace: the guest's frames are wasm frames the host cannot
/// walk, and `lr` names only the immediate caller. What the stack DOES hold is every
/// frame's saved `lr`, and a Thumb return address is recognisable - it is in the loaded
/// image and odd. That is not a real unwind (a saved data word can look like one), but it
/// is enough to name the code path that made a call, which is the whole question when a
/// title asks for something absurd.
pub fn guest_return_trail(ctx: &crate::host_calls::GuestCtx, words: u32) -> String {
    let sp = ctx.regs[13];
    let lo = ctx.base;
    let hi = ctx.base.saturating_add(0x0200_0000);
    let mut out = Vec::new();
    for i in 0..words {
        let v = ctx.read_u32(sp.wrapping_add(i * 4));
        if v & 1 == 1 && (lo..hi).contains(&v) {
            out.push(format!("{:#010x}", v & !1));
        }
    }
    out.join(" <- ")
}

/// Caller context appended to a fault record: the module the return address
/// lands in (when it lands in one), the return address, and the guest return trail.
pub(crate) fn caller_context(ctx: &GuestCtx, st: &VitaState) -> String {
    let lr = ctx.regs[14];
    let mut s = String::new();
    if let Some((_, m)) = st.module_by_addr(lr) {
        s.push_str(&format!(" module={}", m.name));
    }
    s.push_str(&format!(" lr={lr:#010x}"));
    let trail = guest_return_trail(ctx, 64);
    if !trail.is_empty() {
        s.push_str(&format!(" trail: {trail}"));
    }
    s
}

/// Print the hottest call sites (by count) gathered when `VITASLOP_DBG_CALLSITES` is
/// set. Call from a probe after the run to localize a spin.
pub fn dump_call_sites(top: usize) {
    eprintln!("{}", call_sites_report(top));
}

/// Forget every call site recorded so far, so the counts that follow describe a WINDOW
/// rather than the run.
///
/// A boot-inclusive tally and a steady-gameplay tally measure different programs, and the
/// difference is not small: on one title `sceKernelDelayThread` reads as the #1 call from
/// boot, and ~46,000 of that total is a single LOADING-phase call site that appears in no
/// steady window at all. Ranking work to remove off a cumulative tally has mis-ranked this
/// project's host-call list three times. Differencing two samples answers the same
/// question, but only if somebody remembers to take two - this makes the windowed reading
/// the cheap one.
pub fn reset_call_sites() {
    CALLSITE_HIST.lock().unwrap().clear();
}

/// The call-site tally as it stands right now, for DIFFERENCING two samples taken while the
/// run is still going.
///
/// [`reset_call_sites`] gives a window to anything that can call it at both ends. A run that
/// HANGS cannot: the frame that would close the window never arrives, so the only reading
/// available is the cumulative one, and a cumulative tally on a hung run is mostly the boot
/// that got there. Two snapshots seconds apart are a window that needs no cooperation from
/// the guest at all, which is what a watchdog observing from outside has to work with.
pub fn call_sites_snapshot() -> BTreeMap<(u32, u32), u64> {
    CALLSITE_HIST.lock().unwrap().clone()
}

/// The calls made SINCE `before`, hottest first - the same shape as [`call_sites_report`] but
/// over a window rather than from boot.
///
/// Returns `None` when nothing at all was called in the window, which is a real reading and
/// not an empty report: it says the guest is burning CPU in code that makes no host calls, and
/// that is a different instrument's question ([`crate::vita::dump_call_sites`] cannot see it).
pub fn call_sites_delta_report(before: &BTreeMap<(u32, u32), u64>, top: usize) -> Option<String> {
    use std::fmt::Write;
    let after = call_sites_snapshot();
    let mut delta: BTreeMap<(u32, u32), u64> = BTreeMap::new();
    for (k, n) in after.iter() {
        let d = n.saturating_sub(*before.get(k).unwrap_or(&0));
        if d > 0 {
            delta.insert(*k, d);
        }
    }
    if delta.is_empty() {
        return None;
    }
    let mut per_nid: BTreeMap<u32, u64> = BTreeMap::new();
    for ((nid_, _), n) in delta.iter() {
        *per_nid.entry(*nid_).or_default() += n;
    }
    let total: u64 = delta.values().sum();
    let mut byn: Vec<_> = per_nid.iter().collect();
    byn.sort_by(|a, b| b.1.cmp(a.1));
    let mut v: Vec<_> = delta.iter().collect();
    v.sort_by(|a, b| b.1.cmp(a.1));
    let mut s = format!(
        "--- calls IN THE WINDOW by NID: count ({total} total) ---
"
    );
    for (nid_, n) in byn.into_iter().take(top) {
        let _ = writeln!(s, "  {n:>12}  {}", nid::name(*nid_));
    }
    let _ = writeln!(
        s,
        "--- hottest call sites IN THE WINDOW (nid, caller lr): count ---"
    );
    for ((nid_, lr), n) in v.into_iter().take(top) {
        let _ = writeln!(s, "  {n:>12}  {} @ lr={lr:#010x}", nid::name(*nid_));
    }
    Some(s)
}

/// The hottest call sites as text, so a live session can print them too rather than only
/// an after-the-run probe. Counts are CUMULATIVE from boot (or from the last
/// [`reset_call_sites`]), which is what makes them useful: sample twice around a known
/// number of display frames and the difference is calls-per-frame, which is how you tell a
/// title pacing itself off the display from one running its own loop at a rate we are not
/// presenting at.
pub fn call_sites_report(top: usize) -> String {
    use std::fmt::Write;
    let h = CALLSITE_HIST.lock().unwrap();
    if h.is_empty() {
        return "no call sites recorded - set VITASLOP_DBG_CALLSITES=1 on the run".into();
    }
    // Aggregate per NID as well as per call site: "how often does this title ask for the
    // time" is a question about the NID, not about which of its call sites asked.
    let mut per_nid: BTreeMap<u32, u64> = BTreeMap::new();
    for ((nid_, _), n) in h.iter() {
        *per_nid.entry(*nid_).or_default() += n;
    }
    let mut v: Vec<_> = h.iter().collect();
    v.sort_by(|a, b| b.1.cmp(a.1));
    let mut byn: Vec<_> = per_nid.iter().collect();
    byn.sort_by(|a, b| b.1.cmp(a.1));
    let mut s = String::from("--- calls by NID: count ---\n");
    for (nid_, n) in byn.into_iter().take(top) {
        let _ = writeln!(s, "  {n:>12}  {}", nid::name(*nid_));
    }
    let _ = writeln!(s, "--- hottest call sites (nid, caller lr): count ---");
    for ((nid_, lr), n) in v.into_iter().take(top) {
        let _ = writeln!(s, "  {n:>12}  {} @ lr={lr:#010x}", nid::name(*nid_));
    }
    s
}

/// Route a NID call straight to its handler. Function NIDs are globally unique, so
/// one match over every implemented NID is unambiguous; `library_nid` is only for
/// logging an unimplemented call. This is a single decision - the compiler lowers
/// the match to one binary-decision tree / jump table - rather than the old chain
/// that re-probed each module's own match in turn (up to ~13 calls deep on a cold
/// NID). At tens of millions of host calls per frame that flat routing is the hot
/// path, so it lives in one place; the handler bodies stay in their per-module
/// files. An unhandled NID is recorded and returns 0 so the run continues and the
/// gap shows up in the capture.
pub fn dispatch(
    library_nid: u32,
    func_nid: u32,
    ctx: &mut GuestCtx,
    st: &mut VitaState,
) -> SvcOutcome {
    // A GXM call that names a DEFERRED context acts on that context: the host paths that act
    // on "the" context (precomputed-state binds, default-uniform reserves, ...) are pointed at
    // it for the call. Free unless the title has made a deferred context at all.
    if st.has_net_waiters() {
        st.pump_net_waiters(false);
    }
    if st.has_capture_waiters() {
        st.pump_capture_waiters();
    }
    let outcome = if library_nid == crate::nid::lib::SCE_GXM && st.is_deferred_context(ctx.arg(0)) {
        let prev = st.swap_gxm_context(ctx.arg(0));
        let outcome = dispatch_inner(library_nid, func_nid, ctx, st);
        st.swap_gxm_context(prev);
        outcome
    } else {
        dispatch_inner(library_nid, func_nid, ctx, st)
    };
    // The one mirror word a host call can change, kept current for the inlined yield - see
    // `VitaState::publish_yield_free_change`. A thread that is about to suspend gets a fresh
    // block at its next pick anyway, so only a continuing thread can read a stale word.
    if matches!(outcome, SvcOutcome::Continue) {
        st.publish_yield_free_change(ctx);
    }
    outcome
}

fn dispatch_inner(
    library_nid: u32,
    func_nid: u32,
    ctx: &mut GuestCtx,
    st: &mut VitaState,
) -> SvcOutcome {
    // A handler that returns `()` leaves the guest running; wrap its call so the arm
    // yields `Continue`. Handlers that can suspend a thread (blocking waits, the
    // frame flip, process/thread exit) return the `SvcOutcome` directly instead.
    macro_rules! cont {
        ($call:expr) => {{
            $call;
            SvcOutcome::Continue
        }};
    }

    // Diagnostic (env-gated): tally host calls by (nid, game-level caller), so a hot
    // busy-wait spin's exact site is visible without printing millions of lines. The
    // immediate LR is usually a thin libc lock wrapper, so scan the guest stack for
    // the first return address in the main module's code range - the game loop that
    // is actually spinning. Dumped by [`dump_call_sites`]. Zero cost when unset.
    if callsite_profiling() {
        let mut caller = ctx.regs[14];
        let sp = ctx.regs[13];
        let (lo, hi) = *CALLSITE_CODE_RANGE;
        for i in 0..40u32 {
            let v = ctx.read_u32(sp.wrapping_add(i * 4));
            if (lo..hi).contains(&v) {
                caller = v;
                break;
            }
        }
        *CALLSITE_HIST
            .lock()
            .unwrap()
            .entry((func_nid, caller))
            .or_insert(0u64) += 1;
    }

    // Diagnostic (env `VITASLOP_BACKTRACE`): the guest CALL CHAIN at a chosen host
    // call, once. "Which NID is being called" answers what a thread is doing; only the
    // chain answers WHERE in the game that thread is, and a stalled title's stuck
    // state machine is usually several frames up from the innermost call it makes.
    // The chain is a stack SCAN (every word in the code range, innermost first), not a
    // frame-pointer walk - ARM leaf frames often keep no frame pointer at all - so it
    // may contain stale slots; it is a set of candidates ordered by depth, not proof.
    if let Some((want_nid, lo_f, hi_f)) = *BACKTRACE_AT
        && func_nid == want_nid
        && (lo_f..=hi_f).contains(&st.cur_frame())
    {
        let (lo, hi) = *CALLSITE_CODE_RANGE;
        let sp = ctx.regs[13];
        // The chain first, because it is the KEY as well as the output: see
        // [`BACKTRACE_DONE`] for why the immediate `lr` is not enough.
        let mut fold =
            (0xcbf2_9ce4_8422_2325u64 ^ ctx.regs[14] as u64).wrapping_mul(0x100_0000_01b3);
        let mut chain = vec![format!("{:#010x}", ctx.regs[14])];
        for i in 0..256u32 {
            let v = ctx.read_u32(sp.wrapping_add(i * 4));
            if (lo..hi).contains(&v) {
                fold = (fold ^ v as u64).wrapping_mul(0x100_0000_01b3);
                chain.push(format!("{v:#010x}"));
            }
        }
        let key = (want_nid, st.current_thread(), fold);
        let fresh = {
            let mut done = BACKTRACE_DONE.lock().unwrap();
            match done.len() {
                n if n > BACKTRACE_CAP => false,
                n if n == BACKTRACE_CAP => {
                    done.insert(key);
                    eprintln!(
                        "backtrace: {BACKTRACE_CAP} distinct call chains reported for this NID; further \
                             ones are dropped. A stack SCAN can fold differently for one site when a \
                             stale slot lands in the code range, so this cap is reached by noise as \
                             readily as by real callers - narrow VITASLOP_BACKTRACE's frame window."
                    );
                    false
                }
                _ => done.insert(key),
            }
        };
        if fresh {
            // >>> AND THE REGISTER FILE, because the chain alone names CODE and the
            // question is usually about an OBJECT. A stalled state machine is read through
            // a field of a heap object this diagnostic's caller cannot name: `findref`
            // reaches a global, a store watchpoint reaches an address you already have, and
            // neither reaches `r4` [[vitaslop-a-store-watch-prints-registers-so-it-reaches-
            // heap-objects]]. The `this` pointer a wrapper was handed is sitting in a
            // register at the moment of the call, and printing it costs one line.
            let regs = (0..13)
                .map(|i| format!("r{i}={:#x}", ctx.regs[i]))
                .collect::<Vec<_>>()
                .join(" ");
            eprintln!(
                "backtrace f{} t{} {}: lr+stack candidates [{}] | sp={sp:#010x} {regs}",
                st.cur_frame(),
                st.current_thread(),
                nid::name(func_nid),
                chain.join(" ")
            );
        }
    }

    // Diagnostic (env `VITASLOP_HOSTCALL_WATCH`): every host call that names a watched guest
    // ADDRESS in any of its first four arguments, with the call, its arguments and the site.
    //
    // The question this answers is "what did the guest ever DO to this object", and neither of
    // the two watchpoints can answer it. `VITASLOP_WATCH_STORE` sees guest stores, so it is
    // blind to a host call writing the struct on the guest's behalf; `VITASLOP_HOST_WRITE_WATCH`
    // sees host writes, so it is blind to a call that should have written and did not - which is
    // exactly the interesting case for a struct that is all zeros. Watching the ARGUMENT catches
    // the call either way, including the one that was never made looking absent from a complete
    // list of the ones that were.
    if let Some(watch) = HOSTCALL_WATCH.as_ref()
        && let Some(hit) = (0..4).map(|i| ctx.arg(i)).find(|a| watch.contains(a))
    {
        eprintln!(
            "hostcall watch {hit:#x}: f{} t{} {}({:#x}, {:#x}, {:#x}, {:#x}) lr={:#010x}",
            st.cur_frame(),
            st.current_thread(),
            nid::name(func_nid),
            ctx.arg(0),
            ctx.arg(1),
            ctx.arg(2),
            ctx.arg(3),
            ctx.regs[14],
        );
    }

    // Diagnostic (env `VITASLOP_TRACE_ORDER`): live, globally-ordered timeline of
    // meaningful calls. Filters the lock/unlock and shader-reflection storm so the
    // boot sequence and its flatline-into-spin are legible. Zero cost when unset.
    if TRACE_ORDER.is_some_and(|(lo, hi)| (lo..=hi).contains(&st.cur_frame())) {
        let nm = nid::name(func_nid);
        // `VITASLOP_TRACE_ORDER_FULL=1` keeps the GXM setters and draws: the question "which
        // calls set up THIS draw" is exactly the one the noise filter would hide.
        static FULL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let full = *FULL.get_or_init(|| std::env::var("VITASLOP_TRACE_ORDER_FULL").is_ok());
        let noise = !full
            && (nm.contains("LwMutex")
                || nm.contains("LockMutex")
                || nm.contains("UnlockMutex")
                || nm.starts_with("sceGxmProgram")
                || nm.starts_with("sceGxmSet")
                || nm == "sceGxmDraw"
                || nm == "sceKernelGetTLSAddr");
        if !noise {
            let seq = TRACE_ORDER_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let label = if nm == "<unknown>" {
                format!("nid:{func_nid:#010x}")
            } else {
                nm.to_string()
            };
            eprintln!(
                "[ord {seq:>7} f{:<6} t{:<3}] {label}({:#x}, {:#x}, {:#x}, {:#x}) lr={:#010x}",
                st.cur_frame(),
                st.current_thread(),
                ctx.arg(0),
                ctx.arg(1),
                ctx.arg(2),
                ctx.arg(3),
                ctx.regs[14],
            );
        }
    }

    // Diagnostic (`RUST_LOG=vitaslop::ngs=trace`): log every NGS and sceAudioOut
    // call with its first four args and caller, to see exactly how a title feeds AT9
    // data to a voice and where the final mix goes.
    if library_nid == nid::lib::SCE_NGS || library_nid == nid::lib::SCE_AUDIO {
        tracing::trace!(
            target: "vitaslop::ngs",
            name = nid::name(func_nid),
            a0 = format_args!("{:#010x}", ctx.arg(0)),
            a1 = format_args!("{:#010x}", ctx.arg(1)),
            a2 = format_args!("{:#010x}", ctx.arg(2)),
            a3 = format_args!("{:#010x}", ctx.arg(3)),
            lr = format_args!("{:#010x}", ctx.regs[14]),
            "call"
        );
    }
    // Diagnostic (`RUST_LOG=vitaslop::gxmcall=trace`): every GXM call in order with its
    // first four args - the
    // ORDER a title sets programs, reserves uniform buffers and draws in, which is state no
    // single call can show.
    if library_nid == nid::lib::SCE_GXM {
        tracing::trace!(
            target: "vitaslop::gxmcall",
            name = nid::name(func_nid),
            a0 = format_args!("{:#010x}", ctx.arg(0)),
            a1 = format_args!("{:#010x}", ctx.arg(1)),
            a2 = format_args!("{:#010x}", ctx.arg(2)),
            a3 = format_args!("{:#010x}", ctx.arg(3)),
            "call"
        );
    }
    crate::host_calls::VitaState::watch_guest_range_changes(
        ctx,
        st.cur_frame(),
        Some((st.current_thread() as u32, ctx.regs[14], func_nid)),
    );
    // Every `sceNgsVoice*` call, against the voice it names - see `ngs::report_silent_play`.
    // The library test first (a compare, where the name lookup is a large match and a string
    // test on EVERY host call), and nothing once the silent-play reports are spent.
    if library_nid == crate::nid::lib::SCE_NGS
        && (st.audio_state.ngs_silent_reported < 8
            || tracing::enabled!(target: "vitaslop::ngs", tracing::Level::DEBUG))
        && crate::nid::name(func_nid).starts_with("sceNgsVoice")
    {
        ngs::trace_voice_call(
            st,
            func_nid,
            [ctx.arg(0), ctx.arg(1), ctx.arg(2), ctx.arg(3)],
        );
    }
    let outcome = match func_nid {
        // --- lwsync: lightweight mutex / cond (the hottest surface) --------------
        lw_nid::CREATE_LW_MUTEX | lw_nid::CREATE_LW_MUTEX_UNDERSCORE => {
            cont!(lwsync::create_lw_mutex(ctx, st))
        }
        lw_nid::CREATE_LW_MUTEX_DOUBLE_UNDERSCORE => {
            cont!(lwsync::create_lw_mutex_double_underscore(ctx, st))
        }
        lw_nid::GET_LW_MUTEX_INFO => cont!(lwsync::get_lw_mutex_info(ctx, st)),
        lw_nid::GET_LW_MUTEX_INFO_BY_ID => cont!(lwsync::get_lw_mutex_info_by_id(ctx, st)),
        lw_nid::CREATE_LW_COND => cont!(lwsync::create_lw_cond(ctx, st)),
        lw_nid::WAIT_LW_COND
        | lw_nid::WAIT_LW_COND_UNDERSCORE
        | lw_nid::WAIT_LW_COND_CB
        | lw_nid::WAIT_LW_COND_CB_UNDERSCORE => lwsync::wait_lw_cond(ctx, st),
        lw_nid::SIGNAL_LW_COND | lw_nid::SIGNAL_LW_COND_UNDERSCORE => {
            cont!(lwsync::signal_lw_cond(ctx, st, false))
        }
        lw_nid::SIGNAL_LW_COND_ALL | lw_nid::SIGNAL_LW_COND_ALL_UNDERSCORE => {
            cont!(lwsync::signal_lw_cond(ctx, st, true))
        }
        lw_nid::SIGNAL_LW_COND_TO => cont!(lwsync::signal_lw_cond_to(ctx, st)),
        // A lightweight mutex genuinely blocks on contention and enforces mutual
        // exclusion (keyed by its guest work-area address). The `_CB` lock variant
        // additionally processes pending callbacks - none are queued in this model, so
        // it takes the same path.
        lw_nid::LOCK_LW_MUTEX
        | lw_nid::LOCK_LW_MUTEX_UNDERSCORE
        | lw_nid::LOCK_LW_MUTEX_CB
        | lw_nid::LOCK_LW_MUTEX_0 => {
            lwsync::lock_lw_mutex(ctx, st)
        }
        lw_nid::TRY_LOCK_LW_MUTEX | lw_nid::TRY_LOCK_LW_MUTEX_16XX => cont!(lwsync::try_lock_lw_mutex(ctx, st)),
        lw_nid::UNLOCK_LW_MUTEX | lw_nid::UNLOCK_LW_MUTEX2 | lw_nid::UNLOCK_LW_MUTEX_0 => {
            cont!(lwsync::unlock_lw_mutex(ctx, st))
        }
        lw_nid::DELETE_LW_MUTEX | lw_nid::DELETE_LW_MUTEX_UNDERSCORE => {
            cont!(lwsync::delete_lw_mutex(ctx, st))
        }
        lw_nid::DELETE_LW_COND | lw_nid::DELETE_LW_COND_UNDERSCORE => {
            cont!(lwsync::delete_lw_cond(ctx, st))
        }
        lw_nid::GET_LW_COND_INFO => cont!(lwsync::get_lw_cond_info(ctx, st)),
        lw_nid::GET_LW_COND_INFO_BY_ID => cont!(lwsync::get_lw_cond_info_by_id(ctx, st)),

        // --- sync: heavyweight mutex / sema / cond / event flag -----------------
        sync_nid::CREATE_MUTEX | sync_nid::CREATE_MUTEX_UNDERSCORE => {
            cont!(sync::create_mutex(ctx, st))
        }
        // Lock and wait can block under the preemptive scheduler (Block parks).
        // The `CB` spelling shares the handler, for the reason given at the display
        // waits: this engine delivers callbacks at host-call boundaries, so every wait is
        // already a delivery point and the distinction hardware draws does not exist here.
        sync_nid::LOCK_MUTEX
        | sync_nid::LOCK_MUTEX_UNDERSCORE
        | sync_nid::LOCK_MUTEX_CB
        | sync_nid::LOCK_MUTEX_CB_UNDERSCORE => sync::lock_mutex(ctx, st, false),
        sync_nid::TRY_LOCK_MUTEX => sync::lock_mutex(ctx, st, true),
        sync_nid::UNLOCK_MUTEX => cont!(sync::unlock_mutex(ctx, st)),
        sync_nid::DELETE_MUTEX => cont!(sync::delete_mutex(ctx, st)),
        sync_nid::CLOSE_MUTEX => cont!(sync::close_mutex(ctx, st)),
        sync_nid::OPEN_MUTEX => cont!(sync::open_mutex(ctx, st)),
        sync_nid::CANCEL_MUTEX => cont!(sync::cancel_mutex(ctx, st)),
        sync_nid::CREATE_SEMA | sync_nid::CREATE_SEMA_16XX => cont!(sync::create_sema(ctx, st)),
        sync_nid::CREATE_RW_LOCK | sync_nid::CREATE_RW_LOCK_UNDERSCORE => {
            cont!(sync::create_rwlock(ctx, st))
        }
        sync_nid::DELETE_RW_LOCK => cont!(sync::delete_rwlock(ctx, st)),
        sync_nid::OPEN_RW_LOCK => cont!(sync::open_rwlock(ctx, st)),
        sync_nid::CLOSE_RW_LOCK => cont!(sync::close_rwlock(ctx, st)),
        // The two locks can park; everything else answers at once.
        sync_nid::LOCK_READ_RW_LOCK
        | sync_nid::LOCK_READ_RW_LOCK_UNDERSCORE
        | sync_nid::LOCK_READ_RW_LOCK_CB
        | sync_nid::LOCK_READ_RW_LOCK_CB_UNDERSCORE => sync::lock_rwlock(ctx, st, false),
        sync_nid::LOCK_WRITE_RW_LOCK
        | sync_nid::LOCK_WRITE_RW_LOCK_UNDERSCORE
        | sync_nid::LOCK_WRITE_RW_LOCK_CB
        | sync_nid::LOCK_WRITE_RW_LOCK_CB_UNDERSCORE => sync::lock_rwlock(ctx, st, true),
        sync_nid::TRY_LOCK_READ_RW_LOCK => cont!(sync::try_lock_rwlock(ctx, st, false)),
        sync_nid::TRY_LOCK_WRITE_RW_LOCK => cont!(sync::try_lock_rwlock(ctx, st, true)),
        sync_nid::UNLOCK_READ_RW_LOCK => cont!(sync::unlock_rwlock(ctx, st, false)),
        sync_nid::UNLOCK_WRITE_RW_LOCK => cont!(sync::unlock_rwlock(ctx, st, true)),
        sync_nid::CANCEL_RW_LOCK => cont!(sync::cancel_rwlock(ctx, st)),
        // `sceKernelWaitSemaCB` is the same wait, at which the kernel also delivers
        // the calling thread's pending async callbacks. Callback delivery here is
        // driven by the scheduler (the display queue runs its callbacks on its own
        // serialized path), so there is no separate pump to run at this point - but
        // the WAIT itself is the load-bearing behaviour and must be identical, which
        // is why it shares the handler rather than getting a weaker one.
        sync_nid::WAIT_SEMA
        | sync_nid::WAIT_SEMA_UNDERSCORE
        | lk_nid::WAIT_SEMA_CB
        | sync_nid::WAIT_SEMA_CB_UNDERSCORE => sync::wait_sema(ctx, st),
        sync_nid::SIGNAL_SEMA => cont!(sync::signal_sema(ctx, st)),
        sync_nid::POLL_SEMA => cont!(sync::poll_sema(ctx, st)),
        sync_nid::DELETE_SEMA => cont!(sync::delete_sema(ctx, st)),
        sync_nid::CREATE_COND | sync_nid::CREATE_COND_UNDERSCORE => {
            cont!(sync::create_cond(ctx, st))
        }
        sync_nid::WAIT_COND
        | sync_nid::WAIT_COND_UNDERSCORE
        | sync_nid::WAIT_COND_CB
        | sync_nid::WAIT_COND_CB_UNDERSCORE => sync::wait_cond(ctx, st),
        sync_nid::SIGNAL_COND => cont!(sync::signal_cond(ctx, st, false)),
        sync_nid::SIGNAL_COND_ALL => cont!(sync::signal_cond(ctx, st, true)),
        sync_nid::SIGNAL_COND_TO => cont!(sync::signal_cond_to(ctx, st)),
        sync_nid::DELETE_COND => cont!(sync::delete_cond(ctx, st)),
        sync_nid::OPEN_COND => cont!(sync::open_cond(ctx, st)),
        sync_nid::CLOSE_COND => cont!(sync::close_cond(ctx, st)),
        sync_nid::CREATE_EVENT_FLAG | sync_nid::CREATE_EVENT_FLAG_UNDERSCORE => {
            cont!(sync::create_event_flag(ctx, st))
        }
        sync_nid::SET_EVENT_FLAG => cont!(sync::set_event_flag(ctx, st)),
        // A real wait: parks under the preemptive scheduler until SetEventFlag
        // satisfies the pattern (or the timeout passes).
        sync_nid::WAIT_EVENT_FLAG
        | sync_nid::WAIT_EVENT_FLAG_CB
        | sync_nid::WAIT_EVENT_FLAG_CB_UNDERSCORE => sync::wait_event_flag(ctx, st),
        sync_nid::POLL_EVENT_FLAG | sync_nid::POLL_EVENT_FLAG_UNDERSCORE => {
            cont!(sync::poll_event_flag(ctx, st))
        }
        sync_nid::CLEAR_EVENT_FLAG => cont!(sync::clear_event_flag(ctx, st)),
        sync_nid::DELETE_EVENT_FLAG => cont!(sync::delete_event_flag(ctx, st)),
        sync_nid::CANCEL_EVENT_FLAG | sync_nid::CANCEL_EVENT_FLAG_UNDERSCORE => {
            cont!(sync::cancel_event_flag(ctx, st))
        }
        sync_nid::OPEN_EVENT_FLAG => cont!(sync::open_event_flag(ctx, st)),
        sync_nid::GET_SYSTEM_TIME_WIDE => cont!(sync::get_system_time_wide(ctx, st)),
        // Virtual timers: a stopwatch the guest starts and reads. `Open`/`Start`/`Stop`
        // are SceThreadmgr spellings, `Create`/`GetTime` SceLibKernel ones - one family,
        // two exporting libraries, which is why the arms sit together.
        sync_nid::CANCEL_SEMA | sync_nid::CANCEL_SEMA_UNDERSCORE => {
            cont!(sync::cancel_sema(ctx, st))
        }
        sync_nid::CREATE_TIMER | sync_nid::CREATE_TIMER_UNDERSCORE => {
            cont!(sync::create_timer(ctx, st))
        }
        tm_nid::OPEN_TIMER => cont!(sync::open_timer(ctx, st)),
        tm_nid::START_TIMER => cont!(sync::start_timer(ctx, st)),
        tm_nid::GET_TIMER_TIME_WIDE => cont!(sync::get_timer_time_wide(ctx, st)),
        tm_nid::GET_TIMER_BASE_WIDE => cont!(sync::get_timer_base_wide(ctx, st)),
        tm_nid::SET_TIMER_TIME_WIDE => cont!(sync::set_timer_time_wide(ctx, st)),
        tm_nid::STOP_TIMER => cont!(sync::stop_timer(ctx, st)),
        tm_nid::DELETE_TIMER => cont!(sync::delete_timer(ctx, st)),
        tm_nid::CLOSE_TIMER => cont!(sync::close_timer(ctx, st)),
        sync_nid::GET_TIMER_TIME => cont!(sync::get_timer_time(ctx, st)),

        // --- SceVoice: no microphone, no session (see `vita::voice`) -----------
        voice_nid::INIT => cont!(voice::init(ctx, st)),
        voice_nid::END => cont!(voice::end(ctx, st)),
        voice_nid::START => cont!(voice::start(ctx, st)),
        voice_nid::STOP => cont!(voice::stop(ctx, st)),
        voice_nid::CREATE_PORT => cont!(voice::create_port(ctx, st)),
        voice_nid::DELETE_PORT => cont!(voice::delete_port(ctx, st)),
        voice_nid::CONNECT_IPORT_TO_OPORT => cont!(voice::connect(ctx, st)),
        voice_nid::DISCONNECT_IPORT_FROM_OPORT => cont!(voice::disconnect(ctx, st)),
        voice_nid::WRITE_TO_IPORT => cont!(voice::write_to_iport(ctx, st)),
        voice_nid::READ_FROM_OPORT => cont!(voice::read_from_oport(ctx, st)),
        voice_nid::GET_PORT_INFO => cont!(voice::get_port_info(ctx, st)),
        voice_nid::SET_MUTE_FLAG => cont!(voice::set_mute_flag(ctx, st)),
        voice_nid::SET_VOLUME => cont!(voice::set_volume(ctx, st)),
        voice_nid::GET_VOLUME => cont!(voice::get_volume(ctx, st)),
        voice_nid::GET_MUTE_FLAG => cont!(voice::get_mute_flag(ctx, st)),
        voice_nid::SET_MUTE_FLAG_ALL => cont!(voice::set_mute_flag_all(ctx, st)),
        voice_nid::GET_RESOURCE_INFO => cont!(voice::get_resource_info(ctx, st)),
        voice_nid::SET_PORT_ATTR => cont!(voice::set_port_attr(ctx, st)),
        voice_nid::RESET_PORT => cont!(voice::reset_port(ctx, st)),
        voice_nid::PAUSE_PORT => cont!(voice::pause_port(ctx, st)),

        // --- libkernel: clib string/mem, threads, process ----------------------
        lk_nid::CLIB_ABORT => libkernel::clib_abort(ctx, st),
        lk_nid::CLIB_LOOK_CTYPE_TABLE | lk_nid::LOOK_CTYPE_TABLE_SYSMEM => {
            cont!(libkernel::clib_look_ctype_table(ctx, st))
        }
        lk_nid::CLIB_PRINTF => cont!(libkernel::clib_printf(ctx, st)),
        lk_nid::CLIB_SNPRINTF | lk_nid::SNPRINTF_SYSMEM => {
            cont!(libkernel::clib_snprintf(ctx, st))
        }
        paf_nid::SNPRINTF => cont!(libkernel::clib_snprintf(ctx, st)),
        lk_nid::CLIB_VSNPRINTF | lk_nid::VSNPRINTF_SYSMEM => {
            cont!(libkernel::clib_vsnprintf(ctx, st))
        }
        paf_nid::VSNPRINTF => cont!(libkernel::clib_vsnprintf(ctx, st)),
        paf_nid::SHA1_INIT => cont!(libkernel::paf_sha1_init(ctx, st)),
        paf_nid::SHA1_UPDATE => cont!(libkernel::paf_sha1_update(ctx, st)),
        paf_nid::SHA1_RESULT => cont!(libkernel::paf_sha1_result(ctx, st)),
        lk_nid::CLIB_VPRINTF => cont!(libkernel::clib_vprintf(ctx, st)),
        lk_nid::CLIB_DPRINTF => cont!(libkernel::clib_dprintf(ctx, st)),
        lk_nid::CLIB_VDPRINTF => cont!(libkernel::clib_vdprintf(ctx, st)),
        // memmove shares memcpy's read-then-write impl (tolerates overlap).
        lk_nid::CLIB_MEMCPY
        | lk_nid::CLIB_MEMMOVE
        | lk_nid::CLIB_MEMCPY_SAFE
        | lk_nid::MEMCPY_SYSMEM
        | lk_nid::MEMMOVE_SYSMEM
        | paf_nid::MEMCPY
        | paf_nid::MEMMOVE
        | paf_nid::BCOPY => {
            cont!(libkernel::clib_memcpy(ctx, st))
        }
        lk_nid::STACK_CHK_FAIL | lk_nid::LIBSSP_STACK_CHK_FAIL => {
            libkernel::stack_chk_fail(ctx, st)
        }
        lk_nid::CLIB_MEMSET | lk_nid::MEMSET_SYSMEM | paf_nid::MEMSET => {
            cont!(libkernel::clib_memset(ctx, st))
        }
        paf_nid::BZERO => cont!(libkernel::paf_bzero(ctx, st)),
        dmac_nid::MEMCPY => cont!(libkernel::dmac_memcpy(ctx, st)),
        dmac_nid::MEMSET => cont!(libkernel::dmac_memset(ctx, st)),
        lk_nid::CLIB_MEMCMP | lk_nid::MEMCMP_SYSMEM | paf_nid::MEMCMP | paf_nid::BCMP => {
            cont!(libkernel::clib_memcmp(ctx, st))
        }
        lk_nid::CLIB_STRNLEN => cont!(libkernel::clib_strnlen(ctx, st)),
        lk_nid::STRNLEN_SYSMEM => cont!(libkernel::clib_strnlen(ctx, st)),
        paf_nid::STRLEN => cont!(libkernel::paf_strlen(ctx, st)),
        lk_nid::STRLEN_SYSMEM => cont!(libkernel::paf_strlen(ctx, st)),
        paf_nid::STRCASECMP => cont!(libkernel::paf_strcasecmp(ctx, st)),
        lk_nid::CLIB_STRNCPY => cont!(libkernel::clib_strncpy(ctx, st)),
        paf_nid::STRNCPY => cont!(libkernel::clib_strncpy(ctx, st)),
        lk_nid::STRNCPY_SYSMEM => cont!(libkernel::clib_strncpy(ctx, st)),
        lk_nid::CLIB_STRNCMP => cont!(libkernel::clib_strncmp(ctx, st)),
        paf_nid::STRNCMP => cont!(libkernel::clib_strncmp(ctx, st)),
        lk_nid::CLIB_STRCMP => cont!(libkernel::clib_strcmp(ctx, st)),
        paf_nid::STRCMP => cont!(libkernel::clib_strcmp(ctx, st)),
        lk_nid::STRCMP_SYSMEM => cont!(libkernel::clib_strcmp(ctx, st)),
        lk_nid::STRNCMP_SYSMEM => cont!(libkernel::clib_strncmp(ctx, st)),
        lk_nid::CLIB_STRRCHR => cont!(libkernel::clib_strrchr(ctx, st)),
        paf_nid::STRRCHR => cont!(libkernel::clib_strrchr(ctx, st)),
        lk_nid::CLIB_STRNCASECMP => cont!(libkernel::clib_strncasecmp(ctx, st)),
        paf_nid::STRNCASECMP => cont!(libkernel::clib_strncasecmp(ctx, st)),
        lk_nid::CLIB_STRNCAT | lk_nid::STRNCAT_LIBC | lk_nid::STRNCAT_SYSMEM => {
            cont!(libkernel::clib_strncat(ctx, st))
        }
        lk_nid::CLIB_STRLCPY => cont!(libkernel::clib_strlcpy(ctx, st)),
        lk_nid::CLIB_STRLCAT => cont!(libkernel::clib_strlcat(ctx, st)),
        lk_nid::CLIB_STRTOLL | lk_nid::STRTOLL_SYSMEM => {
            libkernel::clib_strtoll(ctx, st)
        }
        lk_nid::STRTOL_SYSMEM => libkernel::sysmem_strtol(ctx, st),
        lk_nid::STRTOUL_SYSMEM => libkernel::sysmem_strtoul(ctx, st),
        lk_nid::CLIB_STRCHR => cont!(libkernel::clib_strchr(ctx, st)),
        paf_nid::STRCHR => cont!(libkernel::clib_strchr(ctx, st)),
        lk_nid::STRCHR_SYSMEM => cont!(libkernel::clib_strchr(ctx, st)),
        lk_nid::MEMCHR_SYSMEM => cont!(libkernel::clib_memchr(ctx, st)),
        lk_nid::CLIB_STRSTR => cont!(libkernel::clib_strstr(ctx, st)),
        lk_nid::STRSTR_SYSMEM => cont!(libkernel::clib_strstr(ctx, st)),
        lk_nid::CLIB_MEMCHR => cont!(libkernel::clib_memchr(ctx, st)),
        paf_nid::MEMCHR => cont!(libkernel::clib_memchr(ctx, st)),
        lk_nid::CLIB_TOLOWER => cont!(libkernel::clib_tolower(ctx, st)),
        lk_nid::TOLOWER_SYSMEM => cont!(libkernel::sysmem_tolower(ctx, st)),
        lk_nid::CLIB_TOUPPER => cont!(libkernel::clib_toupper(ctx, st)),
        lk_nid::TOUPPER_SYSMEM => cont!(libkernel::sysmem_toupper(ctx, st)),
        lk_nid::CLIB_MSPACE_CREATE => cont!(libkernel::clib_mspace_create(ctx, st)),
        lk_nid::CLIB_MSPACE_DESTROY => cont!(libkernel::clib_mspace_destroy(ctx, st)),
        lk_nid::CLIB_MSPACE_MALLOC => cont!(libkernel::clib_mspace_malloc(ctx, st)),
        lk_nid::CLIB_MSPACE_MEMALIGN => cont!(libkernel::clib_mspace_memalign(ctx, st)),
        lk_nid::CLIB_MSPACE_FREE => cont!(libkernel::clib_mspace_free(ctx, st)),
        lk_nid::CLIB_MSPACE_CALLOC => cont!(libkernel::clib_mspace_calloc(ctx, st)),
        lk_nid::CLIB_MSPACE_REALLOC => cont!(libkernel::clib_mspace_realloc(ctx, st)),
        lk_nid::CLIB_MSPACE_REALLOCALIGN => {
            cont!(libkernel::clib_mspace_reallocalign(ctx, st))
        }
        lk_nid::CLIB_MSPACE_MALLOC_USABLE_SIZE => {
            cont!(libkernel::clib_mspace_malloc_usable_size(ctx, st))
        }
        lk_nid::CLIB_MSPACE_IS_HEAP_EMPTY => {
            cont!(libkernel::clib_mspace_is_heap_empty(ctx, st))
        }
        lk_nid::CLIB_MSPACE_MALLOC_STATS | lk_nid::CLIB_MSPACE_MALLOC_STATS_FAST => {
            cont!(libkernel::clib_mspace_malloc_stats(ctx, st))
        }
        lk_nid::CREATE_THREAD => cont!(libkernel::create_thread(ctx, st)),
        lk_nid::START_THREAD | lk_nid::START_THREAD_UNDERSCORE => libkernel::start_thread(ctx, st),
        // Join can block under the preemptive scheduler.
        // ...CB is the same join with callback delivery; see `WAIT_SEMA_CB` above.
        lk_nid::WAIT_THREAD_END
        | lk_nid::WAIT_THREAD_END_CB
        | lk_nid::WAIT_THREAD_END_UNDERSCORE
        | lk_nid::WAIT_THREAD_END_CB_UNDERSCORE => libkernel::wait_thread_end(ctx, st),
        lk_nid::GET_THREAD_ID => cont!(libkernel::get_thread_id(ctx, st)),
        lk_nid::GET_THREAD_EXIT_STATUS => cont!(libkernel::get_thread_exit_status(ctx, st)),
        lk_nid::GET_TLS_ADDR => cont!(libkernel::get_tls_addr(ctx, st)),
        lk_nid::GET_EVENT_FLAG_INFO => sync::get_event_flag_info(ctx, st),
        lk_nid::CREATE_MSG_PIPE => cont!(libkernel::msg_pipe_create(ctx, st)),
        tm_nid::DELETE_MSG_PIPE => cont!(libkernel::msg_pipe_delete(ctx, st)),
        tm_nid::CLOSE_MSG_PIPE => cont!(libkernel::msg_pipe_close(ctx, st)),
        tm_nid::OPEN_MSG_PIPE => cont!(libkernel::msg_pipe_open(ctx, st)),
        lk_nid::CANCEL_MSG_PIPE => cont!(libkernel::msg_pipe_cancel(ctx, st)),
        lk_nid::GET_MSG_PIPE_INFO => cont!(libkernel::msg_pipe_info(ctx, st)),
        lk_nid::BACKTRACE_SELF => cont!(libkernel::backtrace_self(ctx, st)),
        lk_nid::BACKTRACE => cont!(libkernel::backtrace(ctx, st)),
        lk_nid::BACKTRACE_UNDERSCORE => cont!(libkernel::backtrace_underscore(ctx, st)),
        // --- SceCoredump: the crash-handler registration (handlers in `services`).
        // The handler is recorded, never invoked (see `vita::services`): no
        // coredump is ever taken here, so the user-data append always reports that
        // no capture is active.
        cd_nid::REGISTER_COREDUMP_HANDLER => cont!(services::coredump::register_coredump_handler(ctx, st)),
        cd_nid::UNREGISTER_COREDUMP_HANDLER => cont!(services::coredump::unregister_coredump_handler(ctx, st)),
        cd_nid::WRITE_USER_DATA => cont!(services::coredump::write_user_data(ctx, st)),
        lk_nid::GET_RW_LOCK_INFO => cont!(sync::get_rwlock_info(ctx, st)),
        lk_nid::SEND_MSG_PIPE | lk_nid::SEND_MSG_PIPE_CB | lk_nid::TRY_SEND_MSG_PIPE => {
            cont!(libkernel::msg_pipe_send(ctx, st))
        }
        lk_nid::RECEIVE_MSG_PIPE | lk_nid::RECEIVE_MSG_PIPE_CB => {
            libkernel::msg_pipe_receive(ctx, st, false)
        }
        lk_nid::TRY_RECEIVE_MSG_PIPE => libkernel::msg_pipe_receive(ctx, st, true),
        lk_nid::SEND_MSG_PIPE_VECTOR
        | lk_nid::SEND_MSG_PIPE_VECTOR_CB
        | lk_nid::TRY_SEND_MSG_PIPE_VECTOR => cont!(libkernel::msg_pipe_send_vector(ctx, st)),
        lk_nid::RECEIVE_MSG_PIPE_VECTOR | lk_nid::RECEIVE_MSG_PIPE_VECTOR_CB => {
            libkernel::msg_pipe_receive_vector(ctx, st, false)
        }
        lk_nid::TRY_RECEIVE_MSG_PIPE_VECTOR => {
            libkernel::msg_pipe_receive_vector(ctx, st, true)
        }
        lk_nid::GET_THREAD_TLS_ADDR => cont!(libkernel::get_thread_tls_addr(ctx, st)),
        lk_nid::GET_RANDOM_NUMBER => cont!(libkernel::get_random_number(ctx, st)),
        lk_nid::GET_RANDOM_NUMBER_UNDERSCORE => {
            cont!(libkernel::get_random_number_underscore(ctx, st))
        }
        lk_nid::GET_PROCESS_TIME => libkernel::get_process_time(ctx, st),
        lk_nid::GET_PROCESS_TIME_WIDE => libkernel::get_process_time_wide(ctx, st),
        // _sceKernelExitProcessForUser is the raw user export of
        // the same termination (psp2/kernel/processmgr.h lines
        // 104-112): it does not return, so it shares this arm.
        lk_nid::EXIT_PROCESS | pm_nid::EXIT_PROCESS_FOR_USER => {
            // r0 (exit code) is left as the guest set it; any exit is a clean stop.
            libkernel::trace_exit(ctx, st);
            SvcOutcome::Halt
        }

        // --- threadmgr: delay, exit, process id --------------------------------
        // A real timed sleep: parks under the preemptive scheduler (see the handler).
        // ...CB is the same sleep with callback delivery; see `WAIT_SEMA_CB` above.
        tm_nid::DELAY_THREAD | tm_nid::DELAY_THREAD_CB => threadmgr::delay_thread(ctx, st),
        // A thread ending itself: just this thread under the preemptive scheduler;
        // a whole-run stop in single-thread-of-control bring-up (only main reaches
        // here there - workers return normally instead).
        tm_nid::EXIT_THREAD | tm_nid::EXIT_DELETE_THREAD => {
            if st.is_preemptive() {
                threadmgr::exit_thread(ctx, st)
            } else {
                SvcOutcome::Halt
            }
        }
        tm_nid::REGISTER_THREAD_EVENT_HANDLER => threadmgr::register_thread_event_handler(ctx, st),
        tm_nid::REGISTER_THREAD_EVENT_HANDLER_UNDERSCORE => {
            threadmgr::register_thread_event_handler_underscore(ctx, st)
        }
        at_nid::ADD_AND_GET_16 => libkernel::atomic(ctx, libkernel::AtomicOp::AddAndGet, 16),
        at_nid::ADD_AND_GET_32 => libkernel::atomic(ctx, libkernel::AtomicOp::AddAndGet, 32),
        at_nid::ADD_AND_GET_8 => libkernel::atomic(ctx, libkernel::AtomicOp::AddAndGet, 8),
        at_nid::ADD_UNLESS_16 => libkernel::atomic(ctx, libkernel::AtomicOp::AddUnless, 16),
        at_nid::ADD_UNLESS_32 => libkernel::atomic(ctx, libkernel::AtomicOp::AddUnless, 32),
        at_nid::ADD_UNLESS_8 => libkernel::atomic(ctx, libkernel::AtomicOp::AddUnless, 8),
        at_nid::AND_AND_GET_16 => libkernel::atomic(ctx, libkernel::AtomicOp::AndAndGet, 16),
        at_nid::AND_AND_GET_32 => libkernel::atomic(ctx, libkernel::AtomicOp::AndAndGet, 32),
        at_nid::AND_AND_GET_8 => libkernel::atomic(ctx, libkernel::AtomicOp::AndAndGet, 8),
        at_nid::CLEAR_AND_GET_16 => libkernel::atomic(ctx, libkernel::AtomicOp::ClearAndGet, 16),
        at_nid::CLEAR_AND_GET_32 => libkernel::atomic(ctx, libkernel::AtomicOp::ClearAndGet, 32),
        at_nid::CLEAR_AND_GET_8 => libkernel::atomic(ctx, libkernel::AtomicOp::ClearAndGet, 8),
        at_nid::CLEAR_MASK_16 => libkernel::atomic(ctx, libkernel::AtomicOp::ClearMask, 16),
        at_nid::CLEAR_MASK_32 => libkernel::atomic(ctx, libkernel::AtomicOp::ClearMask, 32),
        at_nid::CLEAR_MASK_8 => libkernel::atomic(ctx, libkernel::AtomicOp::ClearMask, 8),
        at_nid::COMPARE_AND_SET_16 => libkernel::atomic(ctx, libkernel::AtomicOp::CompareAndSet, 16),
        at_nid::COMPARE_AND_SET_32 => libkernel::atomic(ctx, libkernel::AtomicOp::CompareAndSet, 32),
        at_nid::COMPARE_AND_SET_8 => libkernel::atomic(ctx, libkernel::AtomicOp::CompareAndSet, 8),
        at_nid::GET_AND_ADD_16 => libkernel::atomic(ctx, libkernel::AtomicOp::GetAndAdd, 16),
        at_nid::GET_AND_ADD_32 => libkernel::atomic(ctx, libkernel::AtomicOp::GetAndAdd, 32),
        at_nid::GET_AND_ADD_8 => libkernel::atomic(ctx, libkernel::AtomicOp::GetAndAdd, 8),
        at_nid::GET_AND_AND_16 => libkernel::atomic(ctx, libkernel::AtomicOp::GetAndAnd, 16),
        at_nid::GET_AND_AND_32 => libkernel::atomic(ctx, libkernel::AtomicOp::GetAndAnd, 32),
        at_nid::GET_AND_AND_8 => libkernel::atomic(ctx, libkernel::AtomicOp::GetAndAnd, 8),
        at_nid::GET_AND_CLEAR_16 => libkernel::atomic(ctx, libkernel::AtomicOp::GetAndClear, 16),
        at_nid::GET_AND_CLEAR_32 => libkernel::atomic(ctx, libkernel::AtomicOp::GetAndClear, 32),
        at_nid::GET_AND_CLEAR_8 => libkernel::atomic(ctx, libkernel::AtomicOp::GetAndClear, 8),
        at_nid::GET_AND_OR_16 => libkernel::atomic(ctx, libkernel::AtomicOp::GetAndOr, 16),
        at_nid::GET_AND_OR_32 => libkernel::atomic(ctx, libkernel::AtomicOp::GetAndOr, 32),
        at_nid::GET_AND_OR_8 => libkernel::atomic(ctx, libkernel::AtomicOp::GetAndOr, 8),
        at_nid::GET_AND_SET_16 => libkernel::atomic(ctx, libkernel::AtomicOp::GetAndSet, 16),
        at_nid::GET_AND_SET_32 => libkernel::atomic(ctx, libkernel::AtomicOp::GetAndSet, 32),
        at_nid::GET_AND_SET_8 => libkernel::atomic(ctx, libkernel::AtomicOp::GetAndSet, 8),
        at_nid::GET_AND_SUB_16 => libkernel::atomic(ctx, libkernel::AtomicOp::GetAndSub, 16),
        at_nid::GET_AND_SUB_32 => libkernel::atomic(ctx, libkernel::AtomicOp::GetAndSub, 32),
        at_nid::GET_AND_SUB_8 => libkernel::atomic(ctx, libkernel::AtomicOp::GetAndSub, 8),
        at_nid::GET_AND_XOR_16 => libkernel::atomic(ctx, libkernel::AtomicOp::GetAndXor, 16),
        at_nid::GET_AND_XOR_32 => libkernel::atomic(ctx, libkernel::AtomicOp::GetAndXor, 32),
        at_nid::GET_AND_XOR_8 => libkernel::atomic(ctx, libkernel::AtomicOp::GetAndXor, 8),
        at_nid::OR_AND_GET_16 => libkernel::atomic(ctx, libkernel::AtomicOp::OrAndGet, 16),
        at_nid::OR_AND_GET_32 => libkernel::atomic(ctx, libkernel::AtomicOp::OrAndGet, 32),
        at_nid::OR_AND_GET_8 => libkernel::atomic(ctx, libkernel::AtomicOp::OrAndGet, 8),
        at_nid::SET_16 => libkernel::atomic(ctx, libkernel::AtomicOp::Set, 16),
        at_nid::SET_32 => libkernel::atomic(ctx, libkernel::AtomicOp::Set, 32),
        at_nid::SET_8 => libkernel::atomic(ctx, libkernel::AtomicOp::Set, 8),
        at_nid::SUB_AND_GET_16 => libkernel::atomic(ctx, libkernel::AtomicOp::SubAndGet, 16),
        at_nid::SUB_AND_GET_32 => libkernel::atomic(ctx, libkernel::AtomicOp::SubAndGet, 32),
        at_nid::SUB_AND_GET_8 => libkernel::atomic(ctx, libkernel::AtomicOp::SubAndGet, 8),
        at_nid::XOR_AND_GET_16 => libkernel::atomic(ctx, libkernel::AtomicOp::XorAndGet, 16),
        at_nid::XOR_AND_GET_32 => libkernel::atomic(ctx, libkernel::AtomicOp::XorAndGet, 32),
        at_nid::XOR_AND_GET_8 => libkernel::atomic(ctx, libkernel::AtomicOp::XorAndGet, 8),
        tm_nid::UNREGISTER_THREAD_EVENT_HANDLER => cont!(threadmgr::unregister_thread_event_handler(ctx, st)),
        tm_nid::DELETE_THREAD => cont!(threadmgr::delete_thread(ctx, st)),
        tm_nid::GET_PROCESS_ID => cont!(threadmgr::get_process_id(ctx, st)),
        tm_nid::GET_THREAD_CURRENT_PRIORITY | tm_nid::GET_THREAD_CURRENT_PRIORITY_LIBKERNEL => {
            cont!(threadmgr::get_thread_current_priority(ctx, st))
        }
        tm_nid::CHANGE_THREAD_CPU_AFFINITY_MASK => {
            cont!(threadmgr::change_thread_cpu_affinity_mask(ctx, st))
        }
        tm_nid::GET_THREAD_CPU_AFFINITY_MASK
        | tm_nid::GET_THREAD_CPU_AFFINITY_MASK2
        | tm_nid::GET_THREAD_CPU_AFFINITY_MASK_UNDERSCORE => {
            cont!(threadmgr::get_thread_cpu_affinity_mask(ctx, st))
        }
        // Close releases a reference, not the object - see `sync::close_sema`.
        tm_nid::CLOSE_SEMA => cont!(sync::close_sema(ctx, st)),
        tm_nid::CLOSE_EVENT_FLAG => cont!(sync::close_event_flag(ctx, st)),
        tm_nid::CHANGE_THREAD_VFP_EXCEPTION => cont!(threadmgr::change_thread_vfp_exception(ctx, st)),
        sync_nid::CREATE_SIMPLE_EVENT => cont!(sync::create_simple_event(ctx, st)),
        sync_nid::DELETE_SIMPLE_EVENT => cont!(sync::delete_simple_event(ctx, st)),
        sync_nid::SET_EVENT => cont!(sync::set_event(ctx, st)),
        sync_nid::WAIT_EVENT | sync_nid::WAIT_EVENT_CB => sync::wait_event(ctx, st),
        sync_nid::POLL_EVENT => cont!(sync::poll_event(ctx, st)),
        tm_nid::CHECK_CALLBACK => threadmgr::check_callback(ctx, st),
        tm_nid::CREATE_CALLBACK => cont!(threadmgr::create_callback(ctx, st)),
        tm_nid::CLEAR_EVENT => cont!(sync::clear_event(ctx, st)),
        tm_nid::DELETE_CALLBACK => cont!(threadmgr::delete_callback(ctx, st)),
        tm_nid::NOTIFY_CALLBACK => cont!(threadmgr::notify_callback(ctx, st)),
        tm_nid::CANCEL_CALLBACK => cont!(threadmgr::cancel_callback(ctx, st)),
        tm_nid::GET_CALLBACK_COUNT => cont!(threadmgr::get_callback_count(ctx, st)),
        tm_nid::GET_CALLBACK_INFO => cont!(threadmgr::get_callback_info(ctx, st)),
        display_nid::REGISTER_VBLANK_START_CALLBACK => {
            let uid = ctx.arg(0) as i32;
            ctx.ret(threadmgr::vblank_start_callback_raw(st, uid, true) as u32);
            SvcOutcome::Continue
        }
        display_nid::UNREGISTER_VBLANK_START_CALLBACK => {
            let uid = ctx.arg(0) as i32;
            ctx.ret(threadmgr::vblank_start_callback_raw(st, uid, false) as u32);
            SvcOutcome::Continue
        }

        // --- net: BSD sockets, modelled OFFLINE (see `vita::net`) ---------------
        // --- SceMotion: host sensor state. The two sampling switches are real
        // state because the getter reads them back; the poses are what "at rest" is.
        sv_nid::MOTION_GET_SENSOR_STATE => cont!(services::motion::motion_get_sensor_state(ctx, st)),
        sv_nid::MOTION_START_SAMPLING => cont!(services::motion::motion_sampling_set(ctx, st, true)),
        sv_nid::MOTION_STOP_SAMPLING => cont!(services::motion::motion_sampling_set(ctx, st, false)),
        sv_nid::MOTION_GET_BASIC_ORIENTATION => cont!(services::motion::motion_get_basic_orientation(ctx, st)),
        sv_nid::MOTION_GET_DEVICE_LOCATION => cont!(services::motion::motion_get_device_location(ctx, st)),
        sv_nid::MOTION_GET_GYRO_BIAS_CORRECTION => cont!(services::motion::motion_get_gyro_bias(ctx, st)),
        sv_nid::MOTION_SET_GYRO_BIAS_CORRECTION => cont!(services::motion::motion_set_gyro_bias(ctx, st)),
        sv_nid::MOTION_GET_MAGNETOMETER_STATE => {
            cont!(services::motion::motion_get_magnetometer_state(ctx, st))
        }
        sv_nid::MOTION_MAGNETOMETER_ON => cont!(services::motion::motion_magnetometer_set(ctx, st, true)),
        sv_nid::MOTION_MAGNETOMETER_OFF => cont!(services::motion::motion_magnetometer_set(ctx, st, false)),
        sv_nid::MOTION_RESET => cont!(services::motion::motion_reset(ctx, st)),
        sv_nid::MOTION_SET_ANGLE_THRESHOLD => cont!(services::motion::motion_set_angle_threshold(ctx, st)),
        sv_nid::MOTION_GET_ANGLE_THRESHOLD => cont!(services::motion::motion_get_angle_threshold(ctx, st)),
        sv_nid::APP_MGR_GET_BUDGET_INFO => cont!(services::appmgr::app_mgr_get_budget_info(ctx, st)),
        sv_nid::SHARED_FB_OPEN => cont!(services::shared_fb::shared_fb_open(ctx, st)),
        sv_nid::SHARED_FB_BEGIN | sv_nid::SHARED_FB_GET_INFO => cont!(services::shared_fb::shared_fb_info(ctx, st)),
        // The shared framebuffer's End IS the title's present: it is what
        // `sceGxmDisplayQueueAddEntry` is to a title that owns its buffers, so it
        // closes the frame the same way (the scheduler's frame boundary, the clock's
        // per-frame top-up, the input script's frame count). Without it a SceSharedFb title
        // never flips: it runs unpaced, and a frame-bounded run never ends.
        sv_nid::SHARED_FB_END => {
            services::shared_fb::shared_fb_end(ctx, st);
            SvcOutcome::Flip
        }
        sv_nid::SHARED_FB_CLOSE => cont!(services::shared_fb::shared_fb_close(ctx, st)),
        sv_nid::POWER_SET_ARM_CLOCK => cont!(services::power::power_set_clock(ctx, st, 0)),
        sv_nid::POWER_SET_BUS_CLOCK => cont!(services::power::power_set_clock(ctx, st, 1)),
        sv_nid::POWER_SET_GPU_CLOCK => cont!(services::power::power_set_clock(ctx, st, 2)),
        sv_nid::POWER_SET_GPU_XBAR_CLOCK => cont!(services::power::power_set_clock(ctx, st, 3)),
        sv_nid::POWER_GET_ARM_CLOCK => cont!(services::power::power_get_clock(ctx, st, 0)),
        sv_nid::POWER_IS_POWER_ONLINE => cont!(services::power::power_query(ctx, st, 0)),
        sv_nid::POWER_IS_BATTERY_EXIST => cont!(services::power::power_query(ctx, st, 1)),
        sv_nid::POWER_IS_BATTERY_CHARGING => cont!(services::power::power_query(ctx, st, 2)),
        sv_nid::POWER_IS_LOW_BATTERY => cont!(services::power::power_query(ctx, st, 3)),
        sv_nid::POWER_IS_SUSPEND_REQUIRED => cont!(services::power::power_query(ctx, st, 4)),
        sv_nid::POWER_GET_BATTERY_LIFE_PERCENT => cont!(services::power::power_query(ctx, st, 5)),
        sv_nid::POWER_GET_BATTERY_TEMP => cont!(services::power::power_query(ctx, st, 6)),
        sv_nid::POWER_GET_BATTERY_VOLT => cont!(services::power::power_query(ctx, st, 7)),
        sv_nid::POWER_GET_BATTERY_REMAIN_CAPACITY => cont!(services::power::power_query(ctx, st, 8)),
        sv_nid::POWER_GET_BATTERY_FULL_CAPACITY => cont!(services::power::power_query(ctx, st, 9)),
        sv_nid::POWER_SET_USING_WIRELESS => cont!(services::power::power_using_wireless(ctx, st, true)),
        sv_nid::POWER_GET_USING_WIRELESS => cont!(services::power::power_using_wireless(ctx, st, false)),
        sv_nid::POWER_REQUEST_DISPLAY_ON => cont!(services::power::power_request_display_on(ctx, st)),
        sv_nid::POWER_REQUEST_DISPLAY_OFF => cont!(services::power::power_request_display_off(ctx, st)),
        sv_nid::POWER_REQUEST_COLD_RESET => cont!(services::power::power_request_cold_reset(ctx, st)),
        sv_nid::POWER_REQUEST_STANDBY => cont!(services::power::power_request_standby(ctx, st)),
        sv_nid::POWER_REQUEST_SUSPEND => cont!(services::power::power_request_suspend(ctx, st)),
        sv_nid::POWER_GET_BUS_CLOCK => cont!(services::power::power_get_clock(ctx, st, 1)),
        sv_nid::POWER_GET_GPU_CLOCK => cont!(services::power::power_get_clock(ctx, st, 2)),
        sv_nid::POWER_GET_GPU_XBAR_CLOCK => cont!(services::power::power_get_clock(ctx, st, 3)),

        // --- SceLibXml (DOM): a real parser over a host-side node arena. See
        // `sce_xml` for how the C++ object layouts were established and why the
        // node ids are global.
        xml_nid::MEM_ALLOCATOR_CTOR => cont!(sce_xml::mem_allocator_ctor(ctx, st)),
        xml_nid::MEM_ALLOCATOR_DTOR => cont!(sce_xml::mem_allocator_dtor(ctx, st)),
        xml_nid::INITIALIZER_CTOR => cont!(sce_xml::initializer_ctor(ctx, st)),
        xml_nid::INITIALIZER_DTOR => cont!(sce_xml::initializer_dtor(ctx, st)),
        xml_nid::INITIALIZER_INITIALIZE => cont!(sce_xml::initializer_initialize(ctx, st)),
        xml_nid::BUILDER_CTOR => cont!(sce_xml::builder_ctor(ctx, st)),
        xml_nid::BUILDER_DTOR => cont!(sce_xml::builder_dtor(ctx, st)),
        xml_nid::BUILDER_INITIALIZE => cont!(sce_xml::builder_initialize(ctx, st)),
        xml_nid::BUILDER_GET_DOCUMENT => cont!(sce_xml::builder_get_document(ctx, st)),
        // The three parser switches share one body; see there for what each would have
        // changed and why none of them changes anything here.
        xml_nid::BUILDER_SET_RESOLVE_ENTITY
        | xml_nid::BUILDER_SET_SKIP_IGNORABLE_TEXT
        | xml_nid::BUILDER_SET_SKIP_IGNORABLE_WHITESPACE => {
            cont!(sce_xml::builder_set_flag(ctx, st))
        }
        xml_nid::BUILDER_PARSE => cont!(sce_xml::builder_parse(ctx, st)),
        xml_nid::DOCUMENT_DTOR => cont!(sce_xml::document_dtor(ctx, st)),
        xml_nid::DOCUMENT_GET_ROOT => cont!(sce_xml::document_get_root(ctx, st)),
        xml_nid::DOCUMENT_GET_FIRST_CHILD => cont!(sce_xml::document_get_first_child(ctx, st)),
        xml_nid::DOCUMENT_GET_SIBLING => cont!(sce_xml::document_get_sibling(ctx, st)),
        xml_nid::DOCUMENT_GET_FIRST_ATTR => cont!(sce_xml::document_get_first_attr(ctx, st)),
        xml_nid::DOCUMENT_GET_NODE_NAME => cont!(sce_xml::document_get_node_name(ctx, st)),
        xml_nid::DOCUMENT_GET_NODE_TYPE => cont!(sce_xml::document_get_node_type(ctx, st)),
        xml_nid::DOCUMENT_GET_TEXT => cont!(sce_xml::document_get_text(ctx, st)),
        xml_nid::NODE_CTOR => cont!(sce_xml::node_ctor(ctx, st)),
        xml_nid::NODE_DTOR => cont!(sce_xml::node_dtor(ctx, st)),
        xml_nid::NODE_GET_NODE_NAME => cont!(sce_xml::node_get_node_name(ctx, st)),
        xml_nid::NODE_GET_NODE_VALUE => cont!(sce_xml::node_get_node_value(ctx, st)),
        xml_nid::STRING_CTOR => cont!(sce_xml::string_ctor(ctx, st)),

        // --- ScePgf: the PSP-compatible font API, on the same engine as ScePvf.
        pgf_nid::NEW_LIB => cont!(pgf::new_lib(ctx, st)),
        pgf_nid::DONE_LIB => cont!(pgf::done_lib(ctx, st)),
        pgf_nid::OPEN => cont!(pgf::open(ctx, st)),
        pgf_nid::OPEN_USER_MEMORY => cont!(pgf::open_user_memory(ctx, st)),
        pgf_nid::CLOSE => cont!(pgf::close(ctx, st)),
        pgf_nid::GET_CHAR_INFO => cont!(pgf::get_char_info(ctx, st)),
        pgf_nid::GET_FONT_INFO => cont!(pgf::get_font_info(ctx, st)),
        pgf_nid::GET_CHAR_GLYPH_IMAGE => cont!(pgf::get_char_glyph_image(ctx, st)),
        pgf_nid::SET_RESOLUTION => cont!(pgf::set_resolution(ctx, st)),
        pgf_nid::PIXEL_TO_POINT_H => cont!(pgf::pixel_to_point_h(ctx, st)),
        pgf_nid::PIXEL_TO_POINT_V => cont!(pgf::pixel_to_point_v(ctx, st)),
        pgf_nid::POINT_TO_PIXEL_H => cont!(pgf::point_to_pixel_h(ctx, st)),
        pgf_nid::POINT_TO_PIXEL_V => cont!(pgf::point_to_pixel_v(ctx, st)),
        pgf_nid::SET_ALT_CHARACTER_CODE => cont!(pgf::set_alt_character_code(ctx, st)),

        // --- SceAudioIn: the microphone, muted. `Input` PARKS for the grain it
        // reports, so a capture loop runs at the input's rate instead of spinning.
        audioin_nid::OPEN_PORT => cont!(audioin::in_open_port(ctx, st)),
        audioin_nid::OPEN_PORT_FOR_DIAG => cont!(audioin::in_open_port_for_diag(ctx, st)),
        audioin_nid::RELEASE_PORT => cont!(audioin::in_release_port(ctx, st)),
        audioin_nid::INPUT | audioin_nid::INPUT_WITH_INPUT_DEVICE_STATE => {
            audioin::in_input(ctx, st)
        }
        audioin_nid::GET_ADOPT => cont!(audioin::in_get_adopt(ctx, st)),
        audioin_nid::GET_STATUS => audioin::in_get_status(ctx, st),
        audioin_nid::GET_MIC_GAIN => cont!(audioin::in_get_mic_gain(ctx, st)),
        audioin_nid::SET_MIC_GAIN => cont!(audioin::in_set_mic_gain(ctx, st)),
        audioin_nid::GET_INPUT => cont!(audioin::in_get_input(ctx, st)),
        audioin_nid::SELECT_INPUT => cont!(audioin::in_select_input(ctx, st)),

        // --- SceLiveAreaUtil: the gate the title's own package declares. -----------
        livearea_nid::GET_FRAME_REVISION => cont!(livearea::get_frame_revision(ctx, st)),
        livearea_nid::GET_FRAME_USER_DATA => cont!(livearea::get_frame_user_data(ctx, st)),
        livearea_nid::GET_REVISION => cont!(livearea::get_revision(ctx, st)),
        livearea_nid::REPLACE_ALL_SYNC => cont!(livearea::replace_all_sync(ctx, st)),
        livearea_nid::ENABLE_BG_APP_MODE => cont!(livearea::enable_bg_app_mode(ctx, st)),
        livearea_nid::REPLACE_ALL_FOR_TITLE_SYNC => {
            cont!(livearea::replace_all_for_title_sync(ctx, st))
        }

        // --- SceIme: the on-screen keyboard, typed from the host's keyboard (see `ime`). ----
        ime_nid::OPEN => cont!(ime::open(ctx, st)),
        ime_nid::UPDATE => cont!(ime::update(ctx, st)),
        ime_nid::CLOSE => cont!(ime::close(ctx, st)),
        ime_nid::SET_TEXT => cont!(ime::set_text(ctx, st)),
        ime_nid::SET_CARET => cont!(ime::set_caret(ctx, st)),
        ime_nid::SET_PREEDIT_GEOMETRY => cont!(ime::set_preedit_geometry(ctx, st)),
        // --- NpCommon / NpBasic / NpCommerce2 / Lookup / WordFilter / Near (see `np`). --------
        np_nid::NP_CMP_NP_ID => cont!(np::cmp_np_id(ctx, st)),
        np_nid::NP_SET_PLATFORM_TYPE => cont!(np::set_platform_type(ctx, st)),
        np_nid::NP_BASIC_GET_BLOCK_LIST_ENTRY_COUNT => cont!(np::basic_get_block_list_entry_count(ctx, st)),
        np_nid::NP_BASIC_GET_BLOCK_LIST_ENTRIES => cont!(np::basic_get_block_list_entries(ctx, st)),
        np_nid::NP_BASIC_GET_GAME_PRESENCE_OF_FRIEND => cont!(np::basic_get_game_presence_of_friend(ctx, st)),
        np_nid::NP_COMMERCE2_ABORT_REQ => cont!(np::commerce2_abort_req(ctx, st)),
        np_nid::NP_COMMERCE2_DESTROY_GET_PRODUCT_INFO_LIST_RESULT => {
            cont!(np::commerce2_destroy_product_info_list_result(ctx, st))
        }
        np_nid::NP_COMMERCE2_SHOW_PS_STORE_ICON => cont!(np::commerce2_show_ps_store_icon(ctx, st)),
        np_nid::NP_COMMERCE2_HIDE_PS_STORE_ICON => cont!(np::commerce2_hide_ps_store_icon(ctx, st)),

        // --- SceNpWebApi: the PSN web-API client (see `vita::np`) -----------------
        // Local bookkeeping is real; the send cannot reach the server signed out
        // and fails with the signed-out code, and the response queries answer
        // with that same failure.
        np_nid::NP_WEB_API_INITIALIZE => cont!(np::web_api_initialize(ctx, st)),
        np_nid::NP_WEB_API_TERMINATE => cont!(np::web_api_terminate(ctx, st)),
        np_nid::NP_WEB_API_CREATE_HANDLE => cont!(np::web_api_create_handle(ctx, st)),
        np_nid::NP_WEB_API_CREATE_REQUEST => cont!(np::web_api_create_request(ctx, st)),
        np_nid::NP_WEB_API_DELETE_REQUEST => cont!(np::web_api_delete_request(ctx, st)),
        np_nid::NP_WEB_API_ABORT_REQUEST => cont!(np::web_api_abort_request(ctx, st)),
        np_nid::NP_WEB_API_SEND_REQUEST => cont!(np::web_api_send_request(ctx, st)),
        np_nid::NP_WEB_API_GET_ERROR_CODE => cont!(np::web_api_get_error_code(ctx, st)),
        np_nid::NP_WEB_API_GET_HTTP_STATUS_CODE => {
            cont!(np::web_api_get_http_status_code(ctx, st))
        }
        np_nid::NP_WEB_API_GET_HTTP_RESPONSE_HEADER_VALUE => {
            cont!(np::web_api_get_http_response_header_value(ctx, st))
        }
        np_nid::NP_WEB_API_GET_HTTP_RESPONSE_HEADER_VALUE_LENGTH => {
            cont!(np::web_api_get_http_response_header_value_length(ctx, st))
        }
        np_nid::NP_WEB_API_READ_DATA => cont!(np::web_api_read_data(ctx, st)),
        np_nid::NP_WEB_API_SET_NP_TITLE_ID => cont!(np::web_api_set_np_title_id(ctx, st)),
        np_nid::NP_WEB_API_UTILITY_PARSE_NP_ID => {
            cont!(np::web_api_utility_parse_np_id(ctx, st))
        }
        np_nid::NP_WEB_API_CREATE_PUSH_EVENT_FILTER => {
            cont!(np::web_api_create_push_event_filter(ctx, st))
        }
        np_nid::NP_WEB_API_CREATE_SERVICE_PUSH_EVENT_FILTER => {
            cont!(np::web_api_create_service_push_event_filter(ctx, st))
        }
        np_nid::NP_WEB_API_DELETE_PUSH_EVENT_FILTER => {
            cont!(np::web_api_delete_push_event_filter(ctx, st))
        }
        np_nid::NP_WEB_API_REGISTER_PUSH_EVENT_CALLBACK => {
            cont!(np::web_api_register_push_event_callback(ctx, st))
        }
        np_nid::NP_WEB_API_UNREGISTER_PUSH_EVENT_CALLBACK => {
            cont!(np::web_api_unregister_push_event_callback(ctx, st))
        }
        np_nid::NP_WEB_API_REGISTER_SERVICE_PUSH_EVENT_CALLBACK => {
            cont!(np::web_api_register_service_push_event_callback(ctx, st))
        }
        np_nid::NP_WEB_API_UNREGISTER_SERVICE_PUSH_EVENT_CALLBACK => {
            cont!(np::web_api_unregister_service_push_event_callback(ctx, st))
        }
        np_nid::NP_WEB_API_CHECK_CALLBACK => cont!(np::web_api_check_callback(ctx, st)),
        sv_nid::NP_LOOKUP_INIT => cont!(np::community_init(ctx, st, np::Service::Lookup)),
        sv_nid::NP_LOOKUP_TERM => cont!(np::community_term(ctx, st, np::Service::Lookup)),
        sv_nid::NP_LOOKUP_CREATE_TITLE_CTX => cont!(np::community_create_ctx(ctx, st, np::Service::Lookup)),
        sv_nid::NP_LOOKUP_DELETE_TITLE_CTX => cont!(np::community_delete_ctx(ctx, st, np::Service::Lookup)),
        sv_nid::NP_LOOKUP_CREATE_REQUEST => cont!(np::community_create_req(ctx, st, np::Service::Lookup)),
        sv_nid::NP_LOOKUP_DELETE_REQUEST => cont!(np::community_delete_req(ctx, st, np::Service::Lookup)),
        np_nid::NP_LOOKUP_ABORT_REQUEST => cont!(np::community_abort_req(ctx, st, np::Service::Lookup)),
        np_nid::NP_LOOKUP_NP_ID | np_nid::NP_LOOKUP_USER_PROFILE => {
            cont!(np::community_sync_op(ctx, st, np::Service::Lookup))
        }
        sv_nid::NP_LOOKUP_NP_ID_ASYNC | sv_nid::NP_LOOKUP_USER_PROFILE_ASYNC => {
            cont!(np::community_async_op(ctx, st, np::Service::Lookup))
        }
        sv_nid::NP_LOOKUP_POLL_ASYNC | np_nid::NP_LOOKUP_WAIT_ASYNC => {
            cont!(np::community_completion(ctx, st, np::Service::Lookup))
        }
        np_nid::NP_WORD_FILTER_INIT => cont!(np::community_init(ctx, st, np::Service::WordFilter)),
        np_nid::NP_WORD_FILTER_TERM => cont!(np::community_term(ctx, st, np::Service::WordFilter)),
        np_nid::NP_WORD_FILTER_CREATE_TITLE_CTX => cont!(np::community_create_ctx(ctx, st, np::Service::WordFilter)),
        np_nid::NP_WORD_FILTER_DELETE_TITLE_CTX => cont!(np::community_delete_ctx(ctx, st, np::Service::WordFilter)),
        np_nid::NP_WORD_FILTER_CREATE_REQUEST => cont!(np::community_create_req(ctx, st, np::Service::WordFilter)),
        np_nid::NP_WORD_FILTER_DELETE_REQUEST => cont!(np::community_delete_req(ctx, st, np::Service::WordFilter)),
        np_nid::NP_WORD_FILTER_ABORT_REQUEST => cont!(np::community_abort_req(ctx, st, np::Service::WordFilter)),
        np_nid::NP_WORD_FILTER_SANITIZE_COMMENT_ASYNC => {
            cont!(np::community_async_op(ctx, st, np::Service::WordFilter))
        }
        np_nid::NP_WORD_FILTER_POLL_ASYNC | np_nid::NP_WORD_FILTER_WAIT_ASYNC => {
            cont!(np::community_completion(ctx, st, np::Service::WordFilter))
        }
        // --- SceNpWordFilter sync calls and SceNpBandwidthTest (see `vita::np`) -----------
        // The synchronous comment calls answer NO_LOGIN with the outputs untouched (no filter
        // list offline); the async censor follows the community async convention and completes
        // NO_LOGIN.
        np_nid::NP_WORD_FILTER_SANITIZE_COMMENT | np_nid::NP_WORD_FILTER_CENSOR_COMMENT => {
            cont!(np::word_filter_copy_comment(ctx, st))
        }
        np_nid::NP_WORD_FILTER_CENSOR_COMMENT_ASYNC => {
            cont!(np::community_async_op(ctx, st, np::Service::WordFilter))
        }
        np_nid::NP_WORD_FILTER_SET_TIMEOUT => cont!(np::word_filter_set_timeout(ctx, st)),
        np_nid::NP_BANDWIDTH_TEST_INIT_START => cont!(np::bandwidth_test_init_start(ctx, st)),
        np_nid::NP_BANDWIDTH_TEST_GET_STATUS => cont!(np::bandwidth_test_get_status(ctx, st)),
        np_nid::NP_BANDWIDTH_TEST_ABORT => cont!(np::bandwidth_test_abort(ctx, st)),
        np_nid::NP_BANDWIDTH_TEST_SHUTDOWN => cont!(np::bandwidth_test_shutdown(ctx, st)),
        np_nid::NEAR_INITIALIZE => cont!(np::near_initialize(ctx, st)),
        np_nid::NEAR_FINALIZE => cont!(np::near_finalize(ctx, st)),
        np_nid::NEAR_REFRESH => cont!(np::near_refresh(ctx, st)),
        np_nid::NEAR_SET_GIFT => cont!(np::near_set_gift(ctx, st)),
        np_nid::NEAR_GET_GIFT => cont!(np::near_get_gift(ctx, st)),
        np_nid::NEAR_DELETE_GIFT => cont!(np::near_delete_gift(ctx, st)),
        np_nid::NEAR_GET_DISCOVERED_GIFTS | np_nid::NEAR_GET_NEIGHBORS => cont!(np::near_empty_list(ctx, st)),
        np_nid::NEAR_GET_DISCOVERED_GIFT_INFO
        | np_nid::NEAR_GET_DISCOVERED_GIFT_SENDER
        | np_nid::NEAR_GET_DISCOVERED_GIFT_STATUS
        | np_nid::NEAR_OPEN_DISCOVERED_GIFT_IMAGE
        | np_nid::NEAR_READ_DISCOVERED_GIFT_IMAGE
        | np_nid::NEAR_CLOSE_DISCOVERED_GIFT_IMAGE
        | np_nid::NEAR_OPEN_RECEIVED_GIFT_DATA
        | np_nid::NEAR_READ_RECEIVED_GIFT_DATA
        | np_nid::NEAR_CLOSE_RECEIVED_GIFT_DATA => cont!(np::near_no_such_gift(ctx, st)),
        np_nid::NEAR_CONVERT_DISCOVERED_GIFT_PARAM => cont!(np::near_convert_discovered_gift_param(ctx, st)),
        np_nid::NEAR_DELETE_DISCOVERED_GIFT => cont!(np::near_delete_discovered_gift(ctx, st)),
        np_nid::NEAR_FINALIZE_AND_LAUNCH_NEAR_APP | np_nid::NEAR_LAUNCH_NEAR_APP_FOR_UPDATE => {
            cont!(np::near_finalize_and_launch(ctx, st))
        }
        np_nid::NEAR_GET_NEW_NEIGHBORS | np_nid::NEAR_GET_RECENT_NEIGHBORS => {
            cont!(np::near_empty_list(ctx, st))
        }
        np_nid::NEAR_GET_MY_STATUS | np_nid::NEAR_GET_LAST_NEIGHBOR_FOUND_DATE_TIME => {
            cont!(np::near_no_data(ctx, st))
        }
        np_nid::NEAR_LAUNCH_NEAR_APP_FOR_DOWNLOAD => {
            cont!(np::near_finalize_and_launch(ctx, st))
        }

        // --- SceLibJson: the C++ JSON library (handlers in `services`). The
        // objects live in guest memory; see the layout comment at the top of
        // the Json section in `services`.
        json_nid::MEM_ALLOCATOR_CTOR => cont!(services::json::json_mem_allocator_ctor(ctx, st)),
        json_nid::MEM_ALLOCATOR_DTOR => cont!(services::json::json_mem_allocator_dtor(ctx, st)),
        json_nid::MEM_ALLOCATOR_NOTIFY_ERROR => {
            cont!(services::json::json_mem_allocator_notify_error(ctx, st))
        }
        json_nid::INITIALIZER_CTOR => cont!(services::json::json_initializer_ctor(ctx, st)),
        json_nid::INITIALIZER_DTOR => cont!(services::json::json_initializer_dtor(ctx, st)),
        json_nid::INITIALIZER_INITIALIZE => cont!(services::json::json_initializer_initialize(ctx, st)),
        json_nid::INITIALIZER_TERMINATE => cont!(services::json::json_initializer_terminate(ctx, st)),
        json_nid::STRING_CTOR => cont!(services::json::json_string_ctor(ctx, st)),
        json_nid::STRING_CTOR_CSTR => cont!(services::json::json_string_ctor_cstr(ctx, st)),
        json_nid::STRING_DTOR => cont!(services::json::json_string_dtor(ctx, st)),
        json_nid::STRING_ASSIGN => cont!(services::json::json_string_assign(ctx, st)),
        json_nid::STRING_C_STR => cont!(services::json::json_string_c_str(ctx, st)),
        json_nid::STRING_LENGTH => cont!(services::json::json_string_length(ctx, st)),
        json_nid::STRING_SIZE => cont!(services::json::json_string_size(ctx, st)),
        json_nid::STRING_COMPARE_CSTR => cont!(services::json::json_string_compare(ctx, st)),
        json_nid::VALUE_CTOR => cont!(services::json::json_value_ctor(ctx, st)),
        json_nid::VALUE_CTOR_I64 => cont!(services::json::json_value_ctor_i64(ctx, st)),
        json_nid::VALUE_CTOR_STRING => cont!(services::json::json_value_ctor_string(ctx, st)),
        json_nid::VALUE_CTOR_ARRAY => cont!(services::json::json_value_ctor_array(ctx, st)),
        json_nid::VALUE_CTOR_OBJECT => cont!(services::json::json_value_ctor_object(ctx, st)),
        json_nid::VALUE_DTOR => cont!(services::json::json_value_dtor(ctx, st)),
        json_nid::VALUE_ASSIGN => cont!(services::json::json_value_assign(ctx, st)),
        json_nid::VALUE_CLEAR => cont!(services::json::json_value_clear(ctx, st)),
        json_nid::VALUE_SET_TYPE => cont!(services::json::json_value_set_type(ctx, st)),
        json_nid::VALUE_SET_OBJECT => cont!(services::json::json_value_set_object(ctx, st)),
        json_nid::VALUE_SET_NULL_ACCESS_CALLBACK => {
            cont!(services::json::json_value_set_null_access_callback(ctx, st))
        }
        json_nid::VALUE_GET_TYPE => cont!(services::json::json_value_get_type(ctx, st)),
        json_nid::VALUE_COUNT => cont!(services::json::json_value_count(ctx, st)),
        json_nid::VALUE_GET_BOOLEAN => cont!(services::json::json_value_get_boolean(ctx, st)),
        json_nid::VALUE_GET_INTEGER => cont!(services::json::json_value_get_integer(ctx, st)),
        json_nid::VALUE_GET_UINTEGER => cont!(services::json::json_value_get_uinteger(ctx, st)),
        json_nid::VALUE_GET_STRING => cont!(services::json::json_value_get_string(ctx, st)),
        json_nid::VALUE_GET_ARRAY => cont!(services::json::json_value_get_array(ctx, st)),
        json_nid::VALUE_GET_OBJECT => cont!(services::json::json_value_get_object(ctx, st)),
        json_nid::VALUE_TO_STRING => cont!(services::json::json_value_to_string(ctx, st)),
        json_nid::VALUE_SERIALIZE => cont!(services::json::json_value_serialize(ctx, st)),
        json_nid::VALUE_INDEX_UINT => cont!(services::json::json_value_index_uint(ctx, st)),
        json_nid::VALUE_INDEX_CSTR => cont!(services::json::json_value_index_cstr(ctx, st)),
        json_nid::ARRAY_CTOR => cont!(services::json::json_array_ctor(ctx, st)),
        json_nid::ARRAY_DTOR => cont!(services::json::json_array_dtor(ctx, st)),
        json_nid::ARRAY_BEGIN => cont!(services::json::json_array_begin(ctx, st)),
        json_nid::ARRAY_END => cont!(services::json::json_array_end(ctx, st)),
        json_nid::ARRAY_SIZE => cont!(services::json::json_array_size(ctx, st)),
        json_nid::ARRAY_PUSH_BACK => cont!(services::json::json_array_push_back(ctx, st)),
        json_nid::ARRAY_ITER_DTOR => cont!(services::json::json_array_iter_dtor(ctx, st)),
        json_nid::ARRAY_ITER_INC => cont!(services::json::json_array_iter_inc(ctx, st)),
        json_nid::ARRAY_ITER_NE => cont!(services::json::json_array_iter_ne(ctx, st)),
        json_nid::ARRAY_ITER_DEREF => cont!(services::json::json_array_iter_deref(ctx, st)),
        json_nid::ARRAY_ITER_ARROW => cont!(services::json::json_array_iter_arrow(ctx, st)),
        json_nid::OBJECT_CTOR => cont!(services::json::json_object_ctor(ctx, st)),
        json_nid::OBJECT_CTOR_COPY => cont!(services::json::json_object_ctor_copy(ctx, st)),
        json_nid::OBJECT_DTOR => cont!(services::json::json_object_dtor(ctx, st)),
        json_nid::OBJECT_ASSIGN => cont!(services::json::json_object_assign(ctx, st)),
        json_nid::OBJECT_BEGIN => cont!(services::json::json_object_begin(ctx, st)),
        json_nid::OBJECT_END => cont!(services::json::json_object_end(ctx, st)),
        json_nid::OBJECT_INDEX => cont!(services::json::json_object_index(ctx, st)),
        json_nid::OBJECT_ITER_CTOR => cont!(services::json::json_object_iter_ctor(ctx, st)),
        json_nid::OBJECT_ITER_DTOR => cont!(services::json::json_object_iter_dtor(ctx, st)),
        json_nid::OBJECT_ITER_ASSIGN => cont!(services::json::json_object_iter_assign(ctx, st)),
        json_nid::OBJECT_ITER_INC => cont!(services::json::json_object_iter_inc(ctx, st)),
        json_nid::OBJECT_ITER_NE => cont!(services::json::json_object_iter_ne(ctx, st)),
        json_nid::OBJECT_ITER_ARROW => cont!(services::json::json_object_iter_arrow(ctx, st)),
        json_nid::PARSER_PARSE_BUF => cont!(services::json::json_parser_parse(ctx, st)),

        // --- SceHttp, offline: a real local object graph, and one call that reports
        // the link being down. See `http` for why the send is the one that fails.
        http_nid::CREATE_TEMPLATE => cont!(http::create_template(ctx, st)),
        http_nid::DELETE_TEMPLATE => cont!(http::delete_template(ctx, st)),
        http_nid::CREATE_CONNECTION_WITH_URL => cont!(http::create_connection_with_url(ctx, st)),
        http_nid::CREATE_CONNECTION => cont!(http::create_connection(ctx, st)),
        http_nid::CREATE_REQUEST => cont!(http::create_request(ctx, st)),
        http_nid::SET_AUTH_INFO_CALLBACK | http_nid::SET_REDIRECT_CALLBACK => cont!(http::set_response_callback(ctx, st)),
        http_nid::GET_ALL_RESPONSE_HEADERS => cont!(http::get_all_response_headers(ctx, st)),
        http_nid::PARSE_RESPONSE_HEADER => cont!(http::parse_response_header(ctx, st)),
        http_nid::URI_BUILD => cont!(http::uri_build(ctx, st)),
        http_nid::URI_PARSE => cont!(http::uri_parse(ctx, st)),
        http_nid::DELETE_CONNECTION => cont!(http::delete_connection(ctx, st)),
        http_nid::CREATE_REQUEST_WITH_URL => cont!(http::create_request_with_url(ctx, st)),
        http_nid::CREATE_REQUEST_WITH_URL2 => cont!(http::create_request_with_url2(ctx, st)),
        http_nid::CREATE_REQUEST2 => cont!(http::create_request2(ctx, st)),
        http_nid::DELETE_REQUEST => cont!(http::delete_request(ctx, st)),
        // The timeout slot is named by the ARM, not read from the guest: the three NIDs
        // differ only in which of the three values they set.
        http_nid::SET_CONNECT_TIMEOUT => cont!(http::set_timeout(ctx, st, 0)),
        http_nid::SET_SEND_TIMEOUT => cont!(http::set_timeout(ctx, st, 1)),
        http_nid::SET_RECV_TIMEOUT => cont!(http::set_timeout(ctx, st, 2)),
        // `sceHttpSetResolveRetry(id, int retry)` records a count in the same slot table.
        http_nid::SET_RESOLVE_TIMEOUT => cont!(http::set_timeout(ctx, st, 3)),
        http_nid::SET_RESOLVE_RETRY => cont!(http::set_timeout(ctx, st, 4)),
        http_nid::SET_REQUEST_CONTENT_LENGTH => cont!(http::set_request_content_length(ctx, st)),
        http_nid::URI_ESCAPE => cont!(http::uri_escape(ctx, st)),
        http_nid::URI_UNESCAPE => cont!(http::uri_unescape(ctx, st)),
        http_nid::ADD_REQUEST_HEADER => cont!(http::add_request_header(ctx, st)),
        http_nid::REMOVE_REQUEST_HEADER => cont!(http::remove_request_header(ctx, st)),
        http_nid::SEND_REQUEST => cont!(http::send_request(ctx, st)),
        http_nid::ABORT_REQUEST => cont!(http::abort_request(ctx, st)),
        http_nid::GET_STATUS_CODE => cont!(http::get_status_code(ctx, st)),
        http_nid::GET_RESPONSE_CONTENT_LENGTH => cont!(http::get_response_content_length(ctx, st)),
        http_nid::READ_DATA => cont!(http::read_data(ctx, st)),
        sv_nid::HTTP_INIT => cont!(http::http_init(ctx, st)),
        sv_nid::HTTP_TERM => cont!(http::http_term(ctx, st)),
        http_nid::GET_MEMORY_POOL_STATS => cont!(http::get_memory_pool_stats(ctx, st)),
        sv_nid::SSL_INIT => cont!(http::ssl_init(ctx, st)),
        sv_nid::SSL_TERM => cont!(http::ssl_term(ctx, st)),
        http_nid::SSL_GET_MEMORY_POOL_STATS => cont!(http::ssl_get_memory_pool_stats(ctx, st)),
        http_nid::SSL_LOAD_CERT => cont!(http::ssl_load_cert(ctx, st)),
        http_nid::SSL_GET_SERIAL_NUMBER => cont!(http::ssl_get_serial_number(ctx, st)),
        http_nid::SSL_SET_SSL_CALLBACK => cont!(http::ssl_set_ssl_callback(ctx, st)),
        http_nid::SSL_GET_SSL_ERROR => cont!(http::ssl_get_ssl_error(ctx, st)),
        http_nid::SSL_UNLOAD_CERT => cont!(http::ssl_unload_cert(ctx, st)),
        http_nid::SSL_ENABLE_OPTION => cont!(http::ssl_set_option(ctx, st, true)),
        http_nid::SSL_DISABLE_OPTION => cont!(http::ssl_set_option(ctx, st, false)),
        http_nid::GET_LAST_ERRNO => cont!(http::get_last_errno(ctx, st)),
        http_nid::SET_COOKIE_ENABLED => cont!(http::set_switch(ctx, st, HttpSwitch::Cookies)),
        http_nid::GET_COOKIE_ENABLED => cont!(http::get_switch(ctx, st, HttpSwitch::Cookies)),
        http_nid::SET_AUTH_ENABLED => cont!(http::set_switch(ctx, st, HttpSwitch::Auth)),
        http_nid::GET_AUTH_ENABLED => cont!(http::get_switch(ctx, st, HttpSwitch::Auth)),
        http_nid::SET_AUTO_REDIRECT => cont!(http::set_switch(ctx, st, HttpSwitch::AutoRedirect)),
        http_nid::GET_AUTO_REDIRECT => cont!(http::get_switch(ctx, st, HttpSwitch::AutoRedirect)),
        http_nid::SET_COOKIE_RECV_CALLBACK => cont!(http::set_cookie_callback(ctx, st)),
        http_nid::SET_COOKIE_SEND_CALLBACK => cont!(http::set_cookie_callback(ctx, st)),
        http_nid::GET_COOKIE => cont!(http::get_cookie(ctx, st)),

        net_nid::SOCKET => cont!(net::socket(ctx, st)),
        net_nid::SOCKET_CLOSE => cont!(net::socket_close(ctx, st)),
        net_nid::BIND => cont!(net::bind(ctx, st)),
        net_nid::LISTEN => cont!(net::listen(ctx, st)),
        net_nid::ACCEPT => net::accept(ctx, st),
        net_nid::CONNECT => net::connect(ctx, st),
        net_nid::SEND => net::send(ctx, st, false),
        net_nid::SENDTO => net::send(ctx, st, true),
        net_nid::SENDMSG => net::sendmsg(ctx, st),
        net_nid::RECV => net::recv(ctx, st, false),
        net_nid::RECVFROM => net::recv(ctx, st, true),
        net_nid::SHUTDOWN => cont!(net::shutdown(ctx, st)),
        net_nid::GETSOCKNAME => cont!(net::getsockname(ctx, st)),
        net_nid::GETPEERNAME => cont!(net::getpeername(ctx, st)),
        net_nid::SETSOCKOPT => cont!(net::setsockopt(ctx, st)),
        net_nid::GETSOCKOPT => cont!(net::getsockopt(ctx, st)),
        net_nid::GET_SOCK_INFO => cont!(net::get_sock_info(ctx, st)),
        net_nid::SHOW_NETSTAT => cont!(net::show_netstat(ctx, st)),
        net_nid::SHOW_IFCONFIG => cont!(net::show_ifconfig(ctx, st)),
        net_nid::SHOW_ROUTE => cont!(net::show_route(ctx, st)),
        sv_nid::NET_INIT => cont!(net::net_init(ctx, st)),
        sv_nid::NET_TERM => cont!(net::net_term(ctx, st)),
        net_nid::GET_STATISTICS_INFO => cont!(net::get_statistics_info(ctx, st)),
        // SceLibRudp: local objects real, the network step reporting there is none - see
        // `vita::net`'s RUDP section.
        rudp_nid::INIT => cont!(net::rudp_init(ctx, st)),
        rudp_nid::END => cont!(net::rudp_end(ctx, st)),
        rudp_nid::ENABLE_INTERNAL_IO_THREAD => cont!(net::rudp_enable_internal_io_thread(ctx, st)),
        rudp_nid::SET_EVENT_HANDLER => cont!(net::rudp_set_event_handler(ctx, st)),
        rudp_nid::SET_OPTION => cont!(net::rudp_set_option(ctx, st)),
        rudp_nid::GET_OPTION => cont!(net::rudp_get_option(ctx, st)),
        rudp_nid::CREATE_CONTEXT => cont!(net::rudp_create_context(ctx, st)),
        rudp_nid::BIND => cont!(net::rudp_bind(ctx, st)),
        rudp_nid::INITIATE | rudp_nid::ACTIVATE => cont!(net::rudp_connect(ctx, st)),
        rudp_nid::TERMINATE => cont!(net::rudp_terminate(ctx, st)),
        rudp_nid::GET_CONTEXT_STATUS => cont!(net::rudp_get_context_status(ctx, st)),
        rudp_nid::GET_STATUS => cont!(net::rudp_get_status(ctx, st)),
        rudp_nid::GET_SIZE_READABLE | rudp_nid::GET_SIZE_WRITABLE => cont!(net::rudp_get_size(ctx, st)),
        rudp_nid::READ => cont!(net::rudp_read(ctx, st)),
        rudp_nid::WRITE => cont!(net::rudp_write(ctx, st)),
        rudp_nid::FLUSH => cont!(net::rudp_flush(ctx, st)),
        rudp_nid::PROCESS_EVENTS => cont!(net::rudp_process_events(ctx, st)),
        rudp_nid::NET_RECEIVED => cont!(net::rudp_net_received(ctx, st)),
        rudp_nid::POLL_CREATE => cont!(net::rudp_poll_create(ctx, st)),
        rudp_nid::POLL_DESTROY => cont!(net::rudp_poll_destroy(ctx, st)),
        rudp_nid::POLL_CONTROL => cont!(net::rudp_poll_control(ctx, st)),
        rudp_nid::POLL_WAIT => net::rudp_poll_wait(ctx, st),
        net_nid::HTONL | net_nid::NTOHL => cont!(net::swap32(ctx, st)),
        net_nid::HTONLL | net_nid::NTOHLL => net::swap64(ctx),
        net_nid::HTONS | net_nid::NTOHS => cont!(net::swap16(ctx, st)),
        net_nid::INET_PTON => cont!(net::inet_pton(ctx, st)),
        net_nid::INET_NTOP => cont!(net::inet_ntop(ctx, st)),
        net_nid::ERRNO_LOC => cont!(net::errno_loc(ctx, st)),
        net_nid::RESOLVER_CREATE => cont!(net::resolver_create(ctx, st)),
        net_nid::RESOLVER_DESTROY => cont!(net::resolver_destroy(ctx, st)),
        net_nid::RESOLVER_ABORT => cont!(net::resolver_abort(ctx, st)),
        net_nid::RESOLVER_START_NTOA => net::resolver_start(ctx, st, false),
        net_nid::RESOLVER_START_ATON => net::resolver_start(ctx, st, true),
        net_nid::RESOLVER_GET_ERROR => cont!(net::resolver_get_error(ctx, st)),
        net_nid::EPOLL_CREATE => cont!(net::epoll_create(ctx, st)),
        net_nid::EPOLL_DESTROY => cont!(net::epoll_destroy(ctx, st)),
        net_nid::EPOLL_CONTROL => cont!(net::epoll_control(ctx, st)),
        // The `CB` spelling shares the handler: a `CB` wait additionally delivers the
        // calling thread's pending callbacks, and this engine delivers those at host-call
        // boundaries anyway - the same reason the display waits fold their pairs.
        net_nid::EPOLL_WAIT | net_nid::EPOLL_WAIT_CB => net::epoll_wait(ctx, st),
        net_nid::EPOLL_ABORT => cont!(net::epoll_abort(ctx, st)),
        net_nid::SOCKET_ABORT => cont!(net::socket_abort(ctx, st)),

        // --- fiber: cooperative user-level threads -------------------------------
        // Run/Switch/ReturnToThread hand the baton over and PARK the caller, so these
        // return their own outcome rather than going through `cont!`.
        fiber_nid::OPT_PARAM_INITIALIZE => cont!(fiber::opt_param_initialize(ctx, st)),
        fiber_nid::INITIALIZE_IMPL => cont!(fiber::initialize(ctx, st)),
        fiber_nid::INITIALIZE_WITH_INTERNAL_OPTION_IMPL => {
            cont!(fiber::initialize_with_internal_option(ctx, st))
        }
        fiber_nid::RUN => fiber::run(ctx, st),
        fiber_nid::SWITCH => fiber::switch(ctx, st),
        fiber_nid::ATTACH_CONTEXT_AND_SWITCH => fiber::attach_context_and_switch(ctx, st),
        fiber_nid::RETURN_TO_THREAD => fiber::return_to_thread(ctx, st),
        fiber_nid::GET_SELF => cont!(fiber::get_self(ctx, st)),
        fiber_nid::FINALIZE => cont!(fiber::finalize(ctx, st)),
        fiber_nid::GET_INFO => cont!(fiber::get_info(ctx, st)),

        // --- gxm: graphics ------------------------------------------------------
        gxm_nid::INITIALIZE | gxm_nid::VSH_INITIALIZE => cont!(gxm::initialize(ctx, st)),
        gxm_nid::FINISH => gxm::finish(ctx, st),
        gxm_nid::DISPLAY_QUEUE_FINISH => gxm::display_queue_finish(ctx, st),
        gxm_nid::PAD_HEARTBEAT
        | gxm_nid::PROGRAM_CHECK
        | gxm_nid::DESTROY_CONTEXT
        | gxm_nid::DESTROY_RENDER_TARGET
        | gxm_nid::SYNC_OBJECT_DESTROY => cont!(gxm::ok(ctx)),
        gxm_nid::MAP_MEMORY => cont!(gxm::map_memory(ctx, st)),
        gxm_nid::DEPTH_STENCIL_SURFACE_INIT => cont!(gxm::depth_stencil_surface_init(ctx, st)),
        gxm_nid::DEPTH_STENCIL_SURFACE_INIT_DISABLED => cont!(gxm::depth_stencil_surface_init_disabled(ctx, st)),
        // Drop one reference: after its last, the handle must stop reading as a live program
        // to `...GetProgramRefCount`.
        //
        // >>> NO REFLECTION INVALIDATION HERE. A release gives back the patcher's program
        // >>> OBJECT; the `SceGxmProgram` header the reflection is keyed by stays registered,
        // >>> and only UNREGISTER (below) can make that address mean a different program. This
        // >>> used to clear every reflection table on each release - harmless while the patcher
        // >>> never shared (a title that releases on "the create found an existing program"
        // >>> never released anything), and ~40 whole-table clears a frame once it did.
        gxm_nid::SHADER_PATCHER_RELEASE_VERTEX_PROGRAM
        | gxm_nid::SHADER_PATCHER_RELEASE_FRAGMENT_PROGRAM => {
            st.note_program_released(ctx.arg(1));
            cont!(gxm::ok(ctx))
        }
        gxm_nid::TRANSFER_COPY => cont!(gxm::transfer_copy(ctx)),
        gxm_nid::TRANSFER_DOWNSCALE => cont!(gxm::transfer_downscale(ctx)),
        gxm_nid::TRANSFER_FILL => cont!(gxm::transfer_fill(ctx)),
        gxm_nid::PROGRAM_IS_NATIVE_COLOR_USED => cont!(gxm::program_is_native_color_used(ctx, st)),
        gxm_nid::SHADER_PATCHER_DESTROY
        | gxm_nid::SHADER_PATCHER_UNREGISTER_PROGRAM
        | gxm_nid::SHADER_PATCHER_FORCE_UNREGISTER_PROGRAM => {
            st.invalidate_program_reflection();
            cont!(gxm::ok(ctx))
        }
        gxm_nid::SHADER_PATCHER_GET_VERTEX_PROGRAM_REF_COUNT
        | gxm_nid::SHADER_PATCHER_GET_FRAGMENT_PROGRAM_REF_COUNT => {
            cont!(gxm::shader_patcher_get_program_ref_count(ctx, st))
        }
        gxm_nid::SHADER_PATCHER_ADD_REF_VERTEX_PROGRAM
        | gxm_nid::SHADER_PATCHER_ADD_REF_FRAGMENT_PROGRAM => {
            cont!(gxm::shader_patcher_add_ref_program(ctx, st))
        }
        // Record the bound fragment program so a draw can reflect its samplers (albedo
        // selection). The direct-draw path binds it here rather than via a precomputed
        // fragment state.
        gxm_nid::SET_FRAGMENT_PROGRAM => cont!(gxm::set_fragment_program(ctx, st)),
        gxm_nid::TERMINATE => {
            ctx.ret(0);
            if st.halt_on_terminate {
                SvcOutcome::Halt
            } else {
                SvcOutcome::Continue
            }
        }
        gxm_nid::MAP_VERTEX_USSE_MEMORY | gxm_nid::MAP_FRAGMENT_USSE_MEMORY => {
            cont!(gxm::map_usse(ctx, st))
        }
        // Split from `SHADER_PATCHER_CREATE`: a shader patcher really is an opaque handle,
        // but a CONTEXT is a guest structure the sticky draw state lives in - see
        // [`gxm::create_context`].
        gxm_nid::CREATE_CONTEXT => gxm::create_context(ctx, st),
        gxm_nid::SHADER_PATCHER_CREATE => cont!(gxm::out_handle(ctx, st, 1)),
        gxm_nid::CREATE_RENDER_TARGET => cont!(gxm::create_render_target(ctx, st)),
        gxm_nid::SYNC_OBJECT_CREATE => cont!(gxm::out_handle(ctx, st, 0)),
        gxm_nid::SHADER_PATCHER_REGISTER_PROGRAM => cont!(gxm::register_program(ctx, st)),
        gxm_nid::SHADER_PATCHER_GET_PROGRAM_FROM_ID => cont!(gxm::get_program_from_id(ctx, st)),
        gxm_nid::SHADER_PATCHER_SET_USER_DATA => cont!(gxm::shader_patcher_set_user_data(ctx, st)),
        gxm_nid::SHADER_PATCHER_GET_USER_DATA => cont!(gxm::shader_patcher_get_user_data(ctx, st)),
        gxm_nid::PROGRAM_IS_FRAG_COLOR_USED => cont!(gxm::program_is_frag_color_used(ctx, st)),
        gxm_nid::PROGRAM_IS_DISCARD_USED => cont!(gxm::program_is_discard_used(ctx, st)),
        gxm_nid::PROGRAM_IS_DEPTH_REPLACE_USED => cont!(gxm::program_is_depth_replace_used(ctx, st)),
        gxm_nid::PROGRAM_IS_SPRITE_COORD_USED => cont!(gxm::program_is_sprite_coord_used(ctx, st)),
        // The one GXM wait with no published prototype - see `gxm::wait_event`. It gives up
        // the CPU rather than returning inline, so it is not in the `ok` group above.
        gxm_nid::WAIT_EVENT => gxm::wait_event(ctx, st),
        gxm_nid::PROGRAM_PARAMETER_GET_RESOURCE_INDEX => cont!(gxm::param_get_resource_index(ctx)),
        gxm_nid::PROGRAM_FIND_PARAMETER_BY_NAME => cont!(gxm::find_parameter(ctx, st)),
        gxm_nid::PROGRAM_GET_PARAMETER_COUNT => cont!(gxm::program_get_parameter_count(ctx)),
        gxm_nid::PROGRAM_GET_PARAMETER => cont!(gxm::program_get_parameter(ctx)),
        gxm_nid::PROGRAM_PARAMETER_GET_CATEGORY => cont!(gxm::param_get_category(ctx)),
        gxm_nid::PROGRAM_PARAMETER_GET_TYPE => cont!(gxm::param_get_type(ctx)),
        gxm_nid::PROGRAM_PARAMETER_IS_SAMPLER_CUBE => cont!(gxm::param_is_sampler_cube(ctx)),
        gxm_nid::CREATE_DEFERRED_CONTEXT => cont!(gxm::create_deferred_context(ctx, st)),
        gxm_nid::DESTROY_DEFERRED_CONTEXT => cont!(gxm::destroy_deferred_context(ctx, st)),
        gxm_nid::BEGIN_COMMAND_LIST => cont!(gxm::begin_command_list(ctx, st)),
        gxm_nid::END_COMMAND_LIST => cont!(gxm::end_command_list(ctx, st)),
        gxm_nid::EXECUTE_COMMAND_LIST => cont!(gxm::execute_command_list(ctx, st)),
        gxm_nid::SET_DEFERRED_CONTEXT_VDM_BUFFER => cont!(gxm::set_deferred_buffer(ctx, st, 0)),
        gxm_nid::SET_DEFERRED_CONTEXT_VERTEX_BUFFER => cont!(gxm::set_deferred_buffer(ctx, st, 1)),
        gxm_nid::SET_DEFERRED_CONTEXT_FRAGMENT_BUFFER => cont!(gxm::set_deferred_buffer(ctx, st, 2)),
        gxm_nid::GET_DEFERRED_CONTEXT_VDM_BUFFER => cont!(gxm::get_deferred_buffer(ctx, st, 0)),
        gxm_nid::GET_DEFERRED_CONTEXT_VERTEX_BUFFER => cont!(gxm::get_deferred_buffer(ctx, st, 1)),
        gxm_nid::GET_DEFERRED_CONTEXT_FRAGMENT_BUFFER => cont!(gxm::get_deferred_buffer(ctx, st, 2)),
        gxm_nid::PUSH_USER_MARKER | gxm_nid::POP_USER_MARKER | gxm_nid::SET_USER_MARKER => {
            cont!(gxm::user_marker(ctx))
        }
        gxm_nid::PROGRAM_PARAMETER_GET_COMPONENT_COUNT => cont!(gxm::param_get_component_count(ctx)),
        gxm_nid::PROGRAM_PARAMETER_GET_CONTAINER_INDEX => cont!(gxm::param_get_container_index(ctx)),
        gxm_nid::PROGRAM_PARAMETER_GET_ARRAY_SIZE => cont!(gxm::param_get_array_size(ctx)),
        gxm_nid::PROGRAM_PARAMETER_IS_REG_FORMAT => cont!(gxm::param_is_reg_format(ctx)),
        gxm_nid::PROGRAM_PARAMETER_GET_INDEX => cont!(gxm::param_get_index(ctx)),
        gxm_nid::PROGRAM_PARAMETER_GET_NAME => cont!(gxm::param_get_name(ctx)),
        gxm_nid::COLOR_SURFACE_INIT => cont!(gxm::color_surface_init(ctx, st)),
        gxm_nid::COLOR_SURFACE_INIT_DISABLED => cont!(gxm::color_surface_init_disabled(ctx, st)),
        gxm_nid::SHADER_PATCHER_CREATE_VERTEX_PROGRAM => cont!(gxm::create_vertex_program(ctx, st)),
        gxm_nid::SHADER_PATCHER_CREATE_FRAGMENT_PROGRAM => cont!(gxm::create_fragment_program(ctx, st)),
        gxm_nid::SHADER_PATCHER_CREATE_MASK_UPDATE_FRAGMENT_PROGRAM => {
            cont!(gxm::create_mask_update_fragment_program(ctx, st))
        }
        gxm_nid::VERTEX_PROGRAM_GET_PROGRAM => cont!(gxm::vertex_program_get_program(ctx, st)),
        gxm_nid::FRAGMENT_PROGRAM_GET_PROGRAM => cont!(gxm::fragment_program_get_program(ctx, st)),
        gxm_nid::BEGIN_SCENE => cont!(gxm::begin_scene(ctx, st)),
        gxm_nid::BEGIN_SCENE_EX => cont!(gxm::begin_scene_ex(ctx, st)),
        gxm_nid::MID_SCENE_FLUSH | gxm_nid::MID_SCENE_FLUSH_UNDERSCORE => {
            cont!(gxm::mid_scene_flush(ctx, st))
        }
        gxm_nid::END_SCENE => gxm::end_scene(ctx, st),
        gxm_nid::SET_VERTEX_PROGRAM => cont!(gxm::set_vertex_program(ctx, st)),
        gxm_nid::RESERVE_VERTEX_DEFAULT_UNIFORM_BUFFER => cont!(gxm::reserve_vertex_uniforms(ctx, st)),
        gxm_nid::SET_VERTEX_DEFAULT_UNIFORM_BUFFER => {
            let buf = ctx.arg(1);
            st.set_default_uniform_buffer(ctx, crate::host_calls::ProgramStage::Vertex, buf);
            cont!(ctx.ret(0))
        }
        gxm_nid::SET_FRAGMENT_DEFAULT_UNIFORM_BUFFER => {
            let buf = ctx.arg(1);
            st.set_default_uniform_buffer(ctx, crate::host_calls::ProgramStage::Fragment, buf);
            cont!(ctx.ret(0))
        }
        gxm_nid::RESERVE_FRAGMENT_DEFAULT_UNIFORM_BUFFER => cont!(gxm::reserve_fragment_uniforms(ctx, st)),
        gxm_nid::SET_UNIFORM_DATA_F => cont!(gxm::set_uniform_data_f(ctx, st)),
        gxm_nid::SET_VERTEX_STREAM => cont!(gxm::set_vertex_stream(ctx, st)),
        gxm_nid::SET_FRAGMENT_TEXTURE => cont!(gxm::set_fragment_texture(ctx, st)),
        gxm_nid::TEXTURE_INIT_LINEAR => cont!(gxm::texture_init(ctx, st, gxm::TYPE_LINEAR)),
        gxm_nid::TEXTURE_INIT_LINEAR_STRIDED => {
            cont!(gxm::texture_init(ctx, st, gxm::TYPE_LINEAR_STRIDED))
        }
        gxm_nid::TEXTURE_INIT_SWIZZLED => cont!(gxm::texture_init(ctx, st, gxm::TYPE_SWIZZLED)),
        gxm_nid::TEXTURE_INIT_SWIZZLED_ARBITRARY => {
            cont!(gxm::texture_init(ctx, st, gxm::TYPE_SWIZZLED_ARBITRARY))
        }
        gxm_nid::TEXTURE_INIT_TILED => cont!(gxm::texture_init(ctx, st, gxm::TYPE_TILED)),
        gxm_nid::TEXTURE_SET_DATA => cont!(gxm::texture_set_data(ctx, st)),
        gxm_nid::TEXTURE_SET_FORMAT => cont!(gxm::texture_set_format(ctx, st)),
        gxm_nid::TEXTURE_GET_DATA => cont!(gxm::texture_get_data(ctx)),
        gxm_nid::TEXTURE_GET_WIDTH => cont!(gxm::texture_get_dim(ctx, true)),
        gxm_nid::TEXTURE_GET_HEIGHT => cont!(gxm::texture_get_dim(ctx, false)),
        gxm_nid::TEXTURE_GET_FORMAT => cont!(gxm::texture_get_format(ctx, st)),
        // Texture filters: write the min/mag/mip filter into the guest's own control word 0,
        // where the hardware keeps it - so a getter reads it back, a by-value copy of the struct
        // carries it (see `gxm::texword0`).
        gxm_nid::TEXTURE_SET_MIN_FILTER => cont!(gxm::texture_set_min_filter(ctx)),
        gxm_nid::TEXTURE_SET_MAG_FILTER => cont!(gxm::texture_set_mag_filter(ctx)),
        gxm_nid::TEXTURE_SET_MIP_FILTER => cont!(gxm::texture_set_mip_filter(ctx)),
        gxm_nid::TEXTURE_SET_GAMMA_MODE => cont!(gxm::texture_set_gamma_mode(ctx, st)),
        gxm_nid::SET_FRAGMENT_UNIFORM_BUFFER => cont!(gxm::set_uniform_buffer(ctx, "fragment")),
        gxm_nid::SET_VERTEX_UNIFORM_BUFFER => cont!(gxm::set_uniform_buffer(ctx, "vertex")),
        // Texture getters: pure field reads of the guest's control word 0.
        gxm_nid::TEXTURE_GET_MIPMAP_COUNT => cont!(gxm::texture_get_mipmap_count(ctx, true)),
        gxm_nid::TEXTURE_GET_MIPMAP_COUNT_UNSAFE => cont!(gxm::texture_get_mipmap_count(ctx, false)),
        gxm_nid::TEXTURE_GET_STRIDE => cont!(gxm::texture_get_stride(ctx, st)),
        gxm_nid::TEXTURE_GET_LOD_BIAS => cont!(gxm::texture_get_lod_bias(ctx)),
        gxm_nid::TEXTURE_GET_U_ADDR_MODE_SAFE | gxm_nid::TEXTURE_GET_U_ADDR_MODE => {
            cont!(gxm::texture_get_u_addr_mode(ctx))
        }
        gxm_nid::TEXTURE_GET_V_ADDR_MODE => cont!(gxm::texture_get_v_addr_mode(ctx)),
        gxm_nid::TEXTURE_GET_MIP_FILTER => cont!(gxm::texture_get_mip_filter(ctx)),
        gxm_nid::TEXTURE_GET_V_ADDR_MODE_SAFE => cont!(gxm::texture_get_v_addr_mode(ctx)),
        gxm_nid::TEXTURE_GET_MIN_FILTER => cont!(gxm::texture_get_min_filter(ctx)),
        gxm_nid::TEXTURE_GET_MAG_FILTER => cont!(gxm::texture_get_mag_filter(ctx)),
        gxm_nid::TEXTURE_GET_GAMMA_MODE => cont!(gxm::texture_get_gamma_mode(ctx)),
        gxm_nid::TEXTURE_INIT_CUBE => cont!(gxm::texture_init(ctx, st, gxm::TYPE_CUBE)),
        // Color-surface getters/setters beyond format.
        gxm_nid::COLOR_SURFACE_GET_DATA => cont!(gxm::color_surface_get_data(ctx, st)),
        gxm_nid::COLOR_SURFACE_GET_STRIDE_IN_PIXELS => {
            cont!(gxm::color_surface_get_stride_in_pixels(ctx, st))
        }
        gxm_nid::COLOR_SURFACE_SET_GAMMA_MODE => cont!(gxm::color_surface_set_gamma_mode(ctx, st)),
        // Render-target sizing + GPU notification region + program reflection.
        gxm_nid::GET_RENDER_TARGET_MEM_SIZE => cont!(gxm::get_render_target_mem_size(ctx, st)),
        gxm_nid::GET_NOTIFICATION_REGION => cont!(gxm::get_notification_region(ctx, st)),
        gxm_nid::PROGRAM_GET_DEFAULT_UNIFORM_BUFFER_SIZE => {
            cont!(gxm::program_get_default_uniform_buffer_size(ctx, st))
        }
        gxm_nid::FRAGMENT_PROGRAM_GET_PASS_TYPE => cont!(gxm::fragment_program_get_pass_type(ctx, st)),
        // Precomputed draws: record the bundle, replay it as a draw on DrawPrecomputed.
        gxm_nid::GET_PRECOMPUTED_DRAW_SIZE => cont!(gxm::get_precomputed_draw_size(ctx, st)),
        gxm_nid::PRECOMPUTED_DRAW_INIT => cont!(gxm::precomputed_draw_init(ctx, st)),
        gxm_nid::PRECOMPUTED_DRAW_SET_VERTEX_STREAM => {
            cont!(gxm::precomputed_draw_set_vertex_stream(ctx, st))
        }
        gxm_nid::PRECOMPUTED_DRAW_SET_PARAMS => cont!(gxm::precomputed_draw_set_params(ctx, st)),
        gxm_nid::PRECOMPUTED_DRAW_SET_PARAMS_INSTANCED => {
            cont!(gxm::precomputed_draw_set_params_instanced(ctx, st))
        }
        gxm_nid::DRAW_PRECOMPUTED => cont!(gxm::draw_precomputed(ctx, st)),
        gxm_nid::GET_PRECOMPUTED_VERTEX_STATE_SIZE => cont!(gxm::get_precomputed_vertex_state_size(ctx, st)),
        gxm_nid::GET_PRECOMPUTED_FRAGMENT_STATE_SIZE => cont!(gxm::get_precomputed_fragment_state_size(ctx, st)),
        gxm_nid::PRECOMPUTED_VERTEX_STATE_INIT => cont!(gxm::precomputed_vertex_state_init(ctx, st)),
        gxm_nid::PRECOMPUTED_FRAGMENT_STATE_INIT => cont!(gxm::precomputed_fragment_state_init(ctx, st)),
        gxm_nid::PRECOMPUTED_VERTEX_STATE_SET_DEFAULT_UNIFORM_BUFFER => {
            cont!(gxm::precomputed_vertex_state_set_default_uniform_buffer(ctx, st))
        }
        gxm_nid::PRECOMPUTED_FRAGMENT_STATE_SET_DEFAULT_UNIFORM_BUFFER => {
            cont!(gxm::precomputed_fragment_state_set_default_uniform_buffer(ctx, st))
        }
        gxm_nid::PRECOMPUTED_VERTEX_STATE_GET_DEFAULT_UNIFORM_BUFFER => {
            cont!(gxm::precomputed_vertex_state_get_default_uniform_buffer(ctx, st))
        }
        gxm_nid::PRECOMPUTED_FRAGMENT_STATE_GET_DEFAULT_UNIFORM_BUFFER => {
            cont!(gxm::precomputed_fragment_state_get_default_uniform_buffer(ctx, st))
        }
        gxm_nid::PRECOMPUTED_VERTEX_STATE_SET_TEXTURE => cont!(gxm::precomputed_vertex_state_set_texture(ctx, st)),
        gxm_nid::PRECOMPUTED_FRAGMENT_STATE_SET_TEXTURE => cont!(gxm::precomputed_fragment_state_set_texture(ctx, st)),
        gxm_nid::SET_PRECOMPUTED_VERTEX_STATE => cont!(gxm::set_precomputed_vertex_state(ctx, st)),
        gxm_nid::SET_PRECOMPUTED_FRAGMENT_STATE => cont!(gxm::set_precomputed_fragment_state(ctx, st)),
        gxm_nid::PRECOMPUTED_DRAW_SET_ALL_VERTEX_STREAMS => {
            cont!(gxm::precomputed_draw_set_all_vertex_streams(ctx, st))
        }
        gxm_nid::PRECOMPUTED_FRAGMENT_STATE_SET_ALL_TEXTURES => {
            cont!(gxm::precomputed_fragment_state_set_all_textures(ctx, st))
        }
        gxm_nid::PRECOMPUTED_VERTEX_STATE_SET_ALL_TEXTURES
        | gxm_nid::PRECOMPUTED_VERTEX_STATE_SET_ALL_TEXTURES_16XX => {
            cont!(gxm::precomputed_vertex_state_set_all_textures(ctx, st))
        }
        gxm_nid::PRECOMPUTED_VERTEX_STATE_SET_UNIFORM_BUFFER => {
            cont!(gxm::precomputed_state_set_uniform_buffer(ctx, st, "vertex", false))
        }
        gxm_nid::PRECOMPUTED_FRAGMENT_STATE_SET_UNIFORM_BUFFER => {
            cont!(gxm::precomputed_state_set_uniform_buffer(ctx, st, "fragment", false))
        }
        gxm_nid::PRECOMPUTED_VERTEX_STATE_SET_ALL_UNIFORM_BUFFERS => {
            cont!(gxm::precomputed_state_set_uniform_buffer(ctx, st, "vertex", true))
        }
        gxm_nid::PRECOMPUTED_FRAGMENT_STATE_SET_ALL_UNIFORM_BUFFERS => {
            cont!(gxm::precomputed_state_set_uniform_buffer(ctx, st, "fragment", true))
        }
        // Depth/stencil surface: the published struct is written in place, so a copy of
        // it carries its own state (no address-keyed side table).
        gxm_nid::DEPTH_STENCIL_SURFACE_SET_BACKGROUND_DEPTH => {
            cont!(gxm::depth_stencil_surface_set_background_depth(ctx, st))
        }
        gxm_nid::DEPTH_STENCIL_SURFACE_SET_BACKGROUND_STENCIL => {
            cont!(gxm::depth_stencil_surface_set_background_stencil(ctx, st))
        }
        gxm_nid::DEPTH_STENCIL_SURFACE_SET_FORCE_LOAD_MODE => {
            cont!(gxm::depth_stencil_surface_set_force_load_mode(ctx, st))
        }
        gxm_nid::DEPTH_STENCIL_SURFACE_SET_FORCE_STORE_MODE => {
            cont!(gxm::depth_stencil_surface_set_force_store_mode(ctx, st))
        }
        gxm_nid::DEPTH_STENCIL_SURFACE_GET_BACKGROUND_DEPTH => {
            cont!(gxm::depth_stencil_surface_get_background_depth(ctx, st))
        }
        gxm_nid::DEPTH_STENCIL_SURFACE_GET_BACKGROUND_MASK => {
            cont!(gxm::depth_stencil_surface_get_background_mask(ctx, st))
        }
        gxm_nid::DEPTH_STENCIL_SURFACE_SET_BACKGROUND_MASK => {
            cont!(gxm::depth_stencil_surface_set_background_mask(ctx, st))
        }
        gxm_nid::DEPTH_STENCIL_SURFACE_GET_BACKGROUND_STENCIL => {
            cont!(gxm::depth_stencil_surface_get_background_stencil(ctx, st))
        }
        gxm_nid::DEPTH_STENCIL_SURFACE_GET_FORCE_LOAD_MODE => {
            cont!(gxm::depth_stencil_surface_get_force_load_mode(ctx, st))
        }
        gxm_nid::DEPTH_STENCIL_SURFACE_GET_FORCE_STORE_MODE => {
            cont!(gxm::depth_stencil_surface_get_force_store_mode(ctx, st))
        }
        gxm_nid::DEPTH_STENCIL_SURFACE_GET_FORMAT => cont!(gxm::depth_stencil_surface_get_format(ctx, st)),
        gxm_nid::DEPTH_STENCIL_SURFACE_GET_STRIDE_IN_SAMPLES => {
            cont!(gxm::depth_stencil_surface_get_stride_in_samples(ctx, st))
        }
        gxm_nid::DEPTH_STENCIL_SURFACE_IS_ENABLED => cont!(gxm::depth_stencil_surface_is_enabled(ctx, st)),
        gxm_nid::SET_BACK_DEPTH_WRITE_ENABLE => cont!(gxm::set_back_depth_write_enable(ctx, st)),
        gxm_nid::SET_BACK_POLYGON_MODE => cont!(gxm::set_back_polygon_mode(ctx, st)),
        gxm_nid::SET_VISIBILITY_BUFFER => cont!(gxm::set_visibility_buffer(ctx, st)),
        gxm_nid::SET_FRONT_VISIBILITY_TEST_ENABLE => cont!(gxm::set_front_visibility_test_enable(ctx, st)),
        gxm_nid::SET_FRONT_VISIBILITY_TEST_INDEX => cont!(gxm::set_front_visibility_test_index(ctx, st)),
        gxm_nid::SET_FRONT_VISIBILITY_TEST_OP => cont!(gxm::set_front_visibility_test_op(ctx, st)),
        gxm_nid::SET_BACK_VISIBILITY_TEST_ENABLE => cont!(gxm::set_back_visibility_test(ctx, st, 0)),
        gxm_nid::SET_BACK_VISIBILITY_TEST_INDEX => cont!(gxm::set_back_visibility_test(ctx, st, 1)),
        gxm_nid::SET_BACK_VISIBILITY_TEST_OP => cont!(gxm::set_back_visibility_test(ctx, st, 2)),
        gxm_nid::UNMAP_MEMORY
        | gxm_nid::UNMAP_VERTEX_USSE_MEMORY
        | gxm_nid::UNMAP_FRAGMENT_USSE_MEMORY => cont!(gxm::unmap_memory(ctx, st)),
        gxm_nid::COLOR_SURFACE_GET_SCALE_MODE => cont!(gxm::color_surface_get_scale_mode(ctx, st)),
        gxm_nid::COLOR_SURFACE_SET_SCALE_MODE => cont!(gxm::color_surface_set_scale_mode(ctx, st)),
        gxm_nid::SET_YUV_PROFILE => cont!(gxm::set_yuv_profile(ctx, st)),
        gxm_nid::COLOR_SURFACE_SET_DATA => cont!(gxm::color_surface_set_data(ctx, st)),
        gxm_nid::PROGRAM_GET_TYPE => cont!(gxm::program_get_type(ctx, st)),
        gxm_nid::PROGRAM_GET_FRAGMENT_PROGRAM_INPUTS => cont!(gxm::program_get_fragment_program_inputs(ctx, st)),
        gxm_nid::PROGRAM_GET_SIZE => cont!(gxm::program_get_size(ctx, st)),
        gxm_nid::PROGRAM_FIND_PARAMETER_BY_SEMANTIC | gxm_nid::PROGRAM_FIND_PARAMETER_BY_SEMANTIC_PUBLIC => {
            cont!(gxm::find_parameter_by_semantic(ctx, st))
        }
        gxm_nid::RENDER_TARGET_GET_DRIVER_MEM_BLOCK => {
            cont!(gxm::render_target_get_driver_mem_block(ctx, st))
        }
        gxm_nid::NOTIFICATION_WAIT => gxm::notification_wait(ctx, st),
        gxm_nid::SET_VERTEX_TEXTURE | gxm_nid::SET_VERTEX_TEXTURE_PUBLIC => cont!(gxm::set_vertex_texture(ctx, st)),
        gxm_nid::SHADER_PATCHER_GET_HOST_MEM_ALLOCATED => cont!(ctx.ret(0)),
        gxm_nid::SHADER_PATCHER_GET_BUFFER_MEM_ALLOCATED
        | gxm_nid::SHADER_PATCHER_GET_VERTEX_USSE_MEM_ALLOCATED
        | gxm_nid::SHADER_PATCHER_GET_FRAGMENT_USSE_MEM_ALLOCATED => cont!(gxm::shader_patcher_get_mem_allocated(ctx)),
        gxm_nid::TRANSFER_FINISH => cont!(gxm::ok(ctx)),
        gxm_nid::TEXTURE_INIT_CUBE_ARBITRARY => {
            cont!(gxm::texture_init(ctx, st, gxm::TYPE_CUBE_ARBITRARY))
        }
        gxm_nid::TEXTURE_SET_PALETTE => cont!(gxm::texture_set_palette(ctx, st)),
        gxm_nid::TEXTURE_GET_PALETTE => cont!(gxm::texture_get_palette(ctx, st)),
        // Fixed-function pipeline state: record into the sticky render state that is
        // snapshotted per draw (see `capture::RenderState`).
        gxm_nid::SET_CULL_MODE => cont!(gxm::set_cull_mode(ctx, st)),
        gxm_nid::SET_TWO_SIDED_ENABLE => cont!(gxm::set_two_sided_enable(ctx, st)),
        gxm_nid::SET_FRONT_DEPTH_FUNC => cont!(gxm::set_front_depth_func(ctx, st)),
        gxm_nid::SET_FRONT_DEPTH_BIAS => cont!(gxm::set_front_depth_bias(ctx, st)),
        gxm_nid::SET_BACK_DEPTH_BIAS => cont!(gxm::set_back_depth_bias(ctx, st)),
        gxm_nid::SET_W_CLAMP_ENABLE => cont!(gxm::set_w_clamp_enable(ctx, st)),
        gxm_nid::SET_W_CLAMP_VALUE => cont!(gxm::set_w_clamp_value(ctx, st)),
        gxm_nid::SET_W_BUFFER_ENABLE => cont!(gxm::set_w_buffer_enable(ctx, st)),
        gxm_nid::SET_BACK_DEPTH_FUNC => cont!(gxm::set_back_depth_func(ctx, st)),
        gxm_nid::SET_FRONT_DEPTH_WRITE_ENABLE => cont!(gxm::set_front_depth_write_enable(ctx, st)),
        gxm_nid::SET_FRONT_FRAGMENT_PROGRAM_ENABLE => {
            cont!(gxm::set_front_fragment_program_enable(ctx, st))
        }
        gxm_nid::SET_BACK_FRAGMENT_PROGRAM_ENABLE => {
            cont!(gxm::set_back_fragment_program_enable(ctx, st))
        }
        gxm_nid::SET_FRONT_POINT_LINE_WIDTH => cont!(gxm::set_front_point_line_width(ctx, st)),
        gxm_nid::SET_FRONT_POLYGON_MODE => cont!(gxm::set_front_polygon_mode(ctx, st)),
        gxm_nid::SET_FRONT_STENCIL_REF => cont!(gxm::set_front_stencil_ref(ctx, st)),
        gxm_nid::SET_BACK_STENCIL_REF => cont!(gxm::set_back_stencil_ref(ctx, st)),
        gxm_nid::SET_FRONT_STENCIL_FUNC => cont!(gxm::set_front_stencil_func(ctx, st)),
        gxm_nid::SET_BACK_STENCIL_FUNC => cont!(gxm::set_back_stencil_func(ctx, st)),
        gxm_nid::SET_VIEWPORT => cont!(gxm::set_viewport(ctx, st)),
        gxm_nid::SET_VIEWPORT_ENABLE => cont!(gxm::set_viewport_enable(ctx, st)),
        gxm_nid::SET_REGION_CLIP => cont!(gxm::set_region_clip(ctx, st)),
        gxm_nid::COLOR_SURFACE_GET_FORMAT => cont!(gxm::color_surface_get_format(ctx, st)),
        gxm_nid::COLOR_SURFACE_GET_TYPE => cont!(gxm::color_surface_get_type(ctx, st)),
        gxm_nid::COLOR_SURFACE_IS_ENABLED => cont!(gxm::color_surface_is_enabled(ctx, st)),
        gxm_nid::COLOR_SURFACE_SET_CLIP => cont!(gxm::color_surface_set_clip(ctx, st)),
        gxm_nid::COLOR_SURFACE_GET_CLIP => cont!(gxm::color_surface_get_clip(ctx, st)),
        gxm_nid::COLOR_SURFACE_SET_FORMAT => cont!(gxm::color_surface_set_format(ctx, st)),
        gxm_nid::COLOR_SURFACE_GET_GAMMA_MODE => cont!(gxm::color_surface_get_gamma_mode(ctx, st)),
        gxm_nid::COLOR_SURFACE_SET_DITHER_MODE => cont!(gxm::color_surface_set_dither_mode(ctx, st)),
        gxm_nid::COLOR_SURFACE_GET_DITHER_MODE => cont!(gxm::color_surface_get_dither_mode(ctx, st)),
        gxm_nid::TEXTURE_GET_TYPE => cont!(gxm::texture_get_type(ctx, st)),
        gxm_nid::PROGRAM_PARAMETER_GET_SEMANTIC | gxm_nid::PROGRAM_PARAMETER_GET_SEMANTIC_PUBLIC => {
            cont!(gxm::param_get_semantic(ctx, st))
        }
        gxm_nid::PROGRAM_PARAMETER_GET_SEMANTIC_INDEX => {
            cont!(gxm::param_get_semantic_index(ctx, st))
        }
        // Texture sampler state: record wrap modes / LOD bias per texture (the plain
        // and "safe" variants set the same state; the safe one also validates on HW).
        gxm_nid::TEXTURE_SET_U_ADDR_MODE | gxm_nid::TEXTURE_SET_U_ADDR_MODE_SAFE => {
            cont!(gxm::texture_set_u_addr_mode(ctx))
        }
        gxm_nid::TEXTURE_SET_V_ADDR_MODE | gxm_nid::TEXTURE_SET_V_ADDR_MODE_SAFE => {
            cont!(gxm::texture_set_v_addr_mode(ctx))
        }
        gxm_nid::TEXTURE_SET_LOD_BIAS => cont!(gxm::texture_set_lod_bias(ctx)),
        gxm_nid::TEXTURE_SET_MIPMAP_COUNT => cont!(gxm::texture_set_mipmap_count(ctx)),
        gxm_nid::TEXTURE_SET_STRIDE => cont!(gxm::texture_set_stride(ctx)),
        gxm_nid::TEXTURE_SET_WIDTH | gxm_nid::TEXTURE_SET_WIDTH_INTERNAL => cont!(gxm::texture_set_dim(ctx, true)),
        gxm_nid::TEXTURE_SET_HEIGHT | gxm_nid::TEXTURE_SET_HEIGHT_INTERNAL => {
            cont!(gxm::texture_set_dim(ctx, false))
        }
        gxm_nid::TEXTURE_GET_NORMALIZE_MODE => cont!(gxm::texture_get_normalize_mode(ctx)),
        gxm_nid::TEXTURE_SET_NORMALIZE_MODE => cont!(gxm::texture_set_normalize_mode(ctx)),
        gxm_nid::TEXTURE_VALIDATE => cont!(gxm::texture_validate(ctx)),
        gxm_nid::TEXTURE_SET_LOD_MIN => cont!(gxm::texture_set_lod_min(ctx)),
        gxm_nid::TEXTURE_GET_LOD_MIN => cont!(gxm::texture_get_lod_min(ctx)),
        gxm_nid::DRAW => cont!(gxm::draw(ctx, st)),
        gxm_nid::DRAW_INSTANCED => cont!(gxm::draw_instanced(ctx, st)),
        gxm_nid::DISPLAY_QUEUE_ADD_ENTRY => {
            // The frame is complete and queued to flip; on hardware the caller waits
            // for the flip here. This is the ONE call that ends a display frame, and
            // so the only source of `Flip` - everything else that gives up the CPU
            // yields WITHOUT counting a frame.
            gxm::display_queue_add_entry(ctx, st);
            SvcOutcome::Flip
        }

        // --- iofilemgr: file IO -------------------------------------------------
        io_nid::IO_OPEN | io_nid::IO_OPEN_UNDERSCORE => cont!(iofilemgr::io_open(ctx, st)),
        io_nid::IO_CLOSE => cont!(iofilemgr::io_close(ctx, st)),
        // Reads park the caller for their modelled transfer time, so these two arms
        // return the outcome directly instead of forcing `Continue`.
        io_nid::IO_READ => iofilemgr::io_read(ctx, st),
        io_nid::IO_WRITE => cont!(iofilemgr::io_write(ctx, st)),
        io_nid::IO_LSEEK32 => cont!(iofilemgr::io_lseek32(ctx, st)),
        io_nid::IO_LSEEK => cont!(iofilemgr::io_lseek(ctx, st)),
        io_nid::IO_PREAD | io_nid::IO_PREAD_UNDERSCORE => iofilemgr::io_pread(ctx, st),
        io_nid::IO_PWRITE | io_nid::IO_PWRITE_UNDERSCORE => cont!(iofilemgr::io_pwrite(ctx, st)),
        io_nid::IO_GETSTAT | io_nid::IO_GETSTAT_UNDERSCORE => cont!(iofilemgr::io_getstat(ctx, st)),
        io_nid::IO_GETSTAT_BY_FD | io_nid::IO_GETSTAT_BY_FD_UNDERSCORE => cont!(iofilemgr::io_getstat_by_fd(ctx, st)),
        io_nid::IO_CHSTAT_BY_FD | io_nid::IO_CHSTAT_BY_FD_UNDERSCORE => cont!(iofilemgr::io_chstat_by_fd(ctx, st)),
        io_nid::IO_MKDIR | io_nid::IO_MKDIR_UNDERSCORE => cont!(iofilemgr::io_mkdir(ctx, st)),
        io_nid::IO_REMOVE | io_nid::IO_REMOVE_UNDERSCORE => cont!(iofilemgr::io_remove(ctx, st)),
        io_nid::IO_DOPEN | io_nid::IO_DOPEN_UNDERSCORE => cont!(iofilemgr::io_dopen(ctx, st)),
        io_nid::IO_DREAD | io_nid::IO_DREAD_UNDERSCORE => cont!(iofilemgr::io_dread(ctx, st)),
        io_nid::IO_DCLOSE => cont!(iofilemgr::io_dclose(ctx, st)),
        io_nid::IO_SYNC_BY_FD => cont!(iofilemgr::io_sync_by_fd(ctx, st)),
        // The same file operations, re-exported by SceLibKernel under its own NIDs.
        lk_nid::IO_RMDIR | io_nid::IO_RMDIR_UNDERSCORE => cont!(iofilemgr::io_rmdir(ctx, st)),
        lk_nid::IO_RENAME | io_nid::IO_RENAME_UNDERSCORE => cont!(iofilemgr::io_rename(ctx, st)),
        lk_nid::IO_CHSTAT | io_nid::IO_CHSTAT_UNDERSCORE => cont!(iofilemgr::io_chstat(ctx, st)),
        lk_nid::IO_SYNC | io_nid::IO_SYNC_UNDERSCORE => cont!(iofilemgr::io_sync(ctx, st)),
        // Device control: a real per-command dispatch that stops the run on a command
        // it does not implement rather than inventing an answer.
        lk_nid::IO_DEVCTL => iofilemgr::io_devctl(ctx, st),
        io_nid::IO_DEVCTL_UNDERSCORE => iofilemgr::io_devctl_underscore(ctx, st),
        lk_nid::IO_IOCTL => iofilemgr::io_ioctl(ctx, st),

        // --- thread and semaphore introspection, signals, module queries ---------
        lk_nid::GET_THREAD_INFO => cont!(libkernel::get_thread_info(ctx, st)),
        lk_nid::GET_SEMA_INFO => cont!(sync::get_sema_info(ctx, st)),
        lk_nid::GET_MUTEX_INFO => cont!(sync::get_mutex_info(ctx, st)),
        tm_nid::GET_MUTEX_INFO_UNDERSCORE => {
            cont!(sync::get_mutex_info_underscore(ctx, st))
        }
        tm_nid::GET_THREAD_INFO_UNDERSCORE => {
            cont!(libkernel::get_thread_info_underscore(ctx, st))
        }
        lk_nid::GET_COND_INFO => cont!(sync::get_cond_info(ctx, st)),
        lk_nid::GET_TIMER_INFO => cont!(sync::get_timer_info(ctx, st)),
        lk_nid::SET_TIMER_TIME => cont!(sync::set_timer_time(ctx, st)),
        lk_nid::GET_TIMER_BASE => cont!(sync::get_timer_base(ctx, st)),
        lk_nid::CANCEL_TIMER => cont!(sync::cancel_timer(ctx, st)),
        lk_nid::SET_TIMER_EVENT | tm_nid::SET_TIMER_EVENT => {
            cont!(sync::set_timer_event(ctx, st))
        }
        lk_nid::GET_TIMER_EVENT_REMAINING_TIME | tm_nid::GET_TIMER_EVENT_REMAINING_TIME => {
            cont!(sync::get_timer_event_remaining_time(ctx, st))
        }
        sync_nid::OPEN_SEMA => cont!(sync::open_sema(ctx, st)),
        tm_nid::CHANGE_THREAD_PRIORITY => cont!(threadmgr::change_thread_priority(ctx, st)),
        tm_nid::CHANGE_THREAD_PRIORITY2 => cont!(threadmgr::change_thread_priority2(ctx, st)),
        tm_nid::SEND_SIGNAL => cont!(libkernel::send_signal(ctx, st)),
        lk_nid::WAIT_SIGNAL => libkernel::wait_signal(ctx, st),
        lk_nid::GET_PROCESS_TIME_LOW => cont!(libkernel::get_process_time_low(ctx, st)),
        lk_nid::GET_OPEN_PS_ID | lk_nid::GET_OPEN_PS_ID_UNDERSCORE => {
            cont!(libkernel::get_open_ps_id(ctx, st))
        }
        lk_nid::SBL_ACMGR_IS_GAME_PROGRAM | lk_nid::SBL_ACMGR_IS_GAME_PROGRAM_UNDERSCORE => {
            cont!(libkernel::sbl_acmgr_is_game_program(ctx, st))
        }
        lk_nid::GET_MODULE_INFO_BY_ADDR => cont!(libkernel::get_module_info_by_addr(ctx, st)),
        lk_nid::GET_MODULE_INFO => cont!(libkernel::get_module_info(ctx, st)),
        lk_nid::GET_MODULE_ID_BY_ADDR => cont!(libkernel::get_module_id_by_addr(ctx, st)),
        // No kernel-module loader exists, so loading a module always fails.
        lk_nid::LOAD_START_MODULE | lk_nid::LOAD_START_MODULE_UNDERSCORE => {
            cont!(libkernel::load_start_module(ctx, st))
        }
        lk_nid::CALL_MODULE_EXIT => libkernel::call_module_exit(ctx, st),
        // The ARM EABI divide-by-zero hooks. The value the division yields is already
        // in r0 (r0:r1 for the long form) and the default handler returns it unchanged,
        // so these must not write a return value at all.
        lk_nid::AEABI_IDIV0 | lk_nid::AEABI_LDIV0 => libkernel::aeabi_div0(ctx, st),
        // The ARM EABI integer division helpers: pure register arithmetic.
        lk_nid::AEABI_IDIV | lk_nid::AEABI_IDIV_SYSMEM => cont!(libkernel::aeabi_idiv(ctx, true, false)),
        lk_nid::AEABI_IDIVMOD | lk_nid::AEABI_IDIVMOD_SYSMEM => cont!(libkernel::aeabi_idiv(ctx, true, true)),
        lk_nid::AEABI_UIDIV | lk_nid::AEABI_UIDIV_SYSMEM => cont!(libkernel::aeabi_idiv(ctx, false, false)),
        lk_nid::AEABI_UIDIVMOD | lk_nid::AEABI_UIDIVMOD_SYSMEM => cont!(libkernel::aeabi_idiv(ctx, false, true)),
        lk_nid::AEABI_LDIVMOD | lk_nid::AEABI_LDIVMOD_SYSMEM => cont!(libkernel::aeabi_ldivmod(ctx, true)),
        lk_nid::AEABI_ULDIVMOD | lk_nid::AEABI_ULDIVMOD_SYSMEM => cont!(libkernel::aeabi_ldivmod(ctx, false)),
        // The remaining ARM EABI helpers: pure register arithmetic.
        lk_nid::AEABI_LMUL | lk_nid::AEABI_LMUL_SYSMEM => cont!(libkernel::aeabi_lmul(ctx)),
        lk_nid::AEABI_LLSL | lk_nid::AEABI_LLSL_SYSMEM => cont!(libkernel::aeabi_lshift(ctx, true, false)),
        lk_nid::AEABI_LLSR | lk_nid::AEABI_LLSR_SYSMEM => cont!(libkernel::aeabi_lshift(ctx, false, false)),
        lk_nid::AEABI_LASR | lk_nid::AEABI_LASR_SYSMEM => cont!(libkernel::aeabi_lshift(ctx, false, true)),
        lk_nid::AEABI_LCMP | lk_nid::AEABI_LCMP_SYSMEM => cont!(libkernel::aeabi_lcmp(ctx, true)),
        lk_nid::AEABI_ULCMP | lk_nid::AEABI_ULCMP_SYSMEM => cont!(libkernel::aeabi_lcmp(ctx, false)),
        lk_nid::AEABI_F2LZ => cont!(libkernel::aeabi_float_to_long(ctx, false, true)),
        lk_nid::AEABI_F2ULZ => cont!(libkernel::aeabi_float_to_long(ctx, false, false)),
        lk_nid::AEABI_D2LZ => cont!(libkernel::aeabi_float_to_long(ctx, true, true)),
        lk_nid::AEABI_D2ULZ => cont!(libkernel::aeabi_float_to_long(ctx, true, false)),

        // --- SceFios2Kernel: the path overlay layer under FIOS2 ------------------
        fios2_nid::OVERLAY_ADD => cont!(fios2::overlay_add(ctx, st)),
        fios2_nid::OVERLAY_ADD_FOR_PROCESS | fios2_nid::OVERLAY_ADD_FOR_PROCESS_02 => {
            cont!(fios2::overlay_add_for_process(ctx, st))
        }
        fios2_nid::OVERLAY_MODIFY => cont!(fios2::overlay_modify(ctx, st)),
        fios2_nid::OVERLAY_MODIFY_FOR_PROCESS | fios2_nid::OVERLAY_MODIFY_FOR_PROCESS_02 => {
            cont!(fios2::overlay_modify_for_process(ctx, st))
        }
        fios2_nid::OVERLAY_REMOVE => cont!(fios2::overlay_remove(ctx, st)),
        fios2_nid::OVERLAY_REMOVE_FOR_PROCESS | fios2_nid::OVERLAY_REMOVE_FOR_PROCESS_02 => {
            cont!(fios2::overlay_remove_for_process(ctx, st))
        }
        fios2_nid::OVERLAY_GET_INFO => cont!(fios2::overlay_get_info(ctx, st)),
        fios2_nid::OVERLAY_GET_INFO_FOR_PROCESS | fios2_nid::OVERLAY_GET_INFO_FOR_PROCESS_02 => {
            cont!(fios2::overlay_get_info_for_process(ctx, st))
        }
        fios2_nid::OVERLAY_GET_LIST => cont!(fios2::overlay_get_list(ctx, st)),
        fios2_nid::OVERLAY_GET_LIST_02 => cont!(fios2::overlay_get_list_kernel02(ctx, st)),
        fios2_nid::OVERLAY_RESOLVE_SYNC_02 => {
            cont!(fios2::overlay_resolve_kernel02(ctx, st))
        }
        fios2_nid::OVERLAY_RESOLVE_WITH_RANGE_SYNC_02 => {
            cont!(fios2::overlay_resolve_with_range_kernel02(ctx, st))
        }
        fios2_nid::OVERLAY_RESOLVE_SYNC => cont!(fios2::overlay_resolve_sync(ctx, st)),
        fios2_nid::OVERLAY_RESOLVE_WITH_RANGE_SYNC => {
            cont!(fios2::overlay_resolve_with_range_sync(ctx, st))
        }
        fios2_nid::OVERLAY_GET_RECOMMENDED_SCHEDULER
        | fios2_nid::OVERLAY_GET_RECOMMENDED_SCHEDULER_02 => {
            cont!(fios2::overlay_get_recommended_scheduler(ctx, st))
        }
        fios2_nid::OVERLAY_THREAD_IS_DISABLED | fios2_nid::OVERLAY_THREAD_IS_DISABLED_02 => {
            cont!(fios2::overlay_thread_is_disabled(ctx, st))
        }
        fios2_nid::OVERLAY_THREAD_SET_DISABLED => cont!(fios2::overlay_thread_set_disabled(ctx, st)),
        fios2_nid::OVERLAY_THREAD_SET_DISABLED_02 => {
            cont!(fios2::overlay_thread_set_disabled02(ctx, st))
        }
        // The user library's `...02` spellings of the same calls, over the same registry: an
        // overlay one side adds is one the other side resolves.
        sv_nid::FIOS_OVERLAY_ADD_FOR_PROCESS => cont!(fios2::overlay_add_for_process(ctx, st)),
        sv_nid::FIOS_OVERLAY_GET_INFO_FOR_PROCESS => cont!(fios2::overlay_get_info_for_process(ctx, st)),
        sv_nid::FIOS_OVERLAY_MODIFY_FOR_PROCESS => cont!(fios2::overlay_modify_for_process(ctx, st)),
        sv_nid::FIOS_OVERLAY_REMOVE_FOR_PROCESS => cont!(fios2::overlay_remove_for_process(ctx, st)),
        sv_nid::FIOS_OVERLAY_GET_LIST => cont!(fios2::overlay_get_list02(ctx, st)),
        // The list and resolves are the exceptions: flat arguments, not syscall args blocks.
        sv_nid::FIOS_OVERLAY_RESOLVE_SYNC => cont!(fios2::overlay_resolve_sync02(ctx, st)),
        sv_nid::FIOS_OVERLAY_RESOLVE_WITH_RANGE_SYNC => {
            cont!(fios2::overlay_resolve_with_range_sync02(ctx, st))
        }
        sv_nid::FIOS_OVERLAY_THREAD_IS_DISABLED => cont!(fios2::overlay_thread_is_disabled(ctx, st)),
        sv_nid::FIOS_OVERLAY_THREAD_SET_DISABLED => cont!(fios2::overlay_thread_set_disabled(ctx, st)),
        fios2_nid::DH_OPEN_SYNC => cont!(fios2::dh_open_sync(ctx, st)),
        fios2_nid::DH_READ_SYNC => cont!(fios2::dh_read_sync(ctx, st)),
        fios2_nid::DH_STAT_SYNC => cont!(fios2::dh_stat_sync(ctx, st)),
        fios2_nid::DH_CHSTAT_SYNC => cont!(fios2::dh_chstat_sync(ctx, st)),
        fios2_nid::DH_SYNC_SYNC => cont!(fios2::dh_sync_sync(ctx, st)),
        fios2_nid::DH_CLOSE_SYNC => cont!(fios2::dh_close_sync(ctx, st)),

        // --- SceLibDbg: the title's own assertions and log lines -----------------
        dbg_nid::ASSERTION_HANDLER => cont!(dbg::assertion_handler(ctx, st)),
        dbg_nid::LOGGING_HANDLER => cont!(dbg::logging_handler(ctx, st)),
        dbg_nid::SET_MINIMUM_LOG_LEVEL => cont!(dbg::set_minimum_log_level(ctx, st)),

        // --- process ------------------------------------------------------------
        pm_nid::LIBC_GETTIMEOFDAY => cont!(processmgr::libc_gettimeofday(ctx, st)),
        pm_nid::CALL_ABORT_HANDLER => processmgr::call_abort_handler(ctx, st),

        // --- sysmem: memory blocks ---------------------------------------------
        sm_nid::ALLOC_MEM_BLOCK => cont!(sysmem::alloc_mem_block(ctx, st)),
        sm_nid::GET_MEM_BLOCK_BASE => cont!(sysmem::get_mem_block_base(ctx, st)),
        sm_nid::FREE_MEM_BLOCK => cont!(sysmem::free_mem_block(ctx, st)),
        sm_nid::SET_GPO => cont!(sysmem::set_gpo(ctx, st)),
        sm_nid::DEBUG_LED_INVOKE_HANDLE0 | sm_nid::DEBUG_LED_INVOKE_HANDLE1 => {
            cont!(sysmem::debug_led_invoke(ctx, st))
        }
        sm_nid::FIND_MEM_BLOCK_BY_ADDR => cont!(sysmem::find_mem_block_by_addr(ctx, st)),
        sm_nid::GET_MEM_BLOCK_INFO_BY_ADDR => cont!(sysmem::get_mem_block_info_by_addr(ctx, st)),
        sm_nid::GET_MEM_BLOCK_INFO_BY_RANGE => cont!(sysmem::get_mem_block_info_by_range(ctx, st)),
        sm_nid::GET_MODEL | sm_nid::GET_MODEL_FOR_CDIALOG => cont!(sysmem::get_model(ctx, st)),
        sm_nid::IS_PS_VITA_TV => cont!(sysmem::is_ps_vita_tv(ctx, st)),
        sm_nid::CHECK_MODEL_CAPABILITY => cont!(sysmem::check_model_capability(ctx, st)),
        sm_nid::GET_CPU_ID => cont!(libkernel::get_cpu_id(ctx, st)),
        sm_nid::GET_FREE_MEMORY_SIZE => cont!(sysmem::get_free_memory_size(ctx, st)),
        sm_nid::ALLOC_MEM_BLOCK_FOR_VM => cont!(sysmem::alloc_mem_block_for_vm(ctx, st)),
        sm_nid::OPEN_VM_DOMAIN | sm_nid::CLOSE_VM_DOMAIN => cont!(sysmem::switch_vm_domain(ctx, st)),
        sm_nid::SYNC_VM_DOMAIN => cont!(sysmem::sync_vm_domain(ctx, st)),

        // --- display ------------------------------------------------------------
        display_nid::SET_FRAME_BUF => cont!(display::set_frame_buf(ctx, st)),
        display_nid::GET_FRAME_BUF => cont!(display::get_frame_buf(ctx, st)),
        display_nid::GET_FRAME_BUF_UNDERSCORE => {
            cont!(display::get_frame_buf_underscore(ctx, st))
        }
        display_nid::SET_FRAME_BUF_UNDERSCORE => {
            cont!(display::set_frame_buf_underscore(ctx, st))
        }
        // A real timed vblank wait (parks under the preemptive scheduler).
        //
        // The `CB` spellings share each handler. A `CB` wait additionally runs the
        // calling thread's pending callbacks, and here that is already true of every
        // wait: this engine delivers callbacks at host-call boundaries, which is where
        // a parked thread resumes. So the difference hardware draws - whether THIS wait
        // is a delivery point - does not exist for us, and folding them is exact rather
        // than an approximation.
        display_nid::WAIT_VBLANK_START_MULTI | display_nid::WAIT_VBLANK_START_MULTI_CB => {
            display::wait_vblank_start_multi(ctx, st)
        }
        display_nid::WAIT_VBLANK_START | display_nid::WAIT_VBLANK_START_CB => {
            display::wait_vblank_start(ctx, st)
        }
        display_nid::WAIT_SET_FRAME_BUF | display_nid::WAIT_SET_FRAME_BUF_CB => {
            display::wait_set_frame_buf(ctx, st)
        }
        display_nid::WAIT_SET_FRAME_BUF_MULTI | display_nid::WAIT_SET_FRAME_BUF_MULTI_CB => {
            display::wait_set_frame_buf_multi(ctx, st)
        }
        display_nid::GET_VCOUNT => cont!(display::get_vcount(ctx, st)),
        display_nid::GET_REFRESH_RATE => cont!(display::get_refresh_rate(ctx, st)),
        display_nid::GET_PRIMARY_HEAD => cont!(display::get_primary_head(ctx, st)),

        // --- ctrl: input --------------------------------------------------------
        ctrl_nid::PEEK_BUFFER_POSITIVE | ctrl_nid::PEEK_BUFFER_POSITIVE_EXT => {
            cont!(ctrl::peek_buffer_positive(ctx, st))
        }
        // The "2" spellings report the shoulders as L1/R1 - see `ctrl::shoulders_as_l1_r1`.
        ctrl_nid::PEEK_BUFFER_POSITIVE2 | ctrl_nid::PEEK_BUFFER_POSITIVE_EXT2 => {
            cont!(ctrl::peek_buffer_v2(ctx, st, false))
        }
        ctrl_nid::PEEK_BUFFER_NEGATIVE2 => cont!(ctrl::peek_buffer_v2(ctx, st, true)),
        ctrl_nid::READ_BUFFER_POSITIVE_EXT => ctrl::read_buffer(ctx, st, false, false),
        ctrl_nid::READ_BUFFER_POSITIVE2 | ctrl_nid::READ_BUFFER_POSITIVE_EXT2 => ctrl::read_buffer(ctx, st, false, true),
        ctrl_nid::READ_BUFFER_NEGATIVE2 => ctrl::read_buffer(ctx, st, true, true),
        ctrl_nid::READ_BUFFER_POSITIVE => ctrl::read_buffer_positive(ctx, st),
        ctrl_nid::PEEK_BUFFER_NEGATIVE => cont!(ctrl::peek_buffer_negative(ctx, st)),
        ctrl_nid::READ_BUFFER_NEGATIVE => ctrl::read_buffer_negative(ctx, st),
        ctrl_nid::SET_SAMPLING_MODE => cont!(ctrl::set_sampling_mode(ctx, st, 0)),
        ctrl_nid::SET_SAMPLING_MODE_EXT => cont!(ctrl::set_sampling_mode(ctx, st, 1)),
        ctrl_nid::GET_SAMPLING_MODE => cont!(ctrl::get_sampling_mode(ctx, st, 0)),
        ctrl_nid::GET_SAMPLING_MODE_EXT => cont!(ctrl::get_sampling_mode(ctx, st, 1)),
        ctrl_nid::IS_MULTI_CONTROLLER_SUPPORTED => {
            cont!(ctrl::is_multi_controller_supported(ctx, st))
        }
        ctrl_nid::GET_CONTROLLER_PORT_INFO => {
            cont!(ctrl::get_controller_port_info(ctx, st))
        }

        // --- ngs / audio --------------------------------------------------------
        ngs_nid::SYSTEM_GET_REQUIRED_MEMORY_SIZE
        | ngs_nid::SYSTEM_GET_REQUIRED_MEMORY_SIZE_INTERNAL => {
            cont!(ngs::system_get_required_memory_size(ctx, st))
        }
        ngs_nid::SYSTEM_INIT => cont!(ngs::system_init(ctx, st)),
        ngs_nid::RACK_GET_REQUIRED_MEMORY_SIZE
        | ngs_nid::RACK_GET_REQUIRED_MEMORY_SIZE_INTERNAL => {
            cont!(ngs::rack_get_required_memory_size(ctx, st))
        }
        ngs_nid::RACK_INIT => cont!(ngs::rack_init(ctx, st)),
        ngs_nid::RACK_GET_VOICE_HANDLE | ngs_nid::RACK_GET_VOICE_HANDLE_INTERNAL => {
            cont!(ngs::rack_get_voice_handle(ctx, st))
        }
        ngs_nid::VOICE_GET_STATE_DATA => cont!(ngs::voice_get_state_data(ctx, st)),
        ngs_nid::VOICE_LOCK_PARAMS => cont!(ngs::voice_lock_params(ctx, st)),
        ngs_nid::VOICE_DEF_GET_SIMPLE_ATRAC9
        | ngs_nid::VOICE_DEF_GET_MASTER_BUSS
        | ngs_nid::VOICE_DEF_GET_REVERB_BUSS
        | ngs_nid::VOICE_DEF_GET_EQ_BUSS
        | ngs_nid::VOICE_DEF_GET_SIMPLE_VOICE
        | ngs_nid::VOICE_DEF_GET_MIXER_BUSS
        | ngs_nid::VOICE_DEF_GET_COMPRESSOR_BUSS
        | ngs_nid::VOICE_DEF_GET_DELAY_BUSS
        | ngs_nid::VOICE_DEF_GET_DISTORTION_BUSS
        | ngs_nid::VOICE_DEF_GET_COMPRESSOR_SIDE_CHAIN_BUSS
        | ngs_nid::VOICE_DEF_GET_SCREAM_ATRAC9_VOICE
        | ngs_nid::VOICE_DEF_GET_SCREAM_VOICE
        | ngs_nid::VOICE_DEF_GET_TEMPLATE1
        | ngs_nid::VOICE_DEF_GET_ATRAC9_VOICE
        | ngs_nid::VOICE_DEF_GET_SAS_EMU_VOICE
        | ngs_nid::VOICE_DEF_GET_PAUSER_BUSS
        | ngs_nid::VOICE_DEF_GET_PITCH_SHIFT_BUSS
        | ngs_nid::VOICE_DEF_GET_ATRAC9_VOICE_INTERNAL
        | ngs_nid::VOICE_DEF_GET_COMPRESSOR_BUSS_INTERNAL
        | ngs_nid::VOICE_DEF_GET_COMPRESSOR_SIDE_CHAIN_BUSS_INTERNAL
        | ngs_nid::VOICE_DEF_GET_DELAY_BUSS_INTERNAL
        | ngs_nid::VOICE_DEF_GET_DISTORTION_BUSS_INTERNAL
        | ngs_nid::VOICE_DEF_GET_ENVELOPE_BUSS_INTERNAL
        | ngs_nid::VOICE_DEF_GET_EQ_BUSS_INTERNAL
        | ngs_nid::VOICE_DEF_GET_MASTER_BUSS_INTERNAL
        | ngs_nid::VOICE_DEF_GET_MIXER_BUSS_INTERNAL
        | ngs_nid::VOICE_DEF_GET_PAUSER_BUSS_INTERNAL
        | ngs_nid::VOICE_DEF_GET_PITCH_SHIFT_BUSS_INTERNAL
        | ngs_nid::VOICE_DEF_GET_REVERB_BUSS_INTERNAL
        | ngs_nid::VOICE_DEF_GET_SAS_EMU_VOICE_INTERNAL
        | ngs_nid::VOICE_DEF_GET_SCREAM_ATRAC9_VOICE_INTERNAL
        | ngs_nid::VOICE_DEF_GET_SCREAM_VOICE_INTERNAL
        | ngs_nid::VOICE_DEF_GET_SIMPLE_ATRAC9_INTERNAL
        | ngs_nid::VOICE_DEF_GET_SIMPLE_VOICE_INTERNAL
        | ngs_nid::VOICE_DEF_GET_TEMPLATE1_INTERNAL
        | ngs_nid::VOICE_DEF_GET_ENVELOPE_BUSS => {
            // One blob per definition, the internal getters keying the same blob as
            // their user forms - the pointer is the only thing a rack description
            // says about what it is made of.
            let addr = ngs::voice_def_get_for(st, func_nid);
            ctx.ret(addr);
            SvcOutcome::Continue
        }
        ngs_nid::PATCH_CREATE_ROUTING => cont!(ngs::patch_create_routing(ctx, st)),
        ngs_nid::VOICE_GET_OUTPUT_PATCH => cont!(ngs::voice_get_output_patch(ctx, st)),
        // The remaining NGS calls are state transitions / per-frame pumps that
        // succeed silently: update/flags/release, voice play/keyoff/kill/pause/
        // resume, param unlock, callbacks, bypass, patch info,
        // out-of-range query (0 = in range).
        ngs_nid::SYSTEM_UPDATE => cont!(ngs::system_update(ctx, st)),
        ngs_nid::VOICE_UNLOCK_PARAMS => cont!(ngs::voice_unlock_params(ctx, st)),
        ngs_nid::VOICE_SET_PARAMS_BLOCK => cont!(ngs::voice_set_params_block(ctx, st)),
        // The callbacks a streaming title lives by: the player module's buffer-boundary
        // callback and the voice-finished one. See `ngs::player_event_calls`.
        ngs_nid::VOICE_SET_MODULE_CALLBACK => cont!(ngs::voice_set_module_callback(ctx, st)),
        ngs_nid::VOICE_SET_FINISHED_CALLBACK => cont!(ngs::voice_set_finished_callback(ctx, st)),
        // Releasing a rack (or the whole system) stops its voices - see `ngs::rack_release`.
        ngs_nid::RACK_RELEASE => cont!(ngs::rack_release(ctx, st)),
        ngs_nid::SYSTEM_RELEASE => cont!(ngs::system_release(ctx, st)),
        // The callback is where a parameter block that FAILS VALIDATION is reported. This NGS
        // applies what it can read and never range-checks a block into an error, so there is
        // nothing to deliver and registering succeeds. If validation is ever added, this is
        // the callback it must call.
        ngs_nid::SYSTEM_SET_PARAM_ERROR_CALLBACK => cont!(ctx.ret(0)),
        ngs_nid::SYSTEM_SET_FLAGS
        | ngs_nid::VOICE_BYPASS_MODULE
        | ngs_nid::VOICE_GET_PARAMS_OUT_OF_RANGE
        // System lock/unlock guard the mix graph; single-thread-of-control here, so
        // there is no contention - both succeed immediately.
        | ngs_nid::SYSTEM_LOCK
        | ngs_nid::SYSTEM_UNLOCK => cont!(ctx.ret(0)),
        // Where a run of samples lies in an ATRAC9 stream - see `ngs::at9_get_section_details`.
        ngs_nid::AT9_GET_SECTION_DETAILS => cont!(ngs::at9_get_section_details(ctx, st)),
        // Sizes the title's volume matrix - see `ngs::patch_get_info`.
        ngs_nid::PATCH_GET_INFO => cont!(ngs::patch_get_info(ctx, st)),
        // Takes a patch out of the mix graph - see `ngs::patch_remove_routing`.
        ngs_nid::PATCH_REMOVE_ROUTING => cont!(ngs::patch_remove_routing(ctx, st)),
        ngs_nid::VOICE_PLAY => cont!(ngs::voice_play(ctx, st)),
        // The routing volumes: without these every voice mixes at unity and the sum
        // clips. See `ngs::voice_patch_set_volume`.
        ngs_nid::VOICE_PATCH_SET_VOLUME => cont!(ngs::voice_patch_set_volume(ctx, st)),
        ngs_nid::VOICE_PATCH_SET_VOLUMES => cont!(ngs::voice_patch_set_volumes(ctx, st)),
        ngs_nid::VOICE_PATCH_SET_VOLUMES_MATRIX => {
            cont!(ngs::voice_patch_set_volumes_matrix(ctx, st))
        }
        ngs_nid::VOICE_KEY_OFF | ngs_nid::VOICE_KILL => cont!(ngs::voice_stop(ctx, st)),
        ngs_nid::VOICE_PAUSE => cont!(ngs::voice_set_paused(ctx, st, true)),
        ngs_nid::VOICE_RESUME => cont!(ngs::voice_set_paused(ctx, st, false)),
        ngs_nid::VOICE_INIT => cont!(ngs::voice_init(ctx, st)),
        ngs_nid::VOICE_GET_INFO => cont!(ngs::voice_get_info(ctx, st)),
        audio_nid::OUT_OPEN_PORT => cont!(audio::out_open_port(ctx, st)),
        audio_nid::OUT_OUTPUT => audio::out_output(ctx, st),
        audio_nid::OUT_SET_VOLUME => cont!(audio::out_set_volume(ctx, st)),
        audio_nid::OUT_RELEASE_PORT => cont!(audio::out_release_port(ctx, st)),
        audio_nid::OUT_GET_ADOPT => cont!(audio::out_get_adopt(ctx, st)),
        audio_nid::OUT_GET_REST_SAMPLE => cont!(audio::out_get_rest_sample(ctx, st)),
        audio_nid::OUT_GET_CONFIG => cont!(audio::out_get_config(ctx, st)),
        audio_nid::OUT_SET_ADOPT_MODE => cont!(audio::out_set_adopt_mode(ctx, st)),
        audio_nid::OUT_SET_EFFECT_TYPE => cont!(audio::out_set_effect_type(ctx, st)),
        audio_nid::OUT_SET_PORT_VOLUME_FOR_USER => {
            cont!(audio::out_set_port_volume_for_user(ctx, st))
        }

        // --- pvf: font library --------------------------------------------------
        pvf_nid::NEW_LIB => cont!(pvf::new_lib(ctx, st)),
        pvf_nid::DONE_LIB => cont!(pvf::done_lib(ctx, st)),
        pvf_nid::OPEN => cont!(pvf::open(ctx, st)),
        pvf_nid::OPEN_USER_FILE => cont!(pvf::open_user_file(ctx, st)),
        pvf_nid::OPEN_USER_MEMORY => cont!(pvf::open_user_memory(ctx, st)),
        pvf_nid::CLOSE => cont!(pvf::close(ctx, st)),
        pvf_nid::SET_EM => cont!(pvf::set_em(ctx, st)),
        pvf_nid::SET_RESOLUTION => cont!(pvf::set_resolution(ctx, st)),
        pvf_nid::SET_CHAR_SIZE => cont!(pvf::set_char_size(ctx, st)),
        pvf_nid::SET_SKEW_VALUE => cont!(pvf::set_skew_value(ctx, st)),
        pvf_nid::IS_ELEMENT => cont!(pvf::is_element(ctx, st)),
        pvf_nid::GET_FONT_INFO => cont!(pvf::get_font_info(ctx, st)),
        pvf_nid::GET_CHAR_INFO => cont!(pvf::get_char_info(ctx, st)),
        pvf_nid::GET_CHAR_IMAGE_RECT => cont!(pvf::get_char_image_rect(ctx, st)),
        pvf_nid::GET_CHAR_GLYPH_IMAGE => cont!(pvf::get_char_glyph_image(ctx, st)),
        pvf_nid::PIXEL_TO_POINT_H => cont!(pvf::pixel_to_point_h(ctx, st)),
        pvf_nid::PIXEL_TO_POINT_V => cont!(pvf::pixel_to_point_v(ctx, st)),
        pvf_nid::POINT_TO_PIXEL_H => cont!(pvf::point_to_pixel_h(ctx, st)),
        pvf_nid::POINT_TO_PIXEL_V => cont!(pvf::point_to_pixel_v(ctx, st)),
        pvf_nid::SET_ALT_CHARACTER_CODE => cont!(pvf::set_alt_character_code(ctx, st)),

        // --- processmgr: process param, std streams, time ----------------------
        pm_nid::IS_GAME_BUDGET => cont!(processmgr::is_game_budget(ctx, st)),
        pm_nid::IS_CDIALOG_AVAILABLE => cont!(processmgr::is_cdialog_available(ctx, st)),
        pm_nid::GET_PROCESS_PARAM => cont!(processmgr::get_process_param(ctx, st)),
        pm_nid::GET_STDIN => cont!(processmgr::get_stdin(ctx, st)),
        pm_nid::GET_STDOUT => cont!(processmgr::get_stdout(ctx, st)),
        pm_nid::GET_STDERR => cont!(processmgr::get_stderr(ctx, st)),
        pm_nid::LIBC_TIME => cont!(processmgr::libc_time(ctx, st)),
        pm_nid::LIBC_GMTIME_R | pm_nid::LIBC_LOCALTIME_R => cont!(processmgr::libc_gmtime_r(ctx, st)),
        pm_nid::LIBC_MKTIME => cont!(processmgr::libc_mktime(ctx, st)),
        pm_nid::LIBC_CLOCK => cont!(processmgr::libc_clock(ctx, st)),
        pm_nid::POWER_TICK | pm_nid::POWER_LOCK | pm_nid::POWER_UNLOCK => cont!(ctx.ret(0)),
        pm_nid::GET_CURRENT_PROCESS => cont!(threadmgr::get_process_id(ctx, st)),
        pm_nid::GET_REMOTE_PROCESS_TIME => libkernel::get_remote_process_time(ctx, st),
        pm_nid::GET_PROCESS_TIME_CORE => libkernel::get_process_time(ctx, st),
        pm_nid::GET_PROCESS_TIME_WIDE_CORE => libkernel::get_process_time_wide(ctx, st),
        pm_nid::GET_PROCESS_TIME_LOW_CORE => cont!(libkernel::get_process_time_low(ctx, st)),

        // --- services: sysmodule / net / http / np / rtc / apputil / touch -----
        sv_nid::SYSMODULE_IS_LOADED => cont!(services::sysmodule::sysmodule_is_loaded(ctx, st)),
        sv_nid::SYSMODULE_LOAD_MODULE => cont!(services::sysmodule::sysmodule_load_module(ctx, st)),
        sv_nid::SYSMODULE_UNLOAD_MODULE => cont!(services::sysmodule::sysmodule_unload_module(ctx, st)),
        sv_nid::SYSMODULE_IS_LOADED_INTERNAL => {
            cont!(services::sysmodule::sysmodule_is_loaded_internal(ctx, st))
        }
        sv_nid::SYSMODULE_LOAD_MODULE_INTERNAL => {
            cont!(services::sysmodule::sysmodule_load_module_internal(ctx, st))
        }
        sv_nid::SYSMODULE_LOAD_MODULE_INTERNAL_WITH_ARG => {
            cont!(services::sysmodule::sysmodule_load_module_internal_with_arg(ctx, st))
        }
        sv_nid::SYSMODULE_UNLOAD_MODULE_INTERNAL => {
            cont!(services::sysmodule::sysmodule_unload_module_internal(ctx, st))
        }
        sv_nid::SYSMODULE_UNLOAD_MODULE_INTERNAL_WITH_ARG => {
            cont!(services::sysmodule::sysmodule_unload_module_internal_with_arg(ctx, st))
        }
        sv_nid::NET_CTL_INET_GET_STATE => cont!(services::netctl::netctl_inet_get_state(ctx, st)),
        sv_nid::NET_CTL_INET_GET_INFO => cont!(services::netctl::netctl_inet_get_info(ctx, st)),
        sv_nid::NET_CTL_INET_REGISTER_CALLBACK => cont!(services::netctl::netctl_register_callback(ctx, st)),
        sv_nid::NET_CTL_CHECK_CALLBACK => cont!(services::netctl::net_check_callback(ctx, st)),
        sv_nid::NP_REGISTER_SERVICE_STATE_CALLBACK => {
            cont!(services::np::np_register_service_state_callback(ctx, st))
        }
        sv_nid::NP_CHECK_CALLBACK => cont!(services::np::np_check_callback(ctx, st)),
        sv_nid::NP_BASIC_GET_FRIEND_LIST_ENTRY_COUNT => {
            cont!(services::np::np_basic_get_friend_list_entry_count(ctx, st))
        }
        sv_nid::RTC_GET_CURRENT_CLOCK | sv_nid::RTC_GET_CURRENT_CLOCK_UNDERSCORE => {
            cont!(services::rtc::rtc_get_current_clock(ctx, st))
        }
        sv_nid::RTC_SET_TIME64_T => cont!(services::rtc::rtc_set_time64_t(ctx, st)),
        // SceAppUtil: the app-event queue (permanently empty offline) and the savedata
        // remove/quota pair, both of which act on the real guest filesystem.
        sv_nid::APPUTIL_RECEIVE_APP_EVENT => cont!(services::app_util::apputil_receive_app_event(ctx, st)),
        sv_nid::APPUTIL_APP_EVENT_PARSE_NEAR_GIFT
        | sv_nid::APPUTIL_APP_EVENT_PARSE_NP_BASIC_JOINABLE_PRESENCE
        | sv_nid::APPUTIL_APP_EVENT_PARSE_NP_INVITE_MESSAGE
        | sv_nid::APPUTIL_APP_EVENT_PARSE_LIVE_AREA
        | sv_nid::APPUTIL_APP_EVENT_PARSE_SCREENSHOT_NOTIFICATION
        | sv_nid::APPUTIL_APP_EVENT_PARSE_NP_APP_DATA_MESSAGE => {
            cont!(services::app_util::apputil_app_event_parse(ctx, st))
        }
        sv_nid::APPUTIL_SAVEDATA_DATA_REMOVE => cont!(services::app_util::apputil_savedata_data_remove(ctx, st)),
        sv_nid::APPUTIL_SAVEDATA_GET_QUOTA => cont!(services::app_util::apputil_savedata_get_quota(ctx, st)),
        // SceAppUtil: the photo, music and cache mounts and the PSP savedata import,
        // all of which act on real host state - see `services`.
        sv_nid::APPUTIL_PHOTO_MOUNT => cont!(services::app_util::apputil_photo_mount(ctx, st)),
        sv_nid::APPUTIL_PHOTO_UMOUNT => cont!(services::app_util::apputil_photo_umount(ctx, st)),
        sv_nid::APPUTIL_MUSIC_MOUNT => cont!(services::app_util::apputil_music_mount(ctx, st)),
        sv_nid::APPUTIL_MUSIC_UMOUNT => cont!(services::app_util::apputil_music_umount(ctx, st)),
        sv_nid::APPUTIL_CACHE_MOUNT => cont!(services::app_util::apputil_cache_mount(ctx, st)),
        sv_nid::APPUTIL_CACHE_UMOUNT => cont!(services::app_util::apputil_cache_umount(ctx, st)),
        sv_nid::APPUTIL_PSP_SAVE_DATA_LOAD => {
            cont!(services::app_util::apputil_psp_save_data_load(ctx, st))
        }
        sv_nid::NET_CTL_INET_GET_RESULT | sv_nid::NET_CTL_ADHOC_GET_RESULT => {
            cont!(services::netctl::net_ctl_get_result(ctx, st))
        }
        sv_nid::APPMGR_RECEIVE_SYSTEM_EVENT | sv_nid::APPMGR_RECEIVE_SYSTEM_EVENT_UNDERSCORE => {
            cont!(services::appmgr::appmgr_receive_system_event(ctx, st))
        }
        // Ends the run rather than returning: the title asked to be replaced.
        sv_nid::APPMGR_LOAD_EXEC => services::appmgr::appmgr_load_exec(ctx, st),
        sv_nid::APPMGR_LOAD_EXEC_UNDERSCORE => {
            services::appmgr::appmgr_load_exec_underscore(ctx, st)
        }
        sv_nid::APP_MGR_SET_NETWORK_DISCONNECTION_WARNING_DIALOG_STATE_UNDERSCORE => {
            cont!(services::appmgr::appmgr_set_network_dialog_state_underscore(ctx, st))
        }
        sv_nid::SHUTTER_SOUND_PLAY => cont!(services::app_util::shutter_sound_play(ctx, st)),
        sv_nid::SCREENSHOT_ENABLE => cont!(services::app_util::screenshot_enable(ctx, st)),
        sv_nid::SCREENSHOT_DISABLE => cont!(services::app_util::screenshot_disable(ctx, st)),
        sv_nid::SCREENSHOT_SET_PARAM => cont!(services::app_util::screenshot_set_param(ctx, st)),
        sv_nid::SCREENSHOT_SET_OVERLAY_IMAGE => cont!(services::app_util::screenshot_set_overlay(ctx, st)),
        sv_nid::SCREENSHOT_ENABLE_NOTIFICATION => cont!(services::app_util::screenshot_enable_notification(ctx, st)),
        sv_nid::SCREENSHOT_CAPTURE => services::app_util::screenshot_capture(ctx, st),
        sv_nid::PHOTO_EXPORT_FROM_DATA => services::app_util::photo_export_from_data(ctx, st),
        sv_nid::PHOTO_EXPORT_FROM_FILE => services::app_util::photo_export_from_file(ctx, st),
        sv_nid::PHOTO_EXPORT_IS_AVAILABLE_FROM_DATA => {
            cont!(services::app_util::photo_export_is_available_from_data(ctx, st))
        }
        sv_nid::PHOTO_EXPORT_IS_AVAILABLE_FROM_FILE => {
            cont!(services::app_util::photo_export_is_available_from_file(ctx, st))
        }
        // SceNp, offline: see the module's own section for why each of these reports
        // signed-out rather than fabricating an account, a ticket or a friend list.
        sv_nid::NP_GET_SERVICE_STATE => cont!(services::np::np_get_service_state(ctx, st)),
        sv_nid::NP_BASIC_GET_FRIEND_LIST_ENTRIES => {
            cont!(services::np::np_basic_get_friend_list_entries(ctx, st))
        }
        sv_nid::NP_BASIC_GET_GAME_JOINING_PRESENCE => {
            cont!(services::np::np_basic_get_game_joining_presence(ctx, st))
        }
        sv_nid::NP_BASIC_SET_IN_GAME_PRESENCE | sv_nid::NP_BASIC_UNREGISTER_HANDLER => {
            cont!(services::np::np_basic_presence_ok(ctx, st))
        }
        sv_nid::NP_AUTH_DESTROY_REQUEST => cont!(services::np::np_auth_destroy_request(ctx, st)),
        sv_nid::NP_SNS_FACEBOOK_CREATE_REQUEST => {
            cont!(services::np::np_sns_facebook_create_request(ctx, st))
        }
        sv_nid::NP_SNS_FACEBOOK_DELETE_REQUEST => {
            cont!(services::np::np_sns_facebook_delete_request(ctx, st))
        }
        sv_nid::NP_SNS_FACEBOOK_ABORT_REQUEST => {
            cont!(services::np::np_sns_facebook_abort_request(ctx, st))
        }
        sv_nid::NP_SNS_FACEBOOK_GET_LONG_ACCESS_TOKEN => {
            cont!(services::np::np_sns_facebook_get_long_access_token(ctx, st))
        }
        sv_nid::NP_AUTH_CREATE_START_REQUEST
        | sv_nid::NP_AUTH_GET_TICKET
        | sv_nid::NP_AUTH_GET_TICKET_PARAM
        | sv_nid::NP_AUTH_GET_ENTITLEMENT_BY_ID
        | sv_nid::NP_AUTH_GET_ENTITLEMENT_ID_LIST => cont!(services::np::np_auth_signed_out(ctx, st)),
        sv_nid::NP_ACTIVITY_POST_STATUS => cont!(services::np::np_activity_post_status(ctx, st)),
        sv_nid::RTC_GET_CURRENT_CLOCK_LOCAL_TIME
        | sv_nid::RTC_GET_CURRENT_CLOCK_LOCAL_TIME_UNDERSCORE => {
            cont!(services::rtc::rtc_get_current_clock_local_time(ctx, st))
        }
        sv_nid::RTC_GET_CURRENT_TICK | sv_nid::RTC_GET_CURRENT_TICK_UNDERSCORE => {
            cont!(services::rtc::rtc_get_current_tick(ctx, st))
        }
        sv_nid::RTC_GET_ACCUMULATIVE_TIME => cont!(services::rtc::rtc_get_accumulative_time(ctx, st)),
        sv_nid::RTC_GET_TICK_RESOLUTION => cont!(services::rtc::rtc_get_tick_resolution(ctx, st)),
        sv_nid::RTC_CONVERT_UTC_TO_LOCAL_TIME
        | sv_nid::RTC_CONVERT_LOCAL_TIME_TO_UTC
        | sv_nid::RTC_CONVERT_UTC_TO_LOCAL_TIME_UNDERSCORE
        | sv_nid::RTC_CONVERT_LOCAL_TIME_TO_UTC_UNDERSCORE => {
            cont!(services::rtc::rtc_convert_time_zone(ctx, st))
        }
        sv_nid::RTC_GET_TICK => cont!(services::rtc::rtc_get_tick(ctx, st)),
        sv_nid::RTC_GET_TIME64_T => cont!(services::rtc::rtc_get_time64_t(ctx, st)),
        sv_nid::RTC_GET_WIN32_FILE_TIME => cont!(services::rtc::rtc_get_win32_file_time(ctx, st)),
        sv_nid::RTC_GET_TIME_T => cont!(services::rtc::rtc_get_time_t(ctx, st)),
        sv_nid::RTC_GET_CURRENT_NETWORK_TICK
        | sv_nid::RTC_GET_CURRENT_NETWORK_TICK_UNDERSCORE => {
            cont!(services::rtc::rtc_get_current_network_tick(ctx, st))
        }
        sv_nid::RTC_SET_TICK => cont!(services::rtc::rtc_set_tick(ctx, st)),
        // The sceRtcTickAdd* family, by unit. `true` marks the forms whose count is a
        // 64-bit SceLong64 (an aligned register pair), `false` a plain int.
        sv_nid::RTC_TICK_ADD_TICKS => cont!(services::rtc::rtc_tick_add_fixed(ctx, 1, true)),
        sv_nid::RTC_TICK_ADD_MICROSECONDS => cont!(services::rtc::rtc_tick_add_fixed(ctx, 1, true)),
        sv_nid::RTC_TICK_ADD_SECONDS => cont!(services::rtc::rtc_tick_add_fixed(ctx, 1_000_000, true)),
        sv_nid::RTC_TICK_ADD_MINUTES => cont!(services::rtc::rtc_tick_add_fixed(ctx, 60_000_000, true)),
        sv_nid::RTC_TICK_ADD_HOURS => cont!(services::rtc::rtc_tick_add_fixed(ctx, 3_600_000_000, false)),
        sv_nid::RTC_TICK_ADD_DAYS => {
            cont!(services::rtc::rtc_tick_add_fixed(ctx, 86_400_000_000, false))
        }
        sv_nid::RTC_TICK_ADD_WEEKS => {
            cont!(services::rtc::rtc_tick_add_fixed(ctx, 7 * 86_400_000_000, false))
        }
        sv_nid::RTC_TICK_ADD_MONTHS => cont!(services::rtc::rtc_tick_add_calendar(ctx, 1)),
        sv_nid::RTC_TICK_ADD_YEARS => cont!(services::rtc::rtc_tick_add_calendar(ctx, 12)),
        sv_nid::MOTION_GET_STATE => cont!(services::motion::motion_get_state(ctx, st)),
        // Motion tuning knobs. The modelled device is perfectly still and perfectly
        // level, so a deadband and a tilt correction change nothing about what
        // `sceMotionGetState` reports - but they are accepted, because refusing them
        // would fail a title's sensor setup for a setting that cannot matter here.
        // ...and they are HELD, because each has a getter that reads it back.
        sv_nid::MOTION_SET_DEADBAND => cont!(services::motion::motion_set_tuning(ctx, st, false)),
        sv_nid::MOTION_SET_TILT_CORRECTION => cont!(services::motion::motion_set_tuning(ctx, st, true)),
        sv_nid::MOTION_GET_DEADBAND => cont!(services::motion::motion_get_tuning(ctx, st, false)),
        sv_nid::MOTION_GET_TILT_CORRECTION => cont!(services::motion::motion_get_tuning(ctx, st, true)),
        sv_nid::MOTION_ROTATE_YAW => cont!(services::motion::motion_rotate_yaw(ctx, st)),
        sv_nid::RTC_GET_DAY_OF_WEEK => cont!(services::rtc::rtc_get_day_of_week(ctx, st)),
        sv_nid::RTC_FORMAT_RFC3339 => cont!(services::rtc::rtc_format_rfc3339(ctx, st)),
        sv_nid::RTC_GET_DAYS_IN_MONTH => cont!(services::rtc::rtc_get_days_in_month(ctx, st)),
        sv_nid::RTC_IS_LEAP_YEAR => cont!(services::rtc::rtc_is_leap_year(ctx, st)),
        sv_nid::RTC_CHECK_VALID => cont!(services::rtc::rtc_check_valid(ctx, st)),
        sv_nid::RTC_COMPARE_TICK => cont!(services::rtc::rtc_compare_tick(ctx, st)),
        sv_nid::RTC_SET_TIME_T => cont!(services::rtc::rtc_set_time_t(ctx, st)),
        sv_nid::RTC_SET_WIN32_FILE_TIME => cont!(services::rtc::rtc_set_win32_file_time(ctx, st)),
        sv_nid::RTC_GET_DOS_TIME => cont!(services::rtc::rtc_get_dos_time(ctx, st)),
        sv_nid::RTC_SET_DOS_TIME => cont!(services::rtc::rtc_set_dos_time(ctx, st)),
        sv_nid::RTC_FORMAT_RFC3339_LOCAL_TIME => {
            cont!(services::rtc::rtc_format_rfc3339_local_time(ctx, st))
        }
        sv_nid::RTC_PARSE_RFC3339 => cont!(services::rtc::rtc_parse_rfc3339(ctx, st)),
        sv_nid::RTC_FORMAT_RFC2822_LOCAL_TIME => {
            cont!(services::rtc::rtc_format_rfc2822_local_time(ctx, st))
        }
        sv_nid::RTC_FORMAT_RFC2822 => cont!(services::rtc::rtc_format_rfc2822(ctx, st)),
        sv_nid::APPUTIL_SYSTEM_PARAM_GET_INT => cont!(services::app_util::apputil_system_param_get_int(ctx, st)),
        sv_nid::APPUTIL_APP_PARAM_GET_INT => cont!(services::app_util::apputil_app_param_get_int(ctx, st)),
        sv_nid::LIVE_AREA_GET_STATUS => cont!(services::appmgr::live_area_get_status(ctx, st)),
        sv_nid::APPUTIL_SYSTEM_PARAM_GET_STRING => cont!(services::app_util::apputil_system_param_get_string(ctx, st)),
        sv_nid::APPUTIL_DRM_OPEN => cont!(services::app_util::apputil_drm_open(ctx, st)),
        sv_nid::APPUTIL_DRM_CLOSE => cont!(services::app_util::apputil_drm_close(ctx, st)),
        sv_nid::APPUTIL_SAVEDATA_SLOT_GET_PARAM => {
            cont!(services::app_util::apputil_savedata_slot_get_param(ctx, st))
        }
        sv_nid::APPUTIL_SAVEDATA_SLOT_CREATE => {
            cont!(services::app_util::apputil_savedata_slot_create(ctx, st))
        }
        sv_nid::APPUTIL_SAVEDATA_SLOT_SET_PARAM => {
            cont!(services::app_util::apputil_savedata_slot_set_param(ctx, st))
        }
        sv_nid::APPUTIL_SAVEDATA_SLOT_DELETE => {
            cont!(services::app_util::apputil_savedata_slot_delete(ctx, st))
        }
        sv_nid::APPUTIL_SAVEDATA_SLOT_SEARCH => {
            cont!(services::app_util::apputil_savedata_slot_search(ctx, st))
        }
        sv_nid::APPUTIL_SAVE_SAFE_MEMORY => cont!(services::app_util::apputil_safe_memory(ctx, st, true)),
        sv_nid::APPUTIL_LOAD_SAFE_MEMORY => cont!(services::app_util::apputil_safe_memory(ctx, st, false)),
        sv_nid::APPUTIL_SAVEDATA_DATA_SAVE => {
            cont!(services::app_util::apputil_savedata_data_save(ctx, st))
        }
        sv_nid::APP_MGR_GET_APP_STATE | sv_nid::APP_MGR_GET_APP_STATE_DOUBLE_UNDERSCORE => {
            cont!(services::appmgr::app_mgr_get_app_state(ctx, st))
        }
        sv_nid::APP_MGR_IS_GAME_PROGRAM => cont!(services::appmgr::app_mgr_is_game_program(ctx, st)),
        sv_nid::FIOS_OVERLAY_GET_RECOMMENDED_SCHEDULER => {
            cont!(services::appmgr::fios_overlay_get_recommended_scheduler(ctx, st))
        }
        // Offline services with an out-param handle to hand back.
        sv_nid::NETCTL_ADHOC_REGISTER_CALLBACK => {
            cont!(services::netctl::netctl_adhoc_register_callback(ctx, st))
        }
        sv_nid::NETCTL_ADHOC_GET_IN_ADDR => cont!(services::netctl::netctl_adhoc_get_in_addr(ctx, st)),
        sv_nid::NETCTL_ADHOC_GET_STATE => cont!(services::netctl::netctl_adhoc_get_state(ctx, st)),
        sv_nid::NETCTL_ADHOC_GET_PEER_LIST => {
            cont!(services::netctl::netctl_adhoc_get_peer_list(ctx, st))
        }
        sv_nid::NETCTL_ADHOC_DISCONNECT => cont!(services::netctl::netctl_adhoc_disconnect(ctx, st)),
        sv_nid::ADHOC_MATCHING_INIT => cont!(net::adhoc_matching_init(ctx, st)),
        sv_nid::ADHOC_MATCHING_CREATE => cont!(net::adhoc_matching_create(ctx, st)),
        sv_nid::ADHOC_MATCHING_START => cont!(net::adhoc_matching_set_started(ctx, st, true)),
        sv_nid::ADHOC_MATCHING_STOP => cont!(net::adhoc_matching_set_started(ctx, st, false)),
        sv_nid::ADHOC_MATCHING_DELETE => cont!(net::adhoc_matching_delete(ctx, st)),
        sv_nid::ADHOC_MATCHING_SELECT_TARGET => cont!(net::adhoc_matching_select_target(ctx, st)),
        sv_nid::ADHOC_MATCHING_TERM => cont!(net::adhoc_matching_term(ctx, st)),
        // Both name a PEER on a context no peer has ever appeared on - see the handlers for
        // why the send REFUSES and the cancel succeeds.
        sv_nid::ADHOC_MATCHING_SEND_DATA => cont!(net::adhoc_matching_send_data(ctx, st)),
        sv_nid::ADHOC_MATCHING_CANCEL_TARGET => cont!(net::adhoc_matching_cancel_target(ctx, st)),
        sv_nid::ADHOC_MATCHING_CANCEL_TARGET_WITH_OPT => {
            cont!(net::adhoc_matching_cancel_target_with_opt(ctx, st))
        }
        sv_nid::ADHOC_MATCHING_GET_MEMBERS => cont!(net::adhoc_matching_get_members(ctx, st)),
        sv_nid::ADHOC_MATCHING_SET_HELLO_OPT => cont!(net::adhoc_matching_set_hello_opt(ctx, st)),
        sv_nid::NET_CTL_GET_NAT_INFO => cont!(services::netctl::netctl_get_nat_info(ctx, st)),
        sv_nid::APPUTIL_STORE_BROWSE => cont!(services::app_util::apputil_store_browse(ctx, st)),
        sv_nid::APPUTIL_BGDL_GET_STATUS => cont!(services::app_util::apputil_bgdl_get_status(ctx, st)),
        sv_nid::BGAPP_START => cont!(services::app_util::bgapp_start(ctx, st)),
        sv_nid::NET_CHECK_DIALOG_GET_PS3_CONNECT_INFO => {
            cont!(services::netctl::net_check_dialog_get_ps3_connect_info(ctx, st))
        }
        sv_nid::MP4_OPEN_FILE => cont!(video::mp4_open_file(ctx, st)),
        sv_nid::MP4_START_FILE_STREAMING => cont!(video::mp4_start_file_streaming(ctx, st)),
        sv_nid::MP4_CLOSE_FILE => cont!(video::mp4_close_file(ctx, st)),
        sv_nid::MP4_RELEASE_BUFFER_7B4832FE => cont!(video::mp4_release_buffer(ctx, st)),
        sv_nid::MP4_GET_NEXT_UNIT_8BE0E3D3 => cont!(video::mp4_get_next_unit(ctx, st)),
        sv_nid::MP4_GET_STREAM_INFO => cont!(video::mp4_get_stream_info(ctx, st)),
        sv_nid::MP4_STOP_FILE_STREAMING_C05DFF01 => cont!(video::mp4_stop_file_streaming(ctx, st)),
        sv_nid::MP4_ENABLE_STREAM_609E57AD => cont!(video::mp4_enable_stream(ctx, st)),
        sv_nid::MP4_GET_NEXT_SYNC_UNIT => cont!(video::mp4_get_sync_unit(ctx, st, video::SyncStep::Next)),
        sv_nid::MP4_GET_PREV_SYNC_UNIT => cont!(video::mp4_get_sync_unit(ctx, st, video::SyncStep::Prev)),
        sv_nid::MP4_JUMP_PTS => cont!(video::mp4_jump_pts(ctx, st)),
        sv_nid::MP4_PTS_TO_TIME => cont!(video::mp4_convert_time(ctx, st, true)),
        sv_nid::MP4_TIME_TO_PTS => cont!(video::mp4_convert_time(ctx, st, false)),
        sv_nid::MP4_FLUSH_FILE_READER => cont!(video::mp4_flush_file_reader(ctx, st)),
        sv_nid::MP4_RESUME_FILE_READER_CB91CEBC => cont!(video::mp4_resume_file_reader(ctx, st)),
        sv_nid::MP4_SET_AVAILABLE_BW => cont!(video::mp4_set_available_bw(ctx, st)),
        sv_nid::MP4_GET_AVAILABLE_BW => cont!(video::mp4_get_available_bw(ctx, st)),
        sv_nid::MP4_A870587F => cont!(video::mp4_a870587f(ctx, st)),
        // NOT `cont!`: a unit that is not due yet parks the caller briefly rather than being
        // refused into a spin. See `video::mp4_get_next_unit_info`.
        sv_nid::MP4_GET_NEXT_UNIT => video::mp4_get_next_unit_info(ctx, st),
        sv_nid::MP4_RESET_40351E1A => cont!(video::mp4_reset(ctx, st)),
        // NOT `cont!`: reading a unit is a STORAGE read on the device and is paced like
        // one, or the demuxer outruns the decoder. See `video::mp4_get_next_unit_data`.
        sv_nid::MP4_GET_NEXT_UNIT_DATA => video::mp4_get_next_unit_data(ctx, st),
        // SceVideodec / SceAvcdec: the guest decodes the movie itself.
        vd_nid::VIDEODEC_QUERY_MEM_SIZE => cont!(avcdec::videodec_query_mem_size(ctx, st)),
        vd_nid::VIDEODEC_INIT_LIBRARY => cont!(avcdec::videodec_init_library(ctx, st)),
        vd_nid::VIDEODEC_INIT_LIBRARY_WITH_UNMAP_MEM => {
            cont!(avcdec::videodec_init_library_with_unmap_mem(ctx, st))
        }
        vd_nid::VIDEODEC_TERM_LIBRARY => cont!(avcdec::videodec_term_library(ctx, st)),
        vd_nid::AVCDEC_QUERY_DECODER_MEM_SIZE => {
            cont!(avcdec::avcdec_query_decoder_mem_size(ctx, st))
        }
        vd_nid::AVCDEC_CREATE_DECODER => cont!(avcdec::avcdec_create_decoder(ctx, st)),
        vd_nid::AVCDEC_DELETE_DECODER => cont!(avcdec::avcdec_delete_decoder(ctx, st)),
        vd_nid::AVCDEC_DECODE_AVAILABLE_SIZE => cont!(avcdec::avcdec_decode_available_size(ctx, st)),
        // NOT `cont!`: a decode that produced nothing parks its caller, which is what lets
        // a browser's decoder answer at all. See `avcdec::avcdec_decode`.
        vd_nid::AVCDEC_DECODE => avcdec::avcdec_decode(ctx, st),
        vd_nid::AVCDEC_DECODE_STOP => cont!(avcdec::avcdec_decode_stop(ctx, st)),
        vd_nid::AVCDEC_DECODE_FLUSH => cont!(avcdec::avcdec_decode_flush(ctx, st)),
        // SceAudiodec: a movie's sound. Every one of these is synchronous - the decoding
        // itself happened when the demuxer handed the unit over, so nothing here waits.
        avp_nid::INIT => cont!(avplayer::init(ctx, st)),
        avp_nid::POST_INIT => cont!(avplayer::post_init(ctx, st)),
        avp_nid::ADD_SOURCE => cont!(avplayer::add_source(ctx, st)),
        avp_nid::START => cont!(avplayer::start(ctx, st)),
        avp_nid::STOP => cont!(avplayer::stop(ctx, st)),
        avp_nid::PAUSE => cont!(avplayer::pause(ctx, st)),
        avp_nid::RESUME => cont!(avplayer::resume(ctx, st)),
        avp_nid::CLOSE => cont!(avplayer::close(ctx, st)),
        avp_nid::IS_ACTIVE => cont!(avplayer::is_active(ctx, st)),
        avp_nid::CURRENT_TIME => cont!(avplayer::current_time(ctx, st)),
        avp_nid::JUMP_TO_TIME => cont!(avplayer::jump_to_time(ctx, st)),
        avp_nid::SET_LOOPING => cont!(avplayer::set_looping(ctx, st)),
        avp_nid::STREAM_COUNT => cont!(avplayer::stream_count(ctx, st)),
        avp_nid::GET_STREAM_INFO => cont!(avplayer::get_stream_info(ctx, st)),
        avp_nid::ENABLE_STREAM => cont!(avplayer::enable_stream(ctx, st)),
        avp_nid::DISABLE_STREAM => cont!(avplayer::disable_stream(ctx, st)),
        avp_nid::GET_VIDEO_DATA => cont!(avplayer::get_video_data(ctx, st)),
        avp_nid::GET_AUDIO_DATA => cont!(avplayer::get_audio_data(ctx, st)),
        ad_nid::GET_CONTEXT_SIZE => cont!(audiodec::audiodec_get_context_size(ctx, st)),
        ad_nid::CREATE_DECODER_EXTERNAL => {
            cont!(audiodec::audiodec_create_decoder_external(ctx, st))
        }
        ad_nid::DECODE => cont!(audiodec::audiodec_decode(ctx, st)),
        ad_nid::DECODE_N_FRAMES => cont!(audiodec::audiodec_decode_n_frames(ctx, st)),
        // The AT9 family: the title's own stream, decoded synchronously in the call.
        ad_nid::INIT_LIBRARY => cont!(audiodec::audiodec_init_library(ctx, st)),
        ad_nid::TERM_LIBRARY => cont!(audiodec::audiodec_term_library(ctx, st)),
        ad_nid::CREATE_DECODER => cont!(audiodec::audiodec_create_decoder(ctx, st)),
        ad_nid::DELETE_DECODER => cont!(audiodec::audiodec_delete_decoder(ctx, st)),
        ad_nid::CLEAR_CONTEXT => cont!(audiodec::audiodec_clear_context(ctx, st)),
        ad_nid::GET_INTERNAL_ERROR => cont!(audiodec::audiodec_get_internal_error(ctx, st)),
        ad_nid::DELETE_DECODER_EXTERNAL => {
            cont!(audiodec::audiodec_delete_decoder_external(ctx, st))
        }
        ae_nid::INIT_LIBRARY => cont!(audioenc::audioenc_init_library(ctx, st)),
        ae_nid::TERM_LIBRARY => cont!(audioenc::audioenc_term_library(ctx, st)),
        vd_nid::CODEC_ENGINE_OPEN_UNMAP_MEM_BLOCK => {
            cont!(avcdec::codec_engine_open_unmap_mem_block(ctx, st))
        }
        vd_nid::CODEC_ENGINE_CLOSE_UNMAP_MEM_BLOCK => {
            cont!(avcdec::codec_engine_close_unmap_mem_block(ctx, st))
        }
        vd_nid::CODEC_ENGINE_ALLOC_MEMORY_FROM_UNMAP_MEM_BLOCK => {
            cont!(avcdec::codec_engine_alloc_memory_from_unmap_mem_block(ctx, st))
        }
        vd_nid::CODEC_ENGINE_FREE_MEMORY_FROM_UNMAP_MEM_BLOCK => {
            cont!(avcdec::codec_engine_free_memory_from_unmap_mem_block(ctx, st))
        }
        sv_nid::NP_TROPHY_CREATE_CONTEXT => cont!(services::trophy::np_trophy_create_context(ctx, st)),
        sv_nid::NP_TROPHY_DESTROY_CONTEXT => cont!(services::trophy::np_trophy_destroy_context(ctx, st)),
        sv_nid::NP_TROPHY_CREATE_HANDLE => cont!(services::trophy::np_trophy_create_handle(ctx, st)),
        sv_nid::NP_TROPHY_GET_GAME_INFO => cont!(services::trophy::np_trophy_get_game_info(ctx, st)),
        sv_nid::NP_TROPHY_GET_GAME_ICON => cont!(services::trophy::np_trophy_get_game_icon(ctx, st)),
        sv_nid::NP_TROPHY_GET_GROUP_INFO => cont!(services::trophy::np_trophy_get_group_info(ctx, st)),
        sv_nid::NP_TROPHY_GET_GROUP_ICON => cont!(services::trophy::np_trophy_get_group_icon(ctx, st)),
        sv_nid::NP_TROPHY_GET_TROPHY_INFO => cont!(services::trophy::np_trophy_get_trophy_info(ctx, st)),
        sv_nid::NP_TROPHY_GET_TROPHY_ICON => cont!(services::trophy::np_trophy_get_trophy_icon(ctx, st)),
        sv_nid::NP_TROPHY_GET_TROPHY_UNLOCK_STATE => cont!(services::trophy::np_trophy_get_trophy_unlock_state(ctx, st)),
        sv_nid::NP_TROPHY_UNLOCK_TROPHY => cont!(services::trophy::np_trophy_unlock_trophy(ctx, st)),
        // The trophy-setup dialog's result read, like the other generic
        // dialog GetResult calls.
        sv_nid::NP_TROPHY_SETUP_DIALOG_GET_RESULT => cont!(services::common_dialog::dialog_get_result(ctx, st, services::common_dialog::DialogFamily::NpTrophySetup)),
        // SceSystemGesture: all 17 functions of the library - a primitive layer fed the
        // title's own SceTouchData, and tap / drag / hold / pinch recognizers whose state
        // lives in the guest's recognizer blocks. See `vita::gesture` for where each
        // argument shape and layout comes from, and which model values are not established.
        sv_nid::SYSTEM_GESTURE_INIT_PRIMITIVE_TOUCH_RECOGNIZER => {
            cont!(gesture::init_primitive_touch_recognizer(ctx, st))
        }
        sv_nid::SYSTEM_GESTURE_FINALIZE_PRIMITIVE_TOUCH_RECOGNIZER => {
            cont!(gesture::finalize_primitive_touch_recognizer(ctx, st))
        }
        sv_nid::SYSTEM_GESTURE_RESET_PRIMITIVE_TOUCH_RECOGNIZER => {
            cont!(gesture::reset_primitive_touch_recognizer(ctx, st))
        }
        sv_nid::SYSTEM_GESTURE_GET_PRIMITIVE_TOUCH_EVENTS => cont!(gesture::get_primitive_touch_events(ctx, st)),
        sv_nid::SYSTEM_GESTURE_GET_PRIMITIVE_TOUCH_EVENTS_COUNT => {
            cont!(gesture::get_primitive_touch_events_count(ctx, st))
        }
        sv_nid::SYSTEM_GESTURE_GET_PRIMITIVE_TOUCH_EVENT_BY_INDEX => {
            cont!(gesture::get_primitive_touch_event_by_index(ctx, st))
        }
        sv_nid::SYSTEM_GESTURE_CREATE_TOUCH_RECOGNIZER => {
            cont!(gesture::create_touch_recognizer(ctx, st))
        }
        sv_nid::SYSTEM_GESTURE_UPDATE_PRIMITIVE_TOUCH_RECOGNIZER => {
            cont!(gesture::update_primitive_touch_recognizer(ctx, st))
        }
        sv_nid::SYSTEM_GESTURE_UPDATE_TOUCH_RECOGNIZER => {
            cont!(gesture::update_touch_recognizer(ctx, st))
        }
        sv_nid::SYSTEM_GESTURE_GET_TOUCH_EVENTS_COUNT => {
            cont!(gesture::get_touch_events_count(ctx, st))
        }
        sv_nid::SYSTEM_GESTURE_GET_TOUCH_EVENT_BY_INDEX => {
            cont!(gesture::get_touch_event_by_index(ctx, st))
        }
        sv_nid::SYSTEM_GESTURE_GET_TOUCH_EVENTS => cont!(gesture::get_touch_events(ctx, st)),
        sv_nid::SYSTEM_GESTURE_UPDATE_TOUCH_RECOGNIZER_RECTANGLE => {
            cont!(gesture::update_touch_recognizer_rectangle(ctx, st))
        }
        sv_nid::SYSTEM_GESTURE_GET_TOUCH_EVENT_BY_EVENT_ID => {
            cont!(gesture::get_touch_event_by_event_id(ctx, st))
        }
        sv_nid::SYSTEM_GESTURE_GET_TOUCH_RECOGNIZER_INFORMATION => {
            cont!(gesture::get_touch_recognizer_information(ctx, st))
        }
        sv_nid::SYSTEM_GESTURE_RESET_TOUCH_RECOGNIZER => {
            cont!(gesture::reset_touch_recognizer(ctx, st))
        }
        sv_nid::SYSTEM_GESTURE_GET_PRIMITIVE_TOUCH_EVENT_BY_PRIMITIVE_ID => {
            cont!(gesture::get_primitive_touch_event_by_primitive_id(ctx, st))
        }
        // SceCamera: no camera is attached to this host, and every entry point says so
        // with the API's own SCE_CAMERA_ERROR_NOT_MOUNTED / _NOT_OPEN. See `vita::camera`.
        // SceJpegEnc: context setup is real; Encode/Csc are left to the hard-fail
        // because there is no honest way to hand back a JPEG that was never encoded.
        sv_nid::JPEG_INIT_MJPEG => cont!(jpeg::init_mjpeg(ctx, st)),
        sv_nid::JPEG_INIT_MJPEG_WITH_PARAM => cont!(jpeg::init_mjpeg_with_param(ctx, st)),
        sv_nid::JPEG_FINISH_MJPEG => cont!(jpeg::finish_mjpeg(ctx, st)),
        sv_nid::JPEG_GET_OUTPUT_INFO => cont!(jpeg::get_output_info(ctx, st)),
        sv_nid::JPEG_DECODE_MJPEG_YCBCR => cont!(jpeg::decode_mjpeg_ycbcr(ctx, st)),
        sv_nid::JPEG_DECODE_MJPEG => cont!(jpeg::decode_mjpeg(ctx, st)),
        sv_nid::JPEG_MJPEG_CSC => cont!(jpeg::mjpeg_csc(ctx, st)),
        sv_nid::JPEG_CSC => cont!(jpeg::plain_csc(ctx, st)),
        sv_nid::JPEGENC_GET_CONTEXT_SIZE => cont!(jpegenc::get_context_size(ctx, st)),
        sv_nid::JPEGENC_INIT => cont!(jpegenc::init(ctx, st)),
        sv_nid::JPEGENC_CSC => cont!(jpegenc::csc(ctx, st)),
        sv_nid::JPEGENC_ENCODE => cont!(jpegenc::encode(ctx, st)),
        sv_nid::JPEGENC_INIT_WITH_PARAM => cont!(jpegenc::init_with_param(ctx, st)),
        sv_nid::JPEGENC_SET_HEADER_MODE => cont!(jpegenc::set_header_mode(ctx, st)),
        sv_nid::JPEGENC_END => cont!(jpegenc::end(ctx, st)),
        sv_nid::JPEGENC_SET_OUTPUT_ADDR => cont!(jpegenc::set_output_addr(ctx, st)),
        sv_nid::JPEGENC_SET_COMPRESSION_RATIO => cont!(jpegenc::set_compression_ratio(ctx, st)),
        sv_nid::JPEGENC_SET_VALID_REGION => cont!(jpegenc::set_valid_region(ctx, st)),
        sv_nid::JPEGENCARM_INIT => cont!(jpegenc::arm_init(ctx, st)),
        sv_nid::JPEGENCARM_SET_HEADER_MODE => cont!(jpegenc::arm_set_header_mode(ctx, st)),
        sv_nid::JPEGENCARM_SET_COMPRESSION_RATIO => cont!(jpegenc::arm_set_compression_ratio(ctx, st)),
        sv_nid::CAMERA_OPEN => cont!(camera::open(ctx, st)),
        sv_nid::CAMERA_CLOSE => cont!(camera::close(ctx, st)),
        sv_nid::CAMERA_START => cont!(camera::start(ctx, st)),
        sv_nid::CAMERA_STOP => cont!(camera::stop(ctx, st)),
        sv_nid::CAMERA_READ => camera::read(ctx, st),
        sv_nid::CAMERA_GET_REVERSE => cont!(camera::get_reverse(ctx, st)),
        sv_nid::CAMERA_SET_REVERSE => cont!(camera::set_reverse(ctx, st)),
        sv_nid::CAMERA_SET_BACKLIGHT => cont!(camera::set_backlight(ctx, st)),
        sv_nid::CAMERA_SET_WHITE_BALANCE => cont!(camera::set_white_balance(ctx, st)),
        sv_nid::CAMERA_IS_ACTIVE => cont!(camera::is_active(ctx, st)),
        sv_nid::CAMERA_GET_ANTI_FLICKER => cont!(camera::get_setting(ctx, st, 3)),
        sv_nid::CAMERA_GET_AUTO_CONTROL_HOLD => cont!(camera::get_setting(ctx, st, 4)),
        sv_nid::CAMERA_GET_BACKLIGHT => cont!(camera::get_setting(ctx, st, 5)),
        sv_nid::CAMERA_GET_BRIGHTNESS => cont!(camera::get_setting(ctx, st, 6)),
        sv_nid::CAMERA_GET_CONTRAST => cont!(camera::get_setting(ctx, st, 7)),
        sv_nid::CAMERA_GET_DEVICE_LOCATION => cont!(camera::get_setting(ctx, st, 8)),
        sv_nid::CAMERA_GET_EV => cont!(camera::get_setting(ctx, st, 9)),
        sv_nid::CAMERA_GET_EFFECT => cont!(camera::get_setting(ctx, st, 10)),
        sv_nid::CAMERA_GET_EXPOSURE_CEILING => cont!(camera::get_setting(ctx, st, 11)),
        sv_nid::CAMERA_GET_GAIN => cont!(camera::get_setting(ctx, st, 12)),
        sv_nid::CAMERA_GET_ISO => cont!(camera::get_setting(ctx, st, 13)),
        sv_nid::CAMERA_GET_IMAGE_QUALITY => cont!(camera::get_setting(ctx, st, 14)),
        sv_nid::CAMERA_GET_NIGHTMODE => cont!(camera::get_setting(ctx, st, 15)),
        sv_nid::CAMERA_GET_NOISE_REDUCTION => cont!(camera::get_setting(ctx, st, 16)),
        sv_nid::CAMERA_GET_SATURATION => cont!(camera::get_setting(ctx, st, 17)),
        sv_nid::CAMERA_GET_SHARPNESS => cont!(camera::get_setting(ctx, st, 18)),
        sv_nid::CAMERA_GET_SHARPNESS_OFF => cont!(camera::get_setting(ctx, st, 19)),
        sv_nid::CAMERA_GET_WHITE_BALANCE => cont!(camera::get_setting(ctx, st, 20)),
        sv_nid::CAMERA_GET_ZOOM => cont!(camera::get_setting(ctx, st, 21)),
        sv_nid::CAMERA_SET_ANTI_FLICKER => cont!(camera::set_setting(ctx, st, 3)),
        sv_nid::CAMERA_SET_AUTO_CONTROL_HOLD => cont!(camera::set_setting(ctx, st, 4)),
        sv_nid::CAMERA_SET_BRIGHTNESS => cont!(camera::set_setting(ctx, st, 6)),
        sv_nid::CAMERA_SET_CONTRAST => cont!(camera::set_setting(ctx, st, 7)),
        sv_nid::CAMERA_SET_EV => cont!(camera::set_setting(ctx, st, 9)),
        sv_nid::CAMERA_SET_EFFECT => cont!(camera::set_setting(ctx, st, 10)),
        sv_nid::CAMERA_SET_EXPOSURE_CEILING => cont!(camera::set_setting(ctx, st, 11)),
        sv_nid::CAMERA_SET_GAIN => cont!(camera::set_setting(ctx, st, 12)),
        sv_nid::CAMERA_SET_ISO => cont!(camera::set_setting(ctx, st, 13)),
        sv_nid::CAMERA_SET_IMAGE_QUALITY => cont!(camera::set_setting(ctx, st, 14)),
        sv_nid::CAMERA_SET_NIGHTMODE => cont!(camera::set_setting(ctx, st, 15)),
        sv_nid::CAMERA_SET_NOISE_REDUCTION => cont!(camera::set_setting(ctx, st, 16)),
        sv_nid::CAMERA_SET_SATURATION => cont!(camera::set_setting(ctx, st, 17)),
        sv_nid::CAMERA_SET_SHARPNESS => cont!(camera::set_setting(ctx, st, 18)),
        sv_nid::CAMERA_SET_SHARPNESS_OFF => cont!(camera::set_setting(ctx, st, 19)),
        sv_nid::CAMERA_SET_ZOOM => cont!(camera::set_setting(ctx, st, 21)),
        // SceLibLocation: the positioning service, served from the host's own provider
        // through the `World` seam (see `vita::location`).
        sv_nid::LOCATION_OPEN => cont!(location::open(ctx, st)),
        sv_nid::LOCATION_CLOSE => cont!(location::close(ctx, st)),
        sv_nid::LOCATION_STOP_LOCATION_CALLBACK => {
            cont!(location::stop_location_callback(ctx, st))
        }
        sv_nid::LOCATION_STOP_HEADING_CALLBACK => {
            cont!(location::stop_heading_callback(ctx, st))
        }
        sv_nid::LOCATION_REOPEN => cont!(location::reopen(ctx, st)),
        sv_nid::LOCATION_GET_METHOD => cont!(location::get_method(ctx, st)),
        sv_nid::LOCATION_CONFIRM => cont!(location::confirm(ctx, st)),
        sv_nid::LOCATION_CONFIRM_GET_STATUS => cont!(location::confirm_get_status(ctx, st)),
        sv_nid::LOCATION_CONFIRM_GET_RESULT => cont!(location::confirm_get_result(ctx, st)),
        sv_nid::LOCATION_CONFIRM_ABORT => cont!(location::confirm_abort(ctx, st)),
        sv_nid::LOCATION_GET_LOCATION => cont!(location::get_location(ctx, st)),
        sv_nid::LOCATION_GET_LOCATION_WITH_TIMEOUT => {
            cont!(location::get_location_with_timeout(ctx, st))
        }
        sv_nid::LOCATION_CANCEL_GET_LOCATION => cont!(location::cancel_get_location(ctx, st)),
        sv_nid::LOCATION_GET_HEADING => cont!(location::get_heading(ctx, st)),
        sv_nid::LOCATION_GET_PERMISSION => cont!(location::get_permission(ctx, st)),
        sv_nid::LOCATION_DENY_APPLICATION => cont!(location::deny_application(ctx, st)),
        sv_nid::LOCATION_INIT => cont!(location::init(ctx, st)),
        sv_nid::LOCATION_TERM => cont!(location::term(ctx, st)),
        sv_nid::LOCATION_SET_THREAD_PARAMETER => cont!(location::set_thread_parameter(ctx, st)),
        sv_nid::TOUCH_SET_SAMPLING_STATE => cont!(touch::set_sampling_state(ctx, st)),
        sv_nid::TOUCH_ENABLE_TOUCH_FORCE => cont!(touch::enable_touch_force(ctx, st)),
        sv_nid::TOUCH_DISABLE_TOUCH_FORCE => cont!(touch::disable_touch_force(ctx, st)),
        sv_nid::TOUCH_GET_SAMPLING_STATE => cont!(touch::get_sampling_state(ctx, st)),
        sv_nid::TOUCH_READ => touch::read(ctx, st),
        sv_nid::TOUCH_PEEK => cont!(touch::peek(ctx, st)),
        sv_nid::TOUCH_GET_PANEL_INFO => cont!(touch::get_panel_info(ctx, st)),
        // No online account off-console: identity calls report signed-out so the
        // title takes its offline path instead of dereferencing a null identity.
        // sceNpManagerGetAccountRegion is an account-identity query (account
        // country + language); with no account off-console the faithful signal is
        // signed-out, same as GetNpId, not a fabricated region.
        //
        // >>> IN THE MANAGER'S OWN CODE. The NP manager answers a console with no account with
        // its own "not signed up" error; this group used to answer with another library's code
        // (an NP-utility "invalid id"), which a title does not read as signed out. MEASURED: a
        // title's hub keys its owner check on the local identity and, given the foreign code,
        // silently dropped every tap on the screen it asks the player to tap.
        sv_nid::NP_MANAGER_GET_NP_ID
        | sv_nid::NP_MANAGER_GET_ACCOUNT_REGION
        | sv_nid::NP_MANAGER_GET_CONTENT_RATING_FLAG
        | sv_nid::NP_MANAGER_GET_CHAT_RESTRICTION_FLAG
        | sv_nid::NP_MANAGER_GET_CACHED_PARAM => cont!(ctx.ret(services::np::NP_MANAGER_ERROR_SIGNOUT as u32)),
        // Every library below answers a console with no account in ITS OWN block's sign-in
        // code, never another library's: a title tests the code its library documents, and a
        // foreign one reads as some other failure (see the manager group above).
        //
        // SceNpMatching2, the lobby/room surface: everything hangs off a context that has to
        // be bound to a signed-in account, and that creation already fails here - so every
        // call below is reached either with no context at all or with one the title only
        // thinks it has. Reporting the same signed-out cause is what tells it which, where a
        // per-call "bad id" would read as a retryable mistake in its own bookkeeping.
        //
        // The teardown calls are NOT in this group: see the success group below for why
        // destroying something that was never created still succeeds. (The local wiki has no
        // matching2 block; NOT_NP_SIGN_IN's value is from a public Vita error-name list.)
        sv_nid::NP_MATCHING2_CREATE_CONTEXT
        | sv_nid::NP_MATCHING2_CONTEXT_START
        | sv_nid::NP_MATCHING2_REGISTER_CONTEXT_CALLBACK
        | sv_nid::NP_MATCHING2_REGISTER_ROOM_EVENT_CALLBACK
        | sv_nid::NP_MATCHING2_REGISTER_ROOM_MESSAGE_CALLBACK
        | sv_nid::NP_MATCHING2_SET_DEFAULT_REQUEST_OPT_PARAM
        | sv_nid::NP_MATCHING2_GET_SERVER_LOCAL
        | sv_nid::NP_MATCHING2_GET_WORLD_INFO_LIST
        | sv_nid::NP_MATCHING2_SEARCH_ROOM
        | sv_nid::NP_MATCHING2_CREATE_JOIN_ROOM
        | sv_nid::NP_MATCHING2_JOIN_ROOM
        | sv_nid::NP_MATCHING2_SEND_ROOM_MESSAGE
        // The rest of the room surface: each names a room, and most a member of it, that only
        // a context bound to an account could have joined - LEAVE included, since it is a
        // request to the server like the join it undoes, not a local release.
        | sv_nid::NP_MATCHING2_LEAVE_ROOM
        | sv_nid::NP_MATCHING2_GRANT_ROOM_OWNER
        | sv_nid::NP_MATCHING2_KICKOUT_ROOM_MEMBER
        | sv_nid::NP_MATCHING2_GET_ROOM_DATA_EXTERNAL_LIST
        | sv_nid::NP_MATCHING2_SET_ROOM_DATA_EXTERNAL
        | sv_nid::NP_MATCHING2_SET_ROOM_DATA_INTERNAL
        | sv_nid::NP_MATCHING2_SET_ROOM_MEMBER_DATA_INTERNAL
        // Signaling over a context: its callback is registered against the context, and a
        // connection's status or info is asked of a member of a room - neither exists.
        | sv_nid::NP_MATCHING2_REGISTER_SIGNALING_CALLBACK
        | sv_nid::NP_MATCHING2_SIGNALING_GET_CONNECTION_STATUS
        | sv_nid::NP_MATCHING2_SIGNALING_GET_CONNECTION_INFO => {
            cont!(ctx.ret(services::np::NP_MATCHING2_ERROR_NOT_NP_SIGN_IN as u32))
        }
        // The rest of the room surface (see `vita::np`): the member and room data reads, the
        // user info list, the room chat send and the user info write - same cause as above.
        sv_nid::NP_MATCHING2_GET_ROOM_MEMBER_DATA_INTERNAL
        | sv_nid::NP_MATCHING2_GET_USER_INFO_LIST
        | sv_nid::NP_MATCHING2_GET_ROOM_DATA_INTERNAL
        | sv_nid::NP_MATCHING2_SEND_ROOM_CHAT_MESSAGE
        | sv_nid::NP_MATCHING2_SET_USER_INFO => cont!(np::matching2_not_signed_in(ctx, st)),
        // The two matching2 calls that need NO context: the pool `Init` was handed, and this
        // console's own signaling addresses - the second needing a network that is down.
        sv_nid::NP_MATCHING2_INIT => cont!(np::matching2_init(ctx, st)),
        sv_nid::NP_MATCHING2_TERM => cont!(np::matching2_term(ctx, st)),
        sv_nid::NP_MATCHING2_GET_MEMORY_INFO => cont!(np::matching2_get_memory_info(ctx, st)),
        sv_nid::NP_MATCHING2_SIGNALING_GET_LOCAL_NET_INFO => {
            cont!(np::matching2_signaling_get_local_net_info(ctx, st))
        }
        // SceNpScore's and SceNpTus's request surface: the community libraries, whose block's
        // one sign-in code is NO_LOGIN. Same context reasoning as matching2 above.
        sv_nid::NP_TUS_CREATE_REQUEST
        // A TUS title context is bound to the signed-in user's own NpId, as NpScore's is;
        // the data reads and writes go to the server, and the poll has no accepted request
        // to report on.
        | sv_nid::NP_TUS_CREATE_TITLE_CTX
        | sv_nid::NP_TUS_GET_DATA_ASYNC
        | sv_nid::NP_TUS_SET_DATA_ASYNC
        | sv_nid::NP_SCORE_CREATE_TITLE_CTX
        | sv_nid::NP_SCORE_CREATE_REQUEST
        | sv_nid::NP_SCORE_RECORD_SCORE
        | sv_nid::NP_SCORE_RECORD_SCORE_ASYNC
        | sv_nid::NP_SCORE_GET_RANKING_BY_RANGE
        | sv_nid::NP_SCORE_GET_RANKING_BY_RANGE_ASYNC
        | sv_nid::NP_SCORE_GET_RANKING_BY_NP_ID
        | sv_nid::NP_SCORE_GET_RANKING_BY_NP_ID_ASYNC => {
            cont!(ctx.ret(np::COMMUNITY_ERROR_NO_LOGIN as u32))
        }
        // SceNpTus / SceNpScore init and term go through the community state
        // machine, as Lookup's and WordFilter's do: an init that succeeded
        // marks the service initialized, so a later poll answers INVALID_ID
        // for an id with nothing issued instead of NOT_INITIALIZED.
        sv_nid::NP_TUS_INIT => cont!(np::community_init(ctx, st, np::Service::Tus)),
        sv_nid::NP_TUS_TERM => cont!(np::community_term(ctx, st, np::Service::Tus)),
        sv_nid::NP_SCORE_INIT => cont!(np::community_init(ctx, st, np::Service::Score)),
        sv_nid::NP_SCORE_TERM => cont!(np::community_term(ctx, st, np::Service::Score)),
        // The TUS and Score polls and waits: no request was ever accepted, so there is no
        // operation whose completion this could report - the community completion answers
        // NOT_INITIALIZED before init, INVALID_ID for an id with nothing issued.
        sv_nid::NP_TUS_POLL_ASYNC | sv_nid::NP_TUS_WAIT_ASYNC => {
            cont!(np::community_completion(ctx, st, np::Service::Tus))
        }
        sv_nid::NP_SCORE_POLL_ASYNC | sv_nid::NP_SCORE_WAIT_ASYNC => {
            cont!(np::community_completion(ctx, st, np::Service::Score))
        }
        // SceNpTus / SceNpScore data surface: the slots, variables, boards, friends rankings
        // and game data that live on the server - the same signed-out answer as the request
        // surface above, for the synchronous calls and at once for the asynchronous ones
        // (see `vita::np`).
        sv_nid::NP_TUS_DELETE_MULTI_SLOT_DATA_ASYNC
        | sv_nid::NP_TUS_DELETE_MULTI_SLOT_DATA
        | sv_nid::NP_TUS_SET_MULTI_SLOT_VARIABLE_VUSER_ASYNC
        | sv_nid::NP_TUS_SET_DATA
        | sv_nid::NP_TUS_GET_MULTI_SLOT_VARIABLE
        | sv_nid::NP_TUS_SET_DATA_VUSER
        | sv_nid::NP_TUS_GET_DATA
        | sv_nid::NP_TUS_SET_MULTI_SLOT_VARIABLE_VUSER
        | sv_nid::NP_TUS_SET_MULTI_SLOT_VARIABLE
        | sv_nid::NP_TUS_ADD_AND_GET_VARIABLE_VUSER_ASYNC
        | sv_nid::NP_TUS_GET_DATA_VUSER
        | sv_nid::NP_TSS_GET_DATA
        | sv_nid::NP_TSS_GET_SMALL_STORAGE_ASYNC
        | sv_nid::NP_TUS_GET_MULTI_SLOT_VARIABLE_VUSER_ASYNC
        | sv_nid::NP_TUS_GET_MULTI_SLOT_VARIABLE_VUSER
        | sv_nid::NP_SCORE_GET_BOARD_INFO
        | sv_nid::NP_SCORE_RECORD_GAME_DATA_ASYNC
        | sv_nid::NP_SCORE_GET_FRIENDS_RANKING
        | sv_nid::NP_SCORE_GET_FRIENDS_RANKING_ASYNC
        | sv_nid::NP_SCORE_GET_GAME_DATA_ASYNC => cont!(np::community_no_login(ctx, st)),
        // `SendInGameDataMessage` needs a session to send over: the basic library's own
        // SIGNED_OUT.
        sv_nid::NP_BASIC_SEND_IN_GAME_DATA_MESSAGE => cont!(ctx.ret(np::BASIC_ERROR_SIGNED_OUT as u32)),
        // ...as does answering a friend's request to join: the response goes to that friend
        // over PSN. (No request can ever arrive for it to answer - see the handler below.)
        np_nid::NP_BASIC_JOIN_GAME_ACK_RESPONSE_SEND => {
            cont!(ctx.ret(np::BASIC_ERROR_SIGNED_OUT as u32))
        }
        // SceNpPartyGameUtil: the system voice party, which runs over PSN. Signed out the
        // console is in no party, so every query about one - its state, its members, a
        // member's details or voice - answers the library's no-party code, the one the
        // calling titles themselves test for.
        party_nid::GET_STATE
        | party_nid::GET_MEMBERS
        | party_nid::GET_MEMBER_INFO
        | party_nid::GET_MEMBER_VOICE_INFO => cont!(ctx.ret(np::PARTY_ERROR_NOT_IN_PARTY as u32)),
        // ...while bringing the library up and down, registering the event handlers and
        // pumping them are local and succeed: the handlers are simply never called, because
        // no party event can happen to a console that is in no party.
        party_nid::INIT | party_nid::TERM | party_nid::REGISTER_HANDLER | party_nid::CHECK_CALLBACK => {
            cont!(ctx.ret(0))
        }
        np_nid::NP_BASIC_REGISTER_JOIN_GAME_ACK_HANDLER => {
            cont!(np::basic_register_join_game_ack_handler(ctx, st))
        }
        np_nid::NP_BASIC_UNREGISTER_JOIN_GAME_ACK_HANDLER => {
            cont!(np::basic_unregister_join_game_ack_handler(ctx, st))
        }
        np_nid::NP_BASIC_REGISTER_IN_GAME_DATA_MESSAGE_HANDLER => {
            cont!(np::basic_register_in_game_data_message_handler(ctx, st))
        }
        np_nid::NP_BASIC_UNREGISTER_IN_GAME_DATA_MESSAGE_HANDLER => {
            cont!(np::basic_unregister_in_game_data_message_handler(ctx, st))
        }
        // The play session log is the signed-in account's record of its sessions (see
        // `vita::np`): signed out there is no account to attribute one to and no log to
        // read back.
        np_nid::NP_BASIC_RECORD_PLAY_SESSION_LOG
        | np_nid::NP_BASIC_GET_PLAY_SESSION_LOG
        | np_nid::NP_BASIC_GET_PLAY_SESSION_LOG_SIZE => {
            cont!(np::basic_play_session_log_signed_out(ctx, st))
        }
        // SceNpMessage has no error block of its own. Syncing needs the account's inbox, and a
        // message's ATTACHMENT can only exist on a message, of which there are none: what is
        // missing is the account, so the answer is the manager's.
        sv_nid::NP_MESSAGE_SYNC_MESSAGE
        | sv_nid::NP_MESSAGE_GET_ATTACHED_DATA
        | sv_nid::NP_MESSAGE_SET_ATTACHED_DATA_USED_FLAG => {
            cont!(ctx.ret(services::np::NP_MANAGER_ERROR_SIGNOUT as u32))
        }
        // SceNpCommerce2's store surface: every call needs a session with the store, a request
        // over it, or a result only a reply can fill - so each reports the library's own
        // NOT_SIGNIN, the answer for a console not signed in to PlayStation Network. The two
        // `Init*Result` calls take a REQUEST id, and no request is ever accepted; the four
        // accessors would hand back pointers into a product record no fetch ever filled, and a
        // fabricated one would be an invented store listing.
        sv_nid::NP_COMMERCE2_GET_PRICE
        | sv_nid::NP_COMMERCE2_START_EMPTY_STORE_CHECK
        | sv_nid::NP_COMMERCE2_CREATE_SESSION_GET_RESULT
        | sv_nid::NP_COMMERCE2_GET_SESSION_INFO
        | sv_nid::NP_COMMERCE2_GET_PRODUCT_INFO_CREATE_REQ
        | sv_nid::NP_COMMERCE2_GET_PRODUCT_INFO_START
        | sv_nid::NP_COMMERCE2_GET_PRODUCT_INFO_GET_RESULT
        | sv_nid::NP_COMMERCE2_GET_PRODUCT_INFO_LIST_CREATE_REQ
        | sv_nid::NP_COMMERCE2_GET_PRODUCT_INFO_LIST_START
        | sv_nid::NP_COMMERCE2_GET_PRODUCT_INFO_LIST_GET_RESULT
        | sv_nid::NP_COMMERCE2_INIT_GET_PRODUCT_INFO_RESULT
        | sv_nid::NP_COMMERCE2_INIT_GET_PRODUCT_INFO_LIST_RESULT
        | sv_nid::NP_COMMERCE2_GET_GAME_PRODUCT_INFO
        | sv_nid::NP_COMMERCE2_GET_GAME_PRODUCT_INFO_FROM_GET_PRODUCT_INFO_LIST_RESULT
        | sv_nid::NP_COMMERCE2_GET_GAME_SKU_INFO_FROM_GAME_PRODUCT_INFO
        => cont!(ctx.ret(np::COMMERCE2_ERROR_NOT_SIGNIN as u32)),
        // SceNpCommerce2's category catalogue surface (see `vita::np`): the same store
        // session is missing, so the same NOT_SIGNIN; destroying a category-contents
        // result releases the result object, as its product-info sibling does.
        sv_nid::NP_COMMERCE2_GET_GAME_PRODUCT_INFO_FROM_CONTENT_INFO
        | sv_nid::NP_COMMERCE2_GET_CONTENT_RATING_DESCRIPTOR
        | sv_nid::NP_COMMERCE2_INIT_GET_CATEGORY_CONTENTS_RESULT
        | sv_nid::NP_COMMERCE2_GET_CATEGORY_INFO_FROM_CONTENT_INFO
        | sv_nid::NP_COMMERCE2_GET_CATEGORY_CONTENTS_CREATE_REQ
        | sv_nid::NP_COMMERCE2_GET_CATEGORY_CONTENTS_START
        | sv_nid::NP_COMMERCE2_GET_CONTENT_RATING_INFO_FROM_GAME_PRODUCT_INFO
        | sv_nid::NP_COMMERCE2_GET_CATEGORY_INFO
        | sv_nid::NP_COMMERCE2_GET_CATEGORY_CONTENTS_GET_RESULT
        | sv_nid::NP_COMMERCE2_GET_CONTENT_INFO => cont!(np::commerce2_not_signin(ctx, st)),
        sv_nid::NP_COMMERCE2_DESTROY_GET_CATEGORY_CONTENTS_RESULT => {
            cont!(np::commerce2_destroy_category_contents_result(ctx, st))
        }
        sv_nid::NP_UNREGISTER_SERVICE_STATE_CALLBACK => {
            st.clear_np_service_callback();
            ctx.ret(0);
            SvcOutcome::Continue
        }
        sv_nid::NET_CTL_INET_UNREGISTER_CALLBACK => {
            st.clear_net_inet_callback();
            ctx.ret(0);
            SvcOutcome::Continue
        }
        sv_nid::NET_GET_MAC_ADDRESS => cont!(services::netctl::net_get_mac_address(ctx, st)),
        sv_nid::ULOBJ_REGISTER_PROTOCOL_REVISION => {
            cont!(libkernel::ulobj_register_protocol_revision(ctx, st))
        }
        sv_nid::ULOBJ_STOP_SUPPORTING_USERLEVEL_OBJECT => {
            cont!(libkernel::ulobj_stop_supporting_userlevel_object(ctx, st))
        }
        sv_nid::SBL_QAF_DELETE_TOKEN_FOR_USER => {
            cont!(libkernel::sbl_qaf_delete_token_for_user(ctx, st))
        }
        sv_nid::ERROR_HISTORY_GET_ERROR => {
            cont!(libkernel::error_history_get_error(ctx, st))
        }
        sv_nid::ERROR_HISTORY_UPDATE_SEQUENCE_INFO => {
            cont!(libkernel::error_history_update_sequence_info(ctx, st))
        }
        sv_nid::ERROR_HISTORY_CLEAR_ERROR => {
            cont!(libkernel::error_history_clear_error(ctx, st))
        }
        sv_nid::ERROR_HISTORY_SET_DEFAULT_FORMAT => {
            cont!(libkernel::error_history_set_default_format(ctx, st))
        }
        sv_nid::LSDB_CLOSE => cont!(libkernel::lsdb_close(ctx, st)),
        sv_nid::LSDB_ICON_LAYOUT_CLOSE => {
            cont!(libkernel::lsdb_icon_layout_close(ctx, st))
        }
        sv_nid::LSDB_PARSE_VERSION => cont!(libkernel::lsdb_parse_version(ctx, st)),
        sv_nid::LSDB_PARSE_VERSION2 => cont!(libkernel::lsdb_parse_version(ctx, st)),
        sv_nid::LSDB_QUERY_CONTEXT_TEST_AND_CLEAR_FLAG => {
            cont!(libkernel::lsdb_query_context_test_and_clear_flag(ctx, st))
        }
        sv_nid::LSDB_QUERY_CONTEXT_END | sv_nid::LSDB_QUERY_CONTEXT_END2 => {
            cont!(libkernel::lsdb_query_context_end(ctx, st))
        }
        sv_nid::LSDB_APP_DATABASE_END | sv_nid::LSDB_APP_DATABASE_END2 => {
            cont!(libkernel::lsdb_app_database_end(ctx, st))
        }
        sv_nid::LSDB_QUERY_GET_CONFIG_INT64 => {
            cont!(libkernel::lsdb_query_get_config_int64(ctx, st))
        }
        sv_nid::LSDB_GET_CONFIG_INT64_FROM_DATABASE => {
            cont!(libkernel::lsdb_get_config_int64_from_database(ctx, st))
        }
        sv_nid::LSDB_SET_CONTENT_RATING_CALLBACK => {
            cont!(libkernel::lsdb_set_content_rating_callback(ctx, st))
        }
        sv_nid::LSDB_GET_LIVEAREA_ACTIVITY_DISABLED
        | sv_nid::LSDB_GET_LIVEAREA_PREVIEW_DISABLED => {
            cont!(libkernel::lsdb_livearea_disabled_flag(ctx, st))
        }
        sv_nid::LSDB_GET_PARENTAL_LEVEL | sv_nid::LSDB_GET_BOOTABLE => {
            cont!(libkernel::lsdb_parental_bootable(ctx, st))
        }
        sv_nid::LSDB_GET_EXTENDED_MEMORY_MODE | sv_nid::LSDB_GET_TYPE => {
            cont!(libkernel::lsdb_extended_memory_type(ctx, st))
        }
        sv_nid::LSDB_IS_LIVEAREA_ACTIVITY_SUPPORTED => {
            cont!(libkernel::lsdb_is_livearea_activity_supported(ctx, st))
        }
        sv_nid::LSDB_APP_INFO_EXISTS | sv_nid::LSDB_QUERY_APP_INFO_EXISTS => {
            cont!(libkernel::lsdb_appinfo_exists(ctx, st))
        }
        sv_nid::LSDB_APP_DATABASE_BEGIN_TRANSACTION
        | sv_nid::LSDB_APP_DATABASE_END_TRANSACTION => {
            cont!(libkernel::lsdb_app_database_transaction(ctx, st))
        }
        sv_nid::LSDB_QUERY_CONTEXT_OPEN | sv_nid::LSDB_NEW_EVENT_DATABASE_OPEN => {
            cont!(libkernel::lsdb_attach(ctx, st))
        }
        sv_nid::LSDB_GET_LIVEAREA_COMPATIBILITY_MODE => {
            cont!(libkernel::lsdb_livearea_compatibility_mode(ctx, st))
        }
        sv_nid::LSDB_UNREGISTER_APP_INFO_OBSERVER => {
            cont!(libkernel::lsdb_unregister_app_info_observer(ctx, st))
        }
        sv_nid::LSDB_LIVEAREA_FRAME_GET_ITEM => {
            cont!(libkernel::lsdb_livearea_frame_get_item(ctx, st))
        }
        sv_nid::AVCONFIG_MUTE_ON => {
            cont!(libkernel::avconfig_mute_on(ctx, st))
        }
        sv_nid::SBL_QAF_IS_ALLOW_KERNEL_DEBUG_FOR_USER
        | sv_nid::SBL_QAF_IS_ALLOW_ALL_DEBUG_MENU_DISPLAY
        | sv_nid::SBL_QAF_IS_ALLOW_FORCE_UPDATE
        | sv_nid::SBL_QAF_IS_ALLOW_LIMITED_DEBUG_MENU_DISPLAY
        | sv_nid::SBL_QAF_IS_ALLOW_MINIMUM_DEBUG_MENU_DISPLAY
        | sv_nid::SBL_QAF_IS_ALLOW_NON_QA_PUP
        | sv_nid::SBL_QAF_IS_ALLOW_NP_FULL_TEST
        | sv_nid::SBL_QAF_IS_ALLOW_NP_TEST
        | sv_nid::SBL_QAF_IS_ALLOW_REMOTE_SYSMODULE_LOAD
        | sv_nid::SBL_QAF_IS_ALLOW_SCREEN_SHOT_ALWAYS => {
            cont!(libkernel::sbl_qaf_is_allow(ctx, st))
        }
        sv_nid::SBL_US_INFORM_UPDATE_ONGOING => {
            cont!(libkernel::sbl_us_inform_update_ongoing(ctx, st))
        }
        sv_nid::SHACCCG_RELEASE_COMPILER => {
            cont!(libkernel::shacccg_release_compiler(ctx, st))
        }
        sv_nid::COMPAT_IS_POCKET_STATION_TITLE => {
            cont!(libkernel::compat_is_pocket_station_title(ctx, st))
        }
        // Everything else here is an init/register that simply succeeds offline.
        sv_nid::NET_CTL_INIT
        | sv_nid::NP_INIT
        | sv_nid::NP_BASIC_INIT
        | sv_nid::NP_BASIC_REGISTER_HANDLER
        // NpBasic per-frame pump: no presence/friend events exist off-console.
        | sv_nid::NP_BASIC_CHECK_CALLBACK
        | sv_nid::APPUTIL_INIT
        // SceAppMgr: claim the shared background-music port. On the console this
        // arbitrates against the system's own music player; nothing else is playing
        // here, so the claim is granted. `sceAudioOut` opening a BGM-type port is what
        // actually produces sound (see `vita::audio`), and that is independent of this.
        | sv_nid::APPMGR_ACQUIRE_BGM_PORT
        // ... and releasing it again. Nothing was taken from anyone, so nothing has to be
        // handed back; what matters is that the pair is symmetric, since a title that is
        // told the acquire worked will release it later.
        | sv_nid::APPMGR_RELEASE_BGM_PORT
        // ScePerf/Razor: a marker packet for the CPU profiler's timeline. No profiler is
        // attached and there is no capture buffer to append to, so the packet has nowhere
        // to go - which is exactly the retail case the call is written to survive.
        | sv_nid::RAZOR_CPU_WRITE_FIBER_ULT_PKT
        // SceRazorCapture: trigger a GPU capture next frame, or collect one when the
        // GPU crashes, into the named file for the Razor debugger. No debugger is
        // attached and there is no capture to write, so both void hooks have nothing
        // to do - the same position as the Razor packet above.
        | razor_nid::GPU_CAPTURE_SET_TRIGGER_NEXT_FRAME
        | razor_nid::GPU_CAPTURE_ENABLE_SALVAGE
        // SceGxm validation toggle: the published header says it has effect
        // only when the debug version is used, and this is not it, so the
        // void call has nothing to do and writes nothing.
        | gxm_nid::SET_VALIDATION_ENABLE
        // SceLibDbg: enter a breakpoint when an error or warning is logged.
        // Both are void and disabled by default, and there is no debugger here
        // for a breakpoint to enter - the same position the assertion handler
        // takes when it logs and lets the title continue.
        | dbg_nid::SET_BREAK_ON_ERROR_STATE
        | dbg_nid::SET_BREAK_ON_WARNING_STATE
        // SceUlobjDbg: the ULT runtime announcing its objects to a debugger, and taking
        // the announcement back. READ OFF THE TWO CALL SITES, which are the only ones in
        // any module here: `libult.suprx` calls the first at the end of building its
        // object array (`f(pool, 1, pool+0x38)`) and the second on teardown, one argument,
        // an object handle read from `[obj+0x38]`. BOTH DISCARD THE RESULT - the register
        // site's `r0` is overwritten by the next instruction and so is the unregister's -
        // so the call cannot be observed to fail, and with no debugger attached there is
        // no object table to announce into. That makes this a genuine nothing-to-do, not a
        // skipped step: the same position as the Razor packet above.
        | sv_nid::ULOBJ_DBG_REGISTER
        | sv_nid::ULOBJ_DBG_UNREGISTER
        // SceScreenShot: nothing to capture off-console, and no screenshot event for
        // the notification arm to deliver - the user takes Android screenshots, not
        // Vita ones, and `sceAppUtilReceiveAppEvent` never delivers one either.
        // SceNpTrophy init/term and handle lifetime: a handle only scopes an async
        // operation, and every query here completes synchronously, so there is nothing
        // for destroy/abort to cancel.
        | sv_nid::NP_TROPHY_INIT
        | sv_nid::NP_TROPHY_TERM
        | sv_nid::NP_TROPHY_DESTROY_HANDLE
        | sv_nid::NP_TROPHY_ABORT_HANDLE
        | sv_nid::NP_ACTIVITY_INIT
        | sv_nid::NP_AUTH_INIT
        | sv_nid::NP_MESSAGE_INIT_WITH_PARAM
        // The paramless spelling of the same init, a separate NID a title may link instead.
        | sv_nid::NP_MESSAGE_INIT
        | sv_nid::NP_MESSAGE_TERM
        // SceNpCommerce2 TEARDOWN, for the reason the rest of the online stack's teardown
        // succeeds: destroying a context, a request or a result that was never filled
        // against a server still releases the local object, and a title unwinding after
        // being told the store is unreachable must not be handed a second error on the way
        // out.
        | sv_nid::NP_COMMERCE2_TERM
        | sv_nid::NP_COMMERCE2_DESTROY_CTX
        | sv_nid::NP_COMMERCE2_DESTROY_REQ
        | sv_nid::NP_COMMERCE2_DESTROY_GET_PRODUCT_INFO_RESULT
        // Matching2 / NpScore TEARDOWN, for the same reason the rest of the online stack's
        // teardown succeeds: nothing was created, so there is nothing that can fail to be
        // released, and a title unwinding after its offline path found no service must not
        // be handed an error on the way out.
        | sv_nid::NP_MATCHING2_DESTROY_CONTEXT
        | sv_nid::NP_MATCHING2_CONTEXT_STOP
        | sv_nid::NP_MATCHING2_ABORT_CONTEXT_START
        | sv_nid::NP_SCORE_DELETE_REQUEST
        // NpTus's request teardown, for the same reason as NpScore's beside it.
        | sv_nid::NP_TUS_DELETE_REQUEST
        | sv_nid::NP_TUS_ABORT_REQUEST
        // SceAppMgr: whether the SYSTEM may warn the player when the network drops during this
        // title. A permission handed to the system's own UI, with no getter and nothing the
        // title can read back; the network never comes up here, so there is no disconnection
        // for any warning to report either way.
        | sv_nid::APP_MGR_SET_NETWORK_DISCONNECTION_WARNING_DIALOG_STATE
        // Aborting a request is teardown too: no operation was ever accepted, so there is
        // nothing outstanding to cancel, and the abort a title issues while unwinding succeeds.
        | sv_nid::NP_SCORE_ABORT_REQUEST
        // Online-stack TEARDOWN. A title that finds itself offline unwinds the whole
        // stack it brought up; terminating a subsystem with no backing service, and
        // unregistering a callback that never fired, genuinely succeed.
        | sv_nid::NP_TERM
        | sv_nid::NP_BASIC_TERM
        | sv_nid::NP_ACTIVITY_TERM
        | sv_nid::NP_AUTH_TERM
        | sv_nid::NP_TUS_DELETE_TITLE_CTX
        | sv_nid::NP_SCORE_DELETE_TITLE_CTX
        | sv_nid::NET_CTL_TERM
        | sv_nid::NETCTL_ADHOC_UNREGISTER_CALLBACK
        | sv_nid::APPUTIL_SHUTDOWN
        | sv_nid::NP_COMMERCE2_INIT
        // SceNpCommerce2 context/request creation: local handle setup that succeeds; the
        // actual store fetch has no server to reach off-console and returns no content.
        | sv_nid::NP_COMMERCE2_CREATE_CTX
        | sv_nid::NP_COMMERCE2_CREATE_SESSION_CREATE_REQ
        | sv_nid::NP_COMMERCE2_CREATE_SESSION_START
        | sv_nid::NP_SNS_FACEBOOK_INIT
        | sv_nid::NP_SNS_FACEBOOK_TERM
        // Device services: motion sampling, ad-hoc power/config. LOCATION_INIT moved
        // out of this group when SceLibLocation got a real implementation - it now has
        // a dedicated arm above, alongside the rest of its family.
        // Motion sampling: the enable is a statement, not a query, and this engine's
        // motion state is the same at-rest pose whether sampling is on or not.
        // MOTION_MAGNETOMETER_ON/OFF moved OUT of this group when
        // `sceMotionGetMagnetometerState` arrived: once something reads the bit back, an
        // accepted no-op stops being harmless and starts being a contradiction.
        | sv_nid::POWER_SET_CONFIGURATION_MODE
        // Shared dialog config accepted for every family.
        | sv_nid::COMMON_DIALOG_SET_CONFIG_PARAM
        // SceLiveArea: the app's home-screen tile. No home screen exists off-console,
        // so a frame update is an accepted no-op (the async variant has no completion
        // to deliver - there is no LiveArea state that changes).
        | sv_nid::LIVE_AREA_UPDATE_FRAME_ASYNC
        | sv_nid::LIVE_AREA_UPDATE_FRAME_SYNC
        // Unnamed exports absent from every vita-headers revision, serviced as an
        // offline no-op success so they are handled rather than left as gaps.
        | sv_nid::NEAR_UTIL_UNKNOWN_A412E9CA
        | sv_nid::NEAR_UTIL_UNKNOWN_49A97D5F
        | sv_nid::NEAR_UTIL_UNKNOWN_1AA394BA
        | sv_nid::NEAR_UTIL_UNKNOWN_1AE3EC1C
        | sv_nid::NEAR_UTIL_UNKNOWN_69EE6FB3
        | sv_nid::NEAR_UTIL_UNKNOWN_76C4807C
        | sv_nid::NEAR_UTIL_UNKNOWN_8095FDEF
        | sv_nid::NEAR_UTIL_UNKNOWN_88540CEC
        | sv_nid::NEAR_UTIL_UNKNOWN_9B3F2DCE
        | sv_nid::NEAR_UTIL_UNKNOWN_9FB9277B
        | sv_nid::NEAR_UTIL_UNKNOWN_BF2BBE1F
        | sv_nid::NEAR_UTIL_UNKNOWN_CA742B97
        | sv_nid::NEAR_UTIL_UNKNOWN_E608000B
        | lk_nid::UNKNOWN_023EAA62 => cont!(ctx.ret(0)),

        // --- SceCommonDialog: system dialogs complete instantly offline ---------
        // The NP profile card and the photo picker. Both are pure UI over something
        // this host does not have - an account and a network for one, a photo library
        // for the other - so both open, complete immediately having shown nothing, and
        // report a result of "nothing chosen". That is the same shape every other family
        // here takes, and it is a path the title already handles: a user can always
        // dismiss either dialog without picking anything.
        sv_nid::NP_PROFILE_DIALOG_INIT => {
            cont!(services::common_dialog::dialog_init(ctx, st, services::common_dialog::DialogFamily::NpProfile))
        }
        sv_nid::NP_PROFILE_DIALOG_GET_STATUS => {
            cont!(services::common_dialog::dialog_get_status(ctx, st, services::common_dialog::DialogFamily::NpProfile))
        }
        sv_nid::NP_PROFILE_DIALOG_TERM => {
            cont!(services::common_dialog::dialog_term(ctx, st, services::common_dialog::DialogFamily::NpProfile))
        }
        // The PSN friend picker, in the same shape and for the same reasons: no account and
        // no friend list, so it completes with nobody chosen rather than refusing to open.
        sv_nid::NP_FRIEND_LIST_DIALOG_INIT => {
            cont!(services::common_dialog::dialog_init(ctx, st, services::common_dialog::DialogFamily::NpFriendList))
        }
        sv_nid::NP_FRIEND_LIST_DIALOG_GET_STATUS => {
            cont!(services::common_dialog::dialog_get_status(ctx, st, services::common_dialog::DialogFamily::NpFriendList))
        }
        sv_nid::NP_FRIEND_LIST_DIALOG_TERM => {
            cont!(services::common_dialog::dialog_term(ctx, st, services::common_dialog::DialogFamily::NpFriendList))
        }
        sv_nid::NP_FRIEND_LIST_DIALOG_ABORT => {
            cont!(services::common_dialog::dialog_abort(ctx, st, services::common_dialog::DialogFamily::NpFriendList))
        }
        // An abort finishes its dialog for result and term.
        sv_nid::NET_CHECK_DIALOG_ABORT => cont!(services::common_dialog::dialog_abort(ctx, st, services::common_dialog::DialogFamily::NetCheck)),
        sv_nid::NP_SNS_FACEBOOK_DIALOG_ABORT => {
            cont!(services::common_dialog::dialog_abort(ctx, st, services::common_dialog::DialogFamily::NpSnsFacebook))
        }
        sv_nid::NP_SNS_FACEBOOK_DIALOG_TERM => {
            cont!(services::common_dialog::dialog_term(ctx, st, services::common_dialog::DialogFamily::NpSnsFacebook))
        }
        sv_nid::NP_TROPHY_SETUP_DIALOG_ABORT => {
            cont!(services::common_dialog::dialog_abort(ctx, st, services::common_dialog::DialogFamily::NpTrophySetup))
        }
        // A progress bar on an open message / save-data dialog: nothing is drawn, so moving it
        // succeeds and changes nothing a title can read back.
        sv_nid::MSG_DIALOG_PROGRESS_BAR_INC
        | sv_nid::MSG_DIALOG_PROGRESS_BAR_SET_MSG
        | sv_nid::MSG_DIALOG_PROGRESS_BAR_SET_VALUE
        | sv_nid::SAVEDATA_DIALOG_PROGRESS_BAR_INC
        | sv_nid::SAVEDATA_DIALOG_PROGRESS_BAR_SET_VALUE => cont!(services::common_dialog::dialog_ok(ctx, st)),
        sv_nid::PHOTO_IMPORT_DIALOG_INIT => {
            cont!(services::common_dialog::dialog_init(ctx, st, services::common_dialog::DialogFamily::PhotoImport))
        }
        sv_nid::PHOTO_IMPORT_DIALOG_GET_STATUS => {
            cont!(services::common_dialog::dialog_get_status(ctx, st, services::common_dialog::DialogFamily::PhotoImport))
        }
        sv_nid::PHOTO_IMPORT_DIALOG_ABORT => {
            cont!(services::common_dialog::dialog_abort(ctx, st, services::common_dialog::DialogFamily::PhotoImport))
        }
        sv_nid::PHOTO_IMPORT_DIALOG_TERM => {
            cont!(services::common_dialog::dialog_term(ctx, st, services::common_dialog::DialogFamily::PhotoImport))
        }
        sv_nid::PHOTO_REVIEW_DIALOG_INIT => {
            cont!(services::common_dialog::dialog_init(ctx, st, services::common_dialog::DialogFamily::PhotoReview))
        }
        sv_nid::PHOTO_REVIEW_DIALOG_GET_STATUS => {
            cont!(services::common_dialog::dialog_get_status(ctx, st, services::common_dialog::DialogFamily::PhotoReview))
        }
        sv_nid::PHOTO_REVIEW_DIALOG_ABORT => {
            cont!(services::common_dialog::dialog_abort(ctx, st, services::common_dialog::DialogFamily::PhotoReview))
        }
        sv_nid::PHOTO_REVIEW_DIALOG_TERM => {
            cont!(services::common_dialog::dialog_term(ctx, st, services::common_dialog::DialogFamily::PhotoReview))
        }
        sv_nid::CAMERA_IMPORT_DIALOG_INIT => {
            cont!(services::common_dialog::dialog_init(ctx, st, services::common_dialog::DialogFamily::CameraImport))
        }
        sv_nid::CAMERA_IMPORT_DIALOG_GET_STATUS => {
            cont!(services::common_dialog::dialog_get_status(ctx, st, services::common_dialog::DialogFamily::CameraImport))
        }
        sv_nid::CAMERA_IMPORT_DIALOG_ABORT => {
            cont!(services::common_dialog::dialog_abort(ctx, st, services::common_dialog::DialogFamily::CameraImport))
        }
        sv_nid::CAMERA_IMPORT_DIALOG_TERM => {
            cont!(services::common_dialog::dialog_term(ctx, st, services::common_dialog::DialogFamily::CameraImport))
        }
        // Their result reads report "completed, nothing selected" once the
        // family has finished; see `dialog_get_result`.
        sv_nid::NP_PROFILE_DIALOG_GET_RESULT => {
            cont!(services::common_dialog::dialog_get_result(ctx, st, services::common_dialog::DialogFamily::NpProfile))
        }
        sv_nid::PHOTO_IMPORT_DIALOG_GET_RESULT => {
            cont!(services::common_dialog::dialog_get_result(ctx, st, services::common_dialog::DialogFamily::PhotoImport))
        }
        sv_nid::PHOTO_REVIEW_DIALOG_GET_RESULT => {
            cont!(services::common_dialog::dialog_get_result(ctx, st, services::common_dialog::DialogFamily::PhotoReview))
        }
        sv_nid::CAMERA_IMPORT_DIALOG_GET_RESULT => {
            cont!(services::common_dialog::dialog_get_result(ctx, st, services::common_dialog::DialogFamily::CameraImport))
        }
        sv_nid::NP_FRIEND_LIST_DIALOG_GET_RESULT => {
            cont!(services::common_dialog::dialog_get_result(ctx, st, services::common_dialog::DialogFamily::NpFriendList))
        }
        sv_nid::NP_PROFILE_DIALOG_ABORT => {
            cont!(services::common_dialog::dialog_abort(ctx, st, services::common_dialog::DialogFamily::NpProfile))
        }
        sv_nid::MSG_DIALOG_INIT => cont!(services::common_dialog::msg_dialog_init(ctx, st)),
        sv_nid::MSG_DIALOG_CLOSE => cont!(services::common_dialog::msg_dialog_close(ctx, st)),
        sv_nid::SAVEDATA_DIALOG_ABORT => {
            cont!(services::common_dialog::savedata_dialog_abort(ctx, st))
        }
        sv_nid::COMMON_DIALOG_IS_RUNNING => cont!(services::common_dialog::common_dialog_is_running(ctx, st)),
        sv_nid::MSG_DIALOG_GET_STATUS => cont!(services::common_dialog::msg_dialog_get_status(ctx, st)),
        sv_nid::MSG_DIALOG_TERM => cont!(services::common_dialog::msg_dialog_term(ctx, st)),
        sv_nid::NET_CHECK_DIALOG_INIT => cont!(services::common_dialog::dialog_init(ctx, st, services::common_dialog::DialogFamily::NetCheck)),
        sv_nid::NET_CHECK_DIALOG_GET_STATUS => cont!(services::common_dialog::dialog_get_status(ctx, st, services::common_dialog::DialogFamily::NetCheck)),
        sv_nid::NET_CHECK_DIALOG_TERM => cont!(services::common_dialog::dialog_term(ctx, st, services::common_dialog::DialogFamily::NetCheck)),
        sv_nid::SAVEDATA_DIALOG_INIT => cont!(services::common_dialog::savedata_dialog_init(ctx, st)),
        sv_nid::SAVEDATA_DIALOG_GET_STATUS => {
            cont!(services::common_dialog::savedata_dialog_get_status(ctx, st))
        }
        sv_nid::SAVEDATA_DIALOG_GET_SUB_STATUS => {
            cont!(services::common_dialog::savedata_dialog_get_sub_status(ctx, st))
        }
        sv_nid::SAVEDATA_DIALOG_GET_RESULT => {
            cont!(services::common_dialog::savedata_dialog_get_result(ctx, st))
        }
        sv_nid::SAVEDATA_DIALOG_CONTINUE => {
            cont!(services::common_dialog::savedata_dialog_continue(ctx, st))
        }
        sv_nid::SAVEDATA_DIALOG_FINISH => {
            cont!(services::common_dialog::savedata_dialog_finish(ctx, st))
        }
        sv_nid::SAVEDATA_DIALOG_SUB_CLOSE => {
            cont!(services::common_dialog::savedata_dialog_sub_close(ctx, st))
        }
        sv_nid::SAVEDATA_DIALOG_TERM => cont!(services::common_dialog::savedata_dialog_term(ctx, st)),
        sv_nid::NP_MESSAGE_DIALOG_INIT => cont!(services::common_dialog::dialog_init(ctx, st, services::common_dialog::DialogFamily::NpMessage)),
        sv_nid::NP_MESSAGE_DIALOG_GET_STATUS => cont!(services::common_dialog::dialog_get_status(ctx, st, services::common_dialog::DialogFamily::NpMessage)),
        sv_nid::NP_MESSAGE_DIALOG_TERM => {
            cont!(services::common_dialog::dialog_term(ctx, st, services::common_dialog::DialogFamily::NpMessage))
        }
        sv_nid::NP_MESSAGE_DIALOG_ABORT => {
            cont!(services::common_dialog::dialog_abort(ctx, st, services::common_dialog::DialogFamily::NpMessage))
        }
        sv_nid::NP_TROPHY_SETUP_DIALOG_INIT => cont!(services::common_dialog::dialog_init(ctx, st, services::common_dialog::DialogFamily::NpTrophySetup)),
        sv_nid::NP_TROPHY_SETUP_DIALOG_GET_STATUS => cont!(services::common_dialog::dialog_get_status(ctx, st, services::common_dialog::DialogFamily::NpTrophySetup)),
        sv_nid::NP_TROPHY_SETUP_DIALOG_TERM => cont!(services::common_dialog::dialog_term(ctx, st, services::common_dialog::DialogFamily::NpTrophySetup)),
        sv_nid::STORE_CHECKOUT_DIALOG_INIT => cont!(services::common_dialog::dialog_init(ctx, st, services::common_dialog::DialogFamily::StoreCheckout)),
        sv_nid::STORE_CHECKOUT_DIALOG_GET_STATUS => cont!(services::common_dialog::dialog_get_status(ctx, st, services::common_dialog::DialogFamily::StoreCheckout)),
        sv_nid::STORE_CHECKOUT_DIALOG_TERM => cont!(services::common_dialog::dialog_term(ctx, st, services::common_dialog::DialogFamily::StoreCheckout)),
        sv_nid::NP_SNS_FACEBOOK_DIALOG_INIT => cont!(services::common_dialog::dialog_init(ctx, st, services::common_dialog::DialogFamily::NpSnsFacebook)),
        sv_nid::NP_SNS_FACEBOOK_DIALOG_GET_STATUS => cont!(services::common_dialog::dialog_get_status(ctx, st, services::common_dialog::DialogFamily::NpSnsFacebook)),
        // The Twitter share dialog, in the same shape: no account and no network, so
        // it completes with nothing posted, and its result struct - whose layout is
        // unpublished - is left as the caller prepared it.
        sv_nid::TW_DIALOG_INIT => cont!(services::common_dialog::dialog_init(ctx, st, services::common_dialog::DialogFamily::TwDialog)),
        sv_nid::TW_DIALOG_GET_STATUS => {
            cont!(services::common_dialog::dialog_get_status(ctx, st, services::common_dialog::DialogFamily::TwDialog))
        }
        sv_nid::TW_DIALOG_GET_RESULT => cont!(services::common_dialog::dialog_get_result(ctx, st, services::common_dialog::DialogFamily::TwDialog)),
        sv_nid::TW_DIALOG_ABORT => {
            cont!(services::common_dialog::dialog_abort(ctx, st, services::common_dialog::DialogFamily::TwDialog))
        }
        sv_nid::TW_DIALOG_TERM => {
            cont!(services::common_dialog::dialog_term(ctx, st, services::common_dialog::DialogFamily::TwDialog))
        }
        // The game-custom-data and invitation dialogs, in the same shape: no
        // account and no network, so they open, complete, and report nothing
        // posted and nobody invited.
        sv_nid::GAME_CUSTOM_DATA_DIALOG_INIT => {
            cont!(services::common_dialog::dialog_init(ctx, st, services::common_dialog::DialogFamily::GameCustomData))
        }
        sv_nid::GAME_CUSTOM_DATA_DIALOG_GET_STATUS => {
            cont!(services::common_dialog::dialog_get_status(ctx, st, services::common_dialog::DialogFamily::GameCustomData))
        }
        sv_nid::GAME_CUSTOM_DATA_DIALOG_GET_RESULT => cont!(services::common_dialog::dialog_get_result(ctx, st, services::common_dialog::DialogFamily::GameCustomData)),
        sv_nid::GAME_CUSTOM_DATA_DIALOG_TERM => {
            cont!(services::common_dialog::dialog_term(ctx, st, services::common_dialog::DialogFamily::GameCustomData))
        }
        sv_nid::INVITATION_DIALOG_INIT => {
            cont!(services::common_dialog::dialog_init(ctx, st, services::common_dialog::DialogFamily::Invitation))
        }
        sv_nid::INVITATION_DIALOG_GET_STATUS => {
            cont!(services::common_dialog::dialog_get_status(ctx, st, services::common_dialog::DialogFamily::Invitation))
        }
        sv_nid::INVITATION_DIALOG_GET_RESULT => cont!(services::common_dialog::dialog_get_result(ctx, st, services::common_dialog::DialogFamily::Invitation)),
        sv_nid::INVITATION_DIALOG_TERM => {
            cont!(services::common_dialog::dialog_term(ctx, st, services::common_dialog::DialogFamily::Invitation))
        }
        // The unnamed terms-acceptance family (see `services::common_dialog::DialogFamily::UnnamedTerms`).
        // Its ABORT does not close it: the caller keeps polling for FINISHED after aborting
        // and treats every other status as "poll again", so a close would read as NONE
        // forever. An abort of a dialog that completes on its own has nothing to cut short.
        sv_nid::COMMON_DIALOG_UNNAMED_TERMS_INIT => {
            cont!(services::common_dialog::dialog_init(ctx, st, services::common_dialog::DialogFamily::UnnamedTerms))
        }
        sv_nid::COMMON_DIALOG_UNNAMED_TERMS_GET_STATUS => {
            cont!(services::common_dialog::dialog_get_status(ctx, st, services::common_dialog::DialogFamily::UnnamedTerms))
        }
        sv_nid::COMMON_DIALOG_UNNAMED_TERMS_GET_RESULT => {
            cont!(services::common_dialog::unnamed_terms_dialog_get_result(ctx, st))
        }
        sv_nid::COMMON_DIALOG_UNNAMED_TERMS_TERM => {
            cont!(services::common_dialog::dialog_term(ctx, st, services::common_dialog::DialogFamily::UnnamedTerms))
        }
        sv_nid::COMMON_DIALOG_UNNAMED_TERMS_ABORT => cont!(services::common_dialog::unnamed_terms_dialog_abort(ctx, st)),
        sv_nid::IME_DIALOG_INIT => cont!(services::common_dialog::ime_dialog_init(ctx, st)),
        sv_nid::IME_DIALOG_GET_STATUS => cont!(services::common_dialog::ime_dialog_get_status(ctx, st)),
        sv_nid::IME_DIALOG_TERM => cont!(services::common_dialog::ime_dialog_term(ctx, st)),
        sv_nid::IME_DIALOG_ABORT => cont!(services::common_dialog::ime_dialog_abort(ctx, st)),
        sv_nid::MSG_DIALOG_ABORT => cont!(services::common_dialog::msg_dialog_abort(ctx, st)),
        sv_nid::IME_DIALOG_GET_RESULT => cont!(services::common_dialog::ime_dialog_get_result(ctx, st)),
        sv_nid::MSG_DIALOG_GET_RESULT => cont!(services::common_dialog::msg_dialog_get_result(ctx, st)),
        // The per-frame update pump has no system UI to animate.
        sv_nid::COMMON_DIALOG_UPDATE => cont!(services::common_dialog::dialog_ok(ctx, st)),
        sv_nid::NET_CHECK_DIALOG_GET_RESULT => {
            cont!(services::common_dialog::dialog_get_result(ctx, st, services::common_dialog::DialogFamily::NetCheck))
        }
        sv_nid::NP_MESSAGE_DIALOG_GET_RESULT => {
            cont!(services::common_dialog::dialog_get_result(ctx, st, services::common_dialog::DialogFamily::NpMessage))
        }
        sv_nid::STORE_CHECKOUT_DIALOG_GET_RESULT => {
            cont!(services::common_dialog::dialog_get_result(ctx, st, services::common_dialog::DialogFamily::StoreCheckout))
        }
        sv_nid::NP_SNS_FACEBOOK_DIALOG_GET_RESULT_LONG_TOKEN => {
            cont!(services::common_dialog::dialog_get_result(ctx, st, services::common_dialog::DialogFamily::NpSnsFacebook))
        }

        _ => {
            // No handler for this NID. Do NOT fake a success: a silent `ret(0)` lets
            // the guest continue on a false premise and desync into a spin or memory
            // corruption far from here (the exact failure mode this project keeps
            // hitting). Record it for the report and stop the run loudly, naming the
            // call so the fix is "implement this NID", pinpointed. Every legitimate
            // offline no-op has its own explicit arm above returning 0 deliberately;
            // reaching here means the NID is genuinely unhandled.
            st.capture.note_unimplemented(library_nid, func_nid, nid::name(func_nid));
            let name = nid::name(func_nid);
            // Report the CALL, not just its name. For a library with no published
            // prototype the only source for the signature is the title's own use of
            // it, and this is the one moment that evidence exists: r0-r3 as the guest
            // passed them, the first stack words in case the call takes more than four
            // arguments, and a short dump of whatever each pointer-looking argument
            // points at (a work-area size, a struct's leading fields). Cheap - it runs
            // once, on the way to stopping the run.
            let arg_dump = describe_call_args(ctx);
            // ...and WHO called it. `lr` names only the immediate caller, which for a
            // library reached through a table of one-line thunks is always the thunk -
            // the useful frame is the one above it. See [`guest_return_trail`].
            let trail = guest_return_trail(ctx, 96);
            // ...and every OTHER import this title has no handler for. A run stops on the
            // first one it calls, so without this each report names one gap and the next
            // takes another round trip; the linker already knows the whole list.
            let others: Vec<String> = st
                .unhandled_imports()
                .iter()
                .filter(|&&(_, f)| f != func_nid)
                .map(|(l, f)| format!("{l:08x}:{f:08x}"))
                .collect();
            let others = if others.is_empty() {
                String::new()
            } else {
                format!(
                    "\n  the title imports {} other function(s) with no handler (lib:nid), any of which \
                     stops the run the same way if called:\n    {}",
                    others.len(),
                    others.join(" ")
                )
            };
            return SvcOutcome::Fatal(format!(
                "unimplemented NID {name} (lib={library_nid:#010x} nid={func_nid:#010x})                  called by thread {:#x}; implement it (no silent stub)
{arg_dump}                   return trail: {trail}{others}",
                st.current_thread(),
            ));
        }
    };
    // Diagnostic (`RUST_LOG=vitaslop::err=debug`): log any handler that returns an
    // SCE error code (top bit set) - the fastest way to find an HLE call whose
    // failure sends the guest down an unexpected (error/cleanup) path.
    let r = ctx.regs[0];
    if r & 0x8000_0000 != 0 {
        tracing::debug!(
            target: "vitaslop::err",
            thid = st.current_thread(),
            name = nid::name(func_nid),
            nid = format_args!("{func_nid:#010x}"),
            ret = format_args!("{r:#010x}"),
            "error return"
        );
    }
    outcome
}

#[cfg(test)]
mod frame_boundary_tests {
    use super::*;
    use crate::host_calls::VitaState;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// Dispatch one NID with the given r0..r3 and report the outcome's kind. The
    /// distinction under test is coarse (does this count a display frame or not), so
    /// the outcome is reduced to a name rather than compared structurally.
    fn outcome_of(nid_lib: u32, nid_fn: u32, args: [u32; 4]) -> &'static str {
        let mut regs = [0u32; REG_COUNT];
        regs[..4].copy_from_slice(&args);
        let mut vfp = [0u32; VFP_ARG_COUNT];
        let mut bytes = vec![0u8; 4096];
        let mut st = VitaState::new(0, 4096, Box::new(DeterministicWorld::default()));
        // The frame/yield distinction only exists under the preemptive scheduler; the
        // single-worker model has nothing to yield to and returns Continue throughout.
        st.set_preemptive(true);
        let mut mem = SliceMemory(&mut bytes);
        let mut ctx = crate::host_calls::GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
        match dispatch(nid_lib, nid_fn, &mut ctx, &mut st) {
            SvcOutcome::Flip => "Flip",
            SvcOutcome::Reschedule => "Reschedule",
            SvcOutcome::Block => "Block",
            SvcOutcome::Continue => "Continue",
            SvcOutcome::Halt => "Halt",
            SvcOutcome::ThreadExit => "ThreadExit",
            SvcOutcome::CallGuest => "CallGuest",
            SvcOutcome::Fatal(m) => panic!("dispatch refused the call: {m}"),
        }
    }

    /// A voluntary yield is NOT a display frame. `sceKernelDelayThread(0)` and
    /// `sceDisplayWaitVblankStartMulti(0)` both mean "give someone else the CPU"
    /// and a worker can spin on either thousands of times between two rendered
    /// frames. Counting them as frames inflates the frame clock by an arbitrary,
    /// title-dependent factor, which silently desynchronises every frame-keyed
    /// input script from the game it is driving (a scripted button press lands in a
    /// fraction of a game frame and the guest never samples it) and makes every
    /// per-frame timing figure meaningless. Only `sceGxmDisplayQueueAddEntry` -
    /// the guest handing a finished frame to scanout - ends a frame.
    #[test]
    fn only_a_display_queue_entry_counts_as_a_frame_boundary() {
        // A yield with NOBODY TO YIELD TO returns to the caller - see
        // `VitaState::yield_would_repick_this_thread`. The probe's state has one thread and no
        // pending wake, so this is that case; what the test is about is that it is not a FRAME.
        assert_eq!(
            outcome_of(nid::lib::SCE_THREADMGR, tm_nid::DELAY_THREAD, [0, 0, 0, 0]),
            "Continue",
            "delayThread(0) is a plain yield, not a frame"
        );
        assert_eq!(
            outcome_of(
                nid::lib::SCE_DISPLAY_USER,
                display_nid::WAIT_VBLANK_START_MULTI,
                [0, 0, 0, 0]
            ),
            "Reschedule",
            "waitVblankStartMulti(0) asks for no wait at all, so it is not a frame"
        );
        // A real (nonzero) wait still parks the thread on the virtual clock.
        assert_eq!(
            outcome_of(
                nid::lib::SCE_THREADMGR,
                tm_nid::DELAY_THREAD,
                [1000, 0, 0, 0]
            ),
            "Block",
            "a real delay parks the caller"
        );
        assert_eq!(
            outcome_of(
                nid::lib::SCE_GXM,
                gxm_nid::DISPLAY_QUEUE_ADD_ENTRY,
                [0, 0, 0, 0]
            ),
            "Flip",
            "queueing a finished frame for scanout IS the frame boundary"
        );
    }
}

/// The parallel run's forwarding policy: which host calls must run on the worker
/// that owns their backing object.
#[cfg(test)]
mod smp_policy_tests {
    use super::*;
    use crate::nid::{
        audio as au, display as d, gxm as g, iofilemgr as io, lwsync as lw, services as sv,
        videodec as vd,
    };

    #[test]
    fn the_calls_that_reach_the_owning_worker_are_forwarded_and_the_frame_path_is_not() {
        for n in [io::IO_READ, vd::AVCDEC_DECODE, vd::AVCDEC_CREATE_DECODER] {
            assert!(
                smp_owner_only(n),
                "{} must run on the owning worker",
                crate::nid::name(n)
            );
        }
        // With a storage view on every guest worker, a file read runs where it is made; the
        // decoder still needs the owning worker.
        assert!(
            !smp_forwarded(io::IO_READ, true),
            "a file read is local when storage is shared"
        );
        assert!(
            smp_forwarded(vd::AVCDEC_DECODE, true),
            "a decode is forwarded whatever storage is"
        );
        // The frame's own traffic runs where it is made: forwarding it would put every draw
        // behind a round trip to the run worker. Audio output writes a shared ring through
        // per-worker views, and a common dialog's status is host state - both are polled
        // every frame, and a forward parks the poller until the present is over.
        for n in [
            g::DRAW,
            g::DRAW_PRECOMPUTED,
            lw::LOCK_LW_MUTEX,
            d::GET_VCOUNT,
            au::OUT_OUTPUT,
            sv::SAVEDATA_DIALOG_GET_STATUS,
            sv::NP_TROPHY_SETUP_DIALOG_GET_STATUS,
            sv::APPUTIL_SYSTEM_PARAM_GET_INT,
        ] {
            assert!(
                !smp_owner_only(n),
                "{} must not be forwarded",
                crate::nid::name(n)
            );
        }
    }
}

pub use gxm::report_completed_early;

#[cfg(test)]
mod precomputed_state_tests {
    use super::*;
    use crate::host_calls::VitaState;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    const MEM: usize = 2 << 20;
    const STATE: u32 = 0x1000;
    const COPY: u32 = 0x1100;
    const FOREIGN: u32 = 0x2000;

    fn word(bytes: &[u8], at: u32) -> u32 {
        let a = at as usize;
        u32::from_le_bytes(bytes[a..a + 4].try_into().unwrap())
    }

    fn put(bytes: &mut [u8], at: u32, v: u32) {
        let a = at as usize;
        bytes[a..a + 4].copy_from_slice(&v.to_le_bytes());
    }

    fn init(st: &mut VitaState, bytes: &mut [u8], state: u32) {
        let mut regs = [0u32; REG_COUNT];
        regs[0] = state;
        let mut vfp = [0u32; VFP_ARG_COUNT];
        let mut mem = SliceMemory(bytes);
        let mut ctx = crate::host_calls::GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
        assert!(matches!(
            dispatch(0, gxm_nid::PRECOMPUTED_FRAGMENT_STATE_INIT, &mut ctx, st),
            SvcOutcome::Continue
        ));
    }

    /// A RECYCLED struct - our magic left in its first word, something else's pointer where the
    /// block pointer was - is a struct this engine never stamped: `Init` gives it a fresh block
    /// and writes nothing through the stale pointer. A tennis title's court load zeroed a
    /// read-only vtable this way, and the run died in a virtual call through it.
    #[test]
    fn init_never_writes_through_a_block_pointer_it_did_not_allocate() {
        let mut bytes = vec![0u8; MEM];
        bytes[FOREIGN as usize..FOREIGN as usize + 512].fill(0xa5);
        put(&mut bytes, STATE, crate::vita::gxmstate::MAGIC_FRAGMENT);
        put(&mut bytes, STATE + 4, FOREIGN);
        let mut st = VitaState::new(0, MEM as u32, Box::new(DeterministicWorld::default()));
        init(&mut st, &mut bytes, STATE);
        assert!(
            bytes[FOREIGN as usize..FOREIGN as usize + 512]
                .iter()
                .all(|&b| b == 0xa5)
        );
        let block = word(&bytes, STATE + 4);
        assert!(block != 0 && block != FOREIGN, "block {block:#x}");
        assert_eq!(word(&bytes, STATE), crate::vita::gxmstate::MAGIC_FRAGMENT);
    }

    /// Re-initialising a state in place keeps its block (no allocation per `Init`), while a
    /// by-value COPY that is initialised gets its own - `Init` is a new state, and zeroing the
    /// shared block would wipe the original's textures.
    #[test]
    fn reinit_keeps_its_block_and_an_initialised_copy_gets_its_own() {
        let mut bytes = vec![0u8; MEM];
        let mut st = VitaState::new(0, MEM as u32, Box::new(DeterministicWorld::default()));
        init(&mut st, &mut bytes, STATE);
        let block = word(&bytes, STATE + 4);
        init(&mut st, &mut bytes, STATE);
        assert_eq!(word(&bytes, STATE + 4), block, "re-init moved the block");
        let len = crate::vita::gxmstate::off::BYTES as usize;
        bytes.copy_within(STATE as usize..STATE as usize + len, COPY as usize);
        put(&mut bytes, block, 0x1234_5678);
        init(&mut st, &mut bytes, COPY);
        let copy_block = word(&bytes, COPY + 4);
        assert_ne!(
            copy_block, block,
            "the copy's Init reused the original's block"
        );
        assert_eq!(
            word(&bytes, block),
            0x1234_5678,
            "the copy's Init zeroed the original's block"
        );
    }
}

#[cfg(test)]
mod np_identity_tests {
    use super::*;
    use crate::host_calls::VitaState;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// The NP manager's identity calls answer a console with no account in the MANAGER's own
    /// "not signed up" code and write nothing - not another library's code, which a title does not
    /// read as signed out (one title's hub then refused every tap on the screen it asks to tap).
    #[test]
    fn manager_identity_calls_answer_not_signed_up_in_their_own_code() {
        for nid in [
            sv_nid::NP_MANAGER_GET_NP_ID,
            sv_nid::NP_MANAGER_GET_ACCOUNT_REGION,
            sv_nid::NP_MANAGER_GET_CONTENT_RATING_FLAG,
            sv_nid::NP_MANAGER_GET_CHAT_RESTRICTION_FLAG,
            sv_nid::NP_MANAGER_GET_CACHED_PARAM,
        ] {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&[0x100, 0x200, 0x300, 0]);
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut bytes = vec![0xa5u8; 4096];
            let mut st = VitaState::new(0, 4096, Box::new(DeterministicWorld::default()));
            {
                let mut mem = SliceMemory(&mut bytes);
                let mut ctx = crate::host_calls::GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
                assert!(matches!(
                    dispatch(0, nid, &mut ctx, &mut st),
                    SvcOutcome::Continue
                ));
            }
            assert_eq!(regs[0], 0x8055_050A, "{}", crate::nid::name(nid));
            assert!(
                bytes.iter().all(|&b| b == 0xa5),
                "{} wrote its output",
                crate::nid::name(nid)
            );
        }
    }

    /// Call one NID through `dispatch` with pointer-looking arguments and return r0, asserting
    /// the call wrote nothing.
    fn call(nid: u32) -> u32 {
        let mut regs = [0u32; REG_COUNT];
        regs[..4].copy_from_slice(&[0x100, 0x200, 0x300, 0x400]);
        let mut vfp = [0u32; VFP_ARG_COUNT];
        let mut bytes = vec![0xa5u8; 4096];
        let mut st = VitaState::new(0, 4096, Box::new(DeterministicWorld::default()));
        {
            let mut mem = SliceMemory(&mut bytes);
            let mut ctx = crate::host_calls::GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            assert!(matches!(
                dispatch(0, nid, &mut ctx, &mut st),
                SvcOutcome::Continue
            ));
        }
        assert!(
            bytes.iter().all(|&b| b == 0xa5),
            "{} wrote its output",
            crate::nid::name(nid)
        );
        regs[0]
    }

    /// Every NP library answers a console with no account in ITS OWN block's sign-in code. The
    /// NP-utility "invalid id" these all used to share is no library's sign-in answer; libraries
    /// without a block of their own (auth, message, activity) answer with the manager's, since
    /// the account is what they lack.
    #[test]
    fn each_np_library_answers_signed_out_in_its_own_code() {
        const MANAGER_SIGNOUT: u32 = 0x8055_050A;
        const COMMUNITY_NO_LOGIN: u32 = 0x8055_0705;
        // The community polls answer NOT_INITIALIZED in a fresh state: no request was ever
        // issued, so there is no operation whose completion they could report.
        const COMMUNITY_NOT_INITIALIZED: u32 = 0x8055_0702;
        const MATCHING2_NOT_NP_SIGN_IN: u32 = 0x8055_0C34;
        const BASIC_SIGNED_OUT: u32 = 0x8055_1D06;
        let table: &[(u32, u32)] = &[
            (sv_nid::NP_AUTH_CREATE_START_REQUEST, MANAGER_SIGNOUT),
            (sv_nid::NP_AUTH_GET_TICKET, MANAGER_SIGNOUT),
            (sv_nid::NP_AUTH_GET_TICKET_PARAM, MANAGER_SIGNOUT),
            (sv_nid::NP_AUTH_GET_ENTITLEMENT_BY_ID, MANAGER_SIGNOUT),
            (sv_nid::NP_AUTH_GET_ENTITLEMENT_ID_LIST, MANAGER_SIGNOUT),
            (sv_nid::NP_ACTIVITY_POST_STATUS, MANAGER_SIGNOUT),
            (sv_nid::NP_MESSAGE_SYNC_MESSAGE, MANAGER_SIGNOUT),
            (sv_nid::NP_MESSAGE_GET_ATTACHED_DATA, MANAGER_SIGNOUT),
            (
                sv_nid::NP_MESSAGE_SET_ATTACHED_DATA_USED_FLAG,
                MANAGER_SIGNOUT,
            ),
            (sv_nid::NP_BASIC_SEND_IN_GAME_DATA_MESSAGE, BASIC_SIGNED_OUT),
            (sv_nid::NP_TUS_CREATE_REQUEST, COMMUNITY_NO_LOGIN),
            (sv_nid::NP_SCORE_CREATE_TITLE_CTX, COMMUNITY_NO_LOGIN),
            (sv_nid::NP_SCORE_CREATE_REQUEST, COMMUNITY_NO_LOGIN),
            (sv_nid::NP_SCORE_RECORD_SCORE, COMMUNITY_NO_LOGIN),
            (sv_nid::NP_SCORE_RECORD_SCORE_ASYNC, COMMUNITY_NO_LOGIN),
            (sv_nid::NP_SCORE_GET_RANKING_BY_RANGE, COMMUNITY_NO_LOGIN),
            (
                sv_nid::NP_SCORE_GET_RANKING_BY_RANGE_ASYNC,
                COMMUNITY_NO_LOGIN,
            ),
            (sv_nid::NP_SCORE_GET_RANKING_BY_NP_ID, COMMUNITY_NO_LOGIN),
            (
                sv_nid::NP_SCORE_GET_RANKING_BY_NP_ID_ASYNC,
                COMMUNITY_NO_LOGIN,
            ),
            (sv_nid::NP_SCORE_POLL_ASYNC, COMMUNITY_NOT_INITIALIZED),
            (sv_nid::NP_SCORE_WAIT_ASYNC, COMMUNITY_NOT_INITIALIZED),
            (
                sv_nid::NP_MATCHING2_CREATE_CONTEXT,
                MATCHING2_NOT_NP_SIGN_IN,
            ),
            (sv_nid::NP_MATCHING2_CONTEXT_START, MATCHING2_NOT_NP_SIGN_IN),
            (
                sv_nid::NP_MATCHING2_REGISTER_CONTEXT_CALLBACK,
                MATCHING2_NOT_NP_SIGN_IN,
            ),
            (
                sv_nid::NP_MATCHING2_REGISTER_ROOM_EVENT_CALLBACK,
                MATCHING2_NOT_NP_SIGN_IN,
            ),
            (
                sv_nid::NP_MATCHING2_REGISTER_ROOM_MESSAGE_CALLBACK,
                MATCHING2_NOT_NP_SIGN_IN,
            ),
            (
                sv_nid::NP_MATCHING2_SET_DEFAULT_REQUEST_OPT_PARAM,
                MATCHING2_NOT_NP_SIGN_IN,
            ),
            (
                sv_nid::NP_MATCHING2_GET_SERVER_LOCAL,
                MATCHING2_NOT_NP_SIGN_IN,
            ),
            (
                sv_nid::NP_MATCHING2_GET_WORLD_INFO_LIST,
                MATCHING2_NOT_NP_SIGN_IN,
            ),
            (sv_nid::NP_MATCHING2_SEARCH_ROOM, MATCHING2_NOT_NP_SIGN_IN),
            (
                sv_nid::NP_MATCHING2_CREATE_JOIN_ROOM,
                MATCHING2_NOT_NP_SIGN_IN,
            ),
            (sv_nid::NP_MATCHING2_JOIN_ROOM, MATCHING2_NOT_NP_SIGN_IN),
            (
                sv_nid::NP_MATCHING2_SEND_ROOM_MESSAGE,
                MATCHING2_NOT_NP_SIGN_IN,
            ),
            (sv_nid::NP_MATCHING2_LEAVE_ROOM, MATCHING2_NOT_NP_SIGN_IN),
            (
                sv_nid::NP_MATCHING2_GRANT_ROOM_OWNER,
                MATCHING2_NOT_NP_SIGN_IN,
            ),
            (
                sv_nid::NP_MATCHING2_KICKOUT_ROOM_MEMBER,
                MATCHING2_NOT_NP_SIGN_IN,
            ),
            (
                sv_nid::NP_MATCHING2_GET_ROOM_DATA_EXTERNAL_LIST,
                MATCHING2_NOT_NP_SIGN_IN,
            ),
            (
                sv_nid::NP_MATCHING2_SET_ROOM_DATA_EXTERNAL,
                MATCHING2_NOT_NP_SIGN_IN,
            ),
            (
                sv_nid::NP_MATCHING2_SET_ROOM_DATA_INTERNAL,
                MATCHING2_NOT_NP_SIGN_IN,
            ),
            (
                sv_nid::NP_MATCHING2_SET_ROOM_MEMBER_DATA_INTERNAL,
                MATCHING2_NOT_NP_SIGN_IN,
            ),
            (
                sv_nid::NP_MATCHING2_REGISTER_SIGNALING_CALLBACK,
                MATCHING2_NOT_NP_SIGN_IN,
            ),
            (
                sv_nid::NP_MATCHING2_SIGNALING_GET_CONNECTION_STATUS,
                MATCHING2_NOT_NP_SIGN_IN,
            ),
            (
                sv_nid::NP_MATCHING2_SIGNALING_GET_CONNECTION_INFO,
                MATCHING2_NOT_NP_SIGN_IN,
            ),
            (sv_nid::NP_TUS_CREATE_TITLE_CTX, COMMUNITY_NO_LOGIN),
            (sv_nid::NP_TUS_GET_DATA_ASYNC, COMMUNITY_NO_LOGIN),
            (sv_nid::NP_TUS_SET_DATA_ASYNC, COMMUNITY_NO_LOGIN),
            (sv_nid::NP_TUS_DELETE_MULTI_SLOT_DATA, COMMUNITY_NO_LOGIN),
            (sv_nid::NP_TUS_DELETE_MULTI_SLOT_DATA_ASYNC, COMMUNITY_NO_LOGIN),
            (sv_nid::NP_TUS_POLL_ASYNC, COMMUNITY_NOT_INITIALIZED),
            (sv_nid::NP_TUS_WAIT_ASYNC, COMMUNITY_NOT_INITIALIZED),
            (np_nid::NP_WORD_FILTER_POLL_ASYNC, COMMUNITY_NOT_INITIALIZED),
            (np_nid::NP_WORD_FILTER_WAIT_ASYNC, COMMUNITY_NOT_INITIALIZED),
            (
                crate::nid::np::NP_BASIC_JOIN_GAME_ACK_RESPONSE_SEND,
                BASIC_SIGNED_OUT,
            ),
        ];
        for &(nid, want) in table {
            assert_eq!(call(nid), want, "{}", crate::nid::name(nid));
        }
        // Tearing down what was never created still succeeds (no cleanup loops).
        assert_eq!(call(sv_nid::NP_AUTH_DESTROY_REQUEST), 0);
        assert_eq!(call(sv_nid::NP_TUS_DELETE_REQUEST), 0);
        assert_eq!(call(sv_nid::NP_TUS_ABORT_REQUEST), 0);
        // The party library comes up and down locally; every question about a party is the
        // no-party answer.
        for nid in [
            party_nid::INIT,
            party_nid::REGISTER_HANDLER,
            party_nid::CHECK_CALLBACK,
            party_nid::TERM,
        ] {
            assert_eq!(call(nid), 0, "{}", crate::nid::name(nid));
        }
        for nid in [
            party_nid::GET_STATE,
            party_nid::GET_MEMBERS,
            party_nid::GET_MEMBER_INFO,
            party_nid::GET_MEMBER_VOICE_INFO,
        ] {
            assert_eq!(call(nid), 0x8055_2506, "{}", crate::nid::name(nid));
        }
    }
}

#[cfg(test)]
mod float_abi_tests {
    /// Every `#[hostcall]` handler with an `f32`/`f64` parameter or return, as
    /// `(module, function)`, found by reading the handlers' own source. A textual scan rather
    /// than a list, because the list is the thing under test.
    fn float_handlers() -> Vec<(String, String)> {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/vita");
        let mut out = Vec::new();
        for entry in std::fs::read_dir(&dir).expect("read src/vita") {
            let path = entry.expect("dir entry").path();
            if path.extension().is_none_or(|e| e != "rs") {
                continue;
            }
            let module = path.file_stem().unwrap().to_string_lossy().to_string();
            let src = std::fs::read_to_string(&path).expect("read a handler module");
            let mut rest = src.as_str();
            while let Some(at) = rest.find("#[hostcall]") {
                rest = &rest[at + "#[hostcall]".len()..];
                let Some(fn_at) = rest.find("fn ") else { break };
                let sig_end = rest[fn_at..].find('{').map_or(rest.len(), |e| fn_at + e);
                let sig = &rest[fn_at..sig_end];
                let name: String = sig[3..]
                    .chars()
                    .take_while(|c| c.is_alphanumeric() || *c == '_')
                    .collect();
                let floats = sig
                    .split(|c: char| !(c.is_alphanumeric() || c == '_'))
                    .any(|w| w == "f32" || w == "f64");
                if floats {
                    out.push((module.clone(), name));
                }
            }
        }
        out.sort();
        out
    }

    /// The NID constant(s) whose dispatch arm in this file calls `module::function(`.
    fn arms_calling(dispatch: &str, module: &str, function: &str) -> Vec<String> {
        let needle = format!("{module}::{function}(");
        let mut out = Vec::new();
        let mut from = 0;
        while let Some(at) = dispatch[from..].find(&needle) {
            let at = from + at;
            from = at + needle.len();
            let head = &dispatch[..at];
            let Some(arrow) = head.rfind("=>") else {
                continue;
            };
            let pattern = head[..arrow].trim_end();
            let start = pattern.rfind(['\n', '|']).map_or(0, |i| i + 1);
            out.push(pattern[start..].trim().to_string());
        }
        out
    }

    /// A handler that takes or returns a float, missing from [`super::float_abi`], is a
    /// handler a narrow-marshalling frontend (the browser) calls with 0.0 for every float.
    #[test]
    fn every_float_handler_is_listed() {
        let dispatch = include_str!("mod.rs");
        let list_at = dispatch
            .find("pub fn float_abi(")
            .expect("float_abi is in this file");
        // A Windows checkout carries CRLF, so the function's closing line is found either way.
        let tail = &dispatch[list_at..];
        let end = tail
            .find("\n}\n")
            .or_else(|| tail.find("\n}\r\n"))
            .expect("its end");
        let list = &tail[..end];
        let handlers = float_handlers();
        assert!(
            handlers
                .iter()
                .any(|(m, f)| m == "gxm" && f == "set_viewport"),
            "the scan found no float handler at all - it is broken, not passing: {handlers:?}"
        );
        for (module, function) in &handlers {
            let arms = arms_calling(dispatch, module, function);
            assert!(
                !arms.is_empty(),
                "{module}::{function} takes or returns a float but no dispatch arm here calls it"
            );
            for arm in arms {
                // As a whole word: `SET_VIEWPORT` must not pass on `SET_VIEWPORT_ENABLE`.
                let listed = list.match_indices(arm.as_str()).any(|(i, _)| {
                    !list[i + arm.len()..].starts_with(|c: char| c.is_alphanumeric() || c == '_')
                });
                assert!(
                    listed,
                    "{module}::{function} takes or returns a float, and its NID {arm} is not in `float_abi` - \
                     a frontend that marshals only the core registers would pass it 0.0"
                );
            }
        }
    }
}
