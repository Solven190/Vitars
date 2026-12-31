//! Aggregated frame timing: where one presented frame's wall time went.
//!
//! The guest run and the present are separate calls from the shell, so
//! guest time accumulates here between presents and is charged to the
//! next present. One summary line per window of presents names the
//! average guest, scene-build, chain-draw and present-quad costs, the
//! worst total, and how many retained presents were skipped because
//! the picture on screen was already the retained one. Without this
//! split a slow frame cannot be told apart from a slow guest.

use std::collections::HashMap;
use std::sync::Mutex;

use std::time::Duration;
use vitars_core::CensusWindow;

/// One window's guest-work counters: rounds, imports,
/// retired, import-class counts and microseconds, JIT
/// counters, then the non-setter GXM counts and
/// microseconds split by sub-class (draw, scene, flip,
/// wait, transfer, other - see the core's
/// `gxm_subclass`). The sub-class sums are the GXM
/// class totals; the split is what separates draw
/// capture from the flip/wait geometry resolve.
type GuestWork = (
    u64,
    u64,
    u64,
    [u64; 5],
    [u64; 5],
    [u64; 15],
    [u64; 6],
    [u64; 6],
);

/// Guest-run time since the last present, charged to the next one.
static GUEST: Mutex<Duration> = Mutex::new(Duration::ZERO);

/// Guest work counters since the last present, as
/// `(rounds, imports, retired, import classes)` deltas:
/// scheduler resumes, host-call dispatches, guest
/// instructions retired, and dispatches split by service
/// family. Together they split the guest bucket into
/// guest execution, host calls and scheduler rounds,
/// which have entirely different fixes.
static GUEST_WORK: Mutex<GuestWork> =
    Mutex::new((0, 0, 0, [0; 5], [0; 5], [0; 15], [0; 6], [0; 6]));

/// Last cumulative counter totals seen, differenced by
/// [`record_guest_counters`].
static GUEST_TOTALS: Mutex<Option<GuestWork>> = Mutex::new(None);

/// Cumulative per-NID census totals last seen, and the
/// window's differenced `(dispatches, host nanoseconds)`
/// by NID, merged into the next summary line. Only the
/// GXM-setter and other classes are censused (see the
/// core's `import_census`): those are the buckets whose
/// composition the class totals cannot name.
static CENSUS_TOTALS: Mutex<Option<HashMap<u32, (u64, u64)>>> = Mutex::new(None);
static IMPORT_CENSUS: Mutex<Option<HashMap<u32, (u64, u64)>>> = Mutex::new(None);

/// Charge the census delta since the last call to the
/// next present, from cumulative totals read at a run's
/// start, as [`record_guest_counters`] does its counters.
pub(crate) fn record_import_census(census: Vec<(u32, u64, u64)>) {
    let now: HashMap<u32, (u64, u64)> =
        census.into_iter().map(|(nid, count, ns)| (nid, (count, ns))).collect();
    let mut totals = CENSUS_TOTALS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(last) = totals.as_ref() {
        let mut window = IMPORT_CENSUS.lock().unwrap_or_else(|e| e.into_inner());
        let window = window.get_or_insert_with(HashMap::new);
        for (&nid, &(count, ns)) in &now {
            let (last_count, last_ns) = last.get(&nid).copied().unwrap_or((0, 0));
            let entry = window.entry(nid).or_insert((0, 0));
            entry.0 = entry.0.saturating_add(count.saturating_sub(last_count));
            entry.1 = entry.1.saturating_add(ns.saturating_sub(last_ns));
        }
    }
    *totals = Some(now);
}

/// Charge the guest work since the last call to the
/// next present, from cumulative scheduler totals read
/// at a run's start: the delta is the previous run's
/// work, charged beside its time.
pub(crate) fn record_guest_counters(
    rounds: u64,
    imports: u64,
    retired: u64,
    classes: [u64; 5],
    class_us: [u64; 5],
    jit: [u64; 15],
    gxm_subs: [u64; 6],
    gxm_sub_us: [u64; 6],
) {
    let mut totals = GUEST_TOTALS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((
        last_rounds,
        last_imports,
        last_retired,
        last_classes,
        last_us,
        last_jit,
        last_subs,
        last_sub_us,
    )) = *totals
    {
        let mut work = GUEST_WORK.lock().unwrap_or_else(|e| e.into_inner());
        work.0 = work.0.saturating_add(rounds.saturating_sub(last_rounds));
        work.1 = work.1.saturating_add(imports.saturating_sub(last_imports));
        work.2 = work.2.saturating_add(retired.saturating_sub(last_retired));
        for (held, (now, last)) in work.3.iter_mut().zip(classes.iter().zip(&last_classes)) {
            *held = held.saturating_add(now.saturating_sub(*last));
        }
        for (held, (now, last)) in work.4.iter_mut().zip(class_us.iter().zip(&last_us)) {
            *held = held.saturating_add(now.saturating_sub(*last));
        }
        for (held, (now, last)) in work.5.iter_mut().zip(jit.iter().zip(&last_jit)) {
            *held = held.saturating_add(now.saturating_sub(*last));
        }
        for (held, (now, last)) in work.6.iter_mut().zip(gxm_subs.iter().zip(&last_subs)) {
            *held = held.saturating_add(now.saturating_sub(*last));
        }
        for (held, (now, last)) in work.7.iter_mut().zip(gxm_sub_us.iter().zip(&last_sub_us)) {
            *held = held.saturating_add(now.saturating_sub(*last));
        }
    }
    *totals = Some((
        rounds, imports, retired, classes, class_us, jit, gxm_subs, gxm_sub_us,
    ));
}

/// Retired-census windows since the last summary line, merged: one
/// window is taken per guest run and the line spans [`WINDOW`]
/// presents, so the census segment describes the same interval as
/// the timing averages beside it.
static CENSUS: Mutex<CensusWindow> = Mutex::new(CensusWindow {
    rows: Vec::new(),
    runnable: [0; 5],
    runnable_retired: [0; 5],
    stops: [0; 4],
    block_reasons: [0; vitars_core::census::BLOCK_REASONS.len()],
    retired: 0,
    pick_refreshes: 0,
    pick_refresh_skips: 0,
    preempts: 0,
});

/// Merge one taken census window into the next summary line.
pub(crate) fn record_census(window: CensusWindow) {
    CENSUS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .merge(window);
}

fn take_census() -> CensusWindow {
    std::mem::take(&mut *CENSUS.lock().unwrap_or_else(|e| e.into_inner()))
}

fn take_guest_work() -> GuestWork {
    std::mem::take(&mut *GUEST_WORK.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Charge one guest run call to the next present.
pub(crate) fn record_guest(elapsed: Duration) {
    let mut guest = GUEST.lock().unwrap_or_else(|e| e.into_inner());
    // Cap the charge: a session that never reaches a Vulkan present
    // (Vulkan fallback, no surface, guest exit) must not dump minutes
    // of guest time into the next title's first summary.
    *guest = (*guest + elapsed).min(Duration::from_secs(5));
}

/// Drop accumulated guest time without charging it: the Vulkan path
/// and fallback presents do not emit the breakdown.
pub(crate) fn drain_guest() {
    let _ = take_guest();
    let _ = take_guest_work();
    let _ = take_census();
    let _ = IMPORT_CENSUS.lock().unwrap_or_else(|e| e.into_inner()).take();
}

fn take_guest() -> Duration {
    std::mem::take(&mut *GUEST.lock().unwrap_or_else(|e| e.into_inner()))
}
