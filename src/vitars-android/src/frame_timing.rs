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

/// Presents per summary line.
const WINDOW: u32 = 30;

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

/// The census segment of the summary line: the heaviest
/// censused services by host nanoseconds, named, as
/// dispatches and host milliseconds per present. This is
/// what tells a setter bucket of precomputed binds from
/// one of uniform writes, and an other bucket of TLS
/// reads from one of audio calls - the split the class
/// totals cannot make.
fn import_census_segment(presents: f64) -> String {
    let window = IMPORT_CENSUS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take()
        .unwrap_or_default();
    let mut rows: Vec<(u32, u64, u64)> = window
        .into_iter()
        .filter(|&(_, (count, _))| count > 0)
        .map(|(nid, (count, ns))| (nid, count, ns))
        .collect();
    rows.sort_by(|a, b| b.2.cmp(&a.2).then(b.1.cmp(&a.1)));
    let mut out = String::from("import census gxm-set+other top");
    for (nid, count, ns) in rows.into_iter().take(8) {
        out.push_str(&format!(
            " {} {:.0}/{:.2}ms",
            vitars_core::nid::name(nid),
            count as f64 / presents,
            ns as f64 / 1.0e6 / presents,
        ));
    }
    out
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
    // (wgpu fallback, no surface, guest exit) must not dump minutes
    // of guest time into the next title's first summary.
    *guest = (*guest + elapsed).min(Duration::from_secs(5));
}

/// Drop accumulated guest time without charging it: the wgpu path
/// and fallback presents do not emit the breakdown.
pub(crate) fn drain_guest() {
    let _ = take_guest();
    let _ = take_guest_work();
    let _ = take_census();
    let _ = IMPORT_CENSUS.lock().unwrap_or_else(|e| e.into_inner()).take();
    // Re-baseline the draw phases too, so the drained interval is
    // not charged to the next Vulkan window.
    *DRAW_PHASE_TOTALS.lock().unwrap_or_else(|e| e.into_inner()) =
        Some(vitars_core::perf::always_counters());
}

/// Last cumulative draw-phase totals seen, differenced by
/// [`take_draw_phases`]. The nine always-timed phases (texture
/// miss path, binding gate, snapshot compare, GXP capture,
/// uniform banks, snapshot-lock wait, SA-bank stamp/compare/
/// miss) are what `sceGxmDraw`
/// pays inside the guest bucket; without them the guest line
/// cannot say whether texture proving is worth moving off the
/// guest thread, and a device run sets no perf knob to ask.
static DRAW_PHASE_TOTALS: Mutex<Option<[(vitars_core::perf::Phase, u64, u64, u64); 9]>> =
    Mutex::new(None);

/// The draw phases' `(ns, entries, bytes)` since the last call,
/// per phase in `always_timed` order.
fn take_draw_phases() -> [(u64, u64, u64); 9] {
    let now = vitars_core::perf::always_counters();
    let mut totals = DRAW_PHASE_TOTALS.lock().unwrap_or_else(|e| e.into_inner());
    let deltas = match *totals {
        Some(last) => std::array::from_fn(|i| {
            (
                now[i].1.saturating_sub(last[i].1),
                now[i].2.saturating_sub(last[i].2),
                now[i].3.saturating_sub(last[i].3),
            )
        }),
        None => [(0, 0, 0); 9],
    };
    *totals = Some(now);
    deltas
}

/// Short names for the draw phases, in `always_timed` order.
const DRAW_PHASE_NAMES: [&str; 9] = [
    "tex", "bind", "cmp", "gxp", "unif", "snapwait", "sa-stamp", "sa-cmp", "sa-miss",
];

/// The draw-phase segment of the summary line: per present, each
/// phase's milliseconds and entries, so a phase is read as
/// ms over entries and never as a bare total. Bytes ride only
/// where a phase moves them (the compare and the miss path).
fn draw_phase_segment(phases: &[(u64, u64, u64); 9], presents: f64) -> String {
    let mut out = String::from("draw phases");
    for (name, (ns, entries, bytes)) in DRAW_PHASE_NAMES.iter().zip(phases) {
        out.push_str(&format!(
            " {name} {:.2}ms/{:.0}",
            *ns as f64 / 1.0e6 / presents,
            *entries as f64 / presents,
        ));
        if *bytes > 0 {
            out.push_str(&format!("/{:.0}KB", *bytes as f64 / 1024.0 / presents));
        }
    }
    out
}

fn take_guest() -> Duration {
    std::mem::take(&mut *GUEST.lock().unwrap_or_else(|e| e.into_inner()))
}

/// One present's measured parts.
#[derive(Clone, Copy, Default)]
pub(crate) struct PresentParts {
    /// Serial pipeline-head work charged to this present: the
    /// held finish, the take and the writeback baselines, guest
    /// stopped on the render thread. Zero on a present that never
    /// went through a head; an aborted head's work folds into the
    /// synchronous present that followed it.
    pub head: Duration,
    /// How long the head (or drain) waited for the previous job:
    /// serial time the present did not hide behind the guest.
    pub join_wait: Duration,
    pub build: Duration,
    pub draw: Duration,
    /// The held finish and present wait inside `draw`.
    pub finish: Duration,
    pub wait: Duration,
    pub present: Duration,
    pub scenes: u32,
    pub retained_skipped: bool,
}

/// Running sums over one window of presents.
#[derive(Default)]
pub(crate) struct FrameTiming {
    presents: u32,
    fresh: u32,
    skipped: u32,
    scenes: u32,
    guest: Duration,
    guest_work: GuestWork,
    build: Duration,
    draw: Duration,
    finish: Duration,
    wait: Duration,
    present: Duration,
    worst_total: Duration,
    /// Present-pipeline counters, noted at the head (enqueue, join,
    /// head) and in the job (owed writebacks) between records, so
    /// they land in the next window the job records: steady-state
    /// averages, one window of lag at the edges. `join_wait` near
    /// zero with `overlapped` near a guest frame is the proof the
    /// present hid behind the guest instead of serialising with it;
    /// `head` is the serial work that never overlaps, charged per
    /// present through [`PresentParts`] and averaged per head.
    enqueued: u32,
    joins: u32,
    heads: u32,
    head: Duration,
    join_wait: Duration,
    overlapped: Duration,
    owed_deferred: u32,
    /// The always-timed draw phases over the window, differenced
    /// per present by [`take_draw_phases`]: `(ns, entries, bytes)`.
    draw_phases: [(u64, u64, u64); 9],
}

impl FrameTiming {
    /// One job enqueued at a pipeline head.
    pub(crate) fn note_enqueue(&mut self) {
        self.enqueued += 1;
    }

    /// One job joined at a pipeline head or drain: how long it
    /// ran before it completed, capped at completion so idle time
    /// after it is not claimed as overlap. The wait itself rides
    /// in [`PresentParts::join_wait`], so it is charged to a
    /// present's total exactly once.
    pub(crate) fn note_join(&mut self, overlapped: Duration) {
        self.joins += 1;
        self.overlapped += overlapped;
    }

    /// One pipeline head ran its serial preparation. The duration
    /// rides in [`PresentParts::head`]; this counts the heads it
    /// averages over, aborted heads included.
    pub(crate) fn note_head(&mut self) {
        self.heads += 1;
    }

    /// Writebacks a non-deferrable chain stashed in the job to land
    /// at the next head, one frame late.
    pub(crate) fn note_owed(&mut self, count: u32) {
        self.owed_deferred += count;
    }

    /// Fold one present in; returns the summary line when the window
    /// fills, and resets for the next window.
    pub(crate) fn record(&mut self, parts: PresentParts) -> Option<String> {
        let guest = take_guest();
        let guest_work = take_guest_work();
        for (held, delta) in self.draw_phases.iter_mut().zip(take_draw_phases()) {
            held.0 += delta.0;
            held.1 += delta.1;
            held.2 += delta.2;
        }
        self.presents += 1;
        if parts.retained_skipped {
            self.skipped += 1;
        } else {
            self.fresh += 1;
        }
        self.scenes += parts.scenes;
        self.guest += guest;
        self.guest_work.0 += guest_work.0;
        self.guest_work.1 += guest_work.1;
        self.guest_work.2 += guest_work.2;
        for (held, delta) in self.guest_work.3.iter_mut().zip(&guest_work.3) {
            *held += delta;
        }
        for (held, delta) in self.guest_work.4.iter_mut().zip(&guest_work.4) {
            *held += delta;
        }
        for (held, delta) in self.guest_work.5.iter_mut().zip(&guest_work.5) {
            *held += delta;
        }
        for (held, delta) in self.guest_work.6.iter_mut().zip(&guest_work.6) {
            *held += delta;
        }
        for (held, delta) in self.guest_work.7.iter_mut().zip(&guest_work.7) {
            *held += delta;
        }
        self.head += parts.head;
        self.join_wait += parts.join_wait;
        self.build += parts.build;
        self.draw += parts.draw;
        self.finish += parts.finish;
        self.wait += parts.wait;
        self.present += parts.present;
        let total = guest + parts.head + parts.join_wait + parts.build + parts.draw + parts.present;
        self.worst_total = self.worst_total.max(total);
        if self.presents < WINDOW {
            return None;
        }
        let n = f64::from(self.presents);
        // One denominator for every average: per present, which is per
        // completed guest frame now that mid-frame slices no longer
        // present. Dividing build/draw by non-skipped presents while
        // guest divided by all presents made the parts sum to more
        // than the frame they were meant to split.
        let avg = |d: Duration| d.as_secs_f64() * 1000.0 / n;
        let line = format!(
            "frame timing over {} presents ({} presented, {} retained skipped, \
             {:.1} scenes/present): guest {:.1}ms build {:.1}ms draw {:.1}ms \
             present {:.1}ms avg, worst total {:.1}ms, guest work {:.0} rounds \
             {:.0} imports ({:.0} fast, {:.0} inline) {:.0}k retired/present (gxm-set {:.0} gxm {:.0} \
             lwmutex {:.0} clock/thread {:.0} other {:.0}; host ms \
             gxm-set {:.1} gxm {:.1} lwmutex {:.1} clock/thread {:.1} \
             other {:.1}; gxm split draw {:.0}/{:.1}ms scene {:.0}/{:.1}ms \
             flip {:.0}/{:.1}ms wait {:.0}/{:.1}ms transfer {:.0}/{:.1}ms \
             other {:.0}/{:.1}ms; jit fetch {:.0}k uniq {:.0}k cb {:.0}k inval {:.0} ranges \
             {:.0}KB (guest {:.0} host {:.0} maint {:.0}) clears {:.1} maint {:.0} \
             isb {:.0} runs {:.0} spawns {:.1}/present), draw split \
             finish {:.1}ms wait {:.1}ms, pipeline enqueued {} joins {} \
             join-wait {:.2}ms head {:.2}ms overlapped {:.1}ms owed-deferred {}",
            self.presents,
            self.fresh,
            self.skipped,
            f64::from(self.scenes) / n,
            self.guest.as_secs_f64() * 1000.0 / n,
            avg(self.build),
            avg(self.draw),
            avg(self.present),
            self.worst_total.as_secs_f64() * 1000.0,
            self.guest_work.0 as f64 / n,
            self.guest_work.1 as f64 / n,
            self.guest_work.5[13] as f64 / n,
            self.guest_work.5[14] as f64 / n,
            self.guest_work.2 as f64 / n / 1000.0,
            self.guest_work.3[0] as f64 / n,
            self.guest_work.3[1] as f64 / n,
            self.guest_work.3[2] as f64 / n,
            self.guest_work.3[3] as f64 / n,
            self.guest_work.3[4] as f64 / n,
            self.guest_work.4[0] as f64 / n / 1000.0,
            self.guest_work.4[1] as f64 / n / 1000.0,
            self.guest_work.4[2] as f64 / n / 1000.0,
            self.guest_work.4[3] as f64 / n / 1000.0,
            self.guest_work.4[4] as f64 / n / 1000.0,
            self.guest_work.6[0] as f64 / n,
            self.guest_work.7[0] as f64 / n / 1000.0,
            self.guest_work.6[1] as f64 / n,
            self.guest_work.7[1] as f64 / n / 1000.0,
            self.guest_work.6[2] as f64 / n,
            self.guest_work.7[2] as f64 / n / 1000.0,
            self.guest_work.6[3] as f64 / n,
            self.guest_work.7[3] as f64 / n / 1000.0,
            self.guest_work.6[4] as f64 / n,
            self.guest_work.7[4] as f64 / n / 1000.0,
            self.guest_work.6[5] as f64 / n,
            self.guest_work.7[5] as f64 / n / 1000.0,
            self.guest_work.5[0] as f64 / n / 1000.0,
            self.guest_work.5[1] as f64 / n / 1000.0,
            self.guest_work.5[5] as f64 / n / 1000.0,
            self.guest_work.5[6] as f64 / n,
            self.guest_work.5[7] as f64 / n / 1024.0,
            self.guest_work.5[2] as f64 / n,
            self.guest_work.5[3] as f64 / n,
            self.guest_work.5[4] as f64 / n,
            self.guest_work.5[8] as f64 / n,
            self.guest_work.5[9] as f64 / n,
            self.guest_work.5[10] as f64 / n,
            self.guest_work.5[11] as f64 / n,
            self.guest_work.5[12] as f64 / n,
            avg(self.finish),
            avg(self.wait),
            self.enqueued,
            self.joins,
            // Per join, not per present: the head's wait for the
            // job it joined. No joins reads as no wait.
            if self.joins > 0 {
                self.join_wait.as_secs_f64() * 1000.0 / f64::from(self.joins)
            } else {
                0.0
            },
            // Per head, not per present: the serial finish, take
            // and baselines one head pays before enqueueing.
            if self.heads > 0 {
                self.head.as_secs_f64() * 1000.0 / f64::from(self.heads)
            } else {
                0.0
            },
            if self.joins > 0 {
                self.overlapped.as_secs_f64() * 1000.0 / f64::from(self.joins)
            } else {
                0.0
            },
            self.owed_deferred,
        );
        let line = format!(
            "{line}; {}; {}; {}",
            draw_phase_segment(&self.draw_phases, n),
            import_census_segment(n),
            take_census().format_line(6)
        );
        *self = Self::default();
        Some(line)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summary_waits_for_the_window_and_resets() {
        let mut timing = FrameTiming::default();
        record_guest(Duration::from_millis(10));
        let parts = PresentParts {
            head: Duration::from_millis(2),
            join_wait: Duration::from_millis(1),
            build: Duration::from_millis(1),
            draw: Duration::from_millis(2),
            finish: Duration::from_millis(1),
            wait: Duration::ZERO,
            present: Duration::from_millis(3),
            scenes: 7,
            retained_skipped: false,
        };
        for _ in 0..WINDOW - 1 {
            assert!(timing.record(parts).is_none());
        }
        // Pipeline counters noted between records land in the line:
        // join-wait averages per join, head per head, overlapped
        // per join; head and join-wait ride in every part above,
        // so their sums divide by the two joins and heads noted.
        timing.note_enqueue();
        timing.note_enqueue();
        timing.note_join(Duration::from_millis(48));
        timing.note_join(Duration::from_millis(50));
        timing.note_head();
        timing.note_head();
        timing.note_owed(3);
        // Census windows taken per guest run merge into the line.
        let mut census = CensusWindow {
            runnable: [1, 2, 3, 4, 5],
            stops: [6, 7, 8, 9],
            retired: 2_000,
            ..Default::default()
        };
        census.rows.push(vitars_core::CensusRow {
            thid: 0x40,
            name: "main".to_string(),
            priority: 0x40,
            affinity: 0x7,
            retired: 2_000,
            picks: 10,
            stops: [6, 0, 8, 0],
        });
        record_census(census);
        let line = timing.record(parts).expect("window fills");
        assert!(line.contains("guest 0.3ms"), "{line}");
        assert!(line.contains("build 1.0ms"), "{line}");
        assert!(line.contains("draw 2.0ms"), "{line}");
        assert!(line.contains("present 3.0ms"), "{line}");
        assert!(line.contains("finish 1.0ms"), "{line}");
        // Worst total charges the serial head and join-wait too:
        // 10 guest + 2 head + 1 join-wait + 1 build + 2 draw + 3 present.
        assert!(line.contains("worst total 19.0ms"), "{line}");
        assert!(line.contains("wait 0.0ms"), "{line}");
        assert!(line.contains("7.0 scenes/present"), "{line}");
        assert!(
            line.contains(
                "pipeline enqueued 2 joins 2 join-wait 15.00ms head 30.00ms overlapped 49.0ms owed-deferred 3"
            ),
            "{line}"
        );
        assert!(
            line.contains(
                "census retired 2k rows 1 top6cov 100.0% [0x40 \"main\" prio=0x40 aff=0x7 100.0%"
            ),
            "{line}"
        );
        assert!(line.contains("cap3mean=2.73"), "{line}");
        // The draw phases ride every summary line, knob or none:
        // ms and entries per present, bytes where a phase moves them.
        assert!(line.contains("draw phases tex "), "{line}");
        assert!(line.contains(" snapwait "), "{line}");
        let segment = draw_phase_segment(
            &[
                (30_000_000, 300, 3_072_000),
                (15_000_000, 600, 0),
                (6_000_000, 900, 30_720_000),
                (9_000_000, 1_200, 0),
                (3_000_000, 600, 0),
                (0, 0, 0),
                (1_500_000, 600, 307_200),
                (600_000, 300, 153_600),
                (900_000, 60, 61_440),
            ],
            30.0,
        );
        assert_eq!(
            segment,
            "draw phases tex 1.00ms/10/100KB bind 0.50ms/20 cmp 0.20ms/30/1000KB \
             gxp 0.30ms/40 unif 0.10ms/20 snapwait 0.00ms/0 \
             sa-stamp 0.05ms/20/10KB sa-cmp 0.02ms/10/5KB sa-miss 0.03ms/2/2KB"
        );
        assert!(timing.record(parts).is_none());

        // Retained skips are counted, not fresh.
        let mut timing = FrameTiming::default();
        let skipped = PresentParts {
            retained_skipped: true,
            ..Default::default()
        };
        let mut line = None;
        for _ in 0..WINDOW {
            line = timing.record(skipped).or(line);
        }
        let line = line.expect("window fills");
        assert!(line.contains("0 presented, 30 retained skipped"), "{line}");

        // Every average shares the per-present denominator, skipped
        // presents included, so the parts sum to the frame.
        let mut timing = FrameTiming::default();
        record_guest(Duration::from_millis(300));
        let mut line = None;
        for i in 0..WINDOW {
            let parts = if i % 2 == 0 {
                PresentParts {
                    build: Duration::from_millis(2),
                    draw: Duration::from_millis(4),
                    present: Duration::from_millis(2),
                    scenes: 6,
                    ..Default::default()
                }
            } else {
                skipped
            };
            line = timing.record(parts).or(line);
        }
        let line = line.expect("window fills");
        assert!(line.contains("guest 10.0ms"), "{line}");
        assert!(line.contains("build 1.0ms"), "{line}");
        assert!(line.contains("draw 2.0ms"), "{line}");
        assert!(line.contains("3.0 scenes/present"), "{line}");
    }
}
