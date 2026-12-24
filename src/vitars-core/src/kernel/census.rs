//! The windowed per-thread retired census: who retired what since the
//! last [`SchedCore::census_take`](crate::sched::SchedCore::census_take),
//! how parallel the run actually was while it did so, and why resumes
//! stopped.
//!
//! Lifetime totals (`cpu_share_report`) cannot answer the SMP question:
//! boot and loading swamp gameplay, and a thread that dominated an hour
//! ago reads the same as one dominating now. A window that is taken and
//! reset says what the last interval looked like, which is the interval
//! a frame-time complaint is about. The runnable buckets are sampled at
//! the same charged suspensions the game clock divides by, so the
//! cap-3 mean is the divisor the clock actually used, not a second
//! measurement of a similar thing.

/// Block-reason buckets, in report order. The scheduler classifies the
/// host's wait phrase into one of these at the park; `token` is a block
/// a banked wake consumed before it parked, and `other` is a park the
/// host cannot name (including a scheduler-blocked thread the host has
/// no wait record for, which is a lost wakeup, not a guest wait).
pub const BLOCK_REASONS: [&str; 15] = [
    "lwmutex", "mutex", "rwlock", "sema", "msgpipe", "evf", "lwcond", "cond", "sleep", "join",
    "signal", "storage", "net", "token", "other",
];

// Bucket indices, in [`BLOCK_REASONS`] order.
pub const BLOCK_LWMUTEX: usize = 0;
pub const BLOCK_MUTEX: usize = 1;
pub const BLOCK_RWLOCK: usize = 2;
pub const BLOCK_SEMA: usize = 3;
pub const BLOCK_MSGPIPE: usize = 4;
pub const BLOCK_EVF: usize = 5;
pub const BLOCK_LWCOND: usize = 6;
pub const BLOCK_COND: usize = 7;
pub const BLOCK_SLEEP: usize = 8;
pub const BLOCK_JOIN: usize = 9;
pub const BLOCK_SIGNAL: usize = 10;
pub const BLOCK_STORAGE: usize = 11;
pub const BLOCK_NET: usize = 12;
/// Index of `token` in [`BLOCK_REASONS`].
pub const BLOCK_TOKEN: usize = 13;
/// Index of `other` in [`BLOCK_REASONS`].
pub const BLOCK_OTHER: usize = 14;

/// Classify a host wait phrase (see `ImportDispatch::thread_wait_reason`)
/// into a [`BLOCK_REASONS`] bucket. Order matters: `lwmutex` contains
/// `mutex` and `lwcond` contains `cond`, so the lightweight forms are
/// matched first.
pub fn classify_block(reason: &str) -> usize {
    let has = |needle: &str| reason.contains(needle);
    if has("lwmutex") {
        BLOCK_LWMUTEX
    } else if has("lwcond") {
        BLOCK_LWCOND
    } else if has("cond") {
        BLOCK_COND
    } else if has("mutex") {
        BLOCK_MUTEX
    } else if has("rwlock") {
        BLOCK_RWLOCK
    } else if has("sema") {
        BLOCK_SEMA
    } else if has("msgpipe") {
        BLOCK_MSGPIPE
    } else if has("eventflag") {
        BLOCK_EVF
    } else if has("sleeping") {
        BLOCK_SLEEP
    } else if has("joining") {
        BLOCK_JOIN
    } else if has("WaitSignal") {
        BLOCK_SIGNAL
    } else if has("storage") {
        BLOCK_STORAGE
    } else if has("SceNet") {
        BLOCK_NET
    } else {
        BLOCK_OTHER
    }
}

/// Stop buckets in a row/window: quantum, blocked, flip, finished.
pub const STOP_QUANTUM: usize = 0;
/// See [`STOP_QUANTUM`].
pub const STOP_BLOCKED: usize = 1;
/// See [`STOP_QUANTUM`].
pub const STOP_FLIP: usize = 2;
/// See [`STOP_QUANTUM`].
pub const STOP_FINISHED: usize = 3;

/// One thread's work in a census window.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CensusRow {
    pub thid: i32,
    /// The guest's own name for the thread, or `-` when it has none.
    pub name: String,
    pub priority: i32,
    /// CPU affinity mask the guest asked for (0 = unnamed/unknown).
    pub affinity: i32,
    /// Guest instructions retired in the window.
    pub retired: u64,
    /// Scheduler picks in the window.
    pub picks: u64,
    /// Resume ends in the window, by stop bucket.
    pub stops: [u64; 4],
}

/// One taken census window. Windows merge (the Android frame line sums
/// the per-run windows its 30 presents span), so every field is a sum
/// and rows merge by thid.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CensusWindow {
    pub rows: Vec<CensusRow>,
    /// Charged suspensions by runnable-thread count: 1, 2, 3, 4, 5+.
    pub runnable: [u64; 5],
    /// Guest work retired by the runnable count at its suspension,
    /// same buckets: the work-weighted twin of `runnable`. A block
    /// after a hundred instructions and a full quantum burn sample
    /// `runnable` alike, so its cap-3 mean weights the title's
    /// blocking pattern, not its parallelism; this weights the work
    /// itself. Fuel stands in where an engine reports no retired
    /// count, exactly as the clock charge falls back.
    pub runnable_retired: [u64; 5],
    /// Resume ends by stop bucket.
    pub stops: [u64; 4],
    /// Parks by [`BLOCK_REASONS`] bucket. Flip parks count here too
    /// (they park on the vblank sleep), so this can exceed the blocked
    /// stop count by the flips that actually parked.
    pub block_reasons: [u64; BLOCK_REASONS.len()],
    /// Guest instructions retired in the window, summed over rows.
    pub retired: u64,
    /// Refresh checks that paid the live-slot priority/affinity
    /// refresh under the host lock, and checks the generation
    /// gate skipped it for: the pair says whether a title
    /// changes priorities often enough to defeat the gate.
    pub pick_refreshes: u64,
    pub pick_refresh_skips: u64,
    /// Running resumes stopped early because a thread a drain
    /// made runnable outranked them with no core free for it:
    /// how often wake preemption actually fired in the window.
    pub preempts: u64,
}

impl CensusWindow {
    /// Fold `other` into this window.
    pub fn merge(&mut self, other: CensusWindow) {
        for row in other.rows {
            match self.rows.iter_mut().find(|r| r.thid == row.thid) {
                Some(held) => {
                    held.name = row.name;
                    held.priority = row.priority;
                    held.affinity = row.affinity;
                    held.retired = held.retired.saturating_add(row.retired);
                    held.picks = held.picks.saturating_add(row.picks);
                    for (a, b) in held.stops.iter_mut().zip(&row.stops) {
                        *a = a.saturating_add(*b);
                    }
                }
                None => self.rows.push(row),
            }
        }
        for (a, b) in self.runnable.iter_mut().zip(&other.runnable) {
            *a = a.saturating_add(*b);
        }
        for (a, b) in self
            .runnable_retired
            .iter_mut()
            .zip(&other.runnable_retired)
        {
            *a = a.saturating_add(*b);
        }
        for (a, b) in self.stops.iter_mut().zip(&other.stops) {
            *a = a.saturating_add(*b);
        }
        for (a, b) in self.block_reasons.iter_mut().zip(&other.block_reasons) {
            *a = a.saturating_add(*b);
        }
        self.retired = self.retired.saturating_add(other.retired);
        self.pick_refreshes = self.pick_refreshes.saturating_add(other.pick_refreshes);
        self.pick_refresh_skips = self
            .pick_refresh_skips
            .saturating_add(other.pick_refresh_skips);
        self.preempts = self.preempts.saturating_add(other.preempts);
    }

    /// Rows by window retired, most first, at most `n` of them.
    pub fn top(&self, n: usize) -> Vec<&CensusRow> {
        let mut rows: Vec<&CensusRow> = self.rows.iter().collect();
        rows.sort_by_key(|r| std::cmp::Reverse(r.retired));
        rows.truncate(n);
        rows
    }

    /// Percent of the window's retired the top `n` rows account for.
    pub fn coverage_top(&self, n: usize) -> f64 {
        if self.retired == 0 {
            return 0.0;
        }
        let covered: u64 = self.top(n).iter().map(|r| r.retired).sum();
        covered as f64 * 100.0 / self.retired as f64
    }

    /// Mean runnable threads per charged suspension, capped at the
    /// device's three game cores: the divisor the game clock used.
    /// 0 when no suspension was charged in the window.
    pub fn cap3_mean(&self) -> f64 {
        let total: u64 = self.runnable.iter().sum();
        if total == 0 {
            return 0.0;
        }
        let capped: u64 = self
            .runnable
            .iter()
            .enumerate()
            .map(|(i, c)| (i as u64 + 1).min(3) * c)
            .sum();
        capped as f64 / total as f64
    }

    /// The work-weighted cap-3 speedup: total work over the wall
    /// time that work takes when each suspension's share divides
    /// among the cores that were runnable for it, capped at three -
    /// the same divisor model the game clock charges by, applied to
    /// the work instead of the suspension count. This is the SMP
    /// ceiling the window's parallelism actually offers; `cap3_mean`
    /// beside it can read far lower (or higher) on a title whose
    /// blocks and burns sample different runnable counts. 0 when no
    /// work was charged in the window.
    pub fn cap3_weighted(&self) -> f64 {
        let total: u64 = self.runnable_retired.iter().sum();
        if total == 0 {
            return 0.0;
        }
        let wall: f64 = self
            .runnable_retired
            .iter()
            .enumerate()
            .map(|(i, w)| *w as f64 / (i as u64 + 1).min(3) as f64)
            .sum();
        total as f64 / wall
    }

    /// The frame-line segment: top `n` threads with shares and
    /// coverage, the runnable distribution with its cap-3 mean, the
    /// stop split, and the nonzero block reasons.
    pub fn format_line(&self, n: usize) -> String {
        use std::fmt::Write;
        let share = |retired: u64| {
            if self.retired == 0 {
                0.0
            } else {
                retired as f64 * 100.0 / self.retired as f64
            }
        };
        let mut s = format!(
            "census retired {}k rows {} top{n}cov {:.1}% [",
            self.retired / 1000,
            self.rows.len(),
            self.coverage_top(n),
        );
        for (i, row) in self.top(n).iter().enumerate() {
            if i > 0 {
                s.push_str("; ");
            }
            let name: String = row.name.chars().take(24).collect();
            let _ = write!(
                s,
                "{:#x} {name:?} prio={:#x} aff={:#x} {:.1}% picks={} q/b/flip/fin={}/{}/{}/{}",
                row.thid,
                row.priority,
                row.affinity,
                share(row.retired),
                row.picks,
                row.stops[STOP_QUANTUM],
                row.stops[STOP_BLOCKED],
                row.stops[STOP_FLIP],
                row.stops[STOP_FINISHED],
            );
        }
        let runnable_total: u64 = self.runnable.iter().sum();
        let pct = |c: u64| {
            if runnable_total == 0 {
                0.0
            } else {
                c as f64 * 100.0 / runnable_total as f64
            }
        };
        let _ = write!(
            s,
            "] runnable 1={:.1}% 2={:.1}% 3={:.1}% 4={:.1}% 5+={:.1}% cap3mean={:.2} \
             cap3w={:.2} stops q={} b={} flip={} fin={} blocks",
            pct(self.runnable[0]),
            pct(self.runnable[1]),
            pct(self.runnable[2]),
            pct(self.runnable[3]),
            pct(self.runnable[4]),
            self.cap3_mean(),
            self.cap3_weighted(),
            self.stops[STOP_QUANTUM],
            self.stops[STOP_BLOCKED],
            self.stops[STOP_FLIP],
            self.stops[STOP_FINISHED],
        );
        let mut any_block = false;
        for (name, count) in BLOCK_REASONS.iter().zip(&self.block_reasons) {
            if *count > 0 {
                any_block = true;
                let _ = write!(s, " {name}={count}");
            }
        }
        if !any_block {
            s.push_str(" none");
        }
        let _ = write!(
            s,
            " refresh {}/{} preempt={}",
            self.pick_refreshes, self.pick_refresh_skips, self.preempts
        );
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(thid: i32, retired: u64) -> CensusRow {
        CensusRow {
            thid,
            name: format!("t{thid}"),
            priority: 0x40,
            affinity: 0x7,
            retired,
            picks: 1,
            stops: [1, 2, 3, 0],
        }
    }

    #[test]
    fn block_phrases_classify_into_their_buckets() {
        assert_eq!(classify_block("blocked on lwmutex work=0x1"), 0);
        assert_eq!(classify_block("blocked on mutex uid=0x1"), 1);
        assert_eq!(classify_block("blocked on lwcond work=0x1"), 6);
        assert_eq!(classify_block("blocked on cond uid=0x1"), 7);
        assert_eq!(
            classify_block("blocked on cond uid=0x1 (mutex uid=0x2)"),
            7
        );
        assert_eq!(classify_block("blocked on sema uid=0x1 need=1"), 3);
        assert_eq!(classify_block("blocked on eventflag uid=0x1"), 5);
        assert_eq!(classify_block("sleeping until_us=5 (now 1)"), 8);
        assert_eq!(classify_block("joining thid=0x40"), 9);
        assert_eq!(
            classify_block("blocked on sceKernelWaitSignal (UNTIMED)"),
            10
        );
        assert_eq!(classify_block("awaiting storage io_us=5"), 11);
        assert_eq!(classify_block("blocked in a SceNet call"), 12);
        assert_eq!(classify_block("RUNNABLE"), BLOCK_OTHER);
        assert_eq!(classify_block(""), BLOCK_OTHER);
    }

    #[test]
    fn windows_merge_and_the_line_names_the_top_six() {
        let mut window = CensusWindow {
            rows: (0..8).map(|i| row(i, (8 - i) as u64 * 100)).collect(),
            runnable: [10, 20, 30, 20, 20],
            runnable_retired: [100, 200, 300, 400, 500],
            stops: [40, 30, 20, 10],
            retired: 3600,
            preempts: 3,
            ..Default::default()
        };
        window.block_reasons[3] = 7;
        let mut later = CensusWindow {
            rows: vec![row(0, 400), row(99, 50)],
            runnable: [0, 0, 100, 0, 0],
            runnable_retired: [0, 0, 700, 0, 0],
            stops: [1, 1, 1, 1],
            retired: 450,
            preempts: 4,
            ..Default::default()
        };
        later.block_reasons[8] = 3;
        window.merge(later);
        assert_eq!(window.retired, 4050);
        assert_eq!(window.rows.len(), 9);
        assert_eq!(window.top(6).len(), 6);
        assert_eq!(window.top(1)[0].thid, 0);
        assert_eq!(window.top(1)[0].retired, 1200);
        // (10 + 40 + 3*70 + 300) / 200 charged suspensions.
        assert!((window.cap3_mean() - 2.8).abs() < 1e-9);
        assert_eq!(window.runnable_retired, [100, 200, 1000, 400, 500]);
        // 2200 work over 100 + 100 + 1000/3 + 400/3 + 500/3 wall.
        assert!((window.cap3_weighted() - 2200.0 / (200.0 + 1900.0 / 3.0)).abs() < 1e-9);
        let line = window.format_line(6);
        assert!(line.contains("top6cov"), "{line}");
        assert!(line.contains("cap3mean=2.80"), "{line}");
        assert!(line.contains("runnable 1=5.0%"), "{line}");
        assert!(line.contains("5+=10.0%"), "{line}");
        assert!(line.contains("stops q=41 b=31 flip=21 fin=11"), "{line}");
        assert!(line.contains("blocks sema=7 sleep=3"), "{line}");
        assert!(line.contains("preempt=7"), "{line}");
        assert!(line.contains("aff=0x7"), "{line}");
        // The seventh thread by retired is not named.
        assert!(!line.contains("\"t7\""), "{line}");
    }

    #[test]
    fn an_empty_window_formats_as_zeroes_not_nan() {
        let line = CensusWindow::default().format_line(6);
        assert!(line.contains("top6cov 0.0%"), "{line}");
        assert!(line.contains("cap3mean=0.00"), "{line}");
        assert!(line.contains("cap3w=0.00"), "{line}");
        assert!(line.contains("blocks none"), "{line}");
    }

    // The suspension-weighted mean reads the blocking pattern, not
    // the parallelism: ninety blocks after ten instructions each at
    // one runnable, ten quantum burns at three. The mean says 1.20
    // cores; the work itself ran at 2.99. Only the weighted figure
    // is an SMP ceiling.
    #[test]
    fn cap3_weighted_weights_work_not_suspensions() {
        let window = CensusWindow {
            runnable: [90, 0, 10, 0, 0],
            runnable_retired: [900, 0, 999_100, 0, 0],
            retired: 1_000_000,
            ..Default::default()
        };
        assert!((window.cap3_mean() - 1.2).abs() < 1e-9);
        assert!((window.cap3_weighted() - 2.9946).abs() < 1e-4);
        let line = window.format_line(6);
        assert!(line.contains("cap3mean=1.20 cap3w=2.99"), "{line}");
    }
}
