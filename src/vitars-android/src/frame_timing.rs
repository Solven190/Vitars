//! Aggregated frame timing: where one presented frame's wall time went.
//!
//! The guest run and the present are separate calls from the shell, so
//! guest time accumulates here between presents and is charged to the
//! next present. One summary line per window of presents names the
//! average guest, scene-build, chain-draw and present-quad costs, the
//! worst total, and how many retained presents were skipped because
//! the picture on screen was already the retained one. Without this
//! split a slow frame cannot be told apart from a slow guest.

use std::sync::Mutex;
use std::time::Duration;

/// Presents per summary line.
const WINDOW: u32 = 30;

/// Guest-run time since the last present, charged to the next one.
static GUEST: Mutex<Duration> = Mutex::new(Duration::ZERO);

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
}

fn take_guest() -> Duration {
    std::mem::take(&mut *GUEST.lock().unwrap_or_else(|e| e.into_inner()))
}

/// One present's measured parts.
#[derive(Clone, Copy, Default)]
pub(crate) struct PresentParts {
    pub build: Duration,
    pub draw: Duration,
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
    build: Duration,
    draw: Duration,
    present: Duration,
    worst_total: Duration,
}

impl FrameTiming {
    /// Fold one present in; returns the summary line when the window
    /// fills, and resets for the next window.
    pub(crate) fn record(&mut self, parts: PresentParts) -> Option<String> {
        let guest = take_guest();
        self.presents += 1;
        if parts.retained_skipped {
            self.skipped += 1;
        } else {
            self.fresh += 1;
        }
        self.scenes += parts.scenes;
        self.guest += guest;
        self.build += parts.build;
        self.draw += parts.draw;
        self.present += parts.present;
        let total = guest + parts.build + parts.draw + parts.present;
        self.worst_total = self.worst_total.max(total);
        if self.presents < WINDOW {
            return None;
        }
        let n = f64::from(self.presents);
        // Build/draw/present happen only on presented (non-skipped)
        // frames, so their averages divide by those, not by skips.
        let presented = f64::from(self.fresh.max(1));
        let avg = |d: Duration| d.as_secs_f64() * 1000.0 / presented;
        let line = format!(
            "frame timing over {} presents ({} presented, {} retained skipped, \
             {:.1} scenes/present): guest {:.1}ms build {:.1}ms draw {:.1}ms \
             present {:.1}ms avg, worst total {:.1}ms",
            self.presents,
            self.fresh,
            self.skipped,
            f64::from(self.scenes) / n,
            self.guest.as_secs_f64() * 1000.0 / n,
            avg(self.build),
            avg(self.draw),
            avg(self.present),
            self.worst_total.as_secs_f64() * 1000.0,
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
            build: Duration::from_millis(1),
            draw: Duration::from_millis(2),
            present: Duration::from_millis(3),
            scenes: 7,
            retained_skipped: false,
        };
        for _ in 0..WINDOW - 1 {
            assert!(timing.record(parts).is_none());
        }
        let line = timing.record(parts).expect("window fills");
        assert!(line.contains("guest 0.3ms"), "{line}");
        assert!(line.contains("build 1.0ms"), "{line}");
        assert!(line.contains("draw 2.0ms"), "{line}");
        assert!(line.contains("present 3.0ms"), "{line}");
        assert!(line.contains("7.0 scenes/present"), "{line}");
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
    }
}
