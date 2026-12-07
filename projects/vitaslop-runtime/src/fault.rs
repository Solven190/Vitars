//! Fault records: what went wrong in a run, in one place, so the run log ends
//! with a summary instead of a silent exit.
//!
//! Every fault site records here: a guest trap (via the scheduler), a guest
//! abort (via the abort handler), and later graphics/system/kernel/host faults
//! from their handlers. The log is capped and best-effort: recording never
//! panics and never blocks, so logging can never break a run.

/// The start of the guest-abort message (`processmgr` builds it), used to tell
/// an abort that already recorded itself from any other fatal pass-through.
pub const ABORT_MESSAGE_PREFIX: &str = "sceKernelCallAbortHandler";

/// What kind of fault ended (or marked) a run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaultKind {
    Trap,
    GuestAbort,
    Graphics,
    System,
    Kernel,
    Host,
}

impl FaultKind {
    pub fn label(&self) -> &'static str {
        match self {
            FaultKind::Trap => "trap",
            FaultKind::GuestAbort => "guest abort",
            FaultKind::Graphics => "graphics",
            FaultKind::System => "system",
            FaultKind::Kernel => "kernel",
            FaultKind::Host => "host",
        }
    }
}

/// One recorded fault: its kind, the thread it hit, the frame it hit on, where
/// in the guest it hit, and what it was.
#[derive(Clone, Debug)]
pub struct Fault {
    pub kind: FaultKind,
    pub thread: u32,
    pub frame: Option<u64>,
    pub location: String,
    pub message: String,
}

impl Fault {
    pub fn line(&self) -> String {
        let frame = self
            .frame
            .map_or_else(|| "?".to_string(), |f| f.to_string());
        format!(
            "fault [{}] thread {:#x} frame {} at {}: {}",
            self.kind.label(),
            self.thread,
            frame,
            self.location,
            self.message
        )
    }
}

/// Trap detail the engine hands the scheduler with a finished thread: the
/// faulting block (when tracked), whether it is a recorded decode gap, and the
/// function it sits in. The scheduler supplies the thread and frame.
#[derive(Clone, Copy, Debug)]
pub struct TrapSlot {
    pub guest_block: Option<u32>,
    pub in_decode_gap: bool,
    pub function_start: Option<u32>,
}

/// How many faults the log keeps; older ones drop off the front.
pub const FAULT_LOG_CAP: usize = 32;

/// The run's fault log: every fault recorded so far, oldest first.
#[derive(Clone, Debug, Default)]
pub struct FaultLog {
    faults: Vec<Fault>,
}

impl FaultLog {
    pub fn new() -> Self {
        FaultLog { faults: Vec::new() }
    }

    /// Pushes (capped at 32, oldest dropped) AND emits tracing::error!(target: "vitaslop::fault", "{line}"). Never panics, never blocks.
    pub fn record(
        &mut self,
        kind: FaultKind,
        thread: u32,
        frame: Option<u64>,
        location: String,
        message: String,
    ) {
        let fault = Fault {
            kind,
            thread,
            frame,
            location,
            message,
        };
        let line = fault.line();
        self.push(fault);
        tracing::error!(target: "vitaslop::fault", "{line}");
    }

    /// Append another log's faults, oldest first, through the same cap.
    pub fn append(&mut self, other: &FaultLog) {
        for fault in &other.faults {
            self.push(fault.clone());
        }
    }

    pub fn is_empty(&self) -> bool {
        self.faults.is_empty()
    }

    // "fault summary: N fault(s) (trap 1, graphics 2)\n<line>\n<line>..." or "fault summary: no faults recorded" when empty.
    pub fn summary(&self) -> String {
        if self.faults.is_empty() {
            return String::from("fault summary: no faults recorded");
        }
        let mut counts = String::new();
        for kind in [
            FaultKind::Trap,
            FaultKind::GuestAbort,
            FaultKind::Graphics,
            FaultKind::System,
            FaultKind::Kernel,
            FaultKind::Host,
        ] {
            let n = self.faults.iter().filter(|f| f.kind == kind).count();
            if n > 0 {
                if !counts.is_empty() {
                    counts.push_str(", ");
                }
                counts.push_str(&format!("{} {n}", kind.label()));
            }
        }
        let mut out = format!("fault summary: {} fault(s) ({counts})", self.faults.len());
        for fault in &self.faults {
            out.push('\n');
            out.push_str(&fault.line());
        }
        out
    }

    fn push(&mut self, fault: Fault) {
        if self.faults.len() >= FAULT_LOG_CAP {
            self.faults.remove(0);
        }
        self.faults.push(fault);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn recorded(n: usize) -> FaultLog {
        let mut log = FaultLog::new();
        for i in 0..n {
            log.record(
                FaultKind::Trap,
                i as u32,
                Some(i as u64),
                format!("{:#010x}", 0x8100_0000 + 4 * i as u32),
                format!("fault {i}"),
            );
        }
        log
    }

    #[test]
    fn record_caps_at_32_oldest_dropped() {
        let log = recorded(FAULT_LOG_CAP + 1);
        let summary = log.summary();
        assert!(summary.starts_with("fault summary: 32 fault(s) (trap 32)"));
        assert!(summary.contains("at 0x81000004: fault 1"));
        assert!(summary.contains("at 0x81000080: fault 32"));
        assert!(!summary.contains("at 0x81000000: fault 0"));
    }

    #[test]
    fn summary_counts_per_kind() {
        let mut log = FaultLog::new();
        log.record(FaultKind::Trap, 0x40, Some(0), "0x81720e6d".into(), "trap".into());
        log.record(
            FaultKind::Trap,
            0x40,
            Some(1),
            "0x81720e71".into(),
            "trap".into(),
        );
        log.record(
            FaultKind::Graphics,
            0x41,
            Some(1),
            "0x81730000".into(),
            "draw".into(),
        );
        log.record(FaultKind::Host, 0x41, Some(1), "?".into(), "fatal".into());
        assert_eq!(
            log.summary().lines().next().unwrap(),
            "fault summary: 4 fault(s) (trap 2, graphics 1, host 1)"
        );
    }

    #[test]
    fn summary_format_with_zero_faults() {
        assert_eq!(
            FaultLog::new().summary(),
            "fault summary: no faults recorded"
        );
    }

    #[test]
    fn line_format_with_frame_none_renders_unknown() {
        let fault = Fault {
            kind: FaultKind::Trap,
            thread: 0x40,
            frame: None,
            location: "0x81720e6d".into(),
            message: "wasm trap".into(),
        };
        assert_eq!(
            fault.line(),
            "fault [trap] thread 0x40 frame ? at 0x81720e6d: wasm trap"
        );
    }
}
