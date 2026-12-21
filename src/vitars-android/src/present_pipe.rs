//! Depth-1 present pipeline: one present job runs on a persistent
//! worker while the guest builds the next frame, and the next
//! present head joins it before doing any guest-touching work.
//!
//! The pipe owns the present state (`S`, the `Gfx` plus the last
//! job's outcome) in exactly one place at a time: idle at the head,
//! or in flight on the worker. [`PresentPipe::head`] is the whole
//! ordering contract in one place - join the previous job, prepare
//! synchronously with the guest stopped (land the held writebacks,
//! fingerprint the next frame's writeback baselines), then enqueue
//! the job and return so the guest resumes while it builds, records,
//! submits and presents. Depth is one: a head never enqueues behind
//! a job it has not joined, so backpressure is the join itself.
//!
//! The job must not touch guest memory: everything it owes the
//! guest is stashed in the state it hands back and lands at the
//! next head, before that frame's baselines are taken.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Duration, Instant};

type Job = Box<dyn FnOnce() + Send>;

/// Present worker stack: scene building, software fallback rendering
/// and Vulkan recording all run here instead of the render thread.
const PRESENT_WORKER_STACK: usize = 16 * 1024 * 1024;

/// How long the joined job ran before it completed, and how long
/// the head then actually waited for it. Overlap is capped at the
/// job's completion, so idle time between completion and the next
/// head is never claimed as overlap. In steady state the first is
/// about a guest frame and the second about zero; a wait that
/// grows is the present no longer hiding behind the guest. A job
/// that ran inline (the worker died under it) overlaps nothing:
/// its whole run counts as wait, the serial time it was.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct JoinTiming {
    pub overlapped: Duration,
    pub wait: Duration,
}

/// One joined job: its state back, or why the state was lost to a
/// panic outside the job's own containment.
pub(crate) struct Joined<S> {
    pub state: Result<S, String>,
    pub timing: JoinTiming,
}

/// What the synchronous head preparation decided: enqueue the job
/// with this payload, or abort the pipeline for this frame and hand
/// the payload back for the synchronous path (a job error to fall
/// back from, a retained picture, a resize).
pub(crate) enum HeadStep<B, A> {
    Enqueue(B),
    Abort(A),
}

/// How one head ended.
pub(crate) enum HeadResult<S, A> {
    /// The job is in flight; the guest may resume.
    Enqueued,
    /// Preparation aborted: the state is back for the synchronous
    /// path, with the payload preparation handed over.
    Aborted { state: S, abort: A },
    /// No state to prepare with: the previous job panicked outside
    /// its containment and the state went with it. The caller
    /// rebuilds from the surface, as after a synchronous panic.
    Lost { why: String },
    /// No worker could spawn, so preparation never ran and
    /// nothing was enqueued or stashed: the state is back for the
    /// exact synchronous present, with the join that preceded it.
    /// A spawn failure must not silently become an inline job
    /// whose writebacks land a frame late while the counters
    /// claim overlap.
    NoWorker { state: S, join: Option<JoinTiming> },
}

struct InFlight<S> {
    receiver: Receiver<(Result<S, String>, Instant)>,
    enqueued_at: Instant,
    /// The job ran on the head's own thread because the worker
    /// died under the send: it overlapped nothing.
    inline: bool,
}

/// The depth-1 pipe. See the module note.
pub(crate) struct PresentPipe<S> {
    sender: Option<Sender<Job>>,
    spawn_failed: bool,
    idle: Option<S>,
    in_flight: Option<InFlight<S>>,
}

impl<S> Default for PresentPipe<S> {
    fn default() -> Self {
        PresentPipe {
            sender: None,
            spawn_failed: false,
            idle: None,
            in_flight: None,
        }
    }
}

impl<S: Send + 'static> PresentPipe<S> {
    pub fn new() -> Self {
        Self::default()
    }

    /// Take the idle state for the synchronous path. `None` while a
    /// job holds it: drain first.
    pub fn take_idle(&mut self) -> Option<S> {
        self.idle.take()
    }

    /// Park the state idle after a synchronous present.
    pub fn put_idle(&mut self, state: S) {
        debug_assert!(self.in_flight.is_none(), "idle and in flight at once");
        self.idle = Some(state);
    }

    /// Join the in-flight job, if any, and hand its state back.
    /// This is the depth-1 backpressure and the drain every
    /// synchronous path (resize, window, CPU, retained, shutdown,
    /// epoch) goes through.
    pub fn join(&mut self) -> Option<Joined<S>> {
        let flight = self.in_flight.take()?;
        let wait_started = Instant::now();
        let (state, completed_at) = match flight.receiver.recv() {
            Ok(done) => done,
            // The worker loop contains every job panic, so a dead
            // channel means the thread itself is gone.
            Err(_) => (
                Err("present worker thread is gone".to_string()),
                Instant::now(),
            ),
        };
        let ran = completed_at.saturating_duration_since(flight.enqueued_at);
        Some(Joined {
            state,
            timing: JoinTiming {
                overlapped: if flight.inline { Duration::ZERO } else { ran },
                wait: wait_started.elapsed() + if flight.inline { ran } else { Duration::ZERO },
            },
        })
    }

    /// One pipeline head: join the previous job, run `prepare`
    /// synchronously on the state (guest stopped: held writebacks
    /// land, baselines fingerprint), then enqueue `job` with the
    /// state and preparation's payload and return at once. The job
    /// hands the state back for the next head; it must not touch
    /// guest memory.
    pub fn head<B, A, P, J>(&mut self, prepare: P, job: J) -> HeadResult<S, A>
    where
        B: Send + 'static,
        P: FnOnce(&mut S, Option<JoinTiming>) -> HeadStep<B, A>,
        J: FnOnce(S, B) -> S + Send + 'static,
    {
        let (mut state, join) = match self.join() {
            Some(joined) => match joined.state {
                Ok(state) => (state, Some(joined.timing)),
                Err(why) => return HeadResult::Lost { why },
            },
            None => match self.idle.take() {
                Some(state) => (state, None),
                None => {
                    return HeadResult::Lost {
                        why: "present pipeline holds no state".to_string(),
                    };
                }
            },
        };
        // The worker must exist before preparation touches the
        // guest: without one the head aborts whole into the
        // synchronous present instead of preparing, enqueueing
        // inline and stashing writebacks a frame late.
        if self.worker().is_none() {
            return HeadResult::NoWorker { state, join };
        }
        match prepare(&mut state, join) {
            HeadStep::Enqueue(payload) => {
                self.submit(state, payload, job);
                HeadResult::Enqueued
            }
            HeadStep::Abort(abort) => HeadResult::Aborted { state, abort },
        }
    }

    fn submit<B, J>(&mut self, state: S, payload: B, job: J)
    where
        B: Send + 'static,
        J: FnOnce(S, B) -> S + Send + 'static,
    {
        let (result_sender, result_receiver) = channel::<(Result<S, String>, Instant)>();
        let work: Job = Box::new(move || {
            let result = catch_unwind(AssertUnwindSafe(|| job(state, payload)));
            let completed_at = Instant::now();
            let _ = result_sender.send((
                result.map_err(|payload| {
                payload
                    .downcast_ref::<&str>()
                    .map(|s| (*s).to_string())
                    .or_else(|| payload.downcast_ref::<String>().cloned())
                    .unwrap_or_else(|| "unknown panic".to_string())
                }),
                completed_at,
            ));
        });
        let enqueued_at = Instant::now();
        let mut inline = false;
        match self.worker() {
            Some(sender) => {
                if let Err(std::sync::mpsc::SendError(work)) = sender.send(work) {
                    // The worker died under the send, which its
                    // panic containment should make impossible:
                    // run inline rather than lose the frame, and
                    // count the run as serial wait at the join,
                    // never as overlap. The next head respawns or
                    // aborts synchronous.
                    self.sender = None;
                    inline = true;
                    tracing::warn!(
                        target: "vitars::android",
                        "present worker is gone; presenting inline"
                    );
                    work();
                }
            }
            // The head checked the worker before preparing, so
            // this is the same death racing the check.
            None => {
                inline = true;
                work();
            }
        }
        self.in_flight = Some(InFlight {
            receiver: result_receiver,
            enqueued_at,
            inline,
        });
    }

    /// The persistent present worker, spawned on first use. `None`
    /// when the spawn failed; the head then aborts synchronous.
    fn worker(&mut self) -> Option<&Sender<Job>> {
        if self.sender.is_none() && !self.spawn_failed {
            let (sender, receiver) = channel::<Job>();
            let spawned = std::thread::Builder::new()
                .name("vitars-present".to_string())
                .stack_size(PRESENT_WORKER_STACK)
                .spawn(move || {
                    while let Ok(job) = receiver.recv() {
                        job();
                    }
                });
            match spawned {
                Ok(_) => self.sender = Some(sender),
                Err(error) => {
                    self.spawn_failed = true;
                    tracing::warn!(
                        target: "vitars::android",
                        "present worker spawn failed ({error}); presenting inline"
                    );
                }
            }
        }
        self.sender.as_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    type Log = Arc<Mutex<Vec<&'static str>>>;

    fn note(log: &Log, entry: &'static str) {
        log.lock().unwrap().push(entry);
    }

    fn entries(log: &Log) -> Vec<&'static str> {
        log.lock().unwrap().clone()
    }

    /// The fake present state: a shared order log plus the last
    /// job's outcome, as the real `Returned` carries it.
    struct Fake {
        log: Log,
        outcome: Option<String>,
    }

    #[test]
    fn head_returns_while_the_job_is_blocked_and_orders_the_work() {
        let log: Log = Arc::default();
        let (started_sender, started_receiver) = channel::<()>();
        let (release_sender, release_receiver) = channel::<()>();
        let mut pipe = PresentPipe::new();
        pipe.put_idle(Fake {
            log: log.clone(),
            outcome: None,
        });
        // Head one on its own thread, so a synchronous submit shows
        // as the head not returning while the job is gated.
        let (head_sender, head_receiver) = channel::<PresentPipe<Fake>>();
        let job_log = log.clone();
        std::thread::spawn(move || {
            let result = pipe.head(
                |state, _join| {
                    note(&state.log, "finish");
                    note(&state.log, "baseline");
                    HeadStep::<(), ()>::Enqueue(())
                },
                move |mut state, ()| {
                    note(&job_log, "job-start");
                    let _ = started_sender.send(());
                    let _ = release_receiver.recv();
                    note(&job_log, "job-end");
                    state.outcome = None;
                    state
                },
            );
            assert!(matches!(result, HeadResult::Enqueued));
            let _ = head_sender.send(pipe);
        });
        started_receiver
            .recv_timeout(Duration::from_secs(10))
            .expect("job started");
        // The head must already be back: the guest resumes while
        // the job is still gated.
        let mut pipe = match head_receiver.recv_timeout(Duration::from_millis(500)) {
            Ok(pipe) => pipe,
            Err(_) => {
                let _ = release_sender.send(());
                panic!("head did not return while the job was blocked");
            }
        };
        assert!(pipe.take_idle().is_none(), "state is with the job");
        assert_eq!(entries(&log), ["finish", "baseline", "job-start"]);
        let _ = release_sender.send(());
        // Head two joins job one, then finishes and baselines
        // before job two starts: writebacks land at the same
        // guest time as the synchronous present, and the baseline
        // is taken before the guest resumes.
        let result = pipe.head(
            |state, join| {
                assert!(join.is_some(), "second head joined the first job");
                note(&state.log, "finish");
                note(&state.log, "baseline");
                HeadStep::<(), ()>::Enqueue(())
            },
            |state, ()| {
                note(&state.log, "job-start");
                state
            },
        );
        assert!(matches!(result, HeadResult::Enqueued));
        let joined = pipe.join().expect("job in flight");
        assert!(joined.state.is_ok());
        assert!(joined.timing.wait < Duration::from_secs(5));
        assert_eq!(
            entries(&log),
            [
                "finish",
                "baseline",
                "job-start",
                "job-end",
                "finish",
                "baseline",
                "job-start"
            ]
        );
        assert!(pipe.join().is_none());
        assert!(pipe.take_idle().is_none(), "join handed the state back");
    }

    #[test]
    fn a_job_error_surfaces_at_the_next_head_and_aborts_it() {
        let log: Log = Arc::default();
        let mut pipe = PresentPipe::new();
        pipe.put_idle(Fake {
            log: log.clone(),
            outcome: None,
        });
        let result = pipe.head(
            |_state, _join| HeadStep::<(), String>::Enqueue(()),
            |mut state, ()| {
                note(&state.log, "job");
                state.outcome = Some("chain failed".to_string());
                state
            },
        );
        assert!(matches!(result, HeadResult::Enqueued));
        // The error is preparation's to surface: aborting hands the
        // state back for the synchronous fallback, and no second
        // job is enqueued behind the failed one.
        let result = pipe.head(
            |state, _join| match state.outcome.take() {
                Some(why) => HeadStep::<(), String>::Abort(why),
                None => HeadStep::<(), String>::Enqueue(()),
            },
            |state, ()| {
                note(&state.log, "job-again");
                state
            },
        );
        match result {
            HeadResult::Aborted { abort, .. } => assert_eq!(abort, "chain failed"),
            _ => panic!("error did not abort the head"),
        }
        assert!(pipe.join().is_none());
        assert_eq!(entries(&log), ["job"]);
    }

    #[test]
    fn join_reports_a_panicked_job_losing_the_state() {
        let log: Log = Arc::default();
        let mut pipe = PresentPipe::new();
        pipe.put_idle(Fake {
            log: log.clone(),
            outcome: None,
        });
        let result = pipe.head(
            |_state, _join| HeadStep::<(), ()>::Enqueue(()),
            |_state, ()| -> Fake { panic!("job panic for the test") },
        );
        assert!(matches!(result, HeadResult::Enqueued));
        let joined = pipe.join().expect("job in flight");
        assert_eq!(joined.state.err().as_deref(), Some("job panic for the test"));
        assert!(pipe.take_idle().is_none());
        // A head with no state is lost, not a hang.
        let result: HeadResult<Fake, ()> = pipe.head(
            |_state, _join| HeadStep::<(), ()>::Enqueue(()),
            |state, ()| state,
        );
        assert!(matches!(result, HeadResult::Lost { .. }));
    }
    #[test]
    fn a_spawn_failure_aborts_before_preparation() {
        let log: Log = Arc::default();
        let mut pipe = PresentPipe::new();
        pipe.spawn_failed = true;
        pipe.put_idle(Fake {
            log: log.clone(),
            outcome: None,
        });
        // Preparation must not run: no finish, no baselines, no
        // enqueue counted, nothing stashed a frame late. The
        // caller presents synchronously with the state back.
        let result = pipe.head(
            |state, _join| {
                note(&state.log, "prepare");
                HeadStep::<(), ()>::Enqueue(())
            },
            |state, ()| {
                note(&state.log, "job");
                state
            },
        );
        match result {
            HeadResult::NoWorker { join, .. } => assert!(join.is_none()),
            _ => panic!("spawn failure did not abort the head"),
        }
        assert!(entries(&log).is_empty());
        assert!(pipe.join().is_none());
    }

    #[test]
    fn overlap_is_capped_at_completion_and_inline_counts_as_wait() {
        let log: Log = Arc::default();
        let mut pipe = PresentPipe::new();
        pipe.put_idle(Fake {
            log: log.clone(),
            outcome: None,
        });
        let result = pipe.head(
            |_state, _join| HeadStep::<(), ()>::Enqueue(()),
            |state, ()| state,
        );
        assert!(matches!(result, HeadResult::Enqueued));
        // The job completed long before this join: the idle gap
        // is not overlap.
        std::thread::sleep(Duration::from_millis(120));
        let joined = pipe.join().expect("job in flight");
        assert!(joined.state.is_ok());
        assert!(
            joined.timing.overlapped < Duration::from_millis(60),
            "overlapped {:?} claimed the idle gap",
            joined.timing.overlapped
        );
        assert!(joined.timing.wait < Duration::from_millis(60));
        // A worker dead under the send runs the job inline: the
        // run is serial wait, never overlap.
        let (sender, receiver) = channel::<Job>();
        drop(receiver);
        pipe.sender = Some(sender);
        pipe.put_idle(Fake {
            log: log.clone(),
            outcome: None,
        });
        let result = pipe.head(
            |_state, _join| HeadStep::<(), ()>::Enqueue(()),
            |state, ()| {
                std::thread::sleep(Duration::from_millis(30));
                state
            },
        );
        assert!(matches!(result, HeadResult::Enqueued));
        let joined = pipe.join().expect("inline job in flight");
        assert!(joined.state.is_ok());
        assert_eq!(joined.timing.overlapped, Duration::ZERO);
        assert!(
            joined.timing.wait >= Duration::from_millis(30),
            "inline run not counted as wait: {:?}",
            joined.timing.wait
        );
    }
}
