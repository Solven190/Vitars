//! The parallel loop's contract, proven with scripted threads whose
//! resumes rendezvous, block, flip, halt and get terminated while a
//! peer is mid-resume. Interleaving is not deterministic, so every
//! assertion is on an outcome that holds under any interleaving -
//! and the rendezvous tests fail by timeout, not by luck, if the
//! loop ever serializes resumes it claimed to overlap.

use super::*;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex as StdMutex};
use std::time::{Duration, Instant};

/// A scripted guest thread: each resume runs the next closure.
/// Exhausting the script finishes with a code no test expects, so a
/// resume that should never have happened shows in the verdict.
struct ParThread {
    thid: i32,
    priority: i32,
    script: VecDeque<Box<dyn FnMut() -> ThreadStep + Send>>,
    resumes: Arc<AtomicU64>,
    released: Arc<AtomicBool>,
    discarded: Arc<AtomicBool>,
    stopped: Arc<AtomicBool>,
}

impl ThreadHandle for ParThread {
    fn thid(&self) -> i32 {
        self.thid
    }
    fn priority(&self) -> i32 {
        self.priority
    }
    fn release(&mut self) {
        self.released.store(true, Ordering::SeqCst);
    }
    fn discard(&mut self) {
        self.discarded.store(true, Ordering::SeqCst);
    }
    fn stop_handle(&self) -> Option<StopHandle> {
        let stopped = self.stopped.clone();
        Some(Arc::new(move || stopped.store(true, Ordering::SeqCst)))
    }
    fn arm_retired(&mut self) -> Option<u64> {
        Some(self.resumes.load(Ordering::SeqCst) * 100)
    }
}

impl GuestThread for ParThread {
    fn resume(&mut self) -> ThreadStep {
        self.resumes.fetch_add(1, Ordering::SeqCst);
        match self.script.pop_front() {
            Some(mut step) => step(),
            None => ThreadStep::Finished(FiberEnd::Returned(99)),
        }
    }
}

fn par_thread(
    thid: i32,
    priority: i32,
    script: Vec<Box<dyn FnMut() -> ThreadStep + Send>>,
) -> (ParThread, Arc<AtomicU64>, Arc<AtomicBool>) {
    let resumes = Arc::new(AtomicU64::new(0));
    let released = Arc::new(AtomicBool::new(false));
    (
        ParThread {
            thid,
            priority,
            script: script.into(),
            resumes: resumes.clone(),
            released: released.clone(),
            discarded: Arc::new(AtomicBool::new(false)),
            stopped: Arc::new(AtomicBool::new(false)),
        },
        resumes,
        released,
    )
}

fn step(s: Stop) -> Box<dyn FnMut() -> ThreadStep + Send> {
    Box::new(move || ThreadStep::Suspended(s))
}

fn finish(code: u32) -> Box<dyn FnMut() -> ThreadStep + Send> {
    Box::new(move || ThreadStep::Finished(FiberEnd::Returned(code)))
}

/// An n-way rendezvous with a timeout, so a serialized loop fails
/// the test instead of hanging it.
#[derive(Default)]
struct Rendezvous {
    arrived: StdMutex<usize>,
    bell: Condvar,
}

impl Rendezvous {
    fn arrive_and_wait(&self, parties: usize) -> bool {
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut arrived = self.arrived.lock().unwrap();
        *arrived += 1;
        self.bell.notify_all();
        while *arrived < parties {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return false;
            }
            let (guard, _) = self.bell.wait_timeout(arrived, left).unwrap();
            arrived = guard;
        }
        true
    }
}

fn rendezvous_step(
    gate: Arc<Rendezvous>,
    parties: usize,
) -> Box<dyn FnMut() -> ThreadStep + Send> {
    Box::new(move || {
        if gate.arrive_and_wait(parties) {
            ThreadStep::Suspended(Stop::Quantum)
        } else {
            ThreadStep::Finished(FiberEnd::Error("rendezvous timed out".into()))
        }
    })
}

fn wait_flag(flag: &AtomicBool) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !flag.load(Ordering::SeqCst) {
        assert!(Instant::now() < deadline, "flag never set");
        std::thread::sleep(Duration::from_millis(1));
    }
}

fn wait_flag_step(flag: Arc<AtomicBool>) -> Box<dyn FnMut() -> ThreadStep + Send> {
    Box::new(move || {
        wait_flag(&flag);
        ThreadStep::Suspended(Stop::Quantum)
    })
}

/// Wait for the coordinator to reach a known point (a fold or a
/// drain, via [`ParHost::signal`]) before returning `then`, so a
/// test can pin which step the coordinator collects first instead
/// of racing two completions against each other.
fn wait_flag_then(
    flag: Arc<AtomicBool>,
    then: ThreadStep,
) -> Box<dyn FnMut() -> ThreadStep + Send> {
    let mut then = Some(then);
    Box::new(move || {
        wait_flag(&flag);
        then.take().expect("scripted step runs once")
    })
}

/// Prepared threads for `spawn`, in order; the reentry is ignored.
struct ParEngine {
    prepared: VecDeque<ParThread>,
    mirror: Option<u32>,
}

impl GuestEngine for ParEngine {
    type Thread = ParThread;
    fn spawn(&mut self, _reentry: &Reentry) -> Result<ParThread, ()> {
        self.prepared.pop_front().ok_or(())
    }
    fn write_mem(&mut self, _addr: u32, _bytes: &[u8]) {}
    fn read_mem(&self, _addr: u32, _out: &mut [u8]) -> bool {
        false
    }
    fn mirror_base(&self) -> Option<u32> {
        self.mirror
    }
}

#[derive(Default)]
struct ParHost {
    /// One wake batch per drain, in order.
    wakes: VecDeque<Vec<i32>>,
    terminations: Vec<i32>,
    spawns: Vec<Reentry>,
    frames_seen: Vec<u64>,
    /// Set when the coordinator drains or folds a flip, so a peer
    /// script can wait until its step will be collected past that
    /// point (see [`wait_flag_then`]).
    signal: Option<Arc<AtomicBool>>,
    /// Live priorities by thid, as the host's records hold
    /// them after a guest priority change.
    priorities: std::collections::HashMap<i32, i32>,
    affinities: std::collections::HashMap<i32, i32>,
    /// CPU id each thread was last picked on, shared so a
    /// scripted resume can read its own assignment.
    cpus: Arc<StdMutex<std::collections::HashMap<i32, u32>>>,
}

impl ImportDispatch for ParHost {
    fn dispatch(
        &mut self,
        _index: u32,
        _regs: &mut [u32; crate::REG_COUNT],
        _vfp: &mut [u32; crate::VFP_ARG_COUNT],
        _mem: &mut dyn crate::host_calls::GuestMemory,
        _base: u32,
    ) -> crate::SvcOutcome {
        crate::SvcOutcome::Continue
    }
    fn thread_priority(&self, thid: i32) -> Option<i32> {
        self.priorities.get(&thid).copied()
    }
    fn thread_affinity(&self, thid: i32) -> Option<i32> {
        self.affinities.get(&thid).copied()
    }
    fn note_thread_cpu(&mut self, thid: i32, cpu_id: u32) {
        self.cpus.lock().unwrap().insert(thid, cpu_id);
    }
    fn take_wakes(&mut self) -> Vec<i32> {
        if let Some(signal) = &self.signal {
            signal.store(true, Ordering::SeqCst);
        }
        self.wakes.pop_front().unwrap_or_default()
    }
    fn take_terminations(&mut self) -> Vec<i32> {
        std::mem::take(&mut self.terminations)
    }
    fn take_spawns(&mut self) -> Vec<Reentry> {
        std::mem::take(&mut self.spawns)
    }
    fn on_frame_boundary(&mut self, frame: u64) {
        if let Some(signal) = &self.signal {
            signal.store(true, Ordering::SeqCst);
        }
        self.frames_seen.push(frame);
    }
}

fn scheduler(
    main: ParThread,
    extra: Vec<ParThread>,
    prepared: Vec<ParThread>,
    host: ParHost,
) -> (Scheduler<ParEngine, ParHost>, Arc<Mutex<ParHost>>) {
    let host = Arc::new(Mutex::new(host));
    let engine = ParEngine {
        prepared: prepared.into(),
        mirror: None,
    };
    let mut sched = Scheduler::new(engine, host.clone(), main);
    for thread in extra {
        sched.core.live.push(sched.core.threads.len());
        sched
            .core
            .threads
            .push(Slot::new(thread, ThreadState::Runnable));
    }
    (sched, host)
}

#[test]
fn two_resumes_overlap_and_both_finish() {
    let gate = Arc::new(Rendezvous::default());
    let (main, _, _) = par_thread(
        0x40,
        0x40,
        vec![rendezvous_step(gate.clone(), 2), finish(7)],
    );
    let (worker, _, _) = par_thread(0x41, 0x40, vec![rendezvous_step(gate, 2), finish(0)]);
    let (mut sched, _host) = scheduler(main, vec![worker], Vec::new(), ParHost::default());
    assert_eq!(
        sched.run_frames_parallel(u64::MAX, MAX_ROUNDS, 2, || false),
        RunReport::Finished(7)
    );
    assert_eq!(sched.thread_census(), (0, 2));
}

#[test]
fn block_wake_spawn_and_flip_fold_while_a_peer_runs() {
    // Main blocks, flips, finishes. The host wakes it and spawns a
    // second worker at the first drain; the first worker burns
    // quanta throughout. One frame is requested first: the loop must
    // stop at the flip, collect the peer, and resume cleanly after.
    let (main, _, _) = par_thread(
        0x40,
        0x40,
        vec![step(Stop::Blocked), step(Stop::Flip), finish(7)],
    );
    let (worker, _, _) = par_thread(
        0x41,
        0x60,
        vec![
            step(Stop::Quantum),
            step(Stop::Quantum),
            step(Stop::Quantum),
            finish(0),
        ],
    );
    let (spawned, spawned_resumes, _) = par_thread(0x42, 0x60, vec![finish(0)]);
    let host = ParHost {
        // Wake main from its block at the first drain, and from
        // the flip park at a later one (the real host's timed
        // vblank waiter delivers the second).
        wakes: vec![vec![0x40], vec![0x40]].into(),
        spawns: vec![Reentry {
            entry: 0x1000,
            arg_len: 0,
            arg_ptr: 0,
            r2: 0,
            r3: 0,
            stack_top: 0x8000,
            thid: 0x42,
            priority: 0x60,
        }],
        ..ParHost::default()
    };
    let (mut sched, host) = scheduler(main, vec![worker], vec![spawned], host);
    assert_eq!(
        sched.run_frames_parallel(1, MAX_ROUNDS, 3, || false),
        RunReport::FramesReached(1)
    );
    assert_eq!(host.lock().unwrap().frames_seen, vec![1]);
    assert_eq!(
        sched.run_frames_parallel(u64::MAX, MAX_ROUNDS, 3, || false),
        RunReport::Finished(7)
    );
    assert_eq!(spawned_resumes.load(Ordering::SeqCst), 1);
    assert_eq!(sched.thread_census(), (0, 3));
}

#[test]
fn a_process_halt_collects_the_peer_in_flight() {
    let flag = Arc::new(AtomicBool::new(false));
    let set = flag.clone();
    let (main, _, _) = par_thread(
        0x40,
        0x40,
        vec![Box::new(move || {
            set.store(true, Ordering::SeqCst);
            ThreadStep::Finished(FiberEnd::ProcessHalt(9))
        })],
    );
    let (worker, _, worker_released) =
        par_thread(0x41, 0x40, vec![wait_flag_step(flag), finish(0)]);
    let (mut sched, _host) = scheduler(main, vec![worker], Vec::new(), ParHost::default());
    assert_eq!(
        sched.run_frames_parallel(u64::MAX, MAX_ROUNDS, 2, || false),
        RunReport::Finished(9)
    );
    assert_eq!(sched.thread_census(), (0, 2), "no slot left live or running");
    assert!(
        worker_released.load(Ordering::SeqCst),
        "the collected peer's engine state is released"
    );
}

#[test]
fn a_termination_asked_mid_resume_applies_when_the_step_returns() {
    let flag = Arc::new(AtomicBool::new(false));
    let set = flag.clone();
    let (main, _, _) = par_thread(
        0x40,
        0x40,
        vec![
            Box::new(move || {
                set.store(true, Ordering::SeqCst);
                ThreadStep::Suspended(Stop::Quantum)
            }),
            finish(3),
        ],
    );
    // The worker is mid-resume (waiting on the flag) when the drain
    // after main's quantum asks to terminate it. It must not be
    // resumed again after its step returns.
    let (worker, worker_resumes, worker_released) =
        par_thread(0x41, 0x40, vec![wait_flag_step(flag), finish(99)]);
    let host = ParHost {
        terminations: vec![0x41],
        ..ParHost::default()
    };
    let (mut sched, _host) = scheduler(main, vec![worker], Vec::new(), host);
    assert_eq!(
        sched.run_frames_parallel(u64::MAX, MAX_ROUNDS, 2, || false),
        RunReport::Finished(3)
    );
    assert_eq!(worker_resumes.load(Ordering::SeqCst), 1);
    assert!(worker_released.load(Ordering::SeqCst));
    assert_eq!(sched.thread_census(), (0, 2));
}

#[test]
fn only_the_top_cores_priorities_run_at_once() {
    // Two workers, three runnable threads: main and mid rendezvous
    // first. The low thread may take a worker a higher thread freed
    // (that is what a free core does), but it may never START before
    // both higher threads have - its resume asserts exactly that,
    // and neither higher thread can complete its rendezvous resume
    // before the other has started.
    let gate = Arc::new(Rendezvous::default());
    let (main, _, _) = par_thread(
        0x40,
        0x40,
        vec![rendezvous_step(gate.clone(), 2), finish(5)],
    );
    let (mid, _, _) = par_thread(0x41, 0x50, vec![rendezvous_step(gate.clone(), 2), finish(0)]);
    let (low, _, _) = par_thread(
        0x42,
        0x60,
        vec![Box::new(move || {
            assert_eq!(
                *gate.arrived.lock().unwrap(),
                2,
                "low priority started before a higher one"
            );
            ThreadStep::Finished(FiberEnd::Returned(0))
        })],
    );
    let (mut sched, _host) = scheduler(main, vec![mid, low], Vec::new(), ParHost::default());
    assert_eq!(
        sched.run_frames_parallel(u64::MAX, MAX_ROUNDS, 2, || false),
        RunReport::Finished(5)
    );
}

#[test]
fn the_round_budget_collects_everything_in_flight() {
    let spin = || -> Vec<Box<dyn FnMut() -> ThreadStep + Send>> {
        (0..100).map(|_| step(Stop::Quantum)).collect()
    };
    let (main, _, _) = par_thread(0x40, 0x40, spin());
    let (worker, _, _) = par_thread(0x41, 0x40, spin());
    let (mut sched, _host) = scheduler(main, vec![worker], Vec::new(), ParHost::default());
    assert_eq!(
        sched.run_frames_parallel(u64::MAX, 10, 2, || false),
        RunReport::RoundLimit
    );
    assert_eq!(sched.rounds_total(), 10);
    assert_eq!(sched.thread_census(), (2, 0), "both still live, none running");
    // The table the baton inherits is whole.
    assert_eq!(sched.run_frames(u64::MAX, 4), RunReport::RoundLimit);
}

#[test]
fn a_mirror_engine_falls_back_to_the_baton_whole() {
    let (main, _, _) = par_thread(0x40, 0x40, vec![finish(7)]);
    let (mut sched, _host) = scheduler(main, Vec::new(), Vec::new(), ParHost::default());
    sched.core.engine.mirror = Some(0x1000);
    assert_eq!(
        sched.run_frames_parallel(u64::MAX, MAX_ROUNDS, 3, || false),
        RunReport::Finished(7)
    );
    assert!(sched.pool.is_none(), "no worker stood up for the baton");
}

#[test]
fn a_trap_collected_past_a_flip_is_the_verdict() {
    // Main flips and the frame budget stops the run; the peer is
    // still mid-resume and traps before it is collected. That trap
    // happened, so it outranks the frame boundary - reporting
    // FramesReached would hand the caller a healthy frame over a
    // dead thread, and the trapped slot must retire, not stay
    // Running in the live list for the next call to resume.
    let signal = Arc::new(AtomicBool::new(false));
    let (main, _, _) = par_thread(0x40, 0x40, vec![step(Stop::Flip), finish(7)]);
    let (worker, _, worker_released) = par_thread(
        0x41,
        0x40,
        vec![wait_flag_then(
            signal.clone(),
            ThreadStep::Finished(FiberEnd::Error("peer trap".into())),
        )],
    );
    let host = ParHost {
        signal: Some(signal),
        ..ParHost::default()
    };
    let (mut sched, _host) = scheduler(main, vec![worker], Vec::new(), host);
    let report = sched.run_frames_parallel(1, MAX_ROUNDS, 2, || false);
    assert!(
        matches!(&report, RunReport::Error(m) if m.contains("peer trap")),
        "trap past the flip is the verdict, got {report:?}"
    );
    assert_eq!(sched.thread_census(), (1, 1), "trapped slot retired");
    assert!(worker_released.load(Ordering::SeqCst));
}

/// Main burns a quantum; the peer halts the process, but only
/// after the coordinator has folded main and drained - so the
/// halt is collected past whichever soft stop the caller armed
/// (the round budget, or an interrupt the drain itself trips).
fn halt_collected_past_a_soft_stop(
    max_rounds: u64,
    interrupt_on_drain: bool,
) -> (RunReport, (usize, usize)) {
    let signal = Arc::new(AtomicBool::new(false));
    let (main, _, _) = par_thread(0x40, 0x40, vec![step(Stop::Quantum), finish(3)]);
    let (worker, _, _) = par_thread(
        0x41,
        0x40,
        vec![wait_flag_then(
            signal.clone(),
            ThreadStep::Finished(FiberEnd::ProcessHalt(9)),
        )],
    );
    let host = ParHost {
        signal: Some(signal.clone()),
        ..ParHost::default()
    };
    let (mut sched, _host) = scheduler(main, vec![worker], Vec::new(), host);
    let interrupt = if interrupt_on_drain {
        signal
    } else {
        Arc::new(AtomicBool::new(false))
    };
    let report = sched.run_frames_parallel(u64::MAX, max_rounds, 2, move || {
        interrupt.load(Ordering::SeqCst)
    });
    (report, sched.thread_census())
}

#[test]
fn a_halt_collected_past_the_round_budget_is_the_verdict() {
    // Two dispatches spend the budget; the halt collected while
    // draining the in-flight resumes is the process ending, not
    // a round limit the caller would retry from.
    let (report, census) = halt_collected_past_a_soft_stop(2, false);
    assert_eq!(report, RunReport::Finished(9));
    assert_eq!(census, (0, 2));
}

#[test]
fn a_halt_collected_past_an_interrupt_is_the_verdict() {
    let (report, census) = halt_collected_past_a_soft_stop(MAX_ROUNDS, true);
    assert_eq!(report, RunReport::Finished(9));
    assert_eq!(census, (0, 2));
}

#[test]
fn a_trap_drops_its_deferred_termination() {
    // The drain after main's quantum asks to terminate the worker
    // mid-resume, so the termination defers; the worker then traps
    // on its own. The trap is the verdict, the slot retires, and
    // the deferred entry must not survive against a later thread
    // that reuses the id.
    let signal = Arc::new(AtomicBool::new(false));
    let (main, _, _) = par_thread(0x40, 0x40, vec![step(Stop::Quantum), finish(3)]);
    let (worker, _, worker_released) = par_thread(
        0x41,
        0x40,
        vec![wait_flag_then(
            signal.clone(),
            ThreadStep::Finished(FiberEnd::Error("deferred trap".into())),
        )],
    );
    let host = ParHost {
        terminations: vec![0x41],
        signal: Some(signal),
        ..ParHost::default()
    };
    let (mut sched, _host) = scheduler(main, vec![worker], Vec::new(), host);
    let report = sched.run_frames_parallel(u64::MAX, MAX_ROUNDS, 2, || false);
    assert!(
        matches!(&report, RunReport::Error(m) if m.contains("deferred trap")),
        "got {report:?}"
    );
    assert!(
        sched.core.deferred_terminations.is_empty(),
        "deferred termination cleared on the verdict exit"
    );
    assert_eq!(sched.thread_census(), (0, 2), "trapped slot retired");
    assert!(worker_released.load(Ordering::SeqCst));
}

#[test]
fn folding_past_a_process_halt_drops_the_deferred_termination() {
    // A peer halt already marked this slot finished and cleared
    // the live list; its collected step is discarded, and a
    // termination deferred against it goes with it.
    let (main, _, _) = par_thread(0x40, 0x40, vec![finish(9)]);
    let (worker, _, worker_released) = par_thread(0x41, 0x40, vec![step(Stop::Quantum)]);
    let (mut sched, _host) = scheduler(main, vec![worker], Vec::new(), ParHost::default());
    sched.core.threads[1].state = ThreadState::Finished(9);
    sched.core.live.retain(|&i| i == 0);
    sched.core.deferred_terminations.push(0x41);
    assert_eq!(
        sched.core.fold_step(1, ThreadStep::Suspended(Stop::Quantum), u64::MAX),
        None
    );
    assert!(sched.core.deferred_terminations.is_empty());
    assert!(worker_released.load(Ordering::SeqCst));
}

#[test]
fn a_cooled_high_priority_thread_still_takes_a_worker_first() {
    // The baton's spin cooldown steps a cooled thread aside for
    // every peer; in parallel mode the workers are the cores it
    // modelled, so a cooled high-priority thread keeps its worker
    // ahead of an uncooled low one. Two workers, three runnable:
    // low may only start after high and mid have.
    let gate = Arc::new(Rendezvous::default());
    let (main, _, _) = par_thread(
        0x40,
        0x40,
        vec![rendezvous_step(gate.clone(), 2), finish(5)],
    );
    let (mid, _, _) = par_thread(0x41, 0x50, vec![rendezvous_step(gate.clone(), 2), finish(0)]);
    let (low, _, _) = par_thread(
        0x42,
        0x60,
        vec![Box::new(move || {
            assert_eq!(
                *gate.arrived.lock().unwrap(),
                2,
                "uncooled low priority started over a cooled higher one"
            );
            ThreadStep::Finished(FiberEnd::Returned(0))
        })],
    );
    let (mut sched, _host) = scheduler(main, vec![mid, low], Vec::new(), ParHost::default());
    sched.core.threads[0].cooled = true;
    assert_eq!(
        sched.run_frames_parallel(u64::MAX, MAX_ROUNDS, 2, || false),
        RunReport::Finished(5)
    );
}

/// A priority changed after spawn orders the next pick: the
/// slot captured 0x40/0x80 at spawn, the guest then raised
/// the second thread above the first, and the pick must run
/// the raised thread first on both loops.
#[test]
fn a_live_priority_change_orders_the_next_pick() {
    let (main, _, _) = par_thread(0x40, 0x40, vec![finish(7)]);
    let (worker, _, _) = par_thread(0x41, 0x80, vec![finish(0)]);
    let mut host = ParHost::default();
    host.priorities.insert(0x41, 0x20);
    let (mut sched, _host) = scheduler(main, vec![worker], Vec::new(), host);
    assert_eq!(
        sched.core.pick_next(),
        Some(1),
        "the raised thread outranks the spawn-time capture"
    );
}

/// Affinity placement: two threads pinned to core 0 must not
/// run at once on two workers, and each thread is told the
/// CPU it was picked on. The unpinned third thread takes the
/// second worker beside the first pinned one.
#[test]
fn affinity_pins_threads_to_their_core_and_names_it() {
    let gate = Arc::new(Rendezvous::default());
    let cpus: Arc<StdMutex<std::collections::HashMap<i32, u32>>> = Arc::default();
    let seen: Arc<StdMutex<Vec<(i32, u32)>>> = Arc::default();
    let probe = |thid: i32| {
        let (gate, cpus, seen) = (gate.clone(), cpus.clone(), seen.clone());
        Box::new(move || {
            let cpu = cpus.lock().unwrap().get(&thid).copied().unwrap_or(0);
            seen.lock().unwrap().push((thid, cpu));
            if gate.arrive_and_wait(2) {
                ThreadStep::Suspended(Stop::Quantum)
            } else {
                ThreadStep::Finished(FiberEnd::Error("rendezvous timed out".into()))
            }
        }) as Box<dyn FnMut() -> ThreadStep + Send>
    };
    let (main, _, _) = par_thread(0x40, 0x40, vec![probe(0x40), finish(7)]);
    let (pinned, _, _) = par_thread(0x41, 0x40, vec![finish(0)]);
    let (free, _, _) = par_thread(0x42, 0x40, vec![probe(0x42), finish(0)]);
    let mut host = ParHost::default();
    host.affinities.insert(0x40, 0x0001_0000);
    host.affinities.insert(0x41, 0x0001_0000);
    host.cpus = cpus.clone();
    let (mut sched, _host) = scheduler(main, vec![pinned, free], Vec::new(), host);
    assert_eq!(
        sched.run_frames_parallel(u64::MAX, MAX_ROUNDS, 2, || false),
        RunReport::Finished(7)
    );
    let seen = seen.lock().unwrap().clone();
    assert_eq!(
        seen.len(),
        2,
        "the rendezvous pair is main and the unpinned thread: {seen:x?}"
    );
    assert!(seen.contains(&(0x40, 0x0001_0000)), "main on core 0: {seen:x?}");
    assert!(
        seen.contains(&(0x42, 0x0002_0000)),
        "unpinned thread on core 1: {seen:x?}"
    );
    assert_eq!(
        cpus.lock().unwrap().get(&0x41),
        Some(&0x0001_0000),
        "the pinned thread only ever ran on core 0"
    );
}

/// A resume that panics while holding the host lock: the
/// coordinator must recover the poisoned lock, fold the trap
/// as the verdict, and discard the panicked thread's backend
/// instead of releasing it for reuse.
#[test]
fn a_panicked_resume_recovers_the_host_lock_and_discards_its_backend() {
    let host = Arc::new(Mutex::new(ParHost::default()));
    let (main, _, main_released) = par_thread(0x40, 0x40, vec![finish(7)]);
    let host_in_panic = host.clone();
    let (worker, _, worker_released) = par_thread(
        0x41,
        0x40,
        vec![Box::new(move || {
            let _held = host_in_panic.lock().unwrap();
            panic!("host call panicked mid-resume");
        })],
    );
    let worker_discarded = worker.discarded.clone();
    let engine = ParEngine {
        prepared: VecDeque::new(),
        mirror: None,
    };
    let mut sched = Scheduler::new(engine, host.clone(), main);
    sched.core.live.push(1);
    sched
        .core
        .threads
        .push(Slot::new(worker, ThreadState::Runnable));
    let report = sched.run_frames_parallel(u64::MAX, MAX_ROUNDS, 2, || false);
    assert!(
        matches!(report, RunReport::Error(_)),
        "the panic is the verdict, not a coordinator panic: {report:?}"
    );
    assert!(
        worker_discarded.load(Ordering::SeqCst),
        "the panicked backend is discarded"
    );
    assert!(
        !worker_released.load(Ordering::SeqCst),
        "the panicked backend is not released for reuse"
    );
    let _ = main_released;
}

#[test]
fn a_flip_stops_a_peer_mid_resume_instead_of_waiting_out_its_quantum() {
    // Main flips at once; the peer's resume only ends when its stop
    // handle is called (or a deadline turns the wait into a trap, so
    // a loop that never stops it fails instead of hanging). The
    // frame collect must stop the peer, then a later run resumes
    // both threads to their finishes: a stopped resume is a quantum
    // suspend, not lost work.
    let (main, _, _) = par_thread(0x40, 0x40, vec![step(Stop::Flip), finish(7)]);
    let (mut worker, _, _) = par_thread(0x41, 0x40, Vec::new());
    let stopped = worker.stopped.clone();
    worker.script = vec![
        Box::new(move || {
            let deadline = Instant::now() + Duration::from_secs(5);
            while !stopped.load(Ordering::SeqCst) {
                if Instant::now() >= deadline {
                    return ThreadStep::Finished(FiberEnd::Error(
                        "peer was never stopped".into(),
                    ));
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            ThreadStep::Suspended(Stop::Quantum)
        }) as Box<dyn FnMut() -> ThreadStep + Send>,
        finish(0),
    ]
    .into();
    let host = ParHost {
        wakes: vec![vec![0x40]].into(),
        ..ParHost::default()
    };
    let (mut sched, _host) = scheduler(main, vec![worker], Vec::new(), host);
    assert_eq!(
        sched.run_frames_parallel(1, MAX_ROUNDS, 2, || false),
        RunReport::FramesReached(1),
        "the flip collected without waiting out the peer"
    );
    assert_eq!(
        sched.run_frames_parallel(u64::MAX, MAX_ROUNDS, 2, || false),
        RunReport::Finished(7),
        "the stopped peer and the flipping thread both resume"
    );
}

#[test]
fn a_termination_asked_mid_resume_stops_the_peer() {
    // The drain after main's quantum asks to terminate the peer
    // mid-resume, so the termination defers until its step returns.
    // The coordinator stops that resume instead of letting a thread
    // the guest already ended run out its quantum, and the deferred
    // termination then applies to the returned step.
    let (main, _, _) = par_thread(0x40, 0x40, vec![step(Stop::Quantum), finish(7)]);
    let (mut worker, _, worker_released) = par_thread(0x41, 0x40, Vec::new());
    let stopped = worker.stopped.clone();
    worker.script = vec![
        Box::new(move || {
            let deadline = Instant::now() + Duration::from_secs(5);
            while !stopped.load(Ordering::SeqCst) {
                if Instant::now() >= deadline {
                    return ThreadStep::Finished(FiberEnd::Error(
                        "terminated peer was never stopped".into(),
                    ));
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            ThreadStep::Suspended(Stop::Quantum)
        }) as Box<dyn FnMut() -> ThreadStep + Send>,
        finish(0),
    ]
    .into();
    let host = ParHost {
        terminations: vec![0x41],
        ..ParHost::default()
    };
    let (mut sched, _host) = scheduler(main, vec![worker], Vec::new(), host);
    assert_eq!(
        sched.run_frames_parallel(u64::MAX, MAX_ROUNDS, 2, || false),
        RunReport::Finished(7)
    );
    assert!(worker_released.load(Ordering::SeqCst), "peer terminated");
    assert_eq!(sched.thread_census(), (0, 2));
}
