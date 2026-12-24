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
    stop_calls: Arc<AtomicU64>,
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
        let stop_calls = self.stop_calls.clone();
        Some(Arc::new(move || {
            stop_calls.fetch_add(1, Ordering::SeqCst);
            stopped.store(true, Ordering::SeqCst);
        }))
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
            stop_calls: Arc::new(AtomicU64::new(0)),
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
    assert!(wait_flag_within(flag, Duration::from_secs(10)), "flag never set");
}

/// Like [`wait_flag`], but the caller decides what a timeout
/// means: a producer that queued scheduler work mid-resume turns
/// it into its trap verdict, so a coordinator that only drains
/// on completions fails the test instead of hanging it.
fn wait_flag_within(flag: &AtomicBool, within: Duration) -> bool {
    let deadline = Instant::now() + within;
    while !flag.load(Ordering::SeqCst) {
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    true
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
    /// Set when a coordinator drain actually takes queued work,
    /// or folds a flip, so a peer script can wait until its step
    /// will be collected past that point (see [`wait_flag_then`]).
    /// An empty drain - the loop-entry one included - sets
    /// nothing: no work was asked for yet.
    signal: Option<Arc<AtomicBool>>,
    /// Live priorities by thid, as the host's records hold
    /// them after a guest priority change.
    priorities: std::collections::HashMap<i32, i32>,
    affinities: std::collections::HashMap<i32, i32>,
    /// Bumped by a simulated guest priority/affinity change, as
    /// the real host bumps its generation inside those calls.
    sched_gen: Arc<AtomicU64>,
    /// `thread_sched` probes the pick refresh paid.
    sched_probes: Arc<AtomicU64>,
    /// Coordinator host calls in order, for the fold-order pin.
    host_calls: Arc<StdMutex<Vec<&'static str>>>,
    /// CPU id each thread was last picked on, shared so a
    /// scripted resume can read its own assignment.
    cpus: Arc<StdMutex<std::collections::HashMap<i32, u32>>>,
    /// The coordinator's work notifier while the parallel loop
    /// is live, as the real host holds it.
    notifier: Option<WorkNotifier>,
}

impl ParHost {
    /// Queue a wake the way a dispatch does, then notify the
    /// coordinator as the real host does at dispatch end.
    fn queue_wake(&mut self, thid: i32) {
        self.wakes.push_back(vec![thid]);
        self.notify_work();
    }

    /// Queue a spawn the way a dispatch does; see [`Self::queue_wake`].
    fn queue_spawn(&mut self, reentry: Reentry) {
        self.spawns.push(reentry);
        self.notify_work();
    }

    /// Queue a termination the way a dispatch does; see
    /// [`Self::queue_wake`].
    fn queue_termination(&mut self, thid: i32) {
        self.terminations.push(thid);
        self.notify_work();
    }

    fn notify_work(&self) {
        if let Some(notifier) = &self.notifier
            && self.scheduler_work_pending()
        {
            notifier.notify();
        }
    }

    fn signal_drain(&self) {
        if let Some(signal) = &self.signal {
            signal.store(true, Ordering::SeqCst);
        }
    }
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
    fn thread_sched(&self, thid: i32) -> (Option<i32>, Option<i32>) {
        self.sched_probes.fetch_add(1, Ordering::SeqCst);
        (
            self.priorities.get(&thid).copied(),
            self.affinities.get(&thid).copied(),
        )
    }
    fn thread_sched_generation(&self) -> Option<Arc<AtomicU64>> {
        Some(self.sched_gen.clone())
    }
    fn on_guest_work(&mut self, _divisor: usize, _fuel: u64, _retired: Option<u64>) {
        self.host_calls.lock().unwrap().push("guest_work");
    }
    fn thread_wait_bucket(&self, _thid: i32) -> usize {
        self.host_calls.lock().unwrap().push("wait_bucket");
        census::BLOCK_OTHER
    }
    fn note_thread_cpu(&mut self, thid: i32, cpu_id: u32) {
        self.cpus.lock().unwrap().insert(thid, cpu_id);
    }
    fn take_wakes(&mut self) -> Vec<i32> {
        let wakes = self.wakes.pop_front().unwrap_or_default();
        if !wakes.is_empty() {
            self.signal_drain();
        }
        wakes
    }
    fn take_terminations(&mut self) -> Vec<i32> {
        let terminations = std::mem::take(&mut self.terminations);
        if !terminations.is_empty() {
            self.signal_drain();
        }
        terminations
    }
    fn take_spawns(&mut self) -> Vec<Reentry> {
        let spawns = std::mem::take(&mut self.spawns);
        if !spawns.is_empty() {
            self.signal_drain();
        }
        spawns
    }
    fn scheduler_work_pending(&self) -> bool {
        self.wakes.iter().any(|batch| !batch.is_empty())
            || !self.spawns.is_empty()
            || !self.terminations.is_empty()
    }
    fn set_work_notifier(&mut self, notifier: Option<WorkNotifier>) {
        self.notifier = notifier;
    }
    fn on_frame_boundary(&mut self, frame: u64) {
        self.host_calls.lock().unwrap().push("frame_boundary");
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
        // Seed as the drain seeds a spawn, from the host record.
        let (priority, affinity) = host.lock().unwrap().thread_sched(thread.thid);
        let mut slot = Slot::new(thread, ThreadState::Runnable);
        if let Some(priority) = priority {
            slot.priority = priority;
        }
        if let Some(affinity) = affinity {
            slot.affinity = affinity;
        }
        sched.core.threads.push(slot);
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
    // Main blocks, flips, finishes. Work queued before the loop -
    // a wake for main and a second worker's spawn - applies at the
    // entry drain; the first worker burns quanta throughout. One
    // frame is requested first: the loop must stop at the flip,
    // collect the peer, and resume cleanly after.
    let host = Arc::new(Mutex::new(ParHost {
        // The entry drain banks this wake as a token main's block
        // consumes.
        wakes: vec![vec![0x40]].into(),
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
    }));
    let main_host = host.clone();
    let (main, _, _) = par_thread(
        0x40,
        0x40,
        vec![
            step(Stop::Blocked),
            // Queue the flip park's wake before flipping: it banks
            // as a token the park consumes, in any interleaving.
            Box::new(move || {
                main_host.lock().unwrap().queue_wake(0x40);
                ThreadStep::Suspended(Stop::Flip)
            }),
            finish(7),
        ],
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
    let engine = ParEngine {
        prepared: vec![spawned].into(),
        mirror: None,
    };
    let mut sched = Scheduler::new(engine, host.clone(), main);
    sched.core.live.push(1);
    sched
        .core
        .threads
        .push(Slot::new(worker, ThreadState::Runnable));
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
    let host = Arc::new(Mutex::new(ParHost::default()));
    let flag = Arc::new(AtomicBool::new(false));
    let set = flag.clone();
    let main_host = host.clone();
    let (main, _, _) = par_thread(
        0x40,
        0x40,
        vec![
            Box::new(move || {
                main_host.lock().unwrap().queue_termination(0x41);
                set.store(true, Ordering::SeqCst);
                ThreadStep::Suspended(Stop::Quantum)
            }),
            finish(3),
        ],
    );
    // The worker is mid-resume (waiting on the flag) when main's
    // dispatch asks to terminate it. It must not be resumed again
    // after its step returns.
    let (worker, worker_resumes, worker_released) =
        par_thread(0x41, 0x40, vec![wait_flag_step(flag), finish(99)]);
    let engine = ParEngine {
        prepared: VecDeque::new(),
        mirror: None,
    };
    let mut sched = Scheduler::new(engine, host, main);
    sched.core.live.push(1);
    sched
        .core
        .threads
        .push(Slot::new(worker, ThreadState::Runnable));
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

/// Main queues a wake and burns a quantum; the peer halts the
/// process, but only after a coordinator drain has taken that
/// wake - so the halt is collected past whichever soft stop the
/// caller armed (the round budget, or an interrupt the drain
/// itself trips).
fn halt_collected_past_a_soft_stop(
    max_rounds: u64,
    interrupt_on_drain: bool,
) -> (RunReport, (usize, usize)) {
    let signal = Arc::new(AtomicBool::new(false));
    let host = Arc::new(Mutex::new(ParHost {
        signal: Some(signal.clone()),
        ..ParHost::default()
    }));
    let main_host = host.clone();
    let (main, _, _) = par_thread(
        0x40,
        0x40,
        vec![
            Box::new(move || {
                main_host.lock().unwrap().queue_wake(0x41);
                ThreadStep::Suspended(Stop::Quantum)
            }),
            finish(3),
        ],
    );
    let (worker, _, _) = par_thread(
        0x41,
        0x40,
        vec![wait_flag_then(
            signal.clone(),
            ThreadStep::Finished(FiberEnd::ProcessHalt(9)),
        )],
    );
    let engine = ParEngine {
        prepared: VecDeque::new(),
        mirror: None,
    };
    let mut sched = Scheduler::new(engine, host, main);
    sched.core.live.push(1);
    sched
        .core
        .threads
        .push(Slot::new(worker, ThreadState::Runnable));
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
    // Main's dispatch asks to terminate the worker mid-resume, so
    // the termination defers; the worker then traps on its own.
    // The trap is the verdict, the slot retires, and the deferred
    // entry must not survive against a later thread that reuses
    // the id.
    let signal = Arc::new(AtomicBool::new(false));
    let host = Arc::new(Mutex::new(ParHost {
        signal: Some(signal.clone()),
        ..ParHost::default()
    }));
    let main_host = host.clone();
    let (main, _, _) = par_thread(
        0x40,
        0x40,
        vec![
            Box::new(move || {
                main_host.lock().unwrap().queue_termination(0x41);
                ThreadStep::Suspended(Stop::Quantum)
            }),
            finish(3),
        ],
    );
    let (worker, _, worker_released) = par_thread(
        0x41,
        0x40,
        vec![wait_flag_then(
            signal,
            ThreadStep::Finished(FiberEnd::Error("deferred trap".into())),
        )],
    );
    let engine = ParEngine {
        prepared: VecDeque::new(),
        mirror: None,
    };
    let mut sched = Scheduler::new(engine, host, main);
    sched.core.live.push(1);
    sched
        .core
        .threads
        .push(Slot::new(worker, ThreadState::Runnable));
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
    // Main's dispatch asks to terminate the peer mid-resume, so
    // the termination defers until its step returns. The
    // coordinator stops that resume instead of letting a thread
    // the guest already ended run out its quantum, and the deferred
    // termination then applies to the returned step.
    let host = Arc::new(Mutex::new(ParHost::default()));
    let main_host = host.clone();
    let (main, _, _) = par_thread(
        0x40,
        0x40,
        vec![
            Box::new(move || {
                main_host.lock().unwrap().queue_termination(0x41);
                ThreadStep::Suspended(Stop::Quantum)
            }),
            finish(7),
        ],
    );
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
    let engine = ParEngine {
        prepared: VecDeque::new(),
        mirror: None,
    };
    let mut sched = Scheduler::new(engine, host, main);
    sched.core.live.push(1);
    sched
        .core
        .threads
        .push(Slot::new(worker, ThreadState::Runnable));
    assert_eq!(
        sched.run_frames_parallel(u64::MAX, MAX_ROUNDS, 2, || false),
        RunReport::Finished(7)
    );
    assert!(worker_released.load(Ordering::SeqCst), "peer terminated");
    assert_eq!(sched.thread_census(), (0, 2));
}

/// A wake queued by a dispatch mid-resume starts the consumer on
/// the idle core while the producer is still in its resume: the
/// producer queues the wake, then waits for the consumer to have
/// run before it returns. A coordinator that only drains on
/// completions cannot start the consumer until the producer
/// returns, so the producer's wait times out into its trap
/// verdict and this fails instead of hanging.
#[test]
fn a_wake_queued_mid_resume_starts_the_consumer_on_the_idle_core() {
    let host = Arc::new(Mutex::new(ParHost::default()));
    let consumer_ran = Arc::new(AtomicBool::new(false));
    let producer_host = host.clone();
    let producer_wait = consumer_ran.clone();
    let (main, _, _) = par_thread(
        0x40,
        0x40,
        vec![Box::new(move || {
            producer_host.lock().unwrap().queue_wake(0x41);
            if wait_flag_within(&producer_wait, Duration::from_secs(5)) {
                ThreadStep::Finished(FiberEnd::Returned(7))
            } else {
                ThreadStep::Finished(FiberEnd::Error(
                    "consumer never started beside the producer".into(),
                ))
            }
        })],
    );
    let consumer_set = consumer_ran.clone();
    let (consumer, consumer_resumes, _) = par_thread(
        0x41,
        0x40,
        vec![Box::new(move || {
            consumer_set.store(true, Ordering::SeqCst);
            ThreadStep::Finished(FiberEnd::Returned(0))
        })],
    );
    let engine = ParEngine {
        prepared: VecDeque::new(),
        mirror: None,
    };
    let mut sched = Scheduler::new(engine, host, main);
    sched.core.live.push(1);
    sched
        .core
        .threads
        .push(Slot::new(consumer, ThreadState::Blocked));
    assert_eq!(
        sched.run_frames_parallel(u64::MAX, MAX_ROUNDS, 2, || false),
        RunReport::Finished(7),
        "the consumer ran while the producer was still in its resume"
    );
    assert_eq!(consumer_resumes.load(Ordering::SeqCst), 1);
    assert_eq!(sched.thread_census(), (0, 2));
}

/// The spawn half of the same shape: a thread created by a
/// dispatch mid-resume starts on the idle core before the
/// creator's resume ends.
#[test]
fn a_spawn_queued_mid_resume_starts_on_the_idle_core() {
    let host = Arc::new(Mutex::new(ParHost::default()));
    let spawned_ran = Arc::new(AtomicBool::new(false));
    let producer_host = host.clone();
    let producer_wait = spawned_ran.clone();
    let (main, _, _) = par_thread(
        0x40,
        0x40,
        vec![Box::new(move || {
            producer_host.lock().unwrap().queue_spawn(Reentry {
                entry: 0x1000,
                arg_len: 0,
                arg_ptr: 0,
                r2: 0,
                r3: 0,
                stack_top: 0x8000,
                thid: 0x41,
                priority: 0x40,
            });
            if wait_flag_within(&producer_wait, Duration::from_secs(5)) {
                ThreadStep::Finished(FiberEnd::Returned(7))
            } else {
                ThreadStep::Finished(FiberEnd::Error(
                    "spawned thread never started beside its creator".into(),
                ))
            }
        })],
    );
    let spawned_set = spawned_ran.clone();
    let (spawned, spawned_resumes, _) = par_thread(
        0x41,
        0x40,
        vec![Box::new(move || {
            spawned_set.store(true, Ordering::SeqCst);
            ThreadStep::Finished(FiberEnd::Returned(0))
        })],
    );
    let engine = ParEngine {
        prepared: vec![spawned].into(),
        mirror: None,
    };
    let mut sched = Scheduler::new(engine, host, main);
    assert_eq!(
        sched.run_frames_parallel(u64::MAX, MAX_ROUNDS, 2, || false),
        RunReport::Finished(7),
        "the spawned thread ran while its creator was still in its resume"
    );
    assert_eq!(spawned_resumes.load(Ordering::SeqCst), 1);
    assert_eq!(sched.thread_census(), (0, 2));
}

/// A termination queued mid-resume drains beside the producer,
/// defers against the peer's live resume, and stops that resume
/// through the same stopper a fold's drain uses: the producer
/// waits for the peer's stopped step to return before it ends,
/// which a completions-only coordinator cannot arrange.
#[test]
fn a_termination_queued_mid_resume_stops_the_peer() {
    let host = Arc::new(Mutex::new(ParHost::default()));
    let peer_returned = Arc::new(AtomicBool::new(false));
    let producer_host = host.clone();
    let producer_wait = peer_returned.clone();
    let (main, _, _) = par_thread(
        0x40,
        0x40,
        vec![Box::new(move || {
            producer_host.lock().unwrap().queue_termination(0x41);
            if wait_flag_within(&producer_wait, Duration::from_secs(5)) {
                ThreadStep::Finished(FiberEnd::Returned(7))
            } else {
                ThreadStep::Finished(FiberEnd::Error(
                    "terminated peer was never stopped".into(),
                ))
            }
        })],
    );
    let (mut peer, peer_resumes, peer_released) = par_thread(0x41, 0x40, Vec::new());
    let stopped = peer.stopped.clone();
    let peer_set = peer_returned.clone();
    peer.script = vec![
        Box::new(move || {
            if !wait_flag_within(&stopped, Duration::from_secs(10)) {
                return ThreadStep::Finished(FiberEnd::Error(
                    "peer was never stopped".into(),
                ));
            }
            peer_set.store(true, Ordering::SeqCst);
            ThreadStep::Suspended(Stop::Quantum)
        }) as Box<dyn FnMut() -> ThreadStep + Send>,
        finish(99),
    ]
    .into();
    let engine = ParEngine {
        prepared: VecDeque::new(),
        mirror: None,
    };
    let mut sched = Scheduler::new(engine, host, main);
    sched.core.live.push(1);
    sched
        .core
        .threads
        .push(Slot::new(peer, ThreadState::Runnable));
    assert_eq!(
        sched.run_frames_parallel(u64::MAX, MAX_ROUNDS, 2, || false),
        RunReport::Finished(7)
    );
    assert_eq!(peer_resumes.load(Ordering::SeqCst), 1, "peer not resumed again");
    assert!(peer_released.load(Ordering::SeqCst), "peer terminated");
    assert_eq!(sched.thread_census(), (0, 2));
}

/// A wake with every core busy: the woken thread outranks the
/// lowest-priority resume in flight, so that resume is stopped
/// at once - as hardware preempts - instead of the woken thread
/// waiting out the rest of its quantum. The producer (mid
/// priority) is not the victim; the spinner (lowest) is.
#[test]
fn a_wake_that_outranks_a_running_peer_preempts_it_when_cores_are_full() {
    let host = Arc::new(Mutex::new(ParHost::default()));
    let consumer_ran = Arc::new(AtomicBool::new(false));
    let producer_host = host.clone();
    let producer_wait = consumer_ran.clone();
    let (main, _, _) = par_thread(
        0x40,
        0x80,
        vec![Box::new(move || {
            producer_host.lock().unwrap().queue_wake(0x42);
            if wait_flag_within(&producer_wait, Duration::from_secs(2)) {
                ThreadStep::Finished(FiberEnd::Returned(7))
            } else {
                ThreadStep::Finished(FiberEnd::Error(
                    "woken consumer never preempted the spinner".into(),
                ))
            }
        })],
    );
    let producer_stopped = main.stopped.clone();
    let (mut spinner, _, _) = par_thread(0x41, 0xa0, Vec::new());
    let spinner_stopped = spinner.stopped.clone();
    let spinner_wait = spinner.stopped.clone();
    spinner.script = vec![
        Box::new(move || {
            if wait_flag_within(&spinner_wait, Duration::from_secs(10)) {
                ThreadStep::Suspended(Stop::Quantum)
            } else {
                ThreadStep::Finished(FiberEnd::Error("spinner was never stopped".into()))
            }
        }) as Box<dyn FnMut() -> ThreadStep + Send>,
        finish(0),
    ]
    .into();
    let consumer_set = consumer_ran.clone();
    let (consumer, consumer_resumes, _) = par_thread(
        0x42,
        0x40,
        vec![Box::new(move || {
            consumer_set.store(true, Ordering::SeqCst);
            ThreadStep::Finished(FiberEnd::Returned(0))
        })],
    );
    let engine = ParEngine {
        prepared: VecDeque::new(),
        mirror: None,
    };
    let mut sched = Scheduler::new(engine, host, main);
    sched.core.live.push(1);
    sched
        .core
        .threads
        .push(Slot::new(spinner, ThreadState::Runnable));
    sched.core.live.push(2);
    sched
        .core
        .threads
        .push(Slot::new(consumer, ThreadState::Blocked));
    assert_eq!(
        sched.run_frames_parallel(u64::MAX, MAX_ROUNDS, 2, || false),
        RunReport::Finished(7),
        "the consumer ran while both cores were busy"
    );
    assert_eq!(consumer_resumes.load(Ordering::SeqCst), 1);
    assert!(
        spinner_stopped.load(Ordering::SeqCst),
        "the lowest-priority resume was the victim"
    );
    assert!(
        !producer_stopped.load(Ordering::SeqCst),
        "the producer kept its core"
    );
    assert_eq!(sched.thread_census(), (0, 3));
    assert_eq!(sched.census_take().preempts, 1);
}

/// The affinity half of the victim choice: a woken thread
/// pinned to the producer's core preempts the producer, not
/// the lower-priority spinner on a core it cannot use.
#[test]
fn a_pinned_wake_preempts_the_resume_on_its_own_core() {
    let mut par_host = ParHost::default();
    par_host.affinities.insert(0x42, 0x0001_0000);
    let host = Arc::new(Mutex::new(par_host));
    let consumer_ran = Arc::new(AtomicBool::new(false));
    let release_spinner = Arc::new(AtomicBool::new(false));
    let producer_host = host.clone();
    let producer_wait = consumer_ran.clone();
    let producer_wait_again = consumer_ran.clone();
    let (mut main, _, _) = par_thread(0x40, 0x80, Vec::new());
    let producer_stopped = main.stopped.clone();
    let producer_stop_wait = main.stopped.clone();
    main.script = vec![
        Box::new(move || {
            producer_host.lock().unwrap().queue_wake(0x42);
            // The external halt ends this resume, as in the
            // engine; the consumer flag ends it if the wake
            // was served some other way.
            let deadline = Instant::now() + Duration::from_secs(2);
            while !producer_wait.load(Ordering::SeqCst)
                && !producer_stop_wait.load(Ordering::SeqCst)
                && Instant::now() < deadline
            {
                std::thread::sleep(Duration::from_millis(1));
            }
            if producer_wait.load(Ordering::SeqCst) {
                ThreadStep::Finished(FiberEnd::Returned(7))
            } else {
                ThreadStep::Suspended(Stop::Quantum)
            }
        }) as Box<dyn FnMut() -> ThreadStep + Send>,
        Box::new(move || {
            if wait_flag_within(&producer_wait_again, Duration::from_secs(2)) {
                ThreadStep::Finished(FiberEnd::Returned(7))
            } else {
                ThreadStep::Finished(FiberEnd::Error(
                    "pinned consumer never took the producer's core".into(),
                ))
            }
        }),
    ]
    .into();
    let (mut spinner, _, _) = par_thread(0x41, 0xa0, Vec::new());
    let spinner_stopped = spinner.stopped.clone();
    let spinner_wait = release_spinner.clone();
    spinner.script = vec![Box::new(move || {
        wait_flag(&spinner_wait);
        ThreadStep::Finished(FiberEnd::Returned(0))
    }) as Box<dyn FnMut() -> ThreadStep + Send>]
    .into();
    let consumer_set = consumer_ran.clone();
    let consumer_release = release_spinner.clone();
    let (consumer, consumer_resumes, _) = par_thread(
        0x42,
        0x40,
        vec![Box::new(move || {
            consumer_set.store(true, Ordering::SeqCst);
            consumer_release.store(true, Ordering::SeqCst);
            ThreadStep::Finished(FiberEnd::Returned(0))
        })],
    );
    let engine = ParEngine {
        prepared: VecDeque::new(),
        mirror: None,
    };
    let mut sched = Scheduler::new(engine, host, main);
    sched.core.live.push(1);
    sched
        .core
        .threads
        .push(Slot::new(spinner, ThreadState::Runnable));
    sched.core.live.push(2);
    // Seeded from the host record, as the drain seeds a spawn.
    let mut consumer_slot = Slot::new(consumer, ThreadState::Blocked);
    consumer_slot.affinity = 0x0001_0000;
    sched.core.threads.push(consumer_slot);
    assert_eq!(
        sched.run_frames_parallel(u64::MAX, MAX_ROUNDS, 2, || false),
        RunReport::Finished(7)
    );
    assert_eq!(consumer_resumes.load(Ordering::SeqCst), 1);
    assert!(
        producer_stopped.load(Ordering::SeqCst),
        "the resume on the pinned core was the victim"
    );
    // The spinner may also stop in the cascade: once the
    // consumer takes core 0, the waiting producer outranks
    // it for core 1, as on hardware. What the pin decides
    // is the first victim, asserted above.
    let _ = spinner_stopped;
    assert_eq!(sched.thread_census(), (0, 3));
}

/// A wake that outranks nobody running preempts nobody: the
/// consumer waits for a core to free the ordinary way, even
/// though it is runnable beside two busy cores.
#[test]
fn a_wake_that_does_not_outrank_a_running_peer_preempts_nobody() {
    let host = Arc::new(Mutex::new(ParHost::default()));
    let consumer_ran = Arc::new(AtomicBool::new(false));
    let release_spinner = Arc::new(AtomicBool::new(false));
    let producer_host = host.clone();
    let producer_check = consumer_ran.clone();
    let producer_release = release_spinner.clone();
    let producer_wait = consumer_ran.clone();
    let (main, _, _) = par_thread(
        0x40,
        0x40,
        vec![Box::new(move || {
            producer_host.lock().unwrap().queue_wake(0x42);
            std::thread::sleep(Duration::from_millis(300));
            if producer_check.load(Ordering::SeqCst) {
                return ThreadStep::Finished(FiberEnd::Error(
                    "consumer preempted a peer it does not outrank".into(),
                ));
            }
            producer_release.store(true, Ordering::SeqCst);
            if wait_flag_within(&producer_wait, Duration::from_secs(5)) {
                ThreadStep::Finished(FiberEnd::Returned(7))
            } else {
                ThreadStep::Finished(FiberEnd::Error(
                    "consumer never ran after a core freed".into(),
                ))
            }
        })],
    );
    let (mut spinner, _, _) = par_thread(0x41, 0x80, Vec::new());
    let spinner_stopped = spinner.stopped.clone();
    let spinner_wait = release_spinner.clone();
    spinner.script = vec![
        Box::new(move || {
            wait_flag(&spinner_wait);
            ThreadStep::Suspended(Stop::Quantum)
        }) as Box<dyn FnMut() -> ThreadStep + Send>,
        finish(0),
    ]
    .into();
    let consumer_set = consumer_ran.clone();
    let (consumer, consumer_resumes, _) = par_thread(
        0x42,
        0x80,
        vec![Box::new(move || {
            consumer_set.store(true, Ordering::SeqCst);
            ThreadStep::Finished(FiberEnd::Returned(0))
        })],
    );
    let engine = ParEngine {
        prepared: VecDeque::new(),
        mirror: None,
    };
    let mut sched = Scheduler::new(engine, host, main);
    sched.core.live.push(1);
    sched
        .core
        .threads
        .push(Slot::new(spinner, ThreadState::Runnable));
    sched.core.live.push(2);
    sched
        .core
        .threads
        .push(Slot::new(consumer, ThreadState::Blocked));
    assert_eq!(
        sched.run_frames_parallel(u64::MAX, MAX_ROUNDS, 2, || false),
        RunReport::Finished(7)
    );
    assert_eq!(consumer_resumes.load(Ordering::SeqCst), 1);
    assert!(
        !spinner_stopped.load(Ordering::SeqCst),
        "nobody was stopped for an equal-priority wake"
    );
    assert_eq!(sched.thread_census(), (0, 3));
    assert_eq!(sched.census_take().preempts, 0);
}

/// A claimed victim that has not folded yet already owes its
/// core to the woken thread: a later drain beside it - a peer
/// host call notifying work while the victim is still inside
/// its own long host call, past the stop - must seat the
/// waiter on that claimed core in the simulation instead of
/// claiming again. Three cores busy, the consumer outranks
/// both lower resumes; the victim (lowest) parks after its
/// stop until the producer has queued two more wake drains
/// beside it, so the second drain's claim decision is known
/// to have run before the victim can fold (the third drain
/// cannot start until the second drain and its preemption
/// pass finish on the coordinator). Exactly one stop, of the
/// victim only, and preempt=1: re-claiming the victim would
/// inflate the count, and excluding it without seating the
/// waiter on its core would stop the peer instead.
#[test]
fn a_second_drain_beside_an_unfolded_victim_claims_no_second_core() {
    let signal = Arc::new(AtomicBool::new(false));
    let host = Arc::new(Mutex::new(ParHost {
        signal: Some(signal.clone()),
        ..ParHost::default()
    }));
    let consumer_ran = Arc::new(AtomicBool::new(false));
    let release_victim = Arc::new(AtomicBool::new(false));
    let (mut victim, _, _) = par_thread(0x42, 0xa0, Vec::new());
    let victim_stopped = victim.stopped.clone();
    let victim_stop_calls = victim.stop_calls.clone();
    let victim_stop_wait = victim.stopped.clone();
    let victim_release_wait = release_victim.clone();
    victim.script = vec![
        Box::new(move || {
            // Parked in a host call past the stop: the stop
            // lands, but the step does not return - and the
            // core does not free - until released.
            if !wait_flag_within(&victim_stop_wait, Duration::from_secs(10)) {
                return ThreadStep::Finished(FiberEnd::Error(
                    "victim was never stopped".into(),
                ));
            }
            if wait_flag_within(&victim_release_wait, Duration::from_secs(10)) {
                ThreadStep::Suspended(Stop::Quantum)
            } else {
                ThreadStep::Finished(FiberEnd::Error("victim was never released".into()))
            }
        }) as Box<dyn FnMut() -> ThreadStep + Send>,
        finish(0),
    ]
    .into();
    let producer_host = host.clone();
    let producer_signal = signal.clone();
    let producer_victim_stopped = victim_stopped.clone();
    let producer_release = release_victim.clone();
    let producer_wait = consumer_ran.clone();
    let (main, _, _) = par_thread(
        0x40,
        0x80,
        vec![Box::new(move || {
            producer_host.lock().unwrap().queue_wake(0x43);
            if !wait_flag_within(&producer_victim_stopped, Duration::from_secs(5)) {
                return ThreadStep::Finished(FiberEnd::Error(
                    "woken consumer claimed no victim".into(),
                ));
            }
            // Two more drains while the victim is still
            // parked: each queues a wake for the consumer,
            // which banks as a token beside its runnable
            // state, and waits for the coordinator to take it.
            for _ in 0..2 {
                producer_signal.store(false, Ordering::SeqCst);
                producer_host.lock().unwrap().queue_wake(0x43);
                if !wait_flag_within(&producer_signal, Duration::from_secs(5)) {
                    return ThreadStep::Finished(FiberEnd::Error(
                        "a later drain never ran beside the victim".into(),
                    ));
                }
            }
            producer_release.store(true, Ordering::SeqCst);
            if !wait_flag_within(&producer_wait, Duration::from_secs(5)) {
                return ThreadStep::Finished(FiberEnd::Error(
                    "consumer never took the claimed core".into(),
                ));
            }
            // Let the peer and victim fold and finish before
            // the process ends, so the terminal collect stops
            // nobody and the stop counts below price only the
            // preemption pass.
            std::thread::sleep(Duration::from_millis(500));
            ThreadStep::Finished(FiberEnd::Returned(7))
        })],
    );
    let producer_stopped = main.stopped.clone();
    let peer_wait = consumer_ran.clone();
    let (peer, _, _) = par_thread(
        0x41,
        0x90,
        vec![
            Box::new(move || {
                wait_flag(&peer_wait);
                ThreadStep::Suspended(Stop::Quantum)
            }),
            finish(0),
        ],
    );
    let peer_stopped = peer.stopped.clone();
    let consumer_set = consumer_ran.clone();
    let (consumer, consumer_resumes, _) = par_thread(
        0x43,
        0x40,
        vec![Box::new(move || {
            consumer_set.store(true, Ordering::SeqCst);
            ThreadStep::Finished(FiberEnd::Returned(0))
        })],
    );
    let engine = ParEngine {
        prepared: VecDeque::new(),
        mirror: None,
    };
    let mut sched = Scheduler::new(engine, host, main);
    sched.core.live.push(1);
    sched
        .core
        .threads
        .push(Slot::new(peer, ThreadState::Runnable));
    sched.core.live.push(2);
    sched
        .core
        .threads
        .push(Slot::new(victim, ThreadState::Runnable));
    sched.core.live.push(3);
    sched
        .core
        .threads
        .push(Slot::new(consumer, ThreadState::Blocked));
    assert_eq!(
        sched.run_frames_parallel(u64::MAX, MAX_ROUNDS, 3, || false),
        RunReport::Finished(7),
        "the consumer took the claimed core once the victim folded"
    );
    assert_eq!(consumer_resumes.load(Ordering::SeqCst), 1);
    assert_eq!(
        victim_stop_calls.load(Ordering::SeqCst),
        1,
        "the claimed victim was stopped exactly once across later drains"
    );
    assert!(
        !peer_stopped.load(Ordering::SeqCst),
        "no second core was claimed for the same wake"
    );
    assert!(
        !producer_stopped.load(Ordering::SeqCst),
        "the producer kept its core"
    );
    assert_eq!(sched.thread_census(), (0, 4));
    assert_eq!(sched.census_take().preempts, 1);
}

/// Wake-preemption handoffs, local and synthetic: both cores
/// busy - the producer spin-waits for the consumer's ack with
/// a 1 ms quantum (about one production quantum of guest
/// time), a lower-priority spinner burns 1 ms quanta beside
/// it - and the producer wakes the higher-priority consumer
/// each round. Without wake preemption the consumer waits
/// for the producer's spin to spend its quantum; with it the
/// spinner is stopped at the wake and the consumer starts
/// within the coordinator's drain. The waits yield-poll
/// instead of spinning: on a small shared host, spinning
/// script threads starve the coordinator and price the
/// host's timeslice, not the scheduler's latency. Exact
/// counts either way.
#[test]
#[ignore = "bench: run with --ignored --nocapture"]
fn bench_wake_preemption_handoffs() {
    const ROUNDS: u64 = 500;
    let host = Arc::new(Mutex::new(ParHost::default()));
    let done = Arc::new(AtomicU64::new(0));
    let missed = Arc::new(AtomicU64::new(0));
    // Producer state shared across its script entries: without
    // wake preemption each handoff spends the producer's spin
    // quantum and the ack lands in a later resume, with it one
    // resume loops through every round.
    let producer_state = Arc::new(StdMutex::new((0u64, 0u64)));
    let make_producer_step = {
        let host = host.clone();
        let done = done.clone();
        let missed = missed.clone();
        let state = producer_state.clone();
        move || {
            let host = host.clone();
            let done = done.clone();
            let missed = missed.clone();
            let state = state.clone();
            Box::new(move || {
                let (mut round, mut signalled) = *state.lock().unwrap();
                let step = 'producer: loop {
                    if signalled > 0 && done.load(Ordering::SeqCst) < signalled {
                        let deadline = Instant::now() + Duration::from_millis(1);
                        while done.load(Ordering::SeqCst) < signalled {
                            if Instant::now() >= deadline {
                                missed.fetch_add(1, Ordering::SeqCst);
                                break 'producer ThreadStep::Suspended(Stop::Quantum);
                            }
                            std::thread::yield_now();
                        }
                    }
                    if signalled > 0 {
                        // Guest work between handoffs; also lets the
                        // consumer's block fold before the next wake.
                        let until = Instant::now() + Duration::from_micros(50);
                        while Instant::now() < until {
                            std::thread::yield_now();
                        }
                        signalled = 0;
                    }
                    if round >= ROUNDS {
                        break 'producer ThreadStep::Finished(FiberEnd::Returned(7));
                    }
                    round += 1;
                    signalled = round;
                    host.lock().unwrap().queue_wake(0x42);
                    let deadline = Instant::now() + Duration::from_millis(1);
                    while done.load(Ordering::SeqCst) < round {
                        if Instant::now() >= deadline {
                            missed.fetch_add(1, Ordering::SeqCst);
                            break 'producer ThreadStep::Suspended(Stop::Quantum);
                        }
                        std::thread::yield_now();
                    }
                };
                *state.lock().unwrap() = (round, signalled);
                step
            }) as Box<dyn FnMut() -> ThreadStep + Send>
        }
    };
    let producer_script: Vec<Box<dyn FnMut() -> ThreadStep + Send>> =
        (0..=ROUNDS + 2).map(|_| make_producer_step()).collect();
    let (main, _, _) = par_thread(0x40, 0x80, producer_script);
    let (mut spinner, _, _) = par_thread(0x41, 0xa0, Vec::new());
    let spinner_stopped = spinner.stopped.clone();
    spinner.script = (0..ROUNDS * 4 + 8)
        .map(|_| {
            let stopped = spinner_stopped.clone();
            Box::new(move || {
                stopped.store(false, Ordering::SeqCst);
                let deadline = Instant::now() + Duration::from_millis(1);
                while !stopped.load(Ordering::SeqCst) {
                    if Instant::now() >= deadline {
                        break;
                    }
                    std::thread::yield_now();
                }
                ThreadStep::Suspended(Stop::Quantum)
            }) as Box<dyn FnMut() -> ThreadStep + Send>
        })
        .collect();
    let consumer_script: Vec<Box<dyn FnMut() -> ThreadStep + Send>> = (1..=ROUNDS)
        .map(|round| {
            let done = done.clone();
            Box::new(move || {
                done.store(round, Ordering::SeqCst);
                if round == ROUNDS {
                    ThreadStep::Finished(FiberEnd::Returned(0))
                } else {
                    ThreadStep::Suspended(Stop::Blocked)
                }
            }) as Box<dyn FnMut() -> ThreadStep + Send>
        })
        .collect();
    let (consumer, consumer_resumes, _) = par_thread(0x42, 0x40, consumer_script);
    let engine = ParEngine {
        prepared: VecDeque::new(),
        mirror: None,
    };
    let mut sched = Scheduler::new(engine, host, main);
    sched.core.live.push(1);
    sched
        .core
        .threads
        .push(Slot::new(spinner, ThreadState::Runnable));
    sched.core.live.push(2);
    sched
        .core
        .threads
        .push(Slot::new(consumer, ThreadState::Blocked));
    let started = Instant::now();
    let report = sched.run_frames_parallel(u64::MAX, MAX_ROUNDS, 2, || false);
    let wall = started.elapsed();
    assert_eq!(report, RunReport::Finished(7));
    assert_eq!(done.load(Ordering::SeqCst), ROUNDS);
    assert_eq!(consumer_resumes.load(Ordering::SeqCst), ROUNDS);
    println!(
        "wake-preemption: {ROUNDS} handoffs in {wall:?} ({:.0} handoffs/sec, {:.1} us/handoff, {} preempts, {} missed quanta)",
        ROUNDS as f64 / wall.as_secs_f64(),
        wall.as_secs_f64() * 1e6 / ROUNDS as f64,
        sched.census_take().preempts,
        missed.load(Ordering::SeqCst),
    );
}

/// Signal-then-spin handoffs, local and synthetic: the producer
/// queues a wake for the blocked consumer, then spins for the
/// consumer's done counter, giving up its quantum after 1 ms
/// (about one production quantum of guest time) if the consumer
/// has not run. Between handoffs the producer spins 100 us of
/// guest work, so the consumer is fully parked before the next
/// signal either way. With mid-resume drains the consumer starts
/// on the idle core during the producer's spin; without them
/// every handoff costs the producer's whole 1 ms spin first.
/// Exact counts either way.
#[test]
#[ignore = "bench: run with --ignored --nocapture"]
fn bench_signal_then_spin_handoffs() {
    const ROUNDS: u64 = 1000;
    let host = Arc::new(Mutex::new(ParHost::default()));
    let signals = Arc::new(AtomicU64::new(0));
    let done = Arc::new(AtomicU64::new(0));
    // Producer state shared across its script entries: without
    // mid-resume drains each handoff ends the resume, with them
    // one resume loops through every round.
    let producer_state = Arc::new(StdMutex::new((0u64, 0u64)));
    let make_producer_step = {
        let host = host.clone();
        let signals = signals.clone();
        let done = done.clone();
        let state = producer_state.clone();
        move || {
            let producer_host = host.clone();
            let producer_signals = signals.clone();
            let producer_done = done.clone();
            let state = state.clone();
            Box::new(move || {
                let (mut round, mut signalled) = *state.lock().unwrap();
                let step = 'producer: loop {
                    if signalled > 0 && producer_done.load(Ordering::SeqCst) < signalled {
                        // Ack still owed from a signal whose spin spent the
                        // quantum: wait beside the consumer's resume.
                        let deadline = Instant::now() + Duration::from_millis(1);
                        while producer_done.load(Ordering::SeqCst) < signalled {
                            if Instant::now() >= deadline {
                                break 'producer ThreadStep::Suspended(Stop::Quantum);
                            }
                            std::hint::spin_loop();
                        }
                    }
                    if signalled > 0 {
                        // Guest work between handoffs; also lets the
                        // consumer's block fold before the next signal.
                        let until = Instant::now() + Duration::from_micros(100);
                        while Instant::now() < until {
                            std::hint::spin_loop();
                        }
                        signalled = 0;
                    }
                    if round >= ROUNDS {
                        break 'producer ThreadStep::Finished(FiberEnd::Returned(7));
                    }
                    round += 1;
                    signalled = round;
                    producer_signals.store(round, Ordering::SeqCst);
                    producer_host.lock().unwrap().queue_wake(0x41);
                    let deadline = Instant::now() + Duration::from_millis(1);
                    while producer_done.load(Ordering::SeqCst) < round {
                        if Instant::now() >= deadline {
                            break 'producer ThreadStep::Suspended(Stop::Quantum);
                        }
                        std::hint::spin_loop();
                    }
                };
                *state.lock().unwrap() = (round, signalled);
                step
            }) as Box<dyn FnMut() -> ThreadStep + Send>
        }
    };
    let producer_script: Vec<Box<dyn FnMut() -> ThreadStep + Send>> =
        (0..=ROUNDS + 2).map(|_| make_producer_step()).collect();
    let (main, _, _) = par_thread(0x40, 0x40, producer_script);
    let consumer_script: Vec<Box<dyn FnMut() -> ThreadStep + Send>> = (1..=ROUNDS)
        .map(|round| {
            let signals = signals.clone();
            let done = done.clone();
            Box::new(move || {
                let deadline = Instant::now() + Duration::from_secs(10);
                while signals.load(Ordering::SeqCst) < round {
                    assert!(Instant::now() < deadline, "signal never arrived");
                    std::hint::spin_loop();
                }
                done.store(round, Ordering::SeqCst);
                if round == ROUNDS {
                    ThreadStep::Finished(FiberEnd::Returned(0))
                } else {
                    ThreadStep::Suspended(Stop::Blocked)
                }
            }) as Box<dyn FnMut() -> ThreadStep + Send>
        })
        .collect();
    let (consumer, consumer_resumes, _) = par_thread(0x41, 0x40, consumer_script);
    let engine = ParEngine {
        prepared: VecDeque::new(),
        mirror: None,
    };
    let mut sched = Scheduler::new(engine, host, main);
    sched.core.live.push(1);
    sched
        .core
        .threads
        .push(Slot::new(consumer, ThreadState::Blocked));
    let started = Instant::now();
    let report = sched.run_frames_parallel(u64::MAX, MAX_ROUNDS, 2, || false);
    let wall = started.elapsed();
    assert_eq!(report, RunReport::Finished(7));
    assert_eq!(done.load(Ordering::SeqCst), ROUNDS);
    assert_eq!(consumer_resumes.load(Ordering::SeqCst), ROUNDS);
    println!(
        "signal-then-spin: {ROUNDS} handoffs in {wall:?} ({:.0} handoffs/sec, {:.1} us/handoff)",
        ROUNDS as f64 / wall.as_secs_f64(),
        wall.as_secs_f64() * 1e6 / ROUNDS as f64,
    );
}

/// The pick refresh is generation-gated: with no guest
/// priority/affinity change since the last refresh, picks pay
/// no host lock and no per-live-slot probe for it (the slots
/// were seeded at construction/spawn, as the drain seeds a
/// spawn). A change bumps the generation and the next pick
/// refreshes and orders by the new priority.
#[test]
fn pick_refresh_is_generation_gated() {
    let (main, _, _) = par_thread(0x40, 0x40, vec![finish(7)]);
    let (worker, _, _) = par_thread(0x41, 0x80, vec![finish(0)]);
    let mut host = ParHost::default();
    host.priorities.insert(0x40, 0x40);
    host.priorities.insert(0x41, 0x80);
    let probes = host.sched_probes.clone();
    let generation = host.sched_gen.clone();
    let (mut sched, host) = scheduler(main, vec![worker], Vec::new(), host);
    let seeded = probes.load(Ordering::SeqCst);
    for _ in 0..8 {
        assert_eq!(sched.core.pick_next(), Some(0));
    }
    assert_eq!(
        probes.load(Ordering::SeqCst),
        seeded,
        "unchanged generation: no refresh probes across picks"
    );
    // A guest priority change, as the real host records it:
    // the record moves and the generation bumps.
    {
        let mut h = host.lock().unwrap();
        h.priorities.insert(0x41, 0x20);
        generation.fetch_add(1, Ordering::SeqCst);
    }
    assert_eq!(sched.core.pick_next(), Some(1), "raised thread picked");
    assert!(
        probes.load(Ordering::SeqCst) > seeded,
        "changed generation refreshes"
    );
    let refreshed = probes.load(Ordering::SeqCst);
    assert_eq!(sched.core.pick_next(), Some(1));
    assert_eq!(
        probes.load(Ordering::SeqCst),
        refreshed,
        "gate closes again after the refresh"
    );
}

/// A spawn is seeded from the host record inside the drain's
/// own host lock, so its first pick needs no refresh to place
/// it by its affinity.
#[test]
fn drain_seeds_spawn_sched_without_a_pick_refresh() {
    let (main, _, _) = par_thread(0x40, 0x40, vec![finish(7)]);
    let (spawned, _, _) = par_thread(0x42, 0x60, vec![finish(0)]);
    let mut host = ParHost::default();
    host.priorities.insert(0x42, 0x30);
    host.affinities.insert(0x42, 0x0002_0000);
    host.spawns.push(Reentry {
        entry: 0x1000,
        arg_len: 0,
        arg_ptr: 0,
        r2: 0,
        r3: 0,
        stack_top: 0x8000,
        thid: 0x42,
        priority: 0x60,
    });
    let probes = host.sched_probes.clone();
    let (mut sched, _host) = scheduler(main, Vec::new(), vec![spawned], host);
    sched.core.drain();
    assert_eq!(sched.core.threads[1].priority, 0x30, "seeded priority");
    assert_eq!(
        sched.core.threads[1].affinity, 0x0002_0000,
        "seeded affinity"
    );
    let seeded = probes.load(Ordering::SeqCst);
    assert_eq!(sched.core.pick_next(), Some(1));
    assert_eq!(
        probes.load(Ordering::SeqCst),
        seeded,
        "first pick after spawn pays no refresh"
    );
}

/// The fold's host calls keep their order when they share one
/// lock acquisition: charge, wait bucket, frame boundary.
#[test]
fn fold_host_calls_keep_their_order() {
    let (main, resumes, _) = par_thread(0x40, 0x40, vec![finish(7)]);
    let host = ParHost::default();
    let calls = host.host_calls.clone();
    let (mut sched, _host) = scheduler(main, Vec::new(), Vec::new(), host);
    // One resume's worth of retired work, then a flip fold.
    resumes.fetch_add(1, Ordering::SeqCst);
    let _ = sched.core.on_suspended(0, Stop::Flip, u64::MAX);
    assert_eq!(
        *calls.lock().unwrap(),
        vec!["guest_work", "wait_bucket", "frame_boundary"]
    );
}

/// Coordinator cycle, local and synthetic: one runnable
/// thread burning quanta beside fifteen blocked live threads,
/// so every round pays the fold, the drain and a pick whose
/// refresh walks sixteen live slots. Instant resumes price
/// the coordinator's own work - its host-lock acquisitions
/// and refresh probes - with no guest work to hide in. Under
/// parallel resumes each acquisition additionally queues
/// behind a peer's host call, which this bench cannot price
/// on a shared quota; the probe count is the exact part.
#[test]
#[ignore = "bench: run with --ignored --nocapture"]
fn bench_coordinator_cycle() {
    const ROUNDS: u64 = 100_000;
    const LIVE: i32 = 16;
    let mut host = ParHost::default();
    for i in 0..LIVE {
        host.priorities.insert(0x40 + i, 0x40);
        host.affinities.insert(0x40 + i, 0x0007_0000);
    }
    let probes = host.sched_probes.clone();
    let script = (0..=ROUNDS + 8).map(|_| step(Stop::Quantum)).collect();
    let (main, _, _) = par_thread(0x40, 0x40, script);
    let mut extra = Vec::new();
    for i in 1..LIVE {
        let (thread, _, _) = par_thread(0x40 + i, 0x40, vec![finish(0)]);
        extra.push(thread);
    }
    let (mut sched, _host) = scheduler(main, extra, Vec::new(), host);
    for slot in sched.core.threads.iter_mut().skip(1) {
        slot.state = ThreadState::Blocked;
    }
    let started = Instant::now();
    let report = sched.run_frames(u64::MAX, ROUNDS);
    let wall = started.elapsed();
    assert_eq!(report, RunReport::RoundLimit);
    println!(
        "coordinator cycle: {ROUNDS} rounds in {wall:?} ({:.2} us/round, {} refresh probes)",
        wall.as_secs_f64() * 1e6 / ROUNDS as f64,
        probes.load(Ordering::SeqCst),
    );
}
