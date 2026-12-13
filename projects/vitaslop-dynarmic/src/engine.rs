//! Scheduler/service integration: `DynarmicEngine` implements the
//! runtime's `GuestEngine`/`GuestThread` seam over the safe backend,
//! so the existing `Scheduler` policy and `ImportDispatch` service
//! layer run unchanged. The Wasm backend stays default; nothing
//! selects this engine yet.
//!
//! Import stubs are trapped in `read_code32`: fetching a stub
//! address synthesizes an SVC whose immediate carries the dense
//! import index, guest memory itself is never patched, and data
//! reads of a stub still see the real bytes. Inter-module redirects
//! synthesize a branch to the target instead. Entry return uses a
//! sentinel address outside guest memory with the same trick.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use vitaslop_runtime::host_calls::{GuestMemory as RuntimeMemory, SliceMemory};
use vitaslop_runtime::sched::{FiberEnd, GuestEngine, GuestThread, Stop, ThreadHandle, ThreadStep};
use vitaslop_runtime::{ImportDispatch, Reentry, SvcOutcome};

use crate::backend::{DEFAULT_CODE_CACHE, DynarmicBackend, JitHandle, Monitor};
use crate::{CpuBackend, CpuState, Exit, GuestMemory, HintKind, MemFault};

/// SVC immediate base for synthesized import traps.
const IMPORT_IMM_BASE: u32 = 0x80_0000;
/// SVC immediate for the entry-return sentinel.
const RETURN_IMM: u32 = 0xFF_FFFF;
/// Guest address of the return sentinel; outside every Vita mapping.
const RETURN_ADDR: u32 = 0xFFFF_0000;
/// Default preemption quantum in guest instructions, matching the
/// runtime's ARM quantum for the game clock.
pub const DEFAULT_QUANTUM_TICKS: u64 = 506_586;

struct Shared<H> {
    host: Arc<Mutex<H>>,
    mem: Mutex<Vec<u8>>,
    base: u32,
    externs: HashMap<u32, u32>,
    redirects: HashMap<u32, (u32, bool)>,
    handles: Mutex<Vec<JitHandle>>,
    monitor: Monitor,
    quantum_ticks: u64,
    code_cache_size: usize,
}

/// Guest memory view handed to the backend for one resume. Holds the
/// shared-memory lock for the whole resume, upholding the
/// scheduler's one-guest-at-a-time invariant.
struct MemView<'a> {
    bytes: &'a mut [u8],
    base: u32,
    externs: &'a HashMap<u32, u32>,
    redirects: &'a HashMap<u32, (u32, bool)>,
}

impl MemView<'_> {
    fn slice(&self, addr: u32, len: usize) -> Result<&[u8], MemFault> {
        let off = addr.checked_sub(self.base).ok_or(MemFault)? as usize;
        self.bytes.get(off..off + len).ok_or(MemFault)
    }
    fn slice_mut(&mut self, addr: u32, len: usize) -> Result<&mut [u8], MemFault> {
        let off = addr.checked_sub(self.base).ok_or(MemFault)? as usize;
        self.bytes.get_mut(off..off + len).ok_or(MemFault)
    }
}

macro_rules! mem_impl {
    () => {
        fn read8(&mut self, a: u32) -> Result<u8, MemFault> {
            Ok(self.slice(a, 1)?[0])
        }
        fn read16(&mut self, a: u32) -> Result<u16, MemFault> {
            Ok(u16::from_le_bytes(self.slice(a, 2)?.try_into().unwrap()))
        }
        fn read32(&mut self, a: u32) -> Result<u32, MemFault> {
            Ok(u32::from_le_bytes(self.slice(a, 4)?.try_into().unwrap()))
        }
        fn read64(&mut self, a: u32) -> Result<u64, MemFault> {
            Ok(u64::from_le_bytes(self.slice(a, 8)?.try_into().unwrap()))
        }
        fn write8(&mut self, a: u32, v: u8) -> Result<(), MemFault> {
            self.slice_mut(a, 1)?[0] = v;
            Ok(())
        }
        fn write16(&mut self, a: u32, v: u16) -> Result<(), MemFault> {
            self.slice_mut(a, 2)?.copy_from_slice(&v.to_le_bytes());
            Ok(())
        }
        fn write32(&mut self, a: u32, v: u32) -> Result<(), MemFault> {
            self.slice_mut(a, 4)?.copy_from_slice(&v.to_le_bytes());
            Ok(())
        }
        fn write64(&mut self, a: u32, v: u64) -> Result<(), MemFault> {
            self.slice_mut(a, 8)?.copy_from_slice(&v.to_le_bytes());
            Ok(())
        }
        fn read_code32(&mut self, a: u32) -> Option<u32> {
            if a == RETURN_ADDR {
                return Some(0xEF00_0000 | RETURN_IMM);
            }
            if let Some(&index) = self.externs.get(&a) {
                return Some(0xEF00_0000 | IMPORT_IMM_BASE | index);
            }
            // Redirect veneer synthesized as MOVW/MOVT r12, target
            // (Thumb bit included); BX r12. A literal load would be a
            // data read and see real guest bytes, not the synthesis.
            if let Some(&(target, thumb)) = self.redirects.get(&a) {
                let imm = target | u32::from(thumb);
                return Some(0xE300_C000 | ((imm >> 12) & 0xF0000) | (imm & 0xFFF));
            }
            if let Some(&(target, thumb)) =
                a.checked_sub(4).and_then(|stub| self.redirects.get(&stub))
            {
                let imm = target | u32::from(thumb);
                return Some(0xE340_C000 | ((imm >> 28) << 16) | ((imm >> 16) & 0xFFF));
            }
            if a.checked_sub(8)
                .and_then(|stub| self.redirects.get(&stub))
                .is_some()
            {
                return Some(0xE12F_FF1C); // bx r12
            }
            self.read32(a).ok()
        }
        fn write_exclusive8(&mut self, a: u32, v: u8, e: u8) -> Result<bool, MemFault> {
            if self.read8(a)? == e {
                self.write8(a, v)?;
                Ok(true)
            } else {
                Ok(false)
            }
        }
        fn write_exclusive16(&mut self, a: u32, v: u16, e: u16) -> Result<bool, MemFault> {
            if self.read16(a)? == e {
                self.write16(a, v)?;
                Ok(true)
            } else {
                Ok(false)
            }
        }
        fn write_exclusive32(&mut self, a: u32, v: u32, e: u32) -> Result<bool, MemFault> {
            if self.read32(a)? == e {
                self.write32(a, v)?;
                Ok(true)
            } else {
                Ok(false)
            }
        }
        fn write_exclusive64(&mut self, a: u32, v: u64, e: u64) -> Result<bool, MemFault> {
            if self.read64(a)? == e {
                self.write64(a, v)?;
                Ok(true)
            } else {
                Ok(false)
            }
        }
    };
}

impl GuestMemory for MemView<'_> {
    mem_impl!();
}

/// The Dynarmic implementation of the scheduler engine seam.
pub struct DynarmicEngine<H> {
    shared: Arc<Shared<H>>,
}

impl<H: ImportDispatch> DynarmicEngine<H> {
    /// Stand up shared guest memory seeded with `code` at `base`.
    /// `externs` maps import stub address to dense import index;
    /// `redirects` maps stub address to guest target. `host` is the
    /// same shared host the scheduler holds.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        code: &[u8],
        base: u32,
        mem_bytes: u32,
        externs: &[(u32, u32)],
        redirects: &[(u32, u32, bool)],
        host: Arc<Mutex<H>>,
        quantum_ticks: u64,
        code_cache_size: usize,
        max_threads: usize,
    ) -> Option<Self> {
        if (mem_bytes as usize) < code.len() || quantum_ticks == 0 {
            return None;
        }
        // Reject ambiguous traps: duplicate stubs, extern/redirect
        // collisions, and anything at redirect stub+4 (the literal).
        {
            let mut seen = std::collections::HashSet::new();
            for &(addr, index) in externs {
                if index >= IMPORT_IMM_BASE || !seen.insert(addr) {
                    return None;
                }
            }
            for &(addr, _, _) in redirects {
                if !seen.insert(addr)
                    || seen.contains(&addr.wrapping_add(4))
                    || seen.contains(&addr.wrapping_add(8))
                {
                    return None;
                }
                seen.insert(addr.wrapping_add(4));
                seen.insert(addr.wrapping_add(8));
            }
        }
        let monitor = Monitor::new(max_threads)?;
        let mut mem = vec![0u8; mem_bytes as usize];
        mem[..code.len()].copy_from_slice(code);
        Some(Self {
            shared: Arc::new(Shared {
                host,
                mem: Mutex::new(mem),
                base,
                externs: externs.iter().copied().collect(),
                redirects: redirects.iter().map(|&(a, t, th)| (a, (t, th))).collect(),
                handles: Mutex::new(Vec::new()),
                monitor,
                quantum_ticks,
                code_cache_size,
            }),
        })
    }

    /// Convenience constructor with default quantum and code cache.
    pub fn with_defaults(
        code: &[u8],
        base: u32,
        mem_bytes: u32,
        externs: &[(u32, u32)],
        redirects: &[(u32, u32, bool)],
        host: Arc<Mutex<H>>,
    ) -> Option<Self> {
        Self::new(
            code,
            base,
            mem_bytes,
            externs,
            redirects,
            host,
            DEFAULT_QUANTUM_TICKS,
            DEFAULT_CODE_CACHE,
            256,
        )
    }

    /// Spawn the main thread at `entry` (Thumb bit preserved).
    pub fn spawn_main(
        &self,
        entry: u32,
        stack_top: u32,
        thid: i32,
        priority: i32,
    ) -> Option<DynarmicThread<H>> {
        self.spawn_entry(&Reentry {
            entry,
            arg_len: 0,
            arg_ptr: 0,
            r2: 0,
            r3: 0,
            stack_top,
            thid,
            priority,
        })
    }

    fn spawn_entry(&self, reentry: &Reentry) -> Option<DynarmicThread<H>> {
        let mut backend = DynarmicBackend::new(&self.shared.monitor, self.shared.code_cache_size)?;
        let mut state = CpuState::default();
        state.regs[0] = reentry.arg_len;
        state.regs[1] = reentry.arg_ptr;
        state.regs[2] = reentry.r2;
        state.regs[3] = reentry.r3;
        state.regs[13] = reentry.stack_top;
        state.regs[14] = RETURN_ADDR; // even: ARM trap regardless of entry mode
        state.regs[15] = reentry.entry & !1;
        if reentry.entry & 1 != 0 {
            state.cpsr |= 1 << 5;
        }
        // TLS: host allocates the block and may hand back an init
        // image to copy into its head.
        let (tls_base, init_src, init_len) = {
            let mut host = self.shared.host.lock().unwrap_or_else(|e| e.into_inner());
            host.set_current_thread(reentry.thid);
            host.thread_tls_base(reentry.thid)
        };
        state.tpidruro = tls_base;
        if init_len > 0 {
            let mut mem = self.shared.mem.lock().unwrap_or_else(|e| e.into_inner());
            let base = self.shared.base;
            let src = init_src.wrapping_sub(base) as usize;
            let dst = tls_base.wrapping_sub(base) as usize;
            let len = init_len as usize;
            if src + len <= mem.len() && dst + len <= mem.len() {
                mem.copy_within(src..src + len, dst);
            }
        }
        if !backend.reset(state) {
            return None;
        }
        {
            let mut handles = self
                .shared
                .handles
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            handles.retain(|h| h.is_alive());
            handles.push(backend.handle());
        }
        {
            let mut host = self.shared.host.lock().unwrap_or_else(|e| e.into_inner());
            host.thread_entry_starting(reentry.thid, true);
        }
        Some(DynarmicThread {
            backend: Some(backend),
            shared: self.shared.clone(),
            thid: reentry.thid,
            priority: reentry.priority,
            frames: Vec::new(),
            finished: false,
            pending_resume_code: false,
            return_code: None,
        })
    }
}

impl<H: ImportDispatch> GuestEngine for DynarmicEngine<H> {
    type Thread = DynarmicThread<H>;

    fn spawn(&mut self, reentry: &Reentry) -> Result<DynarmicThread<H>, ()> {
        self.spawn_entry(reentry).ok_or(())
    }

    fn write_mem(&mut self, addr: u32, bytes: &[u8]) {
        let mut mem = self.shared.mem.lock().unwrap_or_else(|e| e.into_inner());
        let off = addr.wrapping_sub(self.shared.base) as usize;
        if off + bytes.len() <= mem.len() {
            mem[off..off + bytes.len()].copy_from_slice(bytes);
        }
        drop(mem);
        for handle in self
            .shared
            .handles
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
        {
            handle.invalidate(addr, bytes.len());
        }
    }

    fn read_mem(&self, addr: u32, out: &mut [u8]) -> bool {
        let mem = self.shared.mem.lock().unwrap_or_else(|e| e.into_inner());
        let off = addr.wrapping_sub(self.shared.base) as usize;
        match mem.get(off..off + out.len()) {
            Some(src) => {
                out.copy_from_slice(src);
                true
            }
            None => false,
        }
    }
    // mirror_base stays None: inline imports are a transpiler
    // emission; Dynarmic executes the real stubs.
}

/// One guest thread on Dynarmic. A CallGuest frame stack replaces
/// the Wasm fiber stack: each nested guest call saves the full CPU
/// state and re-dispatches its import on return.
pub struct DynarmicThread<H> {
    backend: Option<DynarmicBackend>,
    shared: Arc<Shared<H>>,
    thid: i32,
    priority: i32,
    frames: Vec<CallFrame>,
    finished: bool,
    pending_resume_code: bool,
    return_code: Option<u32>,
}

struct CallFrame {
    saved: CpuState,
    /// Import to re-dispatch, or `u32::MAX` for EXIT handlers.
    redispatch: u32,
    /// Seeded state for EXIT handler frames.
    entry_state: Option<CpuState>,
}

impl<H> ThreadHandle for DynarmicThread<H> {
    fn thid(&self) -> i32 {
        self.thid
    }
    fn priority(&self) -> i32 {
        self.priority
    }
    fn release(&mut self) {
        self.backend = None;
        self.frames.clear();
    }
    fn fuel_used(&mut self) -> Option<u64> {
        self.backend.as_ref().map(|b| b.ticks_used_total())
    }
    fn arm_retired(&mut self) -> Option<u64> {
        self.backend.as_ref().map(|b| b.ticks_used_total())
    }
}

impl<H: ImportDispatch> DynarmicThread<H> {
    /// Handle to halt/invalidate this thread from another host
    /// thread while it runs.
    pub fn halt_handle(&self) -> Option<JitHandle> {
        self.backend.as_ref().map(|b| b.handle())
    }

    fn dispatch_import(
        &mut self,
        index: u32,
        mem_bytes: &mut [u8],
    ) -> Result<SvcOutcome, FiberEnd> {
        let backend = self.backend.as_mut().expect("backend present");
        let mut regs = backend.state().regs;
        let mut vfp = [0u32; 16];
        vfp.copy_from_slice(&backend.state().ext_regs[..16]);
        let outcome = {
            let mut host = self.shared.host.lock().unwrap_or_else(|e| e.into_inner());
            host.set_current_thread(self.thid);
            let mut slice = SliceMemory(mem_bytes);
            host.dispatch(index, &mut regs, &mut vfp, &mut slice, self.shared.base)
        };
        let state = backend.state_mut();
        state.regs = regs;
        state.ext_regs[..16].copy_from_slice(&vfp);
        Ok(outcome)
    }

    fn return_to_caller(&mut self) {
        let state = self.backend.as_mut().expect("backend present").state_mut();
        let lr = state.regs[14];
        state.regs[15] = lr & !1;
        if lr & 1 != 0 {
            state.cpsr |= 1 << 5;
        } else {
            state.cpsr &= !(1 << 5);
        }
    }
}

impl<H: ImportDispatch> GuestThread for DynarmicThread<H> {
    fn resume(&mut self) -> ThreadStep {
        if self.finished || self.backend.is_none() {
            return ThreadStep::Finished(FiberEnd::Returned(0));
        }
        let shared = self.shared.clone();
        let mut mem_guard = shared.mem.lock().unwrap_or_else(|e| e.into_inner());
        if self.pending_resume_code {
            self.pending_resume_code = false;
            let code = {
                let mut host = shared.host.lock().unwrap_or_else(|e| e.into_inner());
                host.set_current_thread(self.thid);
                host.take_resume_code(self.thid)
            };
            if let Some(code) = code {
                self.backend
                    .as_mut()
                    .expect("backend present")
                    .state_mut()
                    .regs[0] = code;
            }
        }
        // The quantum spans the whole resume: host-call, hint and ISB
        // exits do not refill it, so a spinning guest still preempts.
        let start_ticks = self
            .backend
            .as_ref()
            .expect("backend present")
            .ticks_used_total();
        loop {
            let used = self
                .backend
                .as_ref()
                .expect("backend present")
                .ticks_used_total()
                .saturating_sub(start_ticks);
            if used >= shared.quantum_ticks {
                return ThreadStep::Suspended(Stop::Quantum);
            }
            let budget = shared.quantum_ticks - used;
            let exit = {
                let mut view = MemView {
                    bytes: &mut mem_guard,
                    base: shared.base,
                    externs: &shared.externs,
                    redirects: &shared.redirects,
                };
                self.backend
                    .as_mut()
                    .expect("backend present")
                    .run(&mut view, budget)
            };
            match exit {
                Exit::Quantum | Exit::CacheInvalidation => {
                    return ThreadStep::Suspended(Stop::Quantum);
                }
                Exit::Hint(HintKind::Preload) => continue,
                Exit::Hint(HintKind::Yield)
                | Exit::Hint(HintKind::WaitForInterrupt)
                | Exit::Hint(HintKind::WaitForEvent) => {
                    return ThreadStep::Suspended(Stop::Quantum);
                }
                Exit::Hint(_) => continue,
                Exit::InstructionBarrier => {
                    for handle in shared
                        .handles
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .iter()
                    {
                        handle.clear_cache();
                    }
                }
                Exit::External => {
                    self.backend
                        .as_mut()
                        .expect("backend present")
                        .clear_external_halt();
                    return ThreadStep::Suspended(Stop::Quantum);
                }
                Exit::Svc { imm } if imm == RETURN_IMM => {
                    let r0 = self.backend.as_ref().expect("backend present").state().regs[0];
                    let r1 = self.backend.as_ref().expect("backend present").state().regs[1];
                    if let Some(frame) = self.frames.pop() {
                        if frame.redispatch == u32::MAX {
                            // EXIT handler finished; restore and either
                            // run the next handler frame or finish.
                            *self.backend.as_mut().expect("backend present").state_mut() =
                                frame.saved;
                            if self.frames.is_empty() {
                                self.finished = true;
                                return ThreadStep::Finished(FiberEnd::Returned(
                                    self.return_code.unwrap_or(r0),
                                ));
                            }
                            if let Some(next) =
                                self.frames.last().and_then(|f| f.entry_state.clone())
                            {
                                *self.backend.as_mut().expect("backend present").state_mut() = next;
                            }
                            continue;
                        }
                        // Guest call returned: restore caller state,
                        // report, re-dispatch the same import.
                        *self.backend.as_mut().expect("backend present").state_mut() = frame.saved;
                        {
                            let mut host =
                                self.shared.host.lock().unwrap_or_else(|e| e.into_inner());
                            let slice = SliceMemory(&mut mem_guard);
                            host.guest_call_returned(self.thid, r0, r1, &slice, self.shared.base);
                        }
                        match self.handle_outcome(frame.redispatch, &mut mem_guard) {
                            Ok(Some(step)) => return step,
                            Ok(None) => continue,
                            Err(end) => return ThreadStep::Finished(end),
                        }
                    }
                    // Entry returned: run EXIT event handlers first.
                    let handlers = {
                        let mut host = self.shared.host.lock().unwrap_or_else(|e| e.into_inner());
                        host.thread_return_calls(self.thid, r0)
                    };
                    if handlers.is_empty() {
                        self.finished = true;
                        return ThreadStep::Finished(FiberEnd::Returned(r0));
                    }
                    self.return_code = Some(r0);
                    let saved = self
                        .backend
                        .as_ref()
                        .expect("backend present")
                        .state()
                        .clone();
                    for call in handlers.into_iter().rev() {
                        let mut regs = saved.regs;
                        {
                            let mut slice = SliceMemory(&mut mem_guard);
                            call.seed(&mut regs, &mut slice, self.shared.base);
                        }
                        regs[14] = RETURN_ADDR;
                        regs[15] = call.entry & !1;
                        let mut entry_state = saved.clone();
                        entry_state.regs = regs;
                        if call.entry & 1 != 0 {
                            entry_state.cpsr |= 1 << 5;
                        } else {
                            entry_state.cpsr &= !(1 << 5);
                        }
                        *self.backend.as_mut().expect("backend present").state_mut() =
                            entry_state.clone();
                        self.frames.push(CallFrame {
                            saved: saved.clone(),
                            redispatch: u32::MAX,
                            entry_state: Some(entry_state),
                        });
                    }
                    continue;
                }
                Exit::Svc { imm } if imm >= IMPORT_IMM_BASE => {
                    let index = imm - IMPORT_IMM_BASE;
                    match self.handle_outcome(index, &mut mem_guard) {
                        Ok(Some(step)) => return step,
                        Ok(None) => continue,
                        Err(end) => return ThreadStep::Finished(end),
                    }
                }
                other => {
                    self.finished = true;
                    let state = self.backend.as_ref().expect("backend present").state();
                    return ThreadStep::Finished(FiberEnd::Error(format!(
                        "dynarmic exit {other:?} at pc {:#x} r12={:#x} lr={:#x}",
                        state.pc(),
                        state.regs[12],
                        state.regs[14]
                    )));
                }
            }
        }
    }
}

impl<H: ImportDispatch> DynarmicThread<H> {
    /// Dispatch one import and translate its outcome. `Ok(None)`
    /// keeps running inside this resume; `Ok(Some(step))` suspends.
    fn handle_outcome(
        &mut self,
        index: u32,
        mem_bytes: &mut [u8],
    ) -> Result<Option<ThreadStep>, FiberEnd> {
        let outcome = self.dispatch_import(index, mem_bytes)?;
        match outcome {
            SvcOutcome::Continue => {
                self.return_to_caller();
                Ok(None)
            }
            SvcOutcome::Flip => {
                self.return_to_caller();
                Ok(Some(ThreadStep::Suspended(Stop::Flip)))
            }
            SvcOutcome::Block => {
                self.pending_resume_code = true;
                self.return_to_caller();
                Ok(Some(ThreadStep::Suspended(Stop::Blocked)))
            }
            SvcOutcome::Reschedule => {
                self.return_to_caller();
                Ok(Some(ThreadStep::Suspended(Stop::Quantum)))
            }
            SvcOutcome::Halt => {
                self.finished = true;
                let r0 = self.backend.as_ref().expect("backend present").state().regs[0];
                Err(FiberEnd::ProcessHalt(r0))
            }
            SvcOutcome::ThreadExit => {
                self.finished = true;
                let r0 = self.backend.as_ref().expect("backend present").state().regs[0];
                Err(FiberEnd::ThreadExit(r0))
            }
            SvcOutcome::Fatal(msg) => {
                self.finished = true;
                Err(FiberEnd::Error(msg))
            }
            SvcOutcome::CallGuest => {
                let call = {
                    let mut host = self.shared.host.lock().unwrap_or_else(|e| e.into_inner());
                    host.take_guest_call(self.thid)
                };
                let Some(call) = call else {
                    self.finished = true;
                    return Err(FiberEnd::Error(
                        "CallGuest outcome with no guest call queued".into(),
                    ));
                };
                let backend = self.backend.as_mut().expect("backend present");
                let saved = backend.state().clone();
                let mut regs = saved.regs;
                {
                    let mut slice = SliceMemory(mem_bytes);
                    call.seed(&mut regs, &mut slice, self.shared.base);
                }
                regs[14] = RETURN_ADDR;
                regs[15] = call.entry & !1;
                let state = backend.state_mut();
                state.regs = regs;
                if call.entry & 1 != 0 {
                    state.cpsr |= 1 << 5;
                } else {
                    state.cpsr &= !(1 << 5);
                }
                self.frames.push(CallFrame {
                    saved,
                    redispatch: index,
                    entry_state: None,
                });
                Ok(None)
            }
        }
    }
}

// RuntimeMemory is used through SliceMemory; keep the trait in
// scope for dispatch signatures.
#[allow(dead_code)]
fn _runtime_memory(_: &dyn RuntimeMemory) {}
