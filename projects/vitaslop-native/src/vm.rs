//! The single-thread run-to-completion guest: one Dynarmic backend over
//! one guest memory, driven function-call by function-call. This is the
//! conformance/capture shape - no scheduler, no preemption; a host call
//! that asks for a guest call or a thread re-entry runs it synchronously
//! to completion before the interrupted call resumes, as the retired
//! Wasm `Vm` did over its fiber-less instance.
//!
//! Import stubs trap on fetch (never by patching guest memory), with the
//! same dual-mode SVC word the threaded Dynarmic engine synthesizes, so
//! a stub entered from ARM or Thumb traps identically and data reads of
//! the stub still see the image's own bytes. A genuine guest `svc` goes
//! to the [`HostAbi`] svc handler. Entry return uses a sentinel address
//! outside guest memory with the same trap, so `mov pc, lr` in Thumb
//! returns just like `bx lr` / `pop {pc}`.

use std::collections::{HashMap, HashSet};

use vitaslop_dynarmic::backend::{DEFAULT_CODE_CACHE, DynarmicBackend, Monitor};
use vitaslop_dynarmic::{CpuBackend, CpuState, Exit, GuestMemory, HintKind, MemFault};
use vitaslop_runtime::{Flags, ImportDispatch, RunResult, SliceMemory, SvcOutcome};
use vitaslop_transpiler::Extern;
use vitaslop_transpiler::abi;

use crate::RunError;

/// Guest address of the return sentinel; outside every Vita mapping.
const RETURN_ADDR: u32 = 0xFFFF_0000;
/// CPSR IT-state bits; a fresh guest function must not inherit the
/// caller's IT predication.
const CPSR_IT_MASK: u32 = 0x0600_FC00;
/// Tick slice per backend run inside one call. Host-call exits do not
/// refill a bounded call's budget; an unbounded call just loops slices.
const SLICE_TICKS: u64 = 1_000_000;

/// A host `svc`/`import` handler: given the call selector (the `svc`
/// imm or the NID import index), the guest registers (mutable - write
/// return values into them, e.g. r0), guest memory (rebased: offset 0
/// is guest address `base`), the image `base`, and the output sink,
/// service the call and say whether to continue or halt. Any register
/// the handler changes is written back to the guest register file
/// after it returns.
pub type SvcHandler = fn(
    selector: u32,
    regs: &mut [u32; abi::REG_COUNT],
    mem: &mut [u8],
    base: u32,
    out: &mut Vec<u8>,
) -> SvcOutcome;

/// The host ABI a run uses. Injected by the caller so the engine
/// carries no syscall convention of its own: the arm conformance
/// harness passes a Linux one, Vita passes a NID-based one through
/// [`Vm::set_import_env`] instead.
pub struct HostAbi<'a> {
    /// Syscall numbers (guest r7) that do not return. Kept for the
    /// callers that spell it; Dynarmic needs no decode hint, so it is
    /// not consulted.
    pub noreturn_svc: &'a [u32],
    /// Services an ARM `svc`.
    pub svc: SvcHandler,
    /// Services a Vita NID `import` call, by dense index, when no
    /// import environment is attached.
    pub import: SvcHandler,
}

fn noop_handler(
    _selector: u32,
    _regs: &mut [u32; abi::REG_COUNT],
    _mem: &mut [u8],
    _base: u32,
    _out: &mut Vec<u8>,
) -> SvcOutcome {
    SvcOutcome::Continue
}

impl Default for HostAbi<'_> {
    fn default() -> Self {
        HostAbi {
            noreturn_svc: &[],
            svc: noop_handler,
            import: noop_handler,
        }
    }
}

/// Default guest memory provisioned for a run (image + stack + heap),
/// in bytes from `base`.
pub const DEFAULT_MEM_BYTES: u32 = 64 * 1024 * 1024;

/// The result of a tick-bounded guest call ([`Vm::call_bounded`]).
#[derive(Debug, PartialEq, Eq)]
pub enum CallOutcome {
    /// The function returned (or a host handler cleanly halted the run).
    Returned,
    /// The tick budget was exhausted mid-execution (still-running loop).
    OutOfFuel,
    /// A real trap (undefined instruction, memory fault, ...); carries
    /// the detail.
    Trap(String),
}

/// Which synthesized trap an SVC came from. Each kind has one word that
/// is an SVC in both modes; identity comes from the PC past the SVC.
#[derive(Clone, Copy, PartialEq, Eq)]
enum TrapKind {
    Extern,
    Return,
}

impl TrapKind {
    fn thumb_imm(self) -> u32 {
        match self {
            TrapKind::Extern => 0xA5,
            TrapKind::Return => 0x3C,
        }
    }
    fn arm_imm(self) -> u32 {
        match self {
            TrapKind::Extern => 0x5A_DFA5,
            TrapKind::Return => 0xC3_DF3C,
        }
    }
    fn word(self) -> u32 {
        0xEF00_0000 | self.arm_imm()
    }
    fn from_imm(imm: u32, thumb: bool) -> Option<Self> {
        [TrapKind::Extern, TrapKind::Return]
            .into_iter()
            .find(|kind| {
                imm == if thumb {
                    kind.thumb_imm()
                } else {
                    kind.arm_imm()
                }
            })
    }
}

/// Guest memory plus the stub traps and the write ranges the caller
/// must invalidate compiled code over before anything executes again.
struct Mem {
    bytes: Vec<u8>,
    base: u32,
    /// End of the loaded image. Falling off its end returns, as the
    /// old function-at-a-time engine returned at a function's end,
    /// instead of executing zero padding to the end of guest memory.
    /// Fetch elsewhere is allowed only on pages the guest (or the
    /// host through `write_mem`) has written, so runtime-generated
    /// code runs but untouched zero padding does not.
    code_end: u32,
    externs: HashMap<u32, u32>,
    /// 4 KiB pages written since construction; fetchable outside the
    /// image, and the unit dirty-code invalidation coalesces to.
    written: HashSet<u32>,
    dirty_pages: HashSet<u32>,
}

impl Mem {
    fn slice(&self, addr: u32, len: usize) -> Result<&[u8], MemFault> {
        let off = addr.checked_sub(self.base).ok_or(MemFault)? as usize;
        self.bytes.get(off..off + len).ok_or(MemFault)
    }
    fn slice_mut(&mut self, addr: u32, len: usize) -> Result<&mut [u8], MemFault> {
        let off = addr.checked_sub(self.base).ok_or(MemFault)? as usize;
        let slice = self.bytes.get_mut(off..off + len).ok_or(MemFault)?;
        // Only writes that can patch compiled code are tracked: the
        // image itself, or a page already written (runtime code).
        // Stack and heap traffic outside those never invalidates.
        for page in addr / 4096..=(addr + len.saturating_sub(1) as u32) / 4096 {
            if page * 4096 < self.code_end || self.written.contains(&page) {
                self.dirty_pages.insert(page);
            }
            self.written.insert(page);
        }
        Ok(slice)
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
                return Some(TrapKind::Return.word());
            }
            if self.externs.contains_key(&a) {
                return Some(TrapKind::Extern.word());
            }
            // A stub at a+2: Thumb fetch aligns down to `a` and
            // decodes the high halfword, so synthesize that half as
            // a Thumb SVC and keep the real low halfword.
            if a.is_multiple_of(4) && self.externs.contains_key(&a.wrapping_add(2)) {
                let low = self.read32(a).unwrap_or(0xDEFE) & 0xFFFF;
                return Some(low | ((0xDF00 | TrapKind::Extern.thumb_imm()) << 16));
            }
            if a < self.base
                || (a >= self.code_end && !self.written.contains(&(a / 4096)))
            {
                return None;
            }
            let word = self.read32(a).ok()?;
            if a.wrapping_add(4) <= self.code_end {
                return Some(word);
            }
            // Fetch straddling the image end: bytes past the end are
            // the return trap, so a Thumb fallthrough off the end
            // returns instead of decoding zero padding.
            let trap = TrapKind::Return.word();
            let keep = (self.code_end - a) as usize;
            let mut bytes = word.to_le_bytes();
            bytes[keep..].copy_from_slice(&trap.to_le_bytes()[keep..]);
            Some(u32::from_le_bytes(bytes))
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

impl GuestMemory for Mem {
    mem_impl!();
}

/// One guest image on Dynarmic, ready for host-driven execution.
pub struct Vm {
    backend: DynarmicBackend,
    mem: Mem,
    base: u32,
    thumb: bool,
    svc_fn: SvcHandler,
    import_fn: SvcHandler,
    import_env: Option<Box<dyn ImportDispatch>>,
    output: Vec<u8>,
    halted: bool,
}

impl Vm {
    /// Stand up `code` (loaded at `base`) over `mem_bytes` of guest
    /// memory under `host_abi`. The image is seeded into guest memory
    /// and sp is set to the top of the region. `entries` names the
    /// functions the caller will call; Dynarmic compiles on demand, so
    /// they need no registration. `externs` wires NID import stubs.
    pub fn new(
        code: &[u8],
        base: u32,
        thumb: bool,
        entries: &[u32],
        externs: &[Extern],
        mem_bytes: u32,
        host_abi: &HostAbi,
    ) -> Result<Vm, RunError> {
        let _ = entries;
        if (mem_bytes as usize) < code.len() {
            return Err(RunError::Engine(format!(
                "guest image of {} bytes does not fit {mem_bytes} bytes of memory",
                code.len()
            )));
        }
        let mut extern_map: HashMap<u32, u32> = HashMap::new();
        for e in externs {
            let addr = e.addr & !1;
            match extern_map.get(&addr) {
                Some(&old) if old != e.import => {
                    return Err(RunError::Engine(format!(
                        "conflicting externs at {:#x}",
                        e.addr
                    )));
                }
                Some(_) => {}
                None => {
                    extern_map.insert(addr, e.import);
                }
            }
        }
        // One trap per aligned word, and none in the return
        // sentinel's word: a fetch word can carry only one stub's
        // dual-mode SVC.
        let mut trap_words: HashMap<u32, u32> = HashMap::new();
        for &stub in extern_map.keys() {
            if stub & !3 == RETURN_ADDR {
                return Err(RunError::Engine(format!(
                    "extern stub {stub:#x} inside the return sentinel"
                )));
            }
            if trap_words.insert(stub & !3, stub).is_some() {
                return Err(RunError::Engine(format!(
                    "two extern stubs share the aligned word at {:#x}",
                    stub & !3
                )));
            }
        }
        let monitor = Monitor::new(1)
            .ok_or_else(|| RunError::Engine("exclusive monitor construction refused".into()))?;
        let backend = DynarmicBackend::new(&monitor, DEFAULT_CODE_CACHE, None)
            .ok_or_else(|| RunError::Engine("Dynarmic backend construction refused".into()))?;
        let mut bytes = vec![0u8; mem_bytes as usize];
        bytes[..code.len()].copy_from_slice(code);
        let mut vm = Vm {
            backend,
            mem: Mem {
                bytes,
                base,
                code_end: base.wrapping_add(code.len() as u32),
                externs: extern_map,
                written: HashSet::new(),
                dirty_pages: HashSet::new(),
            },
            base,
            thumb,
            svc_fn: host_abi.svc,
            import_fn: host_abi.import,
            import_env: None,
            output: Vec::new(),
            halted: false,
        };
        vm.set_reg(abi::SP, base.wrapping_add(mem_bytes));
        Ok(vm)
    }

    /// Attach a stateful Vita import environment. Once set, import
    /// traps route NID calls to it instead of the fn-pointer handler.
    /// Set before the first `call`.
    pub fn set_import_env(&mut self, env: Box<dyn ImportDispatch>) {
        self.import_env = Some(env);
    }

    /// Reclaim the import environment after a run (to read its
    /// captured state).
    pub fn take_import_env(&mut self) -> Option<Box<dyn ImportDispatch>> {
        self.import_env.take()
    }

    /// Write `bytes` at guest address `addr`.
    pub fn write_mem(&mut self, addr: u32, bytes: &[u8]) -> Result<(), RunError> {
        let off = addr
            .checked_sub(self.base)
            .map(|o| o as usize)
            .filter(|&o| o + bytes.len() <= self.mem.bytes.len())
            .ok_or_else(|| {
                RunError::Engine(format!(
                    "write of {} bytes at {addr:#x} is outside guest memory",
                    bytes.len()
                ))
            })?;
        self.mem.bytes[off..off + bytes.len()].copy_from_slice(bytes);
        for page in addr / 4096..=(addr + bytes.len().saturating_sub(1) as u32) / 4096 {
            self.mem.written.insert(page);
        }
        self.backend.invalidate(addr, bytes.len());
        Ok(())
    }

    /// Read `len` bytes at guest address `addr`.
    pub fn read_mem(&mut self, addr: u32, len: usize) -> Result<Vec<u8>, RunError> {
        let off = addr
            .checked_sub(self.base)
            .map(|o| o as usize)
            .filter(|&o| o + len <= self.mem.bytes.len())
            .ok_or_else(|| {
                RunError::Engine(format!(
                    "read of {len} bytes at {addr:#x} is outside guest memory"
                ))
            })?;
        Ok(self.mem.bytes[off..off + len].to_vec())
    }

    /// Set guest register `i`.
    pub fn set_reg(&mut self, i: usize, v: u32) {
        self.backend.state_mut().regs[i] = v;
    }

    /// Get guest register `i`.
    pub fn get_reg(&mut self, i: usize) -> u32 {
        self.backend.state().regs[i]
    }

    /// Set single-precision VFP register S`n` from an f32.
    pub fn set_s(&mut self, n: u8, v: f32) {
        self.backend.state_mut().ext_regs[n as usize] = v.to_bits();
    }

    /// Read single-precision VFP register S`n` as an f32.
    pub fn get_s(&mut self, n: u8) -> f32 {
        f32::from_bits(self.get_s_bits(n))
    }

    /// Read the raw 32 bits of VFP register S`n`.
    pub fn get_s_bits(&mut self, n: u8) -> u32 {
        self.backend.state().ext_regs[n as usize]
    }

    /// Read the N,Z,C,V flags.
    pub fn flags(&mut self) -> Flags {
        let cpsr = self.backend.state().cpsr;
        Flags {
            n: cpsr & (1 << 31) != 0,
            z: cpsr & (1 << 30) != 0,
            c: cpsr & (1 << 29) != 0,
            v: cpsr & (1 << 28) != 0,
        }
    }

    /// The captured host output so far.
    pub fn output(&self) -> &[u8] {
        &self.output
    }

    /// What this run has translated at run time. Dynarmic translates
    /// nothing through the runtime-code path, so this is the default.
    pub fn runtime_stats(&self) -> crate::RuntimeStats {
        crate::RuntimeStats::default()
    }

    /// Call the guest function at `addr`, running until it returns or
    /// a host handler halts it (`exit`). A clean halt is `Ok`.
    pub fn call(&mut self, addr: u32) -> Result<(), RunError> {
        match self.call_inner(addr, None) {
            CallOutcome::Returned => Ok(()),
            CallOutcome::Trap(detail) => Err(RunError::Engine(detail)),
            CallOutcome::OutOfFuel => {
                unreachable!("an unbounded call has no budget to exhaust")
            }
        }
    }

    /// Call the guest function at `addr` with a bounded tick budget,
    /// so a render loop that never returns still stops. Distinguishes
    /// a clean return/halt from budget exhaustion from a real trap.
    pub fn call_bounded(&mut self, addr: u32, fuel: u64) -> CallOutcome {
        self.call_inner(addr, Some(fuel))
    }

    fn call_inner(&mut self, addr: u32, budget: Option<u64>) -> CallOutcome {
        self.halted = false;
        self.backend.clear_exclusive();
        let saved_lr = self.backend.state().regs[14];
        let state = self.backend.state_mut();
        state.regs[14] = RETURN_ADDR;
        state.regs[15] = addr & !1;
        state.cpsr &= !CPSR_IT_MASK;
        if self.thumb || addr & 1 != 0 {
            state.cpsr |= 1 << 5;
        } else {
            state.cpsr &= !(1 << 5);
        }
        let mut budget = budget;
        let outcome = self.run_to_return(&mut budget);
        // The return sentinel is our scaffolding, not guest state:
        // a caller reading lr back sees what it seeded, as with the
        // old structural return, unless the guest wrote lr itself.
        if self.backend.state().regs[14] == RETURN_ADDR {
            self.backend.state_mut().regs[14] = saved_lr;
        }
        outcome
    }

    /// Run until the return sentinel, a halt, a trap, or budget end.
    /// Nested guest calls and re-entries recurse through here with the
    /// caller's state saved by their dispatchers below.
    fn run_to_return(&mut self, budget: &mut Option<u64>) -> CallOutcome {
        loop {
            if self.halted || self.backend.state().pc() == self.mem.code_end {
                return CallOutcome::Returned;
            }
            let slice = match *budget {
                Some(0) => return CallOutcome::OutOfFuel,
                Some(left) => left.min(SLICE_TICKS),
                None => SLICE_TICKS,
            };
            let before = self.backend.ticks_used_total();
            let exit = self.backend.run(&mut self.mem, slice);
            if let Some(left) = budget.as_mut() {
                *left = left.saturating_sub(self.backend.ticks_used_total().saturating_sub(before));
            }
            // Guest stores may have patched code: drop stale blocks
            // before the exit is handled and anything executes again.
            if !self.mem.dirty_pages.is_empty() {
                let dirty = std::mem::take(&mut self.mem.dirty_pages);
                if dirty.len() > 512 {
                    self.backend.clear_cache();
                } else {
                    for page in dirty {
                        self.backend.invalidate(page * 4096, 4096);
                    }
                }
            }
            match exit {
                Exit::Quantum | Exit::CacheInvalidation | Exit::Hint(HintKind::Preload) => {
                    if *budget == Some(0) {
                        return CallOutcome::OutOfFuel;
                    }
                }
                Exit::Hint(_) => {}
                Exit::InstructionBarrier => self.backend.clear_cache(),
                Exit::CacheMaintenance { addr } => match addr {
                    Some(addr) => self.backend.invalidate(addr & !31, 32),
                    None => self.backend.clear_cache(),
                },
                Exit::External => self.backend.clear_external_halt(),
                Exit::NoExecute { pc } if pc == self.mem.code_end => {
                    return CallOutcome::Returned;
                }
                Exit::Svc { imm } => match self.svc_trap(imm) {
                    Some((TrapKind::Return, _)) => return CallOutcome::Returned,
                    Some((TrapKind::Extern, stub)) => {
                        let index = self.mem.externs[&stub];
                        if let Err(outcome) = self.dispatch_import(index, budget) {
                            return outcome;
                        }
                    }
                    None => {
                        if let Err(outcome) = self.dispatch_svc(imm, budget) {
                            return outcome;
                        }
                    }
                },
                other => {
                    let state = self.backend.state();
                    return CallOutcome::Trap(format!(
                        "dynarmic exit {other:?} at pc {:#x} thumb={} cpsr={:#x} fpscr={:#x}",
                        state.pc(),
                        state.thumb(),
                        state.cpsr,
                        state.fpscr
                    ));
                }
            }
        }
    }

    /// Classify an SVC exit as one of the synthesized traps.
    fn svc_trap(&self, imm: u32) -> Option<(TrapKind, u32)> {
        let state = self.backend.state();
        let thumb = state.thumb();
        let stub = state.pc().wrapping_sub(if thumb { 2 } else { 4 });
        let kind = TrapKind::from_imm(imm, thumb)?;
        let known = match kind {
            TrapKind::Return => stub == RETURN_ADDR || stub == self.mem.code_end,
            TrapKind::Extern => self.mem.externs.contains_key(&stub),
        };
        known.then_some((kind, stub))
    }

    fn return_to_caller(&mut self) {
        let state = self.backend.state_mut();
        let lr = state.regs[14];
        state.regs[15] = lr & !1;
        if lr & 1 != 0 {
            state.cpsr |= 1 << 5;
        } else {
            state.cpsr &= !(1 << 5);
        }
    }

    /// Service a genuine guest `svc` through the fn-pointer handler.
    /// `Err(outcome)` ends the call.
    fn dispatch_svc(&mut self, imm: u32, _budget: &mut Option<u64>) -> Result<(), CallOutcome> {
        let mut regs = self.backend.state().regs;
        let outcome = (self.svc_fn)(
            imm,
            &mut regs,
            &mut self.mem.bytes,
            self.base,
            &mut self.output,
        );
        self.backend.state_mut().regs = regs;
        // Host writes go through a raw slice and are untracked; drop
        // compiled blocks so a patched code page cannot run stale.
        self.backend.clear_cache();
        match outcome {
            SvcOutcome::Halt | SvcOutcome::ThreadExit => {
                self.halted = true;
                Err(CallOutcome::Returned)
            }
            SvcOutcome::Fatal(msg) => Err(CallOutcome::Trap(msg)),
            _ => Ok(()),
        }
    }

    /// Service one import trap. `Err(outcome)` ends the call.
    fn dispatch_import(&mut self, index: u32, budget: &mut Option<u64>) -> Result<(), CallOutcome> {
        let mut regs = self.backend.state().regs;
        let mut vfp = [0u32; vitaslop_runtime::VFP_ARG_COUNT];
        vfp.copy_from_slice(&self.backend.state().ext_regs[..vitaslop_runtime::VFP_ARG_COUNT]);
        let outcome = match self.import_env.as_mut() {
            Some(env) => {
                let mut mem = SliceMemory(&mut self.mem.bytes);
                env.dispatch(index, &mut regs, &mut vfp, &mut mem, self.base)
            }
            None => (self.import_fn)(
                index,
                &mut regs,
                &mut self.mem.bytes,
                self.base,
                &mut self.output,
            ),
        };
        let state = self.backend.state_mut();
        state.regs = regs;
        state.ext_regs[..vitaslop_runtime::VFP_ARG_COUNT].copy_from_slice(&vfp);
        self.backend.clear_cache();

        // A library calling back into the title before it returns:
        // run each guest call to completion, then re-dispatch.
        let mut outcome = outcome;
        while matches!(outcome, SvcOutcome::CallGuest) {
            outcome = self.run_guest_call(index, budget)?;
        }
        match outcome {
            SvcOutcome::Halt | SvcOutcome::ThreadExit => {
                self.halted = true;
                return Err(CallOutcome::Returned);
            }
            SvcOutcome::Fatal(msg) => return Err(CallOutcome::Trap(msg)),
            _ => {}
        }
        // Synchronous re-entries the call raised (a thread start) run
        // to completion on their own stacks, transparently to the
        // interrupted thread.
        self.run_reentries(budget)?;
        self.return_to_caller();
        Ok(())
    }

    /// Run the guest call the last dispatch of `index` asked for, then
    /// dispatch it again.
    fn run_guest_call(&mut self, index: u32, budget: &mut Option<u64>) -> Result<SvcOutcome, CallOutcome> {
        let thid = self.import_env.as_ref().map_or(0, |e| e.running_thread());
        let call = self
            .import_env
            .as_mut()
            .and_then(|e| e.take_guest_call(thid));
        let Some(call) = call else {
            return Ok(SvcOutcome::Fatal(format!(
                "host call index {index} asked for a guest call and left none to run"
            )));
        };
        let saved: CpuState = self.backend.state().clone();
        let mut regs = saved.regs;
        {
            let mut mem = SliceMemory(&mut self.mem.bytes);
            call.seed(&mut regs, &mut mem, self.base);
        }
        let state = self.backend.state_mut();
        state.regs = regs;
        state.regs[14] = RETURN_ADDR;
        state.regs[15] = call.entry & !1;
        state.cpsr &= !CPSR_IT_MASK;
        if call.entry & 1 != 0 {
            state.cpsr |= 1 << 5;
        } else {
            state.cpsr &= !(1 << 5);
        }
        self.backend.clear_exclusive();
        let outcome = self.run_to_return(budget);
        let (r0, r1) = (self.backend.state().regs[0], self.backend.state().regs[1]);
        *self.backend.state_mut() = saved;
        self.backend.clear_exclusive();
        if outcome != CallOutcome::Returned {
            return Err(outcome);
        }
        if self.halted {
            // The callback exited the process; re-dispatching the
            // host call would repeat its side effects after exit.
            return Ok(SvcOutcome::Halt);
        }
        let mut regs = self.backend.state().regs;
        let mut vfp = [0u32; vitaslop_runtime::VFP_ARG_COUNT];
        vfp.copy_from_slice(&self.backend.state().ext_regs[..vitaslop_runtime::VFP_ARG_COUNT]);
        let outcome = match self.import_env.as_mut() {
            Some(env) => {
                env.guest_call_returned(thid, r0, r1, &SliceMemory(&mut self.mem.bytes), self.base);
                let mut mem = SliceMemory(&mut self.mem.bytes);
                env.dispatch(index, &mut regs, &mut vfp, &mut mem, self.base)
            }
            None => {
                SvcOutcome::Fatal("a guest call was asked for with no import environment".into())
            }
        };
        let state = self.backend.state_mut();
        state.regs = regs;
        state.ext_regs[..vitaslop_runtime::VFP_ARG_COUNT].copy_from_slice(&vfp);
        self.backend.clear_cache();
        Ok(outcome)
    }

    /// Run every pending guest re-entry the last import call raised.
    fn run_reentries(&mut self, budget: &mut Option<u64>) -> Result<(), CallOutcome> {
        while let Some(re) = self.import_env.as_mut().and_then(|e| e.take_reentry()) {
            let saved: CpuState = self.backend.state().clone();
            let saved_halted = self.halted;
            let state = self.backend.state_mut();
            state.regs[0] = re.arg_len;
            state.regs[1] = re.arg_ptr;
            state.regs[2] = re.r2;
            state.regs[3] = re.r3;
            state.regs[13] = re.stack_top;
            state.regs[14] = RETURN_ADDR;
            state.regs[15] = re.entry & !1;
            state.cpsr &= !CPSR_IT_MASK;
            if self.thumb || re.entry & 1 != 0 {
                state.cpsr |= 1 << 5;
            } else {
                state.cpsr &= !(1 << 5);
            }
            self.backend.clear_exclusive();
            let outcome = self.run_to_return(budget);
            let worker_ret = self.backend.state().regs[0];
            let worker_halted = self.halted;
            *self.backend.state_mut() = saved;
            self.backend.clear_exclusive();
            self.halted = saved_halted || worker_halted;
            if let Some(env) = self.import_env.as_mut() {
                env.set_thread_exit(re.thid, worker_ret);
            }
            match outcome {
                CallOutcome::Returned => {}
                // A faulting worker ends that thread; the interrupted
                // thread continues, as in the retired Vm.
                CallOutcome::Trap(_) if !worker_halted => {}
                other => return Err(other),
            }
            if worker_halted {
                return Err(CallOutcome::Returned);
            }
        }
        Ok(())
    }
}

/// Run an ARM code image from `entry`, returning the final register
/// file, flags, and output. Seeds `(index, value)` registers.
pub fn run_arm(
    code: &[u8],
    base: u32,
    entry: u32,
    in_regs: &[(usize, u32)],
    host_abi: &HostAbi,
) -> Result<RunResult, RunError> {
    run(code, base, entry, false, &[], in_regs, host_abi)
}

/// The general conformance driver: `thumb` selects decode mode,
/// `externs` wires NID import stubs.
pub fn run(
    code: &[u8],
    base: u32,
    entry: u32,
    thumb: bool,
    externs: &[Extern],
    in_regs: &[(usize, u32)],
    host_abi: &HostAbi,
) -> Result<RunResult, RunError> {
    let mut vm = Vm::new(
        code,
        base,
        thumb,
        &[entry],
        externs,
        DEFAULT_MEM_BYTES,
        host_abi,
    )?;
    for &(i, v) in in_regs {
        vm.set_reg(i, v);
    }
    vm.call(entry)?;
    let mut regs = [0u32; abi::REG_COUNT];
    for (i, r) in regs.iter_mut().enumerate() {
        *r = vm.get_reg(i);
    }
    let flags = vm.flags();
    Ok(RunResult {
        regs,
        flags,
        output: vm.output().to_vec(),
    })
}
