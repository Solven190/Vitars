//! CPU backend seam for the Dynarmic engine.
//!
//! Design invariants:
//! - Dynarmic is the only CPU engine; there is no fallback.
//! - Guest services keep running through the existing runtime dispatch.
//!   The CPU backend reports SVC/host-call exits with full state, or
//!   dispatches a Continue import inside the SVC callback when the
//!   caller installs a handler (see `SvcHandler`), so a frame of
//!   imports pays one JIT exit instead of one per import.
//! - One backend instance per guest thread; no instance is shared.
//! - Tick budgets map to the existing scheduler quantum so parking,
//!   virtual time and watchdog behaviour stay identical.

/// Full architectural state exchanged at every backend exit.
///
/// `ext_regs` holds the 64 VFP/NEON single-precision lanes exactly as
/// Dynarmic A32 exposes them; FPSCR is carried separately so the
/// runtime must reconcile Dynarmic's approximate FPSCR with its own
/// tested FPSCR semantics at service boundaries; this is an open gate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CpuState {
    pub regs: [u32; 16],
    pub ext_regs: [u32; 64],
    pub cpsr: u32,
    pub fpscr: u32,
    /// CP15 thread pointer (TPIDRURO spelling): host-seeded TLS
    /// base, guest read/write.
    pub tpidruro: u32,
    /// The same thread pointer (TPIDRURW spelling). The two
    /// spellings alias one register; the
    /// engine keeps both fields equal.
    pub tpidrurw: u32,
}

impl Default for CpuState {
    fn default() -> Self {
        Self {
            regs: [0; 16],
            ext_regs: [0; 64],
            cpsr: 0x10, // USR mode, ARM state
            fpscr: 0,
            tpidruro: 0,
            tpidrurw: 0,
        }
    }
}

impl CpuState {
    pub fn pc(&self) -> u32 {
        self.regs[15]
    }
    pub fn thumb(&self) -> bool {
        self.cpsr & (1 << 5) != 0
    }
}

/// The state an inline SVC handler may read or edit: the core
/// registers, the VFP argument lanes s0-s15, and the mode words.
/// Dispatch touches nothing else - the host seam takes exactly
/// these register files - so lanes s16-s63 never leave the Jit
/// on an import. A frame carries thousands of inline imports,
/// and exchanging the full [`CpuState`] for each copied those
/// 48 lanes out and back five times over (shim read, two Rust
/// conversions, write-back, shim write) for a handler that
/// cannot name them. `repr(C)` mirrors the shim's
/// `VitarsDynarmicSvcState`, so the handler edits the shim's
/// buffer in place with no conversion copy at all.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SvcState {
    pub regs: [u32; 16],
    /// VFP argument lanes s0-s15.
    pub ext_regs: [u32; 16],
    pub cpsr: u32,
    pub fpscr: u32,
    /// CP15 thread pointer, both spellings (see [`CpuState`]).
    pub tpidruro: u32,
    pub tpidrurw: u32,
}

impl Default for SvcState {
    fn default() -> Self {
        Self {
            regs: [0; 16],
            ext_regs: [0; 16],
            cpsr: 0x10,
            fpscr: 0,
            tpidruro: 0,
            tpidrurw: 0,
        }
    }
}

impl SvcState {
    pub fn pc(&self) -> u32 {
        self.regs[15]
    }
    pub fn thumb(&self) -> bool {
        self.cpsr & (1 << 5) != 0
    }
    /// The dispatch lanes of a full state.
    pub fn from_cpu(state: &CpuState) -> Self {
        let mut ext_regs = [0; 16];
        ext_regs.copy_from_slice(&state.ext_regs[..16]);
        Self {
            regs: state.regs,
            ext_regs,
            cpsr: state.cpsr,
            fpscr: state.fpscr,
            tpidruro: state.tpidruro,
            tpidrurw: state.tpidrurw,
        }
    }
    /// Land the dispatch lanes back; s16-s63 stay as they were.
    pub fn apply_to(&self, state: &mut CpuState) {
        state.regs = self.regs;
        state.ext_regs[..16].copy_from_slice(&self.ext_regs);
        state.cpsr = self.cpsr;
        state.fpscr = self.fpscr;
        state.tpidruro = self.tpidruro;
        state.tpidrurw = self.tpidrurw;
    }
}

/// Why a backend run returned to the scheduler.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Exit {
    /// Tick budget exhausted; reschedule normally.
    Quantum,
    /// SVC instruction; runtime dispatches by NID from guest state.
    Svc { imm: u32 },
    /// Undefined/unpredictable instruction or decode error.
    Exception { pc: u32, kind: ExceptionKind },
    /// Guest executed a hint that parks the thread (WFI/WFE/YIELD).
    Hint(HintKind),
    /// Code fetch faulted (no-execute / unmapped).
    NoExecute { pc: u32 },
    /// Interpreter fallback requested for `count` instructions at `pc`.
    /// The backend refuses to re-enter at the same PC until the caller
    /// interprets, faults the thread, or moves PC, so this can never
    /// spin inside the JIT.
    InterpreterFallback { pc: u32, count: usize },
    /// Data access faulted in guest memory; nothing was read or
    /// written for this access and execution halted at the access.
    MemoryFault { addr: u32, write: bool },
    /// ISB executed; caller invalidates compiled code, then resumes.
    InstructionBarrier,
    /// CP15 I-cache maintenance executed (`MCR p15, 0, Rt, c7, c5/c1,
    /// *`, including inner-shareable ICIALLUIS/BPIALLIS and CP15ISB):
    /// caller invalidates compiled code, then resumes. `addr` is the
    /// by-address form's operand (invalidate its cache line); `None`
    /// is a whole-cache or branch-predictor invalidation.
    CacheMaintenance { addr: Option<u32> },
    /// External halt requested through `halt_external`.
    External,
    /// Compiled-code invalidation interrupted the run; resume normally.
    CacheInvalidation,
    /// Host-side failure: callback panic or shim/C++ error. The guest
    /// state must not be trusted for resumption.
    HostError,
}

/// A guest data access that guest memory refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemFault;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExceptionKind {
    Undefined,
    Unpredictable,
    DecodeError,
    Breakpoint,
    Unknown,
}

/// Convert a raw Dynarmic A32 Exception discriminant to an Exit.
/// Order: Undefined=0, Unpredictable=1, DecodeError=2, SendEvent=3,
/// SendEventLocal=4, WaitForInterrupt=5, WaitForEvent=6, Yield=7,
/// Breakpoint=8, PreloadData=9, PreloadDataWithIntentToWrite=10,
/// PreloadInstruction=11, NoExecuteFault=12.
pub fn exception_exit(pc: u32, raw: u32) -> Exit {
    match raw {
        0 => Exit::Exception {
            pc,
            kind: ExceptionKind::Undefined,
        },
        1 => Exit::Exception {
            pc,
            kind: ExceptionKind::Unpredictable,
        },
        2 => Exit::Exception {
            pc,
            kind: ExceptionKind::DecodeError,
        },
        3 => Exit::Hint(HintKind::SendEvent),
        4 => Exit::Hint(HintKind::SendEventLocal),
        5 => Exit::Hint(HintKind::WaitForInterrupt),
        6 => Exit::Hint(HintKind::WaitForEvent),
        7 => Exit::Hint(HintKind::Yield),
        8 => Exit::Exception {
            pc,
            kind: ExceptionKind::Breakpoint,
        },
        9..=11 => Exit::Hint(HintKind::Preload),
        12 => Exit::NoExecute { pc },
        _ => Exit::Exception {
            pc,
            kind: ExceptionKind::Unknown,
        },
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HintKind {
    WaitForInterrupt,
    WaitForEvent,
    Yield,
    SendEvent,
    SendEventLocal,
    Preload,
}

/// Guest memory access the backend may use.
///
/// Implementations must be little-endian and tolerate unaligned
/// access. Every data access can fault: returning `Err(MemFault)`
/// halts execution at that access with `Exit::MemoryFault` and no
/// partial read or write is reported to the guest. Code reads fault
/// separately so no-execute regions never return data. Exclusive
/// writes are compare-by-value at this boundary, under Dynarmic's
/// monitor: a store-exclusive fails if the value changed since the
/// load-exclusive, and the engine clears the monitor at every
/// resume, so a record never survives a context switch. Within one
/// resume a value restored by an intervening store (ABA) still
/// succeeds, matching the old engine's address-only monitor.
/// Callbacks must not block on the exclusive monitor: Dynarmic runs
/// exclusive callbacks under its monitor lock.
pub trait GuestMemory {
    fn read8(&mut self, addr: u32) -> Result<u8, MemFault>;
    fn read16(&mut self, addr: u32) -> Result<u16, MemFault>;
    fn read32(&mut self, addr: u32) -> Result<u32, MemFault>;
    fn read64(&mut self, addr: u32) -> Result<u64, MemFault>;
    fn write8(&mut self, addr: u32, value: u8) -> Result<(), MemFault>;
    fn write16(&mut self, addr: u32, value: u16) -> Result<(), MemFault>;
    fn write32(&mut self, addr: u32, value: u32) -> Result<(), MemFault>;
    fn write64(&mut self, addr: u32, value: u64) -> Result<(), MemFault>;
    /// `None` means the address is not executable.
    fn read_code32(&mut self, addr: u32) -> Option<u32>;
    fn write_exclusive8(&mut self, addr: u32, value: u8, expected: u8) -> Result<bool, MemFault>;
    fn write_exclusive16(&mut self, addr: u32, value: u16, expected: u16)
    -> Result<bool, MemFault>;
    fn write_exclusive32(&mut self, addr: u32, value: u32, expected: u32)
    -> Result<bool, MemFault>;
    fn write_exclusive64(&mut self, addr: u32, value: u64, expected: u64)
    -> Result<bool, MemFault>;
    /// The whole guest region as bytes, for an inline SVC handler
    /// that dispatches a host call against it. `None` (the default)
    /// means no inline dispatch is possible and the handler must
    /// halt, leaving dispatch to after the run.
    fn bytes_mut(&mut self) -> Option<&mut [u8]> {
        None
    }
    /// Whether guest stores this run wrote over fetched code. An
    /// inline handler that sees this must halt after dispatching:
    /// the caller invalidates the stale blocks before anything
    /// executes again, exactly as it does after a run exit.
    fn code_written(&self) -> bool {
        false
    }
}

/// What an inline SVC handler tells the backend to do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SvcAction {
    /// Apply the edited state and keep executing in the same run.
    /// A halt another callback or thread raised during dispatch
    /// (cache invalidation, external halt) still stops the run at
    /// the SVC's block boundary, and the tick budget still bounds
    /// it, so Continue can never spin past either.
    Continue,
    /// Apply the edited state and return `Exit::Svc` from the run,
    /// exactly as if no handler were installed.
    Halt,
}

/// Inline SVC handler: called inside the SVC callback with the
/// immediate, the dispatch state as the SVC left it (pc past the
/// SVC; see [`SvcState`]), and the run's guest memory. It edits
/// the state in place (a Continue import writes its result and
/// moves pc to lr) and answers [`SvcAction`]. A panic is caught
/// and reported as `Exit::HostError`, like every other callback
/// panic; the state may then be half-edited, which is why a host
/// error's state is never trusted for resumption.
pub type SvcHandler<'a> = dyn FnMut(u32, &mut SvcState, &mut dyn GuestMemory) -> SvcAction + 'a;

/// One guest thread's CPU backend.
pub trait CpuBackend {
    fn state(&self) -> &CpuState;
    fn state_mut(&mut self) -> &mut CpuState;
    /// Run at most `tick_budget` guest instructions/ticks.
    fn run(&mut self, mem: &mut dyn GuestMemory, tick_budget: u64) -> Exit;
    /// Invalidate compiled code covering `[addr, addr + len)`.
    fn invalidate(&mut self, addr: u32, len: usize);
    /// Drop all compiled code (LoadExec, module unload).
    fn clear_cache(&mut self);
    /// Clear this core's exclusive monitor state.
    fn clear_exclusive(&mut self);
}

/// Decode a shim halt mask plus the exit recorded by callbacks.
/// Priority: host error, recorded exit (SVC/exception/interpreter/
/// memory fault/ISB), external halt, cache maintenance, cache
/// invalidation, quantum. Cache maintenance is pending state, not
/// a recorded exit: its callback does not end the compiled block,
/// so an SVC later in the same block is the real exit and must not
/// be lost to it (the shim has already invalidated this Jit's
/// cache; only the broadcast to other threads is skipped then, and
/// the write that patched the code is tracked separately). A
/// recorded exit without its halt bit, or a halt bit without a
/// recorded exit, is a host error rather than a guessed exit.
#[cfg(feature = "dynarmic-ffi")]
pub fn decode_halt(mask: u32, recorded: Option<Exit>, maintenance: Option<Option<u32>>) -> Exit {
    use ffi::*;
    if mask & HALT_ERROR != 0 {
        return Exit::HostError;
    }
    if mask & HALT_MEMORY_ABORT != 0 && !matches!(recorded, Some(Exit::MemoryFault { .. })) {
        return Exit::HostError;
    }
    if mask & HALT_RECORDED != 0 {
        return recorded.unwrap_or(Exit::HostError);
    }
    if recorded.is_some() {
        return Exit::HostError;
    }
    if mask & HALT_EXTERNAL != 0 {
        return Exit::External;
    }
    if mask & HALT_CACHE_INVALIDATION != 0 {
        if let Some(addr) = maintenance {
            return Exit::CacheMaintenance { addr };
        }
        return Exit::CacheInvalidation;
    }
    Exit::Quantum
}

/// C ABI implemented by `shim/dynarmic_shim.cpp`.
///
/// The shim owns the C++ `Dynarmic::A32::Jit` and callback object and
/// forwards memory/SVC/tick callbacks into Rust through the function
/// table below. No C++ type crosses this boundary. SVC, exception and
/// interpreter exits are recorded through callbacks and halt the Jit,
/// so dispatch happens after `run` returns; the one exception is the
/// opt-in inline SVC callback, which may dispatch and continue
/// inside the callback (see `SvcHandler`).
#[cfg(feature = "dynarmic-ffi")]
pub mod ffi {
    use std::ffi::c_void;

    pub const HALT_STEP: u32 = 0x0000_0001;
    pub const HALT_CACHE_INVALIDATION: u32 = 0x0000_0002;
    pub const HALT_MEMORY_ABORT: u32 = 0x0000_0004;
    pub const HALT_SVC: u32 = 0x0100_0000;
    pub const HALT_EXCEPTION: u32 = 0x0200_0000;
    pub const HALT_INTERPRETER: u32 = 0x0400_0000;
    pub const HALT_EXTERNAL: u32 = 0x0800_0000;
    pub const HALT_MEMORY_FAULT: u32 = 0x1000_0000;
    pub const HALT_ISB: u32 = 0x2000_0000;
    pub const HALT_ERROR: u32 = 0x8000_0000;
    /// Bits the shim clears before every run: recorded-exit reasons
    /// from the previous run. External halt is deliberately excluded
    /// so a halt requested before a run is not lost.
    pub const HALT_RECORDED: u32 =
        HALT_SVC | HALT_EXCEPTION | HALT_INTERPRETER | HALT_MEMORY_FAULT | HALT_ISB;
    /// Inline SVC actions returned by `call_svc_inline`.
    pub const SVC_HALT: u32 = 0;
    pub const SVC_CONTINUE: u32 = 1;

    /// Data callbacks return false on guest-memory fault; the shim
    /// then halts with HALT_MEMORY_FAULT before the guest can observe
    /// a dummy value (check_halt_on_memory_access is enabled).
    #[repr(C)]
    pub struct Callbacks {
        pub user: *mut c_void,
        pub read8: extern "C" fn(*mut c_void, u32, *mut u8) -> bool,
        pub read16: extern "C" fn(*mut c_void, u32, *mut u16) -> bool,
        pub read32: extern "C" fn(*mut c_void, u32, *mut u32) -> bool,
        pub read64: extern "C" fn(*mut c_void, u32, *mut u64) -> bool,
        pub write8: extern "C" fn(*mut c_void, u32, u8) -> bool,
        pub write16: extern "C" fn(*mut c_void, u32, u16) -> bool,
        pub write32: extern "C" fn(*mut c_void, u32, u32) -> bool,
        pub write64: extern "C" fn(*mut c_void, u32, u64) -> bool,
        pub read_code32: extern "C" fn(*mut c_void, u32, *mut u32) -> bool,
        pub write_exclusive8: extern "C" fn(*mut c_void, u32, u8, u8, *mut bool) -> bool,
        pub write_exclusive16: extern "C" fn(*mut c_void, u32, u16, u16, *mut bool) -> bool,
        pub write_exclusive32: extern "C" fn(*mut c_void, u32, u32, u32, *mut bool) -> bool,
        pub write_exclusive64: extern "C" fn(*mut c_void, u32, u64, u64, *mut bool) -> bool,
        pub call_svc: extern "C" fn(*mut c_void, u32),
        /// Inline SVC handler, used only while enabled with
        /// `vitars_dynarmic_set_svc_inline`: edits the dispatch
        /// state in place and returns `SVC_CONTINUE` or
        /// `SVC_HALT`.
        pub call_svc_inline: extern "C" fn(*mut c_void, u32, *mut crate::SvcState) -> u32,
        pub exception: extern "C" fn(*mut c_void, u32, u32),
        pub interpreter_fallback: extern "C" fn(*mut c_void, u32, usize),
        pub instruction_barrier: extern "C" fn(*mut c_void),
        /// CP15 I-cache maintenance: `all` for whole-cache forms,
        /// otherwise `addr` names the line to invalidate.
        pub cache_maintenance: extern "C" fn(*mut c_void, u32, bool),
        pub add_ticks: extern "C" fn(*mut c_void, u64),
        pub ticks_remaining: extern "C" fn(*mut c_void) -> u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct ShimState {
        pub regs: [u32; 16],
        pub ext_regs: [u32; 64],
        pub cpsr: u32,
        pub fpscr: u32,
        pub tpidruro: u32,
        pub tpidrurw: u32,
    }

    impl Default for ShimState {
        fn default() -> Self {
            Self {
                regs: [0; 16],
                ext_regs: [0; 64],
                cpsr: 0x10,
                fpscr: 0,
                tpidruro: 0,
                tpidrurw: 0,
            }
        }
    }

    unsafe extern "C" {
        pub fn vitars_dynarmic_monitor_create(processor_count: usize) -> *mut c_void;
        pub fn vitars_dynarmic_monitor_destroy(monitor: *mut c_void);
        pub fn vitars_dynarmic_monitor_clear(monitor: *mut c_void);
        pub fn vitars_dynarmic_create(
            callbacks: *const Callbacks,
            monitor: *mut c_void,
            processor_id: usize,
            code_cache_size: usize,
            page_table: *const *mut u8,
        ) -> *mut c_void;
        pub fn vitars_dynarmic_destroy(jit: *mut c_void);
        /// Returns a halt-reason bitmask; SVC/exception detail arrives
        /// through callbacks before this returns.
        pub fn vitars_dynarmic_run(jit: *mut c_void) -> u32;
        /// Enable the inline SVC callback for subsequent runs;
        /// disabled (the default) is the `call_svc` path.
        pub fn vitars_dynarmic_set_svc_inline(jit: *mut c_void, enabled: bool);
        pub fn vitars_dynarmic_halt(jit: *mut c_void);
        pub fn vitars_dynarmic_clear_halt(jit: *mut c_void, halt_reason: u32);
        pub fn vitars_dynarmic_clear_cache(jit: *mut c_void);
        pub fn vitars_dynarmic_invalidate(jit: *mut c_void, addr: u32, len: usize);
        pub fn vitars_dynarmic_clear_exclusive(jit: *mut c_void);
        pub fn vitars_dynarmic_get_state(jit: *mut c_void, out: *mut ShimState) -> bool;
        pub fn vitars_dynarmic_set_state(jit: *mut c_void, state: *const ShimState) -> bool;
        /// Clear every halt bit, exclusive state and (optionally) the
        /// code cache, then install `state`. For thread/process reuse.
        pub fn vitars_dynarmic_reset(
            jit: *mut c_void,
            state: *const ShimState,
            clear_cache: bool,
        ) -> bool;
    }
}

// Safe backend wrapper. Only compiled when linking Dynarmic, so
// default and ffi-only builds stay CMake-free.
#[cfg(feature = "dynarmic-link")]
pub mod backend {
    use super::ffi;
    use super::{
        CpuBackend, CpuState, Exit, GuestMemory, MemFault, SvcAction, SvcHandler, SvcState,
        decode_halt, exception_exit,
    };
    use std::cell::Cell;
    use std::ffi::c_void;
    use std::marker::PhantomData;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex, RwLock};

    pub const MIN_CODE_CACHE: usize = 8 * 1024 * 1024;
    pub const MAX_CODE_CACHE: usize = 128 * 1024 * 1024;
    /// 32 MiB a backend: at 8 MiB a title whose working
    /// set crossed the cap evicted and retranslated
    /// thousands of words a present with nothing counting
    /// the eviction. The cache is per backend and pooled
    /// backends keep theirs, so resident cost is this
    /// times live plus pooled threads - the frame line's
    /// unique-fetch count against refetches is the watch,
    /// and `VITARS_CODE_CACHE_MB` is the arm back.
    pub const DEFAULT_CODE_CACHE: usize = 32 * 1024 * 1024;
    pub const MAX_PROCESSORS: usize = 1024;

    struct MonitorInner {
        handle: *mut c_void,
        used: Mutex<Vec<bool>>,
    }
    // The C++ monitor is internally synchronized; the allocator is
    // behind a Mutex. Handles are only used through this wrapper.
    unsafe impl Send for MonitorInner {}
    unsafe impl Sync for MonitorInner {}
    impl Drop for MonitorInner {
        fn drop(&mut self) {
            unsafe { ffi::vitars_dynarmic_monitor_destroy(self.handle) }
        }
    }

    /// Shared exclusive monitor. One per process; every backend holds
    /// an `Arc` clone, so the monitor always outlives its Jits and
    /// processor ids are allocated uniquely and recycled on drop.
    #[derive(Clone)]
    pub struct Monitor {
        inner: Arc<MonitorInner>,
    }

    impl Monitor {
        pub fn new(processor_count: usize) -> Option<Self> {
            if processor_count == 0 || processor_count > MAX_PROCESSORS {
                return None;
            }
            let handle = unsafe { ffi::vitars_dynarmic_monitor_create(processor_count) };
            if handle.is_null() {
                return None;
            }
            Some(Self {
                inner: Arc::new(MonitorInner {
                    handle,
                    used: Mutex::new(vec![false; processor_count]),
                }),
            })
        }
        fn allocate(&self) -> Option<usize> {
            let mut used = self.inner.used.lock().ok()?;
            let id = used.iter().position(|u| !*u)?;
            used[id] = true;
            Some(id)
        }
        fn release(&self, id: usize) {
            if let Ok(mut used) = self.inner.used.lock()
                && let Some(slot) = used.get_mut(id)
            {
                *slot = false;
            }
        }
        pub fn clear(&self) {
            unsafe { ffi::vitars_dynarmic_monitor_clear(self.inner.handle) }
        }
    }

    /// Guest page size for the page table; Dynarmic's A32 page
    /// table has one entry per 4 KiB of the 32-bit guest space.
    pub const PAGE_TABLE_PAGE_BYTES: usize = 4096;
    pub const PAGE_TABLE_ENTRIES: usize = 1 << 20;

    /// Shared Dynarmic page table: one host pointer per guest page,
    /// null for callback fallback. Compiled code reloads the entry
    /// on every access, so entries may be mapped or nulled while
    /// Jits using the table exist. The table itself is shared by
    /// every backend of one engine (8 MiB once, not per thread);
    /// each backend holds an `Arc` so it outlives its Jit. Mapped
    /// host memory must likewise outlive every Jit and never move:
    /// the engine's guest region is allocated once and never
    /// resized, and backends are dropped before it.
    pub struct PageTable {
        entries: Box<[AtomicUsize]>,
    }

    impl PageTable {
        pub fn new() -> Arc<Self> {
            Arc::new(Self {
                entries: (0..PAGE_TABLE_ENTRIES)
                    .map(|_| AtomicUsize::new(0))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            })
        }

        /// Map the guest page containing `guest_addr` to `host`
        /// (the host address of that page's first byte).
        ///
        /// # Safety
        /// `host` must point to `PAGE_TABLE_PAGE_BYTES` readable and
        /// writable bytes that stay valid and unmoved while any
        /// backend using this table exists. A page code is fetched
        /// from must be unmapped before that code runs, or stores
        /// to it bypass dirty-range tracking.
        pub unsafe fn map(&self, guest_addr: u32, host: *mut u8) {
            self.entries[(guest_addr >> 12) as usize].store(host as usize, Ordering::Release);
        }

        /// Null the entry for the guest page containing
        /// `guest_addr`: accesses fall back to the checked
        /// callbacks from the next access on, including in blocks
        /// compiled while the page was mapped.
        pub fn unmap(&self, guest_addr: u32) {
            self.entries[(guest_addr >> 12) as usize].store(0, Ordering::Release);
        }

        fn as_ptr(&self) -> *const *mut u8 {
            self.entries.as_ptr() as *const *mut u8
        }
    }

    struct Context {
        mem: Option<*mut dyn GuestMemory>,
        /// Inline SVC handler for this run, lifetime erased like
        /// `mem`: installed before the run, cleared after it, and
        /// only ever called from the SVC callback inside it.
        svc_handler: Option<*mut SvcHandler<'static>>,
        recorded: Option<Exit>,
        /// CP15 cache maintenance seen this run: `Some(None)` whole
        /// cache, `Some(Some(addr))` one line. Merged conservatively
        /// (see `cb_cache_maintenance`).
        maintenance: Option<Option<u32>>,
        panicked: bool,
        ticks_remaining: u64,
        ticks_used: u64,
    }

    impl Context {
        fn memory(&mut self) -> Option<&mut dyn GuestMemory> {
            self.mem.map(|mem| unsafe { &mut *mem })
        }
        fn fault(&mut self, addr: u32, write: bool) -> bool {
            if self.recorded.is_none() {
                self.recorded = Some(Exit::MemoryFault { addr, write });
            }
            false
        }
    }

    fn ctx(user: *mut c_void) -> &'static mut Context {
        unsafe { &mut *(user as *mut Context) }
    }

    macro_rules! read_cb {
        ($name:ident, $method:ident, $ty:ty) => {
            extern "C" fn $name(user: *mut c_void, addr: u32, out: *mut $ty) -> bool {
                let c = ctx(user);
                let result = catch_unwind(AssertUnwindSafe(|| c.memory().map(|m| m.$method(addr))));
                match result {
                    Ok(Some(Ok(value))) => {
                        unsafe { *out = value };
                        true
                    }
                    Ok(_) => c.fault(addr, false),
                    Err(_) => {
                        c.panicked = true;
                        false
                    }
                }
            }
        };
    }
    macro_rules! write_cb {
        ($name:ident, $method:ident, $ty:ty) => {
            extern "C" fn $name(user: *mut c_void, addr: u32, value: $ty) -> bool {
                let c = ctx(user);
                let result = catch_unwind(AssertUnwindSafe(|| {
                    c.memory().map(|m| m.$method(addr, value))
                }));
                match result {
                    Ok(Some(Ok(()))) => true,
                    Ok(_) => c.fault(addr, true),
                    Err(_) => {
                        c.panicked = true;
                        false
                    }
                }
            }
        };
    }
    macro_rules! exclusive_cb {
        ($name:ident, $method:ident, $ty:ty) => {
            extern "C" fn $name(
                user: *mut c_void,
                addr: u32,
                value: $ty,
                expected: $ty,
                out: *mut bool,
            ) -> bool {
                let c = ctx(user);
                let result = catch_unwind(AssertUnwindSafe(|| {
                    c.memory().map(|m| m.$method(addr, value, expected))
                }));
                match result {
                    Ok(Some(Ok(done))) => {
                        unsafe { *out = done };
                        true
                    }
                    Ok(_) => c.fault(addr, true),
                    Err(_) => {
                        c.panicked = true;
                        false
                    }
                }
            }
        };
    }
    read_cb!(cb_read8, read8, u8);
    read_cb!(cb_read16, read16, u16);
    read_cb!(cb_read32, read32, u32);
    read_cb!(cb_read64, read64, u64);
    write_cb!(cb_write8, write8, u8);
    write_cb!(cb_write16, write16, u16);
    write_cb!(cb_write32, write32, u32);
    write_cb!(cb_write64, write64, u64);
    exclusive_cb!(cb_exclusive8, write_exclusive8, u8);
    exclusive_cb!(cb_exclusive16, write_exclusive16, u16);
    exclusive_cb!(cb_exclusive32, write_exclusive32, u32);
    exclusive_cb!(cb_exclusive64, write_exclusive64, u64);

    extern "C" fn cb_read_code(user: *mut c_void, addr: u32, out: *mut u32) -> bool {
        let c = ctx(user);
        match catch_unwind(AssertUnwindSafe(|| {
            c.memory().and_then(|m| m.read_code32(addr))
        })) {
            Ok(Some(value)) => {
                unsafe { *out = value };
                true
            }
            Ok(None) => false,
            Err(_) => {
                c.panicked = true;
                false
            }
        }
    }
    extern "C" fn cb_svc(user: *mut c_void, imm: u32) {
        let c = ctx(user);
        if c.recorded.is_none() {
            c.recorded = Some(Exit::Svc { imm });
        }
    }
    extern "C" fn cb_svc_inline(user: *mut c_void, imm: u32, state: *mut SvcState) -> u32 {
        let c = ctx(user);
        // A recorded exit or a panicked callback already owns this
        // run's ending; never dispatch on top of it.
        if c.recorded.is_some() || c.panicked {
            return ffi::SVC_HALT;
        }
        let Some(handler) = c.svc_handler else {
            // Inline enabled in the shim but no handler installed:
            // record and halt, the plain SVC exit.
            c.recorded = Some(Exit::Svc { imm });
            return ffi::SVC_HALT;
        };
        // The handler edits the shim's buffer in place: the
        // layouts are one (see `SvcState`), so no conversion
        // copy stands between the callback and the dispatch.
        let result = catch_unwind(AssertUnwindSafe(|| {
            let handler = unsafe { &mut *handler };
            match c.memory() {
                Some(mem) => handler(imm, unsafe { &mut *state }, mem),
                None => SvcAction::Halt,
            }
        }));
        match result {
            Ok(SvcAction::Continue) => ffi::SVC_CONTINUE,
            Ok(SvcAction::Halt) => {
                if c.recorded.is_none() {
                    c.recorded = Some(Exit::Svc { imm });
                }
                ffi::SVC_HALT
            }
            Err(_) => {
                // The buffer may be half-edited; the run reports
                // HostError and its state is not resumed from.
                c.panicked = true;
                ffi::SVC_HALT
            }
        }
    }
    extern "C" fn cb_exception(user: *mut c_void, pc: u32, raw: u32) {
        let c = ctx(user);
        if c.recorded.is_none() {
            c.recorded = Some(exception_exit(pc, raw));
        }
    }
    extern "C" fn cb_interpreter(user: *mut c_void, pc: u32, count: usize) {
        let c = ctx(user);
        if c.recorded.is_none() {
            c.recorded = Some(Exit::InterpreterFallback { pc, count });
        }
    }
    extern "C" fn cb_isb(user: *mut c_void) {
        let c = ctx(user);
        if c.recorded.is_none() {
            c.recorded = Some(Exit::InstructionBarrier);
        }
    }
    extern "C" fn cb_cache_maintenance(user: *mut c_void, addr: u32, all: bool) {
        let c = ctx(user);
        // Several ops in one block (an unrolled flush loop): keep
        // the broadcast exact for one line, whole-cache past that.
        c.maintenance = match (c.maintenance, all) {
            (Some(None), _) | (_, true) => Some(None),
            (Some(Some(prev)), false) if prev & !31 == addr & !31 => Some(Some(prev)),
            (Some(Some(_)), false) => Some(None),
            (None, false) => Some(Some(addr)),
        };
    }
    extern "C" fn cb_add_ticks(user: *mut c_void, ticks: u64) {
        let c = ctx(user);
        c.ticks_used = c.ticks_used.saturating_add(ticks);
        c.ticks_remaining = c.ticks_remaining.saturating_sub(ticks);
    }
    extern "C" fn cb_ticks_remaining(user: *mut c_void) -> u64 {
        ctx(user).ticks_remaining
    }

    fn shim_state(state: &CpuState) -> ffi::ShimState {
        ffi::ShimState {
            regs: state.regs,
            ext_regs: state.ext_regs,
            cpsr: state.cpsr,
            fpscr: state.fpscr,
            tpidruro: state.tpidruro,
            tpidrurw: state.tpidrurw,
        }
    }
    fn cpu_state(state: &ffi::ShimState) -> CpuState {
        CpuState {
            regs: state.regs,
            ext_regs: state.ext_regs,
            cpsr: state.cpsr,
            fpscr: state.fpscr,
            tpidruro: state.tpidruro,
            tpidrurw: state.tpidrurw,
        }
    }

    /// One guest thread's Dynarmic Jit. `Send` (a thread may migrate
    /// between host threads between runs) but not `Sync`: exactly one
    /// run at a time, enforced by `&mut self` on every operation
    /// except the external halt, which is atomic in Dynarmic.
    /// Cloneable handle for the operations Dynarmic allows racing a
    /// run: external halt and cache invalidation. The lock makes
    /// backend destruction wait for in-flight handle calls.
    #[derive(Clone)]
    pub struct JitHandle {
        jit: Arc<RwLock<Option<usize>>>,
    }
    impl JitHandle {
        pub fn same(&self, other: &Self) -> bool {
            Arc::ptr_eq(&self.jit, &other.jit)
        }
        pub fn is_alive(&self) -> bool {
            self.jit.read().map(|g| g.is_some()).unwrap_or(false)
        }
        pub fn halt_external(&self) {
            if let Ok(guard) = self.jit.read()
                && let Some(jit) = *guard
            {
                unsafe { ffi::vitars_dynarmic_halt(jit as *mut c_void) }
            }
        }
        pub fn invalidate(&self, addr: u32, len: usize) {
            if let Ok(guard) = self.jit.read()
                && let Some(jit) = *guard
            {
                unsafe { ffi::vitars_dynarmic_invalidate(jit as *mut c_void, addr, len) }
            }
        }
        pub fn clear_cache(&self) {
            if let Ok(guard) = self.jit.read()
                && let Some(jit) = *guard
            {
                unsafe { ffi::vitars_dynarmic_clear_cache(jit as *mut c_void) }
            }
        }
    }

    pub struct DynarmicBackend {
        jit: *mut c_void,
        handle: JitHandle,
        monitor: Monitor,
        processor_id: usize,
        state: CpuState,
        context: Box<Context>,
        fallback_guard: Option<(u32, usize)>,
        /// Whether the shim's inline SVC callback is enabled, so a
        /// run only pays the toggle when the handler presence
        /// actually changes.
        svc_inline: bool,
        ticks_used_total: u64,
        _page_table: Option<Arc<PageTable>>,
        _not_sync: PhantomData<Cell<()>>,
    }
    unsafe impl Send for DynarmicBackend {}

    impl DynarmicBackend {
        pub fn new(
            monitor: &Monitor,
            code_cache_size: usize,
            page_table: Option<Arc<PageTable>>,
        ) -> Option<Self> {
            if !(MIN_CODE_CACHE..=MAX_CODE_CACHE).contains(&code_cache_size) {
                return None;
            }
            let processor_id = monitor.allocate()?;
            let mut context = Box::new(Context {
                mem: None,
                svc_handler: None,
                recorded: None,
                maintenance: None,
                panicked: false,
                ticks_remaining: 0,
                ticks_used: 0,
            });
            let callbacks = ffi::Callbacks {
                user: &mut *context as *mut Context as *mut c_void,
                read8: cb_read8,
                read16: cb_read16,
                read32: cb_read32,
                read64: cb_read64,
                write8: cb_write8,
                write16: cb_write16,
                write32: cb_write32,
                write64: cb_write64,
                read_code32: cb_read_code,
                write_exclusive8: cb_exclusive8,
                write_exclusive16: cb_exclusive16,
                write_exclusive32: cb_exclusive32,
                write_exclusive64: cb_exclusive64,
                call_svc: cb_svc,
                call_svc_inline: cb_svc_inline,
                exception: cb_exception,
                interpreter_fallback: cb_interpreter,
                instruction_barrier: cb_isb,
                cache_maintenance: cb_cache_maintenance,
                add_ticks: cb_add_ticks,
                ticks_remaining: cb_ticks_remaining,
            };
            let jit = unsafe {
                ffi::vitars_dynarmic_create(
                    &callbacks,
                    monitor.inner.handle,
                    processor_id,
                    code_cache_size,
                    page_table
                        .as_ref()
                        .map_or(std::ptr::null(), |table| table.as_ptr()),
                )
            };
            if jit.is_null() {
                monitor.release(processor_id);
                return None;
            }
            Some(Self {
                handle: JitHandle {
                    jit: Arc::new(RwLock::new(Some(jit as usize))),
                },
                jit,
                monitor: monitor.clone(),
                processor_id,
                state: CpuState::default(),
                context,
                fallback_guard: None,
                svc_inline: false,
                ticks_used_total: 0,
                _page_table: page_table,
                _not_sync: PhantomData,
            })
        }

        pub fn processor_id(&self) -> usize {
            self.processor_id
        }
        /// Cumulative guest ticks retired by this backend.
        pub fn ticks_used_total(&self) -> u64 {
            self.ticks_used_total
        }
        /// Request an external halt; safe to call while running on
        /// another host thread. The next run returns `Exit::External`
        /// until `clear_external_halt` is called.
        pub fn halt_external(&self) {
            self.handle.halt_external();
        }
        /// Handle usable from another host thread while this backend
        /// runs (halt / invalidate / clear cache only).
        pub fn handle(&self) -> JitHandle {
            self.handle.clone()
        }
        pub fn clear_cache(&mut self) {
            self.fallback_guard = None;
            self.handle.clear_cache();
        }
        pub fn invalidate(&mut self, addr: u32, len: usize) {
            self.handle.invalidate(addr, len);
        }
        pub fn clear_external_halt(&mut self) {
            unsafe { ffi::vitars_dynarmic_clear_halt(self.jit, ffi::HALT_EXTERNAL) }
        }
        /// Install fresh state for reuse: clears every halt bit,
        /// exclusive state and the code cache.
        pub fn reset(&mut self, state: CpuState) -> bool {
            self.reset_inner(state, true)
        }
        /// Fresh state, compiled blocks kept: for a pooled backend whose
        /// next guest thread runs the same code. Invalidation still
        /// reaches it through its registered handle.
        pub fn reset_keep_cache(&mut self, state: CpuState) -> bool {
            self.reset_inner(state, false)
        }
        fn reset_inner(&mut self, state: CpuState, clear_cache: bool) -> bool {
            self.fallback_guard = None;
            let shim = shim_state(&state);
            let ok = unsafe { ffi::vitars_dynarmic_reset(self.jit, &shim, clear_cache) };
            if ok {
                self.state = state;
                // Fresh thread, fresh cumulative counter: a pooled
                // backend otherwise carries the previous thread's
                // whole tick life into the next thread's first
                // suspend, where the scheduler differences it as
                // that thread's own work.
                self.ticks_used_total = 0;
                self.context.ticks_used = 0;
                self.context.ticks_remaining = 0;
            }
            ok
        }
        fn sync_to_jit(&mut self) -> bool {
            let shim = shim_state(&self.state);
            unsafe { ffi::vitars_dynarmic_set_state(self.jit, &shim) }
        }
        fn sync_from_jit(&mut self) -> bool {
            let mut shim = ffi::ShimState::default();
            let ok = unsafe { ffi::vitars_dynarmic_get_state(self.jit, &mut shim) };
            if ok {
                self.state = cpu_state(&shim);
            }
            ok
        }
    }

    impl Drop for DynarmicBackend {
        fn drop(&mut self) {
            if let Ok(mut guard) = self.handle.jit.write() {
                *guard = None;
            }
            unsafe { ffi::vitars_dynarmic_destroy(self.jit) }
            self.monitor.release(self.processor_id);
        }
    }

    impl CpuBackend for DynarmicBackend {
        fn state(&self) -> &CpuState {
            &self.state
        }
        fn state_mut(&mut self) -> &mut CpuState {
            &mut self.state
        }
        fn run(&mut self, mem: &mut dyn GuestMemory, tick_budget: u64) -> Exit {
            self.run_inner(mem, tick_budget, None)
        }
        fn invalidate(&mut self, addr: u32, len: usize) {
            unsafe { ffi::vitars_dynarmic_invalidate(self.jit, addr, len) }
        }
        fn clear_cache(&mut self) {
            unsafe { ffi::vitars_dynarmic_clear_cache(self.jit) }
        }
        fn clear_exclusive(&mut self) {
            unsafe { ffi::vitars_dynarmic_clear_exclusive(self.jit) }
        }
    }

    impl DynarmicBackend {
        /// Run with an inline SVC handler installed for this run
        /// (see [`SvcHandler`]). Without one the run is the plain
        /// recorded-exit path, byte for byte: the shim's inline
        /// callback stays disabled.
        pub fn run_with_svc_handler(
            &mut self,
            mem: &mut dyn GuestMemory,
            tick_budget: u64,
            handler: &mut SvcHandler<'_>,
        ) -> Exit {
            self.run_inner(mem, tick_budget, Some(handler))
        }

        fn run_inner(
            &mut self,
            mem: &mut dyn GuestMemory,
            tick_budget: u64,
            handler: Option<&mut SvcHandler<'_>>,
        ) -> Exit {
            if let Some((pc, count)) = self.fallback_guard {
                if self.state.pc() == pc {
                    return Exit::InterpreterFallback { pc, count };
                }
                self.fallback_guard = None;
            }
            if tick_budget == 0 {
                return Exit::Quantum;
            }
            if !self.sync_to_jit() {
                return Exit::HostError;
            }
            // Erase the borrow lifetime: the pointer is cleared
            // before run returns and callbacks only fire inside it.
            self.context.mem = Some(unsafe {
                std::mem::transmute::<*mut (dyn GuestMemory + '_), *mut dyn GuestMemory>(
                    mem as *mut (dyn GuestMemory + '_),
                )
            });
            // Same lifetime erasure as `mem` above.
            self.context.svc_handler = handler.map(|handler| unsafe {
                std::mem::transmute::<*mut SvcHandler<'_>, *mut SvcHandler<'static>>(
                    handler as *mut SvcHandler<'_>,
                )
            });
            if self.svc_inline != self.context.svc_handler.is_some() {
                self.svc_inline = self.context.svc_handler.is_some();
                unsafe { ffi::vitars_dynarmic_set_svc_inline(self.jit, self.svc_inline) }
            }
            self.context.recorded = None;
            self.context.maintenance = None;
            self.context.panicked = false;
            self.context.ticks_remaining = tick_budget;
            self.context.ticks_used = 0;
            let mask = unsafe { ffi::vitars_dynarmic_run(self.jit) };
            self.context.mem = None;
            self.context.svc_handler = None;
            self.ticks_used_total = self
                .ticks_used_total
                .saturating_add(self.context.ticks_used);
            if !self.sync_from_jit() || self.context.panicked {
                return Exit::HostError;
            }
            let exit = decode_halt(
                mask,
                self.context.recorded.take(),
                self.context.maintenance.take(),
            );
            if let Exit::InterpreterFallback { pc, count } = exit {
                self.fallback_guard = Some((pc, count));
            }
            exit
        }
    }

    // Keep MemFault referenced for trait implementors reading docs.
    #[allow(dead_code)]
    fn _fault_type(_: MemFault) {}
}

#[cfg(feature = "dynarmic-runtime")]
pub mod engine;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_state_is_arm_user_mode() {
        let s = CpuState::default();
        assert_eq!(s.pc(), 0);
        assert!(!s.thumb());
        assert_eq!(s.fpscr, 0);
    }

    // The inline exchange carries dispatch lanes only, and
    // landing it back cannot disturb s16-s63.
    #[test]
    fn svc_state_carries_only_dispatch_lanes() {
        assert_eq!(std::mem::size_of::<SvcState>(), 144);
        let mut full = CpuState::default();
        for (i, lane) in full.ext_regs.iter_mut().enumerate() {
            *lane = 0x1000 + i as u32;
        }
        full.regs[0] = 7;
        let mut svc = SvcState::from_cpu(&full);
        assert_eq!(svc.ext_regs[15], 0x100f);
        svc.regs[0] = 8;
        svc.ext_regs[15] = 0xbeef;
        svc.apply_to(&mut full);
        assert_eq!(full.regs[0], 8);
        assert_eq!(full.ext_regs[15], 0xbeef);
        assert_eq!(full.ext_regs[16], 0x1010);
        assert_eq!(full.ext_regs[63], 0x103f);
    }

    #[test]
    fn thumb_bit_round_trips() {
        let mut s = CpuState::default();
        s.cpsr |= 1 << 5;
        assert!(s.thumb());
    }

    #[test]
    fn exception_discriminants_map_by_table() {
        assert_eq!(
            exception_exit(4, 0),
            Exit::Exception {
                pc: 4,
                kind: ExceptionKind::Undefined
            }
        );
        assert_eq!(exception_exit(4, 5), Exit::Hint(HintKind::WaitForInterrupt));
        assert_eq!(
            exception_exit(4, 8),
            Exit::Exception {
                pc: 4,
                kind: ExceptionKind::Breakpoint
            }
        );
        assert_eq!(exception_exit(4, 12), Exit::NoExecute { pc: 4 });
        assert_eq!(exception_exit(4, 9), Exit::Hint(HintKind::Preload));
        assert_eq!(
            exception_exit(4, 99),
            Exit::Exception {
                pc: 4,
                kind: ExceptionKind::Unknown
            }
        );
    }

    struct Mem(Vec<u8>);
    impl Mem {
        fn byte(&self, a: u32) -> Result<u8, MemFault> {
            self.0.get(a as usize).copied().ok_or(MemFault)
        }
    }
    impl GuestMemory for Mem {
        fn read8(&mut self, a: u32) -> Result<u8, MemFault> {
            self.byte(a)
        }
        fn read16(&mut self, a: u32) -> Result<u16, MemFault> {
            Ok(u16::from_le_bytes([self.byte(a)?, self.byte(a + 1)?]))
        }
        fn read32(&mut self, a: u32) -> Result<u32, MemFault> {
            Ok(u32::from_le_bytes([
                self.byte(a)?,
                self.byte(a + 1)?,
                self.byte(a + 2)?,
                self.byte(a + 3)?,
            ]))
        }
        fn read64(&mut self, a: u32) -> Result<u64, MemFault> {
            Ok((self.read32(a)? as u64) | ((self.read32(a + 4)? as u64) << 32))
        }
        fn write8(&mut self, a: u32, v: u8) -> Result<(), MemFault> {
            *self.0.get_mut(a as usize).ok_or(MemFault)? = v;
            Ok(())
        }
        fn write16(&mut self, a: u32, v: u16) -> Result<(), MemFault> {
            for (i, b) in v.to_le_bytes().iter().enumerate() {
                self.write8(a + i as u32, *b)?;
            }
            Ok(())
        }
        fn write32(&mut self, a: u32, v: u32) -> Result<(), MemFault> {
            for (i, b) in v.to_le_bytes().iter().enumerate() {
                self.write8(a + i as u32, *b)?;
            }
            Ok(())
        }
        fn write64(&mut self, a: u32, v: u64) -> Result<(), MemFault> {
            for (i, b) in v.to_le_bytes().iter().enumerate() {
                self.write8(a + i as u32, *b)?;
            }
            Ok(())
        }
        fn read_code32(&mut self, a: u32) -> Option<u32> {
            if a >= 0x1000 {
                None
            } else {
                self.read32(a).ok()
            }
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
    }

    #[test]
    fn memory_contract_is_little_endian_and_unaligned() {
        let mut m = Mem(vec![0u8; 0x2000]);
        m.write32(1, 0x1122_3344).unwrap();
        assert_eq!(m.read8(1), Ok(0x44));
        assert_eq!(m.read16(1), Ok(0x3344));
        assert_eq!(m.read32(1), Ok(0x1122_3344));
        m.write64(3, 0x0102_0304_0506_0708).unwrap();
        assert_eq!(m.read64(3), Ok(0x0102_0304_0506_0708));
        assert_eq!(m.read_code32(0x1000), None);
        assert_eq!(m.write_exclusive32(16, 7, 0), Ok(true));
        assert_eq!(m.write_exclusive32(16, 9, 0), Ok(false));
        assert_eq!(m.read32(16), Ok(7));
        assert_eq!(m.read32(0x2000), Err(MemFault));
    }
    #[cfg(feature = "dynarmic-ffi")]
    #[test]
    fn halt_masks_decode_with_priority() {
        assert_eq!(decode_halt(0, None, None), Exit::Quantum);
        assert_eq!(decode_halt(ffi::HALT_EXTERNAL, None, None), Exit::External);
        assert_eq!(
            decode_halt(ffi::HALT_CACHE_INVALIDATION, None, None),
            Exit::CacheInvalidation
        );
        assert_eq!(
            decode_halt(ffi::HALT_SVC, Some(Exit::Svc { imm: 7 }), None),
            Exit::Svc { imm: 7 }
        );
        // Recorded exit without its bit, and bit without a record,
        // are host errors, never guessed exits.
        assert_eq!(
            decode_halt(0, Some(Exit::Svc { imm: 7 }), None),
            Exit::HostError
        );
        assert_eq!(decode_halt(ffi::HALT_SVC, None, None), Exit::HostError);
        assert_eq!(
            decode_halt(
                ffi::HALT_ERROR | ffi::HALT_SVC,
                Some(Exit::Svc { imm: 7 }),
                None
            ),
            Exit::HostError
        );
        // Pending cache maintenance surfaces only when nothing else
        // exited: an SVC later in the same block is never lost to it.
        assert_eq!(
            decode_halt(ffi::HALT_CACHE_INVALIDATION, None, Some(Some(0x1234))),
            Exit::CacheMaintenance { addr: Some(0x1234) }
        );
        assert_eq!(
            decode_halt(ffi::HALT_CACHE_INVALIDATION, None, Some(None)),
            Exit::CacheMaintenance { addr: None }
        );
        assert_eq!(
            decode_halt(
                ffi::HALT_CACHE_INVALIDATION | ffi::HALT_SVC,
                Some(Exit::Svc { imm: 7 }),
                Some(None)
            ),
            Exit::Svc { imm: 7 }
        );
    }

    #[cfg(feature = "dynarmic-link")]
    #[test]
    fn backend_runs_svc_and_resumes() {
        use super::backend::{DEFAULT_CODE_CACHE, DynarmicBackend, Monitor};
        let monitor = Monitor::new(4).unwrap();
        let mut backend = DynarmicBackend::new(&monitor, DEFAULT_CODE_CACHE, None).unwrap();
        let mut mem = Mem(vec![0u8; 0x2000]);
        mem.write32(0x00, 0xE3A0_0028).unwrap(); // mov r0, #40
        mem.write32(0x04, 0xE280_0002).unwrap(); // add r0, r0, #2
        mem.write32(0x08, 0xEF00_0007).unwrap(); // svc #7
        mem.write32(0x0C, 0xE280_0001).unwrap(); // add r0, r0, #1
        mem.write32(0x10, 0xEF00_0009).unwrap(); // svc #9
        backend.state_mut().regs[15] = 0;
        assert_eq!(backend.run(&mut mem, 1_000_000), Exit::Svc { imm: 7 });
        assert_eq!(backend.state().regs[0], 42);
        // Resume must execute the next instruction exactly once.
        assert_eq!(backend.run(&mut mem, 1_000_000), Exit::Svc { imm: 9 });
        assert_eq!(backend.state().regs[0], 43);
        assert!(backend.ticks_used_total() >= 5);
    }

    #[cfg(feature = "dynarmic-link")]
    #[test]
    fn backend_reset_zeroes_the_tick_total_for_the_next_thread() {
        use super::backend::{DEFAULT_CODE_CACHE, DynarmicBackend, Monitor};
        let monitor = Monitor::new(2).unwrap();
        let mut backend = DynarmicBackend::new(&monitor, DEFAULT_CODE_CACHE, None).unwrap();
        let mut mem = Mem(vec![0u8; 0x2000]);
        mem.write32(0x00, 0xE3A0_0028).unwrap(); // mov r0, #40
        mem.write32(0x04, 0xEF00_0007).unwrap(); // svc #7
        assert_eq!(backend.run(&mut mem, 1_000_000), Exit::Svc { imm: 7 });
        let first = backend.ticks_used_total();
        assert!(first > 0);
        // Pooled reuse: the next guest thread's cumulative counter
        // starts at zero, or the scheduler differences the previous
        // thread's whole life into its first suspend.
        assert!(backend.reset_keep_cache(CpuState::default()));
        assert_eq!(backend.ticks_used_total(), 0);
        assert_eq!(backend.run(&mut mem, 1_000_000), Exit::Svc { imm: 7 });
        assert_eq!(backend.ticks_used_total(), first);
        assert!(backend.reset(CpuState::default()));
        assert_eq!(backend.ticks_used_total(), 0);
    }

    #[cfg(feature = "dynarmic-link")]
    #[test]
    fn backend_inline_svc_continue_and_halt() {
        use super::backend::{DEFAULT_CODE_CACHE, DynarmicBackend, Monitor};
        let monitor = Monitor::new(2).unwrap();
        let mut backend = DynarmicBackend::new(&monitor, DEFAULT_CODE_CACHE, None).unwrap();
        let mut mem = Mem(vec![0u8; 0x2000]);
        mem.write32(0x00, 0xE3A0_0028).unwrap(); // mov r0, #40
        mem.write32(0x04, 0xEF00_0007).unwrap(); // svc #7
        mem.write32(0x08, 0xE280_0001).unwrap(); // add r0, r0, #1
        mem.write32(0x0C, 0xEF00_0009).unwrap(); // svc #9
        // Lanes past the VFP arguments never enter the exchange.
        backend.state_mut().ext_regs[16] = 0x1234;
        backend.state_mut().ext_regs[63] = 0x5678;
        let mut calls = Vec::new();
        let mut handler = |imm: u32, state: &mut SvcState, _mem: &mut dyn GuestMemory| {
            calls.push((imm, state.regs[15]));
            match imm {
                7 => {
                    state.regs[0] += 2;
                    state.ext_regs[0] = 0xABCD;
                    state.ext_regs[15] = 0xDCBA;
                    SvcAction::Continue
                }
                _ => {
                    state.regs[0] += 1000;
                    SvcAction::Halt
                }
            }
        };
        assert_eq!(
            backend.run_with_svc_handler(&mut mem, 1_000_000, &mut handler),
            Exit::Svc { imm: 9 },
            "one run reaches the halting SVC"
        );
        assert_eq!(calls, vec![(7, 0x08), (9, 0x10)], "pc past each SVC");
        assert_eq!(backend.state().regs[0], 1043, "edits applied both ways");
        assert_eq!(backend.state().ext_regs[0], 0xABCD, "ext regs applied");
        assert_eq!(
            backend.state().ext_regs[15],
            0xDCBA,
            "last arg lane applied"
        );
        assert_eq!(backend.state().ext_regs[16], 0x1234, "s16 untouched");
        assert_eq!(backend.state().ext_regs[63], 0x5678, "s63 untouched");
        // No handler: the plain recorded-exit path, unchanged.
        assert!(backend.reset(CpuState::default()));
        assert_eq!(backend.run(&mut mem, 1_000_000), Exit::Svc { imm: 7 });
        assert_eq!(backend.state().regs[0], 40);
        assert_eq!(calls.len(), 2, "handler not called without install");
    }

    #[cfg(feature = "dynarmic-link")]
    #[test]
    fn backend_inline_svc_external_halt_and_panic() {
        use super::backend::{DEFAULT_CODE_CACHE, DynarmicBackend, Monitor};
        let monitor = Monitor::new(2).unwrap();
        let mut backend = DynarmicBackend::new(&monitor, DEFAULT_CODE_CACHE, None).unwrap();
        let mut mem = Mem(vec![0u8; 0x2000]);
        mem.write32(0x00, 0xE3A0_0028).unwrap(); // mov r0, #40
        mem.write32(0x04, 0xEF00_0007).unwrap(); // svc #7
        mem.write32(0x08, 0xE280_0001).unwrap(); // add r0, r0, #1
        mem.write32(0x0C, 0xEF00_0009).unwrap(); // svc #9
        // An external halt raised during dispatch stops the run
        // at the SVC boundary even though the handler continues.
        let handle = backend.handle();
        let mut handler = |_imm: u32, state: &mut SvcState, _mem: &mut dyn GuestMemory| {
            state.regs[0] += 2;
            handle.halt_external();
            SvcAction::Continue
        };
        assert_eq!(
            backend.run_with_svc_handler(&mut mem, 1_000_000, &mut handler),
            Exit::External
        );
        assert_eq!(backend.state().regs[0], 42, "edit applied before halt");
        assert_eq!(backend.state().regs[15], 0x08, "pc past the SVC");
        backend.clear_external_halt();
        assert_eq!(backend.run(&mut mem, 1_000_000), Exit::Svc { imm: 9 });
        assert_eq!(backend.state().regs[0], 43);
        // A panicking handler is a host error, never an unwind
        // through the shim.
        assert!(backend.reset(CpuState::default()));
        let mut handler =
            |_imm: u32, _state: &mut SvcState, _mem: &mut dyn GuestMemory| panic!("handler boom");
        assert_eq!(
            backend.run_with_svc_handler(&mut mem, 1_000_000, &mut handler),
            Exit::HostError
        );
    }

    #[cfg(feature = "dynarmic-link")]
    #[test]
    fn backend_hints_execute_as_nops() {
        use super::backend::{DEFAULT_CODE_CACHE, DynarmicBackend, Monitor};
        let monitor = Monitor::new(2).unwrap();
        let mut backend = DynarmicBackend::new(&monitor, DEFAULT_CODE_CACHE, None).unwrap();
        // ARM: pld [r1]; yield; mov r0, #42; svc #7. One run must
        // reach the SVC: a hooked hint would exit Exit::Hint first.
        let mut mem = Mem(vec![0u8; 0x2000]);
        mem.write32(0x00, 0xF5D1_F000).unwrap(); // pld [r1]
        mem.write32(0x04, 0xE320_F001).unwrap(); // yield
        mem.write32(0x08, 0xE3A0_002A).unwrap(); // mov r0, #42
        mem.write32(0x0C, 0xEF00_0007).unwrap(); // svc #7
        backend.state_mut().regs[1] = 0x100;
        assert_eq!(backend.run(&mut mem, 1_000_000), Exit::Svc { imm: 7 });
        assert_eq!(backend.state().regs[0], 42);
        // Thumb: pld [r1]; yield; movs r0, #43; svc #9.
        let mut mem = Mem(vec![0u8; 0x2000]);
        mem.write16(0x00, 0xF891).unwrap(); // pld [r1], high half
        mem.write16(0x02, 0xF000).unwrap(); // pld [r1], low half
        mem.write16(0x04, 0xBF10).unwrap(); // yield
        mem.write16(0x06, 0x202B).unwrap(); // movs r0, #43
        mem.write16(0x08, 0xDF09).unwrap(); // svc #9
        assert!(backend.reset(CpuState::default()));
        backend.state_mut().cpsr |= 1 << 5;
        backend.state_mut().regs[1] = 0x100;
        assert_eq!(backend.run(&mut mem, 1_000_000), Exit::Svc { imm: 9 });
        assert_eq!(backend.state().regs[0], 43);
    }

    #[cfg(feature = "dynarmic-link")]
    #[test]
    fn backend_memory_fault_and_exclusive() {
        use super::backend::{DEFAULT_CODE_CACHE, DynarmicBackend, Monitor};
        let monitor = Monitor::new(2).unwrap();
        let mut backend = DynarmicBackend::new(&monitor, DEFAULT_CODE_CACHE, None).unwrap();
        let mut mem = Mem(vec![0u8; 0x2000]);
        // ldr r0, [r1] faults; the store and SVC after it must not
        // execute with dummy data.
        mem.write32(0x00, 0xE591_0000).unwrap(); // ldr r0, [r1]
        mem.write32(0x04, 0xE582_0000).unwrap(); // str r0, [r2]
        mem.write32(0x08, 0xEF00_0001).unwrap(); // svc #1
        mem.write32(0x100, 0xDEAD_BEEF).unwrap();
        backend.state_mut().regs[0] = 0x1234;
        backend.state_mut().regs[1] = 0x8000_0000;
        backend.state_mut().regs[2] = 0x100;
        backend.state_mut().regs[15] = 0;
        assert_eq!(
            backend.run(&mut mem, 1_000_000),
            Exit::MemoryFault {
                addr: 0x8000_0000,
                write: false
            }
        );
        assert_eq!(backend.state().regs[0], 0x1234, "fault keeps r0");
        assert_eq!(mem.read32(0x100), Ok(0xDEAD_BEEF), "no dummy store");
        // ldrex r0, [r1]; add r0, r0, #1; strex r2, r0, [r1]; svc #0
        let mut mem = Mem(vec![0u8; 0x2000]);
        mem.write32(0x100, 41).unwrap();
        mem.write32(0x00, 0xE191_0F9F).unwrap(); // ldrex r0, [r1]
        mem.write32(0x04, 0xE280_0001).unwrap(); // add r0, r0, #1
        mem.write32(0x08, 0xE181_2F90).unwrap(); // strex r2, r0, [r1]
        mem.write32(0x0C, 0xEF00_0000).unwrap(); // svc #0
        assert!(backend.reset(CpuState::default()));
        backend.state_mut().regs[1] = 0x100;
        assert_eq!(backend.run(&mut mem, 1_000_000), Exit::Svc { imm: 0 });
        assert_eq!(backend.state().regs[0], 42);
        assert_eq!(backend.state().regs[2], 0, "strex success status");
        assert_eq!(mem.read32(0x100), Ok(42));
    }
    #[cfg(feature = "dynarmic-link")]
    #[test]
    fn backend_cp15_neon_and_cps() {
        use super::backend::{DEFAULT_CODE_CACHE, DynarmicBackend, Monitor};
        let monitor = Monitor::new(2).unwrap();
        let mut backend = DynarmicBackend::new(&monitor, DEFAULT_CODE_CACHE, None).unwrap();
        let mut mem = Mem(vec![0u8; 0x2000]);
        mem.write32(0x00, 0xEE10_0F10).unwrap(); // mrc p15, 0, r0, c0, c0, 0 (MIDR)
        mem.write32(0x04, 0xF292_0604).unwrap(); // vsubhn.s16 d0, q1, q2
        mem.write32(0x08, 0xEF00_0000).unwrap(); // svc #0
        // q1 = s32 lanes [0x00020000, 0xFFFE0000], q2 = [0x00010000, 0x00010000]
        // ext_regs are 64 single lanes: q1 = [4..8], q2 = [8..12].
        backend.state_mut().ext_regs[4] = 0x0002_0000;
        backend.state_mut().ext_regs[5] = 0xFFFE_0000;
        backend.state_mut().ext_regs[8] = 0x0001_0000;
        backend.state_mut().ext_regs[9] = 0x0001_0000;
        assert_eq!(backend.run(&mut mem, 1_000_000), Exit::Svc { imm: 0 });
        assert_eq!(backend.state().regs[0], 0x410F_C090, "MIDR Cortex-A9");
        // d0 s16 lanes: (2-1)=1, (-2-1)=-3 in high halves
        assert_eq!(backend.state().ext_regs[0], 0xFFFD_0001);
        // Unclaimed coprocessor: clean exit, later store must not run.
        let mut mem = Mem(vec![0u8; 0x2000]);
        mem.write32(0x00, 0xEE10_0E10).unwrap(); // mrc p14, 0, r0, c0, c0, 0
        mem.write32(0x04, 0xE582_0000).unwrap(); // str r0, [r2]
        mem.write32(0x100, 0xDEAD_BEEF).unwrap();
        assert!(backend.reset(CpuState::default()));
        backend.state_mut().regs[2] = 0x100;
        assert!(matches!(
            backend.run(&mut mem, 1_000_000),
            Exit::Exception { .. }
        ));
        assert_eq!(
            mem.read32(0x100),
            Ok(0xDEAD_BEEF),
            "no store after coproc exit"
        );
        // CPS must exit cleanly, never abort the host.
        let mut mem = Mem(vec![0u8; 0x2000]);
        mem.write32(0x00, 0xF100_0000).unwrap(); // cps #0
        assert!(backend.reset(CpuState::default()));
        assert!(matches!(
            backend.run(&mut mem, 1_000_000),
            Exit::Exception { .. } | Exit::InterpreterFallback { .. }
        ));
    }

    #[cfg(feature = "dynarmic-link")]
    #[test]
    fn backend_clear_exclusive_and_cache_maintenance() {
        use super::backend::{DEFAULT_CODE_CACHE, DynarmicBackend, Monitor};
        let monitor = Monitor::new(2).unwrap();
        let mut backend = DynarmicBackend::new(&monitor, DEFAULT_CODE_CACHE, None).unwrap();
        let mut mem = Mem(vec![0u8; 0x2000]);
        mem.write32(0x100, 41).unwrap();
        mem.write32(0x00, 0xE191_0F9F).unwrap(); // ldrex r0, [r1]
        mem.write32(0x04, 0xEF00_0000).unwrap(); // svc #0
        mem.write32(0x08, 0xE280_0001).unwrap(); // add r0, r0, #1
        mem.write32(0x0C, 0xE181_2F90).unwrap(); // strex r2, r0, [r1]
        mem.write32(0x10, 0xEF00_0001).unwrap(); // svc #1
        backend.state_mut().regs[1] = 0x100;
        assert_eq!(backend.run(&mut mem, 1_000_000), Exit::Svc { imm: 0 });
        assert_eq!(backend.state().regs[0], 41);
        // The engine clears the monitor at every resume; the strex
        // after it must fail and leave the word alone.
        backend.clear_exclusive();
        assert_eq!(backend.run(&mut mem, 1_000_000), Exit::Svc { imm: 1 });
        assert_eq!(backend.state().regs[2], 1, "strex fails after clear");
        assert_eq!(mem.read32(0x100), Ok(41));
        // CP15 I-cache maintenance exits at the block boundary
        // instead of being ignored: by-address carries the operand,
        // whole-cache carries None.
        let mut mem = Mem(vec![0u8; 0x2000]);
        mem.write32(0x00, 0xEE07_1F35).unwrap(); // mcr p15, 0, r1, c7, c5, 1 (ICIMVAU)
        mem.write32(0x04, 0xEAFF_FFFE).unwrap(); // b .
        mem.write32(0x08, 0xEE07_0F15).unwrap(); // mcr p15, 0, r0, c7, c5, 0 (ICIALLU)
        mem.write32(0x0C, 0xEAFF_FFFE).unwrap(); // b .
        mem.write32(0x10, 0xEE07_0F15).unwrap(); // mcr p15, 0, r0, c7, c5, 0
        mem.write32(0x14, 0xEF00_0005).unwrap(); // svc #5, same block
        mem.write32(0x18, 0xEE07_0F11).unwrap(); // mcr p15, 0, r0, c7, c1, 0 (ICIALLUIS)
        mem.write32(0x1C, 0xEAFF_FFFE).unwrap(); // b .
        mem.write32(0x20, 0xEE07_0FD1).unwrap(); // mcr p15, 0, r0, c7, c1, 6 (BPIALLIS)
        mem.write32(0x24, 0xEAFF_FFFE).unwrap(); // b .
        assert!(backend.reset(CpuState::default()));
        backend.state_mut().regs[1] = 0x1234;
        assert_eq!(
            backend.run(&mut mem, 1_000_000),
            Exit::CacheMaintenance { addr: Some(0x1234) }
        );
        backend.state_mut().regs[15] = 0x08;
        assert_eq!(
            backend.run(&mut mem, 1_000_000),
            Exit::CacheMaintenance { addr: None }
        );
        // An SVC after maintenance in the same block is the exit;
        // the maintenance must not swallow it.
        backend.state_mut().regs[15] = 0x10;
        assert_eq!(backend.run(&mut mem, 1_000_000), Exit::Svc { imm: 5 });
        // Inner-shareable whole-cache forms (c7, c1) exit the same
        // way instead of falling into the ignored-write sink.
        backend.state_mut().regs[15] = 0x18;
        assert_eq!(
            backend.run(&mut mem, 1_000_000),
            Exit::CacheMaintenance { addr: None },
            "ICIALLUIS"
        );
        backend.state_mut().regs[15] = 0x20;
        assert_eq!(
            backend.run(&mut mem, 1_000_000),
            Exit::CacheMaintenance { addr: None },
            "BPIALLIS"
        );
    }

    #[cfg(feature = "dynarmic-link")]
    #[test]
    fn backend_thread_pointer_spellings_alias() {
        use super::backend::{DEFAULT_CODE_CACHE, DynarmicBackend, Monitor};
        let monitor = Monitor::new(2).unwrap();
        let mut backend = DynarmicBackend::new(&monitor, DEFAULT_CODE_CACHE, None).unwrap();
        let mut mem = Mem(vec![0u8; 0x2000]);
        // mrc r1, TPIDRURW; add r3, r1, #0x100; mcr TPIDRURO, r3;
        // mrc r4, TPIDRURW; mcr TPIDRURW, r1; mrc r5, TPIDRURO; svc
        mem.write32(0x00, 0xEE1D_1F50).unwrap();
        mem.write32(0x04, 0xE281_3C01).unwrap();
        mem.write32(0x08, 0xEE0D_3F70).unwrap();
        mem.write32(0x0C, 0xEE1D_4F50).unwrap();
        mem.write32(0x10, 0xEE0D_1F50).unwrap();
        mem.write32(0x14, 0xEE1D_5F70).unwrap();
        mem.write32(0x18, 0xEF00_0000).unwrap();
        backend.state_mut().tpidruro = 0xABCD_E000;
        backend.state_mut().tpidrurw = 0xABCD_E000;
        assert_eq!(backend.run(&mut mem, 1_000_000), Exit::Svc { imm: 0 });
        let state = backend.state();
        assert_eq!(state.regs[1], 0xABCD_E000, "TPIDRURW reads the seeded base");
        assert_eq!(
            state.regs[4], 0xABCD_E100,
            "TPIDRURO write seen via TPIDRURW"
        );
        assert_eq!(
            state.regs[5], 0xABCD_E000,
            "TPIDRURW write seen via TPIDRURO"
        );
        assert_eq!(state.tpidruro, 0xABCD_E000);
        assert_eq!(state.tpidrurw, state.tpidruro, "state fields stay equal");
    }

    #[cfg(feature = "dynarmic-link")]
    #[test]
    fn backend_cp15_csselr_ccsidr_and_sink_storage() {
        use super::backend::{DEFAULT_CODE_CACHE, DynarmicBackend, Monitor};
        let monitor = Monitor::new(2).unwrap();
        let mut backend = DynarmicBackend::new(&monitor, DEFAULT_CODE_CACHE, None).unwrap();
        let mut mem = Mem(vec![0u8; 0x2000]);
        // CSSELR is opc1=2 (opc1=0, c0, c0, 0 is MIDR): write level
        // 1, read it back, then CCSIDR (opc1=1) reports L2 geometry;
        // select level 0 and CCSIDR reports L1 geometry.
        mem.write32(0x00, 0xE3A0_1002).unwrap(); // mov r1, #2 (level 1)
        mem.write32(0x04, 0xEE40_1F10).unwrap(); // mcr p15, 2, r1, c0, c0, 0 (CSSELR)
        mem.write32(0x08, 0xEE50_2F10).unwrap(); // mrc p15, 2, r2, c0, c0, 0 (CSSELR)
        mem.write32(0x0C, 0xEE30_3F10).unwrap(); // mrc p15, 1, r3, c0, c0, 0 (CCSIDR)
        mem.write32(0x10, 0xE3A0_1000).unwrap(); // mov r1, #0 (level 0)
        mem.write32(0x14, 0xEE40_1F10).unwrap(); // mcr CSSELR, r1
        mem.write32(0x18, 0xEE30_4F10).unwrap(); // mrc CCSIDR -> r4
        mem.write32(0x1C, 0xEE10_5F10).unwrap(); // mrc MIDR -> r5 (unchanged)
        // Unmodelled registers keep per-register storage: writing
        // c15, c0, 0 must not alias c15, c0, 1 or the two-word pair.
        mem.write32(0x20, 0xE59F_1078).unwrap(); // ldr r1, [pc, #0x78] -> 0xA0
        mem.write32(0x24, 0xEE0F_1F10).unwrap(); // mcr p15, 0, r1, c15, c0, 0
        mem.write32(0x28, 0xEE1F_6F10).unwrap(); // mrc p15, 0, r6, c15, c0, 0
        mem.write32(0x2C, 0xEE1F_7F30).unwrap(); // mrc p15, 0, r7, c15, c0, 1
        mem.write32(0x30, 0xE59F_A06C).unwrap(); // ldr r10, [pc, #0x6c] -> 0xA4
        mem.write32(0x34, 0xEC4A_1F0F).unwrap(); // mcrr p15, 0, r1, r10, c15
        mem.write32(0x38, 0xEC59_8F0F).unwrap(); // mrrc p15, 0, r8, r9, c15
        mem.write32(0x3C, 0xEF00_0000).unwrap(); // svc #0
        mem.write32(0xA0, 0x1111_2222).unwrap();
        mem.write32(0xA4, 0x3333_4444).unwrap();
        assert_eq!(backend.run(&mut mem, 1_000_000), Exit::Svc { imm: 0 });
        let state = backend.state();
        assert_eq!(state.regs[2], 2, "CSSELR readback");
        assert_eq!(state.regs[3], 0x70FF_E039, "CCSIDR L2 geometry");
        assert_eq!(state.regs[4], 0x701F_E019, "CCSIDR L1 geometry");
        assert_eq!(state.regs[8], 0x1111_2222, "two-word low word");
        assert_eq!(state.regs[9], 0x3333_4444, "two-word high word");
        assert_eq!(state.regs[5], 0x410F_C090, "MIDR not CSSELR storage");
        assert_eq!(state.regs[6], 0x1111_2222, "sink register readback");
        assert_eq!(state.regs[7], 0, "neighbour sink register not aliased");
    }
}
