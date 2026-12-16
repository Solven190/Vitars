//! The multi-module linker: several loaded [`Module`]s into one unified program
//! image the engine executes.
//!
//! A real title is not one executable. A game is typically an `eboot.bin` plus
//! several shared libraries (`libc`, `libfios2`, `libsmart`, `libult`, `libface`
//! are common ones), and every one of them links at the same nominal base
//! (`0x8100_0000`) - they
//! overlap completely. To run them together this linker:
//!
//! 1. **Lays them out** at distinct, page-aligned bases in one shared guest
//!    address space, and [`rebase`](vitars_loader::Module::rebase)s each -
//!    applying its SCE relocations so its code and data point at the new base.
//! 2. **Resolves imports.** Each module imports functions by `(library, NID)`.
//!    An import another loaded module *exports* is wired as a [`Redirect`] - a
//!    direct guest-to-guest call, no host round-trip. Everything else is a system
//!    call the host services, wired as an [`Extern`] to a dense import index.
//! 3. **Assembles one image** (every segment blitted at its rebased address) with
//!    every module's entry point recorded for the host to run.
//!
//! The whole set runs in one guest address space with one register file - faithful
//! to the single ARM core the Vita presents - so an inter-module call is an ordinary
//! direct call and shared globals resolve for free.

use std::collections::HashMap;

use vitars_loader::{Extern, Module, Redirect, Segment};

/// Guest base the first module is placed at (every Vita module's nominal link
/// base; the whole unified image begins here).
pub const IMAGE_BASE: u32 = 0x8100_0000;

/// Alignment between consecutive modules in the shared address space. A generous
/// 64 KiB gap keeps module images clearly separated (and page-aligned) so a
/// stray in-bounds decode can never wander from one module into the next.
const MODULE_ALIGN: u32 = 0x1_0000;

/// Bytes reserved above the last module for [`host_var_exports`]. One page; the symbols
/// there are a handful of words.
const HOST_VARS_BYTES: u32 = 0x1000;

/// The DATA symbols a system library exports that a title may import as a VARIABLE, provided
/// by this host because no loaded module carries them. Each is laid out in the image page at
/// `base` and registered under its (library NID, variable NID) so the ordinary fixup loop
/// binds every referencing site to it, exactly as it binds a module's own export.
///
/// * ScePerf `_pLibPerfCaptureFlagPtr` (library `0x447f047d`, variable `0x936a5f31`): the
///   symbol is a POINTER to the performance-capture flag word. An engine reads
///   `*_pLibPerfCaptureFlagPtr` at boot to decide whether to emit capture markers; a device
///   without a capture tool attached reads 0 there. The page holds the pointer word, and the
///   flag word it points at, both in the image. Unresolved, the import's sites hold whatever
///   the image left there and the engine dereferences it - a sports title trapped at frame 0
///   right after that read.
/// * SceLibKernel `__stack_chk_guard` (library `0xcae9ace6`, variable `0x93b8aa67`) and
///   SceLibSsp `sceLibSspStackChkGuard` (library `0x8fa98ef1`, variable `0x1ea375e6`), the
///   guard variable beside the SceLibSsp alias of `__stack_chk_fail`: the
///   stack-protector canary WORD itself (not a pointer). A function built with the stack
///   protector copies it into its frame on entry and compares on exit, calling
///   `__stack_chk_fail` on a mismatch. The device picks a value per boot; any non-zero value
///   held steady for the run is equivalent, so a fixed one keeps runs reproducible. Its low
///   byte is zero, the usual terminator canary that stops a runaway string copy. Unresolved,
///   every protected function reads its canary through whatever the image left in the slot.
fn host_var_exports(image: &mut [u8], base: u32, var_exports: &mut HashMap<(u32, u32), u32>) {
    let off = base.wrapping_sub(IMAGE_BASE) as usize;
    let Some(page) = image.get_mut(off..off + 12) else {
        return;
    };
    let flag_addr = base + 4;
    page[0..4].copy_from_slice(&flag_addr.to_le_bytes());
    page[4..8].copy_from_slice(&0u32.to_le_bytes());
    page[8..12].copy_from_slice(&STACK_CHK_GUARD.to_le_bytes());
    var_exports
        .entry((0x447f_047d, 0x936a_5f31))
        .or_insert(base);
    var_exports
        .entry((0xcae9_ace6, 0x93b8_aa67))
        .or_insert(base + 8);
    var_exports
        .entry((0x8fa9_8ef1, 0x1ea3_75e6))
        .or_insert(base + 8);
}

/// The stack-protector canary [`host_var_exports`] provides (low byte zero, see there).
const STACK_CHK_GUARD: u32 = 0x5e3a_9c00;

/// Base of the poison range unresolved variable imports are bound to: well outside
/// the guest region, so any dereference traps instead of reading garbage.
pub const UNRESOLVED_VAR_POISON_BASE: u32 = 0xE000_0000;

/// The poison address for the `index`-th unresolved variable import. One page per
/// symbol, so a fixup addend (a vtable's +8) stays inside that symbol's page and
/// the faulting address still names the symbol.
pub fn unresolved_var_poison_addr(index: usize) -> u32 {
    UNRESOLVED_VAR_POISON_BASE.wrapping_add((index as u32).wrapping_mul(0x1000))
}

/// Which unresolved variable import a poison address belongs to, as its index into
/// [`LinkedProgram::unresolved_var_imports`], or `None` outside the poison range.
pub fn unresolved_var_poison_index(addr: u32) -> Option<usize> {
    let off = addr.checked_sub(UNRESOLVED_VAR_POISON_BASE)?;
    (off < 0x1000_0000).then_some((off / 0x1000) as usize)
}

/// Total guest memory the unified program runs in (image + heap + stack), matching
/// the order of magnitude of a Vita game partition (the console has 512 MiB of
/// physical LPDDR2, most of which a game may map). Allocations begin above the image
/// (see [`LinkedProgram::alloc_base`]) and the stack descends from the top; the
/// indirect-dispatch address table is appended immediately above this ceiling and is
/// protected by the [`VitaState::galloc`](crate::host_calls::VitaState::galloc) cap. A 3D
/// title can need well over 256 MiB of heap before its first frame.
pub const GUEST_MEM_BYTES: u32 = 0x2000_0000; // 512 MiB

/// A linked program: the combined image plus everything the engine and the host
/// environment need to run it.
pub struct LinkedProgram {
    /// Base guest address of the whole image (== [`IMAGE_BASE`]).
    pub base: u32,
    /// The unified code+data image, byte `i` at guest address `base + i`.
    pub image: Vec<u8>,
    /// Guest memory to provision, in bytes from `base`.
    pub mem_bytes: u32,
    /// Host-import wiring: each module import that no loaded module satisfies,
    /// mapped to a dense host-import index.
    pub externs: Vec<Extern>,
    /// Inter-module wiring: each import satisfied by another module's export,
    /// mapped to that export's address (a direct guest call).
    pub redirects: Vec<Redirect>,
    /// `(library_nid, func_nid)` per dense host-import index, for the host
    /// environment's NID dispatch (parallel to [`externs`](Self::externs)).
    pub imports: Vec<(u32, u32)>,
    /// Each module's `module_start` entry, in load order (shared libraries first,
    /// then the eboot): the host runs these before the main entry so a library's
    /// constructors and TLS run before anything calls into it.
    pub module_inits: Vec<u32>,
    /// The main executable's entry point (the eboot's `module_start`).
    pub main_entry: u32,
    /// Guest address of the main module's `SceProcessParam` (the "PSP2" block that
    /// libc's `module_start` fetches via `sceKernelGetProcessParam` to read the
    /// `SceLibcParam` heap configuration), or 0 if the module carries none.
    pub process_param: u32,
    /// The combined thread-local-storage template: `(init image address,
    /// initialized byte count, full per-thread block size)`. The host gives each
    /// thread its own copy of this block and sets the thread pointer (`TPIDRURO`,
    /// read by `MRC p15,0,Rt,c13,c0,3`) to its base, so `__thread` accesses at
    /// `thread_pointer + offset` land in per-thread memory. The main module's
    /// template sits at offset 0 - the layout its compiled offsets assume - and
    /// every other module's template follows in its own aligned sub-block (see
    /// [`tls_blocks`](Self::tls_blocks)), so a library's TLS can never overlap
    /// the main module's. When only the main module carries TLS this is exactly
    /// its own template, unchanged. `(0, 0, 0)` when no module has TLS.
    pub tls_template: (u32, u32, u32),
    /// Each module's sub-block inside the combined TLS template, main module
    /// first then the rest in load order; only modules with a template appear.
    /// This is the layout a future TLS-variable resolution binds against: a
    /// variable at template offset `k` in module `m` lives at
    /// `thread_pointer + block.offset + k` in each thread.
    pub tls_blocks: Vec<TlsModuleBlock>,
    /// Shape evidence for each entry of [`tls_var_imports`](Self::tls_var_imports),
    /// parallel to it: whether a loaded module exports the variable, where that
    /// export sits inside its module's TLS template, and every referencing
    /// fixup site with its code, addend, and pre-patch word. Recorded so the
    /// import/export shape can be proven from real titles before any site is
    /// bound to a per-thread address; until then every site stays poison-bound.
    pub tls_var_diagnostics: Vec<TlsVarDiagnostic>,
    /// Guest address above the whole image where host allocations may begin.
    pub alloc_base: u32,
    /// Imports that resolved to neither a loaded export nor - as far as the linker
    /// knows - a host handler are still wired as host imports; this records them
    /// for diagnostics (a still-missing NID surfaces here and in the capture).
    pub host_import_count: usize,
    /// Variable (data-symbol) imports no loaded module exported, as `(library_nid,
    /// var_nid)`, deduplicated in first-seen order. Empty on a clean link. Every
    /// referencing site is bound to that symbol's poison address
    /// ([`unresolved_var_poison_addr`] of its index here), so the first guest access
    /// traps at an address that names the missing symbol instead of silently reading
    /// whatever the image left in the slot; a consumer (probe, front-end) should
    /// still surface this list, since a non-empty one means some data table the
    /// guest may read is unbound.
    pub unresolved_var_imports: Vec<(u32, u32)>,
    /// TLS-variable imports, as `(library_nid, var_nid)`, deduplicated in
    /// first-seen order. These are never resolved to a per-thread address here:
    /// every referencing site is poison-bound exactly like an unresolved
    /// variable import (and the pair also appears in
    /// [`unresolved_var_imports`](Self::unresolved_var_imports), so a fault at
    /// the poison address names it), unless the poison knob is off. This list
    /// is the diagnostic record that the title asked for TLS variables at all.
    pub tls_var_imports: Vec<(u32, u32)>,
    /// Function imports wired to the host that the dispatch table has no arm for, as sorted,
    /// deduplicated `(library_nid, func_nid)`. Nothing is wrong until one is CALLED - a title
    /// imports far more than it uses - but when one is, the run stops on it, so this is the
    /// whole list of calls the title could stop on, known before it runs.
    pub unhandled_imports: Vec<(u32, u32)>,
    /// Every module in the finished image, in load order, with the placed addresses
    /// its segments ended up at. The kernel's module queries (`GetModuleInfoByAddr`,
    /// `GetModuleIdByAddr`) answer from this: a guest address maps to whichever
    /// module's segments contain it. Held here because only the linker knows where a
    /// relocatable module was finally placed.
    pub loaded_modules: Vec<LoadedModule>,
}

/// One module's sub-block inside the combined per-thread TLS block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TlsModuleBlock {
    /// Index into [`LinkedProgram::loaded_modules`].
    pub module_index: usize,
    /// Byte offset of this module's template from the thread pointer.
    pub offset: u32,
    /// Full sub-block size (the module's `tls_memsz`).
    pub memsz: u32,
    /// Seedable initialized byte count (validated; 0 when the seed was dropped).
    pub filesz: u32,
}

/// Shape evidence for one TLS-variable import. See
/// [`LinkedProgram::tls_var_diagnostics`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TlsVarDiagnostic {
    pub library_nid: u32,
    pub var_nid: u32,
    /// Index into [`LinkedProgram::loaded_modules`] of the module exporting
    /// this variable, when a loaded module does.
    pub export_module: Option<usize>,
    /// The export address's offset inside its module's TLS template, when it
    /// falls inside that template's `tls_memsz` range. `None` with an
    /// `export_module` means the recorded address points elsewhere - evidence
    /// the address is not a plain template address.
    pub export_template_offset: Option<u32>,
    /// Relocation codes on the referencing fixup sites, sorted and deduplicated.
    pub fixup_codes: Vec<u8>,
    /// Every referencing fixup site, in first-seen order. The site addresses
    /// are the decisive evidence the codes alone cannot give: disassembling
    /// around one shows whether the guest adds the thread pointer to the
    /// materialized value, loads it from a GOT-like slot, or passes the slot
    /// to `__tls_get_addr` - three different bindings.
    pub sites: Vec<TlsVarSite>,
}

/// One referencing site of a TLS-variable import. See [`TlsVarDiagnostic`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TlsVarSite {
    /// Index into [`LinkedProgram::loaded_modules`] of the importing module.
    pub module_index: usize,
    /// Guest address of the fixup site in the linked image.
    pub site: u32,
    /// The site's `R_ARM_*` relocation code.
    pub code: u8,
    /// The code word's signed addend, as `apply_var_fixups` applies it.
    pub addend: i32,
    /// The word at the site before the poison patch overwrote it, when readable: a
    /// pre-filled GOT-like slot (a module id, an offset) is shape evidence a
    /// poison patch would otherwise erase.
    pub original_word: Option<u32>,
}

/// One module as it sits in the linked image: what the kernel reports about it.
#[derive(Clone)]
pub struct LoadedModule {
    /// Module name from `SceModuleInfo` (e.g. `"eboot.bin"`, `"SceLibc"`).
    pub name: String,
    pub module_nid: u32,
    /// `SceModuleInfo::module_start`, carrying the Thumb bit as any ARM function
    /// pointer does.
    pub entry: u32,
    /// `SceModuleInfo::module_stop`, or 0 when the module carries none.
    pub stop_entry: u32,
    /// ARM exception-index / exception-table bounds, or 0 when absent.
    pub exidx_top: u32,
    pub exidx_bottom: u32,
    pub extab_top: u32,
    pub extab_bottom: u32,
    /// This module's TLS template `(init image address, initialized byte count,
    /// full per-thread block size)` as placed; `(0, 0, 0)` when it has none.
    /// Every module's template is instantiated per thread in its own sub-block
    /// (see [`LinkedProgram::tls_blocks`]); this record is what the kernel's
    /// module query reports. `tls_filesz` is the validated seedable length (see
    /// `tls_seed_len`), not the raw header value: a seed outside the image
    /// reports 0.
    pub tls_vaddr: u32,
    pub tls_filesz: u32,
    pub tls_memsz: u32,
    /// The placed segments: `(vaddr, mem_size, file_size, executable, writable)`.
    pub segments: Vec<(u32, u32, u32, bool, bool)>,
}

impl LoadedModule {
    /// Whether `addr` falls inside any of this module's placed segments.
    pub fn contains(&self, addr: u32) -> bool {
        self.segments
            .iter()
            .any(|&(vaddr, mem_size, ..)| addr >= vaddr && addr < vaddr.wrapping_add(mem_size))
    }
}

impl LinkedProgram {
    /// The word at guest address `addr` in the linked image, or `None` outside it.
    fn image_word(&self, addr: u32) -> Option<u32> {
        let off = addr.checked_sub(self.base)? as usize;
        let b = self.image.get(off..off + 4)?;
        Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    /// WHAT THE TITLE ASKS ITS MAIN THREAD TO RUN AT: `(priority, cpu affinity mask)` from
    /// its `SceProcessParam`, each `None` when the title leaves it to the kernel default.
    ///
    /// The block (`size, "PSP2", version, fw, name*, priority*, stacksize*, attr, process
    /// name*, preload*, affinity*, libc param*`) holds POINTERS to the title's
    /// `sceUserMainThreadPriority` / `sceUserMainThreadCpuAffinityMask` variables; Vita3K reads
    /// them the same way and starts the main thread with them. Measured across ten titles
    /// (2026-10-02): eight leave both unset or at the default (`0x10000100` = default
    /// priority, `0x70000` = every user core); a fighting title asks for priority 0x56 and
    /// mask `0x1`.
    ///
    /// # A mask without bits 16..18 is read as its low bits naming the cores
    /// The kernel's masks name user cores in bits 16..18 (`SCE_KERNEL_CPU_MASK_USER_0 =
    /// 0x10000`). That title's `0x1` sets none of them; read as low bits it names core 0, the only
    /// core any reading of it names. That pins the title's main thread to core 0, and every
    /// thread it creates with mask 0 inherits that (see `VitaState::create_thread`).
    pub fn main_thread_request(&self) -> (Option<i32>, Option<i32>) {
        let p = self.process_param;
        if p == 0 || self.image_word(p + 4) != Some(u32::from_le_bytes(*b"PSP2")) {
            return (None, None);
        }
        let deref = |field: u32| -> Option<u32> {
            let ptr = self.image_word(p + field)?;
            if ptr == 0 { None } else { self.image_word(ptr) }
        };
        let priority = deref(0x14).map(|v| crate::host_calls::resolve_priority(v as i32));
        let affinity = deref(0x28).and_then(|m| {
            let m = if m & 0x0007_0000 == 0 {
                (m & 0x7) << 16
            } else {
                m & 0x0007_0000
            };
            (m != 0).then_some(m as i32)
        });
        (priority, affinity)
    }

    /// The unresolved variable import a faulting poison address names, as
    /// `(library_nid, var_nid)`, or `None` when the address is not poison.
    pub fn unresolved_var_at_poison(&self, addr: u32) -> Option<(u32, u32)> {
        self.unresolved_var_imports
            .get(unresolved_var_poison_index(addr)?)
            .copied()
    }
}

/// Round `v` up to a multiple of `align` (a power of two).
fn align_up(v: u32, align: u32) -> u32 {
    (v + align - 1) & !(align - 1)
}

/// The seedable byte count of a module's TLS template: `filesz` clamped to
/// the block size, and dropped to 0 when the init image is not a range
/// inside the linked image. The engine copies the seed out of guest memory
/// at thread instantiation, so a malformed header naming a range outside
/// the image would copy from outside guest memory (a host panic), not seed
/// a block. Dropping the seed leaves the block zeroed; the caller logs it once.
fn tls_seed_len(src: u32, filesz: u32, memsz: u32, image_len: usize) -> u32 {
    let filesz = filesz.min(memsz);
    if filesz == 0 {
        return 0;
    }
    let inside = src
        .checked_sub(IMAGE_BASE)
        .and_then(|off| (off as usize).checked_add(filesz as usize))
        .is_some_and(|end| end <= image_len);
    if inside { filesz } else { 0 }
}

/// Largest combined TLS template the linker will lay out. Real templates are
/// kilobytes; a header claiming more than this is malformed, and honouring it
/// would reserve that much image and per-thread memory on its word alone.
const TLS_COMBINED_MAX_BYTES: u32 = 16 * 1024 * 1024;

/// Lay out the combined per-thread TLS block: the main module (last in load
/// order) at offset 0, then every other module with a template in load order,
/// each 16-byte aligned so a NEON `__thread` variable keeps its alignment.
/// Returns `(module_index, offset, memsz)` per module with a template plus the
/// total block size, or `None` when the total overflows or exceeds
/// [`TLS_COMBINED_MAX_BYTES`] - the caller then falls back to the main
/// module's template alone rather than trusting the headers.
fn tls_layout(modules: &[Module]) -> Option<(Vec<(usize, u32, u32)>, u32)> {
    let Some(main) = modules.len().checked_sub(1) else {
        return Some((Vec::new(), 0));
    };
    let order = std::iter::once(main).chain((0..modules.len()).filter(|&i| i != main));
    let mut blocks = Vec::new();
    let mut total = 0u32;
    for i in order {
        let memsz = modules[i].tls_memsz;
        if memsz == 0 {
            continue;
        }
        let offset = align_up(total, 16);
        total = offset.checked_add(memsz)?;
        if total > TLS_COMBINED_MAX_BYTES {
            return None;
        }
        blocks.push((i, offset, memsz));
    }
    Some((blocks, total))
}

/// The referencing sites on one variable-import fixup blob, mirroring the
/// walk in `apply_var_fixups`. Bounded by the blob's declared length and the
/// image; a malformed blob yields the sites read so far. Diagnostics only:
/// call it before the blob's sites are patched, so each site's original word
/// is the one the title shipped.
fn fixup_sites(
    image: &[u8],
    module_index: usize,
    module_base: u32,
    blob_ptr: u32,
) -> Vec<TlsVarSite> {
    let rd32 = |addr: u32| -> Option<u32> {
        let o = addr.checked_sub(IMAGE_BASE)? as usize;
        image
            .get(o..o + 4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    };
    let mut sites = Vec::new();
    let Some(header) = rd32(blob_ptr) else {
        return sites;
    };
    let byte_len = (header >> 4) as usize;
    let mut entry_addr = blob_ptr.wrapping_add(4);
    let mut remaining = byte_len.saturating_sub(4);
    while remaining >= 8 {
        let (Some(code_word), Some(site_offset)) =
            (rd32(entry_addr), rd32(entry_addr.wrapping_add(4)))
        else {
            break;
        };
        let site = module_base.wrapping_add(site_offset);
        sites.push(TlsVarSite {
            module_index,
            site,
            code: ((code_word >> 8) & 0xFF) as u8,
            addend: (code_word >> 16) as u16 as i16 as i32,
            original_word: rd32(site),
        });
        entry_addr = entry_addr.wrapping_add(8);
        remaining -= 8;
    }
    sites
}

/// Link `modules` (in load order - shared libraries first, the main executable
/// last) into one program image.
///
/// Each module is placed at the next free page-aligned base and relocated there.
/// Returns an error if a relocation code is unsupported or a module is malformed;
/// an unresolved import is *not* an error - it becomes a host import so the run
/// proceeds and the gap is visible in the capture.
pub fn link(mut modules: Vec<Module>) -> Result<LinkedProgram, vitars_loader::Error> {
    // 1. Assign each module a base and relocate it there, in two passes.
    //
    //    A fixed `ET_SCE_EXEC` image (a launch-title eboot) has no relocations and
    //    absolute internal pointers, so it can only load at its native base -
    //    `IMAGE_BASE`. A relocatable `ET_SCE_RELEXEC` library can go anywhere. So
    //    we pin every fixed module at its native base first (reserving those
    //    ranges), then lay the relocatable modules into the free space above. This
    //    keeps the eboot at `0x8100_0000` while its bundled `.suprx` libraries -
    //    which the naive single cursor would have collided onto that same base -
    //    are placed after it.
    let span_of = |m: &Module| m.image_end().wrapping_sub(m.base);
    let mut cursor = IMAGE_BASE;
    for m in modules.iter_mut().filter(|m| !m.relocatable) {
        let native = m.base;
        m.rebase(native)?; // delta 0: validated, no shift of a fixed image
        cursor = cursor.max(align_up(native.wrapping_add(span_of(m)), MODULE_ALIGN));
    }
    for m in modules.iter_mut().filter(|m| m.relocatable) {
        let span = span_of(m);
        m.rebase(cursor)?;
        cursor = align_up(cursor.wrapping_add(span), MODULE_ALIGN);
    }
    // One page above the last module for the DATA symbols a system library exports and no
    // module here provides - see `host_var_exports`. It is part of the image (so the fixups
    // below can bind sites to it) and below `alloc_base` (so the heap never reuses it).
    // WHERE EACH MODULE LANDED, so a guest ADDRESS can be turned back into a MODULE and an
    // OFFSET without a run, a guess or an hour.
    //
    // A profile of the browser worker names its hot blocks `g_<runtime address>`, and the
    // hottest one on a baseball title's gameplay is 12.1% of the whole worker - which is our
    // own emitted wasm and worth reading. Turning `g_83c123b0` into "libc + 0x123b0" needed the
    // rebase delta, and nothing printed it: I guessed a base, disassembled the wrong function,
    // and only caught it because a recorded return address landed MID-INSTRUCTION under the
    // guess. One line makes that a lookup instead.
    for m in modules.iter() {
        tracing::info!(
            target: "vitars::status",
            "link: module {:<20} at {:#010x}..{:#010x} ({} KB){}",
            m.name,
            m.base,
            m.image_end(),
            span_of(m) / 1024,
            if m.relocatable { " (rebased)" } else { " (fixed)" },
        );
    }
    // `VITARS_WHICH_EXPORT=<hex addr>`: WHICH EXPORT IS THIS ADDRESS?
    //
    // The other half of turning a profile's `g_<address>` into something actionable. A worker
    // profile's hot block is an ADDRESS; what decides whether it can be served natively instead
    // of emulated is its NID. Searched over every module's export table, so it also says when an
    // address is INTERNAL (no match) - which is the answer that stops you looking for a NID to
    // intercept.
    if let Ok(v) = crate::knobs::var("VITARS_WHICH_EXPORT")
        && let Ok(want) = u32::from_str_radix(v.trim().trim_start_matches("0x"), 16)
    {
        let mut hit = false;
        for m in modules.iter() {
            for e in &m.exports {
                if e.addr & !1 == want & !1 {
                    hit = true;
                    tracing::warn!(
                        target: "vitars::status",
                        "which export: {:#010x} is {} (nid {:#010x}, library {:#010x}) exported by {} at +{:#x}",
                        want, crate::nid::name(e.func_nid), e.func_nid, e.library_nid, m.name,
                        want.wrapping_sub(m.base),
                    );
                }
            }
        }
        if !hit {
            let owner = modules
                .iter()
                .find(|m| want >= m.base && want < m.image_end());
            // ...and the NEAREST PRECEDING export in the same module, which is the exported
            // function this internal code most likely belongs to. Walking up the call chain one
            // run at a time answers the same question in N runs instead of one; this is a
            // guess, and it is labelled as one, but it is the guess worth checking first.
            let near = owner.and_then(|m| {
                m.exports
                    .iter()
                    .filter(|e| (e.addr & !1) <= (want & !1))
                    .max_by_key(|e| e.addr & !1)
                    .map(|e| (e, m))
            });
            tracing::warn!(
                target: "vitars::status",
                "which export: {:#010x} is NOT an export{} - module-internal code, so it cannot be \
                 intercepted by NID directly. NEAREST PRECEDING export (a guess at the function \
                 it belongs to): {}",
                want,
                match owner {
                    Some(m) => format!(" (inside {} at +{:#x})", m.name, want.wrapping_sub(m.base)),
                    None => " and is in no module".to_string(),
                },
                match near {
                    Some((e, m)) => format!(
                        "{} (nid {:#010x}) at {:#010x} = {}+{:#x}, {:#x} bytes before",
                        crate::nid::name(e.func_nid), e.func_nid, e.addr & !1, m.name,
                        (e.addr & !1).wrapping_sub(m.base), (want & !1).wrapping_sub(e.addr & !1)
                    ),
                    None => "none".to_string(),
                },
            );
        }
    }
    let host_vars = cursor;
    cursor = align_up(cursor.wrapping_add(HOST_VARS_BYTES), MODULE_ALIGN);
    // The combined TLS init image, when more than the main module carries a
    // template: one reserved area holding every module's seed at its sub-block
    // offset, so the host's single template copy seeds the whole per-thread
    // block. With only the main module's template there is nothing to combine
    // and its own init image is used in place, exactly as before.
    let (tls_layout_blocks, tls_total) = match tls_layout(&modules) {
        Some(layout) => layout,
        None => {
            tracing::error!(
                target: "vitars::err",
                "link: combined TLS templates exceed {TLS_COMBINED_MAX_BYTES} bytes; \
                 only the main module's template is instantiated per thread"
            );
            match modules.last() {
                Some(m) if m.tls_memsz != 0 => {
                    (vec![(modules.len() - 1, 0, m.tls_memsz)], m.tls_memsz)
                }
                _ => (Vec::new(), 0),
            }
        }
    };
    let tls_combined = tls_layout_blocks.len() > 1
        || tls_layout_blocks
            .first()
            .is_some_and(|&(i, ..)| i + 1 != modules.len());
    let tls_area = if tls_combined {
        let area = cursor;
        cursor = align_up(cursor.wrapping_add(tls_total), MODULE_ALIGN);
        area
    } else {
        0
    };
    let image_end = cursor;

    // 2. Build the global export table, keyed by (library, NID). A function is
    //    reached across modules by this pair; the address carries the Thumb bit.
    let mut exports: HashMap<(u32, u32), u32> = HashMap::new();
    for m in &modules {
        for e in &m.exports {
            exports.entry((e.library_nid, e.func_nid)).or_insert(e.addr);
        }
    }

    // 3. Assemble the combined image: every segment at its rebased address.
    //
    // The image is allocated DENSE over the whole rebased span, so a module placed far above
    // the last one costs its own gap in real bytes, carried for the entire run. Report the
    // number rather than leaving an out-of-memory to be attributed from a stack trace:
    // MEASURED, one retail title reached 3,155 MB before running a single instruction.
    let image_bytes = image_end.wrapping_sub(IMAGE_BASE) as usize;
    // WARN ONLY WHEN THERE IS SOMETHING TO FIX. The number above is a footprint, and a title
    // whose modules pack tightly has a healthy one - 10.9 MB over 4 modules with 5.9 MB of it in
    // segments is not a defect, and reporting it at `warn` claimed it was
    // [[vitars-a-warning-means-we-owe-a-fix]]. What IS a defect is the GAP: the image is dense
    // over the whole rebased span, so a module placed far above the last one costs its gap in
    // real bytes for the whole run. That is the shape that reached 3,155 MB before a single
    // instruction ran, and it is worth shouting about.
    const GAP_WARN_BYTES: usize = 64 * 1024 * 1024;
    let segment_bytes: usize = modules
        .iter()
        .flat_map(|m| &m.segments)
        .map(|s| s.data.len())
        .sum();
    let gap = image_bytes.saturating_sub(segment_bytes);
    if gap >= GAP_WARN_BYTES {
        tracing::warn!(
            target: "vitars::link",
            "link: image span {:.1} MB over {} modules ({:#x}..{:#x}) holds only {:.1} MB of \
             segments, so {:.1} MB is GAP between rebased modules - allocated dense and \
             held for the whole run",
            image_bytes as f64 / 1e6,
            modules.len(),
            IMAGE_BASE,
            image_end,
            segment_bytes as f64 / 1e6,
            gap as f64 / 1e6,
        );
    } else {
        tracing::info!(
            target: "vitars::status",
            "link: image span {:.1} MB over {} modules ({:#x}..{:#x}), {:.1} MB of it in \
             segments ({:.1} MB gap, under the {} MB that would be a problem)",
            image_bytes as f64 / 1e6,
            modules.len(),
            IMAGE_BASE,
            image_end,
            segment_bytes as f64 / 1e6,
            gap as f64 / 1e6,
            GAP_WARN_BYTES / (1024 * 1024),
        );
    }
    let mut image = vec![0u8; image_bytes];
    for m in &modules {
        for s in &m.segments {
            blit(&mut image, IMAGE_BASE, s);
        }
    }

    // 3b. Resolve variable (data-symbol) imports. Unlike a function import - a
    //     single call stub redirected to the callee - a variable import carries a
    //     fixup blob listing every code/data site that references the symbol. We
    //     bind each site to the exporting module's copy of the variable, exactly as
    //     the SCE loader does. This matters for statically-linked titles that import
    //     the C library's ctype tables (`_Tolotab`/`_Ctype`/`_Touptab`) and stdio
    //     handles as variables: unresolved, `tolower()` reads a garbage table and
    //     every case-folded path (archive names, config keys) comes out corrupt.
    //     Patch the image in place before transpilation so the decoder sees the
    //     resolved immediates.
    let mut var_exports: HashMap<(u32, u32), u32> = modules
        .iter()
        .flat_map(|m| m.var_exports.iter())
        .map(|e| ((e.library_nid, e.var_nid), e.addr))
        .collect();
    // Special case: `__sce_libcparam` (SceLibcParam library 0x5ad9c136, var
    // 0xdf084dfa). A statically-linked SceLibc imports this variable to size and
    // configure its heap (heap size, extension policy, optional malloc replacement),
    // but the main module does not export it through the normal export table - the
    // real kernel resolves it to `SceProcessParam->sce_libcparam`. Mirror that: read
    // the pointer out of the main module's SceProcessParam and register it as the
    // export so the normal fixup loop binds SceLibc's import to the real struct.
    // Unresolved, SceLibc reads a null/garbage param and falls back to a default heap
    // whose layout differs from the title's, which misplaces later allocations.
    if let Some(pp) = modules
        .last()
        .and_then(|m| find_process_param(&image, IMAGE_BASE, m))
    {
        let off = pp.wrapping_sub(IMAGE_BASE) as usize;
        let rd = |o: usize| -> u32 {
            image
                .get(o..o + 4)
                .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .unwrap_or(0)
        };
        let ver = rd(off + 8);
        // v6+ carries the SceLibcParam pointer at +0x28; v5 (and earlier) one word
        // later at +0x2c. Pick whichever slot holds a non-zero in-image pointer.
        let (a, b) = if ver >= 6 {
            (rd(off + 0x28), rd(off + 0x2c))
        } else {
            (rd(off + 0x2c), rd(off + 0x28))
        };
        let libcparam = if a != 0 { a } else { b };
        if libcparam != 0 {
            var_exports
                .entry((0x5ad9_c136, 0xdf08_4dfa))
                .or_insert(libcparam);
        }
    }
    host_var_exports(&mut image, host_vars, &mut var_exports);
    let mut var_fixups_applied = 0u32;
    let mut unresolved_var_imports: Vec<(u32, u32)> = Vec::new();
    // Bind every unresolved variable-import site to a poison address well outside
    // the guest region, so the FIRST guest access of the missing symbol traps loudly
    // at an address naming it (see `unresolved_var_poison_addr`) instead of silently
    // reading whatever the image left in the slot - the silent-corruption class that
    // hid the `_Tolotab`/ctype-table gap for six sessions. A symbol that is imported
    // but never dereferenced costs nothing: materialising its address does not trap,
    // so boot is unaffected by genuinely unused imports. `VITARS_POISON_UNRESOLVED_VARS=0`
    // restores the old unbound sites as an A/B arm.
    let poison_unresolved = !matches!(
        crate::knobs::var("VITARS_POISON_UNRESOLVED_VARS").as_deref(),
        Ok("0")
    );
    for m in &modules {
        for vi in &m.var_imports {
            match var_exports.get(&(vi.library_nid, vi.var_nid)) {
                Some(&sym) => apply_var_fixups(
                    &mut image,
                    m.base,
                    vi.blob_ptr,
                    sym,
                    &mut var_fixups_applied,
                )?,
                None => {
                    let key = (vi.library_nid, vi.var_nid);
                    let index = match unresolved_var_imports.iter().position(|&k| k == key) {
                        Some(i) => i,
                        None => {
                            unresolved_var_imports.push(key);
                            unresolved_var_imports.len() - 1
                        }
                    };
                    if poison_unresolved {
                        apply_var_fixups(
                            &mut image,
                            m.base,
                            vi.blob_ptr,
                            unresolved_var_poison_addr(index),
                            &mut var_fixups_applied,
                        )?;
                    }
                }
            }
        }
    }
    // TLS-variable imports are recorded and poison-bound, never resolved: the
    // per-thread sub-blocks now exist (see `tls_layout`), but what value a
    // referencing site expects - a thread-pointer offset, a GOT entry the
    // loader fills, an absolute address - is not proven from the format, and
    // binding a guessed shape would silently hand threads wrong storage.
    // Poison makes the first real use trap naming the symbol, under the same
    // knob as unresolved variable imports, while the diagnostics below record
    // the export/fixup shape each title actually carries.
    let mut tls_var_exports: HashMap<(u32, u32), (usize, u32)> = HashMap::new();
    for (i, m) in modules.iter().enumerate() {
        for ve in &m.tls_var_exports {
            tls_var_exports
                .entry((ve.library_nid, ve.var_nid))
                .or_insert((i, ve.addr));
        }
    }
    let mut tls_var_imports: Vec<(u32, u32)> = Vec::new();
    let mut tls_var_diagnostics: Vec<TlsVarDiagnostic> = Vec::new();
    for (module_index, m) in modules.iter().enumerate() {
        for vi in &m.tls_var_imports {
            let key = (vi.library_nid, vi.var_nid);
            let diag_index = match tls_var_imports.iter().position(|&k| k == key) {
                Some(i) => i,
                None => {
                    tls_var_imports.push(key);
                    let (export_module, export_template_offset) = match tls_var_exports.get(&key) {
                        Some(&(i, addr)) => {
                            let exporter = &modules[i];
                            let offset = addr
                                .checked_sub(exporter.tls_vaddr)
                                .filter(|&o| o < exporter.tls_memsz);
                            (Some(i), offset)
                        }
                        None => (None, None),
                    };
                    tls_var_diagnostics.push(TlsVarDiagnostic {
                        library_nid: vi.library_nid,
                        var_nid: vi.var_nid,
                        export_module,
                        export_template_offset,
                        fixup_codes: Vec::new(),
                        sites: Vec::new(),
                    });
                    tls_var_diagnostics.len() - 1
                }
            };
            // Record the sites before the poison patch below overwrites them.
            for site in fixup_sites(&image, module_index, m.base, vi.blob_ptr) {
                let diag = &mut tls_var_diagnostics[diag_index];
                if !diag.fixup_codes.contains(&site.code) {
                    diag.fixup_codes.push(site.code);
                }
                diag.sites.push(site);
            }
            let index = match unresolved_var_imports.iter().position(|&k| k == key) {
                Some(i) => i,
                None => {
                    unresolved_var_imports.push(key);
                    unresolved_var_imports.len() - 1
                }
            };
            if poison_unresolved {
                apply_var_fixups(
                    &mut image,
                    m.base,
                    vi.blob_ptr,
                    unresolved_var_poison_addr(index),
                    &mut var_fixups_applied,
                )?;
            }
        }
    }
    if !tls_var_imports.is_empty() {
        eprintln!(
            "link: WARNING {} TLS variable import(s) not resolved{}:",
            tls_var_imports.len(),
            if poison_unresolved {
                " - bound to poison, first access will trap"
            } else {
                " - left unbound by VITARS_POISON_UNRESOLVED_VARS=0"
            },
        );
        for diag in &mut tls_var_diagnostics {
            diag.fixup_codes.sort_unstable();
            let shape = match (diag.export_module, diag.export_template_offset) {
                (Some(i), Some(off)) => {
                    format!(
                        "exported by {} at template offset {off:#x}",
                        modules[i].name
                    )
                }
                (Some(i), None) => format!(
                    "exported by {} but its address is outside that module's TLS template",
                    modules[i].name
                ),
                (None, _) => "no loaded module exports it".to_string(),
            };
            eprintln!(
                "  tls var import: library_nid={:#010x} var_nid={:#010x} ({}); {shape}; \
                 fixup codes {:?}; {} site(s)",
                diag.library_nid,
                diag.var_nid,
                crate::nid::name(diag.var_nid),
                diag.fixup_codes,
                diag.sites.len(),
            );
            // A handful of sites names the shape; a vtable-scale import must
            // not flood the log. The full list stays in the diagnostic.
            for site in diag.sites.iter().take(8) {
                eprintln!(
                    "    site {}+{:#x} code {} addend {} original {}",
                    modules[site.module_index].name,
                    site.site.wrapping_sub(modules[site.module_index].base),
                    site.code,
                    site.addend,
                    match site.original_word {
                        Some(w) => format!("{w:#010x}"),
                        None => "unreadable".to_string(),
                    },
                );
            }
        }
    }
    // Every module's TLS template is instantiated per thread in its own
    // sub-block; say where each library's landed so a thread-pointer offset in
    // a trace can be attributed to a module.
    for &(i, offset, memsz) in &tls_layout_blocks {
        if i + 1 != modules.len() {
            tracing::info!(
                target: "vitars::status",
                "link: module {} TLS template ({} bytes) at thread-pointer offset {:#x}",
                modules[i].name, memsz, offset,
            );
        }
    }
    if !unresolved_var_imports.is_empty() {
        // A missing variable export is a real gap: unlike a function import (which becomes
        // a host stub that traps loudly when CALLED), an unresolved variable would silently
        // leave a garbage pointer/value in the image that reads with no trap. Name each
        // one with the poison address its sites were bound to, so a later fault at that
        // address is already identified in this log. Never fold this to a bare count:
        // a count is the silent failure.
        eprintln!(
            "link: WARNING {} variable import(s) unresolved (no matching export){}:",
            unresolved_var_imports.len(),
            if poison_unresolved {
                " - bound to poison, first access will trap"
            } else {
                " - left unbound by VITARS_POISON_UNRESOLVED_VARS=0"
            },
        );
        for (index, (lib, var)) in unresolved_var_imports.iter().enumerate() {
            eprintln!(
                "  unresolved var import: library_nid={lib:#010x} var_nid={var:#010x} ({}) poison={:#010x}",
                crate::nid::name(*var),
                unresolved_var_poison_addr(index),
            );
        }
    }

    // 4. Resolve every module's imports: an exported one becomes a direct
    //    inter-module redirect, everything else a host import.
    let mut externs = Vec::new();
    let mut redirects = Vec::new();
    let mut imports = Vec::new();
    for m in &modules {
        for imp in &m.imports {
            if let Some(&target) = exports.get(&(imp.library_nid, imp.func_nid)) {
                // The export address carries the Thumb bit (any ARM function
                // pointer does); the engine executes at the even address.
                tracing::debug!(
                    target: "vitars::imports",
                    stub = format_args!("{:#010x}", imp.stub_addr),
                    target = format_args!("{:#010x}", target & !1),
                    nid = format_args!("{:#010x}", imp.func_nid),
                    name = crate::nid::name(imp.func_nid),
                    "intermodule stub"
                );
                redirects.push(Redirect {
                    addr: imp.stub_addr,
                    target: target & !1,
                    thumb: target & 1 == 1,
                });
            } else {
                // The STUB ADDRESS beside the NID, because that is the direction a
                // disassembly asks in: guest code calls `blx 0x817cd35c` and the only
                // question is which kernel function that is. Without it, naming one stub
                // costs a run per guess [[vitars-an-inventory-beats-a-serial-hunt]].
                tracing::debug!(
                    target: "vitars::imports",
                    stub = format_args!("{:#010x}", imp.stub_addr),
                    library = format_args!("{:#010x}", imp.library_nid),
                    nid = format_args!("{:#010x}", imp.func_nid),
                    name = crate::nid::name(imp.func_nid),
                    "import stub"
                );
                externs.push(Extern {
                    addr: imp.stub_addr,
                    import: imports.len() as u32,
                });
                imports.push((imp.library_nid, imp.func_nid));
            }
        }
    }

    // Which host imports we have no NAME for. A function import that no handler covers
    // becomes a stub that hard-fails when CALLED, which is correct but serialises the work:
    // each run reveals exactly one missing NID, so bringing up a title costs one boot per
    // call. The imports are all known HERE, at link time, so the whole list can be reported
    // at once and implemented in one pass.
    //
    // The test is the dispatch table itself (`dispatch_handles`, generated from its arms by
    // build.rs), so this list is exactly the set of imports that reach the `_` arm - not a
    // guess from which NIDs have names.
    let unhandled_imports: Vec<(u32, u32)> = {
        let mut v: Vec<(u32, u32)> = imports
            .iter()
            .copied()
            .filter(|(_, func)| !crate::vita::dispatch_handles(*func))
            .collect();
        v.sort_unstable();
        v.dedup();
        v
    };
    if !unhandled_imports.is_empty() {
        // STATUS, NOT A WARNING, AND THE DISTINCTION IS WHETHER ANYTHING IS OWED.
        //
        // A title IMPORTS far more than it calls. This list is an inventory taken at link
        // time: nothing has gone wrong, and on a title that plays perfectly every entry here
        // is a function it never reaches. What IS owed a fix is an unhandled NID that is
        // actually CALLED - and that is a hard failure with a report of its own naming the one
        // NID that stopped the run, which no reader can miss. Filing the inventory at `warn`
        // put twenty lines in front of a player to describe a risk that had not occurred, and
        // buried the report that would matter if it did.
        tracing::info!(
            target: "vitars::status",
            "link: {} imported function NID(s) have no handler. A call to one is a hard failure \
             that names it; an import that is never called costs nothing. To implement them, \
             look each up in the vitasdk NID db (db/360/*.yml):",
            unhandled_imports.len()
        );
        for (lib, func) in &unhandled_imports {
            tracing::info!(
                target: "vitars::status",
                "  unhandled import: library_nid={lib:#010x} func_nid={func:#010x}"
            );
        }
    }

    // 5. Module inits: every module's entry, in load order. The entry addresses
    //    are even (SCE stores module_start without the Thumb bit).
    let module_inits: Vec<u32> = modules.iter().map(|m| m.entry & !1).collect();

    // The main executable is the last module in load order (the eboot).
    let main_entry = modules.last().map(|m| m.entry & !1).unwrap_or(0);
    let process_param = modules
        .last()
        .and_then(|m| find_process_param(&image, IMAGE_BASE, m))
        .unwrap_or(0);
    // Each module's seedable TLS length, computed once: it drives per-thread
    // seeding and is what the kernel query reports, so both consumers share
    // the one validated value.
    let tls_seed_lens: Vec<u32> = modules
        .iter()
        .map(|m| {
            let len = tls_seed_len(m.tls_vaddr, m.tls_filesz, m.tls_memsz, image.len());
            if len == 0 && m.tls_filesz.min(m.tls_memsz) != 0 {
                tracing::error!(
                    target: "vitars::err",
                    "link: module {} TLS template seed {:#x}+{} is outside the linked \
                     image; seed dropped",
                    m.name,
                    m.tls_vaddr,
                    m.tls_filesz.min(m.tls_memsz),
                );
            }
            len
        })
        .collect();
    let tls_blocks: Vec<TlsModuleBlock> = tls_layout_blocks
        .iter()
        .map(|&(i, offset, memsz)| TlsModuleBlock {
            module_index: i,
            offset,
            memsz,
            filesz: tls_seed_lens[i],
        })
        .collect();
    let tls_template = if tls_combined {
        // Assemble the combined init image in its reserved area: each module's
        // validated seed at its sub-block offset, zeros elsewhere (alignment
        // gaps and `.tbss` tails). The host copies the whole area into each
        // thread's block, so every sub-block starts seeded and private.
        for block in &tls_blocks {
            let len = block.filesz as usize;
            if len == 0 {
                continue;
            }
            let src = (modules[block.module_index].tls_vaddr - IMAGE_BASE) as usize;
            let dst = (tls_area - IMAGE_BASE + block.offset) as usize;
            image.copy_within(src..src + len, dst);
        }
        (tls_area, tls_total, tls_total)
    } else {
        modules
            .last()
            .filter(|m| m.tls_memsz != 0)
            .map(|m| (m.tls_vaddr, *tls_seed_lens.last().unwrap_or(&0), m.tls_memsz))
            .unwrap_or((0, 0, 0))
    };

    if std::env::var("VITARS_DUMP_EXPORTS").is_ok() {
        for (mi, m) in modules.iter().enumerate() {
            eprintln!(
                "  module[{mi}] base={:#x} exports={} var_exports={} var_imports={}",
                m.base,
                m.exports.len(),
                m.var_exports.len(),
                m.var_imports.len()
            );
            for ve in &m.var_exports {
                eprintln!(
                    "    var_export lib={:#010x} nid={:#010x} addr={:#x}",
                    ve.library_nid, ve.var_nid, ve.addr
                );
            }
            // Distinct export library NIDs this module provides.
            let mut libs: Vec<u32> = m.exports.iter().map(|e| e.library_nid).collect();
            libs.sort_unstable();
            libs.dedup();
            eprintln!(
                "    export libs: {:?}",
                libs.iter()
                    .map(|l| format!("{l:#010x}"))
                    .collect::<Vec<_>>()
            );
        }
        // SceProcessParam+0x28 = pointer to SceLibcParam (__sce_libcparam).
        if process_param != 0 {
            let off = process_param.wrapping_sub(IMAGE_BASE) as usize;
            let rd = |o: usize| -> u32 {
                if o + 4 <= image.len() {
                    u32::from_le_bytes([image[o], image[o + 1], image[o + 2], image[o + 3]])
                } else {
                    0
                }
            };
            eprintln!(
                "  process_param={:#x} size={:#x} ver={:#x} libcparam_ptr(+0x28)={:#x} (+0x2c)={:#x}",
                process_param,
                rd(off),
                rd(off + 8),
                rd(off + 0x28),
                rd(off + 0x2c)
            );
        }
    }

    // Snapshot each module's placed identity and segments before the modules are
    // dropped. Taken here, after rebasing, so the addresses are the ones the guest
    // will actually run at.
    let loaded_modules: Vec<LoadedModule> = modules
        .iter()
        .zip(&tls_seed_lens)
        .map(|(m, &tls_filesz)| LoadedModule {
            name: m.name.clone(),
            module_nid: m.module_nid,
            entry: m.entry,
            stop_entry: m.stop_entry,
            exidx_top: m.exidx_top,
            exidx_bottom: m.exidx_bottom,
            extab_top: m.extab_top,
            extab_bottom: m.extab_bottom,
            tls_vaddr: m.tls_vaddr,
            tls_filesz,
            tls_memsz: m.tls_memsz,
            segments: m
                .segments
                .iter()
                .map(|s| {
                    (
                        s.vaddr,
                        s.mem_size,
                        s.data.len() as u32,
                        s.executable,
                        s.writable,
                    )
                })
                .collect(),
        })
        .collect();

    let host_import_count = imports.len();

    Ok(LinkedProgram {
        base: IMAGE_BASE,
        image,
        mem_bytes: GUEST_MEM_BYTES,
        externs,
        redirects,
        imports,
        module_inits,
        main_entry,
        alloc_base: align_up(image_end, MODULE_ALIGN),
        host_import_count,
        process_param,
        tls_template,
        tls_blocks,
        tls_var_diagnostics,
        unresolved_var_imports,
        tls_var_imports,
        unhandled_imports,
        loaded_modules,
    })
}

/// Magic at `SceProcessParam + 4`: the ASCII "PSP2" that identifies the block.
const PROCESS_PARAM_MAGIC: u32 = 0x3250_5350;

/// Locate the main module's `SceProcessParam` in the combined image by its magic.
///
/// The block is a fixed structure the toolchain emits into the main executable's
/// data; `sceKernelGetProcessParam` hands its address to libc so the crt can read
/// the `SceLibcParam` (heap size, malloc replacement). The magic word uniquely
/// identifies it, and the search is confined to this module's own segments (so no
/// unrelated data can collide) and validated by version and a sane size.
fn find_process_param(image: &[u8], image_base: u32, m: &Module) -> Option<u32> {
    for s in &m.segments {
        let off = s.vaddr.wrapping_sub(image_base) as usize;
        let end = (off + s.data.len()).min(image.len());
        let seg = image.get(off..end)?;
        let mut i = 0;
        while i + 0x10 <= seg.len() {
            let magic = u32::from_le_bytes([seg[i + 4], seg[i + 5], seg[i + 6], seg[i + 7]]);
            if magic == PROCESS_PARAM_MAGIC {
                let size = u32::from_le_bytes([seg[i], seg[i + 1], seg[i + 2], seg[i + 3]]);
                let ver = u32::from_le_bytes([seg[i + 8], seg[i + 9], seg[i + 10], seg[i + 11]]);
                // A real block is a small header (0x28..=0x48 bytes) and a known
                // version. The toolchain has emitted several over the years - v6 is
                // the common recent one, but older titles ship v5 (the SceLibcParam
                // pointer sits one word later, which is the guest crt's concern, not
                // ours - we only hand back the block's address). The exact "PSP2"
                // magic, confined to this module's own segments and paired with a sane
                // size, already identifies the block uniquely; the version is a final
                // sanity guard, so accept the whole real range rather than pinning v6.
                if (1..=6).contains(&ver) && (0x28..=0x48).contains(&size) {
                    return Some(image_base + (off + i) as u32);
                }
            }
            i += 4; // the block is word-aligned
        }
    }
    None
}

/// Copy a segment's file-backed bytes into the combined image at its rebased
/// address (the `.bss` tail past `data.len()` stays zero).
///
/// # A SEGMENT THAT DOES NOT FIT IS REPORTED, NOT DROPPED
/// The bounds test used to be a bare `if`, so a segment landing outside the image was skipped
/// in silence and every byte it carried read back as ZERO - which is indistinguishable from
/// `.bss`, from a static the title never initialises, and from a field some later code was
/// meant to fill. That ambiguity cost real time here: a title whose sky renders black reads its
/// colours from a static that nothing ever writes, and "the loader dropped the segment holding
/// its initialiser" had to be ruled out by reasoning because no line anywhere would have said
/// so. The image is sized from the modules' own extents, so this cannot fire on a well-formed
/// title - which is exactly why it must be loud when it does.
fn blit(image: &mut [u8], image_base: u32, seg: &Segment) {
    let off = seg.vaddr.wrapping_sub(image_base) as usize;
    let end = off + seg.data.len();
    if end <= image.len() {
        image[off..end].copy_from_slice(&seg.data);
        return;
    }
    tracing::error!(
        target: "vitars::link",
        vaddr = format_args!("{:#x}", seg.vaddr),
        file_bytes = seg.data.len(),
        image_base = format_args!("{image_base:#x}"),
        image_bytes = image.len(),
        "a module SEGMENT does not fit the combined image and was NOT loaded - everything it \
         carries will read as zero, which looks exactly like uninitialised data. This is a \
         loader defect, not a title defect"
    );
}

/// Whether variable-import fixups apply the code word's addend - see [`apply_var_fixups`].
/// `VITARS_LINK_VAR_ADDEND=0` drops it, as the linker did before 2026-09-28: an A/B arm.
fn var_addend_on() -> bool {
    !matches!(
        crate::knobs::var("VITARS_LINK_VAR_ADDEND").as_deref(),
        Ok("0")
    )
}

/// Apply one variable import's fixup blob, binding every listed site to the
/// resolved symbol address `sym`.
///
/// The blob (at guest address `blob_ptr`, inside `image`) is a `u32` header whose
/// value is `byte_len << 4` (the length, header included), followed by
/// `{ code_word: u32, site_offset: u32 }` entries. `code_word`'s byte 1 is an
/// `R_ARM_*` relocation code; `site_offset` is the fixup site's byte offset from the
/// importing module's link base, so its runtime address is `module_base +
/// site_offset`. Supports the codes Vita variable imports emit: the Thumb
/// `MOVW`/`MOVT` pair that materializes the address in a register (and its ARM-mode
/// twin, codes 43/44, from a title built for ARM state), and `ABS32` for a plain pointer word.
///
/// # THE CODE WORD'S HIGH HALF IS AN ADDEND, AND C++ RTTI DEPENDS ON IT.
/// This read "the addend is always zero for a variable import" and wrote the bare symbol.
/// MEASURED on an action title: 1,747 of its ABS32 sites carry `code_word = 0x00080201` - type 2
/// (`ABS32`) in byte 1, and **8** in the high half. They are `type_info` objects importing
/// SceLibc's `__si_class_type_info` VTABLE: a vptr must point 8 bytes INTO a vtable (past
/// offset-to-top and the type_info pointer), which is exactly the `+ 8`. Without it every
/// virtual call on those `type_info`s ran the slot two before the one asked for, so a
/// `dynamic_cast` of a `GuiPageFlipWidget` to its OWN type returned null and the game stored
/// through it. The MOVW/MOVT sites in the same module carry 0 there, consistently.
fn apply_var_fixups(
    image: &mut [u8],
    module_base: u32,
    blob_ptr: u32,
    sym: u32,
    applied: &mut u32,
) -> Result<(), vitars_loader::Error> {
    use vitars_loader::reloc::code;
    let rd32 = |img: &[u8], addr: u32| -> Option<u32> {
        let o = addr.checked_sub(IMAGE_BASE)? as usize;
        img.get(o..o + 4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    };
    let header =
        rd32(image, blob_ptr).ok_or(vitars_loader::Error::OutOfBounds("var fixup header"))?;
    let byte_len = (header >> 4) as usize;
    if byte_len < 4 {
        return Ok(());
    }
    // Entries begin after the 4-byte header and run to the declared length.
    let mut entry_addr = blob_ptr.wrapping_add(4);
    let mut remaining = byte_len - 4;
    while remaining >= 8 {
        let code_word = rd32(image, entry_addr)
            .ok_or(vitars_loader::Error::OutOfBounds("var fixup entry"))?;
        let site_offset = rd32(image, entry_addr.wrapping_add(4))
            .ok_or(vitars_loader::Error::OutOfBounds("var fixup entry"))?;
        let rcode = ((code_word >> 8) & 0xFF) as u8;
        let site = module_base.wrapping_add(site_offset);
        let off = site.wrapping_sub(IMAGE_BASE) as usize;
        // Signed: a symbol-relative displacement. Only 0 and +8 have been seen.
        // `VITARS_LINK_VAR_ADDEND=0` is the old arm (addend dropped), for A/B only.
        let addend = if var_addend_on() {
            (code_word >> 16) as u16 as i16 as i32
        } else {
            0
        };
        let target = sym.wrapping_add(addend as u32);
        match rcode {
            code::NONE => {}
            code::THM_MOVW_ABS_NC => {
                vitars_loader::patch_thumb_mov(image, off, (target & 0xFFFF) as u16)?
            }
            code::THM_MOVT_ABS => {
                vitars_loader::patch_thumb_mov(image, off, (target >> 16) as u16)?
            }
            code::MOVW_ABS_NC => {
                vitars_loader::patch_arm_mov(image, off, (target & 0xFFFF) as u16)?
            }
            code::MOVT_ABS => vitars_loader::patch_arm_mov(image, off, (target >> 16) as u16)?,
            code::ABS32 | code::TARGET1 => {
                let slot = image
                    .get_mut(off..off + 4)
                    .ok_or(vitars_loader::Error::OutOfBounds("var fixup abs32 site"))?;
                slot.copy_from_slice(&target.to_le_bytes());
            }
            // PC-relative words, mirroring `Module::rebase`: the site's own
            // address is the subtrahend.
            code::REL32 | code::TARGET2 => {
                let slot = image
                    .get_mut(off..off + 4)
                    .ok_or(vitars_loader::Error::OutOfBounds("var fixup rel32 site"))?;
                slot.copy_from_slice(&target.wrapping_sub(site).to_le_bytes());
            }
            code::PREL31 => {
                let slot = image
                    .get_mut(off..off + 4)
                    .ok_or(vitars_loader::Error::OutOfBounds("var fixup prel31 site"))?;
                let old = u32::from_le_bytes([slot[0], slot[1], slot[2], slot[3]]);
                let v = (target.wrapping_sub(site) & 0x7FFF_FFFF) | (old & 0x8000_0000);
                slot.copy_from_slice(&v.to_le_bytes());
            }
            other => return Err(vitars_loader::Error::UnsupportedReloc(other)),
        }
        *applied += 1;
        entry_addr = entry_addr.wrapping_add(8);
        remaining -= 8;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use vitars_package::pipeline::decrypt_container;
    use vitars_package::testfix;
    use vitars_package::vfs::DirVfs;

    /// Load every module from a privately-supplied dump, link them, and check the
    /// structural invariants the whole downstream pipeline depends on. Skips without
    /// the fixture; all assertions are title-independent.
    #[test]
    fn links_fixture_modules() {
        let Some(dir) = testfix::game_dir() else {
            return;
        };
        let game = decrypt_container(&mut DirVfs::new(dir)).expect("decrypt");
        let modules: Vec<Module> = game
            .modules
            .iter()
            .map(|m| vitars_loader::load(&m.elf).expect("load module"))
            .collect();
        let n_modules = modules.len();
        let linked = link(modules).expect("link");

        // Every module got a distinct, non-overlapping, page-aligned base.
        assert_eq!(linked.base, IMAGE_BASE);
        assert_eq!(linked.module_inits.len(), n_modules);
        let mut sorted = linked.module_inits.clone();
        sorted.sort();
        for w in sorted.windows(2) {
            assert!(w[0] != w[1], "two modules share an init address");
        }

        // The inter-module set is real: a game's eboot imports SceLibc /
        // SceLibm / SceLibstdcxx (libc.suprx) and SceFios2 (libfios2.suprx), so a
        // substantial number of imports must resolve to redirects, not host
        // imports. (A real title had 64 such imports across the eboot; other modules
        // add their own cross-references.)
        assert!(
            linked.redirects.len() >= 60,
            "expected many inter-module redirects, got {}",
            linked.redirects.len()
        );

        // Host imports and redirects together cover every module's imports, and
        // the host-import table is consistent with its extern wiring.
        assert_eq!(linked.imports.len(), linked.externs.len());
        assert_eq!(linked.imports.len(), linked.host_import_count);

        // The image spans past the eboot and allocations begin above it.
        assert!(linked.alloc_base > linked.base);
        assert!(linked.image.len() as u32 <= linked.mem_bytes);
    }

    #[test]
    fn poison_addresses_name_their_symbol() {
        assert_eq!(unresolved_var_poison_addr(0), 0xE000_0000);
        assert_eq!(unresolved_var_poison_index(0xE000_0000), Some(0));
        // An addend stays in the symbol's page and still names it.
        assert_eq!(
            unresolved_var_poison_index(unresolved_var_poison_addr(3) + 8),
            Some(3)
        );
        assert_eq!(unresolved_var_poison_index(0x8100_0000), None);
        assert_eq!(unresolved_var_poison_index(0xF000_0000), None);
    }

    #[test]
    fn unresolved_var_sites_bind_to_poison_not_garbage() {
        // One ABS32 fixup site at module_base+0x40, blob at IMAGE_BASE+0x100:
        // header byte_len<<4, then {code_word, site_offset}. Code 2 is ABS32,
        // with the +8 addend a vtable import carries.
        let mut image = vec![0xAAu8; 0x200];
        let put = |image: &mut [u8], at: usize, v: u32| {
            image[at..at + 4].copy_from_slice(&v.to_le_bytes());
        };
        put(&mut image, 0x100, 12 << 4);
        put(&mut image, 0x104, 0x0008_0201);
        put(&mut image, 0x108, 0x40);
        let mut applied = 0;
        apply_var_fixups(
            &mut image,
            IMAGE_BASE,
            IMAGE_BASE + 0x100,
            unresolved_var_poison_addr(1),
            &mut applied,
        )
        .expect("fixup");
        assert_eq!(applied, 1);
        let site = u32::from_le_bytes(image[0x40..0x44].try_into().unwrap());
        assert_eq!(site, unresolved_var_poison_addr(1) + 8);
        assert_eq!(unresolved_var_poison_index(site), Some(1));
    }

    /// REL32/TARGET2 write target-minus-site and PREL31 the same in 31 bits,
    /// preserving the sign bit, mirroring `Module::rebase`.
    #[test]
    fn pc_relative_var_fixups_mirror_rebase() {
        // Three sites at +0x40/+0x44/+0x48, blob at IMAGE_BASE+0x100. The
        // PREL31 site starts with its sign bit set.
        let mut image = vec![0u8; 0x200];
        let put = |image: &mut [u8], at: usize, v: u32| {
            image[at..at + 4].copy_from_slice(&v.to_le_bytes());
        };
        put(&mut image, 0x48, 0x8000_0000);
        put(&mut image, 0x100, 28 << 4);
        // Code 3 is REL32, 41 TARGET2, 42 PREL31; each with a +8 addend.
        for (i, code) in [3u32, 41, 42].iter().enumerate() {
            put(&mut image, 0x104 + i * 8, 0x0008_0001 | (code << 8));
            put(&mut image, 0x108 + i * 8, 0x40 + i as u32 * 4);
        }
        let sym = IMAGE_BASE + 0x180;
        let mut applied = 0;
        apply_var_fixups(&mut image, IMAGE_BASE, IMAGE_BASE + 0x100, sym, &mut applied)
            .expect("fixups");
        assert_eq!(applied, 3);
        let word = |image: &[u8], at: usize| {
            u32::from_le_bytes(image[at..at + 4].try_into().unwrap())
        };
        let target = sym + 8;
        assert_eq!(word(&image, 0x40), target.wrapping_sub(IMAGE_BASE + 0x40));
        assert_eq!(word(&image, 0x44), target.wrapping_sub(IMAGE_BASE + 0x44));
        assert_eq!(
            word(&image, 0x48),
            0x8000_0000 | (target.wrapping_sub(IMAGE_BASE + 0x48) & 0x7fff_ffff)
        );
    }

    /// A synthetic module with one TLS-variable import whose blob holds one
    /// ABS32 site at +0x40, and a TLS template of the given size.
    fn synthetic_module(name: &str, tls_memsz: u32) -> Module {
        let mut data = vec![0u8; 0x1000];
        let put = |data: &mut [u8], at: usize, v: u32| {
            data[at..at + 4].copy_from_slice(&v.to_le_bytes());
        };
        put(&mut data, 0x100, 12 << 4); // blob header
        put(&mut data, 0x104, 0x0000_0201); // ABS32, no addend
        put(&mut data, 0x108, 0x40); // site offset
        Module {
            name: name.to_string(),
            module_nid: 0,
            base: IMAGE_BASE,
            relocatable: true,
            entry: IMAGE_BASE + 1,
            segments: vec![Segment {
                vaddr: IMAGE_BASE,
                mem_size: 0x1000,
                data,
                executable: true,
                writable: false,
            }],
            imports: Vec::new(),
            exports: Vec::new(),
            var_imports: Vec::new(),
            var_exports: Vec::new(),
            tls_var_imports: vec![vitars_loader::TlsVarImport {
                library_nid: 0x2222,
                var_nid: 0xaaa,
                blob_ptr: IMAGE_BASE + 0x100,
            }],
            tls_var_exports: Vec::new(),
            stop_entry: IMAGE_BASE + 0x21,
            exidx_top: IMAGE_BASE + 0x80,
            exidx_bottom: IMAGE_BASE + 0x90,
            extab_top: IMAGE_BASE + 0xa0,
            extab_bottom: IMAGE_BASE + 0xb0,
            relocations: Vec::new(),
            init_pointers: Vec::new(),
            code_pointers: Vec::new(),
            arm_code_pointers: Vec::new(),
            tls_vaddr: if tls_memsz == 0 { 0 } else { IMAGE_BASE + 0x300 },
            tls_filesz: tls_memsz.min(8),
            tls_memsz,
        }
    }

    /// TLS-variable imports dedup by (library, NID) into the diagnostic list,
    /// poison-bind every site (never resolve), and each loaded module carries
    /// its own TLS template and bounds at its placed addresses.
    #[test]
    fn tls_var_imports_dedup_and_poison_bind() {
        let linked = link(vec![
            synthetic_module("lib.suprx", 16),
            synthetic_module("eboot.bin", 32),
        ])
        .expect("link");
        assert_eq!(linked.tls_var_imports, vec![(0x2222, 0xaaa)]);
        assert_eq!(linked.unresolved_var_imports, vec![(0x2222, 0xaaa)]);
        let poison = unresolved_var_poison_addr(0);
        let word = |at: u32| {
            let off = at.wrapping_sub(IMAGE_BASE) as usize;
            u32::from_le_bytes(linked.image[off..off + 4].try_into().unwrap())
        };
        // Both modules' sites name the same poison page.
        assert_eq!(word(linked.loaded_modules[0].segments[0].0 + 0x40), poison);
        assert_eq!(word(linked.loaded_modules[1].segments[0].0 + 0x40), poison);
        // Per-module TLS and bounds ride along, shifted to the placed base.
        let lib = &linked.loaded_modules[0];
        assert_eq!((lib.tls_filesz, lib.tls_memsz), (8, 16));
        assert_eq!(lib.tls_vaddr, lib.segments[0].0 + 0x300);
        assert_eq!(lib.stop_entry, lib.segments[0].0 + 0x21);
        assert_eq!(lib.exidx_top, lib.segments[0].0 + 0x80);
        assert_eq!(lib.extab_bottom, lib.segments[0].0 + 0xb0);
        let main = &linked.loaded_modules[1];
        assert_eq!(main.tls_memsz, 32);
        assert_eq!(
            linked.tls_template.2, 48,
            "combined block holds both templates"
        );
        assert_eq!(
            linked.tls_blocks,
            vec![
                TlsModuleBlock {
                    module_index: 1,
                    offset: 0,
                    memsz: 32,
                    filesz: 8
                },
                TlsModuleBlock {
                    module_index: 0,
                    offset: 32,
                    memsz: 16,
                    filesz: 8
                },
            ],
            "main at offset 0, library in its own sub-block after it"
        );
    }

    /// A main-module TLS seed naming a range outside the linked image is
    /// dropped, not copied from outside guest memory; the block size stays.
    #[test]
    fn tls_seed_outside_the_image_is_dropped() {
        let mut main = synthetic_module("eboot.bin", 32);
        main.tls_vaddr = IMAGE_BASE + 0x4000_0000;
        let linked = link(vec![main]).expect("link");
        assert_eq!(linked.tls_template.1, 0, "seed dropped");
        assert_eq!(linked.tls_template.2, 32, "block size kept");
        assert_eq!(linked.loaded_modules[0].tls_filesz, 0);
    }

    /// A library's TLS template gets its own seeded sub-block after the main
    /// module's, so the two cannot overlap in a thread's block.
    #[test]
    fn library_tls_template_gets_its_own_seeded_sub_block() {
        let mut lib = synthetic_module("lib.suprx", 16);
        lib.segments[0].data[0x300] = 0x11;
        let mut main = synthetic_module("eboot.bin", 32);
        main.segments[0].data[0x300] = 0x22;
        let linked = link(vec![lib, main]).expect("link");
        assert_eq!(
            linked.tls_template.2, 48,
            "combined block holds main (32) plus library (16)"
        );
        let seed = |off: u32| {
            let at = (linked.tls_template.0 + off).wrapping_sub(IMAGE_BASE) as usize;
            linked.image[at]
        };
        assert_eq!(seed(0), 0x22, "main seed at offset 0");
        assert_eq!(seed(32), 0x11, "library seed in its own sub-block");
    }

    /// With only the main module carrying TLS, the template is its own init
    /// image in place - the combined area is not built.
    #[test]
    fn main_only_tls_template_is_unchanged() {
        let linked = link(vec![
            synthetic_module("lib.suprx", 0),
            synthetic_module("eboot.bin", 32),
        ])
        .expect("link");
        let main = &linked.loaded_modules[1];
        assert_eq!(linked.tls_template, (main.tls_vaddr, 8, 32));
        assert_eq!(linked.tls_blocks.len(), 1);
        assert_eq!(linked.tls_blocks[0].module_index, 1);
        assert_eq!(linked.tls_blocks[0].offset, 0);
    }

    /// A library template with no main template still gets a seeded block;
    /// two libraries get aligned, non-overlapping sub-blocks in load order.
    #[test]
    fn library_only_tls_templates_get_aligned_sub_blocks() {
        let mut lib_a = synthetic_module("a.suprx", 20);
        lib_a.segments[0].data[0x300] = 0xaa;
        let mut lib_b = synthetic_module("b.suprx", 16);
        lib_b.segments[0].data[0x300] = 0xbb;
        let linked = link(vec![lib_a, lib_b, synthetic_module("eboot.bin", 0)]).expect("link");
        // a at 0 (20 bytes), b aligned up to 32, total 48.
        assert_eq!(linked.tls_template.2, 48);
        let offsets: Vec<(usize, u32)> = linked
            .tls_blocks
            .iter()
            .map(|b| (b.module_index, b.offset))
            .collect();
        assert_eq!(offsets, vec![(0, 0), (1, 32)]);
        let seed = |off: u32| {
            let at = (linked.tls_template.0 + off).wrapping_sub(IMAGE_BASE) as usize;
            linked.image[at]
        };
        assert_eq!(seed(0), 0xaa);
        assert_eq!(seed(32), 0xbb);
        assert!(
            linked.alloc_base >= linked.tls_template.0 + 48,
            "heap allocations start above the combined init image"
        );
    }

    /// A library seed naming a range outside the image is dropped from its
    /// sub-block (left zero) without disturbing the main seed.
    #[test]
    fn library_tls_seed_outside_the_image_is_dropped() {
        let mut lib = synthetic_module("lib.suprx", 16);
        lib.tls_vaddr = IMAGE_BASE + 0x4000_0000;
        let mut main = synthetic_module("eboot.bin", 32);
        main.segments[0].data[0x300] = 0x22;
        let linked = link(vec![lib, main]).expect("link");
        assert_eq!(linked.tls_blocks[1].filesz, 0, "library seed dropped");
        let at = (linked.tls_template.0).wrapping_sub(IMAGE_BASE) as usize;
        assert_eq!(linked.image[at], 0x22, "main seed intact");
        assert_eq!(linked.image[at + 32], 0, "library sub-block zeroed");
    }

    /// Templates whose combined size is implausible fall back to the main
    /// module's alone instead of reserving the claimed memory.
    #[test]
    fn oversized_combined_tls_falls_back_to_main() {
        let linked = link(vec![
            synthetic_module("lib.suprx", TLS_COMBINED_MAX_BYTES),
            synthetic_module("eboot.bin", 32),
        ])
        .expect("link");
        assert_eq!(linked.tls_template.2, 32);
        assert_eq!(linked.tls_blocks.len(), 1);
        assert_eq!(linked.tls_blocks[0].module_index, 1);
    }

    /// TLS-variable diagnostics record the export shape: which module exports
    /// the variable, where inside its template, and every referencing site
    /// with its code, addend, and pre-patch word - while the site itself
    /// stays poison-bound.
    #[test]
    fn tls_var_diagnostics_record_export_shape() {
        let mut lib = synthetic_module("lib.suprx", 16);
        lib.tls_var_exports = vec![vitars_loader::TlsVarExport {
            library_nid: 0x2222,
            var_nid: 0xaaa,
            addr: IMAGE_BASE + 0x304,
        }];
        let mut main = synthetic_module("eboot.bin", 32);
        // The eboot's site carries a +8 addend and a pre-filled word, the
        // shape evidence a poison patch would otherwise erase.
        main.segments[0].data[0x104..0x108].copy_from_slice(&0x0008_0201u32.to_le_bytes());
        main.segments[0].data[0x40..0x44].copy_from_slice(&0x1234_5678u32.to_le_bytes());
        let linked = link(vec![lib, main]).expect("link");
        assert_eq!(linked.tls_var_diagnostics.len(), 1);
        let diag = &linked.tls_var_diagnostics[0];
        assert_eq!(diag.export_module, Some(0));
        assert_eq!(diag.export_template_offset, Some(4));
        assert_eq!(diag.fixup_codes, vec![2], "the ABS32 site code");
        assert_eq!(diag.sites.len(), 2, "one site per importing module");
        assert_eq!(diag.sites[0].module_index, 0);
        assert_eq!(diag.sites[0].addend, 0);
        assert_eq!(diag.sites[0].original_word, Some(0));
        assert_eq!(diag.sites[1].module_index, 1);
        assert_eq!(
            diag.sites[1].site,
            linked.loaded_modules[1].segments[0].0 + 0x40
        );
        assert_eq!(diag.sites[1].code, 2);
        assert_eq!(diag.sites[1].addend, 8);
        assert_eq!(diag.sites[1].original_word, Some(0x1234_5678));
        // Still poison-bound (plus the site's addend), not resolved.
        let off = (linked.loaded_modules[1].segments[0].0 + 0x40).wrapping_sub(IMAGE_BASE) as usize;
        let site = u32::from_le_bytes(linked.image[off..off + 4].try_into().unwrap());
        assert_eq!(site, unresolved_var_poison_addr(0) + 8);
    }

    /// An export address outside its module's template, and an import nobody
    /// exports, are both recorded as such.
    #[test]
    fn tls_var_diagnostics_record_unmatched_shapes() {
        let mut lib = synthetic_module("lib.suprx", 16);
        lib.tls_var_exports = vec![vitars_loader::TlsVarExport {
            library_nid: 0x2222,
            var_nid: 0xaaa,
            addr: IMAGE_BASE + 0x800,
        }];
        let linked = link(vec![lib, synthetic_module("eboot.bin", 32)]).expect("link");
        let diag = &linked.tls_var_diagnostics[0];
        assert_eq!(diag.export_module, Some(0));
        assert_eq!(diag.export_template_offset, None);

        let linked = link(vec![synthetic_module("eboot.bin", 32)]).expect("link");
        let diag = &linked.tls_var_diagnostics[0];
        assert_eq!(diag.export_module, None);
        assert_eq!(diag.export_template_offset, None);
    }

    /// The SceLibSsp guard variable binds to the same canary word as
    /// `__stack_chk_guard`, so a title importing either spelling reads the
    /// one steady terminator canary.
    #[test]
    fn libssp_guard_binds_to_the_canary_word() {
        let mut image = vec![0u8; 0x1000];
        let mut exports = HashMap::new();
        host_var_exports(&mut image, IMAGE_BASE, &mut exports);
        let plain = exports[&(0xcae9_ace6, 0x93b8_aa67)];
        let libssp = exports[&(0x8fa9_8ef1, 0x1ea3_75e6)];
        assert_eq!(libssp, plain);
        let off = (plain - IMAGE_BASE) as usize;
        let word = u32::from_le_bytes(image[off..off + 4].try_into().unwrap());
        assert_eq!(word, STACK_CHK_GUARD);
        assert_ne!(word, 0);
        assert_eq!(word & 0xff, 0);
    }
}
