// Vitars Dynarmic shim C ABI. Own interface; no C++ type crosses it.
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Data callbacks return false on guest-memory fault. The shim then
// halts with VITARS_HALT_MEMORY_FAULT and check_halt_on_memory_access
// stops execution at the faulting access, so the guest never
// observes a dummy value. Exclusive callbacks return false only on
// fault; the compare result goes through the out parameter.
typedef struct VitarsDynarmicState VitarsDynarmicState;
typedef struct VitarsDynarmicSvcState VitarsDynarmicSvcState;

// Action a call_svc_inline callback returns: halt the run with
// VITARS_HALT_SVC as call_svc always does, or apply the state it
// edited and keep executing inside the same run.
enum {
    VITARS_SVC_HALT = 0,
    VITARS_SVC_CONTINUE = 1,
};

typedef struct VitarsDynarmicCallbacks {
    void* user;
    bool (*read8)(void*, uint32_t, uint8_t*);
    bool (*read16)(void*, uint32_t, uint16_t*);
    bool (*read32)(void*, uint32_t, uint32_t*);
    bool (*read64)(void*, uint32_t, uint64_t*);
    bool (*write8)(void*, uint32_t, uint8_t);
    bool (*write16)(void*, uint32_t, uint16_t);
    bool (*write32)(void*, uint32_t, uint32_t);
    bool (*write64)(void*, uint32_t, uint64_t);
    bool (*read_code32)(void*, uint32_t, uint32_t*);
    bool (*write_exclusive8)(void*, uint32_t, uint8_t, uint8_t, bool*);
    bool (*write_exclusive16)(void*, uint32_t, uint16_t, uint16_t, bool*);
    bool (*write_exclusive32)(void*, uint32_t, uint32_t, uint32_t, bool*);
    bool (*write_exclusive64)(void*, uint32_t, uint64_t, uint64_t, bool*);
    void (*call_svc)(void*, uint32_t);
    // Optional inline SVC handler, used only while enabled with
    // vitars_dynarmic_set_svc_inline; null or disabled is the
    // call_svc path above, unchanged. The state carries the
    // dispatch registers as the SVC left them (pc past the SVC;
    // see VitarsDynarmicSvcState); the callback edits it in
    // place and the shim applies it back before either
    // continuing or halting, so a halt still reports the
    // edited state.
    uint32_t (*call_svc_inline)(void*, uint32_t, VitarsDynarmicSvcState*);
    void (*exception)(void*, uint32_t, uint32_t);
    void (*interpreter_fallback)(void*, uint32_t, size_t);
    void (*instruction_barrier)(void*);
    // CP15 I-cache maintenance (MCR p15, 0, Rt, c7, c5/c1, *):
    // all=true for whole-cache forms (ICIALLU/BPIALL, CP15ISB, and
    // inner-shareable ICIALLUIS/BPIALLIS), otherwise addr names the
    // line. The shim invalidates this Jit's cache itself (queued,
    // performed when the run returns, halting at the next block
    // boundary); the callback records the op so the caller can
    // broadcast the invalidation to other threads' caches.
    void (*cache_maintenance)(void*, uint32_t addr, bool all);
    void (*add_ticks)(void*, uint64_t);
    uint64_t (*ticks_remaining)(void*);
} VitarsDynarmicCallbacks;

struct VitarsDynarmicState {
    uint32_t regs[16];
    uint32_t ext_regs[64];
    uint32_t cpsr;
    uint32_t fpscr;
    uint32_t tpidruro;
    uint32_t tpidrurw;
};

// The inline SVC exchange: core registers, VFP argument lanes
// s0-s15, and the mode words. Dispatch touches nothing else,
// so s16-s63 never leave the Jit on an import.
struct VitarsDynarmicSvcState {
    uint32_t regs[16];
    uint32_t ext_regs[16];
    uint32_t cpsr;
    uint32_t fpscr;
    uint32_t tpidruro;
    uint32_t tpidrurw;
};

// Halt-reason bits returned by vitars_dynarmic_run. The low bits mirror
// Dynarmic::HaltReason; user bits are assigned by this shim.
enum {
    VITARS_HALT_STEP = 0x00000001u,
    VITARS_HALT_CACHE_INVALIDATION = 0x00000002u,
    VITARS_HALT_MEMORY_ABORT = 0x00000004u,
    VITARS_HALT_SVC = 0x01000000u,
    VITARS_HALT_EXCEPTION = 0x02000000u,
    VITARS_HALT_INTERPRETER = 0x04000000u,
    VITARS_HALT_EXTERNAL = 0x08000000u,
    VITARS_HALT_MEMORY_FAULT = 0x10000000u,
    VITARS_HALT_ISB = 0x20000000u,
    VITARS_HALT_ERROR = 0x80000000u,
};

// A shared exclusive monitor is mandatory: Dynarmic dereferences it on
// LDREX/STREX. Create one per process, destroy it after every Jit.
void* vitars_dynarmic_monitor_create(size_t processor_count);
void vitars_dynarmic_monitor_destroy(void* monitor);
void vitars_dynarmic_monitor_clear(void* monitor);

// code_cache_size must be within [8 MiB, 128 MiB] (arm64 host limit).
// processor_id must be unique and below the monitor processor count.
// page_table is null, or points to 1<<20 entries (one per 4 KiB
// guest page); a null entry falls back to the memory callbacks, a
// non-null entry is the host address of that guest page and must
// stay valid and stable for the Jit's lifetime. Entries may be
// nulled while the Jit exists (compiled code reloads the entry on
// every access). Mapping a previously null page is mechanically
// safe; keeping code pages null is the caller's coherence duty.
void* vitars_dynarmic_create(const VitarsDynarmicCallbacks* callbacks, void* monitor,
                             size_t processor_id, size_t code_cache_size,
                             const uint8_t* const* page_table);
// Thread contract: one run at a time per Jit; destroy, state,
// cache and invalidate calls must not race a run. Only
// vitars_dynarmic_halt may be called from another thread mid-run.
void vitars_dynarmic_destroy(void* jit);
// Clears recorded-exit halt bits (SVC/exception/interpreter/memory
// fault/ISB) before running, so resuming after such an exit
// executes the next instruction. External halt is preserved: a halt
// requested before the run returns VITARS_HALT_EXTERNAL until
// cleared with vitars_dynarmic_clear_halt. Null handle and C++
// failures return VITARS_HALT_ERROR, never a fake quantum expiry.
uint32_t vitars_dynarmic_run(void* jit);
// Enable the call_svc_inline callback for subsequent runs; with
// it disabled (the default) an SVC takes the call_svc path.
// Must not race a run, like the state calls.
void vitars_dynarmic_set_svc_inline(void* jit, bool enabled);
void vitars_dynarmic_halt(void* jit);
void vitars_dynarmic_clear_halt(void* jit, uint32_t halt_reason);
void vitars_dynarmic_clear_cache(void* jit);
void vitars_dynarmic_invalidate(void* jit, uint32_t addr, size_t len);
void vitars_dynarmic_clear_exclusive(void* jit);
bool vitars_dynarmic_get_state(void* jit, VitarsDynarmicState* out);
bool vitars_dynarmic_set_state(void* jit, const VitarsDynarmicState* state);
// Clear every halt bit and exclusive state, optionally the code
// cache, then install state. For Jit reuse across threads.
bool vitars_dynarmic_reset(void* jit, const VitarsDynarmicState* state, bool clear_cache);

#ifdef __cplusplus
}
#endif
