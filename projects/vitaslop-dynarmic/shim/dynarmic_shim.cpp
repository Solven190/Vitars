// Vitars Dynarmic shim: C ABI over Dynarmic::A32::Jit.
//
// Written for Vitars from the public Dynarmic A32 interface headers.
// Vita3K/VitaSharp are reference only; no code is copied from them.
//
// Safety rules:
// - One Shim per guest thread; never shared, never re-entered.
// - SVC/exception/interpreter callbacks record the exit in Rust and
//   halt the Jit; HLE dispatch happens after Run returns, never
//   reentrantly inside the callback.
// - A shared ExclusiveMonitor is mandatory (Dynarmic dereferences it
//   on LDREX/STREX); it outlives every Jit that uses it.
// - No C++ exception crosses the C ABI; every entry point catches.
// - Page table / fastmem stay disabled in the first experiment so
//   every access goes through the runtime's checked memory model.
// - Unsafe optimizations stay off; arch_version is v7 (Cortex-A9).

#include "dynarmic_shim.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "dynarmic/interface/A32/a32.h"
#include "dynarmic/interface/A32/arch_version.h"
#include "dynarmic/interface/A32/config.h"
#include "dynarmic/interface/A32/coprocessor.h"
#include "dynarmic/interface/exclusive_monitor.h"
#include "dynarmic/interface/halt_reason.h"

namespace {

using Callbacks = VitarsDynarmicCallbacks;
using ShimState = VitarsDynarmicState;

constexpr std::size_t kMinCodeCache = 8u * 1024u * 1024u;
constexpr std::size_t kMaxCodeCache = 128u * 1024u * 1024u;

struct Monitor {
    explicit Monitor(std::size_t count) : inner(count), processor_count(count) {}
    Dynarmic::ExclusiveMonitor inner;
    std::size_t processor_count;
};

// Temporary diagnostic (remove after the abort cause is named):
// every CP15 read, folded process-wide by register identity and
// returned value with first/last sequence and count. Bounded slots
// with an overflow count; the hot path is atomics plus a per-Jit
// last-hit cache, never a lock. Identity packs two/opc1/crn/crm/opc2
// for MRC (bit 15 clear) or two/opc/crm for MRRC (bit 15 set); the
// key adds the returned low word, which is the whole value for MRC
// and both halves for MRRC (both read the same sink word).
constexpr std::size_t kDiagCp15Slots = 48;
struct DiagCp15Slot {
    std::atomic<std::uint64_t> key{0};
    std::atomic<std::uint64_t> value{0};
    std::atomic<std::uint64_t> count{0};
    std::atomic<std::uint64_t> first{0};
    std::atomic<std::uint64_t> last{0};
};
DiagCp15Slot g_diag_cp15[kDiagCp15Slots];
std::atomic<std::uint64_t> g_diag_cp15_seq{0};
std::atomic<std::uint64_t> g_diag_cp15_total{0};
std::atomic<std::uint64_t> g_diag_cp15_overflow{0};

struct DiagCp15Cache {
    std::uint64_t key = 0;
    int slot = -1;
};

// `fold_value` false (the cycle counter, whose value changes every
// read) folds by identity alone and keeps the latest value, so one
// polling register cannot fill every slot.
void DiagCp15Note(DiagCp15Cache& cache, std::uint32_t identity, std::uint64_t value,
                  bool fold_value = true) {
    const std::uint64_t key = (1ull << 63) |
                              (static_cast<std::uint64_t>(identity) << 32) |
                              (fold_value ? static_cast<std::uint32_t>(value) : 0);
    const std::uint64_t seq =
        g_diag_cp15_seq.fetch_add(1, std::memory_order_relaxed) + 1;
    g_diag_cp15_total.fetch_add(1, std::memory_order_relaxed);
    if (cache.slot >= 0 && cache.key == key &&
        g_diag_cp15[cache.slot].key.load(std::memory_order_acquire) == key) {
        auto& slot = g_diag_cp15[cache.slot];
        if (!fold_value) {
            slot.value.store(value, std::memory_order_relaxed);
        }
        slot.count.fetch_add(1, std::memory_order_relaxed);
        slot.last.store(seq, std::memory_order_relaxed);
        return;
    }
    for (std::size_t i = 0; i < kDiagCp15Slots; ++i) {
        auto& slot = g_diag_cp15[i];
        std::uint64_t seen = slot.key.load(std::memory_order_acquire);
        if (seen == key) {
            if (!fold_value) {
                slot.value.store(value, std::memory_order_relaxed);
            }
            slot.count.fetch_add(1, std::memory_order_relaxed);
            slot.last.store(seq, std::memory_order_relaxed);
            cache = {key, static_cast<int>(i)};
            return;
        }
        if (seen == 0 &&
            slot.key.compare_exchange_strong(seen, key, std::memory_order_acq_rel)) {
            slot.value.store(value, std::memory_order_relaxed);
            slot.first.store(seq, std::memory_order_relaxed);
            slot.last.store(seq, std::memory_order_relaxed);
            slot.count.fetch_add(1, std::memory_order_relaxed);
            cache = {key, static_cast<int>(i)};
            return;
        }
        if (slot.key.load(std::memory_order_acquire) == key) {
            if (!fold_value) {
                slot.value.store(value, std::memory_order_relaxed);
            }
            slot.count.fetch_add(1, std::memory_order_relaxed);
            slot.last.store(seq, std::memory_order_relaxed);
            cache = {key, static_cast<int>(i)};
            return;
        }
    }
    g_diag_cp15_overflow.fetch_add(1, std::memory_order_relaxed);
    cache = {0, -1};
}

// CP15 thread-ID registers. TPIDRURW (c13,c0,2) and TPIDRURO
// (c13,c0,3) are ONE register here: the host seeds it with the
// thread's TLS base and guest reads/writes through either spelling
// see the same value. That is the transpiler's model (both spellings
// read/write its per-thread pointer), and guest code relies on it:
// a runtime that writes the pointer through one spelling and reads
// it back through the other must not observe two registers, one of
// them zero. Direct-pointer access compiles to a plain load/store
// of this field, so it must stay at a stable address for the Jit's
// lifetime (the Shim owns this object).
class Cp15 final : public Dynarmic::A32::Coprocessor {
public:
    // Set by the Shim once the Jit exists, like RustCallbacks::jit:
    // cache maintenance invalidates this Jit's compiled code and
    // records the op in Rust for broadcast to other threads.
    Callbacks cb{};
    Dynarmic::A32::Jit* jit = nullptr;
    std::uint32_t thread_ptr = 0;
    std::uint32_t sink = 0;
    std::uint32_t csselr = 0;
    std::uint32_t contextidr = 0;
    std::uint32_t pmcr = 0;
    std::uint32_t pmcntenset = 0;
    std::uint64_t pmccntr = 0;
    std::map<std::uint32_t, std::uint32_t> id_regs;
    DiagCp15Cache diag_cache;
    // Temporary diagnostic read contexts, keyed by identity; the
    // compiled callback reads through `slot` exactly where the
    // direct-pointer form read, so returned values are unchanged.
    struct ReadCtx {
        Cp15* self;
        std::uint32_t identity;
        std::uint32_t* slot;  // nullptr: PMCCNTR counter
    };
    std::map<std::uint32_t, ReadCtx> read_ctxs;

private:
    static std::uint64_t Noop(void*, std::uint32_t, std::uint32_t) { return 0; }
    // Invalidate this Jit's cache directly and record the op in
    // Rust for broadcast to the other threads. A coprocessor
    // callback does not end the compiled block, so the run may
    // execute a few more already-fetched instructions (an SVC
    // among them) before the halt bit stops it at the block
    // boundary; recording this as the run's exit would lose that
    // SVC. Queued invalidation is performed when Run returns, and
    // the recorded-exit path in Rust stays exact.
    static std::uint64_t InvalidateAll(void* user, std::uint32_t, std::uint32_t) {
        auto* self = static_cast<Cp15*>(user);
        self->cb.cache_maintenance(self->cb.user, 0, true);
        if (self->jit != nullptr) {
            self->jit->ClearCache();
        }
        return 0;
    }
    static std::uint64_t InvalidateByAddr(void* user, std::uint32_t addr, std::uint32_t) {
        auto* self = static_cast<Cp15*>(user);
        self->cb.cache_maintenance(self->cb.user, addr, false);
        if (self->jit != nullptr) {
            self->jit->InvalidateCacheRange(addr & ~31u, 32);
        }
        return 0;
    }
    static std::uint64_t ReadOne(void* user, std::uint32_t, std::uint32_t) {
        auto* ctx = static_cast<ReadCtx*>(user);
        std::uint32_t value;
        if (ctx->slot != nullptr) {
            value = *ctx->slot;
        } else {
            ctx->self->pmccntr += 1024;
            value = static_cast<std::uint32_t>(ctx->self->pmccntr);
        }
        DiagCp15Note(ctx->self->diag_cache, ctx->identity, value,
                     ctx->slot != nullptr);
        return value;
    }
    static std::uint64_t ReadTwo(void* user, std::uint32_t, std::uint32_t) {
        auto* ctx = static_cast<ReadCtx*>(user);
        const std::uint64_t value =
            (static_cast<std::uint64_t>(ctx->self->sink) << 32) | ctx->self->sink;
        DiagCp15Note(ctx->self->diag_cache, ctx->identity, value);
        return value;
    }
    Callback ReadCallback(std::uint32_t identity, std::uint32_t* slot, bool two_words) {
        auto& ctx = read_ctxs[identity];
        ctx = ReadCtx{this, identity, slot};
        return Callback{two_words ? &ReadTwo : &ReadOne, &ctx};
    }
    Callback NoopCallback() { return Callback{&Noop, this}; }

public:

    std::optional<Callback> CompileInternalOperation(bool, unsigned, Dynarmic::A32::CoprocReg,
                                                     Dynarmic::A32::CoprocReg,
                                                     Dynarmic::A32::CoprocReg, unsigned) override {
        // Cache/barrier maintenance and other internal ops are no-ops in
        // the flat checked-memory model; never abort the host.
        return NoopCallback();
    }

    CallbackOrAccessOneWord CompileSendOneWord(bool two, unsigned opc1,
                                               Dynarmic::A32::CoprocReg crn,
                                               Dynarmic::A32::CoprocReg crm,
                                               unsigned opc2) override {
        if (!two && opc1 == 0 && crn == Dynarmic::A32::CoprocReg::C13 &&
            crm == Dynarmic::A32::CoprocReg::C0 && (opc2 == 2 || opc2 == 3)) {
            return &thread_ptr;
        }
        if (!two && opc1 == 0 && crn == Dynarmic::A32::CoprocReg::C0 &&
            crm == Dynarmic::A32::CoprocReg::C0 && opc2 == 0) {
            return &csselr;
        }
        if (!two && opc1 == 0 && crn == Dynarmic::A32::CoprocReg::C13 &&
            crm == Dynarmic::A32::CoprocReg::C0 && opc2 == 1) {
            return &contextidr;
        }
        if (!two && opc1 == 0 && crn == Dynarmic::A32::CoprocReg::C9) {
            if (crm == Dynarmic::A32::CoprocReg::C12 && opc2 == 0) return &pmcr;
            if (crm == Dynarmic::A32::CoprocReg::C12 && opc2 == 1) return &pmcntenset;
        }
        // I-cache maintenance (c7, c5, plus the inner-shareable
        // whole-cache forms in c7, c1): the guest is telling every
        // core that code bytes changed, so compiled blocks covering
        // them are stale; a direct-pointer sink would silently keep
        // executing the old code. D-cache and barrier
        // forms (c7, c6/c10/c14) do not affect instruction fetch in
        // the unified checked-memory model and stay ignored below.
        if (!two && opc1 == 0 && crn == Dynarmic::A32::CoprocReg::C7 &&
            (crm == Dynarmic::A32::CoprocReg::C5 ||
             crm == Dynarmic::A32::CoprocReg::C1)) {
            // Whole cache: c7, c5, 0 ICIALLU, 6 BPIALL and the
            // inner-shareable c7, c1, 0 ICIALLUIS, 6 BPIALLIS.
            // c7, c5, 4 CP15ISB is only a local barrier, but the
            // whole-cache drop is stronger and keeps one path.
            // By address: c7, c5, 1 ICIMVAU, 7 BPIMVA, the line
            // containing Rt.
            const bool whole =
                (crm == Dynarmic::A32::CoprocReg::C5 &&
                 (opc2 == 0 || opc2 == 4 || opc2 == 6)) ||
                (crm == Dynarmic::A32::CoprocReg::C1 &&
                 (opc2 == 0 || opc2 == 6));
            if (whole) {
                return Callback{&InvalidateAll, this};
            }
            if (crm == Dynarmic::A32::CoprocReg::C5 &&
                (opc2 == 1 || opc2 == 7)) {
                return Callback{&InvalidateByAddr, this};
            }
        }
        // All other CP15 writes (D-cache ops, barriers, config) are
        // accepted and ignored.
        return &sink;
    }

    CallbackOrAccessTwoWords CompileSendTwoWords(bool, unsigned,
                                                 Dynarmic::A32::CoprocReg) override {
        return std::array<std::uint32_t*, 2>{&sink, &sink};
    }

    CallbackOrAccessOneWord CompileGetOneWord(bool two, unsigned opc1,
                                              Dynarmic::A32::CoprocReg crn,
                                              Dynarmic::A32::CoprocReg crm,
                                              unsigned opc2) override {
        const std::uint32_t identity =
            (two ? 1u << 14 : 0) | (opc1 << 11) |
            (static_cast<std::uint32_t>(crn) << 7) |
            (static_cast<std::uint32_t>(crm) << 3) | opc2;
        if (!two && opc1 == 0 && crn == Dynarmic::A32::CoprocReg::C13 &&
            crm == Dynarmic::A32::CoprocReg::C0) {
            if (opc2 == 2 || opc2 == 3) {
                return ReadCallback(identity, &thread_ptr, false);
            }
            if (opc2 == 1) {
                return ReadCallback(identity, &contextidr, false);
            }
        }
        if (!two && opc1 == 0 && crn == Dynarmic::A32::CoprocReg::C9 &&
            crm == Dynarmic::A32::CoprocReg::C13 && opc2 == 0) {
            return ReadCallback(identity, nullptr, false);  // PMCCNTR
        }
        if (!two && opc1 == 0 && crn == Dynarmic::A32::CoprocReg::C9) {
            if (crm == Dynarmic::A32::CoprocReg::C12 && opc2 == 0) {
                return ReadCallback(identity, &pmcr, false);
            }
            if (crm == Dynarmic::A32::CoprocReg::C12 && opc2 == 1) {
                return ReadCallback(identity, &pmcntenset, false);
            }
        }
        // Constant ID/config registers (Cortex-A9 shaped). Anything not
        // listed reads 0 instead of aborting the host process.
        const std::uint32_t key = (opc1 << 12) |
                                  (static_cast<std::uint32_t>(crn) << 8) |
                                  (static_cast<std::uint32_t>(crm) << 4) | opc2;
        auto& slot = id_regs[key];
        slot = IdRegister(opc1, crn, crm, opc2);
        return ReadCallback(identity, &slot, false);
    }

    CallbackOrAccessTwoWords CompileGetTwoWords(bool two, unsigned opc,
                                                Dynarmic::A32::CoprocReg crm) override {
        const std::uint32_t identity = (1u << 15) | (two ? 1u << 14 : 0) |
                                       (opc << 4) |
                                       static_cast<std::uint32_t>(crm);
        return ReadCallback(identity, &sink, true);
    }

    std::optional<Callback> CompileLoadWords(bool, bool, Dynarmic::A32::CoprocReg,
                                             std::optional<std::uint8_t>) override {
        return NoopCallback();
    }

    std::optional<Callback> CompileStoreWords(bool, bool, Dynarmic::A32::CoprocReg,
                                              std::optional<std::uint8_t>) override {
        return NoopCallback();
    }

private:
    static std::uint32_t IdRegister(unsigned opc1, Dynarmic::A32::CoprocReg crn,
                                    Dynarmic::A32::CoprocReg crm, unsigned opc2) {
        using Reg = Dynarmic::A32::CoprocReg;
        if (opc1 != 0) return 0;
        if (crn == Reg::C0) {
            if (crm == Reg::C0 && opc2 == 0) return 0x410FC090;  // MIDR: Cortex-A9
            if (crm == Reg::C0 && opc2 == 1) return 0x80038003;  // CTR
            if (crm == Reg::C0 && opc2 == 5) return 0x80000000;  // MPIDR
            if (crm == Reg::C1 && opc2 == 0) return 0x00010031;  // ID_PFR0
            if (crm == Reg::C1 && opc2 == 1) return 0x00001011;  // ID_PFR1
            if (crm == Reg::C1 && opc2 == 4) return 0x00100101;  // ID_MMFR0
            if (crm == Reg::C1 && opc2 == 5) return 0x40000000;  // ID_MMFR1
            if (crm == Reg::C1 && opc2 == 6) return 0x01220000;  // ID_MMFR2
            if (crm == Reg::C1 && opc2 == 7) return 0x00000111;  // ID_MMFR3
            if (crm == Reg::C2 && opc2 == 0) return 0x01101110;  // ID_ISAR0
            if (crm == Reg::C2 && opc2 == 1) return 0x13112111;  // ID_ISAR1
            if (crm == Reg::C2 && opc2 == 2) return 0x21232031;  // ID_ISAR2
            if (crm == Reg::C2 && opc2 == 3) return 0x01112131;  // ID_ISAR3
            if (crm == Reg::C2 && opc2 == 4) return 0x00011131;  // ID_ISAR4
        }
        return 0;
    }
};

class RustCallbacks final : public Dynarmic::A32::UserCallbacks {
public:
    explicit RustCallbacks(Callbacks cb) : cb_(cb) {}

    // Set once the Jit exists; callbacks halt through it so Run
    // returns and Rust dispatches the recorded exit.
    Dynarmic::A32::Jit* jit = nullptr;

    std::optional<std::uint32_t> MemoryReadCode(Dynarmic::A32::VAddr vaddr) override {
        std::uint32_t value = 0;
        if (!cb_.read_code32(cb_.user, vaddr, &value)) {
            return std::nullopt;
        }
        return value;
    }
    std::uint8_t MemoryRead8(Dynarmic::A32::VAddr vaddr) override {
        std::uint8_t value = 0;
        if (!cb_.read8(cb_.user, vaddr, &value)) Fault();
        return value;
    }
    std::uint16_t MemoryRead16(Dynarmic::A32::VAddr vaddr) override {
        std::uint16_t value = 0;
        if (!cb_.read16(cb_.user, vaddr, &value)) Fault();
        return value;
    }
    std::uint32_t MemoryRead32(Dynarmic::A32::VAddr vaddr) override {
        std::uint32_t value = 0;
        if (!cb_.read32(cb_.user, vaddr, &value)) Fault();
        return value;
    }
    std::uint64_t MemoryRead64(Dynarmic::A32::VAddr vaddr) override {
        std::uint64_t value = 0;
        if (!cb_.read64(cb_.user, vaddr, &value)) Fault();
        return value;
    }
    void MemoryWrite8(Dynarmic::A32::VAddr vaddr, std::uint8_t value) override {
        if (!cb_.write8(cb_.user, vaddr, value)) Fault();
    }
    void MemoryWrite16(Dynarmic::A32::VAddr vaddr, std::uint16_t value) override {
        if (!cb_.write16(cb_.user, vaddr, value)) Fault();
    }
    void MemoryWrite32(Dynarmic::A32::VAddr vaddr, std::uint32_t value) override {
        if (!cb_.write32(cb_.user, vaddr, value)) Fault();
    }
    void MemoryWrite64(Dynarmic::A32::VAddr vaddr, std::uint64_t value) override {
        if (!cb_.write64(cb_.user, vaddr, value)) Fault();
    }
    bool MemoryWriteExclusive8(Dynarmic::A32::VAddr vaddr, std::uint8_t value,
                               std::uint8_t expected) override {
        bool done = false;
        if (!cb_.write_exclusive8(cb_.user, vaddr, value, expected, &done)) Fault();
        return done;
    }
    bool MemoryWriteExclusive16(Dynarmic::A32::VAddr vaddr, std::uint16_t value,
                                std::uint16_t expected) override {
        bool done = false;
        if (!cb_.write_exclusive16(cb_.user, vaddr, value, expected, &done)) Fault();
        return done;
    }
    bool MemoryWriteExclusive32(Dynarmic::A32::VAddr vaddr, std::uint32_t value,
                                std::uint32_t expected) override {
        bool done = false;
        if (!cb_.write_exclusive32(cb_.user, vaddr, value, expected, &done)) Fault();
        return done;
    }
    bool MemoryWriteExclusive64(Dynarmic::A32::VAddr vaddr, std::uint64_t value,
                                std::uint64_t expected) override {
        bool done = false;
        if (!cb_.write_exclusive64(cb_.user, vaddr, value, expected, &done)) Fault();
        return done;
    }
    void InterpreterFallback(Dynarmic::A32::VAddr pc, std::size_t num_instructions) override {
        cb_.interpreter_fallback(cb_.user, pc, num_instructions);
        Halt(Dynarmic::HaltReason::UserDefined3);
    }
    void CallSVC(std::uint32_t swi) override {
        cb_.call_svc(cb_.user, swi);
        Halt(Dynarmic::HaltReason::UserDefined1);
    }
    void ExceptionRaised(Dynarmic::A32::VAddr pc, Dynarmic::A32::Exception exception) override {
        cb_.exception(cb_.user, pc, static_cast<std::uint32_t>(exception));
        Halt(Dynarmic::HaltReason::UserDefined2);
    }
    void InstructionSynchronizationBarrierRaised() override {
        cb_.instruction_barrier(cb_.user);
        Halt(static_cast<Dynarmic::HaltReason>(VITARS_HALT_ISB));
    }
    void AddTicks(std::uint64_t ticks) override {
        cb_.add_ticks(cb_.user, ticks);
    }
    std::uint64_t GetTicksRemaining() override {
        return cb_.ticks_remaining(cb_.user);
    }

private:
    void Fault() {
        // MemoryAbort is the bit Dynarmic's check_halt_on_memory_access
        // emission tests after the callback; the UserDefined bit keeps
        // the recorded fault distinguishable in the returned mask.
        Halt(static_cast<Dynarmic::HaltReason>(VITARS_HALT_MEMORY_FAULT |
                                               VITARS_HALT_MEMORY_ABORT));
    }
    void Halt(Dynarmic::HaltReason reason) {
        if (jit != nullptr) {
            jit->HaltExecution(reason);
        }
    }

    Callbacks cb_;
};

struct Shim {
    RustCallbacks callbacks;
    std::shared_ptr<Cp15> cp15 = std::make_shared<Cp15>();
    std::unique_ptr<Dynarmic::A32::Jit> jit;

    Shim(Callbacks cb, Monitor& monitor, std::size_t processor_id, std::size_t code_cache_size)
        : callbacks(cb) {
        Dynarmic::A32::UserConfig conf{};
        conf.callbacks = &callbacks;
        conf.processor_id = processor_id;
        conf.global_monitor = &monitor.inner;
        conf.arch_version = Dynarmic::A32::ArchVersion::v7;
        conf.unsafe_optimizations = false;
        // Temporary A/B diagnostic (remove after the abort cause is
        // named): no safe IR/block-linking/RSB optimizations and no
        // hint hook, so PLD and friends execute as in-block NOPs
        // exactly as in the old engine. If the abort moves or
        // vanishes, the fault is in this class; if it is identical,
        // the class is excluded in one run.
        conf.optimizations = Dynarmic::no_optimizations;
        conf.always_little_endian = true;
        conf.enable_cycle_counting = true;
        conf.hook_hint_instructions = false;
        conf.hook_isb = true;
        // Precise data faults over speed in the experiment: check
        // the halt flag after every data access.
        conf.check_halt_on_memory_access = true;
        conf.code_cache_size = code_cache_size;
        conf.coprocessors[15] = cp15;
        // page_table and fastmem_pointer deliberately left unset.
        jit = std::make_unique<Dynarmic::A32::Jit>(conf);
        callbacks.jit = jit.get();
        cp15->cb = cb;
        cp15->jit = jit.get();
    }
};

bool CallbacksComplete(const Callbacks& cb) {
    return cb.read8 && cb.read16 && cb.read32 && cb.read64 && cb.write8 && cb.write16 &&
           cb.write32 && cb.write64 && cb.read_code32 && cb.write_exclusive8 &&
           cb.write_exclusive16 && cb.write_exclusive32 && cb.write_exclusive64 && cb.call_svc &&
           cb.exception && cb.interpreter_fallback && cb.instruction_barrier &&
           cb.cache_maintenance && cb.add_ticks && cb.ticks_remaining;
}

}  // namespace

extern "C" {

void* vitars_dynarmic_monitor_create(std::size_t processor_count) {
    if (processor_count == 0) {
        return nullptr;
    }
    try {
        return new Monitor(processor_count);
    } catch (...) {
        return nullptr;
    }
}

void vitars_dynarmic_monitor_destroy(void* monitor) {
    try { delete static_cast<Monitor*>(monitor); } catch (...) {}
}

void vitars_dynarmic_monitor_clear(void* monitor) {
    auto* m = static_cast<Monitor*>(monitor);
    if (m != nullptr) {
        try {
            m->inner.Clear();
        } catch (...) {
        }
    }
}

void* vitars_dynarmic_create(const Callbacks* callbacks, void* monitor,
                             std::size_t processor_id, std::size_t code_cache_size) {
    auto* m = static_cast<Monitor*>(monitor);
    if (callbacks == nullptr || m == nullptr || !CallbacksComplete(*callbacks) ||
        processor_id >= m->processor_count || code_cache_size < kMinCodeCache ||
        code_cache_size > kMaxCodeCache) {
        return nullptr;
    }
    try {
        return new Shim(*callbacks, *m, processor_id, code_cache_size);
    } catch (...) {
        return nullptr;
    }
}

void vitars_dynarmic_destroy(void* handle) {
    try { delete static_cast<Shim*>(handle); } catch (...) {}
}

std::uint32_t vitars_dynarmic_run(void* handle) {
    auto* shim = static_cast<Shim*>(handle);
    if (shim == nullptr) {
        return VITARS_HALT_ERROR;
    }
    try {
        // Resume contract: recorded-exit bits never block the next
        // run; external halt does until explicitly cleared.
        shim->jit->ClearHalt(static_cast<Dynarmic::HaltReason>(
            VITARS_HALT_SVC | VITARS_HALT_EXCEPTION | VITARS_HALT_INTERPRETER |
            VITARS_HALT_MEMORY_FAULT | VITARS_HALT_MEMORY_ABORT | VITARS_HALT_ISB));
        return static_cast<std::uint32_t>(shim->jit->Run());
    } catch (...) {
        return VITARS_HALT_ERROR;
    }
}

void vitars_dynarmic_halt(void* handle) {
    auto* shim = static_cast<Shim*>(handle);
    if (shim != nullptr) {
        try { shim->jit->HaltExecution(Dynarmic::HaltReason::UserDefined4); } catch (...) {}
    }
}

void vitars_dynarmic_clear_halt(void* handle, std::uint32_t halt_reason) {
    auto* shim = static_cast<Shim*>(handle);
    if (shim != nullptr) {
        try {
            shim->jit->ClearHalt(static_cast<Dynarmic::HaltReason>(halt_reason));
        } catch (...) {
        }
    }
}

void vitars_dynarmic_clear_cache(void* handle) {
    auto* shim = static_cast<Shim*>(handle);
    if (shim != nullptr) {
        try {
            shim->jit->ClearCache();
        } catch (...) {
        }
    }
}

void vitars_dynarmic_invalidate(void* handle, std::uint32_t addr, std::size_t len) {
    auto* shim = static_cast<Shim*>(handle);
    if (shim == nullptr || len == 0) {
        return;
    }
    // Clamp instead of overflowing the 32-bit guest address space.
    const std::uint64_t end = static_cast<std::uint64_t>(addr) + len;
    const std::size_t clamped =
        end > 0x1'0000'0000ull ? static_cast<std::size_t>(0x1'0000'0000ull - addr) : len;
    try {
        shim->jit->InvalidateCacheRange(addr, clamped);
    } catch (...) {
    }
}

void vitars_dynarmic_clear_exclusive(void* handle) {
    auto* shim = static_cast<Shim*>(handle);
    if (shim != nullptr) {
        try {
            shim->jit->ClearExclusiveState();
        } catch (...) {
        }
    }
}

std::size_t vitars_dynarmic_cp15_diag(char* buf, std::size_t len) {
    if (buf == nullptr || len == 0) {
        return 0;
    }
    try {
        struct Entry {
            std::uint64_t first;
            std::string line;
        };
        std::vector<Entry> entries;
        for (auto& slot : g_diag_cp15) {
            const std::uint64_t key = slot.key.load(std::memory_order_acquire);
            if (key == 0) {
                continue;
            }
            const std::uint32_t identity =
                static_cast<std::uint32_t>(key >> 32) & 0xFFFFu;
            const std::uint64_t value = slot.value.load(std::memory_order_relaxed);
            const std::uint64_t count = slot.count.load(std::memory_order_relaxed);
            const std::uint64_t first = slot.first.load(std::memory_order_relaxed);
            const std::uint64_t last = slot.last.load(std::memory_order_relaxed);
            char line[192];
            if (identity & (1u << 15)) {
                std::snprintf(line, sizeof(line),
                              "DIAG cp15 mrrc two=%u opc=%u crm=c%u val=0x%llx "
                              "seq=%llu..%llu x%llu",
                              (identity >> 14) & 1, (identity >> 4) & 0xF,
                              identity & 0xF,
                              static_cast<unsigned long long>(value),
                              static_cast<unsigned long long>(first),
                              static_cast<unsigned long long>(last),
                              static_cast<unsigned long long>(count));
            } else {
                std::snprintf(line, sizeof(line),
                              "DIAG cp15 mrc two=%u opc1=%u crn=c%u crm=c%u "
                              "opc2=%u val=0x%08llx seq=%llu..%llu x%llu",
                              (identity >> 14) & 1, (identity >> 11) & 7,
                              (identity >> 7) & 0xF, (identity >> 3) & 0xF,
                              identity & 7,
                              static_cast<unsigned long long>(value),
                              static_cast<unsigned long long>(first),
                              static_cast<unsigned long long>(last),
                              static_cast<unsigned long long>(count));
            }
            entries.push_back({first, line});
        }
        std::sort(entries.begin(), entries.end(),
                  [](const Entry& a, const Entry& b) { return a.first < b.first; });
        char head[160];
        std::snprintf(head, sizeof(head),
                      "DIAG cp15_reads (process-wide) total=%llu distinct_capped=%zu overflow=%llu cap=%zu",
                      static_cast<unsigned long long>(
                          g_diag_cp15_total.load(std::memory_order_relaxed)),
                      entries.size(),
                      static_cast<unsigned long long>(
                          g_diag_cp15_overflow.load(std::memory_order_relaxed)),
                      kDiagCp15Slots);
        std::string out = head;
        for (const auto& entry : entries) {
            out += '\n';
            out += entry.line;
        }
        const std::size_t written = std::min(len - 1, out.size());
        std::memcpy(buf, out.data(), written);
        buf[written] = '\0';
        return written;
    } catch (...) {
        buf[0] = '\0';
        return 0;
    }
}

bool vitars_dynarmic_get_state(void* handle, ShimState* out) {
    auto* shim = static_cast<Shim*>(handle);
    if (shim == nullptr || out == nullptr) {
        return false;
    }
    try {
        std::memcpy(out->regs, shim->jit->Regs().data(), sizeof(out->regs));
        std::memcpy(out->ext_regs, shim->jit->ExtRegs().data(), sizeof(out->ext_regs));
        out->cpsr = shim->jit->Cpsr();
        out->fpscr = shim->jit->Fpscr();
        // One register, two state fields: both carry it so a state
        // round-trip cannot resurrect a split.
        out->tpidruro = shim->cp15->thread_ptr;
        out->tpidrurw = shim->cp15->thread_ptr;
        return true;
    } catch (...) {
        return false;
    }
}

bool vitars_dynarmic_set_state(void* handle, const ShimState* state) {
    auto* shim = static_cast<Shim*>(handle);
    if (shim == nullptr || state == nullptr) {
        return false;
    }
    try {
        std::memcpy(shim->jit->Regs().data(), state->regs, sizeof(state->regs));
        std::memcpy(shim->jit->ExtRegs().data(), state->ext_regs, sizeof(state->ext_regs));
        // CPSR.E must stay 0 with always_little_endian; mask it out.
        shim->jit->SetCpsr(state->cpsr & ~(1u << 9));
        shim->jit->SetFpscr(state->fpscr);
        // The engine keeps both fields equal; tpidruro is canonical
        // and tpidrurw only speaks when no TLS base was seeded.
        shim->cp15->thread_ptr =
            state->tpidruro != 0 ? state->tpidruro : state->tpidrurw;
        return true;
    } catch (...) {
        return false;
    }
}

bool vitars_dynarmic_reset(void* handle, const ShimState* state, bool clear_cache) {
    auto* shim = static_cast<Shim*>(handle);
    if (shim == nullptr || state == nullptr) {
        return false;
    }
    try {
        shim->jit->ClearHalt(static_cast<Dynarmic::HaltReason>(0xFFFFFFFFu));
        shim->jit->ClearExclusiveState();
        if (clear_cache) {
            shim->jit->ClearCache();
        }
    } catch (...) {
        return false;
    }
    return vitars_dynarmic_set_state(handle, state);
}

}  // extern "C"
