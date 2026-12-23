// Vitars Dynarmic shim: C ABI over Dynarmic::A32::Jit.
//
// Written for Vitars from the public Dynarmic A32 interface headers.
// Vita3K/VitaSharp are reference only; no code is copied from them.
//
// Safety rules:
// - One Shim per guest thread; never shared, never re-entered.
// - SVC/exception/interpreter callbacks record the exit in Rust and
//   halt the Jit; HLE dispatch happens after Run returns. The one
//   exception is the opt-in inline SVC handler: it dispatches a
//   Continue import inside the callback and execution resumes in
//   the same run, so a frame of imports pays one JIT exit, not one
//   per import. Guest registers live in state memory during
//   CallSVC (the host call spills them), which is what makes
//   editing them there exact.
// - A shared ExclusiveMonitor is mandatory (Dynarmic dereferences it
//   on LDREX/STREX); it outlives every Jit that uses it.
// - No C++ exception crosses the C ABI; every entry point catches.
// - The page table maps whole guest data pages for inline access;
//   code pages and everything outside the guest region stay null
//   and fall back to the runtime's checked memory callbacks, so
//   code-page write tracking and precise faults are preserved.
//   Fastmem stays disabled.
// - Unsafe optimizations stay off; arch_version is v7 (Cortex-A9).

#include "dynarmic_shim.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <map>
#include <optional>
#include <utility>

#include "dynarmic/interface/A32/a32.h"
#include "dynarmic/interface/A32/arch_version.h"
#include "dynarmic/interface/A32/config.h"
#include "dynarmic/interface/A32/coprocessor.h"
#include "dynarmic/interface/exclusive_monitor.h"
#include "dynarmic/interface/halt_reason.h"

namespace {

using Callbacks = VitarsDynarmicCallbacks;
using ShimState = VitarsDynarmicState;
using SvcState = VitarsDynarmicSvcState;

constexpr std::size_t kMinCodeCache = 8u * 1024u * 1024u;
constexpr std::size_t kMaxCodeCache = 128u * 1024u * 1024u;

struct Monitor {
    explicit Monitor(std::size_t count) : inner(count), processor_count(count) {}
    Dynarmic::ExclusiveMonitor inner;
    std::size_t processor_count;
};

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
    std::uint32_t csselr = 0;
    std::uint32_t contextidr = 0;
    std::uint32_t pmcr = 0;
    std::uint32_t pmcntenset = 0;
    std::uint64_t pmccntr = 0;
    std::map<std::uint32_t, std::uint32_t> id_regs;
    // Per-register storage for unmodelled CP15 registers: each
    // encoding keeps its own value instead of aliasing one sink.
    std::map<std::uint32_t, std::uint32_t> sink_regs;

    std::uint32_t* SinkSlot(std::uint32_t key) { return &sink_regs[key]; }
    static std::uint32_t OneWordKey(bool two, unsigned opc1,
                                    Dynarmic::A32::CoprocReg crn,
                                    Dynarmic::A32::CoprocReg crm, unsigned opc2) {
        return (static_cast<std::uint32_t>(two) << 20) | (opc1 << 16) |
               (static_cast<std::uint32_t>(crn) << 8) |
               (static_cast<std::uint32_t>(crm) << 4) | opc2;
    }
    static std::uint32_t TwoWordKey(bool two, unsigned opc,
                                    Dynarmic::A32::CoprocReg crm, unsigned word) {
        return 0x8000'0000u | (static_cast<std::uint32_t>(two) << 16) |
               (opc << 8) | (static_cast<std::uint32_t>(crm) << 1) | word;
    }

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
    static std::uint64_t ReadCcsidr(void* user, std::uint32_t, std::uint32_t) {
        // Geometry follows the CSSELR level: L1 32 KiB 4-way,
        // L2 512 KiB 8-way, 32-byte lines (Cortex-A9 shaped).
        const auto* self = static_cast<Cp15*>(user);
        switch ((self->csselr >> 1) & 0x7) {
        case 0:
            return 0x701F'E019;
        case 1:
            return 0x70FF'E039;
        default:
            return 0;
        }
    }
    static std::uint64_t ReadCounter(void* user, std::uint32_t, std::uint32_t) {
        auto* self = static_cast<Cp15*>(user);
        self->pmccntr += 1024;
        return static_cast<std::uint32_t>(self->pmccntr);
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
        if (!two && opc1 == 2 && crn == Dynarmic::A32::CoprocReg::C0 &&
            crm == Dynarmic::A32::CoprocReg::C0 && opc2 == 0) {
            return &csselr;  // CSSELR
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
        // accepted into per-register storage.
        return SinkSlot(OneWordKey(two, opc1, crn, crm, opc2));
    }

    CallbackOrAccessTwoWords CompileSendTwoWords(bool two, unsigned opc,
                                                 Dynarmic::A32::CoprocReg crm) override {
        return std::array<std::uint32_t*, 2>{SinkSlot(TwoWordKey(two, opc, crm, 0)),
                                             SinkSlot(TwoWordKey(two, opc, crm, 1))};
    }

    CallbackOrAccessOneWord CompileGetOneWord(bool two, unsigned opc1,
                                              Dynarmic::A32::CoprocReg crn,
                                              Dynarmic::A32::CoprocReg crm,
                                              unsigned opc2) override {
        if (!two && opc1 == 0 && crn == Dynarmic::A32::CoprocReg::C13 &&
            crm == Dynarmic::A32::CoprocReg::C0) {
            if (opc2 == 2 || opc2 == 3) {
                return &thread_ptr;
            }
            if (opc2 == 1) {
                return &contextidr;
            }
        }
        if (!two && opc1 == 0 && crn == Dynarmic::A32::CoprocReg::C9 &&
            crm == Dynarmic::A32::CoprocReg::C13 && opc2 == 0) {
            return Callback{&ReadCounter, this};  // PMCCNTR
        }
        if (!two && opc1 == 0 && crn == Dynarmic::A32::CoprocReg::C9) {
            if (crm == Dynarmic::A32::CoprocReg::C12 && opc2 == 0) return &pmcr;
            if (crm == Dynarmic::A32::CoprocReg::C12 && opc2 == 1) return &pmcntenset;
        }
        if (!two && opc1 == 2 && crn == Dynarmic::A32::CoprocReg::C0 &&
            crm == Dynarmic::A32::CoprocReg::C0 && opc2 == 0) {
            return &csselr;  // CSSELR readback
        }
        if (!two && opc1 == 1 && crn == Dynarmic::A32::CoprocReg::C0 &&
            crm == Dynarmic::A32::CoprocReg::C0 && opc2 == 0) {
            return Callback{&ReadCcsidr, this};  // CCSIDR
        }
        // Constant ID/config registers (Cortex-A9 shaped) read their
        // constant; anything else reads back its own stored value
        // (0 until written) instead of aborting the host process.
        const std::uint32_t id = IdRegister(opc1, crn, crm, opc2);
        if (id != 0) {
            const std::uint32_t key = (opc1 << 12) |
                                      (static_cast<std::uint32_t>(crn) << 8) |
                                      (static_cast<std::uint32_t>(crm) << 4) | opc2;
            auto& slot = id_regs[key];
            slot = id;
            return &slot;
        }
        return SinkSlot(OneWordKey(two, opc1, crn, crm, opc2));
    }

    CallbackOrAccessTwoWords CompileGetTwoWords(bool two, unsigned opc,
                                                Dynarmic::A32::CoprocReg crm) override {
        return std::array<std::uint32_t*, 2>{SinkSlot(TwoWordKey(two, opc, crm, 0)),
                                             SinkSlot(TwoWordKey(two, opc, crm, 1))};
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

// State exchange shared by get/set_state and the inline SVC
// handler, so the three can never disagree on the layout or the
// thread-pointer rule.
void ReadState(Dynarmic::A32::Jit* jit, const Cp15* cp15, ShimState* out) {
    std::memcpy(out->regs, jit->Regs().data(), sizeof(out->regs));
    std::memcpy(out->ext_regs, jit->ExtRegs().data(), sizeof(out->ext_regs));
    out->cpsr = jit->Cpsr();
    out->fpscr = jit->Fpscr();
    // One register, two state fields: both carry it so a state
    // round-trip cannot resurrect a split.
    out->tpidruro = cp15->thread_ptr;
    out->tpidrurw = cp15->thread_ptr;
}

// The inline exchange: dispatch lanes only (see the header).
void ReadSvcState(Dynarmic::A32::Jit* jit, const Cp15* cp15, SvcState* out) {
    std::memcpy(out->regs, jit->Regs().data(), sizeof(out->regs));
    std::memcpy(out->ext_regs, jit->ExtRegs().data(), sizeof(out->ext_regs));
    out->cpsr = jit->Cpsr();
    out->fpscr = jit->Fpscr();
    out->tpidruro = cp15->thread_ptr;
    out->tpidrurw = cp15->thread_ptr;
}

void WriteSvcState(Dynarmic::A32::Jit* jit, Cp15* cp15, const SvcState* state) {
    std::memcpy(jit->Regs().data(), state->regs, sizeof(state->regs));
    std::memcpy(jit->ExtRegs().data(), state->ext_regs, sizeof(state->ext_regs));
    jit->SetCpsr(state->cpsr & ~(1u << 9));
    jit->SetFpscr(state->fpscr);
    cp15->thread_ptr = state->tpidruro != 0 ? state->tpidruro : state->tpidrurw;
}

void WriteState(Dynarmic::A32::Jit* jit, Cp15* cp15, const ShimState* state) {
    std::memcpy(jit->Regs().data(), state->regs, sizeof(state->regs));
    std::memcpy(jit->ExtRegs().data(), state->ext_regs, sizeof(state->ext_regs));
    // SetCpsr also rewrites the location descriptor's Thumb/IT
    // bits, which is what the block terminal after an SVC
    // compares before taking the return-stack prediction: an
    // inline handler that moves pc to lr (and flips the Thumb
    // bit with it) is seen exactly, never predicted past.
    // CPSR.E must stay 0 with always_little_endian; mask it out.
    jit->SetCpsr(state->cpsr & ~(1u << 9));
    jit->SetFpscr(state->fpscr);
    // The engine keeps both fields equal; tpidruro is canonical
    // and tpidrurw only speaks when no TLS base was seeded.
    cp15->thread_ptr = state->tpidruro != 0 ? state->tpidruro : state->tpidrurw;
}

class RustCallbacks final : public Dynarmic::A32::UserCallbacks {
public:
    explicit RustCallbacks(Callbacks cb) : cb_(cb) {}

    // Set once the Jit exists; callbacks halt through it so Run
    // returns and Rust dispatches the recorded exit.
    Dynarmic::A32::Jit* jit = nullptr;
    Cp15* cp15 = nullptr;
    bool svc_inline = false;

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
        if (svc_inline && cb_.call_svc_inline != nullptr && jit != nullptr &&
            cp15 != nullptr) {
            SvcState state{};
            ReadSvcState(jit, cp15, &state);
#if defined(__aarch64__)
            // The ARM64 backend loads FPCR from the guest FPSCR
            // mode bits at Run entry and restores the host FPCR
            // only when Run returns; its CallSVC trampoline does
            // not switch. Host dispatch must not run under the
            // guest rounding mode, FZ or DN, and host FP
            // exception bits must not accumulate into the guest
            // FPSCR, so the handler runs with a zeroed FPCR and
            // the saved FPSR is put back after it. FPCR is then
            // set from the possibly edited state, whose mode
            // bits sit at the same positions as FPCR's.
            std::uint64_t saved_fpsr = 0;
            __asm__ volatile("mrs %0, fpsr" : "=r"(saved_fpsr));
            __asm__ volatile("msr fpcr, xzr");
#endif
            const std::uint32_t action = cb_.call_svc_inline(cb_.user, swi, &state);
            WriteSvcState(jit, cp15, &state);
#if defined(__aarch64__)
            __asm__ volatile("msr fpsr, %0" ::"r"(saved_fpsr));
            const std::uint64_t fpcr = state.fpscr & 0x07C00000u;
            __asm__ volatile("msr fpcr, %0" ::"r"(fpcr));
#endif
            if (action == VITARS_SVC_CONTINUE) {
                // No halt bit: the CheckHalt terminal after the SVC
                // still stops the run for any halt another callback
                // or thread raised during dispatch (cache
                // invalidation from a code-page write, external
                // halt), and the tick budget still bounds it.
                return;
            }
            Halt(Dynarmic::HaltReason::UserDefined1);
            return;
        }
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

    Shim(Callbacks cb, Monitor& monitor, std::size_t processor_id, std::size_t code_cache_size,
         const std::uint8_t* const* page_table)
        : callbacks(cb) {
        Dynarmic::A32::UserConfig conf{};
        conf.callbacks = &callbacks;
        conf.processor_id = processor_id;
        conf.global_monitor = &monitor.inner;
        conf.arch_version = Dynarmic::A32::ArchVersion::v7;
        conf.unsafe_optimizations = false;
        // Safe optimizations stay at the Dynarmic default. Hints
        // execute as in-block NOPs, exactly as in the old engine:
        // PLD and Thumb PLI have no architectural effect in this
        // model, and YIELD/WFE/WFI/SEV/SEVL only tune how a core
        // waits while the guest scheduler preempts spin loops
        // itself. Hooking them forced a full state sync and resume
        // per PLD in SceLibc copy loops.
        conf.always_little_endian = true;
        conf.enable_cycle_counting = true;
        conf.hook_hint_instructions = false;
        conf.hook_isb = true;
        // Precise data faults: check the halt flag after every
        // callback access. Page-table hits cannot fault and emit
        // no check; only the null-entry fallback does.
        conf.check_halt_on_memory_access = true;
        conf.code_cache_size = code_cache_size;
        conf.coprocessors[15] = cp15;
        if (page_table != nullptr) {
            conf.page_table = reinterpret_cast<
                std::array<std::uint8_t*, Dynarmic::A32::UserConfig::NUM_PAGE_TABLE_ENTRIES>*>(
                const_cast<std::uint8_t**>(page_table));
            // Accesses straddling a page boundary keep exact
            // callback semantics (a straddle into a code page must
            // record the dirty range, and one past the guest region
            // must fault, not touch host heap). 128 covers NEON
            // quadword accesses, which the config comment omits.
            conf.detect_misaligned_access_via_page_table = 16 | 32 | 64 | 128;
            conf.only_detect_misalignment_via_page_table_on_page_boundary = true;
        }
        // fastmem_pointer deliberately left unset.
        jit = std::make_unique<Dynarmic::A32::Jit>(conf);
        callbacks.jit = jit.get();
        callbacks.cp15 = cp15.get();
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
                             std::size_t processor_id, std::size_t code_cache_size,
                             const std::uint8_t* const* page_table) {
    auto* m = static_cast<Monitor*>(monitor);
    if (callbacks == nullptr || m == nullptr || !CallbacksComplete(*callbacks) ||
        processor_id >= m->processor_count || code_cache_size < kMinCodeCache ||
        code_cache_size > kMaxCodeCache) {
        return nullptr;
    }
    try {
        return new Shim(*callbacks, *m, processor_id, code_cache_size, page_table);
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

bool vitars_dynarmic_get_state(void* handle, ShimState* out) {
    auto* shim = static_cast<Shim*>(handle);
    if (shim == nullptr || out == nullptr) {
        return false;
    }
    try {
        ReadState(shim->jit.get(), shim->cp15.get(), out);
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
        WriteState(shim->jit.get(), shim->cp15.get(), state);
        return true;
    } catch (...) {
        return false;
    }
}

void vitars_dynarmic_set_svc_inline(void* handle, bool enabled) {
    auto* shim = static_cast<Shim*>(handle);
    if (shim != nullptr) {
        shim->callbacks.svc_inline = enabled;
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
