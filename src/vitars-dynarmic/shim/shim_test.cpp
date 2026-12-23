// Execution + benchmark harness for the Vitars Dynarmic shim.
// Own test code; guest programs are hand-assembled ARM words below.
#include "dynarmic_shim.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

struct Mem {
    std::vector<std::uint8_t> bytes = std::vector<std::uint8_t>(1u << 20, 0);
    std::uint64_t ticks_remaining = 0;
    std::uint64_t ticks_used = 0;
    std::uint32_t svc_imm = 0xFFFFFFFFu;
    std::uint32_t exception_pc = 0;
    std::uint32_t exception_kind = 0xFFFFFFFFu;
    bool interpreter = false;
    bool isb = false;
    int inline_calls = 0;
    int inline_mode = 0;  // 0: edit r0 and continue; 1: redirect pc
    std::uint32_t fault_addr = 0;

    void Put32(std::uint32_t addr, std::uint32_t v) {
        std::memcpy(bytes.data() + addr, &v, 4);
    }
    std::uint32_t Get32(std::uint32_t addr) const {
        std::uint32_t v;
        std::memcpy(&v, bytes.data() + addr, 4);
        return v;
    }
};

Mem* M(void* user) { return static_cast<Mem*>(user); }

bool InRange(void* u, std::uint32_t a, std::size_t n) {
    return static_cast<std::uint64_t>(a) + n <= M(u)->bytes.size();
}
bool Read8(void* u, std::uint32_t a, std::uint8_t* out) {
    if (!InRange(u, a, 1)) { M(u)->fault_addr = a; return false; }
    *out = M(u)->bytes[a]; return true;
}
bool Read16(void* u, std::uint32_t a, std::uint16_t* out) {
    if (!InRange(u, a, 2)) { M(u)->fault_addr = a; return false; }
    std::memcpy(out, M(u)->bytes.data() + a, 2); return true;
}
bool Read32(void* u, std::uint32_t a, std::uint32_t* out) {
    if (!InRange(u, a, 4)) { M(u)->fault_addr = a; return false; }
    *out = M(u)->Get32(a); return true;
}
bool Read64(void* u, std::uint32_t a, std::uint64_t* out) {
    if (!InRange(u, a, 8)) { M(u)->fault_addr = a; return false; }
    std::memcpy(out, M(u)->bytes.data() + a, 8); return true;
}
bool Write8(void* u, std::uint32_t a, std::uint8_t v) {
    if (!InRange(u, a, 1)) { M(u)->fault_addr = a; return false; }
    M(u)->bytes[a] = v; return true;
}
bool Write16(void* u, std::uint32_t a, std::uint16_t v) {
    if (!InRange(u, a, 2)) { M(u)->fault_addr = a; return false; }
    std::memcpy(M(u)->bytes.data() + a, &v, 2); return true;
}
bool Write32(void* u, std::uint32_t a, std::uint32_t v) {
    if (!InRange(u, a, 4)) { M(u)->fault_addr = a; return false; }
    M(u)->Put32(a, v); return true;
}
bool Write64(void* u, std::uint32_t a, std::uint64_t v) {
    if (!InRange(u, a, 8)) { M(u)->fault_addr = a; return false; }
    std::memcpy(M(u)->bytes.data() + a, &v, 8); return true;
}
bool ReadCode(void* u, std::uint32_t a, std::uint32_t* out) {
    if (!InRange(u, a, 4)) return false;
    *out = M(u)->Get32(a);
    return true;
}
bool Excl8(void* u, std::uint32_t a, std::uint8_t v, std::uint8_t e, bool* done) {
    std::uint8_t cur; if (!Read8(u, a, &cur)) return false;
    *done = cur == e; if (*done) Write8(u, a, v); return true;
}
bool Excl16(void* u, std::uint32_t a, std::uint16_t v, std::uint16_t e, bool* done) {
    std::uint16_t cur; if (!Read16(u, a, &cur)) return false;
    *done = cur == e; if (*done) Write16(u, a, v); return true;
}
bool Excl32(void* u, std::uint32_t a, std::uint32_t v, std::uint32_t e, bool* done) {
    std::uint32_t cur; if (!Read32(u, a, &cur)) return false;
    *done = cur == e; if (*done) Write32(u, a, v); return true;
}
bool Excl64(void* u, std::uint32_t a, std::uint64_t v, std::uint64_t e, bool* done) {
    std::uint64_t cur; if (!Read64(u, a, &cur)) return false;
    *done = cur == e; if (*done) Write64(u, a, v); return true;
}
void Svc(void* u, std::uint32_t imm) { M(u)->svc_imm = imm; }
std::uint32_t SvcInline(void* u, std::uint32_t imm, VitarsDynarmicSvcState* st) {
    Mem* mem = M(u);
    ++mem->inline_calls;
    mem->svc_imm = imm;
    if (imm == 9) {
        st->regs[0] += 1000;  // edited state must survive the halt
        return VITARS_SVC_HALT;
    }
    if (mem->inline_mode == 1) {
        st->regs[15] = 0x40;  // redirect: execution resumes there
        return VITARS_SVC_CONTINUE;
    }
    st->regs[0] += 2;
    return VITARS_SVC_CONTINUE;
}
void Exc(void* u, std::uint32_t pc, std::uint32_t kind) {
    M(u)->exception_pc = pc; M(u)->exception_kind = kind;
}
void Interp(void* u, std::uint32_t, std::size_t) { M(u)->interpreter = true; }
void Isb(void* u) { M(u)->isb = true; }
void CacheMaint(void* u, std::uint32_t, bool) { M(u)->isb = true; }
void AddTicks(void* u, std::uint64_t t) {
    M(u)->ticks_used += t;
    M(u)->ticks_remaining = t >= M(u)->ticks_remaining ? 0 : M(u)->ticks_remaining - t;
}
std::uint64_t TicksRemaining(void* u) { return M(u)->ticks_remaining; }

VitarsDynarmicCallbacks CallbacksFor(Mem& mem) {
    VitarsDynarmicCallbacks cb{};
    cb.user = &mem;
    cb.read8 = Read8; cb.read16 = Read16; cb.read32 = Read32; cb.read64 = Read64;
    cb.write8 = Write8; cb.write16 = Write16; cb.write32 = Write32; cb.write64 = Write64;
    cb.read_code32 = ReadCode;
    cb.write_exclusive8 = Excl8; cb.write_exclusive16 = Excl16;
    cb.write_exclusive32 = Excl32; cb.write_exclusive64 = Excl64;
    cb.call_svc = Svc; cb.call_svc_inline = SvcInline; cb.exception = Exc; cb.interpreter_fallback = Interp; cb.instruction_barrier = Isb; cb.cache_maintenance = CacheMaint;
    cb.add_ticks = AddTicks; cb.ticks_remaining = TicksRemaining;
    return cb;
}

int failures = 0;
void Check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++failures;
}

}  // namespace

int main() {
    void* monitor = vitars_dynarmic_monitor_create(4);
    Check(monitor != nullptr, "monitor create");

    // Program 1: mov r0,#40 ; add r0,r0,#2 ; svc #7 ; b .
    {
        Mem mem;
        mem.Put32(0x0000, 0xE3A00028u);  // mov r0, #40
        mem.Put32(0x0004, 0xE2800002u);  // add r0, r0, #2
        mem.Put32(0x0008, 0xEF000007u);  // svc #7
        mem.Put32(0x000C, 0xE2800001u);  // add r0, r0, #1
        mem.Put32(0x0010, 0xEF000009u);  // svc #9
        mem.ticks_remaining = 1000000;
        auto cb = CallbacksFor(mem);
        void* jit = vitars_dynarmic_create(&cb, monitor, 0, 8u << 20, nullptr);
        Check(jit != nullptr, "jit create");
        VitarsDynarmicState st{};
        st.cpsr = 0x10;
        st.regs[15] = 0;
        st.tpidruro = 0x12340000u;
        vitars_dynarmic_set_state(jit, &st);
        const auto t0 = std::chrono::steady_clock::now();
        const std::uint32_t halt = vitars_dynarmic_run(jit);
        const auto t1 = std::chrono::steady_clock::now();
        vitars_dynarmic_get_state(jit, &st);
        std::printf("halt=0x%x r0=%u pc=0x%x svc=%u first-run=%.2fms ticks=%llu\n", halt,
                    st.regs[0], st.regs[15], mem.svc_imm,
                    std::chrono::duration<double, std::milli>(t1 - t0).count(),
                    static_cast<unsigned long long>(mem.ticks_used));
        Check((halt & VITARS_HALT_SVC) != 0, "svc halt bit");
        Check(mem.svc_imm == 7, "svc immediate");
        Check(st.regs[0] == 42, "r0 == 42");
        mem.ticks_remaining = 1000000;
        const std::uint32_t halt2 = vitars_dynarmic_run(jit);
        vitars_dynarmic_get_state(jit, &st);
        std::printf("resume halt=0x%x r0=%u svc=%u pc=0x%x\n", halt2, st.regs[0],
                    mem.svc_imm, st.regs[15]);
        Check((halt2 & VITARS_HALT_SVC) != 0 && mem.svc_imm == 9, "resume svc #9");
        Check(st.regs[0] == 43, "resume executes next instruction once");
        vitars_dynarmic_destroy(jit);
    }

    // Program 2: TLS via CP15. TPIDRURW (c13,c0,2) and TPIDRURO
    // (c13,c0,3) alias one thread pointer: the seeded base reads
    // back through either spelling and a write through one is seen
    // through the other.
    {
        Mem mem;
        mem.Put32(0x0000, 0xEE1D1F50u);  // mrc p15, 0, r1, c13, c0, 2 (TPIDRURW)
        mem.Put32(0x0004, 0xE2813C01u);  // add r3, r1, #0x100
        mem.Put32(0x0008, 0xEE0D3F70u);  // mcr p15, 0, r3, c13, c0, 3 (TPIDRURO)
        mem.Put32(0x000C, 0xEE1D4F50u);  // mrc p15, 0, r4, c13, c0, 2 (TPIDRURW)
        mem.Put32(0x0010, 0xEE0D1F50u);  // mcr p15, 0, r1, c13, c0, 2 (TPIDRURW)
        mem.Put32(0x0014, 0xEE1D5F70u);  // mrc p15, 0, r5, c13, c0, 3 (TPIDRURO)
        mem.Put32(0x0018, 0xEF000001u);  // svc #1
        mem.ticks_remaining = 1000000;
        auto cb = CallbacksFor(mem);
        void* jit = vitars_dynarmic_create(&cb, monitor, 1, 8u << 20, nullptr);
        VitarsDynarmicState st{};
        st.cpsr = 0x10;
        st.tpidruro = 0xABCDE000u;
        st.tpidrurw = 0xABCDE000u;
        vitars_dynarmic_set_state(jit, &st);
        const std::uint32_t halt = vitars_dynarmic_run(jit);
        vitars_dynarmic_get_state(jit, &st);
        std::printf("tls halt=0x%x r1=0x%x r4=0x%x r5=0x%x tpidrurw=0x%x exc=%u@0x%x\n", halt,
                    st.regs[1], st.regs[4], st.regs[5], st.tpidrurw, mem.exception_kind,
                    mem.exception_pc);
        Check(st.regs[1] == 0xABCDE000u, "tpidrurw reads seeded base");
        Check(st.regs[4] == 0xABCDE100u, "tpidruro write seen via tpidrurw");
        Check(st.regs[5] == 0xABCDE000u, "tpidrurw write seen via tpidruro");
        Check(st.tpidruro == 0xABCDE000u && st.tpidrurw == st.tpidruro,
              "thread pointer state fields equal");
        vitars_dynarmic_destroy(jit);
    }

    // Benchmark: tight loop, 50M iterations of subs/bne.
    // mov r0,#0 ; ldr r1,=50000000 ; loop: add r0,r0,#1 ; subs r1,r1,#1 ; bne loop ; svc #0
    {
        Mem mem;
        mem.Put32(0x0000, 0xE3A00000u);  // mov r0, #0
        mem.Put32(0x0004, 0xE59F1010u);  // ldr r1, [pc, #16] -> 0x1C
        mem.Put32(0x0008, 0xE2800001u);  // loop: add r0, r0, #1
        mem.Put32(0x000C, 0xE2511001u);  // subs r1, r1, #1
        mem.Put32(0x0010, 0x1AFFFFFCu);  // bne loop
        mem.Put32(0x0014, 0xEF000000u);  // svc #0
        mem.Put32(0x0018, 0xEAFFFFFEu);  // b .
        mem.Put32(0x001C, 50000000u);
        mem.ticks_remaining = 1000000000ull;
        auto cb = CallbacksFor(mem);
        void* jit = vitars_dynarmic_create(&cb, monitor, 2, 8u << 20, nullptr);
        VitarsDynarmicState st{};
        st.cpsr = 0x10;
        vitars_dynarmic_set_state(jit, &st);
        const auto t0 = std::chrono::steady_clock::now();
        const std::uint32_t halt = vitars_dynarmic_run(jit);
        const auto t1 = std::chrono::steady_clock::now();
        vitars_dynarmic_get_state(jit, &st);
        const double secs = std::chrono::duration<double>(t1 - t0).count();
        std::printf("bench halt=0x%x r0=%u time=%.3fs guest-insn/s=%.1fM (150M insn)\n", halt,
                    st.regs[0], secs, 150.0 / secs);
        Check(st.regs[0] == 50000000u, "bench count");
        vitars_dynarmic_destroy(jit);
    }

    // Program 4: data fault, exclusive success, ISB exit.
    {
        Mem mem;
        mem.Put32(0x0000, 0xE5910000u);  // ldr r0, [r1]
        mem.ticks_remaining = 1000000;
        auto cb = CallbacksFor(mem);
        void* jit = vitars_dynarmic_create(&cb, monitor, 3, 8u << 20, nullptr);
        VitarsDynarmicState st{};
        st.cpsr = 0x10;
        st.regs[1] = 0x80000000u;
        vitars_dynarmic_set_state(jit, &st);
        std::uint32_t halt = vitars_dynarmic_run(jit);
        std::printf("fault halt=0x%x addr=0x%x\n", halt, mem.fault_addr);
        Check((halt & VITARS_HALT_MEMORY_FAULT) != 0, "memory fault halt bit");
        Check(mem.fault_addr == 0x80000000u, "memory fault address");

        mem.Put32(0x0100, 41);
        mem.Put32(0x0000, 0xE1910F9Fu);  // ldrex r0, [r1]
        mem.Put32(0x0004, 0xE2800001u);  // add r0, r0, #1
        mem.Put32(0x0008, 0xE1812F90u);  // strex r2, r0, [r1]
        mem.Put32(0x000C, 0xF57FF06Fu);  // isb
        mem.Put32(0x0010, 0xEF000003u);  // svc #3
        st = VitarsDynarmicState{};
        st.cpsr = 0x10;
        st.regs[1] = 0x100;
        mem.ticks_remaining = 1000000;
        Check(vitars_dynarmic_reset(jit, &st, true), "reset for reuse");
        halt = vitars_dynarmic_run(jit);
        vitars_dynarmic_get_state(jit, &st);
        std::printf("excl/isb halt=0x%x r0=%u r2=%u mem=%u pc=0x%x isb=%d\n", halt,
                    st.regs[0], st.regs[2], mem.Get32(0x100), st.regs[15], mem.isb ? 1 : 0);
        Check(st.regs[0] == 42 && st.regs[2] == 0 && mem.Get32(0x100) == 42,
              "ldrex/strex success");
        Check((halt & VITARS_HALT_ISB) != 0 && mem.isb, "isb exit");
        mem.ticks_remaining = 1000000;
        halt = vitars_dynarmic_run(jit);
        std::printf("after isb halt=0x%x svc=%u\n", halt, mem.svc_imm);
        Check((halt & VITARS_HALT_SVC) != 0 && mem.svc_imm == 3, "resume after isb");
        vitars_dynarmic_destroy(jit);
    }

    // Program 5: inline SVC handler. Enabled: svc #7 edits r0 and
    // continues in the same run, svc #9 halts with its edit
    // visible. Redirect mode moves pc. Disabled: the old call_svc
    // path, halting at the first SVC.
    {
        Mem mem;
        mem.Put32(0x0000, 0xE3A00028u);  // mov r0, #40
        mem.Put32(0x0004, 0xEF000007u);  // svc #7
        mem.Put32(0x0008, 0xE2800001u);  // add r0, r0, #1
        mem.Put32(0x000C, 0xEF000009u);  // svc #9
        mem.Put32(0x0040, 0xE3A0004Du);  // mov r0, #77
        mem.Put32(0x0044, 0xEF000009u);  // svc #9
        mem.ticks_remaining = 1000000;
        auto cb = CallbacksFor(mem);
        void* jit = vitars_dynarmic_create(&cb, monitor, 0, 8u << 20, nullptr);
        VitarsDynarmicState st{};
        st.cpsr = 0x10;
        vitars_dynarmic_set_state(jit, &st);
        vitars_dynarmic_set_svc_inline(jit, true);
        std::uint32_t halt = vitars_dynarmic_run(jit);
        vitars_dynarmic_get_state(jit, &st);
        std::printf("inline halt=0x%x r0=%u pc=0x%x calls=%d\n", halt, st.regs[0],
                    st.regs[15], mem.inline_calls);
        Check((halt & VITARS_HALT_SVC) != 0 && mem.svc_imm == 9,
              "inline continue reaches svc #9 in one run");
        Check(mem.inline_calls == 2, "both SVCs dispatched inline");
        Check(st.regs[0] == 1043, "halt reports the edited state");

        mem.inline_mode = 1;
        mem.inline_calls = 0;
        st = VitarsDynarmicState{};
        st.cpsr = 0x10;
        mem.ticks_remaining = 1000000;
        Check(vitars_dynarmic_reset(jit, &st, true), "reset for redirect");
        halt = vitars_dynarmic_run(jit);
        vitars_dynarmic_get_state(jit, &st);
        Check(mem.inline_calls == 2 && st.regs[0] == 1077,
              "inline pc redirect executes the target");

        vitars_dynarmic_set_svc_inline(jit, false);
        mem.inline_calls = 0;
        mem.svc_imm = 0xFFFFFFFFu;
        st = VitarsDynarmicState{};
        st.cpsr = 0x10;
        mem.ticks_remaining = 1000000;
        Check(vitars_dynarmic_reset(jit, &st, true), "reset for disabled");
        halt = vitars_dynarmic_run(jit);
        vitars_dynarmic_get_state(jit, &st);
        Check((halt & VITARS_HALT_SVC) != 0 && mem.svc_imm == 7 &&
                  mem.inline_calls == 0 && st.regs[0] == 40,
              "disabled inline is the old svc halt");
        vitars_dynarmic_destroy(jit);
    }

    vitars_dynarmic_monitor_destroy(monitor);
    std::printf(failures ? "FAILURES %d\n" : "ALL PASS\n", failures);
    return failures ? 1 : 0;
}
