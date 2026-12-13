# vitaslop-dynarmic

Dynarmic CPU backend experiment for Vitars. The Wasm/Cranelift
backend stays the default and untouched; this crate is opt-in only
and nothing selects it yet.

## Layout

- `src/lib.rs` - backend seam (`CpuState`, `Exit`, `GuestMemory`,
  `CpuBackend`, `BackendKind::Wasm` default), C ABI declarations
  behind `dynarmic-ffi`, and the safe `backend` wrapper (monitor
  ownership, processor-id allocation, panic-contained trampolines)
  behind `dynarmic-link`.
- `src/engine.rs` - `DynarmicEngine`/`DynarmicThread` over the
  runtime scheduler seam (`dynarmic-runtime`): import-stub trapping,
  redirects, TLS seeding, CallGuest frame stack, outcome mapping.
- `tests/conformance_arm.rs` - the existing 91-case ARM corpus
  (qemu goldens) driven through Dynarmic, `dynarmic-link` only.
- `tests/service_hello.rs` - hello velf through the real scheduler
  and Vita service layer; `tests/engine_mock.rs` - Block/Flip/
  CallGuest contract through a mock host.
- `shim/` - own C ABI shim over Dynarmic's public A32 interface,
  plus an execution/benchmark harness (`shim_test.cpp`).
- `cmake/BoostHeaders.cmake` - pinned, reproducible supply of the
  header-only Boost parts Dynarmic includes (ICL, Variant).
- `build.rs` - with the `dynarmic-link` feature, drives CMake over
  the pinned Dynarmic checkout and links the static libraries. It
  never downloads anything.

## Dynarmic source

Dynarmic is a Git submodule at `external/dynarmic`, pointing to
[Solven190/Vitaks](https://github.com/Solven190/Vitaks), our fork of
[Vita3K/dynarmic](https://github.com/Vita3K/dynarmic), pinned to
`fb742ec477491c48529800b0fc6aca0e09db759a`. This is deliberate: the
submodule records the exact source and commit, keeps upstream changes
reviewable, and lets Vitars carry its own Dynarmic fixes in Vitaks without
vendoring a copied tree. Default builds do not need the submodule.

## Building the experiment

```sh
git submodule update --init external/dynarmic
export VITARS_BOOST_DIR=/path/to/boost-1.83.0         # pre-fetched headers
cargo test -p vitaslop-dynarmic --features dynarmic-ffi
cargo test -p vitaslop-dynarmic --features dynarmic-runtime
```

The first command verifies only the Rust seam. The second builds
Dynarmic plus the shim through `build.rs` (pin verified, nothing
downloaded), executes guest code from Rust, and runs the ARM
conformance corpus. `shim_test` remains a manual C++ harness for
SVC/resume, TLS, memory-fault, exclusive, ISB and a tight-loop
benchmark; host numbers from it are not phone performance evidence.

`VITARS_DYNARMIC_DIR` may override the submodule path for local testing,
but the pinned submodule is the supported source.

Dynarmic is 0BSD; Boost is BSL-1.0. See `THIRD_PARTY_NOTICES.md`.
Vita3K and VitaSharp are reference only; no code is copied from
either (both are GPL, Vitars is MIT).

## Gates before any default switch

Conformance vectors, runtime service suite, startup/memory/FPS
benchmarks against the Wasm backend, and phone confirmation.
FPSCR in Dynarmic is approximate and weaker than Vitars' tested
model in places; every divergence must be listed, none silent.

## Known residuals

- Scheduler/service integration is tested (hello velf, mock
  Block/Flip/CallGuest/resume-code, Thumb entry and redirects);
  retail boot wiring does not select this backend yet.
- Data faults halt at the access; earlier transfers of a
  multi-access instruction may have committed. Exclusive writes are
  compare-by-value, so ABA write-away/write-back can pass where
  hardware would fail STREX. Plain stores do not clear the monitor.
- FPSCR: mode bits and cumulative bits are modelled, exception
  enables read back 0, ASIMD FP can leak cumulative bits, and
  FPSID/FPEXC/MVFR read as undefined. CP15 ID/cache/PMU registers
  are shim-provided; cache maintenance is a no-op in the flat
  checked-memory model.
- Hint instructions exit per execution (PLD included); WFI/WFE/
  YIELD suspend as quantum. Guest stores to code without ISB and
  host dispatch writes can leave stale blocks until ISB/write_mem
  invalidation. Import stubs assume ARM-mode entry (BLX veneer);
  a Thumb BL into a stub or `mov pc, lr` return is not supported.
  Unclaimed coprocessor accesses exit as undefined with block-start
  PC. CP15 LDC/STC are no-ops. Per-thread code caches multiply memory
  (8 MiB minimum each, touched at creation) and compile work.
- Android arm64 build, SELinux/RWX code cache, 16 KiB pages, APK
  notice packaging, startup/memory/FPS and phone gates remain
  unmeasured. The Vitaks pin carries three local fork commits
  (unprivileged load/store forms; fault checks, FPSCR reload, NEON
  gaps, no host aborts); they must exist in Solven190/Vitaks before
  this branch is pushed.
