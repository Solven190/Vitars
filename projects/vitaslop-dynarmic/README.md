# vitaslop-dynarmic

Dynarmic CPU backend for Vitars. Builds that compile it select it
for retail boot by default. Every shipped host ships it as the only
engine - Android (via `--features dynarmic`), the desktop app and
the playbook tools take the native crate without its default `wasm`
feature, so wasmtime/Cranelift never reach them and a construction
failure is a boot error. In a build carrying both engines (the
conformance harness, the engine tests), `VITASLOP_DYNARMIC=0`
forces the Wasm/Cranelift backend, which also remains the
construction-failure fallback there.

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
`430868df13df9d7e305d84424b280cb9ffc5b8ff`. This is deliberate: the
submodule records the exact source and commit, keeps upstream changes
reviewable, and lets Vitars carry its own Dynarmic fixes in Vitaks without
vendoring a copied tree. Only builds that compile this backend need
the submodule: Android, desktop, the playbook tools, and this
crate's `dynarmic-link` tests. A plain native-crate build (the Wasm
engine, for conformance) does not.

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

## Android build

CI (`.github/workflows/android.yml`, every branch) builds the Android
app with the backend enabled: checkout with submodules, the pinned
Boost 1.83.0 headers (archive SHA-256
`c0685b68dd44cc46574cce86c4e17c0f611b15e195be9848dfd0769a0a207628`,
cached, only `boost/` and `LICENSE_1_0.txt` extracted into
`VITARS_BOOST_DIR`), `ANDROID_NDK_HOME` exported from the pinned NDK,
and the SDK CMake put on `PATH` with its version verified. Clippy and
the `cargo ndk --platform 29` build both pass `--features dynarmic`.
CI also fails if any wasmtime/Cranelift symbol is defined in the
native library, so the Dynarmic-only APK cannot silently regain
the Wasm engine. `build.rs` takes the NDK API level from `VITARS_ANDROID_PLATFORM`
(default `android-29`, matching minSdk), never from `ANDROID_PLATFORM`,
which CI uses for the SDK platform and cargo-ndk for a bare API
number. The CMake build uses `ANDROID_STL=c++_static` and `build.rs`
links `c++_static`/`c++abi` statically, so the cdylib has no
`libc++_shared.so` dependency to package. CI then verifies the
`vitars_dynarmic_create` symbol, the `DT_NEEDED` list, 16 KiB
(`0x4000`) `LOAD` alignment, and that the APK carries
`assets/THIRD_PARTY_NOTICES.txt`.

`THIRD_PARTY_NOTICES.md` lists the exact arm64 linked set (Dynarmic,
fmt, mcl, oaknut, tsl::robin_map, Boost headers) with verbatim
license texts; the identical file is checked in as
`android/app/src/main/assets/THIRD_PARTY_NOTICES.txt` so it ships in
the APK. Keep the two copies byte-identical. xbyak, Zydis/Zycore,
biscuit and Catch2 are not linked into the arm64 build. Vita3K and
VitaSharp are reference only; no code is copied from either (both
are GPL, Vitars is MIT).

## Gates before merging to main

This branch selects Dynarmic by default for phone testing.
Conformance vectors and the runtime service suite pass on host;
startup/memory/FPS benchmarks against the Wasm backend and phone
confirmation remain before any merge to main.
FPSCR in Dynarmic is approximate and weaker than Vitars' tested
model in places; every divergence must be listed, none silent.

## Known residuals

- Scheduler/service integration is tested (hello velf, mock
  Block/Flip/CallGuest/resume-code, Thumb entry and redirects),
  and retail boot selects this backend when compiled.
- Data accesses use Dynarmic's page table for whole guest pages
  never fetched as code (one shared 8 MiB table per engine);
  code pages, partial pages, page-boundary straddles and
  everything outside the guest region fall back to the checked
  callbacks, so code-page write tracking is unchanged. Data
  faults halt at the access; earlier transfers of a
  multi-access instruction may have committed. Exclusive writes are
  compare-by-value under Dynarmic's monitor, cleared at every
  resume as in the old engine, so a record never survives a
  context switch; within one resume an ABA write-away/write-back
  can still pass where hardware would fail STREX (the old engine's
  address-only monitor passed it too), and a value-changing plain
  store fails STREX where the old engine would have stored.
- FPSCR: mode bits and cumulative bits are modelled, exception
  enables read back 0, ASIMD FP can leak cumulative bits, and
  FPSID/FPEXC/MVFR read as undefined. CP15 ID/cache/PMU registers
  are shim-provided; I-cache maintenance (`c7, c5`, plus the
  inner-shareable whole-cache `c7, c1` ICIALLUIS/BPIALLIS)
  invalidates compiled code (own cache in the shim, broadcast by
  the engine), and CP15ISB (`c7, c5, 4`) takes the same
  whole-cache path, stronger than its local-barrier meaning.
  D-cache/barrier forms are no-ops in the flat checked-memory
  model. TPIDRURW and TPIDRURO alias one
  host-seeded, guest-writable thread pointer, as in the
  transpiler.
- Hint instructions execute as in-block NOPs, as in the old
  engine: PLD and Thumb PLI have no architectural effect in this
  memory model (ARM PLI is not decoded by the backend and exits
  as undefined), and WFI/WFE/YIELD/SEV/SEVL only tune how a core
  waits while the guest scheduler preempts spin loops itself. Guest stores and
  host dispatch writes into a page code was fetched from invalidate
  the covering blocks on every thread at the next boundary;
  patching code and
  branching to it with no boundary, or with cache maintenance but
  no following ISB, can still reach the stale block for the rest
  of that run. Maintenance followed in the same compiled block by
  an SVC or other recorded exit still drops the executing
  thread's cache, but the broadcast to other threads is skipped
  then (the patching guest/host write is tracked separately and
  invalidated at that boundary). Import/redirect stubs trap on
  fetch with a dual-mode SVC (identity from the PC, guest memory
  never patched), so Thumb/ARM `bl`/`blx`, tail branches and
  `mov pc, lr` returns all work; two stubs sharing one aligned
  word are refused at construction. A guest store over a stub
  does not retarget it: the trap is fixed at link time, while
  data reads see the stored bytes. Branching into the middle of
  a stub (stub+2) executes the synthesized fetch word's high
  half, not the image's bytes; only stub entry is defined.
  Unclaimed coprocessor accesses exit as undefined with block-start
  PC. CP15 LDC/STC are no-ops. Per-thread code caches multiply memory
  (8 MiB minimum each, touched at creation) and compile work.
- Android arm64 CI build and APK notice packaging are wired with
  CI gates (symbol, `DT_NEEDED`, `LOAD` alignment, notices
  asset); SELinux/RWX code cache behaviour, 16 KiB page devices,
  startup/memory/FPS and phone gates remain unmeasured until a
  device run. The Vitaks pin carries three local fork commits
  (unprivileged load/store forms; fault checks, FPSCR reload, NEON
  gaps, no host aborts); they must exist in Solven190/Vitaks before
  this branch is pushed.
