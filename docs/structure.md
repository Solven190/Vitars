# Repository structure

What each top-level directory and each crate in `src/` is for.

## Top level

- `android/` — the Android app (Kotlin + Compose UI). Its Rust core lives in
  `src/vitaslop-android` and is built as `libvitaslop_android.so`.
- `src/` — the shared Rust crates. The Cargo workspace is at the repository root.
- `tests/` — ARM and Vita conformance corpora and their harness.
- `tools/` — playbook and title-driving tools.
- `third_party/` — Dynarmic submodule and patched wgpu.
- `.github/` — issue/PR templates and CI workflows.
- `third_party/dynarmic/` — the Dynarmic CPU engine, a Git submodule (Solven190/Vitaks).
- `docs/` — project documentation, including the phone-tested
  compatibility list.
- `README.md`, `LICENSE` — project readme and MIT license.

## Workspace crates (`src/`)

| Crate | What it is for |
|---|---|
| `vitaslop-aac` | AAC decode via the host platform decoder. |
| `vitaslop-android` | Android JNI host: Kotlin-facing entry points, graphics, audio, import, logging. |
| `vitaslop-atrac9` | Pure-Rust ATRAC9 decoder for NGS audio. |
| `vitaslop-conformance-harness` | Engine-agnostic conformance runner: corpus and goldens run against any engine. |
| `vitaslop-conformance-suite-arm` | Generic ARM/Thumb/NEON/VFP conformance corpus (91 cases) plus regen/fuzz tools. |
| `vitaslop-conformance-suite-vita` | Vita guest-program corpus: 35 tiny C programs and their committed artifacts. Data, not a crate (no `Cargo.toml`). |
| `vitaslop-desktop` | Native desktop app (winit + egui shell) over the shared engine. |
| `vitaslop-dynarmic` | Dynarmic CPU backend seam: the only CPU engine, linked into every host. |
| `vitaslop-frontend` | Shared front-end logic: settings record, per-title metadata, input names and maps. |
| `vitaslop-gpu` | GXM renderer (`gxm/`), cube pipeline, texture transcoder (`texenc`), present scaler; the GPU half of the platform seam. |
| `vitaslop-gxp-shader` | GXP (`SceGxmProgram`) to WGSL shader recompiler (USSE decode to IR to WGSL). |
| `vitaslop-h264` | H.264 decode via the host platform decoder, plus its own bitstream parsing. |
| `vitaslop-hostcall` | The `#[hostcall]` proc-macro only (AAPCS-VFP marshalling generator). |
| `vitaslop-ingest` | ROM ingest: SELF/ELF, PKG, PSARC, VPK/ZIP, MP4/trophy parsing; depends on `vitaslop-loader` only. |
| `vitaslop-loader` | Parse a Vita executable (velf/SELF) into a `Module`. |
| `vitaslop-native` | Native host mechanisms: boot, schedulers over the Dynarmic CPU engine (the only native engine, shipped hosts and conformance alike), wgpu render, observability, tools. |
| `vitaslop-platform` | Native platform seam: fasthash, heap, knobs table, diagnostics, and the platform half of the GPU seam (`gpu.rs` stay items); the GXM renderer lives in `vitaslop-gpu`. |
| `vitaslop-playbook` | Lua playbooks that play titles, plus tapes and session/bench/explore tooling. |
| `vitaslop-runtime` | The HLE engine: Vita NID handlers (`vita/`), host state (`host_calls/`), scheduler policy, scene capture and software rasterizer, fonts, gamedata, knobs. ROM ingest lives in `vitaslop-ingest`. |

## Notes

- `third_party/wgpu/` is a vendored, patched wgpu used via `[patch.crates-io]`.
- `docs/knobs.md` is a generated index of the `VITASLOP_*` env knobs; regenerate
  it with `VITASLOP_BLESS_KNOBS=1 cargo test -p vitaslop-runtime --lib knobs`
  run from the repository root, do not hand-edit its rows.
- `target/` is generated Cargo build output (gitignored).
