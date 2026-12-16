# Repository structure

What each top-level directory and workspace crate is for.

## Top level

- `android/` — the Android app (Kotlin + Compose UI). Its Rust core lives in
  `src/vitars-android` and is built as `libvitars_android.so`.
- `src/` — the shared Rust crates. The Cargo workspace is at the repository root.
- `tests/` — ARM and Vita conformance corpora and their harness.
- `tools/` — playbook and title-driving tools.
- `third_party/` — Dynarmic submodule (`third_party/dynarmic/`, the
  Solven190/Vitaks fork) and patched wgpu.
- `.github/` — issue/PR templates and CI workflows.
- `docs/` — project documentation, including the phone-tested
  compatibility list.
- `README.md`, `CONTRIBUTING.md`, `LICENSE` — project readme,
  contributor guidance, and MIT license.
- `IMPLEMENTATION_MAP.md` — the implementation progress record.
- `Cargo.toml`, `rust-toolchain.toml` — workspace and pinned toolchain.

## Workspace crates

| Crate | What it is for |
|---|---|
| `vitars-aac` | AAC decode via the host platform decoder. |
| `vitars-android` | Android JNI host: Kotlin-facing entry points, graphics, audio, import, logging. |
| `vitars-atrac9` | Pure-Rust ATRAC9 decoder for NGS audio. |
| `vitars-conformance-harness` (`tests/`) | Conformance runner: corpora and goldens run against Dynarmic. |
| `vitars-conformance-arm` (`tests/`) | Generic ARM/Thumb/NEON/VFP conformance corpus (91 cases) plus regen/fuzz tools. |
| `conformance-vita` (`tests/`) | Vita guest-program corpus: 35 tiny C programs and their committed artifacts. Data, not a crate (no `Cargo.toml`). |
| `vitars-desktop` | Native desktop app (winit + egui shell) over the shared engine. |
| `vitars-dynarmic` | Dynarmic CPU backend seam: the only CPU engine, linked into every host. |
| `vitars-frontend` | Shared front-end logic: settings record, per-title metadata, input names and maps. |
| `vitars-gpu` | GXM renderer (`gxm/`), cube pipeline, texture transcoder (`texenc`), present scaler; the GPU half of the platform seam. |
| `vitars-shader` | GXP (`SceGxmProgram`) to WGSL shader recompiler (USSE decode to IR to WGSL). |
| `vitars-h264` | H.264 decode via the host platform decoder, plus its own bitstream parsing. |
| `vitars-hostcall` | The `#[hostcall]` proc-macro only (AAPCS-VFP marshalling generator). |
| `vitars-package` | Package import: SELF/ELF, PKG, VPK/ZIP and the decrypt pipeline; depends on `vitars-loader` only. |
| `vitars-loader` | Parse a Vita executable (velf/SELF) into a `Module`. |
| `vitars-native` | Native host mechanisms: boot, schedulers over the Dynarmic CPU engine (the only native engine, shipped hosts and conformance alike), wgpu render, observability, tools. |
| `vitars-platform` | Native platform seam: fasthash, heap, knobs table, diagnostics, and the platform half of the GPU seam (`gpu.rs` stay items); the GXM renderer lives in `vitars-gpu`. |
| `vitars-playbook` (`tools/`) | Lua playbooks that play titles, plus tapes and session/bench/explore tooling. |
| `vitars-core` | The HLE engine, core systems at the top level (`memory/`, `kernel/`, `host/`, `gpu/`) and Vita services grouped by function under `hle/` (`hle/gxm/`, `hle/io/`, `hle/input/`, `hle/media/`, `hle/net/`, `hle/system/`), with the NID dispatch in `hle/dispatch.rs`, plus `audio/`, `font/`,
`media/`, `capture/`, and `nid/`. Package import lives in `vitars-package`. |

## Notes

- `third_party/wgpu/` is a vendored, patched wgpu used via `[patch.crates-io]`.
- `docs/knobs.md` is a generated index of the `VITARS_*` env knobs; regenerate
  it with `VITARS_BLESS_KNOBS=1 cargo test -p vitars-core --lib knobs`
  run from the repository root, do not hand-edit its rows.
- `target/` is generated Cargo build output (gitignored).
