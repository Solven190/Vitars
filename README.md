# Vitars

A PlayStation Vita emulator for Android and desktop, built around one
shared native core.

Everything happens on your own device. There is no server, no Sony
firmware, and nothing is uploaded anywhere. The Android app and the
desktop app are two shells over the same Rust core in `src/`: the
same HLE runtime, the same GXM renderer, and the same Dynarmic CPU
engine on both. There is no browser build.

**Early days.** Some commercial games boot and play, and some
homebrew works. Many titles do not run correctly yet, demanding
scenes can run below full speed on a phone, and graphics errors are
still being fixed. The [compatibility list](docs/compatibility.md)
records what has been observed; it is not a promise that a listed
game is playable from start to finish.

## Android

The Android app (`android/`, Kotlin + Jetpack Compose) is the primary
target. Its Rust core is `src/vitars-android`, built as
`libvitars_android.so` and driven from Kotlin over JNI. CI builds a
release APK for arm64-v8a only, published as a CI artifact; see
`.github/workflows/android.yml` for the exact toolchain (NDK, CMake,
cargo-ndk, Boost headers). There is no other Android architecture
build.

Import accepts a package with its licence, a game folder, a `.zip`,
or a `.vpk`. Encrypted retail executables are refused; games must be
decrypted dumps from your own console, or homebrew. Vitars provides
no games and downloads nothing. Games, saves, and settings stay on
the device.

Add-ons can be added from a game's page and switched on or off
there. Game updates are not supported yet. rePatch-style overlays
are supported as a folder or `.zip`, and can be switched off or
removed without changing the game.

The Android interface is available in English and Arabic. Graphics
settings include scaling, present filter, internal resolution,
anti-aliasing, texture filtering, VSync, frame-rate limit, and
Direct Vulkan presentation. Parallel CPU threads (SMP) are an
opt-in System setting and are off by default.

## Desktop

The desktop app (`src/vitars-desktop`, a winit + egui shell) shares
the same core, with code for Windows, macOS, and Linux. Android is
the primary target, and the Windows build is not yet proven to link
and run on a real Windows machine. Desktop is built from source; see
[Build](#build) below.

## How it works

One native core, two shells. The guest CPU, the HLE runtime, the
renderer, and the importer are shared code; Android and desktop each
supply only their window, input, audio, and storage.

- **Dynarmic CPU engine.** The game's ARMv7, Thumb-2, NEON, and VFP
  code runs on Dynarmic, a native ARM recompiler, on every host. It
  is the only CPU engine: there is no transpiler, no second engine,
  and no fallback. A title Dynarmic refuses to construct is a boot
  error, not a silent switch to something slower. See
  [the Dynarmic engine](#dynarmic-engine) below.
- **A GXP shader recompiler.** The Vita's shaders are compiled SGX543
  USSE microcode. There is no public compiler for it, so Vitars
  decodes the instruction set and recompiles each shader pair at
  runtime, through WGSL and, for direct Vulkan, SPIR-V.
- **Direct Vulkan graphics on Android.** With Direct Vulkan enabled,
  the current Vulkan renderer is the Android default. It records GXM
  scenes directly, including render targets, blending, and swizzled
  and compressed textures. If it cannot open or present, Vitars
  falls back to the previous Vulkan renderer and then to wgpu.
  Desktop uses wgpu over the native graphics API.
- **Audio.** ATRAC9 decoding and an NGS voice mixer. A movie's AAC
  sound track goes through the platform decoder (MediaCodec on
  Android, Media Foundation on Windows).
- **Video.** H.264 behind one interface, using the platform decoder
  on each host: MediaCodec on Android, Media Foundation on Windows,
  Video Toolbox on macOS, VA-API on Linux.
- **Streaming import.** A retail package can be 3.3 GB, so import
  streams from the file into on-device storage in bounded chunks and
  never holds it in memory.
- **A cooperative scheduler** with an emulated vblank clock. Guest
  threads run on the deterministic baton by default. Android can opt
  in to parallel guest threads (SMP), which may help some games and
  cause glitches or crashes in others.
- **Archive mounting.** A title's data is one large compressed
  archive, mounted read-only and read on demand rather than unpacked
  to disk first.
- **Homebrew.** vita2d and SceSharedFb apps run too.
- **A pixel oracle.** Headless runs render deterministic frames that
  tests compare bit for bit, so a rendering change either matches the
  previous build exactly or says which draw moved.
- **Playbooks.** Lua scripts play each title by waiting on what the
  game does, such as a call it makes or a value in its memory, instead
  of pressing at frame numbers. Run deterministically, a playbook
  records a tape that replays the run exactly; at real speed, it
  adapts to the timing it gets.

## Build

Both hosts build the same Dynarmic-only core, so both need a C++
compiler, CMake, the Dynarmic submodule, and pre-fetched Boost 1.83
headers from [boost.org](https://www.boost.org/releases/1.83.0/) (see
[the Dynarmic engine](#dynarmic-engine) below). The Rust toolchain is
pinned in `rust-toolchain.toml`. Contributors should read
[CONTRIBUTING.md](CONTRIBUTING.md) before changing code or comments,
[docs/structure.md](docs/structure.md) for the layout, and
[IMPLEMENTATION_MAP.md](IMPLEMENTATION_MAP.md) for the plan.

```
git submodule update --init third_party/dynarmic

# desktop
VITARS_BOOST_DIR=/path/to/boost-1.83.0 \
  cargo build --release --locked -p vitars-desktop --manifest-path Cargo.toml
```

Android additionally needs the Android SDK/NDK, a JDK, and cargo-ndk;
`.github/workflows/android.yml` is the reference build. In outline,
with `ANDROID_NDK_HOME` and `VITARS_BOOST_DIR` set:

```
cargo ndk --platform 29 -t arm64-v8a \
  -o android/app/src/main/jniLibs \
  build --release --locked -p vitars-android --features dynarmic
cd android && ./gradlew assembleRelease
```

## Dynarmic engine

Dynarmic is the only CPU engine, on every host: the Android app (the
CI APK compiles it with `--features dynarmic`), the desktop app, the
playbook tools, the conformance harness, and the engine tests all run
on it. There is no Wasm engine, no transpiler, and no feature switch
for one, so no wasmtime/Cranelift (and no transpile or compile cache)
reaches any build, and Android CI fails if a wasmtime/Cranelift symbol
appears in the native library. A Dynarmic construction failure is a
boot error, not a fallback, and `VITARS_DYNARMIC=0` is warned about
and ignored.

Dynarmic is included as a Git submodule at `third_party/dynarmic`,
pointing to [Solven190/Vitaks](https://github.com/Solven190/Vitaks),
the fork maintained for Vitars. The submodule is pinned to commit
`430868df13df9d7e305d84424b280cb9ffc5b8ff`, which adds unprivileged
load/store forms, NEON gaps, fault-precision, FPSCR, ARM64 halt-read,
RSB cache-clear, VQRSHL shift-sign, linked-block halt, and other
engine-defect fixes. Dynarmic is licensed under 0BSD; see
`third_party/dynarmic/LICENSE.txt` after initializing the submodule
and `src/vitars-dynarmic/THIRD_PARTY_NOTICES.md` for dependency
notices.

Initialize the submodule when building Android, desktop, the playbook
tools, or anything else that links the engine:

```
git submodule update --init third_party/dynarmic
```

## License

MIT, see [LICENSE](LICENSE).

Vitars began from an earlier MIT-licensed project and is now
developed independently, with no copyleft code copied. Dynarmic is
included as our fork of Vita3K/dynarmic under 0BSD, as described
above. Built from these permissive or neutral references:

- [vita-headers](https://github.com/vitasdk/vita-headers) (MIT) for
  the `sce*` API surface and NID database.
- [vita-toolchain](https://github.com/vitasdk/vita-toolchain) (MIT)
  for the SELF/ELF and VELF executable formats.
- [dynarmic](https://github.com/yuzu-mirror/dynarmic) (0BSD) as an
  ARMv7, Thumb-2, NEON, and VFP decode and semantics reference.
- [LibAtrac9](https://github.com/Thealexbarney/LibAtrac9) (MIT) as an
  ATRAC9 reference.
- [vgmstream](https://github.com/vgmstream/vgmstream) (ISC) for
  HE-VAG, the Vita's own 4-bit ADPCM: its 128-entry predictor table
  and decode arithmetic.
- [psdevwiki](https://www.psdevwiki.com/vita/) and
  [henkaku wiki](https://wiki.henkaku.xyz/) for hardware
  documentation.
- The ARM Architecture Reference Manual.

Independent reverse engineering fills the rest.

Not affiliated with or endorsed by Sony Interactive Entertainment.
PlayStation and PS Vita are their trademarks.
