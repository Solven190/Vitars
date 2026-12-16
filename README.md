# Vitars

A PlayStation Vita emulator for Android and desktop, built around one
shared native core.

Everything happens on your own device. There is no server, no Sony
firmware, and nothing is uploaded anywhere. The Android app and the
desktop app are two shells over the same Rust core in `src/`: the
same HLE runtime, the same GXM renderer, and the same Dynarmic CPU
engine on both. There is no browser build.

**Early days.** Some commercial games boot and play. Many do not.
Some homebrew works. See the FAQ before expecting much.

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
decrypted dumps from your own console. Games you add are stored on
the device and stay there.

## Desktop

The desktop app (`src/vitars-desktop`, a winit + egui shell) shares
the same core, with code for Windows, macOS, and Linux. Android is
the primary target, and the Windows build is not yet proven to link
and run on a real Windows machine. Desktop is built from source; see
[Build](#build) below.

## FAQ

#### How do I load my games?

Vitars only works with games you own, from your own console, or with
homebrew. It provides no games and downloads nothing. Pirated games
are not supported. The "Add games" screen lists what it accepts.

#### What about add-ons and game updates?

Add-ons work: add them from the game's own page, and switch each one
on or off there. Game updates are not supported yet, and the importer
refuses one rather than letting it replace the game.

#### Can I use mods?

Yes, the same overlays the console's rePatch plugin uses: decrypted or
modified files laid over a game without changing it. Add one from the
game's page as a folder or a `.zip`, in any of these shapes:

- the console's own folders, `rePatch/<title id>/...` and
  `reAddcont/<title id>/<add-on>/...`
- a folder named for the title id with nothing above it, or just its
  contents

In the last two shapes, a folder the game has goes over the game and a
folder named like an add-on goes over that add-on. The game's page
says which it inferred. Anything nothing would read, or an executable
that is still encrypted, is refused with the reason. An overlay can be
switched off or removed at any time.

#### Can I file an issue?

Yes, and they get read. There is no promise that any of them get
fixed. Reports about one specific game are the least likely to,
because most of them need that game to investigate.

#### Which games work?

The [compatibility list](docs/compatibility.md) records games and the
furthest point each one reached. It is a record of what was observed,
not a promise that a listed game is playable from start to finish.

#### Why is it slow on my phone?

Many games run below full speed today, and graphics correctness is
still being worked on. Performance is a later stage of the plan;
demanding scenes give out first, because a phone does the same work
as a desktop with roughly a third of the CPU.

#### Does anything get uploaded?

No. There is no server side to this project at all. The emulator runs
entirely on your device. Games, saves, and settings never leave it.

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
  decodes the instruction set and recompiles each shader pair to WGSL
  at runtime.
- **GXM to wgpu.** The whole graphics command stream is captured and
  replayed as wgpu render passes over the native graphics API
  (Vulkan, Metal, or DirectX), including render targets, blending
  baked into shader epilogues, and swizzled and compressed textures.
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
  threads run on the deterministic baton; asking for parallel guest
  threads is warned about and ignored.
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
our fork of [Vita3K/dynarmic](https://github.com/Vita3K/dynarmic).
The submodule is pinned to commit
`430868df13df9d7e305d84424b280cb9ffc5b8ff`, which adds unprivileged
load/store forms, NEON gaps, fault-precision, FPSCR, ARM64 halt-read,
RSB cache-clear, VQRSHL shift-sign, linked-block halt and remaining
engine-defect fixes on top of the Vita3K fork. Dynarmic is licensed
under 0BSD; see `third_party/dynarmic/LICENSE.txt` after initializing the
submodule and `src/vitars-dynarmic/THIRD_PARTY_NOTICES.md` for
dependency notices. Vita3K and VitaSharp are references only; no code
is copied from either project.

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
