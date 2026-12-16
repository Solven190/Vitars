//! Dynarmic backend build.
//!
//! Without the `dynarmic-link` feature this script does nothing and
//! needs no CMake, Boost or Dynarmic tree. Hosts that link the engine
//! enable the feature; Dynarmic is the only CPU engine and there is
//! no fallback.
//!
//! With the `dynarmic-link` feature, this drives CMake over the
//! pinned Dynarmic submodule at `third_party/dynarmic` (or the
//! `VITARS_DYNARMIC_DIR` override) with pre-fetched Boost headers in
//! `VITARS_BOOST_DIR`, then links the shim and Dynarmic static
//! libraries. It never downloads anything: fetching is a CI/local
//! setup step so Cargo builds stay offline and locked. Android
//! builds need `ANDROID_NDK_HOME` (or `NDK_HOME`) and take the NDK
//! API level from `VITARS_ANDROID_PLATFORM` (default android-29).

use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-env-changed=VITARS_DYNARMIC_DIR");
    println!("cargo:rerun-if-env-changed=VITARS_BOOST_DIR");
    println!("cargo:rerun-if-env-changed=VITARS_ANDROID_PLATFORM");
    println!("cargo:rerun-if-env-changed=ANDROID_NDK_HOME");
    println!("cargo:rerun-if-env-changed=NDK_HOME");
    if std::env::var_os("CARGO_FEATURE_DYNARMIC_LINK").is_none() {
        return;
    }
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let dynarmic_dir = std::env::var_os("VITARS_DYNARMIC_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| manifest.join("../../third_party/dynarmic"));
    if !dynarmic_dir.join("CMakeLists.txt").is_file() {
        panic!(
            "dynarmic-link needs the pinned Dynarmic submodule; run \
             `git submodule update --init third_party/dynarmic` or set \
             VITARS_DYNARMIC_DIR"
        );
    }
    let boost_dir = std::env::var("VITARS_BOOST_DIR").unwrap_or_else(|_| {
        panic!("dynarmic-link needs VITARS_BOOST_DIR (pre-fetched Boost headers)")
    });
    verify_dynarmic_pin(&dynarmic_dir);
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let build = out.join("cmake-build");
    // Never link stale libraries from a previous configure.
    let _ = std::fs::remove_dir_all(&build);
    let target = std::env::var("TARGET").unwrap_or_default();

    let mut configure = Command::new("cmake");
    configure
        .arg("-S")
        .arg(&manifest)
        .arg("-B")
        .arg(&build)
        .arg("-DCMAKE_BUILD_TYPE=Release")
        .env("VITARS_DYNARMIC_DIR", &dynarmic_dir)
        .env("VITARS_BOOST_DIR", &boost_dir);
    // Android cross-build: use the NDK toolchain when cargo-ndk set it up.
    let mut android_ndk: Option<PathBuf> = None;
    if target.contains("android") {
        if let Ok(ndk) = std::env::var("ANDROID_NDK_HOME").or_else(|_| std::env::var("NDK_HOME")) {
            configure.arg(format!(
                "-DCMAKE_TOOLCHAIN_FILE={ndk}/build/cmake/android.toolchain.cmake"
            ));
            configure.arg("-DANDROID_ABI=arm64-v8a");
            configure.arg("-DANDROID_STL=c++_static");
            // Deliberately not ANDROID_PLATFORM: that name is taken by
            // the SDK platform in CI (android-37.1) and by cargo-ndk
            // (a bare API number), neither of which is the NDK API
            // level this build must pin. Default matches minSdk 29.
            let platform = android_platform();
            configure.arg(format!("-DANDROID_PLATFORM={platform}"));
            android_ndk = Some(PathBuf::from(ndk));
        } else {
            panic!("dynarmic-link for Android needs ANDROID_NDK_HOME or NDK_HOME");
        }
    }
    run(&mut configure, "cmake configure");

    let jobs = std::thread::available_parallelism()
        .map(|n| n.get().min(4))
        .unwrap_or(2);
    let mut build_cmd = Command::new("cmake");
    build_cmd
        .arg("--build")
        .arg(&build)
        .arg("--target")
        .arg("vitars_dynarmic_shim")
        .arg("-j")
        .arg(jobs.to_string());
    if target.contains("windows") {
        // Multi-config generators (Visual Studio) ignore
        // CMAKE_BUILD_TYPE and default to Debug; pin Release so
        // the archives match the release CRT Rust links. Single-
        // config generators (Ninja, Make) ignore --config.
        build_cmd.arg("--config").arg("Release");
    }
    run(&mut build_cmd, "cmake build");

    // Link the shim first, then Dynarmic libraries in deterministic
    // order. Duplicate basenames are a build error, not a silent pick.
    let mut libs = Vec::new();
    collect_libs(&build, &mut libs);
    // Dependency order for static linking: shim, then Dynarmic,
    // then its bundled externals.
    fn rank(path: &Path) -> u8 {
        match link_name(path).as_deref() {
            Some("vitars_dynarmic_shim") => 0,
            Some("dynarmic") => 1,
            _ => 2,
        }
    }
    libs.sort_by(|a, b| rank(a).cmp(&rank(b)).then_with(|| a.cmp(b)));
    assert!(
        libs.iter()
            .any(|l| link_name(l).as_deref() == Some("dynarmic")),
        "dynarmic static library missing from CMake build output"
    );
    let mut seen = std::collections::HashSet::new();
    for lib in &libs {
        if let Some(name) = link_name(lib) {
            assert!(
                seen.insert(name.clone()),
                "duplicate static library {name:?}"
            );
        }
    }
    for lib in &libs {
        if let Some(dir) = lib.parent() {
            println!("cargo:rustc-link-search=native={}", dir.display());
        }
        if let Some(name) = link_name(lib) {
            println!("cargo:rustc-link-lib=static={name}");
        }
    }
    if target.contains("android") {
        // ANDROID_STL=c++_static above: link the static libc++ and
        // its ABI library, in that order, after the Dynarmic
        // archives that use them. Plain `-lc++` would resolve to
        // libc++_shared.so, which is not packaged in the APK, so
        // the cdylib would fail to load on device.
        //
        // The archives live in the sysroot's aarch64-linux-android
        // directory, which holds only static archives (libc.a,
        // libm.a, libdl.a) and no shared libraries; the shared
        // ones sit in the API-level subdirectory. Adding that
        // directory to the link search path puts it ahead of the
        // API directory, so `-lc`/`-lm`/`-ldl` resolve to the
        // static bionic archives instead of libc.so/libm.so/
        // libdl.so. A cdylib with static bionic linked in crashes
        // on load: its libc was never initialized. Stage copies
        // of just the two STL archives in OUT_DIR and search only
        // there, so nothing else can resolve from that directory.
        if let Some(dir) = android_ndk.as_ref().and_then(|ndk| ndk_stl_dir(ndk)) {
            let staged = out.join("stl");
            // Never link stale archives from a previous staging.
            let _ = std::fs::remove_dir_all(&staged);
            std::fs::create_dir_all(&staged).expect("create STL staging dir");
            for name in ["libc++_static.a", "libc++abi.a"] {
                std::fs::copy(dir.join(name), staged.join(name))
                    .unwrap_or_else(|e| panic!("stage {name}: {e}"));
            }
            println!("cargo:rustc-link-search=native={}", staged.display());
        }
        println!("cargo:rustc-link-lib=static=c++_static");
        println!("cargo:rustc-link-lib=static=c++abi");
    } else if target.contains("apple") {
        println!("cargo:rustc-link-lib=c++");
    } else if target.ends_with("windows-gnu") {
        // MinGW archives need libstdc++ named explicitly; MSVC
        // archives carry their CRT in default-lib directives.
        println!("cargo:rustc-link-lib=stdc++");
    } else if !target.contains("windows") {
        println!("cargo:rustc-link-lib=stdc++");
    }
    println!("cargo:rerun-if-changed=shim/dynarmic_shim.cpp");
    println!("cargo:rerun-if-changed=shim/dynarmic_shim.h");
    println!("cargo:rerun-if-changed=CMakeLists.txt");
    println!("cargo:rerun-if-changed=cmake/BoostHeaders.cmake");
    // Pin changes edit this file, which retriggers the build; watch
    // only stable marker files so unrelated tree churn does not
    // rebuild Dynarmic on every cargo invocation.
    println!(
        "cargo:rerun-if-changed={}",
        dynarmic_dir.join("CMakeLists.txt").display()
    );
    println!("cargo:rerun-if-changed={boost_dir}/boost/version.hpp");
}

/// NDK API level for the CMake toolchain, from
/// `VITARS_ANDROID_PLATFORM` (`android-29` or bare `29`), defaulting
/// to android-29 (minSdk). Anything else is a build error rather
/// than a silently wrong platform.
fn android_platform() -> String {
    let raw = std::env::var("VITARS_ANDROID_PLATFORM").unwrap_or_else(|_| "android-29".into());
    let level = raw.strip_prefix("android-").unwrap_or(&raw);
    assert!(
        !level.is_empty() && level.bytes().all(|b| b.is_ascii_digit()),
        "VITARS_ANDROID_PLATFORM must be android-<api> or <api>, got {raw:?}"
    );
    format!("android-{level}")
}

/// Directory holding the NDK's static STL archives for arm64. The
/// archives are copied out of it (see the staging above); the
/// directory itself must never join the link search path. The
/// prebuilt host tag varies (linux-x86_64, darwin-x86_64), so
/// probe it.
fn ndk_stl_dir(ndk: &Path) -> Option<PathBuf> {
    let prebuilt = ndk.join("toolchains/llvm/prebuilt");
    let entries = std::fs::read_dir(&prebuilt).ok()?;
    for entry in entries.flatten() {
        let dir = entry.path().join("sysroot/usr/lib/aarch64-linux-android");
        if dir.join("libc++_static.a").is_file() && dir.join("libc++abi.a").is_file() {
            return Some(dir);
        }
    }
    None
}

fn run(cmd: &mut Command, what: &str) {
    let status = cmd
        .status()
        .unwrap_or_else(|e| panic!("{what}: failed to spawn cmake: {e}"));
    assert!(status.success(), "{what} failed with {status}");
}

/// Linker name for a collected archive: `libdynarmic.a` and
/// `dynarmic.lib` both link as `dynarmic`. The `lib` prefix is
/// stripped only from `.a` names, where it is the Unix convention;
/// an MSVC `.lib` stem is already the linker name.
fn link_name(path: &Path) -> Option<String> {
    let stem = path.file_stem()?.to_str()?;
    if path.extension().is_some_and(|e| e == "a") {
        Some(stem.strip_prefix("lib").unwrap_or(stem).to_owned())
    } else {
        Some(stem.to_owned())
    }
}

fn collect_libs(dir: &std::path::Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_libs(&path, out);
        } else if path.extension().is_some_and(|e| e == "a" || e == "lib") {
            // Unix/MinGW archives are .a; MSVC archives are .lib.
            out.push(path);
        }
    }
}

/// The experiment is pinned to one Dynarmic commit. A git checkout
/// must match it exactly; a non-git tree needs an explicit opt-out
/// so an unpinned source is never linked silently.
fn verify_dynarmic_pin(dir: &std::path::Path) {
    const PIN: &str = "430868df13df9d7e305d84424b280cb9ffc5b8ff";
    println!("cargo:rerun-if-env-changed=VITARS_ALLOW_UNPINNED_DYNARMIC");
    let output = Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(["rev-parse", "HEAD"])
        .output();
    match output {
        Ok(out) if out.status.success() => {
            let head = String::from_utf8_lossy(&out.stdout);
            assert_eq!(
                head.trim(),
                PIN,
                "Dynarmic checkout is not the pinned commit {PIN}"
            );
        }
        _ => {
            assert!(
                std::env::var_os("VITARS_ALLOW_UNPINNED_DYNARMIC").is_some(),
                "cannot verify Dynarmic pin for {}; set                  VITARS_ALLOW_UNPINNED_DYNARMIC=1 only for a reviewed tree",
                dir.display()
            );
        }
    }
}
