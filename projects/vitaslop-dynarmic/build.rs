//! Opt-in Dynarmic build. Default builds do nothing here: the Wasm
//! backend stays default and needs no CMake, Boost or Dynarmic tree.
//!
//! With the `dynarmic-link` feature, this drives CMake over the
//! pinned Dynarmic submodule at `external/dynarmic` (or the
//! `VITARS_DYNARMIC_DIR` override) with pre-fetched Boost headers in
//! `VITARS_BOOST_DIR`, then links the shim and Dynarmic static
//! libraries. It never downloads anything: fetching is a CI/local
//! setup step so Cargo builds stay offline and locked.

use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-env-changed=VITARS_DYNARMIC_DIR");
    println!("cargo:rerun-if-env-changed=VITARS_BOOST_DIR");
    if std::env::var_os("CARGO_FEATURE_DYNARMIC_LINK").is_none() {
        return;
    }
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let dynarmic_dir = std::env::var_os("VITARS_DYNARMIC_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| manifest.join("../../external/dynarmic"));
    if !dynarmic_dir.join("CMakeLists.txt").is_file() {
        panic!(
            "dynarmic-link needs the pinned Dynarmic submodule; run \
             `git submodule update --init external/dynarmic` or set \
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
    if target.contains("android") {
        if let Ok(ndk) = std::env::var("ANDROID_NDK_HOME").or_else(|_| std::env::var("NDK_HOME")) {
            configure.arg(format!(
                "-DCMAKE_TOOLCHAIN_FILE={ndk}/build/cmake/android.toolchain.cmake"
            ));
            configure.arg("-DANDROID_ABI=arm64-v8a");
            configure.arg("-DANDROID_STL=c++_static");
            let platform =
                std::env::var("ANDROID_PLATFORM").unwrap_or_else(|_| "android-29".into());
            configure.arg(format!("-DANDROID_PLATFORM={platform}"));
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
    run(&mut build_cmd, "cmake build");

    // Link the shim first, then Dynarmic libraries in deterministic
    // order. Duplicate basenames are a build error, not a silent pick.
    let mut libs = Vec::new();
    collect_libs(&build, &mut libs);
    // Dependency order for static linking: shim, then Dynarmic,
    // then its bundled externals.
    fn rank(path: &Path) -> u8 {
        match path.file_name().and_then(|n| n.to_str()) {
            Some("libvitars_dynarmic_shim.a") => 0,
            Some("libdynarmic.a") => 1,
            _ => 2,
        }
    }
    libs.sort_by(|a, b| rank(a).cmp(&rank(b)).then_with(|| a.cmp(b)));
    assert!(
        libs.iter()
            .any(|l| l.file_name().is_some_and(|n| n == "libdynarmic.a")),
        "libdynarmic.a missing from CMake build output"
    );
    let mut seen = std::collections::HashSet::new();
    for lib in &libs {
        if let Some(name) = lib.file_name() {
            assert!(
                seen.insert(name.to_owned()),
                "duplicate static library {name:?}"
            );
        }
    }
    for lib in &libs {
        if let Some(dir) = lib.parent() {
            println!("cargo:rustc-link-search=native={}", dir.display());
        }
        if let Some(name) = lib.file_stem().and_then(|s| s.to_str()) {
            println!(
                "cargo:rustc-link-lib=static={}",
                name.strip_prefix("lib").unwrap_or(name)
            );
        }
    }
    if target.contains("apple") || target.contains("android") {
        // Android NDK and Apple both use libc++.
        println!("cargo:rustc-link-lib=c++");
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

fn run(cmd: &mut Command, what: &str) {
    let status = cmd
        .status()
        .unwrap_or_else(|e| panic!("{what}: failed to spawn cmake: {e}"));
    assert!(status.success(), "{what} failed with {status}");
}

fn collect_libs(dir: &std::path::Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_libs(&path, out);
        } else if path.extension().is_some_and(|e| e == "a") {
            out.push(path);
        }
    }
}

/// The experiment is pinned to one Dynarmic commit. A git checkout
/// must match it exactly; a non-git tree needs an explicit opt-out
/// so an unpinned source is never linked silently.
fn verify_dynarmic_pin(dir: &std::path::Path) {
    const PIN: &str = "fb742ec477491c48529800b0fc6aca0e09db759a";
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
