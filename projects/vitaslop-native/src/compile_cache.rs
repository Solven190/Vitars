//! The COMPILE CACHE: a title's transpiled AND Cranelift-compiled guest module, kept
//! beside the game so only the first boot for a build or epoch pays for them - MEASURED on one retail
//! title, 58 s of transpile + validate + compile before the first frame.
//!
//! Layout, inside the game's own directory (so deleting the game deletes it):
//!   `<game>/vitaslop-transpiled/<name>.cwasm`   wasmtime's serialized compiled module
//!   `<game>/vitaslop-transpiled/<name>.layout`  the layout numbers the run needs, written LAST
//!
//! Both files are written atomically (temp file, fsync, rename), and the layout carries a
//! hash of the module bytes, so a torn write can never pair a new module with an old layout:
//! a hash mismatch - or a layout without one, written before the hash existed - retranspiles.
//! The layout also carries a format version; an entry written under another version is a
//! miss, never a misparse under the new spelling.
//! `<name>` = `<build>-<settings>-<exec>`:
//!   build     this executable's identity (its size and modified time) on desktop, so every
//!             new build invalidates stored modules there; a host that cannot see its own
//!             updates passes [`COMPAT_EPOCH`] instead, so an update reuses modules while
//!             the epoch is unchanged;
//!   settings  the transpiler's resolved emit settings (`codegen_fingerprint`), fuel included;
//!   exec      which executable of the game this is (a title can chain-load another), plus the
//!             code hash of a rePatch overlay replacing its executables when one is on.
//! The game itself is immutable after extraction, so it needs no hash; an overlay's code is named
//! by its hash, so turning one off finds the plain module again. Storing an entry deletes
//! every entry from another build and every other entry of the same executable, so an
//! invalidated module never lingers on disk.
//!
//! A cache that cannot be read or written is never an error: the boot transpiles as it always
//! did, and the reason is logged.
#[cfg(feature = "wasm")]
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

#[cfg(feature = "wasm")]
use vitaslop_transpiler::{DecodeGap, DecodeGapReason};
#[cfg(feature = "wasm")]
use wasmtime::{Engine, Module};

/// Layout text format version. Bumped whenever a field's spelling changes,
/// so an entry written by an older build is a cache miss (retranspile)
/// rather than a misparse. Version 2 carries decode gaps as
/// `addr:raw:reason` triples; version 1 (no version line) carried bare
/// addresses.
#[cfg(feature = "wasm")]
const LAYOUT_VERSION: u32 = 2;

/// The cache's directory name inside a game directory. A walker of the game's files skips it.
pub const DIR: &str = "vitaslop-transpiled";

/// Cache compatibility epoch for hosts that pass it as the build
/// token. Bump in the same commit as any transpiler, linker, inline,
/// layout or engine-config semantic change. The shipped hosts are
/// Dynarmic-only and write no cache; the constant stays for the
/// Wasm-engine builds and so an old cache directory keeps its name.
pub const COMPAT_EPOCH: &str = "epoch54";

/// Where one game's compiled modules live, and which of its executables is booting.
///
/// The type itself is unconditional - the boot path takes one on every
/// engine build - but only the Wasm engine reads or writes entries. A
/// Dynarmic-only build (every shipped host) passes `None` and the
/// fields are never read; [`DIR`] still names the directory a walker
/// of the game's files must skip, because a cache written by an older
/// Wasm-engine build may still be sitting there.
#[cfg_attr(not(feature = "wasm"), allow(dead_code))]
pub struct CompileCache {
    dir: PathBuf,
    exec: String,
    /// Build identity baked into entry names. The default is [`build_token`];
    /// a host that cannot see its own updates passes [`COMPAT_EPOCH`] instead.
    build: String,
}

/// One cache entry: a module name inside the game's cache directory.
#[cfg(feature = "wasm")]
pub struct Entry {
    dir: PathBuf,
    build: String,
    exec: String,
    name: String,
}

/// What a run needs from the transpile besides the compiled module itself.
#[cfg(feature = "wasm")]
pub struct Layout {
    pub funcs: Vec<u32>,
    pub mem_pages: u32,
    pub arm_word_off: Option<u64>,
    pub mirror_off: Option<u64>,
    pub dirty_off: Option<u64>,
    pub runtime_off: u64,
    pub stubbed: Vec<u32>,
    pub stub_wasm_indices: Vec<u32>,
    pub decode_gaps: Vec<DecodeGap>,
}

fn fnv(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// [`fnv`] of a file's contents, read in chunks: a stored module is hundreds of
/// megabytes, and holding it in a `Vec` just to hash it - then copying it again to
/// deserialize - is memory the boot does not have to spend.
#[cfg(feature = "wasm")]
fn fnv_file(path: &Path) -> std::io::Result<u64> {
    let mut file = std::fs::File::open(path)?;
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            return Ok(h);
        }
        for &b in &buf[..n] {
            h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
}

/// This executable's build identity, as hex: its size and modified time. Every rebuild changes it.
fn build_token() -> String {
    static TOKEN: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    TOKEN
        .get_or_init(|| {
            let id = std::env::current_exe().and_then(std::fs::metadata).map(|m| {
                let t = m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok());
                format!("{}:{}", m.len(), t.map_or(0, |d| d.as_nanos()))
            });
            format!("{:016x}", fnv(id.unwrap_or_default().as_bytes()))
        })
        .clone()
}

impl CompileCache {
    /// The cache for the game at `game_dir`, booting executable `exec` (its path in the game).
    pub fn new(game_dir: &Path, exec: &str) -> Self {
        Self::new_with_token(game_dir, exec, &build_token())
    }

    /// [`Self::new`] with an explicit build token, for hosts where
    /// [`build_token`] cannot see their own updates.
    pub fn new_with_token(game_dir: &Path, exec: &str, token: &str) -> Self {
        let exec: String = exec.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
        Self { dir: game_dir.join(DIR), exec, build: token.to_string() }
    }

    /// The entry for a transpile under `fingerprint` (`vitaslop_transpiler::codegen_fingerprint`).
    #[cfg(feature = "wasm")]
    pub fn entry(&self, fingerprint: &str) -> Entry {
        let name = format!("{}-{:016x}-{}", self.build, fnv(fingerprint.as_bytes()), self.exec);
        Entry { dir: self.dir.clone(), build: self.build.clone(), exec: self.exec.clone(), name }
    }
}

#[cfg(feature = "wasm")]
fn hex_list(v: &[u32]) -> String {
    v.iter().map(|x| format!("{x:x}")).collect::<Vec<_>>().join(",")
}

#[cfg(feature = "wasm")]
fn parse_list(s: &str) -> Option<Vec<u32>> {
    if s.is_empty() {
        return Some(Vec::new());
    }
    s.split(',').map(|x| u32::from_str_radix(x, 16).ok()).collect()
}

/// One gap as `addr:raw:reason`, all hex except the reason code. The
/// unsupported-opcode name rides as its own hex field so no name can break
/// the field separators.
#[cfg(feature = "wasm")]
fn gap_list(v: &[DecodeGap]) -> String {
    v.iter()
        .map(|g| {
            let reason = match &g.reason {
                DecodeGapReason::Undecodable => "undecodable".to_string(),
                DecodeGapReason::Unsupported(op) => {
                    let hex: String = op.bytes().map(|b| format!("{b:02x}")).collect();
                    format!("unsupported:{hex}")
                }
                DecodeGapReason::OperandShape => "operand".to_string(),
                DecodeGapReason::MissingTarget => "missing-target".to_string(),
                DecodeGapReason::UnresolvedSwitch => "unresolved-switch".to_string(),
            };
            format!("{:x}:{:x}:{reason}", g.addr, g.raw)
        })
        .collect::<Vec<_>>()
        .join(",")
}

#[cfg(feature = "wasm")]
fn parse_gap_list(s: &str) -> Option<Vec<DecodeGap>> {
    if s.is_empty() {
        return Some(Vec::new());
    }
    s.split(',')
        .map(|entry| {
            let mut parts = entry.split(':');
            let addr = u32::from_str_radix(parts.next()?, 16).ok()?;
            let raw = u32::from_str_radix(parts.next()?, 16).ok()?;
            let reason = match parts.next()? {
                "undecodable" => DecodeGapReason::Undecodable,
                "operand" => DecodeGapReason::OperandShape,
                "missing-target" => DecodeGapReason::MissingTarget,
                "unresolved-switch" => DecodeGapReason::UnresolvedSwitch,
                "unsupported" => {
                    let hex = parts.next()?;
                    if hex.len() % 2 != 0 || !hex.is_ascii() {
                        return None;
                    }
                    let bytes: Option<Vec<u8>> = hex
                        .as_bytes()
                        .chunks_exact(2)
                        .map(|pair| {
                            u8::from_str_radix(std::str::from_utf8(pair).ok()?, 16).ok()
                        })
                        .collect();
                    DecodeGapReason::Unsupported(String::from_utf8(bytes?).ok()?)
                }
                _ => return None,
            };
            if parts.next().is_some() {
                return None;
            }
            Some(DecodeGap { addr, raw, reason })
        })
        .collect()
}

#[cfg(feature = "wasm")]
fn opt(v: Option<u64>) -> String {
    v.map_or_else(|| "-".to_string(), |x| format!("{x:x}"))
}

#[cfg(feature = "wasm")]
fn parse_opt(s: &str) -> Option<Option<u64>> {
    if s == "-" { Some(None) } else { u64::from_str_radix(s, 16).ok().map(Some) }
}

/// The layout text for `layout` paired with the module hash `cwasm`.
#[cfg(feature = "wasm")]
fn serialize_layout(layout: &Layout, cwasm: u64) -> String {
    format!(
        "layout_version={LAYOUT_VERSION}\nfuncs={}\nmem_pages={:x}\narm_word_off={}\nmirror_off={}\ndirty_off={}\nruntime_off={:x}\nstubbed={}\nstub_wasm_indices={}\ndecode_gaps={}\ncwasm={cwasm:016x}\n",
        hex_list(&layout.funcs),
        layout.mem_pages,
        opt(layout.arm_word_off),
        opt(layout.mirror_off),
        opt(layout.dirty_off),
        layout.runtime_off,
        hex_list(&layout.stubbed),
        hex_list(&layout.stub_wasm_indices),
        gap_list(&layout.decode_gaps),
    )
}

/// Parse layout text. `None` on any missing/malformed field or a format
/// version this build does not write - an older entry retranspiles instead
/// of being read under the new spelling.
#[cfg(feature = "wasm")]
fn parse_layout(text: &str) -> Option<Layout> {
    let field = |key: &str| -> Option<&str> {
        text.lines().find_map(|l| l.strip_prefix(key).and_then(|r| r.strip_prefix('=')))
    };
    if field("layout_version")?.parse::<u32>().ok()? != LAYOUT_VERSION {
        return None;
    }
    Some(Layout {
        funcs: parse_list(field("funcs")?)?,
        mem_pages: u32::from_str_radix(field("mem_pages")?, 16).ok()?,
        arm_word_off: parse_opt(field("arm_word_off")?)?,
        mirror_off: parse_opt(field("mirror_off")?)?,
        dirty_off: parse_opt(field("dirty_off")?)?,
        runtime_off: u64::from_str_radix(field("runtime_off")?, 16).ok()?,
        stubbed: parse_list(field("stubbed")?)?,
        stub_wasm_indices: parse_list(field("stub_wasm_indices")?)?,
        decode_gaps: parse_gap_list(field("decode_gaps")?)?,
    })
}

#[cfg(feature = "wasm")]
impl Entry {
    fn path(&self, ext: &str) -> PathBuf {
        self.dir.join(format!("{}.{ext}", self.name))
    }

    /// The stored module and its layout, if this entry exists and loads. `None` on any miss or
    /// failure (logged when it is a failure rather than an absence).
    pub fn load(&self, engine: &Engine) -> Option<(Module, Layout)> {
        let text = std::fs::read_to_string(self.path("layout")).ok()?;
        let field = |key: &str| -> Option<&str> {
            text.lines().find_map(|l| l.strip_prefix(key).and_then(|r| r.strip_prefix('=')))
        };
        let layout = parse_layout(&text);
        let Some(layout) = layout else {
            tracing::warn!(target: "vitaslop::status", "compile cache: {} is unreadable - transpiling", self.path("layout").display());
            return None;
        };
        // A layout without a hash predates the hash, and a hash that does not match the
        // module means the pair was torn mid-write: either way the entry is not trusted.
        let Some(expected) = field("cwasm").and_then(|h| u64::from_str_radix(h, 16).ok()) else {
            tracing::warn!(target: "vitaslop::status", "compile cache: {} has no module hash - transpiling", self.path("layout").display());
            return None;
        };
        let hashed = match fnv_file(&self.path("cwasm")) {
            Ok(hashed) => hashed,
            Err(e) => {
                tracing::warn!(target: "vitaslop::status", "compile cache: {} did not load ({e}) - transpiling", self.path("cwasm").display());
                return None;
            }
        };
        if hashed != expected {
            tracing::warn!(target: "vitaslop::status", "compile cache: {} does not match its layout - transpiling", self.path("cwasm").display());
            return None;
        }
        // SAFETY: the file is one this module wrote with `Module::serialize` into the game's own
        // cache directory, under a name that includes the build or compatibility epoch, and the layout's
        // hash just tied its contents to that layout; wasmtime also checks that it was compiled
        // by a compatible engine and refuses it otherwise. `deserialize_file` maps the file, so
        // it must not change under the module: this cache only ever replaces an entry by atomic
        // rename or deletes it, never modifies one in place, so the mapped file is the hashed one.
        match unsafe { Module::deserialize_file(engine, self.path("cwasm")) } {
            Ok(m) => Some((m, layout)),
            Err(e) => {
                tracing::warn!(target: "vitaslop::status", "compile cache: {} did not load ({e}) - transpiling", self.path("cwasm").display());
                None
            }
        }
    }

    /// Store `module` + `layout` as this entry, first deleting every entry from another build
    /// and every other entry of the same executable. Failures are logged, never raised.
    pub fn store(&self, module: &Module, layout: &Layout) {
        let result = (|| -> Result<(), String> {
            std::fs::create_dir_all(&self.dir).map_err(|e| e.to_string())?;
            for f in std::fs::read_dir(&self.dir).map_err(|e| e.to_string())?.flatten() {
                let n = f.file_name().to_string_lossy().into_owned();
                if n.ends_with(".tmp") {
                    let _ = std::fs::remove_file(f.path());
                    continue;
                }
                let stem = n.rsplit_once('.').map_or(n.as_str(), |(s, _)| s);
                let other_build = !stem.starts_with(&format!("{}-", self.build));
                let same_exec = stem.ends_with(&format!("-{}", self.exec));
                if other_build || (same_exec && stem != self.name) {
                    let _ = std::fs::remove_file(f.path());
                }
            }
            let bytes = module.serialize().map_err(|e| e.to_string())?;
            write_atomic(&self.path("cwasm"), &bytes)?;
            let text = serialize_layout(layout, fnv(&bytes));
            write_atomic(&self.path("layout"), text.as_bytes())?;
            tracing::info!(
                target: "vitaslop::status",
                "compile cache: stored {} ({} MB) - the next boot of this build skips the transpile and the compile",
                self.path("cwasm").display(),
                bytes.len() / (1024 * 1024)
            );
            Ok(())
        })();
        if let Err(e) = result {
            tracing::warn!(target: "vitaslop::status", "compile cache: could not store {} ({e}) - the next boot transpiles again", self.name);
        }
    }
}

/// Write `bytes` to `path` atomically: a temp file in the same directory, fsync,
/// rename over the destination. A failed write leaves the old file in place.
#[cfg(feature = "wasm")]
fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    let result = (|| -> Result<(), String> {
        let mut file = std::fs::File::create(&tmp).map_err(|e| e.to_string())?;
        file.write_all(bytes).map_err(|e| e.to_string())?;
        file.sync_all().map_err(|e| e.to_string())?;
        drop(file);
        std::fs::rename(&tmp, path).map_err(|e| e.to_string())?;
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}

#[cfg(all(test, feature = "wasm"))]
mod tests {
    use super::*;

    fn layout() -> Layout {
        Layout {
            funcs: vec![0x10000, 0x10040],
            mem_pages: 0x210,
            arm_word_off: Some(0x1234),
            mirror_off: None,
            dirty_off: Some(0x99),
            runtime_off: 0xabc,
            stubbed: vec![0x20000],
            stub_wasm_indices: vec![7],
            decode_gaps: vec![
                DecodeGap { addr: 0x10010, raw: 0xef00_0d42, reason: DecodeGapReason::Undecodable },
                DecodeGap {
                    addr: 0x10020,
                    raw: 0xf200_0a10,
                    reason: DecodeGapReason::Unsupported("VMUL".to_string()),
                },
                DecodeGap { addr: 0x10030, raw: 0, reason: DecodeGapReason::MissingTarget },
                DecodeGap { addr: 0x10038, raw: 0x1234, reason: DecodeGapReason::OperandShape },
                DecodeGap {
                    addr: 0x1003c,
                    raw: 0xe8d0_f001,
                    reason: DecodeGapReason::UnresolvedSwitch,
                },
            ],
        }
    }

    #[test]
    fn layout_round_trips_with_decode_gap_evidence() {
        let want = layout();
        let text = serialize_layout(&want, 0xdead_beef);
        let got = parse_layout(&text).expect("own layout parses");
        assert_eq!(got.funcs, want.funcs);
        assert_eq!(got.mem_pages, want.mem_pages);
        assert_eq!(got.arm_word_off, want.arm_word_off);
        assert_eq!(got.mirror_off, want.mirror_off);
        assert_eq!(got.dirty_off, want.dirty_off);
        assert_eq!(got.runtime_off, want.runtime_off);
        assert_eq!(got.stubbed, want.stubbed);
        assert_eq!(got.stub_wasm_indices, want.stub_wasm_indices);
        assert_eq!(got.decode_gaps, want.decode_gaps);
    }

    #[test]
    fn compat_epoch_names_entries_and_evicts_other_epochs() {
        let dir = std::env::temp_dir().join(format!("vitaslop-cache-epoch-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let engine = Engine::default();
        let module = Module::new(&engine, "(module)").expect("empty module compiles");
        let old = CompileCache::new_with_token(&dir, "eboot.bin", "epoch0").entry("settings");
        old.store(&module, &layout());
        assert!(old.path("cwasm").exists());
        let current =
            CompileCache::new_with_token(&dir, "eboot.bin", COMPAT_EPOCH).entry("settings");
        assert!(current.name.starts_with(&format!("{COMPAT_EPOCH}-")));
        current.store(&module, &layout());
        assert!(!old.path("cwasm").exists());
        assert!(!old.path("layout").exists());
        assert!(current.path("cwasm").exists());
        assert!(current.load(&engine).is_some());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_pre_version_layout_is_a_miss_not_a_misparse() {
        // The version-1 spelling: no version line, decode gaps as bare
        // addresses. It must not parse under the version-2 reader.
        let old = "funcs=10000\nmem_pages=210\narm_word_off=-\nmirror_off=-\ndirty_off=-\n\
                   runtime_off=abc\nstubbed=\nstub_wasm_indices=\ndecode_gaps=10010,10020\n\
                   cwasm=00000000deadbeef\n";
        assert!(parse_layout(old).is_none());
        // A future version is likewise a miss, not a guess.
        let future = serialize_layout(&layout(), 0).replacen(
            &format!("layout_version={LAYOUT_VERSION}"),
            "layout_version=99",
            1,
        );
        assert!(parse_layout(&future).is_none());
    }

    #[test]
    fn a_malformed_gap_entry_is_a_miss() {
        let text = serialize_layout(&layout(), 0);
        for bad in [
            "decode_gaps=10010",
            "decode_gaps=10010:0:bogus",
            "decode_gaps=10010:0:unsupported:zz",
            // Non-ASCII in the hex field is a miss, not a slicing panic.
            "decode_gaps=10010:0:unsupported:aéx",
        ] {
            let broken = text
                .lines()
                .map(|l| if l.starts_with("decode_gaps=") { bad } else { l })
                .collect::<Vec<_>>()
                .join("\n");
            assert!(parse_layout(&broken).is_none(), "{bad}");
        }
    }
}
