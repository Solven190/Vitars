//! The SceIoFilemgr virtual filesystem in `VitaState`, exercised directly via
//! the public io_* methods. The end-to-end proof on a real velf is
//! `vitars-conformance-harness/tests/vita_io.rs`; these cover the paths that
//! artifact does not (SEEK_CUR/END, append, truncate, bad fd, stderr).
use super::*;
use crate::world::DeterministicWorld;

fn state() -> VitaState {
    VitaState::new(0, 64, Box::new(DeterministicWorld::default()))
}

/// A backing built the way a real one must be: it lists paths in their own spelling
/// and resolves lookups through [`vfs_key`], exactly as an OPFS or disk backing has
/// to. Keying it by the raw path instead would make every mixed-case test pass
/// against a backing that could never work in practice.
struct MapBacking {
    /// Storage spelling -> bytes, in listing order.
    stored: Vec<(String, Vec<u8>)>,
    /// Normalised key -> index into `stored`.
    by_key: std::collections::HashMap<String, usize>,
    /// Normalised key -> host mtime, unix microseconds.
    mtimes: std::collections::HashMap<String, i64>,
}

impl MapBacking {
    fn new(files: &[(&str, Vec<u8>)]) -> Self {
        let stored: Vec<(String, Vec<u8>)> = files
            .iter()
            .map(|(p, b)| (p.to_string(), b.clone()))
            .collect();
        let by_key = stored
            .iter()
            .enumerate()
            .map(|(i, (p, _))| (vfs_key(p), i))
            .collect();
        MapBacking {
            stored,
            by_key,
            mtimes: std::collections::HashMap::new(),
        }
    }
    /// A backing whose files carry host mtimes, for the NEWER tests.
    fn with_mtimes(files: &[(&str, Vec<u8>)], mtimes: &[(&str, i64)]) -> Self {
        let mut b = Self::new(files);
        for (p, t) in mtimes {
            b.mtimes.insert(vfs_key(p), *t);
        }
        b
    }
    fn get(&self, key: &str) -> Option<&[u8]> {
        self.by_key.get(key).map(|&i| self.stored[i].1.as_slice())
    }
}

impl FileBacking for MapBacking {
    fn len(&self, key: &str) -> Option<usize> {
        self.get(key).map(|v| v.len())
    }
    fn read_at(&self, key: &str, off: usize, buf: &mut [u8]) -> usize {
        let Some(v) = self.get(key) else { return 0 };
        let end = (off + buf.len()).min(v.len());
        let n = end.saturating_sub(off);
        buf[..n].copy_from_slice(&v[off..end]);
        n
    }
    fn keys(&self) -> Vec<String> {
        self.stored.iter().map(|(p, _)| p.clone()).collect()
    }
    fn mtime(&self, key: &str) -> Option<std::time::SystemTime> {
        let us = u64::try_from(*self.mtimes.get(key)?).ok()?;
        std::time::SystemTime::UNIX_EPOCH
            .checked_add(std::time::Duration::from_micros(us))
    }
}

fn backed_state(path: &str, bytes: &[u8]) -> VitaState {
    let mut st = state();
    st.set_file_backing(Box::new(MapBacking::new(&[(path, bytes.to_vec())])));
    st
}

/// A lazily-backed file must be indistinguishable from a resident one through the
/// whole SceIo surface. This is the property the browser's memory budget rests on,
/// and every way it can go wrong is silent: a title that reads a truncated asset, or
/// sizes a buffer from a zero stat, fails somewhere else entirely.
#[test]
fn a_backed_file_reads_seeks_and_stats_like_a_resident_one() {
    let data: Vec<u8> = (0..=255u8).collect();
    let mut st = backed_state("ux0:/data/asset.bin", &data);

    // It exists, and its size is known WITHOUT reading it.
    assert_eq!(st.io_size("ux0:/data/asset.bin"), Some(256));

    let fd = st.io_open("ux0:/data/asset.bin", SCE_O_RDONLY);
    assert!(fd >= 0, "a backed file must open for reading");

    // Sequential reads advance the cursor and deliver the real bytes.
    assert_eq!(st.io_read(fd, 4), Some(vec![0, 1, 2, 3]));
    assert_eq!(st.io_read(fd, 4), Some(vec![4, 5, 6, 7]));

    // Seek from the end, then read across it: a short read at end of file must be
    // short, not padded, and must leave the cursor AT the end.
    assert_eq!(st.io_lseek(fd, -2, SCE_SEEK_END), 254);
    assert_eq!(st.io_read(fd, 8), Some(vec![254, 255]));
    assert_eq!(st.io_read(fd, 8), Some(vec![]));

    // Positional reads do not disturb the cursor.
    assert_eq!(st.io_lseek(fd, 10, SCE_SEEK_SET), 10);
    assert_eq!(st.io_pread(fd, 100, 3), Some(vec![100, 101, 102]));
    assert_eq!(st.io_read(fd, 2), Some(vec![10, 11]));
}

/// A write to a backed file faults it in and then behaves exactly as it always did.
/// Worth pinning because the fault-in is the one place the two storage models meet,
/// and a read-after-write that returned the ORIGINAL bytes would look like a
/// corrupted save rather than a filesystem bug.
#[test]
fn writing_a_backed_file_faults_it_in_and_read_after_write_is_exact() {
    let mut st = backed_state("ux0:/data/asset.bin", &[9u8; 16]);
    let fd = st.io_open("ux0:/data/asset.bin", SCE_O_RDWR);
    assert!(fd >= 0);
    assert_eq!(st.io_lseek(fd, 4, SCE_SEEK_SET), 4);
    assert_eq!(st.io_write(fd, &[1, 2, 3]), Some(3));
    assert_eq!(st.io_lseek(fd, 0, SCE_SEEK_SET), 0);
    assert_eq!(st.io_read(fd, 8), Some(vec![9, 9, 9, 9, 1, 2, 3, 9]));
    // Faulted in, so the inspection seam can now see it.
    assert_eq!(
        st.file_bytes("ux0:/data/asset.bin").map(|b| b.len()),
        Some(16)
    );
}

/// A backed file whose stored name has CAPITALS must be reachable by the guest, which
/// asks case-insensitively through an `app0:` mount.
///
/// This is the exact bug that shipped and cost the most to find. The guest filesystem
/// normalises every path (lowercased, `app0:` stripped) before it reaches a backing,
/// while storage keeps the name as written. Get the two out of step and the file is
/// either missing or reads as nothing - and what surfaces is a guest memory-access
/// trap 30,000 host calls later, with nothing anywhere pointing at the filesystem. It
/// went wrong twice in a row, in opposite directions, so both ends are pinned here.
#[test]
fn a_backed_file_is_reachable_through_a_mount_and_a_different_case() {
    let data: Vec<u8> = (0..64u8).collect();
    let mut st = state();
    st.set_file_backing(Box::new(MapBacking::new(&[(
        "PSP2/Data/Blob.BIN",
        data.clone(),
    )])));

    // The spelling the title actually uses: an app0: mount, and whatever case it feels
    // like. Every one of these is the same file.
    for path in [
        "app0:/PSP2/Data/Blob.BIN",
        "app0:/psp2/data/blob.bin",
        "PSP2/Data/Blob.BIN",
    ] {
        assert_eq!(st.io_size(path), Some(64), "size of {path}");
        let fd = st.io_open(path, SCE_O_RDONLY);
        assert!(fd >= 0, "{path} must open (got {fd})");
        assert_eq!(
            st.io_read(fd, 8),
            Some(vec![0, 1, 2, 3, 4, 5, 6, 7]),
            "read of {path}"
        );
    }
}

/// A backed file has to show up in a directory listing with its real size, because a
/// title enumerates its own data directory and sizes read buffers from what it finds.
#[test]
fn a_backed_file_appears_in_a_listing_with_its_size() {
    let mut st = backed_state("ux0:/data/Asset.BIN", &[0u8; 42]);
    let fd = st.io_dopen("ux0:/data");
    assert!(fd >= 0, "the implied directory of a backed file must open");
    let e = st.io_dread(fd).expect("a valid dir fd").expect("one entry");
    assert_eq!(e.name, "Asset.BIN", "the as-supplied spelling must survive");
    assert_eq!(e.size, 42);
    assert!(!e.is_dir);
}

#[test]
fn the_app0_root_is_a_directory() {
    let st = state();
    for path in ["app0:", "app0:/"] {
        assert!(st.io_is_dir(path), "{path:?} is the app0 root");
    }
    assert!(!st.io_is_dir(""), "a bare empty path is not a directory");
}

#[test]
fn an_archive_only_directory_is_a_directory() {
    let mut st = state();
    st.fs
        .archived
        .insert("assets/dir/file.bin".to_string(), (0, 0));
    assert!(st.io_is_dir("app0:/assets/dir"));
}

#[test]
fn write_then_read_back_via_the_vfs() {
    let mut st = state();
    let fd = st.io_open("ux0:/a", SCE_O_WRONLY | SCE_O_CREAT);
    assert!(fd >= 3);
    assert_eq!(st.io_write(fd, b"abcdef"), Some(6));
    assert_eq!(st.io_close(fd), 0);
    assert_eq!(st.io_size("ux0:/a"), Some(6));

    let r = st.io_open("ux0:/a", SCE_O_RDONLY);
    assert_eq!(st.io_lseek(r, 2, SCE_SEEK_SET), 2);
    assert_eq!(st.io_read(r, 100).as_deref(), Some(&b"cdef"[..]));
    // At EOF a further read is empty, not an error.
    assert_eq!(st.io_read(r, 100).as_deref(), Some(&b""[..]));
    st.io_close(r);
}

#[test]
fn doubled_slashes_and_dot_segments_resolve_to_the_same_file() {
    // A title that joins a dir with a trailing `/` to a subpath with a leading `/`
    // produces `//`; a real Vita FS collapses it. The font-load path
    // `app0:/usrdir//ui/fonts//x.ttf` regressed a whole title before this
    // normalization landed (font missed -> every glyph "missing" -> null-glyph copy).
    let mut st = state();
    st.add_file("app0:/usrdir/ui/fonts/x.ttf", b"FONTDATA".to_vec());
    assert_eq!(
        st.read_file("app0:/usrdir//ui/fonts//x.ttf").as_deref(),
        Some(&b"FONTDATA"[..])
    );
    // `.` and `..` segments resolve too, and open() shares the same key.
    assert_eq!(
        st.read_file("app0:/usrdir/./ui/bogus/../fonts/x.ttf")
            .as_deref(),
        Some(&b"FONTDATA"[..])
    );
    assert!(st.io_open("app0:/usrdir//ui/fonts//x.ttf", SCE_O_RDONLY) >= 3);
}

#[test]
fn seek_cur_end_and_negative_is_error() {
    let mut st = state();
    st.add_file("app0:/f", b"0123456789".to_vec());
    let fd = st.io_open("app0:/f", SCE_O_RDONLY);
    assert_eq!(st.io_lseek(fd, 3, SCE_SEEK_SET), 3);
    assert_eq!(st.io_lseek(fd, 2, SCE_SEEK_CUR), 5);
    assert_eq!(st.io_lseek(fd, -1, SCE_SEEK_END), 9);
    assert_eq!(st.io_read(fd, 4).as_deref(), Some(&b"9"[..]));
    // Seeking before the start is a negative errno, leaving the cursor put.
    assert!(st.io_lseek(fd, -100, SCE_SEEK_SET) < 0);
}

#[test]
fn append_seeks_to_end_and_truncate_clears() {
    let mut st = state();
    st.add_file("ux0:/log", b"head".to_vec());
    let a = st.io_open("ux0:/log", SCE_O_WRONLY | SCE_O_APPEND);
    assert_eq!(st.io_write(a, b"-tail"), Some(5));
    st.io_close(a);
    assert_eq!(st.file_bytes("ux0:/log"), Some(&b"head-tail"[..]));

    // Opening with TRUNC discards the old contents.
    let t = st.io_open("ux0:/log", SCE_O_WRONLY | SCE_O_TRUNC);
    assert_eq!(st.io_write(t, b"new"), Some(3));
    st.io_close(t);
    assert_eq!(st.file_bytes("ux0:/log"), Some(&b"new"[..]));
}

#[test]
fn missing_file_and_bad_fd_are_errors() {
    let mut st = state();
    assert!(st.io_open("app0:/nope", SCE_O_RDONLY) < 0);
    assert!(st.io_read(999, 4).is_none());
    assert!(st.io_write(999, b"x").is_none());
    assert!(st.io_lseek(999, 0, SCE_SEEK_SET) < 0);
    assert!(st.io_close(999) < 0);
}

#[test]
fn uppercase_app0_mount_finds_the_same_file() {
    // Titles spell the mount both ways; both must resolve to the same key.
    let mut st = state();
    st.add_file("Disc/Data/File.bin", b"x".to_vec());
    assert!(st.io_open("APP0:Disc/Data/File.bin", SCE_O_RDONLY) >= 3);
    assert!(st.io_open("app0:/disc/data/file.bin", SCE_O_RDONLY) >= 3);
    assert_eq!(st.io_size("APP0:Disc/Data/File.bin"), Some(1));
}

/// An add-on's files appear under `addcont0:/<dir>/` beside the title's own (served by a
/// second backing), a listing of `addcont0:` names each installed add-on as a directory
/// in its own spelling, and only an installed add-on is reported entitled.
#[test]
fn an_addon_is_listed_and_read_under_its_mount() {
    let mut st = state();
    st.set_file_backing(Box::new(MapBacking::new(&[("data/base.bin", vec![1; 4])])));
    assert_eq!(
        st.io_dopen("addcont0:"),
        SCE_ERROR_ERRNO_ENOENT,
        "no add-on, no mount"
    );
    st.add_addcont(
        "PACK000000000001",
        Box::new(MapBacking::new(&[
            ("Costume.bcm", vec![7, 8, 9]),
            ("sce_sys/param.sfo", vec![0; 2]),
        ])),
    );
    assert!(st.has_addcont("pack000000000001") && !st.has_addcont("PACK000000000002"));
    let fd = st.io_dopen("addcont0:");
    let e = st.io_dread(fd).unwrap().unwrap();
    assert_eq!((e.name.as_str(), e.is_dir), ("PACK000000000001", true));
    assert_eq!(st.io_dread(fd), Some(None));
    // Both separators, any case - and the title's own files are untouched.
    assert_eq!(
        st.read_file("addcont0:PACK000000000001/costume.bcm")
            .as_deref(),
        Some(&[7u8, 8, 9][..])
    );
    assert_eq!(
        st.read_file("addcont0:/pack000000000001/Costume.bcm")
            .as_deref(),
        Some(&[7u8, 8, 9][..])
    );
    assert_eq!(
        st.read_file("app0:data/base.bin").as_deref(),
        Some(&[1u8; 4][..])
    );
    assert!(
        st.read_file("costume.bcm").is_none(),
        "an add-on's files are not the title's"
    );
}

#[test]
fn dopen_lists_children_with_original_case() {
    let mut st = state();
    st.add_file("Disc/Course/Course_601/a.dat", vec![0; 3]);
    st.add_file("Disc/Course/Course_601/b.dat", vec![0; 4]);
    st.add_file("Disc/Course/Course_700/a.dat", vec![0; 5]);
    st.add_file("Disc/Course/Readme.txt", vec![0; 7]);

    let fd = st.io_dopen("APP0:Disc/Course");
    assert!(fd >= 3);
    // Ordered by lowercased name; subdirectories deduplicated; names keep the
    // original mixed case a title's glob (e.g. `Course_*`) expects.
    let e1 = st.io_dread(fd).unwrap().unwrap();
    assert_eq!(
        (e1.name.as_str(), e1.is_dir, e1.size),
        ("Course_601", true, 0)
    );
    let e2 = st.io_dread(fd).unwrap().unwrap();
    assert_eq!(
        (e2.name.as_str(), e2.is_dir, e2.size),
        ("Course_700", true, 0)
    );
    let e3 = st.io_dread(fd).unwrap().unwrap();
    assert_eq!(
        (e3.name.as_str(), e3.is_dir, e3.size),
        ("Readme.txt", false, 7)
    );
    // Exhausted: end-of-listing, repeatably.
    assert_eq!(st.io_dread(fd), Some(None));
    assert_eq!(st.io_dread(fd), Some(None));
    assert_eq!(st.io_dclose(fd), 0);
    // Closed (and never-opened) descriptors are bad.
    assert!(st.io_dread(fd).is_none());
    assert!(st.io_dclose(fd) < 0);
}

#[test]
fn dopen_of_a_subdir_and_missing_dir() {
    let mut st = state();
    st.add_file("Disc/Course/Course_601/Deep/x.bin", vec![0; 2]);
    // A trailing slash and mixed-case path still resolve.
    let fd = st.io_dopen("app0:Disc/COURSE/Course_601/");
    assert!(fd >= 3);
    let e = st.io_dread(fd).unwrap().unwrap();
    assert_eq!((e.name.as_str(), e.is_dir), ("Deep", true));
    assert_eq!(st.io_dread(fd), Some(None));
    st.io_dclose(fd);
    // Nothing under the path: a negative errno.
    assert!(st.io_dopen("app0:Disc/Nope") < 0);
    // A file fd is not a directory fd and vice versa.
    let ffd = st.io_open("app0:disc/course/course_601/deep/x.bin", SCE_O_RDONLY);
    assert!(st.io_dread(ffd).is_none());
}

#[test]
fn fd_one_and_two_route_to_captured_console() {
    let mut st = state();
    assert_eq!(st.io_write(FD_STDOUT, b"out"), Some(3));
    assert_eq!(st.io_write(FD_STDERR, b"err"), Some(3));
    assert_eq!(st.capture.stdout, b"out");
    assert_eq!(st.capture.stderr, b"err");
}

#[test]
fn pread_is_positioned_and_leaves_the_cursor_put() {
    // sceIoPread reads at an absolute offset without disturbing the descriptor
    // cursor - the AT9 music streamer relies on this to pull the header and then
    // interleave chunk reads on one shared fd.
    let mut st = state();
    st.add_file("app0:/song.at9", b"RIFF....fmt ....data".to_vec());
    let fd = st.io_open("app0:/song.at9", SCE_O_RDONLY);
    // A normal read advances the cursor to 4.
    assert_eq!(st.io_read(fd, 4).as_deref(), Some(&b"RIFF"[..]));
    // pread at offset 8 does not move the cursor...
    assert_eq!(st.io_pread(fd, 8, 4).as_deref(), Some(&b"fmt "[..]));
    // ...so the next sequential read continues from 4.
    assert_eq!(st.io_read(fd, 4).as_deref(), Some(&b"...."[..]));
    // Reading past the end clamps to the available bytes.
    assert_eq!(st.io_pread(fd, 16, 100).as_deref(), Some(&b"data"[..]));
    // A bad fd yields None (mapped to EBADF by the handler).
    assert!(st.io_pread(999, 0, 4).is_none());
}

#[test]
fn pwrite_is_positioned_and_extends_with_zeros() {
    let mut st = state();
    st.add_file("ux0:/save.bin", vec![0u8; 4]);
    let fd = st.io_open("ux0:/save.bin", SCE_O_RDWR);
    // Positioned write past the current end zero-fills the gap.
    assert_eq!(st.io_pwrite(fd, 6, b"AB"), Some(2));
    assert_eq!(
        st.file_bytes("ux0:/save.bin"),
        Some(&[0, 0, 0, 0, 0, 0, b'A', b'B'][..])
    );
    // The cursor is untouched, so a sequential read still starts at 0.
    assert_eq!(st.io_read(fd, 2).as_deref(), Some(&[0, 0][..]));
}

// FIOS2 overlay resolution

fn overlay_rec(kind: u8, dst: &str, src: &str) -> FiosOverlay {
    FiosOverlay {
        id: 0,
        kind,
        order: 0,
        pid: 0,
        dst: dst.into(),
        src: src.into(),
    }
}

fn mtime_override(year: u16) -> FileStatOverride {
    let mut raw = [0u8; 16];
    raw[0..2].copy_from_slice(&year.to_le_bytes());
    raw[2..4].copy_from_slice(&1u16.to_le_bytes());
    raw[4..6].copy_from_slice(&1u16.to_le_bytes());
    FileStatOverride {
        mode: None,
        attr: None,
        times: [None, None, Some(raw)],
        size: None,
    }
}

#[test]
fn newer_overlay_compares_stored_mtimes_and_ties_to_dst() {
    let mut st = state();
    st.add_file("app0:data/file", b"dst".to_vec());
    st.add_file("ux0:overlay/file", b"src".to_vec());
    st.fios_overlay_add(overlay_rec(
        SCE_FIOS_OVERLAY_TYPE_NEWER,
        "app0:data",
        "ux0:overlay",
    ))
    .unwrap();
    // No overrides yet: dst wins.
    assert_eq!(st.fios_resolve("app0:data/file", 0, 255), "app0:data/file");
    assert_eq!(st.io_chstat("app0:data/file", mtime_override(2020)), 0);
    assert_eq!(st.io_chstat("ux0:overlay/file", mtime_override(2021)), 0);
    assert_eq!(st.fios_resolve("app0:data/file", 0, 255), "ux0:overlay/file");
    // Tie and older src both keep dst.
    assert_eq!(st.io_chstat("ux0:overlay/file", mtime_override(2020)), 0);
    assert_eq!(st.fios_resolve("app0:data/file", 0, 255), "app0:data/file");
    assert_eq!(st.io_chstat("ux0:overlay/file", mtime_override(2019)), 0);
    assert_eq!(st.fios_resolve("app0:data/file", 0, 255), "app0:data/file");
}

// Unix microseconds: 2024-01-01T00:00:00Z and 2025-01-01T00:00:00Z.
const MTIME_2024: i64 = 1_704_067_200_000_000;
const MTIME_2025: i64 = 1_735_689_600_000_000;

fn newer_overlay() -> FiosOverlay {
    overlay_rec(SCE_FIOS_OVERLAY_TYPE_NEWER, "app0:data", "ux0:overlay")
}

#[test]
fn newer_overlay_compares_real_mtimes_and_ties_to_dst() {
    let mut st = state();
    st.add_file_with_mtime("app0:data/file", b"dst".to_vec(), Some(MTIME_2024));
    st.add_file_with_mtime("ux0:overlay/file", b"src".to_vec(), Some(MTIME_2025));
    st.fios_overlay_add(newer_overlay()).unwrap();
    // The newer copy wins, whichever side holds it.
    assert_eq!(st.fios_resolve("app0:data/file", 0, 255), "ux0:overlay/file");
    st.add_file_with_mtime("app0:data/file", b"dst".to_vec(), Some(MTIME_2025));
    st.add_file_with_mtime("ux0:overlay/file", b"src".to_vec(), Some(MTIME_2024));
    assert_eq!(st.fios_resolve("app0:data/file", 0, 255), "app0:data/file");
    // Equal mtimes tie to dst - the vitasdk wording is "use the source path
    // when it is newer ...; otherwise use the destination path".
    st.add_file_with_mtime("ux0:overlay/file", b"src".to_vec(), Some(MTIME_2025));
    assert_eq!(st.fios_resolve("app0:data/file", 0, 255), "app0:data/file");
}

#[test]
fn newer_overlay_with_a_missing_mtime_on_either_side_keeps_dst() {
    let mut st = state();
    st.add_file_with_mtime("app0:data/file", b"dst".to_vec(), Some(MTIME_2024));
    st.add_file("ux0:overlay/file", b"src".to_vec());
    st.fios_overlay_add(newer_overlay()).unwrap();
    // src's age is unknown: it is never "newer".
    assert_eq!(st.fios_resolve("app0:data/file", 0, 255), "app0:data/file");
    // And the other way round: dst's age unknown, src dated, still dst.
    st.add_file("app0:data/file", b"dst".to_vec());
    st.add_file_with_mtime("ux0:overlay/file", b"src".to_vec(), Some(MTIME_2025));
    assert_eq!(st.fios_resolve("app0:data/file", 0, 255), "app0:data/file");
}

#[test]
fn newer_overlay_with_one_copy_missing_takes_the_copy_that_exists() {
    let mut st = state();
    st.add_file_with_mtime("ux0:overlay/file", b"src".to_vec(), Some(MTIME_2025));
    st.fios_overlay_add(newer_overlay()).unwrap();
    assert_eq!(st.fios_resolve("app0:data/file", 0, 255), "ux0:overlay/file");
    let mut st = state();
    st.add_file_with_mtime("app0:data/file", b"dst".to_vec(), Some(MTIME_2024));
    st.fios_overlay_add(newer_overlay()).unwrap();
    assert_eq!(st.fios_resolve("app0:data/file", 0, 255), "app0:data/file");
}

#[test]
fn newer_overlay_compares_backed_files_by_their_host_mtimes() {
    let mut st = state();
    st.add_file_with_mtime("app0:data/file", b"dst".to_vec(), Some(MTIME_2025));
    st.set_file_backing(Box::new(MapBacking::with_mtimes(
        &[("ux0:overlay/file", b"src".to_vec())],
        &[("ux0:overlay/file", MTIME_2024)],
    )));
    st.fios_overlay_add(newer_overlay()).unwrap();
    // The backed copy is older: dst wins.
    assert_eq!(st.fios_resolve("app0:data/file", 0, 255), "app0:data/file");
    let mut st = state();
    st.add_file_with_mtime("app0:data/file", b"dst".to_vec(), Some(MTIME_2024));
    st.set_file_backing(Box::new(MapBacking::with_mtimes(
        &[("ux0:overlay/file", b"src".to_vec())],
        &[("ux0:overlay/file", MTIME_2025)],
    )));
    st.fios_overlay_add(newer_overlay()).unwrap();
    assert_eq!(st.fios_resolve("app0:data/file", 0, 255), "ux0:overlay/file");
}

#[test]
fn a_chstat_override_shadows_the_real_mtime_for_newer() {
    let mut st = state();
    st.add_file_with_mtime("app0:data/file", b"dst".to_vec(), Some(MTIME_2025));
    st.add_file_with_mtime("ux0:overlay/file", b"src".to_vec(), Some(MTIME_2024));
    st.fios_overlay_add(newer_overlay()).unwrap();
    // Real mtimes say dst is newer.
    assert_eq!(st.fios_resolve("app0:data/file", 0, 255), "app0:data/file");
    // An override dating src to 2030 shadows its older real mtime.
    assert_eq!(st.io_chstat("ux0:overlay/file", mtime_override(2030)), 0);
    assert_eq!(st.fios_resolve("app0:data/file", 0, 255), "ux0:overlay/file");
    // And an override dating dst to 2031 shadows back. Dating the
    // shadowed copy goes through the thread-disable route: a chstat on
    // the overlaid path itself lands on the copy the guest sees (src).
    st.fios_overlay_set_disabled(true);
    assert_eq!(st.io_chstat("app0:data/file", mtime_override(2031)), 0);
    st.fios_overlay_set_disabled(false);
    assert_eq!(st.fios_resolve("app0:data/file", 0, 255), "app0:data/file");
}

#[test]
fn an_invalid_chstat_mtime_is_unknowable_not_old() {
    let mut st = state();
    st.add_file_with_mtime("app0:data/file", b"dst".to_vec(), Some(MTIME_2024));
    st.add_file_with_mtime("ux0:overlay/file", b"src".to_vec(), Some(MTIME_2025));
    st.fios_overlay_add(newer_overlay()).unwrap();
    // Real mtimes say src is newer.
    assert_eq!(st.fios_resolve("app0:data/file", 0, 255), "ux0:overlay/file");
    // An override with month 13 is not a date: it is ignored, and the real
    // mtime underneath still decides.
    let mut bad = mtime_override(2030);
    bad.times[2].as_mut().unwrap()[2..4].copy_from_slice(&13u16.to_le_bytes());
    assert_eq!(st.io_chstat("ux0:overlay/file", bad), 0);
    assert_eq!(st.fios_resolve("app0:data/file", 0, 255), "ux0:overlay/file");
}

#[test]
fn newer_overlay_resolves_directories_by_mtime_too() {
    let mut st = state();
    assert_eq!(st.io_mkdir("app0:data/dir"), 0);
    assert_eq!(st.io_mkdir("ux0:overlay/dir"), 0);
    st.fios_overlay_add(newer_overlay()).unwrap();
    // Both directories were just created on the same unmoving test clock, so
    // their stamps tie and dst wins.
    assert_eq!(st.fios_resolve("app0:data/dir", 0, 255), "app0:data/dir");
    // A chstat mtime on the src directory makes it newer.
    assert_eq!(st.io_chstat("ux0:overlay/dir", mtime_override(2030)), 0);
    assert_eq!(st.fios_resolve("app0:data/dir", 0, 255), "ux0:overlay/dir");
    // Equal overrides tie back to dst. As above, dating the shadowed
    // directory takes the thread-disable route.
    st.fios_overlay_set_disabled(true);
    assert_eq!(st.io_chstat("app0:data/dir", mtime_override(2030)), 0);
    st.fios_overlay_set_disabled(false);
    assert_eq!(st.fios_resolve("app0:data/dir", 0, 255), "app0:data/dir");
}

/// Renaming a directory moves its metadata with it, as a file rename does:
/// the chstat override and mtime of the directory itself, of an explicit
/// subdirectory, and of a subdirectory only implied by its contents. Left
/// behind, the override would vanish from the renamed tree (FIOS2 NEWER and
/// `sceIoGetstat` would read the directory as undated) and a directory later
/// created at the old path would inherit it.
#[test]
fn directory_rename_carries_chstat_and_mtime() {
    let mut st = state();
    assert_eq!(st.io_mkdir("ux0:/old"), 0);
    assert_eq!(st.io_mkdir("ux0:/old/sub"), 0);
    assert_eq!(st.io_mkdir("ux0:/old/plain"), 0);
    assert_eq!(st.io_mkdir("ux0:/old/SubDir"), 0);
    st.add_file("ux0:/old/sub/file", b"x".to_vec());
    st.add_file("ux0:/old/implied/file", b"y".to_vec());
    let mut root = mtime_override(2030);
    root.mode = Some(0o40755);
    assert_eq!(st.io_chstat("ux0:/old", root.clone()), 0);
    assert_eq!(st.io_chstat("ux0:/old/sub", mtime_override(2031)), 0);
    assert_eq!(st.io_chstat("ux0:/old/implied", mtime_override(2032)), 0);
    st.fs.set_mtime("ux0:/old", MTIME_2024);
    st.fs.set_mtime("ux0:/old/plain", MTIME_2025);
    let root_mtime = st.io_mtime_us("ux0:/old");
    let sub_mtime = st.io_mtime_us("ux0:/old/sub");
    let implied_mtime = st.io_mtime_us("ux0:/old/implied");

    assert_eq!(st.io_rename("ux0:/old", "ux0:/new"), 0);

    assert_eq!(st.io_stat_override("ux0:/new"), Some(&root));
    assert_eq!(st.io_mtime_us("ux0:/new"), root_mtime);
    assert_eq!(
        st.io_stat_override("ux0:/new/sub"),
        Some(&mtime_override(2031))
    );
    assert_eq!(st.io_mtime_us("ux0:/new/sub"), sub_mtime);
    assert_eq!(
        st.io_stat_override("ux0:/new/implied"),
        Some(&mtime_override(2032))
    );
    assert_eq!(st.io_mtime_us("ux0:/new/implied"), implied_mtime);
    // A subdirectory with no override keeps its real mtime, not the clock's.
    assert_eq!(st.io_mtime_us("ux0:/new/plain"), Some(MTIME_2025));
    assert_eq!(st.file_bytes("ux0:/new/sub/file"), Some(&b"x"[..]));
    // An empty subdirectory keeps its original-case listing name too.
    let fd = st.io_dopen("ux0:/new");
    assert!(fd >= 3);
    let mut names = Vec::new();
    while let Some(entry) = st.io_dread(fd).expect("a valid dir fd") {
        names.push(entry.name);
    }
    assert!(
        names.iter().any(|n| n == "SubDir"),
        "listing names: {names:?}"
    );
    // Nothing is left at the old path for a later directory to inherit.
    for old in [
        "ux0:/old",
        "ux0:/old/sub",
        "ux0:/old/plain",
        "ux0:/old/implied",
    ] {
        assert_eq!(st.io_stat_override(old), None, "{old} override left behind");
        assert_eq!(st.io_mtime_us(old), None, "{old} mtime left behind");
    }
    // A directory cannot be renamed into its own subtree.
    assert_eq!(
        st.io_rename("ux0:/new", "ux0:/new/inner"),
        SCE_ERROR_ERRNO_EINVAL
    );
    assert_eq!(st.io_stat_override("ux0:/new"), Some(&root));
    // The same under `app0:`, whose mount the keys strip.
    assert_eq!(st.io_mkdir("app0:/old2"), 0);
    assert_eq!(st.io_mkdir("app0:/old2/Sub2"), 0);
    assert_eq!(st.io_chstat("app0:/old2/Sub2", mtime_override(2033)), 0);
    assert_eq!(st.io_rename("app0:/old2", "app0:/new2"), 0);
    assert_eq!(
        st.io_stat_override("app0:/new2/Sub2"),
        Some(&mtime_override(2033))
    );
    let fd = st.io_dopen("app0:/new2");
    assert!(fd >= 3);
    let entry = st.io_dread(fd).expect("a valid dir fd").expect("one entry");
    assert_eq!(entry.name, "Sub2");
}

#[test]
fn a_guest_write_stamps_the_file_newer_than_an_older_write() {
    let mut st = state();
    st.set_preemptive(true);
    st.add_file("app0:data/file", b"dst".to_vec());
    st.add_file("ux0:overlay/file", b"src".to_vec());
    st.fios_overlay_add(newer_overlay()).unwrap();
    // Neither copy has an age: dst wins.
    assert_eq!(st.fios_resolve("app0:data/file", 0, 255), "app0:data/file");
    // Writing dst stamps it; advancing the guest clock and writing src
    // stamps src newer, and the same again the other way round. The
    // writes name each copy directly, so application overlays are
    // disabled for them - an ordinary open would resolve to whichever
    // copy is currently newer instead of the one named.
    st.fios_overlay_set_disabled(true);
    let fd = st.io_open("app0:data/file", SCE_O_RDWR);
    assert!(fd >= 3);
    assert_eq!(st.io_write(fd, b"dst"), Some(3));
    st.io_close(fd);
    st.charge_cpu_quantum(1_000_000);
    let fd = st.io_open("ux0:overlay/file", SCE_O_RDWR);
    assert!(fd >= 3);
    assert_eq!(st.io_write(fd, b"src"), Some(3));
    st.io_close(fd);
    st.fios_overlay_set_disabled(false);
    assert_eq!(st.fios_resolve("app0:data/file", 0, 255), "ux0:overlay/file");
    st.charge_cpu_quantum(1_000_000);
    st.fios_overlay_set_disabled(true);
    let fd = st.io_open("app0:data/file", SCE_O_RDWR);
    assert!(fd >= 3);
    assert_eq!(st.io_write(fd, b"dst"), Some(3));
    st.io_close(fd);
    st.fios_overlay_set_disabled(false);
    assert_eq!(st.fios_resolve("app0:data/file", 0, 255), "app0:data/file");
}

#[test]
fn writable_overlay_write_intent_never_falls_back_to_dst() {
    let mut st = state();
    st.add_file("app0:data/file", b"dst".to_vec());
    st.fios_overlay_add(overlay_rec(
        SCE_FIOS_OVERLAY_TYPE_WRITABLE,
        "app0:data",
        "ux0:overlay",
    ))
    .unwrap();
    // A read resolve falls back while src is empty; a write resolve
    // lands in src so the new file appears there.
    assert_eq!(st.fios_resolve("app0:data/file", 0, 255), "app0:data/file");
    assert_eq!(
        st.fios_resolve_with_intent("app0:data/file", 0, 255, FiosResolveIntent::Write),
        "ux0:overlay/file"
    );
    st.add_file("ux0:overlay/file", b"src".to_vec());
    assert_eq!(st.fios_resolve("app0:data/file", 0, 255), "ux0:overlay/file");
}

#[test]
fn overlay_resolution_normalizes_escape_attempts() {
    let mut st = state();
    st.fios_overlay_add(overlay_rec(
        SCE_FIOS_OVERLAY_TYPE_OPAQUE,
        "app0:data",
        "ux0:overlay",
    ))
    .unwrap();
    assert_eq!(st.fios_resolve("app0:data/../secret", 0, 255), "app0:secret");
    assert_eq!(
        st.fios_resolve(r"app0:data\file", 0, 255),
        "ux0:overlay/file"
    );
    assert_eq!(
        st.fios_resolve("app0:data/sub/../../secret", 0, 255),
        "app0:secret"
    );
}

#[test]
fn ordinary_open_and_stat_apply_overlays() {
    // A title registers an overlay, then reaches the remapped tree through
    // ordinary SceIo (or a system service opening on its behalf, as the
    // movie player does): the open and the stat must land on the overlay
    // copy, not miss on the shadowed original. Internal raw reads stay
    // raw, so system data under an overlaid prefix is not redirected.
    let mut st = state();
    st.add_file("app0:data/file", b"dst".to_vec());
    st.add_file("ux0:overlay/file", b"src-longer".to_vec());
    st.fios_overlay_add(overlay_rec(
        SCE_FIOS_OVERLAY_TYPE_TRANSLUCENT,
        "app0:data",
        "ux0:overlay",
    ))
    .unwrap();
    assert_eq!(st.io_size("app0:data/file"), Some(10));
    let fd = st.io_open("app0:data/file", SCE_O_RDONLY);
    assert!(fd >= 3);
    assert_eq!(st.io_read(fd, 16), Some(b"src-longer".to_vec()));
    st.io_close(fd);
    // The raw internal view still names the file it names.
    assert_eq!(st.read_file("app0:data/file").as_deref(), Some(&b"dst"[..]));
    // A thread that disabled application overlays reaches the original.
    st.fios_overlay_set_disabled(true);
    assert_eq!(st.io_size("app0:data/file"), Some(3));
    let fd = st.io_open("app0:data/file", SCE_O_RDONLY);
    assert!(fd >= 3);
    assert_eq!(st.io_read(fd, 16), Some(b"dst".to_vec()));
    st.io_close(fd);
    st.fios_overlay_set_disabled(false);

    // A write open through a writable overlay creates in src, never in
    // the shadowed dst tree; a read open still falls back while src is
    // empty.
    let mut st = state();
    st.add_file("app0:data/file", b"dst".to_vec());
    st.fios_overlay_add(overlay_rec(
        SCE_FIOS_OVERLAY_TYPE_WRITABLE,
        "app0:data",
        "ux0:overlay",
    ))
    .unwrap();
    assert_eq!(st.io_size("app0:data/file"), Some(3));
    let fd = st.io_open("app0:data/new", SCE_O_WRONLY | SCE_O_CREAT);
    assert!(fd >= 3);
    assert_eq!(st.io_write(fd, b"new"), Some(3));
    st.io_close(fd);
    assert_eq!(st.file_bytes("ux0:overlay/new"), Some(&b"new"[..]));
    assert_eq!(st.file_bytes("app0:data/new"), None);
    assert_eq!(st.io_size("app0:data/new"), Some(3));
}

#[test]
fn guest_whole_file_reads_apply_overlays() {
    // Services handed a guest path and reading the file whole (a font, a
    // photo export, a screenshot overlay, a LiveArea replacement) see the
    // copy SceIo would open; the raw internal read still names its file.
    let mut st = state();
    st.add_file("app0:data/file", b"dst".to_vec());
    st.add_file("ux0:overlay/file", b"src-longer".to_vec());
    st.fios_overlay_add(overlay_rec(
        SCE_FIOS_OVERLAY_TYPE_TRANSLUCENT,
        "app0:data",
        "ux0:overlay",
    ))
    .unwrap();
    assert_eq!(
        st.read_guest_file("app0:data/file").as_deref(),
        Some(&b"src-longer"[..])
    );
    assert_eq!(st.read_file("app0:data/file").as_deref(), Some(&b"dst"[..]));
    // A thread that disabled application overlays reads the original.
    st.fios_overlay_set_disabled(true);
    assert_eq!(
        st.read_guest_file("app0:data/file").as_deref(),
        Some(&b"dst"[..])
    );
    st.fios_overlay_set_disabled(false);
    // An opaque overlay hides the original even when src holds nothing.
    let mut st = state();
    st.add_file("app0:data/file", b"dst".to_vec());
    st.fios_overlay_add(overlay_rec(
        SCE_FIOS_OVERLAY_TYPE_OPAQUE,
        "app0:data",
        "ux0:overlay",
    ))
    .unwrap();
    assert_eq!(st.read_guest_file("app0:data/file"), None);
}

#[test]
fn ordinary_mutating_ops_apply_overlays() {
    // The mutating half of the ordinary SceIo surface resolves through the
    // overlays too, so a title managing files under a remapped tree acts on
    // the same copy its opens and stats see.
    let mut st = state();
    st.fios_overlay_add(overlay_rec(
        SCE_FIOS_OVERLAY_TYPE_WRITABLE,
        "app0:data",
        "ux0:overlay",
    ))
    .unwrap();
    // Mkdir is a creation: it lands in src, never in the shadowed tree,
    // and a file created inside it follows.
    assert_eq!(st.io_mkdir("app0:data/dir"), 0);
    assert!(st.io_is_dir("ux0:overlay/dir"));
    assert!(!st.io_is_dir("app0:data/dir"));
    let fd = st.io_open("app0:data/dir/file", SCE_O_WRONLY | SCE_O_CREAT);
    assert!(fd >= 3);
    assert_eq!(st.io_write(fd, b"x"), Some(1));
    st.io_close(fd);
    assert_eq!(st.file_bytes("ux0:overlay/dir/file"), Some(&b"x"[..]));
    // Remove and rmdir act on the copy the guest sees: the src copies go,
    // and nothing is left behind in dst.
    assert_eq!(st.io_remove("app0:data/dir/file"), 0);
    assert_eq!(st.file_bytes("ux0:overlay/dir/file"), None);
    assert_eq!(st.io_rmdir("app0:data/dir"), 0);
    assert!(!st.io_is_dir("ux0:overlay/dir"));
    assert_eq!(st.io_rmdir("app0:data/dir"), SCE_ERROR_ERRNO_ENOENT);

    // Rename moves the seen copy to a write-resolved destination: a file
    // only in the shadowed tree moves into src under its new name.
    st.add_file("app0:data/old", b"dst".to_vec());
    assert_eq!(st.io_rename("app0:data/old", "app0:data/new"), 0);
    assert_eq!(st.file_bytes("app0:data/old"), None);
    assert_eq!(st.file_bytes("ux0:overlay/new"), Some(&b"dst"[..]));
    assert_eq!(st.io_size("app0:data/new"), Some(3));

    // Chstat records on the seen copy, so the override a later getstat
    // reads back is the one that was set: the src copy here, since it is
    // the one read resolution picks.
    assert_eq!(st.io_chstat("app0:data/new", mtime_override(2030)), 0);
    assert_eq!(
        st.io_stat_override("ux0:overlay/new"),
        Some(&mtime_override(2030))
    );
    assert_eq!(st.io_stat_override("app0:data/new"), None);

    // A name the guest already sees in the shadowed tree refuses
    // creation and rename-onto, even though src does not hold it yet.
    st.add_file("app0:data/taken", b"dst".to_vec());
    assert_eq!(st.io_mkdir("app0:data/taken"), SCE_ERROR_ERRNO_EEXIST);
    assert_eq!(
        st.io_rename("app0:data/new", "app0:data/taken"),
        SCE_ERROR_ERRNO_EEXIST
    );
    assert_eq!(st.file_bytes("ux0:overlay/taken"), None);
    // Renaming a path onto itself is a no-op, not a move between trees.
    assert_eq!(st.io_rename("app0:data/taken", "app0:data/taken"), 0);
    assert_eq!(st.file_bytes("app0:data/taken"), Some(&b"dst"[..]));

    // A directory created and renamed through the overlay keeps its
    // mixed-case listing names: the src spelling here omits the mount
    // slash, which must not misalign the recorded original names.
    assert_eq!(st.io_mkdir("app0:data/Dir"), 0);
    assert_eq!(st.io_mkdir("app0:data/Dir/Sub"), 0);
    assert_eq!(st.io_rename("app0:data/Dir", "app0:data/NewDir"), 0);
    let fd = st.io_dopen("ux0:overlay/NewDir");
    assert!(fd >= 3);
    let mut names = Vec::new();
    while let Some(entry) = st.io_dread(fd).expect("a valid dir fd") {
        names.push(entry.name);
    }
    assert_eq!(names, ["Sub"]);
    let fd = st.io_dopen("ux0:");
    assert!(fd >= 3);
    let mut names = Vec::new();
    while let Some(entry) = st.io_dread(fd).expect("a valid dir fd") {
        names.push(entry.name);
    }
    assert!(names.iter().any(|n| n == "overlay"), "names: {names:?}");

    // A mount-root src resolves single-slashed, spelled either way.
    let mut st = state();
    st.fios_overlay_add(overlay_rec(
        SCE_FIOS_OVERLAY_TYPE_OPAQUE,
        "app0:data",
        "ux0:/",
    ))
    .unwrap();
    assert_eq!(st.fios_resolve("app0:data/file", 0, 255), "ux0:/file");

    // The console opens under its root-slash spelling too.
    let mut st = state();
    assert!(st.io_open("tty0:/", SCE_O_RDONLY) >= 3);

    // A thread that disabled application overlays mutates the original.
    let mut st = state();
    st.fios_overlay_add(overlay_rec(
        SCE_FIOS_OVERLAY_TYPE_WRITABLE,
        "app0:data",
        "ux0:overlay",
    ))
    .unwrap();
    st.fios_overlay_set_disabled(true);
    assert_eq!(st.io_mkdir("app0:data/plain"), 0);
    assert!(st.io_is_dir("app0:data/plain"));
    assert!(!st.io_is_dir("ux0:overlay/plain"));
    st.fios_overlay_set_disabled(false);
}

#[test]
fn remove_through_a_translucent_overlay_deletes_the_seen_copy() {
    // Both copies exist, so the guest sees src. Removing through the
    // overlaid path deletes that copy and the shadowed original
    // resurfaces, exactly as a read after the remove reports it; a
    // second remove then deletes the original.
    let mut st = state();
    st.add_file("app0:data/file", b"dst".to_vec());
    st.add_file("ux0:overlay/file", b"src-longer".to_vec());
    st.fios_overlay_add(overlay_rec(
        SCE_FIOS_OVERLAY_TYPE_TRANSLUCENT,
        "app0:data",
        "ux0:overlay",
    ))
    .unwrap();
    assert_eq!(st.io_size("app0:data/file"), Some(10));
    assert_eq!(st.io_remove("app0:data/file"), 0);
    assert_eq!(st.file_bytes("ux0:overlay/file"), None);
    assert_eq!(st.io_size("app0:data/file"), Some(3));
    assert_eq!(st.io_remove("app0:data/file"), 0);
    assert_eq!(st.io_size("app0:data/file"), None);
    assert_eq!(st.io_remove("app0:data/file"), SCE_ERROR_ERRNO_ENOENT);
}

#[test]
fn exclusive_create_refuses_a_name_seen_through_a_writable_overlay() {
    // O_CREAT|O_EXCL promises the name did not exist. A file only in the
    // shadowed tree is a name the guest sees, so the exclusive create
    // refuses it instead of silently shadowing it with a new src file -
    // the same seen-name rule mkdir and rename-onto already apply.
    let mut st = state();
    st.add_file("app0:data/taken", b"dst".to_vec());
    st.add_file("app0:data/dir/file", b"x".to_vec());
    st.fios_overlay_add(overlay_rec(
        SCE_FIOS_OVERLAY_TYPE_WRITABLE,
        "app0:data",
        "ux0:overlay",
    ))
    .unwrap();
    assert_eq!(
        st.io_open(
            "app0:data/taken",
            SCE_O_WRONLY | SCE_O_CREAT | SCE_O_EXCL
        ),
        SCE_ERROR_ERRNO_EEXIST
    );
    assert_eq!(st.file_bytes("ux0:overlay/taken"), None);
    assert_eq!(st.file_bytes("app0:data/taken"), Some(&b"dst"[..]));
    // A seen directory name refuses the same way.
    assert_eq!(
        st.io_open("app0:data/dir", SCE_O_WRONLY | SCE_O_CREAT | SCE_O_EXCL),
        SCE_ERROR_ERRNO_EEXIST
    );
    // A name the guest does not see still creates in src, and a plain
    // creating open over the seen name keeps shadowing it as before.
    let fd = st.io_open(
        "app0:data/fresh",
        SCE_O_WRONLY | SCE_O_CREAT | SCE_O_EXCL,
    );
    assert!(fd >= 3);
    assert_eq!(st.io_close(fd), 0);
    assert_eq!(st.file_bytes("ux0:overlay/fresh"), Some(&b""[..]));
    let fd = st.io_open("app0:data/taken", SCE_O_WRONLY | SCE_O_CREAT);
    assert!(fd >= 3);
    assert_eq!(st.io_close(fd), 0);
    assert_eq!(st.file_bytes("ux0:overlay/taken"), Some(&b""[..]));

    // An opaque overlay hides the shadowed name, so the exclusive
    // create rightly succeeds in src: the refusal is about the name
    // the guest sees, not about the tree underneath.
    let mut st = state();
    st.add_file("app0:data/taken", b"dst".to_vec());
    st.fios_overlay_add(overlay_rec(
        SCE_FIOS_OVERLAY_TYPE_OPAQUE,
        "app0:data",
        "ux0:overlay",
    ))
    .unwrap();
    let fd = st.io_open(
        "app0:data/taken",
        SCE_O_WRONLY | SCE_O_CREAT | SCE_O_EXCL,
    );
    assert!(fd >= 3);
    assert_eq!(st.io_close(fd), 0);
    assert_eq!(st.file_bytes("ux0:overlay/taken"), Some(&b""[..]));
    assert_eq!(st.file_bytes("app0:data/taken"), Some(&b"dst"[..]));
}

fn listing(st: &mut VitaState, path: &str) -> Vec<DirEntry> {
    let fd = st.io_dopen(path);
    assert!(fd >= 3, "dopen {path} -> {fd}");
    let mut out = Vec::new();
    while let Some(entry) = st.io_dread(fd).expect("a valid dir fd") {
        out.push(entry);
    }
    assert_eq!(st.io_dclose(fd), 0);
    out
}

#[test]
fn directory_listing_merges_translucent_and_writable_overlays() {
    for kind in [SCE_FIOS_OVERLAY_TYPE_TRANSLUCENT, SCE_FIOS_OVERLAY_TYPE_WRITABLE] {
        let mut st = state();
        st.add_file("app0:data/only-dst", b"dst".to_vec());
        st.add_file("app0:data/shared", b"dst".to_vec());
        st.add_file("app0:data/Dir/file", b"x".to_vec());
        st.add_file("ux0:overlay/only-src", b"src!".to_vec());
        st.add_file("ux0:overlay/shared", b"src-longer".to_vec());
        st.fios_overlay_add(overlay_rec(kind, "app0:data", "ux0:overlay"))
            .unwrap();
        let entries = listing(&mut st, "app0:data");
        let names: Vec<&str> = entries.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(names, ["Dir", "only-dst", "only-src", "shared"], "kind {kind}");
        // The duplicate reports the copy an open would read: src.
        let shared = entries.iter().find(|e| e.name == "shared").unwrap();
        assert_eq!(shared.size, 10);
        assert_eq!(shared.path, "ux0:overlay/shared");
        let only_dst = entries.iter().find(|e| e.name == "only-dst").unwrap();
        assert_eq!(only_dst.path, "app0:data/only-dst");
        assert!(entries.iter().find(|e| e.name == "Dir").unwrap().is_dir);
        // Internal discovery stays raw: system paths are not redirected.
        let raw: Vec<String> = st.list_dir("app0:data").into_iter().map(|e| e.name).collect();
        assert_eq!(raw, ["Dir", "only-dst", "shared"]);
    }
}

#[test]
fn directory_listing_honours_opaque_and_newer_overlays() {
    // Opaque hides the shadowed tree entirely, including when src is absent.
    let mut st = state();
    st.add_file("app0:data/hidden", b"dst".to_vec());
    st.add_file("ux0:overlay/shown", b"src".to_vec());
    st.fios_overlay_add(overlay_rec(
        SCE_FIOS_OVERLAY_TYPE_OPAQUE,
        "app0:data",
        "ux0:overlay",
    ))
    .unwrap();
    let names: Vec<String> = listing(&mut st, "app0:data").into_iter().map(|e| e.name).collect();
    assert_eq!(names, ["shown"]);
    let mut st = state();
    st.add_file("app0:data/hidden", b"dst".to_vec());
    st.fios_overlay_add(overlay_rec(
        SCE_FIOS_OVERLAY_TYPE_OPAQUE,
        "app0:data",
        "ux0:overlay",
    ))
    .unwrap();
    assert_eq!(st.io_dopen("app0:data"), SCE_ERROR_ERRNO_ENOENT);

    // Newer merges both trees and reports each duplicate's newer copy.
    let mut st = state();
    st.add_file_with_mtime("app0:data/shared", b"dst-newer".to_vec(), Some(MTIME_2025));
    st.add_file_with_mtime("ux0:overlay/shared", b"src".to_vec(), Some(MTIME_2024));
    st.add_file("app0:data/only-dst", b"dst".to_vec());
    st.add_file("ux0:overlay/only-src", b"src".to_vec());
    st.fios_overlay_add(newer_overlay()).unwrap();
    let entries = listing(&mut st, "app0:data");
    let names: Vec<&str> = entries.iter().map(|e| e.name.as_str()).collect();
    assert_eq!(names, ["only-dst", "only-src", "shared"]);
    assert_eq!(entries.iter().find(|e| e.name == "shared").unwrap().size, 9);
}

#[test]
fn directory_listing_sees_descendant_overlays_and_src_only_dirs() {
    // An overlay below the listed directory introduces its child even
    // when the shadowed parent holds nothing at that name.
    let mut st = state();
    st.add_file("app0:data/plain", b"dst".to_vec());
    st.add_file("ux0:overlay/Sub/file", b"src".to_vec());
    st.fios_overlay_add(overlay_rec(
        SCE_FIOS_OVERLAY_TYPE_TRANSLUCENT,
        "app0:data/Sub",
        "ux0:overlay/Sub",
    ))
    .unwrap();
    let entries = listing(&mut st, "app0:data");
    let names: Vec<&str> = entries.iter().map(|e| e.name.as_str()).collect();
    assert_eq!(names, ["plain", "Sub"]);
    assert!(entries.iter().find(|e| e.name == "Sub").unwrap().is_dir);
    // And the introduced directory itself lists through the overlay.
    let names: Vec<String> = listing(&mut st, "app0:data/Sub").into_iter().map(|e| e.name).collect();
    assert_eq!(names, ["file"]);

    // A directory that exists only in src opens through a translucent overlay.
    let mut st = state();
    st.add_file("ux0:overlay/file", b"src".to_vec());
    st.fios_overlay_add(overlay_rec(
        SCE_FIOS_OVERLAY_TYPE_TRANSLUCENT,
        "app0:data",
        "ux0:overlay",
    ))
    .unwrap();
    let names: Vec<String> = listing(&mut st, "app0:data").into_iter().map(|e| e.name).collect();
    assert_eq!(names, ["file"]);
}

#[test]
fn directory_listing_respects_the_overlay_order_range() {
    // The FIOS2 directory handle bounds which overlays merge; outside
    // the range the listing is the raw tree, inside it the union.
    let mut st = state();
    st.add_file("app0:data/only-dst", b"dst".to_vec());
    st.add_file("ux0:overlay/only-src", b"src".to_vec());
    let mut rec = overlay_rec(SCE_FIOS_OVERLAY_TYPE_TRANSLUCENT, "app0:data", "ux0:overlay");
    rec.order = 5;
    st.fios_overlay_add(rec).unwrap();
    let fd = st.io_dopen_range("app0:data", 0, 4);
    assert!(fd >= 3);
    let mut names = Vec::new();
    while let Some(entry) = st.io_dread(fd).expect("a valid dir fd") {
        names.push(entry.name);
    }
    assert_eq!(names, ["only-dst"]);
    let fd = st.io_dopen_range("app0:data", 5, 255);
    assert!(fd >= 3);
    let mut names = Vec::new();
    while let Some(entry) = st.io_dread(fd).expect("a valid dir fd") {
        names.push(entry.name);
    }
    assert_eq!(names, ["only-dst", "only-src"]);
    // A thread that disabled application overlays lists the raw tree.
    st.fios_overlay_set_disabled(true);
    let names: Vec<String> = listing(&mut st, "app0:data").into_iter().map(|e| e.name).collect();
    assert_eq!(names, ["only-dst"]);
    st.fios_overlay_set_disabled(false);
}

#[test]
fn directory_listing_sees_virtual_intermediate_directories() {
    // A descendant overlay two levels down makes the intermediate
    // directory traversable, so the parent listing must show it.
    let mut st = state();
    st.add_file("app0:data/plain", b"dst".to_vec());
    st.add_file("ux0:deep/file", b"src".to_vec());
    st.fios_overlay_add(overlay_rec(
        SCE_FIOS_OVERLAY_TYPE_TRANSLUCENT,
        "app0:data/Sub/Deep",
        "ux0:deep",
    ))
    .unwrap();
    let entries = listing(&mut st, "app0:data");
    let names: Vec<&str> = entries.iter().map(|e| e.name.as_str()).collect();
    assert_eq!(names, ["plain", "Sub"]);
    assert!(entries.iter().find(|e| e.name == "Sub").unwrap().is_dir);
    let names: Vec<String> = listing(&mut st, "app0:data/Sub").into_iter().map(|e| e.name).collect();
    assert_eq!(names, ["Deep"]);

    // An opaque ancestor registered first still hides it.
    let mut st = state();
    st.add_file("app0:data/plain", b"dst".to_vec());
    st.add_file("ux0:deep/file", b"src".to_vec());
    st.fios_overlay_add(overlay_rec(
        SCE_FIOS_OVERLAY_TYPE_OPAQUE,
        "app0:data",
        "ux0:empty",
    ))
    .unwrap();
    let mut rec = overlay_rec(
        SCE_FIOS_OVERLAY_TYPE_TRANSLUCENT,
        "app0:data/Sub/Deep",
        "ux0:deep",
    );
    rec.order = 1;
    st.fios_overlay_add(rec).unwrap();
    assert_eq!(st.io_dopen("app0:data"), SCE_ERROR_ERRNO_ENOENT);
}

#[test]
fn directory_listing_survives_many_alternating_overlays() {
    // Alternating mount-root overlays branch the layer set; enumeration
    // must stay bounded instead of hanging on a crafted registry.
    let mut st = state();
    st.add_file("app0:data/file", b"dst".to_vec());
    for i in 0..30u8 {
        let mut rec = if i % 2 == 0 {
            overlay_rec(SCE_FIOS_OVERLAY_TYPE_TRANSLUCENT, "app0:", &format!("ux0:s{i}"))
        } else {
            overlay_rec(SCE_FIOS_OVERLAY_TYPE_TRANSLUCENT, "ux0:", &format!("app0:s{i}"))
        };
        rec.order = i;
        st.fios_overlay_add(rec).unwrap();
    }
    let names: Vec<String> = listing(&mut st, "app0:data").into_iter().map(|e| e.name).collect();
    assert!(names.iter().any(|n| n == "file"), "names: {names:?}");
}

#[test]
fn directory_listing_sees_nested_explicit_empty_directories() {
    // mkdir records only the exact key; the intermediate directory is
    // implied by the explicit empty directory beneath it.
    let mut st = state();
    assert_eq!(st.io_mkdir("ux0:overlay/Sub/Empty"), 0);
    st.fios_overlay_add(overlay_rec(
        SCE_FIOS_OVERLAY_TYPE_TRANSLUCENT,
        "app0:data",
        "ux0:overlay",
    ))
    .unwrap();
    let entries = listing(&mut st, "app0:data");
    let names: Vec<&str> = entries.iter().map(|e| e.name.as_str()).collect();
    assert_eq!(names, ["Sub"]);
    assert!(entries[0].is_dir);
}

#[test]
fn directory_listing_sees_composed_virtual_directories() {
    // The descendant overlay is registered under the physical tree an
    // opaque overlay rewrites to; the intermediate directory is still
    // traversable from the guest namespace and must be listed.
    let mut st = state();
    st.add_file("ux0:deep/file", b"src".to_vec());
    st.fios_overlay_add(overlay_rec(
        SCE_FIOS_OVERLAY_TYPE_OPAQUE,
        "app0:data",
        "ux0:overlay",
    ))
    .unwrap();
    let mut rec = overlay_rec(
        SCE_FIOS_OVERLAY_TYPE_TRANSLUCENT,
        "ux0:overlay/Sub/Deep",
        "ux0:deep",
    );
    rec.order = 1;
    st.fios_overlay_add(rec).unwrap();
    let entries = listing(&mut st, "app0:data");
    let names: Vec<&str> = entries.iter().map(|e| e.name.as_str()).collect();
    assert_eq!(names, ["Sub"]);
    assert!(entries[0].is_dir);
    let names: Vec<String> = listing(&mut st, "app0:data/Sub").into_iter().map(|e| e.name).collect();
    assert_eq!(names, ["Deep"]);
}

#[test]
fn chstat_accepts_a_purely_virtual_directory() {
    // Enumeration lists and opens the intermediate directory a
    // descendant overlay introduces, so chstat must accept it too and
    // record the override where a stat of the same name reads it.
    let mut st = state();
    st.add_file("app0:data/plain", b"dst".to_vec());
    st.add_file("ux0:deep/file", b"src".to_vec());
    st.fios_overlay_add(overlay_rec(
        SCE_FIOS_OVERLAY_TYPE_TRANSLUCENT,
        "app0:data/Sub/Deep",
        "ux0:deep",
    ))
    .unwrap();
    assert_eq!(st.io_chstat("app0:data/Sub", mtime_override(2030)), 0);
    assert_eq!(
        st.io_stat_override("app0:data/Sub"),
        Some(&mtime_override(2030))
    );
    // A size change is refused as it is for a real directory, and the
    // recorded override survives the refused call.
    let resize = FileStatOverride {
        size: Some(3),
        ..Default::default()
    };
    assert_eq!(st.io_chstat("app0:data/Sub", resize), SCE_ERROR_ERRNO_EISDIR);
    assert_eq!(
        st.io_stat_override("app0:data/Sub"),
        Some(&mtime_override(2030))
    );

    // Composed through an opaque ancestor, the override lands on the
    // resolved spelling the parent listing's entry reports.
    let mut st = state();
    st.add_file("ux0:deep/file", b"src".to_vec());
    st.fios_overlay_add(overlay_rec(
        SCE_FIOS_OVERLAY_TYPE_OPAQUE,
        "app0:data",
        "ux0:overlay",
    ))
    .unwrap();
    let mut rec = overlay_rec(
        SCE_FIOS_OVERLAY_TYPE_TRANSLUCENT,
        "ux0:overlay/Sub/Deep",
        "ux0:deep",
    );
    rec.order = 1;
    st.fios_overlay_add(rec).unwrap();
    let entries = listing(&mut st, "app0:data");
    assert_eq!(entries[0].path, "ux0:overlay/Sub");
    assert_eq!(st.io_chstat("app0:data/Sub", mtime_override(2031)), 0);
    assert_eq!(
        st.io_stat_override(&entries[0].path),
        Some(&mtime_override(2031))
    );

    // A descendant overlay whose src is absent introduces nothing.
    let mut st = state();
    st.add_file("app0:data/plain", b"dst".to_vec());
    st.fios_overlay_add(overlay_rec(
        SCE_FIOS_OVERLAY_TYPE_TRANSLUCENT,
        "app0:data/Sub/Deep",
        "ux0:absent",
    ))
    .unwrap();
    assert_eq!(
        st.io_chstat("app0:data/Sub", mtime_override(2030)),
        SCE_ERROR_ERRNO_ENOENT
    );

    // An opaque ancestor registered first hides the descendant, and
    // chstat agrees with the listing that refuses to open.
    let mut st = state();
    st.add_file("app0:data/plain", b"dst".to_vec());
    st.add_file("ux0:deep/file", b"src".to_vec());
    st.fios_overlay_add(overlay_rec(
        SCE_FIOS_OVERLAY_TYPE_OPAQUE,
        "app0:data",
        "ux0:empty",
    ))
    .unwrap();
    let mut rec = overlay_rec(
        SCE_FIOS_OVERLAY_TYPE_TRANSLUCENT,
        "app0:data/Sub/Deep",
        "ux0:deep",
    );
    rec.order = 1;
    st.fios_overlay_add(rec).unwrap();
    assert_eq!(
        st.io_chstat("app0:data/Sub", mtime_override(2030)),
        SCE_ERROR_ERRNO_ENOENT
    );
    assert_eq!(
        st.io_chstat("app0:data", mtime_override(2030)),
        SCE_ERROR_ERRNO_ENOENT
    );
}

#[test]
fn directory_listing_keeps_layer_spellings_a_later_overlay_matches() {
    // `data` and `app0:data` are one tree to the filesystem but
    // different prefixes to overlay matching; dropping either spelling
    // from the layer set would hide the descendant overlay under it.
    let mut st = state();
    st.add_file("ux0:sub/file", b"src".to_vec());
    st.fios_overlay_add(overlay_rec(
        SCE_FIOS_OVERLAY_TYPE_TRANSLUCENT,
        "app0:x",
        "data",
    ))
    .unwrap();
    let mut rec = overlay_rec(SCE_FIOS_OVERLAY_TYPE_OPAQUE, "app0:x", "app0:data");
    rec.order = 1;
    st.fios_overlay_add(rec).unwrap();
    let mut rec = overlay_rec(
        SCE_FIOS_OVERLAY_TYPE_TRANSLUCENT,
        "app0:data/Sub",
        "ux0:sub",
    );
    rec.order = 2;
    st.fios_overlay_add(rec).unwrap();
    let entries = listing(&mut st, "app0:x");
    let names: Vec<&str> = entries.iter().map(|e| e.name.as_str()).collect();
    assert_eq!(names, ["Sub"]);
    assert!(entries[0].is_dir);
}

#[test]
fn open_validates_access_mode_excl_and_directories() {
    let mut st = state();
    st.add_file("ux0:/save", b"data".to_vec());
    // No access mode at all is not a descriptor.
    assert_eq!(st.io_open("ux0:/save", 0), SCE_ERROR_ERRNO_EINVAL);
    assert_eq!(st.io_open("ux0:/save", SCE_O_CREAT), SCE_ERROR_ERRNO_EINVAL);
    // Exclusive create refuses an existing file and leaves it intact.
    assert_eq!(
        st.io_open("ux0:/save", SCE_O_WRONLY | SCE_O_CREAT | SCE_O_EXCL | SCE_O_TRUNC),
        SCE_ERROR_ERRNO_EEXIST
    );
    assert_eq!(st.file_bytes("ux0:/save"), Some(&b"data"[..]));
    // A directory cannot be opened as a file, and CREAT must not shadow it.
    st.add_file("ux0:/dir/file", b"x".to_vec());
    assert_eq!(st.io_open("ux0:/dir", SCE_O_RDONLY), SCE_ERROR_ERRNO_EISDIR);
    assert_eq!(
        st.io_open("ux0:/dir", SCE_O_WRONLY | SCE_O_CREAT),
        SCE_ERROR_ERRNO_EISDIR
    );
    assert!(st.io_is_dir("ux0:/dir"));
    // Read-only TRUNC does not destroy the file.
    let fd = st.io_open("ux0:/save", SCE_O_RDONLY | SCE_O_TRUNC);
    assert!(fd >= 3);
    st.io_close(fd);
    assert_eq!(st.file_bytes("ux0:/save"), Some(&b"data"[..]));
}

#[test]
fn append_writes_at_the_current_end_every_time() {
    let mut st = state();
    st.add_file("ux0:/log", b"head".to_vec());
    let a = st.io_open("ux0:/log", SCE_O_WRONLY | SCE_O_APPEND);
    assert_eq!(st.io_lseek(a, 0, SCE_SEEK_SET), 0);
    assert_eq!(st.io_write(a, b"-tail"), Some(5));
    st.io_close(a);
    assert_eq!(st.file_bytes("ux0:/log"), Some(&b"head-tail"[..]));
}

#[test]
fn archived_files_stay_deleted_and_rename_moves_them() {
    let mut st = state();
    let archive = crate::psarc::tests::synthesise(
        64,
        &[
            ("assets/gone.bin", b"gone".to_vec()),
            ("assets/keep.bin", b"keep-me".to_vec()),
            ("assets/trunc.bin", b"trunc-me".to_vec()),
        ],
    );
    st.add_file("app0:/data.psarc", archive);
    assert_eq!(st.io_size("app0:/assets/gone.bin"), Some(4));

    // Remove means gone, not resurrected from the archive on the next stat.
    assert_eq!(st.io_remove("app0:/assets/gone.bin"), 0);
    assert_eq!(st.io_size("app0:/assets/gone.bin"), None);
    assert_eq!(
        st.io_open("app0:/assets/gone.bin", SCE_O_RDONLY),
        SCE_ERROR_ERRNO_ENOENT
    );

    // Rename carries the archived contents to the new name.
    assert_eq!(st.io_rename("app0:/assets/keep.bin", "ux0:/new.bin"), 0);
    assert_eq!(st.io_size("app0:/assets/keep.bin"), None);
    assert_eq!(st.file_bytes("ux0:/new.bin"), Some(&b"keep-me"[..]));

    // Truncating an archived file then removing it must not resurrect it.
    let fd = st.io_open("app0:/assets/trunc.bin", SCE_O_WRONLY | SCE_O_TRUNC);
    assert!(fd >= 3);
    st.io_close(fd);
    assert_eq!(st.io_remove("app0:/assets/trunc.bin"), 0);
    assert_eq!(st.io_size("app0:/assets/trunc.bin"), None);
}

#[test]
fn chstat_size_truncates_and_zero_extends() {
    let mut st = state();
    st.add_file("ux0:/f", b"0123456789".to_vec());
    let shrink = FileStatOverride {
        size: Some(4),
        ..Default::default()
    };
    assert_eq!(st.io_chstat("ux0:/f", shrink), 0);
    assert_eq!(st.file_bytes("ux0:/f"), Some(&b"0123"[..]));
    let grow = FileStatOverride {
        size: Some(6),
        ..Default::default()
    };
    assert_eq!(st.io_chstat("ux0:/f", grow), 0);
    assert_eq!(st.file_bytes("ux0:/f"), Some(&b"0123\0\0"[..]));
    let negative = FileStatOverride {
        size: Some(-1),
        ..Default::default()
    };
    assert_eq!(st.io_chstat("ux0:/f", negative), SCE_ERROR_ERRNO_EINVAL);
    assert_eq!(st.io_size("ux0:/f"), Some(6));
}

#[test]
fn lseek_rejects_bad_whence_and_overflow() {
    let mut st = state();
    st.add_file("ux0:/f", b"0123".to_vec());
    let fd = st.io_open("ux0:/f", SCE_O_RDONLY);
    assert_eq!(st.io_lseek(fd, 0, 99), SCE_ERROR_ERRNO_EINVAL as i64);
    assert_eq!(st.io_lseek(fd, -1, SCE_SEEK_SET), SCE_ERROR_ERRNO_EINVAL as i64);
    assert_eq!(
        st.io_lseek(fd, i64::MAX, SCE_SEEK_END),
        SCE_ERROR_ERRNO_EINVAL as i64
    );
    // Cursor unmoved by the failures.
    assert_eq!(st.io_read(fd, 4).as_deref(), Some(&b"0123"[..]));
}
