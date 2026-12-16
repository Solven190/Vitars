//! Streaming ingest: the same peel as [`super::pipeline::decrypt_container`] - zip,
//! pkg, PFS, SELF - but over a RANDOM-ACCESS source and into a write-once sink, so
//! no container is ever resident.
//!
//! # Why a second path
//! `decrypt_container` takes a [`Vfs`](super::vfs::Vfs) whose `read` returns a whole
//! file, and builds a whole [`Game`](super::pipeline::Game) in memory. That is the
//! right shape for a test and for a desktop with the title already extracted, and
//! the wrong shape for the product's import: a retail pkg is up to 3.3 GB, and a
//! phone has less memory than that in total.
//! Everything here works in bounded chunks. The pkg layer is AES-CTR, which seeks;
//! the PFS layer is per-page CBC-CTS with a per-page HMAC, which is why
//! [`GameData::decrypt_page`] exists; a zip's stored entries are byte ranges.
//! Only the executables (a few tens of MB) are held whole, because SELF unwrapping
//! needs them whole.
//!
//! Homebrew ships as a VPK: a zip with a plaintext fSELF `eboot.bin` and `param.sfo`
//! at its root and no PFS layer at all. It needs no key and no unwrapping here
//! (the loader unwraps an fSELF itself), so its import is a copy into the same tree.
//!
//! The output is exactly the dump tree `pipeline::dump_entries` writes
//! (`vitars-dump.txt`, `files/...`, `modules/...`), so everything downstream -
//! `mount_dump_lazy`, the desktop's `load_dump` - is
//! unchanged and cannot tell which path produced the tree. The manifest is written
//! LAST: its presence is what marks the import complete.
//!
//! Platform I/O stays behind [`ByteSource`] and [`DumpSink`], implemented by
//! each host over its own file access (`std::fs` on desktop and Android).

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use super::filesdb::FilesDb;
use super::pfs::{FileCtx, PfsImage};
use super::pfscrypt::GameData;
use super::pipeline::{
    DUMP_MAGIC, DUMP_MANIFEST, LEGACY_DUMP_MANIFEST, WORK_BIN_PATH, dump_manifest_root,
    is_dump_magic, is_dump_manifest_path, is_exec_alternate,
};
use super::pkg::{PkgHeader, PkgItem, check_data_range, is_directory};
use super::rif::{Rif, decode_zrif};
use super::self2elf::self2elf;
use super::unicv::UnicvDb;
use super::{Error, sfo, validate_relative_path};
use aes::cipher::{KeyIvInit, StreamCipher, StreamCipherSeek};

/// Random access over a set of named files. `read_at` may return short only at the
/// end of the file.
pub trait ByteSource {
    fn list(&self) -> Vec<String>;
    fn size(&self, path: &str) -> Option<u64>;
    fn read_at(&self, path: &str, off: u64, buf: &mut [u8]) -> Result<usize, Error>;
}

/// Where the dump tree goes. One file at a time: `begin`, any number of `write`s,
/// `finish`. Paths are dump-relative (`files/...`, `modules/...`, the manifest).
pub trait DumpSink {
    fn begin(&mut self, path: &str, _size: u64) -> Result<(), Error>;
    fn write(&mut self, bytes: &[u8]) -> Result<(), Error>;
    fn finish(&mut self) -> Result<(), Error>;
}

/// One progress report. `done`/`total` are SOURCE bytes consumed so far against the
/// source's total - the number that moves at the rate the disk reads, which is what
/// a person watching an import needs to see.
pub struct Progress<'a> {
    pub stage: &'static str,
    pub file: &'a str,
    pub done: u64,
    pub total: u64,
}

/// What the source turned out to be and who it is, read BEFORE anything is written.
/// The importer needs the title id to name the destination, and a person needs the
/// name and the size to decide whether to spend the minutes.
pub struct Probe {
    /// `"pkg"`, `"pfs"`, `"dump"`; wrapped in a zip if `zipped`.
    pub kind: &'static str,
    pub zipped: bool,
    pub title_id: Option<String>,
    pub title: Option<String>,
    pub content_id: Option<String>,
    pub app_version: Option<String>,
    /// `param.sfo` `CATEGORY` - `ac` for an add-on (see [`Probe::is_addcont`]).
    pub category: Option<String>,
    /// Source bytes the import will read.
    pub bytes: u64,
    /// Upper bound for the dump tree the import writes.
    pub output_bytes: u64,
    pub files: usize,
    /// `sce_sys/icon0.png` and `sce_sys/pic0.png`, if the title has them.
    pub icon0: Option<Vec<u8>>,
    pub pic0: Option<Vec<u8>>,
    /// The pkg carried no `work.bin` and none was supplied beside it - the import
    /// will fail at the PFS layer, and the UI should say so before starting.
    pub missing_work_bin: bool,
    /// Every dump-relative path [`import`] MAY write, in order, the manifest last. A
    /// sink that must open its files up front opens these before the one
    /// synchronous import call. A superset: a module-named file that turns out not to
    /// be a SELF is listed under `modules/` and never written.
    pub outputs: Vec<String>,
}

impl Probe {
    /// Whether this is an add-on rather than a title: it belongs on its title's page, and
    /// importing it over the title's own directory would wipe the game.
    pub fn is_addcont(&self) -> bool {
        self.category
            .as_deref()
            .is_some_and(super::addcont::is_addcont_category)
    }

    /// Whether this is a game UPDATE (`CATEGORY` `gp`): only the files the patch changes,
    /// filed under its game's id. Importing one as a title
    /// would replace the whole game with that handful of files.
    pub fn is_update(&self) -> bool {
        self.category.as_deref().is_some_and(is_update_category)
    }

    /// Why this source must not be imported as a title, or `None` if it can be - the one
    /// wording every importer shows.
    pub fn refused_as_title(&self) -> Option<String> {
        let id = self.title_id.as_deref().unwrap_or("its game");
        if self.is_addcont() {
            return Some(format!(
                "this is an add-on for {id}, not a game - open that game in the library and add it under Add-ons"
            ));
        }
        if self.is_update() {
            let v = self
                .app_version
                .as_deref()
                .map(|v| format!(" (v{v})"))
                .unwrap_or_default();
            return Some(format!(
                "this is an update{v} for {id}, not the game - open that game in the library and add it under Updates"
            ));
        }
        None
    }
}

/// The `param.sfo` `CATEGORY` a game update carries.
pub const UPDATE_CATEGORY: &str = "gp";

/// Whether a `param.sfo` `CATEGORY` names a game update.
pub fn is_update_category(category: &str) -> bool {
    category.trim().eq_ignore_ascii_case(UPDATE_CATEGORY)
}

const CHUNK: usize = 1 << 20;

fn read_whole(src: &dyn ByteSource, path: &str) -> Result<Vec<u8>, Error> {
    const MAX_WHOLE: u64 = 64 << 20;
    let n = src
        .size(path)
        .ok_or_else(|| Error::MissingFile(path.to_string()))?;
    if n > MAX_WHOLE {
        return Err(Error::OutOfBounds("whole-file read too large"));
    }
    let mut out = vec![0u8; n as usize];
    let mut off = 0usize;
    while off < out.len() {
        let got = src.read_at(path, off as u64, &mut out[off..])?;
        if got == 0 {
            return Err(Error::Io(format!("short read of {path} at {off}")));
        }
        off += got;
    }
    Ok(out)
}

fn read_head(src: &dyn ByteSource, path: &str, n: usize) -> Result<Vec<u8>, Error> {
    let size = src.size(path).unwrap_or(0) as usize;
    let mut out = vec![0u8; n.min(size)];
    let mut off = 0usize;
    while off < out.len() {
        let got = src.read_at(path, off as u64, &mut out[off..])?;
        if got == 0 {
            break;
        }
        off += got;
    }
    out.truncate(off);
    Ok(out)
}

fn under(root: &str, rel: &str) -> String {
    if root.is_empty() {
        rel.to_string()
    } else {
        format!("{root}/{rel}")
    }
}

// ============================== zip as a source ==============================

struct ZipEntry {
    method: u16,
    comp_size: u64,
    uncomp_size: u64,
    local_off: u64,
    data_off: RefCell<Option<u64>>,
}

/// A zip's entries as files. Stored entries are byte ranges of the archive;
/// deflated entries are inflated through one bounded cursor, so a retail file
/// larger than phone memory still streams instead of being held whole.
pub struct ZipSource {
    inner: Rc<dyn ByteSource>,
    path: String,
    archive_size: u64,
    entries: HashMap<String, ZipEntry>,
    inflate_cursor: RefCell<Option<InflateCursor>>,
}

/// Sequential inflate state for one deflated entry.
///
/// `pending` retains one output chunk. A
/// backward read, or switching entries, restarts the stream; the common
/// import path reads forward and never pays that cost.
struct InflateCursor {
    name: String,
    data_off: u64,
    comp_size: u64,
    uncomp_size: u64,
    comp_next: u64,
    comp_consumed: u64,
    input: Vec<u8>,
    input_pos: usize,
    state: Box<miniz_oxide::inflate::stream::InflateState>,
    pending: Vec<u8>,
    pending_pos: usize,
    pending_start: u64,
    output: Vec<u8>,
    finished: bool,
}

const EOCD_SIG: u32 = 0x0605_4b50;
const CDIR_SIG: u32 = 0x0201_4b50;
const LOCAL_SIG: u32 = 0x0403_4b50;

fn le16(b: &[u8], at: usize) -> Result<u16, Error> {
    let s = b.get(at..at + 2).ok_or(Error::OutOfBounds("zip u16"))?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}
fn le32(b: &[u8], at: usize) -> Result<u32, Error> {
    let s = b.get(at..at + 4).ok_or(Error::OutOfBounds("zip u32"))?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}
fn le64(b: &[u8], at: usize) -> Result<u64, Error> {
    let s = b.get(at..at + 8).ok_or(Error::OutOfBounds("zip u64"))?;
    Ok(u64::from_le_bytes(s.try_into().expect("eight bytes")))
}
fn read_exact_at(
    inner: &dyn ByteSource,
    path: &str,
    off: u64,
    buf: &mut [u8],
) -> Result<(), Error> {
    let mut filled = 0;
    while filled < buf.len() {
        let got = inner.read_at(path, off + filled as u64, &mut buf[filled..])?;
        if got == 0 {
            return Err(Error::OutOfBounds("zip record"));
        }
        filled += got;
    }
    Ok(())
}

impl ZipSource {
    pub fn open(inner: Rc<dyn ByteSource>, path: &str) -> Result<ZipSource, Error> {
        let size = inner
            .size(path)
            .ok_or_else(|| Error::MissingFile(path.to_string()))?;
        // The end-of-central-directory record is in the last 64 KB + 22 bytes.
        let tail_len = size.min(22 + 0xFFFF) as usize;
        let mut tail = vec![0u8; tail_len];
        let base = size - tail_len as u64;
        let mut off = 0;
        while off < tail_len {
            let got = inner.read_at(path, base + off as u64, &mut tail[off..])?;
            if got == 0 {
                break;
            }
            off += got;
        }
        let eocd = super::zip::find_eocd(&tail).ok_or(Error::BadMagic("zip EOCD"))?;
        if le32(&tail, eocd)? != EOCD_SIG {
            return Err(Error::BadMagic("zip EOCD"));
        }
        let mut total = usize::from(le16(&tail, eocd + 10)?);
        let mut cd_size = u64::from(le32(&tail, eocd + 12)?);
        let mut cd_off = u64::from(le32(&tail, eocd + 16)?);
        if total == 0xFFFF || cd_off == 0xFFFF_FFFF || cd_size == 0xFFFF_FFFF {
            // ZIP64: locator sits immediately before the plain EOCD, and
            // points at the 64-bit record carrying the real fields.
            let eocd_abs = base + eocd as u64;
            let loc_off = eocd_abs
                .checked_sub(20)
                .ok_or(Error::BadMagic("zip64 EOCD locator"))?;
            let mut loc = [0u8; 20];
            read_exact_at(&*inner, path, loc_off, &mut loc)?;
            if le32(&loc, 0)? != super::zip::EOCD64_LOC_SIG {
                return Err(Error::BadMagic("zip64 EOCD locator"));
            }
            let mut rec = [0u8; 56];
            read_exact_at(&*inner, path, le64(&loc, 8)?, &mut rec)?;
            if le32(&rec, 0)? != super::zip::EOCD64_SIG {
                return Err(Error::BadMagic("zip64 EOCD"));
            }
            total =
                usize::try_from(le64(&rec, 32)?).map_err(|_| Error::OutOfBounds("zip64 EOCD"))?;
            cd_size = le64(&rec, 40)?;
            cd_off = le64(&rec, 48)?;
        }
        if cd_size > 64 << 20 || cd_off.checked_add(cd_size).is_none_or(|end| end > size) {
            return Err(Error::OutOfBounds("zip central directory"));
        }
        let mut cd = vec![0u8; cd_size as usize];
        read_exact_at(&*inner, path, cd_off, &mut cd)?;
        let mut entries = HashMap::new();
        let mut at = 0usize;
        for _ in 0..total {
            if le32(&cd, at)? != CDIR_SIG {
                return Err(Error::BadMagic("zip central dir entry"));
            }
            let method = le16(&cd, at + 10)?;
            let name_len = le16(&cd, at + 28)? as usize;
            let extra_len = le16(&cd, at + 30)? as usize;
            let comment_len = le16(&cd, at + 32)? as usize;
            let name = cd
                .get(at + 46..at + 46 + name_len)
                .ok_or(Error::OutOfBounds("zip name"))?;
            let extra = cd
                .get(at + 46 + name_len..at + 46 + name_len + extra_len)
                .ok_or(Error::OutOfBounds("zip extra"))?;
            let (uncomp_size, comp_size, local_off) = super::zip::zip64_sizes(
                extra,
                u64::from(le32(&cd, at + 24)?),
                u64::from(le32(&cd, at + 20)?),
                u64::from(le32(&cd, at + 42)?),
            )?;
            let name = String::from_utf8_lossy(name).into_owned();
            let external_attrs = le32(&cd, at + 38)?;
            if (external_attrs >> 16) & 0o170000 == 0o120000 {
                return Err(Error::UnsafePath(name));
            }
            if name.ends_with('/') {
                validate_relative_path(name.trim_end_matches('/'))?;
            } else {
                validate_relative_path(&name)?;
                if entries.contains_key(&name) {
                    return Err(Error::UnsafePath(name));
                }
                entries.insert(
                    name,
                    ZipEntry {
                        method,
                        comp_size,
                        uncomp_size,
                        local_off,
                        data_off: RefCell::new(None),
                    },
                );
            }
            at += 46 + name_len + extra_len + comment_len;
        }
        Ok(ZipSource {
            inner,
            path: path.to_string(),
            archive_size: size,
            entries,
            inflate_cursor: RefCell::new(None),
        })
    }

    fn data_off(&self, e: &ZipEntry) -> Result<u64, Error> {
        if let Some(d) = *e.data_off.borrow() {
            return Ok(d);
        }
        let mut hdr = [0u8; 30];
        let got = self.inner.read_at(&self.path, e.local_off, &mut hdr)?;
        if got < 30 || le32(&hdr, 0)? != LOCAL_SIG {
            return Err(Error::BadMagic("zip local header"));
        }
        let name_len = le16(&hdr, 26)? as u64;
        let extra_len = le16(&hdr, 28)? as u64;
        let d = e
            .local_off
            .checked_add(30 + name_len + extra_len)
            .ok_or(Error::OutOfBounds("zip entry data"))?;
        *e.data_off.borrow_mut() = Some(d);
        Ok(d)
    }

    fn read_deflated(
        &self,
        name: &str,
        e: &ZipEntry,
        off: u64,
        buf: &mut [u8],
    ) -> Result<usize, Error> {
        let result = self.read_deflated_inner(name, e, off, buf);
        if result.is_err() {
            // A failed stream cannot be resumed safely: its state may have
            // advanced past bytes the caller never received.
            *self.inflate_cursor.borrow_mut() = None;
        }
        result
    }

    fn read_deflated_inner(
        &self,
        name: &str,
        e: &ZipEntry,
        off: u64,
        buf: &mut [u8],
    ) -> Result<usize, Error> {
        if off > e.uncomp_size || buf.is_empty() {
            return Ok(0);
        }
        // An EOF read still validates the stream, including an empty entry.
        let eof_probe = off == e.uncomp_size;
        let read_off = if eof_probe && e.uncomp_size > 0 {
            e.uncomp_size - 1
        } else {
            off
        };
        let want = if eof_probe {
            usize::from(e.uncomp_size > 0)
        } else {
            buf.len().min((e.uncomp_size - off) as usize)
        };
        let mut scratch = [0u8; 1];
        let buf = if eof_probe { &mut scratch[..] } else { buf };
        let data_off = self.data_off(e)?;
        if data_off
            .checked_add(e.comp_size)
            .is_none_or(|end| end > self.archive_size)
        {
            return Err(Error::OutOfBounds("zip entry data"));
        }

        let mut slot = self.inflate_cursor.borrow_mut();
        let restart = slot.as_ref().is_none_or(|cursor| {
            cursor.name != name
                || cursor.data_off != data_off
                || cursor.comp_size != e.comp_size
                || cursor.uncomp_size != e.uncomp_size
                || read_off
                    < cursor
                        .pending_start
                        .saturating_sub(cursor.pending_pos as u64)
        });
        if restart {
            *slot = Some(InflateCursor {
                name: name.to_string(),
                data_off,
                comp_size: e.comp_size,
                uncomp_size: e.uncomp_size,
                comp_next: 0,
                comp_consumed: 0,
                input: Vec::new(),
                input_pos: 0,
                state: miniz_oxide::inflate::stream::InflateState::new_boxed(
                    miniz_oxide::DataFormat::Raw,
                ),
                pending: Vec::new(),
                pending_pos: 0,
                pending_start: 0,
                output: vec![0; 256 << 10],
                finished: false,
            });
        }
        let cursor = slot.as_mut().expect("inflate cursor just created");
        if e.uncomp_size == 0 {
            if !cursor.finished {
                self.fill_inflate(cursor)?;
            }
            return Ok(0);
        }
        if cursor.pending_start > read_off {
            let back = (cursor.pending_start - read_off) as usize;
            cursor.pending_pos -= back;
            cursor.pending_start = read_off;
        }
        let mut copied = 0usize;
        while copied < want {
            let pos = read_off + copied as u64;
            if cursor.pending_start < pos {
                let available = cursor.pending.len() - cursor.pending_pos;
                let discard = ((pos - cursor.pending_start) as usize).min(available);
                cursor.pending_pos += discard;
                cursor.pending_start += discard as u64;
            }
            if cursor.pending_pos < cursor.pending.len() {
                let available = cursor.pending.len() - cursor.pending_pos;
                let n = (want - copied).min(available);
                buf[copied..copied + n]
                    .copy_from_slice(&cursor.pending[cursor.pending_pos..cursor.pending_pos + n]);
                cursor.pending_pos += n;
                cursor.pending_start += n as u64;
                copied += n;
                continue;
            }
            cursor.pending.clear();
            cursor.pending_pos = 0;
            if cursor.finished {
                break;
            }
            self.fill_inflate(cursor)?;
        }
        if copied < want && cursor.pending_start != e.uncomp_size {
            return Err(Error::IntegrityCheck("zip deflate"));
        }
        if read_off + want as u64 == e.uncomp_size && !cursor.finished {
            // The declared end can land exactly on an output-chunk boundary
            // before the stream end is seen. Probe once so excess data is
            // refused instead of silently truncated.
            self.fill_inflate(cursor)?;
            if !cursor.finished || cursor.pending_pos < cursor.pending.len() {
                return Err(Error::IntegrityCheck("zip deflate"));
            }
        }
        Ok(if eof_probe { 0 } else { copied })
    }

    fn fill_inflate(&self, cursor: &mut InflateCursor) -> Result<(), Error> {
        const INPUT_CHUNK: u64 = 256 << 10;
        const MAX_BUFFERED_INPUT: usize = 1 << 20;

        loop {
            if cursor.input_pos == cursor.input.len() {
                cursor.input.clear();
                cursor.input_pos = 0;
            }
            if cursor.input.is_empty() && cursor.comp_next < cursor.comp_size {
                self.read_compressed(cursor, INPUT_CHUNK)?;
            }

            let flush = if cursor.comp_next == cursor.comp_size && cursor.input.is_empty() {
                miniz_oxide::MZFlush::Finish
            } else {
                miniz_oxide::MZFlush::None
            };
            let result = miniz_oxide::inflate::stream::inflate(
                &mut cursor.state,
                &cursor.input[cursor.input_pos..],
                &mut cursor.output,
                flush,
            );
            cursor.input_pos += result.bytes_consumed;
            cursor.comp_consumed += result.bytes_consumed as u64;
            if result.bytes_written > 0 {
                let produced_end =
                    cursor.pending_start + (cursor.pending.len() - cursor.pending_pos) as u64;
                if produced_end + result.bytes_written as u64 > cursor.uncomp_size {
                    return Err(Error::IntegrityCheck("zip deflate"));
                }
                cursor
                    .pending
                    .extend_from_slice(&cursor.output[..result.bytes_written]);
            }

            match result.status {
                Ok(miniz_oxide::MZStatus::StreamEnd) => {
                    cursor.finished = true;
                    if cursor.pending_start + (cursor.pending.len() - cursor.pending_pos) as u64
                        != cursor.uncomp_size
                        || cursor.comp_consumed != cursor.comp_size
                    {
                        return Err(Error::IntegrityCheck("zip deflate"));
                    }
                    return Ok(());
                }
                Ok(miniz_oxide::MZStatus::Ok) if result.bytes_written > 0 => return Ok(()),
                Ok(miniz_oxide::MZStatus::Ok) if result.bytes_consumed > 0 => continue,
                Ok(miniz_oxide::MZStatus::Ok) => {
                    // No progress with the bytes at hand: bring in more, but
                    // never let a corrupt stream turn the input buffer into
                    // another whole-entry allocation.
                    if cursor.comp_next >= cursor.comp_size {
                        return Err(Error::IntegrityCheck("zip deflate"));
                    }
                    cursor.input.drain(..cursor.input_pos);
                    cursor.input_pos = 0;
                    if cursor.input.len() >= MAX_BUFFERED_INPUT {
                        return Err(Error::IntegrityCheck("zip deflate"));
                    }
                    self.read_compressed(cursor, INPUT_CHUNK)?;
                }
                Ok(_) | Err(_) => return Err(Error::IntegrityCheck("zip deflate")),
            }
        }
    }

    fn read_compressed(&self, cursor: &mut InflateCursor, max: u64) -> Result<(), Error> {
        let want = max.min(cursor.comp_size - cursor.comp_next) as usize;
        let start = cursor.input.len();
        cursor.input.resize(start + want, 0);
        let mut filled = 0usize;
        while filled < want {
            let got = self.inner.read_at(
                &self.path,
                cursor.data_off + cursor.comp_next + filled as u64,
                &mut cursor.input[start + filled..start + want],
            )?;
            if got == 0 {
                return Err(Error::OutOfBounds("zip entry data"));
            }
            filled += got;
        }
        cursor.comp_next += want as u64;
        Ok(())
    }
}

impl ByteSource for ZipSource {
    fn list(&self) -> Vec<String> {
        let mut v: Vec<String> = self.entries.keys().cloned().collect();
        v.sort();
        v
    }
    fn size(&self, path: &str) -> Option<u64> {
        self.entries.get(path).map(|e| e.uncomp_size)
    }
    fn read_at(&self, path: &str, off: u64, buf: &mut [u8]) -> Result<usize, Error> {
        let e = self
            .entries
            .get(path)
            .ok_or_else(|| Error::MissingFile(path.to_string()))?;
        match e.method {
            0 => {
                if off >= e.uncomp_size {
                    return Ok(0);
                }
                let want = buf.len().min((e.uncomp_size - off) as usize);
                let d = self.data_off(e)?;
                if d.checked_add(e.comp_size)
                    .is_none_or(|end| end > self.archive_size)
                {
                    return Err(Error::OutOfBounds("zip entry data"));
                }
                self.inner.read_at(&self.path, d + off, &mut buf[..want])
            }
            8 => self.read_deflated(path, e, off, buf),
            _ => Err(Error::BadMagic("zip method")),
        }
    }
}

// ============================== pkg as a source ==============================

type Aes128Ctr = ctr::Ctr128BE<aes::Aes128>;

/// A pkg's items as files, decrypted on read. AES-CTR seeks, so any byte range of
/// any item costs exactly that range. A `work.bin` found BESIDE the pkg in the outer
/// source is presented at the path the PFS layer expects.
pub struct PkgSource {
    inner: Rc<dyn ByteSource>,
    path: String,
    header: PkgHeader,
    session_key: [u8; 16],
    items: HashMap<String, PkgItem>,
    /// `(outer path)` of a work.bin supplied beside the pkg, if any.
    work_bin: Option<String>,
}

impl PkgSource {
    pub fn open(
        inner: Rc<dyn ByteSource>,
        path: &str,
        work_bin: Option<String>,
    ) -> Result<PkgSource, Error> {
        let head = read_head(&*inner, path, 0x1000)?;
        let header = PkgHeader::parse(&head)?;
        let session_key = header.session_key()?;
        let mut me = PkgSource {
            inner,
            path: path.to_string(),
            header,
            session_key,
            items: HashMap::new(),
            work_bin,
        };
        let table_len = (me.header.item_count as usize)
            .checked_mul(0x20)
            .ok_or(Error::OutOfBounds("pkg item table"))?;
        check_data_range(
            &me.header,
            me.header.items_offset,
            table_len as u64,
            "pkg item table",
        )?;
        let table_abs = me
            .header
            .data_offset
            .checked_add(me.header.items_offset)
            .ok_or(Error::OutOfBounds("pkg item table"))?;
        let table = me.decrypt_at(table_abs, table_len)?;
        let be32 = |at: usize| -> Result<u32, Error> {
            let s = table.get(at..at + 4).ok_or(Error::OutOfBounds("pkg u32"))?;
            Ok(u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
        };
        let be64 = |at: usize| -> Result<u64, Error> {
            let s = table.get(at..at + 8).ok_or(Error::OutOfBounds("pkg u64"))?;
            Ok(u64::from_be_bytes([
                s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
            ]))
        };
        // Parse every entry first, then fetch all the NAMES IN ONE READ. The names sit
        // in one contiguous run right after the table, and a read here is a round trip
        // to the picked `File` - on a phone that is milliseconds each, so one read per
        // item is a visible stall on the screen before anything is written.
        let mut entries = Vec::with_capacity(me.header.item_count as usize);
        let (mut name_lo, mut name_hi) = (u64::MAX, 0u64);
        for i in 0..me.header.item_count as usize {
            let e = i * 0x20;
            let name_offset = be32(e)? as u64;
            let name_size = be32(e + 4)? as usize;
            let data_offset = be64(e + 8)?;
            let data_size = be64(e + 0x10)?;
            let flags = be32(e + 0x18)?;
            if !is_directory(flags) {
                check_data_range(&me.header, name_offset, name_size as u64, "pkg item name")?;
                check_data_range(&me.header, data_offset, data_size, "pkg item data")?;
                name_lo = name_lo.min(name_offset);
                name_hi = name_hi.max(name_offset + name_size as u64);
            }
            entries.push((name_offset, name_size, data_offset, data_size, flags));
        }
        // One read, unless the names are scattered over an implausible span (then the
        // per-item read is still correct, just slower).
        const NAME_SPAN_MAX: u64 = 8 << 20;
        let names = if name_lo <= name_hi && name_hi - name_lo <= NAME_SPAN_MAX {
            Some((
                name_lo,
                me.decrypt_at(
                    me.header
                        .data_offset
                        .checked_add(name_lo)
                        .ok_or(Error::OutOfBounds("pkg item name"))?,
                    (name_hi - name_lo) as usize,
                )?,
            ))
        } else {
            None
        };
        let mut items = HashMap::new();
        for (name_offset, name_size, data_offset, data_size, flags) in entries {
            if is_directory(flags) {
                continue;
            }
            let name_bytes = match &names {
                Some((lo, blob)) => {
                    let at = (name_offset - lo) as usize;
                    blob.get(at..at + name_size)
                        .ok_or(Error::OutOfBounds("pkg item name"))?
                        .to_vec()
                }
                None => me.decrypt_at(
                    me.header
                        .data_offset
                        .checked_add(name_offset)
                        .ok_or(Error::OutOfBounds("pkg item name"))?,
                    name_size,
                )?,
            };
            let name = String::from_utf8_lossy(&name_bytes).into_owned();
            validate_relative_path(&name)?;
            if items.contains_key(&name) {
                return Err(Error::UnsafePath(name));
            }
            items.insert(
                name.clone(),
                PkgItem {
                    name,
                    data_offset: me
                        .header
                        .data_offset
                        .checked_add(data_offset)
                        .ok_or(Error::OutOfBounds("pkg item data"))?,
                    data_size,
                    flags,
                },
            );
        }
        me.items = items;
        Ok(me)
    }

    pub fn content_id(&self) -> &str {
        &self.header.content_id
    }

    fn decrypt_at(&self, off: u64, len: usize) -> Result<Vec<u8>, Error> {
        let mut buf = vec![0u8; len];
        self.decrypt_into(off, &mut buf)?;
        Ok(buf)
    }

    /// Fill `buf` exactly: every caller asks for a range the header declares,
    /// so a short read is a truncated pkg, not an end of file.
    fn decrypt_into(&self, off: u64, buf: &mut [u8]) -> Result<usize, Error> {
        let rel = off
            .checked_sub(self.header.data_offset)
            .ok_or(Error::OutOfBounds("pkg offset before data"))?;
        check_data_range(&self.header, rel, buf.len() as u64, "pkg stream range")?;
        let mut filled = 0;
        while filled < buf.len() {
            let at = off
                .checked_add(filled as u64)
                .ok_or(Error::OutOfBounds("pkg stream range"))?;
            let got = self.inner.read_at(&self.path, at, &mut buf[filled..])?;
            if got == 0 {
                return Err(Error::OutOfBounds("pkg truncated"));
            }
            filled += got;
        }
        let mut c = Aes128Ctr::new((&self.session_key).into(), (&self.header.riv).into());
        c.seek(rel);
        c.apply_keystream(&mut buf[..filled]);
        Ok(filled)
    }
}

impl ByteSource for PkgSource {
    fn list(&self) -> Vec<String> {
        let mut v: Vec<String> = self.items.keys().cloned().collect();
        if self.work_bin.is_some() && !self.items.contains_key(WORK_BIN_PATH) {
            v.push(WORK_BIN_PATH.to_string());
        }
        v.sort();
        v
    }
    fn size(&self, path: &str) -> Option<u64> {
        // A supplied licence wins over one embedded in the pkg: the embedded
        // original is bound to a console and keys PFS decryption wrongly,
        // which surfaces as an integrity failure on a sound package.
        if path == WORK_BIN_PATH
            && let Some(p) = &self.work_bin
        {
            return self.inner.size(p);
        }
        self.items.get(path).map(|i| i.data_size)
    }
    fn read_at(&self, path: &str, off: u64, buf: &mut [u8]) -> Result<usize, Error> {
        if path == WORK_BIN_PATH
            && let Some(p) = &self.work_bin
        {
            return self.inner.read_at(p, off, buf);
        }
        if let Some(i) = self.items.get(path) {
            if off >= i.data_size {
                return Ok(0);
            }
            let want = buf.len().min((i.data_size - off) as usize);
            let at = i
                .data_offset
                .checked_add(off)
                .ok_or(Error::OutOfBounds("pkg item data"))?;
            return self.decrypt_into(at, &mut buf[..want]);
        }
        Err(Error::MissingFile(path.to_string()))
    }
}

/// A source with a decoded licence laid over it at `work.bin`.
struct OverlaySource {
    inner: Rc<dyn ByteSource>,
    files: HashMap<String, Vec<u8>>,
}

impl ByteSource for OverlaySource {
    fn list(&self) -> Vec<String> {
        let mut names = self.inner.list();
        for name in self.files.keys() {
            if !names.contains(name) {
                names.push(name.clone());
            }
        }
        names.sort();
        names
    }
    fn size(&self, path: &str) -> Option<u64> {
        self.files
            .get(path)
            .map(|bytes| bytes.len() as u64)
            .or_else(|| self.inner.size(path))
    }
    fn read_at(&self, path: &str, off: u64, buf: &mut [u8]) -> Result<usize, Error> {
        if let Some(bytes) = self.files.get(path) {
            let off = off as usize;
            if off >= bytes.len() {
                return Ok(0);
            }
            let n = buf.len().min(bytes.len() - off);
            buf[..n].copy_from_slice(&bytes[off..off + n]);
            return Ok(n);
        }
        self.inner.read_at(path, off, buf)
    }
}

fn licence_text(bytes: &[u8]) -> Option<String> {
    let bytes = bytes.strip_prefix(&[0xef, 0xbb, 0xbf]).unwrap_or(bytes);
    for (bom, little_endian) in [([0xff, 0xfe], true), ([0xfe, 0xff], false)] {
        if let Some(rest) = bytes.strip_prefix(&bom) {
            if rest.is_empty() || !rest.len().is_multiple_of(2) {
                return None;
            }
            let units: Vec<u16> = rest
                .chunks_exact(2)
                .map(|pair| {
                    if little_endian {
                        u16::from_le_bytes([pair[0], pair[1]])
                    } else {
                        u16::from_be_bytes([pair[0], pair[1]])
                    }
                })
                .collect();
            return String::from_utf16(&units).ok();
        }
    }
    if bytes.is_empty() {
        return None;
    }
    let text = std::str::from_utf8(bytes).ok()?;
    if !text
        .chars()
        .all(|c| c.is_ascii_graphic() || c.is_whitespace() || matches!(c, '\u{200b}' | '\u{feff}'))
    {
        return None;
    }
    Some(text.to_owned())
}

fn is_zrif_name(path: &str) -> bool {
    let name = path.rsplit('/').next().unwrap_or(path).to_ascii_lowercase();
    name == "zrif.txt" || name.ends_with(".zrif")
}

/// A zRIF beside a pkg, decoded to the binary licence the PFS layer reads.
fn zrif_beside(src: &dyn ByteSource, dir: &str) -> Result<Option<Vec<u8>>, Error> {
    let names = src.list();
    let candidate = names
        .iter()
        .find(|name| {
            is_zrif_name(name) && name.rsplit_once('/').map(|(d, _)| d).unwrap_or("") == dir
        })
        .or_else(|| names.iter().find(|name| is_zrif_name(name)));
    let Some(candidate) = candidate else {
        return Ok(None);
    };
    if src.size(candidate).unwrap_or(u64::MAX) > 8192 {
        return Err(Error::Io("invalid zRIF licence".into()));
    }
    let bytes = read_whole(src, candidate)?;
    let text = licence_text(&bytes).ok_or_else(|| Error::Io("invalid zRIF licence".into()))?;
    decode_zrif(&text)
        .map(Some)
        .map_err(|_| Error::Io("invalid zRIF licence".into()))
}

fn outer_licence(src: &dyn ByteSource) -> Result<Option<Vec<u8>>, Error> {
    if let Some(work) = src
        .list()
        .into_iter()
        .find(|name| name.rsplit('/').next() == Some("work.bin"))
    {
        return read_whole(src, &work).map(Some);
    }
    zrif_beside(src, "")
}

// ============================== detection ==============================

/// A source resolved down to the layer the dump is made from.
pub enum Opened {
    /// A dump tree this pipeline wrote: copy through.
    Dump {
        src: Rc<dyn ByteSource>,
        root: String,
    },
    /// A PFS app root (raw dump, or a pkg's items): decrypt.
    Pfs {
        src: Rc<dyn ByteSource>,
        root: String,
        kind: &'static str,
    },
    /// A homebrew app root: a plaintext `eboot.bin` beside `sce_sys/`, nothing encrypted.
    Homebrew {
        src: Rc<dyn ByteSource>,
        root: String,
    },
}

/// Peel the outer layers - a single zip, a pkg - until a dump or PFS root is found.
pub fn open(src: Rc<dyn ByteSource>) -> Result<(Opened, bool), Error> {
    let names = src.list();
    // One zip and nothing else that is a container: look inside it.
    let zips: Vec<&String> = names
        .iter()
        .filter(|p| {
            let l = p.to_ascii_lowercase();
            l.ends_with(".zip") || l.ends_with(".vpk")
        })
        .collect();
    if zips.len() == 1
        && !names
            .iter()
            .any(|p| p.ends_with("sce_pfs/files.db") || is_dump_manifest_path(p))
    {
        let z = ZipSource::open(src.clone(), zips[0])?;
        let inner_names = z.list();
        let pfs_root = inner_names.iter().find_map(|name| {
            name.strip_suffix("sce_pfs/files.db")
                .map(|root| root.trim_end_matches('/').to_string())
        });
        let has_pkg = inner_names
            .iter()
            .any(|name| name.to_ascii_lowercase().ends_with(".pkg"));
        let licence = if has_pkg || pfs_root.is_some() {
            outer_licence(&*src)?
        } else {
            None
        };
        let inner: Rc<dyn ByteSource> = match licence {
            Some(bytes)
                if !inner_names
                    .iter()
                    .any(|name| name.ends_with("work.bin") || is_zrif_name(name)) =>
            {
                let work_path = match &pfs_root {
                    Some(root) => under(root, WORK_BIN_PATH),
                    None => "work.bin".to_string(),
                };
                Rc::new(OverlaySource {
                    inner: Rc::new(z),
                    files: HashMap::from([(work_path, bytes)]),
                })
            }
            _ => Rc::new(z),
        };
        let (o, _) = open_unzipped(inner)?;
        return Ok((o, true));
    }
    open_unzipped(src)
}

fn open_unzipped(src: Rc<dyn ByteSource>) -> Result<(Opened, bool), Error> {
    let names = src.list();
    for p in &names {
        if let Some(root) = dump_manifest_root(p) {
            return Ok((Opened::Dump { src, root }, false));
        }
    }
    for p in &names {
        if p == "sce_pfs/files.db" || p.ends_with("/sce_pfs/files.db") {
            let root = p
                .strip_suffix("sce_pfs/files.db")
                .unwrap_or("")
                .trim_end_matches('/')
                .to_string();
            let src: Rc<dyn ByteSource> = if names
                .iter()
                .any(|name| name == &under(&root, WORK_BIN_PATH))
            {
                src
            } else if let Some(bytes) = zrif_beside(&*src, &root)? {
                Rc::new(OverlaySource {
                    inner: src,
                    files: HashMap::from([(under(&root, WORK_BIN_PATH), bytes)]),
                })
            } else {
                src
            };
            return Ok((
                Opened::Pfs {
                    src,
                    root,
                    kind: "pfs",
                },
                false,
            ));
        }
    }
    // Homebrew: a plaintext eboot with no PFS around it (checked AFTER the PFS root, since
    // a raw dump also has an eboot.bin - an encrypted one).
    for p in &names {
        if p == "eboot.bin" || p.ends_with("/eboot.bin") {
            let head = read_head(&*src, p, 4)?;
            if head.as_slice() == b"SCE\0" || head.as_slice() == b"\x7fELF" {
                let root = p
                    .strip_suffix("eboot.bin")
                    .unwrap_or("")
                    .trim_end_matches('/')
                    .to_string();
                return Ok((Opened::Homebrew { src, root }, false));
            }
        }
    }
    // A pkg: by magic, not by name - one title on this machine has a 100-character
    // random name with the extension, and a person may have renamed theirs.
    for p in &names {
        let big = src.size(p).unwrap_or(0) >= 0x100;
        if big && !p.ends_with("work.bin") {
            let head = read_head(&*src, p, 4)?;
            if head.as_slice() == b"\x7fPKG" {
                let dir = p.rsplit_once('/').map(|(d, _)| d).unwrap_or("");
                let work = names
                    .iter()
                    .find(|w| {
                        w.ends_with("work.bin")
                            && w.rsplit_once('/').map(|(d, _)| d).unwrap_or("") == dir
                    })
                    .or_else(|| names.iter().find(|w| w.ends_with("work.bin")))
                    .cloned();
                let (src, work) = if work.is_none() {
                    match zrif_beside(&*src, dir)? {
                        Some(bytes) => {
                            let work_path = under(dir, "work.bin");
                            let overlaid: Rc<dyn ByteSource> = Rc::new(OverlaySource {
                                inner: src.clone(),
                                files: HashMap::from([(work_path.clone(), bytes)]),
                            });
                            (overlaid, Some(work_path))
                        }
                        None => (src.clone(), None),
                    }
                } else {
                    (src.clone(), work)
                };
                let pkg = PkgSource::open(src, p, work)?;
                return Ok((
                    Opened::Pfs {
                        src: Rc::new(pkg),
                        root: String::new(),
                        kind: "pkg",
                    },
                    false,
                ));
            }
        }
    }
    Err(Error::UnknownContainer)
}

// ============================== PFS over a source ==============================

struct PfsLayer {
    image: PfsImage,
    rif: Rif,
    crypto: GameData,
}

impl PfsLayer {
    fn open(src: &dyn ByteSource, root: &str) -> Result<PfsLayer, Error> {
        let files_db = FilesDb::parse(&read_whole(src, &under(root, "sce_pfs/files.db"))?)?;
        let unicv = UnicvDb::parse(&read_whole(src, &under(root, "sce_pfs/unicv.db"))?)?;
        let rif = Rif::parse(&read_whole(src, &under(root, WORK_BIN_PATH))?)?;
        // param.sfo is plaintext in every pkg and dump, so the package's own
        // content id is readable before any decryption.
        let package_cid = read_whole(src, &under(root, "sce_sys/param.sfo"))
            .ok()
            .and_then(|sfo| sfo::text_field(&sfo, "CONTENT_ID"));
        rif.check_usable(package_cid.as_deref())?;
        let image = PfsImage::new(files_db, unicv)?;
        let crypto = GameData::from_klicensee(&rif.key);
        Ok(PfsLayer { image, rif, crypto })
    }

    /// Decrypt one file whole (for the small ones a probe wants).
    fn read_file(&self, src: &dyn ByteSource, root: &str, path: &str) -> Result<Vec<u8>, Error> {
        let ct = read_whole(src, &under(root, path))?;
        self.image.decrypt(path, &ct, &self.rif.key, &self.crypto)
    }

    /// Stream one file's plaintext through `emit`, page by page.
    fn stream_file(
        &self,
        src: &dyn ByteSource,
        root: &str,
        ctx: &FileCtx,
        path: &str,
        mut emit: impl FnMut(&[u8]) -> Result<(), Error>,
        mut tick: impl FnMut(u64) -> Result<(), Error>,
    ) -> Result<u64, Error> {
        let full = under(root, path);
        let size = src
            .size(&full)
            .ok_or_else(|| Error::MissingFile(full.clone()))?;
        let mut consumed = 0u64;
        if !ctx.encrypted {
            let mut buf = vec![0u8; CHUNK];
            let mut off = 0u64;
            while off < size {
                let got = src.read_at(&full, off, &mut buf)?;
                if got == 0 {
                    return Err(Error::Io(format!("short read of {full}")));
                }
                emit(&buf[..got])?;
                off += got as u64;
                consumed += got as u64;
                tick(got as u64)?;
            }
            return Ok(consumed);
        }
        let keys = self.crypto.page_keys(ctx);
        let page = ctx.page_size.max(1) as usize;
        let pages_per_read = (CHUNK / page).max(1);
        let mut buf = vec![0u8; page * pages_per_read];
        let mut off = 0u64;
        let mut idx = 0usize;
        let mut remaining = ctx.plaintext_size as u64;
        while off < size {
            let mut filled = 0usize;
            let want = buf.len().min((size - off) as usize);
            while filled < want {
                let got = src.read_at(&full, off + filled as u64, &mut buf[filled..want])?;
                if got == 0 {
                    break;
                }
                filled += got;
            }
            if filled == 0 {
                return Err(Error::Io(format!("short read of {full}")));
            }
            for chunk in buf[..filled].chunks(page) {
                let pt = self.crypto.decrypt_page(ctx, &keys, idx, chunk).map_err(|e| {
                    // Name the file, page and format generation: a bare HMAC
                    // mismatch cannot tell a wrong licence from an old-format
                    // image this derivation does not cover yet.
                    Error::Io(format!(
                        "{e} ({path} page {idx}, files.db v{}, unicv v{}, key_id {}, dbseed {})",
                        self.image.files_db.header.version,
                        self.image.unicv.header.version,
                        ctx.key_id,
                        ctx.has_dbseed
                    ))
                })?;
                let take = (pt.len() as u64).min(remaining) as usize;
                if take > 0 {
                    emit(&pt[..take])?;
                }
                remaining -= take as u64;
                idx += 1;
            }
            off += filled as u64;
            consumed += filled as u64;
            tick(filled as u64)?;
        }
        Ok(consumed)
    }
}

fn is_module_path(path: &str) -> bool {
    path == "eboot.bin" || (path.starts_with("sce_module/") && path.ends_with(".suprx"))
}

/// A path that MAY be an alternate executable - a root-level `*.self`, which
/// `sceAppMgrLoadExec("app0:<x>.self")` replaces the running one with. Kept whole while it
/// streams; the SELF magic decides (`pipeline::is_exec_alternate`, the one rule both
/// importers use).
///
/// >>> THE STREAMING IMPORT USED TO DROP THESE, and only the in-memory pipeline kept them.
/// The library on both products imports through here, so a title that LoadExecs out of its
/// launcher - MEASURED, an action title boots a launcher `eboot.bin` that execs
/// `app0:<name>.self` - failed at that exec with "the app carries no executable", while every
/// rig run (which mounts a pipeline-made dump) played it.
fn is_exec_candidate_path(path: &str) -> bool {
    !path.contains('/') && path.ends_with(".self")
}

// ============================== the probe ==============================

fn sfo_probe(probe: &mut Probe, sfo_bytes: &[u8]) {
    probe.title_id = sfo::title_id(sfo_bytes);
    probe.title =
        sfo::text_field(sfo_bytes, "TITLE").or_else(|| sfo::text_field(sfo_bytes, "STITLE"));
    // An add-on has no APP_VER; its own version is VERSION.
    probe.app_version =
        sfo::text_field(sfo_bytes, "APP_VER").or_else(|| sfo::text_field(sfo_bytes, "VERSION"));
    probe.category = sfo::text_field(sfo_bytes, "CATEGORY");
    if probe.content_id.is_none() {
        probe.content_id = sfo::text_field(sfo_bytes, "CONTENT_ID");
    }
}

/// Identify a source without writing anything. Reads only the databases, the
/// license, `param.sfo` and the two images.
pub fn probe(src: Rc<dyn ByteSource>) -> Result<Probe, Error> {
    let (opened, zipped) = open(src)?;
    let mut p = Probe {
        kind: "",
        zipped,
        title_id: None,
        title: None,
        content_id: None,
        app_version: None,
        category: None,
        bytes: 0,
        output_bytes: 0,
        files: 0,
        icon0: None,
        pic0: None,
        missing_work_bin: false,
        outputs: Vec::new(),
    };
    match opened {
        Opened::Dump { src, root } => {
            p.kind = "dump";
            let prefix = under(&root, "");
            let names: Vec<String> = src
                .list()
                .into_iter()
                .filter(|n| n.starts_with(&prefix))
                .collect();
            p.files = names.len();
            p.bytes = names.iter().map(|n| src.size(n).unwrap_or(0)).sum();
            p.output_bytes = p.bytes;
            let mut outs: Vec<String> = names
                .iter()
                .map(|n| n[prefix.len()..].to_string())
                .filter(|n| *n != DUMP_MANIFEST && *n != LEGACY_DUMP_MANIFEST)
                .collect();
            for out in &outs {
                validate_relative_path(out)?;
            }
            outs.sort();
            outs.push(DUMP_MANIFEST.to_string());
            p.outputs = outs;
            if let Ok(m) = read_whole(&*src, &under(&root, DUMP_MANIFEST))
                .or_else(|_| read_whole(&*src, &under(&root, LEGACY_DUMP_MANIFEST)))
            {
                let m = String::from_utf8_lossy(&m);
                p.content_id = m
                    .lines()
                    .find_map(|l| l.strip_prefix("content_id=").map(str::to_string));
            }
            if let Ok(s) = read_whole(&*src, &under(&root, "files/sce_sys/param.sfo")) {
                sfo_probe(&mut p, &s);
            }
            p.icon0 = read_whole(&*src, &under(&root, "files/sce_sys/icon0.png")).ok();
            p.pic0 = read_whole(&*src, &under(&root, "files/sce_sys/pic0.png")).ok();
        }
        Opened::Homebrew { src, root } => {
            p.kind = "vpk";
            let prefix = under(&root, "");
            let names: Vec<String> = src
                .list()
                .into_iter()
                .filter(|n| n.starts_with(&prefix))
                .collect();
            p.files = names.len();
            p.bytes = names.iter().map(|n| src.size(n).unwrap_or(0)).sum();
            p.output_bytes = p.bytes
                + names
                    .iter()
                    .filter(|n| {
                        let rel = &n[prefix.len()..];
                        is_module_path(rel) || is_exec_candidate_path(rel)
                    })
                    .map(|n| src.size(n).unwrap_or(0))
                    .sum::<u64>();
            let rels: Vec<String> = names
                .iter()
                .map(|n| n[prefix.len()..].to_string())
                .collect();
            for rel in &rels {
                validate_relative_path(rel)?;
            }
            let mut outs: Vec<String> = rels.iter().map(|r| format!("files/{r}")).collect();
            outs.extend(
                rels.iter()
                    .filter(|r| is_module_path(r) || is_exec_candidate_path(r))
                    .map(|r| format!("modules/{r}")),
            );
            outs.push(DUMP_MANIFEST.to_string());
            p.outputs = outs;
            if let Ok(s) = read_whole(&*src, &under(&root, "sce_sys/param.sfo")) {
                sfo_probe(&mut p, &s);
            }
            p.icon0 = read_whole(&*src, &under(&root, "sce_sys/icon0.png")).ok();
            p.pic0 = read_whole(&*src, &under(&root, "sce_sys/pic0.png")).ok();
        }
        Opened::Pfs { src, root, kind } => {
            p.kind = kind;
            let names = src.list();
            p.files = names.len();
            p.bytes = names.iter().map(|n| src.size(n).unwrap_or(0)).sum();
            if src.size(&under(&root, WORK_BIN_PATH)).is_none() {
                p.missing_work_bin = true;
                // Still name the title: param.sfo is plaintext in every pkg and dump.
                if let Ok(s) = read_whole(&*src, &under(&root, "sce_sys/param.sfo")) {
                    sfo_probe(&mut p, &s);
                }
                p.icon0 = read_whole(&*src, &under(&root, "sce_sys/icon0.png")).ok();
                p.output_bytes = p.bytes;
                return Ok(p);
            }
            let pfs = PfsLayer::open(&*src, &root)?;
            p.content_id = Some(pfs.rif.content_id.clone());
            let files = pfs.image.files();
            for file in &files {
                validate_relative_path(&file.path)?;
            }
            p.files = files.len();
            p.bytes = files
                .iter()
                .map(|f| src.size(&under(&root, &f.path)).unwrap_or(0))
                .sum();
            p.output_bytes = files
                .iter()
                .map(|f| {
                    let plain = pfs.image.ctx_of(f, &pfs.rif.key).plaintext_size as u64;
                    if is_module_path(&f.path) || is_exec_candidate_path(&f.path) {
                        plain.saturating_mul(2)
                    } else {
                        plain
                    }
                })
                .sum();
            let mut outs: Vec<String> = files.iter().map(|f| format!("files/{}", f.path)).collect();
            outs.extend(
                files
                    .iter()
                    .filter(|f| is_module_path(&f.path) || is_exec_candidate_path(&f.path))
                    .map(|f| format!("modules/{}", f.path)),
            );
            outs.push(DUMP_MANIFEST.to_string());
            p.outputs = outs;
            if let Ok(s) = pfs.read_file(&*src, &root, "sce_sys/param.sfo") {
                sfo_probe(&mut p, &s);
            }
            p.icon0 = pfs.read_file(&*src, &root, "sce_sys/icon0.png").ok();
            p.pic0 = pfs.read_file(&*src, &root, "sce_sys/pic0.png").ok();
        }
    }
    Ok(p)
}

// ============================== the import ==============================

/// Peel `src` into `sink` as a dump tree. Returns the content id.
pub fn import(
    src: Rc<dyn ByteSource>,
    sink: &mut dyn DumpSink,
    progress: &mut dyn FnMut(Progress<'_>) -> Result<(), Error>,
) -> Result<String, Error> {
    let (opened, _) = open(src)?;
    match opened {
        Opened::Dump { src, root } => import_dump(&*src, &root, sink, progress),
        Opened::Pfs { src, root, .. } => import_pfs(&*src, &root, sink, progress),
        Opened::Homebrew { src, root } => import_homebrew(&*src, &root, sink, progress),
    }
}

/// A homebrew app: every file copied under `files/`, the plaintext executables ALSO
/// under `modules/` as they are (the loader unwraps an fSELF), the manifest last.
fn import_homebrew(
    src: &dyn ByteSource,
    root: &str,
    sink: &mut dyn DumpSink,
    progress: &mut dyn FnMut(Progress<'_>) -> Result<(), Error>,
) -> Result<String, Error> {
    let prefix = under(root, "");
    let mut names: Vec<String> = src
        .list()
        .into_iter()
        .filter(|n| n.starts_with(&prefix))
        .collect();
    names.sort();
    let total: u64 = names.iter().map(|n| src.size(n).unwrap_or(0)).sum();
    let mut done = 0u64;
    let mut modules: Vec<String> = Vec::new();
    let mut execs: Vec<String> = Vec::new();
    for n in &names {
        let rel = &n[prefix.len()..];
        validate_relative_path(rel)?;
        copy_through(src, n, &format!("files/{rel}"), sink, |b| {
            done += b;
            progress(Progress {
                stage: "copy",
                file: rel,
                done,
                total,
            })
        })?;
        if is_module_path(rel) || is_exec_candidate_path(rel) {
            let head = read_head(src, n, 4)?;
            if head.as_slice() == b"SCE\0" || head.as_slice() == b"\x7fELF" {
                if is_module_path(rel) {
                    modules.push(rel.to_string());
                } else {
                    execs.push(rel.to_string());
                }
            }
        }
    }
    modules.sort();
    modules.sort_by_key(|p| p == "eboot.bin");
    execs.sort();
    for m in modules.iter().chain(&execs) {
        copy_through(src, &under(root, m), &format!("modules/{m}"), sink, |_| {
            Ok(())
        })?;
    }
    let sfo = read_whole(src, &under(root, "sce_sys/param.sfo")).ok();
    let content_id = sfo
        .as_deref()
        .and_then(|s| sfo::text_field(s, "CONTENT_ID"))
        .filter(|c| !c.is_empty())
        .or_else(|| {
            sfo.as_deref()
                .and_then(sfo::title_id)
                .map(|t| format!("HOMEBREW-{t}"))
        })
        .unwrap_or_else(|| "HOMEBREW".to_string());
    let mut manifest = String::new();
    manifest.push_str(DUMP_MAGIC);
    manifest.push('\n');
    manifest.push_str(&format!("content_id={content_id}\n"));
    for m in &modules {
        manifest.push_str(&format!("module={m}\n"));
    }
    for m in &execs {
        manifest.push_str(&format!("exec={m}\n"));
    }
    sink.begin(DUMP_MANIFEST, manifest.len() as u64)?;
    sink.write(manifest.as_bytes())?;
    sink.finish()?;
    Ok(content_id)
}

fn copy_through(
    src: &dyn ByteSource,
    from: &str,
    to: &str,
    sink: &mut dyn DumpSink,
    mut tick: impl FnMut(u64) -> Result<(), Error>,
) -> Result<(), Error> {
    validate_relative_path(to)?;
    let size = src
        .size(from)
        .ok_or_else(|| Error::MissingFile(from.to_string()))?;
    sink.begin(to, size)?;
    let mut buf = vec![0u8; CHUNK];
    let mut off = 0u64;
    while off < size {
        let got = src.read_at(from, off, &mut buf)?;
        if got == 0 {
            return Err(Error::Io(format!("short read of {from}")));
        }
        sink.write(&buf[..got])?;
        off += got as u64;
        tick(got as u64)?;
    }
    sink.finish()
}

fn import_dump(
    src: &dyn ByteSource,
    root: &str,
    sink: &mut dyn DumpSink,
    progress: &mut dyn FnMut(Progress<'_>) -> Result<(), Error>,
) -> Result<String, Error> {
    let prefix = under(root, "");
    let mut names: Vec<String> = src
        .list()
        .into_iter()
        .filter(|n| n.starts_with(&prefix))
        .collect();
    names.sort();
    let total: u64 = names.iter().map(|n| src.size(n).unwrap_or(0)).sum();
    let mut done = 0u64;
    let manifest = if src.size(&under(root, DUMP_MANIFEST)).is_some() {
        under(root, DUMP_MANIFEST)
    } else {
        under(root, LEGACY_DUMP_MANIFEST)
    };
    let (content_id, manifest_text) = {
        let m = read_whole(src, &manifest)?;
        let m = String::from_utf8_lossy(&m).into_owned();
        if !is_dump_magic(m.lines().next()) {
            return Err(Error::BadMagic("dump manifest"));
        }
        let content_id = m
            .lines()
            .find_map(|l| l.strip_prefix("content_id=").map(str::to_string))
            .unwrap_or_default();
        // A legacy dump is re-marked under the current name and magic.
        let mut lines = m.lines();
        let _ = lines.next();
        let mut text = String::from(DUMP_MAGIC);
        text.push('\n');
        for line in lines {
            text.push_str(line);
            text.push('\n');
        }
        (content_id, text)
    };
    for n in names.iter().filter(|n| **n != manifest) {
        let rel = &n[prefix.len()..];
        validate_relative_path(rel)?;
        copy_through(src, n, rel, sink, |b| {
            done += b;
            progress(Progress {
                stage: "copy",
                file: rel,
                done,
                total,
            })
        })?;
    }
    // Last: the marker.
    sink.begin(DUMP_MANIFEST, manifest_text.len() as u64)?;
    sink.write(manifest_text.as_bytes())?;
    sink.finish()?;
    Ok(content_id)
}

fn import_pfs(
    src: &dyn ByteSource,
    root: &str,
    sink: &mut dyn DumpSink,
    progress: &mut dyn FnMut(Progress<'_>) -> Result<(), Error>,
) -> Result<String, Error> {
    let pfs = PfsLayer::open(src, root)?;
    let files = pfs.image.files();
    let total: u64 = files
        .iter()
        .map(|f| src.size(&under(root, &f.path)).unwrap_or(0))
        .sum();
    let mut done = 0u64;
    let mut modules: Vec<(String, Vec<u8>)> = Vec::new();
    let mut execs: Vec<(String, Vec<u8>)> = Vec::new();
    for f in &files {
        validate_relative_path(&f.path)?;
        let ctx = pfs.image.ctx_of(f, &pfs.rif.key);
        let out_path = format!("files/{}", f.path);
        sink.begin(&out_path, ctx.plaintext_size as u64)?;
        // An executable is kept whole for the SELF unwrap that follows.
        let mut keep: Option<Vec<u8>> =
            if is_module_path(&f.path) || is_exec_candidate_path(&f.path) {
                Some(Vec::with_capacity(ctx.plaintext_size))
            } else {
                None
            };
        // Progress per CHUNK, not per file: a title's bytes are not spread evenly over
        // its files, and a counter that only moves when a file finishes sits still for
        // the whole of a gigabyte file, which reads as a hang and was reported as one.
        let before = done;
        let consumed = pfs.stream_file(
            src,
            root,
            &ctx,
            &f.path,
            |pt| {
                if let Some(k) = keep.as_mut() {
                    k.extend_from_slice(pt);
                }
                sink.write(pt)
            },
            |n| {
                done += n;
                progress(Progress {
                    stage: "decrypt",
                    file: &f.path,
                    done,
                    total,
                })
            },
        )?;
        sink.finish()?;
        done = before + consumed;
        if let Some(bytes) = keep {
            if is_module_path(&f.path) && bytes.len() >= 4 && &bytes[..4] == b"SCE\0" {
                modules.push((f.path.clone(), bytes));
            } else if is_exec_alternate(&f.path, &bytes) {
                execs.push((f.path.clone(), bytes));
            }
        }
    }
    modules.sort_by(|a, b| a.0.cmp(&b.0));
    modules.sort_by_key(|(p, _)| p == "eboot.bin");
    execs.sort_by(|a, b| a.0.cmp(&b.0));
    let mut manifest = String::new();
    manifest.push_str(DUMP_MAGIC);
    manifest.push('\n');
    manifest.push_str(&format!("content_id={}\n", pfs.rif.content_id));
    for (path, bytes) in &modules {
        progress(Progress {
            stage: "unwrap",
            file: path,
            done,
            total,
        })?;
        let elf = self2elf(bytes, &pfs.rif.key)?;
        let out_path = format!("modules/{path}");
        sink.begin(&out_path, elf.len() as u64)?;
        sink.write(&elf)?;
        sink.finish()?;
        manifest.push_str(&format!("module={path}\n"));
    }
    for (path, bytes) in &execs {
        progress(Progress {
            stage: "unwrap",
            file: path,
            done,
            total,
        })?;
        let elf = self2elf(bytes, &pfs.rif.key)?;
        let out_path = format!("modules/{path}");
        sink.begin(&out_path, elf.len() as u64)?;
        sink.write(&elf)?;
        sink.finish()?;
        manifest.push_str(&format!("exec={path}\n"));
    }
    // Last: the marker.
    sink.begin(DUMP_MANIFEST, manifest.len() as u64)?;
    sink.write(manifest.as_bytes())?;
    sink.finish()?;
    Ok(pfs.rif.content_id.clone())
}

// ============================== in-memory adapters ==============================

/// A [`ByteSource`] over bytes already in memory - for tests and small fixtures.
pub struct MemSource {
    pub files: HashMap<String, Vec<u8>>,
}

impl ByteSource for MemSource {
    fn list(&self) -> Vec<String> {
        let mut v: Vec<String> = self.files.keys().cloned().collect();
        v.sort();
        v
    }
    fn size(&self, path: &str) -> Option<u64> {
        self.files.get(path).map(|b| b.len() as u64)
    }
    fn read_at(&self, path: &str, off: u64, buf: &mut [u8]) -> Result<usize, Error> {
        let b = self
            .files
            .get(path)
            .ok_or_else(|| Error::MissingFile(path.to_string()))?;
        let off = off as usize;
        if off >= b.len() {
            return Ok(0);
        }
        let n = buf.len().min(b.len() - off);
        buf[..n].copy_from_slice(&b[off..off + n]);
        Ok(n)
    }
}

/// A [`DumpSink`] that collects into memory - for tests.
#[derive(Default)]
pub struct MemSink {
    pub files: Vec<(String, Vec<u8>)>,
    cur: Option<(String, Vec<u8>)>,
}

impl DumpSink for MemSink {
    fn begin(&mut self, path: &str, _size: u64) -> Result<(), Error> {
        validate_relative_path(path)?;
        if self.files.iter().any(|(name, _)| name == path)
            || self.cur.as_ref().is_some_and(|(name, _)| name == path)
        {
            return Err(Error::UnsafePath(path.to_string()));
        }
        self.cur = Some((path.to_string(), Vec::new()));
        Ok(())
    }
    fn write(&mut self, bytes: &[u8]) -> Result<(), Error> {
        self.cur
            .as_mut()
            .ok_or_else(|| Error::Io("write before begin".into()))?
            .1
            .extend_from_slice(bytes);
        Ok(())
    }
    fn finish(&mut self) -> Result<(), Error> {
        let f = self
            .cur
            .take()
            .ok_or_else(|| Error::Io("finish before begin".into()))?;
        self.files.push(f);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::{decrypt_container, dump_entries};
    use crate::vfs::{DirVfs, Vfs};

    /// An update or an add-on is filed under its GAME's id, so a title import of either
    /// would wipe that game: both are refused, a game is not.
    #[test]
    fn an_update_or_an_addon_is_refused_as_a_title() {
        let probe = |category: &str| Probe {
            kind: "pkg",
            zipped: false,
            title_id: Some("ABCD12345".into()),
            title: None,
            content_id: None,
            app_version: Some("01.03".into()),
            category: Some(category.into()),
            bytes: 0,
            output_bytes: 0,
            files: 0,
            icon0: None,
            pic0: None,
            missing_work_bin: false,
            outputs: Vec::new(),
        };
        assert!(probe("gd").refused_as_title().is_none());
        let up = probe("gp ");
        assert!(up.is_update() && !up.is_addcont());
        let why = up.refused_as_title().unwrap();
        assert!(why.contains("update (v01.03) for ABCD12345"), "{why}");
        assert!(
            probe("ac")
                .refused_as_title()
                .unwrap()
                .contains("add-on for ABCD12345")
        );
    }

    /// The licence supplied beside a pkg wins over one embedded in it, and an
    /// item table away from the data start is found through metadata.
    #[test]
    fn a_supplied_licence_wins_over_the_embedded_one() {
        let pkg = crate::pkg::synthetic_pkg(
            &[
                ("eboot.bin", b"boot", 0),
                (WORK_BIN_PATH, b"embedded-licence", 0),
            ],
            0x40,
            true,
            2,
        );
        let mut files = HashMap::new();
        files.insert("game.pkg".to_string(), pkg);
        files.insert("work.bin".to_string(), b"supplied-licence".to_vec());
        let src: Rc<dyn ByteSource> = Rc::new(MemSource { files });
        let pkg = PkgSource::open(src, "game.pkg", Some("work.bin".into())).expect("open pkg");
        assert_eq!(pkg.size(WORK_BIN_PATH), Some(16));
        let mut buf = [0u8; 16];
        let n = pkg
            .read_at(WORK_BIN_PATH, 0, &mut buf)
            .expect("read licence");
        assert_eq!(&buf[..n], b"supplied-licence");
        let mut boot = [0u8; 4];
        pkg.read_at("eboot.bin", 0, &mut boot).expect("read eboot");
        assert_eq!(&boot, b"boot");
    }

    /// A pkg cut short inside an item errors on read instead of handing back
    /// a silently truncated file.
    #[test]
    fn a_truncated_pkg_item_errors_on_read() {
        let mut pkg = crate::pkg::synthetic_pkg(&[("eboot.bin", b"hello world", 0)], 0, true, 2);
        pkg.truncate(pkg.len() - 4);
        let mut files = HashMap::new();
        files.insert("game.pkg".to_string(), pkg);
        let src: Rc<dyn ByteSource> = Rc::new(MemSource { files });
        let pkg = PkgSource::open(src, "game.pkg", None).expect("open pkg");
        let mut buf = [0u8; 11];
        assert!(pkg.read_at("eboot.bin", 0, &mut buf).is_err());
    }

    fn dir_source(root: &std::path::Path) -> MemSource {
        let vfs = DirVfs::new(root);
        let mut files = HashMap::new();
        for p in vfs.list() {
            files.insert(p.clone(), vfs.read(&p).unwrap());
        }
        MemSource { files }
    }

    /// The streaming path must produce BYTE-IDENTICAL output to the resident one on a
    /// real title: same file set, same plaintext, same unwrapped modules, same
    /// manifest. Needs `VITARS_GAME_DIR` (a pkg + work.bin dir, or a PFS dump).
    #[test]
    fn streaming_matches_resident_on_a_real_title() {
        let Some(dir) = crate::testfix::game_dir() else {
            return;
        };
        let src = Rc::new(dir_source(&dir));
        let mut sink = MemSink::default();
        let mut last = 0;
        let cid = import(src, &mut sink, &mut |p| {
            assert!(p.done >= last, "progress went backwards");
            last = p.done;
            Ok(())
        })
        .expect("stream import");
        let mut vfs = DirVfs::new(&dir);
        let game = decrypt_container(&mut vfs).expect("resident decrypt");
        assert_eq!(cid, game.content_id);
        let mut expect = dump_entries(&game);
        expect.sort_by(|a, b| a.0.cmp(&b.0));
        let mut got = sink.files;
        got.sort_by(|a, b| a.0.cmp(&b.0));
        let names = |v: &[(String, Vec<u8>)]| {
            v.iter()
                .map(|f| f.0.clone())
                .collect::<std::collections::BTreeSet<_>>()
        };
        let (g, e) = (names(&got), names(&expect));
        assert_eq!(
            got.len(),
            expect.len(),
            "file count - only streamed: {:?}; only resident: {:?}",
            g.difference(&e).collect::<Vec<_>>(),
            e.difference(&g).collect::<Vec<_>>()
        );
        for ((gp, gb), (ep, eb)) in got.iter().zip(expect.iter()) {
            assert_eq!(gp, ep);
            assert!(
                gb == eb,
                "{gp}: bytes differ ({} vs {})",
                gb.len(),
                eb.len()
            );
        }
    }

    /// A pkg's item table, read over a source that only ever hands out RANGES
    /// (`VITARS_PKG=<file>`): every item name resolves, and the names come out of the
    /// one batched read the same as they do one at a time. The batched read is what
    /// keeps a phone from paying a file-provider round trip per item before the import
    /// has written anything.
    #[test]
    fn a_pkgs_item_names_read_in_one_go() {
        let Some(path) = std::env::var_os("VITARS_PKG") else {
            return;
        };
        struct FileSource(std::path::PathBuf);
        impl ByteSource for FileSource {
            fn list(&self) -> Vec<String> {
                vec!["game.pkg".to_string()]
            }
            fn size(&self, _p: &str) -> Option<u64> {
                std::fs::metadata(&self.0).ok().map(|m| m.len())
            }
            fn read_at(&self, _p: &str, off: u64, buf: &mut [u8]) -> Result<usize, Error> {
                use std::io::{Read, Seek, SeekFrom};
                let mut f = std::fs::File::open(&self.0).map_err(|e| Error::Io(e.to_string()))?;
                f.seek(SeekFrom::Start(off))
                    .map_err(|e| Error::Io(e.to_string()))?;
                let mut got = 0;
                while got < buf.len() {
                    match f
                        .read(&mut buf[got..])
                        .map_err(|e| Error::Io(e.to_string()))?
                    {
                        0 => break,
                        n => got += n,
                    }
                }
                Ok(got)
            }
        }
        let src: Rc<dyn ByteSource> = Rc::new(FileSource(std::path::PathBuf::from(&path)));
        let pkg = PkgSource::open(src, "game.pkg", None).expect("open pkg");
        let names = pkg.list();
        assert!(
            names.iter().any(|n| n == "sce_sys/param.sfo"),
            "no param.sfo among {} items",
            names.len()
        );
        assert!(
            names.iter().any(|n| n == "sce_pfs/files.db"),
            "no sce_pfs/files.db"
        );
        assert!(
            names.iter().all(|n| !n.is_empty() && n.is_ascii()),
            "an item name did not decrypt"
        );
        assert!(names.iter().all(|n| pkg.size(n).is_some()));
    }

    #[test]
    fn probe_names_a_real_title() {
        let Some(dir) = crate::testfix::game_dir() else {
            return;
        };
        let src = Rc::new(dir_source(&dir));
        let p = probe(src.clone()).expect("probe");
        let mut sink = MemSink::default();
        import(src, &mut sink, &mut |_| Ok(())).expect("import");
        for (path, _) in &sink.files {
            assert!(p.outputs.contains(path), "{path} written but not planned");
        }
        assert_eq!(p.outputs.last().map(String::as_str), Some(DUMP_MANIFEST));
        assert!(p.title_id.is_some(), "no TITLE_ID");
        assert!(p.icon0.is_some(), "no icon0");
        assert!(p.bytes > 0);
    }

    /// A homebrew VPK (`VITARS_VPK=<file>`): probed as `vpk`, imported as files + a
    /// module the loader accepts.
    #[test]
    fn a_vpk_imports_and_its_eboot_loads() {
        let Some(path) = std::env::var_os("VITARS_VPK") else {
            return;
        };
        let bytes = std::fs::read(&path).expect("read vpk");
        let mut files = HashMap::new();
        files.insert("app.vpk".to_string(), bytes);
        let src = Rc::new(MemSource { files });
        let p = probe(src.clone()).expect("probe");
        assert_eq!(p.kind, "vpk");
        assert!(p.zipped);
        assert!(p.title_id.is_some());
        let mut sink = MemSink::default();
        let cid = import(src, &mut sink, &mut |_| Ok(())).expect("import");
        assert!(!cid.is_empty());
        let eboot = sink
            .files
            .iter()
            .find(|f| f.0 == "modules/eboot.bin")
            .expect("module");
        vitars_loader::load(&eboot.1).expect("the loader takes the fSELF");
        for (path, _) in &sink.files {
            assert!(p.outputs.contains(path), "{path} written but not planned");
        }
    }

    /// A root-level `*.self` beside the eboot is an ALTERNATE executable - what
    /// `sceAppMgrLoadExec("app0:<x>.self")` boots - so the import must keep it under `modules/`
    /// and list it as `exec=` (never `module=`: it is not loaded at boot). One in a subfolder is
    /// data, and a `.self` without an executable header is not one. The probe plans it too.
    #[test]
    fn a_root_self_is_imported_as_an_exec() {
        let mut files = HashMap::new();
        files.insert("app/eboot.bin".to_string(), b"\x7fELF-boot".to_vec());
        files.insert("app/game.self".to_string(), b"\x7fELF-exec".to_vec());
        files.insert("app/data/inner.self".to_string(), b"\x7fELF-data".to_vec());
        files.insert("app/notes.self".to_string(), b"not an executable".to_vec());
        let src = Rc::new(MemSource { files });
        let p = probe(src.clone()).expect("probe");
        let mut sink = MemSink::default();
        import(src, &mut sink, &mut |_| Ok(())).expect("import");
        let manifest = sink
            .files
            .iter()
            .find(|f| f.0 == DUMP_MANIFEST)
            .expect("manifest");
        let manifest = String::from_utf8_lossy(&manifest.1);
        assert!(
            manifest.lines().any(|l| l == "module=eboot.bin"),
            "{manifest}"
        );
        assert!(
            manifest.lines().any(|l| l == "exec=game.self"),
            "{manifest}"
        );
        assert!(
            !manifest.contains("inner.self") && !manifest.contains("notes.self"),
            "{manifest}"
        );
        let exec = sink
            .files
            .iter()
            .find(|f| f.0 == "modules/game.self")
            .expect("the exec is written under modules/");
        assert_eq!(exec.1, b"\x7fELF-exec");
        for (path, _) in &sink.files {
            assert!(p.outputs.contains(path), "{path} written but not planned");
        }
    }

    #[test]
    fn progress_can_cancel_and_traversal_is_refused() {
        let mut files = HashMap::new();
        files.insert("app/eboot.bin".to_string(), vec![0x7f, b'E', b'L', b'F']);
        files.insert("app/data.bin".to_string(), vec![1; 4096]);
        let src = Rc::new(MemSource { files });
        let mut sink = MemSink::default();
        let mut seen = Vec::new();
        let error = import(src, &mut sink, &mut |progress| {
            seen.push((progress.done, progress.total));
            Err(Error::Cancelled)
        })
        .unwrap_err();
        assert!(matches!(error, Error::Cancelled));
        assert!(!seen.is_empty() && seen[0].1 > 0);

        let mut files = HashMap::new();
        files.insert("eboot.bin".to_string(), vec![0x7f, b'E', b'L', b'F']);
        files.insert("../outside".to_string(), vec![1]);
        let src = Rc::new(MemSource { files });
        assert!(probe(src).is_err());
    }

    #[test]
    fn zrif_beside_a_pkg_decodes() {
        let mut files = HashMap::new();
        files.insert(
            "game/zrif.txt".to_string(),
            b"KO5ifR1dQ+eHBoCM1XV0cnYBmw+y38DQyNjE1MzcwhIk7OqGz3+MTMwsrGzsHJxc3Dy8fPwCozE+uAEAbTsMaQ==".to_vec(),
        );
        let src = MemSource { files };
        let decoded = zrif_beside(&src, "game/").unwrap().unwrap();
        assert_eq!(decoded.len(), 512);
    }

    fn pattern_at(off: u64, len: usize, seed: u64) -> Vec<u8> {
        (0..len)
            .map(|i| ((off + i as u64 + seed) % 251) as u8)
            .collect()
    }

    fn compress_pattern(total: u64, seed: u64) -> Vec<u8> {
        use miniz_oxide::deflate::core::{
            CompressorOxide, TDEFLFlush, TDEFLStatus, compress, create_comp_flags_from_zip_params,
        };

        let flags = create_comp_flags_from_zip_params(1, 0, 0);
        let mut compressor = CompressorOxide::new(flags);
        let mut compressed = Vec::new();
        let mut output = vec![0u8; 64 << 10];
        let mut done = 0u64;
        let pattern: Vec<u8> = (0..251 * 4096).map(|i| (i % 251) as u8).collect();
        loop {
            let chunk_len = (total - done).min(1 << 20) as usize;
            let start = ((done + seed) % 251) as usize;
            let mut chunk = Vec::with_capacity(chunk_len);
            while chunk.len() < chunk_len {
                let at = (start + chunk.len()) % pattern.len();
                let n = (chunk_len - chunk.len()).min(pattern.len() - at);
                chunk.extend_from_slice(&pattern[at..at + n]);
            }
            let mut input = chunk.as_slice();
            let flush = if done + chunk_len as u64 == total {
                TDEFLFlush::Finish
            } else {
                TDEFLFlush::None
            };
            loop {
                let (status, consumed, written) =
                    compress(&mut compressor, input, &mut output, flush);
                input = &input[consumed..];
                compressed.extend_from_slice(&output[..written]);
                match status {
                    TDEFLStatus::Done => {
                        assert!(input.is_empty());
                        return compressed;
                    }
                    TDEFLStatus::Okay if input.is_empty() => break,
                    TDEFLStatus::Okay => {}
                    _ => panic!("test compressor failed: {status:?}"),
                }
            }
            done += chunk_len as u64;
        }
    }

    fn deflated_zip(entries: &[(&str, Vec<u8>, u64)]) -> Vec<u8> {
        let mut zip = Vec::new();
        let mut central = Vec::new();
        for (name, comp, uncomp_size) in entries {
            let local_off = zip.len() as u32;
            zip.extend_from_slice(&LOCAL_SIG.to_le_bytes());
            zip.extend_from_slice(&20u16.to_le_bytes());
            zip.extend_from_slice(&0u16.to_le_bytes());
            zip.extend_from_slice(&8u16.to_le_bytes());
            zip.extend_from_slice(&0u32.to_le_bytes());
            zip.extend_from_slice(&0u32.to_le_bytes());
            zip.extend_from_slice(&(comp.len() as u32).to_le_bytes());
            zip.extend_from_slice(&(*uncomp_size as u32).to_le_bytes());
            zip.extend_from_slice(&(name.len() as u16).to_le_bytes());
            zip.extend_from_slice(&0u16.to_le_bytes());
            zip.extend_from_slice(name.as_bytes());
            zip.extend_from_slice(comp);

            central.extend_from_slice(&CDIR_SIG.to_le_bytes());
            central.extend_from_slice(&20u16.to_le_bytes());
            central.extend_from_slice(&20u16.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&8u16.to_le_bytes());
            central.extend_from_slice(&0u32.to_le_bytes());
            central.extend_from_slice(&0u32.to_le_bytes());
            central.extend_from_slice(&(comp.len() as u32).to_le_bytes());
            central.extend_from_slice(&(*uncomp_size as u32).to_le_bytes());
            central.extend_from_slice(&(name.len() as u16).to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&0u32.to_le_bytes());
            central.extend_from_slice(&local_off.to_le_bytes());
            central.extend_from_slice(name.as_bytes());
        }
        let cd_off = zip.len() as u32;
        let cd_len = central.len() as u32;
        zip.extend_from_slice(&central);
        zip.extend_from_slice(&EOCD_SIG.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        zip.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        zip.extend_from_slice(&cd_len.to_le_bytes());
        zip.extend_from_slice(&cd_off.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip
    }

    /// One deflated entry whose sizes/offset live only in ZIP64 fields:
    /// placeholders in the central directory, real values in its extra field.
    /// With `archive64`, the plain EOCD also overflows into locator + record.
    fn zip64_deflated_zip(name: &str, comp: &[u8], uncomp_size: u64, archive64: bool) -> Vec<u8> {
        let mut zip = Vec::new();
        let local_extra_len = 4 + 16;
        zip.extend_from_slice(&LOCAL_SIG.to_le_bytes());
        zip.extend_from_slice(&45u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&8u16.to_le_bytes());
        zip.extend_from_slice(&0u32.to_le_bytes());
        zip.extend_from_slice(&0u32.to_le_bytes());
        zip.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        zip.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        zip.extend_from_slice(&(name.len() as u16).to_le_bytes());
        zip.extend_from_slice(&(local_extra_len as u16).to_le_bytes());
        zip.extend_from_slice(name.as_bytes());
        zip.extend_from_slice(&0x0001u16.to_le_bytes());
        zip.extend_from_slice(&16u16.to_le_bytes());
        zip.extend_from_slice(&uncomp_size.to_le_bytes());
        zip.extend_from_slice(&(comp.len() as u64).to_le_bytes());
        zip.extend_from_slice(comp);

        let cd_off = zip.len() as u64;
        let mut central = Vec::new();
        central.extend_from_slice(&CDIR_SIG.to_le_bytes());
        central.extend_from_slice(&45u16.to_le_bytes());
        central.extend_from_slice(&45u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&8u16.to_le_bytes());
        central.extend_from_slice(&0u32.to_le_bytes());
        central.extend_from_slice(&0u32.to_le_bytes());
        central.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        central.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        central.extend_from_slice(&(name.len() as u16).to_le_bytes());
        central.extend_from_slice(&28u16.to_le_bytes()); // zip64 extra: 4 + 3*8
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u32.to_le_bytes());
        central.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        central.extend_from_slice(name.as_bytes());
        central.extend_from_slice(&0x0001u16.to_le_bytes());
        central.extend_from_slice(&24u16.to_le_bytes());
        central.extend_from_slice(&uncomp_size.to_le_bytes());
        central.extend_from_slice(&(comp.len() as u64).to_le_bytes());
        central.extend_from_slice(&0u64.to_le_bytes()); // local header offset
        let cd_len = central.len() as u64;
        zip.extend_from_slice(&central);

        if archive64 {
            let rec_off = zip.len() as u64;
            zip.extend_from_slice(&crate::zip::EOCD64_SIG.to_le_bytes());
            zip.extend_from_slice(&44u64.to_le_bytes()); // record size - 12
            zip.extend_from_slice(&45u16.to_le_bytes());
            zip.extend_from_slice(&45u16.to_le_bytes());
            zip.extend_from_slice(&0u32.to_le_bytes());
            zip.extend_from_slice(&0u32.to_le_bytes());
            zip.extend_from_slice(&1u64.to_le_bytes());
            zip.extend_from_slice(&1u64.to_le_bytes());
            zip.extend_from_slice(&cd_len.to_le_bytes());
            zip.extend_from_slice(&cd_off.to_le_bytes());
            zip.extend_from_slice(&crate::zip::EOCD64_LOC_SIG.to_le_bytes());
            zip.extend_from_slice(&0u32.to_le_bytes());
            zip.extend_from_slice(&rec_off.to_le_bytes());
            zip.extend_from_slice(&1u32.to_le_bytes());
            zip.extend_from_slice(&EOCD_SIG.to_le_bytes());
            zip.extend_from_slice(&0u16.to_le_bytes());
            zip.extend_from_slice(&0u16.to_le_bytes());
            zip.extend_from_slice(&0xFFFFu16.to_le_bytes());
            zip.extend_from_slice(&0xFFFFu16.to_le_bytes());
            zip.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
            zip.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
            zip.extend_from_slice(&0u16.to_le_bytes());
        } else {
            zip.extend_from_slice(&EOCD_SIG.to_le_bytes());
            zip.extend_from_slice(&0u16.to_le_bytes());
            zip.extend_from_slice(&0u16.to_le_bytes());
            zip.extend_from_slice(&1u16.to_le_bytes());
            zip.extend_from_slice(&1u16.to_le_bytes());
            zip.extend_from_slice(&(cd_len as u32).to_le_bytes());
            zip.extend_from_slice(&(cd_off as u32).to_le_bytes());
            zip.extend_from_slice(&0u16.to_le_bytes());
        }
        zip
    }

    #[test]
    fn zip64_entry_and_archive_fields_are_honoured() {
        // Archivers emit ZIP64 extra fields for large retail files even when
        // the archive itself fits in 32 bits; reading the 0xFFFFFFFF
        // placeholders as sizes made such a title fail as out of bounds.
        for archive64 in [false, true] {
            let total = 300_001u64;
            let zip = zip64_deflated_zip("big.bin", &compress_pattern(total, 17), total, archive64);
            let src = zip_source(zip);
            assert_eq!(src.size("big.bin"), Some(total));
            let mut buf = vec![0u8; 8192];
            assert_eq!(src.read_at("big.bin", 0, &mut buf).unwrap(), buf.len());
            assert_eq!(buf, pattern_at(0, buf.len(), 17));
            let tail = total - buf.len() as u64;
            assert_eq!(src.read_at("big.bin", tail, &mut buf).unwrap(), buf.len());
            assert_eq!(buf, pattern_at(tail, buf.len(), 17));
            assert_eq!(src.read_at("big.bin", total, &mut buf).unwrap(), 0);
        }
    }

    fn zip_source(zip: Vec<u8>) -> ZipSource {
        let mut files = HashMap::new();
        files.insert("game.zip".to_string(), zip);
        ZipSource::open(Rc::new(MemSource { files }), "game.zip").expect("open zip")
    }

    #[test]
    fn a_large_deflated_zip_entry_streams_past_the_former_cap() {
        // Retail titles carry single deflated files over 512 MiB. Inflating one
        // whole both rejected those titles and put the entry in phone memory;
        // the source must stream it in bounded chunks instead.
        let total = (512 << 20) + 12_345;
        let zip = deflated_zip(&[("big.bin", compress_pattern(total, 7), total)]);
        let src = zip_source(zip);
        let mut buf = vec![0u8; 8192];

        assert_eq!(src.read_at("big.bin", 0, &mut buf).unwrap(), buf.len());
        assert_eq!(buf, pattern_at(0, buf.len(), 7));
        let middle = 256 << 20;
        assert_eq!(src.read_at("big.bin", middle, &mut buf).unwrap(), buf.len());
        assert_eq!(buf, pattern_at(middle, buf.len(), 7));
        let tail = total - buf.len() as u64;
        assert_eq!(src.read_at("big.bin", tail, &mut buf).unwrap(), buf.len());
        assert_eq!(buf, pattern_at(tail, buf.len(), 7));
        assert_eq!(src.read_at("big.bin", total, &mut buf).unwrap(), 0);
        assert_eq!(src.read_at("big.bin", 0, &mut buf).unwrap(), buf.len());
        assert_eq!(buf, pattern_at(0, buf.len(), 7));
    }

    #[test]
    fn deflated_zip_entries_support_random_access_and_switching() {
        let first_len = 300_001u64;
        let second_len = 200_003u64;
        let zip = deflated_zip(&[
            ("first.bin", compress_pattern(first_len, 11), first_len),
            ("second.bin", compress_pattern(second_len, 29), second_len),
        ]);
        let src = zip_source(zip);
        let mut buf = vec![0u8; 65_537];

        for off in [0, 65_537, 131_074] {
            assert_eq!(src.read_at("first.bin", off, &mut buf).unwrap(), buf.len());
            assert_eq!(buf, pattern_at(off, buf.len(), 11));
        }
        assert_eq!(src.read_at("first.bin", 123, &mut buf).unwrap(), buf.len());
        assert_eq!(buf, pattern_at(123, buf.len(), 11));
        assert_eq!(
            src.read_at("second.bin", 100_000, &mut buf).unwrap(),
            buf.len()
        );
        assert_eq!(buf, pattern_at(100_000, buf.len(), 29));
        let tail = first_len - 100;
        let mut tail_buf = vec![0u8; 200];
        assert_eq!(src.read_at("first.bin", tail, &mut tail_buf).unwrap(), 100);
        assert_eq!(tail_buf[..100], pattern_at(tail, 100, 11));
    }

    #[test]
    fn a_deflated_zip_entry_must_match_its_declared_size() {
        for declared in [999, 1001] {
            let zip = deflated_zip(&[("bad.bin", compress_pattern(1000, 3), declared)]);
            let src = zip_source(zip);
            let mut buf = vec![0u8; 2000];
            assert!(
                matches!(
                    src.read_at("bad.bin", 0, &mut buf),
                    Err(Error::IntegrityCheck("zip deflate"))
                ),
                "declared size {declared} must be rejected"
            );
        }
    }

    #[test]
    fn a_failed_deflated_zip_entry_cannot_be_retried_from_poisoned_state() {
        for declared in [999, 1001] {
            let zip = deflated_zip(&[("bad.bin", compress_pattern(1000, 3), declared)]);
            let src = zip_source(zip);
            let mut buf = vec![0u8; 2000];
            assert!(src.read_at("bad.bin", 0, &mut buf).is_err());
            assert!(
                src.read_at("bad.bin", 0, &mut buf[..10]).is_err(),
                "declared size {declared} must stay refused on retry"
            );
        }
    }

    #[test]
    fn excess_deflated_data_at_an_output_boundary_is_refused() {
        let declared = 256 << 10;
        let zip = deflated_zip(&[("bad.bin", compress_pattern(declared * 2, 9), declared)]);
        let src = zip_source(zip);
        let mut buf = vec![0u8; declared as usize];
        assert!(matches!(
            src.read_at("bad.bin", 0, &mut buf),
            Err(Error::IntegrityCheck("zip deflate"))
        ));
    }

    #[test]
    fn trailing_and_empty_deflated_zip_entries_are_validated() {
        let mut comp = compress_pattern(1000, 13);
        comp.push(0);
        let src = zip_source(deflated_zip(&[("bad.bin", comp, 1000)]));
        let mut buf = vec![0u8; 2000];
        assert!(src.read_at("bad.bin", 0, &mut buf).is_err());

        let src = zip_source(deflated_zip(&[("empty.bin", compress_pattern(0, 0), 0)]));
        assert_eq!(src.read_at("empty.bin", 0, &mut buf).unwrap(), 0);

        let src = zip_source(deflated_zip(&[("bad.bin", compress_pattern(1000, 0), 0)]));
        assert!(src.read_at("bad.bin", 0, &mut buf).is_err());
    }

    #[test]
    fn a_truncated_deflated_zip_entry_is_refused() {
        let mut comp = compress_pattern(100_000, 5);
        comp.truncate(comp.len() / 2);
        let zip = deflated_zip(&[("bad.bin", comp, 100_000)]);
        let src = zip_source(zip);
        let mut buf = vec![0u8; 100_000];
        assert!(matches!(
            src.read_at("bad.bin", 0, &mut buf),
            Err(Error::IntegrityCheck("zip deflate"))
        ));
    }

    #[test]
    fn a_zip_of_a_dump_round_trips() {
        let mut files = HashMap::new();
        files.insert(
            "d/vitars-dump.txt".to_string(),
            format!("{DUMP_MAGIC}\ncontent_id=X\nmodule=eboot.bin\n").into_bytes(),
        );
        files.insert("d/files/a.bin".to_string(), vec![1, 2, 3]);
        files.insert("d/modules/eboot.bin".to_string(), b"\x7fELF".to_vec());
        let entries: Vec<(String, Vec<u8>)> =
            files.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        let zip = crate::zip::write_zip(&entries);
        let mut outer = HashMap::new();
        outer.insert("t.zip".to_string(), zip);
        let src = Rc::new(MemSource { files: outer });
        let p = probe(src.clone()).expect("probe");
        assert_eq!(p.kind, "dump");
        assert!(p.zipped);
        let mut sink = MemSink::default();
        let cid = import(src, &mut sink, &mut |_| Ok(())).expect("import");
        assert_eq!(cid, "X");
        let names: Vec<&str> = sink.files.iter().map(|f| f.0.as_str()).collect();
        assert_eq!(names.last(), Some(&DUMP_MANIFEST));
        assert!(names.contains(&"files/a.bin"));
        assert!(names.contains(&"modules/eboot.bin"));
    }
}
