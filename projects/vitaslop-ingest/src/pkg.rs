//! `.pkg` transport layer: the AES-CTR outer wrapper a NoNpDrm package ships in.
//!
//! A Vita `.pkg` is a header, an item (file) table, and a data blob, the last two
//! encrypted as a single AES-128-CTR stream. The per-package session key is
//! `AES-128-ECB(pkg_key, riv)` where `riv` is the 0x10-byte value at header
//! offset 0x70 and `pkg_key` is chosen by `header[0xe7] & 7` (Type 2 for retail
//! Vita apps). The CTR counter starts at `riv` and advances one block per 16
//! bytes across the whole data section, so a byte at absolute offset `off`
//! (>= data_offset) uses counter `riv + (off - data_offset)/16`.
//!
//! All header/table integers are BIG-endian (unlike everything else here).
//!
//! Note on layering: decrypting the pkg gives the app files as they sit inside,
//! which for a retail app are still PFS-encrypted (the raw dump is exactly this
//! post-transport form). So the pkg layer feeds the PFS layer, it does not
//! replace it. Algorithm from the public psdevwiki pkg description; key is the
//! published Type-2 constant.

use super::vfs::MemVfs;
use super::{Error, Reader, keys};
use aes::cipher::{
    BlockEncrypt, KeyInit, KeyIvInit, StreamCipher, StreamCipherSeek, generic_array::GenericArray,
};

type Aes128Ctr = ctr::Ctr128BE<aes::Aes128>;

/// pkg magic (`"\x7fPKG"`).
const MAGIC: &[u8; 4] = b"\x7fPKG";

/// A parsed pkg header (big-endian fields).
#[derive(Debug, Clone)]
pub struct PkgHeader {
    pub item_count: u32,
    pub data_offset: u64,
    pub data_size: u64,
    pub content_id: String,
    /// The 0x10-byte package IV (header 0x70) - the CTR base counter.
    pub riv: [u8; 16],
    /// `header[0xe7] & 7` - selects the pkg key class.
    pub key_type: u8,
    /// Item-table offset within the data section, from metadata packet 0xD.
    /// Zero when the packet is absent (the usual layout).
    pub items_offset: u64,
}

/// One decrypted item-table entry.
#[derive(Debug, Clone)]
pub struct PkgItem {
    pub name: String,
    /// Absolute file offset of the item's data within the pkg.
    pub data_offset: u64,
    pub data_size: u64,
    pub flags: u32,
}

/// Whether an item-table entry is a directory (no file data) rather than a file,
/// per the low byte of its `flags`. A pkg records directories as their own
/// entries; types 4 and 18 are the directory codes, everything else is a file.
pub(crate) fn is_directory(flags: u32) -> bool {
    matches!(flags & 0xff, 4 | 18)
}

/// Big-endian reads (the pkg header/table are big-endian).
fn be_u32(b: &[u8], at: usize) -> Result<u32, Error> {
    let s = b.get(at..at + 4).ok_or(Error::OutOfBounds("pkg u32"))?;
    Ok(u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
}
fn be_u64(b: &[u8], at: usize) -> Result<u64, Error> {
    let s = b.get(at..at + 8).ok_or(Error::OutOfBounds("pkg u64"))?;
    Ok(u64::from_be_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

/// Metadata packet 0xD carries the item table's offset within the encrypted
/// data section. Absent or unreadable metadata means the usual offset zero;
/// a present-but-wrong offset is caught later by the table range checks.
fn items_offset(bytes: &[u8]) -> u64 {
    let (Ok(meta_off), Ok(meta_count), Ok(meta_size)) = (
        be_u32(bytes, 0x08),
        be_u32(bytes, 0x0c),
        be_u32(bytes, 0x10),
    ) else {
        return 0;
    };
    let start = meta_off as usize;
    let Some(end) = start.checked_add(meta_size as usize) else {
        return 0;
    };
    let Some(meta) = bytes.get(start..end.min(bytes.len())) else {
        return 0;
    };
    let mut at = 0usize;
    for _ in 0..meta_count {
        let (Ok(id), Ok(size)) = (be_u32(meta, at), be_u32(meta, at + 4)) else {
            return 0;
        };
        let size = size as usize;
        if id == 0xd && size >= 8 {
            if let Ok(off) = be_u32(meta, at + 8) {
                return off as u64;
            }
            return 0;
        }
        let Some(next) = at.checked_add(8).and_then(|v| v.checked_add(size)) else {
            return 0;
        };
        if next > meta.len() {
            return 0;
        }
        at = next;
    }
    0
}

/// A range inside the data section must fit the declared data size.
pub(crate) fn check_data_range(
    header: &PkgHeader,
    off: u64,
    len: u64,
    what: &'static str,
) -> Result<(), Error> {
    match off.checked_add(len) {
        Some(end) if end <= header.data_size => Ok(()),
        _ => Err(Error::OutOfBounds(what)),
    }
}

impl PkgHeader {
    pub fn parse(bytes: &[u8]) -> Result<PkgHeader, Error> {
        if bytes.get(0..4) != Some(MAGIC.as_slice()) {
            return Err(Error::BadMagic("pkg magic"));
        }
        let content_id = {
            let r = Reader::new(bytes);
            let cid = r.bytes::<0x30>(0x30)?;
            let n = cid.iter().position(|&b| b == 0).unwrap_or(cid.len());
            String::from_utf8_lossy(&cid[..n]).into_owned()
        };
        let riv = Reader::new(bytes).bytes::<16>(0x70)?;
        let key_type = *bytes.get(0xe7).ok_or(Error::OutOfBounds("pkg key_type"))? & 7;
        Ok(PkgHeader {
            item_count: be_u32(bytes, 0x14)?,
            data_offset: be_u64(bytes, 0x20)?,
            data_size: be_u64(bytes, 0x28)?,
            content_id,
            riv,
            key_type,
            items_offset: items_offset(bytes),
        })
    }

    /// The per-package AES-128-CTR session key: `AES-128-ECB-encrypt(pkg_key, riv)`.
    pub(crate) fn session_key(&self) -> Result<[u8; 16], Error> {
        let pkg_key = match self.key_type {
            2 => keys::PKG_TYPE2,
            // Types 3 and 4 exist (PSM and friends) but their constant keys
            // are not confirmed here, so name the type instead of guessing.
            3 => return Err(Error::MissingKey("pkg key type 3")),
            4 => return Err(Error::MissingKey("pkg key type 4")),
            _ => return Err(Error::MissingKey("pkg key type")),
        };
        let cipher = aes::Aes128::new(GenericArray::from_slice(&pkg_key));
        let mut block = GenericArray::clone_from_slice(&self.riv);
        cipher.encrypt_block(&mut block);
        Ok(block.into())
    }
}

/// A decryptor over a pkg's CTR stream.
pub struct Pkg<'a> {
    bytes: &'a [u8],
    header: PkgHeader,
    session_key: [u8; 16],
}

impl<'a> Pkg<'a> {
    pub fn open(bytes: &'a [u8]) -> Result<Pkg<'a>, Error> {
        let header = PkgHeader::parse(bytes)?;
        let session_key = header.session_key()?;
        Ok(Pkg {
            bytes,
            header,
            session_key,
        })
    }

    pub fn header(&self) -> &PkgHeader {
        &self.header
    }

    /// Decrypt `len` bytes of the CTR stream starting at absolute offset `off`
    /// (which must be >= data_offset).
    pub fn decrypt_at(&self, off: u64, len: usize) -> Result<Vec<u8>, Error> {
        let rel = off
            .checked_sub(self.header.data_offset)
            .ok_or(Error::OutOfBounds("pkg offset before data"))?;
        check_data_range(&self.header, rel, len as u64, "pkg stream range")?;
        let start = usize::try_from(off).map_err(|_| Error::OutOfBounds("pkg stream range"))?;
        let end = start
            .checked_add(len)
            .ok_or(Error::OutOfBounds("pkg stream range"))?;
        let src = self
            .bytes
            .get(start..end)
            .ok_or(Error::OutOfBounds("pkg truncated"))?;
        let mut buf = src.to_vec();
        let mut c = Aes128Ctr::new(
            GenericArray::from_slice(&self.session_key),
            GenericArray::from_slice(&self.header.riv),
        );
        // Seek to this offset within the single data-section CTR stream.
        c.seek(rel);
        c.apply_keystream(&mut buf);
        Ok(buf)
    }

    /// Extract every file entry into a [`MemVfs`], CTR-decrypting each item's
    /// data. Directory entries carry no data and only imply structure, so they are
    /// skipped (the tree is implicit in the '/'-separated file paths). The result
    /// is the app's on-disk file tree - for a retail app that is still the
    /// PFS-encrypted "raw dump" form the PFS layer then decrypts.
    pub fn extract(&self) -> Result<MemVfs, Error> {
        let mut vfs = MemVfs::new();
        for item in self.items()? {
            if is_directory(item.flags) {
                continue;
            }
            let len =
                usize::try_from(item.data_size).map_err(|_| Error::OutOfBounds("pkg item data"))?;
            let data = self.decrypt_at(item.data_offset, len)?;
            vfs.insert(item.name, data);
        }
        Ok(vfs)
    }

    /// Decrypt and parse the item (file) table.
    pub fn items(&self) -> Result<Vec<PkgItem>, Error> {
        // Each entry is 0x20 bytes; item names live inline in the data
        // section too, at offsets relative to its start.
        let table_len = (self.header.item_count as usize)
            .checked_mul(0x20)
            .ok_or(Error::OutOfBounds("pkg item table"))?;
        check_data_range(
            &self.header,
            self.header.items_offset,
            table_len as u64,
            "pkg item table",
        )?;
        let table_abs = self
            .header
            .data_offset
            .checked_add(self.header.items_offset)
            .ok_or(Error::OutOfBounds("pkg item table"))?;
        let table = self.decrypt_at(table_abs, table_len)?;
        let mut out = Vec::with_capacity(self.header.item_count as usize);
        for i in 0..self.header.item_count as usize {
            let e = i * 0x20;
            let name_offset = be_u32(&table, e)? as u64;
            let name_size = be_u32(&table, e + 4)? as usize;
            let data_offset = be_u64(&table, e + 8)?;
            let data_size = be_u64(&table, e + 0x10)?;
            let flags = be_u32(&table, e + 0x18)?;
            check_data_range(&self.header, name_offset, name_size as u64, "pkg item name")?;
            if !is_directory(flags) {
                check_data_range(&self.header, data_offset, data_size, "pkg item data")?;
            }
            // Names are CTR-encrypted at data_offset + name_offset.
            let name_abs = self
                .header
                .data_offset
                .checked_add(name_offset)
                .ok_or(Error::OutOfBounds("pkg item name"))?;
            let name_bytes = self.decrypt_at(name_abs, name_size)?;
            let name = String::from_utf8_lossy(&name_bytes).into_owned();
            out.push(PkgItem {
                name,
                data_offset: self
                    .header
                    .data_offset
                    .checked_add(data_offset)
                    .ok_or(Error::OutOfBounds("pkg item data"))?,
                data_size,
                flags,
            });
        }
        Ok(out)
    }
}

/// Build a synthetic type-2 pkg for tests: `items` of (name, data, flags),
/// the item table at `items_offset` within the data section, optionally
/// announced by metadata packet 0xD.
#[cfg(test)]
pub(crate) fn synthetic_pkg(
    items: &[(&str, &[u8], u32)],
    items_offset: u32,
    announce_offset: bool,
    key_type: u8,
) -> Vec<u8> {
    fn put32(b: &mut [u8], at: usize, v: u32) {
        b[at..at + 4].copy_from_slice(&v.to_be_bytes());
    }
    fn put64(b: &mut [u8], at: usize, v: u64) {
        b[at..at + 8].copy_from_slice(&v.to_be_bytes());
    }
    // Data section plaintext: padding, table, names, then item data.
    let table_len = items.len() * 0x20;
    let names_at = items_offset as usize + table_len;
    let mut name_off = Vec::new();
    let mut cur = names_at;
    for (name, _, _) in items {
        name_off.push(cur);
        cur += name.len();
    }
    let mut data_off = Vec::new();
    for (_, data, _) in items {
        data_off.push(cur);
        cur += data.len();
    }
    let mut plain = vec![0u8; cur];
    for (i, (name, data, flags)) in items.iter().enumerate() {
        let e = items_offset as usize + i * 0x20;
        put32(&mut plain, e, name_off[i] as u32);
        put32(&mut plain, e + 4, name.len() as u32);
        put64(&mut plain, e + 8, data_off[i] as u64);
        put64(&mut plain, e + 0x10, data.len() as u64);
        put32(&mut plain, e + 0x18, *flags);
        plain[name_off[i]..name_off[i] + name.len()].copy_from_slice(name.as_bytes());
        plain[data_off[i]..data_off[i] + data.len()].copy_from_slice(data);
    }
    // Header, ext header, metadata, then the encrypted data section.
    let meta_at = 0x280usize;
    let mut meta = Vec::new();
    if announce_offset {
        meta.extend_from_slice(&2u32.to_be_bytes());
        meta.extend_from_slice(&4u32.to_be_bytes());
        meta.extend_from_slice(&0x15u32.to_be_bytes());
        meta.extend_from_slice(&0xdu32.to_be_bytes());
        meta.extend_from_slice(&0x28u32.to_be_bytes());
        meta.extend_from_slice(&items_offset.to_be_bytes());
        meta.extend_from_slice(&(table_len as u32).to_be_bytes());
        meta.extend_from_slice(&[0u8; 32]);
    }
    let data_at = (meta_at + meta.len()).next_multiple_of(16);
    let riv = [7u8; 16];
    let mut out = vec![0u8; data_at];
    out[0..4].copy_from_slice(MAGIC);
    put32(&mut out, 0x08, meta_at as u32);
    put32(&mut out, 0x0c, if announce_offset { 2 } else { 0 });
    put32(&mut out, 0x10, meta.len() as u32);
    put32(&mut out, 0x14, items.len() as u32);
    put64(&mut out, 0x18, (data_at + plain.len()) as u64);
    put64(&mut out, 0x20, data_at as u64);
    put64(&mut out, 0x28, plain.len() as u64);
    out[0x30..0x30 + 9].copy_from_slice(b"TEST00001");
    out[0x70..0x80].copy_from_slice(&riv);
    put32(&mut out, 0xe4, 0xc000_0000 | key_type as u32);
    out[meta_at..meta_at + meta.len()].copy_from_slice(&meta);
    let header = PkgHeader::parse(&out).expect("synthetic header");
    let session = {
        let cipher = aes::Aes128::new(GenericArray::from_slice(&keys::PKG_TYPE2));
        let mut block = GenericArray::clone_from_slice(&riv);
        cipher.encrypt_block(&mut block);
        block
    };
    let _ = header;
    let mut c = Aes128Ctr::new(&session, GenericArray::from_slice(&riv));
    c.apply_keystream(&mut plain);
    out.extend_from_slice(&plain);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testfix;
    use crate::vfs::Vfs;

    #[test]
    fn an_offset_item_table_is_read_from_metadata() {
        let bytes = synthetic_pkg(
            &[
                ("eboot.bin", b"hello", 0),
                ("sce_sys/param.sfo", b"sfo!", 0),
            ],
            0x40,
            true,
            2,
        );
        let pkg = Pkg::open(&bytes).expect("open");
        assert_eq!(pkg.header().items_offset, 0x40);
        let items = pkg.items().expect("items");
        assert_eq!(items.len(), 2);
        assert_eq!(items[0].name, "eboot.bin");
        let vfs = pkg.extract().expect("extract");
        assert_eq!(vfs.read("eboot.bin").unwrap(), b"hello");
    }

    #[test]
    fn a_table_at_zero_without_metadata_still_reads() {
        let bytes = synthetic_pkg(&[("eboot.bin", b"hi", 0)], 0, false, 2);
        let pkg = Pkg::open(&bytes).expect("open");
        assert_eq!(pkg.header().items_offset, 0);
        assert_eq!(pkg.items().expect("items")[0].name, "eboot.bin");
    }

    #[test]
    fn a_truncated_pkg_errors_instead_of_panicking() {
        let bytes = synthetic_pkg(&[("eboot.bin", b"hello world", 0)], 0, true, 2);
        let cut = &bytes[..bytes.len() - 4];
        let pkg = Pkg::open(cut).expect("open");
        assert!(pkg.extract().is_err());
    }

    #[test]
    fn an_unconfirmed_key_type_names_itself() {
        for (key_type, want) in [(3u8, "pkg key type 3"), (4, "pkg key type 4")] {
            let bytes = synthetic_pkg(&[("eboot.bin", b"hi", 0)], 0, true, key_type);
            match Pkg::open(&bytes).map(|_| ()) {
                Err(Error::MissingKey(got)) => assert_eq!(got, want),
                other => panic!("key type {key_type}: {other:?}"),
            }
        }
    }

    #[test]
    fn decrypts_pkg_item_table_from_head_bin() {
        // head.bin is the pkg header + item table (the data blob is truncated),
        // so we can validate the CTR primitive by decrypting the file names.
        let Some(head) = testfix::read("sce_sys/package/head.bin") else {
            return;
        };
        let pkg = Pkg::open(&head).expect("open pkg header");
        assert_eq!(pkg.header().key_type, 2);
        assert!(!pkg.header().content_id.is_empty()); // value is title-specific

        let items = pkg.items().expect("decrypt item table");
        // The table names must decrypt to sane paths.
        let names: Vec<&str> = items.iter().map(|i| i.name.as_str()).collect();
        assert!(
            names.contains(&"eboot.bin"),
            "eboot.bin not among {} decrypted names (first few: {:?})",
            names.len(),
            &names[..names.len().min(6)]
        );
        assert!(names.iter().any(|n| n.contains("sce_sys/param.sfo")));
    }
}
