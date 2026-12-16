//! `sce_sys/package/work.bin` - the NPDRM RIF (Rights Information File) that
//! carries the license key.
//!
//! For a game we own, the RIF holds the `klicensee` - the 16-byte secret that
//! seeds PFS decryption of gamedata. A NoNpDrm dump writes a "fake" RIF with a
//! fixed account id (`0x0123456789ABCDEF`); the 16 bytes at offset 0x50 are the
//! klicensee used verbatim (no decrypt - a NoNpDrm/zRIF license carries the key
//! in the clear, unlike a console-bound retail RIF).
//!
//! Layout: version/type flags at 0x00, the account id at 0x08, the 0x30-byte
//! content id at 0x10, and the klicensee at 0x50.

use super::{Error, Reader};

const AID_OFF: usize = 0x08;
const CONTENT_ID_OFF: usize = 0x10;
const CONTENT_ID_LEN: usize = 0x30;
const KEY_OFF: usize = 0x50;
const KEY_LEN: usize = 0x10;
const RIF_LEN: usize = 512;
const ZRIF_DICT_LEN: usize = 1024;
const ZRIF_DICT_ZLIB_B64: &str = "eNpjYBgFo2AU0AsYAIElGt8MRJiDCAsw3xhEmIAIU4N4AwNdRxcXZ3+/EJCAkW6Ac7C7ARwYgviuQAaIdoPSzlDaBUo7QmknIM3ACIZM78+u7kx3VWYEAGJ9HV0=";
/// The account id NoNpDrm stamps into a fake RIF.
pub const NONPDRM_FAKE_AID: u64 = 0x0123_4567_89AB_CDEF;

/// A parsed RIF.
#[derive(Debug, Clone)]
pub struct Rif {
    /// Account id (`NONPDRM_FAKE_AID` for a NoNpDrm fake RIF).
    pub account_id: u64,
    /// Content id, e.g. `"XXYYYY-ABCD00001_00-0123456789ABCDEF"`.
    pub content_id: String,
    /// The 16-byte klicensee at 0x50 (used verbatim for a NoNpDrm license).
    pub key: [u8; KEY_LEN],
}

impl Rif {
    pub fn parse(bytes: &[u8]) -> Result<Rif, Error> {
        let r = Reader::new(bytes);
        let account_id = r.u64(AID_OFF)?;
        let cid = r.bytes::<CONTENT_ID_LEN>(CONTENT_ID_OFF)?;
        let n = cid.iter().position(|&b| b == 0).unwrap_or(cid.len());
        let content_id = String::from_utf8_lossy(&cid[..n]).into_owned();
        let key = r.bytes::<KEY_LEN>(KEY_OFF)?;
        Ok(Rif {
            account_id,
            content_id,
            key,
        })
    }

    /// True if this looks like a NoNpDrm fake RIF (fixed account id).
    pub fn is_fake(&self) -> bool {
        self.account_id == NONPDRM_FAKE_AID
    }

    /// The 16-byte klicensee - the key field, used as-is (no decrypt).
    pub fn klicensee(&self) -> [u8; 16] {
        self.key
    }

    /// Refuse a licence that cannot key this title's PFS, with the reason.
    ///
    /// Only a NoNpDrm fake RIF carries its klicensee in the clear; a retail
    /// console-bound RIF's key field is encrypted for one account, so using
    /// it verbatim can only fail later as an opaque sector HMAC mismatch.
    /// A fake RIF for a different content id (another region or title) is
    /// the same trap: sound licence, wrong package. Both are named here,
    /// before any decryption, instead of surfacing as an integrity failure.
    pub fn check_usable(&self, expected_content_id: Option<&str>) -> Result<(), Error> {
        if !self.is_fake() {
            return Err(Error::Io(
                "licence is not a NoNpDrm fake licence (console-bound work.bin cannot be used)"
                    .into(),
            ));
        }
        if self.key == [0u8; KEY_LEN] {
            return Err(Error::Io("licence carries an empty key".into()));
        }
        if let Some(expected) = expected_content_id
            && !expected.is_empty()
            && !self.content_id.is_empty()
            && self.content_id != expected
        {
            return Err(Error::Io(format!(
                "licence does not match this package (licence {}, package {})",
                self.content_id, expected
            )));
        }
        Ok(())
    }
}

/// Why pasted text is not even shaped like a zRIF, when that is plain.
///
/// A real zRIF is the base64 of a zlib stream, usually with a preset
/// dictionary, and runs to roughly ninety characters. Text far shorter
/// than that is some other key or a truncated copy, and saying so beats a
/// bare "invalid". The opening characters vary with the zlib window and
/// dictionary use, so they are not part of the shape.
pub fn zrif_shape_hint(text: &str) -> Option<&'static str> {
    let stripped: String = text.chars().filter(|c| !c.is_whitespace()).collect();
    if stripped.len() < 70 {
        return Some("text is too short to be a zRIF licence");
    }
    None
}

/// Decode a zRIF licence into its 512-byte `work.bin` form.
pub fn decode_zrif(text: &str) -> Result<Vec<u8>, Error> {
    // A pasted licence may be line-wrapped, carry copy artefacts inside it,
    // or sit beside a label. Try the whole text with whitespace stripped
    // first, then each base64 token longest-first; the dictionary, Adler
    // and fake-RIF checks below decide, so extra candidates cannot turn a
    // wrong string into an accepted licence.
    let stripped: String = text
        .chars()
        .filter(|c| !c.is_whitespace() && !matches!(c, '\u{200b}' | '\u{feff}'))
        .collect();
    let mut candidates = vec![stripped.as_str()];
    let mut tokens: Vec<&str> = text
        .split(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '+' | '/' | '-' | '_' | '=')))
        .filter(|t| !t.is_empty())
        .collect();
    tokens.sort_by_key(|t| std::cmp::Reverse(t.len()));
    candidates.extend(tokens);
    // A label joined by '=' keeps the licence after that '='.
    if let Some((_, after)) = stripped.split_once('=') {
        candidates.push(after);
    }
    let mut last_err = Error::BadMagic("zRIF licence");
    for candidate in candidates {
        match decode_zrif_candidate(candidate) {
            Ok(rif) => return Ok(rif),
            Err(e) => last_err = e,
        }
    }
    Err(last_err)
}

fn decode_zrif_candidate(text: &str) -> Result<Vec<u8>, Error> {
    let compressed = decode_base64(text)?;
    if compressed.len() < 11 || compressed.len() > 1024 {
        return Err(Error::BadMagic("zRIF licence"));
    }
    // A zRIF is a zlib stream, but writers differ: the preset dictionary
    // form at a 1 KiB window is the common one, while other tools emit a
    // larger window or no dictionary at all. Accept every sound zlib
    // header instead of only the common one; the dictionary checksum,
    // the stream Adler and the fake-RIF checks below still decide.
    let cmf = compressed[0];
    let flg = compressed[1];
    if cmf & 0x0f != 8
        || cmf >> 4 > 7
        || !((u16::from(cmf) << 8) | u16::from(flg)).is_multiple_of(31)
    {
        return Err(Error::BadMagic("zRIF licence"));
    }
    let dict = if flg & 0x20 != 0 {
        let dict = zrif_dictionary()?;
        let dict_adler = u32::from_be_bytes(
            compressed[2..6]
                .try_into()
                .map_err(|_| Error::BadMagic("zRIF licence"))?,
        );
        if dict_adler != adler32(&dict) {
            return Err(Error::BadMagic("zRIF licence"));
        }
        dict
    } else {
        Vec::new()
    };
    let header_len = if dict.is_empty() { 2 } else { 6 };
    if compressed.len() < header_len + 5 {
        return Err(Error::BadMagic("zRIF licence"));
    }
    let payload = &compressed[header_len..];

    // The dictionary is the output window preceding the licence.
    let window = dict.len();
    let mut out = vec![0u8; window + RIF_LEN + 1];
    out[..window].copy_from_slice(&dict);
    let mut decompressor = Box::new(miniz_oxide::inflate::core::DecompressorOxide::new());
    let (status, consumed, written) = miniz_oxide::inflate::core::decompress(
        &mut decompressor,
        payload,
        &mut out,
        window,
        miniz_oxide::inflate::core::inflate_flags::TINFL_FLAG_USING_NON_WRAPPING_OUTPUT_BUF,
    );
    if status != miniz_oxide::inflate::TINFLStatus::Done || written != RIF_LEN {
        return Err(Error::BadMagic("zRIF licence"));
    }
    // The Adler follows the deflate stream, but some licence sources pad
    // the base64 with 'A' instead of '=', leaving zero bytes after it.
    // Those zeros are inert padding; anything else after the Adler is not
    // part of a sound licence.
    let Some(adler_bytes) = payload.get(consumed..consumed + 4) else {
        return Err(Error::BadMagic("zRIF licence"));
    };
    if payload[consumed + 4..].iter().any(|&b| b != 0) {
        return Err(Error::BadMagic("zRIF licence"));
    }
    let expected_adler = u32::from_be_bytes(
        adler_bytes
            .try_into()
            .map_err(|_| Error::BadMagic("zRIF licence"))?,
    );
    let rif = out[window..window + RIF_LEN].to_vec();
    if adler32(&rif) != expected_adler {
        return Err(Error::BadMagic("zRIF licence"));
    }
    let parsed = Rif::parse(&rif)?;
    if !parsed.is_fake()
        || parsed.content_id.is_empty()
        || !parsed.content_id.bytes().all(|b| b.is_ascii_graphic())
        || parsed.key == [0u8; KEY_LEN]
    {
        return Err(Error::BadMagic("zRIF licence"));
    }
    Ok(rif)
}

fn zrif_dictionary() -> Result<Vec<u8>, Error> {
    let compressed = decode_base64(ZRIF_DICT_ZLIB_B64)?;
    let dict = miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(&compressed, ZRIF_DICT_LEN)
        .map_err(|_| Error::BadMagic("zRIF licence"))?;
    if dict.len() != ZRIF_DICT_LEN {
        return Err(Error::BadMagic("zRIF licence"));
    }
    Ok(dict)
}

fn decode_base64(text: &str) -> Result<Vec<u8>, Error> {
    let mut bytes = Vec::new();
    for ch in text.chars() {
        if ch.is_whitespace() || ch == '\u{200b}' || ch == '\u{feff}' {
            continue;
        }
        if !ch.is_ascii() {
            return Err(Error::BadMagic("zRIF licence"));
        }
        bytes.push(ch as u8);
    }
    // Missing padding is a copy artefact, not a different licence.
    while !bytes.len().is_multiple_of(4) {
        bytes.push(b'=');
    }
    if bytes.is_empty() || bytes.len() > 2048 {
        return Err(Error::BadMagic("zRIF licence"));
    }
    let padding = bytes.iter().rev().take_while(|&&b| b == b'=').count();
    if padding > 2 || bytes[..bytes.len() - padding].contains(&b'=') {
        return Err(Error::BadMagic("zRIF licence"));
    }

    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    for chunk in bytes.chunks_exact(4) {
        let mut values = [0u8; 4];
        for (i, &b) in chunk.iter().enumerate() {
            values[i] = match b {
                b'A'..=b'Z' => b - b'A',
                b'a'..=b'z' => b - b'a' + 26,
                b'0'..=b'9' => b - b'0' + 52,
                b'+' | b'-' => 62,
                b'/' | b'_' => 63,
                b'=' => 0,
                _ => return Err(Error::BadMagic("zRIF licence")),
            };
        }
        let is_last = std::ptr::eq(chunk, &bytes[bytes.len() - 4..]);
        if is_last && padding == 2 && values[1] & 0x0f != 0 {
            return Err(Error::BadMagic("zRIF licence"));
        }
        if is_last && padding == 1 && values[2] & 0x03 != 0 {
            return Err(Error::BadMagic("zRIF licence"));
        }
        let word = (u32::from(values[0]) << 18)
            | (u32::from(values[1]) << 12)
            | (u32::from(values[2]) << 6)
            | u32::from(values[3]);
        out.push((word >> 16) as u8);
        if !(is_last && padding == 2) {
            out.push((word >> 8) as u8);
        }
        if !(is_last && padding > 0) {
            out.push(word as u8);
        }
    }
    Ok(out)
}

fn adler32(bytes: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let mut a = 1u32;
    let mut b = 0u32;
    for &byte in bytes {
        a = (a + u32::from(byte)) % MOD;
        b = (b + a) % MOD;
    }
    (b << 16) | a
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testfix;

    #[test]
    fn parses_fixture_rif() {
        // Opt-in acid test against a privately-supplied dump (skips if absent).
        // Asserts only universal NoNpDrm RIF invariants, no title-specific values.
        let Some(bytes) = testfix::read("sce_sys/package/work.bin") else {
            return;
        };
        let rif = Rif::parse(&bytes).expect("parse work.bin");
        assert_eq!(rif.account_id, NONPDRM_FAKE_AID);
        assert!(rif.is_fake());
        // A content id is present and printable ASCII (format is title-independent).
        assert!(!rif.content_id.is_empty());
        assert!(
            rif.content_id
                .bytes()
                .all(|b| b.is_ascii_graphic() || b == b'-' || b == b'_')
        );
        // The key field is present and non-zero.
        assert_ne!(rif.key, [0u8; 16]);
    }

    const SYNTHETIC_ZRIF: &str =
        "KO5ifR1dQ+eHBoCM1XV0cnYBmw+y38DQyNjE1MzcwhIk7OqGz3+MTMwsrGzsHJxc3Dy8fPwCozE+uAEAbTsMaQ==";

    #[test]
    fn decodes_synthetic_zrif() {
        let rif = decode_zrif(&format!("\u{feff}  {SYNTHETIC_ZRIF}\u{00a0}\u{200b}\n"))
            .expect("decode zRIF");
        assert_eq!(rif.len(), RIF_LEN);
        let parsed = Rif::parse(&rif).expect("parse decoded RIF");
        assert!(parsed.is_fake());
        assert_eq!(parsed.content_id, "UP0000-ABCD00001_00-0123456789ABCDEF");
        assert_eq!(
            parsed.key,
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
        );
    }

    #[test]
    fn decodes_pasted_zrif_variants() {
        // Label line, unicode whitespace, missing padding, URL-safe alphabet:
        // copy artefacts around a sound licence must not refuse it.
        let labelled = format!("zRIF: {SYNTHETIC_ZRIF}\n");
        assert_eq!(decode_zrif(&labelled).unwrap().len(), RIF_LEN);
        let unpadded = SYNTHETIC_ZRIF.trim_end_matches('=');
        assert_eq!(decode_zrif(unpadded).unwrap().len(), RIF_LEN);
        let url_safe = SYNTHETIC_ZRIF.replace('+', "-").replace('/', "_");
        assert_eq!(decode_zrif(&url_safe).unwrap().len(), RIF_LEN);
        let wrapped = format!(
            "{}\u{200b}{}\u{00a0}{}",
            &SYNTHETIC_ZRIF[..40],
            &SYNTHETIC_ZRIF[40..70],
            &SYNTHETIC_ZRIF[70..]
        );
        assert_eq!(decode_zrif(&wrapped).unwrap().len(), RIF_LEN);
        assert_eq!(
            decode_zrif(&format!("zRIF={SYNTHETIC_ZRIF}"))
                .unwrap()
                .len(),
            RIF_LEN
        );
        let beside_junk = format!("{} {SYNTHETIC_ZRIF}", "a".repeat(200));
        assert_eq!(decode_zrif(&beside_junk).unwrap().len(), RIF_LEN);
    }

    fn synthetic_rif(account_id: u64, content_id: &str) -> Rif {
        Rif {
            account_id,
            content_id: content_id.into(),
            key: [7u8; KEY_LEN],
        }
    }

    #[test]
    fn usable_licence_checks_name_the_reason() {
        let fake = synthetic_rif(NONPDRM_FAKE_AID, "UP0000-ABCD00001_00-0123456789ABCDEF");
        assert!(fake.check_usable(Some(&fake.content_id)).is_ok());
        assert!(fake.check_usable(None).is_ok());

        // A licence for another package is refused by name, not by HMAC.
        let err = fake
            .check_usable(Some("EP0000-ABCD00001_00-0123456789ABCDEF"))
            .unwrap_err()
            .to_string();
        assert!(err.contains("does not match this package"), "{err}");

        // A console-bound licence cannot key PFS offline at all.
        let retail = synthetic_rif(0x0123_4567_89AB_CDEE, &fake.content_id);
        let err = retail.check_usable(None).unwrap_err().to_string();
        assert!(err.contains("console-bound"), "{err}");
    }

    #[test]
    fn decodes_zrif_zlib_variants() {
        // Same synthetic licence, re-encoded by other zlib writers: a larger
        // window with the preset dictionary, and no dictionary at all. Both
        // are sound zRIF text a licence tool can hand out, so neither may be
        // refused for its header alone.
        for variant in [
            "ePlifR1dQ+eHBoCM1XV0cnYBmw+y38DQyNjE1MzcwhIk7OqGz3+MTMwsrGzsHJxc3Dy8fPwCozE+uAEAbTsMaQ==",
            "SOZifR1dQ+eHBoCM1XV0cnYBmw+y38DQyNjE1MzcwhIk7OqGz3+MTMwsrGzsHJxc3Dy8fPwCozE+uAEAbTsMaQ==",
            "eNpjYGQAQab3Z1d3prsqM4YGGACBrqOTswuIYRgP5BgYGhmbmJqZW1iChF3dGPAARiZmFlY2dg5OLm4eXj5+AYZRMKgBAG07DGk=",
        ] {
            let rif = decode_zrif(variant).expect("decode zRIF variant");
            let parsed = Rif::parse(&rif).expect("parse decoded RIF");
            assert!(parsed.is_fake());
            assert_eq!(parsed.content_id, "UP0000-ABCD00001_00-0123456789ABCDEF");
            assert!(zrif_shape_hint(variant).is_none());
        }
    }

    #[test]
    fn decodes_zrif_padded_with_a_instead_of_equals() {
        // Some licence sources pad the base64 with 'A' instead of '=',
        // leaving zero bytes after the stream Adler. The licence inside is
        // sound, so the padding must not refuse it.
        let a_padded = SYNTHETIC_ZRIF.replace('=', "A");
        let rif = decode_zrif(&a_padded).expect("decode A-padded zRIF");
        assert_eq!(rif.len(), RIF_LEN);
        assert!(Rif::parse(&rif).expect("parse decoded RIF").is_fake());

        // A non-zero byte after the Adler is not padding and stays refused.
        let mut raw = decode_base64(SYNTHETIC_ZRIF).expect("base64");
        raw.push(1);
        assert!(decode_zrif(&encode_base64_for_test(&raw)).is_err());
    }

    #[test]
    fn zrif_shape_hint_names_non_zrif_text() {
        assert!(zrif_shape_hint(SYNTHETIC_ZRIF).is_none());
        assert!(zrif_shape_hint("aGVsbG8=").is_some());
        assert!(zrif_shape_hint(&"A".repeat(88)).is_none());
    }

    #[test]
    fn rejects_invalid_zrif() {
        assert!(decode_zrif("").is_err());
        assert!(decode_zrif("not base64!").is_err());
        assert!(decode_zrif(&SYNTHETIC_ZRIF[..SYNTHETIC_ZRIF.len() - 4]).is_err());

        let mut wrong_dict = decode_base64(SYNTHETIC_ZRIF).expect("base64");
        wrong_dict[2] ^= 1;
        assert!(decode_zrif(&encode_base64_for_test(&wrong_dict)).is_err());

        let mut wrong_output = decode_base64(SYNTHETIC_ZRIF).expect("base64");
        let last = wrong_output.len() - 1;
        wrong_output[last] ^= 1;
        assert!(decode_zrif(&encode_base64_for_test(&wrong_output)).is_err());
    }

    fn encode_base64_for_test(bytes: &[u8]) -> String {
        const ALPHABET: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for chunk in bytes.chunks(3) {
            let word = (u32::from(chunk[0]) << 16)
                | (u32::from(*chunk.get(1).unwrap_or(&0)) << 8)
                | u32::from(*chunk.get(2).unwrap_or(&0));
            out.push(ALPHABET[(word >> 18) as usize & 63] as char);
            out.push(ALPHABET[(word >> 12) as usize & 63] as char);
            out.push(if chunk.len() > 1 {
                ALPHABET[(word >> 6) as usize & 63] as char
            } else {
                '='
            });
            out.push(if chunk.len() > 2 {
                ALPHABET[word as usize & 63] as char
            } else {
                '='
            });
        }
        out
    }
}
