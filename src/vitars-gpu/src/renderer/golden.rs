//! Golden pictures for the guest tests, recorded from
//! the proven direct-Vulkan renderer on lavapipe at
//! `0bb2c98`, the last head before that tree was
//! deleted, and frozen here whole: every scene and
//! chain outcome the tests compared against the proven
//! renderer, in the order each test asked for it, plus
//! the present-quad pictures. A test consumes its
//! records in order through [`expected_scene`],
//! [`expected_chain`] and [`expected_pixels`], so the
//! comparison that stood against a second renderer
//! stands against its recorded answers instead, byte
//! for byte, target field for target field.
//!
//! The records are exact lavapipe bytes, as the
//! dual-run gate measured them; a shape whose filtering
//! or multisample resolve a different driver rounds
//! differently can differ here where the two-renderer
//! comparison agreed on that driver. That is the
//! stated limit of a frozen picture, and the reason
//! the analytic pixel assertions beside these records
//! stay.
//!
//! `golden_data.b64` is the record stream compressed
//! and base64-spelled:
//! per test, its name and its records in asking order,
//! each a kind byte, a length and the outcome spelled
//! as the capture wrote it - drawn bytes, or a refusal
//! by its `IneligibleReason::ALL` slot; chain targets
//! field by field, depth writeback planes included,
//! the final image by extent alone, which is all the
//! comparisons ever read of it.

use std::collections::HashMap;
use std::io::Read;
use std::sync::OnceLock;

use super::guest::{GuestChainTarget, GuestDepthWriteback, GuestFinalImage};
use super::refusal::IneligibleReason;

/// One recorded single-scene outcome.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum ExpectedScene {
    Drawn(Vec<u8>),
    Ineligible(IneligibleReason),
}

/// One recorded chain outcome.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum ExpectedChain {
    Drawn(Vec<GuestChainTarget>),
    Ineligible(IneligibleReason),
}

/// The recorded answers behind the asking shape the
/// guest tests already spell: a scene or a chain is
/// asked for by name and the next recorded outcome
/// answers, in the order the proven renderer was
/// asked. The shape arguments are the test's own
/// spelling of what it asked; the record is the
/// answer, so they are read for nothing here.
#[derive(Clone, Copy)]
pub(crate) struct GoldenRenderer;

impl GoldenRenderer {
    pub(crate) fn new<D>(_device: &D) -> Self {
        Self
    }

    pub(crate) fn draw_scene<D, S: ?Sized>(
        &self,
        _device: &D,
        _shape: &S,
        _clear: [f32; 4],
    ) -> ExpectedScene {
        expected_scene()
    }

    pub(crate) fn draw_chain<D, C: ?Sized>(
        &self,
        _device: &D,
        _chain: &C,
        _clear: [f32; 4],
        _cap: u32,
    ) -> ExpectedChain {
        expected_chain()
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Scene,
    Chain,
    Pixels,
}

struct Records {
    by_test: HashMap<String, Vec<(Kind, Vec<u8>)>>,
}

fn decode_base64(text: &str) -> Vec<u8> {
    let mut out = Vec::new();
    let mut acc = 0u32;
    let mut bits = 0u32;
    for byte in text.bytes() {
        let value = match byte {
            b'A'..=b'Z' => u32::from(byte - b'A'),
            b'a'..=b'z' => u32::from(byte - b'a') + 26,
            b'0'..=b'9' => u32::from(byte - b'0') + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' | b'\n' | b'\r' => continue,
            other => panic!("golden base64 byte {other} stands unspelled"),
        };
        acc = (acc << 6) | value;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    out
}

fn records() -> &'static Records {
    static RECORDS: OnceLock<Records> = OnceLock::new();
    RECORDS.get_or_init(|| {
        let compressed = decode_base64(include_str!("golden_data.b64"));
        let mut raw = Vec::new();
        flate2::read::ZlibDecoder::new(&compressed[..])
            .read_to_end(&mut raw)
            .expect("golden data decompresses");
        let mut at = 0usize;
        let mut take = |count: usize| {
            let slice = raw
                .get(at..at + count)
                .expect("golden data stands whole");
            at += count;
            slice
        };
        let tests = u32::from_le_bytes(take(4).try_into().expect("golden word"));
        let mut by_test = HashMap::new();
        for _ in 0..tests {
            let name_len = u16::from_le_bytes(take(2).try_into().expect("golden name length"));
            let name = String::from_utf8(take(name_len as usize).to_vec())
                .expect("golden test name stands utf8");
            let count = u32::from_le_bytes(take(4).try_into().expect("golden word"));
            let mut records = Vec::new();
            for _ in 0..count {
                let kind = match take(1)[0] {
                    0 => Kind::Scene,
                    1 => Kind::Chain,
                    2 => Kind::Pixels,
                    other => panic!("golden record kind {other} stands unspelled"),
                };
                let len = u32::from_le_bytes(take(4).try_into().expect("golden word")) as usize;
                records.push((kind, take(len).to_vec()));
            }
            by_test.insert(name, records);
        }
        assert_eq!(at, raw.len(), "golden data stands consumed whole");
        Records { by_test }
    })
}

thread_local! {
    static CURSORS: std::cell::RefCell<HashMap<String, usize>> =
        std::cell::RefCell::new(HashMap::new());
}

/// The next recorded outcome this test asked the proven
/// renderer for, of the kind it asks now. A test with
/// no record, a record of another kind, or one record
/// too many fails by name: the asking order is the
/// contract, and a shifted order must never compare a
/// picture against another shape's answer quietly.
fn next(kind: Kind) -> Vec<u8> {
    let test = std::thread::current()
        .name()
        .expect("golden records stand under a named test thread")
        .to_string();
    let records = records()
        .by_test
        .get(&test)
        .unwrap_or_else(|| panic!("no golden records stand for {test}"));
    let index = CURSORS.with(|cursors| {
        let mut cursors = cursors.borrow_mut();
        let index = cursors.entry(test.clone()).or_insert(0);
        let at = *index;
        *index += 1;
        at
    });
    let (recorded, payload) = records.get(index).unwrap_or_else(|| {
        panic!(
            "{test} asks golden record {} past its {} recorded",
            index + 1,
            records.len()
        )
    });
    assert_eq!(
        *recorded, kind,
        "{test} golden record {} stands {recorded:?}, asked {kind:?}",
        index + 1
    );
    payload.clone()
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn u8(&mut self) -> u8 {
        let value = *self.bytes.get(self.at).expect("golden payload stands whole");
        self.at += 1;
        value
    }

    fn u32(&mut self) -> u32 {
        let value = u32::from_le_bytes(
            self.bytes
                .get(self.at..self.at + 4)
                .expect("golden payload stands whole")
                .try_into()
                .expect("golden word"),
        );
        self.at += 4;
        value
    }

    fn bytes(&mut self) -> Vec<u8> {
        let len = self.u32() as usize;
        let value = self
            .bytes
            .get(self.at..self.at + len)
            .expect("golden payload stands whole")
            .to_vec();
        self.at += len;
        value
    }

    fn reason(&mut self) -> IneligibleReason {
        let slot = self.u8() as usize;
        *IneligibleReason::ALL
            .get(slot)
            .expect("golden refusal slot stands named")
    }

    fn done(&self) {
        assert_eq!(self.at, self.bytes.len(), "golden payload stands consumed whole");
    }
}

/// The next recorded single-scene outcome.
pub(crate) fn expected_scene() -> ExpectedScene {
    let payload = next(Kind::Scene);
    let mut reader = Reader {
        bytes: &payload,
        at: 0,
    };
    let outcome = match reader.u8() {
        0 => ExpectedScene::Drawn(reader.bytes()),
        1 => ExpectedScene::Ineligible(reader.reason()),
        other => panic!("golden scene outcome {other} stands unspelled"),
    };
    reader.done();
    outcome
}

/// The next recorded scene's pixels, refusing by name
/// where the recorded scene refused.
pub(crate) fn expected_scene_pixels() -> Vec<u8> {
    match expected_scene() {
        ExpectedScene::Drawn(pixels) => pixels,
        ExpectedScene::Ineligible(reason) => {
            panic!("golden scene refused: {}", reason.as_str())
        }
    }
}

/// The next recorded chain outcome, targets whole.
pub(crate) fn expected_chain() -> ExpectedChain {
    let payload = next(Kind::Chain);
    let mut reader = Reader {
        bytes: &payload,
        at: 0,
    };
    let outcome = match reader.u8() {
        0 => {
            let count = reader.u32();
            let mut targets = Vec::new();
            for _ in 0..count {
                let data_addr = reader.u32();
                let width = reader.u32();
                let height = reader.u32();
                let stride_px = reader.u32();
                let format = reader.u32();
                let gamma = reader.u8() != 0;
                let raw_msaa = reader.u8() != 0;
                let rgba = reader.bytes();
                let depth_count = reader.u32();
                let mut depth_writeback = Vec::new();
                for _ in 0..depth_count {
                    depth_writeback.push(GuestDepthWriteback {
                        depth_addr: reader.u32(),
                        stencil_addr: reader.u32(),
                        width: reader.u32(),
                        height: reader.u32(),
                        stride_samples: reader.u32(),
                        depth_sample_bytes: reader.u32(),
                        depth: reader.bytes(),
                        stencil: reader.bytes(),
                    });
                }
                let final_image = match reader.u8() {
                    0 => None,
                    1 => {
                        let (image_width, image_height) = (reader.u32(), reader.u32());
                        Some(GuestFinalImage {
                            data_addr,
                            width: image_width,
                            height: image_height,
                            stored_width: image_width,
                            stored_height: image_height,
                            stride_px,
                            format,
                            gamma,
                            generation: 0,
                        })
                    }
                    other => panic!("golden final image {other} stands unspelled"),
                };
                targets.push(GuestChainTarget {
                    data_addr,
                    width,
                    height,
                    stride_px,
                    format,
                    gamma,
                    raw_msaa,
                    rgba,
                    depth_writeback,
                    final_image,
                });
            }
            ExpectedChain::Drawn(targets)
        }
        1 => ExpectedChain::Ineligible(reader.reason()),
        other => panic!("golden chain outcome {other} stands unspelled"),
    };
    reader.done();
    outcome
}


/// The next recorded present-quad picture.
pub(crate) fn expected_pixels() -> Vec<u8> {
    next(Kind::Pixels)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn golden_data_stands_whole() {
        let records = records();
        assert_eq!(records.by_test.len(), 131, "golden test count");
        assert_eq!(
            records.by_test.values().map(Vec::len).sum::<usize>(),
            1306,
            "golden record count"
        );
    }
}
