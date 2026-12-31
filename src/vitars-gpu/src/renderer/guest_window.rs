//! Guest memory windows judged and packed whole, written
//! from zero for the refounded renderer
//! (`docs/vulkan-restructure.md`, restart 2026-12-27): a
//! program that loads guest memory declares its windows in
//! the link, the capture carries the bytes each window
//! names, and this module spells the one block a stage
//! binds beside its SA bank (binding 1 of sets 0 and 1, as
//! `shader` names them). The block layout is the shader
//! crate's contract, read from its own spellings: one
//! header vec4 per window whose first lane is the guest
//! base address, then each window's bytes at the placement
//! the emitted module indexes. A per-draw fragment set is
//! sized from this draw's reach instead: overlapping
//! windows share one copy of their union, the header also
//! names each window's extent in words and where its span
//! starts, and the block binds as storage. A fixed set
//! binds uniform where it fits the uniform range and
//! storage past it, exactly as the module declared it.
//!
//! Judgement is whole and refuses by name: a declared
//! window the capture did not carry in the same count, a
//! block past the binding range its kind allows, and a
//! storage block on a device with no storage descriptor in
//! the stage or the set. A window over the scene's own
//! colour or depth surface refuses in `guest`, where the
//! scene's ranges stand. A window over an earlier retained
//! colour surface fills from that surface's image instead
//! of the stale captured bytes: the tight rows it meets
//! copy into the packed block in record order, so the
//! latest writer wins where it covers and pitch padding
//! keeps the captured bytes, exactly the guest bytes the
//! surface overwrote. A window splitting a texel of a
//! surface it meets, or sitting off the texel grid, no
//! image copy spells whole and refuses by name, as does a
//! window over an earlier depth plane in `guest`, where
//! the retained store stands. Store windows never reach
//! here: the eligibility judgement refuses them whole by
//! name, as the proven renderer does, because no mirror
//! exists on either path.

use std::sync::Arc;

use vitars_shader::module::{
    MemWindow, mem_window_bind_bytes, mem_window_per_draw, mem_window_placements,
    mem_window_storage,
};

use super::retained::PlanListPricing;
use crate::renderer::refusal::IneligibleReason;

/// The device limits one window block judges against: the
/// binding ranges its two kinds may span, and the storage
/// descriptor counts a storage block needs one of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowLimits {
    pub max_uniform_range: u64,
    pub max_storage_range: u64,
    pub per_stage_storage: u32,
    pub set_storage: u32,
}

/// One stage's window block ready to bind: the packed
/// bytes whole, and whether the module declared them
/// storage, which is the descriptor kind recording binds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WindowBlock {
    pub bytes: Vec<u8>,
    pub storage: bool,
    /// Where each window's data stands in the block, in
    /// declaration order: `(offset, packed bytes)`, the
    /// span a retained-surface fill may overwrite. Bytes
    /// past the packed span are padding no load reads.
    pub data: Vec<(u64, u64)>,
}

/// Empty window shells lent to the judgement whole:
/// the packed block bytes and their placements a
/// finished pass returned, and the addresses and
/// placed spans a per-draw set gathers beside them,
/// held for a later window of the same shape instead
/// of every draw allocating and zeroing its block
/// afresh. A refused spelling leaves its shells here
/// for the next attempt, their capacities standing
/// whole; a judged block takes the bytes and
/// placements whole and leaves the rest beside them.
#[derive(Clone, Debug, Default)]
pub struct WindowShells {
    pub bytes: Vec<u8>,
    pub data: Vec<(u64, u64)>,
    pub addrs: Vec<u32>,
    pub placed: Vec<(u64, u64, u32)>,
}

/// Why a stage's windows do not bind, in the refusal
/// contract's family with the values that decided it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refusal {
    pub reason: IneligibleReason,
    pub detail: String,
}

fn refuse(reason: IneligibleReason, detail: String) -> Refusal {
    Refusal { reason, detail }
}

/// Judge and pack one stage's windows. `Ok(None)` where
/// the program declares none, so no binding stands.
/// `extents` is this draw's per-window reach in bytes,
/// asked only where the set is per-draw; a per-draw set
/// without extents, or extents naming another count,
/// refuses rather than sizing the block on a guess.
pub fn judge_windows(
    stage: u32,
    spec: &[MemWindow],
    captured: &[(u32, Arc<[u8]>)],
    extents: Option<&[u32]>,
    limits: WindowLimits,
) -> Result<Option<WindowBlock>, Refusal> {
    judge_windows_into(
        stage,
        spec,
        captured,
        extents,
        limits,
        &mut WindowShells::default(),
        &mut PlanListPricing::default(),
    )
}

/// Judge and pack as [`judge_windows`] spells, into
/// the caller's standing shells whole: the block
/// bytes reserve their exact length once where the
/// standing capacity falls short and fill zero whole
/// beside it, so no stale byte stands in a header
/// lane or a padding span, the placements reserve
/// the captured count exact once, and a per-draw
/// set's addresses and placed spans gather in their
/// shells beside them, every allocation and standing
/// shell priced as it stands. A refusal leaves the
/// shells with the caller whole.
pub(crate) fn judge_windows_into(
    stage: u32,
    spec: &[MemWindow],
    captured: &[(u32, Arc<[u8]>)],
    extents: Option<&[u32]>,
    limits: WindowLimits,
    shells: &mut WindowShells,
    pricing: &mut PlanListPricing,
) -> Result<Option<WindowBlock>, Refusal> {
    if spec.is_empty() {
        return Ok(None);
    }
    if spec.len() != captured.len() {
        return Err(refuse(
            IneligibleReason::MemoryWindow,
            format!(
                "stage {stage} {} window(s) declared, {} captured",
                spec.len(),
                captured.len()
            ),
        ));
    }
    let storage = mem_window_storage(spec);
    if storage && (limits.per_stage_storage < 1 || limits.set_storage < 1) {
        return Err(refuse(
            IneligibleReason::ResourceLimit,
            format!(
                "stage {stage} storage window, device storage descriptors \
                 per-stage {} set {}",
                limits.per_stage_storage, limits.set_storage
            ),
        ));
    }
    let max_bytes = if storage {
        limits.max_storage_range
    } else {
        limits.max_uniform_range
    };
    let past_range = |bytes: u64| {
        refuse(
            IneligibleReason::MemoryWindow,
            format!(
                "stage {stage} {} window(s) declared {:?} bytes storage {storage} \
                 past {max_bytes}-byte binding range",
                spec.len(),
                spec.iter().map(|window| window.bytes).collect::<Vec<_>>()
            ),
        )
        .also(bytes)
    };
    if mem_window_per_draw(spec) {
        let Some(extents) = extents.filter(|extents| extents.len() == captured.len()) else {
            return Err(refuse(
                IneligibleReason::MemoryWindow,
                format!("stage {stage} per-draw windows carry no extents"),
            ));
        };
        // Windows meeting in guest memory share one copy
        // of their union: the spans the platform judgement
        // merges, each placed after the headers at a vec4
        // boundary, so a window's bytes sit at its own
        // offset inside its span.
        let mut addrs = std::mem::take(&mut shells.addrs);
        addrs.clear();
        let stood = addrs.capacity();
        pricing.reserve(&mut addrs, captured.len());
        pricing.stood(&addrs, stood);
        addrs.extend(captured.iter().map(|(addr, _)| *addr));
        let (spans, span_of) = vitars_platform::gpu::per_draw_window_spans(&addrs, extents);
        shells.addrs = addrs;
        let mut word = captured.len() as u64 * 4;
        let mut placed = std::mem::take(&mut shells.placed);
        placed.clear();
        let stood = placed.capacity();
        pricing.reserve(&mut placed, spans.len());
        pricing.stood(&placed, stood);
        for &(start, end) in &spans {
            let first = match u32::try_from(word) {
                Ok(first) => first,
                Err(_) => {
                    shells.placed = placed;
                    return Err(past_range(word * 4));
                }
            };
            placed.push((start, end, first));
            word += (end - start).div_ceil(16) * 4;
        }
        let len = word * 4;
        if len > max_bytes {
            shells.placed = placed;
            return Err(past_range(len));
        }
        let mut bytes = std::mem::take(&mut shells.bytes);
        let stood = bytes.capacity();
        pricing.reserve(&mut bytes, len as usize);
        pricing.stood(&bytes, stood);
        bytes.resize(len as usize, 0);
        bytes.fill(0);
        let mut placed_data = std::mem::take(&mut shells.data);
        placed_data.clear();
        let stood = placed_data.capacity();
        pricing.reserve(&mut placed_data, captured.len());
        pricing.stood(&placed_data, stood);
        for (at, ((base, data), &extent)) in captured.iter().zip(extents).enumerate() {
            let span = placed[span_of[at]];
            let first = span.2 + ((u64::from(*base) - span.0) / 4) as u32;
            let words = extent.div_ceil(4);
            let header = at * 16;
            bytes[header..header + 4].copy_from_slice(&base.to_le_bytes());
            bytes[header + 4..header + 8].copy_from_slice(&words.to_le_bytes());
            bytes[header + 8..header + 12].copy_from_slice(&first.to_le_bytes());
            let take = data.len().min(words as usize * 4);
            let into = first as usize * 4;
            bytes[into..into + take].copy_from_slice(&data[..take]);
            placed_data.push((u64::from(first) * 4, u64::from(words) * 4));
        }
        shells.placed = placed;
        return Ok(Some(WindowBlock {
            bytes,
            storage,
            data: placed_data,
        }));
    }
    let len = mem_window_bind_bytes(spec);
    if len > max_bytes {
        return Err(past_range(len));
    }
    let mut bytes = std::mem::take(&mut shells.bytes);
    let stood = bytes.capacity();
    pricing.reserve(&mut bytes, len as usize);
    pricing.stood(&bytes, stood);
    bytes.resize(len as usize, 0);
    bytes.fill(0);
    for (at, (base, _)) in captured.iter().enumerate() {
        bytes[at * 16..at * 16 + 4].copy_from_slice(&base.to_le_bytes());
    }
    let mut placed_data = std::mem::take(&mut shells.data);
    placed_data.clear();
    let stood = placed_data.capacity();
    pricing.reserve(&mut placed_data, captured.len());
    pricing.stood(&placed_data, stood);
    for ((_, data), place) in captured.iter().zip(mem_window_placements(spec)) {
        let into = place.first_word as usize * 4;
        let take = data.len().min(bytes.len().saturating_sub(into));
        bytes[into..into + take].copy_from_slice(&data[..take]);
        placed_data.push((u64::from(place.first_word) * 4, u64::from(place.words) * 4));
    }
    Ok(Some(WindowBlock {
        bytes,
        storage,
        data: placed_data,
    }))
}

impl Refusal {
    /// The byte count that refused, named in the detail
    /// where the caller spells it; the family stands.
    fn also(mut self, bytes: u64) -> Self {
        self.detail = format!("{} ({bytes} bytes)", self.detail);
        self
    }
}

/// One retained colour surface as the fill judgement
/// reads it: the guest range its tight rows occupy at
/// its own guest texel width - four bytes plain, eight
/// raw - the identity byte layout those shapes retain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FillSurface {
    pub addr: u32,
    pub width: u32,
    pub height: u32,
    pub stride_px: u32,
    pub guest_bpp: u32,
}

/// One copy filling part of a window from a retained
/// surface: the surface by its index in the list judged,
/// the texel rectangle read, and where its first row
/// lands relative to the window's own start, rows
/// stepping by the surface's guest pitch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FillCopy {
    pub surface: usize,
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub rows: u32,
    pub dst: u64,
    pub row_pitch_px: u32,
}

/// The copies filling the part of one window the retained
/// surfaces rendered, in the surfaces' record order, or a
/// refusal by name where no image copy spells those guest
/// bytes whole: a window off the texel grid, or one
/// splitting a texel of a surface it meets. Tight rows
/// alone copy; pitch padding and bytes past the last row
/// keep the captured bytes. An empty list is a window
/// meeting no surface, or only padding.
pub fn judge_window_fill(
    addr: u32,
    len: u64,
    surfaces: &[FillSurface],
) -> Result<Vec<FillCopy>, Refusal> {
    let mut copies = Vec::new();
    judge_window_fill_into(
        addr,
        len,
        surfaces,
        &mut copies,
        &mut PlanListPricing::default(),
    )?;
    Ok(copies)
}

/// Judge the fill as [`judge_window_fill`] spells,
/// into the caller's standing copy shell whole,
/// priced as it stands; a refusal leaves the shell
/// empty beside the caller.
pub(crate) fn judge_window_fill_into(
    addr: u32,
    len: u64,
    surfaces: &[FillSurface],
    copies: &mut Vec<FillCopy>,
    pricing: &mut PlanListPricing,
) -> Result<(), Refusal> {
    let (lo, hi) = (u64::from(addr), u64::from(addr).saturating_add(len));
    copies.clear();
    let stood = copies.capacity();
    for (at, surface) in surfaces.iter().enumerate() {
        let pitch_px = surface.stride_px.max(surface.width);
        let guest_bpp = u64::from(surface.guest_bpp.max(1));
        let pitch = u64::from(pitch_px) * guest_bpp;
        let tight = u64::from(surface.width) * guest_bpp;
        let base = u64::from(surface.addr);
        if pitch == 0
            || tight == 0
            || lo >= hi
            || hi <= base
            || lo >= base.saturating_add(pitch.saturating_mul(u64::from(surface.height)))
        {
            continue;
        }
        if !u64::from(addr).is_multiple_of(guest_bpp) {
            return Err(refuse(
                IneligibleReason::MemoryWindow,
                format!(
                    "window {addr:#x}+{len} sits off the texel grid of retained                      surface {:#x}",
                    surface.addr
                ),
            ));
        }
        // Rows whose tight span can meet the window,
        // bounded by the window itself; past the bound no
        // copy list is enumerated on a guess.
        let first = lo.saturating_sub(base).saturating_sub(tight) / pitch;
        let last = ((hi - base) / pitch).min(u64::from(surface.height).saturating_sub(1));
        if last.saturating_sub(first) > (1 << 20) {
            return Err(refuse(
                IneligibleReason::MemoryWindow,
                format!(
                    "window {addr:#x}+{len} meets retained surface {:#x} over                      more rows than one fill enumerates",
                    surface.addr
                ),
            ));
        }
        for row in first..=last {
            let row_start = base + row * pitch;
            let (start, end) = (lo.max(row_start), hi.min(row_start + tight));
            if start >= end {
                continue;
            }
            if (start - row_start) % guest_bpp != 0 || (end - start) % guest_bpp != 0 {
                return Err(refuse(
                    IneligibleReason::MemoryWindow,
                    format!(
                        "window {addr:#x}+{len} splits a texel of retained                          surface {:#x}",
                        surface.addr
                    ),
                ));
            }
            let copy = FillCopy {
                surface: at,
                x: ((start - row_start) / guest_bpp) as u32,
                y: row as u32,
                width: ((end - start) / guest_bpp) as u32,
                rows: 1,
                dst: start - lo,
                row_pitch_px: pitch_px,
            };
            // Whole rows at one pitch merge into one copy:
            // the destination row length is the guest
            // pitch, so consecutive identical rows are one
            // region.
            match copies.last_mut() {
                Some(held)
                    if held.surface == copy.surface
                        && held.x == copy.x
                        && held.width == copy.width
                        && held.y + held.rows == copy.y
                        && held.dst + u64::from(held.rows) * pitch == copy.dst =>
                {
                    held.rows += 1;
                }
                _ => pricing.push(copies, copy),
            }
        }
    }
    pricing.stood(copies, stood);
    Ok(())
}

/// Whether a captured window's guest range meets
/// `[addr, addr + bytes)`. An empty window or an empty
/// range meets nothing; arithmetic saturates so a range
/// at the top of the address space cannot wrap into one.
pub fn window_meets(window: &(u32, Arc<[u8]>), addr: u32, bytes: u64) -> bool {
    let lo = u64::from(window.0);
    let hi = lo.saturating_add(window.1.len() as u64);
    let start = u64::from(addr);
    let end = start.saturating_add(bytes);
    lo < hi && start < end && lo < end && start < hi
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(bytes: u32, per_draw: bool) -> MemWindow {
        MemWindow {
            buffer_index: 0,
            bytes,
            base_sa: 20,
            base_offset: 0,
            per_draw,
        }
    }

    fn limits() -> WindowLimits {
        WindowLimits {
            max_uniform_range: 65536,
            max_storage_range: 1 << 27,
            per_stage_storage: 4,
            set_storage: 4,
        }
    }

    fn captured(addr: u32, bytes: &[u8]) -> (u32, Arc<[u8]>) {
        (addr, bytes.to_vec().into())
    }

    #[test]
    fn no_declaration_binds_nothing_and_a_count_mismatch_refuses_by_name() {
        assert_eq!(
            judge_windows(0, &[], &[], None, limits()).expect("none"),
            None
        );
        let refusal = judge_windows(1, &[spec(64, false)], &[], None, limits())
            .expect_err("mismatch refuses");
        assert_eq!(refusal.reason, IneligibleReason::MemoryWindow);
        assert!(refusal.detail.contains("1 window(s) declared, 0 captured"));
    }

    #[test]
    fn a_fixed_block_packs_headers_then_bytes_at_their_placements() {
        let data: Vec<u8> = (0..64u8).collect();
        let block = judge_windows(
            0,
            &[spec(64, false)],
            &[captured(0x8000, &data)],
            None,
            limits(),
        )
        .expect("judges")
        .expect("binds");
        assert!(!block.storage);
        assert_eq!(block.bytes.len(), 80);
        assert_eq!(&block.bytes[0..4], &0x8000u32.to_le_bytes());
        assert_eq!(&block.bytes[16..80], &data[..]);
        assert_eq!(block.data, vec![(16, 64)]);
        // A capture longer than the declared window clips
        // at the block, never past it.
        let long = vec![7u8; 256];
        let block = judge_windows(
            0,
            &[spec(64, false)],
            &[captured(0x8000, &long)],
            None,
            limits(),
        )
        .expect("judges")
        .expect("binds");
        assert_eq!(block.bytes.len(), 80);
        assert!(block.bytes[16..].iter().all(|byte| *byte == 7));
    }

    #[test]
    fn a_block_past_its_range_and_a_storage_block_without_descriptors_refuse() {
        let tight = WindowLimits {
            max_uniform_range: 64,
            ..limits()
        };
        let refusal = judge_windows(
            0,
            &[spec(64, false)],
            &[captured(0x8000, &[0; 64])],
            None,
            tight,
        )
        .expect_err("past range refuses");
        assert_eq!(refusal.reason, IneligibleReason::MemoryWindow);
        // Per-draw is storage by declaration; no storage
        // descriptor in the set refuses as the resource
        // family, before any packing.
        let none = WindowLimits {
            set_storage: 0,
            ..limits()
        };
        let refusal = judge_windows(
            1,
            &[spec(64, true)],
            &[captured(0x9000, &[0; 64])],
            Some(&[64]),
            none,
        )
        .expect_err("no storage descriptor refuses");
        assert_eq!(refusal.reason, IneligibleReason::ResourceLimit);
    }

    #[test]
    fn a_per_draw_block_shares_one_union_and_names_extent_and_placement() {
        // Two windows meeting in guest memory: one span
        // holds the union, the second window's bytes at
        // its own offset inside it, headers naming base,
        // extent words and first word.
        let first: Vec<u8> = (0..64u8).collect();
        let second: Vec<u8> = (100..164u8).collect();
        let block = judge_windows(
            1,
            &[spec(64, true), spec(64, true)],
            &[captured(0x9000, &first), captured(0x9020, &second)],
            Some(&[64, 64]),
            limits(),
        )
        .expect("judges")
        .expect("binds");
        assert!(block.storage);
        let word = |at: usize| u32::from_le_bytes(block.bytes[at..at + 4].try_into().unwrap());
        assert_eq!(word(0), 0x9000);
        assert_eq!(word(4), 16);
        assert_eq!(word(16), 0x9020);
        assert_eq!(word(20), 16);
        let first_word = word(8) as usize;
        let second_word = word(24) as usize;
        assert_eq!(second_word, first_word + 8);
        assert_eq!(
            &block.bytes[first_word * 4..first_word * 4 + 32],
            &first[..32]
        );
        assert_eq!(
            &block.bytes[second_word * 4..second_word * 4 + 64],
            &second[..]
        );
        // No extents, no block: sizing on a guess refuses.
        let refusal = judge_windows(
            1,
            &[spec(64, true)],
            &[captured(0x9000, &first)],
            None,
            limits(),
        )
        .expect_err("per-draw without extents refuses");
        assert_eq!(refusal.reason, IneligibleReason::MemoryWindow);
    }

    #[test]
    fn a_window_meets_only_a_range_it_truly_crosses() {
        let window = captured(0x8000, &[0; 64]);
        assert!(window_meets(&window, 0x803f, 4));
        assert!(window_meets(&window, 0x7ff0, 0x20));
        assert!(!window_meets(&window, 0x8040, 4));
        assert!(!window_meets(&window, 0x7f00, 0x100));
        assert!(!window_meets(&window, 0x8000, 0));
        assert!(!window_meets(&captured(0x8000, &[]), 0x8000, 4));
    }
    #[test]
    fn a_fill_copies_tight_rows_in_record_order_and_keeps_padding() {
        // Two surfaces standing over one window: the
        // first whole, the second a 1x1 over its first
        // texel, so record order is what lets the latest
        // writer win there alone. A pitched surface fills
        // its tight rows and leaves the padding between
        // them to the captured bytes.
        let surfaces = [
            FillSurface {
                addr: 0x1000,
                width: 8,
                height: 8,
                stride_px: 8,
                guest_bpp: 4,
            },
            FillSurface {
                addr: 0x1000,
                width: 1,
                height: 1,
                stride_px: 1,
                guest_bpp: 4,
            },
            FillSurface {
                addr: 0x2000,
                width: 4,
                height: 2,
                stride_px: 8,
                guest_bpp: 4,
            },
        ];
        let copies = judge_window_fill(0x1000, 64, &surfaces).expect("fills");
        assert_eq!(
            copies,
            vec![
                FillCopy {
                    surface: 0,
                    x: 0,
                    y: 0,
                    width: 8,
                    rows: 2,
                    dst: 0,
                    row_pitch_px: 8
                },
                FillCopy {
                    surface: 1,
                    x: 0,
                    y: 0,
                    width: 1,
                    rows: 1,
                    dst: 0,
                    row_pitch_px: 1
                },
            ]
        );
        // A window starting in row 0's padding fills row
        // 1 behind it and nothing of its own first texel.
        let copies = judge_window_fill(0x2010, 64, &surfaces).expect("padding fills");
        assert_eq!(
            copies,
            vec![FillCopy {
                surface: 2,
                x: 0,
                y: 1,
                width: 4,
                rows: 1,
                dst: 16,
                row_pitch_px: 8,
            }]
        );
        // A window meeting nothing, and one meeting only
        // padding, fill nothing and refuse nothing.
        assert!(
            judge_window_fill(0x9000, 64, &surfaces)
                .expect("apart")
                .is_empty()
        );
        assert!(
            judge_window_fill(0x2010, 16, &surfaces)
                .expect("padding")
                .is_empty()
        );
    }

    #[test]
    fn a_fill_off_the_texel_grid_or_splitting_a_texel_refuses_by_name() {
        let surfaces = [FillSurface {
            addr: 0x1000,
            width: 8,
            height: 8,
            stride_px: 8,
            guest_bpp: 4,
        }];
        for (addr, len) in [(0x1002, 64), (0x0ff8, 10), (0x1000, 62)] {
            let refusal = judge_window_fill(addr, len, &surfaces).expect_err("refuses");
            assert_eq!(
                refusal.reason,
                IneligibleReason::MemoryWindow,
                "{addr:#x}+{len}"
            );
        }
        // Off the grid apart from every surface is the
        // captured bytes' own business, not a refusal.
        assert!(
            judge_window_fill(0x9002, 64, &surfaces)
                .expect("apart")
                .is_empty()
        );
    }
}
