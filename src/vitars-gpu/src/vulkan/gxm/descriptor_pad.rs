//! The pad judgement of descriptor set planning: a
//! sharing group's shared range at a draw's offset must
//! stay inside the arena buffer, so the group's tail pad
//! is its draws' worst overhang, and a group whose pad
//! passes the cap splits a set a draw while its
//! neighbours keep sharing.

use super::*;

/// Largest arena tail pad a shared range may ask for.
pub(super) const PAD_CAP: u64 = 1 << 20;

/// Judge every candidate group's pad against the cap,
/// marking the groups that fall back, and return the
/// scene's arena pad with the fallback group and draw
/// counts the timing line names.
pub(super) fn judge_group_pads(
    ordered_draws: &[([Binding; 5], usize)],
    draw_group: &[usize],
    candidates: &[SetGroup],
    candidate_state: &mut [Candidate],
    arena_len: u64,
) -> (u64, u32, u32) {
    // The pad judged a group: the shared range at a draw's
    // offset must stay in the buffer, so the group's tail
    // pad is its draws' worst overhang. Shape order aligns
    // a draw's bindings with the group's one for one.
    for ((bindings, count), &slot) in ordered_draws.iter().zip(draw_group) {
        if candidate_state[slot].fallback {
            continue;
        }
        let pad = bindings[..*count]
            .iter()
            .zip(&candidates[slot].bindings)
            .map(|(binding, held)| {
                binding
                    .offset
                    .saturating_add(held.range)
                    .saturating_sub(arena_len)
            })
            .max()
            .unwrap_or(0);
        let state = &mut candidate_state[slot];
        state.pad = state.pad.max(pad);
    }
    let mut arena_pad = 0u64;
    let mut fallback_groups = 0u32;
    let mut fallback_draws = 0u32;
    for state in candidate_state.iter_mut() {
        if state.pad > PAD_CAP {
            state.fallback = true;
        }
        if state.fallback {
            fallback_groups += 1;
            fallback_draws += state.draws;
        } else {
            arena_pad = arena_pad.max(state.pad);
        }
    }
    (arena_pad, fallback_groups, fallback_draws)
}
