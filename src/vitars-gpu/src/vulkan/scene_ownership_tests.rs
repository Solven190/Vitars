//! Oracle tests for the ownership and chain slice:
//! the deferral gate's precedence and cap edge, the
//! plan-time rest saturating, and conversion counting
//! deduping one spelling bound by many draws.

use std::time::Duration;

use ash::vk;

use super::scene_chain_pending::{DeferRefusal, defer_refusal};
use super::scene_conversion_count::count_conversions;
use super::scene_plan_surface::{ConvertBind, DirectBind, SampleBind};
use super::scene_renderer::plan_rest;
use super::scene_retained_targets::RETAINED_CAP;

#[test]
fn deferral_refuses_in_precedence_order_at_the_cap_edge() {
    // Not presentable, or no predicted final image,
    // refuses first even where a depth writeback is
    // also owed and the commit would pass the cap.
    assert_eq!(
        defer_refusal(false, true, true, RETAINED_CAP, 1),
        Some(DeferRefusal::NotPresentable)
    );
    assert_eq!(
        defer_refusal(true, false, true, RETAINED_CAP, 1),
        Some(DeferRefusal::NotPresentable)
    );
    // A depth writeback owed refuses next, ahead of
    // the cap.
    assert_eq!(
        defer_refusal(true, true, true, RETAINED_CAP, 1),
        Some(DeferRefusal::DepthWriteback)
    );
    // Exactly at the cap the chain may be held; one
    // byte past it the commit could evict the final
    // image being presented.
    assert_eq!(defer_refusal(true, true, false, RETAINED_CAP - 1, 1), None);
    assert_eq!(
        defer_refusal(true, true, false, RETAINED_CAP, 1),
        Some(DeferRefusal::CommitCap)
    );
    assert_eq!(defer_refusal(true, true, false, 0, 0), None);
}

#[test]
fn plan_rest_saturates_instead_of_going_negative() {
    let ms = Duration::from_millis;
    assert_eq!(plan_rest(ms(10), ms(3), ms(2), ms(1)), ms(4));
    // Clock granularity can make the families sum past
    // the whole; the rest is zero, never a wrap.
    assert_eq!(plan_rest(ms(5), ms(3), ms(2), ms(1)), Duration::ZERO);
    assert_eq!(plan_rest(Duration::ZERO, ms(1), ms(1), ms(1)), Duration::ZERO);
}

fn byte_bind(draw: usize, offset: u64) -> DirectBind {
    DirectBind {
        draw,
        vertex: false,
        unit: 0,
        bind: SampleBind::Convert(ConvertBind::Byte {
            copies: Vec::new(),
            row_bytes: 256,
            components: 0,
            offset,
            texel_bytes: 4,
            format: vk::Format::R8G8B8A8_UNORM,
            patch: Vec::new(),
            decode: None,
        }),
    }
}

#[test]
fn conversion_count_dedupes_one_spelling_bound_by_many_draws() {
    // The same byte spelling bound by three draws
    // converts once; a different offset is a second
    // conversion, and an earlier-surface answer is
    // none.
    let direct = vec![
        byte_bind(0, 0),
        byte_bind(1, 0),
        byte_bind(2, 0),
        byte_bind(3, 64),
        DirectBind {
            draw: 4,
            vertex: false,
            unit: 1,
            bind: SampleBind::Earlier,
        },
    ];
    let counted = count_conversions(&direct);
    assert_eq!(counted.conversions, 2);
    assert_eq!(counted.byte, 2);
    assert_eq!(counted.shader, 0);
    assert_eq!(counted.encode_parts, 0);
}
