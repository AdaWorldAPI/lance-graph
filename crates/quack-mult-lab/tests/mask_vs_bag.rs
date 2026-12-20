//! QUACK-01 §3/§4: the exact boundary between what a presence plane carries
//! and what it loses — exercised against the shipped `execute_sel` /
//! `lower_sel` admission (D-DR-SELECT-K-SV), not re-decided here.
//!
//! A mask is membership in row order. It answers support and weighted sums
//! over distinct positions. It does NOT carry repetition (bag), permutation
//! (order) or a foreign key. This test pins each side of that boundary with
//! the existing executor.

use lance_graph_mask_risc::{
    execute_into, execute_sel, reference_execute_sel, words_for, Foreign, LaneRef, Out, Planes,
    Scratch, SelFold,
};
use lance_graph_quack::{lower, Agg, Col, Filter, Mask, Query};

/// A value lane summed through a mask vs through a position BAG with
/// repeats: the bag answer is the multiplicity-aware one, the mask answer
/// is the set answer. Both are shipped paths; neither is wrong — they
/// answer different questions, which is exactly the point.
#[test]
fn a_repeated_position_is_a_second_read_a_mask_cannot_say() {
    let values: Vec<i32> = vec![10, 20, 30, 40];
    // Mask over {1, 3}: the set answer.
    let mask = [0b1010u64];
    let lanes = [LaneRef::I32(&values)];
    let masks: [&[u64]; 1] = [&mask];
    let planes = Planes {
        n_rows: 4,
        masks: &masks,
        lanes: &lanes,
    };
    let q = Query {
        filter: Filter::plane(Mask(0)),
        agg: Agg::SumI32(Col(0)),
    };
    let program = lower(&q).unwrap();
    let mut scratch = Scratch::for_program(&program, 4).unwrap();
    let masked = execute_into(&program, &planes, &Foreign::NONE, &mut scratch, Out::None).unwrap();

    // Position list [1, 3]: same as the mask. Position list [1, 3, 3]: bag.
    let as_set = [1u32, 3];
    let as_bag = [1u32, 3, 3];
    let set_sum = execute_sel(SelFold::SumI32 { lane: 0 }, &planes, &as_set).unwrap();
    let bag_sum = execute_sel(SelFold::SumI32 { lane: 0 }, &planes, &as_bag).unwrap();
    let bag_sum_oracle =
        reference_execute_sel(SelFold::SumI32 { lane: 0 }, &planes, &as_bag).unwrap();

    assert_eq!(
        set_sum, masked,
        "for a SET the two forms agree (D-DR-SELECT-K-SV-1)"
    );
    assert_ne!(
        bag_sum, masked,
        "the bag carries a multiplicity the mask lost"
    );
    assert_eq!(
        bag_sum, bag_sum_oracle,
        "executor and reference agree on bags"
    );
}

/// A permutation is order, not membership: COUNT and SUM cannot see it
/// (and are not supposed to), which is why only order-free folds are
/// admitted for position operands. This pins that admission boundary.
#[test]
fn order_is_not_membership() {
    let values: Vec<i32> = (0..8).map(|i| i * 3 - 5).collect();
    let lanes = [LaneRef::I32(&values)];
    let planes = Planes {
        n_rows: 8,
        masks: &[],
        lanes: &lanes,
    };
    let forward: Vec<u32> = (0..8).collect();
    let mut permuted = forward.clone();
    permuted.reverse();
    let fold = SelFold::SumI32 { lane: 0 };
    assert_eq!(
        execute_sel(fold, &planes, &forward).unwrap(),
        execute_sel(fold, &planes, &permuted).unwrap(),
        "SUM is order-blind: admitted"
    );
    // MIN/MAX/ARGMIN over positions would be order-relevant only for ties;
    // Top-K would be order-defined. Neither is admitted as a SelFold —
    // the refusal is the boundary, and it is structural: every SelFold
    // variant is order-free, enforced by an EXHAUSTIVE match — a new
    // variant fails compilation until it receives an explicit admission
    // decision here.
    let variants = [
        SelFold::SumI32 { lane: 0 },
        SelFold::CountGtI32 { lane: 0, t: 0 },
        SelFold::CountSet { plane: 0 },
    ];
    for f in &variants {
        match f {
            // The admitted, order-free folds: sum, threshold-count, set-count.
            SelFold::SumI32 { .. } | SelFold::CountGtI32 { .. } | SelFold::CountSet { .. } => {}
        }
    }
}

/// Embedded presence (brief §3): a presence bit INSIDE a record rides the
/// same strided pass as the field compare — one pass, no separate plane
/// load — and equals the plane form bit for bit.
#[test]
fn presence_in_record_matches_presence_plane() {
    use ndarray::simd::{
        eq_u32_strided_to_mask_under, presence_in_record, ternary_match_strided16_to_mask,
    };
    // 32-byte records: u32 field at +0, presence flag bit 3 of byte 12.
    let fields = [7u32, 7, 9, 7];
    let present = [true, false, true, true];
    let mut rows = vec![0u8; 4 * 32];
    for (i, (&f, &p)) in fields.iter().zip(&present).enumerate() {
        rows[i * 32..i * 32 + 4].copy_from_slice(&f.to_le_bytes());
        if p {
            rows[i * 32 + 12] |= 1 << 3;
        }
    }
    // Plane form: compare under the presence plane.
    let mut plane = [0u64; 1];
    for (i, &p) in present.iter().enumerate() {
        if p {
            plane[0] |= 1 << i;
        }
    }
    let mut via_plane = [0u64; 1];
    eq_u32_strided_to_mask_under(&rows, 0, 32, 4, 7, &plane, &mut via_plane);
    // In-record form: one strided pass tests field and flag together.
    let mut pattern = [0u8; 16];
    let mut care = [0u8; 16];
    pattern[..4].copy_from_slice(&7u32.to_le_bytes());
    care[..4].fill(0xFF);
    let (pattern, care) = presence_in_record(pattern, care, 12, 3);
    let mut via_record = [0u64; 1];
    ternary_match_strided16_to_mask(&rows, 0, 32, 4, &pattern, &care, &mut via_record);

    assert_eq!(
        via_plane, via_record,
        "PRESENCE STRIDE: two carriers, one selection"
    );
    // The selection is {0, 3}: row 1 is absent, row 2 fails the compare.
    assert_eq!(via_plane[0], 0b1001);
    // words_for sanity: one word covers 64 rows.
    assert_eq!(words_for(64), 1);
}
