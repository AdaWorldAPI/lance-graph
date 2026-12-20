//! QUACK-01 §4: absence, numerical zero, SQL NULL and the Codec9 reserved
//! state are four different things, and each already has exactly one
//! carrier. This test keeps them apart with executable evidence.
//!
//! | distinction | carrier | consequence |
//! |---|---|---|
//! | ABSENT | no presence bit in the live plane | invisible to every fold |
//! | PRESENT-ZERO | presence bit + value 0 | counted by COUNT(*), adds 0 to SUM |
//! | SQL NULL | validity plane beside the value, three-valued through `Filter::sql_where` | the row EXISTS; `x = 0` is UNKNOWN |
//! | Codec9 reserved | never occurs in a canonical lane; presence = `(P|M) != 0` | a domain sentinel, not IEEE NaN |

use lance_graph_mask_risc::{execute_into, words_for, Foreign, LaneRef, Out, Planes, Scratch};
use lance_graph_quack::{lower, Agg, Col, Filter, Mask, Query};

fn run(
    n: usize,
    masks: &[&[u64]],
    lanes: &[LaneRef<'_>],
    q: &Query,
) -> lance_graph_mask_risc::Value {
    let program = lower(q).unwrap();
    let planes = Planes {
        n_rows: n,
        masks,
        lanes,
    };
    let mut scratch = Scratch::for_program(&program, n).unwrap();
    execute_into(&program, &planes, &Foreign::NONE, &mut scratch, Out::None).unwrap()
}

/// A present zero is not an absence: COUNT(*) over the live plane counts
/// it, SUM adds nothing, and the two answers differ — over one lane, one
/// live plane, no NULL machinery at all.
#[test]
fn present_zero_is_not_absent() {
    // rows 0..4: values [0, 5, 0, 7]; row 3 is ABSENT (no live bit).
    let values = [0i32, 5, 0, 7];
    let live = [0b0111u64]; // rows 0,1,2 live; row 3 absent
    let n = 4;
    let lanes = [LaneRef::I32(&values)];
    let masks: [&[u64]; 1] = [&live];

    let count_star = run(
        n,
        &masks,
        &lanes,
        &Query {
            filter: Filter::plane(Mask(0)),
            agg: Agg::Count,
        },
    );
    let sum = run(
        n,
        &masks,
        &lanes,
        &Query {
            filter: Filter::plane(Mask(0)),
            agg: Agg::SumI32(Col(0)),
        },
    );
    assert_eq!(count_star, lance_graph_mask_risc::Value::Count(3));
    assert_eq!(sum, lance_graph_mask_risc::Value::SumI64(5));
    // Two present zeros were counted and added nothing; row 3 (value 7)
    // was absent and contributed to neither answer.
}

/// SQL NULL is not absence: the NULL row EXISTS (COUNT(*) sees it), it is
/// not zero (`x = 0` is UNKNOWN, so WHERE keeps neither it nor its
/// negation), and COUNT(x) skips it through the validity plane.
#[test]
fn sql_null_is_neither_absent_nor_zero() {
    // rows: 0 → 0, 1 → 5, 2 → NULL, 3 → 7. All four rows live.
    // The NULL row's payload is 0 ON PURPOSE: if `sql_where` ignored the
    // validity plane, row 2 would satisfy `x = 0` and the count below
    // would be 2, not 1 — broken NULL handling cannot pass unnoticed.
    let values = [0i32, 5, 0, 7]; // payload at 2 is NULL's zero decoy
    let live = [0b1111u64];
    let valid = [0b1011u64]; // row 2 is NULL
    let n = 4;
    let lanes = [LaneRef::I32(&values)];
    let masks: [&[u64]; 2] = [&live, &valid];

    // COUNT(*) over the live plane: 4 — NULL is a row.
    let count_star = run(
        n,
        &masks,
        &lanes,
        &Query {
            filter: Filter::plane(Mask(0)),
            agg: Agg::Count,
        },
    );
    assert_eq!(count_star, lance_graph_mask_risc::Value::Count(4));

    // WHERE x = 0 under SQL K3: keeps row 0 only. The NULL row is neither
    // TRUE nor FALSE, and its zero payload must not leak through.
    let q = Query {
        filter: Filter::cmp(Col(0), lance_graph_quack::Cmp::EqI32(0))
            .sql_where(&[(Col(0), Mask(1))]),
        agg: Agg::Count,
    };
    let kept = run(n, &masks, &lanes, &q);
    assert_eq!(
        kept,
        lance_graph_mask_risc::Value::Count(1),
        "K3: the present zero passes, the NULL row is UNKNOWN, 5 and 7 fail"
    );

    // WHERE NOT (x = 0) under K3: rows 1 and 3 pass, row 0 is FALSE, the
    // NULL row stays UNKNOWN — 2, not 3 and not 1.
    let qn = Query {
        filter: Filter::negate(Filter::cmp(Col(0), lance_graph_quack::Cmp::EqI32(0)))
            .sql_where(&[(Col(0), Mask(1))]),
        agg: Agg::Count,
    };
    let kept_not = run(n, &masks, &lanes, &qn);
    assert_eq!(
        kept_not,
        lance_graph_mask_risc::Value::Count(2),
        "K3 negation: 5 and 7 pass, the NULL row is still UNKNOWN"
    );

    // COUNT(x) skips NULL through the validity plane: 3, not 4.
    let count_x = run(
        n,
        &masks,
        &lanes,
        &Query {
            filter: Filter::and([Filter::plane(Mask(0)), Filter::plane(Mask(1))]),
            agg: Agg::Count,
        },
    );
    assert_eq!(
        count_x,
        lance_graph_mask_risc::Value::Count(3),
        "COUNT(x) counts valid rows only"
    );

    // SUM(x) skips NULL: 0 + 5 + 7 = 12 (the NULL decoy adds nothing).
    let sum_x = run(
        n,
        &masks,
        &lanes,
        &Query {
            filter: Filter::and([Filter::plane(Mask(0)), Filter::plane(Mask(1))]),
            agg: Agg::SumI32(Col(0)),
        },
    );
    assert_eq!(
        sum_x,
        lance_graph_mask_risc::Value::SumI64(12),
        "SUM(x) over valid rows — the DuckDB q5 fixture's third number"
    );
}

/// Codec9 9-bit sign-magnitude lanes: presence is DERIVABLE from the
/// encoding — `(P | M) != 0` — and a present zero `(P=1, M=0)` is
/// distinguishable from absence `(P=0, M=0)` with no separate plane.
/// The reserved 512th state is a domain sentinel that never occurs in a
/// canonical lane; nothing here gives it IEEE NaN semantics.
#[test]
fn codec9_presence_is_derivable_and_zero_is_not_absence() {
    // Four lanes: negative value, absent, present zero, positive value.
    // Codec9: P=0 with M≠0 is a present NEGATIVE; zero is P=1, M=0;
    // absence is P=0 ∧ M=0.
    let mags: [u8; 4] = [3, 0, 0, 2];
    let polarity = [0b1100u64]; // lanes 2 (zero) and 3 (positive) are P=1
                                // Derived presence: (P | M) != 0 per lane.
    let mut derived = [0u64; 1];
    for (i, &m) in mags.iter().enumerate() {
        let p = (polarity[0] >> i) & 1;
        if p | u64::from(m != 0) != 0 {
            derived[0] |= 1 << i;
        }
    }
    assert_eq!(
        derived[0] & 0b1111,
        0b1101,
        "absent = P=0 ∧ M=0, only lane 1"
    );
    // Present zero (lane 2: P=1, M=0) is present; absent (lane 1) is not.
    // Both have M=0: magnitude alone cannot tell them apart, polarity
    // alone cannot either (a negative value has P=0) — presence needs both.
    let m_nonzero: u64 = mags
        .iter()
        .enumerate()
        .fold(0, |w, (i, &m)| w | if m != 0 { 1 << i } else { 0 });
    assert_ne!(m_nonzero, derived[0], "M≠0 alone drops the present zero");
    assert_ne!(polarity[0], derived[0], "P alone drops negative values");

    // And the derived plane feeds the executor's gate unchanged: an
    // equality over magnitudes under the derived presence answers over
    // exactly the present lanes.
    let n = 4;
    let values: Vec<i32> = mags
        .iter()
        .enumerate()
        .map(|(i, &m)| {
            let present = (polarity[0] >> i) & 1 == 1 || m != 0;
            let negative = present && (polarity[0] >> i) & 1 == 0;
            if negative {
                -(m as i32)
            } else {
                m as i32
            }
        })
        .collect();
    let lanes = [LaneRef::I32(&values)];
    let masks: [&[u64]; 1] = [&derived];
    let kept = run(
        n,
        &masks,
        &lanes,
        &Query {
            filter: Filter::and([
                Filter::plane(Mask(0)),
                Filter::cmp(Col(0), lance_graph_quack::Cmp::EqI32(0)),
            ]),
            agg: Agg::Count,
        },
    );
    assert_eq!(
        kept,
        lance_graph_mask_risc::Value::Count(1),
        "the present zero passes, absence stays invisible, words_for(4)=1 word"
    );
    assert_eq!(words_for(n), 1);
}
