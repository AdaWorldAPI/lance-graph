//! [`Pred::GtI32Lanes`], [`Pred::GeI32Lanes`], [`Pred::EqI32Lanes`]: two
//! `i32` lanes compared row by row. The truth is computed here from the values;
//! executor and oracle must both match it, at every tile width, with and
//! without a gate, whole and by row range.

use lance_graph_mask_risc::{
    execute_extent, execute_into, reference_execute_into, words_for, ExecError, Foreign, LaneKind,
    LaneRef, MaskOp, Operand, Out, Planes, Pred, Program, Scratch, Terminal, Value,
};

const S0: Operand = Operand::Scratch(0);
const P0: Operand = Operand::Plane(0);

fn next(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s >> 11
}

/// Two lanes with many ties and the extreme values, and a gate.
fn lanes(n: usize) -> (Vec<i32>, Vec<i32>, Vec<u64>) {
    let mut s = 0x9E37_79B9_7F4A_7C15 ^ n as u64;
    let mut v = || match next(&mut s) % 10 {
        0 => i32::MIN,
        1 => i32::MAX,
        k => k as i32 - 5,
    };
    let (a, b) = (0..n).map(|_| (v(), v())).unzip();
    let mut gate = vec![0u64; words_for(n)];
    for i in 0..n {
        gate[i / 64] |= u64::from(!next(&mut s).is_multiple_of(3)) << (i % 64);
    }
    (a, b, gate)
}

fn keep(pred: Pred, under: Option<Operand>) -> Program {
    Program::new(
        vec![MaskOp::Pred {
            pred,
            under,
            dst: 0,
        }],
        Terminal::Keep { mask: S0 },
    )
}

type Relation = (Pred, fn(i32, i32) -> bool);

/// Lane 0 against lane 1; `<` and `<=` are spelled with the lanes swapped.
const RELATIONS: [Relation; 5] = [
    (Pred::GtI32Lanes { a: 0, b: 1 }, |x, y| x > y),
    (Pred::GeI32Lanes { a: 0, b: 1 }, |x, y| x >= y),
    (Pred::EqI32Lanes { a: 0, b: 1 }, |x, y| x == y),
    (Pred::GtI32Lanes { a: 1, b: 0 }, |x, y| x < y),
    (Pred::GeI32Lanes { a: 1, b: 0 }, |x, y| x <= y),
];

/// FAILS IF: a relation, its gate, a tile width or a row range changes the
/// answer, or the oracle disagrees with the values.
#[test]
fn every_relation_matches_the_values() {
    for n in [0, 1, 63, 64, 65, 130, 1000, 65_536] {
        let (a, b, gate) = lanes(n);
        let (masks, lanes) = ([&gate[..]], [LaneRef::I32(&a), LaneRef::I32(&b)]);
        let planes = Planes {
            n_rows: n,
            masks: &masks,
            lanes: &lanes,
        };
        for (pred, holds) in RELATIONS {
            for under in [None, Some(P0)] {
                let mut want = vec![0u64; words_for(n)];
                for i in 0..n {
                    let open = under.is_none() || gate[i / 64] >> (i % 64) & 1 == 1;
                    want[i / 64] |= u64::from(open && holds(a[i], b[i])) << (i % 64);
                }
                let kept: u32 = want.iter().map(|w| w.count_ones()).sum();
                assert!(n < 1000 || (kept > 0 && (kept as usize) < n), "vacuous");
                let p = keep(pred, under);
                let mut got = vec![!0u64; words_for(n)];
                let out = Out::Mask(&mut got);
                reference_execute_into(&p, &planes, &Foreign::NONE, out).expect("oracle");
                assert_eq!(got, want, "oracle: {pred:?} {under:?} n={n}");
                for width in [1, 3, 8, words_for(n).max(1)] {
                    let mut scratch = Scratch::new(width.min(words_for(n)), 1);
                    let mut got = vec![!0u64; words_for(n)];
                    let out = Out::Mask(&mut got);
                    execute_into(&p, &planes, &Foreign::NONE, &mut scratch, out).expect("run");
                    assert_eq!(got, want, "{pred:?} {under:?} n={n} tile={width}");
                    // Two row ranges with an unaligned cut give the same plane.
                    let mut got = vec![0u64; words_for(n)];
                    for r in [0..n / 3, n / 3..n] {
                        let out = Out::Mask(&mut got);
                        execute_extent(&p, &planes, &Foreign::NONE, &mut scratch, out, r)
                            .expect("extent");
                    }
                    assert_eq!(got, want, "{pred:?} {under:?} n={n} by range");
                }
            }
        }
    }
}

/// FAILS IF: the documented recipe for `a != b` under a gate returns a row the
/// gate excludes, or plain `Not` stops doing so (then the warning is stale).
#[test]
fn not_equal_under_a_gate_needs_and_not() {
    let n = 1000;
    let (a, b, gate) = lanes(n);
    let (masks, lanes) = ([&gate[..]], [LaneRef::I32(&a), LaneRef::I32(&b)]);
    let planes = Planes {
        n_rows: n,
        masks: &masks,
        lanes: &lanes,
    };
    let run = |op| {
        let mut p = keep(Pred::EqI32Lanes { a: 0, b: 1 }, Some(P0));
        p.ops.push(op);
        let mut scratch = Scratch::for_program(&p, n).expect("scratch");
        let mut got = vec![0u64; words_for(n)];
        let out = Out::Mask(&mut got);
        execute_into(&p, &planes, &Foreign::NONE, &mut scratch, out).expect("run");
        got
    };
    let mut want = vec![0u64; words_for(n)];
    for i in 0..n {
        want[i / 64] |= u64::from(gate[i / 64] >> (i % 64) & 1 == 1 && a[i] != b[i]) << (i % 64);
    }
    let and_not = MaskOp::AndNot {
        a: P0,
        b: S0,
        dst: 0,
    };
    assert_eq!(run(and_not), want);
    assert_ne!(run(MaskOp::Not { a: S0, dst: 0 }), want);
}

/// FAILS IF: a changed row costs more than its own range to bring a derived
/// plane up to date, or the updated plane differs from a full evaluation.
#[test]
fn a_changed_row_updates_only_its_range() {
    let n = 4096;
    let (mut a, b, gate) = lanes(n);
    let p = keep(Pred::GtI32Lanes { a: 1, b: 0 }, Some(P0));
    let run = |a: &[i32], out: &mut [u64], rows: core::ops::Range<usize>| {
        let (masks, lanes) = ([&gate[..]], [LaneRef::I32(a), LaneRef::I32(&b)]);
        let planes = Planes {
            n_rows: n,
            masks: &masks,
            lanes: &lanes,
        };
        let mut scratch = Scratch::for_program(&p, n).expect("scratch");
        let out = Out::Mask(out);
        execute_extent(&p, &planes, &Foreign::NONE, &mut scratch, out, rows).expect("run");
    };
    let mut kept = vec![0u64; words_for(n)];
    run(&a, &mut kept, 0..n);
    let row = (0..n)
        .find(|&i| gate[i / 64] >> (i % 64) & 1 == 1 && a[i] >= b[i] && b[i] > i32::MIN)
        .expect("a row that does not hold yet");
    let before = kept.clone();
    a[row] = i32::MIN;
    let block = row / 256 * 256;
    run(&a, &mut kept, block..block + 256);
    let mut full = vec![0u64; words_for(n)];
    run(&a, &mut full, 0..n);
    assert_eq!(kept, full);
    assert_ne!(kept, before, "the change shows");
}

/// FAILS IF: a missing or mistyped lane, first or second, is not refused, or
/// executor and oracle refuse differently.
#[test]
fn both_lanes_are_checked() {
    let (a, u) = (vec![0i32; 64], vec![0u32; 64]);
    let lanes = [LaneRef::I32(&a), LaneRef::U32(&u)];
    let planes = Planes {
        n_rows: 64,
        masks: &[],
        lanes: &lanes,
    };
    let kind = ExecError::LaneKind {
        lane: 1,
        expected: LaneKind::I32,
        found: LaneKind::U32,
    };
    for (a, b, want) in [
        (0, 0, None),
        (0, 1, Some(kind)),
        (1, 0, Some(kind)),
        (0, 2, Some(ExecError::LaneOutOfRange(2))),
        (2, 0, Some(ExecError::LaneOutOfRange(2))),
    ] {
        for pred in [
            Pred::GtI32Lanes { a, b },
            Pred::GeI32Lanes { a, b },
            Pred::EqI32Lanes { a, b },
        ] {
            let mut p = keep(pred, None);
            p.terminal = Terminal::Count { mask: S0 };
            let mut scratch = Scratch::for_program(&p, 64).expect("scratch");
            let got = execute_into(&p, &planes, &Foreign::NONE, &mut scratch, Out::None);
            let oracle = reference_execute_into(&p, &planes, &Foreign::NONE, Out::None);
            assert_eq!(got, oracle, "{pred:?}");
            match want {
                Some(e) => assert_eq!(got, Err(e), "{pred:?}"),
                None => assert!(matches!(got, Ok(Value::Count(_))), "{pred:?}"),
            }
        }
    }
}

/// FAILS IF: the extra `and` of a gated lane pair is not in the histogram.
#[test]
fn a_gated_lane_pair_costs_one_more_pass() {
    let pred = Pred::GtI32Lanes { a: 0, b: 1 };
    let passes = |under| {
        let h = keep(pred, under).op_histogram();
        (h.predicates, h.mask_passes())
    };
    assert_eq!(passes(None), (1, 0));
    assert_eq!(passes(Some(P0)), (1, 1));
}
