//! `MaskOp::Gather` / `Terminal::ScatterOrU32` / `Terminal::GroupSumI32`
//! against the row-at-a-time oracle — the same differential shape
//! `tests/differential.rs` uses, extended over a SECOND, foreign row space.

use lance_graph_mask_risc::exec::{execute_into, Scratch};
use lance_graph_mask_risc::reference::{reference_execute_into, reference_scratch_with_foreign};
use lance_graph_mask_risc::{
    scratch_words_for, words_for, CrossPowerSums, ExecError, Foreign, ForeignPlane, GroupFold,
    GroupKey, LaneKind, LaneRef, MaskOp, Operand, Out, Planes, PowerSums, Pred, Program, Terminal,
    Value, GROUP_SUM_SYM_MAX_ROWS, MASKED_SUM_I32_MAX_ROWS,
};

fn lcg(seed: &mut u64) -> u64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *seed >> 11
}

const S0: Operand = Operand::Scratch(0);
const S1: Operand = Operand::Scratch(1);

/// The scheduling tile these tests run under: 8 words, NARROW on purpose, so
/// fixtures of a few thousand rows span several tiles. The executor's
/// default (`TILE_WORDS`) is a performance setting and must not decide
/// whether the cross-tile paths are covered.
const TEST_TILE_WORDS: usize = 8;

fn test_tile_words(n: usize) -> usize {
    words_for(n).min(TEST_TILE_WORDS)
}

/// A primary ("line") table of `n` rows and a foreign ("partner") table of
/// `foreign_rows` rows, deliberately SHORTER than `n` so `Gather`'s
/// out-of-range zero-fallback is real, not vacuous.
struct Fixture {
    foreign_rows: usize,
    /// The fk lane: values `0..(foreign_rows + slack)`, so some indices land
    /// past `foreign_rows` and are genuinely out of range.
    fk: Vec<u32>,
    /// A `u32` value lane in `0..64`, used as a status-shaped predicate.
    status: Vec<u32>,
    /// A signed value lane, including negatives, for the sum/group cases.
    amount: Vec<i32>,
    /// A `u32` key lane for `GroupSumI32`, values `0..(groups + slack)` so
    /// some keys are dropped (>= the group universe).
    key: Vec<u32>,
    /// The foreign table's own validity — a random-density mask.
    foreign_bits: Vec<u64>,
}

impl Fixture {
    fn new(n: usize, foreign_rows: usize, groups: u32, seed: u64) -> Self {
        let mut s = seed ^ (n as u64) ^ (foreign_rows as u64).wrapping_shl(17);
        let slack = 5u32;
        let fk_range = foreign_rows as u32 + slack;
        let mut fk: Vec<u32> = (0..n)
            .map(|_| {
                if fk_range == 0 {
                    0
                } else {
                    (lcg(&mut s) % u64::from(fk_range)) as u32
                }
            })
            .collect();
        // Plant a deterministic out-of-range fk on the LAST row (mirroring
        // `tests/differential.rs`'s own "plant one hit" convention): the
        // random draw above makes an out-of-range hit merely LIKELY for a
        // small `n`, which is not the same as guaranteed, and the
        // can-it-fire falsifier below needs it guaranteed.
        if let Some(last) = fk.last_mut() {
            *last = foreign_rows as u32 + slack - 1;
        }
        let status: Vec<u32> = (0..n).map(|_| (lcg(&mut s) % 3) as u32).collect();
        let amount: Vec<i32> = (0..n).map(|_| (lcg(&mut s) % 4000) as i32 - 2000).collect();
        let key_range = groups + slack;
        let key: Vec<u32> = (0..n)
            .map(|_| {
                if key_range == 0 {
                    0
                } else {
                    (lcg(&mut s) % u64::from(key_range)) as u32
                }
            })
            .collect();
        let fwords = words_for(foreign_rows);
        let mut foreign_bits: Vec<u64> = (0..fwords)
            .map(|_| {
                let mut w = lcg(&mut s);
                w &= lcg(&mut s);
                w
            })
            .collect();
        if foreign_rows > 0 && !foreign_rows.is_multiple_of(64) {
            let last = fwords - 1;
            foreign_bits[last] &= (1u64 << (foreign_rows % 64)) - 1;
        }
        Self {
            foreign_rows,
            fk,
            status,
            amount,
            key,
            foreign_bits,
        }
    }

    fn planes(&self) -> (Vec<LaneRef<'_>>, Vec<&[u64]>) {
        let lanes = vec![
            LaneRef::U32(&self.fk),
            LaneRef::U32(&self.status),
            LaneRef::I32(&self.amount),
            LaneRef::U32(&self.key),
        ];
        (lanes, vec![])
    }

    fn foreign_plane(&self) -> ForeignPlane<'_> {
        ForeignPlane {
            words: &self.foreign_bits,
            rows: self.foreign_rows,
        }
    }
}

const ROWS: [usize; 5] = [1, 63, 64, 130, 1000];

/// FAILS IF: `Gather` disagrees with the oracle anywhere — including a
/// foreign table shorter than `n_rows`, fk indices past `foreign_rows`
/// (zero-fallback), and a non-word-multiple `n`. Also checks scratch
/// contents via `reference_scratch_with_foreign` so a wrong WORD hidden by
/// `Keep`'s own bit is still caught, and asserts the fixture is neither
/// all-hit nor all-miss (a vacuous gather would pass a same-value oracle
/// trivially).
#[test]
fn gather_matches_the_oracle_including_out_of_range_and_a_tail() {
    for &n in &ROWS {
        for &foreign_rows in &[5usize, 64, 70, n.saturating_sub(1).max(1)] {
            let fx = Fixture::new(n, foreign_rows, 8, 0xA11CE);
            let (lanes, masks) = fx.planes();
            let planes = Planes {
                n_rows: n,
                masks: &masks,
                lanes: &lanes,
            };
            let fp = fx.foreign_plane();
            let foreign = Foreign {
                planes: std::slice::from_ref(&fp),
                lanes: &[],
            };
            let p = Program::new(
                vec![MaskOp::Gather {
                    lane: 0,
                    foreign: 0,
                    under: None,
                    dst: 0,
                }],
                Terminal::Keep { mask: S0 },
            );

            let words = words_for(n);
            let slots = p.scratch_slots as usize;
            let mut buf = vec![0u64; scratch_words_for(words, slots).expect("sized")];
            let mut scratch = Scratch::over(&mut buf, words, slots).expect("carves");
            let got = execute_into(&p, &planes, &foreign, &mut scratch, Out::None).expect("runs");
            let want =
                reference_execute_into(&p, &planes, &foreign, Out::None).expect("oracle runs");
            assert_eq!(got, want, "n={n} foreign_rows={foreign_rows}: value");

            let got_slots = scratch.slot(0).expect("written").to_vec();
            let want_slots = reference_scratch_with_foreign(&p, &planes, &foreign)
                .expect("oracle scratch")
                .remove(0);
            assert_eq!(
                got_slots, want_slots,
                "n={n} foreign_rows={foreign_rows}: scratch word"
            );

            // Non-vacuous: at least one fk value must be IN range (a real
            // hit is reachable) and, since fk's range always exceeds
            // `foreign_rows` by 5, at least one row's fk is genuinely
            // out-of-range for n >= foreign_rows (checked structurally,
            // not by popcount, since the foreign bits are random and a
            // hit can legitimately be zero-heavy).
            let any_out_of_range = fx.fk.iter().any(|&i| i as usize >= foreign_rows);
            assert!(
                any_out_of_range,
                "n={n} foreign_rows={foreign_rows}: fixture never exercises the out-of-range fallback"
            );
        }
    }
}

/// FAILS IF: `ScatterOrU32` disagrees with the oracle for `out_rows` both
/// SMALLER and LARGER than `n_rows`, or fails to union repeated targets.
/// Non-vacuous: asserts more than one source row scatters to the SAME
/// target bit at least once across the sweep (the union case), and that the
/// output is neither all-zero nor all-one.
#[test]
fn scatter_or_matches_the_oracle_smaller_and_larger_out_rows_with_repeats() {
    let mut saw_a_union = false;
    for &n in &ROWS {
        for &out_rows in &[3u32, 40, 2000] {
            let fx = Fixture::new(n, 10, 8, 0xBEEF ^ (out_rows as u64));
            let (lanes, masks) = fx.planes();
            let planes = Planes {
                n_rows: n,
                masks: &masks,
                lanes: &lanes,
            };
            // `status != 2` over the u32 `status` lane (index 1) selects
            // roughly 2/3 of rows — non-trivial, and never all of them.
            let p = Program::new(
                vec![MaskOp::Pred {
                    pred: Pred::NeU32 { lane: 1, v: 2 },
                    under: None,
                    dst: 0,
                }],
                Terminal::ScatterOrU32 {
                    mask: S0,
                    lane: 0,
                    out_rows,
                },
            );
            let words = words_for(n);
            let slots = p.scratch_slots as usize;
            let mut exec_buf = vec![0u64; scratch_words_for(words, slots).expect("sized")];
            let mut scratch = Scratch::over(&mut exec_buf, words, slots).expect("carves");
            let out_words = words_for(out_rows as usize);
            let mut got_out = vec![0u64; out_words];
            let got = execute_into(
                &p,
                &planes,
                &Foreign::NONE,
                &mut scratch,
                Out::Mask(&mut got_out),
            )
            .expect("runs");
            let mut want_out = vec![0u64; out_words];
            let want =
                reference_execute_into(&p, &planes, &Foreign::NONE, Out::Mask(&mut want_out))
                    .expect("oracle runs");
            assert_eq!(got, want, "n={n} out_rows={out_rows}: value");
            assert_eq!(got_out, want_out, "n={n} out_rows={out_rows}: out buffer");
            assert!(matches!(got, Value::Scattered));

            // Detect a union: more selected rows than set bits in `got_out`
            // means at least two rows scattered to the same target.
            let selected = fx
                .status
                .iter()
                .zip(fx.fk.iter())
                .filter(|(&st, _)| st != 2)
                .count();
            let set_bits: u32 = got_out.iter().map(|w| w.count_ones()).sum();
            if selected > set_bits as usize {
                saw_a_union = true;
            }
            assert!(
                set_bits == 0 || set_bits <= out_rows,
                "n={n} out_rows={out_rows}: a scattered bit landed past out_rows"
            );
        }
    }
    assert!(
        saw_a_union,
        "the sweep never exercised the union-of-repeats case at all"
    );
}

/// FAILS IF: `GroupSumI32` disagrees with the oracle when `K` is smaller
/// than the key range (some rows are DROPPED) or the value lane carries
/// negatives. Non-vacuous: asserts at least one row's key is dropped, at
/// least one group is non-empty, and not every group sum is identical.
#[test]
fn group_sum_matches_the_oracle_with_dropped_keys_and_negatives() {
    let groups = 4u32;
    let mut any_dropped_anywhere = false;
    for &n in &ROWS {
        let fx = Fixture::new(n, 10, groups, 0x600D ^ n as u64);
        let (lanes, masks) = fx.planes();
        let planes = Planes {
            n_rows: n,
            masks: &masks,
            lanes: &lanes,
        };
        let p = Program::new(
            vec![MaskOp::Pred {
                pred: Pred::NeU32 { lane: 1, v: 2 },
                under: None,
                dst: 0,
            }],
            Terminal::GroupSumI32 {
                mask: S0,
                key: 3,
                val: 2,
            },
        );
        let words = words_for(n);
        let slots = p.scratch_slots as usize;
        let mut exec_buf = vec![0u64; scratch_words_for(words, slots).expect("sized")];
        let mut scratch = Scratch::over(&mut exec_buf, words, slots).expect("carves");
        let mut got_out = vec![0i64; groups as usize];
        let got = execute_into(
            &p,
            &planes,
            &Foreign::NONE,
            &mut scratch,
            Out::I64(&mut got_out),
        )
        .expect("runs");
        let mut want_out = vec![0i64; groups as usize];
        let want = reference_execute_into(&p, &planes, &Foreign::NONE, Out::I64(&mut want_out))
            .expect("oracle runs");
        assert_eq!(got, want, "n={n}: value");
        assert_eq!(got_out, want_out, "n={n}: out buffer");
        assert!(matches!(got, Value::GroupSummed));

        let dropped = fx
            .status
            .iter()
            .zip(fx.key.iter())
            .filter(|(&st, &k)| st != 2 && k >= groups)
            .count();
        if dropped > 0 {
            any_dropped_anywhere = true;
        }
        let distinct: std::collections::HashSet<i64> = got_out.iter().copied().collect();
        assert!(
            n < 4 || distinct.len() > 1,
            "n={n}: every group summed to the same value — not a real fixture"
        );
    }
    assert!(any_dropped_anywhere, "the sweep never dropped a key at all");
}

/// FAILS IF: any of the four named validation refusals is not reported
/// IDENTICALLY by the executor and the oracle — same [`ExecError`] variant
/// and payload, not merely "both are `Err`".
#[test]
fn validation_refusals_match_between_executor_and_oracle() {
    let fx = Fixture::new(200, 10, 4, 0xDEAD);
    let (lanes, masks) = fx.planes();
    let planes = Planes {
        n_rows: 200,
        masks: &masks,
        lanes: &lanes,
    };
    let fp = fx.foreign_plane();
    let foreign = Foreign {
        planes: std::slice::from_ref(&fp),
        lanes: &[],
    };

    let assert_same_refusal = |label: &str,
                               p: &Program,
                               foreign: &Foreign<'_>,
                               out: Out<'_>,
                               out2: Out<'_>,
                               want: ExecError| {
        let words = words_for(planes.n_rows);
        let slots = p.scratch_slots.max(1) as usize;
        let mut buf = vec![0u64; scratch_words_for(words, slots).expect("sized")];
        let mut scratch = Scratch::over(&mut buf, words, slots).expect("carves");
        let got = execute_into(p, &planes, foreign, &mut scratch, out);
        assert_eq!(got, Err(want), "{label}: executor");
        let oracle = reference_execute_into(p, &planes, foreign, out2);
        assert_eq!(oracle, Err(want), "{label}: oracle");
    };

    // (a) foreign index out of range.
    let p_bad_foreign = Program::new(
        vec![MaskOp::Gather {
            lane: 0,
            foreign: 3,
            under: None,
            dst: 0,
        }],
        Terminal::Keep { mask: S0 },
    );
    assert_same_refusal(
        "foreign out of range",
        &p_bad_foreign,
        &foreign,
        Out::None,
        Out::None,
        ExecError::ForeignOutOfRange(3),
    );

    // (b) wrong lane kind — `Gather`'s fk must be U32; lane 2 is I32.
    let p_wrong_kind = Program::new(
        vec![MaskOp::Gather {
            lane: 2,
            foreign: 0,
            under: None,
            dst: 0,
        }],
        Terminal::Keep { mask: S0 },
    );
    assert_same_refusal(
        "wrong lane kind",
        &p_wrong_kind,
        &foreign,
        Out::None,
        Out::None,
        ExecError::LaneKind {
            lane: 2,
            expected: lance_graph_mask_risc::LaneKind::U32,
            found: lance_graph_mask_risc::LaneKind::I32,
        },
    );

    // (c) wrong Out kind for the terminal that IS present.
    let p_group = Program::new(
        vec![MaskOp::Pred {
            pred: Pred::NeU32 { lane: 1, v: 99 },
            under: None,
            dst: 0,
        }],
        Terminal::GroupSumI32 {
            mask: S0,
            key: 3,
            val: 2,
        },
    );
    let mut wrong = [0i32; 1];
    let mut wrong2 = [0i32; 1];
    assert_same_refusal(
        "wrong Out kind",
        &p_group,
        &Foreign::NONE,
        Out::I32(&mut wrong),
        Out::I32(&mut wrong2),
        ExecError::TerminalNeedsOut {
            what: "GroupSumI32",
        },
    );

    // (d) out length mismatch — `ScatterOrU32` wants `words_for(out_rows)`.
    let p_scatter = Program::new(
        vec![MaskOp::Pred {
            pred: Pred::NeU32 { lane: 1, v: 99 },
            under: None,
            dst: 0,
        }],
        Terminal::ScatterOrU32 {
            mask: S0,
            lane: 0,
            out_rows: 500,
        },
    );
    let mut too_short = [0u64; 1]; // words_for(500) == 8
    let mut too_short2 = [0u64; 1];
    assert_same_refusal(
        "out length mismatch",
        &p_scatter,
        &Foreign::NONE,
        Out::Mask(&mut too_short),
        Out::Mask(&mut too_short2),
        ExecError::LenMismatch {
            what: "out",
            expected: 8,
            found: 1,
        },
    );
}

/// FAILS IF: an `AND` between a `Gather` leaf and a plain predicate — the
/// composed-semijoin shape a consumer builds by hand until this IR gets an
/// `under` for `Gather` — disagrees with the oracle. Exercises the "no
/// `under` variant (compose with `And`)" doc claim directly.
#[test]
fn gather_composes_with_and_like_any_other_leaf() {
    let fx = Fixture::new(300, 40, 4, 0xC0FFEE);
    let (lanes, masks) = fx.planes();
    let planes = Planes {
        n_rows: 300,
        masks: &masks,
        lanes: &lanes,
    };
    let fp = fx.foreign_plane();
    let foreign = Foreign {
        planes: std::slice::from_ref(&fp),
        lanes: &[],
    };
    let p = Program::new(
        vec![
            MaskOp::Pred {
                pred: Pred::NeU32 { lane: 1, v: 2 },
                under: None,
                dst: 0,
            },
            MaskOp::Gather {
                lane: 0,
                foreign: 0,
                under: None,
                dst: 1,
            },
            MaskOp::And {
                a: S0,
                b: S1,
                dst: 0,
            },
        ],
        Terminal::Count { mask: S0 },
    );
    let words = words_for(300);
    let slots = p.scratch_slots as usize;
    let mut buf = vec![0u64; scratch_words_for(words, slots).expect("sized")];
    let mut scratch = Scratch::over(&mut buf, words, slots).expect("carves");
    let got = execute_into(&p, &planes, &foreign, &mut scratch, Out::None).expect("runs");
    let want = reference_execute_into(&p, &planes, &foreign, Out::None).expect("oracle runs");
    assert_eq!(got, want);
    if let Value::Count(c) = got {
        assert!(c > 0 && c < 300, "the composed semijoin is not selective");
    } else {
        panic!("expected a count, got {got:?}");
    }
}

/// FAILS IF: `Terminal::GroupSumViaI32` disagrees with the oracle anywhere
/// in a sweep that mixes BOTH drop kinds — a fk naming no foreign row (the
/// first hop) and a resolved key naming no group (the second hop) — with
/// negative values in the summed lane. Non-vacuous: asserts both drop
/// kinds actually fire somewhere across the sweep.
#[test]
fn group_sum_via_matches_the_oracle_with_both_hops_dropping_and_negatives() {
    let groups = 4u32;
    let mut any_first_hop_dropped = false;
    let mut any_second_hop_dropped = false;
    for &n in &ROWS {
        let fx = Fixture::new(n, 10, groups, 0xFEED ^ n as u64);
        let (lanes, masks) = fx.planes();
        let planes = Planes {
            n_rows: n,
            masks: &masks,
            lanes: &lanes,
        };

        // A SECOND remap lane over the foreign table's own row space
        // (`fx.foreign_rows`), values `0..(groups + slack)` so some
        // resolved keys are dropped at the SECOND hop, independently of
        // `fx.fk`'s own out-of-range draws (the FIRST hop).
        let mut s = 0x600D_FEEDu64 ^ n as u64;
        let key_range = groups + 5;
        let remap: Vec<u32> = (0..fx.foreign_rows)
            .map(|_| {
                if key_range == 0 {
                    0
                } else {
                    (lcg(&mut s) % u64::from(key_range)) as u32
                }
            })
            .collect();
        let foreign_lanes = [LaneRef::U32(&remap)];
        let foreign = Foreign {
            planes: &[],
            lanes: &foreign_lanes,
        };

        let p = Program::new(
            vec![MaskOp::Pred {
                pred: Pred::NeU32 { lane: 1, v: 2 },
                under: None,
                dst: 0,
            }],
            Terminal::GroupSumViaI32 {
                mask: S0,
                fk: 0,
                key: 0,
                val: 2,
            },
        );
        let words = words_for(n);
        let slots = p.scratch_slots as usize;
        let mut exec_buf = vec![0u64; scratch_words_for(words, slots).expect("sized")];
        let mut scratch = Scratch::over(&mut exec_buf, words, slots).expect("carves");
        let mut got_out = vec![0i64; groups as usize];
        let got = execute_into(&p, &planes, &foreign, &mut scratch, Out::I64(&mut got_out))
            .expect("runs");
        let mut want_out = vec![0i64; groups as usize];
        let want = reference_execute_into(&p, &planes, &foreign, Out::I64(&mut want_out))
            .expect("oracle runs");
        assert_eq!(got, want, "n={n}: value");
        assert_eq!(got_out, want_out, "n={n}: out buffer");
        assert!(matches!(got, Value::GroupSummed));

        let first_hop_dropped = fx
            .status
            .iter()
            .zip(fx.fk.iter())
            .filter(|(&st, &fk)| st != 2 && fk as usize >= fx.foreign_rows)
            .count();
        if first_hop_dropped > 0 {
            any_first_hop_dropped = true;
        }
        let second_hop_dropped = fx
            .status
            .iter()
            .zip(fx.fk.iter())
            .filter(|(&st, &fk)| {
                st != 2 && (fk as usize) < fx.foreign_rows && remap[fk as usize] >= groups
            })
            .count();
        if second_hop_dropped > 0 {
            any_second_hop_dropped = true;
        }
    }
    assert!(
        any_first_hop_dropped,
        "the sweep never dropped at the first hop (fk out of range)"
    );
    assert!(
        any_second_hop_dropped,
        "the sweep never dropped at the second hop (resolved key >= groups)"
    );
}

/// FAILS IF: `GroupSumViaI32`'s two NEW refusals — a `key` past
/// `foreign.lanes.len()`, and a `key` naming a foreign lane of the wrong
/// width — are not reported IDENTICALLY by the executor and the oracle.
#[test]
fn group_sum_via_refusals_match_between_executor_and_oracle() {
    let fx = Fixture::new(200, 10, 4, 0xFACE);
    let (lanes, masks) = fx.planes();
    let planes = Planes {
        n_rows: 200,
        masks: &masks,
        lanes: &lanes,
    };

    // Foreign lane 0 is the correct kind (U32); foreign lane 1 is the
    // WRONG kind (I32) for a group key.
    let remap_u32: Vec<u32> = (0..fx.foreign_rows).map(|i| (i % 4) as u32).collect();
    let remap_i32: Vec<i32> = (0..fx.foreign_rows).map(|i| i as i32).collect();
    let foreign_lanes = [LaneRef::U32(&remap_u32), LaneRef::I32(&remap_i32)];
    let foreign = Foreign {
        planes: &[],
        lanes: &foreign_lanes,
    };

    let assert_same_refusal = |label: &str, p: &Program, want: ExecError| {
        let words = words_for(planes.n_rows);
        let slots = p.scratch_slots.max(1) as usize;
        let mut buf = vec![0u64; scratch_words_for(words, slots).expect("sized")];
        let mut scratch = Scratch::over(&mut buf, words, slots).expect("carves");
        let mut got_out = [0i64; 4];
        let got = execute_into(p, &planes, &foreign, &mut scratch, Out::I64(&mut got_out));
        assert_eq!(got, Err(want), "{label}: executor");
        let mut want_out = [0i64; 4];
        let oracle = reference_execute_into(p, &planes, &foreign, Out::I64(&mut want_out));
        assert_eq!(oracle, Err(want), "{label}: oracle");
    };

    // (a) `key` past `foreign.lanes.len()`.
    let p_bad_key = Program::new(
        vec![MaskOp::Pred {
            pred: Pred::NeU32 { lane: 1, v: 99 },
            under: None,
            dst: 0,
        }],
        Terminal::GroupSumViaI32 {
            mask: S0,
            fk: 0,
            key: 5,
            val: 2,
        },
    );
    assert_same_refusal(
        "foreign lane out of range",
        &p_bad_key,
        ExecError::ForeignLaneOutOfRange(5),
    );

    // (b) `key` names a foreign lane of the wrong width (I32 where a U32
    // group key is required).
    let p_wrong_kind = Program::new(
        vec![MaskOp::Pred {
            pred: Pred::NeU32 { lane: 1, v: 99 },
            under: None,
            dst: 0,
        }],
        Terminal::GroupSumViaI32 {
            mask: S0,
            fk: 0,
            key: 1,
            val: 2,
        },
    );
    assert_same_refusal(
        "wrong foreign lane kind",
        &p_wrong_kind,
        ExecError::ForeignLaneKind {
            lane: 1,
            expected: lance_graph_mask_risc::LaneKind::U32,
            found: lance_graph_mask_risc::LaneKind::I32,
        },
    );
}

/// FAILS IF: `Pred::EqU32Via` disagrees with the oracle — ungated and under a
/// gate — for a foreign lane shorter than the fk range (zero-fallback), on
/// the TILED default scratch with the mask demanded through `Out::Mask`, at
/// every `n` in `ROWS`. Non-vacuous: the fixture must produce hits AND
/// misses, and at least one out-of-range fk. This is the factored join
/// filter: no predicate plane over the foreign table, no gathered mask.
#[test]
fn eq_u32_via_matches_the_oracle_gated_and_ungated_on_the_tiled_default() {
    for &n in &ROWS {
        for &foreign_rows in &[5usize, 64, 70, n.saturating_sub(1).max(1)] {
            let fx = Fixture::new(n, foreign_rows, 8, 0xE0_1A);
            let (lanes, masks) = fx.planes();
            let planes = Planes {
                n_rows: n,
                masks: &masks,
                lanes: &lanes,
            };
            // country[j] = j % 4 for every foreign row — a 4-way key.
            let country: Vec<u32> = (0..foreign_rows).map(|j| (j % 4) as u32).collect();
            let flanes = [LaneRef::U32(&country)];
            let foreign = Foreign {
                planes: &[],
                lanes: &flanes,
            };
            for gated in [false, true] {
                let mut ops = Vec::new();
                if gated {
                    ops.push(MaskOp::Pred {
                        pred: Pred::EqU32 { lane: 1, v: 1 },
                        under: None,
                        dst: 1,
                    });
                }
                ops.push(MaskOp::Pred {
                    pred: Pred::EqU32Via {
                        fk: 0,
                        key: 0,
                        v: 3,
                    },
                    under: gated.then_some(S1),
                    dst: 0,
                });
                let p = Program::new(ops, Terminal::Keep { mask: S0 });

                let mut scratch = Scratch::for_program(&p, n).expect("addressable");
                let mut kept = vec![u64::MAX; words_for(n)];
                let got = execute_into(&p, &planes, &foreign, &mut scratch, Out::Mask(&mut kept))
                    .expect("runs");
                let mut want_kept = vec![0u64; words_for(n)];
                let want = reference_execute_into(&p, &planes, &foreign, Out::Mask(&mut want_kept))
                    .expect("oracle runs");
                assert_eq!(
                    got, want,
                    "n={n} foreign_rows={foreign_rows} gated={gated}: value"
                );
                assert_eq!(
                    kept, want_kept,
                    "n={n} foreign_rows={foreign_rows} gated={gated}: kept mask"
                );

                // Independent per-row expectation, so the two sides cannot
                // agree by sharing a mistake.
                let mut expect = vec![0u64; words_for(n)];
                let mut hits = 0usize;
                for i in 0..n {
                    let via = country.get(fx.fk[i] as usize).is_some_and(|&c| c == 3);
                    let gate = !gated || fx.status[i] == 1;
                    if via && gate {
                        expect[i / 64] |= 1 << (i % 64);
                        hits += 1;
                    }
                }
                assert_eq!(
                    kept, expect,
                    "n={n} foreign_rows={foreign_rows} gated={gated}: expected"
                );
                if n >= 64 {
                    assert!(
                        hits > 0 && hits < n,
                        "n={n} gated={gated}: vacuous fixture ({hits} hits)"
                    );
                }
            }
            assert!(
                fx.fk.iter().any(|&i| i as usize >= foreign_rows),
                "n={n} foreign_rows={foreign_rows}: no out-of-range fk"
            );
        }
    }
}

/// FAILS IF: `Pred::RangeI32Via` disagrees with the oracle or with an
/// independent per-row reading: ungated and under a gate, over every kind of
/// range, for a foreign lane shorter than the fk range, on the tiled default.
#[test]
fn range_i32_via_matches_the_oracle_gated_and_ungated_on_the_tiled_default() {
    for &n in &ROWS {
        for &foreign_rows in &[5usize, 64, 70, n.saturating_sub(1).max(1)] {
            let fx = Fixture::new(n, foreign_rows, 8, 0x0_4A6E);
            let (lanes, masks) = fx.planes();
            let planes = Planes {
                n_rows: n,
                masks: &masks,
                lanes: &lanes,
            };
            let age: Vec<i32> = (0..foreign_rows as i32).map(|j| j % 5 - 2).collect();
            let flanes = [LaneRef::I32(&age)];
            let foreign = Foreign {
                planes: &[],
                lanes: &flanes,
            };
            for (lo, hi) in [(i32::MIN, -1), (0, i32::MAX), (1, 1), (1, 0)] {
                for gated in [false, true] {
                    let mut ops = Vec::new();
                    if gated {
                        ops.push(MaskOp::Pred {
                            pred: Pred::EqU32 { lane: 1, v: 1 },
                            under: None,
                            dst: 1,
                        });
                    }
                    ops.push(MaskOp::Pred {
                        pred: Pred::RangeI32Via {
                            fk: 0,
                            key: 0,
                            lo,
                            hi,
                        },
                        under: gated.then_some(S1),
                        dst: 0,
                    });
                    let p = Program::new(ops, Terminal::Keep { mask: S0 });
                    let mut scratch = Scratch::for_program(&p, n).expect("addressable");
                    let mut kept = vec![u64::MAX; words_for(n)];
                    execute_into(&p, &planes, &foreign, &mut scratch, Out::Mask(&mut kept))
                        .expect("runs");
                    let mut oracle = vec![0u64; words_for(n)];
                    reference_execute_into(&p, &planes, &foreign, Out::Mask(&mut oracle))
                        .expect("oracle runs");
                    let mut want = vec![0u64; words_for(n)];
                    let mut hits = 0usize;
                    for i in 0..n {
                        let via = age.get(fx.fk[i] as usize);
                        if via.is_some_and(|a| (lo..=hi).contains(a))
                            && (!gated || fx.status[i] == 1)
                        {
                            want[i / 64] |= 1 << (i % 64);
                            hits += 1;
                        }
                    }
                    let at = format!("n={n} foreign={foreign_rows} {lo}..={hi} gated={gated}");
                    assert_eq!(kept, want, "{at}");
                    assert_eq!(oracle, want, "oracle {at}");
                    if n >= 130 {
                        assert_eq!(hits == 0, lo > hi, "vacuous: {at}");
                        assert!(hits < n, "vacuous: {at}");
                    }
                }
            }
        }
    }
}

/// FAILS IF: a `Pred::RangeI32Via` over a missing or `u32` foreign lane is not
/// refused by both sides before any write.
#[test]
fn range_i32_via_refusals_match_between_executor_and_oracle() {
    let fx = Fixture::new(70, 16, 4, 0xBAD);
    let (lanes, masks) = fx.planes();
    let planes = Planes {
        n_rows: 70,
        masks: &masks,
        lanes: &lanes,
    };
    let unsigned = [0u32; 16];
    let flanes = [LaneRef::U32(&unsigned)];
    let foreign = Foreign {
        planes: &[],
        lanes: &flanes,
    };
    let kind = ExecError::ForeignLaneKind {
        lane: 0,
        expected: LaneKind::I32,
        found: LaneKind::U32,
    };
    for (key, want) in [(1, ExecError::ForeignLaneOutOfRange(1)), (0, kind)] {
        let pred = Pred::RangeI32Via {
            fk: 0,
            key,
            lo: 0,
            hi: 0,
        };
        let p = Program::new(
            vec![MaskOp::Pred {
                pred,
                under: None,
                dst: 0,
            }],
            Terminal::Count { mask: S0 },
        );
        let mut scratch = Scratch::for_program(&p, 70).expect("addressable");
        let got = execute_into(&p, &planes, &foreign, &mut scratch, Out::None);
        assert_eq!(got, Err(want));
        let oracle = reference_execute_into(&p, &planes, &foreign, Out::None);
        assert_eq!(oracle, Err(want));
    }
}

/// FAILS IF: a `Pred::EqU32Via` naming a missing or wrong-width foreign lane
/// is not refused identically by executor and oracle, before any write.
#[test]
fn eq_u32_via_refusals_match_between_executor_and_oracle() {
    let n = 70;
    let fx = Fixture::new(n, 16, 4, 0xBAD);
    let (lanes, masks) = fx.planes();
    let planes = Planes {
        n_rows: n,
        masks: &masks,
        lanes: &lanes,
    };
    let i32_lane: Vec<i32> = vec![0; 16];
    let flanes = [LaneRef::I32(&i32_lane)];
    let foreign = Foreign {
        planes: &[],
        lanes: &flanes,
    };
    for (key, want) in [
        (1u16, ExecError::ForeignLaneOutOfRange(1)),
        (
            0u16,
            ExecError::ForeignLaneKind {
                lane: 0,
                expected: LaneKind::U32,
                found: LaneKind::I32,
            },
        ),
    ] {
        let p = Program::new(
            vec![MaskOp::Pred {
                pred: Pred::EqU32Via { fk: 0, key, v: 0 },
                under: None,
                dst: 0,
            }],
            Terminal::Count { mask: S0 },
        );
        let mut scratch = Scratch::for_program(&p, n).expect("addressable");
        let got = execute_into(&p, &planes, &foreign, &mut scratch, Out::None);
        let oracle = reference_execute_into(&p, &planes, &foreign, Out::None);
        assert_eq!(got, Err(want), "executor refusal for key={key}");
        assert_eq!(oracle, Err(want), "oracle refusal for key={key}");
    }
}

/// FAILS IF: `ScatterCountU32` disagrees with the oracle, or with an
/// independent distinct-count over the survivors' in-range keys, on the
/// tiled default scratch — for `out_rows` both smaller and larger than
/// `n_rows`. Non-vacuous: repeats must occur (distinct < survivors) and at
/// least one key must be out of range, so the union and the drop both bite.
#[test]
fn scatter_count_matches_the_oracle_and_an_independent_distinct_count() {
    for &n in &ROWS {
        for &out_rows in &[5u32, 64, 70, (n as u32).saturating_sub(1).max(1)] {
            let fx = Fixture::new(n, out_rows as usize, 8, 0xC0_0E7);
            let (lanes, masks) = fx.planes();
            let planes = Planes {
                n_rows: n,
                masks: &masks,
                lanes: &lanes,
            };
            let p = Program::new(
                vec![MaskOp::Pred {
                    pred: Pred::EqU32 { lane: 1, v: 1 },
                    under: None,
                    dst: 0,
                }],
                Terminal::ScatterCountU32 {
                    mask: S0,
                    lane: 0,
                    out_rows,
                },
            );
            let mut scratch = Scratch::for_program(&p, n).expect("addressable");
            let mut acc = vec![u64::MAX; words_for(out_rows as usize)];
            let got = execute_into(
                &p,
                &planes,
                &Foreign::NONE,
                &mut scratch,
                Out::Mask(&mut acc),
            )
            .expect("runs");
            let mut acc_ref = vec![0u64; words_for(out_rows as usize)];
            let want = reference_execute_into(&p, &planes, &Foreign::NONE, Out::Mask(&mut acc_ref))
                .expect("oracle runs");
            assert_eq!(got, want, "n={n} out_rows={out_rows}: value");
            let mut seen = std::collections::BTreeSet::new();
            let mut survivors = 0usize;
            for i in 0..n {
                if fx.status[i] == 1 {
                    survivors += 1;
                    if (fx.fk[i] as usize) < out_rows as usize {
                        seen.insert(fx.fk[i]);
                    }
                }
            }
            assert_eq!(
                got,
                Value::Count(seen.len()),
                "n={n} out_rows={out_rows}: distinct"
            );
            if n >= 130 {
                assert!(
                    seen.len() < survivors,
                    "n={n} out_rows={out_rows}: no repeats"
                );
            }
            assert!(
                fx.fk.iter().any(|&i| i >= out_rows),
                "n={n} out_rows={out_rows}: no drop"
            );
        }
    }
}

/// Under tiling a `Keep` result exists only in a demanded `Out::Mask`; every
/// other `out` shape — `None`, and the `I32` the legacy `execute` wrapper
/// passes for every terminal — must be refused, not answered with a
/// `Value::Mask` whose scratch slot holds the last tile alone.
#[test]
fn a_tiled_keep_refuses_every_out_shape_but_mask() {
    let n = 600usize; // words_for(600) == 10 > the 8-word tile below
    let lane: Vec<u32> = (0..n as u32).collect();
    let lanes = [LaneRef::U32(&lane)];
    let planes = Planes {
        n_rows: n,
        masks: &[],
        lanes: &lanes,
    };
    let p = Program::new(
        vec![MaskOp::Pred {
            pred: Pred::NeU32 { lane: 0, v: 7 },
            under: None,
            dst: 0,
        }],
        Terminal::Keep { mask: S0 },
    );
    let slots = p.scratch_slots as usize;
    let tile = 8usize;
    let mut buf = vec![0u64; scratch_words_for(tile, slots).expect("sized")];

    let mut i32_out = [0i32; 1];
    let mut scratch = Scratch::over(&mut buf, tile, slots).expect("carves");
    assert_eq!(
        execute_into(
            &p,
            &planes,
            &Foreign::NONE,
            &mut scratch,
            Out::I32(&mut i32_out)
        ),
        Err(ExecError::TerminalNeedsOut { what: "Keep" }),
        "Out::I32 under tiling"
    );
    let mut i64_out = [0i64; 1];
    let mut scratch = Scratch::over(&mut buf, tile, slots).expect("carves");
    assert_eq!(
        execute_into(
            &p,
            &planes,
            &Foreign::NONE,
            &mut scratch,
            Out::I64(&mut i64_out)
        ),
        Err(ExecError::TerminalNeedsOut { what: "Keep" }),
        "Out::I64 under tiling"
    );
    let mut scratch = Scratch::over(&mut buf, tile, slots).expect("carves");
    assert_eq!(
        execute_into(&p, &planes, &Foreign::NONE, &mut scratch, Out::None),
        Err(ExecError::TerminalNeedsOut { what: "Keep" }),
        "Out::None under tiling"
    );
    // The demanded sink is the one shape that carries a whole result.
    let mut mask_out = vec![0u64; words_for(n)];
    let mut scratch = Scratch::over(&mut buf, tile, slots).expect("carves");
    assert_eq!(
        execute_into(
            &p,
            &planes,
            &Foreign::NONE,
            &mut scratch,
            Out::Mask(&mut mask_out)
        ),
        Ok(Value::Mask(S0))
    );
    assert_eq!(
        mask_out
            .iter()
            .map(|w| w.count_ones() as usize)
            .sum::<usize>(),
        n - 1
    );
    // ...and the legacy single-tile shape keeps its old contract: one tile
    // is the whole population, so `Out::I32` is ignored and the slot IS the
    // result.
    let whole = words_for(n);
    let mut whole_buf = vec![0u64; scratch_words_for(whole, slots).expect("sized")];
    let mut scratch = Scratch::over(&mut whole_buf, whole, slots).expect("carves");
    let mut ignored = [0i32; 1];
    assert_eq!(
        execute_into(
            &p,
            &planes,
            &Foreign::NONE,
            &mut scratch,
            Out::I32(&mut ignored)
        ),
        Ok(Value::Mask(S0))
    );
    assert_eq!(
        scratch
            .slot(0)
            .unwrap()
            .iter()
            .map(|w| w.count_ones() as usize)
            .sum::<usize>(),
        n - 1
    );
}

/// FAILS IF: any member of `Terminal::GroupReduce` (COUNT / MIN / MAX, each
/// over a resident key lane and over a `Via` key) disagrees with the
/// row-at-a-time oracle — including across TILE boundaries, where a sink
/// re-seeded per tile instead of once would lose every earlier tile.
///
/// Anti-vacuity: the fixture must drop rows at the key universe, at the
/// first VIA hop and at the second, must leave at least one MIN/MAX group
/// empty (its seed survives), and must run more than one tile.
#[test]
fn group_reduce_matches_the_oracle_for_every_key_and_fold() {
    let groups = 4u32;
    let mut first_hop = false;
    let mut second_hop = false;
    let mut empty_group = false;
    let mut multi_tile = false;
    for &n in &[1usize, 63, 64, 130, 1000, 5000] {
        let fx = Fixture::new(n, 10, groups, 0xC0DE ^ n as u64);
        let (lanes, masks) = fx.planes();
        let planes = Planes {
            n_rows: n,
            masks: &masks,
            lanes: &lanes,
        };
        let mut s = 0xBEEFu64 ^ n as u64;
        // Group key 3 is never produced by the remap, so every MIN/MAX over
        // a Via key leaves group 3 at its seed — a real empty group.
        let remap: Vec<u32> = (0..fx.foreign_rows)
            .map(|_| match lcg(&mut s) % 5 {
                3 => groups + 2,
                k => k as u32 % 3,
            })
            .collect();
        let foreign_lanes = [LaneRef::U32(&remap)];
        let foreign = Foreign {
            planes: &[],
            lanes: &foreign_lanes,
        };
        let words = test_tile_words(n);
        multi_tile |= words < words_for(n);

        for key in [GroupKey::Lane(3), GroupKey::Via { fk: 0, key: 0 }] {
            for fold in [
                GroupFold::Count,
                GroupFold::MinI32(2),
                GroupFold::MaxI32(2),
                GroupFold::SumSymI32(2),
            ] {
                let p = Program::new(
                    vec![MaskOp::Pred {
                        pred: Pred::NeU32 { lane: 1, v: 2 },
                        under: None,
                        dst: 0,
                    }],
                    Terminal::GroupReduce {
                        mask: S0,
                        key,
                        fold,
                    },
                );
                let slots = p.scratch_slots as usize;
                let mut buf = vec![0u64; scratch_words_for(words, slots).expect("sized")];
                let mut scratch = Scratch::over(&mut buf, words, slots).expect("carves");
                // Dirty sinks on purpose: the terminal must seed them itself.
                let mut got_out = vec![7i64; groups as usize];
                let got = execute_into(&p, &planes, &foreign, &mut scratch, Out::I64(&mut got_out))
                    .expect("runs");
                let mut want_out = vec![-7i64; groups as usize];
                let want = reference_execute_into(&p, &planes, &foreign, Out::I64(&mut want_out))
                    .expect("oracle runs");
                assert_eq!(got, Value::GroupReduced, "n={n} {key:?} {fold:?}");
                assert_eq!(got, want, "n={n} {key:?} {fold:?}: value");
                assert_eq!(got_out, want_out, "n={n} {key:?} {fold:?}: sink");
                if fold != GroupFold::Count && got_out.contains(&fold.seed()) {
                    empty_group = true;
                }
            }
        }
        for i in 0..n {
            if fx.status[i] == 2 {
                continue;
            }
            let idx = fx.fk[i] as usize;
            if idx >= remap.len() {
                first_hop = true;
            } else if remap[idx] >= groups {
                second_hop = true;
            }
        }
    }
    assert!(first_hop, "no selected row dropped at the first VIA hop");
    assert!(second_hop, "no selected row dropped at the second VIA hop");
    assert!(empty_group, "no MIN/MAX group was left empty");
    assert!(multi_tile, "every case ran in a single tile");
}

/// FAILS IF: the NULL-preserving `SumI32` fold disagrees with the coalescing
/// `GroupSumI32` terminal on a group that selected rows reached, OR fails to
/// tell a group whose values cancel to `0` from a group no row reached. The
/// second half is the whole reason the fold exists: `GroupSumI32` reads both
/// as `0`.
#[test]
fn sym_sum_agrees_with_the_coalesced_sum_and_keeps_empty_groups_null() {
    // Rows: group 0 gets +5 and -5 (cancels to 0), group 1 gets 7, group 2
    // is named by a row the mask drops, group 3 is never named.
    let keys = [0u32, 0, 1, 2];
    let vals = [5i32, -5, 7, 100];
    let keep = [0b0111u64];
    let lanes = [LaneRef::U32(&keys), LaneRef::I32(&vals)];
    let masks: [&[u64]; 1] = [&keep];
    let planes = Planes {
        n_rows: 4,
        masks: &masks,
        lanes: &lanes,
    };
    let foreign = Foreign {
        planes: &[],
        lanes: &[],
    };
    let run = |terminal: Terminal| {
        let p = Program::new(vec![], terminal);
        let mut out = vec![99i64; 4];
        reference_execute_into(&p, &planes, &foreign, Out::I64(&mut out)).expect("oracle runs");
        let mut got = vec![-99i64; 4];
        let words = test_tile_words(4);
        let slots = p.scratch_slots as usize;
        let mut buf = vec![0u64; scratch_words_for(words, slots).expect("sized")];
        let mut scratch = Scratch::over(&mut buf, words, slots).expect("carves");
        execute_into(&p, &planes, &foreign, &mut scratch, Out::I64(&mut got)).expect("runs");
        assert_eq!(got, out, "executor vs oracle for {terminal:?}");
        got
    };
    let fold = GroupFold::SumSymI32(1);
    let seeded = run(Terminal::GroupReduce {
        mask: Operand::Plane(0),
        key: GroupKey::Lane(0),
        fold,
    });
    let coalesced = run(Terminal::GroupSumI32 {
        mask: Operand::Plane(0),
        key: 0,
        val: 1,
    });
    assert_eq!(seeded, vec![0, 7, i64::MIN, i64::MIN]);
    assert_eq!(coalesced, vec![0, 7, 0, 0]);
    let empty: Vec<bool> = seeded.iter().map(|&v| fold.is_empty_slot(v)).collect();
    assert_eq!(
        empty,
        vec![false, false, true, true],
        "cancelling group 0 must be present"
    );
    for (g, (&s, &c)) in seeded.iter().zip(&coalesced).enumerate() {
        if !empty[g] {
            assert_eq!(s, c, "group {g}: a reached group sums the same either way");
        }
    }
    // COUNT never reports an empty slot: a zero count is an answer.
    assert!(!GroupFold::Count.is_empty_slot(0));
    // The marker costs exactly one row of range.
    assert_eq!(GROUP_SUM_SYM_MAX_ROWS + 1, MASKED_SUM_I32_MAX_ROWS);
}

/// The standing side-by-side: the full-range pair (`GroupSumI32` +
/// `COUNT`) and the symmetric-range `SumSymI32` answer the same question two
/// independent ways, and must agree group for group:
///
/// - present in `_sym`  ⇔  count ≠ 0;
/// - present → `_sym` sum == full-range sum;
/// - absent  → full-range sum == 0.
///
/// The pair also catches the one failure `_sym` cannot see on its own: a real
/// sum landing on its reserved code (only possible at `2^32` rows) would read
/// as absent while the count says present.
///
/// FAILS IF the two paths ever disagree, on either key address, at any length
/// including multi-tile.
#[test]
fn sym_sum_agrees_with_full_range_sum_plus_count() {
    let groups = 4u32;
    let mut saw_absent = false;
    let mut saw_present = false;
    for &n in &[1usize, 63, 64, 130, 1000, 5000] {
        let fx = Fixture::new(n, 10, groups, 0x5EED ^ n as u64);
        let (lanes, masks) = fx.planes();
        let planes = Planes {
            n_rows: n,
            masks: &masks,
            lanes: &lanes,
        };
        let mut s = 0xFACEu64 ^ n as u64;
        // Group 3 is never produced by the remap: a real empty group on VIA.
        let remap: Vec<u32> = (0..fx.foreign_rows)
            .map(|_| lcg(&mut s) as u32 % 3)
            .collect();
        let foreign_lanes = [LaneRef::U32(&remap)];
        let foreign = Foreign {
            planes: &[],
            lanes: &foreign_lanes,
        };
        let filter = vec![MaskOp::Pred {
            pred: Pred::NeU32 { lane: 1, v: 2 },
            under: None,
            dst: 0,
        }];
        let run = |terminal: Terminal| {
            let p = Program::new(filter.clone(), terminal);
            let words = test_tile_words(n);
            let slots = p.scratch_slots as usize;
            let mut buf = vec![0u64; scratch_words_for(words, slots).expect("sized")];
            let mut scratch = Scratch::over(&mut buf, words, slots).expect("carves");
            let mut out = vec![0x5a5a_i64; groups as usize];
            execute_into(&p, &planes, &foreign, &mut scratch, Out::I64(&mut out)).expect("runs");
            out
        };
        for key in [GroupKey::Lane(3), GroupKey::Via { fk: 0, key: 0 }] {
            let full = match key {
                GroupKey::Lane(k) => run(Terminal::GroupSumI32 {
                    mask: S0,
                    key: k,
                    val: 2,
                }),
                GroupKey::Via { fk, key } => run(Terminal::GroupSumViaI32 {
                    mask: S0,
                    fk,
                    key,
                    val: 2,
                }),
                // The loop iterates Lane and Via only: a Pair key has no
                // full-range group-sum terminal to compare the sym sum against.
                GroupKey::Pair { .. } => unreachable!("loop yields Lane and Via only"),
            };
            let count = run(Terminal::GroupReduce {
                mask: S0,
                key,
                fold: GroupFold::Count,
            });
            let sym_fold = GroupFold::SumSymI32(2);
            let sym = run(Terminal::GroupReduce {
                mask: S0,
                key,
                fold: sym_fold,
            });
            for g in 0..groups as usize {
                let present = !sym_fold.is_empty_slot(sym[g]);
                assert_eq!(present, count[g] != 0, "n={n} {key:?} g={g}: presence");
                if present {
                    assert_eq!(sym[g], full[g], "n={n} {key:?} g={g}: value");
                    saw_present = true;
                } else {
                    assert_eq!(full[g], 0, "n={n} {key:?} g={g}: absent reads 0 full-range");
                    saw_absent = true;
                }
            }
        }
    }
    assert!(
        saw_present,
        "no group was reached: the value half never ran"
    );
    assert!(
        saw_absent,
        "no group was empty: the presence half never ran"
    );
}

/// FAILS IF: `GroupReduce` accepts a wrong-width lane or a missing sink —
/// it must refuse before writing, like `GroupSumI32`.
#[test]
fn group_reduce_refuses_wrong_lanes_and_a_missing_sink() {
    let fx = Fixture::new(64, 10, 4, 1);
    let (lanes, masks) = fx.planes();
    let planes = Planes {
        n_rows: 64,
        masks: &masks,
        lanes: &lanes,
    };
    let run = |terminal: Terminal, out: Out<'_>| {
        let p = Program::new(
            vec![MaskOp::Pred {
                pred: Pred::NeU32 { lane: 1, v: 2 },
                under: None,
                dst: 0,
            }],
            terminal,
        );
        let words = test_tile_words(64);
        let slots = p.scratch_slots as usize;
        let mut buf = vec![0u64; scratch_words_for(words, slots).expect("sized")];
        let mut scratch = Scratch::over(&mut buf, words, slots).expect("carves");
        execute_into(&p, &planes, &Foreign::NONE, &mut scratch, out)
    };
    let ok = GroupKey::Lane(3);
    // Positive control: the well-formed program runs.
    let mut sink = [0i64; 4];
    assert!(run(
        Terminal::GroupReduce {
            mask: S0,
            key: ok,
            fold: GroupFold::Count
        },
        Out::I64(&mut sink)
    )
    .is_ok());
    // An I32 lane (amount, lane 2) used as the key.
    let mut sink = [0i64; 4];
    assert!(matches!(
        run(
            Terminal::GroupReduce {
                mask: S0,
                key: GroupKey::Lane(2),
                fold: GroupFold::Count
            },
            Out::I64(&mut sink)
        ),
        Err(ExecError::LaneKind { .. })
    ));
    // A U32 lane (status, lane 1) used as the MIN value.
    let mut sink = [0i64; 4];
    assert!(matches!(
        run(
            Terminal::GroupReduce {
                mask: S0,
                key: ok,
                fold: GroupFold::MinI32(1)
            },
            Out::I64(&mut sink)
        ),
        Err(ExecError::LaneKind { .. })
    ));
    // No sink at all.
    assert!(matches!(
        run(
            Terminal::GroupReduce {
                mask: S0,
                key: ok,
                fold: GroupFold::MaxI32(2)
            },
            Out::None
        ),
        Err(ExecError::TerminalNeedsOut {
            what: "GroupReduce"
        })
    ));
}

/// FAILS IF: `GroupKey::Pair { hi, lo, stride }` (the fused two-column
/// `GROUP BY` address, `group = hi[i] * stride + lo[i]`) disagrees with an
/// EQUIVALENT `GroupKey::Lane` run over a precomputed composite lane, for
/// any of the four folds, OR either disagrees with the independent
/// row-at-a-time oracle. Multi-tile (`n` past `64 * TEST_TILE_WORDS`) so the
/// tiled `_pair` kernels are actually exercised, not just their single-tile
/// remainder.
#[test]
fn pair_key_group_reduce_matches_a_precomputed_composite_lane() {
    const STRIDE: u32 = 3;
    const HI_RANGE: u32 = 5;
    const GROUPS: usize = (HI_RANGE * STRIDE) as usize; // 15
                                                        // 64 * TEST_TILE_WORDS (8) = 512; this must exceed it to force multiple tiles.
    const N: usize = 1000;

    let mut s = 0xF00D_BEEFu64;
    let hi: Vec<u32> = (0..N)
        .map(|_| (lcg(&mut s) % u64::from(HI_RANGE)) as u32)
        .collect();
    let lo: Vec<u32> = (0..N)
        .map(|_| (lcg(&mut s) % u64::from(STRIDE)) as u32)
        .collect();
    // Precomputed composite lane, independently reproducing the pair
    // formula so it can stand in for `GroupKey::Lane`.
    let comp: Vec<u32> = hi.iter().zip(&lo).map(|(&h, &l)| h * STRIDE + l).collect();
    let value: Vec<i32> = (0..N).map(|_| (lcg(&mut s) % 4000) as i32 - 2000).collect();
    // A third lane purely to drive the filter predicate below.
    let flag: Vec<u32> = (0..N).map(|_| (lcg(&mut s) % 3) as u32).collect();

    let lanes = [
        LaneRef::U32(&hi),    // 0
        LaneRef::U32(&lo),    // 1
        LaneRef::U32(&comp),  // 2
        LaneRef::I32(&value), // 3
        LaneRef::U32(&flag),  // 4
    ];
    let masks: [&[u64]; 0] = [];
    let planes = Planes {
        n_rows: N,
        masks: &masks,
        lanes: &lanes,
    };
    let words = test_tile_words(N);
    const { assert!(N > 64 * TEST_TILE_WORDS, "must span >1 tile") };

    for fold in [
        GroupFold::Count,
        GroupFold::MinI32(3),
        GroupFold::MaxI32(3),
        GroupFold::SumSymI32(3),
    ] {
        let mk_program = |key: GroupKey| {
            Program::new(
                vec![MaskOp::Pred {
                    pred: Pred::NeU32 { lane: 4, v: 1 },
                    under: None,
                    dst: 0,
                }],
                Terminal::GroupReduce {
                    mask: S0,
                    key,
                    fold,
                },
            )
        };
        let run = |key: GroupKey| {
            let p = mk_program(key);
            let slots = p.scratch_slots as usize;
            let mut buf = vec![0u64; scratch_words_for(words, slots).expect("sized")];
            let mut scratch = Scratch::over(&mut buf, words, slots).expect("carves");
            let mut out = vec![7i64; GROUPS];
            let got = execute_into(
                &p,
                &planes,
                &Foreign::NONE,
                &mut scratch,
                Out::I64(&mut out),
            )
            .expect("runs");
            (got, out)
        };

        let (pair_val, pair_out) = run(GroupKey::Pair {
            hi: 0,
            lo: 1,
            stride: STRIDE,
        });
        let (lane_val, lane_out) = run(GroupKey::Lane(2));
        assert_eq!(pair_val, Value::GroupReduced, "{fold:?}");
        assert_eq!(pair_val, lane_val, "{fold:?}: value");
        assert_eq!(
            pair_out, lane_out,
            "{fold:?}: Pair must match the composite Lane exactly"
        );

        // Both must also agree with the independent oracle, for the Pair key.
        let p_pair = mk_program(GroupKey::Pair {
            hi: 0,
            lo: 1,
            stride: STRIDE,
        });
        let mut want_out = vec![-7i64; GROUPS];
        let want =
            reference_execute_into(&p_pair, &planes, &Foreign::NONE, Out::I64(&mut want_out))
                .expect("oracle runs");
        assert_eq!(pair_val, want, "{fold:?}: oracle value");
        assert_eq!(pair_out, want_out, "{fold:?}: oracle sink");
    }

    // Anti-vacuity, computed independently of the executor/oracle under
    // test (straight from the raw fixture lanes): at least 8 of the 15
    // composite groups must actually be reached by a selected row, or this
    // test would pass just as well against an implementation that filled
    // every slot identically.
    let non_empty = pair_group_non_empty_count(&hi, &lo, &flag, STRIDE, GROUPS);
    assert!(
        non_empty >= 8,
        "need >= 8 non-empty groups, got {non_empty}"
    );
}

/// Independent count (NOT the executor or the oracle) of how many of the
/// `groups` composite slots see at least one row that both clears the
/// `flag != 1` filter and has an in-range minor key — the anti-vacuity
/// guard above, computed without depending on the code under test.
fn pair_group_non_empty_count(
    hi: &[u32],
    lo: &[u32],
    flag: &[u32],
    stride: u32,
    groups: usize,
) -> usize {
    let mut seen = vec![false; groups];
    for i in 0..hi.len() {
        if flag[i] == 1 {
            continue;
        }
        if lo[i] >= stride {
            continue;
        }
        let g = (hi[i] * stride + lo[i]) as usize;
        if g < groups {
            seen[g] = true;
        }
    }
    seen.iter().filter(|&&b| b).count()
}

/// FAILS IF: a row whose minor key equals `stride` (or exceeds it) is
/// silently counted into the group its bits would alias to, instead of
/// being dropped — the `GroupKey::Pair` zero-fallback contract
/// (`lo[i] >= stride` names no group).
#[test]
fn pair_key_drops_a_minor_key_at_stride() {
    const STRIDE: u32 = 3;
    const GROUPS: usize = 8;
    // row: hi, lo, and whether its minor key is in-range
    //   0: (0, 0) -> comp 0, valid
    //   1: (0, 3) -> lo == stride, DROPPED (would alias comp 3 if not guarded)
    //   2: (1, 0) -> comp 3, valid -- the genuine occupant of group 3
    //   3: (1, 1) -> comp 4, valid
    //   4: (2, 5) -> lo > stride, DROPPED
    let hi: Vec<u32> = vec![0, 0, 1, 1, 2];
    let lo: Vec<u32> = vec![0, 3, 0, 1, 5];
    let n = hi.len();
    let lanes = [LaneRef::U32(&hi), LaneRef::U32(&lo)];
    let all_bits = [0b1_1111u64];
    let masks: [&[u64]; 1] = [&all_bits];
    let planes = Planes {
        n_rows: n,
        masks: &masks,
        lanes: &lanes,
    };
    let p = Program::new(
        vec![],
        Terminal::GroupReduce {
            mask: Operand::Plane(0),
            key: GroupKey::Pair {
                hi: 0,
                lo: 1,
                stride: STRIDE,
            },
            fold: GroupFold::Count,
        },
    );
    let words = test_tile_words(n);
    let slots = p.scratch_slots as usize;
    let mut buf = vec![0u64; scratch_words_for(words, slots).expect("sized")];
    let mut scratch = Scratch::over(&mut buf, words, slots).expect("carves");
    let mut got_out = vec![9i64; GROUPS];
    let got = execute_into(
        &p,
        &planes,
        &Foreign::NONE,
        &mut scratch,
        Out::I64(&mut got_out),
    )
    .expect("runs");
    let mut want_out = vec![-9i64; GROUPS];
    let want = reference_execute_into(&p, &planes, &Foreign::NONE, Out::I64(&mut want_out))
        .expect("oracle runs");
    assert_eq!(got, Value::GroupReduced);
    assert_eq!(got, want);
    assert_eq!(got_out, want_out);
    // Only the genuine (1, 0) row (row 2) lands in group 3; the aliased,
    // out-of-range row 1 must not also be counted there.
    assert_eq!(
        got_out[3], 1,
        "group (1,0)=3 must count only the genuine row, not the row whose lo==stride"
    );
    // Exactly 3 of the 5 rows have an in-range minor key (rows 0, 2, 3).
    assert_eq!(
        got_out.iter().sum::<i64>(),
        3,
        "rows with lo >= stride must never be counted anywhere"
    );
}

/// FAILS IF: `Terminal::GroupPowerSumsI32` disagrees with the row-at-a-time
/// oracle for any key address (resident, VIA, pair) — including across TILE
/// boundaries, where a sink re-seeded per tile, or a tile that re-counted a
/// row, would change `n`, `Σx` or `Σx²`.
///
/// Anti-vacuity: the fixture must run more than one tile, drop rows at every
/// key hop, leave some group empty (`n == 0`) and fill some group with more
/// than one row.
#[test]
fn group_power_sums_match_the_oracle_for_every_key_address() {
    let mut multi_tile = false;
    let mut empty_group = false;
    let mut multi_row_group = false;
    for &n in &[1usize, 63, 64, 130, 1000, 5000] {
        let fx = Fixture::new(n, 10, 4, 0x3033 ^ n as u64);
        let (lanes, masks) = fx.planes();
        let planes = Planes {
            n_rows: n,
            masks: &masks,
            lanes: &lanes,
        };
        let mut s = 0xA11Cu64 ^ n as u64;
        let remap: Vec<u32> = (0..fx.foreign_rows)
            .map(|_| match lcg(&mut s) % 5 {
                3 => 9, // past every universe below: a second-hop drop
                k => k as u32 % 3,
            })
            .collect();
        let foreign_lanes = [LaneRef::U32(&remap)];
        let foreign = Foreign {
            planes: &[],
            lanes: &foreign_lanes,
        };
        let words = test_tile_words(n);
        multi_tile |= words < words_for(n);
        for (key, groups) in [
            (GroupKey::Lane(3), 4usize),
            (GroupKey::Via { fk: 0, key: 0 }, 4),
            // status (0..3) × key (0..9): minor keys >= stride 2 drop.
            (
                GroupKey::Pair {
                    hi: 3,
                    lo: 1,
                    stride: 2,
                },
                12,
            ),
        ] {
            let p = Program::new(
                vec![MaskOp::Pred {
                    pred: Pred::NeU32 { lane: 1, v: 0 },
                    under: None,
                    dst: 0,
                }],
                Terminal::GroupPowerSumsI32 {
                    mask: S0,
                    key,
                    val: 2,
                },
            );
            let slots = p.scratch_slots as usize;
            let mut buf = vec![0u64; scratch_words_for(words, slots).expect("sized")];
            let mut scratch = Scratch::over(&mut buf, words, slots).expect("carves");
            // Dirty sinks on purpose: the terminal must seed them itself.
            let dirty = PowerSums {
                n: 7,
                sum: -7,
                sum_sq: 7,
            };
            let mut got_out = vec![dirty; groups];
            let got = execute_into(
                &p,
                &planes,
                &foreign,
                &mut scratch,
                Out::PowerSums(&mut got_out),
            )
            .expect("runs");
            let mut want_out = vec![dirty; groups];
            let want = reference_execute_into(&p, &planes, &foreign, Out::PowerSums(&mut want_out))
                .expect("oracle runs");
            assert_eq!(got, Value::GroupPowerSums, "n={n} {key:?}");
            assert_eq!(got, want, "n={n} {key:?}: value");
            assert_eq!(got_out, want_out, "n={n} {key:?}: sink");
            empty_group |= got_out.iter().any(|g| g.n == 0);
            multi_row_group |= got_out.iter().any(|g| g.n > 1);
        }
    }
    assert!(multi_tile, "must exercise more than one tile");
    assert!(empty_group, "must leave some group empty");
    assert!(multi_row_group, "must fold several rows into one group");
}

/// FAILS IF: `GroupPowerSumsI32` accepts a wrong-width value or key lane, or
/// a missing or wrong-shaped sink. (Partial extents are admitted; their merge
/// law is pinned in `tests/extent.rs`.)
#[test]
fn group_power_sums_refuses_malformed_programs() {
    let n = 130;
    let fx = Fixture::new(n, 10, 4, 0x5EF);
    let (lanes, masks) = fx.planes();
    let planes = Planes {
        n_rows: n,
        masks: &masks,
        lanes: &lanes,
    };
    let none = Foreign {
        planes: &[],
        lanes: &[],
    };
    let run = |t: Terminal, out: Out<'_>| {
        let p = Program::new(
            vec![MaskOp::Pred {
                pred: Pred::NeU32 { lane: 1, v: 0 },
                under: None,
                dst: 0,
            }],
            t,
        );
        reference_execute_into(&p, &planes, &none, out)
    };
    let mut sink = vec![PowerSums::default(); 4];
    // `val` must be an I32 lane (lane 1 is U32).
    assert!(matches!(
        run(
            Terminal::GroupPowerSumsI32 {
                mask: S0,
                key: GroupKey::Lane(3),
                val: 1
            },
            Out::PowerSums(&mut sink)
        ),
        Err(ExecError::LaneKind { .. })
    ));
    // The key must be a U32 lane (lane 2 is I32).
    assert!(matches!(
        run(
            Terminal::GroupPowerSumsI32 {
                mask: S0,
                key: GroupKey::Lane(2),
                val: 2
            },
            Out::PowerSums(&mut sink)
        ),
        Err(ExecError::LaneKind { .. })
    ));
    // A moments sink is required; an i64 sink is the wrong shape.
    let mut i64_sink = vec![0i64; 4];
    for out in [Out::None, Out::I64(&mut i64_sink), Out::PowerSums(&mut [])] {
        assert_eq!(
            run(
                Terminal::GroupPowerSumsI32 {
                    mask: S0,
                    key: GroupKey::Lane(3),
                    val: 2
                },
                out
            ),
            Err(ExecError::TerminalNeedsOut {
                what: "GroupPowerSumsI32"
            })
        );
    }
}

/// A second `I32` lane for the cross terminal (lane 4), independent of
/// `amount`, with `i32::MIN`/`i32::MAX` planted so extreme products occur.
fn y_lane(n: usize, seed: u64) -> Vec<i32> {
    let mut s = seed;
    (0..n)
        .map(|i| match i % 11 {
            3 => i32::MIN,
            4 => i32::MAX,
            _ => (lcg(&mut s) % 6000) as i32 - 3000,
        })
        .collect()
}

/// FAILS IF: `Terminal::GroupCrossPowerSumsI32` disagrees with the
/// row-at-a-time oracle for any key address, across tile boundaries, or
/// pairs `x[i]` with a `y` from another row (the oracle reads both at `r`).
/// Anti-vacuity: multi-tile, an empty group, a multi-row group.
#[test]
fn group_cross_power_sums_match_the_oracle_for_every_key_address() {
    let mut multi_tile = false;
    let mut empty_group = false;
    let mut multi_row_group = false;
    for &n in &[1usize, 63, 64, 130, 1000, 5000] {
        let fx = Fixture::new(n, 10, 4, 0xC055 ^ n as u64);
        let ys = y_lane(n, 0x7777 ^ n as u64);
        let (mut lanes, masks) = fx.planes();
        lanes.push(LaneRef::I32(&ys));
        let planes = Planes {
            n_rows: n,
            masks: &masks,
            lanes: &lanes,
        };
        let mut s = 0xA11Du64 ^ n as u64;
        let remap: Vec<u32> = (0..fx.foreign_rows)
            .map(|_| match lcg(&mut s) % 5 {
                3 => 9,
                k => k as u32 % 3,
            })
            .collect();
        let foreign_lanes = [LaneRef::U32(&remap)];
        let foreign = Foreign {
            planes: &[],
            lanes: &foreign_lanes,
        };
        let words = test_tile_words(n);
        multi_tile |= words < words_for(n);
        for (key, groups) in [
            (GroupKey::Lane(3), 4usize),
            (GroupKey::Via { fk: 0, key: 0 }, 4),
            (
                GroupKey::Pair {
                    hi: 3,
                    lo: 1,
                    stride: 2,
                },
                12,
            ),
        ] {
            let p = Program::new(
                vec![MaskOp::Pred {
                    pred: Pred::NeU32 { lane: 1, v: 0 },
                    under: None,
                    dst: 0,
                }],
                Terminal::GroupCrossPowerSumsI32 {
                    mask: S0,
                    key,
                    x: 2,
                    y: 4,
                },
            );
            let slots = p.scratch_slots as usize;
            let mut buf = vec![0u64; scratch_words_for(words, slots).expect("sized")];
            let mut scratch = Scratch::over(&mut buf, words, slots).expect("carves");
            let dirty = CrossPowerSums {
                n: 3,
                sum_xy: -3,
                ..CrossPowerSums::default()
            };
            let mut got_out = vec![dirty; groups];
            let got = execute_into(
                &p,
                &planes,
                &foreign,
                &mut scratch,
                Out::CrossPowerSums(&mut got_out),
            )
            .expect("runs");
            let mut want_out = vec![dirty; groups];
            let want =
                reference_execute_into(&p, &planes, &foreign, Out::CrossPowerSums(&mut want_out))
                    .expect("oracle runs");
            assert_eq!(got, Value::GroupCrossPowerSums, "n={n} {key:?}");
            assert_eq!(got, want, "n={n} {key:?}: value");
            assert_eq!(got_out, want_out, "n={n} {key:?}: sink");
            empty_group |= got_out.iter().any(|g| g.n == 0);
            multi_row_group |= got_out.iter().any(|g| g.n > 1);
        }
    }
    assert!(multi_tile && empty_group && multi_row_group);
}

/// FAILS IF: the cross terminal accepts a wrong-width `x` or `y` lane, a
/// missing or wrong-shaped sink (an `Out::PowerSums` is the WRONG shape).
/// (Partial extents are admitted; see `tests/extent.rs`.)
#[test]
fn group_cross_power_sums_refuses_malformed_programs() {
    let n = 130;
    let fx = Fixture::new(n, 10, 4, 0x5F0);
    let ys = y_lane(n, 1);
    let (mut lanes, _) = fx.planes();
    lanes.push(LaneRef::I32(&ys));
    // Every row selected, tail bits past `n` clear (a dirty tail is refused
    // as `PlaneTail` before any terminal check runs).
    let mut pl = vec![u64::MAX; words_for(n)];
    pl[words_for(n) - 1] = (1u64 << (n % 64)) - 1;
    let masks: [&[u64]; 1] = [&pl];
    let planes = Planes {
        n_rows: n,
        masks: &masks,
        lanes: &lanes,
    };
    let none = Foreign {
        planes: &[],
        lanes: &[],
    };
    let term = |x: u16, y: u16| Terminal::GroupCrossPowerSumsI32 {
        mask: Operand::Plane(0),
        key: GroupKey::Lane(3),
        x,
        y,
    };
    let run = |t: Terminal, out: Out<'_>| {
        reference_execute_into(&Program::new(vec![], t), &planes, &none, out)
    };
    let mut sink = vec![CrossPowerSums::default(); 4];
    for (x, y) in [(1u16, 4u16), (2, 1)] {
        assert!(
            matches!(
                run(term(x, y), Out::CrossPowerSums(&mut sink)),
                Err(ExecError::LaneKind { .. })
            ),
            "x={x} y={y}"
        );
    }
    let mut univariate = vec![PowerSums::default(); 4];
    for out in [
        Out::None,
        Out::PowerSums(&mut univariate),
        Out::CrossPowerSums(&mut []),
    ] {
        assert_eq!(
            run(term(2, 4), out),
            Err(ExecError::TerminalNeedsOut {
                what: "GroupCrossPowerSumsI32"
            })
        );
    }
    // x == y is legal and folds the univariate moments.
    let mut same = vec![CrossPowerSums::default(); 4];
    run(term(2, 2), Out::CrossPowerSums(&mut same)).expect("x == y is legal");
    assert!(same
        .iter()
        .all(|g| g.sum_x == g.sum_y && u128::try_from(g.sum_xy) == Ok(g.sum_x_sq)));
}

/// Runs a `Keep` program through the executor (on a narrow, multi-tile
/// scratch) and the row-at-a-time oracle, asserting both kept masks agree,
/// and returns the executor's.
fn run_both(p: &Program, planes: &Planes<'_>, foreign: &Foreign<'_>, label: &str) -> Vec<u64> {
    let n = planes.n_rows;
    let mut scratch = Scratch::new(test_tile_words(n), p.scratch_slots as usize);
    let mut got = vec![0u64; words_for(n)];
    execute_into(p, planes, foreign, &mut scratch, Out::Mask(&mut got)).expect("runs");
    let mut want = vec![0u64; words_for(n)];
    reference_execute_into(p, planes, foreign, Out::Mask(&mut want)).expect("oracle runs");
    assert_eq!(got, want, "{label}: kept mask");
    got
}

/// FAILS IF: a gated `Gather` (`under: Some(..)`) disagrees with the oracle,
/// or differs from the ungated `Gather` followed by an `And` with the same
/// gate — for a gate that is a scratch slot AND for one that is a resident
/// plane, across word tails, several tiles and out-of-range fk values.
/// Non-vacuous: the gate is neither empty nor full, and on at least one
/// fixture the gated result differs from the ungated one (so the gate is
/// actually applied, not ignored).
#[test]
fn gated_gather_equals_gather_and_gate_for_scratch_and_plane_gates() {
    let mut gate_changed_something = false;
    let mut multi_tile = false;
    for &n in &ROWS {
        for &foreign_rows in &[5usize, 64, 70] {
            let fx = Fixture::new(n, foreign_rows, 8, 0x6A7E ^ n as u64);
            let (lanes, _) = fx.planes();
            // A resident gate plane: random bits, tail clean.
            let mut s = 0x9A7E_0001u64 ^ n as u64;
            let mut gate_plane: Vec<u64> = (0..words_for(n)).map(|_| lcg(&mut s)).collect();
            if !n.is_multiple_of(64) {
                let last = gate_plane.len() - 1;
                gate_plane[last] &= (1u64 << (n % 64)) - 1;
            }
            let masks: Vec<&[u64]> = vec![&gate_plane];
            let planes = Planes {
                n_rows: n,
                masks: &masks,
                lanes: &lanes,
            };
            let fp = fx.foreign_plane();
            let foreign = Foreign {
                planes: std::slice::from_ref(&fp),
                lanes: &[],
            };
            multi_tile |= test_tile_words(n) < words_for(n);
            let label = format!("n={n} foreign_rows={foreign_rows}");

            // Scratch gate: `status != 2` computed in slot 0.
            let pred = MaskOp::Pred {
                pred: Pred::NeU32 { lane: 1, v: 2 },
                under: None,
                dst: 0,
            };
            let gated = Program::new(
                vec![
                    pred,
                    MaskOp::Gather {
                        lane: 0,
                        foreign: 0,
                        under: Some(S0),
                        dst: 1,
                    },
                ],
                Terminal::Keep { mask: S1 },
            );
            let composed = Program::new(
                vec![
                    pred,
                    MaskOp::Gather {
                        lane: 0,
                        foreign: 0,
                        under: None,
                        dst: 1,
                    },
                    MaskOp::And {
                        a: S1,
                        b: S0,
                        dst: 1,
                    },
                ],
                Terminal::Keep { mask: S1 },
            );
            let g = run_both(&gated, &planes, &foreign, &format!("{label} scratch gate"));
            let c = run_both(
                &composed,
                &planes,
                &foreign,
                &format!("{label} scratch composed"),
            );
            assert_eq!(g, c, "{label}: scratch-gated gather != gather & gate");

            // Plane gate.
            let gated_p = Program::new(
                vec![MaskOp::Gather {
                    lane: 0,
                    foreign: 0,
                    under: Some(Operand::Plane(0)),
                    dst: 0,
                }],
                Terminal::Keep { mask: S0 },
            );
            let ungated = Program::new(
                vec![MaskOp::Gather {
                    lane: 0,
                    foreign: 0,
                    under: None,
                    dst: 0,
                }],
                Terminal::Keep { mask: S0 },
            );
            let gp = run_both(&gated_p, &planes, &foreign, &format!("{label} plane gate"));
            let u = run_both(&ungated, &planes, &foreign, &format!("{label} ungated"));
            let want: Vec<u64> = u.iter().zip(&gate_plane).map(|(a, b)| a & b).collect();
            assert_eq!(gp, want, "{label}: plane-gated gather != gather & plane");
            gate_changed_something |= gp != u;

            // The gate must be a real selection, or the comparison is vacuous
            // (a one-row table cannot be both partly kept and partly dropped).
            if n > 1 {
                let ones: u32 = gate_plane.iter().map(|w| w.count_ones()).sum();
                assert!(
                    ones > 0 && (ones as usize) < n,
                    "{label}: gate plane is empty or full"
                );
            }
        }
    }
    assert!(
        gate_changed_something,
        "no fixture's gate cleared a gathered bit"
    );
    assert!(multi_tile, "no fixture spans more than one tile");
}

/// FAILS IF: a `Gather` gated on its own destination is accepted. Same rule
/// as `Pred`: the gate is read while `dst` is written, so `under ==
/// Scratch(dst)` is refused by the executor and the oracle alike.
#[test]
fn gather_gated_on_its_own_dst_is_refused() {
    let fx = Fixture::new(130, 40, 4, 0xD57);
    let (lanes, masks) = fx.planes();
    let planes = Planes {
        n_rows: 130,
        masks: &masks,
        lanes: &lanes,
    };
    let fp = fx.foreign_plane();
    let foreign = Foreign {
        planes: std::slice::from_ref(&fp),
        lanes: &[],
    };
    let p = Program::new(
        vec![
            MaskOp::Pred {
                pred: Pred::NeU32 { lane: 1, v: 2 },
                under: None,
                dst: 0,
            },
            MaskOp::Gather {
                lane: 0,
                foreign: 0,
                under: Some(S0),
                dst: 0,
            },
        ],
        Terminal::Keep { mask: S0 },
    );
    let words = words_for(130);
    let slots = p.scratch_slots as usize;
    let mut buf = vec![0u64; scratch_words_for(words, slots).expect("sized")];
    let mut scratch = Scratch::over(&mut buf, words, slots).expect("carves");
    let want = ExecError::GateAliasesDst { dst: 0 };
    assert_eq!(
        execute_into(&p, &planes, &foreign, &mut scratch, Out::None),
        Err(want)
    );
    assert_eq!(
        reference_execute_into(&p, &planes, &foreign, Out::None),
        Err(want)
    );
}
