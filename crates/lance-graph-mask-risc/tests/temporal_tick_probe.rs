//! R0 probes 1 and 2 (test-side only; no library change).
//!
//! **Probe 1: a witnessed u64 tick lane lowered to `Pred::Range`.** Microsoft
//! UTC time as 64-bit 100 ns ticks since 0001-01-01, stored as bytes (LE) and
//! read in place through `as_chunks::<8>()`. A test-side witness
//! (`TickWitness`) carries what `ordered_lane::OrderedLaneWitness` carries
//! (version, row count, order-sensitive FNV-1a digest) PLUS a lane identity,
//! the field the R0 reconciliation found missing. The seeks are the contract's
//! own generic `gallop_partition_point`; the two positions go unchanged into
//! `Pred::Range`, so execution compares no timestamp.
//!
//! **Probe 2: exact 100 ns duration arithmetic with existing terminals.** No
//! 64-bit masked sum exists, so a u64 lane is summed as two
//! `Terminal::MaskedStridedGroupSum` calls over the SAME bytes, stride 8: the
//! low halves at `+0`, the high halves at `+4`, recombined in `i128`. Duration
//! is `Σ exit ticks − Σ entry ticks` over transition masks built from two
//! shifted views of the state lane, plus positional edge corrections for
//! intervals open at the frame boundaries.
//!
//! W (the CE64 focus of attention) is not part of any witness: only a sealed
//! lane at a Lance version is attested; W1..=63 read it through merge-on-read.

use std::ops::Range;

use lance_graph_contract::ordered_lane::gallop_partition_point;
use lance_graph_mask_risc::exec::{execute_extent, execute_into, Scratch};
use lance_graph_mask_risc::reference::reference_execute_into;
use lance_graph_mask_risc::{
    ExecError, Foreign, LaneRef, MaskOp, Operand, Out, Planes, Pred, Program, StridedRef, Terminal,
    Value,
};

// ── Time, in Microsoft's unit ──────────────────────────────────────────────

const SEC: u64 = 10_000_000;
const MIN: u64 = 60 * SEC;
const HOUR: u64 = 60 * MIN;
const DAY: u64 = 24 * HOUR;
/// .NET ticks of 1970-01-01T00:00:00Z.
const UNIX_EPOCH_TICKS: u64 = 621_355_968_000_000_000;
/// 2025-11-28T00:00:00Z (unix 1_764_288_000) in .NET ticks.
const D0: u64 = UNIX_EPOCH_TICKS + 1_764_288_000 * SEC;

/// The stored bytes of a tick lane: one LE u64 per row. Fixture construction
/// only; every read after this borrows these bytes.
fn lane_bytes(ticks: impl IntoIterator<Item = u64>) -> Vec<u8> {
    ticks.into_iter().flat_map(u64::to_le_bytes).collect()
}

fn rows_of(bytes: &[u8]) -> &[[u8; 8]] {
    let (rows, rest) = bytes.as_chunks::<8>();
    assert!(rest.is_empty(), "a tick lane is whole 8-byte rows");
    rows
}

fn tick(r: &[u8; 8]) -> u64 {
    u64::from_le_bytes(*r)
}

// ── Probe 1: the test-side witness ─────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TickWitness {
    lane: u32,
    version: u64,
    n_rows: u32,
    digest: u64,
}

#[derive(Debug, PartialEq, Eq)]
enum Refused {
    NotSorted { first_inversion_at: usize },
    TooManyRows,
    Lane { witnessed: u32, lane: u32 },
    Version { witnessed: u64, lane: u64 },
    Rows { witnessed: u32, lane: u32 },
    Digest,
    StopBeforeStart,
}

/// Same algorithm as `ordered_lane::digest_of`, over the stored LE bytes.
fn digest(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// A borrowed, sealed tick lane: the bytes, the lane's identity and the Lance
/// version it was sealed at. Nothing is owned or copied.
#[derive(Clone, Copy)]
struct TickLane<'a> {
    bytes: &'a [u8],
    lane: u32,
    version: u64,
}

impl<'a> TickLane<'a> {
    fn rows(&self) -> &'a [[u8; 8]] {
        rows_of(self.bytes)
    }

    /// Attest in place: refuse an unordered lane, else mint the witness.
    fn attest(&self) -> Result<TickWitness, Refused> {
        let rows = self.rows();
        let n_rows = u32::try_from(rows.len()).map_err(|_| Refused::TooManyRows)?;
        if let Some(i) = rows.windows(2).position(|w| tick(&w[0]) > tick(&w[1])) {
            return Err(Refused::NotSorted {
                first_inversion_at: i + 1,
            });
        }
        Ok(TickWitness {
            lane: self.lane,
            version: self.version,
            n_rows,
            digest: digest(self.bytes),
        })
    }

    /// The witness must name THIS lane, at THIS version, with THIS content.
    /// O(n): a borrowed lane holds no sealed copy of its own witness, so the
    /// digest is recomputed (that pass is the witness-validation cost).
    fn validate(&self, w: &TickWitness) -> Result<(), Refused> {
        if w.lane != self.lane {
            return Err(Refused::Lane {
                witnessed: w.lane,
                lane: self.lane,
            });
        }
        if w.version != self.version {
            return Err(Refused::Version {
                witnessed: w.version,
                lane: self.version,
            });
        }
        let n = self.rows().len() as u32;
        if w.n_rows != n {
            return Err(Refused::Rows {
                witnessed: w.n_rows,
                lane: n,
            });
        }
        if w.digest != digest(self.bytes) {
            return Err(Refused::Digest);
        }
        Ok(())
    }

    /// `[start, stop)` in ticks → `[lo, hi)` in rows: two witnessed seeks,
    /// the second starting from the first answer.
    fn bound(&self, w: &TickWitness, start: u64, stop: u64) -> Result<(u32, u32), Refused> {
        self.validate(w)?;
        if stop < start {
            return Err(Refused::StopBeforeStart);
        }
        let rows = self.rows();
        let lo = gallop_partition_point(rows, 0, |r| tick(r) < start);
        let hi = gallop_partition_point(rows, lo, |r| tick(r) < stop);
        Ok((lo as u32, hi as u32))
    }
}

/// 1573 observations (three 512-row tiles plus a ragged 37) every 37 s from
/// `D0 + 9 h`, every tenth repeating its predecessor's tick (equal
/// timestamps), never decreasing.
fn observation_ticks() -> Vec<u64> {
    let mut t = D0 + 9 * HOUR;
    (0..3 * 512 + 37)
        .map(|i| {
            if i % 10 != 9 {
                t += 37 * SEC;
            }
            t
        })
        .collect()
}

fn range_program(lo: u32, hi: u32) -> Program {
    Program::new(
        vec![MaskOp::Pred {
            pred: Pred::Range { lo, hi },
            under: None,
            dst: 0,
        }],
        Terminal::Count {
            mask: Operand::Scratch(0),
        },
    )
}

/// Executor and reference both run; they must agree.
fn run(p: &Program, planes: &Planes<'_>) -> Value {
    let mut s = Scratch::for_program(p, planes.n_rows).expect("addressable");
    let got = execute_into(p, planes, &Foreign::NONE, &mut s, Out::None);
    let want = reference_execute_into(p, planes, &Foreign::NONE, Out::None);
    assert_eq!(got, want, "executor vs reference");
    got.expect("program runs")
}

fn count_in(rows: &[[u8; 8]], start: u64, stop: u64) -> usize {
    rows.iter()
        .filter(|r| (start..stop).contains(&tick(r)))
        .count()
}

/// FAILS IF the witnessed bound, lowered to `Pred::Range`, selects a different
/// number of rows than a fold over the ticks, for windows that start and stop
/// exactly on a repeated tick, cover one 5-minute grain, a calendar day, the
/// time before the data, and the time after it.
#[test]
fn p1_witnessed_bound_lowers_to_range_and_equals_the_tick_fold() {
    let bytes = lane_bytes(observation_ticks());
    let lane = TickLane {
        bytes: &bytes,
        lane: 1,
        version: 100,
    };
    let w = lane.attest().expect("sorted lane attests");
    let rows = lane.rows();
    let n = rows.len();
    let planes = Planes {
        n_rows: n,
        masks: &[],
        lanes: &[],
    };
    // Row 99 repeats row 98's tick: a window starting there must include both.
    assert_eq!(tick(&rows[98]), tick(&rows[99]));
    let windows = [
        (tick(&rows[99]), tick(&rows[199])),
        (D0 + 10 * HOUR, D0 + 10 * HOUR + 5 * MIN),
        (D0, D0 + DAY),
        (D0, D0 + 9 * HOUR),
        (D0 + DAY, D0 + 2 * DAY),
    ];
    let mut informative = 0;
    for (start, stop) in windows {
        let (lo, hi) = lane.bound(&w, start, stop).expect("valid witness");
        let want = count_in(rows, start, stop);
        assert_eq!(
            run(&range_program(lo, hi), &planes),
            Value::Count(want),
            "[{start}, {stop})"
        );
        assert_eq!((hi - lo) as usize, want);
        if want > 0 && want < n {
            informative += 1;
        }
    }
    assert!(informative >= 2, "the windows must actually cut the lane");
}

/// FAILS IF a lane with one inversion is attested.
#[test]
fn p1_an_unordered_lane_gets_no_witness() {
    let mut ticks = observation_ticks();
    ticks.swap(500, 900);
    let bytes = lane_bytes(ticks);
    let lane = TickLane {
        bytes: &bytes,
        lane: 1,
        version: 100,
    };
    assert_eq!(
        lane.attest(),
        Err(Refused::NotSorted {
            first_inversion_at: 501
        })
    );
}

/// FAILS IF a witness survives compaction (new version, same bytes), an
/// append (new row count), or a rewrite that keeps the lane sorted and the
/// row count equal (new content).
#[test]
fn p1_a_stale_witness_is_refused_before_any_seek() {
    let ticks = observation_ticks();
    let bytes = lane_bytes(ticks.iter().copied());
    let sealed = TickLane {
        bytes: &bytes,
        lane: 1,
        version: 100,
    };
    let w = sealed.attest().unwrap();

    let compacted = TickLane {
        version: 101,
        ..sealed
    };
    assert_eq!(
        compacted.bound(&w, D0, D0 + DAY),
        Err(Refused::Version {
            witnessed: 100,
            lane: 101
        })
    );

    let mut grown = ticks.clone();
    grown.push(*ticks.last().unwrap() + SEC);
    let grown_bytes = lane_bytes(grown);
    let appended = TickLane {
        bytes: &grown_bytes,
        ..sealed
    };
    assert!(matches!(
        appended.bound(&w, D0, D0 + DAY),
        Err(Refused::Rows { .. })
    ));

    let mut rewritten = ticks;
    rewritten[700] += 1; // still sorted: 37 s gaps
    let rewritten_bytes = lane_bytes(rewritten);
    let changed = TickLane {
        bytes: &rewritten_bytes,
        ..sealed
    };
    assert!(
        changed.attest().is_ok(),
        "the rewrite keeps the lane sorted"
    );
    assert_eq!(changed.bound(&w, D0, D0 + DAY), Err(Refused::Digest));

    // Silence twin: the original lane still accepts its own witness.
    assert!(sealed.bound(&w, D0, D0 + DAY).is_ok());
}

/// FAILS IF lane identity is decoration: an event-time lane and a revision
/// lane with identical bytes in one version agree on version, row count and
/// digest, so only the lane id keeps one's witness off the other.
#[test]
fn p1_lane_identity_is_load_bearing() {
    let bytes = lane_bytes(observation_ticks());
    let event_time = TickLane {
        bytes: &bytes,
        lane: 1,
        version: 100,
    };
    let revision_time = TickLane {
        lane: 2,
        ..event_time
    };
    let w_event = event_time.attest().unwrap();
    let w_revision = revision_time.attest().unwrap();
    assert_eq!(
        (w_event.version, w_event.n_rows, w_event.digest),
        (w_revision.version, w_revision.n_rows, w_revision.digest),
        "without the lane id the two witnesses are interchangeable"
    );
    assert_eq!(
        revision_time.bound(&w_event, D0, D0 + DAY),
        Err(Refused::Lane {
            witnessed: 1,
            lane: 2
        })
    );
}

/// FAILS IF an empty window selects anything, or a reversed window is
/// answered instead of refused.
#[test]
fn p1_empty_and_reversed_windows() {
    let bytes = lane_bytes(observation_ticks());
    let lane = TickLane {
        bytes: &bytes,
        lane: 1,
        version: 100,
    };
    let w = lane.attest().unwrap();
    let n = lane.rows().len();
    let planes = Planes {
        n_rows: n,
        masks: &[],
        lanes: &[],
    };
    let at = tick(&lane.rows()[300]);
    let (lo, hi) = lane.bound(&w, at, at).unwrap();
    assert_eq!(lo, hi);
    assert_eq!(run(&range_program(lo, hi), &planes), Value::Count(0));
    assert_eq!(lane.bound(&w, at + 1, at), Err(Refused::StopBeforeStart));
}

/// FAILS IF two owners reporting at identical ticks are not separated: the
/// window's rows split per owner by `EqU32` gated by the range, and the two
/// counts add to the window's count.
#[test]
fn p1_owners_sharing_ticks_split_inside_the_range() {
    // Two owners report at the same instants; the lane is sorted by tick.
    let base = observation_ticks();
    let ticks: Vec<u64> = base.iter().flat_map(|&t| [t, t]).collect();
    let owners: Vec<u32> = (0..ticks.len()).map(|i| 7 + (i % 2) as u32).collect();
    let bytes = lane_bytes(ticks.iter().copied());
    let lane = TickLane {
        bytes: &bytes,
        lane: 1,
        version: 100,
    };
    let w = lane.attest().unwrap();
    let (start, stop) = (D0 + 10 * HOUR, D0 + 11 * HOUR);
    let (lo, hi) = lane.bound(&w, start, stop).unwrap();
    let lanes = [LaneRef::U32(&owners)];
    let planes = Planes {
        n_rows: ticks.len(),
        masks: &[],
        lanes: &lanes,
    };
    let per_owner = |o: u32| {
        let p = Program::new(
            vec![
                MaskOp::Pred {
                    pred: Pred::Range { lo, hi },
                    under: None,
                    dst: 0,
                },
                MaskOp::Pred {
                    pred: Pred::EqU32 { lane: 0, v: o },
                    under: Some(Operand::Scratch(0)),
                    dst: 1,
                },
            ],
            Terminal::Count {
                mask: Operand::Scratch(1),
            },
        );
        match run(&p, &planes) {
            Value::Count(c) => c,
            v => panic!("{v:?}"),
        }
    };
    let window = count_in(lane.rows(), start, stop);
    assert!(window > 0 && window < ticks.len());
    assert_eq!(per_owner(7), window / 2);
    assert_eq!(per_owner(8), window / 2);
    assert_eq!(per_owner(7) + per_owner(8), window);
}

// ── Probe 2: exact sums and durations ──────────────────────────────────────

/// One 32-bit half: `Σ u32_le(bytes[first + 8 i ..])` over the masked rows of
/// `extent`, through `Terminal::MaskedStridedGroupSum`. `extra` lanes are
/// numbered from 1 in `ops`. A whole-population run is also checked against
/// the reference.
fn half_sum(
    bytes: &[u8],
    first: usize,
    records: usize,
    extra: &[LaneRef<'_>],
    ops: &[MaskOp],
    mask: Operand,
    extent: Range<usize>,
) -> i64 {
    let mut lanes = vec![LaneRef::Strided(StridedRef {
        bytes,
        first_offset: first,
        stride: 8,
        records,
    })];
    lanes.extend_from_slice(extra);
    let planes = Planes {
        n_rows: records,
        masks: &[],
        lanes: &lanes,
    };
    let p = Program::new(
        ops.to_vec(),
        Terminal::MaskedStridedGroupSum {
            mask,
            lane: 0,
            groups: 1,
            group_bytes: 4,
        },
    );
    let mut s = Scratch::for_program(&p, records).expect("addressable");
    let got = execute_extent(
        &p,
        &planes,
        &Foreign::NONE,
        &mut s,
        Out::None,
        extent.clone(),
    );
    if extent == (0..records) {
        assert_eq!(
            got,
            reference_execute_into(&p, &planes, &Foreign::NONE, Out::None),
            "executor vs reference"
        );
    }
    match got {
        Ok(Value::StridedSum(Some(v))) => v,
        other => panic!("strided sum: {other:?}"),
    }
}

/// Exact unsigned 64-bit sum: high halves × 2^32 + low halves, in i128.
fn exact_sum(
    bytes: &[u8],
    first: usize,
    records: usize,
    extra: &[LaneRef<'_>],
    ops: &[MaskOp],
    mask: Operand,
    extent: Range<usize>,
) -> i128 {
    let lo = half_sum(bytes, first, records, extra, ops, mask, extent.clone());
    let hi = half_sum(bytes, first + 4, records, extra, ops, mask, extent);
    (i128::from(hi) << 32) + i128::from(lo)
}

fn all_rows(n: usize) -> [MaskOp; 1] {
    [MaskOp::Pred {
        pred: Pred::Range {
            lo: 0,
            hi: n as u32,
        },
        under: None,
        dst: 0,
    }]
}

/// FAILS IF the split sum differs from an i128 fold, or if a plain i64 sum of
/// these ticks would NOT overflow (then the split proves nothing). Also over a
/// witnessed window.
#[test]
fn p2_split_sum_is_exact_where_a_plain_i64_sum_overflows() {
    let ticks = observation_ticks();
    let bytes = lane_bytes(ticks.iter().copied());
    let n = ticks.len();
    let want: i128 = ticks.iter().map(|&t| i128::from(t)).sum();
    let plain = ticks
        .iter()
        .try_fold(0i64, |a, &t| a.checked_add(i64::try_from(t).ok()?));
    assert_eq!(plain, None, "a plain i64 sum of real ticks must overflow");
    let got = exact_sum(&bytes, 0, n, &[], &all_rows(n), Operand::Scratch(0), 0..n);
    assert_eq!(got, want);

    let lane = TickLane {
        bytes: &bytes,
        lane: 1,
        version: 100,
    };
    let w = lane.attest().unwrap();
    let (start, stop) = (D0 + 10 * HOUR, D0 + 12 * HOUR);
    let (lo, hi) = lane.bound(&w, start, stop).unwrap();
    let window_want: i128 = ticks
        .iter()
        .filter(|t| (start..stop).contains(*t))
        .map(|&t| i128::from(t))
        .sum();
    let ops = [MaskOp::Pred {
        pred: Pred::Range { lo, hi },
        under: None,
        dst: 0,
    }];
    let got = exact_sum(&bytes, 0, n, &[], &ops, Operand::Scratch(0), 0..n);
    assert_eq!(got, window_want);
    assert!(window_want > 0 && window_want < want);
}

/// FAILS IF the halves are read signed: values at and above 2^63 must sum as
/// unsigned, and a signed reading must give a different total.
#[test]
fn p2_the_split_sum_is_unsigned() {
    let ticks: Vec<u64> = (0..200u64)
        .map(|i| {
            if i % 2 == 0 {
                (1 << 63) + i
            } else {
                u64::MAX - i
            }
        })
        .collect();
    let bytes = lane_bytes(ticks.iter().copied());
    let n = ticks.len();
    let unsigned: i128 = ticks.iter().map(|&t| i128::from(t)).sum();
    let signed: i128 = ticks.iter().map(|&t| i128::from(t as i64)).sum();
    assert_ne!(unsigned, signed, "the fixture must separate the readings");
    let got = exact_sum(&bytes, 0, n, &[], &all_rows(n), Operand::Scratch(0), 0..n);
    assert_eq!(got, unsigned);
}

/// FAILS IF a stride-8 view one byte short is accepted.
#[test]
fn p2_a_short_stride_8_view_is_refused() {
    let bytes = lane_bytes(observation_ticks());
    let n = bytes.len() / 8;
    let short = &bytes[..bytes.len() - 1];
    let lanes = [LaneRef::Strided(StridedRef {
        bytes: short,
        first_offset: 4,
        stride: 8,
        records: n,
    })];
    let planes = Planes {
        n_rows: n,
        masks: &[],
        lanes: &lanes,
    };
    let p = Program::new(
        all_rows(n).to_vec(),
        Terminal::MaskedStridedGroupSum {
            mask: Operand::Scratch(0),
            lane: 0,
            groups: 1,
            group_bytes: 4,
        },
    );
    let mut s = Scratch::for_program(&p, n).unwrap();
    let want = Err(ExecError::StridedOutOfBounds {
        lane: 0,
        need: 4 + (n - 1) * 8 + 4,
        have: short.len(),
    });
    assert_eq!(
        execute_into(&p, &planes, &Foreign::NONE, &mut s, Out::None),
        want
    );
    assert_eq!(
        reference_execute_into(&p, &planes, &Foreign::NONE, Out::None),
        want
    );
}

const UP: u8 = 1;
const DOWN: u8 = 2;

/// Time spent in `state` by the observations in `rows` (one owner's rows,
/// in tick order), up to `frame_stop`, in exact ticks.
///
/// Transitions come from two shifted views of the state lane: pair `j` is
/// rows `(j, j+1)`; entry = `cur == s ∧ prev != s`, exit = `prev == s ∧ cur
/// != s`, both timed by row `j+1`'s tick (the tick view at `+8`). Restricting
/// execution to the extent `rows.start .. rows.end - 1` keeps every pair
/// inside the owner. The owner's first row opens an interval at its own tick
/// and its last row closes at `frame_stop`: two positional reads.
fn time_in(bytes: &[u8], state: &[u8], s: u8, rows: Range<usize>, frame_stop: u64) -> i128 {
    let n = state.len();
    let pairs = n - 1;
    let extra = [LaneRef::U8(&state[1..]), LaneRef::U8(&state[..n - 1])];
    let ops = [
        MaskOp::Pred {
            pred: Pred::EqU8 { lane: 1, v: s },
            under: None,
            dst: 0,
        },
        MaskOp::Pred {
            pred: Pred::EqU8 { lane: 2, v: s },
            under: None,
            dst: 1,
        },
        MaskOp::AndNot {
            a: Operand::Scratch(0),
            b: Operand::Scratch(1),
            dst: 2,
        },
        MaskOp::AndNot {
            a: Operand::Scratch(1),
            b: Operand::Scratch(0),
            dst: 3,
        },
    ];
    let extent = rows.start..rows.end - 1;
    let entries = exact_sum(
        bytes,
        8,
        pairs,
        &extra,
        &ops,
        Operand::Scratch(2),
        extent.clone(),
    );
    let exits = exact_sum(bytes, 8, pairs, &extra, &ops, Operand::Scratch(3), extent);
    let ticks = rows_of(bytes);
    let mut d = exits - entries;
    if state[rows.start] == s {
        d -= i128::from(tick(&ticks[rows.start]));
    }
    if state[rows.end - 1] == s {
        d += i128::from(frame_stop);
    }
    d
}

fn at(h: u64, m: u64) -> u64 {
    D0 + h * HOUR + m * MIN
}

/// The R0 fixture: 09:00 UP, 09:15 DOWN, 09:30 UP, frame [09:00, 10:00).
/// FAILS IF DOWN is not exactly 15 min and UP exactly 45 min in ticks, or the
/// two do not add up to the frame.
#[test]
fn p2_duration_of_the_r0_outage_is_exact() {
    let bytes = lane_bytes([at(9, 0), at(9, 15), at(9, 30)]);
    let state = [UP, DOWN, UP];
    let stop = at(10, 0);
    let down = time_in(&bytes, &state, DOWN, 0..3, stop);
    let up = time_in(&bytes, &state, UP, 0..3, stop);
    assert_eq!(down, i128::from(15 * MIN));
    assert_eq!(up, i128::from(45 * MIN));
    assert_eq!(down + up, i128::from(stop - at(9, 0)));
}

/// FAILS IF an interval still open at the frame end is not closed at
/// `frame_stop`, or a zero-length flap (DOWN and UP at one tick) adds time.
#[test]
fn p2_open_end_and_equal_ticks() {
    let stop = at(10, 0);

    let open = lane_bytes([at(9, 0), at(9, 45)]);
    assert_eq!(
        time_in(&open, &[UP, DOWN], DOWN, 0..2, stop),
        i128::from(15 * MIN)
    );

    let flap = lane_bytes([at(9, 0), at(9, 10), at(9, 10), at(9, 20), at(9, 40)]);
    let flap_state = [UP, DOWN, UP, DOWN, UP];
    let down = time_in(&flap, &flap_state, DOWN, 0..5, stop);
    let up = time_in(&flap, &flap_state, UP, 0..5, stop);
    assert_eq!(down, i128::from(20 * MIN), "the 09:10 flap adds nothing");
    assert_eq!(down + up, i128::from(stop - at(9, 0)));
}

/// Two owners in one lane sorted by (owner, tick), reporting at the same
/// instants. A: 09:00 UP, 09:45 DOWN (open to 10:00). B: 09:00 DOWN, 09:30 UP.
/// Owner extents come from a seek on the owner lane.
/// FAILS IF per-owner DOWN is not 15 and 30 min, or if running the whole lane
/// as one trajectory gives the right total (then the extents prove nothing).
#[test]
fn p2_owners_sharing_ticks_are_folded_per_owner_extent() {
    let ticks = [at(9, 0), at(9, 45), at(9, 0), at(9, 30)];
    let owners: [u32; 4] = [7, 7, 8, 8];
    let state = [UP, DOWN, DOWN, UP];
    let bytes = lane_bytes(ticks);
    let stop = at(10, 0);
    let b0 = gallop_partition_point(&owners, 0, |&o| o < 8);
    assert_eq!(b0, 2);
    let a = time_in(&bytes, &state, DOWN, 0..b0, stop);
    let b = time_in(&bytes, &state, DOWN, b0..4, stop);
    assert_eq!(a, i128::from(15 * MIN));
    assert_eq!(b, i128::from(30 * MIN));
    let whole = time_in(&bytes, &state, DOWN, 0..4, stop);
    assert_ne!(whole, a + b, "one trajectory across owners must be wrong");
}
