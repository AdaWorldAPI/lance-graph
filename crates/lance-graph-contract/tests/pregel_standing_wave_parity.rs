//! W1 parity witness (EXO-585): the multipass standing wave in
//! `witness_fabric` against an independent synchronous Pregel oracle, over one
//! full 64k tile of `NodeRow`s.
//!
//! The correspondence under test:
//!
//! | Pregel | `witness_fabric` |
//! |---|---|
//! | vertex | a row (absolute stream position) |
//! | edge / message target | the row's locus offset, `next = pos + off` |
//! | superstep `s` | hop budget `s` |
//! | vote to halt | the chain reaches a row whose locus is unbound (`Causal`) |
//! | continuation | the chain leaves the ±8 horizon of the focal row (`Escalate`) |
//!
//! The oracle never calls `witness_fabric`. It holds one pointer per row and
//! advances EVERY running row in the same superstep, reading the target row's
//! register in place (co-addressed: the pointer is a row position, no gather
//! table), writing into a separate next-state buffer, and halting a row when it
//! terminates or exits. After `P` supersteps: terminated → `Causal`, exited or
//! still running → `Escalate`, unbound focal → `Unbound`.
//!
//! Both production twins are checked on every row: the zero-copy lens
//! (`standing_wave_grounded_lens`, the whole tile) and the gathered form
//! (`standing_wave_grounded`, a ±8 window per row).

use lance_graph_contract::canonical_node::{EdgeBlock, NodeGuid, NodeRow};
use lance_graph_contract::causal_witness::{CausalWitnessFacet, Locus};
use lance_graph_contract::witness_fabric::{
    standing_wave_grounded, standing_wave_grounded_lens, WaveGrounding, WitnessLens,
};

const TILE: usize = 65_536;
const LOCUS: Locus = Locus::Kausal;
const MAX_PASSES: u8 = 6;

fn lcg(s: &mut u64) -> u64 {
    *s = s
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *s >> 33
}

/// The locus offset of each row: about 30 % unbound, the rest uniform in
/// `[-8, 7] \ {0}`. A second, unrelated locus is filled too, so a reader that
/// confuses loci is caught.
fn offsets(seed: u64) -> Vec<i8> {
    let mut s = seed;
    (0..TILE)
        .map(|_| {
            if lcg(&mut s) % 10 < 3 {
                0
            } else {
                loop {
                    let v = (lcg(&mut s) % 16) as i8 - 8;
                    if v != 0 {
                        break v;
                    }
                }
            }
        })
        .collect()
}

fn tile(off: &[i8]) -> Vec<NodeRow> {
    let mut s = 0xD15C_u64;
    off.iter()
        .enumerate()
        .map(|(i, &o)| {
            let mut row = NodeRow {
                key: NodeGuid::local(i as u32 + 1),
                edges: EdgeBlock::default(),
                value: [0u8; 480],
            };
            let other = (lcg(&mut s) % 15) as i8 - 7;
            let f = CausalWitnessFacet::ZERO
                .with(LOCUS, o)
                .with(Locus::Antecedent, other);
            WitnessLens::write_register(&mut row, &f);
            row
        })
        .collect()
}

/// Faults injected into the ORACLE, to show the parity check can fail.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Fault {
    None,
    /// Horizon measured from the current row instead of the focal row.
    HorizonFromCurrent,
    /// One superstep fewer than the budget.
    OneStepShort,
    /// An exit counts as a terminal (vote to halt) instead of a continuation.
    ExitHalts,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Unbound,
    Running,
    Terminal,
    Exited,
}

/// Synchronous Pregel over every row at once. `reg(pos)` reads the locus
/// offset of the row at `pos` in place.
fn oracle(off: &[i8], passes: u8, fault: Fault) -> Vec<WaveGrounding> {
    let n = off.len();
    let mut cur: Vec<usize> = (0..n).collect();
    let mut state: Vec<State> = off
        .iter()
        .map(|&o| {
            if o == 0 {
                State::Unbound
            } else {
                State::Running
            }
        })
        .collect();
    let steps = if fault == Fault::OneStepShort {
        passes.saturating_sub(1)
    } else {
        passes
    };
    for _ in 0..steps {
        let mut next_cur = cur.clone();
        let mut next_state = state.clone();
        for r in 0..n {
            if state[r] != State::Running {
                continue;
            }
            let here = cur[r];
            let target = here as isize + off[here] as isize;
            let anchor = if fault == Fault::HorizonFromCurrent {
                here as isize
            } else {
                r as isize
            };
            let rel = target - anchor;
            if !(-8..=7).contains(&rel) || target < 0 || target as usize >= n {
                next_state[r] = State::Exited;
            } else if off[target as usize] == 0 {
                next_state[r] = State::Terminal;
            } else {
                next_cur[r] = target as usize;
            }
        }
        cur = next_cur;
        state = next_state;
    }
    state
        .iter()
        .map(|s| match s {
            State::Unbound => WaveGrounding::Unbound,
            State::Terminal => WaveGrounding::Causal,
            State::Exited if fault == Fault::ExitHalts => WaveGrounding::Causal,
            State::Exited | State::Running => WaveGrounding::Escalate,
        })
        .collect()
}

fn lens_verdicts(rows: &[NodeRow], passes: u8) -> Vec<WaveGrounding> {
    let lens = WitnessLens::new(rows);
    (0..rows.len())
        .map(|r| standing_wave_grounded_lens(r, &lens, |_| true, LOCUS, passes))
        .collect()
}

fn gathered_verdict(rows: &[NodeRow], r: usize, passes: u8) -> WaveGrounding {
    let lens = WitnessLens::new(rows);
    let lo = r.saturating_sub(8);
    let hi = (r + 8).min(rows.len());
    let window: Vec<(usize, CausalWitnessFacet)> =
        (lo..hi).map(|p| (p, *lens.at(p).unwrap())).collect();
    standing_wave_grounded(r - lo, &window, LOCUS, passes)
}

fn mismatches(a: &[WaveGrounding], b: &[WaveGrounding]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x != y).count()
}

#[test]
fn every_row_of_a_64k_tile_matches_the_pregel_oracle_at_every_budget() {
    let off = offsets(0x5EED);
    let rows = tile(&off);
    assert_eq!(rows.len(), TILE);
    for passes in 1..=MAX_PASSES {
        let want = oracle(&off, passes, Fault::None);
        let got = lens_verdicts(&rows, passes);
        assert_eq!(mismatches(&want, &got), 0, "lens twin, passes = {passes}");
        // Anti-vacuity: all three verdicts occur in force.
        let count = |v| got.iter().filter(|&&g| g == v).count();
        let (c, e, u) = (
            count(WaveGrounding::Causal),
            count(WaveGrounding::Escalate),
            count(WaveGrounding::Unbound),
        );
        assert!(
            c > 1_000 && e > 1_000 && u > 1_000,
            "passes {passes}: causal {c}, escalate {e}, unbound {u}"
        );
    }
}

#[test]
fn the_gathered_twin_agrees_on_every_row() {
    let off = offsets(0x5EED);
    let rows = tile(&off);
    for passes in [1u8, 3, 6] {
        let want = oracle(&off, passes, Fault::None);
        let got: Vec<WaveGrounding> = (0..rows.len())
            .map(|r| gathered_verdict(&rows, r, passes))
            .collect();
        assert_eq!(
            mismatches(&want, &got),
            0,
            "gathered twin, passes = {passes}"
        );
    }
}

#[test]
fn extra_supersteps_resolve_rows_that_one_superstep_cannot() {
    // The multipass is exercised: rows move from Escalate to Causal as the
    // budget grows, and once Causal they stay Causal (monotone convergence).
    let off = offsets(0x5EED);
    let rows = tile(&off);
    let v1 = lens_verdicts(&rows, 1);
    let v6 = lens_verdicts(&rows, MAX_PASSES);
    let promoted = v1
        .iter()
        .zip(&v6)
        .filter(|(a, b)| **a == WaveGrounding::Escalate && **b == WaveGrounding::Causal)
        .count();
    let demoted = v1
        .iter()
        .zip(&v6)
        .filter(|(a, b)| **a == WaveGrounding::Causal && **b != WaveGrounding::Causal)
        .count();
    assert!(promoted > 1_000, "promoted {promoted}");
    assert_eq!(demoted, 0);
}

#[test]
fn each_injected_oracle_fault_breaks_parity() {
    let off = offsets(0x5EED);
    let rows = tile(&off);
    let got = lens_verdicts(&rows, 4);
    for fault in [
        Fault::HorizonFromCurrent,
        Fault::OneStepShort,
        Fault::ExitHalts,
    ] {
        let bad = oracle(&off, 4, fault);
        assert!(mismatches(&bad, &got) > 100, "fault did not fire");
    }
}

/// Reported, not gated: per-row cost of the lens twin and of the oracle over
/// the 64k tile. Run with `--release -- --ignored --nocapture`.
#[test]
#[ignore]
fn report_cost_per_row() {
    let off = offsets(0x5EED);
    let rows = tile(&off);
    let passes = 4;
    assert_eq!(
        mismatches(
            &oracle(&off, passes, Fault::None),
            &lens_verdicts(&rows, passes)
        ),
        0
    );
    let reps = 20u32;
    let lens = WitnessLens::new(&rows);
    let t = std::time::Instant::now();
    let mut causal = 0usize;
    for _ in 0..reps {
        for r in 0..rows.len() {
            if standing_wave_grounded_lens(r, &lens, |_| true, LOCUS, passes)
                == WaveGrounding::Causal
            {
                causal += 1;
            }
        }
    }
    let lens_ns = t.elapsed().as_nanos() as f64 / f64::from(reps) / TILE as f64;
    std::hint::black_box(causal);
    let t = std::time::Instant::now();
    for _ in 0..reps {
        std::hint::black_box(oracle(&off, passes, Fault::None));
    }
    let oracle_ns = t.elapsed().as_nanos() as f64 / f64::from(reps) / TILE as f64;
    println!(
        "64k tile, passes={passes}: lens standing wave {lens_ns:.1} ns/row, \
         synchronous oracle {oracle_ns:.1} ns/row"
    );
}
