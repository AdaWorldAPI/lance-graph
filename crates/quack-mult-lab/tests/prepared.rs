//! QUACK-02b: prepared-plan witnesses (brief §4 arms 8–12, §7).
//!
//! Deterministic, no clocks: the prepared production path must answer
//! byte-identically to the one-shot path and to the scalar oracle, under a
//! changed predicate operand, under changed presence, under historical
//! replay, and across shared bindings.

use lance_graph_mask_risc::{
    execute_compiled, execute_into, CompiledProgram, Foreign, LaneRef, Out, Planes, Program,
    Scratch,
};
use lance_graph_quack::{lower, Agg, Cmp, Col, Filter, GroupAddr, GroupAgg, Mask, Query};
use quack_mult_lab::Gen;

const ROWS: usize = 2_048;
const COORDS: usize = 256;

fn guarded_count_program(v: u32) -> Program {
    let q = Query {
        filter: Filter::and([Filter::plane(Mask(0)), Filter::cmp(Col(1), Cmp::EqU32(v))]),
        agg: Agg::GroupReduce {
            key: GroupAddr::Local(Col(0)),
            agg: GroupAgg::Count,
        },
    };
    lower(&q).expect("lower")
}

fn oracle(x: &[u32], y: &[u32], live: &[u64], v: u32) -> Vec<i64> {
    let mut want = vec![0i64; COORDS];
    for i in 0..x.len() {
        if live[i / 64] >> (i % 64) & 1 == 1 && y[i] == v {
            want[x[i] as usize] += 1;
        }
    }
    want
}

struct Fixture {
    x: Vec<u32>,
    y: Vec<u32>,
    live: Vec<u64>,
    live_alt: Vec<u64>,
}

impl Fixture {
    fn seeded(seed: u64) -> Self {
        let mut g = Gen::new(seed);
        let x = (0..ROWS).map(|_| g.below(COORDS as u32)).collect();
        let y = (0..ROWS).map(|_| g.below(COORDS as u32)).collect();
        let live = (0..ROWS / 64).map(|_| g.below(u32::MAX) as u64).collect();
        let live_alt = (0..ROWS / 64).map(|_| g.below(u32::MAX) as u64).collect();
        Fixture {
            x,
            y,
            live,
            live_alt,
        }
    }
}

fn run_oneshot(f: &Fixture, live: &[u64], v: u32) -> Vec<i64> {
    let p = guarded_count_program(v);
    let lanes = [LaneRef::U32(&f.x), LaneRef::U32(&f.y)];
    let masks: [&[u64]; 1] = [live];
    let planes = Planes {
        n_rows: ROWS,
        masks: &masks,
        lanes: &lanes,
    };
    let mut sink = vec![0i64; COORDS];
    let mut sc = Scratch::for_program(&p, ROWS).expect("scratch");
    execute_into(&p, &planes, &Foreign::NONE, &mut sc, Out::I64(&mut sink)).expect("execute");
    sink
}

fn run_prepared(prep: &CompiledProgram, f: &Fixture, live: &[u64], arena: &mut [u64]) -> Vec<i64> {
    let lanes = [LaneRef::U32(&f.x), LaneRef::U32(&f.y)];
    let masks: [&[u64]; 1] = [live];
    let planes = Planes {
        n_rows: ROWS,
        masks: &masks,
        lanes: &lanes,
    };
    let mut sink = vec![0i64; COORDS];
    let mut sc = Scratch::over_for_program(arena, prep.program(), ROWS).expect("carve");
    execute_compiled(
        &prep.compiled(),
        &planes,
        &Foreign::NONE,
        &mut sc,
        Out::I64(&mut sink),
        0..ROWS,
    )
    .expect("execute");
    sink
}

#[test]
fn prepared_is_oneshot_is_oracle_across_operands() {
    let f = Fixture::seeded(0x99ED);
    let mut arena = vec![0u64; 16 * 1024];
    for v in [0u32, 1, 42, 255] {
        let want = oracle(&f.x, &f.y, &f.live, v);
        let prep = CompiledProgram::new(guarded_count_program(v));
        assert_eq!(run_oneshot(&f, &f.live, v), want, "oneshot v={v}");
        assert_eq!(
            run_prepared(&prep, &f, &f.live, &mut arena),
            want,
            "prepared v={v}"
        );
    }
}

#[test]
fn changed_presence_needs_no_reprepare() {
    let f = Fixture::seeded(0xC9A6);
    let prep = CompiledProgram::new(guarded_count_program(42));
    let mut arena = vec![0u64; 16 * 1024];
    // The SAME prepared program answers both presence worlds exactly.
    assert_eq!(
        run_prepared(&prep, &f, &f.live, &mut arena),
        oracle(&f.x, &f.y, &f.live, 42)
    );
    assert_eq!(
        run_prepared(&prep, &f, &f.live_alt, &mut arena),
        oracle(&f.x, &f.y, &f.live_alt, 42)
    );
}

#[test]
fn historical_replay_answers_the_old_world() {
    let f = Fixture::seeded(0x9E9A);
    let prep = CompiledProgram::new(guarded_count_program(7));
    let mut arena = vec![0u64; 16 * 1024];
    // Snapshot the presence plane ("the sealed version"), mutate the live
    // one ("the advance"), then replay the prepared program against the
    // snapshot: the answer is the historical world's, byte-identical to a
    // fresh one-shot against the same snapshot.
    let snapshot = f.live.clone();
    let mut mutated = f.live.clone();
    // Flip the presence bit of a row that the predicate actually selects,
    // so the two worlds provably differ in the answer.
    let i = (0..ROWS)
        .find(|&i| f.y[i] == 7 && snapshot[i / 64] >> (i % 64) & 1 == 1)
        .expect("a selected row exists");
    mutated[i / 64] ^= 1u64 << (i % 64);
    assert_eq!(
        run_prepared(&prep, &f, &snapshot, &mut arena),
        run_oneshot(&f, &snapshot, 7),
        "replay ≡ one-shot over the snapshot"
    );
    assert_ne!(
        run_prepared(&prep, &f, &snapshot, &mut arena),
        run_prepared(&prep, &f, &mutated, &mut arena),
        "the mutated world genuinely differs (anti-vacuity)"
    );
}

#[test]
fn fused_equivalents_match_the_oracle_across_operands_and_planes() {
    // Codex review on #2450: the gap baseline must be the SAME computation.
    // Both fused forms (per-row and word-skipping) are the exact guarded
    // group-count the production program computes, asserted against the
    // oracle on both presence worlds and across operands.
    let f = Fixture::seeded(0xE911);
    for v in [0u32, 7, 42, 255] {
        for live in [&f.live, &f.live_alt] {
            let want = oracle(&f.x, &f.y, live, v);
            assert_eq!(
                quack_mult_lab::l1::group_count_fused(&f.x, &f.y, live, v, COORDS),
                want
            );
            assert_eq!(
                quack_mult_lab::l1::group_count_fused_words(&f.x, &f.y, live, v, COORDS),
                want
            );
        }
    }
}

#[test]
fn prepared_program_survives_arena_growth_and_reuse() {
    // CodeRabbit review on #2450: exercise the claim, don't label it. A
    // consumer keeps ONE arena, grown to the largest shape seen. Full
    // lifecycle: an EMPTY arena (carve refused) → grow until the carve
    // fits → execute → GROW once more, re-verify → REUSE the grown arena
    // for a SMALLER program shape (carving the front must leave the
    // excess untouched — Scratch::over's documented contract).
    let f = Fixture::seeded(0xAE51);
    let prep = CompiledProgram::new(guarded_count_program(99));
    let want = oracle(&f.x, &f.y, &f.live, 99);
    // A strictly smaller shape: the planes-only count (a scalar out, no
    // degree sink) — much less scratch than the guarded group-count.
    let small_q = Query {
        filter: Filter::plane(Mask(0)),
        agg: Agg::Count,
    };
    let small = CompiledProgram::new(lower(&small_q).expect("lower"));
    let live_count: usize = f.live.iter().map(|w| w.count_ones() as usize).sum();

    // 1. Growth: the arena starts EMPTY and is extended until the carve
    //    of the large program fits. Growth fixes ONLY an insufficient
    //    buffer — an unaddressable-slots error is a property of the program
    //    and is reported, not retried (CodeRabbit nitpick on #2451).
    let mut arena: Vec<u64> = Vec::new();
    let mut grows = 0u32;
    loop {
        match Scratch::over_for_program(&mut arena, prep.program(), ROWS) {
            Ok(_) => break,
            Err(lance_graph_mask_risc::ExecError::ScratchBufferTooSmall { .. }) => {
                arena.extend(std::iter::repeat_n(0u64, 1_024));
                grows += 1;
                assert!(grows < 65_536, "arena grows to fit");
            }
            Err(e) => panic!("carve failed for a reason growth cannot fix: {e:?}"),
        }
    }
    assert!(grows > 0, "the arena genuinely grew before the first carve");

    // 2. Same program after growth.
    assert_eq!(run_prepared(&prep, &f, &f.live, &mut arena), want);

    // 3. Grow once more; the same program still answers from the front.
    arena.extend(std::iter::repeat_n(0u64, 1_024));
    assert_eq!(run_prepared(&prep, &f, &f.live, &mut arena), want);

    // 4. Reuse the GROWN arena for the smaller shape — and pin the
    //    untouched-excess contract: everything PAST the smaller carve's
    //    required prefix must survive the carve AND the execution
    //    byte-identically (CodeRabbit nitpick on #2451). The exact prefix
    //    size is taken from the ScratchBufferTooSmall error itself.
    const SENTINEL: u64 = 0x5AFE_5AFE_5AFE_5AFE;
    let need = match Scratch::over_for_program(&mut [], small.program(), ROWS) {
        Err(lance_graph_mask_risc::ExecError::ScratchBufferTooSmall { need_words, .. }) => {
            need_words
        }
        // The planes-only count needs no scratch at all: an empty buffer
        // already carves, and the whole arena is excess.
        Ok(_) => 0,
        Err(e) => panic!("unexpected carve error probing the smaller shape: {e:?}"),
    };
    assert!(
        need <= arena.len(),
        "the grown arena fits the smaller carve"
    );
    for w in &mut arena[need..] {
        *w = SENTINEL;
    }
    let lanes = [LaneRef::U32(&f.x), LaneRef::U32(&f.y)];
    let masks: [&[u64]; 1] = [&f.live];
    let planes = Planes {
        n_rows: ROWS,
        masks: &masks,
        lanes: &lanes,
    };
    let mut sc = Scratch::over_for_program(&mut arena, small.program(), ROWS).expect("small carve");
    let got = execute_compiled(
        &small.compiled(),
        &planes,
        &Foreign::NONE,
        &mut sc,
        Out::None,
        0..ROWS,
    )
    .expect("small run");
    assert_eq!(
        got,
        lance_graph_mask_risc::Value::Count(live_count),
        "smaller shape reuses the grown arena"
    );
    // The carve is released before the arena is inspected: the excess past
    // the smaller prefix must still hold the sentinels, untouched.
    drop(sc);
    assert!(
        arena[need..].iter().all(|&w| w == SENTINEL),
        "the smaller carve left its excess untouched"
    );
    // ...and the large program still carves correctly afterwards.
    assert_eq!(run_prepared(&prep, &f, &f.live, &mut arena), want);
}
