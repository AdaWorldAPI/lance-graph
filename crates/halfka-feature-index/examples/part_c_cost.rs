//! Part C cost probe: per-stage cost of the NNUE -> ThoughtGit ranking path on
//! Stockfish's bench positions, with allocations per stage, then the cost of
//! verifying one candidate by `search(child, d)` for d = 0..=3. Release build
//! only; `REPS` (default 20) repeats each stage. Reported, not gated: the
//! verification search is out-of-fold work.
//!
//!   cargo run --release --example part_c_cost

mod common;

use common::{load_net, nnue_score, pieces, sibling};
use halfka_feature_index::accumulate::refresh;
use halfka_feature_index::rank::{Parent, Table, rank_and_branch};
use halfka_feature_index::{BLACK, WHITE};
use lance_graph_thought_git::slots::{Eviction, SlotPool};
use shakmaty::fen::Fen;
use shakmaty::{CastlingMode, Chess, Position};
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;
use stockfish_rs::eval::accumulator::Accumulator;
use stockfish_rs::eval::incremental::HalfKaAccumulator;
use stockfish_rs::eval::network_eval::{evaluate, evaluate_accumulator};
use stockfish_rs::search::search;

struct Counting;
static ALLOCS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        BYTES.fetch_add(l.size() as u64, Relaxed);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
}
#[global_allocator]
static A: Counting = Counting;

/// One position's legal moves, child positions and child piece lists.
type World = (Vec<shakmaty::Move>, Vec<Chess>, Vec<(usize, Vec<(u8, u8)>)>);

fn bench_fens() -> Vec<Chess> {
    let src = std::fs::read_to_string(sibling("Stockfish/src/benchmark.cpp")).unwrap();
    let start = src.find("Defaults = {").unwrap();
    let end = start + src[start..].find("};").unwrap();
    let mut chess960 = false;
    let mut out = Vec::new();
    for item in src[start..end].split('"').skip(1).step_by(2) {
        if item.starts_with("setoption name UCI_Chess960 value") {
            chess960 = item.ends_with("true");
        } else if !chess960
            && item.split('/').count() == 8
            && let Some(p) = item
                .parse::<Fen>()
                .ok()
                .and_then(|f| f.into_position(CastlingMode::Standard).ok())
        {
            out.push(p);
        }
    }
    out
}

struct Stage {
    name: &'static str,
    ns: u128,
    allocs: u64,
    bytes: u64,
    per: u64,
}

fn measure(name: &'static str, per: u64, stages: &mut Vec<Stage>, f: impl FnOnce()) {
    let (a0, b0) = (ALLOCS.load(Relaxed), BYTES.load(Relaxed));
    let t = Instant::now();
    f();
    let ns = t.elapsed().as_nanos();
    stages.push(Stage {
        name,
        ns,
        allocs: ALLOCS.load(Relaxed) - a0,
        bytes: BYTES.load(Relaxed) - b0,
        per,
    });
}

fn main() {
    let net = load_net();
    let table = Table {
        bias: &net.ft.biases,
        weights: &net.ft.weights,
    };
    let reps: u64 = std::env::var("REPS")
        .ok()
        .and_then(|r| r.parse().ok())
        .unwrap_or(20);
    let positions = bench_fens();
    let dim = net.ft.biases.len();
    let worlds: Vec<World> = positions
        .iter()
        .map(|p| {
            let moves: Vec<_> = p.legal_moves().into_iter().collect();
            let afters: Vec<Chess> = moves.iter().map(|m| p.clone().play(*m).unwrap()).collect();
            let cands = afters
                .iter()
                .enumerate()
                .map(|(i, a)| (i, pieces(a)))
                .collect();
            (moves, afters, cands)
        })
        .collect();
    let n_cand: u64 = worlds.iter().map(|w| w.0.len() as u64).sum();
    let n_pos = positions.len() as u64;
    println!(
        "positions {n_pos}, candidates {n_cand} (mean {:.1}), reps {reps}, lanes {dim}",
        n_cand as f64 / n_pos as f64
    );

    let mut st = Vec::new();
    measure(
        "legal move generation (per position)",
        n_pos * reps,
        &mut st,
        || {
            for _ in 0..reps {
                for p in &positions {
                    black_box(p.legal_moves());
                }
            }
        },
    );
    measure(
        "candidate world: clone+play+pieces (per candidate)",
        n_cand * reps,
        &mut st,
        || {
            for _ in 0..reps {
                for (p, w) in positions.iter().zip(&worlds) {
                    for m in &w.0 {
                        let a = p.clone().play(*m).unwrap();
                        black_box(pieces(&a));
                    }
                }
            }
        },
    );
    let parents: Vec<[Vec<i16>; 2]> = positions
        .iter()
        .map(|p| {
            let pc = pieces(p);
            let mut a = [vec![0i16; dim], vec![0i16; dim]];
            for persp in [WHITE, BLACK] {
                refresh(
                    &mut a[persp as usize],
                    table.bias,
                    table.weights,
                    &pc,
                    persp,
                )
                .unwrap();
            }
            a
        })
        .collect();
    measure(
        "parent HalfKA refresh, ours (per position)",
        n_pos * reps,
        &mut st,
        || {
            for _ in 0..reps {
                for p in &positions {
                    let pc = pieces(p);
                    let mut a = [vec![0i16; dim], vec![0i16; dim]];
                    for persp in [WHITE, BLACK] {
                        refresh(
                            &mut a[persp as usize],
                            table.bias,
                            table.weights,
                            &pc,
                            persp,
                        )
                        .unwrap();
                    }
                    black_box(&a);
                }
            }
        },
    );
    for (budget, name) in [
        (
            0usize,
            "rank_and_branch, scorer=0, budget 0: update+copy+sort (per candidate)",
        ),
        (
            8,
            "rank_and_branch, scorer=0, budget 8: + branch 8 slots (per candidate)",
        ),
    ] {
        measure(name, n_cand * reps, &mut st, || {
            for _ in 0..reps {
                for (i, p) in positions.iter().enumerate() {
                    let pc = pieces(p);
                    let parent = Parent {
                        pieces: &pc,
                        acc: [&parents[i][0], &parents[i][1]],
                    };
                    let mut pool = SlotPool::new(Eviction::Fifo);
                    black_box(
                        rank_and_branch(
                            &mut pool,
                            None,
                            &table,
                            &parent,
                            &worlds[i].2,
                            budget,
                            |_, _, _| 0,
                        )
                        .unwrap(),
                    );
                }
            }
        });
    }
    measure(
        "reference Accumulator::refresh incl. threats (per candidate)",
        n_cand * reps,
        &mut st,
        || {
            for _ in 0..reps {
                for w in &worlds {
                    for a in &w.1 {
                        black_box(Accumulator::refresh(&net, a));
                    }
                }
            }
        },
    );
    measure(
        "reference HalfKaAccumulator::refresh (per candidate)",
        n_cand * reps,
        &mut st,
        || {
            for _ in 0..reps {
                for w in &worlds {
                    for a in &w.1 {
                        black_box(HalfKaAccumulator::refresh(&net, a));
                    }
                }
            }
        },
    );
    let accs: Vec<Vec<Accumulator>> = worlds
        .iter()
        .map(|w| w.1.iter().map(|a| Accumulator::refresh(&net, a)).collect())
        .collect();
    measure(
        "evaluate_accumulator: transform + layer stack (per candidate)",
        n_cand * reps,
        &mut st,
        || {
            for _ in 0..reps {
                for (w, acc) in worlds.iter().zip(&accs) {
                    for (a, ac) in w.1.iter().zip(acc) {
                        black_box(evaluate_accumulator(&net, ac, a));
                    }
                }
            }
        },
    );
    measure(
        "harness nnue_score (2 refs + compose + eval) (per candidate)",
        n_cand * reps,
        &mut st,
        || {
            for _ in 0..reps {
                for (i, w) in worlds.iter().enumerate() {
                    for a in &w.1 {
                        black_box(nnue_score(&net, a, [&parents[i][0], &parents[i][1]]));
                    }
                }
            }
        },
    );
    measure(
        "stockfish-rs evaluate (refresh + eval) (per candidate)",
        n_cand * reps,
        &mut st,
        || {
            for _ in 0..reps {
                for w in &worlds {
                    for a in &w.1 {
                        black_box(evaluate(&net, a));
                    }
                }
            }
        },
    );

    println!(
        "{:<72} {:>12} {:>10} {:>12}",
        "stage", "ns/unit", "allocs/u", "bytes/u"
    );
    for s in &st {
        println!(
            "{:<72} {:>12.0} {:>10.2} {:>12.0}",
            s.name,
            s.ns as f64 / s.per as f64,
            s.allocs as f64 / s.per as f64,
            s.bytes as f64 / s.per as f64
        );
    }

    // Downstream verification: exact score of each candidate by search(child, d).
    for d in 0..=3u32 {
        let t = Instant::now();
        let mut nodes = 0u64;
        let mut cnt = 0u64;
        for w in &worlds {
            for a in &w.1 {
                nodes += search(&net, a, d).nodes;
                cnt += 1;
            }
        }
        let ns = t.elapsed().as_nanos() as f64;
        println!(
            "verify search(child, depth {d}): {:.0} ns/candidate, {:.1} nodes/candidate, {:.0} ns/node",
            ns / cnt as f64,
            nodes as f64 / cnt as f64,
            ns / nodes.max(1) as f64
        );
    }
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    for l in status
        .lines()
        .filter(|l| l.starts_with("VmHWM") || l.starts_with("VmRSS"))
    {
        println!("{l}");
    }
}
