//! EAW-8 Part B: does the accumulator-driven ranking put a teacher's best move
//! among the first thoughts more often than simpler orderings, at the same
//! thought budget?
//!
//! Every arm runs the same `rank_and_branch` with the same budget; only the
//! scorer differs. Each score becomes a `CausalEdge64` belief (F/C bytes,
//! plasticity, Epi5) and every arm is ranked in the resolver's integer order:
//!
//! - `nnue`: the net's evaluation of the position after the move, from the
//!   incrementally maintained HalfKA sums (threat sums from the reference).
//! - `mvv-lva`: captures by victim value, cheaper attacker first; promotions.
//! - `random`: SplitMix64 scores, averaged over 16 seeds.
//! - `generation`: the move generator's order.
//!
//! Every arm's ranking is fixed before the teacher searches. The teacher is
//! the reference's fixed-depth search; its best move is the target.
//!
//! Positions: Stockfish's default bench list, read from the sibling
//! `Stockfish/src/benchmark.cpp` (Chess960 entries skipped). Net from
//! `STOCKFISH_NET` or the sibling `networks` checkout. Depth from
//! `TEACHER_DEPTH` (default 6).
//!
//!   cargo run --release --manifest-path crates/halfka-feature-index/Cargo.toml --example part_b

use halfka_feature_index::accumulate::refresh;
use halfka_feature_index::rank::{EVAL_PER_FREQUENCY_STEP, Parent, Ranked, Table, rank_and_branch};
use halfka_feature_index::{BLACK, WHITE};
use lance_graph_thought_git::slots::{Eviction, SlotPool};
use shakmaty::fen::Fen;
use shakmaty::{CastlingMode, Chess, Move, Position, Role};
use stockfish_rs::eval::accumulator::Accumulator;
use stockfish_rs::eval::incremental::HalfKaAccumulator;
use stockfish_rs::eval::network_eval::evaluate_accumulator;
use stockfish_rs::net::loader::Network;
use stockfish_rs::search::search;

const BUDGET: usize = 8;
const KS: [usize; 3] = [1, 3, 8];
const RANDOM_SEEDS: u64 = 16;

fn sibling(rel: &str) -> String {
    format!("{}/../../../{rel}", env!("CARGO_MANIFEST_DIR"))
}

fn bench_fens() -> Vec<String> {
    let path = sibling("Stockfish/src/benchmark.cpp");
    let src = std::fs::read_to_string(&path).unwrap_or_else(|_| panic!("no bench list at {path}"));
    let start = src.find("Defaults = {").expect("Defaults list");
    let end = start + src[start..].find("};").expect("end of Defaults");
    let mut chess960 = false;
    let mut out = Vec::new();
    for item in src[start..end].split('"').skip(1).step_by(2) {
        if item.starts_with("setoption name UCI_Chess960 value") {
            chess960 = item.ends_with("true");
        } else if !chess960 && item.split('/').count() == 8 {
            out.push(item.to_string());
        }
    }
    out
}

fn pieces(pos: &Chess) -> Vec<(u8, u8)> {
    pos.board()
        .iter()
        .map(|(sq, piece)| {
            let colour = if piece.color.is_white() { WHITE } else { BLACK };
            (sq as u8, colour * 8 + piece.role as u8)
        })
        .collect()
}

fn nnue_score(net: &Network, after: &Chess, ours: [&[i16]; 2]) -> i32 {
    let mut composed = Accumulator::refresh(net, after);
    let halfka = HalfKaAccumulator::refresh(net, after);
    for p in 0..2 {
        for j in 0..composed.values[p].len() {
            let threat = composed.values[p][j].wrapping_sub(halfka.values[p][j]);
            composed.values[p][j] = ours[p][j].wrapping_add(threat);
        }
    }
    -evaluate_accumulator(net, &composed, after)
}

fn value(role: Role) -> i32 {
    match role {
        Role::Pawn => 1,
        Role::Knight | Role::Bishop => 3,
        Role::Rook => 5,
        Role::Queen => 9,
        Role::King => 0,
    }
}

fn mvv_lva(m: &Move) -> i32 {
    let capture = m.capture().map_or(0, |r| 16 * value(r) - value(m.role()));
    let promotion = m.promotion().map_or(0, |r| 16 * value(r));
    capture + promotion
}

/// Score `scores[i]` as its dense rank among this position's distinct MVV-LVA
/// scores, one frequency step apart, centred on zero.
///
/// `eval_belief` divides by `EVAL_PER_FREQUENCY_STEP`, so the raw MVV-LVA
/// values (which differ by 1-2 between attackers) would collapse onto one
/// frequency byte and fall back to generation order. A position has far fewer
/// than 127 distinct scores, so the ranks stay inside the byte range.
fn mvv_step(scores: &[i32], i: usize) -> i32 {
    let mut distinct = scores.to_vec();
    distinct.sort_unstable();
    distinct.dedup();
    let rank = distinct.binary_search(&scores[i]).expect("own score") as i32;
    let mid = (distinct.len() as i32 - 1) / 2;
    (rank - mid) * EVAL_PER_FREQUENCY_STEP
}

fn splitmix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// 1-based rank of `target` in `ranked`.
fn rank_of(ranked: &[Ranked<usize>], target: usize) -> usize {
    ranked
        .iter()
        .position(|r| r.label == target)
        .expect("teacher move is legal")
        + 1
}

#[derive(Default)]
struct Tally {
    hits: [f64; KS.len()],
    rank_sum: f64,
    runs: f64,
}

impl Tally {
    fn add(&mut self, rank: usize, weight: f64) {
        for (h, &k) in self.hits.iter_mut().zip(&KS) {
            if rank <= k {
                *h += weight;
            }
        }
        self.rank_sum += rank as f64 * weight;
        self.runs += weight;
    }
}

fn main() {
    let net_path =
        std::env::var("STOCKFISH_NET").unwrap_or_else(|_| sibling("networks/nn-1b6a82263149.nnue"));
    let net = Network::from_bytes(
        &std::fs::read(&net_path).unwrap_or_else(|_| panic!("no net at {net_path}")),
    )
    .expect("net loads");
    let depth: u32 = std::env::var("TEACHER_DEPTH")
        .ok()
        .and_then(|d| d.parse().ok())
        .unwrap_or(6);
    let table = Table {
        bias: &net.ft.biases,
        weights: &net.ft.weights,
    };

    let names = ["nnue", "mvv-lva", "random", "generation"];
    let mut tallies: Vec<Tally> = names.iter().map(|_| Tally::default()).collect();
    let mut chance = Tally::default();
    let mut positions = 0usize;

    for fen in bench_fens() {
        let pos: Chess = match fen
            .parse::<Fen>()
            .ok()
            .and_then(|f| f.into_position(CastlingMode::Standard).ok())
        {
            Some(p) => p,
            None => continue,
        };
        let moves: Vec<Move> = pos.legal_moves().into_iter().collect();
        if moves.len() < 2 {
            continue;
        }
        let afters: Vec<Chess> = moves
            .iter()
            .map(|m| pos.clone().play(*m).unwrap())
            .collect();
        let candidates: Vec<(usize, Vec<(u8, u8)>)> = afters
            .iter()
            .enumerate()
            .map(|(i, a)| (i, pieces(a)))
            .collect();
        let root = pieces(&pos);
        let mut accs = [vec![0i16; table.bias.len()], vec![0i16; table.bias.len()]];
        for persp in [WHITE, BLACK] {
            refresh(
                &mut accs[persp as usize],
                table.bias,
                table.weights,
                &root,
                persp,
            )
            .unwrap();
        }
        let parent = Parent {
            pieces: &root,
            acc: [&accs[0], &accs[1]],
        };
        let rank_with = |scorer: &mut dyn FnMut(usize, [&[i16]; 2]) -> i32| {
            let mut pool = SlotPool::new(Eviction::Fifo);
            rank_and_branch(
                &mut pool,
                None,
                &table,
                &parent,
                &candidates,
                BUDGET,
                |&i, _, acc| scorer(i, acc),
            )
            .unwrap()
        };

        // Every ordering is fixed before the teacher runs.
        let nnue = rank_with(&mut |i, acc| nnue_score(&net, &afters[i], acc));
        let mvv_scores: Vec<i32> = moves.iter().map(mvv_lva).collect();
        let mvv = rank_with(&mut |i, _| mvv_step(&mvv_scores, i));
        let generation = rank_with(&mut |_, _| 0);
        let randoms: Vec<Vec<Ranked<usize>>> = (0..RANDOM_SEEDS)
            .map(|seed| {
                let salt = splitmix(seed ^ (positions as u64) << 32);
                // One of the 256 frequency bytes, uniformly: the score becomes a
                // CausalEdge64 belief, so a wider range would just saturate.
                rank_with(&mut |i, _| {
                    ((splitmix(salt ^ i as u64) % 256) as i32 - 128) * EVAL_PER_FREQUENCY_STEP
                })
            })
            .collect();

        let teacher = search(&net, &pos, depth)
            .best_move
            .expect("a legal move exists");
        let target = moves
            .iter()
            .position(|m| *m == teacher)
            .expect("teacher move is legal");

        tallies[0].add(rank_of(&nnue, target), 1.0);
        tallies[1].add(rank_of(&mvv, target), 1.0);
        for r in &randoms {
            tallies[2].add(rank_of(r, target), 1.0 / RANDOM_SEEDS as f64);
        }
        tallies[3].add(rank_of(&generation, target), 1.0);
        // Exact chance level: recall@k = min(k, n)/n, mean rank (n+1)/2.
        let n = moves.len() as f64;
        for (h, &k) in chance.hits.iter_mut().zip(&KS) {
            *h += (k as f64).min(n) / n;
        }
        chance.rank_sum += (n + 1.0) / 2.0;
        chance.runs += 1.0;
        positions += 1;
    }

    println!(
        "teacher: fixed-depth search, depth {depth}; positions: {positions}; budget: {BUDGET} thoughts"
    );
    println!(
        "{:<12} {:>9} {:>9} {:>9} {:>10}",
        "arm", "recall@1", "recall@3", "recall@8", "mean rank"
    );
    let row = |name: &str, t: &Tally| {
        println!(
            "{:<12} {:>9.3} {:>9.3} {:>9.3} {:>10.2}",
            name,
            t.hits[0] / t.runs,
            t.hits[1] / t.runs,
            t.hits[2] / t.runs,
            t.rank_sum / t.runs
        );
    };
    for (name, t) in names.iter().zip(&tallies) {
        row(name, t);
    }
    row("chance", &chance);
}

#[cfg(test)]
mod tests {
    use super::*;
    use halfka_feature_index::rank::eval_belief;

    /// Pawn, knight and rook takes queen: MVV-LVA 143, 141, 139, plus a quiet move.
    const QUEEN_CAPTURES: [i32; 4] = [143, 141, 139, 0];

    #[test]
    fn raw_mvv_lva_scores_collapse_onto_one_frequency() {
        // The defect this arm works around: dividing by the frequency step
        // erases the cheaper-attacker ordering.
        let f = |s| eval_belief(s).frequency_u8();
        assert_eq!(f(143), f(141));
        assert_eq!(f(141), f(139));
    }

    #[test]
    fn mvv_step_keeps_every_distinct_score_on_its_own_frequency() {
        let freq: Vec<u8> = (0..QUEEN_CAPTURES.len())
            .map(|i| eval_belief(mvv_step(&QUEEN_CAPTURES, i)).frequency_u8())
            .collect();
        assert!(
            freq[0] > freq[1] && freq[1] > freq[2] && freq[2] > freq[3],
            "{freq:?}"
        );
        assert!(
            freq.iter().all(|&f| f > 0 && f < 255),
            "saturated: {freq:?}"
        );
    }

    #[test]
    fn mvv_step_gives_equal_scores_equal_frequency() {
        let scores = [143, 143, 0];
        assert_eq!(mvv_step(&scores, 0), mvv_step(&scores, 1));
    }
}
