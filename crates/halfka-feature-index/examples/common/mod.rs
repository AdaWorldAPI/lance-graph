//! The Part B arms, shared by `part_b` (search teacher on Stockfish's bench
//! positions) and `part_b_games` (the move a player actually chose).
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
//! [`Arms::measure`] ranks every arm before it asks for the target, so no
//! ordering can depend on the answer.

#![allow(dead_code)] // each example uses a different subset

pub mod heuristic;
pub mod pgn;

use halfka_feature_index::accumulate::refresh;
use halfka_feature_index::rank::{EVAL_PER_FREQUENCY_STEP, Parent, Ranked, Table, rank_and_branch};
use halfka_feature_index::{BLACK, WHITE};
use lance_graph_thought_git::slots::{Eviction, SlotPool};
use shakmaty::{Chess, Move, Position, Role};
use stockfish_rs::eval::accumulator::Accumulator;
use stockfish_rs::eval::incremental::HalfKaAccumulator;
use stockfish_rs::eval::network_eval::evaluate_accumulator;
use stockfish_rs::net::loader::Network;

pub const BUDGET: usize = 8;
pub const KS: [usize; 3] = [1, 3, 8];
pub const RANDOM_SEEDS: u64 = 16;
pub const NAMES: [&str; 4] = ["nnue", "mvv-lva", "random", "generation"];

pub fn sibling(rel: &str) -> String {
    format!("{}/../../../{rel}", env!("CARGO_MANIFEST_DIR"))
}

pub fn load_net() -> Network {
    let path =
        std::env::var("STOCKFISH_NET").unwrap_or_else(|_| sibling("networks/nn-1b6a82263149.nnue"));
    Network::from_bytes(&std::fs::read(&path).unwrap_or_else(|_| panic!("no net at {path}")))
        .expect("net loads")
}

pub fn pieces(pos: &Chess) -> Vec<(u8, u8)> {
    pos.board()
        .iter()
        .map(|(sq, piece)| {
            let colour = if piece.color.is_white() { WHITE } else { BLACK };
            (sq as u8, colour * 8 + piece.role as u8)
        })
        .collect()
}

pub fn nnue_score(net: &Network, after: &Chess, ours: [&[i16]; 2]) -> i32 {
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

pub fn mvv_lva(m: &Move) -> i32 {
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
pub fn mvv_step(scores: &[i32], i: usize) -> i32 {
    let mut distinct = scores.to_vec();
    distinct.sort_unstable();
    distinct.dedup();
    let rank = distinct.binary_search(&scores[i]).expect("own score") as i32;
    let mid = (distinct.len() as i32 - 1) / 2;
    (rank - mid) * EVAL_PER_FREQUENCY_STEP
}

pub fn splitmix(mut x: u64) -> u64 {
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
        .expect("target move is legal")
        + 1
}

#[derive(Default, Clone)]
pub struct Tally {
    pub hits: [f64; KS.len()],
    pub rank_sum: f64,
    pub runs: f64,
}

impl Tally {
    pub fn add(&mut self, rank: usize, weight: f64) {
        for (h, &k) in self.hits.iter_mut().zip(&KS) {
            if rank <= k {
                *h += weight;
            }
        }
        self.rank_sum += rank as f64 * weight;
        self.runs += weight;
    }

    pub fn absorb(&mut self, other: &Tally) {
        for (h, o) in self.hits.iter_mut().zip(&other.hits) {
            *h += o;
        }
        self.rank_sum += other.rank_sum;
        self.runs += other.runs;
    }
}

/// One tally per arm plus the exact chance level.
#[derive(Default, Clone)]
pub struct Arms {
    pub arms: [Tally; 4],
    pub chance: Tally,
    pub positions: usize,
}

impl Arms {
    /// Rank `pos`'s legal moves under every arm, then call `target` for the
    /// index of the move to grade against. Returns `None` (and records nothing)
    /// when the position has fewer than two legal moves.
    pub fn measure(
        &mut self,
        net: &Network,
        table: &Table<'_>,
        pos: &Chess,
        salt: u64,
        target: impl FnOnce(&[Move]) -> usize,
    ) -> Option<()> {
        let moves: Vec<Move> = pos.legal_moves().into_iter().collect();
        if moves.len() < 2 {
            return None;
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
        let root = pieces(pos);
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
                table,
                &parent,
                &candidates,
                BUDGET,
                |&i, _, acc| scorer(i, acc),
            )
            .unwrap()
        };

        // Every ordering is fixed before the target is read.
        let nnue = rank_with(&mut |i, acc| nnue_score(net, &afters[i], acc));
        let mvv_scores: Vec<i32> = moves.iter().map(mvv_lva).collect();
        let mvv = rank_with(&mut |i, _| mvv_step(&mvv_scores, i));
        let generation = rank_with(&mut |_, _| 0);
        let randoms: Vec<Vec<Ranked<usize>>> = (0..RANDOM_SEEDS)
            .map(|seed| {
                let s = splitmix(seed ^ salt << 32);
                // One of the 256 frequency bytes, uniformly: the score becomes a
                // CausalEdge64 belief, so a wider range would just saturate.
                rank_with(&mut |i, _| {
                    ((splitmix(s ^ i as u64) % 256) as i32 - 128) * EVAL_PER_FREQUENCY_STEP
                })
            })
            .collect();

        let t = target(&moves);
        self.arms[0].add(rank_of(&nnue, t), 1.0);
        self.arms[1].add(rank_of(&mvv, t), 1.0);
        for r in &randoms {
            self.arms[2].add(rank_of(r, t), 1.0 / RANDOM_SEEDS as f64);
        }
        self.arms[3].add(rank_of(&generation, t), 1.0);
        // Exact chance level: recall@k = min(k, n)/n, mean rank (n+1)/2.
        let n = moves.len() as f64;
        for (h, &k) in self.chance.hits.iter_mut().zip(&KS) {
            *h += (k as f64).min(n) / n;
        }
        self.chance.rank_sum += (n + 1.0) / 2.0;
        self.chance.runs += 1.0;
        self.positions += 1;
        Some(())
    }

    pub fn absorb(&mut self, other: &Arms) {
        for (a, o) in self.arms.iter_mut().zip(&other.arms) {
            a.absorb(o);
        }
        self.chance.absorb(&other.chance);
        self.positions += other.positions;
    }

    pub fn print(&self) {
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
        for (name, t) in NAMES.iter().zip(&self.arms) {
            row(name, t);
        }
        row("chance", &self.chance);
    }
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
