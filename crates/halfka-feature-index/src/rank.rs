//! Thought-Git branch ranking from the incrementally maintained accumulator,
//! evaluated through `CausalEdge64`.
//!
//! From one position, each candidate (a move and the position it leads to)
//! gets its accumulators by an [`update`](crate::accumulate::update) from the
//! parent's, or by a refresh when the perspective's own king moved. A caller
//! supplied scorer turns those accumulators into an evaluation (integer, side
//! to move after the move is the opponent, so the scorer returns the mover's
//! view). [`eval_belief`] turns that evaluation into a `CausalEdge64` belief,
//! integers only:
//!
//! - **F** (frequency byte): `128 + eval / EVAL_PER_FREQUENCY_STEP`, clamped to
//!   `0..=255`. Above 128 leans for the move, below leans against.
//! - **C** (confidence byte): [`ONE_PLY_CONFIDENCE`]: one static evaluation is
//!   one unit of evidence.
//! - **Plasticity** (bits 50..52): all planes hot, a new and revisable belief.
//! - **Epi5** (bits 59..63): topology `Direct` (one move from the parent),
//!   certification `Open`. An evaluation certifies nothing, so any certified
//!   evidence outranks it in the divergence resolver.
//!
//! Candidates are ranked in the resolver's own order, with its integer keys
//! ([`certification_rank`], then [`expectation_key`] = `c·(2f − 255)`), ties in
//! input order. The best are branched as live thoughts and each branched slot
//! holds its candidate's belief (W is the slot's lane, set by the pool).
//! Ranking never makes room: it branches at most as many candidates as there
//! are free slots, so no live thought is squashed or evicted for it.

use crate::accumulate::{Update, WireError, refresh, update};
use crate::{BLACK, WHITE};
use causal_edge::{CausalEdge64, PlasticityState};
use lance_graph_contract::epistemic_state5::{Certification3, Epi5Gen, EpistemicState5, Topology2};
use lance_graph_thought_git::resolve::{certification_rank, expectation_key};
use lance_graph_thought_git::slots::{LIVE_SLOTS, Slot, SlotPool, Stale};

/// Evaluation units per step of the frequency byte. Policy pin: with the
/// reference net's internal units, ±1016 spans the whole byte.
pub const EVAL_PER_FREQUENCY_STEP: i32 = 8;

/// Confidence byte of one static evaluation: one unit of evidence, `w/(w+k)`
/// with `w = k = 1`, scaled to a byte.
pub const ONE_PLY_CONFIDENCE: u8 = 127;

/// The `CausalEdge64` belief for an evaluation, integers only. See the module
/// documentation for each field.
#[must_use]
pub fn eval_belief(eval: i32) -> CausalEdge64 {
    let f = (128 + eval / EVAL_PER_FREQUENCY_STEP).clamp(0, 255) as u8;
    let state = EpistemicState5::new(Epi5Gen::V1, Topology2::Direct, Certification3::Open);
    let mut edge = CausalEdge64::ZERO;
    edge.set_frequency_u8(f);
    edge.set_confidence_u8(ONE_PLY_CONFIDENCE);
    edge.set_plasticity(PlasticityState::ALL_HOT);
    edge.with_epistemic_raw5(state.raw())
}

/// One candidate after ranking.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ranked<M> {
    /// The caller's label for the candidate (a move, an index).
    pub label: M,
    /// The candidate's belief, from [`eval_belief`]. Its W bits are zero here;
    /// a branched slot holds the same belief with its own lane.
    pub belief: CausalEdge64,
    /// The live thought it was branched as, if it was within the budget.
    pub slot: Option<Slot>,
}

/// Why ranking refused to run. Nothing is branched when an error is returned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RankError {
    /// A position or table was refused by the wiring.
    Wire(WireError),
    /// The parent thought is no longer live.
    Stale(Stale),
}

/// The parent position and its accumulators, one per perspective
/// (`[White, Black]`).
pub struct Parent<'a> {
    /// The position as `(square, piece)` pairs.
    pub pieces: &'a [(u8, u8)],
    /// The accumulators describing `pieces`.
    pub acc: [&'a [i16]; 2],
}

/// The net's feature-transformer columns, borrowed.
pub struct Table<'a> {
    /// One bias per accumulator lane.
    pub bias: &'a [i16],
    /// One column per feature, row-major.
    pub weights: &'a [i16],
}

/// The resolver's order for a belief, best first when sorted ascending.
fn order_key(edge: CausalEdge64) -> (std::cmp::Reverse<u8>, std::cmp::Reverse<i64>) {
    (
        std::cmp::Reverse(certification_rank(edge)),
        std::cmp::Reverse(expectation_key(edge)),
    )
}

/// Ranks `candidates` by their beliefs and branches up to `budget` of them,
/// best first, as live thoughts under `from` (`None`: from main).
///
/// `evaluate` receives the candidate's label, its position and its two
/// accumulators (`[White, Black]`), each equal to a refresh of that position,
/// and returns the mover's evaluation. The thought id of each branch is the
/// candidate's index in `candidates`; its slot holds the candidate's belief.
///
/// # Errors
///
/// [`RankError::Wire`] for a refused position or table, [`RankError::Stale`]
/// when `from` is no longer live. The pool is untouched when one is returned.
pub fn rank_and_branch<M: Clone>(
    pool: &mut SlotPool,
    from: Option<Slot>,
    table: &Table<'_>,
    parent: &Parent<'_>,
    candidates: &[(M, Vec<(u8, u8)>)],
    budget: usize,
    mut evaluate: impl FnMut(&M, &[(u8, u8)], [&[i16]; 2]) -> i32,
) -> Result<Vec<Ranked<M>>, RankError> {
    if let Some(slot) = from {
        pool.thought(slot).map_err(RankError::Stale)?;
    }
    let mut scored = Vec::with_capacity(candidates.len());
    for (index, (label, after)) in candidates.iter().enumerate() {
        let mut accs = [parent.acc[0].to_vec(), parent.acc[1].to_vec()];
        for persp in [WHITE, BLACK] {
            let acc = &mut accs[persp as usize];
            let step =
                update(acc, table.weights, parent.pieces, after, persp).map_err(RankError::Wire)?;
            if step == Update::NeedsRefresh {
                refresh(acc, table.bias, table.weights, after, persp).map_err(RankError::Wire)?;
            }
        }
        let belief = eval_belief(evaluate(label, after, [&accs[0], &accs[1]]));
        scored.push((belief, index, label.clone()));
    }
    // The resolver's order; the index keeps ties in input order.
    scored.sort_by_key(|&(belief, index, _)| (order_key(belief), index));

    let room = budget.min(LIVE_SLOTS - pool.live());
    let mut out = Vec::with_capacity(scored.len());
    for (rank, (belief, index, label)) in scored.into_iter().enumerate() {
        let slot = if rank < room {
            let thought = u32::try_from(index).unwrap_or(u32::MAX);
            let (slot, pressure) = pool.branch(thought, from).map_err(RankError::Stale)?;
            debug_assert!(pressure.is_none(), "ranking branches only into free slots");
            pool.set_edge(slot, belief).map_err(RankError::Stale)?;
            Some(slot)
        } else {
            None
        };
        out.push(Ranked {
            label,
            belief,
            slot,
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DIMENSIONS;
    use lance_graph_thought_git::resolve::{Decision, decide};
    use lance_graph_thought_git::slots::Eviction;

    fn table(dim: usize) -> (Vec<i16>, Vec<i16>) {
        let weights = (0..DIMENSIONS as usize)
            .flat_map(|f| std::iter::repeat_n((f % 97) as i16, dim))
            .collect();
        (vec![0; dim], weights)
    }

    fn parent_accs(table: &Table<'_>, pieces: &[(u8, u8)], dim: usize) -> [Vec<i16>; 2] {
        let mut a = [vec![0i16; dim], vec![0i16; dim]];
        for persp in [WHITE, BLACK] {
            refresh(
                &mut a[persp as usize],
                table.bias,
                table.weights,
                pieces,
                persp,
            )
            .unwrap();
        }
        a
    }

    fn candidates() -> Vec<(&'static str, Vec<(u8, u8)>)> {
        let base = vec![(4u8, 6u8), (60, 14), (12, 1)];
        let mut out = Vec::new();
        for (name, sq) in [("e3", 20u8), ("e4", 28)] {
            let mut p = base.clone();
            p[2] = (sq, 1);
            out.push((name, p));
        }
        let mut king = base.clone();
        king[0] = (5, 6);
        out.push(("Kf1", king));
        out
    }

    #[test]
    fn eval_belief_writes_every_field_in_integers() {
        let edge = eval_belief(80);
        assert_eq!(edge.frequency_u8(), 138);
        assert_eq!(edge.confidence_u8(), ONE_PLY_CONFIDENCE);
        assert_eq!(edge.plasticity(), PlasticityState::ALL_HOT);
        let state = EpistemicState5::new(Epi5Gen::V1, Topology2::Direct, Certification3::Open);
        assert_eq!(edge.epistemic_raw5(), state.raw());
        assert_eq!(
            certification_rank(edge),
            0,
            "an evaluation certifies nothing"
        );
        // Clamped at both ends, monotone in between.
        assert_eq!(eval_belief(1_000_000).frequency_u8(), 255);
        assert_eq!(eval_belief(-1_000_000).frequency_u8(), 0);
        assert!(expectation_key(eval_belief(200)) > expectation_key(eval_belief(40)));
        assert!(
            expectation_key(eval_belief(-40)) < 0,
            "a losing move leans against"
        );
    }

    #[test]
    fn candidates_are_ranked_by_belief_and_slots_hold_it() {
        let dim = 32;
        let (bias, weights) = table(dim);
        let t = Table {
            bias: &bias,
            weights: &weights,
        };
        let root = vec![(4u8, 6u8), (60, 14), (12, 1)];
        let accs = parent_accs(&t, &root, dim);
        let parent = Parent {
            pieces: &root,
            acc: [&accs[0], &accs[1]],
        };
        let mut pool = SlotPool::new(Eviction::Fifo);

        // Evaluation: the white accumulator's first lane (100, 108, 212 here),
        // centred and scaled to stay inside the frequency byte. Every accumulator handed over must equal a refresh.
        let ranked = rank_and_branch(
            &mut pool,
            None,
            &t,
            &parent,
            &candidates(),
            2,
            |_, after, acc| {
                let fresh = parent_accs(&t, after, dim);
                assert_eq!(acc[0], &fresh[0][..]);
                assert_eq!(acc[1], &fresh[1][..]);
                (i32::from(acc[0][0]) - 150) * 4
            },
        )
        .unwrap();

        let keys: Vec<i64> = ranked.iter().map(|r| expectation_key(r.belief)).collect();
        assert!(
            keys.windows(2).all(|w| w[0] >= w[1]),
            "ranked best first: {keys:?}"
        );
        // Anti-vacuity: the beliefs differ, so the order is not the input order by accident.
        assert!(keys.windows(2).any(|w| w[0] != w[1]));

        assert!(ranked[..2].iter().all(|r| r.slot.is_some()) && ranked[2].slot.is_none());
        assert_eq!(pool.live(), 2);
        for r in &ranked[..2] {
            let slot = r.slot.unwrap();
            let held = pool.edge(slot).unwrap();
            assert_eq!(
                (held.frequency_u8(), held.confidence_u8()),
                (r.belief.frequency_u8(), r.belief.confidence_u8())
            );
            assert_eq!(held.epistemic_raw5(), r.belief.epistemic_raw5());
            assert_eq!(held.plasticity(), r.belief.plasticity());
        }
    }

    #[test]
    fn certified_evidence_outranks_an_evaluation_in_the_resolver() {
        // A move with an excellent evaluation but no certification, against a
        // weaker but certified belief: the resolver prefers the certified one.
        let evaluation = eval_belief(1000);
        let state = EpistemicState5::new(Epi5Gen::V1, Topology2::Direct, Certification3::Supports);
        let mut certified = CausalEdge64::ZERO;
        certified.set_frequency_u8(170);
        certified.set_confidence_u8(100);
        let certified = certified.with_epistemic_raw5(state.raw());
        assert!(
            expectation_key(evaluation) > expectation_key(certified),
            "fixture: the evaluation is the stronger lean"
        );
        let d = decide([
            ("eval", 1u8, Some(evaluation)),
            ("certified", 2u8, Some(certified)),
        ]);
        assert_eq!(
            d,
            Decision::Lands {
                value: "certified",
                by: vec![2]
            }
        );
    }

    #[test]
    fn ranking_never_evicts_a_live_thought() {
        let dim = 32;
        let (bias, weights) = table(dim);
        let t = Table {
            bias: &bias,
            weights: &weights,
        };
        let root = vec![(4u8, 6u8), (60, 14), (12, 1)];
        let accs = parent_accs(&t, &root, dim);
        let parent = Parent {
            pieces: &root,
            acc: [&accs[0], &accs[1]],
        };
        let mut pool = SlotPool::new(Eviction::Fifo);
        let existing: Vec<Slot> = (0..LIVE_SLOTS - 1)
            .map(|i| pool.branch(1000 + i as u32, None).unwrap().0)
            .collect();

        let ranked = rank_and_branch(
            &mut pool,
            None,
            &t,
            &parent,
            &candidates(),
            3,
            |_, _, acc| i32::from(acc[0][1]),
        )
        .unwrap();
        assert_eq!(
            ranked.iter().filter(|r| r.slot.is_some()).count(),
            1,
            "only one slot was free"
        );
        assert_eq!(pool.live(), LIVE_SLOTS);
        assert!(
            existing.iter().all(|&s| pool.thought(s).is_ok()),
            "no live thought was displaced"
        );
    }

    #[test]
    fn a_stale_parent_is_refused_before_anything_is_branched() {
        let dim = 32;
        let (bias, weights) = table(dim);
        let t = Table {
            bias: &bias,
            weights: &weights,
        };
        let root = vec![(4u8, 6u8), (60, 14), (12, 1)];
        let accs = parent_accs(&t, &root, dim);
        let parent = Parent {
            pieces: &root,
            acc: [&accs[0], &accs[1]],
        };
        let mut pool = SlotPool::new(Eviction::Fifo);
        let (gone, _) = pool.branch(7, None).unwrap();
        pool.free(gone).unwrap();
        let r = rank_and_branch(
            &mut pool,
            Some(gone),
            &t,
            &parent,
            &candidates(),
            2,
            |_, _, _| 0,
        );
        assert!(matches!(r, Err(RankError::Stale(_))));
        assert_eq!(pool.live(), 0);
    }
}
