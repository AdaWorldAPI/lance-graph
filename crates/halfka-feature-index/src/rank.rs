//! Thought-Git branch ranking from the incrementally maintained accumulator.
//!
//! From one position, each candidate (a move and the position it leads to)
//! gets its accumulators by an [`update`](crate::accumulate::update) from the
//! parent's, or by a refresh when the perspective's own king moved. A caller
//! supplied scorer turns those accumulators into a score; the candidates are
//! ranked by score, and the best ones are branched as live Thought-Git
//! thoughts.
//!
//! The score only chooses which candidates get a thought, and in which order.
//! It is never written into the thought's belief: a branched slot keeps the
//! pool's empty `CausalEdge64` (no frequency, no confidence, no
//! certification), so the divergence resolver cannot land anything on a score.
//! Ranking also never makes room: it branches at most as many candidates as
//! there are free slots, so no live thought is squashed or evicted for it.

use crate::accumulate::{Update, WireError, refresh, update};
use crate::{BLACK, WHITE};
use lance_graph_thought_git::slots::{LIVE_SLOTS, Slot, SlotPool, Stale};

/// One candidate after ranking.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ranked<M> {
    /// The caller's label for the candidate (a move, an index).
    pub label: M,
    /// The scorer's value; higher ranks first.
    pub score: i32,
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

/// Ranks `candidates` by `score` and branches up to `budget` of them, best
/// first, as live thoughts under `from` (`None`: from main).
///
/// `score` receives the candidate's label, its position and its two
/// accumulators (`[White, Black]`), each equal to a refresh of that position.
/// Ties keep the input order. The thought id of each branch is the
/// candidate's index in `candidates`.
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
    mut score: impl FnMut(&M, &[(u8, u8)], [&[i16]; 2]) -> i32,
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
        let value = score(label, after, [&accs[0], &accs[1]]);
        scored.push((value, index, label.clone()));
    }
    // Highest score first; the index keeps ties in input order.
    scored.sort_by_key(|&(value, index, _)| (std::cmp::Reverse(value), index));

    let room = budget.min(LIVE_SLOTS - pool.live());
    let mut out = Vec::with_capacity(scored.len());
    for (rank, (value, index, label)) in scored.into_iter().enumerate() {
        let slot = if rank < room {
            let thought = u32::try_from(index).unwrap_or(u32::MAX);
            let (slot, pressure) = pool.branch(thought, from).map_err(RankError::Stale)?;
            debug_assert!(pressure.is_none(), "ranking branches only into free slots");
            Some(slot)
        } else {
            None
        };
        out.push(Ranked {
            label,
            score: value,
            slot,
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DIMENSIONS;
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
    fn candidates_are_ranked_by_score_and_branched_without_beliefs() {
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

        // Score: the white accumulator's first lane. Every accumulator the
        // scorer sees must equal a refresh of the candidate position.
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
                i32::from(acc[0][0])
            },
        )
        .unwrap();

        let scores: Vec<i32> = ranked.iter().map(|r| r.score).collect();
        let mut sorted = scores.clone();
        sorted.sort_unstable_by(|a, b| b.cmp(a));
        assert_eq!(scores, sorted, "ranked best first");
        // Anti-vacuity: the scores differ, so the order is not the input order by accident.
        assert!(scores.windows(2).any(|w| w[0] != w[1]));

        let branched: Vec<&Ranked<&str>> = ranked.iter().filter(|r| r.slot.is_some()).collect();
        assert_eq!(branched.len(), 2, "budget 2");
        assert!(ranked[..2].iter().all(|r| r.slot.is_some()) && ranked[2].slot.is_none());
        assert_eq!(pool.live(), 2);
        for r in branched {
            let edge = pool.edge(r.slot.unwrap()).unwrap();
            assert_eq!(
                (edge.frequency_u8(), edge.confidence_u8()),
                (0, 0),
                "the score is not a belief"
            );
        }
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
