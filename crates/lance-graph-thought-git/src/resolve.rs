//! The divergence resolver: decide between thoughts that offered different
//! values for one cell, before anything lands on main.
//!
//! [`crate::oracle::next_version`] is deliberately conservative. A write
//! against a given is refused as a `Contradiction`, and different offers for
//! one cell are recorded as a `Divergence` with nothing stored. That leaves
//! the conflicts on the table but decides none of them. This module decides
//! the ones the beliefs can decide, and only those.
//!
//! # The order
//!
//! Every live thought owns one `CausalEdge64` (its belief; W is its lane). For
//! each offered value, take the best belief among the thoughts that offered it
//! and count those thoughts. Values are compared by, in this order:
//!
//! 1. **Certification** (Epi5 bits 61..63). Compared through the contract's
//!    facts ([`Certification3::entails`]), never by comparing codes. A belief
//!    whose code is reserved certifies nothing.
//! 2. **Expectation**, from the F and C bytes, in integers: `c·(2f − 255)`
//!    orders exactly as the NARS expectation `c·(f − ½)`.
//! 3. **Corroboration**: how many distinct thoughts offered the value.
//!
//! The best value lands only if it is strictly ahead of every other value on
//! that key, and only if its best belief leans FOR it (expectation above ½,
//! key `> 0`). A tie, or a winner nobody believes in, stays open: an
//! unresolved conflict is recorded, never decided by a guess. A caller that
//! has to move on passes a rule for the tie to [`decide_with`]; the rule never
//! sees a leader nobody believes in.
//!
//! [`decide`] is the general form over any offers (a value, the lane that
//! offered it, that lane's belief). The oracle adapter ([`resolve`], feature
//! `oracle`) applies it to a `Version`'s divergences.
//!
//! A thought with no belief offers no evidence. It can still corroborate a
//! value another thought backs, but on its own it ranks below every belief,
//! so it cannot win against one.
//!
//! Givens are not this module's concern: a write against a given never
//! becomes a divergence, it is refused before.

use std::collections::BTreeMap;

use causal_edge::CausalEdge64;
use lance_graph_contract::epistemic_state5::Certification3;

#[cfg(feature = "oracle")]
use crate::fixtures::Cell;
#[cfg(feature = "oracle")]
use crate::oracle::{Divergence, Version};

/// What [`decide`] concluded about a set of offers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Decision<V, K> {
    /// One value was strictly ahead and believed in; it lands.
    Lands {
        /// The value.
        value: V,
        /// The lanes that offered it, sorted.
        by: Vec<K>,
    },
    /// No value was strictly ahead, or the leader's best belief leans
    /// against it.
    Open,
}

/// Decide between offers: each is a value, the lane (or thought) that offered
/// it, and that lane's belief (`None`: no evidence).
#[must_use]
pub fn decide<V: Ord + Clone, K: Ord + Copy>(
    offers: impl IntoIterator<Item = (V, K, Option<CausalEdge64>)>,
) -> Decision<V, K> {
    decide_with(offers, |_| None)
}

/// [`decide`], with a rule for the case where several values share first place
/// and are believed in. `tie` gets those values in ascending order and names
/// the one that lands; `None`, or a value that is not among them, stays open.
#[must_use]
pub fn decide_with<V: Ord + Clone, K: Ord + Copy>(
    offers: impl IntoIterator<Item = (V, K, Option<CausalEdge64>)>,
    tie: impl FnOnce(&[V]) -> Option<V>,
) -> Decision<V, K> {
    let mut by_value: BTreeMap<V, (Standing, Vec<K>)> = BTreeMap::new();
    for (value, lane, belief) in offers {
        let entry = by_value.entry(value).or_insert((
            Standing {
                certification: 0,
                expectation: i64::MIN,
                corroboration: 0,
            },
            Vec::new(),
        ));
        if !entry.1.contains(&lane) {
            entry.1.push(lane);
            entry.0.corroboration += 1;
        }
        if let Some(edge) = belief {
            let (c, e) = (certification_rank(edge), expectation_key(edge));
            if (c, e) > (entry.0.certification, entry.0.expectation) {
                entry.0.certification = c;
                entry.0.expectation = e;
            }
        }
    }
    let mut ranked: Vec<(Standing, V, Vec<K>)> = by_value
        .into_iter()
        .map(|(value, (standing, mut by))| {
            by.sort_unstable();
            (standing, value, by)
        })
        .collect();
    ranked.sort_by_key(|r| std::cmp::Reverse(r.0));
    let Some(best) = ranked.first().map(|r| r.0).filter(|b| b.expectation > 0) else {
        return Decision::Open;
    };
    ranked.retain(|r| r.0 == best);
    let at = if ranked.len() == 1 {
        Some(0)
    } else {
        // The sort is stable, so equal standings keep the map's value order.
        let tied: Vec<V> = ranked.iter().map(|r| r.1.clone()).collect();
        tie(&tied).and_then(|v| tied.iter().position(|t| *t == v))
    };
    let Some(at) = at else {
        return Decision::Open;
    };
    let (_, value, by) = ranked.swap_remove(at);
    Decision::Lands { value, by }
}

/// What the resolver did with one divergence.
#[cfg(feature = "oracle")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Settled {
    /// One value was strictly ahead; it lands.
    Landed {
        /// The cell.
        cell: Cell,
        /// The value that lands.
        value: u64,
        /// The thoughts that offered it, sorted.
        by: Vec<u32>,
    },
    /// No value was strictly ahead; the divergence stays open.
    Open(Divergence),
}

/// The rank key of one offered value: (certification, expectation,
/// corroboration). Larger is better.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Standing {
    /// How many of the six certifications the best belief entails (0 = Open
    /// or no belief).
    pub certification: u8,
    /// `c·(2f − 255)` of the best belief; `i64::MIN` when no thought offering
    /// the value has a belief.
    pub expectation: i64,
    /// Distinct thoughts offering the value.
    pub corroboration: u32,
}

/// How many certifications `edge` entails, read through the contract's facts.
/// A reserved code entails none.
#[must_use]
pub fn certification_rank(edge: CausalEdge64) -> u8 {
    let Some(held) = Certification3::from_code(edge.epistemic_raw5() >> 2) else {
        return 0;
    };
    Certification3::ALL
        .iter()
        .skip(1) // `Open` is entailed by everything and ranks nothing
        .filter(|&&c| held.entails(c))
        .count() as u8
}

/// The integer expectation key `c·(2f − 255)`.
#[must_use]
pub fn expectation_key(edge: CausalEdge64) -> i64 {
    i64::from(edge.confidence_u8()) * (2 * i64::from(edge.frequency_u8()) - 255)
}

/// Resolve one divergence against the thoughts' beliefs.
#[cfg(feature = "oracle")]
#[must_use]
pub fn resolve_divergence(
    divergence: &Divergence,
    belief: impl Fn(u32) -> Option<CausalEdge64>,
) -> Settled {
    let offers = divergence
        .offers
        .iter()
        .map(|&(value, thought)| (value, thought, belief(thought)));
    match decide(offers) {
        Decision::Lands { value, by } => Settled::Landed {
            cell: divergence.cell,
            value,
            by,
        },
        Decision::Open => Settled::Open(divergence.clone()),
    }
}

/// Resolve every divergence of `version`: decided cells land, the rest stay
/// recorded. Contradictions are carried unchanged.
#[cfg(feature = "oracle")]
#[must_use]
pub fn resolve(
    version: &Version,
    beliefs: &BTreeMap<u32, CausalEdge64>,
) -> (Version, Vec<Settled>) {
    let mut next = Version {
        cells: version.cells.clone(),
        contradictions: version.contradictions.clone(),
        divergences: Vec::new(),
    };
    let settled: Vec<Settled> = version
        .divergences
        .iter()
        .map(|d| resolve_divergence(d, |t| beliefs.get(&t).copied()))
        .collect();
    for s in &settled {
        match s {
            Settled::Landed { cell, value, .. } => {
                next.cells.insert(*cell, *value);
            }
            Settled::Open(d) => next.divergences.push(d.clone()),
        }
    }
    (next, settled)
}

#[cfg(all(test, feature = "oracle"))]
mod tests {
    use super::*;
    use crate::fixtures::cell;

    fn belief(f: u8, c: u8, cert: u8) -> CausalEdge64 {
        let mut e = CausalEdge64::ZERO;
        e.set_frequency_u8(f);
        e.set_confidence_u8(c);
        e.with_epistemic_raw5(cert << 2)
    }

    fn div(offers: &[(u64, u32)]) -> Divergence {
        Divergence {
            cell: cell(0, 0),
            offers: offers.to_vec(),
        }
    }

    fn landed(s: &Settled) -> Option<u64> {
        match s {
            Settled::Landed { value, .. } => Some(*value),
            Settled::Open(_) => None,
        }
    }

    #[test]
    fn certification_outranks_expectation() {
        let beliefs = BTreeMap::from([(1, belief(255, 255, 0)), (2, belief(150, 60, 3))]);
        let s = resolve_divergence(&div(&[(10, 1), (20, 2)]), |t| beliefs.get(&t).copied());
        assert_eq!(
            landed(&s),
            Some(20),
            "Supports beats a strong but Open belief"
        );
    }

    #[test]
    fn expectation_decides_between_equal_certifications() {
        let beliefs = BTreeMap::from([(1, belief(200, 200, 1)), (2, belief(140, 200, 1))]);
        let s = resolve_divergence(&div(&[(10, 1), (20, 2)]), |t| beliefs.get(&t).copied());
        assert_eq!(landed(&s), Some(10));
    }

    #[test]
    fn corroboration_breaks_an_otherwise_equal_tie() {
        let b = belief(200, 200, 1);
        let beliefs = BTreeMap::from([(1, b), (2, b), (3, b)]);
        let s = resolve_divergence(&div(&[(10, 1), (20, 2), (20, 3)]), |t| {
            beliefs.get(&t).copied()
        });
        assert_eq!(landed(&s), Some(20));
        assert!(matches!(s, Settled::Landed { ref by, .. } if *by == vec![2, 3]));
    }

    #[test]
    fn a_full_tie_stays_open() {
        let b = belief(200, 200, 1);
        let beliefs = BTreeMap::from([(1, b), (2, b)]);
        let d = div(&[(10, 1), (20, 2)]);
        assert_eq!(
            resolve_divergence(&d, |t| beliefs.get(&t).copied()),
            Settled::Open(d)
        );
    }

    #[test]
    fn a_thought_without_belief_cannot_beat_one_with_belief() {
        let beliefs = BTreeMap::from([(2, belief(200, 255, 0))]);
        let s = resolve_divergence(&div(&[(10, 1), (20, 2)]), |t| beliefs.get(&t).copied());
        assert_eq!(landed(&s), Some(20));
    }

    #[test]
    fn a_leader_whose_belief_leans_against_it_does_not_land() {
        // 20 is ahead of a value nobody believes in, but its own belief says
        // it is more likely wrong than right (f < ½).
        let beliefs = BTreeMap::from([(2, belief(100, 255, 0))]);
        let s = resolve_divergence(&div(&[(10, 1), (20, 2)]), |t| beliefs.get(&t).copied());
        assert_eq!(landed(&s), None);
        // The bar sits at ½: f = 127 leans against, f = 128 leans for.
        let at = |f: u8| {
            let beliefs = BTreeMap::from([(2, belief(f, 255, 0))]);
            landed(&resolve_divergence(&div(&[(10, 1), (20, 2)]), |t| {
                beliefs.get(&t).copied()
            }))
        };
        assert_eq!((at(127), at(128)), (None, Some(20)));
    }

    #[test]
    fn a_reserved_certification_entails_nothing() {
        assert_eq!(certification_rank(belief(0, 0, 6)), 0);
        assert_eq!(certification_rank(belief(0, 0, 0)), 0);
        assert_eq!(certification_rank(belief(0, 0, 5)), 5);
        let ranks: Vec<u8> = (0..6)
            .map(|c| certification_rank(belief(0, 0, c)))
            .collect();
        assert_eq!(ranks, [0, 1, 2, 3, 4, 5], "the chain is monotone by facts");
    }

    #[test]
    fn resolve_lands_decided_cells_and_keeps_open_ones() {
        let strong = belief(220, 220, 3);
        let weak = belief(140, 100, 0);
        let tie = belief(200, 200, 1);
        let beliefs = BTreeMap::from([(1, strong), (2, weak), (3, tie), (4, tie)]);
        let decided = Divergence {
            cell: cell(1, 0),
            offers: vec![(7, 1), (8, 2)],
        };
        let open = Divergence {
            cell: cell(2, 0),
            offers: vec![(5, 3), (6, 4)],
        };
        let version = Version {
            cells: BTreeMap::new(),
            contradictions: Vec::new(),
            divergences: vec![decided, open.clone()],
        };
        let (next, settled) = resolve(&version, &beliefs);
        assert_eq!(next.cells.get(&cell(1, 0)), Some(&7));
        assert_eq!(next.cells.get(&cell(2, 0)), None);
        assert_eq!(next.divergences, vec![open]);
        assert_eq!(settled.len(), 2);
    }
}

#[cfg(test)]
mod decide_tests {
    use super::*;

    fn belief(f: u8, c: u8) -> Option<CausalEdge64> {
        let mut e = CausalEdge64::ZERO;
        e.set_frequency_u8(f);
        e.set_confidence_u8(c);
        Some(e)
    }

    #[test]
    fn no_offers_and_no_believer_stay_open() {
        assert_eq!(decide::<u8, u8>(std::iter::empty()), Decision::Open);
        assert_eq!(decide([(1u8, 1u8, None), (2, 2, None)]), Decision::Open);
    }

    #[test]
    fn a_single_believed_offer_lands_and_a_doubted_one_does_not() {
        assert_eq!(
            decide([("fix", 1u8, belief(200, 100))]),
            Decision::Lands {
                value: "fix",
                by: vec![1]
            }
        );
        assert_eq!(decide([("fix", 1u8, belief(50, 100))]), Decision::Open);
    }

    /// FAILS IF: the rule sees a value that is not tied for first place, its
    /// answer is ignored, or a value nobody offered in the tie lands.
    #[test]
    fn a_tie_rule_picks_among_the_tied_values_only() {
        let (b, weak) = (belief(200, 200), belief(150, 200));
        let offers = [("c", 1u8, b), ("a", 2, b), ("b", 3, weak)];
        let with = |pick: Option<&'static str>| {
            decide_with(offers, |tied| {
                assert_eq!(tied, ["a", "c"]);
                pick
            })
        };
        let lands = |value, lane| Decision::Lands {
            value,
            by: vec![lane],
        };
        assert_eq!(with(Some("a")), lands("a", 2));
        assert_eq!(with(Some("c")), lands("c", 1));
        assert_eq!(with(Some("b")), Decision::Open, "offered, but behind");
        assert_eq!(with(None), Decision::Open);
        assert_eq!(decide(offers), Decision::Open, "no rule");
    }

    /// FAILS IF: the rule is asked where the beliefs already decide, or gets
    /// to land a value nobody believes in.
    #[test]
    fn a_tie_rule_is_not_asked_without_a_believed_tie() {
        fn never(_: &[u8]) -> Option<u8> {
            panic!("nothing to break")
        }
        let (b, weak, against) = (belief(200, 200), belief(150, 200), belief(50, 200));
        let ahead = decide_with([(1u8, 1u8, weak), (2, 2, b)], never);
        assert!(matches!(ahead, Decision::Lands { value: 2, .. }));
        for nobody in [None, against] {
            let d = decide_with([(1u8, 1u8, nobody), (2, 2, nobody)], never);
            assert_eq!(d, Decision::Open);
        }
    }

    #[test]
    fn duplicate_lanes_corroborate_once() {
        let b = belief(200, 200);
        // Lane 1 offering "a" twice must not out-corroborate lanes 2 and 3.
        let d = decide([("a", 1u8, b), ("a", 1, b), ("b", 2, b), ("b", 3, b)]);
        assert_eq!(
            d,
            Decision::Lands {
                value: "b",
                by: vec![2, 3]
            }
        );
    }
}
