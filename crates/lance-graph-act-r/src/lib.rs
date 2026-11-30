//! Deterministic ACT-R production arbitration.
//!
//! ACT-R is the cognitive architecture *Adaptive Control of Thought, Rational*.
//! This crate is not an actor or mailbox framework.
//!
//! The caller evaluates production conditions through relalg/R2IL/Quack/Mask-RISC.
//! This crate never interprets expressions, reads storage, or executes effects.
//! It chooses an eligible rule and returns a witnessed *proposal*.
//! Not a complete ACT-R implementation (no buffer timing or learning yet).

/// Address of the observed cognitive state. These local types are an experimental
/// boundary; replace with canonical lance-graph contract types before integration.
///
/// Two snapshots are the same state only when both fields agree: a thought
/// address that is reused under a new `witness_version` is a different state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Snapshot {
    pub thought_address: u128,
    pub witness_version: u64,
}

/// Rule eligibility is supplied by the sole external masking evaluator.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Candidate {
    pub rule_id: u64,
    pub eligible: bool,
    /// Expected learned usefulness of the procedure, not epistemic truth.
    pub utility: f32,
    /// ACT-R-inspired accessibility, not evidence or permission.
    pub activation: f32,
    /// The state the evaluator read when it computed `eligible`.
    /// [`arbitrate`] refuses the batch unless this equals its `snapshot`.
    pub evaluated_at: Snapshot,
}

/// An intent is not an authorized effect or committed state transition.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Decision {
    pub snapshot: Snapshot,
    pub rule_id: u64,
    pub utility: f32,
    pub activation: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    NoEligibleProduction,
    /// An eligible candidate has a NaN or infinite utility or activation.
    /// Ineligible candidates are never scored, so their values are not checked.
    InvalidScore,
    /// Two candidates in one batch carry the same `rule_id`. A [`Decision`]
    /// names the winner only by `rule_id`, so two such candidates are not
    /// distinguishable alternatives. This is production-identity admission at
    /// the arbitration boundary, not a DISTINCT over the caller's data: the
    /// same production applicable at two thought coordinates belongs in two
    /// snapshots. `rule_id` is the smallest duplicated id, so the refusal does
    /// not depend on candidate order.
    DuplicateRuleId {
        rule_id: u64,
    },
    /// A candidate was evaluated against another state than the one being
    /// arbitrated. The whole batch is refused: dropping the candidate would
    /// hide a rule whose current eligibility is unknown.
    StaleCandidate {
        rule_id: u64,
        evaluated_at: Snapshot,
    },
}

/// Deterministic arbitration: maximize utility, then activation, then prefer
/// smaller rule ID. No hidden RNG, external LLM, SQL or JSON enters this path.
///
/// The checks run in a fixed order, and the first that fails decides the
/// refusal:
///
/// 1. **Snapshot admission.** Every candidate, eligible or not, must have been
///    evaluated at `snapshot`; otherwise [`Refusal::StaleCandidate`] (the first
///    stale candidate in slice order). A decision is never stamped with a state
///    its eligibility was not computed against.
/// 2. **Production identity.** Every `rule_id` occurs once, eligible or not;
///    otherwise [`Refusal::DuplicateRuleId`].
/// 3. **Eligibility.** Ineligible candidates are skipped without reading their
///    scores, so a masked-out production needs no evaluated utility.
/// 4. **Scores.** An eligible candidate with a NaN or infinite utility or
///    activation refuses the batch with [`Refusal::InvalidScore`].
/// 5. **Selection.** No eligible candidate gives
///    [`Refusal::NoEligibleProduction`].
///
/// Allocates nothing. The identity check sorts the ids in a stack buffer up to
/// 64 candidates and compares pairs above that.
pub fn arbitrate(snapshot: Snapshot, candidates: &[Candidate]) -> Result<Decision, Refusal> {
    if let Some(stale) = candidates.iter().find(|c| c.evaluated_at != snapshot) {
        return Err(Refusal::StaleCandidate {
            rule_id: stale.rule_id,
            evaluated_at: stale.evaluated_at,
        });
    }
    if let Some(rule_id) = smallest_duplicate_rule_id(candidates) {
        return Err(Refusal::DuplicateRuleId { rule_id });
    }
    let mut best: Option<Candidate> = None;
    for &candidate in candidates.iter().filter(|c| c.eligible) {
        if !candidate.utility.is_finite() || !candidate.activation.is_finite() {
            return Err(Refusal::InvalidScore);
        }
        let replace = match best {
            None => true,
            Some(previous) => {
                candidate.utility > previous.utility
                    || (candidate.utility == previous.utility
                        && (candidate.activation > previous.activation
                            || (candidate.activation == previous.activation
                                && candidate.rule_id < previous.rule_id)))
            }
        };
        if replace {
            best = Some(candidate);
        }
    }
    let selected = best.ok_or(Refusal::NoEligibleProduction)?;
    Ok(Decision {
        snapshot,
        rule_id: selected.rule_id,
        utility: selected.utility,
        activation: selected.activation,
    })
}

/// Largest batch the identity check sorts in a stack buffer. The 64-thought
/// frontier never exceeds it; a larger batch falls back to pairwise compares.
const SORTED_IDENTITY_MAX: usize = 64;

/// The smallest `rule_id` that occurs more than once, without allocating.
///
/// Up to [`SORTED_IDENTITY_MAX`] candidates, the ids are copied into a stack
/// array, sorted and scanned for equal neighbours (`n log n`). Above it,
/// candidate pairs are compared (`n(n-1)/2`).
fn smallest_duplicate_rule_id(candidates: &[Candidate]) -> Option<u64> {
    if candidates.len() <= SORTED_IDENTITY_MAX {
        let mut ids = [0u64; SORTED_IDENTITY_MAX];
        let ids = &mut ids[..candidates.len()];
        for (slot, c) in ids.iter_mut().zip(candidates) {
            *slot = c.rule_id;
        }
        ids.sort_unstable();
        return ids.windows(2).find(|w| w[0] == w[1]).map(|w| w[0]);
    }
    let mut smallest: Option<u64> = None;
    for (i, a) in candidates.iter().enumerate() {
        if smallest.is_some_and(|s| a.rule_id >= s) {
            continue;
        }
        if candidates[i + 1..].iter().any(|b| b.rule_id == a.rule_id) {
            smallest = Some(a.rule_id);
        }
    }
    smallest
}

/// Only checks that a proposal still refers to the observed snapshot.
/// The caller must independently authorize and atomically commit any effect.
pub fn witness_matches(decision: &Decision, current: Snapshot) -> bool {
    decision.snapshot == current
}

#[cfg(test)]
mod tests {
    use super::*;
    const STATE: Snapshot = Snapshot {
        thought_address: 42,
        witness_version: 7,
    };
    const NEXT: Snapshot = Snapshot {
        thought_address: 42,
        witness_version: 8,
    };

    fn candidate(rule_id: u64, eligible: bool, utility: f32, activation: f32) -> Candidate {
        at(STATE, rule_id, eligible, utility, activation)
    }

    fn at(s: Snapshot, rule_id: u64, eligible: bool, utility: f32, activation: f32) -> Candidate {
        Candidate {
            rule_id,
            eligible,
            utility,
            activation,
            evaluated_at: s,
        }
    }

    #[test]
    fn eligible_utility_beats_ineligible_high_score() {
        let result = arbitrate(
            STATE,
            &[
                candidate(1, false, 100.0, 100.0),
                candidate(2, true, 0.7, 0.3),
            ],
        )
        .unwrap();
        assert_eq!(result.rule_id, 2);
    }

    #[test]
    fn tie_break_is_independent_of_candidate_order() {
        let a = candidate(3, true, 0.7, 0.5);
        let b = candidate(2, true, 0.7, 0.5);
        assert_eq!(arbitrate(STATE, &[a, b]).unwrap().rule_id, 2);
        assert_eq!(arbitrate(STATE, &[b, a]).unwrap().rule_id, 2);
    }

    #[test]
    fn activation_is_secondary_to_utility() {
        assert_eq!(
            arbitrate(
                STATE,
                &[candidate(1, true, 0.8, 0.1), candidate(2, true, 0.7, 0.9)]
            )
            .unwrap()
            .rule_id,
            1
        );
    }

    #[test]
    fn refuses_non_finite_eligible_scores() {
        assert_eq!(
            arbitrate(STATE, &[candidate(1, true, f32::NAN, 0.0)]),
            Err(Refusal::InvalidScore)
        );
        assert_eq!(
            arbitrate(STATE, &[candidate(1, true, 0.0, f32::INFINITY)]),
            Err(Refusal::InvalidScore)
        );
    }

    #[test]
    fn no_eligible_production_is_explicit() {
        assert_eq!(
            arbitrate(STATE, &[candidate(1, false, 1.0, 1.0)]),
            Err(Refusal::NoEligibleProduction)
        );
    }

    /// The #1615 defect: eligibility computed at v7, arbitrated at v8.
    /// Before the fix this returned a decision stamped with v8.
    #[test]
    fn stale_candidate_eligibility_is_refused() {
        assert_eq!(
            arbitrate(NEXT, &[candidate(1, true, 0.5, 0.5)]),
            Err(Refusal::StaleCandidate {
                rule_id: 1,
                evaluated_at: STATE
            })
        );
    }

    /// Silence twin: the same candidate at its own state is accepted.
    #[test]
    fn fresh_candidate_is_accepted() {
        let d = arbitrate(NEXT, &[at(NEXT, 1, true, 0.5, 0.5)]).unwrap();
        assert_eq!((d.rule_id, d.snapshot), (1, NEXT));
    }

    /// One stale candidate refuses the whole batch, even when it is ineligible
    /// and would lose: its current eligibility is unknown.
    #[test]
    fn mixed_candidate_generations_are_refused() {
        let batch = [at(NEXT, 1, true, 0.9, 0.9), at(STATE, 2, false, 0.1, 0.1)];
        assert_eq!(
            arbitrate(NEXT, &batch),
            Err(Refusal::StaleCandidate {
                rule_id: 2,
                evaluated_at: STATE
            })
        );
    }

    /// A reused thought address under a new witness version is another state.
    #[test]
    fn recycled_thought_address_is_refused() {
        let recycled = Snapshot {
            thought_address: 42,
            witness_version: 1_000,
        };
        assert!(matches!(
            arbitrate(recycled, &[candidate(1, true, 0.5, 0.5)]),
            Err(Refusal::StaleCandidate { .. })
        ));
        let other_thought = Snapshot {
            thought_address: 43,
            witness_version: 7,
        };
        assert!(matches!(
            arbitrate(other_thought, &[candidate(1, true, 0.5, 0.5)]),
            Err(Refusal::StaleCandidate { .. })
        ));
    }

    #[test]
    fn stale_decision_is_rejected_by_witness_check() {
        let decision = arbitrate(STATE, &[candidate(1, true, 0.5, 0.5)]).unwrap();
        assert!(witness_matches(&decision, STATE));
        assert!(!witness_matches(&decision, NEXT));
        assert!(!witness_matches(
            &decision,
            Snapshot {
                thought_address: 43,
                witness_version: 7
            }
        ));
    }

    #[test]
    fn duplicate_rule_id_is_refused() {
        let batch = [candidate(4, true, 0.9, 0.1), candidate(4, true, 0.2, 0.8)];
        assert_eq!(
            arbitrate(STATE, &batch),
            Err(Refusal::DuplicateRuleId { rule_id: 4 })
        );
    }

    /// Identity admission precedes eligibility: an ineligible twin still
    /// makes the identity ambiguous.
    #[test]
    fn duplicate_with_an_ineligible_twin_is_refused() {
        let batch = [candidate(4, true, 0.9, 0.1), candidate(4, false, 0.0, 0.0)];
        assert_eq!(
            arbitrate(STATE, &batch),
            Err(Refusal::DuplicateRuleId { rule_id: 4 })
        );
    }

    /// Silence twin: equal scores under distinct ids are a tie, not a
    /// duplicate.
    #[test]
    fn distinct_ids_with_equal_scores_are_accepted() {
        let batch = [candidate(4, true, 0.5, 0.5), candidate(5, true, 0.5, 0.5)];
        assert_eq!(arbitrate(STATE, &batch).unwrap().rule_id, 4);
    }

    #[test]
    fn duplicate_refusal_names_the_smallest_id_in_any_order() {
        let mut batch = [
            candidate(9, true, 0.1, 0.1),
            candidate(5, true, 0.1, 0.1),
            candidate(3, false, 0.1, 0.1),
            candidate(5, true, 0.1, 0.1),
            candidate(3, true, 0.1, 0.1),
        ];
        for _ in 0..batch.len() {
            assert_eq!(
                arbitrate(STATE, &batch),
                Err(Refusal::DuplicateRuleId { rule_id: 3 })
            );
            batch.rotate_left(1);
        }
        batch.reverse();
        assert_eq!(
            arbitrate(STATE, &batch),
            Err(Refusal::DuplicateRuleId { rule_id: 3 })
        );
    }

    /// Eligibility precedes scoring: a masked-out production is never scored.
    #[test]
    fn masked_out_non_finite_scores_are_accepted() {
        let batch = [
            candidate(1, false, f32::NAN, f32::NAN),
            candidate(2, false, f32::INFINITY, f32::NEG_INFINITY),
            candidate(3, true, 0.4, 0.4),
        ];
        assert_eq!(arbitrate(STATE, &batch).unwrap().rule_id, 3);
    }

    /// The same non-finite value on an eligible candidate refuses, whatever
    /// its position and whatever else is in the batch.
    #[test]
    fn eligible_non_finite_score_refuses_in_any_position() {
        let good = candidate(1, true, 0.9, 0.9);
        let bad = candidate(2, true, f32::NEG_INFINITY, 0.0);
        assert_eq!(arbitrate(STATE, &[good, bad]), Err(Refusal::InvalidScore));
        assert_eq!(arbitrate(STATE, &[bad, good]), Err(Refusal::InvalidScore));
    }

    #[test]
    fn empty_batch_has_no_eligible_production() {
        assert_eq!(arbitrate(STATE, &[]), Err(Refusal::NoEligibleProduction));
    }

    /// Precedence 1 before 2: a stale batch is refused as stale even when it
    /// also carries a duplicate.
    #[test]
    fn stale_snapshot_precedes_duplicate_identity() {
        let batch = [candidate(4, true, 0.5, 0.5), at(NEXT, 4, true, 0.5, 0.5)];
        assert!(matches!(
            arbitrate(STATE, &batch),
            Err(Refusal::StaleCandidate { rule_id: 4, .. })
        ));
    }

    /// Precedence 2 before 4: a duplicate is refused before any score is read.
    #[test]
    fn duplicate_identity_precedes_invalid_score() {
        let batch = [
            candidate(4, true, f32::NAN, 0.0),
            candidate(4, true, 0.5, 0.5),
        ];
        assert_eq!(
            arbitrate(STATE, &batch),
            Err(Refusal::DuplicateRuleId { rule_id: 4 })
        );
    }

    /// Precedence 2 before 5: a duplicate is refused even when nothing is
    /// eligible.
    #[test]
    fn duplicate_identity_precedes_no_eligible_production() {
        let batch = [candidate(4, false, 0.5, 0.5), candidate(4, false, 0.5, 0.5)];
        assert_eq!(
            arbitrate(STATE, &batch),
            Err(Refusal::DuplicateRuleId { rule_id: 4 })
        );
    }

    /// Precedence 4 before 5: an eligible non-finite score refuses even when
    /// it is the only eligible candidate.
    #[test]
    fn invalid_score_precedes_no_eligible_production() {
        let batch = [
            candidate(1, false, 0.5, 0.5),
            candidate(2, true, f32::NAN, 0.5),
        ];
        assert_eq!(arbitrate(STATE, &batch), Err(Refusal::InvalidScore));
    }

    /// 63 candidates (the frontier) in three orders give one decision.
    #[test]
    fn decision_is_independent_of_candidate_order_at_the_frontier() {
        let mut batch: Vec<Candidate> = (0..63u64)
            .map(|i| {
                let u = ((i * 37) % 11) as f32 / 10.0;
                let a = ((i * 13) % 7) as f32 / 10.0;
                candidate(1_000 - i, i % 5 != 0, u, a)
            })
            .collect();
        let expected = arbitrate(STATE, &batch).unwrap();
        batch.reverse();
        assert_eq!(arbitrate(STATE, &batch).unwrap(), expected);
        batch.rotate_left(17);
        assert_eq!(arbitrate(STATE, &batch).unwrap(), expected);
    }

    /// An exact tie in utility and activation falls to the smallest id, and
    /// `-0.0 == 0.0` is an exact tie.
    #[test]
    fn exact_ties_fall_to_the_smallest_rule_id() {
        let batch = [
            candidate(30, true, 0.0, 0.5),
            candidate(10, true, -0.0, 0.5),
            candidate(20, true, 0.0, 0.5),
        ];
        assert_eq!(arbitrate(STATE, &batch).unwrap().rule_id, 10);
    }

    /// The stack-sorted path (up to 64 candidates) and the pairwise path
    /// (above 64) give the same answer on either side of the boundary.
    #[test]
    fn identity_check_agrees_across_the_sorted_boundary() {
        for n in [4usize, 63, 64, 65, 130] {
            let mut batch: Vec<Candidate> = (0..n as u64)
                .map(|i| candidate(10_000 - i * 3, i % 2 == 0, 0.5, 0.5))
                .collect();
            assert!(arbitrate(STATE, &batch).is_ok(), "n = {n}: distinct ids");
            let larger = batch[0].rule_id;
            let smaller = batch[n - 1].rule_id;
            batch[n / 2].rule_id = larger;
            batch[1].rule_id = smaller;
            assert_eq!(
                arbitrate(STATE, &batch),
                Err(Refusal::DuplicateRuleId { rule_id: smaller }),
                "n = {n}"
            );
        }
    }
}
