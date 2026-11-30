//! Deterministic ACT-R production arbitration over the W coordinate.
//!
//! ACT-R is the cognitive architecture *Adaptive Control of Thought, Rational*.
//! This crate is not an actor or mailbox framework.
//!
//! The caller evaluates production conditions through relalg/R2IL/Quack/Mask-RISC.
//! This crate never interprets expressions, reads storage, or executes effects.
//! It chooses an eligible lane and returns a witnessed *proposal*.
//! Not a complete ACT-R implementation (no buffer timing or learning yet).
//!
//! **A candidate is a W lane.** The W coordinate is CausalEdge64's 6-bit thought
//! layer (bits 53-58): 0 is W0, main, and 1..=63 are the resident thoughts.
//! Arbitration reads the same coordinates as a DR64 row, one participation bit
//! per lane: which lanes are candidates, which are eligible and which were
//! evaluated at the snapshot are each one `u64`, and utility and activation
//! are 64-wide lanes read in place at the eligible positions. A candidate's
//! identity is its bit position, so two candidates cannot share one; the
//! (row, W) address is read, never built. A production with no W coordinate
//! refers to W0, or later to a `LazyLock` binding that amortizes its W
//! coordinate once rather than per arbitration.

/// Lanes per arbitration: the 6-bit W coordinate.
pub const LANES: usize = 64;

/// W0: main, the givens. A candidate without a W coordinate is this lane.
pub const W0: u8 = 0;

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

/// The candidates of one arbitration, by W lane. Bit `w` of each mask is lane
/// `w`; `utility[w]` and `activation[w]` are read only where `eligible` has
/// bit `w` set, so a masked-out lane needs no evaluated score.
#[derive(Clone, Copy, Debug)]
pub struct Lanes<'a> {
    /// Lanes that are candidates. Bit 0 is W0.
    pub present: u64,
    /// Candidate lanes whose production applies, from the sole external
    /// masking evaluator.
    pub eligible: u64,
    /// The state the evaluator read when it computed `eligible`. The
    /// `evaluated` mask counts only when this equals the arbitrated snapshot;
    /// otherwise no lane was evaluated there.
    pub evaluated_at: Snapshot,
    /// Lanes whose eligibility the evaluator computed at `evaluated_at`.
    pub evaluated: u64,
    /// Expected learned usefulness of the procedure, not epistemic truth.
    pub utility: &'a [f32; LANES],
    /// ACT-R-inspired accessibility, not evidence or permission.
    pub activation: &'a [f32; LANES],
}

/// An intent is not an authorized effect or committed state transition.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Decision {
    pub snapshot: Snapshot,
    /// The selected W lane.
    pub lane: u8,
    pub utility: f32,
    pub activation: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// A candidate lane was not evaluated at the arbitrated snapshot. The whole
    /// batch is refused: dropping the lane would hide a production whose
    /// current eligibility is unknown. `lane` is the lowest such lane.
    StaleCandidate {
        lane: u8,
    },
    /// A lane is eligible but not a candidate, so its identity was never
    /// admitted. `lane` is the lowest such lane.
    EligibleNotPresent {
        lane: u8,
    },
    /// An eligible lane has a NaN or infinite utility or activation. Lanes that
    /// are not eligible are never scored. `lane` is the lowest such lane.
    InvalidScore {
        lane: u8,
    },
    NoEligibleProduction,
}

/// The lowest set bit of a nonzero `mask` as a lane (`trailing_zeros` of a
/// nonzero `u64` is at most 63).
fn lowest(mask: u64) -> u8 {
    mask.trailing_zeros() as u8
}

/// Deterministic arbitration: maximize utility, then activation, then prefer
/// the smaller W lane. No hidden RNG, external LLM, SQL or JSON enters this path.
///
/// The checks run in a fixed order over the masks, and the first that fails
/// decides the refusal:
///
/// 1. **Snapshot admission.** `lanes.evaluated_at` must equal `snapshot`, and
///    every candidate lane, eligible or not, must be in `evaluated`; otherwise
///    [`Refusal::StaleCandidate`]. Lanes evaluated at another state count as
///    not evaluated, so a stale mask can never be stamped with a fresh witness.
/// 2. **Identity admission.** Every eligible lane must be a candidate;
///    otherwise [`Refusal::EligibleNotPresent`]. Two candidates cannot share
///    an identity: the identity is the bit.
/// 3. **Eligibility.** Lanes that are not eligible are skipped without reading
///    their scores.
/// 4. **Scores.** An eligible lane with a NaN or infinite utility or activation
///    refuses the batch with [`Refusal::InvalidScore`].
/// 5. **Selection.** No eligible lane gives [`Refusal::NoEligibleProduction`].
///
/// Every refusal names the lowest offending lane, so no answer depends on an
/// order the caller chose. Allocates nothing and visits only eligible lanes.
pub fn arbitrate(snapshot: Snapshot, lanes: &Lanes<'_>) -> Result<Decision, Refusal> {
    let evaluated = if lanes.evaluated_at == snapshot {
        lanes.evaluated
    } else {
        0
    };
    let stale = (lanes.present | lanes.eligible) & !evaluated;
    if stale != 0 {
        return Err(Refusal::StaleCandidate {
            lane: lowest(stale),
        });
    }
    let unadmitted = lanes.eligible & !lanes.present;
    if unadmitted != 0 {
        return Err(Refusal::EligibleNotPresent {
            lane: lowest(unadmitted),
        });
    }
    let mut best: Option<(u8, f32, f32)> = None;
    let mut rest = lanes.eligible;
    while rest != 0 {
        // Ascending lane order: an exact tie keeps the earlier, smaller lane.
        let w = lowest(rest);
        rest &= rest - 1;
        let (u, a) = (
            lanes.utility[usize::from(w)],
            lanes.activation[usize::from(w)],
        );
        if !u.is_finite() || !a.is_finite() {
            return Err(Refusal::InvalidScore { lane: w });
        }
        let replace = match best {
            None => true,
            Some((_, bu, ba)) => u > bu || (u == bu && a > ba),
        };
        if replace {
            best = Some((w, u, a));
        }
    }
    let (lane, utility, activation) = best.ok_or(Refusal::NoEligibleProduction)?;
    Ok(Decision {
        snapshot,
        lane,
        utility,
        activation,
    })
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
    const ALL: u64 = u64::MAX;

    /// Score lanes for a test: every lane starts at a NaN, so a test that
    /// forgets to set a lane it relies on fails instead of passing on zeros.
    struct Scores {
        utility: [f32; LANES],
        activation: [f32; LANES],
    }

    impl Scores {
        fn new() -> Self {
            Self {
                utility: [f32::NAN; LANES],
                activation: [f32::NAN; LANES],
            }
        }
        fn set(mut self, w: usize, u: f32, a: f32) -> Self {
            self.utility[w] = u;
            self.activation[w] = a;
            self
        }
        fn lanes(&self, present: u64, eligible: u64, evaluated: u64) -> Lanes<'_> {
            self.lanes_at(STATE, present, eligible, evaluated)
        }
        fn lanes_at(&self, at: Snapshot, present: u64, eligible: u64, evaluated: u64) -> Lanes<'_> {
            Lanes {
                present,
                eligible,
                evaluated_at: at,
                evaluated,
                utility: &self.utility,
                activation: &self.activation,
            }
        }
    }

    fn bits(ws: &[u8]) -> u64 {
        ws.iter().fold(0, |m, &w| m | 1 << w)
    }

    #[test]
    fn eligible_utility_beats_ineligible_high_score() {
        let s = Scores::new().set(1, 100.0, 100.0).set(2, 0.7, 0.3);
        let d = arbitrate(STATE, &s.lanes(bits(&[1, 2]), bits(&[2]), ALL)).unwrap();
        assert_eq!(d.lane, 2);
    }

    #[test]
    fn activation_is_secondary_to_utility() {
        let s = Scores::new().set(1, 0.8, 0.1).set(2, 0.7, 0.9);
        let m = bits(&[1, 2]);
        assert_eq!(arbitrate(STATE, &s.lanes(m, m, ALL)).unwrap().lane, 1);
    }

    /// Equal utility: the higher activation wins, even on the larger lane.
    #[test]
    fn activation_breaks_a_utility_tie() {
        let s = Scores::new().set(3, 0.5, 0.1).set(9, 0.5, 0.8);
        let m = bits(&[3, 9]);
        assert_eq!(arbitrate(STATE, &s.lanes(m, m, ALL)).unwrap().lane, 9);
    }

    /// An exact tie in utility and activation falls to the smaller lane, and
    /// `-0.0 == 0.0` is an exact tie.
    #[test]
    fn exact_ties_fall_to_the_smaller_lane() {
        let s = Scores::new()
            .set(30, 0.0, 0.5)
            .set(10, -0.0, 0.5)
            .set(20, 0.0, 0.5);
        let m = bits(&[10, 20, 30]);
        assert_eq!(arbitrate(STATE, &s.lanes(m, m, ALL)).unwrap().lane, 10);
    }

    /// A production with no W coordinate is W0, an ordinary lane.
    #[test]
    fn w0_is_an_ordinary_lane() {
        let s = Scores::new().set(usize::from(W0), 0.5, 0.5);
        let m = bits(&[W0]);
        let d = arbitrate(STATE, &s.lanes(m, m, m)).unwrap();
        assert_eq!(d.lane, W0);
        let s = s.set(63, 0.9, 0.0);
        let m = bits(&[W0, 63]);
        assert_eq!(arbitrate(STATE, &s.lanes(m, m, m)).unwrap().lane, 63);
    }

    #[test]
    fn refuses_non_finite_eligible_scores() {
        for (u, a) in [
            (f32::NAN, 0.0),
            (0.0, f32::INFINITY),
            (f32::NEG_INFINITY, 0.0),
        ] {
            let s = Scores::new().set(4, u, a);
            let m = bits(&[4]);
            assert_eq!(
                arbitrate(STATE, &s.lanes(m, m, ALL)),
                Err(Refusal::InvalidScore { lane: 4 })
            );
        }
    }

    /// Eligibility precedes scoring: a masked-out lane is never read. Every
    /// lane but 3 holds a NaN here.
    #[test]
    fn masked_out_lanes_are_never_scored() {
        let s = Scores::new().set(3, 0.4, 0.4);
        let d = arbitrate(STATE, &s.lanes(ALL, bits(&[3]), ALL)).unwrap();
        assert_eq!(d.lane, 3);
    }

    /// The lowest invalid eligible lane is named, whatever the other lanes hold.
    #[test]
    fn invalid_score_names_the_lowest_lane() {
        let s = Scores::new().set(2, 0.9, 0.9).set(40, 0.1, 0.1);
        let m = bits(&[2, 9, 40, 50]);
        assert_eq!(
            arbitrate(STATE, &s.lanes(m, m, ALL)),
            Err(Refusal::InvalidScore { lane: 9 })
        );
    }

    #[test]
    fn no_eligible_production_is_explicit() {
        let s = Scores::new().set(1, 1.0, 1.0);
        assert_eq!(
            arbitrate(STATE, &s.lanes(bits(&[1]), 0, ALL)),
            Err(Refusal::NoEligibleProduction)
        );
        assert_eq!(
            arbitrate(STATE, &s.lanes(0, 0, 0)),
            Err(Refusal::NoEligibleProduction)
        );
    }

    /// The #1615 defect in lane form: every lane evaluated, but at v7, and
    /// arbitrated at v8. A full `evaluated` mask from another state counts
    /// for nothing.
    #[test]
    fn stale_candidate_eligibility_is_refused() {
        let s = Scores::new().set(1, 0.5, 0.5);
        let m = bits(&[1]);
        assert_eq!(
            arbitrate(NEXT, &s.lanes_at(STATE, m, m, ALL)),
            Err(Refusal::StaleCandidate { lane: 1 })
        );
    }

    /// Silence twin: the same lanes evaluated at the arbitrated snapshot.
    #[test]
    fn fresh_candidate_is_accepted() {
        let s = Scores::new().set(1, 0.5, 0.5);
        let m = bits(&[1]);
        let d = arbitrate(NEXT, &s.lanes_at(NEXT, m, m, m)).unwrap();
        assert_eq!((d.lane, d.snapshot), (1, NEXT));
    }

    /// A reused thought address under a new witness version, or another
    /// thought address, is another state.
    #[test]
    fn recycled_thought_address_is_refused() {
        let s = Scores::new().set(1, 0.5, 0.5);
        let m = bits(&[1]);
        for other in [
            Snapshot {
                thought_address: 42,
                witness_version: 1_000,
            },
            Snapshot {
                thought_address: 43,
                witness_version: 7,
            },
        ] {
            assert_eq!(
                arbitrate(other, &s.lanes(m, m, ALL)),
                Err(Refusal::StaleCandidate { lane: 1 })
            );
        }
    }

    /// One stale lane refuses the whole batch, even when it is ineligible and
    /// would lose: its current eligibility is unknown.
    #[test]
    fn a_stale_ineligible_lane_refuses_the_batch() {
        let s = Scores::new().set(1, 0.9, 0.9);
        let present = bits(&[1, 2]);
        assert_eq!(
            arbitrate(NEXT, &s.lanes_at(NEXT, present, bits(&[1]), bits(&[1]))),
            Err(Refusal::StaleCandidate { lane: 2 })
        );
    }

    /// Identity admission: a lane eligible without being a candidate.
    #[test]
    fn an_eligible_lane_must_be_a_candidate() {
        let s = Scores::new().set(5, 0.5, 0.5).set(6, 0.5, 0.5);
        assert_eq!(
            arbitrate(STATE, &s.lanes(bits(&[5]), bits(&[5, 6]), ALL)),
            Err(Refusal::EligibleNotPresent { lane: 6 })
        );
    }

    /// Precedence 1 before 2: a lane both unadmitted and stale is stale.
    #[test]
    fn snapshot_admission_precedes_identity_admission() {
        let s = Scores::new().set(6, 0.5, 0.5);
        assert_eq!(
            arbitrate(STATE, &s.lanes(0, bits(&[6]), 0)),
            Err(Refusal::StaleCandidate { lane: 6 })
        );
    }

    /// Precedence 2 before 4: an unadmitted lane is refused before any score
    /// is read (every score here is a NaN).
    #[test]
    fn identity_admission_precedes_scores() {
        let s = Scores::new();
        assert_eq!(
            arbitrate(STATE, &s.lanes(bits(&[1]), bits(&[1, 2]), ALL)),
            Err(Refusal::EligibleNotPresent { lane: 2 })
        );
    }

    /// Precedence 4 before 5: an invalid score on the only eligible lane.
    #[test]
    fn invalid_score_precedes_no_eligible_production() {
        let s = Scores::new();
        let m = bits(&[7]);
        assert_eq!(
            arbitrate(STATE, &s.lanes(m, m, ALL)),
            Err(Refusal::InvalidScore { lane: 7 })
        );
    }

    /// Over all 64 lanes the answer equals an independent oracle: sort every
    /// eligible lane by (utility desc, activation desc, lane asc), take the
    /// first.
    #[test]
    fn selection_matches_a_sorted_oracle_at_full_width() {
        let mut s = Scores::new();
        for w in 0..LANES {
            s = s.set(
                w,
                ((w * 37) % 11) as f32 / 10.0,
                ((w * 13) % 7) as f32 / 10.0,
            );
        }
        for eligible in [ALL, 0xAAAA_AAAA_AAAA_AAAA, 0x8000_0000_0000_0001, 1 << 17] {
            let d = arbitrate(STATE, &s.lanes(ALL, eligible, ALL)).unwrap();
            let mut order: Vec<usize> = (0..LANES).filter(|w| eligible >> w & 1 == 1).collect();
            order.sort_by(|&x, &y| {
                s.utility[y]
                    .total_cmp(&s.utility[x])
                    .then(s.activation[y].total_cmp(&s.activation[x]))
                    .then(x.cmp(&y))
            });
            assert_eq!(usize::from(d.lane), order[0], "eligible {eligible:#x}");
        }
    }

    #[test]
    fn stale_decision_is_rejected_by_witness_check() {
        let s = Scores::new().set(1, 0.5, 0.5);
        let m = bits(&[1]);
        let decision = arbitrate(STATE, &s.lanes(m, m, m)).unwrap();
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
}
