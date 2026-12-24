//! Curiosity over beliefs whose evidence has an identity: the score is
//! `contract::exploration::FrontierEdge::curiosity`, the evidence owner is
//! `nars::belief::BeliefArena`. `NarsTruth` carries no source, so refusing a
//! copied contradiction is the arena's work (`Stamp`), not the score's.

use lance_graph_contract::exploration::{FrontierEdge, NarsTruth};
use lance_graph_planner::nars::belief::{BeliefArena, CStmt, Copula, ReviseOutcome, Stamp};
use lance_graph_planner::nars::truth::TruthValue;

fn stmt(s: u16) -> CStmt {
    CStmt {
        s,
        cop: Copula::Inh,
        p: 99,
    }
}

/// The score of a belief that has been asked about ten times.
fn curiosity(arena: &BeliefArena, s: u16) -> f32 {
    let t = arena.get(stmt(s)).expect("held").truth;
    FrontierEdge {
        source: s.to_string(),
        target: "99".into(),
        label: "is".into(),
        truth: NarsTruth {
            frequency: t.frequency,
            confidence: t.confidence,
        },
        query_count: 10,
        is_seed: true,
    }
    .curiosity()
}

/// Two beliefs, each supported by sources 0..8.
fn harvested() -> BeliefArena {
    let mut a = BeliefArena::new();
    for s in [1, 2] {
        for source in 0..8 {
            a.observe(stmt(s), TruthValue::new(0.95, 0.5), Stamp::source(source));
        }
    }
    a
}

#[test]
fn a_copied_contradiction_counts_once_and_only_where_it_was_said() {
    let mut a = harvested();
    let (quiet, other) = (curiosity(&a, 1), curiosity(&a, 2));
    let denied = TruthValue::new(0.05, 0.5);

    let first = a.observe(stmt(1), denied, Stamp::source(20));
    assert!(matches!(first, ReviseOutcome::Revised { .. }));
    let open = curiosity(&a, 1);
    assert!(open > quiet, "{open} !> {quiet}");

    for _ in 0..100 {
        let copy = a.observe(stmt(1), denied, Stamp::source(20));
        assert!(matches!(
            copy,
            ReviseOutcome::Chosen {
                kept_existing: true,
                ..
            }
        ));
    }
    assert_eq!(curiosity(&a, 1).to_bits(), open.to_bits(), "copies");
    // Can-fire half: a second, independent source does count.
    a.observe(stmt(1), denied, Stamp::source(21));
    assert!(curiosity(&a, 1) > open);
    assert_eq!(curiosity(&a, 2).to_bits(), other.to_bits(), "elsewhere");
}
