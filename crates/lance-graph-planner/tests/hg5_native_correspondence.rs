//! Holy Grail V, C0 (EXO-510): a graph-selected inference figure executed
//! by the existing native relation composition, checked independently.
//!
//! The chain is:
//!
//! ```text
//! arena reading → suggested_bias → tactic_for_bias       (S8, unchanged)
//!   → supported figure for the target                     (RCR → abduction,
//!                                                          CAS → deduction)
//!   → lance_graph_xlog::support / bag_count               (one Quack query per
//!                                                          side, lowered to
//!                                                          mask-risc, over DR's
//!                                                          middle-term LocalMap)
//!   → the middle terms that derive the target
//!   → independent oracle (the #2295 figures decoded as a boolean relation)
//! ```
//!
//! The xlog body is `q(Y) :- r(X, Y), s(Y, Z)` with `X` and `Z` bound to the
//! target's ends, so its answer mask is the set of middles `Y`. A figure is
//! a choice of operands over the one `is_a` relation `R`:
//!
//! | figure | concludes | middle `m` | `r` | `s` |
//! |---|---|---|---|---|
//! | deduction (#2295 `A ∘ B`) | `S→P` | `S→m`, `m→P` | `R` | `R` |
//! | abduction (#2295 `B ∘ Aᵀ`) | `S→P` | `S→m`, `P→m` | `R` | `Rᵀ` |
//! | induction (#2295 `Aᵀ ∘ B`) | `G→P` | `m→G`, `m→P` | `Rᵀ` | `R` |
//!
//! Transposing a side swaps the columns of the pairs handed to xlog. That is
//! a relabelling of the intake, the kind xlog's own doc allows; the population
//! work (scatter, group count, the AND of the two sides) is the native fold.
//!
//! # What the native path does and does not carry
//!
//! It answers WHICH middles derive the target and HOW MANY derivations each
//! has (bag count). It carries no truth lane and no source-root lane: the NAL
//! truth and the evidence roots of a derivation still live in the planner's
//! `DerivationLedger`. The correspondence shown here is that the native
//! middles are exactly the middles of the derivation `warrant::fire` admits
//! for the same target. The truth and roots are not computed natively; that
//! is the exact gap this witness records.
//!
//! Test-only. The planner gains `lance-graph-xlog` / `lance-graph-dt64` as
//! dev-dependencies; no production code changes.

use std::collections::BTreeSet;
use std::time::Instant;

use lance_graph_contract::band_reading::EdgeProvenance;
use lance_graph_contract::class_view::ClassId;
use lance_graph_contract::epistemic_state5::{
    Certification3, Epi5Declarations, Epi5Gen, Epi5Reading, EpistemicState5, Topology2,
};
use lance_graph_contract::rail_geometry::RailAxis;
use lance_graph_contract::sensorium::suggested_bias;
use lance_graph_dt64::dr::{LocalMap, Width};
use lance_graph_planner::nars::warrant::{fire, Declared, Marker, Step, ThoughtRef};
use lance_graph_planner::nars::{
    arena_graph_signals, tactic_for_bias, BeliefArena, CStmt, ChainId, Copula, DerivationLedger,
    Law, Stamp, TacticChoice, TruthValue,
};
use lance_graph_xlog::{bag_count, ids, support, Bounds};

fn inh(s: u16, p: u16) -> CStmt {
    CStmt {
        s,
        cop: Copula::Inh,
        p,
    }
}

/// `(statement, frequency, confidence, source)`.
type Obs = (CStmt, f32, f32, u32);

/// The same epistemic problems as the Holy Grail IV witness
/// (`hg4_strategy_correspondence.rs`), restated here because test binaries
/// share no code.
struct Fixture {
    name: &'static str,
    premises: Vec<Obs>,
    target: CStmt,
    revision_velocity: f32,
}

fn explore_frontier() -> Fixture {
    Fixture {
        name: "explore",
        premises: vec![
            (inh(1, 9), 0.9, 0.15, 1),
            (inh(2, 9), 0.8, 0.25, 2),
            (inh(1, 5), 0.9, 0.45, 3),
            (inh(5, 6), 0.9, 0.55, 4),
            (inh(20, 21), 0.9, 0.65, 5),
            (inh(22, 23), 0.9, 0.75, 6),
        ],
        target: inh(1, 2),
        revision_velocity: 0.1,
    }
}

fn balanced_chain() -> Fixture {
    Fixture {
        name: "balanced",
        premises: vec![
            (inh(1, 2), 0.9, 0.9, 1),
            (inh(2, 3), 0.9, 0.9, 2),
            (inh(5, 9), 0.9, 0.9, 3),
            (inh(6, 9), 0.9, 0.9, 4),
        ],
        target: inh(1, 3),
        revision_velocity: 0.1,
    }
}

fn unresolvable() -> Fixture {
    Fixture {
        name: "unresolvable",
        premises: vec![(inh(1, 2), 0.9, 0.9, 1), (inh(4, 3), 0.9, 0.9, 2)],
        target: inh(1, 3),
        revision_velocity: 0.1,
    }
}

fn contradicted() -> Fixture {
    Fixture {
        name: "contradicted",
        premises: vec![
            (inh(1, 2), 0.9, 0.8, 1),
            (inh(1, 2), 0.2, 0.6, 2),
            (inh(2, 3), 0.9, 0.8, 3),
        ],
        target: inh(1, 3),
        revision_velocity: 0.1,
    }
}

/// Two middles derive the same deduction target: `1→2→4` and `1→3→4`.
fn two_middles() -> Fixture {
    Fixture {
        name: "two middles",
        premises: vec![
            (inh(1, 2), 0.9, 0.9, 1),
            (inh(2, 4), 0.9, 0.9, 2),
            (inh(1, 3), 0.9, 0.9, 3),
            (inh(3, 4), 0.9, 0.9, 4),
        ],
        target: inh(1, 4),
        revision_velocity: 0.1,
    }
}

// ---------------------------------------------------------------------------
// Selection (S8 as shipped) and the figure it licenses for the target
// ---------------------------------------------------------------------------

fn selected(fx: &Fixture) -> TacticChoice {
    let mut arena = BeliefArena::new();
    for &(stmt, f, c, src) in &fx.premises {
        arena.observe(stmt, TruthValue::new(f, c), Stamp::source(src));
    }
    tactic_for_bias(suggested_bias(&arena_graph_signals(
        &arena,
        fx.revision_velocity,
    )))
}

/// The figure a selected tactic applies to reach `target`, or `None` when the
/// tactic has no executable figure here. RCR is abduction. CAS focused on the
/// target's subject concludes `S→P` downward, which is deduction; its upward
/// half (induction) concludes about the parent, not the focus.
fn figure(choice: TacticChoice) -> Option<Law> {
    match choice {
        TacticChoice::Rcr => Some(Law::Abduction),
        TacticChoice::Cas => Some(Law::Deduction),
        TacticChoice::Tr | TacticChoice::Asc | TacticChoice::Cr => None,
    }
}

// ---------------------------------------------------------------------------
// The native execution
// ---------------------------------------------------------------------------

/// The `is_a` pairs, once per statement (a statement observed by two sources
/// is one tuple: the population is relationships, not observations).
fn pairs(fx: &Fixture) -> Vec<(u32, u32)> {
    let set: BTreeSet<(u32, u32)> = fx
        .premises
        .iter()
        .map(|o| (u32::from(o.0.s), u32::from(o.0.p)))
        .collect();
    set.into_iter().collect()
}

fn transposed(r: &[(u32, u32)]) -> Vec<(u32, u32)> {
    r.iter().map(|&(a, b)| (b, a)).collect()
}

/// DR's local map over every term the premises name: the middle domain.
fn middle_map(fx: &Fixture) -> LocalMap {
    let terms: BTreeSet<u64> = fx
        .premises
        .iter()
        .flat_map(|o| [u64::from(o.0.s), u64::from(o.0.p)])
        .collect();
    let terms: Vec<u64> = terms.into_iter().collect();
    LocalMap::prepare(Width::W64, &terms).expect("fixture terms fit one tile")
}

/// What the native composition returns for one target under one figure.
#[derive(Debug, PartialEq, Eq)]
struct Native {
    middles: BTreeSet<u64>,
    /// Derivations per middle, for the middles in the answer.
    counts: Vec<(u64, i64)>,
}

fn run_native(fx: &Fixture, law: Law, target: CStmt) -> Native {
    let r = pairs(fx);
    let rt = transposed(&r);
    let (left, right) = match law {
        Law::Deduction => (&r, &r),
        Law::Abduction => (&r, &rt),
        Law::Induction => (&rt, &r),
        Law::Analogy => unreachable!("analogy is not executed here"),
    };
    let mid = middle_map(fx);
    let q = Bounds {
        left: Some(u32::from(target.s)),
        right: Some(u32::from(target.p)),
    };
    let sup = support(q, left, right, &mid).expect("native support");
    let middles: BTreeSet<u64> = ids(&mid, &sup.answer).into_iter().collect();
    let all = bag_count(q, left, right, &mid).expect("native bag count");
    let counts = lance_graph_xlog::nonzero(&mid, &all);
    Native { middles, counts }
}

// ---------------------------------------------------------------------------
// Independent oracle: the #2295 figures decoded from the premises
// ---------------------------------------------------------------------------

fn oracle_middles(fx: &Fixture, law: Law, target: CStmt) -> BTreeSet<u64> {
    let mut rel = [0u64; 64];
    for o in &fx.premises {
        rel[o.0.s as usize] |= 1 << o.0.p;
    }
    let has = |a: u16, b: u16| rel[a as usize] >> b & 1 == 1;
    if target.s == target.p {
        return BTreeSet::new();
    }
    (0..64u16)
        .filter(|&m| match law {
            Law::Deduction => has(target.s, m) && has(m, target.p),
            Law::Abduction => has(target.s, m) && has(target.p, m),
            Law::Induction => has(m, target.s) && has(m, target.p),
            Law::Analogy => false,
        })
        .map(u64::from)
        .collect()
}

// ---------------------------------------------------------------------------
// The planner derivation for the same target, through warrant::fire
// ---------------------------------------------------------------------------

const CLASS: ClassId = 0x0902;
const THOUGHT: ThoughtRef = ThoughtRef {
    slot: 1,
    generation: 1,
};

/// The middles of the derivations `warrant::fire` admits for `target`.
fn planner_middles(fx: &Fixture, choice: TacticChoice, target: CStmt) -> BTreeSet<u64> {
    let mut decl = Epi5Declarations::new();
    decl.declare(
        CLASS,
        RailAxis::Taxonomy,
        Epi5Reading {
            generation: Epi5Gen::V1,
        },
    );
    let mut ledger = DerivationLedger::new();
    for &(stmt, f, c, src) in &fx.premises {
        ledger.observe(stmt, TruthValue::new(f, c), src);
    }
    let raw5 =
        EpistemicState5::new(Epi5Gen::V1, Topology2::Direct, Certification3::Associated).raw();
    let stmts: BTreeSet<(u16, u16)> = fx.premises.iter().map(|o| (o.0.s, o.0.p)).collect();
    let markers: Vec<Marker> = stmts
        .into_iter()
        .map(|(s, p)| {
            let declared = Declared {
                declarations: &decl,
                class: CLASS,
                rail: RailAxis::Taxonomy,
                provenance: EdgeProvenance::V2Stamped,
                raw5,
            };
            Marker::ground(&ledger, inh(s, p), declared, THOUGHT).expect("premise grounds")
        })
        .collect();
    let step = match choice {
        TacticChoice::Rcr => Step::Rcr,
        TacticChoice::Cas => Step::Cas(target.s),
        other => panic!("{other:?} has no executable step"),
    };
    let judgments = fire(&mut ledger, ChainId(1), THOUGHT, step, &markers).expect("fire");
    judgments
        .iter()
        .filter(|j| j.stmt == target)
        .map(|j| {
            let d = ledger.derivations()[j.derivation.0 as usize];
            // The middle is the term the two premises share that is neither
            // end of the conclusion.
            let [a, b] = d.premises;
            let shared: BTreeSet<u16> = [a.s, a.p]
                .into_iter()
                .filter(|t| *t == b.s || *t == b.p)
                .filter(|t| *t != target.s && *t != target.p)
                .collect();
            assert_eq!(shared.len(), 1, "one middle per derivation: {d:?}");
            u64::from(*shared.iter().next().unwrap())
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// The selected figure, run natively, finds exactly the middles the
/// independent decode finds and the planner derivation used.
#[test]
fn the_selected_figure_runs_natively_and_matches_both_references() {
    for (fx, want_choice, want_middles) in [
        (explore_frontier(), TacticChoice::Rcr, [9u64]),
        (balanced_chain(), TacticChoice::Cas, [2u64]),
    ] {
        let choice = selected(&fx);
        assert_eq!(choice, want_choice, "{}", fx.name);
        let law = figure(choice).expect("supported figure");

        let native = run_native(&fx, law, fx.target);
        let oracle = oracle_middles(&fx, law, fx.target);
        let planner = planner_middles(&fx, choice, fx.target);

        assert_eq!(native.middles, want_middles.into(), "{}", fx.name);
        assert_eq!(native.middles, oracle, "{}: native vs oracle", fx.name);
        assert_eq!(native.middles, planner, "{}: native vs planner", fx.name);
        assert_eq!(
            native.counts,
            [(want_middles[0], 1)],
            "{}: one derivation through the middle",
            fx.name
        );
    }
}

/// The figure is load-bearing: the operands the OTHER tactic would choose
/// find nothing for the target, natively and in the oracle alike.
#[test]
fn the_wrong_figure_finds_no_middle() {
    for (fx, wrong) in [
        (explore_frontier(), Law::Deduction),
        (balanced_chain(), Law::Abduction),
    ] {
        let native = run_native(&fx, wrong, fx.target);
        assert!(native.middles.is_empty(), "{}: {native:?}", fx.name);
        assert!(oracle_middles(&fx, wrong, fx.target).is_empty());
    }
}

/// Induction, the third #2295 figure, runs on the same path: from `1→9` and
/// `1→5` it reaches `9→5` through middle 1.
#[test]
fn induction_runs_on_the_same_native_path() {
    let fx = explore_frontier();
    let t = inh(9, 5);
    let native = run_native(&fx, Law::Induction, t);
    assert_eq!(native.middles, [1u64].into());
    assert_eq!(native.middles, oracle_middles(&fx, Law::Induction, t));
}

/// Two middles derive one target: the native bag count reports one
/// derivation through each, and the planner admits a derivation through each.
#[test]
fn several_middles_are_counted_not_collapsed() {
    let fx = two_middles();
    let choice = selected(&fx);
    assert_eq!(choice, TacticChoice::Cas);
    let native = run_native(&fx, Law::Deduction, fx.target);
    assert_eq!(native.middles, [2u64, 3].into());
    assert_eq!(native.counts, [(2, 1), (3, 1)]);
    assert_eq!(
        native.middles,
        oracle_middles(&fx, Law::Deduction, fx.target)
    );
    assert_eq!(native.middles, planner_middles(&fx, choice, fx.target));
}

/// No figure reaches the target: the native answer is empty for every
/// figure, so nothing is derived and the target stays open.
#[test]
fn an_unresolvable_target_has_no_native_middle() {
    let fx = unresolvable();
    for law in [Law::Deduction, Law::Abduction, Law::Induction] {
        assert!(
            run_native(&fx, law, fx.target).middles.is_empty(),
            "{law:?}"
        );
        assert!(oracle_middles(&fx, law, fx.target).is_empty(), "{law:?}");
    }
}

/// Where S8 selects CR, no figure is executed natively: the selection is
/// reported as unsupported rather than run as some other figure. The
/// native path would find the deduction middle if asked; it is not asked.
#[test]
fn an_unsupported_selection_runs_no_native_figure() {
    let fx = contradicted();
    let choice = selected(&fx);
    assert_eq!(choice, TacticChoice::Cr);
    assert_eq!(figure(choice), None);
    // The population a fixed order would reason through is there: the
    // contested premise is one relationship, not two.
    assert_eq!(pairs(&fx), [(1, 2), (2, 3)]);
    assert_eq!(
        run_native(&fx, Law::Deduction, fx.target).middles,
        [2u64].into()
    );
}

/// Cost of the native composition per target, reported, not asserted.
/// `--release -- --ignored --nocapture` for representative numbers.
#[test]
#[ignore = "measurement report; run explicitly"]
fn native_cost_report() {
    const N: u32 = 10_000;
    for (fx, law) in [
        (explore_frontier(), Law::Abduction),
        (balanced_chain(), Law::Deduction),
        (two_middles(), Law::Deduction),
    ] {
        let r = pairs(&fx);
        let rt = transposed(&r);
        let (left, right) = match law {
            Law::Abduction => (&r, &rt),
            _ => (&r, &r),
        };
        let t = Instant::now();
        for _ in 0..N {
            std::hint::black_box(middle_map(&fx));
        }
        let map_ns = t.elapsed().as_nanos() / u128::from(N);
        let mid = middle_map(&fx);
        let q = Bounds {
            left: Some(u32::from(fx.target.s)),
            right: Some(u32::from(fx.target.p)),
        };
        let t = Instant::now();
        for _ in 0..N {
            std::hint::black_box(support(q, left, right, &mid).expect("support"));
        }
        let support_ns = t.elapsed().as_nanos() / u128::from(N);
        let t = Instant::now();
        for _ in 0..N {
            std::hint::black_box(bag_count(q, left, right, &mid).expect("bag count"));
        }
        let count_ns = t.elapsed().as_nanos() / u128::from(N);
        println!(
            "{} {law:?}: {} tuples, {} terms | map {map_ns} ns, support {support_ns} ns, bag count {count_ns} ns",
            fx.name,
            r.len(),
            lance_graph_xlog::MidMap::len(&mid)
        );
    }
}
