//! Holy Grail V, C0 (EXO-510): a graph-selected inference figure executed
//! by the existing native relation fold, in the #2160 register shape.
//!
//! The chain is:
//!
//! ```text
//! arena reading → suggested_bias → tactic_for_bias       (S8, unchanged)
//!   → supported figure for the target                     (RCR → abduction,
//!                                                          CAS → deduction)
//!   → one cube relation, read through a view             (xlog Cube: scan,
//!                                                          bind, join)
//!   → Cube::support (mask) and Cube::bag_count (counts)  at the cube's own
//!                                                          positions
//!   → checked position by position against an independent count over the
//!     fixture's lanes, and against warrant::fire's derivations
//! ```
//!
//! # The register shape
//!
//! A fixture is `identity[index].key : identity[index].value`: the `is_a`
//! edge lane is the key, and frequency, confidence and source are value lanes
//! at the same ordinal. A repeated edge is a second ordinal, never merged:
//! the relation is a bag. The term domain is declared by the fixture in the
//! order the intake places it; nothing is sorted.
//!
//! The edge lane enters the cube once (`Cube::new`). A figure is a choice of
//! which column is bound and which is joined, over that one relation:
//!
//! | figure | concludes | middle `m` | left side | right side |
//! |---|---|---|---|---|
//! | deduction (#2295 `A ∘ B`) | `S→P` | `S→m`, `m→P` | col 0 = S, join col 1 | col 1 = P, join col 0 |
//! | abduction (#2295 `B ∘ Aᵀ`) | `S→P` | `S→m`, `P→m` | col 0 = S, join col 1 | col 0 = P, join col 1 |
//! | induction (#2295 `Aᵀ ∘ B`) | `G→P` | `m→G`, `m→P` | col 1 = G, join col 0 | col 1 = P, join col 0 |
//!
//! Transposition is which column is read; no lane is copied. The answer is
//! the cube's mask and count over its positions. The checks read each
//! position in place and decode a position only at the edge, through DR's
//! tile view (`TileMap::global` / `local`).
//!
//! # What the native path does and does not carry
//!
//! It answers which middles derive the target and how many derivations each
//! has, as a bag: a repeated premise counts twice. It carries no truth lane
//! and no source roots: those live in the planner's `DerivationLedger`, which
//! pools a repeated statement into one premise. The correspondence shown here
//! is at the middle term (support bit and derivation), not a native truth or
//! root computation.
//!
//! Test-only. The planner has `lance-graph-xlog` / `lance-graph-dt64` as
//! dev-dependencies; no production code changes.

use std::time::Instant;

use lance_graph_contract::band_reading::EdgeProvenance;
use lance_graph_contract::class_view::ClassId;
use lance_graph_contract::epistemic_state5::{
    Certification3, Epi5Declarations, Epi5Gen, Epi5Reading, EpistemicState5, Topology2,
};
use lance_graph_contract::rail_geometry::RailAxis;
use lance_graph_contract::sensorium::suggested_bias;
use lance_graph_dt64::dr::{Frame, LocalMap, MapTable, Width};
use lance_graph_planner::nars::warrant::{fire, Declared, Marker, Step, ThoughtRef};
use lance_graph_planner::nars::{
    arena_graph_signals, tactic_for_bias, BeliefArena, CStmt, ChainId, Copula, DerivationLedger,
    Law, Stamp, TacticChoice, TruthValue,
};
use lance_graph_xlog::cube::Cube;

const TILE: u32 = 0;

fn inh(s: u32, p: u32) -> CStmt {
    CStmt {
        s: s as u16,
        cop: Copula::Inh,
        p: p as u16,
    }
}

/// One epistemic problem in register form. `edges[i] : truth[i]` is one row.
struct Fixture {
    name: &'static str,
    /// Key lane: the `is_a` edge at each ordinal.
    edges: &'static [(u32, u32)],
    /// Value lanes at the same ordinal: frequency, confidence, source.
    truth: &'static [(f32, f32, u32)],
    /// The term domain, in intake order.
    terms: &'static [u64],
    target: (u32, u32),
    revision_velocity: f32,
}

fn explore_frontier() -> Fixture {
    Fixture {
        name: "explore",
        edges: &[(1, 9), (2, 9), (1, 5), (5, 6), (20, 21), (22, 23)],
        truth: &[
            (0.9, 0.15, 1),
            (0.8, 0.25, 2),
            (0.9, 0.45, 3),
            (0.9, 0.55, 4),
            (0.9, 0.65, 5),
            (0.9, 0.75, 6),
        ],
        terms: &[1, 9, 2, 5, 6, 20, 21, 22, 23],
        target: (1, 2),
        revision_velocity: 0.1,
    }
}

fn balanced_chain() -> Fixture {
    Fixture {
        name: "balanced",
        edges: &[(1, 2), (2, 3), (5, 9), (6, 9)],
        truth: &[(0.9, 0.9, 1), (0.9, 0.9, 2), (0.9, 0.9, 3), (0.9, 0.9, 4)],
        terms: &[1, 2, 3, 5, 9, 6],
        target: (1, 3),
        revision_velocity: 0.1,
    }
}

fn unresolvable() -> Fixture {
    Fixture {
        name: "unresolvable",
        edges: &[(1, 2), (4, 3)],
        truth: &[(0.9, 0.9, 1), (0.9, 0.9, 2)],
        terms: &[1, 2, 4, 3],
        target: (1, 3),
        revision_velocity: 0.1,
    }
}

/// `1→2` is held twice, by two sources that disagree.
fn contradicted() -> Fixture {
    Fixture {
        name: "contradicted",
        edges: &[(1, 2), (1, 2), (2, 3)],
        truth: &[(0.9, 0.8, 1), (0.2, 0.6, 2), (0.9, 0.8, 3)],
        terms: &[1, 2, 3],
        target: (1, 3),
        revision_velocity: 0.1,
    }
}

/// Two middles derive one target: `1→2→4` and `1→3→4`.
fn two_middles() -> Fixture {
    Fixture {
        name: "two middles",
        edges: &[(1, 2), (2, 4), (1, 3), (3, 4)],
        truth: &[(0.9, 0.9, 1), (0.9, 0.9, 2), (0.9, 0.9, 3), (0.9, 0.9, 4)],
        terms: &[1, 2, 4, 3],
        target: (1, 4),
        revision_velocity: 0.1,
    }
}

// ---------------------------------------------------------------------------
// Selection (S8 as shipped) and the figure it licenses for the target
// ---------------------------------------------------------------------------

fn selected(fx: &Fixture) -> TacticChoice {
    let mut arena = BeliefArena::new();
    for (&(s, p), &(f, c, src)) in fx.edges.iter().zip(fx.truth) {
        arena.observe(inh(s, p), TruthValue::new(f, c), Stamp::source(src));
    }
    tactic_for_bias(suggested_bias(&arena_graph_signals(
        &arena,
        fx.revision_velocity,
    )))
}

/// The figure a selected tactic applies to reach the target, or `None` when
/// the tactic has no executable figure here. RCR is abduction. CAS focused on
/// the target's subject concludes `S→P` downward, which is deduction.
fn figure(choice: TacticChoice) -> Option<Law> {
    match choice {
        TacticChoice::Rcr => Some(Law::Abduction),
        TacticChoice::Cas => Some(Law::Deduction),
        TacticChoice::Tr | TacticChoice::Asc | TacticChoice::Cr => None,
    }
}

// ---------------------------------------------------------------------------
// The native execution: one cube relation, the figure as a view
// ---------------------------------------------------------------------------

/// The intake: the fixture's term domain as DR's tile, and its edge lane as
/// the cube's one relation.
fn intake(fx: &Fixture) -> (MapTable, Frame, Cube) {
    let mut table = MapTable::new(1, 1);
    table.advance(
        1,
        1,
        vec![(
            TILE,
            Some(LocalMap::prepare(Width::W64, fx.terms).expect("terms fit one tile")),
        )],
    );
    let frame = table.seal();
    let cube = Cube::new(&table, &frame, TILE, &[fx.edges]).expect("the edge lane enters once");
    (table, frame, cube)
}

/// The cube's answer for one target under one figure: the support mask and
/// the per-position derivation count, both over the cube's positions.
fn run_native(
    cube: &mut Cube,
    table: &MapTable,
    law: Law,
    (a, b): (u32, u32),
) -> (Vec<u64>, Vec<i64>) {
    // (bound column, join column) of the left side and of the right side.
    let ((lb, lj), (rb, rj)) = match law {
        Law::Deduction => ((0, 1), (1, 0)),
        Law::Abduction => ((0, 1), (0, 1)),
        Law::Induction => ((1, 0), (1, 0)),
        Law::Analogy => unreachable!("analogy is not executed here"),
    };
    let left = cube.scan(0).expect("scan");
    let left = cube.bind(table, left, lb, a).expect("bind left");
    let right = cube.scan(0).expect("scan");
    let right = cube.bind(table, right, rb, b).expect("bind right");
    let join = cube.join(left, lj, right, rj).expect("join");
    let support = cube.support(table, join).expect("support");
    let bag = cube.bag_count(table, join).expect("bag count");
    (support, bag)
}

fn bit(mask: &[u64], p: usize) -> bool {
    mask.get(p / 64).is_some_and(|w| w >> (p % 64) & 1 == 1)
}

fn popcount(mask: &[u64]) -> u32 {
    mask.iter().map(|w| w.count_ones()).sum()
}

// ---------------------------------------------------------------------------
// Independent oracle: the #2295 figure counted over the edge lane in place
// ---------------------------------------------------------------------------

/// Derivations of `(a, b)` through term `m` under `law`: the number of rows
/// holding the left premise times the number holding the right premise. The
/// edge lane is read where it is; a repeated edge counts once per ordinal.
fn oracle_count(fx: &Fixture, law: Law, (a, b): (u32, u32), m: u32) -> i64 {
    let rows = |e: (u32, u32)| fx.edges.iter().filter(|&&x| x == e).count() as i64;
    match law {
        Law::Deduction => rows((a, m)) * rows((m, b)),
        Law::Abduction => rows((a, m)) * rows((b, m)),
        Law::Induction => rows((m, a)) * rows((m, b)),
        Law::Analogy => 0,
    }
}

/// Every position of the tile agrees with the oracle: the count equals it, and
/// the support bit is set exactly where the count is positive. Returns the
/// number of positions with a derivation.
fn agrees(
    fx: &Fixture,
    table: &MapTable,
    frame: &Frame,
    law: Law,
    t: (u32, u32),
    native: &(Vec<u64>, Vec<i64>),
) -> usize {
    let map = table.map(frame, TILE).expect("tile");
    let (support, bag) = native;
    let mut hit = 0;
    for (p, &count) in bag.iter().enumerate().take(map.len()) {
        let m = map.global(p as u8).expect("held position") as u32;
        let want = oracle_count(fx, law, t, m);
        assert_eq!(count, want, "{} {law:?}: count at term {m}", fx.name);
        assert_eq!(
            bit(support, p),
            want > 0,
            "{} {law:?}: support at term {m}",
            fx.name
        );
        hit += usize::from(want > 0);
    }
    hit
}

// ---------------------------------------------------------------------------
// The planner derivation for the same target, through warrant::fire
// ---------------------------------------------------------------------------

const CLASS: ClassId = 0x0902;
const THOUGHT: ThoughtRef = ThoughtRef {
    slot: 1,
    generation: 1,
};

/// Every derivation `warrant::fire` admits for the target goes through a
/// middle whose support bit is set. Returns how many it admitted.
fn planner_through_support(
    fx: &Fixture,
    choice: TacticChoice,
    table: &MapTable,
    frame: &Frame,
    support: &[u64],
) -> u32 {
    let mut decl = Epi5Declarations::new();
    decl.declare(
        CLASS,
        RailAxis::Taxonomy,
        Epi5Reading {
            generation: Epi5Gen::V1,
        },
    );
    let mut ledger = DerivationLedger::new();
    for (&(s, p), &(f, c, src)) in fx.edges.iter().zip(fx.truth) {
        ledger.observe(inh(s, p), TruthValue::new(f, c), src);
    }
    let raw5 =
        EpistemicState5::new(Epi5Gen::V1, Topology2::Direct, Certification3::Associated).raw();
    // One marker per statement: an edge repeated at a later ordinal is the
    // same statement, which the ledger has already pooled.
    let markers: Vec<Marker> = fx
        .edges
        .iter()
        .enumerate()
        .filter(|&(i, e)| !fx.edges[..i].contains(e))
        .map(|(_, &(s, p))| {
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
    let target = inh(fx.target.0, fx.target.1);
    let step = match choice {
        TacticChoice::Rcr => Step::Rcr,
        TacticChoice::Cas => Step::Cas(target.s),
        other => panic!("{other:?} has no executable step"),
    };
    let judgments = fire(&mut ledger, ChainId(1), THOUGHT, step, &markers).expect("fire");
    let map = table.map(frame, TILE).expect("tile");
    let mut admitted = 0;
    for j in judgments.iter().filter(|j| j.stmt == target) {
        let d = ledger.derivations()[j.derivation.0 as usize];
        let [a, b] = d.premises;
        // The middle is the term both premises name that is neither end of
        // the conclusion.
        let middle = [a.s, a.p]
            .into_iter()
            .find(|&t| (t == b.s || t == b.p) && t != target.s && t != target.p)
            .expect("a middle term");
        let p = map.local(u64::from(middle)).expect("middle is held") as usize;
        assert!(
            bit(support, p),
            "{}: planner middle {middle} has no support bit",
            fx.name
        );
        admitted += 1;
    }
    admitted
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// The selected figure, run on the cube, agrees with the oracle at every
/// position and with every derivation the planner admits.
#[test]
fn the_selected_figure_runs_natively_and_matches_both_references() {
    for (fx, want_choice, want_middle) in [
        (explore_frontier(), TacticChoice::Rcr, 9u64),
        (balanced_chain(), TacticChoice::Cas, 2u64),
    ] {
        let choice = selected(&fx);
        assert_eq!(choice, want_choice, "{}", fx.name);
        let law = figure(choice).expect("supported figure");
        let (table, frame, mut cube) = intake(&fx);
        let native = run_native(&mut cube, &table, law, fx.target);

        assert_eq!(
            agrees(&fx, &table, &frame, law, fx.target, &native),
            1,
            "{}",
            fx.name
        );
        let map = table.map(&frame, TILE).unwrap();
        let p = map.local(want_middle).unwrap() as usize;
        assert!(bit(&native.0, p), "{}: middle {want_middle}", fx.name);
        assert_eq!(native.1[p], 1, "{}: one derivation", fx.name);
        assert_eq!(
            planner_through_support(&fx, choice, &table, &frame, &native.0),
            popcount(&native.0),
            "{}: one planner derivation per supported middle",
            fx.name
        );
    }
}

/// The figure is load-bearing: the columns the OTHER tactic would read find
/// nothing for the target.
#[test]
fn the_wrong_figure_finds_no_middle() {
    for (fx, wrong) in [
        (explore_frontier(), Law::Deduction),
        (balanced_chain(), Law::Abduction),
    ] {
        let (table, frame, mut cube) = intake(&fx);
        let native = run_native(&mut cube, &table, wrong, fx.target);
        assert_eq!(popcount(&native.0), 0, "{}", fx.name);
        assert_eq!(agrees(&fx, &table, &frame, wrong, fx.target, &native), 0);
    }
}

/// Induction, the third #2295 figure, is the same relation read through the
/// other column: from `1→9` and `1→5` it reaches `9→5` through middle 1.
#[test]
fn induction_reads_the_same_relation_through_the_other_column() {
    let fx = explore_frontier();
    let (table, frame, mut cube) = intake(&fx);
    let t = (9, 5);
    let native = run_native(&mut cube, &table, Law::Induction, t);
    assert_eq!(agrees(&fx, &table, &frame, Law::Induction, t, &native), 1);
    let p = table.map(&frame, TILE).unwrap().local(1).unwrap() as usize;
    assert!(bit(&native.0, p));
}

/// Two middles derive one target: one derivation through each, and the
/// planner admits one through each.
#[test]
fn several_middles_are_counted_not_collapsed() {
    let fx = two_middles();
    let choice = selected(&fx);
    assert_eq!(choice, TacticChoice::Cas);
    let (table, frame, mut cube) = intake(&fx);
    let native = run_native(&mut cube, &table, Law::Deduction, fx.target);
    assert_eq!(
        agrees(&fx, &table, &frame, Law::Deduction, fx.target, &native),
        2
    );
    assert_eq!(native.1.iter().sum::<i64>(), 2);
    assert_eq!(
        planner_through_support(&fx, choice, &table, &frame, &native.0),
        2
    );
}

/// A repeated premise is a second row of the bag: the cube counts two
/// derivations through its middle. The planner's ledger pools the two
/// observations into one premise, so it admits one derivation there; that
/// difference is the ledger's pooling, recorded here, not hidden.
#[test]
fn a_repeated_premise_counts_twice_in_the_bag() {
    let fx = contradicted();
    let (table, frame, mut cube) = intake(&fx);
    let native = run_native(&mut cube, &table, Law::Deduction, fx.target);
    assert_eq!(
        agrees(&fx, &table, &frame, Law::Deduction, fx.target, &native),
        1
    );
    let p = table.map(&frame, TILE).unwrap().local(2).unwrap() as usize;
    assert_eq!(native.1[p], 2, "1→2 held twice, 2→3 once");
    assert_eq!(
        planner_through_support(&fx, TacticChoice::Cas, &table, &frame, &native.0),
        1,
        "the ledger pools the repeated statement"
    );
}

/// No figure reaches the target: the support is empty under every figure.
#[test]
fn an_unresolvable_target_has_no_native_middle() {
    let fx = unresolvable();
    for law in [Law::Deduction, Law::Abduction, Law::Induction] {
        let (table, frame, mut cube) = intake(&fx);
        let native = run_native(&mut cube, &table, law, fx.target);
        assert_eq!(popcount(&native.0), 0, "{law:?}");
        assert_eq!(
            agrees(&fx, &table, &frame, law, fx.target, &native),
            0,
            "{law:?}"
        );
    }
}

/// Where S8 selects CR, no figure is executed: the selection is reported as
/// unsupported rather than run as another figure.
#[test]
fn an_unsupported_selection_runs_no_native_figure() {
    let fx = contradicted();
    let choice = selected(&fx);
    assert_eq!(choice, TacticChoice::Cr);
    assert_eq!(figure(choice), None);
}

/// Cost of the native fold per target, reported, not asserted.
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
        let t = Instant::now();
        for _ in 0..N {
            std::hint::black_box(intake(&fx));
        }
        let intake_ns = t.elapsed().as_nanos() / u128::from(N);
        let (table, _frame, mut cube) = intake(&fx);
        let t = Instant::now();
        for _ in 0..N {
            std::hint::black_box(run_native(&mut cube, &table, law, fx.target));
        }
        let query_ns = t.elapsed().as_nanos() / u128::from(N);
        println!(
            "{} {law:?}: {} rows, {} terms | intake {intake_ns} ns, view + support + bag count {query_ns} ns",
            fx.name,
            fx.edges.len(),
            fx.terms.len(),
        );
    }
}
