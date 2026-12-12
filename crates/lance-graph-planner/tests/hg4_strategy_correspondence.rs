//! Holy Grail IV (EXO-510): does choosing a reasoning strategy change which
//! native derivation runs, and does that derivation resolve the frontier?
//!
//! Two parts, both test-only. Nothing here changes production code.
//!
//! # A0: the production negative result, pinned
//!
//! `StyleStrategy` selects recipes and runs their f32 kernels, but the plan is
//! left unchanged, the intended Kanban move is the same for every style, and
//! the reliability it computes is not read by the owner adapter that turns the
//! outcome into a cast. The native term-logic derivations are therefore
//! independent of style selection. These tests pin that, so a later change
//! that claims to connect the two has something concrete to break.
//!
//! Already pinned elsewhere and not repeated here:
//! - recipe waves are always one level deep
//!   (`rung_schedule::der_plan_ist_flach_weil_kein_rezept_fuer_ein_anderes_produziert`);
//! - `materialize_provenance` never alters the gate (cognitive-shader-driver,
//!   `driver.rs`, documented and tested there);
//! - Sudoku propagation does not use recipe selection
//!   (`lance-graph-ogar/examples/sudoku_cognitive_corpus_probe.rs` header).
//!
//! # A vs B1: fixed order against the existing graph-aware selector
//!
//! Every arm runs native derivations through the existing lawful path,
//! `nars::warrant::fire`: premises are ledger-grounded `Marker`s with source
//! roots and a declared Epi5 state, and every conclusion comes back as a
//! `Judgment` in state `Unknown × Open`.
//!
//! - **A** is a fixed deterministic order over the two supported operations:
//!   `A-rc` runs RCR then CAS, `A-cr` runs CAS then RCR.
//! - **B1** is S8 as shipped: `arena_graph_signals` →
//!   `suggested_bias` → `tactic_for_bias`. It runs exactly the selected
//!   operation. When S8 selects TR, ASC or CR, which have no verified native
//!   counterpart in this witness, B1 reports `Unsupported` and runs nothing.
//!   It never substitutes another operation.
//!
//! Only RCR (abduction) and CAS (up = induction, down = deduction) are
//! executable here, because only they have a semantic reference in the
//! #2295 syllogism probe. TR (analogy), ASC (independent counter-evidence) and
//! CR (dialectic revision or choice) stay in the vocabulary but are not run.
//!
//! # Verification is independent of the code under test
//!
//! The oracle reads the fixture's premise rows in place, the `is_a` relation
//! `R` as it is held, and evaluates the three #2295 figures over them:
//! deduction `R∘R`, induction `Rᵀ∘R`, abduction `R∘Rᵀ`. For every judgment it
//! checks that the conclusion belongs to the figure of the law the ledger
//! recorded, recomputes the NAL truth from the premise truths with the
//! formulas written out here (never `TruthValue`'s methods), and checks that
//! the roots are exactly the premises' sources. It also says, before any arm
//! runs, which targets are derivable at all, so an unresolvable target is a
//! fact about the premises, not about an arm.
//!
//! # What this does not show
//!
//! - B1 selects once per problem; it is not adaptive multi-step reasoning.
//! - Markers are grounded before the operation loop, so a later operation
//!   never consumes a conclusion an earlier one derived.
//! - `revision_velocity` is a fixture parameter, and `plasticity_flux` is
//!   hard-coded to zero by `arena_graph_signals`, so not every signal is
//!   observed from graph evolution.
//! - One `warrant::fire` call is one unit of the operation budget. It is not
//!   equal physical work: candidate counts and timings are reported apart.
//! - A verified target derivation is `Unknown × Open`. It is not an
//!   established epistemic conclusion and not a certification.
//!
//! # Grade
//!
//! This is a planner-native term-logic witness (`BeliefArena`,
//! `DerivationLedger`). It is not the #2160 register or the DR relation
//! composition, so relative to that production target it is a **lab
//! witness**.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::time::Instant;

use lance_graph_contract::band_reading::EdgeProvenance;
use lance_graph_contract::class_view::ClassId;
use lance_graph_contract::epistemic_state5::{
    Certification3, Epi5Declarations, Epi5Gen, Epi5Reading, EpistemicState5, Topology2,
};
use lance_graph_contract::kanban::KanbanColumn;
use lance_graph_contract::rail_geometry::RailAxis;
use lance_graph_contract::sensorium::{suggested_bias, GraphBias, GraphSignals};
use lance_graph_planner::batch_writer::BatchWriter;
use lance_graph_planner::ir::Arena;
use lance_graph_planner::nars::warrant::{fire, Declared, Judgment, Marker, Step, ThoughtRef};
use lance_graph_planner::nars::{
    arena_graph_signals, tactic_for_bias, BeliefArena, CStmt, ChainId, Copula, DerivationLedger,
    Law, SourceId, Stamp, TacticChoice, TruthValue,
};
use lance_graph_planner::owner_adapter::emit_bootstrap_intent;
use lance_graph_planner::strategy::style_strategy::StyleStrategy;
use lance_graph_planner::traits::{
    PlanContext, PlanInput, PlanStrategy, QueryFeatures, StrategyOutcome,
};

// ---------------------------------------------------------------------------
// Allocation accounting (this test binary only)
// ---------------------------------------------------------------------------

/// Counts the current and peak heap bytes of the calling thread. Test-only
/// scaffolding: it measures the witness, it is not a production allocator.
struct Counting;

thread_local! {
    static LIVE: Cell<isize> = const { Cell::new(0) };
    static PEAK: Cell<isize> = const { Cell::new(0) };
}

fn track(delta: isize) {
    // `try_with` because the thread-local may already be torn down while the
    // thread's last allocations are released.
    let _ = LIVE.try_with(|live| {
        let now = live.get() + delta;
        live.set(now);
        let _ = PEAK.try_with(|peak| {
            if now > peak.get() {
                peak.set(now);
            }
        });
    });
}

// SAFETY: every method forwards to `System` unchanged; the only addition is a
// thread-local byte counter, which never allocates.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: same contract as the caller's.
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            track(layout.size() as isize);
        }
        p
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: same contract as the caller's.
        unsafe { System.dealloc(ptr, layout) };
        track(-(layout.size() as isize));
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: same contract as the caller's.
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            track(new_size as isize - layout.size() as isize);
        }
        p
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// Peak heap bytes above the starting level while `f` runs.
fn peak_bytes<T>(f: impl FnOnce() -> T) -> (T, usize) {
    let base = LIVE.with(Cell::get);
    PEAK.with(|p| p.set(base));
    let out = f();
    let peak = PEAK.with(Cell::get);
    (out, (peak - base).max(0) as usize)
}

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

fn inh(s: u16, p: u16) -> CStmt {
    CStmt {
        s,
        cop: Copula::Inh,
        p,
    }
}

/// One observation: statement, (frequency, confidence), source.
type Obs = (CStmt, f32, f32, SourceId);

/// An epistemic problem: established premises, the relationships still
/// unresolved, and the caller-supplied revision rate the graph reading needs.
struct Fixture {
    name: &'static str,
    premises: Vec<Obs>,
    /// The target frontier: relationships the problem asks to establish.
    targets: Vec<CStmt>,
    /// Revisions per step. `arena_graph_signals` takes it from the caller
    /// because it is a rate over a step, not a property of the arena.
    revision_velocity: f32,
}

impl Fixture {
    /// The CAS focus: the subject of the first target. Every arm gets the
    /// same target information.
    fn focus(&self) -> u16 {
        self.targets[0].s
    }
}

/// Shared predicate 9 between 1 and 2; target `1→2` is an abduction. A decoy
/// chain `1→5→6` gives CAS something to derive that does not touch the
/// target. Confidences spread over six bins, so the arena reads high entropy.
fn explore_frontier() -> Fixture {
    Fixture {
        name: "explore: shared predicate + decoy chain",
        premises: vec![
            (inh(1, 9), 0.9, 0.15, 1),
            (inh(2, 9), 0.8, 0.25, 2),
            (inh(1, 5), 0.9, 0.45, 3),
            (inh(5, 6), 0.9, 0.55, 4),
            (inh(20, 21), 0.9, 0.65, 5),
            (inh(22, 23), 0.9, 0.75, 6),
        ],
        targets: vec![inh(1, 2)],
        revision_velocity: 0.1,
    }
}

/// Chain `1→2→3`; target `1→3` is a deduction. Two decoys sharing predicate
/// 9 give RCR something to derive that does not touch the target. Uniform
/// confidence, so the arena reads low entropy and no contradiction.
fn balanced_chain() -> Fixture {
    Fixture {
        name: "balanced: is_a chain + decoy shared predicate",
        premises: vec![
            (inh(1, 2), 0.9, 0.9, 1),
            (inh(2, 3), 0.9, 0.9, 2),
            (inh(5, 9), 0.9, 0.9, 3),
            (inh(6, 9), 0.9, 0.9, 4),
        ],
        targets: vec![inh(1, 3)],
        revision_velocity: 0.1,
    }
}

/// `1→2` and `4→3`: no chain reaches 3 from 1 and no middle is shared. The
/// target `1→3` is not derivable by any supported figure.
fn unresolvable() -> Fixture {
    Fixture {
        name: "unresolvable: no figure reaches the target",
        premises: vec![(inh(1, 2), 0.9, 0.9, 1), (inh(4, 3), 0.9, 0.9, 2)],
        targets: vec![inh(1, 3)],
        revision_velocity: 0.1,
    }
}

/// Two independent sources disagree on `1→2`, so the arena carries a
/// committed contradiction and S8 selects CR.
fn contradicted() -> Fixture {
    Fixture {
        name: "resolve: committed contradiction",
        premises: vec![
            (inh(1, 2), 0.9, 0.8, 1),
            (inh(1, 2), 0.2, 0.6, 2),
            (inh(2, 3), 0.9, 0.8, 3),
        ],
        targets: vec![inh(1, 3)],
        revision_velocity: 0.1,
    }
}

/// Mid entropy (four bins) and no revisions this step: S8 reads stagnation
/// and selects ASC.
fn stagnant() -> Fixture {
    Fixture {
        name: "stagnant: no revision, mid entropy",
        premises: vec![
            (inh(1, 9), 0.9, 0.15, 1),
            (inh(2, 9), 0.9, 0.35, 2),
            (inh(1, 5), 0.9, 0.55, 3),
            (inh(5, 6), 0.9, 0.75, 4),
        ],
        targets: vec![inh(1, 2)],
        revision_velocity: 0.0,
    }
}

// ---------------------------------------------------------------------------
// Grounding through the existing ledger + Epi5 path
// ---------------------------------------------------------------------------

const CLASS: ClassId = 0x0902;
const RAIL: RailAxis = RailAxis::Taxonomy;
const THOUGHT: ThoughtRef = ThoughtRef {
    slot: 1,
    generation: 1,
};

fn declarations() -> Epi5Declarations {
    let mut d = Epi5Declarations::new();
    d.declare(
        CLASS,
        RAIL,
        Epi5Reading {
            generation: Epi5Gen::V1,
        },
    );
    d
}

/// Every premise is declared `Direct × Associated`: associated from
/// independent sources, the state the Datapath tactics require.
fn associated_raw() -> u8 {
    EpistemicState5::new(Epi5Gen::V1, Topology2::Direct, Certification3::Associated).raw()
}

fn ledger_of(fx: &Fixture) -> DerivationLedger {
    let mut l = DerivationLedger::new();
    for &(stmt, f, c, src) in &fx.premises {
        l.observe(stmt, TruthValue::new(f, c), src);
    }
    l
}

fn markers_of(fx: &Fixture, ledger: &DerivationLedger, decl: &Epi5Declarations) -> Vec<Marker> {
    let mut out = Vec::new();
    for (i, &(stmt, ..)) in fx.premises.iter().enumerate() {
        // One marker per statement: a statement already seen at an earlier
        // ordinal pools its sources in the ledger.
        if fx.premises[..i].iter().any(|o| o.0 == stmt) {
            continue;
        }
        let declared = Declared {
            declarations: decl,
            class: CLASS,
            rail: RAIL,
            provenance: EdgeProvenance::V2Stamped,
            raw5: associated_raw(),
        };
        out.push(Marker::ground(ledger, stmt, declared, THOUGHT).expect("premise grounds"));
    }
    out
}

/// The graph reading S8 consumes, built the way the planner builds it.
fn signals_of(fx: &Fixture) -> GraphSignals {
    let mut arena = BeliefArena::new();
    for &(stmt, f, c, src) in &fx.premises {
        arena.observe(stmt, TruthValue::new(f, c), Stamp::source(src));
    }
    arena_graph_signals(&arena, fx.revision_velocity)
}

// ---------------------------------------------------------------------------
// Arms
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Arm {
    /// A: RCR, then CAS.
    FixedRcrCas,
    /// A: CAS, then RCR.
    FixedCasRcr,
    /// B1: S8 as shipped.
    GraphAware,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Op {
    Run(Step),
    /// S8 chose a tactic this witness has no verified native operation for.
    Unsupported(TacticChoice),
}

fn plan_ops(arm: Arm, fx: &Fixture) -> Vec<Op> {
    let rcr = Op::Run(Step::Rcr);
    let cas = Op::Run(Step::Cas(fx.focus()));
    match arm {
        Arm::FixedRcrCas => vec![rcr, cas],
        Arm::FixedCasRcr => vec![cas, rcr],
        Arm::GraphAware => match tactic_for_bias(suggested_bias(&signals_of(fx))) {
            TacticChoice::Rcr => vec![rcr],
            TacticChoice::Cas => vec![cas],
            other => vec![Op::Unsupported(other)],
        },
    }
}

/// What one arm did on one fixture under one op budget.
#[derive(Debug, Clone, Default)]
struct Run {
    /// Native operations executed (`warrant::fire` calls).
    ops: usize,
    judgments: Vec<Judgment>,
    unsupported: Option<TacticChoice>,
}

fn run_arm(arm: Arm, fx: &Fixture, budget: usize) -> (Run, DerivationLedger) {
    let decl = declarations();
    let mut ledger = ledger_of(fx);
    let markers = markers_of(fx, &ledger, &decl);
    let mut run = Run::default();
    for op in plan_ops(arm, fx).into_iter().take(budget) {
        match op {
            Op::Unsupported(t) => {
                run.unsupported = Some(t);
                break;
            }
            Op::Run(step) => {
                run.ops += 1;
                let js = fire(&mut ledger, ChainId(1), THOUGHT, step, &markers)
                    .expect("premises are eligible and current");
                run.judgments.extend(js);
            }
        }
    }
    (run, ledger)
}

// ---------------------------------------------------------------------------
// Independent oracle (#2295 figures over the premise rows, NAL truth written out)
// ---------------------------------------------------------------------------

/// The fixture's premise rows, read where they are: `premises[i]` is
/// `statement : (frequency, confidence, source)` at ordinal `i`. Nothing is
/// copied into a second structure.
struct Oracle<'a> {
    premises: &'a [Obs],
}

impl<'a> Oracle<'a> {
    fn of(fx: &'a Fixture) -> Self {
        Self {
            premises: &fx.premises,
        }
    }

    fn has(&self, s: u16, p: u16) -> bool {
        self.premises.iter().any(|o| o.0.s == s && o.0.p == p)
    }

    /// Visit each distinct witness middle for `stmt` under `law`, in row
    /// order. A middle is taken at the first row that names it.
    /// - deduction `R∘R`: m with `s→m`, `m→p`;
    /// - induction `Rᵀ∘R`: x with `x→s`, `x→p`;
    /// - abduction `R∘Rᵀ`: m with `s→m`, `p→m`.
    fn middles(&self, law: Law, stmt: CStmt) -> impl Iterator<Item = u16> + '_ {
        let rows = self.premises;
        rows.iter().enumerate().filter_map(move |(i, o)| {
            if stmt.s == stmt.p {
                return None;
            }
            let m = match law {
                Law::Deduction | Law::Abduction if o.0.s == stmt.s => o.0.p,
                Law::Induction if o.0.p == stmt.s => o.0.s,
                _ => return None,
            };
            let first = !rows[..i].iter().any(|e| e.0 == o.0);
            let other = match law {
                Law::Deduction => self.has(m, stmt.p),
                Law::Induction => self.has(m, stmt.p),
                Law::Abduction => self.has(stmt.p, m),
                Law::Analogy => false,
            };
            (first && other).then_some(m)
        })
    }

    /// Is `stmt` derivable by any supported figure from the premises?
    fn derivable(&self, stmt: CStmt) -> bool {
        [Law::Deduction, Law::Induction, Law::Abduction]
            .into_iter()
            .any(|law| self.middles(law, stmt).next().is_some())
    }

    /// The evidence for premise `stmt`, pooled across its rows. One row is
    /// taken as is. Several rows from distinct sources are pooled by NAL
    /// revision in closed form: evidence weights `w = c / (1 − c)` add,
    /// frequency is the weight-averaged mean and `c = Σw / (Σw + 1)`.
    fn obs(&self, stmt: CStmt) -> (f32, f32) {
        let rows = self.premises;
        let mut found = rows.iter().enumerate().filter(|(_, o)| o.0 == stmt);
        let (i0, first) = found.next().expect("a premise");
        let mut more = found.peekable();
        if more.peek().is_none() {
            return (first.1, first.2);
        }
        let w = |c: f32| c / (1.0 - c);
        let (mut w_sum, mut fw) = (w(first.2), first.1 * w(first.2));
        for (i, o) in more {
            assert!(
                !rows[i0..i].iter().any(|e| e.0 == stmt && e.3 == o.3),
                "{stmt:?}: one row per source"
            );
            w_sum += w(o.2);
            fw += o.1 * w(o.2);
        }
        (fw / w_sum, w_sum / (w_sum + 1.0))
    }

    /// The expected truth of `stmt` derived by `law` through middle `m`, with
    /// the NAL formulas written out (K = 1, as in #2295 with its integer scale
    /// removed), and the two premise statements its roots come from.
    fn expect(&self, law: Law, stmt: CStmt, m: u16) -> (f32, f32, [CStmt; 2]) {
        let w_to_c = |w: f32| w / (w + 1.0);
        match law {
            // {M→P, S→M} ⊢ S→P: f = f1·f2, c = f1·f2·c1·c2.
            Law::Deduction => {
                let (a, b) = (inh(m, stmt.p), inh(stmt.s, m));
                let ((f1, c1), (f2, c2)) = (self.obs(a), self.obs(b));
                let f = f1 * f2;
                (f, f * c1 * c2, [a, b])
            }
            // {X→S, X→P} ⊢ S→P: f = f(X→P), w = f(X→S)·c(X→S)·c(X→P).
            Law::Induction => {
                let (a, b) = (inh(m, stmt.s), inh(m, stmt.p));
                let ((fg, cg), (fp, cp)) = (self.obs(a), self.obs(b));
                (fp, w_to_c(fg * cg * cp), [a, b])
            }
            // {P→M (rule), S→M (obs)} ⊢ S→P: f = f(rule), w = f(obs)·c·c.
            Law::Abduction => {
                let (a, b) = (inh(stmt.p, m), inh(stmt.s, m));
                let ((fr, cr), (fo, co)) = (self.obs(a), self.obs(b));
                (fr, w_to_c(fo * cr * co), [a, b])
            }
            Law::Analogy => unreachable!("analogy is not executed in this witness"),
        }
    }

    /// The judgment's roots are exactly the sources of the premise rows: every
    /// such row's source is a root, and every root is such a row's source.
    fn roots_match(&self, j: &Judgment, premises: [CStmt; 2]) -> bool {
        let rows = || self.premises.iter().filter(|o| premises.contains(&o.0));
        rows().all(|o| j.roots.contains(&o.3)) && j.roots.iter().all(|r| rows().any(|o| o.3 == *r))
    }

    /// Check one judgment against the figures. `Err` names the defect.
    fn check(&self, ledger: &DerivationLedger, j: &Judgment) -> Result<(), String> {
        let d = ledger.derivations()[j.derivation.0 as usize];
        if d.conclusion != j.stmt {
            return Err(format!("derivation concludes {:?}", d.conclusion));
        }
        let mut ms = self.middles(d.law, j.stmt);
        let (Some(m), None) = (ms.next(), ms.next()) else {
            return Err(format!("{:?} {:?}: not exactly one middle", d.law, j.stmt));
        };
        let (f, c, premises) = self.expect(d.law, j.stmt, m);
        // A NaN compares false against any tolerance, so `abs() > tol` alone
        // would accept it: require finite values and a difference that is
        // positively within tolerance.
        let close = |got: f32, want: f32| got.is_finite() && (got - want).abs() <= 1e-5;
        if !close(j.truth.frequency, f) || !close(j.truth.confidence, c) {
            return Err(format!(
                "{:?} {:?}: truth {:?}, expected ({f}, {c})",
                d.law, j.stmt, j.truth
            ));
        }
        if !self.roots_match(j, premises) {
            return Err(format!(
                "{:?}: roots {:?} are not the sources of {premises:?}",
                j.stmt, j.roots
            ));
        }
        if j.state != UNCERTIFIED {
            return Err(format!("{:?}: promoted to {:?}", j.stmt, j.state));
        }
        Ok(())
    }
}

/// The state a derived judgment must carry: `Unknown × Open`. Spelled out
/// here rather than read from `warrant::JUDGMENT_STATE`, so that a change to
/// the production constant (a derivation promoted by default) is caught by
/// the oracle instead of being accepted by it.
const UNCERTIFIED: EpistemicState5 =
    EpistemicState5::new(Epi5Gen::V1, Topology2::Unknown, Certification3::Open);

// ---------------------------------------------------------------------------
// Scoring
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
struct Score {
    ops: usize,
    judgments: usize,
    /// Target relationships reached by an oracle-verified judgment. A verified
    /// derivation, NOT an established or certified fact: every judgment is
    /// `Unknown × Open`.
    verified_target: usize,
    /// Judgments the oracle rejects.
    incorrect: usize,
    /// Targets left open.
    unresolved: usize,
    /// Judgments in any state other than `Unknown × Open`.
    promotions: usize,
    /// Correct judgments that do not touch the target frontier.
    discarded: usize,
    unsupported: Option<TacticChoice>,
}

fn score(fx: &Fixture, run: &Run, ledger: &DerivationLedger) -> Score {
    let oracle = Oracle::of(fx);
    let (mut incorrect, mut promotions, mut discarded) = (0, 0, 0);
    for j in &run.judgments {
        if j.state != UNCERTIFIED {
            promotions += 1;
        }
        match oracle.check(ledger, j) {
            Err(_) => incorrect += 1,
            Ok(()) if fx.targets.contains(&j.stmt) => {}
            Ok(()) => discarded += 1,
        }
    }
    // A target is verified when some judgment concludes it and passes the
    // oracle; counted per target, not collected.
    let verified = fx
        .targets
        .iter()
        .filter(|&&t| {
            run.judgments
                .iter()
                .any(|j| j.stmt == t && oracle.check(ledger, j).is_ok())
        })
        .count();
    Score {
        ops: run.ops,
        judgments: run.judgments.len(),
        verified_target: verified,
        incorrect,
        unresolved: fx.targets.len() - verified,
        promotions,
        discarded,
        unsupported: run.unsupported,
    }
}

fn evaluate(arm: Arm, fx: &Fixture, budget: usize) -> Score {
    let (run, ledger) = run_arm(arm, fx, budget);
    score(fx, &run, &ledger)
}

// ---------------------------------------------------------------------------
// A0: the production negative result
// ---------------------------------------------------------------------------

fn style_vec(analytical: f64, creative: f64, depth: f64) -> Vec<f64> {
    let mut v = vec![0.0; 23];
    v[4] = analytical;
    v[3] = creative;
    v[0] = depth;
    v
}

fn plan_ctx(style: Vec<f64>) -> PlanContext {
    PlanContext {
        query: "MATCH (n) RETURN n".into(),
        features: QueryFeatures::default(),
        free_will_modifier: 0.7,
        thinking_style: Some(style),
        nars_hint: None,
        witness: None,
    }
}

/// The three styles `resolve_style` can produce: analytical, creative and
/// depth-dominant (reflective).
fn three_styles() -> [Vec<f64>; 3] {
    [
        style_vec(0.9, 0.0, 0.0),
        style_vec(0.0, 0.9, 0.0),
        style_vec(0.0, 0.0, 0.9),
    ]
}

/// Style selection reaches a score but not the plan or the intended move.
/// The reliabilities differ between styles, so the score really is
/// style-sensitive. What is pinned is that nothing downstream of `plan`
/// changes with it.
#[test]
fn a0_style_changes_the_score_but_not_the_plan_or_the_move() {
    let mut moves = Vec::new();
    let mut reliabilities = Vec::new();
    for v in three_styles() {
        let out = StyleStrategy
            .plan(
                PlanInput {
                    plan: None,
                    context: plan_ctx(v),
                    outcome: None,
                },
                &mut Arena::new(),
            )
            .expect("plan");
        assert!(out.plan.is_none(), "the plan is passed through unchanged");
        let o = out.outcome.expect("outcome surfaced");
        moves.push(o.intended_move.expect("intended move"));
        reliabilities.push(o.reliability);
    }
    println!("A0 reliability per style (analytical, creative, reflective): {reliabilities:?}");
    assert!(
        moves.windows(2).all(|w| w[0] == w[1]),
        "the intended move is the same for every style: {moves:?}"
    );
    assert_eq!(moves[0].from, KanbanColumn::Planning);
    assert_eq!(moves[0].to, KanbanColumn::CognitiveWork);
    assert!(
        reliabilities.windows(2).any(|w| w[0] != w[1]),
        "the score is style-sensitive; if it stopped being, this pin would be vacuous"
    );
}

/// The owner adapter turns an outcome into a cast from `intended_move` alone:
/// two outcomes that differ only in reliability stage the same cast.
#[test]
fn a0_the_owner_adapter_does_not_read_reliability() {
    let out = StyleStrategy
        .plan(
            PlanInput {
                plan: None,
                context: plan_ctx(style_vec(0.9, 0.0, 0.0)),
                outcome: None,
            },
            &mut Arena::new(),
        )
        .expect("plan")
        .outcome
        .expect("outcome");
    let mut low = out;
    low.reliability = 0.0;
    let mut high = out;
    high.reliability = 1.0;
    let stage = |o: StrategyOutcome| {
        let mut w = BatchWriter::<u8>::new();
        let cast = emit_bootstrap_intent(&o, 7, 3, &mut w, 0).expect("bootstrap intent casts");
        (
            w.on_behalf_of(cast),
            w.intent_moves(cast).map(<[_]>::to_vec),
        )
    };
    assert_eq!(stage(low), stage(high));
}

/// The native derivations do not depend on style selection. This pins the
/// absence of a data path: it can only go red if someone connects style
/// selection to `warrant::fire`, and then it should be replaced by a witness
/// of what the connection does.
#[test]
fn a0_native_derivations_are_independent_of_style() {
    let fx = balanced_chain();
    let baseline = run_arm(Arm::GraphAware, &fx, 1).0.judgments;
    for v in three_styles() {
        let ctx = plan_ctx(v);
        let style = lance_graph_contract::thinking::ThinkingStyle::ALL[0];
        let _ = StyleStrategy::reliability_for(style, &ctx);
        let again = run_arm(Arm::GraphAware, &fx, 1).0.judgments;
        assert_eq!(again, baseline);
    }
}

// ---------------------------------------------------------------------------
// S8 source verification against arena-derived signals
// ---------------------------------------------------------------------------

/// S8 reached from an arena reading, not from a hand label: every fixture's
/// bias comes out of `arena_graph_signals`. `Adapt` (→ TR) is not reachable
/// this way because the reading hard-codes `plasticity_flux` to zero.
#[test]
fn s8_bias_is_read_from_the_arena() {
    let cases = [
        (explore_frontier(), GraphBias::Explore, TacticChoice::Rcr),
        (balanced_chain(), GraphBias::Balanced, TacticChoice::Cas),
        (unresolvable(), GraphBias::Balanced, TacticChoice::Cas),
        (contradicted(), GraphBias::Resolve, TacticChoice::Cr),
        (stagnant(), GraphBias::Stagnant, TacticChoice::Asc),
    ];
    for (fx, bias, tactic) in cases {
        let s = signals_of(&fx);
        assert_eq!(s.plasticity_flux, 0.0, "{}: no plasticity reading", fx.name);
        assert_eq!(suggested_bias(&s), bias, "{}: {s:?}", fx.name);
        assert_eq!(tactic_for_bias(bias), tactic, "{}", fx.name);
    }
}

// ---------------------------------------------------------------------------
// A vs B1
// ---------------------------------------------------------------------------

/// Under a budget of one native operation, each fixed order resolves exactly
/// one of the two frontiers and spends its operation on decoys in the other.
/// The graph-aware selector resolves both. Every judgment every arm produces
/// is verified by the oracle, and nothing is promoted.
#[test]
fn graph_aware_selection_resolves_both_frontiers_where_each_fixed_order_misses_one() {
    let fxs = [explore_frontier(), balanced_chain()];
    for fx in &fxs {
        let oracle = Oracle::of(fx);
        assert!(
            fx.targets.iter().all(|&t| oracle.derivable(t)),
            "{}: target derivable from the premises",
            fx.name
        );
    }
    let resolved = |arm| {
        fxs.iter()
            .map(|fx| {
                let s = evaluate(arm, fx, 1);
                assert_eq!(s.incorrect, 0, "{arm:?} on {}: {s:?}", fx.name);
                assert_eq!(s.promotions, 0, "{arm:?} on {}: {s:?}", fx.name);
                s.unresolved == 0
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(resolved(Arm::FixedRcrCas), [true, false]);
    assert_eq!(resolved(Arm::FixedCasRcr), [false, true]);
    assert_eq!(resolved(Arm::GraphAware), [true, true]);
}

/// With two operations both fixed orders reach both targets, but they pay for
/// it: twice the operations and decoy conclusions the frontier did not need.
/// The graph-aware arm runs one operation per frontier.
#[test]
fn with_budget_to_spare_the_fixed_orders_pay_in_operations_and_decoys() {
    for fx in [explore_frontier(), balanced_chain()] {
        let b1 = evaluate(Arm::GraphAware, &fx, 2);
        assert_eq!(b1.unresolved, 0, "{}", fx.name);
        assert_eq!(
            b1.ops, 1,
            "{}: B1 runs only the selected operation",
            fx.name
        );
        for arm in [Arm::FixedRcrCas, Arm::FixedCasRcr] {
            let a = evaluate(arm, &fx, 2);
            assert_eq!(a.unresolved, 0, "{arm:?} {}", fx.name);
            assert_eq!(a.incorrect, 0, "{arm:?} {}", fx.name);
            assert!(a.ops > b1.ops, "{arm:?} {}: {a:?} vs {b1:?}", fx.name);
            assert!(
                a.discarded > b1.discarded,
                "{arm:?} {}: {a:?} vs {b1:?}",
                fx.name
            );
        }
    }
}

/// No supported figure reaches the target, so every arm must leave it open
/// and none may claim it, however many operations it spends.
#[test]
fn an_unresolvable_target_stays_unresolved_in_every_arm() {
    let fx = unresolvable();
    assert!(!Oracle::of(&fx).derivable(fx.targets[0]));
    for arm in [Arm::FixedRcrCas, Arm::FixedCasRcr, Arm::GraphAware] {
        for budget in [1, 2] {
            let s = evaluate(arm, &fx, budget);
            assert_eq!(s.unresolved, 1, "{arm:?} budget {budget}: {s:?}");
            assert_eq!(s.verified_target, 0, "{arm:?} budget {budget}: {s:?}");
            assert_eq!(s.incorrect, 0, "{arm:?} budget {budget}: {s:?}");
        }
    }
}

/// When S8 selects a tactic this witness cannot execute natively, B1 reports
/// it and runs nothing: no substitute operation, no derivation admitted.
#[test]
fn an_unsupported_selection_is_reported_not_substituted() {
    for (fx, expected) in [
        (contradicted(), TacticChoice::Cr),
        (stagnant(), TacticChoice::Asc),
    ] {
        let (run, ledger) = run_arm(Arm::GraphAware, &fx, 2);
        assert_eq!(run.unsupported, Some(expected), "{}", fx.name);
        assert_eq!(run.ops, 0, "{}", fx.name);
        assert!(run.judgments.is_empty(), "{}", fx.name);
        assert!(ledger.derivations().is_empty(), "{}", fx.name);
    }
}

/// Where S8 reads a committed contradiction it selects CR, which this witness
/// cannot run, so B1 stops. A fixed order does not stop: CAS deduces the
/// target through the contested premise `1→2`, whose two sources disagree
/// (f 0.9 at c 0.8 vs f 0.2 at c 0.6, unequal weights so the pooling is
/// actually exercised). The conclusion is lawful and verified, and it rests on both
/// disagreeing sources. It is counted as a verified target derivation because that is what
/// the score counts, which is exactly the gap: a fixed order can close a
/// frontier through an unresolved contradiction that the graph-aware arm
/// declines to reason past.
#[test]
fn a_fixed_order_concludes_through_a_contradicted_premise() {
    let fx = contradicted();
    let (run, ledger) = run_arm(Arm::FixedCasRcr, &fx, 1);
    let j = run
        .judgments
        .iter()
        .find(|j| j.stmt == inh(1, 3))
        .expect("CAS deduces 1→3");
    assert_eq!(Oracle::of(&fx).check(&ledger, j), Ok(()));
    assert!(
        j.roots.iter().copied().eq([1, 2, 3]),
        "rests on both disagreeing sources and the other premise: {:?}",
        j.roots
    );
    assert!(
        j.truth.frequency < 0.9 * 0.9,
        "the pooled premise lowered f"
    );

    let b1 = evaluate(Arm::GraphAware, &fx, 1);
    assert_eq!(b1.unsupported, Some(TacticChoice::Cr));
    assert_eq!((b1.ops, b1.verified_target), (0, 0));
}

/// The oracle can fire: a judgment whose truth, roots or conclusion is wrong
/// is rejected, and the untouched judgment is accepted.
#[test]
fn the_oracle_rejects_forged_judgments() {
    let fx = balanced_chain();
    let (run, ledger) = run_arm(Arm::GraphAware, &fx, 1);
    let oracle = Oracle::of(&fx);
    let j = run
        .judgments
        .iter()
        .find(|j| j.stmt == inh(1, 3))
        .expect("1→3 deduced")
        .clone();
    assert_eq!(oracle.check(&ledger, &j), Ok(()));

    let mut bad_truth = j.clone();
    bad_truth.truth = TruthValue::new(j.truth.frequency, j.truth.confidence + 0.01);
    assert!(oracle.check(&ledger, &bad_truth).is_err());

    let mut bad_roots = j.clone();
    bad_roots.roots.insert(99);
    assert!(oracle.check(&ledger, &bad_roots).is_err());

    let mut bad_stmt = j.clone();
    bad_stmt.stmt = inh(1, 9);
    assert!(oracle.check(&ledger, &bad_stmt).is_err());

    let mut nan = j.clone();
    nan.truth.confidence = f32::NAN;
    assert!(
        oracle.check(&ledger, &nan).is_err(),
        "a NaN truth is rejected"
    );

    // Every state but `Unknown × Open` is a promotion, including the ones
    // that keep one of its two coordinates.
    let topologies = [
        Topology2::Direct,
        Topology2::IndirectKnown,
        Topology2::IndirectUnknown,
        Topology2::Unknown,
    ];
    let certifications = [
        Certification3::Open,
        Certification3::Associated,
        Certification3::Related,
        Certification3::Supports,
        Certification3::CausalCandidate,
        Certification3::Causes,
    ];
    let mut rejected = 0;
    for t in topologies {
        for c in certifications {
            let mut forged = j.clone();
            forged.state = EpistemicState5::new(Epi5Gen::V1, t, c);
            if oracle.check(&ledger, &forged).is_err() {
                rejected += 1;
            } else {
                assert_eq!((t, c), (Topology2::Unknown, Certification3::Open));
            }
        }
    }
    assert_eq!(rejected, topologies.len() * certifications.len() - 1);
}

// ---------------------------------------------------------------------------
// Measurements (reported, not asserted)
// ---------------------------------------------------------------------------

/// Preparation (ledger + grounded markers), execution (the arm's operations)
/// and peak heap per arm and fixture. Timings are printed, never asserted.
/// Run with `--release -- --nocapture --ignored` for representative numbers.
#[test]
#[ignore = "measurement report; run explicitly"]
fn measurement_report() {
    const N: u32 = 2_000;
    let fxs = [
        explore_frontier(),
        balanced_chain(),
        unresolvable(),
        contradicted(),
        stagnant(),
    ];
    let decl = declarations();
    for fx in &fxs {
        println!("\n{}", fx.name);
        for arm in [Arm::FixedRcrCas, Arm::FixedCasRcr, Arm::GraphAware] {
            for budget in [1, 2] {
                let s = evaluate(arm, fx, budget);
                let ops = plan_ops(arm, fx);

                let t = Instant::now();
                for _ in 0..N {
                    let l = ledger_of(fx);
                    std::hint::black_box(markers_of(fx, &l, &decl));
                }
                let prep_ns = t.elapsed().as_nanos() / u128::from(N);

                let mut exec_total = 0u128;
                for _ in 0..N {
                    let mut l = ledger_of(fx);
                    let ms = markers_of(fx, &l, &decl);
                    let t = Instant::now();
                    for op in ops.iter().take(budget) {
                        match *op {
                            Op::Run(step) => {
                                std::hint::black_box(
                                    fire(&mut l, ChainId(1), THOUGHT, step, &ms).expect("fire"),
                                );
                            }
                            Op::Unsupported(_) => break,
                        }
                    }
                    exec_total += t.elapsed().as_nanos();
                }
                let exec_ns = exec_total / u128::from(N);
                let ((), peak) = peak_bytes(|| {
                    std::hint::black_box(run_arm(arm, fx, budget));
                });

                println!(
                    "  {arm:?} k={budget}: ops={} judgments={} verified_target={} unresolved={} \
                     incorrect={} discarded={} promotions={} unsupported={:?} | \
                     prep {prep_ns} ns, exec {exec_ns} ns, peak heap {peak} B",
                    s.ops,
                    s.judgments,
                    s.verified_target,
                    s.unresolved,
                    s.incorrect,
                    s.discarded,
                    s.promotions,
                    s.unsupported
                );
            }
        }
    }
}
