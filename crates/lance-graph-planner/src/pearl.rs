//! **D-PEARL-PROD-0 — Pearl's ladder, in and out of `CausalEdge64`.**
//!
//! An edge enters with one `EpistemicState5` (bits 59..63). Its Pearl
//! projection (bits 40..42) selects which existing operator runs. The operator
//! measures, and only the measurement decides whether bits 59..63 change.
//!
//! ```text
//! CausalEdge64 ──bits 40..42──► reason ──► Measured ──revise──► bits 59..63
//!
//!     SO  ► observational folds   (certification::CertificationModel::observational_certification)
//!     PO  ► executed trial arms   (CertificationModel::causes)
//!     SPO ► counterfactual replay (crate::chain_counterfactual::counterfactual_replay)
//!     SP  ► SO direction vs PO direction (causal_edge::CausalMask::simpsons_paradox_risk)
//! ```
//!
//! It lives in this crate because this is the crate that depends on both
//! `lance-graph-contract` (the certification obligations, `EpistemicState5`)
//! and `causal-edge` (`CausalEdge64`), the same reason
//! [`crate::chain_counterfactual`] lives here.
//!
//! # The write-back rule
//!
//! - **Certification only rises, and only to what the operator computed.** SO
//!   can earn at most `CausalCandidate`. PO is the only path to `Causes`, and
//!   only from executed randomized arms. SPO and SP earn nothing: a
//!   counterfactual reaction and a confounding diagnostic are evidence beside
//!   the certification, not certifications.
//! - **Topology changes only through [`hydrate`] and [`dehydrate`]**:
//!   `IndirectUnknown` becomes `IndirectKnown` when both bindings `A → B` and
//!   `B → Y` exist in the sealed chain under the edge's own predicate, and
//!   falls back when no `B` has both. Proposing a candidate is not evidence,
//!   and neither is a step of another relation between the same nodes.
//! - **Only bits 59..63 move.** The projection, mantissa, frequency and
//!   confidence of the edge are inputs, never outputs.
//! - **Evidence speaks for its own relation.** A model that names the relation
//!   it is about ([`CertificationModel::about`]) neither raises nor lowers an
//!   edge of another one. A model that names none is not checked.
//! - **A pass cannot be asserted.** [`Measured`] has private fields; only
//!   [`reason`] produces one, by running the operator.
//!
//! # Measured on the probe that shaped this module
//!
//! `cognitive-shader-driver/examples/pearl_ladder_probe.rs` (D-PEARL-IO-0):
//! the counterfactual replay's verdict is a NARS revision over step
//! frequencies, so a cut can raise the terminal frequency; the reaction keeps
//! both frequencies. One-at-a-time removal is not the causal test: under
//! Y = A or B, removing A where B holds changes nothing while the trial
//! certifies `Causes`.

use causal_edge::{CausalEdge64, CausalMask};
use lance_graph_contract::band_reading::EdgeProvenance;
use lance_graph_contract::certification::{
    compare, CertificationModel, CertifiedRelation, NotGrounded, PopulationMask,
};
use lance_graph_contract::class_view::ClassId;
use lance_graph_contract::epistemic_state5::{
    Certification3, Epi5Declarations, Epi5Gen, Epi5ReadError, EpistemicState5, Topology2,
};
use lance_graph_contract::rail_geometry::RailAxis;
use lance_graph_contract::revision::{CounterfactualVerdict, EvidentialEffect, RevisionVerdict};

use crate::chain_counterfactual::{counterfactual_replay, CutContext, Verdict};
use crate::chain_replay::ChainStep;

/// The operator bits 40..42 select.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Operation {
    /// `SO`: observational folds.
    Association,
    /// `PO`: executed randomized arms.
    Intervention,
    /// `SPO`: counterfactual replay with one route cut.
    Counterfactual,
    /// `SP`: observational direction against interventional direction.
    ConfounderCheck,
    /// A projection with no operator (`None`, `O`, `P`, `S`).
    NoOperator(CausalMask),
}

impl Operation {
    /// The operator a projection selects.
    #[must_use]
    pub fn of(mask: CausalMask) -> Self {
        match mask {
            CausalMask::SO => Operation::Association,
            CausalMask::PO => Operation::Intervention,
            CausalMask::SPO => Operation::Counterfactual,
            CausalMask::SP => Operation::ConfounderCheck,
            other => Operation::NoOperator(other),
        }
    }
}

/// Why an operator could not decide.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ungrounded {
    /// A certification fold lacked what it needs.
    Model(NotGrounded),
    /// A counterfactual was asked for without a sealed chain.
    NoChain,
    /// A counterfactual was asked for without an edit.
    NoEdit,
    /// The edit names no step of the chain.
    CutOutOfRange(usize),
    /// The replay refused (sequence reservation).
    Replay,
    /// One direction of the confounder check is a tie.
    NoDirection,
    /// The projection selects no operator.
    NoOperator,
    /// The model's evidence is about another relation. It was not read.
    OtherRelation,
}

/// What one route cut did to the chain's answer, with both frequencies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reaction {
    /// The verdict changed.
    LoadBearing { factual: u8, counterfactual: u8 },
    /// The truth moved, the verdict did not.
    TruthOnly { factual: u8, counterfactual: u8 },
    /// Nothing moved.
    Inert { frequency: u8 },
}

impl Reaction {
    /// Classify a cut from the two arms' terminal truths `(frequency,
    /// confidence)`. Inert means both terminal truths are equal; the arms'
    /// lengths are not compared, because a cut always removes a step.
    #[must_use]
    pub fn classify(load_bearing: bool, factual: (u8, u8), counterfactual: (u8, u8)) -> Self {
        let (f, c) = (factual.0, counterfactual.0);
        if load_bearing {
            Reaction::LoadBearing {
                factual: f,
                counterfactual: c,
            }
        } else if factual != counterfactual {
            Reaction::TruthOnly {
                factual: f,
                counterfactual: c,
            }
        } else {
            Reaction::Inert { frequency: f }
        }
    }

    /// The counterfactual verdict this cut supports for the CUT STEP, the
    /// middle leg of the Gadamer docket (`revision::RevisionVerdict`).
    /// `factual_consistent` is the verdict of the uncut chain.
    ///
    /// - `LoadBearing` from a consistent factual chain → `Necessary`: the
    ///   conclusion breaks without the step.
    /// - `LoadBearing` from an inconsistent factual chain → `Dispensable`:
    ///   removing the step REPAIRS the chain, so it is not needed for a
    ///   consistent conclusion. Never `Necessary`, or a harmful step would
    ///   make a revision acceptable.
    /// - `Inert` → `Dispensable`: removing it changed nothing.
    /// - `TruthOnly` → `NotRun`: the truth moved but the verdict did not.
    ///   How that maps is an open decision (O23); until it is made the docket
    ///   stays incomplete, so this never reads as `Necessary` or `Dispensable`.
    ///
    /// Scope: one cut judges one step. A claim resting on several steps needs
    /// the claim ↔ step map before a step's verdict becomes the claim's.
    #[must_use]
    pub fn verdict(self, factual_consistent: bool) -> CounterfactualVerdict {
        match self {
            Reaction::LoadBearing { .. } if factual_consistent => CounterfactualVerdict::Necessary,
            Reaction::LoadBearing { .. } | Reaction::Inert { .. } => {
                CounterfactualVerdict::Dispensable
            }
            Reaction::TruthOnly { .. } => CounterfactualVerdict::NotRun,
        }
    }
}

/// A counterfactual edit. The base chain is never modified; the operator
/// replays it with the edit applied.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Edit {
    /// No edit.
    None,
    /// Mask one route (one step) of the chain.
    CutStep(usize),
}

/// The sealed evidence an operator may read. Read-only.
///
/// Generic over the population's mask width: `u64` holds 64 units, `[u64; N]`
/// holds `64 * N`. The operators do not depend on the width.
pub struct Evidence<'a, M: PopulationMask = u64> {
    /// The sealed population, with any executed randomized arms.
    pub model: &'a CertificationModel<M>,
    /// The sealed chain, for counterfactual replay.
    pub chain: Option<Chain<'a>>,
}

/// A sealed chain for the counterfactual replay.
#[derive(Clone, Copy)]
pub struct Chain<'a> {
    /// The recorded steps.
    pub steps: &'a [ChainStep],
    /// The replay's seed edge.
    pub seed: CausalEdge64,
    /// Tables, owner, sequence base and verdict bar, shared by both arms.
    pub cx: CutContext<'a>,
}

/// The result of running one operator. Only [`reason`] constructs it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Measured {
    edge: CausalEdge64,
    operation: Operation,
    /// The relation the evidence is about, when it says.
    about: Option<CertifiedRelation>,
    earned: Option<Certification3>,
    ungrounded: Option<Ungrounded>,
    reaction: Option<Reaction>,
    /// Whether the uncut chain was consistent (set with `reaction`).
    factual_consistent: Option<bool>,
    confounded: Option<bool>,
    counterfactual_terminal: Option<CausalEdge64>,
}

impl Measured {
    fn new(edge: CausalEdge64, operation: Operation) -> Self {
        Measured {
            edge,
            operation,
            about: None,
            earned: None,
            ungrounded: None,
            reaction: None,
            factual_consistent: None,
            confounded: None,
            counterfactual_terminal: None,
        }
    }

    /// The edge the operator measured. [`revise`] writes back to this edge
    /// and no other.
    #[must_use]
    pub fn edge(&self) -> CausalEdge64 {
        self.edge
    }
    /// The operator that ran.
    #[must_use]
    pub fn operation(&self) -> Operation {
        self.operation
    }
    /// Whether the evidence may move this edge under `reading`. The terms are
    /// checked by [`reason`]; the class is known only here.
    fn applies(&self, reading: &Reading<'_>) -> bool {
        self.ungrounded != Some(Ungrounded::OtherRelation)
            && self.about.is_none_or(|r| r.class == reading.class)
    }
    /// The certification the operator computed, if any. It holds for the class
    /// the evidence is about; [`revise`] checks that class.
    #[must_use]
    pub fn earned(&self) -> Option<Certification3> {
        self.earned
    }
    /// Why the operator could not decide, if it could not.
    #[must_use]
    pub fn ungrounded(&self) -> Option<Ungrounded> {
        self.ungrounded
    }
    /// The counterfactual reaction (`SPO` only).
    #[must_use]
    pub fn reaction(&self) -> Option<Reaction> {
        self.reaction
    }
    /// The counterfactual verdict for the cut step: [`Reaction::verdict`],
    /// or `NotRun` when no cut ran (another operator, or ungrounded).
    #[must_use]
    pub fn counterfactual_verdict(&self) -> CounterfactualVerdict {
        match (self.reaction, self.factual_consistent) {
            (Some(r), Some(consistent)) => r.verdict(consistent),
            _ => CounterfactualVerdict::NotRun,
        }
    }
    /// The docket this measurement completes (D-CGW-4): the gate's
    /// `effect` paired with the counterfactual leg this cut measured.
    ///
    /// The leg comes only from [`counterfactual_verdict`](Self::counterfactual_verdict),
    /// so `Necessary` cannot be supplied by hand. The verdict is the value
    /// the Rubicon word (`KanbanColumn::advance_on_revision`, registered by
    /// DT64) decides on: an acceptable docket advances the cycle to
    /// `Commit`, landing the counterfactual thought in W0. It never moves
    /// bits 59..63 here; [`revise`] stays the only certification write, and
    /// `PO` stays the only path to `Causes`.
    #[must_use]
    pub fn revision_verdict(&self, effect: EvidentialEffect) -> RevisionVerdict {
        RevisionVerdict {
            effect,
            counterfactual: self.counterfactual_verdict(),
        }
    }
    /// Whether the observational and interventional directions disagree
    /// (`SP` only).
    #[must_use]
    pub fn confounded(&self) -> Option<bool> {
        self.confounded
    }
    /// The counterfactual arm's terminal edge, tagged −6. Witness only;
    /// [`revise`] never writes it back.
    #[must_use]
    pub fn counterfactual_terminal(&self) -> Option<CausalEdge64> {
        self.counterfactual_terminal
    }
}

/// Run the operator the edge's projection selects. Reads bits 40..42 and
/// nothing else of the edge: the epistemic state, mantissa and truth are not
/// inputs to the choice.
///
/// When the model says which relation it is about, its terms must be the
/// edge's; otherwise the operators that read the model report
/// [`Ungrounded::OtherRelation`]. The counterfactual reads the chain and not
/// the model.
#[must_use]
pub fn reason<M: PopulationMask>(edge: CausalEdge64, ev: &Evidence<'_, M>, edit: Edit) -> Measured {
    let op = Operation::of(edge.causal_mask());
    let mut out = Measured::new(edge, op);
    let m = ev.model;
    out.about = m.about;
    let own_terms =
        |r: CertifiedRelation| (r.s, r.p, r.o) == (edge.s_idx(), edge.p_idx(), edge.o_idx());
    let reads_model = matches!(
        op,
        Operation::Association | Operation::Intervention | Operation::ConfounderCheck
    );
    if reads_model && !m.about.is_none_or(own_terms) {
        out.ungrounded = Some(Ungrounded::OtherRelation);
        return out;
    }
    match op {
        Operation::Association => match m.sourced() {
            Err(e) => out.ungrounded = Some(Ungrounded::Model(e)),
            Ok(()) => {
                let c = m.observational_certification();
                if c != Certification3::Open {
                    out.earned = Some(c);
                } else if let Err(e) = m.associated() {
                    // No rung earned anything, and the weakest one could not
                    // even compare: missing evidence, not a negative result.
                    out.ungrounded = Some(Ungrounded::Model(e));
                }
            }
        },
        Operation::Intervention => match m.causes() {
            Ok(true) => out.earned = Some(Certification3::Causes),
            Ok(false) => {}
            Err(e) => out.ungrounded = Some(Ungrounded::Model(e)),
        },
        Operation::Counterfactual => {
            let Some(chain) = ev.chain else {
                out.ungrounded = Some(Ungrounded::NoChain);
                return out;
            };
            let Edit::CutStep(i) = edit else {
                out.ungrounded = Some(Ungrounded::NoEdit);
                return out;
            };
            match counterfactual_replay(chain.steps, i, chain.seed, chain.cx) {
                None => out.ungrounded = Some(Ungrounded::CutOutOfRange(i)),
                Some(Err(_)) => out.ungrounded = Some(Ungrounded::Replay),
                Some(Ok(cf)) => {
                    let f = cf.factual.last().map_or(0, |r| r.edge.frequency_u8());
                    let c = cf
                        .counterfactual
                        .last()
                        .map_or(0, |r| r.edge.frequency_u8());
                    out.reaction = Some(Reaction::classify(
                        cf.role.is_load_bearing(),
                        (f, conf(&cf.factual)),
                        (c, conf(&cf.counterfactual)),
                    ));
                    out.factual_consistent = Some(cf.role.factual == Verdict::Consistent);
                    out.counterfactual_terminal = cf.counterfactual.last().map(|r| r.edge);
                }
            }
        }
        Operation::ConfounderCheck => {
            let obs = direction(
                &m.outcome,
                &m.universe.intersection(&m.exposed),
                &m.universe.difference(&m.exposed),
            );
            let trial = direction(
                &m.outcome,
                &m.trial.intersection(&m.assigned),
                &m.trial.difference(&m.assigned),
            );
            match (obs, trial) {
                (Ok(Some(so)), Ok(Some(po))) => {
                    out.confounded = Some(CausalMask::simpsons_paradox_risk(so, po));
                }
                (Err(e), _) | (_, Err(e)) => out.ungrounded = Some(Ungrounded::Model(e)),
                _ => out.ungrounded = Some(Ungrounded::NoDirection),
            }
        }
        Operation::NoOperator(_) => out.ungrounded = Some(Ungrounded::NoOperator),
    }
    out
}

/// The terminal confidence of a replay trace.
fn conf(trace: &[crate::chain_replay::ReplayTraceRow]) -> u8 {
    trace.last().map_or(0, |r| r.edge.confidence_u8())
}

/// The direction triad `simpsons_paradox_risk` reads: bit 2 set when the
/// outcome is rarer in the exposed group. `None` on a tie.
fn direction<M: PopulationMask>(outcome: &M, a: &M, b: &M) -> Result<Option<u8>, NotGrounded> {
    if compare(outcome, a, b, true)? {
        Ok(Some(0b000))
    } else if compare(outcome, b, a, true)? {
        Ok(Some(0b100))
    } else {
        Ok(None)
    }
}

/// The declared reading an edge's bits 59..63 are projected through: whose
/// class and rail declare `EpistemicState5`, and where the edge came from.
#[derive(Clone, Copy)]
pub struct Reading<'a> {
    /// The declarations.
    pub declarations: &'a Epi5Declarations,
    /// The edge's class.
    pub class: ClassId,
    /// The rail the class declared the reading on.
    pub rail: RailAxis,
    /// Where the edge's bits came from.
    pub provenance: EdgeProvenance,
}

impl Reading<'_> {
    /// The relation `edge` states, for evidence that is gathered about it.
    #[must_use]
    pub fn relation(&self, edge: CausalEdge64) -> CertifiedRelation {
        CertifiedRelation {
            class: self.class,
            s: edge.s_idx(),
            p: edge.p_idx(),
            o: edge.o_idx(),
        }
    }

    fn project(&self, edge: CausalEdge64) -> Result<EpistemicState5, Epi5ReadError> {
        self.declarations.project_state5(
            self.class,
            self.rail,
            Epi5Gen::V1,
            edge.epistemic_raw5(),
            self.provenance,
        )
    }
}

fn stamp(edge: CausalEdge64, state: EpistemicState5) -> CausalEdge64 {
    edge.with_epistemic_raw5(state.raw())
}

/// Write a measurement back to the edge it measured. Certification rises to
/// what the operator earned when that is strictly stronger; nothing else
/// moves, and nothing is ever lowered. Evidence about another relation moves
/// nothing.
///
/// Takes no edge: the write goes to [`Measured::edge`], so one measurement
/// cannot promote a different edge.
///
/// # Errors
///
/// The edge's bits 59..63 do not project under `reading`.
pub fn revise(m: &Measured, reading: Reading<'_>) -> Result<CausalEdge64, Epi5ReadError> {
    let edge = m.edge;
    let state = reading.project(edge)?;
    let current = state.certification();
    let next = match m.earned {
        Some(c) if m.applies(&reading) && c != current && c.entails(current) => c,
        _ => current,
    };
    Ok(stamp(edge, state.with_certification(next)))
}

/// Re-check a written certification against the evidence that is left,
/// for example after a source was withdrawn from the ledger. The counterpart
/// of [`revise`]: certification falls to what the operator still earns, and
/// to `Open` when the remaining evidence no longer grounds the fold or the
/// fold is refuted. Nothing is ever raised, and nothing else moves.
///
/// Only the measuring operators re-justify. `SPO` and `SP` earn nothing, and a
/// projection with no operator measures nothing, so for them the edge is
/// returned unchanged. The measurement must come from the edge's own
/// operator; `reason` guarantees that, since it reads the edge's projection.
///
/// Evidence about another relation says nothing about this certificate, so it
/// takes nothing away either.
///
/// # Errors
///
/// The edge's bits 59..63 do not project under `reading`.
pub fn retract(m: &Measured, reading: Reading<'_>) -> Result<CausalEdge64, Epi5ReadError> {
    let edge = m.edge;
    let state = reading.project(edge)?;
    let current = state.certification();
    if !m.applies(&reading) {
        return Ok(edge);
    }
    let still = match m.operation {
        Operation::Association | Operation::Intervention => {
            m.earned.unwrap_or(Certification3::Open)
        }
        Operation::Counterfactual | Operation::ConfounderCheck | Operation::NoOperator(_) => {
            return Ok(edge);
        }
    };
    let next = if still != current && current.entails(still) {
        still
    } else {
        current
    };
    Ok(stamp(edge, state.with_certification(next)))
}

/// What a candidate intermediate B turned out to be.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hydration {
    /// No binding of B to the path exists in the sealed chain under the
    /// edge's predicate.
    ProposedOnly,
    /// One of `A → B`, `B → Y` exists.
    Partial,
    /// Both bindings exist.
    Hydrated,
}

/// The topology gate. `IndirectUnknown` becomes `IndirectKnown` only when both
/// bindings `a → b` and `b → y` are present in the sealed chain. Certification
/// never moves here.
///
/// A binding is a step whose recorded edge has the queried edge's predicate:
/// the step must be this relation's, as the path must be this edge's own. A
/// step of another relation between the same nodes (an `is_a` edge, an
/// inheritance edge) is not a binding.
///
/// # Errors
///
/// The edge's bits 59..63 do not project under `reading`.
pub fn hydrate(
    edge: CausalEdge64,
    (a, b, y): (u8, u8, u8),
    sealed: &[ChainStep],
    reading: Reading<'_>,
) -> Result<(CausalEdge64, Hydration), Epi5ReadError> {
    let p = edge.p_idx();
    let has = |s: u8, o: u8| {
        sealed
            .iter()
            .any(|(_, e)| e.s_idx() == s && e.p_idx() == p && e.o_idx() == o)
    };
    let found = match (has(a, b), has(b, y)) {
        (true, true) => Hydration::Hydrated,
        (false, false) => Hydration::ProposedOnly,
        _ => Hydration::Partial,
    };
    let state = reading.project(edge)?;
    // The path must be this edge's own: `a → y` is the relation being hydrated.
    let own_path = edge.s_idx() == a && edge.o_idx() == y;
    if own_path && found == Hydration::Hydrated && state.topology() == Topology2::IndirectUnknown {
        Ok((
            stamp(edge, state.with_topology(Topology2::IndirectKnown)),
            found,
        ))
    } else {
        Ok((edge, found))
    }
}

/// Re-check a written topology against the sealed chain that is left, for
/// example after a step was withdrawn. The counterpart of [`hydrate`]:
/// `IndirectKnown` falls to `IndirectUnknown` when no intermediate has both
/// bindings any more. Nothing is ever raised, and nothing else moves.
///
/// For diagnosis after a contradiction or a withdrawal. Never call it
/// automatically: over a chain that is only partly loaded it lowers edges that
/// still stand.
///
/// It takes no intermediate, because losing one says nothing while another
/// still connects the edge's ends. A binding is what [`hydrate`] calls one, so
/// an edge is lowered exactly when `hydrate` would find no intermediate for it.
///
/// `sealed` must hold every step of the relation that still stands: a step that
/// was left out reads as withdrawn. As in `hydrate`, a step counts whatever its
/// own bits 53..63 say. The caller leaves out suppositions of a thought lane,
/// and stored conclusions that have lost their own support.
///
/// # Errors
///
/// The edge's bits 59..63 do not project under `reading`.
pub fn dehydrate(
    edge: CausalEdge64,
    sealed: &[ChainStep],
    reading: Reading<'_>,
) -> Result<CausalEdge64, Epi5ReadError> {
    let state = reading.project(edge)?;
    if state.topology() != Topology2::IndirectKnown {
        return Ok(edge);
    }
    // The nodes `a` leads to and the nodes that lead to `y`, one bit each.
    let (mut from_a, mut to_y) = ([0u64; 4], [0u64; 4]);
    let bit = |node: u8| (usize::from(node >> 6), 1u64 << (node & 63));
    for (_, e) in sealed.iter().filter(|(_, e)| e.p_idx() == edge.p_idx()) {
        if e.s_idx() == edge.s_idx() {
            let (word, b) = bit(e.o_idx());
            from_a[word] |= b;
        }
        if e.o_idx() == edge.o_idx() {
            let (word, b) = bit(e.s_idx());
            to_y[word] |= b;
        }
    }
    if from_a.iter().zip(&to_y).any(|(a, y)| a & y != 0) {
        Ok(edge)
    } else {
        Ok(stamp(edge, state.with_topology(Topology2::IndirectUnknown)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chain_counterfactual::DEFAULT_FREQUENCY_BAR;
    use crate::chain_replay::ComposeTables;
    use causal_edge::edge::InferenceType;
    use causal_edge::layout::EPISTEMIC_MASK;
    use causal_edge::tables::NarsTables;
    use causal_edge::PlasticityState;
    use lance_graph_contract::causal_audit::SupportBasis;
    use lance_graph_contract::certification::ModelBuilder;
    use lance_graph_contract::epistemic_state5::Epi5Reading;

    const A: u8 = 10;
    const B: u8 = 20;
    const Y: u8 = 30;
    const PREDICATE: u8 = 0x91;
    const CLASS: ClassId = 0x0902;
    const RAIL: RailAxis = RailAxis::Taxonomy;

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

    fn reading(d: &Epi5Declarations) -> Reading<'_> {
        Reading {
            declarations: d,
            class: CLASS,
            rail: RAIL,
            provenance: EdgeProvenance::V2Stamped,
        }
    }

    fn edge(s: u8, o: u8, freq: u8, conf: u8, mask: CausalMask) -> CausalEdge64 {
        CausalEdge64::pack(
            s,
            PREDICATE,
            o,
            freq,
            conf,
            mask,
            causal_edge::Orientation::from_code(0b101),
            InferenceType::Deduction,
            PlasticityState::S_HOT,
            0,
        )
    }

    /// The queried relation `A → Y` under projection `mask`, at a given state.
    fn query(mask: CausalMask, c: Certification3, t: Topology2) -> CausalEdge64 {
        stamp(
            edge(A, Y, 200, 200, mask),
            EpistemicState5::new(Epi5Gen::V1, t, c),
        )
    }

    fn with_mask(mut e: CausalEdge64, mask: CausalMask) -> CausalEdge64 {
        e.set_causal_mask(mask);
        e
    }

    fn state(e: CausalEdge64) -> (Topology2, Certification3) {
        let s = EpistemicState5::decode(Epi5Gen::V1, e.epistemic_raw5()).expect("valid code");
        (s.topology(), s.certification())
    }

    /// Associated pooled and after the robustness mask, lowered in stratum 1:
    /// observationally `Related`, not `Supports`.
    fn related_population() -> ModelBuilder {
        let mut b = ModelBuilder::new();
        b.cell(0, true, 5, 4);
        b.cell(0, false, 5, 1);
        b.cell(1, true, 3, 1);
        b.cell(1, false, 3, 2);
        b.sources(SupportBasis::DirectlyObserved, &[1, 2]);
        b
    }

    fn robust_association() -> ModelBuilder {
        let mut b = ModelBuilder::new();
        b.cell(0, true, 5, 4);
        b.cell(0, false, 5, 1);
        b.sources(SupportBasis::DirectlyObserved, &[1, 2]);
        b
    }

    fn add_positive_trial(b: &mut ModelBuilder) {
        b.arm(true, 6, 5);
        b.arm(false, 6, 1);
        b.sources(SupportBasis::InterventionBacked, &[10, 11]);
    }

    fn with_trial(mut b: ModelBuilder) -> CertificationModel {
        add_positive_trial(&mut b);
        b.build()
    }

    /// The mediated chain `A → B → Y`, measured: weak first step, strong
    /// second. Cutting `B → Y` drops below the bar; cutting `A → B` raises it.
    fn chain_steps() -> Vec<ChainStep> {
        vec![
            (PREDICATE, edge(A, B, 40, 220, CausalMask::SPO)),
            (PREDICATE, edge(B, Y, 250, 220, CausalMask::SPO)),
        ]
    }

    fn compose_tables() -> [Box<[u8; 256 * 256]>; 3] {
        let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
        core::array::from_fn(|_| {
            let mut t = Box::new([0u8; 256 * 256]);
            for v in t.iter_mut() {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
                *v = ((x >> 33) % 256) as u8;
            }
            t
        })
    }

    struct Replay {
        tables: NarsTables,
        compose: [Box<[u8; 256 * 256]>; 3],
        steps: Vec<ChainStep>,
    }

    impl Replay {
        fn new() -> Self {
            Replay {
                tables: NarsTables::build(1),
                compose: compose_tables(),
                steps: chain_steps(),
            }
        }

        fn chain(&self) -> Chain<'_> {
            Chain {
                steps: &self.steps,
                seed: edge(A, Y, 200, 200, CausalMask::SPO),
                cx: CutContext {
                    tables: &self.tables,
                    compose: ComposeTables {
                        s: &self.compose[0],
                        p: &self.compose[1],
                        o: &self.compose[2],
                    },
                    owner: 3,
                    base_seq: 100,
                    bar: DEFAULT_FREQUENCY_BAR,
                },
            }
        }

        fn evidence<'a>(&'a self, model: &'a CertificationModel) -> Evidence<'a> {
            Evidence {
                model,
                chain: Some(self.chain()),
            }
        }
    }

    /// Run one operator under `mask` and write it back.
    fn step(
        e: CausalEdge64,
        mask: CausalMask,
        ev: &Evidence<'_>,
        edit: Edit,
        d: &Epi5Declarations,
    ) -> (CausalEdge64, Measured) {
        let e = with_mask(e, mask);
        let m = reason(e, ev, edit);
        (revise(&m, reading(d)).expect("declared"), m)
    }

    /// Y = A or B per unit; the counterfactual edit is a mask.
    struct OrGate {
        a: u64,
        b: u64,
    }

    impl OrGate {
        fn but_for(&self, unit: u64, disabled: u64) -> bool {
            let b = self.b & !disabled;
            ((self.a | b) ^ ((self.a & !unit) | b)) & unit != 0
        }
    }

    fn overdetermined_trial() -> (CertificationModel, OrGate) {
        let mut b = ModelBuilder::new();
        let (a_and_b, _) = b.arm(true, 3, 3);
        let (a_only, _) = b.arm(true, 3, 3);
        let (b_only, _) = b.arm(false, 3, 3);
        b.arm(false, 3, 0);
        b.sources(SupportBasis::InterventionBacked, &[10, 11]);
        (
            b.build(),
            OrGate {
                a: a_and_b | a_only,
                b: a_and_b | b_only,
            },
        )
    }

    /// Fails if a withdrawn source leaves its certification standing: after
    /// one of the two observational sources is withdrawn the fold no longer
    /// grounds, and `retract` lowers the edge to `Open`.
    #[test]
    fn retract_lowers_a_certification_whose_support_was_withdrawn() {
        let d = declarations();
        let mut model = related_population().build();
        let e = query(
            CausalMask::SO,
            Certification3::Open,
            Topology2::IndirectKnown,
        );
        let ev = Evidence {
            model: &model,
            chain: None,
        };
        let written = revise(&reason(e, &ev, Edit::None), reading(&d)).unwrap();
        assert_eq!(state(written).1, Certification3::Related);

        model
            .ledger
            .withdraw_source(lance_graph_contract::causal_audit::EvidenceSourceId(1));
        let ev = Evidence {
            model: &model,
            chain: None,
        };
        let m = reason(written, &ev, Edit::None);
        assert!(m.ungrounded().is_some());
        let after = retract(&m, reading(&d)).unwrap();
        assert_eq!(
            state(after),
            (Topology2::IndirectKnown, Certification3::Open)
        );
        assert_eq!(after.0 & !EPISTEMIC_MASK, written.0 & !EPISTEMIC_MASK);
    }

    /// The silence twin: with the evidence intact, or with only an unrelated
    /// source withdrawn, `retract` changes nothing; and it never raises.
    #[test]
    fn retract_never_raises_and_ignores_unrelated_withdrawals() {
        let d = declarations();
        let mut model = related_population().build();
        let e = query(
            CausalMask::SO,
            Certification3::Related,
            Topology2::IndirectKnown,
        );
        model
            .ledger
            .withdraw_source(lance_graph_contract::causal_audit::EvidenceSourceId(99));
        let ev = Evidence {
            model: &model,
            chain: None,
        };
        assert_eq!(
            retract(&reason(e, &ev, Edit::None), reading(&d)).unwrap(),
            e
        );

        // Earned is stronger than the written code: no raise.
        let low = query(
            CausalMask::SO,
            Certification3::Associated,
            Topology2::IndirectKnown,
        );
        assert_eq!(
            retract(&reason(low, &ev, Edit::None), reading(&d)).unwrap(),
            low
        );

        // An operator that earns nothing leaves the edge alone.
        let spo = query(
            CausalMask::SPO,
            Certification3::Causes,
            Topology2::IndirectKnown,
        );
        let empty = ModelBuilder::new().build();
        let ev = Evidence {
            model: &empty,
            chain: None,
        };
        assert_eq!(
            retract(&reason(spo, &ev, Edit::CutStep(0)), reading(&d)).unwrap(),
            spo
        );
    }

    /// The CUI BONO script: the edge leaves with a different state only where
    /// an operator earned it.
    #[test]
    fn cui_bono_script_moves_the_state_only_where_evidence_earned_it() {
        let d = declarations();
        let rp = Replay::new();
        let model = with_trial(related_population());
        let ev = rp.evidence(&model);
        let start = query(
            CausalMask::SO,
            Certification3::Related,
            Topology2::IndirectUnknown,
        );

        let (e, m) = step(start, CausalMask::SO, &ev, Edit::None, &d);
        assert_eq!(m.earned(), Some(Certification3::Related));
        assert_eq!(
            state(e),
            (Topology2::IndirectUnknown, Certification3::Related)
        );

        let (e, h) = hydrate(e, (A, B, Y), &rp.steps, reading(&d)).unwrap();
        assert_eq!(h, Hydration::Hydrated);
        assert_eq!(
            state(e),
            (Topology2::IndirectKnown, Certification3::Related)
        );

        let (e, m) = step(e, CausalMask::PO, &ev, Edit::None, &d);
        assert_eq!(m.earned(), Some(Certification3::Causes));
        assert_eq!(state(e), (Topology2::IndirectKnown, Certification3::Causes));

        let (after, m) = step(e, CausalMask::SPO, &ev, Edit::CutStep(1), &d);
        assert_eq!(
            m.reaction(),
            Some(Reaction::LoadBearing {
                factual: 185,
                counterfactual: 120
            })
        );
        assert_eq!(after.epistemic_raw5(), e.epistemic_raw5());
        let (_, m) = step(e, CausalMask::SPO, &ev, Edit::CutStep(0), &d);
        assert_eq!(
            m.reaction(),
            Some(Reaction::TruthOnly {
                factual: 185,
                counterfactual: 225
            })
        );
    }

    /// O22: the cut's reaction is the docket's counterfactual leg, so an
    /// eligible revision reaches `is_acceptable()` end to end only when the
    /// cut step was load-bearing.
    #[test]
    fn o22_a_load_bearing_cut_is_the_only_route_to_acceptance() {
        use lance_graph_contract::revision::{EvidentialEffect, RevisionVerdict};
        let d = declarations();
        let rp = Replay::new();
        let model = with_trial(related_population());
        let ev = rp.evidence(&model);
        let e = query(
            CausalMask::SPO,
            Certification3::Causes,
            Topology2::IndirectKnown,
        );
        let accept = |m: &Measured| {
            RevisionVerdict {
                effect: EvidentialEffect::IncreaseEligible,
                counterfactual: m.counterfactual_verdict(),
            }
            .is_acceptable()
        };

        // Cutting B → Y changes the verdict: Necessary, acceptable.
        let (_, m) = step(e, CausalMask::SPO, &ev, Edit::CutStep(1), &d);
        assert!(matches!(m.reaction(), Some(Reaction::LoadBearing { .. })));
        assert_eq!(m.counterfactual_verdict(), CounterfactualVerdict::Necessary);
        assert!(accept(&m));

        // Cutting A → B moves only the truth: undecided (O23), not acceptable.
        let (_, m) = step(e, CausalMask::SPO, &ev, Edit::CutStep(0), &d);
        assert!(matches!(m.reaction(), Some(Reaction::TruthOnly { .. })));
        assert_eq!(m.counterfactual_verdict(), CounterfactualVerdict::NotRun);
        assert!(!accept(&m));

        // No cut asked for: the attack did not run.
        let (_, m) = step(e, CausalMask::SPO, &ev, Edit::None, &d);
        assert!(m.reaction().is_none());
        assert_eq!(m.counterfactual_verdict(), CounterfactualVerdict::NotRun);
        assert!(!accept(&m));

        // Another operator ran: no counterfactual verdict.
        let (_, m) = step(e, CausalMask::PO, &ev, Edit::None, &d);
        assert_eq!(m.counterfactual_verdict(), CounterfactualVerdict::NotRun);
        assert!(!accept(&m));
    }

    /// O22: an inert cut makes the step dispensable, which never accepts.
    #[test]
    fn o22_an_inert_cut_is_dispensable() {
        use lance_graph_contract::revision::{EvidentialEffect, RevisionVerdict};
        let r = Reaction::classify(false, (180, 200), (180, 200));
        assert_eq!(r, Reaction::Inert { frequency: 180 });
        assert_eq!(r.verdict(true), CounterfactualVerdict::Dispensable);
        assert!(!RevisionVerdict {
            effect: EvidentialEffect::IncreaseEligible,
            counterfactual: r.verdict(true),
        }
        .is_acceptable());
    }

    /// O22 (Codex P1 on #1560): a cut that turns an inconsistent chain into a
    /// consistent one is load-bearing but the step is harmful, not needed.
    /// It must never read as `Necessary`, through `Reaction` or `Measured`.
    #[test]
    fn o22_a_cut_that_repairs_the_chain_is_not_necessary() {
        use lance_graph_contract::revision::{EvidentialEffect, RevisionVerdict};
        let r = Reaction::classify(true, (100, 200), (200, 200));
        assert!(matches!(r, Reaction::LoadBearing { .. }));
        assert_eq!(r.verdict(true), CounterfactualVerdict::Necessary);
        assert_eq!(r.verdict(false), CounterfactualVerdict::Dispensable);

        let mut m = Measured::new(CausalEdge64(0), Operation::Counterfactual);
        m.reaction = Some(r);
        m.factual_consistent = Some(false);
        assert_eq!(
            m.counterfactual_verdict(),
            CounterfactualVerdict::Dispensable
        );
        assert!(!RevisionVerdict {
            effect: EvidentialEffect::IncreaseEligible,
            counterfactual: m.counterfactual_verdict(),
        }
        .is_acceptable());
        // Silence twin: the same reaction from a consistent chain accepts.
        m.factual_consistent = Some(true);
        assert_eq!(m.counterfactual_verdict(), CounterfactualVerdict::Necessary);
    }

    /// D-CGW-4: the measured docket drives the Rubicon word. Only an eligible
    /// root together with a load-bearing cut lands the counterfactual thought
    /// (`Evaluation → Commit`); every other docket re-deliberates or holds.
    /// The docket never writes the certification: `PO` stays the only path to
    /// `Causes` (F3).
    #[test]
    fn d_cgw4_the_measured_docket_routes_the_rubicon_word() {
        use lance_graph_contract::kanban::KanbanColumn;
        let d = declarations();
        let rp = Replay::new();
        let model = with_trial(related_population());
        let ev = rp.evidence(&model);
        let e = query(
            CausalMask::SPO,
            Certification3::CausalCandidate,
            Topology2::IndirectKnown,
        );
        let route = |m: &Measured, effect| {
            KanbanColumn::Evaluation.advance_on_revision(m.revision_verdict(effect))
        };

        // The load-bearing cut: Necessary.
        let (after, cut) = step(e, CausalMask::SPO, &ev, Edit::CutStep(1), &d);
        assert_eq!(
            cut.counterfactual_verdict(),
            CounterfactualVerdict::Necessary
        );
        // Both legs: the counterfactual lands in W0.
        assert_eq!(
            route(&cut, EvidentialEffect::IncreaseEligible),
            Some(KanbanColumn::Commit)
        );
        // Necessary without IncreaseEligible stays a candidate.
        assert_eq!(
            route(&cut, EvidentialEffect::NoIncrease),
            Some(KanbanColumn::Plan)
        );
        assert_eq!(route(&cut, EvidentialEffect::Suspend), None);
        // The docket moved no certification bit.
        assert_eq!(after.epistemic_raw5(), e.epistemic_raw5());
        assert_eq!(state(after).1, Certification3::CausalCandidate);

        // IncreaseEligible without a Necessary leg re-deliberates.
        let (_, truth_only) = step(e, CausalMask::SPO, &ev, Edit::CutStep(0), &d);
        let (_, no_cut) = step(e, CausalMask::SPO, &ev, Edit::None, &d);
        let (_, other_op) = step(e, CausalMask::PO, &ev, Edit::None, &d);
        let mut repaired = Measured::new(CausalEdge64(0), Operation::Counterfactual);
        repaired.reaction = Some(Reaction::classify(true, (100, 200), (200, 200)));
        repaired.factual_consistent = Some(false);
        for m in [&truth_only, &no_cut, &other_op, &repaired] {
            assert_ne!(m.counterfactual_verdict(), CounterfactualVerdict::Necessary);
            assert_eq!(
                route(m, EvidentialEffect::IncreaseEligible),
                Some(KanbanColumn::Plan)
            );
        }
    }

    /// F1. Observation alone never reaches `Causes`, even when the sealed
    /// model also holds a positive trial the SO operator could have read.
    #[test]
    fn f1_observation_alone_never_promotes_to_causes() {
        let d = declarations();
        let rp = Replay::new();
        let mut many = robust_association();
        many.sources(SupportBasis::DirectlyObserved, &(3..40).collect::<Vec<_>>());
        for b in [related_population(), robust_association(), many] {
            let model = with_trial(b);
            assert_eq!(model.certification(), Certification3::Causes);
            let (e, m) = step(
                query(CausalMask::SO, Certification3::Open, Topology2::Direct),
                CausalMask::SO,
                &rp.evidence(&model),
                Edit::None,
                &d,
            );
            assert!(m.earned().is_some(), "anti-vacuity: SO must earn something");
            assert_ne!(m.earned(), Some(Certification3::Causes));
            assert_ne!(state(e).1, Certification3::Causes);
        }
    }

    /// F2. Setting `SPO` certifies nothing: with no chain the operator is not
    /// grounded and the edge is unchanged.
    #[test]
    fn f2_setting_the_projection_certifies_nothing() {
        let d = declarations();
        let model = related_population().build();
        let ev = Evidence {
            model: &model,
            chain: None,
        };
        for c in Certification3::ALL {
            let q = query(CausalMask::SPO, c, Topology2::IndirectUnknown);
            let m = reason(q, &ev, Edit::CutStep(1));
            assert_eq!(m.ungrounded(), Some(Ungrounded::NoChain));
            assert_eq!(revise(&m, reading(&d)).unwrap(), q);
        }
    }

    /// F3. A load-bearing counterfactual reaction does not become `Causes`.
    #[test]
    fn f3_a_load_bearing_cut_is_not_causes() {
        let d = declarations();
        let rp = Replay::new();
        let model = related_population().build();
        let ev = rp.evidence(&model);
        for c in [
            Certification3::Open,
            Certification3::Related,
            Certification3::CausalCandidate,
        ] {
            let q = query(CausalMask::SPO, c, Topology2::IndirectKnown);
            let m = reason(q, &ev, Edit::CutStep(1));
            assert!(matches!(m.reaction(), Some(Reaction::LoadBearing { .. })));
            assert_eq!(m.earned(), None);
            assert_eq!(state(revise(&m, reading(&d)).unwrap()).1, c);
        }
    }

    /// F4. The counterfactual arm is tagged −6 and never written back.
    #[test]
    fn f4_the_counterfactual_branch_is_not_written_back() {
        let d = declarations();
        let rp = Replay::new();
        let model = related_population().build();
        let q = query(
            CausalMask::SPO,
            Certification3::Related,
            Topology2::IndirectKnown,
        );
        let m = reason(q, &rp.evidence(&model), Edit::CutStep(1));
        let t = m.counterfactual_terminal().expect("replayed");
        assert_eq!(
            t.inference_mantissa(),
            InferenceType::Counterfactual.to_mantissa()
        );
        assert_ne!(t.frequency_u8(), q.frequency_u8(), "anti-vacuity");
        let out = revise(&m, reading(&d)).unwrap();
        assert_eq!(out.frequency_u8(), q.frequency_u8());
        assert_eq!(out.confidence_u8(), q.confidence_u8());
        assert_eq!(out.inference_mantissa(), q.inference_mantissa());
    }

    /// F5. Proposing B changes nothing; half a path changes nothing; both
    /// bindings move the topology and never the certification.
    #[test]
    fn f5_a_proposed_beneficiary_is_not_evidence() {
        let d = declarations();
        let rp = Replay::new();
        let q = query(
            CausalMask::SO,
            Certification3::Related,
            Topology2::IndirectUnknown,
        );
        assert_eq!(
            hydrate(q, (A, 99, Y), &rp.steps, reading(&d)).unwrap(),
            (q, Hydration::ProposedOnly)
        );
        assert_eq!(
            hydrate(q, (A, B, Y), &rp.steps[..1], reading(&d)).unwrap(),
            (q, Hydration::Partial)
        );
        let (e, h) = hydrate(q, (A, B, Y), &rp.steps, reading(&d)).unwrap();
        assert_eq!(h, Hydration::Hydrated);
        assert_eq!(
            state(e),
            (Topology2::IndirectKnown, Certification3::Related)
        );
    }

    /// F6. SO and PO disagree in direction; SP reports it and does not demote
    /// an intervention-certified `Causes`. Silence twin: agreeing directions
    /// are not confounded.
    #[test]
    fn f6_simpson_does_not_demote_intervention_causes() {
        let d = declarations();
        let rp = Replay::new();
        let mut b = ModelBuilder::new();
        b.cell(0, true, 8, 2);
        b.cell(0, false, 2, 0);
        b.cell(1, true, 2, 2);
        b.cell(1, false, 8, 7);
        b.sources(SupportBasis::DirectlyObserved, &[1, 2]);
        let model = with_trial(b);
        let ev = rp.evidence(&model);
        let (e, _) = step(
            query(CausalMask::PO, Certification3::Open, Topology2::Direct),
            CausalMask::PO,
            &ev,
            Edit::None,
            &d,
        );
        assert_eq!(state(e).1, Certification3::Causes);
        let (after, m) = step(e, CausalMask::SP, &ev, Edit::None, &d);
        assert_eq!(m.confounded(), Some(true));
        assert_eq!(state(after).1, Certification3::Causes);
        let (after, _) = step(after, CausalMask::SO, &ev, Edit::None, &d);
        assert_eq!(state(after).1, Certification3::Causes);

        let agreeing = with_trial(robust_association());
        let (_, m) = step(
            query(CausalMask::SP, Certification3::Open, Topology2::Direct),
            CausalMask::SP,
            &rp.evidence(&agreeing),
            Edit::None,
            &d,
        );
        assert_eq!(m.confounded(), Some(false));
    }

    /// F7. Y = A or B: removing A where B holds shows no reaction, removing A
    /// with B disabled does, and the trial certifies `Causes`. A null reaction
    /// never demotes.
    #[test]
    fn f7_one_at_a_time_removal_is_not_the_definition_of_causality() {
        let d = declarations();
        let (trial, gate) = overdetermined_trial();
        let unit = (gate.a & gate.b).isolate_lowest_one();
        assert!(!gate.but_for(unit, 0));
        assert!(gate.but_for(unit, gate.b));
        assert!(gate.but_for((gate.a & !gate.b).isolate_lowest_one(), 0));

        let rp = Replay::new();
        let ev = rp.evidence(&trial);
        let (e, _) = step(
            query(CausalMask::PO, Certification3::Open, Topology2::Direct),
            CausalMask::PO,
            &ev,
            Edit::None,
            &d,
        );
        assert_eq!(state(e).1, Certification3::Causes);
        let (after, m) = step(e, CausalMask::SPO, &ev, Edit::CutStep(0), &d);
        assert!(matches!(m.reaction(), Some(Reaction::TruthOnly { .. })));
        assert_eq!(state(after).1, Certification3::Causes);
    }

    /// F8. Every operator writes bits 59..63 only.
    #[test]
    fn f8_only_bits_59_to_63_move() {
        let d = declarations();
        let rp = Replay::new();
        let model = with_trial(related_population());
        let ev = rp.evidence(&model);
        let mut moved = 0;
        for v in 0u8..8 {
            let mask = CausalMask::from_bits(v);
            for mantissa in [-6i8, 0, 6] {
                let q = query(mask, Certification3::Open, Topology2::IndirectUnknown)
                    .with_inference_mantissa(mantissa);
                let out = revise(&reason(q, &ev, Edit::CutStep(1)), reading(&d)).unwrap();
                assert_eq!((out.0 ^ q.0) & !EPISTEMIC_MASK, 0, "{mask:?} {mantissa}");
                moved += usize::from(out != q);
            }
        }
        assert!(moved > 0, "anti-vacuity");
    }

    /// F9. Same sealed evidence, same edit: same measurement, same bits.
    #[test]
    fn f9_replay_is_deterministic() {
        let d = declarations();
        let rp = Replay::new();
        let model = with_trial(related_population());
        let ev = rp.evidence(&model);
        for v in 0u8..8 {
            let q = query(
                CausalMask::from_bits(v),
                Certification3::Related,
                Topology2::IndirectKnown,
            );
            for edit in [Edit::None, Edit::CutStep(0), Edit::CutStep(1)] {
                let (m1, m2) = (reason(q, &ev, edit), reason(q, &ev, edit));
                assert_eq!(m1, m2);
                assert_eq!(revise(&m1, reading(&d)), revise(&m2, reading(&d)));
            }
        }
    }

    /// F10. A pass must be executed: intervention receipts without arms are
    /// not grounded, and executed arms without an effect earn nothing.
    #[test]
    fn f10_a_pass_must_be_executed_not_claimed() {
        let d = declarations();
        let rp = Replay::new();
        let mut b = related_population();
        b.sources(SupportBasis::InterventionBacked, &[10, 11]);
        let claimed = b.build();
        let (e, m) = step(
            query(CausalMask::PO, Certification3::Related, Topology2::Direct),
            CausalMask::PO,
            &rp.evidence(&claimed),
            Edit::None,
            &d,
        );
        assert_eq!(
            m.ungrounded(),
            Some(Ungrounded::Model(NotGrounded::EmptyArm))
        );
        assert_eq!(state(e).1, Certification3::Related);

        let mut b = related_population();
        b.arm(true, 6, 3);
        b.arm(false, 6, 3);
        b.sources(SupportBasis::InterventionBacked, &[10, 11]);
        let null = b.build();
        let (e, m) = step(
            query(CausalMask::PO, Certification3::Related, Topology2::Direct),
            CausalMask::PO,
            &rp.evidence(&null),
            Edit::None,
            &d,
        );
        assert_eq!((m.earned(), m.ungrounded()), (None, None));
        assert_eq!(state(e).1, Certification3::Related);
    }

    /// What a measurement computed, without the edge it is bound to.
    type Outcome = (
        Operation,
        Option<Certification3>,
        Option<Ungrounded>,
        Option<Reaction>,
        Option<bool>,
        Option<CausalEdge64>,
    );

    fn outcome(m: &Measured) -> Outcome {
        (
            m.operation(),
            m.earned(),
            m.ungrounded(),
            m.reaction(),
            m.confounded(),
            m.counterfactual_terminal(),
        )
    }

    /// F11. Bits 59..63 do not select the operation.
    #[test]
    fn f11_bits_59_to_63_are_output_not_a_selector() {
        let rp = Replay::new();
        let model = with_trial(related_population());
        let ev = rp.evidence(&model);
        for v in 0u8..8 {
            let mask = CausalMask::from_bits(v);
            let base = reason(
                query(mask, Certification3::Open, Topology2::Direct),
                &ev,
                Edit::CutStep(1),
            );
            for c in Certification3::ALL {
                for t in Topology2::ALL {
                    // Everything the operator computed is identical; only the
                    // bound input edge differs, by bits 59..63.
                    assert_eq!(
                        outcome(&reason(query(mask, c, t), &ev, Edit::CutStep(1))),
                        outcome(&base)
                    );
                }
            }
        }
    }

    /// F12. Projection, mantissa and epistemic state are not aliases.
    #[test]
    fn f12_projection_mantissa_and_state_are_not_aliases() {
        let d = declarations();
        let rp = Replay::new();
        let model = with_trial(related_population());
        let ev = rp.evidence(&model);
        for v in 0u8..8 {
            let mask = CausalMask::from_bits(v);
            for mantissa in [
                InferenceType::Intervention.to_mantissa(),
                InferenceType::Counterfactual.to_mantissa(),
                0,
            ] {
                let q = query(mask, Certification3::Open, Topology2::Direct)
                    .with_inference_mantissa(mantissa);
                let m = reason(q, &ev, Edit::CutStep(1));
                assert_eq!(m.operation(), Operation::of(mask));
                let out = revise(&m, reading(&d)).unwrap();
                assert_eq!(out.causal_mask(), mask);
                assert_eq!(out.inference_mantissa(), mantissa);
            }
        }
    }

    /// An undeclared class is refused, not read through a guess.
    #[test]
    fn an_undeclared_reading_is_refused() {
        let d = Epi5Declarations::new();
        let model = related_population().build();
        let q = query(CausalMask::SO, Certification3::Open, Topology2::Direct);
        let m = reason(
            q,
            &Evidence {
                model: &model,
                chain: None,
            },
            Edit::None,
        );
        assert!(revise(&m, reading(&d)).is_err());
    }

    #[test]
    fn the_operators_read_a_population_wider_than_64_units() {
        // 300 observational units and 200 executed trial units, placed past the
        // first 64-unit word. A `u64` model cannot hold this population; the
        // operators read it unchanged through the wide mask.
        let d = declarations();
        let mut b = ModelBuilder::<[u64; 16]>::default();
        b.skip(64);
        b.cell(0, true, 150, 120);
        b.cell(0, false, 150, 30);
        b.arm(true, 100, 70);
        b.arm(false, 100, 20);
        b.sources(SupportBasis::DirectlyObserved, &[1, 2]);
        b.sources(SupportBasis::InterventionBacked, &[10, 11]);
        let model = b.build();
        let ev = Evidence {
            model: &model,
            chain: None,
        };

        let so = query(CausalMask::SO, Certification3::Open, Topology2::Direct);
        let m = reason(so, &ev, Edit::None);
        assert_eq!(m.earned(), Some(Certification3::CausalCandidate));

        let po = query(CausalMask::PO, Certification3::Open, Topology2::Direct);
        let m = reason(po, &ev, Edit::None);
        assert_eq!(m.earned(), Some(Certification3::Causes));
        let e = revise(&m, reading(&d)).expect("declared reading");
        assert_eq!(state(e).1, Certification3::Causes);

        let sp = query(CausalMask::SP, Certification3::Open, Topology2::Direct);
        assert_eq!(reason(sp, &ev, Edit::None).confounded(), Some(false));

        // Silence twin over the same width: null arms earn nothing.
        let mut b = ModelBuilder::<[u64; 16]>::default();
        b.skip(64);
        b.cell(0, true, 150, 75);
        b.cell(0, false, 150, 75);
        b.arm(true, 100, 50);
        b.arm(false, 100, 50);
        b.sources(SupportBasis::DirectlyObserved, &[1, 2]);
        b.sources(SupportBasis::InterventionBacked, &[10, 11]);
        let null = b.build();
        let ev = Evidence {
            model: &null,
            chain: None,
        };
        assert_eq!(reason(so, &ev, Edit::None).earned(), None);
        assert_eq!(reason(po, &ev, Edit::None).earned(), None);
    }

    #[test]
    fn a_measurement_writes_back_only_to_the_edge_it_measured() {
        // Codex #1391: a retained `Measured` must not promote another edge.
        // `revise` takes no edge, so the write lands on `Measured::edge`.
        let d = declarations();
        let rp = Replay::new();
        let model = with_trial(related_population());
        let ev = rp.evidence(&model);
        let q = query(CausalMask::PO, Certification3::Open, Topology2::Direct);
        let m = reason(q, &ev, Edit::None);
        assert_eq!(m.edge(), q);
        assert_eq!(m.earned(), Some(Certification3::Causes));
        let out = revise(&m, reading(&d)).unwrap();
        assert_eq!((out.0 ^ q.0) & !EPISTEMIC_MASK, 0);
        assert_eq!(state(out).1, Certification3::Causes);
    }

    #[test]
    fn observation_with_nothing_to_compare_is_ungrounded_not_refuted() {
        // Codex #1391: two observational sources but no units. Every rung's
        // comparison has an empty arm, so this is missing evidence, not a
        // negative result.
        let rp = Replay::new();
        let mut b = ModelBuilder::new();
        b.sources(SupportBasis::DirectlyObserved, &[1, 2]);
        let empty = b.build();
        let so = query(CausalMask::SO, Certification3::Open, Topology2::Direct);
        let m = reason(so, &rp.evidence(&empty), Edit::None);
        assert_eq!(m.earned(), None);
        assert_eq!(
            m.ungrounded(),
            Some(Ungrounded::Model(NotGrounded::EmptyArm))
        );
        // Silence twin: equal rates over real units is a grounded negative.
        let mut b = ModelBuilder::new();
        b.cell(0, true, 5, 2);
        b.cell(0, false, 5, 2);
        b.sources(SupportBasis::DirectlyObserved, &[1, 2]);
        let null = b.build();
        let m = reason(so, &rp.evidence(&null), Edit::None);
        assert_eq!((m.earned(), m.ungrounded()), (None, None));
    }

    #[test]
    fn hydration_only_promotes_the_edge_whose_path_it_is() {
        // CodeRabbit #1391: the bindings A → B → Y exist, but the edge offered
        // is X → Z. Its topology must not move.
        let d = declarations();
        let rp = Replay::new();
        let other = stamp(
            edge(77, 78, 200, 200, CausalMask::SO),
            EpistemicState5::new(
                Epi5Gen::V1,
                Topology2::IndirectUnknown,
                Certification3::Open,
            ),
        );
        let (out, h) = hydrate(other, (A, B, Y), &rp.steps, reading(&d)).unwrap();
        assert_eq!(h, Hydration::Hydrated);
        assert_eq!(out, other);
        // Silence twin: the edge whose path it is does move.
        let own = query(
            CausalMask::SO,
            Certification3::Open,
            Topology2::IndirectUnknown,
        );
        let (out, _) = hydrate(own, (A, B, Y), &rp.steps, reading(&d)).unwrap();
        assert_eq!(state(out).0, Topology2::IndirectKnown);
    }

    /// A step between the right nodes under another predicate.
    fn foreign(s: u8, o: u8) -> ChainStep {
        const OTHER: u8 = 0x07;
        let e = CausalEdge64::pack(
            s,
            OTHER,
            o,
            200,
            200,
            CausalMask::SO,
            causal_edge::Orientation::from_code(0b101),
            InferenceType::Deduction,
            PlasticityState::S_HOT,
            0,
        );
        (OTHER, e)
    }

    #[test]
    fn steps_of_another_relation_do_not_hydrate() {
        // #1863: hydrate matched subject and object only, so A -is_a-> B and
        // B -is_a-> Y raised the topology of A -causes-> Y.
        let d = declarations();
        let q = query(
            CausalMask::SO,
            Certification3::Open,
            Topology2::IndirectUnknown,
        );
        assert_ne!(foreign(A, B).1.p_idx(), q.p_idx());
        let sealed = vec![foreign(A, B), foreign(B, Y)];
        let (out, h) = hydrate(q, (A, B, Y), &sealed, reading(&d)).unwrap();
        assert_eq!(h, Hydration::ProposedOnly);
        assert_eq!(out, q);
        // One binding of this relation, one of another: Partial, no move.
        let mixed = vec![
            (PREDICATE, edge(A, B, 40, 220, CausalMask::SPO)),
            foreign(B, Y),
        ];
        let (out, h) = hydrate(q, (A, B, Y), &mixed, reading(&d)).unwrap();
        assert_eq!(h, Hydration::Partial);
        assert_eq!(out, q);
        // Can-fire twin: the same nodes under the edge's predicate hydrate.
        let (out, h) = hydrate(q, (A, B, Y), &chain_steps(), reading(&d)).unwrap();
        assert_eq!(h, Hydration::Hydrated);
        assert_eq!(state(out).0, Topology2::IndirectKnown);
    }

    /// Every chain of up to three steps over a few nodes and two predicates,
    /// for every topology and certification: `dehydrate` lowers exactly the
    /// `IndirectKnown` edges for which `hydrate` finds no intermediate among
    /// all 256, and it changes nothing but the topology.
    #[test]
    fn dehydrate_lowers_exactly_what_no_intermediate_hydrates() {
        let d = declarations();
        // Nodes 5 and 69 share a bit position in different words.
        let nodes = [A, Y, 5, 69, 255];
        let mut steps = Vec::new();
        for s in nodes {
            for o in nodes {
                steps.push((PREDICATE, edge(s, o, 200, 200, CausalMask::SO)));
            }
        }
        steps.extend([foreign(A, 5), foreign(5, Y)]);
        let n = steps.len();
        let (mut lowered, mut kept) = (0, 0);
        for i in 0..n {
            for j in 0..n {
                for k in [i, (i + 7) % n] {
                    let chain = [steps[i], steps[j], steps[k]];
                    let held = (0..=u8::MAX).any(|b| {
                        let q = query(CausalMask::PO, Certification3::Open, Topology2::Direct);
                        hydrate(q, (A, b, Y), &chain, reading(&d)).unwrap().1 == Hydration::Hydrated
                    });
                    for t in Topology2::ALL {
                        for c in Certification3::ALL {
                            let e = query(CausalMask::PO, c, t);
                            let out = dehydrate(e, &chain, reading(&d)).unwrap();
                            let falls = t == Topology2::IndirectKnown && !held;
                            let want = if falls { Topology2::IndirectUnknown } else { t };
                            assert_eq!(out, query(CausalMask::PO, c, want));
                        }
                    }
                    lowered += u32::from(!held);
                    kept += u32::from(held);
                }
            }
        }
        assert!(lowered > 100 && kept > 10, "{lowered} {kept}");
    }

    /// Evidence that names its relation, against the same evidence unnamed.
    ///
    /// FAILS IF: for its own relation the name changes any measurement or any
    /// write; or for a relation that differs in one term or in the class it
    /// raises or lowers an edge, in any certification state, for any question.
    #[test]
    fn named_evidence_moves_its_own_relation_and_no_other() {
        let d = declarations();
        let rd = reading(&d);
        let own = query(CausalMask::SO, Certification3::Open, Topology2::Direct);
        let own = rd.relation(own);
        let others = [
            CertifiedRelation { s: Y, ..own },
            CertifiedRelation { p: 0x92, ..own },
            CertifiedRelation { o: A, ..own },
            // The reverse direction is another relation.
            CertifiedRelation { s: Y, o: A, ..own },
            CertifiedRelation {
                class: CLASS + 1,
                ..own
            },
        ];
        // Earns `Causes`; earns nothing and refutes; decides nothing.
        let mut refuted = with_trial(robust_association());
        refuted.assigned = refuted.trial & !refuted.assigned;
        let models = [
            with_trial(robust_association()),
            refuted,
            ModelBuilder::new().build(),
        ];
        let (mut raised, mut lowered) = (0, 0);
        for model in &models {
            for bits in 0..8 {
                for c in Certification3::ALL {
                    let e = query(CausalMask::from_bits(bits), c, Topology2::IndirectKnown);
                    let run = |about| {
                        let model = CertificationModel {
                            about,
                            ..model.clone()
                        };
                        let ev = Evidence {
                            model: &model,
                            chain: None,
                        };
                        let m = reason(e, &ev, Edit::None);
                        let writes = [revise(&m, rd).unwrap(), retract(&m, rd).unwrap()];
                        (m, writes)
                    };
                    let (plain, writes) = run(None);
                    let (named, same) = run(Some(own));
                    assert_eq!(same, writes);
                    assert_eq!(
                        (named.earned(), named.ungrounded(), named.confounded()),
                        (plain.earned(), plain.ungrounded(), plain.confounded())
                    );
                    raised += u32::from(writes[0] != e);
                    lowered += u32::from(writes[1] != e);
                    for other in others {
                        assert_eq!(run(Some(other)).1, [e, e], "{other:?}, {bits}, {c:?}");
                    }
                }
            }
        }
        assert!(raised > 5 && lowered > 5, "{raised} {lowered}");
    }

    /// The operators that read the model say why they did not; a counterfactual
    /// reads the chain and reports its own reason.
    #[test]
    fn a_refused_model_is_named_as_the_reason() {
        let d = declarations();
        let mut b = robust_association();
        let e = query(CausalMask::SO, Certification3::Open, Topology2::Direct);
        b.about(CertifiedRelation {
            s: Y,
            ..reading(&d).relation(e)
        });
        let model = b.build();
        let ev = Evidence {
            model: &model,
            chain: None,
        };
        for (mask, why) in [
            (CausalMask::SO, Ungrounded::OtherRelation),
            (CausalMask::PO, Ungrounded::OtherRelation),
            (CausalMask::SP, Ungrounded::OtherRelation),
            (CausalMask::SPO, Ungrounded::NoChain),
            (CausalMask::P, Ungrounded::NoOperator),
        ] {
            let m = reason(with_mask(e, mask), &ev, Edit::None);
            assert_eq!((m.ungrounded(), m.earned()), (Some(why), None));
        }
    }

    #[test]
    fn dehydrate_needs_a_declared_reading() {
        let d = Epi5Declarations::new();
        let e = query(CausalMask::PO, Certification3::Open, Topology2::Direct);
        assert!(dehydrate(e, &[], reading(&d)).is_err());
    }

    #[test]
    fn a_cut_that_moves_nothing_is_inert() {
        // CodeRabbit #1391: classification used to compare the arms' lengths,
        // and a cut always shortens the chain, so `Inert` was unreachable.
        assert_eq!(
            Reaction::classify(false, (180, 200), (180, 200)),
            Reaction::Inert { frequency: 180 }
        );
        // Silence twins: confidence alone moving is TruthOnly; a load-bearing
        // cut stays LoadBearing even with equal truths.
        assert_eq!(
            Reaction::classify(false, (180, 200), (180, 190)),
            Reaction::TruthOnly {
                factual: 180,
                counterfactual: 180
            }
        );
        assert_eq!(
            Reaction::classify(true, (180, 200), (180, 200)),
            Reaction::LoadBearing {
                factual: 180,
                counterfactual: 180
            }
        );
    }
}
