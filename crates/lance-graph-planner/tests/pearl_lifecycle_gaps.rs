//! What happens to an edge's bits 59..63 after the evidence behind them
//! changes (D-PEARL-LIFECYCLE-0).
//!
//! `pearl::hydrate` raises the topology and `pearl::revise` the certification.
//! These tests ask for the way back (`pearl::dehydrate`, `pearl::retract`),
//! with the shipped operators only. A test
//! named `open_gap_*` pins a behaviour that is not what the evidence says; it
//! turns red when the gap is closed. The other tests hold today and say what a
//! repair must not break.
//!
//! The world: `A -> Y` runs through `B`, through `C`, or through both. Every
//! link has one source. Withdrawing a source takes its link out of the sealed
//! chain.

use causal_edge::edge::InferenceType;
use causal_edge::{CausalEdge64, CausalMask, PlasticityState};
use lance_graph_contract::band_reading::EdgeProvenance;
use lance_graph_contract::causal_audit::{EvidenceSourceId, SupportBasis};
use lance_graph_contract::certification::{CertificationModel, ModelBuilder};
use lance_graph_contract::class_view::ClassId;
use lance_graph_contract::epistemic_state5::{
    Certification3 as C, Epi5Declarations, Epi5Gen, Epi5Reading, EpistemicState5, Topology2 as T,
};
use lance_graph_contract::rail_geometry::RailAxis;
use lance_graph_planner::chain_replay::ChainStep;
use lance_graph_planner::nars::belief::{CStmt, Copula};
use lance_graph_planner::nars::scent::{scent, LeadStatus};
use lance_graph_planner::nars::support::{Ablation, ChainId, DerivationLedger, Law, Load};
use lance_graph_planner::nars::truth::TruthValue;
use lance_graph_planner::pearl::{
    dehydrate, hydrate, reason, retract, revise, Edit, Evidence, Reading,
};

const CLASS: ClassId = 0x0902;
const RAIL: RailAxis = RailAxis::Taxonomy;
const A: u16 = 10;
const B: u16 = 20;
const M2: u16 = 25;
const Y: u16 = 30;
/// Every link and its one source.
const LINKS: [(u16, u16, u32); 4] = [(A, B, 1), (B, Y, 2), (A, M2, 3), (M2, Y, 4)];

fn declarations() -> Epi5Declarations {
    let mut d = Epi5Declarations::new();
    let generation = Epi5Gen::V1;
    d.declare(CLASS, RAIL, Epi5Reading { generation });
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

fn edge(s: u16, o: u16, mask: CausalMask, t: T, c: C) -> CausalEdge64 {
    CausalEdge64::pack(
        s as u8,
        0x91,
        o as u8,
        200,
        200,
        mask,
        Default::default(),
        InferenceType::Deduction,
        PlasticityState::ALL_FROZEN,
        0,
    )
    .with_epistemic_raw5(EpistemicState5::new(Epi5Gen::V1, t, c).raw())
}

fn state(e: CausalEdge64) -> (T, C) {
    let s = EpistemicState5::decode(Epi5Gen::V1, e.epistemic_raw5()).unwrap();
    (s.topology(), s.certification())
}

fn asked(mut e: CausalEdge64, question: CausalMask) -> CausalEdge64 {
    e.set_causal_mask(question);
    e
}

fn stmt(s: u16, p: u16) -> CStmt {
    let cop = Copula::Impl;
    CStmt { s, cop, p }
}

/// The sealed chain without the links whose source was withdrawn.
fn sealed(withdrawn: &[u32]) -> Vec<ChainStep> {
    LINKS
        .iter()
        .filter(|l| !withdrawn.contains(&l.2))
        .map(|&(s, o, _)| (0, edge(s, o, CausalMask::SO, T::Direct, C::Associated)))
        .collect()
}

/// The same links as observations, and both deductions of `A -> Y`.
fn ledger() -> DerivationLedger {
    let mut l = DerivationLedger::new();
    for (s, o, source) in LINKS {
        l.observe(stmt(s, o), TruthValue::new(0.9, 0.9), source);
    }
    for (chain, m) in [(1, B), (2, M2)] {
        let premises = [stmt(A, m), stmt(m, Y)];
        l.derive(ChainId(chain), Law::Deduction, premises, stmt(A, Y))
            .unwrap();
    }
    l
}

/// Associated and `Related` by observation (sources 1, 2), `Causes` by an
/// executed trial (sources 10, 11).
fn evidence(withdrawn: &[u64]) -> CertificationModel {
    let mut b = ModelBuilder::new();
    b.cell(0, true, 5, 4);
    b.cell(0, false, 5, 1);
    b.cell(1, true, 3, 1);
    b.cell(1, false, 3, 2);
    b.sources(SupportBasis::DirectlyObserved, &[1, 2]);
    b.arm(true, 6, 5);
    b.arm(false, 6, 1);
    b.sources(SupportBasis::InterventionBacked, &[10, 11]);
    let mut m = b.build();
    for &s in withdrawn {
        m.ledger.withdraw_source(EvidenceSourceId(s));
    }
    m
}

/// Everything that is shipped, offered to one edge: every candidate mediator
/// to `hydrate`, the whole chain to `dehydrate`, then the edge's own question
/// to `retract`. `dehydrate` comes last of the two, so that nothing repairs an
/// edge it lowers wrongly.
fn recheck(
    mut e: CausalEdge64,
    chain: &[ChainStep],
    model: &CertificationModel,
    d: &Epi5Declarations,
) -> CausalEdge64 {
    let (a, y) = (e.s_idx(), e.o_idx());
    for m in [B, M2] {
        e = hydrate(e, (a, m as u8, y), chain, reading(d)).unwrap().0;
    }
    e = dehydrate(e, chain, reading(d)).unwrap();
    let ev = Evidence { model, chain: None };
    retract(&reason(e, &ev, Edit::None), reading(d)).unwrap()
}

/// `A -> Y`, `Causes` earned by the trial, mechanism still open.
fn earned(d: &Epi5Declarations) -> CausalEdge64 {
    let model = evidence(&[]);
    let ev = Evidence {
        model: &model,
        chain: None,
    };
    let e = edge(A, Y, CausalMask::PO, T::IndirectUnknown, C::Open);
    let e = revise(&reason(e, &ev, Edit::None), reading(d)).unwrap();
    assert_eq!(state(e), (T::IndirectUnknown, C::Causes));
    e
}

/// The only mediator is withdrawn. The edge then says what an edge that never
/// saw the mediator says, so the bits do not depend on the history. The ledger
/// and `scent` agree: the proof is gone and the lead is testable again.
///
/// FAILS IF: the topology outlives its evidence, or the withdrawal costs the
/// certificate, whose trial still stands, or an edge that never had a mediator
/// is touched.
#[test]
fn the_topology_falls_with_its_only_mediator() {
    let d = declarations();
    let model = evidence(&[]);
    let only_b = [3, 4];
    let known = recheck(earned(&d), &sealed(&only_b), &model, &d);
    assert_eq!(state(known), (T::IndirectKnown, C::Causes));

    let gone = [2, 3, 4];
    let after = recheck(known, &sealed(&gone), &model, &d);
    let fresh = recheck(earned(&d), &sealed(&gone), &model, &d);
    assert_eq!(state(fresh), (T::IndirectUnknown, C::Causes));
    assert_eq!(after, fresh);
    let unrelated = edge(A, M2, CausalMask::PO, T::Direct, C::Causes);
    assert_eq!(recheck(unrelated, &sealed(&gone), &model, &d), unrelated);

    let l = ledger();
    let lost = l
        .sensitivity(stmt(A, Y), &Ablation::sources(&gone))
        .unwrap();
    assert!(lost.before.is_some() && lost.after.is_none());
    let leads = scent(&l, after, stmt(A, Y), &[B], &sealed(&gone), reading(&d)).unwrap();
    assert_eq!(leads[0].status, LeadStatus::Testable);
}

/// One mediator is withdrawn and another still holds, so `IndirectKnown` is
/// right. `dehydrate` must look at every mediator: the withdrawn one alone
/// reads as lost.
///
/// FAILS IF: losing one of two mediators lowers the edge.
#[test]
fn an_alternative_mediator_keeps_the_topology() {
    let d = declarations();
    let model = evidence(&[]);
    let known = recheck(earned(&d), &sealed(&[]), &model, &d);
    // Each in turn: the order in which mediators are asked must not matter.
    for lost in [2, 4] {
        let chain = sealed(&[lost]);
        assert_eq!(recheck(known, &chain, &model, &d), known);
        let fresh = recheck(earned(&d), &chain, &model, &d);
        assert_eq!(fresh, known, "the evidence alone says the same");
    }

    let l = ledger();
    let through = |s| Ablation::sources(&[s]);
    assert!(l.sensitivity(stmt(A, Y), &through(2)).unwrap().survives());
    assert_eq!(
        l.load(stmt(A, Y), &through(2), &through(4)),
        Ok(Load::Redundant)
    );
}

/// FAILS IF: a mediator that comes back does not hydrate an edge whose
/// topology was lowered, or anything but the topology differs afterwards.
#[test]
fn a_restored_mediator_hydrates_again() {
    let d = declarations();
    let model = evidence(&[]);
    let known = recheck(earned(&d), &sealed(&[3, 4]), &model, &d);
    let lowered = recheck(known, &sealed(&[2, 3, 4]), &model, &d);
    let by_hand = edge(A, Y, CausalMask::PO, T::IndirectUnknown, C::Causes);
    assert_eq!(lowered, by_hand);
    assert_eq!(recheck(lowered, &sealed(&[2, 3, 4]), &model, &d), lowered);
    assert_eq!(recheck(lowered, &sealed(&[3, 4]), &model, &d), known);
}

/// FAILS IF: hearing of one withdrawal twice changes more than hearing of it
/// once, in the receipts, the ledger or the edge.
#[test]
fn a_repeated_withdrawal_changes_nothing_more() {
    let d = declarations();
    let mut model = evidence(&[]);
    let known = recheck(earned(&d), &sealed(&[]), &model, &d);
    assert_eq!(model.ledger.withdraw_source(EvidenceSourceId(10)), 1);
    let once = recheck(known, &sealed(&[2]), &model, &d);
    assert_ne!(once, known, "the first one is heard");
    assert_eq!(model.ledger.withdraw_source(EvidenceSourceId(10)), 0);
    assert_eq!(recheck(once, &sealed(&[2, 2]), &model, &d), once);
    let l = ledger();
    assert_eq!(
        l.pooled(stmt(A, Y), &Ablation::sources(&[2])),
        l.pooled(stmt(A, Y), &Ablation::sources(&[2, 2]))
    );
}

/// OPEN GAP: `retract` measures against the question the edge carries now, and
/// neither the edge nor the measurement says which question earned the
/// certificate. Asked by observation, a certificate from a trial falls to what
/// observation earns, although the trial stands. The documentation asks the
/// caller to use the edge's own operator; nothing checks it.
///
/// `revise` is safe, the questions that earn nothing are safe, and the model
/// itself knows the answer: `certification()` still reads `Causes`.
///
/// FAILS IF: changing the question no longer costs the certificate (then the
/// gap is closed), or asking alone starts to cost it.
#[test]
fn open_gap_a_changed_question_costs_a_standing_certificate() {
    let d = declarations();
    let model = evidence(&[]);
    let ev = Evidence {
        model: &model,
        chain: None,
    };
    let held = earned(&d);
    for bits in 0..8 {
        let question = CausalMask::from_bits(bits);
        let e = asked(held, question);
        let m = reason(e, &ev, Edit::None);
        assert_eq!(revise(&m, reading(&d)).unwrap(), e, "asking {question:?}");
        let after = retract(&m, reading(&d)).unwrap();
        if question == CausalMask::SO {
            assert_eq!(state(after).1, C::Related, "the trial still stands");
        } else {
            assert_eq!(after, e, "{question:?}");
        }
    }
    assert_eq!(model.certification(), C::Causes);
}

/// The certificate does fall when its own evidence does: a trial source is
/// withdrawn, or the trial comes out the other way. It then falls to `Open`,
/// and observation has to earn its part again. The result is what the model
/// says. Losing an observational source does not touch it.
///
/// FAILS IF: a lost or refuted trial leaves `Causes` standing, or the way
/// through both questions ends anywhere else than at the remaining evidence.
#[test]
fn a_certificate_falls_with_its_own_evidence() {
    let d = declarations();
    let retried = |model: &CertificationModel| {
        let ev = Evidence { model, chain: None };
        let by_trial = retract(&reason(earned(&d), &ev, Edit::None), reading(&d)).unwrap();
        let e = asked(by_trial, CausalMask::SO);
        let both = revise(&reason(e, &ev, Edit::None), reading(&d)).unwrap();
        (state(by_trial).1, state(both).1)
    };
    let mut refuted = evidence(&[]);
    refuted.assigned = refuted.trial & !refuted.assigned;
    assert_eq!(refuted.causes(), Ok(false));
    for lost in [evidence(&[10]), refuted] {
        assert_eq!(retried(&lost), (C::Open, C::Related));
        assert_eq!(lost.certification(), C::Related);
    }
    let unrelated = evidence(&[1]);
    assert_eq!(retried(&unrelated), (C::Causes, C::Causes));
}

/// The trial of `A -> Y` says what it is about. Offered to `B -> A` it neither
/// certifies it nor takes away a certificate that edge already has.
///
/// FAILS IF: evidence moves a relation it is not about, or no longer moves its
/// own.
#[test]
fn a_trial_speaks_only_for_the_relation_it_tested() {
    let d = declarations();
    let mut model = evidence(&[]);
    let own = edge(A, Y, CausalMask::PO, T::Direct, C::Open);
    model.about = Some(reading(&d).relation(own));
    let measured =
        |model: &CertificationModel, e| reason(e, &Evidence { model, chain: None }, Edit::None);
    let raise = |e| state(revise(&measured(&model, e), reading(&d)).unwrap()).1;
    assert_eq!(raise(own), C::Causes);
    assert_eq!(
        raise(edge(B, A, CausalMask::PO, T::Direct, C::Open)),
        C::Open
    );

    let mut refuted = model.clone();
    refuted.assigned = refuted.trial & !refuted.assigned;
    let lower = |e| state(retract(&measured(&refuted, e), reading(&d)).unwrap()).1;
    assert_eq!(
        lower(edge(A, Y, CausalMask::PO, T::Direct, C::Causes)),
        C::Open
    );
    assert_eq!(
        lower(edge(B, A, CausalMask::PO, T::Direct, C::Causes)),
        C::Causes
    );
}

/// OPEN GAP, smaller than it was: evidence that does not say what it is about
/// still certifies any edge it is offered to, here `B -> A`. It stays accepted
/// because callers outside this repository build evidence without a relation.
///
/// FAILS IF: evidence without a relation is refused (then the gap is closed),
/// or a class without a declared reading is certified.
#[test]
fn open_gap_evidence_without_a_relation_certifies_any() {
    let d = declarations();
    let model = evidence(&[]);
    assert_eq!(model.about, None);
    let ev = Evidence {
        model: &model,
        chain: None,
    };
    let other = edge(B, A, CausalMask::PO, T::Direct, C::Open);
    let m = reason(other, &ev, Edit::None);
    assert_eq!(state(revise(&m, reading(&d)).unwrap()).1, C::Causes);
    let foreign = Reading {
        class: CLASS + 1,
        ..reading(&d)
    };
    assert!(revise(&m, foreign).is_err(), "the class is checked");
}

/// FAILS IF: `hydrate` changes a certification, for any question, state or
/// amount of the path.
#[test]
fn hydration_never_moves_a_certification() {
    let d = declarations();
    let mut moved = 0;
    for bits in 0..8 {
        for t in T::ALL {
            for c in C::ALL {
                let e = edge(A, Y, CausalMask::from_bits(bits), t, c);
                for withdrawn in [&[1u32, 2][..], &[2], &[]] {
                    let chain = sealed(withdrawn);
                    let path = (A as u8, B as u8, Y as u8);
                    let (after, _) = hydrate(e, path, &chain, reading(&d)).unwrap();
                    assert_eq!(state(after).1, c);
                    moved += usize::from(after != e);
                }
            }
        }
    }
    assert_eq!(moved, 8 * 6, "only a complete path, only IndirectUnknown");
}
