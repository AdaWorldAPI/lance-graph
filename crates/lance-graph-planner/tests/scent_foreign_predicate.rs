//! LOCAL, UNCOMMITTED fixture (EXO-618 child review, 2026-12-18).
//!
//! Executes claim 7(b): `nars::scent` binds a chain step by subject and object
//! only (`scent.rs:159`), while `pearl::hydrate` also requires the queried
//! edge's predicate (`pearl.rs:513`). A step of ANOTHER relation between the
//! right nodes therefore counts as an anchor for scent and not for hydrate.
//!
//! Test-only; no production code changes.

use causal_edge::edge::InferenceType;
use causal_edge::{CausalEdge64, CausalMask, PlasticityState};
use lance_graph_contract::band_reading::EdgeProvenance;
use lance_graph_contract::class_view::ClassId;
use lance_graph_contract::epistemic_state5::{
    Certification3, Epi5Declarations, Epi5Gen, Epi5Reading, EpistemicState5, Topology2,
};
use lance_graph_contract::rail_geometry::RailAxis;
use lance_graph_planner::chain_replay::ChainStep;
use lance_graph_planner::nars::scent::{scent, LeadStatus};
use lance_graph_planner::nars::{CStmt, Copula, DerivationLedger, TruthValue};
use lance_graph_planner::pearl::{hydrate, Hydration, Reading};

const CLASS: ClassId = 0x0902;
const RAIL: RailAxis = RailAxis::Taxonomy;
const OWN: u8 = 0x91; // the queried relation's predicate
const FOREIGN: u8 = 0x07; // another relation between the same nodes
const A: u16 = 10;
const Y: u16 = 30;
const B: u16 = 20; // its only chain binding A→B is FOREIGN
const NOISE: u16 = 11; // nothing known

fn imp(s: u16, p: u16) -> CStmt {
    CStmt {
        s,
        cop: Copula::Impl,
        p,
    }
}

fn decls() -> Epi5Declarations {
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

fn edge(s: u16, p: u8, o: u16, t: Topology2, c: Certification3) -> CausalEdge64 {
    CausalEdge64::pack(
        s as u8,
        p,
        o as u8,
        200,
        200,
        CausalMask::SO,
        causal_edge::Orientation::from_code(0b101),
        InferenceType::Deduction,
        PlasticityState::S_HOT,
        0,
    )
    .with_epistemic_raw5(EpistemicState5::new(Epi5Gen::V1, t, c).raw())
}

fn step(s: u16, p: u8, o: u16) -> ChainStep {
    (
        p,
        edge(s, p, o, Topology2::Direct, Certification3::Associated),
    )
}

fn query() -> CausalEdge64 {
    edge(
        A,
        OWN,
        Y,
        Topology2::IndirectUnknown,
        Certification3::Causes,
    )
}

#[test]
fn a_foreign_predicate_binding_is_testable_for_scent_but_not_a_binding_for_hydrate() {
    let d = decls();
    let mut ledger = DerivationLedger::new();
    ledger.observe(imp(A, B), TruthValue::new(0.9, 0.9), 1);
    // The only chain step touching A→B belongs to another relation.
    let mut sealed = vec![step(A, FOREIGN, B)];

    let leads = scent(
        &ledger,
        query(),
        imp(A, Y),
        &[NOISE, B],
        &sealed,
        reading(&d),
    )
    .unwrap();
    let lead_b = leads.iter().find(|l| l.mediator == B).unwrap();
    println!(
        "scent on B: status {:?}, hydration {:?}",
        lead_b.status, lead_b.hydration
    );

    // scent: A→B counts as in the chain (predicate ignored) and grounded.
    assert!(lead_b.first.in_chain, "scent binds the foreign step");
    assert_eq!(lead_b.status, LeadStatus::Testable);
    assert_eq!(leads[0].mediator, B, "ranked first, above noise");
    // hydrate, called by scent itself on the same input: no binding at all.
    assert_eq!(lead_b.hydration, Hydration::ProposedOnly);

    // The "one observation decides" promise: observe the missing link B→Y
    // under the OWN predicate. scent now calls the lead settled; hydrate
    // still refuses, because A→B was never this relation's binding.
    ledger.observe(imp(B, Y), TruthValue::new(0.9, 0.9), 2);
    sealed.push(step(B, OWN, Y));
    let after = scent(&ledger, query(), imp(A, Y), &[B], &sealed, reading(&d)).unwrap();
    let (out, h) = hydrate(query(), (A as u8, B as u8, Y as u8), &sealed, reading(&d)).unwrap();
    println!(
        "after B→Y: scent status {:?}; hydrate {:?}, topology moved: {}",
        after[0].status,
        h,
        out != query()
    );
    assert_eq!(after[0].status, LeadStatus::Settled, "scent: settled");
    assert_eq!(h, Hydration::Partial, "hydrate: half a path");
    assert_eq!(out, query(), "topology did not move");
}

/// Silence twin: with the OWN predicate on A→B, scent and hydrate agree.
#[test]
fn an_own_predicate_binding_agrees_between_scent_and_hydrate() {
    let d = decls();
    let mut ledger = DerivationLedger::new();
    ledger.observe(imp(A, B), TruthValue::new(0.9, 0.9), 1);
    ledger.observe(imp(B, Y), TruthValue::new(0.9, 0.9), 2);
    let sealed = vec![step(A, OWN, B), step(B, OWN, Y)];
    let leads = scent(&ledger, query(), imp(A, Y), &[B], &sealed, reading(&d)).unwrap();
    assert_eq!(leads[0].status, LeadStatus::Settled);
    assert_eq!(leads[0].hydration, Hydration::Hydrated);
}
