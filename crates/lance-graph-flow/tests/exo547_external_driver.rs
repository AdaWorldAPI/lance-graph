//! EXO-547 / D-COGFLOW-0 — P1 EXTERNAL-DRIVER WITNESS (lance-graph-flow).
//!
//! This test lives OUTSIDE `lance-graph-codegraph` and drives the P1
//! composition through the public seam only:
//!
//! 1. `Codegraph::with_cube` — composes the View on the resident cube and
//!    captures the reference basis (frame + held spaces) without either
//!    reference leaving the codegraph crate;
//! 2. `Codegraph::id_of` — the global-id domain `Cube::add_edge` logs in,
//!    for the held-space drift control;
//! 3. everything else (`cube()`, `table()`, row API, certificates, DT64
//!    store/method-ref) was already public.
//!
//! Binding criteria (EXO-555 `e8737e59`): an external contribution must
//! affect subsequent internal computation, and a disable control bypassing
//! only that contribution must go red. Here the external contribution is
//! the certified authority projection C (EPI5 certificates attached to the
//! graph) admitted through the store-issued `MethodRef`; the disable
//! control re-composes with C replaced by the internal candidate set K and
//! the fold's answer must change to the ungated oracle value.
//!
//! Controls carried over from the crate-internal precursor witness
//! (`exo547_native_precursor.rs`, same fixture): full-domain position-wise
//! oracle (zeros included), admitted == plain terminal on the same view,
//! foreign-store refusal, wrong-shape refusal, foreign-view refusal, and
//! logged-edge space drift (`ViewFoldRefusal::Space`).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use lance_graph_codegraph::certificate;
use lance_graph_codegraph::graph::{CALLS, NODE};
use lance_graph_codegraph::Codegraph;
use lance_graph_contract::class_view::{ClassId, ClassView, WideFieldMask};
use lance_graph_contract::epistemic_state5::{Certification3 as C, Epi5Declarations, Epi5Reading};
use lance_graph_contract::ontology::{DisplayTemplate, FieldRef};
use lance_graph_contract::rail_geometry::RailAxis;
use lance_graph_contract::set_rules::{Population, Truth};
use lance_graph_dt64::dr::Frame;
use lance_graph_dt64::{
    view_class, AlgebraRef, Arg, BindStore, ClassSchema, Effect, Extent, MethodBinding, MethodId,
    SchemaRev, SigRev, ValueDemand,
};
use lance_graph_xlog::cube::{View, ViewFoldRefusal};
use lance_graph_xlog::Word;

const CLASS: u16 = 0x0F0F;
const RAIL: RailAxis = RailAxis::Taxonomy;

const BAG_CLASS: u32 = 0xC0DE;
const LENS: u32 = 0xAB;
const BAGCOUNT: MethodId = MethodId(1);
const NOT_BAG: MethodId = MethodId(2);

const GC0: AlgebraRef = AlgebraRef {
    lens: LENS,
    word: 0,
};
const GC1: AlgebraRef = AlgebraRef {
    lens: LENS,
    word: 1,
};
const MUL: AlgebraRef = AlgebraRef {
    lens: LENS,
    word: 2,
};

fn data(sub: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../lance-graph-codegraph/tests/data")
        .join(sub)
}

fn decls() -> Epi5Declarations {
    let mut d = Epi5Declarations::new();
    d.declare(CLASS, RAIL, Epi5Reading::default());
    d
}

fn positions(mask: &[u64]) -> Vec<u32> {
    let mut out = Vec::new();
    for (w, &bits) in mask.iter().enumerate() {
        for b in 0..64 {
            if bits >> b & 1 == 1 {
                out.push((w * 64 + b) as u32);
            }
        }
    }
    out
}

fn calls_rows(g: &Codegraph) -> Vec<(u32, u32)> {
    let mut rows = Vec::new();
    for r in 0..g.rows() {
        if g.row_predicate(r) == "CALLS_RESOLVED" {
            rows.push((
                g.pos(g.row_subject(r)).expect("subject resolves"),
                g.pos(g.row_object(r)).expect("object resolves"),
            ));
        }
    }
    rows
}

fn words(a: AlgebraRef) -> Option<Word> {
    if a.lens != LENS {
        return None;
    }
    match a.word {
        0 | 1 => Some(Word::GroupCount),
        2 => Some(Word::MulI64),
        _ => None,
    }
}

struct FixtureView {
    basis: Vec<FieldRef>,
}

impl ClassView for FixtureView {
    fn fields(&self, class: ClassId) -> &[FieldRef] {
        if view_class(BAG_CLASS) == class {
            &self.basis
        } else {
            &[]
        }
    }
    fn template(&self, _class: ClassId) -> DisplayTemplate {
        DisplayTemplate::Detail
    }
    fn dolce_category_id(&self, _class: ClassId) -> u8 {
        0
    }
}

fn bag_binding(id: MethodId, population: Population) -> MethodBinding {
    let step = |target: u8, algebra: AlgebraRef| Effect {
        target,
        algebra,
        args: vec![Arg::Field(0)],
    };
    MethodBinding {
        id,
        sig_rev: SigRev(1),
        name: format!("m{}", id.0),
        on: WideFieldMask::from_positions(&[0]),
        when: None,
        reads: WideFieldMask::from_positions(&[0]),
        effects: if population == Population::Bag {
            vec![step(1, GC0), step(1, GC1), step(2, MUL)]
        } else {
            vec![step(1, GC0)]
        },
        population,
        truth: Truth::TwoValued,
        demand: ValueDemand::Values,
    }
}

fn store() -> BindStore {
    let mut s = BindStore::new();
    s.declare_algebra(LENS, SchemaRev(1), Extent::DR64_CUBE, vec![1, 1, 1])
        .expect("lens");
    let view = FixtureView {
        basis: (0..3)
            .map(|i| FieldRef::new(format!("urn:exo547/f{i}"), format!("f{i}")))
            .collect(),
    };
    s.register(
        &view,
        BAG_CLASS,
        ClassSchema {
            schema_rev: SchemaRev(1),
            field_count: 3,
            extent: Extent::DR64_CUBE,
        },
        vec![
            bag_binding(BAGCOUNT, Population::Bag),
            bag_binding(NOT_BAG, Population::Distinct),
        ],
    )
    .expect("register");
    s
}

/// Compose the (K) ∩ (C) view over the resident cube through the public
/// seam and capture the reference basis the admitted fold must be checked
/// against: the caller-held frame and every scanned relation's space.
fn compose(
    g: &mut Codegraph,
    k: &[u32],
    c: &[u32],
) -> (View, Frame, Vec<(u32, lance_graph_dt64::CoordSpace)>) {
    g.with_cube(|cube, table| {
        let c_set = cube.add_set(table, c).expect("set");
        let k_set = cube.add_set(table, k).expect("set");
        let node = cube.scan(NODE).expect("scan");
        let node_k = cube.restrict(node, 0, k_set).expect("restrict");
        let calls = cube.scan(CALLS).expect("scan");
        let calls_c = cube.restrict(calls, 0, c_set).expect("restrict");
        let join = cube.join(node_k, 0, calls_c, 0).expect("join");
        let under = cube.frame().clone();
        let held = vec![(NODE, cube.rel_space(NODE)), (CALLS, cube.rel_space(CALLS))];
        (join, under, held)
    })
}

fn fold(
    g: &Codegraph,
    s: &BindStore,
    r: &lance_graph_dt64::MethodRef,
    view: View,
    under: &Frame,
    held: &[(u32, lance_graph_dt64::CoordSpace)],
) -> Result<Vec<i64>, ViewFoldRefusal> {
    g.cube().bag_count_view_admitted(
        s,
        g.table().frames(),
        r,
        words,
        g.table(),
        view,
        under,
        held,
    )
}

#[test]
fn external_driver_admitted_view_terminal_p1() {
    let mut g = Codegraph::open(&data("certificate_store/main")).expect("store");
    g.attach_certificates(certificate::open(&data("certificate"), "kaf1_main").expect("census"))
        .expect("attach");

    // --- the external authority projection C ---
    let certified_mask = g
        .certified(&decls(), CLASS, RAIL, 0, C::Causes)
        .expect("declared");
    let certified: Vec<u32> = positions(&certified_mask)
        .into_iter()
        .filter(|&p| g.symbol(p).is_some())
        .collect();
    assert_eq!(certified.len(), 4, "KAF-1 fixture: four Causes writers");

    // --- the independent row oracle, before any cube work ---
    let rows = calls_rows(&g);
    let subjects: BTreeSet<u32> = rows.iter().map(|&(s, _)| s).collect();
    let oracle_multiplicity: BTreeMap<u32, i64> =
        rows.iter().fold(BTreeMap::new(), |mut m, &(s, _)| {
            *m.entry(s).or_insert(0) += 1;
            m
        });
    let p_star = *certified
        .iter()
        .max_by_key(|&&p| oracle_multiplicity.get(&p).copied().unwrap_or(0))
        .expect("a certified position");
    let star_degree = oracle_multiplicity.get(&p_star).copied().unwrap_or(0);
    assert!(star_degree > 0, "p* must itself carry multiplicity");
    let k: Vec<u32> = subjects.iter().copied().filter(|&p| p != p_star).collect();
    let gated_oracle: i128 = oracle_multiplicity
        .iter()
        .filter(|(p, _)| certified.contains(p) && **p != p_star)
        .map(|(_, &c)| c as i128)
        .sum();
    let ungated_oracle: i128 = rows.iter().filter(|&&(s, _)| s != p_star).count() as i128;

    let s = store();
    let r = s.method_ref(BAG_CLASS, BAGCOUNT).expect("issued");

    // --- positive: external contribution (C, admitted method) gates the
    // fold; the answer equals the position-wise oracle over the FULL
    // domain, zeros included ---
    let (view, under, held) = compose(&mut g, &k, &certified);
    let counts = fold(&g, &s, &r, view, &under, &held).expect("admitted fold");
    let domain = certified_mask.len() * 64;
    assert!(
        counts.len() >= domain,
        "fold covers the full position domain"
    );
    let mut oracle_vec = vec![0i64; domain];
    for (&p, &c) in &oracle_multiplicity {
        if certified.contains(&p) && p != p_star {
            oracle_vec[p as usize] = c;
        }
    }
    assert_eq!(
        counts[..domain],
        oracle_vec[..],
        "admitted fold equals the full-domain position-wise oracle"
    );
    assert!(
        counts[domain..].iter().all(|&c| c == 0),
        "positions past the domain carry no counts"
    );
    // admission adds checks, never a second evaluation path
    let direct = g.cube().bag_count(g.table(), view).expect("direct fold");
    assert_eq!(
        counts, direct,
        "admitted fold == plain terminal on same view"
    );
    let gated_total: i128 = counts.iter().map(|&c| c as i128).sum();
    assert_eq!(gated_total, gated_oracle);

    // --- DISABLE CONTROL (e8737e59): bypass ONLY the external contribution
    // (C replaced by the internal candidate set K); the fold's answer must
    // change to the ungated oracle — the control goes red ---
    let (view_ungated, under_ungated, held_ungated) = compose(&mut g, &k, &k);
    let ungated = fold(&g, &s, &r, view_ungated, &under_ungated, &held_ungated)
        .expect("ungated admitted fold");
    let ungated_total: i128 = ungated.iter().map(|&c| c as i128).sum();
    assert_eq!(
        ungated_total, ungated_oracle,
        "ungated fold matches the ungated oracle"
    );
    assert!(
        ungated_total > gated_total,
        "disable control goes red: bypassing C changes the answer ({ungated_total} > {gated_total})"
    );

    // --- non-admitted authority: an identical store is a different issuer;
    // the digest matches, only the STAMP refuses ---
    let s2 = store();
    let refused = fold(&g, &s2, &r, view, &under, &held);
    assert!(
        matches!(
            refused,
            Err(ViewFoldRefusal::Method(
                lance_graph_dt64::Refusal::ForeignStore { .. }
            ))
        ),
        "another store's admission of this store's reference refuses: {refused:?}"
    );

    // --- wrong shape: admitted, but a Distinct (non-Bag) method ---
    let r_shape = s.method_ref(BAG_CLASS, NOT_BAG).expect("issued");
    let refused = fold(&g, &s, &r_shape, view, &under, &held);
    assert!(
        matches!(
            refused,
            Err(ViewFoldRefusal::Shape(
                lance_graph_xlog::BoundRefusal::NotBag
            ))
        ),
        "admitted-but-wrong-shape refuses at the shape gate: {refused:?}"
    );

    // --- foreign view: a view minted by a DIFFERENT resident cube refuses
    // at the identity gate ---
    let mut other = Codegraph::open(&data("certificate_store/main")).expect("store");
    let foreign_view = other.with_cube(|cube, _table| {
        let calls = cube.scan(CALLS).expect("scan");
        let node = cube.scan(NODE).expect("scan");
        cube.join(node, 0, calls, 0).expect("join")
    });
    let refused = fold(&g, &s, &r, foreign_view, &under, &held);
    assert!(
        matches!(refused, Err(ViewFoldRefusal::ForeignView)),
        "foreign cube's view refuses at the identity gate: {refused:?}"
    );

    // --- held-space drift: an edge logged between composition and fold
    // moves NODE's space; the frame did not advance, only the space check
    // can catch it. Fresh composition, then the drift (it mutates), LAST.
    // The global ids come from the public id_of — the same id domain
    // Cube::add_edge logs in. ---
    let (view2, under2, held2) = compose(&mut g, &k, &certified);
    let (a, b) = (
        g.id_of(certified[0]).expect("global id"),
        g.id_of(certified[1]).expect("global id"),
    );
    g.with_cube(|cube, table| cube.add_edge(table, NODE, a, b).expect("log edge"));
    let refused = fold(&g, &s, &r, view2, &under2, &held2);
    match refused {
        Err(ViewFoldRefusal::Space { rel, held, current }) => {
            assert_eq!(rel, NODE, "the drifted relation is named");
            assert_ne!(held, Some(current), "held and current differ");
        }
        other => panic!("logged-edge drift must refuse as Space: {other:?}"),
    }

    println!("external driver: positive == full-domain oracle; disable control red");
    println!(
        "refusals: ForeignStore / NotBag-shape / ForeignView / Space-drift all at their own gates"
    );
    println!("seam used: with_cube (compose) + id_of (edge logging); no crate-internal API");
}
