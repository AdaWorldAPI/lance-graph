//! D-COGFLOW-0 native precursor — crate-internal witness (EXO-547).
//!
//! Runs INSIDE the crate so the composition borrows the resident Cube and
//! MapTable through the existing `cube_and_table_mut` — no public API, no
//! raw pointer. Review finding 1 (#2324): this is a test arrangement, not
//! a production seam.
//!
//! ```text
//! NODE  scan → restrict(col0, K)   ┐
//!                                  ├─ join(col0, col0) → bag_count / join_size / support
//! CALLS scan → restrict(col0, C)   ┘
//! ```
//!
//! C = positions certified C::Causes lane 0 (external authority projection).
//! K = internal candidates (CALLS subjects minus the certified position with
//! the largest oracle degree) — each restriction independently falsifiable.
//!
//! Controls: independent row oracle compared as the COMPLETE count vector
//! (zero semantics included), disable control per side, empty admitted
//! population vs. execution-time refusal (ForeignView), wrong-basis UNBOUND
//! finding, composition-wide workload: the CubeStats baseline is taken
//! BEFORE add_set/scan/restrict/join. (A global-allocator allocation window
//! is impossible under this crate's `#![forbid(unsafe_code)]`; the workload
//! claim is therefore limited to the Cube counters, stated not generalized.)

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use lance_graph_contract::epistemic_state5::{Certification3 as C, Epi5Declarations, Epi5Reading};
use lance_graph_contract::rail_geometry::RailAxis;
use lance_graph_dt64::dr::MapTable;
use lance_graph_xlog::cube::{Cube, CubeRefusal, CubeStats};

use crate::certificate::{self, Certificate};
use crate::graph::{CALLS, NODE};
use crate::Codegraph;

const CLASS: u16 = 0x0F0F;
const RAIL: RailAxis = RailAxis::Taxonomy;

fn data(sub: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(sub)
}

fn decls() -> Epi5Declarations {
    let mut d = Epi5Declarations::new();
    d.declare(CLASS, RAIL, Epi5Reading::default());
    d
}

fn certs(name: &str) -> Vec<Certificate> {
    certificate::open(&data("certificate"), name).expect("census")
}

/// Bits of a position mask, as positions.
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

/// (subject_pos, object_pos) for every CALLS_RESOLVED row — independent
/// oracle input through the public row API only.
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

/// The native gated fold over the resident cube, both restrictions on their
/// join columns. The stats baseline is taken BEFORE any composition op
/// (review finding 2). Borrows cube + table together through the existing
/// crate-internal accessor — no public seam.
fn gated_fold(g: &mut Codegraph, k: &[u32], c: &[u32]) -> (Vec<i64>, i128, Vec<u64>, CubeStats) {
    let (cube, table) = g.cube_and_table_mut();
    let before = cube.stats();
    let (counts, size, support) = fold_inner(cube, table, k, c).expect("fold");
    let after = cube.stats();
    (
        counts,
        size,
        support,
        CubeStats {
            programs: after.programs - before.programs,
            rows_materialized: after.rows_materialized - before.rows_materialized,
            relations_added: after.relations_added - before.relations_added,
            nary_relations_added: after.nary_relations_added - before.nary_relations_added,
            operands_prepared: after.operands_prepared - before.operands_prepared,
            operand_words: after.operand_words - before.operand_words,
            pair_scans: after.pair_scans - before.pair_scans,
        },
    )
}

fn fold_inner(
    cube: &mut Cube,
    table: &MapTable,
    k: &[u32],
    c: &[u32],
) -> Result<(Vec<i64>, i128, Vec<u64>), CubeRefusal> {
    let c_set = cube.add_set(table, c)?;
    let k_set = cube.add_set(table, k)?;
    let node = cube.scan(NODE)?;
    let node_k = cube.restrict(node, 0, k_set)?;
    let calls = cube.scan(CALLS)?;
    let calls_c = cube.restrict(calls, 0, c_set)?;
    let join = cube.join(node_k, 0, calls_c, 0)?;
    let counts = cube.bag_count(table, join)?;
    let size = cube.join_size(table, join)?;
    let support = cube.support(table, join)?;
    Ok((counts, size, support))
}

#[test]
fn native_precursor_certified_restriction_over_join_column() {
    let mut g = Codegraph::open(&data("certificate_store/main")).expect("store");
    g.attach_certificates(certs("kaf1_main")).expect("attach");

    // --- the authority projection C ---
    let certified_mask = g
        .certified(&decls(), CLASS, RAIL, 0, C::Causes)
        .expect("declared");
    let certified: Vec<u32> = positions(&certified_mask)
        .into_iter()
        .filter(|&p| g.symbol(p).is_some())
        .collect();
    assert_eq!(certified.len(), 4, "KAF-1 fixture: four Causes writers");

    // --- the oracle, before any cube work ---
    let rows = calls_rows(&g);
    let subjects: BTreeSet<u32> = rows.iter().map(|&(s, _)| s).collect();
    let oracle_multiplicity: BTreeMap<u32, i64> =
        rows.iter().fold(BTreeMap::new(), |mut m, &(s, _)| {
            *m.entry(s).or_insert(0) += 1;
            m
        });
    let oracle_total: i128 = oracle_multiplicity
        .iter()
        .filter(|(p, _)| certified.contains(p))
        .map(|(_, &c)| c as i128)
        .sum();
    assert!(oracle_total > 0, "positive control: oracle sees CALLS rows");

    // --- K: CALLS subjects minus the certified position p* with the
    // largest oracle degree — both restrictions independently falsifiable.
    let p_star = *certified
        .iter()
        .max_by_key(|&&p| oracle_multiplicity.get(&p).copied().unwrap_or(0))
        .expect("a certified position");
    let star_degree = oracle_multiplicity.get(&p_star).copied().unwrap_or(0);
    assert!(
        star_degree > 0,
        "p* must itself carry multiplicity, otherwise K is vacuous"
    );
    let k: Vec<u32> = subjects.iter().copied().filter(|&p| p != p_star).collect();
    let k_full: Vec<u32> = subjects.iter().copied().collect();
    let expected_total = oracle_total - star_degree as i128;

    // --- positive path, measured across the whole composition (the stats
    // baseline inside gated_fold precedes add_set/scan/restrict/join) ---
    let (counts, size, support, stats) = gated_fold(&mut g, &k, &certified);

    let native_total: i128 = counts.iter().map(|&c| c as i128).sum();
    assert_eq!(
        native_total, expected_total,
        "terminal fold equals independent oracle under (K \\ p*) ∩ C"
    );
    assert_eq!(size, native_total, "join_size agrees with bag_count");

    // --- FULL count-vector oracle (review finding 3): every position,
    // zero semantics included. Padding beyond the position space must be
    // zero in both vectors. ---
    let mut oracle_vec = vec![0i64; counts.len()];
    for (&p, &c) in &oracle_multiplicity {
        if certified.contains(&p) && p != p_star {
            oracle_vec[p as usize] = c;
        }
    }
    assert_eq!(
        counts, oracle_vec,
        "complete count vector equals the position-wise oracle, zeros included"
    );

    // --- support: exactly the oracle's admitted subject positions ---
    let support_pos: BTreeSet<u32> = positions(&support).into_iter().collect();
    let oracle_pos: BTreeSet<u32> = oracle_multiplicity
        .iter()
        .filter(|(&p, &c)| certified.contains(&p) && p != p_star && c > 0)
        .map(|(&p, _)| p)
        .collect();
    assert_eq!(
        support_pos, oracle_pos,
        "support admits exactly the oracle's subject positions, position-wise"
    );

    // --- disable control, external side: C replaced by K → all candidates
    // admitted. The certified restriction gates the fold.
    let (ungated_counts, ..) = gated_fold(&mut g, &k, &k);
    let ungated: i128 = ungated_counts.iter().map(|&c| c as i128).sum();
    let ungated_oracle: i128 = rows.iter().filter(|&&(s, _)| s != p_star).count() as i128;
    assert_eq!(
        ungated, ungated_oracle,
        "ungated fold matches ungated oracle"
    );
    assert!(
        ungated > expected_total,
        "disable control (external): {ungated} > {expected_total} — C gates the fold"
    );

    // --- disable control, internal side: K = all subjects (p* restored).
    let (kfull_counts, ..) = gated_fold(&mut g, &k_full, &certified);
    let kfull: i128 = kfull_counts.iter().map(|&c| c as i128).sum();
    assert_eq!(
        kfull,
        oracle_total,
        "full-K fold matches the full oracle ({} rows)",
        rows.len()
    );
    assert!(
        kfull > expected_total,
        "disable control (internal): {kfull} > {expected_total} — K gates the fold"
    );

    // --- empty admitted population is NOT an authority refusal ---
    let empty: Vec<u32> = Vec::new();
    let (empty_counts, empty_size, ..) = gated_fold(&mut g, &k_full, &empty);
    assert!(
        empty_counts.iter().all(|&c| c == 0) && empty_size == 0,
        "empty admitted population folds to zero rows — a valid answer, not a refusal"
    );

    // --- execution-time refusal: a view minted by a DIFFERENT resident
    // cube is refused at the terminal (ForeignView), not silently answered.
    let mut other = Codegraph::open(&data("certificate_store/main")).expect("store");
    let foreign_view = {
        let calls = other.cube_mut().scan(CALLS).expect("scan");
        let node = other.cube_mut().scan(NODE).expect("scan");
        other.cube_mut().join(node, 0, calls, 0).expect("join")
    };
    let refused = g.cube().bag_count(g.table(), foreign_view);
    assert!(
        matches!(refused, Err(CubeRefusal::ForeignView)),
        "foreign cube's view is refused at execution time: {refused:?}"
    );

    // --- wrong basis: independently declared basis, identical reading,
    // projects the SAME positions. UNBOUND axis, named not bridged (#2323).
    let mut other_decls = Epi5Declarations::new();
    other_decls.declare(0xBEEF, RAIL, Epi5Reading::default());
    let other_mask = g
        .certified(&other_decls, 0xBEEF, RAIL, 0, C::Causes)
        .expect("readable under second basis");
    let other: Vec<u32> = positions(&other_mask)
        .into_iter()
        .filter(|&p| g.symbol(p).is_some())
        .collect();
    assert_eq!(
        other, certified,
        "same bits, different basis — UNBOUND named"
    );

    // --- workload of the complete positive path, reported as measured ---
    assert_eq!(
        stats.rows_materialized, 0,
        "no rows materialized across the whole composition (Cube counters)"
    );
    assert!(
        stats.programs > 0,
        "native programs ran ({})",
        stats.programs
    );
    println!(
        "positive path: programs={}, rows_materialized={}",
        stats.programs, stats.rows_materialized
    );
    println!(
        "oracle total={oracle_total}, gated={expected_total} (p*={p_star}, degree={star_degree})"
    );
    println!("ungated={ungated}, full-K={kfull}, empty=0, foreign view refused");
    println!("full-vector oracle equality: {}", counts == oracle_vec);
}

// ---------------------------------------------------------------------------
// D-COGFLOW-0 v2: the SAME composed View folded through the admitted terminal
// (`Cube::bag_count_view_admitted`), with store-issued method authority.
// ---------------------------------------------------------------------------

mod admitted {
    use super::*;
    use lance_graph_contract::class_view::{ClassId, ClassView, WideFieldMask};
    use lance_graph_contract::ontology::{DisplayTemplate, FieldRef};
    use lance_graph_contract::set_rules::{Population, Truth};
    use lance_graph_dt64::dr::{FrameRevisions, FrameStore};
    use lance_graph_dt64::{
        view_class, AlgebraRef, Arg, BindStore, ClassSchema, Effect, Extent, LaneRefusal,
        MethodBinding, MethodId, Refusal, SchemaRev, SigRev, ValueDemand,
    };
    use lance_graph_xlog::cube::ViewFoldRefusal;
    use lance_graph_xlog::Word;

    const BAG_CLASS: u32 = 0xC0DE;
    const LENS: u32 = 0xAB;
    const BAGCOUNT: MethodId = MethodId(1);
    const NOT_BAG: MethodId = MethodId(2);
    /// Bag population, one step the wrong KNOWN word: every step resolves,
    /// so only the shape gate can refuse it (the NOT_BAG control cannot —
    /// a validator accepting any resolved Bag sequence would pass it).
    const WRONG_STEP: MethodId = MethodId(3);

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

    /// Bag population with the last step replaced by another KNOWN word.
    fn wrong_step_binding(id: MethodId) -> MethodBinding {
        let mut b = bag_binding(id, Population::Bag);
        b.effects[2] = Effect {
            target: 1,
            algebra: GC0,
            args: vec![Arg::Field(0)],
        };
        b
    }

    /// A store holding all three bindings; identical construction for every
    /// store, so two stores agree on every digest and differ ONLY in
    /// identity.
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
                wrong_step_binding(WRONG_STEP),
            ],
        )
        .expect("register");
        s
    }

    /// Compose the (K \ p*) ∩ C view over the resident cube and capture the
    /// reference basis the fold must be checked against: the frame and every
    /// scanned relation's space.
    fn compose(
        g: &mut Codegraph,
        k: &[u32],
        c: &[u32],
    ) -> (
        lance_graph_xlog::cube::View,
        lance_graph_dt64::dr::Frame,
        Vec<(u32, lance_graph_dt64::CoordSpace)>,
    ) {
        let (cube, table) = g.cube_and_table_mut();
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
    }

    #[test]
    fn admitted_view_terminal_store_issued_method_and_reference_currency() {
        let mut g = Codegraph::open(&data("certificate_store/main")).expect("store");
        g.attach_certificates(certs("kaf1_main")).expect("attach");

        let certified_mask = g
            .certified(&decls(), CLASS, RAIL, 0, C::Causes)
            .expect("declared");
        let certified: Vec<u32> = positions(&certified_mask)
            .into_iter()
            .filter(|&p| g.symbol(p).is_some())
            .collect();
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
        let k: Vec<u32> = subjects.iter().copied().filter(|&p| p != p_star).collect();

        let (view, under, held) = compose(&mut g, &k, &certified);
        let s = store();
        let r = s.method_ref(BAG_CLASS, BAGCOUNT).expect("issued");

        // --- positive: admission + currency + shape, then the same fold ---
        let counts = g
            .cube()
            .bag_count_view_admitted(
                &s,
                g.table().frames(),
                &r,
                words,
                g.table(),
                view,
                &under,
                &held,
            )
            .expect("admitted fold");
        // The oracle is sized by the fixture's FULL position domain, never
        // by `counts.len()`: every certified position — trailing zero-count
        // ones included — is part of the expectation. The fold's vector may
        // run longer (map-capacity padding past the last real position);
        // that tail must be structurally zero.
        let domain = certified_mask.len() * 64;
        assert!(
            counts.len() >= domain,
            "the fold covers the fixture's full position domain"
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
            "admitted fold equals the position-wise oracle over the full domain, zeros included"
        );
        assert!(
            counts[domain..].iter().all(|&c| c == 0),
            "positions past the fixture's domain carry no counts"
        );
        // ... and it IS the plain terminal over the same view — admission
        // adds checks, never a second evaluation path.
        let direct = g.cube().bag_count(g.table(), view).expect("direct fold");
        assert_eq!(
            counts, direct,
            "admitted fold == bag_count on the same view"
        );

        // --- foreign store: identical bindings, different issuer. The digest
        // matches (identical fixture); only the STAMP's issuer refuses. ---
        let s2 = store();
        let refused = g.cube().bag_count_view_admitted(
            &s2,
            g.table().frames(),
            &r,
            words,
            g.table(),
            view,
            &under,
            &held,
        );
        assert!(
            matches!(
                refused,
                Err(ViewFoldRefusal::Method(Refusal::ForeignStore { .. }))
            ),
            "another store's admission of this store's reference refuses: {refused:?}"
        );

        // --- signature-revision drift on the reference ---
        let mut drifted = r.clone();
        drifted.sig_rev = SigRev(99);
        let refused = g.cube().bag_count_view_admitted(
            &s,
            g.table().frames(),
            &drifted,
            words,
            g.table(),
            view,
            &under,
            &held,
        );
        assert!(
            matches!(
                refused,
                Err(ViewFoldRefusal::Method(
                    Refusal::SignatureRevisionMismatch { .. }
                ))
            ),
            "signature-revision drift refuses at admission: {refused:?}"
        );

        // --- shape: admitted method, wrong shape. Admission passes; the
        // shape gate is visibly a SEPARATE refusal after it. ---
        let r_shape = s.method_ref(BAG_CLASS, NOT_BAG).expect("issued");
        let refused = g.cube().bag_count_view_admitted(
            &s,
            g.table().frames(),
            &r_shape,
            words,
            g.table(),
            view,
            &under,
            &held,
        );
        assert!(
            matches!(
                refused,
                Err(ViewFoldRefusal::Shape(
                    lance_graph_xlog::BoundRefusal::NotBag
                ))
            ),
            "admitted-but-wrong-shape refuses at the shape gate: {refused:?}"
        );

        // --- shape: a BAG method with one wrong (resolvable) step. Every
        // word resolves, so UnknownWord cannot fire; the refusal must be
        // Shape, proving the sequence itself is checked. ---
        let r_wrong = s.method_ref(BAG_CLASS, WRONG_STEP).expect("issued");
        let refused = g.cube().bag_count_view_admitted(
            &s,
            g.table().frames(),
            &r_wrong,
            words,
            g.table(),
            view,
            &under,
            &held,
        );
        assert!(
            matches!(
                refused,
                Err(ViewFoldRefusal::Shape(
                    lance_graph_xlog::BoundRefusal::Shape
                ))
            ),
            "wrong step sequence refuses as Shape, not UnknownWord: {refused:?}"
        );

        // --- foreign view: identity check fires first ---
        let mut other = Codegraph::open(&data("certificate_store/main")).expect("store");
        let foreign_view = {
            let calls = other.cube_mut().scan(CALLS).expect("scan");
            let node = other.cube_mut().scan(NODE).expect("scan");
            other.cube_mut().join(node, 0, calls, 0).expect("join")
        };
        let refused = g.cube().bag_count_view_admitted(
            &s,
            g.table().frames(),
            &r,
            words,
            g.table(),
            foreign_view,
            &under,
            &held,
        );
        assert!(
            matches!(refused, Err(ViewFoldRefusal::ForeignView)),
            "foreign cube's view refuses at the identity gate: {refused:?}"
        );

        // --- foreign frame: the caller-held `under` is not this store's ---
        let foreign_frames = FrameStore::new(FrameRevisions {
            source: 0xF0,
            relation_map: 0xF0,
            coordinates: 0xF0,
        });
        let foreign_under = foreign_frames.seal();
        let refused = g.cube().bag_count_view_admitted(
            &s,
            g.table().frames(),
            &r,
            words,
            g.table(),
            view,
            &foreign_under,
            &held,
        );
        assert!(
            matches!(refused, Err(ViewFoldRefusal::Frame(LaneRefusal::Frame(_)))),
            "a frame the FrameStore did not seal refuses as Frame: {refused:?}"
        );

        // --- foreign frame STORE with its own seal: the seal validates
        // against the store that issued it, but that store is not the one
        // the resident table's data lives with — the residency gate must
        // refuse before the currency check is even consulted. ---
        let refused = g.cube().bag_count_view_admitted(
            &s,
            &foreign_frames,
            &r,
            words,
            g.table(),
            view,
            &foreign_under,
            &held,
        );
        assert!(
            matches!(
                refused,
                Err(ViewFoldRefusal::Frame(LaneRefusal::Frame(
                    lance_graph_dt64::dr::FrameRefusal::ForeignFrame
                )))
            ),
            "a non-resident store + its own seal refuses as ForeignFrame: {refused:?}"
        );

        // --- space drift: an edge logged between composition and fold moves
        // NODE's space; the frame did not advance, only the space check can
        // catch it. Fresh composition, then the drift, LAST (it mutates). ---
        let (view2, under2, held2) = compose(&mut g, &k, &certified);
        let (a, b) = (
            g.id_of(certified[0]).expect("global"),
            g.id_of(certified[1]).expect("global"),
        );
        {
            let (cube, table) = g.cube_and_table_mut();
            cube.add_edge(table, NODE, a, b).expect("log edge");
        }
        let refused = g.cube().bag_count_view_admitted(
            &s,
            g.table().frames(),
            &r,
            words,
            g.table(),
            view2,
            &under2,
            &held2,
        );
        match refused {
            Err(ViewFoldRefusal::Space { rel, held, current }) => {
                assert_eq!(rel, NODE, "the drifted relation is named");
                assert_ne!(held, Some(current), "held and current differ");
            }
            other => panic!("logged-edge drift must refuse as Space: {other:?}"),
        }
        println!("admitted terminal: positive == oracle; ForeignStore / sig-drift / shape / foreign-view / foreign-frame / space-drift all refused at their own gates");
    }
}
