//! D-COGFLOW-0: the admission boundary of [`Cube::bag_count_view_admitted`].
//!
//! The codegraph witness (EXO-547) proves the positive fold against an
//! oracle; these tests prove the negative half at the boundary itself: a
//! caller-chosen foreign frame store — even together with a seal that store
//! issued itself — and a frame the resident table has since advanced past
//! are both refused BEFORE any program runs, and the unchanged resident
//! basis still folds afterwards.

// Only `table` and `TILE` are reused here; the rest of the shared fixture
// serves tests/method.rs.
#[allow(dead_code)]
#[path = "support/method.rs"]
mod support;

use support::{table, TILE};

use lance_graph_contract::class_view::{ClassId, ClassView, WideFieldMask};
use lance_graph_contract::ontology::{DisplayTemplate, FieldRef};
use lance_graph_contract::set_rules::{Population, Truth};
use lance_graph_dt64::dr::{Frame, FrameRefusal, FrameRevisions, FrameStore, MapTable};
use lance_graph_dt64::{
    view_class, AlgebraRef, Arg, BindStore, ClassSchema, CoordSpace, Effect, Extent, LaneRefusal,
    MethodBinding, MethodId, SchemaRev, SigRev, ValueDemand,
};
use lance_graph_xlog::cube::{Cube, View, ViewFoldRefusal};
use lance_graph_xlog::Word;

const CLASS: u32 = 0x7F0E_00AD;
const LENS: u32 = 0xAD;
const BAGCOUNT: MethodId = MethodId(1);
/// Bag population, but one step resolves to the wrong KNOWN word: the shape
/// gate, not the word resolver, must be what refuses it.
const WRONG_STEP: MethodId = MethodId(2);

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

struct BagView {
    basis: Vec<FieldRef>,
}

impl ClassView for BagView {
    fn fields(&self, class: ClassId) -> &[FieldRef] {
        if view_class(CLASS) == class {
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

fn bag_binding(id: MethodId, wrong_step: bool) -> MethodBinding {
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
        effects: if wrong_step {
            // Every word resolves; the SEQUENCE is not the admitted shape.
            vec![step(1, GC0), step(1, GC1), step(1, GC0)]
        } else {
            vec![step(1, GC0), step(1, GC1), step(2, MUL)]
        },
        population: Population::Bag,
        truth: Truth::TwoValued,
        demand: ValueDemand::Values,
    }
}

fn store() -> BindStore {
    let mut s = BindStore::new();
    s.declare_algebra(LENS, SchemaRev(1), Extent::DR64_CUBE, vec![1, 1, 1])
        .expect("lens");
    let view = BagView {
        basis: (0..3)
            .map(|i| FieldRef::new(format!("urn:view-admission/f{i}"), format!("f{i}")))
            .collect(),
    };
    s.register(
        &view,
        CLASS,
        ClassSchema {
            schema_rev: SchemaRev(1),
            field_count: 3,
            extent: Extent::DR64_CUBE,
        },
        vec![bag_binding(BAGCOUNT, false), bag_binding(WRONG_STEP, true)],
    )
    .expect("register");
    s
}

/// 41 edges over ids 100..130, with repeats in both columns. One edge is there
/// twice: counting such a relation runs a program, and these tests tell by
/// that whether anything ran.
fn edges() -> Vec<(u32, u32)> {
    (0..40u32)
        .chain([0])
        .map(|i| (100 + (i * 7) % 13, 110 + (i * 5) % 19))
        .collect()
}

fn ids() -> Vec<u32> {
    (100..130).collect()
}

/// A self-join view over the resident cube, with the reference basis the
/// fold is checked against: the frame and the scanned relation's space.
fn composed() -> (MapTable, Cube, View, Frame, Vec<(u32, CoordSpace)>) {
    let t = table(&ids());
    let mut cube = Cube::new(&t, &t.seal(), TILE, &[&edges()]).unwrap();
    let left = cube.scan(0).expect("scan");
    let right = cube.scan(0).expect("scan");
    let view = cube.join(left, 0, right, 0).expect("join");
    let under = cube.frame().clone();
    let held = vec![(0u32, cube.rel_space(0))];
    (t, cube, view, under, held)
}

/// FAILS IF: a caller-chosen frame store together with its OWN seal passes
/// the boundary — the seal must belong to the store the resident table's
/// data lives with, or nothing may run.
#[test]
fn a_foreign_frame_store_with_its_own_seal_is_refused_before_any_program_runs() {
    let (t, cube, view, under, held) = composed();
    let s = store();
    let r = s.method_ref(CLASS, BAGCOUNT).expect("issued");

    // Positive control: the resident basis folds.
    let counts = cube
        .bag_count_view_admitted(&s, t.frames(), &r, words, &t, view, &under, &held)
        .expect("resident basis folds");
    let programs_after_positive = cube.stats().programs;
    assert!(programs_after_positive > 0, "the fold ran programs");

    // The review case: a second FrameStore and a seal it issued itself.
    // `check_positions_frame` would accept that pair; only the residency
    // gate (D-LANESOCK) ties `frames` to the resident table.
    let foreign = FrameStore::new(FrameRevisions {
        source: 0xF0,
        relation_map: 0xF0,
        coordinates: 0xF0,
    });
    let foreign_under = foreign.seal();
    let refused =
        cube.bag_count_view_admitted(&s, &foreign, &r, words, &t, view, &foreign_under, &held);
    assert!(
        matches!(
            refused,
            Err(ViewFoldRefusal::Frame(LaneRefusal::Frame(
                FrameRefusal::ForeignFrame
            )))
        ),
        "a non-resident store refuses as ForeignFrame: {refused:?}"
    );
    assert_eq!(
        cube.stats().programs,
        programs_after_positive,
        "no program ran for the refused call"
    );

    // The unchanged resident basis still folds, to the same counts.
    let again = cube
        .bag_count_view_admitted(&s, t.frames(), &r, words, &t, view, &under, &held)
        .expect("resident basis still folds");
    assert_eq!(counts, again);
}

/// FAILS IF: a frame the resident table has advanced past still admits the
/// fold, or the refusal comes only after evaluation started.
#[test]
fn a_frame_change_after_composition_is_refused_before_any_program_runs() {
    let (mut t, cube, view, under, held) = composed();
    let s = store();
    let r = s.method_ref(CLASS, BAGCOUNT).expect("issued");
    let before = cube.stats().programs;

    // Advance the resident table: every prior seal is stale.
    t.advance(1, 2, vec![(TILE, None)]);
    let refused = cube.bag_count_view_admitted(&s, t.frames(), &r, words, &t, view, &under, &held);
    assert!(
        matches!(refused, Err(ViewFoldRefusal::Frame(_))),
        "a stale frame refuses as Frame: {refused:?}"
    );
    assert_eq!(
        cube.stats().programs,
        before,
        "no program ran for the refused call"
    );
}

/// FAILS IF: a cube holding a seal the resident store has advanced past
/// still folds under a caller's CURRENT seal. The `CubeLanes::current`
/// discipline checks the cube's own frame, not only the caller's: with the
/// cube-frame check disabled this test goes red on its own (the caller
/// seal below is current, the refusal can only come from the cube side).
#[test]
fn a_current_caller_seal_with_a_stale_cube_seal_is_refused() {
    let (mut t, cube, view, _under, held) = composed();
    let s = store();
    let r = s.method_ref(CLASS, BAGCOUNT).expect("issued");
    let before = cube.stats().programs;

    // The table advances; the CUBE keeps its old seal while the caller
    // freshly re-seals — the caller's frame is current, the cube's is not.
    t.advance(1, 2, vec![(TILE, None)]);
    let current = t.seal();
    let refused =
        cube.bag_count_view_admitted(&s, t.frames(), &r, words, &t, view, &current, &held);
    assert!(
        matches!(refused, Err(ViewFoldRefusal::Frame(_))),
        "a stale cube seal refuses as Frame even under a current caller seal: {refused:?}"
    );
    assert_eq!(
        cube.stats().programs,
        before,
        "no program ran for the refused call"
    );
}

/// FAILS IF: a store-issued bag method with one wrong (but resolvable) step
/// passes the shape gate — admission succeeded, so the refusal must be
/// `Shape`, and no program may run.
#[test]
fn a_bag_method_with_one_wrong_step_is_refused_at_the_shape_gate() {
    let (t, cube, view, under, held) = composed();
    let s = store();
    let r = s.method_ref(CLASS, WRONG_STEP).expect("issued");
    let before = cube.stats().programs;

    let refused = cube.bag_count_view_admitted(&s, t.frames(), &r, words, &t, view, &under, &held);
    assert!(
        matches!(
            refused,
            Err(ViewFoldRefusal::Shape(
                lance_graph_xlog::BoundRefusal::Shape
            ))
        ),
        "wrong step sequence refuses as Shape, not UnknownWord: {refused:?}"
    );
    assert_eq!(
        cube.stats().programs,
        before,
        "no program ran for the refused call"
    );
}
