//! QUACK-02 §9: the complete TORQUE continuation in one executable witness.
//!
//! Internal restriction (`Cube::bind` on the free columns — no evaluation)
//!     → external native composition (`Cube::join` — a View, runs nothing)
//!     → internal admitted terminal fold (`Cube::bag_count_view_admitted`).
//!
//! with the full admission chain exercised: store-issued `MethodRef`,
//! frame admission (resident frame store, currency on both the caller-held
//! frame and the cube's own seal), per-relation spaces held at composition
//! time, source authority — and the negative controls: a foreign frame
//! store, a stale frame, a drifted relation space, a wrong method shape
//! and an unknown word are each refused BEFORE any program runs.
//!
//! Fixture: the QUACK-01 relations, so the admitted answer is also
//! DuckDB-checked (`duckdb/cases_expected.tsv` q1/q10).

use lance_graph_contract::class_view::{ClassId, ClassView, WideFieldMask};
use lance_graph_contract::ontology::{DisplayTemplate, FieldRef};
use lance_graph_contract::set_rules::{Population, Truth};
use lance_graph_dt64::dr::{Frame, FrameRevisions, FrameStore, LocalMap, MapTable, Width};
use lance_graph_dt64::{
    view_class, AlgebraRef, Arg, BindStore, ClassSchema, CoordSpace, Effect, Extent, MethodBinding,
    MethodId, SchemaRev, SigRev, ValueDemand,
};
use lance_graph_xlog::cube::{Cube, View, ViewFoldRefusal};
use lance_graph_xlog::Word;
use quack_mult_lab::{scalar_three, R_FIXTURE, S_FIXTURE};

const TILE: u32 = 7;
const CLASS: u32 = 0x7F0E_0220;
const LENS: u32 = 0xAC;
const BAGCOUNT: MethodId = MethodId(1);
const WRONG_STEP: MethodId = MethodId(2);
const ALIEN_WORD: MethodId = MethodId(3);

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
/// A word inside the DECLARED lens that the caller's resolver deliberately
/// has no reading for (register accepts it; the shape check refuses it).
const ALIEN: AlgebraRef = AlgebraRef {
    lens: LENS,
    word: 3,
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

fn binding(id: MethodId, steps: Vec<Effect>) -> MethodBinding {
    MethodBinding {
        id,
        sig_rev: SigRev(1),
        name: format!("m{}", id.0),
        on: WideFieldMask::from_positions(&[0]),
        when: None,
        reads: WideFieldMask::from_positions(&[0]),
        effects: steps,
        population: Population::Bag,
        truth: Truth::TwoValued,
        demand: ValueDemand::Values,
    }
}

fn store() -> BindStore {
    let step = |target: u8, algebra: AlgebraRef| Effect {
        target,
        algebra,
        args: vec![Arg::Field(0)],
    };
    let mut s = BindStore::new();
    s.declare_algebra(LENS, SchemaRev(1), Extent::DR64_CUBE, vec![1, 1, 1, 1])
        .expect("lens");
    let view = BagView {
        basis: (0..3)
            .map(|i| FieldRef::new(format!("urn:quack02-torque/f{i}"), format!("f{i}")))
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
        vec![
            binding(BAGCOUNT, vec![step(1, GC0), step(1, GC1), step(2, MUL)]),
            // Bag population, but the step SEQUENCE is not the admitted shape.
            binding(WRONG_STEP, vec![step(1, GC0), step(1, GC1), step(1, GC0)]),
            // Right shape, but the product word has no reading here.
            binding(ALIEN_WORD, vec![step(1, GC0), step(1, GC1), step(2, ALIEN)]),
        ],
    )
    .expect("register");
    s
}

/// The fixture cube, the composed view (restriction → composition), the
/// frame it was composed under and the held relation spaces.
fn composed() -> (MapTable, Cube, View, Frame, Vec<(u32, CoordSpace)>) {
    let mut all: Vec<u64> = R_FIXTURE
        .iter()
        .chain(S_FIXTURE.iter())
        .flat_map(|&(a, b)| [u64::from(a), u64::from(b)])
        .collect();
    all.sort_unstable();
    all.dedup();
    let mut t = MapTable::new(1, 1);
    t.advance(
        1,
        1,
        vec![(TILE, Some(LocalMap::prepare(Width::W256, &all).unwrap()))],
    );
    let mut cube = Cube::new(&t, &t.seal(), TILE, &[&R_FIXTURE, &S_FIXTURE]).unwrap();
    // Internal restriction: bind R's free column to a=1, S's to y=3.
    let l = cube.scan(0).unwrap();
    let l = cube.bind(&t, l, 0, 1).unwrap();
    let r = cube.scan(1).unwrap();
    let r = cube.bind(&t, r, 1, 3).unwrap();
    // External native composition: the join view. Nothing has run yet.
    let view = cube.join(l, 1, r, 0).unwrap();
    let under = cube.frame().clone();
    let held = vec![(0u32, cube.rel_space(0)), (1u32, cube.rel_space(1))];
    (t, cube, view, under, held)
}

#[test]
fn torque_the_full_admitted_continuation() {
    let (t, cube, view, under, held) = composed();
    let s = store();
    let r = s.method_ref(CLASS, BAGCOUNT).expect("issued");

    let programs_before = cube.stats().programs;
    let counts = cube
        .bag_count_view_admitted(&s, t.frames(), &r, words, &t, view, &under, &held)
        .expect("the admitted fold runs");
    assert!(
        cube.stats().programs > programs_before,
        "the admitted fold ran programs (not vacuous)"
    );

    // The answer is the QUACK-01 fixture answer: b=7 → 4, b=8 → 1.
    let map = t.map(&t.seal(), TILE).unwrap();
    assert_eq!(counts[map.local(7).unwrap() as usize], 4);
    assert_eq!(counts[map.local(8).unwrap() as usize], 1);
    assert_eq!(
        counts.iter().map(|&c| c as i128).sum::<i128>(),
        scalar_three(&R_FIXTURE, &S_FIXTURE, 1, 3).multiplicity,
        "admitted continuation == scalar oracle == DuckDB q1"
    );
}

/// Every negative control is refused BEFORE a program runs.
#[test]
fn torque_negative_controls() {
    let (mut t, cube, view, under, held) = composed();
    let s = store();
    let r = s.method_ref(CLASS, BAGCOUNT).expect("issued");

    // 1. A foreign frame store, even with its own seal. The refusal comes
    //    BEFORE any program runs: the cube's program counter cannot move.
    let foreign = FrameStore::new(FrameRevisions {
        source: 0xF0,
        relation_map: 0xF0,
        coordinates: 0xF0,
    });
    let foreign_under = foreign.seal();
    let programs_before = cube.stats().programs;
    let err = cube
        .bag_count_view_admitted(&s, &foreign, &r, words, &t, view, &foreign_under, &held)
        .unwrap_err();
    assert!(
        matches!(err, ViewFoldRefusal::Frame(_)),
        "foreign store: {err:?}"
    );
    assert_eq!(
        cube.stats().programs,
        programs_before,
        "control 1 refused before execution"
    );

    // 2. A stale caller frame: advance the resident table past `under`.
    t.advance(2, 2, vec![]);
    let programs_before = cube.stats().programs;
    let err = cube
        .bag_count_view_admitted(&s, t.frames(), &r, words, &t, view, &under, &held)
        .unwrap_err();
    assert!(matches!(err, ViewFoldRefusal::Frame(_)), "stale: {err:?}");
    assert_eq!(
        cube.stats().programs,
        programs_before,
        "control 2 refused before execution"
    );

    // 3. A drifted relation space: log an edge after the spaces were held.
    //    Fresh fixture: the frame stays current, so the SPACE check is the
    //    gate that fires, not a stale frame.
    let (t2, mut cube2, view2, _under2, held2) = composed();
    cube2.add_edge(&t2, 0, 2, 7).unwrap();
    let current2 = t2.seal();
    let programs_before = cube2.stats().programs;
    let err = cube2
        .bag_count_view_admitted(&s, t2.frames(), &r, words, &t2, view2, &current2, &held2)
        .unwrap_err();
    assert!(
        matches!(err, ViewFoldRefusal::Space { .. }),
        "drift: {err:?}"
    );
    assert_eq!(
        cube2.stats().programs,
        programs_before,
        "control 3 refused before execution"
    );

    // Controls 4-5 run on the drift fixture: frame current, spaces held
    // after the logged edge, so only the SHAPE/WORD gates can fire.
    let held2 = held_spaces_now(&cube2);

    // 4. Wrong method shape (admitted method, wrong step sequence).
    let rw = s.method_ref(CLASS, WRONG_STEP).expect("issued");
    let programs_before = cube2.stats().programs;
    let err = cube2
        .bag_count_view_admitted(&s, t2.frames(), &rw, words, &t2, view2, &current2, &held2)
        .unwrap_err();
    assert!(matches!(err, ViewFoldRefusal::Shape(_)), "shape: {err:?}");
    assert_eq!(
        cube2.stats().programs,
        programs_before,
        "control 4 refused before execution"
    );

    // 5. A word without a reading.
    let ra = s.method_ref(CLASS, ALIEN_WORD).expect("issued");
    let programs_before = cube2.stats().programs;
    let err = cube2
        .bag_count_view_admitted(&s, t2.frames(), &ra, words, &t2, view2, &current2, &held2)
        .unwrap_err();
    assert!(matches!(err, ViewFoldRefusal::Shape(_)), "word: {err:?}");
    assert_eq!(
        cube2.stats().programs,
        programs_before,
        "control 5 refused before execution"
    );
}

/// The spaces as they are NOW (for the post-drift negative controls).
fn held_spaces_now(cube: &Cube) -> Vec<(u32, CoordSpace)> {
    vec![(0u32, cube.rel_space(0)), (1u32, cube.rel_space(1))]
}
