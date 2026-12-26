//! D-COGFLOW-0 P1 (EXO-555): a composed two-leaf view folded under a method
//! R2IL lowered, with the method's operands, targets and guard checked
//! against the view ([`Cube::bag_count_view_prepared`]).
//!
//! Every oracle walks the two edge lists directly. It shares no lowering with
//! the cube (no Quack, no mask-risc) and none with R2IL; the only shared
//! piece is DR's map, which says which position a global id has.
//!
//! The acceptance matrix these tests implement is the CLAIM on EXO-555:
//! W1..W5 positive, U1-a..e, M1, U2-a..d, U3-a negative. Every negative also
//! asserts that no program ran for the refused call.

mod counting;

use std::collections::BTreeMap;

use lance_graph_contract::class_view::{ClassId, ClassView, WideFieldMask};
use lance_graph_contract::ontology::{DisplayTemplate, FieldRef};
use lance_graph_contract::set_algebra::{Cmp, Logic, SetExpr};
use lance_graph_contract::set_rules::{Population, Truth};
use lance_graph_dt64::dr::{Axis, Focus, Guards, LocalMap, MapTable, Scope, Width};
use lance_graph_dt64::{
    AlgebraRef, Arg, BasisDigest, BindStore, ClassSchema, Effect, Extent, Guard, LaneBinding,
    LaneRefusal, LaneRequest, MethodBinding, MethodId, MethodRef, Refusal, RouteAt, SchemaRev,
    SigRev, ValueDemand,
};
use lance_graph_mask_risc::{Foreign, LaneRef, Planes};
use lance_graph_r2il::binding::{
    prepare, prepare_gated, run, ExecPermit, ExecRefusal, FieldLanes, Prepared, R2ilLens,
    Resolution,
};
use lance_graph_r2il::polyfill::{
    polyfill_arities, position_of, HARDCODED, POLYFILL, POLYFILL_LENS,
};
use lance_graph_r2il::FoldDialect;
use lance_graph_xlog::cube::{
    Cube, CubeLanes, CubeRefusal, PreparedRefusal, View, ViewFoldRefusal,
};

const TILE: u32 = 5;
const CLASS: u32 = 0x7F0E_0055;
const CLASS_VIEW: ClassId = 0x7F0E;
const REV: SchemaRev = SchemaRev(1);
const POSITION: u16 = 3;
const READER: Scope = Scope { id: 9 };
const FOCUS: Focus = Focus { revision: 1 };
const LENS: R2ilLens = R2ilLens {
    lens: POLYFILL_LENS,
    schema_rev: REV,
};

// One class basis over both leaves (D3): A's two columns, B's two columns,
// then the fields a method writes.
const AX: u8 = 0;
const AY: u8 = 1;
const BX: u8 = 2;
const BY: u8 = 3;
const T0: u8 = 4;
const T1: u8 = 5;
const T2: u8 = 6;
/// A second field over A's x column: the class view names it with A.x's
/// predicate, so a left leaf that binds it maps it to the same lane as AX.
const AX_ALIAS: u8 = 7;
const N_FIELDS: usize = 8;
const PRED: [&str; 4] = ["lab:a/x", "lab:a/y", "lab:b/x", "lab:b/y"];

// Relation ids in the cube: A is 0, B is 1. The view joins A.y = B.x.
const REL_A: u32 = 0;
const REL_B: u32 = 1;

/// A two-valued guard constant on A's x and B's y (global ids).
const GUARD_AX: u32 = 103;
const GUARD_BY: u32 = 105;

mod id {
    pub const BAG: u32 = 1;
    pub const GUARD_A: u32 = 2;
    pub const GUARD_AB: u32 = 3;
    pub const CROSS: u32 = 4;
    pub const KLEENE: u32 = 5;
    pub const SYM: u32 = 6;
    pub const RIGHT_FIELD_FIRST: u32 = 7;
    pub const SWAPPED: u32 = 8;
    pub const NON_JOIN: u32 = 9;
    pub const ADD_NOT_MUL: u32 = 10;
    pub const WRITES_A_READ: u32 = 11;
    pub const DISTINCT: u32 = 12;
    pub const SIGNED: u32 = 13;
    pub const ALIAS: u32 = 14;
    /// `deg_A` at coordinate p is method `EXT_A + p`, `deg_B` is `EXT_B + p`.
    pub const EXT_A: u32 = 100;
    pub const EXT_B: u32 = 400;
}

fn ids() -> Vec<u32> {
    (100..130).collect()
}

/// 40 edges, repeats in both columns.
fn edges_a() -> Vec<(u32, u32)> {
    (0..40u32)
        .map(|i| (100 + (i * 7) % 13, 110 + (i * 5) % 19))
        .collect()
}

/// 35 edges whose x ranges over A's y values, repeats included.
fn edges_b() -> Vec<(u32, u32)> {
    (0..35u32)
        .map(|i| (110 + (i * 3) % 19, 100 + (i * 11) % 17))
        .collect()
}

fn table() -> MapTable {
    let mut all: Vec<u64> = ids().iter().map(|&i| u64::from(i)).collect();
    all.sort_unstable();
    let mut t = MapTable::new(1, 1);
    t.advance(
        1,
        1,
        vec![(TILE, Some(LocalMap::prepare(Width::W256, &all).unwrap()))],
    );
    t
}

struct ViewDef {
    class: Vec<FieldRef>,
    lens: Vec<FieldRef>,
}

impl ViewDef {
    fn new() -> Self {
        let mut class: Vec<FieldRef> = PRED
            .iter()
            .map(|p| FieldRef::new(*p, p.rsplit('/').next().unwrap_or(p)))
            .collect();
        class.extend(
            (class.len()..usize::from(AX_ALIAS))
                .map(|i| FieldRef::new(format!("lab:t/{i}"), format!("t{i}"))),
        );
        class.push(FieldRef::new(PRED[0], "x_alias"));
        let lens = POLYFILL
            .iter()
            .map(|w| FieldRef::new(format!("lab:polyfill/{}", w.aliases[0]), w.aliases[0]))
            .collect();
        ViewDef { class, lens }
    }
}

impl ClassView for ViewDef {
    fn fields(&self, class: ClassId) -> &[FieldRef] {
        match class {
            CLASS_VIEW => &self.class,
            HARDCODED => &self.lens,
            _ => &[],
        }
    }
    fn lens_fields(&self, lens: u32) -> Option<&[FieldRef]> {
        (lens == POLYFILL_LENS).then_some(self.lens.as_slice())
    }
    fn template(&self, _class: ClassId) -> DisplayTemplate {
        DisplayTemplate::Card
    }
    fn dolce_category_id(&self, _class: ClassId) -> u8 {
        0
    }
}

fn word(target: u8, name: &str, args: Vec<Arg>) -> Effect {
    Effect {
        target,
        algebra: AlgebraRef {
            lens: POLYFILL_LENS,
            word: position_of(name).unwrap_or_else(|| panic!("{name:?} is no polyfill alias")),
        },
        args,
    }
}

fn binding(id: u32, when: Option<Guard>, effects: Vec<Effect>) -> MethodBinding {
    let reads = WideFieldMask::from_positions(&[AX, AY, BX, BY]);
    MethodBinding {
        id: MethodId(id),
        sig_rev: SigRev(1),
        name: format!("m{id}"),
        on: reads.clone(),
        when,
        reads,
        effects,
        population: Population::Bag,
        truth: Truth::TwoValued,
        demand: ValueDemand::Values,
    }
}

/// `COUNT(Present(l))`, `COUNT(Present(r))`, `op(T0, T1)`.
fn bag_effects(l: u8, r: u8, op: &str, mul_args: [u8; 2]) -> Vec<Effect> {
    vec![
        word(T0, "COUNT", vec![Arg::Present(l)]),
        word(T1, "COUNT", vec![Arg::Present(r)]),
        word(
            T2,
            op,
            vec![Arg::Field(mul_args[0]), Arg::Field(mul_args[1])],
        ),
    ]
}

/// The external count of one leaf at one coordinate: `=`(field, p), COUNT.
fn ext_effects(field: u8, p: u32) -> Vec<Effect> {
    vec![
        word(T0, "=", vec![Arg::Field(field), Arg::Const(i64::from(p))]),
        word(T1, "COUNT", vec![Arg::Field(T0)]),
    ]
}

struct World {
    store: BindStore,
    view: ViewDef,
    route: RouteAt,
}

fn coord(t: &MapTable, global: u32) -> u32 {
    let map = t.map(&t.seal(), TILE).unwrap();
    u32::from(map.local(u64::from(global)).unwrap())
}

fn world(t: &MapTable) -> World {
    let (ax, by) = (coord(t, GUARD_AX), coord(t, GUARD_BY));
    let two = |e: SetExpr| Some(Guard::new(e, Logic::TwoValued));
    let std = || bag_effects(AY, BX, "*", [T0, T1]);
    let mut methods = vec![
        binding(id::BAG, None, std()),
        binding(id::GUARD_A, two(SetExpr::eq_u32(u16::from(AX), ax)), std()),
        binding(
            id::GUARD_AB,
            two(SetExpr::And(vec![
                SetExpr::eq_u32(u16::from(AX), ax),
                SetExpr::ne_u32(u16::from(BY), by),
            ])),
            std(),
        ),
        binding(
            id::CROSS,
            two(SetExpr::Or(vec![
                SetExpr::eq_u32(u16::from(AX), ax),
                SetExpr::eq_u32(u16::from(BY), by),
            ])),
            std(),
        ),
        binding(
            id::KLEENE,
            Some(Guard::new(
                SetExpr::eq_u32(u16::from(AX), ax),
                Logic::Kleene,
            )),
            std(),
        ),
        binding(id::SYM, two(SetExpr::Sym(0)), std()),
        binding(
            id::RIGHT_FIELD_FIRST,
            None,
            bag_effects(BX, BX, "*", [T0, T1]),
        ),
        binding(id::SWAPPED, None, bag_effects(AY, BX, "*", [T1, T0])),
        binding(id::NON_JOIN, None, bag_effects(AX, BX, "*", [T0, T1])),
        binding(id::ADD_NOT_MUL, None, bag_effects(AY, BX, "+", [T0, T1])),
        // Step 1 writes AX, a field the method reads and the left leaf lends.
        binding(
            id::WRITES_A_READ,
            None,
            vec![
                word(T0, "COUNT", vec![Arg::Present(AY)]),
                word(AX, "COUNT", vec![Arg::Present(BX)]),
                word(T2, "*", vec![Arg::Field(T0), Arg::Field(AX)]),
            ],
        ),
        MethodBinding {
            population: Population::Distinct,
            ..binding(id::DISTINCT, None, std())
        },
        binding(
            id::SIGNED,
            two(SetExpr::i32(u16::from(AX), Cmp::Lt, 5)),
            std(),
        ),
        {
            let reads = WideFieldMask::from_positions(&[AX, AY, BX, BY, AX_ALIAS]);
            MethodBinding {
                on: reads.clone(),
                reads,
                ..binding(
                    id::ALIAS,
                    two(SetExpr::eq_u32(u16::from(AX_ALIAS), ax)),
                    std(),
                )
            }
        },
    ];
    let n = ids().len() as u32;
    for p in 0..n {
        methods.push(binding(id::EXT_A + p, None, ext_effects(AY, p)));
        methods.push(binding(id::EXT_B + p, None, ext_effects(BX, p)));
    }
    let mut store = BindStore::new();
    let view = ViewDef::new();
    store
        .declare_algebra(POLYFILL_LENS, REV, Extent::DR64_CUBE, polyfill_arities())
        .unwrap();
    store
        .register(
            &view,
            CLASS,
            ClassSchema {
                schema_rev: REV,
                field_count: N_FIELDS,
                // Two predicate tiles: the ten bag methods and one external
                // count per leaf and coordinate (W5) do not fit in 64.
                extent: Extent {
                    predicate: Axis::new(Width::W64, 2),
                    ..Extent::DR64_CUBE
                },
            },
            methods,
        )
        .unwrap();
    let version = store.route(POSITION, CLASS).unwrap();
    World {
        store,
        view,
        route: RouteAt {
            position: POSITION,
            version,
        },
    }
}

fn method(w: &World, id: u32) -> MethodRef {
    w.store.method_ref(CLASS, MethodId(id)).expect("issued")
}

/// The plan R2IL binds for method `id`: `prepare_gated` for a method with a
/// WHEN, `prepare` otherwise.
fn plan(w: &World, t: &MapTable, id: u32) -> Result<Prepared, ExecRefusal> {
    let r = method(w, id);
    let guards = Guards {
        frame: t.seal(),
        focus: FOCUS,
        scope: READER,
    };
    let res = Resolution {
        method: &r,
        schema_rev: REV,
        route: (w.route.version, POSITION),
        guards: &guards,
    };
    let gated = w.store.admit(&r).expect("admitted").when.is_some();
    if gated {
        prepare_gated(&w.store, &w.view, LENS, &res, t.frames(), (FOCUS, READER))
    } else {
        prepare(&w.store, &w.view, LENS, &res, t.frames(), (FOCUS, READER))
    }
}

fn lanes<'a>(cube: &'a Cube, t: &'a MapTable, rel: u32) -> CubeLanes<'a> {
    // Positions of the class basis (EXO-469): A lends AX, AY and the alias
    // of AX's column; B lends BX, BY.
    let basis = BasisDigest::registered(&ViewDef::new(), CLASS, REV).unwrap();
    if rel == REL_A {
        CubeLanes::new(cube, t, rel, CLASS, REV, basis, [AX, AY], READER).with_alias(AX_ALIAS, AX)
    } else {
        CubeLanes::new(cube, t, rel, CLASS, REV, basis, [BX, BY], READER)
    }
}

fn bind(w: &World, t: &MapTable, src: &CubeLanes<'_>, fields: &[u8]) -> LaneBinding {
    try_bind(w, t, src, fields).expect("leaf binds")
}

fn try_bind(
    w: &World,
    t: &MapTable,
    src: &CubeLanes<'_>,
    fields: &[u8],
) -> Result<LaneBinding, LaneRefusal> {
    bind_at(w, t, src, fields, w.route)
}

/// [`try_bind`] through an explicit route.
fn bind_at(
    w: &World,
    t: &MapTable,
    src: &CubeLanes<'_>,
    fields: &[u8],
    route: RouteAt,
) -> Result<LaneBinding, LaneRefusal> {
    w.store.bind_lanes(
        &w.view,
        t.frames(),
        src,
        LaneRequest {
            route,
            rev: REV,
            fields: &WideFieldMask::from_positions(fields),
            frame: &t.seal(),
            scope: READER,
            selection: src.space(),
        },
    )
}

/// A join of A and B on A.y = B.x.
fn ab_view(cube: &mut Cube) -> View {
    let a = cube.scan(REL_A).unwrap();
    let b = cube.scan(REL_B).unwrap();
    cube.join(a, 1, b, 0).unwrap()
}

/// Derivations per join value by walking the edges: rows of A ending in y
/// (that pass `ga` on A's x) times rows of B starting at y (that pass `gb`
/// on B's y). Global ids; zero entries omitted.
fn oracle(
    a: &[(u32, u32)],
    b: &[(u32, u32)],
    ga: impl Fn(u32) -> bool,
    gb: impl Fn(u32) -> bool,
) -> BTreeMap<u32, i64> {
    let mut da: BTreeMap<u32, i64> = BTreeMap::new();
    let mut db: BTreeMap<u32, i64> = BTreeMap::new();
    for &(x, y) in a {
        if ga(x) {
            *da.entry(y).or_default() += 1;
        }
    }
    for &(x, y) in b {
        if gb(y) {
            *db.entry(x).or_default() += 1;
        }
    }
    da.iter()
        .filter_map(|(y, ca)| db.get(y).map(|cb| (*y, ca * cb)))
        .collect()
}

/// The terminal's per-position vector as global id → count, zeros omitted.
fn by_global(t: &MapTable, counts: &[i64]) -> BTreeMap<u32, i64> {
    let map = t.map(&t.seal(), TILE).unwrap();
    counts
        .iter()
        .enumerate()
        .filter(|(_, c)| **c != 0)
        .map(|(p, c)| (map.global(p as u8).unwrap() as u32, *c))
        .collect()
}

struct Fixture {
    t: MapTable,
    w: World,
    a: Vec<(u32, u32)>,
    b: Vec<(u32, u32)>,
}

fn fixture() -> Fixture {
    let t = table();
    let w = world(&t);
    Fixture {
        t,
        w,
        a: edges_a(),
        b: edges_b(),
    }
}

fn cube(f: &Fixture) -> Cube {
    Cube::new(&f.t, &f.t.seal(), TILE, &[&f.a, &f.b]).unwrap()
}

/// Runs the terminal for method `id` over `view` with fresh leaf bindings.
fn fold(f: &Fixture, cube: &Cube, view: View, id: u32) -> Result<Vec<i64>, ViewFoldRefusal> {
    let (sa, sb) = (lanes(cube, &f.t, REL_A), lanes(cube, &f.t, REL_B));
    let (ba, bb) = (
        bind(&f.w, &f.t, &sa, &[AX, AY]),
        bind(&f.w, &f.t, &sb, &[BX, BY]),
    );
    let p = plan(&f.w, &f.t, id).expect("R2IL prepares the plan");
    cube.bag_count_view_prepared(
        &f.w.store,
        f.t.frames(),
        &p,
        &f.t,
        view,
        [(&ba, &sa), (&bb, &sb)],
    )
}

/// Asserts `id` is refused with `want` and that no program ran for it.
fn refused(f: &Fixture, cube: &mut Cube, view: View, id: u32, want: PreparedRefusal) {
    let before = cube.stats().programs;
    let got = fold(f, cube, view, id);
    assert_eq!(got, Err(ViewFoldRefusal::Prepared(want)), "method {id}");
    assert_eq!(
        cube.stats().programs,
        before,
        "no program ran for method {id}"
    );
}

// ---------------------------------------------------------------- positive

/// W1. FAILS IF: the two leaves' counts are not grouped by their own join
/// columns, multiplicity is lost, or a tuple is built.
#[test]
fn w1_two_leaf_bag_count_matches_the_edge_walk() {
    let f = fixture();
    let mut cube = cube(&f);
    let view = ab_view(&mut cube);
    let got = fold(&f, &cube, view, id::BAG).expect("folds");
    let want = oracle(&f.a, &f.b, |_| true, |_| true);
    assert!(
        want.len() > 3 && want.values().any(|c| *c > 1),
        "non-trivial oracle"
    );
    assert_eq!(by_global(&f.t, &got), want);
    assert_eq!(
        got,
        cube.bag_count(&f.t, view).unwrap(),
        "same as the unadmitted terminal"
    );
    assert_eq!(cube.stats().rows_materialized, 0, "no tuple built");
}

/// W1b. FAILS IF: the fold over lent buffers answers otherwise, keeps what a
/// buffer held, allocates without a guard, or writes before every check has
/// passed; or a guard allocates more per row than one bit.
#[test]
fn w1b_lent_buffers_answer_the_same_and_allocate_no_lane() {
    let mut guarded = Vec::new();
    for copies in [1, 16] {
        let mut f = fixture();
        f.a = f.a.repeat(copies);
        f.b = f.b.repeat(copies);
        let mut cube = cube(&f);
        let view = ab_view(&mut cube);
        let (sa, sb) = (lanes(&cube, &f.t, REL_A), lanes(&cube, &f.t, REL_B));
        let (ba, bb) = (
            bind(&f.w, &f.t, &sa, &[AX, AY]),
            bind(&f.w, &f.t, &sb, &[BX, BY]),
        );
        let mut scratch = cube.join_scratch();
        let n = fold(&f, &cube, view, id::BAG).unwrap().len();
        let mut out = vec![-7i64; n];
        let mut fold_into = |id: u32, out: &mut [i64]| {
            let p = plan(&f.w, &f.t, id).expect("R2IL prepares the plan");
            let before = counting::seen();
            let r = cube.bag_count_view_prepared_into(
                &f.w.store,
                f.t.frames(),
                &p,
                &f.t,
                view,
                [(&ba, &sa), (&bb, &sb)],
                &mut scratch,
                out,
            );
            let after = counting::seen();
            (r, after.0 - before.0, after.1 - before.1)
        };
        // Refused while the plan is read: nothing written.
        let (r, ..) = fold_into(id::CROSS, &mut out);
        assert!(matches!(r, Err(ViewFoldRefusal::Prepared(_))), "{r:?}");
        assert!(out.iter().all(|&x| x == -7), "a refusal writes nothing");
        let (r, ..) = fold_into(id::BAG, &mut out[1..]);
        assert_eq!(
            r,
            Err(ViewFoldRefusal::Cube(CubeRefusal::BufferSize {
                part: "out",
                need: n,
                have: n - 1
            }))
        );
        let mut answers = Vec::new();
        for id in [id::BAG, id::GUARD_AB, id::BAG] {
            let (r, count, bytes) = fold_into(id, &mut out);
            assert_eq!(r, Ok(()));
            assert_eq!(out, fold(&f, &cube, view, id).unwrap(), "method {id}");
            if id == id::BAG {
                assert_eq!(count, 0, "an unguarded fold");
            } else {
                guarded.push((count, bytes));
            }
            answers.push(out.clone());
        }
        assert_eq!(answers[0], answers[2], "the guarded fold left nothing");
        assert_ne!(answers[0], answers[1], "the guard drops derivations");
    }
    // The guard's own expressions, plus one row mask per leaf: 40 and 35 rows
    // are a word each, 640 and 560 are 10 and 9.
    assert!(guarded[0].0 > 0);
    assert_eq!(guarded[1].0, guarded[0].0);
    assert_eq!(guarded[1].1 - guarded[0].1, 8 * (10 + 9 - 2));
}

/// W2. FAILS IF: the guard is dropped, applied to the wrong leaf, or applied
/// after the counts.
#[test]
fn w2_relation_local_guard_is_realized_inside_its_leaf() {
    let f = fixture();
    let mut cube = cube(&f);
    let view = ab_view(&mut cube);
    let got = fold(&f, &cube, view, id::GUARD_A).expect("folds");
    let want = oracle(&f.a, &f.b, |x| x == GUARD_AX, |_| true);
    let all = oracle(&f.a, &f.b, |_| true, |_| true);
    assert!(!want.is_empty() && want != all, "the guard discriminates");
    assert_eq!(by_global(&f.t, &got), want);
}

/// W3. FAILS IF: one conjunct of a separable guard is dropped or pushed into
/// the other leaf.
#[test]
fn w3_separable_conjunction_is_split_by_leaf() {
    let f = fixture();
    let mut cube = cube(&f);
    let view = ab_view(&mut cube);
    let got = fold(&f, &cube, view, id::GUARD_AB).expect("folds");
    let want = oracle(&f.a, &f.b, |x| x == GUARD_AX, |y| y != GUARD_BY);
    let left_only = oracle(&f.a, &f.b, |x| x == GUARD_AX, |_| true);
    assert!(
        !want.is_empty() && want != left_only,
        "the right conjunct discriminates"
    );
    assert_eq!(by_global(&f.t, &got), want);
}

/// W4 (U3). FAILS IF: a kept binding survives a relation change that did
/// not advance the frame, so a count keyed by it would be reused stale.
#[test]
fn w4_kept_bindings_refuse_after_drift_without_a_frame_advance() {
    let f = fixture();
    let mut cube = cube(&f);
    let view = ab_view(&mut cube);
    let frame = f.t.seal();
    let p = plan(&f.w, &f.t, id::BAG).unwrap();
    let (old, ba, bb) = {
        let (sa, sb) = (lanes(&cube, &f.t, REL_A), lanes(&cube, &f.t, REL_B));
        let (ba, bb) = (
            bind(&f.w, &f.t, &sa, &[AX, AY]),
            bind(&f.w, &f.t, &sb, &[BX, BY]),
        );
        let old = cube
            .bag_count_view_prepared(
                &f.w.store,
                f.t.frames(),
                &p,
                &f.t,
                view,
                [(&ba, &sa), (&bb, &sb)],
            )
            .expect("folds");
        (old, ba, bb)
    };
    // A new A edge ending where B starts: the answer must change.
    cube.add_edge(&f.t, REL_A, 101, 110).unwrap();
    assert!(
        f.t.frames().check(&frame).is_ok(),
        "the frame did not advance"
    );
    let before = cube.stats().programs;
    let (sa, sb) = (lanes(&cube, &f.t, REL_A), lanes(&cube, &f.t, REL_B));
    let stale = cube.bag_count_view_prepared(
        &f.w.store,
        f.t.frames(),
        &p,
        &f.t,
        view,
        [(&ba, &sa), (&bb, &sb)],
    );
    assert!(
        matches!(
            stale,
            Err(ViewFoldRefusal::Prepared(PreparedRefusal::Leaf {
                side: 0,
                refusal: LaneRefusal::MappingChanged { .. }
            }))
        ),
        "the kept left binding is refused: {stale:?}"
    );
    assert_eq!(cube.stats().programs, before, "nothing ran");
    // The untouched right binding is still current on its own.
    assert!(bb.check_bound(&f.w.store, f.t.frames(), &sb).is_ok());
    // Rebinding gives the current answer, and it is a different one.
    let ba2 = bind(&f.w, &f.t, &sa, &[AX, AY]);
    let new = cube
        .bag_count_view_prepared(
            &f.w.store,
            f.t.frames(),
            &p,
            &f.t,
            view,
            [(&ba2, &sa), (&bb, &sb)],
        )
        .expect("rebound folds");
    let mut a2 = f.a.clone();
    a2.push((101, 110));
    assert_eq!(by_global(&f.t, &new), oracle(&a2, &f.b, |_| true, |_| true));
    assert_ne!(new, old, "the drift changed the answer");
}

/// One external R2IL run of method `id` over a leaf's kept binding.
fn external(f: &Fixture, binding: &LaneBinding, src: &CubeLanes<'_>, id: u32) -> i64 {
    let p = plan(&f.w, &f.t, id).unwrap();
    let mut lent = Vec::new();
    let mut field_lanes = [None; N_FIELDS];
    let mut rows = 0;
    for item in binding
        .borrow_all_present_bound(&f.w.store, f.t.frames(), src)
        .expect("lent")
    {
        let (field, lane, _live) = item.expect("lane");
        if let LaneRef::U32(v) = lane {
            rows = v.len();
        }
        field_lanes[usize::from(field)] = Some(lent.len() as u16);
        lent.push(lane);
    }
    let planes = Planes {
        n_rows: rows,
        masks: &[],
        lanes: &lent,
    };
    let foreign = Foreign::NONE;
    let mut dialect = FoldDialect::new(&planes, &foreign);
    let receipt = run(
        &p,
        &f.w.store,
        f.t.frames(),
        (FOCUS, READER),
        &ExecPermit {
            methods: vec![p.method().clone()],
        },
        FieldLanes {
            lanes: &field_lanes,
        },
        &mut dialect,
    )
    .expect("external run");
    receipt
        .output
        .values
        .iter()
        .find(|(fld, _)| *fld == T1)
        .map(|(_, v)| *v)
        .expect("answer")
}

/// W5 (P1 end to end). Internal fold → external R2IL runs over the SAME
/// kept leaf bindings → internal fold again. FAILS IF: the two drivers read
/// different populations, the external driver needs a copy of the lanes, or
/// the second internal fold differs from the first.
#[test]
fn w5_internal_external_internal_over_one_resident_population() {
    let f = fixture();
    let mut cube = cube(&f);
    let view = ab_view(&mut cube);
    let p = plan(&f.w, &f.t, id::BAG).unwrap();
    let (sa, sb) = (lanes(&cube, &f.t, REL_A), lanes(&cube, &f.t, REL_B));
    let (ba, bb) = (
        bind(&f.w, &f.t, &sa, &[AX, AY]),
        bind(&f.w, &f.t, &sb, &[BX, BY]),
    );
    let leaves = [(&ba, &sa), (&bb, &sb)];
    let first = cube
        .bag_count_view_prepared(&f.w.store, f.t.frames(), &p, &f.t, view, leaves)
        .expect("internal");
    let mut checked = 0;
    for (pos, &v) in first.iter().enumerate() {
        let pos = pos as u32;
        let da = external(&f, &ba, &sa, id::EXT_A + pos);
        let db = external(&f, &bb, &sb, id::EXT_B + pos);
        assert_eq!(
            v,
            da * db,
            "position {pos}: internal product = external counts"
        );
        if v != 0 {
            checked += 1;
        }
    }
    assert!(checked > 3, "the agreement is over non-zero positions");
    let second = cube
        .bag_count_view_prepared(&f.w.store, f.t.frames(), &p, &f.t, view, leaves)
        .expect("internal again");
    assert_eq!(first, second);
    assert_eq!(cube.stats().rows_materialized, 0);
}

/// W6. FAILS IF: a guard on a field that shares its column with another
/// bound field cannot read that column (it would lower against the field
/// the column was first found for, and refuse).
#[test]
fn w6_guard_on_an_aliased_field_reads_its_column() {
    let f = fixture();
    let mut cube = cube(&f);
    let view = ab_view(&mut cube);
    let (sa, sb) = (lanes(&cube, &f.t, REL_A), lanes(&cube, &f.t, REL_B));
    let ba = bind(&f.w, &f.t, &sa, &[AX, AY, AX_ALIAS]);
    let bb = bind(&f.w, &f.t, &sb, &[BX, BY]);
    assert_eq!(
        ba.addr(AX).map(|a| a.lane),
        ba.addr(AX_ALIAS).map(|a| a.lane),
        "the two fields share one column"
    );
    let p = plan(&f.w, &f.t, id::ALIAS).unwrap();
    let got = cube
        .bag_count_view_prepared(
            &f.w.store,
            f.t.frames(),
            &p,
            &f.t,
            view,
            [(&ba, &sa), (&bb, &sb)],
        )
        .expect("folds");
    let want = oracle(&f.a, &f.b, |x| x == GUARD_AX, |_| true);
    assert!(
        want != oracle(&f.a, &f.b, |_| true, |_| true),
        "the guard discriminates"
    );
    assert_eq!(by_global(&f.t, &got), want);
}

/// W7. FAILS IF: identical rows that pass a guard are counted once (a
/// dedup before the count), or a row the guard drops still counts. The
/// fixtures hold no duplicate pair of their own, so this adds one.
#[test]
fn w7_duplicate_rows_that_pass_a_guard_each_count() {
    let mut f = fixture();
    // An A edge that passes GUARD_A and ends where B starts.
    let kept =
        *f.a.iter()
            .find(|(x, y)| *x == GUARD_AX && f.b.iter().any(|(bx, _)| bx == y))
            .expect("a joinable edge passes the guard");
    let dropped = (
        ids()
            .into_iter()
            .find(|x| *x != GUARD_AX)
            .expect("another x"),
        kept.1,
    );
    f.a.push(kept);
    f.a.push(dropped);
    assert!(
        f.a.iter().filter(|e| **e == kept).count() >= 2,
        "the kept pair is held at least twice"
    );
    let mut cube = cube(&f);
    let view = ab_view(&mut cube);
    let got = fold(&f, &cube, view, id::GUARD_A).expect("folds");
    let want = oracle(&f.a, &f.b, |x| x == GUARD_AX, |_| true);
    let mut distinct = f.a.clone();
    distinct.sort_unstable();
    distinct.dedup();
    assert_ne!(
        want.get(&kept.1),
        oracle(&distinct, &f.b, |x| x == GUARD_AX, |_| true).get(&kept.1),
        "deduplicating the rows would change the answer"
    );
    assert_eq!(by_global(&f.t, &got), want);
}

// ---------------------------------------------------------------- negative

/// U1-a. FAILS IF: step 0 may count a field of the right leaf.
#[test]
fn u1a_step_naming_the_other_leaf_is_refused() {
    let f = fixture();
    let mut cube = cube(&f);
    let view = ab_view(&mut cube);
    fold(&f, &cube, view, id::BAG).expect("positive control");
    refused(
        &f,
        &mut cube,
        view,
        id::RIGHT_FIELD_FIRST,
        PreparedRefusal::Operand { step: 0 },
    );
}

/// U1-b. FAILS IF: the product's operands may come in either order (`*`
/// commutes; the contract is the order).
#[test]
fn u1b_swapped_product_operands_are_refused() {
    let f = fixture();
    let mut cube = cube(&f);
    let view = ab_view(&mut cube);
    refused(
        &f,
        &mut cube,
        view,
        id::SWAPPED,
        PreparedRefusal::Operand { step: 2 },
    );
}

/// U1-e. FAILS IF: step 0 may count the left leaf's free column.
#[test]
fn u1e_step_naming_the_non_join_column_is_refused() {
    let f = fixture();
    let mut cube = cube(&f);
    let view = ab_view(&mut cube);
    refused(
        &f,
        &mut cube,
        view,
        id::NON_JOIN,
        PreparedRefusal::Operand { step: 0 },
    );
}

/// U1-c. FAILS IF: a leaf bound over another cube on the same map table is
/// accepted for this cube's view.
#[test]
fn u1c_a_leaf_bound_over_another_cube_is_refused() {
    let f = fixture();
    let mut cube1 = cube(&f);
    let cube2 = cube(&f);
    let view = ab_view(&mut cube1);
    let p = plan(&f.w, &f.t, id::BAG).unwrap();
    let (sa2, sb1) = (lanes(&cube2, &f.t, REL_A), lanes(&cube1, &f.t, REL_B));
    let (ba2, bb1) = (
        bind(&f.w, &f.t, &sa2, &[AX, AY]),
        bind(&f.w, &f.t, &sb1, &[BX, BY]),
    );
    let before = cube1.stats().programs;
    let got = cube1.bag_count_view_prepared(
        &f.w.store,
        f.t.frames(),
        &p,
        &f.t,
        view,
        [(&ba2, &sa2), (&bb1, &sb1)],
    );
    assert!(
        matches!(
            got,
            Err(ViewFoldRefusal::Prepared(PreparedRefusal::LeafSpace {
                side: 0,
                ..
            }))
        ),
        "{got:?}"
    );
    assert_eq!(cube1.stats().programs, before);
}

/// U1-d. FAILS IF: a self-join is folded although no binding can say which
/// occurrence a field names.
#[test]
fn u1d_self_join_is_refused_by_name() {
    let f = fixture();
    let mut cube = cube(&f);
    let a1 = cube.scan(REL_A).unwrap();
    let a2 = cube.scan(REL_A).unwrap();
    let view = cube.join(a1, 1, a2, 0).unwrap();
    refused(
        &f,
        &mut cube,
        view,
        id::BAG,
        PreparedRefusal::SelfJoin { rel: REL_A },
    );
}

/// M1. FAILS IF: a step the authority lowered to another word (`+`) passes
/// as the product; there is no caller reading to override it.
#[test]
fn m1_a_step_lowered_to_another_word_is_refused() {
    let f = fixture();
    let mut cube = cube(&f);
    let view = ab_view(&mut cube);
    refused(&f, &mut cube, view, id::ADD_NOT_MUL, PreparedRefusal::Shape);
}

/// U1-f. FAILS IF: a step may overwrite a field the method reads (here a
/// field the left leaf lends).
#[test]
fn u1f_a_step_writing_a_read_field_is_refused() {
    let f = fixture();
    let mut cube = cube(&f);
    let view = ab_view(&mut cube);
    refused(
        &f,
        &mut cube,
        view,
        id::WRITES_A_READ,
        PreparedRefusal::Target { step: 1 },
    );
}

/// M2. FAILS IF: a distinct-population method is answered with bag counts.
#[test]
fn m2_a_distinct_population_is_refused() {
    let f = fixture();
    let mut cube = cube(&f);
    let view = ab_view(&mut cube);
    refused(&f, &mut cube, view, id::DISTINCT, PreparedRefusal::NotBag);
}

/// U2-a. FAILS IF: a guard atom spanning both leaves is pushed into one.
#[test]
fn u2a_cross_leaf_guard_is_refused() {
    let f = fixture();
    let mut cube = cube(&f);
    let view = ab_view(&mut cube);
    refused(
        &f,
        &mut cube,
        view,
        id::CROSS,
        PreparedRefusal::GuardCrossLeaf,
    );
}

/// U2-b. FAILS IF: a three-valued guard is folded as if two-valued (EXO-495).
#[test]
fn u2b_three_valued_guard_is_refused() {
    let f = fixture();
    let mut cube = cube(&f);
    let view = ab_view(&mut cube);
    refused(
        &f,
        &mut cube,
        view,
        id::KLEENE,
        PreparedRefusal::GuardThreeValued,
    );
}

/// W8. FAILS IF: a row guard beside a set on the same leaf's free column
/// drops either one, or a repeated row counts once.
#[test]
fn w8_a_guard_beside_a_free_column_restriction_keeps_both() {
    let mut f = fixture();
    f.a = f.a.repeat(3);
    let mut cube = cube(&f);
    let b = cube.scan(REL_B).unwrap();
    let mut answers = Vec::new();
    // The guard's own value is in the first set and not in the second.
    for keep in [[GUARD_AX, 104, 105], [101, 104, 105]] {
        let set = cube.add_set(&f.t, &keep).unwrap();
        let a = cube.scan(REL_A).unwrap();
        let a = cube.restrict(a, 0, set).unwrap();
        let view = cube.join(a, 1, b, 0).unwrap();
        for (id, ga, gb) in [
            (id::BAG, false, false),
            (id::GUARD_A, true, false),
            (id::GUARD_AB, true, true),
        ] {
            let got = fold(&f, &cube, view, id).expect("folds");
            let want = oracle(
                &f.a,
                &f.b,
                |x| keep.contains(&x) && (!ga || x == GUARD_AX),
                |y| !gb || y != GUARD_BY,
            );
            assert_eq!(by_global(&f.t, &got), want, "method {id}, {keep:?}");
            answers.push(want.values().sum::<i64>());
        }
    }
    let [all, by_a, by_ab, other, none, none_too] = answers[..] else {
        panic!("six answers");
    };
    assert!(all > by_a && by_a > by_ab && by_ab > 0, "{answers:?}");
    assert!(other > 0 && none == 0 && none_too == 0, "{answers:?}");
}

/// U2-d. FAILS IF: a guard naming a resident plane no leaf lends is folded.
#[test]
fn u2d_guard_naming_a_plane_is_refused() {
    let f = fixture();
    let mut cube = cube(&f);
    let view = ab_view(&mut cube);
    refused(&f, &mut cube, view, id::SYM, PreparedRefusal::GuardPlane);
}

/// U3-a. FAILS IF: a plan prepared under a frame the table has left is run.
#[test]
fn u3a_a_plan_under_a_stale_frame_is_refused() {
    let mut f = fixture();
    let mut cube = cube(&f);
    let view = ab_view(&mut cube);
    let p = plan(&f.w, &f.t, id::BAG).unwrap();
    let (ba, bb) = {
        let (sa, sb) = (lanes(&cube, &f.t, REL_A), lanes(&cube, &f.t, REL_B));
        (
            bind(&f.w, &f.t, &sa, &[AX, AY]),
            bind(&f.w, &f.t, &sb, &[BX, BY]),
        )
    };
    let mut all: Vec<u64> = ids().iter().map(|&i| u64::from(i)).collect();
    all.push(200);
    f.t.advance(
        2,
        2,
        vec![(TILE, Some(LocalMap::prepare(Width::W256, &all).unwrap()))],
    );
    let (sa, sb) = (lanes(&cube, &f.t, REL_A), lanes(&cube, &f.t, REL_B));
    let before = cube.stats().programs;
    let got = cube.bag_count_view_prepared(
        &f.w.store,
        f.t.frames(),
        &p,
        &f.t,
        view,
        [(&ba, &sa), (&bb, &sb)],
    );
    assert!(matches!(got, Err(ViewFoldRefusal::Frame(_))), "{got:?}");
    assert_eq!(cube.stats().programs, before);
}

/// U3-b. FAILS IF: a plan prepared before a frame advance runs once the cube
/// has rebased and the leaves were bound again. Only the plan is stale here,
/// so this isolates the plan-frame check that U3-a shares with the cube's.
#[test]
fn u3b_a_stale_plan_is_refused_after_the_cube_rebased() {
    let mut f = fixture();
    let mut cube = cube(&f);
    let view = ab_view(&mut cube);
    let stale = plan(&f.w, &f.t, id::BAG).unwrap();
    let mut all: Vec<u64> = ids().iter().map(|&i| u64::from(i)).collect();
    all.push(200);
    f.t.advance(
        2,
        2,
        vec![(TILE, Some(LocalMap::prepare(Width::W256, &all).unwrap()))],
    );
    cube.rebase(&f.t, &f.t.seal()).expect("pure extension");
    let (sa, sb) = (lanes(&cube, &f.t, REL_A), lanes(&cube, &f.t, REL_B));
    let (ba, bb) = (
        bind(&f.w, &f.t, &sa, &[AX, AY]),
        bind(&f.w, &f.t, &sb, &[BX, BY]),
    );
    let leaves = [(&ba, &sa), (&bb, &sb)];
    let before = cube.stats().programs;
    let got = cube.bag_count_view_prepared(&f.w.store, f.t.frames(), &stale, &f.t, view, leaves);
    assert!(matches!(got, Err(ViewFoldRefusal::Frame(_))), "{got:?}");
    assert_eq!(cube.stats().programs, before);
    // Positive control: the same leaves under a plan prepared now fold.
    let fresh = plan(&f.w, &f.t, id::BAG).unwrap();
    let got = cube
        .bag_count_view_prepared(&f.w.store, f.t.frames(), &fresh, &f.t, view, leaves)
        .expect("fresh plan folds");
    assert_eq!(
        by_global(&f.t, &got),
        oracle(&f.a, &f.b, |_| true, |_| true)
    );
}

/// U3-c. FAILS IF: a plan prepared through one position folds after that
/// position was rerouted to another class, while the leaves were bound
/// through a second position that still routes to the plan's class. The
/// leaves' own route checks pass; only the plan's captured route can refuse.
#[test]
fn u3c_a_plan_whose_route_moved_is_refused() {
    const SECOND: u16 = POSITION + 1;
    const OTHER: u32 = CLASS + 1;
    let mut f = fixture();
    let mut cube = cube(&f);
    let view = ab_view(&mut cube);
    let p = plan(&f.w, &f.t, id::BAG).unwrap();
    let version = f.w.store.route(SECOND, CLASS).unwrap();
    let second = RouteAt {
        position: SECOND,
        version,
    };
    let (sa, sb) = (lanes(&cube, &f.t, REL_A), lanes(&cube, &f.t, REL_B));
    let (ba, bb) = (
        bind_at(&f.w, &f.t, &sa, &[AX, AY], second).expect("leaf binds"),
        bind_at(&f.w, &f.t, &sb, &[BX, BY], second).expect("leaf binds"),
    );
    let leaves = [(&ba, &sa), (&bb, &sb)];
    // Positive control: before the reroute the plan folds over these leaves.
    let got = cube
        .bag_count_view_prepared(&f.w.store, f.t.frames(), &p, &f.t, view, leaves)
        .expect("plan folds while its route holds");
    assert_eq!(
        by_global(&f.t, &got),
        oracle(&f.a, &f.b, |_| true, |_| true)
    );
    f.w.store
        .register(
            &f.w.view,
            OTHER,
            ClassSchema {
                schema_rev: REV,
                field_count: N_FIELDS,
                extent: Extent::DR64_CUBE,
            },
            vec![],
        )
        .unwrap();
    f.w.store.route(POSITION, OTHER).unwrap();
    let before = cube.stats().programs;
    let got = cube.bag_count_view_prepared(&f.w.store, f.t.frames(), &p, &f.t, view, leaves);
    assert!(
        matches!(
            got,
            Err(ViewFoldRefusal::Method(Refusal::NotRoutedClass { .. }))
        ),
        "{got:?}"
    );
    assert_eq!(cube.stats().programs, before);
}

/// U1-g. FAILS IF: a leaf bound for another class folds under the plan's
/// method. Both leaves pass their own route and space checks; only the class
/// comparison can refuse.
#[test]
fn u1g_a_leaf_bound_for_another_class_is_refused() {
    const SECOND: u16 = POSITION + 1;
    const OTHER: u32 = CLASS + 1;
    let mut f = fixture();
    let mut cube = cube(&f);
    let view = ab_view(&mut cube);
    let p = plan(&f.w, &f.t, id::BAG).unwrap();
    f.w.store
        .register(
            &f.w.view,
            OTHER,
            ClassSchema {
                schema_rev: REV,
                field_count: N_FIELDS,
                extent: Extent::DR64_CUBE,
            },
            vec![],
        )
        .unwrap();
    let version = f.w.store.route(SECOND, OTHER).unwrap();
    let second = RouteAt {
        position: SECOND,
        version,
    };
    let sa = CubeLanes::new(
        &cube,
        &f.t,
        REL_A,
        OTHER,
        REV,
        BasisDigest::registered(&f.w.view, OTHER, REV).unwrap(),
        [AX, AY],
        READER,
    );
    let sb = lanes(&cube, &f.t, REL_B);
    let ba = bind_at(&f.w, &f.t, &sa, &[AX, AY], second).expect("leaf binds for OTHER");
    let bb = bind(&f.w, &f.t, &sb, &[BX, BY]);
    assert!(ba.check_bound(&f.w.store, f.t.frames(), &sa).is_ok());
    let before = cube.stats().programs;
    let got = cube.bag_count_view_prepared(
        &f.w.store,
        f.t.frames(),
        &p,
        &f.t,
        view,
        [(&ba, &sa), (&bb, &sb)],
    );
    assert_eq!(
        got,
        Err(ViewFoldRefusal::Prepared(PreparedRefusal::LeafClass {
            side: 0,
            class: OTHER
        }))
    );
    assert_eq!(cube.stats().programs, before);
}

/// U2-e. FAILS IF: a signed comparison on a u32 code column reaches
/// execution (the left leaf's program would run before the right one is
/// refused by mask-risc).
#[test]
fn u2e_signed_guard_on_a_code_column_is_refused_before_any_program() {
    let f = fixture();
    let mut cube = cube(&f);
    let view = ab_view(&mut cube);
    refused(
        &f,
        &mut cube,
        view,
        id::SIGNED,
        PreparedRefusal::GuardLaneKind {
            field: u16::from(AX),
        },
    );
}
