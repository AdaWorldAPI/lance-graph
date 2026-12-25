//! The optional R2IL reading of a DT64 `MethodBinding` (`binding`).
//!
//! Every answer is checked against a scalar oracle over the same lane slices.
//! Lab classids: `0x7F0B_0001` (the consumer class) and `0x7F0A_0001` (a
//! second, non-R2IL lens), as in DT64's own tests. The R2IL lens uses the
//! concept half OGAR declares for the fold reading (`0xC401`), which OGAR
//! marks provisional: it is never persisted here.

use lance_graph_contract::class_view::{ClassId, ClassView, WideFieldMask};
use lance_graph_contract::ontology::{DisplayTemplate, FieldRef};
use lance_graph_contract::set_algebra::{Cmp, Logic, SetExpr};
use lance_graph_contract::set_rules::{Population, Truth};
use lance_graph_dt64::dr::{
    Focus, Frame, FrameRefusal, FrameRevisions, FrameStore, GuardRefusal, Guards, Scope,
};
use lance_graph_dt64::{
    AlgebraRef, Arg, BasisDigest, BindStore, ClassSchema, CoordSpace, Effect, Extent, Guard,
    LaneAddr, LaneRefusal, LaneRequest, LaneSource, MethodBinding, MethodId, MethodRef,
    PresenceSource, Refusal, RouteAt, RouteVersion, SchemaRev, SigRev, ValueDemand,
};
use lance_graph_mask_risc::{execute_into, Foreign, LaneRef, Out, Planes, Scratch};
use lance_graph_r2il::binding::{
    prepare, prepare_gated, run, run_bag, run_gated, ExecPermit, ExecRefusal, FieldLanes, Gate,
    Prepared, R2ilLens, Receipt, Resolution,
};
use lance_graph_r2il::binding_native::prepare_native;
use lance_graph_r2il::{FoldDialect, FoldError, INT_S_LESS};
use ogar_loco::{FnIndex, Vocabulary};
use ogar_r2il::{R2ILVocabulary, CONCEPT_R2IL_FOLD};

const CLASS: u32 = 0x7F0B_0001;
const CLASS_VIEW: ClassId = 0x7F0B;
const OTHER_CLASS: u32 = 0x7F0C_0001;
const OTHER_VIEW: ClassId = 0x7F0C;
const THIRD_CLASS: u32 = 0x7F0D_0001;
const THIRD_VIEW: ClassId = 0x7F0D;
const LENS: u32 = (CONCEPT_R2IL_FOLD as u32) << 16;
const OTHER_LENS: u32 = 0x7F0A_0001;
const OTHER_LENS_VIEW: ClassId = 0x7F0A;
const REV: SchemaRev = SchemaRev(1);
const R2IL: R2ilLens = R2ilLens {
    lens: LENS,
    schema_rev: REV,
};

/// The class's fields: two I32 lanes, one U32 lane, then computed fields.
const FIELDS: [&str; 8] = ["a", "b", "k", "m", "s", "t", "u", "free"];
/// Field → resident lane. `free` (7) has none.
const LANES: [Option<u16>; 8] = [Some(0), Some(1), Some(2), None, None, None, None, None];

/// The lens's words, deliberately NOT at their opcode numbers: only the
/// label binds a word to an opcode.
const WORDS: [&str; 11] = [
    "SUM",
    "IntSLess",
    "IntSub",
    "IntAdd",
    "IntMult",
    "PopCount",
    "IntEqual",
    "GROUP_SUM",
    "NotAnOpcode",
    "IntAnd",
    "ALL",
];
const W_SUM: u8 = 0;
const W_LT: u8 = 1;
const W_SUB: u8 = 2;
const W_ADD: u8 = 3;
const W_MUL: u8 = 4;
const W_POP: u8 = 5;
const W_GSUM: u8 = 7;
const W_BAD: u8 = 8;
const W_AND: u8 = 9;
const W_ALL: u8 = 10;

const FOCUS: Focus = Focus { revision: 1 };
const SCOPE: Scope = Scope { id: 1 };
const NOW: (Focus, Scope) = (FOCUS, SCOPE);
const POSITION: u16 = 3;

struct Views {
    class: Vec<FieldRef>,
    lens: Vec<FieldRef>,
}

fn refs(labels: &[&str], ns: &str) -> Vec<FieldRef> {
    labels
        .iter()
        .map(|l| FieldRef::new(format!("lab:{ns}/{l}"), (*l).to_string()))
        .collect()
}

impl Views {
    fn new() -> Self {
        Self {
            class: refs(&FIELDS, "class"),
            lens: refs(&WORDS, "r2il"),
        }
    }
}

impl ClassView for Views {
    fn fields(&self, class: ClassId) -> &[FieldRef] {
        match class {
            CLASS_VIEW | OTHER_VIEW | THIRD_VIEW => &self.class,
            c if c == CONCEPT_R2IL_FOLD || c == OTHER_LENS_VIEW => &self.lens,
            _ => &[],
        }
    }
    fn template(&self, _class: ClassId) -> DisplayTemplate {
        DisplayTemplate::Card
    }
    fn dolce_category_id(&self, _class: ClassId) -> u8 {
        0
    }
}

/// The lens arities, read from OGAR by label. `NotAnOpcode` has none there,
/// so the lens declares 1 for it.
fn ogar_arities() -> Vec<u8> {
    WORDS
        .iter()
        .map(|w| {
            (0..=u8::MAX)
                .map(FnIndex)
                .find(|&f| R2ILVocabulary.name(f) == Some(*w))
                .and_then(|f| R2ILVocabulary.stack_arity(f))
                .unwrap_or(1)
        })
        .collect()
}

fn w(lens: u32, word: u8) -> AlgebraRef {
    AlgebraRef { lens, word }
}

fn step(target: u8, word: u8, args: Vec<Arg>) -> Effect {
    Effect {
        target,
        algebra: w(LENS, word),
        args,
    }
}

fn method(id: u32, reads: &[u8], effects: Vec<Effect>) -> MethodBinding {
    MethodBinding {
        id: MethodId(id),
        sig_rev: SigRev(1),
        name: format!("m{id}"),
        on: WideFieldMask::from_positions(reads),
        when: None,
        reads: WideFieldMask::from_positions(reads),
        effects,
        population: Population::Distinct,
        truth: Truth::TwoValued,
        demand: ValueDemand::Values,
    }
}

/// `a < 5` as a mask in `m`, then `SUM(b)` under it into `s`.
fn masked_sum() -> Vec<Effect> {
    vec![
        step(3, W_LT, vec![Arg::Field(0), Arg::Const(5)]),
        step(4, W_SUM, vec![Arg::Field(3), Arg::Field(1)]),
    ]
}

const ORDER_A: u32 = 1; // t = s + 1, then s = s * 2
const ORDER_B: u32 = 2; // s = s * 2, then t = s + 1
const SUM_A: u32 = 3; // the masked sum over a instead of b
const SUB_RIGHT: u32 = 4; // t = s - 7
const SUB_LEFT: u32 = 5; // t = 7 - s
const WRONG_KIND: u32 = 6; // a signed compare on the U32 lane
const WIDE_CONST: u32 = 7; // a < 2^40
const UNBOUND: u32 = 8; // free < 5
const BAD_WORD: u32 = 9;
const SINK_WORD: u32 = 10; // GROUP_SUM
const GUARDED: u32 = 11;
const THREE_VALUED: u32 = 12;
const COUNT: u32 = 13; // POP_COUNT of the mask
const SHARED_AND: u32 = 14; // m = a < 5; t = a < 10; u = m AND t; s = POP_COUNT(t)
const PRED_ONLY: u32 = 15; // m = a < 5, consumed by no fold
const GUARDED_COUNT: u32 = 16; // WHEN k == 3: m = a < 5; s = POP_COUNT(m)
const GUARDED_ALL: u32 = 17; // WHEN k == 3: m = a < 5; s = ALL(m)
const KLEENE_COUNT: u32 = 18; // WHEN k == 0 AND b < 4, three-valued: m = a < 5; s = POP_COUNT(m)
/// WHEN k == 3: m = a < LEVELS[i]; s = POP_COUNT(m). One method per level.
const BELOW: u32 = 19;
/// The distinct values of the EXO-507 lane, ascending, and one past the last.
const LEVELS: [i32; 5] = [15, 20, 30, 40, 41];

fn methods() -> Vec<MethodBinding> {
    let with = |id, extra: Vec<Effect>| {
        let mut e = masked_sum();
        e.extend(extra);
        method(id, &[0, 1], e)
    };
    let mut guarded = method(GUARDED, &[0, 1], masked_sum());
    guarded.when = Some(Guard::new(SetExpr::Sym(1), Logic::TwoValued));
    let mut three = method(THREE_VALUED, &[0, 1], masked_sum());
    three.truth = Truth::ThreeValued;
    vec![
        with(
            ORDER_A,
            vec![
                step(5, W_ADD, vec![Arg::Field(4), Arg::Const(1)]),
                step(4, W_MUL, vec![Arg::Field(4), Arg::Const(2)]),
            ],
        ),
        with(
            ORDER_B,
            vec![
                step(4, W_MUL, vec![Arg::Field(4), Arg::Const(2)]),
                step(5, W_ADD, vec![Arg::Field(4), Arg::Const(1)]),
            ],
        ),
        method(
            SUM_A,
            &[0],
            vec![
                step(3, W_LT, vec![Arg::Field(0), Arg::Const(5)]),
                step(4, W_SUM, vec![Arg::Field(3), Arg::Field(0)]),
            ],
        ),
        with(
            SUB_RIGHT,
            vec![step(5, W_SUB, vec![Arg::Field(4), Arg::Const(7)])],
        ),
        with(
            SUB_LEFT,
            vec![step(5, W_SUB, vec![Arg::Const(7), Arg::Field(4)])],
        ),
        method(
            WRONG_KIND,
            &[2],
            vec![step(3, W_LT, vec![Arg::Field(2), Arg::Const(5)])],
        ),
        method(
            WIDE_CONST,
            &[0],
            vec![step(3, W_LT, vec![Arg::Field(0), Arg::Const(1 << 40)])],
        ),
        method(
            UNBOUND,
            &[7],
            vec![step(3, W_LT, vec![Arg::Field(7), Arg::Const(5)])],
        ),
        method(BAD_WORD, &[0], vec![step(3, W_BAD, vec![Arg::Field(0)])]),
        method(
            SINK_WORD,
            &[0, 1, 2],
            vec![step(
                3,
                W_GSUM,
                vec![Arg::Field(0), Arg::Field(2), Arg::Field(1)],
            )],
        ),
        guarded,
        three,
        method(
            COUNT,
            &[0],
            vec![
                step(3, W_LT, vec![Arg::Field(0), Arg::Const(5)]),
                step(4, W_POP, vec![Arg::Field(3)]),
            ],
        ),
        method(
            SHARED_AND,
            &[0],
            vec![
                step(3, W_LT, vec![Arg::Field(0), Arg::Const(5)]),
                step(5, W_LT, vec![Arg::Field(0), Arg::Const(10)]),
                step(6, W_AND, vec![Arg::Field(3), Arg::Field(5)]),
                step(4, W_POP, vec![Arg::Field(5)]),
            ],
        ),
        method(
            PRED_ONLY,
            &[0],
            vec![step(3, W_LT, vec![Arg::Field(0), Arg::Const(5)])],
        ),
        guarded_on_k(
            GUARDED_COUNT,
            vec![
                step(3, W_LT, vec![Arg::Field(0), Arg::Const(5)]),
                step(4, W_POP, vec![Arg::Field(3)]),
            ],
        ),
        guarded_on_k(
            GUARDED_ALL,
            vec![
                step(3, W_LT, vec![Arg::Field(0), Arg::Const(5)]),
                step(4, W_ALL, vec![Arg::Field(3)]),
            ],
        ),
        kleene_count(),
    ]
    .into_iter()
    .chain(LEVELS.iter().enumerate().map(|(i, &level)| {
        guarded_on_k(
            BELOW + i as u32,
            vec![
                step(3, W_LT, vec![Arg::Field(0), Arg::Const(i64::from(level))]),
                step(4, W_POP, vec![Arg::Field(3)]),
            ],
        )
    }))
    .collect()
}

/// `k == 0 AND b < 4`, three-valued over `k` (field 2) and `b` (field 1).
fn kleene_guard() -> SetExpr {
    SetExpr::And(vec![SetExpr::eq_u32(2, 0), SetExpr::i32(1, Cmp::Lt, 4)])
}

fn kleene_count() -> MethodBinding {
    let mut m = method(
        KLEENE_COUNT,
        &[0, 1, 2],
        vec![
            step(3, W_LT, vec![Arg::Field(0), Arg::Const(5)]),
            step(4, W_POP, vec![Arg::Field(3)]),
        ],
    );
    m.when = Some(Guard::new(kleene_guard(), Logic::Kleene));
    m
}

/// A method guarded by `k == 3` (field 2).
fn guarded_on_k(id: u32, effects: Vec<Effect>) -> MethodBinding {
    let mut m = method(id, &[0, 1, 2], effects);
    m.when = Some(Guard::new(SetExpr::eq_u32(2, 3), Logic::TwoValued));
    m
}

fn schema() -> ClassSchema {
    ClassSchema {
        schema_rev: REV,
        field_count: FIELDS.len(),
        extent: Extent::DR64_CUBE,
    }
}

/// The store: the R2IL lens, a second lens, the class and a second class.
fn store(arities: Vec<u8>) -> (BindStore, RouteVersion) {
    let mut s = BindStore::new();
    s.declare_algebra(LENS, REV, Extent::DR64_CUBE, arities.clone())
        .unwrap();
    s.declare_algebra(OTHER_LENS, REV, Extent::DR64_CUBE, arities)
        .unwrap();
    let views = Views::new();
    s.register(&views, CLASS, schema(), methods()).unwrap();
    s.register(&views, OTHER_CLASS, schema(), vec![]).unwrap();
    let v = s.route(POSITION, CLASS).unwrap();
    (s, v)
}

const REVS: FrameRevisions = FrameRevisions {
    source: 1,
    relation_map: 1,
    coordinates: 1,
};

fn guards(frames: &FrameStore) -> Guards {
    Guards {
        frame: frames.seal(),
        focus: FOCUS,
        scope: SCOPE,
    }
}

/// The store's own reference to method `id` of [`CLASS`].
fn mref(s: &BindStore, id: u32) -> MethodRef {
    s.method_ref(CLASS, MethodId(id)).unwrap()
}

/// Lanes of `n` rows: `a = i % 37 - 10`, `b = (7i) % 23`, `k = i % 5`.
struct Data {
    a: Vec<i32>,
    b: Vec<i32>,
    k: Vec<u32>,
}

impl Data {
    fn new(n: usize) -> Self {
        Self {
            a: (0..n).map(|i| (i % 37) as i32 - 10).collect(),
            b: (0..n).map(|i| ((7 * i) % 23) as i32).collect(),
            k: (0..n).map(|i| (i % 5) as u32).collect(),
        }
    }
    /// The scalar oracle: `SUM(over)` where `a < t`.
    fn masked_sum(&self, over: &[i32], t: i32) -> i64 {
        self.a
            .iter()
            .zip(over)
            .filter(|(a, _)| **a < t)
            .map(|(_, v)| i64::from(*v))
            .sum()
    }
    fn count_below(&self, t: i32) -> i64 {
        self.a.iter().filter(|a| **a < t).count() as i64
    }
}

struct Fixture {
    views: Views,
    store: BindStore,
    version: RouteVersion,
    frames: FrameStore,
}

impl Fixture {
    fn new() -> Self {
        let (store, version) = store(ogar_arities());
        Self {
            views: Views::new(),
            store,
            version,
            frames: FrameStore::new(REVS),
        }
    }
    fn prepare(&self, id: u32) -> Result<Prepared, ExecRefusal> {
        let r = mref(&self.store, id);
        let g = guards(&self.frames);
        prepare(
            &self.store,
            &self.views,
            R2IL,
            &Resolution {
                method: &r,
                schema_rev: REV,
                route: (self.version, POSITION),
                guards: &g,
            },
            &self.frames,
            NOW,
        )
    }
}

fn permit(s: &BindStore, ids: &[u32]) -> ExecPermit {
    ExecPermit {
        methods: ids.iter().map(|&i| mref(s, i)).collect(),
    }
}

fn exec(
    f: &Fixture,
    plan: &Prepared,
    data: &Data,
    permit: &ExecPermit,
    now: (Focus, Scope),
) -> Result<Receipt, ExecRefusal> {
    let lanes = [
        LaneRef::I32(&data.a),
        LaneRef::I32(&data.b),
        LaneRef::U32(&data.k),
    ];
    let planes = Planes {
        n_rows: data.a.len(),
        masks: &[],
        lanes: &lanes,
    };
    let foreign = Foreign::NONE;
    let mut d = FoldDialect::new(&planes, &foreign);
    run(
        plan,
        &f.store,
        &f.frames,
        now,
        permit,
        FieldLanes { lanes: &LANES },
        &mut d,
    )
}

fn values(r: &Receipt) -> Vec<(u8, i64)> {
    r.output.values.clone()
}

const N: usize = 1_000;

#[test]
fn the_binding_determines_what_executes() {
    let f = Fixture::new();
    let data = Data::new(N);
    let plan = f.prepare(ORDER_A).unwrap();
    let r = exec(&f, &plan, &data, &permit(&f.store, &[ORDER_A]), NOW).unwrap();
    let s = data.masked_sum(&data.b, 5);
    assert!(s > 0, "the fixture must select rows");
    assert_eq!(values(&r), vec![(4, 2 * s), (5, s + 1)]);
    assert_eq!(r.output.intermediates, vec![3], "the mask is not an answer");
    assert_eq!(r.plan_id, plan.plan_id());
    assert_eq!(r.method, mref(&f.store, ORDER_A));
    assert_eq!(r.frame, REVS);
}

#[test]
fn changing_the_recipe_changes_the_answer() {
    let f = Fixture::new();
    let data = Data::new(N);
    let over_b = data.masked_sum(&data.b, 5);
    let over_a = data.masked_sum(&data.a, 5);
    assert_ne!(over_a, over_b, "the fixture must tell the recipes apart");
    let a = exec(
        &f,
        &f.prepare(SUM_A).unwrap(),
        &data,
        &permit(&f.store, &[SUM_A]),
        NOW,
    )
    .unwrap();
    assert_eq!(values(&a), vec![(4, over_a)]);
    let count = exec(
        &f,
        &f.prepare(COUNT).unwrap(),
        &data,
        &permit(&f.store, &[COUNT]),
        NOW,
    )
    .unwrap();
    assert_eq!(values(&count), vec![(4, data.count_below(5))]);
    assert_ne!(
        f.prepare(SUM_A).unwrap().plan_id(),
        f.prepare(ORDER_A).unwrap().plan_id()
    );
}

#[test]
fn reordering_effects_changes_the_answer_as_the_oracle_predicts() {
    let f = Fixture::new();
    let data = Data::new(N);
    let s = data.masked_sum(&data.b, 5);
    let a = exec(
        &f,
        &f.prepare(ORDER_A).unwrap(),
        &data,
        &permit(&f.store, &[ORDER_A]),
        NOW,
    )
    .unwrap();
    let b = exec(
        &f,
        &f.prepare(ORDER_B).unwrap(),
        &data,
        &permit(&f.store, &[ORDER_B]),
        NOW,
    )
    .unwrap();
    assert_eq!(values(&a), vec![(4, 2 * s), (5, s + 1)]);
    assert_eq!(values(&b), vec![(4, 2 * s), (5, 2 * s + 1)]);
    let right = exec(
        &f,
        &f.prepare(SUB_RIGHT).unwrap(),
        &data,
        &permit(&f.store, &[SUB_RIGHT]),
        NOW,
    )
    .unwrap();
    let left = exec(
        &f,
        &f.prepare(SUB_LEFT).unwrap(),
        &data,
        &permit(&f.store, &[SUB_LEFT]),
        NOW,
    )
    .unwrap();
    assert_eq!(values(&right), vec![(4, s), (5, s - 7)]);
    assert_eq!(values(&left), vec![(4, s), (5, 7 - s)]);
}

#[test]
fn a_word_binds_by_its_label_not_its_number() {
    // `SUM` sits at lens position 0, far from its opcode number; the plan
    // still binds the opcode OGAR names `SUM`.
    let f = Fixture::new();
    let plan = f.prepare(ORDER_A).unwrap();
    assert_eq!(plan.steps()[0].opcode, INT_S_LESS);
    assert_eq!(R2ILVocabulary.name(plan.steps()[1].opcode), Some("SUM"));
    assert_ne!(plan.steps()[1].opcode.0, W_SUM);
}

#[test]
fn a_prepared_plan_runs_without_the_class_view() {
    let f = Fixture::new();
    let plan = f.prepare(ORDER_A).unwrap();
    // `run` takes no ClassView: the views could be dropped here.
    let data = Data::new(N);
    assert!(exec(&f, &plan, &data, &permit(&f.store, &[ORDER_A]), NOW).is_ok());
}

#[test]
fn execution_needs_a_permit_beyond_admission() {
    let f = Fixture::new();
    let data = Data::new(N);
    let plan = f.prepare(ORDER_A).unwrap();
    assert!(f.store.admit(&mref(&f.store, ORDER_A)).is_ok());
    assert_eq!(
        exec(&f, &plan, &data, &ExecPermit::default(), NOW),
        Err(ExecRefusal::NotPermitted)
    );
    assert_eq!(
        exec(&f, &plan, &data, &permit(&f.store, &[ORDER_B]), NOW),
        Err(ExecRefusal::NotPermitted)
    );
}

#[test]
fn a_moved_frame_focus_or_scope_is_never_reused() {
    let mut f = Fixture::new();
    let data = Data::new(N);
    let plan = f.prepare(ORDER_A).unwrap();
    let p = permit(&f.store, &[ORDER_A]);
    assert_eq!(
        exec(&f, &plan, &data, &p, (Focus { revision: 2 }, SCOPE)),
        Err(ExecRefusal::Guards(GuardRefusal::FocusChanged))
    );
    assert_eq!(
        exec(&f, &plan, &data, &p, (FOCUS, Scope { id: 2 })),
        Err(ExecRefusal::Guards(GuardRefusal::ScopeChanged))
    );
    f.frames.advance(FrameRevisions {
        coordinates: 2,
        ..REVS
    });
    assert_eq!(
        exec(&f, &plan, &data, &p, NOW),
        Err(ExecRefusal::Guards(GuardRefusal::Frame(
            FrameRefusal::CoordinatesChanged
        )))
    );
}

#[test]
fn a_changed_route_is_never_reused() {
    let mut f = Fixture::new();
    let data = Data::new(N);
    let plan = f.prepare(ORDER_A).unwrap();
    f.store.route(POSITION, OTHER_CLASS).unwrap();
    assert_eq!(
        exec(&f, &plan, &data, &permit(&f.store, &[ORDER_A]), NOW),
        Err(ExecRefusal::RouteChanged {
            position: POSITION,
            captured: Some(CLASS),
            now: Some(OTHER_CLASS),
            class: CLASS,
        })
    );
}

#[test]
fn a_wrong_signature_or_dropped_guard_refuses() {
    let f = Fixture::new();
    let g = guards(&f.frames);
    let res = |r: &MethodRef| {
        prepare(
            &f.store,
            &f.views,
            R2IL,
            &Resolution {
                method: r,
                schema_rev: REV,
                route: (f.version, POSITION),
                guards: &g,
            },
            &f.frames,
            NOW,
        )
        .map(|_| ())
    };
    let mut wrong_sig = mref(&f.store, ORDER_A);
    wrong_sig.sig_rev = SigRev(9);
    assert!(matches!(
        res(&wrong_sig),
        Err(ExecRefusal::Binding(
            Refusal::SignatureRevisionMismatch { .. }
        ))
    ));
    assert!(matches!(
        res(&MethodRef {
            guard: None,
            ..mref(&f.store, GUARDED)
        }),
        Err(ExecRefusal::Binding(Refusal::GuardDropped { .. }))
    ));
}

#[test]
fn what_the_reading_cannot_honour_is_refused_at_prepare() {
    let f = Fixture::new();
    // The guard is kept (the reference witnesses it), so admit passes, and
    // the reading still refuses: it does not evaluate WHEN.
    let guarded = mref(&f.store, methods()[10].id.0);
    assert_eq!(guarded.method, MethodId(GUARDED));
    let g = guards(&f.frames);
    let res = Resolution {
        method: &guarded,
        schema_rev: REV,
        route: (f.version, POSITION),
        guards: &g,
    };
    assert!(f.store.admit(&guarded).is_ok());
    assert_eq!(
        prepare(&f.store, &f.views, R2IL, &res, &f.frames, NOW).map(|_| ()),
        Err(ExecRefusal::GuardNotExecutable)
    );
    assert_eq!(
        f.prepare(THREE_VALUED).map(|_| ()),
        Err(ExecRefusal::ThreeValuedNotExecutable)
    );
    assert!(matches!(
        f.prepare(BAD_WORD),
        Err(ExecRefusal::UnknownWord { effect: 0, .. })
    ));
    assert!(matches!(
        f.prepare(SINK_WORD),
        Err(ExecRefusal::NotExecutable { effect: 0, .. })
    ));
}

#[test]
fn a_word_under_another_lens_or_reading_refuses() {
    let views = Views::new();
    let (mut store, _) = store(ogar_arities());
    let other = method(
        1,
        &[0],
        vec![Effect {
            target: 3,
            algebra: w(OTHER_LENS, W_LT),
            args: vec![Arg::Field(0), Arg::Const(5)],
        }],
    );
    let class = THIRD_CLASS;
    store
        .register(&views, class, schema(), vec![other.clone()])
        .unwrap();
    let v = store.route(9, class).unwrap();
    let frames = FrameStore::new(REVS);
    let g = guards(&frames);
    let r = store.method_ref(class, other.id).unwrap();
    let res = Resolution {
        method: &r,
        schema_rev: REV,
        route: (v, 9),
        guards: &g,
    };
    assert_eq!(
        prepare(&store, &views, R2IL, &res, &frames, NOW).map(|_| ()),
        Err(ExecRefusal::WrongLens {
            effect: 0,
            lens: OTHER_LENS
        })
    );
    let not_r2il = R2ilLens {
        lens: OTHER_LENS,
        schema_rev: REV,
    };
    assert_eq!(
        prepare(&store, &views, not_r2il, &res, &frames, NOW).map(|_| ()),
        Err(ExecRefusal::NotR2ilReading { lens: OTHER_LENS })
    );
}

#[test]
fn an_arity_the_lens_declares_against_ogar_refuses() {
    // The lens claims SUM takes one operand; OGAR says two.
    let mut arities = ogar_arities();
    arities[usize::from(W_SUM)] = 1;
    let views = Views::new();
    let mut store = BindStore::new();
    store
        .declare_algebra(LENS, REV, Extent::DR64_CUBE, arities)
        .unwrap();
    let m = method(1, &[1], vec![step(4, W_SUM, vec![Arg::Field(1)])]);
    store
        .register(&views, CLASS, schema(), vec![m.clone()])
        .unwrap();
    let v = store.route(POSITION, CLASS).unwrap();
    let frames = FrameStore::new(REVS);
    let g = guards(&frames);
    let r = store.method_ref(CLASS, m.id).unwrap();
    let res = Resolution {
        method: &r,
        schema_rev: REV,
        route: (v, POSITION),
        guards: &g,
    };
    assert_eq!(
        prepare(&store, &views, R2IL, &res, &frames, NOW).map(|_| ()),
        Err(ExecRefusal::Arity {
            effect: 0,
            ogar: Some(2),
            declared: Some(1),
            args: 1
        })
    );
}

#[test]
fn operands_that_do_not_translate_faithfully_refuse_at_run() {
    let f = Fixture::new();
    let data = Data::new(N);
    let go = |id| {
        exec(
            &f,
            &f.prepare(id).unwrap(),
            &data,
            &permit(&f.store, &[id]),
            NOW,
        )
    };
    assert!(matches!(
        go(WRONG_KIND),
        Err(ExecRefusal::Fold {
            effect: 0,
            error: FoldError::WrongOperandKind(_)
        })
    ));
    assert_eq!(
        go(WIDE_CONST),
        Err(ExecRefusal::ConstOutOfRange {
            effect: 0,
            value: 1 << 40
        })
    );
    assert_eq!(
        go(UNBOUND),
        Err(ExecRefusal::FieldUnbound {
            effect: 0,
            field: 7
        })
    );
}

#[test]
fn work_per_run_does_not_grow_with_rows() {
    let f = Fixture::new();
    let plan = f.prepare(ORDER_A).unwrap();
    let p = permit(&f.store, &[ORDER_A]);
    let small = exec(&f, &plan, &Data::new(200), &p, NOW).unwrap();
    let large = exec(&f, &plan, &Data::new(200_000), &p, NOW).unwrap();
    // One mask-risc program per fold step (SUM), whatever the row count.
    assert_eq!(small.programs_run, 1);
    assert_eq!(large.programs_run, 1);
    assert_eq!(small.steps_executed, large.steps_executed);
    let s = Data::new(200_000);
    assert_eq!(
        values(&large),
        vec![
            (4, 2 * s.masked_sum(&s.b, 5)),
            (5, s.masked_sum(&s.b, 5) + 1)
        ]
    );
}

#[test]
fn an_and_operand_read_again_keeps_its_own_mask() {
    // `t` is the right operand of `u = m AND t` and is read again by
    // `POP_COUNT(t)`. Gating `t`'s predicate under `m` in place would make the
    // count `count_below(5)` instead of `count_below(10)`.
    let f = Fixture::new();
    let data = Data::new(64);
    assert_ne!(
        data.count_below(5),
        data.count_below(10),
        "the fixture separates the two"
    );
    let plan = f.prepare(SHARED_AND).unwrap();
    let r = exec(&f, &plan, &data, &permit(&f.store, &[SHARED_AND]), NOW).unwrap();
    assert_eq!(values(&r), vec![(4, data.count_below(10))]);
}

#[test]
fn a_run_leaves_no_pending_predicates_in_the_dialect() {
    // A plan whose predicates no fold consumes must not leave their ops in the
    // caller's dialect: after more such runs than there are scratch slots, a
    // folding plan on the same dialect still runs and counts only its own mask.
    let f = Fixture::new();
    let data = Data::new(64);
    let pred_only = f.prepare(PRED_ONLY).unwrap();
    let count = f.prepare(COUNT).unwrap();
    let ok = permit(&f.store, &[PRED_ONLY, COUNT]);
    let lanes = [
        LaneRef::I32(&data.a),
        LaneRef::I32(&data.b),
        LaneRef::U32(&data.k),
    ];
    let planes = Planes {
        n_rows: data.a.len(),
        masks: &[],
        lanes: &lanes,
    };
    let foreign = Foreign::NONE;
    let mut d = FoldDialect::new(&planes, &foreign);
    let fl = FieldLanes { lanes: &LANES };
    for _ in 0..=lance_graph_r2il::MAX_SLOTS {
        let r = run(&pred_only, &f.store, &f.frames, NOW, &ok, fl, &mut d).unwrap();
        assert_eq!(r.programs_run, 0);
    }
    let r = run(&count, &f.store, &f.frames, NOW, &ok, fl, &mut d).unwrap();
    assert_eq!(values(&r), vec![(4, data.count_below(5))]);
    assert_eq!(
        d.last_program().unwrap().ops.len(),
        1,
        "only COUNT's own predicate"
    );
}

// ── L5c: a plan belongs to the store that issued its method reference ──────

#[test]
fn a_plan_prepared_or_run_against_another_store_is_refused() {
    let mut f = Fixture::new();
    let data = Data::new(N);
    let plan = f.prepare(ORDER_A).unwrap();
    let p = permit(&f.store, &[ORDER_A]);
    assert!(exec(&f, &plan, &data, &p, NOW).is_ok(), "own store runs");
    // A clone has the same bindings and routes, and another identity (D2).
    let clone = f.store.clone();
    let original = std::mem::replace(&mut f.store, clone);
    let foreign = ExecRefusal::Binding(Refusal::ForeignStore { class: CLASS });
    assert_eq!(exec(&f, &plan, &data, &p, NOW), Err(foreign.clone()));
    // Preparing the original's reference against the clone is refused too.
    let r = original.method_ref(CLASS, MethodId(ORDER_A)).unwrap();
    let g = guards(&f.frames);
    let res = Resolution {
        method: &r,
        schema_rev: REV,
        route: (f.version, POSITION),
        guards: &g,
    };
    assert_eq!(
        prepare(&f.store, &f.views, R2IL, &res, &f.frames, NOW).map(|_| ()),
        Err(foreign)
    );
}

// --- D-VAS-D2: a guarded binding, run under a gate ------------------------------

fn gate_bits(n: usize, keep: impl Fn(usize) -> bool) -> Vec<u64> {
    let mut bits = vec![0u64; n.div_ceil(64)];
    for r in (0..n).filter(|&r| keep(r)) {
        bits[r / 64] |= 1 << (r % 64);
    }
    bits
}

impl Fixture {
    fn prepare_gated(&self, id: u32) -> Result<Prepared, ExecRefusal> {
        let r = mref(&self.store, id);
        let g = guards(&self.frames);
        prepare_gated(
            &self.store,
            &self.views,
            R2IL,
            &Resolution {
                method: &r,
                schema_rev: REV,
                route: (self.version, POSITION),
                guards: &g,
            },
            &self.frames,
            NOW,
        )
    }
    /// The gate a caller would hand over for method `id`: plane 0, for the
    /// guard the method reference witnesses.
    fn gate(&self, id: u32) -> Gate {
        Gate {
            plane: 0,
            guard: mref(&self.store, id).guard.expect("the method is guarded"),
        }
    }
}

fn exec_gated(
    f: &Fixture,
    plan: &Prepared,
    data: &Data,
    permit: &ExecPermit,
    bits: &[u64],
    gate: &Gate,
) -> Result<Receipt, ExecRefusal> {
    let lanes = [
        LaneRef::I32(&data.a),
        LaneRef::I32(&data.b),
        LaneRef::U32(&data.k),
    ];
    let masks = [bits];
    let planes = Planes {
        n_rows: data.a.len(),
        masks: &masks,
        lanes: &lanes,
    };
    let foreign = Foreign::NONE;
    let mut d = FoldDialect::new(&planes, &foreign);
    run_gated(
        plan,
        &f.store,
        &f.frames,
        NOW,
        permit,
        FieldLanes { lanes: &LANES },
        &mut d,
        gate,
    )
}

/// FAILS IF: a fold of a guarded method counts or sums a row the gate does
/// not keep, or drops one it keeps.
#[test]
fn a_gated_plan_folds_only_the_rows_the_gate_keeps() {
    let f = Fixture::new();
    let data = Data::new(N);
    let k3 = |r: usize| data.k[r] == 3;
    let bits = gate_bits(N, k3);
    let p = permit(&f.store, &[GUARDED_COUNT, GUARDED]);

    // POP_COUNT under the gate.
    let want = (0..N).filter(|&r| k3(r) && data.a[r] < 5).count() as i64;
    let ungated = data.count_below(5);
    assert!(want > 0 && want < ungated, "{want} of {ungated}");
    let plan = f.prepare_gated(GUARDED_COUNT).unwrap();
    let r = exec_gated(&f, &plan, &data, &p, &bits, &f.gate(GUARDED_COUNT)).unwrap();
    assert_eq!(values(&r), vec![(4, want)]);
    assert_eq!(r.output.intermediates, vec![3]);

    // SUM under the gate (the pre-existing guarded method; its guard is a
    // `Sym`, which this seam never evaluates: the gate is the caller's).
    let want_sum: i64 = (0..N)
        .filter(|&r| k3(r) && data.a[r] < 5)
        .map(|r| i64::from(data.b[r]))
        .sum();
    assert_ne!(want_sum, data.masked_sum(&data.b, 5));
    let plan = f.prepare_gated(GUARDED).unwrap();
    let r = exec_gated(&f, &plan, &data, &p, &bits, &f.gate(GUARDED)).unwrap();
    assert_eq!(values(&r), vec![(4, want_sum)]);

    // A gate that keeps every row gives the ungated answer; one that keeps
    // none gives the empty fold.
    let plan = f.prepare_gated(GUARDED_COUNT).unwrap();
    let all = gate_bits(N, |_| true);
    let none = gate_bits(N, |_| false);
    let gate = f.gate(GUARDED_COUNT);
    assert_eq!(
        values(&exec_gated(&f, &plan, &data, &p, &all, &gate).unwrap()),
        vec![(4, ungated)]
    );
    assert_eq!(
        values(&exec_gated(&f, &plan, &data, &p, &none, &gate).unwrap()),
        vec![(4, 0)]
    );
    // The plan of a gated method is not the plan of the same steps ungated.
    assert_ne!(plan.plan_id(), f.prepare(COUNT).unwrap().plan_id());
}

fn exec_bag(
    f: &Fixture,
    id: u32,
    data: &Data,
    bits: &[u64],
    positions: &[u32],
) -> Result<Receipt, ExecRefusal> {
    let lanes = [
        LaneRef::I32(&data.a),
        LaneRef::I32(&data.b),
        LaneRef::U32(&data.k),
    ];
    let masks = [bits];
    let planes = Planes {
        n_rows: data.a.len(),
        masks: &masks,
        lanes: &lanes,
    };
    let mut sink = vec![0u64; data.a.len().div_ceil(64)];
    let mut d = FoldDialect::with_keep(&planes, &Foreign::NONE, &mut sink);
    run_bag(
        &f.prepare_gated(id).unwrap(),
        &f.store,
        &f.frames,
        NOW,
        &permit(&f.store, &[id]),
        FieldLanes { lanes: &LANES },
        &mut d,
        &f.gate(id),
        positions,
    )
}

/// A selection is a bag of occurrences, not a presence mask: a kept row
/// listed twice counts twice.
///
/// FAILS IF: `run_bag` counts every row the mask keeps, counts each listed
/// row once, counts a listed row the gate or the effect mask drops, or answers
/// a fold that has no stated meaning over a bag.
#[test]
fn a_bag_plan_counts_every_listed_occurrence() {
    let f = Fixture::new();
    let data = Data::new(N);
    let k3 = |r: usize| data.k[r] == 3;
    let bits = gate_bits(N, k3);
    let kept: Vec<u32> = (0..N)
        .filter(|&r| k3(r) && data.a[r] < 5)
        .map(|r| r as u32)
        .collect();
    let gated_out = (0..N).find(|&r| !k3(r) && data.a[r] < 5).unwrap() as u32;
    let masked_out = (0..N).find(|&r| k3(r) && data.a[r] >= 5).unwrap() as u32;
    let (p, q) = (kept[0], kept[1]);
    let count =
        |positions: &[u32]| values(&exec_bag(&f, GUARDED_COUNT, &data, &bits, positions).unwrap());
    assert_eq!(count(&[p, p, q, gated_out, masked_out]), vec![(4, 3)]);
    assert_eq!(count(&[q, masked_out, p, gated_out, p]), vec![(4, 3)]);
    assert_eq!(count(&[p, q]), vec![(4, 2)]);
    assert_eq!(count(&[]), vec![(4, 0)]);
    assert!(kept.len() > 3, "the mask alone would answer {}", kept.len());

    assert!(matches!(
        exec_bag(&f, GUARDED, &data, &bits, &[p, p]),
        Err(ExecRefusal::BagFold { .. })
    ));
    assert!(matches!(
        exec_bag(&f, GUARDED_COUNT, &data, &bits, &[N as u32]),
        Err(ExecRefusal::Fold { .. })
    ));
}

/// EXO-507: a registered bag method answers `SUM` over a bag with the words
/// it has. With `count(t)` the listed occurrences below `t`,
/// `SUM = Σ_i LEVELS[i] · (count(LEVELS[i + 1]) - count(LEVELS[i]))`. The sum
/// is the caller's reading of admitted counts; `run_bag` still refuses a
/// `SUM` step, and needs none. The cost is one count per distinct value.
///
/// FAILS IF: a repeated position is summed once (65), or the counts do not
/// determine the sum.
#[test]
fn a_bag_sum_is_a_reading_of_admitted_counts() {
    let f = Fixture::new();
    let data = Data {
        a: vec![15, 30, 20, 40],
        b: vec![0; 4],
        k: vec![3; 4],
    };
    let bits = gate_bits(4, |_| true);
    let sum = |positions: &[u32]| -> i64 {
        let below: Vec<i64> = (0..LEVELS.len() as u32)
            .map(|i| values(&exec_bag(&f, BELOW + i, &data, &bits, positions).unwrap())[0].1)
            .collect();
        below
            .windows(2)
            .zip(LEVELS)
            .map(|(c, v)| i64::from(v) * (c[1] - c[0]))
            .sum()
    };
    assert_eq!(sum(&[2, 0, 2, 1]), 85);
    assert_eq!(sum(&[0, 1, 2]), 65, "the support is another question");
    assert_eq!(sum(&[3, 3, 3]), 120);
    assert_eq!(sum(&[]), 0);
}

/// FAILS IF: a guarded plan runs without a gate, an unguarded one with a
/// gate, a gate evaluated for another guard is accepted, or a fold whose
/// meaning the gate would change is prepared.
#[test]
fn a_gate_is_required_and_must_be_the_plans_own() {
    let f = Fixture::new();
    let data = Data::new(N);
    let bits = gate_bits(N, |r| data.k[r] == 3);
    let p = permit(&f.store, &[GUARDED_COUNT, GUARDED, COUNT]);

    // The ungated entry points still refuse a guarded binding.
    assert_eq!(
        f.prepare(GUARDED_COUNT).map(|_| ()),
        Err(ExecRefusal::GuardNotExecutable)
    );
    let gated = f.prepare_gated(GUARDED_COUNT).unwrap();
    assert_eq!(
        exec(&f, &gated, &data, &p, NOW).map(|_| ()),
        Err(ExecRefusal::GateRequired)
    );
    {
        let lanes = [
            LaneRef::I32(&data.a),
            LaneRef::I32(&data.b),
            LaneRef::U32(&data.k),
        ];
        let masks = [&bits[..]];
        let planes = Planes {
            n_rows: N,
            masks: &masks,
            lanes: &lanes,
        };
        assert!(matches!(
            prepare_native(
                &gated,
                &f.store,
                &f.frames,
                NOW,
                FieldLanes { lanes: &LANES },
                &planes
            ),
            Err(ExecRefusal::GuardNotExecutable)
        ));
    }

    // An unguarded binding has no gate.
    assert_eq!(
        f.prepare_gated(COUNT).map(|_| ()),
        Err(ExecRefusal::NotGuarded)
    );
    let plain = f.prepare(COUNT).unwrap();
    assert_eq!(
        exec_gated(&f, &plain, &data, &p, &bits, &f.gate(GUARDED_COUNT)).map(|_| ()),
        Err(ExecRefusal::NotGuarded)
    );

    // A gate evaluated for another method's guard.
    assert_eq!(
        exec_gated(&f, &gated, &data, &p, &bits, &f.gate(GUARDED)).map(|_| ()),
        Err(ExecRefusal::GateMismatch)
    );
    // A gate plane the planes do not hold.
    let absent = Gate {
        plane: 1,
        ..f.gate(GUARDED_COUNT)
    };
    assert!(matches!(
        exec_gated(&f, &gated, &data, &p, &bits, &absent),
        Err(ExecRefusal::Fold { .. })
    ));
    // `ALL` under a gate would ask whether every row of the table holds.
    assert!(matches!(
        f.prepare_gated(GUARDED_ALL),
        Err(ExecRefusal::NotExecutable { effect: 1, .. })
    ));
    // Not permitted is still not permitted.
    assert_eq!(
        exec_gated(
            &f,
            &gated,
            &data,
            &permit(&f.store, &[COUNT]),
            &bits,
            &f.gate(GUARDED_COUNT)
        )
        .map(|_| ()),
        Err(ExecRefusal::NotPermitted)
    );
    // Silence twin: the right gate runs.
    assert!(exec_gated(&f, &gated, &data, &p, &bits, &f.gate(GUARDED_COUNT)).is_ok());
}

// --- EXO-326: a three-valued guard, evaluated over presence planes --------------

/// The stored lanes of [`CLASS`] with a presence plane per lane, lent under
/// the fixture's own frames.
struct Present<'a> {
    frames: &'a FrameStore,
    /// The witness of the basis [`CLASS`] is registered with, taken from the
    /// fixture's own views.
    basis: BasisDigest,
    data: &'a Data,
    present: [Option<&'a [u64]>; 3],
}

const ROWS: CoordSpace = CoordSpace {
    population: 1,
    coordinates: 1,
};

impl LaneSource for Present<'_> {
    type Lane<'s>
        = LaneRef<'s>
    where
        Self: 's;

    fn lane_of(&self, class: u32, rev: SchemaRev, field: u8, frame: &Frame) -> Option<LaneAddr> {
        self.frames.check(frame).ok()?;
        // Fields `a`, `b`, `k` sit at positions 0, 1, 2 of the class (EXO-469):
        // the position is the field, no label is read.
        let lane = match field {
            0..=2 => u16::from(field),
            _ => return None,
        };
        (class == CLASS && rev == REV).then_some(LaneAddr {
            space: ROWS,
            lane,
            scope: SCOPE,
        })
    }

    fn basis(&self, class: u32, rev: SchemaRev) -> Option<BasisDigest> {
        (class == CLASS && rev == REV).then_some(self.basis)
    }

    fn borrow(&self, addr: &LaneAddr) -> Option<LaneRef<'_>> {
        match addr.lane {
            0 => Some(LaneRef::I32(&self.data.a)),
            1 => Some(LaneRef::I32(&self.data.b)),
            2 => Some(LaneRef::U32(&self.data.k)),
            _ => None,
        }
    }

    fn frames(&self) -> &FrameStore {
        self.frames
    }
}

impl PresenceSource for Present<'_> {
    fn borrow_presence(&self, addr: &LaneAddr) -> Option<&[u64]> {
        *self.present.get(usize::from(addr.lane))?
    }
}

/// The rows where the guard of method `id` is TRUE. The caller names the
/// method and the route and nothing else: the guard and its logic are the
/// ones the class was bound with, the fields it reads are requested as a
/// field mask, and their lanes and presence planes are lent by the binding.
fn kleene_true_rows(f: &Fixture, source: &Present<'_>, id: u32) -> Result<Vec<u64>, LaneRefusal> {
    use lance_graph_quack::set::{lower_set, SetLowered};
    use lance_graph_quack::{lower, Agg, Mask, Query};

    let bound = f.store.admit(&mref(&f.store, id)).unwrap();
    let guard = bound.when.as_ref().expect("the method is guarded");
    assert_eq!(guard.logic, Logic::Kleene);
    let SetLowered::Filter(set) = lower_set(&guard.expr, guard.logic).unwrap() else {
        panic!("a filter")
    };
    let fields: Vec<u8> = set
        .lanes()
        .iter()
        .map(|&l| u8::try_from(l).expect("a field position"))
        .collect();
    let frame = f.frames.seal();
    let binding = f.store.bind_lanes(
        &f.views,
        &f.frames,
        source,
        LaneRequest {
            route: RouteAt {
                position: POSITION,
                version: f.version,
            },
            rev: REV,
            fields: &WideFieldMask::from_positions(&fields),
            frame: &frame,
            scope: SCOPE,
            selection: ROWS,
        },
    )?;
    let (mut lanes, mut masks, mut nullable) = (Vec::new(), Vec::new(), Vec::new());
    for lent in binding.borrow_all_present(&f.store, &f.views, &f.frames, source)? {
        let (field, lane, plane) = lent?;
        nullable.push((u16::from(field), Mask(masks.len() as u16)));
        lanes.push(lane);
        masks.push(plane);
    }
    // Column `i` reads `set.lanes()[i]`: both are in ascending field order.
    let filter = set.where_true(set.lanes(), &nullable).unwrap();
    let rows = source.data.a.len();
    let planes = Planes {
        n_rows: rows,
        masks: &masks,
        lanes: &lanes,
    };
    let program = lower(&Query {
        filter,
        agg: Agg::Rows,
    })
    .unwrap();
    let mut scratch = Scratch::for_program(&program, rows).unwrap();
    let mut out = vec![0u64; rows.div_ceil(64)];
    execute_into(
        &program,
        &planes,
        &Foreign::NONE,
        &mut scratch,
        Out::Mask(&mut out),
    )
    .unwrap();
    Ok(out)
}

fn kleene_and(a: Option<bool>, b: Option<bool>) -> Option<bool> {
    match (a, b) {
        (Some(false), _) | (_, Some(false)) => Some(false),
        (Some(true), Some(true)) => Some(true),
        _ => None,
    }
}

/// FAILS IF: a method under a three-valued guard fires on a row where the
/// guard is UNKNOWN or FALSE, or misses one where it is TRUE. The rows are
/// HIRO's KI-1 table: (true, unknown), (true, false), (unknown, false) and
/// (false, unknown) do not fire; (true, true) fires once.
#[test]
fn a_kleene_guard_fires_only_on_its_true_rows() {
    let f = Fixture::new();
    let mut data = Data::new(N);
    // Decision B (EXO-294): an absent value is presence bit 0 with value 0.
    let has_k = |r: usize| !r.is_multiple_of(3);
    let has_b = |r: usize| !r.is_multiple_of(4);
    for r in 0..N {
        if !has_k(r) {
            data.k[r] = 0;
        }
        if !has_b(r) {
            data.b[r] = 0;
        }
    }
    let present_k = gate_bits(N, has_k);
    let present_b = gate_bits(N, has_b);

    let a_of = |r: usize| has_k(r).then(|| data.k[r] == 0);
    let b_of = |r: usize| has_b(r).then(|| data.b[r] < 4);
    let truth = |r: usize| kleene_and(a_of(r), b_of(r));

    // Every row of the acceptance table occurs, with the outcome it names.
    let rows_of = |a: Option<bool>, b: Option<bool>| {
        (0..N)
            .filter(|&r| a_of(r) == a && b_of(r) == b)
            .collect::<Vec<_>>()
    };
    let (t, fl, u) = (Some(true), Some(false), None);
    for (a, b, fires) in [
        (t, u, false),
        (t, fl, false),
        (t, t, true),
        (u, fl, false),
        (fl, u, false),
        (u, u, false),
    ] {
        let rows = rows_of(a, b);
        assert!(!rows.is_empty(), "no row with ({a:?}, {b:?})");
        assert!(
            rows.iter().all(|&r| (truth(r) == Some(true)) == fires),
            "({a:?}, {b:?})"
        );
    }

    let source = Present {
        frames: &f.frames,
        basis: BasisDigest::registered(&f.views, CLASS, REV).expect("basis"),
        data: &data,
        present: [None, Some(&present_b), Some(&present_k)],
    };
    let bits = kleene_true_rows(&f, &source, KLEENE_COUNT).unwrap();
    // A field without a presence plane is refused by name, never read as
    // all present.
    let unstated = Present {
        present: [None, Some(&present_b), None],
        ..source
    };
    assert_eq!(
        kleene_true_rows(&f, &unstated, KLEENE_COUNT),
        Err(LaneRefusal::PresenceUnbound { field: 2 })
    );
    assert_eq!(bits, gate_bits(N, |r| truth(r) == Some(true)));
    let unknown = (0..N).filter(|&r| truth(r).is_none()).count();
    assert!(unknown > 0);

    let want = (0..N)
        .filter(|&r| truth(r) == Some(true) && data.a[r] < 5)
        .count() as i64;
    // Read two-valued, an absent value is 0 and satisfies both terms.
    let two_valued = (0..N)
        .filter(|&r| data.k[r] == 0 && data.b[r] < 4 && data.a[r] < 5)
        .count() as i64;
    assert!(want > 0 && want < two_valued, "{want} of {two_valued}");

    let p = permit(&f.store, &[KLEENE_COUNT]);
    let plan = f.prepare_gated(KLEENE_COUNT).unwrap();
    let r = exec_gated(&f, &plan, &data, &p, &bits, &f.gate(KLEENE_COUNT)).unwrap();
    assert_eq!(values(&r), vec![(4, want)]);
}

/// FAILS IF: a three-valued guard runs without a gate, under the gate of
/// another guard, or a three-valued RESULT becomes executable.
#[test]
fn a_kleene_guard_still_needs_its_own_gate() {
    let f = Fixture::new();
    assert_eq!(
        f.prepare(KLEENE_COUNT).map(|_| ()),
        Err(ExecRefusal::GuardNotExecutable)
    );
    let data = Data::new(N);
    let bits = gate_bits(N, |_| true);
    let p = permit(&f.store, &[KLEENE_COUNT, GUARDED_COUNT]);
    let plan = f.prepare_gated(KLEENE_COUNT).unwrap();
    assert_eq!(
        exec_gated(&f, &plan, &data, &p, &bits, &f.gate(GUARDED_COUNT)).map(|_| ()),
        Err(ExecRefusal::GateMismatch)
    );
    assert_eq!(
        f.prepare(THREE_VALUED).map(|_| ()),
        Err(ExecRefusal::ThreeValuedNotExecutable)
    );
}
