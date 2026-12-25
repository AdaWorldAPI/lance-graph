//! D-VCOMP-2: the composition of D-VCOMP-1, called through a registered
//! method.
//!
//! `virtual_constitution.rs` composes with a loop of its own
//! (`constitution::Fold`). Here nothing of this file computes: the method's
//! DO is the composition, spelled in frozen polyfill words, and
//! `lance_graph_r2il::binding::run_gated` executes it.
//!
//! | part of the call | here |
//! |---|---|
//! | ON | the member class (`identity[i] : layer, track, priority`) |
//! | WHEN | the member's layer lies on the walk, three-valued: an absent member is UNKNOWN, so it is not in the gate |
//! | DO | per group `=`, `COUNT`; per step `+` over the routes, `*` by the group's size |
//!
//! The words are laid out by [`compose`] from a [`Step`]: a law or coarse
//! edges. What they are laid out from is therefore behaviour, fixed when the
//! class is registered; the members' properties stay data.
//!
//! Existing public API only.

mod constitution;

use std::collections::BTreeMap;

use constitution::{chain, explicit, lend, table, Coarse, Fold, Members, Step, READER, REV};
use lance_graph_contract::class_view::{ClassId, ClassView, WideFieldMask};
use lance_graph_contract::lane_law::{LawOp, LawProgram};
use lance_graph_contract::ontology::{DisplayTemplate, FieldRef};
use lance_graph_contract::set_algebra::{Logic, Res, SetExpr};
use lance_graph_contract::set_rules::{Population, Truth};
use lance_graph_dt64::dr::{Focus, Frame, FrameStore, Guards};
use lance_graph_dt64::{
    AlgebraRef, Arg, BasisDigest, BindStore, ClassSchema, Effect, Extent, Guard, LaneAddr,
    LaneRefusal, LaneRequest, LaneSource, MethodBinding, MethodId, MethodRef, PresenceSource,
    Refusal, RouteAt, SchemaRev, SigRev, ValueDemand,
};
use lance_graph_mask_risc::{execute_into, Foreign, LaneRef, Out, Planes, Scratch};
use lance_graph_quack::set::{lower_set, SetLowered};
use lance_graph_quack::{lower, Agg, Mask, Query};
use lance_graph_r2il::binding::{
    prepare, prepare_gated, run, run_gated, ExecPermit, ExecRefusal, FieldLanes, Gate, Prepared,
    R2ilLens, Receipt, Resolution,
};
use lance_graph_r2il::polyfill::{
    polyfill_arities, position_of, HARDCODED, POLYFILL, POLYFILL_LENS,
};
use lance_graph_r2il::{FoldDialect, FoldError, INT_MULT};
use lance_graph_xlog::cube::{Cube, Restrict, SetExpr as CubeSet};

const CLASS: u32 = constitution::MEMBER;
const AT: u16 = 2;
const FOCUS: Focus = Focus { revision: 1 };
const LENS: R2ilLens = R2ilLens {
    lens: POLYFILL_LENS,
    schema_rev: REV,
};
/// The class's properties are fields 0..3; the rest hold a method's values.
const LAYER: u8 = 0;
const TRACK: u8 = 1;
const ANSWER: u8 = 3;
const MASK: u8 = 4;
const FREE: usize = 6;
/// `Extent::DR64_CUBE` reserves 64 field positions.
const N_FIELDS: usize = 64;

struct View {
    class: Vec<FieldRef>,
    lens: Vec<FieldRef>,
}

impl View {
    fn new() -> Self {
        let mut class: Vec<_> = ["layer", "track", "priority"]
            .iter()
            .map(|n| FieldRef::new(format!("lab:{n}"), *n))
            .collect();
        class.extend((3..N_FIELDS).map(|i| FieldRef::new(format!("lab:t{i}"), format!("t{i}"))));
        let lens = POLYFILL
            .iter()
            .map(|w| FieldRef::new(format!("lab:polyfill/{}", w.aliases[0]), w.aliases[0]))
            .collect();
        View { class, lens }
    }
}

impl ClassView for View {
    fn fields(&self, class: ClassId) -> &[FieldRef] {
        match class {
            c if u32::from(c) == CLASS >> 16 => &self.class,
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

/// The member table under this file's wider class basis (the same three
/// properties, plus positions for a method's values).
struct Lending<'a>(&'a Members, BasisDigest);

impl LaneSource for Lending<'_> {
    type Lane<'s>
        = LaneRef<'s>
    where
        Self: 's;
    fn lane_of(&self, class: u32, rev: SchemaRev, field: u8, f: &Frame) -> Option<LaneAddr> {
        self.0.lane_of(class, rev, field, f)
    }
    fn basis(&self, class: u32, rev: SchemaRev) -> Option<BasisDigest> {
        (class == CLASS && rev == REV).then_some(self.1)
    }
    fn borrow(&self, a: &LaneAddr) -> Option<LaneRef<'_>> {
        self.0.borrow(a)
    }
    fn frames(&self) -> &FrameStore {
        self.0.frames()
    }
}

impl PresenceSource for Lending<'_> {
    fn borrow_presence(&self, a: &LaneAddr) -> Option<&[u64]> {
        self.0.borrow_presence(a)
    }
}

fn word(target: u8, name: &str, args: Vec<Arg>) -> Effect {
    Effect {
        target,
        algebra: AlgebraRef {
            lens: POLYFILL_LENS,
            word: position_of(name).unwrap(),
        },
        args,
    }
}

/// Lay out "walks of `k` stations from `starts` along `step`" as effects.
///
/// Groups are `layer * stride + track`, or the layer alone at stride 1. Each
/// visited group is counted once. Station `t + 1`'s value for a group is the
/// sum over its incoming occurrences at `t`, times its size; a repeated coarse
/// edge is added twice.
fn compose(
    id: u32,
    k: usize,
    groups: usize,
    stride: usize,
    starts: &[usize],
    step: &Step<'_>,
) -> MethodBinding {
    let mut effects = Vec::new();
    let mut free = FREE;
    let mut fresh = || {
        free += 1;
        u8::try_from(free - 1).unwrap()
    };
    let (f, c) = (Arg::Field, |x: usize| Arg::Const(x as i64));

    let mut routes = Vec::new();
    step.each(groups, stride, |_, s, d| routes.push((s, d)));

    // The groups of every station, before any word is written.
    let mut stations = vec![starts.to_vec()];
    for t in 1..k {
        let mut next: Vec<usize> = routes
            .iter()
            .filter(|(s, _)| stations[t - 1].contains(s))
            .map(|&(_, d)| d)
            .collect();
        next.sort_unstable();
        next.dedup();
        stations.push(next);
    }

    let mut visited: Vec<usize> = stations.concat();
    visited.sort_unstable();
    visited.dedup();
    let mut size = BTreeMap::new();
    for &g in &visited {
        let n = fresh();
        effects.push(word(MASK, "=", vec![f(LAYER), c(g / stride)]));
        if stride > 1 {
            effects.push(word(MASK + 1, "=", vec![f(TRACK), c(g % stride)]));
            effects.push(word(MASK, "AND", vec![f(MASK), f(MASK + 1)]));
        }
        effects.push(word(n, "COUNT", vec![f(MASK)]));
        size.insert(g, n);
    }

    let mut walks: BTreeMap<usize, u8> = starts.iter().map(|g| (*g, size[g])).collect();
    for to in &stations[1..] {
        let mut next = BTreeMap::new();
        for d in to {
            let mut into = routes
                .iter()
                .filter(|(s, x)| x == d && walks.contains_key(s))
                .map(|(s, _)| walks[s]);
            let mut from = into.next().unwrap();
            let n = fresh();
            for more in into {
                effects.push(word(n, "+", vec![f(from), f(more)]));
                from = n;
            }
            effects.push(word(n, "*", vec![f(from), f(size[d])]));
            next.insert(*d, n);
        }
        walks = next;
    }
    effects.push(word(ANSWER, "+", vec![c(0), c(0)]));
    for n in walks.values() {
        effects.push(word(ANSWER, "+", vec![f(ANSWER), f(*n)]));
    }

    let mut layers: Vec<u32> = visited.iter().map(|g| (g / stride) as u32).collect();
    layers.dedup();
    let on_the_walk = SetExpr::Or(
        layers
            .into_iter()
            .map(|v| {
                SetExpr::Res(Res::U32 {
                    lane: LAYER.into(),
                    eq: true,
                    v,
                })
            })
            .collect(),
    );
    let reads = if stride > 1 {
        WideFieldMask::from_positions(&[LAYER, TRACK])
    } else {
        WideFieldMask::from_positions(&[LAYER])
    };
    MethodBinding {
        id: MethodId(id),
        sig_rev: SigRev(1),
        name: format!("walks of {k} stations"),
        on: reads.clone(),
        when: Some(Guard::new(on_the_walk, Logic::Kleene)),
        reads,
        effects,
        population: Population::Bag,
        truth: Truth::TwoValued,
        demand: ValueDemand::Values,
    }
}

struct World {
    store: BindStore,
    view: View,
    route: RouteAt,
}

fn schema() -> ClassSchema {
    ClassSchema {
        schema_rev: REV,
        field_count: N_FIELDS,
        extent: Extent::DR64_CUBE,
    }
}

fn try_world(methods: Vec<MethodBinding>) -> Result<World, Refusal> {
    let (mut store, view) = (BindStore::new(), View::new());
    store.declare_algebra(POLYFILL_LENS, REV, Extent::DR64_CUBE, polyfill_arities())?;
    store.register(&view, CLASS, schema(), methods)?;
    let version = store.route(AT, CLASS)?;
    Ok(World {
        store,
        view,
        route: RouteAt {
            position: AT,
            version,
        },
    })
}

fn world(methods: Vec<MethodBinding>) -> World {
    try_world(methods).unwrap()
}

#[derive(Debug, PartialEq)]
enum CallRefusal {
    Lane(LaneRefusal),
    Exec(ExecRefusal),
}

impl From<LaneRefusal> for CallRefusal {
    fn from(r: LaneRefusal) -> Self {
        CallRefusal::Lane(r)
    }
}

impl From<ExecRefusal> for CallRefusal {
    fn from(r: ExecRefusal) -> Self {
        CallRefusal::Exec(r)
    }
}

impl World {
    fn method(&self, id: u32) -> MethodRef {
        self.store.method_ref(CLASS, MethodId(id)).unwrap()
    }

    fn plan(&self, m: &Members, r: &MethodRef) -> Result<Prepared, ExecRefusal> {
        let guards = Guards {
            frame: m.frames().seal(),
            focus: FOCUS,
            scope: READER,
        };
        prepare_gated(
            &self.store,
            &self.view,
            LENS,
            &Resolution {
                method: r,
                schema_rev: REV,
                route: (self.route.version, AT),
                guards: &guards,
            },
            m.frames(),
            (FOCUS, READER),
        )
    }

    /// Run a prepared plan over what `m` lends now. The caller names no lane
    /// and no plane: the fields come from the admitted method.
    fn run(&self, m: &Members, plan: &Prepared) -> Result<Receipt, CallRefusal> {
        self.run_as(m, plan, &[plan.method().clone()], None)
    }

    fn run_as(
        &self,
        m: &Members,
        plan: &Prepared,
        permitted: &[MethodRef],
        gate_of: Option<&MethodRef>,
    ) -> Result<Receipt, CallRefusal> {
        let bound = self
            .store
            .admit(plan.method())
            .map_err(ExecRefusal::Binding)?;
        let when = bound.when.as_ref().unwrap();
        let source = Lending(m, BasisDigest::registered(&self.view, CLASS, REV).unwrap());
        let frame = m.frames().seal();
        let selection = source.lane_of(CLASS, REV, LAYER, &frame).unwrap().space;
        let binding = self.store.bind_lanes(
            &self.view,
            m.frames(),
            &source,
            LaneRequest {
                route: self.route,
                rev: REV,
                fields: &bound.reads,
                frame: &frame,
                scope: READER,
                selection,
            },
        )?;
        let mut at = [None; N_FIELDS];
        let (mut lanes, mut masks, mut nullable) = (Vec::new(), Vec::new(), Vec::new());
        for lent in binding.borrow_all_present_bound(&self.store, m.frames(), &source)? {
            let (field, lane, plane) = lent?;
            at[usize::from(field)] = Some(lanes.len() as u16);
            nullable.push((u16::from(field), Mask(masks.len() as u16)));
            lanes.push(lane);
            masks.push(plane);
        }

        // WHEN: the rows where the registered guard is TRUE.
        let SetLowered::Filter(set) = lower_set(&when.expr, when.logic).unwrap() else {
            panic!("a filter")
        };
        assert_eq!(set.lanes(), [u16::from(LAYER)], "lane 0 holds the layer");
        let program = lower(&Query {
            filter: set.where_true(set.lanes(), &nullable).unwrap(),
            agg: Agg::Rows,
        })
        .unwrap();
        let mut fires = vec![0u64; m.len().div_ceil(64)];
        let planes = Planes {
            n_rows: m.len(),
            masks: &masks,
            lanes: &lanes,
        };
        let mut scratch = Scratch::for_program(&program, m.len()).unwrap();
        execute_into(
            &program,
            &planes,
            &Foreign::NONE,
            &mut scratch,
            Out::Mask(&mut fires),
        )
        .unwrap();

        // DO.
        let planes = Planes {
            n_rows: m.len(),
            masks: &[&fires],
            lanes: &lanes,
        };
        let foreign = Foreign::NONE;
        let gate = Gate {
            plane: 0,
            guard: gate_of.map_or(plan.method(), |r| r).guard.clone().unwrap(),
        };
        Ok(run_gated(
            plan,
            &self.store,
            m.frames(),
            (FOCUS, READER),
            &ExecPermit {
                methods: permitted.to_vec(),
            },
            FieldLanes { lanes: &at },
            &mut FoldDialect::new(&planes, &foreign),
            &gate,
        )?)
    }

    fn call(&self, m: &Members, id: u32) -> i64 {
        let plan = self.plan(m, &self.method(id)).unwrap();
        answer(&self.run(m, &plan).unwrap())
    }
}

fn answer(r: &Receipt) -> i64 {
    r.output.values.iter().find(|v| v.0 == ANSWER).unwrap().1
}

const LAYERS: usize = 8;

fn layered() -> Members {
    Members::new(256, |i| ((i / 32) as u32, (i % 32) as u32))
}

fn law(modulus: u32) -> Step<'static> {
    Step::Laws {
        hi: LawProgram::identity(modulus).then(LawOp::add(1)).unwrap(),
        lo: LawProgram::identity(0),
    }
}

/// D-VCOMP-1's fold over the same lanes, and D-VCOMP-0's stored pairs.
fn other_arms(m: &Members, k: usize) -> (i64, i64) {
    let w = constitution::world();
    let b = constitution::bind(&w, m).unwrap();
    let by_law = Fold::new(k, LAYERS, 1, m.len()).walk(&lend(&w, &b, m).unwrap(), &law(0), Some(0));

    let t = table(256);
    let rows = explicit(m, LAYERS, 1, &law(0));
    let mut cube = Cube::new(&t, &t.seal(), 0, &[&rows]).unwrap();
    let first: Vec<u32> = (0..256)
        .filter(|&i| m.is_present(i) && m.layer[i] == 0)
        .map(|i| i as u32)
        .collect();
    let set = cube.add_set(&t, &first).unwrap();
    let r = [Restrict {
        var: 0,
        set: CubeSet::Set(set),
    }];
    let pairs = cube.body_answer_restricted(&t, &chain(k), k, &r).unwrap();
    (by_law as i64, pairs.count as i64)
}

/// FAILS IF: the registered method answers another count than the lab fold or
/// the stored pairs, runs anything but one fold per visited group, or its
/// receipt names another method.
#[test]
fn the_registered_method_is_the_composition() {
    let m = layered();
    let ks = 2..=8usize;
    let w = world(
        ks.clone()
            .map(|k| compose(k as u32, k, 8, 1, &[0], &law(0)))
            .collect(),
    );
    for k in ks {
        let r = w.method(k as u32);
        let plan = w.plan(&m, &r).unwrap();
        let receipt = w.run(&m, &plan).unwrap();
        let n = answer(&receipt);
        assert_eq!(n, 32i64.pow(k as u32));
        assert_eq!((n, n), other_arms(&m, k), "k {k}");

        assert_eq!(receipt.method, r);
        assert_eq!(receipt.plan_id, plan.plan_id());
        assert_eq!(receipt.programs_run, k, "one count per station");
        // Per group two words, per step one, and two for the answer.
        assert_eq!(receipt.steps_executed, 2 * k + (k - 1) + 2);
        // The receipt keeps the walks up to every station.
        for t in 1..=k as u32 {
            let upto = 32i64.pow(t);
            assert!(receipt.output.values.iter().any(|v| v.1 == upto), "{t}");
        }
    }
}

/// FAILS IF: a property write needs a new registration, a plan prepared before
/// it still runs, or an absent member (which holds layer 0) is counted.
#[test]
fn a_property_write_needs_a_new_plan_and_no_new_method() {
    let mut m = layered();
    let w = world(vec![compose(1, 8, 8, 1, &[0], &law(0))]);
    let r = w.method(1);
    let old = w.plan(&m, &r).unwrap();

    m.set_layer(70, 5); // from layer 2
    assert!(matches!(
        w.run(&m, &old),
        Err(CallRefusal::Exec(ExecRefusal::Guards(_)))
    ));
    let n = answer(&w.run(&m, &w.plan(&m, &r).unwrap()).unwrap());
    assert_eq!(n, 31 * 33 * 32i64.pow(6));
    assert_eq!((n, n), other_arms(&m, 8));

    m.withdraw(100); // layer 3; the row now holds 0
    let n = answer(&w.run(&m, &w.plan(&m, &r).unwrap()).unwrap());
    assert_eq!(n, 31 * 31 * 33 * 32i64.pow(5));
    assert_eq!((n, n), other_arms(&m, 8));

    m.lends_presence = false;
    assert_eq!(
        w.run(&m, &w.plan(&m, &r).unwrap()),
        Err(CallRefusal::Lane(LaneRefusal::PresenceUnbound {
            field: LAYER
        }))
    );
}

/// FAILS IF: a composition runs without the store's own reference, a permit
/// for exactly that method, its guard, or its guard's gate.
#[test]
fn every_authority_is_asked() {
    let m = layered();
    let methods = || {
        vec![
            compose(1, 8, 8, 1, &[0], &law(0)),
            compose(2, 3, 8, 1, &[0], &law(0)),
        ]
    };
    let w = world(methods());
    let (r, short) = (w.method(1), w.method(2));
    let plan = w.plan(&m, &r).unwrap();
    assert!(w.run(&m, &plan).is_ok());

    assert!(w.store.method_ref(CLASS, MethodId(9)).is_err());
    let foreign = world(methods()).method(1);
    assert_eq!(
        w.plan(&m, &foreign).unwrap_err(),
        ExecRefusal::Binding(Refusal::ForeignStore { class: CLASS })
    );
    for permitted in [vec![], vec![short.clone()]] {
        assert_eq!(
            w.run_as(&m, &plan, &permitted, None),
            Err(CallRefusal::Exec(ExecRefusal::NotPermitted))
        );
    }
    assert_eq!(
        w.run_as(&m, &plan, std::slice::from_ref(&r), Some(&short)),
        Err(CallRefusal::Exec(ExecRefusal::GateMismatch))
    );

    // Neither half of the call drops the WHEN.
    let guards = Guards {
        frame: m.frames().seal(),
        focus: FOCUS,
        scope: READER,
    };
    let unguarded = prepare(
        &w.store,
        &w.view,
        LENS,
        &Resolution {
            method: &r,
            schema_rev: REV,
            route: (w.route.version, AT),
            guards: &guards,
        },
        m.frames(),
        (FOCUS, READER),
    );
    assert_eq!(unguarded.unwrap_err(), ExecRefusal::GuardNotExecutable);
    let planes = Planes {
        n_rows: 256,
        masks: &[],
        lanes: &[LaneRef::U32(&m.layer)],
    };
    let ran = run(
        &plan,
        &w.store,
        m.frames(),
        (FOCUS, READER),
        &ExecPermit { methods: vec![r] },
        FieldLanes { lanes: &[Some(0)] },
        &mut FoldDialect::new(&planes, &Foreign::NONE),
    );
    assert_eq!(ran.unwrap_err(), ExecRefusal::GateRequired);
}

/// The law is laid out into the method, so it is behaviour, not data.
///
/// FAILS IF: a line and a ring share an identity, answer alike once the ring
/// closes, or the class accepts another law under the same method id.
#[test]
fn the_law_is_behaviour() {
    let m = layered();
    let mut w = world(vec![
        compose(1, 9, 8, 1, &[0], &law(0)),
        compose(2, 9, 8, 1, &[0], &law(8)),
    ]);
    assert_ne!(w.method(1).stamp, w.method(2).stamp);
    assert_eq!(w.call(&m, 1), 0, "the line has no ninth station");
    assert_eq!(w.call(&m, 2), 32i64.pow(9), "the ring is back at layer 0");

    let other = vec![
        compose(1, 9, 8, 1, &[0], &law(8)),
        compose(2, 9, 8, 1, &[0], &law(8)),
    ];
    assert_eq!(
        w.store.register(&w.view, CLASS, schema(), other),
        Err(Refusal::BehaviourImmutable(CLASS))
    );
}

/// FAILS IF: the routes of a diamond are not added, a second occurrence of a
/// coarse edge is lost, or the method disagrees with the fold that reads the
/// same edges as data.
#[test]
fn routes_add_and_occurrences_count() {
    let m = layered();
    let diamond = [(0, 1), (0, 2), (1, 3), (2, 3)];
    let twice = [(0, 1), (0, 2), (1, 3), (2, 3), (2, 3)];
    for (edges, routes) in [(&diamond[..], 2), (&twice[..], 3)] {
        let c = Coarse::new(8, edges);
        let cw = constitution::world();
        let source = c.lanes();
        let cb = c.bind(&cw, &source);
        let step = constitution::edges(&cw, &c, &source, &cb);
        let w = world(vec![compose(1, 3, 8, 1, &[0], &step)]);
        let n = w.call(&m, 1);
        assert_eq!(n, routes * 32i64.pow(3));

        let b = constitution::bind(&cw, &m).unwrap();
        let lent = lend(&cw, &b, &m).unwrap();
        assert_eq!(
            Fold::new(3, 8, 1, 256).walk(&lent, &step, Some(0)),
            n as u64
        );
    }
}

/// FAILS IF: the method needs one tile, or a count past `i64` is answered
/// instead of refused.
#[test]
fn it_crosses_tiles_and_refuses_overflow() {
    let w = world(vec![
        compose(1, 8, 8, 1, &[0], &law(0)),
        compose(2, 7, 8, 1, &[0], &law(0)),
    ]);
    // Four tiles, every layer spread over all of them.
    let mut m = Members::new(1024, |i| ((i % 8) as u32, 0));
    m.withdraw(513); // layer 1
    assert_eq!(w.call(&m, 1), 127 * 128i64.pow(7));

    // 256^8 = 2^64.
    let m = Members::new(2048, |i| ((i % 8) as u32, 0));
    assert_eq!(w.call(&m, 2), 1 << 56);
    let plan = w.plan(&m, &w.method(1)).unwrap();
    assert!(matches!(
        w.run(&m, &plan),
        Err(CallRefusal::Exec(ExecRefusal::Fold {
            error: FoldError::Overflow(INT_MULT),
            ..
        }))
    ));
}

/// Two properties, one method: four parallel tracks through four layers.
///
/// FAILS IF: the correlation is lost (4^4 instead of 4 walks), or a method
/// with more groups than the class reserves fields for is registered.
///
/// The second half pins an open gap: the DO has words per group, because no
/// polyfill word groups. Eight layers of four tracks no longer fit.
#[test]
fn a_correlation_costs_words_per_group() {
    let m = Members::new(16, |i| ((i / 4) as u32, (i % 4) as u32));
    let by_track = compose(1, 4, 16, 4, &[0, 1, 2, 3], &law(0));
    assert_eq!(by_track.effects.len(), 16 * 4 + 12 + 5);
    let w = world(vec![by_track, compose(2, 4, 4, 1, &[0], &law(0))]);
    assert_eq!(w.call(&m, 1), 4);
    assert_eq!(w.call(&m, 2), 256);

    let wider = compose(1, 8, 32, 4, &[0, 1, 2, 3], &law(0));
    assert!(matches!(
        try_world(vec![wider]).err(),
        Some(Refusal::FieldOutOfBasis { class: CLASS, .. })
    ));
}
