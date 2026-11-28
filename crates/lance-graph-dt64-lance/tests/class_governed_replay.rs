//! Replay follows from class governance: no receipt.
//!
//! The input is a sealed Lance version, the computation an immutable method of
//! a behaviour class admitted by DT64 against a class-governed schema, and the
//! execution is native (R2IL over mask-RISC). Running the same admitted method
//! against the same sealed version is therefore the replay. Nothing is stored
//! for it: no input copy, no serialized program, no execution configuration,
//! no confirmation record. The only durable state is the population itself,
//! landed as sparse cycles through the one canonical writer
//! (`LanceCycleWriter`, behind the supervisor's `CycleWriter`).
//!
//! Speculation runs resident in a thought-git W1 space over the sealed rows
//! and writes nothing durable until the accepted change lands.
//!
//! Lab classids as in the R2IL binding tests: `0x7F0B_0001` (the schema
//! class) and the R2IL fold lens (`CONCEPT_R2IL_FOLD << 16`, the behaviour
//! class).

use std::collections::BTreeMap;

use lance_graph::graph::cycle_sink::LanceCycleWriter;
use lance_graph_contract::alpha::AlphaAllocation;
use lance_graph_contract::canonical_node::{
    node_rows_from_le_bytes, EdgeBlock, NodeGuid, NodeRow, TailVariant,
};
use lance_graph_contract::class_view::{ClassId, ClassView, WideFieldMask};
use lance_graph_contract::collapse_gate::MailboxId;
use lance_graph_contract::ontology::{DisplayTemplate, FieldRef};
use lance_graph_contract::scheduler::DatasetVersion;
use lance_graph_contract::set_rules::{Population, Truth};
use lance_graph_dt64::dr::{Focus, FrameRevisions, FrameStore, Guards, Scope};
use lance_graph_dt64::{
    AlgebraRef, Arg, BindStore, ClassSchema, Effect, Extent, MethodBinding, MethodId, MethodRef,
    Refusal, RouteVersion, SchemaRev, SigRev, ValueDemand,
};
use lance_graph_dt64_lance::SealedImages;
use lance_graph_mask_risc::{Foreign, LaneRef, Planes};
use lance_graph_planner::persist_sink::{CycleId, SweepSlot};
use lance_graph_r2il::binding::{
    prepare, run, ExecPermit, ExecRefusal, FieldLanes, Prepared, R2ilLens, Resolution,
};
use lance_graph_r2il::FoldDialect;
use lance_graph_supervisor::cycle_writer::cycle_writer;
use lance_graph_thought_git::spaces::{row_bytes, Placement, ThoughtId, ThoughtTables};
use ogar_loco::{FnIndex, Vocabulary};
use ogar_r2il::{R2ILVocabulary, CONCEPT_R2IL_FOLD};

/// The schema class and its view half.
const CLASS: u32 = 0x7F0B_0001;
const CLASS_VIEW: ClassId = 0x7F0B;
/// A classid nothing registered.
const UNREGISTERED: u32 = 0x7F0E_0001;
/// The behaviour class: the R2IL fold lens.
const LENS: u32 = (CONCEPT_R2IL_FOLD as u32) << 16;
/// A behaviour lens nobody declared.
const UNDECLARED_LENS: u32 = 0x7F0A_0001;
const REV: SchemaRev = SchemaRev(1);
const R2IL: R2ilLens = R2ilLens {
    lens: LENS,
    schema_rev: REV,
};

/// The schema's field basis: two resident lanes, then two computed fields.
const FIELDS: [&str; 4] = ["a", "b", "m", "s"];
const LANES: [Option<u16>; 4] = [Some(0), Some(1), None, None];
/// The behaviour class's words, bound by label.
const WORDS: [&str; 2] = ["SUM", "IntSLess"];
const W_SUM: u8 = 0;
const W_LT: u8 = 1;

/// The one method: `m = a < 5`, then `s = SUM(b)` under `m`.
const MASKED_SUM: u32 = 1;

const FOCUS: Focus = Focus { revision: 1 };
const SCOPE: Scope = Scope { id: 1 };
const NOW: (Focus, Scope) = (FOCUS, SCOPE);
const POSITION: u16 = 3;
const REVS: FrameRevisions = FrameRevisions {
    source: 1,
    relation_map: 1,
    coordinates: 1,
};
const OWNER: u32 = 7;
const ROWS: u32 = 64;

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
            CLASS_VIEW => &self.class,
            c if c == CONCEPT_R2IL_FOLD => &self.lens,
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

/// The lens arities, read from OGAR by label.
fn arities() -> Vec<u8> {
    WORDS
        .iter()
        .map(|w| {
            (0..=u8::MAX)
                .map(FnIndex)
                .find(|&f| R2ILVocabulary.name(f) == Some(*w))
                .and_then(|f| R2ILVocabulary.stack_arity(f))
                .expect("OGAR knows the word")
        })
        .collect()
}

fn step(lens: u32, target: u8, word: u8, args: Vec<Arg>) -> Effect {
    Effect {
        target,
        algebra: AlgebraRef { lens, word },
        args,
    }
}

fn masked_sum(lens: u32, threshold: i64) -> MethodBinding {
    MethodBinding {
        id: MethodId(MASKED_SUM),
        sig_rev: SigRev(1),
        name: "masked_sum".to_string(),
        on: WideFieldMask::from_positions(&[0, 1]),
        when: None,
        reads: WideFieldMask::from_positions(&[0, 1]),
        effects: vec![
            step(lens, 2, W_LT, vec![Arg::Field(0), Arg::Const(threshold)]),
            step(lens, 3, W_SUM, vec![Arg::Field(2), Arg::Field(1)]),
        ],
        population: Population::Distinct,
        truth: Truth::TwoValued,
        demand: ValueDemand::Values,
    }
}

fn schema() -> ClassSchema {
    ClassSchema {
        schema_rev: REV,
        field_count: FIELDS.len(),
        extent: Extent::DR64_CUBE,
    }
}

/// The class registry as code defines it: the behaviour lens, the schema class
/// with its one immutable method, and the route. Running this twice (a restart)
/// binds the same behaviour, so the binding digest is the same.
fn classes() -> (BindStore, RouteVersion) {
    let mut s = BindStore::new();
    s.declare_algebra(LENS, REV, Extent::DR64_CUBE, arities())
        .unwrap();
    s.register(&Views::new(), CLASS, schema(), vec![masked_sum(LENS, 5)])
        .unwrap();
    let v = s.route(POSITION, CLASS).unwrap();
    (s, v)
}

/// A population row: the class's two resident fields `a` and `b` as i32 at
/// the start of the value slab.
fn row(i: u32, a: i32, b: i32) -> NodeRow {
    let mut value = [0u8; 480];
    value[0..4].copy_from_slice(&a.to_le_bytes());
    value[4..8].copy_from_slice(&b.to_le_bytes());
    NodeRow {
        key: NodeGuid::mint_for(TailVariant::V3, 0x0C0C_0000, 1, 2, 3, 4, 0x22, i + 1),
        edges: EdgeBlock::default(),
        value,
    }
}

fn population() -> Vec<NodeRow> {
    (0..ROWS)
        .map(|i| row(i, (i % 13) as i32 - 3, ((7 * i) % 11) as i32))
        .collect()
}

/// The resident lanes of `rows`, read through the schema's field basis.
fn lanes(rows: &[NodeRow]) -> (Vec<i32>, Vec<i32>) {
    let field = |r: &NodeRow, k: usize| i32::from_le_bytes(r.value[k..k + 4].try_into().unwrap());
    (
        rows.iter().map(|r| field(r, 0)).collect(),
        rows.iter().map(|r| field(r, 4)).collect(),
    )
}

/// The scalar oracle for the method: `SUM(b)` where `a < 5`.
fn oracle(rows: &[NodeRow]) -> i64 {
    let (a, b) = lanes(rows);
    a.iter()
        .zip(&b)
        .filter(|(a, _)| **a < 5)
        .map(|(_, b)| i64::from(*b))
        .sum()
}

struct Admitted {
    views: Views,
    store: BindStore,
    version: RouteVersion,
    frames: FrameStore,
}

impl Admitted {
    fn new() -> Self {
        let (store, version) = classes();
        Self {
            views: Views::new(),
            store,
            version,
            frames: FrameStore::new(REVS),
        }
    }
    fn method(&self) -> MethodRef {
        self.store.method_ref(CLASS, MethodId(MASKED_SUM)).unwrap()
    }
    fn prepare_ref(&self, r: &MethodRef) -> Result<Prepared, ExecRefusal> {
        let g = Guards {
            frame: self.frames.seal(),
            focus: FOCUS,
            scope: SCOPE,
        };
        prepare(
            &self.store,
            &self.views,
            R2IL,
            &Resolution {
                method: r,
                schema_rev: REV,
                route: (self.version, POSITION),
                guards: &g,
            },
            &self.frames,
            NOW,
        )
    }
    /// Admit the method and execute it natively over `rows`, borrowed.
    fn execute(&self, plan: &Prepared, rows: &[NodeRow], permit: &ExecPermit) -> Result<Vec<(u8, i64)>, ExecRefusal> {
        let (a, b) = lanes(rows);
        let lanes = [LaneRef::I32(&a), LaneRef::I32(&b)];
        let planes = Planes {
            n_rows: rows.len(),
            masks: &[],
            lanes: &lanes,
        };
        let foreign = Foreign::NONE;
        let mut d = FoldDialect::new(&planes, &foreign);
        run(
            plan,
            &self.store,
            &self.frames,
            NOW,
            permit,
            FieldLanes { lanes: &LANES },
            &mut d,
        )
        .map(|r| r.output.values)
    }
    fn answer(&self, rows: &[NodeRow]) -> i64 {
        let r = self.method();
        self.store.admit(&r).expect("admitted");
        let plan = self.prepare_ref(&r).expect("prepared");
        let permit = ExecPermit { methods: vec![r] };
        let out = self.execute(&plan, rows, &permit).expect("executed");
        out.iter()
            .find(|(f, _)| *f == 3)
            .map(|(_, v)| *v)
            .expect("the method writes s")
    }
}

fn cast(cycle: CycleId, position: u64, row_ord: u64, payload: [u8; 512]) -> SweepSlot {
    SweepSlot {
        cycle,
        stream_position: position,
        owner: MailboxId(OWNER),
        row: row_ord,
        paired_move: None,
        payload: payload.to_vec(),
    }
}

/// The population as of the sealed cycles `through`: each cycle's sparse image
/// overlaid in cycle order (merge on read), in row order, borrowed as rows.
async fn sealed_rows(sink: &LanceCycleWriter, through: &[CycleId]) -> Vec<u8> {
    let mut merged: BTreeMap<u64, Vec<u8>> = BTreeMap::new();
    for &c in through {
        let image = sink.sealed_image(c).await.unwrap();
        assert!(!image.is_empty(), "cycle {} is sealed", c.0);
        merged.extend(image);
    }
    merged.into_values().flatten().collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn replay_is_the_admitted_method_over_the_sealed_version() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("population.lance");
    let path = path.to_str().unwrap().to_string();
    let base = population();

    // 1-2. A schema class governs the population; it lands as one sealed
    // version through the canonical writer.
    let sink = LanceCycleWriter::open(&path).await.unwrap();
    let genesis = sink.head();
    let (writer, handle) = cycle_writer(sink, genesis, 4);
    let v1 = CycleId(1);
    let landing: Vec<SweepSlot> = base
        .iter()
        .enumerate()
        .map(|(i, r)| cast(v1, i as u64, i as u64, row_bytes(r)))
        .collect();
    let (exit, (first, speculative, changed)) = tokio::join!(writer.run(), async move {
        handle
            .try_submit(v1, landing)
            .unwrap()
            .sealed()
            .await
            .unwrap();
        let classes = Admitted::new();
        let first = classes.answer(&base);

        // 6. Speculation is resident: a W1 space over the sealed rows changes
        // some `a` values, a W2 space is discarded. No cycle is submitted.
        let alloc = AlphaAllocation::over(&base);
        let mut tt = ThoughtTables::over(&alloc, 1);
        let w1 = ThoughtId {
            index: 1,
            generation: 0,
        };
        let w2 = ThoughtId {
            index: 2,
            generation: 0,
        };
        let t1 = tt.open_table().unwrap();
        let t2 = tt.open_table().unwrap();
        tt.place(w1, Placement::Table(t1)).unwrap();
        tt.place(w2, Placement::Table(t2)).unwrap();
        for i in [3_u32, 17, 40] {
            let r = row(i, -9, ((7 * i) % 11) as i32);
            tt.write(w1, r.key, 1, &row_bytes(&r)).unwrap();
        }
        let noise = row(5, 100, 100);
        tt.write(w2, noise.key, 1, &row_bytes(&noise)).unwrap();
        tt.discard(w2).unwrap();
        // An equal write stores nothing.
        tt.write(w1, base[9].key, 1, &row_bytes(&base[9])).unwrap();

        let w1_view: Vec<u8> = base
            .iter()
            .flat_map(|r| tt.read(w1, r.key).unwrap())
            .collect();
        let w1_rows = node_rows_from_le_bytes(&w1_view).unwrap();
        let speculative = classes.answer(w1_rows);

        // 7. The accepted change lands as one sparse cycle: only the rows W1
        // actually changed.
        let mut changed = Vec::new();
        for (i, r) in base.iter().enumerate() {
            if tt.written_by(r.key) & (1 << t1.0) != 0 {
                changed.push(cast(
                    CycleId(2),
                    i as u64,
                    i as u64,
                    tt.read(w1, r.key).unwrap(),
                ));
            }
        }
        let n_changed = changed.len();
        handle
            .try_submit(CycleId(2), changed)
            .unwrap()
            .sealed()
            .await
            .unwrap();
        (first, speculative, n_changed)
    });

    // 5. Native execution equals the oracle, and speculation changed it.
    assert_eq!(first, oracle(&base));
    assert_ne!(speculative, first, "the W1 change moves the answer");
    assert_eq!(changed, 3, "the equal write stored nothing; only 3 rows land");
    // Two cycles, two Lance versions: the resident work wrote nothing durable.
    assert_eq!(exit.sink.head(), DatasetVersion(genesis.0 + 2));
    drop(exit);

    // 8. Reproduction after a restart: a reopened writer, a class registry
    // rebuilt from code. Nothing but the landed population is read.
    let reopened = LanceCycleWriter::open(&path).await.unwrap();
    assert_eq!(reopened.head(), DatasetVersion(genesis.0 + 2));
    let classes = Admitted::new();
    let at_v1 = sealed_rows(&reopened, &[CycleId(1)]).await;
    let at_v2 = sealed_rows(&reopened, &[CycleId(1), CycleId(2)]).await;
    assert_eq!(
        reopened.sealed_image(CycleId(2)).await.unwrap().len(),
        3,
        "the second version holds only the sparse change"
    );
    assert_eq!(classes.answer(node_rows_from_le_bytes(&at_v1).unwrap()), first);
    assert_eq!(
        classes.answer(node_rows_from_le_bytes(&at_v2).unwrap()),
        speculative
    );
    // The same code binds the same behaviour: the binding digest is stable.
    assert_eq!(
        classes.method().stamp.binding(),
        Admitted::new().method().stamp.binding()
    );
}

#[test]
fn an_unregistered_schema_class_has_no_method() {
    let c = Admitted::new();
    assert_eq!(
        c.store.method_ref(UNREGISTERED, MethodId(MASKED_SUM)),
        Err(Refusal::UnknownClass(UNREGISTERED))
    );
}

#[test]
fn a_method_of_an_undeclared_behaviour_class_is_refused() {
    let mut s = BindStore::new();
    s.declare_algebra(LENS, REV, Extent::DR64_CUBE, arities())
        .unwrap();
    assert!(matches!(
        s.register(
            &Views::new(),
            CLASS,
            schema(),
            vec![masked_sum(UNDECLARED_LENS, 5)]
        ),
        Err(Refusal::UnknownAlgebra { .. })
    ));
}

#[test]
fn a_method_outside_the_schema_basis_is_refused() {
    let mut s = BindStore::new();
    s.declare_algebra(LENS, REV, Extent::DR64_CUBE, arities())
        .unwrap();
    let mut m = masked_sum(LENS, 5);
    m.effects[1] = step(LENS, 9, W_SUM, vec![Arg::Field(2), Arg::Field(1)]);
    assert!(matches!(
        s.register(&Views::new(), CLASS, schema(), vec![m]),
        Err(Refusal::FieldOutOfBasis { .. })
    ));
}

#[test]
fn an_invalid_binding_is_refused() {
    let c = Admitted::new();
    let mut wrong = c.method();
    wrong.sig_rev = SigRev(9);
    assert!(matches!(
        c.store.admit(&wrong),
        Err(Refusal::SignatureRevisionMismatch { .. })
    ));
    // A reference issued by another store, even for the same behaviour.
    let other = Admitted::new();
    assert!(matches!(
        c.store.admit(&other.method()),
        Err(Refusal::ForeignStore { .. })
    ));
}

#[test]
fn execution_without_authorization_is_refused() {
    let c = Admitted::new();
    let r = c.method();
    let plan = c.prepare_ref(&r).unwrap();
    assert!(c.store.admit(&r).is_ok(), "admission alone is not authority");
    assert_eq!(
        c.execute(&plan, &population(), &ExecPermit::default()),
        Err(ExecRefusal::NotPermitted)
    );
}

#[test]
fn a_stale_reference_is_refused() {
    let mut c = Admitted::new();
    let r = c.method();
    let plan = c.prepare_ref(&r).unwrap();
    // The position moves on: a plan captured against the old route refuses.
    c.store.retract(POSITION);
    assert!(matches!(
        c.execute(&plan, &population(), &ExecPermit { methods: vec![r] }),
        Err(ExecRefusal::RouteChanged { .. })
    ));
}

#[tokio::test(flavor = "multi_thread")]
async fn an_unsealed_version_is_unavailable() {
    let dir = tempfile::tempdir().unwrap();
    let sink = LanceCycleWriter::open(dir.path().join("p.lance").to_str().unwrap())
        .await
        .unwrap();
    assert!(sink.sealed_image(CycleId(1)).await.unwrap().is_empty());
}

#[test]
fn an_immutable_method_cannot_be_reinterpreted() {
    let (mut s, _) = classes();
    // The same classid and method identity with other behaviour.
    assert!(matches!(
        s.register(&Views::new(), CLASS, schema(), vec![masked_sum(LENS, 6)]),
        Err(Refusal::BehaviourImmutable(CLASS))
    ));
}
