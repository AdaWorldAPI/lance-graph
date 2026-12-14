//! IND-P03, the part a registered method can already express: the number of
//! distinct INDRA statements, and of distinct (statement, evidence) pairs,
//! as `KEY_RUNS` (F000 position 16) run through the R2IL binding
//! (`prepare` → `run`), not as a cube entry point.
//!
//! Fixture and oracle: the twelve raw extractions of
//! `lance-graph-xlog/tests/indra_p03_dedup.rs`, from upstream INDRA
//! `Preassembler.combine_duplicate_stmts` at gyorilab/indra `7ae3337`: six
//! unique statements, eleven surviving evidences in total.
//!
//! What this shows and what it does not (crosswalk
//! `.claude/harvest/indra-polyfill-crosswalk.md` §7):
//! - `KEY_RUNS` counts the runs of a key-ordered lane under a mask. Over the
//!   statement lane in intake order it answers 6.
//! - The pair count needs a key-ordered (statement, evidence) projection; in
//!   intake order that lane is not ordered and the method is refused, not
//!   answered wrongly. Over a stored key-ordered projection it answers 11.
//! - A registered method returns scalars only: per-statement counts and
//!   membership are not expressible here (method-result shape and grouped
//!   sink, not missing maths).

use lance_graph_contract::class_view::{ClassId, ClassView, WideFieldMask};
use lance_graph_contract::ontology::{DisplayTemplate, FieldRef};
use lance_graph_contract::set_rules::{Population, Truth};
use lance_graph_dt64::dr::{Focus, FrameRevisions, FrameStore, Guards, Scope};
use lance_graph_dt64::{
    AlgebraRef, Arg, BindStore, ClassSchema, Effect, Extent, MethodBinding, MethodId, RouteVersion,
    SchemaRev, SigRev, ValueDemand,
};
use lance_graph_mask_risc::{Foreign, LaneRef, Planes};
use lance_graph_r2il::binding::{
    prepare, run, ExecPermit, ExecRefusal, FieldLanes, Prepared, R2ilLens, Resolution,
};
use lance_graph_r2il::polyfill::{
    polyfill_arities, position_of, HARDCODED, POLYFILL, POLYFILL_LENS,
};
use lance_graph_r2il::FoldDialect;

const CLASS: u32 = 0x7F0C_0001;
const CLASS_VIEW: ClassId = 0x7F0C;
const REV: SchemaRev = SchemaRev(1);
const LENS: R2ilLens = R2ilLens {
    lens: POLYFILL_LENS,
    schema_rev: REV,
};
/// a: a selection driver (all 0), k: the key lane under test, m and s:
/// method-written fields.
const FIELDS: [&str; 4] = ["a", "k", "m", "s"];
const LANES: [Option<u16>; 4] = [Some(0), Some(1), None, None];
const FOCUS: Focus = Focus { revision: 1 };
const SCOPE: Scope = Scope { id: 1 };
const NOW: (Focus, Scope) = (FOCUS, SCOPE);
const POSITION: u16 = 3;
const REVS: FrameRevisions = FrameRevisions {
    source: 1,
    relation_map: 1,
    coordinates: 1,
};
const COUNT_KEYS: u32 = 1;

/// (statement_id, evidence_id) per raw occurrence, intake order (upstream
/// oracle output; see the module docs).
const RAW: [(u32, u32); 12] = [
    (0, 0),
    (0, 1),
    (0, 2),
    (0, 0),
    (0, 3),
    (0, 4),
    (1, 0),
    (2, 5),
    (3, 6),
    (4, 7),
    (4, 8),
    (5, 9),
];
const UPSTREAM_STATEMENTS: i64 = 6;
const UPSTREAM_EVIDENCE_TOTAL: i64 = 11;

struct Views {
    class: Vec<FieldRef>,
    lens: Vec<FieldRef>,
}

impl Views {
    fn new() -> Self {
        Self {
            class: FIELDS
                .iter()
                .map(|l| FieldRef::new(format!("lab:indra/{l}"), (*l).to_string()))
                .collect(),
            lens: POLYFILL
                .iter()
                .map(|w| FieldRef::new(format!("lab:polyfill/{}", w.aliases[0]), w.aliases[0]))
                .collect(),
        }
    }
}

impl ClassView for Views {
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

fn step(target: u8, name: &str, args: Vec<Arg>) -> Effect {
    Effect {
        target,
        algebra: AlgebraRef {
            lens: POLYFILL_LENS,
            word: position_of(name).unwrap_or_else(|| panic!("{name:?}")),
        },
        args,
    }
}

/// `m = a < 1` (every row), then `s = KEY_RUNS(m, k)`.
fn count_keys() -> MethodBinding {
    MethodBinding {
        id: MethodId(COUNT_KEYS),
        sig_rev: SigRev(1),
        name: "count_keys".to_string(),
        on: WideFieldMask::from_positions(&[0, 1]),
        when: None,
        reads: WideFieldMask::from_positions(&[0, 1]),
        effects: vec![
            step(2, "IntSLess", vec![Arg::Field(0), Arg::Const(1)]),
            step(3, "KEY_RUNS", vec![Arg::Field(2), Arg::Field(1)]),
        ],
        population: Population::Distinct,
        truth: Truth::TwoValued,
        demand: ValueDemand::Values,
    }
}

struct Registered {
    store: BindStore,
    version: RouteVersion,
    frames: FrameStore,
    plan: Prepared,
}

fn register() -> Registered {
    let views = Views::new();
    let mut store = BindStore::new();
    store
        .declare_algebra(POLYFILL_LENS, REV, Extent::DR64_CUBE, polyfill_arities())
        .unwrap();
    store
        .register(
            &views,
            CLASS,
            ClassSchema {
                schema_rev: REV,
                field_count: FIELDS.len(),
                extent: Extent::DR64_CUBE,
            },
            vec![count_keys()],
        )
        .unwrap();
    let version = store.route(POSITION, CLASS).unwrap();
    let frames = FrameStore::new(REVS);
    let method = store.method_ref(CLASS, MethodId(COUNT_KEYS)).unwrap();
    let guards = Guards {
        frame: frames.seal(),
        focus: FOCUS,
        scope: SCOPE,
    };
    let plan = prepare(
        &store,
        &views,
        LENS,
        &Resolution {
            method: &method,
            schema_rev: REV,
            route: (version, POSITION),
            guards: &guards,
        },
        &frames,
        NOW,
    )
    .expect("prepares");
    Registered {
        store,
        version,
        frames,
        plan,
    }
}

/// Run the registered method over a key lane; `s` (field 3) or the refusal.
fn count_runs(r: &Registered, keys: &[u32]) -> Result<i64, ExecRefusal> {
    let _ = r.version;
    let a = vec![0i32; keys.len()];
    let lanes = [LaneRef::I32(&a), LaneRef::U32(keys)];
    let planes = Planes {
        n_rows: keys.len(),
        masks: &[],
        lanes: &lanes,
    };
    let foreign = Foreign::NONE;
    let mut d = FoldDialect::new(&planes, &foreign);
    let receipt = run(
        &r.plan,
        &r.store,
        &r.frames,
        NOW,
        &ExecPermit {
            methods: vec![r.plan.method().clone()],
        },
        FieldLanes { lanes: &LANES },
        &mut d,
    )?;
    Ok(receipt
        .output
        .values
        .iter()
        .find(|(f, _)| *f == 3)
        .map(|(_, v)| *v)
        .expect("field 3 written"))
}

/// The (statement, evidence) key as one lane value: statement major.
fn pair_key((s, e): (u32, u32)) -> u32 {
    s * 16 + e
}

#[test]
fn key_runs_counts_the_distinct_statements_through_a_registered_method() {
    let r = register();
    let statements: Vec<u32> = RAW.iter().map(|&(s, _)| s).collect();
    assert_eq!(count_runs(&r, &statements).unwrap(), UPSTREAM_STATEMENTS);
}

/// The pair lane in intake order is not key-ordered (statement 0's evidence
/// ids run 0 1 2 0 3 4), so the method is refused rather than answered.
#[test]
fn an_unordered_pair_lane_is_refused_not_miscounted() {
    let r = register();
    let pairs: Vec<u32> = RAW.iter().map(|&p| pair_key(p)).collect();
    let err = count_runs(&r, &pairs).unwrap_err();
    assert!(format!("{err:?}").contains("LaneNotOrdered"), "{err:?}");
}

/// Over a stored key-ordered projection of the pairs the method answers the
/// upstream evidence total. The projection is the precondition, not
/// something the method computes.
#[test]
fn a_key_ordered_pair_projection_gives_the_upstream_evidence_total() {
    let r = register();
    let mut pairs: Vec<u32> = RAW.iter().map(|&p| pair_key(p)).collect();
    pairs.sort_unstable();
    assert_eq!(count_runs(&r, &pairs).unwrap(), UPSTREAM_EVIDENCE_TOTAL);
    // Anti-vacuity: the same lane counted as rows, not runs, is 12.
    assert_eq!(pairs.len(), 12);
}

/// Negative control: a permuted intake leaves the statement lane unordered;
/// the method refuses instead of reporting a run count that is not the
/// number of distinct statements.
#[test]
fn a_permuted_statement_lane_is_refused() {
    let r = register();
    let perm = [3usize, 7, 0, 10, 5, 1, 8, 11, 2, 9, 6, 4];
    let statements: Vec<u32> = perm.iter().map(|&i| RAW[i].0).collect();
    let err = count_runs(&r, &statements).unwrap_err();
    assert!(format!("{err:?}").contains("LaneNotOrdered"), "{err:?}");
}
