#![cfg(feature = "cycle-driver")]
//! W2 (EXO-586): SAP-RAP-style behaviour over the existing substrate, as a
//! bounded test-only witness.
//!
//! - **W2a** — a determination fires on the rows a cast actually touched, for
//!   the fields it actually touched, intersected with the method's trigger
//!   fields. WHEN and presence are one Quack-lowered mask-RISC program; the
//!   effect is `ndarray::simd::I32x16` arithmetic blended under that mask.
//! - **W2b** — determinations chain without anything being persisted between
//!   them; a cycle whose feed drains and a cycle whose feed never drains are told apart by
//!   an explicit pass limit.
//! - **W2c** — save validation runs on the producer side before submit,
//!   scoped per owner.
//! - **W2d** — the admitted save goes through the real `cast_on_behalf` →
//!   `collect_casts` → `CycleWriter` path. A refused owner publishes nothing,
//!   its paired phase move is never applied, and the effect conditioned on
//!   the save never runs.
//!
//! What is the test's own, and PROPOSED rather than decided:
//! - The trigger table (`TRIGGERS`), with its production home open (O-6).
//!   `MethodBinding::on` is registered as the method's reads and is never
//!   read as a trigger (EXO-573/336).
//! - Touched semantics only. A same-value write is a touch; clearing a field
//!   to absent is a touch. "Changed" is not implemented (EXO-578).
//! - A method whose reads are absent on a row does not write that row.
//! - The settle loop, the touch descriptor carried as the feed's payload
//!   (the real cast carries no write set: EXO-558/561), and the dispatch of
//!   two polyfill words (`IntMult`, `IntSub`) onto `ndarray::simd`.
//!
//! The feed and the seal path are two `BatchWriter` instances here because
//! the seal path is pinned to `BatchWriter<Vec<u8>>` with one row per owner.
//! That is the W0 PARTIAL finding, not a design.
//!
//! The oracle is a scalar `i64` row loop with its own literal trigger table,
//! guards and effects. It shares no code with the native path.
//!
//! # What this witness is NOT
//!
//! It is test-only semantic evidence. `Prepared`, `Prep`, `Touch`, `Table`
//! and `settle` are the witness's own scaffolding and are not a production
//! runtime to extract.
//!
//! **Allocation grade (#2160): NOT the native hot-path shape.** Every `run`
//! allocates its guard mask, the mask-reference and lane-reference vectors,
//! and a cloned written mask. Every `settle` pass allocates the drained
//! payload vector, one selection mask per method and one cloned row mask per
//! owner cast. `Table` is a test-local owned copy of the lanes, not the
//! borrowed resident bag of #2160. The counts are measured, not assumed:
//! `allocation_grade_the_witness_path_is_not_the_2160_shape`.
//!
//! **Settling vocabulary.** Four outcomes are kept apart:
//! - *quiescent*: the feed drained, so no further touches are pending;
//! - *budget exhausted*: the pass limit ran out with touches still pending;
//! - *valid fixed point*: a row meets the intended postcondition, checked
//!   against a closed form that shares nothing with either settle loop;
//! - *epistemic completion*: the knowledge frontier is resolved. This
//!   witness cannot establish it, and a drained feed is not evidence of it.
//!
//! **Presence is not certification.** A row whose inputs are absent, or whose
//! guard is false, keeps its old derived value. That retention is a fixture
//! policy (PROPOSED), not proof that the value is current or certifiable;
//! `presence_and_retention_are_not_certification` pins the difference.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use cognitive_shader_driver::mailbox_soa::MailboxSoA;
use lance_graph_contract::class_view::{ClassId, ClassView, WideFieldMask};
use lance_graph_contract::collapse_gate::MailboxId;
use lance_graph_contract::kanban::{ExecTarget, KanbanColumn, KanbanMove};
use lance_graph_contract::ontology::{DisplayTemplate, FieldRef};
use lance_graph_contract::scheduler::DatasetVersion;
use lance_graph_contract::set_algebra::{Cmp as SetCmp, Logic, Res, SetExpr};
use lance_graph_contract::set_rules::{Population, Truth};
use lance_graph_contract::soa_view::{MailboxSoaOwner, MailboxSoaView};
use lance_graph_dt64::dr::Extent;
use lance_graph_dt64::{
    AlgebraRef, Arg, BindStore, ClassSchema, Effect, Guard, MethodBinding, MethodId, SchemaRev,
    SigRev, ValueDemand,
};
use lance_graph_mask_risc::{
    execute_into, words_for, Foreign, LaneRef, Out, Planes, Program, Scratch, Value,
};
use lance_graph_planner::batch_writer::BatchWriter;
use lance_graph_planner::persist_sink::{
    CommitError, CommitOutcome, CycleId, DetachedCycleBatch, FrameMeta, LandedSlot, WalSink,
    WriteFailed,
};
use lance_graph_quack::{lower, Agg, Cmp, Col, Filter, Mask, Query};
use lance_graph_r2il::polyfill::{
    polyfill_arities, position_of, AliasLanguage, PolyfillView, POLYFILL_LENS,
};
use lance_graph_supervisor::cycle_driver::collect_casts;
use lance_graph_supervisor::cycle_writer::cycle_writer;
use ndarray::simd::I32x16;

// ───────────────────────────── allocation count ─────────────────────────────

/// Counts allocations made on the current thread, so parallel tests do not
/// disturb each other's counts.
struct Counting;

thread_local! {
    static ALLOCS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

// SAFETY: every call is forwarded unchanged to the system allocator; the
// counter is a const-initialized thread-local `Cell`, which never allocates,
// and `try_with` makes it a no-op during thread teardown.
unsafe impl std::alloc::GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
        // SAFETY: same contract as the caller's.
        unsafe { std::alloc::System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: std::alloc::Layout) {
        // SAFETY: `ptr` came from `System.alloc` with this layout.
        unsafe { std::alloc::System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn allocs() -> usize {
    ALLOCS.with(std::cell::Cell::get)
}

// ───────────────────────────── the class ─────────────────────────────

/// Lab-local classid: no OGAR concept is minted for it (#2318).
const CLASS: u32 = 0x7F1A_0001;
const VIEW_CLASS: ClassId = 0x7F1A;
const REV: SchemaRev = SchemaRev(1);
const FIELDS: [&str; 6] = [
    "quantity",
    "unit_price",
    "total",
    "comment",
    "discount",
    "net",
];
const Q: u8 = 0;
const P: u8 = 1;
const T: u8 = 2;
const C: u8 = 3;
const D: u8 = 4;
const N: u8 = 5;
const NF: usize = FIELDS.len();

/// `total = quantity × unit_price`, WHEN `0 ≤ q ≤ 10 000 ∧ 0 ≤ p ≤ 100 000`
/// (the bound also keeps the product inside `i32`).
const TOTAL: u32 = 1;
/// `net = total − discount`, unguarded.
const NET: u32 = 2;
/// `quantity = quantity − 1`, WHEN `net > CAP` (a cycle that converges).
const CLAMP: u32 = 3;
/// `quantity = FLIP_K − quantity`, unguarded (a cycle that never settles).
const FLIP: u32 = 4;
/// External input: a user edit. Not a registered method.
const EDIT: u32 = 0;
/// What an edit may write. Used only for preparation (structural candidates),
/// never as evidence of what a particular edit touched.
const EDIT_DECLARED: u64 = bit(Q) | bit(P) | bit(C) | bit(D);

const CAP: i32 = 100;
const FLIP_K: i32 = 9;

const fn bit(f: u8) -> u64 {
    1 << f
}

/// The test-local trigger table. NET triggers on `total` only, although it
/// also reads `discount`: a trigger is not the read set, and not ON.
const TRIGGERS: [(u32, u64); 4] = [
    (TOTAL, bit(Q) | bit(P)),
    (NET, bit(T)),
    (CLAMP, bit(N)),
    (FLIP, bit(N)),
];

struct TestView {
    class: Vec<FieldRef>,
    polyfill: PolyfillView,
}

impl TestView {
    fn new() -> TestView {
        TestView {
            class: FIELDS
                .iter()
                .map(|l| FieldRef::new(format!("lab:rap/{l}"), (*l).to_string()))
                .collect(),
            polyfill: PolyfillView::new(AliasLanguage::R2il),
        }
    }
}

impl ClassView for TestView {
    fn fields(&self, class: ClassId) -> &[FieldRef] {
        if class == VIEW_CLASS {
            &self.class
        } else {
            &[]
        }
    }
    fn lens_fields(&self, lens: u32) -> Option<&[FieldRef]> {
        self.polyfill.lens_fields(lens)
    }
    fn template(&self, _class: ClassId) -> DisplayTemplate {
        DisplayTemplate::Detail
    }
    fn dolce_category_id(&self, _class: ClassId) -> u8 {
        0
    }
}

fn step(target: u8, word: &str, args: Vec<Arg>) -> Effect {
    Effect {
        target,
        algebra: AlgebraRef {
            lens: POLYFILL_LENS,
            word: position_of(word).expect("a polyfill alias"),
        },
        args,
    }
}

fn binding(id: u32, reads: &[u8], when: Option<SetExpr>, effect: Effect) -> MethodBinding {
    MethodBinding {
        id: MethodId(id),
        sig_rev: SigRev(1),
        name: format!("rap{id}"),
        // ON is the class view (EXO-573); it is registered as the reads and
        // never consulted as a trigger.
        on: WideFieldMask::from_positions(reads),
        when: when.map(|e| Guard::new(e, Logic::TwoValued)),
        reads: WideFieldMask::from_positions(reads),
        effects: vec![effect],
        population: Population::Distinct,
        truth: Truth::TwoValued,
        demand: ValueDemand::Values,
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Set {
    /// TOTAL, NET.
    Chain,
    /// TOTAL, NET, CLAMP.
    Converging,
    /// TOTAL, NET, FLIP.
    Oscillating,
}

fn methods(set: Set) -> Vec<MethodBinding> {
    let total = binding(
        TOTAL,
        &[Q, P],
        Some(SetExpr::And(vec![
            SetExpr::i32(Q.into(), SetCmp::Ge, 0),
            SetExpr::i32(Q.into(), SetCmp::Le, 10_000),
            SetExpr::i32(P.into(), SetCmp::Ge, 0),
            SetExpr::i32(P.into(), SetCmp::Le, 100_000),
        ])),
        step(T, "IntMult", vec![Arg::Field(Q), Arg::Field(P)]),
    );
    let net = binding(
        NET,
        &[T, D],
        None,
        step(N, "IntSub", vec![Arg::Field(T), Arg::Field(D)]),
    );
    let mut out = vec![total, net];
    match set {
        Set::Chain => {}
        Set::Converging => out.push(binding(
            CLAMP,
            &[Q, N],
            Some(SetExpr::i32(N.into(), SetCmp::Gt, CAP)),
            step(Q, "IntSub", vec![Arg::Field(Q), Arg::Const(1)]),
        )),
        Set::Oscillating => out.push(binding(
            FLIP,
            &[Q],
            None,
            step(Q, "IntSub", vec![Arg::Const(FLIP_K.into()), Arg::Field(Q)]),
        )),
    }
    out
}

fn store(set: Set) -> (BindStore, TestView) {
    let view = TestView::new();
    let mut store = BindStore::new();
    store
        .declare_algebra(POLYFILL_LENS, REV, Extent::DR64_CUBE, polyfill_arities())
        .expect("the polyfill lens declares");
    store
        .register(
            &view,
            CLASS,
            ClassSchema {
                schema_rev: REV,
                field_count: NF,
                extent: Extent::DR64_CUBE,
            },
            methods(set),
        )
        .expect("the lab class registers");
    (store, view)
}

// ───────────────────────────── resident table ─────────────────────────────

/// Two owners split the rows in half; each writes only its own half.
const OWNERS: [MailboxId; 2] = [3, 5];

/// The resident lanes and their presence planes. Absent = presence 0, value
/// 0 (EXO-294).
#[derive(Clone, Debug)]
struct Table {
    n: usize,
    lane: Vec<Vec<i32>>,
    present: Vec<Vec<u64>>,
}

impl Table {
    fn owner_of(&self, row: usize) -> MailboxId {
        if row < self.n / 2 {
            OWNERS[0]
        } else {
            OWNERS[1]
        }
    }
    fn get(&self, f: u8, row: usize) -> Option<i64> {
        let p = self.present[f as usize][row / 64] >> (row % 64) & 1 == 1;
        p.then(|| i64::from(self.lane[f as usize][row]))
    }
}

fn base_value(f: u8, i: usize) -> i32 {
    let q = (i % 7) as i32 + 1;
    let p = 10 * (i % 5) as i32 + 3;
    let d = (i % 3) as i32;
    match f {
        Q => q,
        P => p,
        T => q * p,
        C => 0,
        D => d,
        N => q * p - d,
        _ => unreachable!(),
    }
}

fn table(n: usize) -> Table {
    // The owner split is at n / 2 and casts split rows by mask word, so the
    // halves must be word-aligned.
    assert_eq!(n % 128, 0, "owner halves must be word-aligned");
    Table {
        n,
        lane: (0..NF as u8)
            .map(|f| (0..n).map(|i| base_value(f, i)).collect())
            .collect(),
        present: vec![vec![u64::MAX; n / 64]; NF],
    }
}

// ───────────────────────────── the feed ─────────────────────────────

/// What one occurrence touched: the source (an edit or a method), the fields
/// it actually wrote, and the rows it wrote them on. The real cast carries
/// none of this today (EXO-558/561); here it rides the feed's payload.
#[derive(Clone, Debug)]
struct Touch {
    source: u32,
    fields: u64,
    rows: Vec<u64>,
}

/// The oracle's own record of a touch.
#[derive(Clone, Debug)]
struct OTouch {
    fields: u64,
    rows: Vec<usize>,
}

enum Write {
    Value(i32),
    Absent,
}

/// One edit, applied to both the native table and the oracle table, cast on
/// the feed once per owner whose rows it touched.
fn edit(
    nat: &mut Table,
    feed: &mut BatchWriter<Touch>,
    ora: &mut Table,
    opending: &mut Vec<OTouch>,
    field: u8,
    rows: &[usize],
    w: impl Fn(usize) -> Write,
) {
    for t in [&mut *nat, &mut *ora] {
        for &r in rows {
            match w(r) {
                Write::Value(v) => {
                    t.lane[field as usize][r] = v;
                    t.present[field as usize][r / 64] |= 1 << (r % 64);
                }
                Write::Absent => {
                    t.lane[field as usize][r] = 0;
                    t.present[field as usize][r / 64] &= !(1 << (r % 64));
                }
            }
        }
    }
    for owner in OWNERS {
        let mut mask = vec![0u64; nat.n / 64];
        for &r in rows.iter().filter(|&&r| nat.owner_of(r) == owner) {
            mask[r / 64] |= 1 << (r % 64);
        }
        if mask.iter().any(|&w| w != 0) {
            feed.cast(
                owner,
                Vec::new(),
                Touch {
                    source: EDIT,
                    fields: bit(field),
                    rows: mask,
                },
            );
        }
    }
    if !rows.is_empty() {
        opending.push(OTouch {
            fields: bit(field),
            rows: rows.to_vec(),
        });
    }
}

// ───────────────────────────── native path ─────────────────────────────

/// A wrong implementation the oracle must reject, or `None`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Fault {
    None,
    /// Union every touched field and every touched row of the pass, then
    /// select: the cycle-wide field × row product.
    CycleWideProduct,
    /// Take an edit's declared write set as what it touched.
    DeclaredForTouched,
    /// Drop rows whose written value did not change.
    SkipSameValue,
    /// Drop WHEN.
    IgnoreGuard,
    /// Drop the presence planes of the reads.
    IgnorePresence,
    /// Report budget exhaustion as quiescence.
    ExhaustionAsQuiescent,
}

/// One method, prepared once: trigger and write sets, its WHEN + presence
/// lowered to a mask-RISC program, the lanes that program reads, its scratch.
struct Prep {
    id: u32,
    trigger: u64,
    writes: u64,
    reads: Vec<u8>,
    guard_lanes: Vec<u8>,
    program: Program,
    scratch: Scratch<'static>,
    effects: Vec<Effect>,
}

/// The prepared behaviour of the class: one [`Prep`] per method in
/// registration order, and per source the candidate successors
/// `{b | W(source) ∩ T(b) ≠ ∅}`, derived once from the registered write sets.
struct Prepared {
    methods: Vec<Prep>,
    successors: BTreeMap<u32, Vec<usize>>,
    word_mult: u8,
    word_sub: u8,
}

fn trigger_of(id: u32) -> u64 {
    TRIGGERS
        .iter()
        .find(|(m, _)| *m == id)
        .map(|(_, t)| *t)
        .expect("every method has a trigger row")
}

fn mask_bits(m: &WideFieldMask) -> u64 {
    m.words().first().copied().unwrap_or(0)
}

fn guard_fields(e: &SetExpr, out: &mut Vec<u8>) {
    match e {
        SetExpr::Res(Res::I32 { lane, .. }) => {
            let f = u8::try_from(*lane).expect("a field position");
            if !out.contains(&f) {
                out.push(f);
            }
        }
        SetExpr::And(cs) | SetExpr::Or(cs) => cs.iter().for_each(|c| guard_fields(c, out)),
        SetExpr::Not(x) => guard_fields(x, out),
        other => panic!("guard shape not used by this witness: {other:?}"),
    }
}

fn to_filter(e: &SetExpr, fields: &[u8]) -> Filter {
    match e {
        SetExpr::Res(Res::I32 { lane, op, t }) => {
            let idx = fields
                .iter()
                .position(|&f| u16::from(f) == *lane)
                .expect("collected by guard_fields");
            let cmp = match op {
                SetCmp::Lt => Cmp::LtI32(*t),
                SetCmp::Le => Cmp::LeI32(*t),
                SetCmp::Gt => Cmp::GtI32(*t),
                SetCmp::Ge => Cmp::GeI32(*t),
                SetCmp::Eq => Cmp::EqI32(*t),
                SetCmp::Ne => Cmp::NeI32(*t),
            };
            Filter::Cmp(Col(idx as u16), cmp)
        }
        SetExpr::And(cs) => Filter::And(cs.iter().map(|c| to_filter(c, fields)).collect()),
        SetExpr::Or(cs) => Filter::Or(cs.iter().map(|c| to_filter(c, fields)).collect()),
        SetExpr::Not(x) => Filter::Not(Box::new(to_filter(x, fields))),
        other => panic!("guard shape not used by this witness: {other:?}"),
    }
}

/// Cold preparation. Planes of every program: `0` = selection, `1..` = the
/// presence of each read field, in `reads` order.
fn prepare(store: &BindStore, view: &TestView, n: usize, fault: Fault) -> Prepared {
    let resolved = store.resolve(view, CLASS, REV).expect("the class resolves");
    let mut methods = Vec::new();
    for m in resolved.methods {
        let reads: Vec<u8> = (0..NF as u8).filter(|&f| m.reads.has(f)).collect();
        let mut guard_lanes = Vec::new();
        let mut leaves = vec![Filter::Plane(Mask(0))];
        if fault != Fault::IgnorePresence {
            leaves.extend((0..reads.len()).map(|i| Filter::Plane(Mask(i as u16 + 1))));
        }
        if let (Some(g), false) = (&m.when, fault == Fault::IgnoreGuard) {
            guard_fields(&g.expr, &mut guard_lanes);
            leaves.push(to_filter(&g.expr, &guard_lanes));
        }
        let program = lower(&Query {
            filter: Filter::And(leaves),
            agg: Agg::Rows,
        })
        .expect("WHEN lowers");
        let scratch = Scratch::for_program(&program, n).expect("scratch");
        methods.push(Prep {
            id: m.id.0,
            trigger: trigger_of(m.id.0),
            writes: mask_bits(&m.writes()),
            reads,
            guard_lanes,
            program,
            scratch,
            effects: m.effects.clone(),
        });
    }
    let mut successors = BTreeMap::new();
    let sources: Vec<(u32, u64)> = std::iter::once((EDIT, EDIT_DECLARED))
        .chain(methods.iter().map(|p| (p.id, p.writes)))
        .collect();
    for (s, w) in sources {
        let succ: Vec<usize> = methods
            .iter()
            .enumerate()
            .filter(|(_, b)| w & b.trigger != 0)
            .map(|(i, _)| i)
            .collect();
        successors.insert(s, succ);
    }
    Prepared {
        methods,
        successors,
        word_mult: position_of("IntMult").expect("IntMult"),
        word_sub: position_of("IntSub").expect("IntSub"),
    }
}

fn operand(t: &Table, a: &Arg, base: usize) -> I32x16 {
    match a {
        Arg::Field(f) => I32x16::from_slice(&t.lane[*f as usize][base..base + 16]),
        Arg::Const(k) => I32x16::splat(i32::try_from(*k).expect("an i32 constant")),
        Arg::Present(_) => panic!("presence operands are not used by this witness"),
    }
}

/// Run one prepared method over `sel`: WHEN and presence on mask-RISC, then
/// each effect as `I32x16` arithmetic blended into the target lane under the
/// guard mask. Returns the rows it wrote.
fn run(t: &mut Table, prep: &mut Prepared, b: usize, sel: &[u64], fault: Fault) -> Vec<u64> {
    let words = t.n / 64;
    let (word_mult, word_sub) = (prep.word_mult, prep.word_sub);
    let m = &mut prep.methods[b];
    let mut guard = vec![0u64; words_for(t.n)];
    {
        let mut masks: Vec<&[u64]> = vec![sel];
        masks.extend(m.reads.iter().map(|&f| t.present[f as usize].as_slice()));
        let lanes: Vec<LaneRef<'_>> = m
            .guard_lanes
            .iter()
            .map(|&f| LaneRef::I32(&t.lane[f as usize]))
            .collect();
        let planes = Planes {
            n_rows: t.n,
            masks: &masks,
            lanes: &lanes,
        };
        execute_into(
            &m.program,
            &planes,
            &Foreign::NONE,
            &mut m.scratch,
            Out::Mask(&mut guard),
        )
        .expect("WHEN runs");
    }
    let mut written = guard.clone();
    for e in &m.effects {
        let target = e.target as usize;
        for chunk in 0..t.n / 16 {
            let bits = ((guard[chunk / 4] >> ((chunk % 4) * 16)) & 0xFFFF) as u16;
            if bits == 0 {
                continue;
            }
            let base = chunk * 16;
            let a = operand(t, &e.args[0], base);
            let c = operand(t, &e.args[1], base);
            let r = if e.algebra.word == word_mult {
                a * c
            } else if e.algebra.word == word_sub {
                a - c
            } else {
                panic!("word {} is not dispatched by this witness", e.algebra.word)
            };
            let old = I32x16::from_slice(&t.lane[target][base..base + 16]);
            let new = I32x16::mask_blend(bits, old, r);
            if fault == Fault::SkipSameValue {
                let (o, n) = (old.to_array(), new.to_array());
                for i in 0..16 {
                    let was_present = t.present[target][chunk / 4] >> ((chunk % 4) * 16 + i) & 1;
                    if bits >> i & 1 == 1 && o[i] == n[i] && was_present == 1 {
                        written[chunk / 4] &= !(1 << ((chunk % 4) * 16 + i));
                    }
                }
            }
            new.copy_to_slice(&mut t.lane[target][base..base + 16]);
            t.present[target][chunk / 4] |= u64::from(bits) << ((chunk % 4) * 16);
        }
    }
    debug_assert_eq!(written.len(), words);
    written
}

/// `(pass, method, row)` for every row a method wrote.
type Fired = Vec<(usize, u32, usize)>;

/// How a settle ended. `quiescent` means the feed drained: nothing more is
/// pending. It says nothing about whether any row reached a valid fixed
/// point, and nothing about the knowledge frontier.
#[derive(Debug, PartialEq, Eq)]
struct Settled {
    quiescent: bool,
    passes: usize,
    fired: Fired,
}

/// Drain the feed pass by pass. A pass selects, per method, the rows of every
/// cast whose touched fields meet the method's trigger, then runs the
/// selected methods in registration order; what they write is cast back on
/// the feed for the next pass, on behalf of the owner of the rows. Nothing is
/// persisted between passes.
fn settle(
    t: &mut Table,
    prep: &mut Prepared,
    feed: &mut BatchWriter<Touch>,
    budget: usize,
    fault: Fault,
) -> Settled {
    let words = t.n / 64;
    let mut fired = Vec::new();
    let mut cast_last = true;
    for pass in 0..budget {
        cast_last = false;
        let drained: Vec<Touch> = feed.drain_pending_payloads().map(|(_, p)| p).collect();
        if drained.is_empty() {
            return Settled {
                quiescent: true,
                passes: pass,
                fired,
            };
        }
        let mut sel = vec![vec![0u64; words]; prep.methods.len()];
        if fault == Fault::CycleWideProduct {
            let (mut fields, mut rows) = (0u64, vec![0u64; words]);
            for c in &drained {
                fields |= c.fields;
                rows.iter_mut().zip(&c.rows).for_each(|(r, w)| *r |= w);
            }
            for (b, m) in prep.methods.iter().enumerate() {
                if fields & m.trigger != 0 {
                    sel[b].clone_from(&rows);
                }
            }
        } else {
            for c in &drained {
                let touched = if fault == Fault::DeclaredForTouched && c.source == EDIT {
                    EDIT_DECLARED
                } else {
                    c.fields
                };
                for &b in &prep.successors[&c.source] {
                    if touched & prep.methods[b].trigger != 0 {
                        sel[b].iter_mut().zip(&c.rows).for_each(|(s, w)| *s |= w);
                    }
                }
            }
        }
        for b in 0..prep.methods.len() {
            if sel[b].iter().all(|&w| w == 0) {
                continue;
            }
            let id = prep.methods[b].id;
            let writes = prep.methods[b].writes;
            let written = run(t, prep, b, &sel[b], fault);
            for (w, &word) in written.iter().enumerate() {
                let mut x = word;
                while x != 0 {
                    fired.push((pass, id, w * 64 + x.trailing_zeros() as usize));
                    x &= x - 1;
                }
            }
            for owner in OWNERS {
                let mut rows = written.clone();
                for (w, r) in rows.iter_mut().enumerate() {
                    if t.owner_of(w * 64) != owner {
                        *r = 0;
                    }
                }
                if rows.iter().any(|&w| w != 0) {
                    cast_last = true;
                    feed.cast(
                        owner,
                        Vec::new(),
                        Touch {
                            source: id,
                            fields: writes,
                            rows,
                        },
                    );
                }
            }
        }
    }
    // The budget ran out. It quiescent only if the last pass left nothing
    // pending; the feed is not drained to find out.
    Settled {
        quiescent: !cast_last || fault == Fault::ExhaustionAsQuiescent,
        passes: budget,
        fired,
    }
}

// ───────────────────────────── the oracle ─────────────────────────────

/// One method as the oracle knows it, written out independently.
struct OMethod {
    id: u32,
    trigger: u64,
    reads: &'static [u8],
    target: u8,
    guard: fn(&dyn Fn(u8) -> i64) -> bool,
    value: fn(&dyn Fn(u8) -> i64) -> i64,
}

fn oracle_methods(set: Set) -> Vec<OMethod> {
    let mut out = vec![
        OMethod {
            id: TOTAL,
            trigger: 0b11,
            reads: &[0, 1],
            target: 2,
            guard: |v| (0..=10_000).contains(&v(0)) && (0..=100_000).contains(&v(1)),
            value: |v| v(0) * v(1),
        },
        OMethod {
            id: NET,
            trigger: 0b100,
            reads: &[2, 4],
            target: 5,
            guard: |_| true,
            value: |v| v(2) - v(4),
        },
    ];
    match set {
        Set::Chain => {}
        Set::Converging => out.push(OMethod {
            id: CLAMP,
            trigger: 0b10_0000,
            reads: &[0, 5],
            target: 0,
            guard: |v| v(5) > 100,
            value: |v| v(0) - 1,
        }),
        Set::Oscillating => out.push(OMethod {
            id: FLIP,
            trigger: 0b10_0000,
            reads: &[0],
            target: 0,
            guard: |_| true,
            value: |v| 9 - v(0),
        }),
    }
    out
}

fn oracle_settle(t: &mut Table, set: Set, pending: Vec<OTouch>, budget: usize) -> Settled {
    let ms = oracle_methods(set);
    let mut pending = pending;
    let mut fired = Vec::new();
    for pass in 0..budget {
        if pending.is_empty() {
            return Settled {
                quiescent: true,
                passes: pass,
                fired,
            };
        }
        let mut sel: Vec<Vec<bool>> = vec![vec![false; t.n]; ms.len()];
        for touch in pending.drain(..) {
            for (b, m) in ms.iter().enumerate() {
                if touch.fields & m.trigger != 0 {
                    for &r in &touch.rows {
                        sel[b][r] = true;
                    }
                }
            }
        }
        for (b, m) in ms.iter().enumerate() {
            let mut wrote = Vec::new();
            for row in 0..t.n {
                if !sel[b][row] || m.reads.iter().any(|&f| t.get(f, row).is_none()) {
                    continue;
                }
                let v = |f: u8| t.get(f, row).expect("present");
                if !(m.guard)(&v) {
                    continue;
                }
                let x = i32::try_from((m.value)(&v)).expect("the fixture stays in i32");
                t.lane[m.target as usize][row] = x;
                t.present[m.target as usize][row / 64] |= 1 << (row % 64);
                fired.push((pass, m.id, row));
                wrote.push(row);
            }
            if !wrote.is_empty() {
                pending.push(OTouch {
                    fields: 1 << m.target,
                    rows: wrote,
                });
            }
        }
    }
    Settled {
        quiescent: pending.is_empty(),
        passes: budget,
        fired,
    }
}

/// Every lane value, absent as `None`.
fn snapshot(t: &Table) -> Vec<Vec<Option<i64>>> {
    (0..NF as u8)
        .map(|f| (0..t.n).map(|r| t.get(f, r)).collect())
        .collect()
}

// ───────────────────────────── the fixture ─────────────────────────────

const ROWS: usize = 256;

/// The W2a/b edits, each chosen to separate one wrong implementation from
/// the right one:
///
/// 1. `quantity` on rows 1, 2, 3, 50 and 130 (both owners): the chain fires.
/// 2. `comment` on rows 10, 11: nothing fires, although an edit may write
///    `quantity` (separates `DeclaredForTouched` and `CycleWideProduct`).
/// 3. `quantity` on row 20 with its current value: a touch; the chain fires
///    (separates `SkipSameValue`).
/// 4. `quantity` on row 30 made absent: selected, not written (separates
///    `IgnorePresence`).
/// 5. `discount` on row 60: NET reads `discount` but triggers on `total`, so
///    nothing fires and `net` keeps its value.
/// 6. `quantity` on row 70 out of WHEN's range: selected, not written
///    (separates `IgnoreGuard`).
/// 7. `unit_price` on row 80: TOTAL fires through the other trigger field.
fn scenario(set: Set, fault: Fault, budget: usize) -> (Settled, Settled, Table, Table) {
    let (n, o, nat, ora, _) = scenario_with(set, fault, budget, false);
    (n, o, nat, ora)
}

/// Row 90 (owner 3) gets `discount = -200` and then `quantity = 5`. Its net
/// stays above the cap even at quantity 0, so CLAMP walks it to -1, where
/// TOTAL's WHEN no longer holds and the chain stops: quiescent, but not a
/// valid fixed point.
const GUARD_EXIT_ROW: usize = 90;

/// [`scenario`], optionally with the guard-exit row, also returning the table
/// as it stood when settling began.
fn scenario_with(
    set: Set,
    fault: Fault,
    budget: usize,
    guard_exit: bool,
) -> (Settled, Settled, Table, Table, Table) {
    let (store, view) = store(set);
    let mut prep = prepare(&store, &view, ROWS, fault);
    let mut nat = table(ROWS);
    let mut ora = table(ROWS);
    let mut feed: BatchWriter<Touch> = BatchWriter::new();
    let mut op = Vec::new();
    let e = |nat: &mut Table,
             feed: &mut BatchWriter<Touch>,
             ora: &mut Table,
             op: &mut Vec<OTouch>,
             f,
             rows: &[usize],
             w: &dyn Fn(usize) -> Write| { edit(nat, feed, ora, op, f, rows, w) };
    e(
        &mut nat,
        &mut feed,
        &mut ora,
        &mut op,
        Q,
        &[1, 2, 3, 50, 130],
        &|r| Write::Value((r % 4) as i32 + 9),
    );
    e(
        &mut nat,
        &mut feed,
        &mut ora,
        &mut op,
        C,
        &[10, 11],
        &|_| Write::Value(42),
    );
    let same = base_value(Q, 20);
    e(&mut nat, &mut feed, &mut ora, &mut op, Q, &[20], &|_| {
        Write::Value(same)
    });
    e(&mut nat, &mut feed, &mut ora, &mut op, Q, &[30], &|_| {
        Write::Absent
    });
    e(&mut nat, &mut feed, &mut ora, &mut op, D, &[60], &|_| {
        Write::Value(7)
    });
    e(&mut nat, &mut feed, &mut ora, &mut op, Q, &[70], &|_| {
        Write::Value(20_000)
    });
    e(&mut nat, &mut feed, &mut ora, &mut op, P, &[80], &|_| {
        Write::Value(11)
    });
    if guard_exit {
        e(
            &mut nat,
            &mut feed,
            &mut ora,
            &mut op,
            D,
            &[GUARD_EXIT_ROW],
            &|_| Write::Value(-200),
        );
        e(
            &mut nat,
            &mut feed,
            &mut ora,
            &mut op,
            Q,
            &[GUARD_EXIT_ROW],
            &|_| Write::Value(5),
        );
    }
    let before = nat.clone();
    let n = settle(&mut nat, &mut prep, &mut feed, budget, fault);
    let o = oracle_settle(&mut ora, set, op, budget);
    (n, o, nat, ora, before)
}

fn agrees(set: Set, fault: Fault, budget: usize) -> bool {
    let (n, o, nat, ora) = scenario(set, fault, budget);
    n == o && snapshot(&nat) == snapshot(&ora) && nat.lane == ora.lane && nat.present == ora.present
}

// ───────────────────────────── W2a / W2b ─────────────────────────────

/// FAILS IF: the native path differs from the oracle on any lane, presence
/// bit, fired row or pass count; the chain needs anything persisted; or a
/// row the fixture rules out fires.
#[test]
fn w2a_trigger_selection_and_determination_match_the_oracle() {
    let (n, o, nat, ora) = scenario(Set::Chain, Fault::None, 16);
    assert_eq!(n, o);
    assert_eq!(snapshot(&nat), snapshot(&ora));
    assert_eq!(nat.lane, ora.lane, "raw lanes");
    assert_eq!(nat.present, ora.present, "presence planes");
    assert!(n.quiescent);
    // pass 0: TOTAL on the edited rows; pass 1: NET on those rows; pass 2
    // drains NET's own cast, which triggers nothing; pass 3 finds the feed empty.
    assert_eq!(n.passes, 3);
    let rows_of = |m: u32| -> Vec<usize> {
        let mut v: Vec<usize> = n.fired.iter().filter(|f| f.1 == m).map(|f| f.2).collect();
        v.dedup();
        v
    };
    assert_eq!(rows_of(TOTAL), vec![1, 2, 3, 20, 50, 80, 130]);
    assert_eq!(rows_of(NET), vec![1, 2, 3, 20, 50, 80, 130]);
    // Row 60's discount moved but its net did not: NET does not trigger on it.
    assert_eq!(nat.get(N, 60), Some(i64::from(base_value(N, 60))));
    assert_eq!(nat.get(D, 60), Some(7));
    // Row 30: clearing quantity leaves a raw zero and a cleared presence bit.
    assert_eq!(nat.lane[Q as usize][30], 0);
    assert_eq!(nat.present[Q as usize][0] >> 30 & 1, 0);
    // Row 30: absent quantity, total kept; row 70: outside WHEN, total kept.
    assert_eq!(nat.get(T, 30), Some(i64::from(base_value(T, 30))));
    assert_eq!(nat.get(T, 70), Some(i64::from(base_value(T, 70))));
    // The determination itself.
    assert_eq!(nat.get(T, 2), Some(11 * i64::from(base_value(P, 2))));
    assert_eq!(nat.get(N, 2), Some(11 * i64::from(base_value(P, 2)) - 2));
}

/// FAILS IF: any wrong implementation agrees with the oracle on the fixture,
/// i.e. the fixture cannot tell it apart.
#[test]
fn w2a_every_wrong_implementation_is_rejected() {
    assert!(agrees(Set::Chain, Fault::None, 16), "the right one agrees");
    for fault in [
        Fault::CycleWideProduct,
        Fault::DeclaredForTouched,
        Fault::SkipSameValue,
        Fault::IgnoreGuard,
        Fault::IgnorePresence,
    ] {
        assert!(!agrees(Set::Chain, fault, 16), "{fault:?} went undetected");
    }
}

/// The intended end state of one row of the converging set, computed from
/// the row as settling began by a closed form that shares nothing with either
/// settle loop: the largest `q' <= q0` with `q' * p - d <= CAP`, if one with
/// `q' >= 0` exists.
#[derive(Debug, PartialEq, Eq)]
enum Intended {
    /// The postcondition holds at this quantity.
    FixedPoint(i64),
    /// No valid quantity meets the cap; the cycle can only stop by leaving
    /// TOTAL's WHEN domain.
    GuardExit,
}

fn intended(q0: i64, p: i64, d: i64) -> Intended {
    let cap = i64::from(CAP);
    if q0 * p - d <= cap {
        return Intended::FixedPoint(q0);
    }
    if p == 0 || cap + d < 0 {
        return Intended::GuardExit;
    }
    Intended::FixedPoint(q0.min((cap + d).div_euclid(p)))
}

/// Rows the converging fixture drives through the cycle, quantity and unit
/// price in TOTAL's domain.
const CYCLED_ROWS: [usize; 8] = [1, 2, 3, 20, 50, 80, GUARD_EXIT_ROW, 130];

/// FAILS IF: the settle is not quiescent or differs from the oracle; a row
/// whose intended end is a fixed point ends anywhere else; the guard-exit row
/// is reported as meeting the postcondition; or the fixture stops containing
/// both kinds of row.
#[test]
fn w2b_quiescence_is_not_a_valid_fixed_point() {
    let (n, o, nat, ora, before) = scenario_with(Set::Converging, Fault::None, 64, true);
    assert_eq!(n, o);
    assert_eq!(nat.lane, ora.lane, "raw lanes");
    assert_eq!(nat.present, ora.present, "presence planes");
    assert!(n.quiescent, "the feed drained");
    assert!(n.passes > 3, "the cycle went round: {}", n.passes);
    let (mut fixed, mut exits) = (0, 0);
    for r in CYCLED_ROWS {
        let at = |t: &Table, f| t.get(f, r).expect("present");
        let (q0, p, d) = (at(&before, Q), at(&before, P), at(&before, D));
        let (q, t, net) = (at(&nat, Q), at(&nat, T), at(&nat, N));
        match intended(q0, p, d) {
            Intended::FixedPoint(qs) => {
                fixed += 1;
                assert_eq!((q, t, net), (qs, qs * p, qs * p - d), "row {r}");
                assert!(net <= i64::from(CAP), "row {r} meets the cap");
            }
            Intended::GuardExit => {
                exits += 1;
                assert!(q < 0, "row {r} left TOTAL's domain: q = {q}");
                assert!(net > i64::from(CAP), "row {r} is NOT a valid fixed point");
            }
        }
    }
    assert_eq!((fixed, exits), (7, 1), "the fixture has both kinds of row");
    // Some rows did clamp, so the closed form is not merely the identity.
    assert!(CYCLED_ROWS
        .iter()
        .any(|&r| { nat.get(Q, r) != before.get(Q, r) && r != GUARD_EXIT_ROW }));
}

/// The derived `total` on row `r` is certifiable only if both inputs are
/// present, TOTAL's WHEN holds on them, and the stored value equals the
/// determination. Presence of `total` alone is not enough.
fn total_certifiable(t: &Table, r: usize) -> bool {
    match (t.get(Q, r), t.get(P, r), t.get(T, r)) {
        (Some(q), Some(p), Some(v)) => {
            (0..=10_000).contains(&q) && (0..=100_000).contains(&p) && v == q * p
        }
        _ => false,
    }
}

/// FAILS IF: a retained derived value counts as certifiable while its input
/// is absent or its guard is false, or a freshly determined value does not.
#[test]
fn presence_and_retention_are_not_certification() {
    let (_, _, nat, _) = scenario(Set::Chain, Fault::None, 16);
    // Retained: present, but not certifiable.
    for r in [30, 70] {
        assert!(nat.get(T, r).is_some(), "row {r} keeps its old total");
        assert!(!total_certifiable(&nat, r), "row {r} is not certifiable");
    }
    // Determined in this settle: certifiable.
    for r in [1, 2, 3, 20, 50, 80, 130] {
        assert!(total_certifiable(&nat, r), "row {r}");
    }
    // Quiescence does not certify the guard-exit row either.
    let (n, _, conv, _, _) = scenario_with(Set::Converging, Fault::None, 64, true);
    assert!(n.quiescent);
    assert!(conv.get(T, GUARD_EXIT_ROW).is_some());
    assert!(!total_certifiable(&conv, GUARD_EXIT_ROW));
}

/// FAILS IF: a cycle that never settles is reported as quiescent, by the
/// right implementation or by `ExhaustionAsQuiescent` without detection.
#[test]
fn w2b_budget_exhaustion_is_not_quiescence() {
    let (n, o, nat, ora) = scenario(Set::Oscillating, Fault::None, 20);
    assert_eq!(n, o);
    assert_eq!(snapshot(&nat), snapshot(&ora));
    assert!(!n.quiescent);
    assert_eq!(n.passes, 20);
    assert!(!agrees(Set::Oscillating, Fault::ExhaustionAsQuiescent, 20));
    // The same fault is invisible when the feed does drain: the control
    // binds only where exhaustion actually happens.
    assert!(agrees(Set::Converging, Fault::ExhaustionAsQuiescent, 64));
}

// ───────────────────────────── W2c / W2d ─────────────────────────────

/// One violation query per owner: some row of the owner has a present `net`
/// below zero. Quack-lowered, run by mask-RISC.
fn violates(t: &Table, owner: MailboxId) -> bool {
    let mut rows = vec![0u64; t.n / 64];
    for (w, r) in rows.iter_mut().enumerate() {
        if t.owner_of(w * 64) == owner {
            *r = u64::MAX;
        }
    }
    let program = lower(&Query {
        filter: Filter::And(vec![
            Filter::Plane(Mask(0)),
            Filter::Plane(Mask(1)),
            Filter::Cmp(Col(0), Cmp::LtI32(0)),
        ]),
        agg: Agg::Any,
    })
    .expect("validation lowers");
    let masks: [&[u64]; 2] = [&rows, &t.present[N as usize]];
    let lanes = [LaneRef::I32(&t.lane[N as usize])];
    let planes = Planes {
        n_rows: t.n,
        masks: &masks,
        lanes: &lanes,
    };
    let mut scratch = Scratch::for_program(&program, t.n).expect("scratch");
    match execute_into(&program, &planes, &Foreign::NONE, &mut scratch, Out::None) {
        Ok(Value::Bool(b)) => b,
        other => panic!("validation answered {other:?}"),
    }
}

/// The owner's `net` rows as the save image.
fn image(t: &Table, owner: MailboxId) -> Vec<u8> {
    (0..t.n)
        .filter(|&r| t.owner_of(r) == owner)
        .flat_map(|r| t.lane[N as usize][r].to_le_bytes())
        .collect()
}

struct KeepSink {
    head: u64,
    batches: Vec<DetachedCycleBatch>,
}

impl WalSink for KeepSink {
    async fn commit_cycle(
        &mut self,
        batch: &DetachedCycleBatch,
    ) -> Result<CommitOutcome, CommitError> {
        if batch.frame.base_version.0 != self.head {
            return Err(CommitError::Fenced {
                current_head: DatasetVersion(self.head),
            });
        }
        self.head += 1;
        let out = CommitOutcome::Committed {
            version: DatasetVersion(self.head),
            cycle: batch.frame.cycle,
            batch_hash: batch.batch_hash,
        };
        self.batches.push(batch.clone());
        Ok(out)
    }
    async fn scan_sealed(
        &self,
        _after_cycle: Option<CycleId>,
    ) -> Result<Vec<LandedSlot>, WriteFailed> {
        Ok(Vec::new())
    }
    async fn timeline(&self) -> Result<Vec<FrameMeta>, WriteFailed> {
        Ok(Vec::new())
    }
}

#[derive(Debug)]
struct Saved {
    /// What the store received, row (= owner id) → bytes.
    published: BTreeMap<u64, Vec<u8>>,
    /// Final phase per owner.
    phases: BTreeMap<MailboxId, KanbanColumn>,
    /// Owners whose save-conditioned effect ran.
    effects: Vec<MailboxId>,
    /// The bytes each validated owner cast.
    validated: BTreeMap<MailboxId, Vec<u8>>,
    /// The live rows at seal time.
    live_at_seal: Table,
}

/// Settle the chain, make owner 5's save invalid (a discount larger than its
/// total), then save every owner whose validation passes. With
/// `ignore_validation`, every owner saves. With `mutate_after_cast`, owner
/// 3's resident `net` is broken after its save was validated and cast, and
/// before the seal.
fn save(ignore_validation: bool, mutate_after_cast: bool, sink_rejects: bool) -> Saved {
    let (store, view) = store(Set::Chain);
    let mut prep = prepare(&store, &view, ROWS, Fault::None);
    let mut t = table(ROWS);
    let mut shadow = table(ROWS);
    let mut feed: BatchWriter<Touch> = BatchWriter::new();
    let mut op = Vec::new();
    edit(&mut t, &mut feed, &mut shadow, &mut op, D, &[200], |_| {
        Write::Value(1_000_000)
    });
    edit(
        &mut t,
        &mut feed,
        &mut shadow,
        &mut op,
        Q,
        &[200, 5],
        |_| Write::Value(4),
    );
    let s = settle(&mut t, &mut prep, &mut feed, 16, Fault::None);
    assert!(s.quiescent);

    let rt = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("runtime");
    rt.block_on(async move {
        // A rejecting sink fences every commit: its head is ahead of the base.
        let sink = KeepSink {
            head: u64::from(sink_rejects),
            batches: Vec::new(),
        };
        let (writer, handle) = cycle_writer(sink, DatasetVersion(0), 2);
        let effects_run = AtomicUsize::new(0);
        let producer = async {
            let mut owners: Vec<MailboxSoA<16>> = OWNERS
                .iter()
                .map(|&id| MailboxSoA::new(id, (id & 0x3F) as u8, 1.0))
                .collect();
            let mut w: BatchWriter<Vec<u8>> = BatchWriter::new();
            let mut validated = BTreeMap::new();
            for o in owners.iter_mut() {
                let id = o.mailbox_id();
                if !ignore_validation && violates(&t, id) {
                    continue; // refused: no cast, no move, no effect
                }
                let bytes = image(&t, id);
                validated.insert(id, bytes.clone());
                let mv = KanbanMove {
                    mailbox: id,
                    from: KanbanColumn::Planning,
                    to: KanbanColumn::CognitiveWork,
                    witness_chain_position: 0,
                    exec: ExecTarget::Native,
                };
                o.cast_on_behalf(&mut w, vec![mv], bytes);
            }
            if mutate_after_cast {
                t.lane[N as usize][7] = -5;
            }
            // The resident rows as they stand when the save is submitted.
            let live = t.clone();
            let c = collect_casts(&mut w, CycleId(1), 0, u64::from);
            let mut effects = Vec::new();
            if !c.slots.is_empty() {
                let mut ticket = handle.try_submit(CycleId(1), c.slots).expect("submit");
                let transitions = match ticket.wait().await {
                    Ok(sealed) => sealed.transitions,
                    Err(_) => Vec::new(),
                };
                for tr in &transitions {
                    let o = owners
                        .iter_mut()
                        .find(|o| o.mailbox_id() == tr.owner)
                        .expect("resident owner");
                    o.try_advance_phase(tr.mv.to).expect("legal step");
                    // The effect conditioned on the save: only after the seal.
                    effects_run.fetch_add(1, Ordering::SeqCst);
                    effects.push(tr.owner);
                }
            }
            drop(handle);
            let phases = owners.iter().map(|o| (o.mailbox_id(), o.phase())).collect();
            (validated, phases, effects, live)
        };
        let (exit, (validated, phases, effects, live_at_seal)) =
            tokio::join!(writer.run(), producer);
        assert_eq!(effects_run.load(Ordering::SeqCst), effects.len());
        let mut published = BTreeMap::new();
        for b in &exit.sink.batches {
            published.extend(b.image().map(|(k, v)| (k, v.to_vec())));
        }
        Saved {
            published,
            phases,
            effects,
            validated,
            live_at_seal,
        }
    })
}

/// FAILS IF: the invalid owner's save is published, its phase moves, or its
/// effect runs; or the valid owner's save is held back with it (the refusal
/// is per owner, not per cycle).
#[test]
fn w2c_w2d_a_refused_save_publishes_nothing_for_its_owner_only() {
    let s = save(false, false, false);
    assert_eq!(s.published.keys().copied().collect::<Vec<_>>(), vec![3]);
    assert_eq!(s.published[&3], s.validated[&3]);
    assert_eq!(s.phases[&3], KanbanColumn::CognitiveWork);
    assert_eq!(s.phases[&5], KanbanColumn::Planning, "no paired move");
    assert_eq!(s.effects, vec![3], "no effect for the refused save");
    assert!(violates(&s.live_at_seal, 5), "owner 5 really is invalid");
    // Negative control: the same run without validation publishes owner 5.
    let unchecked = save(true, false, false);
    assert!(unchecked.published.contains_key(&5));
    assert_eq!(unchecked.phases[&5], KanbanColumn::CognitiveWork);
}

/// FINDING (validation currency, PARTIAL): owner 3 is validated and cast,
/// then its resident `net` goes negative before the seal. The store receives
/// the validated bytes ONLY because the seal path publishes the cast-time
/// copy (the W0 finding, EXO-584), not the live row. That is a property of
/// today's copy, not of validation.
///
/// Kept as a falsifier for EXO-558/561: a descriptor-native writer that
/// resolves the live row at flush would publish `live_at_seal`, an image this
/// validation never admitted. Descriptor resolution must not authorize later
/// unvalidated values; it has to revalidate at flush or pin the validated
/// version. When that writer lands, this test should be re-pointed at it and
/// must go red for the unguarded form.
///
/// FAILS IF: the published image is the live row rather than the validated
/// one, or the live row is in fact still valid.
#[test]
fn finding_validation_holds_only_because_the_image_is_the_cast_time_copy() {
    let s = save(false, true, false);
    assert_eq!(s.published[&3], s.validated[&3]);
    assert_ne!(image(&s.live_at_seal, 3), s.validated[&3]);
    assert!(violates(&s.live_at_seal, 3));
}

// ───────────────────────────── costs ─────────────────────────────

fn rng(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

/// Release-only cost report (`--ignored --nocapture`). Reported, not gates.
#[test]
#[ignore = "cost report: run with --release -- --ignored --nocapture"]
fn cost_report() {
    const BIG: usize = 65_536;
    const CASTS: usize = 4_096;
    let (store, view) = store(Set::Chain);
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let casts: Vec<(u32, u64, Vec<u64>)> = (0..CASTS)
        .map(|_| {
            // Only pairs the feed can emit: a source touches its own write set.
            let src = [EDIT, TOTAL, NET][(rng(&mut seed) % 3) as usize];
            let f = match src {
                EDIT => [Q, P, C, D][(rng(&mut seed) % 4) as usize],
                TOTAL => T,
                _ => N,
            };
            // A population inside one owner's half.
            let mut rows = vec![0u64; BIG / 64];
            let half = (rng(&mut seed) % 2) as usize * (BIG / 128);
            for _ in 0..4 {
                rows[half + (rng(&mut seed) as usize % (BIG / 128))] |= rng(&mut seed);
            }
            (src, bit(f), rows)
        })
        .collect();

    // Cold preparation, once.
    let t0 = Instant::now();
    let mut prep = prepare(&store, &view, BIG, Fault::None);
    let cold = t0.elapsed();

    // Reactive: per cast, resolve the class, derive each method's writes and
    // trigger, and scan every method.
    let t0 = Instant::now();
    let mut hits_r = 0usize;
    for (_, fields, _) in &casts {
        let fields = *fields;
        let r = store.resolve(&view, CLASS, REV).expect("resolves");
        for m in r.methods {
            let _w = m.writes();
            if fields & trigger_of(m.id.0) != 0 {
                hits_r += 1;
            }
        }
    }
    let reactive = t0.elapsed();

    // Prepared: the source's successor list and one AND per candidate.
    let t0 = Instant::now();
    let mut hits_p = 0usize;
    for (src, fields, _) in &casts {
        let fields = *fields;
        for &b in &prep.successors[src] {
            if fields & prep.methods[b].trigger != 0 {
                hits_p += 1;
            }
        }
    }
    let prepared = t0.elapsed();
    // Both arms select the same (method, population) pairs for every cast,
    // not merely the same number of candidates.
    assert_eq!(hits_p, hits_r);
    let r = store.resolve(&view, CLASS, REV).expect("resolves");
    for (src, fields, rows) in &casts {
        let reactive: Vec<(u32, &[u64])> = r
            .methods
            .iter()
            .filter(|m| fields & trigger_of(m.id.0) != 0)
            .map(|m| (m.id.0, rows.as_slice()))
            .collect();
        let prepared: Vec<(u32, &[u64])> = prep.successors[src]
            .iter()
            .filter(|&&b| fields & prep.methods[b].trigger != 0)
            .map(|&b| (prep.methods[b].id, rows.as_slice()))
            .collect();
        assert_eq!(reactive, prepared, "cast ({src}, {fields:#b})");
    }

    // Determination over every row: WHEN on mask-RISC, effect on I32x16.
    let total = prep
        .methods
        .iter()
        .position(|m| m.id == TOTAL)
        .expect("TOTAL is prepared");
    let mut t = table(BIG);
    t.lane[T as usize].fill(i32::MIN);
    let sel = vec![u64::MAX; BIG / 64];
    let t0 = Instant::now();
    let written = run(&mut t, &mut prep, total, &sel, Fault::None);
    let native = t0.elapsed();
    assert_eq!(
        written
            .iter()
            .map(|w| w.count_ones() as usize)
            .sum::<usize>(),
        BIG
    );

    // Scalar reference over the same rows.
    let mut u = table(BIG);
    u.lane[T as usize].fill(i32::MIN);
    let t0 = Instant::now();
    for r in 0..BIG {
        let (q, p) = (u.lane[0][r], u.lane[1][r]);
        if (0..=10_000).contains(&q) && (0..=100_000).contains(&p) {
            u.lane[2][r] = q * p;
        }
    }
    let scalar = t0.elapsed();
    assert_eq!(t.lane[2], u.lane[2]);
    assert!(
        t.lane[2].iter().all(|&v| v != i32::MIN),
        "TOTAL wrote every row"
    );

    println!("W2 cost report (reported, not gates)");
    println!(
        "  cold preparation (2 methods, lowering + scratch): {:.1} µs",
        cold.as_nanos() as f64 / 1e3
    );
    println!(
        "  reactive selection: {:.1} ns/cast ({hits_r} candidate hits)",
        reactive.as_nanos() as f64 / CASTS as f64
    );
    println!(
        "  prepared selection: {:.1} ns/cast ({hits_p} candidate hits)",
        prepared.as_nanos() as f64 / CASTS as f64
    );
    let saved = (reactive.as_nanos() as f64 - prepared.as_nanos() as f64) / CASTS as f64;
    println!(
        "  amortization: preparation pays back after {:.0} casts; over {CASTS} casts prepared costs {:.1} ns/cast including preparation",
        cold.as_nanos() as f64 / saved,
        (cold.as_nanos() + prepared.as_nanos()) as f64 / CASTS as f64
    );
    println!(
        "  TOTAL determination, {BIG} rows: native {:.2} ns/row, scalar {:.2} ns/row",
        native.as_nanos() as f64 / BIG as f64,
        scalar.as_nanos() as f64 / BIG as f64
    );
}

/// FAILS IF: a settle whose last budgeted pass empties the feed is reported
/// as not quiescent, by either implementation.
#[test]
fn w2b_the_last_budgeted_pass_can_quiesce() {
    let (n, o, nat, ora) = scenario(Set::Chain, Fault::None, 3);
    assert_eq!(n, o);
    assert_eq!(snapshot(&nat), snapshot(&ora));
    assert!(n.quiescent);
    assert_eq!(n.passes, 3);
    // One pass short is still exhaustion: NET's touch is pending.
    let (n2, o2, _, _) = scenario(Set::Chain, Fault::None, 2);
    assert_eq!(n2, o2);
    assert!(!n2.quiescent);
}

/// FAILS IF: the save-conditioned effect or the phase move runs for an
/// admitted save the store then rejects.
#[test]
fn w2d_a_rejected_seal_runs_no_effect_and_moves_no_phase() {
    let s = save(false, false, true);
    assert!(
        s.validated.contains_key(&3),
        "owner 3 was admitted and cast"
    );
    assert!(s.published.is_empty());
    assert!(s.effects.is_empty());
    assert_eq!(s.phases[&3], KanbanColumn::Planning);
}

/// FAILS IF: the witness's `run` or `settle` path stops allocating, at which
/// point the grade in the module doc is stale and must be re-measured, not
/// assumed. It pins the honest grade: this path is not #2160-shaped.
#[test]
fn allocation_grade_the_witness_path_is_not_the_2160_shape() {
    let (store, view) = store(Set::Chain);
    let mut prep = prepare(&store, &view, ROWS, Fault::None);
    let mut t = table(ROWS);
    let sel = vec![u64::MAX; ROWS / 64];
    let a0 = allocs();
    let _ = run(&mut t, &mut prep, 0, &sel, Fault::None);
    let per_run = allocs() - a0;
    // guard mask, mask references, lane references, written clone.
    assert!(per_run >= 4, "run allocated {per_run} times");

    let mut feed: BatchWriter<Touch> = BatchWriter::new();
    let mut rows = vec![0u64; ROWS / 64];
    rows[0] = 0b1110;
    feed.cast(
        OWNERS[0],
        Vec::new(),
        Touch {
            source: EDIT,
            fields: bit(Q),
            rows,
        },
    );
    let a0 = allocs();
    let s = settle(&mut t, &mut prep, &mut feed, 16, Fault::None);
    let per_settle = allocs() - a0;
    assert!(s.quiescent);
    assert!(
        per_settle > s.passes,
        "settle allocated {per_settle} times over {} passes",
        s.passes
    );
    println!(
        "allocation grade: run {per_run}, settle {per_settle} over {} passes",
        s.passes
    );
}
