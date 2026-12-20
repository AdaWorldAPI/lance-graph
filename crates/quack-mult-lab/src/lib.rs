//! QUACK-01 witness lab: resident selection, witness cardinality and bag
//! multiplicity over ONE resident `Cube`, measured against the dense
//! multiplicity table and against two independent oracles.
//!
//! Source pins (read and exercised at these revisions):
//!
//! - lance-graph `main` = `d4017f0650c3ebb454e46f6a7d82456ec96904b0`
//!   (the revision the QUACK-01 brief cites for `lower_sel`, `mults` and the
//!   free-column refusal).
//! - ndarray `master` = `0a24b1f49bc4df83799cfc7c98689fa45c0ad743`
//!   (`simd_presence`, `lut9`, `sum_i32_at` / `count_gt_i32_at`).
//! - DuckDB is the semantic oracle through `tests/duckdb/oracle.py`
//!   (expected values generated, never hand-edited).
//!
//! # The three answers (brief §11)
//!
//! For `R(a,b)`, `S(b,y)` and a demanded pair `(a, y)`:
//!
//! | answer | definition | existing carrier |
//! |---|---|---|
//! | Boolean support | `∃b: R(a,b) ∧ S(b,y)` | `Cube::support` — two `ScatterOrU32` programs + `mask_and` |
//! | witness cardinality | `|{b : R(a,b) ∧ S(b,y)}|` (distinct intermediates) | `popcount` of that same mask |
//! | bag multiplicity | `Σ_b M_R(a,b)·M_S(b,y)` | guarded `GroupReduce Count` per side + checked dot (`Cube::join_size` over two bound sides) |
//!
//! The brief's fixture: `R = {(1,7),(1,7),(1,8),(2,7)}`,
//! `S = {(7,3),(7,3),(7,4),(8,3)}`, demanded `(a=1, y=3)`:
//! support `true`, witnesses `2` (b ∈ {7, 8}), multiplicity `5`
//! (2·2 + 1·1). All three come from the same resident lanes and live
//! planes; no relation is copied and no witness row is built.
//!
//! # The dense table is a cache, not a necessity
//!
//! `Cube::mults` (cube.rs `mults()`) materializes `n²` `i64` counts at the
//! law address `x·n + y` — 8 B per cell, so 524,288 B at `n = 256` — and
//! refuses a tiled cube (`CubeRefusal::Tiled`), which is the brief's
//! "free-column refusal at 257 positions". It is consulted only by
//! `restricted_degrees`, i.e. only when a side's FREE column is restricted
//! by a stored SET. A restriction by a single VALUE (`Cube::bind`) takes
//! the guarded-program path and never builds the table. This lab measures
//! both arms answering the same question and shows:
//!
//! - the per-pair question `M(a, y)` needs no `n²` table at any `n`;
//! - the set-restricted question `M(A, Y) = Σ_{a∈A, y∈Y} M(a, y)` is the
//!   only consumer of the table, and even it can be answered by `|A| + |Y|`
//!   guarded programs (or one program per side under an `IN` guard) — the
//!   table is an amortization choice, not a mathematical requirement;
//! - past 256 coordinates the table arm REFUSES while the guarded arm still
//!   answers, so the guarded arm is strictly more general.
//!
//! # What a mask cannot carry (brief §3, kept honest)
//!
//! A presence plane is membership in row order. It does NOT carry a
//! permutation, a repetition or a foreign key. `tests/mask_vs_bag.rs`
//! demonstrates the exact boundary: a bag of positions folded twice
//! (`execute_sel`) against a mask that folds once, and a permutation that
//! no mask can express. This is the standing R1/D-DR-SELECT-K-SV ruling
//! exercised, not re-decided.
//!
//! # Absence is not zero is not NULL is not the reserved state
//!
//! `tests/absence.rs` keeps four distinctions apart, each with its own
//! existing carrier:
//!
//! - ABSENT: no presence bit (`Filter::Plane`, `Cube`'s `live` plane);
//! - PRESENT-ZERO: presence bit set, value `0` — `COUNT(*)` counts it,
//!   `SUM` adds nothing, and the two answers differ;
//! - SQL NULL: a validity plane beside the value, three-valued through
//!   `Filter::sql_where` (Kleene); NULL is not absent (the row exists) and
//!   not zero (it fails `x = 0` UNKNOWN-side);
//! - Codec9 RESERVED: in the 9-bit sign-magnitude lanes a lane is present
//!   iff `(P | M) != 0` — so absence is derivable from the encoding and
//!   `(P=1, M=0)` is a present numerical zero. The reserved 512th state is
//!   a domain sentinel, never silently IEEE NaN: it simply never occurs in
//!   a canonical lane, which `ndarray::simd::lut9`'s contract
//!   (`table[0] == 0`, presence tracking) preserves.
//!
//! # Ownership
//!
//! This crate owns nothing. It borrows `Cube`, `MapTable`, `Planes` and
//! `ndarray::simd` words; its oracles are scalar enumeration (in-crate) and
//! DuckDB (generated fixture). No new store, executor, index or selection
//! type is introduced.

use lance_graph_dt64::dr::{LocalMap, MapTable, Width};
use lance_graph_xlog::cube::{Cube, CubeRefusal, View};

/// The brief's fixture relation R(a, b) — duplicates intentional.
pub const R_FIXTURE: [(u32, u32); 4] = [(1, 7), (1, 7), (1, 8), (2, 7)];
/// The brief's fixture relation S(b, y) — duplicates intentional.
pub const S_FIXTURE: [(u32, u32); 4] = [(7, 3), (7, 3), (7, 4), (8, 3)];

/// The three answers a demanded pair `(a, y)` has over two relations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThreeAnswers {
    /// `∃b: R(a,b) ∧ S(b,y)` — Boolean semiring.
    pub support: bool,
    /// `|{b : R(a,b) ∧ S(b,y)}|` — distinct intermediate witnesses.
    pub witnesses: u64,
    /// `Σ_b M_R(a,b)·M_S(b,y)` — bag multiplicity.
    pub multiplicity: i128,
}

/// Scalar oracle: enumerate matching rows. The witness may materialize; the
/// executor under test never does.
pub fn scalar_three(r: &[(u32, u32)], s: &[(u32, u32)], a: u32, y: u32) -> ThreeAnswers {
    let mut witnesses: Vec<u32> = Vec::new();
    let mut multiplicity: u128 = 0;
    // Distinct b present on both sides of the demanded pair.
    let br: Vec<u32> = r
        .iter()
        .filter(|&&(ra, _)| ra == a)
        .map(|&(_, rb)| rb)
        .collect();
    let bs: Vec<u32> = s
        .iter()
        .filter(|&&(_, sy)| sy == y)
        .map(|&(sb, _)| sb)
        .collect();
    for &b in &br {
        if bs.contains(&b) && !witnesses.contains(&b) {
            witnesses.push(b);
        }
    }
    // Bag multiplicity: count products per shared b.
    for &b in &witnesses {
        let cr = br.iter().filter(|&&x| x == b).count() as u128;
        let cs = bs.iter().filter(|&&x| x == b).count() as u128;
        multiplicity += cr * cs;
    }
    ThreeAnswers {
        support: !witnesses.is_empty(),
        witnesses: witnesses.len() as u64,
        multiplicity: i128::try_from(multiplicity).expect("fixture scale"),
    }
}

/// One map over every id of every relation (the test intake shape, shared
/// coordinates; `Width` chosen by the caller to probe tile boundaries).
pub fn table_over(width: Width, tile: u32, rels: &[&[(u32, u32)]]) -> MapTable {
    let mut all: Vec<u64> = rels
        .iter()
        .flat_map(|r| r.iter().flat_map(|&(a, b)| [u64::from(a), u64::from(b)]))
        .collect();
    all.sort_unstable();
    all.dedup();
    let mut t = MapTable::new(1, 1);
    t.advance(
        1,
        1,
        vec![(tile, Some(LocalMap::prepare(width, &all).unwrap()))],
    );
    t
}

/// The resident arms, all over one `Cube` and one shared `MapTable`.
///
/// Every function takes the cube by `&mut` only because `Cube`'s lazy
/// derived reads (`effective`, `planes`, `mults`) are `OnceCell`s behind
/// interior mutability of the view nodes; no arm writes a relation.
pub struct Resident<'t> {
    /// The shared coordinate authority.
    pub table: &'t MapTable,
    /// The resident relations.
    pub cube: Cube,
    rel_r: u32,
    rel_s: u32,
}

impl<'t> Resident<'t> {
    /// Build a cube holding exactly relations `R` (id 0) and `S` (id 1).
    pub fn new(table: &'t MapTable, tile: u32, r: &[(u32, u32)], s: &[(u32, u32)]) -> Self {
        let rels: [&[(u32, u32)]; 2] = [r, s];
        let cube = Cube::new(table, &table.seal(), tile, &rels).unwrap();
        Resident {
            table,
            cube,
            rel_r: 0,
            rel_s: 1,
        }
    }

    /// `R ⋈ S` on `R.b = S.b`, left bound to `a`, right bound to `y`.
    /// Composing the view runs nothing; the terminals below do the work.
    fn join_av(&mut self, a: u32, y: u32) -> View {
        let l = self.cube.scan(self.rel_r).unwrap();
        let l = self.cube.bind(self.table, l, 0, a).unwrap();
        let r = self.cube.scan(self.rel_s).unwrap();
        let r = self.cube.bind(self.table, r, 1, y).unwrap();
        self.cube.join(l, 1, r, 0).unwrap()
    }

    /// Support mask over the shared join coordinates, plus its popcount
    /// (the distinct intermediate witnesses).
    pub fn support_mask(&mut self, a: u32, y: u32) -> (Vec<u64>, u64) {
        let j = self.join_av(a, y);
        let mask = self.cube.support(self.table, j).unwrap();
        let count = mask.iter().map(|w| w.count_ones() as u64).sum();
        (mask, count)
    }

    /// Bag multiplicity of `(a, y)` through the guarded degree programs:
    /// `Σ_b deg_R^a(b)·deg_S^y(b)` as a checked `i128` dot. Two
    /// `GroupReduce Count` programs, two `O(n)` sinks, no `n²` table.
    pub fn multiplicity_guarded(&mut self, a: u32, y: u32) -> i128 {
        let j = self.join_av(a, y);
        self.cube.join_size(self.table, j).unwrap()
    }

    /// Per-join-value bag counts: `deg_R^a(b)·deg_S^y(b)` per position `b`.
    pub fn bag_per_witness(&mut self, a: u32, y: u32) -> Vec<i64> {
        let j = self.join_av(a, y);
        self.cube.bag_count(self.table, j).unwrap()
    }

    /// The same multiplicity through the SET-restricted path, which is the
    /// one consumer of the dense `n²` `mults` table. Singleton sets `{a}`,
    /// `{y}` make the answers directly comparable; the arm exists to
    /// measure the table, and past 256 coordinates to watch it refuse.
    pub fn multiplicity_via_dense(&mut self, a: u32, y: u32) -> Result<i128, CubeRefusal> {
        // An id the shared map does not hold restricts to the empty set:
        // the multiplicity is 0, exactly as `Cube::bind` maps an unmapped
        // value to no rows.
        let set_a = match self.cube.add_set(self.table, &[a]) {
            Ok(s) => s,
            Err(CubeRefusal::Domain(_)) => return Ok(0),
            Err(e) => return Err(e),
        };
        let set_y = match self.cube.add_set(self.table, &[y]) {
            Ok(s) => s,
            Err(CubeRefusal::Domain(_)) => return Ok(0),
            Err(e) => return Err(e),
        };
        let l = self.cube.scan(self.rel_r)?;
        let l = self.cube.restrict(l, 0, set_a)?;
        let r = self.cube.scan(self.rel_s)?;
        let r = self.cube.restrict(r, 1, set_y)?;
        let j = self.cube.join(l, 1, r, 0)?;
        self.cube.join_size(self.table, j)
    }

    /// All three answers of a demanded pair, from the same resident lanes.
    pub fn three(&mut self, a: u32, y: u32) -> ThreeAnswers {
        let (_, witnesses) = self.support_mask(a, y);
        ThreeAnswers {
            support: witnesses > 0,
            witnesses,
            multiplicity: self.multiplicity_guarded(a, y),
        }
    }
}

/// Multiset semantics over sorted bags, the scalar oracle for the SQL set
/// operations of brief §7 (`UNION ALL` / `INTERSECT ALL` / `EXCEPT ALL`).
pub mod bag {
    /// UNION ALL: multiplicity addition.
    pub fn union_all(a: &[u32], b: &[u32]) -> Vec<u32> {
        let mut out = a.to_vec();
        out.extend_from_slice(b);
        out.sort_unstable();
        out
    }

    /// INTERSECT ALL: minimum multiplicity per value.
    pub fn intersect_all(a: &[u32], b: &[u32]) -> Vec<u32> {
        merge(a, b, |x, y| x.min(y))
    }

    /// EXCEPT ALL: truncated multiplicity subtraction.
    pub fn except_all(a: &[u32], b: &[u32]) -> Vec<u32> {
        merge(a, b, |x, y| x.saturating_sub(y))
    }

    fn merge(a: &[u32], b: &[u32], f: impl Fn(u32, u32) -> u32) -> Vec<u32> {
        let mut out = Vec::new();
        let (mut i, mut j) = (0, 0);
        while i < a.len() || j < b.len() {
            let v = match (a.get(i), b.get(j)) {
                (Some(&x), Some(&y)) => x.min(y),
                (Some(&x), None) => x,
                (None, Some(&y)) => y,
                (None, None) => unreachable!(),
            };
            let ca = a[i..].iter().take_while(|&&x| x == v).count() as u32;
            let cb = b[j..].iter().take_while(|&&x| x == v).count() as u32;
            i += ca as usize;
            j += cb as usize;
            out.extend(std::iter::repeat_n(v, f(ca, cb) as usize));
        }
        out
    }
}

/// Byte accounting for the representations this lab compares, so a test can
/// assert the ledger instead of trusting a narrative.
pub mod bytes {
    /// A packed presence/membership plane over `n` positions.
    pub const fn mask(n: usize) -> usize {
        n.div_ceil(64) * 8
    }
    /// A position list (DuckDB `SelectionVector` shape) of `k` entries.
    pub const fn positions(k: usize) -> usize {
        k * 4
    }
    /// Two `O(n)` degree sinks (`i64` per coordinate, one per side).
    pub const fn degree_sinks(n: usize) -> usize {
        2 * n * 8
    }
    /// The dense law-address multiplicity table: `n²` `i64` counts.
    pub const fn dense_mults(n: usize) -> usize {
        n * n * 8
    }
}

/// Deterministic pseudo-random fixture generator (splitmix64; no external
/// crate, no wall clock, so the differential is reproducible byte for byte).
pub struct Gen(u64);

impl Gen {
    /// Seed it.
    pub fn new(seed: u64) -> Self {
        Gen(seed)
    }
    /// Next value below `m` (m > 0).
    pub fn below(&mut self, m: u32) -> u32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) % u64::from(m)) as u32
    }
    /// A bag relation over coordinates `0..domain` with `rows` rows;
    /// `dup_permille` steers how often the previous row is repeated.
    pub fn relation(&mut self, domain: u32, rows: usize, dup_permille: u32) -> Vec<(u32, u32)> {
        let mut out = Vec::with_capacity(rows);
        for i in 0..rows {
            if i > 0 && self.below(1000) < dup_permille {
                out.push(out[i - 1]);
            } else {
                out.push((self.below(domain), self.below(domain)));
            }
        }
        out
    }
}

// ─── QUACK-02: free-column set restriction without the dense table ──────────
//
// `Cube::restricted_degrees` answers "rows per join coordinate, with the
// free column restricted to a stored SET" from the dense `n²` `mults`
// table — the only consumer of that table, and the reason a tiled cube
// refuses (`CubeRefusal::Tiled`). QUACK-02's candidate: the same answer
// from ONE guarded grouped-count program per side, where the guard is
// `free_col IN (members of the set)`.
//
// Why this is lawful where a gather is not (ADMISSION B: no lane value is
// ever a read address):
//
// - the set's members are enumerated from the RESIDENT coordinate mask —
//   reading the operand (the set), never indexing anything by a lane value;
// - the lowered guard is a chain of `Pred::EqU32` comparisons against
//   CONSTANTS (`Filter::in_u32` is exactly that OR-chain, gated and
//   word-skipping like any other predicate);
// - the group key is a WRITE address (`GroupReduce` scatters by key),
//   exactly as in the unrestricted degree program.
//
// The guard rides the same live plane and the same lanes the dense arm
// reads; the sink is `O(n)` per side; nothing `O(n²)` exists at any point.

use lance_graph_contract::class_view::{ClassId, ClassView, WideFieldMask};
use lance_graph_contract::ontology::{DisplayTemplate, FieldRef};
use lance_graph_dt64::dr::{Frame, Scope};
use lance_graph_dt64::{
    BasisDigest, BindStore, ClassSchema, Extent, LaneRefusal, LaneRequest, RouteAt, SchemaRev,
};
use lance_graph_mask_risc::{execute_into, Foreign, LaneRef, Out, Planes, Scratch};
use lance_graph_quack::{lower, Agg, Col, Filter, GroupAddr, GroupAgg, Mask, Query};
use lance_graph_xlog::cube::CubeLanes;

/// The members of a resident set mask, as coordinates. Reading a mask's
/// set bits is operand access, never a value-as-address gather.
pub fn set_members(set: &[u64], n: usize) -> Vec<u32> {
    let mut out = Vec::new();
    for (i, &w) in set.iter().enumerate() {
        let mut w = w;
        while w != 0 {
            let b = w.trailing_zeros() as usize;
            let p = i * 64 + b;
            if p < n {
                out.push(p as u32);
            }
            w &= w - 1;
        }
    }
    out
}

/// A lab lane socket over `CubeLanes` (the lend.rs recipe, reused): one
/// class, two fields (x = col 0, y = col 1), one reader scope. The socket
/// owns nothing; it registers and routes once, then lends per relation.
pub struct Socket {
    /// The binding store the class is registered in.
    pub store: BindStore,
    view: RelView,
    route: RouteAt,
    /// The class id and schema revision the relations are lent under.
    pub class: u32,
    /// See `class`.
    pub rev: SchemaRev,
    /// The reader scope every borrow is checked against.
    pub scope: Scope,
    /// Field positions of col 0 and col 1 in the basis.
    pub fields: [u8; 2],
}

struct RelView {
    class: u32,
    basis: Vec<FieldRef>,
}

impl ClassView for RelView {
    fn fields(&self, class: ClassId) -> &[FieldRef] {
        if class == lance_graph_dt64::view_class(self.class) {
            &self.basis
        } else {
            &[]
        }
    }
    fn template(&self, _class: ClassId) -> DisplayTemplate {
        DisplayTemplate::Card
    }
    fn dolce_category_id(&self, _class: ClassId) -> u8 {
        0
    }
}

impl Socket {
    /// One registered class with a two-field basis (`y` at position 0,
    /// `x` at position 1 — the socket must map by predicate, and the tests
    /// prove it does), routed at `position`.
    pub fn new(class: u32, position: u16, scope: Scope) -> Self {
        let view = RelView {
            class,
            basis: vec![
                FieldRef::new("urn:quack02/y", "y"),
                FieldRef::new("urn:quack02/x", "x"),
            ],
        };
        let rev = SchemaRev(1);
        let mut store = BindStore::new();
        store
            .register(
                &view,
                class,
                ClassSchema {
                    schema_rev: rev,
                    field_count: 2,
                    extent: Extent::DR64_CUBE,
                },
                Vec::new(),
            )
            .expect("register");
        let version = store.route(position, class).expect("route");
        Socket {
            store,
            view,
            route: RouteAt { position, version },
            class,
            rev,
            scope,
            fields: [1, 0],
        }
    }

    /// The basis witness of this socket's view.
    pub fn basis(&self) -> BasisDigest {
        BasisDigest::registered(&self.view, self.class, self.rev).expect("basis")
    }

    /// Lend relation `rel`'s lanes as `(x, y, live)` under `frame`,
    /// admitted through the full `LaneBinding` check.
    pub fn lent<'s>(
        &self,
        source: &'s CubeLanes<'s>,
        table: &MapTable,
        frame: &Frame,
    ) -> Result<LentLanes<'s>, LaneRefusal> {
        let binding = self.store.bind_lanes(
            &self.view,
            table.frames(),
            source,
            LaneRequest {
                route: self.route,
                rev: self.rev,
                fields: &WideFieldMask::from_positions(&[0, 1]),
                frame,
                scope: self.scope,
                selection: source.space(),
            },
        )?;
        let (mut x, mut y, mut live) = (None, None, None);
        for item in binding.borrow_all_present(&self.store, &self.view, table.frames(), source)? {
            let (field, lane, plane) = item?;
            let LaneRef::U32(values) = lane else {
                panic!("a relation lane is u32")
            };
            if field == 0 {
                y = Some(values);
            } else {
                x = Some(values);
            }
            live = Some(plane);
        }
        Ok((x.unwrap(), y.unwrap(), live.unwrap()))
    }
}

/// Rows per join coordinate of one side, with the free column restricted
/// to `members` (coordinates of a resident set) or to one `bound` value —
/// ONE guarded `GroupReduce Count` program over the borrowed lanes. This
/// is the QUACK-02 candidate arm: no `n²` table, no gather, no per-value
/// programs. `n` is the cube's coordinate count (the sink size).
///
/// The query shape `guarded_degrees` lowers and executes, extracted so the
/// structural ADMISSION B test (`tests/free_column.rs`) inspects EXACTLY the
/// program the execution path runs — not a separately constructed lookalike.
/// `None` for an empty set: `x IN ()` is refused at lowering (it is an
/// empty OR), and its degrees are identically zero.
pub fn guarded_count_query(join_col: u8, free: &FreeRestriction) -> Option<Query> {
    let free_col = 1 - join_col;
    let guard = match free {
        FreeRestriction::Any => Filter::plane(Mask(0)),
        FreeRestriction::Value(v) => Filter::and([
            Filter::plane(Mask(0)),
            Filter::cmp(Col(u16::from(free_col)), lance_graph_quack::Cmp::EqU32(*v)),
        ]),
        FreeRestriction::Set(members) => {
            if members.is_empty() {
                return None;
            }
            Filter::and([
                Filter::plane(Mask(0)),
                Filter::in_u32(Col(u16::from(free_col)), members.iter().copied()),
            ])
        }
    };
    Some(Query {
        filter: guard,
        agg: Agg::GroupReduce {
            key: GroupAddr::Local(Col(u16::from(join_col))),
            agg: GroupAgg::Count,
        },
    })
}

/// Rows per join coordinate of one side, with the free column restricted
/// per `free` — ONE guarded `GroupReduce Count` program over the borrowed
/// lanes. The returned vector is indexed by COORDINATE, matching
/// `Cube::column_counts` / `Cube::degrees` positionally.
pub fn guarded_degrees(
    x: &[u32],
    y: &[u32],
    live: &[u64],
    join_col: u8,
    free: FreeRestriction,
    n: usize,
) -> Vec<i64> {
    // An empty set restricts to nothing: the degrees are identically zero.
    let Some(q) = guarded_count_query(join_col, &free) else {
        return vec![0i64; n];
    };
    let lanes = [LaneRef::U32(x), LaneRef::U32(y)];
    let masks: [&[u64]; 1] = [live];
    let planes = Planes {
        n_rows: x.len(),
        masks: &masks,
        lanes: &lanes,
    };
    let program = lower(&q).expect("lower");
    let mut sink = vec![0i64; n];
    let mut scratch = Scratch::for_program(&program, x.len()).expect("scratch");
    execute_into(
        &program,
        &planes,
        &Foreign::NONE,
        &mut scratch,
        Out::I64(&mut sink),
    )
    .expect("execute");
    sink
}

/// A relation's two lanes and its live plane, lent in place.
pub type LentLanes<'s> = (&'s [u32], &'s [u32], &'s [u64]);

/// The free-column restriction of one side.
pub enum FreeRestriction<'a> {
    /// No restriction.
    Any,
    /// One coordinate value (the `bind` shape).
    Value(u32),
    /// The members of a resident set (the `restrict` shape).
    Set(&'a [u32]),
}

/// The fused terminal interpretation (brief §7): one per-coordinate
/// product vector answers support, witness cardinality and multiplicity
/// with ONE `O(n)` pass. The products themselves come from the two
/// guarded degree programs; this is the only arithmetic past them.
pub fn interpret_bag(deg_l: &[i64], deg_r: &[i64]) -> ThreeAnswers {
    let (mut witnesses, mut multiplicity) = (0u64, 0i128);
    for (&a, &b) in deg_l.iter().zip(deg_r) {
        let p = a as i128 * b as i128;
        if p > 0 {
            witnesses += 1;
            multiplicity += p;
        }
    }
    ThreeAnswers {
        support: witnesses > 0,
        witnesses,
        multiplicity,
    }
}

// ─── QUACK-02 §10: the L1 working set of selection ─────────────────────────
//
// The brief: an explicit 2048-entry 32-bit SelectionVector is 8,192 B — a
// quarter of a 32 KiB L1 (and ~17% of the 48 KiB L1d on the measurement
// host). A packed presence plane over the same 2048 rows is 256 B. Presence
// derived in registers from lines the fold already reads is 0 B. This
// module is the executable ledger for those three claims plus the physical
// question behind them: what does the selection intermediate COST, and what
// could live in the cache lines it evicts (answer: both 256-entry i64
// degree accumulators, 4 KiB, with 4 KiB to spare)?
//
// Five selection forms, from heaviest to lightest (brief §10):
//   Positions  — explicit position vector, 4·K B, built then re-loaded;
//   Mask       — borrowed packed presence plane, n/8 B, built then scanned;
//   Fused      — predicate evaluated in registers inside the fold's own
//                pass over the column: no intermediate store, no reload,
//                no persistent selection ownership.
// (The brief's remaining two forms are physical instances of these:
// "embedded presence in already-required lines" is `Fused` when the
// predicate reads the fold's own column, and "transient SIMD register
// masks" is what `Fused` lowers to under autovectorization.)
//
// Everything here is a plain fold over plain resident columns — that is
// what the lanes ARE in memory once lent (`LentLanes`); the forms differ
// ONLY in where selection lives between "derived" and "consumed".
pub mod l1 {
    /// Sum-and-count fold result (enough arithmetic to keep the fold honest).
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct Fold {
        /// Sum of the selected values.
        pub sum: u64,
        /// Number of selected rows.
        pub count: u64,
    }

    /// The three physical selection forms the brief asks to compare.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Form {
        /// Explicit position vector (DuckDB `SelectionVector` shape).
        Positions,
        /// Borrowed packed presence plane.
        Mask,
        /// Fused predicate-to-fold, in registers.
        Fused,
    }

    /// Stage 1 of the Positions form: materialize the selected positions.
    #[inline(never)]
    pub fn select_positions(vals: &[u32], pred: impl Fn(u32) -> bool) -> Vec<u32> {
        let mut out = Vec::new();
        for (i, &v) in vals.iter().enumerate() {
            if pred(v) {
                out.push(i as u32);
            }
        }
        out
    }

    /// The Positions form into a REUSED buffer (Ada's review B): capacity is
    /// kept across queries, so allocation is isolated from selection
    /// transport. The buffer is truncated, never shrunk.
    #[inline(never)]
    pub fn select_positions_into(vals: &[u32], pred: impl Fn(u32) -> bool, out: &mut Vec<u32>) {
        out.clear();
        for (i, &v) in vals.iter().enumerate() {
            if pred(v) {
                out.push(i as u32);
            }
        }
    }

    /// Stage 2 of the Positions form: gather-fold through the positions.
    /// This second pass re-reads the selection (K loads) and gathers the
    /// column (K scattered loads) — the column lines may already be evicted.
    #[inline(never)]
    pub fn fold_positions(vals: &[u32], positions: &[u32]) -> Fold {
        let (mut sum, mut count) = (0u64, 0u64);
        for &p in positions {
            sum += u64::from(vals[p as usize]);
            count += 1;
        }
        Fold { sum, count }
    }

    /// Stage 1 of the Mask form: materialize the packed presence plane.
    #[inline(never)]
    pub fn select_mask(vals: &[u32], pred: impl Fn(u32) -> bool) -> Vec<u64> {
        let mut plane = vec![0u64; vals.len().div_ceil(64)];
        for (i, &v) in vals.iter().enumerate() {
            if pred(v) {
                plane[i / 64] |= 1u64 << (i % 64);
            }
        }
        plane
    }

    /// Stage 2 of the Mask form: bit-scan the plane and fold the selected
    /// values. The plane reload is n/8 B; the column is re-gathered at the
    /// set bits.
    #[inline(never)]
    pub fn fold_mask(vals: &[u32], plane: &[u64]) -> Fold {
        let (mut sum, mut count) = (0u64, 0u64);
        for (wi, &w) in plane.iter().enumerate() {
            let mut w = w;
            while w != 0 {
                let i = wi * 64 + w.trailing_zeros() as usize;
                if i < vals.len() {
                    sum += u64::from(vals[i]);
                    count += 1;
                }
                w &= w - 1;
            }
        }
        Fold { sum, count }
    }

    /// The Fused form: predicate and fold share ONE pass over the column.
    /// No selection is ever stored, re-loaded or owned past the iteration.
    #[inline(never)]
    pub fn fold_fused(vals: &[u32], pred: impl Fn(u32) -> bool) -> Fold {
        let (mut sum, mut count) = (0u64, 0u64);
        for &v in vals {
            if pred(v) {
                sum += u64::from(v);
                count += 1;
            }
        }
        Fold { sum, count }
    }

    /// End-to-end run of one form: derive selection, consume it, and report
    /// the intermediate's byte size alongside the answer.
    pub fn run(form: Form, vals: &[u32], pred: impl Fn(u32) -> bool + Copy) -> (Fold, usize) {
        match form {
            Form::Positions => {
                let pos = select_positions(vals, pred);
                let bytes = crate::bytes::positions(pos.len());
                (fold_positions(vals, &pos), bytes)
            }
            Form::Mask => {
                let plane = select_mask(vals, pred);
                let bytes = crate::bytes::mask(vals.len());
                (fold_mask(vals, &plane), bytes)
            }
            Form::Fused => (fold_fused(vals, pred), 0),
        }
    }

    /// One guarded degree sink per side with the live plane FUSED into the
    /// scatter pass: membership is a register test on a plane word that the
    /// row index already addresses; no selection intermediate exists.
    /// Returns `(deg_x, deg_y)`.
    #[inline(never)]
    pub fn degrees_fused(x: &[u32], y: &[u32], live: &[u64], n: usize) -> (Vec<i64>, Vec<i64>) {
        let mut deg_x = vec![0i64; n];
        let mut deg_y = vec![0i64; n];
        for (i, (&a, &b)) in x.iter().zip(y).enumerate() {
            if live[i / 64] >> (i % 64) & 1 == 1 {
                deg_x[a as usize] += 1;
                deg_y[b as usize] += 1;
            }
        }
        (deg_x, deg_y)
    }

    /// The EXACT production workload of `examples/binding_gap.rs`, fused:
    /// `live ∧ (y == v)` evaluated in registers, counts scattered into the
    /// x-sink in the same pass — one pass, no mask store, no reload, no
    /// position vector. This is the equivalent-computation baseline for the
    /// production-gap claim (Codex review on #2450): same guard, same
    /// terminal, same sink as `Terminal::GroupReduce` over `plane ∧ EqU32`.
    /// Returns the sink.
    #[inline(never)]
    pub fn group_count_fused(x: &[u32], y: &[u32], live: &[u64], v: u32, n: usize) -> Vec<i64> {
        let mut sink = vec![0i64; n];
        for (i, (&a, &b)) in x.iter().zip(y).enumerate() {
            if live[i / 64] >> (i % 64) & 1 == 1 && b == v {
                sink[a as usize] += 1;
            }
        }
        sink
    }

    /// The word-wise variant of `group_count_fused` with live-row (set-bit)
    /// iteration behind a per-word zero gate: an empty word skips all 64
    /// rows; a non-empty word visits only its set bits. This is the loop
    /// shape the tiled production executor does NOT have today (measured in
    /// `binding_gap` [4]: it visits every row — sparse ≡ dense there).
    /// Attribution (CodeRabbit review on #2450): the measured 1/64 gain is
    /// the SET-BIT PATH — that fixture has one bit per word and therefore
    /// no empty words; the zero gate itself fires only on clustered
    /// presence (a clustered fixture is filed as a follow-up measurement).
    #[inline(never)]
    pub fn group_count_fused_words(
        x: &[u32],
        y: &[u32],
        live: &[u64],
        v: u32,
        n: usize,
    ) -> Vec<i64> {
        let mut sink = vec![0i64; n];
        for (wi, &w) in live.iter().enumerate() {
            if w == 0 {
                continue;
            }
            let mut w = w;
            while w != 0 {
                let i = wi * 64 + w.trailing_zeros() as usize;
                if i < x.len() && y[i] == v {
                    sink[x[i] as usize] += 1;
                }
                w &= w - 1;
            }
        }
        sink
    }

    /// The same two degree sinks via an explicit position vector: build the
    /// live positions (4·K B intermediate), then scatter through them.
    /// Returns `(deg_x, deg_y, positions)` so a witness can assert the
    /// intermediate exists and is consumed.
    #[inline(never)]
    pub fn degrees_via_positions(
        x: &[u32],
        y: &[u32],
        live: &[u64],
        n: usize,
    ) -> (Vec<i64>, Vec<i64>, Vec<u32>) {
        let mut pos = Vec::new();
        for i in 0..x.len() {
            if live[i / 64] >> (i % 64) & 1 == 1 {
                pos.push(i as u32);
            }
        }
        let mut deg_x = vec![0i64; n];
        let mut deg_y = vec![0i64; n];
        for &p in &pos {
            deg_x[x[p as usize] as usize] += 1;
            deg_y[y[p as usize] as usize] += 1;
        }
        (deg_x, deg_y, pos)
    }

    /// Byte ledger for one selection at `rows` rows and `k` selected.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct Ledger {
        /// Positions-form intermediate.
        pub positions: usize,
        /// Mask-form intermediate.
        pub mask: usize,
        /// Fused-form intermediate (always zero).
        pub fused: usize,
    }

    /// The ledger: what each form must store and later re-load.
    pub const fn ledger(rows: usize, k: usize) -> Ledger {
        Ledger {
            positions: crate::bytes::positions(k),
            mask: crate::bytes::mask(rows),
            fused: 0,
        }
    }

    /// Cache-line footprint (64 B lines) of a byte count.
    pub const fn lines(bytes: usize) -> usize {
        bytes.div_ceil(64)
    }
}

#[cfg(test)]
mod tests {
    //! In-module unit tests for the pure functions (the integration tests
    //! under `tests/` drive the register path; DuckDB comparisons stay in
    //! `tests/duckdb_cases.rs`).
    use super::*;

    #[test]
    fn scalar_three_answers_the_briefs_fixture() {
        let t = scalar_three(&R_FIXTURE, &S_FIXTURE, 1, 3);
        assert!(t.support);
        assert_eq!(t.witnesses, 2);
        assert_eq!(t.multiplicity, 5);
        // The empty side: y = 9 occurs in no S row.
        let none = scalar_three(&R_FIXTURE, &S_FIXTURE, 2, 9);
        assert_eq!(
            (none.support, none.witnesses, none.multiplicity),
            (false, 0, 0)
        );
    }

    #[test]
    fn bag_merge_operations_are_the_sql_set_algebra() {
        let u = [1u32, 1, 2, 3, 3, 3];
        let v = [1u32, 3, 3, 4];
        assert_eq!(bag::union_all(&u, &v), [1, 1, 1, 2, 3, 3, 3, 3, 3, 4]);
        assert_eq!(bag::intersect_all(&u, &v), [1, 3, 3]);
        assert_eq!(bag::except_all(&u, &v), [1, 2, 3]);
        assert_eq!(bag::except_all(&v, &u), [4]);
    }

    #[test]
    fn interpret_bag_is_one_pass_over_the_product_vector() {
        // deg_l = [2, 0, 1], deg_r = [2, 3, 1]: products 4, 0, 1 →
        // witnesses 2, multiplicity 5 — the fixture's own numbers.
        let t = interpret_bag(&[2, 0, 1], &[2, 3, 1]);
        assert!(t.support);
        assert_eq!(t.witnesses, 2);
        assert_eq!(t.multiplicity, 5);
        let z = interpret_bag(&[0, 0], &[7, 7]);
        assert_eq!((z.support, z.witnesses, z.multiplicity), (false, 0, 0));
    }

    #[test]
    fn guarded_count_query_refuses_the_empty_set_at_construction() {
        assert!(guarded_count_query(1, &FreeRestriction::Set(&[])).is_none());
        assert!(guarded_count_query(1, &FreeRestriction::Set(&[7])).is_some());
        assert!(guarded_count_query(1, &FreeRestriction::Any).is_some());
    }

    #[test]
    fn both_fused_group_count_helpers_gate_on_live_and_visit_set_bits() {
        // CodeRabbit review on #2450: colocated unit tests for both fused
        // helpers. 130 rows over 3 words: a FULL word (rows 0..64, bit 63
        // included), an EMPTY word (rows 64..128), and a PARTIAL FINAL word
        // (rows 128,129). y == v even on NON-live rows (e.g. row 65: y = 7,
        // live bit 0) — the live gate must reject them. x alternates so the
        // sink splits by parity.
        let n = 2usize;
        let x: Vec<u32> = (0..130).map(|i| (i % 2) as u32).collect();
        let y = vec![7u32; 130];
        let mut live = vec![0u64; 3];
        live[0] = u64::MAX; // full word
        live[1] = 0; // empty word — exercises the zero gate in `_words`
        live[2] = 0b11; // partial final word
        let want = {
            let mut w = vec![0i64; n];
            w[0] += 32; // even rows 0..64
            w[1] += 32; // odd rows 0..64
            w[0] += 1; // row 128
            w[1] += 1; // row 129
            w
        };
        assert_eq!(l1::group_count_fused(&x, &y, &live, 7, n), want);
        assert_eq!(l1::group_count_fused_words(&x, &y, &live, 7, n), want);
        // A predicate miss answers zero on every sink.
        assert_eq!(l1::group_count_fused(&x, &y, &live, 8, n), vec![0i64; n]);
        assert_eq!(
            l1::group_count_fused_words(&x, &y, &live, 8, n),
            vec![0i64; n]
        );
    }
}
