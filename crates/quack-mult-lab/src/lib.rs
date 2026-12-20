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
