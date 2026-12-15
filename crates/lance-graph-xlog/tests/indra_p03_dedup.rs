//! IND-P03 (D-INDRA-POLYFILL-0): INDRA duplicate-statement combination as
//! folds over one binary relation.
//!
//! Oracle: upstream INDRA `Preassembler.combine_duplicate_stmts`
//! (`indra/preassembler/__init__.py:97`), run at gyorilab/indra
//! `7ae3337dcae88baed918d7ae6af2ddc21f9946fa` on the twelve raw extractions
//! listed in `FIXTURE`. The generator and its output are recorded in
//! `.claude/harvest/indra-polyfill-crosswalk.md` §IND-P03; the expected values
//! below are that output, copied, not derived here.
//!
//! What is under test, and what is not:
//! - The identity coordinates are an ADAPTER. Statement identity is INDRA's
//!   own shallow hash, evidence identity INDRA's own dedup key, both computed
//!   upstream and turned into small integer ids at the fixture boundary.
//!   Identity derivation is IND-P01, not this gate.
//! - Shape: one binary relation `statement → evidence`, one row per raw
//!   extraction, repeats kept. Statements and evidence share the cube's map
//!   in disjoint id ranges; no row carries a kind column.
//! - Every answer is a fold: occurrences per statement are
//!   `Cube::column_counts`; a statement's surviving evidence is its row of
//!   `Cube::closure` (the relation is bipartite, so its closure is its
//!   distinct edge set) and its count that row's popcount; a pair's
//!   multiplicity is `column_counts` under a `bind`. Expected values are
//!   stated as count vectors and masks at the same positions. No row is
//!   decoded and no tuple set is built.
//! - This is a cube entry point, not a registered DT64 method: no F### word
//!   for grouping exists (IND-P10 stays a GAP).

use lance_graph_dt64::dr::{LocalMap, MapTable, Width};
use lance_graph_xlog::cube::{Cube, SetExpr};

const TILE: u32 = 3;
/// Statement ids and evidence ids share the cube's one map, so they live in
/// disjoint ranges.
const STMT: u32 = 100;
const EV: u32 = 200;

/// (occurrence, statement_id, evidence_id) per raw extraction, from the
/// upstream run. Cases: r0..r3 one statement four times, r3 an exact
/// duplicate of r0; r4 negated evidence of the same claim (negation is not
/// identity); r5 the same evidence as r0 under different raw surface text
/// (kept as distinct evidence); r6 a substrate with a modification (another
/// statement, but the same evidence key as r0); r7 residue unknown; r8 the
/// inverse modification class; r9/r10 Complex members in two orders (one
/// statement); r11 an Activation singleton.
const FIXTURE: [(u32, u32, u32); 12] = [
    (0, 0, 0),
    (1, 0, 1),
    (2, 0, 2),
    (3, 0, 0),
    (4, 0, 3),
    (5, 0, 4),
    (6, 1, 0),
    (7, 2, 5),
    (8, 3, 6),
    (9, 4, 7),
    (10, 4, 8),
    (11, 5, 9),
];

/// (statement_id, upstream `len(stmt.evidence)` after combination).
const EXPECTED: [(u32, i64); 6] = [(0, 5), (1, 1), (2, 1), (3, 1), (4, 2), (5, 1)];

/// Upstream surviving evidence per statement, by evidence id, permutation
/// invariant over 200 shuffled inputs (crosswalk §3, extended oracle).
const EXPECTED_MEMBERS: [(u32, &[u32]); 6] = [
    (0, &[0, 1, 2, 3, 4]),
    (1, &[0]),
    (2, &[5]),
    (3, &[6]),
    (4, &[7, 8]),
    (5, &[9]),
];

/// Every id of the map, sorted: six statements then ten evidences.
fn ids() -> Vec<u32> {
    let mut v: Vec<u32> = FIXTURE
        .iter()
        .flat_map(|&(_, s, e)| [STMT + s, EV + e])
        .collect();
    v.sort_unstable();
    v.dedup();
    v
}

/// The map position of an id (the map is sorted).
fn pos(id: u32) -> usize {
    ids().binary_search(&id).unwrap()
}

struct Dedup {
    t: MapTable,
    cube: Cube,
}

/// The relation built from the raw rows in `perm` order. Relation 0.
fn dedup(perm: &[usize]) -> Dedup {
    let all: Vec<u64> = ids().iter().map(|&i| u64::from(i)).collect();
    let mut t = MapTable::new(1, 1);
    t.advance(
        1,
        1,
        vec![(TILE, Some(LocalMap::prepare(Width::W256, &all).unwrap()))],
    );
    let rows: Vec<(u32, u32)> = perm
        .iter()
        .map(|&i| (STMT + FIXTURE[i].1, EV + FIXTURE[i].2))
        .collect();
    let cube = Cube::new(&t, &t.seal(), TILE, &[rows.as_slice()]).unwrap();
    Dedup { t, cube }
}

fn identity() -> Vec<usize> {
    (0..FIXTURE.len()).collect()
}

impl Dedup {
    /// Raw occurrences per statement, at every position.
    fn occurrences(&mut self) -> Vec<i64> {
        let s = self.cube.scan(0).unwrap();
        self.cube.column_counts(&self.t, s, 0).unwrap()
    }
    /// Occurrences per evidence of one statement: the pair multiplicities.
    fn pair_counts(&mut self, stmt: u32) -> Vec<i64> {
        let s = self.cube.scan(0).unwrap();
        let b = self.cube.bind(&self.t, s, 0, STMT + stmt).unwrap();
        self.cube.column_counts(&self.t, b, 1).unwrap()
    }
    /// A statement's distinct evidence: its closure row.
    fn evidence(&self, stmt: u32) -> u64 {
        let (c, _) = self.cube.closure(&self.t, 0).unwrap();
        c.rows()[pos(STMT + stmt)]
    }
    /// Distinct evidence ids across all statements: the support of column 1.
    fn global_evidence(&self) -> u32 {
        let m = self.cube.set_mask(&self.t, &SetExpr::column(0, 1)).unwrap();
        m.iter().map(|w| w.count_ones()).sum()
    }
}

/// A mask over evidence ids, at their map positions.
fn ev_mask(members: &[u32]) -> u64 {
    members.iter().fold(0, |m, &e| m | 1 << pos(EV + e))
}

#[test]
fn duplicate_combination_matches_upstream_indra() {
    let d = dedup(&identity());
    for &(stmt, count) in &EXPECTED {
        assert_eq!(
            i64::from(d.evidence(stmt).count_ones()),
            count,
            "statement {stmt}: evidence"
        );
    }
}

/// Equal cardinalities are not equal populations: the surviving evidence of
/// each statement, by identity, equals upstream's.
#[test]
fn surviving_evidence_membership_matches_upstream() {
    let d = dedup(&identity());
    for &(stmt, members) in &EXPECTED_MEMBERS {
        assert_eq!(d.evidence(stmt), ev_mask(members), "statement {stmt}");
    }
}

/// Occurrence multiplicity is kept beside the deduplication: twelve raw
/// extractions, eleven distinct (statement, evidence) pairs, because r3
/// repeats r0.
#[test]
fn occurrence_multiplicity_survives_deduplication() {
    let mut d = dedup(&identity());
    let occ = d.occurrences();
    let mut want = vec![0i64; occ.len()];
    for &(_, s, _) in &FIXTURE {
        want[pos(STMT + s)] += 1;
    }
    assert_eq!(occ, want);
    assert_eq!(occ.iter().sum::<i64>(), FIXTURE.len() as i64);
    let distinct: u32 = EXPECTED
        .iter()
        .map(|&(s, _)| d.evidence(s).count_ones())
        .sum();
    assert_eq!(distinct, 11);
}

/// Negative control: evidence identity is scoped by the statement. r6 shares
/// r0's evidence key under another statement; counting distinct evidence
/// across all statements finds ten, where upstream keeps eleven.
#[test]
fn global_evidence_deduplication_disagrees_with_upstream() {
    let d = dedup(&identity());
    assert_eq!(d.global_evidence(), 10);
    let upstream: i64 = EXPECTED.iter().map(|&(_, c)| c).sum();
    assert_eq!(upstream, 11);
    assert_ne!(i64::from(d.global_evidence()), upstream);
}

/// Duplicate provenance. Upstream records, per surviving evidence, only the
/// statement it survived on; for the evidence raw occurrences r0 and r3
/// share, which one is recorded depends on input order. The native bag keeps
/// both: the pair (statement 0, evidence 0) has multiplicity two, every other
/// pair one.
#[test]
fn duplicate_provenance_keeps_every_occurrence() {
    let mut d = dedup(&identity());
    let c0 = d.pair_counts(0);
    assert_eq!(c0[pos(EV)], 2);
    let mut singles = 0;
    for &(stmt, members) in &EXPECTED_MEMBERS {
        let c = d.pair_counts(stmt);
        singles += members.iter().filter(|&&e| c[pos(EV + e)] == 1).count();
    }
    assert_eq!(singles, 10, "every other pair is a single occurrence");
}

/// Input order does not change any fold.
#[test]
fn permuted_input_gives_the_same_folds() {
    let mut base = dedup(&identity());
    let want = (
        base.occurrences(),
        EXPECTED.map(|(s, _)| base.evidence(s)),
        base.pair_counts(0),
    );
    for perm in [
        vec![11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
        vec![3, 7, 0, 10, 5, 1, 8, 11, 2, 9, 6, 4],
    ] {
        let mut d = dedup(&perm);
        let got = (
            d.occurrences(),
            EXPECTED.map(|(s, _)| d.evidence(s)),
            d.pair_counts(0),
        );
        assert_eq!(got, want, "{perm:?}");
    }
}

/// Negative control: counting a statement's occurrences instead of its
/// distinct evidence over-counts statement 0 (six occurrences, five
/// evidences upstream), so the distinct reading is load-bearing.
#[test]
fn occurrences_are_not_evidence() {
    let mut d = dedup(&identity());
    assert_eq!(d.occurrences()[pos(STMT)], 6);
    assert_eq!(d.evidence(0).count_ones(), 5);
}
