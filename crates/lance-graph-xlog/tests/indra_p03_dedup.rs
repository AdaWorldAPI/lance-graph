//! IND-P03 (D-INDRA-POLYFILL-0): INDRA duplicate-statement combination as a
//! composition over the cube's n-ary bag relation.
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
//!   own shallow hash (`get_hash(shallow=True)`), evidence identity is INDRA's
//!   own dedup key (`Evidence.matches_key()` plus the statement's raw agent
//!   text and grounding). Both were computed upstream and turned into small
//!   integer ids at the fixture boundary. This test does not recompute
//!   `matches_key`; identity derivation is gate IND-P01, not this one.
//! - The grouping is native: one n-ary relation, one row per raw extraction
//!   (a bag, repeats kept), grouped by `Cube::nary_groups`. Statement groups
//!   are the prefix-1 buckets; INDRA's surviving evidence per statement is the
//!   count of distinct (statement, evidence) prefix-2 keys under that
//!   statement. No row is decoded and no tuple set is built.
//! - This is a cube entry point, not a registered DT64 method: no F### word
//!   for grouping exists (IND-P10 stays a GAP).

use lance_graph_dt64::dr::{LocalMap, MapTable, Width};
use lance_graph_xlog::cube::Cube;

const TILE: u32 = 3;
/// Global id offsets: statement ids and evidence ids share the cube's one
/// map, so they live in disjoint ranges.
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
const EXPECTED: [(u32, usize); 6] = [(0, 5), (1, 1), (2, 1), (3, 1), (4, 2), (5, 1)];

fn table() -> MapTable {
    let mut ids: Vec<u64> = FIXTURE
        .iter()
        .flat_map(|&(_, s, e)| [u64::from(STMT + s), u64::from(EV + e)])
        .collect();
    ids.sort_unstable();
    ids.dedup();
    let map = LocalMap::prepare(Width::W256, &ids).expect("fits one tile");
    let mut t = MapTable::new(1, 1);
    t.advance(1, 1, vec![(TILE, Some(map))]);
    t
}

fn rows() -> Vec<[u32; 2]> {
    FIXTURE
        .iter()
        .map(|&(_, s, e)| [STMT + s, EV + e])
        .collect()
}

/// The fixture's statement id of a raw occurrence.
fn stmt_of(occurrence: u32) -> u32 {
    FIXTURE[occurrence as usize].1
}

fn expected_count(stmt: u32) -> usize {
    EXPECTED.iter().find(|&&(s, _)| s == stmt).unwrap().1
}

struct Run {
    /// Per statement group: its raw occurrences and its surviving evidence.
    groups: Vec<(Vec<u32>, usize)>,
    occurrences: usize,
    support: usize,
}

/// The composition under test: prefix-1 groups for statements, prefix-2 keys
/// for distinct evidence within each statement.
fn run(order: [u8; 2]) -> Run {
    let t = table();
    let mut cube = Cube::new(&t, &t.seal(), TILE, &[]).unwrap();
    let r = rows();
    let refs: Vec<&[u32]> = r.iter().map(|x| x.as_slice()).collect();
    let id = cube.add_nary_relation(&t, 2, &refs).unwrap();
    let by_stmt = cube.nary_groups(&t, id, &order, 1).unwrap();
    let pairs = cube.nary_groups(&t, id, &order, 2).unwrap();
    let radix = cube.nary_radix(id).unwrap()[usize::from(order[1])] as u64;
    let groups = (0..by_stmt.len())
        .map(|b| {
            let (key, occ) = by_stmt.bucket(b).unwrap();
            let distinct = (0..pairs.len())
                .filter(|&p| pairs.bucket(p).unwrap().0 / radix == key)
                .count();
            (occ.to_vec(), distinct)
        })
        .collect();
    Run {
        groups,
        occurrences: cube.nary_rows(id).unwrap(),
        support: cube.nary_support(&t, id).unwrap(),
    }
}

#[test]
fn duplicate_combination_matches_upstream_indra() {
    let got = run([0, 1]);
    assert_eq!(got.groups.len(), EXPECTED.len(), "unique statements");
    for (occ, distinct) in &got.groups {
        let stmt = stmt_of(occ[0]);
        // Every raw occurrence in the group belongs to the same statement,
        // and the group holds all of that statement's occurrences.
        assert!(occ.iter().all(|&o| stmt_of(o) == stmt), "{occ:?}");
        let all: Vec<u32> = FIXTURE
            .iter()
            .filter(|f| f.1 == stmt)
            .map(|f| f.0)
            .collect();
        assert_eq!(occ, &all, "statement {stmt}: occurrences, intake order");
        assert_eq!(
            *distinct,
            expected_count(stmt),
            "statement {stmt}: evidence"
        );
    }
}

/// Occurrence multiplicity is kept beside the deduplication: twelve raw
/// extractions, eleven distinct (statement, evidence) pairs, because r3
/// repeats r0. Statement deduplication does not discard the bag.
#[test]
fn occurrence_multiplicity_survives_deduplication() {
    let got = run([0, 1]);
    assert_eq!(got.occurrences, FIXTURE.len());
    assert_eq!(got.support, 11);
    let total: usize = got.groups.iter().map(|(occ, _)| occ.len()).sum();
    assert_eq!(total, FIXTURE.len(), "every occurrence lands in one group");
    let evidence: usize = got.groups.iter().map(|&(_, d)| d).sum();
    assert_eq!(evidence, EXPECTED.iter().map(|&(_, c)| c).sum::<usize>());
}

/// Negative control: evidence identity is scoped by the statement. r6 shares
/// r0's evidence key under another statement; deduplicating evidence
/// globally (grouping by the evidence column first) finds ten keys, where
/// upstream keeps eleven evidences.
#[test]
fn global_evidence_deduplication_disagrees_with_upstream() {
    let wrong = run([1, 0]);
    assert_eq!(wrong.groups.len(), 10);
    assert_ne!(wrong.groups.len(), EXPECTED.len());
    let upstream: usize = EXPECTED.iter().map(|&(_, c)| c).sum();
    assert_eq!(upstream, 11);
    assert_ne!(wrong.groups.len(), upstream);
}

/// Negative control: counting a statement's occurrences instead of its
/// distinct evidence over-counts statement 0 (six occurrences, five
/// evidences upstream), so the prefix-2 step is load-bearing.
#[test]
fn occurrences_are_not_evidence() {
    let got = run([0, 1]);
    let s0 = got
        .groups
        .iter()
        .find(|(occ, _)| stmt_of(occ[0]) == 0)
        .unwrap();
    assert_eq!(s0.0.len(), 6);
    assert_eq!(s0.1, 5);
    assert_ne!(s0.0.len(), expected_count(0));
}
