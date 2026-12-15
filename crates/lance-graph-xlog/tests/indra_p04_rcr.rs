//! IND-P04 (D-INDRA-POLYFILL-0): CoGEx reverse causal reasoning (RCR) and
//! its confidence filter, as integer folds over the cube.
//!
//! Upstream (AdaWorldAPI/indra_cogex `f642c1c`,
//! `client/enrichment/signed.py:23-128` and `utils.py:137-199, 805-842`):
//! each regulator has a positive and a negative set of downstream genes. A
//! gene enters a set when its statements pass a belief and an evidence
//! threshold, and a regulator is scored only when `|pos| + |neg| >=
//! minimum_size`. Against observed up and down genes it tallies correct,
//! incorrect and ambiguous; a gene in neither set counts as ambiguous. The
//! binomial p-values are float statistics and out of scope (crosswalk GAP).
//!
//! Two readings are checked here:
//!
//! | | parity adapter (reproduces upstream) | native law |
//! |---|---|---|
//! | confidence | maximum belief and maximum evidence per (regulator, sign, gene), each taken separately, then both thresholds | both thresholds on one statement |
//! | size | `|pos| + |neg|` (a gene in both counts twice) | distinct downstream genes |
//! | tally | ambiguous = conflict + unknown | conflict and unknown kept apart |
//!
//! Oracle: upstream executed on the fixture below with a fake client
//! (`collect_genes_with_confidence` + `filter_gene_set_confidences` +
//! `reverse_causal_reasoning`). The parity adapter must reproduce every
//! executed tally; the native law must differ exactly where predicted
//! (regulator A under the filter, regulator D always).
//!
//! Rows are an ADAPTER written by hand; beliefs are per-mille integers.
//! Nothing here mints an entity, a classid or a registry entry.

use std::collections::{BTreeMap, BTreeSet};

use lance_graph_dt64::dr::{LocalMap, MapTable, Width};
use lance_graph_xlog::cube::Cube;

const TILE: u32 = 5;

const STMT: u32 = 240;
const OBS: u32 = 241;
const UP: u32 = 1;
const DOWN: u32 = 2;

// Regulators.
const A: u32 = 11;
const B: u32 = 12;
const C: u32 = 13;
const D: u32 = 14;

// Genes.
const G1: u32 = 21;
const G2: u32 = 22;
const G3: u32 = 23;
const G4: u32 = 24;
const G5: u32 = 25;
const G6: u32 = 26;
const G7: u32 = 27;
const G8: u32 = 28;
const G9: u32 = 29;

/// `[tag, regulator, gene, sign, belief per mille, evidence count]`.
type Row = [u32; 6];

fn stmt(r: u32, g: u32, sign: u32, belief: u32, ev: u32) -> Row {
    [STMT, r, g, sign, belief, ev]
}
fn obs(g: u32, sign: u32) -> Row {
    [OBS, 0, g, sign, 0, 0]
}

/// The executed fixture (`ind_p04_rcr.py`), one row per statement.
fn world() -> Vec<Row> {
    vec![
        stmt(A, G1, UP, 900, 1),
        stmt(A, G1, UP, 200, 5),
        stmt(A, G2, UP, 800, 4),
        stmt(A, G3, UP, 700, 3),
        stmt(A, G4, UP, 600, 2),
        stmt(B, G1, UP, 900, 9),
        stmt(B, G2, UP, 900, 9),
        stmt(D, G1, UP, 900, 9),
        stmt(D, G2, UP, 900, 9),
        stmt(D, G3, UP, 900, 9),
        stmt(C, G5, UP, 400, 10),
        stmt(C, G6, UP, 990, 1),
        stmt(C, G7, UP, 800, 8),
        stmt(C, G8, UP, 800, 8),
        stmt(A, G4, DOWN, 900, 6),
        stmt(A, G5, DOWN, 950, 7),
        stmt(B, G3, DOWN, 900, 9),
        stmt(C, G6, DOWN, 990, 10),
        stmt(D, G3, DOWN, 900, 9),
        obs(G1, UP),
        obs(G2, UP),
        obs(G4, UP),
        obs(G6, UP),
        obs(G5, DOWN),
        obs(G3, DOWN),
        obs(G9, DOWN),
    ]
}

/// Group `rows` by the first `prefix` columns of `order` on the cube; return
/// buckets of row indices in prefix order (checked to follow id order).
fn groups(rows: &[Row], order: &[u8], prefix: usize) -> Vec<Vec<usize>> {
    if rows.is_empty() {
        return Vec::new();
    }
    let mut ids: Vec<u64> = rows.iter().flatten().map(|&v| u64::from(v)).collect();
    ids.sort_unstable();
    ids.dedup();
    let map = LocalMap::prepare(Width::W256, &ids).expect("fits one tile");
    let mut t = MapTable::new(1, 1);
    t.advance(1, 1, vec![(TILE, Some(map))]);
    let mut cube = Cube::new(&t, &t.seal(), TILE, &[]).unwrap();
    let refs: Vec<&[u32]> = rows.iter().map(|r| r.as_slice()).collect();
    let id = cube.add_nary_relation(&t, 6, &refs).unwrap();
    let g = cube.nary_groups(&t, id, order, prefix).unwrap();
    let buckets: Vec<Vec<usize>> = (0..g.len())
        .map(|b| g.bucket(b).unwrap().1.iter().map(|&o| o as usize).collect())
        .collect();
    let key = |r: &Row| -> Vec<u32> { order[..prefix].iter().map(|&c| r[c as usize]).collect() };
    for w in buckets.windows(2) {
        assert!(
            key(&rows[w[0][0]]) < key(&rows[w[1][0]]),
            "bucket order must follow id order"
        );
    }
    buckets
}

#[derive(Clone, Copy)]
enum Confidence {
    /// Upstream: the maximum belief and the maximum evidence of a
    /// (regulator, sign, gene), each taken separately.
    IndependentMax,
    /// Native: one statement must pass both thresholds.
    PerStatement,
}

#[derive(Clone, Copy)]
enum Size {
    /// Upstream: `|pos| + |neg|`.
    Sum,
    /// Native: distinct downstream genes.
    Distinct,
}

/// `(regulator, sign) -> genes` that pass the thresholds.
fn downstream(
    rows: &[Row],
    law: Confidence,
    min_belief: u32,
    min_ev: u32,
) -> BTreeMap<(u32, u32), BTreeSet<u32>> {
    let stmts: Vec<Row> = rows.iter().copied().filter(|r| r[0] == STMT).collect();
    let mut out: BTreeMap<(u32, u32), BTreeSet<u32>> = BTreeMap::new();
    match law {
        Confidence::PerStatement => {
            let kept: Vec<Row> = stmts
                .into_iter()
                .filter(|r| r[4] >= min_belief && r[5] >= min_ev)
                .collect();
            for b in groups(&kept, &[1, 3, 2, 0, 4, 5], 3) {
                let r = kept[b[0]];
                out.entry((r[1], r[3])).or_default().insert(r[2]);
            }
        }
        Confidence::IndependentMax => {
            // The last bucket of each (regulator, sign, gene) ordered by a
            // value column is that column's maximum.
            let max_of = |col: u8| -> BTreeMap<(u32, u32, u32), u32> {
                let mut m = BTreeMap::new();
                for b in groups(&stmts, &[1, 3, 2, col, 0, 5 - (col - 4)], 4) {
                    let r = stmts[b[0]];
                    m.insert((r[1], r[3], r[2]), r[col as usize]);
                }
                m
            };
            let belief = max_of(4);
            let ev = max_of(5);
            for (&(reg, sign, gene), &b) in &belief {
                if b >= min_belief && ev[&(reg, sign, gene)] >= min_ev {
                    out.entry((reg, sign)).or_default().insert(gene);
                }
            }
        }
    }
    out
}

#[derive(Debug, PartialEq, Eq, Default, Clone, Copy)]
struct Tally {
    correct: u32,
    incorrect: u32,
    conflict: u32,
    unknown: u32,
}

impl Tally {
    /// Upstream's three numbers: ambiguous = conflict + unknown.
    fn upstream(self) -> (u32, u32, u32) {
        (self.correct, self.incorrect, self.conflict + self.unknown)
    }
}

fn rcr(
    rows: &[Row],
    law: Confidence,
    size: Size,
    min_belief: u32,
    min_ev: u32,
    min_size: usize,
) -> BTreeMap<u32, Tally> {
    let sets = downstream(rows, law, min_belief, min_ev);
    let empty = BTreeSet::new();
    let regulators: BTreeSet<u32> = sets.keys().map(|&(r, _)| r).collect();
    let observed: Vec<Row> = rows.iter().copied().filter(|r| r[0] == OBS).collect();
    let mut out = BTreeMap::new();
    for reg in regulators {
        let pos = sets.get(&(reg, UP)).unwrap_or(&empty);
        let neg = sets.get(&(reg, DOWN)).unwrap_or(&empty);
        let n = match size {
            Size::Sum => pos.len() + neg.len(),
            Size::Distinct => pos.union(neg).count(),
        };
        if n < min_size {
            continue;
        }
        let mut t = Tally::default();
        for o in &observed {
            let (gene, sign) = (o[2], o[3]);
            let (same, other) = if sign == UP { (pos, neg) } else { (neg, pos) };
            match (same.contains(&gene), other.contains(&gene)) {
                (true, true) => t.conflict += 1,
                (true, false) => t.correct += 1,
                (false, true) => t.incorrect += 1,
                (false, false) => t.unknown += 1,
            }
        }
        out.insert(reg, t);
    }
    out
}

fn upstream_view(t: &BTreeMap<u32, Tally>) -> Vec<(u32, (u32, u32, u32))> {
    t.iter().map(|(&r, &v)| (r, v.upstream())).collect()
}

/// Executed upstream tallies `(regulator, (correct, incorrect, ambiguous))`.
const UPSTREAM_NO_FILTER: [(u32, (u32, u32, u32)); 3] =
    [(A, (3, 1, 3)), (C, (0, 1, 6)), (D, (2, 0, 5))];
const UPSTREAM_FILTER: [(u32, (u32, u32, u32)); 2] = [(A, (3, 2, 2)), (D, (2, 0, 5))];

#[test]
fn parity_adapter_reproduces_upstream_without_a_filter() {
    let t = rcr(&world(), Confidence::IndependentMax, Size::Sum, 0, 0, 4);
    assert_eq!(upstream_view(&t), UPSTREAM_NO_FILTER.to_vec());
}

#[test]
fn parity_adapter_reproduces_upstream_with_the_filter() {
    let t = rcr(&world(), Confidence::IndependentMax, Size::Sum, 500, 3, 4);
    assert_eq!(upstream_view(&t), UPSTREAM_FILTER.to_vec());
}

/// Upstream admits g1 for A although no single statement passes both
/// thresholds: (0.9, 1) fails evidence, (0.2, 5) fails belief.
#[test]
fn independent_maxima_admit_a_gene_no_statement_supports() {
    let w = world();
    let max = downstream(&w, Confidence::IndependentMax, 500, 3);
    let per = downstream(&w, Confidence::PerStatement, 500, 3);
    assert_eq!(max[&(A, UP)], [G1, G2, G3].into());
    assert_eq!(per[&(A, UP)], [G2, G3].into());
    // Anti-vacuity: the filter removes a real share of A's positive genes.
    let all = downstream(&w, Confidence::PerStatement, 0, 0);
    assert_eq!(all[&(A, UP)].len(), 4);
}

/// The native law differs from upstream exactly at A under the filter
/// (independent maxima) and at D (a gene in both sets counted twice).
#[test]
fn native_law_differs_where_predicted() {
    let w = world();
    let native = rcr(&w, Confidence::PerStatement, Size::Distinct, 500, 3, 4);
    assert_eq!(
        upstream_view(&native),
        vec![(A, (2, 2, 3))],
        "A loses g1; D has 3 distinct genes and is skipped"
    );
    let native_open = rcr(&w, Confidence::PerStatement, Size::Distinct, 0, 0, 4);
    assert_eq!(
        upstream_view(&native_open),
        vec![(A, (3, 1, 3)), (C, (0, 1, 6))],
        "without a filter only D's size differs"
    );
}

/// Conflict and unknown are different answers; upstream reports both as
/// "ambiguous".
#[test]
fn conflict_and_unknown_are_kept_apart() {
    let t = rcr(&world(), Confidence::PerStatement, Size::Distinct, 0, 0, 4);
    assert_eq!(
        t[&A],
        Tally {
            correct: 3,
            incorrect: 1,
            conflict: 1,
            unknown: 2
        }
    );
    assert_eq!(
        t[&C],
        Tally {
            correct: 0,
            incorrect: 1,
            conflict: 1,
            unknown: 5
        }
    );
}

/// Every answer is independent of row order.
#[test]
fn answers_are_independent_of_row_order() {
    let base = world();
    let want = (
        rcr(&base, Confidence::IndependentMax, Size::Sum, 500, 3, 4),
        rcr(&base, Confidence::PerStatement, Size::Distinct, 500, 3, 4),
    );
    let mut w = base.clone();
    for k in 0..w.len() {
        w.rotate_left(1);
        if k % 3 == 0 {
            w.reverse();
        }
        assert_eq!(
            (
                rcr(&w, Confidence::IndependentMax, Size::Sum, 500, 3, 4),
                rcr(&w, Confidence::PerStatement, Size::Distinct, 500, 3, 4),
            ),
            want
        );
    }
}
