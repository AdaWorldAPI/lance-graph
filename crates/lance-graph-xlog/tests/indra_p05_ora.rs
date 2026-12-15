//! IND-P05 (D-INDRA-POLYFILL-0): CoGEx over-representation analysis (ORA),
//! the integer 2×2 table under Fisher's exact test.
//!
//! Upstream (AdaWorldAPI/indra_cogex `f642c1c`,
//! `client/enrichment/discrete.py:52-84` builds the table, `:152-189` runs
//! it, `:191-226` is a caller):
//!
//! ```text
//! [[ |Q ∩ T|, |Q \ T| ],
//!  [ |T \ Q|, universe − |T ∪ Q| ]]
//! ```
//!
//! The callers trim each target set to the background but pass the query
//! untrimmed, and size the universe with `len(background_gene_ids)` over the
//! caller's list, while the trimming uses a `frozenset` of it. Two upstream
//! readings follow, both checked here:
//! - a query gene outside the background counts as "in the query, not in
//!   the target"; with enough of them the "neither" cell goes negative and
//!   `fisher_exact` raises (executed in Python);
//! - a repeated background gene enlarges the universe (from reading).
//!
//! The native law applies the background once to everything: `U` is the
//! background, `Q := Q ∩ U`, `T := T ∩ U`. Every cell is then non-negative
//! and the cells sum to `|U|`.
//!
//! Shape: the query, the target and the background are three stored sets of
//! one cube, one bit per gene. No row says which set it belongs to: each set
//! is its own relation. Every cell is one set expression evaluated inside
//! `Cube::set_mask`, and its value is the popcount of that mask. Nothing is
//! decoded into rows. The p-value and the multiple testing correction are
//! float statistics and out of scope.
//!
//! Nothing here mints an entity, a classid or a registry entry.

use lance_graph_dt64::dr::{LocalMap, MapTable, Width};
use lance_graph_xlog::cube::{Cube, SetExpr};

const TILE: u32 = 5;

const G1: u32 = 1;
const G2: u32 = 2;
const G3: u32 = 3;
const G4: u32 = 4;
const X: u32 = 10;
const Y: u32 = 11;
const Z: u32 = 12;
const GENES: [u32; 7] = [G1, G2, G3, G4, X, Y, Z];

/// One cube holding the three sets: `Set(0)` query, `Set(1)` target,
/// `Set(2)` background.
struct Ora {
    t: MapTable,
    cube: Cube,
}

const Q: SetExpr = SetExpr::Set(0);
const T: SetExpr = SetExpr::Set(1);
const U: SetExpr = SetExpr::Set(2);

fn ora(q: &[u32], t: &[u32], u: &[u32]) -> Ora {
    let ids: Vec<u64> = GENES.iter().map(|&g| u64::from(g)).collect();
    let mut table = MapTable::new(1, 1);
    table.advance(
        1,
        1,
        vec![(TILE, Some(LocalMap::prepare(Width::W256, &ids).unwrap()))],
    );
    let mut cube = Cube::new(&table, &table.seal(), TILE, &[]).unwrap();
    for s in [q, t, u] {
        cube.add_set(&table, s).unwrap();
    }
    Ora { t: table, cube }
}

impl Ora {
    /// The size of a set expression: the popcount of its mask.
    fn size(&self, e: SetExpr) -> i64 {
        self.cube
            .set_mask(&self.t, &e)
            .unwrap()
            .iter()
            .map(|w| i64::from(w.count_ones()))
            .sum()
    }
}

/// Native law: the background applies to everything.
fn native_table(q: &[u32], t: &[u32], u: &[u32]) -> [[i64; 2]; 2] {
    let o = ora(q, t, u);
    let qu = SetExpr::and(Q, U);
    let tu = SetExpr::and(T, U);
    [
        [
            o.size(SetExpr::and(qu.clone(), tu.clone())),
            o.size(SetExpr::and_not(qu.clone(), tu.clone())),
        ],
        [
            o.size(SetExpr::and_not(tu.clone(), qu.clone())),
            o.size(SetExpr::and_not(U, SetExpr::or(qu, tu))),
        ],
    ]
}

/// Parity adapter, upstream's reading: the target is trimmed to the
/// background, the query is not, and the universe is the length of the
/// caller's background list, repeats included.
fn upstream_table(q: &[u32], t: &[u32], u: &[u32]) -> [[i64; 2]; 2] {
    let o = ora(q, t, u);
    let tu = SetExpr::and(T, U);
    [
        [
            o.size(SetExpr::and(Q, tu.clone())),
            o.size(SetExpr::and_not(Q, tu.clone())),
        ],
        [
            o.size(SetExpr::and_not(tu.clone(), Q)),
            u.len() as i64 - o.size(SetExpr::or(Q, tu)),
        ],
    ]
}

const BG: [u32; 4] = [G1, G2, G3, G4];
const TGT: [u32; 2] = [G1, G2];

/// Executed upstream tables (`ind_p05_ora.py`, CoGEx `f642c1c`).
#[test]
fn parity_adapter_reproduces_executed_upstream_tables() {
    assert_eq!(
        upstream_table(&[G1, G3], &TGT, &BG),
        [[1, 1], [1, 1]],
        "inside"
    );
    assert_eq!(
        upstream_table(&[G1, G3, X], &TGT, &BG),
        [[1, 2], [1, 0]],
        "outside1"
    );
    assert_eq!(
        upstream_table(&[G1, X, Y, Z], &TGT, &BG),
        [[1, 3], [1, -1]],
        "outside3: upstream's fisher_exact raises on this table"
    );
}

/// Parity holds when the query lies inside the background.
#[test]
fn native_agrees_when_the_query_is_inside_the_background() {
    assert_eq!(
        native_table(&[G1, G3], &TGT, &BG),
        upstream_table(&[G1, G3], &TGT, &BG)
    );
}

/// A query gene outside the background is not counted, so every cell is
/// non-negative and the cells sum to the universe.
#[test]
fn native_trims_the_query_to_the_background() {
    for q in [&[G1, G3, X][..], &[G1, X, Y, Z][..]] {
        let t = native_table(q, &TGT, &BG);
        assert!(t.iter().flatten().all(|&v| v >= 0), "{t:?}");
        assert_eq!(t.iter().flatten().sum::<i64>(), BG.len() as i64);
    }
    assert_eq!(native_table(&[G1, G3, X], &TGT, &BG), [[1, 1], [1, 1]]);
    assert_eq!(native_table(&[G1, X, Y, Z], &TGT, &BG), [[1, 0], [1, 2]]);
    // Anti-vacuity: upstream differs on both.
    assert_ne!(
        native_table(&[G1, G3, X], &TGT, &BG),
        upstream_table(&[G1, G3, X], &TGT, &BG)
    );
}

/// A repeated background gene is one gene: a stored set has one bit per
/// gene. Upstream sizes the universe from the list (from reading
/// `discrete.py:217-221`), so it grows by one.
#[test]
fn a_repeated_background_gene_is_counted_once() {
    let bg = [G1, G1, G2, G3, G4];
    assert_eq!(native_table(&[G1, G3], &TGT, &bg), [[1, 1], [1, 1]]);
    assert_eq!(upstream_table(&[G1, G3], &TGT, &bg), [[1, 1], [1, 2]]);
}

/// A target gene outside the background is dropped by both readings.
#[test]
fn a_target_gene_outside_the_background_is_dropped() {
    let t = [G1, G2, X];
    assert_eq!(native_table(&[G1, G3], &t, &BG), [[1, 1], [1, 1]]);
    assert_eq!(upstream_table(&[G1, G3], &t, &BG), [[1, 1], [1, 1]]);
}

/// Every table is independent of the order the sets were given in.
#[test]
fn tables_are_independent_of_input_order() {
    let q = [G1, X, Y, Z, G3];
    let t = [G2, G1, X];
    let u = [G4, G1, G1, G3, G2];
    let want = (native_table(&q, &t, &u), upstream_table(&q, &t, &u));
    let (mut q2, mut t2, mut u2) = (q, t, u);
    q2.reverse();
    t2.rotate_left(1);
    u2.reverse();
    assert_eq!(
        (native_table(&q2, &t2, &u2), upstream_table(&q2, &t2, &u2)),
        want
    );
}
