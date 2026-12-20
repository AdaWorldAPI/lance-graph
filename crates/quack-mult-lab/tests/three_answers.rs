//! QUACK-01 §11, first executable witness: the three answers are three
//! answers, all read from one resident `Cube`, and they agree with the
//! scalar oracle and (through `duckdb_cases`) with DuckDB itself.

use lance_graph_dt64::dr::Width;
use quack_mult_lab::{bytes, scalar_three, table_over, Resident, R_FIXTURE, S_FIXTURE};

const TILE: u32 = 7;

macro_rules! resident {
    ($r:expr, $s:expr, $res:ident, $table:ident) => {
        let rels: [&[(u32, u32)]; 2] = [$r, $s];
        let $table = table_over(Width::W256, TILE, &rels);
        let mut $res = Resident::new(&$table, TILE, $r, $s);
    };
}

#[test]
fn the_briefs_fixture_has_three_distinct_answers() {
    let scalar = scalar_three(&R_FIXTURE, &S_FIXTURE, 1, 3);
    assert_eq!(
        (scalar.support, scalar.witnesses, scalar.multiplicity),
        (true, 2, 5),
        "scalar oracle: support true, witnesses {{7, 8}}, multiplicity 2*2 + 1*1 = 5"
    );

    resident!(&R_FIXTURE, &S_FIXTURE, res, table);
    let got = res.three(1, 3);
    assert_eq!(got, scalar, "resident cube answers all three, distinctly");

    // The three numbers are genuinely different answers to one question.
    assert!(got.support);
    assert_eq!(got.witnesses, 2);
    assert_eq!(got.multiplicity, 5);

    // Per-witness bag counts: b=7 contributes 2*2=4, b=8 contributes 1*1=1.
    let per_b = res.bag_per_witness(1, 3);
    let map = table.map(&table.seal(), TILE).unwrap();
    let b7 = map.local(7).unwrap() as usize;
    let b8 = map.local(8).unwrap() as usize;
    assert_eq!(per_b[b7], 4);
    assert_eq!(per_b[b8], 1);

    // The dense-table arm answers the same on a single tile.
    assert_eq!(res.multiplicity_via_dense(1, 3).unwrap(), 5);
}

/// Adversarial: identical Boolean support, different multiplicity. A
/// presence plane alone cannot tell these apart; the degree product can.
#[test]
fn identical_support_different_multiplicity() {
    // Both variants: exactly one shared witness b=7 for (a=1, y=3).
    let r1 = [(1u32, 7u32)];
    let s1 = [(7u32, 3u32)];
    let r2 = [(1, 7), (1, 7), (1, 7)];
    let s2 = [(7, 3), (7, 3)];

    resident!(&r1, &s1, res1, t1);
    resident!(&r2, &s2, res2, t2);
    let (a1, a2) = (res1.three(1, 3), res2.three(1, 3));

    assert_eq!(a1.support, a2.support, "same Boolean answer");
    assert_eq!(a1.witnesses, a2.witnesses, "same witness set {{7}}");
    assert_eq!(a1.multiplicity, 1);
    assert_eq!(a2.multiplicity, 6, "3*2 duplicate products");
    assert_eq!(a2, scalar_three(&r2, &s2, 1, 3));
}

/// Adversarial: identical support AND identical total count, different
/// per-witness distribution. Only the per-position bag vector sees it.
#[test]
fn identical_total_different_distribution() {
    // (a=1,y=3): variant A concentrates 2*2=4 on b=7; variant B splits
    // 1*2 + 2*1 = 4 across b=7 and b=8. Same total, same witness set
    // sizes differ.
    let ra = [(1u32, 7u32), (1, 7)];
    let sa = [(7u32, 3u32), (7, 3)];
    let rb = [(1u32, 7u32), (1, 8), (1, 8)];
    let sb = [(7u32, 3u32), (7, 3), (8, 3)];

    resident!(&ra, &sa, resa, ta);
    resident!(&rb, &sb, resb, tb);
    let (a, b) = (resa.three(1, 3), resb.three(1, 3));
    assert_eq!(a.multiplicity, b.multiplicity, "both total 4");
    assert_ne!(
        a.witnesses, b.witnesses,
        "witness sets differ: {{7}} vs {{7,8}}"
    );
    let (pa, pb) = (resa.bag_per_witness(1, 3), resb.bag_per_witness(1, 3));
    assert_ne!(pa, pb, "per-witness distributions differ");
    assert_eq!(pa.iter().sum::<i64>(), 4);
    assert_eq!(pb.iter().sum::<i64>(), 4);
}

/// Empty selections answer false / 0 / 0, never panic, on both arms.
#[test]
fn empty_selections_are_quiet() {
    resident!(&R_FIXTURE, &S_FIXTURE, res, _table);
    let zero = quack_mult_lab::ThreeAnswers {
        support: false,
        witnesses: 0,
        multiplicity: 0,
    };
    assert_eq!(res.three(99, 3), zero);
    assert_eq!(res.three(1, 99), zero);
    // An unmapped id binds to nothing; the dense arm agrees.
    assert_eq!(res.multiplicity_via_dense(99, 3).unwrap(), 0);
}

/// The byte ledger the representations imply, at the fixture's scale and at
/// the 256/257 boundary. This is the brief §12 accounting made executable.
#[test]
fn representation_byte_ledger() {
    for n in [64usize, 256, 512] {
        let membership = bytes::mask(n);
        let sinks = bytes::degree_sinks(n);
        let dense = bytes::dense_mults(n);
        assert!(membership < dense);
        assert!(sinks < dense || n <= 2);
        // The dense table at n=256 is the brief's 524,288-byte observation.
        if n == 256 {
            assert_eq!(dense, 524_288);
            assert_eq!(membership, 32);
            assert_eq!(sinks, 4_096);
        }
    }
    // A position list of k entries vs the membership plane of the universe:
    // the list grows with the selection, the plane with the universe.
    assert_eq!(bytes::positions(65_536), 262_144);
    assert_eq!(bytes::mask(65_536), 8_192);
}
