//! QUACK-02 §9: the redistribution witness. Variants A and B share the
//! support mask, the witness cardinality AND the total multiplicity —
//! only the LOCAL per-witness distribution moves. This is the case that
//! matters for incremental cognition: the delta is invisible to support,
//! to the witness count and to the total, and fully visible in the
//! per-coordinate bag vector.

use lance_graph_dt64::dr::Width;
use quack_mult_lab::{interpret_bag, scalar_three, table_over, Resident};

const TILE: u32 = 7;

/// R fixed: one row per witness. A: S carries 3×(7,3) + 1×(8,3);
/// B: S carries 1×(7,3) + 3×(8,3).
const R2: [(u32, u32); 2] = [(1, 7), (1, 8)];
const SA: [(u32, u32); 4] = [(7, 3), (7, 3), (7, 3), (8, 3)];
const SB: [(u32, u32); 4] = [(7, 3), (8, 3), (8, 3), (8, 3)];

fn expected(case: &str) -> String {
    let tsv = include_str!("duckdb/cases_expected.tsv");
    tsv.lines()
        .find(|l| l.split('\t').next() == Some(case))
        .map(|l| l.rsplit('\t').next().unwrap().to_string())
        .unwrap_or_else(|| panic!("case {case} missing"))
}

#[test]
fn redistribution_moves_only_the_local_distribution() {
    let rels_a: [&[(u32, u32)]; 2] = [&R2, &SA];
    let rels_b: [&[(u32, u32)]; 2] = [&R2, &SB];
    let ta = table_over(Width::W256, TILE, &rels_a);
    let tb = table_over(Width::W256, TILE, &rels_b);
    let mut ra = Resident::new(&ta, TILE, &R2, &SA);
    let mut rb = Resident::new(&tb, TILE, &R2, &SB);

    let (a, b) = (ra.three(1, 3), rb.three(1, 3));

    // Everything the brief's table requires to be EQUAL is equal.
    assert_eq!(a.support, b.support);
    assert!(a.support);
    assert_eq!(a.witnesses, b.witnesses, "witness cardinality 2");
    assert_eq!(a.witnesses, 2);
    assert_eq!(a.multiplicity, b.multiplicity, "total multiplicity 4");
    assert_eq!(a.multiplicity, 4);

    // The support MASKS are equal as sets of join coordinates.
    let (ma, _) = ra.support_mask(1, 3);
    let (mb, _) = rb.support_mask(1, 3);
    assert_eq!(ma, mb, "support mask 11 over {{7, 8}}");

    // And the per-witness distributions differ exactly as declared.
    let pa = ra.bag_per_witness(1, 3);
    let pb = rb.bag_per_witness(1, 3);
    assert_ne!(pa, pb);
    let map = ta.map(&ta.seal(), TILE).unwrap();
    let (b7, b8) = (
        map.local(7).unwrap() as usize,
        map.local(8).unwrap() as usize,
    );
    assert_eq!((pa[b7], pa[b8]), (3, 1), "variant A: witness 7 → 3, 8 → 1");
    assert_eq!((pb[b7], pb[b8]), (1, 3), "variant B: witness 7 → 1, 8 → 3");

    // DuckDB agrees with both distributions (q11/q12, generated).
    assert_eq!(expected("q11_redistribution_a"), "7:3;8:1");
    assert_eq!(expected("q12_redistribution_b"), "7:1;8:3");

    // The fused interpretation (§7) reproduces the totals from the same
    // per-coordinate products — one pass, no second program.
    assert_eq!(interpret_bag(&pa, &vec![1; pa.len()]).multiplicity, 4);

    // Scalar oracle agrees throughout.
    assert_eq!(a, scalar_three(&R2, &SA, 1, 3));
    assert_eq!(b, scalar_three(&R2, &SB, 1, 3));
}
