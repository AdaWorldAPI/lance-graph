//! QUACK-01 §11: randomized differential — guarded degree path and dense
//! table path against the scalar oracle, across domains, duplicate rates
//! and densities. Deterministic seeds; no hand-computed expectations.

use lance_graph_dt64::dr::Width;
use quack_mult_lab::{scalar_three, table_over, Gen, Resident};

const TILE: u32 = 7;

#[test]
fn randomized_differential_guarded_vs_dense_vs_scalar() {
    let mut cases = 0u32;
    let mut unequal_bag_vs_support = 0u32;
    for seed in 0..60u64 {
        let mut g = Gen::new(0xD1FF_0000 + seed);
        let domain = 2 + g.below(40);
        let rows = 4 * domain + 8;
        let (rr, rd) = (g.below(rows) as usize + 1, g.below(600));
        let r = g.relation(domain, rr, rd);
        let (sr, sd) = (g.below(rows) as usize + 1, g.below(600));
        let s = g.relation(domain, sr, sd);
        let rels: [&[(u32, u32)]; 2] = [&r, &s];
        let table = table_over(Width::W256, TILE, &rels);
        let mut res = Resident::new(&table, TILE, &r, &s);
        for _ in 0..6 {
            let (a, y) = (g.below(domain), g.below(domain));
            let want = scalar_three(&r, &s, a, y);
            let got = res.three(a, y);
            assert_eq!(got, want, "seed={seed} pair=({a},{y}) guarded");
            assert_eq!(
                res.multiplicity_via_dense(a, y).unwrap(),
                want.multiplicity,
                "seed={seed} pair=({a},{y}) dense arm"
            );
            if want.multiplicity > u128::from(want.witnesses) as i128 {
                unequal_bag_vs_support += 1;
            }
            cases += 1;
        }
    }
    assert!(cases >= 300, "the differential actually ran: {cases} cases");
    assert!(
        unequal_bag_vs_support > 10,
        "bag and Boolean genuinely diverge in this corpus: {unequal_bag_vs_support} cases"
    );
}
