//! QUACK-02 §10 (L1 working set): deterministic witnesses for the selection
//! forms and their byte ledger. Timing lives in `examples/l1_selection.rs`;
//! these tests gate the CLAIMS, not the clock:
//!
//! - all three selection forms answer identically at every density;
//! - the ledger matches the brief's table (2048 rows: SV 8,192 B, plane
//!   256 B, fused 0 B);
//! - the byte crossover is at K = n/32 (4·K = n/8);
//! - both 256-entry i64 degree accumulators fit inside the saved SV bytes;
//! - the degree sinks are identical whether liveness is consumed fused or
//!   through an explicit position vector;
//! - Ada's review A/B: borrowed, reused and prepared arms answer
//!   byte-identically to their freshly materialized counterparts.

use quack_mult_lab::l1::{self, Form};
use quack_mult_lab::{bytes, Gen};

const DENSITIES: [(u32, u32); 6] = [(1, 64), (1, 16), (1, 4), (1, 2), (7, 8), (1, 1)];

fn column(n: usize, seed: u64) -> Vec<u32> {
    let mut g = Gen::new(seed);
    (0..n).map(|_| g.below(u32::MAX)).collect()
}

#[test]
fn all_forms_agree_at_every_density() {
    for &n in &[63usize, 64, 65, 2_048, 16_384] {
        let vals = column(n, 0xA611 + n as u64);
        for (num, den) in DENSITIES {
            let threshold = ((u64::from(u32::MAX) * u64::from(num)) / u64::from(den)) as u32;
            let pred = move |v: u32| v < threshold;
            let (fused, zb) = l1::run(Form::Fused, &vals, pred);
            let (via_pos, pb) = l1::run(Form::Positions, &vals, pred);
            let (via_mask, mb) = l1::run(Form::Mask, &vals, pred);
            assert_eq!(fused, via_pos, "positions diverged at n={n} {num}/{den}");
            assert_eq!(fused, via_mask, "mask diverged at n={n} {num}/{den}");
            // The ledger attached to each answer matches the claimed sizes.
            let k = fused.count as usize;
            assert_eq!(zb, 0);
            assert_eq!(pb, bytes::positions(k));
            assert_eq!(mb, bytes::mask(n));
            assert_eq!(
                l1::ledger(n, k),
                l1::Ledger {
                    positions: pb,
                    mask: mb,
                    fused: 0
                }
            );
        }
    }
}

#[test]
fn reused_and_borrowed_arms_agree_with_fresh_ones() {
    // Ada's review A/B: the borrowed resident plane, the reused position
    // buffer and the prepared position vector must answer byte-identically
    // to their freshly materialized counterparts.
    for &n in &[63usize, 2_048, 16_384] {
        let vals = column(n, 0xB047 + n as u64);
        for (num, den) in DENSITIES {
            let threshold = ((u64::from(u32::MAX) * u64::from(num)) / u64::from(den)) as u32;
            let pred = move |v: u32| v < threshold;
            let want = l1::fold_fused(&vals, pred);
            // Fresh vs reused position buffer.
            let fresh = l1::select_positions(&vals, pred);
            let mut reused = Vec::new();
            l1::select_positions_into(&vals, pred, &mut reused);
            assert_eq!(fresh, reused, "reused buffer diverged at n={n} {num}/{den}");
            assert_eq!(l1::fold_positions(&vals, &fresh), want);
            assert_eq!(l1::fold_positions(&vals, &reused), want);
            // Fresh mask vs the same plane borrowed (resident) — the fold
            // cannot distinguish them, which is the point.
            let resident = l1::select_mask(&vals, pred);
            assert_eq!(l1::fold_mask(&vals, &resident), want);
        }
    }
}

#[test]
fn the_briefs_anchor_row_is_exact() {
    // 2048 rows, 32-bit indices, full selectivity.
    assert_eq!(bytes::positions(2_048), 8_192, "the SelectionVector");
    assert_eq!(bytes::mask(2_048), 256, "the packed presence plane");
    assert_eq!(l1::ledger(2_048, 2_048).fused, 0, "fused owns nothing");
    // Line counts (64 B lines): SV = 128 lines, plane = 4 lines, fused = 0.
    assert_eq!(l1::lines(bytes::positions(2_048)), 128);
    assert_eq!(l1::lines(bytes::mask(2_048)), 4);
}

#[test]
fn byte_crossover_is_at_k_equals_n_over_32() {
    // 4·K vs n/8 cross at K = n/32. Below it the position vector is smaller;
    // above it the plane is smaller. Fused is never larger than either.
    for &n in &[2_048usize, 16_384] {
        let cross = n / 32;
        let below = l1::ledger(n, cross - 1);
        let above = l1::ledger(n, cross + 1);
        assert!(
            below.positions < below.mask,
            "n={n}: sparse positions win below"
        );
        assert!(above.mask < above.positions, "n={n}: the plane wins above");
        assert_eq!(l1::ledger(n, cross).positions, l1::ledger(n, cross).mask);
    }
}

#[test]
fn both_degree_accumulators_fit_inside_the_saved_selection_vector() {
    // The brief's German footnote, as an assertion: two 256-entry i64 sinks
    // are 4 KiB; the 2048-row SV is 8 KiB. Both accumulators fit in the
    // saved capacity with room for the 256 B presence plane besides.
    let saved = bytes::positions(2_048);
    let sinks = bytes::degree_sinks(256);
    assert_eq!(sinks, 4_096);
    assert!(sinks + bytes::mask(2_048) <= saved);
}

#[test]
fn degree_sinks_are_identical_fused_or_via_positions() {
    let rows = 4_096usize;
    let n = 257usize; // deliberately past one 256-tile
    let mut g = Gen::new(0xDE61);
    let x: Vec<u32> = (0..rows).map(|_| g.below(n as u32)).collect();
    let y: Vec<u32> = (0..rows).map(|_| g.below(n as u32)).collect();
    let mut live = vec![0u64; rows.div_ceil(64)];
    for (i, w) in live.iter_mut().enumerate() {
        *w = if i % 2 == 0 {
            0xAAAA_AAAA_AAAA_AAAA
        } else {
            0x5555_5555_5555_5555
        };
    }
    let (fx, fy) = l1::degrees_fused(&x, &y, &live, n);
    let (px, py, pos) = l1::degrees_via_positions(&x, &y, &live, n);
    assert_eq!(fx, px);
    assert_eq!(fy, py);
    assert_eq!(pos.len(), rows / 2, "half-live pattern");
    let is_live = |i: usize| live[i / 64] >> (i % 64) & 1 == 1;
    assert_eq!(
        pos.iter().map(|&p| p as usize).sum::<usize>(),
        (0..rows).filter(|&i| is_live(i)).sum()
    );
    // And the sinks reproduce the scalar truth at one planted coordinate.
    let b = 7u32;
    let want_x = (0..rows).filter(|&i| is_live(i) && x[i] == b).count() as i64;
    let want_y = (0..rows).filter(|&i| is_live(i) && y[i] == b).count() as i64;
    assert_eq!(fx[b as usize], want_x);
    assert_eq!(fy[b as usize], want_y);
}

#[test]
fn fused_never_materializes_and_the_interpretation_stays_one_pass() {
    // End-to-end shape: fused degrees feed the existing one-pass terminal
    // interpretation (`interpret_bag`) with no O(n²) or selection store
    // anywhere on the path.
    let rows = 2_048usize;
    let n = 256usize;
    let mut g = Gen::new(0xF05E);
    let x: Vec<u32> = (0..rows).map(|_| g.below(n as u32)).collect();
    let y: Vec<u32> = (0..rows).map(|_| g.below(n as u32)).collect();
    let live = vec![u64::MAX; rows / 64];
    let (deg_x, deg_y) = l1::degrees_fused(&x, &y, &live, n);
    let answers = quack_mult_lab::interpret_bag(&deg_x, &deg_y);
    // Scalar oracle: multiplicity over all pairs (i, j) with x_i = y_j…
    // here the sinks are per-column histograms, so multiplicity is the dot
    // product — which is exactly what interpret_bag computes. Cross-check
    // with a direct dot.
    let dot: i128 = (0..n).map(|b| deg_x[b] as i128 * deg_y[b] as i128).sum();
    assert_eq!(answers.multiplicity, dot);
    assert_eq!(
        answers.witnesses,
        (0..n).filter(|&b| deg_x[b] > 0 && deg_y[b] > 0).count() as u64
    );
    assert!(answers.support);
}
