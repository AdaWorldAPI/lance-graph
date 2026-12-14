//! Lab comparison: helix8 (the shipped 256-bucket `end_idx`) against helix9
//! (the same Fisher-2z hemisphere residue on 512 buckets). Lab only: nothing in
//! the crate changes; helix9 exists only inside this example.
//!
//! Pipeline, identical for both up to the last step (the crate's own public
//! pieces, `residue.rs` `aligned_for_residue`):
//!   hemisphere lift  r = √u, u = (n + ½)/N       (`HemispherePoint::lift`)
//!   Fisher-2z        z = arctanh(r)               (`Similarity::fisher_z`)
//!   Euler hand-off   a = z·STRIDE + γ·(n/N − ln 17)
//!   quantise         helix8: `RollingFloor::quantize` (256 floor buckets over
//!                    the encoder's own bounds); helix9: 512 floor buckets over
//!                    the SAME bounds.
//! Before any metric, the example asserts that its helix8 index equals
//! `ResidueEncoder::encode(place, n).end_idx` for every n (fidelity gate).
//!
//! Metrics per N (no timings):
//!   distinct codes over all residues; adjacent residues (n, n+1) kept apart;
//!   rim saturation (bucket 0 or the top bucket); max |bucket centre − a| for
//!   in-range residues; and over sampled residue pairs-of-pairs, how often the
//!   code distance |idx_a − idx_b| ties or flips the order of the true depth
//!   distance |a_a − a_b|.
//! Can-fire: a 16-bucket variant must be far worse. Stay-silent: 2^24 buckets
//! must show (near) zero flips.
//!
//! Run: `cargo run --release --manifest-path crates/helix/Cargo.toml --example helix8_vs_helix9`

use helix::{HemispherePoint, ResidueEncoder, Similarity, EULER_GAMMA, LN_17, STRIDE};

fn aligned(n: usize, total: usize) -> f64 {
    let z = Similarity(HemispherePoint::lift(n, total).rim()).fisher_z();
    z * STRIDE as f64 + EULER_GAMMA * (n as f64 / total as f64 - LN_17)
}

fn quantize(v: f64, lo: f64, hi: f64, buckets: u64) -> u64 {
    if hi <= lo {
        return 0;
    }
    let t = (v - lo) / (hi - lo);
    (t * buckets as f64)
        .floor()
        .clamp(0.0, (buckets - 1) as f64) as u64
}

struct SplitMix(u64);
impl SplitMix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

struct Report {
    distinct: usize,
    adjacent_apart: f64,
    saturated: f64,
    max_err: f64,
    ties: f64,
    flips: f64,
}

fn measure(a: &[f64], lo: f64, hi: f64, buckets: u64, pairs: usize) -> Report {
    let idx: Vec<u64> = a.iter().map(|&v| quantize(v, lo, hi, buckets)).collect();
    let mut sorted = idx.clone();
    sorted.sort_unstable();
    sorted.dedup();
    let adjacent_apart =
        idx.windows(2).filter(|w| w[0] != w[1]).count() as f64 / (idx.len() - 1) as f64;
    let saturated =
        idx.iter().filter(|&&i| i == 0 || i == buckets - 1).count() as f64 / idx.len() as f64;
    let w = (hi - lo) / buckets as f64;
    let max_err = a
        .iter()
        .zip(&idx)
        .filter(|(v, _)| **v > lo && **v < hi)
        .map(|(v, &i)| (lo + (i as f64 + 0.5) * w - v).abs())
        .fold(0.0, f64::max);
    let mut rng = SplitMix(0x9E37_79B9_7F4A_7C15);
    let n = a.len() as u64;
    let (mut ties, mut flips, mut counted) = (0u64, 0u64, 0u64);
    for _ in 0..pairs {
        let p = [0; 4].map(|_| (rng.next() % n) as usize);
        let t1 = (a[p[0]] - a[p[1]]).abs();
        let t2 = (a[p[2]] - a[p[3]]).abs();
        if t1 == t2 {
            continue;
        }
        counted += 1;
        let q1 = idx[p[0]].abs_diff(idx[p[1]]);
        let q2 = idx[p[2]].abs_diff(idx[p[3]]);
        if q1 == q2 {
            ties += 1;
        } else if (t1 < t2) != (q1 < q2) {
            flips += 1;
        }
    }
    Report {
        distinct: sorted.len(),
        adjacent_apart,
        saturated,
        max_err,
        ties: ties as f64 / counted as f64,
        flips: flips as f64 / counted as f64,
    }
}

fn main() {
    const PAIRS: usize = 400_000;
    for &total in &[1024usize, 4096, 65_536] {
        let enc = ResidueEncoder::new(total);
        let (lo, hi) = enc.floor().bounds();
        let a: Vec<f64> = (0..total).map(|n| aligned(n, total)).collect();
        // Fidelity gate: helix8 here IS the shipped end_idx.
        for (n, &v) in a.iter().enumerate() {
            let shipped = enc.encode(0x1234, n).end_idx as u64;
            let ours = enc.floor().quantize(v) as u64;
            assert_eq!(ours, shipped, "fidelity: n={n} total={total}");
            assert_eq!(quantize(v, lo, hi, 256), shipped, "256-bucket rule: n={n}");
        }
        println!(
            "== N = {total} residues, floor bounds [{lo:.4}, {hi:.4}], aligned span {:.4}..{:.4}",
            a[0],
            a[total - 1]
        );
        for (label, buckets) in [
            ("helix4  (can-fire, 16)", 16u64),
            ("helix8  (shipped, 256)", 256),
            ("helix9  (lab, 512)", 512),
            ("helix24 (stay-silent, 2^24)", 1 << 24),
        ] {
            let r = measure(&a, lo, hi, buckets, PAIRS);
            println!(
                "  {label:28} distinct {:>6}  adjacent apart {:6.2}%  rim-saturated {:5.2}%  max err {:.5}  pair ties {:7.3}%  pair flips {:7.4}%",
                r.distinct,
                100.0 * r.adjacent_apart,
                100.0 * r.saturated,
                r.max_err,
                100.0 * r.ties,
                100.0 * r.flips
            );
        }
    }
}
