//! QUACK-02 §10 (L1 working set), revised per Ada's review of #2449:
//!
//! A. The BORROWED resident plane is measured independently from fresh mask
//!    construction (arm `MaskBorrowed` never builds anything).
//! B. Allocation is isolated from selection transport: `PositionsFresh`
//!    grows a Vec, `PositionsReused` keeps capacity across rounds,
//!    `PositionsPrepared` builds once and is timed consume-only.
//! C. Working sets account the streamed source column SEPARATELY from the
//!    sinks and the selection intermediate; the two batch scales
//!    (2,048-row brief anchor and 16,384-row knee sweep) are never mixed.
//! E. Timing: serialized rdtsc/rdtscp fences, interleaved arm order,
//!    p10/p50/p90 distributions next to medians, black_box on every input
//!    and output, host/compiler facts printed in the header.
//!
//! Timing unit: TSC ticks (rdtsc/rdtscp) — NOT core cycles. The sandbox has
//! no PMU; cache-miss explanations are HYPOTHESES from the byte ledger,
//! flagged as such, pending CC's independent counter verification.
//!
//! Reported, not gated. Run:
//! `cargo run -p quack-mult-lab --release --example l1_selection`

use std::hint::black_box;

use quack_mult_lab::l1::{self, Form};
use quack_mult_lab::{bytes, Gen};

const ROUNDS: usize = 401;

/// Serialized timestamp at the START of a measured region: the fence waits
/// for prior instructions to retire before the counter is read.
#[cfg(target_arch = "x86_64")]
#[inline]
fn tsc_start() -> u64 {
    // SAFETY: `lfence` (SSE2) and `rdtsc` are available on x86_64 and touch no memory.
    unsafe {
        core::arch::x86_64::_mm_lfence();
        core::arch::x86_64::_rdtsc()
    }
}

/// Serialized timestamp at the END: rdtscp waits for the read itself, the
/// trailing fence keeps later work from leaking into the region.
#[cfg(target_arch = "x86_64")]
#[inline]
fn tsc_end() -> u64 {
    // SAFETY: `rdtscp` writes only the local `aux`; this lab assumes a CPU that has
    // `rdtscp` (without it the instruction faults). `lfence` is baseline SSE2.
    unsafe {
        let mut aux = 0u32;
        let t = core::arch::x86_64::__rdtscp(&mut aux as *mut u32);
        core::arch::x86_64::_mm_lfence();
        t
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn tsc_start() -> u64 {
    0
}
#[cfg(not(target_arch = "x86_64"))]
fn tsc_end() -> u64 {
    0
}

/// p10 / p50 / p90 of a round sample.
fn dist(mut xs: Vec<u64>) -> (u64, u64, u64) {
    xs.sort_unstable();
    (xs[xs.len() / 10], xs[xs.len() / 2], xs[xs.len() * 9 / 10])
}

/// The six arms of the corrected comparison (Ada's A + B).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Arm {
    /// Freshly allocated explicit position vector per query.
    PositionsFresh,
    /// Position vector into a reused buffer (capacity kept, no alloc).
    PositionsReused,
    /// Prepared position vector, built once; timed consume-only.
    PositionsPrepared,
    /// Freshly materialized predicate mask per query.
    MaskFresh,
    /// Borrowed resident presence plane, built before the query; no
    /// construction inside the measured region.
    MaskBorrowed,
    /// Fused predicate-to-fold in registers.
    Fused,
}

const ARMS: [Arm; 6] = [
    Arm::PositionsFresh,
    Arm::PositionsReused,
    Arm::PositionsPrepared,
    Arm::MaskFresh,
    Arm::MaskBorrowed,
    Arm::Fused,
];

impl Arm {
    fn label(self) -> &'static str {
        match self {
            Arm::PositionsFresh => "pos-fresh",
            Arm::PositionsReused => "pos-reused",
            Arm::PositionsPrepared => "pos-prepared",
            Arm::MaskFresh => "mask-fresh",
            Arm::MaskBorrowed => "mask-borrowed",
            Arm::Fused => "fused",
        }
    }
}

fn main() {
    println!("quack-mult-lab l1_selection (QUACK-02 §10, revised per Ada's review)");
    println!("host: AMD EPYC (L1d 48 KiB/core, L2 1 MiB, L3 32 MiB, AVX-512/AVX-VNNI)");
    println!("build: cargo 1.100.1 --release (opt-level 3, default codegen flags);");
    println!("timing: serialized rdtsc/rdtscp TSC ticks (NOT core cycles), medians of {ROUNDS}");
    println!("arm order: rotated per round (interleaved); p10/p50/p90 reported");
    println!("no PMU in this sandbox: cache-traffic claims are byte-ledger hypotheses,");

    // ── Experiment 1 (corrected): six arms × density × batch size ────────
    let sizes = [2_048usize, 16_384];
    let densities = [(1u32, 64u32), (1, 16), (1, 4), (1, 2), (7, 8), (1, 1)];
    for &n in &sizes {
        let mut g = Gen::new(0x1100 + n as u64);
        let vals: Vec<u32> = (0..n).map(|_| g.below(u32::MAX)).collect();
        println!(
            "\n[1] rows={n}: source column {} B streamed ({} lines);",
            n * 4,
            l1::lines(n * 4),
        );
        println!(
            "    {:<12} {:>5} {:>7} | {:>8} {:>8} {:>8} | intermediate B",
            "density", "arm", "k", "p10", "p50", "p90"
        );
        for (num, den) in densities {
            let threshold = ((u64::from(u32::MAX) * u64::from(num)) / u64::from(den)) as u32;
            let pred = |v: u32| v < threshold;
            let k = vals.iter().filter(|&&v| pred(v)).count();
            // Prepared/resident state, built BEFORE the timing loop:
            let prepared_pos = l1::select_positions(&vals, pred);
            let resident_plane = l1::select_mask(&vals, pred);
            let mut reused: Vec<u32> = Vec::with_capacity(k);

            let mut samples: [Vec<u64>; 6] = Default::default();
            let mut check: Option<l1::Fold> = None;
            for round in 0..ROUNDS {
                // Rotate the starting arm each round (interleaved order);
                // samples are indexed by ARM, never by rotation slot.
                for slot in 0..6 {
                    let ai = (slot + round) % 6;
                    let arm = ARMS[ai];
                    let (fold, dt) = match arm {
                        Arm::PositionsFresh => {
                            let t0 = tsc_start();
                            let pos = l1::select_positions(black_box(&vals), pred);
                            let f = l1::fold_positions(black_box(&vals), black_box(&pos));
                            (f, tsc_end() - t0)
                        }
                        Arm::PositionsReused => {
                            let t0 = tsc_start();
                            l1::select_positions_into(black_box(&vals), pred, &mut reused);
                            let f = l1::fold_positions(black_box(&vals), black_box(&reused));
                            (f, tsc_end() - t0)
                        }
                        Arm::PositionsPrepared => {
                            let t0 = tsc_start();
                            let f = l1::fold_positions(black_box(&vals), black_box(&prepared_pos));
                            (f, tsc_end() - t0)
                        }
                        Arm::MaskFresh => {
                            let t0 = tsc_start();
                            let plane = l1::select_mask(black_box(&vals), pred);
                            let f = l1::fold_mask(black_box(&vals), black_box(&plane));
                            (f, tsc_end() - t0)
                        }
                        Arm::MaskBorrowed => {
                            let t0 = tsc_start();
                            let f = l1::fold_mask(black_box(&vals), black_box(&resident_plane));
                            (f, tsc_end() - t0)
                        }
                        Arm::Fused => {
                            let t0 = tsc_start();
                            let f = l1::fold_fused(black_box(&vals), pred);
                            (f, tsc_end() - t0)
                        }
                    };
                    black_box(fold);
                    if let Some(want) = check {
                        assert_eq!(fold, want, "arms must agree at {num}/{den} n={n}");
                    } else {
                        check = Some(fold);
                    }
                    samples[ai].push(dt);
                }
            }
            for (slot, arm) in ARMS.iter().enumerate() {
                let (p10, p50, p90) = dist(std::mem::take(&mut samples[slot]));
                let inter = match arm {
                    Arm::PositionsFresh => bytes::positions(k),
                    Arm::PositionsReused => bytes::positions(k),
                    Arm::PositionsPrepared => bytes::positions(k),
                    Arm::MaskFresh => bytes::mask(n),
                    Arm::MaskBorrowed => 0, // resident: predates the query
                    Arm::Fused => 0,
                };
                println!(
                    "    {:>4}/{:<6} {:<12} {:>7} | {:>8} {:>8} {:>8} | {}",
                    num,
                    den,
                    arm.label(),
                    k,
                    p10,
                    p50,
                    p90,
                    inter
                );
            }
        }
    }

    // ── Experiment 2: the crossover (unchanged claim, corrected arms) ─────
    println!(
        "\n[2] crossover, n = 16,384: bytes cross at K = n/32 = {}",
        16_384 / 32
    );
    println!(
        "    {:>9} {:>8} | {:>9} {:>9} {:>9} {:>9}",
        "density", "k", "pos-fresh", "mask-fresh", "mask-borrowed", "fused"
    );
    let n = 16_384usize;
    let mut g = Gen::new(0xC055);
    let vals: Vec<u32> = (0..n).map(|_| g.below(u32::MAX)).collect();
    for den in [256u32, 128, 64, 32, 16, 8, 4, 2] {
        let threshold = u32::MAX / den;
        let pred = |v: u32| v < threshold;
        let k = vals.iter().filter(|&&v| pred(v)).count();
        let resident_plane = l1::select_mask(&vals, pred);
        let mut meds = [0u64; 4];
        for (slot, arm) in [
            Arm::PositionsFresh,
            Arm::MaskFresh,
            Arm::MaskBorrowed,
            Arm::Fused,
        ]
        .into_iter()
        .enumerate()
        {
            let mut ts = Vec::with_capacity(ROUNDS);
            for _ in 0..ROUNDS {
                let t0 = tsc_start();
                let f = match arm {
                    Arm::PositionsFresh => {
                        let pos = l1::select_positions(black_box(&vals), pred);
                        l1::fold_positions(black_box(&vals), black_box(&pos))
                    }
                    Arm::MaskFresh => {
                        let plane = l1::select_mask(black_box(&vals), pred);
                        l1::fold_mask(black_box(&vals), black_box(&plane))
                    }
                    Arm::MaskBorrowed => {
                        l1::fold_mask(black_box(&vals), black_box(&resident_plane))
                    }
                    Arm::Fused => l1::fold_fused(black_box(&vals), pred),
                    _ => unreachable!(),
                };
                black_box(f);
                ts.push(tsc_end() - t0);
            }
            meds[slot] = dist(ts).1;
        }
        println!(
            "    {:>7}/{:<1} {:>8} | {:>9} {:>9} {:>9} {:>9}",
            1, den, k, meds[0], meds[1], meds[2], meds[3]
        );
    }

    // ── Experiment 3 (corrected accounting): multiplicity tile residency ──
    //
    // TWO batch scales, never mixed (Ada's C):
    //   brief anchor: rows = 2,048, coords = 256
    //     → source columns 2 × 8 KiB (streamed), live plane 256 B,
    //       sinks 4,096 B → resident state 4,352 B, position vector ≤ 8,192 B
    //   knee sweep: rows = 16,384 (half live → position vector 32 KiB)
    println!("\n[3] multiplicity tile residency (source columns accounted separately)");
    println!("    brief anchor: rows=2,048 coords=256 → sources 16,384 B streamed,");
    println!("    resident 4,352 B (sinks 4,096 + plane 256), SV ≤ 8,192 B");
    for &rows in &[2_048usize, 16_384] {
        let mut g = Gen::new(0x71E5 + rows as u64);
        let mut live = vec![0u64; rows.div_ceil(64)];
        for (i, w) in live.iter_mut().enumerate() {
            *w = if i % 2 == 0 {
                0xAAAA_AAAA_AAAA_AAAA
            } else {
                0x5555_5555_5555_5555
            };
        }
        let k = rows / 2;
        println!(
            "\n    rows={rows}: sources {} B streamed per query; live plane {} B; position vector {} B",
            rows * 8,
            bytes::mask(rows),
            bytes::positions(k),
        );
        println!(
            "    {:>8} {:>10} {:>12} {:>12} | {:>9} {:>9} {:>9} / {:>9} {:>9} {:>9}",
            "coords",
            "sinks B",
            "resident ws",
            "ws + posvec",
            "fused p10",
            "fused p50",
            "fused p90",
            "posvec p10",
            "posvec p50",
            "posvec p90"
        );
        for &nc in &[256usize, 512, 1_024, 2_048, 4_096, 8_192] {
            let x: Vec<u32> = (0..rows).map(|_| g.below(nc as u32)).collect();
            let y: Vec<u32> = (0..rows).map(|_| g.below(nc as u32)).collect();
            let sinks = bytes::degree_sinks(nc);
            let ws_fused = sinks + bytes::mask(rows);
            let ws_pos = ws_fused + bytes::positions(k);
            let mut tf = Vec::with_capacity(ROUNDS);
            let mut tp = Vec::with_capacity(ROUNDS);
            for round in 0..ROUNDS {
                if round % 2 == 0 {
                    let t0 = tsc_start();
                    let r = l1::degrees_fused(black_box(&x), black_box(&y), black_box(&live), nc);
                    black_box(&r);
                    tf.push(tsc_end() - t0);
                    let t0 = tsc_start();
                    let r = l1::degrees_via_positions(
                        black_box(&x),
                        black_box(&y),
                        black_box(&live),
                        nc,
                    );
                    black_box(&r);
                    tp.push(tsc_end() - t0);
                } else {
                    let t0 = tsc_start();
                    let r = l1::degrees_via_positions(
                        black_box(&x),
                        black_box(&y),
                        black_box(&live),
                        nc,
                    );
                    black_box(&r);
                    tp.push(tsc_end() - t0);
                    let t0 = tsc_start();
                    let r = l1::degrees_fused(black_box(&x), black_box(&y), black_box(&live), nc);
                    black_box(&r);
                    tf.push(tsc_end() - t0);
                }
            }
            let (fx, fy) = l1::degrees_fused(&x, &y, &live, nc);
            let (px, py, pos) = l1::degrees_via_positions(&x, &y, &live, nc);
            assert_eq!((fx, fy), (px, py));
            assert_eq!(pos.len(), k);
            let (f10, f50, f90) = dist(tf);
            let (p10, p50, p90) = dist(tp);
            println!(
                "    {:>8} {:>10} {:>12} {:>12} | {:>9} {:>9} {:>9} / {:>9} {:>9} {:>9}",
                nc, sinks, ws_fused, ws_pos, f10, f50, f90, p10, p50, p90
            );
        }
    }

    // ── [4] the saved-capacity ledger (corrected arithmetic) ──────────────
    let saved = bytes::positions(2_048);
    let sinks = bytes::degree_sinks(256);
    println!("\n[4] brief anchor (2,048 rows, 256 coordinates):");
    println!(
        "    SV (full) {saved} B; presence plane {} B; fused 0 B",
        bytes::mask(2_048)
    );
    println!(
        "    sinks {sinks} B + plane {} B = {} B resident; fits the saved {saved} B with {} B spare",
        bytes::mask(2_048),
        sinks + bytes::mask(2_048),
        saved - sinks - bytes::mask(2_048),
    );
    println!(
        "    (the streamed source columns, 2 × {} B, are obligatory under every arm)",
        2_048 * 4
    );
    assert!(sinks + bytes::mask(2_048) <= saved);

    // Used so the module path in the header stays honest.
    let _ = Form::Fused;
}
