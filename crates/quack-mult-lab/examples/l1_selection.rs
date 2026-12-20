//! QUACK-02 §10 (L1 working set): the physical cost of a separately
//! L1-resident SelectionVector, and what its cache lines could hold instead.
//!
//! Three selection forms over a resident u32 column (Positions / Mask /
//! Fused, `quack_mult_lab::l1`), swept over batch size and selectivity,
//! timed in TSC cycles (`rdtsc`; labeled — the sandbox exposes no hardware
//! PMU counters, so cache misses are ACCOUNTED via the byte ledger, not
//! measured). Then the tile-residency experiment: both multiplicity degree
//! sinks plus the selection intermediate, with and without the
//! SelectionVector's 8 KiB, across coordinate counts that stride the L1
//! knee.
//!
//! Reported, not gated. Run:
//! `cargo run -p quack-mult-lab --release --example l1_selection`

use std::hint::black_box;
use std::time::Instant;

use quack_mult_lab::l1::{self, Form};
use quack_mult_lab::{bytes, Gen};

const ROUNDS: usize = 401;

/// TSC cycles (constant-frequency timestamp counter). NOT core cycles and
/// not a PMU event; used as a cheap, precise clock. Labeled per the brief's
/// honesty rule.
#[cfg(target_arch = "x86_64")]
fn tsc() -> u64 {
    unsafe { core::arch::x86_64::_rdtsc() }
}

#[cfg(not(target_arch = "x86_64"))]
fn tsc() -> u64 {
    0
}

fn median(mut xs: Vec<u64>) -> u64 {
    xs.sort_unstable();
    xs[xs.len() / 2]
}

/// One timed form run: derive selection + consume it, end to end.
fn run_timed(form: Form, vals: &[u32], threshold: u32) -> (l1::Fold, usize, u64) {
    let pred = move |v: u32| v < threshold;
    let t0 = tsc();
    let (fold, intermediate) = l1::run(form, vals, pred);
    let t1 = tsc();
    black_box(fold);
    (fold, intermediate, t1 - t0)
}

fn main() {
    let t_wall0 = Instant::now();
    println!("quack-mult-lab l1_selection (QUACK-02 §10), medians of {ROUNDS}, release");
    println!("timing unit: TSC cycles (rdtsc) — no PMU in this sandbox; cache-line");
    println!("traffic is ACCOUNTED from the byte ledger (64 B lines), not measured.");

    // ── Experiment 1: selection forms × density × batch size ──────────────
    //
    // The brief's anchor: 2048 rows × u32 = 8 KiB column; SelectionVector at
    // full selectivity = 8,192 B; presence plane = 256 B; fused = 0 B.
    println!("\n[1] selection forms: end-to-end (derive + consume), u32 column");
    println!("    intermediate bytes are exact; cycles are TSC medians");
    let sizes = [2_048usize, 16_384];
    let densities = [(1u32, 64u32), (1, 16), (1, 4), (1, 2), (7, 8), (1, 1)];
    for &n in &sizes {
        let mut g = Gen::new(0x1100 + n as u64);
        let vals: Vec<u32> = (0..n).map(|_| g.below(u32::MAX)).collect();
        println!(
            "\n  rows={n} (column {} B = {} lines, {}% of a 48 KiB L1d)",
            n * 4,
            l1::lines(n * 4),
            (n * 4 * 100) / 49_152,
        );
        println!(
            "  {:>9} {:>6} {:>10} {:>10} {:>10} {:>10} {:>12} {:>12}",
            "density", "k", "pos B", "mask B", "pos cyc", "mask cyc", "fused cyc", "fused/row"
        );
        for (num, den) in densities {
            let threshold = ((u64::from(u32::MAX) * u64::from(num)) / u64::from(den)) as u32;
            let k = vals.iter().filter(|&&v| v < threshold).count();
            let mut med = [0u64; 3];
            let mut inter = [0usize; 3];
            let mut check: Option<l1::Fold> = None;
            for (slot, form) in [Form::Positions, Form::Mask, Form::Fused]
                .into_iter()
                .enumerate()
            {
                let mut ts = Vec::with_capacity(ROUNDS);
                for _ in 0..ROUNDS {
                    let (fold, bytes, dt) = run_timed(form, black_box(&vals), threshold);
                    if let Some(want) = check {
                        assert_eq!(fold, want, "forms must agree at {num}/{den}");
                    } else {
                        check = Some(fold);
                    }
                    inter[slot] = bytes;
                    ts.push(dt);
                }
                med[slot] = median(ts);
            }
            println!(
                "  {:>7}/{:<1} {:>6} {:>10} {:>10} {:>10} {:>10} {:>12} {:>12.2}",
                num,
                den,
                k,
                inter[0],
                inter[1],
                med[0],
                med[1],
                med[2],
                med[2] as f64 / n as f64,
            );
        }
    }

    // ── Experiment 2: the crossover ───────────────────────────────────────
    //
    // Bytes cross at 4·K = n/8  →  K = n/32  (≈3.1% selectivity). Cycles
    // cross where the gather-through-positions beats the mask bit-scan;
    // both are measured against the fused floor at n = 16,384.
    println!("\n[2] crossover accounting, n = 16,384 rows:");
    println!("    bytes cross at K = n/32 = {} selected", 16_384 / 32);
    let n = 16_384usize;
    let mut g = Gen::new(0xC055);
    let vals: Vec<u32> = (0..n).map(|_| g.below(u32::MAX)).collect();
    println!(
        "  {:>9} {:>8} {:>10} {:>10} {:>10} {:>10}",
        "density", "k", "pos cyc", "mask cyc", "fused cyc", "winner"
    );
    for den in [256u32, 128, 64, 32, 16, 8, 4, 2] {
        let threshold = u32::MAX / den;
        let k = vals.iter().filter(|&&v| v < threshold).count();
        let mut meds = [0u64; 3];
        for (slot, form) in [Form::Positions, Form::Mask, Form::Fused]
            .into_iter()
            .enumerate()
        {
            meds[slot] = median(
                (0..ROUNDS)
                    .map(|_| run_timed(form, black_box(&vals), threshold).2)
                    .collect(),
            );
        }
        let winner = if meds[0] < meds[1] {
            "positions"
        } else {
            "mask"
        };
        println!(
            "  {:>7}/{:<1} {:>8} {:>10} {:>10} {:>10} {:>10}",
            1, den, k, meds[0], meds[1], meds[2], winner
        );
    }

    // ── Experiment 3: does the saved 8 KiB keep multiplicity tiles L1-resident?
    //
    // Both degree accumulators are 2·n·8 B (brief: 4 KiB at n = 256). Sweep
    // the coordinate count so the sinks stride the L1 knee, once consuming
    // liveness FUSED and once through an explicit position vector (the extra
    // 4·K B the sinks must share L1 with). Rows fixed at 16,384, half live:
    // the position vector is 32 KiB — by itself two-thirds of the 48 KiB L1d.
    println!("\n[3] multiplicity tile residency: rows = 16,384, live = 1/2");
    println!("    sinks = 2·n·8 B; positions intermediate = 4·K B ≈ 32 KiB");
    println!(
        "  {:>8} {:>10} {:>10} {:>12} {:>12} {:>12}",
        "coords n", "sinks B", "ws fused", "ws +posvec", "fused cyc", "posvec cyc"
    );
    let rows = 16_384usize;
    let mut g = Gen::new(0x71E5);
    let mut live = vec![0u64; rows / 64];
    for (i, w) in live.iter_mut().enumerate() {
        // Deterministic half-live pattern with no phase alignment.
        *w = if i % 2 == 0 {
            0xAAAA_AAAA_AAAA_AAAA
        } else {
            0x5555_5555_5555_5555
        };
    }
    for &nc in &[256usize, 512, 1_024, 2_048, 4_096, 8_192] {
        let x: Vec<u32> = (0..rows).map(|_| g.below(nc as u32)).collect();
        let y: Vec<u32> = (0..rows).map(|_| g.below(nc as u32)).collect();
        let sinks = bytes::degree_sinks(nc);
        let k = rows / 2;
        let ws_fused = sinks + bytes::mask(rows); // sinks + live plane
        let ws_pos = ws_fused + bytes::positions(k);
        let tf = median(
            (0..ROUNDS)
                .map(|_| {
                    let t0 = tsc();
                    let r = l1::degrees_fused(black_box(&x), black_box(&y), &live, nc);
                    black_box(&r);
                    tsc() - t0
                })
                .collect(),
        );
        let tp = median(
            (0..ROUNDS)
                .map(|_| {
                    let t0 = tsc();
                    let r = l1::degrees_via_positions(black_box(&x), black_box(&y), &live, nc);
                    black_box(&r);
                    tsc() - t0
                })
                .collect(),
        );
        // Correctness: identical sinks.
        let (fx, fy) = l1::degrees_fused(&x, &y, &live, nc);
        let (px, py, pos) = l1::degrees_via_positions(&x, &y, &live, nc);
        assert_eq!((fx, fy), (px, py));
        assert_eq!(pos.len(), k);
        println!(
            "  {:>8} {:>10} {:>10} {:>12} {:>12} {:>12}",
            nc, sinks, ws_fused, ws_pos, tf, tp
        );
    }

    // ── The German footnote, made executable ──────────────────────────────
    //
    // "Die eingesparten 8 KiB ... zwei Degree-Vektoren mit jeweils 256
    // i64-Einträgen ... nur 4 KiB" — assert the ledger says exactly that.
    let saved = bytes::positions(2_048); // the 2048-row SelectionVector
    let sinks = bytes::degree_sinks(256); // both 256-entry i64 accumulators
    println!("\n[4] the saved-capacity ledger at 2048 rows / 256 coordinates:");
    println!(
        "    SelectionVector (full) {saved} B; presence plane {} B; fused 0 B",
        bytes::mask(2_048)
    );
    println!(
        "    both degree accumulators {sinks} B → fit inside the saved {saved} B with {} B spare",
        saved - sinks
    );
    assert!(sinks <= saved);

    println!(
        "\nwall clock: {:?} (reported, not gated)",
        t_wall0.elapsed()
    );
}
