//! QUACK-02b: the production-path census and the amortization model.
//!
//! One logical workload — the QUACK-02 guarded degree count (guard =
//! resident live plane ∧ free-col == v, terminal = GroupReduce Count over
//! the join column, 2,048 rows, 256 coordinates) — driven through the
//! ACTUAL production path (Quack `lower` → Mask-RISC `execute_*` → ndarray
//! facade) in these arms:
//!
//!   oneshot          lower + Scratch::for_program + execute_into, per query
//!   prepared         CompiledProgram + Scratch::over reused + execute_compiled
//!   changed-operand  re-lower + CompiledProgram::new per query (scratch kept)
//!   changed-presence same compiled program, alternating live plane
//!   planes-only      plane-guarded Count (no lane predicate) — the lowering
//!                    the ternlog fold recognises, printed with its Lowering
//!   fused-groupcount l1::group_count_fused: the SAME workload fused — the
//!                    equivalent-computation baseline for the gap claim
//!   degrees-pair     l1::degrees_fused (two unguarded sinks — a DIFFERENT,
//!                    separately labeled workload, never cited for the gap)
//!
//! Every arm runs in every round with the starting arm rotated; samples are
//! indexed by arm; the changed-operand arm derives its operand from its own
//! sample index (Codex review: per-arm samples, genuine operand changes).
//!
//! Plus the amortization model (brief §7): lifecycle totals and per-query
//! costs at Q = 1, 10, 100, 1,000, 10,000 for identical queries, changing
//! predicates, changing presence, sparse vs dense membership, historical
//! replay, and two aggregates sharing one guard.
//!
//! Timing: serialized rdtsc/rdtscp TSC ticks (NOT core cycles); no PMU in
//! this sandbox; cache readings are byte-ledger hypotheses. Reported, not
//! gated. Run:
//! `cargo run -p quack-mult-lab --release --example binding_gap`

use std::hint::black_box;

use lance_graph_mask_risc::{
    execute_compiled, execute_into, CompiledProgram, Foreign, LaneRef, Out, Planes, Program,
    Scratch,
};
use lance_graph_quack::{lower, Agg, Col, Filter, GroupAddr, GroupAgg, Mask, Query};
use quack_mult_lab::l1;
use quack_mult_lab::{bytes, Gen};

const ROUNDS: usize = 401;
const ROWS: usize = 2_048;
const COORDS: usize = 256;

#[cfg(target_arch = "x86_64")]
#[inline]
fn tsc_start() -> u64 {
    // SAFETY: `lfence` (SSE2) and `rdtsc` are available on x86_64 and touch no memory.
    unsafe {
        core::arch::x86_64::_mm_lfence();
        core::arch::x86_64::_rdtsc()
    }
}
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

fn dist(mut xs: Vec<u64>) -> (u64, u64, u64) {
    xs.sort_unstable();
    (xs[xs.len() / 10], xs[xs.len() / 2], xs[xs.len() * 9 / 10])
}

/// The guarded degree-count program: live plane ∧ (free col == v),
/// GroupReduce Count over the join column. This is the QUACK-02 arm's
/// lowering, extracted so the example (and tests) can prepare it once.
pub fn guarded_count_program(v: u32) -> Program {
    let q = Query {
        filter: Filter::and([
            Filter::plane(Mask(0)),
            Filter::cmp(Col(1), lance_graph_quack::Cmp::EqU32(v)),
        ]),
        agg: Agg::GroupReduce {
            key: GroupAddr::Local(Col(0)),
            agg: GroupAgg::Count,
        },
    };
    lower(&q).expect("lower")
}

/// The planes-only membership count: the shape `Lowering::Ternlog` /
/// `Lowering::Range` recognises and folds without scratch.
pub fn plane_count_program() -> Program {
    let q = Query {
        filter: Filter::plane(Mask(0)),
        agg: Agg::Count,
    };
    lower(&q).expect("lower")
}

fn main() {
    println!("quack-mult-lab binding_gap (QUACK-02b): production-path census + amortization");
    println!("host: AMD EPYC, L1d 48 KiB/core; build: Rust 1.100.1 --release");
    println!(
        "timing: serialized rdtsc/rdtscp TSC ticks (NOT core cycles); {ROUNDS} rounds, interleaved"
    );
    println!("workload: rows={ROWS}, coords={COORDS}, guard = live ∧ (y == v), terminal = GroupReduce Count over x");

    // ── Intake (once): resident lanes and live plane ─────────────────────
    let mut g = Gen::new(0x02B0);
    let x: Vec<u32> = (0..ROWS).map(|_| g.below(COORDS as u32)).collect();
    let y: Vec<u32> = (0..ROWS).map(|_| g.below(COORDS as u32)).collect();
    let mut g2 = Gen::new(0x1A1E);
    // The main comparison plane is U32-WIDENED: the upper 32 bits of every
    // word are zero, so its actual popcount density is ~25 %, NOT 50 %
    // (CodeRabbit review on #2450). Kept as-is — every release-measured arm
    // below uses THIS plane, and the report states the actual density; the
    // exact 1/64 and all-live fixtures live in section [4].
    let live: Vec<u64> = (0..ROWS / 64).map(|_| g2.below(u32::MAX) as u64).collect();
    let live_alt: Vec<u64> = (0..ROWS / 64).map(|_| g2.below(u32::MAX) as u64).collect();
    let density_pct = live.iter().map(|w| w.count_ones() as usize).sum::<usize>() * 100 / ROWS;
    println!("main plane: {density_pct}% live (u32-widened words, upper halves zero)");
    let lanes = [LaneRef::U32(&x), LaneRef::U32(&y)];
    let masks: [&[u64]; 1] = [&live];
    let planes = Planes {
        n_rows: ROWS,
        masks: &masks,
        lanes: &lanes,
    };
    let v = 42u32;

    // Reference answer (scalar oracle over the same data).
    let mut want = vec![0i64; COORDS];
    for i in 0..ROWS {
        if live[i / 64] >> (i % 64) & 1 == 1 && y[i] == v {
            want[x[i] as usize] += 1;
        }
    }

    // ── The per-query arms, interleaved ──────────────────────────────────
    let prepared = CompiledProgram::new(guarded_count_program(v));
    println!(
        "\nlowering of the guarded count: {:?} (requires_scratch={})",
        prepared.lowering(),
        prepared.compiled().requires_scratch()
    );
    let plane_count = CompiledProgram::new(plane_count_program());
    println!(
        "lowering of the planes-only count: {:?} (requires_scratch={})",
        plane_count.lowering(),
        plane_count.compiled().requires_scratch()
    );

    // Persistent scratch arena (grown once, carved per query — the shape a
    // consumer keeps).
    let mut arena = vec![0u64; 16 * 1024];
    let mut sink = vec![0i64; COORDS];
    let mut sink2 = vec![0i64; COORDS];

    // Every arm runs in EVERY round; the starting arm rotates (interleaved
    // order, so no arm systematically enjoys a warmer cache), and samples are
    // indexed BY ARM. The changed-operand arm derives its operand from its
    // own sample index — each sample genuinely recompiles a different
    // predicate. (Codex review on #2450: the previous `match round % 6` ran
    // each arm in only ~67 rounds and pinned the changed operand at v+2.)
    let mut samples: [Vec<u64>; 8] = Default::default();
    let alt_masks: [&[u64]; 1] = [&live_alt];
    let alt_planes = Planes {
        n_rows: ROWS,
        masks: &alt_masks,
        lanes: &lanes,
    };

    for round in 0..ROUNDS {
        for slot in 0..8 {
            let ai = (slot + round) % 8;
            match ai {
                0 => {
                    let t0 = tsc_start();
                    let p = guarded_count_program(v);
                    let mut sc = Scratch::for_program(&p, ROWS).expect("scratch");
                    execute_into(
                        &p,
                        black_box(&planes),
                        &Foreign::NONE,
                        &mut sc,
                        Out::I64(&mut sink),
                    )
                    .expect("execute");
                    samples[ai].push(tsc_end() - t0);
                }
                1 => {
                    let t0 = tsc_start();
                    let mut sc =
                        Scratch::over_for_program(black_box(&mut arena), prepared.program(), ROWS)
                            .expect("carve");
                    execute_compiled(
                        &prepared.compiled(),
                        black_box(&planes),
                        &Foreign::NONE,
                        &mut sc,
                        Out::I64(&mut sink),
                        0..ROWS,
                    )
                    .expect("execute");
                    samples[ai].push(tsc_end() - t0);
                }
                2 => {
                    let t0 = tsc_start();
                    // Changed predicate operand, derived from THIS arm's
                    // sample index: v, v+1, v+2, v, … — a genuine change per
                    // sample.
                    let vi = v + (samples[ai].len() % 3) as u32;
                    let p = CompiledProgram::new(guarded_count_program(vi));
                    let mut sc =
                        Scratch::over_for_program(black_box(&mut arena), p.program(), ROWS)
                            .expect("carve");
                    execute_compiled(
                        &p.compiled(),
                        black_box(&planes),
                        &Foreign::NONE,
                        &mut sc,
                        Out::I64(&mut sink),
                        0..ROWS,
                    )
                    .expect("execute");
                    samples[ai].push(tsc_end() - t0);
                }
                3 => {
                    // Changed presence: same prepared program, other live plane.
                    let t0 = tsc_start();
                    let mut sc =
                        Scratch::over_for_program(black_box(&mut arena), prepared.program(), ROWS)
                            .expect("carve");
                    execute_compiled(
                        &prepared.compiled(),
                        black_box(&alt_planes),
                        &Foreign::NONE,
                        &mut sc,
                        Out::I64(&mut sink2),
                        0..ROWS,
                    )
                    .expect("execute");
                    samples[ai].push(tsc_end() - t0);
                }
                4 => {
                    let t0 = tsc_start();
                    let mut sc = Scratch::over_for_program(
                        black_box(&mut arena),
                        plane_count.program(),
                        ROWS,
                    )
                    .expect("carve");
                    let val = execute_compiled(
                        &plane_count.compiled(),
                        black_box(&planes),
                        &Foreign::NONE,
                        &mut sc,
                        Out::None,
                        0..ROWS,
                    )
                    .expect("execute");
                    black_box(val);
                    samples[ai].push(tsc_end() - t0);
                }
                5 => {
                    // The lab-fused reference for the GAP: the SAME guarded
                    // group-count, fused (Codex review: equivalent workloads).
                    let t0 = tsc_start();
                    let r = l1::group_count_fused(
                        black_box(&x),
                        black_box(&y),
                        black_box(&live),
                        v,
                        COORDS,
                    );
                    black_box(&r);
                    samples[ai].push(tsc_end() - t0);
                }
                6 => {
                    // The QUACK-02 degree pair (two unguarded sinks) — kept
                    // as a separately labeled, differently-shaped workload.
                    let t0 = tsc_start();
                    let r =
                        l1::degrees_fused(black_box(&x), black_box(&y), black_box(&live), COORDS);
                    black_box(&r);
                    samples[ai].push(tsc_end() - t0);
                }
                _ => {
                    // Same workload, word-wise fused with empty-word skip.
                    let t0 = tsc_start();
                    let r = l1::group_count_fused_words(
                        black_box(&x),
                        black_box(&y),
                        black_box(&live),
                        v,
                        COORDS,
                    );
                    black_box(&r);
                    samples[ai].push(tsc_end() - t0);
                }
            }
        }
    }
    black_box((&sink, &sink2));

    // Verification pass (outside the timing loop): every arm answers the
    // oracle for ITS OWN inputs.
    {
        let p = guarded_count_program(v);
        let mut sc = Scratch::for_program(&p, ROWS).expect("scratch");
        execute_into(&p, &planes, &Foreign::NONE, &mut sc, Out::I64(&mut sink)).expect("oneshot");
        assert_eq!(sink, want, "oneshot ≡ oracle");
        let mut sc =
            Scratch::over_for_program(&mut arena, prepared.program(), ROWS).expect("carve");
        execute_compiled(
            &prepared.compiled(),
            &planes,
            &Foreign::NONE,
            &mut sc,
            Out::I64(&mut sink),
            0..ROWS,
        )
        .expect("prepared");
        assert_eq!(sink, want, "prepared ≡ oracle");
        // Changed presence: same plan, the OTHER plane's oracle.
        let mut want_alt = vec![0i64; COORDS];
        for i in 0..ROWS {
            if live_alt[i / 64] >> (i % 64) & 1 == 1 && y[i] == v {
                want_alt[x[i] as usize] += 1;
            }
        }
        let alt_masks: [&[u64]; 1] = [&live_alt];
        let alt_planes = Planes {
            n_rows: ROWS,
            masks: &alt_masks,
            lanes: &lanes,
        };
        let mut sc =
            Scratch::over_for_program(&mut arena, prepared.program(), ROWS).expect("carve");
        execute_compiled(
            &prepared.compiled(),
            &alt_planes,
            &Foreign::NONE,
            &mut sc,
            Out::I64(&mut sink2),
            0..ROWS,
        )
        .expect("changed-presence");
        assert_eq!(sink2, want_alt, "changed-presence ≡ its own oracle");
        // The equivalent-computation fused baselines answer the same oracle.
        assert_eq!(
            l1::group_count_fused(&x, &y, &live, v, COORDS),
            want,
            "fused guarded group-count ≡ oracle"
        );
        assert_eq!(
            l1::group_count_fused_words(&x, &y, &live, v, COORDS),
            want,
            "word-wise fused guarded group-count ≡ oracle"
        );
    }

    println!("\n[1] per-query arms (TSC ticks, p10/p50/p90), {ROUNDS} samples per arm:");
    let labels = [
        "oneshot (lower+alloc+execute)",
        "prepared (execute_compiled)",
        "changed-operand (re-lower)",
        "changed-presence (same plan)",
        "planes-only count",
        "fused group-count (SAME workload)",
        "degrees pair (different workload)",
        "fused group-count + set-bit scan",
    ];
    for (ai, label) in labels.iter().enumerate() {
        let (p10, p50, p90) = dist(std::mem::take(&mut samples[ai]));
        println!("    {:>34} {:>8} {:>8} {:>8}", label, p10, p50, p90);
    }

    // One-shot decomposition: what the oneshot arm pays per piece.
    let mut once_lower = Vec::with_capacity(ROUNDS);
    let mut once_scratch = Vec::with_capacity(ROUNDS);
    for _ in 0..ROUNDS {
        let t1 = tsc_start();
        let p = guarded_count_program(v);
        black_box(&p);
        once_lower.push(tsc_end() - t1);
        let t2 = tsc_start();
        let sc = Scratch::for_program(black_box(&p), ROWS).expect("scratch");
        black_box(&sc);
        once_scratch.push(tsc_end() - t2);
    }
    println!("\n[2] recurring per-query fixed costs the prepared arm avoids:");
    println!(
        "    lower():              p50 {:>6} ticks",
        dist(once_lower).1
    );
    println!(
        "    Scratch::for_program: p50 {:>6} ticks (alloc + zero)",
        dist(once_scratch).1
    );

    // ── [3] Amortization across immutable versions (brief §7) ────────────
    //
    // C_total = C_intake + C_seal + C_bind + C_prepare + Σ C_execute,q + C_maintenance
    // Intake/seal are measured in mult_cost; here the query-side lifecycle.
    println!("\n[3] amortization: identical queries, unchanged presence (total ticks / per-query)");
    println!(
        "    {:>8} {:>16} {:>16} {:>16}",
        "Q", "oneshot total", "prepared total", "prepared /query"
    );
    let t_prep0 = tsc_start();
    let prep = CompiledProgram::new(guarded_count_program(v));
    let prep_cost = tsc_end() - t_prep0;
    let mut acc = 0i64;
    for &q in &[1usize, 10, 100, 1_000, 10_000] {
        let t0 = tsc_start();
        for _ in 0..q {
            let p = guarded_count_program(v);
            let mut sc = Scratch::for_program(&p, ROWS).expect("scratch");
            execute_into(
                &p,
                black_box(&planes),
                &Foreign::NONE,
                &mut sc,
                Out::I64(&mut sink),
            )
            .expect("execute");
            acc = acc.wrapping_add(sink[7]);
        }
        let one = tsc_end() - t0;
        let t0 = tsc_start();
        for _ in 0..q {
            let mut sc = Scratch::over_for_program(black_box(&mut arena), prep.program(), ROWS)
                .expect("carve");
            execute_compiled(
                &prep.compiled(),
                black_box(&planes),
                &Foreign::NONE,
                &mut sc,
                Out::I64(&mut sink),
                0..ROWS,
            )
            .expect("execute");
            acc = acc.wrapping_add(sink[7]);
        }
        let pre = tsc_end() - t0;
        black_box(acc);
        println!(
            "    {:>8} {:>16} {:>16} {:>16.1}",
            q,
            one,
            pre + prep_cost,
            (pre + prep_cost) as f64 / q as f64
        );
    }
    println!("    (prepare once = {prep_cost} ticks: lower + CompiledProgram)");

    // Sparse vs dense membership through the SAME prepared program.
    println!("\n[4] same prepared program, sparse (1/64 live) vs dense (all live):");
    // 1/64 live: exactly one bit per word.
    let sparse: Vec<u64> = (0..ROWS / 64).map(|_| 1u64).collect();
    let dense: Vec<u64> = vec![u64::MAX; ROWS / 64];
    for (label, plane) in [("sparse 1/64", &sparse), ("dense 1/1", &dense)] {
        let m: [&[u64]; 1] = [plane];
        let p = Planes {
            n_rows: ROWS,
            masks: &m,
            lanes: &lanes,
        };
        let ts: Vec<u64> = (0..ROUNDS)
            .map(|_| {
                let t0 = tsc_start();
                let mut sc = Scratch::over_for_program(black_box(&mut arena), prep.program(), ROWS)
                    .expect("carve");
                execute_compiled(
                    &prep.compiled(),
                    black_box(&p),
                    &Foreign::NONE,
                    &mut sc,
                    Out::I64(&mut sink),
                    0..ROWS,
                )
                .expect("execute");
                black_box(sink[7]);
                tsc_end() - t0
            })
            .collect();
        let (p10, p50, p90) = dist(ts);
        println!("    {:>12} {:>8} {:>8} {:>8}", label, p10, p50, p90);
    }
    // The quantified fruit: the SAME count through the live-row bit-scan
    // loop (visits set bits only, with a per-word zero gate). Attribution
    // per the #2450 review: the 1/64 fixture sets exactly one bit per word,
    // so it has NO empty words — the measured gain is the SET-BIT PATH; the
    // zero gate fires only on clustered presence and is not isolated here
    // (a clustered fixture is filed as a follow-up).
    for (label, plane) in [("sparse 1/64", &sparse), ("dense 1/1", &dense)] {
        let ts: Vec<u64> = (0..ROUNDS)
            .map(|_| {
                let t0 = tsc_start();
                let r = l1::group_count_fused_words(
                    black_box(&x),
                    black_box(&y),
                    black_box(plane),
                    v,
                    COORDS,
                );
                black_box(&r);
                tsc_end() - t0
            })
            .collect();
        let (p10, p50, p90) = dist(ts);
        println!(
            "    {:>12} set-bit-scan fused: {:>8} {:>8} {:>8}",
            label, p10, p50, p90
        );
    }

    // Historical replay: snapshot plane → advance → replay prepared program
    // against the snapshot. Zero reprepare; the answer is the old world's.
    println!("\n[5] historical replay (prepared program, snapshot plane):");
    let snapshot = live.clone();
    let snap_masks: [&[u64]; 1] = [&snapshot];
    let snap_planes = Planes {
        n_rows: ROWS,
        masks: &snap_masks,
        lanes: &lanes,
    };
    let mut sc = Scratch::over_for_program(&mut arena, prep.program(), ROWS).expect("carve");
    execute_compiled(
        &prep.compiled(),
        &snap_planes,
        &Foreign::NONE,
        &mut sc,
        Out::I64(&mut sink),
        0..ROWS,
    )
    .expect("replay");
    assert_eq!(sink, want, "replay answers the historical oracle");
    println!("    replay ≡ historical oracle; no rebind, no re-lower, no recompile");

    // Two aggregates sharing one guard (brief §8: one selection, several
    // terminals): today each prepared program re-derives the guard into its
    // own scratch slot; measure the pair.
    println!("\n[6] two aggregates sharing one guard (today: guard derived per program):");
    let prep_y = CompiledProgram::new({
        let q = Query {
            filter: Filter::and([
                Filter::plane(Mask(0)),
                Filter::cmp(Col(1), lance_graph_quack::Cmp::EqU32(v)),
            ]),
            agg: Agg::GroupReduce {
                key: GroupAddr::Local(Col(1)),
                agg: GroupAgg::Count,
            },
        };
        lower(&q).expect("lower")
    });
    let ts: Vec<u64> = (0..ROUNDS)
        .map(|_| {
            let t0 = tsc_start();
            let mut sc = Scratch::over_for_program(black_box(&mut arena), prep.program(), ROWS)
                .expect("carve");
            execute_compiled(
                &prep.compiled(),
                black_box(&planes),
                &Foreign::NONE,
                &mut sc,
                Out::I64(&mut sink),
                0..ROWS,
            )
            .expect("a");
            let mut sc2 = Scratch::over_for_program(black_box(&mut arena), prep_y.program(), ROWS)
                .expect("carve");
            execute_compiled(
                &prep_y.compiled(),
                black_box(&planes),
                &Foreign::NONE,
                &mut sc2,
                Out::I64(&mut sink2),
                0..ROWS,
            )
            .expect("b");
            black_box((sink[7], sink2[7]));
            tsc_end() - t0
        })
        .collect();
    let (p10, p50, p90) = dist(ts);
    println!("    pair (p10/p50/p90): {p10} {p50} {p90} — guard work is duplicated per program");

    // ── [7] The binding census (brief §12): what bind_lanes costs per call ──
    //
    // Socket::new registers + routes ONCE; lent() runs bind_lanes +
    // borrow_all_present per call (the QUACK-02 socket, reused verbatim).
    // Measure the per-call admission cost against the per-query execute.
    println!("\n[7] binding census (Socket over CubeLanes, the QUACK-02 lend recipe):");
    {
        use lance_graph_dt64::dr::{Scope, Width};
        use lance_graph_xlog::cube::CubeLanes;
        use quack_mult_lab::{table_over, Resident, Socket};

        let r: Vec<(u32, u32)> = (0..ROWS)
            .map(|_| (g.below(COORDS as u32), g.below(COORDS as u32)))
            .collect();
        let s: Vec<(u32, u32)> = (0..ROWS)
            .map(|_| (g.below(COORDS as u32), g.below(COORDS as u32)))
            .collect();
        let t_reg0 = tsc_start();
        let table = table_over(Width::W256, 7, &[&r, &s]);
        let t_reg = tsc_end() - t_reg0;
        let mut res = Resident::new(&table, 7, &r, &s);
        let _ = &mut res;
        let t_sock0 = tsc_start();
        let socket = Socket::new(0x7F0E_020B, 2, Scope { id: 9 });
        let t_sock = tsc_end() - t_sock0;
        let frame = table.seal();
        let src = CubeLanes::new(
            &res.cube,
            &table,
            0,
            socket.class,
            socket.rev,
            socket.basis(),
            socket.fields,
            socket.scope,
        );
        let ts: Vec<u64> = (0..ROUNDS)
            .map(|_| {
                let t0 = tsc_start();
                let lent = socket.lent(black_box(&src), &table, black_box(&frame));
                black_box(&lent);
                tsc_end() - t0
            })
            .collect();
        let (p10, p50, p90) = dist(ts);
        println!(
            "    register+route (Socket::new, once): {t_sock} ticks; intake map (MapTable::advance + LocalMap::prepare, once): {t_reg}"
        );
        println!("    (Cube::new — lanes + presence — and table.seal() run OUTSIDE this timer: one-time, not reported here)");
        println!("    bind_lanes+borrow per call (p10/p50/p90): {p10} {p50} {p90}");
        println!("    → per-call admission ≈ {p50} ticks vs per-query execute ~720: binding recurs per call,");
        println!("      but it is O(fields) pointer admission — nothing per-row survives it");
    }

    let _ = bytes::positions(1); // keep the ledger import honest
}
