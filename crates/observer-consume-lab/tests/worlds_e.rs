#![allow(clippy::needless_range_loop, clippy::redundant_clone)] // oracle/world column loops indexed explicitly for clarity
//! Section E: Worlds16 — two independent execution modes and invalidation boundaries.

use observer_consume_lab::worlds::*;
use std::time::Instant;

fn base_matrix(n: usize) -> Vec<u8> {
    (0..n * n).map(|i| ((i * 7 + i / 3) % 4) as u8).collect()
}

fn decode_column(planes: &[Vec<u8>], row: usize, q: usize) -> i64 {
    let mut v = 0i64;
    for (p, pl) in planes.iter().enumerate() {
        v += i64::from(pl[row * 16 + q]) << (8 * p);
    }
    v
}

#[test]
fn mode1_complete_worlds_exact_limbs_and_refusals() {
    let n = 24usize;
    let base = base_matrix(n);
    let mut raw_edits = Vec::new();
    for q in 0..WORLDS {
        for k in 0..30 {
            let r = (k * 3 + q * 5) % n;
            let c = (k * 7 + q * 2) % n;
            let d = if (k + q) % 3 == 0 { -1 } else { 1 };
            raw_edits.push(Edit {
                row: r,
                col: c,
                delta: d,
                world_mask: 1 << q,
            });
            // Many edits shared across several worlds so cross-world merge paths run.
            if k % 5 == 0 {
                raw_edits.push(Edit {
                    row: r,
                    col: (c + 1) % n,
                    delta: 1,
                    world_mask: 0b1010_0101_1111_0001u16,
                });
            }
        }
    }
    // Sanitize proposed world edits to cells that stay in 0..=255 before admit();
    // admit() itself refusing raw invalid proposals is tested in negative controls below.
    let mut merged = merge_world_edits(n, &raw_edits).unwrap();
    for q in 0..WORLDS {
        merged[q].retain(|&(r, c, d)| {
            let v = i64::from(base[r * n + c]) + i64::from(d);
            (0..=255).contains(&v)
        });
    }
    let limbs = 6usize;
    // Run 4 hops with admit() before each hop (per-hop ub update).
    let mut planes = vec![vec![0u8; n * WORLDS]; 2]; // initial counts in 0..=1 (2 limbs)
    for t in 0..n {
        for q in 0..WORLDS {
            let init = if (t + q) % 3 == 0 { 1u8 } else { 0u8 };
            planes[0][t * WORLDS + q] = init;
        }
    }
    let oracles: Vec<Vec<Vec<i64>>> = (0..WORLDS)
        .map(|q| {
            let init_col: Vec<i64> = (0..n)
                .map(|t| i64::from(planes[0][t * WORLDS + q]))
                .collect();
            mode1_oracle_column(&base, n, &merged, q, &init_col, 4)
        })
        .collect();
    let mut state_ub = 1i128;
    for h in 0..4 {
        state_ub = admit_worlds(&base, n, &merged, limbs, state_ub).unwrap();
        mode1_hop(&base, n, &merged, &mut planes, limbs, h, false).unwrap();
        for q in 0..WORLDS {
            for r in 0..n {
                assert_eq!(
                    decode_column(&planes, r, q),
                    oracles[q][h + 1][r],
                    "mismatch world {q} row {r} hop {}",
                    h + 1
                );
            }
        }
    }

    // NEGATIVE CONTROL 1: skipping D[q] on hop 0 loses the changes permanently.
    let mut bad_planes = vec![vec![0u8; n * WORLDS]; 2];
    for t in 0..n {
        for q in 0..WORLDS {
            bad_planes[0][t * WORLDS + q] = if (t + q) % 3 == 0 { 1 } else { 0 };
        }
    }
    let mut wrong = 0usize;
    for h in 0..4 {
        mode1_hop(&base, n, &merged, &mut bad_planes, limbs, h, true).unwrap();
        for q in 0..WORLDS {
            for r in 0..n {
                if decode_column(&bad_planes, r, q) != oracles[q][h + 1][r] {
                    wrong += 1;
                }
            }
        }
    }
    assert!(wrong > 0, "skipping D on hop 0 must corrupt counts");

    // NEGATIVE CONTROL 2: unmerged duplicate edit on same (row,col) of one world refused.
    let mut unmerged = merged.clone();
    unmerged[3].push((0, 0, 1));
    unmerged[3].push((0, 0, -1));
    assert_eq!(
        admit_worlds(&base, n, &unmerged, limbs, 1),
        Err(LimbRefusal::DuplicateUnmergedEdit {
            world: 3,
            row: 0,
            col: 0
        })
    );

    // NEGATIVE CONTROL 3: world multiplicity outside 0..=255 refused before execution.
    let mut oob = merged.clone();
    let free_cell = (0..n)
        .flat_map(|r| (0..n).map(move |c| (r, c)))
        .find(|&(r, c)| !oob[2].iter().any(|&(er, ec, _)| er == r && ec == c))
        .unwrap();
    oob[2].push((free_cell.0, free_cell.1, 256));
    let r_oob = admit_worlds(&base, n, &oob, limbs, 1);
    assert!(
        matches!(r_oob, Err(LimbRefusal::MultiplicityOutOfByte { .. })),
        "got {r_oob:?}"
    );

    // NEGATIVE CONTROL 4: limb capacity / <2^62 fit refusal.
    assert!(matches!(
        admit_worlds(&base, n, &merged, 1, 1000),
        Err(LimbRefusal::DigitCapacity { .. })
    ));
    assert_eq!(
        admit_worlds(&base, n, &merged, limbs, 1i128 << 61),
        Err(LimbRefusal::TotalBoundExceeded)
    );
}

#[test]
fn nonlinear_boundary_step_exact_when_columns_hold_complete_worlds() {
    // Correction verified in #2524 README: a nonlinear step applied at hop boundary per
    // world is EXACT when each column carries its world's full state.
    let n = 16usize;
    let a: Vec<i64> = (0..n * n).map(|i| ((i * 13) % 5) as i64 - 2).collect();
    let init: Vec<i64> = (0..n).map(|i| (i % 4) as i64 - 1).collect();
    // 16 complete-world state columns (plain i64 column storage here, checking math law).
    let mut cols = vec![init.clone(); WORLDS];
    for q in 0..WORLDS {
        for r in 0..n {
            cols[q][r] += (q % 3) as i64; // distinct complete states per world
        }
    }
    for _hop in 0..4 {
        for q in 0..WORLDS {
            let mut nxt = mat_vec(&a, n, &cols[q]);
            for v in &mut nxt {
                if *v < 0 {
                    *v = 0;
                } // per-world ReLU at hop boundary
            }
            cols[q] = nxt;
        }
    }
    // Independent per-world scalar oracle.
    for q in 0..WORLDS {
        let mut x: Vec<i64> = init.iter().map(|&v| v + (q % 3) as i64).collect();
        for _ in 0..4 {
            x = mat_vec(&a, n, &x).into_iter().map(|v| v.max(0)).collect();
        }
        assert_eq!(cols[q], x);
    }
}

#[test]
fn mode2_sixteen_basis_causes_sixty_five_thousand_subsets_and_boundaries() {
    let n = 12usize;
    let hops = 4usize;
    let a: Vec<i64> = (0..n * n)
        .map(|i| {
            if i % n == i / n {
                1
            } else {
                ((i * 5) % 5) as i64 - 2
            }
        })
        .collect();
    let x0: Vec<i64> = (0..n).map(|i| (i % 5) as i64).collect();
    let impulse: Vec<Vec<i64>> = (0..WORLDS)
        .map(|m| (0..n).map(|r| ((m + r * 3) % 9) as i64 - 4).collect())
        .collect();
    let impulse_hop: Vec<usize> = (0..WORLDS).map(|m| m % hops).collect();
    let obs: Vec<i64> = (0..n).map(|i| (i as i64) + 1).collect();

    let t0 = Instant::now();
    let basis = BasisCauses::prepare(n, hops, a, x0, impulse, impulse_hop, obs);
    let prep_ns = t0.elapsed().as_nanos();

    let t1 = Instant::now();
    let mut z_table = [0i64; SUBSETS];
    basis.combine_all_table(&mut z_table);
    let combine_all_ns = t1.elapsed().as_nanos();

    // Exhaustive independent oracle across ALL 65,536 subsets, boundary nonlinear g.
    let t2 = Instant::now();
    let mut mismatches_linear = 0usize;
    let mut mismatches_boundary_relu = 0usize;
    let mut mismatches_boundary_sat = 0usize;
    for w in 0..SUBSETS {
        let w16 = w as u16;
        let oracle_z = basis.oracle_world(w16, false, None);
        assert_eq!(
            z_table[w], oracle_z,
            "linear basis superposition wrong at w={w}"
        );
        if basis.combine(w16) != oracle_z {
            mismatches_linear += 1;
        }
        if basis.observe(w16, relu_threshold) != relu_threshold(oracle_z) {
            mismatches_boundary_relu += 1;
        }
        if basis.observe(w16, saturate) != saturate(oracle_z) {
            mismatches_boundary_sat += 1;
        }
    }
    let exhaustive_oracle_and_checks_ns = t2.elapsed().as_nanos();

    assert_eq!(mismatches_linear, 0);
    assert_eq!(mismatches_boundary_relu, 0);
    assert_eq!(mismatches_boundary_sat, 0);

    // NEGATIVE CONTROL B: IN-LOOP nonlinearity invalidates precomputed linear basis reuse.
    let mut in_loop_mismatches = 0usize;
    for w in 0..SUBSETS {
        let oracle_nl = basis.oracle_world(w as u16, true, None);
        if basis.combine(w as u16) != oracle_nl {
            in_loop_mismatches += 1;
        }
    }
    assert!(
        in_loop_mismatches > 0,
        "in-loop ReLU must break linear basis combination"
    );

    // NEGATIVE CONTROL C: causes that perturb the OPERATOR A (intervention-dependent
    // matrix A_w = A + sum D_m) break fixed-A vector-basis reuse for multi-cause worlds.
    let op_deltas: Vec<Vec<i64>> = (0..WORLDS)
        .map(|m| {
            let mut d = vec![0i64; n * n];
            d[(m % n) * n + ((m * 3 + 1) % n)] = 2; // rank-1 edge weight intervention
            d
        })
        .collect();
    // Singleton total operator responses x_H(A + D_m, x0) - x_H(A, x0).
    let base_xh = propagate_operator(&basis.a, &basis.base_x0, n, hops);
    let mut singleton_delta = vec![0i64; WORLDS * n];
    for m in 0..WORLDS {
        let mut am = basis.a.clone();
        for k in 0..n * n {
            am[k] += op_deltas[m][k];
        }
        let xm = propagate_operator(&am, &basis.base_x0, n, hops);
        for r in 0..n {
            singleton_delta[m * n + r] = xm[r] - base_xh[r];
        }
    }
    let mut multi_cause_checks = 0usize;
    let mut operator_mismatches = 0usize;
    let mut single_operator_mismatches = 0usize;
    for w in 1..SUBSETS {
        let mut aw = basis.a.clone();
        let mut pred = base_xh.clone();
        for m in 0..WORLDS {
            if w & (1 << m) != 0 {
                for k in 0..n * n {
                    aw[k] += op_deltas[m][k];
                }
                for r in 0..n {
                    pred[r] += singleton_delta[m * n + r];
                }
            }
        }
        let actual = propagate_operator(&aw, &basis.base_x0, n, hops);
        let wrong = pred != actual;
        if w.count_ones() == 1 {
            if wrong {
                single_operator_mismatches += 1;
            }
        } else {
            multi_cause_checks += 1;
            if wrong {
                operator_mismatches += 1;
            }
        }
    }
    assert_eq!(
        single_operator_mismatches, 0,
        "first-order sum of singleton total responses is exact for single cause"
    );
    assert!(
        operator_mismatches > multi_cause_checks / 2,
        "cross terms D_e A D_f invalidate operator perturbation reuse"
    );

    eprintln!(
        "WORLDS_E_EVIDENCE prep_ns={} combine_all_65536_ns={} exhaustive_oracle_65536_checks_ns={} boundary_mismatches=0 in_loop_relu_wrong={} operator_perturbation_wrong={}/{}",
        prep_ns, combine_all_ns, exhaustive_oracle_and_checks_ns, in_loop_mismatches, operator_mismatches, multi_cause_checks
    );
}

fn propagate_operator(a: &[i64], x0: &[i64], n: usize, hops: usize) -> Vec<i64> {
    let mut x = x0.to_vec();
    for _ in 0..hops {
        x = mat_vec(a, n, &x);
    }
    x
}

#[test]
fn codex_review_carry_limb_growth_and_merge_overflow_regressions() {
    // Regression 1 (P2 carry): multi-limb carry must emit ALL carry limbs, not
    // just `carry as u8`. base=255 everywhere, initial state 255 in limb 0:
    // hop sum = 2 * 255 * 255 = 130,050 -> limbs [2, 252, 1] (64,514 was old bug).
    let n = 2usize;
    let base = vec![255u8; n * n];
    let merged: [Vec<(usize, usize, i32)>; WORLDS] = Default::default();
    let limbs = 6usize;
    assert_eq!(
        admit_worlds(&base, n, &merged, limbs, 255).unwrap(),
        130_050
    );
    let mut planes = vec![vec![255u8; n * WORLDS]];
    mode1_hop(&base, n, &merged, &mut planes, limbs, 0, false).unwrap();
    assert_eq!(planes.len(), 3);
    for q in 0..WORLDS {
        for r in 0..n {
            assert_eq!(decode_column(&planes, r, q), 130_050);
        }
    }

    // Overflow beyond admitted limbs_held is refused rather than dropping carry.
    let mut tight_planes = vec![vec![255u8; n * WORLDS]];
    assert!(matches!(
        mode1_hop(&base, n, &merged, &mut tight_planes, 2, 0, false),
        Err(LimbRefusal::DigitCapacity { held: 2, .. })
    ));

    // Regression 2 (P2 merge): [i32::MAX, i32::MAX, 2] merged in i32 wraps to 0
    // in release and would admit a zero cell; i64 merge refuses typed instead.
    let bad = [
        Edit {
            row: 0,
            col: 0,
            delta: i32::MAX,
            world_mask: 1,
        },
        Edit {
            row: 0,
            col: 0,
            delta: i32::MAX,
            world_mask: 1,
        },
        Edit {
            row: 0,
            col: 0,
            delta: 2,
            world_mask: 1,
        },
    ];
    assert_eq!(
        merge_world_edits(2, &bad),
        Err(LimbRefusal::MergedDeltaOverflow {
            world: 0,
            row: 0,
            col: 0,
            value: 4_294_967_296,
        })
    );

    // Signed cancellation past i32 extremes narrows cleanly to exact i32 result.
    let cancel = [
        Edit {
            row: 0,
            col: 0,
            delta: i32::MAX,
            world_mask: 1,
        },
        Edit {
            row: 0,
            col: 0,
            delta: i32::MIN,
            world_mask: 1,
        },
        Edit {
            row: 0,
            col: 0,
            delta: 1,
            world_mask: 1,
        },
    ];
    assert_eq!(merge_world_edits(2, &cancel).unwrap()[0], vec![(0, 0, 0)]);
}

/// Baseline-centered per-cause nonlinear addition:
///   H(w) = g(b) + sum_{m in w} [ g(b + r_m) - g(b) ].
/// The shared baseline b is included exactly once; identity and ALL affine maps
/// g(z) = a*z + c are preserved for every subset size, while genuine nonlinear
/// responses separate H(w) from g(z(w)) on interacting/overlapping causes.
fn baseline_centered_additive(
    g: &dyn Fn(i64) -> i64,
    baseline: i64,
    responses: &[i64; WORLDS],
    w: u16,
) -> i64 {
    let mut acc = g(baseline);
    for (m, &r_m) in responses.iter().enumerate() {
        if w & (1u16 << m) != 0 {
            acc += g(baseline + r_m) - g(baseline);
        }
    }
    acc
}

#[test]
fn nonlinear_superposition_baseline_once_affine_controls_and_nonlinear_witnesses() {
    // Near-threshold fixture (nonzero baseline 10, responses spanning both ReLU
    // threshold 30 and saturation knees -50 / +70). Construct BasisCauses so
    // oracle_world independently propagates baseline + causes (n=1, A=[1]).
    let b: i64 = 10;
    let responses: [i64; WORLDS] = [
        35, -15, 40, -30, 25, -45, 20, -10, 50, -60, 15, -25, 5, -5, 30, -40,
    ];
    let basis = BasisCauses {
        n: 1,
        hops: 1,
        a: vec![1],
        base_x0: vec![b],
        impulse: responses.iter().map(|&r| vec![r]).collect(),
        impulse_hop: vec![0; WORLDS],
        obs: vec![1],
        baseline: b,
        responses,
    };
    assert_ne!(basis.baseline, 0);

    let g_id = |z: i64| z;
    let g_affine = |z: i64| 3 * z - 17; // nontrivial slope AND nonzero offset
    let mut id_wrong = 0usize;
    let mut aff_wrong = 0usize;
    let mut relu_wrong = 0usize;
    let mut relu_single_wrong = 0usize;
    let mut relu_multi_wrong = 0usize;
    let mut sat_wrong = 0usize;
    let mut sat_single_wrong = 0usize;
    let mut sat_multi_wrong = 0usize;
    let mut relu_nonidentity_subsets = 0usize;
    let mut sat_nonidentity_subsets = 0usize;
    let mut overlapping_pair_shared_cause_mismatches = 0usize;

    for w in 0..SUBSETS {
        let w16 = w as u16;
        let oz = basis.oracle_world(w16, false, None);
        assert_eq!(oz, basis.combine(w16), "independent oracle vs linear sum");

        if baseline_centered_additive(&g_id, b, &responses, w16) != oz {
            id_wrong += 1;
        }
        if baseline_centered_additive(&g_affine, b, &responses, w16) != g_affine(oz) {
            aff_wrong += 1;
        }
        let hr = baseline_centered_additive(&relu_threshold, b, &responses, w16);
        let tr = relu_threshold(oz);
        if hr != tr {
            relu_wrong += 1;
            if w16.count_ones() == 1 {
                relu_single_wrong += 1;
            }
            if w16.count_ones() >= 2 {
                relu_multi_wrong += 1;
            }
        }
        let hs = baseline_centered_additive(&saturate, b, &responses, w16);
        let ts = saturate(oz);
        if hs != ts {
            sat_wrong += 1;
            if w16.count_ones() == 1 {
                sat_single_wrong += 1;
            }
            if w16.count_ones() >= 2 {
                sat_multi_wrong += 1;
            }
        }
        if tr != oz {
            relu_nonidentity_subsets += 1;
        }
        if ts != oz {
            sat_nonidentity_subsets += 1;
        }

        // Overlapping causes sharing cause 0 (bit 0 set with popcount >= 2):
        // nonlinear interaction under shared-cause overlap must also fail broadly.
        if (w16 & 1) != 0 && w16.count_ones() >= 2 && hr != tr {
            overlapping_pair_shared_cause_mismatches += 1;
        }
    }

    // Identity and affine positive controls: ZERO mismatches over all 65,536 worlds,
    // despite nonzero baseline and overlapping cause combinations.
    assert_eq!(id_wrong, 0);
    assert_eq!(aff_wrong, 0);

    // Genuine nonlinear separating witnesses (exact verified counts on this fixture).
    assert_eq!(relu_wrong, 62_270);
    assert_eq!(relu_single_wrong, 0);
    assert_eq!(relu_multi_wrong, 62_270);
    assert_eq!(sat_wrong, 22_533);
    assert_eq!(sat_single_wrong, 0);
    assert_eq!(sat_multi_wrong, 22_533);
    assert_eq!(relu_nonidentity_subsets, 63_575);
    assert_eq!(sat_nonidentity_subsets, 65_096);
    assert!(overlapping_pair_shared_cause_mismatches > 0);

    // Concrete hand-computed separating witness on causes {0, 2} (r0=35, r2=40, b=10):
    // joint z = 85 -> relu(85)=55; additive H = relu(10)+[relu(45)-relu(10)]+[relu(50)-relu(10)] = 0+15+20 = 35.
    let w_pair: u16 = (1 << 0) | (1 << 2);
    assert_eq!(relu_threshold(85), 55);
    assert_eq!(
        baseline_centered_additive(&relu_threshold, b, &responses, w_pair),
        35
    );
    assert_eq!(basis.oracle_world(w_pair, false, None), 85);

    // Literal boundary checks independent of production helpers (identity swap fails).
    for &(z, expected) in &[
        (i64::MIN, 0i64),
        (-5, 0),
        (29, 0),
        (30, 0),
        (31, 1),
        (45, 15),
    ] {
        assert_eq!(relu_threshold(z), expected);
    }
    for &(z, expected) in &[
        (i64::MIN, 0i64),
        (i64::MAX, 120),
        (-50, 0),
        (-49, 1),
        (69, 119),
        (70, 120),
    ] {
        assert_eq!(saturate(z), expected);
    }
    eprintln!(
        "NONLINEAR_CONTROL_EVIDENCE id_wrong={} affine_wrong={} relu_additive_wrong={} sat_additive_wrong={} overlapping_shared_cause_wrong={}",
        id_wrong, aff_wrong, relu_wrong, sat_wrong, overlapping_pair_shared_cause_mismatches
    );
}
