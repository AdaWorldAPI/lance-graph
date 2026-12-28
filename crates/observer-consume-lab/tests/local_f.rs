//! Section F: local interaction over 16 binary causes — dependency analysis,
//! local factor tables, conditional independence and negative controls.

use observer_consume_lab::local::*;
use observer_consume_lab::worlds::SUBSETS;
use std::time::Instant;

fn pack_pair(a: i64, b: i64) -> i64 {
    (a << 32) | (b & 0xFFFF_FFFF)
}

/// Exhaustive verification that a local factor table reproduces target `f(w)`
/// for ALL 65,536 global configurations (unrelated dimensions kept factorized).
fn assert_local_matches_everywhere(table: &[i64], support: &[usize], f: &dyn Fn(u16) -> i64) {
    for w in 0..SUBSETS {
        assert_eq!(
            local_lookup(table, support, w as u16),
            f(w as u16),
            "mismatch at w={w}"
        );
    }
}

#[test]
fn f1_independent_local_decisions_keep_unrelated_dimensions_factorized() {
    // S1 and S2 disjoint; demanded observation is the PAIR (g1(w_S1), g2(w_S2)).
    let s1 = vec![0usize, 2, 5]; // k1 = 3 -> 8 combos
    let s2 = vec![7usize, 9, 11, 14]; // k2 = 4 -> 16 combos
    let g1 = |w: u16| -> i64 {
        let s: i64 = (0..s1.len())
            .map(|i| ((w >> s1[i]) & 1) as i64 * (i as i64 + 1))
            .sum();
        if s >= 4 {
            s * 2
        } else {
            0
        }
    };
    let s2_w = [7usize, 9, 11, 14];
    let g2 = |w: u16| -> i64 {
        let s: i64 = s2_w
            .iter()
            .enumerate()
            .map(|(i, &p)| ((w >> p) & 1) as i64 * (i as i64 + 3))
            .sum();
        (s - 9).abs()
    };
    let pair_obs = |w: u16| -> i64 { pack_pair(g1(w), g2(w)) };

    // 1. Exact dependency analysis on the pair-observation finds union S1 U S2 (k = 7).
    let full_table: Vec<i64> = (0..SUBSETS).map(|w| pair_obs(w as u16)).collect();
    let arr: &[i64; SUBSETS] = full_table.as_slice().try_into().unwrap();
    let t0 = Instant::now();
    let (support, comparisons) = exact_support_full_scan(arr);
    let scan_ns = t0.elapsed().as_nanos();
    let mut union = s1.clone();
    union.extend(&s2);
    union.sort_unstable();
    assert_eq!(support, union);

    // 2. Joint factor over union S1 U S2 needs 2^7 = 128 combinations;
    //    keeping independent local factors separate needs ONLY 2^3 + 2^4 = 24!
    let joint_table = build_local_table(&pair_obs, &support);
    let t1 = build_local_table(&g1, &s1);
    let t2 = build_local_table(&g2, &s2);
    assert_eq!(joint_table.len(), 128);
    assert_eq!(t1.len() + t2.len(), 24);

    // Exhaustive verification of the pair observation from the two small local tables.
    for w in 0..SUBSETS {
        let w16 = w as u16;
        let local_pair = pack_pair(local_lookup(&t1, &s1, w16), local_lookup(&t2, &s2, w16));
        assert_eq!(local_pair, pair_obs(w16));
    }
    eprintln!("F1_EVIDENCE union_support={} joint_table_entries={} factorized_entries={} full_scan_comparisons={} scan_ns={}",
              support.len(), joint_table.len(), t1.len() + t2.len(), comparisons, scan_ns);
}

#[test]
fn f2_overlapping_causal_subsets_pair_and_downstream_h() {
    let s1 = vec![0usize, 1, 2, 3];
    let s2 = vec![2usize, 3, 4, 5]; // overlaps on {2, 3}
    let d1 = |w: u16| -> i64 {
        let z: i64 = (0..4)
            .map(|i| ((w >> s1[i]) & 1) as i64 * (i as i64 + 2))
            .sum();
        (z - 6).max(0)
    };
    let d2 = |w: u16| -> i64 {
        let z: i64 = (0..4)
            .map(|i| ((w >> s2[i]) & 1) as i64 * (i as i64 + 1))
            .sum();
        if z > 7 {
            z
        } else {
            7 - z
        }
    };
    let h = |a: i64, b: i64| a * b - a; // downstream decision coupling d1 and d2

    let t1 = build_local_table(&d1, &s1);
    let t2 = build_local_table(&d2, &s2);
    assert_eq!(t1.len() + t2.len(), 32); // 2^4 + 2^4 = 32 vs 2^16 global or 2^6 joint
    for w in 0..SUBSETS {
        let w16 = w as u16;
        let l1 = local_lookup(&t1, &s1, w16);
        let l2 = local_lookup(&t2, &s2, w16);
        assert_eq!((l1, l2), (d1(w16), d2(w16)));
        // Downstream coupling h(d1, d2) ALSO preserved: it depends on w only via (d1, d2).
        assert_eq!(h(l1, l2), h(d1(w16), d2(w16)));
    }
    // Cost of JOINT factor on S1 U S2 would be 2^6 = 64; two overlapping local factors = 32.
}

#[test]
fn f3_threshold_saturation_relu_and_observer_invisible_cause() {
    let active = vec![0usize, 2, 4, 6, 8, 10]; // k = 6 true causes
    let weights = [3i64, 5, 7, 11, 13, 17];
    let consumer = |w: u16| -> i64 {
        let z: i64 = active
            .iter()
            .enumerate()
            .map(|(i, &p)| ((w >> p) & 1) as i64 * weights[i])
            .sum();
        (z - 25).clamp(0, 45) // ReLU threshold at 25 then saturation at 45
    };
    // Add causes 11 and 15 to the input that only affect an UNOBSERVED internal channel:
    // demanded observation `consumer` never reads bits 11 or 15 -> dependency scan excludes them.
    let full: Vec<i64> = (0..SUBSETS).map(|w| consumer(w as u16)).collect();
    let arr: &[i64; SUBSETS] = full.as_slice().try_into().unwrap();
    let (support, _) = exact_support(arr);
    assert_eq!(support, active);
    let local = build_local_table(&consumer, &support);
    assert_eq!(local.len(), 64); // 2^6 = 64 vs 2^16 = 65,536 (1024x fewer evaluations)
    assert_local_matches_everywhere(&local, &support, &consumer);
}

#[test]
fn f4_feedback_and_decisions_changing_subsequent_dependencies_plus_frozen_negative_control() {
    // Early causes decide regime r; regime r changes which later causes connect to output.
    let early = vec![0usize, 1, 2];
    let late = vec![6usize, 7, 8, 9];
    let consumer = |w: u16| -> i64 {
        let e: i64 = early.iter().map(|&p| ((w >> p) & 1) as i64).sum();
        let r = if e >= 2 { 1 } else { 0 }; // early decision threshold
        let l: i64 = late
            .iter()
            .map(|&p| ((w >> p) & 1) as i64 * (1 + (p % 3) as i64))
            .sum();
        if r == 1 {
            (e + l * 2 - 5).max(0)
        } else {
            (e * 3 + l % 2).min(6)
        } // nonlinear switch
    };
    let full: Vec<i64> = (0..SUBSETS).map(|w| consumer(w as u16)).collect();
    let arr: &[i64; SUBSETS] = full.as_slice().try_into().unwrap();
    let (support, _) = exact_support(arr);
    let mut union = early.clone();
    union.extend(&late);
    union.sort_unstable();
    assert_eq!(support, union);
    // Union local table (2^7 = 128) preserves F(w) for ALL 65,536 w including feedback transitions.
    let local = build_local_table(&consumer, &support);
    assert_eq!(local.len(), 128);
    assert_local_matches_everywhere(&local, &support, &consumer);

    // NEGATIVE CONTROL: dependency analysis run ONLY at baseline regime r=0 (early bits 0)
    // misses the late causes that connect ONLY when early decision r=1.
    let baseline_only_out: Vec<i64> = (0..SUBSETS).map(|w| consumer((w as u16) & 0b111)).collect();
    // Restrict to configurations where early=0 (r=0): compute support over that slice alone.
    let mut base_ctx_dep = Vec::new();
    for m in 0..16 {
        let mut depends = false;
        for w in 0..SUBSETS {
            if (w & 0b111) == 0
                && (w & (1 << m)) == 0
                && consumer(w as u16) != consumer((w | (1 << m)) as u16)
            {
                depends = true;
            }
        }
        if depends {
            base_ctx_dep.push(m);
        }
    }
    let _ = baseline_only_out;
    let frozen_table = build_local_table(&consumer, &base_ctx_dep);
    let mut frozen_wrong = 0usize;
    for w in 0..SUBSETS {
        if local_lookup(&frozen_table, &base_ctx_dep, w as u16) != consumer(w as u16) {
            frozen_wrong += 1;
        }
    }
    assert!(
        !base_ctx_dep.contains(&7),
        "cause 7 is invisible in baseline regime r=0"
    );
    assert!(
        frozen_wrong > 0,
        "baseline-context dependency freeze must fail when decisions gate connectivity"
    );
    eprintln!(
        "F4_EVIDENCE global_support_k={} baseline_dep_k={} frozen_factor_wrong={}",
        support.len(),
        base_ctx_dep.len(),
        frozen_wrong
    );
}

#[test]
fn f5_shared_resource_contention_refuses_to_shrink() {
    // Contention for a common budget pool: every cause can tip the pooled sum,
    // so exact global support is all 16 and local factorization saves NOTHING.
    let weights: Vec<i64> = (1..=16).map(i64::from).collect();
    let consumer = |w: u16| -> i64 {
        let total: i64 = weights
            .iter()
            .enumerate()
            .map(|(i, &u)| ((w >> i) & 1) as i64 * u)
            .sum();
        total.min(40)
    };
    let full: Vec<i64> = (0..SUBSETS).map(|w| consumer(w as u16)).collect();
    let arr: &[i64; SUBSETS] = full.as_slice().try_into().unwrap();
    let (support, _) = exact_support(arr);
    assert_eq!(support.len(), 16);
    assert_eq!(1usize << support.len(), SUBSETS); // savings ratio 1.0, honestly reported
}

#[test]
fn f6_observer_change_and_intervention_dependent_connectivity_invalidate_stale_subsets() {
    // Channel A depends on {0,1,2,3}; channel B depends on {9,10,11}.
    let ch_a = |w: u16| -> i64 { ((w & 0b1111) as i64).count_ones() as i64 * 3 };
    let ch_b = |w: u16| -> i64 {
        let s: i64 = [9, 10, 11].iter().map(|&p| ((w >> p) & 1) as i64).sum();
        if s == 2 {
            5
        } else {
            s
        }
    };
    let table_a = build_local_table(&ch_a, &[0, 1, 2, 3]);
    let mut stale_for_b = 0usize;
    for w in 0..SUBSETS {
        if local_lookup(&table_a, &[0, 1, 2, 3], w as u16) != ch_b(w as u16) {
            stale_for_b += 1;
        }
    }
    assert!(
        stale_for_b > 40_000,
        "observer-dependent subset A cannot be reused for observer B"
    );
    let full_b: Vec<i64> = (0..SUBSETS).map(|w| ch_b(w as u16)).collect();
    let arr_b: &[i64; SUBSETS] = full_b.as_slice().try_into().unwrap();
    let (support_b, _) = exact_support(arr_b);
    assert_eq!(support_b, vec![9, 10, 11]); // recomputed observer dependency finds exact k=3

    // Intervention-dependent connectivity: cause 5 enables edge from cause 2 to consumer.
    // Intervention I0 pins cause 5 = 0; intervention I1 allows cause 5 = 1.
    let consumer = |w: u16| -> i64 {
        let e5 = ((w >> 5) & 1) as i64;
        let e2 = ((w >> 2) & 1) as i64;
        let base = ((w & 0b11) as i64) * 2; // causes 0,1 always connected
        base + e5 * e2 * 10
    };
    // Support certified ONLY under I0 (where bit 5 is clamped to 0):
    let mut s_i0 = Vec::new();
    for m in 0..16 {
        let mut dep = false;
        if m == 5 {
            continue;
        } // intervention I0 pins cause 5 to 0: not a free variable under I0
        for w in 0..SUBSETS {
            if w & (1 << 5) != 0 {
                continue;
            } // domain of intervention I0: cause 5 = 0
            if (w & (1 << m)) == 0
                && (w & (1 << 5)) == 0
                && consumer(w as u16) != consumer((w | (1 << m)) as u16)
            {
                dep = true;
            }
        }
        if dep {
            s_i0.push(m);
        }
    }
    assert_eq!(s_i0, vec![0, 1]); // under I0, cause 2 is invisible
                                  // Global support over ALL interventions {0,1}^16 includes {0,1,2,5} and is sound globally.
    let full: Vec<i64> = (0..SUBSETS).map(|w| consumer(w as u16)).collect();
    let arr: &[i64; SUBSETS] = full.as_slice().try_into().unwrap();
    let (s_global, _) = exact_support(arr);
    assert_eq!(s_global, vec![0, 1, 2, 5]);
    let global_table = build_local_table(&consumer, &s_global);
    assert_local_matches_everywhere(&global_table, &s_global, &consumer);
    // Reusing I0-certified support under I1 fails exactly when cause 5 enables the edge.
    let i0_table = build_local_table(&consumer, &s_i0);
    let mut i1_wrong = 0usize;
    for w in 0..SUBSETS {
        if w & (1 << 5) != 0 && local_lookup(&i0_table, &s_i0, w as u16) != consumer(w as u16) {
            i1_wrong += 1;
        }
    }
    assert_eq!(i1_wrong, 16384); // 2^14 masks with both cause 2 and cause 5 set
}

#[test]
fn f7_negative_control_baseline_sensitivity_misses_and_interaction_and_magic_sets_note() {
    // F(a, b) = a AND b on causes {0, 3}: at baseline (0,0), flipping a or b alone gives 0 -> 0.
    // Baseline-local sensitivity concludes k=0 (support empty -> ONE combination 2^0 = 1).
    let f_and = |w: u16| -> i64 { ((w & 1) & ((w >> 3) & 1)) as i64 };
    let mut baseline_support = Vec::new();
    for m in [0usize, 3] {
        let flipped = f_and(1 << m);
        if flipped != f_and(0) {
            baseline_support.push(m);
        }
    }
    assert_eq!(baseline_support.len(), 0); // baseline sensitivity sees NOTHING

    // Exact global pairwise-flip certificate finds true support {0, 3} (k = 2, 2^2 = 4 combos).
    let full: Vec<i64> = (0..SUBSETS).map(|w| f_and(w as u16)).collect();
    let arr: &[i64; SUBSETS] = full.as_slice().try_into().unwrap();
    let (support, comparisons) = exact_support(arr);
    assert_eq!(support, vec![0, 3]);
    assert_eq!(1usize << support.len(), 4);
    let local = build_local_table(&f_and, &support);
    assert_local_matches_everywhere(&local, &support, &f_and);

    // How many of 65,536 global configurations does the k=0 baseline factor get wrong?
    let wrong_baseline = (0..SUBSETS)
        .filter(|&w| f_and(w as u16) != f_and(0))
        .count();
    assert_eq!(wrong_baseline, 16384); // 2^14 configurations with both a=1 and b=1

    // COORDINATION NOTE FOR XLOG (Magic Sets): baseline-demand pruning resembles
    // baseline-only sensitivity. Like `carrier_pass.py` exact_word_sufficiency checking
    // ALL admitted intervention words rather than one state, Magic Sets demand must
    // close over admitted intervention/correlation contexts; our exhaustive global
    // certificate is the ground-truth oracle that certifies a proposed causal subset.
    eprintln!("F7_EVIDENCE global_certificate_comparisons={comparisons} wrong_under_k0_factor={wrong_baseline}");
}
