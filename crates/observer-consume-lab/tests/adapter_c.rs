//! Sections A (reused physical primitives, scalar oracle parity) and C
//! (observer-dependent participation witnesses 1..9 + BagFold SUM separation).

mod common;

use common::{bind_production, TestSource};
use lance_graph_dt64::LaneRefusal;
use ndarray::simd::{masked_sum_i32, sum_i32_at};
use observer_consume_lab::*;

fn oracle_sum_participating(
    values: &[i32],
    plane: &[u64],
    positions: &[u32],
    semantics: PresenceSemantics,
) -> i64 {
    let mut acc = 0i64;
    for &p in positions {
        let i = p as usize;
        let bit = (plane[i / 64] >> (i % 64)) & 1 != 0;
        let present = match semantics {
            PresenceSemantics::EpistemicBit => bit,
            PresenceSemantics::LaneCodecPolarity => bit || values[i] != 0,
        };
        if present {
            acc += i64::from(values[i]);
        }
    }
    acc
}

fn oracle_count_participating(
    values: &[i32],
    plane: &[u64],
    positions: &[u32],
    semantics: PresenceSemantics,
) -> u64 {
    let mut c = 0u64;
    for &p in positions {
        let i = p as usize;
        let bit = (plane[i / 64] >> (i % 64)) & 1 != 0;
        let present = match semantics {
            PresenceSemantics::EpistemicBit => bit,
            PresenceSemantics::LaneCodecPolarity => bit || values[i] != 0,
        };
        if present {
            c += 1;
        }
    }
    c
}

#[test]
fn a_scalar_oracle_parity_and_dirty_tail_refusals() {
    let mut seed = 0x9E3779B97F4A7C15u64;
    let mut rnd = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for &n in &[1usize, 63, 64, 65, 130, 500] {
        for &sem in &[
            PresenceSemantics::EpistemicBit,
            PresenceSemantics::LaneCodecPolarity,
        ] {
            let values: Vec<i32> = (0..n).map(|_| (rnd() % 2001) as i32 - 1000).collect();
            // Deliberately DIRTY tail bits in final word.
            let mut plane: Vec<u64> = (0..n.div_ceil(64)).map(|_| rnd()).collect();
            if n % 64 != 0 {
                plane[n / 64] |= !((1u64 << (n % 64)) - 1);
            }
            let frame_store =
                lance_graph_dt64::dr::FrameStore::new(lance_graph_dt64::dr::FrameRevisions {
                    source: 1,
                    relation_map: 1,
                    coordinates: 1,
                });
            let frame = frame_store.seal();
            let current = CurrentRead {
                frames: &frame_store,
                under: &frame,
            };
            let lane = LaneView {
                values: &values,
                presence: Some(&plane),
                presence_semantics: sem,
            };
            // Word popcount is only defined on EpistemicBit and must ignore dirty tail bits.
            if sem == PresenceSemantics::EpistemicBit {
                let expected: u64 = values
                    .iter()
                    .enumerate()
                    .map(|(i, _)| u64::from(((plane[i / 64] >> (i % 64)) & 1) != 0))
                    .sum();
                assert_eq!(popcount_participating(&plane, None, n).unwrap(), expected);
            }
            for &plen in &[0usize, 1, 17, 250] {
                let positions: Vec<u32> = (0..plen).map(|_| (rnd() % n as u64) as u32).collect();
                let c = count_ordinals_participating(&lane, &positions, &current).unwrap();
                let s = sum_ordinals_participating(&lane, &positions, &current).unwrap();
                assert_eq!(
                    c,
                    oracle_count_participating(&values, &plane, &positions, sem)
                );
                assert_eq!(
                    s,
                    oracle_sum_participating(&values, &plane, &positions, sem)
                );
            }
        }
        // Out of range refused with exact offending position; dirty tail bit 1 does not admit it.
        let values = vec![1i32, 2, 3];
        let plane = [0b1111u64]; // bits 3..63 dirty 1
        let fs = lance_graph_dt64::dr::FrameStore::new(lance_graph_dt64::dr::FrameRevisions {
            source: 1,
            relation_map: 1,
            coordinates: 1,
        });
        let f = fs.seal();
        let current = CurrentRead {
            frames: &fs,
            under: &f,
        };
        let lane = LaneView {
            values: &values,
            presence: Some(&plane),
            presence_semantics: PresenceSemantics::EpistemicBit,
        };
        assert_eq!(
            count_ordinals_participating(&lane, &[0, 3], &current),
            Err(ConsumeRefusal::OutOfRange { position: 3 })
        );
        assert_eq!(
            sum_ordinals_direct(&lane, &[2, 9], &current),
            Err(ConsumeRefusal::OutOfRange { position: 9 })
        );
        // Wrong-length mask refused up front.
        let short_lane = LaneView {
            values: &vec![0; 65],
            presence: Some(&plane),
            presence_semantics: PresenceSemantics::EpistemicBit,
        };
        assert!(matches!(
            sum_ordinals_participating(&short_lane, &[0], &current),
            Err(ConsumeRefusal::PlaneLength {
                expected: 2,
                got: 1
            })
        ));
        // masked_sum_i32 ignores dirty tail bits, sum_i32_at repeats duplicates.
        assert_eq!(masked_sum_i32(&[10, 20, 30], &[0b11111100]), 30); // bits 3..7 dirty, ignored
        assert_eq!(sum_i32_at(&[10, 20, 30], &[1, 1]).unwrap(), 40);
    }
}

#[test]
fn c1_one_participant_multiple_observers() {
    let values = [10i32, -3, 7, 21];
    let presence = [0b1111u64];
    let fs = lance_graph_dt64::dr::FrameStore::new(lance_graph_dt64::dr::FrameRevisions {
        source: 1,
        relation_map: 1,
        coordinates: 1,
    });
    let f = fs.seal();
    let current = CurrentRead {
        frames: &fs,
        under: &f,
    };
    let lane = LaneView {
        values: &values,
        presence: Some(&presence),
        presence_semantics: PresenceSemantics::EpistemicBit,
    };
    // Participant row 0 referenced by BOTH observers O1 and O2; no source mutation.
    let o1_pos = [0u32, 3];
    let o2_pos = [0u32, 0, 1]; // O2 addresses row 0 twice
    assert_eq!(sum_ordinals_direct(&lane, &o1_pos, &current).unwrap(), 31);
    assert_eq!(sum_ordinals_direct(&lane, &o2_pos, &current).unwrap(), 17);
    // Observer participation masks over the SAME resident presence plane.
    assert_eq!(
        popcount_participating(&presence, Some(&[0b1001]), 4).unwrap(),
        2
    );
    assert_eq!(
        popcount_participating(&presence, Some(&[0b0011]), 4).unwrap(),
        2
    );
    assert_eq!(values, [10, -3, 7, 21]);
}

#[test]
fn c2_independent_participants_same_resident_value() {
    // Resident value table referenced by participants via value ordinals.
    let resident_values = [100i32, 7, 42];
    let participant_value_ref = [0usize, 0, 2]; // participants 0 and 1 reference value 0
    let positions = [0u32, 1, 2];
    // Explicit enumeration oracle over participant occurrences (independent participants).
    let mut enum_sum = 0i64;
    let mut enum_count = 0u64;
    for &p in &positions {
        enum_sum += i64::from(resident_values[participant_value_ref[p as usize]]);
        enum_count += 1;
    }
    assert_eq!(enum_count, 3); // participant occurrence domain count
    assert_eq!(enum_sum, 242);
    // Collapsing to distinct resident values would give count 2 and sum 142 — different domain!
    let distinct_value_sum: i64 = [0usize, 2]
        .iter()
        .map(|&v| i64::from(resident_values[v]))
        .sum();
    assert_eq!(distinct_value_sum, 142);
    // Cost of materializing a per-participant value lane: 3 * 4 = 12 marginal bytes.
    let materialized_participant_lane: Vec<i32> = participant_value_ref
        .iter()
        .map(|&v| resident_values[v])
        .collect();
    assert_eq!(
        sum_i32_at(&materialized_participant_lane, &positions).unwrap(),
        242
    );
}

#[test]
fn c3_identical_presence_different_observer_masks() {
    let values = [10i32, 20, 30, 40, 50, 60, 70, 80];
    let presence = [0b0011_1111u64]; // rows 0..5 participating
    assert_eq!(
        popcount_participating(&presence, Some(&[0b0000_1111]), 8).unwrap(),
        4
    );
    assert_eq!(
        popcount_participating(&presence, Some(&[0b0011_0011]), 8).unwrap(),
        4
    );
    assert_eq!(
        popcount_participating(&presence, Some(&[0b0010_0001]), 8).unwrap(),
        2
    );
    // Equal counts under O1 and O2, different sums: count never determines sum.
    let sum1: i64 = (0..8)
        .filter(|i| (0b0000_1111u64 >> i) & 1 != 0)
        .map(|i| i64::from(values[i]))
        .sum();
    let sum2: i64 = (0..8)
        .filter(|i| (0b0011_0011u64 >> i) & 1 != 0)
        .map(|i| i64::from(values[i]))
        .sum();
    assert_eq!((sum1, sum2), (100, 140));
}

#[test]
fn c4_identical_observer_mask_different_participant_acceptance() {
    let values = [15i32, 30, 20, 40];
    let positions = [2u32, 0, 2, 1];
    let fs = lance_graph_dt64::dr::FrameStore::new(lance_graph_dt64::dr::FrameRevisions {
        source: 1,
        relation_map: 1,
        coordinates: 1,
    });
    let f = fs.seal();
    let current = CurrentRead {
        frames: &fs,
        under: &f,
    };
    // Acceptance A: all accepted; Acceptance B: rows {0, 2} accepted, row 1 withdrawn.
    let lane_a = LaneView {
        values: &values,
        presence: Some(&[0b1111]),
        presence_semantics: PresenceSemantics::EpistemicBit,
    };
    // Row 1 withdrawn: acceptance bit is 0 while its numeric slot still holds 30!
    let lane_b = LaneView {
        values: &values,
        presence: Some(&[0b0101]),
        presence_semantics: PresenceSemantics::EpistemicBit,
    };
    assert_eq!(
        count_ordinals_participating(&lane_a, &positions, &current).unwrap(),
        4
    );
    assert_eq!(
        sum_ordinals_participating(&lane_a, &positions, &current).unwrap(),
        85
    );
    // Under B, repeated position 2 is counted TWICE (count 3, not support-set count 2).
    assert_eq!(
        count_ordinals_participating(&lane_b, &positions, &current).unwrap(),
        3
    );
    assert_eq!(
        sum_ordinals_participating(&lane_b, &positions, &current).unwrap(),
        55
    );
    let (support_sum, support_count) = value_support_vs_bag(&values, &positions);
    assert_eq!((support_sum, support_count), (65, 3)); // un-gated support vs bag oracle in C6
}

#[test]
fn c5_equal_totals_different_withdrawal_and_origin() {
    let a = [7i32, 3, 0, 0];
    let b = [3i32, 7, 0, 0];
    let fs = lance_graph_dt64::dr::FrameStore::new(lance_graph_dt64::dr::FrameRevisions {
        source: 1,
        relation_map: 1,
        coordinates: 1,
    });
    let f = fs.seal();
    let current = CurrentRead {
        frames: &fs,
        under: &f,
    };
    let la = LaneView {
        values: &a,
        presence: Some(&[0b11]),
        presence_semantics: PresenceSemantics::EpistemicBit,
    };
    let lb = LaneView {
        values: &b,
        presence: Some(&[0b11]),
        presence_semantics: PresenceSemantics::EpistemicBit,
    };
    assert_eq!(sum_ordinals_direct(&la, &[0, 1], &current).unwrap(), 10);
    assert_eq!(sum_ordinals_direct(&lb, &[0, 1], &current).unwrap(), 10);
    // Identical current totals, identical counts, identical value support {3,7};
    // withdrawing position 0 leaves different totals.
    assert_eq!(sum_ordinals_direct(&la, &[1], &current).unwrap(), 3);
    assert_eq!(sum_ordinals_direct(&lb, &[1], &current).unwrap(), 7);
    // Independent origin identity: two independent origins at 0,1 vs one origin at 2.
    let origins = [5i32, 5, 10];
    let lo = LaneView {
        values: &origins,
        presence: Some(&[0b111]),
        presence_semantics: PresenceSemantics::EpistemicBit,
    };
    assert_eq!(sum_ordinals_direct(&lo, &[0, 1], &current).unwrap(), 10);
    assert_eq!(sum_ordinals_direct(&lo, &[2], &current).unwrap(), 10);
    assert_eq!(
        count_ordinals_participating(&lo, &[0, 1], &current).unwrap(),
        2
    );
    assert_eq!(
        count_ordinals_participating(&lo, &[2], &current).unwrap(),
        1
    );
}

#[test]
fn c6_repeated_positions_exo507_exact_fixture_and_bagfold_separation() {
    // EXO-507 verbatim: positions [2,0,2,1] over values [15,30,20,40].
    let values = [15i32, 30, 20, 40];
    let positions = [2u32, 0, 2, 1];
    let presence = [0b0111u64]; // rows {0,1,2} have epistemic presence bit set
    let fs = lance_graph_dt64::dr::FrameStore::new(lance_graph_dt64::dr::FrameRevisions {
        source: 1,
        relation_map: 1,
        coordinates: 1,
    });
    let f = fs.seal();
    let current = CurrentRead {
        frames: &fs,
        under: &f,
    };
    let lane = LaneView {
        values: &values,
        presence: Some(&presence),
        presence_semantics: PresenceSemantics::EpistemicBit,
    };

    // Physical kernel availability: ordinal bag sum works and gives 85 (not support 65).
    assert_eq!(
        sum_ordinals_direct(&lane, &positions, &current).unwrap(),
        85
    );
    assert_eq!(
        sum_ordinals_via_execute_sel(&lane, &positions, &current).unwrap(),
        85
    );
    // execute_sel CountSet preserves bag multiplicity: 4, while support popcount gives 3.
    assert_eq!(
        count_ordinals_participating(&lane, &positions, &current).unwrap(),
        4
    );
    assert_eq!(
        count_ordinals_via_execute_sel(&lane, &presence, &positions, &current).unwrap(),
        4
    );
    let (support_sum, support_count) = value_support_vs_bag(&values, &positions);
    assert_eq!((support_sum, support_count), (65, 3)); // EXO-507's support-set answer

    // SEMANTIC ADMISSION vs PHYSICAL AVAILABILITY vs ISSUANCE (run_bag, source-pinned
    // at lance-graph f7ee3858 binding.rs:571-601): run_bag checks plan.gated, gate.guard,
    // (Focus, Scope) and ExecPermit, then refuses every FOLDS opcode != POP_COUNT with
    // ExecRefusal::BagFold BEFORE run_checked delegates to execute_sel(SelFold::CountSet).
    // SUM is physically executable (85 above) yet semantically refused by run_bag;
    // and even PopCount production admission requires Scope issuance (EXO-243 / EXO-507).
    // We do NOT change production admission here (per owner directive).
}

#[test]
fn c7_240_participating_coordinates_8_owners_nonuniform() {
    // No canonical 240/8 fixture found in repo or Linear: non-uniform 8-owner
    // distribution summing to exactly 240 (30x8 uniformity could hide partition bugs).
    let owner_counts = [12usize, 30, 7, 45, 19, 28, 55, 44];
    assert_eq!(owner_counts.iter().sum::<usize>(), 240);
    let n = 240usize;
    let mut values = vec![0i32; n];
    let mut plane = vec![0u64; n.div_ceil(64)];
    let mut all_positions = Vec::new();
    let mut per_owner_positions: Vec<Vec<u32>> = vec![Vec::new(); 8];
    let mut expected_present_total = 0u64;
    let mut expected_sum_total = 0i64;
    let mut cursor = 0usize;
    for (owner, &cnt) in owner_counts.iter().enumerate() {
        for k in 0..cnt {
            let p = cursor;
            cursor += 1;
            let val = (owner as i32 + 1) * 10 + k as i32;
            values[p] = val;
            let present = (k * 7 + owner * 3) % 13 != 0; // ~8% absent, irregular
            if present {
                plane[p / 64] |= 1u64 << (p % 64);
                expected_present_total += 1;
                expected_sum_total += i64::from(val);
            }
            per_owner_positions[owner].push(p as u32);
            all_positions.push(p as u32);
        }
    }
    let fs = lance_graph_dt64::dr::FrameStore::new(lance_graph_dt64::dr::FrameRevisions {
        source: 1,
        relation_map: 1,
        coordinates: 1,
    });
    let f = fs.seal();
    let current = CurrentRead {
        frames: &fs,
        under: &f,
    };
    let lane = LaneView {
        values: &values,
        presence: Some(&plane),
        presence_semantics: PresenceSemantics::EpistemicBit,
    };
    assert_eq!(
        count_ordinals_participating(&lane, &all_positions, &current).unwrap(),
        expected_present_total
    );
    assert_eq!(
        sum_ordinals_participating(&lane, &all_positions, &current).unwrap(),
        expected_sum_total
    );
    // Partition additivity over the 8 owners (disjoint participant coordinate domains).
    let mut sum_owner_counts = 0u64;
    let mut sum_owner_sums = 0i64;
    for op in &per_owner_positions {
        sum_owner_counts += count_ordinals_participating(&lane, op, &current).unwrap();
        sum_owner_sums += sum_ordinals_participating(&lane, op, &current).unwrap();
    }
    assert_eq!(sum_owner_counts, expected_present_total);
    assert_eq!(sum_owner_sums, expected_sum_total);
    // Also verify global plane popcount equals position-list count since all 240 listed once.
    assert_eq!(
        popcount_participating(&plane, None, n).unwrap(),
        expected_present_total
    );
}

#[test]
fn c8_property_derived_and_implicit_cartesian_plus_cross_side_counterexample() {
    // Property-derived correspondence: group by SoA property without stored edges.
    let prop = [5i32, 9, 5, 9, 5];
    let vals = [10i32, 1, 20, 2, 30];
    let fs = lance_graph_dt64::dr::FrameStore::new(lance_graph_dt64::dr::FrameRevisions {
        source: 1,
        relation_map: 1,
        coordinates: 1,
    });
    let f = fs.seal();
    let current = CurrentRead {
        frames: &fs,
        under: &f,
    };
    let lane = LaneView {
        values: &vals,
        presence: Some(&[0b1_1111]),
        presence_semantics: PresenceSemantics::EpistemicBit,
    };
    // Semijoin restriction derived on demand for property == 5.
    let positions: Vec<u32> = prop
        .iter()
        .enumerate()
        .filter(|(_, &p)| p == 5)
        .map(|(i, _)| i as u32)
        .collect();
    assert_eq!(positions, vec![0, 2, 4]);
    assert_eq!(
        sum_ordinals_direct(&lane, &positions, &current).unwrap(),
        60
    );
    assert_eq!(
        count_ordinals_participating(&lane, &positions, &current).unwrap(),
        3
    );
    // Cross-reference participants sharing property 5 with participant 0: [0,2,4] (computed, not stored).
    let xref: Vec<u32> = prop
        .iter()
        .enumerate()
        .filter(|(_, &p)| p == prop[0])
        .map(|(i, _)| i as u32)
        .collect();
    assert_eq!(xref, vec![0, 2, 4]);

    // Implicit Cartesian addressing: degree product vs explicit tuple enumeration.
    let s1: Vec<Vec<i32>> = vec![vec![1, 4], vec![3], vec![2, 5, 8]];
    let s2: Vec<Vec<i32>> = vec![vec![10, 11, 12], vec![7, 9], vec![20]];
    let degree_product_sum: i64 = s1
        .iter()
        .zip(&s2)
        .map(|(a, b)| (a.len() * b.len()) as i64)
        .sum();
    let mut enum_tuples = 0i64;
    for (a, b) in s1.iter().zip(&s2) {
        for _x in a {
            for _y in b {
                enum_tuples += 1; // count computed without materializing any tuple pair
            }
        }
    }
    assert_eq!(degree_product_sum, 11);
    assert_eq!(enum_tuples, 11);

    // CONDITIONAL INDEPENDENCE COUNTEREXAMPLE: cross-side residual predicate `a < b` at y=0
    // given s1(0) = [1, 4], s2(0) = [0, 11]. Degree product is 4, actual predicate count is 2.
    let p_s1 = [1i32, 4];
    let p_s2 = [0i32, 11];
    let degree_product = (p_s1.len() * p_s2.len()) as i64;
    let actual_pred_count = p_s1
        .iter()
        .map(|&a| p_s2.iter().filter(|&&b| a < b).count() as i64)
        .sum::<i64>();
    assert_eq!(degree_product, 4);
    assert_eq!(actual_pred_count, 2); // factorization INVALID without conditional independence
}

#[test]
fn c9_partial_participation_without_source_mutation_via_production_binding() {
    let source = TestSource::new(4, vec![15, 30, 20, 40], vec![0b0111]);
    let (store, _route, binding) = bind_production(&source);
    let under = source.frames.seal();
    let positions = [2u32, 0, 2, 1];
    let before_values = source.lanes[0].clone();
    let before_plane = source.presence[0].clone();

    // Production validity + borrow through LaneBinding::borrow_all_at (nothing allocated in borrow).
    let (mut present, borrowed_positions) = binding
        .borrow_all_at(&store, &source.frames, &source, &positions, &under)
        .expect("current frame admitted");
    assert_eq!(borrowed_positions, &positions);
    let (_, lane_slice, plane_slice) = present.next().unwrap().unwrap();
    assert!(present.next().is_none());
    let view = LaneView {
        values: lane_slice,
        presence: Some(plane_slice),
        presence_semantics: PresenceSemantics::EpistemicBit,
    };
    let current = CurrentRead {
        frames: &source.frames,
        under: &under,
    };
    // Partial participation: only positions > 0 participate AND observer accepts mask.
    let selected: Vec<u32> = borrowed_positions
        .iter()
        .copied()
        .filter(|&p| p > 0)
        .collect();
    assert_eq!(
        count_ordinals_participating(&view, &selected, &current).unwrap(),
        3
    );
    assert_eq!(
        sum_ordinals_participating(&view, &selected, &current).unwrap(),
        70
    );
    // Source lane and presence bitwise untouched.
    assert_eq!(source.lanes[0], before_values);
    assert_eq!(source.presence[0], before_plane);
    // Liveness vs bounds: positions < n_rows can still be absent; oracle agrees per semantics.
}

#[test]
fn production_binding_refuses_stale_borrow_after_source_accept_and_selection_faults() {
    let mut source = TestSource::new(4, vec![15, 30, 20, 40], vec![0b0111]);
    let (store, _route, binding) = bind_production(&source);
    let f0 = source.frames.seal();
    assert!(binding
        .borrow_all_at(&store, &source.frames, &source, &[0, 2], &f0)
        .is_ok());
    assert!(binding
        .borrow_all_selected_present_bound(&store, &source.frames, &source, 0)
        .is_ok());

    // Source acceptance (data changes, first positions unchanged numerically).
    let r = source.frames.revisions();
    source.frames.advance(lance_graph_dt64::dr::FrameRevisions {
        source: r.source + 1,
        ..r
    });
    assert!(matches!(
        binding.borrow_all_at(&store, &source.frames, &source, &[0, 2], &f0),
        Err(LaneRefusal::Frame(_))
    ));
    assert!(matches!(
        binding.borrow_all_selected_present_bound(&store, &source.frames, &source, 0),
        Err(LaneRefusal::Frame(_))
    ));

    // Fresh binding over new frame isolates selection refusals from frame staleness.
    let source2 = TestSource::new(4, vec![15, 30, 20, 40], vec![0b0111]);
    let (store2, _, bind2) = bind_production(&source2);
    assert!(matches!(
        bind2.borrow_all_selected_present_bound(&store2, &source2.frames, &source2, 1),
        Err(LaneRefusal::SelectionSpace { .. })
    ));
    assert!(matches!(
        bind2.borrow_all_selected_present_bound(&store2, &source2.frames, &source2, 2),
        Err(LaneRefusal::SelectionScope { .. })
    ));
    let mut source3 = TestSource::new(4, vec![15, 30, 20, 40], vec![0b0111]);
    source3.vanish_sel[0] = true;
    let (store3, _, bind3) = bind_production(&source3);
    assert!(matches!(
        bind3.borrow_all_selected_present_bound(&store3, &source3.frames, &source3, 0),
        Err(LaneRefusal::SelectionVanished { .. })
    ));
}

#[test]
fn lane_codec_polarity_raw_popcount_miscounts_negative_values() {
    // DR512 / lane_codec 9-bit lane: absent iff bit==0 && value==0.
    // Row 0: value -5, stored bit 0 (negative sign!) -> PRESENT, yet raw popcount sees 0.
    // Row 1: value 0, bit 1 (+0 real zero) -> PRESENT, popcount counts it.
    // Row 2: value 0, bit 0 -> ABSENT.
    let values = [-5i32, 0, 0, 9];
    let plane = [0b0010u64]; // only row 1 has bit 1
    let fs = lance_graph_dt64::dr::FrameStore::new(lance_graph_dt64::dr::FrameRevisions {
        source: 1,
        relation_map: 1,
        coordinates: 1,
    });
    let f = fs.seal();
    let current = CurrentRead {
        frames: &fs,
        under: &f,
    };
    let polarity_lane = LaneView {
        values: &values,
        presence: Some(&plane),
        presence_semantics: PresenceSemantics::LaneCodecPolarity,
    };
    let epistemic_lane = LaneView {
        values: &values,
        presence: Some(&plane),
        presence_semantics: PresenceSemantics::EpistemicBit,
    };
    let positions = [0u32, 1, 2, 3];
    // Raw bit popcount / count_set_at on the plane gives 1 (only row 1).
    assert_eq!(popcount_participating(&plane, None, 4).unwrap(), 1);
    assert_eq!(
        count_ordinals_participating(&epistemic_lane, &positions, &current).unwrap(),
        1
    );
    // True lane_codec participation is 3 (rows 0, 1, 3 present; row 2 absent), sum 4.
    assert_eq!(
        count_ordinals_participating(&polarity_lane, &positions, &current).unwrap(),
        3
    );
    assert_eq!(
        sum_ordinals_participating(&polarity_lane, &positions, &current).unwrap(),
        4
    );
}
