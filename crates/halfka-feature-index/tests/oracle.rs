//! Behavioural check: this crate's index against an external reference
//! implementation, over every valid input.

use halfka_feature_index::{BLACK, DIMENSIONS, WHITE, feature_index};
use stockfish_rs::feature::half_ka;

#[test]
fn dimensions_agree() {
    assert_eq!(DIMENSIONS, half_ka::DIMENSIONS);
}

#[test]
fn every_input_matches_the_reference() {
    let mut compared = 0u32;
    let mut seen = vec![false; DIMENSIONS as usize];
    for persp in [WHITE, BLACK] {
        for ksq in 0..64u8 {
            for s in 0..64u8 {
                for pc in (1..=6u8).chain(9..=14) {
                    let ours = feature_index(persp, s, pc, ksq).expect("valid input");
                    let theirs = half_ka::make_index(persp, s, pc, ksq);
                    assert_eq!(ours, theirs, "persp {persp} s {s} pc {pc} ksq {ksq}");
                    seen[ours as usize] = true;
                    compared += 1;
                }
            }
        }
    }
    // Anti-vacuity: every combination was compared, and the outputs cover the
    // whole feature space, so a mapping that collapsed inputs could not pass.
    assert_eq!(compared, 2 * 64 * 64 * 12);
    assert!(
        seen.iter().all(|&s| s),
        "some feature index was never produced"
    );
}
