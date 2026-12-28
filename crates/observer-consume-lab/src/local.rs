//! Local interaction (F): exact dependency certificates over 16 binary causes
//! and local factor tables (2^k local combinations, unrelated dimensions kept
//! factorized).
//!
//! A deterministic consumer F: {0,1}^16 -> i64 depends on coordinate m iff
//! there exists an assignment of the other 15 coordinates for which flipping
//! m changes F. Scanning all 32,768 flip pairs for m over one exhaustive table
//! of F values is therefore an EXACT global certificate — never a sample.

use crate::worlds::{SUBSETS, WORLDS};

/// Exact support of `F` from its exhaustive output table.
/// Returns (sorted support indices, number of output comparisons run).
pub fn exact_support(all_out: &[i64; SUBSETS]) -> (Vec<usize>, u64) {
    let mut support = Vec::new();
    let mut comparisons = 0u64;
    for m in 0..WORLDS {
        let bit = 1usize << m;
        let mut depends = false;
        for w in 0..SUBSETS {
            if w & bit == 0 {
                comparisons += 1;
                if all_out[w] != all_out[w | bit] {
                    depends = true;
                    break; // break early: comparisons counted so far are real work done
                }
            }
        }
        if depends {
            support.push(m);
        }
    }
    (support, comparisons)
}

/// `exact_support` without early exit: fixed-cost exhaustive scan (used when
/// reporting deterministic dependency-analysis comparison counts).
pub fn exact_support_full_scan(all_out: &[i64; SUBSETS]) -> (Vec<usize>, u64) {
    let mut support = Vec::new();
    let mut comparisons = 0u64;
    for m in 0..WORLDS {
        let bit = 1usize << m;
        let mut depends = false;
        for w in 0..SUBSETS {
            if w & bit == 0 {
                comparisons += 1;
                depends |= all_out[w] != all_out[w | bit];
            }
        }
        if depends {
            support.push(m);
        }
    }
    (support, comparisons)
}

/// Project global world mask `w` onto `support` (packed local index).
#[inline]
pub fn compress(w: u16, support: &[usize]) -> usize {
    let mut idx = 0usize;
    for (i, &pos) in support.iter().enumerate() {
        idx |= (((w as usize) >> pos) & 1) << i;
    }
    idx
}

/// Expand local index into a full 16-cause mask with bits only in `support`.
#[inline]
pub fn expand(idx: usize, support: &[usize]) -> u16 {
    let mut w = 0u16;
    for (i, &pos) in support.iter().enumerate() {
        if (idx >> i) & 1 != 0 {
            w |= 1 << pos;
        }
    }
    w
}

/// Build local factor table of `2^k` combinations over `support`.
pub fn build_local_table(eval: &dyn Fn(u16) -> i64, support: &[usize]) -> Vec<i64> {
    let size = 1usize << support.len();
    (0..size).map(|idx| eval(expand(idx, support))).collect()
}

#[inline]
pub fn local_lookup(table: &[i64], support: &[usize], w: u16) -> i64 {
    table[compress(w, support)]
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn constant_function_has_empty_support_and_full_scan_comparisons() {
        let table = [42i64; SUBSETS];
        let (support, comparisons) = exact_support(&table);
        assert!(support.is_empty());
        // Early exit never triggers for constant F: WORLDS * (SUBSETS / 2) checks.
        assert_eq!(comparisons, (WORLDS * (SUBSETS / 2)) as u64);
        let (full_support, full_cmp) = exact_support_full_scan(&table);
        assert!(full_support.is_empty());
        assert_eq!(full_cmp, 524_288);
    }

    #[test]
    fn empty_support_table_and_lookup_round_trip() {
        let support: Vec<usize> = Vec::new();
        assert_eq!(compress(0b1010_1010, &support), 0);
        assert_eq!(expand(0, &support), 0);
        let table = build_local_table(&|w| i64::from(w) + 7, &support);
        assert_eq!(table.len(), 1);
        for w in [0u16, 1, 1234, u16::MAX] {
            assert_eq!(local_lookup(&table, &support, w), 7);
        }
    }

    #[test]
    fn projection_round_trips_including_bit_15() {
        for support in [vec![15usize], vec![0usize, 15, 3], vec![15, 0, 7, 1]] {
            let k = support.len();
            for local_idx in 0..(1usize << k) {
                let w = expand(local_idx, &support);
                assert_eq!(compress(w, &support), local_idx);
                assert_eq!(
                    (w >> 15) & 1,
                    if support.contains(&15)
                        && (local_idx >> support.iter().position(|&p| p == 15).unwrap()) & 1 != 0
                    {
                        1
                    } else {
                        0
                    }
                );
            }
            // Global mask projection: expanding compressed mask restores exactly the bits in support.
            for w in [0u16, 1, 0x8000, u16::MAX, 0x9245, 0x8001] {
                let local = compress(w, &support);
                let projected = expand(local, &support);
                assert_eq!(compress(projected, &support), local);
                let expected_mask: u16 = support.iter().fold(0u16, |acc, &p| acc | (1u16 << p));
                assert_eq!(projected, w & expected_mask);
            }
        }
    }
}
