//! Execution oracle for
//! `.claude/probes/2026-12-02-kaf1-diff-equivalence/PREREGISTRATION.md`.
//!
//! It uses only the public API of `lance-graph-thought-git`: heads are read
//! through `ThoughtTables::checkout(..).read(..)` and compared row by row, and
//! `ThoughtTables::diff` is checked against that row comparison. Test 4
//! (`injected_delta_with_zero_word`) needs the M2 arm: it calls
//! `ThoughtTables::set_delta_for_probe`, which the base crate does not have,
//! and is compiled only under the `kaf1_m2` feature. On the M2 arm its final
//! assertion is expected to fail; that is the point. Test 5
//! (`restrict_writer_keeps_diff_exact`) needs the M3 arm
//! (`ThoughtTables::keep_slots_for_probe`, feature `kaf1_m3`). Test 6
//! (`restricted_delta_with_zero_word`) is test 4 for the M4 arm, where the
//! caller's delta reaches the map through `RowDelta::restrict`
//! (`ThoughtTables::set_restricted_for_probe`, feature `kaf1_m4`); its final
//! assertion is expected to fail there.

use lance_graph_contract::alpha::{AlphaAddr, AlphaAllocation, AlphaMask};
use lance_graph_contract::canonical_node::{EdgeBlock, NodeGuid, NodeRow, TailVariant};
use lance_graph_thought_git::slots::Slot;
use lance_graph_thought_git::spaces::reads::Head;
use lance_graph_thought_git::spaces::{Placement, SLOT, SLOTS, ThoughtTables, row_bytes};

fn thought(index: u8) -> Slot {
    Slot {
        index,
        generation: 0,
    }
}

fn base(n: u32) -> Vec<NodeRow> {
    (0..n)
        .map(|i| {
            let mut value = [0u8; 480];
            for (k, b) in value.iter_mut().enumerate() {
                *b = (i as u8).wrapping_mul(31).wrapping_add(k as u8);
            }
            NodeRow {
                key: NodeGuid::mint_for(TailVariant::V3, 0x0C0C_0000, 1, 2, 3, 4, 0x22, i + 1),
                edges: EdgeBlock::default(),
                value,
            }
        })
        .collect()
}

/// Small deterministic xorshift64 generator.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn below(&mut self, n: usize) -> usize {
        usize::try_from(self.next() % n as u64).expect("fits usize")
    }
}

/// The rows `a` and `b` read differently, computed only from public reads:
/// every base row is read under both heads and the bytes compared.
fn rows_differ_mask(
    tt: &ThoughtTables<'_>,
    a: Head,
    b: Head,
    rows: &[NodeRow],
) -> AlphaMask {
    let (ca, cb) = (
        tt.checkout(a).expect("head a is placed"),
        tt.checkout(b).expect("head b is placed"),
    );
    let mut words = vec![0u64; rows.len().div_ceil(64)];
    for (ord, r) in rows.iter().enumerate() {
        let (ra, rb) = (
            ca.read(r.key).expect("row is in the base"),
            cb.read(r.key).expect("row is in the base"),
        );
        if ra != rb {
            words[ord / 64] |= 1u64 << (ord % 64);
        }
    }
    AlphaMask::from_words(
        words.into_boxed_slice(),
        u32::try_from(rows.len()).expect("small base"),
    )
}

/// `diff(a, b)` equals the row comparison; panics with both answers if not.
fn assert_diff_equals_rows(
    tt: &ThoughtTables<'_>,
    a: Head,
    b: Head,
    rows: &[NodeRow],
    context: &str,
) {
    let by_rows = rows_differ_mask(tt, a, b, rows);
    let by_diff = tt.diff(a, b).expect("both heads are placed");
    if by_rows != by_diff {
        let o_rows = by_rows.materialize_ordinals();
        let o_diff = by_diff.materialize_ordinals();
        let addr = o_rows
            .iter()
            .chain(o_diff.iter())
            .copied()
            .find(|o| by_rows.contains(*o) != by_diff.contains(*o))
            .map(|o| rows[o as usize].key);
        panic!(
            "{context}: {a:?} vs {b:?} at address {addr:?}: \
             row comparison says {o_rows:?}, diff says {o_diff:?}"
        );
    }
}

#[test]
fn diff_equals_row_comparison_under_random_writes() {
    let rows = base(8);
    let alloc = AlphaAllocation::over(&rows);
    let mut tt = ThoughtTables::over(&alloc, 1);
    let (t1, t2) = (thought(1), thought(2));
    for t in [t1, t2] {
        let table = tt.open_table().expect("table budget");
        tt.place(t, Placement::Table(table)).expect("whole table");
    }
    let (h1, h2) = (Head::Thought(t1), Head::Thought(t2));

    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let (mut stored, mut refused) = (0u32, 0u32);
    let mut nonempty_12 = 0u32;
    for iteration in 0..2000 {
        let (me, other) = if rng.below(2) == 0 { (t1, t2) } else { (t2, t1) };
        let r = rng.below(rows.len());
        let addr: AlphaAddr = rows[r].key;
        let new_row = match rng.below(3) {
            // (a) the base row itself: writing back.
            0 => row_bytes(&rows[r]),
            // (b) the base row with one random non-key slot changed.
            1 => {
                let mut b = row_bytes(&rows[r]);
                let slot = 1 + rng.below(SLOTS - 1);
                let byte = rng.below(SLOT);
                b[slot * SLOT + byte] ^= (rng.next() as u8) | 1;
                b
            }
            // (c) the row the other thought currently reads here.
            _ => tt.read(other, addr).expect("other thought is placed"),
        };
        match tt.write(me, addr, 1, &new_row) {
            Ok(_) => stored += 1,
            Err(_) => {
                refused += 1;
                continue;
            }
        }
        let ctx = format!("iteration {iteration}, row {r}");
        assert_diff_equals_rows(&tt, h1, h2, &rows, &ctx);
        assert_diff_equals_rows(&tt, Head::Main, h1, &rows, &ctx);
        assert_diff_equals_rows(&tt, Head::Main, h2, &rows, &ctx);
        nonempty_12 += u32::from(!tt.diff(h1, h2).expect("placed").is_empty());
    }
    // Anti-vacuity: most writes land, and the two thoughts are often, but not
    // always, different, so both answers of the comparison are exercised.
    assert!(stored > 1500, "only {stored} writes landed, {refused} refused");
    assert!(
        nonempty_12 > 200 && nonempty_12 < stored,
        "diff(T1, T2) was non-empty {nonempty_12} times of {stored}"
    );
}

/// Same XOR value in two stored deltas, one with an extra all-zero slot word.
/// The two thoughts read alike, so the row comparison says equal; the delta
/// comparison assumes canonical deltas and is expected to disagree on the M2
/// arm. Needs `ThoughtTables::set_delta_for_probe`, which a mutant adds.
#[cfg(feature = "kaf1_m2")]
#[test]
fn injected_delta_with_zero_word() {
    use lance_graph_thought_git::spaces::{RowDelta, TableId};

    let rows = base(4);
    let alloc = AlphaAllocation::over(&rows);
    let mut tt = ThoughtTables::over(&alloc, 1);
    let (t1, t2) = (thought(1), thought(2));
    for t in [t1, t2] {
        let table = tt.open_table().expect("table budget");
        tt.place(t, Placement::Table(table)).expect("whole table");
    }
    let mut word = [0u8; SLOT];
    word[3] = 0x5a;
    let addr = rows[2].key;
    tt.set_delta_for_probe(
        TableId(0),
        addr,
        RowDelta {
            slots: 1 << 4,
            words: vec![word],
        },
    )
    .expect("probe store");
    // Same XOR value, plus slot 5 with an all-zero word (non-key slot).
    tt.set_delta_for_probe(
        TableId(1),
        addr,
        RowDelta {
            slots: (1 << 4) | (1 << 5),
            words: vec![word, [0u8; SLOT]],
        },
    )
    .expect("probe store");
    let (h1, h2) = (Head::Thought(t1), Head::Thought(t2));
    let by_rows = rows_differ_mask(&tt, h1, h2, &rows);
    assert!(by_rows.is_empty(), "the row comparison says equal");
    assert_eq!(
        tt.diff(h1, h2).expect("placed"),
        by_rows,
        "diff must equal the row comparison (EXPECTED to fail on the M2 arm)"
    );
}

/// M3's new writer replaces a stored delta by its restriction to a random mask.
/// Interleaved with random writes, `diff` must still equal the row comparison.
#[cfg(feature = "kaf1_m3")]
#[test]
fn restrict_writer_keeps_diff_exact() {
    use lance_graph_thought_git::spaces::TableId;

    let rows = base(8);
    let alloc = AlphaAllocation::over(&rows);
    let mut tt = ThoughtTables::over(&alloc, 1);
    let (t1, t2) = (thought(1), thought(2));
    for t in [t1, t2] {
        let table = tt.open_table().expect("table budget");
        tt.place(t, Placement::Table(table)).expect("whole table");
    }
    let (h1, h2) = (Head::Thought(t1), Head::Thought(t2));
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    let mut restricted = 0u32;
    for iteration in 0..2000 {
        let (me, table) = if rng.below(2) == 0 { (t1, 0u8) } else { (t2, 1u8) };
        let r = rng.below(rows.len());
        let addr: AlphaAddr = rows[r].key;
        if rng.below(3) == 0 {
            let mask = (rng.next() as u32) & !1;
            tt.keep_slots_for_probe(TableId(table), addr, mask)
                .expect("probe restrict");
            restricted += 1;
        } else {
            let mut b = row_bytes(&rows[r]);
            let slot = 1 + rng.below(SLOTS - 1);
            b[slot * SLOT + rng.below(SLOT)] ^= (rng.next() as u8) | 1;
            if tt.write(me, addr, 1, &b).is_err() {
                continue;
            }
        }
        let ctx = format!("iteration {iteration}, row {r}");
        assert_diff_equals_rows(&tt, h1, h2, &rows, &ctx);
        assert_diff_equals_rows(&tt, Head::Main, h1, &rows, &ctx);
        assert_diff_equals_rows(&tt, Head::Main, h2, &rows, &ctx);
    }
    assert!(restricted > 400, "only {restricted} restrictions ran");
}

/// The M2 case again, but the stored value is `restrict(u32::MAX)` of the
/// caller's delta. `restrict` copies words and never drops a zero word, so the
/// zero word survives into the map. Needs `ThoughtTables::set_restricted_for_probe`,
/// which the M4 mutant adds; its final assertion is EXPECTED to fail on M4.
#[cfg(feature = "kaf1_m4")]
#[test]
fn restricted_delta_with_zero_word() {
    use lance_graph_thought_git::spaces::{RowDelta, TableId};

    let rows = base(4);
    let alloc = AlphaAllocation::over(&rows);
    let mut tt = ThoughtTables::over(&alloc, 1);
    let (t1, t2) = (thought(1), thought(2));
    for t in [t1, t2] {
        let table = tt.open_table().expect("table budget");
        tt.place(t, Placement::Table(table)).expect("whole table");
    }
    let mut word = [0u8; SLOT];
    word[3] = 0x5a;
    let addr = rows[2].key;
    let canonical = RowDelta {
        slots: 1 << 4,
        words: vec![word],
    };
    let padded = RowDelta {
        slots: (1 << 4) | (1 << 5),
        words: vec![word, [0u8; SLOT]],
    };
    // restrict keeps the zero word: the laundering the census must not accept
    assert_eq!(padded.restrict(u32::MAX).expect("non-empty").words.len(), 2);
    tt.set_restricted_for_probe(TableId(0), addr, &canonical)
        .expect("placed");
    tt.set_restricted_for_probe(TableId(1), addr, &padded)
        .expect("placed");
    let (h1, h2) = (Head::Thought(t1), Head::Thought(t2));
    let by_rows = rows_differ_mask(&tt, h1, h2, &rows);
    assert!(by_rows.is_empty(), "the row comparison says equal");
    assert_eq!(
        tt.diff(h1, h2).expect("placed"),
        by_rows,
        "diff must equal the row comparison (EXPECTED to fail on the M4 arm)"
    );
}
