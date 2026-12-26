//! D-TGB-5: reads over the resident spaces, with Git as the reference.
//!
//! - [`ThoughtTables::checkout`] selects a state: main (W0) or one live
//!   thought. It is a read, never a recomputation: no behaviour hook is
//!   called and nothing is written.
//! - [`Checkout::changed`] and [`ThoughtTables::diff`] are folds over the
//!   sparse deltas. A row no delta touches reads as the base for every head,
//!   so it is never visited. The answer is a mask over the base ordinals,
//!   never a list of rows.
//! - [`ThoughtTables::blame`] says, per 16-byte slot, whether a head's bytes
//!   at an address come from its own delta or from main.
//!
//! `log`, and `diff` across two durable versions (checked against Lance's
//! `delta()`), read the versions W0 lands through `LanceCycleWriter`. They are
//! not here: the resident spaces keep no history (a rebase keeps none).

use lance_graph_contract::alpha::{AlphaAddr, AlphaMask};

use super::{Refusal, RowDelta, SLOT, SLOTS, Table, ThoughtId, ThoughtTables};

/// Which state a read selects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Head {
    /// W0, the base every thought reads through.
    Main,
    /// A live thought (W1..=63, generation-qualified).
    Thought(ThoughtId),
}

/// A selected state: what one head reads. Borrowed; it holds no rows.
pub struct Checkout<'t, 'a> {
    tables: &'t ThoughtTables<'a>,
    head: Head,
}

/// Where a head's bytes at one address come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Blame {
    /// The head asked about.
    pub head: Head,
    /// Bit `i` set: slot `i` comes from the head's own delta. Every other
    /// slot reads as main.
    pub from_head: u32,
}

impl Blame {
    /// The slots that read as main.
    #[must_use]
    pub fn from_main(&self) -> u32 {
        !self.from_head
    }
}

impl<'a> ThoughtTables<'a> {
    /// Select the state of `head`.
    ///
    /// # Errors
    /// [`Refusal::Unplaced`] for a thought that has no placement (never
    /// branched, discarded, or a stale generation).
    pub fn checkout(&self, head: Head) -> Result<Checkout<'_, 'a>, Refusal> {
        if let Head::Thought(t) = head {
            self.placed(t).ok_or(Refusal::Unplaced)?;
        }
        Ok(Checkout { tables: self, head })
    }

    /// The head's delta at `ord`, restricted to the slots the head owns.
    fn delta_at(&self, head: Head, ord: u32) -> Option<RowDelta> {
        let Head::Thought(t) = head else {
            return None;
        };
        let p = self.placed(t)?;
        self.tables[p.table().0 as usize]
            .deltas
            .get(ord)
            .and_then(|d| d.restrict(Self::allowed(p)))
    }

    /// The base ordinals at which `head` holds a delta.
    pub(super) fn delta_ordinals(&self, head: Head) -> impl Iterator<Item = u32> + '_ {
        let owned = match head {
            Head::Thought(t) => self.placed(t),
            Head::Main => None,
        };
        owned.into_iter().flat_map(move |p| {
            let mine = Self::allowed(p);
            self.tables[p.table().0 as usize]
                .deltas
                .iter()
                .filter(move |(_, d)| d.slots & mine != 0)
                .map(|(ord, _)| ord)
        })
    }

    /// The head's table and the slots it owns, resolved once per read.
    fn head_table(&self, head: Head) -> Option<(&Table, u32)> {
        let Head::Thought(t) = head else {
            return None;
        };
        let p = self.placed(t)?;
        Some((&self.tables[p.table().0 as usize], Self::allowed(p)))
    }

    /// What `head` reads at the base ordinal `ord`.
    pub(super) fn read_ordinal(&self, head: Head, ord: u32) -> [u8; 512] {
        let base = self.base_row(ord);
        self.delta_at(head, ord).map_or(base, |d| d.apply(&base))
    }

    /// The rows `a` and `b` read differently, as a mask over the base
    /// ordinals. Only rows that either head's delta touches are compared, and
    /// they are compared by their deltas, never by rebuilt rows; two heads
    /// that wrote the same bytes do not differ.
    ///
    /// # Errors
    /// [`Refusal::Unplaced`] when either head is a thought with no placement.
    pub fn diff(&self, a: Head, b: Head) -> Result<AlphaMask, Refusal> {
        self.checkout(a)?;
        self.checkout(b)?;
        let n = self.alloc.base().len();
        let mut words = vec![0u64; n.div_ceil(64)];
        let (ta, tb) = (self.head_table(a), self.head_table(b));
        for ord in self.delta_ordinals(a).chain(self.delta_ordinals(b)) {
            if !same_delta(ta, tb, ord) {
                words[(ord / 64) as usize] |= 1u64 << (ord % 64);
            }
        }
        Ok(AlphaMask::from_words(
            words.into_boxed_slice(),
            u32::try_from(n).unwrap_or(u32::MAX),
        ))
    }

    /// Per slot, whether `head`'s bytes at `addr` come from its delta or from
    /// main.
    ///
    /// # Errors
    /// [`Refusal::Unplaced`] or [`Refusal::Unallocated`].
    pub fn blame(&self, head: Head, addr: AlphaAddr) -> Result<Blame, Refusal> {
        self.checkout(head)?;
        let ord = self.ordinal(addr)?;
        Ok(Blame {
            head,
            from_head: self.delta_at(head, ord).map_or(0, |d| d.slots),
        })
    }
}

/// Whether two heads read alike at `ord`: their deltas restricted to their
/// own slots are equal. Both read `base XOR delta` over one base, so the base
/// cancels. A stored delta holds only nonzero slot words
/// (`RowDelta::between`), so equal restricted deltas are equal word for word.
/// Slot masks first, then the changed words in place; nothing is allocated
/// or rebuilt.
fn same_delta(a: Option<(&Table, u32)>, b: Option<(&Table, u32)>, ord: u32) -> bool {
    match (owned_delta(a, ord), owned_delta(b, ord)) {
        (None, None) => true,
        (Some((s, _)), None) | (None, Some((s, _))) => s == 0,
        (Some((sa, da)), Some((sb, db))) => {
            sa == sb
                && (0..SLOTS as u32)
                    .filter(|s| sa >> s & 1 == 1)
                    .all(|s| word(da, s) == word(db, s))
        }
    }
}

/// The head's delta at `ord`, with the slots of it the head owns.
fn owned_delta(head: Option<(&Table, u32)>, ord: u32) -> Option<(u32, &RowDelta)> {
    let (t, mine) = head?;
    t.deltas.get(ord).map(|d| (d.slots & mine, d))
}

/// Word `k` of a delta belongs to its k-th set slot.
fn word(d: &RowDelta, slot: u32) -> [u8; SLOT] {
    d.words[(d.slots & ((1u32 << slot) - 1)).count_ones() as usize]
}

impl Checkout<'_, '_> {
    /// The head this state belongs to.
    #[must_use]
    pub fn head(&self) -> Head {
        self.head
    }

    /// The row at `addr` as this head reads it.
    ///
    /// # Errors
    /// [`Refusal::Unallocated`] for an address outside the base.
    pub fn read(&self, addr: AlphaAddr) -> Result<[u8; 512], Refusal> {
        let ord = self.tables.ordinal(addr)?;
        Ok(self.tables.read_ordinal(self.head, ord))
    }

    /// The rows this head reads differently from main.
    #[must_use]
    pub fn changed(&self) -> AlphaMask {
        self.tables
            .diff(Head::Main, self.head)
            .expect("checkout already admitted this head")
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Placement, SLOT, row_bytes};
    use super::*;
    use lance_graph_contract::alpha::AlphaAllocation;
    use lance_graph_contract::canonical_node::{EdgeBlock, NodeGuid, NodeRow, TailVariant};

    fn thought(index: u8) -> ThoughtId {
        ThoughtId {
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

    fn changed(r: &NodeRow, slot: usize, x: u8) -> [u8; 512] {
        let mut b = row_bytes(r);
        b[slot * SLOT + 3] ^= x;
        b
    }

    fn changed_bytes(b: &[u8; 512], slot: usize, x: u8) -> [u8; 512] {
        let mut b = *b;
        b[slot * SLOT + 3] ^= x;
        b
    }

    /// The from-scratch oracle: read every row of the base through the
    /// public reads and compare. No delta is consulted.
    fn scan_diff(tt: &ThoughtTables<'_>, rows: &[NodeRow], a: Head, b: Head) -> Vec<u32> {
        let read = |h: Head, r: &NodeRow| match h {
            Head::Main => row_bytes(r),
            Head::Thought(t) => tt.read(t, r.key).unwrap(),
        };
        (0..rows.len() as u32)
            .filter(|&o| read(a, &rows[o as usize]) != read(b, &rows[o as usize]))
            .collect()
    }

    /// Three whole-table thoughts and two slot thoughts sharing one table,
    /// over 200 rows (four mask words, one partial).
    fn fixture(rows: &[NodeRow]) -> (AlphaAllocation<'_>, Vec<(u8, usize, usize, u8)>) {
        let writes = vec![
            // (thought, row, slot, xor)
            (1, 3, 4, 0x11),
            (1, 70, 9, 0x12),
            (2, 3, 4, 0x11), // same bytes as thought 1 at row 3
            (2, 150, 5, 0x21),
            (3, 199, 2, 0x31),
            (4, 10, 6, 0x41), // slot thought, slot 6 of the shared table
            (5, 10, 7, 0x51), // slot thought, slot 7 of the same table
            (5, 64, 7, 0x52),
        ];
        (AlphaAllocation::over(rows), writes)
    }

    fn tables<'a>(
        alloc: &'a AlphaAllocation<'a>,
        rows: &[NodeRow],
        writes: &[(u8, usize, usize, u8)],
    ) -> ThoughtTables<'a> {
        let mut tt = ThoughtTables::over(alloc, 1);
        for i in 1..=3 {
            let t = tt.open_table().unwrap();
            tt.place(thought(i), Placement::Table(t)).unwrap();
        }
        let shared = tt.open_table().unwrap();
        tt.place(thought(4), Placement::Slot(shared, 6)).unwrap();
        tt.place(thought(5), Placement::Slot(shared, 7)).unwrap();
        for &(t, r, s, x) in writes {
            let cur = tt.read(thought(t), rows[r].key).unwrap();
            let mut b = cur;
            b[s * SLOT + 3] ^= x;
            tt.write(thought(t), rows[r].key, 1, &b).unwrap();
        }
        tt
    }

    fn ordinals(m: &AlphaMask) -> Vec<u32> {
        m.materialize_ordinals()
    }

    /// Every pair of heads: the sparse fold equals the full scan.
    #[test]
    fn diff_equals_the_full_scan_for_every_pair_of_heads() {
        let rows = base(200);
        let (alloc, writes) = fixture(&rows);
        let tt = tables(&alloc, &rows, &writes);
        let heads: Vec<Head> = std::iter::once(Head::Main)
            .chain((1..=5).map(|i| Head::Thought(thought(i))))
            .collect();
        let mut nonempty = 0;
        for &a in &heads {
            for &b in &heads {
                let got = ordinals(&tt.diff(a, b).unwrap());
                assert_eq!(got, scan_diff(&tt, &rows, a, b), "{a:?} vs {b:?}");
                nonempty += usize::from(!got.is_empty());
            }
        }
        // Anti-vacuity: most pairs differ somewhere, and Main vs Main is empty.
        assert!(nonempty > heads.len() * 2, "only {nonempty} pairs differ");
        assert!(tt.diff(Head::Main, Head::Main).unwrap().is_empty());
    }

    /// Two thoughts that wrote the same bytes read alike there: row 3 is in
    /// neither one's diff against the other, but in each one's diff against
    /// main.
    #[test]
    fn equal_writes_do_not_differ() {
        let rows = base(200);
        let (alloc, writes) = fixture(&rows);
        let tt = tables(&alloc, &rows, &writes);
        let (t1, t2) = (Head::Thought(thought(1)), Head::Thought(thought(2)));
        assert!(!tt.diff(t1, t2).unwrap().contains(3));
        assert!(tt.diff(Head::Main, t1).unwrap().contains(3));
        assert!(tt.diff(Head::Main, t2).unwrap().contains(3));
        // A row only one side touched differs.
        assert!(tt.diff(t1, t2).unwrap().contains(70));
        assert!(tt.diff(t1, t2).unwrap().contains(150));
    }

    /// Two slot thoughts share one table and one row: each sees only its own
    /// slot. Their checkouts differ from main at row 10, and from each other.
    #[test]
    fn slot_thoughts_sharing_a_table_check_out_their_own_slot() {
        let rows = base(200);
        let (alloc, writes) = fixture(&rows);
        let tt = tables(&alloc, &rows, &writes);
        let (t4, t5) = (Head::Thought(thought(4)), Head::Thought(thought(5)));
        let c4 = tt.checkout(t4).unwrap();
        let c5 = tt.checkout(t5).unwrap();
        assert_eq!(c4.read(rows[10].key).unwrap(), changed(&rows[10], 6, 0x41));
        assert_eq!(c5.read(rows[10].key).unwrap(), changed(&rows[10], 7, 0x51));
        assert_eq!(ordinals(&c4.changed()), vec![10]);
        assert_eq!(ordinals(&c5.changed()), vec![10, 64]);
        assert_eq!(tt.blame(t4, rows[10].key).unwrap().from_head, 1 << 6);
        assert_eq!(tt.blame(t5, rows[10].key).unwrap().from_head, 1 << 7);
    }

    /// Checkout selects state and equals the public read for every row;
    /// main reads the base.
    #[test]
    fn checkout_equals_read_and_main_reads_the_base() {
        let rows = base(200);
        let (alloc, writes) = fixture(&rows);
        let tt = tables(&alloc, &rows, &writes);
        let main = tt.checkout(Head::Main).unwrap();
        assert!(main.changed().is_empty());
        for r in &rows {
            assert_eq!(main.read(r.key).unwrap(), row_bytes(r));
            for i in 1..=5 {
                let c = tt.checkout(Head::Thought(thought(i))).unwrap();
                assert_eq!(c.read(r.key).unwrap(), tt.read(thought(i), r.key).unwrap());
            }
        }
    }

    /// Blame names the slots a head's delta sets, and nothing else; an
    /// unwritten row is all main.
    #[test]
    fn blame_names_the_head_slots_only() {
        let rows = base(200);
        let (alloc, writes) = fixture(&rows);
        let tt = tables(&alloc, &rows, &writes);
        let t1 = Head::Thought(thought(1));
        let b = tt.blame(t1, rows[70].key).unwrap();
        assert_eq!(b.from_head, 1 << 9);
        assert_eq!(b.from_main(), !(1u32 << 9));
        assert_eq!(tt.blame(t1, rows[71].key).unwrap().from_head, 0);
        assert_eq!(tt.blame(Head::Main, rows[70].key).unwrap().from_head, 0);
    }

    /// The reference `diff` (#2235 as first shipped): rebuild both rows and
    /// compare them. Kept to check the delta comparison against it, and as the
    /// executable oracle of the known-answer fixture
    /// `fixtures/kaf-1-base-cancellation/`.
    fn diff_by_rows(tt: &ThoughtTables<'_>, a: Head, b: Head) -> AlphaMask {
        let n = tt.alloc.base().len();
        let mut words = vec![0u64; n.div_ceil(64)];
        for ord in tt.delta_ordinals(a).chain(tt.delta_ordinals(b)) {
            if tt.read_ordinal(a, ord) != tt.read_ordinal(b, ord) {
                words[(ord / 64) as usize] |= 1u64 << (ord % 64);
            }
        }
        AlphaMask::from_words(words.into_boxed_slice(), n as u32)
    }

    /// Two whole-table thoughts and two slot thoughts over `n` rows. Thought
    /// 2 copies thought 1 on every third row it touches, and the slot
    /// thoughts share rows and differ only in their own slot.
    fn wide<'a>(
        alloc: &'a AlphaAllocation<'a>,
        rows: &[NodeRow],
        touch: usize,
    ) -> ThoughtTables<'a> {
        let mut tt = ThoughtTables::over(alloc, 1);
        for i in 1..=2 {
            let t = tt.open_table().unwrap();
            tt.place(thought(i), Placement::Table(t)).unwrap();
        }
        let shared = tt.open_table().unwrap();
        tt.place(thought(3), Placement::Slot(shared, 4)).unwrap();
        tt.place(thought(4), Placement::Slot(shared, 5)).unwrap();
        for k in 0..touch {
            let r = &rows[(k * 7) % rows.len()];
            let x = (k % 251) as u8 | 1;
            tt.write(thought(1), r.key, 1, &changed(r, 2 + k % 29, x))
                .unwrap();
            let y = if k % 3 == 0 { x } else { x ^ 0x80 };
            tt.write(thought(2), r.key, 1, &changed(r, 2 + k % 29, y))
                .unwrap();
            // A second slot on every fifth row. Where the first slot agrees
            // (k % 15 == 0) the two thoughts differ only in their second
            // word, so a comparison that reads the wrong word cannot pass.
            if k % 5 == 0 {
                let t1 = tt.read(thought(1), r.key).unwrap();
                tt.write(thought(1), r.key, 1, &changed_bytes(&t1, 31, 0x40))
                    .unwrap();
                let t2 = tt.read(thought(2), r.key).unwrap();
                tt.write(thought(2), r.key, 1, &changed_bytes(&t2, 31, 0x41))
                    .unwrap();
            }
            if k % 2 == 0 {
                tt.write(thought(3), r.key, 1, &changed(r, 4, x)).unwrap();
                tt.write(thought(4), r.key, 1, &changed(r, 5, x)).unwrap();
            }
        }
        tt
    }

    fn all_heads() -> Vec<Head> {
        std::iter::once(Head::Main)
            .chain((1..=4).map(|i| Head::Thought(thought(i))))
            .collect()
    }

    /// The delta comparison equals the row comparison for every pair of
    /// heads, including equal values written by two thoughts and slot
    /// thoughts sharing a table.
    #[test]
    fn delta_comparison_equals_row_comparison() {
        let rows = base(2048);
        let alloc = AlphaAllocation::over(&rows);
        let tt = wide(&alloc, &rows, 1500);
        let mut differs = 0;
        for &a in &all_heads() {
            for &b in &all_heads() {
                let got = tt.diff(a, b).unwrap();
                assert_eq!(got, diff_by_rows(&tt, a, b), "{a:?} vs {b:?}");
                differs += got.count();
            }
        }
        // Anti-vacuity: equal writes exist (t1 == t2 on a third of rows) and
        // differences exist.
        let (t1, t2) = (Head::Thought(thought(1)), Head::Thought(thought(2)));
        let d12 = tt.diff(t1, t2).unwrap().count();
        let d01 = tt.diff(Head::Main, t1).unwrap().count();
        assert!(d12 > 0 && d12 < d01, "d12 {d12}, d01 {d01}");
        // Rows where the thoughts agree on the first slot and differ only in
        // the second word are reported.
        let m = tt.diff(t1, t2).unwrap();
        let second_only: Vec<u32> = (0..1500u32)
            .filter(|k| k % 15 == 0)
            .map(|k| (k * 7) % 2048)
            .collect();
        assert!(!second_only.is_empty());
        assert!(second_only.iter().all(|&o| m.contains(o)));
        assert!(differs > 0);
    }

    /// Timing, release only: `cargo test --release -- --ignored --nocapture
    /// diff_timing`. Reports nanoseconds per touched row for both forms.
    #[test]
    #[ignore = "timing; run in release"]
    fn diff_timing() {
        let rows = base(4096);
        let alloc = AlphaAllocation::over(&rows);
        let tt = wide(&alloc, &rows, 4096);
        let (t1, t2) = (Head::Thought(thought(1)), Head::Thought(thought(2)));
        let touched = tt.delta_ordinals(t1).count() + tt.delta_ordinals(t2).count();
        let reps = 200;
        let time = |f: &dyn Fn() -> AlphaMask| {
            let mut best = u128::MAX;
            for _ in 0..5 {
                let t = std::time::Instant::now();
                for _ in 0..reps {
                    std::hint::black_box(f());
                }
                best = best.min(t.elapsed().as_nanos());
            }
            best as f64 / reps as f64 / touched as f64
        };
        let by_rows = time(&|| diff_by_rows(&tt, t1, t2));
        let by_deltas = time(&|| tt.diff(t1, t2).unwrap());
        assert_eq!(diff_by_rows(&tt, t1, t2), tt.diff(t1, t2).unwrap());
        println!("touched {touched}: rows {by_rows:.1} ns/row, deltas {by_deltas:.1} ns/row");
    }

    /// KAF-1's representation condition is load-bearing. Two stored deltas
    /// with the same XOR value, one of them carrying an all-zero slot word,
    /// read alike, so the row comparison reports no difference. The delta
    /// comparison reports one, because it assumes canonical deltas. Stored
    /// deltas are canonical (`RowDelta::between` and `restrict`), so this
    /// state cannot arise through `write`; the test injects it to show the
    /// condition is necessary, not only sufficient.
    #[test]
    fn a_non_canonical_delta_breaks_the_delta_comparison() {
        let rows = base(4);
        let alloc = AlphaAllocation::over(&rows);
        let mut tt = ThoughtTables::over(&alloc, 1);
        for i in 1..=2 {
            let t = tt.open_table().unwrap();
            tt.place(thought(i), Placement::Table(t)).unwrap();
        }
        let word = {
            let mut w = [0u8; SLOT];
            w[3] = 0x5a;
            w
        };
        tt.tables[0].deltas.insert(
            2,
            RowDelta {
                slots: 1 << 4,
                words: vec![word],
            },
        );
        // Same XOR value, plus slot 5 with an all-zero word.
        tt.tables[1].deltas.insert(
            2,
            RowDelta {
                slots: (1 << 4) | (1 << 5),
                words: vec![word, [0u8; SLOT]],
            },
        );
        let (t1, t2) = (Head::Thought(thought(1)), Head::Thought(thought(2)));
        assert_eq!(
            tt.read(thought(1), rows[2].key).unwrap(),
            tt.read(thought(2), rows[2].key).unwrap(),
            "the two thoughts read alike"
        );
        assert!(
            diff_by_rows(&tt, t1, t2).is_empty(),
            "row comparison: equal"
        );
        assert!(
            tt.diff(t1, t2).unwrap().contains(2),
            "delta comparison without canonical deltas: reports a difference"
        );
    }

    /// A discarded thought cannot be checked out, and its rows stop
    /// differing from main for everyone else.
    #[test]
    fn a_discarded_thought_cannot_be_checked_out() {
        let rows = base(200);
        let (alloc, writes) = fixture(&rows);
        let mut tt = tables(&alloc, &rows, &writes);
        tt.discard(thought(3)).unwrap();
        let t3 = Head::Thought(thought(3));
        assert_eq!(tt.checkout(t3).err(), Some(Refusal::Unplaced));
        assert_eq!(tt.diff(Head::Main, t3).err(), Some(Refusal::Unplaced));
        let stale = Head::Thought(ThoughtId {
            index: 1,
            generation: 1,
        });
        assert_eq!(tt.checkout(stale).err(), Some(Refusal::Unplaced));
    }

    // KAF-1 rewrite generated from the proof by the probe's `codegen.py`
    // (`.claude/probes/2026-11-29-kaf1-discovery`), run on the `before`
    // fixture: `read_ordinal` with its base replaced by the XOR identity, and
    // `diff` comparing that on both sides. `codegen.py --check` fails when
    // this copy drifts from what the generator emits.
    impl ThoughtTables<'_> {
        fn read_ordinal_delta(&self, head: Head, ord: u32) -> [u8; 512] {
            let base = [0u8; 512] /* B: self.base_row(ord) */;
            self.delta_at(head, ord).map_or(base, |d| d.apply(&base))
        }

        pub fn diff_generated(&self, a: Head, b: Head) -> Result<AlphaMask, Refusal> {
            self.checkout(a)?;
            self.checkout(b)?;
            let n = self.alloc.base().len();
            let mut words = vec![0u64; n.div_ceil(64)];
            for ord in self.delta_ordinals(a).chain(self.delta_ordinals(b)) {
                if self.read_ordinal_delta(a, ord) != self.read_ordinal_delta(b, ord) {
                    words[(ord / 64) as usize] |= 1u64 << (ord % 64);
                }
            }
            Ok(AlphaMask::from_words(
                words.into_boxed_slice(),
                u32::try_from(n).unwrap_or(u32::MAX),
            ))
        }
    }

    // The canonical-delta rewrite `codegen.py --licence` emits after the codegraph
    // store answers LICENSED for the KAF-1 census (`kaf1_main`, Causes): when every
    // stored delta is canonical, `d -> apply(d, 0)` is injective, so the comparison
    // compares the deltas instead of the rows they build. `codegen.py --licence ...
    // --check` fails when this copy drifts.
    impl ThoughtTables<'_> {
        fn read_ordinal_canonical(&self, head: Head, ord: u32) -> Option<RowDelta> {
            self.delta_at(head, ord)
        }

        pub fn diff_licensed(&self, a: Head, b: Head) -> Result<AlphaMask, Refusal> {
            self.checkout(a)?;
            self.checkout(b)?;
            let n = self.alloc.base().len();
            let mut words = vec![0u64; n.div_ceil(64)];
            for ord in self.delta_ordinals(a).chain(self.delta_ordinals(b)) {
                if self.read_ordinal_canonical(a, ord) != self.read_ordinal_canonical(b, ord) {
                    words[(ord / 64) as usize] |= 1u64 << (ord % 64);
                }
            }
            Ok(AlphaMask::from_words(
                words.into_boxed_slice(),
                u32::try_from(n).unwrap_or(u32::MAX),
            ))
        }
    }

    /// The licensed rewrite equals the row comparison wherever its licence holds, and the
    /// licence is load-bearing: on a store with a non-canonical delta, which no checked
    /// writer can produce, it reports a difference the rows do not have.
    #[test]
    fn the_licensed_rewrite_needs_its_licence() {
        let rows = base(2048);
        let alloc = AlphaAllocation::over(&rows);
        let tt = wide(&alloc, &rows, 1500);
        let mut differs = 0;
        for &a in &all_heads() {
            for &b in &all_heads() {
                let got = tt.diff_licensed(a, b).unwrap();
                assert_eq!(got, diff_by_rows(&tt, a, b), "{a:?} vs {b:?}");
                differs += got.count();
            }
        }
        assert!(differs > 0);

        let rows = base(4);
        let alloc = AlphaAllocation::over(&rows);
        let mut tt = ThoughtTables::over(&alloc, 1);
        for i in 1..=2 {
            let t = tt.open_table().unwrap();
            tt.place(thought(i), Placement::Table(t)).unwrap();
        }
        let mut word = [0u8; SLOT];
        word[3] = 0x5a;
        tt.tables[0].deltas.insert(
            2,
            RowDelta {
                slots: 1 << 4,
                words: vec![word],
            },
        );
        tt.tables[1].deltas.insert(
            2,
            RowDelta {
                slots: (1 << 4) | (1 << 5),
                words: vec![word, [0u8; SLOT]],
            },
        );
        let (t1, t2) = (Head::Thought(thought(1)), Head::Thought(thought(2)));
        assert!(diff_by_rows(&tt, t1, t2).is_empty());
        assert!(tt.diff_generated(t1, t2).unwrap().is_empty());
        assert!(tt.diff_licensed(t1, t2).unwrap().contains(2));
    }

    /// The premise the proof cannot state: a read is `B ^ D` with `D`
    /// independent of `B`. For `RowDelta::apply` that is
    /// `apply(d, B) == B ^ apply(d, 0)` for every delta and base.
    #[test]
    fn a_delta_read_is_its_base_xor_a_base_free_part() {
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let mut nonzero = 0;
        for _ in 0..200 {
            let mut base = [0u8; 512];
            let mut new = [0u8; 512];
            for (b, n) in base.iter_mut().zip(new.iter_mut()) {
                *b = next() as u8;
                *n = if next() % 4 == 0 { next() as u8 } else { *b };
            }
            let Some(d) = RowDelta::between(&base, &new) else {
                continue;
            };
            nonzero += 1;
            let free = d.apply(&[0u8; 512]);
            let mut expect = base;
            for (e, f) in expect.iter_mut().zip(free.iter()) {
                *e ^= f;
            }
            assert_eq!(d.apply(&base), expect);
            // and over a base it was not made from
            let other = [0x5au8; 512];
            let mut expect = other;
            for (e, f) in expect.iter_mut().zip(free.iter()) {
                *e ^= f;
            }
            assert_eq!(d.apply(&other), expect);
        }
        assert!(nonzero > 150, "nonzero deltas: {nonzero}");
    }

    /// The generated rewrite equals the row comparison for every pair of
    /// heads, and, unlike the hand-written `diff`, it needs no canonical
    /// deltas: it compares the XOR values, so an all-zero slot word reads
    /// like an absent one.
    #[test]
    fn generated_base_cancelled_diff_equals_row_diff() {
        let rows = base(2048);
        let alloc = AlphaAllocation::over(&rows);
        let tt = wide(&alloc, &rows, 1500);
        let mut differs = 0;
        for &a in &all_heads() {
            for &b in &all_heads() {
                let got = tt.diff_generated(a, b).unwrap();
                assert_eq!(got, diff_by_rows(&tt, a, b), "{a:?} vs {b:?}");
                differs += got.count();
            }
        }
        assert!(differs > 0);

        // The state `a_non_canonical_delta_breaks_the_delta_comparison`
        // injects: same XOR value, one delta with an extra all-zero slot.
        let rows = base(4);
        let alloc = AlphaAllocation::over(&rows);
        let mut tt = ThoughtTables::over(&alloc, 1);
        for i in 1..=2 {
            let t = tt.open_table().unwrap();
            tt.place(thought(i), Placement::Table(t)).unwrap();
        }
        let mut word = [0u8; SLOT];
        word[3] = 0x5a;
        tt.tables[0].deltas.insert(
            2,
            RowDelta {
                slots: 1 << 4,
                words: vec![word],
            },
        );
        tt.tables[1].deltas.insert(
            2,
            RowDelta {
                slots: (1 << 4) | (1 << 5),
                words: vec![word, [0u8; SLOT]],
            },
        );
        let (t1, t2) = (Head::Thought(thought(1)), Head::Thought(thought(2)));
        assert!(diff_by_rows(&tt, t1, t2).is_empty());
        assert!(tt.diff_generated(t1, t2).unwrap().is_empty());
        assert!(tt.diff(t1, t2).unwrap().contains(2));
    }
}
