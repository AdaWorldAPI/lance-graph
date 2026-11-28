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

use super::{Refusal, RowDelta, ThoughtId, ThoughtTables};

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
            self.placement.get(&t).ok_or(Refusal::Unplaced)?;
        }
        Ok(Checkout { tables: self, head })
    }

    /// The head's delta at `ord`, restricted to the slots the head owns.
    fn delta_at(&self, head: Head, ord: u32) -> Option<RowDelta> {
        let Head::Thought(t) = head else {
            return None;
        };
        let p = *self.placement.get(&t)?;
        self.tables[p.table().0 as usize]
            .deltas
            .get(&ord)
            .and_then(|d| d.restrict(Self::allowed(p)))
    }

    /// The base ordinals at which `head` holds a delta.
    fn delta_ordinals(&self, head: Head) -> impl Iterator<Item = u32> + '_ {
        let owned = match head {
            Head::Thought(t) => self.placement.get(&t).copied(),
            Head::Main => None,
        };
        owned.into_iter().flat_map(move |p| {
            let mine = Self::allowed(p);
            self.tables[p.table().0 as usize]
                .deltas
                .iter()
                .filter(move |(_, d)| d.slots & mine != 0)
                .map(|(&ord, _)| ord)
        })
    }

    /// What `head` reads at the base ordinal `ord`.
    fn read_ordinal(&self, head: Head, ord: u32) -> [u8; 512] {
        let base = self.base_row(ord);
        self.delta_at(head, ord).map_or(base, |d| d.apply(&base))
    }

    /// The rows `a` and `b` read differently, as a mask over the base
    /// ordinals. Only rows that either head's delta touches are compared; two
    /// heads that wrote the same bytes do not differ.
    ///
    /// # Errors
    /// [`Refusal::Unplaced`] when either head is a thought with no placement.
    pub fn diff(&self, a: Head, b: Head) -> Result<AlphaMask, Refusal> {
        self.checkout(a)?;
        self.checkout(b)?;
        let n = self.alloc.base().len();
        let mut words = vec![0u64; n.div_ceil(64)];
        for ord in self.delta_ordinals(a).chain(self.delta_ordinals(b)) {
            if self.read_ordinal(a, ord) != self.read_ordinal(b, ord) {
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
}
