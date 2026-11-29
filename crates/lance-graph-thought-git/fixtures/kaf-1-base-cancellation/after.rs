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
    t.deltas.get(&ord).map(|d| (d.slots & mine, d))
}
/// Word `k` of a delta belongs to its k-th set slot.
fn word(d: &RowDelta, slot: u32) -> [u8; SLOT] {
    d.words[(d.slots & ((1u32 << slot) - 1)).count_ones() as usize]
}
