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
