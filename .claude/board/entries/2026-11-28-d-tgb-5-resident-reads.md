# D-TGB-5: resident reads (checkout, diff, blame)

**Date:** 2026-11-28 · **D-ids:** D-TGB-5 · **Status:** resident half done; durable half open

`crates/lance-graph-thought-git/src/spaces/reads.rs` adds the reads over the
resident spaces. Git is the reference:

- `ThoughtTables::checkout(Head)` selects a state: `Head::Main` (W0) or
  `Head::Thought(slot)`. It is a read. It calls no behaviour hook and writes
  nothing, so it is not a replay.
- `Checkout::changed()` and `ThoughtTables::diff(a, b)` fold over the sparse
  deltas of the two heads only; a row no delta touches is never visited. The
  answer is an `AlphaMask` over the base ordinals, never a row list.
- `ThoughtTables::blame(head, addr)` gives, per 16-byte slot, whether the
  head's bytes come from its own delta or from main.

Tested over 200 rows: three whole-table thoughts and two slot
thoughts sharing one table. Each read equals a from-scratch scan of every row.
Three disables each turned tests red:

- diffing only the first head's deltas;
- marking every touched row without comparing the reads;
- reading a shared table's delta without restricting it to the head's slot.

**Diff by deltas (2026-11-28, same PR).** Both heads read `base XOR delta`
over one base, so the base cancels: two heads read a row alike exactly when
their deltas, restricted to the slots each owns, are equal. That equivalence
holds because a stored delta never keeps an all-zero slot word
(`RowDelta::between`) and `restrict` only drops words. `diff` now compares
slot masks first and then the changed words in place. It resolves each head's
table once, rebuilds no row and allocates nothing per row.

- **Reference:** the shipped row-rebuilding diff, kept as a test oracle. It
  must agree for every pair of heads on 2,048 rows, including equal values
  written by two thoughts, shared-table slot thoughts, and rows where two
  thoughts agree on the first slot and differ only in the second.
- **Measured** (release, 8,192 touched rows, best of 5 × 200 runs, 3 runs):
  270–340 ns per touched row rebuilding rows, 54–56 ns comparing deltas.
- **Disables, each seen red:**
  - compare slot masks only;
  - ignore the slot restriction;
  - read the wrong word of a multi-slot delta.

  The third passed at first, because every compared row in the fixture had a
  single slot. The fixture now writes two slots on every fifth row.

**Open:** `log`, and `diff` across two durable versions checked against Lance
`delta()`. Both read the versions W0 lands through `LanceCycleWriter`
(D-TGB-7, owned by the Vector session), so they wait for that landing.
