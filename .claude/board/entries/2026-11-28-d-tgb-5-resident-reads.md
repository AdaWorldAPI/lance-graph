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

Tested by 6 tests over 200 rows: three whole-table thoughts and two slot
thoughts sharing one table. Each read equals a from-scratch scan of every row.
Three disables each turned tests red:

- diffing only the first head's deltas;
- marking every touched row without comparing the reads;
- reading a shared table's delta without restricting it to the head's slot.

**Open:** `log`, and `diff` across two durable versions checked against Lance
`delta()`. Both read the versions W0 lands through `LanceCycleWriter`
(D-TGB-7, owned by the Vector session), so they wait for that landing.
