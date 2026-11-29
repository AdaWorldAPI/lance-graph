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

**Durable half (2026-11-28).** No durable read code is written, because Git's
reads on main already exist:

- `log` is `WalSink::timeline()`;
- `checkout` is Lance's `checkout_version`;
- a durable `diff` reads the versions' fragments.

`tests/durable_reads.rs` is the falsifier. Two thoughts land in two cycles
through `land` → `persist_cycle` → a real `LanceCycleWriter`. The image rows
each version added (check out both versions, scan the fragments only the later
one holds) must equal the resident `diff(Main, t)`, with each row's bytes as
`checkout(t)` read them before landing. Two disables were each seen red:

- `land` writes W0's row instead of the thought's;
- the reader scans every fragment, not only the added ones.

Two findings measured while building it:

- **Lance `delta()` cannot separate two later versions of the cycle store.**
  The store is created without stable row ids, so Lance reports
  `_row_created_at_version = 1` for every row, including rows written in
  version 2. `delta()` returns the right rows from the empty store and none
  between v1 and v2. The plan's "durable `diff` equals Lance `delta()`" holds
  only for datasets with row-version tracking. Turning that on changes the
  writer's storage format, which is the writer owner's decision. The test pins
  both behaviours.
- **`lance-graph` does not build with `default-features = false`.**
  `graph/hydrate.rs`, `datafusion_planner/vector_ops.rs` and
  `graph/blasgraph/hdr.rs` name `ndarray` without the `ndarray-hpc` gate. The
  documented fallback build is broken. The dev-dependency enables
  `ndarray-hpc` to get past it.

DECISION (owner, 2026-11-28): the canonical Lance storage format is not
changed to make `delta()` meet the older "durable `diff` equals Lance `delta()`"
requirement. The limitation is recorded here. Durable diffs use the existing
version semantics: check out both versions and read the fragments the later
one added.

**Known-answer fixture KAF-1.** The `diff` optimization is kept as a fixture for
structural learning: `crates/lance-graph-thought-git/fixtures/kaf-1-base-cancellation/`.
It holds `before.rs` (#2235 as shipped), `after.rs` (#2237), and the law
`(B ⊕ D_a) = (B ⊕ D_b) ⟺ D_a = D_b`, together with the two representation
conditions the law needs (canonical deltas; slot restriction). Its oracle is the
test `delta_comparison_equals_row_comparison`. It is the first input for the
CodeGraph self-learning experiment.

Open: none for D-TGB-5.
