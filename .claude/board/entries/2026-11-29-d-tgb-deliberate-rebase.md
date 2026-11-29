# Deliberate rebase: thought A onto thought B

**Date:** 2026-11-29 · **Status:** built locally, not yet pushed (one shared line awaits the D-TGB-7 owner)

`ThoughtTables::rebase_onto(a, b, into, placement, behaviour)`, in `src/spaces/branch.rs`.

- A's behaviour hook reads B through a `Checkout` (read-only), so nothing is written while it runs.
- A′ is a new thought holding B's sparse rows plus A's conclusions over B's view.
- A and B are left untouched. `b` may be `Head::Main`.
- **Outcomes:**
  - Kept: A′ reads differently from B.
  - Redundant: A adds nothing over B; A′ is not placed.
  - Refused: the behaviour returns `None`, or A′'s placement refuses a row; A′ is not placed.
- A over B and B over A differ when each rule reads the other's slot. Pinned by a test.

6 tests. The sixth (added after review) checks that A's conclusion replaces B's row before placement is judged, so a slot placement is decided on A′'s final row. Five disables were each seen red:

- don't carry B's rows;
- read main instead of B;
- skip the redundancy check;
- leave a refused A′ placed.
- write B's row and A's row in turn instead of merging by address.

The test fixture first carried a write that was not produced by B's rule. B over A then correctly
dropped it, because a rebase replays behaviour, so the fixture now produces every write from a rule.
