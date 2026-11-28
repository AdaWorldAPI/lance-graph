# D-TGB-7: landing squashes a DR64 selection

**Date:** 2026-11-28 · **D-ids:** D-TGB-7 · **Status:** done

DECISION (2026-11-28): A landing squashes a selection of thoughts, not a
single thought. The 63 thoughts are counterfactuals, kept by choice the way a
branch is kept in GitHub.

`ThoughtTables::land(selection: u64)` takes a DR64 mask in which bit `i` is
W = `i`. That is the address each thought already carries, both in its
CE64 witness bits (53..58, `CausalEdge64::w_slot`) and as its slot index.
Bit 0 is W0, and selecting it is refused.

The selected thoughts are squashed under the D-TGA-5 divergence rule: every
slot any of them changed is taken, and two of them that disagree on a slot are
refused, with nothing changed. The squashed result goes out as ordinary sparse
deltas, applied to W0 with `RowDelta::apply_to`. Unselected thoughts are left
untouched. The open point in the previous entry about other live thoughts is
closed: they are counterfactual branches by choice.

Tests: 2 new, 2 adapted. Two disables were each seen red: one drops the
divergence check, the other ignores the mask.
