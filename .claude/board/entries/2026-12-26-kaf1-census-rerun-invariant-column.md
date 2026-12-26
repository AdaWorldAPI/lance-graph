# KAF-1 census re-run on main; certificates name their invariant (2026-12-26)

**Status:** MEASURED, lab only. `.claude/probes/2026-12-02-kaf1-diff-equivalence/rerun.sh`,
`lance_graph_codegraph::certificate` (format 3), `Codegraph::licence`, fixtures `kaf1_3d55c28`.

- `rerun.sh <commit> <name>` applies the B arms to a worktree, extracts each with Charon, runs the
  census and the execution oracle, runs the `container-summary` disable on B5, and writes the
  census, the runs file and the codegraph store. The runs file is derived from those
  measurements (it was hand-written); only preregistration is declared.
- On `main` at `3d55c284a`: B0 PROVED with no divergence; B2/B4/B5/B6 UNKNOWN with divergence; the
  disable flips B5 to PROVED while execution still diverges. The derived runs file equals the
  hand-written one byte for byte.
- The store of that revision licenses the canonical-delta rewrite for an LLBC of `main` (6
  writers, Causes, rests on a lemma); `ruff_charon stale` reports the 82f62b216 store as stale and
  this one as current.
- Census format 3 adds `invariant` (`kaf1.canonical_delta`); `licence` counts only certificates of
  the invariant asked for. Disable: dropping the filter turns exactly
  `certificates_of_another_invariant_never_license` red.

OPEN:
- the store fixture is pinned to one commit and goes stale when the crate moves. DECISION
  (2026-12-26): the re-run stays manual (`rerun.sh`); no CI gate on `ruff_charon stale`, because it
  would block every thought-git change until someone re-runs Charon (nightly toolchain);
- `Codegraph::certified` still spans every invariant on the store (its 20 callers left unchanged);
- the lane-0 filter is never exercised; `after`'s in-place comparison is not generated.
