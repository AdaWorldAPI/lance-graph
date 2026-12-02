# KAF-1 diff equivalence proved from compiler facts by a writer census (2026-12-02)

**Status:** MEASURED, lab only. Probe `.claude/probes/2026-12-02-kaf1-diff-equivalence/` (preregistered).

From Charon LLBC alone, a census of every writer of the private `Table.deltas` map shows stored
deltas are canonical, so `ThoughtTables::diff` equals the row comparison. Four arms, all as
preregistered and all agreeing with a public-API execution oracle:

- A0 (`main`): PROVED, no divergence.
- M1 (`between` keeps a zero word): UNKNOWN, oracle diverges.
- M2 (a public writer of caller deltas): UNKNOWN, oracle diverges.
- M3 (a public writer of `restrict` results): PROVED, no divergence.
- M4 (a caller's delta passed through `restrict`, added after review, not preregistered): UNKNOWN,
  oracle diverges. The first census accepted any `restrict` result and read PROVED here; it now
  traces `restrict`'s receiver (Codex review, #2266).

Disabling provenance, the guard check or the receiver trace turns M2, M1 or M4 to PROVED.

The invariant needed no supplied intent: module privacy closes the writer set. The producers
(`between`, `restrict`) are pattern-checked, not proved.

Cost: warm Charon re-extraction about 11 s per edit dominates; the analysis itself is under 60 ms.

OPEN:
- a proof of the producer lemma;
- the `retain`-closure rule is unexercised by a real arm;
- `cfg(test)` writers are a declared gap;
- census is a probe script, not a Codegraph row kind or incremental.
