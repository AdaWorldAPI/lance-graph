# The rules the cube still refuses are few enough to name

**Date:** 2026-12-27 · **Status:** MEASURED (`census-8416bb6.tsv`), xlog#40, #41 (D-XCPU-2G, 2H, 0D part 2).

XLOG's integration tests hold 243 compiled rules. 221 now agree with the naive
evaluator, 199 did before; none was lost and none disagrees. The 22 new ones are
arithmetic (`Z is X + Y`), the queries that read it, and `count` and `sum`.

A computed value takes the next free id, so ids already handed out never move.
The price is that an order over ids has to be made again whenever a value lane
grows, also when the new value takes an id the map already holds.

Limits:

- The 22 rules have one independent evaluator. Datafrog has neither arithmetic
  nor aggregates.
- `logsumexp` is checked by `xlog-cube`'s own tests only; the corpus has no rule
  that uses it.
- **Open:** 13 refused and 5 refused-on-data rules, and an aggregate over a
  computed value. More than 256 distinct ids stay refused (D-XCPU-4A).
