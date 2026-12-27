# An id says nothing about its value unless its column has a type

**Date:** 2026-12-27 · **Status:** MEASURED (`census-09158b3.tsv`), xlog#38, #39 (D-XCPU-2F, D-XCPU-0D part 1).

A join needs only equal ids for equal values. An order needs the values. In
`xlog-cube` a 32-bit value is its bits and an `i64` or `f64` value its rank, so
one id means different things in different columns, and a host that puts plain
ids says nothing about them. A comparison of values is therefore refused while
some relation put as plain ids may hold values of that type.

Result: the 16 float rules of the corpus agree with the naive evaluator; 183
rules agreed before, 199 do now, none lost.

Limits:

- These 16 rules have one independent evaluator. Datafrog does not read floats.
- Signed, bool and symbol comparisons are checked by `xlog-cube`'s own tests
  only; the corpus has no rule that compares them.
- **Open:** `is` and aggregates in the evaluator (30 refused rows have no second
  answer yet).
