# 2027-01-02: a count of pairs held once is the popcount of their row

**Status:** implemented and tested. Relations that hold a pair twice: OPEN.
**Order:** Jan, 2027-01-02, EXO-489: counts are `popcount(presence & selection)`.

Without a selection, `Cube::degrees_into` added to one counter for each row
(`GroupReduce Count`). With one it already took the popcount of the presence row
ANDed with the selection. Where no pair is held twice, the presence plane gives
every row an address, so the plain count now goes the same way. No new function,
plane or index.

All 256 keys, in a probe over the cube's own plane, AVX-512, medians, same answers:

| Pairs, each held once | Before | The popcount |
|---|---|---|
| 218 | 0.5 to 0.7 µs | 0.14 to 0.16 µs |
| 4,096 | 7 to 8 µs | 0.15 to 0.17 µs |
| 65,536 | 143 to 150 µs | 0.14 to 0.18 µs |

**Cold:** the first count builds the pair plane, 219 µs for 65,536 pairs, where a
first count took 145 µs. A relation with repeats builds it too, once per state,
to see that it has them.

## `stats().programs`

It says how many mask-risc programs ran, and the popcount is none. Jan decided
that it says so. Four tests of `08b8fe10` fixed the old number. They are named in
`consumer_compat.sh` (`NO_LONGER`) and left out of `old-tests`, and nothing else
is. In this tree they check the same answers. `view_admission.rs` tells by the
counter whether anything ran, so its relation now holds one edge twice and runs a
program again.

## Open

- Pairs held twice still go through the counters. Their occurrences need an
  address of their own, as in `tests/conversation_tile.rs`: *(key, which one of
  the key)*. That is intake's to give.
- Keys with very many occurrences: 129 pages of 256 x 256, mostly empty, for
  65,536 occurrences of which half are on one key.
