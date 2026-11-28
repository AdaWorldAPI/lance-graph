# D-TGB-7: W0 is main; resident squash

**Date:** 2026-11-28 · **D-ids:** D-TGB-7, D-TGB-1 · **Status:** done

DECISION (2026-11-28): W0 is main, the persisted state. W1..63 are in memory only.

So the givens layer needs no code. `ThoughtTables` already borrows W0 as its
base (`&[NodeRow]`), and the givens are W0's rows, read in place. No hydrated
givens table exists.

`ThoughtTables::squash(from, into, from_is_older)` folds one resident thought
into another. Slot by slot, the younger thought's bytes win. This is the merge
`slots::Pressure::Squashed` asks of its caller. The squash is all-or-nothing:
every merged row is checked against `into`'s placement before any row is
stored. Afterwards `from` is discarded.

There are 3 tests. Two disables were each seen red: swapping younger and older
fails all 3 tests, and removing the pre-check fails the atomicity test.

OPEN: landing a thought into W0 through `LanceCycleWriter` (EXO-148).
