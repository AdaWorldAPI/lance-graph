# 2027-01-02: a landing names its own row when it is cast

**Status:** implemented and tested. Closes the OPEN point "Row 0" of
`2026-12-31-consumer-compatibility-and-the-address-contract.md`.
**Order:** Jan, HELIX-REGISTER-CONVERGENCE-02, step 5.

## What was wrong

The row of a landing was worked out when the casts were collected, by counting
them (`ThoughtCycle::next_row`). A cast by somebody else in between, such as
`restage_held`, took the row of the landing, and the landing went to row 0. The
resident W0 refused it on reading, after it had been published.

## What holds now

- `BatchWriter::cast_at(on_behalf, moves, payload, row)` is `cast` for a payload
  that lands on a row, and `BatchWriter::row_of(cast)` reads it back. The row
  stays at the position of its `CastId`, with one bit that says whether there is
  one. So row 0 and no row are two things, without a reserved number.
- `collect_casts` takes the row of the cast, and asks `row_of(owner)` for the
  others. It still asks once for every cast, in cast order, because
  `next_row` counts the calls.
- `ThoughtCycle` casts its landings with `cast_at`.

Unchanged: every public signature, cast order, stream positions, moves, payload
bytes, the seal and its hash. A writer that never names a row keeps nothing for
it. One that does keeps 8 bytes and 1 bit for each cast.

`owner` and `row` stay two addresses: one mailbox lands on several rows, and two
mailboxes on one.

## Checked

`a_foreign_cast_sends_no_landing_to_another_row`: 0 to 3 foreign casts before
the landings and one after, landings on rows 2 and 5 and on rows 0 and 5, each
read back by the resident W0. It fails when `collect_casts` ignores the row of
the cast.

`a_named_row_is_the_row_that_is_sealed_and_offered_again`, through `seal_cycle`
and the existing fake sink: two owners on named rows, row 0 among them and
written twice, a cast without a payload, and a cast of before whose row comes
from its owner. The batch equals one frozen from landings written by hand, the
retry offers it again, and the order the casts are handed in changes nothing. It
also fails when `seal_cycle` no longer sorts the moves, which no test saw before.

## Still open

- A caller of its own that uses `cast` with a payload and a `row_of` that counts
  has the same fault as before. Only it knows the row; `cast_at` is there for it.
- #2582 rewrites the loop of `collect_casts` with `drain_casts`, which borrows
  the writer. Merged as text, `writer.row_of(cast)` does not compile there. Its
  iterator has to hand out the row too.
- `next_row` and its queue are no longer needed for the address. They stay
  because `next_row` is public and the queue says whether a cast is staged.
