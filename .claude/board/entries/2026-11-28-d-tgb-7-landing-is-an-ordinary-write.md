# D-TGB-7: landing is an ordinary write

**Date:** 2026-11-28 · **D-ids:** D-TGB-7 · **Status:** done

DECISION (2026-11-28): W0 is what would exist with no thought git.

So landing adds nothing of its own. It needs no commit id and no witness, and
it writes no extra row. `ThoughtTables::land(thought)` returns the thought's
sparse row deltas, as row ordinal and delta in ordinal order, then frees the
thought. The caller writes each delta into W0 with `RowDelta::apply_to`. The
canonical path, the batch writer cast and then `LanceCycleWriter`, takes it as
any other sparse write. Because the base is borrowed, W0 can only be written
after the tables are dropped. A slot-placed thought lands only its own slot.

There are 3 tests. Two disables were each seen red. When `apply_to` skips the
edge slot, the landed rows no longer equal the direct write. When `land`
ignores the placement mask, a table-mate's slot lands with it.

OPEN: what happens to the other live thoughts when one lands. Their deltas are
against the old W0, and the tables end when W0 is written. Today they go with
the tables. They are not rebased and not carried.
