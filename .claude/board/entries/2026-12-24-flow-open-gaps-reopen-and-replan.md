# 2026-12-24 — D-FLOW-OPEN-GAPS-1: a finished cycle hears nothing, an unchanged one never stops

**Status:** TEST-PINNED (`lance-graph-flow/tests/cycle.rs`, the two `open_gap_*` tests, `--features cycle`). Tests only; `src/` is unchanged. Found in EXO-654 (HELIX-LEARN-CC-013).

## What is pinned

| situation | today | what already works |
|---|---|---|
| evidence against a row after its mailbox reached `Commit` | 0 moves, the thinking is not asked, also not after `Board::onto` the W0 it landed | a new cycle over the landed W0 corrects the row |
| `NoIncrease` for the same evidence again | plans again in every one of 100 rounds, asks each time, writes nothing | `Suspend` for the same evidence rests at once and still lands when new evidence comes |

Both tests are written to turn red when the gap is closed, and say so.

Four deliberate breaks, each red in the expected test: a finished mailbox that casts again, a board that stops after five re-plans, `Suspend` that plans again, a landing that keeps the old byte.

## What the breaks showed

`Commit -> Planning` is refused by the lifecycle itself (`RubiconTransitionError { from: Commit, to: Planning }`). So reopening is a new cycle by contract, never a restarted one. What is missing is only who opens it.

## OPEN

- Who opens the new cycle, and from which signal: no caller does it today that this work found.
- Who recognises "no new source": the thinking (by answering `Suspend`) or the board. The board sees no source identity.
