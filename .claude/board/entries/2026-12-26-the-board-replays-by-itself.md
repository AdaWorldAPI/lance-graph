# 2026-12-26 — D-AUTO-REPLAY-0: the board replays by itself after a landing, and data can change that

**Status:** TEST-PINNED (`lance-graph-flow/tests/cycle.rs`). Claimed on EXO-489; follows CC-026 on EXO-654 and D-TIE-RULE-0.

**DECISION (owner, 2026-12-26):** after a landing the other thoughts replay automatically. That is the default, and data used as configuration can change it.
**SCOPE:** a board driven by `ParkedBoard::run`. `Board::step` and `Board::onto` stay for callers that drive the board themselves.
**BASIS:** until now the caller had to load the new W0 and call `Board::onto`; without that, every later landing was refused.
**REVISIT WHEN:** a replay after every landing costs more than judging thoughts over the newest W0 is worth. The switch for that is `Replay::WhenFenced`.

| `RunConfig.replay` | W0 is loaded again and the live thoughts replay |
|---|---|
| `AfterLanding` (default) | after every landing, while a mailbox is still at work |
| `WhenFenced` | only when a landing was refused because W0 had moved |
| `Never` | not at all; the refusal reaches the caller |

The caller supplies a `W0Source`, which returns the rows of a version. The board borrows them only while it thinks over them. `Board::park` lets go of W0, so the old rows are freed before the new ones are loaded, and a long run does not hold one copy per landing. This is why `ThoughtCycle` and `Board` now name the lifetime of the store apart from the lifetime of W0.

A load that fails returns the board intact, and it can run again. A refusal that names the version the board is already over is reported instead of being loaded again, so a broken sink does not make the board spin.

## OPEN

- A replay loads all rows of W0 and runs every live thought of every mailbox again. Loading only the changed rows is not built, and the cost is not measured.
- There is no `W0Source` over a Lance dataset yet. The tests read an in-memory store.
- Evidence that arrives after `Commit` still reaches nobody.
