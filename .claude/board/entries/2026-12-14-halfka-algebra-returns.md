# 2026-12-14 — The HalfKA algebra returns to lance-graph; only its GPL oracle stays in stockfish-rs

**Status:** FIXED · Corrects `2026-12-13-chess-moves-to-stockfish-rs.md` (#2375, stockfish-rs #54) for `crates/halfka-feature-index`.

- DECISION (operator, 2026-12-14): the NNUE HalfKA algebra belongs in lance-graph. It is chess-agnostic and GPL-free, which is why it lived here: the library depends only on ndarray, `causal-edge`, `lance-graph-contract` and `lance-graph-thought-git`.
- #2375 moved the whole crate because its dev-dependencies (stockfish-rs as oracle, shakmaty) are GPL. Only those had to leave.
- Restored here: `src/` (lib, accumulate, rank) byte-identical to `f5c0a3a4d`, the workspace `exclude` entry, and the two epistemic-writer census rows for `rank.rs`. The manifest has no dev-dependencies, so nothing GPL is linked, even in tests.
- In stockfish-rs, the oracle tests and the Part B/C examples become `crates/halfka-oracle`, which depends on this crate by path.
- Unchanged: the 2026-12-13 decision that chess is never a dependency of lance-graph still holds, since the algebra imports no chess crate. The twins chess arm stays in stockfish-rs.
- Measured: `cargo tree -e normal,dev` names no shakmaty or stockfish crate. 14 unit tests pass, the census test passes, and clippy and fmt are clean.

OPEN: none.
