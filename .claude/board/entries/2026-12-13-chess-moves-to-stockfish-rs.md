# 2026-12-13 — Chess code leaves lance-graph for stockfish-rs

**Status:** DONE (this PR + AdaWorldAPI/stockfish-rs companion) · DECISION (operator): chess is never a dependency of lance-graph.

- `crates/halfka-feature-index` moved whole to stockfish-rs `crates/halfka-feature-index` (as of `f5c0a3a4d`). The 2026-12-13 halfka entries stay as history; their `crates/halfka-feature-index` paths now resolve in stockfish-rs.
- `crates/hidden-state-twins-probe/tests/chess.rs` (the D-TWINS-0 chess arm) moved to stockfish-rs `crates/twins-chess`, which takes the twins library from the lance-graph sibling. The library and the source arm stay here; `quack-boundary-lab` keeps using the library.
- Removed from lance-graph: the `shakmaty` and `stockfish-rs` dev-dependencies, the shakmaty checkout in `hidden-state-twins.yml`, the halfka `exclude` entry, and halfka's two rows in the causal-edge epistemic-writer census.
- Measured: test counts match on both sides (halfka 19, chess arm 3). `cargo fmt --all` in lance-graph now passes without a `../shakmaty` checkout; before, it failed by following `quack-boundary-lab` → `hidden-state-twins-probe` → its chess dev-dependency.

OPEN: none.
