# 2026-12-13 — RIR census refreshed at xlog b64dfb4: no earlier row changed; 13 new rows from upstream tests

**Status:** MEASURED.

`cargo run --release --manifest-path crates/xlog-coverage-probe/Cargo.toml --example reconcile` was run over `xlog-integration/tests/*.rs` (47 files) at xlog `b64dfb4`, against the native Cube at lance-graph `c88cb6d`. xlog `b64dfb4` is the fork's `main` after it was reset to upstream, the fork's changes replayed (xlog#17), and backward Reach routed (xlog#18). The probe tests pass at the new pin (70 tests).

Compared with the `d6de529` census, as multisets of rows with the file-path prefix stripped:
- None of the 438 earlier rows changed.
- 13 rows are new, all from upstream's new tests: 8 oracle-agrees in `executor_config_tests.rs`, and 5 refused in `test_ground_term_encoding.rs` (2 `Project over Project`, 3 reading the refused relation `next`).

Totals: 243 rules; 122 oracle-agrees, 72 refused, 49 refused-on-data, 0 disagreements. Routes are unchanged: 29 `set`, 2 `reach`.

Why the cube changes since `d6de529` move no row: no corpus program has a backward one-column recursion, a recursion step without a filter, or a one-column projection of a recipe head. Their witnesses are xlog-cube's own tests (`derived_heads`, `sets`).

OPEN:
- The two new `Project over Project` refusals in `test_ground_term_encoding.rs` (`next`, `__xlog_constraint_0`) are not classified.
