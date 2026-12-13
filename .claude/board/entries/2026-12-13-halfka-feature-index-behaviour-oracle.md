# 2026-12-13 — HalfKAv2_hm feature index, written as closed formulas and checked by behaviour

**Status:** VERIFIED-IN-CODE · TEST-PINNED (`crates/halfka-feature-index`, 5 unit tests + 2 oracle tests + 1 doctest; 2 disable runs red) · OPEN (not wired into any accumulator or evaluator).

- `feature_index(perspective, square, piece, king_square)` is three closed formulas: a king bucket `4·(7 − rank) + (7 − file)` on the perspective-oriented king square mirrored to files e–h; one of eleven piece planes (five kinds in two colours, own colour first, plus one plane shared by both kings); and the piece's square under the same orientation. `DIMENSIONS = 32 · 704 = 22 528`.
- `tests/oracle.rs` compares it with `stockfish-rs`'s `half_ka::make_index` over all 98,304 valid inputs and checks the outputs cover all 22,528 features. `stockfish-rs` is a dev-dependency only; the crate has no normal dependencies and is excluded from the workspace.
- Disable runs: swapping the bucket's file order, and swapping own/opponent plane order, each fail the oracle test.
- Companion primitive: `ndarray::hpc::feature_accumulator` (ndarray #455), the `i16` refresh/delta accumulator these indices select columns for.

OPEN: no accumulator or evaluator reads this index yet; wiring it to the ndarray accumulator and to a net's weight table is the next step.
