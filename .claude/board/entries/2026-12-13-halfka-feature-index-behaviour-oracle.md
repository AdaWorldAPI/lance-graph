# 2026-12-13 — HalfKAv2_hm feature index, written as closed formulas and checked by behaviour

**Status:** VERIFIED-IN-CODE · TEST-PINNED (`crates/halfka-feature-index`, 9 unit tests + 3 oracle tests + 1 doctest) · OPEN (no evaluator reads the accumulator yet).

- `feature_index(perspective, square, piece, king_square)` is three closed formulas: a king bucket `4·(7 − rank) + (7 − file)` on the perspective-oriented king square mirrored to files e–h; one of eleven piece planes (five kinds in two colours, own colour first, plus one plane shared by both kings); and the piece's square under the same orientation. `DIMENSIONS = 32 · 704 = 22 528`.
- `tests/oracle.rs` compares it with `stockfish-rs`'s `half_ka::make_index` over all 98,304 valid inputs and checks the outputs cover all 22,528 features. `stockfish-rs` is a dev-dependency only; the crate has no normal dependencies and is excluded from the workspace.
- Disable runs: swapping the bucket's file order, and swapping own/opponent plane order, each fail the oracle test.
- Companion primitive: `ndarray::hpc::feature_accumulator` (ndarray #455), the `i16` refresh/delta accumulator these indices select columns for.

- Wiring (`src/accumulate.rs`): `active_features`, `refresh` and `update` take a position as `(square, piece)` pairs and a borrowed weight table, and run `ndarray::hpc::feature_accumulator`. `update` applies the multiset difference of the two feature lists and returns `NeedsRefresh` (writing nothing) when the perspective's own king moved.
- `tests/net_oracle.rs` loads `nn-1b6a82263149.nnue` through `stockfish-rs`, feeds its feature-transformer biases and weights to the wiring, and compares with `HalfKaAccumulator::refresh` on 6 positions and after every legal move from each: 314 deltas applied, 18 refreshes, all equal. The test prints SKIPPED and returns when no net is present.

OPEN: the accumulator is not yet read by an evaluator or by Thought-Git branch ranking. Threat features (also in this net) are outside this crate.
