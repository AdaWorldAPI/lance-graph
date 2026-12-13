# 2026-12-13 — HalfKAv2_hm feature index, written as closed formulas and checked by behaviour

**Status:** VERIFIED-IN-CODE · TEST-PINNED (`crates/halfka-feature-index`, 12 unit tests + 4 oracle tests + 1 doctest) · OPEN (threat features and usefulness against a teacher).

- `feature_index(perspective, square, piece, king_square)` is three closed formulas: a king bucket `4·(7 − rank) + (7 − file)` on the perspective-oriented king square mirrored to files e–h; one of eleven piece planes (five kinds in two colours, own colour first, plus one plane shared by both kings); and the piece's square under the same orientation. `DIMENSIONS = 32 · 704 = 22 528`.
- `tests/oracle.rs` compares it with `stockfish-rs`'s `half_ka::make_index` over all 98,304 valid inputs and checks the outputs cover all 22,528 features. `stockfish-rs` is a dev-dependency only; the crate has no normal dependencies and is excluded from the workspace.
- Disable runs: swapping the bucket's file order, and swapping own/opponent plane order, each fail the oracle test.
- Companion primitive: `ndarray::hpc::feature_accumulator` (ndarray #455), the `i16` refresh/delta accumulator these indices select columns for.

- Wiring (`src/accumulate.rs`): `active_features`, `refresh` and `update` take a position as `(square, piece)` pairs and a borrowed weight table, and run `ndarray::hpc::feature_accumulator`. `update` applies the multiset difference of the two feature lists and returns `NeedsRefresh` (writing nothing) when the perspective's own king moved.
- `tests/net_oracle.rs` loads `nn-1b6a82263149.nnue` through `stockfish-rs`, feeds its feature-transformer biases and weights to the wiring, and compares with `HalfKaAccumulator::refresh` on 6 positions and after every legal move from each: 314 deltas applied, 18 refreshes, all equal. The test prints SKIPPED and returns when no net is present.

- Branch ranking (`src/rank.rs`): `rank_and_branch` gives each candidate (a move and its resulting position) accumulators by `update` from the parent's (refresh on an own-king move), scores them with a caller-supplied scorer, ranks best first, and branches the best into a `lance_graph_thought_git::slots::SlotPool` from main or a live parent. The score orders branching only: a branched slot keeps the pool's empty `CausalEdge64` (F = C = 0), so the divergence resolver cannot land on it. Ranking branches only into free slots and never squashes or evicts a live thought.
- `tests/rank_net.rs`: every legal move of 3 positions (125 candidates) is scored by evaluating the incrementally maintained HalfKA sums plus the reference's threat sums through the net (`evaluate_accumulator`); each score equals the reference's own `evaluate`. Top moves: Nf3xe5, Ne5xg6, d7xc8=Q.

OPEN: threat features are still taken from the reference; usefulness against a teacher (EAW-8 Part B: recall@k at equal budgets) is not measured.
