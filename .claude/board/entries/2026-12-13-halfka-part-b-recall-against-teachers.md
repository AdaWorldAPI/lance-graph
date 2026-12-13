# 2026-12-13 — HalfKA branch ranking: Part B recall against search and against played moves

**Status:** MEASURED (`crates/halfka-feature-index/examples/part_b.rs`, `examples/part_b_games.rs`) · TEST-PINNED (shared harness + game reader, 9 example tests) · OPEN (depth-8 teacher, other nets, split by time control).

Part B grades `rank_and_branch` (budget 8 thoughts) by how often the teacher's move is among the top k, against three baselines: captures-first (`mvv-lva`, dense-ranked through `mvv_step`), 16-seed random, and move-generation order. Ranking as merged (main `aaddb1f4e`).

| teacher | positions | nnue r@1 / r@3 / r@8 | mvv-lva r@1 / r@3 / r@8 | chance r@1 |
|---|---|---|---|---|
| search depth 4 (bench) | 44 | 0.295 / 0.614 / 0.886 | 0.205 / 0.386 / 0.659 | 0.052 |
| search depth 6 (bench) | 44 | 0.295 / 0.614 / 0.864 | 0.250 / 0.455 / 0.682 | 0.052 |
| played move, masters (2,000 games) | 31,702 | 0.224 / 0.523 / 0.844 | 0.159 / 0.265 / 0.404 | 0.038 |
| played move, lichess 2300+ Nov 2025 (2,000 games) | 31,182 | 0.232 / 0.490 / 0.762 | 0.182 / 0.298 / 0.447 | 0.043 |

- nnue − mvv-lva recall@1, 95% clustered by game: masters +0.065 ± 0.005, lichess +0.050 ± 0.005.
- Hindsight gate: the ranker reads a game only through `TemporalPov::at(v, 0)`; per run about 31k future reads were refused and 0 admitted (asserted). Disable run: a `view` that ignores the point of view fails both gate tests.
- Depth 8 on the bench was stopped at the background time limit (about two hours) with no output.
- Only `nn-1b6a82263149` loads in stockfish-rs, so no second net was tested.

Corpora are not committed; `part_b_games` reads `PART_B_PGN` (file or directory) and skips without it.
