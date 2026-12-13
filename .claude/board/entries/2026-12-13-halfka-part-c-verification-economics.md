# 2026-12-13 — halfka Part C: verification saved by NNUE admission at matched quality

**Status:** MEASURED (`crates/halfka-feature-index/examples/part_c.rs`, `part_c_cost.rs`) · TEST-PINNED (6 part_c tests, 4 disable-verified; 11 shared) · OPEN (a verifier independent of the net; adaptive W; certification arm UNBOUND).

An arm admits its top W candidates; the verifier `v = −search(child, d)` scores only those; the decision is the best verified value, ties broken by the arm's rank. Every candidate is verified once per position and every arm and W read that shared result; its cost is reported apart and never charged to an arm. An arm's cost = its own ranking of all legal moves + branch work + verification of the admitted candidates + argmax.

| run | positions | full width: verif. / µs | NNUE reaches target at | NNUE verif. / total µs (plain scorer) | best control | saving vs best control |
|---|---|---|---|---|---|---|
| masters, d=1 | 998 | 34.85 / 32,032 | W=16 | 15.56 / 14,566 | W=63, 32,034 µs | 55% |
| lichess 2300+, d=1 | 989 | 33.68 / 26,350 | W=32 | 28.93 / 22,997 | W=63, 26,351 µs | 13% |
| masters, d=2 | 250 | 34.94 / 254,258 | W=16 | 15.74 / 112,591 | W=63, 254,259 µs | 56% |
| lichess 2300+, d=2 | 249 | 33.91 / 193,099 | W=32 | 28.89 / 165,677 | W=63, 193,100 µs | 14% |

- Target (pre-registered, ties corrected to value equivalence): value-equivalent agreement with the full-width verifier ≥ 0.95 and played-move agreement within 0.005 of the arm's own full width. No control reaches it below full width.
- Matched budget, masters d=1, W=8: value-full NNUE 0.923 ± 0.017 vs mvv-lva 0.392 ± 0.030; played move 0.501 vs 0.292 (95%, clustered by game). NNUE ahead at every W ≤ 32 in every run.
- Ranking cost per position: harness NNUE 622–781 µs, plain `evaluate` 321–411 µs, mvv-lva ≈ 9 µs; branch ≤ 0.9 µs. Plain and harness give identical scores on all 85,266 candidates, so the halfka incremental path is strictly dominated (it still runs two reference refreshes). At W=1 mvv-lva is the cheapest non-dominated point.
- Unresolved: 0 at the pre-registered cap (200,000 nodes). Sensitivity at cap 2,000 (masters d=2): 602 unresolved in 92/250 positions; complete-case keeps easier positions (lower teacher rank for every arm); the conclusion holds (NNUE W=16 vs controls W=63); played-move bounds overlap from W=16.
- Limits: the verifier uses the same net as the NNUE arm, so full-width agreement is partly circular; played-move agreement is the independent measure and saturates near 0.44–0.50 even at full width. No certification is produced or read; Epi5 stays `Open`.
