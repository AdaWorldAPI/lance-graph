# 2026-12-13 — halfka Part C: SEE and influence orderings against NNUE admission

**Status:** MEASURED (`crates/halfka-feature-index/examples/part_c.rs`, `examples/common/heuristic.rs`) · TEST-PINNED (7 heuristic tests, 3 disable-verified; 2 new chance tests, 1 disable-verified) · OPEN (a verifier independent of the net; a search-cost-aware ordering).

Follow-up to `2026-12-13-halfka-part-c-verification-economics.md`, with three new arms and the six review fixes from #2370 applied (full width = every legal move, actual oracle cost, chance-control mates and nodes, NNUE preparation charged to its ranking). All arms re-measured in one run per setting; the numbers below supersede the earlier entry's.

- **SEE:** exact static exchange on the target square (least valuable attacker first, x-rays through occupancy, either side may stop). Quiet moves score minus the value of the moved piece when it can be taken.
- **Influence:** change in (own attacked squares + 2 × attacks on the enemy king zone) minus the opponent's.
- **see+infl:** SEE first, influence as tie-break (`see·1000 + clamp(infl, ±499)`).

| run | NNUE (plain) at target | best non-NNUE arm at target | saving |
|---|---|---|---|
| masters, d=1 | W=16, 13,750 µs | SEE W=32, 26,418 µs | 48% |
| lichess 2300+, d=1 | W=32, 21,158 µs | SEE W=32, 21,351 µs | 1% |
| masters, d=2 | W=16, 100,814 µs | every control W=all, 227,386 µs | 56% |
| lichess 2300+, d=2 | W=32, 148,011 µs | see+infl W=32, 156,183 µs | 5% |

- Matched budget, value-full at W=8, masters d=1: NNUE 0.920, see+infl 0.585, SEE 0.439, influence 0.443, MVV-LVA 0.390. see+infl is the best cheap arm in every run at every W ≤ 16 and halves regret at W=1 (301 vs 749 cp, masters d=1).
- SEE admits captures, and a capture costs more to verify: at d=2 an SEE-admitted candidate averages about 2× the nodes of an MVV-LVA one at W=1. Its quality gain is partly eaten by verification cost, so at d=2 on masters no SEE arm reaches the target below full width.
- Ranking cost per position: MVV-LVA ≈ 9 µs, SEE ≈ 12 µs, influence and see+infl ≈ 21 µs, plain NNUE 310–372 µs, harness NNUE 608–730 µs.
- Frontier: plain NNUE is non-dominated from W=2 upward in all four runs. see+infl W=1 is non-dominated at d=1 (and W=2 on lichess); influence W=32 is non-dominated on lichess.
- Unresolved: 0 at the 200,000-node cap. No position had more than 63 legal moves, so W=all equals W=63 in these samples.
- Limits as before: the verifier shares the net with the NNUE arm, so value-full partly measures agreement with itself; played-move agreement is the independent measure.
