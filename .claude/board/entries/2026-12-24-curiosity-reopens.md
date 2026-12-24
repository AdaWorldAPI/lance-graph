# 2026-12-24 — D-CURIOSITY-REOPENS-1: a contradiction reopens a harvested frontier edge

**Status:** TEST-PINNED (`exploration::tests`, `tests/curiosity_evidence_identity.rs`). Found in EXO-654 (HELIX-LEARN-CC-010); the same failure was measured independently in EXO-656 (HELIX-LEARN-CR-008 §6, permanent coverage re-learned 0 of 5 changed regions).

## The failure

`FrontierEdge::curiosity` was `1/(queries+1) · (1 − confidence)`. NAL confidence is the amount of evidence, so a denial raises it; the disagreement is only in the frequency, which the score never read. A contradicted edge became quieter than an uncontradicted one.

## DECISION

- **SCOPE:** `FrontierEdge::{curiosity, curiosity_gestalt}` share one term, `1 − c·|2f − 1|`, i.e. one minus the planner's `basin_resonance` stakes (`2·|expectation − 0.5|`). No field, no state owner, no change to revision.
- **BASIS:**

| belief | asked | before | after |
|---|---|---|---|
| seed, never asked | 0 | 0.5000 | 0.6000 |
| 10 confirmations | 10 | 0.0053 | 0.0225 |
| + 1 contradiction | 10 | 0.0049 | 0.0339 |
| + 10 contradictions | 10 | 0.0028 | 0.0886 |
| + 200 copies of it, no source identity | 10 | 0.0009 | 0.0216 |

- For unanimous evidence (`f` 0 or 1) the score is bit-identical to before, so `pop_readout` (which uses `f = 1`) cannot move.
- Refused as the reopening signal: `Belief::contradiction`, a running maximum that never comes down; and `GraphSignals::contradiction_rate`, one number for the whole graph, which lifts every edge alike.
- **REVISIT WHEN:** a producer of `ExplorationResult::denied` exists. `extract_from_text` returns none, so only a caller can deliver a denial today.

## What each part is for

- Copies: `BeliefArena` refuses a repeated source by `Stamp`. `NarsTruth` has no source identity, so without the arena a copy counts; the score then rises, settles the other way and comes down.
- Noise: a coin stays undecided for ever. `query_count` is what quiets it, so it was kept.
- Retraction: the score is a function of the truth, so a truth rebuilt without the withdrawn evidence gives the old bits back.

Five deliberate breaks, each red: the old formula, the query count ignored, the sign kept, the steered score left on the old term, the amount of evidence ignored.

## OPEN

- A contradicted edge overtakes its harvested peers, not an edge nobody has asked about (0.034 against 0.6). Whether it should is a policy question; the queries already spent still divide.
- `lance-graph-osint/examples/stream_explore.rs` holds its own copy of the old formula.
