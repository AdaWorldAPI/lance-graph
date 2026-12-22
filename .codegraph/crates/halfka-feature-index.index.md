# halfka-feature-index

crate: halfka-feature-index
path: crates/halfka-feature-index
workspace: excluded
digest: 0329091dd0934c4a
evidence legend: ../index.md#evidence-legend

Generated; the code is the truth. See ../index.md.

## Depends on

- dep causal-edge normal — crates/halfka-feature-index/Cargo.toml:28 CONFIRMED
- dep lance-graph-contract normal — crates/halfka-feature-index/Cargo.toml:30 CONFIRMED
- dep lance-graph-thought-git normal — crates/halfka-feature-index/Cargo.toml:25 CONFIRMED
- dep ndarray normal — crates/halfka-feature-index/Cargo.toml:22 CONFIRMED

## Depended on by


## Public items

- enum WireError [pub] — crates/halfka-feature-index/src/accumulate.rs:25 CONFIRMED
- enum Update [pub] — crates/halfka-feature-index/src/accumulate.rs:51 CONFIRMED
- fn active_features [pub] — crates/halfka-feature-index/src/accumulate.rs:86 CONFIRMED
- fn refresh [pub] — crates/halfka-feature-index/src/accumulate.rs:114 CONFIRMED
- fn update [pub] — crates/halfka-feature-index/src/accumulate.rs:137 CONFIRMED
- mod accumulate [pub] — crates/halfka-feature-index/src/lib.rs:35 CONFIRMED
- mod rank [pub] — crates/halfka-feature-index/src/lib.rs:36 CONFIRMED
- const PER_BUCKET [pub] — crates/halfka-feature-index/src/lib.rs:43 CONFIRMED
- const BUCKETS [pub] — crates/halfka-feature-index/src/lib.rs:45 CONFIRMED
- const DIMENSIONS [pub] — crates/halfka-feature-index/src/lib.rs:47 CONFIRMED
- const WHITE [pub] — crates/halfka-feature-index/src/lib.rs:50 CONFIRMED
- const BLACK [pub] — crates/halfka-feature-index/src/lib.rs:52 CONFIRMED
- const KING [pub] — crates/halfka-feature-index/src/lib.rs:54 CONFIRMED
- fn feature_index [pub] — crates/halfka-feature-index/src/lib.rs:73 CONFIRMED
- const EVAL_PER_FREQUENCY_STEP [pub] — crates/halfka-feature-index/src/rank.rs:37 CONFIRMED
- const ONE_PLY_CONFIDENCE [pub] — crates/halfka-feature-index/src/rank.rs:41 CONFIRMED
- fn eval_belief [pub] — crates/halfka-feature-index/src/rank.rs:46 CONFIRMED
- struct Ranked [pub] — crates/halfka-feature-index/src/rank.rs:58 CONFIRMED
- enum RankError [pub] — crates/halfka-feature-index/src/rank.rs:70 CONFIRMED
- struct Parent [pub] — crates/halfka-feature-index/src/rank.rs:79 CONFIRMED
- struct Table [pub] — crates/halfka-feature-index/src/rank.rs:87 CONFIRMED
- fn rank_and_branch [pub] — crates/halfka-feature-index/src/rank.rs:114 CONFIRMED

## Imports from in-scope crates

### causal-edge
- use causal_edge::CausalEdge64 — crates/halfka-feature-index/src/rank.rs:30 CONFIRMED
- use causal_edge::PlasticityState — crates/halfka-feature-index/src/rank.rs:30 CONFIRMED
### lance-graph-contract
- use lance_graph_contract::epistemic_state5::Certification3 — crates/halfka-feature-index/src/rank.rs:31 CONFIRMED
- use lance_graph_contract::epistemic_state5::Epi5Gen — crates/halfka-feature-index/src/rank.rs:31 CONFIRMED
- use lance_graph_contract::epistemic_state5::EpistemicState5 — crates/halfka-feature-index/src/rank.rs:31 CONFIRMED
- use lance_graph_contract::epistemic_state5::Topology2 — crates/halfka-feature-index/src/rank.rs:31 CONFIRMED
### lance-graph-thought-git
- use lance_graph_thought_git::resolve::certification_rank — crates/halfka-feature-index/src/rank.rs:32 CONFIRMED
- use lance_graph_thought_git::resolve::expectation_key — crates/halfka-feature-index/src/rank.rs:32 CONFIRMED
- use lance_graph_thought_git::slots::LIVE_SLOTS — crates/halfka-feature-index/src/rank.rs:33 CONFIRMED
- use lance_graph_thought_git::slots::Slot — crates/halfka-feature-index/src/rank.rs:33 CONFIRMED
- use lance_graph_thought_git::slots::SlotPool — crates/halfka-feature-index/src/rank.rs:33 CONFIRMED
- use lance_graph_thought_git::slots::Stale — crates/halfka-feature-index/src/rank.rs:33 CONFIRMED
- use lance_graph_thought_git::resolve::Decision cfg=test — crates/halfka-feature-index/src/rank.rs:168 CONFIRMED
- use lance_graph_thought_git::resolve::decide cfg=test — crates/halfka-feature-index/src/rank.rs:168 CONFIRMED
- use lance_graph_thought_git::slots::Eviction cfg=test — crates/halfka-feature-index/src/rank.rs:169 CONFIRMED

## Calls

CALL_GRAPH=ARTIFACT_MISSING
- calls ARTIFACT_MISSING — no ruff_charon artifact for this crate UNKNOWN

## Architecture

- none

Generated from Cargo manifests — extracted relationships only.

```mermaid
flowchart LR
  n3["causal-edge"]
  n26["halfka-feature-index"]
  n46["lance-graph-contract"]
  n78["lance-graph-thought-git"]
  n26 --> n3
  n26 --> n46
  n26 --> n78
```
