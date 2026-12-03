# nnue-dr64-probe

crate: nnue-dr64-probe
path: crates/nnue-dr64-probe
workspace: excluded
digest: 241e05d93e52be31
evidence legend: ../index.md#evidence-legend

Generated; the code is the truth. See ../index.md.

## Depends on

- dep causal-edge normal — crates/nnue-dr64-probe/Cargo.toml:21 CONFIRMED
- dep lance-graph-arm-discovery normal — crates/nnue-dr64-probe/Cargo.toml:23 CONFIRMED
- dep lance-graph-contract normal — crates/nnue-dr64-probe/Cargo.toml:27 CONFIRMED
- dep lance-graph-planner normal — crates/nnue-dr64-probe/Cargo.toml:25 CONFIRMED
- dep ndarray normal — crates/nnue-dr64-probe/Cargo.toml:19 CONFIRMED

## Depended on by


## Public items

- const SIDE [pub] — crates/nnue-dr64-probe/src/lib.rs:58 CONFIRMED
- const CELLS [pub] — crates/nnue-dr64-probe/src/lib.rs:60 CONFIRMED
- const RING1 [pub] — crates/nnue-dr64-probe/src/lib.rs:62 CONFIRMED
- const RING [pub] — crates/nnue-dr64-probe/src/lib.rs:64 CONFIRMED
- const SLOTS [pub] — crates/nnue-dr64-probe/src/lib.rs:68 CONFIRMED
- const NEIGHBOUR [pub] — crates/nnue-dr64-probe/src/lib.rs:95 CONFIRMED
- const MIN_CERTIFICATION [pub] — crates/nnue-dr64-probe/src/lib.rs:100 CONFIRMED
- fn opposite [pub] — crates/nnue-dr64-probe/src/lib.rs:105 CONFIRMED
- fn neighbor [pub] — crates/nnue-dr64-probe/src/lib.rs:114 CONFIRMED
- fn lane_of [pub] — crates/nnue-dr64-probe/src/lib.rs:127 CONFIRMED
- fn edge_from_counts [pub] — crates/nnue-dr64-probe/src/lib.rs:139 CONFIRMED
- fn weight [pub] — crates/nnue-dr64-probe/src/lib.rs:164 CONFIRMED
- struct Acc [pub] — crates/nnue-dr64-probe/src/lib.rs:174 CONFIRMED
- struct Field [pub] — crates/nnue-dr64-probe/src/lib.rs:183 CONFIRMED
- enum VerdictRefusal [pub] — crates/nnue-dr64-probe/src/lib.rs:192 CONFIRMED
- fn Field::new [pub] — crates/nnue-dr64-probe/src/lib.rs:203 CONFIRMED
- fn Field::edge [pub] — crates/nnue-dr64-probe/src/lib.rs:220 CONFIRMED
- fn Field::sealed [pub] — crates/nnue-dr64-probe/src/lib.rs:226 CONFIRMED
- fn Field::hydrate_ring2 [pub] — crates/nnue-dr64-probe/src/lib.rs:246 CONFIRMED
- fn Field::lane [pub] — crates/nnue-dr64-probe/src/lib.rs:271 CONFIRMED
- fn Field::acc [pub] — crates/nnue-dr64-probe/src/lib.rs:276 CONFIRMED
- fn Field::verdicts [pub] — crates/nnue-dr64-probe/src/lib.rs:295 CONFIRMED
- fn Field::observe [pub] — crates/nnue-dr64-probe/src/lib.rs:307 CONFIRMED
- fn Field::set [pub] — crates/nnue-dr64-probe/src/lib.rs:328 CONFIRMED
- fn Field::refresh [pub] — crates/nnue-dr64-probe/src/lib.rs:345 CONFIRMED
- fn Field::predict [pub] — crates/nnue-dr64-probe/src/lib.rs:361 CONFIRMED
- fn Field::graph_term [pub] — crates/nnue-dr64-probe/src/lib.rs:371 CONFIRMED
- fn shared_moore [pub] — crates/nnue-dr64-probe/src/lib.rs:384 CONFIRMED
- mod tflite [pub] — crates/nnue-dr64-probe/src/lib.rs:391 CONFIRMED
- struct Verdicts [pub] — crates/nnue-dr64-probe/src/tflite.rs:24 CONFIRMED
- fn Verdicts::observe [pub] — crates/nnue-dr64-probe/src/tflite.rs:33 CONFIRMED
- fn Verdicts::truth [pub] — crates/nnue-dr64-probe/src/tflite.rs:39 CONFIRMED
- fn Verdicts::apply [pub] — crates/nnue-dr64-probe/src/tflite.rs:50 CONFIRMED

## Imports from in-scope crates

### causal-edge
- use causal_edge::CausalEdge64 — crates/nnue-dr64-probe/src/lib.rs:49 CONFIRMED
- use causal_edge::PlasticityState — crates/nnue-dr64-probe/src/lib.rs:49 CONFIRMED
- use causal_edge::CausalEdge64 — crates/nnue-dr64-probe/src/tflite.rs:19 CONFIRMED
### lance-graph-arm-discovery
- use lance_graph_arm_discovery::CandidateRule — crates/nnue-dr64-probe/src/lib.rs:50 CONFIRMED
- use lance_graph_arm_discovery::NARS_PERSONALITY_K — crates/nnue-dr64-probe/src/lib.rs:50 CONFIRMED
- use lance_graph_arm_discovery::arm_to_truth_u8 — crates/nnue-dr64-probe/src/lib.rs:50 CONFIRMED
- use lance_graph_arm_discovery::NARS_PERSONALITY_K — crates/nnue-dr64-probe/src/tflite.rs:20 CONFIRMED
### lance-graph-contract
- use lance_graph_contract::epistemic_state5::Epi5ReadError — crates/nnue-dr64-probe/src/lib.rs:51 CONFIRMED
- use lance_graph_contract::band_reading::EdgeProvenance cfg=test — crates/nnue-dr64-probe/src/tests.rs:218 CONFIRMED
- use lance_graph_contract::class_view::ClassId cfg=test — crates/nnue-dr64-probe/src/tests.rs:219 CONFIRMED
- use lance_graph_contract::epistemic_state5::Epi5Declarations cfg=test — crates/nnue-dr64-probe/src/tests.rs:220 CONFIRMED
- use lance_graph_contract::epistemic_state5::Epi5Gen cfg=test — crates/nnue-dr64-probe/src/tests.rs:220 CONFIRMED
- use lance_graph_contract::epistemic_state5::Epi5Reading cfg=test — crates/nnue-dr64-probe/src/tests.rs:220 CONFIRMED
- use lance_graph_contract::rail_geometry::RailAxis cfg=test — crates/nnue-dr64-probe/src/tests.rs:221 CONFIRMED
- use lance_graph_contract::band_reading::EdgeProvenance cfg=test — crates/nnue-dr64-probe/src/tests.rs:380 CONFIRMED
- use lance_graph_contract::class_view::ClassId cfg=test — crates/nnue-dr64-probe/src/tests.rs:381 CONFIRMED
- use lance_graph_contract::epistemic_state5::Epi5Declarations cfg=test — crates/nnue-dr64-probe/src/tests.rs:382 CONFIRMED
- use lance_graph_contract::epistemic_state5::Epi5Gen cfg=test — crates/nnue-dr64-probe/src/tests.rs:382 CONFIRMED
- use lance_graph_contract::epistemic_state5::Epi5Reading cfg=test — crates/nnue-dr64-probe/src/tests.rs:382 CONFIRMED
- use lance_graph_contract::rail_geometry::RailAxis cfg=test — crates/nnue-dr64-probe/src/tests.rs:383 CONFIRMED
### lance-graph-planner
- use lance_graph_planner::chain_replay::ChainStep — crates/nnue-dr64-probe/src/lib.rs:52 CONFIRMED
- use lance_graph_planner::pearl — crates/nnue-dr64-probe/src/lib.rs:53 CONFIRMED
- use lance_graph_planner::pearl::Hydration — crates/nnue-dr64-probe/src/lib.rs:53 CONFIRMED
- use lance_graph_planner::pearl::Reading — crates/nnue-dr64-probe/src/lib.rs:53 CONFIRMED
- use lance_graph_planner::pearl::Reading cfg=test — crates/nnue-dr64-probe/src/tests.rs:222 CONFIRMED
- use lance_graph_planner::pearl::Reading cfg=test — crates/nnue-dr64-probe/src/tests.rs:384 CONFIRMED

## Calls

CALL_GRAPH=ARTIFACT_MISSING
- calls ARTIFACT_MISSING — no ruff_charon artifact for this crate UNKNOWN

## Architecture

- none

Generated from Cargo manifests — extracted relationships only.

```mermaid
flowchart LR
  n3["causal-edge"]
  n37["lance-graph-arm-discovery"]
  n45["lance-graph-contract"]
  n65["lance-graph-planner"]
  n84["nnue-dr64-probe"]
  n84 --> n3
  n84 --> n37
  n84 --> n45
  n84 --> n65
```
