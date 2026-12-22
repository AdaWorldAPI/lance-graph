# nnue-dr64-probe

crate: nnue-dr64-probe
path: crates/nnue-dr64-probe
workspace: excluded
digest: cf6d6b391f5d1d1a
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

- const SIDE [pub] — crates/nnue-dr64-probe/src/lib.rs:63 CONFIRMED
- const CELLS [pub] — crates/nnue-dr64-probe/src/lib.rs:65 CONFIRMED
- const RING1 [pub] — crates/nnue-dr64-probe/src/lib.rs:67 CONFIRMED
- const RING [pub] — crates/nnue-dr64-probe/src/lib.rs:70 CONFIRMED
- const SLOTS [pub] — crates/nnue-dr64-probe/src/lib.rs:75 CONFIRMED
- const NEIGHBOUR [pub] — crates/nnue-dr64-probe/src/lib.rs:102 CONFIRMED
- const MIN_CERTIFICATION [pub] — crates/nnue-dr64-probe/src/lib.rs:107 CONFIRMED
- fn opposite [pub] — crates/nnue-dr64-probe/src/lib.rs:112 CONFIRMED
- fn neighbor [pub] — crates/nnue-dr64-probe/src/lib.rs:121 CONFIRMED
- fn lane_of [pub] — crates/nnue-dr64-probe/src/lib.rs:134 CONFIRMED
- struct Link [pub] — crates/nnue-dr64-probe/src/lib.rs:148 CONFIRMED
- fn Link::edge [pub] — crates/nnue-dr64-probe/src/lib.rs:161 CONFIRMED
- struct Evidence [pub] — crates/nnue-dr64-probe/src/lib.rs:173 CONFIRMED
- fn Evidence::of [pub] — crates/nnue-dr64-probe/src/lib.rs:184 CONFIRMED
- fn Evidence::truth [pub] — crates/nnue-dr64-probe/src/lib.rs:198 CONFIRMED
- fn Evidence::apply [pub] — crates/nnue-dr64-probe/src/lib.rs:212 CONFIRMED
- fn edge_from_counts [pub] — crates/nnue-dr64-probe/src/lib.rs:222 CONFIRMED
- fn admitted [pub] — crates/nnue-dr64-probe/src/lib.rs:246 CONFIRMED
- fn weight [pub] — crates/nnue-dr64-probe/src/lib.rs:253 CONFIRMED
- struct Acc [pub] — crates/nnue-dr64-probe/src/lib.rs:262 CONFIRMED
- struct Field [pub] — crates/nnue-dr64-probe/src/lib.rs:271 CONFIRMED
- enum VerdictRefusal [pub] — crates/nnue-dr64-probe/src/lib.rs:280 CONFIRMED
- fn Field::new [pub] — crates/nnue-dr64-probe/src/lib.rs:296 CONFIRMED
- fn Field::edge [pub] — crates/nnue-dr64-probe/src/lib.rs:319 CONFIRMED
- fn Field::sealed [pub] — crates/nnue-dr64-probe/src/lib.rs:326 CONFIRMED
- fn Field::hydrate_ring2 [pub] — crates/nnue-dr64-probe/src/lib.rs:346 CONFIRMED
- fn Field::lane [pub] — crates/nnue-dr64-probe/src/lib.rs:371 CONFIRMED
- fn Field::acc [pub] — crates/nnue-dr64-probe/src/lib.rs:376 CONFIRMED
- fn Field::evidence [pub] — crates/nnue-dr64-probe/src/lib.rs:395 CONFIRMED
- fn Field::observe [pub] — crates/nnue-dr64-probe/src/lib.rs:407 CONFIRMED
- fn Field::set [pub] — crates/nnue-dr64-probe/src/lib.rs:428 CONFIRMED
- fn Field::refresh [pub] — crates/nnue-dr64-probe/src/lib.rs:445 CONFIRMED
- fn Field::predict [pub] — crates/nnue-dr64-probe/src/lib.rs:461 CONFIRMED
- fn Field::graph_term [pub] — crates/nnue-dr64-probe/src/lib.rs:471 CONFIRMED
- fn shared_moore [pub] — crates/nnue-dr64-probe/src/lib.rs:484 CONFIRMED
- mod tflite [pub] — crates/nnue-dr64-probe/src/lib.rs:491 CONFIRMED
- struct Verdicts [pub] — crates/nnue-dr64-probe/src/tflite.rs:24 CONFIRMED
- fn Verdicts::observe [pub] — crates/nnue-dr64-probe/src/tflite.rs:33 CONFIRMED
- fn Verdicts::truth [pub] — crates/nnue-dr64-probe/src/tflite.rs:39 CONFIRMED
- fn Verdicts::apply [pub] — crates/nnue-dr64-probe/src/tflite.rs:50 CONFIRMED

## Imports from in-scope crates

### causal-edge
- use causal_edge::CausalEdge64 — crates/nnue-dr64-probe/src/lib.rs:53 CONFIRMED
- use causal_edge::PlasticityState — crates/nnue-dr64-probe/src/lib.rs:53 CONFIRMED
- use causal_edge::CausalEdge64 — crates/nnue-dr64-probe/src/tflite.rs:19 CONFIRMED
### lance-graph-arm-discovery
- use lance_graph_arm_discovery::CandidateRule — crates/nnue-dr64-probe/src/lib.rs:54 CONFIRMED
- use lance_graph_arm_discovery::NARS_PERSONALITY_K — crates/nnue-dr64-probe/src/lib.rs:54 CONFIRMED
- use lance_graph_arm_discovery::arm_to_truth_u8 — crates/nnue-dr64-probe/src/lib.rs:54 CONFIRMED
- use lance_graph_arm_discovery::CandidateRule cfg=test — crates/nnue-dr64-probe/src/tests.rs:605 CONFIRMED
- use lance_graph_arm_discovery::NARS_PERSONALITY_K cfg=test — crates/nnue-dr64-probe/src/tests.rs:605 CONFIRMED
- use lance_graph_arm_discovery::arm_to_truth_u8 cfg=test — crates/nnue-dr64-probe/src/tests.rs:605 CONFIRMED
- use lance_graph_arm_discovery::NARS_PERSONALITY_K — crates/nnue-dr64-probe/src/tflite.rs:20 CONFIRMED
### lance-graph-contract
- use lance_graph_contract::epistemic_state5::Epi5ReadError — crates/nnue-dr64-probe/src/lib.rs:55 CONFIRMED
- use lance_graph_contract::thought_lane::ThoughtLane — crates/nnue-dr64-probe/src/lib.rs:56 CONFIRMED
- use lance_graph_contract::band_reading::EdgeProvenance cfg=test — crates/nnue-dr64-probe/src/tests.rs:231 CONFIRMED
- use lance_graph_contract::class_view::ClassId cfg=test — crates/nnue-dr64-probe/src/tests.rs:232 CONFIRMED
- use lance_graph_contract::epistemic_state5::Epi5Declarations cfg=test — crates/nnue-dr64-probe/src/tests.rs:233 CONFIRMED
- use lance_graph_contract::epistemic_state5::Epi5Gen cfg=test — crates/nnue-dr64-probe/src/tests.rs:233 CONFIRMED
- use lance_graph_contract::epistemic_state5::Epi5Reading cfg=test — crates/nnue-dr64-probe/src/tests.rs:233 CONFIRMED
- use lance_graph_contract::rail_geometry::RailAxis cfg=test — crates/nnue-dr64-probe/src/tests.rs:234 CONFIRMED
- use lance_graph_contract::band_reading::EdgeProvenance cfg=test — crates/nnue-dr64-probe/src/tests.rs:411 CONFIRMED
- use lance_graph_contract::class_view::ClassId cfg=test — crates/nnue-dr64-probe/src/tests.rs:412 CONFIRMED
- use lance_graph_contract::epistemic_state5::Epi5Declarations cfg=test — crates/nnue-dr64-probe/src/tests.rs:413 CONFIRMED
- use lance_graph_contract::epistemic_state5::Epi5Gen cfg=test — crates/nnue-dr64-probe/src/tests.rs:413 CONFIRMED
- use lance_graph_contract::epistemic_state5::Epi5Reading cfg=test — crates/nnue-dr64-probe/src/tests.rs:413 CONFIRMED
- use lance_graph_contract::rail_geometry::RailAxis cfg=test — crates/nnue-dr64-probe/src/tests.rs:414 CONFIRMED
- use lance_graph_contract::band_reading::EdgeProvenance cfg=test — crates/nnue-dr64-probe/src/tests.rs:606 CONFIRMED
- use lance_graph_contract::epistemic_state5::Epi5Declarations cfg=test — crates/nnue-dr64-probe/src/tests.rs:607 CONFIRMED
- use lance_graph_contract::epistemic_state5::Epi5Gen cfg=test — crates/nnue-dr64-probe/src/tests.rs:607 CONFIRMED
- use lance_graph_contract::epistemic_state5::Epi5Reading cfg=test — crates/nnue-dr64-probe/src/tests.rs:607 CONFIRMED
- use lance_graph_contract::rail_geometry::RailAxis cfg=test — crates/nnue-dr64-probe/src/tests.rs:608 CONFIRMED
### lance-graph-planner
- use lance_graph_planner::chain_replay::ChainStep — crates/nnue-dr64-probe/src/lib.rs:57 CONFIRMED
- use lance_graph_planner::pearl — crates/nnue-dr64-probe/src/lib.rs:58 CONFIRMED
- use lance_graph_planner::pearl::Hydration — crates/nnue-dr64-probe/src/lib.rs:58 CONFIRMED
- use lance_graph_planner::pearl::Reading — crates/nnue-dr64-probe/src/lib.rs:58 CONFIRMED
- use lance_graph_planner::pearl::Reading cfg=test — crates/nnue-dr64-probe/src/tests.rs:235 CONFIRMED
- use lance_graph_planner::pearl::Reading cfg=test — crates/nnue-dr64-probe/src/tests.rs:415 CONFIRMED
- use lance_graph_planner::pearl::Reading cfg=test — crates/nnue-dr64-probe/src/tests.rs:609 CONFIRMED

## Calls

CALL_GRAPH=ARTIFACT_MISSING
- calls ARTIFACT_MISSING — no ruff_charon artifact for this crate UNKNOWN

## Architecture

- none

Generated from Cargo manifests — extracted relationships only.

```mermaid
flowchart LR
  n3["causal-edge"]
  n38["lance-graph-arm-discovery"]
  n46["lance-graph-contract"]
  n66["lance-graph-planner"]
  n86["nnue-dr64-probe"]
  n86 --> n3
  n86 --> n38
  n86 --> n46
  n86 --> n66
```
