# lance-graph-flow

crate: lance-graph-flow
path: crates/lance-graph-flow
workspace: excluded
digest: 64c6040319c4996e
evidence legend: ../index.md#evidence-legend

Generated; the code is the truth. See ../index.md.

## Depends on

- dep foundry-parity-lab dev — crates/lance-graph-flow/Cargo.toml:38 CONFIRMED
- dep lance-graph-codegraph dev — crates/lance-graph-flow/Cargo.toml:43 CONFIRMED
- dep lance-graph-contract normal — crates/lance-graph-flow/Cargo.toml:15 CONFIRMED
- dep lance-graph-dt64 normal — crates/lance-graph-flow/Cargo.toml:16 CONFIRMED
- dep lance-graph-thought-git normal — crates/lance-graph-flow/Cargo.toml:20 CONFIRMED
- dep lance-graph-xlog dev — crates/lance-graph-flow/Cargo.toml:44 CONFIRMED
- dep rig-core normal optional — crates/lance-graph-flow/Cargo.toml:24 CONFIRMED
- dep schemars normal optional — crates/lance-graph-flow/Cargo.toml:31 CONFIRMED
- dep serde normal optional — crates/lance-graph-flow/Cargo.toml:29 CONFIRMED
- dep serde_json normal optional — crates/lance-graph-flow/Cargo.toml:30 CONFIRMED
- dep tokio normal optional — crates/lance-graph-flow/Cargo.toml:25 CONFIRMED

## Depended on by


## Public items

- mod teacher [pub] cfg=feature="rig" — crates/lance-graph-flow/src/lib.rs:33 CONFIRMED
- mod overlay [pub] — crates/lance-graph-flow/src/lib.rs:35 CONFIRMED
- fn question [pub] — crates/lance-graph-flow/src/lib.rs:40 CONFIRMED
- struct Candidate [pub] — crates/lance-graph-flow/src/lib.rs:61 CONFIRMED
- enum ParseRefusal [pub] — crates/lance-graph-flow/src/lib.rs:71 CONFIRMED
- fn parse_candidate [pub] — crates/lance-graph-flow/src/lib.rs:148 CONFIRMED
- struct MethodCandidate [pub] — crates/lance-graph-flow/src/lib.rs:191 CONFIRMED
- fn method_question [pub] — crates/lance-graph-flow/src/lib.rs:199 CONFIRMED
- fn parse_method_candidate [pub] — crates/lance-graph-flow/src/lib.rs:213 CONFIRMED
- const MAX_PLANS [pub] — crates/lance-graph-flow/src/lib.rs:222 CONFIRMED
- enum Microcode [pub] — crates/lance-graph-flow/src/lib.rs:228 CONFIRMED
- enum MicrocodeRefusal [pub] — crates/lance-graph-flow/src/lib.rs:235 CONFIRMED
- fn validate_microcode [pub] — crates/lance-graph-flow/src/lib.rs:253 CONFIRMED
- struct ColdArtifact [pub] — crates/lance-graph-flow/src/lib.rs:279 CONFIRMED
- struct TeacherTurn [pub] — crates/lance-graph-flow/src/lib.rs:286 CONFIRMED
- enum FlowRefusal [pub] — crates/lance-graph-flow/src/lib.rs:305 CONFIRMED
- fn resolve [pub] — crates/lance-graph-flow/src/lib.rs:324 CONFIRMED
- fn run [pub] — crates/lance-graph-flow/src/lib.rs:330 CONFIRMED
- struct Judged [pub] — crates/lance-graph-flow/src/lib.rs:361 CONFIRMED
- fn judge [pub] — crates/lance-graph-flow/src/lib.rs:369 CONFIRMED
- struct Thought [pub] — crates/lance-graph-flow/src/overlay.rs:31 CONFIRMED
- struct Overlay [pub] — crates/lance-graph-flow/src/overlay.rs:38 CONFIRMED
- fn Overlay::new [pub] — crates/lance-graph-flow/src/overlay.rs:45 CONFIRMED
- fn Overlay::live [pub] — crates/lance-graph-flow/src/overlay.rs:53 CONFIRMED
- fn Overlay::place [pub] — crates/lance-graph-flow/src/overlay.rs:63 CONFIRMED
- fn Overlay::replay [pub] — crates/lance-graph-flow/src/overlay.rs:78 CONFIRMED
- fn Overlay::lineage [pub] — crates/lance-graph-flow/src/overlay.rs:91 CONFIRMED
- fn Overlay::discard [pub] — crates/lance-graph-flow/src/overlay.rs:99 CONFIRMED
- const PREAMBLE [pub] cfg=feature="rig" — crates/lance-graph-flow/src/teacher.rs:20 CONFIRMED
- const KEY_VARS [pub] cfg=feature="rig" — crates/lance-graph-flow/src/teacher.rs:24 CONFIRMED
- fn key_from [pub] cfg=feature="rig" — crates/lance-graph-flow/src/teacher.rs:28 CONFIRMED
- fn ask [pub] cfg=feature="rig" — crates/lance-graph-flow/src/teacher.rs:36 CONFIRMED
- struct WireMicrocode [pub] cfg=feature="rig" — crates/lance-graph-flow/src/teacher.rs:46 CONFIRMED
- struct WirePlan [pub] cfg=feature="rig" — crates/lance-graph-flow/src/teacher.rs:56 CONFIRMED
- const MICROCODE_PREAMBLE [pub] cfg=feature="rig" — crates/lance-graph-flow/src/teacher.rs:62 CONFIRMED
- fn turn_from [pub] cfg=feature="rig" — crates/lance-graph-flow/src/teacher.rs:69 CONFIRMED
- fn ask_microcode [pub] cfg=feature="rig" — crates/lance-graph-flow/src/teacher.rs:94 CONFIRMED

## Imports from in-scope crates

### lance-graph-contract
- use lance_graph_contract::kanban::KanbanColumn — crates/lance-graph-flow/src/lib.rs:24 CONFIRMED
- use lance_graph_contract::revision::CounterfactualVerdict — crates/lance-graph-flow/src/lib.rs:25 CONFIRMED
- use lance_graph_contract::revision::EvidentialEffect — crates/lance-graph-flow/src/lib.rs:25 CONFIRMED
- use lance_graph_contract::revision::RevisionVerdict — crates/lance-graph-flow/src/lib.rs:25 CONFIRMED
- use lance_graph_contract::thought_lane::ThoughtLane — crates/lance-graph-flow/src/overlay.rs:25 CONFIRMED
### lance-graph-dt64
- use lance_graph_dt64::rubicon::ADVANCE_ON_REVISION — crates/lance-graph-flow/src/lib.rs:27 CONFIRMED
- use lance_graph_dt64::rubicon::COUNTERFACTUAL — crates/lance-graph-flow/src/lib.rs:27 CONFIRMED
- use lance_graph_dt64::rubicon::EFFECT — crates/lance-graph-flow/src/lib.rs:27 CONFIRMED
- use lance_graph_dt64::rubicon::NEXT_PHASE — crates/lance-graph-flow/src/lib.rs:27 CONFIRMED
- use lance_graph_dt64::rubicon::PHASE — crates/lance-graph-flow/src/lib.rs:27 CONFIRMED
- use lance_graph_dt64::rubicon::ROUTE_ON_REVISION — crates/lance-graph-flow/src/lib.rs:27 CONFIRMED
- use lance_graph_dt64::rubicon::RUBICON_CLASS — crates/lance-graph-flow/src/lib.rs:28 CONFIRMED
- use lance_graph_dt64::rubicon::RUBICON_LENS — crates/lance-graph-flow/src/lib.rs:28 CONFIRMED
- use lance_graph_dt64::AlgebraRef — crates/lance-graph-flow/src/lib.rs:30 CONFIRMED
- use lance_graph_dt64::Arg — crates/lance-graph-flow/src/lib.rs:30 CONFIRMED
- use lance_graph_dt64::BindStore — crates/lance-graph-flow/src/lib.rs:30 CONFIRMED
- use lance_graph_dt64::MethodId — crates/lance-graph-flow/src/lib.rs:30 CONFIRMED
- use lance_graph_dt64::MethodRef — crates/lance-graph-flow/src/lib.rs:30 CONFIRMED
- use lance_graph_dt64::Refusal — crates/lance-graph-flow/src/lib.rs:30 CONFIRMED
- use lance_graph_dt64::MethodRef — crates/lance-graph-flow/src/overlay.rs:26 CONFIRMED
### lance-graph-thought-git
- use lance_graph_thought_git::slots::Eviction — crates/lance-graph-flow/src/overlay.rs:27 CONFIRMED
- use lance_graph_thought_git::slots::Pressure — crates/lance-graph-flow/src/overlay.rs:27 CONFIRMED
- use lance_graph_thought_git::slots::Slot — crates/lance-graph-flow/src/overlay.rs:27 CONFIRMED
- use lance_graph_thought_git::slots::SlotPool — crates/lance-graph-flow/src/overlay.rs:27 CONFIRMED
- use lance_graph_thought_git::slots::Stale — crates/lance-graph-flow/src/overlay.rs:27 CONFIRMED

## Calls

CALL_GRAPH=ARTIFACT_MISSING
- calls ARTIFACT_MISSING — no ruff_charon artifact for this crate UNKNOWN

## Architecture

- none

Generated from Cargo manifests — extracted relationships only.

```mermaid
flowchart LR
  n46["lance-graph-contract"]
  n49["lance-graph-dt64"]
  n52["lance-graph-flow"]
  n78["lance-graph-thought-git"]
  n52 --> n46
  n52 --> n49
  n52 --> n78
```
