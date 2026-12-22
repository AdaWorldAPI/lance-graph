# lance-graph-flow

crate: lance-graph-flow
path: crates/lance-graph-flow
workspace: excluded
digest: 77e5eff8fdacb92e
evidence legend: ../index.md#evidence-legend

Generated; the code is the truth. See ../index.md.

## Depends on

- dep causal-edge normal optional — crates/lance-graph-flow/Cargo.toml:25 CONFIRMED
- dep foundry-parity-lab dev — crates/lance-graph-flow/Cargo.toml:44 CONFIRMED
- dep lance-graph-codegraph dev — crates/lance-graph-flow/Cargo.toml:49 CONFIRMED
- dep lance-graph-contract normal — crates/lance-graph-flow/Cargo.toml:15 CONFIRMED
- dep lance-graph-dt64 normal — crates/lance-graph-flow/Cargo.toml:16 CONFIRMED
- dep lance-graph-planner normal optional — crates/lance-graph-flow/Cargo.toml:23 CONFIRMED
- dep lance-graph-supervisor normal optional — crates/lance-graph-flow/Cargo.toml:24 CONFIRMED
- dep lance-graph-thought-git normal — crates/lance-graph-flow/Cargo.toml:20 CONFIRMED
- dep lance-graph-xlog dev — crates/lance-graph-flow/Cargo.toml:50 CONFIRMED
- dep rig-core normal optional — crates/lance-graph-flow/Cargo.toml:29 CONFIRMED
- dep schemars normal optional — crates/lance-graph-flow/Cargo.toml:36 CONFIRMED
- dep serde normal optional — crates/lance-graph-flow/Cargo.toml:34 CONFIRMED
- dep serde_json normal optional — crates/lance-graph-flow/Cargo.toml:35 CONFIRMED
- dep tokio dev — crates/lance-graph-flow/Cargo.toml:39 CONFIRMED
- dep tokio normal optional — crates/lance-graph-flow/Cargo.toml:30 CONFIRMED

## Depended on by


## Public items

- type Rows [pub] cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:60 CONFIRMED
- trait Thinking [pub] cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:64 CONFIRMED
- enum CycleRefusal [pub] cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:85 CONFIRMED
- struct ThoughtCycle [pub] cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:113 CONFIRMED
- fn ThoughtCycle<'a>::new [pub] cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:135 CONFIRMED
- fn ThoughtCycle<'a>::thoughts [pub] cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:171 CONFIRMED
- fn ThoughtCycle<'a>::tables [pub] cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:177 CONFIRMED
- fn ThoughtCycle<'a>::mailbox [pub] cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:183 CONFIRMED
- fn ThoughtCycle<'a>::at [pub] cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:189 CONFIRMED
- fn ThoughtCycle<'a>::stage [pub] cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:200 CONFIRMED
- fn ThoughtCycle<'a>::next_row [pub] cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:216 CONFIRMED
- fn ThoughtCycle<'a>::on_applied [pub] cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:227 CONFIRMED
- fn ThoughtCycle<'a>::onto [pub] cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:331 CONFIRMED
- enum StepError [pub] cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:429 CONFIRMED
- struct Board [pub] cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:444 CONFIRMED
- fn Board<'a,S,F,T>::new [pub] cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:468 CONFIRMED
- fn Board<'a,S,F,T>::with [pub] cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:491 CONFIRMED
- fn Board<'a,S,F,T>::mind [pub] cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:499 CONFIRMED
- fn Board<'a,S,F,T>::thinking_mut [pub] cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:504 CONFIRMED
- fn Board<'a,S,F,T>::fleet [pub] cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:509 CONFIRMED
- fn Board<'a,S,F,T>::head [pub] cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:515 CONFIRMED
- fn Board<'a,S,F,T>::staged [pub] cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:521 CONFIRMED
- fn Board<'a,S,F,T>::next_position [pub] cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:528 CONFIRMED
- fn Board<'a,S,F,T>::step [pub] cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:545 CONFIRMED
- fn Board<'a,S,F,T>::onto [pub] cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:640 CONFIRMED
- mod teacher [pub] cfg=feature="rig" — crates/lance-graph-flow/src/lib.rs:34 CONFIRMED
- mod overlay [pub] — crates/lance-graph-flow/src/lib.rs:36 CONFIRMED
- mod cycle [pub] cfg=feature="cycle" — crates/lance-graph-flow/src/lib.rs:39 CONFIRMED
- fn question [pub] — crates/lance-graph-flow/src/lib.rs:44 CONFIRMED
- struct Candidate [pub] — crates/lance-graph-flow/src/lib.rs:65 CONFIRMED
- enum ParseRefusal [pub] — crates/lance-graph-flow/src/lib.rs:75 CONFIRMED
- fn parse_candidate [pub] — crates/lance-graph-flow/src/lib.rs:152 CONFIRMED
- struct MethodCandidate [pub] — crates/lance-graph-flow/src/lib.rs:195 CONFIRMED
- fn method_question [pub] — crates/lance-graph-flow/src/lib.rs:203 CONFIRMED
- fn parse_method_candidate [pub] — crates/lance-graph-flow/src/lib.rs:217 CONFIRMED
- const MAX_PLANS [pub] — crates/lance-graph-flow/src/lib.rs:226 CONFIRMED
- enum Microcode [pub] — crates/lance-graph-flow/src/lib.rs:232 CONFIRMED
- enum MicrocodeRefusal [pub] — crates/lance-graph-flow/src/lib.rs:239 CONFIRMED
- fn validate_microcode [pub] — crates/lance-graph-flow/src/lib.rs:257 CONFIRMED
- struct ColdArtifact [pub] — crates/lance-graph-flow/src/lib.rs:283 CONFIRMED
- struct TeacherTurn [pub] — crates/lance-graph-flow/src/lib.rs:290 CONFIRMED
- enum FlowRefusal [pub] — crates/lance-graph-flow/src/lib.rs:309 CONFIRMED
- fn resolve [pub] — crates/lance-graph-flow/src/lib.rs:328 CONFIRMED
- fn run [pub] — crates/lance-graph-flow/src/lib.rs:334 CONFIRMED
- struct Judged [pub] — crates/lance-graph-flow/src/lib.rs:365 CONFIRMED
- fn judge [pub] — crates/lance-graph-flow/src/lib.rs:373 CONFIRMED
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

### causal-edge
- use causal_edge::CausalEdge64 cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:37 CONFIRMED
### lance-graph-contract
- use lance_graph_contract::alpha::AlphaAddr cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:38 CONFIRMED
- use lance_graph_contract::alpha::AlphaAllocation cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:38 CONFIRMED
- use lance_graph_contract::canonical_node::NodeRow cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:39 CONFIRMED
- use lance_graph_contract::collapse_gate::MailboxId cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:40 CONFIRMED
- use lance_graph_contract::kanban::ExecTarget cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:41 CONFIRMED
- use lance_graph_contract::kanban::KanbanColumn cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:41 CONFIRMED
- use lance_graph_contract::kanban::KanbanMove cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:41 CONFIRMED
- use lance_graph_contract::revision::CounterfactualVerdict cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:42 CONFIRMED
- use lance_graph_contract::revision::EvidentialEffect cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:42 CONFIRMED
- use lance_graph_contract::revision::RevisionVerdict cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:42 CONFIRMED
- use lance_graph_contract::scheduler::DatasetVersion cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:43 CONFIRMED
- use lance_graph_contract::kanban::KanbanColumn — crates/lance-graph-flow/src/lib.rs:25 CONFIRMED
- use lance_graph_contract::revision::CounterfactualVerdict — crates/lance-graph-flow/src/lib.rs:26 CONFIRMED
- use lance_graph_contract::revision::EvidentialEffect — crates/lance-graph-flow/src/lib.rs:26 CONFIRMED
- use lance_graph_contract::revision::RevisionVerdict — crates/lance-graph-flow/src/lib.rs:26 CONFIRMED
- use lance_graph_contract::thought_lane::ThoughtLane — crates/lance-graph-flow/src/overlay.rs:25 CONFIRMED
### lance-graph-dt64
- use lance_graph_dt64::rubicon::ROUTE_ON_REVISION cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:44 CONFIRMED
- use lance_graph_dt64::rubicon::RUBICON_CLASS cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:44 CONFIRMED
- use lance_graph_dt64::BindStore cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:45 CONFIRMED
- use lance_graph_dt64::MethodRef cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:45 CONFIRMED
- use lance_graph_dt64::rubicon::ADVANCE_ON_REVISION — crates/lance-graph-flow/src/lib.rs:28 CONFIRMED
- use lance_graph_dt64::rubicon::COUNTERFACTUAL — crates/lance-graph-flow/src/lib.rs:28 CONFIRMED
- use lance_graph_dt64::rubicon::EFFECT — crates/lance-graph-flow/src/lib.rs:28 CONFIRMED
- use lance_graph_dt64::rubicon::NEXT_PHASE — crates/lance-graph-flow/src/lib.rs:28 CONFIRMED
- use lance_graph_dt64::rubicon::PHASE — crates/lance-graph-flow/src/lib.rs:28 CONFIRMED
- use lance_graph_dt64::rubicon::ROUTE_ON_REVISION — crates/lance-graph-flow/src/lib.rs:28 CONFIRMED
- use lance_graph_dt64::rubicon::RUBICON_CLASS — crates/lance-graph-flow/src/lib.rs:29 CONFIRMED
- use lance_graph_dt64::rubicon::RUBICON_LENS — crates/lance-graph-flow/src/lib.rs:29 CONFIRMED
- use lance_graph_dt64::AlgebraRef — crates/lance-graph-flow/src/lib.rs:31 CONFIRMED
- use lance_graph_dt64::Arg — crates/lance-graph-flow/src/lib.rs:31 CONFIRMED
- use lance_graph_dt64::BindStore — crates/lance-graph-flow/src/lib.rs:31 CONFIRMED
- use lance_graph_dt64::MethodId — crates/lance-graph-flow/src/lib.rs:31 CONFIRMED
- use lance_graph_dt64::MethodRef — crates/lance-graph-flow/src/lib.rs:31 CONFIRMED
- use lance_graph_dt64::Refusal — crates/lance-graph-flow/src/lib.rs:31 CONFIRMED
- use lance_graph_dt64::MethodRef — crates/lance-graph-flow/src/overlay.rs:26 CONFIRMED
### lance-graph-planner
- use lance_graph_planner::batch_writer::BatchWriter cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:46 CONFIRMED
- use lance_graph_planner::persist_sink::CommitOutcome cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:47 CONFIRMED
- use lance_graph_planner::persist_sink::CycleFrame cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:47 CONFIRMED
- use lance_graph_planner::persist_sink::CycleId cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:47 CONFIRMED
- use lance_graph_planner::persist_sink::SweepSlot cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:47 CONFIRMED
- use lance_graph_planner::persist_sink::WalSink cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:47 CONFIRMED
### lance-graph-supervisor
- use lance_graph_supervisor::cycle_driver::CycleError cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:49 CONFIRMED
- use lance_graph_supervisor::cycle_driver::MailboxFleet cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:49 CONFIRMED
- use lance_graph_supervisor::cycle_driver::SealRecovery cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:49 CONFIRMED
- use lance_graph_supervisor::cycle_driver::apply_sealed_transitions cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:49 CONFIRMED
- use lance_graph_supervisor::cycle_driver::collect_casts cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:49 CONFIRMED
- use lance_graph_supervisor::cycle_driver::seal_cycle cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:49 CONFIRMED
### lance-graph-thought-git
- use lance_graph_thought_git::resolve::Decision cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:51 CONFIRMED
- use lance_graph_thought_git::resolve::certification_rank cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:51 CONFIRMED
- use lance_graph_thought_git::resolve::decide cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:51 CONFIRMED
- use lance_graph_thought_git::resolve::expectation_key cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:51 CONFIRMED
- use lance_graph_thought_git::slots::Eviction cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:52 CONFIRMED
- use lance_graph_thought_git::slots::LIVE_SLOTS cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:52 CONFIRMED
- use lance_graph_thought_git::slots::Slot cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:52 CONFIRMED
- use lance_graph_thought_git::slots::Stale cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:52 CONFIRMED
- use lance_graph_thought_git::spaces::reads::Checkout cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:53 CONFIRMED
- use lance_graph_thought_git::spaces::reads::Head cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:53 CONFIRMED
- use lance_graph_thought_git::spaces::Placement cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:54 CONFIRMED
- use lance_graph_thought_git::spaces::Refusal cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:54 CONFIRMED
- use lance_graph_thought_git::spaces::TableId cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:54 CONFIRMED
- use lance_graph_thought_git::spaces::ThoughtTables cfg=feature="cycle" — crates/lance-graph-flow/src/cycle.rs:54 CONFIRMED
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
  n3["causal-edge"]
  n46["lance-graph-contract"]
  n49["lance-graph-dt64"]
  n52["lance-graph-flow"]
  n66["lance-graph-planner"]
  n76["lance-graph-supervisor"]
  n78["lance-graph-thought-git"]
  n52 --> n3
  n52 --> n46
  n52 --> n49
  n52 --> n66
  n52 --> n76
  n52 --> n78
```
