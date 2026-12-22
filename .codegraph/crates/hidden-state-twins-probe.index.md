# hidden-state-twins-probe

crate: hidden-state-twins-probe
path: crates/hidden-state-twins-probe
workspace: excluded
digest: afcd37059c76dd21
evidence legend: ../index.md#evidence-legend

Generated; the code is the truth. See ../index.md.

## Depends on

- dep lance-graph-contract normal — crates/hidden-state-twins-probe/Cargo.toml:19 CONFIRMED
- dep lance-graph-dt64 normal — crates/hidden-state-twins-probe/Cargo.toml:15 CONFIRMED
- dep lance-graph-mask-risc normal — crates/hidden-state-twins-probe/Cargo.toml:17 CONFIRMED
- dep lance-graph-quack normal — crates/hidden-state-twins-probe/Cargo.toml:21 CONFIRMED

## Depended on by

- rdep quack-boundary-lab dev — crates/quack-boundary-lab/Cargo.toml:18 CONFIRMED

## Public items

- const MAX_RULES [pub] — crates/hidden-state-twins-probe/src/lib.rs:47 CONFIRMED
- struct Rule [pub] — crates/hidden-state-twins-probe/src/lib.rs:51 CONFIRMED
- struct Family [pub] — crates/hidden-state-twins-probe/src/lib.rs:59 CONFIRMED
- enum TwinRefusal [pub] — crates/hidden-state-twins-probe/src/lib.rs:71 CONFIRMED
- fn Family::guard [pub] — crates/hidden-state-twins-probe/src/lib.rs:90 CONFIRMED
- fn Family::bind [pub] — crates/hidden-state-twins-probe/src/lib.rs:129 CONFIRMED
- struct Bound [pub] — crates/hidden-state-twins-probe/src/lib.rs:154 CONFIRMED
- struct Answers [pub] — crates/hidden-state-twins-probe/src/lib.rs:161 CONFIRMED
- fn Bound::decide [pub] — crates/hidden-state-twins-probe/src/lib.rs:174 CONFIRMED
- fn digest [pub] — crates/hidden-state-twins-probe/src/lib.rs:275 CONFIRMED

## Imports from in-scope crates

### lance-graph-contract
- use lance_graph_contract::class_view::ClassId — crates/hidden-state-twins-probe/src/lib.rs:35 CONFIRMED
- use lance_graph_contract::class_view::ClassView — crates/hidden-state-twins-probe/src/lib.rs:35 CONFIRMED
- use lance_graph_contract::class_view::WideFieldMask — crates/hidden-state-twins-probe/src/lib.rs:35 CONFIRMED
- use lance_graph_contract::ontology::DisplayTemplate — crates/hidden-state-twins-probe/src/lib.rs:36 CONFIRMED
- use lance_graph_contract::ontology::FieldRef — crates/hidden-state-twins-probe/src/lib.rs:36 CONFIRMED
- use lance_graph_contract::set_algebra::Logic — crates/hidden-state-twins-probe/src/lib.rs:37 CONFIRMED
- use lance_graph_contract::set_algebra::SetExpr — crates/hidden-state-twins-probe/src/lib.rs:37 CONFIRMED
- use lance_graph_contract::set_rules::Population as Multiplicity — crates/hidden-state-twins-probe/src/lib.rs:38 CONFIRMED
- use lance_graph_contract::set_rules::Truth — crates/hidden-state-twins-probe/src/lib.rs:38 CONFIRMED
### lance-graph-dt64
- use lance_graph_dt64::BindStore — crates/hidden-state-twins-probe/src/lib.rs:40 CONFIRMED
- use lance_graph_dt64::ClassSchema — crates/hidden-state-twins-probe/src/lib.rs:40 CONFIRMED
- use lance_graph_dt64::Extent — crates/hidden-state-twins-probe/src/lib.rs:40 CONFIRMED
- use lance_graph_dt64::Guard — crates/hidden-state-twins-probe/src/lib.rs:40 CONFIRMED
- use lance_graph_dt64::MethodBinding — crates/hidden-state-twins-probe/src/lib.rs:40 CONFIRMED
- use lance_graph_dt64::MethodId — crates/hidden-state-twins-probe/src/lib.rs:40 CONFIRMED
- use lance_graph_dt64::Refusal — crates/hidden-state-twins-probe/src/lib.rs:40 CONFIRMED
- use lance_graph_dt64::SchemaRev — crates/hidden-state-twins-probe/src/lib.rs:40 CONFIRMED
- use lance_graph_dt64::SigRev — crates/hidden-state-twins-probe/src/lib.rs:40 CONFIRMED
- use lance_graph_dt64::ValueDemand — crates/hidden-state-twins-probe/src/lib.rs:41 CONFIRMED
### lance-graph-mask-risc
- use lance_graph_mask_risc::Foreign — crates/hidden-state-twins-probe/src/lib.rs:43 CONFIRMED
- use lance_graph_mask_risc::LaneRef — crates/hidden-state-twins-probe/src/lib.rs:43 CONFIRMED
- use lance_graph_mask_risc::Out — crates/hidden-state-twins-probe/src/lib.rs:43 CONFIRMED
- use lance_graph_mask_risc::Planes — crates/hidden-state-twins-probe/src/lib.rs:43 CONFIRMED
- use lance_graph_mask_risc::Scratch — crates/hidden-state-twins-probe/src/lib.rs:43 CONFIRMED
- use lance_graph_mask_risc::execute_into — crates/hidden-state-twins-probe/src/lib.rs:43 CONFIRMED
- use lance_graph_mask_risc::words_for — crates/hidden-state-twins-probe/src/lib.rs:43 CONFIRMED
### lance-graph-quack
- use lance_graph_quack::Agg — crates/hidden-state-twins-probe/src/lib.rs:44 CONFIRMED
- use lance_graph_quack::Cmp — crates/hidden-state-twins-probe/src/lib.rs:44 CONFIRMED
- use lance_graph_quack::Col — crates/hidden-state-twins-probe/src/lib.rs:44 CONFIRMED
- use lance_graph_quack::Filter — crates/hidden-state-twins-probe/src/lib.rs:44 CONFIRMED
- use lance_graph_quack::LowerError — crates/hidden-state-twins-probe/src/lib.rs:44 CONFIRMED
- use lance_graph_quack::Query — crates/hidden-state-twins-probe/src/lib.rs:44 CONFIRMED
- use lance_graph_quack::lower — crates/hidden-state-twins-probe/src/lib.rs:44 CONFIRMED

## Calls

CALL_GRAPH=ARTIFACT_MISSING
- calls ARTIFACT_MISSING — no ruff_charon artifact for this crate UNKNOWN

## Architecture

- none

Generated from Cargo manifests — extracted relationships only.

```mermaid
flowchart LR
  n28["hidden-state-twins-probe"]
  n46["lance-graph-contract"]
  n49["lance-graph-dt64"]
  n57["lance-graph-mask-risc"]
  n68["lance-graph-quack"]
  n28 --> n46
  n28 --> n49
  n28 --> n57
  n28 --> n68
```
