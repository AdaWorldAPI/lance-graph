# lance-graph-vector

crate: lance-graph-vector
path: crates/lance-graph-vector
workspace: member
digest: b214c692b3c1cc32
evidence legend: ../index.md#evidence-legend

Generated; the code is the truth. See ../index.md.

## Depends on

- dep lance-graph-contract normal — crates/lance-graph-vector/Cargo.toml:11 CONFIRMED
- dep lance-graph-dt64 dev — crates/lance-graph-vector/Cargo.toml:22 CONFIRMED
- dep lance-graph-intake normal — crates/lance-graph-vector/Cargo.toml:12 CONFIRMED
- dep lance-graph-quack dev — crates/lance-graph-vector/Cargo.toml:21 CONFIRMED
- dep lance-graph-vrl normal — crates/lance-graph-vector/Cargo.toml:13 CONFIRMED
- dep vrl normal — crates/lance-graph-vector/Cargo.toml:18 CONFIRMED

## Depended on by


## Public items

- const EVENT_ID [pub] — crates/lance-graph-vector/src/lib.rs:34 CONFIRMED
- const SEQ [pub] — crates/lance-graph-vector/src/lib.rs:41 CONFIRMED
- enum GlueRefusal [pub] — crates/lance-graph-vector/src/lib.rs:59 CONFIRMED
- fn output_profile [pub] — crates/lance-graph-vector/src/lib.rs:74 CONFIRMED
- fn vector_remap [pub] — crates/lance-graph-vector/src/lib.rs:147 CONFIRMED
- enum Refusal [pub] — crates/lance-graph-vector/src/lib.rs:155 CONFIRMED
- enum Ack [pub] — crates/lance-graph-vector/src/lib.rs:174 CONFIRMED
- enum Cell [pub] — crates/lance-graph-vector/src/lib.rs:183 CONFIRMED
- struct Event [pub] — crates/lance-graph-vector/src/lib.rs:205 CONFIRMED
- struct VectorRoute [pub] — crates/lance-graph-vector/src/lib.rs:212 CONFIRMED
- fn VectorRoute::new [pub] — crates/lance-graph-vector/src/lib.rs:225 CONFIRMED
- fn VectorRoute::table [pub] — crates/lance-graph-vector/src/lib.rs:243 CONFIRMED
- fn VectorRoute::table_mut [pub] — crates/lance-graph-vector/src/lib.rs:249 CONFIRMED
- fn VectorRoute::receive_events [pub] — crates/lance-graph-vector/src/lib.rs:254 CONFIRMED
- fn VectorRoute::receive_values [pub] — crates/lance-graph-vector/src/lib.rs:376 CONFIRMED

## Imports from in-scope crates

### lance-graph-contract
- use lance_graph_contract::pg_row::AbsentAs — crates/lance-graph-vector/src/lib.rs:29 CONFIRMED
- use lance_graph_contract::pg_row::LaneEncoding — crates/lance-graph-vector/src/lib.rs:29 CONFIRMED
- use lance_graph_contract::pg_row::PgType — crates/lance-graph-vector/src/lib.rs:29 CONFIRMED
### lance-graph-intake
- use lance_graph_intake::ColumnConfig — crates/lance-graph-vector/src/lib.rs:30 CONFIRMED
- use lance_graph_intake::Datum — crates/lance-graph-vector/src/lib.rs:30 CONFIRMED
- use lance_graph_intake::IntakeRefusal — crates/lance-graph-vector/src/lib.rs:30 CONFIRMED
- use lance_graph_intake::ShapeConfig — crates/lance-graph-vector/src/lib.rs:30 CONFIRMED
- use lance_graph_intake::SourceProfile — crates/lance-graph-vector/src/lib.rs:30 CONFIRMED
- use lance_graph_intake::Table — crates/lance-graph-vector/src/lib.rs:30 CONFIRMED
### lance-graph-vrl
- use lance_graph_vrl::Recipe — crates/lance-graph-vector/src/lib.rs:31 CONFIRMED

## Calls

CALL_GRAPH=ARTIFACT_MISSING
- calls ARTIFACT_MISSING — no ruff_charon artifact for this crate UNKNOWN

## Architecture

- none

Generated from Cargo manifests — extracted relationships only.

```mermaid
flowchart LR
  n45["lance-graph-contract"]
  n53["lance-graph-intake"]
  n78["lance-graph-vector"]
  n79["lance-graph-vrl"]
  n78 --> n45
  n78 --> n53
  n78 --> n79
```
