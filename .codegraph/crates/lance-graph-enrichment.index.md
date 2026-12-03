# lance-graph-enrichment

crate: lance-graph-enrichment
path: crates/lance-graph-enrichment
workspace: member
digest: baab498e61120b91
evidence legend: ../index.md#evidence-legend

Generated; the code is the truth. See ../index.md.

## Depends on

- dep lance-graph-contract normal — crates/lance-graph-enrichment/Cargo.toml:12 CONFIRMED
- dep lance-graph-dt64 normal — crates/lance-graph-enrichment/Cargo.toml:13 CONFIRMED
- dep lance-graph-intake normal — crates/lance-graph-enrichment/Cargo.toml:14 CONFIRMED
- dep lance-graph-quack normal — crates/lance-graph-enrichment/Cargo.toml:15 CONFIRMED
- dep lance-graph-vrl normal — crates/lance-graph-enrichment/Cargo.toml:16 CONFIRMED
- dep chrono normal — crates/lance-graph-enrichment/Cargo.toml:11 CONFIRMED
- dep enrichment normal — crates/lance-graph-enrichment/Cargo.toml:19 CONFIRMED
- dep vrl normal — crates/lance-graph-enrichment/Cargo.toml:20 CONFIRMED

## Depended on by


## Public items

- struct QuackTable [pub] — crates/lance-graph-enrichment/src/lib.rs:48 CONFIRMED
- fn QuackTable::new [pub] — crates/lance-graph-enrichment/src/lib.rs:70 CONFIRMED

## Imports from in-scope crates

### lance-graph-contract
- use lance_graph_contract::pg_row::LaneEncoding — crates/lance-graph-enrichment/src/lib.rs:26 CONFIRMED
### lance-graph-intake
- use lance_graph_intake::IntakeRefusal — crates/lance-graph-enrichment/src/lib.rs:27 CONFIRMED
- use lance_graph_intake::Table — crates/lance-graph-enrichment/src/lib.rs:27 CONFIRMED
### lance-graph-quack
- use lance_graph_quack::bind::BindError — crates/lance-graph-enrichment/src/lib.rs:28 CONFIRMED
- use lance_graph_quack::bind::Draft — crates/lance-graph-enrichment/src/lib.rs:28 CONFIRMED
- use lance_graph_quack::bind::table as draft — crates/lance-graph-enrichment/src/lib.rs:28 CONFIRMED
### lance-graph-vrl
- use lance_graph_vrl::Datum — crates/lance-graph-enrichment/src/lib.rs:29 CONFIRMED
- use lance_graph_vrl::MAX_READS — crates/lance-graph-enrichment/src/lib.rs:29 CONFIRMED
- use lance_graph_vrl::Recipe — crates/lance-graph-enrichment/src/lib.rs:29 CONFIRMED
- use lance_graph_vrl::Witness — crates/lance-graph-enrichment/src/lib.rs:29 CONFIRMED

## Calls

CALL_GRAPH=ARTIFACT_MISSING
- calls ARTIFACT_MISSING — no ruff_charon artifact for this crate UNKNOWN

## Architecture

- none

Generated from Cargo manifests — extracted relationships only.

```mermaid
flowchart LR
  n45["lance-graph-contract"]
  n48["lance-graph-dt64"]
  n50["lance-graph-enrichment"]
  n53["lance-graph-intake"]
  n67["lance-graph-quack"]
  n79["lance-graph-vrl"]
  n50 --> n45
  n50 --> n48
  n50 --> n53
  n50 --> n67
  n50 --> n79
```
