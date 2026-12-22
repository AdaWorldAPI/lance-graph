# lance-graph-dt64-lance

crate: lance-graph-dt64-lance
path: crates/lance-graph-dt64-lance
workspace: excluded
digest: a60f60f5ce64c1cd
evidence legend: ../index.md#evidence-legend

Generated; the code is the truth. See ../index.md.

## Depends on

- dep lance-graph normal — crates/lance-graph-dt64-lance/Cargo.toml:33 CONFIRMED
- dep lance-graph-contract normal — crates/lance-graph-dt64-lance/Cargo.toml:28 CONFIRMED
- dep lance-graph-dt64 normal — crates/lance-graph-dt64-lance/Cargo.toml:27 CONFIRMED
- dep lance-graph-intake dev — crates/lance-graph-dt64-lance/Cargo.toml:47 CONFIRMED
- dep lance-graph-planner normal — crates/lance-graph-dt64-lance/Cargo.toml:29 CONFIRMED
- dep lance-graph-supervisor normal — crates/lance-graph-dt64-lance/Cargo.toml:30 CONFIRMED
- dep tempfile dev — crates/lance-graph-dt64-lance/Cargo.toml:45 CONFIRMED
- dep tokio dev — crates/lance-graph-dt64-lance/Cargo.toml:44 CONFIRMED

## Depended on by


## Public items

- const CAST_BYTES [pub] — crates/lance-graph-dt64-lance/src/lib.rs:72 CONFIRMED
- const RESERVED_ID [pub] — crates/lance-graph-dt64-lance/src/lib.rs:81 CONFIRMED
- const LANE_ROW [pub] — crates/lance-graph-dt64-lance/src/lib.rs:94 CONFIRMED
- const LANE_KIND_BYTE [pub] — crates/lance-graph-dt64-lance/src/lib.rs:107 CONFIRMED
- enum LaneValues [pub] — crates/lance-graph-dt64-lance/src/lib.rs:113 CONFIRMED
- enum OwnedLaneValues [pub] — crates/lance-graph-dt64-lance/src/lib.rs:157 CONFIRMED
- type LaneTile [pub] — crates/lance-graph-dt64-lance/src/lib.rs:166 CONFIRMED
- type LaneTiles [pub] — crates/lance-graph-dt64-lance/src/lib.rs:169 CONFIRMED
- enum AdvanceError [pub] — crates/lance-graph-dt64-lance/src/lib.rs:180 CONFIRMED
- enum Nightly [pub] — crates/lance-graph-dt64-lance/src/lib.rs:209 CONFIRMED
- enum Settled [pub] — crates/lance-graph-dt64-lance/src/lib.rs:225 CONFIRMED
- struct MapLog [pub] — crates/lance-graph-dt64-lance/src/lib.rs:279 CONFIRMED
- struct Undrained [pub] — crates/lance-graph-dt64-lance/src/lib.rs:294 CONFIRMED
- fn Undrained::pending [pub] — crates/lance-graph-dt64-lance/src/lib.rs:301 CONFIRMED
- fn Undrained::diverged [pub] — crates/lance-graph-dt64-lance/src/lib.rs:307 CONFIRMED
- fn Undrained::into_log [pub] — crates/lance-graph-dt64-lance/src/lib.rs:313 CONFIRMED
- fn MapLog::create [pub] — crates/lance-graph-dt64-lance/src/lib.rs:331 CONFIRMED
- fn MapLog::resume [pub] — crates/lance-graph-dt64-lance/src/lib.rs:356 CONFIRMED
- fn MapLog::table [pub] — crates/lance-graph-dt64-lance/src/lib.rs:369 CONFIRMED
- fn MapLog::into_table [pub] — crates/lance-graph-dt64-lance/src/lib.rs:384 CONFIRMED
- fn MapLog::pending [pub] — crates/lance-graph-dt64-lance/src/lib.rs:395 CONFIRMED
- fn MapLog::advance [pub] — crates/lance-graph-dt64-lance/src/lib.rs:402 CONFIRMED
- fn MapLog::advance_lanes [pub] — crates/lance-graph-dt64-lance/src/lib.rs:421 CONFIRMED
- fn MapLog::land_if_agreed [pub] — crates/lance-graph-dt64-lance/src/lib.rs:474 CONFIRMED
- fn MapLog::settle [pub] — crates/lance-graph-dt64-lance/src/lib.rs:546 CONFIRMED
- fn MapLog::settle_next [pub] — crates/lance-graph-dt64-lance/src/lib.rs:565 CONFIRMED
- trait SealedImages [pub] — crates/lance-graph-dt64-lance/src/lib.rs:694 CONFIRMED
- struct Restored [pub] — crates/lance-graph-dt64-lance/src/lib.rs:706 CONFIRMED
- enum RestoreError [pub] — crates/lance-graph-dt64-lance/src/lib.rs:720 CONFIRMED
- enum ReplayError [pub] — crates/lance-graph-dt64-lance/src/lib.rs:729 CONFIRMED
- fn restore [pub] — crates/lance-graph-dt64-lance/src/lib.rs:770 CONFIRMED

## Imports from in-scope crates

### lance-graph
- use lance_graph::graph::cycle_sink::LanceCycleWriter — crates/lance-graph-dt64-lance/src/lib.rs:61 CONFIRMED
### lance-graph-contract
- use lance_graph_contract::collapse_gate::MailboxId — crates/lance-graph-dt64-lance/src/lib.rs:62 CONFIRMED
### lance-graph-dt64
- use lance_graph_dt64::dr::AdvanceRefusal — crates/lance-graph-dt64-lance/src/lib.rs:64 CONFIRMED
- use lance_graph_dt64::dr::LocalMap — crates/lance-graph-dt64-lance/src/lib.rs:64 CONFIRMED
- use lance_graph_dt64::dr::MapRefusal — crates/lance-graph-dt64-lance/src/lib.rs:64 CONFIRMED
- use lance_graph_dt64::dr::MapTable — crates/lance-graph-dt64-lance/src/lib.rs:64 CONFIRMED
- use lance_graph_dt64::dr::RouteVersion — crates/lance-graph-dt64-lance/src/lib.rs:64 CONFIRMED
- use lance_graph_dt64::dr::TileId — crates/lance-graph-dt64-lance/src/lib.rs:64 CONFIRMED
- use lance_graph_dt64::dr::VersionClock — crates/lance-graph-dt64-lance/src/lib.rs:64 CONFIRMED
- use lance_graph_dt64::dr::Width — crates/lance-graph-dt64-lance/src/lib.rs:64 CONFIRMED
- use lance_graph_dt64::lane::LaneBinding — crates/lance-graph-dt64-lance/src/lib.rs:66 CONFIRMED
### lance-graph-planner
- use lance_graph_planner::persist_sink::CycleId — crates/lance-graph-dt64-lance/src/lib.rs:67 CONFIRMED
- use lance_graph_planner::persist_sink::SweepSlot — crates/lance-graph-dt64-lance/src/lib.rs:67 CONFIRMED
- use lance_graph_planner::persist_sink::WalSink — crates/lance-graph-dt64-lance/src/lib.rs:67 CONFIRMED
- use lance_graph_planner::persist_sink::WriteFailed — crates/lance-graph-dt64-lance/src/lib.rs:67 CONFIRMED
### lance-graph-supervisor
- use lance_graph_supervisor::cycle_driver::SealRecovery — crates/lance-graph-dt64-lance/src/lib.rs:68 CONFIRMED
- use lance_graph_supervisor::cycle_writer::CycleWriterHandle — crates/lance-graph-dt64-lance/src/lib.rs:69 CONFIRMED
- use lance_graph_supervisor::cycle_writer::SealError — crates/lance-graph-dt64-lance/src/lib.rs:69 CONFIRMED
- use lance_graph_supervisor::cycle_writer::SealTicket — crates/lance-graph-dt64-lance/src/lib.rs:69 CONFIRMED
- use lance_graph_supervisor::cycle_writer::SubmitError — crates/lance-graph-dt64-lance/src/lib.rs:69 CONFIRMED

## Calls

CALL_GRAPH=ARTIFACT_MISSING
- calls ARTIFACT_MISSING — no ruff_charon artifact for this crate UNKNOWN

## Architecture

- arch DR durable-map-table-via lance-graph-dt64-lance::MapLog [CONFIRMED] validation=OK — crates/lance-graph-dt64-lance/src/lib.rs:279 CONFIRMED

Generated from Cargo manifests — extracted relationships only.

```mermaid
flowchart LR
  n35["lance-graph"]
  n46["lance-graph-contract"]
  n49["lance-graph-dt64"]
  n50["lance-graph-dt64-lance"]
  n66["lance-graph-planner"]
  n76["lance-graph-supervisor"]
  n50 --> n35
  n50 --> n46
  n50 --> n49
  n50 --> n66
  n50 --> n76
```
