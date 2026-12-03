# lance-graph-dt64-lance

crate: lance-graph-dt64-lance
path: crates/lance-graph-dt64-lance
workspace: excluded
digest: 40179076bf723942
evidence legend: ../index.md#evidence-legend

Generated; the code is the truth. See ../index.md.

## Depends on

- dep lance-graph normal — crates/lance-graph-dt64-lance/Cargo.toml:33 CONFIRMED
- dep lance-graph-contract normal — crates/lance-graph-dt64-lance/Cargo.toml:28 CONFIRMED
- dep lance-graph-dt64 normal — crates/lance-graph-dt64-lance/Cargo.toml:27 CONFIRMED
- dep lance-graph-intake dev — crates/lance-graph-dt64-lance/Cargo.toml:39 CONFIRMED
- dep lance-graph-planner normal — crates/lance-graph-dt64-lance/Cargo.toml:29 CONFIRMED
- dep lance-graph-supervisor normal — crates/lance-graph-dt64-lance/Cargo.toml:30 CONFIRMED
- dep tempfile dev — crates/lance-graph-dt64-lance/Cargo.toml:37 CONFIRMED
- dep tokio dev — crates/lance-graph-dt64-lance/Cargo.toml:36 CONFIRMED

## Depended on by


## Public items

- const CAST_BYTES [pub] — crates/lance-graph-dt64-lance/src/lib.rs:69 CONFIRMED
- const RESERVED_ID [pub] — crates/lance-graph-dt64-lance/src/lib.rs:78 CONFIRMED
- const LANE_ROW [pub] — crates/lance-graph-dt64-lance/src/lib.rs:91 CONFIRMED
- type LaneTile [pub] — crates/lance-graph-dt64-lance/src/lib.rs:103 CONFIRMED
- type LaneTiles [pub] — crates/lance-graph-dt64-lance/src/lib.rs:106 CONFIRMED
- enum AdvanceError [pub] — crates/lance-graph-dt64-lance/src/lib.rs:117 CONFIRMED
- enum Settled [pub] — crates/lance-graph-dt64-lance/src/lib.rs:145 CONFIRMED
- struct MapLog [pub] — crates/lance-graph-dt64-lance/src/lib.rs:199 CONFIRMED
- struct Undrained [pub] — crates/lance-graph-dt64-lance/src/lib.rs:214 CONFIRMED
- fn Undrained::pending [pub] — crates/lance-graph-dt64-lance/src/lib.rs:221 CONFIRMED
- fn Undrained::diverged [pub] — crates/lance-graph-dt64-lance/src/lib.rs:227 CONFIRMED
- fn Undrained::into_log [pub] — crates/lance-graph-dt64-lance/src/lib.rs:233 CONFIRMED
- fn MapLog::create [pub] — crates/lance-graph-dt64-lance/src/lib.rs:251 CONFIRMED
- fn MapLog::resume [pub] — crates/lance-graph-dt64-lance/src/lib.rs:276 CONFIRMED
- fn MapLog::table [pub] — crates/lance-graph-dt64-lance/src/lib.rs:289 CONFIRMED
- fn MapLog::into_table [pub] — crates/lance-graph-dt64-lance/src/lib.rs:304 CONFIRMED
- fn MapLog::pending [pub] — crates/lance-graph-dt64-lance/src/lib.rs:315 CONFIRMED
- fn MapLog::advance [pub] — crates/lance-graph-dt64-lance/src/lib.rs:322 CONFIRMED
- fn MapLog::advance_lanes [pub] — crates/lance-graph-dt64-lance/src/lib.rs:341 CONFIRMED
- fn MapLog::settle [pub] — crates/lance-graph-dt64-lance/src/lib.rs:413 CONFIRMED
- fn MapLog::settle_next [pub] — crates/lance-graph-dt64-lance/src/lib.rs:432 CONFIRMED
- trait SealedImages [pub] — crates/lance-graph-dt64-lance/src/lib.rs:561 CONFIRMED
- struct Restored [pub] — crates/lance-graph-dt64-lance/src/lib.rs:573 CONFIRMED
- enum RestoreError [pub] — crates/lance-graph-dt64-lance/src/lib.rs:587 CONFIRMED
- enum ReplayError [pub] — crates/lance-graph-dt64-lance/src/lib.rs:596 CONFIRMED
- fn restore [pub] — crates/lance-graph-dt64-lance/src/lib.rs:630 CONFIRMED

## Imports from in-scope crates

### lance-graph
- use lance_graph::graph::cycle_sink::LanceCycleWriter — crates/lance-graph-dt64-lance/src/lib.rs:58 CONFIRMED
### lance-graph-contract
- use lance_graph_contract::collapse_gate::MailboxId — crates/lance-graph-dt64-lance/src/lib.rs:59 CONFIRMED
### lance-graph-dt64
- use lance_graph_dt64::dr::AdvanceRefusal — crates/lance-graph-dt64-lance/src/lib.rs:61 CONFIRMED
- use lance_graph_dt64::dr::LocalMap — crates/lance-graph-dt64-lance/src/lib.rs:61 CONFIRMED
- use lance_graph_dt64::dr::MapRefusal — crates/lance-graph-dt64-lance/src/lib.rs:61 CONFIRMED
- use lance_graph_dt64::dr::MapTable — crates/lance-graph-dt64-lance/src/lib.rs:61 CONFIRMED
- use lance_graph_dt64::dr::RouteVersion — crates/lance-graph-dt64-lance/src/lib.rs:61 CONFIRMED
- use lance_graph_dt64::dr::TileId — crates/lance-graph-dt64-lance/src/lib.rs:61 CONFIRMED
- use lance_graph_dt64::dr::VersionClock — crates/lance-graph-dt64-lance/src/lib.rs:61 CONFIRMED
- use lance_graph_dt64::dr::Width — crates/lance-graph-dt64-lance/src/lib.rs:61 CONFIRMED
- use lance_graph_dt64::lane::LaneBinding — crates/lance-graph-dt64-lance/src/lib.rs:63 CONFIRMED
### lance-graph-planner
- use lance_graph_planner::persist_sink::CycleId — crates/lance-graph-dt64-lance/src/lib.rs:64 CONFIRMED
- use lance_graph_planner::persist_sink::SweepSlot — crates/lance-graph-dt64-lance/src/lib.rs:64 CONFIRMED
- use lance_graph_planner::persist_sink::WalSink — crates/lance-graph-dt64-lance/src/lib.rs:64 CONFIRMED
- use lance_graph_planner::persist_sink::WriteFailed — crates/lance-graph-dt64-lance/src/lib.rs:64 CONFIRMED
### lance-graph-supervisor
- use lance_graph_supervisor::cycle_driver::SealRecovery — crates/lance-graph-dt64-lance/src/lib.rs:65 CONFIRMED
- use lance_graph_supervisor::cycle_writer::CycleWriterHandle — crates/lance-graph-dt64-lance/src/lib.rs:66 CONFIRMED
- use lance_graph_supervisor::cycle_writer::SealError — crates/lance-graph-dt64-lance/src/lib.rs:66 CONFIRMED
- use lance_graph_supervisor::cycle_writer::SealTicket — crates/lance-graph-dt64-lance/src/lib.rs:66 CONFIRMED
- use lance_graph_supervisor::cycle_writer::SubmitError — crates/lance-graph-dt64-lance/src/lib.rs:66 CONFIRMED

## Calls

CALL_GRAPH=ARTIFACT_MISSING
- calls ARTIFACT_MISSING — no ruff_charon artifact for this crate UNKNOWN

## Architecture

- arch DR durable-map-table-via lance-graph-dt64-lance::MapLog [CONFIRMED] validation=OK — crates/lance-graph-dt64-lance/src/lib.rs:199 CONFIRMED

Generated from Cargo manifests — extracted relationships only.

```mermaid
flowchart LR
  n34["lance-graph"]
  n45["lance-graph-contract"]
  n48["lance-graph-dt64"]
  n49["lance-graph-dt64-lance"]
  n65["lance-graph-planner"]
  n75["lance-graph-supervisor"]
  n49 --> n34
  n49 --> n45
  n49 --> n48
  n49 --> n65
  n49 --> n75
```
