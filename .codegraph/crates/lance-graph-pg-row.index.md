# lance-graph-pg-row

crate: lance-graph-pg-row
path: crates/lance-graph-pg-row
workspace: member
digest: 5d40c726abea82c7
evidence legend: ../index.md#evidence-legend

Generated; the code is the truth. See ../index.md.

## Depends on

- dep lance-graph-contract normal — crates/lance-graph-pg-row/Cargo.toml:10 CONFIRMED
- dep lance-graph-dt64 normal — crates/lance-graph-pg-row/Cargo.toml:11 CONFIRMED
- dep lance-graph-mask-risc normal — crates/lance-graph-pg-row/Cargo.toml:12 CONFIRMED
- dep lance-graph-quack normal — crates/lance-graph-pg-row/Cargo.toml:13 CONFIRMED
- dep pg-parity-harness dev — crates/lance-graph-pg-row/Cargo.toml:16 CONFIRMED

## Depended on by

- rdep lance-graph-intake normal — crates/lance-graph-intake/Cargo.toml:14 CONFIRMED
- rdep lance-graph-vrl dev — crates/lance-graph-vrl/Cargo.toml:34 CONFIRMED

## Public items

- mod sink [pub] — crates/lance-graph-pg-row/src/lib.rs:51 CONFIRMED
- trait LiveSource [pub] — crates/lance-graph-pg-row/src/lib.rs:85 CONFIRMED
- trait IntoLaneRef [pub] — crates/lance-graph-pg-row/src/lib.rs:90 CONFIRMED
- struct ColumnSpec [pub] — crates/lance-graph-pg-row/src/lib.rs:114 CONFIRMED
- struct PgRows [pub] — crates/lance-graph-pg-row/src/lib.rs:125 CONFIRMED
- enum PgRowRefusal [pub] — crates/lance-graph-pg-row/src/lib.rs:132 CONFIRMED
- struct Reader [pub] — crates/lance-graph-pg-row/src/lib.rs:170 CONFIRMED
- fn Reader<'s,'c>::open [pub] — crates/lance-graph-pg-row/src/lib.rs:180 CONFIRMED
- fn Reader<'s,'c>::open_selected [pub] — crates/lance-graph-pg-row/src/lib.rs:205 CONFIRMED
- fn Reader<'s,'c>::open_at [pub] — crates/lance-graph-pg-row/src/lib.rs:233 CONFIRMED
- fn Reader<'s,'c>::rows [pub] — crates/lance-graph-pg-row/src/lib.rs:304 CONFIRMED
- fn Reader<'s,'c>::types [pub] — crates/lance-graph-pg-row/src/lib.rs:309 CONFIRMED
- fn Reader<'s,'c>::rows_at [pub] — crates/lance-graph-pg-row/src/lib.rs:374 CONFIRMED
- fn Reader<'s,'c>::rows_in [pub] — crates/lance-graph-pg-row/src/lib.rs:389 CONFIRMED
- fn Reader<'s,'c>::keep_where [pub] — crates/lance-graph-pg-row/src/lib.rs:418 CONFIRMED
- fn Reader<'s,'c>::keep_where_valid [pub] — crates/lance-graph-pg-row/src/lib.rs:426 CONFIRMED
- fn Reader<'s,'c>::count_where_valid [pub] — crates/lance-graph-pg-row/src/lib.rs:436 CONFIRMED
- fn Reader<'s,'c>::keep_bound [pub] — crates/lance-graph-pg-row/src/lib.rs:457 CONFIRMED
- fn Reader<'s,'c>::validity_planes [pub] — crates/lance-graph-pg-row/src/lib.rs:492 CONFIRMED
- fn Reader<'s,'c>::count_where [pub] — crates/lance-graph-pg-row/src/lib.rs:511 CONFIRMED
- const BOUND_LIVE [pub] — crates/lance-graph-pg-row/src/lib.rs:632 CONFIRMED
- fn bound_validity [pub] — crates/lance-graph-pg-row/src/lib.rs:636 CONFIRMED
- struct BagSide [pub] — crates/lance-graph-pg-row/src/lib.rs:672 CONFIRMED
- fn read_bag [pub] — crates/lance-graph-pg-row/src/lib.rs:685 CONFIRMED
- trait CellSink [pub] — crates/lance-graph-pg-row/src/sink.rs:22 CONFIRMED
- fn Reader<'s,'c>::write_rows [pub] — crates/lance-graph-pg-row/src/sink.rs:97 CONFIRMED
- fn Reader<'s,'c>::write_rows_in [pub] — crates/lance-graph-pg-row/src/sink.rs:117 CONFIRMED
- fn write_bag [pub] — crates/lance-graph-pg-row/src/sink.rs:152 CONFIRMED
- struct CollectRows [pub] — crates/lance-graph-pg-row/src/sink.rs:189 CONFIRMED
- fn CollectRows::new [pub] — crates/lance-graph-pg-row/src/sink.rs:195 CONFIRMED
- struct CopyText [pub] — crates/lance-graph-pg-row/src/sink.rs:229 CONFIRMED
- fn CopyText::new [pub] — crates/lance-graph-pg-row/src/sink.rs:236 CONFIRMED

## Imports from in-scope crates

### lance-graph-contract
- use lance_graph_contract::pg_row::CellRefusal — crates/lance-graph-pg-row/src/lib.rs:64 CONFIRMED
- use lance_graph_contract::pg_row::CodeText — crates/lance-graph-pg-row/src/lib.rs:64 CONFIRMED
- use lance_graph_contract::pg_row::PgColumn — crates/lance-graph-pg-row/src/lib.rs:64 CONFIRMED
- use lance_graph_contract::pg_row::PgTypeRefusal — crates/lance-graph-pg-row/src/lib.rs:64 CONFIRMED
- use lance_graph_contract::pg_row::Written — crates/lance-graph-pg-row/src/lib.rs:64 CONFIRMED
- use lance_graph_contract::pg_row::write_cell — crates/lance-graph-pg-row/src/lib.rs:64 CONFIRMED
- use lance_graph_contract::pg_row::Written — crates/lance-graph-pg-row/src/sink.rs:16 CONFIRMED
- use lance_graph_contract::pg_row::write_cell — crates/lance-graph-pg-row/src/sink.rs:16 CONFIRMED
### lance-graph-dt64
- use lance_graph_dt64::dr::Frame — crates/lance-graph-pg-row/src/lib.rs:66 CONFIRMED
- use lance_graph_dt64::dr::FrameStore — crates/lance-graph-pg-row/src/lib.rs:66 CONFIRMED
- use lance_graph_dt64::BindStore — crates/lance-graph-pg-row/src/lib.rs:68 CONFIRMED
- use lance_graph_dt64::CoordSpace — crates/lance-graph-pg-row/src/lib.rs:68 CONFIRMED
- use lance_graph_dt64::LaneBinding — crates/lance-graph-pg-row/src/lib.rs:68 CONFIRMED
- use lance_graph_dt64::LaneRefusal — crates/lance-graph-pg-row/src/lib.rs:68 CONFIRMED
- use lance_graph_dt64::LaneSource — crates/lance-graph-pg-row/src/lib.rs:68 CONFIRMED
- use lance_graph_dt64::PresenceSource — crates/lance-graph-pg-row/src/lib.rs:68 CONFIRMED
### lance-graph-mask-risc
- use lance_graph_mask_risc::ExecError — crates/lance-graph-pg-row/src/lib.rs:71 CONFIRMED
- use lance_graph_mask_risc::Foreign — crates/lance-graph-pg-row/src/lib.rs:71 CONFIRMED
- use lance_graph_mask_risc::LaneRef — crates/lance-graph-pg-row/src/lib.rs:71 CONFIRMED
- use lance_graph_mask_risc::Out — crates/lance-graph-pg-row/src/lib.rs:71 CONFIRMED
- use lance_graph_mask_risc::Planes — crates/lance-graph-pg-row/src/lib.rs:71 CONFIRMED
- use lance_graph_mask_risc::Scratch — crates/lance-graph-pg-row/src/lib.rs:71 CONFIRMED
- use lance_graph_mask_risc::Value — crates/lance-graph-pg-row/src/lib.rs:71 CONFIRMED
- use lance_graph_mask_risc::execute_into — crates/lance-graph-pg-row/src/lib.rs:71 CONFIRMED
- use lance_graph_mask_risc::words_for — crates/lance-graph-pg-row/src/lib.rs:71 CONFIRMED
- use lance_graph_mask_risc::LaneRef — crates/lance-graph-pg-row/src/sink.rs:17 CONFIRMED
- use lance_graph_mask_risc::words_for — crates/lance-graph-pg-row/src/sink.rs:17 CONFIRMED
### lance-graph-quack
- use lance_graph_quack::Agg — crates/lance-graph-pg-row/src/lib.rs:73 CONFIRMED
- use lance_graph_quack::Cmp — crates/lance-graph-pg-row/src/lib.rs:73 CONFIRMED
- use lance_graph_quack::Col — crates/lance-graph-pg-row/src/lib.rs:73 CONFIRMED
- use lance_graph_quack::Filter — crates/lance-graph-pg-row/src/lib.rs:73 CONFIRMED
- use lance_graph_quack::LowerError — crates/lance-graph-pg-row/src/lib.rs:73 CONFIRMED
- use lance_graph_quack::Mask — crates/lance-graph-pg-row/src/lib.rs:73 CONFIRMED
- use lance_graph_quack::Query — crates/lance-graph-pg-row/src/lib.rs:73 CONFIRMED
- use lance_graph_quack::lower — crates/lance-graph-pg-row/src/lib.rs:73 CONFIRMED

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
  n53["lance-graph-intake"]
  n56["lance-graph-mask-risc"]
  n64["lance-graph-pg-row"]
  n67["lance-graph-quack"]
  n53 --> n64
  n64 --> n45
  n64 --> n48
  n64 --> n56
  n64 --> n67
```
