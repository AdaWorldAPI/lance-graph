# pm-tile-fold-probe

crate: pm-tile-fold-probe
path: crates/pm-tile-fold-probe
workspace: excluded
digest: 2aaa199d986f515e
evidence legend: ../index.md#evidence-legend

Generated; the code is the truth. See ../index.md.

## Depends on

- dep lance-graph-contract normal — crates/pm-tile-fold-probe/Cargo.toml:21 CONFIRMED
- dep lance-graph-dt64 normal — crates/pm-tile-fold-probe/Cargo.toml:20 CONFIRMED
- dep ndarray normal — crates/pm-tile-fold-probe/Cargo.toml:23 CONFIRMED

## Depended on by


## Public items

- const CLASS [pub] — crates/pm-tile-fold-probe/src/fixture.rs:12 CONFIRMED
- const POSITION [pub] — crates/pm-tile-fold-probe/src/fixture.rs:13 CONFIRMED
- const READER [pub] — crates/pm-tile-fold-probe/src/fixture.rs:14 CONFIRMED
- const ROWS [pub] — crates/pm-tile-fold-probe/src/fixture.rs:15 CONFIRMED
- const FIELD [pub] — crates/pm-tile-fold-probe/src/fixture.rs:19 CONFIRMED
- struct View [pub] — crates/pm-tile-fold-probe/src/fixture.rs:21 CONFIRMED
- fn View::new [pub] — crates/pm-tile-fold-probe/src/fixture.rs:27 CONFIRMED
- struct Tile [pub] — crates/pm-tile-fold-probe/src/fixture.rs:59 CONFIRMED
- fn Tile::from_codes [pub] — crates/pm-tile-fold-probe/src/fixture.rs:72 CONFIRMED
- fn Tile::relay [pub] — crates/pm-tile-fold-probe/src/fixture.rs:95 CONFIRMED
- fn Tile::blocks [pub] — crates/pm-tile-fold-probe/src/fixture.rs:107 CONFIRMED
- fn store [pub] — crates/pm-tile-fold-probe/src/fixture.rs:144 CONFIRMED
- fn value_of [pub] — crates/pm-tile-fold-probe/src/fixture.rs:169 CONFIRMED
- mod fixture [pub] — crates/pm-tile-fold-probe/src/lib.rs:27 CONFIRMED
- struct Stats [pub] — crates/pm-tile-fold-probe/src/lib.rs:31 CONFIRMED
- fn Stats::checked_add [pub] — crates/pm-tile-fold-probe/src/lib.rs:40 CONFIRMED
- fn Stats::variance_parts [pub] — crates/pm-tile-fold-probe/src/lib.rs:51 CONFIRMED
- enum FoldRefusal [pub] — crates/pm-tile-fold-probe/src/lib.rs:63 CONFIRMED
- fn fold_lane [pub] — crates/pm-tile-fold-probe/src/lib.rs:98 CONFIRMED
- struct TilePart [pub] — crates/pm-tile-fold-probe/src/lib.rs:125 CONFIRMED
- fn TilePart::stats_unwitnessed [pub] — crates/pm-tile-fold-probe/src/lib.rs:133 CONFIRMED
- fn fold_tile [pub] — crates/pm-tile-fold-probe/src/lib.rs:140 CONFIRMED
- enum CombineRefusal [pub] — crates/pm-tile-fold-probe/src/lib.rs:168 CONFIRMED
- fn combine [pub] — crates/pm-tile-fold-probe/src/lib.rs:178 CONFIRMED
- fn bind_field [pub] — crates/pm-tile-fold-probe/src/lib.rs:194 CONFIRMED

## Imports from in-scope crates

### lance-graph-contract
- use lance_graph_contract::class_view::ClassId — crates/pm-tile-fold-probe/src/fixture.rs:4 CONFIRMED
- use lance_graph_contract::class_view::ClassView — crates/pm-tile-fold-probe/src/fixture.rs:4 CONFIRMED
- use lance_graph_contract::ontology::DisplayTemplate — crates/pm-tile-fold-probe/src/fixture.rs:5 CONFIRMED
- use lance_graph_contract::ontology::FieldRef — crates/pm-tile-fold-probe/src/fixture.rs:5 CONFIRMED
- use lance_graph_contract::class_view::WideFieldMask — crates/pm-tile-fold-probe/src/lib.rs:19 CONFIRMED
### lance-graph-dt64
- use lance_graph_dt64::dr::Frame — crates/pm-tile-fold-probe/src/fixture.rs:6 CONFIRMED
- use lance_graph_dt64::dr::FrameRevisions — crates/pm-tile-fold-probe/src/fixture.rs:6 CONFIRMED
- use lance_graph_dt64::dr::FrameStore — crates/pm-tile-fold-probe/src/fixture.rs:6 CONFIRMED
- use lance_graph_dt64::dr::Scope — crates/pm-tile-fold-probe/src/fixture.rs:6 CONFIRMED
- use lance_graph_dt64::BasisDigest — crates/pm-tile-fold-probe/src/fixture.rs:8 CONFIRMED
- use lance_graph_dt64::BindStore — crates/pm-tile-fold-probe/src/fixture.rs:8 CONFIRMED
- use lance_graph_dt64::ClassSchema — crates/pm-tile-fold-probe/src/fixture.rs:8 CONFIRMED
- use lance_graph_dt64::CoordSpace — crates/pm-tile-fold-probe/src/fixture.rs:8 CONFIRMED
- use lance_graph_dt64::Extent — crates/pm-tile-fold-probe/src/fixture.rs:8 CONFIRMED
- use lance_graph_dt64::LaneAddr — crates/pm-tile-fold-probe/src/fixture.rs:8 CONFIRMED
- use lance_graph_dt64::LaneSource — crates/pm-tile-fold-probe/src/fixture.rs:8 CONFIRMED
- use lance_graph_dt64::PresenceSource — crates/pm-tile-fold-probe/src/fixture.rs:8 CONFIRMED
- use lance_graph_dt64::RouteAt — crates/pm-tile-fold-probe/src/fixture.rs:9 CONFIRMED
- use lance_graph_dt64::SchemaRev — crates/pm-tile-fold-probe/src/fixture.rs:9 CONFIRMED
- use lance_graph_dt64::dr::Frame — crates/pm-tile-fold-probe/src/lib.rs:20 CONFIRMED
- use lance_graph_dt64::dr::FrameRefusal — crates/pm-tile-fold-probe/src/lib.rs:20 CONFIRMED
- use lance_graph_dt64::dr::FrameStore — crates/pm-tile-fold-probe/src/lib.rs:20 CONFIRMED
- use lance_graph_dt64::BindStore — crates/pm-tile-fold-probe/src/lib.rs:22 CONFIRMED
- use lance_graph_dt64::LaneBinding — crates/pm-tile-fold-probe/src/lib.rs:22 CONFIRMED
- use lance_graph_dt64::LaneRefusal — crates/pm-tile-fold-probe/src/lib.rs:22 CONFIRMED
- use lance_graph_dt64::LaneRequest — crates/pm-tile-fold-probe/src/lib.rs:22 CONFIRMED
- use lance_graph_dt64::LaneSource — crates/pm-tile-fold-probe/src/lib.rs:22 CONFIRMED
- use lance_graph_dt64::PresenceSource — crates/pm-tile-fold-probe/src/lib.rs:22 CONFIRMED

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
  n92["pm-tile-fold-probe"]
  n92 --> n46
  n92 --> n49
```
