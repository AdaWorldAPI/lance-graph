# lance-graph-xlog

crate: lance-graph-xlog
path: crates/lance-graph-xlog
workspace: member
digest: 581feea830650ea7
evidence legend: ../index.md#evidence-legend

Generated; the code is the truth. See ../index.md.

## Depends on

- dep lance-graph-contract normal — crates/lance-graph-xlog/Cargo.toml:15 CONFIRMED
- dep lance-graph-dt64 normal — crates/lance-graph-xlog/Cargo.toml:14 CONFIRMED
- dep lance-graph-mask-risc normal — crates/lance-graph-xlog/Cargo.toml:12 CONFIRMED
- dep lance-graph-onnx dev — crates/lance-graph-xlog/Cargo.toml:22 CONFIRMED
- dep lance-graph-quack normal — crates/lance-graph-xlog/Cargo.toml:11 CONFIRMED
- dep lance-graph-r2il dev — crates/lance-graph-xlog/Cargo.toml:25 CONFIRMED
- dep pg-parity-harness dev — crates/lance-graph-xlog/Cargo.toml:28 CONFIRMED
- dep ndarray normal — crates/lance-graph-xlog/Cargo.toml:18 CONFIRMED

## Depended on by

- rdep lance-graph-codegraph normal — crates/lance-graph-codegraph/Cargo.toml:13 CONFIRMED

## Public items

- type RelId [pub] — crates/lance-graph-xlog/src/cube.rs:58 CONFIRMED
- type SetId [pub] — crates/lance-graph-xlog/src/cube.rs:61 CONFIRMED
- enum SetExpr [pub] — crates/lance-graph-xlog/src/cube.rs:70 CONFIRMED
- fn SetExpr::column [pub] — crates/lance-graph-xlog/src/cube.rs:106 CONFIRMED
- fn SetExpr::and [pub] — crates/lance-graph-xlog/src/cube.rs:110 CONFIRMED
- fn SetExpr::or [pub] — crates/lance-graph-xlog/src/cube.rs:114 CONFIRMED
- fn SetExpr::and_not [pub] — crates/lance-graph-xlog/src/cube.rs:118 CONFIRMED
- fn SetExpr::reach [pub] — crates/lance-graph-xlog/src/cube.rs:122 CONFIRMED
- struct View [pub] — crates/lance-graph-xlog/src/cube.rs:133 CONFIRMED
- enum EdgeOp [pub] — crates/lance-graph-xlog/src/cube.rs:140 CONFIRMED
- struct StagedEdges [pub] — crates/lance-graph-xlog/src/cube.rs:151 CONFIRMED
- struct BaseClosure [pub] — crates/lance-graph-xlog/src/cube.rs:191 CONFIRMED
- fn BaseClosure::rows [pub] — crates/lance-graph-xlog/src/cube.rs:201 CONFIRMED
- fn BaseClosure::as_pair [pub] — crates/lance-graph-xlog/src/cube.rs:206 CONFIRMED
- fn BaseClosure::rel [pub] — crates/lance-graph-xlog/src/cube.rs:211 CONFIRMED
- fn BaseClosure::generation [pub] — crates/lance-graph-xlog/src/cube.rs:216 CONFIRMED
- fn StagedEdges::len [pub] — crates/lance-graph-xlog/src/cube.rs:223 CONFIRMED
- fn StagedEdges::is_empty [pub] — crates/lance-graph-xlog/src/cube.rs:228 CONFIRMED
- enum CubeRefusal [pub] — crates/lance-graph-xlog/src/cube.rs:258 CONFIRMED
- struct CubeStats [pub] — crates/lance-graph-xlog/src/cube.rs:337 CONFIRMED
- struct Closure [pub] — crates/lance-graph-xlog/src/cube.rs:349 CONFIRMED
- fn Closure::rows [pub] — crates/lance-graph-xlog/src/cube.rs:355 CONFIRMED
- fn Closure::contains [pub] — crates/lance-graph-xlog/src/cube.rs:360 CONFIRMED
- struct ClosureStats [pub] — crates/lance-graph-xlog/src/cube.rs:369 CONFIRMED
- struct Cube [pub] — crates/lance-graph-xlog/src/cube.rs:399 CONFIRMED
- fn Cube::new [pub] — crates/lance-graph-xlog/src/cube.rs:444 CONFIRMED
- fn Cube::new_tiled [pub] — crates/lance-graph-xlog/src/cube.rs:487 CONFIRMED
- fn Cube::add_relation [pub] — crates/lance-graph-xlog/src/cube.rs:528 CONFIRMED
- fn Cube::add_set [pub] — crates/lance-graph-xlog/src/cube.rs:555 CONFIRMED
- fn Cube::set_mask [pub] — crates/lance-graph-xlog/src/cube.rs:614 CONFIRMED
- fn Cube::reach [pub] — crates/lance-graph-xlog/src/cube.rs:630 CONFIRMED
- fn Cube::stats [pub] — crates/lance-graph-xlog/src/cube.rs:689 CONFIRMED
- fn Cube::scan [pub] — crates/lance-graph-xlog/src/cube.rs:709 CONFIRMED
- fn Cube::bind [pub] — crates/lance-graph-xlog/src/cube.rs:718 CONFIRMED
- fn Cube::join [pub] — crates/lance-graph-xlog/src/cube.rs:745 CONFIRMED
- fn Cube::plane [pub(crate)] — crates/lance-graph-xlog/src/cube.rs:931 CONFIRMED
- fn Cube::support [pub] — crates/lance-graph-xlog/src/cube.rs:1009 CONFIRMED
- fn Cube::bag_count [pub] — crates/lance-graph-xlog/src/cube.rs:1021 CONFIRMED
- fn Cube::column_counts [pub] — crates/lance-graph-xlog/src/cube.rs:1041 CONFIRMED
- fn Cube::join_size [pub] — crates/lance-graph-xlog/src/cube.rs:1061 CONFIRMED
- fn Cube::self_join_size [pub] — crates/lance-graph-xlog/src/cube.rs:1073 CONFIRMED
- fn Cube::heaviest [pub] — crates/lance-graph-xlog/src/cube.rs:1089 CONFIRMED
- fn Cube::closure [pub] — crates/lance-graph-xlog/src/cube.rs:1109 CONFIRMED
- fn Cube::closure_wide [pub] — crates/lance-graph-xlog/src/cube.rs:1159 CONFIRMED
- fn Cube::add_edge [pub] — crates/lance-graph-xlog/src/cube.rs:1182 CONFIRMED
- fn Cube::retire_edge [pub] — crates/lance-graph-xlog/src/cube.rs:1203 CONFIRMED
- fn Cube::delta_log [pub] — crates/lance-graph-xlog/src/cube.rs:1230 CONFIRMED
- fn Cube::frame [pub] — crates/lance-graph-xlog/src/cube.rs:1235 CONFIRMED
- fn Cube::delta_len [pub] — crates/lance-graph-xlog/src/cube.rs:1241 CONFIRMED
- fn Cube::base_generation [pub] — crates/lance-graph-xlog/src/cube.rs:1248 CONFIRMED
- fn Cube::base_closure [pub] — crates/lance-graph-xlog/src/cube.rs:1257 CONFIRMED
- fn Cube::refresh_closure [pub] — crates/lance-graph-xlog/src/cube.rs:1310 CONFIRMED
- fn Cube::refold [pub] — crates/lance-graph-xlog/src/cube.rs:1334 CONFIRMED
- fn Cube::stage [pub] — crates/lance-graph-xlog/src/cube.rs:1383 CONFIRMED
- fn Cube::stage_closure [pub] — crates/lance-graph-xlog/src/cube.rs:1446 CONFIRMED
- fn Cube::check_commit [pub] — crates/lance-graph-xlog/src/cube.rs:1489 CONFIRMED
- fn Cube::commit [pub] — crates/lance-graph-xlog/src/cube.rs:1523 CONFIRMED
- fn Cube::rebase [pub] — crates/lance-graph-xlog/src/cube.rs:1579 CONFIRMED
- fn Cube::materialize_rows [pub] — crates/lance-graph-xlog/src/cube.rs:1620 CONFIRMED
- const MAX_BODY_VARS [pub] — crates/lance-graph-xlog/src/cube/body.rs:45 CONFIRMED
- struct Atom [pub] — crates/lance-graph-xlog/src/cube/body.rs:50 CONFIRMED
- struct Restrict [pub] — crates/lance-graph-xlog/src/cube/body.rs:60 CONFIRMED
- enum BodyRefusal [pub] — crates/lance-graph-xlog/src/cube/body.rs:67 CONFIRMED
- struct BodyAnswer [pub] — crates/lance-graph-xlog/src/cube/body.rs:98 CONFIRMED
- fn Cube::body_answer [pub] — crates/lance-graph-xlog/src/cube/body.rs:623 CONFIRMED
- fn Cube::body_answer_restricted [pub] — crates/lance-graph-xlog/src/cube/body.rs:640 CONFIRMED
- fn Cube::materialize_witnesses [pub] — crates/lance-graph-xlog/src/cube/body.rs:677 CONFIRMED
- fn Cube::materialize_distinct_witnesses [pub] — crates/lance-graph-xlog/src/cube/body.rs:694 CONFIRMED
- fn Cube::materialize_restricted_witnesses [pub] — crates/lance-graph-xlog/src/cube/body.rs:709 CONFIRMED
- struct PairAnswer [pub] — crates/lance-graph-xlog/src/cube/body.rs:747 CONFIRMED
- fn PairAnswer::positions [pub] — crates/lance-graph-xlog/src/cube/body.rs:757 CONFIRMED
- fn PairAnswer::words [pub] — crates/lance-graph-xlog/src/cube/body.rs:762 CONFIRMED
- fn PairAnswer::rows [pub] — crates/lance-graph-xlog/src/cube/body.rs:767 CONFIRMED
- fn PairAnswer::pairs [pub] — crates/lance-graph-xlog/src/cube/body.rs:772 CONFIRMED
- fn PairAnswer::contains [pub] — crates/lance-graph-xlog/src/cube/body.rs:779 CONFIRMED
- fn PairAnswer::or_assign [pub] — crates/lance-graph-xlog/src/cube/body.rs:792 CONFIRMED
- fn Cube::body_pair [pub] — crates/lance-graph-xlog/src/cube/body.rs:813 CONFIRMED
- fn Cube::body_pair_restricted [pub] — crates/lance-graph-xlog/src/cube/body.rs:829 CONFIRMED
- struct CubeLanes [pub] — crates/lance-graph-xlog/src/cube/lend.rs:22 CONFIRMED
- fn CubeLanes<'a>::new [pub] — crates/lance-graph-xlog/src/cube/lend.rs:36 CONFIRMED
- fn CubeLanes<'a>::space [pub] — crates/lance-graph-xlog/src/cube/lend.rs:60 CONFIRMED
- const XLOG_LENS [pub] — crates/lance-graph-xlog/src/lens.rs:33 CONFIRMED
- struct XlogWord [pub] — crates/lance-graph-xlog/src/lens.rs:37 CONFIRMED
- const XLOG_WORDS [pub] — crates/lance-graph-xlog/src/lens.rs:47 CONFIRMED
- fn position_of [pub] — crates/lance-graph-xlog/src/lens.rs:67 CONFIRMED
- fn word_of [pub] — crates/lance-graph-xlog/src/lens.rs:80 CONFIRMED
- fn declare [pub] — crates/lance-graph-xlog/src/lens.rs:104 CONFIRMED
- mod cube [pub] — crates/lance-graph-xlog/src/lib.rs:51 CONFIRMED
- mod lens [pub] — crates/lance-graph-xlog/src/lib.rs:52 CONFIRMED
- mod wide [pub] — crates/lance-graph-xlog/src/lib.rs:53 CONFIRMED
- trait MidMap [pub] — crates/lance-graph-xlog/src/lib.rs:58 CONFIRMED
- struct Bounds [pub] — crates/lance-graph-xlog/src/lib.rs:97 CONFIRMED
- enum NativeRefusal [pub] — crates/lance-graph-xlog/src/lib.rs:106 CONFIRMED
- struct Support [pub] — crates/lance-graph-xlog/src/lib.rs:119 CONFIRMED
- fn all_live [pub(crate)] — crates/lance-graph-xlog/src/lib.rs:144 CONFIRMED
- fn run_lanes [pub(crate)] — crates/lance-graph-xlog/src/lib.rs:205 CONFIRMED
- fn support [pub] — crates/lance-graph-xlog/src/lib.rs:255 CONFIRMED
- fn bag_count [pub] — crates/lance-graph-xlog/src/lib.rs:280 CONFIRMED
- struct Intake [pub] — crates/lance-graph-xlog/src/lib.rs:302 CONFIRMED
- fn Intake::new [pub] — crates/lance-graph-xlog/src/lib.rs:313 CONFIRMED
- fn Intake::map [pub] — crates/lance-graph-xlog/src/lib.rs:334 CONFIRMED
- fn Intake::support [pub] — crates/lance-graph-xlog/src/lib.rs:339 CONFIRMED
- fn Intake::bag_count [pub] — crates/lance-graph-xlog/src/lib.rs:345 CONFIRMED
- enum Word [pub] — crates/lance-graph-xlog/src/lib.rs:356 CONFIRMED
- enum BoundRefusal [pub] — crates/lance-graph-xlog/src/lib.rs:365 CONFIRMED
- fn bag_count_admitted [pub] — crates/lance-graph-xlog/src/lib.rs:384 CONFIRMED
- fn ids [pub] — crates/lance-graph-xlog/src/lib.rs:406 CONFIRMED
- fn nonzero [pub] — crates/lance-graph-xlog/src/lib.rs:415 CONFIRMED
- const BLOCK_POSITIONS [pub] — crates/lance-graph-xlog/src/wide.rs:31 CONFIRMED
- const BLOCK_WORDS [pub] — crates/lance-graph-xlog/src/wide.rs:34 CONFIRMED
- const MAX_POSITIONS [pub] — crates/lance-graph-xlog/src/wide.rs:38 CONFIRMED
- struct WideRows [pub] — crates/lance-graph-xlog/src/wide.rs:43 CONFIRMED
- fn WideRows::n [pub] — crates/lance-graph-xlog/src/wide.rs:106 CONFIRMED
- fn WideRows::blocks [pub] — crates/lance-graph-xlog/src/wide.rs:111 CONFIRMED
- fn WideRows::blocks_allocated [pub] — crates/lance-graph-xlog/src/wide.rs:116 CONFIRMED
- fn WideRows::contains [pub] — crates/lance-graph-xlog/src/wide.rs:122 CONFIRMED
- fn WideRows::row_into [pub] — crates/lance-graph-xlog/src/wide.rs:153 CONFIRMED
- struct WideStats [pub] — crates/lance-graph-xlog/src/wide.rs:206 CONFIRMED
- enum WideRefusal [pub] — crates/lance-graph-xlog/src/wide.rs:224 CONFIRMED
- fn closure_wide [pub] — crates/lance-graph-xlog/src/wide.rs:395 CONFIRMED
- struct DeltaLog [pub] — crates/lance-graph-xlog/src/wide.rs:418 CONFIRMED
- fn DeltaLog::new [pub] — crates/lance-graph-xlog/src/wide.rs:427 CONFIRMED
- fn DeltaLog::add [pub] — crates/lance-graph-xlog/src/wide.rs:440 CONFIRMED
- fn DeltaLog::retire [pub] — crates/lance-graph-xlog/src/wide.rs:445 CONFIRMED
- fn DeltaLog::len [pub] — crates/lance-graph-xlog/src/wide.rs:450 CONFIRMED
- fn DeltaLog::last_version [pub] — crates/lance-graph-xlog/src/wide.rs:455 CONFIRMED
- fn DeltaLog::is_empty [pub] — crates/lance-graph-xlog/src/wide.rs:460 CONFIRMED
- fn refold [pub] — crates/lance-graph-xlog/src/wide.rs:510 CONFIRMED
- fn refresh [pub] — crates/lance-graph-xlog/src/wide.rs:560 CONFIRMED

## Imports from in-scope crates

### lance-graph-contract
- use lance_graph_contract::ontology::FieldRef — crates/lance-graph-xlog/src/cube/lend.rs:13 CONFIRMED
- use lance_graph_contract::ogar_codebook::HARDCODED_BEHAVIOUR — crates/lance-graph-xlog/src/lens.rs:29 CONFIRMED
- use lance_graph_contract::ogar_codebook::compose_classid — crates/lance-graph-xlog/src/lens.rs:29 CONFIRMED
- use lance_graph_contract::set_rules::Population — crates/lance-graph-xlog/src/lib.rs:41 CONFIRMED
### lance-graph-dt64
- use lance_graph_dt64::dr::Axis — crates/lance-graph-xlog/src/cube.rs:46 CONFIRMED
- use lance_graph_dt64::dr::Frame — crates/lance-graph-xlog/src/cube.rs:46 CONFIRMED
- use lance_graph_dt64::dr::LocalMap — crates/lance-graph-xlog/src/cube.rs:46 CONFIRMED
- use lance_graph_dt64::dr::LocateRefusal — crates/lance-graph-xlog/src/cube.rs:46 CONFIRMED
- use lance_graph_dt64::dr::MapRead — crates/lance-graph-xlog/src/cube.rs:46 CONFIRMED
- use lance_graph_dt64::dr::MapRefusal — crates/lance-graph-xlog/src/cube.rs:46 CONFIRMED
- use lance_graph_dt64::dr::MapTable — crates/lance-graph-xlog/src/cube.rs:46 CONFIRMED
- use lance_graph_dt64::dr::PairDir — crates/lance-graph-xlog/src/cube.rs:46 CONFIRMED
- use lance_graph_dt64::dr::PairPlane — crates/lance-graph-xlog/src/cube.rs:46 CONFIRMED
- use lance_graph_dt64::dr::TileId — crates/lance-graph-xlog/src/cube.rs:47 CONFIRMED
- use lance_graph_dt64::dr::TileMap — crates/lance-graph-xlog/src/cube.rs:47 CONFIRMED
- use lance_graph_dt64::dr::Width — crates/lance-graph-xlog/src/cube.rs:47 CONFIRMED
- use lance_graph_dt64::ReachBuf — crates/lance-graph-xlog/src/cube.rs:49 CONFIRMED
- use lance_graph_dt64::ReachRefusal — crates/lance-graph-xlog/src/cube.rs:49 CONFIRMED
- use lance_graph_dt64::RelNo — crates/lance-graph-xlog/src/cube.rs:49 CONFIRMED
- use lance_graph_dt64::RelationSource — crates/lance-graph-xlog/src/cube.rs:49 CONFIRMED
- use lance_graph_dt64::relation_reach — crates/lance-graph-xlog/src/cube.rs:49 CONFIRMED
- use lance_graph_dt64::dr::LocalMap cfg=test — crates/lance-graph-xlog/src/cube.rs:1799 CONFIRMED
- use lance_graph_dt64::dr::MapTable cfg=test — crates/lance-graph-xlog/src/cube.rs:1799 CONFIRMED
- use lance_graph_dt64::dr::Width cfg=test — crates/lance-graph-xlog/src/cube.rs:1799 CONFIRMED
- use lance_graph_dt64::dr::Frame — crates/lance-graph-xlog/src/cube/body.rs:39 CONFIRMED
- use lance_graph_dt64::dr::MapTable — crates/lance-graph-xlog/src/cube/body.rs:39 CONFIRMED
- use lance_graph_dt64::dr::PairDir — crates/lance-graph-xlog/src/cube/body.rs:39 CONFIRMED
- use lance_graph_dt64::dr::LocalMap cfg=test — crates/lance-graph-xlog/src/cube/body.rs:898 CONFIRMED
- use lance_graph_dt64::dr::Width cfg=test — crates/lance-graph-xlog/src/cube/body.rs:898 CONFIRMED
- use lance_graph_dt64::dr::Frame — crates/lance-graph-xlog/src/cube/lend.rs:14 CONFIRMED
- use lance_graph_dt64::dr::FrameStore — crates/lance-graph-xlog/src/cube/lend.rs:14 CONFIRMED
- use lance_graph_dt64::dr::MapTable — crates/lance-graph-xlog/src/cube/lend.rs:14 CONFIRMED
- use lance_graph_dt64::dr::Scope — crates/lance-graph-xlog/src/cube/lend.rs:14 CONFIRMED
- use lance_graph_dt64::CoordSpace — crates/lance-graph-xlog/src/cube/lend.rs:15 CONFIRMED
- use lance_graph_dt64::LaneAddr — crates/lance-graph-xlog/src/cube/lend.rs:15 CONFIRMED
- use lance_graph_dt64::LaneSource — crates/lance-graph-xlog/src/cube/lend.rs:15 CONFIRMED
- use lance_graph_dt64::PresenceSource — crates/lance-graph-xlog/src/cube/lend.rs:15 CONFIRMED
- use lance_graph_dt64::SchemaRev — crates/lance-graph-xlog/src/cube/lend.rs:15 CONFIRMED
- use lance_graph_dt64::AlgebraRef — crates/lance-graph-xlog/src/lens.rs:30 CONFIRMED
- use lance_graph_dt64::BindStore — crates/lance-graph-xlog/src/lens.rs:30 CONFIRMED
- use lance_graph_dt64::Extent — crates/lance-graph-xlog/src/lens.rs:30 CONFIRMED
- use lance_graph_dt64::Refusal — crates/lance-graph-xlog/src/lens.rs:30 CONFIRMED
- use lance_graph_dt64::SchemaRev — crates/lance-graph-xlog/src/lens.rs:30 CONFIRMED
- use lance_graph_dt64::dr::Frame — crates/lance-graph-xlog/src/lib.rs:42 CONFIRMED
- use lance_graph_dt64::dr::LocalMap — crates/lance-graph-xlog/src/lib.rs:42 CONFIRMED
- use lance_graph_dt64::dr::MapRead — crates/lance-graph-xlog/src/lib.rs:42 CONFIRMED
- use lance_graph_dt64::dr::MapRefusal — crates/lance-graph-xlog/src/lib.rs:42 CONFIRMED
- use lance_graph_dt64::dr::MapTable — crates/lance-graph-xlog/src/lib.rs:42 CONFIRMED
- use lance_graph_dt64::dr::TileId — crates/lance-graph-xlog/src/lib.rs:42 CONFIRMED
- use lance_graph_dt64::dr::TileMap — crates/lance-graph-xlog/src/lib.rs:42 CONFIRMED
- use lance_graph_dt64::AlgebraRef — crates/lance-graph-xlog/src/lib.rs:43 CONFIRMED
- use lance_graph_dt64::MethodBinding — crates/lance-graph-xlog/src/lib.rs:43 CONFIRMED
### lance-graph-mask-risc
- use lance_graph_mask_risc::LaneRef — crates/lance-graph-xlog/src/cube.rs:50 CONFIRMED
- use lance_graph_mask_risc::Out — crates/lance-graph-xlog/src/cube.rs:50 CONFIRMED
- use lance_graph_mask_risc::LaneRef — crates/lance-graph-xlog/src/cube/lend.rs:16 CONFIRMED
- use lance_graph_mask_risc::ExecError — crates/lance-graph-xlog/src/lib.rs:44 CONFIRMED
- use lance_graph_mask_risc::Foreign — crates/lance-graph-xlog/src/lib.rs:44 CONFIRMED
- use lance_graph_mask_risc::LaneRef — crates/lance-graph-xlog/src/lib.rs:44 CONFIRMED
- use lance_graph_mask_risc::Out — crates/lance-graph-xlog/src/lib.rs:44 CONFIRMED
- use lance_graph_mask_risc::Planes — crates/lance-graph-xlog/src/lib.rs:44 CONFIRMED
- use lance_graph_mask_risc::Scratch — crates/lance-graph-xlog/src/lib.rs:44 CONFIRMED
- use lance_graph_mask_risc::execute_into — crates/lance-graph-xlog/src/lib.rs:44 CONFIRMED
### lance-graph-quack
- use lance_graph_quack::Agg — crates/lance-graph-xlog/src/cube.rs:51 CONFIRMED
- use lance_graph_quack::Cmp — crates/lance-graph-xlog/src/cube.rs:51 CONFIRMED
- use lance_graph_quack::Col — crates/lance-graph-xlog/src/cube.rs:51 CONFIRMED
- use lance_graph_quack::Filter — crates/lance-graph-xlog/src/cube.rs:51 CONFIRMED
- use lance_graph_quack::GroupAddr — crates/lance-graph-xlog/src/cube.rs:51 CONFIRMED
- use lance_graph_quack::GroupAgg — crates/lance-graph-xlog/src/cube.rs:51 CONFIRMED
- use lance_graph_quack::Mask — crates/lance-graph-xlog/src/cube.rs:51 CONFIRMED
- use lance_graph_quack::Query — crates/lance-graph-xlog/src/cube.rs:51 CONFIRMED
- use lance_graph_quack::Agg — crates/lance-graph-xlog/src/lib.rs:46 CONFIRMED
- use lance_graph_quack::Cmp — crates/lance-graph-xlog/src/lib.rs:46 CONFIRMED
- use lance_graph_quack::Col — crates/lance-graph-xlog/src/lib.rs:46 CONFIRMED
- use lance_graph_quack::Filter — crates/lance-graph-xlog/src/lib.rs:46 CONFIRMED
- use lance_graph_quack::GroupAddr — crates/lance-graph-xlog/src/lib.rs:46 CONFIRMED
- use lance_graph_quack::GroupAgg — crates/lance-graph-xlog/src/lib.rs:46 CONFIRMED
- use lance_graph_quack::LowerError — crates/lance-graph-xlog/src/lib.rs:46 CONFIRMED
- use lance_graph_quack::Mask — crates/lance-graph-xlog/src/lib.rs:46 CONFIRMED
- use lance_graph_quack::Query — crates/lance-graph-xlog/src/lib.rs:46 CONFIRMED
- use lance_graph_quack::lower — crates/lance-graph-xlog/src/lib.rs:46 CONFIRMED

## Calls

CALL_GRAPH=ARTIFACT_MISSING
- calls ARTIFACT_MISSING — no ruff_charon artifact for this crate UNKNOWN

## Architecture

- none

Generated from Cargo manifests — extracted relationships only.

```mermaid
flowchart LR
  n42["lance-graph-codegraph"]
  n45["lance-graph-contract"]
  n48["lance-graph-dt64"]
  n56["lance-graph-mask-risc"]
  n67["lance-graph-quack"]
  n80["lance-graph-xlog"]
  n42 --> n80
  n80 --> n45
  n80 --> n48
  n80 --> n56
  n80 --> n67
```
