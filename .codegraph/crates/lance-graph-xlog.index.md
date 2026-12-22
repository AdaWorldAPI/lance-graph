# lance-graph-xlog

crate: lance-graph-xlog
path: crates/lance-graph-xlog
workspace: member
digest: a35d78d7b8cd7364
evidence legend: ../index.md#evidence-legend

Generated; the code is the truth. See ../index.md.

## Depends on

- dep lance-graph-contract normal — crates/lance-graph-xlog/Cargo.toml:15 CONFIRMED
- dep lance-graph-dt64 normal — crates/lance-graph-xlog/Cargo.toml:14 CONFIRMED
- dep lance-graph-mask-risc normal — crates/lance-graph-xlog/Cargo.toml:12 CONFIRMED
- dep lance-graph-onnx dev — crates/lance-graph-xlog/Cargo.toml:27 CONFIRMED
- dep lance-graph-quack normal — crates/lance-graph-xlog/Cargo.toml:11 CONFIRMED
- dep lance-graph-r2il normal — crates/lance-graph-xlog/Cargo.toml:20 CONFIRMED
- dep pg-parity-harness dev — crates/lance-graph-xlog/Cargo.toml:30 CONFIRMED
- dep ndarray normal — crates/lance-graph-xlog/Cargo.toml:23 CONFIRMED

## Depended on by

- rdep lance-graph-codegraph normal — crates/lance-graph-codegraph/Cargo.toml:13 CONFIRMED
- rdep lance-graph-flow dev — crates/lance-graph-flow/Cargo.toml:44 CONFIRMED
- rdep lance-graph-planner dev — crates/lance-graph-planner/Cargo.toml:104 CONFIRMED
- rdep quack-mult-lab normal — crates/quack-mult-lab/Cargo.toml:17 CONFIRMED

## Public items

- type RelId [pub] — crates/lance-graph-xlog/src/cube.rs:67 CONFIRMED
- type SetId [pub] — crates/lance-graph-xlog/src/cube.rs:70 CONFIRMED
- enum SetExpr [pub] — crates/lance-graph-xlog/src/cube.rs:79 CONFIRMED
- enum ReachDir [pub] — crates/lance-graph-xlog/src/cube.rs:120 CONFIRMED
- fn SetExpr::column [pub] — crates/lance-graph-xlog/src/cube.rs:138 CONFIRMED
- fn SetExpr::and [pub] — crates/lance-graph-xlog/src/cube.rs:142 CONFIRMED
- fn SetExpr::or [pub] — crates/lance-graph-xlog/src/cube.rs:146 CONFIRMED
- fn SetExpr::and_not [pub] — crates/lance-graph-xlog/src/cube.rs:150 CONFIRMED
- fn SetExpr::reach [pub] — crates/lance-graph-xlog/src/cube.rs:155 CONFIRMED
- fn SetExpr::reach_back [pub] — crates/lance-graph-xlog/src/cube.rs:161 CONFIRMED
- fn SetExpr::reach_dir [pub] — crates/lance-graph-xlog/src/cube.rs:165 CONFIRMED
- struct View [pub] — crates/lance-graph-xlog/src/cube.rs:177 CONFIRMED
- enum EdgeOp [pub] — crates/lance-graph-xlog/src/cube.rs:184 CONFIRMED
- struct StagedEdges [pub] — crates/lance-graph-xlog/src/cube.rs:195 CONFIRMED
- struct BaseClosure [pub] — crates/lance-graph-xlog/src/cube.rs:235 CONFIRMED
- fn BaseClosure::rows [pub] — crates/lance-graph-xlog/src/cube.rs:245 CONFIRMED
- fn BaseClosure::as_pair [pub] — crates/lance-graph-xlog/src/cube.rs:250 CONFIRMED
- fn BaseClosure::rel [pub] — crates/lance-graph-xlog/src/cube.rs:255 CONFIRMED
- fn BaseClosure::generation [pub] — crates/lance-graph-xlog/src/cube.rs:260 CONFIRMED
- fn StagedEdges::len [pub] — crates/lance-graph-xlog/src/cube.rs:267 CONFIRMED
- fn StagedEdges::is_empty [pub] — crates/lance-graph-xlog/src/cube.rs:272 CONFIRMED
- enum CubeRefusal [pub] — crates/lance-graph-xlog/src/cube.rs:309 CONFIRMED
- enum ViewFoldRefusal [pub] — crates/lance-graph-xlog/src/cube.rs:442 CONFIRMED
- struct CubeStats [pub] — crates/lance-graph-xlog/src/cube.rs:469 CONFIRMED
- struct Closure [pub] — crates/lance-graph-xlog/src/cube.rs:489 CONFIRMED
- fn Closure::rows [pub] — crates/lance-graph-xlog/src/cube.rs:495 CONFIRMED
- fn Closure::contains [pub] — crates/lance-graph-xlog/src/cube.rs:500 CONFIRMED
- struct ClosureStats [pub] — crates/lance-graph-xlog/src/cube.rs:509 CONFIRMED
- struct Cube [pub] — crates/lance-graph-xlog/src/cube.rs:541 CONFIRMED
- fn Cube::new [pub] — crates/lance-graph-xlog/src/cube.rs:595 CONFIRMED
- fn Cube::new_tiled [pub] — crates/lance-graph-xlog/src/cube.rs:640 CONFIRMED
- fn Cube::add_relation [pub] — crates/lance-graph-xlog/src/cube.rs:683 CONFIRMED
- fn Cube::add_set [pub] — crates/lance-graph-xlog/src/cube.rs:711 CONFIRMED
- fn Cube::set_mask [pub] — crates/lance-graph-xlog/src/cube.rs:776 CONFIRMED
- fn Cube::reach [pub] — crates/lance-graph-xlog/src/cube.rs:792 CONFIRMED
- fn Cube::stats [pub] — crates/lance-graph-xlog/src/cube.rs:854 CONFIRMED
- fn Cube::scan [pub] — crates/lance-graph-xlog/src/cube.rs:874 CONFIRMED
- fn Cube::bind [pub] — crates/lance-graph-xlog/src/cube.rs:883 CONFIRMED
- fn Cube::restrict [pub] — crates/lance-graph-xlog/src/cube.rs:932 CONFIRMED
- fn Cube::join [pub] — crates/lance-graph-xlog/src/cube.rs:946 CONFIRMED
- fn Cube::plane [pub(crate)] — crates/lance-graph-xlog/src/cube.rs:1153 CONFIRMED
- fn Cube::support [pub] — crates/lance-graph-xlog/src/cube.rs:1370 CONFIRMED
- fn Cube::bag_count [pub] — crates/lance-graph-xlog/src/cube.rs:1382 CONFIRMED
- fn Cube::column_counts [pub] — crates/lance-graph-xlog/src/cube.rs:1402 CONFIRMED
- fn Cube::join_size [pub] — crates/lance-graph-xlog/src/cube.rs:1422 CONFIRMED
- fn Cube::rel_space [pub] — crates/lance-graph-xlog/src/cube.rs:1438 CONFIRMED
- fn Cube::bag_count_view_admitted [pub] — crates/lance-graph-xlog/src/cube.rs:1497 CONFIRMED
- fn Cube::self_join_size [pub] — crates/lance-graph-xlog/src/cube.rs:1558 CONFIRMED
- fn Cube::heaviest [pub] — crates/lance-graph-xlog/src/cube.rs:1574 CONFIRMED
- fn Cube::closure [pub] — crates/lance-graph-xlog/src/cube.rs:1594 CONFIRMED
- fn Cube::closure_wide [pub] — crates/lance-graph-xlog/src/cube.rs:1644 CONFIRMED
- fn Cube::add_edge [pub] — crates/lance-graph-xlog/src/cube.rs:1667 CONFIRMED
- fn Cube::retire_edge [pub] — crates/lance-graph-xlog/src/cube.rs:1691 CONFIRMED
- fn Cube::delta_log [pub] — crates/lance-graph-xlog/src/cube.rs:1721 CONFIRMED
- fn Cube::frame [pub] — crates/lance-graph-xlog/src/cube.rs:1726 CONFIRMED
- fn Cube::delta_len [pub] — crates/lance-graph-xlog/src/cube.rs:1732 CONFIRMED
- fn Cube::base_generation [pub] — crates/lance-graph-xlog/src/cube.rs:1739 CONFIRMED
- fn Cube::base_closure [pub] — crates/lance-graph-xlog/src/cube.rs:1748 CONFIRMED
- fn Cube::refresh_closure [pub] — crates/lance-graph-xlog/src/cube.rs:1801 CONFIRMED
- fn Cube::refold [pub] — crates/lance-graph-xlog/src/cube.rs:1825 CONFIRMED
- fn Cube::stage [pub] — crates/lance-graph-xlog/src/cube.rs:1883 CONFIRMED
- fn Cube::stage_closure [pub] — crates/lance-graph-xlog/src/cube.rs:1946 CONFIRMED
- fn Cube::check_commit [pub] — crates/lance-graph-xlog/src/cube.rs:2006 CONFIRMED
- fn Cube::commit [pub] — crates/lance-graph-xlog/src/cube.rs:2039 CONFIRMED
- fn Cube::rebase [pub] — crates/lance-graph-xlog/src/cube.rs:2103 CONFIRMED
- fn Cube::materialize_rows [pub] — crates/lance-graph-xlog/src/cube.rs:2147 CONFIRMED
- fn Cube::materialize_view [pub] — crates/lance-graph-xlog/src/cube.rs:2216 CONFIRMED
- const MAX_BODY_VARS [pub] — crates/lance-graph-xlog/src/cube/body.rs:45 CONFIRMED
- struct Atom [pub] — crates/lance-graph-xlog/src/cube/body.rs:50 CONFIRMED
- struct Restrict [pub] — crates/lance-graph-xlog/src/cube/body.rs:60 CONFIRMED
- struct PresenceAtom [pub] — crates/lance-graph-xlog/src/cube/body.rs:71 CONFIRMED
- enum BodyRefusal [pub] — crates/lance-graph-xlog/src/cube/body.rs:87 CONFIRMED
- struct BodyAnswer [pub] — crates/lance-graph-xlog/src/cube/body.rs:118 CONFIRMED
- fn Cube::body_answer [pub] — crates/lance-graph-xlog/src/cube/body.rs:722 CONFIRMED
- fn Cube::body_answer_restricted [pub] — crates/lance-graph-xlog/src/cube/body.rs:739 CONFIRMED
- fn Cube::materialize_witnesses [pub] — crates/lance-graph-xlog/src/cube/body.rs:776 CONFIRMED
- fn Cube::materialize_distinct_witnesses [pub] — crates/lance-graph-xlog/src/cube/body.rs:793 CONFIRMED
- fn Cube::materialize_restricted_witnesses [pub] — crates/lance-graph-xlog/src/cube/body.rs:808 CONFIRMED
- fn Cube::materialize_witnesses_over [pub] — crates/lance-graph-xlog/src/cube/body.rs:828 CONFIRMED
- struct PairAnswer [pub] — crates/lance-graph-xlog/src/cube/body.rs:870 CONFIRMED
- fn PairAnswer::positions [pub] — crates/lance-graph-xlog/src/cube/body.rs:881 CONFIRMED
- fn PairAnswer::words [pub] — crates/lance-graph-xlog/src/cube/body.rs:886 CONFIRMED
- fn PairAnswer::rows [pub] — crates/lance-graph-xlog/src/cube/body.rs:891 CONFIRMED
- fn PairAnswer::pairs [pub] — crates/lance-graph-xlog/src/cube/body.rs:896 CONFIRMED
- fn PairAnswer::contains [pub] — crates/lance-graph-xlog/src/cube/body.rs:903 CONFIRMED
- fn PairAnswer::or_assign [pub] — crates/lance-graph-xlog/src/cube/body.rs:917 CONFIRMED
- fn PairAnswer::andnot_assign [pub] — crates/lance-graph-xlog/src/cube/body.rs:935 CONFIRMED
- fn PairAnswer::is_empty [pub] — crates/lance-graph-xlog/src/cube/body.rs:947 CONFIRMED
- fn PairAnswer::tile [pub] — crates/lance-graph-xlog/src/cube/body.rs:952 CONFIRMED
- fn Cube::body_pair [pub] — crates/lance-graph-xlog/src/cube/body.rs:1021 CONFIRMED
- fn Cube::body_pair_restricted [pub] — crates/lance-graph-xlog/src/cube/body.rs:1037 CONFIRMED
- fn Cube::body_pair_over [pub] — crates/lance-graph-xlog/src/cube/body.rs:1060 CONFIRMED
- struct CubeLanes [pub] — crates/lance-graph-xlog/src/cube/lend.rs:27 CONFIRMED
- fn CubeLanes<'a>::new [pub] — crates/lance-graph-xlog/src/cube/lend.rs:47 CONFIRMED
- fn CubeLanes<'a>::with_alias [pub] — crates/lance-graph-xlog/src/cube/lend.rs:77 CONFIRMED
- fn CubeLanes<'a>::space [pub] — crates/lance-graph-xlog/src/cube/lend.rs:93 CONFIRMED
- type NaryId [pub] — crates/lance-graph-xlog/src/cube/nary.rs:42 CONFIRMED
- struct CartesianLaw [pub] — crates/lance-graph-xlog/src/cube/nary.rs:77 CONFIRMED
- fn CartesianLaw::order [pub] — crates/lance-graph-xlog/src/cube/nary.rs:122 CONFIRMED
- fn CartesianLaw::address [pub] — crates/lance-graph-xlog/src/cube/nary.rs:144 CONFIRMED
- struct NaryGroups [pub] — crates/lance-graph-xlog/src/cube/nary.rs:154 CONFIRMED
- fn NaryGroups::len [pub] — crates/lance-graph-xlog/src/cube/nary.rs:164 CONFIRMED
- fn NaryGroups::is_empty [pub] — crates/lance-graph-xlog/src/cube/nary.rs:169 CONFIRMED
- fn NaryGroups::prefix [pub] — crates/lance-graph-xlog/src/cube/nary.rs:174 CONFIRMED
- fn NaryGroups::law [pub] — crates/lance-graph-xlog/src/cube/nary.rs:179 CONFIRMED
- fn NaryGroups::bucket [pub] — crates/lance-graph-xlog/src/cube/nary.rs:184 CONFIRMED
- fn NaryGroups::rows_at [pub] — crates/lance-graph-xlog/src/cube/nary.rs:190 CONFIRMED
- fn Cube::add_nary_relation [pub] — crates/lance-graph-xlog/src/cube/nary.rs:204 CONFIRMED
- fn Cube::add_nary_relation_on [pub] — crates/lance-graph-xlog/src/cube/nary.rs:241 CONFIRMED
- fn Cube::nary_arity [pub] — crates/lance-graph-xlog/src/cube/nary.rs:314 CONFIRMED
- fn Cube::nary_rows [pub] — crates/lance-graph-xlog/src/cube/nary.rs:319 CONFIRMED
- fn Cube::cartesian_law [pub] — crates/lance-graph-xlog/src/cube/nary.rs:326 CONFIRMED
- fn Cube::nary_radix [pub] — crates/lance-graph-xlog/src/cube/nary.rs:331 CONFIRMED
- fn Cube::nary_address [pub] — crates/lance-graph-xlog/src/cube/nary.rs:336 CONFIRMED
- fn Cube::nary_groups [pub] — crates/lance-graph-xlog/src/cube/nary.rs:362 CONFIRMED
- fn Cube::nary_support [pub] — crates/lance-graph-xlog/src/cube/nary.rs:420 CONFIRMED
- fn Cube::materialize_nary [pub] — crates/lance-graph-xlog/src/cube/nary.rs:428 CONFIRMED
- enum PreparedRefusal [pub] — crates/lance-graph-xlog/src/cube/prepared.rs:53 CONFIRMED
- fn Cube::bag_count_view_prepared [pub] — crates/lance-graph-xlog/src/cube/prepared.rs:267 CONFIRMED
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
- fn check_bag_count_shape [pub] — crates/lance-graph-xlog/src/lib.rs:393 CONFIRMED
- fn bag_count_admitted [pub] — crates/lance-graph-xlog/src/lib.rs:425 CONFIRMED
- fn ids [pub] — crates/lance-graph-xlog/src/lib.rs:437 CONFIRMED
- fn nonzero [pub] — crates/lance-graph-xlog/src/lib.rs:446 CONFIRMED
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
- use lance_graph_contract::set_algebra::Logic — crates/lance-graph-xlog/src/cube/prepared.rs:36 CONFIRMED
- use lance_graph_contract::set_algebra::Res — crates/lance-graph-xlog/src/cube/prepared.rs:36 CONFIRMED
- use lance_graph_contract::set_algebra::SetExpr — crates/lance-graph-xlog/src/cube/prepared.rs:36 CONFIRMED
- use lance_graph_contract::set_algebra::normalize — crates/lance-graph-xlog/src/cube/prepared.rs:36 CONFIRMED
- use lance_graph_contract::set_rules::Population — crates/lance-graph-xlog/src/cube/prepared.rs:37 CONFIRMED
- use lance_graph_contract::ogar_codebook::HARDCODED_BEHAVIOUR — crates/lance-graph-xlog/src/lens.rs:29 CONFIRMED
- use lance_graph_contract::ogar_codebook::compose_classid — crates/lance-graph-xlog/src/lens.rs:29 CONFIRMED
- use lance_graph_contract::set_rules::Population — crates/lance-graph-xlog/src/lib.rs:41 CONFIRMED
### lance-graph-dt64
- use lance_graph_dt64::dr::Axis — crates/lance-graph-xlog/src/cube.rs:52 CONFIRMED
- use lance_graph_dt64::dr::Frame — crates/lance-graph-xlog/src/cube.rs:52 CONFIRMED
- use lance_graph_dt64::dr::FrameRefusal — crates/lance-graph-xlog/src/cube.rs:52 CONFIRMED
- use lance_graph_dt64::dr::FrameStore — crates/lance-graph-xlog/src/cube.rs:52 CONFIRMED
- use lance_graph_dt64::dr::LocalMap — crates/lance-graph-xlog/src/cube.rs:52 CONFIRMED
- use lance_graph_dt64::dr::LocateRefusal — crates/lance-graph-xlog/src/cube.rs:52 CONFIRMED
- use lance_graph_dt64::dr::MapRead — crates/lance-graph-xlog/src/cube.rs:52 CONFIRMED
- use lance_graph_dt64::dr::MapRefusal — crates/lance-graph-xlog/src/cube.rs:52 CONFIRMED
- use lance_graph_dt64::dr::MapTable — crates/lance-graph-xlog/src/cube.rs:52 CONFIRMED
- use lance_graph_dt64::dr::PairDir — crates/lance-graph-xlog/src/cube.rs:53 CONFIRMED
- use lance_graph_dt64::dr::PairPlane — crates/lance-graph-xlog/src/cube.rs:53 CONFIRMED
- use lance_graph_dt64::dr::TileId — crates/lance-graph-xlog/src/cube.rs:53 CONFIRMED
- use lance_graph_dt64::dr::TileMap — crates/lance-graph-xlog/src/cube.rs:53 CONFIRMED
- use lance_graph_dt64::dr::Width — crates/lance-graph-xlog/src/cube.rs:53 CONFIRMED
- use lance_graph_dt64::AlgebraRef — crates/lance-graph-xlog/src/cube.rs:56 CONFIRMED
- use lance_graph_dt64::BindStore — crates/lance-graph-xlog/src/cube.rs:56 CONFIRMED
- use lance_graph_dt64::CoordSpace — crates/lance-graph-xlog/src/cube.rs:56 CONFIRMED
- use lance_graph_dt64::LaneBinding — crates/lance-graph-xlog/src/cube.rs:56 CONFIRMED
- use lance_graph_dt64::LaneRefusal — crates/lance-graph-xlog/src/cube.rs:56 CONFIRMED
- use lance_graph_dt64::MethodRef — crates/lance-graph-xlog/src/cube.rs:56 CONFIRMED
- use lance_graph_dt64::relation_reach — crates/lance-graph-xlog/src/cube.rs:56 CONFIRMED
- use lance_graph_dt64::ReachBuf — crates/lance-graph-xlog/src/cube.rs:57 CONFIRMED
- use lance_graph_dt64::ReachRefusal — crates/lance-graph-xlog/src/cube.rs:57 CONFIRMED
- use lance_graph_dt64::Refusal — crates/lance-graph-xlog/src/cube.rs:57 CONFIRMED
- use lance_graph_dt64::RelNo — crates/lance-graph-xlog/src/cube.rs:57 CONFIRMED
- use lance_graph_dt64::RelationSource — crates/lance-graph-xlog/src/cube.rs:57 CONFIRMED
- use lance_graph_dt64::dr::LocalMap cfg=test — crates/lance-graph-xlog/src/cube.rs:2425 CONFIRMED
- use lance_graph_dt64::dr::MapTable cfg=test — crates/lance-graph-xlog/src/cube.rs:2425 CONFIRMED
- use lance_graph_dt64::dr::Width cfg=test — crates/lance-graph-xlog/src/cube.rs:2425 CONFIRMED
- use lance_graph_dt64::dr::LocalMap cfg=test — crates/lance-graph-xlog/src/cube.rs:2495 CONFIRMED
- use lance_graph_dt64::dr::MapTable cfg=test — crates/lance-graph-xlog/src/cube.rs:2495 CONFIRMED
- use lance_graph_dt64::dr::Width cfg=test — crates/lance-graph-xlog/src/cube.rs:2495 CONFIRMED
- use lance_graph_dt64::dr::Frame — crates/lance-graph-xlog/src/cube/body.rs:39 CONFIRMED
- use lance_graph_dt64::dr::MapTable — crates/lance-graph-xlog/src/cube/body.rs:39 CONFIRMED
- use lance_graph_dt64::dr::PairDir — crates/lance-graph-xlog/src/cube/body.rs:39 CONFIRMED
- use lance_graph_dt64::dr::TileId — crates/lance-graph-xlog/src/cube/body.rs:39 CONFIRMED
- use lance_graph_dt64::dr::LocalMap cfg=test — crates/lance-graph-xlog/src/cube/body.rs:1132 CONFIRMED
- use lance_graph_dt64::dr::Width cfg=test — crates/lance-graph-xlog/src/cube/body.rs:1132 CONFIRMED
- use lance_graph_dt64::dr::Frame — crates/lance-graph-xlog/src/cube/lend.rs:13 CONFIRMED
- use lance_graph_dt64::dr::FrameStore — crates/lance-graph-xlog/src/cube/lend.rs:13 CONFIRMED
- use lance_graph_dt64::dr::MapTable — crates/lance-graph-xlog/src/cube/lend.rs:13 CONFIRMED
- use lance_graph_dt64::dr::Scope — crates/lance-graph-xlog/src/cube/lend.rs:13 CONFIRMED
- use lance_graph_dt64::BasisDigest — crates/lance-graph-xlog/src/cube/lend.rs:14 CONFIRMED
- use lance_graph_dt64::CoordSpace — crates/lance-graph-xlog/src/cube/lend.rs:14 CONFIRMED
- use lance_graph_dt64::LaneAddr — crates/lance-graph-xlog/src/cube/lend.rs:14 CONFIRMED
- use lance_graph_dt64::LaneSource — crates/lance-graph-xlog/src/cube/lend.rs:14 CONFIRMED
- use lance_graph_dt64::PresenceSource — crates/lance-graph-xlog/src/cube/lend.rs:14 CONFIRMED
- use lance_graph_dt64::SchemaRev — crates/lance-graph-xlog/src/cube/lend.rs:14 CONFIRMED
- use lance_graph_dt64::dr::MapTable — crates/lance-graph-xlog/src/cube/nary.rs:39 CONFIRMED
- use lance_graph_dt64::dr::TileId — crates/lance-graph-xlog/src/cube/nary.rs:39 CONFIRMED
- use lance_graph_dt64::dr::LocalMap cfg=test — crates/lance-graph-xlog/src/cube/nary.rs:502 CONFIRMED
- use lance_graph_dt64::dr::TileId cfg=test — crates/lance-graph-xlog/src/cube/nary.rs:502 CONFIRMED
- use lance_graph_dt64::dr::Width cfg=test — crates/lance-graph-xlog/src/cube/nary.rs:502 CONFIRMED
- use lance_graph_dt64::dr::FrameRefusal — crates/lance-graph-xlog/src/cube/prepared.rs:38 CONFIRMED
- use lance_graph_dt64::dr::FrameStore — crates/lance-graph-xlog/src/cube/prepared.rs:38 CONFIRMED
- use lance_graph_dt64::dr::MapTable — crates/lance-graph-xlog/src/cube/prepared.rs:38 CONFIRMED
- use lance_graph_dt64::Arg — crates/lance-graph-xlog/src/cube/prepared.rs:39 CONFIRMED
- use lance_graph_dt64::BindStore — crates/lance-graph-xlog/src/cube/prepared.rs:39 CONFIRMED
- use lance_graph_dt64::CoordSpace — crates/lance-graph-xlog/src/cube/prepared.rs:39 CONFIRMED
- use lance_graph_dt64::Guard — crates/lance-graph-xlog/src/cube/prepared.rs:39 CONFIRMED
- use lance_graph_dt64::LaneBinding — crates/lance-graph-xlog/src/cube/prepared.rs:39 CONFIRMED
- use lance_graph_dt64::LaneRefusal — crates/lance-graph-xlog/src/cube/prepared.rs:39 CONFIRMED
- use lance_graph_dt64::RouteAt — crates/lance-graph-xlog/src/cube/prepared.rs:39 CONFIRMED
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
- use lance_graph_mask_risc::LaneRef — crates/lance-graph-xlog/src/cube.rs:59 CONFIRMED
- use lance_graph_mask_risc::Out — crates/lance-graph-xlog/src/cube.rs:59 CONFIRMED
- use lance_graph_mask_risc::LaneRef — crates/lance-graph-xlog/src/cube/lend.rs:15 CONFIRMED
- use lance_graph_mask_risc::ExecError — crates/lance-graph-xlog/src/lib.rs:44 CONFIRMED
- use lance_graph_mask_risc::Foreign — crates/lance-graph-xlog/src/lib.rs:44 CONFIRMED
- use lance_graph_mask_risc::LaneRef — crates/lance-graph-xlog/src/lib.rs:44 CONFIRMED
- use lance_graph_mask_risc::Out — crates/lance-graph-xlog/src/lib.rs:44 CONFIRMED
- use lance_graph_mask_risc::Planes — crates/lance-graph-xlog/src/lib.rs:44 CONFIRMED
- use lance_graph_mask_risc::Scratch — crates/lance-graph-xlog/src/lib.rs:44 CONFIRMED
- use lance_graph_mask_risc::execute_into — crates/lance-graph-xlog/src/lib.rs:44 CONFIRMED
### lance-graph-quack
- use lance_graph_quack::Agg — crates/lance-graph-xlog/src/cube.rs:60 CONFIRMED
- use lance_graph_quack::Cmp — crates/lance-graph-xlog/src/cube.rs:60 CONFIRMED
- use lance_graph_quack::Col — crates/lance-graph-xlog/src/cube.rs:60 CONFIRMED
- use lance_graph_quack::Filter — crates/lance-graph-xlog/src/cube.rs:60 CONFIRMED
- use lance_graph_quack::GroupAddr — crates/lance-graph-xlog/src/cube.rs:60 CONFIRMED
### lance-graph-r2il
- truncated at 100, see imports.tsv

## Calls

CALL_GRAPH=ARTIFACT_MISSING
- calls ARTIFACT_MISSING — no ruff_charon artifact for this crate UNKNOWN

## Architecture

- none

Generated from Cargo manifests — extracted relationships only.

```mermaid
flowchart LR
  n43["lance-graph-codegraph"]
  n46["lance-graph-contract"]
  n49["lance-graph-dt64"]
  n57["lance-graph-mask-risc"]
  n68["lance-graph-quack"]
  n69["lance-graph-r2il"]
  n82["lance-graph-xlog"]
  n94["quack-mult-lab"]
  n43 --> n82
  n82 --> n46
  n82 --> n49
  n82 --> n57
  n82 --> n68
  n82 --> n69
  n94 --> n82
```
