# view: LaneSource

Generated; the code is the truth. Same-name symbols stay separate per file.

## Definitions

### lance-graph-dt64 crates/lance-graph-dt64/src/lane.rs
- trait LaneSource [pub] — crates/lance-graph-dt64/src/lane.rs:61 CONFIRMED

## Impls mentioning it

- impl LaneSource for U8Socket<'_> — crates/dr-isa-stream-lab/src/int8.rs:161 POSSIBLE
- impl LaneSource for Socket<'_> — crates/dr-isa-stream-lab/src/source.rs:236 POSSIBLE
- impl LaneSource for SlabSource<'_,'_> — crates/dr256-ternlog-lab/src/lib.rs:338 POSSIBLE
- impl LaneSource for Network — crates/foundry-parity-lab/src/source.rs:180 POSSIBLE
- impl LaneSource for DirLanes<'_,'_> cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:286 POSSIBLE
- impl LaneSource for LicenseLanes<'_> cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:639 POSSIBLE
- impl LaneSource for Owner — crates/lance-graph-intake/src/lib.rs:382 POSSIBLE
- impl LaneSource for AbiLanes — crates/lance-graph-report/src/lane_source.rs:163 POSSIBLE
- impl LaneSource for CubeLanes<'_> — crates/lance-graph-xlog/src/cube/lend.rs:106 POSSIBLE
- impl LaneSource for Tile — crates/pm-tile-fold-probe/src/fixture.rs:112 POSSIBLE
- impl LaneSource for Source — crates/quack-boundary-lab/src/lib.rs:354 POSSIBLE
- impl LaneSource for U64Source<'s> — crates/soa64-u64-lab/src/socket.rs:140 POSSIBLE
- impl LaneSource for Grid — crates/virtual-address-lab/src/grid.rs:249 POSSIBLE

## Imports (not resolved to a definition)

- use lance_graph_dt64::LaneSource — crates/dr-isa-stream-lab/src/bind.rs:7 POSSIBLE
- use lance_graph_dt64::LaneSource — crates/dr-isa-stream-lab/src/int8.rs:25 POSSIBLE
- use lance_graph_dt64::LaneSource — crates/dr-isa-stream-lab/src/shape.rs:49 POSSIBLE
- use lance_graph_dt64::LaneSource — crates/dr-isa-stream-lab/src/source.rs:11 POSSIBLE
- use lance_graph_dt64::LaneSource — crates/dr256-ternlog-lab/src/lib.rs:38 POSSIBLE
- use lance_graph_dt64::LaneSource — crates/foundry-parity-lab/src/bin/bench.rs:15 POSSIBLE
- use lance_graph_dt64::LaneSource — crates/foundry-parity-lab/src/bind.rs:8 POSSIBLE
- use lance_graph_dt64::LaneSource — crates/foundry-parity-lab/src/method.rs:36 POSSIBLE
- use lance_graph_dt64::LaneSource — crates/foundry-parity-lab/src/source.rs:8 POSSIBLE
- use lance_graph_dt64::LaneSource cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:51 POSSIBLE
- pub-use lane::LaneSource — crates/lance-graph-dt64/src/lib.rs:118 POSSIBLE
- use lance_graph_dt64::LaneSource — crates/lance-graph-intake/src/lib.rs:62 POSSIBLE
- use lance_graph_dt64::LaneSource — crates/lance-graph-pg-row/src/lib.rs:68 POSSIBLE
- use lance_graph_dt64::LaneSource — crates/lance-graph-report/src/lane_source.rs:41 POSSIBLE
- use lance_graph_dt64::LaneSource — crates/lance-graph-xlog/src/cube/lend.rs:14 POSSIBLE
- use lance_graph_dt64::LaneSource — crates/pm-tile-fold-probe/src/fixture.rs:8 POSSIBLE
- use lance_graph_dt64::LaneSource — crates/pm-tile-fold-probe/src/lib.rs:22 POSSIBLE
- use lance_graph_dt64::LaneSource — crates/quack-boundary-lab/src/derived.rs:14 POSSIBLE
- use lance_graph_dt64::LaneSource — crates/quack-boundary-lab/src/lib.rs:37 POSSIBLE
- use lance_graph_dt64::LaneSource — crates/soa64-u64-lab/src/socket.rs:15 POSSIBLE
- use lance_graph_dt64::LaneSource — crates/virtual-address-lab/src/grid.rs:17 POSSIBLE

## Textual occurrences (70 total)

- crates/dr-isa-stream-lab/src/bind.rs:7 POSSIBLE
- crates/dr-isa-stream-lab/src/bind.rs:122 POSSIBLE
- crates/dr-isa-stream-lab/src/int8.rs:25 POSSIBLE
- crates/dr-isa-stream-lab/src/int8.rs:161 POSSIBLE
- crates/dr-isa-stream-lab/src/lib.rs:8 POSSIBLE
- crates/dr-isa-stream-lab/src/lib.rs:20 POSSIBLE
- crates/dr-isa-stream-lab/src/shape.rs:49 POSSIBLE
- crates/dr-isa-stream-lab/src/shape.rs:223 POSSIBLE
- crates/dr-isa-stream-lab/src/source.rs:11 POSSIBLE
- crates/dr-isa-stream-lab/src/source.rs:236 POSSIBLE
- crates/dr256-ternlog-lab/src/lib.rs:38 POSSIBLE
- crates/dr256-ternlog-lab/src/lib.rs:338 POSSIBLE
- crates/foundry-parity-lab/src/arm_b.rs:149 POSSIBLE
- crates/foundry-parity-lab/src/bin/bench.rs:15 POSSIBLE
- crates/foundry-parity-lab/src/bind.rs:8 POSSIBLE
- crates/foundry-parity-lab/src/lib.rs:11 POSSIBLE
- crates/foundry-parity-lab/src/method.rs:36 POSSIBLE
- crates/foundry-parity-lab/src/source.rs:3 POSSIBLE
- crates/foundry-parity-lab/src/source.rs:8 POSSIBLE
- crates/foundry-parity-lab/src/source.rs:180 POSSIBLE
- crates/lance-graph-dir-sim/src/dt64.rs:5 POSSIBLE
- crates/lance-graph-dir-sim/src/dt64.rs:51 POSSIBLE
- crates/lance-graph-dir-sim/src/dt64.rs:286 POSSIBLE
- crates/lance-graph-dir-sim/src/dt64.rs:639 POSSIBLE
- crates/lance-graph-dt64/src/dr.rs:1121 POSSIBLE
- crates/lance-graph-dt64/src/lane.rs:6 POSSIBLE
- crates/lance-graph-dt64/src/lane.rs:61 POSSIBLE
- crates/lance-graph-dt64/src/lane.rs:120 POSSIBLE
- crates/lance-graph-dt64/src/lane.rs:125 POSSIBLE
- crates/lance-graph-dt64/src/lane.rs:152 POSSIBLE
- crates/lance-graph-dt64/src/lane.rs:214 POSSIBLE
- crates/lance-graph-dt64/src/lane.rs:294 POSSIBLE
- crates/lance-graph-dt64/src/lane.rs:342 POSSIBLE
- crates/lance-graph-dt64/src/lane.rs:352 POSSIBLE
- crates/lance-graph-dt64/src/lane.rs:453 POSSIBLE
- crates/lance-graph-dt64/src/lane.rs:474 POSSIBLE
- crates/lance-graph-dt64/src/lane.rs:504 POSSIBLE
- crates/lance-graph-dt64/src/lane.rs:675 POSSIBLE
- crates/lance-graph-dt64/src/lane.rs:752 POSSIBLE
- crates/lance-graph-dt64/src/lane.rs:922 POSSIBLE
- crates/lance-graph-dt64/src/lane.rs:959 POSSIBLE
- crates/lance-graph-dt64/src/lane.rs:964 POSSIBLE
- crates/lance-graph-dt64/src/lane.rs:983 POSSIBLE
- crates/lance-graph-dt64/src/lib.rs:118 POSSIBLE
- crates/lance-graph-dt64/src/lib.rs:327 POSSIBLE
- crates/lance-graph-intake/src/lib.rs:62 POSSIBLE
- crates/lance-graph-intake/src/lib.rs:382 POSSIBLE
- crates/lance-graph-pg-row/src/lib.rs:68 POSSIBLE
- crates/lance-graph-pg-row/src/lib.rs:85 POSSIBLE
- crates/lance-graph-report/src/lane_source.rs:3 POSSIBLE
- crates/lance-graph-report/src/lane_source.rs:41 POSSIBLE
- crates/lance-graph-report/src/lane_source.rs:107 POSSIBLE
- crates/lance-graph-report/src/lane_source.rs:163 POSSIBLE
- crates/lance-graph-report/src/lane_source/tests.rs:548 POSSIBLE
- crates/lance-graph-xlog/src/cube/lend.rs:14 POSSIBLE
- crates/lance-graph-xlog/src/cube/lend.rs:106 POSSIBLE
- crates/pm-tile-fold-probe/src/fixture.rs:8 POSSIBLE
- crates/pm-tile-fold-probe/src/fixture.rs:112 POSSIBLE
- crates/pm-tile-fold-probe/src/lib.rs:22 POSSIBLE
- crates/pm-tile-fold-probe/src/lib.rs:205 POSSIBLE
- crates/quack-boundary-lab/src/derived.rs:14 POSSIBLE
- crates/quack-boundary-lab/src/lib.rs:37 POSSIBLE
- crates/quack-boundary-lab/src/lib.rs:354 POSSIBLE
- crates/soa64-u64-lab/src/arms.rs:169 POSSIBLE
- crates/soa64-u64-lab/src/socket.rs:15 POSSIBLE
- crates/soa64-u64-lab/src/socket.rs:140 POSSIBLE
- crates/virtual-address-lab/src/grid.rs:2 POSSIBLE
- crates/virtual-address-lab/src/grid.rs:17 POSSIBLE
- crates/virtual-address-lab/src/grid.rs:249 POSSIBLE
- crates/virtual-address-lab/src/grid.rs:483 POSSIBLE

## Architecture

- arch LaneSource implemented-by lance-graph-report::AbiLanes [CONFIRMED] validation=OK — crates/lance-graph-report/src/lane_source.rs:163 CONFIRMED
