# view: LaneSource

Generated; the code is the truth. Same-name symbols stay separate per file.

## Definitions

### lance-graph-dt64 crates/lance-graph-dt64/src/lane.rs
- trait LaneSource [pub] — crates/lance-graph-dt64/src/lane.rs:54 CONFIRMED

## Impls mentioning it

- impl LaneSource for U8Socket<'_> — crates/dr-isa-stream-lab/src/int8.rs:159 POSSIBLE
- impl LaneSource for Socket<'_> — crates/dr-isa-stream-lab/src/source.rs:225 POSSIBLE
- impl LaneSource for SlabSource<'_,'_> — crates/dr256-ternlog-lab/src/lib.rs:333 POSSIBLE
- impl LaneSource for Network — crates/foundry-parity-lab/src/source.rs:178 POSSIBLE
- impl LaneSource for DirLanes<'_,'_> cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:242 POSSIBLE
- impl LaneSource for LicenseLanes<'_> cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:565 POSSIBLE
- impl LaneSource for Owner — crates/lance-graph-intake/src/lib.rs:378 POSSIBLE
- impl LaneSource for MailboxLanes<'_,N> — crates/lance-graph-mailbox-lanes/src/lib.rs:297 POSSIBLE
- impl LaneSource for AbiLanes<'_> — crates/lance-graph-report/src/lane_source.rs:143 POSSIBLE
- impl LaneSource for CubeLanes<'_> — crates/lance-graph-xlog/src/cube/lend.rs:82 POSSIBLE
- impl LaneSource for Tile — crates/pm-tile-fold-probe/src/fixture.rs:108 POSSIBLE
- impl LaneSource for Source — crates/quack-boundary-lab/src/lib.rs:330 POSSIBLE
- impl LaneSource for U64Source<'s> — crates/soa64-u64-lab/src/socket.rs:136 POSSIBLE
- impl LaneSource for Grid — crates/virtual-address-lab/src/grid.rs:238 POSSIBLE

## Imports (not resolved to a definition)

- use lance_graph_dt64::LaneSource — crates/dr-isa-stream-lab/src/bind.rs:7 POSSIBLE
- use lance_graph_dt64::LaneSource — crates/dr-isa-stream-lab/src/int8.rs:26 POSSIBLE
- use lance_graph_dt64::LaneSource — crates/dr-isa-stream-lab/src/shape.rs:49 POSSIBLE
- use lance_graph_dt64::LaneSource — crates/dr-isa-stream-lab/src/source.rs:12 POSSIBLE
- use lance_graph_dt64::LaneSource — crates/dr256-ternlog-lab/src/lib.rs:38 POSSIBLE
- use lance_graph_dt64::LaneSource — crates/foundry-parity-lab/src/bin/bench.rs:15 POSSIBLE
- use lance_graph_dt64::LaneSource — crates/foundry-parity-lab/src/bind.rs:8 POSSIBLE
- use lance_graph_dt64::LaneSource — crates/foundry-parity-lab/src/method.rs:36 POSSIBLE
- use lance_graph_dt64::LaneSource — crates/foundry-parity-lab/src/source.rs:9 POSSIBLE
- use lance_graph_dt64::LaneSource cfg=feature="dt64" — crates/lance-graph-dir-sim/src/dt64.rs:49 POSSIBLE
- pub-use lane::LaneSource — crates/lance-graph-dt64/src/lib.rs:114 POSSIBLE
- use lance_graph_dt64::LaneSource — crates/lance-graph-intake/src/lib.rs:62 POSSIBLE
- use lance_graph_dt64::LaneSource — crates/lance-graph-mailbox-lanes/src/lib.rs:52 POSSIBLE
- use lance_graph_dt64::LaneSource — crates/lance-graph-pg-row/src/lib.rs:68 POSSIBLE
- use lance_graph_dt64::LaneSource — crates/lance-graph-report/src/lane_source.rs:39 POSSIBLE
- use lance_graph_dt64::LaneSource — crates/lance-graph-xlog/src/cube/lend.rs:15 POSSIBLE
- use lance_graph_dt64::LaneSource — crates/pm-tile-fold-probe/src/fixture.rs:8 POSSIBLE
- use lance_graph_dt64::LaneSource — crates/pm-tile-fold-probe/src/lib.rs:22 POSSIBLE
- use lance_graph_dt64::LaneSource — crates/quack-boundary-lab/src/derived.rs:14 POSSIBLE
- use lance_graph_dt64::LaneSource — crates/quack-boundary-lab/src/lib.rs:37 POSSIBLE
- use lance_graph_dt64::LaneSource — crates/soa64-u64-lab/src/socket.rs:15 POSSIBLE
- use lance_graph_dt64::LaneSource — crates/virtual-address-lab/src/grid.rs:17 POSSIBLE

## Textual occurrences (69 total)

- crates/dr-isa-stream-lab/src/bind.rs:7 POSSIBLE
- crates/dr-isa-stream-lab/src/bind.rs:103 POSSIBLE
- crates/dr-isa-stream-lab/src/int8.rs:26 POSSIBLE
- crates/dr-isa-stream-lab/src/int8.rs:159 POSSIBLE
- crates/dr-isa-stream-lab/src/lib.rs:8 POSSIBLE
- crates/dr-isa-stream-lab/src/lib.rs:20 POSSIBLE
- crates/dr-isa-stream-lab/src/shape.rs:49 POSSIBLE
- crates/dr-isa-stream-lab/src/shape.rs:223 POSSIBLE
- crates/dr-isa-stream-lab/src/source.rs:12 POSSIBLE
- crates/dr-isa-stream-lab/src/source.rs:225 POSSIBLE
- crates/dr256-ternlog-lab/src/lib.rs:38 POSSIBLE
- crates/dr256-ternlog-lab/src/lib.rs:333 POSSIBLE
- crates/foundry-parity-lab/src/arm_b.rs:149 POSSIBLE
- crates/foundry-parity-lab/src/bin/bench.rs:15 POSSIBLE
- crates/foundry-parity-lab/src/bind.rs:8 POSSIBLE
- crates/foundry-parity-lab/src/lib.rs:11 POSSIBLE
- crates/foundry-parity-lab/src/method.rs:36 POSSIBLE
- crates/foundry-parity-lab/src/source.rs:3 POSSIBLE
- crates/foundry-parity-lab/src/source.rs:9 POSSIBLE
- crates/foundry-parity-lab/src/source.rs:178 POSSIBLE
- crates/lance-graph-dir-sim/src/dt64.rs:5 POSSIBLE
- crates/lance-graph-dir-sim/src/dt64.rs:49 POSSIBLE
- crates/lance-graph-dir-sim/src/dt64.rs:242 POSSIBLE
- crates/lance-graph-dir-sim/src/dt64.rs:565 POSSIBLE
- crates/lance-graph-dt64/src/dr.rs:1119 POSSIBLE
- crates/lance-graph-dt64/src/lane.rs:6 POSSIBLE
- crates/lance-graph-dt64/src/lane.rs:54 POSSIBLE
- crates/lance-graph-dt64/src/lane.rs:108 POSSIBLE
- crates/lance-graph-dt64/src/lane.rs:113 POSSIBLE
- crates/lance-graph-dt64/src/lane.rs:140 POSSIBLE
- crates/lance-graph-dt64/src/lane.rs:284 POSSIBLE
- crates/lance-graph-dt64/src/lane.rs:337 POSSIBLE
- crates/lance-graph-dt64/src/lane.rs:434 POSSIBLE
- crates/lance-graph-dt64/src/lane.rs:484 POSSIBLE
- crates/lance-graph-dt64/src/lane.rs:655 POSSIBLE
- crates/lance-graph-dt64/src/lane.rs:718 POSSIBLE
- crates/lance-graph-dt64/src/lane.rs:902 POSSIBLE
- crates/lance-graph-dt64/src/lane.rs:939 POSSIBLE
- crates/lance-graph-dt64/src/lane.rs:944 POSSIBLE
- crates/lance-graph-dt64/src/lane.rs:963 POSSIBLE
- crates/lance-graph-dt64/src/lib.rs:114 POSSIBLE
- crates/lance-graph-intake/src/lib.rs:62 POSSIBLE
- crates/lance-graph-intake/src/lib.rs:378 POSSIBLE
- crates/lance-graph-mailbox-lanes/src/lib.rs:52 POSSIBLE
- crates/lance-graph-mailbox-lanes/src/lib.rs:211 POSSIBLE
- crates/lance-graph-mailbox-lanes/src/lib.rs:297 POSSIBLE
- crates/lance-graph-pg-row/src/lib.rs:68 POSSIBLE
- crates/lance-graph-pg-row/src/lib.rs:85 POSSIBLE
- crates/lance-graph-report/src/lane_source.rs:3 POSSIBLE
- crates/lance-graph-report/src/lane_source.rs:39 POSSIBLE
- crates/lance-graph-report/src/lane_source.rs:87 POSSIBLE
- crates/lance-graph-report/src/lane_source.rs:143 POSSIBLE
- crates/lance-graph-report/src/lane_source/tests.rs:543 POSSIBLE
- crates/lance-graph-xlog/src/cube/lend.rs:15 POSSIBLE
- crates/lance-graph-xlog/src/cube/lend.rs:82 POSSIBLE
- crates/pm-tile-fold-probe/src/fixture.rs:8 POSSIBLE
- crates/pm-tile-fold-probe/src/fixture.rs:108 POSSIBLE
- crates/pm-tile-fold-probe/src/lib.rs:22 POSSIBLE
- crates/pm-tile-fold-probe/src/lib.rs:205 POSSIBLE
- crates/quack-boundary-lab/src/derived.rs:14 POSSIBLE
- crates/quack-boundary-lab/src/lib.rs:37 POSSIBLE
- crates/quack-boundary-lab/src/lib.rs:330 POSSIBLE
- crates/soa64-u64-lab/src/arms.rs:169 POSSIBLE
- crates/soa64-u64-lab/src/socket.rs:15 POSSIBLE
- crates/soa64-u64-lab/src/socket.rs:136 POSSIBLE
- crates/virtual-address-lab/src/grid.rs:2 POSSIBLE
- crates/virtual-address-lab/src/grid.rs:17 POSSIBLE
- crates/virtual-address-lab/src/grid.rs:238 POSSIBLE
- crates/virtual-address-lab/src/grid.rs:474 POSSIBLE

## Architecture

- arch LaneSource implemented-by lance-graph-report::AbiLanes [CONFIRMED] validation=OK — crates/lance-graph-report/src/lane_source.rs:143 CONFIRMED
