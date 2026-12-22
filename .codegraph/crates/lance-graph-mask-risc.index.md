# lance-graph-mask-risc

crate: lance-graph-mask-risc
path: crates/lance-graph-mask-risc
workspace: member
digest: 5aa57ba3a5e6c832
evidence legend: ../index.md#evidence-legend

Generated; the code is the truth. See ../index.md.

## Depends on

- dep causal-edge dev — crates/lance-graph-mask-risc/Cargo.toml:37 CONFIRMED
- dep lance-graph-contract dev — crates/lance-graph-mask-risc/Cargo.toml:38 CONFIRMED
- dep ndarray normal — crates/lance-graph-mask-risc/Cargo.toml:21 CONFIRMED

## Depended on by

- rdep cognitive-polyfill-probe normal — crates/cognitive-polyfill-probe/Cargo.toml:17 CONFIRMED
- rdep crepe-plan-probe normal — crates/crepe-plan-probe/Cargo.toml:22 CONFIRMED
- rdep d-diamond-1-probe normal — crates/d-diamond-1-probe/Cargo.toml:19 CONFIRMED
- rdep dr-select-k-lab normal — crates/dr-select-k-lab/Cargo.toml:12 CONFIRMED
- rdep dr256-ternlog-lab normal — crates/dr256-ternlog-lab/Cargo.toml:12 CONFIRMED
- rdep drf-focus-probe dev — crates/drf-focus-probe/Cargo.toml:33 CONFIRMED
- rdep drisa-register-probe normal — crates/drisa-register-probe/Cargo.toml:21 CONFIRMED
- rdep duckdb-selvec-compat dev — crates/duckdb-selvec-compat/Cargo.toml:20 CONFIRMED
- rdep foundry-parity-lab normal — crates/foundry-parity-lab/Cargo.toml:24 CONFIRMED
- rdep grammar-constraints-probe normal — crates/grammar-constraints-probe/Cargo.toml:17 CONFIRMED
- rdep hidden-state-twins-probe normal — crates/hidden-state-twins-probe/Cargo.toml:17 CONFIRMED
- rdep holo-h14d-probe normal — crates/holo-h14d-probe/Cargo.toml:18 CONFIRMED
- rdep jc dev — crates/jc/Cargo.toml:45 CONFIRMED
- rdep jc-batch-probe normal — crates/jc-batch-probe/Cargo.toml:17 CONFIRMED
- rdep lance-graph normal optional — crates/lance-graph/Cargo.toml:62 CONFIRMED
- rdep lance-graph-benches normal — crates/lance-graph-benches/Cargo.toml:33 CONFIRMED
- rdep lance-graph-codegraph normal — crates/lance-graph-codegraph/Cargo.toml:16 CONFIRMED
- rdep lance-graph-cypher-quack normal — crates/lance-graph-cypher-quack/Cargo.toml:18 CONFIRMED
- rdep lance-graph-dir-sim normal — crates/lance-graph-dir-sim/Cargo.toml:39 CONFIRMED
- rdep lance-graph-glove-parity dev — crates/lance-graph-glove-parity/Cargo.toml:23 CONFIRMED
- rdep lance-graph-intake normal — crates/lance-graph-intake/Cargo.toml:12 CONFIRMED
- rdep lance-graph-metta normal — crates/lance-graph-metta/Cargo.toml:16 CONFIRMED
- rdep lance-graph-nal normal — crates/lance-graph-nal/Cargo.toml:18 CONFIRMED
- rdep lance-graph-onnx dev — crates/lance-graph-onnx/Cargo.toml:18 CONFIRMED
- rdep lance-graph-ontology dev — crates/lance-graph-ontology/Cargo.toml:70 CONFIRMED
- rdep lance-graph-pg-row normal — crates/lance-graph-pg-row/Cargo.toml:12 CONFIRMED
- rdep lance-graph-quack normal — crates/lance-graph-quack/Cargo.toml:14 CONFIRMED
- rdep lance-graph-r2il normal — crates/lance-graph-r2il/Cargo.toml:20 CONFIRMED
- rdep lance-graph-relalg normal — crates/lance-graph-relalg/Cargo.toml:16 CONFIRMED
- rdep lance-graph-report normal — crates/lance-graph-report/Cargo.toml:16 CONFIRMED
- rdep lance-graph-sap normal — crates/lance-graph-sap/Cargo.toml:13 CONFIRMED
- rdep lance-graph-supervisor dev — crates/lance-graph-supervisor/Cargo.toml:71 CONFIRMED
- rdep lance-graph-vrl normal — crates/lance-graph-vrl/Cargo.toml:16 CONFIRMED
- rdep lance-graph-xlog normal — crates/lance-graph-xlog/Cargo.toml:12 CONFIRMED
- rdep mork-pathmap-probe normal — crates/mork-pathmap-probe/Cargo.toml:38 CONFIRMED
- rdep quack-boundary-lab normal — crates/quack-boundary-lab/Cargo.toml:12 CONFIRMED
- rdep quack-mult-lab normal — crates/quack-mult-lab/Cargo.toml:15 CONFIRMED
- rdep r2il-mask-abi-probe dev — crates/r2il-mask-abi-probe/Cargo.toml:19 CONFIRMED
- rdep virtual-address-lab normal — crates/virtual-address-lab/Cargo.toml:12 CONFIRMED

## Public items

- const TILE_WORDS [pub] — crates/lance-graph-mask-risc/src/exec.rs:113 CONFIRMED
- fn tile_words_for [pub] — crates/lance-graph-mask-risc/src/exec.rs:117 CONFIRMED
- fn scratch_words_for [pub] — crates/lance-graph-mask-risc/src/exec.rs:121 CONFIRMED
- struct Scratch [pub] — crates/lance-graph-mask-risc/src/exec.rs:177 CONFIRMED
- fn Scratch<'static>::new [pub] — crates/lance-graph-mask-risc/src/exec.rs:189 CONFIRMED
- fn Scratch<'static>::for_program [pub] — crates/lance-graph-mask-risc/src/exec.rs:211 CONFIRMED
- fn Scratch<'a>::over [pub] — crates/lance-graph-mask-risc/src/exec.rs:235 CONFIRMED
- fn Scratch<'a>::over_for_program [pub] — crates/lance-graph-mask-risc/src/exec.rs:265 CONFIRMED
- fn Scratch<'a>::words [pub] — crates/lance-graph-mask-risc/src/exec.rs:279 CONFIRMED
- fn Scratch<'a>::slots [pub] — crates/lance-graph-mask-risc/src/exec.rs:284 CONFIRMED
- fn Scratch<'a>::slot [pub] — crates/lance-graph-mask-risc/src/exec.rs:291 CONFIRMED
- fn materialize_rows [pub] — crates/lance-graph-mask-risc/src/exec.rs:346 CONFIRMED
- fn execute [pub] — crates/lance-graph-mask-risc/src/exec.rs:812 CONFIRMED
- fn extent_tiles [pub(crate)] — crates/lance-graph-mask-risc/src/exec.rs:1295 CONFIRMED
- struct ExtentTiles [pub(crate)] — crates/lance-graph-mask-risc/src/exec.rs:1311 CONFIRMED
- fn execute_into [pub] — crates/lance-graph-mask-risc/src/exec.rs:1392 CONFIRMED
- fn execute_extent [pub] — crates/lance-graph-mask-risc/src/exec.rs:1442 CONFIRMED
- fn execute_compiled [pub] — crates/lance-graph-mask-risc/src/exec.rs:1520 CONFIRMED
- enum BoolExpr [pub] — crates/lance-graph-mask-risc/src/fuse.rs:14 CONFIRMED
- struct Fused [pub] — crates/lance-graph-mask-risc/src/fuse.rs:30 CONFIRMED
- enum FuseError [pub] — crates/lance-graph-mask-risc/src/fuse.rs:45 CONFIRMED
- fn ternlog_imm [pub] — crates/lance-graph-mask-risc/src/fuse.rs:52 CONFIRMED
- fn fuse [pub] — crates/lance-graph-mask-risc/src/fuse.rs:194 CONFIRMED
- fn fuse_program [pub] — crates/lance-graph-mask-risc/src/fuse.rs:210 CONFIRMED
- struct EdgeColumns [pub] cfg=feature="quarantined-gather-hop" — crates/lance-graph-mask-risc/src/graph_hop.rs:28 CONFIRMED
- struct GraphSnapshot [pub] cfg=feature="quarantined-gather-hop" — crates/lance-graph-mask-risc/src/graph_hop.rs:35 CONFIRMED
- enum HopError [pub] cfg=feature="quarantined-gather-hop" — crates/lance-graph-mask-risc/src/graph_hop.rs:43 CONFIRMED
- struct OutgoingHop [pub] cfg=feature="quarantined-gather-hop" — crates/lance-graph-mask-risc/src/graph_hop.rs:55 CONFIRMED
- fn OutgoingHop::new [pub] cfg=feature="quarantined-gather-hop" — crates/lance-graph-mask-risc/src/graph_hop.rs:62 CONFIRMED
- fn OutgoingHop::program [pub] cfg=feature="quarantined-gather-hop" — crates/lance-graph-mask-risc/src/graph_hop.rs:95 CONFIRMED
- fn OutgoingHop::run [pub] cfg=feature="quarantined-gather-hop" — crates/lance-graph-mask-risc/src/graph_hop.rs:101 CONFIRMED
- enum Operand [pub] — crates/lance-graph-mask-risc/src/ir.rs:7 CONFIRMED
- enum LaneRef [pub] — crates/lance-graph-mask-risc/src/ir.rs:16 CONFIRMED
- struct StridedRef [pub] — crates/lance-graph-mask-risc/src/ir.rs:47 CONFIRMED
- fn LaneRef<'_>::len [pub] — crates/lance-graph-mask-risc/src/ir.rs:60 CONFIRMED
- fn LaneRef<'_>::is_empty [pub] — crates/lance-graph-mask-risc/src/ir.rs:71 CONFIRMED
- struct Planes [pub] — crates/lance-graph-mask-risc/src/ir.rs:79 CONFIRMED
- struct ForeignPlane [pub] — crates/lance-graph-mask-risc/src/ir.rs:92 CONFIRMED
- struct Foreign [pub] — crates/lance-graph-mask-risc/src/ir.rs:114 CONFIRMED
- const Foreign<'_>::NONE [pub] — crates/lance-graph-mask-risc/src/ir.rs:124 CONFIRMED
- enum Pred [pub] — crates/lance-graph-mask-risc/src/ir.rs:133 CONFIRMED
- enum MaskOp [pub] — crates/lance-graph-mask-risc/src/ir.rs:220 CONFIRMED
- enum Terminal [pub] — crates/lance-graph-mask-risc/src/ir.rs:298 CONFIRMED
- enum GroupKey [pub] — crates/lance-graph-mask-risc/src/ir.rs:511 CONFIRMED
- enum GroupFold [pub] — crates/lance-graph-mask-risc/src/ir.rs:531 CONFIRMED
- fn GroupFold::seed [pub] — crates/lance-graph-mask-risc/src/ir.rs:555 CONFIRMED
- fn GroupFold::is_empty_slot [pub] — crates/lance-graph-mask-risc/src/ir.rs:568 CONFIRMED
- fn GroupFold::merge [pub] — crates/lance-graph-mask-risc/src/ir.rs:604 CONFIRMED
- fn Terminal::merge_group_sink [pub] — crates/lance-graph-mask-risc/src/ir.rs:684 CONFIRMED
- const GROUP_SUM_SYM_MAX_ROWS [pub] — crates/lance-graph-mask-risc/src/ir.rs:718 CONFIRMED
- const MASKED_SUM_I32_MAX_ROWS [pub] — crates/lance-graph-mask-risc/src/ir.rs:726 CONFIRMED
- struct Program [pub] — crates/lance-graph-mask-risc/src/ir.rs:730 CONFIRMED
- const MAX_SCRATCH_SLOTS [pub] — crates/lance-graph-mask-risc/src/ir.rs:758 CONFIRMED
- fn Program::new [pub] — crates/lance-graph-mask-risc/src/ir.rs:775 CONFIRMED
- fn Program::fused_terminal [pub] — crates/lance-graph-mask-risc/src/ir.rs:868 CONFIRMED
- fn Program::fused_ternlog [pub] — crates/lance-graph-mask-risc/src/ir.rs:931 CONFIRMED
- fn Program::fused_keep [pub] — crates/lance-graph-mask-risc/src/ir.rs:958 CONFIRMED
- fn Program::fused_tern2 [pub] — crates/lance-graph-mask-risc/src/ir.rs:1068 CONFIRMED
- fn Program::fused_tern3 [pub] — crates/lance-graph-mask-risc/src/ir.rs:1218 CONFIRMED
- fn Program::lowering [pub] — crates/lance-graph-mask-risc/src/ir.rs:1259 CONFIRMED
- fn Program::compile [pub] — crates/lance-graph-mask-risc/src/ir.rs:1277 CONFIRMED
- fn Program::requires_scratch [pub] — crates/lance-graph-mask-risc/src/ir.rs:1293 CONFIRMED
- fn Program::op_histogram [pub] — crates/lance-graph-mask-risc/src/ir.rs:1299 CONFIRMED
- enum Lowering [pub] — crates/lance-graph-mask-risc/src/ir.rs:1372 CONFIRMED
- struct Compiled [pub] — crates/lance-graph-mask-risc/src/ir.rs:1411 CONFIRMED
- fn Compiled<'p>::program [pub] — crates/lance-graph-mask-risc/src/ir.rs:1418 CONFIRMED
- fn Compiled<'p>::lowering [pub] — crates/lance-graph-mask-risc/src/ir.rs:1423 CONFIRMED
- fn Compiled<'p>::requires_scratch [pub] — crates/lance-graph-mask-risc/src/ir.rs:1428 CONFIRMED
- struct CompiledProgram [pub] — crates/lance-graph-mask-risc/src/ir.rs:1450 CONFIRMED
- fn CompiledProgram::new [pub] — crates/lance-graph-mask-risc/src/ir.rs:1457 CONFIRMED
- fn CompiledProgram::program [pub] — crates/lance-graph-mask-risc/src/ir.rs:1463 CONFIRMED
- fn CompiledProgram::lowering [pub] — crates/lance-graph-mask-risc/src/ir.rs:1468 CONFIRMED
- fn CompiledProgram::compiled [pub] — crates/lance-graph-mask-risc/src/ir.rs:1473 CONFIRMED
- struct FusedTerminal [pub] — crates/lance-graph-mask-risc/src/ir.rs:1484 CONFIRMED
- struct FusedTernlog [pub] — crates/lance-graph-mask-risc/src/ir.rs:1503 CONFIRMED
- struct FusedKeep [pub] — crates/lance-graph-mask-risc/src/ir.rs:1519 CONFIRMED
- struct FusedTern2 [pub] — crates/lance-graph-mask-risc/src/ir.rs:1536 CONFIRMED
- enum Tern2Fold [pub] — crates/lance-graph-mask-risc/src/ir.rs:1557 CONFIRMED
- struct FusedTern3 [pub] — crates/lance-graph-mask-risc/src/ir.rs:1572 CONFIRMED
- struct Tern3Step [pub] — crates/lance-graph-mask-risc/src/ir.rs:1581 CONFIRMED
- enum Tern3In [pub] — crates/lance-graph-mask-risc/src/ir.rs:1594 CONFIRMED
- const FUSED_SLOT_CAP [pub] — crates/lance-graph-mask-risc/src/ir.rs:1894 CONFIRMED
- enum FusedFold [pub] — crates/lance-graph-mask-risc/src/ir.rs:1898 CONFIRMED
- fn touched_words [pub] — crates/lance-graph-mask-risc/src/ir.rs:1908 CONFIRMED
- fn span_words [pub(crate)] — crates/lance-graph-mask-risc/src/ir.rs:1915 CONFIRMED
- struct OpHistogram [pub] — crates/lance-graph-mask-risc/src/ir.rs:1924 CONFIRMED
- fn OpHistogram::mask_passes [pub] — crates/lance-graph-mask-risc/src/ir.rs:1954 CONFIRMED
- mod exec [pub] — crates/lance-graph-mask-risc/src/lib.rs:135 CONFIRMED
- mod fuse [pub] — crates/lance-graph-mask-risc/src/lib.rs:136 CONFIRMED
- mod graph_hop [pub] cfg=feature="quarantined-gather-hop" — crates/lance-graph-mask-risc/src/lib.rs:142 CONFIRMED
- mod ir [pub] — crates/lance-graph-mask-risc/src/lib.rs:143 CONFIRMED
- mod reference [pub] — crates/lance-graph-mask-risc/src/lib.rs:144 CONFIRMED
- mod sel [pub] — crates/lance-graph-mask-risc/src/lib.rs:145 CONFIRMED
- mod ternlog_dispatch [pub] — crates/lance-graph-mask-risc/src/lib.rs:146 CONFIRMED
- mod value [pub] — crates/lance-graph-mask-risc/src/lib.rs:147 CONFIRMED
- fn words_for [pub] — crates/lance-graph-mask-risc/src/lib.rs:187 CONFIRMED
- enum OutShape [pub(crate)] — crates/lance-graph-mask-risc/src/reference.rs:34 CONFIRMED
- fn out_shape [pub(crate)] — crates/lance-graph-mask-risc/src/reference.rs:45 CONFIRMED
- fn validate_sel [pub(crate)] — crates/lance-graph-mask-risc/src/reference.rs:154 CONFIRMED
- fn validate_sel_frame [pub(crate)] — crates/lance-graph-mask-risc/src/reference.rs:167 CONFIRMED
- fn first_out_of_range [pub(crate)] — crates/lance-graph-mask-risc/src/reference.rs:207 CONFIRMED
- fn reference_execute_sel [pub] — crates/lance-graph-mask-risc/src/reference.rs:218 CONFIRMED
- fn validate [pub(crate)] — crates/lance-graph-mask-risc/src/reference.rs:418 CONFIRMED
- fn reference_execute [pub] — crates/lance-graph-mask-risc/src/reference.rs:1099 CONFIRMED
- fn reference_execute_into [pub] — crates/lance-graph-mask-risc/src/reference.rs:1112 CONFIRMED
- fn reference_scratch [pub] — crates/lance-graph-mask-risc/src/reference.rs:1405 CONFIRMED
- fn reference_scratch_with_foreign [pub] — crates/lance-graph-mask-risc/src/reference.rs:1410 CONFIRMED
- const SEL_SUM_I32_MAX_POSITIONS [pub] — crates/lance-graph-mask-risc/src/sel.rs:47 CONFIRMED
- enum SelFold [pub] — crates/lance-graph-mask-risc/src/sel.rs:53 CONFIRMED
- fn execute_sel [pub] — crates/lance-graph-mask-risc/src/sel.rs:83 CONFIRMED
- fn ternlog_dispatch [pub] — crates/lance-graph-mask-risc/src/ternlog_dispatch.rs:58 CONFIRMED
- fn ternlog_dispatch_assign [pub] — crates/lance-graph-mask-risc/src/ternlog_dispatch.rs:320 CONFIRMED
- fn ternlog_popcount_dispatch [pub] — crates/lance-graph-mask-risc/src/ternlog_dispatch.rs:582 CONFIRMED
- fn ternlog_any_dispatch [pub] — crates/lance-graph-mask-risc/src/ternlog_dispatch.rs:844 CONFIRMED
- enum Value [pub] — crates/lance-graph-mask-risc/src/value.rs:18 CONFIRMED
- enum Out [pub] — crates/lance-graph-mask-risc/src/value.rs:63 CONFIRMED
- enum LaneKind [pub] — crates/lance-graph-mask-risc/src/value.rs:84 CONFIRMED
- enum ExecError [pub] — crates/lance-graph-mask-risc/src/value.rs:100 CONFIRMED

## Imports from in-scope crates

- none

## Calls

CALL_GRAPH=ARTIFACT_MISSING
- calls ARTIFACT_MISSING — no ruff_charon artifact for this crate UNKNOWN

## Architecture

- arch mask-risc quarantines graph_hop gather [CONFIRMED] validation=OK — crates/lance-graph-mask-risc/Cargo.toml:31 CONFIRMED

Generated from Cargo manifests — extracted relationships only.

```mermaid
flowchart LR
  n6["cognitive-polyfill-probe"]
  n9["crepe-plan-probe"]
  n10["d-diamond-1-probe"]
  n14["dr-select-k-lab"]
  n15["dr256-ternlog-lab"]
  n17["drisa-register-probe"]
  n23["foundry-parity-lab"]
  n25["grammar-constraints-probe"]
  n28["hidden-state-twins-probe"]
  n30["holo-h14d-probe"]
  n34["jc-batch-probe"]
  n35["lance-graph"]
  n39["lance-graph-benches"]
  n43["lance-graph-codegraph"]
  n47["lance-graph-cypher-quack"]
  n48["lance-graph-dir-sim"]
  n55["lance-graph-intake"]
  n57["lance-graph-mask-risc"]
  n58["lance-graph-metta"]
  n59["lance-graph-nal"]
  n65["lance-graph-pg-row"]
  n68["lance-graph-quack"]
  n69["lance-graph-r2il"]
  n71["lance-graph-relalg"]
  n72["lance-graph-report"]
  n74["lance-graph-sap"]
  n81["lance-graph-vrl"]
  n82["lance-graph-xlog"]
  n84["mork-pathmap-probe"]
  n93["quack-boundary-lab"]
  n94["quack-mult-lab"]
  n109["virtual-address-lab"]
  n6 --> n57
  n9 --> n57
  n10 --> n57
  n14 --> n57
  n15 --> n57
  n17 --> n57
  n23 --> n57
  n25 --> n57
  n28 --> n57
  n30 --> n57
  n34 --> n57
  n35 --> n57
  n39 --> n57
  n43 --> n57
  n47 --> n57
  n48 --> n57
  n55 --> n57
  n58 --> n57
  n59 --> n57
  n65 --> n57
  n68 --> n57
  n69 --> n57
  n71 --> n57
  n72 --> n57
  n74 --> n57
  n81 --> n57
  n82 --> n57
  n84 --> n57
  n93 --> n57
  n94 --> n57
  n109 --> n57
```
