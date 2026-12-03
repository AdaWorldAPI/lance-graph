# lance-graph-vrl

crate: lance-graph-vrl
path: crates/lance-graph-vrl
workspace: member
digest: 6601bc9e663c65f9
evidence legend: ../index.md#evidence-legend

Generated; the code is the truth. See ../index.md.

## Depends on

- dep lance-graph-contract normal — crates/lance-graph-vrl/Cargo.toml:11 CONFIRMED
- dep lance-graph-dt64 normal — crates/lance-graph-vrl/Cargo.toml:15 CONFIRMED
- dep lance-graph-intake dev — crates/lance-graph-vrl/Cargo.toml:33 CONFIRMED
- dep lance-graph-mask-risc normal — crates/lance-graph-vrl/Cargo.toml:16 CONFIRMED
- dep lance-graph-pg-row dev — crates/lance-graph-vrl/Cargo.toml:34 CONFIRMED
- dep lance-graph-quack dev — crates/lance-graph-vrl/Cargo.toml:36 CONFIRMED
- dep lance-graph-r2il dev — crates/lance-graph-vrl/Cargo.toml:40 CONFIRMED
- dep vrl normal optional — crates/lance-graph-vrl/Cargo.toml:23 CONFIRMED
- dep vrl normal optional — crates/lance-graph-vrl/Cargo.toml:25 CONFIRMED

## Depended on by

- rdep lance-graph-enrichment normal — crates/lance-graph-enrichment/Cargo.toml:16 CONFIRMED
- rdep lance-graph-vector normal — crates/lance-graph-vector/Cargo.toml:13 CONFIRMED

## Public items

- enum DeclaredKind [pub] cfg=any(feature="upstream-vector", feature="upstream-o2") — crates/lance-graph-vrl/src/admission.rs:27 CONFIRMED
- struct Declared [pub] cfg=any(feature="upstream-vector", feature="upstream-o2") — crates/lance-graph-vrl/src/admission.rs:37 CONFIRMED
- fn Declared::new [pub] cfg=any(feature="upstream-vector", feature="upstream-o2") — crates/lance-graph-vrl/src/admission.rs:44 CONFIRMED
- fn Recipe::admit [pub] cfg=any(feature="upstream-vector", feature="upstream-o2") — crates/lance-graph-vrl/src/admission.rs:92 CONFIRMED
- enum Refusal [pub] — crates/lance-graph-vrl/src/lib.rs:93 CONFIRMED
- const MAX_READS [pub] — crates/lance-graph-vrl/src/lib.rs:166 CONFIRMED
- struct Prepared [pub] — crates/lance-graph-vrl/src/lib.rs:190 CONFIRMED
- fn Prepared::scratch [pub] — crates/lance-graph-vrl/src/lib.rs:227 CONFIRMED
- fn Prepared::scratch_over [pub] — crates/lance-graph-vrl/src/lib.rs:233 CONFIRMED
- fn Prepared::n_rows [pub] — crates/lance-graph-vrl/src/lib.rs:238 CONFIRMED
- struct Witness [pub] — crates/lance-graph-vrl/src/lib.rs:244 CONFIRMED
- enum Path [pub] — crates/lance-graph-vrl/src/lib.rs:253 CONFIRMED
- enum Stmt [pub] — crates/lance-graph-vrl/src/lib.rs:259 CONFIRMED
- enum Cmp [pub] — crates/lance-graph-vrl/src/lib.rs:287 CONFIRMED
- fn Cmp::holds [pub] — crates/lance-graph-vrl/src/lib.rs:310 CONFIRMED
- fn parse [pub] — crates/lance-graph-vrl/src/lib.rs:613 CONFIRMED
- struct Recipe [pub] — crates/lance-graph-vrl/src/lib.rs:675 CONFIRMED
- fn Recipe::compile [pub] — crates/lance-graph-vrl/src/lib.rs:701 CONFIRMED
- fn Recipe::resolve_text [pub] — crates/lance-graph-vrl/src/lib.rs:807 CONFIRMED
- fn Recipe::terms [pub] — crates/lance-graph-vrl/src/lib.rs:828 CONFIRMED
- fn Recipe::output_field [pub] — crates/lance-graph-vrl/src/lib.rs:833 CONFIRMED
- fn Recipe::fields [pub] — crates/lance-graph-vrl/src/lib.rs:838 CONFIRMED
- fn Recipe::outputs [pub] — crates/lance-graph-vrl/src/lib.rs:843 CONFIRMED
- fn Recipe::prepare_count [pub] — crates/lance-graph-vrl/src/lib.rs:953 CONFIRMED
- fn Recipe::prepare_sum [pub] — crates/lance-graph-vrl/src/lib.rs:964 CONFIRMED
- fn Recipe::prepare_unknown [pub] — crates/lance-graph-vrl/src/lib.rs:984 CONFIRMED
- fn Recipe::prepare_keep [pub] — crates/lance-graph-vrl/src/lib.rs:997 CONFIRMED
- fn Recipe::run_into [pub] — crates/lance-graph-vrl/src/lib.rs:1015 CONFIRMED
- fn Recipe::n_rows [pub] — crates/lance-graph-vrl/src/lib.rs:1092 CONFIRMED
- fn Recipe::count [pub] — crates/lance-graph-vrl/src/lib.rs:1103 CONFIRMED
- fn Recipe::count_unknown [pub] — crates/lance-graph-vrl/src/lib.rs:1119 CONFIRMED
- fn Recipe::sum [pub] — crates/lance-graph-vrl/src/lib.rs:1134 CONFIRMED
- fn Recipe::materialize_rows [pub] — crates/lance-graph-vrl/src/lib.rs:1151 CONFIRMED
- fn Recipe::rows_at [pub] — crates/lance-graph-vrl/src/lib.rs:1197 CONFIRMED
- struct Rows [pub] — crates/lance-graph-vrl/src/lib.rs:1428 CONFIRMED
- fn Rows<'a>::frame [pub] — crates/lance-graph-vrl/src/lib.rs:1443 CONFIRMED
- fn Rows<'a>::len [pub] — crates/lance-graph-vrl/src/lib.rs:1447 CONFIRMED
- fn Rows<'a>::is_empty [pub] — crates/lance-graph-vrl/src/lib.rs:1451 CONFIRMED
- fn Rows<'a>::unknown [pub] — crates/lance-graph-vrl/src/lib.rs:1458 CONFIRMED
- fn Rows<'a>::names [pub] — crates/lance-graph-vrl/src/lib.rs:1463 CONFIRMED
- fn Rows<'a>::positions [pub] — crates/lance-graph-vrl/src/lib.rs:1468 CONFIRMED
- fn Rows<'a>::get [pub] — crates/lance-graph-vrl/src/lib.rs:1474 CONFIRMED
- fn Rows<'a>::present [pub] — crates/lance-graph-vrl/src/lib.rs:1486 CONFIRMED
- enum Datum [pub] — crates/lance-graph-vrl/src/lib.rs:1494 CONFIRMED
- fn Datum::as_i32 [pub] — crates/lance-graph-vrl/src/lib.rs:1502 CONFIRMED
- fn Datum::as_code [pub] — crates/lance-graph-vrl/src/lib.rs:1510 CONFIRMED

## Imports from in-scope crates

### lance-graph-contract
- use lance_graph_contract::class_view::ClassId cfg=any(feature="upstream-vector", feature="upstream-o2") — crates/lance-graph-vrl/src/admission.rs:11 CONFIRMED
- use lance_graph_contract::class_view::ClassView cfg=any(feature="upstream-vector", feature="upstream-o2") — crates/lance-graph-vrl/src/admission.rs:11 CONFIRMED
- use lance_graph_contract::class_view::ClassId — crates/lance-graph-vrl/src/lib.rs:83 CONFIRMED
- use lance_graph_contract::class_view::ClassView — crates/lance-graph-vrl/src/lib.rs:83 CONFIRMED
- use lance_graph_contract::class_view::WideFieldMask — crates/lance-graph-vrl/src/lib.rs:83 CONFIRMED
- use lance_graph_contract::ontology::DisplayTemplate cfg=test — crates/lance-graph-vrl/src/lib.rs:1534 CONFIRMED
- use lance_graph_contract::ontology::FieldRef cfg=test — crates/lance-graph-vrl/src/lib.rs:1534 CONFIRMED
### lance-graph-dt64
- use lance_graph_dt64::dr::Frame — crates/lance-graph-vrl/src/lib.rs:84 CONFIRMED
- use lance_graph_dt64::dr::FrameStore — crates/lance-graph-vrl/src/lib.rs:84 CONFIRMED
- use lance_graph_dt64::BindStore — crates/lance-graph-vrl/src/lib.rs:85 CONFIRMED
- use lance_graph_dt64::LaneBinding — crates/lance-graph-vrl/src/lib.rs:85 CONFIRMED
- use lance_graph_dt64::LaneRefusal — crates/lance-graph-vrl/src/lib.rs:85 CONFIRMED
- use lance_graph_dt64::PresenceSource — crates/lance-graph-vrl/src/lib.rs:85 CONFIRMED
### lance-graph-mask-risc
- use lance_graph_mask_risc::ExecError — crates/lance-graph-vrl/src/lib.rs:87 CONFIRMED
- use lance_graph_mask_risc::Foreign — crates/lance-graph-vrl/src/lib.rs:87 CONFIRMED
- use lance_graph_mask_risc::LaneRef — crates/lance-graph-vrl/src/lib.rs:87 CONFIRMED
- use lance_graph_mask_risc::MaskOp — crates/lance-graph-vrl/src/lib.rs:87 CONFIRMED
- use lance_graph_mask_risc::Operand — crates/lance-graph-vrl/src/lib.rs:87 CONFIRMED
- use lance_graph_mask_risc::Out — crates/lance-graph-vrl/src/lib.rs:87 CONFIRMED
- use lance_graph_mask_risc::Planes — crates/lance-graph-vrl/src/lib.rs:87 CONFIRMED
- use lance_graph_mask_risc::Pred — crates/lance-graph-vrl/src/lib.rs:87 CONFIRMED
- use lance_graph_mask_risc::execute_into — crates/lance-graph-vrl/src/lib.rs:87 CONFIRMED
- use lance_graph_mask_risc::words_for — crates/lance-graph-vrl/src/lib.rs:87 CONFIRMED
- use lance_graph_mask_risc::Program — crates/lance-graph-vrl/src/lib.rs:88 CONFIRMED
- use lance_graph_mask_risc::Scratch — crates/lance-graph-vrl/src/lib.rs:88 CONFIRMED
- use lance_graph_mask_risc::Terminal — crates/lance-graph-vrl/src/lib.rs:88 CONFIRMED
- use lance_graph_mask_risc::Value — crates/lance-graph-vrl/src/lib.rs:88 CONFIRMED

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
  n56["lance-graph-mask-risc"]
  n78["lance-graph-vector"]
  n79["lance-graph-vrl"]
  n50 --> n79
  n78 --> n79
  n79 --> n45
  n79 --> n48
  n79 --> n56
```
