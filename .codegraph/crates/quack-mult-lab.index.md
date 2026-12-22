# quack-mult-lab

crate: quack-mult-lab
path: crates/quack-mult-lab
workspace: member
digest: 8350fe8a6e622226
evidence legend: ../index.md#evidence-legend

Generated; the code is the truth. See ../index.md.

## Depends on

- dep lance-graph-contract normal — crates/quack-mult-lab/Cargo.toml:13 CONFIRMED
- dep lance-graph-dt64 normal — crates/quack-mult-lab/Cargo.toml:14 CONFIRMED
- dep lance-graph-mask-risc normal — crates/quack-mult-lab/Cargo.toml:15 CONFIRMED
- dep lance-graph-quack normal — crates/quack-mult-lab/Cargo.toml:16 CONFIRMED
- dep lance-graph-xlog normal — crates/quack-mult-lab/Cargo.toml:17 CONFIRMED
- dep ndarray normal — crates/quack-mult-lab/Cargo.toml:12 CONFIRMED

## Depended on by


## Public items

- const R_FIXTURE [pub] — crates/quack-mult-lab/src/lib.rs:88 CONFIRMED
- const S_FIXTURE [pub] — crates/quack-mult-lab/src/lib.rs:90 CONFIRMED
- struct ThreeAnswers [pub] — crates/quack-mult-lab/src/lib.rs:94 CONFIRMED
- fn scalar_three [pub] — crates/quack-mult-lab/src/lib.rs:105 CONFIRMED
- fn table_over [pub] — crates/quack-mult-lab/src/lib.rs:139 CONFIRMED
- struct Resident [pub] — crates/quack-mult-lab/src/lib.rs:160 CONFIRMED
- fn Resident<'t>::new [pub] — crates/quack-mult-lab/src/lib.rs:171 CONFIRMED
- fn Resident<'t>::support_mask [pub] — crates/quack-mult-lab/src/lib.rs:194 CONFIRMED
- fn Resident<'t>::multiplicity_guarded [pub] — crates/quack-mult-lab/src/lib.rs:204 CONFIRMED
- fn Resident<'t>::bag_per_witness [pub] — crates/quack-mult-lab/src/lib.rs:210 CONFIRMED
- fn Resident<'t>::multiplicity_via_dense [pub] — crates/quack-mult-lab/src/lib.rs:219 CONFIRMED
- fn Resident<'t>::three [pub] — crates/quack-mult-lab/src/lib.rs:242 CONFIRMED
- mod bag [pub] — crates/quack-mult-lab/src/lib.rs:254 CONFIRMED
- fn union_all [pub] — crates/quack-mult-lab/src/lib.rs:256 CONFIRMED
- fn intersect_all [pub] — crates/quack-mult-lab/src/lib.rs:264 CONFIRMED
- fn except_all [pub] — crates/quack-mult-lab/src/lib.rs:269 CONFIRMED
- mod bytes [pub] — crates/quack-mult-lab/src/lib.rs:295 CONFIRMED
- fn mask [pub] — crates/quack-mult-lab/src/lib.rs:297 CONFIRMED
- fn positions [pub] — crates/quack-mult-lab/src/lib.rs:301 CONFIRMED
- fn degree_sinks [pub] — crates/quack-mult-lab/src/lib.rs:305 CONFIRMED
- fn dense_mults [pub] — crates/quack-mult-lab/src/lib.rs:309 CONFIRMED
- struct Gen [pub] — crates/quack-mult-lab/src/lib.rs:316 CONFIRMED
- fn Gen::new [pub] — crates/quack-mult-lab/src/lib.rs:320 CONFIRMED
- fn Gen::below [pub] — crates/quack-mult-lab/src/lib.rs:324 CONFIRMED
- fn Gen::relation [pub] — crates/quack-mult-lab/src/lib.rs:333 CONFIRMED
- fn set_members [pub] — crates/quack-mult-lab/src/lib.rs:381 CONFIRMED
- struct Socket [pub] — crates/quack-mult-lab/src/lib.rs:400 CONFIRMED
- fn Socket::new [pub] — crates/quack-mult-lab/src/lib.rs:440 CONFIRMED
- fn Socket::basis [pub] — crates/quack-mult-lab/src/lib.rs:475 CONFIRMED
- fn Socket::lent [pub] — crates/quack-mult-lab/src/lib.rs:481 CONFIRMED
- fn guarded_count_query [pub] — crates/quack-mult-lab/src/lib.rs:528 CONFIRMED
- fn guarded_degrees [pub] — crates/quack-mult-lab/src/lib.rs:559 CONFIRMED
- type LentLanes [pub] — crates/quack-mult-lab/src/lib.rs:593 CONFIRMED
- enum FreeRestriction [pub] — crates/quack-mult-lab/src/lib.rs:596 CONFIRMED
- fn interpret_bag [pub] — crates/quack-mult-lab/src/lib.rs:609 CONFIRMED
- mod l1 [pub] — crates/quack-mult-lab/src/lib.rs:650 CONFIRMED
- struct Fold [pub] — crates/quack-mult-lab/src/lib.rs:653 CONFIRMED
- enum Form [pub] — crates/quack-mult-lab/src/lib.rs:662 CONFIRMED
- fn select_positions [pub] — crates/quack-mult-lab/src/lib.rs:673 CONFIRMED
- fn select_positions_into [pub] — crates/quack-mult-lab/src/lib.rs:687 CONFIRMED
- fn fold_positions [pub] — crates/quack-mult-lab/src/lib.rs:700 CONFIRMED
- fn select_mask [pub] — crates/quack-mult-lab/src/lib.rs:711 CONFIRMED
- fn fold_mask [pub] — crates/quack-mult-lab/src/lib.rs:725 CONFIRMED
- fn fold_fused [pub] — crates/quack-mult-lab/src/lib.rs:744 CONFIRMED
- fn run [pub] — crates/quack-mult-lab/src/lib.rs:757 CONFIRMED
- fn degrees_fused [pub] — crates/quack-mult-lab/src/lib.rs:778 CONFIRMED
- fn group_count_fused [pub] — crates/quack-mult-lab/src/lib.rs:798 CONFIRMED
- fn group_count_fused_words [pub] — crates/quack-mult-lab/src/lib.rs:818 CONFIRMED
- fn degrees_via_positions [pub] — crates/quack-mult-lab/src/lib.rs:847 CONFIRMED
- struct Ledger [pub] — crates/quack-mult-lab/src/lib.rs:870 CONFIRMED
- fn ledger [pub] — crates/quack-mult-lab/src/lib.rs:880 CONFIRMED
- fn lines [pub] — crates/quack-mult-lab/src/lib.rs:889 CONFIRMED

## Imports from in-scope crates

### lance-graph-contract
- use lance_graph_contract::class_view::ClassId — crates/quack-mult-lab/src/lib.rs:369 CONFIRMED
- use lance_graph_contract::class_view::ClassView — crates/quack-mult-lab/src/lib.rs:369 CONFIRMED
- use lance_graph_contract::class_view::WideFieldMask — crates/quack-mult-lab/src/lib.rs:369 CONFIRMED
- use lance_graph_contract::ontology::DisplayTemplate — crates/quack-mult-lab/src/lib.rs:370 CONFIRMED
- use lance_graph_contract::ontology::FieldRef — crates/quack-mult-lab/src/lib.rs:370 CONFIRMED
### lance-graph-dt64
- use lance_graph_dt64::dr::LocalMap — crates/quack-mult-lab/src/lib.rs:84 CONFIRMED
- use lance_graph_dt64::dr::MapTable — crates/quack-mult-lab/src/lib.rs:84 CONFIRMED
- use lance_graph_dt64::dr::Width — crates/quack-mult-lab/src/lib.rs:84 CONFIRMED
- use lance_graph_dt64::dr::Frame — crates/quack-mult-lab/src/lib.rs:371 CONFIRMED
- use lance_graph_dt64::dr::Scope — crates/quack-mult-lab/src/lib.rs:371 CONFIRMED
- use lance_graph_dt64::BasisDigest — crates/quack-mult-lab/src/lib.rs:373 CONFIRMED
- use lance_graph_dt64::BindStore — crates/quack-mult-lab/src/lib.rs:373 CONFIRMED
- use lance_graph_dt64::ClassSchema — crates/quack-mult-lab/src/lib.rs:373 CONFIRMED
- use lance_graph_dt64::Extent — crates/quack-mult-lab/src/lib.rs:373 CONFIRMED
- use lance_graph_dt64::LaneRefusal — crates/quack-mult-lab/src/lib.rs:373 CONFIRMED
- use lance_graph_dt64::LaneRequest — crates/quack-mult-lab/src/lib.rs:373 CONFIRMED
- use lance_graph_dt64::RouteAt — crates/quack-mult-lab/src/lib.rs:373 CONFIRMED
- use lance_graph_dt64::SchemaRev — crates/quack-mult-lab/src/lib.rs:373 CONFIRMED
### lance-graph-mask-risc
- use lance_graph_mask_risc::Foreign — crates/quack-mult-lab/src/lib.rs:375 CONFIRMED
- use lance_graph_mask_risc::LaneRef — crates/quack-mult-lab/src/lib.rs:375 CONFIRMED
- use lance_graph_mask_risc::Out — crates/quack-mult-lab/src/lib.rs:375 CONFIRMED
- use lance_graph_mask_risc::Planes — crates/quack-mult-lab/src/lib.rs:375 CONFIRMED
- use lance_graph_mask_risc::Scratch — crates/quack-mult-lab/src/lib.rs:375 CONFIRMED
- use lance_graph_mask_risc::execute_into — crates/quack-mult-lab/src/lib.rs:375 CONFIRMED
### lance-graph-quack
- use lance_graph_quack::Agg — crates/quack-mult-lab/src/lib.rs:376 CONFIRMED
- use lance_graph_quack::Col — crates/quack-mult-lab/src/lib.rs:376 CONFIRMED
- use lance_graph_quack::Filter — crates/quack-mult-lab/src/lib.rs:376 CONFIRMED
- use lance_graph_quack::GroupAddr — crates/quack-mult-lab/src/lib.rs:376 CONFIRMED
- use lance_graph_quack::GroupAgg — crates/quack-mult-lab/src/lib.rs:376 CONFIRMED
- use lance_graph_quack::Mask — crates/quack-mult-lab/src/lib.rs:376 CONFIRMED
- use lance_graph_quack::Query — crates/quack-mult-lab/src/lib.rs:376 CONFIRMED
- use lance_graph_quack::lower — crates/quack-mult-lab/src/lib.rs:376 CONFIRMED
### lance-graph-xlog
- use lance_graph_xlog::cube::Cube — crates/quack-mult-lab/src/lib.rs:85 CONFIRMED
- use lance_graph_xlog::cube::CubeRefusal — crates/quack-mult-lab/src/lib.rs:85 CONFIRMED
- use lance_graph_xlog::cube::View — crates/quack-mult-lab/src/lib.rs:85 CONFIRMED
- use lance_graph_xlog::cube::CubeLanes — crates/quack-mult-lab/src/lib.rs:377 CONFIRMED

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
  n57["lance-graph-mask-risc"]
  n68["lance-graph-quack"]
  n82["lance-graph-xlog"]
  n94["quack-mult-lab"]
  n94 --> n46
  n94 --> n49
  n94 --> n57
  n94 --> n68
  n94 --> n82
```
