# lance-graph-intake

crate: lance-graph-intake
path: crates/lance-graph-intake
workspace: member
digest: 2b76ef91a847fff3
evidence legend: ../index.md#evidence-legend

Generated; the code is the truth. See ../index.md.

## Depends on

- dep lance-graph-contract normal — crates/lance-graph-intake/Cargo.toml:10 CONFIRMED
- dep lance-graph-dt64 normal — crates/lance-graph-intake/Cargo.toml:11 CONFIRMED
- dep lance-graph-mask-risc normal — crates/lance-graph-intake/Cargo.toml:12 CONFIRMED
- dep lance-graph-pg-row normal — crates/lance-graph-intake/Cargo.toml:14 CONFIRMED
- dep lance-graph-quack normal — crates/lance-graph-intake/Cargo.toml:13 CONFIRMED
- dep pg-parity-harness dev — crates/lance-graph-intake/Cargo.toml:17 CONFIRMED

## Depended on by

- rdep lance-graph-dt64-lance dev — crates/lance-graph-dt64-lance/Cargo.toml:47 CONFIRMED
- rdep lance-graph-enrichment normal — crates/lance-graph-enrichment/Cargo.toml:14 CONFIRMED
- rdep lance-graph-vector normal — crates/lance-graph-vector/Cargo.toml:12 CONFIRMED
- rdep lance-graph-vrl dev — crates/lance-graph-vrl/Cargo.toml:33 CONFIRMED

## Public items

- struct BoundQuery [pub] — crates/lance-graph-intake/src/bind.rs:44 CONFIRMED
- fn Table::bind [pub] — crates/lance-graph-intake/src/bind.rs:64 CONFIRMED
- fn Table::select_bound [pub] — crates/lance-graph-intake/src/bind.rs:77 CONFIRMED
- fn Table::positions_bound [pub] — crates/lance-graph-intake/src/bind.rs:98 CONFIRMED
- struct ColumnConfig [pub] — crates/lance-graph-intake/src/config.rs:22 CONFIRMED
- struct ShapeConfig [pub] — crates/lance-graph-intake/src/config.rs:30 CONFIRMED
- enum Verdict [pub] — crates/lance-graph-intake/src/config.rs:37 CONFIRMED
- struct ColumnShape [pub] — crates/lance-graph-intake/src/config.rs:50 CONFIRMED
- fn ColumnConfig::declared [pub] — crates/lance-graph-intake/src/config.rs:60 CONFIRMED
- fn merge [pub] — crates/lance-graph-intake/src/config.rs:96 CONFIRMED
- struct Shape [pub] — crates/lance-graph-intake/src/config.rs:128 CONFIRMED
- fn Shape::build [pub] — crates/lance-graph-intake/src/config.rs:135 CONFIRMED
- fn Shape::key_column [pub] — crates/lance-graph-intake/src/config.rs:201 CONFIRMED
- struct Detected [pub] — crates/lance-graph-intake/src/detect.rs:24 CONFIRMED
- fn parse_int [pub(crate)] — crates/lance-graph-intake/src/detect.rs:72 CONFIRMED
- fn parse_epoch_days [pub] — crates/lance-graph-intake/src/detect.rs:119 CONFIRMED
- fn parse_epoch_seconds [pub] — crates/lance-graph-intake/src/detect.rs:132 CONFIRMED
- fn detections [pub] — crates/lance-graph-intake/src/detect.rs:161 CONFIRMED
- fn detect_column [pub] — crates/lance-graph-intake/src/detect.rs:166 CONFIRMED
- fn detect_key [pub] — crates/lance-graph-intake/src/detect.rs:238 CONFIRMED
- mod config [pub] — crates/lance-graph-intake/src/lib.rs:41 CONFIRMED
- mod detect [pub] — crates/lance-graph-intake/src/lib.rs:42 CONFIRMED
- mod pg [pub] — crates/lance-graph-intake/src/lib.rs:43 CONFIRMED
- enum IntakeRefusal [pub] — crates/lance-graph-intake/src/lib.rs:80 CONFIRMED
- enum Datum [pub] — crates/lance-graph-intake/src/lib.rs:181 CONFIRMED
- struct Owner [pub] — crates/lance-graph-intake/src/lib.rs:295 CONFIRMED
- struct IntakeView [pub] — crates/lance-graph-intake/src/lib.rs:447 CONFIRMED
- struct AppendReport [pub] — crates/lance-graph-intake/src/lib.rs:498 CONFIRMED
- struct SelectionRef [pub] — crates/lance-graph-intake/src/lib.rs:515 CONFIRMED
- fn SelectionRef::len [pub] — crates/lance-graph-intake/src/lib.rs:523 CONFIRMED
- fn SelectionRef::is_empty [pub] — crates/lance-graph-intake/src/lib.rs:527 CONFIRMED
- struct TableWitness [pub] — crates/lance-graph-intake/src/lib.rs:533 CONFIRMED
- struct Table [pub] — crates/lance-graph-intake/src/lib.rs:543 CONFIRMED
- struct SourceProfile [pub] — crates/lance-graph-intake/src/lib.rs:572 CONFIRMED
- fn SourceProfile::new [pub] — crates/lance-graph-intake/src/lib.rs:585 CONFIRMED
- fn SourceProfile::class [pub] — crates/lance-graph-intake/src/lib.rs:635 CONFIRMED
- fn SourceProfile::fields [pub] — crates/lance-graph-intake/src/lib.rs:640 CONFIRMED
- fn SourceProfile::config [pub] — crates/lance-graph-intake/src/lib.rs:648 CONFIRMED
- fn Table::from_rows [pub] — crates/lance-graph-intake/src/lib.rs:656 CONFIRMED
- fn Table::from_rows_in [pub] — crates/lance-graph-intake/src/lib.rs:685 CONFIRMED
- fn Table::shape [pub] — crates/lance-graph-intake/src/lib.rs:787 CONFIRMED
- fn Table::name [pub] — crates/lance-graph-intake/src/lib.rs:791 CONFIRMED
- fn Table::len [pub] — crates/lance-graph-intake/src/lib.rs:796 CONFIRMED
- fn Table::is_empty [pub] — crates/lance-graph-intake/src/lib.rs:804 CONFIRMED
- fn Table::rows_written [pub] — crates/lance-graph-intake/src/lib.rs:811 CONFIRMED
- fn Table::predicate_runs [pub] — crates/lance-graph-intake/src/lib.rs:818 CONFIRMED
- fn Table::validity_folds [pub] — crates/lance-graph-intake/src/lib.rs:826 CONFIRMED
- fn Table::witness [pub] — crates/lance-graph-intake/src/lib.rs:835 CONFIRMED
- fn Table::frame [pub] — crates/lance-graph-intake/src/lib.rs:848 CONFIRMED
- fn Table::code_key_at [pub] — crates/lance-graph-intake/src/lib.rs:855 CONFIRMED
- fn Table::code_for [pub] — crates/lance-graph-intake/src/lib.rs:871 CONFIRMED
- fn Table::literal_code [pub(crate)] — crates/lance-graph-intake/src/lib.rs:884 CONFIRMED
- fn Table::code_key [pub] — crates/lance-graph-intake/src/lib.rs:896 CONFIRMED
- fn Table::select_all [pub] — crates/lance-graph-intake/src/lib.rs:967 CONFIRMED
- fn Table::select_where [pub] — crates/lance-graph-intake/src/lib.rs:976 CONFIRMED
- fn Table::count_where [pub] — crates/lance-graph-intake/src/lib.rs:989 CONFIRMED
- fn Table::live_positions_for_keys [pub] — crates/lance-graph-intake/src/lib.rs:1100 CONFIRMED
- fn Table::live_positions_or [pub] — crates/lance-graph-intake/src/lib.rs:1114 CONFIRMED
- fn Table::rows_for_keys [pub] — crates/lance-graph-intake/src/lib.rs:1130 CONFIRMED
- fn Table::select_ref [pub] — crates/lance-graph-intake/src/lib.rs:1177 CONFIRMED
- fn Table::select_keys_ref [pub] — crates/lance-graph-intake/src/lib.rs:1194 CONFIRMED
- fn Table::rows_of [pub] — crates/lance-graph-intake/src/lib.rs:1215 CONFIRMED
- fn Table::count_of [pub] — crates/lance-graph-intake/src/lib.rs:1223 CONFIRMED
- fn Table::delete_key [pub] — crates/lance-graph-intake/src/lib.rs:1257 CONFIRMED
- fn Table::left_join [pub] — crates/lance-graph-intake/src/lib.rs:1269 CONFIRMED
- fn Table::observe [pub] — crates/lance-graph-intake/src/lib.rs:1347 CONFIRMED
- fn Table::key_name [pub] — crates/lance-graph-intake/src/lib.rs:1380 CONFIRMED
- fn Table::append [pub] — crates/lance-graph-intake/src/lib.rs:1393 CONFIRMED
- fn Table::append_values [pub] — crates/lance-graph-intake/src/lib.rs:1405 CONFIRMED
- fn Table::check_values [pub] — crates/lance-graph-intake/src/lib.rs:1424 CONFIRMED
- fn write_selection [pub] — crates/lance-graph-intake/src/pg.rs:25 CONFIRMED

## Imports from in-scope crates

### lance-graph-contract
- use lance_graph_contract::pg_row::AbsentAs — crates/lance-graph-intake/src/bind.rs:29 CONFIRMED
- use lance_graph_contract::pg_row::LaneEncoding — crates/lance-graph-intake/src/bind.rs:29 CONFIRMED
- use lance_graph_contract::pg_row::AbsentAs — crates/lance-graph-intake/src/config.rs:15 CONFIRMED
- use lance_graph_contract::pg_row::LaneEncoding — crates/lance-graph-intake/src/config.rs:15 CONFIRMED
- use lance_graph_contract::pg_row::PgColumn — crates/lance-graph-intake/src/config.rs:15 CONFIRMED
- use lance_graph_contract::pg_row::PgType — crates/lance-graph-intake/src/config.rs:15 CONFIRMED
- use lance_graph_contract::pg_row::PgTypeRefusal — crates/lance-graph-intake/src/config.rs:15 CONFIRMED
- use lance_graph_contract::pg_row::AbsentAs — crates/lance-graph-intake/src/detect.rs:20 CONFIRMED
- use lance_graph_contract::pg_row::LaneEncoding — crates/lance-graph-intake/src/detect.rs:20 CONFIRMED
- use lance_graph_contract::pg_row::PgColumn — crates/lance-graph-intake/src/detect.rs:20 CONFIRMED
- use lance_graph_contract::pg_row::PgType — crates/lance-graph-intake/src/detect.rs:20 CONFIRMED
- use lance_graph_contract::pg_row::Written cfg=test — crates/lance-graph-intake/src/detect.rs:249 CONFIRMED
- use lance_graph_contract::pg_row::write_cell cfg=test — crates/lance-graph-intake/src/detect.rs:249 CONFIRMED
- use lance_graph_contract::class_view::ClassId — crates/lance-graph-intake/src/lib.rs:51 CONFIRMED
- use lance_graph_contract::class_view::ClassView — crates/lance-graph-intake/src/lib.rs:51 CONFIRMED
- use lance_graph_contract::class_view::WideFieldMask — crates/lance-graph-intake/src/lib.rs:51 CONFIRMED
- use lance_graph_contract::ontology::DisplayTemplate — crates/lance-graph-intake/src/lib.rs:52 CONFIRMED
- use lance_graph_contract::ontology::FieldRef — crates/lance-graph-intake/src/lib.rs:52 CONFIRMED
- use lance_graph_contract::pg_row::AbsentAs — crates/lance-graph-intake/src/lib.rs:54 CONFIRMED
- use lance_graph_contract::pg_row::CodeText — crates/lance-graph-intake/src/lib.rs:54 CONFIRMED
- use lance_graph_contract::pg_row::LaneEncoding — crates/lance-graph-intake/src/lib.rs:54 CONFIRMED
- use lance_graph_contract::pg_row::PgColumn — crates/lance-graph-intake/src/lib.rs:54 CONFIRMED
- use lance_graph_contract::pg_row::PgType — crates/lance-graph-intake/src/lib.rs:54 CONFIRMED
- use lance_graph_contract::pg_row::PgTypeRefusal — crates/lance-graph-intake/src/lib.rs:54 CONFIRMED
### lance-graph-dt64
- use lance_graph_dt64::dr::Frame — crates/lance-graph-intake/src/bind.rs:30 CONFIRMED
- use lance_graph_dt64::dr::CodeSpaceId — crates/lance-graph-intake/src/lib.rs:57 CONFIRMED
- use lance_graph_dt64::dr::CodeTable — crates/lance-graph-intake/src/lib.rs:57 CONFIRMED
- use lance_graph_dt64::dr::Frame — crates/lance-graph-intake/src/lib.rs:57 CONFIRMED
- use lance_graph_dt64::dr::FrameStore — crates/lance-graph-intake/src/lib.rs:57 CONFIRMED
- use lance_graph_dt64::dr::KeptId — crates/lance-graph-intake/src/lib.rs:57 CONFIRMED
- use lance_graph_dt64::dr::LocalMap — crates/lance-graph-intake/src/lib.rs:57 CONFIRMED
- use lance_graph_dt64::dr::LocateRefusal — crates/lance-graph-intake/src/lib.rs:57 CONFIRMED
- use lance_graph_dt64::dr::MapTable — crates/lance-graph-intake/src/lib.rs:57 CONFIRMED
- use lance_graph_dt64::dr::Scope — crates/lance-graph-intake/src/lib.rs:57 CONFIRMED
- use lance_graph_dt64::dr::TileId — crates/lance-graph-intake/src/lib.rs:58 CONFIRMED
- use lance_graph_dt64::dr::ValueKey — crates/lance-graph-intake/src/lib.rs:58 CONFIRMED
- use lance_graph_dt64::dr::Width — crates/lance-graph-intake/src/lib.rs:58 CONFIRMED
- use lance_graph_dt64::BasisDigest — crates/lance-graph-intake/src/lib.rs:61 CONFIRMED
- use lance_graph_dt64::BindStore — crates/lance-graph-intake/src/lib.rs:61 CONFIRMED
- use lance_graph_dt64::ClassSchema — crates/lance-graph-intake/src/lib.rs:61 CONFIRMED
- use lance_graph_dt64::CoordSpace — crates/lance-graph-intake/src/lib.rs:61 CONFIRMED
- use lance_graph_dt64::Extent — crates/lance-graph-intake/src/lib.rs:61 CONFIRMED
- use lance_graph_dt64::LaneAddr — crates/lance-graph-intake/src/lib.rs:61 CONFIRMED
- use lance_graph_dt64::LaneBinding — crates/lance-graph-intake/src/lib.rs:61 CONFIRMED
- use lance_graph_dt64::LaneRefusal — crates/lance-graph-intake/src/lib.rs:61 CONFIRMED
- use lance_graph_dt64::LaneRequest — crates/lance-graph-intake/src/lib.rs:62 CONFIRMED
- use lance_graph_dt64::LaneSource — crates/lance-graph-intake/src/lib.rs:62 CONFIRMED
- use lance_graph_dt64::PresenceSource — crates/lance-graph-intake/src/lib.rs:62 CONFIRMED
- use lance_graph_dt64::RouteAt — crates/lance-graph-intake/src/lib.rs:62 CONFIRMED
- use lance_graph_dt64::SchemaRev — crates/lance-graph-intake/src/lib.rs:62 CONFIRMED
- use lance_graph_dt64::SelAddr — crates/lance-graph-intake/src/lib.rs:62 CONFIRMED
- use lance_graph_dt64::SelectionSource — crates/lance-graph-intake/src/lib.rs:62 CONFIRMED
### lance-graph-mask-risc
- use lance_graph_mask_risc::LaneRef — crates/lance-graph-intake/src/lib.rs:46 CONFIRMED
### lance-graph-pg-row
- use lance_graph_pg_row::BOUND_LIVE — crates/lance-graph-intake/src/bind.rs:31 CONFIRMED
- use lance_graph_pg_row::bound_validity — crates/lance-graph-intake/src/bind.rs:31 CONFIRMED
- use lance_graph_pg_row::BagSide — crates/lance-graph-intake/src/lib.rs:64 CONFIRMED
- use lance_graph_pg_row::ColumnSpec — crates/lance-graph-intake/src/lib.rs:64 CONFIRMED
- use lance_graph_pg_row::LiveSource — crates/lance-graph-intake/src/lib.rs:64 CONFIRMED
- use lance_graph_pg_row::PgRowRefusal — crates/lance-graph-intake/src/lib.rs:64 CONFIRMED
- use lance_graph_pg_row::PgRows — crates/lance-graph-intake/src/lib.rs:64 CONFIRMED
- use lance_graph_pg_row::Reader — crates/lance-graph-intake/src/lib.rs:64 CONFIRMED
- use lance_graph_pg_row::read_bag — crates/lance-graph-intake/src/lib.rs:64 CONFIRMED
- pub-use lance_graph_pg_row::sink::CellSink — crates/lance-graph-intake/src/pg.rs:11 CONFIRMED
- pub-use lance_graph_pg_row::sink::CollectRows — crates/lance-graph-intake/src/pg.rs:11 CONFIRMED
- pub-use lance_graph_pg_row::sink::CopyText — crates/lance-graph-intake/src/pg.rs:11 CONFIRMED
- use lance_graph_pg_row::Reader — crates/lance-graph-intake/src/pg.rs:12 CONFIRMED
### lance-graph-quack
- use lance_graph_quack::bind::BindError — crates/lance-graph-intake/src/bind.rs:33 CONFIRMED
- use lance_graph_quack::bind::Binder — crates/lance-graph-intake/src/bind.rs:33 CONFIRMED
- use lance_graph_quack::bind::BoundField — crates/lance-graph-intake/src/bind.rs:33 CONFIRMED
- use lance_graph_quack::bind::CodeWitness — crates/lance-graph-intake/src/bind.rs:33 CONFIRMED
- use lance_graph_quack::bind::Draft — crates/lance-graph-intake/src/bind.rs:33 CONFIRMED
- use lance_graph_quack::bind::FieldKind — crates/lance-graph-intake/src/bind.rs:33 CONFIRMED
- use lance_graph_quack::bind::Pattern — crates/lance-graph-intake/src/bind.rs:33 CONFIRMED
- use lance_graph_quack::bind::TableId — crates/lance-graph-intake/src/bind.rs:33 CONFIRMED
- use lance_graph_quack::bind::TypedQuery — crates/lance-graph-intake/src/bind.rs:33 CONFIRMED
- use lance_graph_quack::Col — crates/lance-graph-intake/src/bind.rs:35 CONFIRMED
- use lance_graph_quack::Mask — crates/lance-graph-intake/src/bind.rs:35 CONFIRMED
- use lance_graph_quack::bind::table cfg=test — crates/lance-graph-intake/src/bind.rs:191 CONFIRMED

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
  n51["lance-graph-enrichment"]
  n55["lance-graph-intake"]
  n57["lance-graph-mask-risc"]
  n65["lance-graph-pg-row"]
  n68["lance-graph-quack"]
  n80["lance-graph-vector"]
  n51 --> n55
  n55 --> n46
  n55 --> n49
  n55 --> n57
  n55 --> n65
  n55 --> n68
  n80 --> n55
```
