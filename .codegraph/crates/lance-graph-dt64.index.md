# lance-graph-dt64

crate: lance-graph-dt64
path: crates/lance-graph-dt64
workspace: member
digest: 4177237e4756e186
evidence legend: ../index.md#evidence-legend

Generated; the code is the truth. See ../index.md.

## Depends on

- dep lance-graph-contract normal — crates/lance-graph-dt64/Cargo.toml:11 CONFIRMED

## Depended on by

- rdep cg-beh-probe normal — crates/cg-beh-probe/Cargo.toml:22 CONFIRMED
- rdep cognitive-polyfill-probe normal — crates/cognitive-polyfill-probe/Cargo.toml:15 CONFIRMED
- rdep dr-isa-stream-lab normal — crates/dr-isa-stream-lab/Cargo.toml:19 CONFIRMED
- rdep dr256-ternlog-lab normal — crates/dr256-ternlog-lab/Cargo.toml:11 CONFIRMED
- rdep drisa-register-probe normal — crates/drisa-register-probe/Cargo.toml:20 CONFIRMED
- rdep dt64-admission-probe normal — crates/dt64-admission-probe/Cargo.toml:19 CONFIRMED
- rdep dt64-hotplug-probe normal — crates/dt64-hotplug-probe/Cargo.toml:20 CONFIRMED
- rdep foundry-parity-lab normal — crates/foundry-parity-lab/Cargo.toml:23 CONFIRMED
- rdep grammar-constraints-probe normal — crates/grammar-constraints-probe/Cargo.toml:15 CONFIRMED
- rdep hidden-state-twins-probe normal — crates/hidden-state-twins-probe/Cargo.toml:15 CONFIRMED
- rdep lance-graph-benches normal — crates/lance-graph-benches/Cargo.toml:31 CONFIRMED
- rdep lance-graph-codegraph normal — crates/lance-graph-codegraph/Cargo.toml:14 CONFIRMED
- rdep lance-graph-dir-sim dev — crates/lance-graph-dir-sim/Cargo.toml:66 CONFIRMED
- rdep lance-graph-dir-sim normal optional — crates/lance-graph-dir-sim/Cargo.toml:44 CONFIRMED
- rdep lance-graph-dt64-lance normal — crates/lance-graph-dt64-lance/Cargo.toml:27 CONFIRMED
- rdep lance-graph-enrichment normal — crates/lance-graph-enrichment/Cargo.toml:13 CONFIRMED
- rdep lance-graph-intake normal — crates/lance-graph-intake/Cargo.toml:11 CONFIRMED
- rdep lance-graph-mailbox-lanes normal — crates/lance-graph-mailbox-lanes/Cargo.toml:12 CONFIRMED
- rdep lance-graph-pg-row normal — crates/lance-graph-pg-row/Cargo.toml:11 CONFIRMED
- rdep lance-graph-r2il normal — crates/lance-graph-r2il/Cargo.toml:30 CONFIRMED
- rdep lance-graph-rbac dev — crates/lance-graph-rbac/Cargo.toml:14 CONFIRMED
- rdep lance-graph-report normal — crates/lance-graph-report/Cargo.toml:21 CONFIRMED
- rdep lance-graph-vector dev — crates/lance-graph-vector/Cargo.toml:22 CONFIRMED
- rdep lance-graph-vrl normal — crates/lance-graph-vrl/Cargo.toml:15 CONFIRMED
- rdep lance-graph-xlog normal — crates/lance-graph-xlog/Cargo.toml:14 CONFIRMED
- rdep ogar-behavior-probe normal — crates/ogar-behavior-probe/Cargo.toml:22 CONFIRMED
- rdep pm-tile-fold-probe normal — crates/pm-tile-fold-probe/Cargo.toml:20 CONFIRMED
- rdep quack-boundary-lab normal — crates/quack-boundary-lab/Cargo.toml:11 CONFIRMED
- rdep soa64-u64-lab normal — crates/soa64-u64-lab/Cargo.toml:17 CONFIRMED
- rdep virtual-address-lab normal — crates/virtual-address-lab/Cargo.toml:11 CONFIRMED

## Public items

- enum Width [pub] — crates/lance-graph-dt64/src/dr.rs:35 CONFIRMED
- fn Width::positions [pub] — crates/lance-graph-dt64/src/dr.rs:41 CONFIRMED
- struct Axis [pub] — crates/lance-graph-dt64/src/dr.rs:51 CONFIRMED
- fn Axis::new [pub] — crates/lance-graph-dt64/src/dr.rs:57 CONFIRMED
- fn Axis::reserved [pub] — crates/lance-graph-dt64/src/dr.rs:62 CONFIRMED
- fn Axis::for_survivors [pub] — crates/lance-graph-dt64/src/dr.rs:72 CONFIRMED
- fn Axis::tile_of [pub] — crates/lance-graph-dt64/src/dr.rs:89 CONFIRMED
- struct Extent [pub] — crates/lance-graph-dt64/src/dr.rs:100 CONFIRMED
- const Extent::DR64_CUBE [pub] — crates/lance-graph-dt64/src/dr.rs:109 CONFIRMED
- const Extent::DR256_SQ_X64 [pub] — crates/lance-graph-dt64/src/dr.rs:116 CONFIRMED
- const Extent::DR256_GLOBAL_X64 [pub] — crates/lance-graph-dt64/src/dr.rs:124 CONFIRMED
- fn Extent::reserved_cells [pub] — crates/lance-graph-dt64/src/dr.rs:131 CONFIRMED
- fn Extent::tile_bytes [pub] — crates/lance-graph-dt64/src/dr.rs:138 CONFIRMED
- struct Claim [pub] — crates/lance-graph-dt64/src/dr.rs:145 CONFIRMED
- const MAX_RESERVED [pub] — crates/lance-graph-dt64/src/dr.rs:154 CONFIRMED
- struct RouteVersion [pub] — crates/lance-graph-dt64/src/dr.rs:159 CONFIRMED
- struct VersionClock [pub] — crates/lance-graph-dt64/src/dr.rs:170 CONFIRMED
- fn VersionClock::new [pub] — crates/lance-graph-dt64/src/dr.rs:173 CONFIRMED
- fn VersionClock::current [pub] — crates/lance-graph-dt64/src/dr.rs:178 CONFIRMED
- fn VersionClock::tick [pub] — crates/lance-graph-dt64/src/dr.rs:183 CONFIRMED
- fn VersionClock::fork [pub] — crates/lance-graph-dt64/src/dr.rs:188 CONFIRMED
- enum RouteRefusal [pub] — crates/lance-graph-dt64/src/dr.rs:195 CONFIRMED
- struct RouteLog [pub] — crates/lance-graph-dt64/src/dr.rs:213 CONFIRMED
- fn RouteLog::new [pub] — crates/lance-graph-dt64/src/dr.rs:232 CONFIRMED
- fn RouteLog::with_clock [pub] — crates/lance-graph-dt64/src/dr.rs:238 CONFIRMED
- fn RouteLog::clock [pub] — crates/lance-graph-dt64/src/dr.rs:246 CONFIRMED
- fn RouteLog::current_version [pub] — crates/lance-graph-dt64/src/dr.rs:251 CONFIRMED
- fn RouteLog::route [pub] — crates/lance-graph-dt64/src/dr.rs:258 CONFIRMED
- fn RouteLog::check [pub] — crates/lance-graph-dt64/src/dr.rs:271 CONFIRMED
- fn RouteLog::retract [pub] — crates/lance-graph-dt64/src/dr.rs:284 CONFIRMED
- fn RouteLog::routed_at [pub] — crates/lance-graph-dt64/src/dr.rs:299 CONFIRMED
- fn RouteLog::claimed [pub] — crates/lance-graph-dt64/src/dr.rs:322 CONFIRMED
- enum AxisKind [pub] — crates/lance-graph-dt64/src/dr.rs:343 CONFIRMED
- struct ClassAxis [pub] — crates/lance-graph-dt64/src/dr.rs:352 CONFIRMED
- struct FrameRevisions [pub] — crates/lance-graph-dt64/src/dr.rs:360 CONFIRMED
- enum FrameRefusal [pub] — crates/lance-graph-dt64/src/dr.rs:368 CONFIRMED
- struct FrameStore [pub] — crates/lance-graph-dt64/src/dr.rs:382 CONFIRMED
- fn FrameStore::new [pub] — crates/lance-graph-dt64/src/dr.rs:391 CONFIRMED
- fn FrameStore::with_clock [pub] — crates/lance-graph-dt64/src/dr.rs:396 CONFIRMED
- fn FrameStore::seal [pub] — crates/lance-graph-dt64/src/dr.rs:417 CONFIRMED
- fn FrameStore::advance [pub] — crates/lance-graph-dt64/src/dr.rs:429 CONFIRMED
- fn FrameStore::issued [pub] — crates/lance-graph-dt64/src/dr.rs:444 CONFIRMED
- fn FrameStore::revisions [pub] — crates/lance-graph-dt64/src/dr.rs:451 CONFIRMED
- fn FrameStore::same_store [pub(crate)] — crates/lance-graph-dt64/src/dr.rs:458 CONFIRMED
- fn FrameStore::check [pub] — crates/lance-graph-dt64/src/dr.rs:465 CONFIRMED
- struct Frame [pub] — crates/lance-graph-dt64/src/dr.rs:489 CONFIRMED
- fn Frame::version [pub] — crates/lance-graph-dt64/src/dr.rs:498 CONFIRMED
- fn Frame::revisions [pub] — crates/lance-graph-dt64/src/dr.rs:503 CONFIRMED
- fn Frame::same_issue [pub] — crates/lance-graph-dt64/src/dr.rs:508 CONFIRMED
- struct Focus [pub] — crates/lance-graph-dt64/src/dr.rs:516 CONFIRMED
- struct Scope [pub] — crates/lance-graph-dt64/src/dr.rs:523 CONFIRMED
- struct Guards [pub] — crates/lance-graph-dt64/src/dr.rs:529 CONFIRMED
- enum GuardRefusal [pub] — crates/lance-graph-dt64/src/dr.rs:537 CONFIRMED
- fn Guards::check [pub] — crates/lance-graph-dt64/src/dr.rs:546 CONFIRMED
- enum MapRefusal [pub] — crates/lance-graph-dt64/src/dr.rs:560 CONFIRMED
- struct LocalMap [pub] — crates/lance-graph-dt64/src/dr.rs:576 CONFIRMED
- fn LocalMap::prepare [pub] — crates/lance-graph-dt64/src/dr.rs:589 CONFIRMED
- fn LocalMap::view [pub] — crates/lance-graph-dt64/src/dr.rs:613 CONFIRMED
- fn LocalMap::width [pub] — crates/lance-graph-dt64/src/dr.rs:620 CONFIRMED
- fn LocalMap::local [pub] — crates/lance-graph-dt64/src/dr.rs:625 CONFIRMED
- fn LocalMap::global [pub] — crates/lance-graph-dt64/src/dr.rs:634 CONFIRMED
- fn LocalMap::len [pub] — crates/lance-graph-dt64/src/dr.rs:638 CONFIRMED
- fn LocalMap::is_empty [pub] — crates/lance-graph-dt64/src/dr.rs:642 CONFIRMED
- fn LocalMap::lookups [pub] — crates/lance-graph-dt64/src/dr.rs:647 CONFIRMED
- fn LocalMap::digest [pub] — crates/lance-graph-dt64/src/dr.rs:655 CONFIRMED
- type TileId [pub] — crates/lance-graph-dt64/src/dr.rs:673 CONFIRMED
- enum AdvanceRefusal [pub] — crates/lance-graph-dt64/src/dr.rs:677 CONFIRMED
- enum MapRead [pub] — crates/lance-graph-dt64/src/dr.rs:692 CONFIRMED
- struct TileMap [pub] — crates/lance-graph-dt64/src/dr.rs:766 CONFIRMED
- fn TileMap<'t>::width [pub] — crates/lance-graph-dt64/src/dr.rs:772 CONFIRMED
- fn TileMap<'t>::len [pub] — crates/lance-graph-dt64/src/dr.rs:776 CONFIRMED
- fn TileMap<'t>::is_empty [pub] — crates/lance-graph-dt64/src/dr.rs:780 CONFIRMED
- fn TileMap<'t>::local [pub] — crates/lance-graph-dt64/src/dr.rs:786 CONFIRMED
- fn TileMap<'t>::global [pub] — crates/lance-graph-dt64/src/dr.rs:796 CONFIRMED
- fn TileMap<'t>::globals [pub] — crates/lance-graph-dt64/src/dr.rs:805 CONFIRMED
- fn TileMap<'t>::lookups [pub] — crates/lance-graph-dt64/src/dr.rs:810 CONFIRMED
- fn TileMap<'t>::digest [pub] — crates/lance-graph-dt64/src/dr.rs:815 CONFIRMED
- fn TileMap<'t>::extends [pub] — crates/lance-graph-dt64/src/dr.rs:821 CONFIRMED
- struct MapDiagnostic [pub] — crates/lance-graph-dt64/src/dr.rs:834 CONFIRMED
- fn MapDiagnostic<'_>::width [pub] — crates/lance-graph-dt64/src/dr.rs:837 CONFIRMED
- fn MapDiagnostic<'_>::len [pub] — crates/lance-graph-dt64/src/dr.rs:841 CONFIRMED
- fn MapDiagnostic<'_>::is_empty [pub] — crates/lance-graph-dt64/src/dr.rs:845 CONFIRMED
- fn MapDiagnostic<'_>::local [pub] — crates/lance-graph-dt64/src/dr.rs:849 CONFIRMED
- fn MapDiagnostic<'_>::global [pub] — crates/lance-graph-dt64/src/dr.rs:853 CONFIRMED
- fn MapDiagnostic<'_>::digest [pub] — crates/lance-graph-dt64/src/dr.rs:857 CONFIRMED
- struct MapTable [pub] — crates/lance-graph-dt64/src/dr.rs:874 CONFIRMED
- struct KeptId [pub] — crates/lance-graph-dt64/src/dr.rs:896 CONFIRMED
- enum KeepRefusal [pub] — crates/lance-graph-dt64/src/dr.rs:900 CONFIRMED
- fn MapTable::new [pub] — crates/lance-graph-dt64/src/dr.rs:921 CONFIRMED
- fn MapTable::with_clock [pub] — crates/lance-graph-dt64/src/dr.rs:927 CONFIRMED
- fn MapTable::with_clock_at [pub] — crates/lance-graph-dt64/src/dr.rs:948 CONFIRMED
- fn MapTable::clock [pub] — crates/lance-graph-dt64/src/dr.rs:979 CONFIRMED
- fn MapTable::current_version [pub] — crates/lance-graph-dt64/src/dr.rs:984 CONFIRMED
- fn MapTable::advance [pub] — crates/lance-graph-dt64/src/dr.rs:1024 CONFIRMED
- fn MapTable::claim [pub] — crates/lance-graph-dt64/src/dr.rs:1039 CONFIRMED
- fn MapTable::advance_at [pub] — crates/lance-graph-dt64/src/dr.rs:1051 CONFIRMED
- fn MapTable::seal [pub] — crates/lance-graph-dt64/src/dr.rs:1109 CONFIRMED
- fn MapTable::revisions [pub] — crates/lance-graph-dt64/src/dr.rs:1113 CONFIRMED
- fn MapTable::frames [pub] — crates/lance-graph-dt64/src/dr.rs:1123 CONFIRMED
- fn MapTable::keep [pub] — crates/lance-graph-dt64/src/dr.rs:1138 CONFIRMED
- fn MapTable::kept [pub] — crates/lance-graph-dt64/src/dr.rs:1160 CONFIRMED
- fn MapTable::kept_under [pub] — crates/lance-graph-dt64/src/dr.rs:1179 CONFIRMED
- fn MapTable::advance_codes [pub] — crates/lance-graph-dt64/src/dr.rs:1213 CONFIRMED
- fn MapTable::map [pub] — crates/lance-graph-dt64/src/dr.rs:1226 CONFIRMED
- fn MapTable::diagnose_at [pub] — crates/lance-graph-dt64/src/dr.rs:1244 CONFIRMED
- fn MapTable::generation_count [pub] — crates/lance-graph-dt64/src/dr.rs:1268 CONFIRMED
- fn MapTable::event_count [pub] — crates/lance-graph-dt64/src/dr.rs:1273 CONFIRMED
- fn MapTable::locate [pub] — crates/lance-graph-dt64/src/dr.rs:1282 CONFIRMED
- enum LocateRefusal [pub] — crates/lance-graph-dt64/src/dr.rs:1307 CONFIRMED
- fn LocalMap::extends [pub] — crates/lance-graph-dt64/src/dr.rs:1324 CONFIRMED
- fn address [pub] — crates/lance-graph-dt64/src/dr.rs:1334 CONFIRMED
- fn coordinates [pub] — crates/lance-graph-dt64/src/dr.rs:1344 CONFIRMED
- fn rotate_yz [pub] — crates/lance-graph-dt64/src/dr.rs:1355 CONFIRMED
- struct ValueKey [pub] — crates/lance-graph-dt64/src/dr.rs:1366 CONFIRMED
- struct CodeSpaceId [pub] — crates/lance-graph-dt64/src/dr.rs:1372 CONFIRMED
- enum CodeRead [pub] — crates/lance-graph-dt64/src/dr.rs:1379 CONFIRMED
- struct CodeTable [pub] — crates/lance-graph-dt64/src/dr.rs:1416 CONFIRMED
- fn CodeTable<C>::new [pub] — crates/lance-graph-dt64/src/dr.rs:1423 CONFIRMED
- fn CodeTable<C>::advance [pub] — crates/lance-graph-dt64/src/dr.rs:1440 CONFIRMED
- fn CodeTable<C>::key [pub] — crates/lance-graph-dt64/src/dr.rs:1485 CONFIRMED
- fn CodeTable<C>::code [pub] — crates/lance-graph-dt64/src/dr.rs:1498 CONFIRMED
- enum PairDir [pub] — crates/lance-graph-dt64/src/dr/pair.rs:26 CONFIRMED
- enum PairRefusal [pub] — crates/lance-graph-dt64/src/dr/pair.rs:35 CONFIRMED
- struct PairPlane [pub] — crates/lance-graph-dt64/src/dr/pair.rs:50 CONFIRMED
- fn PairPlane::new [pub] — crates/lance-graph-dt64/src/dr/pair.rs:65 CONFIRMED
- fn PairPlane::frame [pub] — crates/lance-graph-dt64/src/dr/pair.rs:81 CONFIRMED
- fn PairPlane::src [pub] — crates/lance-graph-dt64/src/dr/pair.rs:85 CONFIRMED
- fn PairPlane::dst [pub] — crates/lance-graph-dt64/src/dr/pair.rs:89 CONFIRMED
- fn PairPlane::len [pub] — crates/lance-graph-dt64/src/dr/pair.rs:94 CONFIRMED
- fn PairPlane::is_empty [pub] — crates/lance-graph-dt64/src/dr/pair.rs:98 CONFIRMED
- fn PairPlane::words_per_row [pub] — crates/lance-graph-dt64/src/dr/pair.rs:103 CONFIRMED
- fn PairPlane::rows_in [pub] — crates/lance-graph-dt64/src/dr/pair.rs:111 CONFIRMED
- fn PairPlane::insert [pub] — crates/lance-graph-dt64/src/dr/pair.rs:135 CONFIRMED
- fn PairPlane::remove [pub] — crates/lance-graph-dt64/src/dr/pair.rs:148 CONFIRMED
- fn PairPlane::contains [pub] — crates/lance-graph-dt64/src/dr/pair.rs:161 CONFIRMED
- fn PairPlane::row [pub] — crates/lance-graph-dt64/src/dr/pair.rs:176 CONFIRMED
- fn PairPlane::rows [pub] — crates/lance-graph-dt64/src/dr/pair.rs:196 CONFIRMED
- struct CoordSpace [pub] — crates/lance-graph-dt64/src/lane.rs:31 CONFIRMED
- struct LaneAddr [pub] — crates/lance-graph-dt64/src/lane.rs:39 CONFIRMED
- trait LaneSource [pub] — crates/lance-graph-dt64/src/lane.rs:54 CONFIRMED
- struct SelAddr [pub] — crates/lance-graph-dt64/src/lane.rs:88 CONFIRMED
- trait SelectionSource [pub] — crates/lance-graph-dt64/src/lane.rs:113 CONFIRMED
- trait PresenceSource [pub] — crates/lance-graph-dt64/src/lane.rs:140 CONFIRMED
- struct RouteAt [pub] — crates/lance-graph-dt64/src/lane.rs:146 CONFIRMED
- struct LaneRequest [pub] — crates/lance-graph-dt64/src/lane.rs:153 CONFIRMED
- enum LaneRefusal [pub] — crates/lance-graph-dt64/src/lane.rs:166 CONFIRMED
- struct LawId [pub] — crates/lance-graph-dt64/src/lane.rs:238 CONFIRMED
- struct LawLane [pub] — crates/lance-graph-dt64/src/lane.rs:244 CONFIRMED
- struct LaneBinding [pub] — crates/lance-graph-dt64/src/lane.rs:259 CONFIRMED
- fn BindStore::bind_lanes [pub] — crates/lance-graph-dt64/src/lane.rs:284 CONFIRMED
- fn LaneBinding::class [pub] — crates/lance-graph-dt64/src/lane.rs:383 CONFIRMED
- fn LaneBinding::rev [pub] — crates/lance-graph-dt64/src/lane.rs:387 CONFIRMED
- fn LaneBinding::route [pub] — crates/lance-graph-dt64/src/lane.rs:391 CONFIRMED
- fn LaneBinding::keep_in [pub] — crates/lance-graph-dt64/src/lane.rs:399 CONFIRMED
- fn LaneBinding::frame [pub] — crates/lance-graph-dt64/src/lane.rs:404 CONFIRMED
- fn LaneBinding::selection [pub] — crates/lance-graph-dt64/src/lane.rs:408 CONFIRMED
- fn LaneBinding::fields [pub] — crates/lance-graph-dt64/src/lane.rs:413 CONFIRMED
- fn LaneBinding::addr [pub] — crates/lance-graph-dt64/src/lane.rs:418 CONFIRMED
- fn LaneBinding::check [pub] — crates/lance-graph-dt64/src/lane.rs:434 CONFIRMED
- fn LaneBinding::lane [pub] — crates/lance-graph-dt64/src/lane.rs:484 CONFIRMED
- fn LaneBinding::selected [pub] — crates/lance-graph-dt64/src/lane.rs:523 CONFIRMED
- fn LaneBinding::borrow_all_selected [pub] — crates/lance-graph-dt64/src/lane.rs:586 CONFIRMED
- fn LaneBinding::borrow_all_selected_present [pub] — crates/lance-graph-dt64/src/lane.rs:614 CONFIRMED
- fn LaneBinding::borrow_all [pub] — crates/lance-graph-dt64/src/lane.rs:655 CONFIRMED
- fn LaneBinding::borrow_all_present [pub] — crates/lance-graph-dt64/src/lane.rs:681 CONFIRMED
- fn LaneBinding::check_bound [pub] — crates/lance-graph-dt64/src/lane.rs:718 CONFIRMED
- fn LaneBinding::borrow_all_present_bound [pub] — crates/lance-graph-dt64/src/lane.rs:753 CONFIRMED
- fn LaneBinding::bind_law [pub] — crates/lance-graph-dt64/src/lane.rs:773 CONFIRMED
- fn LaneBinding::laws [pub] — crates/lance-graph-dt64/src/lane.rs:784 CONFIRMED
- fn LaneBinding::borrow_law_bound [pub] — crates/lance-graph-dt64/src/lane.rs:803 CONFIRMED
- fn LaneBinding::check_positions_frame [pub] — crates/lance-graph-dt64/src/lane.rs:833 CONFIRMED
- fn LaneBinding::borrow_all_at [pub] — crates/lance-graph-dt64/src/lane.rs:857 CONFIRMED
- fn LaneBinding::borrow_all_selected_present_bound [pub] — crates/lance-graph-dt64/src/lane.rs:879 CONFIRMED
- type PresentLane [pub] — crates/lance-graph-dt64/src/lane.rs:902 CONFIRMED
- struct PresentLanes [pub] — crates/lance-graph-dt64/src/lane.rs:907 CONFIRMED
- struct BoundLanes [pub] — crates/lance-graph-dt64/src/lane.rs:939 CONFIRMED
- mod dr [pub] — crates/lance-graph-dt64/src/lib.rs:104 CONFIRMED
- mod lane [pub] — crates/lance-graph-dt64/src/lib.rs:110 CONFIRMED
- mod relation [pub] — crates/lance-graph-dt64/src/lib.rs:111 CONFIRMED
- struct MethodId [pub] — crates/lance-graph-dt64/src/lib.rs:124 CONFIRMED
- struct SigRev [pub] — crates/lance-graph-dt64/src/lib.rs:129 CONFIRMED
- struct SchemaRev [pub] — crates/lance-graph-dt64/src/lib.rs:133 CONFIRMED
- struct AlgebraRef [pub] — crates/lance-graph-dt64/src/lib.rs:140 CONFIRMED
- struct Effect [pub] — crates/lance-graph-dt64/src/lib.rs:157 CONFIRMED
- enum Arg [pub] — crates/lance-graph-dt64/src/lib.rs:169 CONFIRMED
- struct Guard [pub] — crates/lance-graph-dt64/src/lib.rs:188 CONFIRMED
- fn Guard::new [pub] — crates/lance-graph-dt64/src/lib.rs:194 CONFIRMED
- fn Guard::witness [pub] — crates/lance-graph-dt64/src/lib.rs:203 CONFIRMED
- struct GuardWitness [pub] — crates/lance-graph-dt64/src/lib.rs:217 CONFIRMED
- enum ValueDemand [pub] — crates/lance-graph-dt64/src/lib.rs:225 CONFIRMED
- struct MethodBinding [pub] — crates/lance-graph-dt64/src/lib.rs:233 CONFIRMED
- fn MethodBinding::writes [pub] — crates/lance-graph-dt64/src/lib.rs:255 CONFIRMED
- fn MethodBinding::footprint [pub] — crates/lance-graph-dt64/src/lib.rs:262 CONFIRMED
- struct ClassSchema [pub] — crates/lance-graph-dt64/src/lib.rs:272 CONFIRMED
- fn view_class [pub] — crates/lance-graph-dt64/src/lib.rs:283 CONFIRMED
- const MAX_FIELDS [pub] — crates/lance-graph-dt64/src/lib.rs:288 CONFIRMED
- struct BasisDigest [pub(crate)] — crates/lance-graph-dt64/src/lib.rs:322 CONFIRMED
- enum BasisSource [pub] — crates/lance-graph-dt64/src/lib.rs:351 CONFIRMED
- struct MethodRef [pub] — crates/lance-graph-dt64/src/lib.rs:371 CONFIRMED
- struct Stamp [pub] — crates/lance-graph-dt64/src/lib.rs:389 CONFIRMED
- truncated (254 total), see symbols.tsv

## Imports from in-scope crates

### lance-graph-contract
- use lance_graph_contract::class_view::ClassId — crates/lance-graph-dt64/src/dr.rs:27 CONFIRMED
- use lance_graph_contract::morton8x8::Morton8x8 — crates/lance-graph-dt64/src/dr.rs:28 CONFIRMED
- use lance_graph_contract::class_view::ClassView — crates/lance-graph-dt64/src/lane.rs:19 CONFIRMED
- use lance_graph_contract::class_view::WideFieldMask — crates/lance-graph-dt64/src/lane.rs:19 CONFIRMED
- use lance_graph_contract::lane_law::LawProgram — crates/lance-graph-dt64/src/lane.rs:20 CONFIRMED
- use lance_graph_contract::ontology::FieldRef — crates/lance-graph-dt64/src/lane.rs:21 CONFIRMED
- use lance_graph_contract::class_view::ClassId — crates/lance-graph-dt64/src/lib.rs:92 CONFIRMED
- use lance_graph_contract::class_view::ClassView — crates/lance-graph-dt64/src/lib.rs:92 CONFIRMED
- use lance_graph_contract::class_view::WideFieldMask — crates/lance-graph-dt64/src/lib.rs:92 CONFIRMED
- use lance_graph_contract::class_view::is_behaviour_lens — crates/lance-graph-dt64/src/lib.rs:92 CONFIRMED
- use lance_graph_contract::ogar_codebook::classid_concept — crates/lance-graph-dt64/src/lib.rs:93 CONFIRMED
- use lance_graph_contract::ontology::FieldRef — crates/lance-graph-dt64/src/lib.rs:94 CONFIRMED
- use lance_graph_contract::property::PropertySchema — crates/lance-graph-dt64/src/lib.rs:95 CONFIRMED
- use lance_graph_contract::property::PropertySpec — crates/lance-graph-dt64/src/lib.rs:95 CONFIRMED
- use lance_graph_contract::set_algebra::Logic — crates/lance-graph-dt64/src/lib.rs:96 CONFIRMED
- use lance_graph_contract::set_algebra::Res — crates/lance-graph-dt64/src/lib.rs:96 CONFIRMED
- use lance_graph_contract::set_algebra::SetExpr — crates/lance-graph-dt64/src/lib.rs:96 CONFIRMED
- use lance_graph_contract::set_algebra::normalize — crates/lance-graph-dt64/src/lib.rs:96 CONFIRMED
- use lance_graph_contract::set_algebra::normalize_kleene — crates/lance-graph-dt64/src/lib.rs:96 CONFIRMED
- use lance_graph_contract::set_rules::Population — crates/lance-graph-dt64/src/lib.rs:97 CONFIRMED
- use lance_graph_contract::set_rules::Truth — crates/lance-graph-dt64/src/lib.rs:97 CONFIRMED

## Calls

CALL_GRAPH=ARTIFACT_MISSING
- calls ARTIFACT_MISSING — no ruff_charon artifact for this crate UNKNOWN

## Architecture

- arch DR owns-addressing MapTable [CONFIRMED] validation=OK — crates/lance-graph-dt64/src/dr.rs:874 CONFIRMED
- arch DR owns-addressing RouteLog [CONFIRMED] validation=OK — crates/lance-graph-dt64/src/dr.rs:213 CONFIRMED
- arch DT64 admits MethodRef [CONFIRMED] validation=OK — crates/lance-graph-dt64/src/lib.rs:1211 CONFIRMED
- arch LaneBinding borrowed-by LaneBinding::borrow_all [CONFIRMED] validation=OK — crates/lance-graph-dt64/src/lane.rs:655 CONFIRMED
- arch LaneBinding checked-by LaneBinding::check [CONFIRMED] validation=OK — crates/lance-graph-dt64/src/lane.rs:434 CONFIRMED
- arch LaneSource implemented-by lance-graph-report::AbiLanes [CONFIRMED] validation=OK — crates/lance-graph-report/src/lane_source.rs:143 CONFIRMED

Generated from Cargo manifests — extracted relationships only.

```mermaid
flowchart LR
  n4["cg-beh-probe"]
  n6["cognitive-polyfill-probe"]
  n13["dr-isa-stream-lab"]
  n15["dr256-ternlog-lab"]
  n17["drisa-register-probe"]
  n18["dt64-admission-probe"]
  n19["dt64-hotplug-probe"]
  n23["foundry-parity-lab"]
  n25["grammar-constraints-probe"]
  n27["hidden-state-twins-probe"]
  n38["lance-graph-benches"]
  n42["lance-graph-codegraph"]
  n45["lance-graph-contract"]
  n47["lance-graph-dir-sim"]
  n48["lance-graph-dt64"]
  n49["lance-graph-dt64-lance"]
  n50["lance-graph-enrichment"]
  n53["lance-graph-intake"]
  n55["lance-graph-mailbox-lanes"]
  n64["lance-graph-pg-row"]
  n68["lance-graph-r2il"]
  n71["lance-graph-report"]
  n79["lance-graph-vrl"]
  n80["lance-graph-xlog"]
  n85["ogar-behavior-probe"]
  n90["pm-tile-fold-probe"]
  n91["quack-boundary-lab"]
  n99["soa64-u64-lab"]
  n106["virtual-address-lab"]
  n4 --> n48
  n6 --> n48
  n13 --> n48
  n15 --> n48
  n17 --> n48
  n18 --> n48
  n19 --> n48
  n23 --> n48
  n25 --> n48
  n27 --> n48
  n38 --> n48
  n42 --> n48
  n47 --> n48
  n48 --> n45
  n49 --> n48
  n50 --> n48
  n53 --> n48
  n55 --> n48
  n64 --> n48
  n68 --> n48
  n71 --> n48
  n79 --> n48
  n80 --> n48
  n85 --> n48
  n90 --> n48
  n91 --> n48
  n99 --> n48
  n106 --> n48
```
