# lance-graph-dt64

crate: lance-graph-dt64
path: crates/lance-graph-dt64
workspace: member
digest: 25e85e3a4096e90e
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
- rdep lance-graph-dir-sim dev — crates/lance-graph-dir-sim/Cargo.toml:73 CONFIRMED
- rdep lance-graph-dir-sim normal optional — crates/lance-graph-dir-sim/Cargo.toml:49 CONFIRMED
- rdep lance-graph-dt64-lance normal — crates/lance-graph-dt64-lance/Cargo.toml:27 CONFIRMED
- rdep lance-graph-enrichment normal — crates/lance-graph-enrichment/Cargo.toml:13 CONFIRMED
- rdep lance-graph-flow normal — crates/lance-graph-flow/Cargo.toml:16 CONFIRMED
- rdep lance-graph-intake normal — crates/lance-graph-intake/Cargo.toml:11 CONFIRMED
- rdep lance-graph-ontology dev — crates/lance-graph-ontology/Cargo.toml:68 CONFIRMED
- rdep lance-graph-pg-row normal — crates/lance-graph-pg-row/Cargo.toml:11 CONFIRMED
- rdep lance-graph-planner dev — crates/lance-graph-planner/Cargo.toml:105 CONFIRMED
- rdep lance-graph-r2il normal — crates/lance-graph-r2il/Cargo.toml:30 CONFIRMED
- rdep lance-graph-rbac dev — crates/lance-graph-rbac/Cargo.toml:14 CONFIRMED
- rdep lance-graph-report normal — crates/lance-graph-report/Cargo.toml:21 CONFIRMED
- rdep lance-graph-supervisor dev — crates/lance-graph-supervisor/Cargo.toml:70 CONFIRMED
- rdep lance-graph-tflite normal — crates/lance-graph-tflite/Cargo.toml:29 CONFIRMED
- rdep lance-graph-vector dev — crates/lance-graph-vector/Cargo.toml:22 CONFIRMED
- rdep lance-graph-vrl normal — crates/lance-graph-vrl/Cargo.toml:15 CONFIRMED
- rdep lance-graph-xlog normal — crates/lance-graph-xlog/Cargo.toml:14 CONFIRMED
- rdep ogar-behavior-probe normal — crates/ogar-behavior-probe/Cargo.toml:22 CONFIRMED
- rdep pm-tile-fold-probe normal — crates/pm-tile-fold-probe/Cargo.toml:20 CONFIRMED
- rdep quack-boundary-lab normal — crates/quack-boundary-lab/Cargo.toml:11 CONFIRMED
- rdep quack-mult-lab normal — crates/quack-mult-lab/Cargo.toml:14 CONFIRMED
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
- fn FrameStore::same_store [pub] — crates/lance-graph-dt64/src/dr.rs:460 CONFIRMED
- fn FrameStore::check [pub] — crates/lance-graph-dt64/src/dr.rs:467 CONFIRMED
- struct Frame [pub] — crates/lance-graph-dt64/src/dr.rs:491 CONFIRMED
- fn Frame::version [pub] — crates/lance-graph-dt64/src/dr.rs:500 CONFIRMED
- fn Frame::revisions [pub] — crates/lance-graph-dt64/src/dr.rs:505 CONFIRMED
- fn Frame::same_issue [pub] — crates/lance-graph-dt64/src/dr.rs:510 CONFIRMED
- struct Focus [pub] — crates/lance-graph-dt64/src/dr.rs:518 CONFIRMED
- struct Scope [pub] — crates/lance-graph-dt64/src/dr.rs:525 CONFIRMED
- struct Guards [pub] — crates/lance-graph-dt64/src/dr.rs:531 CONFIRMED
- enum GuardRefusal [pub] — crates/lance-graph-dt64/src/dr.rs:539 CONFIRMED
- fn Guards::check [pub] — crates/lance-graph-dt64/src/dr.rs:548 CONFIRMED
- enum MapRefusal [pub] — crates/lance-graph-dt64/src/dr.rs:562 CONFIRMED
- struct LocalMap [pub] — crates/lance-graph-dt64/src/dr.rs:578 CONFIRMED
- fn LocalMap::prepare [pub] — crates/lance-graph-dt64/src/dr.rs:591 CONFIRMED
- fn LocalMap::view [pub] — crates/lance-graph-dt64/src/dr.rs:615 CONFIRMED
- fn LocalMap::width [pub] — crates/lance-graph-dt64/src/dr.rs:622 CONFIRMED
- fn LocalMap::local [pub] — crates/lance-graph-dt64/src/dr.rs:627 CONFIRMED
- fn LocalMap::global [pub] — crates/lance-graph-dt64/src/dr.rs:636 CONFIRMED
- fn LocalMap::len [pub] — crates/lance-graph-dt64/src/dr.rs:640 CONFIRMED
- fn LocalMap::is_empty [pub] — crates/lance-graph-dt64/src/dr.rs:644 CONFIRMED
- fn LocalMap::lookups [pub] — crates/lance-graph-dt64/src/dr.rs:649 CONFIRMED
- fn LocalMap::digest [pub] — crates/lance-graph-dt64/src/dr.rs:657 CONFIRMED
- type TileId [pub] — crates/lance-graph-dt64/src/dr.rs:675 CONFIRMED
- enum AdvanceRefusal [pub] — crates/lance-graph-dt64/src/dr.rs:679 CONFIRMED
- enum MapRead [pub] — crates/lance-graph-dt64/src/dr.rs:694 CONFIRMED
- struct TileMap [pub] — crates/lance-graph-dt64/src/dr.rs:768 CONFIRMED
- fn TileMap<'t>::width [pub] — crates/lance-graph-dt64/src/dr.rs:774 CONFIRMED
- fn TileMap<'t>::len [pub] — crates/lance-graph-dt64/src/dr.rs:778 CONFIRMED
- fn TileMap<'t>::is_empty [pub] — crates/lance-graph-dt64/src/dr.rs:782 CONFIRMED
- fn TileMap<'t>::local [pub] — crates/lance-graph-dt64/src/dr.rs:788 CONFIRMED
- fn TileMap<'t>::global [pub] — crates/lance-graph-dt64/src/dr.rs:798 CONFIRMED
- fn TileMap<'t>::globals [pub] — crates/lance-graph-dt64/src/dr.rs:807 CONFIRMED
- fn TileMap<'t>::lookups [pub] — crates/lance-graph-dt64/src/dr.rs:812 CONFIRMED
- fn TileMap<'t>::digest [pub] — crates/lance-graph-dt64/src/dr.rs:817 CONFIRMED
- fn TileMap<'t>::extends [pub] — crates/lance-graph-dt64/src/dr.rs:823 CONFIRMED
- struct MapDiagnostic [pub] — crates/lance-graph-dt64/src/dr.rs:836 CONFIRMED
- fn MapDiagnostic<'_>::width [pub] — crates/lance-graph-dt64/src/dr.rs:839 CONFIRMED
- fn MapDiagnostic<'_>::len [pub] — crates/lance-graph-dt64/src/dr.rs:843 CONFIRMED
- fn MapDiagnostic<'_>::is_empty [pub] — crates/lance-graph-dt64/src/dr.rs:847 CONFIRMED
- fn MapDiagnostic<'_>::local [pub] — crates/lance-graph-dt64/src/dr.rs:851 CONFIRMED
- fn MapDiagnostic<'_>::global [pub] — crates/lance-graph-dt64/src/dr.rs:855 CONFIRMED
- fn MapDiagnostic<'_>::digest [pub] — crates/lance-graph-dt64/src/dr.rs:859 CONFIRMED
- struct MapTable [pub] — crates/lance-graph-dt64/src/dr.rs:876 CONFIRMED
- struct KeptId [pub] — crates/lance-graph-dt64/src/dr.rs:898 CONFIRMED
- enum KeepRefusal [pub] — crates/lance-graph-dt64/src/dr.rs:902 CONFIRMED
- fn MapTable::new [pub] — crates/lance-graph-dt64/src/dr.rs:923 CONFIRMED
- fn MapTable::with_clock [pub] — crates/lance-graph-dt64/src/dr.rs:929 CONFIRMED
- fn MapTable::with_clock_at [pub] — crates/lance-graph-dt64/src/dr.rs:950 CONFIRMED
- fn MapTable::clock [pub] — crates/lance-graph-dt64/src/dr.rs:981 CONFIRMED
- fn MapTable::current_version [pub] — crates/lance-graph-dt64/src/dr.rs:986 CONFIRMED
- fn MapTable::advance [pub] — crates/lance-graph-dt64/src/dr.rs:1026 CONFIRMED
- fn MapTable::claim [pub] — crates/lance-graph-dt64/src/dr.rs:1041 CONFIRMED
- fn MapTable::advance_at [pub] — crates/lance-graph-dt64/src/dr.rs:1053 CONFIRMED
- fn MapTable::seal [pub] — crates/lance-graph-dt64/src/dr.rs:1111 CONFIRMED
- fn MapTable::revisions [pub] — crates/lance-graph-dt64/src/dr.rs:1115 CONFIRMED
- fn MapTable::frames [pub] — crates/lance-graph-dt64/src/dr.rs:1125 CONFIRMED
- fn MapTable::keep [pub] — crates/lance-graph-dt64/src/dr.rs:1140 CONFIRMED
- fn MapTable::kept [pub] — crates/lance-graph-dt64/src/dr.rs:1162 CONFIRMED
- fn MapTable::kept_under [pub] — crates/lance-graph-dt64/src/dr.rs:1181 CONFIRMED
- fn MapTable::advance_codes [pub] — crates/lance-graph-dt64/src/dr.rs:1215 CONFIRMED
- fn MapTable::map [pub] — crates/lance-graph-dt64/src/dr.rs:1228 CONFIRMED
- fn MapTable::diagnose_at [pub] — crates/lance-graph-dt64/src/dr.rs:1246 CONFIRMED
- fn MapTable::generation_count [pub] — crates/lance-graph-dt64/src/dr.rs:1270 CONFIRMED
- fn MapTable::event_count [pub] — crates/lance-graph-dt64/src/dr.rs:1275 CONFIRMED
- fn MapTable::locate [pub] — crates/lance-graph-dt64/src/dr.rs:1284 CONFIRMED
- enum LocateRefusal [pub] — crates/lance-graph-dt64/src/dr.rs:1309 CONFIRMED
- fn LocalMap::extends [pub] — crates/lance-graph-dt64/src/dr.rs:1326 CONFIRMED
- fn address [pub] — crates/lance-graph-dt64/src/dr.rs:1336 CONFIRMED
- fn coordinates [pub] — crates/lance-graph-dt64/src/dr.rs:1346 CONFIRMED
- fn rotate_yz [pub] — crates/lance-graph-dt64/src/dr.rs:1357 CONFIRMED
- struct ValueKey [pub] — crates/lance-graph-dt64/src/dr.rs:1368 CONFIRMED
- struct CodeSpaceId [pub] — crates/lance-graph-dt64/src/dr.rs:1374 CONFIRMED
- enum CodeRead [pub] — crates/lance-graph-dt64/src/dr.rs:1381 CONFIRMED
- struct CodeTable [pub] — crates/lance-graph-dt64/src/dr.rs:1418 CONFIRMED
- fn CodeTable<C>::new [pub] — crates/lance-graph-dt64/src/dr.rs:1425 CONFIRMED
- fn CodeTable<C>::advance [pub] — crates/lance-graph-dt64/src/dr.rs:1442 CONFIRMED
- fn CodeTable<C>::key [pub] — crates/lance-graph-dt64/src/dr.rs:1487 CONFIRMED
- fn CodeTable<C>::code [pub] — crates/lance-graph-dt64/src/dr.rs:1500 CONFIRMED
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
- struct CoordSpace [pub] — crates/lance-graph-dt64/src/lane.rs:36 CONFIRMED
- struct LaneAddr [pub] — crates/lance-graph-dt64/src/lane.rs:44 CONFIRMED
- trait LaneSource [pub] — crates/lance-graph-dt64/src/lane.rs:61 CONFIRMED
- struct SelAddr [pub] — crates/lance-graph-dt64/src/lane.rs:100 CONFIRMED
- trait SelectionSource [pub] — crates/lance-graph-dt64/src/lane.rs:125 CONFIRMED
- trait PresenceSource [pub] — crates/lance-graph-dt64/src/lane.rs:152 CONFIRMED
- struct RouteAt [pub] — crates/lance-graph-dt64/src/lane.rs:158 CONFIRMED
- struct LaneRequest [pub] — crates/lance-graph-dt64/src/lane.rs:165 CONFIRMED
- enum LaneRefusal [pub] — crates/lance-graph-dt64/src/lane.rs:178 CONFIRMED
- struct LawId [pub] — crates/lance-graph-dt64/src/lane.rs:248 CONFIRMED
- struct LawLane [pub] — crates/lance-graph-dt64/src/lane.rs:254 CONFIRMED
- struct LaneBinding [pub] — crates/lance-graph-dt64/src/lane.rs:269 CONFIRMED
- fn BindStore::bind_lanes [pub] — crates/lance-graph-dt64/src/lane.rs:294 CONFIRMED
- fn LaneBinding::class [pub] — crates/lance-graph-dt64/src/lane.rs:403 CONFIRMED
- fn LaneBinding::rev [pub] — crates/lance-graph-dt64/src/lane.rs:407 CONFIRMED
- fn LaneBinding::route [pub] — crates/lance-graph-dt64/src/lane.rs:411 CONFIRMED
- fn LaneBinding::keep_in [pub] — crates/lance-graph-dt64/src/lane.rs:419 CONFIRMED
- fn LaneBinding::frame [pub] — crates/lance-graph-dt64/src/lane.rs:424 CONFIRMED
- fn LaneBinding::selection [pub] — crates/lance-graph-dt64/src/lane.rs:428 CONFIRMED
- fn LaneBinding::fields [pub] — crates/lance-graph-dt64/src/lane.rs:433 CONFIRMED
- fn LaneBinding::addr [pub] — crates/lance-graph-dt64/src/lane.rs:438 CONFIRMED
- fn LaneBinding::check [pub] — crates/lance-graph-dt64/src/lane.rs:453 CONFIRMED
- fn LaneBinding::lane [pub] — crates/lance-graph-dt64/src/lane.rs:504 CONFIRMED
- fn LaneBinding::selected [pub] — crates/lance-graph-dt64/src/lane.rs:543 CONFIRMED
- fn LaneBinding::borrow_all_selected [pub] — crates/lance-graph-dt64/src/lane.rs:606 CONFIRMED
- fn LaneBinding::borrow_all_selected_present [pub] — crates/lance-graph-dt64/src/lane.rs:634 CONFIRMED
- fn LaneBinding::borrow_all [pub] — crates/lance-graph-dt64/src/lane.rs:675 CONFIRMED
- fn LaneBinding::borrow_all_present [pub] — crates/lance-graph-dt64/src/lane.rs:716 CONFIRMED
- fn LaneBinding::check_bound [pub] — crates/lance-graph-dt64/src/lane.rs:752 CONFIRMED
- fn LaneBinding::borrow_all_present_bound [pub] — crates/lance-graph-dt64/src/lane.rs:773 CONFIRMED
- fn LaneBinding::bind_law [pub] — crates/lance-graph-dt64/src/lane.rs:793 CONFIRMED
- fn LaneBinding::laws [pub] — crates/lance-graph-dt64/src/lane.rs:804 CONFIRMED
- fn LaneBinding::borrow_law_bound [pub] — crates/lance-graph-dt64/src/lane.rs:823 CONFIRMED
- fn LaneBinding::check_positions_frame [pub] — crates/lance-graph-dt64/src/lane.rs:853 CONFIRMED
- fn LaneBinding::borrow_all_at [pub] — crates/lance-graph-dt64/src/lane.rs:877 CONFIRMED
- fn LaneBinding::borrow_all_selected_present_bound [pub] — crates/lance-graph-dt64/src/lane.rs:899 CONFIRMED
- type PresentLane [pub] — crates/lance-graph-dt64/src/lane.rs:922 CONFIRMED
- struct PresentLanes [pub] — crates/lance-graph-dt64/src/lane.rs:927 CONFIRMED
- struct BoundLanes [pub] — crates/lance-graph-dt64/src/lane.rs:959 CONFIRMED
- mod dr [pub] — crates/lance-graph-dt64/src/lib.rs:106 CONFIRMED
- mod lane [pub] — crates/lance-graph-dt64/src/lib.rs:112 CONFIRMED
- mod relation [pub] — crates/lance-graph-dt64/src/lib.rs:113 CONFIRMED
- mod rubicon [pub] — crates/lance-graph-dt64/src/lib.rs:114 CONFIRMED
- mod tflite [pub] — crates/lance-graph-dt64/src/lib.rs:115 CONFIRMED
- struct MethodId [pub] — crates/lance-graph-dt64/src/lib.rs:128 CONFIRMED
- struct SigRev [pub] — crates/lance-graph-dt64/src/lib.rs:133 CONFIRMED
- struct SchemaRev [pub] — crates/lance-graph-dt64/src/lib.rs:137 CONFIRMED
- struct AlgebraRef [pub] — crates/lance-graph-dt64/src/lib.rs:144 CONFIRMED
- struct Effect [pub] — crates/lance-graph-dt64/src/lib.rs:161 CONFIRMED
- enum Arg [pub] — crates/lance-graph-dt64/src/lib.rs:173 CONFIRMED
- struct Guard [pub] — crates/lance-graph-dt64/src/lib.rs:192 CONFIRMED
- fn Guard::new [pub] — crates/lance-graph-dt64/src/lib.rs:198 CONFIRMED
- fn Guard::witness [pub] — crates/lance-graph-dt64/src/lib.rs:207 CONFIRMED
- struct GuardWitness [pub] — crates/lance-graph-dt64/src/lib.rs:221 CONFIRMED
- enum ValueDemand [pub] — crates/lance-graph-dt64/src/lib.rs:229 CONFIRMED
- struct MethodBinding [pub] — crates/lance-graph-dt64/src/lib.rs:237 CONFIRMED
- fn MethodBinding::writes [pub] — crates/lance-graph-dt64/src/lib.rs:259 CONFIRMED
- fn MethodBinding::footprint [pub] — crates/lance-graph-dt64/src/lib.rs:266 CONFIRMED
- struct ClassSchema [pub] — crates/lance-graph-dt64/src/lib.rs:276 CONFIRMED
- fn view_class [pub] — crates/lance-graph-dt64/src/lib.rs:287 CONFIRMED
- const MAX_FIELDS [pub] — crates/lance-graph-dt64/src/lib.rs:292 CONFIRMED
- struct BasisDigest [pub] — crates/lance-graph-dt64/src/lib.rs:332 CONFIRMED
- fn BasisDigest::registered [pub] — crates/lance-graph-dt64/src/lib.rs:339 CONFIRMED
- truncated (284 total), see symbols.tsv

## Imports from in-scope crates

### lance-graph-contract
- use lance_graph_contract::class_view::ClassId — crates/lance-graph-dt64/src/dr.rs:27 CONFIRMED
- use lance_graph_contract::morton8x8::Morton8x8 — crates/lance-graph-dt64/src/dr.rs:28 CONFIRMED
- use lance_graph_contract::class_view::ClassView — crates/lance-graph-dt64/src/lane.rs:25 CONFIRMED
- use lance_graph_contract::class_view::WideFieldMask — crates/lance-graph-dt64/src/lane.rs:25 CONFIRMED
- use lance_graph_contract::lane_law::LawProgram — crates/lance-graph-dt64/src/lane.rs:26 CONFIRMED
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
- use lance_graph_contract::class_view::ClassId — crates/lance-graph-dt64/src/rubicon.rs:29 CONFIRMED
- use lance_graph_contract::class_view::ClassView — crates/lance-graph-dt64/src/rubicon.rs:29 CONFIRMED
- use lance_graph_contract::class_view::WideFieldMask — crates/lance-graph-dt64/src/rubicon.rs:29 CONFIRMED
- use lance_graph_contract::ogar_codebook::HARDCODED_BEHAVIOUR — crates/lance-graph-dt64/src/rubicon.rs:30 CONFIRMED
- use lance_graph_contract::ogar_codebook::compose_classid — crates/lance-graph-dt64/src/rubicon.rs:30 CONFIRMED
- use lance_graph_contract::ontology::DisplayTemplate — crates/lance-graph-dt64/src/rubicon.rs:31 CONFIRMED
- use lance_graph_contract::ontology::FieldRef — crates/lance-graph-dt64/src/rubicon.rs:31 CONFIRMED
- use lance_graph_contract::set_rules::Population — crates/lance-graph-dt64/src/rubicon.rs:32 CONFIRMED
- use lance_graph_contract::set_rules::Truth — crates/lance-graph-dt64/src/rubicon.rs:32 CONFIRMED
- use lance_graph_contract::class_view::ClassId — crates/lance-graph-dt64/src/tflite.rs:35 CONFIRMED
- use lance_graph_contract::class_view::ClassView — crates/lance-graph-dt64/src/tflite.rs:35 CONFIRMED
- use lance_graph_contract::ogar_codebook::HARDCODED_BEHAVIOUR — crates/lance-graph-dt64/src/tflite.rs:36 CONFIRMED
- use lance_graph_contract::ogar_codebook::compose_classid — crates/lance-graph-dt64/src/tflite.rs:36 CONFIRMED
- use lance_graph_contract::ontology::DisplayTemplate — crates/lance-graph-dt64/src/tflite.rs:37 CONFIRMED
- use lance_graph_contract::ontology::FieldRef — crates/lance-graph-dt64/src/tflite.rs:37 CONFIRMED

## Calls

CALL_GRAPH=ARTIFACT_MISSING
- calls ARTIFACT_MISSING — no ruff_charon artifact for this crate UNKNOWN

## Architecture

- arch DR owns-addressing MapTable [CONFIRMED] validation=OK — crates/lance-graph-dt64/src/dr.rs:876 CONFIRMED
- arch DR owns-addressing RouteLog [CONFIRMED] validation=OK — crates/lance-graph-dt64/src/dr.rs:213 CONFIRMED
- arch DT64 admits MethodRef [CONFIRMED] validation=OK — crates/lance-graph-dt64/src/lib.rs:1266 CONFIRMED
- arch LaneBinding borrowed-by LaneBinding::borrow_all [CONFIRMED] validation=OK — crates/lance-graph-dt64/src/lane.rs:675 CONFIRMED
- arch LaneBinding checked-by LaneBinding::check [CONFIRMED] validation=OK — crates/lance-graph-dt64/src/lane.rs:453 CONFIRMED
- arch LaneSource implemented-by lance-graph-report::AbiLanes [CONFIRMED] validation=OK — crates/lance-graph-report/src/lane_source.rs:163 CONFIRMED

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
  n28["hidden-state-twins-probe"]
  n39["lance-graph-benches"]
  n43["lance-graph-codegraph"]
  n46["lance-graph-contract"]
  n48["lance-graph-dir-sim"]
  n49["lance-graph-dt64"]
  n50["lance-graph-dt64-lance"]
  n51["lance-graph-enrichment"]
  n52["lance-graph-flow"]
  n55["lance-graph-intake"]
  n65["lance-graph-pg-row"]
  n69["lance-graph-r2il"]
  n72["lance-graph-report"]
  n77["lance-graph-tflite"]
  n81["lance-graph-vrl"]
  n82["lance-graph-xlog"]
  n87["ogar-behavior-probe"]
  n92["pm-tile-fold-probe"]
  n93["quack-boundary-lab"]
  n94["quack-mult-lab"]
  n102["soa64-u64-lab"]
  n107["virtual-address-lab"]
  n4 --> n49
  n6 --> n49
  n13 --> n49
  n15 --> n49
  n17 --> n49
  n18 --> n49
  n19 --> n49
  n23 --> n49
  n25 --> n49
  n28 --> n49
  n39 --> n49
  n43 --> n49
  n48 --> n49
  n49 --> n46
  n50 --> n49
  n51 --> n49
  n52 --> n49
  n55 --> n49
  n65 --> n49
  n69 --> n49
  n72 --> n49
  n77 --> n49
  n81 --> n49
  n82 --> n49
  n87 --> n49
  n92 --> n49
  n93 --> n49
  n94 --> n49
  n102 --> n49
  n107 --> n49
```
