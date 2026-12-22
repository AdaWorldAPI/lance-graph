# lance-graph-thought-git

crate: lance-graph-thought-git
path: crates/lance-graph-thought-git
workspace: member
digest: 03ee2420c5b77d99
evidence legend: ../index.md#evidence-legend

Generated; the code is the truth. See ../index.md.

## Depends on

- dep causal-edge normal — crates/lance-graph-thought-git/Cargo.toml:14 CONFIRMED
- dep lance-graph dev — crates/lance-graph-thought-git/Cargo.toml:46 CONFIRMED
- dep lance-graph-contract normal — crates/lance-graph-thought-git/Cargo.toml:11 CONFIRMED
- dep lance-graph-planner normal optional — crates/lance-graph-thought-git/Cargo.toml:26 CONFIRMED
- dep lance-graph-thought-git dev — crates/lance-graph-thought-git/Cargo.toml:39 CONFIRMED
- dep futures dev — crates/lance-graph-thought-git/Cargo.toml:54 CONFIRMED
- dep lance dev — crates/lance-graph-thought-git/Cargo.toml:47 CONFIRMED
- dep lance-index dev — crates/lance-graph-thought-git/Cargo.toml:53 CONFIRMED
- dep ndarray normal — crates/lance-graph-thought-git/Cargo.toml:22 CONFIRMED
- dep tokio dev — crates/lance-graph-thought-git/Cargo.toml:40 CONFIRMED

## Depended on by

- rdep cognitive-shader-driver dev — crates/cognitive-shader-driver/Cargo.toml:298 CONFIRMED
- rdep halfka-feature-index normal — crates/halfka-feature-index/Cargo.toml:25 CONFIRMED
- rdep lance-graph-dir-sim normal optional — crates/lance-graph-dir-sim/Cargo.toml:58 CONFIRMED
- rdep lance-graph-flow normal — crates/lance-graph-flow/Cargo.toml:20 CONFIRMED
- rdep lance-graph-thought-git dev — crates/lance-graph-thought-git/Cargo.toml:39 CONFIRMED

## Public items

- const ROWS [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/fixtures.rs:12 CONFIRMED
- const LANES [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/fixtures.rs:14 CONFIRMED
- struct Cell [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/fixtures.rs:18 CONFIRMED
- fn cell [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/fixtures.rs:25 CONFIRMED
- enum Outcome [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/fixtures.rs:31 CONFIRMED
- struct Thought [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/fixtures.rs:44 CONFIRMED
- fn Thought::new [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/fixtures.rs:54 CONFIRMED
- fn givens [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/fixtures.rs:73 CONFIRMED
- fn main_version [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/fixtures.rs:79 CONFIRMED
- fn rubicon_outcomes [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/fixtures.rs:85 CONFIRMED
- fn unremarkable_stack [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/fixtures.rs:97 CONFIRMED
- fn contradiction_thought [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/fixtures.rs:116 CONFIRMED
- fn divergent_pair [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/fixtures.rs:126 CONFIRMED
- const REGRESSION_SCANPATH [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/fixtures.rs:134 CONFIRMED
- const SMOOTH_SCANPATH [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/fixtures.rs:136 CONFIRMED
- const SURPRISE_EXPECTED [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/fixtures.rs:139 CONFIRMED
- const SURPRISE_ATTENDED [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/fixtures.rs:140 CONFIRMED
- fn unwritten_cells [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/fixtures.rs:144 CONFIRMED
- fn all_writes [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/fixtures.rs:150 CONFIRMED
- mod fixtures [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/lib.rs:51 CONFIRMED
- mod oracle [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/lib.rs:53 CONFIRMED
- mod resolve [pub] — crates/lance-graph-thought-git/src/lib.rs:55 CONFIRMED
- mod slots [pub] — crates/lance-graph-thought-git/src/lib.rs:56 CONFIRMED
- mod spaces [pub] — crates/lance-graph-thought-git/src/lib.rs:57 CONFIRMED
- mod squash [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/lib.rs:59 CONFIRMED
- struct Givens [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/oracle.rs:23 CONFIRMED
- struct Contradiction [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/oracle.rs:27 CONFIRMED
- struct Divergence [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/oracle.rs:37 CONFIRMED
- struct Version [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/oracle.rs:46 CONFIRMED
- fn Version::read [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/oracle.rs:56 CONFIRMED
- fn next_version [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/oracle.rs:67 CONFIRMED
- fn squash [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/oracle.rs:114 CONFIRMED
- enum Decision [pub] — crates/lance-graph-thought-git/src/resolve.rs:51 CONFIRMED
- fn decide [pub] — crates/lance-graph-thought-git/src/resolve.rs:67 CONFIRMED
- enum Settled [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/resolve.rs:115 CONFIRMED
- struct Standing [pub] — crates/lance-graph-thought-git/src/resolve.rs:132 CONFIRMED
- fn certification_rank [pub] — crates/lance-graph-thought-git/src/resolve.rs:146 CONFIRMED
- fn expectation_key [pub] — crates/lance-graph-thought-git/src/resolve.rs:159 CONFIRMED
- fn resolve_divergence [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/resolve.rs:166 CONFIRMED
- fn resolve [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/resolve.rs:188 CONFIRMED
- const LIVE_SLOTS [pub] — crates/lance-graph-thought-git/src/slots.rs:39 CONFIRMED
- enum Eviction [pub] — crates/lance-graph-thought-git/src/slots.rs:43 CONFIRMED
- struct Slot [pub] — crates/lance-graph-thought-git/src/slots.rs:52 CONFIRMED
- fn Slot::lane [pub] — crates/lance-graph-thought-git/src/slots.rs:61 CONFIRMED
- enum Pressure [pub] — crates/lance-graph-thought-git/src/slots.rs:73 CONFIRMED
- struct Stale [pub] — crates/lance-graph-thought-git/src/slots.rs:90 CONFIRMED
- struct SlotPool [pub] — crates/lance-graph-thought-git/src/slots.rs:110 CONFIRMED
- fn SlotPool::new [pub] — crates/lance-graph-thought-git/src/slots.rs:119 CONFIRMED
- fn SlotPool::live [pub] — crates/lance-graph-thought-git/src/slots.rs:130 CONFIRMED
- fn SlotPool::branch [pub] — crates/lance-graph-thought-git/src/slots.rs:138 CONFIRMED
- fn SlotPool::touch [pub] — crates/lance-graph-thought-git/src/slots.rs:174 CONFIRMED
- fn SlotPool::thought [pub] — crates/lance-graph-thought-git/src/slots.rs:186 CONFIRMED
- fn SlotPool::edge [pub] — crates/lance-graph-thought-git/src/slots.rs:195 CONFIRMED
- fn SlotPool::set_edge [pub] — crates/lance-graph-thought-git/src/slots.rs:205 CONFIRMED
- fn SlotPool::lineage [pub] — crates/lance-graph-thought-git/src/slots.rs:219 CONFIRMED
- fn SlotPool::free [pub] — crates/lance-graph-thought-git/src/slots.rs:235 CONFIRMED
- type ThoughtJob [pub] — crates/lance-graph-thought-git/src/spaces.rs:44 CONFIRMED
- const MAX_TABLES [pub] — crates/lance-graph-thought-git/src/spaces.rs:47 CONFIRMED
- const LANES [pub] — crates/lance-graph-thought-git/src/spaces.rs:50 CONFIRMED
- const SLOT [pub] — crates/lance-graph-thought-git/src/spaces.rs:52 CONFIRMED
- const SLOTS [pub] — crates/lance-graph-thought-git/src/spaces.rs:54 CONFIRMED
- const TABLE_ROWS [pub] — crates/lance-graph-thought-git/src/spaces.rs:57 CONFIRMED
- type ThoughtId [pub] — crates/lance-graph-thought-git/src/spaces.rs:65 CONFIRMED
- struct TableId [pub] — crates/lance-graph-thought-git/src/spaces.rs:69 CONFIRMED
- enum Placement [pub] — crates/lance-graph-thought-git/src/spaces.rs:73 CONFIRMED
- enum Refusal [pub] — crates/lance-graph-thought-git/src/spaces.rs:90 CONFIRMED
- struct RowDelta [pub] — crates/lance-graph-thought-git/src/spaces.rs:114 CONFIRMED
- fn RowDelta::between [pub] — crates/lance-graph-thought-git/src/spaces.rs:124 CONFIRMED
- fn RowDelta::apply [pub] — crates/lance-graph-thought-git/src/spaces.rs:144 CONFIRMED
- fn RowDelta::restrict [pub] — crates/lance-graph-thought-git/src/spaces.rs:160 CONFIRMED
- fn RowDelta::stored_bytes [pub] — crates/lance-graph-thought-git/src/spaces.rs:178 CONFIRMED
- fn row_bytes [pub] — crates/lance-graph-thought-git/src/spaces.rs:185 CONFIRMED
- struct ThoughtRow [pub] — crates/lance-graph-thought-git/src/spaces.rs:198 CONFIRMED
- fn ThoughtRow<'t>::base [pub] — crates/lance-graph-thought-git/src/spaces.rs:207 CONFIRMED
- fn ThoughtRow<'t>::changed [pub] — crates/lance-graph-thought-git/src/spaces.rs:214 CONFIRMED
- fn ThoughtRow<'t>::slot [pub] — crates/lance-graph-thought-git/src/spaces.rs:220 CONFIRMED
- fn ThoughtRow<'t>::copy_to [pub] — crates/lance-graph-thought-git/src/spaces.rs:233 CONFIRMED
- struct Table [pub] — crates/lance-graph-thought-git/src/spaces.rs:264 CONFIRMED
- struct LaneBinding [pub] — crates/lance-graph-thought-git/src/spaces.rs:304 CONFIRMED
- fn LaneBinding<L>::class [pub] — crates/lance-graph-thought-git/src/spaces.rs:312 CONFIRMED
- enum Written [pub] — crates/lance-graph-thought-git/src/spaces.rs:319 CONFIRMED
- struct ThoughtTables [pub] — crates/lance-graph-thought-git/src/spaces.rs:327 CONFIRMED
- fn ThoughtTables<'a>::over [pub] — crates/lance-graph-thought-git/src/spaces.rs:342 CONFIRMED
- fn ThoughtTables<'a>::tables_used [pub] — crates/lance-graph-thought-git/src/spaces.rs:354 CONFIRMED
- fn ThoughtTables<'a>::open_table [pub] — crates/lance-graph-thought-git/src/spaces.rs:362 CONFIRMED
- fn ThoughtTables<'a>::place [pub] — crates/lance-graph-thought-git/src/spaces.rs:378 CONFIRMED
- fn ThoughtTables<'a>::look [pub] — crates/lance-graph-thought-git/src/spaces.rs:458 CONFIRMED
- fn ThoughtTables<'a>::write [pub] — crates/lance-graph-thought-git/src/spaces.rs:471 CONFIRMED
- fn ThoughtTables<'a>::bind_lanes [pub] — crates/lance-graph-thought-git/src/spaces.rs:527 CONFIRMED
- fn ThoughtTables<'a>::write_epi [pub] — crates/lance-graph-thought-git/src/spaces.rs:549 CONFIRMED
- fn ThoughtTables<'a>::read [pub] — crates/lance-graph-thought-git/src/spaces.rs:568 CONFIRMED
- fn ThoughtTables<'a>::view [pub] — crates/lance-graph-thought-git/src/spaces.rs:590 CONFIRMED
- fn ThoughtTables<'a>::changed_lanes [pub] — crates/lance-graph-thought-git/src/spaces.rs:609 CONFIRMED
- fn ThoughtTables<'a>::differs [pub] — crates/lance-graph-thought-git/src/spaces.rs:630 CONFIRMED
- fn ThoughtTables<'a>::written_by [pub] — crates/lance-graph-thought-git/src/spaces.rs:637 CONFIRMED
- fn ThoughtTables<'a>::looked [pub] — crates/lance-graph-thought-git/src/spaces.rs:652 CONFIRMED
- fn ThoughtTables<'a>::scanpath [pub] — crates/lance-graph-thought-git/src/spaces.rs:663 CONFIRMED
- fn ThoughtTables<'a>::discard [pub] — crates/lance-graph-thought-git/src/spaces.rs:679 CONFIRMED
- fn ThoughtTables<'a>::land [pub] cfg=feature="land" — crates/lance-graph-thought-git/src/spaces.rs:721 CONFIRMED
- fn ThoughtTables<'a>::rebase [pub] — crates/lance-graph-thought-git/src/spaces.rs:782 CONFIRMED
- fn ThoughtTables<'a>::stored_bytes [pub] — crates/lance-graph-thought-git/src/spaces.rs:830 CONFIRMED
- fn ThoughtTables<'a>::write_parallel [pub] — crates/lance-graph-thought-git/src/spaces.rs:840 CONFIRMED
- mod branch [pub] — crates/lance-graph-thought-git/src/spaces.rs:1604 CONFIRMED
- mod reads [pub] — crates/lance-graph-thought-git/src/spaces.rs:1606 CONFIRMED
- enum Onto [pub] — crates/lance-graph-thought-git/src/spaces/branch.rs:23 CONFIRMED
- fn ThoughtTables<'a>::rebase_onto [pub] — crates/lance-graph-thought-git/src/spaces/branch.rs:42 CONFIRMED
- struct PagedDeltas [pub(crate)] — crates/lance-graph-thought-git/src/spaces/paged.rs:134 CONFIRMED
- fn PagedDeltas::get [pub(crate)] — crates/lance-graph-thought-git/src/spaces/paged.rs:140 CONFIRMED
- fn PagedDeltas::contains [pub(crate)] — crates/lance-graph-thought-git/src/spaces/paged.rs:146 CONFIRMED
- fn PagedDeltas::insert [pub(crate)] — crates/lance-graph-thought-git/src/spaces/paged.rs:151 CONFIRMED
- fn PagedDeltas::remove [pub(crate)] — crates/lance-graph-thought-git/src/spaces/paged.rs:160 CONFIRMED
- fn PagedDeltas::iter [pub(crate)] — crates/lance-graph-thought-git/src/spaces/paged.rs:172 CONFIRMED
- fn PagedDeltas::values [pub(crate)] — crates/lance-graph-thought-git/src/spaces/paged.rs:180 CONFIRMED
- fn PagedDeltas::retain [pub(crate)] — crates/lance-graph-thought-git/src/spaces/paged.rs:185 CONFIRMED
- fn PagedDeltas::claimed [pub(crate)] cfg=test — crates/lance-graph-thought-git/src/spaces/paged.rs:194 CONFIRMED
- enum Head [pub] — crates/lance-graph-thought-git/src/spaces/reads.rs:23 CONFIRMED
- struct Checkout [pub] — crates/lance-graph-thought-git/src/spaces/reads.rs:31 CONFIRMED
- struct Blame [pub] — crates/lance-graph-thought-git/src/spaces/reads.rs:38 CONFIRMED
- fn Blame::from_main [pub] — crates/lance-graph-thought-git/src/spaces/reads.rs:49 CONFIRMED
- fn ThoughtTables<'a>::checkout [pub] — crates/lance-graph-thought-git/src/spaces/reads.rs:60 CONFIRMED
- fn ThoughtTables<'a>::diff [pub] — crates/lance-graph-thought-git/src/spaces/reads.rs:117 CONFIRMED
- fn ThoughtTables<'a>::blame [pub] — crates/lance-graph-thought-git/src/spaces/reads.rs:139 CONFIRMED
- fn Checkout<'_,'_>::head [pub] — crates/lance-graph-thought-git/src/spaces/reads.rs:182 CONFIRMED
- fn Checkout<'_,'_>::read [pub] — crates/lance-graph-thought-git/src/spaces/reads.rs:190 CONFIRMED
- fn Checkout<'_,'_>::changed [pub] — crates/lance-graph-thought-git/src/spaces/reads.rs:197 CONFIRMED
- fn ThoughtTables<'_>::diff_generated [pub] cfg=test — crates/lance-graph-thought-git/src/spaces/reads.rs:598 CONFIRMED
- struct Lane [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/squash.rs:18 CONFIRMED
- fn Lane::new [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/squash.rs:25 CONFIRMED
- fn Lane::landed [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/squash.rs:32 CONFIRMED
- fn Lane::ops [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/squash.rs:38 CONFIRMED
- fn Lane::final_state [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/squash.rs:44 CONFIRMED
- enum Refusal [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/squash.rs:56 CONFIRMED
- struct Squashed [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/squash.rs:70 CONFIRMED
- fn Squashed::as_thought [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/squash.rs:81 CONFIRMED
- fn squash_gate [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/squash.rs:103 CONFIRMED
- enum Reader [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/squash.rs:186 CONFIRMED
- struct Witness [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/squash.rs:202 CONFIRMED
- enum ProtectedRefusal [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/squash.rs:210 CONFIRMED
- fn land_interleaved [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/squash.rs:221 CONFIRMED
- fn history_contradictions [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/squash.rs:256 CONFIRMED
- fn history_divergences [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/squash.rs:265 CONFIRMED
- fn history_multiplicity [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/squash.rs:274 CONFIRMED
- fn squashed_multiplicity [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/squash.rs:289 CONFIRMED
- fn protected_squash [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/squash.rs:300 CONFIRMED
- struct Bytes [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/squash.rs:354 CONFIRMED
- fn bytes [pub] cfg=feature="oracle" — crates/lance-graph-thought-git/src/squash.rs:367 CONFIRMED

## Imports from in-scope crates

### causal-edge
- use causal_edge::CausalEdge64 — crates/lance-graph-thought-git/src/resolve.rs:41 CONFIRMED
- use causal_edge::CausalEdge64 — crates/lance-graph-thought-git/src/slots.rs:34 CONFIRMED
### lance-graph-contract
- use lance_graph_contract::epistemic_state5::Certification3 — crates/lance-graph-thought-git/src/resolve.rs:42 CONFIRMED
- use lance_graph_contract::thought_lane — crates/lance-graph-thought-git/src/slots.rs:35 CONFIRMED
- use lance_graph_contract::thought_lane::ThoughtLane — crates/lance-graph-thought-git/src/slots.rs:35 CONFIRMED
- use lance_graph_contract::alpha::AlphaAddr — crates/lance-graph-thought-git/src/spaces.rs:33 CONFIRMED
- use lance_graph_contract::alpha::AlphaAllocation — crates/lance-graph-thought-git/src/spaces.rs:33 CONFIRMED
- use lance_graph_contract::alpha::AlphaMask — crates/lance-graph-thought-git/src/spaces.rs:33 CONFIRMED
- use lance_graph_contract::alpha::AlphaOverlay — crates/lance-graph-thought-git/src/spaces.rs:33 CONFIRMED
- use lance_graph_contract::canonical_node::NodeRow — crates/lance-graph-thought-git/src/spaces.rs:34 CONFIRMED
- use lance_graph_contract::class_view::ClassId — crates/lance-graph-thought-git/src/spaces.rs:35 CONFIRMED
- use lance_graph_contract::class_view::ClassView — crates/lance-graph-thought-git/src/spaces.rs:35 CONFIRMED
- use lance_graph_contract::lane_codec::EpiLaneClass — crates/lance-graph-thought-git/src/spaces.rs:36 CONFIRMED
- use lance_graph_contract::lane_codec::EpiLaneSpec — crates/lance-graph-thought-git/src/spaces.rs:36 CONFIRMED
- use lance_graph_contract::lane_codec::LaneWidth — crates/lance-graph-thought-git/src/spaces.rs:36 CONFIRMED
- use lance_graph_contract::canonical_node::EdgeBlock cfg=test — crates/lance-graph-thought-git/src/spaces.rs:896 CONFIRMED
- use lance_graph_contract::canonical_node::NodeGuid cfg=test — crates/lance-graph-thought-git/src/spaces.rs:896 CONFIRMED
- use lance_graph_contract::canonical_node::TailVariant cfg=test — crates/lance-graph-thought-git/src/spaces.rs:896 CONFIRMED
- use lance_graph_contract::lane_codec::CodeSpace cfg=test — crates/lance-graph-thought-git/src/spaces.rs:1270 CONFIRMED
- use lance_graph_contract::lane_codec::checked cfg=test — crates/lance-graph-thought-git/src/spaces.rs:1270 CONFIRMED
- use lance_graph_contract::ontology::DisplayTemplate cfg=test — crates/lance-graph-thought-git/src/spaces.rs:1271 CONFIRMED
- use lance_graph_contract::ontology::FieldRef cfg=test — crates/lance-graph-thought-git/src/spaces.rs:1271 CONFIRMED
- use lance_graph_contract::alpha::AlphaAllocation cfg=test — crates/lance-graph-thought-git/src/spaces/branch.rs:110 CONFIRMED
- use lance_graph_contract::canonical_node::EdgeBlock cfg=test — crates/lance-graph-thought-git/src/spaces/branch.rs:111 CONFIRMED
- use lance_graph_contract::canonical_node::NodeGuid cfg=test — crates/lance-graph-thought-git/src/spaces/branch.rs:111 CONFIRMED
- use lance_graph_contract::canonical_node::NodeRow cfg=test — crates/lance-graph-thought-git/src/spaces/branch.rs:111 CONFIRMED
- use lance_graph_contract::canonical_node::TailVariant cfg=test — crates/lance-graph-thought-git/src/spaces/branch.rs:111 CONFIRMED
- use lance_graph_contract::alpha::AlphaAddr — crates/lance-graph-thought-git/src/spaces/reads.rs:17 CONFIRMED
- use lance_graph_contract::alpha::AlphaMask — crates/lance-graph-thought-git/src/spaces/reads.rs:17 CONFIRMED
- use lance_graph_contract::alpha::AlphaAllocation cfg=test — crates/lance-graph-thought-git/src/spaces/reads.rs:208 CONFIRMED
- use lance_graph_contract::canonical_node::EdgeBlock cfg=test — crates/lance-graph-thought-git/src/spaces/reads.rs:209 CONFIRMED
- use lance_graph_contract::canonical_node::NodeGuid cfg=test — crates/lance-graph-thought-git/src/spaces/reads.rs:209 CONFIRMED
- use lance_graph_contract::canonical_node::NodeRow cfg=test — crates/lance-graph-thought-git/src/spaces/reads.rs:209 CONFIRMED
- use lance_graph_contract::canonical_node::TailVariant cfg=test — crates/lance-graph-thought-git/src/spaces/reads.rs:209 CONFIRMED
### lance-graph-planner
- use lance_graph_planner::persist_sink::CycleId cfg=feature="land" — crates/lance-graph-thought-git/src/spaces.rs:41 CONFIRMED
- use lance_graph_planner::persist_sink::MailboxId cfg=feature="land" — crates/lance-graph-thought-git/src/spaces.rs:41 CONFIRMED
- use lance_graph_planner::persist_sink::SweepSlot cfg=feature="land" — crates/lance-graph-thought-git/src/spaces.rs:41 CONFIRMED

## Calls

CALL_GRAPH=ARTIFACT_MISSING
- calls ARTIFACT_MISSING — no ruff_charon artifact for this crate UNKNOWN

## Architecture

- arch LaneBinding borrowed-by LaneBinding::borrow_all [CONFIRMED] validation=OK — crates/lance-graph-dt64/src/lane.rs:675 CONFIRMED
- arch LaneBinding checked-by LaneBinding::check [CONFIRMED] validation=OK — crates/lance-graph-dt64/src/lane.rs:453 CONFIRMED

Generated from Cargo manifests — extracted relationships only.

```mermaid
flowchart LR
  n3["causal-edge"]
  n26["halfka-feature-index"]
  n46["lance-graph-contract"]
  n48["lance-graph-dir-sim"]
  n52["lance-graph-flow"]
  n66["lance-graph-planner"]
  n78["lance-graph-thought-git"]
  n26 --> n78
  n48 --> n78
  n52 --> n78
  n78 --> n3
  n78 --> n46
  n78 --> n66
```
