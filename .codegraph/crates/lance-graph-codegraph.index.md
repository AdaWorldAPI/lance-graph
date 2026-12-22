# lance-graph-codegraph

crate: lance-graph-codegraph
path: crates/lance-graph-codegraph
workspace: excluded
digest: 0539656f8a591abf
evidence legend: ../index.md#evidence-legend

Generated; the code is the truth. See ../index.md.

## Depends on

- dep causal-edge normal — crates/lance-graph-codegraph/Cargo.toml:19 CONFIRMED
- dep lance-graph-contract normal — crates/lance-graph-codegraph/Cargo.toml:17 CONFIRMED
- dep lance-graph-dt64 normal — crates/lance-graph-codegraph/Cargo.toml:14 CONFIRMED
- dep lance-graph-mask-risc normal — crates/lance-graph-codegraph/Cargo.toml:16 CONFIRMED
- dep lance-graph-planner dev — crates/lance-graph-codegraph/Cargo.toml:26 CONFIRMED
- dep lance-graph-quack normal — crates/lance-graph-codegraph/Cargo.toml:15 CONFIRMED
- dep lance-graph-xlog normal — crates/lance-graph-codegraph/Cargo.toml:13 CONFIRMED
- dep ndarray normal — crates/lance-graph-codegraph/Cargo.toml:20 CONFIRMED
- dep tokio dev — crates/lance-graph-codegraph/Cargo.toml:27 CONFIRMED

## Depended on by

- rdep lance-graph-flow dev — crates/lance-graph-flow/Cargo.toml:49 CONFIRMED

## Public items

- const ROWS_VERSION [pub] — crates/lance-graph-codegraph/src/artifact.rs:23 CONFIRMED
- const NO_SPAN [pub] — crates/lance-graph-codegraph/src/artifact.rs:37 CONFIRMED
- const NO_ID [pub] — crates/lance-graph-codegraph/src/artifact.rs:40 CONFIRMED
- const P_DEFINES [pub] — crates/lance-graph-codegraph/src/artifact.rs:43 CONFIRMED
- const P_CALLS [pub] — crates/lance-graph-codegraph/src/artifact.rs:45 CONFIRMED
- const P_MAY [pub] — crates/lance-graph-codegraph/src/artifact.rs:47 CONFIRMED
- const P_UNRESOLVED [pub] — crates/lance-graph-codegraph/src/artifact.rs:49 CONFIRMED
- const P_PUBLIC [pub] — crates/lance-graph-codegraph/src/artifact.rs:51 CONFIRMED
- const P_IMPLEMENTS [pub] — crates/lance-graph-codegraph/src/artifact.rs:53 CONFIRMED
- const P_SYNTHETIC [pub] — crates/lance-graph-codegraph/src/artifact.rs:55 CONFIRMED
- const P_REFERENCES [pub] — crates/lance-graph-codegraph/src/artifact.rs:57 CONFIRMED
- const P_CRATE [pub] — crates/lance-graph-codegraph/src/artifact.rs:59 CONFIRMED
- const P_OTHER [pub] — crates/lance-graph-codegraph/src/artifact.rs:62 CONFIRMED
- fn pred_code [pub] — crates/lance-graph-codegraph/src/artifact.rs:78 CONFIRMED
- fn digest [pub] — crates/lance-graph-codegraph/src/artifact.rs:98 CONFIRMED
- struct FastHasher [pub] — crates/lance-graph-codegraph/src/artifact.rs:112 CONFIRMED
- type FastBuild [pub] — crates/lance-graph-codegraph/src/artifact.rs:143 CONFIRMED
- struct Symbols [pub] — crates/lance-graph-codegraph/src/artifact.rs:148 CONFIRMED
- fn Symbols::intern [pub] — crates/lance-graph-codegraph/src/artifact.rs:155 CONFIRMED
- fn Symbols::get [pub] — crates/lance-graph-codegraph/src/artifact.rs:166 CONFIRMED
- fn Symbols::name [pub] — crates/lance-graph-codegraph/src/artifact.rs:171 CONFIRMED
- fn Symbols::len [pub] — crates/lance-graph-codegraph/src/artifact.rs:176 CONFIRMED
- fn Symbols::is_empty [pub] — crates/lance-graph-codegraph/src/artifact.rs:181 CONFIRMED
- fn Symbols::absorb [pub] — crates/lance-graph-codegraph/src/artifact.rs:188 CONFIRMED
- trait Interner [pub] — crates/lance-graph-codegraph/src/artifact.rs:204 CONFIRMED
- struct SymbolStage [pub] — crates/lance-graph-codegraph/src/artifact.rs:238 CONFIRMED
- struct StagedNames [pub] — crates/lance-graph-codegraph/src/artifact.rs:245 CONFIRMED
- fn SymbolStage<'a>::new [pub] — crates/lance-graph-codegraph/src/artifact.rs:252 CONFIRMED
- fn SymbolStage<'a>::added [pub] — crates/lance-graph-codegraph/src/artifact.rs:261 CONFIRMED
- fn SymbolStage<'a>::into_names [pub] — crates/lance-graph-codegraph/src/artifact.rs:266 CONFIRMED
- struct Lanes [pub] — crates/lance-graph-codegraph/src/artifact.rs:303 CONFIRMED
- fn Lanes::len [pub] — crates/lance-graph-codegraph/src/artifact.rs:339 CONFIRMED
- fn Lanes::is_empty [pub] — crates/lance-graph-codegraph/src/artifact.rs:344 CONFIRMED
- fn Lanes::predicate_name [pub] — crates/lance-graph-codegraph/src/artifact.rs:349 CONFIRMED
- fn Lanes::digest_of [pub] — crates/lance-graph-codegraph/src/artifact.rs:361 CONFIRMED
- fn Lanes::residuals_of [pub] — crates/lance-graph-codegraph/src/artifact.rs:374 CONFIRMED
- fn Lanes::set_residuals [pub] — crates/lance-graph-codegraph/src/artifact.rs:379 CONFIRMED
- fn Lanes::unread_bodies_of [pub] — crates/lance-graph-codegraph/src/artifact.rs:388 CONFIRMED
- fn Lanes::set_unread_bodies [pub] — crates/lance-graph-codegraph/src/artifact.rs:396 CONFIRMED
- fn Lanes::all_unread_bodies [pub] — crates/lance-graph-codegraph/src/artifact.rs:404 CONFIRMED
- fn Lanes::crates [pub] — crates/lance-graph-codegraph/src/artifact.rs:409 CONFIRMED
- fn Lanes::drop_crate [pub] — crates/lance-graph-codegraph/src/artifact.rs:415 CONFIRMED
- fn Lanes::append [pub] — crates/lance-graph-codegraph/src/artifact.rs:460 CONFIRMED
- enum ResidualKind [pub] — crates/lance-graph-codegraph/src/artifact.rs:489 CONFIRMED
- const ResidualKind::ALL [pub] — crates/lance-graph-codegraph/src/artifact.rs:506 CONFIRMED
- fn ResidualKind::name [pub] — crates/lance-graph-codegraph/src/artifact.rs:515 CONFIRMED
- struct ResidualCounts [pub] — crates/lance-graph-codegraph/src/artifact.rs:537 CONFIRMED
- fn ResidualCounts::of [pub] — crates/lance-graph-codegraph/src/artifact.rs:541 CONFIRMED
- fn ResidualCounts::total [pub] — crates/lance-graph-codegraph/src/artifact.rs:546 CONFIRMED
- fn ResidualCounts::add [pub] — crates/lance-graph-codegraph/src/artifact.rs:551 CONFIRMED
- enum ResidualRefusal [pub] — crates/lance-graph-codegraph/src/artifact.rs:560 CONFIRMED
- fn refuse_placeholders [pub] — crates/lance-graph-codegraph/src/artifact.rs:592 CONFIRMED
- const RESIDUAL_SUFFIX [pub] — crates/lance-graph-codegraph/src/artifact.rs:620 CONFIRMED
- fn read_residuals [pub] — crates/lance-graph-codegraph/src/artifact.rs:624 CONFIRMED
- struct ResidualFile [pub] — crates/lance-graph-codegraph/src/artifact.rs:630 CONFIRMED
- fn read_residual_file [pub] — crates/lance-graph-codegraph/src/artifact.rs:641 CONFIRMED
- const BIN_SUFFIX [pub] — crates/lance-graph-codegraph/src/artifact.rs:689 CONFIRMED
- enum CrateSource [pub] — crates/lance-graph-codegraph/src/artifact.rs:693 CONFIRMED
- fn crate_source [pub] — crates/lance-graph-codegraph/src/artifact.rs:702 CONFIRMED
- fn read_crate_text [pub] — crates/lance-graph-codegraph/src/artifact.rs:712 CONFIRMED
- fn read_crate [pub] — crates/lance-graph-codegraph/src/artifact.rs:717 CONFIRMED
- fn read_dir [pub] — crates/lance-graph-codegraph/src/artifact.rs:727 CONFIRMED
- fn read_bin_as [pub] — crates/lance-graph-codegraph/src/artifact.rs:782 CONFIRMED
- fn dispatch_target [pub] — crates/lance-graph-codegraph/src/artifact.rs:874 CONFIRMED
- fn read_text [pub] — crates/lance-graph-codegraph/src/artifact.rs:912 CONFIRMED
- fn read_text_as [pub] — crates/lance-graph-codegraph/src/artifact.rs:922 CONFIRMED
- const HEADER_LEN [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:32 CONFIRMED
- const NO_ID [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:34 CONFIRMED
- mod tag [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:51 CONFIRMED
- const PRED_MAG [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:53 CONFIRMED
- const PRED_PRES [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:55 CONFIRMED
- const PRED_CB [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:57 CONFIRMED
- const GRADE_MAG [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:59 CONFIRMED
- const GRADE_PRES [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:61 CONFIRMED
- const GRADE_CB [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:63 CONFIRMED
- const FILE [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:65 CONFIRMED
- const FILE_PRES [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:67 CONFIRMED
- const FILE_CB [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:69 CONFIRMED
- const SUBJ [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:71 CONFIRMED
- const OBJ [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:73 CONFIRMED
- const MAYT [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:75 CONFIRMED
- const START [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:77 CONFIRMED
- const END [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:79 CONFIRMED
- const SYM_OFF [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:81 CONFIRMED
- const SYM_BLOB [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:83 CONFIRMED
- const SYM_HASH [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:85 CONFIRMED
- const SYM_OWNER [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:87 CONFIRMED
- const FUNDECL [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:89 CONFIRMED
- const OBJ_KIND_MAG [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:91 CONFIRMED
- const OBJ_KIND_PRES [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:93 CONFIRMED
- const PROV [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:95 CONFIRMED
- const ALL [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:97 CONFIRMED
- enum BinRefusal [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:125 CONFIRMED
- struct Header [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:226 CONFIRMED
- fn Header::parse [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:271 CONFIRMED
- fn Header::read [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:303 CONFIRMED
- fn Header::partial [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:310 CONFIRMED
- struct Prov [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:322 CONFIRMED
- struct CrateFile [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:808 CONFIRMED
- fn CrateFile::parse [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:822 CONFIRMED
- fn CrateFile::header [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:848 CONFIRMED
- fn CrateFile::n_rows [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:853 CONFIRMED
- fn CrateFile::n_symbols [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:858 CONFIRMED
- fn CrateFile::symbol [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:876 CONFIRMED
- fn CrateFile::sym_hash [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:885 CONFIRMED
- fn CrateFile::sym_owner [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:891 CONFIRMED
- fn CrateFile::subject [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:899 CONFIRMED
- fn CrateFile::object [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:904 CONFIRMED
- fn CrateFile::may_target [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:909 CONFIRMED
- fn CrateFile::predicate_id [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:917 CONFIRMED
- fn CrateFile::predicate [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:922 CONFIRMED
- fn CrateFile::grade [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:928 CONFIRMED
- fn CrateFile::file [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:934 CONFIRMED
- fn CrateFile::span [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:946 CONFIRMED
- fn CrateFile::fundecl [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:952 CONFIRMED
- fn CrateFile::obj_kind [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:960 CONFIRMED
- fn CrateFile::prov [pub] — crates/lance-graph-codegraph/src/artifact_bin.rs:965 CONFIRMED
- const CENSUS_SUFFIX [pub] — crates/lance-graph-codegraph/src/certificate.rs:68 CONFIRMED
- const RUNS_SUFFIX [pub] — crates/lance-graph-codegraph/src/certificate.rs:70 CONFIRMED
- const MAX_LANE [pub] — crates/lance-graph-codegraph/src/certificate.rs:79 CONFIRMED
- enum Route [pub] — crates/lance-graph-codegraph/src/certificate.rs:83 CONFIRMED
- fn Route::topology [pub] — crates/lance-graph-codegraph/src/certificate.rs:106 CONFIRMED
- struct Evidence [pub] — crates/lance-graph-codegraph/src/certificate.rs:118 CONFIRMED
- fn Evidence::certification [pub] — crates/lance-graph-codegraph/src/certificate.rs:134 CONFIRMED
- fn Evidence::state [pub] — crates/lance-graph-codegraph/src/certificate.rs:147 CONFIRMED
- fn Evidence::verus [pub] — crates/lance-graph-codegraph/src/certificate.rs:153 CONFIRMED
- enum CertificateRefusal [pub] — crates/lance-graph-codegraph/src/certificate.rs:166 CONFIRMED
- fn certify [pub] — crates/lance-graph-codegraph/src/certificate.rs:196 CONFIRMED
- fn read [pub] — crates/lance-graph-codegraph/src/certificate.rs:208 CONFIRMED
- struct Run [pub] — crates/lance-graph-codegraph/src/certificate.rs:226 CONFIRMED
- struct Certificate [pub] — crates/lance-graph-codegraph/src/certificate.rs:243 CONFIRMED
- fn open [pub] — crates/lance-graph-codegraph/src/certificate.rs:353 CONFIRMED
- struct Attached [pub] — crates/lance-graph-codegraph/src/certificate_store.rs:30 CONFIRMED
- enum AttachRefusal [pub] — crates/lance-graph-codegraph/src/certificate_store.rs:41 CONFIRMED
- struct Revision [pub] — crates/lance-graph-codegraph/src/certificate_store.rs:64 CONFIRMED
- fn Revision::read [pub] — crates/lance-graph-codegraph/src/certificate_store.rs:73 CONFIRMED
- fn Codegraph::attach_certificates [pub] — crates/lance-graph-codegraph/src/certificate_store.rs:116 CONFIRMED
- fn Codegraph::certificates_at [pub] — crates/lance-graph-codegraph/src/certificate_store.rs:160 CONFIRMED
- fn Codegraph::certified [pub] — crates/lance-graph-codegraph/src/certificate_store.rs:170 CONFIRMED
- struct Coverage [pub] — crates/lance-graph-codegraph/src/diag.rs:20 CONFIRMED
- fn Coverage::no_known_gap [pub] — crates/lance-graph-codegraph/src/diag.rs:35 CONFIRMED
- enum Kind [pub] — crates/lance-graph-codegraph/src/diag.rs:42 CONFIRMED
- enum Grade [pub] — crates/lance-graph-codegraph/src/diag.rs:55 CONFIRMED
- enum Qualifier [pub] — crates/lance-graph-codegraph/src/diag.rs:62 CONFIRMED
- enum FindingStatus [pub] — crates/lance-graph-codegraph/src/diag.rs:69 CONFIRMED
- enum Run [pub] — crates/lance-graph-codegraph/src/diag.rs:79 CONFIRMED
- enum CrateKind [pub] — crates/lance-graph-codegraph/src/diag.rs:98 CONFIRMED
- struct Finding [pub] — crates/lance-graph-codegraph/src/diag.rs:107 CONFIRMED
- fn Codegraph::coverage [pub] — crates/lance-graph-codegraph/src/diag.rs:137 CONFIRMED
- fn Codegraph::diagnostics [pub] — crates/lance-graph-codegraph/src/diag.rs:164 CONFIRMED
- const EFFECTS_SUFFIX [pub] — crates/lance-graph-codegraph/src/effects.rs:26 CONFIRMED
- enum EffectKind [pub] — crates/lance-graph-codegraph/src/effects.rs:30 CONFIRMED
- fn EffectKind::columns [pub] — crates/lance-graph-codegraph/src/effects.rs:42 CONFIRMED
- enum EffectClass [pub] — crates/lance-graph-codegraph/src/effects.rs:63 CONFIRMED
- fn EffectKind::class [pub] — crates/lance-graph-codegraph/src/effects.rs:76 CONFIRMED
- struct EffectsIdentity [pub] — crates/lance-graph-codegraph/src/effects.rs:93 CONFIRMED
- struct EffectSite [pub] — crates/lance-graph-codegraph/src/effects.rs:102 CONFIRMED
- struct Effect [pub] — crates/lance-graph-codegraph/src/effects.rs:113 CONFIRMED
- enum EffectsRefusal [pub] — crates/lance-graph-codegraph/src/effects.rs:125 CONFIRMED
- enum EffectAnswer [pub] — crates/lance-graph-codegraph/src/effects.rs:165 CONFIRMED
- struct Effects [pub] — crates/lance-graph-codegraph/src/effects.rs:176 CONFIRMED
- fn Effects::open [pub] — crates/lance-graph-codegraph/src/effects.rs:230 CONFIRMED
- fn Effects::crates [pub] — crates/lance-graph-codegraph/src/effects.rs:262 CONFIRMED
- fn Effects::identity [pub] — crates/lance-graph-codegraph/src/effects.rs:267 CONFIRMED
- fn Effects::rows [pub] — crates/lance-graph-codegraph/src/effects.rs:275 CONFIRMED
- fn Effects::of [pub] — crates/lance-graph-codegraph/src/effects.rs:281 CONFIRMED
- fn Effects::with_kind [pub] — crates/lance-graph-codegraph/src/effects.rs:296 CONFIRMED
- enum ReachGrade [pub] — crates/lance-graph-codegraph/src/effects.rs:303 CONFIRMED
- struct ReachedEffect [pub] — crates/lance-graph-codegraph/src/effects.rs:316 CONFIRMED
- enum ReachLimit [pub] — crates/lance-graph-codegraph/src/effects.rs:325 CONFIRMED
- struct Reached [pub] — crates/lance-graph-codegraph/src/effects.rs:359 CONFIRMED
- fn Reached<'_>::partial [pub] — crates/lance-graph-codegraph/src/effects.rs:369 CONFIRMED
- fn crate::Codegraph::effects_reached [pub] — crates/lance-graph-codegraph/src/effects.rs:382 CONFIRMED
- type Pos [pub] — crates/lance-graph-codegraph/src/graph.rs:20 CONFIRMED
- enum IntakeRefusal [pub] — crates/lance-graph-codegraph/src/graph.rs:24 CONFIRMED
- enum RunStatus [pub] — crates/lance-graph-codegraph/src/graph.rs:63 CONFIRMED
- const CALLS [pub] — crates/lance-graph-codegraph/src/graph.rs:71 CONFIRMED
- const NODE [pub] — crates/lance-graph-codegraph/src/graph.rs:73 CONFIRMED
- const MAY [pub] — crates/lance-graph-codegraph/src/graph.rs:75 CONFIRMED
- const IMPL [pub] — crates/lance-graph-codegraph/src/graph.rs:77 CONFIRMED
- const RCONF [pub] — crates/lance-graph-codegraph/src/graph.rs:79 CONFIRMED
- const RPOSS [pub] — crates/lance-graph-codegraph/src/graph.rs:81 CONFIRMED
- struct Codegraph [pub] — crates/lance-graph-codegraph/src/graph.rs:251 CONFIRMED
- struct RefreshStats [pub] — crates/lance-graph-codegraph/src/graph.rs:530 CONFIRMED
- enum RefreshRefusal [pub] — crates/lance-graph-codegraph/src/graph.rs:543 CONFIRMED
- struct PreparedRefresh [pub(crate)] — crates/lance-graph-codegraph/src/graph.rs:568 CONFIRMED
- fn Codegraph::open [pub] — crates/lance-graph-codegraph/src/graph.rs:585 CONFIRMED
- fn Codegraph::refresh_crate [pub] — crates/lance-graph-codegraph/src/graph.rs:719 CONFIRMED
- fn Codegraph::prepare_refresh [pub(crate)] — crates/lance-graph-codegraph/src/graph.rs:734 CONFIRMED
- fn Codegraph::commit_refresh [pub(crate)] — crates/lance-graph-codegraph/src/graph.rs:955 CONFIRMED
- fn Codegraph::refold [pub] — crates/lance-graph-codegraph/src/graph.rs:1073 CONFIRMED
- fn Codegraph::pos [pub] — crates/lance-graph-codegraph/src/graph.rs:1085 CONFIRMED
- fn Codegraph::symbol [pub] — crates/lance-graph-codegraph/src/graph.rs:1090 CONFIRMED
- fn Codegraph::id_of [pub] — crates/lance-graph-codegraph/src/graph.rs:1100 CONFIRMED
- fn Codegraph::pos_of_id [pub(crate)] — crates/lance-graph-codegraph/src/graph.rs:1105 CONFIRMED
- fn Codegraph::lanes [pub(crate)] — crates/lance-graph-codegraph/src/graph.rs:1110 CONFIRMED
- fn Codegraph::partial_crates [pub(crate)] — crates/lance-graph-codegraph/src/graph.rs:1115 CONFIRMED
- fn Codegraph::any_partial [pub(crate)] — crates/lance-graph-codegraph/src/graph.rs:1123 CONFIRMED
- fn Codegraph::words [pub] — crates/lance-graph-codegraph/src/graph.rs:1128 CONFIRMED
- fn Codegraph::mask_of [pub] — crates/lance-graph-codegraph/src/graph.rs:1133 CONFIRMED
- truncated (279 total), see symbols.tsv

## Imports from in-scope crates

### causal-edge
- use causal_edge::edge::CausalEdge64 — crates/lance-graph-codegraph/src/certificate.rs:57 CONFIRMED
### lance-graph-contract
- use lance_graph_contract::band_reading::EdgeProvenance — crates/lance-graph-codegraph/src/certificate.rs:58 CONFIRMED
- use lance_graph_contract::class_view::ClassId — crates/lance-graph-codegraph/src/certificate.rs:59 CONFIRMED
- use lance_graph_contract::epistemic_state5::Certification3 — crates/lance-graph-codegraph/src/certificate.rs:61 CONFIRMED
- use lance_graph_contract::epistemic_state5::Epi5Declarations — crates/lance-graph-codegraph/src/certificate.rs:61 CONFIRMED
- use lance_graph_contract::epistemic_state5::Epi5Gen — crates/lance-graph-codegraph/src/certificate.rs:61 CONFIRMED
- use lance_graph_contract::epistemic_state5::Epi5ReadError — crates/lance-graph-codegraph/src/certificate.rs:61 CONFIRMED
- use lance_graph_contract::epistemic_state5::EpistemicState5 — crates/lance-graph-codegraph/src/certificate.rs:61 CONFIRMED
- use lance_graph_contract::epistemic_state5::Topology2 — crates/lance-graph-codegraph/src/certificate.rs:61 CONFIRMED
- use lance_graph_contract::rail_geometry::RailAxis — crates/lance-graph-codegraph/src/certificate.rs:63 CONFIRMED
- use lance_graph_contract::class_view::ClassId — crates/lance-graph-codegraph/src/certificate_store.rs:21 CONFIRMED
- use lance_graph_contract::epistemic_state5::Certification3 — crates/lance-graph-codegraph/src/certificate_store.rs:22 CONFIRMED
- use lance_graph_contract::epistemic_state5::Epi5Declarations — crates/lance-graph-codegraph/src/certificate_store.rs:22 CONFIRMED
- use lance_graph_contract::epistemic_state5::Epi5ReadError — crates/lance-graph-codegraph/src/certificate_store.rs:22 CONFIRMED
- use lance_graph_contract::rail_geometry::RailAxis — crates/lance-graph-codegraph/src/certificate_store.rs:23 CONFIRMED
- use lance_graph_contract::hash::fnv1a — crates/lance-graph-codegraph/src/effects.rs:21 CONFIRMED
- use lance_graph_contract::epistemic_state5::Certification3 as C cfg=test — crates/lance-graph-codegraph/src/exo547_native_precursor.rs:29 CONFIRMED
- use lance_graph_contract::epistemic_state5::Epi5Declarations cfg=test — crates/lance-graph-codegraph/src/exo547_native_precursor.rs:29 CONFIRMED
- use lance_graph_contract::epistemic_state5::Epi5Reading cfg=test — crates/lance-graph-codegraph/src/exo547_native_precursor.rs:29 CONFIRMED
- use lance_graph_contract::rail_geometry::RailAxis cfg=test — crates/lance-graph-codegraph/src/exo547_native_precursor.rs:30 CONFIRMED
- use lance_graph_contract::class_view::ClassId cfg=test — crates/lance-graph-codegraph/src/exo547_native_precursor.rs:304 CONFIRMED
- use lance_graph_contract::class_view::ClassView cfg=test — crates/lance-graph-codegraph/src/exo547_native_precursor.rs:304 CONFIRMED
- use lance_graph_contract::class_view::WideFieldMask cfg=test — crates/lance-graph-codegraph/src/exo547_native_precursor.rs:304 CONFIRMED
- use lance_graph_contract::ontology::DisplayTemplate cfg=test — crates/lance-graph-codegraph/src/exo547_native_precursor.rs:305 CONFIRMED
- use lance_graph_contract::ontology::FieldRef cfg=test — crates/lance-graph-codegraph/src/exo547_native_precursor.rs:305 CONFIRMED
- use lance_graph_contract::set_rules::Population cfg=test — crates/lance-graph-codegraph/src/exo547_native_precursor.rs:306 CONFIRMED
- use lance_graph_contract::set_rules::Truth cfg=test — crates/lance-graph-codegraph/src/exo547_native_precursor.rs:306 CONFIRMED
- use lance_graph_contract::class_view::ClassId cfg=test — crates/lance-graph-codegraph/src/graph/publication.rs:13 CONFIRMED
- use lance_graph_contract::class_view::ClassView cfg=test — crates/lance-graph-codegraph/src/graph/publication.rs:13 CONFIRMED
- use lance_graph_contract::ontology::DisplayTemplate cfg=test — crates/lance-graph-codegraph/src/graph/publication.rs:14 CONFIRMED
- use lance_graph_contract::ontology::FieldRef cfg=test — crates/lance-graph-codegraph/src/graph/publication.rs:14 CONFIRMED
- use lance_graph_contract::scheduler::DatasetVersion cfg=test — crates/lance-graph-codegraph/src/graph/publication.rs:15 CONFIRMED
- use lance_graph_contract::hash::fnv1a — crates/lance-graph-codegraph/src/impact_report.rs:22 CONFIRMED
- use lance_graph_contract::scheduler::DatasetVersion cfg=test — crates/lance-graph-codegraph/src/lab_wal.rs:11 CONFIRMED
### lance-graph-dt64
- use lance_graph_dt64::dr::MapTable cfg=test — crates/lance-graph-codegraph/src/exo547_native_precursor.rs:31 CONFIRMED
- use lance_graph_dt64::dr::FrameRevisions cfg=test — crates/lance-graph-codegraph/src/exo547_native_precursor.rs:307 CONFIRMED
- use lance_graph_dt64::dr::FrameStore cfg=test — crates/lance-graph-codegraph/src/exo547_native_precursor.rs:307 CONFIRMED
- use lance_graph_dt64::AlgebraRef cfg=test — crates/lance-graph-codegraph/src/exo547_native_precursor.rs:309 CONFIRMED
- use lance_graph_dt64::Arg cfg=test — crates/lance-graph-codegraph/src/exo547_native_precursor.rs:309 CONFIRMED
- use lance_graph_dt64::BindStore cfg=test — crates/lance-graph-codegraph/src/exo547_native_precursor.rs:309 CONFIRMED
- use lance_graph_dt64::ClassSchema cfg=test — crates/lance-graph-codegraph/src/exo547_native_precursor.rs:309 CONFIRMED
- use lance_graph_dt64::Effect cfg=test — crates/lance-graph-codegraph/src/exo547_native_precursor.rs:309 CONFIRMED
- use lance_graph_dt64::Extent cfg=test — crates/lance-graph-codegraph/src/exo547_native_precursor.rs:309 CONFIRMED
- use lance_graph_dt64::LaneRefusal cfg=test — crates/lance-graph-codegraph/src/exo547_native_precursor.rs:309 CONFIRMED
- use lance_graph_dt64::view_class cfg=test — crates/lance-graph-codegraph/src/exo547_native_precursor.rs:309 CONFIRMED
- use lance_graph_dt64::MethodBinding cfg=test — crates/lance-graph-codegraph/src/exo547_native_precursor.rs:310 CONFIRMED
- use lance_graph_dt64::MethodId cfg=test — crates/lance-graph-codegraph/src/exo547_native_precursor.rs:310 CONFIRMED
- use lance_graph_dt64::Refusal cfg=test — crates/lance-graph-codegraph/src/exo547_native_precursor.rs:310 CONFIRMED
- use lance_graph_dt64::SchemaRev cfg=test — crates/lance-graph-codegraph/src/exo547_native_precursor.rs:310 CONFIRMED
- use lance_graph_dt64::SigRev cfg=test — crates/lance-graph-codegraph/src/exo547_native_precursor.rs:310 CONFIRMED
- use lance_graph_dt64::ValueDemand cfg=test — crates/lance-graph-codegraph/src/exo547_native_precursor.rs:310 CONFIRMED
- use lance_graph_dt64::dr::Axis — crates/lance-graph-codegraph/src/graph.rs:9 CONFIRMED
- use lance_graph_dt64::dr::LocalMap — crates/lance-graph-codegraph/src/graph.rs:9 CONFIRMED
- use lance_graph_dt64::dr::MapRefusal — crates/lance-graph-codegraph/src/graph.rs:9 CONFIRMED
- use lance_graph_dt64::dr::MapTable — crates/lance-graph-codegraph/src/graph.rs:9 CONFIRMED
- use lance_graph_dt64::dr::TileId — crates/lance-graph-codegraph/src/graph.rs:9 CONFIRMED
- use lance_graph_dt64::dr::Width — crates/lance-graph-codegraph/src/graph.rs:9 CONFIRMED
- use lance_graph_dt64::BindStore cfg=test — crates/lance-graph-codegraph/src/graph/publication.rs:16 CONFIRMED
- use lance_graph_dt64::ClassSchema cfg=test — crates/lance-graph-codegraph/src/graph/publication.rs:16 CONFIRMED
- use lance_graph_dt64::Extent cfg=test — crates/lance-graph-codegraph/src/graph/publication.rs:16 CONFIRMED
- use lance_graph_dt64::RouteVersion cfg=test — crates/lance-graph-codegraph/src/graph/publication.rs:16 CONFIRMED
- use lance_graph_dt64::SchemaRev cfg=test — crates/lance-graph-codegraph/src/graph/publication.rs:16 CONFIRMED
### lance-graph-planner
- use lance_graph_planner::persist_sink::CommitError cfg=test — crates/lance-graph-codegraph/src/graph/publication.rs:18 CONFIRMED
- use lance_graph_planner::persist_sink::CommitOutcome cfg=test — crates/lance-graph-codegraph/src/graph/publication.rs:18 CONFIRMED
- use lance_graph_planner::persist_sink::CycleFrame cfg=test — crates/lance-graph-codegraph/src/graph/publication.rs:18 CONFIRMED
- use lance_graph_planner::persist_sink::CycleId cfg=test — crates/lance-graph-codegraph/src/graph/publication.rs:18 CONFIRMED
- use lance_graph_planner::persist_sink::DetachedCycleBatch cfg=test — crates/lance-graph-codegraph/src/graph/publication.rs:18 CONFIRMED
- use lance_graph_planner::persist_sink::SweepSlot cfg=test — crates/lance-graph-codegraph/src/graph/publication.rs:18 CONFIRMED
- use lance_graph_planner::persist_sink::WalSink cfg=test — crates/lance-graph-codegraph/src/graph/publication.rs:18 CONFIRMED
- use lance_graph_planner::persist_sink::CommitError cfg=test — crates/lance-graph-codegraph/src/lab_wal.rs:13 CONFIRMED
- use lance_graph_planner::persist_sink::CommitOutcome cfg=test — crates/lance-graph-codegraph/src/lab_wal.rs:13 CONFIRMED
- use lance_graph_planner::persist_sink::CycleId cfg=test — crates/lance-graph-codegraph/src/lab_wal.rs:13 CONFIRMED
- use lance_graph_planner::persist_sink::DetachedCycleBatch cfg=test — crates/lance-graph-codegraph/src/lab_wal.rs:13 CONFIRMED
- use lance_graph_planner::persist_sink::FrameMeta cfg=test — crates/lance-graph-codegraph/src/lab_wal.rs:13 CONFIRMED
- use lance_graph_planner::persist_sink::LandedSlot cfg=test — crates/lance-graph-codegraph/src/lab_wal.rs:13 CONFIRMED
- use lance_graph_planner::persist_sink::SweepSlot cfg=test — crates/lance-graph-codegraph/src/lab_wal.rs:13 CONFIRMED
- use lance_graph_planner::persist_sink::WalSink cfg=test — crates/lance-graph-codegraph/src/lab_wal.rs:14 CONFIRMED
- use lance_graph_planner::persist_sink::WriteFailed cfg=test — crates/lance-graph-codegraph/src/lab_wal.rs:14 CONFIRMED
- use lance_graph_planner::persist_sink::CycleFrame cfg=test — crates/lance-graph-codegraph/src/lab_wal.rs:171 CONFIRMED
### lance-graph-xlog
- use lance_graph_xlog::cube::Cube cfg=test — crates/lance-graph-codegraph/src/exo547_native_precursor.rs:32 CONFIRMED
- use lance_graph_xlog::cube::CubeRefusal cfg=test — crates/lance-graph-codegraph/src/exo547_native_precursor.rs:32 CONFIRMED
- use lance_graph_xlog::cube::CubeStats cfg=test — crates/lance-graph-codegraph/src/exo547_native_precursor.rs:32 CONFIRMED
- use lance_graph_xlog::cube::ViewFoldRefusal cfg=test — crates/lance-graph-codegraph/src/exo547_native_precursor.rs:312 CONFIRMED
- use lance_graph_xlog::Word cfg=test — crates/lance-graph-codegraph/src/exo547_native_precursor.rs:313 CONFIRMED
- use lance_graph_xlog::cube::BaseClosure — crates/lance-graph-codegraph/src/graph.rs:10 CONFIRMED
- use lance_graph_xlog::cube::Cube — crates/lance-graph-codegraph/src/graph.rs:10 CONFIRMED
- use lance_graph_xlog::cube::CubeRefusal — crates/lance-graph-codegraph/src/graph.rs:10 CONFIRMED
- use lance_graph_xlog::cube::EdgeOp — crates/lance-graph-codegraph/src/graph.rs:10 CONFIRMED
- use lance_graph_xlog::cube::RelId — crates/lance-graph-codegraph/src/graph.rs:10 CONFIRMED
- use lance_graph_xlog::cube::StagedEdges — crates/lance-graph-codegraph/src/graph.rs:10 CONFIRMED
- use lance_graph_xlog::wide::WideRows — crates/lance-graph-codegraph/src/graph.rs:11 CONFIRMED
- use lance_graph_xlog::wide::WideStats — crates/lance-graph-codegraph/src/graph.rs:11 CONFIRMED
- use lance_graph_xlog::cube::CubeRefusal — crates/lance-graph-codegraph/src/query.rs:17 CONFIRMED
- use lance_graph_xlog::cube::RelId — crates/lance-graph-codegraph/src/query.rs:17 CONFIRMED
- use lance_graph_xlog::wide::WideRows — crates/lance-graph-codegraph/src/query.rs:18 CONFIRMED

## Calls

CALL_GRAPH=ARTIFACT_MISSING
- calls ARTIFACT_MISSING — no ruff_charon artifact for this crate UNKNOWN

## Architecture

- arch Quack lance-selective-read allow/block prefilter + attested range read [LAB] validation=OK — crates/crepe-plan-probe/examples/where_lance_arm.rs:45 LAB

Generated from Cargo manifests — extracted relationships only.

```mermaid
flowchart LR
  n3["causal-edge"]
  n43["lance-graph-codegraph"]
  n46["lance-graph-contract"]
  n49["lance-graph-dt64"]
  n57["lance-graph-mask-risc"]
  n68["lance-graph-quack"]
  n82["lance-graph-xlog"]
  n43 --> n3
  n43 --> n46
  n43 --> n49
  n43 --> n57
  n43 --> n68
  n43 --> n82
```
