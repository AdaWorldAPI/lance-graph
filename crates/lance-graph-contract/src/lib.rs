//! # lance-graph-contract — The Single Source of Truth
//!
//! Zero-dependency trait crate that defines the contract between:
//! - **lance-graph-planner** (implements these traits)
//! - **ladybug-rs** (calls Planner + CamPq + OrchestrationBridge)
//!
//! **EVICTED 2026-06-21 (operator):** `crewai-rust` and `n8n-rs` are NO LONGER
//! binding consumers of this contract — superseded by ladybug-rs + the in-tree
//! thinking-engine / planner. Their roles (agent orchestration, workflow DAG /
//! JIT styles) fold in-tree. Consequence: the contract is free to evolve without
//! a crewai/n8n multi-repo bump; only IN-TREE consumers (planner, callcenter,
//! smb-bridge, symbiont) gate API changes. Scattered `// replaces crewai-rust's
//! X` / `// n8n-rs calls Y` doc-comments below are retained as historical
//! PROVENANCE (not live consumer claims); `StepDomain::{Crew, N8n}` stay as
//! reserved-dormant routing tags (reserve-don't-reclaim). See EPIPHANIES
//! `E-CREWAI-N8N-EVICTED`.
//!
//! # Why This Exists
//!
//! Before this crate, each consumer duplicated thinking style enums,
//! field modulation structs, and query plan types. Now:
//!
//! ```text
//! ladybug-rs ───┐
//!               ├── depend on ──► lance-graph-contract (traits only)
//! in-tree ──────┘   (planner / callcenter / smb-bridge / symbiont)
//!
//! lance-graph-planner ──► implements lance-graph-contract traits
//! (crewai-rust / n8n-rs: EVICTED 2026-06-21 — no longer consumers)
//! ```
//!
//! # Module Layout
//!
//! - [`thinking`] — 36 thinking styles, 6 clusters, τ addresses, 23D vectors
//! - [`mul`] — MUL assessment (Dunning-Kruger, trust, flow, compass)
//! - [`plan`] — Query planning traits (PlanStrategy, PlanResult)
//! - [`cam`] — CAM-PQ distance contract (6-byte fingerprint ops)
//! - [`jit`] — JIT compilation contract (jitson template → kernel)
//! - [`orchestration`] — Bridge trait for single-binary routing
//! - [`nars`] — NARS inference types shared across all consumers
//! - [`collapse_gate`] — Per-row write airgap (`GateDecision`, `MergeMode`)
//! - [`cycle_accumulator`] — Per-cadence flush gate; absorbs the L1↔L3
//!   speed ratio. Distinct from `collapse_gate` per topology I-4.

pub mod cognition;
pub mod transaction;

pub mod a2a_blackboard;
pub mod action;
pub mod aiwar;
// Planner-facing algebra metadata (bound-computation PR 1): laws only, never merge.
pub mod algebra_law;
pub mod atoms;
pub mod attention_facet;
pub mod auth;
pub mod awareness_facet;
pub mod band_reading;
pub mod epistemic_state5;
// D-TEH-1: cross-tenant authorization injection point (moved from thinking-engine,
// seven items, zero-dep). Consumed by lance-graph-callcenter's UnifiedBridgeGate.
pub mod bridge_gate;
pub mod callcenter;
pub mod cam;
pub mod canonical_node;
pub mod causal_audit;
pub mod causal_witness;
pub mod certification;
pub mod class_view;
/// D-V3-W6a — classid adoption-scan counting logic (`ClassidForm`,
/// `classify_form`, `AdoptionCounts`, `count_adoption`). See
/// `.claude/v3/soa_layout/routing.md` §5.
pub mod classid_scan;
/// D-GV2-2 — per-family codebook (`family → Codebook`) over the v2 tail.
pub mod codebook;
pub mod codegen_manifest;
pub mod codegen_spine;
pub mod cognitive_palette;
pub mod cognitive_shader;
pub mod collapse_gate;
pub mod container;
pub mod content_store;
pub mod counterfactual;
pub mod crystal;
pub mod cycle_accumulator;
/// `SquishedDawg` (dict/dawg binary loader) — Tesseract dictionary word-graph
/// content store. See module docs for the `dawg.{h,cpp}` byte-parity scope.
pub mod dawg;
pub mod dismech_evidence;
pub mod dispatch_guard;
pub mod dispatch_mode;
pub mod distance;
/// D-GR-1 — `DocGraphQuery`, the zero-dep read surface over the calcified
/// document / fact graph. Implemented by the AriGraph carrier (graphrag
/// retrieval); consumed by OGAR `ogar-doc` through the contract. Carries the
/// D-GR-2 elevator-binding spec in its module docs.
pub mod doc_graph;
/// D-V3-W6a — DDL typed-emission counting logic (`TypedForm`,
/// `classify_ddl_type`, `EmissionCounts`, `count_emission`), sibling of
/// [`classid_scan`]. Requested by the op-nexgen consumer session.
pub mod emission_scan;
/// D-ACR-6 — the LE codec for the `EpisodicBasin` rail (references, never content).
pub mod episodic_basin;
pub mod episodic_edges;
pub mod escalation;
pub mod exploration;
pub mod external_membrane;
pub mod facet;
pub mod facet_schema;
pub mod faculty;
pub mod grammar;
pub mod graph_render;
pub mod hash;
pub mod head2head;
pub mod hhtl;
pub mod high_heel;
pub mod hotplug;
/// Four external identifier spaces materialized in one 96-bit facet payload,
/// joined at bake time (`4 × u24` contiguous — the G2 carving).
pub mod identity_quad;
pub mod jit;
pub mod kanban;
pub mod lane_codec;
pub mod lane_law;
pub mod legacy_outliers;
pub mod literal_graph;
pub mod mail;
pub mod manifest;
/// The HHTL / NARS / Moore value tenants: slot order, byte access, and the
/// MooreNars16 reading with its direction and witness refusals.
pub mod moore_tenant;
pub mod morton8x8;
pub mod mul;
pub mod nan_projection;
pub mod nars;
/// LSTM `Network` layer-graph structure — base-header parse + `FacetCascade` sink.
pub mod network;
/// Observer ⇄ PCS algebra beside [`qualia_profile`]: what an outside eye sees versus what a
/// state is from within, and the mirror loop over both. Channel assignment stays with the consumer.
pub mod observer_profile;
pub mod ocr;
/// D-OVC-1 — OGAR concept codebook (`0xDDCC` domain layout), wire-compat mirror.
pub mod ogar_codebook;
pub mod ontology;
pub mod ontology_warrant;
pub mod orchestration;
pub mod orchestration_mode;
/// D-DIAMOND-1 R2 — the ordered-lane witness (storage-attested, planner-consumed).
pub mod ordered_lane;
pub mod pearl_junction;
pub mod persona;
/// The PostgreSQL row polyfill contract: admitted types, lane encodings, the
/// absent spelling and the one cell writer (D-QSP-VROW, D-REGC-10).
pub mod pg_row;
pub mod plan;
pub mod property;
pub mod proprioception;
pub mod qualia;
/// ICC-style profile for felt states: the 219-row named-qualia table (PCS), palette index,
/// K residual, gamut + rendering intents, mix. See the module doc for the three spaces.
pub mod qualia_profile;
#[doc(hidden)]
pub mod qualia_profile_table;
pub mod rail_geometry;
pub mod rbac;
/// RBAC hot-plug: the [`hotplug`] pattern for authorization — a consumer's
/// `RbacPlug` const, the `RbacAuthority` trait, and the fail-closed `RbacBinding`.
pub mod rbac_plug;
pub mod register128;
pub mod tekamolo_facet;
pub use qualia::{
    axis_index, axis_label, qualia_to_state, QualiaI4_16D, QualiaVector, AXIS_LABELS, MIDPOINT,
    QUALIA_DIMS, QUALIA_I4_DIMS, QUALIA_I4_LABELS, ZERO,
};
pub mod alpha;
pub mod alpha_focus;
pub mod alpha_tunnel;
pub mod fusion;
pub mod materialize;
pub mod reasoning;
pub mod recipe_dispatch;
pub mod recipe_kernels;
pub mod recipe_loci;
pub mod recipe_substrate;
pub mod recipes;
/// `UnicharCompress` (recoder) keystone — the classid → ClassView → content
/// store → adapter wiring over [`unicharcompress::UnicharCompress`], sibling
/// of [`unicharset_adapter`]. See module docs for why a second class (whose
/// methods return sequences, not scalars) proves the dispatch is
/// class-agnostic.
pub mod recoder_adapter;
pub mod repository;
pub mod revision;
/// D-ACR-8 — reading the Heckhausen crossing from the focus of attention.
pub mod rubicon_witness;
pub mod rung_schedule;
pub mod savants;
pub mod scenario;
pub mod scheduler;
pub mod selection;
pub mod sensorium;
pub mod set_algebra;
/// D-RU-2 / U2: a batch of selections whose shared parts are named once
/// (`lets` over `set_algebra::SetExpr::Sym`). See module docs.
pub mod set_program;
/// D-CMR-6: guarded rewrite rules over measures (Count / Sum / ranges) and the
/// fixpoint driver. See module docs.
pub mod set_rules;
pub mod settlement;
/// D-BLW-5 payload-law DTO (`ShapeRankPayload`, `RemeasureKey`, `RemeasureLedger`) —
/// distribution shape × Prozentrang, never the raw statistic. See module docs.
pub mod shape_rank;
pub mod sigma_propagation;
pub mod sla;
pub mod soa_envelope;
pub mod soa_graph;
pub mod soa_view;
pub mod splat;
pub mod spog_tenants;
/// Standing-mask subscriptions (`dirty ∩ interest`) — one bitwise AND per
/// write, no query re-execution. See module docs for the composition rule.
pub mod standing_mask;
/// D-V3-W3a — compiled-template live-step selector (`Template × StepMask`),
/// sibling of `class_view::FieldMask`. Selection, never control flow.
pub mod step_mask;
pub mod style_family;
pub mod tax;
/// Zero-dep temporal point-of-view range filter (`VersionRange` + `TemporalPov`)
/// — the consumer-facing mirror of `lance-graph-planner::temporal`'s
/// `QueryReference`/`deinterlace` version-range vocabulary.
pub mod temporal_pov;
/// Per-tenant SoA update counters — debug instrumentation (feature `tenant-counters`).
pub mod tenant_counter;
pub mod thinking;
pub mod thought_atoms;
/// The thought-git lane a CE64 W field names: 0 main, 1..=63 live thoughts.
pub mod thought_lane;
pub mod unichar;
pub mod unicharcompress;
pub mod unicharset;
pub mod unicharset_adapter;
pub mod view_angle;
pub mod vsa;
pub mod wave_dispatch;
pub mod witness_fabric;
pub mod witness_table;
pub mod world_map;
pub mod world_model;

// Re-exports for the most commonly used collapse_gate types.
pub use canonical_node::{
    classid_read_mode, node_rows_from_le_bytes, EdgeBlock, EdgeCodecFlavor, GuidParts,
    KanbanTenant, NodeGuid, NodeRow, NodeRowPacket, ReadMode, ValueSchema, ValueTenant,
    VALUE_TENANTS,
};
pub use causal_witness::{
    CausalWitnessFacet, Locus, LOCUS_LABELS, NAMED_LOCI, WITNESS_LOCI, WITNESS_REGISTER_BYTES,
};
pub use class_view::{
    ClassId, ClassProjection, ClassView, FieldMask, RenderRow, ValueRow, WideFieldMask,
};
pub use collapse_gate::{GateDecision, MailboxId, MergeMode};
pub use doc_graph::{DocGraphQuery, ScoredId};
pub use episodic_edges::{EdgeRef, EpisodicEdges64};
pub use head2head::{CompetitionOutcome, Head2Head, WinnerCriterion};
pub use kanban::{ExecTarget, KanbanColumn, KanbanMove, RubiconTransitionError};
pub use ogar_codebook::{
    canonical_concept_domain, canonical_concept_id, classid_app_prefix, classid_concept,
    classid_concept_domain, render_classid, render_classid_for_concept, source_domain_concept,
    AppPrefix, ConceptDomain, LabelDTO, CODEBOOK,
};
pub use scheduler::{DatasetVersion, NextPhaseScheduler, VersionScheduler};
pub use soa_graph::{
    nearest_anchor, project_snapshot, AnchorHop, DomainSpec, ERP, FMA_ANATOMY, OSINT_GOTHAM,
    PROJECT,
};
pub use soa_view::{MailboxSoaOwner, MailboxSoaView};
pub use step_mask::StepMask;
pub use style_family::StyleFamily;
pub use view_angle::ViewAngle;
pub use witness_fabric::{
    absolute_agreement, belief_runs, elect_and_bind, elect_peers, elect_peers_lens,
    foresight_calibration, foresight_sample, is_opinion, opinion_strength, quorum_mantissa,
    quorum_mantissa_lens, resolve_chain, resolve_chain_lens, revision_trajectory,
    standing_wave_diagnosed, standing_wave_diagnosed_lens, standing_wave_grounded,
    standing_wave_grounded_lens, standing_wave_stratified, standing_wave_stratified_lens,
    suggest_reopening, superseded_runs, superseded_spread_sample, trajectory_of,
    trajectory_of_lens, BeliefRun, ChainResolution, ElectionReport, EscalateReason,
    ForesightSample, PeerElection, ReopeningEvidence, ReopeningReason, ReopeningSuggestion,
    RevisionTrajectory, TrajectorySignature, WaveGrounding, WitnessLens,
};
