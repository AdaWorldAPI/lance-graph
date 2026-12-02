//! Temporal epistemology + deinterlacing — query-time, planner-layer policy.
//!
//! ## The deinterlace problem
//!
//! Four producers write into the same Lance dataset, each on **its own clock**:
//!
//! | Interlaced frame | Its clock |
//! |---|---|
//! | **lance** (storage) | per-writer monotonic version stream |
//! | **surrealql** (schema) | `knowable_from` — when a class/field became defined |
//! | **ractor** (awareness) | each actor's own `V_ref` reading-horizon |
//! | **thinking** (cognition) | the Markov ±5 `CognitiveEventRow` trajectory |
//!
//! A naïve "read current state" yields a **combed frame** — object state from
//! writer A torn against a schema row from a stale writer B — exactly the
//! interlacing artifact in video. The hybrid-logical-clock tick
//! `(server_id, lance_version, hlc_tick)` is the **deinterlace key**: merge-sort
//! by it and every field's row lands on one timeline. The result *is* the
//! standing wave / kanban SoA — the causally-coherent projection a reader
//! deliberates over.
//!
//! ## Why this is the planner's job, not storage's
//!
//! Epistemology is a **query-level annotation, not storage**. The Lance versions
//! already carry the temporal information; the planner picks the policy (which
//! rung opts into which mode) and runs the per-row classification. None of these
//! types belong in `ogar-vocab` — they describe *how a reader saw a row at a
//! point in time*, not what a class *is*.
//!
//! ## Two causal axes
//!
//! - **TIME-causal** (this module): the HLC tick → [`classify`] → which row is
//!   contemporary at the reader's `V_ref`.
//! - **DATA-causal** (deferred; sourced from the SPO `ModelGraph`'s `depends_on`
//!   / `enables` edges): which rows must precede which. A row is truly *ready*
//!   only when it is both time-contemporary **and** its data-dependencies are
//!   satisfied. [`deinterlace`] exposes the seam; the closure is a deferred
//!   policy, not a shape change.
//!
//! ## Cross-server is type-visible, policy-deferred
//!
//! [`QueryReference`] carries `server_id` + `hlc_tick: Option<u64>` from day one,
//! so the single-server body can ignore them and the cross-server policy (peer-
//! Raft / cluster bus) wakes them up with **no breaking signature change** —
//! avoiding the `emitted_at_millis: u64` (decision #4) non-`Option` trap.
//!
//! ## Two temporal LAYERS (operator-ruled — do not conflate)
//!
//! `temporal.rs` deinterlaces on **two distinct axes**, and both are needed
//! before a durable kanban step can be trusted after a crash:
//!
//! - **Layer 1 — CAUSAL deinterlacing** ([`local_trajectories`],
//!   [`LocalCausalRow`]): the global durable log interleaves *every* owner's
//!   writes — `A@s0, C@s0, B@s0, A@s1`. Splitting it back into per-owner LOCAL
//!   chains — owner A's own `[A@s0, A@s1]`, with B's and C's rows *removed* from
//!   A's timeline — is what makes crash-replay in cast order possible. Answers
//!   *"what is owner A's own trajectory?"*
//! - **Layer 2 — EPISTEMIC projection** ([`classify`], [`deinterlace`]): given a
//!   trajectory, which rows may a reader at a given rung/horizon dispatch on
//!   (`Contemporary` / `Anachronistic` / `Spoiler` / `Unknowable`). Answers
//!   *"what may this reader know?"*
//!
//! They compose: layer 1 reconstructs an owner's local causal chain from the
//! interleaved log; layer 2 filters that chain by the reader's horizon. A crash
//! recovery reads the durable witnesses, runs layer 1 to find each owner's
//! pending tail, and re-applies in cast order (`persist_sink::recover_and_apply`).

use lance_graph_contract::collapse_gate::MailboxId;
use std::collections::BTreeMap;

/// A Lance dataset version — the storage frame's clock tick.
pub type LanceVersion = u64;

/// What a reader at a given rung is *allowed to know* while it deliberates.
/// Maps to the temporal-epistemology framework (`STRICT` / `AWARE` / `RETRO`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EpistemicMode {
    /// Only `CONTEMPORARY` rows (`row_version ≤ ref_version`). The default.
    Strict,
    /// May also use `ANACHRONISTIC` rows — hindsight from a future frame.
    Aware,
    /// May also take a `SPOILER` — an intentional `V_now` read past the
    /// horizon (rung 9+).
    Retro,
}

impl EpistemicMode {
    /// The initial rung → mode policy (tunable). Low rungs reason strictly in
    /// the present; mid rungs admit hindsight; top rungs may spoiler-read.
    #[must_use]
    pub fn for_rung(rung: u8) -> Self {
        match rung {
            0..=4 => EpistemicMode::Strict,
            5..=8 => EpistemicMode::Aware,
            _ => EpistemicMode::Retro,
        }
    }

    /// Whether a reader in this mode may dispatch on a row with the given
    /// [`TemporalStatus`]. `Unknowable` is never admitted (the class was not yet
    /// registered at the horizon).
    #[must_use]
    pub fn admits(self, status: TemporalStatus) -> bool {
        match status {
            TemporalStatus::Contemporary => true,
            TemporalStatus::Anachronistic => {
                matches!(self, EpistemicMode::Aware | EpistemicMode::Retro)
            }
            TemporalStatus::Spoiler => matches!(self, EpistemicMode::Retro),
            TemporalStatus::Unknowable => false,
        }
    }
}

/// The per-row deinterlace decision — how a reader at `V_ref` relates to a row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TemporalStatus {
    /// In-phase: `row_version ≤ ref_version` and the class was already knowable.
    Contemporary,
    /// A future frame's row (`row_version > ref_version`) — hindsight.
    Anachronistic,
    /// An intentional read past the horizon under `Retro` mode.
    Spoiler,
    /// The class's `knowable_from` is past the horizon — not yet knowable.
    Unknowable,
}

/// A reader's awareness reference — the lens [`classify`] reads a row through.
///
/// HLC-aware by construction: `server_id` + `hlc_tick` are carried so the
/// cross-server policy is a non-breaking addition. Single-server readers use
/// [`QueryReference::default`] (latest version, strict, rung 0, no HLC).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QueryReference {
    /// The reader's frame of reference (which writer's version line). `0` =
    /// single-server.
    pub server_id: u16,
    /// The `KnowledgeHorizon` — the Lance version the reader is pinned at.
    /// `u64::MAX` = "latest" (the single-server default).
    ///
    /// This is the reader-side **A_last** of the awareness-lag pair
    /// (operator T0.3 ruling): A_last = what the cognition had seen;
    /// W_write = the version its consequence became durable at;
    /// ΔV = `W_write.saturating_sub(A_last)` = how far the world moved while
    /// it was thinking. ΔV is derived from the two durable coordinates,
    /// never persisted, and is a version distance — wall-clock latency is an
    /// economics metric, not this. (Cross-server causal comparison stays
    /// HLC's job; ΔV lives inside ONE durable version history.)
    pub ref_version: LanceVersion,
    /// Cross-server causal tick; `None` single-server. Wakes up under the
    /// peer-Raft / cluster-bus policy (deferred).
    pub hlc_tick: Option<u64>,
    /// What the reader is allowed to know.
    pub mode: EpistemicMode,
    /// The reader's rung (drives [`EpistemicMode::for_rung`]).
    pub rung: u8,
}

impl Default for QueryReference {
    /// The single-server reading: "latest", strict, rung 0, no HLC.
    ///
    /// **⚠ NOT a knowledge horizon (F-QREF-STRICT, RP-SEAL Tier 0 / D2 L6).**
    /// The `u64::MAX` sentinel makes `row_version <= ref_version` universally
    /// true, so a `Strict` reader at the default admits EVERY row —
    /// including rows written after the read began. Strict-in-name-only: an
    /// UNBOUNDED observer, with zero hindsight protection. A reader that
    /// needs the epistemic guarantee must pin a CONCRETE observed head via
    /// [`QueryReference::at`]`(head, rung)` — the no-hindsight property is a
    /// property of `at` only. Resolving "latest" to a concrete head at
    /// construction (removing the sentinel from the comparison entirely) is
    /// the registered Tier-1 follow-on; changing `default()`'s semantics
    /// silently here would be the I-LEGACY same-name-different-behavior trap.
    fn default() -> Self {
        Self {
            server_id: 0,
            ref_version: u64::MAX,
            hlc_tick: None,
            mode: EpistemicMode::Strict,
            rung: 0,
        }
    }
}

impl QueryReference {
    /// Build a reference pinned at `ref_version` with the mode derived from
    /// `rung` (single-server: no HLC, `server_id` 0).
    #[must_use]
    pub fn at(ref_version: LanceVersion, rung: u8) -> Self {
        Self {
            server_id: 0,
            ref_version,
            hlc_tick: None,
            mode: EpistemicMode::for_rung(rung),
            rung,
        }
    }
}

/// Classify a row against a reader's reference — the per-row deinterlace
/// decision (the TIME-causal axis).
///
/// `Unknowable` if the class was not yet registered at the horizon; otherwise
/// `Contemporary` if in-phase; otherwise a future-frame row, which is a
/// `Spoiler` under `Retro` (an intentional peek) and `Anachronistic` otherwise.
#[must_use]
pub fn classify(
    row_version: LanceVersion,
    knowable_from: LanceVersion,
    v_ref: &QueryReference,
) -> TemporalStatus {
    if knowable_from > v_ref.ref_version {
        TemporalStatus::Unknowable
    } else if row_version <= v_ref.ref_version {
        TemporalStatus::Contemporary
    } else if matches!(v_ref.mode, EpistemicMode::Retro) {
        TemporalStatus::Spoiler
    } else {
        TemporalStatus::Anachronistic
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// DATA-causal axis — the depends-closure seam (type-visible, trivial body)
//
// Symmetric to the HLC split on the TIME axis: the `DependsClosure` hook is
// type-visible from day one; the single-server body is the trivial `NoDeps`
// impl. The real SPO source (ruff_*_spo `depends_on` / `reads_field`, weeks of
// producer work away) implements the trait without changing any signature here.
// Rubicon's `KausalSpec::Depends` guard talks to this trait, not to a producer —
// opaque, exactly as `CommitHook` is opaque to the membrane.
// ─────────────────────────────────────────────────────────────────────────────

/// One SPO data-dependency edge (`subject predicate object`) — e.g.
/// `("sale.order", "depends_on", "sale.order.line.price")`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DepEdge {
    /// The dependent subject (a canonical OGAR identity string — *not* an
    /// `ogar-vocab` type; the planner stays decoupled from the producer crate).
    pub subject: String,
    /// One of the SPO core's closed predicates (`depends_on` / `reads_field` / …).
    pub predicate: String,
    /// The depended-upon object.
    pub object: String,
}

/// A subject's data-dependency closure at a reference, plus whether it is
/// satisfied. The `DependsClosure` impl owns the satisfaction logic; this module
/// only consumes [`satisfied`](Self::satisfied).
#[derive(Debug, Clone)]
pub struct DepClosure {
    /// The edges that must hold for the subject to be data-causally ready.
    pub edges: Vec<DepEdge>,
    /// Whether those edges are satisfied at the reference. The trivial impl
    /// reports `true` (no deps); a real SPO-backed impl checks the edges
    /// against the deinterlaced state.
    pub satisfied: bool,
}

impl DepClosure {
    /// A satisfied, dependency-free closure — the trivial result.
    #[must_use]
    pub fn ready() -> Self {
        Self {
            edges: Vec::new(),
            satisfied: true,
        }
    }
}

/// The trivial/empty closure IS the ready case — `Default` matches
/// [`DepClosure::ready`] so `..Default::default()` and the `derive(Default)`
/// reflex don't silently produce `satisfied: false` (which would make
/// [`deinterlace`] drop every otherwise-contemporary row). Codex P2 on #468.
impl Default for DepClosure {
    fn default() -> Self {
        Self::ready()
    }
}

/// The DATA-causal axis seam. Returns the `depends_on` closure for `subject` at
/// `v_ref`. Implemented by the consumer against whatever SPO source it has
/// (in-memory ndjson, the lance SPO store, an HTTP query) — Rubicon's `Depends`
/// guard is one such impl.
pub trait DependsClosure {
    /// The dependency closure for `subject` as-of `v_ref`.
    fn closure_at(&self, subject: &str, v_ref: &QueryReference) -> DepClosure;
}

/// The trivial DATA-causal impl — no dependencies, always ready. The
/// single-server default until the SPO frontends emit real edges.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoDeps;

impl DependsClosure for NoDeps {
    fn closure_at(&self, _subject: &str, _v_ref: &QueryReference) -> DepClosure {
        DepClosure::ready()
    }
}

/// The two-axis classification of a row for a reader: its TIME-causal
/// [`TemporalStatus`] and its DATA-causal readiness.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Classification {
    /// The TIME-causal status (HLC axis).
    pub temporal: TemporalStatus,
    /// The DATA-causal readiness (depends-closure axis); `true` under `NoDeps`.
    pub data_ready: bool,
}

impl Classification {
    /// Whether a reader in `mode` may dispatch on this row — admitted on the
    /// time axis **and** ready on the data axis (the conjunction the standing
    /// wave requires under concurrent writers).
    #[must_use]
    pub fn dispatchable(&self, mode: EpistemicMode) -> bool {
        mode.admits(self.temporal) && self.data_ready
    }
}

/// Classify a row on **both** axes — the full deinterlace decision. Time-causal
/// via [`classify`]; data-causal via the [`DependsClosure`] hook (trivial under
/// [`NoDeps`]).
#[must_use]
pub fn classify_ready<D: DependsClosure>(
    subject: &str,
    row_version: LanceVersion,
    knowable_from: LanceVersion,
    v_ref: &QueryReference,
    deps: &D,
) -> Classification {
    Classification {
        temporal: classify(row_version, knowable_from, v_ref),
        data_ready: deps.closure_at(subject, v_ref).satisfied,
    }
}

/// A row that can be deinterlaced — exposes the clocks [`deinterlace`] merges on
/// plus its subject identity (for the data-causal closure lookup).
pub trait DeinterlaceRow {
    /// The subject's canonical identity (for the [`DependsClosure`] lookup).
    fn subject(&self) -> &str;
    /// The storage-frame clock (this row's Lance version).
    fn lance_version(&self) -> LanceVersion;
    /// The schema-frame clock (when this row's class became knowable). Sourced
    /// by `ogar-adapter-surrealql`'s `DEFINE TABLE` registration.
    fn knowable_from(&self) -> LanceVersion;
    /// The cross-server causal tick; `None` single-server.
    fn hlc_tick(&self) -> Option<u64> {
        None
    }
}

/// Deinterlace interlaced rows into the causally-coherent, *dispatchable* view
/// as-of `v_ref` — the standing-wave projection the reader deliberates over
/// (e.g. the `domain` a Rubicon `evaluate_guard` reads).
///
/// - Keeps only rows that are both mode-[`admitted`](EpistemicMode::admits) on
///   the TIME axis and data-ready on the DATA axis (via `deps`).
/// - Orders by the HLC tick when present (cross-server progressive scan),
///   falling back to `lance_version` (single-server).
///
/// Both deferred axes — cross-server HLC and the SPO `depends_on` closure — are
/// type-visible here; their bodies are trivial (`hlc_tick == None`, `NoDeps`)
/// until the cluster bus and the SPO frontends land. No signature changes when
/// they do.
///
/// **Copies every admitted row.** Prefer [`deinterlace_indices`], which returns
/// positions into `rows` and leaves the rows where they are.
#[must_use]
pub fn deinterlace<R, D>(rows: &[R], v_ref: &QueryReference, deps: &D) -> Vec<R>
where
    R: DeinterlaceRow + Clone,
    D: DependsClosure,
{
    deinterlace_indices(rows, v_ref, deps)
        .into_iter()
        .map(|i| rows[i as usize].clone())
        .collect()
}

/// [`deinterlace`] without copying rows: the positions in `rows` of the
/// dispatchable rows, in deinterlace order. Four bytes per admitted row.
///
/// # Panics
/// If `rows` holds more than `u32::MAX` rows.
#[must_use]
pub fn deinterlace_indices<R, D>(rows: &[R], v_ref: &QueryReference, deps: &D) -> Vec<u32>
where
    R: DeinterlaceRow,
    D: DependsClosure,
{
    assert!(
        u32::try_from(rows.len()).is_ok(),
        "more than u32::MAX rows; the index forms address rows with u32"
    );
    let mut out: Vec<u32> = (0..rows.len() as u32)
        .filter(|&i| {
            let r = &rows[i as usize];
            classify_ready(
                r.subject(),
                r.lance_version(),
                r.knowable_from(),
                v_ref,
                deps,
            )
            .dispatchable(v_ref.mode)
        })
        .collect();
    // Falls back to the row's own lance_version when no HLC tick is present
    // (single-server / legacy rows) — NOT to 0, which would force every
    // missing-HLC row ahead of all HLC rows regardless of its version (Codex
    // P2 on #468; honors the documented "fallback to lance_version").
    // Stable sort: equal keys keep their input order, as before.
    out.sort_by_key(|&i| {
        let r = &rows[i as usize];
        (
            r.hlc_tick().unwrap_or_else(|| r.lance_version()),
            r.lance_version(),
        )
    });
    out
}

// ─────────────────────────────────────────────────────────────────────────────
// LAYER 1 — CAUSAL DEINTERLACING (global interleaved durable log → per-owner
// local trajectories). Distinct from the layer-2 epistemic projection above:
// layer 2 asks *what a reader may see*; layer 1 asks *what one owner actually
// did, in its own order*. The interleaved global log
//     A@s0, C@s0, B@s0, A@s1
// yields owner A's LOCAL chain [A@s0, A@s1] — B's and C's rows are REMOVED from
// A's timeline (deinterlaced away), not merely reordered. This is the read
// crash-recovery runs to find each owner's pending durable tail.
// ─────────────────────────────────────────────────────────────────────────────

/// A row in the global durable log carrying its owner-local causal coordinates —
/// WHO wrote it and WHERE in that owner's own cast sequence.
///
/// The layer-1 counterpart of [`DeinterlaceRow`]: where `DeinterlaceRow` exposes
/// the *epistemic* clocks (lance version / knowable-from / HLC), this exposes the
/// *causal* coordinates (owner + cast sequence) that split the interleaved stream
/// into per-owner local chains. The in-crate implementor is
/// `chain_replay::ReplayTraceRow`. The durable persistence side
/// (`persist_sink::LandedSlot`, read back by `WalSink::scan_sealed`) carries the
/// matching coordinates — `slot.owner` and `slot.stream_position` — but does not
/// implement this trait itself.
pub trait LocalCausalRow {
    /// The mailbox that owns this row — the deinterlace grouping key.
    fn owner(&self) -> MailboxId;
    /// The owner-local ordering key WITHIN one owner's trajectory. Cross-owner
    /// values are never compared; only rows sharing an `owner()` are ordered
    /// against each other.
    ///
    /// PRECONDITION: **unique and monotonic per owner, ACROSS process restarts.**
    /// [`local_trajectories`]'s sort is stable, so two rows of one owner sharing a
    /// `cast_seq` keep their global arrival order — a tie-break that makes replay
    /// order depend on scan order. A per-process counter (e.g. `BatchWriter`'s
    /// `CastId`, which resets to 0 on restart) is therefore NOT a valid key:
    /// different writer lifetimes collide. Use a durable position instead:
    /// `persist_sink::SweepSlot::stream_position`, whose contract is "monotonic
    /// per owner ACROSS cycles" and which survives in every sealed
    /// `persist_sink::LandedSlot` (`persist_sink::recover_and_apply` replays by
    /// `(cycle, stream_position)`).
    fn cast_seq(&self) -> u64;
}

/// Layer-1 causal deinterlacing: split a globally-interleaved durable stream into
/// per-owner LOCAL trajectories, each ordered by the owner's own `cast_seq`.
///
/// The global order `A@s0, C@s0, B@s0, A@s1` yields
/// `{A: [A@s0, A@s1], B: [B@s0], C: [C@s0]}` — every owner's interleaved
/// neighbours are removed from its timeline, and each timeline is put back into
/// the owner's own cast order (the crash-replay order). Returns a `BTreeMap` so
/// owners iterate deterministically.
///
/// **Copies every row.** Prefer [`local_trajectories_indices`].
#[must_use]
pub fn local_trajectories<R: LocalCausalRow + Clone>(global: &[R]) -> BTreeMap<MailboxId, Vec<R>> {
    local_trajectories_indices(global)
        .into_iter()
        .map(|(owner, ix)| {
            (
                owner,
                ix.into_iter().map(|i| global[i as usize].clone()).collect(),
            )
        })
        .collect()
}

/// [`local_trajectories`] without copying rows: per owner, the positions in
/// `global` of that owner's rows in `cast_seq` order.
#[must_use]
pub fn local_trajectories_indices<R: LocalCausalRow>(
    global: &[R],
) -> BTreeMap<MailboxId, Vec<u32>> {
    assert!(
        u32::try_from(global.len()).is_ok(),
        "more than u32::MAX rows; the index forms address rows with u32"
    );
    let mut by_owner: BTreeMap<MailboxId, Vec<u32>> = BTreeMap::new();
    for (i, row) in global.iter().enumerate() {
        by_owner.entry(row.owner()).or_default().push(i as u32);
    }
    for ix in by_owner.values_mut() {
        ix.sort_by_key(|&i| global[i as usize].cast_seq());
    }
    by_owner
}

/// Owner `owner`'s local trajectory alone — the crash-recovery read for ONE
/// owner. Filters the interleaved global stream to that owner's rows and orders
/// them by `cast_seq`. Equivalent to `local_trajectories(global).remove(&owner)`
/// but without materialising the other owners' chains.
///
/// **Copies the owner's rows.** Prefer [`local_trajectory_indices_of`].
#[must_use]
pub fn local_trajectory_of<R: LocalCausalRow + Clone>(global: &[R], owner: MailboxId) -> Vec<R> {
    local_trajectory_indices_of(global, owner)
        .into_iter()
        .map(|i| global[i as usize].clone())
        .collect()
}

/// [`local_trajectory_of`] without copying rows: the positions in `global` of
/// `owner`'s rows in `cast_seq` order.
#[must_use]
pub fn local_trajectory_indices_of<R: LocalCausalRow>(global: &[R], owner: MailboxId) -> Vec<u32> {
    assert!(
        u32::try_from(global.len()).is_ok(),
        "more than u32::MAX rows; the index forms address rows with u32"
    );
    let mut chain: Vec<u32> = (0..global.len() as u32)
        .filter(|&i| global[i as usize].owner() == owner)
        .collect();
    chain.sort_by_key(|&i| global[i as usize].cast_seq());
    chain
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Debug, PartialEq)]
    struct Row {
        subj: String,
        v: LanceVersion,
        knowable: LanceVersion,
        hlc: Option<u64>,
    }
    impl Row {
        fn new(v: LanceVersion, knowable: LanceVersion, hlc: Option<u64>) -> Self {
            Self {
                subj: "ogit-erp/sale.order/1".into(),
                v,
                knowable,
                hlc,
            }
        }
    }
    impl DeinterlaceRow for Row {
        fn subject(&self) -> &str {
            &self.subj
        }
        fn lance_version(&self) -> LanceVersion {
            self.v
        }
        fn knowable_from(&self) -> LanceVersion {
            self.knowable
        }
        fn hlc_tick(&self) -> Option<u64> {
            self.hlc
        }
    }

    /// A `DependsClosure` that reports nothing satisfied — the DATA-causal axis
    /// actively blocking otherwise time-contemporary rows.
    struct BlockDeps;
    impl DependsClosure for BlockDeps {
        fn closure_at(&self, subject: &str, _v: &QueryReference) -> DepClosure {
            DepClosure {
                edges: vec![DepEdge {
                    subject: subject.to_string(),
                    predicate: "depends_on".into(),
                    object: "unmet".into(),
                }],
                satisfied: false,
            }
        }
    }

    /// A minimal [`LocalCausalRow`] — owner + owner-local cast sequence, plus a
    /// `tag` to make the surviving order observable.
    #[derive(Clone, Debug, PartialEq)]
    struct CausalRow {
        owner: MailboxId,
        seq: u64,
        tag: &'static str,
    }
    impl LocalCausalRow for CausalRow {
        fn owner(&self) -> MailboxId {
            self.owner
        }
        fn cast_seq(&self) -> u64 {
            self.seq
        }
    }

    /// LAYER-1 FALSIFIER (operator): the interleaved global log
    /// `A@s0, C@s0, B@s0, A@s1` must yield owner A's LOCAL chain `[A@s0, A@s1]` —
    /// C's and B's interleaved rows REMOVED from A's timeline, not reordered into
    /// it. Vacuity guard: A's chain must be strictly shorter than the global log
    /// (the other owners' rows were actually dropped, not merely sorted).
    #[test]
    fn layer1_deinterlaces_interleaved_global_log_into_owner_local_chain() {
        const A: MailboxId = 40;
        const B: MailboxId = 41;
        const C: MailboxId = 42;
        // Global durable-log order, exactly the operator's example.
        let global = vec![
            CausalRow {
                owner: A,
                seq: 0,
                tag: "A@s0",
            },
            CausalRow {
                owner: C,
                seq: 0,
                tag: "C@s0",
            },
            CausalRow {
                owner: B,
                seq: 0,
                tag: "B@s0",
            },
            CausalRow {
                owner: A,
                seq: 1,
                tag: "A@s1",
            },
        ];

        let a_chain = local_trajectory_of(&global, A);
        assert_eq!(
            a_chain.iter().map(|r| r.tag).collect::<Vec<_>>(),
            vec!["A@s0", "A@s1"],
            "owner A's local trajectory is its own two casts, deinterlaced",
        );
        assert!(
            a_chain.len() < global.len(),
            "the other owners' interleaved rows were REMOVED from A's timeline, not reordered",
        );
        // The same via the all-owners split.
        let all = local_trajectories(&global);
        assert_eq!(all.len(), 3, "three distinct owners");
        assert_eq!(
            all[&A].iter().map(|r| r.tag).collect::<Vec<_>>(),
            vec!["A@s0", "A@s1"]
        );
        assert_eq!(
            all[&B].iter().map(|r| r.tag).collect::<Vec<_>>(),
            vec!["B@s0"]
        );
        assert_eq!(
            all[&C].iter().map(|r| r.tag).collect::<Vec<_>>(),
            vec!["C@s0"]
        );
    }

    /// LAYER-1 FALSIFIER (operator): within ONE owner, replay order is the cast
    /// sequence, even when the durable log stored the casts out of order (a WAL
    /// that interleaved a later batch ahead of an earlier one). Falsifiable: the
    /// global log is deliberately seq-descending, so a no-op (identity) pass
    /// would produce the wrong order.
    #[test]
    fn layer1_orders_one_owners_chain_by_cast_seq_not_log_order() {
        const A: MailboxId = 7;
        let global = vec![
            CausalRow {
                owner: A,
                seq: 2,
                tag: "third",
            },
            CausalRow {
                owner: A,
                seq: 0,
                tag: "first",
            },
            CausalRow {
                owner: A,
                seq: 1,
                tag: "second",
            },
        ];
        let chain = local_trajectory_of(&global, A);
        assert_eq!(
            chain.iter().map(|r| r.tag).collect::<Vec<_>>(),
            vec!["first", "second", "third"],
            "replay follows cast_seq, not the (scrambled) durable-log order",
        );
    }

    /// D-WAL-7: the index forms select exactly the rows the copying forms
    /// return, in the same order, and never clone a row.
    #[test]
    fn index_forms_match_the_copying_forms_without_cloning() {
        use std::cell::Cell;
        thread_local!(static CLONES: Cell<usize> = const { Cell::new(0) });
        #[derive(Debug, PartialEq)]
        struct Counted(Row);
        impl Clone for Counted {
            fn clone(&self) -> Self {
                CLONES.with(|c| c.set(c.get() + 1));
                Counted(self.0.clone())
            }
        }
        impl DeinterlaceRow for Counted {
            fn subject(&self) -> &str {
                self.0.subject()
            }
            fn lance_version(&self) -> LanceVersion {
                self.0.v
            }
            fn knowable_from(&self) -> LanceVersion {
                self.0.knowable
            }
            fn hlc_tick(&self) -> Option<u64> {
                self.0.hlc
            }
        }
        let rows: Vec<Counted> = (0..40u64)
            .map(|i| {
                Counted(Row::new(
                    (i * 37) % 50,
                    i % 7,
                    (i % 3 == 0).then_some(i * 11 % 60),
                ))
            })
            .collect();
        let v_ref = QueryReference::at(30, 0);
        CLONES.with(|c| c.set(0));
        let ix = deinterlace_indices(&rows, &v_ref, &NoDeps);
        assert_eq!(CLONES.with(Cell::get), 0, "the index form clones nothing");
        let copied = deinterlace(&rows, &v_ref, &NoDeps);
        assert!(
            !ix.is_empty() && ix.len() < rows.len(),
            "the filter admits some, not all"
        );
        let via_ix: Vec<&Counted> = ix.iter().map(|&i| &rows[i as usize]).collect();
        assert_eq!(via_ix, copied.iter().collect::<Vec<_>>());

        let global: Vec<CausalRow> = (0..30u64)
            .map(|i| CausalRow {
                owner: (i % 3) as MailboxId,
                seq: (i * 7) % 11,
                tag: "x",
            })
            .collect();
        let by_ix = local_trajectories_indices(&global);
        let by_copy = local_trajectories(&global);
        assert_eq!(by_ix.len(), by_copy.len());
        for (owner, ix) in &by_ix {
            let got: Vec<&CausalRow> = ix.iter().map(|&i| &global[i as usize]).collect();
            assert_eq!(got, by_copy[owner].iter().collect::<Vec<_>>());
            assert_eq!(*ix, local_trajectory_indices_of(&global, *owner));
        }
    }

    #[test]
    fn for_rung_policy() {
        assert_eq!(EpistemicMode::for_rung(0), EpistemicMode::Strict);
        assert_eq!(EpistemicMode::for_rung(4), EpistemicMode::Strict);
        assert_eq!(EpistemicMode::for_rung(5), EpistemicMode::Aware);
        assert_eq!(EpistemicMode::for_rung(8), EpistemicMode::Aware);
        assert_eq!(EpistemicMode::for_rung(9), EpistemicMode::Retro);
        assert_eq!(EpistemicMode::for_rung(255), EpistemicMode::Retro);
    }

    #[test]
    fn classify_time_axis() {
        let strict = QueryReference::at(100, 0);
        // in-phase
        assert_eq!(classify(50, 10, &strict), TemporalStatus::Contemporary);
        assert_eq!(classify(100, 100, &strict), TemporalStatus::Contemporary);
        // class not yet knowable at the horizon
        assert_eq!(classify(50, 101, &strict), TemporalStatus::Unknowable);
        // a future-frame row, strict reader → Anachronistic
        assert_eq!(classify(101, 10, &strict), TemporalStatus::Anachronistic);
        // same future row, retro reader → Spoiler
        let retro = QueryReference::at(100, 9);
        assert_eq!(classify(101, 10, &retro), TemporalStatus::Spoiler);
    }

    #[test]
    fn admits_per_mode() {
        assert!(EpistemicMode::Strict.admits(TemporalStatus::Contemporary));
        assert!(!EpistemicMode::Strict.admits(TemporalStatus::Anachronistic));
        assert!(EpistemicMode::Aware.admits(TemporalStatus::Anachronistic));
        assert!(!EpistemicMode::Aware.admits(TemporalStatus::Spoiler));
        assert!(EpistemicMode::Retro.admits(TemporalStatus::Spoiler));
        // Unknowable is never admitted.
        for m in [
            EpistemicMode::Strict,
            EpistemicMode::Aware,
            EpistemicMode::Retro,
        ] {
            assert!(!m.admits(TemporalStatus::Unknowable));
        }
    }

    #[test]
    fn deinterlace_filters_and_orders_single_server() {
        // Reference at version 100, strict (rung 0).
        let v_ref = QueryReference::at(100, 0);
        let rows = vec![
            Row::new(30, 10, None),  // contemporary
            Row::new(150, 10, None), // anachronistic → dropped (strict)
            Row::new(20, 200, None), // unknowable → dropped
            Row::new(10, 5, None),   // contemporary
        ];
        let out = deinterlace(&rows, &v_ref, &NoDeps);
        // Only the two contemporary rows survive, ordered by version.
        assert_eq!(out.iter().map(|r| r.v).collect::<Vec<_>>(), vec![10, 30]);
    }

    #[test]
    fn data_causal_axis_can_drop_time_contemporary_rows() {
        // A row can be in-phase on the TIME axis yet not data-ready — the
        // conjunction is what the standing wave requires under concurrent writers.
        let v_ref = QueryReference::at(100, 0);
        let rows = vec![Row::new(30, 10, None)]; // time-contemporary
        assert_eq!(deinterlace(&rows, &v_ref, &NoDeps).len(), 1); // ready under NoDeps
        assert_eq!(deinterlace(&rows, &v_ref, &BlockDeps).len(), 0); // blocked on data axis

        let c = classify_ready("s", 30, 10, &v_ref, &BlockDeps);
        assert_eq!(c.temporal, TemporalStatus::Contemporary);
        assert!(!c.data_ready);
        assert!(!c.dispatchable(v_ref.mode));
    }

    #[test]
    fn deinterlace_hlc_orders_across_frames() {
        // Two frames interlaced; HLC tick is the deinterlace key (cross-server
        // progressive scan). All contemporary, admitted under strict.
        let v_ref = QueryReference {
            ref_version: 1000,
            ..QueryReference::default()
        };
        let rows = vec![
            Row::new(900, 1, Some(3)),
            Row::new(100, 1, Some(1)),
            Row::new(500, 1, Some(2)),
        ];
        let out = deinterlace(&rows, &v_ref, &NoDeps);
        // Ordered by hlc, NOT by per-frame lance_version.
        assert_eq!(
            out.iter().map(|r| r.hlc.unwrap()).collect::<Vec<_>>(),
            vec![1, 2, 3]
        );
    }

    #[test]
    fn query_reference_default_is_single_server_latest() {
        let q = QueryReference::default();
        assert_eq!(q.server_id, 0);
        assert_eq!(q.ref_version, u64::MAX);
        assert_eq!(q.hlc_tick, None);
        assert_eq!(q.mode, EpistemicMode::Strict);
    }

    /// F-QREF-STRICT (RP-SEAL Tier 0, operator §0: "historical visibility is
    /// a QueryReference projection"). The test above pins the default's
    /// VALUES; this one pins the CONSEQUENCE, two-sided (D2 L6):
    ///
    /// - **The leak, observable:** under `default()` — `Strict` in name — a
    ///   row from a FUTURE frame (written after any concrete head a reader
    ///   could have observed) classifies `Contemporary`. The `u64::MAX`
    ///   sentinel is not a horizon; a Strict default reader has zero
    ///   hindsight protection. Pinned as a documented limitation: if this
    ///   arm ever flips, `default()`'s semantics changed and the migration
    ///   note on it must be rewritten in the same commit.
    /// - **The protection exists and works:** the SAME future row under
    ///   `QueryReference::at(head, 0)` — Strict at a concrete observed head —
    ///   classifies `Anachronistic` (rejected), while an in-horizon row stays
    ///   `Contemporary`. The projection is real; only the sentinel opts out.
    #[test]
    fn f_qref_strict_default_admits_future_rows_a_concrete_head_rejects_them() {
        let head: LanceVersion = 1_000; // the concrete observed head
        let future_row: LanceVersion = head + 1; // written after the read began
        let knowable = 0; // class registered from the start — isolates the axis

        // Anti-vacuity: the protected arm must genuinely run Strict.
        assert_eq!(EpistemicMode::for_rung(0), EpistemicMode::Strict);

        // The leak: Strict default admits the future row.
        let unbounded = QueryReference::default();
        assert_eq!(
            classify(future_row, knowable, &unbounded),
            TemporalStatus::Contemporary,
            "documented limitation: the default's MAX sentinel admits future \
             rows even under Strict — it is an unbounded observer, not a horizon",
        );

        // The projection: Strict at a concrete head rejects the same row…
        let pinned = QueryReference::at(head, 0);
        assert_eq!(
            classify(future_row, knowable, &pinned),
            TemporalStatus::Anachronistic,
            "a concrete head gives the no-hindsight guarantee",
        );
        // …and still admits in-horizon rows (the guard discriminates; it does
        // not fire on everything).
        assert_eq!(
            classify(head, knowable, &pinned),
            TemporalStatus::Contemporary,
            "in-horizon rows remain admitted at the pinned head",
        );
    }

    /// Codex P2 on #468: `DepClosure::default()` must be ready (matching
    /// [`DepClosure::ready`] + [`NoDeps`]), not `satisfied: false` — otherwise
    /// any consumer using `..Default::default()` silently blocks every row.
    #[test]
    fn dep_closure_default_is_ready_not_blocking() {
        let d = DepClosure::default();
        assert!(
            d.satisfied,
            "Default DepClosure must be ready (satisfied: true)"
        );
        assert!(d.edges.is_empty());
    }

    /// Codex P2 on #468: a row without an HLC tick must fall back to its own
    /// `lance_version` as the deinterlace key — NOT to 0 (which would force
    /// legacy rows ahead of all HLC rows during partial cross-server rollout).
    #[test]
    fn deinterlace_mixed_hlc_falls_back_to_lance_version() {
        let v_ref = QueryReference {
            ref_version: 1000,
            ..QueryReference::default()
        };
        // Two HLC-bearing rows + one legacy row (no HLC, lance_version 750).
        // With the old `unwrap_or(0)` the legacy row would sort first; with
        // the fallback to lance_version it sorts between HLCs 500 and 900.
        let rows = vec![
            Row::new(100, 1, Some(500)),
            Row::new(750, 1, None),
            Row::new(900, 1, Some(900)),
        ];
        let out = deinterlace(&rows, &v_ref, &NoDeps);
        let order: Vec<u64> = out.iter().map(|r| r.hlc.unwrap_or(r.v)).collect();
        assert_eq!(
            order,
            vec![500, 750, 900],
            "legacy row must sort by its lance_version, not 0"
        );

        // D-LNC-5c G3.5 extension — key collisions in the mixed form. A
        // legacy row whose lance_version equals an HLC tick ties on the first
        // key and is decided by the second (lance_version): the HLC row at
        // version 100 sorts before the legacy row at 300. Two legacy rows of
        // one version tie on both keys and keep INPUT order (stable sort) —
        // the scan-order dependence the compaction probe measures.
        let rows = vec![
            Row::new(300, 1, None),      // key (300, 300), tag: first legacy
            Row::new(100, 1, Some(300)), // key (300, 100)
            Row::new(300, 2, None),      // key (300, 300), tag: second legacy
        ];
        let ix = deinterlace_indices(&rows, &v_ref, &NoDeps);
        assert_eq!(
            ix,
            vec![1, 0, 2],
            "tie on hlc decided by version; full tie keeps input order"
        );
        let swapped = vec![rows[2].clone(), rows[1].clone(), rows[0].clone()];
        let out = deinterlace(&swapped, &v_ref, &NoDeps);
        assert_eq!(
            out.iter().map(|r| r.knowable).collect::<Vec<_>>(),
            vec![1, 2, 1],
            "swapping the two fully-tied rows in the input swaps them in the output"
        );
    }

    /// D-LNC-5c G3.5: degenerate inputs, exact outputs.
    #[test]
    fn deinterlace_degenerate_inputs() {
        let v_ref = QueryReference::at(10, 0);
        // Empty input: empty output, both layers.
        assert_eq!(
            deinterlace_indices(&Vec::<Row>::new(), &v_ref, &NoDeps),
            Vec::<u32>::new()
        );
        assert!(local_trajectories_indices(&Vec::<CausalRow>::new()).is_empty());
        // Single row: admitted → [0]; not admitted → [].
        assert_eq!(
            deinterlace_indices(&[Row::new(10, 0, None)], &v_ref, &NoDeps),
            vec![0]
        );
        assert_eq!(
            deinterlace_indices(&[Row::new(11, 0, None)], &v_ref, &NoDeps),
            Vec::<u32>::new()
        );
        let one = [CausalRow {
            owner: 3,
            seq: 9,
            tag: "only",
        }];
        assert_eq!(
            local_trajectories_indices(&one),
            BTreeMap::from([(3, vec![0])])
        );
    }

    /// D-LNC-5c G3.5: `knowable_from > ref` is Unknowable in EVERY mode, even
    /// for a row whose version is in-horizon, and never dispatched.
    #[test]
    fn knowable_after_ref_is_unknowable_in_every_mode() {
        for rung in [0u8, 5, 9] {
            let q = QueryReference::at(10, rung);
            assert_eq!(
                classify(5, 11, &q),
                TemporalStatus::Unknowable,
                "rung {rung}"
            );
            assert_eq!(
                classify(15, 11, &q),
                TemporalStatus::Unknowable,
                "rung {rung}"
            );
            // Boundary: knowable_from == ref is knowable.
            assert_eq!(
                classify(5, 10, &q),
                TemporalStatus::Contemporary,
                "rung {rung}"
            );
            assert!(deinterlace_indices(&[Row::new(5, 11, None)], &q, &NoDeps).is_empty());
        }
    }

    /// D-LNC-5c G3.5: the `u64::MAX` default (at_latest) against an explicit
    /// horizon over the same rows. The default admits everything, including a
    /// row "from the future" of the explicit horizon; the explicit horizon
    /// admits exactly the rows at or below it. Two-sided: neither is vacuous.
    #[test]
    fn at_latest_default_vs_explicit_horizon() {
        let rows: Vec<Row> = [3u64, 7, 12, 20]
            .iter()
            .map(|&v| Row::new(v, 0, None))
            .collect();
        assert_eq!(
            deinterlace_indices(&rows, &QueryReference::default(), &NoDeps),
            vec![0, 1, 2, 3]
        );
        assert_eq!(
            deinterlace_indices(&rows, &QueryReference::at(12, 0), &NoDeps),
            vec![0, 1, 2]
        );
        // at(u64::MAX, 0) is the default's horizon spelled explicitly.
        assert_eq!(
            deinterlace_indices(&rows, &QueryReference::at(u64::MAX, 0), &NoDeps),
            deinterlace_indices(&rows, &QueryReference::default(), &NoDeps)
        );
    }

    /// No-hindsight guarantee, demonstrated on a streamed known game.
    ///
    /// A known game is modelled as a Lance version stream: N plies, one row
    /// per ply, `lance_version == ply index`. The game's *class* (that a
    /// game is being observed at all) was knowable from the start
    /// (`knowable_from = 0`) — only the individual ply rows arrive later, one
    /// per streamed version, exactly as `temporal.rs`'s doc comment describes
    /// four independently-clocked producers merge-sorting onto one timeline.
    ///
    /// A `Strict`-mode reader (rung 0) pinned at ply `v` — the "present" —
    /// must be structurally unable to see the game's outcome or any future
    /// ply: [`classify`] marks every row with `row_version > v` as
    /// [`TemporalStatus::Anachronistic`], and [`EpistemicMode::Strict`]
    /// refuses (`admits` returns `false`) to dispatch on that status. The
    /// hindsight leak `temporal.rs` refuses is therefore `Anachronistic`
    /// under `Strict`, not silently-readable — so [`deinterlace`]'s
    /// dispatchable projection for a `Strict` reader excludes every future
    /// ply outright, by construction, not by convention.
    ///
    /// **Surprise vs. the naive expectation going in:** the "hindsight leak"
    /// `Strict` refuses is [`TemporalStatus::Anachronistic`], **not**
    /// [`TemporalStatus::Spoiler`]. Per [`classify`], `Spoiler` only ever
    /// appears when the reader's own `mode` is already `Retro` — it is the
    /// label for an *intentional* peek past one's own horizon, not the
    /// default label a `Strict` reader sees on a future row. This test
    /// demonstrates both: a `Strict` present-reader's future rows classify
    /// `Anachronistic` and are refused; a contrasting `Retro` reader (rung
    /// 9+) at the *same* `v_ref` sees the identical future row classify
    /// `Spoiler` and admits it — the difference between structural
    /// blindness (default) and a deliberate, opted-in horizon break, never
    /// an accidental leak.
    ///
    /// Cross-ref: `AdaWorldAPI/stockfish-rs` `examples/hindsight_stream.rs`
    /// (`D-SF-HINDSIGHT-1`) consumes the zero-dep `TemporalPov` mirror of
    /// this exact machinery to re-run the rung/ladder reads under `Strict`
    /// discipline over real lichess games.
    #[test]
    fn no_hindsight_streamed_known_game() {
        // A tiny synthetic move-label sequence — illustrative only. Row's
        // fixed `subj` field carries no move text; the semantics under test
        // are purely temporal (version-indexed), so the labels are not
        // stored, only used to anchor "known game" in the reader's mind.
        const MOVES: [&str; 10] = [
            "e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Ba4", "Nf6", "O-O", "Be7",
        ];
        let rows: Vec<Row> = (0..MOVES.len() as u64)
            .map(|ply| Row::new(ply, 0, None))
            .collect();

        // Representative "present" readers: early, mid, near-end.
        for &v in &[2u64, 5, 8] {
            let strict = QueryReference::at(v, 0); // rung 0 -> Strict
            assert_eq!(strict.mode, EpistemicMode::Strict);

            for (ply, row) in rows.iter().enumerate() {
                let ply = ply as u64;
                let status = classify(row.lance_version(), row.knowable_from(), &strict);
                if ply <= v {
                    assert_eq!(
                        status,
                        TemporalStatus::Contemporary,
                        "ply {ply} must be Contemporary for a present-reader at v_ref {v}"
                    );
                } else {
                    // The future is structurally flagged...
                    assert_eq!(
                        status,
                        TemporalStatus::Anachronistic,
                        "ply {ply} (future of v_ref {v}) must classify Anachronistic under Strict"
                    );
                    // ...and refused, not silently readable, under Strict.
                    assert!(
                        !strict.mode.admits(status),
                        "ply {ply} must NOT be admitted under Strict at v_ref {v} — this is the no-hindsight gate"
                    );
                }
            }

            // The hindsight-free projection: deinterlace's dispatchable view
            // excludes every future ply outright — not merely flags it.
            let visible = deinterlace(&rows, &strict, &NoDeps);
            let visible_versions: Vec<u64> = visible.iter().map(|r| r.lance_version()).collect();
            let expected: Vec<u64> = (0..=v).collect();
            assert_eq!(
                visible_versions, expected,
                "Strict projection at v_ref {v} must be exactly plies 0..={v}, no future ply visible"
            );

            // Contrast: an intentional Retro peek (rung 9+) at the SAME
            // v_ref sees the future too — Spoiler, admitted — showing the
            // difference between structural blindness (Strict, above) and a
            // deliberate horizon break (Retro), never an accidental leak.
            if (v as usize) + 1 < MOVES.len() {
                let retro = QueryReference::at(v, 9);
                assert_eq!(retro.mode, EpistemicMode::Retro);

                let future_ply = v + 1;
                let future_row = &rows[future_ply as usize];
                let retro_status = classify(
                    future_row.lance_version(),
                    future_row.knowable_from(),
                    &retro,
                );
                assert_eq!(retro_status, TemporalStatus::Spoiler);
                assert!(retro.mode.admits(retro_status));

                let retro_visible = deinterlace(&rows, &retro, &NoDeps);
                assert!(
                    retro_visible
                        .iter()
                        .any(|r| r.lance_version() == future_ply),
                    "Retro must be able to see future ply {future_ply} when explicitly requested"
                );
            }
        }
    }
}
