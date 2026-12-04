//! D-TGB-7: thought git as a shared, admitted capability
//! (`.claude/plans/thought-git-basics-v1.md`, `thought-git-lifecycle-contract-v1.md`).
//!
//! W0 is the canonical resident state; W1..=63 are reusable resident thought
//! spaces, generation-qualified so a reused slot is never read as the thought
//! that lived in it before. Branching, changing, diffing, squashing,
//! discarding and replaying are resident operations; only an admitted change
//! crosses the durable boundary, and it lands through the one canonical writer
//! (`LanceCycleWriter`), never a second one.
//!
//! It was filled by migration from the retired `thought-git-probe`, one slice
//! at a time, each slice moving code rather than copying it; the probe's
//! signal checks (`tests/signals.rs`) and its `PREREGISTRATION.md` now live
//! here too:
//!
//! - [`slots`]: the slot pool (D-TGB-1), moved in slice S1.
//! - [`spaces`]: the resident thought spaces (D-HL-5/7): sparse per-slot XOR
//!   deltas over one borrowed base, merged on read, with saccades as alpha
//!   overlay claims. Moved in slice S2 from
//!   `cognitive-shader-driver/examples/thought_layers_probe.rs`.
//!   `ThoughtTables::rebase` is the resident rebase: when W0 advances, each
//!   surviving thought's behaviour is replayed against the new W0 and its
//!   delta recomputed (kept, redundant and discarded, or refused for a
//!   replan); nothing is carried, kept as history or written.
//! - `oracle` and `fixtures` (feature `oracle`): the from-scratch reference and
//!   the pre-registered fixtures (D-TGB-0). They are the independent oracle
//!   every implementation is checked against, not execution, so they are off
//!   by default.
//! - `squash` (feature `oracle`): the D-TGA-5 squash gate and the D-TGA-5D
//!   protected readers, moved in slice S3a. They run over the oracle's
//!   `Thought` chains and are the reference a squash over the resident deltas
//!   is checked against, so they sit behind the same feature.
//!
//! There is no receipt. Replay is class-governed: the input is a sealed Lance
//! version, the computation an admitted, immutable DT64 method (`MethodRef`:
//! class, method, signature revision, binding digest) over a class-governed
//! schema, so running the same admitted method against the same sealed version
//! is the replay. Nothing beyond the landed sparse cycle is stored. The D-TGB-4
//! receipt and its simulated `VersionStore` / `CommitWitness` / `MetadataTable`
//! were removed (each field mapped to its native home on EXO-379).
//!
//! W0 is main, the persisted state, borrowed as the base; W1..=63 are
//! resident branches, in memory only. The givens are the borrowed W0, not a
//! hydrated population. `ThoughtTables::land` (feature `land`) turns a thought
//! into casts for the canonical write path (`seal_cycle` / `persist_cycle` →
//! `LanceCycleWriter`): one full 512-byte row per W0 row it changed. The
//! survivors then move onto the new W0 with `ThoughtTables::rebase`. The
//! inventory is on EXO-379.

#[cfg(feature = "oracle")]
pub mod fixtures;
#[cfg(feature = "oracle")]
pub mod oracle;
/// Decide between thoughts that offered different values, before landing.
pub mod resolve;
pub mod slots;
pub mod spaces;
#[cfg(feature = "oracle")]
pub mod squash;
