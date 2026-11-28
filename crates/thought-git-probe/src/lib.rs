//! D-TGB-0 — the pre-registration for thought git
//! (`.claude/plans/thought-git-basics-v1.md`, work item D-TGB-0).
//!
//! The full thought git API (`thought-git-api-v1.md`) is still a proposal.
//! This probe holds the pre-registration and the first lab piece, the slot
//! pool; it has no production land, rebase or persistence pipeline.
//!
//! The pre-registration, written before any thought-git code existed. Its
//! fixtures, the oracle, the slot pool (S1) and the squash gate (S3a) moved to
//! `lance-graph-thought-git` (D-TGB-7), and the D-TGB-4 receipt was removed
//! (replay is class-governed, not receipt-based); what stays here
//! is the pre-registration itself and the signal checks over the contract,
//! which use the crate's fixtures:
//!
//! - `lance_graph_thought_git::fixtures`: the thoughts every later D-TGB item is tested on, one per
//!   Rubicon outcome, a stack of unremarkable thoughts, one thought per
//!   anomaly signal, and a lane that is never written.
//! - `lance_graph_thought_git::oracle`: the from-scratch reference. Given the givens (layer 0), the
//!   previous version and the thoughts that land, it computes the next
//!   version without any incremental state. Every later implementation is
//!   compared against it.
//! - `tests/`: the oracle's rules, each with a disable that turns it red, and
//!   checks that the existing contract signals the plan relies on (regression
//!   counts, the cold/hot mask diff, the kanban routes, the Gadamer verdict)
//!   fire on the anomaly fixtures and stay silent on the unremarkable ones.
//!
//! `PREREGISTRATION.md` lists the falsifier and the disable of every later
//! D-TGB item, with the fixture it runs on. What is still OPEN there (the
//! anomaly thresholds, what "satisfactory" means) is left open on purpose.
