# D-TGB-7: thought-git-probe retired

**Date:** 2026-11-28 · **D-ids:** D-TGB-7, D-TGB-0 · **Status:** done

The last probe files moved into `crates/lance-graph-thought-git`:
`tests/signals.rs` (10 signal checks over contract code) and `PREREGISTRATION.md`.
The paths inside it are now crate-local. `crates/thought-git-probe` is deleted,
along with its workspace `exclude` entry and its CI job. The crate job stays.
Nothing was copied: every probe module had already moved (S1 slots, oracle and
fixtures; S3a squash), and the receipt was removed.

OPEN: the givens layer and the resident squash need the W0 meaning decided.
Landing on `LanceCycleWriter` needs EXO-148. Both are on EXO-379.
`.mermaid/` diagrams still cite probe paths and are historical snapshots.
