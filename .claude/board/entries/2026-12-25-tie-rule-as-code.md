# 2026-12-25 — D-TIE-RULE-0: what decides an exact tie is code the caller passes in

**Status:** TEST-PINNED (`lance-graph-flow/tests/cycle.rs`, `lance-graph-thought-git/src/resolve.rs`). Claimed on EXO-489; follows CC-026 on EXO-654.

**DECISION (owner, 2026-12-25):** ties resolve automatically, and the rule is code used as configuration, set through the API, so that it can be customized later.
**SCOPE:** the thoughts of one mailbox in `lance_graph_flow::cycle`.
**BASIS:** until now a tie rested in `Evaluation` until something new was observed. The owner's rule from the same day is that conflicts are resolved automatically (CR-038 on EXO-489).
**REVISIT WHEN:** a rule needs state, or needs to see more than each tied thought's slot and belief.

| piece | what it does |
|---|---|
| `TieRule` | `fn(&[(Slot, CausalEdge64)]) -> Option<Slot>`: the tied thoughts in, the winner out |
| `lowest_lane` | the default |
| `keep_open` | the behaviour before this change |
| `ThoughtCycle::with_tie_rule`, `Board::set_tie_rule` | set the rule when a cycle is built, or while the board runs |
| `ThoughtCycle::picked_by_rule` | which thought a rule chose, so a choice is not read as evidence |
| `resolve::decide_with` | the hook; `resolve::decide` still answers `Open` on a tie |

A rule breaks a tie and nothing else. It is not asked when one thought is ahead, when all say the same, or when nobody believes the leaders. The thought it picks still needs a verdict that may land.

**Behaviour change:** a board that sets no rule no longer rests on a tie. Tests that are about resting now ask for `keep_open`.

## OPEN

- `picked_by_rule` lives in memory. The landed rows do not say that a rule chose them; a landing names no method either.
- Evidence that arrives after `Commit` still reaches nobody (`open_gap_evidence_after_commit_reaches_nobody`), so a tie broken too early is not corrected by the board itself.
- After a landing, the caller still has to call `Board::onto` for the other mailboxes to replay.
