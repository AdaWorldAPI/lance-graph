# 2026-12-29: a rated conversation answered on the cube

Status: TEST-PINNED (`crates/lance-graph-xlog/tests/conversation.rs`). Tests only, no change to `src/`.
Context: first step of moving lance-context's memory and rollout data onto `xlog::cube` (EXO-351; the split of #2077/#2078: retrieval finds sources, rollouts are evidence, only lance-graph executes).

**Question.** Can the cube answer about a conversation what a search over text chunks cannot, with the terminals it already has?

**Result: yes, for these three.** The unit is a turn as rows in nine binary relations (person, topic, claim, situation, way of answering, grade, grade order, a reason's needs, what a reason gives). No conclusion is stored.

| question | terminal |
|---|---|
| what was said about a topic, by whom, how often | `set_mask`, `body_group_counts_into` |
| which way of answering was graded higher in the same situation | `body_pair_restricted`, seven variables, the two answers distinct |
| which conclusions fall when a person is not believed | `set_mask` of one nested `SetExpr` |

- The third is a least fixpoint with AND: a reason fires only if none of its needs is missing (`NEEDS.0 \ reach_back(NEEDS, NEEDS.1 \ held)`). The expression grows by one round per level, so no computed mask is handed back to the cube.
- Opposite findings from two situations both stay (`a` above `b` and `b` above `a`).
- Retiring the turns' claims and not believing the person give the same answer, because nothing derived is kept.

**Checks.** 1500 random talks against loops over the pairs, compared mask with mask. In 335 talks "one premise is enough" would have been wrong, in 299 "claims that give each other may hold themselves" would. Nine deliberate breaks of the questions are each caught.

**Limits.**
- One tile: at most 256 ids over all kinds together. The set expressions also run on a tiled cube; bodies refuse one.
- The expression is evaluated again for every round, so the work grows with the square of the depth. No timing was taken.
- The claims and reasons are given. Getting them out of text is not shown.
- The rows are a fixture. Who owns them in a running system (DTR-CC-078, "Mailbox owns the rows") and how the words are stored are not touched.

OPEN: the reasons behind an answer as a source set (D-XHG-2a); a conversation larger than one tile; loading rollout rows from lance-context.
