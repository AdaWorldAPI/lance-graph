# 2026-12-29: a rated conversation answered on the cube, then on a full tile

Status: TEST-PINNED (`crates/lance-graph-xlog/tests/conversation.rs`, `conversation_tile.rs`). Tests only, no change to `src/`.
Context: first step of moving lance-context's memory and rollout data onto lance-graph (EXO-351; the split of #2077/#2078: retrieval finds sources, rollouts are evidence, only lance-graph executes).

**Question.** Can lance-graph answer about a conversation what a search over text chunks cannot, with what it already has? No conclusion is stored.

1. What was said about a topic, by whom, how often.
2. Which way of answering was graded higher in the same situation. Opposite findings from two situations both stay.
3. Which conclusions fall when a person is not believed. A reason needs all its premises; claims that only give each other hold nothing.

**Result: yes, twice.**

`conversation.rs`: turns, people and claims as names in binary relations of one cube, asked with `set_mask`, `body_pair_restricted` and `body_group_counts_into`. The third question is one nested `SetExpr`. At most 256 names over all kinds together.

`conversation_tile.rs`, after the operator's correction (256 x 256 is the address, a presence bit is participation, DR is the mapping, DT the types and the behaviour):

| part | here |
|---|---|
| address | 65,536 turns as `(conversation, turn)` on one 256 x 256 tile |
| 64 properties | one `PairPlane` each: this turn takes part in "said by Ben" |
| 64 thoughts | one bit each: thought 0 believes everybody, 1..=63 leave people out. A turn's part in a thought follows from who said it and is not stored |
| reasons | `CausalEdge64`: S the claim needed, P the reason, O the claim given, `W` the thought it belongs to |
| DR | `MapTable` says where a person, topic or claim stands, as a dimension table does |
| DT | the `ClassView` names the fields; three `F###` behaviours are registered in the `BindStore`, their DO is `AND` and `COUNT` over `Arg::Present`, extent `DR256_GLOBAL_X64` |

The planes are read where they lie, by the methods and by a cube that holds no relation. A question writes one frame of fixed size that the next one writes over; no turn is put on a list.

**Checks.** Loops over the rows are the reference: 1500 small random talks, and six full tiles in all 64 thoughts. 9 deliberate breaks of the first file and 14 of the second are each caught, among them a wrong mapping, planes bound one position off, and a reference from another store.

**Found on the way.**
- A method cannot have a WHEN and a participation operand together: `run_gated` answers `PresenceUnbound` for `Arg::Present`, and `prepare_native_present` refuses a guarded plan. Here the methods have no WHEN and the condition is the first `AND` of the DO.
- The lane socket lends a presence plane only beside a value lane. Pure participation has none, so the test hands the planes over by position.
- A mask does not outlive the fold that reads it, so a condition is written again for each count.

**Limits.** No timing was taken. Claims and reasons are given, not read from text. The rows are a fixture: who owns them in a running system (DTR-CC-078, "Mailbox owns the rows") and how the words are stored are not touched. The class and `F###` numbers are the lab's, not minted.

OPEN: WHEN together with participation; the reasons behind an answer as a source set (D-XHG-2a); loading rollout rows from lance-context.
