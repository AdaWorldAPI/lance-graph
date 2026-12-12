# 2026-12-12 — LG-COG-001 P3: a teacher-chosen method run over the borrowed bag

**Status:** VERIFIED-IN-CODE · TEST-PINNED (`lance-graph-flow/tests/p3_bag.rs`, 6 tests; 4 disable runs red) · OPEN (no live teacher run: no `ANTHROPIC_API_KEY` in the session).

- The teacher names WHICH registered method answers a question (`CANDIDATE class=… method=…`); it never states the answer. The boundary parses once (one shared line-and-key helper with P2), the `BindStore` issues and admits the `MethodRef`.
- The bag: `foundry-parity-lab`'s 64-store network. Its source owns the lanes and lends them positionally through DT64 `borrow_all` (the #2160 read, nothing copied); `CanCook(m, q)` is a registered DT64 method whose WHEN guard relalg lowers once into one mask-RISC program. The lab's scalar oracle checks the answer for the question asked.
- Equal-arity swap: `CanCook(m, 1)` named for a `CanCook(m, 3)` question is admitted and runs without a refusal; only the oracle catches it.
- `foundry-parity-lab` is a dev-dependency of `lance-graph-flow` only. Its lanes are source-owned `Box<[T]>` planes, the interim store of register-contract C9, not the owner-held 512-byte rows; moving the bag onto those is C9 / D-REGC-11, not this slice.

- Answer modes (owner, 2026-12-12: "use tool use for microcode, prose stays cold artifact"): the inline marker line (`CANDIDATE …`) and microcode over Claude tool use (Rig's `submit` tool, validated once into `Microcode::{Plans, Abstain}`, refused by name). In both, the prose is a `ColdArtifact`: kept, never parsed; a marker line inside it does not stand in for a missing tool call (test-pinned). `examples/teacher_modes.rs` runs both modes per question.
- The teacher reads `ANTHROPIC_API_KEY`, else `CLAUDE_API_KEY`.

- P4 (`lance-graph-flow/src/overlay.rs`, `tests/p4_overlay.rs`, 5 tests, 3 disable runs red): each alternative plan is a ThoughtGit thought, a `SlotPool` slot in W1..=63 over W0, and nothing else. A refinement branches from the plan it refines (lineage back to main). A `Thought` is an address (slot + `MethodRef`), never a result; replay refuses a stale thought and otherwise re-admits, re-borrows and re-runs. Discard frees; there is no landing path. The slot is the state: nothing is written about a thought (no receipt, witness or verification result in its `CausalEdge64`); what it answers is what replay computes.
- CI: `member-tests` split in two (`member-tests-b`); the single job had outgrown its 30-minute limit.

OPEN: the live round (`examples/teacher_p3.rs`) needs the key. P4 (ThoughtGit overlay + replay without land) not started.
