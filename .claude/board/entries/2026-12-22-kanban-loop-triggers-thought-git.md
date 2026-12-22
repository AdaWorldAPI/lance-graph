# Finding: the kanban loop was complete except for the step from an applied move to thinking

**Date:** 2026-12-22 · **Status:** TEST-PINNED (`crates/lance-graph-flow/tests/cycle.rs`), no production caller yet · **Follows:** `batchwriter-kanbanstep-wiring` ("a missing CALLER"), EXO-581 (O-6)

## Decision

**DECISION (user, 2026-12-22):** the Rubicon phases carry predictive branching over thought-git; lance-graph does not depend on rs-graph-llm for anything essential.

**SCOPE:** the loop, the trigger, the evaluation and the landing. `graph-flow-lance` may call them; nothing in lance-graph calls it.

**BASIS:** rs-graph-llm is the secondary tool behind lance-graph.

**REVISIT WHEN:** an essential step can only be expressed as a graph-flow task.

## What existed, and what was missing

`BatchWriter::cast` → `run_cycle` → `try_advance_phase` already moved a mailbox. thought-git already branched, replayed, ranked (`resolve::decide`) and landed. DT64 already routed `Evaluation`. `pearl::Measured::revision_verdict` already named itself the verdict that lands a counterfactual thought. No code connected an applied `KanbanMove` to any of them.

## What was added

`lance_graph_flow::cycle`, feature `cycle`: `ThoughtCycle` maps an applied move to those calls, `Board::step` goes round once per seal. No new phase, transition rule, registry, writer or executor.

| the mailbox entered | what runs |
|---|---|
| `CognitiveWork` | every alternative replays over W0 as a thought (`ThoughtTables::rebase`) |
| `Evaluation` | refuted thoughts freed, `decide` ranks the rest, DT64 routes; the winner's rows are cast with the `Commit` move |
| `Commit`, `Prune` | the remaining thoughts are freed |

## Rules of the seal

- **The base is the version of W0 the thoughts read**, not the newest head. A thought worked out before another landing is fenced and replays, so it never restores old bytes.
- **One row, one landing per seal.** The sink keeps one image per row; the second mailbox yields and replays.
- **An unknown outcome is settled first.** The frozen attempt is submitted again before anything else is staged.
- **Cast records are released every cycle**, and stream positions keep rising.

## Adjacent, checked

- **`planner::pearl`:** `revise` writes the certification that `decide` ranks by; `revision_verdict` is the landing verdict. `hydrate` moves topology only, which `decide` does not read, so it breaks no tie. Three tests run the production functions.
- **`thinking-engine`:** nothing from it is called. It has no mailbox, W lane or phase. Its result (`BusDto`) could enter as one `Thinking` implementation; `thinking-engine-harvest-closure-v1` proposes retiring the crate, so no dependency was added.

## Open

- No production caller constructs a `Board`.
- The winner's belief (bits 59..63) decides the landing but is not itself written; which stored edge receives it is undecided.
- The MUL gate (`GateDecision`) is not consulted by the loop.
- A `NoIncrease` verdict re-deliberates without a limit; the caller of `step` bounds it.
