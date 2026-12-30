# E-KANBAN-DONE-IS-NOT-DERIVABLE: whether a mailbox is finished cannot be read from its thoughts; the step from working to evaluating probably can

**Date:** 2026-12-30 · **Status:** TEST-PINNED for the two pairs below, the rest OPEN. EXO-679, phase 5 (research; production behaviour is unchanged).

**Question (Jan's hypothesis).** Do the resident evidence, the admitted methods and the open commitments determine the Kanban phase, so that it need not be stored?

**Counterexample.** Two mailboxes over the same W0, with the same methods and the same evidence. One ran and was pruned, the other never started. Both show no live thought, no picked thought and the same head. The first may never move again, the second has to enter `CognitiveWork`. So "done without a landing" does not follow from W0, methods, evidence and live thoughts. `counterexample_a_pruned_mailbox_looks_like_one_that_never_started`.

**One private trace does tell them apart (read from the code, found in review of #2578).** Pruning frees a slot, and `SlotPool::release` counts that slot's generation up. The fresh mailbox still has zero. No live thought together with a used slot means, as long as the pool lives, that the mailbox is finished or that its last move is already staged: when an evaluation refutes every thought, the slots are free one step before `Prune` is applied. A staged cast tells these two apart while it exists. It can be lost before it lands: `Board::onto` and `Board::park` drop staged casts when W0 moves, and a failed seal loses them. Then only the stored phase (`Evaluation`) makes `ThoughtCycle::stage` cast the prune again. This does not make the phase derivable: the counter is history, not a function of the four inputs, and a mailbox rebuilt from them starts it at zero. Nor do the pool and the staged casts together replace the stored phase; the two cases above are the ones known so far.

**The other side.** A mailbox that enters `Evaluation` and rests on a tie shows the same thoughts, with the same predicted rows, as before in `CognitiveWork`. Evidence that arrives later still leads to the commit. `working_and_evaluating_show_the_same_thoughts`. This pair does not prove that the distinction can go: a run without the stored phase has not been tried.

**What was compared.** What `ThoughtCycle` and `Board` show per mailbox: slot, method and predicted row of every live thought, the pick, the head. Not the private state. The board's running counters differ (cycle number, stream position), and so do the counters inside the caller's test mind; neither says which mailbox is done.

**Read from the code, not tested:**

- The flow board keeps the phase twice: in the owner (`MailboxSoaOwner::phase`) and in the last applied move (`ThoughtCycle::at`). `stage` decides by the second, `apply_sealed_transitions` checks the first.
- `Plan` and `Planning` differ in no thought. The step between them seals an intent-only cycle, which never calls the store.
- An unknown outcome of a commit is kept as the frozen attempt (`Board::unsettled`). That is a real obligation and not a phase.

**Next.** Drop the phase at the end of each step and rebuild it from thoughts, staged casts and one bit "done", then compare moves, landings and the final phase with the present board. Drop it also right after every thought was refuted, once with W0 moving and once with a seal that fails. Cases not covered yet: explicit suspension, cancellation, external actions already performed, approvals, two method revisions over one evidence.
