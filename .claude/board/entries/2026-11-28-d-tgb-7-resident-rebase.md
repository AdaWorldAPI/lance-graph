# D-TGB-7: resident rebase

**Date:** 2026-11-28 · **D-ids:** D-TGB-7 · **Status:** done

DECISION (2026-11-28): Stale branches are avoided by an autonomous rebase.
When W0 advances, each surviving thought replays its deterministic,
class-declared behaviour against the new W0 in memory. Its sparse delta is
recomputed; obsolete deltas are never merged. Three outcomes:

- still admissible: the thought continues;
- redundant: it is discarded;
- its admission conditions no longer hold: it is refused or replanned.

There is no manual conflict resolution by default, no persistent branch
history and no additional write.

`ThoughtTables::rebase(self, new_w0, cycle, behaviour)` implements it with the
existing pieces only:

- the behaviour is the participant's recompute hook from the lifecycle
  contract (§1 rebase row);
- the recompute is the existing `write`, which keeps only the slots that differ
  from the new base;
- a redundant thought is dropped with the existing `discard`.

It returns the tables over the new W0 and three DR64 masks over W addresses:
kept, redundant and refused. The old tables are consumed.

Tested by 1 test. Two disables each turned it red: carrying the old view
instead of replaying, and never classifying a thought as redundant.
