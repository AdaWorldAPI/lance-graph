# INDRA polyfill round 9: signed path search (IND-P09)

**Date:** 2026-12-29 · **Status:** TEST-PINNED, tests only. INDRA's `SignedGraphModelChecker` executed at `7ae3337`; script in `.claude/harvest/indra-polyfill-crosswalk.md` §16. Witness: `crates/lance-graph-xlog/tests/indra_p09_signed_paths.rs`. Asked for by the operator; claimed on EXO-489.

**Question.** Does A raise or lower D along the stored edges, over which shortest length, and are both true at once?

**Shape.** One relation per sign, each edge stored once. Two presence planes grow together: a positive edge stays in its plane, a negative one changes planes. The round that first holds a pair is its shortest length. Upstream doubles every node and edge instead; the doubled graph under `Cube::closure` gives the same answers.

**Evidence**

- 338 questions on 13 nodes: the 30 answers and lengths upstream finds, and no other.
- 43 random networks, up to 90 nodes, against a breadth-first search over node and sign; 40 more against the doubled graph.
- Six differences from upstream, each executed there (crosswalk §16). The two that can mislead a reader: a path with both signs is reported as two unrelated successes, and a checker keeps the first edge filter it was given.
- 10 tests, 12 deliberate breaks red. A thirteenth, taking the last round that holds a pair instead of the first, changes nothing, because only one round holds it.

**No production code was needed.** This is the last item the crosswalk listed as blocked on a missing native search. A registered `class :: F###` word for it is still missing (gap G1).

**OPEN**

- At most 256 nodes, the limit of one cube tile.
- The answer is a sign and a length. Listing the paths, belief along a path and refined agents are not covered.
- The planes say that both signs exist, not which one prevails.
