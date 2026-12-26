# D-PEARL-LIFECYCLE-1: a topology falls when its last mediator is gone

**Date:** 2026-12-26 · **Status:** TEST-PINNED. Production code: `lance_graph_planner::pearl::dehydrate`. Closes one of the three gaps of `2026-12-24-pearl-lifecycle-gaps.md`. Asked for by the operator; claimed on EXO-489.

**What it does.** `dehydrate(edge, sealed, reading)` lowers `IndirectKnown` to `IndirectUnknown` when no node has both bindings to the edge's own ends. Nothing is raised and only the topology moves. It takes no mediator: losing one says nothing while another still holds. One pass over the chain, two 256-bit sets, no allocation.

**Evidence**

- On 34,992 combinations (1,458 chains, 24 states) with a brute-force reference (`hydrate` over all 256 candidate nodes), it lowers exactly the `IndirectKnown` edges for which `hydrate` finds no intermediate.
- On 400 presence changes with 32 conclusions, the carried edge corrected by `dehydrate` equals a freshly hydrated one in all 64 bits, and equals the fold over the causes (`lance-graph-xlog/tests/causal_edges.rs`).
- `open_gap_the_topology_outlives_its_only_mediator` turned red as intended and is now `the_topology_falls_with_its_only_mediator`.
- Ten deliberate breaks, each red.

**What the caller must do**

- Pass every step of the relation that still stands. A step left out reads as withdrawn.
- Leave out suppositions of a thought lane. Neither gate reads W.
- Leave out stored conclusions that lost their own support. Lowering such a conclusion is not enough, because a step counts as a binding whatever its topology says.

**Open**

- No runtime caller. The same holds for `hydrate`.
- The two other gaps: a changed question costs a standing certificate, and evidence carries no relation.
