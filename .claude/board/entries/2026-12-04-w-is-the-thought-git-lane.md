# W (CE64 bits 53..58) is the thought-git lane, by contract (2026-12-04)

**Status:** CURRENT-CONTRACT. DECISION (operator, 2026-12-04): "W0..W63 must
always refer to thought-git and causaledge64 Witness slots, preferably by
contract", "every thought has its own causal edge and the W slot is glued in
the 6 W bits", "belief state = thought-git W0..63".

- `lance_graph_contract::thought_lane::ThoughtLane` (0..=63, `MAIN` = 0) is the
  one meaning of W. `LIVE` = 63 is thought-git's `LIVE_SLOTS`.
- `lance-graph-thought-git::slots`: each live thought owns one `CausalEdge64`
  (`SlotPool::edge` / `set_edge`). The pool writes W = the thought's lane at
  branch and on every `set_edge`; a caller's W is overwritten. A squash keeps
  the absorbing lane and the younger thought's edge (as for its writes).
  `Slot::lane()`; `SlotPool::lineage` returns the W1 → W2 → W3 breadcrumb back
  to main, which the edge does not store.
- `nnue-dr64-probe` wrote the neighbour slot into W (#2288). Its edges are
  observed links and hydrated givens, so they now sit in main (W 0); the slot
  is the edge's index in the field.
- Still writing W as a position, in tesseract-rs (#134, #136, #137): paperless
  AUTO suggestions (list rank), `tesseract-ogar::reasoning` and
  `tesseract-paperless::consistency` (triple index). Fixed separately.

Falsifiers: `tests/slots.rs` (edge glued to lane, `set_edge` reglues, stale
handle has no edge, lineage back to main, squash keeps lane and younger
belief); probe `every_edge_sits_in_main`.
