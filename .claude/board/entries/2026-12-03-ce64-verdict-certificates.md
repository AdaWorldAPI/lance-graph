# Census and Verus verdicts become CausalEdge64 certificates (2026-12-03)

**Status:** MEASURED, lab only. `lance_graph_codegraph::certificate`, `tests/certificate.rs`.

A verdict becomes one `CausalEdge64` per (writer, invariant). The arm's lane goes in W (bits
53..58): the unmodified code is lane 0, and each mutant arm gets its own hypothesis lane. The grade
goes in bits 59..63 as an `EpistemicState5`.

DECISION (operator, 2026-12-03): the evidence ladder.
- Open: the verdict does not hold.
- Supports: it holds statically.
- CausalCandidate: the run was also preregistered and an execution oracle agreed.
- Causes: an intervention was also observed, meaning a mutant made the oracle diverge and the
  census refuse it, and disabling the rule flipped the census.

Topology is the route to the invariant: Direct, KnownIntermediates, Lemma (IndirectUnknown) or
Unknown. A Verus row holds when it is verified with a spec, and reads at most Direct × Supports.

- KAF-1 on main (`0126938d3`): the 6 B0 writers read IndirectUnknown × Causes in lane 0, because they
  rest on the pattern-checked producers and container summary. Every mutant row reads Unknown × Open
  in lanes 1..4.
- On the HashMap base (`18cdd8c70`), the removals and the fresh-map constructor read Direct × Causes;
  inserts and retain read IndirectUnknown × Causes.
- Reading an edge goes through `Epi5Declarations`, which refuses an undeclared class. No class is
  minted.
- 9 tests; 5 disable runs (ladder rung, lemma topology, lane cap, base-lane rule, shared lane) each
  go red. The base-lane disable went green until its variant was changed so that only that rule
  can refuse it.

OPEN:
- the edges carry no S/P/O: there is no palette codebook for writers;
- the runs files are hand-written from the report, not emitted by the oracle;
- nothing consumes the edges yet.
