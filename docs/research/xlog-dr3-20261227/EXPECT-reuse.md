Written before the runs, 2026-12-27.
S1 The quadratic horizon needs a source that owns edges in several places. If every source only states edges leaving ONE
   node (a file states its own imports, a record its own references), the bound is n-2 again. Proof sketch: take the first
   crossing edge (u,v) of the surviving path; withdraw the sources of all H-edges into v. Those from A lie in F; those from
   B state only edges leaving a B node, which the path up to v never uses. If every source only states edges ENTERING one
   node I expect more than n-2 to be possible, because the source of (u,v) may also own an edge into v from B.
S2 A kept mask K (certificate) stays right while accepted withdrawals miss it: K lies between the shrunken graph and the old
   one, so both give the same answers. The same holds for a horizon-1 mask, for every single withdrawal afterwards.
S3 So the lifetime is counted in changes that HIT the mask. In a real history (lance-graph, files as sources, module
   references as edges, merges as accepted changes): fewer than half of the merges that change any edge hit an answer's
   mask; the horizon-1 mask lives shorter than the answer, but at least 3 merges on average.
S4 Real branches (merged pull requests): most (over 70 %) have at most one relevant withdrawal against the base's
   horizon-1 mask, so one index on the base serves them.
S5 Most withdrawn statements change no edge, because another file states the same edge.
