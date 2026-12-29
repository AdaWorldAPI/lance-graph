# D-XHG-2: from the sources of several answers to one strength

**Date:** 2026-12-29 · **Status:** TEST-PINNED, tests only (`crates/lance-graph-xlog/tests/evidence_call.rs`). Asked for by the operator; the split between the sessions is on EXO-669, claimed on EXO-489.

**Question.** XLOG can say that an answer holds. How sure is it, when several answers say the same and may rest on the same sources?

**The call.** It takes one piece per answer: the answer's source set, and the truth value the host gives it. `lance_graph_nal::nal::Revision` pools them. What it adds to NAL:

- An answer that does not hold is left out. An answer whose sources cannot all be named refuses the whole question, by name; left out, it would make the rest look complete.
- No truth value, no number.
- When NAL refuses dependent evidence, the shared sources are named. NAL only counts the pieces.

**A correction to the plan.** D-XHG-2 step 1 takes the sources from "at most `n`" listed reasons. A reason that was not listed can hold the shared source, and the pair is then pooled with a higher confidence (`the_first_reasons_are_not_the_sources`). Accepted by the plan's session; the plan file is theirs and unchanged here.

**Evidence**

- 4,000 random sets of up to four pieces, each in three orders, against a plain reference that compares every two pieces and adds the weights: same verdict, same frequency and confidence, same shared sources.
- 9 tests, 12 deliberate breaks red.

**OPEN**

- Every source set here is made by hand. Naming the sources of a real answer is D-XHG-2a, with the XLOG session, and waits for the operator.
- A repeat counts once only when its truth is the same too. The same sources with two truths are refused, not resolved.
- A piece whose sources all lie inside another piece's is refused as shared. Dropping it would also be sound; nobody has asked for it.
- Three test files now call NAL's revision: this one, `causal_evidence.rs` and `lance-graph-nal/tests/causal_origins.rs`. The latter two should become one when production code makes this call.
