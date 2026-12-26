# The causal Holocube: what is stored, what is rebuilt, and where that stops

**Date:** 2026-12-25 · **D-id:** D-CAUSE-0 · **Status:** research and tests only. No production code, no merge authorization.

**Evidence:** `crates/lance-graph-xlog/tests/causal_reconstruction.rs` (17 tests), `tests/causal_reconstruction_memory.rs` (1 test), `examples/causal_cost.rs`. A statement without one of these, or a file named beside it, is a reading or a proposal and says so.

## 1. Answer

**Yes, for the class of questions below.** For a chain of 32 causal diamonds, 128 resident rows (2,064 bytes) answer existence, exact multiplicity, moments, cheapest derivation, signed influence and causal origins of 4,294,967,296 derivations. No derivation is built. Small chains agree with a full enumeration on every one of these answers.

`Observation = Fold(Demand ⊗ CausalPropagation(ResidentSoA))` holds when four conditions are met (§3). It fails in five named ways (§4), and each failure has a test.

**The multiplicity is not noise.** It is an echo: exact, repeatable and computable from the causes. Three things are not echo and must be stored: a cause, the source it came from, and an occurrence or exception the causes do not explain.

## 2. The witness

One row per causal edge: `identity[i] : slot, origin, cost, sign`, with presence. `slot` is the edge's place in the mechanism. The 97 vertices follow from it and are not stored.

| asked | result | how |
|---|---|---|
| reachability | yes | registered method (`ANY`, `AND`, `OR`); `Cube::reach` agrees |
| multiplicity | 4,294,967,296 | registered method (`COUNT`, `*`, `+`) |
| provenance | 128 leaves; a derivation is written out from its 32-bit number | the table is the factorized form |
| origins | which occur, and which every derivation needs | one fold, two 64-bit sets |
| intervention | one presence bit; count halves | the same registered method, a new plan |
| presence changes | 300 random changes match a vertex walk | the same |
| demand | 4 diamonds take 16 folds, not 128; each still scans the whole table | the method's DO names only the demanded edges; the WHEN guard alone saves no fold |
| aggregates | count, sum, squares, minimum | one fold; mean and variance checked by a second route |

**This narrows a limit of D-VCOMP-2.** There, changing a group edge meant a new method. Here the edges are rows, so an intervention is a data write. The mechanism's shape (which slots exist) is still part of the method.

### Cost

| phase, 32 diamonds | bytes kept | peak | allocations |
|---|---|---|---|
| load the causes | 2,144 | 2,384 | 28 |
| register the method | 43,031 | 43,031 | 627 |
| prepare | 30,752 | 35,520 | 1,736 |
| run the method | 4,232 (receipt) | 78,584 | 2,151 |
| bind and size the lab fold | 18,592 | 18,592 | 9 |
| read and observe, six answers | 0 | 0 | 0 |
| one intervention | 40, replaced by the next | 40 | 1 |

- Every phase at most doubles, roughly, when the edges double, while the derivations go from 2^16 to 2^32.
- **The registered method is not lean.** It allocates 2,151 times to fold 128 rows, and its plan is larger than the data. That is the cost of 385 separate words, one mask program per edge.

Release build, shared 4-vCPU VM, p50, indicative:

| | µs |
|---|---|
| intervene, bind, read, six observations | 4.0 |
| the method: count, all 32 diamonds | 141 |
| the method: count, 4 demanded diamonds | 20 |
| register two methods, prepare one (cold, reported, not gates) | 74, 52 |

The method takes about 37, 70 and 141 µs for 8, 16 and 32 diamonds. That is linear here because 128 rows are two mask words. Each edge is one fold over the whole table, so the method's work is edges × table, and larger tables should show it. This was not measured.

Reading and observing costs 10 to 14 ns per cause from 2 KiB to 516 KiB of causes, so no cache step is visible in time. Cache misses were not measured.

## 3. When no witness needs to be enumerated

1. **Two operations.** Alternatives combine with an `or`, steps of one derivation with an `and`. `or` is associative and commutative, `and` is associative.
2. **Distributivity.** `a(b + c) = ab + ac`. This is what lets shared prefixes be folded once.
3. **Annihilation.** A missing cause ends every derivation through it.
4. **Bounded state.** The value carried per group has a fixed size.

These are the provenance-semiring conditions (Green, Karvounarakis, Tannen 2007, as already cited in `d-dynbag-holographic-bags-v1.md` §5). They are checked on sample values for six algebras:

| observation | state | `a+a = a` | `aa = a` | `a+ab = a` |
|---|---|---|---|---|
| existence | 1 bit | yes | yes | yes |
| count | `u64` | no | no | no |
| influence | `i64` | no | no | no |
| moments | 3 integers | no | no | no |
| cheapest | 1 integer | yes | no | yes, for costs of zero or more |
| origins: some, every | 2 sets | yes | yes | **no** |

The last three columns say which **rewrites** are allowed. An equality-saturation pass may merge `x + x` into `x` for existence. For a count that is wrong. Dropping a longer derivation because a shorter one exists is safe for existence and loses origins. So a rewrite needs the observation it is made for, not only the expression.

## 4. Where it breaks

| break | witness | what is needed instead |
|---|---|---|
| **Irreducible occurrence.** A second measurement of one edge | count 3 · 2^31, and a second source; dropping the "duplicate" loses both | store the row |
| **Shared uncertainty.** Two arms depend on one uncertain origin | the edge-wise fold is wrong; with one origin per edge it is exact (343 of 4,096 worlds) | split on each shared origin: `2^k` for `k` of them |
| **Values as the answer.** How many different total costs? | `d + 1` for small costs, `2^d` when each choice costs its own power of two | the set fold works at that size; whether a smaller state could answer is not shown |
| **Cycles** | existence settles; walks double every round (2, 4, 8) | an idempotent `or`, or a step limit |
| **Causes from effects** | two tables agree on existence, count, influence, moments and cheapest | an intervention; before it the answer is "undecidable" |

Two more limits:

- **Non-monotone influence.** Opposing causes cancel exactly to 0 while the 2^32 derivations remain. Removing opposing causes raises the influence. Withdrawals are handled by refolding, not by adding a delta.
- **Pairs of origins.** `every` finds origins that are indispensable alone. A chain that survives losing either of two origins and not both is not flagged. The smallest such set is a harder question and is not answered here.

Not tested: negation inside a recursion, thresholds (§5, infight), and n-ary causes where several inputs must hold together. In the last case the two arms combine with `and`. The algebra covers it, and no test shows it.

## 5. Can shared origins stop echo from passing as evidence?

**Yes, in the same fold.** Two tables have the same edges and 2^32 derivations each. In one, the arms come from two sources. In the other, everything comes from one.

| | derivations | origins used | needed by every derivation | after losing source 0 |
|---|---|---|---|---|
| two sources | 2^32 | 2 | none | still derivable |
| one source | 2^32 | 1 | source 0 | gone |

The count says nothing about evidence. `every` does, at the price of one 64-bit set per slot.

**The substrate already has this rule for beliefs.** `lance-graph-nal` groups evidence by stamp and refuses overlapping roots (`DependentEvidence`, `src/nal.rs:293`). `BeliefArena` carries a `Stamp`. What is missing is the connection: nothing derives a stamp from a propagation fold.

## 6. Reuse map

| mechanism | where it is | state |
|---|---|---|
| demand restriction (Magic Sets) | `Restrict` in `xlog/src/cube/body.rs` | **implemented** for cube bodies |
| demand restriction in a registered method | – | **composition missing**: the demanded range is written into the DO when the method is built; nothing derives it from the question |
| presence, bag occurrences | presence planes, `GroupReduce Count` | **implemented** |
| moments | `GroupPowerSumsI32` (`n, Σx, Σx²`), one pass per group | **implemented**; composing them along a chain is lab code |
| interventions, counterfactuals | `planner/src/pearl.rs`, `chain_counterfactual.rs` | **implemented for one chain**, over NARS truth; **disconnected** from the cube |
| dependent evidence | `lance-graph-nal`, `BeliefArena::Stamp` | **implemented; disconnected** from propagation |
| virtual address space | Holocube, DRⁿ, `virtual-address-lab` | **implemented**; numbering derivations is lab code |
| rules known ahead (Crepe) | `crepe-plan-probe` | **probe**, not wired |
| equivalent expressions (egglog) | `egglog-r2il-probe` | **probe**, exact integers only; **composition missing**: rewrites are not keyed by observation |
| infight | `perturbation-sim/src/basin.rs`: the share of lines a cascade trips | **another mechanism**: a threshold decides who trips next, so §3 does not apply. Signed influence is what this work tests |
| Scallop | donor reference in `xlog-knowledge-spine-v1.md` | **no code here**; its source was not read for this note |
| fold choice per question | – | **genuinely missing**: words exist for existence, count and sums; none for moments or sets, and none that groups, so a method spends words per edge |
| "OR a set per group" | – | **genuinely missing** terminal; origins are folded by lab code. For one edge at a time, a group count keyed by the source gives the set (§9) |
| hidden causes from residuals | – | **unknown**, see §7 |

**Refuted here:** that all multiplicity is propagation (§4, first row), and that the count of derivations measures evidence (§5).

## 7. When should a virtual consequence be stored? (proposal, untested)

Each trigger in the brief has something measurable next to it. None of this is wired or tested.

| trigger | measurable as | existing hook |
|---|---|---|
| cheaper to keep than to rebuild | rebuild cost × expected questions against bytes × lifetime | here: 4 µs against 2 KiB, so nothing is worth keeping |
| an intervention needs a witness | a plan or frame refused after a write | `FrameRefusal`; method receipts |
| an unexpected residual | observed count minus rebuilt count is not 0 | the exceptions of §4; `free_energy.rs` thresholds (0.2, 0.8) |
| a stable invariant | the residual stays 0 over independent origins | NAL stamps, Pearl certification |
| an audit duty | a declared obligation, not an inference | the class's own contract |

The proposal in one line: **keep what the causes fail to predict.** With a residual of 0, storing the consequence adds no information. With a residual, the exception is the information, and it is small.

This does not find the missing cause. A residual says that the causes are incomplete, not which one is absent.

## 8. Predictions that could fail

1. Any question whose fold meets §3 costs time proportional to the resident causes, at any derivation count. *Fails if* one is found that needs more state per group.
2. A rewrite checked against the algebra of its observation never changes an answer. *Fails if* a random expression test finds one.
3. Stamps derived from the origins fold give the same admit or refuse decisions as `lance-graph-nal` on the same evidence. *Fails if* the two disagree on one shared-root case.
4. Splitting on shared origins is only as expensive as the number of origins shared **between alternatives**, not all origins. *Fails if* a chain with many origins and few shared ones needs the full `2^k`.

Prediction 3 was tested in §10 (D-CAUSE-2) and held, for one of the two origin sets.

## 9. The same questions on `CausalEdge64` (D-CAUSE-1)

§2 used a row invented for the test. Here a cause is an edge: subject, predicate, object, thought lane (W) and `EpistemicState5`, with its source and presence beside it. Evidence: `crates/lance-graph-xlog/tests/causal_edges.rs`, 9 tests. The references are the shipped `pearl::hydrate`, the shipped `DerivationLedger`, and full enumeration.

**What carries over**

- **Existence, count and origins.** 128 resident edges answer for 2^32 derivations. A leaf takes one `Pred::MatchU64` over the edge's bits in place for each admitted pair of thought lane and certification: six for the givens in any state, one for `Causes` alone. A group count keyed by the source gives the count and the set of sources together.
- **Withdrawing one source.** The set of sources every derivation needs answers it without withdrawing anything. It agrees with the ledger's proof search for every single source. For two sources at once the set can be wrong. The fold after the withdrawal agrees with the ledger there too.
- **A premise is a choice of thought lanes.** "The givens and thought 5" is another W in the match. No edge is copied and no presence bit moves.
- **Causes or candidates.** A question can admit `Causes` alone or `CausalCandidate` as well. The reserved codes take part in nothing.

**Topology is a consequence**

Over 400 changes of presence and 32 conclusions, "does the fold find a derivation?" equals "does a fresh `hydrate` say `IndirectKnown`?" every time. A conclusion carried along and re-offered to `hydrate` goes stale, always in one way: it outlives its last intermediate. The planner already pins that gap (`open_gap_the_topology_outlives_its_only_mediator`). New here: the fold names exactly the stale edges, and rewriting the two topology bits from it gives the edge the evidence would give, in all 64 bits. No writer was added.

`hydrate` asks for one intermediate and two bindings. Over 32 diamonds no vertex satisfies it from the causes alone. With stored conclusions on the way it does, and keeps doing so after one cause is withdrawn from each arm of a diamond under them, when nothing connects the ends.

**Limits**

| limit | shown by |
|---|---|
| Subject and object are palette codes. With 97 vertices in 90 codes the count is 256 times too high | a test; the vertex's identity has to be beside the edge |
| `hydrate` does not read W: a supposition in a thought lane hydrates a given conclusion unless the caller filters it out | a test |
| Cost and signed influence have no field in the edge | not asked here; no meaning was invented for one |
| A registered method cannot do this read: its words compare whole `U32` and `I32` lanes, and none matches part of a `U64` | read from `polyfill.rs` and the `INT_EQUAL` arm of `lib.rs`, not tested |
| Every match scans the whole table. For 8, 16 and 32 diamonds: about 5, 9 and 19 µs with one match per edge, 14, 34 and 86 µs with six. §2's grouped read takes 1.6 µs for 32 | `examples/causal_cost.rs`; no group key can be taken from bits of a `U64` lane |

Certification is not derived here. It rests on a population and its trials, not on the edges.

## 10. The origins as evidence stamps (D-CAUSE-2)

Several reports state one conclusion, each from its own resident causes. `lance-graph-nal` decides from their stamps whether they may be pooled. Here the fold supplies the stamp. Evidence: `crates/lance-graph-xlog/tests/causal_evidence.rs`, 4 tests. The reference uses neither the fold's sets nor NAL: a report rests on a source when withdrawing that source changes its number of derivations, counted by walking them.

**The stamp is `any`, the sources of *some* derivation.** Over 5,000 random sets of two or three reports NAL's decision on it equals the reference every time: 1,422 pooled, 1,957 refused as dependent, 1,621 refused because a report has no derivation and so no source.

| stamp | wrong decisions where every report has a derivation |
|---|---|
| `any` | 0 |
| `every`, the sources each derivation needs | 342 dependent sets pooled, 21 independent sets refused |
| all sources resident in the table | 19 independent sets refused, none wrongly pooled |

`every` answers another question: which loss ends the conclusion (§5). As a stamp it hides evidence that is shared but replaceable.

- **Echo.** Two reports of 2^32 derivations each. From two sources their weight is exactly doubled and the confidence rises. From one source with the same truth they count once. From one source with another truth NAL refuses. One derivation and 2^32 derivations from the same source carry the same weight.
- **Repair.** NAL says that evidence is shared, not which. The intersection of two `any` sets names it. After withdrawing it from both, the pair pools whenever both reports still stand (34 of 1,253 refused pairs), and is refused for missing provenance otherwise.

**Limits.** The truth values are given, not derived from the causes. `Origins` holds 64 sources, a NAL stamp takes any `u64` root. A stamp says what is shared; it certifies nothing. No production code derives a stamp yet.

## 11. Where to start looking for a mistake (D-CAUSE-3)

Some conclusions are known to be wrong, others are trusted. A repair is a set of sources without which every wrong conclusion falls and every trusted one stands. Evidence: `crates/lance-graph-xlog/tests/causal_diagnosis.rs`, 6 tests.

- **One read is enough.** The fold gives the sources of each link once. Suspects are tried on those sets; no edge and no presence bit changes.
- **A single culprit needs no trial.** It is in `every` (§5) of all wrong conclusions and in `every` of no trusted one. A conclusion with 2^32 derivations accuses 32 sources alone and one source beside two trusted parts of the chain.
- **Several culprits need a search.** The fold returns one derivation that still stands, and the search branches on its sources. It finds exactly the smallest repairs that trying all subsets finds, on 2,000 random tables.
- **The consequences are known beforehand.** The steps that fall with a repair are the ones `pearl::dehydrate` lowers after it.

**What helps is trust, not damage.** With one wrong conclusion reported, a pick among the repairs with the fewest sources is right in 50% of random cases; with three trusted ones added, in 73%. Preferring the repair that breaks least is no reliable improvement: it falls to 69% there.

**Limits.** A repair explains the mistake and does not prove it. Blame falls on whole sources, so a source that is right and wrong at once is not named. A conclusion that is missing is another question. The search is exponential in the size of the repair and needs a maximum.
