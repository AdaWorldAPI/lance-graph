# XLOG as the reasoning organ of the shared loop: stage plan v1 (D-XHG)

**Status:** PLAN / DOCS ONLY. Starts per card once the named D-XCPU cards are merged; it does not wait for CUDA removal.
**Which "Holy Grail":** the programme in EXO-584 (ahead-firing `BatchWriter`), EXO-585 and EXO-586 (done), EXO-587 (thin consumer projections). This plan adds what XLOG contributes to it. `normalized-entity-holy-grail-v1` and the English-story work are different things and are not touched.
**Laws, loop, stop rules, tolerances:** `xlog-cpu-endgame-v1.md` §3–§5 and §7.

## 1. The goal in one paragraph

Facts live once, in the cube. A question states what it needs: one bit, a number up to `k`, a full count, or the reasons. Only that is computed: a shader bound once to the lanes, drawing into planes it was given (`xlog-cpu-endgame-v1.md` §3.1). Nothing is looked up in a table. A change recomputes only what it can reach. Any answer can say why it holds and how strong its evidence is, and a change can be tried before it is made. Consumers read these answers; none of them owns a copy.

| Question | Served by | From |
|---|---|---|
| Is it so? | presence | XLOG, Quack |
| How many, or at least `k`? | grouped count with a limit | D-XCPU-1B, 5C |
| Only for this customer? | bound group, magic seed | D-XCPU-5A |
| What changes if I do this? | staged change, two and-nots | D-XCPU-6D, Nucleoid's `suppose`/`diff` |
| Why? | the body restricted to one answer | D-XHG-1, Nucleoid's `why` |
| How sure? | every source the reasons use, then evidence over disjoint sources | D-XHG-2a, D-XHG-2 |
| What must be redone now? | reach over the rule graph, then touched groups | D-XCPU-6A, 6C |

## 2. Constraints taken over from EXO-584..587

- One Lance write path: `MailboxSoA::cast_on_behalf` → `BatchWriter` (EXO-574). XLOG never writes.
- No new scheduler, event bus, writer, executor or registry. `MailboxFleet` stays quarantined.
- No invented class ids. Behaviour is registered at `0xFFFF :: 0xF###`; the `BindStore` is the registry.
- R2IL checks parity; it does not execute (EXO-325).
- Evidence as `repo@SHA:path:line`. No merge without the owner's approval.

## 3. What Nucleoid gives us, and what it does not

Read from its source at `9747a7f`; not built or run.

| Its idea | Here | Card | Take it because |
|---|---|---|---|
| Structure and value dependencies are separate; stop when nothing changed | presence readers and count readers | D-XCPU-1E | saves a rebuild without a second graph |
| exists, at least, exactly, all as separate quantifiers | counting limit | D-XCPU-5C | the walk can stop early |
| Path search from both ends | meet in the middle | D-XCPU-5B | both directions are already lent |
| `suppose`, then `diff` | staged change and two and-nots | D-XCPU-6D | staging exists |
| `why` | witnesses for one answer on demand | D-XHG-1 | nothing is stored for it |
| The dependency graph: which field reads which | one relation over field positions, on resident lanes | D-XHG-9 | one rule is one edge, however many objects there are |

**Not taken:** its carriers for that graph (string keys, `IndexMap` and `IndexSet`, one node per object), its own scheduler, and re-walking parents to find dependents. Each would be a second population or a second scheduler (L1, §2). It has no magic sets and no multiplicities, so it settles nothing about either.

## 4. Cards

### D-XHG-0 Contract of an answer
- **Goal:** one small type a consumer can ask with. `Need { Exists, AtLeast(k), Count, Values(op), Why(limit) }` plus a bound group. Pure data in the crate that owns the executor, no engine type in it.
- **Gate:** each variant maps to exactly one existing terminal; a table in the doc names it. If a variant needs a new terminal, it is a missing D-XCPU card, not a new engine.
- **Needs:** D-XCPU-1B, 5C, 6D merged. Do not define the type before its terminals exist.

### D-XHG-1 Why
- **Steps:** restrict every head variable to the asked answer and emit at most `n` witnesses in the body's order; for a recursive head, one shortest derivation by rounds: keep the round in which a pair first appeared, recomputed for the asked pair, not stored for all.
- **Oracle:** replay each witness atom against the base relations; each derivation step must be one rule application.
- **Gate:** a true answer always has a witness; a false one never; a cycle never explains itself by itself.
- **Disable run:** drop the round order → a self-supporting derivation appears.
- **Compare with:** `LogicProgram::proof_traces` for the wording users already see.

### D-XHG-2a Every source an answer rests on
- **Goal:** for one answer, the set of sources of every fact that some reason uses. XLOG owns this question, in `xlog-cube`.
- **Why not from D-XHG-1:** that list holds at most `n` reasons. A shared source in a reason it leaves out would be missed, and two answers would look independent when they are not.
- **Steps:** (1) the host names sources in a relation of its own, `(fact, source)`, beside the facts. Never a column of them: a column can change an aggregate. A fact may have several sources; the key is the fact's ids, not a stored copy. (2) From the asked answer down, bind the head of every rule that derives a needed fact and ask each atom for its rows under that binding (`Cube::body_pair_restricted` and its siblings). (3) The result is a sorted set of `u64` without repeats, which is what `nal::Evidence::stamp` takes; or "no answer", which is not an empty set; or a refusal by name.
- **Refused by name:** negated atoms, aggregates, computed columns, rule shapes the walk does not take, and a used fact without a source.
- **Gate:** against a search over all derivations no source is ever missed; without recursion none is too many. In recursion, sources from detours round a cycle are allowed and their number is printed. The program's answers are the same with and without the source relation.
- **Disable run:** drop the check for facts without a source → a set known in part is returned as complete → red.
- **Needs:** nothing.

### D-XHG-2 How sure
- **Today:** `nal::Revision` combines two pieces of evidence only when their stamps share no source, and refuses an empty stamp. `Origins::any` is the stamp a revision needs, `Origins::every` is not (#2485).
- **Steps:** (1) one answer is one piece of evidence, stamped with the set from D-XHG-2a. The host supplies the sources and the truth value. (2) The causal session adds the call from that set to `nal::Revision` in lance-graph; `xlog-cube` gets no NAL dependency. (3) An evidence number never changes whether an XLOG answer is true; it stands beside it.
- **Gate:** duplicating a source does not raise confidence.
- **Disable run:** combine without the disjointness test → confidence rises on a duplicated source.
- **Out of scope:** source names that outlive a run, and a `CausalEdge64` without a stamp; both are EXO-138.
- **Needs:** D-XHG-2a. The split between the two sessions is agreed on EXO-669.

### D-XHG-3 Weighted mode, named and separate
- **Goal:** `mults` as an answer a caller asks for: bindings weighted by how often each base row occurs. XLOG's own `count` never uses it (L4).
- **Steps:** a separate terminal beside 1B that multiplies the per-atom multiplicity at each bound pair; refuse it where a presence plane is an operand, because presence has forgotten the number.
- **Gate:** equals a scalar bag join; differs from 1B on a fixture with duplicates and equals it without.
- **Not before a consumer asks.** Codegraph's repeated `CALLS` edges are the likely first; that is EXO-50's call.

### D-XHG-4 Rules as registered behaviour
- **Today:** the lens `0xF100` declares XLOG words; `xlog-cube` refuses them (`Refusal::Behaviour`). Composition of registered methods works but cost about 140 µs and 2,151 allocations for 128 rows, because no word group is executable (MEASURED, #2477–#2485).
- **Steps:** (1) an executable word group for one admitted body: bind once, run many. (2) Registration through `BindStore::register`; a second registration of one address is refused.
- **Gate:** the same 128 rows with no per-row allocation, time in µs; the answer equals the direct body call.
- **Stop if:** it needs a second registry or a decoder of its own.

### D-XHG-5 One relation, lent
- **Needs:** D-XCPU-1F.
- **Goal:** XLOG rules run over a relation another owner lends (`RelationSource`), first over the test source in dt64, then over Codegraph when EXO-50 says its lender is ready.
- **Gate:** no copy of rows (allocation test); retiring an edge in the owner is seen at the next generation, and a stale view is refused.

### D-XHG-6 A change triggers exactly what it reaches
- **Goal:** EXO-584's ahead-firing writer learns from XLOG **which** heads a published version can affect. XLOG answers a question; the flow decides and writes.
- **Steps:** a function `(plan, changed relations, changed groups) → affected heads and groups`, from D-XCPU-6A and 6C. No subscription, no loop, no state.
- **Gate:** against full recomputation: no affected head is missed; the number of falsely named ones is printed.
- **Disable run:** ignore reads through negation → a missed head turns the test red.

### D-XHG-7 First whole loop
- **Goal:** one real question, end to end, over published data: read a version, ask, preview a change, let the flow write it, see only the reached part recomputed, ask why.
- **Consumer:** chosen by the owner from EXO-587's list. Public repositories only; nothing about a private consumer enters this one.
- **Gate:** the answer after the write equals the preview; the answer after a restart from Lance equals the answer before; every number in the report comes from the run.
- **Done with this stage means this card is done.** Before it, nobody calls it the Holy Grail.

### D-XHG-8 Probe: write only what changed, by coverage
- **Idea:** the bit that selects in memory also selects on disk. Positions are reserved; a write claims only the cells it covers. No selection vector on the way out either.
- **Today:** Lance 15 has it as data overlay files, not yet released (`presence-stride.md` § Open). One changed cell costs a 512-byte row image in our cycle store.
- **Owner:** the write path is EXO-574 / EXO-584. This card is a standalone probe on a throwaway dataset and changes no writer.
- **Steps:** (1) a table of reserved rows; publish 1, 64 and 4,096 changed cells once as row images and once as an overlay whose coverage is the change plane. (2) Read back at both versions. (3) Clear a presence bit and publish it. (4) Repeat in a **release** build with and without the environment variable.
- **Report:** bytes written, bytes read back, versions, and time in µs as a storage cost, not a gate. Include what 100 stacked overlays cost a reader, because each one is consulted.
- **Gate:** both forms read back equal; the older version is unchanged; the release build without the variable refuses, and the test says so.
- **Disable run:** use presence instead of change as coverage → the cleared cell shows its old value → red.
- **Not before release:** no production dataset gets the flag. Every reader without the variable would refuse the whole dataset.

### D-XHG-9 Dependency graph at field addresses
- **Decision:** the owner took the graph as the sixth idea, "census first" (2026-12-29, EXO-668), and set the form: resident lanes and register contract law addressing; no BTree or the like.
- **Goal:** what does a change to this field reach (`affects`), and what does this field rest on (`why`, shape only)? Answered by the reach terminals that exist.
- **Today:** in Nucleoid every node is a string key in an `IndexMap`, copied per object, and each question is a walk with a `seen` set (`src/graph.rs:21-83`, `:194-199`, `src/graph/reach.rs:9-29`, at `9747a7f`).
- **Addressing.** Rows of `xlog-cpu-endgame-v1.md` §3.2, none new:

| Nucleoid | Here |
|---|---|
| class `$Person` | its classid |
| field `x.name` | field position under the class's basis digest (#2332) |
| object id | row ordinal in the class's resident population, with its presence bit |
| a class rule | a law lane where the value follows from the key, nothing stored (#2160); otherwise a behaviour registered at `0xFFFF :: 0xF###` |
| a condition or block, keyed by its source text | the same registered behaviour word, never the text |
| one copy per object | no copy: one rule over the population's presence plane |
| `dependencies`, `dependents` | the two directions of one pair plane over field positions |
| `seen` set, pending list | presence planes |

- **Never here:** `BTreeMap`, `BTreeSet`, `HashMap`, `HashSet`, `IndexMap`, `IndexSet`, a sorted list searched by key, a string after intake, a node per object, a second registry, a queue or an order of execution. This holds for tests and oracles too (L10).
- **Census (done, reported on EXO-668):** 65.1 % (363 of 558) and 56.1 % (536 of 956) of Nucleoid's own class programs never change a class's fields after its first object. In all 587 that add one, the field is spelled in the program text. These are specification and training programs, not production ones.
- **Steps:** (1) Intake: a class's fields come from every statement that names one, not from its declaration. Each name is resolved once to a position. (2) A field in a later statement takes the next free position; no earlier position moves, and the basis digest changes. A removed key keeps its position; whether an object has it is presence. (3) Three relations over field positions, each a pair (field read, field that reads it): ordinary reads, fixed-anchor reads (the only ones Nucleoid lets close a cycle), and membership reads. (4) `affects` is `SetExpr::reach` from the field, `why` is `reach_back`. Both include the field asked about, so take its bit out unless a cycle leads back to it.
- **Where:** a test-only lab. It does not edit `cube.rs` or `cube/body.rs`.
- **Oracle:** recorded answers of Nucleoid, committed with their programs and its commit. No new dependency.
- **Gate:** for every fixture and every field both sets equal Nucleoid's, and some are not empty; the fixtures include a chain of three, a diamond, an anchor cycle, and a field that arrives late. The relations have the same rows with 1 and with 1,000 objects. A condition that belongs to no class is bound to a registered behaviour or refused by name, never dropped. The report counts programs, fields and questions.
- **Disable runs:** swap the directions; key a relation per object; merge anchor reads into ordinary ones; treat a membership read as a value read. Each turns a test red.
- **Stop if:** two spellings of one condition can only be matched by their text, or it needs a second registry.
- **Built by:** the session that posted EXO-668. It serves D-XHG-6 and D-XCPU-6A, and nothing waits for it.

## 5. Order

`0 → 1` and `2a → 2`. These two chains, `4`, `5`, `6`, `8` and `9` are independent of each other. `7` needs 0, 1, 6 and EXO-584. `3` waits for a caller.

## 6. Signs that an agent has strayed

- A new struct holds rows that the cube already holds.
- A type is called `Engine`, `Scheduler`, `Bus`, `Store` or `Registry`.
- A key is looked up in a map instead of read at its address.
- An answer is assembled by looping over rows outside a `materialize_*` function.
- A test compares two calls of the same function.
- A plan grows a second plan. Correct this file instead.
- Work continues on a card whose "today" line is no longer true.

Any of these: stop, revert to the last card boundary, and post what happened on `P-EXO-10`.
