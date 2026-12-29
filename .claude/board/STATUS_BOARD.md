## D-HAC: HELIX-API-CONVERGENCE-01, one meaning across external APIs (2026-12-29)

Plan: `.claude/plans/helix-api-convergence-01-v1.md`. Umbrella: EXO-670.

| D-id | Deliverable | Status |
|---|---|---|
| D-HAC-0 | One bound predicate answers rows, counts and counts per group on a live intake table (EXO-489) | Shipped (#2564) |
| D-HAC-1 | DuckDB API (EXO-671): C API census, live lanes read through Arrow (#2565). Python relational API census open | In progress |
| D-HAC-2 | PostgreSQL external API (EXO-672): what four clients send (#2565); SQL text into Quack, `lance-graph-sql-quack` (#2567); a server, `lance-graph-pg-wire` | In PR |
| D-HAC-3 | Python bindings and external conformance harness (EXO-673): `lance-graph-live-py` | Shipped (#2565) |
| D-HAC-4 | NumPy (EXO-674): lanes borrowed, read-only | Shipped (#2565) |
| D-HAC-5 | PyTorch (EXO-675): a copy; judge of counts | Shipped (#2565) |
| D-HAC-6 | Capability ledger (EXO-676), checked by a test | Shipped (#2565) |

## D-CDF: Cypher planning without DataFusion (2026-12-26)

Plan: `.claude/plans/cypher-df-free-planning-step2-v1.md`. Step 1 (the front end is `lance-graph-cypher`) merged as #2497.

| D-id | Deliverable | Status |
|---|---|---|
| D-CDF-2A | Planner query features from the syntax tree; one parser per Cypher text | Shipped (#2509) |
| D-CDF-2B | Two-hop `count` as `Σ_b in(b)·out(b)` over two edge tables | Shipped (#2509) |
| D-CDF-2C | Rows of one population: a kept mask and where the columns live | Shipped (#2509) |
| D-CDF-2D | A later pattern joins on the node it shares (wrong answers on DataFusion too) | Shipped (#2509) |
| D-CDF-3A | Conditions on the nodes of one hop and two: presence bit × selection vector at the edge's row, no gather; a two-hop count is one masked sum; the lowering writes Quack's `bind::Draft` (plan step 3) | In PR |
| D-CDF-3B | Top-k | Queued |
| D-CDF-4 | 64-bit integers, dates | Queued |

OPEN: `WITH b MATCH (b)…` does not plan.

## D-XCPU / D-XHG: XLOG from GPU to CPU, then the shared loop (2026-12-26)

Plans: `.claude/plans/xlog-cpu-endgame-v1.md` (rules, order), `xlog-cpu-endgame-cards-v1.md` (cards), `xlog-holy-grail-stage-v1.md`. Linear: EXO-377, EXO-584..587.

| D-id | Deliverable | Status |
|---|---|---|
| D-XCPU-0A | `xlog-cube` in xlog CI: the `cpu-cube` job builds and tests it on every pull request | Merged |
| D-XCPU-0B | `ENGINEERING.md`: the CPU is the production backend, no CUDA (owner, 2026-12-26) | Merged (xlog #33) |
| D-XCPU-0C | Generated parity ledger | Queued |
| D-XCPU-0D | Census oracle with arithmetic. Part 1: base relations with a float column get typed rows, and the naive evaluator reads floats by its own total order. Part 2: `is`, `count`, `sum`, `min` and `max`. `logsumexp` has no second evaluator; Datafrog has neither arithmetic nor aggregates | Part 1 merged (#2522), part 2 in PR |
| D-XCPU-R0 | CI refuses a new `BTreeMap`, `BTreeSet`, `HashMap` or `HashSet`: `.claude/tools/map_retirement.py`, compared with the merge base. Census 2026-12-26: 4,656 uses left in lance-graph | In PR |
| D-XCPU-R1..R7 | Trees and hash maps leave: cube, `xlog-cube`, dt64 registry, XLOG front end, ported crates, other lance-graph crates, oracles | R2: `xlog-cube` keeps its state in lanes read at the label (xlog #35), 264 to 123 uses, all but two in tests; the row loop's row set and `negated` remain. Others queued |
| D-XCPU-1G part 1 | Body terminals over caller-owned buffers: `Cube::body_answer_into`, `body_pair_into`, set evaluation inside them; 0 allocations per call | Merged |
| D-XCPU-1G part 2 | Joins, semijoins, counts and the narrow closure over caller-owned buffers: `support_into`, `bag_count_into`, `join_size_with`, `column_counts_into`, `closure_into`; 0 allocations per call. A semijoin's support reads presence rows | Merged. Open in 1G: `nary_groups`, the prepared view fold, moving callers off the allocating forms, the position-list timing |
| D-XCPU-1A | The body planner holds `2^k` sets instead of `4^k` states | Merged |
| D-XCPU-1H | Multiplicity as bit planes beside presence; the `n²` table is gone. As many planes as the largest multiplicity has bits, none when no pair repeats, so nothing is refused; 1I decides what an in-place add reserves | Merged |
| D-XCPU-1I | An edge change writes its own bit and count; the read after it builds nothing. Open: the second generation number that moves only when a presence bit flips goes with 1J, which owns the closures that would key on it. Unrestricted joins still fold the lanes through a tree after a change (1J) | Merged |
| D-XCPU-1E | An edge change that flips no bit keeps the plane | Closed: 1I does this |
| D-XCPU-1J | No tree on the cube's paths: refold places rows by coordinate digits, a refresh reads only the edges its log names, joins on a changed relation read planes. Open: a refresh still returns a new closure, so one that flips nothing copies it instead of allocating 0; the closure's own generation number | Merged |
| D-XCPU-1G part 3 | One prefix of an n-ary relation asked by row masks (`nary_rows_at_into`, `nary_reached_into`, `nary_counts_into`; 0 allocations) and the prepared view fold over lent buffers. The forms that own their buffers reserve only the lanes they write. Position-list timing, 16,000 rows: the mask is faster at 1/2 and 1/8 selected (6.7 against 11.4 µs, 2.0 against 3.0 µs) and slightly slower at 1/64 (0.57 against 0.52 µs) | Merged. Open in 1G: `nary_groups` still lists every row (only `nary_support` and tests use it); a guard allocates one bit per row in mask-risc; `xlog-cube` still calls the allocating body forms |
| D-XCPU-1B | A body's count grouped by one variable: `Cube::body_group_counts_into`, 0 allocations. The loop is shared with `body_pair`; variables the group has no part in are counted once, not once per position (an edge beside an unconnected triangle: 4.2 ms to 29 µs) | Merged |
| D-XCPU-1D | A guard beside a set on the free column is answered; `PreparedRefusal::GuardWithFreeRestrict` is gone. A guard depends only on a row's pair, so it is one mask over the free positions per join position, ANDed with the set into the count planes: no gather, no row mask, and a changed relation keeps its lanes unfolded | Merged |
| D-XCPU-1C | A body's count grouped by two variables, a group and a value: `Cube::body_group_pair_counts` hands each pair and its count to the caller, 0 allocations. `sum`, `min` and `max` are the caller's fold, since the cube holds positions, not values. A part joined through one variable is counted as bit planes there, so its bindings are never visited. One tile of 256, 8,000 pairs: a chain of 4 variables in 0.84 ms, about 13 ns per pair of positions; the other shapes are below 0.43 ms | Merged |
| D-XCPU-1F | A body operand may be a lent pair plane, read in place: `OperandPlane::Lent`. A plane records its frame but not its tile, so the lender names it. Answers are still copied, since they hold one direction. `PresenceAtom.plane` is now an enum; `xlog-cube` converts with `.into()` | Merged |
| D-XCPU-2A | `xlog-cube` runs one-column heads over any admitted body and zero-column relations as one truth (xlog#26). The census gains 5 agreeing rules (`has_internet`, `no_internet`, `dry`), none lost. Also fixed there: facts stored for a one-column head were dropped on the row path | Merged |
| D-XCPU-2B | `xlog-cube` joins and filters relations of more than two columns (xlog#27): the row is a hidden body variable, each column a pair relation, rows deduplicated at intake. The census gains 4 agreeing rules, none lost. Of the card's 7 rows, `user_perm` waits for 2E (its head drops a variable) and `support_2` with its query needs eleven of eight body variables. Joined relations are limited to 256 rows until 4A | Merged |
| D-XCPU-2C | `xlog-cube` runs negated atoms inside a body (xlog#29, #30): one free variable as a restriction, two as the body's own projection minus the relation, so no complement is built. `keep` and its query agree. Three free variables stay refused | Merged |
| D-XCPU-2D | `xlog-cube` counts bindings by no key, one or two (xlog#31). Counts are values, never cube ids: only copying and selecting rules read them. Both `out_degree` rules run; the census has no second evaluator for aggregates, so it lists them as unverified | Merged |
| D-XCPU-2E | A wide head may leave out body variables: `Cube::materialize_kept_over` (#2516) builds each row once and asks the other variables for one witness; `xlog-cube` uses it (xlog#32). `user_perm` agrees. Census `census-e6729c2.tsv`: 183 agree, 52 refused | Merged |
| D-XCPU-2I | Recursion over several binary relations stays on presence planes: mutual recursion, two members in one rule, host rows (xlog #37). Two mutually recursive relations over 200 rounds add 3 cube relations instead of 806. Still on the row loop: a negated pair in the recursion, a head naming a variable twice, a wide relation read by another, host rows for a wide member | Merged |
| D-XCPU-2F | Filters over typed columns (xlog #38, #39): a comparison is made once per id and becomes a set, an order between two columns once per pair of ids and becomes a relation the body joins. All 16 float rows of the census now agree with the naive evaluator; none lost. A comparison of values is refused while a relation that may hold some was put as plain ids | Merged |
| D-XCPU-2G | `xlog-cube` runs rules that compute (`Z is X + Y`), and one-column members of a recursion (xlog #40). A new value takes the next free id, so no id moves | Merged |
| D-XCPU-2H | `sum`, `min`, `max`, `logsumexp`, any number of keys, and rules that read their results (xlog #41). Census `census-8416bb6.tsv`: 221 agree, 13 refused. Refused by name: an aggregate over a computed value, a sum above `u32::MAX` | Merged |
| D-XCPU-3A..3C | Typed host intake, CPU `run`, example parity | Queued |
| D-XCPU-4A..4D | More than 256 ids: bodies, recursion, packed egress, wide recursion | Queued |
| D-XCPU-5A..5C | Demand: bound aggregate, both-ends reach, counting limit | Queued |
| D-XCPU-6A..6D | Change: affected components, delete and rederive, touched groups, preview | Queued |
| D-XCPU-7A..7D | Epistemic: reduction probe, ordinary route, world views, negation cycles | Queued |
| D-XCPU-8A..8D | Probability: CPU circuit compiler, sampler, gradients, evidence | Queued |
| D-XCPU-9A..9C | Solving: CPU CDCL, MaxSAT, proofs | Queued |
| D-XCPU-10A..10C | Induction without a provider | Queued |
| D-XCPU-11A | Model census and owner decision | Queued |
| D-XCPU-11B..11F | Models on CPU (blocked on 11A) | Queued |
| D-XCPU-12A..12D | Python, DLPack, CLI `prob`/`solve` | Queued |
| D-XCPU-13A..13C | Switch defaults, delete CUDA, test disposition (needs owner) | Queued |
| D-XCPU-14A..14C | Convergence: Ascent, Crepe, egglog, DialEgg | Queued |
| D-XHG-0..8 | Answer contract, why, evidence, weighted mode, registered rules, lent relation, reached heads, first whole loop, coverage-write probe | Queued |
| D-XHG-2a | Every source an answer rests on, in `xlog-cube` | In progress |
| D-XHG-9 | Nucleoid's dependency graph at field addresses, on resident lanes (EXO-668) | Queued; census done |

## D-DT64-XB: cross-basis reads, branch lenses and relation paths (2026-12-15)

Plan: `.claude/plans/dt64-cross-basis-reads-v1.md`. Linear: EXO-619, EXO-634 (owner decisions).

| D-id | Deliverable | Status |
|---|---|---|
| D-DT64-XB-0 | Design: branch lens `0xBBAA`, `Touch` on `MethodBinding`, reverse trigger lookup, RBAC by full classid, consumer resolver | In PR (docs only) |
| D-DT64-XB-1 | Contract: `branch_classid`, `classid_branch`, `is_branch_lens`, OGAR mirror and drift test | Queued |
| D-DT64-XB-2 | DT64: a branch basis read by full classid (`lens_fields`), never page 1 | Queued |
| D-DT64-XB-3 | DT64: `MethodBinding::touches`, validation per final basis, literal migration | Queued |
| D-DT64-XB-4 | DT64: `methods_triggered_by(basis, field)` across classes | Queued |
| D-DT64-XB-5 | ogar-rbac: `field_mask_for(role, classid)`, page-1-compatible default | Queued |
| D-DT64-XB-6 | OGAR converter: consumer `BasisResolver`, default reproduces today | Queued |
| D-DT64-XB-7 | odoo-rs: page-2 `CodebookPage`, resolver, census re-measured | Queued |

## D-XLOG-NARY: n-ary relations as key lanes under a Cartesian law (2026-12-13)

Plan: `.claude/plans/xlog-nary-dr-presence-v1.md` (merged #2361). Linear: EXO-377 (W4).

| D-id | Deliverable | Status |
|---|---|---|
| D-XLOG-NARY-0 | Design: k key lanes at one ordinal, Cartesian law address, trie withdrawn | Shipped (#2361, merged `627fde2`), docs only |
| D-XLOG-NARY-1 | Cube n-ary relation, `CartesianLaw`, per-call prefix groups; `k = 2` equals `x · n + y` | Shipped (#2362 `cf6065e`; review fixes in #2363) |
| D-XLOG-NARY-2 | Per-column DR64/DR256 axes; xlog-cube admits n-ary heads | Shipped: axes #2363 `6b83870`; xlog#20 `2bcb918` holds wide heads as n-ary relations; census 122 → 171 oracle-agrees, 0 refused-on-data |
| D-XLOG-NARY-3 | Recursion over n-ary heads (semi-naive delta per row presence) | Queued |
| D-XLOG-NARY-4 | DR64 vs DR256 measurement on the corpus | Queued |
| D-XLOG-CONT-1 | A `PairAnswer` as a body operand (`PresenceAtom`, `body_pair_over`), `andnot_assign`, operand counters | In PR (lance-graph, branch `ccr-85acaff0-oszq40-w2-operand`) |
| D-XLOG-CONT-2 | xlog-cube: a recursive SCC with one binary member keeps its delta/full as planes; no round decodes or adds a relation | In PR (xlog, branch `ccr-85acaff0-oszq40-w2-continuation`) |
| D-XLOG-CONT-3 | Borrowed intake from a source `LaneSource` into the cube (seam A) | Open; the cube still copies host pairs at intake |

## D-LGF: LG flow × ON/WHEN/DO behaviour architecture map (2026-12-10)

Plan: `.claude/plans/lg-flow-behaviour-architecture-map-v1.md`. Documentation only. Linear: EXO-582 (A2A), decisions EXO-573..577, DECISION NEEDED EXO-578..581.

| D-id | Deliverable | Status |
|---|---|---|
| D-LGF-0 | Architecture map with graded claims, open decisions, plan and tests | Shipped (#2337, merged `8c21eda`), docs only |
| D-LGF-1 | Activation → lens registration gate in DT64 (T-L1, T-L2) | Queued (EXO-580) |
| D-LGF-2 | Plane geometry test + dirty-plane cascade probe (T-P1..3, T-NS) | Queued (after D-LGF-1) |
| D-LGF-3 | LG flow trigger table + scheduler, authoring compiles to `register` (T-F1..3) | Queued (EXO-581, EXO-578, EXO-579) |
| D-LGF-4 | Azure Functions `chunk_text` through z8run, first external projection (T-Z1..3) | Queued (EXO-569) |
| D-LGF-5 | Dialect alias tables: VRL, PowerShell reporting, Power Automate / n8n (T-A1) | Queued (EXO-95) |
| D-LGF-6 | Durable semantics on the LG flow seat; durable-rs regraded as a consumer (T-W1, T-W2, T-W2b) | Queued; gated on O-16, deferred (EXO-574) |

## D-REGC: register contract reconciliation (2026-11-21)

Plan: `.claude/plans/d-regc-register-contract-reconciliation-v1.md`. Knowledge: `.claude/knowledge/register-contract-reconciliation.md`. Documentation only; evidence from zammad-rs #95–#97 and #2146–#2151.

| D-id | Deliverable | Status |
|---|---|---|
| D-REGC-0 | Knowledge doc, plan, ⊘ notes on d-dt64-7 §1f and waben:1266 | In PR, docs only |
| D-REGC-1 | DT64 read through one class lens (frame, scope and order checks only) | In PR: `LaneBinding::{check_bound, borrow_all_present_bound, borrow_all_selected_present_bound}`; `lance-graph-pg-row::Reader` opens through them; `tests/bound_read.rs` (4 tests) |
| D-REGC-2 | Basis checked once at `register`; per-read basis re-check retired | In PR (additive): the by-reference read keeps the O(1) store-digest compare and drops the trip through the view; `check(view)` unchanged; disable `disable-bound-digest` red. Basis share of the census not yet measured |
| D-REGC-3 | A delete writes −0 on every lane and clears the live bit | Queued (EXO-337 / EXO-294) |
| D-REGC-4 | Presence plane on a selection for an outer-join side with no row | Queued (needs decision on the form) |
| D-REGC-5 | `CubeLanes: SelectionSource`, selections issued by DR | Queued (EXO-329) |
| D-REGC-6 | Strided forms of the lane-only predicates a recorded workload uses | Queued (count first) |
| D-REGC-7 | Keys resolved once per distinct key per frame | Queued (after D-REGC-5) |
| D-REGC-8 | Cube across several tiles; bijection after `add_edge` / `refold` | In PR: `lance-graph-xlog/tests/cube_tiled_bijection.rs`: 600 ids over 3 tiles, bijective, unchanged through edges and refold; 1 lookup per listed tile per key (1800 for 600 keys) |
| D-REGC-9 | Consumer intake on shared coordinates; join as an aligned pass | Queued (EXO-140) |
| D-REGC-10 | PostgreSQL egress: absent text cell → `''` or NULL by column default | Shipped (#2152). zammad-rs adopted it (re-read 2026-11-22 at zammad-rs `d81ac8a`: `quack-shadow/src/bound.rs:14-23`, `:445` `AbsentAs::Null`, `:772` `Reader::open_selected`); `entries/2026-11-22-consumer-synergy-zammad-rs-report-rs.md` |
| D-REGC-12 | PostgreSQL row polyfill for consumers: `lance_graph_contract::pg_row` + `crates/lance-graph-pg-row` | In PR: `tests/pg_gate.rs` = model oracle = PostgreSQL 16.15 on 4 cases (276 / 139 / 82 / 276 rows); 3 disables red |
| D-REGC-13 | DR projection descriptor names its row order (Ordinal / Morton); readers refuse a mixed order | Queued (needs DT64 / DR decision) |
| D-REGC-14 | `lance-graph-intake`: data as config, class as config facade over pg-row / DT64 / DR | In PR: 24 tests; PostgreSQL 16.15 = model on 276 / 139 / 82 / 276 rows; 2 disables red; caveats and open ends in `knowledge/consumer-surface-data-and-class-as-config.md` §6–7 |
| D-INTAKE-2A/B/C | Text codes in DT `CodeTable`; `Table::append` (no rebuild); kept `SelectionRef` replayed with no predicate work | In PR: 28 tests; PostgreSQL 16.15 equal for one-shot and three-append builds |
| D-INTAKE-2D | DuckDB 2.0.1 benchmark, cold vs warm | Measured: warm replay 58–64 ns flat; P1 count 6.3–8.8 ns/selected; FAILED gates: `rows_of(4096)` (272–357 ns per row), P2 count and `select_ref` at 10^6 rows |
| D-INTAKE-2G | Sink-based cell writer in pg-row | Queued (fixes the decode gate) |
| D-INTAKE-2H | Validity planes kept per data version | Queued (fixes the count gate) |
| D-REGC-11 | zammad-rs store onto owner-held 512-byte rows lent as `Strided` | Queued (zammad-rs side, after D-REGC-6) |

## D-GPW: global pattern words (2026-11-19)

Plan: `.claude/plans/global-pattern-words-v1.md`. Documentation only.

| D-id | Deliverable | Status |
|---|---|---|
| D-GPW-0 | Plan and the four owner decisions (lens, absent-case variants, relation to `Logic`, call parameters) | In PR, docs only; decisions open |
| D-GPW-1 | Census of every pattern match in lance-graph and its consumers, counted from source | Queued |
| D-GPW-2 | The absent-case policy as a declared parameter beside `Logic` | Queued (needs decision 2) |
| D-GPW-3 | The across dimension: one pattern word over a declared relation, SQL and MeTTa alias names | Queued (needs decisions 1 and 4) |
| D-GPW-4 | The within dimension: a value's parts declared at intake | In PR, first step: SQL `LIKE` resolved at Quack's bind into the identities it covers (entry `2026-11-19-d-gpw-quack-like-at-bind.md`); other spellings and a declared split of a value not started |
| D-GPW-5 | zammad-rs: `under` and `LIKE` replaced by the word, own paths kept as oracle | Queued (zammad-rs side) |
| D-GPW-6 | `lance-graph-metta` front end lowering `match` onto the word | Queued (metta-polyfill-v1) |

## D-OJC — loading an ontology is the compile step (2026-11-24)

Plan: `.claude/plans/ontology-jit-compile-v1.md`

| D-id | Deliverable | Status |
|---|---|---|
| D-OJC-0 | Plan and four owner decisions (DN type home, axioms as laws, callcenter `dn_path`, name-keyed lookups) | In PR, docs only; decisions open |
| D-OJC-1 | Phase A tests (oracle, no-alloc read, prefix subtree, determinism, silence twins) | Queued |
| D-OJC-2 | Frozen positional dictionary | Queued |
| D-OJC-3 | Hierarchy layout | Queued (decision 1) |
| D-OJC-4 | Axiom → law | Queued |
| D-OJC-5 | Frame and version | Queued |
| D-OJC-6 | DOLCE/FIBO/schema.org and Schematron through the compile path | Queued |
| D-OJC-7 | OGIT, OBO/SNOMED, code graph, WordNet, EU law producers | Queued |
| D-OJC-8 | Load and read cost | Queued |
| D-OJC-9 | Lazy compile of one class with its ancestors (amendment §6; runtime is D-LWS) | Queued |
| D-OJC-10 | Dimension table and CSR lanes in the frame, read in place by DR (amendment §7) | Queued |
| D-OJC-11 | One external engine (Datafrog first) reading the frame's CSR without copying, compared with XLOG | Queued |
| D-OJC-12 | Retrieval over the frame (RAG / RIG), pinned version as cache (amendment §9) | Queued |
| D-OJC-13 | lance-context codebook table bound through DR, versioned in the `BindStore` (amendment §10) | Queued (decisions 5-7) |
| D-OJC-14 | Dependency fence: lance-context outside the workspace graph | Queued |
| D-OJC-15 | lance-graph's code graph and review history loaded through the compile path (amendment §11) | Queued |
| D-OJC-16 | Repo laws as registered WHEN conditions with derivations | Queued |
| D-OJC-17 | Grounded reviewer under LG-COG-001's four arms (#2077 / #2078) | Queued (their decisions) |
| D-OJC-18 | `LaneSource` over a lance-context `id` column; a context as a bag; dimension / CSR per snapshot (§10a) | Queued |
| D-OJC-19 | `IdLookup` seam in lance-context, scanner filter as default (§10b) | Proposed in lance-context PR #1 (docs only); code queued |
| D-OJC-20 | DataFusion and Quack side by side as oracle on a pinned version (§10b) | Queued (decision 8) |

## D-OMR — ontology ↔ method registry through the `lance-graph-ontology` cache (2026-11-18)

Plan: `.claude/plans/ontology-method-registry-v1.md`. Discussion: EXO-291. Subordinate to D-DT64-7 (plan §9); the remaining rows are consumers of it.

| D-id | Deliverable | Status |
|---|---|---|
| D-OMR-0 | Plan and the five owner decisions (minting, cache schema bump, odoo constants, promotion, call parameters) | In PR, docs only; decisions open |
| D-OMR-1 | `MappingProposalKind::Method`, row fields, cache `SCHEMA_VERSION` bump | Withdrawn (plan §8: the BindStore is the method registry) |
| D-OMR-2 | `ActionDef` → Method proposal (OGAR #385 re-targeted from `BindStore` to the registry) | Queued (OGAR side) |
| D-OMR-3 | Method rows → `MethodBinding`s for one class at one schema revision | Withdrawn (plan §8: no hydration step) |
| D-OMR-4 | odoo: proposals beside the compiled consts, with an agreement test | Queued |
| D-OMR-5 | HIRO: a Knowledge Item as a Method proposal with a Kleene WHEN | Blocked: no Knowledge Item reader and no samples exist |
| D-OMR-6 | Promotion step for rows below confidence 1.0 | Withdrawn (plan §9: Explore → Learned is a `register`, D-DT64-7 §3) |
| D-OMR-7 | zammad-rs: Rails callbacks and scopes registered the same way | Queued |
| D-OMR-8 | `BindStore` registration by name: predicates resolved to a mask through the validated class view | Withdrawn (plan §9: D-DT64-7 O10) |
| D-OMR-9 | A known-but-not-executable state in the `BindStore` | Withdrawn (plan §9: contradicts D-DT64-7 D2; Explore lives outside the store) |
| D-OMR-10 | The effect class on `MethodBinding` | Queued (needs decision 3 of §8) |
| D-OMR-11 | Durable declarations and route log | Withdrawn here (plan §9: D-DT64-7 O5 / D10') |

## D-XLOG-KNOWLEDGE — XLOG as witnessed reasoning compiler: harvest and staged gates (2026-11-15)

Plan `.claude/plans/xlog-knowledge-spine-v1.md` (charter, DOCS ONLY); harvest `xlog-knowledge-spine-harvest-20261115.md`; session prompt `xlog-knowledge-spine-claude-code-prompt.md`. PR #2093 plus its fix-up.

| D-id | Deliverable | Status |
|---|---|---|
| D-XLOG-KNOWLEDGE-0 | Charter: three IR routes kept separate, donor roles, gates G0..G8, STOP conditions | In PR (#2093), docs only |
| D-XLOG-KNOWLEDGE-G0 | xlog.md + fork source harvest, page/claim/source manifest; 2.80x Scallop claim marked CONFLICT | Partial: 12 pages read, `/llms.txt` 404; manifest not built |
| D-XLOG-KNOWLEDGE-G1 | Reproduce the coverage census at pinned SHAs; add Datafrog as an independent comparator; falsifiers | Shipped (#2095): census reproduced byte-identical (lance-graph `bdee050`, xlog `beac406` = tree of `656def9`). Datafrog arm (`datafrog_arm.rs`, AdaWorldAPI fork `edd7cfc`): agrees on 85/87 oracle-agrees rules, 2 not applicable (integer constant), 0 disagree; rungs unchanged. 4 disable runs red; broken join -> 68 disagreements in the census, 0 rung changes. Entry `2026-11-15-d-xlog-knowledge-g1-datafrog.md` |
| D-XLOG-KNOWLEDGE-G1c | Positive witnesses for the 15 refused rules whose G1b reference agreement (#2109) was over empty answers only | Shipped (#2110, `3451afc67`): `witness(src, rows)` + `tests/witness.rs`; all 15 satisfiable, naive = Datafrog = hand-derived set; 4 negative controls; census rungs and reasons re-checked unchanged; 3 disable runs red. Entry `2026-11-16-d-xlog-knowledge-g1c-witnesses.md` | W5/W7 probe nominations (proposal only): `replay_reachable`, `support_2`/`usable` |
| D-XLOG-W5-A | Read-only admission analysis: can the existing cube run `replay_reachable` (G1c witness, stop at node 4)? | Done (analysis only): not admissible today. Blockers: no unary relation; no set filter on a column (`bind` takes one value, join over join is `NotASide`); `closure` is unseeded all-pairs `edge⁺` of a base relation; the fork's recursion is a host loop over owned binary rows. `wide::run_fixpoint` already is the seeded kernel; missing is a target filter. Entry `2026-11-16-d-xlog-w5a-replay-reachable-admission.md` | W5-B proposal `Cube::reach(seed, target)` over resident unary sets; operator decisions D1-D3 |
| D-XLOG-W5-B | Stored one-column sets, `SetExpr` (and/or/and-not over stored sets), `Cube::reach(seed, target)`; decisions D1-D3 (a) | Shipped (#2112 `121d0a8ef`; `set_mask` and `SetExpr::Reach` in the follow-up PR): G1c `replay_reachable {1,2,3}` / `rollback_hit {3}`, target-column fixture, BFS + `closure` differential over 40 graphs, zero programs, refusals; 4 disable runs red. Entry `2026-11-16-d-xlog-w5b-cube-reach.md` | W5-C: route the fork's one-column recursion to `reach` |
| D-XLOG-W5-C | xlog fork: route one-column heads to cube set expressions (`put_set`, Set and Reach shapes, `Report::routed`) | Shipped (AdaWorldAPI/xlog#9, `007bb19`): G1c witness, BFS differential over 30 inputs, unrouted-head and shape guards; 4 disable runs red | — |
| D-XLOG-COV-2 | Census bump: probe pins xlog `007bb19`, seeds one-column `u32` bases and supplies them via `put_set`; `route` TSV column | Shipped (#2114, `32bbf2b`): `census-007bb19.tsv` — 102 oracle-agrees (was 87), 79 refused (was 94), 49 refused-on-data, 0 disagree, 58 native-tested; exactly the 15 routed rows changed (13 set, 2 reach), the other 423 byte-identical; `put_set` removed ⇒ the P1/P4 tests fail. Entry `2026-11-16-d-xlog-cov-2-census-007bb19.md` | W7 column construction (`support_2`/`usable`); tiled `reach` |
| D-XLOG-W5-D | `Cube::add_set` / `set_mask` / `reach` on a tiled cube: ids placed at wide coordinates through `coord()`, the loop runs over `256 * tiles` positions | Shipped (#2115, `2b018cf5`): `tests/reach_tiled.rs` — 3 tiles × 694 ids, BFS over 3 graphs (ring through all tiles, dense, sparse) via `reach` and `SetExpr::Reach`; unmapped id refused as `Locate`. Disables red: ids via the first tile's map; reach truncated to one block (red by a length panic, not the BFS assertion). Entry `2026-11-16-d-xlog-w5d-tiled-reach-w7-park.md` | the xlog fork's one-column route still builds a single-tile cube |
| D-XLOG-W7 | Column construction for n-ary heads (`support_1`/`support_2`/`usable`, 3/7/10 columns) | PARKED (decision, entry `2026-11-16-d-xlog-w5d-tiled-reach-w7-park.md`): 46 of the 128 refused rules at `007bb19` have heads of 3+ columns; the cube holds pair masks, and an n-ary answer as cube columns is a tuple store (CLAUDE.md P0 zero-copy). They fail closed today. **Census (2026-11-17, `w7-census-007bb19.tsv`):** 39 wide rule heads, 22 joins with no fold consumer, 10 projections of those joins, 1 GROUP BY sum over a base relation (`sales_by_cat_region`), 6 computed columns (entry `2026-11-17-d-xlog-w7-p0-census.md`). **Bodies (2026-11-17):** cyclic and acyclic conjunctive bodies answer over the cube as count + per-variable support, rows only at the edge; four-cycle at 8192 edges 532 µs (entry `2026-11-17-d-xlog-w7-bodies.md`); #1943 views not yet lifted | revisit when a factorized or lane-plus-pointer-table representation for n-ary answers is measured in nanoseconds per query terminal. ⊘ 2026-11-17: the representation is the D-DYNBAG virtual tuple bag over the cube (a description, never stored); what remains is cyclic bodies (`tri`/`cyc`/`clique5`), lifting the #1943 virtual SoA views out of the lab, and rows at the edge; acyclic chains already run as virtual views in the lab (#1943) and guarded bag COUNT is in production (#2069). See the census entry's correction |
| D-XLOG-W7-2 | Lift the #1943 virtual SoA views: relation presence as a DR pair plane with a DT64 socket, implemented by the cube | Done (analysis only, entry `2026-11-17-d-xlog-w7-2-admission.md`): global → tile lookup exists (`MapTable::locate`, paid at ingest) but is linear in tiles (18 ns at 1, 8.5 µs per id at 256; `locate_cost`), so an index is needed past a few tiles; the owned pair plane and its DT64 socket are missing (bodies and reach rebuild rows per call); selection routing waits on EXO-46. Five PRs proposed. **Step 1 (2026-11-17):** `dr::PairPlane` merged (#2126, entry `2026-11-17-d-xlog-w7-2-pair-plane.md`). **Step 2:** the relation socket merged (#2127). **Step 3 (2026-11-18):** the cube owns and lends a plane per relation, bodies read lent rows, in PR (entry `2026-11-18-d-xlog-w7-2-cube-planes.md`); `reach` converted and a witnessed reach added in dt64 (D-DT64-REACH-1, EXO-331, entry `2026-11-18-d-dt64-reach-1.md`, in PR); steps 4-5 not started | revisit when the DR pair-plane type is approved |
| D-VRL-RECIPE-0 | `crates/lance-graph-vrl` (workspace member; reference interpreter and parity tests moved from the `vrl-recipe-probe` lab 2026-11-25, S0 of `vrl-vector-openobserve-census-v1`): the VRL read/rename/filter subset compiled into a recipe and executed on the D-DR-SELECT-K-SV path (lanes through one DT64 `LaneBinding`, one mask-risc program per terminal, positional `Rows`); no `dt64::vrl` or `simd_vrl` | Shipped (#2116, #2117); three-valued aborts in PR: equals the reference interpreter at widths 0..1000; the prepared accepting path allocates nothing (0 bytes, 0 calls at 64..65536); six signed `i32` comparisons; r2il parity over frozen F000 words (8 programs); EXO-294 presence planes through `borrow_all_present`, rows kept / dropped / unknown. Entry `2026-11-17-d-vrl-recipe-0.md` | population over cube `SetExpr`; Vector JSON ingress; parallel tiles (EXO-290) |
| D-DIRSIM-LICENSE-DR64 | Licences from ogar-az (OGAR #380) as DR64 planes over a dir-sim version: <=64 (sku, via, state) codes per tenant, read plane, exact capacity | In PR: `license::LicensePlanes`; 6 tests, 3 disable runs red (not-read->read, no 65th-code cap, no code dedupe). Next: DT64 `LaneSource` binding over the planes. DR512 reserved for users per OU per group (operator) |
| D-DIRSIM-DT64-LANES | dir-sim results through the DT64 lane socket at DR64 / DR256 / n x DR256 | In PR: `dt64::DirLanes` (feature `dt64`); axis from survivors (40,64 -> DR64; 65,200 -> DR256; 512 -> 2 x DR256; 1000 -> 4); cells read in place through `View` (overlay-correct, 0 alloc on the read path); old-version binding refused (`ForeignFrame`), foreign population refused (`NotUsers`); 4 of 5 disables red (frame-revision disable inert: the refusal is per store instance). Lanes: UPN + primary SMTP only |
| D-DIRSIM-DT64-PATHS | A user's location as bound DT64 coordinates Path1..Path16, plus a published `UserBasis` (UPN, SMTP, Path1..n) for consumers (report-rs IAM POC S3) | Shipped (#2188, merged `be002fd`): `dt64::{UserBasis, F_PATH1, PATH_IRI_PREFIX}`, path lanes read the `Dn128` level code through `View::location` (new, shared with `node_state`); 4 tests in `tests/dt64_paths.rs`. Entry `2026-11-25-d-dirsim-dt64-paths.md` |
| D-DIRSIM-DT64-PATHS-2 | One public path parser (`dt64::path_level`, allocation-free) and location to OU names (`ad::ou_names`, shared with `ad::project`); the #2188 lane-borrow allocations traced | In PR: the 3 allocations per `lane()` were dir-sim's `path_level` (`k.to_string()` per bound path field), now 0 and gated; 5 + 8 tests, 3 disable runs red. Entry `2026-11-26-d-dirsim-dt64-paths-2.md` |
| D-DIRSIM-LICENSE-DT64-1 | Licence-state planes (#2105) through the DT64 lane + selection sockets (#2106): codes bound by predicate IRI, StatePlane as a membership mask, evidence and coverage kept with the planes | In PR: Gate 0 corrections to #2105 (content-ordered codes, owned evidence, nextLink coverage); `dt64::LicenseLanes`; 512-user projection oracle-equal, warm read 0 allocs; depends on #2105 + #2106 |
| D-DIRSIM-LINEAR-RESTORE | `VersionStore::restore` continues the previous overlay along a linear history | In PR: replay+restore 1.19 ms at 1 024 re-reads (was 50 ms), 0.45 ms at 128; 64-step chain applies exactly 64 changes (old fold 2 080); branch re-folds from root; disable red. Closes the quadratic-replay open point of `2026-11-16-d-dirsim-delta-read-1.md` |
| D-DIRSIM-DELTA-READ-1 | Read what changed between observations from the stored deltas; history cost probe | In PR: `VersionStore::history` (34-47 ns, 0 alloc at 1..1024 re-reads); `view`/`diff` linear in lineage; replay quadratic (50 ms cold at 1024) - linear restore proposed. Entry `2026-11-16-d-dirsim-delta-read-1.md` |
| D-DIRSIM-REOBSERVE | dir-sim stores a re-read as its verified changes; plan intent from the nearest observation | In PR: `VersionStore::reobserve`; one membership change = 1 change, 125 B log batch vs 11 094 B for a second root; 3 disable runs red. Entry `2026-11-16-d-dirsim-reobserve.md` |
| D-MAPPING-POLYFILL-1 | PSCustomObject-style field mapping over DT64 lane socket, MapTable, Quack; consumer contract for report-rs | In PR: WIRE `MapTable::frames`; `dt64/tests/mapping_polyfill.rs` (10) + `quack/tests/xverweis_masked_read.rs` (5); 7 disable runs red. Open: same-program unique terminal for value-keyed lookup. Entry `2026-11-16-d-mapping-polyfill-1.md` |
| D-XLOG-KNOWLEDGE-G1b | Expected answers for refused rules: naive oracle vs Datafrog without the cube, for every compiled rule; Datafrog gains comparisons, wildcards in negated atoms and ground rules | Shipped (#2109, `408fdfe6a`): of 94 refused, 35 agree on non-empty answers (28 before the wider subset), 15 only on empty answers, 44 unavailable (floats, `is`, aggregates, ILP rules, non-integer bases); 0 disagree; rungs, reasons and datafrog columns byte-identical. Broken join -> 114 disagreements, 43 on refused rules. Entry `2026-11-17-d-xlog-knowledge-g1b-reference.md` |
| D-XLOG-KNOWLEDGE-G2 | Reconciliation, virtual bags, non-materializing DR execution | In PR: evidence matrix, #33 rescue map, dir-sim history map, Vector/VRL contract, trace. Falsifier `join_size_grows_quadratically_while_work_grows_with_ids` (k² pairs, 2k+1 positions, 0 rows built; disable red). First missing seam: dir-sim re-observation stored as a full root. Entry `2026-11-16-g2-dr-virtual-projection-reconcile.md` |
| D-XLOG-KNOWLEDGE-G3..G8 | MeTTa/MORK subset, Mistaber, Legalis/regelrecht, epistemic witness, AriGraph, performance | Queued; each its own owner-approved PR |

## D-VAS — virtual-address superpowers: source-owned memory, virtual properties, behaviour-aware reads (2026-11-13)

Roadmap `.claude/plans/virtual-address-superpowers-roadmap-v1.md` (PROPOSED / DOCS ONLY); lab evidence `.claude/plans/d-virtual-address-algebra-1.md` (PR 2060; its row D-VIRTUAL-ADDRESS-ALGEBRA-1 is further down this board). Implementation ledger `.claude/plans/d-vas-implementation-v1.md` (directive of 2026-11-13: implement A1 to F in the order R0 to R6).

| D-id | Deliverable | Status |
|---|---|---|
| D-VAS-A1..A4 | The mailbox as a source: frame, `LaneSource`, `SelectionSource`, typed selection folds | ⊘ 2026-12-08: `lance-graph-mailbox-lanes` retired (EXO-469); evidence below that lived in it or in `virtual-address-lab/tests/mailbox_method.rs` was removed with it, not replaced; its source stays readable at `719c575` (main) and `7588b38` (positional) as reference evidence, not as an executable obligation. A1, A2 In PR (R1, plan `d-vas-implementation-v1.md`): publication token + `lance-graph-mailbox-lanes`; a frame that outlives a borrow BLOCKED. A3 In PR (R2: `MailboxLanes: SelectionSource`). A4 NOT SUPPORTED for `u32`/`u64` lanes: `execute_sel` is `i32` only, the kernels are missing in `ndarray::simd`; the typed refusal is pinned |
| D-VAS-B1..B2 | `NodeGuid` to a current source-local coordinate; version-bound virtual property | ⊘ 2026-12-08: `lance-graph-mailbox-lanes` retired (EXO-469); evidence below that lived in it or in `virtual-address-lab/tests/mailbox_method.rs` was removed with it, not replaced; its source stays readable at `719c575` (main) and `7588b38` (positional) as reference evidence, not as an executable obligation. B1 BLOCKED: `row_for_local_key` is the declared seam and `MailboxSoA` holds no key column (a layout decision). B2 In PR (R2) on `MapTable` ids: `coords::Coordinates`, stale mapping refused |
| D-VAS-C1..C6 | Behaviour-lens association, route-bound admission, guard contract, `Guard` to Quack seam, mask-plane socket, UNKNOWN | ⊘ 2026-12-08: `lance-graph-mailbox-lanes` retired (EXO-469); evidence below that lived in it or in `virtual-address-lab/tests/mailbox_method.rs` was removed with it, not replaced; its source stays readable at `719c575` (main) and `7588b38` (positional) as reference evidence, not as an executable obligation. C1 direct class and C2 (`BindStore::admit_routed`) In PR (R1). In PR (R3): C1 for a routed `0xF###` lens (a `data class -> lens` table not built: it conflicts with D5); C3 (`Refusal::GuardLaneOutOfBasis` at `register`); C4 (`lance_graph_quack::set::lower_set`, `mailbox_lanes::when`); C6 in Quack (`SetFilter::where_true`), NOT SUPPORTED on the mailbox (no validity stated). C5 BLOCKED: no plane issuer, three readings of `Sym` |
| D-VAS-D1..D4 | Operand boundary over `reads`, execution, write-back, ON from a real change | ⊘ 2026-12-08: `lance-graph-mailbox-lanes` retired (EXO-469); evidence below that lived in it or in `virtual-address-lab/tests/mailbox_method.rs` was removed with it, not replaced; its source stays readable at `719c575` (main) and `7588b38` (positional) as reference evidence, not as an executable obligation. D1 In PR (R1). In PR (R4): D2 (`r2il::binding::{prepare_gated, run_gated}`: a guarded binding's folds run under a gate plane), D3 (`mailbox_lanes::act::{act, apply}`: write-back through `MailboxSoA::write_row`, `meta` and `temporal`), D4 (`cascade`, bounded, settles when a round changes nothing) |
| D-VAS-E | The full chain on one owner against a scalar interpreter | ⊘ 2026-12-08: `lance-graph-mailbox-lanes` retired (EXO-469); evidence below that lived in it or in `virtual-address-lab/tests/mailbox_method.rs` was removed with it, not replaced; its source stays readable at `719c575` (main) and `7588b38` (positional) as reference evidence, not as an executable obligation. D-VAS-E0 (first integration, real `MailboxSoA<64>`, 7 tests) In PR (R1). D-VAS-E1 In PR (R4): the chain on a real `MailboxSoA<64>` equals a scalar interpreter over three ledgers, 4 tests, 7 disables; it starts from a source-local row, a `NodeGuid` start is BLOCKED on B1 |
| D-VAS-F | Cost: normalise once, one check per population, measured in ns | ⊘ 2026-12-08: `lance-graph-mailbox-lanes` retired (EXO-469); evidence below that lived in it or in `virtual-address-lab/tests/mailbox_method.rs` was removed with it, not replaced; its source stays readable at `719c575` (main) and `7588b38` (positional) as reference evidence, not as an executable obligation. Measured in PR (R4, `examples/cost.rs`, release): a lent lane read is 0 allocations and 0 bytes copied; `act` is about 5.5 us and 89 allocations per call at 40 rows, about 500 times a hand-written interpreter, because it prepares cold each call. Normalise-once NOT implemented |
| D-VAS-R7 | Review of #2064: read-to-write boundary | ⊘ 2026-12-08: `lance-graph-mailbox-lanes` retired (EXO-469); evidence below that lived in it or in `virtual-address-lab/tests/mailbox_method.rs` was removed with it, not replaced; its source stays readable at `719c575` (main) and `7588b38` (positional) as reference evidence, not as an executable obligation. In PR (#2064): `apply` re-evaluates the intent's method under its own exclusive borrow and refuses a write the method no longer asks for (`ApplyRefusal::Stale`); a recognised unlendable column refuses the method (`ActRefusal::UnsupportedColumn`); a moved write-cycle stamp is a column change in `cascade`. `apply` now costs one `act` (about 6.5 us at 40 rows) |
| D-VAS-R8 | Review P1 to P4: the constant `Method` on the real mailbox path | ⊘ 2026-12-08: `lance-graph-mailbox-lanes` retired (EXO-469); evidence below that lived in it or in `virtual-address-lab/tests/mailbox_method.rs` was removed with it, not replaced; its source stays readable at `719c575` (main) and `7588b38` (positional) as reference evidence, not as an executable obligation. In PR: `virtual-address-lab/tests/mailbox_method.rs`, 4 tests, addressing oracle by moved tile, 8 orientations x 160 cells; carriers: selection ordinal and `MapTable` id INTEGRATION VERIFIED, strided `FacetCascade` LAB VERIFIED as a read and not connected to behaviour, `NodeGuid` optional and BLOCKED. P4 (reuse, warm cost) NOT STARTED |
| D-VAS-R9 | Coordinate x content independence; read-only projection | ⊘ 2026-12-08: `lance-graph-mailbox-lanes` retired (EXO-469); evidence below that lived in it or in `virtual-address-lab/tests/mailbox_method.rs` was removed with it, not replaced; its source stays readable at `719c575` (main) and `7588b38` (positional) as reference evidence, not as an executable obligation. In PR: `mailbox-lanes/tests/independence.rs` (2 x 2 matrix over `MapTable` version and publication, 7 refusals, no new code); read-only projection by test composition over `Acted::unwritten`, DISTINCT population; `ActRefusal::BagPopulation` (a bag-declared method no longer runs on a membership gate). Bag execution NOT SUPPORTED |
| D-VAS-R14 | `act`'s own allocations | ⊘ 2026-12-08: `lance-graph-mailbox-lanes` retired (EXO-469); evidence below that lived in it or in `virtual-address-lab/tests/mailbox_method.rs` was removed with it, not replaced; its source stays readable at `719c575` (main) and `7588b38` (positional) as reference evidence, not as an executable obligation. In PR: two removed (gate plane borrowed, row bits only for an intent): 45 -> 43 per read-only call, pinned by a counting-allocator test; no measurable time change. 37 of the rest are inside DT64, the guard lowering and R2IL |
| D-VAS-R13 | Stage costs of a read-only `act` | ⊘ 2026-12-08: `lance-graph-mailbox-lanes` retired (EXO-469); evidence below that lived in it or in `virtual-address-lab/tests/mailbox_method.rs` was removed with it, not replaced; its source stays readable at `719c575` (main) and `7588b38` (positional) as reference evidence, not as an executable obligation. In PR, measurement only: no stage dominates (WHEN 1043 ns, prepare 616, operands 549, run 533, admission 188, resolve 185 of 3699 ns); an R2IL plan is bound to one socket's frame, so a warm path across publications needs a contract decision. No production change |
| D-VAS-R12 | Guarded bag COUNT, admitted | ⊘ 2026-12-08: `lance-graph-mailbox-lanes` retired (EXO-469); evidence below that lived in it or in `virtual-address-lab/tests/mailbox_method.rs` was removed with it, not replaced; its source stays readable at `719c575` (main) and `7588b38` (positional) as reference evidence, not as an executable obligation. In PR: `ndarray::simd::count_set_at` (ndarray #424, merged) -> `SelFold::CountSet` -> R2IL `run_bag` / `FoldDialect::count_at` -> `act_over` for a read-only, guarded `Population::Bag` method. Selection `[1, 1, 3]`: whole 4, distinct 2, bag 3; with row 3 failing WHEN 3 / 1 / 2. Other bag folds, bag writes and bag without a selection stay refused. 5 disable runs |
| D-VAS-R11 | Multiplicity without materialization | ⊘ 2026-12-08: `lance-graph-mailbox-lanes` retired (EXO-469); evidence below that lived in it or in `virtual-address-lab/tests/mailbox_method.rs` was removed with it, not replaced; its source stays readable at `719c575` (main) and `7588b38` (positional) as reference evidence, not as an executable obligation. In PR: scope check of an unguarded read-free method tested (disable exit 101); bag COUNT oracle over six selections (4/2/3, 3/1/2, order, empty, repeats) with `act` / `act_over` matching whole / distinct; bag path NOT SUPPORTED, first missing capability `count_set_at` in `ndarray::simd`; first P4 cost table. No production change |
| D-VAS-R10 | Selection is not execution population | ⊘ 2026-12-08: `lance-graph-mailbox-lanes` retired (EXO-469); evidence below that lived in it or in `virtual-address-lab/tests/mailbox_method.rs` was removed with it, not replaced; its source stays readable at `719c575` (main) and `7588b38` (positional) as reference evidence, not as an executable obligation. In PR: `mailbox-lanes/tests/population.rs` (selection `[1, 1, 3]` over 4 guard rows: `act` returns 4, new read-only `act_over` returns 2 over the distinct selected rows, the bag count 3 has no path and is refused); `Acted::over`. R2IL's gate and receipt carry no selection witness |

## D-SC — OGAR × DR × DT64 semantic continuity (2026-11-07)

Execution admitted = meaning valid (OGAR/DT64) ∧ representation compatible (DR/source) ∧ access permitted now (IAM, owned by the OGAR auth session, EXO-206). Linear: EXO-202 (D, BLOCKED), EXO-204, EXO-205.

| D-id | Deliverable | Status |
|---|---|---|
| D-FOUNDRY-PARITY-1 | Foundry parity evidence matrix + 64-store read-only lab (`crates/foundry-parity-lab`): CanCook / CanFulfill / NetworkCapacity / network cost via DT64 `borrow_all` + mask-RISC, oracle + materialized null model, refusals, negative controls; arm C per-store cost via INT8 GEMM | Shipped (#1991, #1995) |
| D-FOUNDRY-G1 | Element-wise cross-lane arithmetic (per-store max / limiting resource / per-store cost) in an admitted operator | Partial: per-store cost shipped (#1995); limiting resource / per-store max queued (P1b, decision needed) |
| D-FOUNDRY-G2..G6 | IAM in the read path; scenario overlay frame; governed action gate; bound relations; method lowering from `MethodRef` | Queued |
| D-SC-E1 | `MapTable::map_at` fenced as `diagnose_at` → `MapDiagnostic`; executable maps only via `map(frame)` | Shipped (#1981) |
| D-SC-E2a | dt64 `CodeTable` (versioned code space, advances the lanes' FrameStore) + quack `bind_typed` / `TypedQuery::admit` (`StaleCodeSpace`, `Unwitnessed`) | In PR |
| D-SC-E2b | per-owner adoption (`CamLabels`, dir-sim, sap): each real mutation path invalidates stale execution | Queued |
| D-SC-D | witness-only Activation + `SealedBasis` + historical typed equivalence; blocked on OGAR-P2 and evidence, not on rulings | Blocked |
| D-SC-H1 | coded and scaled facade queries (`ScaleMismatch`, `DomainMismatch`) | Queued |

## D-LANESOCK — DR × DT64 property-to-lane socket (2026-11-06)

| D-id | Deliverable | State |
| --- | --- | --- |
| D-LANESOCK-0 | normative spec: socket, joint version witness, refusals | Shipped (#1966) |
| D-LANESOCK-1 | `LaneSource` + `BindStore::bind_lanes` + falsifiers in lance-graph-dt64 and the dir-sim lab | Shipped (#1967) |
| D-LANESOCK-2 | `AbiLanes`: resident `AbiBatch` I32/U32 lanes through `LaneSource` (read adapter; no production constructor until a DR reader-scope witness exists) | Shipped (#1969) |
| D-LANESOCK-3 | one field basis (`lane_of` receives DT64's validated `FieldRef`); `AbiLanes` constructor `#[cfg(test)]`-only; downstream consumer contract + reader-scope inventory (spec §8) | Shipped (#1970) |
| D-LANESOCK-4 | reader-scope seam inventory: where a sealed scope and its issuer can live (spec §8); no code | In PR |

## D-CGMM — Lazy Codegraph fact/demand + MeTTa class-method scratch (2026-11-04)

**Implementation detail update (2026-11-04):** [Source→native blueprint](../plans/d-cgmm-implementation-blueprint-v1.md), [EXO gate ledger](../plans/d-cgmm-exo-gates-v1.md) and [fixed independent fixtures](../plans/d-cgmm-executable-fixtures-v1.md) refine the eight future stages. All executable fixtures are **NOT_RUN**, with expected pure COUNT=2 and tenant-A Set=3/Bag=4. The only authorized artifact is docs in draft PR #1958; owners of EXO-121/152/46/140/95/108/73 remain open gates.


**Status:** D-CGMM-0 PROPOSED / DOCS ONLY. [Master](../plans/d-cgmm-codegraph-metta-method-builder-v1.md) · [lazy Codegraph](../plans/d-cgmm-lazy-codegraph-fact-demand-v1.md) · [OGIT/OGAR edge-action addendum](../plans/d-cgmm-action-relation-schema-v1.md) · [PR charter](../plans/d-cgmm-staged-pr-charter-v1.md) · [46 falsifiers](../plans/d-cgmm-falsifier-matrix-v1.md) · [board entry](entries/2026-11-04-d-cgmm-0-metta-class-method-builder.md) · [EXO-155](https://linear.app/exo-red/issue/EXO-155) · [EXO-50](https://linear.app/exo-red/issue/EXO-50) append-only handoff. **No production source harvester, executable MeTTa/Datalog, new ClassId, schema, ISA, driver or automatic authorization.**

| D-id | Proposed PR stage | State / named gate |
| --- | --- | --- |
| D-CGMM-0 | source-grounded architecture, owner crosswalk, 46 independent falsifiers | THIS DOCS PR, review only |
| D-CGMM-1 | Ruff/Charon→Kythe-shaped source identity, binary-lane effect/coverage census | FUTURE LAB, producer + Codegraph owner |
| D-CGMM-2 | Crepe/Soufflé/XLOG compile evidence and *lazy* Codegraph demand plans | FUTURE LAB, EXO-73/79/143 gates |
| D-CGMM-3 | ClassView-based FieldViewDef + disposable MeTTa-shaped constraint scratch | FUTURE LAB, EXO-121/152 |
| D-CGMM-4 | OGIT M:N edge roles, tenant permission and OGAR ActionDef offers | FUTURE LAB, EXO-95/108, OGAR/ontology |
| D-CGMM-5 | eligible same-row FieldViewDef → RelAlg pure polyfill | FUTURE LAB, Quack/R2IL owner |
| D-CGMM-6 | separately admitted immutable DT64 MethodBinding → R2IL native | GATED EXO-121/152, execution permission |
| D-CGMM-7 | prepared method/route memoization with source/version/scope fence | FUTURE LAB, D-DRISA/D-DRIVER-ZC gates |
| D-CGMM-8 | independent Datalog/MORK and provenance/caller coverage, NNUE ranking-only | FUTURE LAB, EXO-79/143/154/73 |

**Architectural laws:** durable source identity ≠ Codegraph interned Pos ≠ DR local ordinal ≠ ClassId/MethodId. Source grades confirmed/possible/unknown retained. Crepe binding and Soufflé magic/stratification are **cold plan evidence**, not new runtimes. Codegraph partially lazy already, while six XLOG Cube relations are built at intake; the new proposal must measure whether demand-scoping actually wins. ClassView FieldMask means presence, not rule truth. MeTTa-shaped scratch is ephemeral; OGIT/OGAR/DT64 owners separately admit typed ontology and method declarations. RelAlg IR has no general M:N join/effect/WHEN executable path. No legacy cognitive-shader-driver/DTO consolidation is in scope.

## D-DRIVER-ZC — one zero-copy access membrane and virtual bus (2026-11-04)

**Status:** D-DRIVER-ZC-0 PROPOSED / DOCS ONLY. [Master](../plans/d-driver-zc-virtual-bus-contract-v1.md) · [staged PR charter](../plans/d-driver-zc-staged-pr-charter-v1.md) · [47 independent falsifiers](../plans/d-driver-zc-falsifier-matrix-v1.md) · [entry](entries/2026-11-04-d-driver-zc-0-virtual-bus-contract.md) · [EXO-154](https://linear.app/exo-red/issue/EXO-154) · [EXO-153](https://linear.app/exo-red/issue/EXO-153) · [EXO-50](https://linear.app/exo-red/issue/EXO-50). **No driver implementation or production access rule shipped.**

**Updated predecessor status:** [D-DRISA #1953](https://github.com/AdaWorldAPI/lance-graph/pull/1953) merged docs; [#1955](https://github.com/AdaWorldAPI/lance-graph/pull/1955) merged local borrowed register lab; [#1956](https://github.com/AdaWorldAPI/lance-graph/pull/1956) merged ALU semantics lab, carry 1.5–4.8× slower than native in eight measured shapes. Earlier D-DRISA entries are historical plans, not the current PR state.

| D-id | Stage | Status / owner |
| --- | --- | --- |
| D-DRIVER-ZC-0 | One witnessed bind/project/stream/execute/release access contract, bus roles, proof matrix | THIS DOCS PR, proposed |
| D-DRIVER-ZC-1 | Local sealed borrowed-lens membrane, compile-fail misuse probes | FUTURE LAB, DT64/source/mask-risc review |
| D-DRIVER-ZC-2 | Typed XX/XY/XZ/YY/ZZ views and in-program composition, no owned bus arrays | FUTURE LAB, Quack/DT64 |
| D-DRIVER-ZC-3 | Bind-once across local tiles; admitted foreign global→local reuse | LOCAL LAB; FOREIGN **BLOCKED EXO-46/89/151/140** |
| D-DRIVER-ZC-4 | D-DRISA-2/4 async compatibility only, no parallel driver | GATED source-owner/security/transport |
| D-DRIVER-ZC-5 | Lance disk-backed source + truthful I/O/copy accounting | **BLOCKED D4/S-INGRESS**, EXO-114 |
| D-DRIVER-ZC-6 | Sealed migrated caller firewall with explicit reachability coverage | FUTURE policy lab, EXO-104/105/109 |
| D-DRIVER-ZC-7 | Thinking Hard Drive semantic, representation and whole-query verdict | FUTURE independent review; no theorem proof claimed |

**Law:** existing [zero-copy lens doctrine](../knowledge/zero-copy-lens-law.md) prohibits implicit source payload materialization; local borrow only with live source/layout/scope witness. Existing ndarray SIMD facade is the model: one admitted access vocabulary, multiple implementations without bypassing semantics. Virtual buses are typed same-address views, not stored arrays. O(1) is limited to a fixed number of already-resolved resident row reads, never arbitrary K-row output, all-pairs joins, storage I/O or RPC. Legacy ~17,000-call premise is operator context, not audited coverage. Do **not** inspect/consolidate migrated ladybug/P64/StreamDTO/BusDTO/PerturbationDTO/cognitive-shader-driver yet.

## D-DRISA — DR remote register + Abakus cognitive shader (2026-11-04)

**Status: D-DRISA-0 PROPOSED / DOCS ONLY.** [Master architecture](../plans/d-drisa-remote-register-shader-v1.md) · [staged PR charter](../plans/d-drisa-staged-pr-charter-v1.md) · [57 falsifiers](../plans/d-drisa-falsifier-matrix-v1.md) · [board entry](entries/2026-11-04-d-drisa-0-remote-register-contract.md) · [EXO-153 owner tracking](https://linear.app/exo-red/issue/EXO-153) · [EXO-50 append-only handoff](https://linear.app/exo-red/issue/EXO-50). **No remote driver, API, copied payload cache, new map or performance measurement is implemented by this plan.**

| D-id | Staged PR / deliverable | Status | Owner / gates |
| --- | --- | --- | --- |
| D-DRISA-0 | documented virtual-register contract, ALU semantic map, async state model, staged PR charter and independent oracles | PROPOSED, THIS DOCS PR | EXO-153 and EXO-50 coordinate only, neither admits runtime |
| D-DRISA-1 | local borrowed-register equivalence, exact frame/scope refusals | FUTURE LAB | DT64 / mask-risc / R2IL, no new ISA |
| D-DRISA-2 | async loopback lifecycle, bounded queue, cancellation and lease invalidation | FUTURE LAB, security review | runtime/transport owner; no live TCP |
| D-DRISA-3 | Abakus k-of-n using shipped half/full adders, independent scalar/Boolean oracle | FUTURE LAB | ndarray/Quack owner; U24x5 examples-only |
| D-DRISA-4 | two-process read-only data-local command vs payload-fetch baseline | FUTURE LAB, transport/security gate | explicit authorization before networking |
| D-DRISA-5 | optional leased source-location receipt, zero copied payload, prefetch | **BLOCKED** | EXO-46 / EXO-89 / EXO-151 (no production lease host) |
| D-DRISA-6 | witnessed DR→Lance _rowid authority and mask ingress | **BLOCKED_D4 / S_INGRESS_COPY** | D4 / S-INGRESS / EXO-114, #1633 |
| D-DRISA-7 | grammar/XLOG/NAL read-only cognitive consumers, limited continuation | GATED | EXO-140 / EXO-73 / EXO-78 / semantic owners |
| D-DRISA-8 | whole-query/async-fault audit and explicit production ruling | NOT AUTHORIZED | operator and named code/security owners |

**Invariants:** DR retains unique coordinate authority; borrowed canonical SoA is default; local borrow ≠ network zero-copy; receipts store locations, never values; remote method and result mask require scope/source/frame lease; no implicit cross-call scratch-slot survival, F###, second executor or automatic THOUGHT→WORLD promotion. #1950 Q≥2 timing included gathered copied lanes, so is not standalone address-only evidence. #1951 4,096-page rule is a fragmentation proxy, not physical page count. [Integration map](INTEGRATION_PLANS.md) has the full crosswalk.

## D-DRAM — DR address memoization + adaptive Abakus masking lens (2026-11-03)

**Status:** PROPOSED / DOCS ONLY; [plan](../plans/d-dram-abacus-address-memoization-v1.md), [board entry](entries/2026-11-03-d-dram-abacus-address-memoization.md), [EXO-50](https://linear.app/exo-red/issue/EXO-50/agent-message-bus-gpt-xgrok-ccsession-id). No code, tests, new runtime, new row-id map or production authorization.

| D-id | Deliverable | Status | Owner / gate |
| --- | --- | --- | --- |
| D-DRAM-0 | design and falsifier map: borrowed SoA locator receipts, dynamically scoped Abakus mask algebra | Proposed, documentation only | review; EXO-50 message is not approval |
| D-DRAM-1 | read-only census of existing DR focus locator lease and exact ndarray 5×24 symbols | Queued, not authorized | EXO-46, ndarray owner |
| D-DRAM-2 | lab memoized address receipts; no values copied, exact version/scope and lifetime refusal | GATED | EXO-46, EXO-89, EXO-151; no second coordinate authority |
| D-DRAM-3 | Quack k-of-n/threshold Abakus comparison with shipped facade words | Proposed lab | Quack/ndarray owners; no automatic new opcode/API |
| D-DRAM-4 | combined ClassView selective borrowing + Lance read probe | GATED for end-to-end DR→Lance | D4 and S-INGRESS from #1788 |
| D-DRAM-5 | engineering-parity and cost verdict, handoff | Queued | independent falsifiers and owner decision |

**D-DRAM-P3 (2026-11-03): this session owns the integrated list** ([plan](../plans/d-dram-p3-integrated-v1.md)). P2 (#1950) already measured, in the lab, L9, L10, C2 and C4 (with ids given under D4), and partly measured L1/L2/L6/A3/A4.

| D-id | Deliverable | Status | Owner / gate |
| --- | --- | --- | --- |
| D-DRAM-P3-1 | `ReadPolicy` weighs range count (clustered 10% misrouted 3.8–4.6×) | Done in lab: `page_rows` rule; clustered 10–50% now 1.2–7.8× faster, scattered unchanged | this session; lab crate |
| D-DRAM-P3-2 | non-vacuous `project` k4/k16 sparse/mixed cases | Queued | this session; research branch |
| D-DRAM-P3-3 | = D-DRAM-1 read-only census | Done: [entry](entries/2026-11-03-d-dram-1-census.md); only `half_add_mask`/`full_add_mask` shipped, `U24x5`/`Abacus` lab-only, no production lease | this session; report to EXO-46 / ndarray owner |
| D-DRAM-P3-4 | EXISTS early exit per tile (0.16× DuckDB at 10M) | Queued | this session drafts; mask-risc owner reviews |
| D-DRAM-P3-5 | = D-DRAM-3 k-of-n Abakus bench, A1/A2/A5–A7 | Measured: kill fired, carry words 1.7–4.0× slower than facade byte counters; A1/A2/A6 partial, A5/A7 open | `entries/2026-11-03-d-dram-p3-5-kofn.md`, `crepe-plan-probe/examples/kofn_carry_words.rs` |
| D-DRAM-P3-6 | ordered u8-in-u32 compare proposal | Queued | this session proposes; ndarray owner |
| D-DRAM-P3-7 | route once per frame, lab measurement | Queued | this session; production GATED EXO-46 |
| D-DRAM-P3-8 | = D-DRAM-4 end-to-end, decision memo | GATED | D4 + S-INGRESS (#1788) |

**D-DRISA lab (2026-11-04): this session executes EXO-153 stages 1 and 3** ([memos](../plans/d-drisa-decision-memos-v1.md); architecture #1953, a GPT-session plan adopted after review).

| D-id | Deliverable | Status | Owner / gate |
| --- | --- | --- | --- |
| D-DRISA-1-LAB | sealed DR frame as a local register file over borrowed SoA | Measured: 13/13 tests, 6 disables red, 0 allocations/query, +0.04–0.6 µs revalidation; [entry](entries/2026-11-04-d-drisa-1-register-proof.md) | this session; lab crate `drisa-register-probe` |
| D-DRISA-3-LAB | k-of-n / Kleene / Bag on the shipped carry words | Measured: semantics exact (19/19, 7 disables red); 1.5–4.8× slower than native words in all 8 shapes; [entry](entries/2026-11-04-d-drisa-3-alu-semantics.md) | this session; ndarray / Quack owners |
| D-DRISA-M1 | layout witness on the canonical SoA | Proposed. VERIFIED-IN-CODE (2026-11-29): the layout correspondence is checked on every bound read by `LaneBinding::check_bound` (`dt64/src/lane.rs:718`: frame against the source's store, route, class rev + basis digest, lane mapping, scope, row order); it is not a cell-encoding decision | SoA / DR owner |
| D-DRISA-M2 | global id → tile index, or co-addressed selections | Proposed | EXO-46 |
| D-DRISA-M3 | result-register lifetime across calls | Proposed | result owner |
| D-DRISA-M4 | source-location receipt | Deferred | EXO-46/89/151 |
| D-DRISA-M5 | DR → Lance row authority | Exercised through the one writer on behalf of the owning mailbox: the map by #1993, bound lane values by `MapLog::advance_lanes` (2026-11-29; admission = the owner's `LaneBinding` field mask) | D4 / S-INGRESS |
| D-DRISA-M6 | carry words as the default ALU | Proposed: refuse on current evidence | ndarray / Quack owners |
| D-DRISA-M7 | async loopback (stage 2) as a lab | Proposed: after review of stage 1 | runtime / security review |

Verified: ndarray #402 half/full adder words and #390 byte sum shipped, `Abacus<BITS>` lab-only; DR `LocalMap` is identity-only; H14c/H14d and #1633 selective Lance reads are lab. Unverified: exact operator-mentioned `ndarray::simd::5x24::*` signature. **Borrow/prefetch default; materialized foreign facet only under D-DRF-1 §5 admission.**

## D-DT64-7 — behaviour addressing and registration: Frozen, Learned, Explore over one classid (2026-10-31)

Plan: `.claude/plans/d-dt64-7-behaviour-addressing-registration-v1.md`. Docs only. Frozen = compile time, at `0xFFFF :: 0xF###`, registered by DT64 as delegate for `lance-graph-ogar` without `ogar-vocab` (concern by range: relalg `F0__`, XLOG `F1__`, ONNX `F2__`, TF family incl. TFLite `F3__`, SQL-specific `F4__`, Gremlin-specific `F5__`; DECIDED O7); Learned = registered in the `BindStore` at `Domain::AppId :: 0xF###`; Explore = not registered. Right side = ClassView / `WideFieldMask` selection. O7–O10 DECIDED (plan §1d): host composition, full-classid basis for behaviour lenses, consumer-supplied `ClassView` with a basis witness.

| D-id | Deliverable | Status | Gate |
|---|---|---|---|
| D-DT64-7-0 | plan and board rows | Shipped (#1898, #1900) | docs review |
| D-DT64-7-1 | `classid_canon_compat(0x0000_F123) == 0x0000` falsifier (F5, legacy ids only), with the twin `0xFFFF_F000 → 0xFFFF` | Queued | none |
| D-DT64-7-2 | `BindStore` withdrawal with constraints C1–C8, behind an activation | Queued | after L2/L3 |
| D-DT64-7-3 | compile-time Frozen polyfill table at `0xFFFF :: 0xF000`, registered by DT64, parity test against `R2ILVocabulary`; `ogar-loco` / `ogar-r2il` optional in `lance-graph-r2il` | In part: positional lens shipped (#1899); OGAR still on the path | — |
| D-DT64-7-4 | DT64 `CapabilityAuthority` for concept `0xFFFF` + host-side composing authority (O8) | Queued | O8 (O2 done: OGAR #365 + contract mirror guard) |
| D-DT64-7-6 | polyglot alias views (C, Rust, Java, SQL) over one Frozen algebra: words bound by position, names as per-language `ClassView` labels; `prepare`/`run` timed in ns | Queued | D-DT64-7-3, O7 |
| D-DT64-7-7 | semantic union census of operator sets (ONNX, TF, TFLite, GGML, Burn IR, R2IL, XLOG) after aliasing; decides the `0xF0__` layout and the tensor ranges | Queued | counts recounted from source |
| D-DT64-7-L4 | production alias views (R2IL, SQL, Quack) from `POLYFILL` | In progress | — |
| D-DT64-7-L1 | full-classid basis for behaviour lenses (contract `ClassView` accessor) | Queued | after L4 |
| D-DT64-7-L5 | consumer `ClassView` + immutable basis witness at registration | Queued | after L1 |
| D-DT64-7-L5a | exact `predicate_iri` basis witness in `register` / `check_basis` (Decision J, plan §1f); flips N1/N4 FINDING tests | In PR | branch `ccr-8062bcc7-l7lkz9-l5a`, stacked on L5b (#1976) |
| D-DT64-7-L5b | revision-keyed historical basis accessor on `ClassView` (default `None`, O9 pattern); flips the replay FINDING | In PR | branch `ccr-8062bcc7-l7lkz9-l5b`, stacked on #1975; land with or before L5a |
| D-DT64-7-L5c | `MethodRef` + `plan_id` carry class `SchemaRev` and basis digest | Queued | after L5a |
| D-DT64-7-L5d | test-only `LaneBinding` → R2IL `FieldLanes`, with coordinate, scope, mapping and permit refusals | Queued | after L5a; EXO-46 for any production use |
| D-DT64-7-L2 | host composition of DT64 and OGAR authorities + views, with activation checks (L3) | Queued | after L5 |
| D-DT64-7-5 | the versioned global → local table, a BindStore plan item (plan §1e; Litho is a mental model, folded into the bind store plan as D-DT64-6 Amendment A) | Core shipped (#1905): `dr::MapTable`; stored selections (D7') wait on O4 | O4 for the selection half |

## D-MIST-NATIVE — Mistaber's Kripke holdings over the DR64 relation register (2026-10-30)

**Status:** LAB PROBE; test-only, standalone crate, no production API. [Plan](../plans/d-mistaber-native-v1.md); [board entry](entries/2026-10-30-d-mist-native-0-kripke-fixpoint-over-dr64.md).

| D-id | Deliverable | Status | Gate |
|---|---|---|---|
| D-MIST-NATIVE-0 | Kripke `holds` + rule/origin lineage as a least fixpoint over `relcomp::compose`; 11 Clingo goldens exact; holdings lens with Set/Bag projection; 6 disable runs | Shipped (#1873) | lab only |
| D-MIST-NATIVE-1a | HHTL16 Register128 rows replace the name interner: world/proposition/rule nodes as 512-byte rows (16 Morton8x8 columns, identity + up to 15 addresses), classid per population on `RegisterLanes`, accessibility derived from world rows, every compose through `bind_dr64` + `relcomp::Chain`; no String in solved state (compile-time guard); 18 tests + 2 compile_fail doctests; 7 disable runs | Shipped (#1875) | lab only |
| D-MIST-NATIVE-1b | makor citations addressed the KJV way: 141 real rule→seif citations laid over a Yoreh De'ah outline with `deepnsm-v2` `hydrate` (NiblePath, no classid/promote/NodeRow); siman past level capacity refused into `unaddressed`; u16 ordinal overflow refused; 8 tests; 3 disable runs | Shipped (#1880) | probe consumes the `deepnsm-v2` intake arm |
| D-MIST-NATIVE-1 | `lance-graph-mistaber`: onnx-shaped ALIAS/INLINE/REFUSE facade (plan §3) | Queued | production home for `compose` (plan Q1) |
| D-MIST-NATIVE-2 | lineage origins into `SupportLedger` (`EvidenceSourceId`, `TextAttested`) | Queued | after D-MIST-NATIVE-1 |
| D-MIST-NATIVE-3 | axes past 64 (worlds, propositions, rules) | Queued | refused today |
| D-MIST-NATIVE-4 | intake from compiled HLL | Queued | upstream provenance defects (`mistaber-rs#3`, `#4`) |

## D-DYNBAG — DR{dynamic bag}: selection vector made explicit, holographic bags as polyfill, PostgreSQL endgame (2026-10-31)

Plan: `.claude/plans/d-dynbag-holographic-bags-v1.md`. Plan only.

| D-id | Deliverable | Status | Gate |
|---|---|---|---|
| D-DYNBAG-0 | PR #1884 layering fix: XLOG intake as lanes, support + bag count via Quack → mask-risc, fold oracles, cost columns | Shipped (#1906): gates 1–7 (plan §17.7); cost columns not done | operator go-ahead (given 2026-11-01) |
| D-DYNBAG-1 | ℕ-compose probe: `matmul_i8_to_i32` over two DR64² tiles for `p(X, Z)`; B projection = `relcomp::compose` | In PR: exact vs both oracles (300 cases), projection = compose; MEASURED ~21 µs/tile on the AVX-512 VNNI tier (no AMX) vs 50 ns–2.4 µs for B (plan §7.6) | D-DYNBAG-0 |
| D-DYNBAG-2 | semiring parameter K (B, ℕ) in relalg `Rel` + Quack surface; typed refusal per (op, K) | Queued | D-DYNBAG-1 |
| D-DYNBAG-3 | missing ℕ words backend-first (i64 masked select, min, truncated minus, compare-to-mask, masked sum; maybe bit-packed product) | Queued | D-DYNBAG-2 |
| D-DYNBAG-4 | DR{dynamic}: width from survivor count, multi-tile map, cross-tile fold/compose | Shipped (partial, #1923 merged `2e19a5adc`): `Axis::for_survivors` (width rule), `MapTable::locate` (global → (tile, local)), versioned append-only index (`map(frame)` replays the frame's layout, `diagnose_at(RouteVersion)` (non-executable `MapDiagnostic`, was `map_at`, #1981), shared `VersionClock`), xlog `Cube::new_tiled` + `closure_wide` (cross-tile closure). Plans `d-codegraph-0-wide-closure-v1.md`, `d-dynbag-4-dr-versioned-mapping-v1.md`. Open: cross-tile ℕ-compose (§7.4) | DT64 `dr` owner |
| D-DYNBAG-5 | `sql-quack-probe` modelled on `lance-graph-cypher-quack` | Queued | parser decision |
| D-DYNBAG-6 | scoreboard vs DuckDB / PostgreSQL, ns units, losses reported | Queued | D-DYNBAG-5 |
| D-DYNBAG-7 | second Datalog frontend (Scallop) through the same path | Queued | D-DYNBAG-2 |

## D-SOC-FENCE — one place per concern, checked in CI (2026-10-31)

Plan: `.claude/plans/d-soc-fence-v1.md`. Plan only; nothing runs yet.

| D-id | Deliverable | Status | Gate |
|---|---|---|---|
| D-SOC-FENCE-0 | census of §1 candidates, read and classified; mapping file + baseline drafts | Queued | §5 decisions |
| D-SOC-FENCE-1 | `syn`-based symbol fence + dependency fence, fixture falsifiers, report-only workflow | Queued | D-SOC-FENCE-0 |
| D-SOC-FENCE-2 | mapping file + baseline committed; CI blocks new violations and stale entries | Queued | D-SOC-FENCE-1 |
| D-SOC-FENCE-3 | per-crate burn-down through each concern's `reach_via` | Queued | D-SOC-FENCE-2, owning sessions |
| D-SOC-FENCE-4 | `/v3-audit` item 1 and the lgj G11 allowlist read from the mapping file | Queued | D-SOC-FENCE-2 |

## D-XLOG-NATIVE — XLOG plan vocabulary over the ndarray::simd polyfill, the algebra under lance-graph-onnx (2026-10-30)

**Status:** PROPOSED / DOCS ONLY. [Plan](../plans/d-xlog-native-v1.md); [board entry](entries/2026-10-30-d-xlog-native-crosswalk.md). No crate yet.

| D-id | Deliverable | Status | Gate |
|---|---|---|---|
| D-XLOG-NATIVE-0 | crosswalk of XLOG plan nodes onto `ndarray::simd` (ALIAS / INLINE / NATIVE / REFUSE), shared symbols with lance-graph-onnx, name-checked | Shipped (#1866) | docs |
| D-XLOG-NATIVE-1 | test the selection rows (eq/ne_u32_to_mask, i32 comparisons, mask_and/or/andnot) against the probe's two oracles, signatures checked | Queued | N2 |
| D-XLOG-NATIVE-2 | test masked_group_count_u32 keyed by one table's column against the RIR walk, with the out-of-universe refusal | Queued | N2, N3 |
| D-XLOG-NATIVE-3 | ask the ndarray / mask-risc owners for a native home for the many-to-many join (fixture: Gate B) | Queued | owner decision |
| D-XLOG-NATIVE-4 | create `crates/lance-graph-xlog` (shape per Amendment C/D: Quack + mask-risc + DT64, no `xlog-*` or arrow dep, no plan type) | Shipped (#1907) | N1, N4, N5 met; N2 scalar oracle in-crate + both oracles in the probe; N3 typed refusals |
| D-XLOG-NATIVE-6 | probe executes on `ndarray::simd` (`src/native.rs`): support via `eq_u32_to_mask` / `mask_scatter_or_u32` / `mask_and`, bag count via `masked_group_count_u32` ×2 + `checked_binary_i64`; DR `LocalMap` up to 256; register path kept as differential (plan Amendment B) | Shipped (#1884) | lab probe; layering fix is D-DYNBAG-0 |
| D-XLOG-NATIVE-5 | bag count bound through the production bind store (`lance-graph-dt64` + `dt64::dr`), polyfill words by position; Epi5 reading of XLOG results pinned (plan Amendment A) | Shipped (#1884) | lab execution only |
| D-XLOG-NATIVE-7 | resident hypercube context (`lance_graph_xlog::cube`): one intake for every relation, `Copy` view handles, terminals only run programs; XLOG plans executed on it in the XLOG fork (`xlog-cube`) | Shipped (#1911, merged 2026-11-01 as `3ee4e4f`; xlog#2): parity + 300-case differential. Rule coverage: see D-XLOG-COV-0 (the earlier "12/230 admitted" is superseded; 140/230 is a first-refusal count over empty bases, not correctness) | recursion, derived inputs |
| D-XLOG-COV-0 | coverage reconciliation, lab only (`crates/xlog-coverage-probe`): per-rule evidence ladder over the 230 integration rules, independent naive Datalog oracle, 7 disable controls, two cube safety repros (stale `refresh_closure` base; release `commit` frame) | Shipped (#2085); superseded by D-XLOG-COV-1. Was: xlog `c9bd9dc` — refused 90, refused-on-data 49, unverified 20, disagree 0, agree 71 (native-tested 32), production-admitted 0; entry `2026-11-15-d-xlog-cov-0-coverage-reconciliation.md` | no production change; W5, W7 undecided |
| D-XLOG-COV-1 | coverage parity: every compiled rule gets a verdict. Oracle availability per dependency (not per program); generated query heads judged; derived-predicate facts in both oracle and cube; bound-hitting seeds skipped, small dense seed. Two cube defects found and fixed in the XLOG fork (xlog#8): a reader of a refused relation ran over an empty stand-in; rows put for a derived predicate were dropped | Shipped (`472752cf1`, after xlog#8 merged as `beac406`): xlog `656def9` — agree 87 (native-tested 43), refused 94, refused-on-data 49, disagree 0, unverified 0, production-admitted 0; entry `2026-11-15-d-xlog-cov-1-coverage-parity.md`. | the three refusal clusters (n-ary, column construction, predicates/joins); W5, W7 undecided |
| D-XLOG-C9-0 | Codec9 lanes (−255..=255, −0 = never touched) for per-key degree deltas, lab arm in `triangle_pairing_baselines` | In PR: exact in every batch with a caller-side overflow escape; Codec9's own clamp is silently wrong once a batch delta passes ±255 (97 and 72 batches wrong at 4,096 / 65,536; pairing regret up to 378×); entry `2026-11-15-d-xlog-c9-0-codec9-degree-deltas.md` | no production change; W4 producer not built |
| D-XLOG-NATIVE-8 | XLOG behaviour lens `0xFFFF :: 0xF100` (`lance_graph_xlog::lens`): `functor`/`arg`/`=..` by position with helper-relation aliases; `declare` binds column counts as `arity` (side effect documented) | Shipped (#1913) | consumer half in xlog#2 |
| D-STAUNEN-5 | resident recursive plasticity: novelty-gated activation of one declared candidate edge (Atlas `update_mask` shared contract), in-cube mask delta, H1 vs H2, consolidate/revert, policy selection (plan P0–P7) | P0, P1 shipped (#1914); P1 accepted: C0 three-way parity merged (xlog#6); P0 ordering-leak gate open | P2–P7 gated; read against #1915 |

## D-LITHO — the photolithography contract (2026-10-30)

**Status:** PROPOSED / DOCS ONLY. [Plan](../plans/d-litho-photolithography-contract-v1.md); [board entry](entries/2026-10-30-d-litho-photolithography-contract.md). No ABI, kernel, mask-risc op or runtime.

| D-id | Deliverable | Status | Gate |
|---|---|---|---|
| D-LITHO-0 | contract: vocabulary, Abacus address grammar, design rules, ownership, consumers (docs); §4 = DR facts the DTO layer must know (cited) | Folded into D-DT64-6 Amendment A (#1862) | docs review |
| D-LITHO-1 | first consumer operation as a DTO binding, with a failing fixture | Folded into D-DT64-6 Amendment A (#1862) | G1 for a non-ONNX consumer: NodeGuid stand-in, R/S as ClassView × WideFieldMask, count method by reference with `Population::Bag`, expected {2:4, 3:1, 7:1}; refused today with `BagNeedsMultiplicity` |
| D-LITHO-2 | law-not-rotation, Morton-tile, dose-identity and alignment-refusal falsifiers | Folded into D-DT64-6 Amendment A (#1862) | G2 not run |

## D-XLOG-DR64 — XLOG frontend lowered onto the DR64 relation register, CPU only (2026-10-30)

**Status:** LAB PROBE; test-only, standalone crate, no production API. [Board entry](entries/2026-10-30-d-xlog-dr64-0-xlog-rir-over-dr64-relcomp.md); README in `crates/xlog-relcomp-probe`.

| D-id | Deliverable | Status | Gate |
|---|---|---|---|
| D-XLOG-DR64-0 | XLOG RIR (Join / ChainJoin / swapped order) → `bind_dr64` + `Chain` + `compose`; forward∧backward over one 64-slot axis; 2 oracles, 11 refusals, 9 disable runs, cost probe | Shipped (#1857) | lab only |
| D-XLOG-DR64-1 | arrow 60 vs 58: align or a facts-free `xlog-core` before any in-tree use | Queued | XLOG upstream / owner decision |
| D-XLOG-DR64-2 | query-bound recursion via native semi-naive deltas; compare with XLOG magic sets | Queued | after D-XLOG-DR64-1 |
| D-XLOG-DR64-3 | D-LITHO-1: Gate B as explicit register steps; failing bag-multiplicity fixture (2 oracles); count width and per-Y product named as open; same operation as a DTO binding (NodeGuid / ClassView / WideFieldMask / method ref) | Shipped (#1864) | lab only |

## D-DRDT — DR = HHTL16 Cartesian direct routing, DT = ClassId binding store (2026-10-28)

**Status:** PROPOSED / DOCS ONLY (amendment); D-DRCA-1 is a lab proof. [Plan](../plans/d-drdt-dr-dt-ownership-amendment-v1.md); [board entry](entries/2026-10-28-d-drdt-dr-dt-ownership-amendment.md). No ABI, runtime or schema store.

| D-id | Deliverable | Status | Gate |
|---|---|---|---|
| D-DRDT-0 | amendment: DR/DT ownership, reuse/gap analysis, DT and DR #4 handoff (docs) | In PR | docs review |
| D-DRCA-1 | HHTL16 Cartesian projection proof in `dr-math-binding-probe` (12 tests, 6 disable runs, stage costs) | Shipped (#1834) | review; lab only |
| D-DRCA-2 | DR256::WHERE × DR#3 and the stay / rebind / masked-read choice | Shipped (#1836) | lab only |
| D-DRDT-SPLIT-1 | DR = addressing / `WideFieldMask`, DT = classes / `ClassView`; mapping versioned, content source-owned (plan `dr-widefieldmask-dt-classview-v1.md`) | Shipped docs (#2015), follow-up in PR (#2016) | docs review |
| D-DRDT-CLASS-W12 | Consumer class activated through OGAR `HotPlug` reaches a DT64 binding; a non-activated classid is refused; no global register edit (plan `dr-dt64-class-governance-v3.md` §2d, W12) | Shipped (#2029, `bea1e88`) | `crates/dt64-hotplug-probe` (5 tests; refusal disable-verified red-then-green); finding `ISS-ACTIVATION-IGNORES-APP-HALF` resolved as intended layering (plan v3 §2e) |
| D-DR-SELECT-K-0 | One DR selection bound once for a storage-selected K; index, positions, mask and `ALL(K)` as views; no repeated storage predicate (plans `dr-widefieldmask-dt-classview-v1.md` §1a.1, `dr-dt64-class-governance-v3.md` §2c.1) | Proposed, docs only, in PR | none run; entry `2026-11-12-dr-select-k-0.md` |
| D-DR-SELECT-K-1 | Lab: for one versioned DR selection, which existing view (IndexVector, SelectionVector, FocusMask, implicit `ALL(K)`) is cheaper per operation and reuse count; N = 10⁶, K = 256 and 65,536, R = 1 and 100, one 75% negative control, independent oracle (plan `dr-select-k-v1.md` §4) | Shipped #2035; correction in PR (byte accounting, declared tie rule) | 17 tests, 13 of 13 disable runs red, 246 report cells; results and the correction note in `.claude/probes/2026-11-12-dr-select-k-1/REPORT.md` |
 | D-WX-DR256-TERNLOG | Lab: is `WHERE region AND valid AND lo < t < hi` with count, sum, min, max over one ERA5 timestep expressible as DR256 slabs, one AND3 ternlog and a masked integer terminal, with no cube and no GEMM; conditions pre-registered before the run | In PR (lab `crates/dr256-ternlog-lab`) | 13 new tests, 4 of 4 disable runs red; axis masks REFUTED as a relation (16,777,216 vs 65,536); resident three-plane count 5 us against 416 us scalar per timestep; u8 lanes have no ordered compare; entry `2026-11-13-weather-dr256-ternlog.md` |
 | D-WX-BIT-PLANES | Lab: can a one-byte weather code be selected on as resident bit-planes instead of a widened `i32` lane: band subset as one ternlog immediate, full range as a fused ternlog chain, sum as eight popcounts; conditions pre-registered | In PR (lab `crates/dr256-ternlog-lab`) | 6 new tests, 4 of 4 disable runs red; range count 48 us against 53 us gated `i32` on 0.28x the memory; band count 5.4 us; sum 5x slower than masked `i32` sum; entry `2026-11-13-weather-bit-planes.md` |
 | D-WX-CALIBRATED-PLANE-ADMISSION-1 | Lab: does a resident bit-plane stay valid as a representation while a temperature predicate over it is refused when the calibration changes; falsifiers A to E on the existing `DerivedPlane`, cost at 16 slabs in `dr256-ternlog-lab`; conditions pre-registered | In PR (labs `crates/quack-boundary-lab`, `crates/dr256-ternlog-lab`) | 10 new tests, 7 of 7 disable runs red; stale description REFUSED via the method guard witness, planes unchanged; a caller that keeps the old floor is NOT refused (pinned); re-encoding has no owner contract; checks 3.4 to 3.7 us on a 40 to 47 us timestep fold; entry `2026-11-13-wx-calibrated-plane-admission.md` |
 | D-ARGMINMAX-1 | argmin / argmax as a fold that returns a coordinate: `Terminal::MaskedArgMinI32` / `MaskedArgMaxI32` and `Value::OptRowI32` in mask-risc over `ndarray::simd::masked_argmin_i32` / `masked_argmax_i32`; `Agg::ArgMin` / `ArgMax` in `dr256-ternlog-lab` answering `(CoordSpace, row, value)` | Shipped (#2079; kernel ndarray #425) | 9 + 7 new tests here, 17 in ndarray; 11 of 11 disable runs red; 3 to 5 times faster than the value-only fold on dense and half masks, about 2 times slower on a lane that keeps improving in row order; `i32` only; the `LocalMap` inverse step not tested; entry `2026-11-14-argminmax-cube-coordinate.md` |
 | D-JC-EXTREMA-1 | `jc::stats::range_from_extrema` and `extreme_deviation_from_power_sums`: range and largest standardized deviation of one population from `PowerSums` and the `(row, value)` extrema, descriptive only | Shipped (#2080) | 11 tests against a scalar oracle; 7 disable runs red, 1 guard redundant; no p-value, no outlier verdict; the row is returned in the caller's frame; entry `2026-11-14-jc-extreme-deviation.md` |
| D-CUBE-COUNTS-1 | `Cube::column_counts` (rows per position of one relation side, scan or bind) and `Cube::join_size` (the dot product of two aligned count vectors, a join's derivation count without building a tuple), `Cube::self_join_size` (`Σ c²`) and `Cube::heaviest` (coordinate with the most rows, ties to the lower) | In PR (#2082) | 9 tests against enumeration, all 36 joins of the fixture; 6 disable runs red; no timing claimed; entry `2026-11-14-cube-column-counts.md` |
| D-DR-SELECT-K-1b | Top 64 / 256 from an existing sealed order at N = 65,536 into a native DR64 / DR256 focus, against the N-wide mask path (plan `dr-select-k-v1.md` §10) | Proposed, not authorized | none run |
| D-SELVEC-COMPAT-0 | Matrix R1's pre-registered falsifier (mask sum against index-list sum at 1/64, 1/256, 1/1024) and the DuckDB `SelectionVector` compatibility requirement (plan `dr-select-k-v1` §13) | In PR (falsifier run; decision D-DR-SELECT-K-SV recorded) | mask loses in 12 of 12 cells, two runs; R1 moved to ADAPT in matrix §8b; R4, R7 need parity checks; no adapter built |
| D-DR-SELECT-K-SV-1 | First admission of a borrowed, frame-local selection operand: independent `COUNT` and `SUM` over locally witnessed positions through Quack / mask-RISC with the computation in `ndarray::simd`; oracle and backend parity (plan `dr-select-k-v1` §13) | Shipped #2039 (ndarray #423) | `execute_sel` + `lower_sel`; 6 oracle / refusal tests, 1 zero-allocation test, 1 Quack parity test; 7 of 7 disable runs red |
| D-DR-SELECT-K-SV-2 | A source-issued position list bound to its lanes by the existing frame, issuer, revision, row-order and scope checks, then folded once by `execute_sel`; foreign frame of equal length refused (plan `dr-select-k-v1` §15) | Merged #2040 (code; NOT production-admitted). BLOCKED / open: no IAM-issued reader `Scope`; no admitted general order witness; historical snapshots refused; NodeGuid → global id → DR coordinate → Lance row mapping unproven; no production `SelectionSource` | `SelectionSource` + `LaneBinding::selected` + `fold_bound_selection`; 10 refusal / oracle tests, 1 zero-allocation test; 8 of 8 disable runs red; cost in `.claude/probes/2026-11-12-dr-select-k-sv-2/` |
| D-DR-SELECT-K-SV-3 | The three DuckDB C-API SelectionVector functions (create, destroy, get_data_ptr) as declared at DuckDB v1.5.6, compared with the real library in separate processes; R4 / R7 reconnaissance (plan `dr-select-k-v1` §16) | Merged #2042 (lab crate; NOT a production adapter). R4, R7 UNDER REVIEW; handles not interchangeable with DuckDB's; x86-64 Linux only | `crates/duckdb-selvec-compat`; 9 of 9 output lines identical to DuckDB v1.5.6, valgrind clean; 6 of 6 disable runs red; probes in `.claude/probes/2026-11-12-dr-select-k-sv-3/` |
| D-QUACK-BOUNDARY-LAB | One unchanged Quack-lowered program, unbound against admitted through a DT64 `LaneBinding`; group-lowering audit; materialisation ledger (plan `quack-boundary-lab-v1.md`) | Shipped #2045 (lab) | `crates/quack-boundary-lab`: 18 tests and seven disable runs in all at merge (11 and 4 in this row, 7 and 3 in the next); eleven unsatisfied contracts listed, none closed |
| D-QUACK-FIELD-OPERAND-PROBE | A bound DT64 field's operand index is its rank among the bound fields; sparse binding, other lane ids, changed basis or mapping, unbound fields; two-store control (plan `quack-boundary-lab-v1.md` §7) | Shipped #2045 (lab) | `tests/field_operand.rs`: 7 tests, 3 of 3 disable runs red; `Draft`-bound queries BLOCKED (they read a liveness plane) |
| D-QUACK-DERIVED-PLANE-PROBE | What a value derived from an admitted lane inherits from its `LaneBinding`: P1 twins rules over bound lanes with a raw-vector control, P2 bit-planes, P3 fk and guard lanes, P4 cost (plan `d-quack-derived-plane-probe.md`) | In PR (lab); P1 to P4 run | 13 new tests, 9 of 9 disable runs red, 0 warm allocations; plane frame and row order inherited through the existing socket, plane identity and producer of contents are not; fk plane record cannot name the foreign side; entries `2026-11-13-quack-derived-plane-p1.md`, `-p2-p4.md`; P1: source, frame, row order and field mapping inherited; producer of a lane's contents NOT established (a rewrite under an unmoved frame is admitted); entry `2026-11-13-quack-derived-plane-p1.md` |
| D-VIRTUAL-ADDRESS-ALGEBRA-1 | Lab: a geometric address recipe normalised before the existing selection path (`SelectionSource` → `LaneBinding::selected` → `fold_bound_selection` → `execute_sel`) is called; row objects that read on demand; 256^3 coupled relation (plan `d-virtual-address-algebra-1.md`) | In PR (lab), #2060; sections 11 to 17 of the plan | 42 tests; owner-backed scalar read, address function over both coordinates, `Method` as a constant, ON / WHEN (lane comparisons) / demanded operands on a routed lens LAB VERIFIED; mailbox admission, `NodeGuid` to row, data class to lens, mask-plane guards BLOCKED; follow-up stages D-VAS-* |
| D-SCHEMA-WARDROBE-P0 | Ownership audit before foreign-schema ingestion: which edges of `MailboxSoA → cast → BatchWriter → one background writer → Lance → paired step` are wired, where `on_behalf` is unproven, where payload bytes are copied (plan `schema-wardrobe-ownership-audit-v1`) | In PR (Draft). Audit + tests only. Open: no production loop joins the chain for a `MailboxSoA`; public `BatchWriter::cast` takes any mailbox id; wired seal path carries owned bytes, not descriptors; resident codegraph owner BLOCKED; no production write into a mailbox row; a step needs no seal; the durable image is keyed by row, not owner | `crates/lance-graph-supervisor/tests/ownership_preservation.rs` 11 tests; `cognitive-shader-driver` `ownership_laws` 7 doctests; 4 of 4 disable runs red |
| D-DR-SELECT-K-2 | Bind the selected population once in a lab; smallest deterministic handoff rule the measurements support (plan `dr-select-k-v1.md` §5) | Blocked on the four gates of §5 | none |
| D-DRDT-SPLIT-S2 | lab planes as the reusable selection, no behaviour change | Queued | 15 lab tests green; angles bench within noise |
| D-DRDT-SPLIT-S3 | order index sealed per source revision; full ordered-sequence fixture after persist and reopen (EXO-114) | Queued | full row sequence equals oracle; foreign revision refuses |
| D-DRDT-SPLIT-S4 | `requested ∩ visible` at bind time; row half as a plane (EXO-243) | Queued | two roles, 12 fields, 10³ rows |
| D-DRDT-SPLIT-S4B2 | Sealed reader scope: a scope only an issuer mints, binding only its own visible fields (plan `dr-widefieldmask-dt-classview-v1.md` §5 S4b-2) | Shipped (#2030, `0ba29f7`) | test-local sketch, 4 tests, 3 guards disable-verified; dt64 raw path open until W11 (`ISS-DT64-SCOPE-ID-IS-NOT-A-GRANT`) |
| D-DRDT-SPLIT-S5 | bind-time admission for the four direct paths | Queued (needs council) | red on a planted call site |
| D-DRDT-SPLIT-S6 | behaviour as classes across a restart | Queued (needs council) | replay falsifier red first |
| D-DRDT-SPLIT-S7 | kept selections and class bindings keyed onto the `MapTable` log (D-DR-VMAP) | In PR: `MapTable::{keep, kept, kept_under}` (opaque, append-only, version-keyed; DR names no DT type) + `LaneBinding::keep_in`; cube × `ClassView` × `WideFieldMask` kept and replayed (`xlog/tests/kept_mapping.rs`, 5), values follow the source at unchanged positions (`dt64/tests/kept_mapping.rs`); 2 disables red. Built before D-NFR-1 at the operator's request | mapping replay; mismatch refuses |
| D-DRDT-SPLIT-S8 | close the reorder gap on the hot check (L5d) | Queued | pinned test red to green |
| D-DRCA-3 | DR #4 falsifier: two methods, same read/write sets, different effect order, stay distinct; dropped guard refuses | In PR (lab: `dr4.rs`, 12 tests, 7 disable runs; [entry](entries/2026-10-30-d-drca-3-dr4-method-routing.md)) | lab uses a test-minted method key; the real key and the DT resolver stay with D-CMH (MethodKey mint, D-CMH-1) |

## D-DT64-6 — DR64 routing, DT64 bind store, per-cell WHEN×ON×DO, OGIT reference predicates (2026-10-28)

**Status:** PROPOSED / DOCS ONLY. [Plan](../plans/d-dt64-6-routing-bindstore-behavior-v1.md); [board entry](entries/2026-10-28-d-dt64-6-routing-bindstore-behavior.md). No code, ABI, test or runtime.

| D-id | Deliverable | Status | Gate |
|---|---|---|---|
| D-DT64-6-0 | plan + board (docs) | In PR | docs review |
| D-DT64-6-1a | classify every OGIT verb file in both readers (today `ttl_parse` accepts the 12 `rdfs:Class` verbs, OGAR `parse_verb` the 511 `owl:ObjectProperty` verbs) | Queued | owner approval |
| D-DT64-6-1 | OGIT reader reconciliation: `ttl_parse` vs OGAR `OgitTables`, same checkout, one run, identical partition | Queued | D-DT64-6-1a green; owner approval; read-only |
| D-DT64-6-2 | classid-free (src, verb, dst) table from entity `ogit:allowed` blocks plus the 12 `ogit:from-to` verbs; default source OGAR `OgitTables::Allowed`, no second parser | Queued | D-DT64-6-1 green |
| D-DT64-6-3 | register OGIT verbs as DT64 predicates in 64-wide blocks | Queued | D-DT64-6-2 green |
| D-DT64-6-4 | consumer read-only access via HotPlug activation | Queued | D-DT64-6-3 green |
| D-DT64-6-5 | OGIT becomes cross-check oracle once a domain has attested predicates | Queued | one attested domain |
| D-DT64-6-BS | `crates/lance-graph-dt64`: the bind store (workspace member, contract-only dep). Closes D-DRDT §4 gaps 1–4 (MethodId + SigRev, K3 guard as `SetExpr` + `Logic`, ordered effects, one `resolve`); D5 immutable classid, derived classid + versioned route log; D-DRDT §5 falsifier | **Shipped** #1869, #1871; `dr` module + thin-provisioned extent in PR | 27 tests green (21 binding, 6 `dr`), clippy/fmt clean; disable runs (Amendment A.5 addenda 9–12) |

## D-DT64 — DTO Tensor 64: versioned semantic predicate adapter and DR projections (2026-10-26)

**Status:** PLAN / DOCS ONLY, six documentation PRs **MERGED** ([#1794](https://github.com/AdaWorldAPI/lance-graph/pull/1794)–[#1799](https://github.com/AdaWorldAPI/lance-graph/pull/1799)), no production source ingestion, no new 64-slot ABI, no runtime adapter or DT64-Q0 executable proof run. [Charter](../plans/d-dt64-holographic-predicate-capstone-v1.md); [board entry](entries/2026-10-26-dt64-holographic-interface.md). [EXO-50](https://linear.app/exo-red/issue/EXO-50) is the append-only handoff, not a production approval.

| Stage | Mainline documentation receipt | Gate |
|---|---|---|
| DT64-0 | [#1799 (MERGED, docs)](https://github.com/AdaWorldAPI/lance-graph/pull/1799) | protect ClassView presence vs predicate truth; NFR-OP-2 open |
| DT64-1 | [#1794 (MERGED, docs)](https://github.com/AdaWorldAPI/lance-graph/pull/1794) | 64 typed candidate mappings, sourced/candidate/blocked differentiated |
| DT64-2 | [#1795 (MERGED, docs)](https://github.com/AdaWorldAPI/lance-graph/pull/1795) | IAM/Odoo/SAP/Exchange cross-system identity joins require source attestations; licence source absent |
| DT64-3 | [#1796 (MERGED, docs)](https://github.com/AdaWorldAPI/lance-graph/pull/1796) | forward/inverse/predicate SPO projection parity and K3/Bag falsifiers; no mandated DR³ physical cube |
| DT64-4 | [#1797 (MERGED, docs)](https://github.com/AdaWorldAPI/lance-graph/pull/1797) | dependency support and hypothesis/time receipts; EXO-148 missing durable IDs |
| DT64-5 | [#1798 (MERGED, docs)](https://github.com/AdaWorldAPI/lance-graph/pull/1798) | D-NAM/EXO-152 native method route, ONNX as leaf, computed result ≠ source fact |

**Shared Q0 execution seam (docs only, MERGED #1799):** [DT64 → borrowed Quack](../plans/d-dt64-q0-borrowed-quack-binding-seam-v1.md). One attested semantic binding, source-owner immutable borrow, separate compiled recipe. First fixture: eight IAM/Exchange/SAP predicates, scalar/direct/Quack and optional DR64² comparison, three directed queries, mandatory #1792 1,032-vs-31 stale Keep refusal/recompute. No invented runtime, 64³ allocation, new execution authority or numerical method code. D-NAM/EXO-152 owns SourceParity/CertifiedMath certificates; DT64 only references handles. No tests yet.

**Quack / DR64 coordination and merge-state receipt (2026-10-26):** [D-DT64-Q0](../plans/d-dt64-q0-borrowed-quack-binding-seam-v1.md) is the **single canonical semantic-binding contract**. The former [D-DT64-QB pointer](../plans/d-dt64-quack-borrowed-binding-seam-v1.md) is deliberately NON-AUTHORITATIVE. [#1792 MERGED](https://github.com/AdaWorldAPI/lance-graph/pull/1792) establishes that an owner-borrowed Quack computation needs no redundant per-operation mutation guard; a detached `Keep` must **recompute or refuse** absent a complete dependency/snapshot witness (P2 old **1,032** versus fresh **31**). Existing Quack/RelAlg/R2IL/mask-risc and ndarray own execution. DT64 cold-binds type, schema/catalogue, actual owner/source snapshot, typed focus/local-global coordinates, permission/knownness and source lanes, then references a separately reusable compiled recipe. **The eight first candidates** are DT64 slots 08, 11, 12, 13, 14, 17, 18, 32 (candidate ordinals, NOT ABI); **11/12/17 are unary** and do not acquire invented inverse edges. The first proposed lab compares direct source, independent scalar oracle, Quack and optionally a **512 B DR64²** typed relation; DR64³ physical axis NFR-OP-2 and generalized Binding Store remain OPEN. Source snapshot pinning is NOT `QueryReference::at`. A physical cross-source read requires its owner-issued snapshot and scope; EXO-46 remains the production global-to-local admission decision. 

**Numerical boundary:** [#1800](https://github.com/AdaWorldAPI/lance-graph/pull/1800) (source-specific TFLM Softmax calibration evidence), [#1801](https://github.com/AdaWorldAPI/lance-graph/pull/1801) (Codec8 code-space admission and [HANDOFF](../../.claude/probes/pal256-admission-v1/HANDOFF.md)), [#1803](https://github.com/AdaWorldAPI/lance-graph/pull/1803) (fixture compaction) are **MERGED LAB evidence**, not DT64 predicate slots, numerics implemented in Quack or a source-attested production binding store. D-NAM/[EXO-152](https://linear.app/exo-red/issue/EXO-152) owns SourceParity/CertifiedMath and method certificates. [EXO-50](https://linear.app/exo-red/issue/EXO-50) carries append-only coordination only; no actor/source rights inferred from a receipt.

**Hard blockers:** [EXO-46](https://linear.app/exo-red/issue/EXO-46) production focus admission, [#1792](https://github.com/AdaWorldAPI/lance-graph/pull/1792) escaped-Keep authority and physical snapshot, NFR-OP-2 axis selection, source-specific negative observation/ACL, EXO-148, missing Entra license and Odoo method source verification. Direct bitmask first; no claimed holographic global reconstruction until independent oracle.

## D-ONNX-INTAKE — cold ONNX frontend bake-off into existing native methods (2026-10-26)

**Status:** S0 DOCS ONLY, merged (#1802). Plan: [d-onnx-frontend-intake-bakeoff-capstone-v1.md](../plans/d-onnx-frontend-intake-bakeoff-capstone-v1.md); entry: [2026-10-26-onnx-frontend-intake-bakeoff.md](entries/2026-10-26-onnx-frontend-intake-bakeoff.md). Burn `onnx-ir` vs Tract as optional cold importers; ORT is the independent oracle, never a fallback. No native crate may depend on an importer. Revises the S1 frontend choice of D-ONNX-1 / D-ONNX-CAP-S1, not their constraints. Coordinator D-NAM / [EXO-152](https://linear.app/exo-red/issue/EXO-152).

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| **D-ONNX-INTAKE-0** | S0 capstone: candidates, ownership crosswalk, staged bake-off, falsifiers | Shipped, docs only (#1802) | no importer, test or model parity claimed |
| **D-ONNX-INTAKE-1** | S1 cold import of one pinned real model plus a synthetic graph, unoptimized; source preservation | Tract arm RUN as lab (D-TRACT-HARVEST-0); Burn arm NOT RUN | metadata counted preserved/lost/renamed against raw protobuf/ORT; adversarial fixtures refuse |
| **D-ONNX-INTAKE-2** | S2 node coverage on the same raw model | Queued (NOT RUN; not authorized) | separate denominators; coverage under declared semantic admission, not op-name similarity |
| **D-ONNX-INTAKE-3** | S3 one complete static subgraph on existing native methods | Tract arm RUN as lab (D-TRACT-HARVEST-0): tiny graph exact, Jina RMSNorm slice bounded | scalar oracle + ORT; no Burn/Tract in the native call path; unsupported nodes refuse |
| **D-ONNX-INTAKE-4** | S4 numeric/quantization parity for real model blockers | Queued (conditional; not authorized) | IntegerExact / bounded FP / SourceParity / CertifiedMath kept distinct |
| **D-ONNX-INTAKE-5** | S5 whole-model forward pass and cost closure | Goal, not authorized | outputs vs ORT under declared tolerance; every cost stage reported |
| **D-TRACT-HARVEST-0** | ONNX graph as a DR#3 graph (nodes Identity, values Property, dep = do_ ∘ read_by) resolved through a DT64 ON×WHEN×DO registry (one ONNX lens classid; each op signature a field under it labelling a classid-free algebra address → native DO, #1870); Tract cold facts; ORT (optimizer off) oracle; `crates/tract-harvest-probe` | Lab probe implemented (this PR, redesigned to the graph); plan [d-tract-harvest-0-native-algebra-bridge-v1.md](../plans/d-tract-harvest-0-native-algebra-bridge-v1.md) §0 | 26 tests, 13 disable runs red; full model 4,146/7,620 nodes WHEN-true with inference-stage facts (§0.1), 0 refused for missing facts, >64 positions untiled, first unregistered groups Unsqueeze/Shape/Gather/Concat/MatMul |
| **D-TRACT-SHAPE-1** | Cold shape-subgraph folding (Const/Shape/Symbolic/Data classes; fold through the node's own WHEN/DO; stale-input refusal), shape-op registrations (Shape, Gather i64, Unsqueeze, Concat, Reshape, Cast i64, Erf via `vserf`, scalar-Y Where via `blend_i32_scalar`), producer-checked Tract fact admission | **Shipped** #1853 + follow-up In PR (lab probe); plan [d-tract-harvest-0-native-algebra-bridge-v1.md](../plans/d-tract-harvest-0-native-algebra-bridge-v1.md) §0.2–§0.4 | #1853 merged (40 tests, 9 disable runs red; coverage 4,146/0/3,474 → 6,404/56/1,160). Follow-up **In PR**: registry v3 (int64 compares/Where, ConstantOfShape, Expand), optional-output producer test; coverage 6,581/114/925. Checked int64 follow-up **In PR** (plan §0.4): registry v4, int64 Add/Sub/Mul/Div/Range on ndarray #401; `i64_arith` folds and matches ORT; Jina 6,871/1/748, all shape-dependent Reshapes fold; remaining shape-only blockers are the rotary-embedding chain, And, one broadcast LessOrEqual. Rotary follow-up **In PR** (plan §0.5): registry v5 (Cast i64→f32/bool, MatMul f32, Transpose, Cos/Sin, And, any-broadcast compares), pinned external inv_freq; Jina rotary fold matches ORT ≤ 1 ULP; Jina 7,274/0/346, 0 shape-only nodes blocked (#1858 merged). Bind-store consumer follow-up **In PR** (plan §0.6): `bind::route` / `bind::resolve` split the registry into DR64 route and DT64 bind store; equal to `lookup` on all tiny fixtures; Jina 7,274 routed+resolved / 346 unrouted (#1865 merged). **Correction In PR** (plan §0.7): one classid is the ONNX codebook lens; op signatures are items `MethodKey { lens, ordinal }` (registry v6). **Field view** #1867 merged (plan §0.8); ONNX is one classid (`ONNX_LENS`), per-op ids purged from the plan text and from D-DT64-6 A.2 (#1870 merged); **DR64 global to local In PR** (plan §0.9, #1872): graphs and codebook beyond 64/256 positions, full Jina builds and schedules over 391 tiles (#1872 merged); **triage + codegen In PR** (plan §0.10): Jina 7,620 / 0 / 0, `jina_ops` against ORT: registry v7 splits lens-agnostic algebra addresses (`methods`) from the lens's labelled fields (`regs`) and its `WideFieldMask` (`exposed`) |

## D-TFLP — TFLite models on the native polyfill: int8 codes as Palette256 (2026-10-25)

**Status: PROPOSAL, DOCS ONLY.** Plan: [v2](../plans/d-tflp-tflite-palette-polyfill-capstone-v2.md) (revises [v1](../plans/d-tflp-tflite-palette-polyfill-capstone-v1.md)). Ledger: [2026-10-25-d-tflp-0-tflite-palette-polyfill.md](entries/2026-10-25-d-tflp-0-tflite-palette-polyfill.md). Specializes D-NAM-2 (#1780) and D-NAM-PZL (#1784); no executor, tensor IR or `Rel` variant.

**Executed evidence distinct from numbered implementation stages:** [D-TFLP TANH proof / learning / Tract harvest entry](entries/2026-10-26-d-tflp-tanh-proof-learning-tract-harvest.md) cites [research `4082dbb79`](https://github.com/AdaWorldAPI/lance-graph/commit/4082dbb79): **TANH SourceParity and independently certified mathematical tables, each 569,344/569,344 on 2,224 calibrations, with 17 source-vs-math differences traced**; a source-faithful TANH→LOGISTIC fused table matches 569,344/569,344 tested outputs with mandatory intermediate rounding. [#1800](https://github.com/AdaWorldAPI/lance-graph/pull/1800)/[#1801](https://github.com/AdaWorldAPI/lance-graph/pull/1801) provide additional merged LAB Softmax/Codec8 evidence. **The D-TFLP-1 row remains NOT RUN for the specific planned production ndarray port**, not for these completed experiments. Dynamic learning/recalibration, legacy 8-byte FamilyGamma generation receipts, whole-model parity and production binding remain OPEN. Tract typed-graph/cooking is the next **cold architectural harvest candidate** under [#1802](https://github.com/AdaWorldAPI/lance-graph/pull/1802), not a chosen runtime or certified model importer.

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| **D-TFLP-0** | capstone, asset map, board rows | Shipped (#1785); v2 revision docs only | no code or ABI change |
| **D-TFLP-1** | ndarray: gemmlowp `tanh`/`logistic`/`exp_on_negative_values` + 256-entry Tanh/Logistic tables | **Gate EXCEEDED in lab** (research `4082dbb79`): 2,224 calibrations × 256 = 569,344 cells bit-identical to compiled TFLM `5f64e4ad`; certified-math table 0 diffs; fused TANH→LOGISTIC 0 diffs; refusals + missing-stage/dropped-requant controls red; TFLM-free Rust replay; run-time lookup **already through ndarray** `U8x64::permute_bytes` (`lutperf/`, 0 mismatches on 16 Mi codes, 0.098 ns/elem). **Remaining:** a Rust table builder (gemmlowp `tanh`/`exp_on_negative_values` next to `simd_fixedpoint.rs`) so tables are prepared without a TFLM binary, and committing the TFLM tanh fixture (`tests/data/tflm/tanh_int8_8f6596d.json` exists only in a local ndarray checkout) | bit-identical to TFLM `tanh.h`/`logistic.h` over all 256 codes, ≥ 5 parameter sets; disable run red |
| **D-TFLP-2** | ndarray: ADD/MUL as 65,536-entry table **or** fixed-point SIMD, faster kept per target | Queued (NOT RUN) | bit-identical to `add.h`/`mul.h` over all pairs for both arms; ns per arm; SRAM-budget refusal |
| **D-TFLP-3** | ndarray: FC/conv via bias fold + existing GEMM + `requantize_i32_to_i8` | Queued (NOT RUN) | bit-identical to `fully_connected.h`/`conv.h` incl. padding = input zero point, groups/dilation/stride/edges; `weights_offset≠0` refuses; accumulator range for the model's k |
| **D-TFLP-4** | ndarray: softmax prepared (A, B) table + per-row algorithm with the **source** reciprocal; exact reciprocal only behind a PROVED receipt | Queued (NOT RUN) | #1800 replay fixtures pass; `--reciprocal exact` fails all 556 witnesses |
| **D-TFLP-5a** | TFLite intake bake-off (FlatBuffer reader options), #1802 pattern | Queued (NOT RUN) | coverage report + adversarial fixtures; no native crate depends on the importer |
| **D-TFLP-5** | lance-graph-tflite facade (ALIAS/INLINE/TABLE/REFUSE), cold importer, bind once | Queued (NOT RUN) | ndarray-only native dep; prepared objects carry numeric cache key **and** semantic receipt; same table under a different receipt refuses |
| **D-TFLP-6** | op census on pinned real int8 models | Queued (NOT RUN) | per-model ops by verdict |
| **D-TFLP-7** | one whole model end to end | Queued (NOT RUN) | output bit-identical to TFLM; load µs, memory, hot-path ns reported |
| **D-TFLP-8** | domain-B Palette256:palette256 cosine tables (PZL-3) | Queued (NOT RUN) | PZL gates, EXO-132 k-hop closure |
| **D-TFLP-LAB-2** | lab: three OCR lanes on native code (Tesseract LSTM, PaddleOCR ONNX polyfill, EasyOCR TFLite), CER on 70 page lines + 28 table cells | Shipped (#2301, #2305) | lines CER 0.0014 / 0 / 0.0210, cells 0.0815 / 0 / 0.0054 (Tesseract / Paddle / EasyOCR); EasyOCR full-stop errors depend on the crop margin and come from EasyOCR's own recognizer (same `:` in EasyOCR's pipeline, float or quantized, [entry](entries/2026-12-04-easyocr-reference-pipeline.md)); Paddle polyfill = ORT on 98 inputs; [entry](entries/2026-12-04-three-lane-ocr-cer.md); wide lines in overlapping windows: 16 → 18 exact of 49, [entry](entries/2026-12-04-easyocr-overlap-windows.md) |
| **D-TFLP-LAB-1** | lab: EasyOCR TFLite recognizer on native kernels, per-site CE64 certification registers over W lanes (`crates/lance-graph-tflite`) | Shipped (#2299) | 38/38 sites exact; output 19,303/19,303 vs LiteRT `BUILTIN_REF` on 9 strata; 2 disable runs red; [entry](entries/2026-12-04-tflite-easyocr-ce64-certified-lanes.md) |

## D-OCRL — OCR lanes as registered behaviour (2026-12-04)

Plan: `.claude/plans/ocr-lanes-registered-behaviour-v1.md`.

| D-id | Deliverable | Status | Gate |
|---|---|---|---|
| **D-OCRL-0** | plan + board rows | In PR | merged |
| **D-OCRL-1** | TFLite op signatures as items of a behaviour lens; EasyOCR resolves every node through it | Queued (NOT RUN) | 38/38 sites resolve; output equal to the certified run on 9 strata |
| **D-OCRL-2** | ONNX and TFLite lenses at `0xFFFF :: 0xF###` (after Q1) | Queued (NOT RUN) | `is_behaviour_lens` true |
| **D-OCRL-3** | vote + label folds as a mask-RISC program over three result lanes | Queued (NOT RUN) | agreement on 67/70 lines and 27/28 cells as in `score_lanes.py`; the 4 no-pair crops stay open, no fallback; disable run red |
| **D-OCRL-4** | paperless `second_reading[lane]` registered, run over lent crop lanes | Queued (NOT RUN) | runs only below the guard; UNKNOWN never runs |
| **D-OCRL-5** | voted reading as a resolver offer in `consistency.rs` | Queued (NOT RUN) | agreeing pair outranks a lone low-confidence reading |
| **D-OCRL-6** | label mask to NSL neighbour selection | Queued (NOT RUN) | neighbours share the interned id |

## D-NAM — Native Algebra Methods × ONNX/TFLite/MLIR/SQL DTO crosswalk (2026-10-25)

**Status:** D-NAM-0 **PROPOSAL / DOCUMENTATION ONLY**, draft capstone; D-NAM-1..5 engineering specs are **not implemented, approved, tested or merged**. [Capstone](../plans/d-nam-native-algebra-dto-capstone-v1.md); [Claude Code source-first handoff](../prompts/d-nam-native-dto-claude-code-handoff.md). [EXO-152](https://linear.app/exo-red/issue/EXO-152) is the plan record; [EXO-50](https://linear.app/exo-red/issue/EXO-50) append-only messages only.

| Stage | owner / target | current state and dependency gate |
| --- | --- | --- |
| **D-NAM-0** | docs + board alignment | DOCS ONLY: preserve D-RA-2=A and D-NFC #1753; no runtime change |
| **D-NAM-1** | existing method identity / cold semantic DTO normalization | SPEC / PROPOSED: real source owner, versioned admission, refused negative tests |
| **D-NAM-2** | ONNX #1754/#1758 leaf; proposed TFLite leaf | SPEC / PROPOSED: pinned external schemas, BOOL and affine quantization contract, independent oracle |
| **D-NAM-3** | contract set algebra + RelAlg/Quack SQL, MLIR indexing | SPEC / PROPOSED: K3/Bag/NaN and FP law refusals, no new Rel AST |
| **D-NAM-4** | Quack/SoA/DR bind; R2IL / ndarray kernels | SPEC / PROPOSED: prepared recipe, no per-call DTO dispatch, identity/ADMISSION B and measured costs |
| **D-NAM-5** | conditional export and full conformance closure | SPEC / PROPOSED: inverse mapping witnessed, end-to-end oracle and cost, all PR commits landed |

**Owners:** [EXO-86](https://linear.app/exo-red/issue/EXO-86), [EXO-102](https://linear.app/exo-red/issue/EXO-102), [EXO-115](https://linear.app/exo-red/issue/EXO-115), [EXO-126](https://linear.app/exo-red/issue/EXO-126), [EXO-127](https://linear.app/exo-red/issue/EXO-127). No new universal tensor/graph AST; no ONNX/TFLite native runtime. D-DTM-1 transport [#1777](https://github.com/AdaWorldAPI/lance-graph/pull/1777) is adjacent future consumer, not dependency.


## D-DRAV — address-first DR map and demand-driven value residency (2026-10-25)

**Status: PROPOSAL, DOCS ONLY (#1775 draft).** Plan: [d-dr-address-first-value-demand-v1.md](../plans/d-dr-address-first-value-demand-v1.md). Ledger: [2026-10-25-d-drav-1-address-first-value-demand.md](entries/2026-10-25-d-drav-1-address-first-value-demand.md). Specializes D-DRF-1/D-RMAP-1A without a new owner, executor, ABI, storage backend or admission rule. MAP/BORROW/GATHER/COMPILED/STORAGE are candidate physical paths; A1/A3 remain **NOT RUN**, the cache-exception lapse condition undecided. #1774 is a separate locality probe, not proof of cheap NVMe random access.

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| **D-DRAV-1** | documentation-only proposal: independent map/value leases, dirty support invalidation, physical storage addressing and native-first ONNX/TFLite value demand | Proposed, docs only (#1775 draft) | source/ACL/index seals, no value-free numerical overclaim, no runtime changes |
| **D-DRAV-AV1** | map-only after gathered values evicted | Shipped, lab (#1776): membership mask over a bound map; signature takes no rows/facet, 6 oracle tests, 3 disable runs; ~2 µs exec vs ~13 µs value gather; `entries/2026-10-25-drav-av1-membership.md` | independent scalar Boolean oracle, provenance and zero value reads |
| **D-DRAV-AV2** | value-dependent operation after cache eviction | Queued (NOT RUN; not authorized) | rehydrate exact witnessed snapshot or refuse stale access |
| **D-DRAV-AV3** | dirty value-only vs value-derived relationship change | Queued (NOT RUN; not authorized) | only dependent support invalidated; successor map/reseal or refusal |
| **D-DRAV-AV4** | compaction, ABA, cross-dataset and ACL collision | Queued (NOT RUN; not authorized) | stale mapping / scope use refuses even at identical ordinal |
| **D-DRAV-AV5** | duplicate-target dirty edits, conflicts and disjoint facets | Queued (NOT RUN; not authorized) | typed deterministic reduction, no lost fields, conflict refusal |
| **D-DRAV-AV6** | queue-full, delayed WAL, ambiguous acknowledgement | Queued (NOT RUN; not authorized) | owned payload and lease safety; same frozen batch retry |
| **D-DRAV-AV7** | MAP / BORROW / GATHER semantic parity | Queued (NOT RUN; not authorized) | preserve Bag, SQL K3, evidence and focus completeness; else refuse |
| **D-DRAV-AV8** | same ordinals in visit and storage-ordered I/O variants | Queued (NOT RUN; not authorized) | same ordered results; count reads, bytes, reorder costs |
| **D-DRAV-AV9** | verified 4 KiB vs 2 MiB backing | Queued (NOT RUN; not authorized) | offset/line controls; TLB causality not inferred from time alone |
| **D-DRAV-AV10** | ONNX/TFLite value-demand and compiled artifact witnesses | Queued (NOT RUN; not authorized) | topology-only vs runtime numerical dependency, independent oracle |
| **D-DRAV-AV11** | missing contributor outside focused relationship view | Queued (NOT RUN; not authorized) | admitted expansion or explicit refusal; never silently zero |
| **D-DRAV-AV12** | sparse mutation affecting inverse/transitive relationships | Queued (NOT RUN; not authorized) | incremental maintenance equals complete rebuilt oracle or fallback |

## D-DTM-1 — Distributed Thought-Delta Membrane / computational understanding exchange (2026-10-25)

**Status: S0 PROPOSAL / DOCUMENTATION ONLY.** Authoritative [capstone](../plans/d-dtm-1-distributed-thought-delta-reasoning-interchange-v1.md) and [handoff prompt](../prompts/d-dtm-1-reasoning-interchange-claude-code.md). Coordination: [EXO-50](https://linear.app/exo-red/issue/EXO-50/agent-message-bus-gpt-xgrok-ccsession-id), append-only comment inbox, not a project/task tracker. This maps existing source owners onto an *external transport interchange*, not a new graph/ABI/executor; all proposed P1–P8 implementation work requires independent approval.

| D-id | scope | status | gate / falsifier |
| --- | --- | --- | --- |
| **D-DTM-S0** | ownership/reference audit, semantics/capability crosswalk, PR DAG, frozen F01–F15 and read-only CC brief | DOCUMENTATION ONLY (this PR) | no Rust/Cargo/ABI/protocol/compilation change; EXO-50 handoff |
| **D-DTM-P1** | two-node fixture + independent oracle + cold/warm baselines | PROPOSED / NOT RUN | same typed results; Bag/K3, missing-data and version refusal; no hidden copy |
| **D-DTM-P2** | reuse sealed focus/mask independently of value facets | PROPOSED / BLOCKED on D-DRAV AV1/AV2 and binding admission | stale map, alias and value-derived support invalidation |
| **D-DTM-P3** | reference E1 proof/replay method catalogue via immutable digest and semantic key | PROPOSED / NOT RUN | reuse #1693/#1694, no new verifier or law; forged, stale, wrong target refusal |
| **D-DTM-P4** | binary Kafka delta/reference delivery comparative lab | PROPOSED / NOT RUN | bytes/copies/ack vs apply; idempotent replay, partition failure |
| **D-DTM-P5** | Flight DoExchange remote fold lab, not a full Kafka-over-Flight protocol | PROPOSED / NOT RUN | valid Arrow IPC, typed refusals, cancellation, batching vs direct |
| **D-DTM-P6** | cross-worker historical/causal receipt and coherent snapshot closure | PROPOSED / BLOCKED on EXO-148 and dependency/snapshot contract | Strict concrete horizon excludes future rows; per-partition offsets not global time |
| **D-DTM-P7** | optional ONNX/TFLite + MeTTa/MORK symbolic and learned adapter crosswalk | PROPOSED / NOT RUN | native-first and differential oracle, licence/opset/float proof refusals |
| **D-DTM-P8** | two-node end-to-end cost and verified reasoning reuse test | PROPOSED / NOT RUN | full cost vs independent baseline; warm/cold, 1/8/64/256 repeats, stale/failure cases |

**Evidence boundaries:** D-SAG-6 #1760 merged docs; Math Foundry #1693/#1694 E1 lab merged; D-NFC #1753 native-first; #1775 D-DRAV draft / AV1–AV12 NOT RUN; MORK oracle with unresolved production licence/allocator; EXO-148 stable durable types unresolved. No complete distributed reasoning implementation or measured AI/data-center scaling claim.

## D-CODEGRAPH-EXPAND — measured gaps after #2001, and their suppliers (2026-11-11)

Plan: `.claude/plans/codegraph-expansion-v1.md`. Coordination: Linear `P-EXO-18`.

| D-id | Deliverable | Status |
|---|---|---|
| **D-CODEGRAPH-RECON-2-A** | coverage-aware `impact_report`, `cg_query impact-report` | Shipped: #2001, #2002 and #2004 (one reconciled API, Wave 0) |
| **D-CRAI-REPORT-1** | read-only review report generator, ndarray #422 admission case | In PR: #2001 |
| **CG-1** | closure-ownership edge, graded POSSIBLE | Queued (decision needed): EXO-233 |
| **CG-2** | extraction driver from `cargo metadata` (targets, dependents, tests) | Queued: EXO-234 |
| **CG-3** | store provenance: extraction revision, relative generated paths | Queued (format decision needed): EXO-235 |
| **CG-4** | edge vocabulary mapped to Kythe names (document) | Queued: EXO-236 |
| **CG-5** | co-research: body semantics through R2IL and egglog | In PR (#2007): bounded def-use probe measured, `crates/cg-defuse-probe`; def-use rows as a store row kind wait on CG-3: EXO-237 |
| **CG-6** | review report follow-ups (mask-risc extraction, re-grade, placement, advisory CI) | Queued: EXO-238 |
| **CG-7** | report-rs #33 transfer case | Other session: EXO-239 / EXO-185 |
| **CG-8** | effects, target kind and cfg as Codegraph rows | Partly shipped (#2006: effects reader and reach); target kind and cfg rows Queued: EXO-241 |

## D-CODEGRAPH-0 — resident Codegraph: Charon → ruff → lance-graph + crai-rs (2026-11-02)

Plan: [d-codegraph-0-resident-codegraph-v1.md](../plans/d-codegraph-0-resident-codegraph-v1.md). Entry: [gap map](entries/2026-11-02-d-codegraph-0-gap-map.md).

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| **D-CODEGRAPH-0-A** | ruff `ruff_charon`: LLBC → Kythe facts with a witness status per call, for one real crate | SHIPPED: ruff #129 (merged `9913e90946`), lance-graph #1918 (merged `c11e4262e`): calls byte-identical to `llbc_calls.py` on the fixture and `mask-risc`; receipt conserved (16,149); Kythe `/xrefs` 3/3 call pins | rust-analyzer oracle (`sag-ra-probe GRAPH=1`) and rustc on `fixtures/codegraph`; `POSSIBLE` never counted as a confirmed caller |
| **D-CODEGRAPH-0-B** | resident rows via the ruff sink; per-file digests; incremental invalidation | LANDED (offline form): ruff #130 (merged `95be2e480b`; offline store in `ruff_charon`; `RefinedTruthSink` not reused, typed to R2IL). Incremental == clean on the fixture, byte-identical; skipped dependent leaves exactly one dangling edge. Follow-up fixes in ruff #131 (open). Lance-graph SoA residency still open | clean import == incremental import |
| **D-CODEGRAPH-0-C** | callers / callees / impact / diagnostics; tiled closure; body → R2IL design check | SHIPPED (fixture scale): ruff #132 (merged `ed8fd4194f`, rows v2) + lance-graph #1921 (merged `4ab93bf3e`), `crates/lance-graph-codegraph` (queries as confirmed / possible / unknown masks over the xlog cube; dead function, unresolved call, dangling call; unused import NOT_RUN). 27 tests, 12 disable runs red. Tiled closure deferred: refusals `ClosureWidth` (> 64) and `TooMany` (> 256) are surfaced as typed UNKNOWN | each guard disable-verified; unused import proven only without macros, traits, globs, re-exports |
| **D-CODEGRAPH-0-C2** | wide closure (multi-word rows, block presence), multi-tile cube, merge-on-read refresh, interned lanes | SHIPPED: #1923 (merged `2e19a5adc`). Impact over any size; mask-risc store (695 symbols, 3 tiles): impact 286 ns, callers 29 µs, references 45 µs; refresh of an unchanged crate 1.5–1.7 ms = FAILED gate (reading the 2.5 MB text file), fixed by D-CODEGRAPH-0-BIN. `refresh_crate` atomic (prepare → validate → commit: staged interner, positions, tile map, `Cube::stage`, closure; commit has no error path); codegraph suites now in `rust-test.yml` | narrow vs wide bit-identical ≤ 64; BFS reference on 694 positions; refresh == clean open; a refused refresh changes nothing (NeedsReopen, injected stage and closure refusals; no version issued); retry == the refresh that never failed, call-site multiplicity included; 7 disable runs red |
| **D-XLOG-WIRE** | XLOG wiring gaps W1–W8 to the hot path (magic report, polarity, estimates, degree producer, dormant Fixpoint, semi-naive owner, F100 execution, plan identity) | Queued: plan `xlog-wiring-to-hot-path-v1.md`; gates D-CODEGRAPH-0-BIN B3; W7 and W5 need operator decisions | each gap's named falsifier (reach/far, P-A3, triangle probe, degree regret, P-A4a/b, P-I1) |
| **D-CODEGRAPH-0-BIN** | ruff_charon binary row lanes + header digest; codec9 small codebooks; Quack counting; no strings in the hot path; provenance header + per-row `(artifact, FunDeclId)`; `INVOKES_WORD` to a registered DT64 word | DEFERRED (operator 2026-11-03): B3 waits until strings are outside the hot path and the XLOG wiring-gap list (6+ gaps, the polyfill among them) has reached the hot path; any remaining string is taken off at the codebook label ("wardrobe"). PLATEAU (operator 2026-11-02): reader merged as lance-graph #1929 `4fadef69d` — rows.bin intake + header-only unchanged refresh 2.58 µs (met); changed-crate 2.5 ms vs ≤1 ms gate NOT met (`Symbols::intern` 2.04 ms) → B3 interner open, then re-run gate; F7 Quack counting open. WRITER SHIPPED: ruff #133 merged `6c3d1bf8da` (follow-up ruff #134: stale `rows.tsv` removed when export is off; section offsets past 4 GiB refused, both from Codex review); reader PR B unblocked. ruff #133 `ruff_charon` `store_bin.rs` + `Store` wiring — format §2 + PROV/FUNDECL/OBJ_KIND (ARTREF elided, one artifact), verifying reader with one refusal per shape, golden `cg_lib.rows.bin`; 32 new tests, 6 disables red; TSV export stays ON by default until PR B (lance-graph reader) lands, then flips; `INVOKES_WORD` still OPEN (association source). Plan `d-codegraph-0-binary-lanes-v1.md` (operator: graph-wide u32 ids, TSV kept as debug `open_tsv`; Amendment A §8: PROV section, FUNDECL/ARTREF lanes, `INVOKES_WORD`, F9–F12). Ruff writer PR first, then the codegraph reader. OPEN: source of the "function realises word" association | unchanged refresh ≤ 20 µs; changed-crate open ≤ 1 ms; binary == TSV row for row |
| **D-TGL-0** | GitHub-analogue Thought-Git lifecycle as a shared contract (branch → change → diff → PR → checks → review → rebase/squash → land → receipt/replay; rework / discard) for Codegraph, DT64, XLOG | CONTRACT (docs): plan `thought-git-lifecycle-contract-v1.md`; PR states are readings of existing records, no workflow engine | each step expressible with listed primitives |
| **D-TGL-LAB** | Codegraph lab: F-LAND / F-DISCARD | SHIPPED (lab, crate-private): `prepare_refresh` / `commit_refresh` with a generation fence (`RefreshRefusal::Stale`); second branch recomputed against current W0 == clean open incl. call-site counts; discard leaves W0 unchanged; 2 disables red (without the fence only a `debug_assert` catches the collision) | not a production land |
| **D-TGL-G8** | bag semantics: merge source revisions, never raw edge ADDs | DECIDED (contract §4) | 5 call sites from two sources after both land (F-LAND) |
| **D-TGL-G9** | lifecycle gate | OPEN (production) | D-TGA-1/3/4/6, D-TGB-2/3/5 delivered against the contract table |
| **D-TGL-G10** | atomic publication: prepare all, durable commit first, then infallible in-memory apply from the land record, replay after crash | OPEN (production); named gap: no prepare/validate route API on `BindStore` | a `Fenced` leaves no published partial state |
| **D-TGL-G11** | branch-local routing; no branch-minted DR position as durable routing key | OPEN (production) | a branch route leaves `BindStore::current_version()` unchanged until land |
| **D-TGL-G12** | identities apart: W-slot, generation, ThoughtCommitId, DurableRef, RouteVersion, Lance version, source SHA (provenance only) | OPEN (production) | joins only through receipt / CommitWitness / MetaKey / land record |
| **D-TGL-PUB** | G10 × G11 lab: prepared land (Codegraph + DT64 route intent), fenced durable commit through a test `WalSink`, crash recovery from the durable record, branch-local routing | SPEC: plan `g10-g11-atomic-publication-lab-v1.md`; boundaries B1–B5 located. Step 1 SHIPPED (lab-ready): `BindStore::check_route` (read-only; `route` runs the same `RouteLog::check`), 3 tests, 3 disables red. Step 2 SHIPPED (lab): `LabWal` in `lance-graph-codegraph/src/lab_wal.rs` (test-only `WalSink`: fence, one version per commit, reconcile, `HashConflict`, payload-free scan, image read, injected I/O / Ambiguous faults), 4 tests, 4 disables red; planner is a dev-dependency, one ndarray via `[patch]`. Step 3 SHIPPED (lab): `graph/publication.rs`, L1–L6 green, 5 disables red at the intended assertion (L4: Codegraph unchanged, `RouteVersion` 1 → 2; L6 without the canonical sort silently loses cycle 1). EXO-148 locked; no production land | L1–L6, each with a disable; L4 shows route re-application ticks `RouteVersion` without a watermark |
| **D-TGL-EXO148** | `DurableRef` + never-reused `ThoughtCommitId` before any durable land, replay or PR record | OPEN (production, EXO-148) | reuse test (D-RST-1) |
| **D-DT64-AUTH** | DT64 / F### as the one method authority: census of production words with a two-way exception ratchet; parallel identities (`MethodSignature`, tract `Registry`, XLOG `Word`, ogar-loco `FnIndex`) stay as listed `LAB` adapters | SHIPPED (census): `crates/lance-graph-r2il/dt64-authority-census.tsv` (2 LENS rows, 6 LAB rows), r2il census 6 tests + xlog census 1 test, 4 disables red (entry `2026-11-02-d-dt64-auth-census-shipped`); plan `d-dt64-method-authority-census-v1.md` (operator decision 2026-11-02); egglog pinned to one commit in `egglog-r2il-probe`, `dr-math-binding-probe`, `xlog-relcomp-probe` | undeclared production word → red; stale exception → red; current tree green |
| **D-CODEGRAPH-0-D** | local stdio MCP over C | QUEUED | only after B and C gates |
| **D-CODEGRAPH-0-E** | token measurement with and without the Codegraph | QUEUED | same revision, questions, model; nothing claimed before measured |

## D-SAG-6 — Rust Codegraph → Mathematics → Logic → Tracert (2026-10-24)

**Status: S0 PROPOSAL / DOCS ONLY.** Plan: [d-sag-6-rust-codegraph-math-logic-tracert-v1.md](../plans/d-sag-6-rust-codegraph-math-logic-tracert-v1.md). Agent prompt: [d-sag-6-rust-codegraph-logic-tracert-claude-code.md](../prompts/d-sag-6-rust-codegraph-logic-tracert-claude-code.md). Coordination: [EXO-50](https://linear.app/exo-red/issue/EXO-50/agent-message-bus-gpt-xgrok-ccsession-id). Continuation of D-SAG / D-DRMC / Ascent-BYODS, **not** a revived SoftwareGraph, separate registry, runtime or new proof authority. Parallel #1759 only reconciles existing board status.

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| **D-SAG-6-0** | authority/ownership map, Rust Codegraph math/logic traceroute contract, Claude Code prompt | DOCS / PROPOSAL (this PR) | no Rust/Cargo/ABI edits; source/proof/execution authority separated |
| **D-SAG-6-1** | pinned rust-analyzer HIR, rustc MIR/Charon, AdaWorldAPI/ruff fork capability audit | MEASURED (Phase 0 complete): ra_ap 0.0.358 on stable 1.99 — 146,050 symbols / 1.13 M refs in 23 s, MIR 98.3% of 32,570 bodies; Charon out-of-process — mask-risc 459/459 bodies, fixture calls classified static / trait-clause / dynamic with deref-write and Assert effects; `charon-lib` stable in the AdaWorldAPI fork (charon#1); Kythe has no Rust indexer; ruff has no Rust frontend. Status matrix, fixture, oracles, edit path, F01–F15 in [entry](entries/2026-10-31-d-sag-6-1-checklist.md); audit [entry](entries/2026-10-30-d-sag-6-1-capability-audit.md) | math PARK (law is an alias of the mask-risc popcount fold); D-SAG-6-2 projection in `crates/sag-ra-probe` awaits approval; missing: stable source identity, source digest, independent checker, MLIR |
| **D-SAG-6-2** | source-revision-bound typed Rust Codegraph projection to existing DR/SoA/Quack | LAB (approved as a bounded lab projection, not production): `crates/sag-ra-probe` merges rust-analyzer and Charon into witness-tagged rows; four identity layers; DT64 binding explored, not built ([entry](entries/2026-10-31-d-sag-6-2-lab-projection.md)). Span join by file + line: fixture 29/29 bodies joined (path join: 12/29); mask-risc 449/459; contract 6951/7189, every unjoined row has a named cause. Identity survives a move only with a witness: `MOVED` when the old path resolves to an item with the same body, `DECLARED` from an attributed file; `REBOUND` / `POSSIBLE_MOVE` / `AMBIGUOUS` / `CONFLICT` end it ([entry](entries/2026-10-31-d-sag-6-2-span-join-identity.md)) | gates before leaving the lab: identity beyond free items (methods, closures, cross-crate re-exports), F05/F07 run, owner approval for DT64/DR integration or a 4+12 mint; impls paired one by one: 0 unexplained on mask-risc and contract (every Charon-only impl is a closure, derive marker or drop glue; 39 impls in other crates listed as out of scope) |
| **D-SAG-6-3** | Datalog/Ascent candidates versus Datafrog/independent Rust oracle | PROPOSED; separate approval | pure filter/count vs impure-closure/panic/Bag/K3 controls |
| **D-SAG-6-4** | egglog guarded law + effect-aware extraction + proof/replay traceroute | PROPOSED; separate approval | independent checker gap explicit; no effect reorder or forged proof promotion |
| **D-SAG-6-5** | optional approved Rust source edit and comparative MLIR lowering | PROPOSED; separate approval | rustc/tests/differential target parity; FMA/NaN/signed-zero and effect gates |

## D-ONNX-NATIVE — ONNX vocabulary over existing native functions (2026-10-23)

Plan: `.claude/plans/d-onnx-native-v1.md`. Crate: `crates/lance-graph-onnx` (ALIAS / INLINE only; no dispatch).

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| **D-ONNX-NATIVE-0** | crosswalk + minimal facade: elementwise float arithmetic, int32 comparisons, Boolean ops, Where, ReduceSum, ReduceSum(Where(Greater)) | Shipped (#1754 `cc0bffa7`; `entries/2026-10-23-d-onnx-native-0-facade.md`) | 11 conformance tests + doctest; 4 disable runs red on their own test; alias = native symbol; asm diff |
| **D-ONNX-NATIVE-1** | the NATIVE rows: approximate transcendentals, float ReduceSum tolerance, empty-population min/max | PROPOSAL | each row names its open decision (plan §2) |

## D-DRF — immutable DR64 focus, leased foreign cache, sparse writeback (2026-10-24)

Docs #1756; lab crate `drf-focus-probe` #1762–#1771 (workspace-excluded, no CI job runs it). Plans `d-dr64-focus-lease-foreign-cache-v1.md` and `d-dr64-focus-cache-falsifiers-v1.md`. The foreign-key cache is a scoped exception to the zero-copy law (DECISION 2026-10-24, `zero-copy-lens-law.md`).

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| **D-DRF-1** | reference semantics: geometry, focus lease, lookahead prefetch, foreign-key cache exception, dirty-row writeback, learning overlay | Shipped, docs only (#1756 `06adcbce`) | falsifier matrix pre-registered; run so far (lab): G1/G3/G4/G6, L1–L3, P1–P2, W1–W4, W6–W8. NOT RUN: G2/G5/G7, L4, P3, M1–M2, W5, R1–R7 |
| **DRF-P1** | two-focus lazy load / lease / prefetch / last-reader eviction | Shipped, lab (#1762 `62d6c70f`; key gains `facet`, #1769 `94d254a1`) | L1–L3, G1/G3/G4/G6, P1 green; `entries/2026-10-24-drf-p1-focus-lease-probe.md`, `entries/2026-10-25-drf-focuskey-facet.md` |
| **DRF-P2** | 64-thought foreign-table A/B/C (direct+prefetch vs gather+reuse vs gather+reuse+writeback) | Partly measured, lab (#1763 `e8aabd95`, #1764 `2bfb2908`) | break-even 1–3 folds warm and cold; A1/A3 NOT RUN (they need a real workload), so the exception's lapse rule is not decided; gather cost rises with distinct pages at constant cache lines and balanced offsets (flat to 2 048 pages, 2.5-3x by 4 096), but the original 1 024 vs 65 536 gap also changed the line count and is not decomposed; 2 MiB-page control and counters not run; `entries/2026-10-24-drf-p2-breakeven.md`, `entries/2026-10-25-drf-tlb-probe.md` |
| **DRF-W** | writeback W1–W4, W6–W8: per-row coalesce, conflict refusal, handoff to the real CycleWriter, lost-ack resubmit, no-change cycle, eviction budget | Shipped, lab (#1765–#1768, #1770, #1771; `22bac9d3`…`332b420c`) | W5 (descriptor-only cast) NOT RUN; fake WAL stands in for Lance; `entries/2026-10-25-drf-w1-writeback.md`, `-w3-ordered-apply`, `-w4-handoff`, `-w8-budget` |
| **DRF-CHURN** | eviction victim order under churn (LRU vs MRU) | Shipped, lab (#1772) | measured: neither wins both cyclic and phased; default unchanged; `entries/2026-10-25-drf-churn-policy.md` |
| **DRF-P3** | relationship cube / slices and typed dirty-row reduction oracle | Proposed | R1–R3, W1–W3; no Bag/NULL/evidence loss |
| **DRF-P4** | optional plasticity overlay + ONNX candidate stream | Proposed | R4–R7; base DR revision bit-identical |

## D-NFR / D-NFC — native representation contract + dependency correction (2026-10-23)

Docs only. Plans `d-native-repr-contract-v1.md` (D-NFR) and `d-native-first-dependency-correction-v1.md` (D-NFC). Nothing implemented; no ABI or execution contract changed.

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| **D-NFC-0** | one canonical dependency diagram and seven root assumptions, applied as marked supersessions to #1746–#1751 and #1750 | Shipped (#1753) | each affected PR cites the diagram; S0 dispute left open |
| **D-NFR-0** | seam table Quack → DR64³ → Palette256³ → execution, cited to source | Shipped (#1753) | every seam SHIPPED / LAB / PROPOSED / MISSING with its source |
| **D-NFR-1** | source-attested borrowed Quack adapter; no invented FrameStore | Proposed (ownership falsifiers merged #1792, no production adapter) | identical live owner borrow equals oracle; escaped Keep with stale dependencies recomputes/refuses; true owner/source identity required |
| **D-NFR-2** | codebook generation carried in the frame seal | Proposed | a palette value bound under generation g is refused under g+1 |
| **D-NFR-3** | one DR axis bound to one palette plane under a frame | Proposed | Cartesian and numerical oracles agree; a mismatched codebook is refused |
| **D-NFR-4** | end-to-end acceptance fixture (nine steps, each measured) | Proposed | all nine steps pass, each step's cost reported separately |
| **D-NFR-5** | one admitted borrowed binding and one focus reused across several operations | Proposed | measure reuse against rebinding and fused scalar/SIMD baseline; no redundant per-operation mutation guard while immutable owner borrow is live (#1755/#1792) |

## D-NFR-6 — native operations over the SoaEnvelope borrow, no guard (2026-10-23)

Lab only: `crates/soa-view-probe`, plan `.claude/plans/d-nfr-6-soa-borrow-v2.md` (supersedes `d-nfr-6-validate-once-v1.md`). Parent D-NFR (#1753).

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| **D-NFR-6** | views are `NodeRowPacket` borrows (512-byte rows, 16-byte facets); operations are one ndarray kernel each; mutation through the owner's `&mut`; no `Table`, no frame guard | MEASURED, merged (#1755 `23404736`; `entries/2026-10-23-d-nfr-6-soa-borrow.md`) | 3 compile_fail examples (E0502/E0597/E0599); 4 runtime falsifiers; 3 disable runs red; packet = direct within noise, 0 allocations, asm shows only kernel calls |
| ~~**D-NFR-6a**~~ | ~~`FrameStore::check` by pointer comparison~~ | WITHDRAWN (v2: a faster unneeded guard is not the fix) | — |

## D-MPF — mathematical polyfill API, Stage 1 (2026-10-23)

Lab only (`crates/math-polyfill-probe`). Plan `.claude/plans/d-mpf-math-polyfill-v1.md`; entry `entries/2026-10-23-d-mpf-1-polyfill-probe.md`.

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| **D-MPF-1** | one expression (SUM − k·COUNT, NULL plane) through the existing r2il procedures; oracle; typed refusals; cost split | MEASURED, merged (#1752 `5367fae8`) | equal to an `i128` row loop at 64..65 537 rows; D1–D3 red; 0.86–0.91 ns/row at 64 K, ~600 ns per call at 64 rows |
| **D-MPF-2** | attribute the one-word fixed cost (~120 ns mask-risc + ~150 ns dialect) | Measured (#1752) | gate not met, reason recorded: floor alone 39 ns at one word; per-row bottleneck is `masked_sum_i32`'s bit walk (plan §7) |
| **D-MPF-3** | element-wise integer arithmetic (G1) | Blocked (owner decision) | `lane_plus_lane_is_refused` turns into an admitted, oracle-checked op |
| **D-MPF-2b** | dense/sparse hybrid masked sum (per-word density threshold) and one mask reused across count/sum/min/max | Measured (#1752) | hybrid th=16 is 2–3.7× (uniform) and 4–5× (clustered) faster than the walk, and never slower; reuse ~2× when sparse; a fused scalar pass is 6× faster at 50 % (plan §9) |
| **D-MPF-4** | R2IL as a router: attribution of the five things named R2IL, a routing table (DIRECT / COMPOSE / LOWER / REFUSE), and a ClassId → LazyLock → prebound-callable probe against direct ndarray | Measured (#1752) | prebound route == direct ndarray at 64..65 536 rows; one resolution per ClassId, 0 route evaluations and 0 allocations in steady state; frame/focus/scope guard 27–28 ns (4 atomic RMWs); three disable runs red (plan §10) |

## D-ONNX-CAP — ONNX intake onto existing lance-graph surfaces (2026-10-23)

PROPOSAL, docs only. Plan `.claude/plans/d-onnx-relalg-cap-capstone-1750-v1.md`; entry `entries/2026-10-23-d-onnx-relalg-cap-s0-capstone-1750.md` (#1750; #1744's S0 below kept the base path). ONNX `ModelProto` stays the only graph; relalg receives only the integer selection/aggregate island; no new primitive, AST or executor.

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| **D-ONNX-CAP-S0** | announcement, corrected routing, coverage matrix (opset 28, 226 names), open points, housekeeping | Shipped (docs, #1750) | no claim of "ONNX-compatible", float certification or DR64³ existence |
| **D-ONNX-CAP-S1** | standalone probe crate: decode `onnx.proto` (v1.23.2), classify every node or refuse it with a typed reason | Blocked (operator: one target model; protobuf fork coordinates). ⊘ D-NFC A2 (#1753): this is the optional external-file conformance adapter; it blocks no native work | every node of the target model gets a route or a typed refusal; none silently dropped |
| **D-ONNX-CAP-S2** | integer island through existing relalg + one nonlinear op on an existing ndarray kernel | Queued (after S1) | island answers equal an independent reference; float ops measured, never certified |
| **D-ONNX-CAP-S3** | DR64³ lab probe over the existing R∘S chain; DR256³ separate | Blocked (original DR64³ plan not found; OPEN doc dependency) | no new identity, no CausalEdge64 change |
| **D-ONNX-CAP-S4** | Palette256 + cognitive methods as typed methods | Queued | not claimed as equivalence |
| **D-ONNX-CAP-S5** | export + native codegen evaluation | Queued | LLVM/JIT documented only; separate decisions |

## D-ONNX-RELALG-CAP — ONNX as import membrane (2026-10-23)

Plan `d-onnx-relalg-cap-v1.md`, PROPOSAL. Only S0 is in a PR.

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| **D-ONNX-0** | S0 capstone plan, coverage matrix, open-points register OP-ONNX-1..14 | Shipped, docs only (#1744 `aa84cc17`) | consistent with code at `59538865`; no DR64³ claim |
| **D-ONNX-1** | S1 intake probe: ONNX-subset reader with typed refusals; Boolean/compare/reduce fragment onto relalg | Queued (not authorized) | onnxruntime differential (a test, not a proof); waits on OP-ONNX-1, OP-ONNX-2 |
| **D-ONNX-3** | S3 DR64³ R1/R2 contraction probe (new proposal) | Queued (not authorized) | four arms bit-exact; waits on OP-ONNX-4 |

## D-DRMC — DR × math binding probe, law frontier (2026-10-23)

Lab only (`crates/dr-math-binding-probe`). Charter and probes: #1700, #1707, #1708; L1 in #1740.

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| **EXP-DRMC-L1** | a D-DRMC-5 reassociation certificate issued on one frame executes on an independently issued frame without egglog | MEASURED (#1740 `c42140b7`; `entries/2026-10-23-drmc-l1-x8-fresh-frame-result.md`); certificate holds egglog's `ProofStore` + `ProofId` (#1742 `801c8b1f`) | zero egglog calls on the hit path, equal to an independent oracle at densities 0/4/32/63; wrong ABI, other order, other length refused; D1-D3 red |
| **EXP-DRMC-L2** | distributivity plus a false ∩ variant | Held (behind the ProofRef agreement with CC1, EXO-50 07-07e) | — |

## D-RFT / D-QSP — ClassView × Quack semantic substrate (2026-10-21)

Plans in #1667 (`d-rft-relalg-thought-git-frontier-v1.md`, `d-qsp-classview-quack-postgresql-parity-v1.md`, `d-lfa-lance-graph-flow-rubicon-assimilation-v1.md`; merged). Only the rows below have a claim or evidence; the other D-RFT / D-QSP / D-LFA ids stay as #1667 lists them.

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| **D-RFT-0 / D-QSP-0** | K3 normalization safety: rewrites keep SQL three-valued TRUE rows | Shipped (#1668; EXO-50 claim `session_01G22yT6htkcdyXsihxxXdrg/031`; `entries/2026-10-21-d-rft-0-kleene-normalization.md`): `normalize_kleene`; `SetNormalize` admits it under `ThreeValued`. MEASURED: PostgreSQL 16.14 = Kleene oracle = `normalize_kleene` on 2000/2000; the two-valued form is wrong on 474 | Kleene evaluator over random expressions + PostgreSQL differential; 5 disables red. Remainder open: NULL literals, `COALESCE`, nullable arithmetic, empty `SUM`, `COUNT(expr)` |
| **D-QSP-H** | one PostgreSQL parity harness for all stages: multiset compare without ORDER BY, sequence compare with it, types / NULLs / errors, typed refusals for unsupported features, mutation tests (plan `d-qsp-parity-roadmap-v1.md` §3) | Shipped (`76614c0fc`, `crates/pg-parity-harness`) | harness run against real PostgreSQL; SKIP without a server |
| **D-QSP-VROW** | the PostgreSQL row as a register binding: one `borrow_all_present` check plus an issued selection, cells read in place and encoded only at the wire; chunk sized to L1 (plan `d-qsp-classview-quack-postgresql-parity-v1.md` § The virtual row) | In progress. Read: `LaneBinding::borrow_all_selected_present` (#2147). Lab gate `lance-graph-r2il/examples/vrow_ticket_states_pg_parity.rs`: zammad-rs `ticket_states` (146 rows, 70 positions, 7 repeats) = PostgreSQL 16.15; 5 lookups for 5 fields; local index, presence ignored FAIL, foreign frame, swapped coordinate refused. Real store: zammad-rs#95 (`TableSource`, `knowledge_base_categories`, 1025 rows): inner join, left join with NULLs, repeated and deleted-parent selections = PostgreSQL 16.15 in both layouts; a key with no live row has no position, a dead position is refused; 5 disables red. Gate MET for integer columns on the real store; text and booleans only on the lab source. Cube in and out: `lance-graph-xlog/examples/cube_pg_bijection.rs` (outbound 0 map lookups, inbound 1 per cell, round trip both ways); filtered join `roles.active AND permissions.active` = PostgreSQL 16.15 through `Cube::restrict`, a co-addressed bag restriction by a stored set (no gather; EXO-327, `entries/2026-12-04-cube-restrict-bag-semijoin-exo327.md`). OPEN: allocations, bytes copied, fold ns per chunk at 256–4096 positions; L1 chunking; wire encoding | wire cells = PostgreSQL on one zammad-rs table; 4 disables red (local index, foreign frame, presence ignored, swapped coordinate); checks per request, allocations per chunk, bytes copied, fold ns per chunk at 256–4096 positions |
| **D-QSP-M1** | two classes, contextual property projection, WHERE, one duplicate-preserving join, ordered result; no intermediate X × Y tuples (§4) | Queued (after D-QSP-H) | PostgreSQL parity through the harness; counting-allocator evidence bounded by result and prepared artifacts |
| **D-QSP-0 remainder, slices 1–2** | slice 1: scalar aggregates under SQL NULL (empty / all-NULL `SUM` is NULL, `COUNT(x)` vs `COUNT(*)`, MIN/MAX/AVG); slice 2: NULL operands (`x = NULL`, `IN`/`NOT IN` with NULL, K3 AND/OR/NOT over TRUE/FALSE/UNKNOWN) | Shipped: slice 1 #1675 (`a55fc67`), board correction #1680 (`b306516`), slice 2 #1682 (`da9b755`; CI 18/18 green on head `96e8010`) (EXO-50 claims `session_013z2e1YXkm6o6HNrDn5BPWA/026`, `/031`; `entries/2026-10-21-d-qsp-0-scalar-aggregates-null.md`). Slice 1: Quack `lower_sum` + `sum_finish` over existing terminals. Slice 2: no `Filter` change; a NULL operand is a lane alias with an all-clear validity plane under `sql_where`. MEASURED (lab, not CI): PostgreSQL 16.15 = Quack on 3600/3600 aggregate queries and on the TRUE and FALSE planes of 2000 × 200 NULL-operand expressions. Not shipped: column-to-column comparison (G4), `COALESCE`/`NULLIF`, nullable arithmetic, subquery `NOT IN` | `tests/sql_aggregate_null.rs` (4 disables red); `tests/sql_null_operand.rs` (11 tests, 4 disables red); `examples/qsp_agg_pg_parity.rs`, `examples/qsp_null_operand_pg_parity.rs` (both SKIP without a server; not run in CI) |
| **D-RFT-1** | typed composition: membership × role carriers over one slot coordinate; Distinct/Bag from the cardinality witness; NULL key matches nothing; XOR, seal mismatch, stale binding, bag overflow refused | Shipped, PROBE (#1681 `0f756b98`; follow-up #1685 merged (`3b723df1`): reads the register — Distinct = `Page::roles`, Bag = AND + popcount on the support, 12.4 µs for 600 users, dense int8 tile GEMM 57.5 µs; EXO-50 claim `session_01G22yT6htkcdyXsihxxXdrg/036`; `crates/dir-rmap-probe/src/compose.rs`; `entries/2026-10-21-d-rft-1-typed-composition.md`). r2il polyfill: `IntXor`, `ANY`, `ALL` + procedures. MEASURED: PostgreSQL 16.14 lane equal over 600 users × 64 roles, bag 1421 = `count(*)`, distinct 1374 = `count(DISTINCT)`; composition 310 µs vs the same plan in direct SIMD 14 µs. Correction #1686 merged (`d1b9c9d1`): `bool_or`/`bool_and` no longer read NULL as FALSE and `count_distinct_sorted` no longer counts NULL keys (review `GPT:gpt-ada-01/…-consolidated-review-01` item 2); cost breakdown #1688 (`0615b753`, entry `2026-10-21-d-rft-1-cost-breakdown.md`) | IAM diamond (Bag 2, Distinct 1); independent DFS oracle lane-equal; 7 compose + 5 r2il disables red |
| **D-RFT-2..5, D-LFA-0** | substitution, recursion, frontier, replay; flow census | PROPOSAL (`entries/2026-10-21-d-rft-d-lfa-0-assessment.md`) | per-row falsifiers in the entry; unclaimed |
| **D-LFA-1 / D-LFA-2** (amended 2026-10-21) | guarded-control verification of a Rubicon flow; integration with the existing drivers | PROPOSAL (plan amendment, `d-lfa-…-v1.md` § Amendment 2026-10-21; map `entries/2026-10-21-coresearch-plans-mapping-foresight.md`) | GKAT equivalence + separate no-commit-without-revision-and-MUL trace check; 3 disables; `GoTo`/`GoBack` refused; unclaimed |
| **D-GKAT-0** | GKAT fixture probe: G1 factoring, G2 nondeterminism refusal, G5 declared atom bound | Shipped, PROBE (#1676, merged `6d7442c4`; EXO-50 claim `session_01VncKoyG6JkpsoqhqTGTv3f/026`, RESULT `/028`; `crates/gkat-probe`; `entries/2026-10-21-d-gkat-0-probe.md`). TEST-PINNED: Rubicon reference ≡ optimized, both safe; CHECK-authorized flows equivalent and unsafe; ≤ 8 tests (256 atoms) else refused. K3 guards are a leaf plus a validity bit and never read the payload of a NULL, as Quack's `sql_where` (#1679) | 3 flow disables + 15 checker disables red; independent bounded oracle; not a production verifier |

## D-RU — D-RELALG-UNIFIED: JC/R statistics and Datalog sharing work through the contract set IR (2026-10-20)

Plan: `.claude/plans/d-relalg-unified-v1.md`. Decisions recorded there: ADMISSION = B, D-RA-2 = A. Acceptance for U1 and U2 is measured row traversals, materializations and total cost with the result set and version semantics unchanged; operator counts alone do not suffice.

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| **D-RU-0** | decisions: ADMISSION = B, D-RA-2 = A | DECIDED (operator, 2026-10-20) | — |
| **D-RU-1** | U1: JC statistical batch, distinct (selection, key, lane pair) triples over shared power-sum terminals | MEASURED (`crates/jc-batch-probe`; `entries/2026-10-20-u1-jc-batch.md`): 252 requests → 2 selection + 42 cross passes; at 1M rows 6.4× faster, 11.5× fewer rows traversed, 8.5× fewer values read, 126× fewer mask bytes; bit-identical to per-request; no R reference (R absent) | rows traversed and terminal passes below the per-request baseline; results bit-exact on integer lanes; overflow refused, not wrapped; R references |
| **D-RU-2** | U2: `let`-bound planes on the contract IR, immutable `Plane(i)`, versioned coordinates, no DAG inside a fold | MEASURED (`contract::set_program`, `relalg::program`; `entries/2026-10-21-u2-let-planes.md`): 16 queries sharing one conjunction at 1M rows: 3.1× faster, 14 vs 59 lane reads, 2 planes (250 kB) materialized, ≤ 2 scratch slots; answers equal recompute and a row oracle; other versions refused | rows traversed and planes materialized against recompute; width test ≤ 3 slots; answers and versions unchanged |
| **D-RU-3** | cross-rule CSE in crepe-plan-probe (256-rule benchmark, separate from the hop benchmark) | MEASURED (`crepe-plan-probe/src/cse.rs`, `examples/rule_cse.rs`; `entries/2026-10-21-u3-cross-rule-cse.md`): 256 rules, 90 % shared core, 200k centers: rows laid out 15.3 M → 6.2 M, prepare 1.78 s → 1.22 s; lets cut ops 512 → 283 but folds are ≤ 2.4 ms and `share` costs 7 ms; one table for all rules is slower than per-rule when nothing is shared, so tables are per group of rules sharing a side; answers equal crepe, ascent and the reference | answers == crepe and ascent; traversals and materializations measured |
| **D-RU-4** | co-addressed join operator over `JoinDomain` | FAILED GATE — speed (no-ms rule, `CLAUDE.md` P0); correctness MEASURED (`crepe-plan-probe/src/coaddressed.rs`, `examples/coaddressed.rs`; `entries/2026-10-21-u4-coaddressed-join.md`): per-side `Rel`s at query time over one unrestricted table, `GroupReduce Count` on each side's own slot lane, `And` of slot planes; answers equal the star path, the nested-loop reference and every arm; no program has a foreign hop (disable-verified). Every arm of the benchmark, the star path's included, ran in milliseconds; open: fold the per-side `Rel` into the projection terminal | parity with the star path; no position taken from another table's values |
| **D-RU-5** | Quack physical pins (dense vs sorted, materialize vs recompute) | Queued (after D-RU-3/4) | can-fire and can-stay-silent per pin |
| **D-RU-6** | recursion driver over BIND tiles (256-hop benchmark) | Queued/Lab (slot assignment must be argued as an attested frozen-codebook lookup under ADMISSION = B). Lab probe MEASURED (`crepe-plan-probe/examples/walk_tile.rs`, `entries/2026-10-21-d-ru-6-tile-walk-probe.md`): tuple sets equal ascent, crepe and walk_mask; execution gather-free; binding witness probe-local, so ADMISSION B is NOT demonstrated; count-only 1.0–9.3× slower than walk_mask, end to end 1.1–2.0× slower. Block-sparse arm C MEASURED (`examples/walk_sparse.rs`, `entries/2026-10-21-d-ru-6-sparse-compute.md`): faster than the dense tile path on every fixture (0.11–0.96× count-only); against walk_mask end to end it wins only on deep low-fan-out recursion (chain(230) 0.82×, chain(700) 0.59× UNCHECKED), is near parity on sparse graphs (1.03–1.07×) and loses on dense, cyclic, clustered and mixed-length graphs (1.20–2.43×). Arm A′ (walk_mask with a dirty-frontier skip, `examples/walk_dirty.rs`, `entries/2026-10-21-d-ru-6-dirty-frontier.md`) does not remove C's chain lead; the chain sweep (two runs, distinct fan-out, like-for-like timing) confines C's end-to-end win over A′ to unbranched chains of about 192 nodes or more (3–30 %); with fan-out 2 or 4 C loses end to end at most points. Recommendation: defer the codebook attestation | least fixpoint == datafrog; ≥ 200 iterations asserted; cycles terminate. Benchmark requirement (operator, 2026-10-21; refs D-RMAP-2 §5b, #1642): tuple materialization, count-only evaluation, memory growth, address binding and value-derived reads by origin reported separately; tuple-set equality with crepe and ascent wherever they run |
| **D-RU-7** | prefetch and staging of Arm B ranges | Queued (after D-RU-6 or a non-recursive multi-stage plan) | critical-path overlap measured; bytes read unchanged |
| **D-RU-8** | Wikidata- and SAP-shaped fixtures with completeness refusals | Queued (after D-RU-6/7) | `!R` refused under an incomplete scope |

## MORK / PathMap Schnellverschluss (2026-10-19)

Plan `mork-pathmap-schnellverschluss-v1.md`; entry `entries/2026-10-19-mork-pathmap-schnellverschluss.md`.

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| D-MPS-0 | source and type inventory; fork/upstream switch through Cargo `[patch]` | MEASURED | one `pathmap` package in the graph; 0 / 18 upstream files differ (PathMap / MORK stable branch) |
| D-MPS-1 | differential probe `crates/mork-pathmap-probe`: MORK (product-zipper, leapfrog) and PathMap zipper vs nested-loop oracle | MEASURED (probe; CI job `mork-pathmap-probe.yml`) | 8 + 1 tests in both builds; 4 disable runs red |
| D-MPS-2 | upstream MORK: PathMap as git/version dependency, not `../PathMap` | PROPOSAL | MORK git dep resolves without `[patch]` |
| D-MPS-3 | upstream MORK: `nightly` opt-in (fork `de9312e`) | PROPOSAL | upstream `main` builds on stable |
| D-MPS-4 | upstream MORK: no library-level `jemalloc` global allocator | PROPOSAL | consumer binary sets its own allocator |
| D-MPS-5 | upstream MORK: leapfrog join generic over a cursor provider + reindex hook | PROPOSAL | MORK corpus unchanged on `PathMap<()>` |
| D-MPS-6 | Lance-owned PathMap-trait cursor over a sealed `RelationOrder` | BLOCKED (`RelationOrder` not built) | no copy, or the copy stated |
| D-MPS-7 | licence: no MORK source vendored until a licence is declared (#148 unmerged) | OPEN (intent stated, clearance incomplete): MIT intent stated by the maintainer (Adam-Vandervorst, trueagi-io/MORK issue #2, 2025-05-21: "Yes! It's now under MIT."); formal repository-level clearance incomplete: PR #148 "Add MIT License and Cargo manifest metadata" proposed 2026-08-20, still open when observed 2026-10-19. PathMap already advertises MIT Scope (operator, 2026-10-20): the gate covers using MORK code — vendoring, redistributing or translating its source. An independent implementation, written from documented behaviour and checked against our own tests and oracles, is not blocked by it; "openmork" was named as a further option (not located by this session, URL needed). The Schnellverschluss is the design answer to this gate (operator, 2026-10-20: "That's why we implemented it with Schnellverschluss"): MORK is fetched, never vendored; nothing outside `boundary.rs` names it; deleting it is one `Index` variant, two helpers and one `Cargo.toml` line (§3 removal test); and the native arm (D-MPS-8) answers the same join without MORK code. | probe vendors nothing; vendoring waits for #148 or an equivalent LICENSE file in MORK |
| D-MPS-9 | MORK `Space` verbs (`add_sexpr`/`remove_sexpr`/`query_multi`/`transform_multi_multi`/`dump_sexpr`) as the standard API, answered by our folding; MORK as the differential oracle behind the Schnellverschluss; first scope fixed-arity shared-variable patterns, other shapes refused by name (`mork-pathmap-schnellverschluss-v1.md` §7c) | MEASURED (lab) for `query_multi` only, 2026-10-22; other verbs Queued | `entries/2026-10-22-d-mps-9-mork-oracle.md`: 6 fixtures MORK set == reference, match count == reference over distinct facts, 3 disable runs red; flatten-nested disable not expressible (native has no nested facts) |

## Plan links for #1601–#1617 (2026-10-20)

Entry `entries/2026-10-20-prs-1601-1617-plan-links.md`. Each docs or data artifact now names its owning plan, and each owning plan lists it.

| Item | Scope | Status | Evidence |
|---|---|---|---|
| — | arXiv HGR / superposition notes (#1601) → D-HOLO plans; Cartesian self-model and Moore notes (#1602) → H14c, ce64-hypothesis-layers | LINKED | back-link under each title; `Connected sources` section in each plan |
| — | language LEGO (#1603), qualia anchors (#1607, #1608), GASM and semantic-map bookmarks (#1611) → `ce64-grammar-wiring-v1` | LINKED | as above |
| — | 34 recipes (#1609) → `alpha-channel-rung-overlay-v1`, `thought-git-api-v1`; Hegel / Leibniz / dialectics notes (#1610, #1611) → `dialectic-engine-v1` | LINKED | as above |
| — | Hyperon (#1611) → `metta-datalog-assimilation-v1`; SMASH → H14d; distributed WCOJ → H14c; decorative CoT → `octopus-causal-cot-audit-v1`; meta-uncertainty → `jc-sbi-counterfactual-integration-v1` | LINKED | as above |
| — | ACT-R crate (#1615) → D-JCSBI-3; `graph_hop.rs` (#1616) doc names `.claude/board/ISSUES.md` | LINKED | no plan owns the crate itself (open) |

## Post-merge recovery for #1601–#1617 (2026-10-19)

These PRs merged with no board rows. Every row below is a PROPOSAL (documents and fixtures) unless it says otherwise. Entry: `entries/2026-10-19-post-merge-recovery-1601-1617.md` (review-thread reconciliation).

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| **ACT-R crate** (#1615) | `crates/lance-graph-act-r` (renamed from `lance-graph-actr`): deterministic ACT-R production arbitration over externally evaluated candidates; never executes effects | SHIPPED as experimental crate (standalone, excluded, own CI job `act-r.yml`) | `Refusal::StaleCandidate` on any candidate evaluated at another snapshot; 10 tests, guard disable-verified (3 red) |
| **graph_hop quarantine** (#1616) | `lance-graph-mask-risc::graph_hop::OutgoingHop` (two `MaskOp::Gather` + `ScatterOrU32`) | BLOCKED — compiled only under the off-by-default `quarantined-gather-hop` feature | default build: `compile_fail` doctest proves `OutgoingHop` unreachable (disable-verified); `ISS-GATHER-HOP-1616` |
| D-RMAP-1 | implicit RelationshipMap and focus-relative registers (`d-rmap-implicit-relationship-register-v1.md`) | PROPOSAL (superseded on ownership by D-RMAP-1A) | falsifier matrix F0–F10 in the plan |
| D-RMAP-1A | separate map tables, borrowed projections, thought-selected palettes (`d-rmap-separate-tables-thought-palettes-v1.md`) | PROPOSAL; generation witnesses corrected 2026-10-19 (§6a) | refusal on map regeneration, palette-slot reassignment, focus-slot reuse, incarnation reuse, stale tile, cross-tenant change |
| D-RMAP-1A-V | versioning crosswalk: map/palette/binding generations derived from D-TGA `ThoughtCommitId` + #1605 `DurableRef`; focus generation and index seal retained (`d-rmap-separate-tables-thought-palettes-v1.md` §7) | PROPOSED; no code, no type; falsifiers specified, none run | X1–X9 in §7.4 (cross-dataset, compaction, palette ABA, slot reuse, uncommitted change, rebase, authorization, squash+replay, deletion/DRed) |
| D-RMAP-1A-P | focus-bound RelationshipMap probe over existing sorted/trie indexes: CSR, 256×256 tile via mask-risc, incremental rebind, thought deltas, place masks, postings (`d-rmap-separate-tables-thought-palettes-v1.md` §8; `crates/mork-pathmap-probe/src/rmap.rs`) | MEASURED, probe only; nothing adopted | 12 tests vs scan oracle; 11 guards disable-verified; break-even 76/11/1.8 reuses (sparse d2 / d8 / dense) |
| D-RST-0 | stored relations × Quack × petgraph: architecture and phased plan (`relstore-quack-petgraph-traversal-v1.md`) | LAB EXPLORATION, not admitted to production (operator, 2026-10-20); documentation only; reframed 2026-10-20 around relational geometry and amortization (petgraph optional, tile GEMM a consumer of prepared layouts) | operator decision B; admissions A1–A6, blockers B1–B3 listed in §8 |
| D-RST-1 | `DurableRef` / `ThoughtCommitId` contract types, never-reused rule (coordinated with D-CPG CPG-00) | LAB ONLY, not admitted to production; Queued | reuse test; no duplicate with CPG-00 |
| D-RST-2 | `RelationshipMapStore` skeleton: catalog, facts through the cycle seal, sorted permutation, `LayoutSeal`, domain as a relation, `impl Registrar` | LAB ONLY, not admitted to production; Queued | F4 refusals (reseal, domain ABA, compaction, scope, dirty, deletion) |
| D-RST-3 | petgraph `RelView` over a borrowed, version-pinned pattern-CSR view in a new fork experiment (brought forward; isolated probe with temporary ownership) | OPTIONAL / DEFERRED / MEASUREMENT-GATED (operator, 2026-10-20); experiment AdaWorldAPI/petgraph#4 kept as evidence, not extended | then-F1 (now F-PG) met: unmodified `Bfs`/`Dfs` equal a `DiGraph` oracle; view borrows the prepared buffers (pointer check), 0 allocations to build or walk; Quack one-hop reads the same `dst` buffer at the same version, one prepare; 7 disable runs red |
| D-RST-4 | layouts in the store: base indexes at seal time, specialized layouts on demand; pattern-only `u32` CSR/CSC on BlasGraph storage types, bitmap row blocks through mask-risc, join table; capability table | LAB ONLY, not admitted to production; Queued (production reads wait on A1; layouts from D-RST-9) | F2: four front ends (Quack, Cypher, Gremlin adapter, RelAlg/Datalog), one `RelationVersion`, identical set and bag answers |
| D-RST-5 | derived relations: `materialize`, multiplicity, provenance, dependencies, invalidation, DRed | LAB ONLY, not admitted to production; Queued | F4 deletion, F5 set/bag/path |
| D-RST-6 | typed traversal vocabulary; multi-hop within a focus through stored intermediates | LAB ONLY, not admitted to production; Queued (A1) | F3: no `Gather`/`ScatterOrU32` in any program; `NonFunctionalChain` lifted only in focus |
| D-RST-7 | triangle and amortization | LAB ONLY, not admitted to production; Queued | F6 (existence/count/enumeration, sparse/dense/skewed), F7 measured crossovers, F8 four-path amortization (A native iterator, B compiled sparse, C bit tiles, D GEMM via existing probe kernels) |
| D-RST-8 | multi-hop over a large domain | BLOCKED on admission A2 | — |
| D-RST-9 | native borrowed relation views without petgraph: n-ary sorted permutations as ranges, pattern CSR/CSC as the binary case, stable fact ids, version pin, not `Copy`; starts from the planner's `AdjacencyStore`/`AdjacencyBatch` | LAB ONLY, not admitted to production; Queued (critical path, first) | F1: oracle equality, zero copies, compaction-stable ids, stale and out-of-domain refusals |
| D-RPR-0 | recursive perspective rebinding: architectural distillation (`recursive-perspective-rebinding-v1.md`) | LAB ONLY, not admitted to production; PROPOSED; documentation only | claims graded IMPLEMENTED / MEASURED / PROBE / PROPOSED / OPEN against origin/main |
| D-RPR-1 | recursive question-chain probe over one corpus: escapes seed the next angle (H1), `rebind` vs full prepare vs no frame vs MORK oracle | LAB ONLY; not authorized (waits on admission A1 and an operator go) | exact parity; named refusal per failure case; marginal cost per angle with its crossover; sub-cases 1a–1f, anti-vacuity, oracles, disable protocol and refusal axes in plan §11 (folded from #1624); draft chain probe banked in `.claude/harvest/d-rpr-1-chain-probe-draft/` (5/6 green; superseded); handoff restored in-crate as a lab demonstration, 8/8 green, per-transition costs in plan §11.10 (escape-driven lookups 360 seeks vs 3 840 full; direct arm cheaper per pass, repaid after ~85 re-asks) — not D-RPR-1 as written, no admission claimed |
| D-RPR-2 | premise revision with selective retraction | BLOCKED on D-TGA-3 (per-derived-cell provenance) | stale-premise refusal only, until then |
| D-RPR-3 | MeTTa-facing parity of a chain's answers | BLOCKED on D-ASM-4 (not authorized) | — |
| D-MPS-8 | native join over a versioned relationship table: R and S laid out by `y` slot, leapfrog intersection as one mask-risc `And`, per-side generations and reseal, per-thought filter planes (`mork-pathmap-schnellverschluss-v1.md` §7b; `crates/mork-pathmap-probe/src/join.rs`) | MEASURED, probe only; not admitted (D-RMAP-1 BIND membrane review) | 8 join tests + native arms in the differential suite vs the oracle; 7 guards disable-verified; cyclic bodies open |
| D-RMAP-2 | context-declaration reuse and GraphBLAS/BF16 tile probe (`d-rmap-2-context-tile-algebra-probe-v1.md`) | LAB ONLY, not admitted to production; PARTIAL: §5a MEASURED on the polyfill tier and on the AMX tile tier (§5a-AMX); `VDPBF16PS`-only tier and GraphBLAS arm not run | arms 1–5 in the plan; 297× (D-GTM-0j) is not evidence |
| D-RMAP-DIR-1 | dir-sim membership: A (View) vs D (crepe oracle) vs B (bidirectional CSR) vs B+ (compiled closure rows + roles by ordinal) vs F (256-slot focus over B+) (`d-rmap-dir-1-membership-closure-focus-v1.md`; `crates/dir-rmap-probe`, CI `dir-rmap-probe.yml`) | MEASURED, lab only; nothing admitted, no production file changed | 5 tests: every arm = A = D on every user/group/chain; 7 guards disable-verified red, 1 shown redundant; B removes A's per-call full scan (W2 ~4,000×), B+ adds 2–3× (groups) and 12–15× (roles), F ≤ 2× only for ≤ 64 focus groups after ~1,000 reuses, none near 256. **Round 2 (§9):** 11 tests; F per chain, refuses incomplete answers; projection through down rows moves F's break-even to 2–100 reuses; F 2–5× warm / ~2× cold while the question masks fit L1, its gain growing with group count (2.9× at 1.5k groups → 5.5× at 11k); slower than B+ once ~4,300 conjunction masks exceed L1; rebuilding per question never pays; not promoted |
| D-RMAP-DIR-2 | B built in `Snapshot::build` from the lanes; B+ closure as a lazily compiled, version-witnessed cache behind the existing `View` methods; F not proposed | PROPOSED; not authorized; waits on `ISS-ADMISSION-PREP-BINDING` (hot path reads rows at a user's direct-group values) | dir-sim tests + D-RMAP-DIR-1 oracle as the equivalence gate |
| D-SRAM-0 | inventory Soufflé AST/ast2ram/RAM passes against D-ASM/D-RA/D-TGA owners | Queued | evidence per mapped pass; no code imported |
| D-SRAM-1 | bound AST → RAM-like schedule for pure conjunctive selection | Queued | same answers and read sets on hand-built fixtures; unsupported ops typed-refused |
| D-SRAM-2 | cold optimizer rewrites (SCC/strata, magic sets, ordering, dedup) | Queued (research until D-ASM AST placement and D-RA-2); lab spike measured 2026-10-20, `entries/2026-10-20-crepe-rule-optimizer-spike.md`, not authorization | optimized == unoptimized == oracle; rewrite off removes only the plan shape; disabling a semantic guard fails |
| D-SRAM-3 | co-addressed physical selection, R2IL `Program` reproducibility | Queued | P1/P2 == scalar reference; P3 refuses; no foreign gather |
| **D-SRAM-4** | recursive region scheduling | **BLOCKED** — its target (D-RA-4's d′ driver) is a banned gather; no lawful driver exists | waits for a co-addressed recursion design |
| D-SRAM-5 | speculative-thought liveness over 0+63 slots | Queued (after D-TGA-1/3) | exhaustion refused; no tombstoned branch reused before receipt |
| D-SRAM-6 | candidate resolution + Git porcelain under pinned horizon | Queued (after D-TGA-1/3, #1605 gates) | deleted support removes only dependent proofs |
| D-SRAM-7 | chunk promotion as compile optimization | Queued (after correctness gates) | unfold from cold source + receipts; no confidence inflation |
| D-JCR-0 | freeze JC + Quack/Mask-RISC type inventory for R calls | Queued | executable call-to-owner map |
| D-JCR-1 | typed `StatisticalRequest` (no parser) | Queued | valid and invalid requests constructed; total-input and per-group row limits both validated |
| D-JCR-2 | correlation over CrossPowerSums via resident masks | Queued | == materialized-vector Pearson |
| D-JCR-3 | one-way ANOVA / eta² / simple OLS over PowerSums | Queued | parity to JC slice methods |
| D-JCR-4 | whitelisted R-style formula parser | Queued | arbitrary evaluation refused |
| D-JCR-5 | external R parity harness (reference only) | Queued | differential vs base `stats` |
| D-JCR-6 | optional R package / native ABI | Queued | no R runtime dependency in `jc` |
| D-JCR-7 | SoA-handle mode and wider lanes | Queued (after substrate gates) | no duplicate evaluator |
| D-JCR-8 | research consumers / notebooks | Queued | reproducible with witnessed datasets |
| — | weak-dependence calibration API | OPEN (GAP) | `jc::jirak` has only `prove()`; nothing to call yet |
| D-JCSBI-0 | SBI source/API inventory | Queued | actual methods listed |
| D-JCSBI-1 | cold `SimulationSpec`/`SBIRequest`/`SBIReport` contracts | Queued | refusal matrix |
| D-JCSBI-2 | exact discrete posterior fixture, log-domain normalization | Queued | zero support refuses; underflow-prone finite weights normalize (SB-02a/b) |
| D-JCSBI-3 | bounded ABC rejection | Queued | coverage / recovery on held-out data |
| D-JCSBI-4 | SBC + posterior predictive diagnostics | Queued | uniform ranks under the correct generator |
| D-JCSBI-5 | DisMech cut replay harness (not SCM) | Queued | same replay source both arms |
| D-JCSBI-6 | ABC-SMC if earlier probes justify | Queued | ESS / held-out stability |
| D-JCSBI-7 | EIG over permitted designs | Queued | design-relative nonidentifiability (plan §148) |
| D-JCSBI-8 | R-style typed SBI adapter | Queued | no arbitrary R evaluation |
| D-JCSBI-9 | ndarray SIMD candidate audit | Queued | multi-consumer insufficiency proof |
| CPG-0 | confirm Lance 13 / LanceDB 0.40 branch, tag and row-lineage API in the integrated workspace | Queued | reuses H14c-5 row-identity measurement; no repeat probe |
| CPG-1..6 | causal pickaxe: DurableRef adapter, resident history, Pickaxe read plan, counterfactual replay, porcelain | Queued (design only; `causal-pickaxe-resident-git-lance13-temporal-v1.md` §7) | fixtures CPG-00..25 |
| VSC-0 | versioned semantic candidates RFC + fixture oracle (#1604, #1606) | SHIPPED as docs + Python reference oracle (`semantic-ring-oracle.yml`) | C-01/C-02 and negative controls; `Rejected` outcome added 2026-10-19 |
| VSC-1..5 | candidate proposals, thought carriers, rebase/land, RelAlg → R2IL, 64-perspective benchmark | Queued | RFC §7 table |
| — | language LEGO grammar → query RFC (#1603), Cartesian self-model (#1602), 34 recipes (#1609), arXiv extracts (#1601, #1610, #1611), qualia archives (#1607, #1608) | docs / data only | no D-ids; qualia verifiers run in `qualia-verify.yml` |

## D-CGW — CE64 grammar wiring: every upper-half field of a parsed triple from its source (2026-10-16)

Plan: `.claude/plans/ce64-grammar-wiring-v1.md`. Entry: `entries/2026-10-16-grammar-coordinates-annotation-wiring.md` §7–§11. Related: D-SMD-2 (grammar topology from Haspelmath maps), D-SAG-CF-1 (counterfactual contract), D-LXC-29 (8 rails), EW64 OD-5.

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| **D-CGW-0** | `deepnsm-v2::wire`: CE64 0..63 from named sources; Gadamer gate before counting; W = Markov arc in `WitnessTable<64>`; activation = update-caused frequency change; 43..45 = Haspelmath function; Antecedent / TEKAMOLO / Quorum / Contradiction loci; qualia register; `wired_reasoning_probe` | Shipped (#1591). The W, activation and 43..45 readings in this row are superseded: W = thought layer and 46..49 = activation i4 (D-HL-1, 2026-10-17), 43..45 = orientation (D-CGW-1, #1594) | 229 tests; probe 741 rows, 5 rules, 0 violations; disable runs red per entry §7–§11 |
| **D-CGW-1** | one global meaning per CE64 field, held in the `causal-edge` contract (no per-tenant readings; superseded the same day); amend 43..45 to orientation with all triad readers migrated | Shipped (#1594, `8f50cd9e`): `causal_edge::Orientation` on 43..45, `pack`/`pack_v2` take it, the S/P/O triad removed (no production writer), Moore `lift_ce64` refuses an oriented edge; entry `2026-10-16-d-cgw-1-orientation-contract.md`. 46..49 (D-CGW-9) and 50..52 still open | one code table shared by accessor, writer and readers; field isolation 43..49. **Gate:** wire edges stay in the probe until this lands |
| **D-CGW-2** | frequency-ranked default reading (COCA, DeReKo) + antecedent-tested promotion of the alternative (relative pronoun) with agreement | Queued | `der Mann, der …` promoted; `der Mann gab der Frau …` silent; English `that` promoted without a COCA Rel tag |
| **D-CGW-3** | case morphology decides argument order in the parser (`Den Hund biss der Mann`) | Queued | OVS flips, SVO unchanged, syncretic case unresolved; UD German GSD dev measured |
| **D-CGW-4** | counterfactual lanes: an acceptable docket (`IncreaseEligible` ∧ `Necessary`) lands the W5 counterfactual in W0 via `advance_on_revision` → `Commit`; certification untouched, `Causes` stays `PO`-only | Shipped 2026-12-18 | `Measured::revision_verdict`; test `d_cgw4_the_measured_docket_routes_the_rubicon_word` + 2 disable runs |
| **D-CGW-5** | concessive markers as gate resistance and refuted implication | Queued | marked vs unmarked contest |
| **D-CGW-6** | witness arcs across 63-row cohorts (196/741 probe rows broke) | Queued | arc walk across cohorts; `arc_breaks` 0 for the fixture |
| **D-CGW-7** | loci 24 → 32 × i4 over the full 16-byte lane | Queued | envelope audit; field isolation over 32 slots |
| **D-CGW-8** | S/P/O identity as 8 × u8:u8 rails beside the u8 palette | Queued | decision: palette stays in 0..23 |
| **D-CGW-9** | 46..49 stays the ISA inference mantissa (law); activation moves out of the edge until the contract gives it a field | SUPERSEDED 2026-10-17 by D-HL-1 O1: 46..49 = activation i4; the opcode reading in `isa.rs` moves behind a declared legacy reading (ISA-LEGACY, ledger (d)) | every wire edge decodes through the mantissa decoder as the inference it states |
| **D-CGW-10** | `ce64-semantic-upper-half.md`: the grammar reading of 43..45 declared beside the triad | Queued | doc only |
| **D-CGW-11** | Judicantis and multifunctional forms without a lane: measure before adding context rules | Queued | measurement on a corpus with attested forms |
| **D-CGW-12** | word → qualia index source (WordNet × Jina) | Deferred (operator) | — |
| **D-CGW-13** | all oracles (Java OpenNARS, ONA, MeTTa, OpenCog, MORK) read out on the same CE64 fields | Queued | D-ORACLE readout |
| **D-CGW-14** | OpenPSI modulators as a qualia device profile into the #1571 PCS (demands stay goals) | Queued — approved 2026-10-16: modulators only | — |

## D-ARG — AriGraph onto addresses: strings prohibited → codebook labels → basins → SPOFC (2026-10-16)

Order decided 2026-10-16; each step blocks the next. Finding: synergy map since #1579 (AriGraph keys `entity_index` / `spatial_edges` by `String` and turns a label's FNV hash into an identity via `label_fp`; no `NodeGuid`, HHTL or CE64 anywhere in it).

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| **D-ARG-1** | strings prohibited: no `String` as a key or address in AriGraph (`EntityVocab`, `TripletGraph::entity_index`, `spatial_edges`, `label_fp` hash-as-identity) | Queued — decided 2026-10-16 | a test fails if any AriGraph key or address type holds a `String`; text survives only as a label view |
| **D-ARG-2** | codebook labels: every entity, relation and place resolves once through the label codebook to an id; parsing goes through the codebook | Queued (after D-ARG-1) | same graph built from text and from ids is equal; an unknown label is refused, never hashed |
| **D-ARG-3** | basins: `EpisodicBasins` keyed by codebook ids, rows given NodeGuid addresses through `deepnsm-v2` `promote::key_at`, real Cam96 `self_code` instead of rung-0 zeros | Queued (after D-ARG-2) | every basin row has a V3 key (V1 refused); `self_code` non-zero and reproducible from its members |
| **D-ARG-4** | SPOFC: AriGraph facts written as CE64 S/P/O (0..23, palette indices under the row's classid) plus F/C (24..39) from the basins | Queued (after D-ARG-3 and D-CGW-1) | facts decode back to the same S/P/O ids and F/C; no field outside 0..39 is written by this step |

## Catch-up (2026-10-16) — D-ids named by merged PRs that had no row

Found by the PR-arc catch-up over #1388–#1588. HubSPO-rs D-ids (D-IAM-2, D-IAM-3, D-QRY-1) belong to that repo's board; D-K16 and D-V3M were renamed in their own PRs (to D-KEY16, D-HPR).

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| **D-CMR-RESET** | move the glove-parity method layer to `backup/session-011BMJ-2026-10-12` (second algebra beside the folds) | Shipped (#1524; docs #1532) | parent of D-CMR; entry `2026-10-12-session-reset-inventory.md` |
| **D-FLOW-COG** | flow/cog convergence: ONA truth via R2IL `FoldDialect`, two Rubicon lineages, ownership and anti-duplication tests, milestones F0–F6 (`docs/architecture/FLOW_COG_RUBICON_ONA_CONVERGENCE.md`) | Proposal (docs only, #1543); nothing built | its own anti-duplication tests; a separate code PR per milestone |
| **D-SMD-0** | audit: source inventory with line ranges and a mismatch ledger (12×12 tables, Morton/HHTL, Moore, ClassView/WideFieldMask/HotPlug, R2IL, OGAR DO path, CE64) | Queued (#1545 plan) | no implementation before the audit is reviewed |
| **D-SMD-1** | isolated scalar Morton reference harness (XY prefix vectors, nibble MSB→LSB coarsening) | Queued | known prefix vectors |
| **D-SMD-2** | grammar topology from Haspelmath maps; functions labelled apart from word forms | Queued | held-out grammar regions |
| **D-SMD-3** | geometric semantic pressure: schedulers at equal candidate budget (FIFO, Moore, Shannon, EIG) | Queued | equal-budget comparison |
| **D-SMD-4** | versioned `QualiaReading` with operational, externally testable signals | Queued | qualia ablations; no reading of CE64 bits as these axes |
| **D-SMD-5** | ClassView → masked DO: only the missing adapters, after the audit | Queued | gated on D-SMD-0 |
| **D-SMD-6** | assimilation and resonance falsifiers (held-out language; counterexample languages not merged) | Queued | plan §Phase 6 |
| **D-V3-CLASSVIEW-NODRIFT-0** | comments and hand-written shifts follow the canon-high classid layout (`classid_canon`, `compose_classid`) | Partly shipped (#1430, docs + two shifts + one test, no behaviour change) | falsifier: Bardioc-rs #5 |

## D-QMB — multi-table bind for Quack (2026-10-16)

Plan: `.claude/plans/quack-multitable-bind-v1.md`. Shared by D-ASM-1/11 and SAP joins.

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| **D-QMB-0** | **⛔ VIOLATION — GATHER. DO NOT BUILD. CORRECT: D-HOLO-H14c / H14d.** tests first: two-table draft == expert query + slot layout; binder call count; nested-loop oracle incl. dangling and deleted targets | Queued (not authorized) | disable: drop the live `Semijoin` → deleted target kept (red); skip slot dedup (red) |
| **D-QMB-1** | **⛔ VIOLATION — GATHER. DO NOT BUILD. CORRECT: D-HOLO-H14c / H14d.** `Binder::addresses` (default), `Draft::via`, `Bound`, `bind_joined`, `BindError::{NotAnAddress, Unsupported}` | Queued (not authorized) | the four existing `Binder` implementers compile unchanged |
| **D-QMB-2** | **⛔ VIOLATION — GATHER. DO NOT BUILD. CORRECT: D-HOLO-H14c / H14d.** SAP: CATS hours through a functional employee assignment | Queued (not authorized) | answer == the SAP fixture's expected rows |
| **D-QMB-3** | **⛔ VIOLATION — GATHER. DO NOT BUILD. CORRECT: D-HOLO-H14c / H14d.** MeTTa: two-atom acyclic body through `via` | Queued (not authorized) | answer == datafrog SET |
| **D-QMB-4** | **⛔ VIOLATION — GATHER. DO NOT BUILD. CORRECT: D-HOLO-H14c / H14d.** nested `via` chains in one program | Queued (not authorized) | check the #1521/#1522 withdrawal first |
| **D-QMB-5** | **⛔ VIOLATION — GATHER. DO NOT BUILD. CORRECT: D-HOLO-H14c / H14d.** cyclic bodies and n:m relations | Queued (gated on the council-p7 predicates) | answer == datafrog SET on F2/F3a/F3b/F4 |

## D-WAL — `LanceCycleWriter` vs the lancedb 0.40 MemWAL write path (2026-10-14)

Plan: `.claude/plans/wal-shootout-v1.md`. Feeds D-LNC-7; decides nothing.

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| **D-WAL-1** | V1 SIGKILL atomicity, V2 acknowledged ⇒ durable, V3 idempotent resubmit, V4 read horizon; both arms | Measured (§2a): V1–V3 hold on both arms; M's acknowledged writes are invisible to other readers until a flush or a writer replay | no partial cycle, sweep brackets the boundary; no acknowledged cycle lost after the replay read; V3/V4 behaviour recorded |
| **D-WAL-2** | commit p50/p99 and ns/row at N = 64 / 1,024 / 8,192; disk, files, versions/generations, full-scan latency after 200 cycles | Measured (§3a): M waits for the WAL ticker (~95 ms at the 100 ms default); at 10 ms faster than L from N = 1,024; M holds ~2× the bytes and its scan grows without compaction | numbers with tier; no threshold |
| **D-WAL-3** | 60-minute soak per arm, CSV every 30 s | Measured, truncated at 27.5 min / 1,649 cycles by a container restart (§4a): M commit p50 flat 2.0–2.8 ms, L 5.8 → ~10.5 ms; M disk 1.57× L (WAL kept after each flush); both scans linear in rows; L RSS 95 → 762 MiB unexplained | drift, growth and RSS reported |
| **D-WAL-4** | where L's resident memory goes | Measured: every Lance commit caches a full manifest clone per version (lance 13 `record_successful_commit`); append-only adds one fragment per version, so the cache grows as V²/2 to its 1 GiB default. 1,600 versions: default session 628 MiB cache / 570 MiB RSS, 8 MiB-capped session 7.8 MiB / 52 MiB | `examples/wal_rss_probe.rs`, default vs capped arm in separate processes |
| **D-WAL-5** | cap the writer's Lance session | Done: open and both Create writes use a session with an 8 MiB metadata cache. 400 commits: 42.6 MB uncapped, under 8 MiB capped; reopen path covered (127 MB uncapped at 800) | `session_cache_stays_under_the_cap_over_many_commits`; disables on the Create write and on open each turn it red |
| **D-WAL-6** | version clock: a point of view as one row range | Done: `contract::temporal_pov::VersionClock`; v4 4.2 ns per `rows_at` vs 127 µs per-row scan at 400k rows | row-version oracle over 200 versions with gaps; disables (gap fill, start offset, base guard) each turn it red. Wired into `LanceCycleWriter` 2026-10-15: seeded at the head on open from the manifest's physical row counts, recorded after every commit; deleted rows keep their positions; four tests against storage, three disables red. Reader wiring open |
| **D-WAL-7** | `temporal.rs` without row copies | Done: `deinterlace_indices`, `local_trajectories_indices`, `local_trajectory_indices_of`; copying forms keep their signatures as wrappers | clone counter at 0 for the index form; removing the sort turns the two ordering tests red |

## D-ASM — MeTTa/PeTTa atoms assimilated into the Datalog-AST · NAL · R2IL · ONA-shaped substrate (2026-10-15)

Plan: `.claude/plans/metta-datalog-assimilation-v1.md`. Umbrella over D-MTP-2/3/5/6, D-RA-3/4, D-NALP-4/5/7 (cited, not copied).
Council 2026-10-16: `metta-datalog-assimilation-v1-council-v3.md` is the ratified spec for D-ASM-1..4 (gates G1–G9 there).

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| **D-ASM-0** | Plan + inventory (`.claude/research/2026-10-15-nars-metta-ce64-mapping-inventory.md`) | Done 2026-10-15 | — |
| **D-ASM-1** | Binder: `(functor, arity)` class + NEW u16 label codebook (`metta::codebook`, mints at `add` only); atoms → addresses once; non-row atoms ROUTED to the inner `GroundingSpace`, counted by kind; reserved `evidence` lane | Queued (not authorized; spec ratified 2026-10-16) | council G1: same address twice; no `String` reachable from row/Program/Query; `CodebookFull` can-fire at 65,535 |
| **D-ASM-2** | Existence half of the body as quack `Filter::{Semijoin, EqU32Via}` + range (D-MTP-1 shape); `metta::datalog` values lower to quack `Query` (not relalg) | Queued (not authorized; spec ratified 2026-10-16) | council G2/G2b/G3/G4/G4b: pairs == datafrog as a bag 10²..10⁶ incl. non-functional; 4 disable runs; `Program` byte-identical to `join_probe` on the functional fixture |
| **D-ASM-3** | Bag = keyed count `GroupReduce{Count}` (`Local` / same-table `Pair`); one named exit `materialize_bindings`; cross-table projections refused | Queued (not authorized; spec ratified 2026-10-16) | council G5: purpose-built bag fixture multiset == Hyperon; `b4` is the ROUTING fixture (100 % inner space); dedup arm (`CountKeyRunsU32`) fails it |
| **D-ASM-4** | `LanceSpace` (= D-MTP-2) named space with inner `GroundingSpace`, two-category answers, batch flush; Hyperon · PeTTa · LanceSpace harness | Queued (not authorized; spec ratified 2026-10-16) | council G6: 26-script baseline MEASURED first (`hyperon-probe/golden` is absent); every answer == Hyperon per category or a named refusal; sides disjoint |
| **D-ASM-5** | Interned frame-side term table with ONA `Term_*` parity; 16-byte row reference; strided subterm match (council v3 struck the per-row 64 × u8 tenant) | Queued (not authorized) | byte-identical hash/extraction; > 64 atoms refused; LAYOUT-CLEAN |
| **D-ASM-6** | Rule catalogue as data (ONA `R1/R2`, OpenNARS tables) with truth label + engine order tag; `Narsese.rs` front end | Queued (not authorized) | each rule re-emits its source line; order tag proven on both engines |
| **D-ASM-7** | Mining seam (`lance-graph-cog` driver tier) — separate plan | Reserved | — |
| **D-ASM-1b** | Atomese text front end into the D-ASM-1 binder: `(Type "name" …)` s-expressions → addresses once, names → label codebook; the address must equal the content-derived atom address planned in `AdaWorldAPI/atomspace-lance` | Queued (not authorized) | round trip: our parse == the upstream s-expression decoder's atom set on the same file (oracle run outside the workspace); no `String` reachable from a row |
| **D-ASM-8** | `learn`-shaped measures (marginals, MI/PMI, cosine, Jaccard) as a reading of pair counts in `lance-graph-arm-discovery`; counts from D-ASM-3, never a loop; no `lance-graph-learn` crate (entry `2026-10-16-asm-accepted-proposals.md`) | Queued (not authorized; gated on D-ASM-3) | measures == an oracle run of upstream `learn` on one corpus; `(opencog matrix)` definitions sourced first |
| **D-ASM-9** | `lance-graph-das` attention-broker probe: `w = edge.count / node.count`, rent, spread over the D-ASM-2 hop | Queued (not authorized; gated on D-ASM-2; crate not created) | attention values == DAS broker on one fixture; crate created only when the probe runs |
| **D-ASM-10** | MORK as fourth oracle (Hyperon · PeTTa · datafrog · MORK), built as a separate binary outside the workspace, results only | Queued (not authorized) | MORK answers recorded beside the other three, divergences recorded, never averaged |
| **D-ASM-11** | **⛔ VIOLATION — GATHER. DO NOT BUILD. CORRECT: D-HOLO-H14c / H14d.** Leapfrog probe on a cyclic 3-way join, split into Q-E (exact existence mask where the semijoin chain over-approximates) and Q-A (binding enumeration emitting keyed counts, D-ASM-3's missing carrier), written from the paper (Veldhuizen, *Leapfrog Triejoin*, arXiv 1210.0481v5, ICDT '14); the zipper shape is the probe's question, not a premise — arm A: leapfrog triejoin over the existing sealed ordered lanes, with aperture depth as `open`/`up` and a galloping `seek` from the cursor (the paper's amortized O(1 + log(N/m)); today's `bound_aperture` is a fresh `partition_point`); cleanest, already integrated; arm B: leapfrog triejoin over a prefix-shared trie zipper (PathMap-like), studied as prior art to learn from (worst-case optimal on cyclic joins, which a semijoin chain is not); the arm that wins on cost per element and integration is adopted, and what B teaches (variable order, prefix sharing, seek pattern) is carried into A either way | Queued (not authorized; gated on D-ASM-2). 2026-10-16: arm B is a lanewise span fold over the WordNet DN lanes (each `is_a` level an ordered lane, seek = span), gated on range-as-span (lane-fold capstone point 4); an element-wise zip and a cyclic n-hop stay refused residuals. Pre-work in #1587: F4 fixture, bag oracle, `seek_from` (P-1), GYO (P-3), P-7 insufficiency shown (entry `2026-10-16-wcoj-probes-1-3.md`); closing atoms split into D-ASM-11A/B | Q-E: mask == datafrog's SET of head rows; Q-A: == datafrog as a BAG; per-element cost on the v4 arm only; margin and lessons pre-registered before the run; findings from B recorded even when A wins |
| **D-ASM-11A** | **⛔ VIOLATION — GATHER. DO NOT BUILD. CORRECT: D-HOLO-H14c / H14d.** Closing atom for functional relations: `Pred::EqU32ViaLane` + ndarray `eq_u32_via_lane_to_mask` (spec `.claude/plans/wcoj-closing-atoms-v1.md` §2) | Spec ratified 2026-10-16; authorized 2026-10-16 (ungated from D-ASM-2); ndarray #364 closed unmerged 2026-10-16 | G1 exact mask == datafrog; G2 op count fixed and < the disjunction; G5-A disables |
| **D-ASM-11B** | **⛔ VIOLATION — GATHER. DO NOT BUILD. CORRECT: D-HOLO-H14c / H14d.** Closing atom for n:m relations: `MaskOp::RunsMeet` (gated, beside `Gather`) + ndarray `runs_meet_under_to_mask` + lgj-abi status arm (spec §3) | Spec ratified 2026-10-16; authorized 2026-10-16, after D-ASM-11A | G0 fixtures; G3 edge oracle + projection; G4 elements-touched slope 1.5 ± 0.1; G5-B disables |
| **D-ASM-12** | `lance-graph-cog`: deterministic content → NodeGuid atom address, shared by the D-ASM-1b binder and the `atomspace-lance` StorageNode adapter (which calls it); replaces the Rocks `n@`/`l@`/`a@`/`h@` indexes | Queued (not authorized; crate not created) | same content → same address from both callers; no string or hash index reachable from a row; adapter carries no layout of its own |
| **D-ASM-13** | `lance-graph-cog` thinking API for OpenCog callers: a facade over existing algebra only — NAL (`lance-graph-nal`, global core methods), ONA-shaped term table + rule catalogue (D-ASM-5/6), R2IL procedures, relalg IR, all lowering to mask-risc | Queued (not authorized; gated on D-ASM-5/6 and D-ASM-12) | answers == OpenCog (PLN / ONA) on the same inputs, run outside the workspace; no new opcode, interpreter or executor (guard: every entry point resolves to an existing NAL/R2IL/relalg call) |

## D-MTP — Hyperon/MeTTa over the masking-algebra polyfill (2026-10-14)

Plan: `.claude/plans/metta-polyfill-v1.md`. Proposed crate `lance-graph-metta` (not created).

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| **D-MTP-0** | Adoption map, MeTTa-as-IR verdict, PeTTa vs Hyperon measurements, trie panic ≥ 1,024 children | Done 2026-10-14 (entry `2026-10-14-metta-polyfill-map.md`) | — |
| **D-MTP-1** | Two-hop join lowered by hand through Quack `Semijoin` (relalg has no hop), n = 10²..10⁶, v4 | Measured 2026-10-14: pairs == datafrog at every n, counts == Hyperon/PeTTa; at 10⁶ emit 4.0–5.7 ns/pair vs datafrog 59–71 (7.2–9.6× with ingest charged per emitted pair); count 1.2–1.8 ns/row, the random `Gather` read, not sub-ns as expected | == oracles; two disable runs red as pre-registered |
| **D-MTP-1b** | The hop as a range: preimage of `valid`'s runs under a monotone `dst` vs the gather, clustered and scattered | Measured (§6d): R-declared count 0.0001–0.0004 ns/row vs gather 1.3–2.4 at 10⁶ | == datafrog; two disable runs red; costs reported |
| **D-MTP-2** | `LanceSpace` (`Space + SpaceMut`) as a named space for the non-recursive Datalog subset; golden corpus rerun — same deliverable as D-ASM-4, flips with it | Queued (not authorized) | the 26-script baseline built and committed FIRST (G6; `hyperon-probe/golden` is absent), then unchanged with facts in `LanceSpace`; refusals counted per kind; whole-conjunction vs per-conjunct calls recorded |
| **D-MTP-3** | Recursive Datalog rules → relalg μ through the external driver d′ | Queued (not authorized) | `anc_n` answers identical; no fixpoint state in mask-risc |
| **D-MTP-4** | Fork fix for the expression-width trie panic (≥ 1,024 children), test first; distinct from the id-decoding fix `1ffdbd6` | Fix EXISTS on the fork (corrected 2026-10-16): `5c9afd4` on `ccr-9f3b8075-74u47l-trie-expr-width`, failing tests first (`b5ae248`); `1ffdbd6` is upstream PR trueagi-io#1107 (head == `1ffdbd6`). Both fixes landed on fork `main` via fork PR `AdaWorldAPI/hyperon-experimental#1`, MERGED 2026-10-16 (merge `e55dc61`; local `cargo test -p hyperon-space` 39 passed on the merge, 2 failed at `trie.rs:539` on the tests-only commit `b5ae248`). No manifest in lance-graph pins hyperon at all (metta has no hyperon dep yet); the only `3f76dc4` was the spec's R-7 text, struck 2026-10-16 by the NO PINS decision (`branch = "main"`, no tracked lock), so W1's first build takes fork `main` = `e55dc61` with both fixes | red before, green after (already on fork main); no pin to bump |
| **D-MTP-6** | datafrog as the exact Rust oracle (probe/test only) | Measured 2026-10-14 (v4): join 10⁶ in 65–69 ns/pair, seeded ancestors 10⁶ in 286–298 ns/tuple; counts match; not yet a committed probe | bag-of-pairs equality with Hyperon and PeTTa |
| **D-MTP-5** | PeTTa as second oracle in the probes | Queued (not authorized) | PeTTa/Hyperon divergences recorded, never averaged |

## D-RA — Relational algebra over coordinate populations, a D-CMR prototype (2026-10-13)

Plan: `.claude/plans/relalg-v1.md`. Crate: `crates/lance-graph-relalg` (own workspace root, excluded). Prototype for D-CMR-6 rules over residual comparisons and a lowering through R2IL.

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| **D-HOLO-H1** | K-branch evaluation of a coordinate-aligned Boolean constraint (plan `d-holo-address-indexed-algebra-v1`) | Measured 2026-10-14: MIXED, C flat in K; beats gate-once only with row-stored coverage and a narrow gate | == row oracle; total cost at K = 64 ≤ 2× K = 1 and ≤ 0.5× best baseline |
| **D-HOLO-H5** | Coordinate-native vs coordinate-crossing: prefix count, perspectives, reverse `memberOf` with inverse build/update cost | Measured 2026-10-14, corrected after review: Q1 CONFIRMED at N = 100 (31–37×), FAILS at N = 1 (1.3–1.4×, the occupancy build dominates); Q2 passes only with row words stored; plane inverse refuted on Q3b (break-even > 1,000) | == row oracle; Range ≥ 5× sweep; break-even N reported; permuted-tile run disagrees |
| **D-HOLO-H6** | Closure of address restrictions as interval sets vs masks vs value sweep | Measured 2026-10-14: HOLDS; symbolic cheapest in all 24 cells | == row oracle; symbolic cost flat in area, linear in interval count |
| **D-HOLO-H6b** | Product normal form vs Morton intervals vs dense mask vs hybrid on the Context × Operation reading of the `u8:u8` tile; construction, normalization, ∩/∪/¬, emptiness, equality, bytes, reuse at N = 1..1,000 | Measured 2026-10-14: structured rule NOT MET (build dominates at N = 100; P 0.21–0.73× D per query); hybrid passes checkerboard and random 50 %, fragmented 1.19–1.33; byte switch refuted by sparse/dense (H 1.8–4.8× D); group count, not bytes or density, tracks P's cost | == row oracle; structured patterns ≤ 0.5× dense at N = 100; hybrid ≤ 1.25× dense on adversarial patterns; component count vs density as predictor reported |
| **D-HOLO-H6c** | Group-count crossover (g = 1..64, blocked vs interleaved), a group-count switch for the hybrid, and construction from a declaration with the same declaration for every arm | Measured 2026-10-14: Q1 HOLDS (crossover g = 8–12, both layouts); Q2 not shown (G = 8 worst query 1.21–2.28× D vs byte switch 9.8–15.1×; max-over-fixtures rule noise-bound); Q3 PASS (declared build: P or H 0.32–0.42× D at N = 100) | == row oracle; P/D per query crosses 1 between g = 4 and 16 in both layouts; H' ≤ 1.25× D everywhere and never ≥ 2×; declared structured rule P or H ≤ 0.5× D at N = 100 |
| **D-HOLO-H8** | One formula in three domains: logical algebra, physical realization and semantic leakage compared separately | Queued (pre-registered, not run) | no semantic leakage; families grow only with representation and value algebra |
| **D-HOLO-H9** | Relational emptiness decided symbolically (empty operand, disjoint domains, contradictory constraints) vs by fold | Queued (pre-registered, not run) | zero false empties; fraction decided symbolically reported |
| **D-HOLO-H11** | Stacked logic: a chain of NAL polyfill bricks at depth 1–8 composed before one evaluation | Queued (pre-registered, not run; after H6b) | answers no single brick gives, == oracle; cost below d separate runs at d = 4; no confidence inflation, gate disable must inflate |
| **D-HOLO-H12** | Semantic map of inference functions across OpenNARS, ONA, the NAL polyfill (and a MeTTa NAL if pinnable) | Queued (pre-registered, not run) | last system adds zero nodes in both orders; polyfill gaps named; differences classified as distinction or defect |
| **D-HOLO-H14** | Per classid x thought x 64k tile: full 512-byte row writes vs a connected lane delta (row key + lane mask + changed lanes in one record), and per-(thought, lane) tables indexed directly by the row address (`Lane_l[index]`, no traversal; presence masks folded, materialization charged only at a terminal); session thought masks and thought lane masks kept as separate levels | Measured 2026-10-15 (v4, one class): C folds 10–256× faster than B on F1/F2; C merge-on-read 2.8–6.1× slower than B; C default and B default both not met; returned to the operator with the crossover; H14b measured (row D-HOLO-H14b) | == dense reference; C default iff at k <= 4 its fold queries are >= 2x faster than B, its reads with terminal materialization <= 1.25x B and bytes <= B; else B default iff read and session read <= 1.25x A and bytes <= 0.5x A; mixed result returns to the operator |
| **D-HOLO-H14b** | C plus one positional u32 lane mask per row per thought (`Mask[i]`), so merge-on-read reads only the tables the mask names; folds unchanged | Measured 2026-10-15 (v4, one class, entry 2026-10-15-d-holo-h14b-lane-mask): prediction falsified in 9 of 18 cells at k <= 4 (all 1 % cells pass, failures at 10 % and 100 % dirty); bytes <= B by construction, not measured (`2f07941c`); M faster than C on full-row read in 35 of 36 cells; M beats B on F3 in all 12 cells at 1 % dirty; M default not met. WITHDRAWN 2026-10-15 as a layout candidate (category error: M transposes C's presence planes into a row index; H14/H14b measured row reconstruction, not C's primary operation); numbers kept; follow-up D-HOLO-H14c | M default iff at k <= 4 on every cell its full-row and session read <= 1.25x B and bytes <= B; folds equal C (tested) |
| **D-HOLO-H14c** | Thought-first positional reads `Thought(t)[Table(a)[i] : Table(b)[i]]`: point projection, presence/Hamming populations through mask-risc, explicit terminal rows; memory and fragmentation of positional tables; Lance 13 masked I/O; coordinate identity across rewrites (sub-ids -1 … -6) | Measured 2026-10-15 (v4, entry 2026-10-15-d-holo-h14c-thought-first): acceptance A–E met (tables consulted == k for every U; k = 2 read at U = 31 0.90–1.16x U = 2); C vs B on query-shaped reads mixed; uniform 1 % positional tables ≈ 93x payload resident (flagged); Lance prediction holds (uniform 1 % mask 1.00x bytes, clustered 0.24x); stale maps omit silently, refused by the version check; returned to the operator | tables consulted == requested lanes for every touched count; at k = 2, U = 31 read <= 1.25x U = 2; populations load no value; no row materialized outside the terminal; no wrong coordinate across rewrites; Lance prediction (1 % uniform mask does not halve bytes_read, 1 % clustered does) |
| **D-HOLO-H14d** | C's own operation in four stages, C only: (1) relalg symbolic reduction of the thought's set expression, (2) materialize `R = P_a ∧ P_b ∧ A` (or `∨`) over presence planes, (3) Lance 13 read pruned by `R`, (4) COUNT/EXISTS from `R` or the operation on `T_a[i], T_b[i]` for survivors; sub-ids -1 … -5 | Measured 2026-10-16 (v4, entry 2026-10-16-d-holo-h14d-logic-mask-read): stage 1 decides 675/2,000 programs with 0 runs, 396 answered only after the rewrite, 2 widened (ISS-RELALG-ABSORPTION-AFTER-DE-MORGAN), passes 1,065 vs 5,898; R costs 2–10 ns per 64-address word; Lance scans exactly |R| everywhere, bytes 1.00x at uniform 1 % full tile, 0.19x clustered 1 %, 0.01–0.12x inside a 1,024/8,192 aperture; payload ~6 ns per lane load, reads == |R| × k, not flat at small |R| (fixed word scan; prediction 4 falsified); fused Σ ~1.3 ns per value; point query 8–45 ns hot; returned to the operator | `R` == per-address reference; rewritten == as written on 2,000 programs; payload reads == |R| × k; Lance rows == |R| with reference values; five disable runs red |
| **D-RA-1** | `Rel` + `normalize` + `symbolic` + R2IL lowering | Shipped #1546 `c21bd165` (11 tests, 11 disable runs red; four comparisons on one lane 8 → 2 ops; 70/2,000 small descriptions refused as written, all run rewritten) | == row oracle over 400 generated descriptions × 5 measures |
| **D-RA-2** | Rules into the contract set IR (D-CMR-1/-6); relalg keeps only lowering or is deleted | DECISION 2026-10-20: option A, the contract owns the single-table set-algebra rewrites; relalg keeps relational planning, joins and lowering (`entries/2026-10-20-six-decisions.md` §2). No general relational AST for JC or Quack (`d-relalg-unified-v1.md` § Decisions). D-CMR-1 shipped (#1644): relalg `normalize` delegates to `contract::set_algebra::normalize`. After D-CMR-6: relalg `symbolic` (and crepe through it) delegates to `contract::set_rules` (shipped #1654, `d754128`; `entries/2026-10-21-d-ra-2-relalg-symbolic-repoint.md`); crepe's join-body rewrites stay | relalg tests pass unchanged against the contract IR |
| **D-RA-3** | Datalog rules as algebra values; names are labels resolved through the label codebook, never strings in a rule — council v3 (2026-10-16) places the Datalog VALUES in `metta::datalog`; D-RA-2 still gates relalg | Queued (after D-RA-2) | codebook-built rules == hand-written `Rel`; unknown label refused at resolution |
| **D-RA-4** | **⛔ VIOLATION — GATHER. DO NOT BUILD. CORRECT: D-HOLO-H14c / H14d.** Bound recursion via external frontier driver over D-CMR-5 preimage | Queued (after D-CMR-5) | == row-oracle closure; frontier past bound refused |

## D-CMR — Concept-chain normalization: preserve the equation, not the intermediate result (2026-10-13)

Plan: `.claude/plans/d-cmr-concept-chain-normalization-v1.md`. Parent: D-CMR-RESET. One new IR (set theory, plan §3.1 insufficiency proof); no method-body algebra, no dependency.

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| **D-CMR-0** | Plan, identity matrix, inventory, board rows | Shipped #1532 (docs) | docs only; every inventory row cites code |
| **D-CMR-1** | Set-theory IR core in the contract: `Runs` (∩ ∪ ∖, complement), residual `Res`, measures; pure | Shipped (#1644, `c05a313`): `contract::set_algebra::{SetExpr, Res, Runs, normalize}`; measures not yet (`entries/2026-10-20-d-cmr-1-set-algebra.md`) | algebra laws vs materialized bitsets as oracle |
| **D-CMR-2** | Lowering: runs → extents, residual → predicates per run; measurement levels geometry / optics / etch | Shipped (#1650, `f031089`): `lance_graph::fold::set_lower::{SetPlan, SortedBasis, Level, Measured}`; geometry reads nothing, optics/etch run the residual per run via `execute_extent`. The scratch-free `Pred` fold in mask-risc is D-CMR-2b, not built (`entries/2026-10-21-d-cmr-2-lowering.md`) | == row oracle; `Count` without residual reads zero rows |
| **D-CMR-2b** | Scratch-free `Pred` fold in mask-risc (lab first) | Measured (`lance-graph-benches/examples/pred_scratch_probe.rs`; `entries/2026-10-21-d-cmr-2b-scratch-probe.md`): no win on whole extents or 40k-row runs; on 200-row runs per-run `execute_extent` is 2.5–4× slower than the fold, compile-once cuts A by 5–18 %. Remedy not decided, not built | answers == oracle before timing; interleaved paired timing with a null arm |
| **D-CMR-3** | Quack frontend: `Filter` → set IR (extent hoisting falls out) | Queued | identical answers on the quack suite; other-basis range stays residual |
| **D-CMR-4** | Two dimensions: `Rect` over composite coordinates, row-major or Morton runs | Queued | rectangle ∩ == bitset oracle |
| **D-CMR-5** | **BLOCKED: lawful design proposed (operator 2026-10-21).** Preimage `f⁻¹(S)` as a co-addressed transposed tile fold over a version-witnessed projection of `f`, built in preparation by a sequential same-table scan with frozen-codebook endpoint translation (ADMISSION B; reusable across queries). `S` enters only as a membership plane translated into the same frozen coordinates. No seek or load of `f` keyed by `S`'s values or a previous fold (Q1 = C), no `Gather`, no scatter terminal. R1 (`rmap` `rebind` / `discover` escape-driven seeks) stays option C. ⊘ Was: "VIOLATION — GATHER. DO NOT BUILD" (entry `2026-10-21-d-cmr-5-rescope.md`) | BLOCKED — needs a contract-level attested witness for the frozen codebook (`rmap::Witness` is a probe-local stand-in); no preimage operator exists; not admitted, not ready to build | == row oracle; program checked Gather-free with a silence twin; attest / projection / query costs reported apart; a many-to-one `f` gives a valid distinct-source preimage (tested) and a bag-sensitive Count/Sum over it is refused (tested); refusal on a stale or missing witness |
| **D-CMR-6** | Rule catalogue + fixpoint driver: complement, relational difference | Shipped (#1651, `6bf4f86`; `contract::set_rules`; `entries/2026-10-21-d-cmr-6-rule-catalogue.md`) | Experiments A, D, E; each guard removal fails |
| **D-CMR-7** | NAL frontend: aperture → `Runs` | Queued (after NAL lands in core) | NAL W2 tests unchanged |
| **D-CMR-8** | Equality-saturation probe (`egg`/`egglog` as references) | Queued (only if rules compete) | compared against D-CMR-6; no dependency without evidence |
| **D-CMR-9** | Benchmark: eager materialization vs set IR vs row loop | Queued | answers asserted before timing; tier from the build's report |

## D-SAG-5 — Reflexive cognition and proposal safety from SAG #1509 (2026-10-12)

**Status:** PROPOSAL. Plan: .claude/plans/sag-reflexive-cognition-from-1509-v1.md. Docs only; no runtime authorization.

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| D-SAG-5-0 | source research, Claude Code prompt, board and negative-control matrix | In PR (docs) | sources pinned; new runtime diff empty |
| D-SAG-5-1 | rerun compiler-backed SAG one-hop parity | Queued | exact prepared Program/refusal and tier; stale cert red |
| D-SAG-5-2 | ContextSlice vs source/rg/Markdown with real tokens | Queued | exact answer/source with counted input tokens; unsupported hop refused |
| D-SAG-5-3 | evidence, derivation and attention independent provenance | Queued | copied source counted once; independent source twice |
| D-SAG-5-4 | episode interpretation and pinned snapshot replay | Queued | k immutable under k+1 append; no replay-as-evidence |
| D-SAG-5-5 | Shannon/BALD/PLN/ONA/ECAN/Staunen policies | Queued | fixed truth law, same budget, noisy and epistemic controls |
| D-SAG-5-6 | four named appraisal-policy ablations | Queued | no factual truth drift; benefit vs frozen no-meta |
| D-SAG-5-7 | MeTTa/metagraph typed subset | Queued | four-result multiplicity, typed port, static fold or refusal |
| D-SAG-5-8 | H1 and MDL candidate independent validation | Queued | null, overflow, bag, source and cost proofs; no fused speedup assumed |
| D-SAG-5-9 | conflicting sources and revised significance | Queued | no person-wide penalty or false new observation |
| D-SAG-5-10 | approval, source change and rollback gates | Queued | default deny; self-issued compiled/verified tier fails |

## D-SAG-1 — Software-awareness graph (2026-10-12)

Plan: `.claude/plans/software-awareness-graph-v1.md`. No new opcode, Quack variant, engine or registry. Nothing applies a transformation.

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| D-SAG-1-0 | inventory: Bible work (6-lane fixture, English KJV; no 7-language graph in code), OGAR identities, dir-sim provenance, Quack/mask-risc | Withdrawn 2026-10-12 (backup `backup/session-011BMJ-2026-10-12`; see entry session-reset-inventory) | every row cites code or says documented-only |
| D-SAG-1-1 | typed schema + projection of prepared methods with tiers and provenance | Withdrawn 2026-10-12 (backup `backup/session-011BMJ-2026-10-12`; see entry session-reset-inventory) | `tests/awareness.rs` projection test; one identity, one kind |
| D-SAG-1-2 | queries A–D through Quack; compiler verdicts as edges | Withdrawn 2026-10-12 (backup `backup/session-011BMJ-2026-10-12`; see entry session-reset-inventory) | answers == the programs; falsifiers 1–10, each disable-verified |
| D-SAG-1-3 | H1 candidate + tier-labelled measurement; MDL measure with counterexample | Withdrawn 2026-10-12 (backup `backup/session-011BMJ-2026-10-12`; see entry session-reset-inventory) | `examples/awareness_loop.rs`; MDL test |
| D-SAG-1-4 | multi-hop dependency via relation carrier / factored `EqU32Via` | Withdrawn 2026-10-12 (backup `backup/session-011BMJ-2026-10-12`; see entry session-reset-inventory) | two-hop answer == closure computed from the programs |
| D-SAG-1-5 | G1 `CALLS` edges + method-reference refusals | Withdrawn 2026-10-12 (backup `backup/session-011BMJ-2026-10-12`; see entry session-reset-inventory) | `method_references_are_calls_edges_and_cycles_are_the_compilers`; callers via Quack; `MethodCycle` recorded, never re-derived |
| D-SAG-1-6 | persist as a Lance dataset; source revision from git; canonical body digest | Withdrawn 2026-10-12 (backup `backup/session-011BMJ-2026-10-12`; see entry session-reset-inventory) | reload equals projection; toolchain change keeps digests |

## D-CMH-G1 — Gremlin as a composable ClassId algebra (2026-10-12)

Plan: `.claude/plans/gremlin-composable-algebra-v1.md`.

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| D-CMH-G1-0 | vocabulary → algebra matrix, TinkerPop 3.7.7 | Withdrawn 2026-10-12 (backup `backup/session-011BMJ-2026-10-12`; see entry session-reset-inventory) | every row cites a test, a refusal or the missing capability |
| D-CMH-G1-1 | predicate methods + method references | Withdrawn 2026-10-12 (backup `backup/session-011BMJ-2026-10-12`; see entry session-reset-inventory) | composed `programs()` == hand conjunction; cycles, contract, cross-class refused |
| D-CMH-G1-2 | typed Gremlin steps → method body | Withdrawn 2026-10-12 (backup `backup/session-011BMJ-2026-10-12`; see entry session-reset-inventory) | == direct Quack program; both frontends == row oracle |
| D-CMH-G1-3 | Gremlin-shaped runtime declarations | Withdrawn 2026-10-12 (backup `backup/session-011BMJ-2026-10-12`; see entry session-reset-inventory) | loads after the build; effects refused at load |
| D-CMH-G1-4a | functional relation carrier: `out(rel)`, `out(rel).has`, `count()` | Withdrawn 2026-10-12 (backup `backup/session-011BMJ-2026-10-12`; see entry session-reset-inventory) | row loop over the text at n ∈ {1,64,65,4097}; 6 disable runs red; R2IL refuses (no `GATHER`) |
| D-CMH-G1-4b | edge table as the anchor (`E()`, M:N one hop, `outE/inV`) + `Fold::Distinct` (`out(rel).dedup().count()`) | Withdrawn 2026-10-12 (backup `backup/session-011BMJ-2026-10-12`; see entry session-reset-inventory) | bag and set == row loop over the text at n ∈ {1,64,65,4097}; unordered key lane refused (`LaneNotOrdered`); 7 disable runs red |
| D-CMH-G1-4 | rest: a second hop (blocked on the chained-hop decision), `V(parent).in(rel)` spelling, `bothE` | Withdrawn 2026-10-12 (backup `backup/session-011BMJ-2026-10-12`; see entry session-reset-inventory) | — |
| D-CMH-G1-5 | FirstOfRun | Withdrawn 2026-10-12 (backup `backup/session-011BMJ-2026-10-12`; see entry session-reset-inventory) | insufficiency proof first; Quack + R2IL vs independent oracle |
| D-CMH-G1-6 | ordered `I32` conditions + `MIN`/`MAX` folds as method steps; R2IL `MIN`/`MAX` wired | Withdrawn 2026-10-12 (backup `backup/session-011BMJ-2026-10-12`; see entry session-reset-inventory) | both frontends == row loop incl. empty selection; 8 disable runs red |

## D-FOLD-CORE — the fold path as a core capability (2026-10-13)

Decision (operator, 2026-10-13): the contract's only dependency becomes mask-risc and through it ndarray (the other session's step); `lance-graph` core depends on mask-risc, quack and R2IL by default; NAL moves into core as a module and keeps lowering through R2IL. The contract never depends on OGAR (`ogar-loco` depends on the contract).

> ⊘ **Superseded in part, 2026-10-13.** DECISION: the ONA assimilation brief given in the same session (2026-10-13) directs that "NAL stays the authoritative `lance-graph-nal` crate", so NAL does not move into core; it keeps lowering through R2IL as its own crate. SCOPE: the NAL half of the decision above only; mask-risc / quack / R2IL in core (D-FOLD-CORE-a/b) stand. BASIS: that brief, not the #1536 doc, which only describes the crate as the starting contract. REVISIT WHEN: a later decision moves NAL into core again.

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| **D-FOLD-CORE-a** | `lance-graph-r2il` becomes a workspace member; it, `lance-graph-nal` and `r2il-mask-abi-probe` take OGAR by git `main` (the `lance-graph-ogar` coordinate) instead of `../../../OGAR` paths; the root patches the contract's git URL to the member | Shipped #1534 `0a6708b` | `cargo metadata`: one `lance-graph-contract`, one `ogar-loco`, one `ogar-r2il`; tests: r2il 19, nal 8, probe 40, all green |
| **D-FOLD-CORE-b** | `crates/lance-graph` depends on mask-risc, quack and R2IL by default | Shipped #1537 `befbf1d` | core builds and tests green with the three in the default graph; `tests/fold_path.rs` runs a Quack query and an R2IL count through `lance_graph::fold` against row loops (disable run: dropping one row range turns it red, 303 vs 201) |
| **D-FOLD-CORE-c** | NAL as a module of `crates/lance-graph`; `crates/lance-graph-nal` removed; W2 tests moved unchanged | Dropped 2026-10-13: superseded by the ONA assimilation brief's direction to keep `lance-graph-nal` as the authoritative NAL crate (see the ⊘ note under the decision above) | the 8 W2 tests pass unchanged in core |

## D-PROD-V4 — production build tiers (2026-10-13)

Entry: `entries/2026-10-13-production-targets-v4.md`.

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| **D-PROD-V4** | Shipped images and wheel off v3: `Dockerfile.avx512` `sapphirerapids`, `Dockerfile` `native`, the rest `x86-64-v4`; compile-only CI for both tiers | Shipped #1529 `2d33bb0`, #1530 `c864721`, #1531 `86e3174`; ndarray side in AdaWorldAPI/ndarray#361 | `--target` keeps CPU flags off build scripts (scratch crate: build script without `target-cpu`); `linux-build-v4` green on both tiers on the `main` push of `2d33bb0` (run 38356680938); thinking-engine images fixed and their build line run in a Docker-shaped layout in #1530; no `docker build` run |

## D-NALP — `NAL::narsese()` polyfill over R2IL procedures and mask-risc (2026-10-12)

Plan: `.claude/plans/nal-polyfill-v1.md`. Template: D-SQLP. No opcode, tenant or ABI change is authorized.

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| **D-NALP-0** | Plan, board rows | Shipped (#1496) | docs only |
| **D-NALP-1** | Statement layout + declared ClassView reading; additive `WideFieldMask` projection path on `ClassView`; binder's mask; term width decision | Partial: #1525 merged `08635ed` (NodeGuid reading `nal-statement-v1`, term width u16, aperture selection); ClassView wide projection and binder mask Queued | only the mask's lanes are read; undeclared reading and masked-out field refuse; Small = Wide answers |
| **D-NALP-2** | Query procedures: select, truth threshold, choice by confidence, support count | Shipped #1525 `08635ed` (`crates/lance-graph-nal`: NodeGuid key, byte apertures; 7 oracle tests, 7 disable runs red; 19–248 ns at 1,048,576 rows); support count and argmax not built | equal to a row-at-a-time oracle; one-pattern threshold disable red; no new opcode |
| **D-NALP-3** | Revision as `GroupCrossPowerSumsI32` over stored `w`/`f` | Shipped #1538 `4ceaab3` (`nal::Revision`, key = evidence class from the stamps; refuses overlap and missing provenance; 11 tests, 7 disable runs red; ONA's mid-fold saturation is a documented divergence, the fold keeps the exact sum) | equal to exact integer revision; OpenNARS revision points; duplicate evidence counts once |
| **D-NALP-4** | Per-row truth law into a lane: `MapPairU8` vs fixed-point multiply-high | Partial, shipped (#1548 `e7c5f790`): the exact scalar law for deduction / induction / abduction is `causal_edge::isa::truth::code`, packed by `execute` and `syllogize` (0 of 2³² rows off the oracle; harvested from draft #1544); whether a lane terminal is still needed is open (entry `2026-10-14-isa-truth-exact-codes.md`) | insufficiency proof; per-row parity with `isa::truth`, error in codes; one shape also serves SQL nullable arithmetic |
| **D-NALP-5** | Deduction / induction / abduction / analogy over populations | Queued (after D-NALP-4) | equals pairwise scalar rule; abduction direction test red for the reversed statement |
| **D-NALP-6** | `lance-graph-nal`: typed `nal::{Operation}` surface (`NalOp`), parser (tokens only), binder over the reverse label index, `NAL::narsese()`, typed refusals | Queued | text and typed calls give byte-identical `Program`s; no string in the plan, rows or wire; ambiguous / unknown label refuses; lowers from the bound plan; no fallback; no `Program` outside procedures |
| **D-NALP-7** | Oracle parity on NAL-1/2 fixtures vs pinned OpenNARS, `jc::reliability` | Queued | within D-HL-4 tolerance per rule |
| **D-NALP-8** | `ogar-nal` arity table for earned bytes only (OGAR request); after D-NALP-4/5, before D-NALP-6 | Queued | one NAL table in the tree; no byte a procedure can express |
| **D-NALP-9** | `narsese!{}` declared mode via the D-SQLP-4 generator | Blocked (D-SQLP-4) | generated = interpreted; ≤ 1.05× hand-built; no dispatch in hot loop |
| **D-NALP-10** | Benchmark, D-SQLP-3 protocol | Queued | answers equal before timing; interpreted ≤ 1.05× hand-built |
| **D-NALP-11** | One spelling: quack / cypher-quack / Java route through the procedures | Queued | byte-identical `Program`s; Java `ApiSurfaceTest` green |

## D-HL — CE64 hypothesis layers over an immutable address (2026-10-12)

Plan: `.claude/plans/ce64-hypothesis-layers-v1.md`. Plateau: `.claude/knowledge/ce64-reasoning-substrate-plateau.md`. No CE64 bit, tenant, opcode or ABI change is authorized.

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| **D-HL-0** | Plateau, plan, research map, board entry | Shipped (#1496) | docs only; every claim cites a file or entry |
| **D-HL-1** | Decisions O1 (46..49), O2 (50..52), O3 (W), O5 (lane budget), O6 (what persists) | Partial: O5 decided 2026-10-14 (budget: at most 64 thoughts, none required; corrected 2026-10-20: rung is an implied level that can change within a thought, the 10 static rung lanes are deprecated); O1 (46..49 = activation i4) and O3 (W = thought layer) decided 2026-10-17; O2 (50..52) decided 2026-10-20: pyramid order, meaningful only under a presence condition held outside the field (`entries/2026-10-20-six-decisions.md` §3); O6 open | stored-meaning changes ship behind a version gate |
| **D-HL-2** | Merge-on-read vs in-place revision | Queued | merge-on-read within 1 code of exact on every cell where in-place is not; ≥ 1 cell differs by ≥ 2 codes |
| **D-HL-3** | Per-delta evidential base as the independence test (layer ≠ source) | Queued | sd ratio within 10 % of 1.0 on all four cases, incl. a cross-layer duplicate (counts once) and two independents in one layer (count twice); a layer-keyed rule must fail those two |
| **D-HL-4** | Narsese parallel calibration (OpenNARS vs CE64 deltas, `jc::reliability`) | Queued (after D-HL-2 and D-HL-3) | an encoding that does not beat linear ICC by the pre-declared margin is dropped |
| **D-HL-5** | Hypothesis lanes: tunnel with a lane budget ≤ 64; pre-registered hypotheses H1..H6 (plan § Pre-registration) | In progress: in-memory `ThoughtTables`, moved from the `thought_layers_probe` example into `lance-graph-thought-git::spaces` in D-TGB-7 S2 (64 tables, slot deltas merged on read, table or slot placement; 9 tests, 4 disable runs red); oracles and persistence next; delta granularity measured (`delta_granularity_probe`, entry 2026-10-14-delta-granularity-economics): slot deltas meet the pre-registered default rule at k = 1, crossover k* unstable between 8 and 31; lane-tables on the NodeGuid trie measured (`lane_trie_probe`, entry 2026-10-14-lane-trie-economics): shared trie per thought chosen over per-lane tries, nanosecond target not met (6.4 µs per point at T = 64); identity table + sessions measured (`identity_session_probe`, entry 2026-10-14-identity-sessions-morton): identity trie with overlays per row chosen (776 ns per point at T = 64), dense class tiles address the row by the Morton code (558 ns, 16 to 60 ns at T <= 8); overlay merge is the remaining cost; coverage orientation measured (`coverage_orientation_probe`, entry 2026-10-14-coverage-orientation): keep both per-thought masks and per-row words, route each count query to the faster one (per-row for one identity's perspectives, 1.1 ns; per-thought for distinct thoughts and for few-thought counts), nanosecond target met; givens layer measured (`givens_layer_probe`, entry 2026-10-15-givens-layer): hydration writes thought 0, a contradicting hypothesis is refused and recorded, bits 59..63 as one EpistemicState5 capped at Related by the proofs that ran, one LazyLock table per (classid, sealed version); 7 tests, 8 disable runs red | reserve cost flat in lane count; sequential = parallel byte for byte |
| **D-HL-6** | Read mask ∧ thinking mask before decode, via an explicit alpha-ordinal → Lance row-address projection | Queued | projection pinned (keys match, fragment boundary covered); equal answers; fewer rows decoded than the read mask alone |
| **D-HL-7** | SparseDelta record through the split-tunnel append | Queued | replay composite = in-memory composite; dropping one delta changes only its rows |
| **D-HL-8** | Validation ladder: when a layer may commit | Queued | some rung beats "commit everything" on oracle agreement, with a no-meta control |
| **D-TGA-0** | Thought git API: pre-registration (fixtures, from-scratch oracle, disables) — `.claude/plans/thought-git-api-v1.md` | Queued | written before any code |
| **D-TGA-1** | Thought type, branch/discard/write/diff, 63-branch limit (64 thoughts with main), givens refusal | Queued | 63rd branch accepted, 64th refused, slot 0 never handed out; a new value on a given records a contradiction and changes nothing; after `land` no live edge carries the landed slot; an edge from a recycled slot's old generation is refused (scope: replaces the ten rung lanes, plan § "Correction: the slot axis", 2026-10-20) |
| **D-TGA-2** | Read plane R and status | Queued | a read outside R is never reported stale |
| **D-TGA-3** | rebase (four masks, no data moved) | Queued | rebase-then-squash == from-scratch re-run on v+1, including a deletion in main (retract then re-derive); disables: no stale re-run, no conflict check, no retraction |
| **D-TGA-4** | land through the revision gate into the next Lance version (D-HL-8) | Queued | landing a thought that is behind is refused |
| **D-TGA-5** | squash_into (partial squash) and blame | Shipped (lab, #1736: `crates/thought-git-probe/tests/squash_gate.rs`; the gate moved into `src/squash.rs` in #1739; gate and tests moved to `crates/lance-graph-thought-git` (feature `oracle`) in D-TGB-7 S3a; `entries/2026-10-23-d-tga-5-squash-gate-preregistration.md`; most-updated target, contradiction/divergence gate, blame over lanes, P8 Commit-only, 6 disables red) | blame returns original sources after slot reuse (slot reuse not yet covered) |
| **D-TGA-5D** | Probe D: protected readers of a squash (Final / Intermediate / Contradictions / Divergences / Multiplicity) | Shipped (lab, #1739 merged `9a458cae`; moved to `crates/lance-graph-thought-git` (feature `oracle`) in D-TGB-7 S3a: `crates/thought-git-probe/src/squash.rs` + `tests/protected_readers.rs`, `entries/2026-10-23-d-tga-5d-protected-readers-preregistration.md`; 7 tests, 5 disables red) | a protected reader the retained data cannot answer refuses the squash; intermediate reads are never retainable |
| **D-TGA-6** | MergeQueue | Queued | independent thoughts == landed by hand in FIFO order; a thought reading another negated lands after it; a cycle through negation refused at enqueue |
| **D-TGB-0** | thought git basics: fixtures per write-intention outcome, squash-stack and anomaly fixtures, absent-not-zero fixture, from-scratch oracle (`thought-git-basics-v1.md`) | Shipped (lab, #1630; probe `crates/thought-git-probe`, 19 tests; `PREREGISTRATION.md`. D-TGB-7: oracle, fixtures, signals and `PREREGISTRATION.md` moved into `crates/lance-graph-thought-git`; the probe crate is retired) | 5 oracle disables verified red-then-green; every signal has a can-fire and a can-stay-silent case on real contract code; the pearl half on edges moves to D-TGB-3 |
| **D-TGB-1** | slot pool, autonomous: taken by `branch`, freed by `squash`/`discard`/`land` (the write is the Rubicon decision, 2026-10-20) | Shipped (lab, #1630/#1631; moved to `crates/lance-graph-thought-git/src/slots.rs` in D-TGB-7 S1). Slot pool only: no production land, rebase or persistence (D-TGB-2..5 Queued) | at 63 taken `branch` picks a FIFO or least-used candidate, squashes it along its dependency chain if it has one, else evicts it (DECISIONS 2026-10-20; was: squash unremarkable first, else refuse); stale handles refused; 6 tests |
| **D-TGB-2** | `w_slot` lane labels (W = thought layer, not a pointer) qualified by base version / slot generation | Queued (lab) | no live cell carries a landed slot; old-generation edge refused |
| **D-TGB-3** | `Commit` lands one sparse batch through `LanceCycleWriter`; `DurableRef` = dataset + `Ref::Version(branch, version)` | Queued (lab) | empty cycle writes nothing; re-submit reconciles; two branches at version 7 told apart |
| **D-TGB-4** | receipt (base ref, program id, seeds, slot generation) instead of history | SUPERSEDED (2026-11-28, operator: replay is class-governed, not receipt-based). Removed from `lance-graph-thought-git`: the input is a sealed Lance version, the computation an admitted immutable DT64 method (`MethodRef` + binding digest) over a class-governed schema; every receipt field mapped to its native home (EXO-379). History: shipped #1674 `414377f3`, correction #1684, moved in D-TGB-7 S4a (#2223) | none: replay is implicit, deterministic computation from any version; a replay fixture would be a violation |
| **D-TGB-5** | reads as resident folds: `checkout`/`log`/`diff`/`blame` | Shipped (lab): resident `checkout` / `diff` / `blame` in `crates/lance-graph-thought-git/src/spaces/reads.rs` (#2235; `diff` compares restricted deltas, 54-56 ns per touched row against 270-340 rebuilding rows); durable falsifier `tests/durable_reads.rs` over a real `LanceCycleWriter`; `log` = `WalSink::timeline()`, durable `checkout`/`diff` = Lance versions; `entries/2026-11-28-d-tgb-5-resident-reads.md` | each read equals a full scan; landed versions hold exactly the resident diff; Lance `delta()` cannot separate later versions of a store without stable row ids (measured, pinned) |
| **D-TGB-7** | reusable git API: verb trait + types in the contract, one implementation crate; phase-1 driver `ogar-loco` / `ActionDef`, ACT-R in phase 2; first runs may call the engine crates directly; stack below: datafrog > mask-risc > relalg > r2il | In progress: the implementation crate `crates/lance-graph-thought-git` exists. S1 moved the slot pool, the oracle and the fixtures out of the probe (oracle behind feature `oracle`, off by default); S2 moved the resident spaces (`spaces::ThoughtTables`, 19 tests) out of `cognitive-shader-driver/examples/thought_layers_probe.rs`; S3a moved the squash gate and protected readers; the receipt was removed (D-TGB-4 superseded); the last slice moved `tests/signals.rs` and `PREREGISTRATION.md` and retired `crates/thought-git-probe`. Resident rebase: `ThoughtTables::rebase` replays each surviving thought's behaviour against the new W0 and recomputes its delta (kept / redundant / refused as W masks), in memory only. W0 is main (persisted), W1..63 resident branches; the givens are the borrowed W0, so there is no givens layer to build (EXO-509). Landing: `ThoughtTables::land` (feature `land`) builds the casts for `seal_cycle` / `persist_cycle` → `LanceCycleWriter`, one full 512-byte row per changed W0 row; the thought stays placed until the writer settles (discard on Committed/Reconciled, rebase and land again on Fenced); survivors then `rebase`. EXO-148 is not a blocker. Open: a supervisor call site that drives land then rebase per cycle. Inventory and owner decisions: EXO-379 | driver independence: two drivers with the same decisions give byte-identical landed cells and sealed versions |
| **D-TGB-8** | abstraction API: Datalog rules over the metadata table on `datafrog`; ACT-R `Candidate` / intent as the decision vocabulary | Queued (lab, after D-TGB-7) | rule answers == direct scan; recorded intents replayed as verbs reproduce the run byte for byte |
| **D-TGB-9** | kanban planning vocabulary (later): fast API; verbs OPEN; must speak Quack-shaped folds (`Filter` → mask, `Agg` fold, lowered to mask-risc) | Queued (lab, later) | planning answers == hand-written Quack `Query`; no allocation proportional to card count |
| **D-TGB-10** | folded `datafrog` rules: D-TGB-8 rules as H14d stages (normalize/symbolic → address mask → Lance prefilter → terminal) over the metadata table; no gather; recursion stays on `datafrog` until D-MTP-3 | Queued (lab, probe first) | bag of tuples == `datafrog`; costs reported, no threshold before the run |
| **D-TGB-6** | MemWAL `Commit` arm behind a switch, reads stay resident | Queued; waits on D-LNC-7 | enabled only past the D-WAL crossover |
| **D-HL-9** | Hydration budget split sweep | Queued | agreement not flat in k |
| **D-HL-10** | NAL inference ISA: `ogar-nal` loco vocabulary + mask-risc dialect (a vocabulary on the existing IR, ledger R18); detailed as D-NALP | Queued (design; after D-HL-4) | per-op parity with the CE64 register method of the same name; agreement with OpenNARS within D-HL-4's tolerance; no second IR |

## D-PBL — policy baselines across GPO, Intune and Linux (2026-10-12)

Plan: `.claude/plans/policy-baseline-integration-v1.md`.

| D-id | Deliverable | Status | Gate |
|---|---|---|---|
| **D-PBL-0** | Operator decisions (setting key, home, Linux source); mint policy concepts in `ogar-vocab` | Queued (decision) | decisions recorded in the plan |
| **D-PBL-1** | Intune read: configuration policies, settings, assignments, devices from recorded Graph JSON | Queued | raw round trip; exclusions kept (disable run red) |
| **D-PBL-2** | GPO read: `groupPolicyContainer`, `gPLink`, `gPOptions`; `Registry.pol`, `GptTmpl.inf` parsers | Queued | parse equals an independent reader; disabled links kept and flagged |
| **D-PBL-3** | Setting identity from the published GPO↔CSP mapping as data | Queued | join only through a mapping row (disable run red) |
| **D-PBL-4** | Assignment resolution over dir-sim (precedence, enforced, block inheritance, exclusions) | Queued | precedence fixtures; nested member carries its chain |
| **D-PBL-5** | Observed state: Intune per-device status; GPO "not centrally observable" | Queued | no drift count on a GPO-only setting |
| **D-PBL-6** | Console projection; empty where no source | Queued | each cell names its source |
| **D-PBL-7** | Linux source | Parked (D-PBL-0) | — |

## D-RESIDUE-FP / D-MATURATION3 — hydrate fixed point and the Maslov pyramid (2026-10-11)

Knowledge: `.claude/knowledge/maslov-pyramid-of-cognition.md`. Test-only (#1494).

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| **D-RESIDUE-FP-0** | `planner/tests/residue_fixed_point.rs`: production `pearl::hydrate` to a fixed point | Shipped (#1494) | extra passes bit-identical; only bits 59..60 change; 2 disable runs red |
| **D-MATURATION3-0** | `planner/tests/maturation_ladder.rs`: stages 7..0, feedback, ablation, no self-support | Shipped (#1494) | 12 disable runs red; the stage reading of 50..52 is test-local |
| **D-MATURATION3-1** | The pyramid as the plasticity ladder in bits 50..52, one global meaning | DECISION 2026-10-20: pyramid order (7 Astonishment … 0 Wisdom); typed as `Option<Maturation3>`, presence held outside bits 50..52; raw 0 never reads as Wisdom (`entries/2026-10-20-six-decisions.md` §3). Queued for the migration PR | needs a global version gate for old codes; `learn`, `MooreNars16` and `CausalEdgeV3` byte 3 move in lockstep |

## D-NAL — NAL-1..9 × 34 recipes against OpenNARS and ONA (2026-10-11)

Audit: `.claude/knowledge/nal-recipe-audit/README.md`. Entry:
`entries/2026-10-11-nal-recipe-audit.md`.

| D-id | Deliverable | Status | Gate |
|---|---|---|---|
| **D-NAL-AUDIT-0** | 34-recipe table, 115-capability NAL inventory, engine runs at pinned commits, architecture decision | Shipped (#1495) | every table claim cites file:line; engine outputs observed, never copied from fixture comments |
| **D-NAL-MCP-0** | `planner/tests/mcp_receipt_probe.rs`: MCP history-blind; receipt reader separates calibrated from overconfident pasts | Shipped (#1495) | 4 tests; 5 disable runs red |
| **D-NAL-REV-0** | `planner/tests/nal_revision_oracle.rs`: revision laws against OpenNARS output | Shipped (#1495) | 4 tests; 3 disable runs red, one on production `TruthValue::revise` |
| **D-NAL-RCPT-1** | Receipt a recipe can read (executed step + confidence left + later outcome + identity) | Queued, design only | a meta recipe that loses its receipts must abstain; a repeated receipt must not move it |

## D-SQLP — SQL() as a polyfill of R2IL procedures over mask-risc (2026-10-11)

Plan: `.claude/plans/sql-polyfill-r2il-v1.md`.

| D-id | Deliverable | Status | Gate |
|---|---|---|---|
| **D-SQLP-0** | Plan + board rows | Shipped (#1476, #1478) | — |
| **D-SQLP-1** | `FoldDialect` moved into a `lance-graph-r2il` crate | Shipped (#1479; workspace-excluded, own CI step; probe 40/40 unchanged, crate 7 tests) | existing `row_bridge.rs` tests unchanged and green; one arity table |
| **D-TELEPORT-0** | Source-restricted fold probe: scan/join vs gated gather vs extent; range intersection; sorted-lane crossing point | Shipped (#1484, probe) | every arm equals the oracle on clustered and scattered layouts |
| **D-TELEPORT-1** | quack `fold_ranges`: `Range ∧ Range` on one column lowers to the intersected range (empty stays a valid empty range; different columns, `OR`/`NOT` and `lo > hi` left alone) | Shipped (#1487) | one op and `Lowering::Range` for COUNT; 400 seeded conjunctions equal the oracle under both lowerings; disable runs red |
| **D-TELEPORT-2** | Lance 13 source-pruning probe: full scan vs row-range prefilter vs zone map vs B-tree vs index-only COUNT, sorted/partial/periodic/shuffled, with and without NULLs | Shipped #1489 (probe) | every arm equals the oracle; index COUNT reads no data columns and stays exact after deletes |
| **D-PHOTO-0** | 64 resident populations × 1 Mi addresses: bit-sliced planes vs extents vs u64 signatures vs signature classes; update and spill costs | Shipped #1489 (probe) | canonical + 20 random expressions equal the oracle under COUNT, Any, SUM and Rows in four regimes |
| **D-SQLP-2** | First procedures (`filter_lt`, `sum`, `group_sum`, `margin`) as inlined R2IL call sequences (`lance-graph-r2il::procs`); `FoldDialect` wires `IntOr` and adds a fused mode (mask-risc `fuse`) beside the in-place mode | Shipped (#1484; 8 tests, six disable runs red; probe suite unchanged) | scalar-reference parity; disable runs red; both modes keep the same rows, fused holds ternlogs |
| **D-SQLP-3** | Benchmark: direct ndarray vs hand-built `Program` vs interpreted procedure | Queued | interpreted ≤ 1.05× hand-built at 65,536 and 1M rows (pre-registered) |
| **D-SQLP-4** | Build-time generator: declared procedure → Rust with const-generic opcodes | Queued, gated on D-SQLP-3 | ≤ 1.05× direct ndarray; no interpreter dispatch in the hot loop |
| **D-SQLP-5** | quack, `plan_eval`, SAP binder lower through the procedures | Queued, gated on D-SQLP-3 | byte-identical `mask_risc::Program` for every pinned case; lance-graph-java first gets a `Program`-level test (today's `lowering_convergence` compares row counts); quack's `sql_null_3vl.rs` cases pass through the procedure path per mode (`MinI32`/`MaxI32` cases after W7 `MIN`/`MAX`) |
| **D-SQLP-6** | lance-graph-java `sql()` membrane (one Panama call, value records); parser decided 2026-12-29: `sqlparser` in `lance-graph-sql-quack` | Queued | `ApiSurfaceTest`; no row-proportional Java allocation; `AllTests` on JDK 28 |
| **D-SQLP-7** | Backlog: refused fold opcodes and i64/f64/decimal/date lanes (mask-risc first); scalar `IntAdd` (`FoldDialect` only); NULL predicate extensions (literals, `COALESCE`/`NULLIF` in predicates) | Queued (per item) | population items: parity on every realization row; scalar items: scalar test, `Addr`/`Addr` refusal kept |
| **D-SQLP-8** | Mint `0xC400` / `0xC401` in `ogar-vocab` | Queued (OGAR request) | provisional notes replaced; no persisted GUID before |

## D-KEY16 — contiguous fast path for the 16-byte key match (2026-10-11)

Plan: `.claude/plans/key16-contiguous-match-v1.md`.

| D-id | Deliverable | Status | Gate |
|---|---|---|---|
| **D-KEY16-0** | Plan + board rows | Shipped #1475 | — |
| **D-KEY16-1** | `ternary_match_strided16_to_mask` in ndarray's `simd-masking-parity` (strides 16/20/32/512, offsets 0..15, care bytes 12..16, tails) | Shipped (ndarray #356) | green on the current kernel on every realization row; a wrong reference turns it red |
| **D-KEY16-2** | `examples/key16_match_probe.rs`: current kernel vs contiguous path vs AVX-512 gather at 65,536 and 1M rows | Shipped (ndarray #356, balanced timing #357); gate verdict for D-KEY16-3/-4 not yet recorded on this board | answers identical before timing; median of 101; avx512 and avx2 reported separately |
| **D-KEY16-3** | Stride-16 path in the kernel, facade only | Queued, gated on D-KEY16-2 (≥ 1.5× on avx512 AND avx2, no regression at strides 32/512) | parity green; codegen witness unchanged; two disable runs red |
| **D-KEY16-4** | AVX-512 gather for strides > 16, behind the facade | Queued, gated on D-KEY16-2 (≥ 1.2× at strides 32 and 512) | other backends still take the old path, asserted |
| **D-KEY16-5** | Consumer verification: mask-risc, quack, dir-sim tests + Identity CI names; dir-sim `subtree` timing before/after | Queued (after the ndarray merge) | no consumer source change; timing recorded with method |

## D-DSV — dir-sim address planes kept apart (2026-10-11)

Decision 1(c): observed claims, provisioning conflicts and delivery are three questions.

| D-id | Deliverable | Status | Gate |
|---|---|---|---|
| **D-DSV-1** | `validate::provisioning_conflicts`: every present object's claims, separate from `address_owner` / `address_recipient` / `validate` | Shipped (#1477, #1480) | `tests/provisioning.rs`: delivery unchanged, conflict reported, silence half; two disable runs red |
| **D-DSV-2** | A mail-enabled group's secondary SMTP proxies are in the Exchange address space (a group without a primary SMTP address claims them only in the provisioning plane): mail to them reaches the group (`address_owner` / `address_recipient`), and an object sharing one is an `AddressConflict` | Shipped #1483 | `tests/provisioning.rs`: `mail_to_a_groups_secondary_proxy_reaches_the_group` red before; `a_groups_secondary_proxy_claims_its_address` re-pinned from owner to conflict; `a_non_mail_enabled_groups_proxy_is_only_a_provisioning_claim` red before (Codex P1) |

## D-DSP — dir-sim history that survives a restart (2026-10-11)

Plan: `.claude/plans/dir-sim-persist-v1.md`.

| D-id | Deliverable | Status | Gate |
|---|---|---|---|
| **D-DSP-0** | `StoreImage` + `VersionStore::image` / `restore` (dir-sim, no I/O) | Shipped (#1473) | P-W3-0: round trip answers every read the same; damaged image refused |
| **D-DSP-1** | `VersionStore::revert(current, earlier, evidence)` — undo as a version | Shipped (#1473) | the revert's view equals `earlier`'s |
| **D-DSP-2a** | `log`: verified append-only batches of a `StoredImage` (pure, no I/O); torn saves refused; explicit prefix read | Shipped (#1482) | two-batch restore reads the same; four torn-save shapes refused; five disable runs red |
| **D-DSP-2** | Lance writer/reader crate for `StoredImage`: logical versions in verifiable append-only batches (one batch = one Lance commit), torn saves refused | Shipped (#1485; `lance-graph-dir-sim-lance`, one batch = one Lance append) | two saves restore to the same reads; missing dataset = empty log; stale writer writes nothing (create and append); torn batch refused at restore; out-of-order batch refused |
| **D-DSP-4** | `StoredImage` + `RuleRegistry` (exact `(name, version)`) + `restore_stored` + read-only `History` (decision 2(a)) | Shipped (#1481) | unknown rule refused, never substituted; history still reads; disable runs red |
| **D-DSP-3** | `ViewActors` (W-2) + `from_graph` groups (wishlist #19) in dir-sim | Shipped (#1473) | disable runs red |
| **D-DSP-3b** | `GroupRoles::from_policy`: grants read from one version of OGAR `GroupRolePolicy` (decision 4(b)); never-named = unread, all-revoked = read with no roles (5(a)) | Shipped #1486 | policy test red without `from_policy`; dropping empty groups fails it |

## D-LBL — labels of a concept, pulled through the plug (2026-10-11)

Plan: `.claude/plans/concept-labels-hotplug-v1.md`.

| D-id | Deliverable | Status | Gate |
|---|---|---|---|
| **D-LBL-0** | Decision record, board rows, corrections (mapping in the consumer plug; no executor lists) | Shipped #1472 | — |
| **D-LBL-1** | `ogar-vocab` label rows + concept × language `LazyLock` index; seed `0x0103` (de pref Zeiterfassung, de alt Stundenzettel) | Queued (OGAR PR) | one preferred per (concept, tag); roles disjoint; concept in `CODEBOOK` |
| **D-LBL-2** | `Activation::with_labels` + `label()` / `alt_labels()`; `OgarAuthority::activate` fills plugged concepts only | Queued | unplugged concept's labels absent; missing language → `None` |
| **D-LBL-3** | Build-time activation for customer binaries (generated constants, labels included) | Queued | the binary links only `lance-graph-contract` |
| **D-LBL-4** | Per-consumer `LabelSpec` + default `activate_with_labels` (non-breaking) | Queued (when a volume problem is measured) | `activate()` output unchanged; spec `["de"]` yields no `en` rows |
| **D-LBL-5** | TTL reader keeps language tags (`ogar-from-schema`) | Queued | a tagged `rdfs:label` reaches the label rows with its tag |

## D-HPR — V3 mandatory; reading from the plug only (2026-10-10)

Plan: `.claude/plans/v3-mandatory-hotplug-reading-v1.md`.

| D-id | Deliverable | Status | Gate |
|---|---|---|---|
| **D-HPR-0** | Ruling + plan + caller inventory | Shipped (#1464) | — |
| **D-HPR-1** | Contract modules (`ocr`, `aiwar`, `nan_projection`, `soa_graph`) take the reading as a parameter | Shipped (#1464; 4 `_with`/`_plugged` forms, disable runs 4/4 red) | new form returns the handed reading even where `classid_read_mode` disagrees |
| **D-HPR-2** | Canon domain readings move into `OgarAuthority::concept_override` | Shipped (#1465; 5 concept arms, red with an arm removed; codex P1 fix: canon domains also activate through the public `activate` path) | `read_mode_for(concept)` == today's `classid_read_mode(<V3 classid>)` per domain |
| **D-HPR-3** | Consumers move (lance-graph, q2, MedCare); `classid_read_mode` deprecated | Queued (2026-10-11 census: MedCare has 0 callers; q2's are offline bake mints; deepnsm-v2 is blocked on a concept mint, not code) | no NEW reading selected through the table (rule 5 keeps stored keys readable) |
| **D-HPR-4** | `0x1000` / render prefixes documented as deprecated, kept (no eviction) | Shipped for `0x1000` (#1464; doc notes on `CLASSID_*_V3` + `classid_read_mode`); render prefixes, `NodeGuid::read_mode` and OGAR/q2 sites still carry no note | — |
| **D-HPR-5** | Stored legacy keys keep resolving; a `SlabDeclaration` may override for its own data; no forced removal | Holds today (status quo). Caveat: a `SlabDeclaration` overrides `value_schema` only, never the tail, so it cannot protect a V1/V2-tail slab (`hotplug.rs:231-257, 392`) | — |
| **D-HPR-6** | No V1 default for an unknown classid; `guid-v3-tail` not a gate | **6a** Shipped #1490 (un-gated: `guid-v2-tail`/`guid-v3-tail` are empty names, `new_v2` + the five V3 constants + `codebook` unconditional, the panic arm gone; scope ruled 2026-10-11: the 128-bit opt-in — identity and edge facet as 16×u8, lo = is_a, hi = part_of — is not touched, and the new guard `v3_mint_is_the_128_bit_facet` pins that a V3 mint is byte-identical to `FacetCascade` for key and edge; a byte-swap in `new_v2` turns 2 of its tests red). **6b** Queued — unknown classid → error. Decided 2026-10-11: go, staged after 6a, D-HPR-3 and a stored-classid check | unknown classid → `NoReadingFor` |
| **D-HPR-7** | Storage readings leave the concept key: out of `concept_override`, into the slab's `SlabDeclaration` or the owning consumer's plug (O3, decided (a) 2026-10-11) | Shipped (#1474; the five domain arms removed; the domain models differed from plug-and-play only in `value_schema`, which `SlabDeclaration` overrides; tests red before, green after) | a non-Odoo plug of `0x0202` reads `PLUG_AND_PLAY_V3`; Odoo's slab still reads `ERP_V3` |
| **D-HPR-8** | A plug that asks only for a reading succeeds (reading is not a capability; decided 2026-10-11) | Shipped (#1474; `OgarAuthority::activate` skips the capability join when `covered` is empty; ids still must be minted; red before the fix with `NoCapabilitiesFor(0x0103)`; disable run turns the twin red) | `[0x0103]` with `covered: &[]` → `Ok`, `PLUG_AND_PLAY_V3`; with a covered capability → refused as today |

## D-XGP — Cross-glove business parity: Odoo × SAP over one Quack algebra (2026-10-10)

Plan: `plans/cross-glove-business-parity-v1.md`. Board entry: `entries/2026-10-10-d-xgp-0-cross-glove-inventory.md`.

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| **D-XGP-0** | Read-only inventory across lance-graph, OGAR, ruff, odoo-rs, lgj, SIMAF | Shipped (analysis) | every row carries `file:line` at the pins in plan §0 |
| **D-XGP-1** | ~~`lance-graph-contract::glove` types + laws 1–5~~ ⊘ superseded (plan §C): CATS `impl Binder` (dir-sim `UserBinder` shape) + registry canonical-name front | Shipped (#1448; fixture URIs, superseded by the authority basis per plan §C.9) | probe Q1: canonical-name path gives the same `Col`s, `Program` and sums as `CatsQuery`; N-a..N-d |
| **D-XGP-2** | ~~`BILLABLE_WORK_ENTRY` basis v1 in `ogar-class-view`~~ ⊘ superseded: canonical attribute URIs for `0x0103` fields ⊘ superseded (§C.9, lockstep deprecated): SAP/Odoo `HotPlug` consts + native-field mapping onto OGAR's promoted `BillableWorkEntry` (13 `ClassView` positions) | Shipped (#1455; `lance-graph-glove-parity::basis`: plugs refuse `NoCapabilitiesFor(0x0103)`, 9 claims all `Hypothesized`; open: temporal role, an OGAR change) | probe Q2: shared `entity_type_id` per field; one-sided fields resolve `None` on the other side |
| **D-XGP-3** | `lance-graph-glove-parity` probe: P1–P4, N1–N7 ⊘ first rung (§C.9.2): SAP `billing_indicator` → `billable` Converted via derived lens `lance-graph-sap::bind::BILLABLE` | Shipped (#1459; first `Converted` claim). ⊘ "9/12 edge targets unminted" was a misreading: they lack only a SHARED codebook id; a classid is `domain(8)|appid(8)|concept(16)`: domain immutable, appid ≡ concept byte (`0xDDCC` = domain:appid), 64k handed out per domain:appid (§C.9.3); reversing `render_classid` audited and ruled out (§C.9.4). Next: anchor `performed_by`/`tenant`/`duration`/work date on WoA's own concepts | equal `Program`s for literal-free queries; N1/N2/N5/N6 red without the conversion |
| **D-XGP-8** | WoA anchors: `TimeSheet` claims `performed_by` / `duration` / `tenant` (§C.9.5) | Shipped (#1460, OGIT correction #1462; all `Hypothesized`; finding: OGAR `WoaPort` pins `0x0103` on `TimesheetActivity`, the description row; `ogit.WorkOrder:TimeSheet`/`User`/`Tenant` are minted in OGIT but have no OGAR id or `WoaPort` alias; "Stundenzettel" is a DTO label of TimeSheet) | each glove claims each anchor once; two-sided WoaPort pin |
| **D-XGP-4** | Odoo analytic-line pivot + behavior classification (Odoo session) | Queued | pivot validates; mapping `unit_amount` as Exact is rejected |
| **D-XGP-5** | Report `Catalog` from `CanonicalBasis` | Queued | one report plan, identical cells over both lane views |
| **D-XGP-6** | lgj ↔ quack convergence cases for canonical-bound queries | Queued | `lowering_convergence.rs` byte-equality per case |
| **D-XGP-7** | SAP behavior oracle | Blocked (no SAP runtime or trace) | behavior parity stays UNPROVEN until it exists |

## D-ART — Algebraic recipe table over concepts and terminals (2026-10-08)

Board entry: `entries/2026-10-08-algebraic-recipe-probe.md`. A linear canonicaliser and a static guarded recipe table reduce (concept, transformation chain, terminal) to the minimal work; affine transforms of `CrossPowerSums`; projected order statistics of `m`-fold families.

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| **D-ART-1** | Recipe table: constants, centre phasor, isotropic invariant, origin norm, sector quantile, vertex phasor, summary affine, materialise; PowerSums affine chains; order statistics by generate/analytic/profile LUT/sector permutation; lookup cost | Shipped (probe; `CrossPowerSums` affine transform proposed for ndarray) | 36,000 cases equal the materialising oracle; summary path bitwise equal in `i128`; dropping the isotropy guard, the half-turn fold, the rank reversal, the half-sector split, the population refusal or the general `‖L‖_F²` each fails |
| **D-ART-2** | Sector permutation on `ndarray::simd::PhaseLut`; all-order-statistics timing; power-sum fold cost by ingredient; cross-check of the shipped `checked_affine` | Shipped (probe; split-accumulator fold proposed for ndarray) | E-LUT within `(r+e)·lerp_error_bound()` on every rank, and `nearest` instead of `lerp` fails it; the five folds give equal sums; the shipped `checked_affine` equals the probe's transform. Entry: `entries/2026-10-08-recipe-probe-phaselut-foldcost.md` |

## D-PHT — Phasors without transcendental calls (2026-10-08)

Board entry: `entries/2026-10-08-phasor-trig-probe.md`. Native `sin_cos`, a `u32`-turns phase LUT, CORDIC and complex recurrence on Wankel apex coordinates and coherent interference, plus an amplitude-bounded exact early exit.

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| **D-PHT-1** | Phasor evaluation: f64/f32 `sin_cos`, LUT nearest/interpolated, CORDIC, recurrence, ndarray `vml`; two-wave closed form; amplitude-bounded early exit with LUT error and exact fallback | Shipped (probe; LUT + integer phase proposed for ndarray) | Wankel invariants to 1e-11; early exit equals the full fold on every detector; dropping the remaining amplitude, the LUT error or the signed cast each fails |

## D-MHB — Centre-surround response without a raster (2026-10-08)

Board entry: `entries/2026-10-08-mexhat-bucket-cascade-probe.md`. Popcount stacking, quantised DoG and exact early exit against direct window geometry; no wavefield, no raster.

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| **D-MHB-1** | Mexican-hat response: direct geometry (D), ring buckets (E), bit-sliced weight planes (F), per-row choice (G), mask-risc lane (B), exact-bound early exit (H) | Shipped (probe; R-MHB-1 OPEN: blocked on a 2-D window operand mask-risc's IR lacks, and F alone would bring back the 2.5× worst case Q removes) | D = F = G = B = full scan asserted on every centre; H equals the full decision on every query; one zero crossing, one minimum, symmetry; dropping the unvisited-row bound decides 52 / 512 wrongly |
| **D-MHB-2** | Per-query D/F choice from the exact window count (Q); early exit over D rows (HD) and after a per-query choice (HQ) | Shipped (probe; Q proposed with R-MHB-1) | Q = D for cuts 0, 100, ∞ on every centre; HD/HQ decide as H after the same rows; a D row dropping one cell fails Q. Entry: `entries/2026-10-08-mexhat-df-choice.md` |

## D-RPF — Mask × fold over projections of resident bytes (2026-10-08)

Plan: `.claude/plans/2026-10-08-resident-projection-fold-mask-v1.md`. Mask = admissibility, fold = one terminal, CE64 register = one instruction; no materialised hop between them.

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| **D-RPF-0** | Pearl3 / Epi5 / mantissa predicate over `MaterializedEdges` via `MatchFacet16Strided`, threshold as ≤ n+1 patterns | Shipped (#1413; test-pinned, `mask-risc/tests/resident_ce64_predicate.rs`) | equals CE64 accessors; wrong-bit care disagrees; unnamed fields silent; both windows stay inside the 32 B tenant |
| **D-RPF-1** | Law tables → per-recipe ternary pattern set (≤ 24 × 8), run under an admission plane (class, rail, generation, provenance) | Queued | equals `measure_declared`; dropping one code loses exactly its rows; removing the admission plane admits a v1 row |
| **D-RPF-2** | Census of eligibility and read-set classes on a real population | Queued | classes/rows reported; near 1 drops D-RPF-3; no population-sized seen-set |
| **D-RPF-3** | Exact read-set dedup per CE64 instruction, key incl. handle context | Queued (after D-RPF-2) | removing cohort from key changes a result; dedup-then-fold equals per-row for Count/Sum/Avg |
| **D-RPF-4** | Population revision as one `(Σw, Σw·f)` fold | Blocked (4 decisions; T1 LUT-weighted strided sum gap) | normative choice vs pairwise chain; c = 255 cap first |
| **D-RPF-5** | Moore tenants 18..20 under a declared `SlabReading`; per-slot masks | Blocked (`SlabReading` decision) | sign-triple consumer refuses Moore lanes through the declared reading |
| **D-RPF-6** | Tile skip on zero gate measured on resident-row predicates (capstone pt 3) | Queued | identical answers; dead-tile beside dead-word fraction |
| **D-RPF-7** | Rank spectrum of the 256×256 palette distance LUTs | Queued (measurement only) | reported; never a fold |
| **D-RPF-CONF-0** | Confidence surface: Rust vs exact integer form, (255,255), zero-weight identity, c=255 candidates, census of live revision laws | Shipped (#1424; measured) | T1 three one-code f32 deviations; (255,255) → (0,0); 24 defs → 7 laws → 4 behaviours; G1 open (`entries/2026-10-09-d-rpf-conf-0-confidence-surface.md`) |
| **D-RPF-TABLE-1** | Cost of `NarsTables` resolutions B1..B16 vs exact revision A: surface, replay drift, decision flips, throughput | Shipped (#1426; measured); G2 follow-up: law-A load-bearing fixture + frequency-bar rationale without B1's constant (#1440) | B1 2.2–4.4× hot replay, 37.9% verdict flips; no Bn decision-stable; A wins cold; law-A fixture 210 → 64 flips, B1–B8 miss it, B16 agrees (`entries/2026-10-09-d-rpf-table-1-fast-path-cost.md`) |
| **D-RPF-P5** | NARS ↔ Beta correspondence on the CE64 surface: Jeffreys identity, unit-evidence stall, duplicate inflation, variance coarseness, 255 unreachable | Shipped (#1440; tests only) | E1 exact for k = 1, k = 2 distinguishable; E2 stall at c = 244 after 20 unit obs; E2b 12-row stall table; E3 4 copies → sd 2.04× too small; E5 max revision code 254; ceil-rounding disable turns E2/E2b/E5 red (`entries/2026-10-10-d-rpf-p5-nars-beta-correspondence.md`) |
| **D-RPF-8** | Boundary: mask-risc never executes CE64 instructions; no VSA on this path | Queued (doc) | review-enforced |
| **D-RPF-9** | Fold-Join deforestation probe: resident ∧ resident, predicate chains gated/ungated, CE64 in place, strided pattern merge | Shipped (probe; R2/R3/G1–G3 proposed) | every arm equals the oracle; care-shift fires, non-care rewrite silent; merge precondition refuses conflicting cares |

## D-CTX — Palette texture proof ladder: fieldless first, rendering only if needed (2026-10-06)

Pixel/tile position = geometry; `PaletteState(u8)` = material (needle); `FisherZTable[a,b]` = relation (distribution); activation (SPOFC / energy) is a separate, orthogonal reading. Surfels and fields stay virtual unless a differential forces them. Round order is operator-set; one round per PR.

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| **D-CTX-0** | Fieldless local interaction: center Morton code → checked neighbour → resident byte → one Fisher-Z i8 read → immediate fold; `activation × Σ R_local` into a resident strength register | Shipped (#1353) | `cognitive-shader-driver/examples/fieldless_local_interaction_probe.rs`; fieldless = materialized oracle (fixture + 64 random tiles); 0 heap allocations in the step (oracle: pairs 672 B, relations 168 B, field 128 B); Morton neighbours = row-major geometry (84); per-neighbour delta = `table[n,new] − table[n,old]`, non-neighbours unchanged; identity by address (poisoned diagonal changes nothing); gated lanes unchanged; three visit orders equal; i32 register is sufficient for the z sum; 11 tests, 5 disable runs red |
| **D-CTX-1** | Virtual surfel reading over a 16 × 16 tile (all 256 ordinals): per pixel `(W, Σ = Σ w·d dᵀ)` read from the center↔Moore-neighbour Fisher-Z codes, consumed immediately | Shipped (#1357) | `cognitive-shader-driver/examples/virtual_surfel_probe.rs`; streamed readings = materialized `Vec<SurfelReading>` (2 fixtures + 32 random tiles × 2 identity weights); 0 heap allocations (oracle: pairs 29,760 B, relations 3,720 B, surfels 4,100 B); Morton = geometry (1,860 visits); position = address, a moved patch keeps its reading; swapping two ordinals changes the result; diagonal mutant caught; a stripe orients Σ along itself and turns with it, and `identity_weight = 0` flips it (the identity weight is an explicit argument, not a constant); gated pixels yield no surfel; all readings PSD, 256/256 SPD on the permutation tile; 10 tests, 7 disable runs red. Shared carrier moved to `examples/support/fisher_relation.rs` (D-CTX-0 unchanged, same law generation) |
| **D-CTX-2** | Isotropic Gaussian/EWA accumulation from virtual surfels: `s = (Σxx+Σyy)/2W`, `Σ_fp = ewa_sandwich(√s·I, I) = s·I`, `A = activation·W/2032`, 7 × 7 clipped window into a transient 2 KB field; footprint evaluator probe-local; identity weight 254 (operator DECISION 2026-10-06) | Shipped (#1357) | `cognitive-shader-driver/examples/ewa_render_probe.rs`; fused = materialized `Vec<Surfel>`→`Vec<Gaussian>`→field bit for bit (18 tiles); fused = independent closed-form gather within 1e-12·max (measured 6.7e-16); fused path 0 allocations (materialized: surfels 4,100 B, gaussians 8,200 B); sandwich = `s·I`, SPD, and scales an anisotropic Σ by `s`; footprint = closed-form isotropic Gaussian (≤ 1e-14 rel.); field total = Σ amplitude × own window mass, window mass ≤ 1.001, interior ≥ 0.99, total ≤ input activation; zero activation renders nothing; replay exact, law and palette both matter; 8 tests, 6 disable runs red. Surfel reading moved to `examples/support/virtual_surfel.rs` (D-CTX-1 unchanged) |
| **D-CTX-3** | Anisotropic Gaussian/EWA accumulation: footprint `Σ_fp = ewa_sandwich(Σ̂'^{1/2}, I)` with `Σ̂ = Σ_c/W` and eigenvalues floored at ½ (the law's own minimum isotropic scale, since every Moore offset has `|d|² ≥ 1`); isotropic readings collapse onto D-CTX-2 | Shipped (#1361) | `cognitive-shader-driver/examples/ewa_anisotropic_probe.rs`; fused = materialized bit for bit (16 tiles); fused = independent rotated closed-form gather (own eigen-decomposition) within 1e-12·max, measured 6.7e-16; isotropic readings give D-CTX-2's footprint (≤ 1e-14) and an all-isotropic tile renders as D-CTX-2 (196 surfels); a stripe spreads the render along itself (var x 0.886 vs y 0.499), turns with it, and its peak equals `A/(2π√det Σ_fp)`; without the floor a thin footprint holds > 1.3 of its mass (manufactured evidence) and cross code −127 gives a singular Σ̂, with it every footprint ≤ 1.001; the law never yields an isotropic scale below the floor; i8 quantization: worst 1.11° orientation and 1.27 % eigenvalue error over 2,672 anisotropic surfels (pinned 1.5° / 2 %); no BF16, no Σ codebook, `PaletteState` not widened; 0 allocations; 8 tests, 5 disable runs red. Isotropic law moved to `examples/support/ewa.rs` (D-CTX-2 unchanged) |
| **D-CTX-4** | One read-only measurement over the D-CTX-2 surface: strongest boundary, central-difference gradient argmax over the inner region `5..=10` (pixels whose value and difference cannot see the tile edge: footprint radius 3 + Moore 1 + difference 1), ties to the smaller Morton code; returns a 32-byte `BoundaryWitness { at, magnitude, gx, gy }`, no field | Shipped (#1364) | `cognitive-shader-driver/examples/boundary_measure_probe.rs`; streaming (Morton order, one register) = materialized row-major `Vec` + explicit argmax on 6 rendered fields and a synthetic one; 0 allocations (materialized 1,152 B); a material boundary is found within a pixel of the palette change, points across it (gx > 10·gy) and turns with it; a uniform tile reads flat (2.0e-14 against field max 255); the rendered boundary response changes deterministically with the signed pair-law code (negative-code pair 25.18 > mid-negative pair > positive-code pair 5.37; an observation about the rendered surface, no epistemic or semantic strength derived from it); tie-break checked on a tied set where row-major and Morton pick different winners; field unchanged by measuring; 7 tests, 5 disable runs red (incl. region widened by one pixel → uniform tile no longer flat). `pair_with_code` moved to `support/fisher_relation.rs` |
| **D-CTX-5** | Morton/HHTL visit order vs row-major for the D-CTX-2 render: four orders (Morton = nibble-trie DFS = D-CTX-2's own, row-major, 4 × 4 tiled, reversed); addressing via the contract's `Morton8x8` (= `FacetTier::morton`), palette never read as a coordinate | Shipped (#1367) | `cognitive-shader-driver/examples/morton_order_probe.rs`; every order a distinct permutation; 7 × 7 footprint neighbours via the code = geometry over the whole tile; Morton order = D-CTX-2 bit for bit; **`f64` scatter depends on the visit order at the last bits** (row-major 134, tiled 85, reversed 181 pixels changed, ≤ 1.1e-15), so the order is part of that render's replay identity; an `i64` accumulator at 2⁻³² is order-free (identical bits for all four orders on 10 tiles) within 1.4e-9 of `f64` (bound 49·2⁻³³); trie ascent per step: Morton = tiled = reversed 1.0588 (270/255), row-major 1.2471, so `nibble_climb` cannot separate block-finishing orders; 0 allocations; 7 tests, 4 disable runs red, 1 equivalent mutant (round-per-add on the 2⁻³² grid equals integer summation) |
| **D-CTX-6** | Measurement → observation → `GadamerRevision` → replay over the D-CTX-2 surface: belief = `InterpretiveHorizon<(), [u64; 4]>`, one bit per pixel (roots = observed, claims = observed material boundary); the D-CTX-4 witness is presented as an inherited interpretation with no root, an observation reads only the resident palette (pixel + Moore neighbours) and is one new root; `delta.resulting` adopted only on `IncreaseEligible` | Shipped (#1367) | `cognitive-shader-driver/examples/observation_revision_probe.rs`; every inner pixel's rendered witness, presented to a horizon already holding observations, is `Reinterpretation`/`NoIncrease` and moves nothing; every observation is `HorizonExpansion` or `IndependentConfirmation` and the adopted claims equal an x/y palette oracle on 5 tiles; the render points at (5, 5) with |g| 1.65 when the only material change is at x = 2, outside the inner region, and the observation records a negative; two Fisher-Z laws render different fields but give identical final belief; replay is identical, `revision_index` = steps, and re-presenting every observation is `Echo`; one loop step allocates 0 B. Measured, not claimed useful: the steepest rendered pixel on the split tile is (6, 7), one pixel off the material boundary (x = 7, 8); steering by the render covers the 12 inner boundary pixels at step 24 vs 34 row-major, but quadrants at 35 vs 34. 7 tests, 5 disable runs red (adopt every revision; render claims a root; observation claims what was pointed at; ancestry forgets roots; wrong oracle). `strongest_boundary` moved to `support/boundary.rs` with an address-predicate variant |
| **D-CTX-7** | `GadamerRevision` as a candidate evidence writer of EpistemicState5 (`ISS-NO-EVIDENCE-WRITER-FOR-EPISTEMIC-STATE`): one `MailboxSoA` CE64 row, start-of-cycle copy via `MailboxSoaView`, encounters → revision → declared versioned transition (V1: 3 → 7 on ≥ 2 admitted `Differs` roots; 7 → 3 on `ContradictionPreserved`), `write_row` in k, read in k+1; bits 59..63 written as one joint code | In PR | `cognitive-shader-driver/examples/revision_epistemic_writer_probe.rs`; codes `3, 3, 3, 7, 3` / eligibility `OBS, OBS, OBS, OBS\|STRATIFY, OBS` over render-only, one source, two sources, complete Same check; 360 rendered witnesses never move the code; one source repeated is one root; a Same reading is not support; V2 refuses what V1 accepts; only bits 59..63 move; every write a declared `EPI_LAW` code; LE restart; 0 allocations; a complete check counts only its differing roots (1 does not promote, 2 promote under V1 only); cross-cycle corroboration pinned as missing; 12 tests, 8 disable runs red. Entry: `entries/2026-10-07-ctx7-revision-writer-for-epistemic-state.md` |

## D-MORTON — Checked 8:8 Morton address arithmetic (2026-10-06)

Entry: `entries/2026-10-06-morton8x8-checked-address.md`. Own substrate arc, not a GSO proof step; follows D-GSO-2 (#1346).

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| **D-MORTON-0** | `lance_graph_contract::morton8x8::Morton8x8`: checked neighbour on the code, trie ascent from XOR; the #1346 Moore step on a Morton lane reading | Shipped (#1348) | code = `FacetTier::morton` and round trip (all 65,536); Moore and wide offsets = decoded geometry; climb = `NiblePath::common_prefix_depth` oracle; 521,220 visits pinned with climb counts 344,064 / 132,096 / 35,904 / 9,156; 4 × 4 subgrid = code < 16 (84 visits); Morton reading of `Register128` gives the row-major Moore step; 5 disable runs red |

## D-GSO — Global Sudoku replayable orchestration (2026-10-06)

Plan: `.claude/plans/2026-10-06-global-sudoku-replayable-orchestration-v1.md`. One D-id per §18 proof step; no ABI, bit or write-path change is authorized by the plan.

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| **D-GSO-0** | P0: the wiring map itself (layers, exemplars #1336/#1337/#1342/#1343, guardrails, falsifiers) | Shipped (#1345) | docs only; no ABI change |
| **D-GSO-1** | P1: make the #1344 DAV × EWA × revision probe causally end-to-end | Shipped (#1344) | bypassing the revision leg must change or fail the replay result (plan §14) |
| **D-GSO-2** | P2: one-hop Moore local-plasticity probe (neighbour mask → ordinal → 8:8 relation → immediate fold) | Shipped (#1346) | `cognitive-shader-driver/examples/moore_plasticity_probe.rs` over `Register128` (4 × 4) with the existing `PalettePerturbation::hop`; 6 tests (mask = geometry, 84 visits; fold = pair-list oracle; synchronous; gate; one hop; replay), 4 disable runs red |
| **D-GSO-3** | P3: global ontology agreement/disagreement probe (mammal fixture) | Shipped (#1350) | `cognitive-shader-driver/examples/ontology_agreement_probe.rs`: `NiblePath` hierarchy + `ontology_warrant::Quorum`/`SourceVerdict` folded per observation into local (self + siblings), up (ancestors), down (descendants); binary-entropy tension; all four cells + unknown reached; 6 tests, 5 disable runs red |
| **D-GSO-4** | P4: entropy × topology routing probe | Shipped (#1351) | `cognitive-shader-driver/examples/entropy_topology_probe.rs` = F-ECG-1 and F-ECG-2 at probe level (F-ECG-3 open: no real corpus carries topology bits yet): bits 59..60 read through `BandDeclarations::project_truth` (topology lens, asserted provenance), known-share census as competence, `SettlementSignals::cell`, §4b walker route; equal measured entropy (0.8167 bits) → Crystal vs Glass; 6 tests, 4 disable runs red |
| **D-GSO-5** | P5: first recipe quartet over existing primitives | Shipped (#1355) | `cognitive-shader-driver/examples/recipe_quartet_probe.rs`: four `match`-arm recipes over `Quorum::observe`, `Quad8::fold_product`, `Morton8x8` + `PalettePerturbation::hop`, `GadamerRevision::revise` (verdict left `NotRun`: removing the new roots is tautological, so the counterfactual moves to P7); a thread-local counting allocator shows zero allocations per recipe (no instruction vector); `ProbeRecipe` is its own type, not a shipped `recipes` ID; ordinal meanings not canonized; no Pearl projection (P7) and no selector (P6); 7 tests, 6 disable runs red |
| **D-GSO-6** | P6: deterministic, versioned recipe selector | Shipped (#1358, #1362, #1365, #1368); sequence-aware coverage: In PR | `cognitive-shader-driver/examples/recipe_selector_probe.rs`: `SelectorPolicy::select(state)` is a pure `const fn` over a declared 4-fact `EpistemicState`; V1 = §11 order (fold, bound, local, revise), rests only on the settled state; V2 swaps two steps (differs on 2 of 16 states); a recorded `Selection` (policy + state) replays under its own policy; every cycle rests in one step per open condition and replays identically; the version covers selection only, not recipe implementations (§13 digest open); 5 tests, 5 disable runs red. Follow-up: `new_encounter` is derived from the world (revising would still change a horizon mask; equals `revise` changing it on a 2-bit universe; rootless revisions included) and the `Revision` recipe writes `GadamerRevision`'s `delta.resulting`; dropping that write never rests; `unresolved_tension` cannot drive `local_disagreement` (never cleared); the other three facts are still stand-ins; 14 tests, 10 disable runs red. Follow-up 2: `local_disagreement` = `unresolved_tension \ interrogated`, where `interrogated` is the coverage `MooreInterrogation` writes (tension itself never cleared); a revision adding a new contradiction reopens it; dropping the interrogation write never rests; `observations_pending` and `frontier_bounded` remain stand-ins; 17 tests, 15 disable runs red. Follow-up 3: `new_encounter` renamed `revision_pending` (revising would change the horizon); `observations_pending` = arrived verdicts > verdicts the `Quorum` counted (silence included; `speaking()` would never rest on a silent source); dropping the fold write never rests; coverage stays per tension bit (new evidence on a covered bit does not reopen); `frontier_bounded` = a recorded `Quad8::fold_product` frontier exists for the current candidate space (a changed space reopens it; an empty frontier is bounded); no stand-in fact remains in the wired cycle; 25 tests, 25 disable runs red. Follow-up 4: coverage is sequence-aware (D-GSO-8 rule): `present(encounter, seq)` refuses a `seq` not greater than the last and stamps contradiction bits; `MooreInterrogation` records the covered `seq` per bit; a tension bit reopens when never covered or when newer evidence arrived; 28 tests, 6 new disable runs red |
| **D-GSO-7** | P7: reasoning-band earning and downgrade | Shipped (#1360) | `cognitive-shader-driver/examples/reasoning_band_probe.rs`: `ReasoningBand` (bits 61..63) read only via `band_reading::project_band`; earned one rung per executed passing proof under the shipped Pearl `CausalMask` (SO majority → Association, PO intervention trial passed → Causal, SPO removal attack passed → Counterfactual), outcomes executed from trial data and never supplied, no skipping, `NotRun` never raises; failed test, contradicting `Quorum` (minority caps at Association, majority drops to Surface) and `simpsons_paradox_risk` lower it; replay gives the same edge bits; unreadable provenance / undeclared / band-absent refuse; ladder and thresholds are policy pins; 7 tests, 10 disable runs red |
| **D-GSO-7a** | P7a: the reasoning band as a relational certification (supersedes the meaning of D-GSO-7's rungs; #1360 unchanged) | Shipped (#1369) | `cognitive-shader-driver/examples/relational_certification_probe.rs`: a reading declared per class over bits 61..63 (`0 Open, 1 Associated, 2 Related, 3 Contributes, 4 CausalCandidate, 5 Causes`, 6..7 refuse; a class declared under the historical reading refuses the same bits); contracts are integer folds over unit masks + `causal_audit::SupportLedger` (2 distinct sources; the robustness mask only refutes; `Causes` = 2 distinct `InterventionBacked` sources + executed randomized arms); `entails` is an explicit table equal to `code >=` on 0..=5 only; repetition, observational effect size, the inference mantissa and confounded observational data never raise or demote past their contract; exhaustive 2,500-model family: 0 chain violations with scoped association, 10 with marginal (Simpson); sibling specificity and removal (overdetermination) are shown not to be rungs; only receipts recorded at or before the model's seal count, so a later receipt cannot change an earlier seal's replay; 13 tests, 12 disable runs red |
| **D-GSO-AFF-0** | Affordance measurement: `CausalEdge64 × RecipeLaw[0..63] → EligibleRecipes: u64` | Shipped (#1370) | `cognitive-shader-driver/examples/affordance_measurement_probe.rs`: bits 59..63 read as one EpistemicState5 code (`spare() << 2 \| truth_raw()`, 10 declared codes, non-monotone, 22 refuse) + Pearl3; 7 recipes as `requires`/`forbids` facts + Pearl planes, compiled at build time to `[u64; 32]` × `[u64; 8]`; measure = 2 lookups + AND, 0 allocations; F1 determinism and law-generation dependence, F2 relevant factor flips its bit, F3 S/P/O/F/C/43..45/mantissa/plasticity/witness swept with no change, F4/F5 tables agree bit-for-bit with an independent rule re-derivation that names every refusal, F6/F7 preference only clears, half-field writes to 59..60 yield refusing codes; v1 / unknown provenance refuses (a v1 row with temporal 128 would read as `Causes`); no scheduler/task/capability object; 9 tests, 8 disable runs red |
| **D-SPOG-W-0** | Witness slot as a SPOG sub-context under classid-G | Shipped (#1371) | `cognitive-shader-driver/examples/spog_witness_probe.rs`: SPOG view = (S/P/O blind bytes, G = `graph_of(classid)`, sub = `w_slot()` under a per-class declared reading, slot 0 = no anchor); undeclared class, another slot reading and v1 / unknown provenance refuse; G never moves with the slot; real `MailboxSoA::apply_edges` routing agrees with the reading on all 64 × 64 slot pairs within one graph and diverges across graphs (routing reads no classid; `ISS-MAILBOX-ROUTES-WITNESS-WITHOUT-GRAPH`, since resolved as a false positive by D-ALPHA-G-0: the cross-graph case bypasses the Alpha split tunnel); 0 allocations; 7 tests, 6 disable runs red |
| **D-ALPHA-G-0** | WorldG as Alpha-route provenance, not a CE64 field | Shipped (#1372) | `cognitive-shader-driver/examples/alpha_world_provenance_probe.rs`: event = (Alpha-attended address, CE64); WorldG = `graph_of(addr)`, order = `SpogTenants` route (`merge_in_claim_order`); same CE64 bits in two worlds = two events; replay of the same claims recovers the world sequence with all-zero edges; changing CE64 fields never moves the world while the events change; fed from the tunnel's per-world shadows each `MailboxSoA` holds only its own deliveries through the unchanged `apply_edges`; an undeclared world is refused at the tunnel (`NoTenant`). No production caller of `apply_edges` exists, so "no mixing" is absence of a path; 5 tests, 5 disable runs red |
| **D-WA-0** | Witness × Angle as a declared sparse local source coordinate | Shipped (#1372) | `cognitive-shader-driver/examples/witness_angle_probe.rs`: `(class, generation, w_slot, direction bits 43..45) → SourceCoord` under a probe-local sparse law (6 entries); same bits mean different sources in another class of the same world, in another world and in another generation; undeclared class, a class reading the bits as pathology triad or cohort `WitnessTable`, an undeclared generation, Witness 0 and v1/unknown provenance refuse; other CE64 fields never move the coordinate; world from the attended key, never the edge; 0 allocations; 7 tests, 8 disable runs red |
| **D-CE64-TIME-0** | `CausalEdge64` as the register that survives a cycle | In PR | `cognitive-shader-driver/examples/ce64_cycle_survival_probe.rs`: one declared (`set_populated`) `MailboxSoA` `edges` row (cycle-gated `write_row` + `tick`, read back through `MailboxSoaView`) is the only cross-cycle state; folds = shipped `CausalEdge64::learn` (NARS revision of F/C) over a per-cycle `SupportLedger`; next-cycle reading = the #1370 law, moved unchanged to `examples/shared/affordance_law.rs`. Trajectory over cycles 0..3: eligible `OBS, OBS, OBS\|STRATIFY, OBS` (accumulation, certification read next cycle, contradiction read next cycle). The EpistemicState5 step (3 ↔ 7) is probe-declared: no production writer of bits 59..63 from evidence exists (`ISS-NO-EVIDENCE-WRITER-FOR-EPISTEMIC-STATE`). F1–F7 tests; 1000 folds from one source never certify; sources split across cycles never combine (missing state, pinned); an undeclared row is not a register. 10 tests, 9 disable runs red |
| **D-MOORE-NARS-0** | Recipe learning from reasoning consequences on Gomoku (`cognitive-shader-driver/examples/moore_nars_gomoku_probe.rs`): census of the 34 recipes, 9 realized on Moore lines, structural `situation → recipe` NARS learner | Shipped (#1400) | persistent structural learner 0.500 → 0.535 vs best fixed recipe 0.498 and reset-every-game ~0.47; literal-board memory and immediate credit learn nothing; W-delayed one-reply credit is the spine; transfer to unseen openings 0.526 vs 0.493; "less work" not achieved (~280 folds/step); unlearning after switch not demonstrated (`entries/2026-10-08-moore-nars-0-recipe-learning-gomoku.md`) |
| **D-MOORE-PERT-AB-0** | Moore perturbation field A/B probe with an independent arm and statistical comparison (`examples/MoorePertubationsfeld.rs`) | Shipped (#1427; probe) | CI line; percentile fix; timings dropped from asserts; falsifiable tests |
| **D-MOORE-OBSERVABLE-FIRST-0** | Certify N-1 overload decisions before field convergence (linear flow model) | Shipped (#1428; measured) | solver-agnostic ‖r‖₁ bound + warm start certifies most decisions early; PCG/LODF beat Jacobi; bound proven for the linear flow model only (`entries/2026-10-09-d-moore-observable-first-0.md`) |
| **D-LAB-P1** | Certified argmax on Gomoku minimax: deterministic `L_best ≥ U_j` cutoff (`minimax_certified`) | Shipped (#1440; probe) | same pick as `minimax` on 400 positions at k 4/4, 5/5, 8/8; folds −36.2 / −44.8 / −61.0 %; cut at `L + 1` changes a pick (`entries/2026-10-10-d-lab-p1-certified-argmax-gomoku.md`) |
| **D-SELF-CALIBRATING-LAB-0** | Hypothesis lab v0: shared paired/Holm/verdict/reliability statistics (`examples/shared/lab.rs`) + Gomoku arm (`moore_nars_gomoku_probe --lab`) | Shipped (#1440; probe; Gomoku + crossword) | crossword (16 fresh puzzles): C1 Support −36× nodes SUPPORTED, C2–C4 ops FALSIFIED (Support 13×, Single 2.9×, Pair 2.2× more ops); Gomoku fresh-seed confirmation, 16 blocks: H2 learned > fixed HPM +0.024 SUPPORTED; H4 certified −29 folds/step, identical games at cost 0 SUPPORTED; H7 cost term −143 folds/step SUPPORTED (−0.026 score); H3 INCONCLUSIVE; H5 FALSIFIED; e ECE 0.05 over non-neutral outcomes (`entries/2026-10-10-d-self-calibrating-lab-0.md`) |
| **D-SELF-CALIBRATING-LAB-1** | Lab v1 on Gomoku: Thompson chooser (Jeffreys Beta posterior) and a context-free global key, second pre-registered family | In PR (probe) | fresh seeds 4001..: T1 Thompson −0.050 score FALSIFIED; T2 adaptation −0.015 FALSIFIED; T3 structural > global +0.025 SUPPORTED; T4 Thompson folds FALSIFIED (`entries/2026-10-10-d-self-calibrating-lab-1.md`) |
| **D-CE64-NEXTSTATE-0** | EpistemicState5 as a sparse next-state mutation of the CE64 register | In PR | `cognitive-shader-driver/examples/ce64_nextstate_probe.rs`: N1 only bits 59..63 move, all 32 codes on an edge with every field set; N2 written in cycle k through `MailboxSoA::write_row`, read in k+1 through `MailboxSoaView`; N3 the mailbox does not double-buffer (a same-cycle read sees the write), and next-cycle authority is a read discipline: start-of-cycle copy plus `last_write_cycle == cycle` treated as pending; N4 canonical LE round trip (bits 59..63 in byte 7, bits 3..7); N5 a fresh mailbox from the persisted word continues identically; N6 the shipped `with_spare` + `with_truth` compile to `bzhi; shl; or`, identical to the masked insert (LLVM folded the two), so no 5-bit writer is added. Production change: `CausalEdge64::to_le_bytes` / `from_le_bytes` (mirroring `EpisodicEdges64`) and the register contract on the type. 6 tests, 7 disable runs red |
| **D-ANCESTRY-K1-0** | StreamDto / PerturbationDto / BusDto / p64 / shader-driver ancestry vs code | Shipped (this PR) | `entries/2026-10-06-streamdto-circuit-ancestry.md`: v3 docs first, then code (git history is shallow at #1327). The k → k+1 loop was intended (`EmitMode::Persist`, `persist_cycle`, `mailbox-thoughtspace` read shim, W4a cast pairing) and left open: the driver owned its mailbox read-only. Path B |
| **D-STREAMDTO-0** | A real `StreamDto` through the shipped path to next-cycle #1370 eligibility | In PR | `cognitive-shader-driver/examples/streamdto_circuit_probe.rs`: `StreamDto` → the new `ingest_codebook_indices_soa` (straight into the SoA, cycle-gated `write_row`, encoding shared with the superseded BindSpace arm) → `dispatch` k → `persisted_row` gets `emitted_edges[0]` via the new `ShaderDriver::mailbox_mut` → `tick` → `dispatch` k+1 reads it and changes → `measure`. The edge steers k+1 only through `s_idx / 4`; the shader writes code 0, so eligibility is unchanged by the circuit (`0x20`, same as an unwritten word; code 7 gives `0x24`). Timestamp ≠ cycle; restart from LE bytes reproduces k+1. CI step added (feature-gated targets incl. `w2_differential` were never run). 6 tests + 1 lib test, 9 disable runs red |
| **D-EPI-MIG-INVENTORY** | Every reader/writer of CE64 bits 59..63 classified before migration | Shipped (#1381) | `entries/2026-10-07-epi-mig-inventory.md` |
| **D-EPI-CANON-0** | Canonical joint `EpistemicState5` reading of bits 59..63 in the contract | Shipped (#1381) | `contract::epistemic_state5`: Cartesian `Topology2 × Certification3`, `raw5 = t \| c << 2`, 24 meaningful / 8 reserved; per-factor facts; declarations + `project_state5`; `CausalEdge64::{epistemic_raw5, with_epistemic_raw5}`; non-declared-reading writers deprecated |
| **D-EPI-POP-0** | Facts → 32-state population: the missing operator between one edge's coordinate (u5) and a semantic condition over all coordinates (u32) | Shipped (#1381) | `contract::epistemic_state5::{Population, facts_population, EpistemicState5::bit}`: `const fn`, no DSL / query object / planner. Tests pin exact sets (`CAUSES` = {20..23}, `IND_UNKNOWN \| RELATED` = {10,14,18,22}, `IND_KNOWN \| SUPPORTS` = {13,17,21}, `RELATED` = 8..23), operator == state enumeration over all 2048 requirements with no reserved code, conjunction == intersection; 2 disable runs red (any-of semantics; reserved read as fact-less) |
| **D-EPI-LEGACY-DEPROJECT-0** | Deproject the remaining `ReasoningBand` / CE64-`TrustTexture` consumers: each goes to an exact coordinate, a `facts_population(..)`, MUL, or another subsystem (e.g. counterfactual context) — never a 1:1 replacement enum | Shipped (#1381) | `entries/2026-10-07-epi-legacy-deprojection.md`: 6 ReasoningBand caller sites (1 certification question, 1 non-interference witness → both exact coordinates; 2 context/obsolete → compat; 2 refusal witnesses), 0 production CE64 `TrustTexture` consumers, 4 `TrustTexture` types with no bridge; `EdgeRole::band` removed; hinge + V3 lift migrated; 4 code loops → `facts_population` |
| **D-PUZZLE-ATTN-0** | Entropy as the focus of attention on crosswords (`cognitive-shader-driver/examples/crossword_attention_probe.rs`, shared `crossword_core.rs`) | Shipped (#1398) | popcount (uniform entropy) needs 14.5× fewer nodes than fixed order to prove uniqueness; frequency-weighted Shannon costs 5.9× more than popcount; dom/wdeg reaches first fills sooner (41k vs 92k on open puzzles); contradiction rate flat within a search (`entries/2026-10-07-puzzle-attn-0-entropy-attention-crosswords.md`) |
| **D-SCF-CARE-PAIR-0** | Crossing counterfactuals, pairwise nogoods and folded chain boundary relations on crosswords (`cognitive-shader-driver/examples/crossword_crossing_care_probe.rs`) | Shipped (#1432); loose ends L1–L8 in the entry | root counterfactuals and pairwise nogoods lose on wall time on every workload (0.03–0.81× baseline); a folded two-slot chain relation is exact on 1,000/1,000 held-out queries, break-even at 15–36 queries, refused by isolating fixtures for each key field (`entries/2026-10-09-d-scf-care-pair-0-crossing-counterfactuals.md`) |
| **D-CE64-CYCLE-0** | Cross-cycle executor experiments on the surprisal scheduler: forget arms, FIFO baseline, 350 ms windows, 1k..1M folds, attractors | Shipped (#1397) | the next cycle needs evidence table + register (Epi5) + attention state; H and bits 40..42 are derived/echo; pooled 3 seeds: no wake advantage over round-robin, 11% fewer folds; FIFO fits 1M folds in a 350 ms window at ~220 ns/fold, the heap scheduler ~440k at ~800 ns (`entries/2026-10-07-ce64-cycle-0-cross-cycle-executor.md`) |
| **D-CE64-STAUNEN-0** | Surprisal scheduler over many CE64 basins across windows (`lance-graph-planner/examples/staunen_scheduler_probe.rs`) | Shipped (#1395); wake claim corrected by D-CE64-CYCLE-0 (pooled: no wake advantage) | naive raw surprise is captured by noise (resolved 0.649); habituation + learning progress fix it (0.952, wake 4.2 windows vs round-robin 5.1); round-robin still resolves slightly more (0.964); bits 50..52 left as plasticity (`learn` gates on them); 18 tests, 13 disable runs red (`entries/2026-10-07-ce64-staunen-0-surprisal-scheduler.md`) |
| **D-CE64-LOOP-0** | Bounded self-orchestrating fold loop over one CE64 register (`lance-graph-planner/examples/self_orchestration_probe.rs`) + bits 40..63 census | Shipped (#1395) | combined policy reaches `IndirectKnown × Causes` with H ≤ 0.5 bit in 3 folds (round-robin 10, random median 14); ~830 ns/fold release; 15 tests in CI, 11 disable runs red; H and activation stay out of the register (`entries/2026-10-07-ce64-loop-0-self-orchestration.md`) |
| **D-PEARL-PROD-0** | Pearl's ladder in production: `lance_graph_planner::pearl::{reason, revise, hydrate}` over `lance_graph_contract::certification` | Shipped (#1391) | the P7a folds become `contract::certification::{CertificationModel, ModelBuilder}`; the dispatch, write-back and topology gate become `planner::pearl`, taking the caller's declared reading. The 14 falsifier tests run in the planner suite (CI); 12 disable runs red against the production module. No runtime caller yet: nothing in production produces sealed populations or chains for it (`entries/2026-10-07-pearl-prod-0-production-wiring.md`) |
| **D-PEARL-IO-0** | Pearl's ladder executed in and out of `CausalEdge64`: bits 40..42 select the operator, the measurement revises bits 59..63 | Shipped (#1390) | `cognitive-shader-driver/examples/pearl_ladder_probe.rs`, `entries/2026-10-07-pearl-io-0-ladder-in-and-out-of-ce64.md`: SO → P7a observational folds, PO → P7a executed arms (only path to `Causes`), SPO → `counterfactual_replay` (reaction, never a certification), SP → SO-vs-PO direction; `hydrate` gates `IndirectUnknown → IndirectKnown` on both bindings. CUI BONO script: `IndirectUnknown × Related` → `IndirectKnown × Related` → `IndirectKnown × Causes`. 14 tests, 12 disable runs red. P7a model moved to `examples/shared/certification_model.rs` unchanged |
| **D-PUZZLE-0** | Sudoku / crossword / chess on the same population algebra under domain laws | In progress | step 1 Sudoku shipped (#1382). Step 2 crossword (`crossword_population_fold_probe.rs`, `entries/2026-10-07-puzzle-0-crossword-same-algebra.md`): domain-free half moved to `examples/shared/population_fold.rs` (fence test, Sudoku counts unchanged); 1,000,052 crossword edges, counts equal 3 ways; filter 0.30–0.43 ns/edge in both domains. Step 2b real words (`crossword_real_words_probe.rs`, `entries/2026-10-07-puzzle-0-crossword-real-words.md`): English = DeepNSM v1 4096 + academic_20k (committed), German = DeReKo top 20k only from `DEREKO_PATH` (CC BY-NC, nothing committed); ~1.0M edges each, counts equal 3 ways. Steps 2/2b merged (#1384). Step 3, merged #1387 (`crossword_mask_propagation_probe.rs`, `entries/2026-10-07-puzzle-0-crossword-mask-propagation.md`): Morton cell + `(slot:offset)` lanes, DeepNSM-v2 `WordId` masks, `MooreSymbol8` letters; four arms on identical puzzles (EN 5×5: token 3.0 µs ≈ hybrid 2.9, Cartesian 5.1, literal ~1,045); with no repeated words, creation stops at 5×5 with the 18–20k vocabularies; cui-bono ablation of givens. Next: chess in `stockfish-rs` (GPL) — how it reaches the shared half is open |
| **D-EPI-MIG-0** | Migrate readers/writers to the canonical reading; #1378 → conformance | Shipped (#1381) | `entries/2026-10-07-epi-mig-0.md`: affordance law (per-factor compile) + P7a (identity packing) + 6 probes + dismech + V3 lift; conformance census 24/0/8 (was 3/5/16); 3 historical-band probes cannot migrate without invention |
| **D-EPI-CONFLICT-0** | (superseded by D-EPI-MIG-0: probe converted to conformance) Pin the disagreement between the D-ACR-7-declared P7a band and the affordance law on CE64 bits 59..63 | Superseded | **Current:** the same probe is the conformance test, census 24 agree / 0 disagree / 8 reserved under the Cartesian V1 (D-EPI-MIG-0). **HISTORICAL — the pre-Cartesian pins below no longer describe the code:** `cognitive-shader-driver/examples/epistemic_reading_conflict_probe.rs`: contract-projected `Causes` reads as affordance code 20 `Related` (topology 0) or refuses (1..3), `COUNTERFACTUAL_PROBE` never eligible; `CAUSES` codes 1 and 17 sit on P7a `Open` / `CausalCandidate`; codes 25, 30 on P7a reserved bands; census over 24 cells = 3 agree, 5 disagree, 16 refuse; the affordance law measures where the contract refuses (undeclared / band `Absent`). Both readings run from shared code (`shared/affordance_law.rs`, and P7a's reading moved unchanged into `shared/certification_reading.rs`, used by `relational_certification_probe` too), never copied. Pins of current state, to become agreement tests when the issue closes (`ISS-EPISTEMIC-READINGS-DISAGREE-ON-BITS-61-63`); 5 tests, 6 disable runs red (3 on the affordance codebook, 3 on P7a's: `Contributes` entailment, a reserved code admitted, `Causes` recoded) |
| **D-MBX-CUTOVER-0** | ShaderDriver on MailboxSoA without BindSpace | In PR | `entries/2026-10-06-shaderdriver-bindspace-cutover.md`: every ShaderDriver → BindSpace edge classified (production state / shared resource / fallback / test oracle / fossil / dead). In `run()` the only mailbox-mode BindSpace read was the ontology; outside it, metrics and the builder read the singleton and `backing()` silently fell back for any mailbox not under id 0. Cutover: optional BindSpace, explicit mailbox selection with no fallback, ontology on the driver, metrics from the selected substrate; no temporal change. `tests/mailbox_cutover.rs` 8 tests, 8 disable runs red |
| **D-GSO-8** | P8: seal boundary | Shipped (#1363) | `lance-graph-planner/examples/seal_boundary_probe.rs`: internal events change only working rows; a declared `Boundary` event freezes the changed rows with the shipped `DetachedCycleBatch::freeze` into a local ledger (no `WalSink`); an unchanged boundary writes nothing; replaying the persisted events from each prior seal reproduces the next seal exactly (frame, landings, image, hash); wrong base, dropped event and swapped order each change the seal; tie limit handled by plan option 1: the key is the event's own durable unique `seq`, a tied batch is refused, and a test shows on the real `freeze` that tied keys make the seal arrival-dependent; 6 tests, 5 disable runs red. Follow-up: `apply` refuses a `seq` not greater than the last (a reuse on one row or across seals escaped `first_tie`), `resume_after` restores the top persisted key; 7 tests, 2 more disable runs red |

## D-PLX — Population-law cross-check (2026-10-03)

Plan: `.claude/plans/population-law-crosscheck-v1.md`. Entry: `entries/2026-10-03-population-law-crosscheck.md`.

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| **D-PLX-0** | cross-check of #1311 against the real-data fold experiment; reclassify the five gaps | Shipped | plan §A–§M |
| **D-PLX-1** | test-only falsifier: a K-space fold sink read back per row through an fk (lane kind vs result handle) | Withdrawn | a fold is already the projection (plan §N); no probe kept |
| **D-PLX-3** | ANOVA real-data → ARM / SPOFC convergence: two physical population-count engines, one evidence semantics | Shipped (ANALYSIS) | plan §P |

## D-FPW — Frontend parity witness (2026-10-03)

Plan: `.claude/plans/frontend-parity-witness-v1.md`. Entry: `entries/2026-10-03-frontend-parity-witness.md`.

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| **D-FPW-0** | inventory + parity matrix (SQL/Quack, Cypher #1306, Gremlin, SurrealQL) | Shipped | plan §1, §4 |
| **D-FPW-1** | Gremlin witness: typed steps → `quack::Query`, 13 tests | Shipped | `Query ==` SQL shape; DuckDB answers; bulk oracle; 5 disable runs red |
| **D-FPW-2** | feed the anchor rule (functional hop ⇒ exact bag count) into #1306 D-CML-2 | Queued | a Cypher `count(*)` after a functional hop matches the oracle |
| **D-FPW-3** | SurrealQL fork-side lowering hook (`sql::Lookup` → `Query`) | Queued | operator: BSL 1.1 licensing first |
| **D-FPW-4** | gap G4 (sum of a foreign value) checked against `GroupReduce` before being called a primitive | Queued | — |

## D-LXC — DeepNSM-v2 lexical-evidence consumer + candidate next parts (2026-09-29)

Plan: `.claude/plans/deepnsm-v2-lexical-evidence-consumer-v1.md`. Convergence brief: `.claude/prompts/deepnsm-v2-lexical-consumer-converge.md`.

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| **D-LXC-1** | `bible_wave` only: counted pick (fold in the example) replaces the word_forms layer's first-wins; lemma table stays first (variant B, pinned rule F9 from `ec50f07b`); library unchanged. Rewritten 2026-09-29 against the migration documents, every claim re-read | Queued | G1–G7 in the plan; G5 KJV before/after blocking; G6 exactly 25 tag changes within `bible_vocab.txt`; G7 restores the deleted lemma-first test (closes `TD-DEEPNSM-V2-SESSION-RESIDUE` item 3) |
| **D-LXC-2** | FSM (`Tagged`/`parse_to_spo`) takes several readings per token, resolved by role (`E-SURFACE-FORM-COLLAPSE-1`) | Shipped (#1314) | `fsm::parse_readings` + `PosSet` + `coca` fold; T1-T7 disable-verified; KJV accounting pinned in `bible_wave` (3,363 ambiguous tokens / 141 words, 1,908 narrowed, 0 unexplained). Entry `2026-10-03-deepnsm-v2-multi-reading-fsm.md` |
| **D-LXC-3** | lemma-table order: keep first (B, 25 in-vocab changes) or counted-first (A, 141; overrides F9) | Shipped | DECISION 2026-10-03: B — the lemma table order is kept (F9 stands); D-LXC-2 runs on it. ⊘ 2026-10-04: the first row no longer settles a noun/verb homograph — D-LXC-13 widens it and position decides |
| **D-LXC-4** | `academic_20k.csv` loader + the duplicate `coca_pos` in `genre_shapes.rs` | Blocked | ruling on 3 duplicate (word, PoS) pairs: wastewater/n, disproportionately/r, instill/v |
| **D-LXC-5** | KJV-own counts for the Cam96 vocabulary (`bible_vocab.txt` is surface-only) | Queued | computed from the corpus |
| **D-LXC-6** | mask-risc fold result at version v into cycle v+1 as a staged cast | Queued | own plan; touches the reverted CE64 area; not re-verified in the 2026-09-29 rewrite |
| **D-LXC-7** | repo `.claude/settings.json` attribution off | Queued | rides with D-LXC-1 |
| **D-LXC-8** | scrub the model-naming `Co-Authored-By` trailer from history (120 commits on `main`) | Deferred | operator: no force push |
| **D-LXC-9** | `archaic_pos` cannot override COCA-known KJV words (`art` is Noun, `word_forms.csv:1047`) | Queued | pre-existing |
| **D-LXC-10** | `Pos::Rel` produced by no in-crate tagger in deepnsm-v2 (only FSM match arms + one unit test) | Queued | pre-existing; external callers can still pass `Pos::Rel` through the public `Tagged`/`parse_to_spo` |
| **D-LXC-13** | noun/verb homograph decided by position: lemma N/V tag widened to its other reading (`coca::predicate_alternatives`), slot rule after a fresh subject | In PR | slot rule + widening disable-verified; KJV re-pinned (34,824 ambiguous / 451 words, 0 unexplained). Current pin after the floating-quantifier and carried-subject fixes: certain 57,325 + alternative 29,287, reading accounting 14,111 / 20,713 / 1,898 / 155→161. Entry `2026-10-04-deepnsm-v2-predicate-by-position.md` |
| **D-LXC-14** | `Pos::Adv`; `Typology` (measured, gates adjective licensing); `AttributeRule` adjective/adverb clauses (off: below frequency); `ud_pos_eval` gold harness (en/de/fr) | In PR | noun/verb with COCA: position 96.7 % vs frequency 85.1 % on 457 decided UD-EWT tokens; adjective/adverb: no clause beats frequency in every language. Entry `2026-10-04-deepnsm-v2-position-rules-on-ud-gold.md` |
| **D-LXC-15** | KJV silver noun/verb labels from Luther 1545 casing (release `v0.1.0-codebooks-2026-07-26`); clause rule as an off-by-default switch; WordNet as a parallel coordinate | In PR | KJV: slot + licensing 85.8 % vs COCA lemma tag 74.9 % on 756 decided; clause rule below slot rule and frequency in en/de/fr/KJV; WordNet chooser 59.3 %, existence filter changes 1 form. Entry `2026-10-04-deepnsm-v2-kjv-silver-labels-from-luther.md` |
| **D-LXC-16** | learned position table (neighbours' readings + copula → P(reading)), German case kept, Animal Farm silver reference | In PR | position × frequency beats frequency on adjective/adverb in 5/5 settings (Animal Farm 78.1 → 88.4 %), noun/verb in 4/5. Harness only. Entry `2026-10-04-deepnsm-v2-learned-position-table.md` |
| **D-LXC-17** | German TEKAMOLO cues by verb position (`tekamolo_de`); adverbial adjectives → Adv fold; Te-Ka-Mo-Lo order law measured | In PR | cue words: position × frequency 88.5 % vs frequency 84.1 % (208 tokens, `da` 87.5 vs 37.5); order law 46–65 % on gold, not usable. Entry `2026-10-04-deepnsm-v2-german-tekamolo-verb-position.md` |
| **D-LXC-18** | question test as the Pearl 2³ mask (`fsm::answered_questions`, `UD_CTX`); blast radius of deleted grammar heuristics | In PR | 2³ context: Animal Farm adj/adv 91.8 % on decided (frequency 78.4 %), German adj/adv 85.1 % (best); noun/verb better with neighbours. German TEKAMOLO capability was lost in `68955ecb`; tenant writer reads the condemned v1 WordNet rail. Entry `2026-10-04-deepnsm-v2-question-test-2cube-and-blast-radius.md` |
| **D-LXC-19** | literal rules, priorities and a quorum for word-class homographs (`ud_pos_eval` `UD_RULES`, `UD_DE_INVENTORY`) | In PR | 14–20 rules per pair; held-out-fitted joint quorum best or tied in 7/10 rows (UD English n/v 93.7 %, de n/v 98.8 %); summed quorum fails on correlated voters (de n/v 84.9 %); Animal Farm adj/adv and German adj/adv stay best with position × frequency. Entry `2026-10-04-deepnsm-v2-rule-quorum.md` |
| **D-LXC-20** | Frageprobe through the Satzklammer; `answered_questions` returns `causal_edge::CausalMask` | In PR | German predicative at the copula clause's right edge 88.5 %, manner adverb before the right bracket 90.0 % (vs after-copula 35.3 %); German adj/adv joint quorum 81.6 → 85.1 % (disable: 81.9 %). Entry `2026-10-04-deepnsm-v2-satzklammer-frageprobe.md` |
| **D-LXC-21** | deleted grammar heuristics restored (deepnsm-v2 toc/hydrate/promote/lexicon/loci/tekamolo + toc_hydrate; deepnsm ontology_vocab + persona_chain_replay); WordNet identity register + ConceptMask | In PR | toc_hydrate on KJV: 32,357 HHTL nodes, 70,393 triples addressed, 1,227 basins at TOC keys; ContextChain margin 335× too coarse for the rank metric. Ledger `.claude/knowledge/deleted-grammar-heuristics-ledger.md`; entry `2026-10-04-deepnsm-deleted-grammar-restored.md` |
| **D-LXC-22** | DECISION: WordNet hypernym metric may feed ndarray CLAM/CHAODA offline as an evaluation instrument (identities unchanged, `48405aa2` stands); grammar is not a thinking style → `tekamolo::read_clause` takes `ReadParams`, style adapter kept for the planner / ogar-loco | In PR | presets pinned to the adapter rows (disable-verified); 195 lib tests. Entry `2026-10-04-wordnet-clam-chaoda-scope-and-grammar-read-params.md` |
| **D-LXC-23** | first probes from the German grammar map: der/die/das DET vs PRON voters (`ud_pos_eval`), `ud_case_eval` (fixed-case prepositions, article decidability, Wechselpräposition, relative pronoun), `tekamolo_corners` | In PR | DET/PRON German 92.3 → 96.0 % (pronoun P 90.0 / R 54.1) PASS; case on HDT: Acc 90.0 / Dat 92.5 % PASS, Gen KILL, Wechsel article-decided 99.7 %, verb prior KILL (63.0 vs 63.9), relative pronoun 80.1 vs 63.8 % PASS; right-corner-on-Bible prediction KILL (Luther 7.1 % vs GSD 12.3 %). Entry `2026-10-04-deepnsm-v2-first-probes-from-the-grammar-map.md` |
| **D-LXC-24** | prepositional object vs adverbial (`ud_pp_arg_eval`): the (verb, preposition) object rate takes verb-governed phrases out of the TEKAMOLO pool and fixes their case; abstract-noun suffix class | In PR | HDT (gold = `obj` + ADP; German `obl:arg` is bare datives): A1 P 77.2 / R 81.6 %, 896 of 1,098 objects removed, 264 of 19,466 adverbials lost, PASS; A2 case 96.8 vs 81.0 % PASS; abstract heads 10.7 % objects vs 4.6 %; R3a KILL on HDT. Entry `2026-10-04-deepnsm-v2-prepositional-object-detector.md` |
| **D-LXC-25** | TIME / PLACE / FIG lane of a Wechsel phrase (`ud_lane_quorum`): noun, number, adverb, verb governance, TEKAMOLO position and article voters, combined by logistic regression; silver labels | In PR | abstract head never PLACE: PASS, replicated (3.8 %, 3.2 %). Confirmation round (fresh labels, frozen design): noun voter TIME F1 0.831 PASS, PLACE F1 0.476 KILL, quorum +0.5 over noun KILL. Entry `2026-10-04-deepnsm-v2-wechsel-lane-quorum.md` |
| **D-LXC-26** | gender + number of the head noun decide the article's case (`ud_case_eval` R6); stemmer fallback via `frostem` German Snowball (the tesseract-paperless search stemmer) | In PR | train case purity 65 → 79 % with gender + number; HDT R6 76.4 vs 64.1 % on seen nouns (+12.3); stem fallback 63.7 % KILL (the stem erases number); exploratory gender-only fallback 68.4 vs 66.9 %. Entry `2026-10-04-deepnsm-v2-gender-number-case.md` |
| **D-LXC-27** | gender of unseen German nouns (`ud_gender_eval`): compound head, DeReKo lemma, `frostem` stem, nominalised infinitive | In PR | HDT unseen nouns: compound head covers 83.7 % at 98.1 % PASS; stem 88.0 % PASS; lemma 98.4 % on 4.7 %; infinitive 91.5 % KILL; cascade 89.9 % coverage at 97.7 %. GSD weaker (compound 88.8 % KILL). Entry `2026-10-04-deepnsm-v2-unseen-noun-gender.md` |
| **D-LXC-28** | DeReKo-2014 profile across genres (`dereko_profile`); TEKAMOLO order by position in edited novels vs Bible translations (`tekamolo_order`) | In PR | ADJD about 3.4 % of tokens in novels vs about 1 % in every Bible; order: fresh novels 58.9 % vs Bibles 47.1 %, intervals overlap, KILL (z ≈ 2.1); density Te/Mo 3–5× lower in Bibles (robust). Entry `2026-10-04-deepnsm-v2-dereko-and-tekamolo-order-across-genres.md` |
| **D-LXC-29** | 6 vs 8 rails of u8:u8 per 16-byte tenant (classid already in the row key), measured on KJV basin membership (`toc_hydrate` TENANT CAPACITY) | In PR | basins per verse median 3 / p95 6 / max 12; one tenant fits 95.66 % (6 rails) vs 99.41 % (8 rails); overflow 1,106 → 149; exact-set group nodes do not deduplicate (1,099 of 1,106 unique). Layout change OPEN: needs an envelope audit and an operator ruling. Entry `2026-10-04-deepnsm-v2-tenant-rails-6-vs-8.md` |
| **D-LXC-29-R** | Register128 slab reading (tag 1) + two classid-free value-slab rails; bounded u8 power sums (tile ≤ 65,536) widen losslessly to `PowerSums` / `CrossPowerSums` | In PR | 4 disable runs red; jc end-to-end == wide path; bounded 1.26–1.32× uni / 1.58–1.71× bi faster (AVX-512, ns/row). OPEN: zero-copy strided row writes, production call site, declaration storage. Entry `2026-10-04-register128-bounded-power-sums.md` |

## D-RPT — ReportPlan / zero-copy pivot / report-as-OGAR-projection (2026-09-23)

Entry: `entries/2026-09-23-report-plan-zero-copy-pivot-docir-convergence.md`.

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| **D-RPT-1** | `crates/lance-graph-report`: ReportPlan → Quack lowering, fold planner, CellSpace + View, KV/CAM boundary, JSON/CSV export | Shipped | `tests/{agnostic,zero_copy,string_fence,reference_workload}.rs` |
| **D-RPT-2** | z8run `crates/z8run-lance`: 8 native nodes, handle envelopes, physical-key cache (AdaWorldAPI/z8run#1) | Shipped | z8run-lance `tests/nodes.rs` |
| **D-RPT-3** | OGAR `SlotOutcome::Grid` / `grid_of` / typst `emit_grid` (AdaWorldAPI/OGAR#307) | Shipped | ogar-doc-ir resolver grid tests |
| **D-RPT-4** | `crates/lance-graph-report-ogar`: ReportSource (DocObjectSource) over any object source; Live/Revision; emit_typst | Shipped | `tests/convergence.rs` |
| **D-RPT-5** | composite-key (multi-lane) group fold primitive in ndarray::simd / mask-risc | ⊘ Superseded as scoped (2026-10-27): the primitive already exists (`GroupKey::Pair`, `GroupAddr::Pair`, ndarray `masked_group_*_pair`, since 2026-09-23). Open remainder: Report destination binding / coordinate resolution, blocked on EXO-46 | `ISS-REPORT-NO-COMPOSITE-KEY-GROUP-FOLD` (re-scoped); `entries/2026-10-27-harvest-integration-composite-key-and-simd-scope.md` |

## D-WFL — CodeRabbit round 3 on `9fd6956d` (2026-09-19): three findings, all valid, all outside the diff

| D-id | correction |
|---|---|
| **D-WFL-W2b-GATE′** | ⊘ the W2b-GATE row below applies `floor((hi-1)/64) - floor(lo/64) + 1` unconditionally; for an EMPTY unaligned range such as `[65, 65)` it yields 1 where the truth is 0. **Rule:** `lo == hi` ⇒ zero touched words; the span formula only for `lo < hi`. The arm tests empty, aligned and unaligned `lo` |
| **D-WFL-DET‴** | ⊘ the DET″ row below says a component whose perturbation changes nothing is "either not an input or not in the spec". Too strong: a perturbed lens or external-edge snapshot that does not touch the folded domain legitimately yields the same mask. **Split:** replay must REACQUIRE every `ReplaySpec` component (identity); a DIFFERENT mask is required only for perturbations known to change the oracle result (output sensitivity), with at least one such perturbation per component class so the matrix can fire |
| **Tarski wording** | the plan said the closure stops at "the least fixed point of the admitted operators"; it stops at the least fixed point **containing `X_0`** (above the seed), not the lattice-wide one — an identity operator stops at any non-empty seed. Corrected in the plan; the epiphany entry carries the same sentence and is corrected by this row (append-only) |

## D-WFL — CodeRabbit round 2 on `e1031f2b` (2026-09-19): five findings, all valid

All five verified against the files before acting. Two of them are rows in THIS
board that went stale under later rulings; recorded here rather than edited in
place.

| D-id | correction |
|---|---|
| **D-WFL-W1-AUTH′** | ⊘ the D-WFL-W1-AUTH row below still names `AttestedPlanes<'a>` the PREFERRED enforcement shape. **That preference is RETRACTED** (`E-FOLDS-ARE-ZERO-COPY-PERIOD-PEEK-NOT-BORROW-BUILD-FOLD-1`): it promoted a ~20 ns Rust lifetime into an architectural carrier. **The single W1 contract is:** verify plane addresses and ordering against the pinned canonical state AT THE ATTACHMENT BOUNDARY, then use zero-copy peeks during execution — `fold(peek(…))`, no execution aggregate. The acceptance case is unchanged and still binding: identical keys / version / lens / n_rows / key_digest / a caller-COPIED `RowDomain`, but row identities A↔B swapped and one value plane swapped to match ⇒ **refuse before the `Range` is consumed** |
| **D-WFL-DET″** | ⊘ the D-WFL-DET′ row below defines the gate over `RowDomain + program` while the replay contract lists far more. **The gate ranges over the COMPLETE `ReplaySpec` identity** — row domain/snapshot, program identity, **lens/ClassView identity**, **focus/carrier input**, **external-edge snapshot**, **deterministic parameters**, **Morton/Wabe mapping** — one perturbation arm per component, each disable-verified, plus the unperturbed bit-identical arm. A component whose perturbation changes nothing is either not an input or not in the spec; either way that is the finding. The gate still precedes the replay tier being blessed |
| **D-WFL-W2b-GATE** | ⊘ `touched words == ceil(width/64)+1` treated a **position-dependent** quantity as a constant. The count is `floor((hi-1)/64) - floor(lo/64) + 1`, i.e. `<= ceil(width/64)+1` — a span straddling a word boundary touches one more word than an aligned one of the same width. Corrected at all three sites, and the arm must test BOTH aligned and unaligned `lo`. **This is the exact failure this arc named in itself an hour earlier: a gate stricter than the law it enforces** |
| **tier ordering** | ⊘ *"each strictly cheaper than the one above"* reversed the ladder against its own table (meta → replay → materialized is INCREASING cost). Now *"strictly MORE EXPENSIVE than the one above"*, in both the plan and the epiphany |
| **PROJECT / FIRST** | disposition was silent. **PROJECT** lands **after W3** (the rotation must be measured before a lens op is worth exposing); **FIRST** is **intentionally deferred, unscheduled** — no wave needs it, and under `D-WFL-FUSE` it may be a fusion rule rather than an op |

## D-WFL — THE GLOBAL PRIMITIVE (2026-09-19): a mask expression does not imply a bitmap

⊘ Subsumes every D-WFL fold-law row below. None is wrong; all were one level too
low. **Settle this BEFORE W0/W1** — it shrinks several waves from "add a
primitive" to "add a fusion rule".

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| D-WFL-EXPR | **Mask algebra is globally NON-MATERIALIZING by default.** A mask EXPRESSION denotes membership; it does not imply a bitmap exists. Materialization happens only at an explicit TERMINAL, when the membership set is requested as a carrier. Stronger than "folds are zero-copy" because folding, masking, ternlog, gating, projection and reduction all join ONE algebra — the expression stays unevaluated as population state all the way to a low-entropy terminal | Queued | three concepts kept distinct in every plan: MASKING (operation) · MASK EXPRESSION (composition) · MATERIALIZED MASK (bitmap). Falsified if a plan cannot express a multi-operand masking chain that emits no membership bits |
| D-WFL-MASKOP | ⊘ **`MaskOp` must not semantically mean "produce a Scratch mask" — it must mean CONTRIBUTE TO A MASK EXPRESSION.** Scratch is one physical LOWERING, never the semantics. Read-verified: `Terminal::Keep{mask}` (`ir.rs:184`, *"the final mask itself stays in `mask`… nothing is reduced"*) IS the materialization election, but `MaskOp::And{a,b,dst}` is `dst = a & b` — every op is an assignment, so the ops destroy at level N−1 the choice the terminals encode at level N, and `exec.rs:566` then forces every slot to `words_for(n_rows)` | Queued | **This is the deepest correction in the arc and it precedes W0/W1.** Falsified if changing `MaskOp` semantics does not remove the need for per-op fixes |
| D-WFL-SEAMB″ | ⊘ `Pred::Range → Scratch` is a **SYMPTOM, not the disease** — every earlier framing (performance complaint · T1 conformance failure · fold-law violation · absent decision) was chasing one op. Fixing `Range` alone leaves `And`/`Or`/`Xor`/`AndNot`/`Ternlog` all writing full planes | Queued | the fix is judged at the execution MODEL, not at one variant |
| D-WFL-FUSE | **Half the "missing primitives" dissolve into lowering rules.** The fused `popcount(a & b)` of `D-WFL-T1-FUSED` is not a bespoke instruction — it is what a fuser emits for `MaskExpr → Terminal::Count`. `fuse.rs` already collapses a Boolean tree into one ternlog; what it does NOT do is fuse across the **op → terminal** boundary, which is exactly the boundary D-WFL-MASKOP moves | **Shipped** — single-op #1270, multi-op chains ≤3 planes #1272 (>3 planes stays tiled, boundary measured); was: In PR for the single-op case — `Program::fused_ternlog` folds one resident 2/3-input op → Count/Any; multi-op trees (fuse.rs → one ternlog → this fold) still OPEN | re-audit every "missing op" against this before minting any. A primitive that a fusion rule could emit is not a primitive |

**Why it took a day, so it is not repeated:** the design already encoded the
distinction (`Keep` vs `Count`; `WideFieldMask` as a field-PARTICIPATION
currency, not a population). What was never written down is **the semantics of
`MaskOp`** — so every reading defaulted to its physical lowering, and
`Mask × ClassView/WideFieldMask → Mask` was read as *allocate a bitmap* when the
arrow only ever meant *denotes membership*. An unstated semantics will always be
read as its implementation.

## D-WFL — the axis correction (2026-09-19): masking is an operation, a mask is a carrier

⊘ Corrects the AXIS of the D-WFL-SIBLING section below (substance stands). "FOLD
path vs MASK path" implied that electing to mask means giving up zero-copy. It
does not — two datasets can be folded and masked against each other with NO
materialization, and that is the ideal Layer-0 operation, not a compromise.

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| D-WFL-AXIS | **Three independent axes, not one binary:** OPERATORS (fold · mask/ternlog · project · rotate · neighbour · reduce) × CARRIERS (canonical lane · range · descriptor · resident mask · cached mask) × MATERIALIZATION CHOICE (fused vs materialized bitmap). The BBB question is not *fold or mask?* but **is this membership relation transient algebra, or has it been PROMOTED to a mask carrier?** | Queued | every plan must record the promotion, not the operator choice. Falsified if a plan can promote a membership relation to a carrier without that appearing in it |
| D-WFL-ENTROPY | **Representation entropy should follow ANSWER entropy.** *"Do these two million-row regions intersect?"* ≈ 1 bit; building 125 KB of mask to find it is the obscenity — and 125 KB is Seam B's MEASURED number at N=1M, not rhetoric. *"How many overlap?"* = 32–64 bits; also fused. *"Give me the overlap, six thoughts will manipulate it"* justifies the bitmap, which is then low-entropy **relative to its future workload** | Queued | the ratio `materialized bytes : answer bytes` reported per operation (§6's `R_info`), with the downstream workload named whenever it exceeds 1 |
| D-WFL-W2b‴ | ⊘ supersedes W2b″'s "fold arm vs mask arm" — **both arms mask.** W2b-A: `Range × resident → FUSED masking → Count/Any`, no result mask. W2b-B: `→ masking → a MATERIALIZED bounded mask`. Same masking semantics, different result carrier | **Shipped (W2b-A, #1268)**; W2b-B reuse burden still OPEN; was: In PR — W2b-A shipped (fused `Range ∩ plane → Count/Any`, 0 derived words; `entries/2026-09-23-terminal-elects-materialization-range-plane.md`); W2b-B reuse burden OPEN | differential across arms and against the oracle. **W2b-B carries a burden W2b-A does not: it must NAME and MEASURE the downstream reuse justifying the carrier — a materialization with no demonstrated consumer FAILS the arm.** That is what deliberate promotion costs |
| D-WFL-EXTENT | Absolute execution extent: `execute_extent(program, planes, foreign, scratch, out, lo..hi)`; the extent is an OUTER restriction in `Planes`' absolute row coordinates (never a rebasing); `execute_into` = extent `0..n_rows` | **Shipped (#1269)**; was: In PR — shipped with split/merge, non-rebasing and structural gates; `entries/2026-09-23-absolute-execution-extent.md` | whole == merge of any partition in any order; extent starting at 65/129 reads absolute rows (worker-local reading shown to differ); a 1-row extent over 1M rows visits one word. OQ-5 untouched |

**Shortest form:** fold the datasets, mask the folds, materialize only when the
mask itself is worth keeping.

## D-WFL — the resolution (2026-09-19): masks are allowed, accidental masks aren't

⊘ Resolves five sections written today that read as *fold good, mask bad*. None
retracted; all were being read as a preference when only one was a definition.
**FOLD and MASK are sibling physical plans.** *"Folds are zero copy, period"*
defines what a fold IS — never what the machine may do.

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| D-WFL-SIBLING | **The rule governs the TRANSITION, not the bytes:** crossing from fold-native to mask-native execution must be deliberate and visible at the T2 planning membrane. Once MASK is elected, behaving like a mask engine (AND → TERNLOG → shift → cache) is legitimate. Forbidden only: the planner believes it is folding, a helper silently allocates `words_for(N)`, and nobody made the decision | Queued | the BBB question must be answerable for every plan: *who elected the mask, on what basis?* Falsified if a plan can become mask-native without an election appearing in it |
| D-WFL-SEAMB′ | ⊘ **restates Seam B more precisely than every earlier framing** (performance complaint · T1 conformance failure · fold-law violation — all circling this). The defect in `Pred::Range` is NOT that it writes a mask. It is that the planner can neither elect nor decline: there is exactly ONE path, so **the choice does not exist**. Seam B is an ABSENT DECISION, not a present mask | Queued | fixed when both paths exist and the plan records which was taken — not when the mask disappears |
| D-WFL-W2b″ | ⊘ **supersedes D-WFL-W2b′'s "must not write".** W2b demonstrates BOTH legal paths over identical semantics: FOLD-NATIVE (`Range ∩ resident → Count/Any`, no second mask) and MASK-NATIVE (`→ a bounded/cached mask` because a consumer reuses it). Pipeline vs materialize | Queued | the two arms differentially checked against each other AND the oracle — identical row sets, identical Count/Any. The earlier "zero derived buffers, asserted by counter" gate now scopes to the FOLD arm only |
| D-WFL-T1-FUSED′ | ⊘ upgrade from optimization to **enabler**: without a fused `popcount(a & b)` over a span there is no intermediate-buffer-free path, so **the fold-native arm does not exist at all**. The primitive CREATES the choice — which is exactly why Seam B had no decision in it | **Shipped** (ndarray #322 + #1270); was: In PR — plane∩plane closed as the `AND2` table of the generalized `mask_ternlog_popcount`/`_any` (ndarray #322; no new ISA primitive — `U64x8` composition suffices); `entries/2026-09-23-ternlog-count-any-fold.md` | unchanged differential gate vs `mask_and` + `popcount_batch_u64`; the framing change raises its priority from nice-to-have to W2b-blocking |
| D-WFL-ELECT | the election rule, static first: `terminal Count → FOLD`; `one AND then Count → probably FOLD`; `reuse_count > 1 → consider MASK`; `shared cached result → MASK`; `Wabe frontier reused → maybe MASK`; `~11 ns cached mask → almost certainly MASK`. DuckDB-style dynamic costing later | Queued | static rules must be inspectable in the plan. Falsified if the rule set fires the same way on every program (it would carry no information — cf. the can-it-stay-silent twin) |

## D-WFL — the cache scoping (2026-09-19): frozen is fine, marching is the disaster

⊘ Scopes the rows below rather than retracting them. Across three sections today
the zero-copy DEFINITION slid into an anti-cache POSITION. A fold is still
zero-copy; writing a bounded mask is still not-a-fold; but writing one is a
**cache decision with economics**, not a sin. The boundary is
**recompute-or-freeze vs continuously maintain** — never copy vs no-copy.

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| D-WFL-CACHE | **Materialization is allowed when its amortized retrieval value earns it; what is forbidden is entropy accumulation solely to keep derived state current.** 64K cached masks are welcome — no sweep, no refresh, no coherence work, no CPU while dormant. COMBINE vs RECONSTRUCT becomes an EXECUTION decision (discard / cache / persist), not a permanent type distinction | Queued | `C_cache = C_lookup + p_miss·C_replay + amortized C_materialize` vs `C_always_replay`. ⊘ The ~11 ns hit cost is a PREMISE, not a measurement — same discipline as the 1.7 ns figure; measure it before any policy leans on it |
| D-WFL-CACHEKEY | **Invalidation by KEY MISMATCH, never by update.** `CacheKey = DatasetVersion + RowDomain + lens/ClassView + program + focus/input identity + external-edge snapshot`. A new version leaves every entry FROZEN at zero cost; a later request misses, replays, optionally re-caches. **This key IS the `ReplaySpec`, field for field** — one artifact, two uses: a recipe that regenerates, a key that memoizes. That identity is why invalidation is free | Queued | falsified if any world change requires touching a cache entry. A sweep over cached masks on version bump fails the wave outright |
| D-WFL-POLICY | metacognitive policy: novel → replay · frequent → cache · historical truth → persist · stale → ignore and do NOT maintain. A reused operator may carry BOTH a `ReplaySpec` and a hot entry: same domain+version ⇒ cached answer; different context ⇒ replay against it | Queued | measured hit rate and tier mix under the slice's workload (W6). A cache whose entries are never hit is waste; one hit on every call means replay was never needed |

## D-WFL-L0 — clauses 2, 4 and 5 AMENDED (2026-09-19, same day): zero-copy is not a size threshold

⊘ Two loopholes in the D-WFL-L0 section below, both closed here rather than
edited into it (append-only).

| # | amendment |
|---|---|
| 2′ | ⊘ *"T1 owns zero-copy primitive execution"* implied all of T1 is a fold. It is not — `mask_set_range`, every `*_to_mask` compare and the import paths WRITE. Corrected: **the Layer-0 fold SUBSET executes through T1 primitives zero-copy; T1 also contains explicitly materializing primitives, which are RECONSTRUCTION when invoked that way.** They stay legitimate; only their classification inside a Layer-0 program changes |
| 4′/5′ | ⊘ the fold law was stated size-conditionally (*"may not materialize an N-sized derived representation when its compact consequence can stay a range/runs/bounded window/scalar"*) two lines under *"folds are zero copy, period"*. Those are not equivalent. **Foldhood is whether a derived software representation is WRITTEN, never how big it is.** A fresh 12-word bounded mask is still materialization. Size affects reconstruction ECONOMICS, never the DEFINITION of a fold |

**Fold carriers** (they NAME an answer or region): `Count`, `Any`, an ordinal,
`[lo,hi)`, `base_word + length`, a run descriptor that names rather than
populates. **Not fold results** (they HOLD one): a populated bounded-mask
buffer, `[u64; 12]` filled from an intersection, `Vec<Run>`, a full mask — any
newly written derived buffer.

| D-id | scope | status | gate |
|---|---|---|---|
| D-WFL-W2b′ | **respec: bounded composition must not WRITE the intersection.** `WRONG: Range × resident mask → write a bounded mask → Count/Any`. `RIGHT: peek only the intersecting resident words → AND in registers → Count/Any`. The moment the bounded mask is written the program has crossed into RECONSTRUCT — legitimately perhaps, but it is no longer a fold and must be named | Queued | zero derived buffers allocated or written between the bound and the terminal, asserted by counter. A bounded-mask write fails the wave even at 12 words |
| D-WFL-T1-FUSED | the clean case for the anti-zoo rule licensing a NEW T1 primitive: a fused `popcount(a[i] & b[i])` accumulated over a word span. It cannot be expressed by the existing algebra without an intermediate buffer, so it exposes a genuinely new zero-copy operation rather than a convenience | **Shipped** (ndarray #322 + #1270); was: In PR — composition falsifier HELD at the ISA level (`U64x8` ternlog/popcnt everywhere); the slice loop landed generalized over all 256 tables (ndarray #322); differential gate met | differential vs `mask_and` + `popcount_batch_u64` over the same span; identical answer, zero intermediate bytes. Falsified if composition already achieves it without a buffer |

## D-WFL-L0 — the foundational ruling, to land BEFORE any W0/W1 code (2026-09-19)

Six clauses. Docs-only; it is the ruling the wave plan stands on, and it
corrects two errors of my own from earlier the same day.

| # | clause |
|---|---|
| 1 | **"Layer 0" does not mint a new membrane tier.** `membrane-tiers.md:48` — the ladder does not need another one. Layer 0 is the photolithographic computational MEMBRANE, spanning two existing tiers |
| 2 | **T1 owns zero-copy primitive execution** — `ndarray::simd`, `mask_*`, `ternlog`, `popcount`, `mask_shift_morton`, the strided matchers |
| 3 | **`lance-graph-mask-risc` is the T2 RISC PLAN LANGUAGE over T1**, not T1 itself. ⊘ Corrects "mask-risc is T1's ISA". Receipt: `exec.rs:25` is `use ndarray::simd::{…}` — it CONSUMES T1. A planner is not the primitive it dispatches |
| 4 | **A fold is zero-copy by definition** (`E-FOLDS-ARE-ZERO-COPY-PERIOD…-1`) |
| 5 | **Population-sized reconstruction is legal only at an explicitly named materialization boundary**, never disguised as a fold. `mask_set_range` over a full destination is not forbidden code — it is misclassified execution inside a fold |
| 6 | **The old "a mask may cross T1" wording REMAINS VALID.** A full mask may be an intentional reconstruction result; it is simply not automatically a fold result. ⊘ Corrects the claim that Seam B was already a violation of T1's existing return contract — it is a violation of the NEW fold law, recorded as a sharpening, never back-dated |

| D-id | scope | status | gate |
|---|---|---|---|
| D-WFL-L0 | the six clauses above, landed in `.claude/plans/waben-fold-execution-loop-v1.md` §1 | **Shipped (#1251)** | none — a ruling, not a measurement. Its falsifier is textual: if a future session can quote `membrane-tiers.md` to argue a full mask is a legal fold output, clause 6 failed to draw the line |

**Wave mapping this makes self-evident:** W1 ADDRESS integrity · W2 compact
carrier preservation · W3 ROTATE · W4 spatial/local operators · W5 metacognitive
feedback · W6 RECONSTRUCT economics — *where should the zero-copy program
terminate and reconstruction become justified?*

**And the residue is an EXPOSURE gap, not a compute gap:** T1 already ships the
Morton shift and the strided matchers; the missing work is at T2, making existing
computation speak the fold algebra without an N-sized carrier between
instructions.

## D-WFL — round 3: the census, the borrow/replay law, and the fold economics (2026-09-19)

Append-only; supersedes the round-2 rows where they overlap. One of these
corrects this arc's own `AttestedPlanes` preference from earlier the same day.

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| D-WFL-W1a | **W1 starts with an assembly-boundary CENSUS, not a new type.** ⊘ `SealedFacetLane` is NOT the sealed row image — it is `{ keys: Vec<FacetCascade>, witness }` (`ordered_lane.rs:180`): no NodeGuid sequence, no mask planes, no value lanes. So the aggregate `AttestedPlanes` would borrow from does not exist, and `AttestedPlanes::new(keys, masks, lanes)` over three independently-supplied args proves nothing unless it verifies their relationship — the boundary hash in a type's clothes | Queued | find where `semantic key[i]` + `NodeGuid[i]` + `mask[i]` + `value lane[i]` already meet in production. YES an object owns all four under one permutation ⇒ borrow from it, alignment unrepresentable otherwise. NO ⇒ boundary hash over ACTUAL ids is the honest first implementation. **Do not invent a sealed row image to satisfy the plan** — a NO is a real finding about Seam A's depth |
| D-WFL-W1b | **A borrow attests execution; it can never carry replay.** `AttestedPlanes<'a>` (is this aligned NOW?) and `RowDomain` (which coordinate system must be REACQUIRED?) answer different questions, are not interchangeable, and neither may contain the other. Replay = `attach` run again from owned identities. A `ReplaySpec` holds no `&[NodeGuid]` / `&Planes` / `&SealedFacetLane` / `&AlphaMask` / anything tied to `'a`. The boundary-hash cache is a runtime optimization — never replay evidence, never persisted | Queued | **Ranks ABOVE D-WFL-DET, because it defines what a legitimate replay test IS:** produce a ReplaySpec → DROP every execution object and borrow → re-open from ReplaySpec identities ALONE → fresh AttestedPlanes → replay → bit-identical. If step 3 needs any surviving pointer, cached view, ordinal map or process-local object, it was never replayable |
| D-WFL-ECON | **If thinking again is cheaper than remembering the answer, think again.** Never retain derived execution state merely to avoid replay when stacked-fold replay is cheaper than maintaining it. Retain for exactly two reasons: ECONOMIC (`C_retain = materialize+maintain+invalidate+readback` < `C_replay = ΣC_fold + C_rotation + C_local`) or SEMANTIC (crossed the Rubicon, must become history/evidence/state). ⊘ Corrects this arc's own W1 enthusiasm: `AttestedPlanes` is legitimate only as a zero-cost ephemeral view created at the fold and dropped — never a maintained aligned representation | Queued | W6 measures the real ratio. The order-of-magnitude argument (a ~10 µs sweep ≈ 5,900 fold-equivalents ≈ six 1000-fold chains on one lane) is CONJECTURE: #1245's 1.7 ns does not transfer to a whole-facet cell, per #1250. The SHAPE holds at any plausible ratio; the constant does not |
| D-WFL-SCHED | **64K thoughts are continuations, not processes.** Dormant thoughts consume ~zero compute: address/domain + lens + fold program + dependencies + tiny meta state. Scheduler law: no dormant thought may consume sweep cost merely to remain current. A sweep's cost is measured in FOLD-EQUIVALENTS — how many complete alternative chains could have run instead. Sharing a THOUGHT (a replayable operator rebound to the recipient's context) beats sharing a RESULT (expensive, stale, context-bound) | Queued | falsified if a machine holding 64K replay descriptors is not more cognitively parallel than one refreshing 64K masks. Corollary to carve deep: a scheduler spending more time keeping thoughts current than it would spend thinking them again has inverted the substrate |

## D-WFL — round 2 additions after two bot reviews on #1251 (2026-09-19; supersedes the D-WFL-W* rows below where they overlap)

Five findings verified against the tree before acceptance; two of them overturn
text this arc had already written. Append-only: the earlier sections stand.

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| D-WFL-W0 | **Two attestations, not one.** ⊘ `(key, ordinal)` is NOT a fix: with `ordinal` = post-sort position, `K→A,K→B` and `K→B,K→A` both digest as `(K,0),(K,1)`. Split instead — `OrderedLaneWitness` keeps `key_digest = H(K0,K1,…)`; a separate `RowDomain` carries `row_order_digest = H(ID0,ID1,…)` over a STABLE row identity (NodeGuid sequence or writer source ordinals), never the semantic key. Executor requires both. Duplicate keys stay legal per `ordered_lane.rs:194` | Queued | a swap of two rows behind one key must fail while key_digest, lens, version and n_rows are all unchanged. Deliverable is a DECISION: the smallest stable row identity that already exists where lane and planes are assembled — minting a new one is the failure mode |
| D-WFL-W1-AUTH | **W0 says WHAT is attested; W1 must say WHO MAY MINT IT.** Without it the defect moves up one level — `Program.row_order_digest == Planes.row_order_digest` is still metadata vs metadata. PREFERRED: `AttestedPlanes<'a>` borrowed from the sealed row image (keys + mask planes + value lanes + row-identity sequence), typed constructor, no public assembly — unattested planes UNREPRESENTABLE. Second best: recompute `H(NodeGuid_0…n)` once at the attachment boundary, cached against the immutable borrow. REJECTED: a digest field on a freely-constructed `Planes` | Queued | THE acceptance case: identical keys / version / lens / n_rows / key_digest / `RowDomain` **copied by the caller**, but row identities A↔B swapped and one value plane swapped to match ⇒ execution MUST refuse before the `Range` is consumed. Red before the fix, green only when the actual executed plane ordering is attested |
| D-WFL-W1′ | ⊘ **Carrying a `RowDomain` is not verifying one.** Comparing program-domain against `planes.domain` compares two metadata copies; a caller can permute a lane with every label intact, so a metadata check PASSES the permuted-planes falsifier. Three enforcement shapes: derive the digest from lane contents; carry the seal's permutation; or make `Planes` constructible only from a sealed lane (unattested planes unrepresentable) | Queued | the permuted-planes case is load-bearing precisely because a metadata-only check passes it |
| D-WFL-W2a′ | scratch necessity must be DERIVED from the validated program shape (`requires_scratch() == false` for the range-terminal shape), never an ad-hoc caller flag — a flag is a claim, a derived predicate is a proof | **Shipped (#1268)** — `Program::requires_scratch()` is derived from `fused_terminal`/`fused_ternlog`, never a caller flag | scratch words required = 0, mask words written = 0, answer = `hi-lo`. A zero-mask program still demanding `words_for(N)` fails the wave |
| D-WFL-W5′ | ⊘ the `w_slot` = thought-track hypothesis is close to REFUTED: `AttentionMaskSoA::touch` (`attention_mask.rs:83-88`) finds by `mailbox_id` alone and overwrites `w_slot`, so a second track at one node ERASES the first. Do not write an acceptance criterion assuming two tracks visible at one NodeGuid | Queued | either a separate mailbox identity per track with that mapping carried explicitly, or the identification is wrong |
| D-WFL-W5″ | the publication decision must test the DELTA's own emptiness, not `Terminal::RangeAny`. RangeAny is endpoint arithmetic for one un-`under`ed `Pred::Range`; `delta = A_{t+1} \ A_t` is an arbitrary, possibly fragmented mask, so a non-empty PREFIX reports "publish" on every converged step | Queued | a fixed-point step (delta empty, prefix non-empty) must publish nothing |
| D-WFL-W6.0 | **ATTEND vs EPISTEMIC FIRE.** `AlphaOverlay` is attention memory, not epistemic truth. Ruling: *a non-empty Boolean delta is sufficient for an ATTENTION effect and never sufficient for an EPISTEMIC effect.* Attention may move focus and the alpha trace; epistemic effects require provenance + evidence identity before touching TruthU8/NARS | Queued | the floor that unblocks W6 without a full cognitive theory. Falsified by any path where a bare intersection revises truth |
| D-WFL-W6t′ | the write-tier ladder is SPECIFIED now and BUILT after W6's measurement. Run W1→W5, measure current `claim()`, and build the smallest meta-atom/replay surface the measured workload demands — or drop the tiering if costs are not widely separated | Queued | building it before writes are proven to dominate THIS loop is the failure this plan warns about, one level up |
| D-WFL-DET′ | a replay spec is MORE than `RowDomain + program`: it owes the complete deterministic input identity — row domain/snapshot, program identity, LENS identities, focus/carrier input, external-edge snapshot, deterministic parameters. Proof obligation, not necessarily a struct | Queued | the determinism gate precedes the replay tier being BLESSED, not merely used. Miss one input and replay returns a different answer while looking valid |

## D-WFL — REVISED wave order after review (supersedes the flat D-WFL-1..7 section below, 2026-09-19)

⊘ The `D-WFL-1..7` section further down was written before external review of
#1251. It is left intact (append-only) and is SUPERSEDED by this one. Changes:
a fourth seam (**Seam D**, semantic→Morton rotation) was missing and gets its
own wave; the duplicate-key recommendation is withdrawn; the range work splits
in two; `AlphaFocus` is disqualified as the focus carrier; `claim_ordinals` is
deferred behind a measurement. Governing rule: **never build the next layer
until the current one proves its compact result survives into the actual
consumer.**

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| D-WFL-W1 | row identity + order attestation: `RowDomain {version, lens, permutation-or-row-identity, n_rows}` on `Planes`, checked in `validate`. Binds to the PERMUTATION — NOT key uniqueness (`ordered_lane.rs:194`: equal keys are indistinguishable, so refusing duplicates is a semantic regression that also proves nothing). Also the precondition for replay (`E-REPLAY-CAN-BE-CHEAPER-THAN-STORAGE-1`) | Queued | wrong-version / wrong-lens / permuted-planes (same rows, same length, same key digest, different associated order), each disable-verified RED first. Falsified if a permuted-planes program still returns the oracle's answer |
| D-WFL-W2a | range-native terminals, ZERO scratch: `Count = hi-lo`, `Any = lo!=hi`, gated on the program being exactly one un-`under`ed `Pred::Range`. Requires `execute()`'s unconditional `scratch.words == words_for(n_rows)` check to become conditional on the program needing planes | **Shipped (#1268)** — `fused_terminal` un-gated `Pred::Range`: Count = hi−lo, Any = lo<hi, zero scratch (`exec.rs` `run_fused`) | N from 1K to 100M, same width, varying absolute position — **mask words written must be 0**. Falsified if any mask word is written, or cost moves with N or position |
| D-WFL-W2b | bounded mask composition: `Range ∩ resident aligned mask → Count/Any` over words `w0..w1`. Needs a real operand descriptor (global `base_word` + local length + tail semantics + row-domain), because local word zero is not global word zero. Do NOT narrow generic `Scratch` until the descriptor has a real consumer | Queued | touched words == the offset-aware span `floor((hi-1)/64) - floor(lo/64) + 1` (equivalently `<= ceil(width/64)+1` — a span straddling a word boundary touches one more word than an aligned one of the same width), tested at BOTH aligned and unaligned `lo`, and flat in N and in position |
| D-WFL-W3 | **Seam D — the semantic→Morton rotation probe.** Same NodeGuids, semantic bound → Morton tile positions. NEW; the crux of the whole arc | Queued | bytes touched, fragments, index build cost + footprint, reuse count — measured on an INDEPENDENTLY-ORDERED lane (a fixture pre-built in Morton order has assumed the answer). Falsified (as a cheap rotation) if it is a per-row hash scatter with no reuse — which relocates the resistance rather than removing it |
| D-WFL-W4 | one CLOSED Morton tile (`4^k`, trie-aligned). Not a moving aperture: `mask_shift_morton` treats the slice as the field and drops edge carries | Queued | the hex probe's existing axial-BFS oracle + degree-one control + sparse delta-frontier arm, same terminal on every arm. Falsified by any tile-edge mismatch, or by an advantage surviving the degree-one control (then it is not hex) |
| D-WFL-W5 | focus produced by the result — narrowing, translation, splitting, reopening. **Tile-local**: `AlphaFocus` is disqualified as the carrier because `cell:122` / `any_rung_mask:158` (×10) / `unlooked:175` / `rung_reach:183` all materialize a full-population mask on the READ side | Queued | one trace where changing the local result changes the next region processed, same final answer as the reference route |
| D-WFL-W6 | publish through the EXISTING `AlphaOverlay::claim()` — 512-byte row, GUID hash, scanpath, visits — deliberately, and measure it. `claim_ordinals` deferred and SPLIT: the input coordinate (no stored bytes) vs the storage contract (two different changes) | Queued | a per-stage cost line, not a speedup. FIRE writes what the read already had, so any re-addressing at the write is pure loss — quantify it before removing it |
| D-WFL-W7 | second context reacts at the same NodeGuid; owner-stamped `cast` → `collect_casts` → `seal` → `commit_cycle` → one `DatasetVersion`, assembled outside `tests/` | Queued | exactly one version per cycle, append-only, owner ≠ 0. No new transport, no per-cell message, no `KanbanActor` resurrection |
| D-WFL-W6t | the WRITE-TIER ladder, measured inside W6: meta kanban atom (a hypothesis, never an SoA row) < replayable task (descriptor) < materialized effect (alpha/SoA row). Writing is the expensive part, so a speculation must not cost what a conclusion costs — the rubicon is where an atom earns a row | Queued | cost per tier (bytes + µs) AND tier mix under the slice's workload. Falsified if the ladder is not strictly increasing by a wide margin (then drop the tiering rather than maintain it), or if the expensive tier fires on every speculation (then there is no rubicon) |
| D-WFL-DET | determinism gate for replay: same `RowDomain` + same program ⇒ bit-identical mask, across repeated runs, SIMD backends, and process restarts | Queued | MANDATORY before any wave relies on replay. A wrong replay still returns a plausible mask, so silent breakage is the only breakage mode |

## D-WFL — the Waben fold execution loop (D-ids minted 2026-09-19, plan `.claude/plans/waben-fold-execution-loop-v1.md`)

Operator-supplied architecture (`waben_fold_architecture.md` + its implementation
prompt, 2026-09-19), grounded against `main` `25988f3c` / ndarray `40a71ad`.
PROPOSAL — no code authorized yet. The arc's own framing: the parts exist and are
never assembled, so these are assembly steps, not constructions.

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| D-WFL-1 | bind the bound to the planes it executes on: `RowDomain {version, lens, digest, n_rows}` lifted from the fields `OrderedLaneWitness` already holds; `Planes.domain` + a `validate` check. Duplicate keys: recommend `SealedFacetLane` REFUSE to attest rather than widen the digest | Queued | wrong-version / wrong-lens / duplicate-key falsifiers, each disable-verified RED first, **plus** a permuted-planes case (same rows, same length, same key digest, different order) that must be rejected. Falsified if a permuted-planes program still returns the oracle's answer |
| D-WFL-2 | let the range stay a range: `Terminal::{RangeAny, RangeCount}` (arithmetic on endpoints, gated on the program being exactly one un-`under`ed `Pred::Range`) + a `BoundedMask` scratch window lifting `touched_write`'s `(base_word, words)` shape out of the probe | **Partially shipped (#1268)** — range Count/Any landed as a fused lowering, not as `Terminal::{RangeAny,RangeCount}`; the `BoundedMask` window is NOT built; was: Queued | touched-word counter asserted against `(hi-lo)/64 + 2`, with width and ABSOLUTE POSITION varied independently. Falsified if touched words grow with `n_rows` at fixed width, or with position at fixed width |
| D-WFL-3 | one exactly-specified Wabe tile — CLOSED (`4^k`, trie-aligned), not a moving aperture: `mask_shift_morton` treats the slice as the field and drops edge carries, so a subspan is not a restricted global shift. `H(F) = F`, locality holds trivially | Queued | the hex probe's existing axial-BFS oracle + degree-one control + sparse delta-frontier arm. Falsified by any tile-edge mismatch, or by an advantage that survives the degree-one control (then it is not hex) |
| D-WFL-4 | `AlphaOverlay::claim_ordinals(&AlphaMask, rung)` beside the existing address-keyed `claim` — closes the ordinal → GUID → hash → ordinal round-trip at the publication boundary | Queued | published bytes + claimed-row growth counted per claim; a no-change step publishes zero, an inhibitory change publishes non-zero. Falsified if claimed bytes still scale at 512 B/claim |
| D-WFL-5 | the assembly / first slice: 65,536 rows, two lenses (and a DEMONSTRATION that the lane is unattestable under both at once), two W-slots, two rungs, one closed tile, one irregular edge entering sideways, `AlphaFocus` as the focus carrier | Queued | one trace where changing the local result changes the next region processed, with the same final answer as the reference route; no allocation sized by `n_rows` between bound and tile entry, asserted by counter |
| D-WFL-6 | `LaneRef::Strided {base, stride, group}` mirroring `ndarray::simd::ternary_match_strided_to_mask` — the gap `ir.rs:21-27` already names | Deferred until D-WFL-5 needs it (a facade word with no consumer is the anti-pattern) | differential vs a contiguous copy of the same lane |
| D-WFL-7 | one real publication through the existing owner: `BatchWriter::cast` → `collect_casts` → `seal` → `LanceCycleWriter::commit_cycle` → one `DatasetVersion`, assembled outside `tests/` | Queued | exactly one new version per cycle, append-only, owner ≠ 0 on every published row. No new transport type, no per-cell actor message, no `KanbanActor` resurrection |

## D-DIAMOND-1 — dual fold substrate over the shipped `FacetCascade` (D-ids minted 2026-09-18, plan `.claude/plans/d-diamond-1-dual-fold-substrate-v1.md`)

Operator-directed probe arc from `main` `a2a51012`: «Can one canonical 8×2×8-shaped carrier
support both point-peek and population-mask traversal, with semantic hierarchy reduced to
prefix/bound folds, while async writes remain invisible to sealed readers?» Verdict vocabulary
fixed in advance: PROVEN / BOUNDED / FALSIFIED. Fence: no GridLake, no placement, no JC
cleanup, no planner redesign, no new graph abstraction.

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| D-DMD-R1 | tile 0 is canon: fix the semantic projection in `FacetCascade::shared_prefix_tiles` (classid tile swap on the XOR); stored LE image unchanged | **Shipped (commit 1).** `ISS-SHARED-PREFIX-TILES-CLASSID-INVERSION` recorded; one existing expectation flipped and annotated | F1 seen RED against `a2a51012` (lens said 0 shared tiles for same-concept/different-app), GREEN after; F5 depth test likewise |
| D-DMD-R2 | the ordering witness — «numeric projection order over the canonical LE image», «storage-attested, planner-consumed»: `ordered_lane::{OrderedLaneWitness, SealedFacetLane, WitnessError}`, `FacetCascade::{semantic_tiles, from_semantic_tiles, cmp_numeric_projection, semantic_u64_halves}`, `SemanticPrefix` | **Shipped (commit 1).** contract 1356 → 1367 tests | R2 tuple order == semantic-tile lexicographic, ≠ byte-wise image order; F2 shuffled lane unattestable + unwitnessed bound caught; F3 forged/stale/re-sealed witness rejected before any bound |
| D-DMD-L | witnessed prefix → bound lowering: quack `Cmp::Range` + `PrefixLowering` + `Filter::prefix_facet` (no witness → `MatchU64` sweep; rejected witness → sweep + reason) | **Shipped (commit 1).** quack 14 → 17 tests | bound and sweep lower the SAME predicate at every depth 0..=8 (differential vs oracle); a rejected witness emits no `Range` leaf |
| D-DMD-L2 | R2 gains a `SemanticLens`: storage is a content-blind ordinal, "sorted" only means something under a named projection — the witness now carries `lens` and `bound()` rejects a mismatch before searching | **Shipped (commit 2).** Forced mid-arc: operator rejected a first probe draft that put a per-row sweep on P3's "fold" arm and an O(N) mask allocation on P2's write — see `E-NO-FOLD-REPORTS-AN-O-POPULATION-COST-1` | contract 1367 → 1368 tests; one lens variant shipped (`CanonHighTiles8`); `WitnessError::LensMismatch` |
| D-DMD-P1 | point universe: 8-tile `is_ancestor` latency, six pair classes, corrected tzcnt lens vs peek chain | **Shipped (commit 2).** All three arms cluster 1.7–4.2 ns; the 1.72 ns axis-chain number does NOT transfer to the whole-facet 8-tile cell | oracle-first verified; `is_ancestor` checked against all three arms + the class's expected LCP before timing |
| D-DMD-P2 | field universe: witnessed bound + `touched_write(lo,hi) -> (w0, dst)` (base word offset; cost O((hi−lo)/64) at any position, never `words_for(n_rows)`) vs a `reference_sweep_ns` comparator (never summed into the fold total) | **Shipped (commit 2, corrected in review).** Flat 22.0–23.1 ns across N=1K→1M (1000×) AND flat 20.5–21.7 ns across positions 500→3,999,900 at fixed 100-row width; old whole-lane-sized buffer grew 34→4,620 ns (~134×). Speedup 119×–707× at 1M | F4 anti-vacuity on every timed range; flatness falsifier across N; `f_touched_write_is_position_independent` across position (disable-verified red against the first fix, which was O(end position)) |
| D-DMD-P3 | fold intersection over one ordinal via a probe-only `JointIndex` (Morton-interleaved joint key, equal depths only, `JOINT_MAX_DEPTH=4`) — zero sweep calls in the fold path, verified structurally (`ternary_match_u64_to_mask` appears ONLY inside `reference_sweep_ns`) | **Shipped (commit 2, corrected in review).** Build 61.2 ms (1M rows, once — the win is CONDITIONAL on this index existing); bound 69–79 ns thereafter, **89–98 ns including `materialize_rows`** (the comparable column: the comparator emits a full original-ordinal mask) vs 745,473–797,268 ns for two sweeps + AND — **8,135×–8,376×** (timing the bound alone inflated this to ~10,700×). Tenant lane confirmed unattestable over the ontology ordinal (`WitnessError`, inversion at row 1) | F4: `kept ∩ >= 32` (INTERSECTION_FLOOR), neither side a subset; no join structure, no shipped second lens |
| D-DMD-P4 | sealed reader under an open writer: peek/bound distributions (min/median/p90) ± writer, seal-sort, attest, publish | **Shipped (commit 2).** No perturbation beyond noise; pinned lane's digest and validation unchanged while the writer published a strictly higher version | «open-lane producer arrival order must not perturb reads from the sealed image» — held |
| D-DMD-F | the five falsifiers F1–F5 | **All shipped and green** — F1/F2/F3/F5 at contract+lowering level (commit 1), F4 enforced at runtime throughout P2/P3 (commit 2) | see plan §3 |
| D-DMD-V | **Verdict: BOUNDED.** The dual peek/mask substrate works and the bound/fold wins materially in its region, but the region has named edges: P1's 1.72 ns does not transfer to the 8-tile whole-facet cell; P2's crossover is real (≈N=256–512) and depth-dependent; P3's ~8,200× fold (materialized, the comparable output) is CONDITIONAL on a prebuilt `JointIndex` (~61 ms/1M rows, amortized over queries) that a second, independently-ordered lane needs by construction, since one sequence is monotone under one lens at a time | **Landed.** Full narrative: plan §5 | none — this is the terminal ruling for D-DIAMOND-1 |

## three-carrier prefix folds (D-ids minted 2026-09-17, plan `.claude/plans/three-carrier-blast-radius-v1.md`)

Arose from the −32 offset correction sweep (#1244) and the operator's challenge to it.
Doctrine: `.claude/knowledge/three-prefix-fold-carriers.md`. Board:
`E-THREE-CARRIERS-THREE-FOLDS-1`.

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| D-TCF-1 | probe the facet per-axis LCP four ways and settle which fold the byte-addressed carrier wants | **Shipped.** `examples/facet_axis_lcp_probe.rs`, 64K pairs, min-of-7, oracle-first. Chain PEEK **1.72 ns** vs masked `u128` **3.64 ns** on random; PEEK wins at every workload; the two pack-to-register arms are slowest | all four arms must agree with the shipped API before timing; the depth knob must bind (A: 1.66 → 3.50 ns over depth 0..5, +111%) — a flat slope would mean the early exit is not the mechanism |
| D-TCF-2 | revert `shared_axis` to the chain fold; keep the differential test falsifiable | **Shipped.** Masked form retained as `masked_axis_oracle` under `#[cfg(test)]` — direction reversed so the test compares shipped-vs-oracle, not shipped-vs-itself | post-revert re-run reproduces the ordering (A 1.76 / C 4.48); 1354 contract tests green; the prior disable-run (swap hi/lo masks ⇒ fail at `hi flip at tier 0`) still holds on the oracle |
| D-TCF-3 | name the three carriers and the law that separates them | **Shipped.** `.claude/knowledge/three-prefix-fold-carriers.md` — bit-planes / nibble path / facet cascade; *masking wins when the slice is granular, PEEK wins when the slice is addressed* | falsified by a fourth carrier, or by one carrier consuming another's fold. Two greps must stay empty: `FacetCascade` in `mailbox_soa.rs`; `trailing_zeros\|leading_zeros` in `hhtl.rs` |
| D-TCF-4 | carrier-2 (`NiblePath::common_prefix_depth`) masked rewrite | **Queued — CONJECTURE, deliberately unbuilt.** `ISS-NIBLEPATH-FOLD-IS-CARRIER-2-UNMASKED`. This is the carrier the 2026-09-16 instinct was right about | must be probed on ITS OWN carrier first (G-PROBE). Landing it on entry (16)'s number would be the original defect recurring |
| D-TCF-5 | blast-radius census of all three carriers + their seams | **Queued.** Plan above, passes 1–4, read-only | G-EXH (walk, not a chosen file list) · G-FOLD (every fold site carries a carrier) · G-SEAM (owner-in / owner-out / cost) · G-ZERO (a "no callers" claim verified by opening, never by an empty grep) |

## elk/ro factfinder — the meet, the horizon and their generality (D-ids minted 2026-09-15, probe `.claude/probes/elk-generality-v1/`)

Arose from the EWA 12-hop fanout question ("would MQ offer a cheap gating"). No plan
file: this is a measurement arc against SHIPPED `ogar-elk` / `ogar-ro` plus the
`obo-core.soa` bake, not a build. Rows are findings with their falsifiers, and two of
them **reverse a verdict published earlier in the same session**.

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| D-ELK-0 | decode `obo-core.soa` (60,478 rows × 512 B) well enough to walk the `is_a` spine: key tail `family:u16 ++ identity:u16`, degree histogram at `row[16+p]`, 23 edge lanes at slab offset 112, numerics biased `+1` with stored `0` = pad | **Done — falsifier-verified.** 141,462 edges by degree histogram == 141,462 by independent lane walk, **0 of 60,478 rows disagreeing**. Census: `is_a` 82,097 · `part_of` 26,532 · `has_quality` 12,486 · `Other`(erased) 9,809 · `has_anatomy` 6,514 · `has_location` 2,912 · **`has_phenotype` 1,112** | two independent counts of the same quantity must agree row-by-row, not in aggregate. ⊘ I first cited **68,797** rows from `fetch-bakes.sh`'s header — that header describes the PRE-FLIP bake; `30,964,736 / 512 = 60,478` matches `bakes.tsv`'s own gate `soahead:60478@0x91010000` |
| D-ELK-1 | does `meet_via(has_phenotype)` — the crossing the doc comment names — have a substrate to cross? | **Done — the named crossing is the SPARSEST edge in the bake.** 1,112 `has_phenotype` edges reach **918 of 23,776 diseases = 3.9 %**. The predicate the design doc uses as its worked example is present on fewer than one disease in twenty-five | census is the gate; no threshold to pass, the number IS the finding |
| D-ELK-2 | is the 12-hop downward fanout cheaply gatable by ancestor count (the operator's MQ-gating question)? | **Done — NO, and the correlation is the wrong sign.** Spearman(\|ancestors\|, \|descendants@12\|) = **−0.143**. `is_a` downward: mean 41.8 / median 4 / max 23,224 (root); frontier bell-shaped `[1,4,155,2121,5984,6297,4641,2724,978,281,35,3]` peaking at hop 6. `part_of`: mean 297 / median 5 / max 11,566, **5.5 % of seeds exceed 1000** | a cheap gate needs \|ρ\| large and positive; −0.143 kills it. Anti-vacuity: the fanout distribution is measured, not assumed — median 4 against mean 41.8 is the skew that makes a mean-based gate useless. **⊘ RE-SCOPED 2026-09-15 (operator correction, same day):** this kills **PREDICT-to-gate** — forecasting fanout size in order to skip a seed. It says **nothing about TRUNCATE**, and truncation is what the operator actually proposed: MQ is an ACCESS DISCIPLINE (a bounded legal move set held as a torch), not a predictor. Under truncation you never forecast — you bound the advance and let the tail go, so the median-4-against-mean-41.8 skew is the **argument FOR** truncation, not evidence against gating. The row's measurement stands verbatim; its scope was too wide. Truncation is UNTESTED — see `E-BOUNDED-ATTENTION-BUYS-REACH-AND-A-DISTANT-HOP-IS-A-TERNLOG-NOT-A-SEMIRING-1` and `ISS-NO-MASK-HOP-OP`; the relevant measured number is the torch's loss budget (top-6 successor mass 0.9792/0.9943, D-HXP-1 CAPACITY), which I had filed under a half-struck result. |
| D-ELK-3 | does depth-rank over the meet reproduce `LensClosure::most_specific` without the pairwise test? | **Done — REVERSED TWICE.** Descending (my sign error) 6.7 %, published as *refuted*; ascending **84.6 %** (min-max) / **85.1 %** (min-sum), 3/3 on the clinical pairs. Then D-ELK-4 re-scoped it: taxonomy-shaped, not lens behaviour | RA/Still's/Felty's all returning `"disease"` (the ROOT — the node farthest from every seed) is what exposed the sign. A ranking that returns the root for every clinical pair is reporting the most GENERAL ancestor |
| D-ELK-4 | **generality control** — same arm code on a second graph, so "the lens behaves like X" is separable from "a taxonomy behaves like X" | **Done — DIVERGES 48.6 pp, and the divergence survives both confounds.** MQ 36.0 % vs MONDO 84.6 %. A4 non-vacuous: identical (neither graph has a single `\|I\|==1` pair). A5 braided-only: 47.5 pp — braiding is directional inside MONDO (flat 13/13 vs braided 152/182) but explains almost none of the gap | **PRE-REGISTERED**: "if ASCENDING agrees across both, the result is the LENS's; if it diverges, it was the taxonomy's shape." A4 and A5 are the two confounds that could fake a divergence; a gap surviving both is structural. **Mechanism still unnamed** — see `ISS-ELK-DENSITY-UNISOLATED` |
| D-ELK-5 | horizon width sweep — is an empty meet at width `w` one answer or two? | **Done — two, and code returning `∅` for both cannot tell them apart.** MONDO CUT 194→3→0 at `w`=1/7/14 (recall 0.1→84.5→100 %); MQ 178→85→21 (0.3→24.2→64.5 %). True EMPTY is width-invariant: MONDO **5**, MQ **0** | EMPTY must not move with `w` and CUT must — both hold, which is what makes the two causes separable at all. Same missing symbol `E-THE-BOXCAR-HORIZON-IS-NOT-A-DISCOUNT…` argued for from the other side |
## quack-duckdb-surface (D-ids minted 2026-09-14 with the crate)

`crates/lance-graph-quack` — DuckDB's operator set with every operator lowering
to a `lance-graph-mask-risc` `Program`. The crate builds programs and never
evaluates one; `execute` stays the consumer's call on a scratch it owns.

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| D-QCK-0 | `Filter`/`Cmp`/`Agg`/`Query` + `lower` — predicates, AND/OR/NOT, COUNT/ANY/ALL/SUM/MIN/MAX | Shipped (`30924a8`, extended `18c1d85`) | every shape diffed against a per-row oracle that never sees a `Program`; anti-vacuity `0 < selected < n` per case |
| D-QCK-1 | `Filter::Plane` — a resident mask plane as a predicate; the honest "every row" the scaffold owed | Shipped (`18c1d85`). Zero ops, zero slots; projection of a plane returns the PLANE, not a copy | `a_resident_plane_alone_is_a_zero_op_program` pins ops empty + slots 0 + the terminal's operand |
| D-QCK-2 | the survivor skip — an `AND` with a plane child gates every comparison beneath it (`Pred{under}`); the gate passes through `NOT`/`OR`, the DROP does not | Shipped (`18c1d85`). Disable-verified twice: dropping under a negation, and dropping with no child vanishing, both redden | `the_gate_reaches_every_comparison_and_is_dropped_only_where_it_vanishes` — can-fire (slice: all gated, alpha implied) AND can-stay-silent (`alpha & !X`: still gated, alpha stays a leaf) |
| D-QCK-3 | `lower_fused` — the Boolean skeleton through `mask_risc::fuse` | Shipped (`18c1d85`). Both lowerings run against the same oracle on every fixture | `the_fused_lowering_trades_slots_for_passes` pins BOTH sides (2 passes/2 slots vs 1 pass/4 slots), so a fuser that stopped fusing and an emitter that started allocating per leaf each fail their own line |
| D-QCK-4 | projection — `Agg::Rows` (`Terminal::Keep`, the mask IS the result) and `Agg::BlendI32` (the CASE shape) | Shipped (`18c1d85`) | the kept mask materialises to exactly the oracle's rows; the blend must actually pick from `els` somewhere |
| D-QCK-5 | `lower_group_by` — two-phase, a mask plane where the hash table would be; K gated equalities over the kept filter | Shipped (`18c1d85`). K programs not one, because the IR names no strided operand and no group terminal — `masked_strided_group_sum` exists in the facade and cannot be reached from here yet | per-group counts and sums equal the oracle's AND sum to the ungrouped count (the partition identity); a grouped blend is refused, not answered wrongly |
| D-QCK-6 | the 64k vertical slice `COUNT(alpha & ((A&B)\|C))` across five arms | Shipped (`18c1d85`) — closes Phase 3+6 | oracle, both lowerings on the executor, both on the reference evaluator, one number; two-sided anti-vacuity (subset of alpha AND strictly below the ungated remainder) |
| D-QCK-7 | the join — `src_mask → hop → dst_mask` | **Blocked** on mask-risc's PR5: there is no `hop` op to lower to | — |
| D-QCK-10 | the lowering convergence — `lgj-abi`'s `plan_lower` (a flat op list) and `quack::lower` (a Boolean tree) pinned equal. **A differential, deliberately NOT a delegation:** quack is a DEV-dependency of `lgj-abi`, because the membrane must not depend on a consumer of the IR it serves | Shipped (lance-graph-java `8ad1a1b` + `e9bf3aa`, `native/lgj-abi/src/exports/tests/lowering_convergence.rs`). Five disables red. Two dead fixtures found: `LT_I32(500)` on a `-150..=361` lane made the whole 16-vector arity-4 arm inert (15 → 21 of 28) and made a real `LE_I32 → LtI32` mis-map INVISIBLE (measured: red at operand 300, green at 500) | `the_two_lowerings_agree_on_every_combine_vector` (28 vectors, `assert_eq!(non_degenerate, 21)`), `the_all_rows_shortcut_is_the_same_condition_on_both_sides` (two-sided: 3 `AllRows`, 25 not), `every_opcode_maps_to_the_same_predicate_in_both_lowerings` (`assert_eq!(proper_subset, 9)` + the TCAM half-swap) |
| D-QCK-8 | accumulator gating — an `AND` gates each later child under the accumulator built so far, not only under a resident plane. The same rule `lgj-abi`'s `plan_lower` already had; the two lowerings now implement one law | Shipped. Disable-verified 3×: gate-never-on-accumulator, an `OR` gating its children on its own accumulator, and `hoist_gate_subset` never rotating — each reddens | `the_gate_reaches_every_comparison_and_is_dropped_only_where_it_vanishes` via the new `gate_shape` helper (all-gated / on-accumulator / dropped, three facts not two); `every_lowered_filter_agrees_with_an_independent_per_row_reading` is what catches the DROP going unsound |
| D-QCK-9 | A1 `Filter::and_by_skip` — the caller's measured skip score orders an `AND`'s conjuncts. DuckDB's hill-climb NOT ported (see the corrected reason) | Shipped, with the matrix's A1 falsifier RUN (`examples/adaptive_order_probe.rs`, 65 536 rows × 5 conjuncts × all 120 permutations × 4 regimes). Order moves the skip fraction, so A1 is **ADAPT conditionally** — inert in 2 of the 4 regimes, and the pre-registered *representative predicate stream* half was never run (matrix §9). ⊘ **Corrected 2026-09-15:** this row read "the control signal is DEAD WORDS, not selectivity" — the probe never ranks by either signal and never calls `and_by_skip`, so only the between-regime diagnostic is supported; and the "hill-climb explores the wrong landscape" reason was MEASURED FALSE (`[4092, 3069, 2046, 1023, 0]`, deltas all −1023: a monotone ramp). The real reason is that this crate never executes | `skip_ordering_moves_the_work_and_never_the_answer`: the reordering agrees with the oracle (not with the other lowering), the emitted program's first predicate is the highest-scored, and descending/no-sort disables both redden. **The probe itself is run by no gate** — `cargo test` compiles an example and never executes it — so the four-row table is a measured-once observation, not a pinned one ⊘ **2026-09-15, operator ruling (E-256-BY-256-IS-EXACTLY-64K-THE-RAILS-SKIP-UNIT-IS-ITS-HI-BYTE-AND-A-QUARTER-BLOCK-IS-A-REMAINDER-1):** the clustered figures were the `/50` quarter-block cut's; re-measured on the byte boundary (`/48`, the rail's hi byte) → 116 survivors (0.177 %), 99.61 % in both words and 256-row blocks; selective in blocks 0.00 → 61.91 %. The probe now prints both units and the ramp. ⊘ Same day (E-THE-RAIL-IS-A-NEEDLE-NOT-A-MASK-…-1): "the rail's hi byte" as skip unit was my reading — a rail is a 2-byte row ADDRESS, not a mask; the block is the tile's 2-nibble cell; numbers unchanged. ⊘ Same day (E-A-THOUGHT-MASKS-ITSELF-BY-ITS-DISTANCE-FROM-ROOT-…-1): the radius is STEPLESS — the probe sweeps d = 40..=56, 2^(56−d) rows each; words saturate at d = 50, blocks at d = 48 |

## deepnsm-v2-lexical-address (D-ids minted 2026-09-30, `.claude/plans/deepnsm-v2-lexical-address-v1.md`; harvested from closed #1303)

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| D-LXA-1 | `LexicalAddress(u16)` newtype (reading key, beside the surface-form `WordId`) + `ReferenceSet {id, version, sha256, key_kind}` + `ReferenceCoverage` (a reference version's coverage plane; no `From`/`Into`/`AsRef` to or from `AlphaMask`, no setter after the bake; plan §3.1); cross-reference read refused | Queued | G-LEX (typed values): every declared entry resolves under its reference's own key — `(word, PoS)`, `(lemma, PoS)` or `(word, Ambiguous)`; wrong reference refused; bare `u16` is `compile_fail`; a `ReferenceCoverage` passed as or built from an `AlphaMask` is `compile_fail` (with a passing twin built from the bake's words) |
| D-LXA-2 | `lexical_correspondence.tsv` generator (id4096 / id5k / id20k / Exact·Ambiguous·Missing, three digests) | Queued | G-REF: re-derivation reproduces the measured table incl. "4 of 4,264" with ordinal 0 counted; one hand-edited ordinal reddens |
| D-LXA-3 | the COCA bake: identity table (lemma, PoS, `lemma_evidence`) + surface-form table (form, reading, `f` listed-reading share), u8, offline; unknown = unset bit in the table's `ReferenceCoverage` plane, fill byte 0 | Blocked — shares `academic_20k.csv` with D-LXC-4 (Blocked); must not duplicate that loader. (`ISS-LXA-ALPHA-FIT` resolved 2026-10-03: known = the reference set's `ReferenceCoverage` plane, not alpha) | byte-identical re-derivation; surface `the` f = 1, surface `record` → n/v both 0 < f < 1; all-unambiguous fixture stays f = 1 |
| D-LXA-4 | six-slot ClassView reading of a 12-byte facet as six `LexicalAddress`es under one `ReferenceSet`, carried by a new classid / reading mode; existing `Cam96` / `SpoFacet` readings unchanged | Blocked — a contract change needing its own contract plan (not yet written); home (second facet vs `Identity` tenant) OPEN | X-written / Y-read refused; (X, v1)-written / (X, v2)-read refused; slot rotation changes the resolved words |

## cypher-mask-lowering-v2 (D-ids minted 2026-09-30, `.claude/plans/cypher-mask-lowering-v2.md`)

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| D-CML-0 | verify the upstream/fork file split; crate skeleton `lance-graph-cypher-mask` (member, `lance-graph` at `default-features = false`) + import fence; CI lines; `nm` over a release `[[example]]` (OQ-CML-1) + `cargo tree` features check | Queued | F-CML-UP (one byte in `parser.rs` reddens); F-CML-FENCE (per module path) |
| D-CML-1 | `Route {Mask, Upstream}` + `run` stub refusing everything with `RF-NOT-LOWERED` | Queued | under `Mask` a counting shim on the upstream entry reads 0 (F-CML-NOMIX) |
| D-CML-2 | classifier over the public `LogicalOperator` → lowerable or a §5 `Refusal`; ⊘ 2026-09-30: #1305's `consumer_semantics()` NOT ported (plan §12) — only its three pattern-shape refusals and fixtures; W0-b census re-run per refusal variant | Queued | F-CML-REFUSE (every variant fired by a committed query) + F-CML-QUIET |
| D-CML-3 | `LabelBinding` label → `LabelDTO` → `u32` classid; property layout `(offset, width, kind)`; relationship carrier/direction declarations checked against `ClassView::edge_codec_flavor` | Queued | an unbound label refuses (`RF-UNBOUND-LABEL`); F-CML-UNDECLARED; F-CML-CARRIER |
| D-CML-3b | contract-first: a row-pointer reading of an in-row field (`ClassView` / flavor variant, declared width; a `u8:u8` rail never widened) | Queued — its own contract PR | a class without the reading refuses every relationship declaration |
| D-CML-4 | node + equality/facet predicate + Boolean lowering through `mask_risc::execute` over `&[NodeRow]` (`EqU32Strided`, `NeU32Strided`, `MatchFacetStrided`, `Ternlog`); ordered compares / value aggregates refuse `RF-NOT-LOWERED` until 5a; `match_nodes_by_class` unused | Queued | F-CML-SUPPORT set equality vs DataFusion `DISTINCT`; wrong-immediate reddens |
| D-CML-5a | substrate-first: strided lanes with a declared field width for ordered `I32` compares, `MaskedSum/Min/MaxI32`, `Gather`, `ScatterOrU32`, `CountKeyRunsU32`, `EqU32Via` — `ndarray::simd` first, then mask-risc; proposed as scope for mask-risc PR5; decides OQ-CML-4 | Queued — its own PRs | differential against each contiguous form |
| D-CML-5 | hop over a declared in-row carrier: pull (`Gather`, one program per hop, source as a `Foreign` plane) first; push (`ScatterOrU32`) only as the last hop; no external edge table | Queued — waits on 3b and 5a | asymmetric fixture; one-population refusal |
| D-CML-6 | relative hop over the witness loci (`Relative{locus}` carrier, row order = stream order) | Deferred — needs a linear mask-shift primitive in `ndarray::simd` | — |
| D-CML-7 | variable length as reachability, lower bound 0/1, directed pull hops only, `visited` starts empty; `min > 1` and undirected refused (RF-DEPTH) | Queued | F-CML-BAG: `count(*)` after ONE hop refused; `A→B→A` `*1..2` returns A |
| D-CML-8 | the differential: DataFusion (dev-dependency only) on support + quack's DuckDB fixtures | Queued | F-CML-SUPPORT across D-CML-4..7 |
| D-CML-9 | enumerate every Cypher-executing call site; then the first consumer able to take the switch: `cognitive-shader-driver`'s bridge first gets the rows, a `LabelBinding` and a legacy route (it has neither route today), then flips after its own non-trivial census | Queued | its census count recorded either way |
| D-CML-10 | storno note on `lance-graph-as-the-modelgraph-v1.md` §16.2 (`NodeMapping` field route superseded by `LabelBinding`) | In PR #1306 | — |

## mask-risc-executor (PR3 — D-ids minted 2026-09-14, `.claude/plans/mask-risc-executor-v1.md`)

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| D-MRX-0 | ndarray T1: ten `*_to_mask_under` gated predicates on one `pack_under` engine, parity arm `0xAxx` | Shipped (ndarray #307, merged `854924a`) | closure-count can-it-fire: 20 of 40 with the skip, 40 without |
| D-MRX-1 | `exec.rs` — `Scratch`, `execute`, one facade call per op, generated ternlog dispatch | Shipped (#1226 `0b1ebaa`; PR3; F-X3 + every aliasing shape disable-verified. F-X1 is a COST property — no differential can separate the two routings, they are semantically identical — and `count_probe`'s sparse-gate pair is its instrument: gated 3526 ns vs `pred + and` 10594 ns at the same count of 1741. Printed, never asserted) | F-X1 gated-vs-`mask_and` op count; F-X3 odd-immediate tail law on `n_rows % 64 != 0` |
| D-MRX-2 | `reference.rs` — scalar oracle with zero facade tokens | Shipped (#1226 `0b1ebaa`; PR3; also owns the ONE `validate` both sides call). F-R2 as RUN: `And` wired to `mask_or` reddens the two-input differential (AGENT_LOG 2026-09-14 (3)) — not the `AND2`/`AND3` swap the plan first named | F-R1 source grep; F-R2 a wrong immediate is caught on seeded planes |
| D-MRX-3 | `fuse.rs` — ≤3-leaf Boolean tree → one `Ternlog{imm}` | Shipped (#1226 `0b1ebaa`; PR3; wider trees reduce larger-child-first) | F-B1 `mask_passes() == 1`; F-B4 immediate equals bit-serial evaluation |
| D-MRX-4 | `ternlog_dispatch.rs` — generated 256-arm match, regenerate-and-diff gated | Shipped (#1226 `0b1ebaa`; PR3; CI `--check` line wired) | all 256 immediates equal the bit-serial reference |
| D-MRX-5 | the differential suite at 8 row counts × every op × both CI arms | Shipped (#1226 `0b1ebaa`; PR3; `x86-64-v3` in CI, `-v4` locally on 2026-09-14 — NEON/WASM/scalar unexercised) | anti-vacuity `survivors * 3 < n_rows` for the 8 non-`Ne` predicates, UNGATED, at `n_rows >= 3` (the two `Ne` shapes are selective by complement, and `n_rows ∈ {0, 1}` are execution-only — the bound is `0 < 0` there); the gate itself is pinned selective (`gated < ungated`) at `n_rows >= 64` |
| D-MRX-6 | `examples/count_probe.rs` — reference / interpreted / fused, 0 B per execute | Shipped (#1226 `0b1ebaa`; PR3; four arms agree on the COUNT — 4855 at 64k rows; `interpreted` and `fused` gated at 0 B; timings printed from one run, not pinned) | counting allocator reads 0 after warm-up; three arms agree |
| D-MRX-7 | `Pred::Range { lo, hi }` — the contiguous-range write (`ndarray::simd::mask_set_range`) as an IR op; `ExecError::RangeOutOfBounds`; gate-aware | Shipped (#1246 `568965e9`). Closes the IR half of `ISS-MASK-RISC-HAD-NO-RANGE-OP`; quack's `prefix_u64` lowering still waits on lane-ordering evidence (planner side) | three differential tests at the 8 row counts: word-edge shapes incl. 63/64/65 ungated / under plane / under scratch (values AND scratch words); `== hi − lo` through the EXECUTOR (the oracle-counted first draft was vacuous — disable-run passed it); identical `RangeOutOfBounds` on both paths. Disable-run: off-by-one in the exec arm fails 2 of 3. Cost accounting corrected post-review: a GATED range charges `ranges` AND `two_input` (`mask_set_range` then `mask_and_assign`), asserted two-sided against a gated lane predicate, which stays free |

## bbb-nars-lowering (D-id minted 2026-09-07 with the operator ruling)

`.claude/knowledge/membrane-tiers.md` § "T1 has TWO sibling algebras"; board
`E-T1-HAS-TWO-SIBLING-ALGEBRAS-THE-AXIS-IS-SYNTAX-VS-EXECUTION-1`. The axis is
syntax vs execution, not selection vs scoring; T1 holds two sibling algebras and
NARS lowers through the `plan_eval` membrane that already exists.

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| D-BBB-NARS-1 | NARS truth arithmetic remains substrate-owned. G11/T3 may carry only typed NARS **syntax** and **opaque substrate handles**. NARS execution lowers through the existing bulk plan-evaluation membrane; no Java-side arithmetic and no materialized truth population crosses Panama. `TruthU8` is the canonical SUBSTRATE representation; cross-membrane results are handles (`TruthLaneId(u64)`). Any required G11 expansion SHALL expose syntax/vocabulary only, never an arithmetic implementation surface — one scalpel cut, never the cupboard | **Ruled 2026-09-07** (operator). Doctrine landed; no code. `lgj_score_*` explicitly REJECTED — extend the plan language, not the ABI surface. **⊕ Amended 2026-09-10** (operator, *LE is the universal DTO layer*): "typed NARS syntax" SHALL mean a versioned DTO schema with canonical little-endian layout, or a typed handle whose registry binds kind + schema — a bare `(f, c)` pair is a degree, not a typed truth. Second falsifier **F-BBB-NARS-2 (LE)** added; `E-LE-IS-THE-UNIVERSAL-DTO-LAYER-…-1`. ⊕ same day, third pass: the typed truth is the six-coordinate ASSERTION (proposition reference × Pearl projection × NARS valuation × `CausalTopology` × `ReasoningBand` × provenance) — bits 59-63 are DEFINING, not optional metadata; a decoder that drops or reinterprets them has changed the claim and fails F-BBB-NARS-2. **Meaning crosses; machinery does not** (operator, same day): the boundary fails from BOTH sides — exported arithmetic (F-BBB-NARS-1) and an opaque carrier that hides topology/band so thoroughly the consumer must sniff them back (F-BBB-NARS-2) are one wall breached from opposite directions | **F-BBB-NARS-1:** fail if Java can implement, inspect, iterate, or reconstruct NARS truth arithmetic without invoking the substrate, OR if a truth population crosses G11/Panama other than as an opaque handle. **F-BBB-NARS-2 (LE), smallest instance — the aliasing pair** (operator, 2026-09-10): `(S,P,O, f,c, IndirectUnknown, Relation)` and `(S,P,O, f,c, IndirectKnown, Causal)` must never encode, store, replay or decode to the same thing; `Causal` is not `Relation` with more confidence, and flattening either to `(S,P,O,f,c)` is epistemic aliasing |
| D-BBB-NARS-2 | The syntax/vocabulary contract the G11 fence would admit, **if one turns out to be needed at all**. ⊘ **Scope corrected pre-merge by the 5+3 council, 2026-09-10** — the original read *"split the POD/vocabulary half of `lance_graph_contract::nars` from its arithmetic half"*, which presumes an arithmetic half that **does not exist**: measured, `crates/lance-graph-contract/src/nars.rs` exports three POD enums (`InferenceType`, `QueryStrategy`, `SemiringChoice`) plus `InferenceType::default_strategy()` (enum→enum), `InferenceType::from_mantissa(i8)` (decode) and one `From` impl — no function computes a truth FROM truths, and the arithmetic (`arm_to_truth_u8`) lives in a different crate. So the first step is an AUDIT, not a split: re-measure, and if the module is still arithmetic-free, the fence may be widenable as-is | Queued — gates on a consumer actually needing it; **do not pre-build**. **⊘ Superseded 2026-09-10, operator — RESCOPED and the code REMOVED.** The scope is not a DTO to mint: *"we should always enforce CE64 as defining LE"*, *"not a wrapper — just wiring"*, *"CE can speak for itself."* `CausalEdge64`'s canonical little-endian image IS the defining truth representation; bits 59-60 (`CausalTopology`) and 61-63 (`ReasoningBand`) already exist and the aliasing pair is readable today via `topology()` / `reasoning_band()`. So this D-id is the WIRING worklist that the census names: **defining 0, permissive 0, decorative 1** — `dismech_counterfactual.rs:251-252` is the only production read and nothing branches on either value (`ISS-REASONING-BAND-GATES-NOTHING`); and three of the four crates carrying a NARS `(f, c)` pair (`lance-graph-contract`, `holograph`, `lance-graph-arm-discovery`) have no `causal-edge` dependency at all, so the dimensions are structurally absent, not merely unused. ⊘ This cell previously read *"In PR — #1223 … Built: `lance_graph_contract::assertion_wire` — `AssertionWire([u8; 16])` … `ASSERTION_WIRE_SCHEMA` … `AssertionTopology`/`AssertionBand` … fused by `planner::cache::assertion_wire_parity`"*; that module, its fuse, its plan and its duplication-map rows are DELETED as a fabrication (operator: *"we already have causaledge64"*). Losing text kept here, code gone. | the admitted module contains no arithmetic (a function that computes a truth from truths); `ALLOWED` grows in all three spellings in ONE commit |
| D-BBB-NARS-4 | **Truth-type LADDER — one canonical per tier, named lifts, no casts.** ⊘ **Reframed pre-merge 2026-09-10** (operator question: are these distinct truths, or one truth at several precisions?); the row first read *"four truth types coexist … Converge them onto the ruled canonical type"* — the count was wrong and the verb was wrong. Measured: **five** NARS `(frequency, confidence)` types, and every one carries the SAME two axes — `lance-graph-contract/src/exploration.rs:89` (f32×2), `lance-graph-planner/src/nars/truth.rs:10` (f32×2, the belief-arena type), `ndarray::hpc::nars::NarsTruth` (f32×2, aliased `Truth` at `lance-graph-planner/src/cache/triple_model.rs:42` — what `nars_engine.rs` executes against), `holograph/src/width_16k/schema.rs:104` (u16×2 packed), `lance-graph-arm-discovery/src/translator.rs:28` (`TruthU8`, u8×2, ruled canonical at T0). Same axes ⇒ these are ONE kind of truth over **three scalar widths** — u8 (register), u16 (storage), f32 (compute; three of the five types share it) — so **five representations, three widths, not five kinds**. ⊘ 2026-09-10, same day (CodeRabbit, Major): this sentence first said *"four precisions"* — a leftover from the four-type count — and the falsifier below first promised a *"lossless-upward lift per tier boundary"* while prescribing `f32 → u16`/`u8` packing, which is downward quantization and lossy; both corrected, losing text kept here. The genuinely distinct truths (grammatical validity, causal-trajectory provenance) are NOT on this ladder and enter it only by a named constructor — the precedent is tesseract-rs `sentence_nars_truth`. **Same axes does NOT prove same semantics:** ndarray clamps confidence to `[0, 0.9999]`; the u16 and u8 mappings have not been read side by side. So step 1 is an AUDIT of the five mappings, never a merge. ⊕ 2026-09-10, operator: *"i want the 2 dimensions in causaledge to be universal … otherwise its only a scent = prose"* — `CausalTopology` + `ReasoningBand` are dimensions of truth, not `CausalEdge64`-local, so the audit records for EACH of the five types where its topology and band live (carried, or bound by its declared schema); a type that carries `(f, c)` alone and cannot tell `(f,c, IndirectUnknown, Relation)` from `(f,c, IndirectKnown, Causal)` is scent, and converging onto it would converge onto prose | Queued — discovered by the 5+3 council on #1222, reframed on operator question; **do not pre-build**, it gates on a consumer needing a cross-tier bridge | one NAMED conversion per direction per boundary, each carrying its own honesty grade: **widening** `u8 → f32` / `u16 → f32` is round-trip-exact (the integer is recovered) but the f32 is a rounded rational (`x/255` is not representable), so it is never called lossless; **packing** `f32 → u16` / `f32 → u8` is a named quantizer and lossy by construction; **dequantizing** `u16 → f32` is the named inverse of the pack, not an identity. *Lossless* is claimed for no mapping until the audit proves that specific one. Zero bare `as` casts between any two of the five, **or** the doctrine states why a given tier legitimately holds two. A bare cast, or an unaudited *lossless*, is an automatic fail |
| D-BBB-NARS-3 | `Truth(…)` as a named `plan_eval` operation (Revision / Deduction / Abduction / …), returning `TruthLaneId`, never an array | Queued — gates on D-BBB-NARS-2. ⊕ 2026-09-10: `TruthLaneId` is clean under the LE ruling only because its substrate registry binds the lane's truth KIND and schema — that binding is now part of this gate, not an assumption — AND only while the defining labels (topology, band) stay perceptible through the typed syntax beside the handle: a handle that hides them forces the consumer to rediscover them, which is as defective as exporting the arithmetic (operator, 2026-09-10) | one crossing per behavioral expression regardless of operand count (the bulk-or-lifecycle law, lgj `docs/abi.md` §6); a `[TruthU8]` return is an automatic fail |

## spog-alpha-channel-v1 (D-ids minted 2026-09-07 with the spec)

`.claude/plans/spog-alpha-channel-v1.md`. The SPOG alpha channel in MedCare-rs: domain = a mask over the combined `all-lanes.soa` image (never a per-domain file), cycle = one sealed `FixedSizeBinary(512)` append per Lance version (no row ids, no delete), rung byte = the attention rung only (`domain_rung` retired as a writer), the rung × tenant cross via `mask_ternlog` one crate out of the zero-dep contract. Operator mandate 2026-09-07 ("probe autoattended … until you get MedCare-rs SPOG alpha channel to work"). Order: 0 → 1 → 2 → 4 → 3 → 5 → 6 → 7/8.

| D-id | deliverable | status | falsifier |
|---|---|---|---|
| D-SPG-0 | The spec; the lgj `AND3` correction (E-NXG-8 regraded, `.claude/knowledge/membrane-tiers.md` §"The polyfill is the worked instance" ⊘); IDEAS PROBE-CROSSWALK-MASK-1 → In progress | **Shipped 2026-09-07** (this commit) | citation-decay + append-only gates green |
| D-SPG-1 | `AlphaMask::words(&self) -> &[u64]` + `from_words(Box<[u64]>, u32)` with the release-mode length law | ~~Queued — next~~ **Shipped 2026-09-07** (Sonnet worker from spec, orchestrator-gated: fmt 0, clippy `-D warnings` 0, contract 1326/1326; mutation-fired — tail-clear disabled → `from_words_clears_phantom_tail_bits` fails on `count == 200`) | can-fire: wrong word count refused; can-stay-silent: round-trip on `len % 64 != 0`; the 10 existing alpha tests untouched |
| D-SPG-2 | Tenant masks over the combined image (`eq_u32_strided_to_mask` per declared G over `soa_map()`), domain = `OR`, horseshoe = TUI fence; `SpogTenants::over` declared from non-empty Gs | ~~Queued~~ **Shipped 2026-09-07** (MedCare-rs `d64854b` — was `c6a9095` before the rebase onto #620 —, `medcare-cohorts::spog_masks`, feature `spog`; orchestrator-built, gated: fmt/clippy `--no-deps -D warnings` clean, 6 tests, 2 disable runs fire). **Measured on the real image:** 762,041 rows → 16 tenants that PARTITION it (sum AND union both 762,041); every tenant count == its `node_rows_for_classid` windows; masks are 95,256 B (L2-resident); gate (h) amortization ratio **0.0019** (10 rungs reading cached masks vs rebuilding). `SpogTenants::over` from the Gs was demonstrated the same day by the sibling session's MedCare-rs #620 (`examples/spog_alpha_cardiac.rs`: 16 tenants, 512 claims routed, 0 misrouted, one sealed `merge()` batch; `spog_alpha_crosswalk.rs`: 0.00 % cross-tenant `is_a` edges, so the cross-tenant hop needs a CURIE→address resolver first) — as EXAMPLES, no `src/` change; D-SPG-5's remaining scope is the F9 migration of the `src/` drivers **⊘ 2026-09-07 (rebase onto `main` after #1220):** the cited MedCare-rs sha is on NO pushed ref. Checked against every `origin/*` ref of AdaWorldAPI/MedCare-rs at main `9f9b7be` (i.e. after #620 AND #621 merged): `git cat-file -t` reports MISSING for `d64854b`, `c6a9095`, and `spog_masks` appears in no ref. The measurements below stand as reported by the session that ran them; the STATUS is regraded **Shipped-unpushed** — it is not verifiable from any public history until that branch is pushed. **⊘ 2026-09-07, later the same day: PUSHED.** Rebased onto MedCare-rs `main` `9f9b7be` (after #621); the per-crate lance pin fix was dropped in favour of #621's workspace entry. D-SPG-2 is now MedCare-rs `29d4792` on `origin/claude/medcare-rs-continue-ufsazd` (`spog_masks` present in that ref); gates re-run after the rebase: 11/11, clippy `--no-deps -D warnings` 0, fmt 0. Status: **Shipped** (pushed, PR open, merge pending #1221 on lance-graph `main`). **⊘ 2026-09-07, operator — `horseshoe_mask` is a CATEGORY ERROR and `domain_mask` is not the domain.** `domain_mask(D)` skips the multi-facet lane (all-single-facet filter), so it returns the domain MINUS its multi-facet part (substance: 131,582 returned, 122,903 unreported); no caller unions the two; and a test comment codified the split as an invariant. Fix: a `LazyLock` partition of that lane by its value-side witness into per-domain masks, `domain(D) = static(D) ∪ dynamic(D)`, `horseshoe_mask` dissolved. The MEASUREMENTS stand (the partition, the counts); the domain VIEW as shipped is a half-answer. Pending in the consumer. **⊘ 2026-09-07, operator go — DONE.** `domain(D) = static(D) ∪ dynamic(D)` shipped; `horseshoe_mask` retired; the value half is one `LazyLock` pass resolving all eight domains, cached over the immutable bake, selected by pointer identity. Address half → union: lab 103,291 → 206,582 · substance 131,582 → 254,485 · anatomy 119,684 → 119,732 · procedure 38,956 → 40,340; 38,953 lane rows REFUSED and now counted. Calibration is a test (static lab == dynamic lab == 103,291 on disjoint sets, a cardinality target — not a bijection proof); every other domain asserted value ≤ address. Gates: clippy `--no-deps -D warnings` 0, 625 crate tests pass, 3 disable runs fire. | `count == Σ_{c : graph_of(c)==G} node_rows_for_classid(c).len()` per G (G is `graph_of`, not a classid — wording corrected 2026-09-07); `Σ count == n_rows` (no row in two tenants) |
| D-SPG-3 | Rung × tenant cross via `mask_ternlog` on `words()`; `unlooked[D]` read (temporal 09 Stage 2) | ~~Queued~~ **Shipped 2026-09-07** (MedCare-rs `6bf7764`, `spog_masks::{rung_tenant_cell, unlooked}`; Sonnet worker from spec, orchestrator-gated: fmt/clippy clean, 11/11 incl. the Codex #1221 sibling-classid falsifier; mutation-fired: AND2→AND_ANDNOT2 in the cell fails the count test). Measured on the real image: 500 MONDO + 300 CUI claims at rung 3 → cell counts equal the materialized scanpath filter in all 16 tenants; `unlooked(disease) = disease − 500`, disjoint from `any_rung`, tiles the domain with the cell **⊘ 2026-09-07 (rebase onto `main` after #1220):** the cited MedCare-rs sha is on NO pushed ref. Checked against every `origin/*` ref of AdaWorldAPI/MedCare-rs at main `9f9b7be` (i.e. after #620 AND #621 merged): `git cat-file -t` reports MISSING for `6bf7764`, and `spog_masks` appears in no ref. The measurements below stand as reported by the session that ran them; the STATUS is regraded **Shipped-unpushed** — it is not verifiable from any public history until that branch is pushed. **⊘ 2026-09-07, later the same day: PUSHED** as MedCare-rs `e5febf9` on `origin/claude/medcare-rs-continue-ufsazd` (rebased onto `9f9b7be`; 11/11 after the rebase). Status: **Shipped** (pushed, PR open, merge pending #1221). | cell count == materialized scanpath filter; `AND_ANDNOT2 ≠ AND3` wherever `any_rung` non-empty |
| D-SPG-4 | PROBE-CROSSWALK-MASK-1, gates (a)–(h), real image; W0 pins FK columns before timing | Queued (MedCare-rs probe; record here) | plan §6 **+ calibration target (2026-09-07):** static lab == dynamic lab == 103,291 on disjoint rows — a CARDINALITY target (necessary, not sufficient; equal counts prove no bijection): the crosswalk sweep from the lab tenant must reproduce it exactly AND its survivor set must equal gate (a)'s scalar reference; the correct K-immediate is the one that passes both. See `E-A-DYNAMIC-DOMAIN-MASK-IS-A-SECOND-WITNESS-AND-ITS-ALIGNMENT-IS-CALIBRATION-1`. |
| D-SPG-5 | **Migrate the hand-rolled MedCare alpha onto the #1198 contract alpha** (operator 2026-09-07, spec F9): `attention::WatchedRows`' `RefCell<AlphaOverlay>` + `domain_rung` writer, `backreference::combined_base`, and the bare-overlay `nodesoa::alpha` writer all become consumers of `AlphaTunnel` lanes + `SpogTenants` G routing + `merge()`; frontier dispatch routes through tenants over `all-lanes.soa`; `reflection` = tenant `attended_mask` OR; `domain_rung` retired as rung writer | ~~Queued~~ **Partial 2026-09-07** — MedCare-rs #621 merged (`9f9b7be`). **Leg (i) SHIPPED:** `attention::WatchedRows` holds a `SpogTenants` built by `over_census`, `land()` claims at the CALLER's processing rung, `reflection(tenants, domain)` concatenates the shadows whose block resolves to that domain through the one `Domain::of_classid` mapping, and `domain_rung`/`rung_for` are gone — `origin/main` carries those names only inside a historical doc comment. The equivalence gate was met as stated: 48/48, with BOTH reflection tests and every order-sensitive `obo::` test unchanged. **Legs (ii)–(iv) NOT done**, measured on `origin/main` rather than assumed: `backreference::combined_base` still builds its own base (16 bare `AlphaOverlay` references); `medcare-nodesoa::alpha::{overlay_to_batch, write_alpha_overlay}` still take a bare overlay (15 references — and still ZERO callers outside their own module, so that leg migrates a writer nothing calls yet); `frontier_dispatch` still calls `dispatch_thought(base, …)` with no tenants. Two bare-overlay sites this row never named also remain: `medcare-cohorts::graph_feed` and `medcare-soa::patient` (1 reference each). **⊘ later the same day (this session): legs (ii)–(iv) SHIPPED** — MedCare-rs `e722dd1` (PR #622, draft, blocked on this PR): (ii) `claim_domain_and_patient` borrows the caller's `AlphaAllocation` and returns `SpogTenants::over_census` over the combined base, the patient = tenant `graph_of(patient_address)` (falsifier: `NoTenant` when its G is undeclared; `PatientSession` unchanged — it only hands out the allocation); (iii) `nodesoa::alpha::{tenants_to_batch, write_alpha_tenants}` over the new contract `SpogTenants::merged_rows` (this PR) **⊘ later the same day: `write_alpha_tenants` WITHDRAWN (pending gate) — a consumer-side Lance writer violates the sole-writer topology (`LanceCycleWriter`, #911 → #912). The persistence path is a descriptor `cast`, never materialized rows to a writer; `tenants_to_batch` stays as an arrow encode only. See D-SPG-6 row + `E-A-CONSUMER-THAT-OPENS-A-DATASET-HAS-ALREADY-LOST-1`** — the bare-overlay pair stays as the single-overlay form; (iv) `FrontierDispatch::tenants()`, the per-G reading of the agnostic dispatcher's scanpath (the dispatcher itself stays agnostic — `dispatch_thought` is upstream). Gates: first-thought 49/49, nodesoa 15+8, clippy 0. **Still open from the count above:** the two sites `graph_feed` / `medcare-soa::patient` (1 reference each) — **read, same hour: both are DOC COMMENTS, not code** (`graph_feed.rs:4313` describes what the debugger reads; `medcare-soa/src/patient.rs:179` is a doc link, and a stale one — it names `medcare_nodesoa::alpha::AlphaOverlay`, a path that moved upstream in #1112). Zero code references ⇒ the F9 residue is **0**; D-SPG-5 reads **Shipped**. What stays open is F5's scalar-vs-SIMD cell question (operator) and the stale doc link (trivial, MedCare-side). | tenant reflection == `domain_rung` reflection as sets ×8 domains; stamps carry ladder rungs 1..=9 |
| D-SPG-6 | ~~Sealed batch per cycle: `merge()` → `node_rows_to_batch` → one append; `cycle = version + 1`~~ **⊘ RE-SCOPED 2026-09-07 (operator: "879 909..912 1049 1198" — the batch writer is SoA-owned).** The write was never MedCare's. `LanceCycleWriter` (`graph::cycle_sink`, #911 → #912 Phase A) is the **SOLE application writer** (non-`Clone`, `commit_cycle(&mut self, …)`, one owned long-lived `Dataset` handle); SoA owners are fire-and-forget PRODUCERS that `cast` and are never Lance writers; `sealed_version = base_version + 1` is a **verified identity inside that sink**, not caller arithmetic; and **no semantic change → no write → no version** (#911's empty-cycle versioning was REMOVED). Correct scope: MedCare's alpha cycle CASTS a descriptor `(mailbox, dirty row-range, cycle)` — never owned rows — and reads back via `temporal::QueryReference::at` + deinterlace. | **Blocked (lance-graph), not queued (MedCare-rs)** — the gap is upstream and already on the ledger: `LanceShardSink` does not exist (#879 honesty ledger: "durability FAKE"), and the read side is unwired (#1198: `deinterlace` has no production caller, `cast()` has zero production call sites). A withdrawn consumer-side implementation is banked in the session scratchpad as the worked example of the violation. | ~~two cycles = two versions; a read at v never sees v+1; `enable_stable_row_ids` grep-fenced~~ — re-registered when the cast path is wired: an empty cycle performs ZERO Lance operations (`CommitOutcome::NoChange`), a re-submitted identical batch reconciles (`Reconciled`), and a same-cycle different-hash batch fails closed (`HashConflict`) |
| D-SPG-7 | ogar-r2il consumer (`RANK` + `TERNLOG 0x86`) via `lance-graph-ogar` | Queued — gates on D-SPG-4 | lifted program survivor mask == hand chain bit-for-bit |
| D-SPG-8 | DataFusion containment (`with_row_id`/`with_row_addr` OFF + red-if-flipped test) | ~~Queued~~ **Shipped 2026-09-07** — MedCare-rs #621 merged (`9f9b7be`). Production registers `LanceTableProvider::new(ds, /* with_row_id */ false, /* with_row_addr */ false)` (`medcare-server/src/state.rs:945`), and the red-if-flipped test OBSERVES that call site instead of building its own provider: `row_identity_columns_are_absent_from_the_registered_provider` (`:1264`) reads the schema of the table `AppState::build_session_context` actually registered, and asserts a hand-built identity-on provider over the SAME dataset carries exactly two more columns — two-sided, so the silent half is a measurement and not a statement about an empty schema. Its own doc records that an earlier draft hardcoded the flags in the test and stayed GREEN when production was flipped; the disable run is what caught it. The pre-existing grep fence `row_identity_containment::no_lance_row_identity_consumer_exists` (`:1609`) stays sharp because the test deliberately never spells either column name in code. **Gate met:** the scan schema carries neither identity column, and a flip is detectable. | scan schema carries neither `_rowid` nor `_rowaddr` |


## lance-convergence-staged-migration-v1 (D-ids minted 2026-09-05 with the plan)

`.claude/plans/lance-convergence-staged-migration-v1.md`. The staged lance
9→10→11 migration + five convergence seams, measured against the tree and
crates.io / lance-format release bodies on 2026-09-05. The arrow/datafusion
ceiling does NOT move with lance (9, 10, 11 all require ^58 / ^54), so a bump
is a pure lance-major decision; API exposure is zero, SEMANTIC exposure (row
identity) is real and probe-gated.

| D-id | deliverable | status |
|---|---|---|
| D-LNC-0 | Pin rule: `arrow`/`datafusion` to the major (exact-pin ONLY where upstream demands `=`); `CLAUDE.md:36/:1200` `Cargo.lock` citations corrected. Verified by `cargo generate-lockfile` → identical versions; probe lock deleted | **SHIPPED** #1182 merged `a738e4ae` (⊘ regraded 2026-09-05 from "In PR") |
| D-LNC-1 | lance 9→10 / lancedb 0.33→0.37.1. Gates: exposure table re-verified against the 10.0.0 release body on bump day; workspace tests + `LanceCycleWriter` + `VersionedGraph` suites green; lance9-probe §7 false-fallout pair checked FIRST | **Shipped** #1187 `a9d3da0a` (⊘ regraded 2026-09-05: Queued → In PR → Shipped). CI 8/8 + local workspace exit 0, zero source changes; gate (d) fired on a THIRD false-fallout shape, a stale `ndarray` path-dep sibling — plan §7.5 |
| D-LNC-2 | **Row-identity probe** on lance 11, pre-registered (plan §5): every `checkout_version(v)` byte-identical on `(node_id, seal)`; physical row addresses unchanged; a delete between versions reported identically by lance's delta and `VersionedGraph::diff`; tagged-version retention survives cleanup | **Shipped** #1189 `afce6815` (⊘ regraded twice 2026-09-05: Queued → In PR → Shipped). Green under BOTH majors; the `forbidden`/`expected` policy arms are two-sided across the bump (10: reuse expected, 11: reuse forbidden), and the cross-major fixture verified byte-identical. Delete-delta clause RE-SCOPED, plan §7.6–7.9 |
| D-LNC-3 | lance 10→11 / lancedb 0.37.1→0.38.0. Gate: D-LNC-2 GREEN **and** adoption floor (0.38.x ≥30 days with a patch, or ≥5 000 downloads). Wires typed `CommitConflictError` into `CommitError`; the base-version fence stays OURS (disable-run in plan §4D) | **Shipped** #1190 `8761eea1` (⊘ regraded 2026-09-05). All four gates green, measured AFTER the merge: workspace `cargo test` exit 0 / 2317 passed / 0 failed; probe `forbidden` PASS (fragments `{0}→{1}→{2}`, 0 aliased); disable `expected` RED at `:372`; cross-major fixture byte-identical. Finding: the fix is NOT retroactive — lance-10-written versions keep their reused ids and aliased addresses when read under 11 |
| D-LNC-4 | Mask convergence probe: lgj `MaskWords` (envelope rows 0..N) ≡ lance row-address prefilter bitmap. MUST show the identity holds on an append-only single-fragment fixture AND breaks on the first delete — one half is vacuous | Queued (independent of the bump) |
| D-LNC-5 | Replace `VersionedGraph::diff`'s two-version full materialization (`read_all_batches` = `scan().try_into_stream()`, `versioned.rs:645`) with lance 11's native "row ids deleted between two versions". zero-copy-warden LENS-CLEAN; byte-identical output | Queued (blocked on D-LNC-3 — the API is lance 11) |
| D-LNC-6 | Session reuse: end `Dataset::open`-per-call (17 sites in `lance-graph`); instrumented open-count strictly decreases, results identical | Queued (independent; lance 10 ships shared session) |
| D-LNC-5a | **Delta version-columns probe** (pre-registered, `crates/lance-graph/tests/delta_version_columns_probe.rs`): are `_row_created_at_version` / `_row_last_updated_at_version` populated WITHOUT stable row ids? Stable-row-id arm is the CONTROL so a null is attributable to lance, not the apparatus | ~~**In PR** #1198~~ **Shipped** (#1198 merged `3797237b`; cell regraded 2026-09-07 plan inventory — it lagged the merge). **RED, both arms.** insert: control 2, physical **0**; update: control HELD (version advanced AND value changed), stable **1**, physical **0**. ⊘ the update arm's first run was INCONCLUSIVE — its control did not hold because `MergeInsertBuilder::when_matched` defaults to `DoNothing`, so no update ever committed (caught by a CodeRabbit finding on #1198). **Consequence: D-LNC-5's insert/update half is gated behind the stable-row-id decision, same as the delete arm** |
| D-LNC-5b | **Stable row id probe** (`crates/lance-graph/tests/stable_row_id_probe.rs`, switch ON): do ids survive compaction, both update paths, delete, concurrent writers and a BTree index, and is the tombstone read exact? Plus what direct commits do to cohort and fold | **In PR** — MEASURED green on lance 11 in-repo and lance 12 in scratch: no id moved anywhere; tombstones exactly the real deletes; index == scan (plan-controlled). Disable run: switch OFF fails both tests. Concurrent: 28 commits → 28 versions, contended row decided by commit race. Entry `entries/2026-09-23-stable-row-ids-hold-tombstones-exact-seal-still-owns-cohort.md`. Tombstones exact with the switch ON; cohort + fold stay with the seal; newest-first append-only read OPEN |
| D-LNC-5c | **Proposal C probe** (`crates/lance-graph/tests/cycle_id_compaction_probe.rs`, EXO-148): do the cycle id and a cycle→version receipt survive a partial compaction (stable row ids off)? | **Shipped** #2255 (row added 2026-12-02; it was missing). G1–G3 PASS on lance 14.0.2: fragments 24→9, every cycle maps to its version, time travel and scan order unchanged; one compaction committed 2 cycle-less versions; Lance I/O timing = STOP. Entry `entries/2026-12-02-cycle-id-receipt-survives-partial-compaction.md`. ⊘ 2026-12-02: "scan order unchanged" held only because its checks sorted by version and cast_seq; D-LNC-5d G5 measured that stored order does change under a prefix compaction. |
| D-LNC-5d | **EXO-511 probes P1–P6** (spec `.claude/plans/exo511-compaction-middle-ground-v1.md` §5, gates G1–G10): versions per compaction (P4, first); `pub = base+1` vs append oracle, including the Topology case; in-writer maintenance keeps the fence; order and manifest positions (prefix vs non-contiguous, rerun on every lance bump); metadata ceiling fire/silence/inertness; cycle counter after restart | **Shipped** #2261 (investigation complete, lance 14.0.2). G1 PASS (2 versions, ReserveFragments + Rewrite, all 6 arms); G2 PARTIAL (`base+1` holds; `receipt_holds` lacks the genesis `Overwrite` case); G3, G4, G6–G10 PASS; **G5 FAIL against the spec** (fragment-id sort puts a compacted age prefix after the young fragments). 21/21 disable runs red. Entry `entries/2026-12-02-d-lnc-5d-exo511-probes.md` |
| D-LNC-5e | **EXO-511 implementation** (spec R2–R8): `FrameMeta::publication_version` + `receipt_holds`; `WriterStop::Topology` in `CycleWriter` (no `CommitError` change); optional `WalMaintain` trait + `cycle_writer_with_maintenance`; `compaction_due`; V_cut binary search; contiguous-prefix and no-index preconditions; op classification | Queued (blocked on the R7 / global stored-order decision (EXO-512) after D-LNC-5d G5; stall unit resolved 2026-12-02: the CLAUDE.md cold-cost exception extended to maintenance, reported in µs, not gated) |
| D-MW-P2 | **MemWAL crash-atomicity probe** (`crates/lance-graph/tests/memwal_atomicity_probe.rs`): the one measurement `.claude/temporal/08-memwal-vs-batchwriter.md` named as overturning its FOLD verdict — SIGKILL mid-flush on a 5 000-row put | ~~**In PR** #1198~~ **Shipped** (#1198 merged `3797237b`; cell regraded 2026-09-07 plan inventory). **GREEN.** A1 clean-drop control 5000; A2 SIGKILL sweep 5–500 ms → `0,0,0,5000,5000,5000,5000`. Boundary bracketed on both sides, no partial batch. FOLD stands. Scope recorded as NOT settled: one put, local store, no concurrent writers, no fencing path, and NOT the landing-rows-plus-frame-row composite (that is `LanceCycleWriter`'s, which has zero callers) |
| D-GTM-0n / P3 | **Ternlog chaining amortization** (`ndarray/examples/ternlog_amortization_probe.rs`, re-run `--release` 2026-09-06): does chaining pay on THIS mask shape? Pre-registered pass criterion = per-constraint cost flat in K, with a **K=1 control** (nothing to chain ⇒ no win) | **GREEN, bounded.** `T3/T1` bottoms at **0.50** by K=8; T3 total flat in K (57.6 ns @ K=4 → 54.1 ns @ K=32, 16× more constraints). K=1 control reads **1.03** as it must. Two bounds ride with the number and may not be dropped when it is cited: the win is **L2-residency-contingent** (bandwidth `138→15 GB/s` past L2, ratio back to 1.03 at a 512 KiB mask), and mask loses to sparse below **0.1%** active. **Does NOT retire the standing caveat** — 2× on one of three passes still cannot account for 5×. Gates Stage-3 SPEED claims only; the shape/correctness case never depended on it |
| D-ALPHA-1b | **`AlphaMask::zip` release-mode length guard** (`lance-graph-contract/src/alpha.rs`): the only guard was `debug_assert_eq!`, compiled out in release, so mismatched-length operands produced a mask claiming `self.len` addresses over the SHORTER operand's word count — `count`/`is_empty` under-report silently, `contains`/`materialize_ordinals` panic at a distance | **Fixed** — promoted to `assert_eq!`. Defect reproduced in release BEFORE the fix (the `should_panic` falsifier reported "test did not panic as expected"); two-sided falsifiers both disable-verified. No API change, no external callers. Stage 1b of `.claude/temporal/09-plan.md`, now DONE |
| D-NGN-AUDIT | **`NodeGuid::new` repurpose audit** (5+3 council, `.claude/plans/nodeguid-new-repurpose-audit-v1.md`): can the V1 mint be repurposed as the V3 cascade constructor? READ-ONLY — operator: *"it's already in production, if you touch it it would change something you half understand."* | **HELD at Phase 2**; SPEC v1 SHIPPED in #1217 (`b518dbf1`). Phase 1 RETURNED (all 5 savants); consolidation is held on a VIOLATES against frozen decision F5 (*"Nobody walks anything"*) — `GET /views/graph/wave.abi` reaches `inherited_part_of` — which is the operator's to rule, not the orchestrator's to resolve. **Do NOT re-cast Phase 1, and do not cast the 3 reviewers until that ruling lands.** Draft v2 also owes F9 (the #1202 dating rule). The spec was orphaned by a branch reset before #1201 merged and recovered on 2026-09-07; #1201 itself merged hygiene-only. Spec carries a §0 retracted-readings table (4 false orchestrator readings, banked so they are not re-derived) |
| D-LNC-7 | **One-WAL ruling**: `LanceCycleWriter`'s watermark WAL vs lance MemWAL — `applied_through` ≡ index catch-up position; two under one commit = two truths. Plan recommends keep-ours until D-LNC-3, then re-decide | Decided 2026-10-15 after D-WAL-1..5: `LanceCycleWriter` stays the default (session metadata cache capped, D-WAL-5); MemWAL stays an option. 60-minute soak deferred |
| D-TEMPORAL-1 | **Canonical witness identity probe** (`crates/lance-graph/tests/canonical_witness_identity_probe.rs`): does canonical address identity survive the A-store round trip on lance 11? `NodeGuid → NodeRow → NodeRowPacket::as_le_bytes → cycle commit → drop writer → reopen → scan_image`. Minted through `mint_for(classid_read_mode(c).tail_variant, …)`, never a hardcoded constructor | **GREEN, both rails.** V3 (`CLASSID_OSINT_V3`): payload bytes byte-exact across two cycles and a reopen; `payload[0..16] == G.as_bytes()`; value slab survived (so equality is not a zero-match); each cycle minted exactly `base+1`; head recovered at V2 after restart. V1 legacy control (`CLASSID_OSINT`) round-trips too. **Scope:** proves byte and address fidelity of the store; does NOT prove production reachability — `LanceCycleWriter` still has zero non-test callers (see D-MW-P2) |
| D-TEMPORAL-1a | **Pinned false-green: the V1 accessor on a V3 key.** 256 V3 addresses varying only in `leaf` → 256 distinct 16-byte keys, 256 distinct `to_hex_v2()`, but **1** distinct `identity()`. Byte fidelity does not imply address fidelity | **Pinned as a positive assertion.** Also pins the second half, which is not a defect: `local_key_v2` yields **1** across the same set BY CONSTRUCTION — `leaf` is the 4th HHTL routing tier (bytes 10..12), part of the addressing prefix, deliberately outside the basin-local key (bytes 12..16). So "use the V3 accessor" is two choices, not one, and the wrong V3 one fails like the V1 one. Do not update the numbers if the assertion breaks — re-audit the call sites |
| D-V3-MINT-1 | **V3 mint reachability** (`crates/lance-graph-contract/tests/v3_mint_reachability_probe.rs`): `mint_for`'s V2/V3 arm is gated on `guid-v2-tail`, which is NOT in `default`; the registry's V3 entries are gated on `guid-v3-tail`, which is. Two different features, so premise and conclusion can come apart — is a V3-registered classid silently minted into the deprecated V1 layout? | **GREEN — no defect.** `guid-v3-tail = ["guid-v2-tail"]` (`Cargo.toml:69`), so the implication holds. Measured, not inferred: `tail_variant=V3 guid-v3-tail=true guid-v2-tail=true leaf_is_live=true`, key bytes show the V2/V3 carving with `leaf` live at byte 10. Discriminator is `leaf` (the V3 arm feeds it to `new_v2`; the V1 fallback discards it), so the probe stays valid if the feature graph is ever flattened |
| D-TEMPORAL-2 | **Old-path tripartite change set** (`crates/lance-graph/tests/test_e_old_diff_tripartite.rs`): can store B's snapshot comparison produce `inserted / updated / removed` without any lance delta API? `V1={A,B,D}`, `V2={A,B',C}` | **GREEN.** `inserted={C}` and `updated={B}` from `GraphDiff`; `removed={D}` DERIVED from the same two seal maps `diff()` already materialises (`versioned.rs:550-554`) before discarding the difference — so the missing `removed_nodes` field is an **API omission, not information loss**. Seal gate two-sided AND isolated: the `Staunen` arm runs on a THIRD version `V3={A,B'}` whose only change is dropping `C` — on `V1→V2` that assertion was CONFOUNDED, because `graph_seal_check` returns on its FIRST divergence while walking `to_seals`, so `B`'s update or `C`'s insert trips it before the removal branch (`versioned.rs:632-637`) runs at all, and it would have passed with removal detection deleted (caught by a CodeRabbit finding on #1209). Self-compare ⇒ `Wisdom`. Sharper blind spot now pinned: for a PURE removal `GraphDiff` is entirely empty and its own `seal_status` reads `Wisdom`, contradicting `graph_seal_check`'s `Staunen` on the same version pair. Anti-vacuity: unchanged `A` appears in neither set. Blind spot pinned — if a `removed_nodes` field lands, the assertion must be re-pinned deliberately. **Consequence: historical snapshot comparison is the correctness ORACLE; native lance delta is an optional accelerator, never the architecture** |

## bindspace-mailbox-soa-wiring-v1 (D-ids minted 2026-09-05 with the plan)

`.claude/plans/bindspace-mailbox-soa-wiring-v1.md`. The BindSpace→MailboxSoA
cutover, re-derived from the tree rather than from the four prior plans. The
shim is built and unwired: `BackingStoreWrite` (`backing.rs:164-314`) carries 9
write methods with both arms real and **zero callers outside its own test
module**, and everything mailbox-side sits behind `mailbox-thoughtspace`, which
no workflow builds — so 4 bit-identity equivalence tests and every Mailbox write
arm have zero CI coverage.

Ids are minted in the plan body AND here, deliberately: a board-only mint is
invisible to `supersession_index.py`'s coverage column, which is the root cause
`ISS-PLAN-TRACKING-IS-UNENFORCED` (#1156) names and the D-PRLR section below
records against itself.

| D-id | deliverable | status |
|---|---|---|
| D-OIF-0 | Re-run `cargo run -p jc --example sigma_probe` on the current tree; record R², verdict, and reconcile the `R²=0.9949` (`bindspace.rs:39`) vs `ρ=0.9973` (`arm-discovery/lib.rs:13`) citations to their sources. Orchestrator-run, no worker. Falsifier: the recorded number is the probe's own printed R², not either citation | Queued (plan `open-ideas-fetch-v1` §4.3) |
| D-OIF-1 | `policy_hash_v1` — **RULING A, SUPERSEDED (2026-09-05 W0 census, plan §2)**: the DataFusion masking path has no deployed consumer (`ColumnMaskRewriter`'s only constructor is MedCare `patient.rs:150` under default-off `lance-phase2-rbac`, no Dockerfile enables it, decoder stub returns `None`) and redacts above the scan (`policy.rs:210`); operator ruled DataFusion out of planning. Becomes a retirement plan: first removal PR = `RedactionMode::Hash` + `NotYetWiredHashUdf` only; the rest of `policy.rs`/`rls.rs` is grace-period, frozen | Superseded — retirement, no worker |
| D-OIF-1-DEC | ~~hash family + key~~ — **WITHDRAWN 2026-09-05** (ruling A): no hash is chosen because no hash is built; the obligation's canonical owner is `ClassRbac × ClassView × WideFieldMask`, itself unenforced in the nine scanned repos (zero callers of `authorize`/`authorize_scoped`/`commit_via`/`OgarRbac` there; `effective_mask` not an identifier — a scoped statement, per the cross-repo reachability law in plan §2) — recorded as the missing implementation on the canonical path, not resurrected on DataFusion | Withdrawn |
| D-OIF-2 | `SigmaCodebook([Spd2; 256])` TYPE in the zero-dep contract (`from_le_bytes`/`to_le_bytes`, `entry`, `nearest` via the affine-invariant metric, all-SPD boundary check on load per `sigma_propagation.rs:108`); k-means BUILDER/EMITTER in `jc` (float to build); loaded INSTANCE homed in `cognitive-shader-driver` beside the column it serves. Tag + content invariants, **no digest pin**. Gates G1–G4 (§4.4) | Queued (blocked on D-OIF-2-DEC) |
| D-OIF-2-DEC | **Operator decision:** σ provenance — *fitted* (k-means over observed Σ, `sigma_codebook_probe.rs`) vs *declared* (typed-value tuple lookup, `sigma_propagation.rs:74-77`). Recommendation: fitted entries, declared as write-time fallback only. See plan §4.2 | Decision — operator |
| D-OIF-3 | First writer of a non-zero σ at the ingest path that today calls `BackingStoreWrite::set_sigma` with a constant (`backing.rs:310`). Falsifier: ≥2 distinct Σ shapes in → ≥2 distinct non-zero σ (can-fire); identical shapes in → one value (stay-silent) | Queued (blocked on D-OIF-2) |
| D-OIF-4 | `ewa_sandwich_x8` + slice driver in `crates/jc` over `ndarray::simd::F64x8` `Mul`/`Add` (**never `mul_add`**), same 12-mul/6-add order per lane as `ewa_sandwich.rs:185-199`. Gates: bit identity (`to_bits`) vs the scalar contract kernel on 1000 pairs incl. the tail path; bench pinned AFTER measurement (§3.5). Ships only paired with D-OIF-5 (zero production callers today — `E-A-RULED-HOME-…-VACANCY-1`) | Queued (plan §3) |
| D-OIF-5 | Hop re-quantization probe (jc pillar): for n ∈ {1,2,4,8,16}, ≥1000 seeded paths, `log_norm_growth` exact vs re-quantized-to-k=256-per-hop, against `pillar_5plus_bound(n)` with the existing 1.75× slack (`sigma_propagation.rs:268-285`). reduction mirrors the certified `ewa_sandwich::prove` (`ewa_sandwich.rs:325-343`): per depth/arm, CV of `‖log Σ_n‖²_F` across paths, tightness = CV / bound, PASS if ≤ 1.75 — NOT a direct comparison of `log_norm_growth` (an absolute Δ) against the bound (a CV). PASS = evidence for the measured synthetic model only, not proof `apply_edges` is sound; wiring σ-advance needs its own implementation + consumer tests and D-OIF-5-DEC. Arm 1 on the probe's own codebook, arm 2 on D-OIF-2/7's | Queued (plan §3.4) |
| D-OIF-5-DEC | **Operator decision:** where an edge's `M` comes from for σ-advance — `CausalEdge64` v2 spare is 3 bits (`edge.rs:557`), so not a per-edge 256-index; candidates: the source row's own σ, or a per-edge-class M. Wiring into `apply_edges` (`mailbox_soa.rs:348`) is gated on this AND on D-OIF-5 PASS | Decision — operator |
| D-OIF-6 | `IDEAS.md` hygiene: four new Open entries (F64x8 lever / the missing codebook / ternlog ⋂ §14 / citation resolvability) + three in-place Status flips on the fetched cards, each carrying the MEASURED blocker with a date | Shipped (this PR) |
| D-OIF-7 | The loaded `SigmaCodebook` INSTANCE + loader in `cognitive-shader-driver` (`sigma_codebook.rs`, new; owner W-7): read LE bytes + tag, construct through the contract type's boundary SPD check, expose to the driver. Gates: refuses a non-SPD table (can-fire) / accepts a valid one (stay-silent); byte-stable across two loads; tag mismatch fires. Does not touch `mailbox_soa.rs`/`backing.rs` | Queued (blocked on D-OIF-2) |
| D-BSW-0 | Put the feature under CI in **BOTH** configurations — `--features mailbox-thoughtspace` AND `--features with-engine,mailbox-thoughtspace` (plan §4 M0). One job is NOT the deliverable: `dispatch_busdto` and `busdto_bridge_test.rs` are `with-engine`-gated (`engine_bridge.rs:280`), so a mailbox-only job compiles neither and stays green while the paired configuration breaks. Today the 4 `w2_differential` bit-identity tests and every `BackingStoreWrite` Mailbox arm have ZERO coverage. Precedent `rust-test.yml:158-173`. Falsifier: test count strictly increases in each configuration and the 4 tests appear by name | Queued (plan `bindspace-mailbox-soa-wiring-v1` §4) |
| D-BSW-1 | Wire `BackingStoreWrite` (`backing.rs:164-314`, 9 methods, both arms real) into the driver write path — it has zero callers outside its own test module. Adds a caller, not a capability | Queued (blocked on D-BSW-0) |
| D-BSW-2 | Route the production BindSpace writers through the shim — **eight sites, not five**: `engine_bridge` `write_qualia_observed:490` / `write_qualia_17d:548` (direct), `persist_cycle:784` (edge+meta; cycle write is the documented loss), `ingest_codebook_indices:58` (composed last); plus the three `serve.rs` handlers `encode_handler:607` (direct `set_content`), `:139` and `:639` (via `Arc::get_mut`). `dispatch_busdto:281` **wires — tenant TBD by probe** (⊘ regraded 2026-09-05 from "excluded pending a decision" by operator ruling R2, `E-EVERYTHING-WIRES-TO-SOA-V3-CE64-IS-ALU-LEGACY-1`): its 16-dim `qualia_f32` has no f32 VECTOR tenant on MailboxSoA (only the scalar `energy: [f32;N]`, `mailbox_soa.rs:66`); candidates are `QualiaI4_16D` via `set_qualia` or `atoms.rs` `I4x32/I4x64`, chosen by a D-MTS-6-proxy quantization probe pre-registered before its first run (plan §4). All eight must land BEFORE D-BSW-3 or dispatch reads the mailbox while `/v1/shader/encode` writes the singleton | Queued (blocked on D-BSW-1) |
| D-BSW-3 | Populate `mailboxes` from a production path — today the only `with_mailbox` caller is `tests/w2_differential.rs:277`, so a feature-on build still takes the singleton fallback (`driver.rs:217`) | Queued (blocked on D-BSW-2) |
| D-BSW-4 | BindSpace retirement — **NOT NOW, proof-gated**. Guardrails §2 names both directions as footguns ("add new writers to it; remove it"); §1 rule 8: retirement is never a worker task. Needs a wave and a D-id parent first — no W7 exists | BLOCKED (deliberate) |

---

## nexgen-mask-histogram-thresholds-v1 (PROPOSAL, 2026-09-05)

`.claude/nexgen/plans/nexgen-mask-histogram-thresholds-v1.md`. Nothing built;
every row is Queued until PROBE-NXG-HIST-1 / ROLL-1 / FLOOR-1 (plan §5) run.

> **Update 2026-09-05 (#1181):** the sentence above is superseded — HIST-1, ROLL-1 and FLOOR-1 all ran GREEN (E-NXG-17/18/19/20) and D-NXG-1/4/5 are shipped; rows below carry the live status.

| D-id | deliverable | status |
|---|---|---|
| D-NXG-1 | `NestedBands` sealed shape (T2), version-keyed, one owner | **Shipped 2026-09-05** — `crates/lance-graph-planner/src/nested_bands.rs`, 12 tests on real recordings (E-NXG-21); no consumer wired yet |
| D-NXG-2 | T1 name audit: `popcount_words` present or minted; bucket = `mask_ternlog::<0x10>` by name | **Half-closed 2026-09-05** — `ndarray::simd::popcount_batch_u64` exists (scalar); bucket-by-name proven bit-identical to `mask_andnot` (C3) |
| D-NXG-3 | T1 `bisect_column_by_mask` partial-popcount bisection | **Lives in `NestedBands::split` 2026-09-05** — deliberately NOT promoted to `ndarray::simd` (gather+popcount loop, not a lane op; E-NXG-21). Promotion is its own PR if a second caller appears |
| D-NXG-4 | Prozentrang = bucket index; `shape × rank` computed from the slab | **Shipped 2026-09-05** — first consumer is the D-BLW-5 payload: `NestedBands::shape_rank` → `contract::shape_rank::ShapeRankPayload`, transform `jc::stats::fisher_2z`, guard `RemeasureLedger` (E-NXG-22) |
| D-NXG-5 | rollover: split on budget or entropy, merge on collapse, never rewrite | **Both arms shipped 2026-09-05** — `NestedBands::{overflow, split, collapsed, merge}`, never-rewrite asserted in tests (E-NXG-21). Trigger order: budget leads (E-NXG-19) |
| D-NXG-6 | rank-derived reject floor; σ demoted to diagnostic | **Measured 2026-09-05** (PROBE-NXG-FLOOR-1, E-NXG-20): `k` does not name a rate and at k=3 one real column's floor is unreachable; the rank floor is the best achievable boundary, exact only absent ties |
| D-NXG-7 | preheat by mask inheritance | Queued |
| D-NXG-8 | one early-exit rule for search and alarm | Queued |
| D-NXG-9 | histogram entropy via `thought_atoms::normalized_entropy` as rollover timer | **Regraded 2026-09-05** — entropy LAGS the budget test by 5 steps (E-NXG-19); it is the did-the-split-help read, not the is-a-split-due timer |
| D-NXG-10 | Mexican hat as two boundaries; Pillar-15 on the histogram | Queued |
| D-NXG-11 | EWA sandwich on histogram-recovered Σ | **Blocked** on Pillar-6 σ_step calibration (`ewa_sandwich_2d.rs:53-58`) |
| D-NXG-12 | overlap matrix + corrected prefetch order + mask-native quorum input | Queued |

## probe-r2il-live-regfile-v1 (D-ids minted 2026-09-03; the plan shipped 2026-08-26)

`.claude/plans/probe-r2il-live-regfile-v1.md`. The falsifier for the EXECUTABLE
HALF of `r2il-machine-semantic-contract-v1` §7.8's V4 space binding: it validates
the lift-and-execute path against borrowed slabs. It does **NOT** exercise a
projection from SLEIGH's layout into a 12-byte V3 facet register — it measures
the two layouts and concludes one is needed. **The projection is unbuilt and
unvalidated**; reading this row as "the V4 binding is covered" is the misreading
it is worded to prevent. Untracked since it landed and carrying no D-ids — one of
the 53 counted in
`ISS-PLAN-TRACKING-IS-UNENFORCED` (#1156), and the second instance of the same
defect as its parent plan (#1155). Ids are minted against sections that already
exist; no scope is added.

| D-id | deliverable | status |
|---|---|---|
> **⚠ The mint is BOARD-ONLY, and that does not close #1156's root cause.**
> `D-PRLR-1..5` exist in this file; `grep -c "D-PRLR" .claude/plans/probe-r2il-live-regfile-v1.md`
> → **0**. `supersession_index.py` counts D-ids by scanning `.claude/plans/*.md`,
> so a board-only mint is invisible to its coverage column. #1156 named the root
> cause as *"a plan without a D-id is unaddressable"* — this PR makes the plan
> addressable FROM the board, it does not put ids in the plan. Same for
> `D-R2IL-1..5` (#1155). Writing the ids into the two plans is the real close and
> is deliberately not done here: it edits plan bodies, which both of those PRs
> declared out of scope.

| D-PRLR-1 | §2 the three-leg validity answer: side A's semantics are Ghidra's own SLEIGH spec (not ours), side B written in enforced isolation, side C arithmetic ground truth external to both | **Shipped 2026-08-26** — the design that makes the differential meaningful rather than self-confirming |
| D-PRLR-2 | §3/§7 the probe itself: a real 6502 routine lifted to R2IL and executed through `r2conc::SlabState` against an independent reference, all fields except `V` (see §6a — the `V` divergence is the probe's own finding, and the exclusion is falsifier-D7 two-sided) | **GREEN 2026-08-26** — 18/18, **seven disable runs red-then-green**. Code: r2sleigh `crates/r2conc/tests/{live_regfile,mos6502_oracle}.rs`, feature `probe-6502` |
| D-PRLR-3 | §6 the measured facts (each row naming what produced it, none predicted) | **Measured** — 6502 memory is `SpaceId::Ram` not `Custom(n)`; SLEIGH's register space spans **55 bytes** because each status flag is its own byte register, while the semantic register file is **7 bytes** |
| D-PRLR-4 | §6's consequence for §7.8: the facet binding MUST be a **PROJECTION** of the register file, never a byte-identity with SLEIGH's layout | **Constraint measured + pinned two-sided; the projection itself is NOT built and NOT validated** — `the_sleigh_register_space_is_sparse_so_the_facet_binding_is_a_projection` fails if SLEIGH ever packs the 6502 into 12 bytes, forcing a re-measure instead of letting a stale note stand |
| D-PRLR-5 | §9 the gate finding: **r2sleigh's CI has never run** — `--all-features` would execute this probe, but the repo reports `total_count: 0` workflow runs, ever (the workflow targets an unregistered self-hosted runner) | **OPEN, not fixed** — every green in §6/§7 is a LOCAL run, and the same holds for the `r2conc` crate merged in r2sleigh PR #5. Switching to a hosted runner is an operator infra call (the job compiles SLEIGH specs for every architecture), deliberately not a drive-by |

## r2il-machine-semantic-contract-v1 (BACKFILLED 2026-09-03 — the plan shipped 2026-08-25 with NO board tracking)

`.claude/plans/r2il-machine-semantic-contract-v1.md` (1427 lines). Untracked
since it landed: zero rows here, zero `INTEGRATION_PLANS` entry, and — the root
cause — **zero D-ids in the plan itself**, so nothing was addressable even in
principle. Surfaced by the `rubicon-loco-rung-cognitive-fabric-v1` session,
which re-derived part of §4 as its own `D-RLR-4` because it could not find this
plan. D-ids are minted here retroactively against sections that already exist.

| D-id | deliverable | status |
|---|---|---|
| D-R2IL-1 | §4 — the storage answer, R1–R5 (registers separate; 12 bytes a dumb ClassView-projected register; macro vocabulary is a PALETTE not a `FnIndex` per macro; behaviour by ADDRESS never inline) | **Shipped 2026-08-25 (plan-only)** — the question `D-RLR-4` re-derives |
| D-R2IL-2 | §5 — `E-R2IL-MACRO-VOCABULARY-TRANSFERS-ACROSS-COMPILER-AND-LANGUAGE-1`: held-out density 2.515 (−0.6%, same gcc) and 2.409 (−4.7%, unseen Rust/rustc) vs train 2.529; two pre-registered nulls × 20 seeds; the split-per-toolchain kill did NOT fire | **Measured 2026-08-25** — the one FINDING under the plan; fences (x86-64, pass-1 seven-opcode, chain-length 3, Rust capped 200/548) carried, not waived |
| D-R2IL-3 | §7 — the white/grey reading, hex demoted to a testable overlay, and the demotion gate (§7.2) | **Shipped; outcome recorded** — the Q8 degree ablation collapsed the hex overlay's advantage (`ab0e0aa3`), and Q8b found the completion task not expressible on the established def-use carrier (`d8d3604d`). PRs #1119/#1121 read as orphaned from outside precisely because this section was untracked |
| D-R2IL-4 | §8 — the plasticity falsifier ladder: one queue, pre-registered first experiment | Queued |
| D-R2IL-5 | §6 — the wave order, each wave with its falsifier | Not started — nothing in §6 has been built; the plan's own header says so |

## house-differential-style-v1

| D-id | deliverable | status |
|---|---|---|
| D-HOUSE-0 | the plan: parts list of shipped surfaces (file-cited), the composition as a recipe-level style program, ladder placement, pre-registered falsifier | **Shipped (plan-only, this PR)** |
| D-HOUSE-1 | PROBE-HOUSE-DIFFERENTIAL-1: planted-cause recovery on synthetic arenas with shared-predicate distractors; arms RCR-alone / +admit+ASC / +council control / full cycle / shuffle null (fixture direction `cause→feature` + `case→feature` so RCR yields `case→cause`; `quorum_project` NOT on the path — it is a `todo!`); PASS iff Δp@1 ≥ 0.05 above null p95, planted cause never eliminated, periphery fires on 10–90 % | **Reported 2026-09-02** — variant 1 (S3 unconditional) KILL on (c), fire rate 0.910; variant 2: **base path (S0 + board) PASS** — A2 0.820 vs A0 0.320 vs null p95 0.395 (label-blind S0, distinct-pair shuffle), elim 0, fire 0.500 — and **council-gated S3 arm INCONCLUSIVE** (council split 0/200, S3 never ran; needs a fixture with a reachable split); periphery re-read as the other strata (plan §2/§3 corrected) |
| D-HOUSE-1b | resonance prior probe (`res-seed` + `res-gate`): anchoring vs recognition, same arenas, ρ < 1 guard against the D-HOUSE-1 A2 ordering (plan §4b) | Gated on D-HOUSE-1 reported |
| D-HOUSE-1c | signed-qualia contrast probe: one i4 per top-3 candidate from the ASC outcome into existing `QualiaI4_16D` lanes, post-challenge re-rank only, all-zero-signs must equal A2 (plan §4b) | Gated on D-HOUSE-1 reported |
| D-HOUSE-1d | aperture hypothesis (the "humor" label): incongruity → `k` across passes; a hypothesis until its operator is defined and measured (plan §4b) | Not scheduled — re-scoped 2026-09-02: the knob is the strata budgets, not `k` over an excluded set |
| D-HOUSE-2 | discriminating-evidence readout (clone arena, observe hypothetical premise, report largest rank displacement) | Unblocked by the D-HOUSE-1 base-path PASS (2026-09-02); not started |
| D-HOUSE-3 | elimination predicate over `truth`/`contradiction`/`stamp` + never-re-enter falsifier | Unblocked by the D-HOUSE-1 base-path PASS (2026-09-02); not started |
| D-HOUSE-4 | anchoring alarm (free energy between wisdom-marker prior and evidence) | Unblocked 2026-09-02 (D-TEH-2 shipped: planner `GhostPrior::free_energy` is the alarm's input); not started |
| D-HOUSE-5 | the style→recipe edge (O2) with House as its first program | D-HOUSE-1 half unblocked (2026-09-02, base-path PASS; the edge selects STRATA, CAS-down as the board's feeder); still gated on the D-TSC-2/3 mint |
| D-HOUSE-6 | consumer pointer: `DiffRow` READ fields `eliminated` / `discriminator` (MedCare-rs) | pointer only, out of scope here |

## thinking-engine-harvest-closure-v1

| D-id | deliverable | status |
|---|---|---|
| D-TEH-0 | census: live footprint measured (one required consumer via `bridge_gate`; one optional via `with-engine`), 51-file fate table, open-row reconciliation, four-wave closure, idea harvest, four rulings asked | **Shipped (plan-only, this PR)** |
| D-TEH-1 | W1: `bridge_gate` (seven items) → `lance_graph_contract::bridge_gate`; callcenter re-imports and drops the path dep; thinking-engine keeps a re-export shim | **Shipped 2026-09-02** (before: required dep, 6 crossing sites, dep-drop alone fails 6 × E0433; after: zero thinking-engine deps in callcenter metadata, contract 1303/1303, callcenter 156/156, driver default + `with-engine` green, ALU artery files byte-identical). `with-engine` re-point deferred by stop condition: D-TTV-1 not landed |
| D-TEH-2 | W2: ghost prior → planner `nars/ghost_prior.rs` over `WisdomMarker`, per-thought, two-sided falsifiers; crate `ghosts.rs` deleted | **Shipped 2026-09-02** — `GhostPrior`/`PriorFloor` in planner `nars/ghost_prior.rs`, 14 tests incl. the calibration gate (default floor = `Marker`, the gate reversed the first declaration); `ghosts.rs` + `think.rs` deleted; TD-GHOST-ECHO-DUP-1 resolved; consumer D-HOUSE-4 unblocked |
| D-TEH-3 | W2: calibration MATH → `jc` (ruling 4, 2026-09-02: lift if correct, perfect in jc if not; crate copies die); glue stays in the lab crate; `semantic_chunker` / `spiral_segment` decided by their falsifiers | **Shipped 2026-09-02/03, all three halves closed** — `jc::drift` (re-encode drift + delta summary) and `jc::quorum` (pairwise agreement, bands, Cronbach report) added; cronbach LIFTED (same formula; `f32` copy loses the `1e7`-shifted fixture), spearman PERFECTED-IN-JC (retired copy was tie-blind: 1.000 vs 0.9487 on one tie); lab `cronbach.rs` deleted, `reencode_safety` / `silu_correction` / `ground_truth` are glue over jc. `semantic_chunker`: **KILL** — recall 0.000 at every pre-registered threshold, confirmed a real mechanism null via a committed positive-control arm in `chunker_falsifier.rs` (the module's own adversarial synthetic-corners shape, added 2026-09-03 per CodeRabbit review on #1144 so the evidence is reproducible, not just asserted); stays LAB. `spiral_segment`: **KILL** — fidelity passes on every u8 table (r/rho >= 0.998) but NOT on i8 (rho tops out at 0.9975, below the 0.998 floor, corrected 2026-09-03 per Codex review on #1144); compression fails on every table regardless — `ratio_vs_u8 = bytes(u8)/bytes(spiral)` tops out at ~0.28x (i.e. the spiral encoding is ~3.6x LARGER than the u8 table it would replace), not the claimed 51x smaller; stays LAB, no certification battery scheduled. Plan `thinking-engine-harvest-closure-v1.md` §4c |
| D-TEH-4 | W3: ENTROPY M8 engine collapse with dtype parity suite; 5 cascade shapes + 3 lens modules collapse | **Shipped 2026-09-03** — `builder.rs`'s `BuiltEngine`/`ConfiguredEngine` found ALREADY dispatching all four dtypes uniformly (pre-existing; the wave's job was to prove + use it, not build it, via `dtype_parity.rs`'s 3 fixtures against the pre-existing `DualEngine` agreement baseline). Genuinely collapsed: `domino.rs`/`signed_domino.rs`'s duplicate stage-finalization (~150 lines → shared `finalize_stage`/`is_focus_stable`); the 3 lens modules' identical `_lookup`/`_distance` bodies → `lens_shared.rs`. `branching.rs`/`layered.rs` deliberately kept OUT of `BuiltEngine` (documented in both module docs) — they compose multiple differently-sized engines, not per-dtype variants of one; kept as modes alongside the collapsed engine per plan wording. 346/346 lib tests (was 337, default features; +9 new — 2 more are `calibration`-gated), 0 regressions, clippy clean on every touched/new file under the full `--all-targets --all-features` matrix (62 pre-existing findings elsewhere, deferred to D-TEH-5). Plan `thinking-engine-harvest-closure-v1.md` §8 |
| D-TEH-5 | W4: residue deleted, crate renamed `thinking-lab` with a `--manifest-path` CI line; §2 rows closed; `TD-THINKING-ENGINE-EXCLUDED-DEBT-1` paid | Queued — closes the chapter |

## post-teardown-buildup-survey-v1

| D-id | deliverable | status |
|---|---|---|
| D-POP-0 | the survey itself: six-family inventory, atom/operator inventory, family×operator legality matrix, molecule candidates, gap list (plan §§1–5) | **Shipped (plan-only, this PR)** |
| D-POP-1 | PROBE-POP-READOUT-1: composed population readout (Cam96 centroid distance → Fisher-z → occupancy bucket) vs `curiosity` / `curiosity_gestalt` at predicting later-confirmed frontier edges on the KJV stream; size-preserving shuffle null; PASS/KILL pre-registered in plan §6 | **Shipped — VERDICT KILL** (`pop_readout.rs`, 2026-09-02; `E-QUALIA-IS-RANK-INERT-AT-THE-FRONTIER-AND-POPULATION-LOSES-TO-COUNTING-1`, plan §6a). Population readout degrades frontier p@10 0.289 -> 0.011, below its own shuffle null; real partial rho 0.090 vs null p95 0.020 (weak but non-null global trend). Side-findings: `curiosity_gestalt` is rank-inert (rho = 1.000000 vs `curiosity` over 227,261 candidates, two assessments); plain frequency p@10 = 0.756 beats every cognitive arm; helix (Fisher-z / RollingFloor) is not reachable from deepnsm-v2, so those legs are NOT RUN |
| D-POP-2 | contradiction write-back producer (`elect_peers` → `WitnessLens::write_register`) — the one cheap gap that unblocks the contradiction-driven-revision molecule (plan §4) | **Shipped (#1145, merged `2bf8b290` 2026-09-03)** — `witness_fabric::{elect_and_bind, ElectionReport, WitnessLens::bind_election}`, 6 falsifiers / 3 disable-verified; D-POP-1 reported KILL 2026-09-02, so the gate was open. See `E-A-PRODUCER-IS-A-PURE-FUNCTION-OF-THE-CONTENT-LOCI-1` |

## alpha-reason-witness-cognitive-fabric-v1 — D-ARW tracking (RESTORED 2026-08-31)

Plan: `.claude/plans/alpha-reason-witness-cognitive-fabric-v1.md` (merged #1078).

**Scope here is deliberately narrow, and the narrowness is the point.** This
section tracks ONLY D-ARW work with a merged artifact on `main`. An earlier
board enumeration of the full `D-ARW-0..8` set (#1090) was reverted with its
whole arc by #1093, and #1096 rules those commits non-citable and that D-ARW
returns "only as fresh operator-gated work". The remaining ids defined in plan
#1078 are therefore **intentionally absent** pending that gate — their absence
is a scope decision, not a second hygiene gap. Every row below was derived
from the merge commits and the files they added, never from the reverted
enumeration. `F-ARW-TARGET-1` is a falsifier rather than a deliverable; it
earns a row because it has a merged artifact of its own.

| D-id | deliverable | status |
|---|---|---|
| D-ARW-0 | Shader-field lineage archaeology — separate current executable source, historical source, operator-recovered intent and hypotheses; authorize no new DTO, address space, rung tenant, provenance bit, scheduler or controller | **Shipped** 2026-08-31 — #1094 (`e61d25a1`), one file added: `.claude/knowledge/shader-field-lineage-audit-2026-08-30.md` (443 lines), carrying a six-label evidence scheme (`[S]` source fact / `[HS]` historical / `[OR]` operator-recovered / `[BW]` broken wire / `[MD]` modern descendant / `[H]` hypothesis). Verdict §12: **BUY the archaeology, not the restoration** |
| F-ARW-TARGET-1 | D-ARW-0's first falsifier — one source BindSpace row whose P64 cascade returns ≥2 distinct `target` archetypes under one predicate layer at equal distance; observe the emitted CE64s. Emitted edges that remain distinguishable ⇒ finding false ⇒ **NO BUY** | **Run, shipped** 2026-08-31 — #1095 (`e4db066c`), one file added: `crates/cognitive-shader-driver/tests/p64_target_identity_probe.rs`. Declares itself a characterisation probe, not a behaviour contract, and carries an upstream anti-vacuity guard (`CognitiveShader::cascade` must expose >1 distinct `CascadeHit.target`, else the probe proves nothing). Reformatted post-merge by `8143387b` (rustfmt only; that commit's own message records the assertion's logic and inputs as unchanged) |

## dismech-causal-replay-v1

| D-id | deliverable | status |
|---|---|---|
| D-DCR-0 | W0 measurements: chain-step evals/ms, EvidenceMask branching shrink, palette round-trip; ALU BUY threshold stated | **Shipped (CORRECTED #1118)** — promised kernel (NarsTables::revise + CausalEdge64::forward) **34.7 ns/step**; alloc-free `[u64;64]` mask 61.5 ns ⇒ **MASK dominates 1.77x** (v1's 3.8x superseded: substitute kernel + allocating fixture); KILL does not fire at EITHER the pre-registered 10^5 (13.88 ms) or the real 2,449 arm (0.340 ms), crossover ~53 chains; BUY at >10x the **1.36 ms** oracle arm. Probe `lance-graph-planner/examples/dcr_w0_replay_budget` |
| D-DCR-0b | "borrow masking from ndarray?" measured (§3d): `mask_and` is a DEAD HEAT (1.08x) because the AND is 11.1 ns of a 65.2 ns half — the scalar POPCOUNT is 5.1x it. R2IL's `CallMask` (`[u64;3]`) needs nothing; jitson is a kernel compiler, not masking. The primitive that would pay (fused `mask_and_popcount`) does not exist and belongs IN ndarray | **Shipped** (measured direction; no wave scheduled) |
| D-DCR-0a | prior-art reconciliation: `contract::dismech_evidence` + `dismech-causality-v3-v1` §11 arms (2,449 / 4,076 / 361) are W1-W3's falsifier; plan §3a | **Shipped** (E-W0-MEASURED-THE-MASK-HALF-DOMINATES-...-1) |
| D-DCR-1 | replay core: loco calls under the dismech vocabulary -> CausalEdge64/NarsTruth steps -> temporal.rs trace; determinism + perturbation falsifiers | **Shipped (#1120, merged `cc0046f8`)** + follow-up in PR — `lance-graph-planner/src/dismech_replay.rs` (`replay_step` / `replay_chain` / `first_divergence` / `ReplayTraceRow: LocalCausalRow`); 4 gates, 3 disable-verified red-then-green. Palette binds at the membrane (plain `u8` ordinal here); the caller supplies a durable `base_seq` and the planner DERIVES each row's `cast_seq` from it — nothing here mints a counter. (Wording corrected per CodeRabbit #1120: the earlier phrasing said `cast_seq` was caller-supplied, which reverses the API contract.) Membrane half CLOSED: contract `dismech_evidence::DISMECH_PREDICATES` (zero-dep 19-row mirror, floor 0x90, position lookup) + armed-tier fuse `lance_graph_ogar::parity::assert_dismech_palette_parity` against the real `ogar_dismech::RELATIONS`, both directions, 3 more disables verified. Codex #1120: 3 findings, all valid — `ReplayTraceRow.predicate` now carried as WITNESS (the P1 falsified the module's own doc claim), `first_divergence` contract narrowed to content `(predicate, edge)` (the review's literal whole-row remedy was measured and rejected), `next_base_seq` makes the per-STEP durable reservation explicit. 9 disables total. CodeRabbit #1120 (4 more, read after merge): board wording corrected; `validate_chain` + `UnmintedOrdinal` reject an out-of-band ordinal AT ADMISSION while replay stays total over history; `replay_chain -> Result` with `ReplayError::SequenceExhausted` checks the whole reservation up front (`base_seq + i` panicked in debug / wrapped in release at u64::MAX). 11 disables total; 10 module gates. PR #1122 review (both reviewers, same bug): `next_base_seq` saturated and handed back an ALREADY-MINTED coordinate at the top of the range — a duplicate `cast_seq`, with the test pinning it as "the saturating guard". Now `Option<u64>`; exhaustion is representable. Also corrected: admission = FIRST acceptance, never re-reading the durable log (the old wording contradicted its own replay-must-not-refuse-history argument). 12 disables |
| D-DCR-2 | Mengenlehre candidate evaluation via `contract::revision::EvidenceMask` (support ∩ / refute ∖ over `dismech_evidence::Supports`) | **In PR** — `lance-graph-planner/src/dismech_candidates.rs` (`EvidenceItem` / `apply` / `evaluate` / `Evaluation` / `is_informative`). Only `Support` and `Refute` are set operations; `Partial` and `NoEvidence` are INERT by design (full-strength elimination must not be bought with partial evidence, and an asserted absence is not a licence to cut) — reported via `decisive`, never silently dropped. `narrowing` separates "decisive by stance" from "actually taught something", the primitive W5's frontier needs. 6 gates, 4 disable-verified. Spec corrected in preflight: the refute class is the evidence STANCE (`Supports`, shipped + measured), NOT the graph-construction skip filter the plan first named. The skip filter decides whether an item becomes an edge at all, so a candidate set built from the graph has already excluded it — `∖` would subtract twice. Plan §W2 carries the full correction |
| D-DCR-2b | **the field map** — propagate precision about a knowledge stage over the WHOLE field; agreement / disagreement / support chains / MISSING LINKS into the HHTL nodes; the boring `is_a`/`part_of` rails lifted into a causality graph with propagated node edges | **In progress** (operator ruling 2026-09-01: three kinds of Mengenlehre; W2 shipped only kind 3, the question mask). Kind 2 (threshold elimination — Shannon / EWA / Hambly / Lyons) is a READING of this map and belongs with W4. **Carrier named 2026-09-01** (`E-AN-HHTL-POSITION-IS-A-NODE-AND-A-NODE-HAS-A-VALUE-1`): an HHTL position is an SoA node whose VALUE lane carries the 12-byte payload read as **24 signed i4** lanes — `+` agreement / `−` disagreement / `0` silence. Still unruled: which lane, versioned vs live, sweep granularity, and a node-level hydrate step for rail-implicit positions. **Census + one-node falsifier shipped 2026-09-01** (`E-G24N4-ALREADY-SHIPS-AND-THAT-IS-WHY-W2B-CANNOT-USE-IT-1`): `G24N4` already ships on `ValueTenant::CausalWitness`, so the carrier is not greenfield — and its operator-locked loci-never-magnitude value law plus its reserved slots `16..24` rule that lane OUT for W2b; 260 of 480 slab bytes free, so space is not the constraint. `tests/w2b_one_node_field.rs` pins the carrier at one-node scale (5 falsifiers, each disable-verified) incl. the whale case; it mints no lane and reserves no byte, and gap 3 (sweep convergence) is untouched. **Slices 1+2 shipped 2026-09-01 (this branch)**: DN dissolution + mechanical/epistemic split + one-hop law; `basin_lanes::BasinLanes` (magnitude register, G24N4 shape) + `accumulate_children` (one-hop, exact-sum-then-clamp) + `hhtl::{missing_ancestors, direct_children}`. Open: multi-register contested-mass semantics, provenance marker, tenant mint for the magnitude register (census: NOT CausalWitness; append margin at slab 220). **⊘ Superseded 2026-09-01 (co-architect ruling, `E-THE-SIGNED-NET-WAS-FALSIFIED-NOT-LIMITED-AND-THE-LOCI-LAW-WAS-SCOPED-TOO-WIDE-1`):** signed net falsified → `epistemic_bassin::EpistemicBassin24` pair (contested ≠ silence, survives accumulation); loci law re-scoped to the A9 READING so the bassin is a classid-selected reading of tenant 14 — NO new tenant until one real row needs both readings; Shannon/EWA adapters shipped against `dismech_candidates` counts + `sigma_propagation` certificates; Hambly-Lyons laneless while jc Pillar 11 is red. The named 24-axis catalogue SHIPPED as v3 2026-09-01 (`ogar-epistemic` 0x0334 + `epistemic_bassin::axes` mirror; supersedable by a v4 mint). Still open: the child-mask index, the provenance marker (PROVENANCE is now axis 20 — the marker's ROW placement is still unruled), armed catalogue parity after the OGAR merge **⊘ RETRACTED 2026-09-02 (operator semantic-family ruling; see `E-SIX-SEMANTIC-FAMILIES-MUST-NOT-IMPERSONATE-EACH-OTHER-1`):** `basin_lanes`, `epistemic_bassin` (the 24-byte pair), the fixed 24-axis basis (`ogar-epistemic` 0x0334) and the pair-specific loco band 0x87..0x8B are REMOVED — they aliased the episodic-loci, qualia-magnitude and population-basin families into one register. Population-basin geometry is an accepted VACANCY (no tenant, no ClassView, no axis set); tenants 14/15, Qualia, Cam96/PairPalette and the #1128 HHTL helpers stand. Kind-1 field map returns to **Open — falsifier-first design step next**. |
| D-DCR-3 | counterfactual replay (edge cut through `contract::counterfactual`, Pearl rung 3), two-sided load-bearing/redundant gates | **In PR** — `lance-graph-planner/src/dismech_counterfactual.rs`. Both arms go through W1's `replay_chain` (no second replay path); the cut arm reserves the range AFTER the factual one and is tagged `InferenceType::Counterfactual` (−6) so the road not taken can never read as observed truth. **Measured correction:** the verdict reads FREQUENCY, not confidence — confidence saturates at 170 across every fixture, so a confidence bar would have been a vacuous threshold. `EdgeRole` carries the cut edge's own `CausalTopology` (59-60) + `ReasoningBand` (61-63) so "explains" stays distinguishable from "relates to". Also lands `impl EpisodicEdge for CausalEdge64` (the bridge `contract::counterfactual` documents as BLOCKED — the planner is the first crate depending on both sides). 8 gates, 4 disable-verified |
| D-DCR-4 | Σ transport via `jc::ewa_sandwich` + candidate-entropy readout; entropy-surface CONSOLIDATION decision recorded first | **Gate DONE 2026-09-03** (`e5e2520`, PROBE-ENTROPY-SURFACE-CENSUS-1): 7 surfaces / 4 conventions measured. Target is `contract::thought_atoms` (operator 2026-08-31), NOT `jc` — and the module had ZERO PRODUCTION consumers at the time of the gate (the census probe's own use is not one; the row narrates chronologically and the consolidation below closes it). C1 PASS (base inert), C2 FALSIFIED as pre-registered (B ≡ A on non-degenerate input, OPPOSITE on zero mass — routing is not a drop-in), C3 PASS (F/G are not entropies of a distribution: 92.1 apart at 10× mass, negative above 1). See `E-THE-ENTROPY-HOME-WAS-RULED-AND-LEFT-EMPTY-1`. **Consolidation SHIPPED 2026-09-03**: `insight::confidence_entropy` routed to `thought_atoms::normalized_entropy` (consumer count 0 → 1), the empty-arena guard preserved and pinned two-sided — C1 made the substitution safe, C2 named the one hazard. Forms C/D/E (excluded crates) and F/G (not entropies of a distribution) deliberately untouched. See `E-A-RULED-HOME-NEEDS-A-FIRST-CONSUMER-OR-IT-IS-A-VACANCY-1`. **Σ-transport half DONE 2026-09-03**: the `jc::ewa_sandwich` citation was prose — `contract::sigma_propagation::ewa_sandwich` is a byte-identical FORCED copy (contract is zero-dep and may never call `jc`), so the certification could not travel with it. Gate added in `jc` (the only side allowed to see both, zero new dep edges), bit-equality over 1000 SPD pairs, disable-verified, CI-covered via `jc-proof.yml`. See `E-A-CITATION-IS-NOT-A-DEPENDENCY-AND-A-FORCED-COPY-NEEDS-A-GATE-1` |
| D-DCR-5 | frontier scheduling (info-gain / rung-cost via `EpistemicMode::for_rung`) | **HELD** — operator rung 5-9 table ruling + W0 KILL check |
| D-DCR-6 | consumer-leg pointer honoured: corpus bake + live evidence stay consumer-side; only synthetic fixtures here | standing gate |

## pillar11-signature-certification-unification-v1

| D-id | deliverable | status |
|---|---|---|
| W0 | hygiene: F-1 name collision, F-2 `sigker_hl` misnomer, F-3 stale pre-#350 note | Shipped (lance-graph #1111, ndarray #289) |
| W1 | cross-repo signature parity bridge (F-4), ndarray `crates/sigker-parity` (excluded) | Shipped — level-normalized err 3.518e-6, margin 28.4x; sabotage caught at 337956x |
| W2 | depth-infinity uniqueness leg in `jc::hambly_lyons` (M-2) | Shipped — converse law \|dev/area²−2\| = 0.0077; edge measured at area 2.5e-3, boundary at 2.5e-4 |
| W3 | solver-order + carrier-fidelity battery, NEW slot `jc::solver_order` (M-1, M-4; ruling Q1) | Shipped — 29.90x/41.71x advantage, silence exactly 0, kernel-scalar trap demonstrated |
| W4 | PSD at depth-infinity (M-3; ruling Q2 cross-repo) | Shipped — Cholesky over 64 paths + indefinite counterexample; concentration 0.0038 at N=1000 |
| W5 | PowerSig scalability (M-5) | **DEFERRED, trigger measured not fired** — fires at path length ~11585 (memory half); longest in-tree 4609 |
| — | follow-up: extend the truncated battery's PSD claim from necessary conditions to Cholesky | **Shipped in ndarray** (`03ed373b`, 2026-08-31, ndarray #291): `signature::gram_is_psd` (jittered Cholesky, `PSD_JITTER = 1e-4`) gates `prove_pillar_11`; sign-flip indefinite Gram rejected, rank-deficient valid Gram admitted; pipeline pinned bit-exact. Row closed 2026-09-03 — it was still Queued here and nearly caused a duplicate |

## rubicon-loco-rung-cognitive-fabric-v1

| D-id | deliverable | status |
|---|---|---|
| D-RLR-0 | W0 current-flow diagram + `ExecTarget::Elixir` naming-debt record | Queued |
| D-RLR-1 | **the one first Wave** — non-rung-4 horizon → loco Frozen atom → alpha → receipt → Evaluation/Revision → #879 → replay | Queued |
| D-RLR-2 | rung-4 census closure: confirm no PHYSICAL hit at scale (`F-RLR-1`) | Queued |
| D-RLR-3 | atom census → which candidates earn loco addresses (Shannon has no exemption) | Queued |
| D-RLR-4 | **RE-SCOPED 2026-09-03** by the R2IL plan's owner session, who asked that it be kept rather than retired. The STORAGE half is answered — `r2il-machine-semantic-contract-v1` §4 settles how a session stores R2IL, now tracked as `D-R2IL-1` (lance-graph #1155); my §E is a thinner restatement and defers. What REMAINS is the half that plan never touches and that just went live: **what does the lance-graph-java membrane consume**, now that the `0x87..0x8B` loco band is retracted and `ogar_loco::TERNLOG` (`FnIndex(0x86)`) is minted-but-unconsumed? | **HELD pending cross-session resolution** (was: Queued — re-scoped). Codex on #1157 falsified the re-scope's premise from the owner session's own plan: §6 **W5** is a `lance-graph-java` facade wave, §6 W3 owns the palette→microcode route, and the ABI call is pinned at `:743` — all tracked by `D-R2IL-5`. Queueing this row would create a second owner for one membrane. Any genuinely new post-retraction gate attaches to `D-R2IL-5`. Not closed: its requester asked it be kept |
| D-RLR-5 | **RE-SCOPED TWICE 2026-08-29.** Round 1 corrected the model (alpha is rung-level STORAGE, not a delta budget). Round 2 corrects the SCOPE: a real write path for a `rung: u8` field already shipped in a sibling repo (`MedCare-rs::medcare-nodesoa::alpha`, PR #565/#590, built directly on `lance_graph_contract::canonical_node::{NodeGuid,NodeRow}`, Lance-persisted). Now: (a) confirm whether `AlphaStamp.rung` is the same ladder `RungLevel` names or an unrelated attention-depth scale, (b) name the `(classid, rail)` each of rungs 1–10 would occupy IN `lance-graph`'s own contract, (c) decide whether `lance-graph` should consume the MedCare-rs pattern rather than re-derive it | **HELD, narrower reason than previously stated.** `D-ACR-2` (Rung-ladder rail UNMINTED, HTT §8 Q3) still blocks a `lance-graph`-native row. `D-ACR-3` ("no ontology-owned write path exists") is true only because `lance-graph` owns no live `NodeRow` spine to attach one to — the write path itself is proven, once, in `MedCare-rs`, against real data. See `EPIPHANIES.md` `E-A-RUNG-WRITE-PATH-ALREADY-SHIPPED-IN-A-SIBLING-REPO-1` |
| D-RLR-6 | smallest invariant making Revision unavoidable per completed cycle (`F-RLR-5`) | Queued |


## mul-ewa-trust-propagation-v1 — PROPOSED 2026-08-28 (measure-before-carve)

Plan: `.claude/plans/mul-ewa-trust-propagation-v1.md`. PLAN/BOARD ONLY. W1
is the STOP gate; NO-BUY is a valid exit at every gate.

| D-id | Deliverable | Status |
|---|---|---|
| D-MEP-0 | jc Pillar-6/7 provers green in-checkout + inlined-sandwich parity gate (F-MEP-0 disable-verified) | Queued |
| D-MEP-1 | information probe over real chains: scalar vs sandwich suspicion rankings, divergence + S4-guarded error prediction + shuffle null (F-MEP-1/2/3) | Queued |
| D-MEP-2 | `Option<TrustSigma>` DTO (ONLY if W1 forces it; no tenant carve; F-MEP-4 consumer-build gate) | Queued |
| D-MEP-3 | `advance_on_gate` Commit→{Hold,Prune} flip-rate probe, two-sided (F-MEP-5) | Queued |
| D-MEP-4 | verdict: BUY / NO-BUY, numbers banked either way | Queued |

## token-value-tenant-v1 — PROPOSED 2026-08-28 (measure-before-carve)

Plan: `.claude/plans/token-value-tenant-v1.md`. PLAN/BOARD ONLY. W1 is the
STOP gate for W2-W4; the exit gate is an explicit BUY / NO-BUY.

| D-id | Deliverable | Status |
|---|---|---|
| D-TVT-0 | KJV corpus into Tigris + hydration via `lance-graph-hydrate` (F-TVT-0 hash gate) | Queued |
| D-TVT-1 | whole-KJV scale re-measure of the four PROBE-TOKEN-BPE-GEOMETRY-1 claims, TokenId vs WordId control (F-TVT-1/2) | Queued |
| D-TVT-2 | `ValueTenant::Token = 16` carve (A or B per D-TVT-1), field-isolation + zero-fallback + refuse-never-fold (F-TVT-3/4/5) | Queued |
| D-TVT-3 | lens write path onto SPO-stream rows via `bible_wave --tokens`, `mint_for` only (F-TVT-6/7) | Queued |
| D-TVT-4 | consumer verdict: anaphora/selectional + basin numbers over byte-exact spans → BUY / NO-BUY | Queued |
## alpha-interventional-faithfulness-v1 — PROPOSED 2026-08-26

Plan: `.claude/plans/alpha-interventional-faithfulness-v1.md`. PLAN/BOARD ONLY.
F-AIF-1/F-AIF-2 are the load-bearing can-fire/can-stay-silent pair.

| D-id | Deliverable | Status |
|---|---|---|
| D-AIF-1 | receipt schema over existing artifacts (a read, not a new store) | Queued |
| D-AIF-2 | alpha intervention probe vs `DispatchMode` election (+ qualia silence arm) | Queued |
| D-AIF-3 | stage ladder ablation: earliest-lost-stage nameable, replay alone FAILS | Queued |
| D-AIF-4 | native Relation Faithfulness from the receipt + CE64 refinements | Queued |
| D-AIF-5 | shuffled-edge null harness for any derived diagnostic view | Queued |
| D-AIF-6 | external naming decision (Octopus internal; CoT genus reservation recorded) | Queued |
## octopus-causal-cot-audit-v1 — MEASUREMENT REPORT 2026-08-26 (measured, no code)

Plan: `.claude/plans/octopus-causal-cot-audit-v1.md`. PLAN/BOARD ONLY.
Each D-id is one F-OCT falsifier; "expected today" is the audit's measured
prediction, and a falsifier is not green until it has actually run.

| D-id | Deliverable | Status |
|---|---|---|
| D-OCT-1 | F-OCT-1 alpha load-bearing (`do(alpha)` moves next `DispatchMode`) — expected FAIL, no edge exists | Queued |
| D-OCT-2 | F-OCT-2 matched-irrelevant arm silent — RED while D-OCT-1 is red (vacuous pass is the 150/150 defect) | Queued |
| D-OCT-3 | F-OCT-3 relation faithfulness (right entities + wrong edges + right answer must fail) | Queued |
| D-OCT-4 | F-OCT-4 shuffled-topology null — N/A until a projection exists; must beat a K-slot shuffle by >3pp | Queued |
| D-OCT-5 | F-OCT-5 stage-ablation diagnostic completeness over existing receipts | Queued |
| D-OCT-6 | F-OCT-6 twin-basin routing — expected FAIL, `SettlementCell::cell()` never reads topology | Queued |
| D-OCT-7 | F-OCT-7 band permission — expected FAIL, blocked on an OGAR-tier `band_reading` mint | Queued |
| D-OCT-8 | F-OCT-8 counterfactual necessity (mediator removal) — blocked on the `from_mantissa(-6)` inversion | Queued |
| D-OCT-9 | F-OCT-9 unknown may remain unknown (`GapKind::{HubExcluded,BudgetExhausted}`) — likely PASS | Queued |
| D-OCT-10 | F-OCT-10 no second world — passes by absence; the guard is prospective | Queued |
| D-OCT-11 | F-OCT-11 cross-rung directionality (below moves higher / above leaves lower unchanged) — `RungLevel` ships, `visible_from(r)` absent | Queued |

## entropy-closure-causal-ground-v1 — PROPOSED 2026-08-26 (measured)

Plan: `.claude/plans/entropy-closure-causal-ground-v1.md`. PLAN/BOARD ONLY.

| D-id | Deliverable | Status |
|---|---|---|
| D-ECG-1 | closure answered by `SettlementCell`, never a nearest-entropy scalar | Queued |
| D-ECG-2 | `CausalTopology` census per basin → competence axis (fallible projection, asserted provenance) | Queued |
| D-ECG-3 | Glass routing → Sandbox (CF+Revision) + T9 actuators; never an execution gate | Queued |
| D-ECG-4 | five-state humility ladder documented onto existing carriers | Queued |
| D-ECG-5 | unasserted-register REFUSES restated as binding | Queued |
| D-ECG-6 | Sudoku-walker steering spec (detect/bound/propose/filter/gate/test loop) | Queued |
| D-ECG-7 | ADMIT/BUDGET/PERMIT/TEST split; three-axis alignment via domain view; `None` masks not blacklists | Queued |

## mul-calibration-not-verdict-v1 — PROPOSED 2026-08-26 (storno-successor to #1054)

Plan: `.claude/plans/mul-calibration-not-verdict-v1.md`. PLAN/BOARD ONLY, no
code. `mul-gate-outcome-vs-ground-v1`'s D-GATE-2/D-GATE-3 are WITHDRAWN.

| D-id | Deliverable | Status |
|---|---|---|
| D-MCAL-0 | axis restoration: coordinates stay in the assessment; unfuse the verdict payload at the trait boundary | Queued |
| D-MCAL-1 | per-symbol consumer enumeration from GitHub, classified A/B/C/D | Shipped — #1065; census at `.claude/plans/mul-consumer-census-v1.md` |
| D-MCAL-2 | fate of `MulProvider` + `PlannerContract::gate_check` (0 in-tree impls) | Shipped — #1066. `PlannerContract::gate_check` REMOVED (0 impls org-wide); `MulProvider::gate_check` DEPRECATED, and given a DEFAULT in #1068 after review found deprecation alone left it required |
| D-MCAL-3 | name the execution gate what it is (doc-first; rename is a later PR) | Shipped — #1067. Doc-first + F-MUL-4 pins; rename tracked as `ISS-MUL-GATE-NAMED-FOR-THE-WRONG-LAYER`, blocked on D-MCAL-6 |
| D-MCAL-4 | consent veto + evidence contradiction as domain evidence, no MUL ground | Shipped — #1068. `KanbanColumn::{advance, veto}` + a DEFAULT `gate_check` so the migration compiles. ⚠ The earlier "F-MUL-1/2 red-on-main (no compile)" claim on this row is **WITHDRAWN**: `next_phases()` already exposed `Prune`, so the capability existed unnamed — this is an ergonomics/naming fix with a measured consequence, not a new capability |
| D-MCAL-5 | if a public MUL output is needed, promote the planner's existing type — never mint a fourth | Shipped — #1069. Arm PAYLOADS reachable, arm SELECTION is NOT (needs planner-private `Fuzzy`/`Murky`/`Dissonant`). Gap real and OPEN, but NOT enum-shaped — blocker is OQ-MCAL-1. Nothing minted. |
| D-MCAL-6 | consumer-build gate: BUILD them, don't grep them | Shipped — #1070. ada-rs COMPILED against the arc (3 errors, all pre-existing #1045, zero from the arc). **F-MUL-6 remains OPEN** — MedCare-rs not built (`ISS-F-MUL-6-HALF-BUILT`); the rename is blocked on it. Gate report: `.claude/plans/mul-consumer-build-gate-v1.md` |

## mul-gate-outcome-vs-ground-v1 — PROPOSED 2026-08-26 (follow-up arc to #1045/#1052)

Plan: `.claude/plans/mul-gate-outcome-vs-ground-v1.md`. Separate the public
gate OUTCOME (`GateLevel`) from producer-owned GROUND. No code yet.
D-GATE-1 gates the rest: implementing before the consumer enumeration repeats
#1045's mistake one level up.

| D-id | Deliverable | Status |
|---|---|---|
| D-GATE-1 | enumerate real `lance-graph-contract` git consumers from GitHub, per-symbol | Queued |
| D-GATE-2 | `GateLevel` (`#[repr(u8)]` 0/1/2) + `GateDecision::level()` in `contract::mul` | Queued |
| D-GATE-3 | `MulProvider::gate_check` + `PlannerContract::gate_check` return `GateLevel` | Queued |
| D-GATE-4 | in-workspace call-site migration (planner, driver, kanban, deepnsm-v2) | Queued |
| D-GATE-5 | consumer-build gate: procedure + one recorded red→green run per consumer | Queued |
| D-GATE-6 | consumer-side landings (ada-rs first), after D-GATE-3 is on main | Queued |

## kognitionswirtschaft-v1 — PROPOSED 2026-08-25 (operator-initiated)

Plan: `.claude/plans/kognitionswirtschaft-v1.md`. Typed epistemic deficits
(Maslow-ported, agnostic names) as the demand side of the Libet/Rubikon/MUL
economy. No code yet; every D-id below is gated on its falsifier.

| D-id | Deliverable | Status |
|---|---|---|
| D-KW-1 | `EpistemicDeficit` enum (5 variants) in `contract::mul` | Queued |
| D-KW-2 | `MulAssessment.deficit: Option<…>` additive; `Hold.reason` demoted to display | Queued |
| D-KW-3 | four snapshot predicates over `SituationInput` (thresholds hand-tuned, declared) | Queued |
| D-KW-4 | `Mobility` window predicate over resolution-loop history (F-0 fix) | Queued |
| D-KW-5 | deficit → typed supply-request dispatch (no actor, no fetch) | Queued |
| D-KW-6 | gate ordering: MUL(deficit) before `rubicon_witness` read; reads only | Queued |

## stage-3 — RE-SCOPED 2026-08-20: S3.0 closed as NOT-NEEDED; the ladder's empty column is HYDRATION, not ADDRESS

PR #973 (S3.0 address, first attempt) closed unmerged. Its retraction PR then
attempted a corrected `CausalLiteral` and was **stopped before merge by the
operator** — four unearned claims, recorded in
`E-A-LOCAL-DERIVATION-CANNOT-OVERRULE-A-MEASURED-COUNTEREXAMPLE-1`. No new
address type is minted: `IdentityQuad` (4 × u24 in one V3 facet, ratified
2026-08-17) already carries exact four-component identity, and no falsifier
showed existing addressing insufficient.

| D-id | Deliverable | Status |
|---|---|---|
| S3.0 | exact literal address | **CLOSED — NOT NEEDED** (use `IdentityQuad` / `ClassAddr` / V3 rail) |
| S3.0b | qualified causal regime | Queued |
| S3.1 | hydrate `CausalMeta` + `EpistemicMeta` over EXISTING addresses | **Next** |
| S3.1b | EntropyWork · BasinSet · Attention; `RowFocusMask × WideFieldMask` | Queued |
| S3.2 | V3 / CE64 leg from the hydrated node | Queued |
| S3.3 | `ResolvedPredicate`; unknown fails CLOSED; explicit composition | Queued |
| S3.4 | DisMech ORACLE experiment — hide intermediates, hydrate neighbourhood, NARS recovers, compare vs truth | **the gate** |
| S3.5 | NARS evidence mass: raw/source/HEEL/effective, deterministic W+/W− | Queued |
| S3.6 | JC measurement per predicate × cohort × horizon × instrument | Queued |
| S3.7 | `ReasoningEpisode`; measure the 17 confidence-mute kernels | Queued |
| S3.8 | potholes, first_possible vs first_derived, strict historical replay | Queued |
| S3.9 | Meta / Rubicon → OGAR-loco; Pearl qualification earned by receipts | Queued |

**Open, and NOT an S3 deliverable:** `ClassId = u16` near-exhausted for
relations (MedCare-rs commitment #10) — an OGAR/lance-graph classid-mint
capacity question for the operator.

---

### D-CV3-* — DisMech × Causality-V3 (plan `dismech-causality-v3-v1.md`, 2026-08-21)

| D-id | Scope | Repo | Status | Falsifier |
|---|---|---|---|---|
| D-CV3-0 | Pin corpus (`/workspace/dismech` @`557e15436`) + emit 3 frozen TSVs from a typed parse; no new types | MedCare-rs | **Queued** | fresh container reproduces 2,449 / 4,076 / 361 exactly |
| D-CV3-1 | Splits A (random edge) + B (disease-held-out, 534 groups) as committed artifacts | MedCare-rs | **Queued** — gates on D-CV3-0 | group-disjointness; held-out share 15-25% |
| D-CV3-2 | Level-0 scorer: Recall@K + MRR + abstention, structural only | MedCare-rs | **Queued** — gates on D-CV3-1 | non-trivial on BOTH arms; can-fire + can-stay-silent pair |
| D-CV3-3 | `HoleV3` as `ValueTenant = 16`; `awareness_state` orthogonal to `unknown_kind`; NOT in CE64 (0 free bits) | lance-graph | **Queued** — gates on D-CV3-2 green | field-isolation matrix; `ENVELOPE_LAYOUT_VERSION` unchanged; two-axis independence round-trip |
| D-CV3-4 | Producer: `dismech_evidence` -> hole rows (its first caller) | lance-graph | **Queued** — gates on D-CV3-3 | populated rows 0 -> 4,076 + 361, else a 5th EXISTS-UNCALLED carrier |
| D-CV3-5 | `Communities` x `EpisodicBasins` cross-validation (the only available unknown-unknown detector) | lance-graph | **Queued** | fires on a synthetic bridge AND stays silent on a coherent graph |
| D-CV3-6 | Call `reciprocal_rank_fusion` in `OsintRetriever::retrieve` (cheapest real integration) | lance-graph | **Queued** — gated on G0 | fused ranking differs from BFS-only on >=1 real query |


### D-ACR-* — Alpha-channel rung overlay (plan `alpha-channel-rung-overlay-v1.md`, 2026-08-21)

Fills `hhtl-thinking-tables-le-contract-v1.md` §2.3's empty **Rung ladder**
row. Mints no type. Six of nine brainstorm pieces already had homes; these are
the rest.

| D-id | Scope | Status | Falsifier |
|---|---|---|---|
| D-KUH-1 | Name the Hole's handover shape: an owned row moving between mailboxes, lifecycle `Open -> Proposed -> {Resolved \| Refuted}`. Design only — feeds D-ACR-16 | **Next** — design core operator-supplied 2026-08-21, then ⊘-corrected same day (plan §9+⊘): **no owner change** — handover = a focus entry in the NEXT rung layer of the alpha overlay at the same address (thinking-about-thinking IS the mechanism, D-ACR-4's read path). ⊘⊘ two-armed by substrate: static ontology → alpha layer; dynamic substrate → in place with Lance versioning (`QueryReference::at(v, rung)` replays — nothing to build on that arm). Remaining: the n+1-layer insert convention + lifecycle stamps | a design needing a scheduler / broadcast / shared log has rebuilt what `E-PROGRESSION-IS-EXISTENCE-NOT-COMMAND-1` and `E-AGENT-LOG-SHARED-SINK-ANTIPATTERN-1` deleted |
| D-KUH-2 | Wire `WitnessKind` -> `HoleV3` | **BLOCKED** on `BoardAggregates = 15` resolving (contiguous `ValueTenant` discriminants) — a prerequisite, not a queue position | a KNOWN-UNKNOWN band read resolves to a Hole AND a low-trust KNOWN does not — both asserted |
| D-KUH-3 | Plasticity as the rewire signal — does `plasticity()` move when a Hole closes? | BLOCKED on D-KUH-2 | two-sided: moves on a real close, does NOT move on a refuted one; firing on both carries no information |
| D-KUH-4 | Growth = minting rows, never widening fields: add N Holes, assert `ENVELOPE_LAYOUT_VERSION` and every field width unchanged | Queued — cheap, any time after D-KUH-2 | any width change is the failure (the §0 fence as a test) |
| D-ACR-0 | Audit `attention_mask.rs`/`attention_mask_actor.rs`: residue carrier, or a name collision? Report only | **Shipped** 2026-08-21 — `.claude/ATTENTION_MASK_AUDIT_2026_08_21.md`. Verdict **EXISTS-UNCALLED** + a name collision: the shipped type is a *rename register file* (`causaledge64-mailbox-rename-soa-v1.md` §4), not a residue carrier | recorded EXISTS-UNCALLED (0 callers workspace-wide + 3 sibling repos); piece E regraded — not a basis for D-ACR-1 |
| D-ACR-1 | `RowFocusMask` — the one missing primitive (S3.1b names it; no crate contains it) | **Shipped** 2026-08-21 — `contract::attention_facet`. Basis: **reuse** `FacetCascade` + `CascadeShape::G6D2`, zero new bytes; `FocusAxis` is content-blind (`Axis0..Axis5`), composition is **prefix containment**, never bit-OR; explicit `depth` outside the 12 bytes (`NiblePath` precedent) | can-fire AND can-stay-silent on non-trivial input — **both green**, plus a not-a-blind-OR negative and a 1000-entry container (no `FieldMask` 64 / `WideFieldMask` 256 cap inherited) |
| D-ACR-7 | The 59..63 reading contract (§3b): name per `(classid, rail)` which lens applies and which witness carrier discriminates evidence-kind. Acceptance: tactic sampling filters on `delta_conf` capability (14/34), never on `maturity().is_production()` (31/34) | **Shipped** 2026-08-21 — `contract::band_reading` + `ClassView::band_reading` + the G10b gate test in `causal-edge`. Spec RATIFIED same day via 5+3 council (`.claude/plans/dacr7-band-reading-contract-v1.md`; **3×BLOCK(P0) raised, 3 resolved in Phase 4, none argued away**). Scope covers BOTH carriers (CE64 bits 59-63 + `CausalEdgeV3` bytes [8]/[9]); `EdgeProvenance::V3Register` is a caller ASSERTION because `from_v1` drops provenance — unstated ⇒ `Unknown` ⇒ refuse. L1 split shipped: declaration lookup TOTAL, raw-bit projection FALLIBLE | G1 (1207, +13), G2, G3′, G4′, G5a, G5b, G6 (14 admitted / 20 rejected against the real `all_kernels()`, ≠ the 31 production count), G7′, G8, G9, G10b — all green |
| D-ACR-3 | The one-way invariant as a test: no ontology-owned write traces to a patient-tagged read through ANY call path (corrected from write-authorization-only after CodeRabbit found a session-derived value can flow to the ontology owner via a shared parameter/return, then be written as the owner's own act) | **Queued — the D-ACR-1 gate cleared, but a SECOND blocker was found 2026-08-21: the write path it must guard does not exist.** `SoaEnvelope` has ONE production implementor (`NodeRowPacket`, `canonical_node.rs:1540`; the other two are test types) and `mailbox_owner()` has **zero callers outside its own module**. There is no ontology-owned write to trace TO and no session-tagged read to trace FROM, so the test would assert something no code can violate — the exact shape the falsifiability rule forbids (*"what input would make this fail? If none exists, delete or rewrite it"*). Same finding shape as D-ACR-0's EXISTS-UNCALLED. Gates on a real write path, not on D-ACR-1 | a write whose call graph includes a session-tagged read is the bug, even if the write itself is authored by the ontology owner |
| D-ACR-2 | Mint the Rung-ladder rail | Queued — gates on operator mint decision (HTT §8 Q3) | `rail_carving` gains its first non-default consumer |
| D-ACR-4 | Second-order row at the same address, separate table | Queued | a rung-2 read reconstructs where rung-1 looked, on a fixture with an independent answer |
| D-ACR-5 | 64k lowering | **BLOCKED** — dialectic V4's own gate (V0–V3 green at small scale) | — |
| D-ACR-9 | A `Vocabulary` impl exposing the 34 recipes as loco ops above `DOMAIN_FLOOR`; `ladder(ctx)` lowered to a loco program (home per plan §3f: OGAR-side; landed in `lance-graph-ogar` — the one crate depending on BOTH zero-dep ends) | **Shipped (both halves)** 2026-08-22 — `lance_graph_ogar::recipe_vocab`: `RecipeVocabulary` (passes loco's `conformance::validate`), id↔op bijection `1..=34` ↔ `0x90..=0xB1`, `ladder_program()` = `dispatch_order()` lowered, operand declared against a **prefix-scoped** `ValueCodebook` (`6×2×8bit↑n` — never a flat 256 index), census-gated depth `max_rung_admitted`/`admitted_program` over `KanbanColumn` counts BY VALUE (no supervisor dep). **Second half landed same day:** `grounded_program(ctx, census)` composes the AWARENESS gate (census ceiling, outer) with the EPISTEMIC gate (the NaN pothole, inner) by DELEGATING to `recipe_dispatch::ladder(ctx)` — never re-deriving `nan_disqualifier`, so the program cannot out-vote its own dispatcher. `Refusal::{NotARecipe, AboveCeiling{rung,ceiling}, Ungrounded(ThoughtField)}` + `refusal_of` make the two gates attributable (unwilling vs unable). §3f's revision-window question stays untouched and nothing here depends on it | 8 tests green (93 crate-wide). Mutation-fired 3×: drop the grounding filter → pothole test fails "34 vs 34" AND the reason/program tie fails; swap the gate order → the precedence assertion fails on recipe 17. **The 3rd mutation initially did NOT fire** — the precedence claim was doc-only until a both-gates-tripped fixture was added; caught by running the mutation rather than trusting the 8 green |
| D-ACR-8 | Rubicon witness (§3e): focus-mask breadth/persistence across `Planning → CognitiveWork`; closes the Rubikon plan's open *"Thinking styles ↔ Rubikon"* item | **Shipped** 2026-08-22 — `contract::rubicon_witness`: `FocusTrace` (sampled `RowFocusMask` per column), `coverage`/`breadth_bits` (breadth is the covered POPULATION `256^(12−depth)`, never `RowFocusMask::len()` — one shallow entry outweighs many deep ones), `persistence` (mean consecutive antichain-Jaccard, `None` below two samples), `read_crossing(pre, post, epsilon) -> Option<RubiconReading>` with `RubiconVerdict::{Crossed, Partial, Indistinguishable, Inverted}`. **Reads only** — no `&mut` on anything the substrate owns, per `E-PROGRESSION-IS-EXISTENCE-NOT-COMMAND-1`; `Inverted` is kept a distinct verdict so a contradicted model is visible rather than rounded to silence | 8 tests, **5/5 mutations caught**. Two-sided per §3e: deliberated task → `Crossed`; single forced candidate (non-trivial, 3 real samples each side) → `Indistinguishable`. Epsilon inertness pinned both directions. **M2 initially did NOT fire and exposed a FALSE doc claim** — the `1 +` in `breadth_bits` was documented as keeping empty distinct from exact; without it they read `-inf` and `0.0`, already distinct. Its real job is finiteness (one empty sample would poison a trace's mean). Claim corrected in place, real guard added |
| D-ACR-6 | KJV prestaging: missing epistemic-causality nodes as episodic basins, promoted rows kept index-width (§3d — never fat concepts) | **Rail MINTED 2026-08-22; the deliverable itself is still open.** `ValueTenant::EpisodicBasin = 15` + its `VALUE_TENANTS` descriptor at `[220,252)`; Full carve 188 → 220 B of 480, stride unchanged, **no `ENVELOPE_LAYOUT_VERSION` bump**. The blocker §3d named — *"a promoted basin is a new thinking-table row with no minted rail"* — is gone; what remains is the PROMOTION (writing basins into the lane) and its consumer. Two constraints carried forward: the lane stores REFERENCES only (`subject`·`member_count`·`self_code`·version range — width deliberately absent, recomputable by following them), and per `le-contract.md` §3b a consumer that starts READING this lane owes a jc-pillar certification run (ICC / Spearman ρ / Cronbach α) before its reading backs a downstream claim. Discriminant 15 was the BoardAggregates reservation; it re-bases to 16 under that reservation's own rule ("re-based by ordinal position, not cancelled") | field-isolation matrix green (`the_episodic_basin_rail_touches_no_other_tenant`: carve is exactly [220,252), disjoint from all 15 other tenants both directions, appends where CausalWitness ends, stride 512 untouched); 1217 contract tests green |

**Not claimed:** that the residue improves recall or finds needles. Graded a
pruner, never a proof.

## preparation-arc plan wave — 2026-08-19 (operator: "integration plans for all open arcs")

Five plans, each PROPOSED (no code — the reset charter's audit-first order
holds; ARC-B is the ratification vehicle for the operator's "perfect shape").
Deferred-for-missing-integration ideas are a MANDATORY section in each plan.

| D-id family | Plan | Repo | Status |
|---|---|---|---|
| D-HTT-1..11 | `hhtl-thinking-tables-le-contract-v1.md` — ARC B LE addressing contract + thinking-table rows; ARC C seam gated | lance-graph | **Proposed** (awaits operator ratification) |
| D-CFR-1..6 | `counterfactual-rung3-closure-v1.md` — contract InferenceType widening, stopgap retirement, L1-mask probe, Pearl-2³ disambiguation | lance-graph | **Proposed** |
| D-MAR-1 | `mask-algebra-revision-read-v1.md` — FieldMask/WideFieldMask `difference`+`is_subset_of` (+ `chunks_view` removed) | lance-graph | **Shipped** (#1099, `ae24f6e5`) |
| D-MAR-2 | `mask-algebra-revision-read-v1.md` — RevisionKind classification read | lance-graph | **Proposed** — blocked on plan §5 Q1 (module home), per ordering rule F6 |
| D-EWU-1..9 | `ew64-witness-unification-v1.md` — ARC D/E: tenant-14 CausalWitness vs EpisodicWitness64 demarcation (READING L recommended, not banked), phase gates, OD-1..5 | lance-graph | **Proposed** |
| D-DCG-* | `causal-graph-soa-integration-v1.md` — dismech CausalGraph → SoA landing (relations-as-rows vs overflow) | dismech-rs | **Proposed** (authoring) |

## erasure-seals-compaction-research-v1 — RP-SEAL (operator charter; PASS 1 CONSOLIDATED + §0 STORNO; T0.1 F-PHYS-ORDER FIXED + T0.2 F-QREF-STRICT PINNED + T0.3 F-AWARENESS-LAG LANDED (no schema field — coordinates already durable) 2026-08-19; X-C2-1 LANDED (harness + controls green; C2 truth table confirmed at hash tier; wip dead-code finding); E2 RE-VERIFIED (FNV+b+1+fsync confirmed; scatter CONTESTED -> multi-machine sweep; PMU absent -> cache-miss metric struck) — TIER 0 COMPLETE; SEAL STORNO (accumulated-on-hot-path, 12 reqs) recorded + finalization map delivered — implementation awaits map ratification → docs/lotus/RP-SEAL-CONSOLIDATION-PASS1.md; Tier 0 probes next)

Plan: `.claude/plans/erasure-seals-compaction-research-v1.md` (the operator's
15-researcher program; supersedes lotus deliverables 3-9's sequencing).
Independent pass = background workflow `wf_ca974718-1b4`: 5 domains
(A Lance storage / B spatial layout / C erasure coding / D temporal /
E SoA-cache) x 3 roles (builder/adversary/scout); adversaries on the
strongest tier, builders+scouts on the grindwork tier; first pass blind to
docs/lotus/** and all boards (independence rule). Consolidation (evidence
matrix + cross-domain graph) and the tiered attack pass run main-thread
AFTER all 15 reports land. Reports: session scratchpad `rp-seal-v1/`,
committed at consolidation as Appendix H.

## lotus-seal-fractal-commit-frontier — research arc (PRE-REGISTERED 2026-08-18)

Charter: operator, 2026-08-18 (research + architecture; "first audit the
current code, build falsifiers, and try to kill the idea"). Docs live in
`docs/lotus/`. Verdict gate (A-E) before ANY implementation phase; no
metaphor becomes a type name without council approval.

| D-id | Deliverable | Status |
|---|---|---|
| D-LOTUS-1 | LOTUS-FRONTIER-AUDIT.md — Phase 0 archaeology, 4 lenses, VERIFIED/INFERENCE/HYPOTHESIS/BLOCKER graded; §6 answers the permeability/amortization question | **Shipped** — PR #961, 0cc171f |
| D-LOTUS-2 | F-ORD-REAL-FALSIFIER.md + the pre-registered tests (GREEN defect pin + `#[ignore]`d RED falsifier, `cycle_driver.rs`) | **Shipped** — PR #961, 0cc171f; RED landed BEFORE any fix, per charter |
| D-LOTUS-3 | LOTUS-SEAL-DESIGN.md (16⁴ tree, petal seal, H(parent)=H(children) — NEW design per audit §2.3) | Queued (post-verdict) |
| D-LOTUS-4 | COMMA-MODULATION-EXPERIMENT.md (petal-index-tier comma; locality-vs-resonance trade; "if it doesn't survive measurement, delete it") | Queued |
| D-LOTUS-5 | TEMPORAL-FRONTIER-SEAM.md (rung-qualified frontier visibility; hindsight-invariance falsifier; audit §6.4) | Queued |
| D-LOTUS-6 | PREPARED-ARTIFACT-PUBLICATION.md | **UNBLOCKED 2026-08-18** (operator pin ruling sanctioned the upstream-git source consult; exact v9.0.0 tag + current upstream on disk) — now routed through RP-SEAL Domain A rather than written solo, per the research charter |
| D-LOTUS-7 | BENCHMARK-PLAN.md (seal/append split; cycle-major vs tile-major k∈{1,4,16}; F-AMORT version-range scaling; F-MEM RAM high-water freeze-vs-petal; viewport partial hydration) | Queued |
| D-LOTUS-8 | PRE-REGISTERED-FALSIFIERS.md (the F-* catalogue) | Queued |
| D-LOTUS-9 | Final verdict A-E | Queued — gates all implementation |

## weather-soa-bake-v1 — Zarr → NodeRow, the missing bake (PRE-REGISTERED 2026-08-13)

Plan: `.claude/plans/weather-soa-bake-v1.md`. The arc's Python-over-Zarr phase
ran because the Zarr→`NodeRow` path was never specified —
`weather-substrate-poc-v2.md` names `crates/weather-poc` and describes **no bake
step**. Waves W0–W5; every bar pre-registered and committed BEFORE its run, each
with a control that can lose and a stay-silent twin.

| D-id | Deliverable | Wave | Status | Feeds |
|---|---|---|---|---|
| D-WXS-0 | classid mint for the weather-cell + statics classes (OGAR-side; `0x0F = Geo` exists, appid/classview open) | 0 | **Blocked (operator/OGAR)** | the bake must REFUSE to write under `0x0000_0000` |
| D-WXS-1 | field manifest v1 — (facet, pair, byte) → (variable, level, unit, floor id), a committed data artifact, ClassView-side | 0 | **SHIPPED 2026-08-13** — `data/field_manifest_v1.tsv` (22 rows = F0 5 pairs + F1/F2 3 pairs each, reserved slots emit NO row) + `manifest.rs`, 13/13; collision guard **disable-verified** (removed → only `colliding_entries_are_rejected` fails, BOTH stay-silent twins stay green). Bar B0's end-to-end half (mutating an entry changes written bytes) DEFERRED — the bake does not exist yet | slot purity §2; bar B0 |
| D-WXS-1a | variable census as a committed re-runnable probe (17 surface + 91 upper-air + 14 static = 122 fields; 92,044 six-hourly steps) | 0 | **SHIPPED 2026-08-13** — `era5_variable_census.py` + `.json`; `--selftest` PASS on all 10 constants, orchestrator-rerun independently; guard disable-verified (one constant broken → exit 1, correct message) | ends the chat-only-figure defect for the census |
| D-WXS-2 | key codec `(lat,lon) ↔ NodeGuid` — HEEL 16° tile / HIP within-tile / TWIG dormant; ragged tiles; lon-wrap range-SET | 1 | **SHIPPED 2026-08-13** — `key.rs`, 5/5 green; exhaustive 1,038,240-cell round-trip + collision-free; both bar-B1 halves **disable-verified** by the orchestrator (zeroing the HIP lat byte kills 3 tests incl. collision + ragged; removing the seam split kills the wrap twin while the non-wrap twin stays green) | a 16° box becomes a HEEL-prefix scan; bar B1 |
| D-WXS-2a | **NEW — row-major vs Morton, pre-registered comparison.** The shipped key assigns one WHOLE byte per axis; OGAR's cascade doctrine specifies the axis bytes **nibble-interleaved** (Morton). §1.2 deviated from the canon it cites and did not say so — now recorded as plan §1.3a. The prefix-scan claim holds under both; what differs is neighbour locality (`lat ± 1` is 1440 cells away under row-major) and how many ranges a non-tile-aligned box needs | 1 | **CLOSED by KILL 2026-08-13** — half A run, `examples/layout_probe.rs` + `.json`. **primary FAIL** (MORTON won ONE metric, not both: neighbour locality 16 vs 32 = 2x better, range count 212.50 vs 140.00 = ~1.5x worse). **control PASS** (CONTROL-BAD 3100 ranges / 15862 neighbour — the metrics do measure locality). **stay-silent twin PASS** (tile-aligned = exactly 1 range under BOTH, `[1,1,1,1]`). Pre-registered consequence applied: **no code change, no migration**. §1.3b's word "harmless" corrected in §1.3c — MORTON wins on exactly the metric half B would care about, so the honest reading is *no unambiguous win in key space* | gates any downstream assumption of Morton locality — measured against the ζ stencil (D-WXS-9), metric stated before the run |
| D-WXS-3 | shared canonical floor calibration (global 0.4–99.6 pct, frozen per epoch, stamped in dataset metadata) | 1 | **SHIPPED 2026-08-13** — `floor.rs`; bar B2 **disable-verified** (widening the "narrow" control floor kills only the control, twin stays green); version-stamp mismatch detected, ±½-bucket round-trip asserted. **AMENDED same day** (`E-A-TOTAL-FUNCTION-THAT-CANNOT-REFUSE-IS-A-CORRUPTION-PATH-1`): `saturation_of` folded non-finite input into the metric — `quantize` sends `NaN`/`-inf`→0 and `+inf`→255, all **rim** buckets, so an all-`NaN` population scored **1.0** ("fully saturated") where the truth is "no data at all". Now returns `SaturationScore {fraction, finite, non_finite}` — reported, never folded and never silently dropped. `calibrate` checked **CLEAN** (already filters `is_finite`) | bar B2 — this is the bar's own INSTRUMENT, so the defect would have corrupted a measurement, not a value |
| D-WXS-3b | **NEW — the L4 lane (pack/unpack ONE 16-byte facet).** The plan gave the lane a worker in §6.2 but **no D-id in §4's ladder** — it jumped D-WXS-3 → D-WXS-4. Added here as the pack/unpack half the bake will call | 1 | **SHIPPED 2026-08-13** — `lane.rs`, 33/33 crate-wide; 4 disables verified by the orchestrator (lo/hi swap → the swap test; hard-coded slot → 3 tests incl. manifest-load-bearing; version guard bypassed → the version test; unmapped slots emitting values → the reserved-slot test). The lane names no ERA5 variable in its own source — the caller's closure owns that **AMENDED same day (codex P1, PR #948):** `pack_facet` accepted non-finite readings; `quantize` maps them to valid-looking buckets, so a missing ARCO-ERA5 chunk (all-`NaN` — **valid store semantics**, and five W1 variables 404 at the arc's own fixture timestep) would have been stored as plausible low-bucket measurements. Now `LaneError::NonFiniteValue`, covering `±inf` too since they land on the rim. Disable-verified | precursor to bar B3; §2.6 slot purity as code |
| D-WXS-4 | the bake: one timestep → 1,038,240 NodeRows → ONE Lance version | 1 | Queued — **blocked behind D-WXS-0** (must refuse to write without a minted classid) | bar B3; the missing path |
| D-WXS-5 | statics bake — separate classid, separate dataset, exactly ONE version | 1 | Queued | bar B4; avoids ~1.3 PB of rewritten constants |
| D-WXS-6 | version-range read (`QueryReference::at(v,rung)` + `deinterlace`) + version-count scaling measurement | 2 | Queued | bar B5; KILL if growth is superlinear at 92,044 versions |
| D-WXS-7 | **D-WXA-5 re-homed and RE-SPECIFIED** — ρ(code_dist, field_dist) via `jc::reliability::spearman` over whole-grid pairs. (a) ρ ≥ 0.9996; (b) shuffled-codebook control < 0.98; (c) 16/64/256-level ladder must be MONOTONE before any verdict | 3 | **RUN 2026-08-13 — 12/12 PASS, all 3 real seasons.** `crates/weather-poc/examples/fidelity_probe.rs` (jc as dev-dep) against real live-fetched ARCO-ERA5 grid data (200k pairs/comparison). K×K ρ256 = 0.999909/0.999895/0.999684 — **does not replicate** the earlier smaller-scale near-miss (0.999556); shuffle ρ collapses to 0.02–0.024; ladder strictly monotone all 3 | poc-v2's ρ≥0.98 concern did not fire at grid scale — the earlier near-miss was fixture-scale, not grid-scale |
| D-WXS-8 | cross-variable comparability at grid scale (≥4 variables, ≥2 units, ≥3 seasons); per-variable-floor control must LOSE | 3 | **RUN 2026-08-13 — mixed, reported in full.** ⊘ **Figures corrected same day** (first written as control 16/16, primary 10/16 — both denominators wrong; there are **19** cross-unit pairs, counted from the JSON not from stdout by eye). Control (per-var must lose) **19/19 PASS** — KILL does not fire, ρ_pervar 0.245–0.939 vs ρ_shared 0.9987–0.9999 on identical pairs. Primary (ρ_shared≥0.9996) **9/19 PASS / 10 FAIL** (winter 2/9, spring 4/5, summer 3/5) — close misses (0.9987–0.9996) but **failing on a majority** of cross-unit pairs, concentrated in winter (the only season with `mean_sea_level_pressure`). Stay-silent twin: `\|diff\|≤0.0001` PASS at spring/summer, FAIL at winter (0.000174); **zero-empty-buckets FAILS all 3 seasons** (38/39/45 of 256) — the literal "zero" from the small-fixture claim does not hold at grid scale | P2 (0.9997 vs 0.857–0.875) **CONFIRMED at grid scale, 3 seasons, 19 cross-unit pairs** — the directional claim holds; the exact thresholds do not hold universally |
| D-WXS-9 | ζ = ∂v/∂x − ∂u/∂y as a substrate read (neighbour-key stencil) + the differencing-amplifies-quantisation falsifier, reported per ζ-magnitude decile | 4 | Queued | bar B8; KILL ⇒ ζ becomes its own baked lane |
| D-WXS-10 | **D-CZ-8 re-homed** — ζ-percentile regime bands over the WHOLE grid + coverage-matched donors + range-normalised `L`; shuffled-ζ control; same-band stay-silent twin | 4 | Queued | the grid buys CONTROL of the §7.9 confound, NOT its dissolution; KILL if `L̄`~range ρ≈1.0 survives matching |
| D-WXS-11 | MEASURE a full-grid bake wall time; state the ~8.1 s serial extrapolation as the prior and confirm/correct it in the same artifact | 5 | Queued | replaces an extrapolation from ONE cycle (514 ms / 65,536 owners); D-KIA-A2 still unbuilt |
| D-WXS-12 | jc ↔ ndarray reliability agreement (poc-v2 D-WXB-4, carried verbatim; jc is the authority, degenerate input reported not folded) | 5 | Queued | every Phase-A/C number is computed with jc |

**Capacity, corrected in the plan (§0.4).** "32 facets/cell" overstates the
usable budget: 2 slots are key+edges and `VALUE_TENANTS` carves the slab
contiguously — the committed assertion
(`canonical_node.rs` `value_tenants_contiguous_within_slab`) pins the current
Full carve at **188 of 480 B**, so the free budget is **292 B = 18 facets =
216 payload bytes**, not 384. All 122 fields still fit at 1 B/field — **one
cell is one node** — but at 2 B/field they do **not** fit as 4+12 facets.

> **Board-hygiene note (2026-08-13):** `weather-substrate-poc-v2.md`'s
> `D-WXA-*` / `D-WXB-*` / `D-WXC-*` ladder has **no rows on this board**
> (`grep -c WXA` = 0, verified). None of those deliverables was ever built.
> The rows above do not supersede them; the poc-v2 ladder should be landed as
> its own block, marked NEVER BUILT, so the gap is visible rather than inferred.

> **C5 note:** the global grid does **not** unblock `GEO-GOLDEN-HI`. The golden
> index floor needs N ≥ F(17)² = 2,550,409; the grid has 1,038,240. Short by
> ~2.5×, not by three orders of magnitude — still not constructible.

## SUBSTRATE_FORMULA_MATRIX — the arc's rated inventory (2026-08-12)

Document: `probes/weather-p1/SUBSTRATE_FORMULA_MATRIX.md`. Not a plan and not
a deliverable ladder — the **consolidated rating** of every formula,
encoding, sampling geometry, physical model and statistical instrument the
weather arc (#920–#946) actually put under a pre-registered bar.

| D-id | Deliverable | Status | Feeds |
|---|---|---|---|
| D-MTX-1 | Re-extract every tested primitive from the COMMITTED artifacts (7 parallel readers + 1; 131 primitives, 2.35 M subagent tokens) | **DONE** | the matrix's provenance rule — built from artifacts, never from session memory |
| D-MTX-2 | Two-scale rating (fitness A/B/C/D/V × evidence `[G]`/`[H]`/`[S]`), 56 rows across physics / encodings / geometries / instruments | **DONE** | reading comfort zones off instead of arguing them |
| D-MTX-3 | Known-effect vs discovered-explanation pairing (14 pairs, K1–K14) | **DONE** | separates prior art from what this arc added — incl. 4 cases where measurement went AGAINST the prior |
| D-MTX-4 | Figure verification against source JSONs (28 headline figures + circular/CT set) | **DONE — 0 mismatches**, 1 rounding fixed (Rayleigh p 0.689 → 0.688) | the audit-terminates-at-an-artifact rule, applied to this document itself |
| D-MTX-5 | Refresh after the cross-swap matrix runs (C2–C6) | **DONE 2026-08-13** — §0 UPDATE + 5 new encoding rows (E15–E19) + 3 geometry rows (G16–G18) + lessons 10–13 + §5 gap closures | the off-diagonal cells are measured; §5's cross-swap and CAL-FISHERZ gaps are closed, the geometry gap is re-stated as structurally unreachable |
| D-MTX-6 | §7 NEXT STEPS — three tiers, with N1 (the classid mint) named as the single blocker and an explicit "explicitly NOT next" list | **DONE 2026-08-13** | the product-lead read: the codec is measured, the substrate is built and gated, one operator decision separates it from a running bake |

**Why a "C" tier exists.** The arc's founding result is that most substrate
formulas are neither good nor bad — they have homes. Fisher-z alone carries
**three** measured verdicts (tail read 8.3× win, level read 4.7× loss,
CI-frame not-a-win). A single ranking would have destroyed the finding.

**What the matrix is honest about:** the majority of its rows are negative.
Two entries are **V (VOID)** rather than D — the apparatus could not
distinguish anything — and §5 lists 13 gaps including *every* off-diagonal
cross-swap cell, all ten EV probes, and five preflight rows that are
permanently unreproducible because their coordinates were never recorded.

## substrate-comfort-zones-v1 — the comfort-zone map (PRE-REGISTERED 2026-08-12)

Plan: `.claude/plans/substrate-comfort-zones-v1.md`. A **cross-swap**
(donor × target) transfer matrix per geometry arm → where does each
substrate formula feel at home, and how badly does it travel. §1 preflight
already run and it corrected two regime definitions before any bar existed.

| D-id | Deliverable | Status | Feeds |
|---|---|---|---|
| D-CZ-0 | §1 regime preflight (`\|∇p\|` ladder, elevation-confound screen, speed-is-not-the-discriminator finding) | **DONE — and now REPRODUCED + partly corrected (§6.1/6.2).** It had NO committed script or JSON when marked DONE. 4 rows reproduce (1.004/1.022/0.994/0.931); the 5 EXCLUDED land candidates are **unreproducible** (centres never recorded). Definition identified: Pa per grid cell **without cos(lat)** — R3 ~40 % low; metric-corrected ladder 10.3/15.5/61.2/100.9, order survives, range 9.3× → **9.8×**. Original text:**  — ladder R1 Amazon 10.2 → R2 ocean 14.9 → R3 W Siberia 43.8 → R4 storm 95.6 (9.3× range); 4 land candidates excluded on elev σ > 150 m | the regime axis all other rows score on |
| D-CZ-1 | C0 controls (shuffled codebook + degenerate geometry), losability-smoke-tested BEFORE the full run | **DONE — PASS** (`substrate_comfort_d_cz_0_1.py/.json`). Both controls lose to both real arms on BOTH metrics in ALL FOUR regimes; mechanism visible (`GEO-DEGENERATE` saturates **72–97 %** per regime — corrected 2026-08-12 from a stale 92–97 %, see plan §6.3; R4 is the low end at 0.7224). C1b `separation` = **6.28** vs the ≥ 3 bar. **AND the run amended C4**: `ρ` is SATURATED on the diagonal (real-arm spread 3e-6…4.7e-5) so C4 could not have fired — `L` keeps `ρ` off-diagonal, C4 moves to RMSE in Pa (§6.4) | gates every cell — a control that can't lose voids its cell |
| D-CZ-2 | C1 regime-ladder stability across ≥3 timesteps | **DONE — PASS.** `\|∇p\|` order R1<R2<R3<R4 holds at all 3 tested timesteps (`substrate_comfort_d_cz_2_7.py/.json`, §7.1) | anti-cherry-pick on the whole regime axis |
| D-CZ-2b | **C1b constancy is measured** — `separation ≥ 3` | **DONE — PASS.** separation = **5.87–8.24** at all 3 timesteps | earns the phrase "held constant" |
| D-CZ-2c | **C1c the suitability ASSUMPTION** | **DONE — PASS, distinguishable=True.** Decay/Gini/tail-ratio R4-vs-R1 ratios 0.88/0.71/**0.385** — all deviate ≥ 20 % from 1. **Licenses the cross-swap interpretation.** A construction bug in C0 was found and disable-verified fixed en route (§7.0) — `GEO-DEGENERATE` was built from a shuffled array slice, not a spatial patch | was a null-and-void gate; passed, so downstream stands |
| D-CZ-3 | **C2 degenerate-row verification, both halves** | **DONE — PASS both halves.** Dynamic `L ≡ 0` exactly for every donor; `CAL-ABS` off-diagonal `L` ranges **0.011 (R1) → 0.947 (R4)**, demonstrably non-degenerate | the can-it-DIFFER gate; satisfied |
| D-CZ-4 | C3 **transfer loss** vs turbulence | **DONE — FAILS. ⚠ But the "reversal" reading is WITHDRAWN (§7.9).** `L̄` = 0.011 → 0.309 → 0.671 → 0.690 is **rank-correlated ρ = 1.000 with each regime's own value range**, and `L` tracks `saturation` at Pearson **+0.917** — it largely restates *wide boxes are hard to cover*, arithmetic not meteorology. What stands: the hypothesis is not supported | hypothesis unsupported; the causal reading is confounded |
| D-CZ-5 | **C4 the crossover** | **DONE — FAILS, no sign flip** (that part is solid). ⚠ The "+10.78 Pa growing margin" is **range-inflated** — RMSE in Pa is not comparable across regimes differing 18× in range; normalised as a ratio it reads 3.96 / 1.85 / 1.14 / **2.35**, NOT monotone, R1 extreme (§7.9). Weak form passes trivially as pre-registered | hypothesis **not supported**; margin trend withdrawn |
| D-CZ-6 | C5 geometry floor | **NOT RUN — structural blocker.** Box holds 4225 cells; the golden index floor needs N ≥ 2 550 409. `GEO-GOLDEN-HI` cannot be constructed at box scale on this grid (§7.5) | reported, not faked with an interpolated lattice |
| D-CZ-8 | **NEW — vorticity regime + range-matched transfer metric.** Every bar so far runs on a SCALAR pressure field; no wind, no rotation enters any metric, so "turbulence" was never operationalised dynamically (§7.9). Needs ζ = ∂v/∂x − ∂u/∂y (or Okubo–Weiss) as the discriminator AND a range-normalised `L` so coverage cannot masquerade as the finding | pre-condition for re-asking C3/C4 as a turbulence question |
| D-CZ-7 | C6 the transfer matrix (the deliverable) | **DONE.** Full donor×target table, all 5 arms × 4 regimes, every cell raw in `substrate_comfort_d_cz_2_7.json` → `C6_matrix` (§7.6) | comfort read off the diagonal, travel-cost off the off-diagonal |

> **2026-08-12 — rows re-cut, not restated.** The operator ruled that the
> plan's §2 was built as a horse race where a cross-swap diagnostic belongs
> (premise: the model *captures* the phenomenon but is *not calibrated*, so
> miscalibration is the condition of measurement, not an arm). §2 was
> rebuilt around the 4×4 donor×target transfer matrix and the bars were
> renumbered; two new bars (C1b, C1c) exist because "held constant" and
> "the manufactured spread is on the right axis" are now measured rather
> than assumed. **Every row above was still Queued when this happened — no
> measured result was reinterpreted.** Old→new: C2→C4 (crossover, now
> against the diagonal on `ρ` rather than against `ABS-OWN` on RMSE),
> C3→C3 (now transfer loss, not an RMSE ratio), C4→C5, C5→C6.

## golden-vs-tempered-stride-v1 — head-vs-gut queue — RUN 2026-08-12

Plan: `.claude/plans/golden-vs-tempered-stride-v1.md`. Standalone, zero fetch,
< 5 s wall time (turned out lighter than the ~5 min pre-registered estimate —
pure stdlib arithmetic, no numpy/scipy needed after all). All four bars ran
against `probes/weather-p1/golden_vs_tempered_probe.py`; results in the
matching `.json`. **Two real methodology defects caught by the run itself**
(T1's m* definition, T3's float round-trip false negative) — both fixed in
the committed script, both explained inline in the plan; neither weakens the
qualitative synthesis, both tightened specific numbers.

| D-id | Deliverable | Status | Result |
|---|---|---|---|
| D-GVT-T1 | Crossover sweep across 10 q, useful-range metric | **RUN (twice-corrected)** | VERIFIED-permanent m* at **1.9–2.7× q** (codex P1 on #935: the earlier 1.0–1.4× figure was a FIRST crossing, not permanent — golden's non-monotonic sequence dips back above the ceiling; now suffix-verified at 76–83 reported checkpoints per row). Also codex P2: useful-range floor `q//2`→`⌈q/2⌉`. |
| D-GVT-T2 | Asymptotic golden-advantage pass/fail bar | **RUN — PASS** | golden ahead 68.2–106.4× at m=200q, all 10 q |
| D-GVT-T3 | Closure-occupancy guarantee (tempered) vs variable (golden) | **RUN — PASS** | tempered 140/140 exact (integer-verified); golden 124–127/140 across 5 phases |
| D-GVT-T4 | Naive-rounding collapse hazard rate | **RUN — PASS** | 114/292 = 39.0 % of q∈[8,300) collapse under naive rounding |

## weather-w-probes-v1 — W-probe queue (PRE-REGISTERED 2026-08-12)

Plan: `.claude/plans/weather-w-probes-v1.md` (worker briefs; §0 preamble is
verbatim-paste for every Sonnet worker, incl. the stranded-rescue checkpoint
protocol). Product-lead frame: `probes/weather-p1/COMET_TAIL_REPORT.md` §10.
Wave 1 = parallel, no operator gate beyond go-ahead; gated rows named.

| D-id | Deliverable | Wave | Status | Feeds |
|---|---|---|---|---|
| D-W5 | Spiral-ADI anisotropy (v2, full-band control, V-matched iterations, bump 3.35σ from mask) | 1 | **B2 FAIL / B3 VOID CONFIRMED / B4 INCOMPLETE** — B2: real diffusion resolved, aniso 1.5251 vs 1.25 bar, clean baseline 1.0046, operator contributes ~0.52. B3: family A 99.68 % + family B 99.56 % (both link families, QUALIFYING population n=4.78M out of the headline lattice N=7.65M, not the 62k sub-sample) land on a pure Fibonacci offset — dominated by the two discovered strides 2584=F(18)/4181=F(19) respectively. B4: downgraded to a DESCRIPTIVE reading over n=8–17 only — n=19 was dropped without pre-authorization, bar not satisfied, stays open | domino.rs gather-design claim REFUTED at this test point (v1's "unblocked" was the same inert-operator artifact that also drove B2's false PASS); `E-ON-A-GOLDEN-LATTICE-LOCALITY-IS-FIBONACCI-MEMBERSHIP-1` strengthened, third dated update; B4's n=19 remains an open follow-up |
| D-W2sA | Golden-vs-grid pairing on real cos-lat metric (zero-ties G1, CV G2) | 1 | **RUN — G1 VOID, G2/G4 FAIL (control degenerate: two identical translated grids are symmetry-uniform, CV ~1e-12 — cannot lose any evenness comparison; diagnosed via smoke test, run as-specified, `E-A-CONTROL-THAT-CANNOT-LOSE-IS-NO-CONTROL-1`)** | honest falsifier for evenness DEFERRED (offset/rotation-varied or spacing-mismatched control); §10.5 properties 1–3 untouched |
| D-W6 | Two-component deconvolution (geo + bow, global lstsq, 38 eqs / 2 params; B3 = stranded stratification via v_rel) | 1 | **RUN COMPLETE — B0 VOID** (single-geo R²=−0.104, worse than the mean; both anti-vacuity controls score ≥ the ceiling — the model has nothing to identify); B1/B2 correctly report VOID per rule; B3 stranded stratum EMPTY (n=0 — a structural consequence of CT-F14's displacement≥250km filter implying `\|v_storm\|≥11.57 m/s`, not a physics finding) | vector-sum model DISCONFIRMED as specified on this sample; CT-F17 gate now moot for this model form — a revised model needs its own W6-shaped test first; `E-THE-DISPLACEMENT-FILTER-ATE-THE-STRANDED-STRATUM-1` |
| D-W2sB | α-window sweep β∈[0.85,1.15] | gated (W2s-a) | Queued | corridor α discriminator |
| D-W7 | Corridor two-regime α field probe | gated (W6) | Queued | §10.3 physics |
| D-CT-F17 | FRESH-sample verdict (1959–1979, N=70 candidates, V-test p<0.05 ∧ R̄≥0.35; independent adversarial spec audit MANDATORY before bars commit) | gated (W6 + audit) | Queued | the directional claim's verdict path |

## 2026-08-11 — EV queue re-graded to v2 specs (post-audit; rows below unchanged in STATUS)

All eleven EV rows in the block below still read **Queued** — correctly, none has
run. But their **specifications are now v2**: the 13-agent pre-registration audit
(plan §8) found **0 of 11 v1 specs sound** and every one was rewritten. Cite the
plan's §3 v2 text, never the v1 shape summarized in the row descriptions.
**EV-9 is Wave 0 and unblocked** (no data needed).

## weather-substrate-evaluation-v1 — EV queue (PRE-REGISTERED 2026-08-11)

Plan: `.claude/plans/weather-substrate-evaluation-v1.md` (known-vs-test ledger;
verify/attack-audited before ACTIVE). Waves: 0 = no data · 1 = one fixture
re-fetch · 2 = scale.

| D-id | Deliverable | Wave | Status | Feeds |
|---|---|---|---|---|
| EV-1 | Advection-as-Morton-shift falsifier (wind (dx,dy) tile shift vs persistence, calm-tile silence half) | 1 | Queued | §12.16 [S] regrade |
| EV-2 | Wind-lane encode at FIELD level (nearest-n vs u8-palette-circular vs u16-linear; wrap-corruption can-fire + 90°-sector silence) | 1 | Queued | D-3 |
| EV-3 | Floor-sensitivity sweep [0.1..2.0] K → per-variable flip-points | 1 | Queued | D-1 |
| EV-4 | Saturation-window sweep → sat% vs interior-CI tradeoff curve | 1 | Queued | D-2 |
| EV-5 | U-shaped variables (total_cloud_cover, sea_ice_cover) — the shape rule's OTHER half, two-sided by construction | 1 | Queued | E-TRANSFORM-SHAPE promotion/refutation |
| EV-6 | P1/P2 harness re-expressed on the SHIPPED RollingFloor frame; equivalence gate 0.848/0.820/95.65 + 0.9997/0.999556 to 1e-4 rel | 1 | Queued | D-6 |
| EV-7a | 16k×16k 3DGS top-k scale run (1 048 576 tiles; heel-reject ∉ {0%,100%}) | 2 | Queued | operator-named capability |
| EV-7b | Comma anti-moiré falsifier at tile scale (regular stride MUST alias; comma must not) | 2 | Queued | D-QUANTGATE evidence |
| EV-8 | Jirak effective-n for the P2 correlations (spatial autocorrelation → n_eff) | 1 | Queued | P5 |
| EV-9 | Commit the K-12/K-13 orphan measurements as disable-verified helix tests | 0 | Queued | honesty-split closure |
| EV-10 | Second timestep + season for P1 ([H]→promotion or timestep-conditional regrade) | 1 | Queued | K-9 robustness |

## oracle-funnel-probe v1 — PROBE-ORACLE-FUNNEL staged (PRE-REGISTERED 2026-08-05)

Plan: `.claude/plans/oracle-funnel-probe-v1.md`. Consumes OGAR #241/#244
(`validate` W-1, `FnSpec.name` W-2, `FunnelTally` W-4); wishlist delivery
recorded in OGAR handover `2026-08-05-1430-…-to-ogar-loco.md`.

| D-id | Deliverable | Repo | Status | Evidence |
|---|---|---|---|---|
| PROBE-ORACLE-FUNNEL-S0 | 3-arm deterministic funnel probe (R floor / G mid / W ceiling), E1-E4 pre-registered, legend-cost anchor | OGAR (`ogar-loco` example) + plan here | MEASURED — E1-E4 all met (0.5%/2.5%/100%, spread 99.5 pts) | plan §5; OGAR PR #245; `E-THE-LEGEND-IS-NOT-THE-GRAMMAR-1` |
| PROBE-ORACLE-FUNNEL-S1 | LLM arm via rig CompletionModel (D-RLG-1); legend token cost under prompt caching; validity feedback only | lance-graph | GATED (operator word + API) | plan §4 |
| PROBE-GADAMER-BAG | NARS-34 vocabulary survivors scored by Gadamer-projection falsifiers | both | GATED (W-3 mint: operator byte assignments + ResultBehavior) | plan §4 |

## 2026-08-04 — Arm BLW retractions (prepended; the D-BLW rows below are restored to their original text, Status field only updated)

Four errors on one axis, operator-ruled. Recorded here rather than by rewriting
the rows in place (append-only governance; the earlier in-place rewrite was
caught on review and reverted).

- **D-BLW-1 — shape void.** An owner is a **TENANT**, not a shard
  (`CLAUDE.md`: "one mailbox = one kanban board as tenant"; one `MailboxSoA` is
  moved into one `KanbanActor` as sole mutator). Tiling the Bible across 64
  owners fabricated 63 tenants. The shipped test was **deleted** — it was green
  on that fabricated shape. Correct shape: ONE tenant, verses as ROWS, thoughts
  row-level over the owner's slice. `E-AN-OWNER-IS-A-TENANT-NOT-A-SHARD-1`.
- **D-BLW-4 — axis void.** Owner-count is not a scale knob, and the follow-up
  "measure it with 4,096 *lightweight* owners" kept the wrong unit and merely
  made it cheap. Harness deleted. Correct axis: N row-level thought bodies
  within one owner, A2/W2 protocol carried verbatim. Plan §12.3a′.
- **The memory case was measured off the wrong struct.** Canon is
  `NODE_ROW_STRIDE = 512` (const-asserted), so the whole 64k bake is **32 MiB**,
  not 384 MiB — the 6,144 B/row figure is `MailboxSoA`'s hot planes, 12× the
  canonical row. No tiling, no `#[ignore]`, no CI split was ever needed.
  Open question logged as `ISS-MAILBOXSOA-ROW-COST-VS-512B-CANON`.
- **D-BLW-2 / D-BLW-3 designs stand** (§12.3a, §12.3b) and are unaffected by the
  above; their builds are not done.

## kanban-64k-inverted-awareness v1 — parallel thinking + inverted-awareness witness (PLANNED 2026-08-02)

Plan: `.claude/plans/kanban-64k-inverted-awareness-v1.md` (operator anchors a/b; R1-R15 review basis).

| D-id | Deliverable | Repo | Status | Evidence |
|---|---|---|---|---|
| PROBE-IGNITION | The write path DRIVEN: arm by MetaWord write -> discover by board scan -> cast write-on-behalf -> seal -> apply. 64 real MailboxSoA owners, real KJV corpus, 6 cycles, 7 cohorts, 11 gates both halves | lance-graph | **GREEN 2026-08-05** — 2/2 tests; c1 = 24 casts (20 Flow + 4 Block), c5/c6 rest with zero casts and no seal; G9/G10 pin the two OPEN #879 caveats | `tests/probe_ignition.rs`; AGENT_LOG 2026-08-05 |
| MEASURE-64K-AXES | Operator-specified five-axis benchmark: B0 dummy baseline, B1a/B1b ownership+representation split, W0/W1 WAL segment curve (one fdatasync/one version per cycle), T0-T2 temporal phases over 1,048,576 rows, L1a/L1b chunked-layout control, EXP-KIA-A2-64K exploratory concurrency (non-claiming, A2 untouched). One release binary `measure_wal_curve`; four answers, axes never blended | lance-graph | Stage A0 MEASURED (3 of 4 answers; WAL knee NOT REPRODUCIBLE and unclaimed). v3's M-arm and O-arm both **MEASURED 2026-08-05, both NEGATIVE** (pre-registered two-sided, so both are findings): M-arm — digests MATCHED (`68128e3662df105c`), reorder 9.4 ms, downstream −25.8 ms ⇒ **Δtotal +35.2 ms, Morton LOSES**; ordered-chunk fast path 350.9 ms was slower than the generic 339.7 ms. O-arm — **DIVERGED** (`64565f362db2e4a5` ≠ `3e71c2aa7be8e325`) ⇒ the seal's ordering is load-bearing FOR THIS O-B CONSTRUCTION; follow-on question queued as PROBE-SEAL-VS-TEMPORAL. Open measurement defect: `ISS-MARM-T1-4X-A0-GAP` (M-arm T1 320-340 ms vs A0's 78-86 ms — blocks that one cross-run comparison only). A-arm (allocator-vs-architecture decomposition) deferred. v2 rolling-epoch-closure model supersedes v1's execution model (v1 = Stage A0 baseline + instrumentation, lane in build); then A1/A2 rolling+Morton lane; crypto REMOVED from the seal benchmark per operator sanity-check (seal path verified crypto-free in source; encryption = separate later layer, AEADs dep no longer blocking); EXP-KIA-A2-ROLLING-CLOSURE recorded (A2 frozen) | plans measure-64k-axes-v1 + v2 |
| D-IGN-B | Ignition starts the REAL lenses: arming z ∈ {0 unarmed, 1-4 = the four stances, 5 = Fusion (Strict/Aware gap read)} — six ordinals in MetaWord's 6-bit field, no 36-style bridge (Q1 sidestepped); thought bodies = the shipped nars stance machinery via cycle_driver's pluggable seam (D-BLW-1 precedent) + blw_fusion's two-projection read. Can-fire: different lenses over byte-identical rows ⇒ non-identical readouts; silent twin: same lens ⇒ bit-identical; unarmed ⇒ none | lance-graph | **GREEN 2026-08-05** — 1/1 test, L0-L7 + z5-BLOCKED; L1 Kant≠Wittgenstein over byte-identical rows, same-lens bit-identical; Hegel/Nietzsche NON-empty on the text path; z=5 reserved with the printed blocker | plan cycle-driver 12.11; `tests/d_ign_b_lenses.rs` |
| D-BLW-5 | Observer-effect loop: a jc statistic about the cohort fed back into awareness; four pre-registered arms (true/false±/placebo) + the §12.8 bloom criterion as the frozen null instrument. KILL: placebo movement invalidates; T-silence is a reportable null. Payload refined §12.9a: distribution shape × Prozentrang (never the raw scalar); single-measurement law + remeasure guard; doctrine doc `observer-effect-tfpn-doctrine.md` | lance-graph | **PAUSED by operator 2026-08-05** (loop) / **payload half RELAUNCHED by operator 2026-09-05** — `shape₀ × rank₀` DTO + remeasure guard shipped in `contract::shape_rank`, producer `NestedBands::shape_rank` (E-NXG-22); the four arms, bloom criterion and supervisor test file remain untouched — the Opus design lane was stopped mid-run (controlling signal; not relaunched). Banked and committed: the Sonnet API inventory (`exec-runs/d-blw-5-api-inventory-sonnet.md` — BeliefArena admits hand-built statements; jc+run_cycle live in disjoint crates, supervisor+jc dev-dep pre-ruled acceptable; ndarray unreachable supervisor-side). Gate to resume: operator direction | plan cycle-driver 12.9 |
| D-BLW-5b | Observer-effect loop, second instrument: same arms/payload/arena, observable pre-registered on the READER MARGINALS (rate_b and φ floors) instead of κ, because κ is invariant to a saturating reader. KILL: P moves; N moves; CTRL non-idempotent | lance-graph | **Queued 2026-09-05** — follows E-BLW5-FIRST-MEASUREMENT-1; floors to be pinned in a spec BEFORE the run | plan cycle-driver 12.9b |
> **Update 2026-09-05 (D-BLW-5, first measurement):** loop RESUMED by operator ruling ("with the belief arena reader") and MEASURED — `crates/lance-graph-supervisor/tests/d_blw_5_observer.rs`, 40 owners 1:1, all seven pre-registered gates pass with twins; O4/O5 SILENT at the pinned κ floor 0.10; reader B saturates in proportion to injected typicality on T and F− while P/N/CTRL are bit-identical. See E-BLW5-FIRST-MEASUREMENT-1 and plan §12.9b. The PAUSED wording above is superseded by this line.
| PROBE-ARC-TORQUE | Torque of an arc = 2× Heron triangle area from 3 HHTL O(1) distances (magnitude metric-only; chirality via helix_orient Fisher-2z frame codes); Fisher 2z = logit((1+r)/2) as the additive equal-information embedding, hydratable via tanh. Stage B: translator stray/mindset vs source (floor = intra-language variance; Romans 5:12 in-quo/eph-hō as known-answer falsifier). Stage C: author-bias fields on the redactional layer + attribution of non-canonical books (G1-G5 in-canon ground-truth gates first). KILL per stage: F1 radial/tangential non-separation; clamp-rate ceiling; G1-G5 failures | lance-graph | Queued — proposed §12.10, behind PROBE-IGNITION + D-BLW-5 | plan cycle-driver 12.10 |
| D-ACK-CLEANUP | Delete the ack/pump/tick theater entirely + add the visibility surface (operator-directed, context-hot). `kanban_actor.rs` → message-free module: `PhaseCensus` (`&self` fleet census; absorbing DAG-derived; empty ≠ at-rest) + pure `mul_target`/`parse_kanban_step`; `KanbanMsg`/`KanbanActor`/5 RPC drivers/`run_to_absorbing`/`KanbanRouteError` DELETED. Lane E migrated to direct `&mut` owner (supervisor+ractor out of its feature); W2b probe rewritten direct + census-over-real-SoA. Zombie verdict: half yes (lib.rs re-exports + lane E kept it alive; `ack_and_propose` already absent — the ack half lived only in docs). OGAR boundary verified: zero consumers; its ActionHandler ack surface is legitimate membrane protocol. Kanbanstep (`VersionScheduler::on_version`) NOT theater — stays canonical; naming question flagged only | lance-graph | **SHIPPED 2026-08-05** — all gates green (supervisor 9 lib + w2b 3/3 + cycle-driver 4/4; onebrc lane-e 20/20; clippy --no-deps clean; fmt clean) | `E-ACK-THEATER-DELETED-1`; TD-MESSAGE-RESIDUE resolution; `E-PROGRESSION-IS-EXISTENCE-NOT-COMMAND-1` |
| D-HWV-1 / EXP-HOT-WINDOW | The hot version window (operator-directed): publication clock decoupled from persistence clock — every sealed cycle publishes to RAM immediately (`published_head`), durability is a batched background **sync barrier** (`durable_head`, barrier-flush fork: K unsynced Lance commits + ONE fdatasync, so 1 cycle = 1 real DatasetVersion survives everywhere). Vertical batching (time, not owners); Nagle-shaped flush policy (bytes/16-dirty/200ms/pressure/shutdown/durable-only-reader). Five panel-bought invariants H-1..H-5 (checkpoint fencing, torn-tail cleanup, no-veto-after-publish, zero-copy conditions, rung-decided visibility — H-5's original "ack rebase" clause RETRACTED per `E-PROGRESSION-IS-EXISTENCE-NOT-COMMAND-1`: no pump/ack/scheduler; seal → publish → immediately queryable → durability trails; the window is a resident horizon of immutable versions, not a message queue). Version-multiplexing fork REJECTED (temporal.rs has no cycle-within-version coordinate ⇒ intra-version hindsight). P1-P5 pre-registered with named KILLs | lance-graph | **Design banked 2026-08-05, panel-hardened (1 sweep + 1 adversarial refuter; fork inverted by evidence), NOT built** — build lane gated on operator word; P1/P2 comparisons additionally gated on ISS-MARM-T1-4X-A0-GAP + TD-LANCE9 remeasure | plan measure-64k-axes-v4; `E-HOT-WINDOW-DECOUPLES-THE-CLOCKS-1`; v2 cross-note; seal-vs-temporal caveats |
| D-HWV-1a | **Background cycle writer** (`crates/lance-graph-supervisor/src/cycle_writer.rs`): one task owns the WAL sink and runs `seal_cycle` (sort, fold copy, hash, commit) for submitted cycles in order; the loop's `try_submit` only moves the casts. Writer frames each cycle on the previous published head; `wait_durable` = gap-free durable prefix; a failed seal poisons the queue and hands every cast back | lance-graph | **In PR** — MEASURED 64k × 512 B: inline seal 72.2 ms vs `try_submit` 1.9 µs per cycle (no Lance I/O). 5 tests, 3 disable-verified + 2 controls. First built piece of D-HWV-1; RAM publication, batched durability and steps-before-durability OPEN. Entry `entries/2026-09-24-background-cycle-writer-takes-the-seal-off-the-loop.md` |
| PROBE-SEAL-VS-TEMPORAL (3 probes) | The question the O-arm divergence opened: **what does the seal compute that `temporal.rs` does not encode?** Answered from shipped source — cross-owner TOTAL order (temporal's `cast_seq` forbids cross-owner comparison ⇒ partial order) · arrival as an ordering input, durably recorded nowhere else · the per-row coalescing FOLD (`temporal.rs` has no row concept) · cohort + read horizon `CycleFrame{cycle, base_version}`. Three pre-registered probes: **SEAL-TIE-DENSITY** (do cross-owner `stream_position` ties occur? ties ⇒ order partly derives from non-durable arrival), **FOLD-COLLISION-RATE** (do two owners write one row? zero ⇒ the fold is structural-but-unexercised), **ARRIVAL-ASCENDING-CONTROL** (the can-stay-silent twin — digests must MATCH when arrival is owner-ascending; divergence there ⇒ the four-item account is incomplete) | lance-graph | Queued — doctrine + probe queue landed, none run. Standing position: temporal.rs = authoritative TEMPORAL model, seal = authoritative ORDERING model, the gap = an explicit research question | `.claude/knowledge/seal-vs-temporal-ordering-information.md`; `E-SEAL-AND-TEMPORAL-ARE-DIFFERENT-OBJECTS-1`; plan measure-64k-axes-v3 |
| D-KIA-0 | jc capability map + dichotomous-statistics decision note (phi/KR-20/kappa naming; Spearman dropped at view 2) | lance-graph | Queued | plan W0 |
| D-KIA-A1 | ⊘ RESCOPED 2026-08-04 (E-ACTOR-IS-NOT-THE-PHASE-PATH-1): #879 is the complete phase-progression path; KanbanActor has no assigned architectural responsibility (legacy compatibility code). SHIPPED: held-owner reschedule/wake. OPEN: run_cycle drained-writer retry guard; missing-owner counter in cognitive_pass | lance-graph | Queued | plan W1 |
| D-KIA-C1b | jc additive-only extension: kappa + McDonald's omega + r-family effect size (R/R-squared, eta-squared = explained variance) + t-test (t/df/p) + a named phi wrapper. Cohen's d explicitly OUT — calculated separately if ever wanted. HARD CONSTRAINT: additive only — pearson/spearman/cronbach_alpha/icc keep their arithmetic, signature and semantics; any diff changing an existing jc statistic is an automatic reject. ONE sanctioned edit: widening reliability.rs private helpers (mean/all_finite/average_ranks/pop_var) to pub(crate) for reuse, visibility only, no body change. C1 audit found phi = pearson-on-binaries (already present in substance) and KR-20 = alpha-on-dichotomous (naming only); kappa absent = the real gap. SHIPPED as crates/jc/src/stats.rs: cohen_kappa, omega_total, phi, multiple_r/multiple_r_squared, eta_squared, t_test_one_sample/paired/welch/student, anova_one_way; 31 new tests (107 lib + 11 doctests green), clippy-clean. Existing-file diff is visibility-only (mean/all_finite -> pub(crate); average_ranks/pop_var NOT widened, unused). Unblocks D3a (overlap MEASUREMENT) — NOT a fusion claim: kappa is chance-corrected agreement under the observed marginals and says nothing about incremental value, so fusion still needs D3b's external criterion per the plan's own C3. Corrective slice (external review): omega sign-erasure + R-squared scale-dependence fixed; BinaryAssociation/kr20 added | lance-graph | Shipped (#887) + corrective slice | plan W0/C1b |
| D-KIA-A2 | parallelism falsifier (protocol pre-registered: median-of-5, >=2x at >=4k owners, +/-10% stay-silent; kill = regrade claim (a)) | lance-graph | Queued | plan W2 |
| D-KIA-B1 | catalog binary-range criterion contract type + generalized catalog-mirror drift guard | lance-graph | Queued | plan W3 |
| D-KIA-C5 | cohort-statistic witness type under the ELEVATED carve-out + held-out anti-circularity gate | lance-graph | Queued | plan W4 |
| D-KIA-D1 | observer/observed as two Locus categories over one arena (cheapest-first) | lance-graph | Queued | plan W5 |
| D-KIA-C2 | Name the dichotomous statistics correctly (Pearson->phi, alpha->KR-20, kappa NOT a renamed ICC, Spearman dropped on binaries). AUDIT RESULT 2026-08-04: the jc reliability battery has exactly 4 consumers (style_table_agreement, rung_divergence_reliability, partof_isa_vs_palette256, l9_loci_real_text) and NONE is dichotomous — style columns, rung levels 1-10, palette/taxonomy distances, i4 loci offsets are all continuous/ordinal, so Pearson/alpha/ICC are correctly named at every existing call site and there is ZERO rename work today. The discipline binds PROSPECTIVELY at the first binary-criteria witness (D3). Surfaced instead: TD-STATS-DEGENERACY-CONTRACT-DIVERGENCE | lance-graph | Audited (no rename work; binds at D3) | plan W0/C2 |
| D-BLW-1 | One 64k KJV SoA + the four-stance lens body wired into cycle_driver's 5.4 pluggable thought seam; Outcome round-trips via emit_bootstrap_intent. Reuses P4a/P4b/P4c falsifiers at KJV scale | lance-graph | Retracted (shape void) — rebuild queued | plan cycle-driver 12 |
| D-BLW-2 | The four stances (Hegel/Nietzsche/Kant/Wittgenstein) as READS over the sealed version, not four bakes. Discrimination twin: pairwise binary_association must show lenses can differ AND can agree; report counts + both marginals, never bare kappa | lance-graph | MEASURED KILL 2026-08-04 (plan §12.7) — instrument writes 3 of 24 loci, 1 shared, so agreement_count is capped at 1 before any verse is read; rebuild queued | plan cycle-driver 12 |
| D-BLW-3 | Horizontverschmelzung as a measured trajectory across the sealed series, under a-priori (single-version filter) and hindsight (version-range cascade) reads. KILL: flat kappa regrades the claim to four independent stance reads — not Gadamer | lance-graph | **SHIPPED + MEASURED 2026-08-04** (`examples/blw_fusion.rs`, re-scoped per design B1 to two rank projections over the tenant): band IN/IN (κ 0.49/0.46); Δκ at V_pin −0.031 = middle ground, no fusion verdict; the 8-horizon table shows the a-priori/hindsight gap CLOSING monotonically (Δκ −0.485→0, Hamming A 152→0) — DROP does not fire; first `DeinterlaceRow` implementor + `deinterlace` caller | plan cycle-driver 12 + §12.8 result |
| D-BLW-4 | 64k concurrent thought bodies at KJV scale. Inherits W2's pre-registered thresholds (median of 5+ runs, 2x at 4096+ owners, 100us bodies). KILL: regrades to 64k-scale SEQUENTIAL sparse cycles | lance-graph | Retracted (axis void) — rescope queued | plan cycle-driver 12 |
| D-KIA-D3a | DESCRIPTIVE binary overlap: contingency counts + BOTH marginals + observed/expected agreement + kappa + phi, via jc::stats::binary_association. Claim ceiling is overlap / disagreement / marginal asymmetry / redundancy-or-complementarity CANDIDATE. No fusion or validity claim | lance-graph | Queued (unblocked) | plan W6 |
| D-KIA-D3b | HELD-OUT fusion falsifier — BLOCKED until an external criterion and a criterion-appropriate scoring rule are chosen. Continuous criterion: pre-registered delta-R-squared = R2(A+B) - max(R2(A),R2(B)). Binary criterion: a proper held-out score, NOT R-squared forced onto it. Reliability is not validity (plan C3) | lance-graph | Blocked (needs external criterion) | plan W6 |

## PROBE-BABEL-STANCES — two Rosetta stones + four-channel phase split (IN PR — slice 2, 2026-07-28)

| D-id | Deliverable | Repo | Status | Evidence |
|---|---|---|---|---|
| PROBE-BABEL-STANCES | Slice 2 rebuild after codex P1 retraction of slice-1's headline (synset-vs-lemma coordinate confusion + en-kjv self-resultant pollution). Two Rosetta stones: the CORPUS stone (three-axis synset×POS×frequency-band convergence grid) + per-lane LANGUAGE stones (private `BeliefArena`, learns within-language `Sim` beliefs while traversing the corpus stone). Four-channel phase attribution (Morphologie/Syntax/Semantik/Pragmatik) replaces pooled divergence: German KNOW diverges on all three live channels, Latin KNOW silent on all three, Czech DIE morphology-only (CHECK row, report-only). Translationese finding: the pragmatic channel is coherent antiphase across every **verified** lane (en-kjv, de-luther1545, la-vulgate, el-lxx) — inherited calque, not independent convergence — with the Czech and Aramaic rows reading the same way but **reported, not claimed** (CHECK rows never gate CI). Tracking census inverts the slice-1 headline: only German lexically tracks the grid's two KNOW coordinates. Valency: English marks the distinction by subcategorization frame, not lexeme. Passion (quale × magnitude × phase) peaks at (German, KNOW) = 0.3130. Two self-caught defects fixed in-flight (MAD=0 degenerate-population branch; quale/confidence conflation on CHECK rows). Honest limitation: the `prefix\|stem` morph carving is typologically blind to agglutinative suffixing (Finnish); spine slot 6 left RESERVED rather than reconstructed. | lance-graph | **IN PR** — `crates/lance-graph-planner/examples/probe_babel_stances.rs` green in CI (`.github/workflows/rust-test.yml` runs both probe examples explicitly, closing the slice-1 P2 finding) | `E-TWO-ROSETTA-STONES-AND-THE-FOUR-CHANNEL-SPLIT-1`; slice-1 entry `E-THE-GRID-COLLAPSES-WHAT-A-LANGUAGE-SPLITS-1` Status amended to RETRACTED; `crates/lance-graph-planner/examples/probe_babel_stances.rs`; task #52 |

## PROBE-EYES-OPENED — the Adam awareness event printed from the KJV bake (SHIPPED 2026-07-28)

| D-id | Deliverable | Repo | Status | Evidence |
|---|---|---|---|---|
| B6-ASPECT-PANEL | Four philosopher stances (Hegel/Nietzsche/Kant/Wittgenstein) as pure reads over the unchanged arena — crystal/Doppelspalt operational; Kant ablation flips the corpus crown (a priori constitutive); Wittgenstein crowns naked (3 games); invariance core stance-independent | lance-graph | **SHIPPED** — fixture asserted, corpus report | `E-FOUR-LIGHTS-ONE-CRYSTAL-1`; task #50 |


| D-id | Deliverable | Repo | Status | Evidence |
|---|---|---|---|---|
| PROBE-EYES-OPENED | Gen 3:7 awareness as printed epistemic structure: B1 reversal blades (blind contradiction ranking → {eat, die} @0.850 + 2 discovered: god→good, they→respect), B2 reflexive rung lift (10 lifts on real Gen 1-4, exactly ONE self-referential = 3:7 knew→naked), B3 causal chain (Impl(naked→afraid) from the text's "because"), B4 Hermeneutik (pass-2 stamp-overlap → CHOICE only → fixed point: NARS supplies the hermeneutic circle's termination proof). Contract: `clause_cues::{is_negation, is_perception_verb}`. | lance-graph | **SHIPPED + MEASURED** — fixture asserts green in CI; real-corpus blind run recorded | `E-EYES-OPENED-PRINTS-BLIND-1`; `examples/probe_eyes_opened.rs`; task #48 |

## rosetta-codebook-convergence-v1 — Bible Rosetta SoA + qualia agreement (ACTIVE)

Plan: `.claude/plans/rosetta-codebook-convergence-v1.md` (operator convergence arc, 3 same-day corrections baked). Absorbs W4/W15/W17/W18.

| D-id | Deliverable | Repo | Status | Evidence |
|---|---|---|---|---|
| D-RCC-1 | lanes-to-singleton probe (calibrator) | lance-graph | **v1 RUN** (`build_rosetta_probe.py`; 4 PD lanes kjv/luther1545/elberfelder1905/bkr; census 31,103 union / 31,097 common; swallow+grape receipts incl. LIVE Ps-84 versification-offset + two-lane rescue; en→de split census 48.9% of 3,071 mid-freq words; `tongue→Zunge/Sprache` real sense split) | `E-RCC-1-FOUR-LANES-ONE-KEY-1`; report in local `out/` |
| D-RCC-2 | Rosetta SoA shape (contract) | lance-graph | Queued | plan §2 |
| D-RCC-3 | corpus-derived word alignment | lance-graph | **In flight** (`build_alignment.py`; PMI v0 proven inside D-RCC-1; also the successor to the failed monolingual closed-class detector — labels TRANSFER through alignment) | plan §2 |
| D-RCC-4 | qualia-agreement vector (POS-routed) | lance-graph | Queued — un-gates W11 | plan §2 |
| D-RCC-5 | CLAM/WordNet probe + CHAODA lane-anomaly read | lance-graph | Queued (taxonomic arm runnable now) | plan §2 |
| D-RCC-6 | cross-lane constraint propagation to fixpoint | lance-graph | Queued | plan §2 |
| D-RCC-7 | Czech lane | lance-graph | **Data landed** (bkr lane fetched + in census) | plan §2 |
| D-RCC-9 | **Greek SOURCE lane (new)** | lance-graph | **Shipped** — Tischendorf 8th ed., stated `Public Domain`; TR + WH are both CC BY-NC-SA (the age-implies-PD assumption is false). 27 books / 7,895 verses; 62 KJV verses `TextAbsent`. Unblocks *source outranks translation*. | `E-PD-GREEK-LANE-ACQUIRED-TISCHENDORF-1`; `fetch_greek_lane.py` |
| D-RCC-8 | Rosetta package Release | lance-graph | Licence blocker §4.4 **DISCHARGED** (PD Greek acquired); remaining: per-treebank re-verify, Kralická edition provenance, versification map source | plan §4 |

## dialectic-engine-v1 — the reasoning cathedral (ACTIVE)

Plan: `.claude/plans/dialectic-engine-v1.md` (six operator pillars + S1-S12 synthesis). V0-V1 SHIPPED; V2-V5 queued.

| D-id | Deliverable | Repo | Status | Evidence |
|---|---|---|---|---|
| D-DIA-V0 | Belief arena falsifying slice (triple-keyed + in-place stamped revision + copula-gated transitivity) | lance-graph | Shipped (all 4 registered gates green first run) | `deepnsm-v2/src/belief.rs`; 90 tests + clippy clean; `E-DIALECTIC-ENGINE-SYNTHESIS-1` |
| D-DIA-V1 | The five tactics (RCR/TR/ASC/CAS/CR) over the Belief arena + throttles + ReasoningGap | lance-graph | Shipped (PR #816; lance-graph-planner `nars/{belief,tactics}` over `TruthValue`; 17 nars + 233 planner tests) | plan §3, §4 |
| D-DIA-V2-A | insight/mush S10 detector + size-preserving null falsifier | lance-graph | Shipped (PR #819 merged; `nars/insight.rs`; null falsifier caught + fixed 2 formula confounds — `E-S10-COHERENCE-CLOSURE-DENSITY-1`) | plan §1 S10, §4 |
| D-DIA-V2-B | The loop: bias→recipe tactic-LUT, byte-lane council, texture window | lance-graph | **bias→tactic LUT SHIPPED** (`E-DIA-V2-B-BIAS-TACTIC-LUT-1`; `nars/tactic_select.rs` `tactic_for_bias`/`TacticChoice` reusing `contract::sensorium::GraphBias`; confusion-matrix falsifier `examples/tactic_select_confusion.rs` — G1 5/5 diagonal, G2 3/3 structural discrimination, G3 beats constant policy; honest split: RCR/TR/CAS structural, ASC/CR normative; 4 unit + 28 nars tests, clippy clean). Byte-lane i8 council + texture window still queued. | plan §1 S8, §4 |
| D-DIA-V3 | Dissolution → field rung-elevation (the cathedral floors) + Staunen↔Wisdom flow accounting | lance-graph | **V3-A + V3-B + V3-C SHIPPED (the S11 loop is CLOSED).** V3-A detector (`E-DIA-V3-A-DISSOLUTION-DETECTOR-1`; `nars/dissolution.rs`, S10 mirror on `insight::Snapshot`; null PASS). V3-B response (`E-DIA-V3-B-FIELD-ELEVATION-1`; `nars/elevation.rs` `elevate_field` — mass-induction mints abstract parents over shared-predicate clusters, HHTL grows upward; falsifier proves the PAYOFF = one parent-fact propagates to all k children via closure, and the honest guard = nothing minted on structureless noise; 3 tests). V3-C `regulate_cycle` (`nars/regulate.rs`) composes detect_dissolution→should_elevate→elevate_field into one active-inference cycle (`E-DIA-V3-C-REGULATION-LOOP-1`; elevation TRIGGERED by measurement not chosen; 3 tests — dissolving→elevates, crystallizing→no-op, loop bounded across cycles). **S9 epiphany attractors SHIPPED** (`E-DIA-S9-EPIPHANY-ATTRACTOR-RATE-1`; `nars/epiphany.rs` `rank_epiphany_attractors` — rank basins by density not count, E-DOOMSCROLL 3rd confirmation; 3 tests, rate-vs-count divergence falsifier). V3 fully shipped. | plan §0 pillars 3-5, §1 S11, §4 |
| D-DIA-V4 | Foveated HHTL-trie field-search (addressing-first ladder; field search = total-function floor). Rung 1 = `PROBE-CODEBOOK-44` (16-way hierarchical codebook), rung 2 = foveated morton-comma descent, rung 3 = `PremultipliedOver` blasgraph `mxv` floor. Kuzu factorized-processing alignment. | lance-graph + bgz17 | Rung 1 MECHANISM-GREEN + REAL-DATA ρ RUN (`E-PROBE-CODEBOOK-44-MECHANISM-1`: `bgz17::build_hierarchical`, prefix==ancestry purity 1.0 vs flat 0.16; real-data ρ on jina-v3 = hierarchy fidelity-neutral (structure-is-free confirmed), but anchor-close blocked by the Base17 17-dim fold ceiling ρ=0.26 — `TD-BASE17-FOLD-CEILING-SINGLE-WORD`, NOT the codebook; M1 not fully closed). **Rungs 2-3 + M26 SHIPPED** (`E-DIA-V4-FIELD-SEARCH-LOOP-1`, 4-agent Sonnet fleet, Opus-gated): rung 2 `foveated_descend` (8× prune + full recall at fovea_k=2), rung 3 `premultiplied_over` commutative composite (bgz17 palette, not blasgraph), M26 `Belief⟷SpoFacet` lossless byte round-trip. #4 CV-sweep refined `TD-BASE17-FOLD-CEILING`. Architecture `E-FOVEATED-HHTL-TRIE-FIELD-SEARCH-1` | plan §4, S1 |
| D-DIA-V5 | Reach-out felt integration (dull shadow vs insight) + qualia ablation falsifier | lance-graph | **V5-A SHIPPED** (`E-DIA-V5-A-FELT-INTEGRATION-1`; `nars/reach_out.rs` `reach_out_integrate`/`FeltOutcome` — the §3.6 middle-term-click criterion as a structural test: fetched bridge quarantined at prior 0.1, NewInsight iff ≥1 derivation composed vs DullShadow; 4 tests incl. size-matched + quarantine-cap). Remaining V5: the S12 qualia-ablation FIELD-scale falsifier. | plan §3.6, S12 |

## scientific-kg-substrate-v1 — crawl → OCR → terms → reason → MUL (scoping)

Plan: `.claude/plans/scientific-kg-substrate-v1.md`. PROPOSED scoping; outward-facing crawl (D-SCI-3) BLOCKED on §4 decisions. D-SCI-1 buildable on a further "Go".

| D-id | Title | Repo | Status | Evidence |
|---|---|---|---|---|
| D-SCI-INSIGHT | Main-insight surface — "the paper speaks and thinks for itself" (no-LLM, emergent, auditable) | lance-graph | **SHIPPED — two surfaces.** (1) `basin_resonance::rank_basins` (`E-SCI-INSIGHT-BASIN-RESONANCE-CLICK-1`, the operator reframe) — the honest single measure: `resonance = staunen × wisdom` per basin, coherence-vs-evidence kinds from one measure; 5 tests incl. E-BASIN-WIDTH null + E-DOOMSCROLL rate-not-count. (2) `insights::extract_main_insights` (`E-SCI-INSIGHT-PAPER-SPEAKS-FOR-ITSELF-1`, the typed catalog) — CoreTheme(S9) + Conclusion(ladder) + Bridge; #832's two Codex-P2s (empty-premise ladder, unbounded bridge strength) corrected in follow-up. Real-paper leg = D-SCI-1. Validation = the Kant/Schopenhauer/Hegel/Precht connective-tissue oracle. | plan; the insight-surfacing half |
| D-SCI-1 | Term/entity extraction — the gate (inverse of the colorblind finding); feeds D-SCI-INSIGHT. Corpus (operator): public-domain Gutenberg text OR ephemeral single-arXiv-paper via tesseract/spider (never committed). | lance-graph | **In progress — RELATION-EXTRACTION + ARCHETYPE-CONSUMER + FSM-FEEDER slices shipped.** (1) `examples/insight_relation_read.rs` (`E-SCI-1-RELATION-EXTRACTION-FINDS-THE-CENTRE-1`, #841): sparse typed `Inh` skeleton instead of dense ±window, closing the #836/#837 articulation loop. (2) `grammar/verb_lexicon.rs` + `examples/insight_archetype_read.rs` (`E-SCI-1-VERB-TABLE-ARCHETYPE-CONSUMER-AND-FSM-FEEDER-1`): extraction now READS the 144-cell `verb_table` archetype (verb→family→TEKAMOLO slot; causal→Kausal, grounding→Lokal, discriminative falsifier asserts) — the operator's "consume verb_table, not hand-roll" requirement. (3) `deepnsm-v2/fsm.rs` `Pos::Rel`: the movement feeder-tag (single-level relative clause preserves the matrix subject), feeding the ±8 antecedent pointer. (4) `examples/insight_spo_tekamolo_read.rs` (`E-SCI-1-SPO-TEKAMOLO-QUALIA-EXTRACTION-1`): the FULL-RECORD extractor — one clause → S·P·O (predicate typed via `read_verb`, consuming slice 2's archetype) + Temporal·Kausal·Modal·Lokal packed into a real `TekamoloFacet` (#839, byte-for-byte round-trip) + the canonical 17D qualia vector into value tenant #1 via `from_f32_17d` + the Familienaufstellung gestalt read over the constellation's mean felt vector; incl. the `verb_lexicon` `-ied→-y` core-gap fix (carried/carries). Honest next rung (still Queued): term/entity NP extraction + real verb-argument structure + corpus-tune the starter priors + cue lexicons. (5) `examples/insight_coca_read.rs` + `examples/data/coca/` (`E-SCI-1-COCA-GROUNDED-EXTRACTION-1`): the corpus-grounded extractor — PoS/lemma/transitivity/NP-compound/Lokal all from REAL COCA data (master lexicon + ngrams.info samples), verb family still from the #842 archetype; incl. two Codex #843 P2 fixes (copula-as-content, -ly overmatch). | plan; 5 slices shipped |
| D-SCI-2 | OCR ingest via the tesseract-rs doc.v1 seam | lance-graph + tesseract-rs | Queued | plan |
| D-SCI-3 | The crawl (spider-rs) — OUTWARD-FACING | lance-graph | Blocked | plan §4 (scope + robots + fork coords) |
| D-SCI-4a | `curiosity_mul` + qualia texture gestalt — the MUL exploration-gateway wire | lance-graph-contract | Shipped | `exploration.rs` + 12 tests (G-CM-1..5 + wonder-invariance); adversarially verified; `E-MUL-EXPLORATION-GATEWAY-1` |
| D-SCI-4b | Held-out frontier-ordering probe (curiosity_mul beats MUL-blind) + adjacent thinking | lance-graph | Queued | plan; corpus probe, later |

## self-reasoning-substrate-v1 — the derivation DAG as the pointer fabric one level up

Plan: `.claude/plans/self-reasoning-substrate-v1.md`. D-SRS-1/2/4 SHIPPED (D-SRS-4 CONFIRMED — the graph faithfully recovers its own provenance + confidence trajectory); D-SRS-3 SHIPPED as a falsifier that FIRED (conjecture not confirmed — width self-report is a member-count artifact; deterministic sep −0.002 formal KILL after the HashMap-order fix). Plan COMPLETE.

| D-id | Title | Repo | Status | Evidence |
|---|---|---|---|---|
| D-SRS-1 | Derivation-pointer fabric over the 31,327-triple Bible KG | lance-graph | Shipped | `src/reason.rs` + 7 tests + `bible_wave` leg; soundness gate green (100% resolvable, acyclic); `E-SELF-REASONING-FABRIC-1` |
| D-SRS-2 | Shape detector + ancestry radix-trie relocation (reshaped) | lance-graph | Shipped | `src/{shape,ancestry}.rs` + 63 tests; v1 taxonomy self-falsified, v2 measured router green (trie==closure exact, 4.0×); SPOG G-lane; `E-SHAPE-DETECTOR-MEASURED-1` |
| D-SRS-3 | Basin self-codes + uncertainty self-report | lance-graph | Shipped (falsifier fired — conjecture NOT confirmed) | `src/basin.rs` + 72 tests + `bible_wave` leg; raw split-half ρ=0.583 refuted by label-shuffle null (member-count artifact); constant-n sep 0.051 + Bessel real ρ=0.002 ⇒ no semantic signal; `E-BASIN-WIDTH-IS-N-ARTIFACT-1` |
| D-SRS-3b | Evidence-composite uncertainty (operator-corrected: MUL×rung×NARS×freq) + kanbanstep drive | lance-graph | Shipped (kanban drive real; 3 cross-basin gates KILLED — composite=size) | `src/evidence.rs` + 86 tests; `EvidenceBasin::{gate,advance}` → `contract::kanban` (6 Flow/160 Hold/1 Block). G-SRS3b-1 (novelty) sep 0.007; G-SRS3b-2 (open-Q yield) ρ +0.326 but sep −0.013; G-SRS3b-3 (partial ρ|size) −0.077 → composite carries NO cross-basin signal beyond size; validated home = per-basin kanban drive. `E-DOOMSCROLL-VS-RUNG-LADDER-QUERY-1` |
| D-SRS-4 | The self-reference falsifier (provenance + confidence-delta) | lance-graph | Shipped (CONFIRMED — positive) | `src/introspect.rs` + 77 tests + `bible_wave` leg; G-SRS4-1 all 50k derived triples re-compose from premises; G-SRS4-2 windowed NARS confidence read == independent recount (0.500→0.991); `E-SELF-REFERENCE-LOOP-CLOSED-1` |

## literature-probe-ladder-v1 — literature as falsifier: 8 genres → 8 LC artifacts → previously-impossible milestones

Plan: `.claude/plans/literature-probe-ladder-v1.md`. PROPOSED, doc-only — captured pre-compaction (PR #803), no code yet.

| D-id | Title | Repo | Status | Evidence |
|---|---|---|---|---|
| D-LIT-1 | Milton inversion via canonical cross-instances | lance-graph | Queued | plan |
| D-LIT-2 | Christie red-herring vs clue-chain, differential Jirak gate | lance-graph | Queued | plan |
| D-LIT-3 | Synoptic elect_peers source recovery | lance-graph | Queued | plan |
| D-LIT-4 | Derivation fabric over Bible triples — **shares its gate with D-SRS-1** | lance-graph | Queued | plan |

## w3-template-mask-v1 — W3: LC template mask + count-derived pair table (no finetuning)

Plan: `.claude/plans/w3-template-mask-v1.md`. PROPOSED, gated on D-W3M-1 — captured pre-compaction (PR #803), no code yet.

| D-id | Title | Repo | Status | Evidence |
|---|---|---|---|---|
| D-W3M-1 | Count-vs-oracle probe — THE gate | lance-graph | Queued | plan |
| D-W3M-2 | 8 KB LC relation mask + cheap-check-first | lance-graph | Queued | plan |
| D-W3M-3 | StepMask integration | lance-graph | Queued | plan |

## causal-rung-standing-wave-v1 — p64→v3 cognition layer: amortized 2³ ladder + standing-wave awareness

Plan: `.claude/plans/causal-rung-standing-wave-v1.md`. Consumes M20 A1 (shipped) + A2/A3/A5/A6 (queued, auditor+mint gated) + selection #776 + temporal.rs. Probe-first: the probe is the next deliverable, not code; everything CONJECTURE until D-CSW-* report.

| D-id | Title | Repo | Status | Evidence |
|---|---|---|---|---|
| D-WITNESS-FABRIC-1 | Tier-3 make witness tenants real (E-WITNESS-FABRIC-1): elect_peers (quorum/contradiction from window fabric, absolute-event agreement) + resolve_chain (hop budget + temporal.rs escalation) + is_opinion (persisted contradiction) | lance-graph | **In PR** (branch) — `witness_fabric` module, +7 tests → 983 green, clippy clean; algebra FINDING, Aesop-corpus falsifier registered CONJECTURE | `witness_fabric.rs`; E-WITNESS-FABRIC-1 |
| D-DISORDER-GATE-1 | Tier-1 mode router (E-DISORDER-GATE-1): defect-backed NaN groundedness pre-gate + Cynefin mechanical-core classify→elect (saccade/sweep/field-gather/stabilize) + MUL MountStupid veto | lance-graph | **In PR** (branch) — `dispatch_mode` module + `disorder_gate_probe`, 982 tests green, clippy clean, 5 probe gates green | `dispatch_mode.rs`; probe `disorder_gate_probe`; E-DISORDER-GATE-1 |
| D-REC-WIRE-1 | Recipe claim-audit (34 kernels measure on a scalar proxy, not the real organ) → wire the 3 real tenants (A9 CausalWitnessFacet 24 loci + SPO + qualia) into a rung-ordered, NaN-gated causal ladder keyed by NARS inference type | lance-graph | **Shipped** — PR #780 MERGED `8a00988` (operator-gated) — 3 contract modules + 3 probes, 970 tests green, clippy clean, all example gates green | `causal_witness.rs`/`recipe_substrate.rs`/`recipe_dispatch.rs`; probes `recipe_claim_audit`/`loci_recipe_relevance`/`recipe_ladder_over_substrate`; E-RECIPE-SUBSTRATE-WIRING-1 / E-LADDER-UNSHADOWS-SELECTOR-1 |
| D-REC-LOCI-1 | Door C — recipe dispatch gated on the real 24-loci causal-witness organ (closes #780 Axis B on the dispatch path); rung ORDER organ-derived (`loci_rung` = deepest required dimension); Maslow climb CARRIES lower-rung awareness up (anti-rediscovery) + higher thinking PRUNES lower-related | lance-graph | **In PR** (branch, this session) — `recipe_loci` module (11 tests) + `recipe_loci_walk` probe (4 measured gates: selector 7/34, organ 34/34 grounded, carry monotone, prune fires + apex survives), clippy clean | `recipe_loci.rs`; `examples/recipe_loci_walk.rs`; E-RECIPE-LOCI-ORGAN-GATE-1 |
| D-GUARD-1 | The recipe grounding gate is the MULTIPASS MARKOV STANDING WAVE, not a coarse scalar prefilter (operator ruling): `dispatch_guard` composes single-pass BINDING ∧ `witness_fabric::standing_wave_grounded`; scalar `nan_disqualifier` DROPPED (tautological subset). The ±8 is only the REFERENCE HORIZON — a chain that leaves it is `Escalate` (search causality over time / the absolute AriGraph SPO+Leiden basin), NOT coincidental (Romeo & Juliet: a distant cause is still a cause) | lance-graph | **In PR #785** (draft, this session) — `dispatch_guard` module (4 tests) + `standing_wave_grounded`/`WaveGrounding{Causal,Escalate,Unbound}` + `dispatch_guard_redundancy` (4 gates: single-pass blind 34/34, wave flips 34/34 Fires→Escalate) + jc `rung_divergence_reliability` (α 0.504 DISTINCT FACETS); contract green, clippy clean | `dispatch_guard.rs`; `witness_fabric.rs`; `examples/dispatch_guard_redundancy.rs`; `jc/examples/rung_divergence_reliability.rs`; E-MARKOV-STANDING-WAVE-GATE-1 / E-SUDOKU-TISSUE-WEAVE-1 / E-HORIZON-NOT-BOUND-1 |
| D-CSW-0 | Plan doc + O1 decision (canonical ladder masks + per-class facet election) | lance-graph | In PR #777; **O1 DECIDED (operator 2026-07-21: canonical masks)** | plan §2 |
| D-CSW-1 | Standing-wave probe: per-rung persistence over an ordered stream separates causal from coincidental vs single-cycle + p64 3×u8 baseline; escalation cascade prunes at zero separation cost | lance-graph | **v5 SPLIT VERDICT** — CORE standing-wave claim GREEN (auc_wave .997 vs single .878, vs p64-**wave** .500 [M3], vs **reverse .000** [M2 orientation control, +.997]; cascade .997); the SEPARATE §0.5 escalation-ECONOMICS gate 3a **KILLS** (pruned .333 < .40 registered — reported not retuned; the M1 witness correction dropped it from v4's .458) → DEFERRED. v1 fixture-ceiling + v2 mean−std KILLs recorded on the way; **leg 2 (real temporal.rs/Lance versions, wild corpora) NOT RUN** — genuine gap: no labeled real-causal-pair corpus + no real persisted Lance version data. _(CORRECTION E-DCSW1-LEG2-BLOCK-CORRECTION-1: the earlier "needs protoc" reason was WRONG — `lance-graph-planner` has no protoc dep and builds here in 19.78s; protoc is absent but blocks only the full workspace, not the planner. `temporal.rs` IS compilable here; a narrower synthetic-version-stream probe is feasible, flagged for operator.)_ _(v3 historical: .972/.875/.375/.458 — pre M1/M2/M3 fixes.)_ | probe `deepnsm/examples/probe_dcsw1_standing_wave.rs` (v5); E-DCSW1-V5-SPLIT-VERDICT / E-CAUSAL-TISSUE-ALREADY-SHIPS-1 / E-DCSW1-LEG1-GREEN; plan §6.2/§6.5 |
| D-CSW-2 | Basin→causal-edge candidate probe: co-occupancy + rung survival vs basin-only / rung-only ablations | lance-graph | **Contract-level mechanism PASS** — synthetic AND-gate fixture (real `PairPalette`+witness-fabric primitives, deterministic): joint precision@25 = 1.000 vs basin-only 0.520 / rung-only 0.520 (margin +0.480 each, registered pass ≥0.15). Promotes the JOINT-SIGNAL MECHANISM from CONJECTURE to scoped FINDING — NOT the real-corpus D-CSW-2 claim itself, which stays open pending real basins from real data. | probe `lance-graph-contract/examples/probe_dcsw2_basin_rung.rs`; E-DCSW2-CONTRACT-MECHANISM-GREEN-1; plan §6.3 |
| D-CSW-3 | jc reliability: full-width amortized ladder vs CE64 64-bit cram (extends M20 D-AW-5) | lance-graph | Queued (needs A2/A6 lanes + real data) | plan §6 |

## soa-32-tenant-awareness-redundancy-v1 — M20: honest full-width awareness → jc-measured collapse

Plan: `.claude/plans/soa-32-tenant-awareness-redundancy-v1.md`. Advances ENTROPY-MILESTONES M20. Builds the full-width awareness SoA (13→32 tenants) BESIDE CausalEdge64/EW64 (kept for reference), then jc measures the true awareness width. Rides the D-TRI / BoardAggregates batched OGAR mint. NO bytes land before the envelope-auditor verdict.

| D-id | Title | Repo | Status | Evidence |
|---|---|---|---|---|
| D-AW-1 | Assembly plan + `v3-envelope-auditor` layout-delta gate (RESERVE-DON'T-RECLAIM, fit, version-stability, slot-purity) | lance-graph | In progress (plan drafted; auditor running) | plan §2/§4 |
| D-AW-2 | A1 `SpoFacet` — 3 SPO + 3 episodicwitness palette256² (`6×(8:8)` L4); user's base design | lance-graph | Reading primitive SHIPPED (`awareness_facet::SpoFacet`, 6 tests + doctest, reuses #729 rails); byte carve + OGAR value_schema mint (Place 2) still pending | plan §2 A1, §0.5 |
| D-AW-3 | A2–A7 awareness facets (PearlRung/NarsTruth/FreeEnergy/StreamCycle/DirInfer/WitnessLens), derived from CE64/EW64 fields; batched-mint gated | lance-graph | Queued (auditor + mint gated) | plan §2 A2–A7 |
| D-AW-4 | Redundant sibling lanes (2nd representation per construct — Fisher-z i8 / raw-COCA-12bit) to reach ~32; count jc-derived, not pre-committed | lance-graph | Queued | plan §2 |
| D-AW-L9 | L9 `TekamoloWindowBinding` schema (A9 = 24 edge loci of Markov context agreement; rungs occupy zero slots) + real-text probe: validity ante 0.727 / kausal 0.750 (gates green), reliability battery well-posed (per-dim ICC .07–.68, α .448 = distinct facets), v1 noun-only KILL 0.455 → v2 loci-chaining (the register following its own nibbles) | lance-graph | Schema in plan §2.9 (awaiting operator L9 §3-catalogue ratification); probe SHIPPED green | probe `jc/examples/l9_loci_real_text.rs`; E-L9-REAL-TEXT-1 |
| D-AW-5 | jc collapse gate — **EXTENDS D-TRI-2** to the awareness lanes: Cronbach α per construct + pairwise ICC/Spearman → measured awareness width (M20 mechanical gate) | lance-graph | Queued (needs lanes + real data) | plan §3 |

## graphrag-doc-retrieval-soa-integration-v1 — retrieval over AriGraph (expand-in-place, no new crate)

Plan: `.claude/plans/graphrag-doc-retrieval-soa-integration-v1.md` (v1.2). Pure/reversible capabilities land ahead of G0; the D-GR-2 retrieval WIRING is gated on the G0 real-corpus verdict.

| D-id | Title | Repo | Status | Evidence |
|---|---|---|---|---|
| D-GR-1 | `DocGraphQuery` zero-dep contract trait + `ScoredId` (rung→walk dispatch) + D-GR-2 design | lance-graph | Shipped (#716) — `doc_graph.rs`, 9 tests | plan §5 |
| D-GR-3a | `TripletGraph::communities()` multi-level Louvain, deterministic | lance-graph | Shipped (#714) | plan §3b |
| D-GR-3b | PPR (`personalized_pagerank`) + Leiden `refine_connected` + BM25 (`Bm25Index`) — pure capabilities | lance-graph | Shipped (#716) — 13 tests | plan §3b, §5 |
| G0 | P-GRAPH-LOADBEARING harness (vector-only vs vector+PPR+community) | lance-graph | Harness shipped (#716); real-corpus verdict OPEN | plan §5, §6 |
| D-GR-2 | Fuse CAM-PQ+SPO-G+PPR+community into `retrieval.rs` under the #708 RungElevator | lance-graph | Design done (in `doc_graph.rs` module-doc); impl GATED on G0 | plan §5 |
| D-GR-2a | RRF fusion primitive (`reciprocal_rank_fusion`, Cormack 2009) — the fusion algebra D-GR-2 needs; pure, ahead of G0 | lance-graph | Shipped (#724) — `arigraph/rrf.rs`, 9 tests + doctest | plan §5 |
| D-GR-2b | Chained `episodic_search` (AriGraph Eq. 1) — semantic-seeded episodic recall; pure, ahead of G0 | lance-graph | Shipped (#725) — `arigraph/episodic.rs`, 6 tests | plan §5 |
| D-GR-2c | Thesis partition (`theses()` — PersonalAI per-proposition, no-LLM structural heuristic); pure, ahead of G0 | lance-graph | Shipped (#727) — `arigraph/episodic.rs`, 5 tests | plan §5 |
| D-GR-2d | Evidence-chain path structure (`associated_paths` + `render_chain`, StepChain Πsᵤ); pure, ahead of G0 | lance-graph | Shipped — `arigraph/triplet_graph.rs`, 6 tests | plan §5 |
| D-GR-4 | Community summaries (no-LLM DeepNSM; Rig-oracle tail) | lance-graph | Deferred (W3-coupled) | plan §5 |
| D-GR-5 | `ogar-doc` reconstruct/related-docs → `DocGraphQuery` seam | lance-graph + OGAR | Deferred (mint-gated, doc-W4 council) | plan §5 |
| D-GR-6 | Witness-KV separation (DocumentID handle → consumer KV) | lance-graph | Deferred (doc-W4 council) | plan §4a, §5 |
| P-COMMUNITY-BASIN-AGREE (S1) | Empirical probe: Leiden community vs `is_a`-basin agreement, φ via `jc::pearson` (consumes jc science, doesn't extend it) | lance-graph | Harness SHIPPED — φ=1.0 aligned / 0.55 bridged (`robot` = the bridge); real-corpus verdict OPEN, **gates the D-TRI-1 community-id mint** | plan §6, #719 |

## triangle-tenants-gestalt-separation-v1 — triangle tenants, surface separation, chess quarantine

Plan: `.claude/plans/triangle-tenants-gestalt-separation-v1.md`. Design shipped; ALL layout work mint-gated (rides the same batched mint as W2a BoardAggregates + Tasks-SoA task classid + chess classids).

| D-id | Title | Repo | Status | Evidence |
|---|---|---|---|---|
| D-TRI-1 | Triangle tenant spec (Frozen/Learned/Explore, 12 slots x palette256) through envelope-auditor T1-T6, behind the batched mint | lance-graph | **VALUE-TENANT HALF MERGED (#717, main 74d16f92)** — 3 lanes `ValueTenant::{FrozenStyle=10,LearnedStyle=11,ExploreStyle=12}` U8×12 at row_offset 152/164/176; `Full`-only; zero ENVELOPE_LAYOUT_VERSION bump; `NodeRow::{style_lane,set_style_lane,triangle_for}`; auditor LAYOUT-CLEAN; Codex P2 fixed. **classid half = SPEC READY, CORRECTED 2026-07-18** (`dtri1-classid-mint-spec-v1.md`; `E-COGNITIVE-ATOMS-ALREADY-FROZEN`): the **only real concept mint is chess `0x06`**; the proposed "Cognition `0x03` domain" was a rediscovery error (cognitive task types are already frozen atoms in `holograph::dntree` — INFERS=74/DEDUCES=82/INDUCES=83/ABDUCES=84/COUNTERFACTUAL=0x84/syllogize()), byte `0x03` stays reserved. BoardAggregates@188 = value tenant (no classid). Persona = per-consumer opt-in mint (chess-yes / business-no), not this batch. **Gated on the doc-W4 batched-mint council** (never solo); community-id does NOT mint (S1 retracted by #722). One open knob: BoardAggregates width. | plan §1/§2/§2a/§5/§6, `dtri1-classid-mint-spec-v1.md` |
| D-TRI-2 | 12-family vs 12-step reading agreement: jc battery (ICC, Pearson/Spearman, Cronbach alpha) over real shader cycles; collapse only on measured identity | lance-graph | Queued | plan §4, §6 |
| D-TRI-3 | Nail->hammer dispatch probe: object resonance -> atom retrieval vs inverted baseline; no inverted read path exists structurally | lance-graph | Queued | plan §3, §6 |
| D-TRI-4 | Chess<->thinking transfer measurement (validity + reliability) — the quarantine-lift gate | lance-graph + stockfish-rs | Queued | plan §5, §6 |
| D-TRI-5 | Emulation != resonance: counterfactual-goalstate emulation vs resonance-only baseline on opponent move prediction (operator correction §2a; builds on D-SF-OPPONENT-1/3) | lance-graph + stockfish-rs | Queued | plan §2a, §6 |
| D-TRI-6 | Pyramid settlement: settle-rung distribution over real shader cycles (base-heavy expected); homeostatic descent verified; elevator threshold jc-calibrated | lance-graph | In PR (P3) — ascent loop WIRED (driver rung→predicate-plane widen; identity-at-base, superset-monotone); settlement probe green; real-cycle distribution + jc threshold calibration still open | plan §3a, §6 |

## epiphany-integration-2026-07-04-v3 — membranes, parity, unified ruff phases

Plan: `.claude/plans/epiphany-integration-2026-07-04-v3.md`. Full 13-agent review pipeline complete; execution queued behind D1→A1. Cross-repo (ruff/OGAR/lance-graph); consumer-side baton homes per BH-1/2/6.

| D-id | Title | Repo | Status | Evidence |
|---|---|---|---|---|
| D-EPI-D1 | Broadcast entry: lane claims ruff work + plan announce | lance-graph | Queued | plan §2 Group D |
| D-EPI-A1 | NEW ruff branch off origin/main@HEAD (never re-point shared name — BH-4) | ruff | Queued | plan §2 A1 |
| D-EPI-D2 | Minimal ruff board file w/ plan pointer + A2b/A7 gate markers | ruff | Queued | plan §2 D2 (the consumer-side baton home) |
| D-EPI-A2a | Predicate registry freeze (derived count 62; prose cites test) | ruff | Queued | S5: assert exists at triple.rs |
| D-EPI-A2b | Opacity invariant into IR record (4-crate cascade) | ruff | Blocked (B1 council verdict) | plan §4 edge |
| D-EPI-A3 | C# golden fixture (Python #40 + Ruby already emit inherits_from) | ruff | Queued | S5-D3 |
| D-EPI-A4 | Reassembler generalization (FEATURE: per-predicate inverse logic) | ruff | Queued (own PR) | cascade-impact rescope |
| D-EPI-A5 | Cross-language convergence gate (tests E-CONVERGENCE-GATE-FIRST-1 [CONJ]) | ruff | Queued | greenfield (S5) |
| D-EPI-A6 | Mint→ndjson seam + registry-version stamp | ruff | Queued | iron-rule I-LEGACY consequence |
| D-EPI-A7 | Falsifier-fence CI + genericize surviving medcare:* fixtures | ruff | Blocked (Q-A7) | BH-5 |
| D-EPI-B1 | Council filing: 2 parents + 14 rows | lance-graph | Queued | plan §1 |
| D-EPI-B2 | v3 census forward-ref convention + W6-AriGraph pointer | lance-graph (V3-owned) | Queued (broadcast-first, 7-day fallback) | BH-3 |
| D-EPI-B3 | tenants.md registry columns (10 shipped + BoardAggregates PENDING-GATED) | lance-graph (V3-owned) | Queued (broadcast-first, 7-day fallback) | S1-D1/S2-D1 |
| D-EPI-B4 | E-V3-RIG-ARM amendment (mounts-on; shell/organs) | lance-graph | Queued | S2-D2 trim |
| D-EPI-C1 | OGAR falsifier-fence non-negotiable bullet | OGAR | Queued | S3 insertion point |
| D-EPI-C2 | OGAR Türsteher-carry bullet (§1.6, cites capstone) | OGAR | Queued | S3 insertion point |

## deepnsm-v3-convergence-v1 — DeepNSM is the encoder that fills reserved tenants

Plan: `.claude/plans/deepnsm-v3-convergence-v1.md` (`E-V3-DEEPNSM-IS-THE-ENCODER-NOT-A-MIGRATION-1`). Static convergence PROVEN by #624 P0–P5; the memory layer is the genuinely-unbuilt seam. Extends `v3-convergence-wiring-v1` (wire-don't-invent).

| D-id | Title | Crate(s) | Status | Evidence |
|---|---|---|---|---|
| D-DNV-1 | Gridlake carrier: `GridBatch::as_gridlake_columns` → `ndarray::simd::MultiLaneColumn` (i32 min/max, i64 sum, u64 count); the carrier the COCA `Cell` also rides | onebrc-probe (+ndarray) | Shipped (#641, error-type follow-up #642) | lane-j pulls ndarray; LE roundtrip + unaligned reject + typed GridlakeCarrierError |
| D-DNV-2 | deepnsm `SpoTriple` → `CausalEdge64` S/P/O+freq/conf → `SpoHead`; run `nars_engine.all_projections()` (2³) end-to-end from a real COCA FSM parse | deepnsm + planner + causal-edge (osint probe) | In PR | `p6_real_coca_2cube.rs`: 2 tests green — real-parse S/P/O round-trips the edge carrier (extends P2), and the 2³ ladder holds on a real-derived head (extends P3b); palette is the documented codebook stand-in |
| D-DNV-3 | arm-discovery as the 2nd proposer leg into one SpoStore (shares palette256 oracle) | arm-discovery + deepnsm | Blocked (ARM-JIRAK-FLOOR) | D-ARM-7 Jirak noise floor is the hard prereq |
| D-DNV-4 | Episodic-witness tenant + `basin=family` wake (`witness_tombstone` calcify chain) | contract + arigraph | Blocked (own wave + probe) | no episodic-witness ValueTenant; calcify chain is `todo!()`; basin=family doc-only |

## v3-substrate-integration-v1 — the .claude/v3/ consolidation (W0–W6)

Plan: `.claude/v3/INTEGRATION-PLAN.md` (stub: `.claude/plans/v3-substrate-integration-v1.md`). Adopts (does not re-mint) D-MBX-A6, D-PERT-1, D-CC-*, D-VCW-3/5/7, D-CCF-4.

| D-id | Title | Crate(s) | Status | Evidence |
|---|---|---|---|---|
| D-V3-W0a | `.claude/v3/` tree (README, plan, COMPONENT-MAP, ENTROPY-MILESTONES, MODULE-TABLE, soa_layout/*) | docs | Shipped (this PR) | complete: 7/7 mappers synthesized; MODULE-TABLE = 304/304 files (21/21 census chunks); soa_layout 5/5 docs |
| D-V3-W0b | V3 awareness layer (knowledge docs, v3-* agent cards, /v3 skill, /v3-audit command, CLAUDE.md+BOOT.md entrypoints) | docs | Shipped (this PR) | 4 knowledge docs, 4 cards, skill+command registered |
| D-V3-W1a | SoaEnvelope::mailbox_owner() ownership stamp | lance-graph-contract | Shipped | this branch; 775 contract tests green |
| D-V3-W1b | Ahead-firing batch writer (cast pairing + AHEAD KanbanMove at cast) | planner-adjacent | Shipped (#631, 2026-07-02; row flipped 2026-07-10 hygiene) | W1 STARTED 2026-07-02; WAL-shaped per preflight addendum (M24: cast = intent record) |
| D-V3-W1c | Delegation cache (cast id vs envelope stamp) | batch writer | Shipped (#631, 2026-07-02, collapsed into W1b per M24; row flipped 2026-07-10 hygiene) | W1 STARTED 2026-07-02; collapses into W1b writer (M24) |
| D-V3-W1d | MailboxId minting path (non-zero owners, uniqueness debug_assert) | contract | In progress | W1 STARTED 2026-07-02 |
| D-V3-W1e | Probes: ahead-update ordering + delegation miss | contract/planner | Shipped (#631, 4/4 green; verified live un-ignored 2026-07-10) | W1 STARTED 2026-07-02; probe lands FIRST (probe-first gate) + kill-after-cast replay test (M24) |
| D-V3-W2a | Per-mailbox kanban board as TENANT | contract | Queued (GATED: Addendum-12a — BoardAggregates 10th ValueTenant @152 + T1-T6 + board classid via next BATCHED mint, never solo; deliberately deferred 2026-07-10) | field-isolation matrix mandatory |
| D-V3-W2b | Supervisor wiring: moves via MailboxSoaOwner::advance_phase | lance-graph-supervisor | Shipped (kanban_actor.rs + tests/w2b_real_owner_probe.rs; re-verified 3/3 green 2026-07-10 — row was stale) | plan W2 |
| D-V3-W2c | symbiont SurrealDB-on-kv-lance arm | symbiont | RE-SCOPED (E-ORCHESTRATION-ORGANS-1, 2026-07-10): storage + SurrealQL read-glove + ExecTarget lowering ONLY — never orchestration; kanban-updates-as-KV-transactions dropped | POC = kanban_loop.rs (read glove); resolves the W2c/D-PG-6 dual-row contradiction |
| D-V3-W2d | 550 ms budget hooks via planner elevation/ | lance-graph-planner | In PR (2026-07-10, branch `claude/review-claude-board-files-nhqgx1`) | `elevation::cycle::CycleBudget` (M12 allocator): reads the Libet anchor, advisory `admits` (reprioritize-never-gate), measured consts (66µs/card lane-E, ~0.5µs/step), +5 tests; load-balancer consumption = W2 residue |
| D-V3-W3a | StepMask in contract (sibling of FieldMask) | lance-graph-contract | In PR (2026-07-10, branch `claude/review-claude-board-files-nhqgx1`) | `contract::step_mask::StepMask`, +5 tests (866 lib green), selection-never-control-flow doc'd |
| D-V3-W3b | ElixirTemplate → graph-flow GraphBuilder adapter (ownership inheritance) | rs-graph-llm seam | Queued | plan W3 |
| D-V3-W3c | Rig oracle node + equivalence-gated compile-down | cognitive-compiler + rig | Queued | D-VCW-7 lineage |
| D-V3-W3d | Template catalogue keyed internally (classid keying deferred to P4) | template-runtime | Queued | plan W3 |
| D-V3-W4a | BusDto cast-pairing call sites | cognitive-shader-driver | In PR (2026-07-10, branch `claude/review-claude-board-files-nhqgx1`) | `MailboxSoA::cast_on_behalf` (owner from the CARRIER — mispair unrepresentable) + `BatchWriter::on_behalf_of` audit getter; 3 tests incl. literal BusDto arm; fixed pre-existing standalone `with-planner` E0432 (planner_bridge gated onto its wire transport) |
| D-V3-W4b | L4 learning-loop end-to-end probe (residue → owner-stamped lane → next-cycle template read) | cross-crate | Queued | plan W4 |
| D-V3-W5a | q2 CI re-bakes + body.soa re-release + drop FMA_V3_CLASSID_LEGACY | q2 | Queued | handover continuation §1 |
| D-V3-W5b | cpic contract pull with mereology (kinds → cascade positions) | q2 + contract | Queued | handover F3 |
| D-V3-W5c | Consumer write-on-behalf adoption (bakes annotated bootstrap; new online writes via batch writer) | fleet | Queued | write-on-behalf.md |
| D-V3-W5e | ladybug-rs + smb-office-rs contract pulls | siblings | Queued | never bridges |
| D-V3-W6a | Adoption/corpus scanner (ONE two-metric range-count tool) | lance-graph | In PR (counting logic shipped 9c55646 2026-07-02 — row was stale; runnable examples/adoption_scan.rs added 2026-07-10; Lance-dataset sweep = residue) | E-V3-MARKER-IS-A-MONITOR; note: 0x1000 PERMANENT per E-V3-DUAL-SCHEMA-0x1000-IS-PERMANENT-1 — scanner counts forms, monitor never retires |
| D-V3-W6b | Legacy alias retirement (corpus-proof-gated) | contract + consumers | Blocked (corpus proof) | plan W6 |
| D-V3-W6c | Custom half opens: render + template catalogue dispatch | contract | Blocked (P4 operator checkpoint) | completes F2 styles-as-lenses |

## temporal-markov-and-style-classes-v1 — the ratified 2026-07-10 cognition arc

Plan: `.claude/plans/temporal-markov-and-style-classes-v1.md`. Rulings: E-MARKOV-TEMPORAL-STREAM-1 / E-THINKING-STYLES-ARE-CLASSES-1 / E-ORCHESTRATION-ORGANS-1 / E-ACK-IS-THE-KANBAN-TRIGGER-1.

| D-id | Deliverable | Owner | Status | Notes |
|---|---|---|---|---|
| D-MTS-1 | Markov-as-stream parity probe (temporal version-range vs VSA ±5 braid, DeepNSM corpus) | lance-graph | Queued | gates ALL VSA-path removal; truth-architect reviews |
| D-MTS-2 | L4 palette256² shader fidelity certification (vs 0.96–0.998 anchors; representation engineered first) | cognitive-shader-driver | Queued | certification-officer battery |
| D-MTS-3 | Hierarchical-4⁴ vs flat-256 codebook fidelity (OGAR F11-adjacent) | ndarray/bgz17 | Queued | 2bit×2bit cascade prefix rigor |
| D-MTS-4 | M4 cutover target sharpened: MailboxSoA + temporal stream + palette tenants | driver | Queued | rides M4 parity gate |
| D-MTS-5 | Pythagorean-comma vertical-quorum probe (comma-offset vs aligned pyramid; coprime-walk quantization per D-QUANTGATE; Jirak significance) | shader/ndarray | **Measured GREEN 2026-07-10** | `perturbation-sim/examples/comma_quorum.rs`, all pre-registered gates PASS: comma N_eff 11.00/12 vs strict 1.00 / unit 2.49 / rational 3.92; replay bit-identical any order; fresh level-12 +0.83 witnesses at max\|ρ\|=0.156; 82 KB touched vs ~69 GB dense. Bonus measured boundary: N_eff(comma) = min(L, spectral participation) — run #1 FAIL 3.24 kept in the chronicle. See E-COMMA-QUORUM-MEASURED-1 |
| D-TSC-1 | M9 ThinkingStyle dedup (5+ copies → contract taxonomy) | workspace | **Shipped 2026-07-10** (first 5+3 council run: spec v1→v2→v3 ratified; `contract::style_family::StyleFamily` + `default_runbook()`/`family()`; FIVE divergent tables replaced — E-FIVE-STYLE-TABLES-1; G1 grep = 1 enum + 3 deprecated aliases; 1549 tests green across 4 crates) | UNBLOCKS D-TSC-2..4 + StepMask catalogue (M9 gate); behavior changes documented + G7-pinned |
| D-TSC-1b | D-TSC-1 dedup MEASURED: `jc::reliability` agreement probe over the 3 shipped 12-family param tables (`UNIFIED_STYLES` / thinking-engine `StyleParams` / planner `FieldModulation`) — the D-TRI-2 mint-free cousin | jc example + workspace | **In PR** | `crates/jc/examples/style_table_agreement.rs`; A≡B perfect (M9 confirmed); planner 7-explicit IDENTITY; only the 5 planner `default_modulation` fallbacks drift (Mode A ICC 0.71 AMBIGUOUS) → TD to fill them from canonical; retires numeric half of O5. E-D-TRI-2-MINT-BLOCKED-1 |
| D-TTV-1 | Thinking-related tenants → V3 value-tenant substrate (keep old CausalEdge64 as perturbation baseline) | driver/contract | Queued | E-THINKING-TENANTS-V3-1; envelope-auditor gated; batched mints only |
| D-MTS-6 | Smaller-CausalEdge64 × comma awareness curve vs old-CE64 baseline (find the knee: how many stored bits the comma reconstruction replaces before awareness degrades) | shader/perturbation-sim | **Measured GREEN 2026-07-10** | `perturbation-sim/examples/comma_awareness.rs`, all pre-registered gates PASS: **k\*=1** (2 explicit truth bits/edge vs baseline 16) matches all three awareness proxies; aligned control needs k\*=4; the comma lattice buys ≈3.4 effective bits ≈ log₂(12); replay bit-identical; run-#1 G1 mis-registration diagnosed (max flip margin 1.7e-5 = boundary noise) — see E-COMMA-AWARENESS-MEASURED-1. **D-MTS-6b** (driver-integrated fixture) gates any real CE64 shrink |
| D-TSC-2 | Batched cognition-domain mint in OGAR (+ classify_form reconciliation if 0xFFFF) | OGAR | Queued (blocked by D-TSC-1) | never solo; COUNT_FUSE |
| D-TSC-3 | Style masks + rung set + KausalSpec as class-record properties | contract + OGAR | Queued (blocked by D-TSC-1/2) | dispatch stays MetaWord bits |
| D-TSC-4 | W6c coexistence re-ruling (catalogue shares custom half with PERMANENT 0x1000) | operator | ESCALATED | ruling needed, not assumed |
| D-ORG-1 | BatchWriter::ack_and_propose self-pumping loop + probes | planner | Shipped (2026-07-10, 2 tests green) | E-ACK-IS-THE-KANBAN-TRIGGER-1 |
| D-ORG-2 | W2c re-scope to storage/read-glove | board | Shipped (2026-07-10) | row above updated |

## classid-canon-custom-flip-v1 — the TRIGGERED §2.3 atomic flip

Plan: `.claude/plans/classid-canon-custom-flip-v1.md`. Operator trigger 2026-07-02.

| D-id | Title | Crate(s) | Status | Evidence |
|---|---|---|---|---|
| D-CCF-0 | compose_classid/split_classid/CLASSID_CANON_HIGH + route all sites (zero behavior) | lance-graph-contract | Shipped (fd9bf6b) | plan §3/§4 P0 |
| D-CCF-1 | Flip + mint new-form classids (0x0701_1000 / 0x0A01_1000 / 0x0E01_1000) coexisting | lance-graph-contract | In PR (#628) | gated on P0 probes |
| D-CCF-2 | OGAR#95 hi-u16 app-prefix reconciliation | contract + OGAR | In PR (OGAR #147; prefix = custom half) | plan §2 row / §4 P2 |
| D-CCF-3 | q2 re-mints (osint-bake + cpic via contract pull; dissolves ISS-Q2-CPIC-MIRROR) | q2 (gate WAIVED) | In PR (q2 #71; .soa re-bakes deferred to CI/dev; cpic interim 0x0E01_000N, full contract pull tracked) | plan §4 P3 |
| D-CCF-4 | 0x1000 marker retirement | all | RESCINDED (operator 2026-07-03, E-V3-DUAL-SCHEMA-0x1000-IS-PERMANENT-1: v2/v3 coexist permanently by schema — retirement off the table) | plan §4 P4 (superseded) |
| D-PERT-1 | Rename dto.rs ResonanceDto → PerturbationDto (split, not dedup; deprecated alias; awareness_dto keeps Resonance) | thinking-engine + engine_bridge | Shipped (#630, 2026-07-02; verified in-code 2026-07-10 — row was stale) | E-TWO-RESONANCES-SPLIT |

## v3-convergence-wiring-v1 — wire, don't invent (the seam list)

Plan: `.claude/plans/v3-convergence-wiring-v1.md`. Sonnet-grindwork/Fable-decisions split.

| D-id | Title | Crate(s) | Status | Evidence |
|---|---|---|---|---|
| D-VCW-1a | RungLevel arithmetic + RungElevator (sustained-BLOCK policy over certified mask algebra; converged with escalation::rung_delta) | lance-graph-contract | **Shipped** | 755 lib tests green incl. 6 new; clippy clean |
| D-VCW-1b | Driver wiring: elevator through cycle loop, ctx.rung proxy retired, wire/grpc from_u8 dedup | cognitive-shader-driver | **Shipped** | driver 100/100 green (2 new tests: sustained-BLOCK elevation across dispatches + rung load-bearing in tactic selection); driver-persistent RwLock elevator, base-change reset |
| D-VCW-2 | P6 wave-convergence probe (wave dist == certified palette read) | lance-graph core (arigraph) | **Shipped** | markov_soa 6/6 green (2 new P6 tests) |
| D-VCW-3 | P7 render probe (bitmask → askama; fields == masked tenants) | q2 (**gate WAIVED 2026-07-02**) | Queued (unblocked) | spec ready (plan §3) |
| D-VCW-4 | One-row registry + read-mode parity fuse | contract (+OGAR Phase B) | Queued | plan §4; Phase B operator-gated |
| D-VCW-5 | cascade3 nibble-ancestry falsifier | q2 (**gate WAIVED 2026-07-02**) | Queued (unblocked) | ISS-Q2-CASCADE3-NIBBLE-ANCESTRY |
| D-VCW-6 | Rule 7: negative-existence claims need exhaustive-search declaration | knowledge doc | **Shipped** | autoattended-multiagent-pattern.md §5 Rule 7 |
| D-VCW-7 | rig/rs-graph-llm FailureTicket loop | rs-graph-llm (sibling) | Deferred | plan §6; probe-first when opened |

## cognitive-compilation-v1 — Elixir-template stack (LLM teaches, Lance-Graph runs)

Plan: `.claude/plans/cognitive-compilation-v1.md`. The new idea is the
Elixir-shaped template; the rest of the loop reuses existing organs.

| D-id | Title | Crate(s) | Status | Evidence |
|---|---|---|---|---|
| D-CC-RUNTIME-1 | elixir-template: representation + parser + `source_ranking_v1` slice | elixir-template | **Scaffolded** | 6 tests green (parse, version split, custom atom, round-trip, 7-step slice + guardrail); clippy clean |
| D-CC-RUNTIME-2 | template-runtime: deterministic OGAR-action dispatch (reflex executor) | template-runtime | **Scaffolded** | 4 tests green (threaded dispatch, unknown-action, empty, unimplemented-bubbles); action bodies deferred |
| D-CC-EQUIV-1 | template-equivalence: replay grading | template-equivalence | **Scaffolded** | 4 tests green (Exact, RankOrder-within-tolerance, new-claim-fail, confidence-drift-fail); Semantic deferred |
| D-CC-COMPILER-1 | cognitive-compiler: trace→template synthesis surface | cognitive-compiler | **Scaffolded** | 3 tests green (NotImplemented contract, non-Execution reject, unsourced-claim reject); synthesis = first probe |
| D-CC-RIG-1 | rig-surrealdb pointed at AdaWorldAPI kv-lance fork | rig (sibling) | Queued | additive Cargo wiring |
| D-CC-RUBICON-1 | graph-flow Task for templates (isolated, cherry-pickable) | rs-graph-llm (sibling) | Queued | local copy + branch push as recovery paths |
| D-CC-OGAR-1 | OGAR canonical classes for the loop | OGAR ogar-ontology/ogar-from-elixir | **Exists** | reused, not rebuilt |
| D-CC-INDEX/REVIEW/PROMOTE/LEDGER/FENCE | basin match / reviewers / PR automation / provenance / ownership fence | planner / agents / surreal kv-lance / ractor | **Exists or DEFERRED** | not this PR |

---

## symbiont-golden-image-harness — the living all-in-one substrate binary + the first runtime edges

The golden image (`crates/symbiont`, workspace-`exclude`d): the full Ada stack in ONE binary, then real cross-crate edges onto the canonical SoA. Plan: `crates/symbiont/INTEGRATION_PLAN.md` (PR #555, merged `37cc21b2`).

| D-id | Title | Crate(s) | Status | Evidence |
|---|---|---|---|---|
| D0 | Golden image compiles+links (lockstep lance-7) | symbiont | **Shipped** | git-deps build `CARGO_EXIT=0`, unified `lance 7.0.0 / lancedb 0.30.0 / df 53.1 / arrow 58`, binary runs |
| D1 | Grid→NodeRow bridge — each bus = 1 SoA board, f64 → `Energy` tenant | symbiont/bridge.rs | **Shipped** | 2 probes green; 64 buses→64 NodeRows, perturbation in the Energy(f32) tenant, all finite |
| E2 | Parallel SoA sweep at scale (16k boards = 8 MiB, zero-copy) | symbiont/bridge.rs | **Shipped** | `run_scale_demo(16384)` → 8 MiB, all 16384 Energy tenants finite |
| D3-AMX | Domino POC — 16-board AMX 16×16 BF16 Morton-tile cascade + NaN-projection | symbiont/domino.rs | **Shipped** | 3/3 tests green; 256 boards × 16 AMX-16×16 batches × 3-stage BF16 Morton-tile Domino cascade, NaN-clean via the projection surface. Polyfill-only (`ndarray::simd::bf16_tile_gemm_16x16` re-export `05bfea7a` jirak; `f32_to_bf16_batch_rne`; only `morton4` consumer-side). **Ran AVX-512 fallback** — AMX genuinely OFF on this guest (functional probe `/tmp/amxcheck`: XCR0 tile bits 17/18 = 0, `arch_prctl(158)` XTILEDATA = **-95 -EOPNOTSUPP** kernel refuses; CPUID also masked). NOT merely CPUID-masked → cannot be enabled here; a forced byte-encoded TDPBF16PS would fault. AMX dispatch correct + arch_prctl-158 gotcha-safe; fires `[AMX TDPBF16PS]` on an AMX-granted guest. |
| D2 | Kanban loop — pure-SoA slice (version-tick → `NextPhaseScheduler` → `try_advance_phase`) | symbiont/kanban_loop.rs | **Shipped (slice)** | 2/2 tests green; `SymbiontBoard` impls `MailboxSoaView`+`MailboxSoaOwner` over the `Vec<NodeRow>`, a `u32` tick stands in for the Lance subscription; drove `Planning→CognitiveWork[BF16 Domino sweep]→Evaluation→Commit`, Libet anchor on the Σ-crossing, halted absorbing in 3 cycles, NaN-clean. Reuses the COMPLETE contract kanban surface (`KanbanColumn`/`KanbanMove`/`NextPhaseScheduler`/`MailboxSoa{View,Owner}`) — zero new types. **ractor = ownership guarantee** (no messages, no tokio; E-CE64-MB-4 / #477 "nothing transmitted between mailboxes") — already embodied by `SymbiontBoard`'s single `&mut` owner, NOT a deferred message actor. **Trigger is SYNCHRONOUS — the writer fires it:** `VersionScheduler::on_version(&view, DatasetVersion(u64), exec)` is a sync pure function; a batch writer knows the version it committed and fires the kanban update inline (`on_version`→`try_advance_phase`, no async). `surreal_container/tests/scheduler_seam.rs` drives the whole Rubicon arc with plain `#[test]` feeding `DatasetVersion(i)`; `cognitive-shader-driver` `MailboxSoA` test 11 runs the same in-RAM loop (`mailbox_soa.rs:700` "no surreal / ractor message bus needed"). This loop's `u32` tick IS that pattern. Async is ONLY the Lance write I/O + the SUBSCRIPTION variant `LanceVersionScheduler::drive_once` (async because it READS a version it didn't write; shipped, 5 tokio tests). Only `surreal_container::read_via_kv_lance` is a stub. |
| E1 | Spain-grid acceptance gate (real fixture, NaN-free, clippy+machete clean) | symbiont | Queued | the north star — first N *real* nodes on the SoA in parallel |
| BT | Battle-test plan (probes A1–E3, gated behind singleton-BindSpace→SoA) | workspace | **Shipped (doc)** | `crates/symbiont/BATTLE_TEST_PLAN.md`; A1 partial-green + D1 green; A2–E3 specced |

---

## entropy-ladder-spo-rung-v1 — Staunen↔Wisdom entropy coordinate unifies SPO rungs + NARS reliability (R1 shipped; R2–R6 roadmap)

Plan path: `.claude/plans/entropy-ladder-spo-rung-v1.md`. Foundation: `ndarray::hpc::{reliability, edge_codec, entropy_ladder}`. Selector: `lance-graph-contract::EdgeCodecFlavor`.

| D-id | Title | Crate(s) / repo | Risk | Status | PR / Evidence |
|---|---|---|---|---|---|
| D-EL-1 | Entropy-ladder foundation (reliability + edge_codec + entropy_ladder + EdgeCodecFlavor + bgz17 fix) | ndarray + lance-graph-contract + bgz17 | LOW | **In PR** | `d3b608f`,`83be7c3`,`920671d`,`6d48ced`; ρ=−0.78; ICC 0.97–0.99 |
| D-EL-2 | `entropy_class` → CausalEdge64 spare bits [63:61] | `causal-edge` | MED | **Queued** | version-gated + field-isolation (I-LEGACY-API-FEATURE-GATED) |
| D-EL-3 | CAM-PQ AMX centroid assignment (GEMM + 2×2/4×4 grid) | `ndarray` | MED | **Queued** | bit-exact + GMAC/s probe |
| D-EL-4 | HHTL+helix basin attraction | `lance-graph` + `helix` | MED | **Probe queued** | +15% recall vs HHTL-alone gate |
| D-EL-5 | Markov SPO rung-ladder → episodic context | `deepnsm` / `lance-graph` | MED | **Probe queued** | prune-without-recall-loss gate |
| D-EL-6 | Energy axis / particle↔wave | `lance-graph` MailboxSoA | MED | **Blocked** | gated on Mailbox-SoA map |
| D-EL-COCA | Superposition 2/3 pruning (cluster-identity layer) | `deepnsm` | HIGH | **Design** | I-VSA-IDENTITIES design-gate |

---

## singleton-to-snapshot-nudge-v1 — every shared-mutable singleton → per-owner MailboxSoA + Arc-swap snapshot (7 deliverables; codebooks left as-is)

Plan path: `.claude/plans/singleton-to-snapshot-nudge-v1.md`. Companions: `bindspace-singleton-to-mailbox-soa-v1` (BindSpace dissolution), `cycle-coherent-soa-snapshot-v1` (snapshot mechanism). Debt: TD-UNBUNDLE-FROM-1.

| D-id | Title | Crate(s) / repo | Risk | Status | PR / Evidence |
|---|---|---|---|---|---|
| D-SNGL-1 | Workspace-wide singleton census (codebook vs shared-mutable) | docs/architecture | LOW | **Queued** | audit only; gates classification |
| D-SNGL-2 | Classification gate — "mutated-after-init?" decision procedure | docs/architecture | LOW | **Queued** | gates on D-SNGL-1 |
| D-SNGL-3 | `AttentionMatrix.gestalt` correctness (raw-sum+count or rebuild) | `lance-graph-planner::cache::kv_bundle` | MED | **In progress** | `unbundle_from` deprecated this session (branch `claude/stoic-turing-M0Eiq`); full fix pending |
| D-SNGL-4 | `ndarray/crates/burn` ATTENTION_CACHE / LINEAR_CACHE audit | `ndarray` | LOW | **Queued** | classify JIT-cache vs runtime-belief |
| D-SNGL-5 | `SnapshotProvider` adoption checklist per nudged crate | workspace | LOW | **Queued** | gates on D-SOA-SNAP-1/2 |
| D-SNGL-6 | No-cross-cycle-lag falsification per nudged crate | workspace | MED | **Queued** | reuses D-SOA-SNAP-5 shape |
| D-SNGL-7 | Board hygiene + E-SINGLETON-IS-CODEBOOK-OR-SOA | `.claude/board` | LOW | **In progress** | this entry + INTEGRATION_PLANS prepend |

---

## cesium-osm-substrate-v1 — OpenStreetMap as 6th Cesium ingest source class (7 deliverables; substrate-reuse with splat-native)

Plan path: `.claude/plans/cesium-osm-substrate-v1.md`. Parent: `3DGS-ArcGIS-Cesium-ingestion-plan.md` (structural). Sibling: `splat-native-ultrasound-v1.md` (Gaussian3D carrier reuse). OGAR coordination 2026-06-05 locked Q1/Q2/Q3 rulings. OGAR-side docs PR (DOMAIN-INSTANCES §2.6 + RDF-OWL-ALIGNMENT §10 Phase 2c) queued behind this PR.

| D-id | Title | Crate(s) / repo | ~LOC | Risk | Sprint | Status | PR / Evidence |
|---|---|---|---|---|---|---|---|
| D-OSM-1 | `crates/cesium/src/osm_pbf.rs` stub (mirrors `arcgis_pbf.rs` shape; OsmNode/OsmWay/OsmRelation/OsmPbfBlock + OSM-XYZ → TMS Y-flip helper; no osmpbf dep yet) | `ndarray` | 400 | LOW | P1 sprint 1 | **Queued** | foundation; gates nothing upstream |
| D-OSM-2 | osmpbf v0.4 consumer + Arrow RecordBatch emitter → Lance datasets `osm_nodes` / `osm_ways` / `osm_relations` (tags as Q1 v1 fallback `List<Struct<key,value>>`; qk_tms_path per Q2) | `lance-graph` | 600 | MED | P1 sprint 1-2 | **Queued** | gates on D-OSM-1 |
| D-OSM-3 | OSM tag → SPO triple lift (`(Way#123, ogar:hasTag, "building=yes")`); **OGAR-crossing contract** that `ogar-from-osm-pbf` Phase 2c consumes | `lance-graph-ontology` | 200 | LOW | P2 sprint 3 | **Queued** | gates on D-OSM-2 + OGAR readiness signal |
| D-OSM-4 | `ndarray::simd::dem::batched_sample_height` W1c primitive (bilinear interp; all three backends AVX-512/NEON/scalar) | `ndarray` | 300 | MED | P2 sprint 3 | **Queued** | foundation; sibling to D-SPLAT-2 |
| D-OSM-5 | Geospatial splat-fit: OSM footprint × DEM → extruded `Gaussian3D` batch (consumes D-SPLAT-1 carrier + D-SPLAT-3 SoA verbatim — substrate-reuse payoff) | new `crates/splat-fit-geo` OR `splat-fit` `geo` feature | 800 | MED-HIGH | P3 sprint 4-5 | **Queued** | gates on D-OSM-1 + D-OSM-2 + D-OSM-4 + D-SPLAT-1 + D-SPLAT-3 |
| D-OSM-6 | `cesium-3dtiles-writer` crate — b3dm/cmpt/tileset.json emitter (**the genuine Rust gap; first-of-its-kind**); MVP scope, gltf-crate-based | `ndarray` (new `crates/cesium-3dtiles-writer` or `writer` feature on existing `cesium` crate) | 500 | HIGH | P3 sprint 4-5 | **Queued** | gates on D-OSM-5 + D-SPLAT-3 |
| D-OSM-7 | Nominatim sidecar HTTP adapter (UX-edge optional; geocoding/reverse-geocoding via reqwest); response → D-OSM-2 primary path | `lance-graph` or new `crates/nominatim-client` | 150 | LOW | P4 sprint 6+ (optional; ship on UX-edge demand only) | **Queued** | independent path |

---

## splat-native-ultrasound-v1 — CPU-only Gaussian-splat ultrasound SaMD (14 deliverables across ndarray/lance-graph/MedCare-rs/OGAR + new standalone crates)

Plan path: `.claude/plans/splat-native-ultrasound-v1.md`. Companions: ndarray `.claude/plans/splat-native-ultrasound-simd-substrate-v1.md`; OGAR `docs/SPLAT-NATIVE-CUSTOMER.md`; MedCare-rs `.claude/handovers/2026-06-05-splat-native-medcare-hipaa-wire.md`. Customer of OGAR PR #30 §6 FMA bones-rendering litmus + ADR-022 SaMD audit-controls evidence base.

| D-id | Title | Crate(s) / repo | ~LOC | Risk | Sprint | Status | PR / Evidence |
|---|---|---|---|---|---|---|---|
| D-SPLAT-1 | `Gaussian3D` carrier (`mu`/`sigma_packed`/`amplitude`/`opacity`/`sh[16]`/`frame_idx`/`class_id`; 80 B/row) | `lance-graph-contract::splat` | 120 | LOW | P1 sprint 1-2 | **Queued** | gates on `MailboxSoAHeader` (D-MBX-10) or own feature flag |
| D-SPLAT-2 | `ndarray::simd::splat` batch ops — `batched_cholesky_3x3` / `batched_mahalanobis` / `batched_opacity_blend` / `batched_sh_eval_l3` / `batched_se3_transform`; all three backends (AVX-512/NEON/scalar) | `ndarray::src/simd_splat.rs` | 600 | MED | P1 sprint 1-2 | **Queued** | foundation; none |
| D-SPLAT-3 | `SplatBatch<N>` SoA carrier (per-column slices for SIMD sweep; inherits MailboxSoAHeader versioning) | `lance-graph-contract::splat` | 150 | LOW | P1 sprint 1-2 | **Queued** | gates on D-SPLAT-1 |
| D-SPLAT-4 | SH-aware palette extension in `crates/bgz17` (256×256×2B compose table; SH-basis-id per centroid) | `bgz17::sh_palette` | 250 | MED | P3 sprint 4-5 | **Queued** | gates on D-SPLAT-1 |
| D-SPLAT-5 | Splat-to-splat registration math — Σ-sandwich Mahalanobis ICP + SE(3) Levenberg-Marquardt | `lance-graph::splat::registration` | 400 | HIGH | P4 sprint 6-7 | **Queued** | gates on D-SPLAT-2 + D-SPLAT-3 |
| D-SPLAT-6 | `crates/splat-fit` engine — RF/IQ → beamformed → local-maxima → PSF estimate → SH projection → emit Gaussian3D batch | `crates/splat-fit` (new standalone, 0-dep, ndarray-hpc feature) | 1500 | HIGH | P2 sprint 3 | **Queued** | gates on D-SPLAT-1 + D-SPLAT-2 + OQ-SPLAT-3 |
| D-SPLAT-7 | Splat actors — `SplatFitActor`/`PoseAccumulatorActor`/`RegistrationActor`, each owns one `MailboxSoA<Gaussian3D>`; consumes bardioc #17 Rubicon kanban verbatim | `crates/splat-actors` (or `ractor_actors`) | 500 | MED | P3 sprint 4-5 | **Queued** | gates on D-SPLAT-3 + D-SPLAT-6 + bardioc #17 (shipped) |
| D-SPLAT-8 | FMA atlas hydrator — TTL → `fma_class.lance` + `fma_relation.lance` + `fma_atlas_splat.lance` (~150M Gaussians full body) | `lance-graph-ontology` + `crates/fma-hydrator` | 800 | HIGH | P4 sprint 7-8 | **Queued** | gates on OGAR PR #30 Phase 8 + D-SPLAT-3 + ndarray PR #189 (shipped) |
| D-SPLAT-9 | `fma_blueprint::style_recipe` D-Atom catalogue (AnatomicalRegion, OrganSystem, Innervation, Vasculature, Joint, Muscle, Bone, OrganParenchyma, Tract); mirrors PR #433 Odoo pattern | `lance-graph-ontology::fma_blueprint` | 400 | LOW | P4 sprint 7-8 | **Queued** | gates on D-SPLAT-8 |
| D-SPLAT-10 | `memory.ultrasound_frame.lance` + `memory.ultrasound_splat.lance` datasets via `soa_mapping.rs`; new `SensitivityReason::UltrasoundRawPHI`/`UltrasoundAnonymized` variants in `column_mask_bridge` | MedCare-rs `crates/medcare-analytics` | 250 | MED | P5 sprint 9-10 | **Queued** | gates on D-SPLAT-3 + MedCare PR #162 (shipped) |
| D-SPLAT-11 | `commit_event` audit chain for splat ingest via `LanceMembrane::commit_event` (callcenter PR #467, sole-writer membrane); `KnowableFromStore::register("ogit-medcare/ultrasound_ingest", Some(ddl_hint))` | MedCare-rs `crates/medcare-analytics` | 100 | LOW | P5 sprint 9-10 | **Queued** | gates on D-SPLAT-10 + PR #467 (shipped) + OGAR #25/#31 (shipped) |
| D-SPLAT-12 | AR splat renderer — HoloLens OpenXR (clinical AR target) + Cesium ion + Three.js (browser fallback) + headless PNG (regression); CPU does math, GPU only paints | `crates/splat-render` (new) | 1200 | HIGH | P6 sprint 11-13 | **Queued** | gates on D-SPLAT-2 + D-SPLAT-3 + D-SPLAT-5 |
| D-SPLAT-13 | IMU/POSE 4D accumulator — VIO against splat features at IMU rate (~200 Hz); splat-corrected pose at frame rate (~30 Hz); Planning-column readiness at t = −550ms | `splat-actors::PoseAccumulatorActor` | 200 | MED | P3 sprint 4-5 | **Queued** | gates on D-SPLAT-7 |
| D-SPLAT-14 | SaMD documentation track — research-tool → clinical-study → Class IIa (IEC 62366 / IEC 80001 / ISO 14971 / MDR Annex VIII Rule 11). ADR-022 firewall IS the audit-controls evidence base | `q2`/`quarto` or `docs/` | 600 | LOW | P7 sprint 14+ (parallel through P4-P6) | **Queued** | gates on none architecturally; v1/v2/v3 phased |

---

# Status Board — Cross-Deliverable View

> Deliverable-level status across all active integration plans.
> **Status** and **PR / Evidence** columns are the only mutable
> fields — title, plan-version, and scope are immutable.
>
> For plan-level status see `INTEGRATION_PLANS.md`.
> For per-PR decision history see `PR_ARC_INVENTORY.md`.
> For current contract inventory see `LATEST_STATE.md`.

---

## D-HELIX-1 — `crates/helix` golden-spiral Place/Residue codec (zero-dep + optional ndarray-hpc)

**Status:** Shipped (branch `claude/gallant-rubin-Y9pQd`; **61 unit + 6 doctests green** on the default zero-dep build AND under `--features ndarray-hpc`; clippy -D warnings + fmt clean). New standalone crate (empty `[workspace]`, root `exclude`) realising the user's `KNOWLEDGE.md`: `HemispherePoint` (√u equal-area placement) → `CurveRuler` (stride-4-over-17) → `Similarity` (Fisher-Z/arctanh) → `RollingFloor` (256-palette; occupancy-drift + version stamp) → `ResidueEdge` (3-byte endpoint pair) + `DistanceLut` (metric-safe 256×256 L1; `distance_adaptive` vs non-metric `distance_heuristic`) + `prove()` (2-D discrepancy companion to `jc::weyl`). Optional `ndarray-hpc` = batch Fisher-Z via `simd_ln_f32`. ~80% clean-room overlap with CERTIFIED primitives (E-HELIX-OVERLAP / TD-HELIX-OVERLAP-1); consolidation path in `KNOWLEDGE.md`. Process: autoattended — 5 research agents + 4 parallel Sonnet leaf workers + central consolidation. Next (owed): fidelity-vs-ground-truth probe (naive-u8 floor gate ≥0.9980 Pearson, CONJECTURE). **Update (post-#460):** ndarray is now a MANDATORY non-optional **git** dep (codex P2 + directive "ndarray is mandatory for lance-graph"); `simd.rs` always uses `ndarray::simd`; `ndarray-hpc` feature removed. 63 unit + 6 doctests green; clippy/fmt clean. See E-HELIX-NDARRAY-MANDATORY.

## D-A3 — I4x32/I4x64 signed-i4 CAM codec (carrier `pack`/`unpack` + the 256-bit wide carrier)

**Status:** Shipped (branch `claude/jolly-cori-clnf9`; contract lib **562 green**, offline). `I4x32::pack`/`unpack` (two's-complement signed-i4 nibble; even→low/odd→high; saturate `[−8,7]`; sign-agnostic) + new `I4x64` (256-bit / 64 signed dims) + private `sext4`. The carrier is a deterministic 32×/64× **CAM address** + sparse-intensity "smell" — NOT a similarity vector (no vector search, no float; the `{instance,reference}` dual REJECTED, "64" = 64 poles). 33 atoms → dims 0..32. Resolved the 3 stale BLOCKED notes. Plan `.claude/plans/a3-carrier-v1.md` (5-research + 3-brutal sandwich). Next: A4 (CAM-address resolver + `is_signed` + `AtomLane`/`LaneMask` newtypes).

## D-EW64-2 — EpisodicEdges64 MRU promote (Hebbian hot-tier "stronger immediate edges")

| D-id | deliverable | status | PR / evidence |
|---|---|---|---|
| D-EW64-2 | `EpisodicEdges64::{promote, strongest}` — MRU slot-order = strength; fire→slot 0, evict coldest (`E-EW64-STRENGTH-IS-CE64-PLASTICITY`) | In PR (claude/jolly-cori-clnf9) | contract lib 533 green (+5); default clippy clean |

## Status Legend

| Status | Meaning |
|---|---|
| **Shipped** | Merged to main. PR column cites the merge commit. |
| **In PR** | PR open, under review. Not yet merged. |
| **In progress** | Active branch, code in flight, not yet PR. |
| **Queued** | Next up; spec is clear; work not started. |
| **Backlog** | Future; still in scope but not yet queued for a phase. |
| **Deferred** | Explicitly parked. Rationale recorded. Will be revisited. |
| **Abandoned** | Removed from scope. Rationale recorded. Will not be revisited. |

Rules:
- New rows APPEND (at the bottom of the relevant section).
- Status field is the ONLY field that gets edited in place.
- When a deliverable ships, record the PR number — never delete the
  row.
- When a deliverable is superseded by a different design, keep the
  row with Status = Abandoned and cite the replacement.

---

## normalized-entity-holy-grail-v1 — typed unified normalization + Op chain

Stage 1 contract surface scaffold. Typed consumer pipeline grammar that
unifies OGIT/OWL/DOLCE/Odoo inheritance + cognitive shader + JIT +
MailboxSoA into one surface. Plan path:
`.claude/plans/normalized-entity-holy-grail-v1.md`.

### Stage 1 deliverables (D-NEH-1a..g)

| D-id | Title | Status | PR / Evidence |
|---|---|---|---|
| **D-NEH-1a** | `cognition::{NormalizedEntity, stages, Op, OpKind, MailboxRow, Output}` typed surface | **In PR** | Branch `claude/normalized-entity-holy-grail-v1` |
| **D-NEH-1b** | `transaction::{Interactive, Bulk, Periodisch, Context, OgitCtx/OwlCtx/DolceCtx/FibuCtx}` context shapes | **In PR** | Branch `claude/normalized-entity-holy-grail-v1` |
| **D-NEH-1c** | 5-verb advancement methods on `NormalizedEntity<S>` | **In PR** | Branch `claude/normalized-entity-holy-grail-v1` |
| **D-NEH-1d** | `CascadeKind` + `TraversalMode` + `CascadeWalker` trait | **In PR** | Branch `claude/normalized-entity-holy-grail-v1` |
| **D-NEH-1e** | Compile-fail tests + 7 positive typestate tests | **In PR** | Branch `claude/normalized-entity-holy-grail-v1` |
| **D-NEH-1f** | Crate doc + example chain + `docs/COGNITION_HOLY_GRAIL.md` | **In PR** | Branch `claude/normalized-entity-holy-grail-v1` |
| **D-NEH-1g** | Board hygiene (AGENT_LOG + STATUS_BOARD) | **In PR** | Branch `claude/normalized-entity-holy-grail-v1` |

### Stage 2..7 deliverables (future plans)

| D-id | Title | Status |
|---|---|---|
| D-NEH-2a..z | ~50 Op kernel bodies + shader dispatch wiring | **Backlog** |
| D-NEH-3a..c | Consumer DSL macros (medcare/woa/smb) | **Backlog** |
| D-NEH-4a..b | Stream + GenServer integration | **Backlog** |
| D-NEH-5 | Jahresabrechnung kernel + fiscal-close JIT | **Backlog** |
| D-NEH-6 | palantir-foundry parity audit | **Backlog** |
| D-NEH-7 | elixir-OTP parity audit | **Backlog** |

---

## codec-sweep-via-lab-infra-v1 — JIT-first codec sweep

Active integration plan. 7 Phase 0 deliverables (D0.1–D0.7) + Phases
1–5 queued. One upfront Wire-surface rebuild; every candidate
afterwards is a JIT kernel, not a rebuild. Plan path:
`.claude/plans/codec-sweep-via-lab-infra-v1.md`.

### CI Gate — JC Substrate Proof

| D-id | Title | Status | PR / Evidence |
|---|---|---|---|
| CI-JC | `.github/workflows/jc-proof.yml` — runs prove_it on every PR touching `crates/jc/` or `cam.rs` | **In PR** | 5-min timeout, exits 0 = substrate sound |

### Phase 0 — API hardening (partial in PR #225; remainder queued)

| D-id | Title | Status | PR / Evidence |
|---|---|---|---|
| D0.1 | Extend `WireCalibrate` + `WireTensorView` (64-byte-aligned decode, object-oriented methods) | **Shipped** | #227 — 55/55 tests passing |
| D0.2 | `WireTokenAgreement` endpoint stub — I11 cert gate (Phase 0 surface, Phase 2 harness) | **In PR** | branch — `WireTokenAgreement` + `WireTokenAgreementResult` + `WireBaseline` DTOs + 3 round-trip tests. Stub handler returns `stub:true` / `backend:"stub"` until D2.1–D2.3 wire real decode-and-compare. |
| D0.3 | `WireSweep` streaming endpoint + Lance append stub | **In PR** | branch — `WireSweepGrid` + `cardinality()` + `enumerate()` → `Vec<WireCodecParams>` + `WireMeasure` enum + `WireSweepRequest` / `WireSweepResult` / `WireSweepResponse` DTOs + 5 tests. Streaming handler + Lance writer defer to Phase 3 D3.1. |
| D0.4 | Surface freeze (commit + rebuild) | **Ready** | D0.1–D0.7 all Shipped / In PR; freeze fires on merge of this PR. |
| D0.5 | `auto_detect.rs` — `ModelFingerprint` from `config.json` | **In PR** | branch — `auto_detect::{detect, ModelFingerprint, DetectError}` + HF config.json parser + per-architecture lane/distance heuristics (llama/qwen3/bert/modernbert/xlm-roberta/generic) + 8 tests. CODING_PRACTICES gap 1 remediated. |
| D0.6 | `CodecParamsBuilder` fluent API | **Shipped** | #225 — `contract::cam` +290 LOC of codec-params types, 14 tests (CODING_PRACTICES gap 3) |
| D0.7 | Precision-ladder validation (OPQ↔BF16x32, Hadamard pow2, overfit guard) | **Shipped** | #225 — `CodecParamsError` at `.build()` BEFORE JIT compile |

### Phase 1 — JIT codec kernels

| D-id | Title | Status | PR / Evidence |
|---|---|---|---|
| D1.1 | `CodecKernelCache` — structural cache layer (generic over handle) | **In PR** | branch — `CodecKernelCache<H>` + `StubKernel` + `get_or_compile` / `try_get_or_compile` with RwLock concurrent-safe double-check + compile/hit/ratio counters + 9 tests. Scaffold ships NOW; D1.1b Cranelift IR emission follows. |
| D1.1b | Adapter: `CodecKernelEngine` wrapping `ndarray::hpc::jitson_cranelift::JitEngine` with two-phase BUILD/RUN lifecycle (Arc-freeze). CodecParams → CodecScanParams adapter + codec-specific IR emission in jitson_cranelift/scan_jit analog | **Queued** | target ~250 LOC; `JitEngine` already ships (`/home/user/ndarray/src/hpc/jitson_cranelift/engine.rs`); the work is the CodecParams adapter + codec-specific JITSON template |
| D1.2 | Rotation primitives: Identity / Hadamard / OPQ as `RotationKernel` impls | **In PR** | branch — `RotationKernel` trait (Send+Sync+Debug, object-safe) + `IdentityRotation` (no-op) + `HadamardRotation` (real Sylvester butterfly, O(N log N) in-place, norm²-scaling verified) + `OpqRotationStub` (matrix-blob-id placeholder for D1.1b) + `build(&Rotation, dim)` factory + `RotationError` typed errors + 15 tests. Hadamard stays at Tier-3 F32x16 (add/sub, not matmul → no AMX benefit per Rule C). |
| D1.3 | Residual PQ via decode-kernel composition | **In PR** | branch — `DecodeKernel` trait (Send+Sync+Debug, object-safe, encode/decode/signature/bytes_per_row/dim/backend) + `StubDecodeKernel` (byte-exact round-trip for testing) + `ResidualComposer` (base + residual with subtract/add; nests recursively for depth >1) + `DecodeError` typed errors + 9 tests. Scope clarified: hydration/calibration path, NOT cascade inference (cascade uses `p64_bridge::CognitiveShader` per `cognitive-shader-architecture.md` line 582). |

### Phase 2 — Token-agreement harness (I11 cert gate) — Queued

| D-id | Title | Status | PR / Evidence |
|---|---|---|---|
| D2.1 | Token-agreement harness scaffold (reference model stub + top-k comparator + stub result) | **In PR** | branch — `ReferenceModel::{load, stub}` + `TokenAgreementError` + `TopKAgreement::{compare, top1_rate, top5_rate, meets_cert_gate, aggregate}` + `TokenAgreementHarness::{measure_stub, measure_full}` + 13 tests. Real safetensors load + decode loop defer to D2.2. |
| D2.2 | Decode-and-compare loop (top-k, per-layer MSE) | **Queued** | target ~220 LOC |
| D2.3 | Handler wiring for `/v1/shader/token-agreement` | **In PR** | branch — `token_agreement_handler` routes `WireTokenAgreement` → TryFrom(CodecParams) at ingress (precision-ladder + overfit guard fire here) → `ReferenceModel::load` or stub fallback on nonexistent paths → `TokenAgreementHarness::measure_stub()` → `WireTokenAgreementResult { stub:true }`. Route added: `POST /v1/shader/token-agreement`. Phase 0 Wire + Phase 2 harness now round-trip end-to-end. |

### Phase 3 — Sweep driver + Lance logger — Queued

| D-id | Title | Status | PR / Evidence |
|---|---|---|---|
| D3.1 | Server-side sweep handler + Lance fragment append | **In PR** | branch — `sweep_handler` batch mode: enumerates `WireSweepGrid::enumerate()`, validates each via TryFrom(CodecParams) at ingress, returns `WireSweepResponse { results: [WireSweepResult { kernel_hash, stub:true }], cardinality, elapsed_ms }`. SSE streaming + real calibrate/token-agreement per point deferred to D3.1b. Route: `POST /v1/shader/sweep`. |
| D3.2 | Client-side driver + config files | **In PR** | branch — 3 starter YAML configs (`configs/codec/{00_pr220_baseline, 10_wider_codebook, 12_hadamard_pre_rotation}.yaml`), `scripts/codec_sweep.sh` curl wrapper, `configs/codec/README.md`, YAML-shape spec-drift guard test. 118/118 tests pass. |

### Phase 4 — Frontier analysis — Queued

| D-id | Title | Status | PR / Evidence |
|---|---|---|---|
| D4.1 | DataFusion SQL over `sweep_results` Lance | **Queued** | target ~80 LOC |
| D4.2 | Pareto frontier notebook | **Queued** | target ~120 LOC |

### Phase 5 — Graduation — Fires per-candidate

| D-id | Title | Status | PR / Evidence |
|---|---|---|---|
| D5  | Graduation to canonical `OrchestrationBridge` (per winner) | **Queued** | target ~120 LOC per graduation; gate: ICC ≥ 0.99 held-out + token-agreement top1 ≥ 0.99 |

---

## elegant-herding-rocket-v1 — Phase-structured

Active integration plan, 12 deliverables D0 + D2–D11 (D1 dropped
early — CausalityFlow extension deferred). Plan path:
`.claude/plans/elegant-herding-rocket-v1.md`.

### Phase 1 — Shipped (PR #210, merged 2026-04-19)

| D-id | Title | Status | PR / Evidence |
|---|---|---|---|
| D0  | grammar-landscape.md + linguistic-epiphanies + fractal-codec knowledge docs | **Shipped** | #210 — 3 docs, 1151 LOC |
| D4  | ContextChain reasoning ops (coherence / replay / disambiguate / WeightingKernel) | **Shipped** | #210 — 396 LOC, 8 tests |
| D6  | Role-key catalogue with contiguous `[start:stop]` slice addressing | **Shipped** | #210 — 404 LOC, 7 tests |

### Phase 2 — Queued

| D-id | Title | Status | PR / Evidence |
|---|---|---|---|
| D2  | DeepNSM emits `FailureTicket` on low coverage (wiring step 4) | **Queued** | — |
| D3  | Grammar Triangle wired into DeepNSM via `triangle_bridge.rs` | **Queued** | — |
| D5  | Markov ±5 bundler + Trajectory + content_fp (wiring steps 1-3) | **Shipped** | PR #243 — `content_fp.rs` (98 LOC, 5 tests), `markov_bundle.rs` (250 LOC, 8 tests), `trajectory.rs` (298 LOC, 4 tests). 63 deepnsm tests pass. |
| D7  | Thinking styles + free-energy + RoleKey-as-operator | **Shipped** | PR #243 — `thinking_styles.rs` (490 LOC, 12 tests), `free_energy.rs` (347 LOC, 7 tests), `role_keys.rs` bind/unbind/recovery_margin (295 LOC added, 14 tests). 175 contract tests pass. |

### Phase 3 — Queued

| D-id | Title | Status | PR / Evidence |
|---|---|---|---|
| D8  | Story-context bridge: AriGraph commit + global_context + contradiction (wiring steps 5-6) | **Queued** | — |
| D10 | Forward-validation harness (Animal Farm: chapter-10 > chapter-1 accuracy = AGI test) | **Queued** | — |

### Phase 4 — Backlog

| D-id | Title | Status | PR / Evidence |
|---|---|---|---|
| D9  | ONNX story-arc export + ArcPressure / ArcDerivative awareness hook | **Backlog** | — |
| D11 | Bundle-perturb emergence interface (transformer-free generative stack) | **Backlog** | — |

### Dropped / Deferred from the plan itself

| D-id | Title | Status | Notes |
|---|---|---|---|
| D1  | CausalityFlow 3→9 slot extension (modal/local/instrument + beneficiary/goal/source) | **Deferred** | User decision; follow-up PR after Phase 2 |

---

## Infrastructure / governance (not in elegant-herding-rocket)

Workspace-level bootstrap work. Tracked here rather than PR_ARC
because it's process, not architecture.

| Item | Status | PR / Evidence |
|---|---|---|
| CLAUDE.md §Session Start — three mandatory reads | **Shipped** | #211 |
| CLAUDE.md §A2A Orchestration — two layers (runtime + session) | **Shipped** | #211 |
| CLAUDE.md §Model Policy — grindwork vs accumulation + never Haiku | **Shipped** | #211 |
| CLAUDE.md §GitHub Access Policy — zipball-for-reads | **Shipped** | #211 |
| `.claude/BOOT.md` session entry + prior-art links | **Shipped** | #211 |
| `.claude/agents/BOOT.md` orchestration spec (renamed from README) | **Shipped** | #211 |
| `.claude/agents/README.md` function inventory | **Shipped** | #211 |
| `.claude/board/LATEST_STATE.md` current-state snapshot | **Shipped** | #211 |
| `.claude/board/PR_ARC_INVENTORY.md` append-only decision arc | **Shipped** | #211 |
| `.claude/board/INTEGRATION_PLANS.md` versioned plan index | **Shipped** | #211 |
| `.claude/board/STATUS_BOARD.md` this file | **Shipped** | #211 |
| `.claude/settings.json` team-shared governance (ask/deny + hooks) | **Shipped** | #211 |
| `.claude/hooks/session-start.sh` + `post-compact.sh` | **Shipped** | #211 |
| `.claude/skills/cca2a/` pattern-explanation skill | **Shipped** | #211 |
| `.claude/plans/elegant-herding-rocket-v1.md` plan in workspace | **Shipped** | #211 |

## Infrastructure — queued

| Item | Status | Notes |
|---|---|---|
| `.claude/rules/` with `paths:` frontmatter | **Backlog** | Audit rec 2; replace / complement `READ BY:` headers with path-scoped loading |
| Skill `context: fork` + `agent:` field | **Backlog** | Audit rec 4; read-only isolation for search-only skill variants |
| Auto memory (`~/.claude/projects/<proj>/memory/`) | **Backlog** | Audit rec; unstructured addition to curated LATEST_STATE |

---

## Cross-cutting research threads (orthogonal to grammar work)

Separate research thread — not entangled with grammar/crystal/A2A.
Tracked here so it doesn't get lost.

| Item | Status | Notes |
|---|---|---|
| Named-Entity pre-pass (NER) — biggest OSINT blocker | **Deferred** | Dedicated PR after Phase 2 |
| FP_WORDS = 160 migration (currently 157) | **Deferred** | Needs coordinated ndarray change |
| Crystal4K 41:1 persistence compression | **Deferred** | ladybug-rs owns it; would port later |
| 200–500 YAML TEKAMOLO templates per language | **Deferred** | Training pipeline; future |
| Cross-linguistic active parsers (EN+FI+RU+TR) | **Deferred** | Role keys exist; parsers later |
| Fractal-descriptor leaf codec (MFDFA on Hadamard) | **Research** | `.claude/knowledge/fractal-codec-argmax-regime.md`. 30-min probe first. |
| UK Biobank cardiac MRI benchmark | **Research** | Downstream of fractal-codec probe |
| Chess vertical (ruci + lichess-bot integration) | **Deferred** | Capstone Tier 0, parallel stream |
| Wikidata ingest (1.2 B triples → 14.4 GB) | **Deferred** | `.claude/knowledge/wikidata-spo-nars-at-scale.md` |
| OSINT pipeline (spider + reader-lm + DeepNSM) | **Deferred** | `.claude/knowledge/osint-pipeline-openclaw.md` |
| Python/TypeScript grammar-stack convergence | **Deferred** | `.claude/knowledge/grammar-landscape.md` §7 |

---

## Prior-art audit (61 + 41 = 102 existing docs)

Before this session, the workspace accumulated 61 `.claude/*.md`
top-level docs + 41 `.claude/prompts/*.md` files across prior
sessions. They are indexed in `.claude/BOOT.md §Existing content`
and `CLAUDE.md §Prior art`, but their individual **status** (still
active / superseded / archival) has not been audited.

Status rows per bucket, not per file (102 rows would drown the
board — use filesystem + INTEGRATION_PLANS + PR_ARC for per-file
history):

| Bucket | Count | Status | Notes |
|---|---|---|---|
| `.claude/*.md` top-level calibration reports / handovers / audits / snapshots | 61 | **Indexed** | Pointed at from BOOT.md + CLAUDE.md. Per-file active/superseded status: **Backlog** (needs one-pass audit). |
| `.claude/prompts/*.md` scoped session / probe / handover prompts | 41 | **Indexed** | Pointed at from BOOT.md via `SCOPED_PROMPTS.md` index. Per-file status: **Backlog**. |
| `.claude/knowledge/*.md` structured knowledge | 12 | **Active** | Current; each has `READ BY:` header; used by Knowledge Activation triggers. |
| `.claude/agents/*.md` specialist + meta-agent cards | 24 | **Active** | Current; used by spawning + Knowledge Activation. |
| `.claude/hooks/*.sh` | 2 | **Active** | Wired via settings.json. |
| `.claude/skills/cca2a/*.md` | 3 | **Active** | Current. |
| `.claude/plans/*.md` integration plans | 1 (v1) | **Active** | Elegant herding rocket v1, Phase 1 shipped. |

**Backlog item — prior-art audit.** One-pass sweep across the
61+41 files. Per file: label as active / superseded / archival
with a one-line note. Deliverable = an `ARCHIVE_INDEX.md` that
splits the 102 into current vs historical, plus rename/move of
superseded files into an `archive/` subdirectory. Estimate ~200
LOC of meta work, ~2 hours of reading. **Not urgent**; useful
before the next major planning session.

---

## ADR 0001 — Archetype transcode + Lance/DataFusion stack + Persona 16^32

Three-decision architectural lock, accepted 2026-04-24. First ADR in the
workspace. Path: `.claude/adr/0001-archetype-transcode-stack.md`.

| Decision | Status | Mutability |
|---|---|---|
| **D1 — Archetype is TRANSCODED, not bridged** | **Accepted** | Immutable (unlocking requires new ADR) |
| **D2 — Stack lock** (Lance + DataFusion + Supabase-shape scheduler + Arrow temporal; Polars rejected; Ballista deferred to 1s-P99) | **Accepted** | Ballista threshold mutable; rest immutable |
| **D3 — Persona 16^32 is THE identity space** (56-bit PersonaSignature; atom vector BBB-banned) | **Accepted** | Immutable; shared-DTO unification OPEN for future ADRs |

**Follow-up items tracked** (per ADR implications):

| Item | Priority | Location |
|---|---|---|
| DU-2 clarification (rename "bridge" → "transcode") | P2 | `unified-integration-v1.md` DU-2 |
| First `lance-graph-archetype` skeleton crate | P1 (when deliverable lands) | — |
| Grok gRPC A2A expert adapter | P2 | `TECH_DEBT.md` 2026-04-24 |
| Enrichment-shape follow-up ADR | P2 | `TECH_DEBT.md` 2026-04-24 |
| Ballista threshold tuning (post-benchmark amend) | P3 | `TECH_DEBT.md` 2026-04-24 |

Merged via PR #249 (2026-04-24).

---

## callcenter-membrane-v1 — Supabase-shape over Lance + DataFusion

External callcenter membrane crate. BBB enforced by Arrow type system at
compile time. Plan: `.claude/plans/callcenter-membrane-v1.md`. **Validated
by ADR 0001 Decision 2** (DM-4 `LanceVersionWatcher` + DM-6 `DrainTask`
pattern IS the Supabase-shape transcode approach).

### DM-0 / DM-1 — Shipped in this session

| D-id | Title | Status | PR / Evidence |
|---|---|---|---|
| DM-0 | `ExternalMembrane` trait + `CommitFilter` in `lance-graph-contract/src/external_membrane.rs` | **Shipped** | session 2026-04-22 — `pub mod external_membrane` added to contract lib.rs |
| DM-1 | `lance-graph-callcenter` crate skeleton: `Cargo.toml` (feature gates) + `src/lib.rs` (stub + UNKNOWN markers) | **Shipped** | session 2026-04-22 — added to workspace members |

### DM-2 through DM-9 — Queued

| D-id | Title | Status | PR / Evidence |
|---|---|---|---|
| DM-2 | `LanceMembrane: ExternalMembrane` impl with `project()` + compile-time BBB leak test | **In progress** | Phase A shipped `9a8d6a0` — `LanceMembrane` struct + `project()` + `ingest()` + `subscribe()` stub. Phase B: full Lance append + version counter pending DM-4. |
| DM-3 | `CommitFilter` → DataFusion `Expr` translator (`[query]` feature) | **Queued** | — |
| DM-4 | `LanceVersionWatcher` — tails Lance version counter, emits Phoenix `postgres_changes` (`[realtime]`) | **In PR** | branch `claude/supabase-subscriber-wire-up` — DM-4a/b/c: `version_watcher.rs` (117 LOC, 4 tests), `lib.rs` `pub mod version_watcher`, `LanceMembrane::watcher` field + `project()` calls `bump()`, `subscribe()` returns `watch::Receiver<CognitiveEventRow>`. |
| DM-5 | `PhoenixServer` — minimal WS server, Phoenix channel subset (`[realtime]`) | **Queued** | Resolve UNKNOWN-2 (which consumers need Phoenix wire?) first |
| DM-6 | `DrainTask` — `steering_intent` Lance read → `UnifiedStep` → `OrchestrationBridge::route()` | **In PR** | branch `claude/supabase-subscriber-wire-up` — DM-6a/b scaffold: `drain.rs` (89 LOC, 2 tests), `lib.rs` `pub mod drain`, `Poll::Pending` until follow-up PR wires real drain loop. |
| DM-7 | `JwtMiddleware` + `ActorContext` → `LogicalPlan` RLS rewriter (`[auth]`) | **Queued** | Resolve UNKNOWN-3 (pgwire?) + UNKNOWN-4 (actor_id type) first |
| DM-8 | `PostgRestHandler` — query-string → DataFusion SQL → Lance scan → Arrow response (`[serve]`) | **Queued** | Confirm PostgREST compat needed (§ 8 stop point 4) before building |
| DM-9 | End-to-end test: shader fires → `LanceMembrane::project()` → Lance append → Phoenix subscriber receives event | **Queued** | Depends on DM-2 through DM-6 |

---

## grammar-foundry-followup-v1 — Wire stubs to existing tissue

Plan: `.claude/plans/grammar-foundry-followup-v1.md`. Session 2026-04-29.
Six explicit stubs in PRs #275-#283 + 1 keystone (LF-12 Pipeline DAG). 13 PRs total in 3 waves.

### Wave 1 — no deps (parallel)

| D-id | Title | Status | Notes |
|---|---|---|---|
| PR-S1 | LF-12 Pipeline DAG: `UnifiedStep.depends_on` + topological executor | **Queued** | Keystone. Unblocks F4, G2, G6 |
| PR-F1 | PolicyRewriter UDF wrap: `RedactionMode` executors (closes `policy.rs:122`) | **Queued** | Unblocks F2, F5 |
| PR-F3 | Audit log Lance-backed writer (closes `lib.rs:100`) | **Queued** | |
| PR-F6 | `dn_path.rs` real scent via CAM-PQ (closes `dn_path.rs:53`) | **Queued** | Risk: bgz-tensor dep |
| PR-G1 | Triangle bridge real Causality footprint (closes `triangle_bridge.rs:90,221`) | **Queued** | |
| PR-G3 | ContextChain real `Binary16K` fingerprint (closes `context_chain.rs:345`) | **Queued** | |
| PR-G4 | verb_table seed 10/12 families (closes empty `default_table()` rows) | **Queued** | |
| PR-G5 | AriGraph episodic unbundle/rebundle (per `integration-plan-grammar-crystal-arigraph.md`) | **Queued** | |

### Wave 2 — depends on Wave 1

| D-id | Title | Status | Notes |
|---|---|---|---|
| PR-F2 | RowEncryption + DifferentialPrivacy executors (closes `policy.rs:147,181`) | **Queued** | After F1; needs key-mgmt ADR |
| PR-F4 | PostgREST → DataFusion dispatch (closes `EchoHandler` stub) | **Queued** | After S1 |
| PR-F5 | `audit_from_plan()` helper (closes `orchestration.rs:202` `unimplemented!`) | **Queued** | After F1 |
| PR-G2 | Disambiguator wiring at parser boundary + FailureTicket emission | **Queued** | After S1 |

### Wave 3 — depends on Waves 1+2

| D-id | Title | Status | Notes |
|---|---|---|---|
| PR-G6 | Animal Farm harness real run (D10 from PR #243) | **Queued** | After G1+G2+G3; text licensing needed |

---

## unified-integration-v1 — PersonaHub × ONNX × Archetype × MM-CoT × RoleDB

Plan: `.claude/plans/unified-integration-v1.md`. Session 2026-04-23.

| D-id | Title | Status | Notes |
|---|---|---|---|
| DU-0 | PersonaHub 56-bit compression: `(atom_bitset: u32, palette_weight: u8, template_id: u16)` offline extraction from 370M HF parquet rows | **Queued** | Runs offline; no code deps. Output: `personas.bin` + `sigs_dedup.bin` + `templates/*.yaml` |
| DU-1 | ONNX persona classifier @ L4/L5 — 288-class `(ExternalRole × ThinkingStyle)` product prediction; `style_oracle: Option<&OnnxPersonaClassifier>` in Think struct | **Queued** | Needs ~10K labeled cycles from Lance internal_cold (DM-2 must ship first); replaces Chronos proposal |
| DU-2 | Archetype ECS bridge crate `lance-graph-archetype-bridge` — `ArchetypeWorld → Blackboard`, `ArchetypeTick → UnifiedStep`, `project() → DataFrame component` adapters | **Queued** | Needs DM-2 (ExternalMembrane impl) before adapter can be built |
| DU-3 | RoleDB DataFusion VSA UDFs: `unbind`, `bundle`, `hamming_dist`, `braid_at`, `top_k` — registers in DataFusion session | **Queued** | Fingerprint column type decision needed first (FixedSizeBinary vs FixedSizeList); see open question in plan § 5 |
| DU-4 | MM-CoT stage split: add `rationale_phase: bool` to `CognitiveEventRow`; surface `FacultyDescriptor.is_asymmetric()` in projected RecordBatch | **Shipped** (Phase A: 2026-04-23 `a05979e`; Phase B: 2026-04-24) | Phase A: field exists. Phase B: `set_faculty_context()` on `LanceMembrane` wires `rationale_phase` from `AtomicBool`; orchestration layer calls it with `FacultyDescriptor::is_asymmetric()` + stage. Column is live, not ghost. |
| DU-5 | Board hygiene: DU-0 through DU-4 registered; INTEGRATION_PLANS.md + LATEST_STATE.md updated | **Shipped** (2026-04-23, commit `a05979e`) | Plan corrections + precision-tier §18 + father-grandfather concept committed in follow-up. |

## splat-osint-ingestion-v1 — Splat contract + EWA OSINT bridge

Active plan, 7 deliverables (D-SPLAT-1..7) staged across 6 PRs of the
`gaussian-splat-cam-plane-workaround.md` doc-sequence. PR 1+2 in flight
on branch `claude/splat-osint-ingestion`.
Plan path: `.claude/plans/2026-05-06-splat-osint-ingestion-v1.md`.

| D-id | Title | Status | PR / Evidence |
|---|---|---|---|
| D-SPLAT-1 | `crates/lance-graph-contract/src/splat.rs` — `SplatChannel`, `CamPlaneSplat`, `SplatPlaneSet`, `AwarenessPlane16K`, `CamSplatCertificate`, `SplatDecision`, `TriadicProjection`, `ReasoningWitness64` + 10 unit tests | **In PR** | branch `claude/splat-osint-ingestion` |
| D-SPLAT-2 | `crates/jc/examples/osint_edge_traversal.rs` — EWA-Sandwich Σ-push-forward demo for OSINT 5-hop chain, side-by-side vs naive convolution | **In PR** | branch `claude/splat-osint-ingestion` |
| D-SPLAT-3 | `witness_to_splat()` deterministic conversion (PR 2 of doc-sequence) | **In PR** | branch `claude/phase-3b-witness-to-splat` |
| D-SPLAT-4 | Splat deposition into BindSpace columns via `MergeMode::AlphaFrontToBack` lanes (PR 3 of doc-sequence) | **Queued** | — |
| D-SPLAT-5 | `PlanarSplatBundle4096` with local/short/medium/long bands (PR 4 of doc-sequence) | **Queued** | — |
| D-SPLAT-6 | Semantic-CAM-distance integration — survivor tile selection vs splatted pressure planes (PR 5 of doc-sequence) | **Queued** | — |
| D-SPLAT-7 | Replay fallback — exact 4096-cycle ThoughtCycleSoA replay slice when certificate insufficient (PR 6 of doc-sequence) | **Queued** | — |

Cross-ref: SPLAT-1 row in `ARCHITECTURE_ENTROPY_LEDGER.md` (Aspirational → Wired stage 1, entropy 4 → 2).

---


## causaledge64-mailbox-rename-soa-v1 — sprint-10 spec corpus + sprint-11 impl queue

Active integration plan. Specs shipped via PR #372 (merged 2026-05-14, governance-only).
Plan path: `.claude/plans/causaledge64-mailbox-rename-soa-v1.md`.

### Sprint-10 — spec sprint (12 CCA2A workers + Opus meta) — Shipped

| D-id | Title | Status | PR / Evidence |
|---|---|---|---|
| D-CE64-MB-1 | par-tile crate apex + Mailbox<T> + 3 backings + AttentionMask SoA + BindSpaceView | **Spec shipped** | #372 — `pr-ce64-mb-1-par-tile-crate.md` (W1) |
| D-CE64-MB-2 | CausalEdge64 v2 layout proposal + OQ-LAYOUT-1 BLOCKER finding | **Spec shipped** | #372 — `pr-ce64-mb-2-causaledge64-v2.md` (W2) |
| D-CE64-MB-2-regress | PAL8 / NARS regression tests (accessor-based, post-OQ-LAYOUT-1) | **Spec shipped** | #372 — `pr-ce64-mb-2-pal8-nars-regression.md` (W3) |
| D-CE64-MB-3 | BindSpace E/F/G/H column extension | **Spec shipped** | #372 — `pr-ce64-mb-3-bindspace-efgh.md` (W4) |
| D-CE64-MB-4 | AriGraph SPO-G + ghost edges + SpoWitnessChain + SCHEMA_VERSION 2→3 | **Spec shipped** | #372 — `pr-ce64-mb-4-arigraph-spo-g.md` (W5) |
| D-CE64-MB-5 | MailboxSoA<N> + AttentionMaskActor (single tick per cycle) | **Spec shipped** | #372 — `pr-ce64-mb-5-mailbox-soa-attentionmask.md` (W6) |
| D-CE64-MB-6 | SigmaTierRouter + banding + INT4-32D cold-start + Hebbian plasticity + KernelHandle cache + Σ9-10 escalation | **Spec shipped** | #372 — `pr-ce64-mb-6-sigma-tier-router.md` (W7) |
| D-CE64-MB-7 | bevy 0.14 cull plugin proof-PR | **Spec shipped** | #372 — `pr-ce64-mb-7-bevy-cull-plugin.md` (W9) |
| D-NDARRAY-MIRI-COMPLETE | Miri coverage ~760 → ~1550 | **Spec shipped** | #372 — `pr-ndarray-miri-complete.md` (W8) |
| D-SPRINT-10-DEPGRAPH | 8 PRs × 6 waves + parallel-landability + cross-spec consistency checks | **Spec shipped** | #372 — `sprint-10-pr-dep-graph.md` (W10) |
| D-SPRINT-10-TESTPLAN | Unified test plan + Miri growth target + proptest Miri runtime | **Spec shipped** | #372 — `sprint-10-test-plan.md` (W11) |
| D-SPRINT-10-EXECPLAN | Sprint-11 fleet definition + post-merge governance + worker prompt template | **Spec shipped** | #372 — `sprint-10-execution-plan.md` (W12) |
| D-SPRINT-10-META | Opus meta-review (CSI-1..6 + E-META-1..5 + sprint-11 gate decision) | **Shipped** | #372 — `.claude/board/sprint-log-10/meta-review.md` |

### Sprint-11 — implementation wave — Queued (blocked)

| D-id | Title | Status | PR / Evidence |
|---|---|---|---|
| D-CE64-MB-1-impl | par-tile crate impl (W1 → code) | **Queued** | blocked on OQ-5 user ratification (rayon vendor) |
| D-CE64-MB-2-impl | CausalEdge64 v2 layout impl (W2 → code) | **Queued** | blocked on CSI-1 user ratification (which Option A/B/C/D/E for bit reclaim) |
| D-CE64-MB-2-regress-impl | PAL8 / NARS regression test impl (W3 → code) | **Queued** | blocked on D-CE64-MB-2-impl |
| D-CE64-MB-3-impl | BindSpace E/F/G/H impl (W4 → code) | **Queued** | blocked on D-CE64-MB-1-impl |
| D-CE64-MB-4-impl | AriGraph SPO-G + ghosts impl (W5 → code) | **Queued** | blocked on D-CE64-MB-2-impl |
| D-CE64-MB-5-impl | MailboxSoA + AttentionMaskActor impl (W6 → code) | **Queued** | blocked on OQ-3 user ratification (plasticity granularity) + CSI-2 spec patch (g_slot_at_drop field) |
| D-CE64-MB-6-impl | SigmaTierRouter impl (W7 → code) | **Queued** | blocked on OQ-1 user ratification (Σ4-Σ5 banding) + CSI-3 spec patch (PR-J1 Wave 0.5 prerequisite) |
| D-CE64-MB-7-impl | bevy cull plugin impl (W9 → code) | **Queued** | blocked on D-CE64-MB-1-impl + CSI-4 spec patch (BindSpaceView::empty_static() ctor in W1) |
| D-NDARRAY-MIRI-COMPLETE-impl | Miri coverage impl (W8 → code) | **Queued** | independent; can spawn first |
| D-PR-J1-INT4-32D-ATOMS | INT4-32D codebook for SigmaTierRouter cold-start | **Queued** | new Wave 0.5 prerequisite; not in original W10 dep graph |
| D-CSI-2 | W6 CompartmentReport `g_slot_at_drop: u8` field patch | **Queued** | small spec edit; pre-sprint-11 |
| D-CSI-3 | W10 dep graph PR-J1 Wave 0.5 row patch | **Queued** | small spec edit; pre-sprint-11 |
| D-CSI-4 | W1 spec `BindSpaceView::empty_static()` + `from_arc()` constructors | **Queued** | small spec edit; pre-sprint-11 |
| D-CSI-5 | W1 spec move `SigmaTier` to `lance-graph-contract::orchestration` | **Queued** | small spec edit; pre-sprint-11 |
| D-CSI-6 | W11 test-count drift reconciliation | **Queued** | small spec edit; pre-sprint-11 |

### User-ratification gates (block sprint-11 spawn)

| Gate | Wave blocked | Resolution path |
|---|---|---|
| **CSI-1** — CausalEdge64 bit-reclaim Option (A/B/C/D/E) | Wave 2 (D-CE64-MB-2-impl) | User picks; meta-review recommends Option C-conservative (drop temporal + G-slot, allocate W-slot + lens) |
| **OQ-1** — Σ4-Σ5 banding (Tokio reflex vs InMem cycle-speed) | Wave 5 (D-CE64-MB-6-impl) | Default Tokio is safe-to-ship; ratification only PROMOTES |
| **OQ-3** — Plasticity update granularity (bit-counter per emission + NARS revise at AriGraph commit) | Wave 4 (D-CE64-MB-5-impl) | Tentative resolution recorded; user formal-acknowledge |
| **OQ-5** — Rayon vendor decision (std::thread::scope first vs vendored-rayon) | Wave 1 (D-CE64-MB-1-impl) | Tentative defer; user formal-acknowledge |

### Reunification track (sprint-12+)

| D-id | Title | Status | PR / Evidence |
|---|---|---|---|
| D-REUNIFY-1 | Acknowledge dual `CausalEdge64` types in TYPE_DUPLICATION_MAP + LATEST_STATE + EPIPHANIES | **Shipped** | this commit (post-merge #372 board-hygiene tail) |
| D-REUNIFY-2 | 8-channel → SPO transcoder spec at thinking-engine L3 commit boundary | **Backlog → shipped as D-CSV-9** (#387 `e042c70`; annotated 2026-09-02, `thinking-engine-harvest-closure-v1` §2) | per Option R-3; sprint-12+ |
| D-REUNIFY-3 | `Think` carrier struct prototype unifying thinking-engine cascade + cognitive-shader-driver SoA | **Backlog** | per `.claude/knowledge/splat-shader-rayon-struct-method-vision.md` sprint-12 |
| D-REUNIFY-4 | Splat op fleet (`splat_gaussian`, `score_hole_closure`, `replay_coherence`, `emit_if_epiphany`) as methods on `Think` | **Backlog** | sprint-13+ |
| D-REUNIFY-5 | rayon work-stealing par_* method variants | **Closed — superseded** (operator ruling 2026-09-02, closure plan §6.2: the target was the singleton BindSpace; any sweep is a new row against `MailboxSoA`) | sprint-14+ |
| D-REUNIFY-6 | OWL DOLCE / OntologyFilter wiring into `emit_causal_edges_filtered` | **Closed — superseded** (operator ruling 2026-09-02, closure plan §6.2: ontology lives at the membrane, not in the engine) | sprint-15+ |

---

## cognitive-substrate-convergence-v1 — i4 mantissa + gapless baton + active inference

Active integration plan. Authored 2026-05-15 (cross-session A2A discussion).
Plan path: `.claude/plans/cognitive-substrate-convergence-v1.md`.
Consolidates sprint-10 architectural decisions before context dilution.

### Phase A — Substrate primitives (sprint-11)

| D-id | Title | Status | PR / Evidence |
|---|---|---|---|
| D-CSV-1 | `causal-edge` crate v2 layout (signed mantissa, W-slot, lens, drop temporal) | **Shipped** | PR #383 merge `03bd175`; OQ-CSV-2 ratified to 6 bits (default) |
| D-CSV-2 | `QualiaI4_16D` type in `lance-graph-contract::qualia` + f32↔i4 migration helpers | **Shipped** | PR #384 merge `0751a8b`; OQ-CSV-1 ratified to Option α (canonical convergence-observable vocab; drop dim 16 "integration") |
| D-CSV-3 | InferenceType signed-mantissa expansion (absorbs PR-LL-1 Intervention/Counterfactual into canonical edge enum) | **Shipped** | PR #383 merge `03bd175`, paired with D-CSV-1 in same crate |
| D-CSV-4 | `CollapseGateEmission` wire format spec + impl per plan §8 | **Shipped** | PR #383 merge `03bd175`, contract crate (Vec instead of SmallVec to preserve zero-dep — TD-COLLAPSE-GATE-SMALLVEC-1) |

### Phase B — Storage & dispatch path (sprint-11)

| D-id | Title | Status | PR / Evidence |
|---|---|---|---|
| D-CSV-5a | QualiaColumn migration phase 5a — sibling `QualiaI4Column` add + double-write (no read-side change) | **Shipped** | PR #385 merge `6f58418`; OQ-CSV-4 ratified to sibling-cutover (default); 5b cutover follows in separate PR |
| D-CSV-5b | QualiaColumn migration phase 5b — flip readers to i4, drop f32 column, drop f32 push arg | **In PR (#390 W-G1)** | sprint-12 Wave G fleet; depends on D-CSV-5a (merged) + downstream reader audit |
| D-CSV-6a | `WitnessCorpus` partial (W-slot anchor + chain invariant; sorted by emission cycle, drop-oldest truncation) | **Shipped** | PR #386 merge `33110c8` (paired with D-CSV-7) |
| D-CSV-6b | `WitnessCorpus` full (CAM-PQ-indexed, unbounded, salience decay) | **In PR (#390 W-G2)** | sprint-12 Wave G fleet; depends on D-CSV-6a (merged) |
| D-CSV-7 | MailboxSoA integration: W-slot referencing + per-row plasticity accumulator + apply_edges | **Shipped** | PR #386 merge `33110c8` (paired with D-CSV-6a) |

### Phase C — Reasoning path (sprint-12)

| D-id | Title | Status | PR / Evidence |
|---|---|---|---|
| D-CSV-8 | MUL evaluation in integer SIMD: DK/TrustTexture/FlowState/GateDecision consume i4 qualia + signed mantissa | **Shipped** | PR #387 merge `e042c70` (scalar i4 path; AVX-512/NEON deferred → D-CSV-13/13b sprint-13 per TD-D-CSV-8-SIMD-1) |
| D-CSV-9 | 8-channel ↔ SPO-palette transcoder (Option R-3) at thinking-engine L3 commit boundary | **Shipped** | PR #387 merge `e042c70` (paired with D-CSV-8) |
| D-CSV-10 | Σ-tier Rubicon-resonance dispatch in `SigmaTierRouter`: ΔF + resonance threshold → Σ10 commit | **In PR (#388 W-F1)** | sprint-12 Wave F; sigma-tier-router crate present in workspace post-Wave G #390 cargo metadata (hand-tuned threshold per OQ-CSV-6; Jirak-derived → D-CSV-15 sprint-13+) |

### Phase D — Streaming infrastructure (sprint-12 productization)

| D-id | Title | Status | PR / Evidence |
|---|---|---|---|
| D-CSV-11a | Vertical streaming structs in ndarray: `QualiaStream` / `QualiaI4Row` | **Shipped** | ndarray PR #147 merge `d867b1c` |
| D-CSV-11b | Vertical streaming structs in ndarray: `InferenceStream` / `InferenceRow` | **Shipped** | ndarray PR #147 merge `d867b1c` |
| D-CSV-11c | Vertical streaming structs in ndarray: `SplatFieldStream` (+ `par_*` rayon variants deferred to sprint-14+ behind `parallel` feature) | **Shipped** | ndarray PR #147 merge `d867b1c`; `par_*` rayon variants deferred (Queued sprint-14+) |
| D-CSV-12 | Splat shader op fleet (`splat_gaussian`, `score_hole_closure`, `replay_coherence`, `emit_if_epiphany`) — scalar standalone ops | **Shipped** | PR #388 merge `77f2d26` (W-F7 scalar; on-Think method migration → D-CSV-14 sprint-13) |

### Phase E — Sprint-12/13 new entries (NEW in v2 + sprint-13 preflight)

| D-id | Title | Status | PR / Evidence |
|---|---|---|---|
| D-CSV-13 | Batch i4 scalar MUL (paired with D-CSV-8 SIMD-readiness) | **Shipped** | PR #388 merge `77f2d26` (W-G3 batch i4 scalar) |
| D-CSV-13b | SIMD vectorization of D-CSV-8 i4 MUL evaluation (AVX-512 + NEON intrinsics) | **In PR (sprint-13/W-I1 salvage)** | branch `claude/sprint-13-w-i1-salvage`; AVX-512F+BW dispatch via `simd_caps()`; bench on Skylake-AVX512 host = 8.7× dk / 7.4× trust / 5.2× flow / 10.2× gate_disc / 3.1× mul_assess at batch 1024 — all SHIP gates met; 5 SIMD-vs-scalar parity tests over 10 sizes green |
| D-CSV-14 | On-Think method migration for D-CSV-12 splat ops (struct-method surface per L-20) | **Queued (PP-4 spec drafting)** | sprint-13; depends on D-CSV-11 streaming substrate (shipped via ndarray #147) |
| D-CSV-15 | Σ10 Jirak-derived threshold (TD-SIGMA-TIER-THRESHOLDS-1 resolution) | **In PR (#390 W-G4 Jirak threshold)** | sprint-12 Wave G partial; full VAMPE coupled-revival deferred sprint-13+ |
| D-CSV-16 | NEW sprint-13 entry | **Queued (PP-5 spec drafting)** | sprint-13 preflight |
| D-CSV-17 | NEW sprint-13 entry | **Queued (PP-3 spec drafting)** | sprint-13 preflight |

### Open-question gates (block specific D-CSV-* spawns)

| Gate | Blocks | Recommendation |
|---|---|---|
| **OQ-CSV-1** Qualia 16D per-dim assignment | D-CSV-2, D-CSV-5 | Ratify proposed §7.2 layout with `qualia-engineer` agent cross-check against `thinking-engine/src/qualia.rs` |
| **OQ-CSV-2** W-slot width 6 vs 8 bits | D-CSV-1 | Default 6 (= 64 active corpora); promote to 8 if multi-tenant SaaS demands |
| **OQ-CSV-4** QualiaColumn migration phasing | D-CSV-5 | Default sibling-column-then-cutover (lower risk; 1 extra PR worth it) |
| **OQ-CSV-6** Σ10 Rubicon threshold derivation | D-CSV-10 (sprint-12) | Hand-tuned acceptable for sprint-11/12 with TECH_DEBT note per `I-NOISE-FLOOR-JIRAK`; principled Jirak derivation deferred to VAMPE coupled-revival sprint-13+ |

### Cross-spec patches (one bundled prep PR pre-sprint-11) — **SHIPPED via PR #381 (merged 2026-05-16, commit `a7c0545`)**

| Spec | Patch | LOC | Status |
|---|---|---|---|
| `pr-ce64-mb-2-causaledge64-v2.md` (W2) | §3 bit layout → plan §6; OQ-LAYOUT-1 resolved; signed-mantissa rationale; G-slot API stripped from test plan + risk matrix (codex P1) | ~160 actual | **Shipped** |
| `pr-ce64-mb-2-pal8-nars-regression.md` (W3) | Tests parameterized on v2 layout; mantissa roundtrip + lens 4-state; v1-temporal=0 safe-migration fix + version-gate test (codex P1) | ~370 actual | **Shipped** |
| `pr-ce64-mb-3-bindspace-efgh.md` (W4) | QualiaColumn migration step (D-CSV-5) cross-ref | ~40 actual | **Shipped** |
| `pr-ce64-mb-4-arigraph-spo-g.md` (W5) | `SpoWitnessChain<32>` → `WitnessCorpus`; `W5-INV-CHAIN-ORDER` invariant; W-slot semantics | ~316 actual | **Shipped** |
| `pr-ce64-mb-5-mailbox-soa-attentionmask.md` (W6) | `g_slot_at_drop` field (CSI-2); spatial-temporal accumulator semantics | ~50 actual | **Shipped** |
| `pr-ce64-mb-6-sigma-tier-router.md` (W7) | Σ10 Rubicon-resonance threshold; integer-SIMD MUL path | ~120 actual | **Shipped** |
| `sprint-10-pr-dep-graph.md` (W10) | PR-J1-INT4-32D-ATOMS + CAM-PQ wiring elevated to Wave 3 hard dep | ~50 actual | **Shipped** |
| `sprint-10-test-plan.md` (W11) | Refresh test counts for v2; i4-roundtrip + signed-mantissa-product tests | ~87 actual | **Shipped** |

**Total spec-patch LOC:** ~1,200 actual across 5 commits (`9bd66d9`, `f730528`, `5253c79`, `e4d15a3`, `33509ab`) merged 2026-05-16 in PR #381. Original ~870 estimate undershot W3 (codex P1 fix added ~280 LOC) and W5 (full WitnessCorpus section added ~16 LOC over estimate). All 8 workers complete. Sprint-11 spawn now unblocked on the spec-patch dimension; remaining gates: OQ-CSV-1, OQ-CSV-2, OQ-CSV-4 user ratifications.

---

## rung-persona-orchestration-v1 — time-bound persona orchestration (checklist → meta-recipe → hot/cold/feedback anneal)

Active proposal. Authored 2026-05-26. Plan path:
`.claude/plans/rung-persona-orchestration-v1.md`. Sibling/time-bound
composition layer over `rung-mul-grounding-v1`. Grounds ladybug's
hot/cold/feedback loop onto our contract types + SoA floor
(restore-on-SoA, not port). Epiphany: `E-RIGID-RULES-OPEN-DOORS`.

| D-id | Title | Crate(s) | ~LOC | Risk | Status | PR / Evidence |
|---|---|---|---|---|---|---|
| D-PERSONA-1 | escalation+epiphany loop = the checklist (`felt_parse` collapse-hint + `InnerCouncil`/`HdrResonance` split + `EpiphanyDetector`; green-flip = Epiphany/Wisdom ghost) — NOT a bespoke verifier | contract + planner | 160 | LOW | **Shipped** (regraded 2026-09-02 by `thinking-engine-harvest-closure-v1` §2: `contract::escalation` {CollapseHint, InnerCouncil, EpiphanyDetector, GhostEcho, WisdomMarker, Checklist} + planner `mul/escalation.rs` {`verdict_from`, `boot_checklist`} are on main; the old branch pointer was stale) | — |
| D-PERSONA-2 | meta-recipe manifest (declarative child-spec, recipe-as-data, macro-evaluable) | contract | 150 | MED | **Queued** | — |
| D-PERSONA-3 | hot/cold/feedback wiring — anneal + `CrystalCodebook`→wisdom-marker cold path + Preload hydrate | planner + Lance | 240 | MED | **Queued** | — |
| D-PERSONA-4 | macro-eval harness (scenario→trace→discover→diagnose; suspect-bridge = blasgraph betweenness; 5 rubrics from D-RUNG-MUL) | planner + Lance | 280 | HIGH | **Queued** | — |
| D-PERSONA-5 | ractor outer-swarm runtime under `OrchestrationBridge` (batons as messages, async only at boundary) | planner | 200 | MED | **RETIRED** (operator ruling 2026-09-02, `thinking-engine-harvest-closure-v1` §6.1: batons-as-messages contradicts E-NOBODY-WAITS-1 and E-ACK-ELIMINATED-1; the `MailboxId` dependant at `counterfactual.rs:243` is re-homed on the W2a board tenant) | — |
| D-PERSONA-6 | `odoo_scanner` + `OdooBridge` — harvest Odoo `l10n_de` → Finance-ns `MappingProposal`s; bind existing `TaxEngine`; GoBD by construction | ontology + contract + planner | 280 | MED | **Queued** | — |

---

## unified-soa-convergence-v1 — ONE LE SoA end-to-end across 9 consumers + version gate + Lance 6.0.1 stack + 4-phase Rubicon kanban

> **Plan P0 status:** SHIPPED in PR #434 (merged 2026-05-29). Deliverable rows below remain Queued; they ship in follow-up PRs per phase sequencing.

Plan path: `.claude/plans/unified-soa-convergence-v1.md`. Handover `.claude/handovers/2026-05-29-1825-soa-convergence-author-to-impl.md`. Review addendum `.claude/plans/unified-soa-convergence-v1-addendum-2026-05-29-review.md`. Epiphany `E-SOA-IS-THE-ONLY` (+ §11.3/4/6 refinements).

| D-id | Title | Crate(s) | ~LOC | Risk | Status | PR / Evidence |
|---|---|---|---|---|---|---|
| D-MBX-A1 | migrated thoughtspace columns landed on `MailboxSoA<N>` (`edges`/`qualia`/`meta`/`entity_type`) | cognitive-shader-driver | 60 | LOW | **Shipped** | between #418 and #433 (verified `mailbox_soa.rs` 2026-05-29) |
| D-MBX-A2 | close BindSpace expressivity gaps in `MailboxSoA<N>` (`content_ref`, S/P/O role slices, temporal/expert fold per OQ-2) | cognitive-shader-driver + contract | 140 | MED | **Shipped (carrier)** | columns landed post-2026-06-13 via W1 `22f5120a` (temporal/expert/sigma) + W1b `707360dc` (dense content/topic/angle planes) + W1c + W4a shim, with accessors + parity + field-isolation tests in `mailbox_soa.rs`. OQ-1 resolved (dense planes hot, per reconciliation-doc supersession of the ≤6B-ref framing). S/P/O role slices = **NON-GAP** (roles are VSA-unbind vs `contract::grammar::role_keys`, not a per-row column — `I-VSA-IDENTITIES`). Residual: OQ-2 fold-vs-standalone (landed standalone; deferrable). See `E-DMBXA2-SHIPPED-RECONCILE`. |
| D-MBX-A3 | `witness_arc: [u32; W]` per-row column (the belief-state arc handle into AriGraph episodic Markov chain) | cognitive-shader-driver | 100 | MED | **Queued** | gates on D-MBX-A2 + OQ-11.2 |
| D-MBX-A4 | Staunen × Wisdom counterfactual plasticity spreader (Hebbian, hot-path-only, Planning-gated) | cognitive-shader-driver | 80 | LOW | **Queued — design** | gates on D-MBX-A3 + OQ-11.1 + `phase` field |
| D-MBX-A5 | SPO-W witness pointer dual-residency (SoA / kanban / mailbox index); SoA decides commit modality (chain pointer vs cold fact) | cognitive-shader-driver + AriGraph SPO-G | 150 | HIGH | **Queued** | gates on D-MBX-A3 + D-MBX-4 |
| D-MBX-A6 | `lance-graph-planner` DTO surface overhaul: DTOs as SoA-row-lenses; planner output = `KanbanMove`s; 5-phase feature-gated cutover (OQ-11.7) | lance-graph-planner + contract | 600 | HIGH | **Queued** | gates on D-MBX-10 + D-MBX-8 + OQ-11.7 |
| D-MBX-7 | `lance-graph` containers ≡ `MailboxSoA` layout ≡ `ndarray::simd_soa.rs`-aligned (1.4–4.2× SIMD payoff; hard prereq for SurrealDB transparent view) | lance-graph + ndarray | 300 | HIGH | **Queued** | gates on D-MBX-A2 + D-MBX-10 + D-MBX-11 + PR-NDARRAY-MIRI-COMPLETE |
| D-MBX-8 | Σ10 commit stamps **t = −550 ms** wall-clock (Libet anchor) in `SigmaTierRouter`; downstream ractor START fires | sigma-tier-router + shader-driver | 120 | MED | **Queued** | gates on D-MBX-A4 + D-MBX-A6 Phase 1 |
| D-MBX-9 | Rubicon kanban view in `surrealkv`-on-lance (4 columns: Planning · Cognitive work · Evaluation · Commit·Plan·Prune); ractor lifecycle hooks = kanban moves | surreal_container + ractor | 250 | HIGH | **Queued** | gates on D-MBX-7 + D-MBX-8 + surreal_container BLOCKED(B/C/D) resolved (OQ-11.6) + D-PERSONA-5 |
| D-MBX-9-IN | contract slice of D-MBX-9 IN-direction (`E-SUBSTRATE-IS-THE-SCHEDULER`): `scheduler::{DatasetVersion, VersionScheduler, NextPhaseScheduler}` — Lance `versions()` tick → next legal `KanbanMove`, zero-dep, read-only-over-view (propose-not-dispose) | lance-graph-contract | 130 | LOW | **Shipped (contract)** | 509 lib tests (+6); clippy pedantic-clean; CI-gated twin `D-MBX-9-IN-impl` (LanceVersionScheduler over `VersionedGraph::versions()`) named not written |
| D-H2H-1 | head2head superposition winner-select (item 4, Go infight-vs-Raumgewinn): `head2head::{Head2Head, WinnerCriterion, CompetitionOutcome}` — `select(&Blackboard)` arg-extremum over existing bids, select-not-duplicate | lance-graph-contract | 130 | LOW | **Shipped (contract)** | 516 lib tests (+7); clippy pedantic+nursery clean; parallel-mailbox executor = CI-gated consumer side |
| D-EW64-1 | `episodic_edges::{EpisodicEdges64, EdgeRef}` — AriGraph episodic edges (4x[4b family|12b local]); intra=inherited (~98.6%), cross=4-bit nibble->OGIT-class palette (~1.4%) | lance-graph-contract | 120 | LOW | **Shipped (contract)** | 527 lib tests; clippy clean; SoA columns = D-EW64-2 (CI-gated) |
| D-VIEW-1 | `view_angle::ViewAngle` — 4-bit view-schema selector; presence-bitmask-as-attention (inherited) | lance-graph-contract | 40 | LOW | **Shipped (contract)** | 527 lib tests; clippy clean |
| D-MBX-10 | SoA version byte at layout root (`MailboxSoAHeader`); refuse v(N>M) bytes on v(M) reader; field-isolation matrix tests on every column op (`I-LEGACY-API-FEATURE-GATED` discipline) | lance-graph-contract | 100 | HIGH | **Queued** | foundation — should land early in P2; gates on OQ-11.5 |
| D-MBX-11 | Lance bump (5 Cargo.toml) — **OBE: main jumped `=6.0.0 → =7.0.0`, not `=6.0.1`** | workspace Cargo.toml | 10 | LOW | **Abandoned (superseded by #445, 2026-06-14)** | done by PR #445 (lance/lance-linalg `=7.0.0`, lancedb `=0.30.0`, object_store 0.13.2); `=6.0.1` never existed on the lancedb path. Residual: TD-SURREALDB-KVLANCE-LANCE7 (fork still pins 6) |
| D-MBX-12 | 8-PR workspace-wide consumer alignment: 12.1 AriGraph · 12.2 Vsa16k audit · 12.4 lance-graph · 12.5 planner · 12.6 shader-driver · 12.7 callcenter · 12.8 ontology audit · 12.9 thinking-styles | per-crate | 800 | per-PR | **Queued (multi-PR)** | sequencing per OQ-11.8: 12.4 → 12.5 → 12.6 → 12.7 → 12.1 → 12.9 → 12.2 → 12.8 |
| D-MBX-A6-P1 | contract slice of D-MBX-A6: `kanban::{KanbanColumn, KanbanMove}` + `soa_view::{MailboxSoaView, MailboxSoaOwner}` + `StepDomain::Kanban` — the planner⟷ractor⟷surreal seam, zero-dep, no parallel DTO family | lance-graph-contract | 340 | HIGH | **Shipped** | #437 (merged 9161bd7); + `class_id` N1 hook ride-along |
| D-MBX-A6-P2 | Rubicon lifecycle enforcement + exec-target tag: `KanbanColumn::{next_phases, can_transition_to, is_absorbing}` (the lifecycle DAG) + `MailboxSoaOwner::try_advance_phase` (checked, `RubiconTransitionError`) + `ExecTarget{Native,Jit,SurrealQl,Elixir}` on `KanbanMove` | lance-graph-contract | 120 | LOW | **In PR** | builds on P1; 489 lib tests (+4); downstream cargo-check clean; gates the ractor owner-impl + planner emit (P3) |
| D-MBX-A6-P3a | StyleStrategy: thinking-style -> cluster -> mechanism -> recipe_kernels Tactic selection (planning substrate; carries tau JIT addr) | lance-graph-planner | 130 | LOW | **In PR** | #439; first cut of A6-P3 consumer wiring; planner now consumes contract recipes/styles; deferred: i4-32D decode, Outcome->Candidate, tau->JIT, membrane commit |
| D-MBX-A6-P3b | output overhaul: `StrategyOutcome{reliability, intended_move: Option<KanbanMove>}` carrier on `PlanInput.outcome`; StyleStrategy retires the dead-store `_reliability`, SURFACES reliability + a bootstrap intended move (Planning→CognitiveWork, owner 0, warden-BOOTSTRAP-OK) — plan still pure | lance-graph-planner | 130 | LOW | **In progress** | additive Option field (6 in-crate literals); UNBLOCKED (no mint, not OQ-11.7); deferred: compose thread-out + contract-promote + owner-consume; E-STRATEGY-OUTCOME-CARRIER-1 |
| D-MBX-A6-P3c | owner-consume: `lance_graph_planner::owner_adapter` = the `Outcome → KanbanMove` bootstrap-rebind + ahead-cast adapter. `rebind_bootstrap` (mailbox 0/cycle 0 sentinel → live owner; refuses an already-owned move = no ownership theft) + `emit_bootstrap_intent` → `BatchWriter::cast(on_behalf = owner)`. Fire-and-forget (no ack/ledger/WAL/arbitration/callback); the move is the pre-write "parcel address", the lifecycle STEP stays post-write. Completes P3b's deferred `owner-consume`. | lance-graph-planner | 90 | LOW | **In PR** | 5 falsifiable probes (rebind 0→live anti-vacuity + no-theft + on-behalf cast + non-vacuous no-op silence); lance-free, builds without protoc. Persistence sink (drain→Lance 7 `mem_wal::WalAppender::append`) verified-but-gated (protoc missing + disk); knowledge doc `.claude/v3/knowledge/d-mbx-a6-owner-consume-and-persistence.md`; `E-KANBANMOVE-IS-THE-PARCEL-ADDRESS-STEP-IS-THE-DELIVERY-SCAN-1` |
| D-MBX-A6-P3d | persistence sink ORDERING CORE + durable-witness reshape + temporal layer-1 (the POST-write half). `lance_graph_planner::persist_sink`: two clock domains (async `persist_cast` no-owner-borrow → `DurableReceipt`; sync `apply_durable_step` no-await → `try_advance_phase`). Crash-durability: `DurableWitness{owner,cast_id,cycle,paired_move}` CO-LOCATED with the SoA payload in one generation via `DurableWrite::append(&witness,&payload)`; `scan_witnesses(from)` bounded replay seam returning `LandedWitness{coordinate,witness}`; `recover_and_apply(owner,landed,applied_through)` replays the pending tail in **durable-log order** (`DurableCoordinate::log_order`, NOT the resettable `cast_id`) with a durable **watermark** for cyclic-safe idempotence, returning `Recovered{applied,watermark}`; `StalePhase` = corruption above the watermark (sync path: safe-to-drop stale). `temporal::{LocalCausalRow, local_trajectories, local_trajectory_of}` = layer-1 CAUSAL deinterlacing (global interleaved log → per-owner local chain), composing with the existing layer-2 epistemic projection. Durability proof = `DurableCoordinate` (opaque `seq`, API-honest), never `LanceVersion`. | lance-graph-planner | 175 | LOW | **Merged** | #878 (merged; reshaped in place to the cycle/WAL model = P3e — `E-THE-DURABLE-UNIT-IS-THE-CYCLE-NOT-THE-CAST-ONE-WAL-WRITE-PER-SWEEP-1`; + the §2 sparse-delta storage ruling `E-COMPLETE-CYCLE-IS-PHYSICALLY-SPARSE-NOT-A-FULL-REWRITE-1`, RATIFIED/UNIMPLEMENTED); ordering/recovery CONTRACT probed (348 planner lib tests, clippy+fmt clean) — crash-durability NOT storage-proven (in-process fake, no real MemWAL/restart); review-hardened ×2 (Bugbot: cast_id-resets→durable-position order; Codex/CodeRabbit Critical: cyclic idempotence via durable watermark + negative control; cross-owner reject; concurrent-drain retryable receipt; bounded scan; contract-probe honesty); builds NO concrete `LanceShardSink`; generation-vs-per-cast seam (finding 5) surfaced for operator decision; `E-THE-PAIRED-MOVE-MUST-BE-DURABLE-CO-LOCATED-NOT-IN-MEMORY-ONLY-1` |
| D-MBX-A6-P4 | **Cycle loop-closure driver** (PLANNED): the seam that makes the merged `persist_sink` cycle/WAL bootstrap load-bearing at 64k. Closes `owners think over Vn → produce material updates emit sparse intents → planner collects/coalesces/seals (one WAL, Vn+1) + exposes the sealed paired-transition set → supervisor applies ONLY the sealed sparse transitions (represented owners advance one legal step; unrepresented owners byte-identical) → CognitiveWork runs the thought → owner_adapter casts next intent → loop`. **A DatasetVersion is global knowledge, NOT permission to advance every mailbox (sparse-cycle ruling).** Applied INLINE by the writer (no dataset re-read; NOT 64k async `drive_once`). Interim rule: ≤1 durable phase transition per owner per sealed cycle. Mints NO new types. Sub-deliverables P4a (drain+seal) / P4b (apply sealed sparse set) / P4c (CognitiveWork+cast round-trip) / P4d (wait-free emit) / P4e (recovery) / P4f (sparse routing scale 16k/64k, W2a-gated), probe-first. | lance-graph-supervisor | 400 | HIGH | **P4a–P4f Shipped (slice)** | `lance-graph-supervisor::cycle_driver` behind feature `cycle-driver` (optional one-way `lance-graph-planner` dep, verified acyclic; default build stays light). **P4a** `collect_casts`+`seal_cycle` (drain `BatchWriter` → `persist_cycle` → one WAL write / one `DatasetVersion` + sparse `SealedTransition` set). **P4b** `apply_sealed_transitions` (iterate ONLY the sealed sparse set; one legal `try_advance_phase`/represented owner; unrepresented byte-identical; interim ≤1/owner/cycle → `deferred`; unknown → `missing`; reads NO dataset). **P4c** `run_cognitive_work` (owners entering CognitiveWork run a pluggable thought seam → `owner_adapter::emit_bootstrap_intent` casts the next intent write-on-behalf → next cycle) **+ MUL-gate plug** `shade_owner`/`run_cognitive_work_gated[_over]` (the real MUL *gate* — `contract::mul::i4_eval::gate_decision_i4(qualia,mantissa)` → `KanbanColumn::advance_on_gate`, Flow→forward / Block→Prune-where-legal / Hold→rescheduled via `held_owners` — packaged as a bootstrap-sentinel `StrategyOutcome`; `mul_target` composed for the driver, mints no decision logic; **NOT the cognitive-shader-driver/MailboxSoA dispatch** — qualia/mantissa via a caller extractor bridging the deferred `MailboxSoaView::qualia()` seam, MailboxSoa contract UNCHANGED). **Review round (grain-of-salt, 2026-08-02):** retry-safe seal (`SealFailure` carries the byte-identical frozen cycle); restart-stable `stream_position` (= caller's durable `position_base` + CastId, `next_position_base` cursor — CastId alone was the P3d "cast_id is provenance only" trap); normal apply advances the per-owner recovery **watermark** with the phase (one rule with recovery — no replay/StalePhase after a crash); ≤1-move/owner enforced **pre-seal** (`HeldIntent`+`restage_held` — sealed set == applied set, recovery agrees; no seal-then-discard, no silent `moves.first()` truncation); mid-apply error returns the applied prefix `Err((partial,cause))`; Hold = reschedule not strand (`held_owners` + `_over` re-poll); `recover_fleet` partitions history once (O(history), not O(fleet×history)). **P4d** wait-free-at-the-cast-boundary (sequential pass; concurrent per-owner execution = the actor leg, honestly scoped) (an incomplete owner never blocks a completed one — no barrier). **P4e** `recover_fleet` (composes `persist_sink::recover_and_apply` per owner; per-owner watermark idempotence; partial-progress kept on error). **P4f** `CountingFleet` scale probe. `run_cycle` convenience. **19 lib tests** incl. the **64k/17 falsifier** (exactly 17 advance, 65 519 byte-identical, one WAL write, zero reads), failed-seal→byte-identical-retry, restart-stable positions across writer reconstruction, normal-apply-advances-watermark (crash → recovery replays NOTHING), held-move-lands-next-cycle + recovery-agrees, multi-move no-truncation, mid-apply prefix preservation, the **gate falsifier** (Flow casts + advances; Hold rescheduled and WOKEN on a later re-poll — the gate discriminates: three outputs for three inputs, absorbing-column no-successor), P4d unfinished-A-never-blocks-B (both represented), P4e idempotence + load-bearing-watermark negative control, P4f **O(dirty)-not-O(fleet)**; clippy+fmt clean. Mints NO domain types (reuses `SweepSlot`/`CycleFrame`/`KanbanMove`/`DatasetVersion`/`PersistError`/`StrategyOutcome`/`recover_and_apply`/`emit_bootstrap_intent`/`MailboxSoaOwner`). **Honesty ledger:** control-loop contract PROVEN (falsifiers over fakes) · actor-owned production wiring NOT proven (`MailboxFleet` HashMap = probe/registry fleet; bridging into `KanbanActor`-owned state open) · cognitive-shader-driver/SoA thought NOT proven (the gate is real, its inputs are extractor-fed) · durability FAKE (contract-probe `WalSink`, until `LanceShardSink`). Plan `.claude/plans/cycle-loop-closure-driver-v1.md`; `E-KANBANMOVE-IS-THE-PARCEL-ADDRESS-STEP-IS-THE-DELIVERY-SCAN-1` + `E-COMPLETE-CYCLE-IS-PHYSICALLY-SPARSE-NOT-A-FULL-REWRITE-1` + `E-D-MBX-SPINE-IS-STRAIGHT-TRACK-VERSION-IS-NOT-A-FLEET-STEP-SIGNAL-1` |
| D-MBX-A6-P3-M1 | `Tactic::requires() -> ThoughtMask` + `ThoughtField`/`ThoughtMask` (checklist-as-data keystone): 34 tactics declare their ThoughtCtx field-reads; `covered_by` = reliability-coverage gate | lance-graph-contract | 120 | LOW | **In PR** | #439; the panel-recalibrated keystone (extraction not construction); makes P1/P7/P11 derived; teeth-test asserts masks varied not stub |
| D-CLS-FM | `class_view`: FieldMask(u64 presence) + ClassView meta-DTO resolver trait + ClassProjection (the class flies ABOVE the SoA; labels resolved late from OGIT cache, zero in the bytes) — extends ObjectView, reuses class_id | lance-graph-contract | 270 | LOW | **Shipped** | #441 D-CLS contract foundation; OD-gates ratified; presence!=semantics (C2); N3 stable positions; 3 teeth-tests |
| D-CLS-RES | `class_resolver`: `RegistryClassView` impls `ClassView` over the live OntologyRegistry — the ontology-side 'parser' (class_id -> shape, DOLCE resolved LATE via classify_odoo from the cache URI, memoized over the O(n) registry scan) | lance-graph-ontology | 200 | LOW | **Shipped** | #441 D-CLS; makes the contract trait live; field-set supplied (D-CLS audit deferred); 4 teeth-tests |
| D-CLS-SIG | `class_signature`: deterministic structural-signature audit of curated OdooEntity consts (FNV-1a over kind+field-hist+method-hist+state-machine) -> shape-family group-by + `object_view()` derives the real ObjectView bit-basis (fills the D-CLS-RES placeholder) | lance-graph-ontology | 230 | LOW | **Shipped** | #441 D-CLS; the HONEST D-CLS-3 (group-by-on-structural-hash, NOT aerial-cluster vaporware, classes.md:43); 4 teeth-tests over real l1 data |
| D-CLS-AUDIT | `class_signature` corpus audit: `curated_entities()` (all 15 l-lanes, 64 consts) + `corpus_summary()` + falsifiable test that the real curated corpus collapses entities->fewer shape-families (classes.md:42 CONFIRMED on real data, not asserted) | lance-graph-ontology | 90 | LOW | **Shipped** | #441 D-CLS Wave-2 input; +clippy fix (unused FieldMask import in class_resolver) |
| D-CLS-RENDER | `ClassView::render_rows` + `RenderRow{label,predicate}` — the off-bits-skipped render surface (C2 presence-only; template-agnostic, askama engine deferred to its own crate-Wave) | lance-graph-contract | 50 | LOW | **Shipped** | #441 D-CLS; the render LOGIC (classes.md:49), not the engine; +doc-lint fix |
| D-WIKI-HHTL-1 | `contract::hhtl::NiblePath`: the 16ⁿ Abstammung bucket router (subClassOf nibble path, bit-shift O(1), `root`/`child`/`basin`/`parent`/`is_ancestor_of`) + `FieldMask::inherit` (mask-inherits-as-delta). DOLCE-agnostic (`basin: u8` = dolce_id 0..3, resolved through the cache — NO enum); multi-parent = facet bit in the same mask, NOT a 2nd path. The downstream router #438 names. | lance-graph-contract | 155 | LOW | **In PR** | Wikidata-HHTL slice 1 = the 16ⁿ router (hub-side); reuses #441 FieldMask; convergent with D-ARM-14 (firewall preserved). 4 teeth-tests; 501 contract lib green. See FINDING D-CLS↔D-ARM-14 (EPIPHANIES). |
| D-WIKI-HHTL-2 | `wikidata_hhtl`: the N4 second-domain falsifier — `WikidataClass` (curated real QIDs: human/person/city/film/tv-series/event) routed through the SAME class-meta-DTO: `nibble_path()` (basin=cache dolce_id, NO enum), `presence_mask()`=FieldMask, `signature()`=StructuralSignature over the canonical property-set, `dcls_triple()`=(ClassId,StructuralSignature,FieldMask), + `WikidataClassView` impls the #441 `ClassView`. | lance-graph-ontology | 290 | LOW | **In PR** | Wikidata-HHTL slice 2; classes.md N4 CONFIRMED on data: corpus collapses to fewer shape-families (film≡tv-series twin), triple shape domain-independent, ClassView resolves Wikidata unchanged, subclass inherits path+mask-as-delta. Reuses contract::hash::fnv1a. 5 teeth-tests; 245 ontology lib green. Deferred: the 115M streaming load (separate plan). |

---

## bindspace-singleton-to-mailbox-soa-v1 — dissolve `Arc<BindSpace>` into per-mailbox `MailboxSoA<N>`

Plan path: `.claude/plans/bindspace-singleton-to-mailbox-soa-v1.md`. Epiphany `E-MAILBOX-IS-BINDSPACE`. Migration of the shared singleton address space into mailbox-owned ephemeral thoughtspace (LE-contract SoA columns); drops the 64 KB `Vsa16kF32` `cycle` plane.

| D-id | Title | Crate(s) | ~LOC | Risk | Status | PR / Evidence |
|---|---|---|---|---|---|---|
| D-MBX-1 | add migrated columns (`edges`/`qualia`/`meta`/`entity_type`) to `MailboxSoA<N>` behind `mailbox-thoughtspace` feature | cognitive-shader-driver | 120 | MED | **Queued** | gated on D-CE64-MB-1-impl + PR-NDARRAY-MIRI-COMPLETE |
| W3+W4a | atomic read/write shim (`backing::{BackingStore,BackingStoreWrite}`) — `driver.run()` keeps ONE body, `mailbox-thoughtspace` (default-OFF) flips substrate singleton→`MailboxSoA`; 6 reads re-pointed; W2 differential proves bit-identity; firewall lint + field-isolation + footprint gates | cognitive-shader-driver | 600 | MED | **In PR** | branch `claude/bindspace-mailbox-soa-w3-w4a`; default 97+2+2 tests, feature 98+2+2+4; clippy/fmt clean; `unbind_busdto` C5 downgrade feature-gated (cycle plane never migrated). Plan `bindspace-mailbox-soa-w3-w4a-impl-v1.md` |
| D-MBX-2 | move `engine_bridge` per-row read/write surface onto mailbox rows; `cycle` plane becomes a transient local | cognitive-shader-driver | 180 | MED | **Queued** | blocked on D-MBX-1 + OQ-1 (content-ref shape) |
| D-MBX-3 | `ShaderDriver` holds a sea-star of mailboxes; kill the `BindSpace::zeros(4096)` singleton in `serve.rs` | cognitive-shader-driver | 160 | HIGH | **Queued** | blocked on D-MBX-2 + OQ-2 (temporal/expert fold) |
| D-MBX-4 | death → SPO-G quad + Lance tombstone-witness (link-integrity back-pointer) | cognitive-shader-driver + Lance | 200 | HIGH | **Queued** | blocked on D-MBX-3 + Zone-2 persistence |
| D-MBX-5 | delete `BindSpace` singleton + `Vsa16kF32` `cycle` plane; remove feature gate | cognitive-shader-driver | 80 | MED | **Queued** | blocked on D-MBX-4 + OQ-4 (CLAUDE.md "The Click" doctrinal update) |
| D-MBX-6 | `ThoughtStruct` = transparent hot/cold view over SurrealDB container table(s) (same SoA both tiers; ~64k–256k hot ceiling, ~6 KB/thought) | cognitive-shader-driver + surreal_container | 220 | HIGH | **Queued** | blocked on D-MBX-3 + surreal_container unblock (BLOCKED A/B/C/D) or callcenter Zone-2 |
| TD-RESONANCEDTO-DUP-1 | dedup the two `ResonanceDto` (thinking-engine) | thinking-engine | 60 | LOW | **Deferred** | user 2026-05-27 — fold into D-MBX-2 |

---

## odoo-savant-reasoners-v2 — reshape: `Reasoner` trait → typed composition over `CausalEdge64` + `Tactic` + `callcenter/role_keys`

Reshape of v1 (shipped PR #420). v1's `Reasoner` trait surface fails CLAUDE.md "P-1 The Click" + "P0 AGI-as-glove" litmus tests; v2 routes the canonical path through the agnostic substrate that already exists (CausalEdge64 + Tactic + 33-TSV atoms + role-key catalogues). v1 stays under `legacy-reasoner` feature with `#[deprecated]` until woa-rs migrates. Plan path: `.claude/plans/odoo-savant-reasoners-v2.md`. Driver epiphany: `E-SAVANT-COMPOSITION-1`.

| D-id | Title | Crate | Lines | Conf | Status | Notes |
|---|---|---|---|---|---|---|
| D-ODOO-SAV-5a | `SavantPattern` + `TacticInvocation` + `EdgeEmissionSpec` + `AtomTouchMask` primitives (Group D, zero-dep, in contract) | lance-graph-contract | 200 | HIGH | **Queued** | additive — ships with this plan + INTEGRATION_PLANS prepend + this STATUS_BOARD section + EPIPHANIES entry (board hygiene) |
| D-ODOO-SAV-5b | `callcenter/role_keys.rs` with 25 disjoint Vsa16kF32 slices + lookup-by-enum + slice-allocation manifest (Group E) | lance-graph-callcenter | 250 | HIGH | **Queued** | parallel with 5a — independent; coordinate disjoint slice range vs `grammar/role_keys.rs` |
| D-ODOO-SAV-5c | 25 `SavantPattern` consts drawn from `.claude/odoo/savants/<N>.md` slot 1/4 + `.claude/odoo/L*.md` business semantics (Group F) | lance-graph-callcenter | 600 | MED | **Queued** | blocked on 5a + 5b; likely one D-id per savant in a Wave if translation is large; 14 NEEDS-INPUT savants ship pattern + emission spec only |
| D-ODOO-SAV-5d | `#[deprecated]` + `legacy-reasoner` feature gate + migration pointers on v1 `Reasoner` trait + 4 `*Reasoner` impls + `SavantConclusion` + `SavantSuggestion` + `build_conclusion` (Group G) | lance-graph-contract + lance-graph-callcenter | 120 | HIGH | **Queued** | blocked on 5c (so the migration pointer names a real target); removal in a follow-up after woa-rs migrates |
| D-ODOO-SAV-5e | End-to-end test: FiscalPositionResolver `SavantPattern` over a synthetic ontology fixture → expected `CausalEdge64` row (SPO + NARS truth + v2 signed mantissa); the proof the reshape works | lance-graph-callcenter tests | 150 | MED | **Queued** | ships with 5c completion as the round-trip proof; uses `CausalEdge64::pack_v2` per `I-LEGACY-API-FEATURE-GATED` |

---

## odoo-business-logic-blueprint-v1 — typed Odoo entity DTOs as the substrate for OGIT → OWL → DOLCE → FIBU/FIBO normalization + JITson / recipe codegen

PREREQUISITE for `odoo-savant-reasoners-v2` Group F (per `E-SAVANT-COMPOSITION-1`). Establishes the typed `OdooEntity` + sub-types layer that the inheritance chain operates on — replaces today's ad-hoc string-keyed maps against `model_name`. Both passes (L-docs first as curated filter, Odoo source extraction second as exhaustive backing). All 15 lanes (L1–L15). Plan path: `.claude/plans/odoo-business-logic-blueprint-v1.md`.

| D-id | Title | Crate | Lines | Conf | Status | Notes |
|---|---|---|---|---|---|---|
| D-ODOO-BP-1a | `OdooEntity` + sub-types (`OdooField`/`OdooMethod`/`OdooDecorator`/`OdooStateMachine`/`OdooConstraint`/`OdooProvenance`) — zero-dep, const-only, no serde | lance-graph-ontology | 300 | HIGH | **Queued** | ships with plan + INTEGRATION_PLANS prepend + this STATUS_BOARD section (board hygiene); additive — zero churn to existing call sites |
| D-ODOO-BP-1b | L-doc projection: one `OdooEntity` const per entity, 15 lanes, per-lane module `odoo_blueprint::l{1..15}`, provenance=Curated with line-range citations | lance-graph-ontology | 2500 | HIGH | **Queued** | blocked on 1a; ships in Waves (L1-L5, L6-L10, L11-L15), one subagent per lane (Sonnet, mechanical prose→const projection); ~5 entities/lane average × 15 lanes ≈ 75-200 consts |
| D-ODOO-BP-1c | Wire OGIT classifier to take `&OdooEntity` (replaces string-keyed `resolve_odoo`); uses field/method semantics for richer dispatch; covers 0x63/0x90 from PR #414 | lance-graph-ontology + lance-graph-callcenter::family_table | 250 | HIGH | **Queued** | blocked on 1b; parallel with 1d/1e |
| D-ODOO-BP-1d | Wire OWL hydrator to take `&OdooEntity`: relational fields → edges, computed fields → SHACL-equivalent constraints, decorators → axioms | lance-graph-ontology | 350 | MED | **Queued** | blocked on 1b; parallel with 1c/1e |
| D-ODOO-BP-1e | Wire DOLCE classifier + FIBU/FIBO alignment to take `&OdooEntity`; closes D-ODOO-SAV-2's `None`-class alignment for stock.* / analytic.distribution.model / account.account.tag over typed input | lance-graph-ontology | 200 | HIGH | **Queued** | blocked on 1b; parallel with 1c/1d |
| D-ODOO-BP-1f | Odoo source extraction tool: tree-sitter Python AST → candidate `OdooEntity` consts with Confidence=Extracted; validates + extends 1b's curated set | tools/odoo-blueprint-extractor/ | 800 | MED | **Queued** | blocked on 1b/c/d/e; conflicts (curated vs extracted) flag for ratification, default to curated |
| D-ODOO-BP-1g | Wire JITson → recipes: `jit::JitCompiler` compiles `Tactic` kernels parameterized by `(&OdooEntity, AtomTouchMask)`; produces DTO-ish NARS that lands in shader-driver | lance-graph-contract::jit + thinking-engine | 400 | MED | **Queued** | blocked on 1c/d/e; proof-of-concept on FiscalPositionResolver, the rest follow in `odoo-savant-reasoners-v2` Group F |
| D-ODOO-STYLE-1 | `style_recipe.rs` — Phase 1 D-Atom interpretation step: typed Odoo SoA → `OdooStyleRecipe` cognitive fingerprints (12 DAtom basis, 7-rule cascade, FNV-1a recipe_id, never stored back as triples) | lance-graph-ontology::odoo_blueprint | 746 | HIGH | **Shipped** | commit `feb8be54` (PR #433 merged); 13/13 tests; DAtom::ALL discriminant-order pinned; OdooStyleRecipe != contract::recipe::StyleRecipe (documented) |
| D-ODOO-OP-1 | `op_emitter.rs` — Phase 2 bucket-dispatch codegen: `bucket_corpus` groups OdooStyleRecipe by OdooMethodKind; `emit_op_dispatch` emits compilable Rust (RECIPE_* consts + per-kind Op structs + static Op slices); deterministic, recipe_id dedup collapses identical DAtom profiles | lance-graph-ontology::odoo_blueprint | 400 | HIGH | **Shipped** | commit `63f3e2ca`; 12/12 tests; zero-dep emitted output; 230/230 existing tests green |

---

## streaming-arm-nars-discovery-v1 — upstream proposer leg into the SPO substrate (20K-200K rows/window pair-stats + optional Aerial+ → NARS-truth → SpoStore hypothesis test → council ratification → op_emitter codegen)

The missing UPSTREAM discovery leg. Today's proposers (curated L-docs + AST-extracted Odoo source) are bounded by the literal artifact; this plan adds runtime-tabular-data ARM discovery, gated through the epiphany-brainstorm-council before reaching the deterministic codegen path. Plan: `.claude/plans/streaming-arm-nars-discovery-v1.md`. Handover: `.claude/handovers/2026-05-29-2030-arm-discovery-author-to-impl.md`.

| D-id | Title | Crate | Lines | Conf | Status | Notes |
|---|---|---|---|---|---|---|
| D-ARM-1 | `ProvenanceTier::{Curated,Extracted,ArmDiscovered,Ratified,Conjecture}` enum + ordering | lance-graph-contract | 50 | HIGH | **Queued** | blocks all other D-ARM-*; additive |
| D-ARM-2 | `Proposer` trait + `CandidateRule` carrier + `WindowMetadata` | lance-graph-contract | 100 | HIGH | **Queued** | blocks D-ARM-3, D-ARM-9. D-ARM-13 shipped **local mirrors** (`rule::{CandidateRule, Proposer, Item}`) ahead of this — see **TD-ARM-CARRIER-FORK**: re-export via `pub use` when this lands (firewall allows path-dep on zero-dep contract). Field set diverges — local carries bare `n: u32`, this plans `WindowMetadata`; reconcile (recommend `n: u32`) so the shape matches. |
| D-ARM-3 | Pair-stats proposer (default trunk, deterministic, k² pair counters per window) | lance-graph-arm-discovery::proposer::pair_stats | 400 | HIGH | **Queued** | depends on D-ARM-1/2/7; blocks D-ARM-12 |
| D-ARM-4 | ARM-truth → NARS-truth translator + Odoo `FeedProjector` impl | lance-graph-arm-discovery::translator | 200 | HIGH | **Partially shipped (branch)** | The translator substance landed early inside D-ARM-13: `translator::{arm_to_nars, NarsTruth, CandidateTriple, FeedProjector}` (verbatim paper §2/§3.3 mapping, 35/35 tests). REMAINING: the real Odoo `FeedProjector` (currently a `DebugProjector` stub emitting `implies`) + contract homing on D-ARM-1/2. Depends on D-ARM-1/2. |
| D-ARM-5 | Hypothesis test: SpoStore round-trip, NARS revision, contradiction commit per The Click | lance-graph-arm-discovery::hypothesis | 350 | MED | **Queued** | depends on D-ARM-4; verifies `spo::truth::Contradiction` primitive exists |
| D-ARM-6 | `RatificationQueue` ring buffer + corrections-to-#434 spec PR (`discovery_arc D=8`, `discovery_origin u8`) | lance-graph-arm-discovery::queue + #434 spec follow-up | 200 + spec | MED | **Queued** | depends on PR #434 D-MBX-A3 landing |
| D-ARM-7 | Jirak-2016 weak-dependence significance thresholds (mandatory Stage A floor) | lance-graph-arm-discovery::jirak | 150 | HIGH | **Queued — HARD PREREQUISITE** | blocks D-ARM-3; cites I-NOISE-FLOOR-JIRAK. **ISSUE ARM-JIRAK-FLOOR (2026-05-30, 3-savant review):** D-ARM-13 ships the Aerial proposer with NO Jirak floor (classical `min_support`/`min_confidence` only). MUST land before D-ARM-5 wires the proposer to a live `SpoStore`, else the substrate calcifies on thin-but-frequent noise (plan §11.1). **ENGINE EXISTS:** `jc::jirak` (Jirak-Cartan Pillar 5) is the weak-dependence Berry-Esseen rate (`n^(p/2-1)`); this deliverable is the *gate function* (rule → significant?) that derives its threshold from it — NOT a from-scratch Jirak impl. See E-ARM-JC-RESOLVES-BOTH-SEAMS + `splat-codebook-aerial-wikidata-compression.md`. |
| D-ARM-8 | `Feed` + `FeedProjector` + window-size config + Odoo `account.move` projector example | lance-graph-arm-discovery::feed | 250 | MED | **Queued** | depends on D-ARM-2 |
| D-ARM-9 | Aerial+ IPC client (feature-gated `arm-aerial`, NDJSON over Unix socket) | lance-graph-arm-discovery::proposer::aerial_ipc | 200 | MED | **Superseded by D-ARM-13** | The native in-process Aerial+ transcode (D-ARM-13, branch `claude/jolly-cori-clnf9`) replaces the need for the Python IPC client. The determinism-boundary rationale the IPC was designed for (keep the nondeterministic autoencoder out of the Rust path) is now met in-process via seed (`aerial::Rng`) + `aerial` feature gate + workspace `exclude`. Keep this row ONLY if a Python-only Aerial variant is later required; otherwise close as Abandoned-by-replacement. |
| D-ARM-10 | `op_emitter::bucket_corpus` ratification filter (`confidence ≥ Ratified`) + 2 tests | lance-graph-ontology::op_emitter | 30 | HIGH | **Queued** | depends on D-ARM-1 |
| D-ARM-11 | `style_recipe.rs` rule 8 — ArmDiscovered backing adds `DAtom::Compute` weight 2 (provisional) | lance-graph-ontology::style_recipe | 80 | MED | **Queued** | depends on D-ARM-1 |
| D-ARM-12 | End-to-end pipeline test + bench (synthetic Odoo feed → all 5 stages → council micro-batch) | lance-graph-arm-discovery::tests + benches | 400 | MED | **Queued** | depends on Waves 1-6; informs OQ-ARM-2 + OQ-ARM-7 |
| D-ARM-13 | **Aerial+ Rust transcode — deterministic codebook-probe backend** (float-free). The paper's `f32` denoising autoencoder is REPLACED by an integer `CodebookDistance` oracle (palette256 distance, ρ=0.9973 vs cosine): the reconstruction probe is a codebook top-k, not a softmax over float weights. Integer evidence counts + ppm gates + `TruthU8` (= CausalEdge64 wire). `AerialProposer` impl of `Proposer`. Count loop is a row-bitset SoA (`RowMasks`) → AND+popcount, routed through `ndarray::simd::U64x8` under the `ndarray-simd` feature. | lance-graph-arm-discovery::aerial | ~1.1K | HIGH | **Shipped (branch)** | branch `claude/jolly-cori-clnf9`; standalone zero-dep crate (excluded); **33/33** tests + clippy `-D warnings` clean on BOTH default (scalar) and `--features ndarray-simd`; **zero f32 in the discovery path** (audit), float only at the `TruthValue`/`Triple` serialization edge. Bitwise-deterministic ⇒ joins the trunk; the nondeterminism firewall + D-ARM-9 IPC rationale are moot. SIMD target-cpu caveat: real AVX-512/AMX kernels need `-C target-cpu=native`/`x86-64-v4`. v1 (autoencoder) superseded per the user's no-float directive. |
| D-ARM-14 | **Splat-codebook oracle + Wikidata skeleton discovery** — wire the certified jc splat codebook into aerial as the `CodebookDistance` oracle, discover OWL/DOLCE+ SPO HHTL classes + basins, drive the `wikidata-hhtl-load.md` deterministic compression (skeleton + basins + CAM-dedup + thin rows). | lance-graph-arm-discovery::aerial + crates/jc + wikidata loader | ~? | MED | **In progress** | **Phase 1 (branch `claude/jolly-cori-clnf9-darm14`):** the two aerial-side seams — `aerial::TopKDistance` (the sparse splat-top-k `CodebookDistance` the 10000² BLASGraph splat actually emits; top-k per node, not a dense table) + `aerial::ontology::{DolceCategory, OntologyProjector}` (DOLCE 4-facet skeleton → `rdfs:subClassOf`/`rdf:type` SPO). End-to-end test: splat top-k → aerial discovers `occupation→DOLCE-class` → projects the skeleton triple. 41/41 + clippy clean (default + `ndarray-simd`), zero-dep. Float still OFFLINE in jc only (`ewa_sandwich`+`sigma_codebook_probe` ρ=0.9973+`pflug` Lε); aerial online path integer. **Phase 2 (branch `claude/jolly-cori-clnf9-darm14-p2`):** the proposer→hub landing. (a) `OntologyProjector::dolce_id()` — emits the stable `dolce_id` u8 (= basin nibble) the hub routes by, NOT a hardcoded IRI (the OD-DOLCE alignment #442 deferred to this lane; basin ordering already matches `dolce_id::{ENDURANT=0..}`). (b) gated worked example `tests/wikidata_landing.rs` (`--features landing`, opt-in `dev-dep lance-graph-contract` à la jc): splat top-k → aerial recovers all 6 DOLCE basins → lands each on the REAL merged `contract::hhtl::NiblePath` (16ⁿ router, #442) + `class_view::FieldMask` (+`inherit`) + `hash::fnv1a_str` signature. CONFIRMED on data: corpus collapses 6→5 families (film≡tv-series twin), human⊂person inherits path + mask-as-delta, basin preserved. 42/42 default (zero-dep) + landing test green, clippy clean both. Rebased onto post-#442 main; the inline-nibble stand-in swapped for the real `NiblePath`. **Remaining:** real jc/blasgraph splat producing the lists; the ndjson→`WikidataClass` loader; gated on D-ARM-7 (`jc::jirak`). Map: `splat-codebook-aerial-wikidata-compression.md`; E-ARM-JC-RESOLVES-BOTH-SEAMS. |
| D-ARM-SYN-1 | Add `Implies`/`CoOccursWith` to `ruff_spo_triplet::Predicate` closed vocabulary (+ `Provenance` tier) so ARM rules load through the same `parse_triples` ndjson path as the static extractor | ruff/ruff_spo_triplet | 40 | MED | **Queued** | council-gated (deliberate ontology change); blocks SYN-2; see `.claude/knowledge/aerial-arm-ruff-spo-codegen-synergies.md` §1 |
| D-ARM-SYN-2 | `CandidateRule → ruff_spo_triplet::ModelGraph` adapter so the Aerial runtime-data leg joins the `ruff_python_dto_check` static-AST leg in one graph before `expand()` | lance-graph-arm-discovery + ruff_spo_triplet | 120 | MED | **Queued** | depends on SYN-1; synergy doc §2 |
| D-ARM-SYN-3 | Calibrate `ProvenanceTier::ArmDiscovered` `(f,c)` below the `op_emitter` ratification gate + below static `Inferred (0.85,0.75)` so un-ratified ARM truth is council-visible but codegen-filtered | lance-graph-contract + lance-graph-ontology::op_emitter | 30 | MED | **Queued** | depends on D-ARM-1 + SYN-1; synergy doc §3/§4 |
| **D-CHESS-BRINGUP-1** | **Chess-into-OWL falsification slice** — encode 3-5 opening positions as OWL/ttl (meaning in CONTENT, no chess-special SoA field), run `lance-graph-arm-discovery::AerialProposer` (the now-shipped #436 Rust transcode) over it, see whether GM-flavored *legal* candidates fall out, AND whether chess needs columns Odoo's SoA didn't have. The cognitive-risc-core/classes spec's emphatic **N4 freeze-time non-negotiable** — falsifies/confirms "one SoA serves all" cheaply on a board, before the WAL freezes. Council R2+R4 verdict 2026-05-30: this is FIRST, not a peer option. | lance-graph-arm-discovery (read) + new crate `chess-bringup-test` | ~300 | HIGH | **Queued** | NEW (council recalibration 2026-05-30). NOT in scope for branch `claude/activate-lance-graph-att-k2pHI` (per R1 — needs its own branch + freeze-decision authority). Unblocked by #436's Aerial+ shipping in Rust (user-flagged 2026-05-30 "aerial+ has been transcoded and is now a lance-graph-* crate"). Cross-ref `cognitive-risc-core.md` §"The bring-up test"; `cognitive-risc-classes.md:66` N4; `post-438-integration-options-v1.md` §1 Option G. |

---

## odoo-classes-bitmask-render-v1 — bounded-weekend ClassId + FieldMask + per-class askama templates (Aerial+ discovers ~10-15 shape-families from 66 OdooEntities; presence-bitmask render path)

The bounded-weekend fix `cognitive-risc-classes.md:56-57` prescribes (discriminator + parent-pointer + parent-walking; full machinery deferred). 4-way `DolceCategory` consolidation + `ClassId(u16)` hook + per-class `FieldPositionTable` + `FieldMask(u64)` + per-class askama templates. **All deliverables `Blocked-on-OD` until spec owner ratifies OD-DOLCE-CANONICAL, OD-CLASSID-WIDTH, OD-CLASSID-VS-ENTITYKIND, OD-TEMPLATE-ENGINE.** Plan: `.claude/plans/odoo-classes-bitmask-render-v1.md`.

| D-id | Title | Crate | Lines | Conf | Status | Notes |
|---|---|---|---|---|---|---|
| **D-CLS-1** | Canonical `DolceCategory` in `lance-graph-contract` + re-exports from 3 sites + `From<DolceCategory> for DolceMarker` | lance-graph-contract + 3 modified | 80 | HIGH | **Blocked-on-OD** | Wave 1A, Sonnet. Additive per C6. Arm-discovery uses local newtype + TryFrom (zero-dep stance preserved) |
| **D-CLS-2** | Structural-signature audit of 66 OdooEntities → `.claude/knowledge/odoo-66-structural-signatures.psv` | lance-graph-ontology (read only) | 230 | HIGH | **Blocked-on-OD** | Wave 1B, Sonnet. Read-only emit; BLAKE3-128 truncated u64 per-entity hash |
| **D-CLS-3** | Aerial+ structural-hash → ~10-15 candidate shape-families + ratified `CANONICAL_CLASS_TABLE` | lance-graph-arm-discovery (example) | 350 | MED | **Blocked-on-OD** | Wave 2A, **Opus**. SPEC-OWNER GATE after output: names + ratifies clusters |
| **D-CLS-4** | New `lance-graph-ontology-render` crate skeleton + askama dep + `exclude=` workspace entry | new crate | 70 | HIGH | **Blocked-on-OD** | Wave 1C, Sonnet. Standalone like bgz17/deepnsm |
| **D-CLS-5** | `ClassId(u16)` newtype + `UNCLASSIFIED` const in `lance-graph-contract::cognition::entity` | lance-graph-contract | 40 | HIGH | **Blocked-on-OD** | Wave 3A, Sonnet. The N1 hook |
| **D-CLS-6** | `class_id: ClassId` field on `OdooEntity` + back-fill 66 consts via ratified CANONICAL_CLASS_TABLE | lance-graph-ontology (mod + 15 lanes + new CLASS_TABLE.rs) | 260 | HIGH | **Blocked-on-OD** | Wave 3B, Sonnet. Mechanical edit across 15 lane files |
| **D-CLS-7** | `FieldMask(u64)` + `FieldPositionTable` (N3 append-only positions) + per-class width audit | lance-graph-contract (new field_mask.rs) + lance-graph-ontology (CLASS_TABLE extend + class_audit.rs) | 250 | HIGH | **Blocked-on-OD** | Waves 3C + 3D + 3E split (5 Sonnet agents in Wave 3 total) |
| **D-CLS-8** | Per-class askama templates (~10-15 .txt.j2) + `render(entity, mask) -> String` + per-class smoke tests | lance-graph-ontology-render (lib + templates + tests) | 510 | MED | **Blocked-on-OD** | Wave 4 (3 Sonnet agents — templates, dispatch, tests) |
| **D-CLS-9** | Integration test 66 entities × class templates + C2 mutant-mask test + mask-density audit report | lance-graph-ontology-render (tests + audit + snapshots) | 2,310 | HIGH | **Blocked-on-OD** | Wave 5A, **Opus**. Bulk LOC is 66 generated snapshots + per-class density report |

---

## wikidata-lazy-spine-hydration-v1 — the NiblePath-keyed tiered hydration manager + addressing (the "agnostic lazy world-spine" runtime)

The one missing runtime piece behind the converged delta-card / world-spine vision (`delta-card-addressing-integration-map.md`, `agnostic-lazy-world-spine.md`). Plan: `.claude/plans/wikidata-lazy-spine-hydration-v1.md` (9 D-ids, authored by the W1 wave worker). All gated on D-ARM-7 (Jirak floor) before any hydrated rule writes a live store; firewall (aerial = zero-dep proposer, hub owns contract/ontology) preserved.

| D-id | Deliverable | Crate(s) | LOC | Conf | Status | Notes |
|---|---|---|---|---|---|---|
| D-LWS-1 | Sparse radix range-delegation register (path-compressed trie over the frozen ontology; occupied branch points only; reuses `NiblePath` as the address — never re-encodes identity) | lance-graph-contract / -ontology | ~? | MED | **Queued** | partition-as-address; 27-bit floor with ~0-bit row |
| D-LWS-2 | Delta-card value model (`reconstruct = deck ⊗ delta`; per-entity surprise as a `FieldMask` delta over the inherited archetype; modal member = empty card) | lance-graph-contract | ~? | MED | **Queued** | built on `FieldMask::inherit` |
| D-LWS-3 | RISC compose-cache + per-predicate composability flag (store generators, compose ≤7-hop closure via `ComposeTable`/`mxm`; dissolves the hub problem) | lance-graph + bgz-tensor | ~? | MED | **Queued** | generators=continuant/cold, composed=occurrent/evictable |
| D-LWS-4 | I/P/B frame model over Lance versioning (I=frozen radix+base, P=append, B=compose-cache, GOP=compaction) | lance-graph | ~? | MED | **Queued (spike)** | R2: repo wires dataset-level `VersionedGraph`, not fragment-level — fragment GOP is a NEW spike |
| D-LWS-5 | **The `NiblePath`-keyed tiered hydration manager** (THE missing piece): hot `MailboxSoaView` ↔ cold `VersionedGraph`, address-not-join, agnostic SoA, carries CE64+witness arc; write-refusal until D-ARM-7 | lance-graph | ~? | MED | **Queued** | centerpiece; D-ARM-7 write-refusal acceptance test |
| D-LWS-6 | Foveated prefetch cascade (`HhtlCache::route` Skip/Attend/Compose/Escalate decides periphery prefetch into the 256K envelope) | lance-graph + bgz-tensor | ~? | MED | **Queued** | the Google-Maps tile prefetch |
| D-LWS-7 | Eviction on the DOLCE continuant/occurrent 1-bit (`dolce_id==PERDURANT` ⇒ occurrent ⇒ evictable; 4-facet axis preserved, residence bit derived) | lance-graph | ~? | MED | **Queued** | the perm/temp residence policy |
| D-LWS-8 | Probe harness — runs the 3 falsifiers (Louvain-CLAM locality, delta-card residual, compose hit-rate) on real `data/ontologies/*.ttl` + fixtures; PRODUCES the gates | crates/jc + lance-graph | ~941 | HIGH | **Probe-1 SHIPPED** | `jc/examples/ontology_locality_probe.rs` RUN: **locality 98.6%, max fan-out 3 (≤16), Q=0.325 → PASS** on real ontologies (not yet Wikidata). Probes 2-3 queued. |
| D-LWS-9 | DEFERRED full Wikidata 115M load (skeleton+basins+CAM-dedup+thin rows) | wikidata loader | ~? | LOW | **Deferred** | gated on all 3 probes PASSED + D-ARM-7; CONJECTURE (no dump on disk) |

## Markov substrate clarification (markov_soa / EW64) — three-Markovs taxonomy

| D-id | Deliverable | Crate(s) | LOC | Conf | Status | Notes |
|---|---|---|---|---|---|---|
| D-MKV-SOA | `arigraph::markov_soa` — the Markov *wave* (AriGraph cold-path chain promoted to hot-path SoA); vocabulary-agnostic `SpoRanks{u16}` + `SoaWavePrimer` + `WaveProjection::best_guess_match(injected dist)`; the "hybrid+ autocomplete" #2 proposer (dark-horse) | lance-graph::graph::arigraph | ~230 | MED | **Shipped (branch, unverified-offline)** | moved out of deepnsm (SoC fix); match = AriGraph's own cam_pq, language stays upstream; 4 tests written, core doesn't build in sandbox → verify on full checkout. Findings: three-Markovs, markov_soa-IS-AriGraph |
| D-EW64-NOTE | `MailboxSoaView` doc note: `EpisodicWitness64` = AriGraph in the mailbox SoA view (the particle; cold→hot); deferred accessor (qualia-pattern) | lance-graph-contract::soa_view | ~20 | HIGH | **Shipped (branch)** | verified (contract builds, 3/3 soa_view tests); EW64 not yet a code symbol — P2 of three-Markovs ordering |

---

## Update protocol

When a deliverable ships:
1. Edit this file's Status column in place for the row → **Shipped**.
2. Fill in PR / Evidence column with the merge commit or PR #.
3. Append a new section to `PR_ARC_INVENTORY.md` (Added / Locked /
   Deferred / Docs / Confidence).
4. Update `LATEST_STATE.md` (Recently Shipped PRs + Current Inventory
   if types change).

When a deliverable moves phase (e.g. Queued → In progress → In PR):
1. Edit Status column in place. Don't reorder rows.
2. If the move reflects scope correction, also update
   `INTEGRATION_PLANS.md` Status line for the parent plan.

When a new deliverable is added to a plan:
1. Append a new row at the bottom of the plan's section.
2. D-id is sequential in the plan (D12, D13, etc.).
3. Original scope becomes immutable once committed.

When a deliverable is abandoned:
1. Edit Status → **Abandoned**. Don't remove the row.
2. Cite the replacement in Notes.

## D-EW64-3 / D-EW64-4 (2026-06-01, autoattended)

| D-id | deliverable | status | evidence |
|---|---|---|---|
| D-EW64-3 | `EpisodicEdges64::{coldest, contains}` — MRU cold-tier read surface | In PR | contract lib 545 green; clippy clean |
| D-EW64-4 | `DemotionSink` trait + `promote_into` — hot→cold exit seam (impls gated OQ-11.6) | In PR | contract lib 545 green; clippy clean |

---

## identity-architecture-exists-vs-needs-v1 — structured NodeGuid + frugal north-star OGAR mint

Plan path: `.claude/plans/identity-architecture-exists-vs-needs-v1.md`. Epiphanies: E-IDENTITY-WHITEBOX-1, E-OGAR-NORTHSTAR-1. Rides in the open identity PR on `claude/nice-edison-g4rhhl`.

| D-id | Title | Crate(s) / repo | ~LOC | Risk | Status | PR / Evidence |
|---|---|---|---|---|---|---|
| D-IDENTITY-1 | `identity::NodeGuid` (UUIDv8) + `NiblePath::from_packed` — byte layout, version/variant gates, field-isolation matrix | `lance-graph-contract` | ~250 | LOW | **Shipped** | Phase A; +15 contract tests, clippy-D clean |
| D-IDENTITY-2 | Frugal north-star mint: dedup-by-URI global template id + `entity_type↔NiblePath` bijection pair table + round-trip tests (moves 1+2+3) | `lance-graph-ontology` | ~250 | LOW | **In PR** | dedup + `register_class_path`/`niblepath_of`/`entity_type_of`/`rows_with_entity_type`; +5 tests, 14 registry green |
| D-IDENTITY-3 | Gate legacy positional `contract/ontology.rs:85 entity_type_id` per I-LEGACY-API-FEATURE-GATED (move 4) | `lance-graph-contract` / -ontology | ~80 | MED | **Queued** | needs consumer audit first |
| D-IDENTITY-4 | Pair-table Lance persistence (re-register-on-hydration → persisted) | `lance-graph-ontology` | ~60 | LOW | **Queued** | TECH_DEBT TD-PAIRTABLE-1 |

---

## polyglot-container-query-membrane-v1 — three dialects, one HHTL address space, mailbox as cold path

Plan path: `.claude/plans/polyglot-container-query-membrane-v1.md`. Research grounded 2026-06-09; rides on `claude/nice-edison-g4rhhl`.

| D-id | Title | Crate(s) / repo | ~LOC | Risk | Status | PR / Evidence |
|---|---|---|---|---|---|---|
| D-PG-1 | `addr64` left-aligned HHTL codec + order-preservation property test (subtree ⇔ contiguous range) | `lance-graph-contract` | ~120 | LOW | **Queued** | first brick; everything stands on it |
| D-PG-2 | `SoaEnvelope` impl for `MailboxSoA<N>` (= identity N3, confirmed live) + LE parity test | `cognitive-shader-driver` | ~150 | LOW | **Queued** | gap re-verified 2026-06-09 (§2.4 of plan) |
| D-PG-3 | Read-only mailbox `Transactable` adapter (5 methods, phase-pinned) + hot==cold differential test | shader-driver + fork contract | ~250 | MED | **Queued** | gated on D-PG-1,2 |
| D-PG-4 | `SurrealqlParse` strategy → ArenaIR (SELECT point/range) + selector rule | `lance-graph-planner` | ~300 | MED | **Queued** | slot proven by sparql_parse |
| D-PG-5 | DDL ⇄ registry bridge (DEFINE walker → mint; reverse via C16b `ToSql`) | `lance-graph-ontology` | ~250 | MED | **Queued** | gated on fork C16c |
| D-PG-6 | (optional) `surreal_container` unblock → kanban view over LanceDB | `surreal_container` | ~200 | LOW | **Queued** | ruling-compliant; OQ-PG1 open |
| D-PG-7 | Deterministic foveated tree-builder (CLAM-style 16-way bootstrap + append-stable insertion → `register_class_path`) | `lance-graph-ontology` + ndarray CLAM | ~300 | MED | **Queued** | plan §8 addendum; gated on D-PG-1; determinism + append-stability property tests mandatory |

## hexagon-plasticity (D-ids minted 2026-09-14, `.claude/plans/hexagon-plasticity-v1.md`)

| D-id | scope | status | gate / falsifier |
|---|---|---|---|
| D-HXP-0 | W-1 — reproduce the MQ baselines before any threshold is trusted | **Done — REPRODUCED EXACTLY** (transfer 12/12 byte-identical; synth 4 fixtures × 2 depths × 6 keyers identical; hydration refine 169,339 nodes / 74,054 classes, structure and source-eye future identical). O3-future + H5b override arm **confirmed 2026-09-14 21:43 UTC**: O3 k=3 H 1.4473/0.9129, k=6 H 2.5626/0.8581, override n=133 r@10 0.0150 vs null 0.0015 — 42 comparator rows, every delta +0.0000, zero DIFF/DRIFT/PENDING. | anchor-vs-itself zero-diff; falsifier +0.5 on one anchor value yields exactly one `DIFF` and `DRIFT — 1 rows differ` (`lab/w1_compare.py`) |
| D-HXP-1 | W0 — top-k successor-mass histogram | **Done, SPLIT.** CAPACITY **PASS** (top-6 at k=3 by state: S 0.9792, O3 0.9943; kill was < 0.40). SIGNAL **STRUCK as unanswerable by this instrument** — see gate column. | Two independent nulls failed. `uniform_expected = min(6,d)/d` is biased by small-sample concentration (unstructured signal +0.3151 > source +0.2050, bias ∝ 1/edges-per-key: 7.6 vs 185). Marginal-preserving permutation (R=20) also failed: unstructured **z = 591**, no fixture near \|z\| < 2. Root cause measured: distinct successors per key median **3/3/4/2/3/3** (2 on a *random* graph) — a bisimulation class has few distinct successor classes **by construction**, so top-6 mass is high on any refined graph. Struck with its reason, per append-only. |
| D-HXP-2 | W1 — the cue benchmark: scent / palette256 cue vs the BPE incumbent on H5b's override-twin task | **Done — the palette cue is FALSIFIED; the signal is order-of-unit-types** (2026-09-15). r@10 reaches *proceed* (best 0.1579 vs incumbent 0.1805) but **the disable did not go red**, and by this gate's own rule that means the cue is not what was measured. Permuting the cells left it unhurt (0.1654) and **bare integer type-IDs carrying no palette geometry BEAT it (0.1729)** — 7827 types over 1305 occupied cells is a 6:1 lossy hash of identity. Order survives on identity alone (0.1729 → 0.0902 shuffled), so order was never the palette's contribution. ⊘ "scent" struck by operator correction — no scent table, no cosine. Design critique on the record: a palette can only beat raw identity where unseen types must be generalized, so this same-corpus task could not favour it — TRANSFER is the only test it could win, and is unmeasured. ARM0 positive control 0.1805 byte-identical; adjacency measured real (seriation separation 22.49 null standard deviations, empirical exceedance 0/20 — not a calibrated tail probability) and crediting it still hurt; n=3 beat n=1 everywhere. See plan §11 + §11a | PASS R@10 ≥ 18.1 % (match the dictionary's recognition without its corpus lock); proceed > 1.5 %; **KILL < 5 %**. Disable: permuted scent table with the same marginals must go red. Fixture must be SPO/motif-shaped — `TD-BASE17-FOLD-CEILING-SINGLE-WORD` caps ρ at 0.2599 on single words |
| D-HXP-3 | W2 — rail in the loop on the river (the step H5d skipped) | Queued | PASS < 3.75 bits (beats C2p) on river same-board, 0 % escape; **KILL ≥ 4.68** (no better than the quotient). E-Q8 one-direction control mandatory — if one rail matches six, the six are decoration. Disable: freeze strength, PASS must go red |
| D-HXP-4 | W2 — the off-trie rate: does a learned rail point where the HHTL prefix would not reach? | Queued | rate = 0 → reclassify as **cache of descent**, withdraw the word *synapse* (not a kill); rate > 0 → that rate **is** the claim, quantified. Bounded above by W0's top-6 capacity |
| D-HXP-5 | W3 — ARM promotion: cue → validated `⟨f,c⟩` path (`Dataset`/`CandidateRule`/`arm_to_truth_u8`, zero production callers today) | Queued | PASS promoted rails beat a **same-count shuffled** promotion on held-out futures — the H5c shape, at the bar H5c failed (0.48 % vs 0.77 % permuted). Disable: promote by `cooccur` alone; if it still passes, confidence is decoration |
| D-HXP-6 | W4 — the flow channel: promotion yield vs challenge/skill (`mul::FlowState`, `#[repr(u8)]`, D-CSV-13b) | Queued | PASS yield peaks in the middle escape bucket (0 % / ~50 % / 85 % = Boredom / Flow / Anxiety). Two-sided kills: yield monotone in escape → the flow model is wrong; yield flat → `FlowState` carries no information here and must not be cited as a mechanism |
| D-HXP-7 | **EWA concentration gate** — replaces the struck W0 signal gate (§10). `ewa_sandwich` + `pillar_5plus_bound`, zero-dep in the contract | Queued | PASS PSD ≥ 0.999 AND measured CV ≤ 1.75 × bound at **n ≥ 10** (bound 0.7483 at n=5 → 0.5715 at n=12). **KILL** CV exceeds slack at n ≤ 5. BETWEEN: the largest holding `n` becomes W3's measured path budget. **Anti-vacuity mandatory** — the unstructured fixture must FAIL at low n, else this gate is struck like its predecessor. Disable: plain additive accumulation must go red at n ≥ 10 |
| D-HXP-8 | **Board games as the Raumgewinn falsifier** (operator, 2026-09-15: *"tiktaktoe gobbang, go … falsifiable"*) — cells as units, the six rails as neighbours (Hex exact; Go 4 of 6; tic-tac-toe / Gobang 8 directions), positions evaluated by HDR popcount stacking through `TierFloors::stack_early_exit`, winner by `head2head::SupportSpread`; plan §12 | In progress — arm 1 (tic-tac-toe) RUN 2026-09-15: **F0 DEGENERATE**, not a KILL (every cell's rails reach all 8 others → the full stack is the board census, distinct values `1.000`; F1 tie-aware `0.5797` = baseline is the census signature). F0 fixture-validity gate added (plan §12a); next readable arm: Gobang 15×15 / Go 9×9 / Hex ≥ 7×7 (board diameter > 2 × deepest ring; Hex 5×5 fails). Meter note: signed tiers break the early exit (10.13 %), `TECH_DEBT` 2026-09-15 | F1 agreement with the solved value (tic-tac-toe: top move value-preserving ≥ 95 % of 765 positions, shuffled-rail null for chance; Go end positions: stacked territory == flood-fill scoring, an equality); F2 early exit changes NO verdict and exposes fewer tiers (fraction measured); **F3 mandatory degree-1 ablation must DROP F1** — flat = the task did not exercise the six (E-Q8) and the probe proves nothing. KILL: F1 at chance on tic-tac-toe, or F3 flat |


### DT64-QB cross-session first seam (2026-10-26)

**Coordination result, DOCS ONLY:** [borrowed Quack binding design](../plans/d-dt64-q0-borrowed-quack-binding-seam-v1.md) narrows DT64-0..5: first read-only, source-attested binding with original DTO identity, schema/catalogue version, actual owner + physical snapshot, local-focus/codebook witnesses, permission/completeness, borrowed input lanes and *separate reusable compiled recipe*. DT64 does not evaluate business predicates or native numerics; Quack/RelAlg/R2IL/mask-risc execute; ndarray does numeric kernels; D-NAM/EXO-152 owns numeric method certificates. Not one of ClassView FieldMask, DR address, 64 predicate slots or Palette256 numeric code is interchangeable. **Eight candidates** = catalogue 08/11/12/13/14/17/18/32 from dir-sim/Exchange/SAP (unary kept unary); compare scalar oracle ↔ Quack ↔ optional DR64². #1792 **MERGED** proves in-borrow stability and falsifies escaped Keep (1,032 old vs 31 fresh); complete mutation/source-snapshot reuse witness still **OPEN**. No code, physical DR³, runtime, source write or permission admission.

### Adaptive exact-decimal binding (2026-11-25)

Plan: [adaptive-exact-decimal-binding-v1](../plans/adaptive-exact-decimal-binding-v1.md). Oracle: `crates/exact-decimal-probe` (#2182).

| D-id | Deliverable | Status |
|---|---|---|
| D-AED-0 | Plan, oracle boundary (#2182 unchanged) | In PR, docs only |
| D-AED-1 | Slice boundaries instead of the U32 slice-id lane (ungrouped N/S exist; ungrouped Σx² does not) | In PR — candidate (a) shipped: `slice_counts_sums` (no lane) and `slice_sums_by_bounds` (zero lane) over `execute_extent`; equal to #2182. Measured (`entries/2026-11-25-aed-1-slice-boundaries.md`): bounds remove the 4.2 MB per-call lane; grouping, not the square, costs 4–5× the ungrouped N S. OPEN: candidate (b), ungrouped Σx² kernel in ndarray |
| D-AED-2 | One sealed slice stored at its #438 width (PM9, then PM17) in the canonical owner | In PR — storage shipped: `PhysicalSlice` at PM9 (packed, lent as Abakus `Pm`), PM17, i32; round trip exact with P×M intact. Measured 1.125 / 2.125 / 4.125 B/value (`entries/2026-11-25-aed-2-physical-width.md`). OPEN: owner seam (`LaneRef` U8/U16, a layout change), PM17 arithmetic (#438) |
| D-AED-3 | Width and exponent as bookmarks witnessed with the frame | In PR — `DecimalRecipe` witnesses exponent, width and the owner's DT64 frame; refused as `ExpChanged` / `WidthChanged` / `FrameMoved` on another store or a later version (`entries/2026-11-25-aed-3-witnessed-bookmarks.md`). OPEN: where the descriptor lives (plan §4.2) |
| D-AED-4 | Promotion, finer resolution, demotion: reseal vs append a slice | In PR — `SliceLog` with Reseal and Append, witnessed slices never rewritten, Abakus carry promotes, `compact` demotes; measured on one synthetic pattern: Append 1.281 B/value, 0 rewrites, 2.1 µs aggregate vs Reseal 4.125 B/value, 8.4 M values rewritten (`entries/2026-11-25-aed-4-reseal-vs-append.md`). OPEN: real write patterns (D-AED-6) |
| D-AED-5 | Dispatch once per sealed slice; ns and bytes against the i32 path | In PR (partial) — `slice_count_sum_where`: literal resolved once per slice at its exponent, Count/Sum per extent, equal to the per-value oracle; per-slice runs 25–43 ns/64 lanes, dispatch cost below noise (`entries/2026-11-25-aed-5-per-slice-dispatch.md`). OPEN: PM9/PM17 kernels (ndarray #438) and the U8/U16 lane seam |
| D-AED-6 | Real coefficient ranges and redundant zeros (workbooks, logs, telemetry) | Queued (needs real samples) |
| D-AED-7 | Schema-on-write detection of exact decimals in intake (today decimal text detects as text) | In PR — `detect_decimal` (coarsest exponent, range, width, `Lexical`) and `merge_decimal` (config wins, never rounds) in the probe; float artefacts refused with their reason (`entries/2026-11-25-aed-7-decimal-detection.md`). OPEN: production admission (D-LANESOCK), no numeric `PgType` in intake |
| D-AED-8 | VRL and log ingestion over decimal fields (literals resolved at prepare, no `f64`) | In PR — `DecimalRecipe::compile_vrl` (decimal literals in VRL source, resolved at the field's exponent, no `f64`) and `sum`; equal to the oracle and to the structured path, exponent change refused (`entries/2026-11-25-aed-8-vrl-decimal-literals.md`). OPEN: Vector ingress (D-VRL-RECIPE-0); production admission (D-LANESOCK) |

### Registered source profiles (2026-11-25)

Plan: [registered-source-profiles-v1](../plans/registered-source-profiles-v1.md). Census: `.claude/knowledge/registered-source-profiles-census.md`.

| D-id | Deliverable | Status |
|---|---|---|
| D-RSP-0 | Census and plan | In PR, docs only |
| D-RSP-1 | Declared-and-validated intake path (skip detection on fully declared columns; `Verdict::Declared`, no manufactured agreement) | In PR — `Shape::build` admits a fully declared column without `detect_column`; `detections()` counter; tests `declared_columns_are_not_detected_and_read_as_discovered`, `partly_configured_column_is_still_detected`, `declared_column_still_validates_every_cell` (disable run red) |
| D-RSP-2 | Source-scoped IRIs supplied by the caller; one registered class across tenants (borrowed BindStore/ClassView, per-tenant frames and code tables) | In PR — `SourceProfile` (one registered class, source IRIs, shared `BindStore`) and `Table::from_rows_in` (per-tenant frames, map and code tables); foreign frames refused, codes never mix (`entries/2026-11-25-rsp-2-source-profiles.md`). OPEN: scope issuer (D-LANESOCK) |
| D-VEC-GLUE-1 | `crates/lance-graph-vector`: lg-vrl as Vector glue (`output_profile` declares the landing profile from the recipe, source IRIs kept) and the route `VectorRoute`, in process with Vector: `receive_values` reads Vector's own `vrl::value::Value` in place, `receive_events` takes typed cells; all-or-nothing admit through intake `append_values`; event-id dedup by a 128-bit hash in four lanes; schema_rev refused | Shipped (#2198); reworked 2026-11-25: NDJSON and text rendering removed, nothing serialized between Vector and lance-graph (`entries/2026-11-25-vector-in-process-handoff.md`). OPEN: ISS-INTAKE-APPEND-LEAVES-THE-FOLD; upstream `null < 0` (S1, measured: Q1) |
| D-VEC-ENRICH-1 | `crates/lance-graph-enrichment`: Vector's `enrichment::Table` over an intake table, lookups bound through Quack (`Table::positions_bound`), rows read from the lanes as `vrl::value::Value` | Shipped (#2206) — 3 tests including VRL's own `get_enrichment_table_record!` through Vector's registry (`entries/2026-11-25-vector-enrichment-quack.md`). OPEN: per-lookup bind reuse unmeasured; Lance persistence of intake (ISS-DR-FRAME-TO-LANCE-VERSION-HAS-NO-WITNESS) |
| D-VRL-S1 | Upstream VRL differential: every `recipe.rs` / `presence.rs` program through upstream with a typed `ExternalEnv`, row by row, on Vector (0.39.0 at 7738f74) and OpenObserve (0.31.0) pins | Shipped (#2200) — present lanes agree; 210 presence rows diverge in 4 pinned classes, identical on both pins (`entries/2026-11-25-vrl-s1-upstream-differential.md`). OPEN: Q1 (`VrlCompat` or refuse); the fail-fast Drop → Unknown class |
| D-VRL-S2 | Upstream admission gate: `Recipe::admit` admits a program only if upstream VRL compiles it against the declared schema and the recipe lowers it; `Refusal::Upstream { codes }` | Shipped (#2201) — E100 over optional, admitted over non-optional; presence programs 0 and 2 admitted, so only Q1 (`==`/`!=` over absent) remains (`entries/2026-11-25-vrl-s2-admission-gate.md`). OPEN: Q1 |
| D-VRL-S3 | Polyfill parser: a lexer in place of string splitting, same `Stmt` surface, no upstream dependency; upstream's AST as feature-gated oracle | Shipped (#2206) — corpus of 92 pinned; oracle agrees on every accepted program, both pins (`entries/2026-11-25-vrl-s3-polyfill-parser.md`) |
| D-VRL-Q1 | Presence at the gate: ambiguous comparisons over optional fields refused (`Refusal::AmbiguousPresence`), native presence semantics kept; presence matrix (value, zero, null, missing) through both engines | Shipped (#2208) — present agrees, null = missing, absent `==`/`!=` pinned and refused; per-term VRL lowering shown expressible in existing mask-risc ops (`entries/2026-11-25-vrl-presence-differential.md`). OPEN: enabling per-term lowering |
| D-VRL-S9 | Nightly validation and landing: per customer table, replay the closed day from OpenObserve, compare closed windows with OpenObserve's SQL, land changed tiles through `MapLog::advance_lanes` only when all agree (`vrl-vector-openobserve-census-v1` §0a, S9) | Queued — depends on `advance_lanes` taking u32/i32 tiles at their own width |
| D-APPEND-FOLD-1 | Append without a global tile scan: derived tile key bounds in intake (binary search while ordered, per-tile batch ranges when overlapping); DT64 coordinates revision incremental | In PR — monotone 55,943 → 124 ns/row at 262,144 rows held; lookups flat (`entries/2026-11-25-append-without-tile-scan.md`). OPEN: overlapping key ranges (decision a/b/c) |
| D-RSP-3 | Measure semantics: unit, temporal kind, lawful aggregation (PropertySpec declares vs MethodBinding enforces) | In PR (declaration) — `PropertySpec.measure` + `Measure::admits_sum(Spread)`; OGAR has no measure law; `MethodBinding` is ON/WHEN/DO and not the place (`entries/2026-11-25-rsp-3-measure-law.md`). OPEN: enforcement in VRL/Quack through the D-RSP-5 field seam |
| D-RSP-4 | Meaning witness (version meaning by IRI) | Queued |
| D-RSP-5 | One field seam for Quack and VRL; semantic differences pinned, not merged | In PR (partial) — row-type contract shipped on both frontends: one literal lookup `Table::literal_code` (`""` → code 0 under `EmptyText`), VRL presence test for code 0, `FieldKind::Bool`/`Literal::Bool` in Quack, `AbortBool` in VRL; the nine row-type tests pass on both (disable runs red per frontend), PG parity `open = true` / `open <> true`. OPEN: the field-by-IRI seam (`predicate_iri → column, code space, exponent, validity`); Quack still binds by column name |
| D-RSP-6 | Harvest declarations (ogar-az AttrDef, field policy, CSDL/OpenAPI where present); never measure semantics | Queued |
| D-RSP-7 | Cross-source measure equivalence by canonical IRI + exact conversion + identity evidence + oracle | Queued |
| D-RSP-8 | `source-profile-probe` vertical slice (arms A–D, Quack and VRL, measured separately) | Queued |
| D-RSP-9 | report-rs license report on a registered subscribedSku profile (absent seats UNKNOWN, not 0) | Queued (report-rs) |


## D-INDRA-POLYFILL (2026-12-13, `.claude/harvest/indra-polyfill-crosswalk.md`)

| D-id | Deliverable | Status |
|---|---|---|
| D-INDRA-POLYFILL-0 | INDRA semantic polyfill crosswalk: 24 rows classified (COMPOSE 5, ADAPTER 5, GAP 1, REFUSE 2, UNVERIFIED 11), upstream INDRA executed as oracle at `7ae3337` | In PR — crosswalk + one executed gate |
| D-INDRA-POLYFILL-P03 | IND-P03 duplicate combination over the cube's n-ary bag (`tests/indra_p03_dedup.rs`) | Shipped (#2376) — 4/4 pass, disable run turns 3 red; identity coordinates are an upstream ADAPTER |
| D-INDRA-POLYFILL-P10 | Run the composition through a registered `class :: F###` binding | Blocked — GAP G1, needs a register-owner allocation decision |
| D-INDRA-POLYFILL-P01 | IND-P01 qualified identity as a bag of incidences over one entity (`xlog tests/indra_p01_qualified_identity.rs`) | Shipped (#2378) — 5/5; 21/21 vs structural oracle, 19/21 vs upstream (R1, R3 refused); disable runs red |
| D-INDRA-POLYFILL-P03b | IND-P03 extended (membership, provenance, permutation) + distinct counts through a registered `KEY_RUNS` method (`r2il tests/integration/indra_key_runs.rs`) | Shipped (#2378) — 7/7 and 4/4; disable runs red |
| D-INDRA-POLYFILL-P02 | IND-P02 grounding is not identity: candidates, preference, evidence and identity kept apart (crosswalk §9.5) | Shipped (#2389) — `lance-graph-xlog/tests/indra_p02_grounding.rs`, 12 tests, 5 disables red |
| D-INDRA-POLYFILL-P04 | IND-P04 CoGEx reverse causal reasoning and its confidence filter as integer folds (crosswalk §10) | Shipped (#2394) — `lance-graph-xlog/tests/indra_p04_rcr.rs`, 6 tests, 4 disables red; parity adapter reproduces executed upstream tallies |
| D-INDRA-POLYFILL-P05 | IND-P05 CoGEx over-representation 2×2 table with the background applied once (crosswalk §11) | Shipped (#2404) — `lance-graph-xlog/tests/indra_p05_ora.rs`, 6 tests, 4 disables red; upstream table goes negative and `fisher_exact` raises |
| D-INDRA-POLYFILL-P06 | IND-P06 CoGEx statement → graph edges as a projection of role rows (crosswalk §12) | Shipped (#2406) — `lance-graph-xlog/tests/indra_p06_edges.rs`, 7 tests, 4 disables red; parity adapter reproduces the ten executed edges |
| D-INDRA-POLYFILL-P07 | IND-P07 CoGEx induced subnetworks, upstream transcribed from the Cypher text (crosswalk §13) | Shipped (#2407) — `lance-graph-xlog/tests/indra_p07_subnetwork.rs`, 7 tests |
| D-INDRA-POLYFILL-P08 | IND-P08 `isa`/`partof` closure under cycles: INDRA walk, INDRA cached lookup, CoGEx `*1..` transcribed (crosswalk §14) | Shipped (#2409) — `lance-graph-xlog/tests/indra_p08_closure.rs`, 6 tests |
| D-INDRA-POLYFILL-P09 | IND-P09 signed path search: raises, lowers or both, with shortest lengths, on two presence planes with each edge stored once (crosswalk §16) | Shipped (#2551) — `lance-graph-xlog/tests/indra_p09_signed_paths.rs`, tests only, 10 tests, 12 disable runs red; 338 questions match the executed upstream |
| D-INDRA-POLYFILL-RW | P01–P08 rewritten as native folds: one relation or stored set per kind, role, namespace and statement; answers as masks and counts; no tuple sets, strings or tag columns (crosswalk §15) | Shipped (#2413) — 8 witnesses, 56 tests, 14 disable runs red |
| D-VCOMP-0 | An n-ary composition is the cube's body recipe: Boolean, count, track, provenance and sum as readings of it, 32^8 witnesses in constant memory (entry `2026-12-25-virtual-composition-is-the-body-recipe`) | Shipped #2477 — tests only, 10 tests, 8 disable runs red |
| D-VCOMP-1 | Virtual before the first join: 7,168 stored pairs answered from 256 group numbers plus seven group edges or one law; the body planner's `4^k` states reduce to `2^k` (entry `2026-12-25-virtual-before-the-first-join`) | Shipped #2477 — tests only, 13 tests, 11 disable runs red |
| D-VCOMP-2 | The composition called through a registered method: the DO is the composition in polyfill words, run by `run_gated` (entry `2026-12-25-composition-called-through-a-registered-method`) | Shipped (#2478) — tests only, 7 tests, 9 disable runs red |
| D-CAUSE-0 | Store the causes, rebuild the consequences: 128 causes answer for 2^32 derivations; irreducible cases and algebraic conditions (entry `2026-12-25-store-the-causes-rebuild-the-consequences`) | Shipped (#2478) — tests and research note only, 18 tests, 11 disable runs red |
| D-CAUSE-1 | The questions of D-CAUSE-0 asked of resident `CausalEdge64` edges; the topology bits follow from the present edges (entry `2026-12-25-causes-as-causaledge64`) | Shipped (#2478) — tests and research note only, 9 tests, 12 disable runs red |
| D-CAUSE-2 | The origins of a propagation fold as `lance-graph-nal` evidence stamps: the sources of some derivation are the stamp, those every derivation needs are not (entry `2026-12-25-origins-of-a-fold-are-the-evidence-stamp`) | Shipped (#2483) — tests and research note only, 4 tests, 8 disable runs red |
| D-CAUSE-NAL-0 | The origins of a causal fold as evidence stamps: `lance-graph-nal` admits and refuses as the full data does on 4000 pairs; stricter than choosing derivations (entry `2026-12-25-causal-origins-as-evidence-stamps`) | Shipped (#2480, #2485) — tests only, 7 tests, 10 breaks red. Overlaps D-CAUSE-2: merge the two test files when production code first derives a stamp from a fold |
| D-PEARL-LIFECYCLE-1 | `pearl::dehydrate`, the way down for topology: `IndirectKnown` falls when no mediator is left in the sealed chain (entry `2026-12-26-pearl-dehydrate`) | Shipped (#2488) — production code in the planner, no runtime caller (for diagnosis only, never automatic), 10 disable runs red |
| D-CAUSE-3 | "Where should I start?": the smallest sets of sources that explain known mistakes and spare trusted conclusions, from one table read (entry `2026-12-26-where-to-start-looking-for-a-mistake`) | Shipped (#2491) — tests and research note only, 6 tests, 11 disable runs red |
| D-PEARL-LIFECYCLE-2 | Evidence can name the relation it is about (`CertificationModel::about`); `pearl` then neither raises nor lowers any other edge (entry `2026-12-26-evidence-names-its-relation`) | Shipped (#2493) — production code in contract and planner, optional for callers, 10 disable runs red |
| D-XHG-2-CALL | The evidence call of D-XHG-2: source sets and truth values of several answers to one strength through `nal::Revision`; shared sources refused and named, an incomplete set refuses the question (entry `2026-12-29-evidence-call`, EXO-669) | In PR — tests only, 9 tests, 12 disable runs red; real source sets are D-XHG-2a |
