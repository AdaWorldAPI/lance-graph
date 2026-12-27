# XLOG from GPU to CPU: slice cards v1 (D-XCPU)

**Status:** PLAN / DOCS ONLY. Read `xlog-cpu-endgame-v1.md` first: its laws, loop, stop rules and tolerances apply to every card.
**A card has:** Today (re-verify it) · Goal · Files · Steps · Oracle · Gate · Disable runs · Not here.
**Paths:** `LG` = lance-graph `crates/lance-graph-xlog/src`, `XC` = xlog `crates`. Read at lance-graph `9e32d315e`, xlog `b2e7ecc9`.
**Detail falls with distance.** P0–P3 are ready to start. P4–P10 name the seam, the oracle and the gate; the first commit of each is a short design note in the PR body. P11 is deliberately only a census. A card marked HYPOTHESIS starts with a probe, and a failed probe is a result.

---

## P0 Ground

### D-XCPU-0A `xlog-cube` runs in xlog CI
- **Today:** `Cargo.toml` excludes `crates/xlog-cube`; no file under `.github/` names it.
- **Goal:** a break in `xlog-cube` turns a pull request red.
- **Files:** `.github/workflows/xlog-cube.yml` (new), nothing else.
- **Steps:** a separate job, not the required `production-build`: checkout, toolchain, then `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test` with `--manifest-path crates/xlog-cube/Cargo.toml`. Pin actions by SHA as `ci.yml` does. Print the resolved lance-graph SHA, because the dependency floats on `main`.
- **Gate:** the job runs on its own PR and prints the number of tests.
- **Disable run:** a pushed commit that breaks one assertion makes the job red; revert it in the same PR.
- **Not here:** adding the crate to the workspace.

### D-XCPU-0B The written standard admits a CPU backend
- **Today:** `ENGINEERING.md` § Source CI says a CPU oracle comparing a GPU result "is not a substitute production backend", and the GPU is the production path throughout.
- **Goal:** the standard says: the CPU backend is a production backend once its ledger rows agree; the backend is chosen explicitly; there is no silent fallback; the GPU backend takes no new work and is removed by D-XCPU-13.
- **Files:** `ENGINEERING.md`, `AGENTS.md`.
- **Steps:** change only the sentences that contradict this. Keep every rule about evidence, shims and duplicate paths.
- **Gate:** owner's written yes (stop rule 2). Given 2026-12-26; xlog #33. 0A, 0C, 0D, P1 and P2 may proceed without it; 3B may not merge without it.

### D-XCPU-0C Parity ledger
- **Goal:** one generated table says, for every behaviour XLOG promises, whether CPU serves it.
- **Files:** `scripts/cpu_parity_ledger.py`, `docs/cpu-parity.tsv` (generated), a CI check that regenerates and diffs.
- **Columns:** `id` (path::name) · `kind` (test / example / python-api / cli) · `crate` · `needs` (logic / epistemic / prob / solve / induce / model / dlpack) · `status` (`cpu-agrees` / `empty-only` / `refused:<reason>` / `unknown` / `removed:<decision>`) · `oracle` · `rows` · `card`.
- **Steps:** (1) enumerate `#[test]` functions in crates that link `xlog-cuda` (about 1,900 across the GPU-linked crates), the 299 files under `examples/`, `#[pyfunction]`/`#[pymethods]`, and the eight CLI commands. (2) Everything starts as `unknown`. (3) `status` is written only by a runner's output file, never by hand; `card` is hand-kept in a side file.
- **Gate:** the counts equal an independent `grep -c`; deleting one row from the TSV fails CI.
- **Disable runs:** hand-edit a status → CI red. Give an empty-answer program `cpu-agrees` → generator refuses.
- **Not here:** judging anything.

### D-XCPU-0D The census oracle understands arithmetic
- **Today:** 49 of the 72 refused rows have no oracle answer: `is` 17, floats 16, no AST rule 8, non-binary base 5, aggregates 3.
- **Goal:** the naive arm answers those with `is`, floats and wide bases, so refusals can be judged.
- **Files:** lance-graph `crates/xlog-coverage-probe/src/naive.rs`, `tests/`, the census TSV.
- **Steps:** call `xlog_logic::arithmetic_eval` for `is` and comparisons (state in the README that the arms share this function); carry a value type wider than `u32` in the oracle only; add count, sum, min, max over distinct full body bindings.
- **Gate:** refused rows without an oracle fall from 49 to at most 8, and the 171 agreeing rows are byte-identical.
- **Disable runs:** make sum ignore duplicates by value instead of by binding → a fixture with two bindings carrying the same value turns red. Swap `<` and `<=` → red.

---

## R Retirement of trees and hash maps (L10)

**Today (MEASURED, a line count, not a parser):** non-test source lines naming one of the types, without `use` lines and comments. It stops at a file's first `#[cfg(test)]`, so it is a lower bound.

| Repository | `BTree*` | `Hash*` | Largest |
|---|---|---|---|
| lance-graph | 563 | 874 | lance-graph core 72/177, xlog-coverage-probe 69/0, onebrc-probe 50/6, dir-sim 43/3, planner 41/48, thought-git 36/0, contract 28/37, codegraph 24/10, holograph 2/155, cognitive 2/58 |
| xlog | 1,014 | 749 | xlog-logic 347/325, world-model 206/16, cuda 131/20, pyxlog 112/26, prob 103/145, xlog-cube 48/29, runtime 28/77 |

On the CPU path of XLOG itself: `lance-graph-xlog` 5, `lance-graph-dt64` 17, `xlog-cube` 77 lines. Quack and mask-risc have none.

### D-XCPU-R0 Census and ratchet
- **Built (2026-12-26), one change against the steps below:** there is no committed baseline per file. Every PR that removes a use would rewrite it, so concurrent PRs would conflict. `.claude/tools/map_retirement.py` compares with the merge base over the whole repository instead: each old statement pays for one new one, and only when the new one is an edit of it. The number of uses therefore cannot rise. `--census` prints what is left. Step (4) stays with the card that brings a crate to zero.
- **Steps:** (1) `.claude/tools/map_retirement.py` with a baseline per file: counts trees and hash maps in all Rust source, tests included, by token and not by line, skipping comments and strings. An alias counts as the type it names: names introduced by `use .. as X` or `type X = ..` for one of the four types join the list, in their file, or everywhere if they are exported. The baseline is taken after this step. (2) CI fails when a file's number rises or a file not in the baseline uses one. The baseline may only shrink; the tool rewrites it downwards. Counts alone would let a removed use pay for a new one, so CI also compares with the merge base: a use whose statement does not occur in the base version of the repository fails, even when the file's number falls. Moved and reformatted code passes, because statements are compared without whitespace. (3) The same check in xlog. (4) `clippy.toml` `disallowed-types` for a crate as soon as it reaches zero, so the compiler keeps it there.
- **Gate:** each of these turns CI red: one more `BTreeMap` in a file; one removed and a different one added in the same file; `Tally::new()` where `type Tally = BTreeMap<..>`; the same through `use .. as M`. Each of these stays green: the word in a comment or a string; a function with a map moved to another file; a use removed.
- **Disable runs:** drop the alias step → the `Tally` case passes → red. Drop the merge-base comparison → the swap passes → red.
- **Note:** this affects every open pull request in both repositories. Announce it on `P-EXO-10` before it lands.

### D-XCPU-R1 The cube
- **Is** 1J, plus `batch_growth` in `cube.rs` (counts per relation: a lane indexed by relation) and `NaryGroups::rows_at` (binary search over keys: read by law address). Crate reaches zero.

### D-XCPU-R2 `xlog-cube`
- **Moved before 2F (2026-12-26).** Cards 2A to 2E raised the crate from 189 uses to 264. Adding 2F to 2H on top would raise it further, and R0 refuses that.
- **Is** 2I and 4C, plus the bookkeeping: relation ids and labels become dense indices given at intake, `labels`, `arity`, `exprs`, `recipes`, `binary`, `deferred` and `wide` become lanes over the label with presence, `BTreeSet<Label>` becomes `[u64; 4]`. Names live in the codebook only.
- **Gate:** the census is unchanged; the crate reaches zero.

### D-XCPU-R3 dt64: registry, routes, maps, codes
- **Today:** `BindStore { classes: BTreeMap<u32, ClassEntry>, algebra: BTreeMap<u32, AlgebraLens> }`, `RouteLog { routes: BTreeMap<u16, Vec<(RouteVersion, Option<u32>)>> }`, `MapTable { tiles: BTreeMap<TileId, TileLog> }`, `CodeGeneration { by_key, by_code }`. The registry that should be addressed is searched.
- **Steps:** (1) routes: one append-only event log with position and version lanes; the current state is a slot lane over the 16-bit positions, reserved by page, with presence. An older frame reads by a masked fold over the log. (2) classes and lenses: entries in a slab, reached through the route's slot; the classid is compared at the slot, not searched for. (3) tiles: dense tile ordinal → log. (4) codes: a bijection is two lanes, `code → key` by index and `key → code` through the placed map.
- **Gate:** all dt64 tests unchanged, including forked clocks, foreign stores and historical frames; `lane_check_cost` is not slower; a second registration of an address is still refused.
- **Disable run:** read the slot without comparing the classid → a stale route answers for another class → red.
- **Coordinate:** dt64 is shared by most crates. One card at a time, announced on `P-EXO-10`.

### D-XCPU-R4 XLOG front end
- **Scope:** `xlog-logic`, `xlog-ir`, `xlog-core`, `xlog-stats`: parser, resolver, stratification, planner, magic sets.
- **Steps:** (1) interning at parse time: predicates, variables per rule and relations get dense ids; names are read again only for messages. (2) Dependency graph, components, strata and reachability are planes over predicate ids; stratification is the wide closure we already have. (3) Variable sets of a rule are masks. (4) One module per PR, its tests unchanged.
- **Oracle:** plans before and after are byte-identical over all 299 examples (`dump_plan`), with ids in the same order. Where today's order comes from a hash map and is not stable, say so in the PR and compare plans up to that order.
- **Disable run:** place ids in reverse → the plan comparison turns red.

### D-XCPU-R5 Crates that move anyway
- **Rule:** a file ported in P7–P12 arrives without trees or hash maps. Nothing is carried over to be cleaned later. CUDA crates are not cleaned; they are deleted (13B).

### D-XCPU-R6 The other lance-graph crates
- **Order by who reads them:** contract → planner → codegraph → flow, thought-git, ontology, callcenter → core → dir-sim → `holograph`, `cognitive`. Each crate has an owner session; ask on `P-EXO-10`, never edit under a running branch.
- **Known case:** `BatchWriter { board: BTreeMap<CastId, ..> }` belongs to EXO-574/EXO-584. Its order is cast order, which is an append-only lane.
- **Gate per crate:** its tests unchanged, its number zero, its measured hot path not slower.
- **First step per crate:** is it still used? A crate nobody depends on is reported for removal, not cleaned.

### D-XCPU-R7 Oracles and probes
- **Why too:** #2345 did it for the HG IV and HG V witnesses.
- **Steps:** an oracle compares position by position against a nested loop over the input lanes, or over a sorted `Vec`. It stays independent: it may not use the planes it judges.
- **Gate:** each converted oracle still catches the disable runs of the cards that rely on it.

---

## P1 Cube terminals (lance-graph)

Order inside P1: 1G, 1A, 1H, 1I, 1J, then the rest. L9 and L10 apply to every card here.

### D-XCPU-1G Buffers belong to the caller
- **Today (MEASURED, debug build, one tile of 256, 1,024 rows per relation, planes already built; counts do not depend on the profile):**

  | Call | Allocations | Bytes |
  |---|---|---|
  | `body_answer`, triangle | 20 | 5,456 |
  | `body_pair`, triangle | 17 | 13,480 |
  | `body_pair_over`, one presence operand | 23 | 29,984 |
  | `body_answer`, chain of 8 variables | 35 | 2,116,448 |
  | `bag_count`, two relations | 3 | 6,144 |
  | `bag_count`, free column restricted, first read | 4 | 530,432 |
  | `body_pair` after one added duplicate edge | 211 | 89,760 |
  | `refresh_closure` after the same edge | 371 | 92,640 |

- **Blind spot:** `tests/fold_allocations.rs` asserts that the count is the same at 64 and 256 positions. It passes at 17 as well as at 0.
- **Steps:** (1) `BodyScratch::for_body(k, n, operands)` holds what `Plan`, `Walk`, `prepare` and the terminals allocate now: projections, checks and adjacency as fixed arrays bounded by `MAX_BODY_VARS` and the operand count, planner steps, support, split arena, operand planes. (2) `*_into(.., scratch, out)` for `body_answer`, `body_pair_over`, `support`, `bag_count`, `column_counts`, `closure` and set evaluation. (3) The allocating forms become one-line wrappers, then go once their callers have moved. (4) A scratch that is too small is refused by name.
- **Gate:** the allocation test asserts **0** for every `_into` terminal on the second call with one scratch, and the answers equal the old forms bit for bit over the existing body corpus. A scratch left dirty by another body of the same size gives the same answers.
- **Disable runs:** put one `Vec` back into the walk → the count is 1 → red. Skip the clear → the dirty-scratch test turns red.
- **Cache gate:** each `_into` terminal states the bytes it writes. For one tile the sum stays within 32 KiB; today the `k = 8` planner tables (2.1 MB) and the `mults` table (512 KiB) do not. HYPOTHESIS to measure, reported in ns: the same body with a deliberately written `u32` position list between select and fold is slower at 1/2, 1/8 and 1/64 selected. If it is not at 1/64, record that; it is where block presence has to do the work.
- **Selection vectors still in the cube:** `nary_groups` (`perm`, `next`, `starts`, `keys` over all rows, built per call) and `materialize_rows` (`right: Vec<usize>`, `at`). The second is egress and may keep its pointer table. The first is on the read path: replace it by presence per prefix value, one bit per row ordinal, so a prefix probe is an AND.
- **Not here:** a shared arena type, or any change of result.

### D-XCPU-1H Multiplicity as count planes
- **Today:** `mults` is a table of `n²` `i64` counters (512 KiB at 256). It is right in meaning and wrong in form: it is built by counting rows into cells, and one logged edge throws the whole table away.
- **Form:** bit-sliced. Plane `i` holds bit `i` of each pair's multiplicity at the same `(x, y)` address as the presence plane, 8 KiB per plane. Then `degree(x under mask) = Σ_i 2^i · popcount(plane_i[x] AND mask)`: only AND and popcount. The meaning of `mults` is unchanged.
- **HYPOTHESIS:** 8 to 16 planes suffice for real relations and are no slower than the table. Probe first on the census relations and the Codegraph `CALLS` shape: largest multiplicity, and ns per restricted degree for both forms.
- **Steps after the probe:** (1) planes reserved at intake, count fixed; exceeding it is a refusal that names the pair. (2) Both directions, as presence has. (3) `restricted_degrees` reads the planes. (4) Remove the table.
- **Gate:** equality with a scalar bag count, with and without restriction, on duplicated rows; a multiplicity at the limit works and one above it is refused.
- **Disable run:** drop plane 1 → every pair held twice or three times is wrong.
- **If the probe fails:** keep the table, but allocate it once per relation and update it in place (1I). Record the numbers.

### D-XCPU-1I An edge change writes its own cell
- **Needs:** 1H, or its fallback.
- **Today:** `add_edge` and `retire_edge` append to a log and drop lanes, planes and counts; the next read rebuilds all of them (211 allocations above).
- **Steps:** (1) an add is a ripple carry over the count planes at one address, a retire a ripple borrow; the presence bit is set when the count leaves zero and cleared when it returns to zero, in both directions. (2) The log stays the record for staging, versions and egress; it is no longer the way a read finds the state. (3) Generations move on every logged edge as today; a second number moves only when a presence bit flips, and closures key on that one. This does what 1E asks for.
- **Gate:** random add/retire sequences equal a cube built from scratch after each step, including retiring an absent edge; 0 allocations per change apart from the log's own reserved growth, and 0 in the read after it.
- **Disable run:** skip the borrow → red on the first retire of a doubled pair.

### D-XCPU-1J Wide relations change without trees
- **Today:** `fold_counts`, `fold_keys`, `refold` and `refresh` in `wide.rs` fold the edge log through `BTreeMap<u64, u32>` and `BTreeSet<u64>` over **all** base edges, on every refresh. This is where trees sit on the cube's execution path.
- **Steps:** (1) one tile: 1I has the answer already; `retired` and `added` are two and-nots against the base plane. (2) Several tiles: only `(x, block)` rows the log names can change; bring those blocks, reserve them, and compare words. (3) Order comes from position, so nothing is sorted.
- **Gate:** `tests/wide_closure.rs`, `reach_tiled.rs` unchanged; a refresh whose log flips no bit does 0 recomputed rows and 0 allocations (today 371).
- **Disable run:** treat a count going from 2 to 1 as retired → red.

### D-XCPU-1A The body planner allocates `2^k` states
- **Today:** `Plan` allocates `1 << (2 * k)` steps and costs (`LG/cube/body.rs`, `let states = 1usize << (2 * k)`), 65,536 entries each at `k = 8`: almost all of the 2.1 MB in 1G's table.
- **Claim:** a reached state is always `rem` plus the already bound variables that touch it, so `rem` alone names it once `bound` is fixed as the complement. HYPOTHESIS for split components: there `bound` is a subset of the complement.
- **Steps:** (1) a test that records every `(rem, bound)` pair `optimize` reaches over the existing body corpus and asserts one `bound` per `rem`, modulo variables without an edge into `rem`. (2) If it holds, index by `rem`. If not, stop, record the counterexample and keep the table.
- **Gate:** the same `Step` for every state and the same answers across `tests/body.rs`, `body_pair.rs`, `presence_operand.rs`; allocation test in `tests/fold_allocations.rs` shows the smaller table.
- **Disable run:** drop the edge condition from the claim test → it reports a second `bound`.
- **Not here:** any change of plan choice.

### D-XCPU-1B Grouped body count
- **Today:** `Walk::count` returns the number of full bindings, multiplying independent components. `body_pair_over` calls it once per value of `u` and only tests `> 0`; the number is thrown away.
- **Goal:** `count` grouped by one body variable, without visiting bindings that a product already covers. This is XLOG's `free_join_count_by_root_u32_recorded` on CPU.
- **Files:** `LG/cube/body.rs`, `tests/body_group.rs` (new).
- **Steps:** (1) `Cube::body_group_counts(table, atoms, presence, k, distinct, restrict, group: u8, scratch, out: &mut [u64])`: caller-owned scratch and output. With two variables a group's count **is** the popcount of its row; independent variables multiply popcounts; `out` has one slot per position of the tile, zero where no binding exists. (2) Share the per-`u` loop with `body_pair_over`; do not copy it. (3) `CountOverflow` stays a refusal. (4) A `Restrict` on `group` limits the outer loop, which is the bound-group case P5 needs.
- **Oracle:** nested loops in the test over deduplicated pairs, `k` up to 4; plus `body_answer(..).count` equals the sum of the slots.
- **Gate:** agreement over seeded random bodies including a star with three leaves, a chain, a triangle, an empty group, a distinctness pair and a presence operand; no heap allocation proportional to the answer; time reported in µs.
- **Disable runs:** return 1 per non-empty group → red. Replace the component product by a sum → the star is red.
- **Not here:** XLOG wiring (2D); bag counts. `mults` stays as it is.

### D-XCPU-1C Value folds per group
- **Goal:** the facts that sum, min, max and logsumexp need, still as folds.
- **Reasoning:** for a group `g` and a value variable `v`: `min`/`max` need only which `(g, v)` pairs exist; `sum = Σ_v value(v) · bindings(g, v)`; `logsumexp` needs the same binding counts.
- **Steps:** (1) `body_group_pair_counts(.., group, value, sink)` calls `sink(g, v, count)` in position order; it stores nothing. (2) No value type enters the cube: the caller owns the position → value lane. (3) If `group == value`, refuse.
- **Oracle:** as 1B.
- **Gate:** summing the callback over `v` equals 1B for every group.
- **Disable run:** pass 1 instead of the count → a fixture where two bindings share `(g, v)` turns red.

### D-XCPU-1D A bound guard works beside a restriction on the free column
- **Today:** `PreparedRefusal::GuardWithFreeRestrict` (`LG/cube/prepared.rs`) exists because that combination reads the `mults` table, which has no row guard. `program_degrees_under(side, join_col, guard)` already takes a guard.
- **Steps:** (1) for a guarded side, conjoin the free column's set mask into the row program as a filter and use `program_degrees_under`. (2) Remove the refusal variant and its test, replacing the test by an agreement test. (3) Leave the unguarded path on `mults`.
- **Basis for the choice:** measured in `quack-02-silver-golden-resident-selection-v1.md` §6: 0.56–29.5 µs against 35.5–62.9 µs.
- **Gate:** equality with a scalar bag count on duplicated rows.
- **Disable run:** omit the free mask → red.
- **After 1H:** the free mask is ANDed into the count planes and this card shrinks to removing the refusal.
- **Not here:** losing bag counts. Their meaning stays; 1H changes only their form.

### D-XCPU-1E An edge change that flips no presence bit keeps the plane
- **Only if 1I is not done.** 1I makes this automatic; then close this card.
- **Today:** `invalidate(rel)` drops effective lanes, plane and `mults` on every `add_edge` and `retire_edge`.
- **Idea:** from Nucleoid's split between structure and value dependencies: presence readers and count readers are different readers.
- **Steps:** (1) after an add, if the pair was already present, keep `planes`, drop `effective` and `mults`. (2) After a retire, keep `planes` only if the multiplicity stays above zero; read it from the kept `mults` if it is built, otherwise drop as today. Never build `mults` just to decide. (3) The closure cache keys on the plane's generation, not the edge log's, only if (1) and (2) hold; otherwise leave it.
- **Gate:** random add/retire sequences: every answer equals a cube built from scratch at each step; a counter shows planes kept on at least one step and rebuilt on at least one other.
- **Disable run:** always keep the plane → red on the first real retire.

### D-XCPU-1F A lent plane is a body operand
- **Today:** `PresenceAtom` takes a `PairAnswer` and `prepare` builds a forward and a transposed copy per call. `RelationSource::borrow_relation` (dt64 `relation.rs`) lends a `PairPlane` that already holds both directions.
- **Steps:** (1) `PresenceAtom.plane` becomes an enum over `&PairAnswer` and a lent `PairPlane`; the lent one is read in place. (2) Check frame, tile and extent as for answers; a mismatch is `ForeignAnswer`.
- **Gate:** the same answers for both forms; the allocation test shows none for the lent form.
- **Disable run:** swap forward and backward → an asymmetric fixture turns red.
- **Not here:** Codegraph or DT64 lending itself (EXO-50 owns it).

---

## P2 Admission (`XC/xlog-cube`)

Every P2 card: read `lib.rs` around the named refusal, `sets.rs`, and the plan shape from `examples/dump_plan.rs`. The census is re-run, committed in lance-graph, and may only gain agreeing rows.

### D-XCPU-2A Reads of one-column and zero-column relations
- **Today:** `has_internet(X) :- gateway(X)` is refused with "is not a binary relation"; `dry() :- not rain()` is refused. Together they hold back 5 rows.
- **Steps:** (1) a one-column scan body reads the cube set (`SetExpr`); `sets.rs` already maps `Diff` to `and_not`. (2) A zero-column relation is one presence bit: true or false, held by the executor, never as a relation with a made-up column. (3) Negation of it is the complement of that bit. (4) A relation that was never supplied and has no rule is empty, as in XLOG; a relation whose rule was refused is still `ReadsRefused`.
- **Gate:** those census rows agree with non-empty answers, both truth values covered for the zero-column case.
- **Disable run:** treat a refused relation as empty → the soundness test turns red.

### D-XCPU-2B Bodies that join a three-column relation
- **Today:** `Refusal::WideAtom`; `user_perm`, `local_order`, `external_consumer_commit` hold back 7 rows. The wide relation itself is held (`cube/nary.rs`).
- **Steps:** (1) if a column is a constant, reduce to a two-column presence plane with that restriction and use it as a `PresenceAtom`. A column whose variable is used nowhere else may be dropped the same way **only when the consumer asks for existence**. Under an aggregate it is part of the binding (L4, 2D) and stays a body variable. (2) Otherwise bind the row ordinal as a body variable with one two-column relation per column (`(row, column)`), which is the shape KAF-1 used. It costs one of the eight variables and needs `rows ≤ 256` until 4A; refuse beyond that with the row count. (3) The row variable is existential: it must be projected away before counting, because XLOG inputs are sets. Deduplicate the relation at intake and assert it.
- **Gate:** the 7 rows agree.
- **Fixture:** `r(a,b,c1)` and `r(a,b,c2)`, counted by `a`, gives 2; asked for existence, it gives one bit.
- **Disable runs:** drop the unused column under the count → 1 instead of 2 → red. Skip deduplication and count → a duplicated row changes a count. Drop one column's atom → red.

### D-XCPU-2C Negation inside a body
- **Today:** `keep(X,Y) :- pair(X,Y), not blocked(X)` and the pair form are refused as `JoinSide`/`FilterOver`. Pair planes have `andnot_assign`; sets have `and_not`.
- **Steps:** (1) negated one-column atom → `Restrict` with the complement within the tile's used positions. (2) Negated pair atom whose variables are both in the head → compute the positive body plane, then `andnot`. (3) Negated pair atom with a variable not in the head → add the complement plane as a presence operand. The complement is taken over positions that exist, never over padding bits. (4) Unsafe negation stays XLOG's compile error.
- **Oracle:** naive arm, plus Datafrog's negation.
- **Gate:** both refused rows agree; a fixture with 200 of 256 positions used proves padding never leaks.
- **Disable runs:** complement over all 256 → red. Skip the `andnot` → red.

### D-XCPU-2D `count` with one group key
- **Needs:** 1B.
- **Steps:** (1) `GroupBy` over an admitted body with one key and `Count` calls 1B. All body variables are part of the binding, also those that appear nowhere else. (2) Two keys: 1C's callback with the second key as `value`. (3) No key: `body_answer(..).count`. (4) The count is `U64` by XLOG's own type rule; it leaves as a value lane, not as a cube id.
- **Gate:** `examples/xlog` count programs and a fixture where counting rows, distinct values and bindings gives three different numbers.
- **Disable run:** drop a variable that appears only in the body → red.
- **Refuse, by name:** three or more keys; counts that feed a join (needs 3A's value intake).

### D-XCPU-2E A wide head that keeps only some variables
- **Today:** `Refusal::Existential`.
- **Steps:** (1) heads with two variables: `body_pair_over` already projects. (2) Three to eight: walk the kept variables first and stop at the first witness of the rest. Implement it as a plan constraint in the cube (kept variables before dropped ones), not as emit-and-deduplicate.
- **Gate:** agreement with distinct projection; the number of emitted rows equals the answer, not the number of witnesses.
- **Disable run:** let the planner ignore the constraint → a fixture with many witnesses emits duplicates.

### D-XCPU-2F Filters over typed columns
- **Today:** `Refusal::Filter`: only `col == const`, and `u32`.
- **Steps:** (1) evaluate the comparison once per distinct value of the column with `compare_arithmetic_values`, giving a set. (2) That set is a `Restrict`. (3) A comparison of two columns: `col != col` exists; `<`, `<=`, `==` between two columns become a presence plane over their value order, built once per pair of columns. (4) NaN, signed zero and mixed widths follow `arithmetic_eval.rs`; add the cases to the test, do not decide them.
- **Gate:** the 16 float rows agree through 0D's oracle.
- **Disable run:** compare floats as bits → `-0.0` and NaN cases turn red.

### D-XCPU-2G `is` expressions
- **Steps:** (1) an expression over one variable: a value lane computed once per distinct input; the result is a new id in the frame only if it is joined or returned. (2) Over two variables: per surviving pair, at egress if the result is only returned, else as a derived relation. (3) Division by zero, overflow and casts: whatever `evaluate_arithmetic_expression` does, including its error.
- **Gate:** the 17 `is` rows agree.
- **Disable run:** wrapping instead of the function's overflow rule → red.
- **Refuse, by name:** recursion through `is` that would create new ids without bound. XLOG has an iteration limit; honour it and report it.

### D-XCPU-2H sum, min, max, logsumexp
- **Needs:** 1C.
- **Steps:** (1) XLOG accepts U32/U64 for sum, min, max and F64 for logsumexp (`infer_aggregate_result_type`); keep exactly that. (2) Sum in `u128`, then apply XLOG's own result width and overflow rule; find that rule in the source and cite it in the PR. If the GPU wraps and the documentation says nothing, that is stop rule 1. (3) logsumexp: two passes, maximum first, in position order so the result is repeatable.
- **Gate:** the 3 aggregate census rows, plus one fixture per operator where a value repeats under two bindings.
- **Disable run:** sum over distinct values → red.

### D-XCPU-2I Recursion without row sets
- **Today:** `continuation.rs` keeps one binary member as planes. Every other recursive component (mutual recursion, two binary members, rows put by the host) takes `recursive_scc`: `BTreeMap<Label, BTreeSet<Vec<u32>>>` for `delta` and `full`, a membership test per row, and each round **adds both the new and the whole relation to the cube again**, so the cube grows with the number of rounds.
- **Steps:** (1) one `full`, `delta`, `next` plane per binary member, reserved before round one. (2) The depth test of L9 per member; the component stops when every `next` is empty. (3) `delta` and `next` swap; `delta.clone(); andnot_assign(&delta)`, which copies a plane to obtain an empty one, goes. (4) Host rows for a member seed its plane. (5) Members with one column are masks of `n` bits. (6) Remove `recursive_scc` once wide members have 4D; until then it serves only those.
- **Gate:** mutual, nonlinear and seeded recursion equal the naive arm; the number of cube relations is the same before and after; rounds after the first allocate nothing.
- **Disable run:** forget the depth test → a cycle does not end within the round limit → red.
- **Also here:** maps keyed by `Label` become arrays of 256, because a label is one byte.

---

## P3 Product

### D-XCPU-3A Typed host intake and result
- **Today:** `CubeExecutor` takes `u32` pairs and returns `Vec<Vec<u32>>`; `LogicQueryResult.buffer` is a `CudaBuffer`; `LogicScalarValue` is already a host type.
- **Goal:** programs with symbols, strings, 64-bit integers, floats and booleans enter and leave without a GPU type.
- **Files:** new crate `XC/xlog-cpu` (standalone like `xlog-cube`, depends on it), later the only executor crate.
- **Steps:** (1) one sorted value lane per scalar type; an id is a value's rank in it, so range filters stay sets and decoding is an index. The lane is built once at intake by sorting; no hash map holds it, and nothing looks a value up during a run. (2) `HostRelation { schema, columns }`: one typed lane per column, not rows. (3) `HostQueryResult { relation_name, columns, sort_labels, relation }`, mirroring `LogicQueryResult` minus the buffer. (4) `LogicScalarValue` moves to `xlog-core` and `xlog-gpu` re-exports it: one type, two users.
- **Gate:** round trip for every `ScalarType`, including empty strings, `i64::MIN`, NaN payloads and `-0.0`.
- **Disable run:** share one value lane across types → `1u32` equals `1i64` and a test turns red.

### D-XCPU-3B `xlog run` on CPU
- **Needs:** 3A, 2A–2D; 0B before merge.
- **Today:** `run_deterministic` builds the CUDA provider first. In the CLI only `run`, `solve` and `prob` need one; `explain`, `extract`, `manifest`, `repl` and `watch` do not call `make_provider`.
- **Steps:** (1) binary `xlog-cpu` in the new crate with the same argument names as `RunArgs`, minus `--device`, `--memory-mb` and `--wcoj`; those are refused with a message, not ignored. (2) Imports and modules through the same `resolve_program_imports` route; if it is private to the CLI, move it to `xlog-logic` and let both call it. (3) `--input` reads Arrow IPC into 3A's lanes. (4) Limits (`--max-iterations`, `--max-tuples-per-relation`, …) are enforced or refused, never dropped. (5) A refused program prints the refusal and exits non-zero with no partial answer.
- **Why a second binary for now:** the workspace must not resolve the lance-graph git dependency until the switch (13A). The binary disappears then; it is not a shim.
- **Gate:** runs in a container without `libcuda`; output bytes equal the CLI's formatter for `pretty`, `csv`, `arrow` and `json`.
- **Disable run:** ignore `--max-iterations` → red.

### D-XCPU-3C Every ordinary example has a verdict
- **Goal:** gate G-B.
- **Steps:** a runner over `examples/xlog` (48) and `examples/language-completeness` (21) that compares with 0D's oracle and writes ledger rows.
- **Gate:** none is `unknown`; each refusal names a card; the count of `empty-only` is printed.

---

## P4 Scale

### D-XCPU-4A Bodies across tiles
- **Today:** body terminals return `CubeRefusal::Tiled`; two-relation joins, reach and `closure_wide` already work across tiles (EXO-338).
- **Design note must answer:** which variables span tiles; the cost of rows as `n/64` words when `n` is wide (up to `MAX_POSITIONS`, about one million); whether a sparse row form is needed, and which existing one (`nary_groups`, Codec9, `WideRows`) it is. Do not invent a new one.
- **Split:** 4A-1 bodies where all variables share one tile (loop over tiles); 4A-2 one spanning variable; 4A-3 the general case.
- **Gate:** the 1B and 2B corpora with ids renamed so they fall into 1, 2 and 5 tiles give the same answers; peak memory below the dense `n²` plane, measured.
- **Disable run:** loop over the diagonal tiles only → the cross-tile fixture turns red.

### D-XCPU-4B Recursion across tiles
- **Needs:** 4A-2. `closure_wide` is the linear special case and its oracle.
- **Goal:** `continuation.rs` runs with planes that span tiles.
- **Also fix:** `delta.clone(); andnot_assign(&delta)` builds an empty plane by copying a full one; give `PairAnswer` a `zeroed_like`.
- **Gate:** transitive closure over 3 tiles equals `closure_wide`; mutual and nonlinear recursion equal the naive arm.

### D-XCPU-4C Packed egress
- **Today:** `type Rows = BTreeSet<Vec<u32>>` in `xlog-cube/src/lib.rs`: one allocation per row, a banned carrier. Dense egress at `n = 256` misses the time gate.
- **Steps:** (1) results are 3A's column lanes in the cube's own order. (2) A union of two rules' answers happens on planes or on sorted lanes, never in a set of rows. (3) Sorting for display belongs to the CLI formatter.
- **Gate:** no per-row allocation (allocation test); every test compares through the lanes.
- **Disable run:** emit one rule's rows twice → the set comparison catches the duplicate.

### D-XCPU-4D Recursion over wide heads
- **Is:** D-XLOG-NARY-3. Take that id's text from `xlog-nary-dr-presence-v1.md`; this row only orders it.

---

## P5 Demand

### D-XCPU-5A A bound aggregate that is not recursive
- **Today:** `magic_sets.rs` answers "no bound recursive query eligible for magic_sets" for non-recursive programs, and refuses aggregation, negation, mutual recursion and helpers inside a recursive rule.
- **Goal:** `?- total(7, N)` over a grouped count touches one group.
- **Steps:** (1) in `xlog-logic`, report a new eligible case: non-recursive head, group key bound by a constant. Do not rewrite rules; attach the bound to the plan's existing `magic` seed. (2) In `xlog-cube`, that seed is the `Restrict` on the group variable (1B step 4).
- **Gate:** same answer as unbound then filtered; a counter shows one outer iteration.
- **Disable run:** push the bound below an aggregate on a column that is **not** a group key → a wrong count; the rewrite must refuse this and a test must prove it.

### D-XCPU-5B Fully bound reachability from both ends
- **Idea:** Nucleoid walks forward from the start and backward from the target. The cube has `SetExpr::Reach` and `reach_back`.
- **Steps:** when both arguments are bound, expand the smaller frontier each round and stop at the first common bit.
- **Gate:** same truth value over random graphs; fewer rounds or words read on a graph with a large forward and small backward region, reported.
- **Disable run:** stop when either side is exhausted without testing the meeting → red.

### D-XCPU-5C Count no further than asked
- **Goal:** demand carries how much of a count is needed: `exists` 1, `= 1` 2, `>= k` k, otherwise unlimited.
- **Steps:** (1) a `limit: Option<u64>` on 1B; the walk stops a group once it is reached. (2) The rewriter sets it when a count is only compared with a constant. (3) With `limit = 1` it must be the existing presence path, not a third code path.
- **Gate:** for every `k`, the comparison result equals the full count's; the walk's step counter falls on a skewed fixture.
- **Disable run:** set the limit to `k - 1` for `>= k` → red.

---

## P6 Change

### D-XCPU-6A Which components a change reaches
- **Today:** `classify_affected_sccs`, `contains_non_monotonic_ops`, `body_strictly_requires_any_rel` in `xlog-runtime/src/executor/dred.rs` use no GPU type apart from calling `Executor::collect_scan_rels`.
- **Steps:** move them, with `collect_scan_rels` and their tests, to `xlog-ir` (plan analysis) and let the GPU executor call them there. No copy.
- **Gate:** the moved tests pass unchanged; `xlog-runtime` still checks.

### D-XCPU-6B Delete and rederive on planes
- **Today:** XLOG's phases are over-delete against the old state, subtract, rederive and insert, for one positive recursive component. The cube can add and retire edges and recomputes a closure's affected rows. `dred.rs` already contains a pure-CPU reference of the algorithm in its tests.
- **Steps:** (1) over-delete is a semi-naive run of the deletion plane against the **old** planes, collecting into `gone`. (2) `kept = full and-not gone`. (3) Rederive: rows of `gone` that a rule derives from `kept`. (4) Insert: the ordinary continuation seeded with rederived rows and new edges. (5) Components with negation or aggregates recompute, as XLOG does.
- **Oracle:** full recomputation; the reference in `dred.rs` as second.
- **Gate:** diamonds, cycles, self loops, nonlinear rules and simultaneous adds and deletes over random sequences; net changes to downstream components are exact.
- **Disable runs:** over-delete against the **new** state → red on a cycle. Skip rederive → red on a diamond.
- **Not here:** maintaining derivation counts. They are wrong for cyclic deletes.

### D-XCPU-6C Recount only the groups a change touched
- **Beyond XLOG,** which recomputes every aggregate component.
- **Steps:** the groups touched are the group projection of the bodies that read a changed row, computed against old and new state; run 1B restricted to them; write only those slots.
- **Gate:** equality with a full recount over random change sequences, including a group that becomes empty and one that appears.
- **Disable run:** use only the new state to find touched groups → a disappearing group keeps its old count.

### D-XCPU-6D Preview a change
- **Today:** `Cube::stage`, `stage_closure`, `check_commit`, `commit`.
- **Goal:** `added` and `removed` per head for a staged change, committing nothing. Two and-nots.
- **Gate:** commit after preview gives exactly the previewed difference; a dropped stage changes nothing.

---

## P7 Epistemic

### D-XCPU-7A Probe: how many of the 202 become ordinary programs
- **Today:** the census stops at "RIR lowering boundary" for `know`/`possible`. `xlog-logic/src/epistemic.rs` runs on the host and has `classify_recursive_epistemic_program`, `reduce_epistemic_program_to_ordinary`, `try_reduce_case_a_recursive_epistemic_program`, `try_plan_stratified_epistemic_program`, `split_epistemic_program`.
- **Steps:** add columns to the census: class, which reduction applied, reduced program admitted by the cube, reduced answer non-empty. Change no executor.
- **Important:** the source says the single-pass reduction must be validated by the epistemic plan, and that membership is checked afterwards. "Reduces" is therefore not "agrees".
- **Gate:** all 202 rows classified; the numbers decide the split between 7B and 7C.

### D-XCPU-7B Programs that are ordinary after reduction
- **Steps:** (1) admit only classes the source proves equivalent: recursive case A, case B and modal cycles under FAEEL. (2) For the single-pass class also run the membership test and the world-view constraints on the cube: `know` is presence in every accepted world, `possible` in at least one.
- **Oracle:** `run_generate_propagate_test` over all candidates for small programs. It is explicit-candidate and bounded; keep fixtures under its guard.
- **Gate:** the epistemic census rows of these classes; both FAEEL and G91 where they differ.
- **Disable run:** treat `possible` as `know` under G91 → red.

### D-XCPU-7C Many world views
- **Today:** the GPU generates candidates, propagates, tests membership and validates (`epistemic_workspace.rs`, `epistemic.cu`).
- **Shape:** one world is one bit; a candidate set is a mask over at most 64 worlds per word; propagation is AND with literal masks; accepted views are the surviving bits. Beyond the word, iterate words. This is a fold, not a list of worlds.
- **Gate:** all 210 epistemic examples have a verdict; fixtures with zero, one and several accepted world views give exactly that number.
- **Disable run:** accept a candidate before foundedness is checked → `test_epistemic_faeel_foundedness` equivalents turn red.

### D-XCPU-7D Negation cycles and G91
- **Steps:** (1) genuine negation cycles need the well-founded alternating fixpoint: two planes, true and possible, each step a full 2C evaluation. `xlog-prob/src/wfs.rs::evaluate_wfs_rules` is the CPU oracle. (2) G91 exact tuple cycles use the descending fixpoint from `try_prepare_g91_compatibility_reduction`.
- **Gate:** the three truth values appear in the fixtures.
- **Not here:** choosing between FAEEL and G91 defaults.

---

## P8 Probability (`XC/xlog-prob`)

### D-XCPU-8A Exact inference with a CPU circuit compiler
- **Today:** provenance → PIR → CNF (`cnf.rs::encode_cnf`) and evaluation (`ddnnf.rs::eval_log_wmc`) run on CPU. The compiler from CNF to decision-DNNF is `compilation/gpu_d4` only.
- **Steps:** (1) `kc/compile.rs`: decide a variable by `decision_order.rs`, propagate units, split into components that share no variable, cache components in a table of fixed size (slot chosen from the masks of open variables and live clauses, the full key compared, an older entry overwritten), emit `DecisionDnnf` and `Xgcf` through `xgcf.rs::from_ddnnf`. Decomposable and deterministic by construction; smooth in the evaluator as today. (2) A budget on decisions and nodes: exceeding it is a typed refusal, not a partial circuit. (3) `ExactDdnnfProgram` gets a CPU constructor. (4) Validate small circuits by enumerating assignments; large ones by the equivalence check of 9B.
- **Oracle:** enumeration up to 20 variables; the numbers asserted in `xlog-prob/tests` and `examples/prob`.
- **Gate:** all example programs; evidence with probability zero is an error, not NaN.
- **Disable runs:** drop unit propagation's implied literals from the circuit → wrong weight. Cache a component without its variables → wrong weight on a fixture with a free variable.
- **Cost:** cold; report µs per program and node count.

### D-XCPU-8B Monte Carlo without the GPU sampler
- **Today:** `McProgram::evaluate_cpu` (feature `host-io`) evaluates each sample on the host but takes the sample matrix from the GPU. The kernel is SplitMix64 keyed by `seed ^ (index · 0x9e3779b97f4a7c15)`, high 32 bits, `(r + 0.5) · 2^-32 < p`.
- **Steps:** (1) the same generator on CPU, bit for bit, including clamping and forced variables. (2) `evaluate_cpu` takes its samples from it and needs no provider. (3) Then make it fast: 64 samples are one word per fact, so a rule body is an AND over sample words, and a program without recursion evaluates 64 worlds at once. Recursive programs iterate until no word changes.
- **Gate:** known sample vectors computed by hand from the formula for a fixed seed; the word version equals the per-sample version exactly; exact values from 8A lie in the interval.
- **Disable run:** use the low 32 bits → the vector test turns red.

### D-XCPU-8C Gradients and weights
- **Steps:** backward pass over `Xgcf` in log space; weight tables from `gpu_weights.rs` on host. Check against central differences.
- **Gate:** gradient tolerance of the master plan; a query with a zero-probability branch stays finite, as `gpu_cache.rs` requires.

### D-XCPU-8D Epistemic evidence
- **Steps:** `epistemic_production.rs` and the bounded helpers in `epistemic.rs` take 7B/7C results as masks. **Needs:** 7C, 8A.
- **Gate:** the cases of `xlog-prob/tests/epistemic_prob*.rs`, ported by their inputs and expected values.

---

## P9 Solving (`XC/xlog-solve`)

### D-XCPU-9A A CPU solver behind the existing trait
- **Today:** `trait AssumptionSatOracle { fn solve_assumptions(..) -> Result<GpuCdclAssumptionOutcome> }` in `maxsat.rs`; GPU implementation, and `TestAssumptionDpllOracle` in tests. `solver.rs` is a local-search solver and cannot prove UNSAT.
- **Steps:** (1) a CDCL solver: two watched literals, first-UIP learning, restarts, assumptions with a final conflict core, clause database reuse across calls. Clauses, watches and trail live in storage reserved from the instance size; learning past the reserve triggers clause deletion, not growth. Written here, no external crate (stop rule 3). (2) Rename the outcome type to drop `Gpu` once both callers use it. (3) `max_conflicts` reached is UNKNOWN, never UNSAT.
- **Oracle:** the test DPLL, on random 3-SAT near the threshold and on pigeonhole.
- **Gate:** every model satisfies the clauses; every core is itself unsatisfiable under the DPLL.
- **Disable runs:** drop one learned clause's asserting literal → red. Return the assumptions instead of the core → the "core is smaller" fixture turns red.

### D-XCPU-9B MaxSAT, equivalence checks and the production adapter
- **Steps:** `GpuMaxSatSolver` takes the oracle as a value; `compilation/validation.rs` and `production.rs` call 9A.
- **Gate:** `examples` and `xlog-solve/tests` weighted instances give the same optimum; timeouts give a lower and an upper bound that enclose it.

### D-XCPU-9C UNSAT proofs
- **Steps:** write a DRAT log from 9A and check it with a small in-crate checker.
- **Gate:** a corrupted proof line is rejected.

---

## P10 Induction (`XC/xlog-induce`)

### D-XCPU-10A Exact coverage counts from the cube
- **Today:** `induce_exact` counts positives and negatives covered per candidate rule on the GPU and reduces on the host (`reduce.rs`).
- **Steps:** a candidate is a two- or three-atom body; coverage is popcount of its pair plane AND the example plane. Batch by shared prefixes: the plane of a common subbody is computed once.
- **Oracle:** `score_pattern_reference` (`nary_reference.rs`), after proving its canonical patterns equal the four topologies.
- **Gate:** the kept rules, counts and tie diagnostics are identical.
- **Disable run:** count witnesses instead of covered examples → red.

### D-XCPU-10B n-ary induction
- **Steps:** the flat walk in `nary_layout.rs` is already host code; call it from `induce_exact_nary` in place of the kernel, then replace it by body folds where the pattern is a cube body.
- **Gate:** equality with the reference over the crate's own fixtures.

### D-XCPU-10C Soft scoring without a provider
- **Today:** `score_soft_candidate_rules` is CPU. `induce_soft_gpu` and `evaluate_ensemble_vjp` need a provider.
- **Steps:** route both to the CPU functions; rename without `gpu`.
- **Gate:** `f64` finite differences for the ensemble gradient.

---

## P11 Models: census first

### D-XCPU-11A What the trained models need
- **Today:** `xlog-world-model` (28,453 lines), `semantic_transition` (about 56,000 lines in `xlog-cuda`), `tensor.cu`, `qwen4_moe.cu`, `joint_solve.cu`, `semantic_*.cu`; `pyxlog/src/semantic_transition` and `causal_decoder`. A test-only `qwen4_moe/reference_cpu.rs`.
- **Deliverable:** a table, no code: per tensor or model operation: name, shapes, dtype, who calls it, forward/backward, existing CPU counterpart (`reference_cpu.rs`, `ndarray::simd`, `lance-graph-onnx`, `lance-graph-tflite`), floating-point operations per step at the shipped sizes, memory for the shipped checkpoint, and which user-visible function dies without it. Plus an estimate of time per step on CPU **from a measured matmul on this class of machine**, labelled as estimate.
- **Then stop.** Three options for the owner: full CPU port; CPU inference only; the crates leave XLOG and consume it.

### D-XCPU-11B … 11F (blocked on 11A)
Only their order and oracle are fixed: 11B tensor operations through `ndarray::simd`, checked against `f64` scalar versions · 11C decoder forward, checked against committed snapshot outputs · 11D backward and optimiser, checked by central differences and one training step on a small problem · 11E Qwen4, checked by `reference_cpu.rs` · 11F semantic transition: publication, refusal and restoration rules of `ENGINEERING.md` hold unchanged. `grid_world/relational.rs` is Datalog and DRed: it moves with 6B, not here.

---

## P12 Surfaces

### D-XCPU-12A Python logic · 12B Python probability, solve, induce
- **Steps:** `pyxlog` classes hold 3A's host relations. Names and signatures stay; `device=`/`memory_mb=` raise a clear error when they cannot be honoured. Zero-copy to NumPy through the buffer protocol.
- **Gate:** the logic, probability, solve and induction tests in `python/tests` that do not need Torch on CUDA; the wheel imports without `libcuda`.

### D-XCPU-12C DLPack on CPU
- **Steps:** `dlpack.rs` exchanges tensors with `kDLCPU` (device type 1). Ownership and the deleter follow the existing implementation. A CUDA tensor is refused, never copied silently.
- **Gate:** round trip with NumPy and CPU Torch; the deleter runs exactly once.

### D-XCPU-12D `xlog prob`, `xlog solve`
- **Gate:** `examples/prob` through 3B's binary, exact and Monte Carlo; `--allow-cpu-oracle` disappears because the path is no longer an oracle.

---

## P13 Removal

### D-XCPU-13A CPU becomes the only choice users see
- **Needs:** gate G-D, 0B, and the owner's yes.
- **Steps:** `xlog-cli` and `pyxlog` depend on `xlog-cpu`; the workspace resolves lance-graph; `xlog-cube` and `xlog-cpu` join the workspace; the separate binary is removed. Pin policy for the lance-graph dependency is stated in the PR: a branch dependency plus the committed `Cargo.lock`.

### D-XCPU-13B Delete CUDA
- **Needs:** gate G-E. Split by crate, leaves first: kernels and `xlog-cuda-tests` last user, then `xlog-runtime` execution, `xlog-gpu`, then `xlog-cuda`, `cudarc`, `XLOG_NO_CUDA_CHECK`.
- **Gate:** `cargo tree` shows no `cudarc`; `grep -ri cuda crates` finds only history and changelog; every ledger row still has its verdict.

### D-XCPU-13C What happens to the 161 + 462 GPU tests
- **Rule:** a test of XLOG behaviour is ported by its input and expected output before its file is deleted. A test of a GPU mechanism (allocation, launch, residency) is deleted and its ledger row says so.

---

## P14 Convergence (lance-graph)

### D-XCPU-14A Ascent and Crepe arms
- **Steps:** beside naive and Datafrog in `xlog-coverage-probe`. Both are compile-time engines, so translate a fixed list of census programs by a generator and commit the output. A shared translation bug is possible: the naive arm stays the judge.
- **Gate:** all arms agree on non-empty answers; each arm prints how many programs it judged.

### D-XCPU-14B Rewrites certified by equality saturation
- **Steps:** each rewrite of P1–P5 (component product, bound group push-down, set for filter, both-ends reach) is a rule in the existing `egglog-r2il-probe`; the certificate is the proof term. State for each the observation it preserves: existence, distinct count or bag count. A rule valid only for existence must be rejected under a count.
- **Gate:** pushing a bound below an aggregate on a non-key column is **rejected**.

### D-XCPU-14C DialEgg
- **HYPOTHESIS:** useful only if an MLIR form of a plan exists. First step is a one-page check whether one does. If not, close the card.
