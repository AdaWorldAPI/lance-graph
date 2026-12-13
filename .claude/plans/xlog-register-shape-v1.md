# XLOG on the register contract: relations referenced, never passed (v1)

**Status:** PLAN, 2026-12-13. Claim: EXO-469 step 5 (open since #2332), EXO-377.
**Anchors (cited, not re-opened):** #2160 / EXO-332 (`identity[index].key : identity[index].value`,
join last, only returned cells materialized, law lanes, `borrow_all_at`); #2332 / EXO-469 (lanes keyed
by field position, source basis witnessed, no string on bind or check); `register-contract-reconciliation.md`
§0, C5 (relations are bags), C6 (virtual tuple bag, Datafrog/Ascent/Crepe/egglog off the execution path);
`xlog-p2-virtual-correlated-relations-v1.md` (recipes, egress only through the named row builders);
`classid-on-do-call-shape.md` (`0xFFFF :: 0xF###` / `App :: 0xF###` is the behaviour).

## 1. Endgame

All of XLOG runs on lance-graph's register read. No CUDA, no second executor:

- every relation lives once, in the resident cube, read in place through its own reference;
- every rule body is a composed cube view or a recipe, folded to masks and counts;
- a derived relation is the continued view that answers it (a virtual tuple bag), never rows;
- the only rows built are the cells a caller downloads;
- XLOG's behaviour words (`functor/3`, `arg/3`, `=../2`, aggregates, arithmetic heads) are `F###`
  methods on the register read, not executor branches;
- Datafrog, Ascent, Crepe, the naive AST oracle and egglog/DialEgg converge in CI as oracles and
  rewrite certifiers, never as runtimes;
- same interface above, different physics below: `xlog-runtime`'s `Executor` API stays, its CUDA physics is replaced only per node kind, once the census shows that kind fully
  answered natively. Codegraph (#2000) maps each node kind's behaviour from XLOG's source.

## 2. What is wrong today (VERIFIED-IN-CODE, xlog `b64dfb4`)

`crates/xlog-cube/src/lib.rs`:
- intake keyed by `String` and copied as pairs: `base: BTreeMap<String, Vec<(u32, u32)>>`, `sets`,
  `empty`, `empty_sets`;
- a second copy of every cube relation as rows: `Store::rows: HashMap<u32, BTreeSet<Vec<u32>>>`, read
  by single-relation bodies;
- derived heads decoded to `BTreeSet<Vec<u32>>` (`out`, `produced`) and re-added to the cube as pairs
  (`Store::add`); recursive SCCs fold `full`/`delta` as row sets;
- magic seeds checked as sorted `Vec`s (xlog#16).

`crates/lance-graph-xlog/src/cube.rs`: the cube owns every relation (`Rel { cols, live }`) and lends it
(`CubeLanes`, `RelationSource`). The adapter above it keeps second copies instead of reading that
reference.

## 3. The shape (decisions)

One population, one native reference. The resident `Cube` (with its `MapTable` and frame) is the only
owner. Every driver (XLOG, internal callers, graph-flow / Rig, z8run) reads the same population through
the same reference; none keeps a copy.

- **D1 — the resident cube owns.** Host facts enter the cube once, at its intake (DR places each id
  once). XLOG keeps no store of its own: no `Store::rows`, no `base` / `sets` maps after intake, no
  `String` key after the codebook boundary.
- **D2 — reads go through the cube's own reference.** A relation is read through `CubeLanes`
  (`LaneSource + PresenceSource`, positional, basis witnessed) and DT64's `LaneBinding::borrow_all` /
  `borrow_all_at`, or through a cube `View` folded by a terminal. Nothing is cached past the call.
- **D3 — a rule is a composed `Cube::View`; its head is the continued `View`.** No reconstruction and no
  second population: a derived relation is the view (or recipe) that answers it, and a reader composes
  on it. View-facing admission (`bag_count_view_admitted`, `bag_count_view_prepared`, D-COGFLOW-0) is the
  method-admitted terminal; the continuation `internal View → admitted composition → continued View`
  is OPEN there (`docs/research/d-cogflow0-view-admission-delta-v2.md` §3) and is exactly what chaining
  XLOG SCCs needs. Set semantics where XLOG needs a set is the presence plane, never a `BTreeSet`.
- **D4 — recursion is propagation over the resident population.** A recursive SCC's `full` / `delta`
  are presence planes, `delta' = new ∧¬ full` a mask fold: a Pregel superstep (EXO-585; min-label
  witness #2339, parity witnesses #2340) rather than a new driver.
- **D5 — egress only.** `relation()` decodes cells at the edge through the cube's named row builders.

## 4. Synergies (existing work this reuses instead of rebuilding)

| existing | what XLOG gets from it |
|---|---|
| D-COGFLOW-0 view admission (#2324-#2326, `prepared.rs`) | rule bodies as method-admitted view terminals; the open view continuation is shared work, built once |
| co-addressed bag at the law address `x · n + y` (`Cube::mults`, `bag_count`, `restrict`) | `GroupBy count` / sums as weight folds per pair (`W_ab = Σ w_e`), closing the aggregate refusal class without row enumeration |
| Pregel witnesses (EXO-585) | the semi-naive SCC loop as supersteps over active populations (D4) |
| RAP witnesses (EXO-586), ON / WHEN / DO, `0xFFFF :: 0xF###` | XLOG behaviour words (`functor/3`, `arg/3`, `=../2`, arithmetic heads) as registered `F###` methods |
| ThoughtGit `SlotPool`, 64 slots (#2347 P4) | each magic-set demand or alternative derivation as a slot over W0, replayed by recompute; the "seed of another demand" state of EXO-462 is a foreign slot |
| ahead-firing fabric (EXO-584), `BatchWriter` cast / seal | derived heads persist by a cast while computation continues, never by re-ingesting rows |
| Codegraph (#2000) as a resident population | W3's behaviour map of `xlog-runtime` is queried with the same views and XLOG rules (D-REASONING-CODEGRAPH-0), so the parity tool dogfoods the engine |

## 5. Waves (each a PR or PR pair; merge when CI is green)

| wave | repo | change | gate |
|---|---|---|---|
| W1 | xlog (+ lance-graph egress terminal if missing) | `xlog-cube` keeps no second population: drop `Store::rows`, the `String` maps and pair copies after intake; single bodies read through the cube | census: same agree/refuse counts, 0 disagree |
| W1c | lance-graph | coverage probe follows W1's API | probe tests green |
| W2 | lance-graph + xlog | the view continuation (D3): a head as a continued `View`, magic seeds as slots | census unchanged or better, 0 disagree |
| W3 | lance-graph | Codegraph over `xlog-runtime` (rust-analyzer; Charon needs CUDA to compile): one row per node kind, its behaviour and its native answer | coverage table committed |
| W4… | both | refused classes closed from the W3 map, largest first (n-ary heads, filters, negation, aggregates via weight folds, union/diff); behaviour words as `F###` | per-class oracle gate + disable run |
| W5 | lance-graph | CI convergence: census programs against naive, Datafrog, Ascent (virtual form), Crepe; rewrites certified by egglog/DialEgg | all arms agree in CI |
| W6 | xlog | the reactor swap: `xlog-runtime`'s `Executor` surface (and pyxlog, xlog-cli above it) stays; a node kind's CUDA physics is replaced by the cube's once its census rows are all native | census; the executor's own tests unchanged |

## 6. Open

- DialEgg: no crate or CI job found in lance-graph (search not exhaustive).
- The view continuation's admission (D-COGFLOW-0 v2 §3) has no design yet.
- Host intake still copies rows into the executor (`put_relation` / `put_set`) before the cube is
  built per plan. Borrowing them instead (W1, tried 2026-12-13) puts a lifetime on `CubeExecutor` and on
  every caller for a copy that ends when the cube is built; the copy goes away when host facts enter
  one persistent resident cube instead of a per-plan cube (W2).
- W3: `crates/sag-ra-probe` no longer compiles (`ra_ap_hir_ty`, E0061; it tracks no lockfile, so its
  `ra_ap_*` 0.0.358 dependencies resolved to incompatible versions). Pin or bump before W3.
