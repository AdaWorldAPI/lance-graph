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

- every relation is lanes owned once, in DR coordinates, read in place through a DT64 binding;
- every rule body is a cube view or a recipe over those lanes, folded to masks and counts;
- a derived relation is a virtual tuple bag: one position list per side into lanes that already
  exist, never rows;
- the only rows built are the cells a caller downloads;
- XLOG's behaviour words (`functor/3`, `arg/3`, `=../2`, aggregates, arithmetic heads) are `F###`
  methods on the register read, not executor branches;
- Datafrog, Ascent, Crepe, the naive AST oracle and egglog/DialEgg converge in CI as oracles and
  rewrite certifiers, never as runtimes;
- `xlog-runtime`'s CUDA executor is removed only per node kind, once the census shows that kind fully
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

`crates/lance-graph-xlog/src/cube.rs`: the cube owns every relation (`Rel { cols, live }`) and takes it
as `&[(u32, u32)]` (`Cube::new`, `add_relation`). It already lends its lanes outward (`CubeLanes`,
`RelationSource`), but it cannot read a relation it does not own.

## 3. The shape (decisions)

- **D1 — one owner.** XLOG's relation store owns each relation's lanes, in the cube's DR coordinates,
  placed once by `MapTable` at intake. It is a `LaneSource + PresenceSource`: class = the relation's
  codebook label, fields = column positions, basis witnessed by `BasisDigest`. No `String` key after
  intake; the name exists only at the boundary (`Codebook::intern` / `label`).
- **D2 — the cube references, it does not copy.** A referenced relation in the cube holds only a
  `LaneBinding` (addresses, no data). A terminal over it takes the store and the source and borrows the
  lanes per call (`borrow_all_present_bound`), checked once per call, exactly as `Reader::open_at` does.
  `Cube` gains no lifetime; nothing is cached past the call. Owned relations stay as they are for
  existing callers.
- **D3 — derived relations are virtual tuple bags.** A join's result is `(selL, selR)` position lists
  into the two sides' lanes, row `i = (laneA[selL[i]], laneB[selR[i]])`, held by the store as a
  selection (`SelectionSource`), read through the pointer table. A non-recursive head is its recipe
  (P2). Set semantics where XLOG needs a set is the presence plane (`PairPlane`), never a `BTreeSet`.
- **D4 — recursion folds over planes.** A recursive SCC's `full` and `delta` are presence planes;
  `delta' = new ∧¬ full` is a mask fold. Generic monotone SCC is P4 (EXO-73).
- **D5 — egress.** `relation()` decodes cells only at the edge, through the cube's named row builders.

## 4. Waves (each a PR or PR pair; merge when CI is green)

| wave | repo | change | gate |
|---|---|---|---|
| W1a | lance-graph | `Cube` referenced relations (D2): reference by binding; `scan`/`bind`/`join`/`support`/`bag_count`/`materialize_rows` over them with the source passed per call | referenced ≡ owned on random bags; stale frame, changed basis, foreign space refused; disable runs |
| W1b | xlog | `xlog-cube` store as the owner (D1); drop `Store::rows`, `String` keys, pair copies; single bodies read through the binding | census: same agree/refuse counts, 0 disagree |
| W1c | lance-graph | coverage probe follows W1b's API | probe tests green |
| W2 | xlog + lance-graph | derived heads as virtual tuple bags and planes (D3, D4); magic seeds as store lanes | census unchanged or better, 0 disagree |
| W3 | lance-graph | Codegraph over `xlog-runtime` (rust-analyzer; Charon needs CUDA to compile): one row per node kind, its behaviour and its native answer | coverage table committed |
| W4… | both | refused classes closed from the W3 map, largest first (n-ary heads, filters, negation, aggregates, union/diff); behaviour words as `F###` | per-class oracle gate + disable run |
| W5 | lance-graph | CI convergence: census programs against naive, Datafrog, Ascent (virtual form), Crepe; rewrites certified by egglog/DialEgg | all arms agree in CI |
| W6 | xlog | remove a CUDA node kind once its census rows are all native | census |

## 5. Open

- DialEgg: no crate or CI job found in lance-graph (search not exhaustive).
- Whether the store's coordinate lanes or the cube's own lanes should carry the delta log
  (`add_edge`/`retire_edge`) for referenced relations. W1a refuses edge logging on a referenced
  relation by name until decided.
