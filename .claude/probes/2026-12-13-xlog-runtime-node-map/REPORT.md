# xlog-runtime node kinds, mapped from compiler facts (W3)

Plan: `.claude/plans/xlog-register-shape-v1.md` W3. Question: what physics does each RIR node kind
of `xlog-runtime`'s CUDA executor run, and does the cube answer that kind yet?

## Method

- **Index.** rust-analyzer facts over the whole xlog workspace at `0e36e3d`, taken with
  `crates/sag-ra-probe` (`GRAPH=1`, salsa pinned by #2358). No CUDA is needed: rust-analyzer does
  not compile the crate. 336 local crates, 16,659 bodies, 16,529 lowered to MIR (99.2%), 130 errors
  (`index-summary.tsv`), 1 min 57 s.
- **Map.** `node_map.py` reads the `call` and `node` rows. The arms of
  `Executor::execute_node_uncached_inner` (`node_dispatch.rs`) are cut at their source offsets. Each
  arm's direct callees are closed transitively over `xlog_*` and `cudarc` symbols, stopping at
  re-entry into `execute_node*` (the child dispatch), so a row counts its own node kind's work only.
  `MultiWayJoin` and `ChainJoin` share one arm that runs their join-tree `fallback`.
- **Census.** The refusal reasons of `census-0e36e3d.tsv`, grouped.

Reproduce:

```sh
cd <xlog checkout> && GRAPH=1 <lance-graph>/crates/sag-ra-probe/target/release/sag-ra-probe "$PWD" > ra.tsv
python3 node_map.py ra.tsv <xlog checkout> > node-map.tsv
```

## The map (`node-map.tsv`)

| node kind | functions reached | of them CUDA (`xlog_cuda`, `cudarc`, `Cuda*`) | cube today (census `0e36e3d`) |
|---|---:|---:|---|
| Unit | 271 | 262 | no rule needs it alone |
| Scan | 261 | 240 | answered (`materialize_view`, #2355) |
| Filter | 394 | 338 | `col == const`, `col == col` answered; 16 rules refused: "filter other than `col == const`" |
| Project | 449 | 377 | column projections answered; 34 rules refused on computed or out-of-range columns (28 on data), 7 on `Project over Project`, 3 on `Project over GroupBy` |
| Join | 576 | 506 | one-key inner joins and join trees answered as cube joins and recipes; 4 refused on a join key outside its input |
| GroupBy | 568 | 519 | refused (3 rules, via `Project over GroupBy`) |
| Union | 439 | 420 | rule disjunction answered (one head, several rules); an RIR `Union` node is not admitted |
| Distinct | 422 | 410 | implicit: heads are sets |
| Diff | 442 | 414 | one-column negation via mask `AndNot` (`sets` route); otherwise refused |
| Fixpoint | 460 | 423 | recursive SCCs answered semi-naively, plus the `reach` route |
| TensorMaskedJoin | 632 | 564 | refused |
| MultiWayJoin / ChainJoin | runs its `fallback` | — | answered through the fallback as recipes |

Further refusals, not one node kind: 25 not a binary relation in the cube (n-ary, 21 on data),
24 reading a refused relation (cascade), 5 XLOG behaviour words (`0xFFFF :: 0xF100`).

## Reading

- **Every node kind's own physics is mostly CUDA** (84–97% of the functions it reaches). There is no
  CPU path inside `xlog-runtime` to keep. The reactor swap replaces the physics below the `Executor`
  surface, as the plan says.
- **The order of W4 follows the counts**, not the node kinds: n-ary relations and computed columns
  (59 rules, before the 24 cascades), then comparison filters (16), then aggregates (3) and
  `TensorMaskedJoin`.
- **What this does not show.** Reach counts are an upper bound on what an arm can run, not what it
  runs on a given plan. Dynamic dispatch through trait objects is not resolved by the call rows.
  Test-only code is indexed but no row here reads it. The CUDA count matches by symbol name, so a
  helper named `*cuda*` that runs on the host is counted as CUDA.
