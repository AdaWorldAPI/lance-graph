# XLOG fold scratch reuse, orientation reads, dense egress decomposition

**Status:** MEASURED (lance-graph `6724712b4`, branch `ccr-85acaff0-oszq40-fold-scratch`).
Orientation and egress numbers come from temporary probes that were not committed.

## Scratch reuse (`body.rs`, `Walk::at_v`)

- `bind_leaves` allocated `at_v` once per bound position; `Walk` now owns it
  and clears it per call.
- Allocations per fold:

  | fold | n=64 before | n=64 after | n=256 before | n=256 after |
  |---|---|---|---|---|
  | `body_pair` | 80 | 17 | 272 | 17 |
  | `body_pair_over` | 85 | 22 | 277 | 22 |

  The same counts hold for sparse and dense inputs.
- Latency, median of 5 alternating runs on an idle machine:
  - sparse n=256: 28.2 → 23.7 µs (relation atom) and 29.1 → 24.7 µs (presence atom);
  - sparse n=64: 8.1 → 6.9 µs;
  - dense: −2 to −3%, within noise.
- Pinned by `tests/fold_allocations.rs`, which asserts the allocation count is
  the same at 64 and 256 positions. The disable run, restoring the
  per-position `Vec::new()`, fails with 80 vs 272.

## Orientation reads (input to lazy backward; not implemented)

- Per atom, the walk reads exactly ONE orientation, fixed when the plan is
  built:
  - forward when the atom's first variable is bound first;
  - backward otherwise (`e(Y,X)` or `P(Z,Y)` shapes).
- Measured on triangle, `P(X,Y),e(Y,Z)`, `e(X,Y),P(Y,Z)`, `e(Y,X),P(Y,Z)` and
  `e(X,Y),P(Z,Y)`, sparse and dense, n=64 and 256:
  - the unused direction had 0 row reads in every case;
  - its only reader is the planner's `sel` scan over the whole block.
- `sel(bwd)` = set bits / live columns / n. Both terms come from the forward
  rows plus the column-OR that presence prep already computes (`body.rs:326-335`).
- So a presence operand's transpose (one 8 KiB block and an about 19 µs
  transpose at n=256) can be built only when the plan selects backward for
  that atom.
- OPEN: the `Split`/`candidates_bound` path chooses its bind order by `sel`;
  the read pattern was measured only for the shapes above.

## Dense witness egress (FAILED GATE, ms-scale; not a result)

- A dense n=256 triangle has 671,058 witnesses: 16 MB flat.
- The witness fold costs about 7–15 ms.
- Converting the flat witnesses to `BTreeSet<Vec<u32>>` costs 22–38 ms, 3–5× the fold.
- A packed-key sort and dedupe of the same witnesses costs about 2 ms.
- distinct == witnesses. A wide head that names every variable once (xlog#23)
  is a bijection on the witness, so dedupe inside one recipe is redundant;
  only a union across recipes can repeat.
- The output itself is demanded. The avoidable part is the per-row `Vec` and
  the tree, not the fold.
