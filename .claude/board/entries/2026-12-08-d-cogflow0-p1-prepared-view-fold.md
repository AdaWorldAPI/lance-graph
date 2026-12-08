# 2026-12-08 — D-COGFLOW-0-P1-WITNESS: a composed two-leaf view folds under an R2IL-lowered method (witnessed)

**Status:** MEASURED (tests + disable runs). **Crate:** `lance-graph-xlog`. **Base:** `main @ 075602c`. **Coordination:** Linear EXO-555 (CLAIM `1fd11f7e`). **Supersedes the hypothesis grade of** `2026-12-08-d-cogflow0-p1-leafwise-composition.md` for the two-leaf, non-self-join case only.

## Finding

- `Cube::bag_count_view_prepared` (`crates/lance-graph-xlog/src/cube/prepared.rs`) folds a join of two distinct relations under a method whose steps R2IL's `prepare` / `prepare_gated` lowered. A `Prepared` cannot be built outside r2il, so the opcodes come from the lowering authority, not from a caller reading. **MISSING-1 is closed for this terminal without a word table.**
- The method is `COUNT(Present(f_L))`, `COUNT(Present(f_R))`, `*(t0, t1)`. Each count is grouped by its leaf's join column (Quack's `GroupBy{key, Agg::Count}` law). The same word run ungrouped by R2IL gives the marginal, and W5 checks that agreement position by position over the same kept leaf bindings.
- **D3 is witnessed:** one class basis spans both leaves, with one `bind_lanes` per leaf.
- **U1:** operands, targets and the product's order are checked against the join order before evaluation (U1-a, b, e, f).
- **U2:** a relation-local guard, or a conjunction that splits per leaf, is conjoined into the leaf's own degree program (W2, W3). These are refused by name: cross-leaf guards, Kleene guards (EXO-495), plane guards, and a guard on a side restricted on its free column.
- **U3:** the kept leaf bindings are the reuse key. A logged edge refuses them with the frame unchanged (W4), and a stale plan is refused after a rebase (U3-b).
- **Self-joins are refused by name** (P1 scope restriction).
- **Disable runs:** 17 of 17 went red as expected. One redundancy was found: in U3-a the plan-frame check was masked by the cube-frame check, which U3-b now isolates. With `check_bound` disabled, `LeafSpace` still refuses a drifted binding; only with both disabled does a stale binding fold.

## Open

- The EXO-469 positional key: `CubeLanes` still matches predicates by string.
- Self-join occurrence identity.
- Three-valued guards (EXO-495).
- Guard combined with a free-column restriction.
- `LeafClass`, `PlanDrift` and `Gate` are defensive checks with no witness, because a test cannot construct their inputs through the public API.
