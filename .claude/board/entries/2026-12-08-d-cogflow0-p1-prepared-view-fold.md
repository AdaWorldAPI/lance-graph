# 2026-12-08 — D-COGFLOW-0-P1-WITNESS: a composed two-leaf view folds under an R2IL-lowered method (witnessed)

**Status:** MEASURED (tests + disable runs). **Crate:** `lance-graph-xlog`. **Base:** `main @ 075602c`. **Coordination:** Linear EXO-555 (CLAIM `1fd11f7e`). **Supersedes the hypothesis grade of** `2026-12-08-d-cogflow0-p1-leafwise-composition.md` for the two-leaf, non-self-join case only.

## Finding

- `Cube::bag_count_view_prepared` (`crates/lance-graph-xlog/src/cube/prepared.rs`) folds a join of two distinct relations under a method whose steps R2IL's `prepare` / `prepare_gated` lowered. A `Prepared` cannot be built outside r2il, so the opcodes come from the lowering authority, not from a caller reading. **MISSING-1 is closed for this terminal without a word table.**
- The method is `COUNT(Present(f_L))`, `COUNT(Present(f_R))`, `*(t0, t1)`. Each count is grouped by its leaf's join column (Quack's `GroupBy{key, Agg::Count}` law). W5 runs R2IL externally over the same kept leaf bindings: per leaf and coordinate, `=` then `COUNT(Field(T0))`, and compares the product of the two results with the fold at every position. It does not run the method's own `COUNT(Present(..))` steps and does not compare the two marginals separately: where one leaf's degree is 0, a wrong degree on the other leaf gives the same product.
- **D3 is witnessed:** one class basis spans both leaves, with one `bind_lanes` per leaf.
- **U1:** operands, targets and the product's order are checked against the join order before evaluation (U1-a, b, e, f).
- **U2:** a relation-local guard, or a conjunction that splits per leaf, is conjoined into the leaf's own degree program (W2, W3). Each field is rewritten to the column its binding maps, so a field sharing a column with another reads it (W6), and identical rows that pass a guard each count (W7). These are refused by name before any program runs: cross-leaf guards, Kleene guards (EXO-495), plane guards, signed comparisons on the cube's u32 code columns (U2-e), and a guard on a side restricted on its free column.
- **U3:** the kept leaf bindings say whether the leaves' lanes are current. A logged edge refuses them with the frame unchanged (W4), a stale plan is refused after a rebase (U3-b), and a plan whose route moved is refused (U3-c). A kept count vector is reusable only together with the same method and the same view: one pair of bindings folds different methods and views to different counts.
- **Self-joins are refused by name** (P1 scope restriction).
- **Disable runs:** 17 of 17 went red as expected. One redundancy was found: in U3-a the plan-frame check was masked by the cube-frame check, which U3-b now isolates. With `check_bound` disabled, `LeafSpace` still refuses a drifted binding; only with both disabled does a stale binding fold.

## Open

- **Correction 2026-12-15 (#2332):** the historical item "The EXO-469 positional key: `CubeLanes` still matches predicates by string" is CLOSED. `LaneSource::lane_of` uses positional fields and `BasisDigest`, with source-basis refusal and semantic-invariance/no-string witnesses. A narrower construction boundary remains: `CubeLanes::new` accepts `basis` and `fields` separately, so a correct digest can be paired with swapped fields. Later `SourceBasis`, `LeafSpace` and `CoordSpace` checks do not turn that caller-supplied pair into one registered construction authority.
- Self-join occurrence identity.
- Three-valued guards (EXO-495).
- Guard combined with a free-column restriction.
- `LeafClass` is witnessed (U1-g: a leaf bound through a second class). `PlanDrift` and `Gate` are defensive checks with no witness, because a test cannot construct their inputs through the public API.
