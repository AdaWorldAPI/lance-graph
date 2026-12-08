# 2026-12-08 — D-COGFLOW-0 P1: ClassMethod realization over a virtual Cube bag is a leaf-wise composition (hypothesis)

**Status:** HYPOTHESIS (research only, no code). **Crates read:** `lance-graph-dt64`, `lance-graph-xlog`, `lance-graph-quack`, `lance-graph-r2il`, `lance-graph-mailbox-lanes` (precedent only, retired by EXO-469). **Pin:** `main @ b5cf25d`. **Doc:** `docs/research/d-cogflow0-p1-leafwise-composition-v1.md`. **Coordination:** Linear EXO-547 / EXO-555.

## Finding

- **The audit's "U1/U2 UNBOUND" is about one path, not the architecture.** It holds for `bag_count_view_admitted`. A single-source realization of ON×WHEN×DO exists in retired `mailbox-lanes` (`act_in` / `when`). A called method over a cube relation's lent lanes exists in `xlog/tests/support/method.rs` (EXO-496).
- **Leaf-wise composition (PROPOSED).** One DT64 binding per leaf, through `CubeLanes`. Guards and folds run in each leaf's own register, and the cube's degree product is the join, taken last (EXO-332).
- **The ordinal register does not cross relations,** and is not meant to: `LaneRefusal::CoordinateSpace` enforces that by law.
- **U1 is anchored on order, not on space.** A self-join gives both leaves the same `rel_space`, so space plus column is not an identity. This break was found independently by two sessions.
- **U2: guards are handled by class.** A relation-local guard, or a conjunction that splits per leaf, is conjoined into the leaf's degree program with `Filter::and`. These are refused by name: cross-relation predicates, disjunctions across leaves, three-valued guards, and a guard combined with a free-column `restrict`.
- **U3: `FrameRevisions` is not `CoordSpace`,** because relation drift does not advance the frame (`held_spaces`, #2327). There are four concerns:
  - resident currency (N);
  - derived-result reuse (NC, P1);
  - historical replay (decision needed);
  - restart durability (EXO-552 only).

## Open

- No identity ties a View leaf node to class field roles. Today the caller owns that assignment.
- A class basis spanning two leaves is not pinned by any test (D3).
- MISSING-1: the word reading.
- EXO-469: the positional key is decided but not yet executed.
- K2: a crate API for the prepared method.
- Decisions needed from Jan: the scope of a reuse store, and the scope of historical replay.
- EXO-495: three-valued WHEN.
- The negative controls U1-a…U3-b are designed but have not been run.
