# A view bound between `stage` and `commit` answered empty after the map grew

**Date:** 2026-12-26 · **Status:** TEST-PINNED, fixed. `Cube::commit` in `lance-graph-xlog`.

`Cube::stage` collected the binds that the grown map would place, and `Cube::commit`
applied that list. A view bound to a new id after staging was not on it, so it
stayed unmapped and answered no rows, without an error. A view bound before
staging, or after the commit, answered correctly. `commit` now looks the binds
up itself, before it changes anything.

Found by a 5+3 council over #2496 to #2510 (two of five readers, independently);
`stage` is older than those PRs. The council, reading only, found no new wrong
answer in the body planner, the count planes, edge changes in place or Cypher
step 2. Two known Cypher gaps stay: two-hop counts are walks, so one
relationship can serve both hops, and DataFusion reads an undirected hop in one
direction.

It also closed these, each with a test that was red with the guard removed:

- a refused count over a tiled cube had already zeroed the caller's buffer;
- `CartesianLaw::address` panicked on a short row and gave a wrong address for a
  digit past its radix (another row's cell, or none); it now returns `None`;
- nothing tested that counts are dropped when the map grows, that an unmapped
  bind reaches nothing on a changed relation, or pair counts that need more than
  three bit planes;
- "a batch of retires is not a scan per retire" was claimed but not measured;
  `CubeStats::pair_scans` now counts them, once per batch on a tiled cube. One
  tile reads its count planes instead, which the counter does not see.

**Open:** on a tiled cube neither `rebase` nor `stage` refuses a map whose new id
another tile already holds, while building a cube whose rows name that id does. Read in the code,
not reproduced.
