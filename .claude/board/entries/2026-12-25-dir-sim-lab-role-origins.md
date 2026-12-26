# dir-sim: which group each LAB role holding depends on (2026-12-25)

**Status:** TEST-PINNED, offline (`crates/lance-graph-dir-sim/tests/lab_origins.rs`, 4 tests). D-ENTRA-SYNC-HARVEST-0 / EXO-623; applies D-CAUSE-0's origins fold (§2, §5) to the LAB's AGDLP nesting. G0–G8 stay NOT RUN.

**The fold.** For one holder and role, `every` is the set of groups on every path from the user to the role's Domain Local group, and `some` the groups on any path. One walk of the nesting per holder computes both; it equals an enumeration of the paths for all 462 holdings.

**Result.**
- **444 of 462 holdings hinge on exactly one group besides the DL, and it is always a Global group.** This is AGDLP as designed: removing that one membership removes the role.
- **The other 18 hinge on no single group.** All are leads who read a resource through both their department's `_Lead` and `_Member` groups.
- **What this means for a demotion.** Taking a lead out of the Member group does not remove their read access; the Lead group still grants it. Revoking it needs both groups stripped, as the leaver flow does.
- **Two paths are not two sources.** Both of a lead's groups are written by the same department assignment. D-CAUSE-0 §5 says a path count is not evidence, and here it would overstate independence.

**The prediction holds under intervention.** For every membership of every Empire person, removing it removes exactly the roles whose `every` contains that group, as predicted by the fold made before the removal.

**Falsifiers.** Three breaks of the fold, each red: `every` united instead of intersected, a direct membership ignored, `some` dropping the routes.

**Not shown.** Origins per source (AD vs cloud) and pairs of groups whose loss together removes a role. The nesting here is acyclic; a cycle panics rather than being folded.
