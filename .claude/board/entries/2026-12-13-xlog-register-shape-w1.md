# XLOG register shape, W1: xlog-cube keeps no second population

**Status:** DONE (lance-graph#2355, xlog#19, this PR).

- `Cube::materialize_view` (lance-graph#2355): the egress of a scan or bind, read in place, repeats kept, decoded only at the edge.
- `xlog-cube` (xlog#19): `Store::rows`, the copy of every cube relation as a row set, is removed; single-relation bodies read the cube.
- Census at xlog `0e36e3d`: byte-identical to `b64dfb4` apart from the revision label (243 rules, 122 agree, 72 refused, 49 refused-on-data, 0 disagree).
- Tried and withdrawn: borrowed host intake (a lifetime on `CubeExecutor` and every caller for a copy that ends at cube build). Moves to W2 with a persistent resident cube.
- Open: `sag-ra-probe` does not compile (`ra_ap_hir_ty`, E0061; no lockfile), which blocks W3.

Plan: `.claude/plans/xlog-register-shape-v1.md`.
