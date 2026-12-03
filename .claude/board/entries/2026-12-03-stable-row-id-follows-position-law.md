# On Lance 15, a stable row id follows the #2160 position law (2026-12-03)

**Status:** MEASURED, test only, debug build. Probe `crates/lance-graph-thought-git/tests/stable_row_id_law_probe.rs`.

A 64k W0 image written once, in position order, into a store created with stable row ids: every row's stable row id equals its position, so Lance's row id is the `contract::lane_law` identity over the position. Nothing maps one to the other. Disable `genesis_order` (W0 written in reverse) turns it red.

Scope: the fixture is one synthetic `row` (UInt64) column written by the probe itself. It does not run the thought-git W0 writer, so it shows Lance's numbering for a position-ordered write, not that the production writer writes in position order.

Rewrites stay where they already live: the position-addressed delta store (`PagedDeltas`), and stale positions are refused by the frame check (#2160 / #2178), not by an index.
