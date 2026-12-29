# E-DR-IDS-BY-ADDRESS: an id laid out as the cell `(x, y)` is placed in 3 ns, whatever the number of tiles

**Date:** 2026-12-30 · **Status:** MEASURED, reproducible by `cargo run --release -p lance-graph-dt64 --example locate_cost` and `-p lance-graph-xlog --example place_cost`. Follows the addressing rule of EXO-665.

**Question.** `MapTable::locate` asks every listed tile for an id. How much time is saved when the id itself is the address?

**What was built.** `MapTable::places(frame, tiles)` lays the ids of the listed tiles out once: `y` is the id's lowest byte, `x` the bytes above. `Places::locate` reads two arrays and compares no key. Cubes use it where they place a whole relation (`new_tiled`, `add_nary_relation`, `add_nary_relation_on`).

| tiles | ids | `locate`, ns per id | `places`, ns per id | building it, ns per id |
|---|---|---|---|---|
| 1 | 256 | 27 | 2.5 | 3.9 |
| 16 | 4,096 | 464 | 2.4 | 3.4 |
| 256 | 65,536 | 12,519 | 2.8 | 3.5 |

Building a tiled cube, two ids per tuple, the plane included:

| tiles | tuples | before | after |
|---|---|---|---|
| 16 | 16,384 | 15.5 ms | 0.20 ms |
| 64 | 65,536 | 324 ms | 0.70 ms |
| 256 | 262,144 | 6,747 ms | 3.57 ms |

One core, AVX-512 host, the slower of two runs.

**Same answers.** Compared with `locate` for every id in and around the maps, over 60 drawn tables with ids held twice, gaps, old frames and ids near `u64::MAX`.

**Limits.** The ids must lie close together: at most 2^20 rows of 256 from the lowest to the highest, and at most 16 stored rows per tile. Wider ids are refused as `Sparse`, and a cube then places them tile by tile as before. A class id in the upper bits of a `u64` is such a case.

**Open.** One edge added to or retired from a tiled cube still costs two `locate` calls. A plane kept with the cube's frame would remove them.
