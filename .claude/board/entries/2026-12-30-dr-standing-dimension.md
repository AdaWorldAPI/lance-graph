# E-DR-STANDING-DIMENSION: with the position given by the id, a dimension of 65,436 ids holds 144 bytes instead of 1.26 MB, and the code graph opens in 77 ms instead of 1,610 ms

**Date:** 2026-12-30 · **Status:** MEASURED, reproducible by `cargo run --release -p lance-graph-dt64 --example standing_cost` and `-p lance-graph-xlog --example place_cost`. Plan: EXO-678. Follows EXO-665, EXO-376 (paging) and EXO-329 (DR owns the law).

**Rule (Jan).** The register contract is a law over 0..64K. The space is reserved once and is there for everyone; an id is a cell; no table is built on demand; more than 64K is paged. DR is a dimension table as in DuckDB: versioned, and immutable because the address law can be replayed.

**What was built.** `MapTable::standing(source, relation_map, pages)`. `id = page · 65,536 + row`, `tile = id >> 8`, `local = id & 255`. Kept are the number of pages and one `(version, stop)` per extension. A frame reads the stop of its own version, so an old frame gives the old dimension back without a stored map. `extend_to` moves the stop and refuses to shrink or to pass the reservation. `Cube::stage_to` places a batch against a stop to come. The code graph is the first user: it stores no map any more, and a refresh moves the stop.

| ids | | heap held | heap calls | time to make | one lookup | 100 ids more |
|---|---|---|---|---|---|---|
| 65,436 | stored maps | 1,260,476 B | 1,583 | 1,192 µs | 12,227–12,239 ns | 13.6–14.5 µs |
| 65,436 | law | 144 B | 6 | 0.9–1.0 µs | 146–147 ns | 0.31 µs |
| 130,972 | stored maps | 2,522,476 B | 3,161 | 2,374–2,544 µs | 25,636–25,802 ns | 14.3–14.5 µs |
| 130,972 | law | 144 B | 6 | 1.2–1.4 µs | 264–265 ns | 0.62–0.79 µs |

| code graph, symbols | open, main | open, law | refresh, main | refresh, law |
|---|---|---|---|---|
| 1,000 | 1.1–1.3 ms | 0.9 ms | 0.7 ms | 0.7 ms |
| 16,001 | 93–94 ms | 14–15 ms | 13.8 ms | 11.4–11.9 ms |
| 64,999 | 1,610–1,621 ms | 74–77 ms | 67–68 ms | 66 ms |

Tiled cube from 262,144 tuples over 256 tiles: 6,410 ms with stored maps, 3.5 ms by law (one run); over 512 tiles, two pages: 26,988 ms and 8.4 ms. A lookup through `MapTable::locate` reads the whole tile list, to refuse a tile that is listed twice or not reserved; a cube checks its list once and then only computes (`law_place`). Ranges are two runs on one core of a shared AVX-512 host. The code graph was measured on made-up rows, one definition and one call per symbol, against main at `08b8fe1`, on commit `dba097c`; it was not repeated after the cube's list check moved to the front.

**Same answers.** `tests/standing.rs` compares law and stored maps for every id at seven versions, read after all of them were made, refusals included. `tests/standing_cube.rs` does it for a cube through building, staging, committing and rebasing. Eight faults put into the code each fail the tests.

**Rejected on the way.** A turned-round copy of the maps (`places`: a second table, a premature materialization), then a borrowed index over the stored maps (`listed`: still a table to look things up in).

**Not done yet.** Stored maps still exist for sources whose ids are arbitrary keys (intake) and for restore. The cube still keeps its own relation lanes and sizes its rows at opening, so the code graph still asks to be reopened when it outgrows them; that is step 3 of EXO-678. Staging one edge still visits every tile of the cube: 12 µs at 256 tiles, 21 µs before.
