# E-DR-IDS-BY-ADDRESS: an id confirmed in its own tile map is placed in 5 ns, and nothing is stored a second time

**Date:** 2026-12-30 · **Status:** MEASURED, reproducible by `cargo run --release -p lance-graph-dt64 --example locate_cost` and `-p lance-graph-xlog --example place_cost`. Follows the addressing rule of EXO-665 and `zero-copy-lens-law.md`.

**Question.** `MapTable::locate` asks every listed tile for an id. How much time is saved when the id itself is the address?

**What was built.** `MapTable::listed(frame, tiles)` borrows the tiles' maps once and keeps the lowest and highest id of each. Where the ranges follow one another, `Listed::locate` computes the tile and the position from the id and reads that one cell of the tile's own `globals` to confirm it. A wrong guess costs a binary search. Cubes use it where they place a whole relation (`new_tiled`, `add_nary_relation`, `add_nary_relation_on`).

**Rejected first version.** `MapTable::places` turned the maps round into a table of their own: 1 KiB per 256 ids, and up to 4 MiB of directory for each column. Jan's objection: a premature materialization. It was one. The register contract did not ask for it, and the ids were already resident.

Rising: each tile holds the next 256 ids, as the intake and the code graph lay them down. Dealt: every tile holds ids from the whole range, so every tile has to be asked, because an id held twice is refused. Building a tiled cube, two ids per tuple:

| tiles | tuples | before | table (rejected) | rising | dealt |
|---|---|---|---|---|---|
| 16 | 16,384 | 15.5 ms | 0.20 ms | 0.17–0.33 ms | 6.5–7.0 ms |
| 64 | 65,536 | 324 ms | 0.70 ms | 0.73–1.37 ms | 118–126 ms |
| 256 | 262,144 | 6,747 ms | 3.57 ms | 3.3–3.7 ms | 2,183–2,207 ms |

The first two columns were measured with dealt ids; both cost the same per id in either order. One id by itself, tiles rising: 11,848 to 12,039 ns at 256 tiles before, 4.4 to 5.0 ns now at any number of tiles. With the ids of each tile in a scattered order: 17 to 30 ns. One core of a shared AVX-512 host. The two left columns give the slower of two runs, the two right ones the span of five, the single ids the span of two.

**Same answers.** Compared with `locate` for every id in and around the maps, over 120 drawn tables with ids held twice, gaps, rising and overlapping tiles, old frames and ids near `u64::MAX`. Five faults put into the code each fail the tests.

**Limits.** The dealt case is much slower than with the table. No source in this repository lays ids down that way; only tests and the example do.

**Open.** One edge added to or retired from a tiled cube still costs two `locate` calls. The same borrowed list, held for a batch of edges, would remove them.
