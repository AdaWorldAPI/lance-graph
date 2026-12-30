# E-ONE-PAYLOAD-PER-SEAL: a frozen cycle owns every payload once, and freezing 64K rows takes 50 to 55 ms instead of 69 to 86 ms

**Date:** 2026-12-30 · **Status:** MEASURED + TEST-PINNED, reproducible by `cargo run --release -p lance-graph-planner --example freeze_cost`. Approved by Jan on EXO-678; tracked on EXO-679. Closes the last open point of `2026-09-24-background-cycle-writer-takes-the-seal-off-the-loop.md`.

**Question.** `DetachedCycleBatch` held every payload twice: in `landings`, and cloned into a tree from row to last payload. Can the second store go without losing anything a sink needs?

**What was built.** The field is gone. `DetachedCycleBatch::image()` reads the final image out of the landings: rows ascending, the last landing in stream order wins. It orders one reference per landing when asked and keeps nothing. `image_of(row)` answers for a single row. The September note expected the Lance writer's check of the payload length to have to move; it does not, because the landings keep their payloads.

| rows arrive | casts | rows | freeze, before | freeze, now | reading the image, before | reading the image, now |
|---|---|---|---|---|---|---|
| ascending | 65,536 | 65,536 | 69–81 ms | 53–55 ms | 11–15 ms | 13–15 ms |
| scattered | 65,536 | 65,536 | 70–86 ms | 50–51 ms | 15–19 ms | 16–17 ms |
| scattered | 65,536 | 4,096 | 65–67 ms | 50 ms | 0.6 ms | 3.7–3.8 ms |
| ascending | 4,096 | 4,096 | 3.6 ms | 3.4–3.5 ms | 0.2 ms | 0.3 ms |

| 65,536 casts on 65,536 rows | before | now |
|---|---|---|
| heap calls for freeze and read | 74,734–76,459 | 3 |
| extra memory at the peak | 35–36 MiB | 4 MiB |

Payloads of 512 bytes, median of 11 rounds, span of two runs, two cores of a shared 2.1 GHz Xeon, main at `9a6dbd3`. The store is not called; reading means copying the image into one flat column, as the Lance writer does. Both versions produced the same column (compared by checksum in every row of the table).

**What is left in freeze** is the content hash over all payloads. It is the batch identity that fencing and retries rest on, and it is unchanged.

**Cost of the change.** When many casts hit few rows, reading the image got slower, by 3 ms for 65,536 casts on 4,096 rows, because the reading now does the folding. Freeze and read together are faster at 65,536 casts and equal within the spread at 4,096.

**Same answers.** Compared with a map filled landing by landing, over 200 drawn cycles with rows written once, often, next to each other and far apart, and with stream positions that repeat. The batch hash is computed from the landings and did not change. The image stays a projection: how often and in which order a row was written is only in the landings.

**API.** `DetachedCycleBatch::image` was a public field and is now a method. Outside this repository one probe reads it: `probes/d2r-restart/tests/transport_ledger.rs` in durable-rs.
