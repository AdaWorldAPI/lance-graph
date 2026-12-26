# 2026-12-26 — D-W0-RESIDENT-0: W0 stays in memory between replays; Lance is read only for what the board did not publish

**Status:** TEST-PINNED (`lance-graph-flow/tests/{resident,cycle}.rs`, `cycle_sink.rs`, `alpha.rs`), MEASURED. Claimed on EXO-489; closes the first two OPEN points of D-AUTO-REPLAY-0.

`ResidentW0` is a `W0Source` that holds one W0 and moves it forward in place:

| what moved W0 | where the rows come from |
|---|---|
| the board's own landing | memory: `Board` hands over what it published (`Landing`) |
| the start of a process, somebody else's landing, a landing whose acknowledgement was lost | the store, read by `LandedImages` |

`LandedImages` reads only the fragments that were added since the version it has seen. After a compaction it reads all images, because a merged fragment can hold an older image of a row than a fragment that stayed. The place in the store then says nothing about age (Lance puts the result of merging fragments that are not neighbours last), so the version an image was landed over decides which one is the newest. It is a second reader, never a second writer. The store holds landings only, so the W0 that nothing has landed on comes from the caller.

An image that names another key, a missing row or a wrong length is refused. A read that breaks off is repeated, and rows that are half moved are not given out.

## MEASURED

`cargo run --release --features cycle --example replay_cost`, one core of a 2.1 GHz Xeon, 200 replays per line, answers checked every round. µs, middle value:

| rows of W0 | landed rows | live thoughts | write the rows | think again | whole replay |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 1 | 4 | 0.27 | 4.2 | 4.5 |
| 1,024 | 16 | 32 | 0.71 | 37.2 | 38.0 |
| 65,536 | 1 | 4 | 0.27 | 5.2 | 5.5 |
| 65,536 | 1 | 32 | 0.30 | 46.8 | 47.2 |
| 65,536 | 1,024 | 32 | 72 | 49 | 122 |

The cost follows the live thoughts (about 1.4 µs each) and the landed rows (about 0.07 µs each), not the size of W0.

The first measurement was about 22,000 µs at 65,536 rows. Nearly all of it was `AlphaAllocation::over`, which sorted the addresses again for every replay although a landing never changes one. The index is now kept (`AlphaIndex`, `W0Source::KEEPS_KEYS`); taking it over costs 0.03 µs. A source that does not promise its keys gets a new index every time, as before.

Reported, not gates: building the index once at the start costs about 20,000 µs at 65,536 rows.

Reported, not gates: the Lance read, on a CI runner (local disk, middle of 9 reads, commit `80994e4a7`; the ordering after a compaction came later and is not in these numbers). The workflow `lance-graph-flow` repeats it when started by hand.

| what is read | rows of W0 | versions, landed rows each | µs |
|---|---:|---:|---:|
| everything, at the start | 1,024 | 10 × 16 | 3,600 |
| everything, at the start | 65,536 | 10 × 1,024 | 8,400 |
| everything, at the start | 65,536 | 200 × 16 | 41,600 |
| one landing of somebody else | 65,536 | 1 × 16 | 1,800 |
| one landing of somebody else | 65,536 | 1 × 1,024 | 2,000 |

## OPEN

- A landing of somebody else costs about 1,600 to 2,000 µs while the board runs. That is outside the fold and does not happen when the board is the only writer, but the scoped exception for cold costs does not name it. Owner's call.
- The read at the start grows with the number of versions, because every landing is a fragment of its own.
- The index build at the start is a sort through 512-byte rows. It runs once per process and was not made faster.
- A replay thinks every live thought again, also those that read nothing that changed.
- 31 deliberate breaks each turned a test red: 21 of the source, the board and the index, 10 of the Lance reader.
