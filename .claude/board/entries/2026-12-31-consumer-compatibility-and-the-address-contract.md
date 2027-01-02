# 2026-12-31: a consumer of 08b8fe1 is served again; owner and row are two addresses

**Status:** implemented and tested, except where it says OPEN. Follows
`2026-12-30-public-api-of-2574-2577-restored.md`, which was not complete.
**Order:** Jan, HELIX-WRITER-REPAIR-02 (EXO-678 / EXO-679). It withdraws the
approval to remove `resolve_owner`.

## Repaired

| What a consumer met | Since | Now |
|---|---|---|
| no `BatchWriter::resolve_owner` | #2579 | back: asks once, keeps the first answer, `(owner, was_cache_hit)` |
| `Codegraph::table()`: a graph of up to 64 symbols has 256-wide tiles | #2574 | 64 wide |
| the same: a tile that is not there reads as empty, and `locate` answers `Unmapped` | #2574 | `NoSuchTile` |
| the same: `generation_count` and `event_count` are 0 | #2574 | the counts of the stored maps |
| the same: `revisions().coordinates` differs from a stored table of the same ids | #2574 | equal |

The last four are not visible in a signature, so `cargo-semver-checks` passed
them and #2583 missed them. `MapTable::standing_for` is new: a table that stands
by law on the axis of its ids and reads as a stored one. `MapTable::standing`
is as it was.

Its price is the old coordinates revision, one FNV pass over the ids. Median of
9: 65,536 ids 0.74 ms (stored maps 0.99 ms, the law without it under 1 µs),
1,000,000 ids 11 ms (21 ms). A refresh hashes the changed tiles only.

## The check

`.claude/tools/consumer_compat.sh`, in CI as `consumer-compat.yml`:

- `fixtures`: `tests/consumer_compat.rs` in planner, codegraph and xlog, the same
  bytes compiled and run in the old tree and in this one. Each break since #2574
  turns one red: `image`, `Stand`, `Map`, `resolve_owner`, the four table answers.
- `old-tests`: the tests these crates had at 08b8fe1, unchanged, on this code.
- `api`: `cargo-semver-checks` over eight crates, each named, unpublished ones
  included. A crate that was not checked is an error.

The baseline moves when Jan says so, not when the check is in the way.

## Owner, row, address

Traced: `MailboxId` -> `cast(on_behalf)` -> `CastId` (its position on the board)
-> `collect_casts` -> `SweepSlot { owner, row }` -> Lance columns `owner`, `row`.

- **`owner(i) = i` holds where it applies.** The mailbox id names the
  participant. Nothing on the write path looks an owner up or stores a second
  one. `resolve_owner` is a memo of a caller's own answer that no cast reads. Its
  plan (D-V3-W1c) meant a check at cast time, "cast id vs envelope stamp"; no
  code ever did that. With an identity resolver it repeats the address.
- **`row` is another address**, not a coordinate under the owner. A Flow mailbox
  concludes about W0 rows: mailbox 7 lands rows 2 and 5, and mailboxes 7 and 8
  both land row 2. Neither follows from the other. So `SweepSlot.owner` names who
  thought, not who owns the row; the row's own key (its first 16 bytes) names
  that. Hence `next_row`, one row per cast, beside `row_of(owner)`, which fits a
  fleet with one row per mailbox.
- **DR is not on this path.** Planner, supervisor, Flow and the Lance sink use no
  `MapTable`. DR translates global id <-> (tile, local) under a version; W0 has its
  own key -> ordinal index. No second table was added.
- **One lookup was redundant:** `ThoughtTables::land` took the ordinal, read its
  key and searched for the ordinal again. It now stays on the ordinal: 65,536
  rows took 22 to 30 ms and take 13 to 19 ms; with keys out of order 48 to 58 ms,
  now 13 to 19 ms (medians of 3 to 5 runs, shared machine).

## Row 0

`next_row` answers 0 when it has no row left. For a cast without payload that is
harmless: the missing payload says there is no row, and such a cast is not
stored. With payload it is a wrong address, and it can be reached: a driver of
its own that calls `restage_held` between two casts of a `ThoughtCycle` shifts
the rows, and a landing for row 2 is published under row 0. The resident W0
refuses it on reading, because the image carries the key of row 2; by then it is
durable and that W0 cannot move on. `Board` cannot get there, since only its own
cycles cast into its writer.

Pinned as `open_gap_a_foreign_cast_sends_a_landing_to_row_zero`. **OPEN:** `u64`
has no room for "none" and a panic would break a call that is valid today. A
refusal needs a new entry point, or `seal` comparing the image's key with its row.

⊘ CLOSED 2027-01-02: `2027-01-02-a-landing-names-its-own-row.md`.

## Copies of a payload

| Copy | Why it is there |
|---|---|
| `landings[i].payload` | the cast itself, moved, not copied |
| `image[row]` | required: a public field a sink may move out, beside `landings` |
| `SealFailure::casts` | required on failure only; made before every seal, because `commit_cycle` takes the batch by value |
| `Landing::rows` in Flow | internal: cloned before the seal |
| the Arrow image column | required by Lance's append |

`freeze` clones every landing into `image`, also those a later one replaces: 64
landings on one row are 64 clones for one entry. That is internal and Kimi's to
change (#2582).

## `globals()` on a law tile

Inside DR nothing calls it: a unit test places, names, extends, digests and
seals over all 256 pages and finds no tile written out. A consumer's call writes
that tile once per process, 2 KiB, 128 MiB if every tile of 256 pages is asked
for, and never frees it, since a `TileMap` of a law is free to outlive its table.
No existing store holds these ids as `u64`.

## What does not come back

- `TileMap::lookups()` on `Codegraph::table()` stays 0: a law looks nothing up.
- A graph of more than 16,777,216 symbols is refused (`Map(TooMany)`); stored
  maps had no such limit.
- `freeze` holds the final payloads twice, as before #2577.
- `relational_landing` of durable-rs does not compile, because of
  `CubeLanes::new` (EXO-469, 8 December), before this baseline.
- medcare-rs and ada-rs were not compiled against this.
