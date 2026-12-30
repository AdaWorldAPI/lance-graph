# 2026-12-30: the public interface that #2574 and #2577 changed is back

**Status:** implemented and tested. **Rule (Jan, 2026-12-30):** a consumer
compiles unchanged. How many consumers there are does not matter, and no caller
in this repository is not evidence that there is none outside it.

## What had changed

| Public item | Changed by | Now |
|---|---|---|
| `DetachedCycleBatch::image`, a field | #2577 | the field again, same type |
| `CubeRefusal`, an exhaustive enum | #2574 added `Stand` | the variants it had |
| `IntakeRefusal::Map` (codegraph) | #2574 replaced it by `Stand` | `Map` again |
| `TileMap::globals()` on `Codegraph::table()` | #2574 made it panic | returns the ids again |
| `WalSink::commit_cycle` | #2580 | restored by #2581 |
| `BatchWriter::resolve_owner` | #2579 | still removed: approved by Jan on EXO-678 |

What those PRs added stays, among it the methods `image()` and `image_of()`.

## What it costs

- `freeze` copies every payload into `image` again. That undoes the saving of
  #2577. Saving that copy and keeping the field do not go together.
- A standing table's refusal is told in the variants `CubeRefusal` had: too many
  rows is `Domain(TooMany)`, a stop that shrinks is `Renumbered`, a tile outside
  the reservation or a table that is not standing is `Map(NoSuchTile)`.
- `globals()` on a law tile writes its 256 ids out on the first ask, once per
  tile for the process. Placing and naming still follow the law.

## How it was checked

`cargo-semver-checks` 0.52.0 against the commit before #2574, on dt64, xlog,
codegraph, planner and supervisor: `resolve_owner` is the one finding left. On
`main` it reported `image`, `Stand` twice and the missing `Map` as well.

Two limits of that tool. It skips a crate marked `publish = false` without a
word unless the crate is named with `-p`. And it reads names and signatures, so
the panic in `globals()` was found by reading the code.

An outside consumer's test that read the `image` field failed to compile on
`main` and compiles unchanged here.

The test sink of `persist_sink` kept a copy of the batch field by field. It now
keeps the batch, so `map_retirement.py` counts one use less than before, with
the public field included.
