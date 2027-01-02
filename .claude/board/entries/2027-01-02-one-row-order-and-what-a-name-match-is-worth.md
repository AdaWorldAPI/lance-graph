# One row order per store, one copy of each name, and what a name match is worth

**Status:** measured. GRAPHIFY-CONVERGENCE-03, first slice. Follows
`2027-01-02-graphify-store-and-the-row-walk.md`, whose "Open" item on the bind this answers.

## The row table

- **No owner keeps the order.** `Cube::nary_groups` makes the same counting pass per call and drops it.
  `PairPlane` is dense: at 77,862 positions about 760 MB per relation.
- **Forward needs no table.** All 13 stores checked (compiler, ruff and Graphify) group their rows
  by subject, so a symbol's rows are a span of the lanes. A store where two crates state something
  about one symbol does not, and gets a list.
- **So:** one order per state of the rows, a presence plane per predicate, and a relation set as a mask
  over them. Grades are folded through the grade lane with `mask_gather_u32_under`.

`lance-graph/crates` as a Graphify store, 373,920 rows, one AVX-512 container core, release:

| | before | now |
|---|---|---|
| shared order, once per state of the rows | none | 4,400 to 5,400 µs |
| admit a relation set | 4,400 to 5,600 µs | 44 to 60 µs |
| the same, one grade left out | the same | 500 to 590 µs |
| walk, depth 2: p50 / p95 / p99 / max | 8 to 13 / 13 to 19 / not taken / 27 to 32 µs | 7 to 9 / 10 to 15 / 17 to 51 / 27 to 63 µs |
| memory | 1,087 KiB per relation set | 4,259 KiB once (46 of them per predicate), 45 KiB per relation set |
| open | 238 to 337 ms | 192 to 254 ms |
| peak of the process | 101 MiB | 85 MiB, of which the text file is 62 |

The order is still milliseconds on this store. It is made on the first read, never per question.

## Names

`Symbols` held each text twice, as a list entry and as a hash map key. It now holds the bytes once.
**DT's `CodeTable` cannot take this over as it is:** it keeps two `BTreeMap`s with an owned `String`
key each, and an advance replaces a whole space. That is a question for its owner, not for this crate.

## What a name match is worth

Eight crates against Charon on the same files: 94 % of the judged name matches are right, and they cover
62 % of the compiler's calling pairs. Report: `.claude/probes/2027-01-02-name-matches-vs-compiler/`.

## Trees, hash maps and copied pairs on this path

- **Removed here:** both hash maps of the interner, the id-to-position map of a refresh.
- **Left in the runtime, `lance-graph-codegraph/src`:** `Codegraph::crates` and `revisions` (one entry per
  crate), predicate, grade and file labels while reading `.rows.bin`, the report and certificate
  modules. None is an adjacency or is read by a walk.
- **Copied pairs:** `edges_of` builds `Vec<(u32, u32)>` per relation for `Cube::new`, which copies them
  into its lanes. This is the remaining tuple population on the path; it goes when the cube takes
  lanes (EXO-496, EXO-678 step 3).
- **Tests:** `tests/commuting.rs` and `exo547_native_precursor.rs` use sets as independent oracles.
- **`deepnsm-v2`:** maps and sets throughout `reason`, `belief`, `shape`, `wire` and others. Not touched.

## Already solved elsewhere

Tesseract-rs `search.rs` stores a hash and postings, no text, and cuts snippets from the archived
document. Its `token` module states that it is a probe.

## Not done

Codebook ownership of names, Tantivy over Codegraph text, DeepNSM and Spider, ARM over these planes,
`PSCustomObject64` and XVERWEIS, the end-to-end witness, a Raspberry Pi 3. No hub with more than 341
callers occurs in the stores measured.
