# KAF-1 diff equivalence from compiler facts: preregistration

Written and committed before any extraction or run. Results go to `REPORT.md`; this file is not
edited after the first run.

## Question

Can compiler-derived facts alone (Charon LLBC, no specification, no ghost code) establish that
`ThoughtTables::diff`, which compares stored deltas (`after`, on `main`), answers the same as the
row comparison it replaced (`before`, `a78c392fa`)? The two agree exactly when every delta stored in
a table is canonical: no all-zero slot word (KAF-1 fixture README, condition 1).

## The claim checked from code: the writer census

Stored deltas are canonical if both hold:

1. **Closed world.** `Table.deltas` is private (`src/spaces.rs:264`), so only code in the `spaces`
   module tree can write it. Every write in the library target is one of: `insert` of a value
   derived only from `RowDelta::between` or `RowDelta::restrict` results (through moves, copies,
   `Option` construction and projection), `remove`, or `retain` whose closure overwrites the value
   with a `restrict` result. Any other writer, or a stored value derived from anything else (a
   parameter, another call), breaks the closed world.
2. **Local producers.** `between` pushes a word only under a branch where the OR of its bytes is
   nonzero; `restrict` only copies words already stored. This is checked as a pattern over LLBC,
   not proved; the report labels it so.

Test-only writers (`cfg(test)`, e.g. `reads.rs:540`) are not in the library LLBC. They are a
declared gap, never counted as a writer.

## Arms and expected verdicts

| arm | change (scratch copy of the crate) | census verdict expected | execution oracle expected |
|---|---|---|---|
| A0 | none (`main`) | PROVED, with the test-only writers as a declared gap | no divergence |
| M1 | `between` also keeps slot 5 when its word is zero (`any != 0 \|\| s == 5`) | UNKNOWN: the producer pattern fails at `between` | divergence: a thought writing the base row back reads like main, `diff` reports it |
| M2 | a new `pub fn` stores a caller-supplied `RowDelta` into a table | UNKNOWN: a stored value comes from a parameter | divergence: inject a delta with an all-zero word |
| M3 | a new `pub fn` replaces a stored delta by its `restrict` to a mask | PROVED (the new writer preserves the invariant) | no divergence |

The census never reports DISPROVED: it cannot construct a counterexample. DISPROVED is reached only
by the execution oracle.

## Execution oracle

A property test using only the public API: random sequences of whole-table writes (including writing
a row equal to the base, and writing back), compared row by row: `tt.diff(a, b)` against the mask
of addresses where `tt.checkout(a).read(addr) != tt.checkout(b).read(addr)`. M2's test also uses its
new function. Fixed seed, fixed iteration count, recorded in the report.

## Falsifiers

- **F1:** A0 reports UNKNOWN. Then the closed world could not be established from code, and the
  equivalence needs supplied intent.
- **F2:** M1 or M2 reports PROVED. Then the census is unsound: it misses a writer or a provenance.
- **F3:** M3 reports UNKNOWN. Then the census rejects a writer that preserves the invariant: it is
  too coarse to be useful.
- **F4:** Any census verdict contradicted by the execution oracle on the same arm.
- **F5:** The oracle finds no divergence on M1 or M2. Then the oracle is too weak to judge the census.

## Disable runs (after the main run)

- Census ignores `retain` closures → A0 must turn UNKNOWN or M3 must still pass (decided by reading
  the result; both are reported).
- Census accepts any `insert` value → M2 must turn PROVED (shows the provenance check is
  load-bearing).

## Costs measured, reported, not gates

Per arm: Charon extraction time (lib target, release Charon `c69e231`), census time, `cargo test`
time for the oracle.

## Already measured elsewhere, not re-run here

The base-cancellation law and the mutant with two different addresses (`mutant_differs_at`): KAF-1
F5, F6, F9 (`.claude/probes/2026-11-29-kaf1-discovery/REPORT.md`).

## Addendum 2026-12-03: `main` after #2268 (paged deltas)

Written before the census was run on any `main` LLBC.

**What changed.** #2268 replaced the `HashMap` in `Table.deltas` with `spaces::paged::PagedDeltas`:
a two-level, rank-packed tree built on a generic `Level<T>`. The A0–M4 results hold for
`18cdd8c70` only. On `main` the first census would read every writer as an unanalysed call into
`PagedDeltas`.

**Census extension.**

- Outer layer: `PagedDeltas::{insert, remove, retain}` are classified as the map's
  `insert`/`remove`/`retain` were. `PagedDeltas::get` on a shared borrow of `deltas` counts as a
  stored read.
- Inner layer: a container summary over `spaces::paged`, PATTERN-CHECKED and not proved. It holds
  if all three of these hold:
  - **K1:** `Level<T>`'s methods never name `RowDelta`. Being generic over an unbounded `T`, they
    can only move values they were given.
  - **K2:** the only write of a whole `RowDelta` in the non-generic paged code is `insert` storing
    its own value parameter, with no write to a `RowDelta` field and no mutable borrow of `kids`
    outside `Level`.
  - **K3:** every `RowDelta` the paged code constructs has no words (`words` from `Vec::new`).
    `same_delta` treats an empty delta as absent, so such a placeholder cannot break `diff`.
- New disable: `container-summary` (skip K1–K3).

**Arms on `main` and expected verdicts.**

| arm | change | census | oracle |
|---|---|---|---|
| B0 | none | PROVED | no divergence |
| B2 | M2's `set_delta_for_probe` | UNKNOWN (outer: parameter) | divergence (injected zero word) |
| B4 | M4's `set_restricted_for_probe` | UNKNOWN (outer: `restrict` receiver) | divergence |
| B5 | `PagedDeltas::remove` leaves a tombstone `RowDelta { slots: 1 << 5, words: vec![[0; 16]] }` instead of releasing | UNKNOWN (inner: K2 write in `remove`, K3 word) | divergence in the random-writes test |

**Disable.** `container-summary` on B5 → PROVED.

**Falsifiers.**

- **F6:** B0 not PROVED. The extension is too weak, and the reasons are reported as found.
- **F7:** B5 PROVED, or B5 shows no divergence.
- **F8:** any census verdict contradicted by the oracle.
