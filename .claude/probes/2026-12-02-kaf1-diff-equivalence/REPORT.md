# KAF-1 diff equivalence from compiler facts: results

**Status:** MEASURED, lab only. Preregistered in `PREREGISTRATION.md` (committed before any run).
No crate source changed; arms were applied to a scratch worktree by `arms.py`.

## Answer

From Charon LLBC alone, with no specification and no ghost code, the census establishes that every
delta stored in `Table.deltas` is canonical, so `ThoughtTables::diff` (compare deltas) answers the
same as the row comparison it replaced. The closed world comes from privacy: `deltas` is private to
the `spaces` module, so the library's writers are all the writers. Every census verdict matched the
execution oracle and the preregistered expectation.

The producers `RowDelta::between` and `restrict` are **PATTERN-CHECKED, not proved**: the census
checks that `between` pushes a word only under a single-definition `x != 0` guard, not that `x` is the
OR of the pushed word's bytes. `restrict` only keeps a canonical delta canonical (it copies words and
never drops a zero word), so the census also traces its receiver: to a `between`/`restrict` result,
or to a delta read from the stored map, which is canonical by induction over the checked writers.

## Results

| arm | change | census | oracle (`kaf1_equiv.rs`) | preregistered | match |
|---|---|---|---|---|---|
| A0 | none (`main` `18cdd8c70`) | PROVED; 6 writers SAFE, both producers PASS | no divergence (2000 random writes) | PROVED / none | yes |
| M1 | `between` keeps slot 5 when its word is zero | UNKNOWN: `between` push at `spaces.rs:135` not under the guard | divergence at iteration 0: rows equal, `diff` reports row 6 | UNKNOWN / divergence | yes |
| M2 | new `pub fn` stores a caller's `RowDelta` | UNKNOWN: insert at `spaces.rs:828` derives from parameter `_4` | random test passes; injected zero word: rows equal, `diff` reports row 2 | UNKNOWN / divergence | yes |
| M3 | new `pub fn` replaces a delta by its `restrict` | PROVED; the new insert and remove found and SAFE (8 writers) | no divergence (2000 steps, >400 restrictions) | PROVED / none | yes |
| M4 † | new `pub fn` stores `restrict(u32::MAX)` of a caller's `RowDelta` | UNKNOWN: `restrict` receiver at `spaces.rs:829` derives from parameter `_4` | random test passes; injected zero word survives `restrict`: rows equal, `diff` reports row 2 | UNKNOWN / divergence | yes |

Falsifiers F1–F5: none fired.

† **Not preregistered.** M4 was added after the Codex review of #2266, which found that the first
census accepted every `restrict` result without looking at its receiver. On M4 that census read
PROVED while execution diverged, so the first A0–M3 results above stood on a rule that could not
fire on this case. The census now traces the receiver; A0–M3 verdicts are unchanged under it.

## Disable runs

| disable | arm | before | after |
|---|---|---|---|
| `insert-provenance` | M2 | UNKNOWN | PROVED (the provenance check is load-bearing) |
| `producer-guard` | M1 | UNKNOWN | PROVED (the guard pattern is load-bearing) |
| `retain-closures` | A0 | PROVED | PROVED: inert here, because no arm changes the `retain` closure |
| `restrict-receiver` † | M4 | UNKNOWN | PROVED (the receiver trace is load-bearing; this is the first census's behaviour) |

The receiver trace accepts three sources on A0, and each is needed there: with the stored-map `get`
rule, the `retain` closure's stored argument, or the `and_then` closure binding removed (in memory),
A0 goes UNKNOWN at `write` (`spaces.rs:494`) or `discard` (`spaces.rs:676`).

The census author also mutated the A0 LLBC in memory (retargeted `between`/`restrict` calls,
`*d = *d` in the retain closure, `Ne`→`Eq`, guard constant 0→5, a second guard definition,
`get_mut` instead of `remove`); each went UNKNOWN or FAIL with the expected reason, and each disable
turned its mutation back to PROVED. Those in-memory mutations are evidence that the rules can fire,
not arms of this experiment.

## Costs (reported, not gates)

| step | cost |
|---|---|
| Charon extraction, lib target, cold (deps included) | 43,107,000 µs |
| Charon extraction per arm, warm | 11,066,000 – 12,304,000 µs |
| LLBC size | 212 MB per arm |
| census analysis, excluding JSON load | 39,000 – 57,000 µs |
| census JSON load | ≈ 7,000,000 µs |
| oracle test run per arm, after build | 80,000 – 130,000 µs |
| oracle build, cold (dev-dependencies incl. lance) | 278,000,000 µs |

Extraction dominates. Re-checking one edit costs a warm Charon run plus the JSON load, about 18 s;
the analysis itself is under 0.06 s.

## Findings

- **Intent was not needed for this invariant.** The preregistration's earlier guess (UNKNOWN from
  code alone) was wrong for this function: module privacy closes the writer set, so the invariant is
  a fact about the code, not a supplied contract. It would not hold if `deltas` or a writer were
  public (M2 shows the census then says UNKNOWN, and execution finds the defect).
- **Charon copies a `match` tail into every arm.** `write`'s insert and remove appear 64 times each
  in the LLBC; the census analyses every copy.
- **`self.words[k]` is a call, not a projection** in this LLBC (`Index::index` then a copy); the
  `restrict` pattern accepts both.

## Main after #2268: paged deltas

Preregistered in the addendum to `PREREGISTRATION.md` (committed before these runs). #2268 replaced
the `HashMap` behind `Table.deltas` with `PagedDeltas`, a two-level rank-packed tree over a generic
`Level<T>`, and added a writer (`write_parallel`). The census now follows writes into the container
and checks its code as a summary (K1–K3 in `census.py`'s docstring; PATTERN-CHECKED, not proved).

| arm | change (base `0126938d3`) | census | oracle (`kaf1_equiv.rs`) | preregistered | match |
|---|---|---|---|---|---|
| B0 | none | PROVED; 6 writers SAFE (incl. `write_parallel`'s insert and remove), both producers PASS, container PASS | no divergence | PROVED / none | yes |
| B2 | M2 on paged deltas | UNKNOWN: insert at `spaces.rs:836` derives from parameter `_4` | injected zero word: rows equal, `diff` reports row 2 | UNKNOWN / divergence | yes |
| B4 | M4 on paged deltas | UNKNOWN: `restrict` receiver at `spaces.rs:837` derives from parameter `_4` | injected zero word survives `restrict`: rows equal, `diff` reports row 2 | UNKNOWN / divergence | yes |
| B5 | `PagedDeltas::remove` leaves a tombstone with an all-zero word | UNKNOWN: container K2 and K3 at `paged.rs:166` | divergence at iteration 6: rows equal, `diff` reports row 2 | UNKNOWN / divergence | yes |
| B6 † | `remove` releases, then re-claims the row with a placeholder whose `Vec::new` words get a zero word pushed | UNKNOWN: container K3 at `paged.rs:169` | divergence at iteration 3: `diff` reports row 6 beyond the row comparison | — | — |

† **Not preregistered.** B6 follows the Codex review of #2272: K3 accepted a placeholder's `words`
when its only definition was `Vec::new`, but a `push` through a borrow mutates it without a new
definition. On B6 as written Charon moves the vector into a temporary before building the
`RowDelta`, so the old rule already refused it, for the wrong reason. Pointing that aggregate at the
`Vec::new` local itself (in memory) made the old summary PASS. K3 now also refuses a `words` local
that is ever borrowed mutably; the in-memory variant then FAILs, and every arm keeps its verdict.

Disable: `container-summary` on B5 turns UNKNOWN into PROVED while execution still diverges, so the
summary is load-bearing.

**F6 fired on the first run:** B0 read UNKNOWN, for the three census shapes described below; it reads
PROVED only after the census was corrected to read them. The table is the corrected census, run on
every arm after the correction. F7 and F8 did not fire.

**Extraction needed a flag.** Without it, Charon exhausted the 14.3 GB memory limit on the whole crate,
on `spaces`, and on each of `reads` and `branch` alone. `paged` alone extracted, at 544 MB, 464 MB of
it the declaration of `PagedDeltas::values`: its `impl Iterator` type is expanded in full and carries
marker-trait clauses (`Sized`, `Send`, `Sync`) at every nesting level. `--hide-marker-traits` takes
`paged` to 2.9 MB and the whole crate to 60 MB. The census reads no marker trait (K1 accepts `Sized`),
and A0 re-extracted with the flag (15.5 MB, against 212 MB) gives census output identical line for
line. Two dead ends, recorded so they are not retried: making `write_parallel` opaque does not help,
and `--opaque` cannot name a method of an inherent impl (Charon's matcher returns `false` for that
case without a warning); a `_` glob reaches it, but the hidden type stays in the signature (87 MB).

**The census met three LLBC shapes it had not seen** on the first B0 run (UNKNOWN before the fix):
trait clauses are under `trait_`, so K1 read every bound as unknown; Charon moves `insert`'s parameter
into a temporary before the store, so K2 found no store; `open_table` builds the map with the derived
`PagedDeltas::default`, whose impl is named by trait, so it was not recognised as the container's own
constructor. Each is read as extracted now. Accepting the container's constructor is covered by the
summary: paged code builds a `RowDelta` only as a placeholder with no words (K3), so a fresh container
holds nothing non-canonical. A0–M4 keep their verdicts.

| step (B arms, reported, not gates) | cost |
|---|---|
| Charon extraction, whole crate, warm | 6,144,000 – 6,464,000 µs |
| Charon extraction, first run in a fresh worktree | 17,682,000 µs |
| LLBC size | 60 MB |
| census analysis, excluding JSON load | 42,000 – 44,000 µs |

## Open

- The producers are pattern-checked. A proof that `between` never stores a zero word needs the
  word's byte-OR relation (a Verus lemma over the code, or an abstract interpretation step).
- The `retain`-closure rule was not exercised by a real arm.
- Test-only writers (`cfg(test)` in `reads.rs`) are outside the library LLBC and are a declared gap.
- The container summary K1–K3 is a pattern over `paged.rs`, not a proof; a new container method
  that writes a whole `RowDelta` anywhere but `insert` is refused, not analysed.
- The census is a probe script over one crate's LLBC (no Codegraph row kind); it is not incremental:
  each edit costs a full re-extraction of the crate.

## Re-run on main at 3d55c284a (2026-12-26)

`rerun.sh <commit> <name>` repeats the B arms on any commit and writes the certificates and the
codegraph store into `lance-graph-codegraph`'s test data. The runs file is derived from the
measurements by `derive_runs.py`, no longer written by hand; only preregistration is declared.
"Preregistered" on a re-run means the arm is in PREREGISTRATION.md, whose addendum is scoped to
`main` after #2268 and pins no commit; it is a replication with outcomes already known, not a
blind prediction. A re-run whose arm departs from its expected outcome (B6's is recorded post
hoc), or whose oracle fails on anything but its two divergence assertions, writes nothing and
keeps its logs. On `main` at
`3d55c284a` every result of the table above replicates:

| arm | census | execution oracle |
|---|---|---|
| B0 | PROVED, 6 writers SAFE | no divergence |
| B2 | UNKNOWN | `injected_delta_with_zero_word` diverges |
| B4 | UNKNOWN | `restricted_delta_with_zero_word` diverges |
| B5 | UNKNOWN | `diff_equals_row_comparison_under_random_writes` diverges |
| B6 | UNKNOWN | `diff_equals_row_comparison_under_random_writes` diverges |

Disable: `container-summary` on B5 turns UNKNOWN into PROVED while execution still diverges. The
derived runs file equals the hand-written `kaf1_main.runs.tsv` byte for byte. The census now
writes format 3, naming the invariant every row certifies (`kaf1.canonical_delta`).

## Reproduce

```sh
P=.claude/probes/2026-12-02-kaf1-diff-equivalence; CRATE=<worktree>/crates/lance-graph-thought-git
# all arms on one commit, certificates + store into lance-graph-codegraph's test data:
# CHARON=<charon c69e231> RUFF_CHARON=<ruff_charon> $P/rerun.sh <commit> <name>
python3 -I $P/arms.py $CRATE M1          # A0..M4 on 18cdd8c70, B0/B2/B4/B5 on 0126938d3; git checkout between arms
(cd $CRATE && <charon c69e231>/charon/target/release/charon cargo --no-dedup-serialized-ast \
   --hide-marker-traits --dest-file /tmp/M1.llbc -- --lib)   # the flag is required on 0126938d3
python3 -I $P/census.py /tmp/M1.llbc [--disable insert-provenance|producer-guard|retain-closures|restrict-receiver|container-summary]
cp $P/kaf1_equiv.rs $CRATE/tests/ && (cd $CRATE && cargo test --test kaf1_equiv [--features kaf1_m2|kaf1_m3|kaf1_m4])
```
