# KAF-1 discovery probe: can the existing machinery find and verify base cancellation?

Fixture: `crates/lance-graph-thought-git/fixtures/kaf-1-base-cancellation/` (known answer: compare the
slot-restricted deltas instead of rebuilding both rows; law `(B ⊕ Da) = (B ⊕ Db) ⟺ Da = Db`; needs
canonical deltas and slot restriction). Status: MEASURED, lab only. No source edit, no production path,
no new executor. Candidate rewrites found here are not implemented and not published.

Grades follow crai-rs CR-H0 §2: ASSERTED · SOURCE_STRUCTURE · COMPILER_DERIVED · TEST_OBSERVED, with
`POSSIBLE` and `UNKNOWN` as qualifiers, never grades. A proof over a hand-written model is reported as
**MODEL-PROVED**: it raises confidence in the law, not the grade of a claim about the code.

## Question

The goal is the ability, not this optimization. For the one rewrite we already know is right:

1. Can a source frontend expose the behaviour the rewrite depends on?
2. Can logic rules find the site without being told where it is, and only sites where it is valid?
3. Can equality saturation derive the law instead of being given it?
4. Can a verifier or independent execution establish the law and its precondition?

## Provenance

- lance-graph `a78c392fa` (KAF-1 `before`) and `7421eb54a` plus local commits (`after`).
- Charon 0.1.297 (AdaWorldAPI fork `c69e231`, toolchain `nightly-2026-09-17`), the version CG-5 used.
- egglog AdaWorldAPI fork `5deaa56`, proofs mode, public API only (as `egglog-r2il-probe`).
- crepe AdaWorldAPI fork `main` (`ca8d6b4`), in its existing oracle role (`crepe-plan-probe`, `dir-rmap-probe`).
- Verus AdaWorldAPI fork `f350519` (toolchain 1.100.0, Z3 4.16.0); `vstd` built and verified: 2,354
  items, 0 errors.
- Machine: 4 cores, 2026-11-29.

## Method

1. `charon cargo --no-dedup-serialized-ast -- --lib` on `crates/lance-graph-thought-git` at `before`,
   at `after`, and on one mutant (below).
2. `dump_facts.py` writes `call`, `binop`, `loop` and `local` facts for every local function.
   `facts.py` prints them per function.
3. `crepe/`: recognition rules over those facts, run on crepe and on a plain Rust fixpoint that shares
   only the facts. The rules name only std items and operators, never a thought-git function.
4. `egglog/`: the law from the operator's axioms, with a bounded seed search and a negative control.
5. `verus/kaf1.rs`: the law and the representation condition over a model of `RowDelta`.
6. Execution: the existing oracle tests in `src/spaces/reads.rs`, plus one new falsifier.

## Findings

### F1. Charon exposes the behaviour the rewrite depends on. Ruff cannot.

**Grade:** COMPILER_DERIVED (pinned LLBC). **Confidence:** high for the listed facts.

| function | what the LLBC records |
|---|---|
| `diff` | `read_ordinal` ×2, `core::array::equality::ne` ×1, `delta_ordinals` ×2 |
| `read_ordinal` | `base_row` ×1, `delta_at` ×1, `Option::map_or` with a closure |
| the closure | `RowDelta::apply` |
| `RowDelta::apply` | a loop with `BitXor` |
| `RowDelta::between` | a loop with `BitXor`, and an `Ne` against zero before `push`: the canonicality guard |

- Extraction took 49 s cold, with dependencies, giving a 158 MB LLBC with `has_errors: false`.
- Ruff has SPO frontends for C++, C#, Python, Ruby, CoffeeScript, MeTTa and SQLAlchemy, and **none for
  Rust**. This matches the D-SAG-6-1 audit. For this fixture, "Ruff exposes the behaviour" is
  **UNKNOWN / not applicable**.

### F2. A call graph built from call statements misses the fixture's own site.

**Grade:** TEST_OBSERVED. **Qualifier:** POSSIBLE on the recovered edges.

- `read_ordinal` passes its closure to `map_or`. The call that runs `apply` happens inside `core`, so
  there is no `Call` from `read_ordinal` to the closure.
- The first rule run found `differs` and **not `diff`**.
- The edge is recovered from Charon's naming (`<f>::{impl}::call_once`). With it, `diff` is found. The
  recovery is name-based, so the edge is POSSIBLE, not a confirmed call.

### F3. Rules find the known site and one more, and stop flagging the known site once optimized.

**Grade:** TEST_OBSERVED (three LLBC runs; two arms agree on all three).

| input | crepe = plain fixpoint | candidates |
|---|---|---|
| `before` (117 functions) | yes | `reads::diff` via `read_ordinal`; `spaces::differs` via `read` |
| `after` (130 functions) | yes | `spaces::differs` via `read` |
| mutant: two reads at two different addresses (118 functions) | yes | `diff`, `differs`, **`mutant_differs_at`** |

- The rules generate **candidates, not conclusions.** They work on call structure, so they cannot see
  that both reads go to the same address, which is the premise the law needs. The mutant is a false
  positive.
- A first mutant compared `Option`s, and the rules stayed silent for the wrong reason (no array
  comparison). It was rewritten to compare arrays before being counted.
- The shared-base premise needs def-use rows: both reads receive the same address local. CG-5's row
  format carries that kind of fact. **Not built for this case.**

### F4. `ThoughtTables::differs` is a second instance of the same rewrite.

**Grade:** COMPILER_DERIVED structure; the rewrite is ASSERTED. **Qualifier:** POSSIBLE.

- `differs` reads both rows and XOR-combines them through `RowDelta::between`. Over a shared base, its
  slot mask is the set of slots where the two restricted deltas differ, under the same canonicality
  condition.
- Nobody listed it. It was found by rules written against `diff`.
- Not implemented, not measured.

### F5. egglog derives the law from the group axioms.

**Grade:** MODEL-PROVED (egglog checks its own proofs, so the check is not independent).

| operator (axioms given) | seed context | `Da = Db` |
|---|---|---|
| XOR (comm, assoc, identity, `a ⊕ a = 0`) | none | not proved |
| XOR | `B ⊕ ·` | **proved**, 2,850-byte proof |
| XOR | `Da ⊕ ·`, `Db ⊕ ·` | not proved |
| OR (comm, assoc, identity, `a ∨ a = a`), the negative control | none and all three | not proved; correct, the law is false |

- The cancellation law is never given as a rule.
- The search step that "discovers" it is choosing the shared operand as the context. Of three
  candidates, exactly one works.
- The negative control shows the setup does not prove false implications.
- **Limit:** the term `read = B ⊕ D` was written by hand. The bridge from F1's LLBC facts to that term
  is a loop summary ("a copy of the base, then `^=` over the delta's words, is `B ⊕ D`"). No existing
  machinery lifts loops to algebraic terms. **This is the main gap** (see Open).

### F6. Verus proves the law and why canonical deltas are needed.

**Grade:** MODEL-PROVED. 8 items verified, 0 errors, 0.94 s.

| lemma | statement |
|---|---|
| `xor_cancels` | `(b ^ x == b ^ y) <==> (x == y)` for `u128`, `by(bit_vector)` |
| `reads_alike_iff_values_agree` | over 32 slots, two heads read alike iff their delta values agree |
| `canonical_values_determine_fields` | two canonical deltas with equal values have equal slot sets and words |
| `non_canonical_counterexample` | a delta holding a zero word reads like one without that slot, and the two have different fields |

- **Disable:** replacing `canonical(b)` with `well_formed(b)` in the third lemma's precondition fails
  verification (7 verified, 1 error).
- **Limit:** the model treats a delta as a set plus a map. The packed `Vec` and the popcount word index
  (`word()`) are not modelled. That index is the code the "wrong word" disable exercised, and it is
  covered only by execution (F7).

### F7. Independent execution, including the precondition's necessity.

**Grade:** TEST_OBSERVED.

- `delta_comparison_equals_row_comparison`: the delta diff equals the row-rebuilding diff for every
  pair of heads over 2,048 rows. Three disables were seen red: compare masks only, ignore the
  restriction, read the wrong word. The last needed a wider fixture before it went red.
- `diff_equals_the_full_scan_for_every_pair_of_heads`: equal to a scan through the public `read`, which
  shares no code with the delta comparison.
- **New:** `a_non_canonical_delta_breaks_the_delta_comparison`. Two injected deltas with the same XOR
  value, one with an extra all-zero word, read alike. The row comparison says "equal" and the delta
  comparison says "differ". So the condition is necessary as well as sufficient.

### F8. Costs.

**Grade:** TEST_OBSERVED. Cold costs are reported; they are not gates.

| step | cost |
|---|---|
| the rewrite, release, 8,192 touched rows | 270–340 ns per row rebuilding rows → 54–56 ns comparing deltas |
| Charon extraction, cold, with dependencies | 49 s |
| egglog proof | a few ms per arm (not timed separately) |
| Verus | 0.94 s for the 8 items |
| crepe and the plain fixpoint | under 1 s for about 600 facts |

## Reconciliation with existing plans

- **D-SAG-6 (#1760).** This is a first instance of D-SAG-6-3 (Datalog candidates against an
  independent oracle) and D-SAG-6-4 (egglog guarded law with proofs) on one fixture.
  - Charon LLBC stands in for the rust-analyzer HIR frontend.
  - crepe plays the Datalog role and the plain fixpoint the independent oracle.
  - Datafrog and Ascent were not used in this run.
- **D-CODEGRAPH-0 / CG-5.** Same route as CG-5: Charon, a script extractor, egglog with proofs, a plain
  fixpoint and mutation controls. `ruff_charon` and the `lance-graph-codegraph` store were not used,
  because the codegraph reads `*.rows.bin` artifacts, not LLBC.
- **SAG capstone (#1523), `ProposedMethod`.** Still unbuilt. F4's `differs` rewrite is the shape a
  `ProposedMethod` would carry: inert, evidence-carrying, unapplied.
- **LG-COG-001 (#2077/#2078/#2167), teacher withdrawal.** One small data point: rules written for `diff`
  found `differs` without being told. Whether a rule set keeps finding valid sites on unseen code is
  the real test, and it has not been run.
- **lance-context retrieval (D-OJC §9–§10).** Not exercised. Its natural role here would be retrieving
  prior laws and fixtures (KAF-1) for a new candidate. **UNKNOWN.**
- **crai-rs.** This report uses its axes. Severity does not apply to a research finding and is omitted.

## Answer

| question | answer |
|---|---|
| Can Ruff/Charon expose the behaviour? | **Charon yes** (F1), once closure edges are recovered (F2). **Ruff no:** it has no Rust frontend. |
| Can logic and e-graph machinery discover the transformation? | **In parts.** Rules find candidate sites, including one unlisted (F3, F4), but cannot yet check the shared-base premise. egglog derives the law from axioms with a bounded search (F5). The step between them, lifting `apply`'s loop to `B ⊕ D`, is still hand-written. |
| Can Verus or execution verify it? | **Yes, at two levels.** Verus proves the law and the canonicality condition on a model (F6). Execution establishes equivalence on the real code and shows the condition is necessary (F7). Neither covers the packed word index formally. |

## Open (not built)

1. **Loop-to-algebra lifting:** from LLBC facts to `Xor(base, D)`. The main gap. Without it, F5 starts
   from a hand-written term.
2. **Def-use for the shared-base premise** (CG-5 row format), to remove F3's false positive.
3. **Representation-invariant discovery:** a census over LLBC of every site that stores a delta
   (`write`, `write_parallel`), checking that each one goes through `between`.
4. **Candidates as resident thoughts.** Here candidates were evaluated in scratch crates, not as W1..63
   thoughts. That needs a CodeGraph participant hook (a participant recompute) and a `ProposedMethod`
   type. Neither exists.
5. **`differs` rewrite** (F4): a candidate only. Implement, measure and oracle-test it before any PR.

## Reproduce

Every command runs from the lance-graph repo root. `CHARON` is a Charon checkout
(the fork, with the minirust submodule) and `VERUS` a built Verus checkout. Either may be given as a relative path.

```sh
PROBE=$PWD/.claude/probes/2026-11-29-kaf1-discovery
CHARON=$(cd "$CHARON" && pwd); VERUS=$(cd "$VERUS" && pwd)   # absolute, before any cd
# Charon
git -C "$CHARON" submodule update --init --depth 1
(cd "$CHARON/charon" && cargo build --release --bin charon --bin charon-driver)
# LLBC of the crate at the commit under test
(cd crates/lance-graph-thought-git && \
  "$CHARON/charon/target/release/charon" cargo --no-dedup-serialized-ast --dest-file "$PROBE/X.llbc" -- --lib)
python3 -I "$PROBE/dump_facts.py" "$PROBE/X.llbc" "$PROBE/X.facts.tsv"
cargo run --release --manifest-path "$PROBE/crepe/Cargo.toml" -- "$PROBE/X.facts.tsv"
cargo run --release --manifest-path "$PROBE/egglog/Cargo.toml"
VERUS_Z3_PATH="$VERUS/source/z3" "$VERUS/source/target-verus/release/verus" \
  --triggers-mode silent "$PROBE/verus/kaf1.rs"
```
