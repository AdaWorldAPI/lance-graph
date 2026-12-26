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
  machinery lifts loops to algebraic terms. **This is the main gap** (see Open). ⊘ Closed by F9: the
  term is now derived from the LLBC, and egglog runs on the derived term.

### F9. The lift: from LLBC to `Xor(base, delta)`, and the chain end to end. (TEST_OBSERVED)

`lift.py` is an abstract interpreter over Charon's structured LLBC. It abstracts each value as an XOR of
terms: `must` terms always present, `maybe` terms possibly present. A call it does not summarise becomes
one opaque term. Its identity is structural, the callee and the full argument terms, so two calls are
the same term only when their arguments are the same expressions, constants included (zero is the
XOR identity; any other constant is a term named by its value). That is how the shared base is
recognised. (A first version named terms by the set of argument atoms only, which made
`row_bytes(self, addr)` and `row_bytes(self, addr + 1)` the same base; Codex found it on #2239.
`lift.py --self-test` now pins that case, and fails with the old naming.) A
value that no argument atom flows into (an iterator item) also carries the local that defines it in
its printed name; its identity stays the structural hash. A call with an unknown (TOP) argument is
TOP, and so is a call with an argument that has maybe terms (`A? ^ B?` may be A in one call and B in
the other): neither can share a base.

Control flow (from CodeRabbit's review of #2239). A loop runs to a fixpoint: the body's output is
joined into the state until nothing changes, so a must term holds for every number of iterations, not
only for one pass. A local that changes on a pass is a loop variable: its value becomes its remaining
must terms (a join only removes them) plus one must atom, an unconstrained value for the rest of it in
this iteration. The atom is structural over the loop site (function and body) and the state the loop
started from, so another loop, or the same loop entered with other arguments, gets a different one; when that state has maybe terms or TOP it names no exact
value, and each run of the loop gets its own atom instead. The entry state cannot hold an atom made inside the loop,
and a join keeps only shared must terms, so no head-state must set contains one: a value from one
iteration never reaches the next under the same name. Candidates, returns and outer `break`s seen in
a pass before the head state settles are dropped; only the pass over the settled state reports them. If the state still changes after 32 passes, every local
the body can write becomes TOP: a value moving along a chain of copies may not have reached its head
yet, so marking only the locals that change on one more pass would keep a stale must term. If the
body takes a reference or writes through one, every local counts as written. A
`return` inside a branch is recorded for the function's summary and kept out of the state after the
branch; the summary joins every return. `break` and `continue` end their branch and record the state
on the loop they target: the head state joins every fall-through and `continue`, and the state after
the loop is the join of the `break` states from one pass over the final head state. A loop with no
`break` does not continue (it reports RET), so a switch branch ending in one is left out of the join.
`--self-test` pins each rule (loop shift, early return, a write on the returning path, counter and
accumulator, a copy chain longer than the cap, distinct constants, a returning loop inside a branch,
the chain written through references, unknown and maybe-valued arguments, a candidate seen only
in a provisional pass, swapped branch values, a loop entered after a join, two loops from one entry state, `break` before a `return`, the state at a
`break`), and each test fails with its rule removed.

Derived from `before`'s LLBC, with no term written by hand:

| function | lifted value |
|---|---|
| `RowDelta::apply(self, base)` | `base ^ iter3(…)?` (the loop's widened contribution) |
| `base_row(self, ord)` | `row_bytes(self, ord)` |
| `read_ordinal(self, head, ord)` | `row_bytes(self, ord) ^ iter3(…)?` |

In `diff`, `read_ordinal(a, ord) != read_ordinal(b, ord)` lifts to a comparison whose sides share the
must term `row_bytes(self, ord)` (the ordinal comes from iterating both heads' deltas, so its printed
roots are `diff`'s three arguments) and differ only in the head. That is the candidate. `lift.py --emit`
writes it; `egglog <file>` takes it, runs the same bounded seed search over the candidate's own atoms,
and proves `left = right` under XOR (seed: the base term; 4,204-byte proof). The OR control is not proved.

| fixture | lift | egglog |
|---|---|---|
| `before`, `diff` | 1 candidate | XOR proved; OR not proved |
| `after`, `diff` | none (already optimized) | — |
| mutant `mutant_differs_at` (two reads, two addresses) | none: base terms `row_bytes(self, addr_a)` and `row_bytes(self, addr_b)` differ | — |

The mutant is silent for the right reason: the comparison is reached, both sides are in XOR form, and
the bases differ. A first version was silent because `read`'s `Result` and `unwrap` were opaque; the
lifter now sees through one-field variants (`Ok`, `Some`) and `unwrap` / `expect`, and the silence was
re-checked by printing the operands of every comparison. This removes F3's false positive.

Disables, each seen red: (D1) treat any two sides as sharing a base → the mutant becomes a candidate;
(D2) do not model `BitXor` → `before` yields no candidate.

Modelled library calls: `Option::map_or` (join of default and closure result), `PartialEq::eq` / `ne`
on non-scalars, `unwrap` / `expect`. Every other external call is an opaque term.

**Premises.** That opaque calls are deterministic in their arguments is now CHECKED, not asserted (F10).
ASSERTED, not checked: an element of an XOR form keeps the form (XOR is elementwise). The lift is a dependence summary: `maybe` says a delta may be absent, not which bits it
holds. The law holds for any value of the remainder, so the summary is enough for this rewrite; it is
not a value semantics. Cost: 25–30 s per crate LLBC (150–190 MB) in Python.

### F10. The determinism premise, checked. (TEST_OBSERVED)

A shared base cancels only if both calls return the same value. The lift now checks this instead of
assuming it. Four rules:

| rule | what it guards |
|---|---|
| A call whose result can depend on more than its arguments gets a term equal to no other: an external path into interior mutability, synchronisation, I/O, time, threads, process or randomness, a call through a pointer, or a local function that reads a non-constant global directly or through any callee. | an impure call posing as a shared base |
| A read of a constant global (`NamedConst`, `AnonConst`, `VTable`) is one term per global; any other global read is its own term at every read. Before, every global read was the same term. | two statics, or two reads of a mutable one, posing as one value |
| After a call, what it received through a mutable borrow (`&mut`, two-phase) is a new term. Before, `next(&mut it)` left `it` unchanged, so two `next()` calls could share a term. | state a call changes, kept as if unchanged |
| `index_mut`, `deref_mut`, `as_mut`, `as_mut_slice` and `get_unchecked_mut` only hand out a reference into their argument, so their result is that reference and a write through it is a (weak) write to the argument. Before, such a write updated only the temporary. | a lost update through a returned `&mut` |

Also, a local function without a body is now named by its arguments (it was one term for every call).

On the fixture the census marks every function on the `diff` path pure, including `row_bytes`,
`read_ordinal`, `apply` and `delta_ordinals`, so the result is unchanged. `before` gives one candidate,
proved under XOR (4,204-byte proof) and not under OR; `after` and the mutant give none. Self-tests 19–24
pin the rules, and each fails with its rule removed (7 disables, each red at its own assertion).

Caveat: an external call is pure unless its path matches the impure list. The fixture's external calls
(range `next`, `Vec` indexing, `HashMap::get`, `copy_from_slice`, `Option`/`Result` helpers, `as_bytes`)
are all deterministic in their arguments, but a new impure library path needs adding to the list.
Writes through references returned by calls other than the five accessors are covered only by the
mutable-borrow rule at the call.

### F11. Code generation from the proof. (TEST_OBSERVED)

`codegen.py` turns the proved candidate into Rust. The lift now records where each opaque call term is
first made: every frame on the call stack, with the span of its call statement. For the `before`
candidate the base `row_bytes(…)` comes from `diff` (line 113) → `read_ordinal` (line 97,
`self.base_row(ord)`) → `base_row`. The generator:

1. copies `read_ordinal` as `read_ordinal_delta`, with the base call replaced by the XOR identity of
   `base_row`'s result type (`[0u8; 512]`, read from the LLBC signature);
2. copies `diff` as `diff_generated`, its comparison calling `read_ordinal_delta` on both sides.

It emits code only where the lift found a candidate: `before` and the mutant (whose `diff` is
`before`'s) get the rewrite, `after` gets none. The output is pasted verbatim into the crate's tests
(`reads.rs`), and `codegen.py --check` fails when the two differ.

**The premise the proof cannot state.** The law cancels `B` only if each side is `B ^ D` with `D`
independent of `B`. The lift's atoms are opaque, so it cannot see that `RowDelta::apply(d, B)` is
`B ^ apply(d, 0)`. The test `a_delta_read_is_its_base_xor_a_base_free_part` checks that over 200
random deltas, on the base each was made from and on another one.

**Diff against `after`.** `after` makes two moves; the proof licenses one.

| move | `diff_generated` | `after` (`same_delta`) | licensed by |
|---|---|---|---|
| cancel the base | yes: compares `apply(d, 0)` per head | yes | the XOR law (F5) plus the premise above |
| compare slot masks and words in place, no 512-byte row | no: materialises two rows | yes | canonical deltas (F6), not the law |

So the generated form is the safer one: `generated_base_cancelled_diff_equals_row_diff` shows it equals
the row comparison for every pair of heads, and also on the non-canonical state that
`a_non_canonical_delta_breaks_the_delta_comparison` injects, where `after`'s `diff` reports a
difference and the rows do not. What the generator cannot produce is `after`'s representation step;
that needs a fact about every writer (Open 3), not the algebra.

Disables, each seen red: (D1) `read_ordinal_delta` returns its base without applying the delta →
`generated_base_cancelled_diff_equals_row_diff` fails; (D2) `RowDelta::apply` ORs instead of XORs →
`a_delta_read_is_its_base_xor_a_base_free_part` fails; (D3) `--check` against a file without the
generated code exits 1.

### F12. The canonical-delta rewrite, licensed by the store. (TEST_OBSERVED)

The second move of `after` rests on canonical deltas, not on the XOR law. The KAF-1 writer census
(`2026-12-02-kaf1-diff-equivalence`) established that every writer of `Table.deltas` stores
canonical deltas, and its verdicts sit on the codegraph store as certificates. `Codegraph::licence`
reads every lane-0 certificate the store holds (⊘ superseded by F13: only certificates of the
asked invariant and revision are counted) and licenses a rewrite that rests on their
invariant only if each entails the required rung; a store with no certificate of its own revision
never licenses, and the store refuses code of any revision but its own. `codegen.py --licence
STORE CENSUS NAME RUNG` computes the revision of the code in its input LLBC the way the census does
and asks the store (the `licence` example of
`lance-graph-codegraph`) and, on LICENSED, emits a second rewrite: `read_ordinal_canonical` returns
the restricted delta itself, and `diff_licensed` compares those. On canonical deltas
`d -> apply(d, 0)` is injective, so comparing deltas equals comparing the rows they build.

| LLBC, store, census | licence at Causes | emitted |
|---|---|---|
| `82f62b216` (rev `9bd8328e…`), `main`, `kaf1_main` | LICENSED: 6 writers, weakest Causes, rests on a lemma | both rewrites |
| older `before.llbc` (rev `54d592cc…`), `main`, `kaf1_main` | REFUSED: OtherRevision | first rewrite only |
| any, `main`, `kaf1_18cdd8c` (census of another revision) | REFUSED: no certificate placed | first rewrite only |

The revision check was added after review: without it the generator licensed the rewrite of the
older fixture LLBC, code the certificates say nothing about. A sibling arm such as B2, whose
unchecked writer stores non-canonical deltas, would have been licensed the same way.

`the_licensed_rewrite_needs_its_licence` shows the licensed form equals the row comparison for
every pair of heads, and that it reports a difference the rows do not have on an injected
non-canonical delta, the state no checked writer produces. Disable: making the licence ignore the
required rung turns `a_base_writer_that_does_not_hold_refuses_the_licence` and
`the_licence_follows_the_rung_it_is_asked_for` red; the other 12 stay green.
`code_of_another_revision_is_never_licensed` pins the revision check.

Still not `after`: `restrict` allocates a `Vec` per delta, where `after` compares slot masks and
words in place. That last step is not a law or an invariant but a representation choice, and the
generator does not attempt it.

### F13. Licensed on main, for one named invariant. (TEST_OBSERVED)

The census re-run on `main` at `3d55c284a` (diff-equivalence probe, `rerun.sh`) places B0's six
writers on a store of that revision, and the generator licenses the canonical-delta rewrite for
an LLBC of `main`: `LICENSED writers=6 weakest=Causes lemma=true`, and `--check` matches
`reads.rs`. Certificates now name their invariant (census format 3, `kaf1.canonical_delta`), and
`Codegraph::licence` counts only certificates about the invariant it is asked for: a store whose
only census certifies something else is refused (`certificates_of_another_invariant_never_license`;
removing the filter turns that test and
`a_failing_certificate_of_another_invariant_does_not_block_this_one` red). Writers are counted only
from certificates of the asked revision, while a failing certificate of the invariant from any crate
still refuses (`another_crates_certificates_never_count_for_this_code`,
`a_failing_certificate_of_another_crate_still_refuses`, each red under its own disable).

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
| Can logic and e-graph machinery discover the transformation? | **Yes, on this fixture.** The LLBC lift derives `B ⊕ D` and checks the shared base (F9). egglog proves the law on the derived term from the group axioms, with a bounded seed search (F5, F9). Rules on call structure find candidates but cannot check the shared base (F3). The rewrite into `diff`'s delta comparison is still the known answer, not generated: the chain proves the comparison may be replaced, not what code replaces it. |
| Can Verus or execution verify it? | **Yes, at two levels.** Verus proves the law and the canonicality condition on a model (F6). Execution establishes equivalence on the real code and shows the condition is necessary (F7). Neither covers the packed word index formally. |

## Open (not built)

1. ~~Loop-to-algebra lifting~~: done for this fixture (F9). Open: other loop shapes. ~~The determinism
   premise~~: checked (F10); open: an allowlist of pure external paths instead of a list of impure ones.
2. ~~Def-use for the shared-base premise~~: F9 checks it by term identity. Open: carrying it in CG-5's
   row format, so the rules and the lift share one fact source.
2b. ~~Code generation from the proof~~: done for the base-cancelling move (F11) and, licensed by
   the store, for the canonical-delta comparison (F12). Open: `after`'s allocation-free in-place
   comparison; rewrites of call shapes other than one base call in a function both sides share; the
   licence's lane-0 filter is never exercised, because attaching hands back every non-base arm.
3. ~~**Representation-invariant discovery**~~: done by the writer census
   (`2026-12-02-kaf1-diff-equivalence`) and consumed by the licence (F12). Open there: the producers
   and the container summary are pattern-checked, not proved; `cfg(test)` writers are a declared gap.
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
python3 -I "$PROBE/lift.py" --emit "$PROBE/X.cand.tsv" "$PROBE/X.llbc" "reads::{impl}::diff"
cargo run --release --manifest-path "$PROBE/egglog/Cargo.toml" -- "$PROBE/X.cand.tsv"
python3 -I "$PROBE/lift.py" --self-test
python3 -I "$PROBE/codegen.py" "$PROBE/X.llbc" --check crates/lance-graph-thought-git/src/spaces/reads.rs
D=crates/lance-graph-codegraph/tests/data
# X.llbc of the store's revision (3d55c284a for kaf1_3d55c28, 82f62b216 for main); others are refused
python3 -I "$PROBE/codegen.py" "$PROBE/X.llbc" --licence "$PWD/$D/certificate_store/kaf1_3d55c28" "$PWD/$D/certificate" \
  kaf1_3d55c28 Causes --check crates/lance-graph-thought-git/src/spaces/reads.rs
cargo test --release --manifest-path "$PROBE/egglog/Cargo.toml"
VERUS_Z3_PATH="$VERUS/source/z3" "$VERUS/source/target-verus/release/verus" \
  --triggers-mode silent "$PROBE/verus/kaf1.rs"
```
