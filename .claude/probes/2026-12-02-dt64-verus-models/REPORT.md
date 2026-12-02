# dt64 Verus models: verdicts as Codegraph rows

**Status:** MEASURED, lab only. No dt64 source changes. The claims are about a model of
`BindStore::admit` and `BindStore::method_ref` (`crates/lance-graph-dt64/src/lib.rs`), not about
the crate code.

Grades follow crai-rs CR-H0: a proof over a model is **MODEL-PROVED**; the link from a model
lemma to the real function is a person's claim, **ASSERTED**.

## Provenance

- lance-graph `a3682ba4e` (branch base); dt64 `lib.rs` last changed at `f0ca4eb0e`, FNV-1a 64
  `d0fb801732b70ead`.
- Verus AdaWorldAPI fork `f350519` plus AdaWorldAPI/verus#1 (`--codegraph-out`), toolchain
  1.100.0, Z3 4.16.0; `vstd` 2,354 verified, 0 errors.

## What was built

1. `verus/dt64_admit.rs`: the model. Each check of `admit` and `method_ref` in source order, and
   one lemma per claim of `.mermaid/05-methods.md` or the doc comments:
   - `admitted_passed_every_check`: an admitted reference passed revision, guard witness,
     digest and issuer;
   - `guard_dropped_exactly`, `guard_added_exactly`, `guard_mismatch_exactly`: each guard
     refusal fires exactly when its condition holds after the revision check;
   - `foreign_digest_reports_binding_mismatch`: the digest is checked before the issuer;
   - `issued_reference_is_admitted`: what `method_ref` issues, `admit` accepts;
   - `well_formed_never_panics`: with one digest per method, neither function panics;
   - `can_*`: concrete stores on which each precondition holds, so no lemma is vacuous.
2. Verus `--codegraph-out` (AdaWorldAPI/verus#1) writes `out/dt64_admit.proofs.tsv` and
   `.files.tsv`.
3. `out/dt64_admit.models.tsv`: 9 hand-written `MODELS` links (7 to `admit`, 2 to `method_ref`),
   each recording the digest of dt64 `lib.rs`.
4. `lance_graph_codegraph::proofs`: the reader. A subject is MODEL-PROVED only when every link
   holds: the lemma is `VERIFIED` with a spec and the target digest matches the store.

## Results

| run | result |
|---|---|
| model | 14 verified, 0 errors |
| M1 issuer checked before digest | 2 errors: `foreign_digest_reports_binding_mismatch`, `can_refuse_each_guard` |
| M2 no revision check | 4 errors: `admitted_passed_every_check` and the three guard lemmas |
| M3 `method_ref` issues a wrong digest | 3 errors: `issued_reference_is_admitted`, `can_admit`, `can_refuse_each_guard` |
| M4 dropped/added refusals swapped | 3 errors: the two lemmas and `can_refuse_each_guard` |
| M6 order lemma without `well_formed` | 1 error: `foreign_digest_reports_binding_mismatch` |
| reader tests (`cargo test --test proofs`) | 10 passed; three disables (freshness, spec, all-links) each red |

`tools/mutants.py` writes M1–M6; every edit's anchor must occur exactly once.

## Findings

- **The first model hid a panic.** A ghost `Seq` index past the end yields an arbitrary but
  consistent value, so `method_ref` and `admit` read the same invented digest and the round trip
  verified without `well_formed`. The source indexes `entry.bindings[i]`, which panics. The model
  now has a `Panics` outcome; `well_formed` is load-bearing for the order claim (M6 red) and is
  not needed by the round trip, whose `Issued` premise already implies the digest exists.
- **Verus reported a failed `by(bit_vector)` proof as a success** in `--output-json --time`: the
  branch for a failure without a counterexample model counted the error but did not record the
  function. Fixed in AdaWorldAPI/verus#1, with a test.

## Open

- The join to a real dt64 Codegraph store is not exercised: no Charon store of dt64 is
  committed, so the fixture's `lance_graph_dt64.files.tsv` is a hand-written stand-in, and the
  path convention of a real store is unverified (CG-3).
- A changed model file is not detected: the reader checks the target's digest, not the model's.
- MODEL-PROVED says nothing about whether the model matches the code; only a person's link says
  so. Execution tests or an in-place `#[verus_spec]` would be needed to raise it.

## Reproduce

```sh
V=<verus checkout>/source; P=.claude/probes/2026-12-02-dt64-verus-models
VERUS_Z3_PATH=$V/z3 $V/target-verus/release/verus --triggers-mode silent "$P/verus/dt64_admit.rs" \
  --codegraph-out "$P/out" --codegraph-root "$PWD"
python3 -I "$P/tools/mutants.py" "$P/verus/dt64_admit.rs" /tmp/mutants   # then run Verus on each
(cd crates/lance-graph-codegraph && cargo test --test proofs)
```
