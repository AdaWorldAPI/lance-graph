# Verus verdicts open in the Codegraph; dt64 `admit` is MODEL-PROVED (2026-12-02)

**Status:** MEASURED (test-pinned), lab only. Probe:
`.claude/probes/2026-12-02-dt64-verus-models/REPORT.md`.

- The AdaWorldAPI Verus fork gains `--codegraph-out` (AdaWorldAPI/verus#1): one row per local
  exec/proof function, `verdict spec mode def_path file start end`, plus `files.tsv` digests.
- `lance_graph_codegraph::proofs` reads those rows and hand-written `MODELS` links (graded
  ASSERTED). A subject is MODEL-PROVED only when every link holds: lemma VERIFIED with a spec,
  target digest current. Never folded into impact or masks.
- A Verus model of `BindStore::admit` / `::method_ref` proves the `.mermaid/05-methods.md` refusal
  edges, the digest-before-issuer order and the method_ref→admit round trip: 14 verified; five
  mutants each red in the lemma that guards them.
- Found on the way: the first model hid an index panic (a ghost `Seq` index past the end yields
  a consistent arbitrary value), and Verus reported a failed `by(bit_vector)` proof as
  `success: true` in its JSON (fixed in verus#1).

OPEN:
- No Charon store of dt64 is committed; the join to real store rows and paths is unexercised.
- A changed model file is not detected (only the target digest is checked).
- `.codegraph/` is stale on `main` independently of this change (`codegraph_index.py --check`
  fails at `a3682ba4e`).
