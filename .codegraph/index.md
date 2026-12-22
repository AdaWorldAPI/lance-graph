# .codegraph

A GENERATED projection of source-backed facts (Cargo manifests, Rust item declarations, `use` trees,
ruff_charon call artifacts, and the hand-curated `architecture.tsv`). **The code is the truth**; this
is a grep-friendly index, never an authority. Calls come only from existing Charon artifacts;
without one the crate says `ARTIFACT_MISSING`.

## Freshness

```
python3 .claude/tools/codegraph_index.py --check   # exit 1 lists STALE crates and differing files
python3 .claude/tools/codegraph_index.py --write   # regenerate
```

No timestamps, absolute paths or HEAD sha are recorded. A crate digest is sha256 over sorted
(relpath, git blob id) of its Cargo.toml and `src/**/*.rs`. `--check` also fails on
ANCHOR-MISSING / FILE-MISSING rows in decisions.tsv.

## Evidence legend

- `CONFIRMED` — read directly from an authoritative artifact at the cited `path:line` (a Cargo manifest
  key, a Rust declaration or `use` statement as written, a Charon COMPILER-graded resolved call).
- `POSSIBLE` — a relationship inferred, not proven: a glob import, a re-export chain not resolved,
  a `MAY_DISPATCH` / dynamic call, a textual mention.
- `UNKNOWN` — no fact source covers it (e.g. calls when no Charon artifact).
- `LAB` / `OPEN-PR` / `PROPOSED` / `GAP` — only in architecture-derived rows; copied from
  architecture.tsv, never inferred.
- `STALE` — the cited source changed since the fact was recorded (Charon file hash mismatch).

## Files

- `crates.tsv`, `freshness.tsv`, `coverage.tsv` — crate inventory, digests, what the scanner could not see.
- `dependencies.tsv` / `reverse_dependencies.tsv` — `features_enabling` = this crate's own Cargo features
  that switch the dependency on; `internal` = target is an in-scope crate.
- `symbols.tsv` — pub / pub(crate) top-level items and `pub fn`/`const` in impl blocks (`Type::method`);
  `impl` rows carry visibility `-`. `imports.tsv` — one row per use-tree leaf, cfg kept.
- `calls.tsv` — Charon rows only. `decisions.tsv` / `gaps.tsv` — validated architecture rows.
- `crates/<crate>.index.md`, `views/<symbol>.md`.

Not scanned: macro-generated items, function-local `use`, `tests/`, `examples/`, `benches/`.

## Grep recipes (NEW / DERIVED 2026-11-11)

The original ~15 navigation commands referenced in earlier discussion were not recovered; these recipes are new and derived, not historical.

<!-- recipes -->
```
rg -n '^lance-graph-contract\t' .codegraph/reverse_dependencies.tsv   # who depends on a crate
rg -n '\tClassView\t' .codegraph/symbols.tsv                          # where a symbol is defined
rg -n 'lance_graph_contract::class_view' .codegraph/imports.tsv         # who imports a path
rg -n 'feature=' .codegraph/imports.tsv .codegraph/symbols.tsv         # cfg-gated imports and items
rg -n 'ARTIFACT_MISSING' .codegraph/gaps.tsv                                # crates with no call graph
```
<!-- /recipes -->

## Crates

| crate | workspace | path |
|---|---|---|
| [bge-m3](crates/bge-m3.index.md) | excluded | crates/bge-m3 |
| [bgz-tensor](crates/bgz-tensor.index.md) | member | crates/bgz-tensor |
| [bgz17](crates/bgz17.index.md) | excluded | crates/bgz17 |
| [causal-edge](crates/causal-edge.index.md) | excluded | crates/causal-edge |
| [cg-beh-probe](crates/cg-beh-probe.index.md) | excluded | crates/cg-beh-probe |
| [cognitive-compiler](crates/cognitive-compiler.index.md) | excluded | crates/cognitive-compiler |
| [cognitive-polyfill-probe](crates/cognitive-polyfill-probe.index.md) | excluded | crates/cognitive-polyfill-probe |
| [cognitive-shader-driver](crates/cognitive-shader-driver.index.md) | member | crates/cognitive-shader-driver |
| [cognitive-stack](crates/cognitive-stack.index.md) | excluded | crates/cognitive-stack |
| [crepe-plan-probe](crates/crepe-plan-probe.index.md) | excluded | crates/crepe-plan-probe |
| [d-diamond-1-probe](crates/d-diamond-1-probe.index.md) | excluded | crates/d-diamond-1-probe |
| [deepnsm](crates/deepnsm.index.md) | excluded | crates/deepnsm |
| [deepnsm-v2](crates/deepnsm-v2.index.md) | excluded | crates/deepnsm-v2 |
| [dr-isa-stream-lab](crates/dr-isa-stream-lab.index.md) | excluded | crates/dr-isa-stream-lab |
| [dr-select-k-lab](crates/dr-select-k-lab.index.md) | excluded | crates/dr-select-k-lab |
| [dr256-ternlog-lab](crates/dr256-ternlog-lab.index.md) | member | crates/dr256-ternlog-lab |
| [drf-focus-probe](crates/drf-focus-probe.index.md) | excluded | crates/drf-focus-probe |
| [drisa-register-probe](crates/drisa-register-probe.index.md) | excluded | crates/drisa-register-probe |
| [dt64-admission-probe](crates/dt64-admission-probe.index.md) | excluded | crates/dt64-admission-probe |
| [dt64-hotplug-probe](crates/dt64-hotplug-probe.index.md) | excluded | crates/dt64-hotplug-probe |
| [dto-class-check](crates/dto-class-check.index.md) | member | tools/dto-class-check |
| [duckdb-selvec-compat](crates/duckdb-selvec-compat.index.md) | excluded | crates/duckdb-selvec-compat |
| [elixir-template](crates/elixir-template.index.md) | excluded | crates/elixir-template |
| [foundry-parity-lab](crates/foundry-parity-lab.index.md) | excluded | crates/foundry-parity-lab |
| [gkat-probe](crates/gkat-probe.index.md) | excluded | crates/gkat-probe |
| [grammar-constraints-probe](crates/grammar-constraints-probe.index.md) | excluded | crates/grammar-constraints-probe |
| [halfka-feature-index](crates/halfka-feature-index.index.md) | excluded | crates/halfka-feature-index |
| [helix](crates/helix.index.md) | excluded | crates/helix |
| [hidden-state-twins-probe](crates/hidden-state-twins-probe.index.md) | excluded | crates/hidden-state-twins-probe |
| [highheelbgz](crates/highheelbgz.index.md) | excluded | crates/highheelbgz |
| [holo-h14d-probe](crates/holo-h14d-probe.index.md) | excluded | crates/holo-h14d-probe |
| [holo-lance-masked-io-probe](crates/holo-lance-masked-io-probe.index.md) | excluded | crates/holo-lance-masked-io-probe |
| [holograph](crates/holograph.index.md) | excluded | crates/holograph |
| [jc](crates/jc.index.md) | excluded | crates/jc |
| [jc-batch-probe](crates/jc-batch-probe.index.md) | excluded | crates/jc-batch-probe |
| [lance-graph](crates/lance-graph.index.md) | member | crates/lance-graph |
| [lance-graph-act-r](crates/lance-graph-act-r.index.md) | excluded | crates/lance-graph-act-r |
| [lance-graph-archetype](crates/lance-graph-archetype.index.md) | member | crates/lance-graph-archetype |
| [lance-graph-arm-discovery](crates/lance-graph-arm-discovery.index.md) | excluded | crates/lance-graph-arm-discovery |
| [lance-graph-benches](crates/lance-graph-benches.index.md) | member | crates/lance-graph-benches |
| [lance-graph-callcenter](crates/lance-graph-callcenter.index.md) | member | crates/lance-graph-callcenter |
| [lance-graph-catalog](crates/lance-graph-catalog.index.md) | member | crates/lance-graph-catalog |
| [lance-graph-codec-research](crates/lance-graph-codec-research.index.md) | excluded | crates/lance-graph-codec-research |
| [lance-graph-codegraph](crates/lance-graph-codegraph.index.md) | excluded | crates/lance-graph-codegraph |
| [lance-graph-cognitive](crates/lance-graph-cognitive.index.md) | excluded | crates/lance-graph-cognitive |
| [lance-graph-consumer-conformance](crates/lance-graph-consumer-conformance.index.md) | member | crates/lance-graph-consumer-conformance |
| [lance-graph-contract](crates/lance-graph-contract.index.md) | member | crates/lance-graph-contract |
| [lance-graph-cypher-quack](crates/lance-graph-cypher-quack.index.md) | member | crates/lance-graph-cypher-quack |
| [lance-graph-dir-sim](crates/lance-graph-dir-sim.index.md) | excluded | crates/lance-graph-dir-sim |
| [lance-graph-dt64](crates/lance-graph-dt64.index.md) | member | crates/lance-graph-dt64 |
| [lance-graph-dt64-lance](crates/lance-graph-dt64-lance.index.md) | excluded | crates/lance-graph-dt64-lance |
| [lance-graph-enrichment](crates/lance-graph-enrichment.index.md) | member | crates/lance-graph-enrichment |
| [lance-graph-flow](crates/lance-graph-flow.index.md) | excluded | crates/lance-graph-flow |
| [lance-graph-glove-parity](crates/lance-graph-glove-parity.index.md) | excluded | crates/lance-graph-glove-parity |
| [lance-graph-hydrate](crates/lance-graph-hydrate.index.md) | member | crates/lance-graph-hydrate |
| [lance-graph-intake](crates/lance-graph-intake.index.md) | member | crates/lance-graph-intake |
| [lance-graph-lane-fold](crates/lance-graph-lane-fold.index.md) | member | crates/lance-graph-lane-fold |
| [lance-graph-mask-risc](crates/lance-graph-mask-risc.index.md) | member | crates/lance-graph-mask-risc |
| [lance-graph-metta](crates/lance-graph-metta.index.md) | excluded | crates/lance-graph-metta |
| [lance-graph-nal](crates/lance-graph-nal.index.md) | excluded | crates/lance-graph-nal |
| [lance-graph-nsl](crates/lance-graph-nsl.index.md) | excluded | crates/lance-graph-nsl |
| [lance-graph-ogar](crates/lance-graph-ogar.index.md) | excluded | crates/lance-graph-ogar |
| [lance-graph-onnx](crates/lance-graph-onnx.index.md) | member | crates/lance-graph-onnx |
| [lance-graph-ontology](crates/lance-graph-ontology.index.md) | member | crates/lance-graph-ontology |
| [lance-graph-osint](crates/lance-graph-osint.index.md) | excluded | crates/lance-graph-osint |
| [lance-graph-pg-row](crates/lance-graph-pg-row.index.md) | member | crates/lance-graph-pg-row |
| [lance-graph-planner](crates/lance-graph-planner.index.md) | member | crates/lance-graph-planner |
| [lance-graph-python](crates/lance-graph-python.index.md) | excluded | crates/lance-graph-python |
| [lance-graph-quack](crates/lance-graph-quack.index.md) | member | crates/lance-graph-quack |
| [lance-graph-r2il](crates/lance-graph-r2il.index.md) | member | crates/lance-graph-r2il |
| [lance-graph-rbac](crates/lance-graph-rbac.index.md) | member | crates/lance-graph-rbac |
| [lance-graph-relalg](crates/lance-graph-relalg.index.md) | excluded | crates/lance-graph-relalg |
| [lance-graph-report](crates/lance-graph-report.index.md) | member | crates/lance-graph-report |
| [lance-graph-report-ogar](crates/lance-graph-report-ogar.index.md) | excluded | crates/lance-graph-report-ogar |
| [lance-graph-sap](crates/lance-graph-sap.index.md) | excluded | crates/lance-graph-sap |
| [lance-graph-spacy](crates/lance-graph-spacy.index.md) | excluded | crates/lance-graph-spacy |
| [lance-graph-supervisor](crates/lance-graph-supervisor.index.md) | member | crates/lance-graph-supervisor |
| [lance-graph-tflite](crates/lance-graph-tflite.index.md) | excluded | crates/lance-graph-tflite |
| [lance-graph-thought-git](crates/lance-graph-thought-git.index.md) | member | crates/lance-graph-thought-git |
| [lance-graph-turbovec](crates/lance-graph-turbovec.index.md) | excluded | crates/lance-graph-turbovec |
| [lance-graph-vector](crates/lance-graph-vector.index.md) | member | crates/lance-graph-vector |
| [lance-graph-vrl](crates/lance-graph-vrl.index.md) | member | crates/lance-graph-vrl |
| [lance-graph-xlog](crates/lance-graph-xlog.index.md) | member | crates/lance-graph-xlog |
| [learning](crates/learning.index.md) | excluded | crates/learning |
| [mork-pathmap-probe](crates/mork-pathmap-probe.index.md) | excluded | crates/mork-pathmap-probe |
| [neural-debug](crates/neural-debug.index.md) | member | crates/neural-debug |
| [nnue-dr64-probe](crates/nnue-dr64-probe.index.md) | excluded | crates/nnue-dr64-probe |
| [ogar-behavior-probe](crates/ogar-behavior-probe.index.md) | excluded | crates/ogar-behavior-probe |
| [onebrc-probe](crates/onebrc-probe.index.md) | excluded | crates/onebrc-probe |
| [p64-bridge](crates/p64-bridge.index.md) | excluded | crates/p64-bridge |
| [perturbation-sim](crates/perturbation-sim.index.md) | excluded | crates/perturbation-sim |
| [pg-parity-harness](crates/pg-parity-harness.index.md) | member | crates/pg-parity-harness |
| [pm-tile-fold-probe](crates/pm-tile-fold-probe.index.md) | excluded | crates/pm-tile-fold-probe |
| [quack-boundary-lab](crates/quack-boundary-lab.index.md) | member | crates/quack-boundary-lab |
| [quack-mult-lab](crates/quack-mult-lab.index.md) | member | crates/quack-mult-lab |
| [quasicryth-research](crates/quasicryth-research.index.md) | excluded | crates/quasicryth-research |
| [r2il-mask-abi-probe](crates/r2il-mask-abi-probe.index.md) | excluded | crates/r2il-mask-abi-probe |
| [reader-lm](crates/reader-lm.index.md) | excluded | crates/reader-lm |
| [rp-seal-t0-probe](crates/rp-seal-t0-probe.index.md) | excluded | crates/rp-seal-t0-probe |
| [sag-ra-probe](crates/sag-ra-probe.index.md) | excluded | crates/sag-ra-probe |
| [sigker](crates/sigker.index.md) | excluded | crates/sigker |
| [sigma-tier-router](crates/sigma-tier-router.index.md) | member | crates/sigma-tier-router |
| [soa64-u64-lab](crates/soa64-u64-lab.index.md) | excluded | crates/soa64-u64-lab |
| [surreal_container](crates/surreal_container.index.md) | member | crates/surreal_container |
| [symbiont](crates/symbiont.index.md) | excluded | crates/symbiont |
| [template-equivalence](crates/template-equivalence.index.md) | excluded | crates/template-equivalence |
| [template-runtime](crates/template-runtime.index.md) | excluded | crates/template-runtime |
| [thinking-engine](crates/thinking-engine.index.md) | excluded | crates/thinking-engine |
| [tract-harvest-probe](crates/tract-harvest-probe.index.md) | excluded | crates/tract-harvest-probe |
| [virtual-address-lab](crates/virtual-address-lab.index.md) | member | crates/virtual-address-lab |
| [weather-poc](crates/weather-poc.index.md) | excluded | crates/weather-poc |

## Crate dependency diagram

Generated from Cargo manifests — extracted relationships only. Internal `normal` dependencies; only crates with at least one internal edge are drawn (95 of 111).

```mermaid
flowchart LR
  n0["bge-m3"]
  n1["bgz-tensor"]
  n2["bgz17"]
  n3["causal-edge"]
  n4["cg-beh-probe"]
  n5["cognitive-compiler"]
  n6["cognitive-polyfill-probe"]
  n7["cognitive-shader-driver"]
  n8["cognitive-stack"]
  n9["crepe-plan-probe"]
  n10["d-diamond-1-probe"]
  n11["deepnsm"]
  n12["deepnsm-v2"]
  n13["dr-isa-stream-lab"]
  n14["dr-select-k-lab"]
  n15["dr256-ternlog-lab"]
  n16["drf-focus-probe"]
  n17["drisa-register-probe"]
  n18["dt64-admission-probe"]
  n19["dt64-hotplug-probe"]
  n22["elixir-template"]
  n23["foundry-parity-lab"]
  n25["grammar-constraints-probe"]
  n26["halfka-feature-index"]
  n28["hidden-state-twins-probe"]
  n29["highheelbgz"]
  n30["holo-h14d-probe"]
  n32["holograph"]
  n33["jc"]
  n34["jc-batch-probe"]
  n35["lance-graph"]
  n37["lance-graph-archetype"]
  n38["lance-graph-arm-discovery"]
  n39["lance-graph-benches"]
  n40["lance-graph-callcenter"]
  n41["lance-graph-catalog"]
  n43["lance-graph-codegraph"]
  n44["lance-graph-cognitive"]
  n45["lance-graph-consumer-conformance"]
  n46["lance-graph-contract"]
  n47["lance-graph-cypher-quack"]
  n48["lance-graph-dir-sim"]
  n49["lance-graph-dt64"]
  n50["lance-graph-dt64-lance"]
  n51["lance-graph-enrichment"]
  n52["lance-graph-flow"]
  n53["lance-graph-glove-parity"]
  n54["lance-graph-hydrate"]
  n55["lance-graph-intake"]
  n56["lance-graph-lane-fold"]
  n57["lance-graph-mask-risc"]
  n58["lance-graph-metta"]
  n59["lance-graph-nal"]
  n61["lance-graph-ogar"]
  n62["lance-graph-onnx"]
  n63["lance-graph-ontology"]
  n64["lance-graph-osint"]
  n65["lance-graph-pg-row"]
  n66["lance-graph-planner"]
  n67["lance-graph-python"]
  n68["lance-graph-quack"]
  n69["lance-graph-r2il"]
  n70["lance-graph-rbac"]
  n71["lance-graph-relalg"]
  n72["lance-graph-report"]
  n73["lance-graph-report-ogar"]
  n74["lance-graph-sap"]
  n76["lance-graph-supervisor"]
  n77["lance-graph-tflite"]
  n78["lance-graph-thought-git"]
  n80["lance-graph-vector"]
  n81["lance-graph-vrl"]
  n82["lance-graph-xlog"]
  n83["learning"]
  n84["mork-pathmap-probe"]
  n86["nnue-dr64-probe"]
  n87["ogar-behavior-probe"]
  n88["onebrc-probe"]
  n89["p64-bridge"]
  n90["perturbation-sim"]
  n92["pm-tile-fold-probe"]
  n93["quack-boundary-lab"]
  n94["quack-mult-lab"]
  n97["reader-lm"]
  n100["sigker"]
  n101["sigma-tier-router"]
  n102["soa64-u64-lab"]
  n103["surreal_container"]
  n104["symbiont"]
  n105["template-equivalence"]
  n106["template-runtime"]
  n107["thinking-engine"]
  n108["tract-harvest-probe"]
  n109["virtual-address-lab"]
  n110["weather-poc"]
  n0 --> n1
  n1 --> n32
  n1 --> n46
  n4 --> n23
  n4 --> n46
  n4 --> n49
  n4 --> n69
  n6 --> n49
  n6 --> n57
  n7 --> n2
  n7 --> n3
  n7 --> n11
  n7 --> n46
  n7 --> n63
  n7 --> n66
  n7 --> n89
  n7 --> n107
  n8 --> n5
  n8 --> n22
  n8 --> n35
  n8 --> n46
  n8 --> n61
  n8 --> n105
  n8 --> n106
  n9 --> n46
  n9 --> n57
  n9 --> n71
  n9 --> n84
  n10 --> n46
  n10 --> n57
  n10 --> n68
  n11 --> n44
  n11 --> n46
  n12 --> n3
  n12 --> n38
  n12 --> n46
  n13 --> n46
  n13 --> n49
  n14 --> n57
  n15 --> n46
  n15 --> n49
  n15 --> n57
  n16 --> n66
  n17 --> n46
  n17 --> n49
  n17 --> n57
  n18 --> n46
  n18 --> n49
  n19 --> n46
  n19 --> n49
  n19 --> n61
  n23 --> n46
  n23 --> n49
  n23 --> n57
  n23 --> n71
  n25 --> n46
  n25 --> n49
  n25 --> n57
  n25 --> n68
  n26 --> n3
  n26 --> n46
  n26 --> n78
  n28 --> n46
  n28 --> n49
  n28 --> n57
  n28 --> n68
  n29 --> n1
  n30 --> n57
  n30 --> n69
  n30 --> n71
  n33 --> n100
  n34 --> n33
  n34 --> n57
  n34 --> n71
  n35 --> n1
  n35 --> n2
  n35 --> n41
  n35 --> n44
  n35 --> n46
  n35 --> n54
  n35 --> n57
  n35 --> n66
  n35 --> n68
  n35 --> n69
  n37 --> n46
  n38 --> n46
  n39 --> n15
  n39 --> n35
  n39 --> n46
  n39 --> n47
  n39 --> n49
  n39 --> n57
  n39 --> n68
  n40 --> n46
  n40 --> n63
  n40 --> n70
  n43 --> n3
  n43 --> n46
  n43 --> n49
  n43 --> n57
  n43 --> n68
  n43 --> n82
  n44 --> n32
  n44 --> n46
  n45 --> n40
  n45 --> n46
  n45 --> n61
  n45 --> n63
  n45 --> n70
  n47 --> n35
  n47 --> n57
  n47 --> n68
  n48 --> n46
  n48 --> n49
  n48 --> n57
  n48 --> n66
  n48 --> n68
  n48 --> n78
  n49 --> n46
  n50 --> n35
  n50 --> n46
  n50 --> n49
  n50 --> n66
  n50 --> n76
  n51 --> n46
  n51 --> n49
  n51 --> n55
  n51 --> n68
  n51 --> n81
  n52 --> n46
  n52 --> n49
  n52 --> n78
  n53 --> n46
  n53 --> n61
  n53 --> n63
  n53 --> n68
  n55 --> n46
  n55 --> n49
  n55 --> n57
  n55 --> n65
  n55 --> n68
  n56 --> n46
  n58 --> n57
  n58 --> n68
  n59 --> n46
  n59 --> n57
  n59 --> n69
  n61 --> n46
  n61 --> n63
  n63 --> n46
  n64 --> n2
  n64 --> n3
  n64 --> n11
  n64 --> n66
  n64 --> n89
  n65 --> n46
  n65 --> n49
  n65 --> n57
  n65 --> n68
  n66 --> n2
  n66 --> n3
  n66 --> n46
  n66 --> n89
  n67 --> n35
  n68 --> n46
  n68 --> n57
  n69 --> n46
  n69 --> n49
  n69 --> n57
  n70 --> n46
  n71 --> n46
  n71 --> n57
  n71 --> n69
  n72 --> n46
  n72 --> n49
  n72 --> n57
  n72 --> n68
  n73 --> n46
  n73 --> n72
  n74 --> n46
  n74 --> n57
  n74 --> n68
  n76 --> n40
  n76 --> n46
  n76 --> n66
  n77 --> n3
  n77 --> n46
  n77 --> n49
  n77 --> n62
  n78 --> n3
  n78 --> n46
  n78 --> n66
  n80 --> n46
  n80 --> n55
  n80 --> n81
  n81 --> n46
  n81 --> n49
  n81 --> n57
  n82 --> n46
  n82 --> n49
  n82 --> n57
  n82 --> n68
  n82 --> n69
  n83 --> n46
  n84 --> n57
  n86 --> n3
  n86 --> n38
  n86 --> n46
  n86 --> n66
  n87 --> n46
  n87 --> n49
  n88 --> n46
  n89 --> n2
  n89 --> n3
  n90 --> n46
  n92 --> n46
  n92 --> n49
  n93 --> n46
  n93 --> n49
  n93 --> n57
  n93 --> n68
  n94 --> n46
  n94 --> n49
  n94 --> n57
  n94 --> n68
  n94 --> n82
  n97 --> n1
  n101 --> n3
  n101 --> n46
  n102 --> n46
  n102 --> n49
  n103 --> n46
  n104 --> n35
  n104 --> n46
  n104 --> n61
  n104 --> n90
  n107 --> n1
  n107 --> n3
  n107 --> n29
  n107 --> n33
  n107 --> n46
  n108 --> n46
  n108 --> n62
  n109 --> n15
  n109 --> n46
  n109 --> n49
  n109 --> n57
  n109 --> n68
  n109 --> n72
  n110 --> n46
  classDef shipped fill:#d8f0d8,stroke:#2e7d32,color:#111
  classDef lab fill:#fff3cd,stroke:#a67c00,color:#111
  classDef open fill:#d6e6fa,stroke:#1565c0,color:#111
  classDef gap fill:#fadadd,stroke:#c62828,stroke-dasharray:5 3,color:#111
  class n1,n7,n15,n35,n37,n39,n40,n41,n45,n46,n47,n49,n51,n54,n55,n56,n57,n62,n63,n65,n66,n68,n69,n70,n72,n76,n78,n80,n81,n82,n93,n94,n101,n103,n109 shipped
  class n0,n2,n3,n4,n5,n6,n8,n9,n10,n11,n12,n13,n14,n16,n17,n18,n19,n22,n23,n25,n26,n28,n29,n30,n32,n33,n34,n38,n43,n44,n48,n50,n52,n53,n58,n59,n61,n64,n67,n71,n73,n74,n77,n83,n84,n86,n87,n88,n89,n90,n92,n97,n100,n102,n104,n105,n106,n107,n108,n110 lab
```
