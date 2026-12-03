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
| [lance-graph-glove-parity](crates/lance-graph-glove-parity.index.md) | excluded | crates/lance-graph-glove-parity |
| [lance-graph-hydrate](crates/lance-graph-hydrate.index.md) | member | crates/lance-graph-hydrate |
| [lance-graph-intake](crates/lance-graph-intake.index.md) | member | crates/lance-graph-intake |
| [lance-graph-lane-fold](crates/lance-graph-lane-fold.index.md) | member | crates/lance-graph-lane-fold |
| [lance-graph-mailbox-lanes](crates/lance-graph-mailbox-lanes.index.md) | member | crates/lance-graph-mailbox-lanes |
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

Generated from Cargo manifests — extracted relationships only. Internal `normal` dependencies; only crates with at least one internal edge are drawn (92 of 108).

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
  n27["hidden-state-twins-probe"]
  n28["highheelbgz"]
  n29["holo-h14d-probe"]
  n31["holograph"]
  n32["jc"]
  n33["jc-batch-probe"]
  n34["lance-graph"]
  n36["lance-graph-archetype"]
  n37["lance-graph-arm-discovery"]
  n38["lance-graph-benches"]
  n39["lance-graph-callcenter"]
  n40["lance-graph-catalog"]
  n42["lance-graph-codegraph"]
  n43["lance-graph-cognitive"]
  n44["lance-graph-consumer-conformance"]
  n45["lance-graph-contract"]
  n46["lance-graph-cypher-quack"]
  n47["lance-graph-dir-sim"]
  n48["lance-graph-dt64"]
  n49["lance-graph-dt64-lance"]
  n50["lance-graph-enrichment"]
  n51["lance-graph-glove-parity"]
  n52["lance-graph-hydrate"]
  n53["lance-graph-intake"]
  n54["lance-graph-lane-fold"]
  n55["lance-graph-mailbox-lanes"]
  n56["lance-graph-mask-risc"]
  n57["lance-graph-metta"]
  n58["lance-graph-nal"]
  n60["lance-graph-ogar"]
  n61["lance-graph-onnx"]
  n62["lance-graph-ontology"]
  n63["lance-graph-osint"]
  n64["lance-graph-pg-row"]
  n65["lance-graph-planner"]
  n66["lance-graph-python"]
  n67["lance-graph-quack"]
  n68["lance-graph-r2il"]
  n69["lance-graph-rbac"]
  n70["lance-graph-relalg"]
  n71["lance-graph-report"]
  n72["lance-graph-report-ogar"]
  n73["lance-graph-sap"]
  n75["lance-graph-supervisor"]
  n76["lance-graph-thought-git"]
  n78["lance-graph-vector"]
  n79["lance-graph-vrl"]
  n80["lance-graph-xlog"]
  n81["learning"]
  n82["mork-pathmap-probe"]
  n84["nnue-dr64-probe"]
  n85["ogar-behavior-probe"]
  n86["onebrc-probe"]
  n87["p64-bridge"]
  n88["perturbation-sim"]
  n90["pm-tile-fold-probe"]
  n91["quack-boundary-lab"]
  n94["reader-lm"]
  n97["sigker"]
  n98["sigma-tier-router"]
  n99["soa64-u64-lab"]
  n100["surreal_container"]
  n101["symbiont"]
  n102["template-equivalence"]
  n103["template-runtime"]
  n104["thinking-engine"]
  n105["tract-harvest-probe"]
  n106["virtual-address-lab"]
  n107["weather-poc"]
  n0 --> n1
  n1 --> n31
  n1 --> n45
  n4 --> n23
  n4 --> n45
  n4 --> n48
  n4 --> n68
  n6 --> n48
  n6 --> n56
  n7 --> n2
  n7 --> n3
  n7 --> n11
  n7 --> n45
  n7 --> n62
  n7 --> n65
  n7 --> n87
  n7 --> n104
  n8 --> n5
  n8 --> n22
  n8 --> n34
  n8 --> n45
  n8 --> n60
  n8 --> n102
  n8 --> n103
  n9 --> n45
  n9 --> n56
  n9 --> n70
  n9 --> n82
  n10 --> n45
  n10 --> n56
  n10 --> n67
  n11 --> n43
  n11 --> n45
  n12 --> n3
  n12 --> n37
  n12 --> n45
  n13 --> n45
  n13 --> n48
  n14 --> n56
  n15 --> n45
  n15 --> n48
  n15 --> n56
  n16 --> n65
  n17 --> n45
  n17 --> n48
  n17 --> n56
  n18 --> n45
  n18 --> n48
  n19 --> n45
  n19 --> n48
  n19 --> n60
  n23 --> n45
  n23 --> n48
  n23 --> n56
  n23 --> n70
  n25 --> n45
  n25 --> n48
  n25 --> n56
  n25 --> n67
  n27 --> n45
  n27 --> n48
  n27 --> n56
  n27 --> n67
  n28 --> n1
  n29 --> n56
  n29 --> n68
  n29 --> n70
  n32 --> n97
  n33 --> n32
  n33 --> n56
  n33 --> n70
  n34 --> n1
  n34 --> n2
  n34 --> n40
  n34 --> n43
  n34 --> n45
  n34 --> n52
  n34 --> n56
  n34 --> n65
  n34 --> n67
  n34 --> n68
  n36 --> n45
  n37 --> n45
  n38 --> n15
  n38 --> n34
  n38 --> n45
  n38 --> n46
  n38 --> n48
  n38 --> n56
  n38 --> n67
  n39 --> n45
  n39 --> n62
  n39 --> n69
  n42 --> n3
  n42 --> n45
  n42 --> n48
  n42 --> n56
  n42 --> n67
  n42 --> n80
  n43 --> n31
  n43 --> n45
  n44 --> n39
  n44 --> n45
  n44 --> n60
  n44 --> n62
  n44 --> n69
  n46 --> n34
  n46 --> n56
  n46 --> n67
  n47 --> n45
  n47 --> n48
  n47 --> n56
  n47 --> n65
  n47 --> n67
  n47 --> n76
  n48 --> n45
  n49 --> n34
  n49 --> n45
  n49 --> n48
  n49 --> n65
  n49 --> n75
  n50 --> n45
  n50 --> n48
  n50 --> n53
  n50 --> n67
  n50 --> n79
  n51 --> n45
  n51 --> n60
  n51 --> n62
  n51 --> n67
  n53 --> n45
  n53 --> n48
  n53 --> n56
  n53 --> n64
  n53 --> n67
  n54 --> n45
  n55 --> n7
  n55 --> n45
  n55 --> n48
  n55 --> n56
  n55 --> n67
  n55 --> n68
  n57 --> n56
  n57 --> n67
  n58 --> n45
  n58 --> n56
  n58 --> n68
  n60 --> n45
  n60 --> n62
  n62 --> n45
  n63 --> n2
  n63 --> n3
  n63 --> n11
  n63 --> n65
  n63 --> n87
  n64 --> n45
  n64 --> n48
  n64 --> n56
  n64 --> n67
  n65 --> n2
  n65 --> n3
  n65 --> n45
  n65 --> n87
  n66 --> n34
  n67 --> n45
  n67 --> n56
  n68 --> n45
  n68 --> n48
  n68 --> n56
  n69 --> n45
  n70 --> n45
  n70 --> n56
  n70 --> n68
  n71 --> n45
  n71 --> n48
  n71 --> n56
  n71 --> n67
  n72 --> n45
  n72 --> n71
  n73 --> n45
  n73 --> n56
  n73 --> n67
  n75 --> n39
  n75 --> n45
  n75 --> n65
  n76 --> n45
  n76 --> n65
  n78 --> n45
  n78 --> n53
  n78 --> n79
  n79 --> n45
  n79 --> n48
  n79 --> n56
  n80 --> n45
  n80 --> n48
  n80 --> n56
  n80 --> n67
  n81 --> n45
  n82 --> n56
  n84 --> n3
  n84 --> n37
  n84 --> n45
  n84 --> n65
  n85 --> n45
  n85 --> n48
  n86 --> n45
  n87 --> n2
  n87 --> n3
  n88 --> n45
  n90 --> n45
  n90 --> n48
  n91 --> n45
  n91 --> n48
  n91 --> n56
  n91 --> n67
  n94 --> n1
  n98 --> n3
  n98 --> n45
  n99 --> n45
  n99 --> n48
  n100 --> n45
  n101 --> n34
  n101 --> n45
  n101 --> n60
  n101 --> n88
  n104 --> n1
  n104 --> n3
  n104 --> n28
  n104 --> n32
  n104 --> n45
  n105 --> n45
  n105 --> n61
  n106 --> n15
  n106 --> n45
  n106 --> n48
  n106 --> n56
  n106 --> n67
  n106 --> n71
  n107 --> n45
  classDef shipped fill:#d8f0d8,stroke:#2e7d32,color:#111
  classDef lab fill:#fff3cd,stroke:#a67c00,color:#111
  classDef open fill:#d6e6fa,stroke:#1565c0,color:#111
  classDef gap fill:#fadadd,stroke:#c62828,stroke-dasharray:5 3,color:#111
  class n1,n7,n15,n34,n36,n38,n39,n40,n44,n45,n46,n48,n50,n52,n53,n54,n55,n56,n61,n62,n64,n65,n67,n68,n69,n71,n75,n76,n78,n79,n80,n91,n98,n100,n106 shipped
  class n0,n2,n3,n4,n5,n6,n8,n9,n10,n11,n12,n13,n14,n16,n17,n18,n19,n22,n23,n25,n27,n28,n29,n31,n32,n33,n37,n42,n43,n47,n49,n51,n57,n58,n60,n63,n66,n70,n72,n73,n81,n82,n84,n85,n86,n87,n88,n90,n94,n97,n99,n101,n102,n103,n104,n105,n107 lab
```
