# cognitive-stack

crate: cognitive-stack
path: crates/cognitive-stack
workspace: excluded
digest: 59111c0a9203af3d
evidence legend: ../index.md#evidence-legend

Generated; the code is the truth. See ../index.md.

## Depends on

- dep cognitive-compiler normal — crates/cognitive-stack/Cargo.toml:42 CONFIRMED
- dep elixir-template normal — crates/cognitive-stack/Cargo.toml:39 CONFIRMED
- dep lance-graph normal — crates/cognitive-stack/Cargo.toml:48 CONFIRMED
- dep lance-graph-contract normal — crates/cognitive-stack/Cargo.toml:49 CONFIRMED
- dep lance-graph-ogar normal — crates/cognitive-stack/Cargo.toml:99 CONFIRMED
- dep template-equivalence normal — crates/cognitive-stack/Cargo.toml:41 CONFIRMED
- dep template-runtime normal — crates/cognitive-stack/Cargo.toml:40 CONFIRMED
- dep ndarray normal — crates/cognitive-stack/Cargo.toml:54 CONFIRMED
- dep ogar-adapter-surrealql normal optional — crates/cognitive-stack/Cargo.toml:84 CONFIRMED
- dep ogar-ontology normal — crates/cognitive-stack/Cargo.toml:82 CONFIRMED
- dep ogar-vocab normal — crates/cognitive-stack/Cargo.toml:81 CONFIRMED
- dep ractor normal — crates/cognitive-stack/Cargo.toml:92 CONFIRMED
- dep surrealdb-core normal optional — crates/cognitive-stack/Cargo.toml:95 CONFIRMED

## Depended on by


## Public items


## Imports from in-scope crates

### cognitive-compiler
- use cognitive_compiler as _ — crates/cognitive-stack/src/main.rs:22 CONFIRMED
### elixir-template
- use elixir_template::source_ranking_v1 — crates/cognitive-stack/src/main.rs:23 CONFIRMED
### lance-graph
- use lance_graph as _ — crates/cognitive-stack/src/main.rs:13 CONFIRMED
### lance-graph-ogar
- use lance_graph_ogar as _ — crates/cognitive-stack/src/main.rs:14 CONFIRMED
### template-equivalence
- use template_equivalence::EquivalenceConfig — crates/cognitive-stack/src/main.rs:24 CONFIRMED
### template-runtime
- use template_runtime::ActionRegistry — crates/cognitive-stack/src/main.rs:25 CONFIRMED

## Calls

CALL_GRAPH=ARTIFACT_MISSING
- calls ARTIFACT_MISSING — no ruff_charon artifact for this crate UNKNOWN

## Architecture

- none

Generated from Cargo manifests — extracted relationships only.

```mermaid
flowchart LR
  n5["cognitive-compiler"]
  n8["cognitive-stack"]
  n22["elixir-template"]
  n34["lance-graph"]
  n45["lance-graph-contract"]
  n60["lance-graph-ogar"]
  n102["template-equivalence"]
  n103["template-runtime"]
  n8 --> n5
  n8 --> n22
  n8 --> n34
  n8 --> n45
  n8 --> n60
  n8 --> n102
  n8 --> n103
```
