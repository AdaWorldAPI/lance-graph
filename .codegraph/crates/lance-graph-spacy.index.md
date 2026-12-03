# lance-graph-spacy

crate: lance-graph-spacy
path: crates/lance-graph-spacy
workspace: excluded
digest: 280cf5a7ecdfbbfc
evidence legend: ../index.md#evidence-legend

Generated; the code is the truth. See ../index.md.

## Depends on

- dep lance-graph-quack dev — crates/lance-graph-spacy/Cargo.toml:19 CONFIRMED
- dep serde_json normal — crates/lance-graph-spacy/Cargo.toml:15 CONFIRMED

## Depended on by


## Public items

- struct Split [pub] — crates/lance-graph-spacy/src/lib.rs:90 CONFIRMED
- fn Split::tokens [pub] — crates/lance-graph-spacy/src/lib.rs:97 CONFIRMED
- enum Attr [pub] — crates/lance-graph-spacy/src/lib.rs:108 CONFIRMED
- enum LengthOp [pub] — crates/lance-graph-spacy/src/lib.rs:116 CONFIRMED
- enum Cond [pub] — crates/lance-graph-spacy/src/lib.rs:127 CONFIRMED
- enum Quant [pub] — crates/lance-graph-spacy/src/lib.rs:149 CONFIRMED
- struct TokenSpec [pub] — crates/lance-graph-spacy/src/lib.rs:160 CONFIRMED
- struct TokenPattern [pub] — crates/lance-graph-spacy/src/lib.rs:167 CONFIRMED
- enum Refusal [pub] — crates/lance-graph-spacy/src/lib.rs:173 CONFIRMED
- fn TokenPattern::parse [pub] — crates/lance-graph-spacy/src/lib.rs:194 CONFIRMED
- fn TokenPattern::spans [pub] — crates/lance-graph-spacy/src/lib.rs:221 CONFIRMED
- fn TokenPattern::covers [pub] — crates/lance-graph-spacy/src/lib.rs:260 CONFIRMED
- fn TokenPattern::matches_value [pub] — crates/lance-graph-spacy/src/lib.rs:265 CONFIRMED

## Imports from in-scope crates

- none

## Calls

CALL_GRAPH=ARTIFACT_MISSING
- calls ARTIFACT_MISSING — no ruff_charon artifact for this crate UNKNOWN

## Architecture

- none

Generated from Cargo manifests — extracted relationships only.

```mermaid
flowchart LR
  n74["lance-graph-spacy"]
```
