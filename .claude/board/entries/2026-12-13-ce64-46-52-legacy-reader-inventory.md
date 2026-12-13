# CE64 bits 46..52: legacy reader/writer inventory against the canonical meanings

**Status:** VERIFIED-IN-CODE for the sites the orchestrator re-read
(`wire.rs:875-976`, `syllogism.rs:224-227`, `p64-bridge/src/lib.rs:63`,
`mailbox_soa.rs:391`, `moore_tenant.rs:206-207`, `nnue-dr64-probe/src/lib.rs:248`,
`edge.rs:1087-1133`, `maturation_ladder.rs` in full); the remaining rows come
from a census agent's reads of `crates/` production sources at `origin/main`
`e1ecdea34` and are spot-checked, not all re-read. No code change, no layout
change, no new decision.

## Canonical meanings (decided, not new)

- **46..49 = activation**, signed i4 −8…+7, semantic pressure (decision of
  2026-10-17, C40; `2026-10-17-epistemic-frontier-clicks.md` O1, D-HL-1).
- **50..52 = eight stages of cognitive maturation**, pyramid order
  7 Staunen / Astonishment, 6 Anomaly, 5 DogEar, 4 Candidates, 3 Mechanism,
  2 Falsification, 1 Integration, 0 Wisdom (WIRE-50 A,
  `2026-10-20-six-decisions.md` §3; codebook in
  `lance-graph-planner/tests/maturation_ladder.rs`). Presence lives outside
  the three bits; a raw zero is not admitted Wisdom. Not the historical S/P/O
  plasticity flags.
- Neither is a presence plane, neither names an executing opcode, neither
  stands in for `EpistemicState5` (59..63). Physical layout unchanged.

## What the code has

- `activation()` returns `self.inference_mantissa()`;
  `with_activation(p)` calls `with_inference_mantissa(p.clamp(-8, 7))`
  (`causal-edge/src/edge.rs:1124-1133`).
- `novelty_wisdom()` / `with_novelty_wisdom()` read and write `PLAST_SHIFT` /
  `PLAST_MASK`, the bits `plasticity()` reads (`edge.rs:1101-1112`).
- Under `--no-default-features` (v1 layout) the canonical accessors are
  no-op / zero stubs (`edge.rs:1364-1376`).
- The doc comments say "A writer picks one vocabulary per class and says
  which". Nothing records or enforces the choice.
- **No declared legacy reader exists.** No `ISA_LEGACY`, `legacy_opcode` or
  `LegacyRead` for 46..52 anywhere under `crates/`.
  `causal-edge/tests/ce64_legacy_capture.txt` is a golden capture, not a
  reader.

## Canonical writers (production)

| site | writes |
|---|---|
| `deepnsm-v2/src/wire.rs:975-976` | `.with_activation(activation).with_novelty_wisdom(st.rung)` |

That is the only production site.

## Legacy 46..49: inference mantissa / opcode

| site | R/W | reading |
|---|---|---|
| `causal-edge/src/edge.rs:261-262` `pack` | W | v2 writes `inference.to_mantissa()` |
| `edge.rs:469` `inference()`, `:504` `set_inference` | R/W | via `from_mantissa` |
| `edge.rs:970/982/995` `inference_mantissa` / `direction` / `rule_index` | R | rule index |
| `edge.rs:1187/1282` `with_` / `set_inference_mantissa` | W | |
| `edge.rs:656` forward | R | `Opcode::decode(weight.inference_mantissa())?` |
| `edge.rs:789,796` execute | W | `pack(.., op.inference_type() ..)` then `.with_inference_mantissa(op.encoding())` |
| `edge.rs:1441` Debug | R | prints `inference_type()` |
| `causal-edge/src/isa.rs` `Opcode::encoding/decode/decode_v1` (:132/150/163); `Field::Inference` (46,4) | R/W | FORWARD / LEARN / SYLLOGIZE / REVISION contracts |
| `causal-edge/src/syllogism.rs:213-227` | W | `pack(.., figure.rule(), PlasticityState::ALL_HOT, 0)` |
| `causal-edge/src/network.rs:77, :187` | R/W | forward chain; `set_inference(InferenceType::Abduction)` |
| `causal-edge/src/edge_v3.rs:127, :277-292` | R/W | `from_v1`, rehydrate |
| `lance-graph-planner/src/cache/nars_engine.rs:560 / :593` | W / R | pack with `infer_type`; `edge.inference() as u8` |
| `lance-graph-planner/src/cache/stage26_v3_parity.rs:130` | R | |
| `lance-graph-planner/src/chain_counterfactual.rs:70-74, :252` | R/W | `EpisodicEdge` impl; −6 Counterfactual tag |
| `lance-graph-contract/src/counterfactual.rs:153` | W (trait) | `set_inference_mantissa(-6)`; reaches CE64 only through the planner impl |
| `lance-graph-tflite/src/certify.rs:221` | W | Revision mantissa |
| `p64-bridge/src/lib.rs:63` | R | `edge.inference() as u8` → layer-mask match |
| `cognitive-shader-driver/src/driver.rs:523` | W | pack with `style_ord_to_inference` |
| `thinking-engine/src/layered.rs:215-225 / :233` | W / R | `pack_v2(..ALL_FROZEN).with_inference_mantissa` |

## Legacy 50..52: per-plane `PlasticityState`

| site | R/W |
|---|---|
| `causal-edge/src/edge.rs:263` pack, `:532` `plasticity`, `:548` `set_plasticity`, `:910` `pack_v2` | R/W |
| `edge.rs:790` execute passes `rhs.plasticity()`; `:808/846/859` learn (hot/frozen from confidence); `:889` `is_frozen` | R/W |
| `causal-edge/src/syllogism.rs:226` (`ALL_HOT`), `network.rs:93/194/198`, `edge_v3.rs:128/289`, `isa.rs` `Field::Plasticity` (50,3) | R/W |
| `halfka-feature-index/src/rank.rs:52` | W (`ALL_HOT`) |
| `nnue-dr64-probe/src/lib.rs:239 / :248` | W / R — admission gate `e.plasticity().o_hot() && ...` |
| `lance-graph-planner/src/cache/nars_engine.rs:560-571` | W (`0b111`) |
| `cognitive-shader-driver/src/driver.rs:523-533` | W (0) |
| `thinking-engine/src/layered.rs:215-224` | W (`ALL_FROZEN`) |

## Ambiguous (reading not declared)

| site | what it does |
|---|---|
| `lance-graph-contract/src/moore_tenant.rs:206-207` (write `:218-219`) | raw `(edge >> 46) & 0xF`, `(edge >> 50) & 0x7`; its own names are `energy()` and a plasticity triad |
| `cognitive-shader-driver/src/mailbox_soa.rs:391` | `edge.inference_mantissa() as f32 / 8.0` used as signed energy pressure, i.e. activation semantics through the legacy accessor |

## Not CE64 (checked, excluded)

`lance-graph-contract` `nars.rs` (`InferenceType` math), `high_heel.rs`
`Heel::plasticity`, `mul.rs` / `canonical_node.rs` `mul_phase_step`,
`counterfactual.rs` `RawEdge`; planner `triple_model` `Plasticity`;
`lance-graph-ogar/src/recipe_vocab.rs` `inference_of`; `neural-debug`
scanner.

## Tests and examples

Mostly legacy accessors. Canonical readers only in
`cognitive-shader-driver/examples/pearl_ladder_probe.rs`,
`cognitive-shader-driver/tests/a10_epistemic_admission_probes.rs`,
`lance-graph-planner/tests/a10_admission_probe.rs`,
`lance-graph-quack/examples/wired_reasoning_probe.rs` and `wire.rs`'s in-file
tests. `Option<Maturation3>` appears only in
`lance-graph-planner/tests/maturation_ladder.rs`.

## Classification of each production site

Categories: **CA** canonical activation, **CM** canonical maturation, **LO**
legacy opcode, **LP** legacy per-plane plasticity, **AMB** ambiguous reading,
**UNK** unknown provenance. Classification only; no migration is proposed.

| site | 46..49 | 50..52 | note |
|---|---|---|---|
| `deepnsm-v2/src/wire.rs:896, :975-976` | CA | AMB | activation is a frequency delta in eighths, canonical. The rung is a seven-step corroboration counter (`:897-901`: 1 on first sighting, +1 per resolved, admitted, positively balanced observation), written through the canonical accessor but not earned by the codebook's conditions; it cannot be converted by reversing its value |
| `causal-edge` `pack` / `pack_v2` / `inference()` / `set_inference` / `inference_mantissa` / `direction` / `rule_index` / `with_` + `set_inference_mantissa` | LO | LP | the layout's own legacy accessors |
| `causal-edge/src/edge.rs` forward `:656`, execute `:789-796` | LO | LP | `Opcode::decode` on the operand edge; result packs `op.inference_type()` and passes `rhs.plasticity()` |
| `causal-edge/src/edge.rs` learn `:808/846/859`, `is_frozen` `:889` | — | LP | gates S/P/O adoption; D-CE64-STAUNEN-0 measured that another meaning here changes `learn` |
| `causal-edge/src/isa.rs` | LO | LP | `Opcode::encoding/decode/decode_v1`; `Field::Inference` (46,4), `Field::Plasticity` (50,3) |
| `causal-edge/src/syllogism.rs:213-227` | LO | LP | `figure.rule()`, `PlasticityState::ALL_HOT` (not admitted Staunen) |
| `causal-edge/src/network.rs` | LO | LP | |
| `causal-edge/src/edge_v3.rs:127-128, :277-292` | LO | LP | carries both raw; provenance dropped by `from_v1` |
| planner `cache/nars_engine.rs:560-593` | LO | LP | pack with `infer_type`, `0b111` |
| planner `cache/stage26_v3_parity.rs:130` | LO | — | |
| planner `chain_counterfactual.rs:70-74, :252` + contract `counterfactual.rs:153` | LO | — | −6 Counterfactual tag on a replay arm |
| `lance-graph-tflite/src/certify.rs:221` | LO | — | Revision mantissa |
| `p64-bridge/src/lib.rs:63` | LO | — | `edge.inference() as u8` selects a layer mask |
| `cognitive-shader-driver/src/driver.rs:523-533` | LO | LP | `style_ord_to_inference`; plasticity 0 (not admitted Wisdom) |
| `thinking-engine/src/layered.rs:215-233` | LO | LP | `ALL_FROZEN` (bit pattern 0b000, not admitted Wisdom) |
| `halfka-feature-index/src/rank.rs:52` | — | LP | `ALL_HOT` |
| `nnue-dr64-probe/src/lib.rs:239, :248` | — | LP | admission gate reads `plasticity().o_hot()` |
| `cognitive-shader-driver/src/mailbox_soa.rs:391` | AMB | — | reads `inference_mantissa() / 8.0` as signed energy pressure: activation semantics through the legacy accessor |
| `lance-graph-contract/src/moore_tenant.rs:206-219` | AMB | AMB | raw shifts; own names `energy()` and a plasticity triad |
| any edge whose writer is not known (rehydrated, `from_v1`, external) | UNK | UNK | refuse rather than interpret, as `maturation_ladder.rs` refuses every existing `EdgeProvenance` |

No site is **CM** today: the only canonical-accessor writer of 50..52 does not
write the codebook.

## What an eventual migration must keep apart

Raw zero vs admitted Wisdom; legacy `ALL_HOT` vs admitted Staunen; activation
vs an opcode with the same numeric encoding; mature knowledge vs epistemic
certification (59..63); genuine reopening (a violation) vs arbitrary scheduler
progression. No stage advances because another execution pass ran
(`maturation_ladder.rs` T2). Where source evidence is insufficient, keep the
reading unknown or refused.

## Presence: what existing authority can establish (OPEN)

- A class-level declaration keyed `(classid, rail)` (the `BandDeclarations` /
  `Epi5Declarations` pattern) can establish the vocabulary for a class.
- `EdgeProvenance` is a caller assertion of the layout epoch, "never an
  inference", not stored per edge (`band_reading.rs:182-199`).
- Neither establishes that a given edge was initialized by a maturation
  writer. Which existing authority establishes that per-edge condition is not
  decided. No new bit, sidecar or owner is implied.

## Search space and caveats

- Production vs test split at each file's first `#[cfg(test)]`.
- Raw shifts (`>> 46`, `<< 46`, `>> 50`, `<< 50`) in `crates/` production
  code: only `moore_tenant.rs`.
- OGAR and tesseract-rs: no hits under the accessor names; raw shifts were not
  searched there, so this is not proof of absence.
- Tests and examples were classified by accessor-name counts, not read one by
  one.

## Open

Migrating these sites is `ISS-SIX-DECISIONS-NOT-EXECUTED-WIRE50-ISA-LEGACY`
(Linear EXO-146). The `novelty_wisdom()` doc comment (0 = not on the ladder,
1 = Staunen … 7 = wisdom) is an implementation divergence; WIRE-50 A governs. Files in the halfka/NNUE (`halfka-feature-index`,
`nnue-dr64-probe`), planner NARS cache and `deepnsm-v2` areas belong to other
active work; any change there goes through EXO-50 first.
