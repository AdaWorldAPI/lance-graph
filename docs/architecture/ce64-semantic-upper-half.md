# CausalEdge64: the semantic upper half

![CausalEdge64 semantic upper-half: Pearl ladder, orientation, activation, entropy, belief-state update, epistemic state](img/ce64-semantic-upper-half.png)

The diagram reads bits 40..63 of the 64-bit edge register as a reasoning
loop: a Pearl question goes in, the edge records reaction, novelty and an
update breadcrumb, and its epistemic state says what the substrate may
currently claim. Pearl queries, ablation and EWA-style propagation are the
mechanics that change those states; they are not stored in the edge.

**Status: WORKING-MODEL.** The diagram is a reading of the register, not its
definition. The layout is fixed by `crates/causal-edge/src/layout.rs`
(`_LAYOUT_COVERAGE` asserts all 64 bits are covered exactly once), and bits
59..63 by `lance_graph_contract::epistemic_state5`. Where the diagram names a
band differently from the code, the table below says so. Read the code's name
as current behaviour and the diagram's name as a proposed interpretation.

## Band by band, against the code

| bits | diagram | code today | agreement |
|---|---|---|---|
| 0..23 | opaque payload 8:8:8 | `s_idx`, `p_idx`, `o_idx`: three palette indices | same |
| 24..31 | F, frequency | `frequency_u8` | same |
| 32..39 | C, confidence | `confidence_u8` | same |
| 40..42 | Pearl ladder: asks the causal question | `CausalMask` (`pearl.rs`): `SO` association, `PO` intervention, `SPO` counterfactual, `SP` confounder detection, plus the marginals `None`, `O`, `P`, `S` | same. The diagram's "ablation" row has no mask of its own: ablation is the counterfactual edit (a cut), as the diagram's reasoning loop also says |
| 43..45 | orientation / syntax: which way the relation is read | `orientation()` → `Orientation` (`orientation.rs`): 0 `Core`, then the seven Haspelmath dative-map functions (Direction, Recipient, Experiencer, Purpose, Beneficiary, Predicative possessor, External possessor) | same (D-CGW-1). The old S/P/O "pathological" sign triad was removed: nothing in production wrote it. A Moore lane writes `Core`; its direction is its slot and polarity |
| 46..49 | activation i4: +7 excitation … −8 inhibition | canonical: `activation()` / `with_activation()` (signed i4, −8…+7, semantic pressure). These alias `inference_mantissa()` / `with_inference_mantissa()`, so the legacy reading (sign = chain direction, magnitude = NARS rule index; +6 Intervention, −6 Counterfactual) still reads the same bits, and most writers still use it | same meaning since 2026-10-17 (C40). The code has the canonical accessor; it does not yet keep legacy opcode readers away from activation-written edges. See § Current governing interpretation |
| 50..52 | entropy / novelty: how unresolved or surprising | canonical: the eight-stage maturation code of WIRE-50 A (7 Staunen / Astonishment … 0 Wisdom), presence outside the field. Code: `novelty_wisdom()` / `with_novelty_wisdom()` read the same three bits as the legacy `plasticity()` / `set_plasticity()` (`PlasticityState`: one flag per S, P, O plane), which most writers still use | same meaning since 2026-10-20 (WIRE-50 A). The `novelty_wisdom()` doc (0 = not on the ladder, 1 = Staunen … 7 = wisdom) diverges from the decision; see § Current governing interpretation |
| 53..58 | belief-state update: witness / G breadcrumb | `w_slot()`: the thought-git lane, `lance_graph_contract::thought_lane::ThoughtLane`. 0 = main (the givens, thought-git W0), 1..=63 = the live thoughts of thought-git's slot pool. Every live thought owns one edge (`SlotPool::edge`) whose W the pool sets to its lane. The G-slot was dropped in v2 (L-3) | same, since 2026-12-04. The W1 → W2 → W3 history is not stored in the edge: `SlotPool::lineage` reads it from the pool |
| 59..63 | epistemic state: co-correlation → related / support → candidate → causality | `EpistemicState5 = Topology2 × Certification3`. Certification: 0 Open, 1 Associated, 2 Related, 3 Supports, 4 CausalCandidate, 5 Causes. Topology: Direct, IndirectKnown, IndirectUnknown, Unknown | same ladder. The diagram omits `Open` and the topology coordinate (bits 59..60) |

## What the code already enforces from the diagram

- **"Pearl asks the question; it does not certify the answer."**
  `lance_graph_planner::pearl` (D-PEARL-PROD-0) dispatches on bits 40..42 and
  lets only the measured result revise bits 59..63. Only an executed
  intervention (`PO`) can earn `Causes`; the obligations are
  `lance_graph_contract::certification`.
- **"Ablation and EWA are interrogation mechanics, not resident meaning."**
  The counterfactual replay (`lance_graph_planner::chain_counterfactual`)
  tags its arm with the −6 mantissa and never writes it back as observed
  truth. EWA-style propagation lives in `crates/jc/src/ewa_sandwich.rs` and
  writes no edge field.
- **SPO alignment.** The payload, frequency and confidence feed learning
  and calibration; certification is not derived from them.

## Encoding, reading, operation

Three things are kept apart:

- **Physical encoding**: which bits a field occupies (`layout.rs`).
- **Meaning**: what those bits mean. Each field has one meaning everywhere,
  fixed by the `causal-edge` contract, like a wire format (D-CGW-1). No
  tenant reads a field its own way; a field changes meaning only by amending
  the contract once, with every reader migrated in the same change. Readings
  that are not the field's meaning (qualia, a Moore slot and polarity) sit
  beside the edge in the row, never inside it.
- **ISA operation**: what an instruction computes on the declared reading
  (`crates/causal-edge/src/isa.rs`). The decoder executes only the
  implemented inference codes, and each instruction declares which fields
  it reads, computes, passes through and overwrites.

## Current governing interpretation of bits 46..52 (2026-12-13)

**CURRENT-CONTRACT** (decisions of 2026-10-17, C40 / D-HL-1, and 2026-10-20,
WIRE-50 A, preserved as decided; nothing here amends them):

- **46..49 = activation**, a signed i4 (−8…+7): semantic pressure on a
  statement. The executing operation belongs to the running thought or a
  registered behavior and is never reconstructed from this value. The old
  opcode reading survives only as an explicitly declared legacy ISA reading
  (D-HL-1); renaming `inference_mantissa` to `activation` at call sites would
  hide the conflict, not resolve it.
- **50..52 = eight stages of cognitive maturation**, pyramid order:

  | code | stage |
  |---|---|
  | 7 | Staunen / Astonishment |
  | 6 | Anomaly |
  | 5 | DogEar |
  | 4 | Candidates |
  | 3 | Mechanism |
  | 2 | Falsification |
  | 1 | Integration |
  | 0 | Wisdom |

  Staunen is plasticity in the cognitive sense: openness to discovering and
  revising an explanation. Wisdom is consolidated, reusable knowledge. This
  scalar code is **not** the historical three independent S/P/O plasticity
  flags (`PlasticityState`).
- **Presence lives outside the three bits.** All eight bit patterns are valid
  codes under an admitted reading, and a zero-initialized edge does not
  thereby hold Wisdom. Four cases stay distinct: no admitted maturation
  reading; admitted code 0 (Wisdom); admitted codes 1..7; the legacy
  plasticity reading. The typed boundary may express this as
  `Option<Maturation3>`.
- Neither field is an arithmetic presence plane, neither names an executing
  opcode, neither stands in for `EpistemicState5` (59..63): mature knowledge
  is not epistemic certification. The physical layout is unchanged.

Six things are kept apart for these two fields:

| | 46..49 | 50..52 |
|---|---|---|
| physical encoding | 4 bits at `INFER_SHIFT` | 3 bits at `PLAST_SHIFT` |
| canonical meaning | activation i4 | eight-stage maturation code |
| legacy reading | signed inference mantissa / opcode (`inference()`, `Opcode::decode`) | per-plane `PlasticityState` (`plasticity()`) |
| canonical accessor | `activation()` / `with_activation()` | `novelty_wisdom()` / `with_novelty_wisdom()` (doc diverges from WIRE-50 A) |
| execution mechanics | `isa.rs` decodes the legacy reading for FORWARD / LEARN / SYLLOGIZE | `learn` gates S/P/O adoption on the plasticity flags |
| semantic authority | 2026-10-17 decision, C40 / D-HL-1 | WIRE-50 A, 2026-10-20 |

**The accessors exist; the migration does not.** The canonical accessors are
aliases over the same bits as the legacy ones (`edge.rs`: `activation()`
returns `self.inference_mantissa()`). Nothing records which reading wrote an
edge, and no declared legacy reader exists. The inventory, with each site
classified, is
`.claude/board/entries/2026-12-13-ce64-46-52-legacy-reader-inventory.md`;
the migration is `ISS-SIX-DECISIONS-NOT-EXECUTED-WIRE50-ISA-LEGACY`.

**Implementation divergences (not authority):**

- The `novelty_wisdom()` doc comment reads 0 = not on the ladder, 1 = Staunen
  … 7 = wisdom, and reserves 0 inside the field. WIRE-50 A governs.
- `deepnsm-v2/src/wire.rs` writes a seven-step corroboration counter (rung 1
  on first sighting, +1 per resolved, admitted, positively balanced
  observation). It is not the eight-stage codebook: its steps are not earned
  by the codebook's conditions (Mechanism needs an executed hydration,
  Falsification a discriminating test, Wisdom an ablation with impact), so it
  cannot be converted by reversing its value.
- A legacy `PlasticityState` value is not evidence that any maturation stage
  was earned: `ALL_HOT` is not admitted Staunen, `ALL_FROZEN` (0b000) is not
  admitted Wisdom.

**Existing witnesses (reuse, do not rebuild):**
`crates/lance-graph-planner/tests/maturation_ladder.rs` (D-MATURATION3-0,
EXPERIMENTAL) holds the codebook, the one transition `mature` (moves only on
an executed result; repeated passes are not progress; a forward result never
moves a state backward; only a violation reopens), lineage and self-support
guards, the T1 field-isolation test, and a reader that refuses every existing
`EdgeProvenance`. D-CE64-STAUNEN-0
(`entries/2026-10-07-ce64-staunen-0-surprisal-scheduler.md`) measured that
writing another meaning into 50..52 changes what `CausalEdge64::learn` does.

**OPEN: how presence is realized.** No new bit, sidecar or owner is implied.
The existing mechanisms establish only part of it:

- A class-level declaration keyed `(classid, rail)` (the pattern of
  `BandDeclarations` / `Epi5Declarations` in `lance-graph-contract`) can
  establish that a class uses the maturation vocabulary.
- `EdgeProvenance` is a caller assertion of the layout epoch, explicitly never
  an inference from the bits, and is not stored per edge.
- Neither establishes that a given edge was initialized by a maturation
  writer. Which existing authority (a writer provenance at the typed boundary,
  thought-git lineage, or another) establishes that second condition is not
  decided here.

## Open

> ⊘ **Superseded 2026-12-13** (no new decision; reconciled with the
> 2026-10-17 and 2026-10-20 decisions). The first bullet read: "Bits 43..45
> are settled as the orientation (D-CGW-1). Bits 46..49 stay the inference
> mantissa; activation moves to a row field (D-CGW-9). Bits 50..52 still carry
> two writers' meanings (plasticity in `learn`, the novelty → wisdom rung in
> `wire`) and need a ruling." Both rulings exist; see § Current governing
> interpretation above.

- Bits 43..45 are settled as the orientation (D-CGW-1).
- Bits 46..52: the canonical meanings are decided (WIRE-50 A governs the
  code order and presence). The legacy readers and writers are not migrated,
  no declared legacy ISA reading exists, and how per-edge presence is
  established is an open design question.
- Where a belief-update history longer than one witness handle lives. It is
  not in the edge.

> ⊘ **2026-10-17 DECISION (BASIS: the user's bit diagram and rulings of that
> day; entry `2026-10-17-epistemic-frontier-clicks.md`).** "Bits 46..49 stay
> the inference mantissa; activation moves to a row field (D-CGW-9)" above is
> superseded: 46..49 = activation i4 (+7 excitation … −8 inhibition), and the
> operation stays in the running thought, never in the result edge. The
> opcode reading in `isa.rs` becomes a declared legacy reading (D-HL-1).
> Bits 53..58 are no longer a witness handle: W = the thought layer the state
> belongs to (0 givens, 1..63 hypotheses); `WitnessTable` is withdrawn as a
> foreign key. Map: `.claude/knowledge/epistemic-frontier-capstone.md`.
