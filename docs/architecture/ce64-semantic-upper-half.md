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
| 46..49 | activation i4: +7 excitation … −8 inhibition | signed i4 inference mantissa: sign = chain direction, magnitude = NARS rule index; +6 Intervention, −6 Counterfactual | different reading. In code this field names the inference operation, not an excitation level |
| 50..52 | entropy / novelty: how unresolved or surprising | `PlasticityState`: one bit per S, P, O plane, hot = accepts palette reassignment under evidence pressure | different reading. Plasticity is related to how settled a plane is, but it is not an entropy measure |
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

## Open

- Bits 43..45 are settled as the orientation (D-CGW-1). Bits 46..49 stay
  the inference mantissa; activation moves to a row field (D-CGW-9). Bits
  50..52 still carry two writers' meanings (plasticity in `learn`, the
  novelty → wisdom rung in `wire`) and need a ruling.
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
