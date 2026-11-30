# Cognitive polyfills over the virtual tuple bag — scratchpad mindmap

**2026-11-30 | PROPOSED / docs only | Preserve operator intent before dilution.**

> **⊘ RECONCILED 2026-11-30:** checked against source at `4af2ac8bb` in [`2026-11-30-cognitive-polyfill-reconciliation.md`](2026-11-30-cognitive-polyfill-reconciliation.md), which corrects 25 claims here (among them: #2228/#2229 were reverted by #2231; act-r has no learning; there is no receipt) and amends the immediate objective to a deterministic Rubicon foundation, with learning deferred. Where the two disagree, the reconciliation wins. This file is kept unchanged below.

Companion: [integration plan](2026-11-30-cognitive-polyfill-register-cheapness-integration.md). Extends, does not supersede, LG-COG-001 (#2077/#2078) and the existing owner decisions.

**Linear coordination:** [EXO-510](https://linear.app/exo-red/issue/EXO-510) (lance-graph Agent2Agent Board, Backlog) is the linked integration/falsifier handoff, with 29 related existing issues and links to this draft and its two documents. Handoffs posted to [EXO-390](https://linear.app/exo-red/issue/EXO-390), [EXO-489](https://linear.app/exo-red/issue/EXO-489), [EXO-152](https://linear.app/exo-red/issue/EXO-152), and [EXO-99](https://linear.app/exo-red/issue/EXO-99). No existing status, claim, assignment or owner decision changed. #2077 remains canonical for the teacher pilot; mock first, $5 cap ([EXO-389](https://linear.app/exo-red/issue/EXO-389)).

## Operator thesis

**Learning is the objective; cheap resident thought is the enabling mechanism.** Current deterministic thinking is deliberately simple but insufficient: after evaluating and replaying alternatives, feedback must change subsequent *selection, attention, method/guard choice or adaptation* in a way that improves performance on unseen or later tasks under an independent oracle. Do not equate exploring more branches, storing more rollouts, or replaying the same answer with learning. Operator latency anchors (approximate, supplied 2026-11-30; reproduce and scope before claiming): durable write ~150 ms; resident bag ~15 µs; resident row ~1.5–150 ns. A write is roughly 10,000 bag-operation latency intervals, not a measured throughput promise. Keep W1..63, evaluation and immediate learning updates resident; write evidence or admitted W0 changes only through their proper cold/canonical boundaries. No write per thought, no new cognitive store.

- Heckhausen/Gollwitzer Rubicon model is the cognitive phase/attention policy: deliberation, planning, action, evaluation. Psychological goal commitment is not publication of a write.
- ThoughtGit is the focus of attention: W0 main; W1..63 in-memory speculative execution. Six-bit CE64 W names the thought lane, points nowhere. No 63 agents, full world copies, or persistent speculative worlds.
- CodeGraph is the source-backed reasoning space. An explicit, ordered method trajectory is replayable using admitted methods, parameters and population references; not a claim about hidden model reasoning. A parent closure is lineage, not causality.
- ACT-R is a production-selection/phase-transition polyfill over the many ON/WHEN/DO-adjacent models, not a second store, scheduler, executor or chunk ontology. Rubicon governs admissible transitions; ACT-R chooses among eligible ones.
- ON = applicability/target population; WHEN = independently evaluable guard; DO = admitted class method/effect. Keep these separable for counterfactual ablation. Different external models need semantic parity/refusal, not nominal equivalence.
- The virtual tuple bag over the register contract (#2160, EXO-332) is the common medium. **Cheapness is the main question.** Do not trade ordinal reads, borrowed lanes, masks and folds for cognitive object graphs, text, joins or serialization.
- NARS is an evidence evaluator; not reward or authorization. CE64 plasticity is a later wiring synergy, not a dependency of the first resident loop.
- Lance-context is the consumer/test harness and later receipt membrane, **beside, never inside, the production execution path** ([EXO-351](https://linear.app/exo-red/issue/EXO-351)); a durable receipt store requires write-once and witness admission ([EXO-300](https://linear.app/exo-red/issue/EXO-300), [EXO-287](https://linear.app/exo-red/issue/EXO-287)). Intervention and resident computation stay in lance-graph. RolloutDB experiment evidence is not canonical truth, a second resident store or persistent W1..63.

```mermaid
mindmap
  root((Cognition over ordinal register))
    Semantic polyfill surfaces
      ACT-R production selection
      Rubicon phase law
      ON WHEN DO
        ON applicability and focus
        WHEN independent guard and ablation
        DO class F### admitted effect
        SAP OGAR Odoo Rails Datalog GKAT
      NARS independent evidence
    Reasoning space
      CodeGraph source grounded methods
      Method Param BagRef
      Explicit replayable trajectory
      Coverage and refusal
    ThoughtGit attention
      W0 canonical main
      W1..63 resident only
      CE64 W bits 53..58
      Branch diff squash discard replay
      Phase dependent focus
      Generation and frame checks
    Register contract 2160
      One ordinal ruler across borrowed lanes
      identity index key
      identity index value
      identity key value
      DR positions DT labels
      Quack relalg R2IL mask RISC
      Factorized virtual tuple bag
      Fold before join last
      Materialize only terminal answer
      No new gather or mask reuse
    Boundary
      Lance-context typed access
      RolloutDB experiment evidence later
      Canonical writer only for W0 land
      Teacher feedback 2077 2078
      CE64 plasticity later
    Learning objective
      Feedback changes next policy
      Held out transfer and adaptation
      Frozen policy and shuffled reward controls
      Resident updates before durable writes
      150 ms write vs 15 us bag
      1.5 to 150 ns row anchors
    Proof
      Independent oracle and disables
      No steady state allocation target
      Same semantics lower cost
      Refuse missing lawful primitive
```

## Shape of the resident loop (conceptual, not a new ABI)

```mermaid
flowchart TD
    CG["CodeGraph: source-backed explicit method trajectory"] --> B["Cold bind: class :: F###, params, admitted population"]
    B --> W["ThoughtGit: W0 base + W1..63 sparse alternatives"]
    W --> O["ON: applicability / focused population"]
    O --> K["WHEN: witnessed native guard; unknown distinct"]
    K --> N["NARS / independent evaluator: evidence"]
    N --> A["ACT-R: select eligible production"]
    A --> R["Rubicon: phase / permission gate"]
    R --> D["DO: existing admitted method"]
    D --> W
    D --> E["Replay / compare / ablate"]
    E --> W
    R --> P["Separate canonical writer if authorized"]
    E -. "later cold export" .-> L["Lance-context / RolloutDB"]
    L -. "later teacher feedback" .-> CG
```

All solid arrows are **proposed composition**, not claims of a completed end-to-end implementation.

The W coordinate is logical: not a new DR dimension, not a pointer, not a durable ID, and not a license to transpose/gather. Before joining, EXO-332 says there is one ordinal register, not a dimension per relation. A W population may be represented as a word of bits only where its basis and generation are admitted; a W mask is not automatically a row mask or an ordered bag. Existing DR/DT64 owners remain owners. No independent label map or minted class id in lance-context.

## Evidence anchors / board ownership

- [EXO-332](https://linear.app/exo-red/issue/EXO-332): ordinal register, three primitive constructors, join last; [#2160](https://github.com/AdaWorldAPI/lance-graph/pull/2160) realizes positional shared reads.
- [EXO-329](https://linear.app/exo-red/issue/EXO-329), [EXO-334](https://linear.app/exo-red/issue/EXO-334), [EXO-471](https://linear.app/exo-red/issue/EXO-471): DR/DT ownership, class :: F###, numeric identity.
- [EXO-509](https://linear.app/exo-red/issue/EXO-509), [EXO-53](https://linear.app/exo-red/issue/EXO-53), [EXO-58](https://linear.app/exo-red/issue/EXO-58), [EXO-98](https://linear.app/exo-red/issue/EXO-98), [EXO-99](https://linear.app/exo-red/issue/EXO-99): resident thought space, autonomous slot lifetime, replay, drivers, ACT-R chooses. EXO-509 is newer than older DurableRef/ThoughtCommitId proposals; do not reintroduce them for ordinary W0 writes.
- [EXO-96](https://linear.app/exo-red/issue/EXO-96), [EXO-126](https://linear.app/exo-red/issue/EXO-126): Rubicon volition / oracle fidelity and native flow ownership; no second phase engine or commit owner.
- [EXO-155](https://linear.app/exo-red/issue/EXO-155), [EXO-229](https://linear.app/exo-red/issue/EXO-229): CodeGraph method admission, source coverage and explicit unknown.
- [EXO-390](https://linear.app/exo-red/issue/EXO-390): existing cognitive reconciliation (#2167); [#2077](https://github.com/AdaWorldAPI/lance-graph/pull/2077), [#2078](https://github.com/AdaWorldAPI/lance-graph/pull/2078): original teacher feedback experiment. Preserve it; resident loop is a complementary experiment.
- [EXO-489](https://linear.app/exo-red/issue/EXO-489): Rosetta channel; [EXO-496](https://linear.app/exo-red/issue/EXO-496) cube LaneSource, [EXO-495](https://linear.app/exo-red/issue/EXO-495) native K3 WHEN, [EXO-503](https://linear.app/exo-red/issue/EXO-503) guard plane witness, [EXO-507](https://linear.app/exo-red/issue/EXO-507) bag fold limit. These are open questions, not licenses to implement bypasses.
- [EXO-371](https://linear.app/exo-red/issue/EXO-371), [EXO-378](https://linear.app/exo-red/issue/EXO-378): C6 and native intake seam; PostgreSQL spelling stays at boundary.
- Consumer evidence: lance-context [#5](https://github.com/AdaWorldAPI/lance-context/pull/5), [#6](https://github.com/AdaWorldAPI/lance-context/pull/6), [#7](https://github.com/AdaWorldAPI/lance-context/pull/7), [#8](https://github.com/AdaWorldAPI/lance-context/pull/8) (open at capture); lance-graph [#2177](https://github.com/AdaWorldAPI/lance-graph/pull/2177), [#2178](https://github.com/AdaWorldAPI/lance-graph/pull/2178), [#2244](https://github.com/AdaWorldAPI/lance-graph/pull/2244). #2242/#2243 are build/CI fixes, not cognitive features.

## Stop rule

If a feature needs another tuple bag, chunk store, runtime, per-candidate interpreter, independent position map, fabricated witness, unadmitted Gather, copied full-world rows, or hot-path string/JSON/Arrow conversion, stop. Identify the existing owner and the smallest missing lawful primitive. If it cannot be lowered, report refusal. Never call reward permission, W0 advancement a psychological phase transition, or an evidence log a speculative world.

No code, existing board status, or ABI changes in this scratchpad. EXO-510 and the handoffs above are coordination records only. No speed or completed cognitive capability is claimed.
