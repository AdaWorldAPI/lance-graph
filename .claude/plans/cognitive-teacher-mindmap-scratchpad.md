# Scratchpad Mindmap: Claude Teacher ↔ executable cognitive substrate (2026-11-14)

**Status: PROPOSED / DOCS ONLY / NOT AN IMPLEMENTATION.** This is an idea-capture artifact, not a runtime claim.
**Canonical home:** AdaWorldAPI/lance-graph. **Companion:** `cognitive-teacher-executable-method-feedback-v1.md`.
**North star:** use Claude API tokens as a controlled teacher / falsifier for the existing Lance-graph substrate. Discover which explicitly articulated interpretations can be resolved to witnessed ClassView / F### methods and executed on version-qualified DR bags. Learning history is not canonical world truth.

## Mindmap

```mermaid
mindmap
  root((Claude Teacher × Lance-graph))
    Problem
      Claude Code lacks native durable semantic RAG
      Lance-graph is hard to discover or invoke
      API credit unused
      Source semantics not accessible as typed methods
    Teacher
      Claude API via Rig
      Observations hypotheses explicit reasoning trace
      No claim to read hidden internal chain of thought
      Structured plan and abstain
      Four experimental arms
        A Task only
        B RAG
        C RAG + Thinking Config
        D RAG + Config + prior verified feedback
    Retrieval
      Lance-context ContextStore
      Codegraph Ruff ORE SLAG Kythe
      Plans Source tests commits
      Fixed-source-version provenance
      Scope tenant and secret fences
    Canonical capability binding
      Human syntax ONLY at cold ingress
      ClassId MethodOrdinal law digest
      crate::op::param conceptual notation
      DR BagRef version basis focus lease
      ClassView and witnessed virtual tuple bag
      No row JSON ORM or recurring string parser
    One executor
      lance-graph-relalg laws compositions
      lance-graph-r2il ABI lowering
      lance-graph-quack binding
      lance-graph-mask-risc terminal execution
      DR64 cubed spatial shape route where admitted
      No illegal foreign gather
      Explicit mask reuse and K3 fences
    Orchestration
      lance-graph-flow proposed
      rs-graph-llm Task NextAction Wait Resume semantics donor
      Rubicon Heckhausen planning work evaluation
      ThinkingStyle 36 and StyleFamily 12
      Guarded transitions and admitted actions
    ThoughtGit
      0 canonical immutable Lance main at pinned version
      1 through 63 resident branches
      Slot generation parent and squash
      64 capacity not lifetime thought count
      Replay receipts metadata separate from data planes
      No land without authorization
    Recorder
      Lance-context RolloutDB append-only experiment rows
      Durable is not visible is not canonical version
      Typed witnesses and source refs
      Teacher result oracle comparison cost
      No rollout reward as admission authority
    Experiment
      12 pilot 24 development 72 blind fixtures
      Four arms times 72 equals 288 calls
      Independent oracles and disable controls
      S0 parse S1 resolve S2 express S3 bind S4 execute S5 verify
      Budget 200 USD upper bound not guaranteed credits
      Reproducibility replay privacy
    Exposure
      REST plus MCP over same read-only registry
      Railway and Zitadel optional later
      Claude Code invokes capability not source parsing
      No production write permissions initially
```

## The intended shift

**Wrong:** `LLM text -> parser -> JSON workflow nodes -> ORM objects -> another executor -> stringify -> model`.

**Right:** `LLM interpreted proposal (cold boundary) -> validated typed MethodPlan -> {ClassId, MethodOrdinal, semantic law, BagRef, generation, focus} -> existing ClassView/relalg/Quack/R2IL/mask-RISC -> typed witness + independent oracle -> RolloutDB`.

Requested mnemonic `crate::{op}::{param}::{DR{bag reference}+virtual tuple bag over DR64³}` is a **conceptual addressing grammar**, NOT Rust module syntax, a proven canonical DR64³ address, or a promise all current methods already bind. The runtime ABI must be an explicit stable tuple with positional typed fields; names are aliases at the cold ingress boundary. DR64³ is a possible physical spatial/virtual shape where admitted, never a universal default.

## Immediate questions not to paper over

1. Is `lance-graph-flow` a real crate? No, directory census on 2026-11-14 found no `crates/lance-graph-flow`; D-LFA marks it a proposal.
2. Is there a reusable thought-git production crate? Current inspected `thought-git-probe` is lab-only; no production land/rebase/persistence.
3. Does `RolloutStore::add` accept a typed execution batch? Public add API is `&[RolloutRecord]` and records-to-Arrow conversion; generic storage internals already accept RecordBatch. Do not claim a direct public ABI batch path.
4. Can CausalEdge64/K3 truth or epistemic certification be inferred from Claude's score? No.
5. Can relalg execute every join over DR64³? No: ADMISSION B and gather/mask constraints remain.
6. Is the `$200/month` budget actually claimable as API credit? Verify entitlement/expiry separately; cap experiments even if not.
7. Can a recorded trajectory be replayed just by rollout_id / sequence_order? Not necessarily: require causal predecessor, codebook and version witnesses, ordered seal, and external effect digest.

## Prior research contracts, do not supersede

- [D-LFA flow / Rubicon assimilation](d-lfa-lance-graph-flow-rubicon-assimilation-v1.md)
- [D-RFT relalg / ThoughtGit frontier](d-rft-relalg-thought-git-frontier-v1.md)
- [ThoughtGit basics](thought-git-basics-v1.md)
- [ThoughtGit proposed API](thought-git-api-v1.md)
- [DR dynamic bag](d-dynbag-holographic-bags-v1.md)
- [Versioned mapping](d-dynbag-4-dr-versioned-mapping-v1.md)
- [Virtual address roadmap](virtual-address-superpowers-roadmap-v1.md)
- [Full companion plan](cognitive-teacher-executable-method-feedback-v1.md)

**Preservation rule:** a semantic claim becomes `CONFIRMED` only with pinned code + independent oracle + negative control, never because this scratchpad repeats it.


---

## Status update — 2026-12-08 (rebased onto current main)

Amended during rebase; content above is the 2026-11-14 proposal, preserved.

**Architecture rulings since this plan was written (owner decisions, EXO-547 / D-COGFLOW-0):**

- **ThoughtCtx is deprecated and quarantined.** It is retirement-audit material only; no plan may use ThoughtCtx, ThoughtMask, the Scalar recipe kernel or legacy dispatch as new architecture authority, and no renamed equivalent or adapter belief-carrier. The 34 recipe intents survive as *generic intents* under the new architecture; the 34-intent native capability census and the ThoughtCtx retirement audit run as separate workstreams.
- **Quack is the glove, not the carrier.** No Codegraph-side Quack interpreter; no `ExternalSet` filter, `SetRef`, new registry role or continuation token has been introduced. The owner decision is **Option 1: shared resident ownership with controlled borrowing** (the `z8run-lance` registry precedent: `Envelope` handle + generation, fail-closed on drift; `graph-flow-lance` reuses the registry by `Arc` and keeps no second copy).
- **Executed evidence now exists.** KAF-1 (#2322 base, #2323 false/true controls) is merged: certified restriction and avoided computation are witnessed. The D-COGFLOW-0 native precursor over the resident Codegraph Cube is merged as PR #2324: independent row oracle = native terminal fold = 29 admitted derivations (position-wise, multiplicity preserved); disable-external 672; disable-internal 135; empty admitted population 0 (a valid answer, not a refusal); foreign-cube views refused at execution time (`CubeRefusal::ForeignView`); declaration basis remains explicitly UNBOUND. Zero rows materialized; no Intake, no second population.
- **Experiment gate unchanged:** no provider/API calls without owner authorization; promotional credits are not spending authorization. Arms A–D and the preregistration discipline above remain the governing protocol *if* the owner authorizes a run.
- **Next step (separate PR, pending owner approval):** the owner-mediated continuation admission — an external driver proposes a composition over the resident `Cube::View` and the owner executes the terminal fold on the *same* continuation. Success criterion is continuation identity, not equivalent query execution.
