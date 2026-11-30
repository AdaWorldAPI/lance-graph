# lance-graph-act-r

> **Plan and board (2026-10-20):** owned by [`jc-sbi-counterfactual-integration-v1`](../../.claude/plans/jc-sbi-counterfactual-integration-v1.md). Board: [2026-10-20-prs-1601-1617-plan-links.md](../../.claude/board/entries/2026-10-20-prs-1601-1617-plan-links.md). Merged in #1615.

Experimental ACT-R cognitive **production arbitration kernel**, not a complete ACT-R cognitive architecture.

ACT-R is *Adaptive Control of Thought, Rational*. This crate is not an actor, mailbox or `ractor` component.

The cognitive condition matcher remains in relalg/R2IL/Quack/Mask-RISC. This crate receives already-evaluated candidate eligibility and selects a witnessed **intent**; it cannot execute external effects.

## Boundary

- Activation = memory accessibility.
- Utility = estimated procedural value.
- NAL evidence = epistemic support, deliberately outside this arbitration score.
- Motivation = future optional priority signal, not implicit authorization.
- `Lanes::evaluated_at` is the snapshot the evaluator read, and `Lanes::evaluated` the lanes it evaluated there. `arbitrate` counts the mask only when `evaluated_at` equals the arbitrated snapshot, and refuses the whole batch (`Refusal::StaleCandidate`) if any candidate lane is not evaluated at it.
- A candidate is a W lane: CausalEdge64's 6-bit thought layer, 0 = W0 (main), 1..=63 the resident thoughts. `Lanes` carries three `u64` masks over W (`present`, `eligible`, `evaluated`), the snapshot `evaluated_at`, and two borrowed 64-wide score lanes. Identity is the bit position, so duplicates cannot be expressed. A production with no W coordinate refers to W0, or later to a `LazyLock` binding that amortizes its W coordinate once.
- Refusal precedence is fixed: stale snapshot (`StaleCandidate`), then identity admission (`EligibleNotPresent`), then eligibility, then non-finite scores on eligible lanes only (`InvalidScore`), then `NoEligibleProduction`. A masked-out lane is never scored. Every refusal names the lowest offending lane.
- `arbitrate` allocates nothing. Cost: `cargo run --release --example arbitrate_cost` (1/8/32/63 candidates, ns per call, allocations counted).
- Snapshot identity and witness version are explicit; currently local experimental types, to be replaced by canonical contract ABI.
- The 64-thought frontier is a caller policy, not an ACT-R buffer count.

## Run

`cargo test --manifest-path crates/lance-graph-act-r/Cargo.toml`

Standalone `[workspace]` avoids changing the main workspace's dependency graph; the crate is listed in the root `exclude` and has its own CI job (`.github/workflows/act-r.yml`).

```rust
use lance_graph_act_r::{Decision, Lanes, Snapshot, W0, arbitrate};
```

## Next

1. Differential match eligibility against relalg/Mask-RISC.
2. Add typed goal/retrieval buffers, cycle timing, utility updates and outcome traces.
3. Wire canonical address and witness types without parallel ABI definitions.
4. Use CerebroCortex ACT-R activation fixtures as numerical reference.
5. Validate conflict resolution, stale witnesses and visibility **before** effect dispatch.

No claim of full ACT-R fidelity, performance improvement, or runtime integration.
