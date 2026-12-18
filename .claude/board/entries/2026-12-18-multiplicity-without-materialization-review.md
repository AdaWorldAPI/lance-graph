# 2026-12-18 — Multiplicity without materialization: source check of the endorsed reading, and its map onto existing reads

**Status:** DRAFT for operator review. Indexed: `entries_index.py --write` was run in commits `d9dcc3a` and `ff58282`. No contract, layout, type or decision is proposed. Child review for EXO-618 after #2441 was reverted by #2442 (main `2da73f9`).

## A. Source claims (main `2da73f9`)

| claim | verdict | evidence |
|---|---|---|
| 2. Two mediators → two derivations; one repeated premise → two bag derivations; the ledger pools the repeat into one | CONFIRMED (citation corrected) | `planner/tests/hg5_native_correspondence.rs:427-445` (`several_middles_are_counted_not_collapsed`, bag sum 2, planner 2) and `:447-467` (`a_repeated_premise_counts_twice_in_the_bag`: bag 2, planner 1, "the ledger pools the repeated statement"). The witness is Holy Grail V / EXO-510 (`hg5…rs:1`). `#2345` is the register-contract number "borrowed lanes, no copied populations" (`knowledge/presence-stride.md:50-51`), not this test. Executed: pass. |
| 3. A second mediator leaves EPI5 and maturation unchanged; `DerivationLedger::load` separates redundancy from synergy | PARTIAL | `pearl.rs:523` moves topology only from `IndirectUnknown`; `maturation_ladder.rs:215` `current.min(target)`. `support.rs:583-597` `load` → `Synergistic` / `Redundant`, tests `f2` / `f3` (`support.rs:905-958`). Partial because `load` works on ledger sources/derivations, not on the sealed chain `hydrate` reads; nothing joins the two. |
| 5. `tactic_rule` forbids RCR on a known intermediate; CAS stays eligible | CONFIRMED | `warrant.rs:87-94`; test `eligibility_follows_the_declared_facts` (`:442-491`): RCR × IndirectKnown refused, CAS × IndirectKnown runs. The test asserts eligibility only, not which CAS conclusion is drawn. Executed: pass. |
| 6. Feedback 3 vs baseline 1 from 4 roots; ablation reopens 2; a neutral observation becomes meaningful | CONFIRMED | `maturation_ladder.rs:559-580` (T4), `:630-683` (T6/T7, impact 2), `:772-819` (T9). Executed: pass. |
| 6. The test builds premise vectors and breaks on the first mediator | CONFIRMED | `maturation_ladder.rs:342` `let mut pool: Vec<Premise> = obs.to_vec();`, `:362` `let chain: Vec<ChainStep> = …collect();`, `:376` `break;`. |
| 7a. `learn()` still reads/writes 50..52 as plasticity | CONFIRMED | `causal-edge/src/edge.rs:812-869` (`plasticity()` / `set_plasticity`), `layout.rs:38` `PLAST_SHIFT = 50`. #2441's edge.rs diff does not touch `learn`. On main, 50..52 has three readings: plasticity (`learn`), `novelty_wisdom` (`edge.rs:1092-1108`, 0 = not on the ladder, 1 = Staunen … 7 = wisdom; divergence already recorded at `2026-10-20-six-decisions.md:97-101`), and the test-local `Maturation3` (7 … 0). |
| 7b. `scent.rs:159` binds by endpoints only; `pearl::hydrate` checks the predicate | NO FINDING in the current producers; not enforced by admission | Operator ruling: foreign predicates do not exist. What the code establishes: (1) admission does not enforce it: `validate_chain` checks only each step's tag `entry.0` against the classid's palette and never reads the edge's `p_idx` (`chain_admission.rs:150-163`). (2) `pearl::hydrate` does enforce it at read: a binding needs `e.p_idx() == edge.p_idx()` (`pearl.rs:509-514`, test `steps_of_another_relation_do_not_hydrate`, `:1515-1542`). (3) `scent` does not: it binds by subject and object only (`scent.rs:159`). (4) `scent` has no production caller under `crates/`; its only in-crate use is a test module (`scent_learn.rs:372-377`). Search space: `scent::{`, `scent::scent`, `nars::scent`. (5) The one non-test sealed-chain producer found, `nnue-dr64-probe` `Field::new`, stamps every edge with the same predicate (`P = NEIGHBOUR`, `nnue-dr64-probe/src/lib.rs:304`), and `Field::sealed` (`:326-336`) emits only those edges. So the ruling holds by construction in the producers found, not by a check: a chain built with mixed predicates would pass `validate_chain` and reach `scent` unguarded. Stale doc: `nars/mediator.rs:19-20` still says `pearl::hydrate` reads only subject and object; it has read the predicate since #1863. The planner test `planner/tests/scent_foreign_predicate.rs` builds a mixed-predicate chain by hand, established no finding about real input and was removed (follow-up to #2444). |

Outside the brief: `edge.rs:798-801` `execute` writes `op.encoding()` into the result edge on main. #2441 renamed this write (`with_isa_legacy_opcode`) and did not add it. `warrant.rs:26-27` says a judgment does not carry the operation, so the two layers differ.

## B. The seven populations and the inversion over existing reads

| population | existing read, no tuples | state |
|---|---|---|
| boolean support | `Cube::support` (`xlog/src/cube.rs:1368-1378`, `mask_and` of both sides) | exists |
| mediator set | same mask; a position is decoded only at the edge (`TileMap::global`, `hg5…rs:268`) | exists |
| ℕ multiplicity | `Cube::bag_count` / `column_counts` / `join_size` (`cube.rs:1380-1422`) | exists; register contract C5 "relations are bags" |
| source lineage | none on the substrate: `hg5…rs:42-47` "It carries no truth lane and no source roots". Only `DerivationLedger` `Pooled.roots` (`support.rs:323`, an owned `BTreeSet`) | GAP (O30 `SourceRef` sidecar decided 2026-10-20 §6, not built) |
| survival across thoughts | thought-git `changed_lanes(addr) -> u64` (`thought-git/src/spaces.rs:600-623`): which W lanes read a row differently from W0. 63-thought replay adds no root: `warrant.rs:649-668`, `support.rs:881-900` | PARTIAL: per-row participation exists; per-thought support over mediators (∀w∃b vs ∃b∀w) has no read |
| counterfactual removal | mediator level: support mask and-not one bit, then any (ndarray `mask_andnot` / `mask_any`). Premise level: `DerivationLedger::load` only | PARTIAL: premise level needs lineage (row 4) |
| dependency / inversion `Q(·,y) ∧ R(·,b)` | `Cube::join` of `bind(R, col 1 = b)` and `bind(O, col 1 = y)` on column 0, read by `support` / `bag_count`; best next observation: `restrict(R, col 0, S_open)` then `heaviest(…, col 1)` (`cube.rs:909-947`, `:1568-1581`); multi-step: `SetExpr::reach_back` (`cube.rs:158-163`) | HYPOTHESIS, NOT BUILT, NOT EXECUTED. `column_counts` documents its side as "a scan, or a bind on the other column" (`cube.rs:1393-1395`), so whether it and `heaviest` accept a restricted side is unverified. The open set (topology `IndirectUnknown`, EPI5 bits 59..63) has no intake into the cube as a relation `O` or a stored set `S_open` |

Presence stride: `ndarray::simd_presence::live_tiles` over a change plane is the write set of an arriving delta; it holds no popcount (the count words are mask-risc's). `lane_law` (affine value from key) carries none of the seven populations.

## Tension to resolve, not decided here

`plans/d-dynbag-holographic-bags-v1.md:267` makes an XLOG base relation a set at intake, and `:271` puts "provenance of a duplicate … not a count". Register contract C5 (`register-contract-reconciliation.md:291-292`) says a relation is a bag, and hg5 counts the repeated premise twice. Point 2 of the reading ("provenance decides") agrees with dynbag `:271`; whether the cube may count a duplicate premise as multiplicity is OPEN.

## Staunen wording found (quoted, not changed)

- `2026-10-20-six-decisions.md:79` "7 = Astonishment … 0 = Wisdom"
- `knowledge/maslov-pyramid-of-cognition.md:1,23` "Astonishment"; `:50` "wisdom does not end surprise"
- `2026-12-13-ce64-46-52-legacy-reader-inventory.md:16` "7 Staunen / Astonishment"
- `planner/tests/maturation_ladder.rs:98` `Astonishment = 7`
- `plans/d-staunen-5-…-v1.md:107,118` "surprise" (whether this glosses Staunen is not stated)

OPEN: lineage on the substrate (row 4); per-thought support (row 5); intake of the open set (row 7); bag vs set for duplicate premises.
