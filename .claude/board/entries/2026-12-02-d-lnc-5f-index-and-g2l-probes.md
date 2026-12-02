# D-LNC-5f — EXO-512 R7 evidence: one index over W0 with resident branches (arm 1), and a G2L binding sealed at the write boundary (arm 2)

**Date:** 2026-12-02 · **Status:** MEASURED (lance 14.0.2, debug profile, local temp dir) · **Linear:** EXO-511, EXO-512 · **Follows:** D-LNC-5d (`2026-12-02-d-lnc-5d-exo511-probes.md`, #2261)
**Probe:** `crates/lance-graph-thought-git/tests/exo511_index_g2l_probe.rs` (two `#[test]`s, gated on the crate's `land` feature, which its dev-dependency on itself turns on). Probe only. No production code changed and the sealed store (`cycle_sink`) is not touched. Each arm runs on its own fixture, because R7 refuses indexed datasets. `lance-graph-planner::temporal` is the oracle for both arms. Dev-dependency added: `lance-index` (BTree params; already in the graph through lance).

Every Lance behaviour below is a 14.0.2 observation, not a Lance contract (lance #3465). Lance 15's `ScalarIndexPlugin` (lancedb 0.42.1 `PluginIndexBuilder`) is the intended surface. The workspace is on lance 14, so arm 1 uses the built-in BTree scalar index.

## Per arm

| arm | verdict | numbers |
|---|---|---|
| **1 — one index over W0, many resident branches** | **PASS** | 48 checks = {Strict, Aware, Retro} × {no closure, `DependsClosure` over the view} × 4 heads × 2 phases (before compaction: main, A, B, C; after compaction and rebinding: main, A′, B, C). In every check, membership, output order and per-owner chains equal `deinterlace_indices` / `local_trajectories_indices` run over the whole branch view. Over all checks, 8 rows entered and 36 rows left through overlays, with 1 476 adjacent equal-key pairs in the oracle orders. The plain union `M_W0 ∪ matches` was wrong in 30 of 48 checks. Every filter plan contained `ScalarIndexQuery`. After compaction the stale binding left 39 row addresses unresolved, and rebinding resolved all of them. Rule eval (matches over D plus `and_not`/`or`, debug build): median 13 352 ns, max 52 442 ns over 48 runs. |
| **2 — G2L binding sealed at the write boundary** | **PASS** | 6 cycles → versions `[1..6]` (one append per cycle, with the binding rows in that same append). 30 owner-local pages and 60 local masks. The prefix compaction moved fragments `[0..5] → [4, 5, 6]` (the G5 move: young first, merged prefix last) and all 48 payload rows changed physical position. Every mask resolved to the same fold (count, wrapping sum, xor) after the compaction, after a reopen, and at the historical checkout v3. A later page's seal is `UnknownSeal` at v3. Pruning: 16 pages settled as all, 12 as none, 2 mixed (full predicate); the fold count of 28 equals the oracle's. |

### Arm 1 — what each case showed

- **Rule.** `M_branch = (M_W0 \ D) ∪ matches(view, D)` with `D = checkout.changed()`. `M_W0` comes from the index: Lance row addresses are translated to W0 ordinals through a binding built by one scan and keyed on logical identity (`sp`). The plain union is wrong whenever a row leaves.
- **Three coordinate spaces.** Temporal positions are translated through the pointer table of the slice they index, Lance row addresses through the binding, and thought-git masks stay W0 ordinals. Reading temporal positions as ordinals goes red (`a1_translate`).
- **Modes and receipts.** Strict differs from Aware/Retro. Aware and Retro admit the same set (Anachronistic and Spoiler are both admitted). A row with no receipt is NULL in Lance and is excluded before temporal sees it. If its stored sentinel `ver = 0` were read as a version, the row would be Contemporary under Strict, and that run goes red (`a1_no_receipt`).
- **Equal keys.** The output order is the temporal key, with ties broken by W0 ordinal, which is `deinterlace_indices`' input order. Before compaction, Lance's own return order coincides with it. After the prefix compaction it does not: rows from a young cycle now come back before tied rows from an old cycle (pinned with `assert_ne`). Lance order is not a valid tie-break (`a1_tie`).
- **Compaction, then rebinding.** A pre-compaction binding cannot resolve the merged fragment's row addresses (39 unresolved). Rebinding by one scan restores exact membership. The BTree index is still used after compaction (default options; the index is remapped).
- **Discarded and reused slot.** After `discard(A)`, the old handle is `Unplaced`. The same W lane comes back as generation 1 with an empty `changed()`. A D cache keyed by W lane alone hands generation 1 the old D and goes red (`a1_cache_gen`). The cache key must be the generation-qualified `ThoughtId`.
- **`DependsClosure`.** Thought C clears the `ready` flag of row y. Row z depends on y, is untouched by C, and leaves the result. With `D` alone the rule is wrong; widened by W0's reverse dependency edges, `D′ = D ∪ dependents(D)`, it is exact. The rule holds as stated only for a **row-local** predicate. A data-causal closure needs D widened, and the index answers only the time axis (`M_W0 = index ∧ closure over W0`).

### Arm 2 — what each case showed

- The writer groups a cycle's rows by owner into pages of 2, in `stream_position` order, and seals each page's binding `local → (cycle, owner, stream_position)` with an FNV seal in the same append as the payload. The binding holds no publication version and no physical position. The anchor stays on the receipt rule (base+1).
- **Survival.** Masks resolve to identical folds after the prefix compaction, after a reopen, and at a historical checkout. If the binding is keyed on the physical position at seal time instead, every row moves and the run goes red (`a2_logical_key`).
- **Seal check.** A mask presented against another page's seal is `SealMismatch` (can fire). The matching seal is admitted (stays silent).
- **Owner-local order.** Each owner's page sequence equals `local_trajectory_indices_of` over the payload rows (`cast_seq = stream_position`), both before and after compaction. **Owner-local order is not global write order.** For cycle 0 the page order is `[0, 3, 6, 1, 4, 7, 2, 5]` and the write order is `[0, 1, 2, 3, 4, 5, 6, 7]`. This arm does **not** satisfy EXO-511's global stored-order requirement. It is evidence for the open R7 decision on EXO-512, not a fix.
- **Pruning.** A page summary `[tmin, tmax]` is exact only where its bounds settle the answer (all or none). A mixed page runs the full predicate. Treating a mixed page as settled goes red (`a2_prune_mixed`).
- **Branches.** When W0's ordinals follow the binding (ordinal = page base + local), offset translation equals G2L translation, and branch `checkout`/`diff` composes with arm 1's rule. When W0 is rebuilt in post-compaction scan order, the bindings differ: offset translation picks the wrong ordinals (`a2_g2l_translate` goes red) and the probe translates through G2L. Both layouts give the same `diff(Main, branch)` in logical identity.

## Disable runs

13 guards, each run with `PROBE_DISABLE=<guard>`, filtered to its arm. Each run had exit 101, `test result: FAILED. 0 passed; 1 failed`, the `DISABLE … APPLIED` marker, and failed at its own assertion:
`a1_index` (plan lacks `ScalarIndexQuery`), `a1_rule`, `a1_translate`, `a1_rebind`, `a1_dep_widen`, `a1_cache_gen`, `a1_tie`, `a1_no_receipt`, `a2_seal`, `a2_prune_mixed`, `a2_logical_key`, `a2_g2l_translate`, `a2_owner_order` (the writer forms pages in reverse order).
`a2_logical_key` first failed on a map-index panic instead of its assertion: the physical key was the scan position counted over the binding rows too. It was fixed to the payload-only position, re-run, and went red at "binding after a prefix compaction".

**Gates:** `cargo fmt -p lance-graph-thought-git --check` 0; `cargo clippy -p lance-graph-thought-git --tests --features land,oracle -D warnings` 0; `cargo test -p lance-graph-thought-git` all green (the probe 2/2).

## Consequences for EXO-512 (proposed, not decided)

1. One index over W0 serves any number of resident branches exactly, with no per-branch index, provided that (a) the predicate is row-local, or D is widened by the dependency closure, and (b) Lance row addresses are rebound after every compaction. Stable row ids stay off (F1); the rebinding is one scan.
2. The index gives membership, never order. Order must come from the temporal key with the W0-ordinal tie-break, because Lance's order on equal keys changes under compaction.
3. A G2L binding keyed on logical identity survives the G5 move, reopen and checkout, so a page-local mask can be carried across compaction. It gives owner-local order only. Global stored order (F1, R7) is still unresolved on 14.0.2.

OPEN: the R7 decision (operator, EXO-512); whether a Lance 15 `ScalarIndexPlugin` changes point 2 (kill: the scan never consumes the advertised order); release-profile timings; widening D for a closure deeper than one hop (this probe used one-hop edges).
