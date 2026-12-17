# Torque — ideas we are moving on right now (append-only)

> **Append-only.** Prepend new rows. Never delete a row; the mutable fields
> are `**Status:**`, `**Last moved:**` and `**Evidence so far:**` (append
> lines, never rewrite). Added 2026-10-23.

## What a torque row is

An `IDEAS.md` Open row, or a named crumb trail, that a session is actively
probing. The record exists so the momentum survives a context reset or a
handover: the next session reads the evidence chain and continues instead of
restarting.

Every row carries:

- `**Owner:**` session id(s); co-owners welcome, claim in Linear EXO-50;
- `**Fruit:**` `Low-hanging` | `High-signal` | `Heavy` (admits the row to `FRUITS.md`);
- `**Source:**` the IDEAS row or crumb trail it came from;
- `**Evidence so far:**` probe → result → next, appended;
- `**Next probe:**` one, pre-registered before code;
- `**Kill:**` the result that ends it;
- `**Promote:**` the result that sends it to the EPIPHANIES gate;
- `**Last moved:**` date;
- `**Status:**` `TORQUE` | `STALLED → IDEAS` | `KILLED (<receipt>)` | `PROMOTED → EPIPHANIES`.

## The stall rule

A row whose `Last moved:` is more than **14 days** old is regraded
`STALLED → IDEAS`. Its IDEAS row is reactivated with the evidence chain
appended. Nothing is deleted. The `/board` sync reports stale rows. The 14-day
window is a policy pin, not a measurement. Revisit it once a month of rows
exists.

## Promotion

`PROMOTED → EPIPHANIES` needs the probe to have run, the three-way gate
(NEW / LOAD-BEARING / DURABLE, root `CLAUDE.md` § Closeout) to pass, and the
operator's word. The EPIPHANIES row cites this row and the entry the probe
landed in (`epiphany_provenance.py`).

---

## Rows

### T-2026-12-15-1 — same-`Kb` Mistaber reread versus fresh solve
**Owner:** KIMI_CHAT_ID=1a24d7eb-71c2-8ae3-8000-09e4f8d18f59 (research only; implementation unclaimed)
**Fruit:** Low-hanging
**Source:** EXO-510 AriGraph × Mistaber reconciliation, `entries/2026-12-15-exo510-arigraph-mistaber-synergy-reconciliation.md` §2.
**Evidence so far:** native `Kb::solve() -> Holdings<'_>` is unchanged at `a33c0e1`; no same-borrow reuse witness has been built or run; cross-invocation authority is explicitly out of scope.
- 2026-12-16: architectural correction made Mistaber a harvest donor, not the target runtime. #2422 instead realizes the bounded semantics natively in AriGraph and verifies all 11 donor goldens plus semantic controls; donor-side reread economics are not a native-realization prerequisite.
**Next probe:** one immutable `Kb`, one cold solve/materialization and repeated identical selections versus independently assembled fresh solves; compare Set/Bag holdings, lineage, origins and strengths with a scalar/golden oracle; count actual solver compose work and include all cold costs. Controls: diamond, two rules/one mode, shared/independent origins, crossing lineage, inherited and absent holdings.
**Kill:** any admitted result differs, the control avoids the same solver work, or claimed joint lineage cannot distinguish the crossing control.
**Promote:** identical results with nonzero avoided solve/compose work and fairly accounted preparation/materialization costs.
**Last moved:** 2026-12-16
**Status:** SUPERSEDED (#2422: native AriGraph semantic harvest replaces the donor-side reuse objective)

### T-2026-12-15-2 — a real external contribution completes the unchanged EXO-547 P1 chain
**Owner:** KIMI_CHAT_ID=1a24d7eb-71c2-8ae3-8000-09e4f8d18f59 (research only; implementation unclaimed)
**Fruit:** High-signal
**Source:** EXO-547 P1; EXO-555 review `e8737e59-1866-43ec-81ab-1fc3f902e41e`; reconciliation §6.
**Evidence so far:** #2327/#2331 provide admitted View/prepared two-leaf folds and #2367 provides binary Presence continuation. W5 compares external marginal products but no external result affects a later internal fold; a zero degree can mask the other marginal.
- 2026-12-16: decoupled from the Mistaber harvest. #2422 is entirely native AriGraph and builds no external donor bridge. This row remains the independent, unchanged EXO-547 P1 witness, not a harvest prerequisite.
**Next probe:** admit one externally computed native contribution as an operand of a subsequent internal terminal fold under the existing declaration/frame/basis; compare nonzero marginals separately and the final result with an independent oracle. Bypassing only the external contribution must go red; foreign/stale/wrong-order inputs refuse.
**Kill:** the external value can be removed without changing the internal result, or correspondence holds only through the product oracle.
**Promote:** the full `internal restriction → external native composition → internal admitted terminal fold` chain passes with its disable control, without a new carrier or P1 change.
**Last moved:** 2026-12-16
**Status:** TORQUE

### T-2026-12-15-3 — owner-qualified derivation identity, admission and invalidation
**Owner:** KIMI_CHAT_ID=1a24d7eb-71c2-8ae3-8000-09e4f8d18f59 (research only; implementation unclaimed)
**Fruit:** Heavy
**Source:** EXO-510 reuse categories; EXO-547 authority boundaries; reconciliation §§2/5/12.
**Evidence so far:** KAF-1, prepared-plan re-admission and Presence currency certify bounded different objects; none identifies a general retained Mistaber/XLOG result across invocations.
- 2026-12-16: corrected harvest architecture retains no donor derivation and creates no donor/native synchronization problem. #2422 uses native provenance and origin marginals directly. General native retained-result identity remains independent substrate work, not a Mistaber × AriGraph admission program.
**Next probe:** after the same-`Kb` semantics probe, require one owner key for canonical fact/program identity, populations/coordinates, relation map, methods/signatures, focus/scope, sealed frame + W generation, premises and Set/Bag selection/result semantics. Exercise exact hit plus changed premise/program/method/basis/frame/W refusal and changed-evidence recovery; include identity/checking costs.
**Kill:** semantically different invocations alias to an admitted result, or identity validation costs a full solve without a stronger reuse boundary.
**Promote:** exact replay reproduces all scalar/lineage projections and every authority change fails closed; selective invalidation waits on lawful retraction provenance.
**Last moved:** 2026-12-16
**Status:** SUPERSEDED (harvest scope: no retained donor result or cross-engine admission protocol; general native reuse remains independent)

### T-2026-12-15-4 — owner-backed external SoA Cube intake and registered joined-result landing
**Owner:** KIMI_CHAT_ID=1a24d7eb-71c2-8ae3-8000-09e4f8d18f59 (research only; implementation unclaimed)
**Fruit:** Heavy
**Source:** EXO-547/EXO-555 ownership seam; #2332/#2334; durable-rs#13; reconciliation §8.
**Evidence so far:** positional basis checks, bounded commutation and append restoration exist; Cube still copies host pairs, join correspondence is discarded before landing, and collision/repeat/dedup/aggregate policy is undeclared.
- 2026-12-16: not required by the semantic harvest. #2422 introduces no donor-owned SoA lanes, registered donor mutation or restoration contract. General owner-backed native intake and landing remain separate substrate work rather than a donor-preservation prerequisite.
**Next probe:** borrow external owner's SoA lanes without payload ownership/copy, retain pre-decode join correspondence through an admitted `MethodBinding`, land through registered destination `LaneAddr + row position` mutation, and restore in a fresh process. Test every collision policy and separate disables for owner basis, correspondence and landing.
**Kill:** ownership diverges silently, a collision resolves implicitly, or restoration loses order/multiplicity.
**Promote:** independent tuple oracle and restoration pass with measured copies/allocations and fail-closed ambiguity; no zero-copy claim beyond the witnessed path.
**Last moved:** 2026-12-16
**Status:** SUPERSEDED (harvest scope: no donor-owned SoA intake or donor landing; general native intake/landing remains independent)

### T-2026-10-23-1 — does a PaletteLut learned from data compose where ComposeTable does not?
**Owner:** CC:session_01G22yT6htkcdyXsihxxXdrg
**Fruit:** High-signal
**Source:** BREADCRUMBS trail T-CLOSURE; Linear EXO-129 (High-signal, Open end).
**Evidence so far:**
- 2026-10-23: P-S2 (#1726). `ComposeTable` is UNSTABLE in both worlds
  (agreement 0.025 / 0.043 at k=2), because the codebook is not closed
  under bind.
- 2026-10-23: EXO-129 probe (#1731, pre-registered in
  `entries/2026-10-23-exo129-learned-lut-preregistration.md`). The learned
  table reads 0.017 / 0.009 at k=2 in W1 / W2, worse than ComposeTable.
  Purity (≈ 0.47 there) ranks k=2 agreement across six settings
  (ρ = 0.935, but only three distinct points), and P^k magnitude fails. The
  next step moved to IDEAS 2026-10-23 "Lumpability as the closure check".
**Next probe:** pre-register, then build a synthetic world with a known true
transition map. Compare a `PaletteLut` filled from observed transitions
against `ComposeTable` and the exact chain at k = 1..6, in two unlike worlds.
**Kill:** the learned LUT also falls below 0.90 agreement at k=2 in both
worlds.
**Promote:** it holds ≥ 0.90 at k=2 in both worlds, and a disable run
(shuffled transitions) collapses it.
**Last moved:** 2026-10-23
**Status:** KILLED (#1731: the learned table falls below 0.90 at k=2 in both W1 and W2)
