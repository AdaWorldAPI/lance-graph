## 2026-08-19 — E-REPLAY-IS-CANONICAL-COMPACTION-IS-ECONOMICS-1

**Status:** RULING `[operator]` (STORNO of pass-1 consolidation framing).

**STORNO'd:** the RP-SEAL consolidation's framing that physical-layout
work gates the cognitive/meta arc. Compaction is NOT required for the
target architecture. The D2 defect, restated narrower and more serious:
**PHYSICAL ITERATION ORDER MUST NOT DEFINE SEMANTIC REPLAY ORDER.** Fix
by canonical replay coordinates/order — never by physical reordering or
compaction. Separately: permanent temporal replay requires a
retention/tombstone policy under which historical knowledge states
remain reconstructible indefinitely.

**The desired model (verbatim):** physical placement may remain
arbitrary · physical fragmentation may remain arbitrary · tombstoned
state remains historically addressable · semantic replay order is
canonical · current visibility is a projection · historical visibility
is a QueryReference projection. Compaction, if ever enabled, is only
optional storage economics — neither semantic repair nor a prerequisite
for cognition.

**Applied:** consolidation doc §0 (`docs/lotus/RP-SEAL-CONSOLIDATION-
PASS1.md`) with ⊘-marked in-place corrections; Tier 1 reordered
(canonical coordinates №1, retention/tombstone №2, QueryReference
projection fixes №3); all layout/compaction items reclassified optional
economics; F-NOCOMPACT promoted from soak test to the default operating
description. Corrects the gating framing in
`E-RP-SEAL-PASS1-THE-MAXIM-WORKED-1` (its findings stand; their
consequence inverts — M2/M12 are reasons compaction stays off).

⊘ 2026-11-28 (operator): **there is no compaction.** Where this text says compaction is "optional storage economics" or might "ever be enabled", read: it is never done. Sealed versions stay as written, so replay stays implicit deterministic computation from any version.

⊘ 2026-12-02 (operator, EXO-511; spec `.claude/plans/exo511-compaction-middle-ground-v1.md` §7). **Struck:** the 2026-11-28 note's "there is no compaction … never done" and the F-NOCOMPACT default-operating framing. Compaction now runs only above an extreme-overhead ceiling. It runs as a partial compaction of fragments older than 7 days, done by the sole writer between cycles. **Survives unchanged:**
- compaction is only storage economics, never semantic repair or a prerequisite for cognition (EXO-511 is exactly an economics trigger);
- tombstoned state stays historically addressable;
- historical visibility is a QueryReference projection;
- sealed versions stay as written;
- replay works from any version: every version is kept (no cleanup) and stays a valid horizon.

**Narrowed, not dropped:** "physical iteration order must not define semantic replay order". The stored write order (`stream_position`, fixed before the single append) is the canonical coordinate. `recover_and_apply`'s `(cycle, stream_position)` sort stays the restart oracle. A compaction is admitted only when it preserves that order: a contiguous prefix of an unindexed dataset, re-probed at every lance bump.
