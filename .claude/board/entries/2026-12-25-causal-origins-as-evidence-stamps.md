# D-CAUSE-NAL-0: the origins of a causal fold are valid evidence stamps

**Date:** 2026-12-25 · **Status:** TEST-PINNED (`crates/lance-graph-nal/tests/causal_origins.rs`, 7 tests). Tests and dev-dependencies only; `src/` of every crate is unchanged. Tests prediction 3 of `docs/research/2026-12-25-causal-holocube-synthesis.md`. Reported on EXO-489.

**Finding.** Stamp a conclusion with the bits of `Origins::any` and `lance-graph-nal` decides as a comparison of all derivations would. 4000 random pairs of small tables: 1059 refused, 602 pooled, 2339 with a conclusion missing, no disagreement. The reference walks every derivation and uses neither `Origins` nor a bit set.

**At full size.** A conclusion with 2^32 derivations weighs as one piece. Two of them that share one origin are refused; withdrawing that origin admits them; withdrawing another does not.

**`every` is the wrong stamp.** On the same pairs it let 306 through that share a source, and left 44 without provenance although their sources are known.

**No derivation is not an empty stamp.** `Origins::NONE` must seal nothing. Sealed, it would be refused as missing provenance.

**Limit: the refusal covers the whole conclusion.** 260 of the 1059 refused pairs also have derivations that share nothing. Choosing those is what `DerivationLedger::pooled` does in the planner; one stamp per conclusion cannot. Whether the two should agree is open.

**Not shown.** Truth values are given, not derived from the chain. At most 64 origins. The cause row is the test table of D-CAUSE-0, not `CausalEdge64`. No production code makes this link, and no CI job runs this crate's tests.

**Falsifiers.** Ten deliberate breaks, each red: two in the link, three in the cause table, five in `lance-graph-nal`.
