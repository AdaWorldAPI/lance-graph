# D-CAUSE-2: the origins of a propagation fold are the evidence stamp, if the right set is taken

**Date:** 2026-12-25 · **Status:** TEST-PINNED (`crates/lance-graph-xlog/tests/causal_evidence.rs`, 4 tests). Tests only: `src/` of every crate is unchanged. Section 10 of `docs/research/2026-12-25-causal-holocube-synthesis.md`; tests prediction 3 there.

**Finding.** The fold already computes which sources a conclusion rests on. Given to `lance-graph-nal` as the stamp, the sources of *some* derivation reproduce an independent definition of shared evidence (withdraw a source, walk the derivations again) in 5,000 of 5,000 random cases, both ways: pooled and refused.

**The near miss.** The sources *every* derivation needs look like the stricter choice and are wrong: 342 dependent sets were pooled. Taking all resident sources is safe but refused 19 independent sets, because a cause that leads nowhere is not evidence.

**Echo.** Two independent sources double the weight. The same source reported twice counts once, or is refused when the truths differ. The number of derivations, 1 or 2^32, carries no weight.

**Open.** Nothing in production derives a stamp from a fold. The lab set holds 64 sources. Truth values were given, not derived.

**Falsifiers.** Eight deliberate breaks, each red, four of them in the shipped `Beliefs::seal_evidence`.
