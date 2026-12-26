# D-CAUSE-3: from known mistakes to the sources that explain them

**Date:** 2026-12-26 · **Status:** TEST-PINNED (`crates/lance-graph-xlog/tests/causal_diagnosis.rs`, 6 tests). Tests only: `src/` of every crate is unchanged. Section 11 of `docs/research/2026-12-25-causal-holocube-synthesis.md`. Claimed on EXO-489.

**Question.** Some conclusions are known to be wrong, others are trusted. Which sources, taken out, make every wrong one fall and leave every trusted one standing?

**Finding.** The table of resident edges is read once, for the sources of each link. Everything after that runs on those sets; nothing is withdrawn.

- **One source to blame:** the sources every derivation of all wrong conclusions needs, minus those a trusted conclusion needs. One fold per conclusion, no trial. For a conclusion with 2^32 derivations, two trusted parts of the chain narrow 32 suspects to 1.
- **Several sources together:** ask the fold for one derivation that still stands and branch on its sources. This finds exactly the smallest sets that trying all subsets finds (2,000 random tables).
- **What falls with a suspect** is known before it is withdrawn, and equals what `pearl::dehydrate` lowers afterwards. `DerivationLedger` confirms every repair.

**How good is the first pick?** Random tables with one or two bad sources:

| reported | repairs listed | first pick right | blaming the most used source |
|---|---|---|---|
| 1 wrong | 3.40 | 50% | 37% |
| 1 wrong, 3 trusted | 1.84 | 73% | 37% |
| everything | 1.63 | 77% | 61% |

The bad sources are always in the list. Trusted conclusions help more than any ordering does.

**Damage is no guide.** "Prefer the suspect that breaks least" sounds right and is not: with three trusted conclusions it is worse than an arbitrary pick (69% against 73%), and preferring the most damage is better (77%). With no trusted conclusion it is the other way round.

**Limits**

- The search says what *explains* the mistake, not what is true.
- Blame falls on whole sources. A source that carries a trusted and a wrong conclusion is not named; the answer is then empty.
- Only conclusions that stand and should not. A missing conclusion is another question.
- The number of sets to try grows exponentially with the size of the repair, so the caller sets a maximum. An empty answer below that maximum does not prove that no repair exists.
- One table shape (a chain of diamonds), at most 64 sources, one random generator for the percentages.

**Prior art.** Minimal hitting sets over conflicts are classical model-based diagnosis (Reiter; de Kleer's ATMS, parked in `2026-12-04-coresearch-predictive-branching.md`). New here is only that the conflicts come out of the fold, one at a time, instead of a stored list.

**Falsifiers.** Eleven deliberate breaks, each red, one of them in the shipped `dehydrate`. One was green at first (a step said to fall that never stood) and got its own assertion.
