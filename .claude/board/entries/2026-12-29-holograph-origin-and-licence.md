# holograph is our own implementation: Apache-2.0, not AGPL-3.0

**Date:** 2026-12-29 · **Status:** DECIDED (operator), text comparison run once.

**Question.** `crates/holograph` was the only AGPL-3.0 package in this repository. `lance-graph-cognitive` and `bgz-tensor` depend on it. Is the label right?

**Answer (operator).** No. The crate was reimagined from the algorithms, with no code generator, and has no RedisGraph source in it. It sat in a folder of a copy of the RedisGraph repository, and "transcoded into lance-graph via HoloGraph" in `.claude/SESSION_FALKORDB_CROSSCHECK.md` was misleading; that sentence is corrected.

**Use (operator: a transition, no longer used).** Two crates still listed it. `lance-graph-cognitive` had two bridge functions, `bitpacked_to_fingerprint` and `fingerprint_to_bitpacked`, that nothing called; they are removed. `bgz-tensor` had one test that checked holograph's own XOR; it now checks the crate's own `xor_bind`. No crate depends on holograph any more. The crate itself stays.

**Comparison.** RedisGraph `master` (archived, 4,111 text files) against the 45 Rust files here, both reduced to lower-case words:

- Lines of at least four words and 25 characters: 11,451 distinct lines here, none also in RedisGraph.
- Runs of nine words against RedisGraph's `src/`: 110,446 here, none shared.
- Control: a RedisGraph file planted as `.rs` is found.

**Limits.** This finds copied text. It does not find a translation from C to Rust with new names, and it cannot show what anyone had read. For that the record is the operator's statement.

**Also.** `lance-graph-{intake,dt64,mask-risc,quack,pg-row}` had no licence field. They now say Apache-2.0, like the repository. With this, no package in the workspace or its dependencies is AGPL-only.
