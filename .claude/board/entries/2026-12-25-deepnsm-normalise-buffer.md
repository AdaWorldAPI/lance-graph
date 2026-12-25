# D-DEEPNSM-BUF-0: a corpus loop reuses one word buffer

**Date:** 2026-12-25 · **Status:** MEASURED, TEST-PINNED · **Claim:** EXO-489 (CC-018 section 6, text buffer only) · **Report:** EXO-654, CC-019

`lexicon::normalise` built two `String`s per token: one for the letters, one for the lower case. `normalise_into(tok, &mut buf)` writes the same word into a buffer the caller keeps and lends it back. `normalise` delegates to it, so there is one rule. `examples/toc_hydrate.rs` uses the buffer. `examples/bible_wave.rs` keeps each word, so it still needs an owned `String` and stays on `normalise`.

## Measured

The KJV through eleven stages, from verse split to CE64 edges: 771,176 tokens, 57,325 triplets. Scratch harness, one machine, three runs of three passes.

| | allocations, whole chain | allocations, words to readings |
|---|---:|---:|
| before | 11,056,827 | 1,733,997 |
| `normalise` builds one `String` | 10,268,318 | 943,988 |
| reused buffer | 9,447,213 | 122,883 |

- Every count the harness prints is the same before and after: tokens, code checksum, triplets, pronoun bindings, grounded events, beliefs, wire report.
- 14.6 % fewer allocations over the whole chain, 93 % in the one stage. The stage figure does not carry over to the chain.
- No speed claim. The runs differ among themselves by more than the change (fastest pass 1,411,779 µs and 1,371,656 µs; cold corpus cost, reported, not gates).
- Peak memory is unchanged (about 48,000 kB).

## Tests

`a_reused_buffer_reads_like_a_fresh_one` compares both functions with the rule spelled a second way, over accepted and refused tokens. `a_reused_buffer_does_not_grow_per_token` pins that the buffer does not move once it holds the longest word. Without the `clear`, both are red.

## Open

`wire` allocates 6,297,959 times in this chain and parses each verse again. That is a separate slice and is not claimed here.
