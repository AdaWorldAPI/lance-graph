# Rust 1.100.1: toolchain leg measured alone

**Date:** 2026-11-29 · **Status:** MEASURED; lint fixes landed in #2239; channel edit done (see the last section)

Method, as in the `rust-toolchain.toml` bump log: on unchanged pins, compare the error sets of
`clippy --workspace --all-targets --keep-going --message-format=short -D warnings` under 1.99.0 and
1.100.1.

| | 1.99.0 | 1.100.1 |
|---|---|---|
| crates checked | 618 | 614 |
| diagnostics | 40 | 43 |
| wall time | 359 s | 300 s |

- **New in 1.100.1:** 11 `needless_range_loop` sites in 9 files.
- **Four of them are in library targets** (`bgz-tensor`; `lance-graph-report`'s `exec.rs`), so those
  libraries fail under `-D warnings`. Their dependents are then not reached. That is why 4 fewer crates
  are checked, and why 8 baseline errors look "gone". One of those is a type error (`E0308`), which no
  toolchain change removes.
- **Every other failure is pre-existing on 1.99.0.**

Probed stable on 1.100.1 and unstable on 1.99.0: the `!` type, `std::mem::DropGuard`,
`allocator_api` (`Vec::new_in`, `Global::allocate`) and `Vec::from_fn`. Adopting any of them also
raises `rust-version`, which is pinned to 1.99 in 154 `Cargo.toml` files.

Next, following the log's method: land the 11 lint fixes on their own, clean on both toolchains, then
make the channel edit alone.

Verus pins 1.100.0. Charon pins `nightly-2026-09-17`. Both stay on their own pins.

## Lint fixes (2026-11-29, second pass)

Running the one lint alone (`-A clippy::all -W clippy::needless_range_loop`, so other failing crates
no longer hide it) finds **18** sites new in 1.100.1, not 11: the first count stopped at the crates
that failed for other reasons. Baseline on 1.99.0: 2 sites in `moore_nars16_probe.rs` and 1 in
`surreal_container`, all pre-existing and unchanged.

All 18 rewritten as iterator loops (`iter().enumerate().take(n)`, `iter_mut()`); one keeps its bounds
check with `[..12]` (`verb_table.rs`). After the fix the same command reports the identical three
baseline sites on **both** 1.99.0 and 1.100.1. Tests of every touched crate pass on 1.100.1.
`pearl_ladder_probe` (E0308) fails on both toolchains, as before; not touched.

Behaviour note: `adaptive_codec.rs` now stops at `tree.reordered.len()` where the indexed loop would
have panicked on a shorter `reordered`; for the sizes it is built with they are equal.

Next: the channel edit alone, with its bump-log line.

## Channel edit (2026-11-29)

Done as its own change after #2239/#2240 merged: the root `rust-toolchain.toml`, the three toolchain
files that follow it (`crates/bge-m3`, `crates/reader-lm`, `python`) and the five workflows pinning
`dtolnay/rust-toolchain@1.99.0` move to 1.100.1, with a bump-log line. Channel only:
`rust-version` stays 1.99.0 (no 1.100-only API is used), as in the 1.98.1 → 1.99.0 bump. The two
`.claude/probes/*` toolchains stay on their own pins.
