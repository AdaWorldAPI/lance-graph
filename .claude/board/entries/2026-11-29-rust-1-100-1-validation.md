# Rust 1.100.1: toolchain leg measured alone

**Date:** 2026-11-29 · **Status:** MEASURED; bump not done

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
