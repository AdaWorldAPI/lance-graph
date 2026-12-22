# Contributing

## Setup

lance-graph path-depends on two sibling repositories. Check all three out side by side:

```sh
git clone https://github.com/AdaWorldAPI/lance-graph
git clone https://github.com/AdaWorldAPI/ndarray
git clone https://github.com/AdaWorldAPI/OGAR
```

The toolchain is pinned in `rust-toolchain.toml`. `protoc` is required.

## Before opening a pull request

Run the checks for the crates you changed, for example:

```sh
cargo fmt --manifest-path crates/lance-graph/Cargo.toml -- --check
cargo clippy --manifest-path crates/lance-graph-contract/Cargo.toml --lib --tests -- -D warnings
cargo test --manifest-path crates/lance-graph/Cargo.toml
```

Python bindings: see [`python/DEVELOPMENT.md`](python/DEVELOPMENT.md).

Optional local hooks: `pre-commit install`.

## Pull requests

- Keep one topic per pull request and explain why the change is needed.
- Add or update tests with every behaviour change.
- Follow the repository rules in [`CLAUDE.md`](CLAUDE.md).

Security problems go through [`SECURITY.md`](SECURITY.md), not public issues.
