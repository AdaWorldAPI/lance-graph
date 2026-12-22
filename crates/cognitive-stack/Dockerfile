# syntax=docker/dockerfile:1
#
# Cognitive Compilation golden-image build.
# Compiles `cognitive-stack` — the Elixir-template crates (NEW stack) linked on
# top of every AdaWorldAPI fork (OLD stack): lance-graph + lance =7.0.0 +
# lancedb =0.30.0 + ndarray + ractor + (optional: surrealdb kv-lance, build with
# `--build-arg FEATURES=surrealdb`) +
# OGAR — into ONE binary. Purpose: PROVE the unified runtime compiles+links in a
# clean container (Railway/CI build validation); the binary prints the linked
# stack + the first-slice reflex template and exits. NO LLM is linked (the LLM is
# teacher-only, never in the reflex hot path).
#
# Build context = the lance-graph repo ROOT:
#   docker build -f crates/cognitive-stack/Dockerfile -t cognitive-stack .
#
# On Railway: set the service's Dockerfile path to
# `crates/cognitive-stack/Dockerfile` and the root directory to the repo root.
#
# AUTH: a Railway server has access to all private AdaWorldAPI repos by design;
# CARGO_NET_GIT_FETCH_WITH_CLI=true makes cargo use the system git (ambient creds).

# ndarray branch to clone: master, the default every other build and CI job uses.
ARG ADA_BRANCH=master

# ── builder ──────────────────────────────────────────────────────────────────
FROM rust:1.100.1-bookworm@sha256:ee8a3230f0354f37138a93947f3e75893448215e160623e125340aa2da114b1d AS builder
ARG ADA_BRANCH
ENV CARGO_NET_GIT_FETCH_WITH_CLI=true
# Native build deps for the closure: aws-lc-sys (C++), zstd/lz4 (C), and protoc
# (lance-encoding's build script REQUIRES protobuf-compiler — without it the
# build fails with "Could not find `protoc`").
RUN apt-get update && apt-get install -y --no-install-recommends \
        cmake clang protobuf-compiler pkg-config libssl-dev git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build
# The lance-graph repo (this build context). cognitive-stack path-deps the
# in-repo crates (lance-graph, the four template crates, lance-graph-ogar).
COPY . /build/lance-graph
# Production target. The repo's .cargo/config.toml defaults to `native`
# (tuned to the build host); production always runs on x86-64-v4, so the
# copied tree's config is replaced by config-v4.toml. That file only applies
# to x86_64 targets, so an arm64 build keeps its own aarch64 baseline (a
# global RUSTFLAGS would hand the aarch64 compiler an x86 CPU name).
RUN cp /build/lance-graph/.cargo/config-v4.toml /build/lance-graph/.cargo/config.toml

# lance-graph path-deps the ndarray fork as a SIBLING (`../../../ndarray`).
# Clone it next to the repo so that path resolves.
RUN git clone --depth 1 --branch "$ADA_BRANCH" \
        https://github.com/AdaWorldAPI/ndarray.git /build/ndarray

WORKDIR /build/lance-graph/crates/cognitive-stack
# `--target <host triple>` keeps the v4 flags on the binary only. Without it
# cargo also compiles build scripts and proc-macros for v4 and runs them
# here, so a build host without AVX-512 would die with SIGILL mid-build.
# With an explicit target they stay at the host baseline. The binaries then
# land under target/<triple>/ and are copied to the path the runtime stage
# reads.
ARG FEATURES=""
RUN T="$(rustc -vV | sed -n 's/^host: //p')" \
    && cargo build --release --target "$T" --features "$FEATURES" \
    && mkdir -p target/release \
    && cp "target/$T/release/cognitive-stack" target/release/

# ── runtime ──────────────────────────────────────────────────────────────────
FROM debian:bookworm-slim@sha256:8fc23199a66929a35c183c2592c022cd5a99f07fd512fc0e1b9cee4b7329fe2c
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY --from=builder /build/lance-graph/crates/cognitive-stack/target/release/cognitive-stack /usr/local/bin/cognitive-stack
ENTRYPOINT ["cognitive-stack"]
