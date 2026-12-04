# Float `TruthValue` is superseded as the carrier; two integer gaps named (2026-12-04)

**Status:** VERIFIED-IN-CODE for the carrier move. One of the two arithmetic
gaps is CLOSED here (integer `revision`, TEST-PINNED); the other is OPEN. The
rest of the change is the signpost the surface was missing.

## What was wrong

`lance-graph-planner/src/nars/truth.rs` still opened *"NARS Truth Values — the
data that lives on edges"* with `frequency: f32` / `confidence: f32` and no
supersession marker, and `lance_graph::reasoning` re-exported that type as the
curated consumer facade. The carrier had already moved to `CausalEdge64`'s F
and C bytes (`FREQ_SHIFT = 24`, `CONF_SHIFT = 32`, both `BYTE_MASK`), with
`lance-graph-thought-git` as the resolver over W lanes.

So the surface a consumer is told to read advertised the retired carrier. That
is not hypothetical: a private consumer's evidence-counting reasoning adapter
is built on `PremiseBundle` + `TruthValue` floats, and reaching them through
`lance_graph::reasoning` pulls `datafusion 55.3.0` into its graph, because the
facade lives in the engine crate where `datafusion` is a non-optional
dependency. `lance-graph-thought-git` + `causal-edge` carry no datafusion,
lance or arrow at all (`causal-edge` has zero dependencies), so the byte
surface is also the lean one.

## Where the integer arithmetic is

- deduction / induction / abduction: `causal_edge::isa::truth::code` — exact
  integer, measured over all 2^32 inputs (`examples/truth_exact_probe.rs`
  reports the off-by-one rows: 2,413 for deduction, 4,352 each for induction
  and abduction).
- revision (pooling): `causal_edge::isa::truth::code::revision` — added here,
  exact closed form. The pre-existing alternative,
  `causal_edge::tables::NarsTables::revise`, is a lookup that quantizes
  confidence into `c_levels` buckets and costs `(c_levels² + 1) × 128 KB`
  (32 MB at the 16-bucket maximum, and `c_levels = 1` "ignores confidence
  entirely" per its own doc). That cost is why the closed form was needed: a
  consumer pooling four premises across ten candidates cannot justify 32 MB,
  and 16 buckets coarsen the very confidence rise it is pooling for.
- expectation (ranking): `lance_graph_thought_git::resolve::expectation_key` —
  `c·(2f − 255)`, ordering exactly as `c·(f − ½)`.
- selection among rivals: `lance_graph_thought_git::resolve::decide` —
  certification (`Certification3::entails`, never code comparison), then
  expectation, then corroboration. Needs no `oracle` feature.

## Gap 1 — CLOSED here: integer `revision`

`causal_edge::isa::truth::code::revision(f1, c1, f2, c2) -> Option<(u8, u8)>`,
beside its three siblings and on the same `round_div` helper. Writing
`w_i = c_i/(255 − c_i)` over the common denominator `D = (255 − c1)(255 − c2)`
makes the denominator cancel out of the frequency:

```text
  A = c1(255 − c2)      B = c2(255 − c1)      D = (255 − c1)(255 − c2)
  f = (f1·A + f2·B) / (A + B)
  c = (A + B) / (A + B + D)
```

Both are integer ratios bounded by `255³`, so `u64` carries them exactly with
one rounding per output.

TEST-PINNED in `tests/ce64_truth_exact.rs` (6 tests, 14/14 in that file, 19
binaries green for the crate):

- **MEASURED — the `f32` revision is off by a code on 8,710 grid rows**,
  against 12 for deduction and 17 each for induction and abduction. Revision
  was by far the least accurate of the four in `f32`; the test asserts that
  count is non-zero so it cannot pass vacuously.
- **Defined where the `f32` form is not.** `truth::revision(1.0, 1.0, 0.0, 1.0)`
  measures as `Some((0.0, NaN))` — the frequency does not merely lose
  precision, it is LOST (0.0 for an `f1` of 1.0) — and both components pack as
  0. The integer form takes the limit: equal infinite weights, so the mean
  frequency and a saturated confidence. One side alone at `c = 255` needs no
  special case.
- **A quantization plateau, found by a failing test rather than assumed.** The
  first version of the rise test asserted `c_pooled > c` across the range and
  failed at `c = 254`. The true pooled value there is `255·508/509 = 254.499`,
  which rounds back onto its own code: a byte cannot express the gain.
  Measured ladder: 253 → 254, 254 → 254, 255 → 255. The rise is strict below
  the ceiling and never negative anywhere, both pinned. A consumer pooling
  already-near-certain evidence must expect a plateau, not read it as a defect.

The oracle in `tests/common/truth_law.rs` applies the DEFINITION through
generic rational arithmetic with no hand-cancellation. Any correct closed form
must agree with it algebraically, so that test checks the cancellation and the
rounding, not the law — the law is pinned by the hand-computed value and by the
cross-implementation comparison above.

## Gap 2 — still OPEN

`CausalEdge64::revision` (`edge.rs`) reaches its result through the `f32`
accessors at runtime, so the pooling method ON the byte carrier is still not
integer arithmetic, while its `execute`-reached siblings are. It can now route
through `code::revision`. That is a behaviour change on a shipped method —
8,710 grid rows would move — so it is its own measured step, not a drive-by.

Pooling and selection are **different operations** and a migration must not
substitute one for the other: `PremiseBundle::resolve()` pools independent
agreeing axes so confidence RISES, whereas `decide` picks a winner among
competing offers. A consumer that needs both needs `revise` *and* `decide`.

## What changed

1. `causal_edge::isa::truth::code::revision` plus its oracle and 6 tests
   (above). Additive: no existing function changed, so no existing caller
   moves.
2. Doc notes in the two places a consumer actually reads — the module header of
   `nars/truth.rs` and the header of `lance-graph/src/reasoning.rs`. Both name
   the byte carrier, the four integer entry points, the worked consumer
   (`tesseract-paperless/src/consistency.rs`), and the remaining gap.

The float paths keep working and every float function is untouched.

## Gate

`cargo test -p causal-edge` 19 binaries green, 0 failures; `cargo clippy -p
causal-edge --all-targets -- -D warnings` clean; `cargo fmt --manifest-path
crates/causal-edge/Cargo.toml -- --check` clean (the crate is path-depped, not
a workspace member, so `-p` does not reach it for fmt). `cargo check -p
lance-graph` green in 3m35s and `-p lance-graph-planner` in 1m15s, for the two
doc-note files.

## Addendum — `code::from_evidence`, the count→code entry point

Added in the same arc, for the capability shape that made the gap visible: a
consumer that counts evidence UNITS FOR and AGAINST a candidate. Such a path
computes `f = w⁺/w`, `c = w/(w + 1)` from two INTEGER counts and reaches `f32`
only because `TruthValue` demanded it — `w as f32`, `p as f32`, divide. The
float was pure accident.

`causal_edge::isa::truth::code::from_evidence(positive, negative)
-> Option<(u8, u8)>` is that map in codes, exact, `None` on an empty count
(an absent belief, never a fabricated weak one), horizon `k = 1` like the
rest of the module. It matters that it lives here rather than in the
consumer: its rounding has to be the one `revision` will later pool with.

MEASURED resolution limit, pinned: `c` rises by a whole code per unit only
while the count is small — strictly through `w = 17 → 18`, and from `w = 19`
some units do not move the byte (`w = 127` and `128` are both 253; 254, 255
and 256 are all 254). In real arithmetic `c < 1` for every finite `w`, but in
codes a large count rounds onto 255: `from_evidence(u32::MAX, 0)` is
`(255, 255)`. A consumer counting in the single digits — a handful of units
per candidate — is comfortably inside the strictly-rising region; one counting
in the dozens is not, and should know it.

Found by a failing test twice, not by inspection: the first version asserted a
strict rise to `w = 64` and that no finite count saturates. Both are true of
the real arithmetic and false of the bytes.
