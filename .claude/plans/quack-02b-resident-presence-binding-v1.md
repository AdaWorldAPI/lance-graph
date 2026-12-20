# QUACK-02b — Resident Presence, L1 Economics and the Executable Meaning of Bits
**D-ids:** D-QUACK-02B-0 (physical execution census), D-QUACK-02B-1
(amortization across immutable versions), D-QUACK-02B-2 (production-vs-lab
gap and the per-word zero-skip proposal); continues D-QUACK-02-L1-0.


**Status:** RESEARCH REPORT v1.1, measured 2026-12-20. Continues QUACK-01
(PR #2447), QUACK-02 (PR #2448) and the L1 working-set investigation
(PR #2449, revised v1.1 per Ada's review — the corrections land in that
branch; this report cites the corrected numbers). v1.1: Codex review on
#2450 addressed — the gap is measured against the IDENTICAL workload and
the arm loop runs every arm every round with per-arm sample indexing.

**Pins.** lance-graph base `d4017f0` + QUACK chain through `cbb8470`;
ndarray `0a24b1f`; DuckDB 2.0.1 (`STANDARD_VECTOR_SIZE = 2048`,
`src/include/duckdb/common/vector_size.hpp:16-20`). No production API
changed; no new owner, store, evaluator or selection type. New surface:
`examples/binding_gap.rs`, `tests/prepared.rs` (5 tests; 38/38 lab tests
green, clippy/fmt clean).

**Measurement discipline (standing, from Ada's review):** serialized
`lfence;rdtsc` / `rdtscp;lfence` TSC ticks (NOT core cycles), interleaved
arm order with per-arm sample indexing, p10/p50/p90, black_box on inputs
and outputs, 401 rounds per arm, AMD EPYC (L1d 48 KiB/core), Rust 1.100.1
`--release`. No PMU in the sandbox — cache-residency readings are
byte-ledger hypotheses; CC counter verification requested (§H).

---

## A. Physical execution census — what survives into the hot loop

Traced production path for the QUACK workload (guarded degree count:
`live ∧ (y == v)`, `GroupReduce Count` over x, 2,048 rows, 256 coords):

| stage | where | resolved when | per-query cost if repeated |
|---|---|---|---|
| intake map | `MapTable::advance` + `LocalMap::prepare` | once per source version | 260,505 ticks (measured — timed span is advance+prepare ONLY; `Cube::new` — lanes + presence — and `table.seal()` run outside this timer, one-time, not reported) |
| class register + route | `BindStore::register` / `route` | once per class | 4,883 ticks (measured, once) |
| lane binding (admission) | `bind_lanes` (lane.rs:294): store identity, frame check, route lookup, arity+rev check, ONE `u128` basis compare (lane.rs:279,352), one `lane_of` per field, `admit_lane` per field | SAFE to hold per (class, rev, frame, scope); recurs only if the consumer re-binds | 968 ticks per call (measured) |
| lowering | quack `lower()` → `Program` | once per query SHAPE | 315 ticks (measured) |
| recognition | `Program::lowering()` inside `compile()` | once per program (`CompiledProgram::new`) | part of prepare: 540 ticks total |
| scratch | `Scratch::for_program` (alloc + zero) / `Scratch::over_for_program` (carve a kept arena, zero the touched prefix) | once per consumer | 90 ticks alloc; ~0 carve |
| validation | `validate` per `execute_*` call | per call (checks against THIS call's planes/out) | part of the 720 |
| execution | tiled loop: per tile per op one `match` dispatch to an ndarray facade kernel; the predicate writes ONE scratch slot (tile-wide mask words); the terminal re-reads that slot and bit-scatters counts | per call | 720 ticks total per query (measured) |

**What survives compilation into the per-row loop:** the op `match`
dispatch per tile, one mask-word store + reload per tile (the scratch
slot), and a scalar per-set-bit scatter in `masked_group_count_u32`.
**What does NOT survive:** no property names, no string or IRI decoding
(fields are positions since #2332), no re-binding (when the binding is
held), no re-lowering (when the program is prepared), no general
expression interpreter (the Program is a flat op list).

Measured arms over the identical workload (`binding_gap` [1], 401 samples
per arm — every arm runs in every round with the starting arm rotated, and
the changed-operand arm derives its operand from its own sample index;
Codex review corrections), p50:

| arm | p50 ticks | what it pays |
|---|---|---|
| oneshot (lower + alloc + execute) | 1,058 | everything, every query |
| prepared (`execute_compiled`, kept arena) | 720 | validate + tiled execution only |
| changed predicate operand (re-lower) | 1,080 | the shape changed → full reprepare |
| changed presence (same plan, other plane) | 742 | NOTHING extra — presence is data, not program |
| planes-only membership count | 135 | the per-query floor: validate + tile loop + popcount |
| fused group-count, per-row scalar (SAME workload) | 2,025 | one branchy pass, no mask store |
| fused group-count, set-bit scan (SAME workload) | 765 | live-row bit-scan — visits set bits only |
| degrees pair (DIFFERENT workload — two unguarded sinks) | 2,678 | never cited for the gap |

The brief's five "without" items, answered against the prepared arm: no
position vector ✓; no per-query allocation ✓ (arena carved); the predicate
result IS written to a scratch slot and re-read by the terminal ✗ (one
tile-wide slot, the only survivor); no second source pass ✓ (one pass per
tile: pred kernel then terminal); no name decoding ✓; no repeated binding
✓ (if held); no expression-interpreter traversal beyond the flat `match` ✓.

## B. Corrected laboratory comparison

Delivered in #2449 v1.1 (report `quack-02-l1-selection-working-set-v1.md`):
six arms (pos fresh/reused/prepared, mask fresh/borrowed, fused),
equivalent-terminal DuckDB comparison with EXPLAIN plans, corrected
working-set arithmetic (anchor resident state 4,352 B), serialized
interleaved timing with distributions. Key corrected numbers cited there:
fused 292 ticks flat (n = 2,048); construction toll of any fresh
intermediate 1.3k–4.4k ticks per query; borrowed resident presence pays
zero construction and wins below ≈ 1/8 density; fused wins above.

## C. Amortization model (brief §7), measured

`C_total = C_intake + C_seal + C_bind + C_prepare + Σ C_execute,q + C_maint`

Identical queries over the unchanged sealed source (`binding_gap` [3]):

| Q | oneshot total | prepared total | prepared /query |
|---|---|---|---|
| 1 | 1,823 | 1,395 | 1,395 |
| 10 | 11,183 | 7,582 | 758 |
| 100 | 102,083 | 70,155 | 702 |
| 1,000 | 1,011,510 | 711,270 | 711 |
| 10,000 | 10,383,953 | 7,076,137 | 708 |

- Genuinely paid once: intake map (260,505 timed ticks — `advance` +
  `prepare` only; `Cube::new` and `seal` run outside that timer),
  register+route (4.9k, per class), prepare (540, per query shape).
- Silently recurring in the oneshot arm: lower (315), scratch alloc (90),
  recognition — ~32 % of steady-state per-query cost.
- Silently recurring if the consumer re-binds per query: 968 ticks —
  **more than the prepared query itself (720)**. Holding the
  `LaneBinding` across queries of one version is the single largest
  per-query saving measured in this bird.
- Changing PRESENCE costs nothing at the plan layer: same prepared program,
  same binding (frame unchanged), execute against the new plane — 742
  ticks, asserted identical to a fresh one-shot over that
  plane (`changed_presence_needs_no_reprepare`).
- Changing a predicate OPERAND is a new shape: re-lower + recompile (1,080
  total). A parameter slot for constants would move operand changes into
  the free class — recorded as a fruit (§G), not built.
- Historical replay: prepared program over a snapshot plane answers the
  old world byte-identically, zero reprepare
  (`historical_replay_answers_the_old_world`, with a targeted
  anti-vacuity mutation). Replayable immutability's advantage beyond
  selection storage: the admitted interpretation (binding + compiled plan)
  is itself reusable against every sealed version it was admitted under.
- Sparse (1/64) vs dense (1/1) presence through the same prepared program:
  720 vs 742 ticks — **identical**. The tiled executor visits every word
  of every tile; there is no live-row iteration today. The quantified
  fruit through the lab's set-bit-scan loop: 135 ticks at 1/64 live
  (the loop visits only the 32 live rows — 5.3× less) and 3,037 at 1/1
  (all rows visited; the production prepared path answers the same all-live
  query in ~742, so the per-row loop is 4× WORSE at dense — per-word
  gating is the honest shape, never per-query).
- Two aggregates sharing one guard: 2 programs → the guard is re-derived
  into each program's own scratch slot; the pair costs 2× (1,395).
  Sharing one derived guard across terminals is not expressible today
  (fruit, §G).

## D. Production-versus-laboratory gap — CORRECTED (Codex review)

v1.0's "2.3× gap" compared different computations (a sum/count fold
against a guarded group-scatter) and is withdrawn. The corrected
comparison uses `l1::group_count_fused` — the SAME guard
(`live ∧ (y == v)`), the SAME terminal (counts into the x-sink), asserted
against the same oracle (`fused_equivalents_match_the_oracle_across_operands_and_planes`):

| implementation of the identical workload | p50 ticks |
|---|---|
| production prepared (`execute_compiled`, tiled) | 720 |
| fused, per-row scalar | 2,025 |
| fused, set-bit scan (live-row iteration) | 765 |

**There is no gap favoring a naive fused kernel — the production path is
2.8× FASTER than the per-row scalar fold at this workload** (the main
comparison plane is ≈25 % live — u32-widened words, upper halves zero —
× 0.4 % predicate selectivity), because `eq_u32_to_mask` vectorizes the
predicate 16-wide and the terminal's bit-scan touches only selected rows.
And the production path is already AT the level of the best equivalent
fused form (720 vs 765 for the set-bit-scan variant on the same plane).

The remaining measured headroom is not fusion but SPARSITY: at 1/64 live,
the set-bit-scan loop answers in 135 ticks where the tiled production
executor pays 720 (it visits every row — sparse ≡ dense there, §C). At
dense (all-live) presence the same loop costs 3,037 vs the production
prepared path's ~742 — per-row iteration overhead dominates when nothing
is skipped. (The earlier "loses to the scalar fold (3,037 vs 2,025)"
compared planes — the scalar figure was measured on the ≈25 % plane, not
the all-live one — and is withdrawn per the #2450 review.)

Revised conclusion: the production path realizes the fusion advantage for
this workload TODAY; the one quantified missing capability is live-row
(set-bit) iteration in the tiled executor (5.3× measured at 1/64 live via
the set-bit path; the per-word zero gate needs the clustered-presence
fixture follow-up; the loop loses at dense, so any gate must be per-word,
never per-query).

## E. Executable witness

`tests/prepared.rs` (5 tests): prepared ≡ one-shot ≡ scalar oracle across
operands; both fused equivalents match the oracle across operands and planes; changed presence needs no reprepare; historical replay answers
the old world (anti-vacuity: a targeted presence flip changes the answer);
prepared programs survive arena growth and reuse
(`Scratch::over`'s untouched-excess contract). All over the production
primitives `lower` / `CompiledProgram` / `execute_compiled` /
`Scratch::over_for_program` — no new machinery.

## F. Minimal production proposal (NOT implemented — research first)

REVISED after the corrected gap measurement (§D): the fused-GroupReduce
lowering's expected gain at moderate density is small (production 720 ≈
equivalent fused 765). The measured headroom is sparsity, not fusion:

**Proposal: live-row (set-bit) iteration with a per-word zero gate in the
tiled executor.** The production tiled loop visits every row of every
tile. The lab loop visits only set bits and skips empty words — measured
at 1/64 live: 135 ticks vs production's 720 (5.3×). ATTRIBUTION (CodeRabbit
review on #2450): the 1/64 fixture sets exactly one bit per word, so it
contains no empty words — the measured gain is the SET-BIT PATH; the zero
gate fires only on clustered presence and is NOT yet isolated. A
clustered-presence fixture at equal density (empty words present, same
executor, gate on/off) is filed as the follow-up that earns the zero-gate
claim. Density-honest either way: at all-live the loop loses (3,037 vs
~742), so the gate must be per-word, never per-query.

The fused-GroupReduce lowering (predicate bitmask in registers, no scratch
slot) remains recorded as a smaller, independent fruit; its benefit is
bounded by the 135-tick validate floor and the shared scatter cost.
A parameter slot for predicate constants (so an operand change is not a
new shape) is a third, independent, small change.

## G. Research fruits (recorded, not built)

- **Multiplicity geometry (§8):** the tiled executor has no live-row
  (set-bit) iteration or empty-word gating (sparse ≡ dense, measured).
  Set-bit iteration behind a per-word zero gate in the tiled loop would
  move the production path toward the consume-only sparse economics of
  the lab — 5.3× measured on uniform 1/64 (set-bit path; the zero gate
  needs the clustered fixture follow-up). `|Ω_P| ≤ ∏|P_i|` remains
  implicit — no Cartesian materialization anywhere in the cube path.
- **Shared guards:** one derived guard mask feeding several terminals is
  not expressible across `Program`s today; a "prepared guard" operand
  would let N aggregates share it (2× duplication measured).
- **Binding (§12):** resolved once per class (register+route), once per
  version (frame check, intake map), once per shape (lower+compile), per
  call (admission: u128 basis compare + per-field address admit — O(fields),
  nothing per-row). Per-tile: nothing semantic. After append-only class
  expansion: bindings hold `RouteAt{version}`; `current_route` re-checks
  the route at bind time, `SchemaRev` mismatch refuses — validity survives
  by construction. A durable/persistent BindStore (replayable admission)
  is the ThoughtGit-direction fruit.
- **Presence as executable state (§9):** the equivalents of
  `(state & care) == pattern` exist and compose: `Filter::Plane` gates any
  predicate (`under`), `Filter::present_in_record` reads a presence BIT
  from inside a 512-byte SoA record (quack lib.rs:441,
  `Cmp::MatchFacet16Strided` lib.rs:278), `WideFieldMask` selects field
  positions at bind. One loaded physical state already supports membership
  selection, predicate matching and aggregation admission in one pass.
  Eligibility is not authority: `bind_lanes` admission (scope, selection
  space, frame) remains the authority gate; nothing here grants mutation.
- **CausalEdge64 (§10):** from source (crates/causal-edge): ONE atomic u64
  carrying SPO palette indices, NARS (f,c), Pearl 3-bit causal mask,
  orientation, inference type, plasticity, temporal index. Classification:
  today it is interpretation (1) — an independently stored cognitive
  relationship (palette-referenced, not a mirror of any SoA row). It is
  not (2) a descriptor of a SoA identity and not (3) a hot-path projection
  of a 512 B row; (4) "multiple admitted 64-bit interpretations over the
  same resident state" is exactly the basis/LUT pattern and is the
  supported direction. Authoritative vs derivable bits: the palette
  indices and temporal index are authoritative (not reconstructible from
  law lanes); NARS values are evidential state; nothing may be discarded
  without changing semantics. No cognitive representation changed; EPI5,
  certification and truth authority untouched.
- **LUT9 (§11):** presence is derivable from the encoding ((P|M)≠0;
  QUACK-01 absence.rs) — zero validity-plane traffic for Codec9 lanes. A
  256-entry LUT is 256 B: the recovered SV capacity (8,192 B) hosts both
  degree sinks (4,096 B) + plane (256 B) + a LUT9 table with 3.5 KiB
  spare. No claim that 9-bit packing is optimal; logical width (9 bits)
  vs SIMD width (16/32 lanes) is the substrate investigations' domain —
  not duplicated here.
- **DuckDB/PostgreSQL (§13):** already represented: filter, count/sum/min/
  max, grouped counts, set-bag ops (lab `bag`), semijoin via IN-guard,
  K3 NULL via validity planes. Physically unnecessary under admission: the
  SelectionVector for membership (measured). Missing/BLOCKED: order
  witnesses (no permutation carrier), general expression trees, strings,
  transactions. PostgreSQL-compatible semantics preserved: K3, bag
  multiplicity, versioned replay. SQL frontend/wire protocol: out of scope.
- **State as ISA (§15):** the transferable discoveries are exactly this
  bird's measurements: presence exists before the query; binding is format
  agreement (the BF16/FP16 analogy holds physically — one u128 basis
  compare replaces schema parsing); versioned immutability makes the
  admitted interpretation itself replayable. `Enabled_t = Presence_t ∧
  Conditions_t ∧ Authority_t` maps to `live plane ∧ guard ∧ admission`,
  and `Δ = Execute(Enabled, S)` to the terminal fold. Concurrency,
  conflict resolution, side effects, fairness, progress, deterministic
  replay: explicitly out of scope, preserved for subsequent birds.

## H. A2A handoff and exclusions

Handoff posted on EXO-489: pins, the census table, amortization numbers,
the CORRECTED gap measurement (production at par with the equivalent fused form; sparsity headroom 5.3× via the set-bit path), the revised F proposal, negative results (no live-row iteration in the tiled executor; guard duplication; re-bind > prepared query).

Exclusions: no PMU (byte-ledger hypotheses only; CC counter verification
requested for `binding_gap` + `l1_selection` arms with perf stat);
single-threaded; one host; no production integration claimed — the
witness is laboratory verification over production primitives, and F is a
proposal awaiting owner authorization. The changed-operand arm's
re-lowered constant is baked into the program text; no dynamic dispatch
measured beyond it. Working-branch + PR procedure preserved; not merged.
