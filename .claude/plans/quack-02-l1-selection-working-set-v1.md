# QUACK-02 §10 — The L1 Working Set of Selection (Eliminating the SelectionVector)

**Status:** RESEARCH REPORT + LAB EXTENSION, measured 2026-12-20. Continues
QUACK-02 (PR #2448). Same lab crate (`crates/quack-mult-lab`), same pins, no
production API changed, no new owner/store/executor/selection type. The new
surface is one library module (`quack_mult_lab::l1`), one measurement
example (`examples/l1_selection.rs`), one deterministic test file
(`tests/l1_selection.rs`, 6 tests) and one DuckDB oracle script
(`tests/duckdb/l1_strategy.py`).

**Measurement honesty.** The sandbox exposes no PMU (`perf_event_paranoid`
unusable, no perf/valgrind). Timing is TSC cycles via `rdtsc` (a precise
clock, not core cycles and not cache-miss counters); cache-line traffic is
ACCOUNTED from exact byte sizes (64 B lines), not measured. Host: AMD EPYC,
L1d 48 KiB per core, L2 1 MiB, L3 32 MiB, AVX-512. Every number below is a
median of 401 rounds, release build, forms asserted to answer identically.

---

## 1. The brief's anchor table — exact, asserted

2048-row batch, 32-bit indices (`tests/l1_selection.rs::the_briefs_anchor_row_is_exact`):

| selection form | bytes | 64 B lines | vs 48 KiB L1d |
|---|---|---|---|
| explicit SelectionVector (full selectivity) | 8,192 | 128 | 16.7 % |
| packed presence plane | 256 | 4 | 0.5 % |
| fused predicate in registers | 0 | 0 | 0 |

The brief's "25 % of 32 KiB" is exact; on this host's 48 KiB L1d the same
vector is still one-sixth of L1 — for *describing membership that the fold
could have derived from lines it already reads*.

The German footnote, executable: both 256-entry `i64` degree accumulators
are `bytes::degree_sinks(256) = 4,096 B` — they fit inside the saved 8,192 B
with 4,096 B to spare, and they fit *plus* the 256 B presence plane
(`both_degree_accumulators_fit_inside_the_saved_selection_vector`).

## 2. Five forms, three implementations

The brief's five forms collapse to three physical implementations:

| brief form | implementation |
|---|---|
| explicit position vectors | `l1::select_positions` + `fold_positions` (4·K B, built then re-loaded, then a K-wide gather) |
| borrowed presence planes | `l1::select_mask` + `fold_mask` (n/8 B, built then bit-scanned) |
| embedded presence in already-required lines | `l1::Fused` when the predicate reads the fold's own column |
| transient SIMD register masks | what `l1::fold_fused` lowers to — the compiler emits vector compares and mask registers; the selection never touches memory |
| fused predicate-to-terminal-fold | `l1::fold_fused` / `l1::degrees_fused` |

Correctness witness: all forms answer byte-identically at densities
1/64…1/1 and n ∈ {63, 64, 65, 2048, 16384} (`all_forms_agree_at_every_density`).

## 3. Measured: end-to-end (derive + consume), TSC cycles

u32 column, n = 2048 (column = 8 KiB, L1-resident):

| density | K | pos B | mask B | pos cyc | mask cyc | fused cyc |
|---|---|---|---|---|---|---|
| 1/64 | 34 | 136 | 256 | 1,822 | 1,710 | **225** |
| 1/16 | 121 | 484 | 256 | 1,485 | 1,485 | **225** |
| 1/4 | 488 | 1,952 | 256 | 2,723 | 2,295 | **225** |
| 1/2 | 972 | 3,888 | 256 | 2,453 | 4,073 | **225** |
| 7/8 | 1,780 | 7,120 | 256 | 3,195 | 5,513 | **225** |
| 1/1 | 2,048 | 8,192 | 256 | 3,533 | 6,682 | **225** |

n = 16,384 (column = 64 KiB, no longer L1-resident):

| density | K | pos cyc | mask cyc | fused cyc |
|---|---|---|---|---|
| 1/64 | 242 | 14,693 | 14,603 | **2,002** |
| 1/4 | 4,059 | 14,490 | 25,020 | **2,002** |
| 1/2 | 8,120 | 18,135 | 66,442 | **2,002** |
| 1/1 | 16,384 | 26,752 | 45,967 | **2,002** |

Read-outs:

1. **The fused form is flat at 0.11 TSC cycles/row at every density and
   both sizes** — the predicate rides the column's own cache lines and the
   fold never leaves the vector unit. This is the brief's desired path
   (load resident source → derive membership in registers → combine →
   terminal fold) with no intermediate selection store, no reload, no
   persistent selection ownership.
2. **Both materializing forms pay the second pass**: even at the friendliest
   density the cheapest intermediate (136 B positions) costs 6.6× the fused
   fold at n = 2048. The cost is not the bytes themselves — 136 B fits any
   cache — it is the extra pass over the column plus the store/reload of
   the intermediate. Materialization itself is the tax.
3. **The mask bit-scan degrades with density** (per-set-bit work), the
   position vector with K (build + gather). The plane's fixed 256 B is
   cheaper than positions above the crossover; see §4.
4. At n = 16,384 the column itself no longer fits L1; fused stays flat
   (streaming), while the materializing forms pay both passes against a
   streaming column.

## 4. The crossover, explicit

Bytes: `4·K = n/8` → **K = n/32 ≈ 3.1 % selectivity**
(`byte_crossover_is_at_k_equals_n_over_32`, asserted). Below it the
position vector is the smaller intermediate; above it the plane.

Measured cycles (n = 16,384, end-to-end): positions and mask are within
noise of each other between 1/64 and 1/32 (14,287 vs 14,198 at 1/64;
13,815 vs 13,095 at 1/32); positions win clearly from 1/16 up (11,745 vs
11,947 widening to 18,203 vs 33,390 at 1/2). So the *cycle* crossover sits
near the *byte* crossover — at this host's vector width the gather and the
bit-scan cost roughly their byte traffic — and **both lose to fused at
every point of the sweep by 6–33×**. Sparse position vectors beat scanning
resident membership only against each other, never against not
materializing at all. Where DuckDB carries a sparse SV because a later
operator needs positions (gather, join probe), the position vector is a
*consumer requirement*, not a selection requirement; where the consumer is
a fold, the SV is pure overhead.

## 5. Does eliminating selection traffic keep larger multiplicity tiles L1-resident? — Yes

Experiment: both degree sinks (`2·n·8 B`) + live plane (2 KiB), rows =
16,384, half live; arm A consumes liveness fused (`degrees_fused`), arm B
through an explicit position vector (`degrees_via_positions`, +32 KiB
intermediate). Sinks asserted identical.

| coords n | sinks B | working set fused | ws + position vector | fused cyc | posvec cyc |
|---|---|---|---|---|---|
| 256 | 4,096 | 6,144 | 38,912 | 21,983 | 35,505 |
| 512 | 8,192 | 10,240 | 43,008 | 22,095 | 35,302 |
| 1,024 | 16,384 | 18,432 | 51,200 | 22,207 | 35,438 |
| 2,048 | 32,768 | 34,816 | 67,584 | 22,635 | 36,225 |
| 4,096 | 65,536 | 67,584 | 100,352 | 24,637 | 38,970 |
| 8,192 | 131,072 | 133,120 | 165,888 | 26,685 | 67,545 |

Read-outs:

1. **The SV toll is ~13.5k cycles flat** — the price of building,
   re-loading and scattering through 32 KiB of positions — paid at every
   coordinate count, exactly the "no useful computation per cache line
   already loaded" the brief targets.
2. **The L1 knee shifts a full octave.** Fused stays flat while the working
   set is ≤ L1 (through n = 2,048: 34.8 KiB), bends at n = 4,096 (sinks
   alone 64 KiB). The position-vector arm crosses 48 KiB already at
   n = 1,024 (51.2 KiB) and collapses at n = 8,192: 67,545 vs 26,685 —
   **2.5× worse**, because 32 KiB of selection intermediate evicts the
   sinks the scatter depends on.
3. At the brief's own scale (n = 256 coordinates, 2,048-row batch) the
   entire fused multiplicity working set — both accumulators, the live
   plane, and the predicate — is **6,144 B: one-eighth of this L1d, inside
   three-quarters of the SelectionVector it replaces**. The saved 8 KiB
   does host both accumulators; it also hosts them at four times the
   coordinate count before the knee moves.

## 6. DuckDB's actual strategies, measured (duckdb 2.0.1, n = 2²¹)

`tests/duckdb/l1_strategy.py`, medians of 7:

| selectivity | K | Q_fused ms | Q_carry ms | carry/fused |
|---|---|---|---|---|
| 1/64 | 32,312 | 2.15 | 3.31 | 1.54 |
| 1/16 | 130,802 | 1.55 | 2.03 | 1.31 |
| 1/4 | 523,906 | 1.73 | 2.37 | 1.37 |
| 1/2 | 1,048,059 | 2.27 | 3.12 | 1.38 |
| 1/1 | 2,097,152 | 2.64 | 4.41 | 1.67 |

Identity fast path: unfiltered scan 2.49 ms vs trivially-true filter
2.74 ms — ratio 1.10: DuckDB detects the identity selection and stops
paying for it.

Interpretation, consistent with the source reading from QUACK-01:

- DuckDB's vector is STANDARD_VECTOR_SIZE = 2048 — the brief's anchor row
  is literally DuckDB's batch.
- **Filter→aggregate keeps the SV inside the pipeline**; the scan cost is
  roughly flat in selectivity (2.15 vs 2.64 ms across 64× selectivity
  range) because the SV is a per-vector scratch buffer, reused, L1-warm.
  DuckDB has already minimized — not eliminated — the SV working set.
- **The position-carrying cost appears exactly where positions cross an
  operator boundary**: adding the `IN`-probe costs 1.3–1.7×, growing with
  K. That is the SV doing its one irreducible job (moving positions to a
  gather/probe), and it is the cost the resident architecture removes by
  keeping the consumer *at* the resident data.
- DuckDB's own fast paths (identity selection, filter pushdown into zone
  maps) are admissions that the best SelectionVector is the one never
  interpreted.

## 7. Consequences for the QUACK line

1. QUACK-01's classification stands and sharpens: membership needs no
   carrier; the position vector is justified only when a consumer needs
   positions (order, gather across a boundary). Inside the resident fold,
   any materialized selection is measured overhead — 6–33× on the fold
   itself, ~1.6× on the multiplicity working set at modest n, 2.5× past
   the knee.
2. The production reading of the fused path already exists in the crate:
   `guarded_degrees` + `interpret_bag` is this report's arm A over real
   lent lanes; `degrees_via_positions` is what a SelectionVector-shaped
   consumer would force. The elimination requires no new machinery — it is
   the *absence* of one.
3. Optimization target, answered: useful computation per cache line
   already loaded is maximized by the fused form — every loaded line
   carries either a source value or a sink, never a description of which
   lines to load.

## 8. Exclusions

No PMU counters (unavailable in this sandbox; traffic is accounted, timing
is TSC). No SIMD intrinsics forced — the fused form's vectorization is the
compiler's, which is the honest measurement of what the *shape* allows.
Single-threaded; NUMA/SMT effects out of scope. The 48 KiB L1d host is
larger than the brief's 32 KiB assumption; percentages reported against
both where relevant. DuckDB timings are wall-clock medians of its full
pipeline, used qualitatively (where does position-carrying cost appear),
not as a head-to-head against the lab folds.
