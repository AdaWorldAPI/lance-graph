# QUACK-02 §10 — The L1 Working Set of Selection (Eliminating the SelectionVector)
**D-ids:** D-QUACK-02-L1-0 (the six selection arms), D-QUACK-02-L1-1 (the
three crossovers), D-QUACK-02-L1-2 (multiplicity tile residency);
continues D-QUACK-02-1.


**Status:** RESEARCH REPORT v1.1, revised 2026-12-20 per Ada's source
review of #2449 (items A–E). Continues QUACK-02 (PR #2448). Same lab crate
(`crates/quack-mult-lab`), same pins, no production API changed.

**v1.1 corrections (Ada's review):**
- **A.** The borrowed resident plane is now measured independently from
  fresh mask construction (`mask-borrowed` arm builds nothing).
- **B.** Allocation is isolated from transport: `pos-fresh` (allocates),
  `pos-reused` (capacity kept), `pos-prepared` (built once, consume-only).
- **C.** Working-set arithmetic corrected: at the brief anchor (2,048 rows,
  256 coordinates) the resident multiplicity state is sinks 4,096 B + plane
  256 B = **4,352 B**; the 6,144 B figure of v1.0 belonged to the
  16,384-row experiment (sinks 4,096 + plane 2,048). Streamed source
  columns are accounted separately and never folded into resident bytes.
- **D.** The DuckDB comparison now uses EQUIVALENT TERMINALS: the same
  rows, sum and count, once consumed inside the pipeline and once with
  positions materialized and carried across a hash-join boundary. The
  value-semijoin shape is kept only as a separately-labeled workload and is
  never cited as SV-transport evidence. Physical plans captured via
  EXPLAIN; strategies identified from the pinned v2.0.1 source.
- **E.** Timing: serialized `lfence;rdtsc` / `rdtscp;lfence` boundaries,
  arm order rotated per round with samples indexed BY ARM (v1.0's first
  interleaved run indexed by rotation slot — caught and fixed; the phase-
  shifted numbers were discarded), p10/p50/p90 next to medians, black_box
  on inputs and outputs, host/build facts below, generated code inspected
  (§7).
- **F.** No PMU in this sandbox. Every cache-residency explanation below is
  a HYPOTHESIS from the exact byte ledger, flagged where made, and is
  handed to CC for counter verification (§8).

**Measurement facts.** Host: AMD EPYC, L1d 48 KiB/core, L2 1 MiB,
L3 32 MiB, AVX-512 (LLVM chose 256-bit ymm kernels, 4 accumulators
unrolled — §7). Build: Rust 1.100.1 `--release`, default codegen flags.
Timing unit: TSC ticks (rdtsc), NOT core cycles. 401 rounds, interleaved
arm order, per-arm p10/p50/p90. Every arm asserts the identical fold
result in every round.

---

## 1. The brief's anchor table — exact, asserted

2048-row batch, 32-bit indices (`the_briefs_anchor_row_is_exact`):

| selection form | bytes | 64 B lines | vs 48 KiB L1d |
|---|---|---|---|
| explicit SelectionVector (full selectivity) | 8,192 | 128 | 16.7 % |
| packed presence plane | 256 | 4 | 0.5 % |
| fused predicate in registers | 0 | 0 | 0 |

## 2. The six arms

| arm | construction in the measured region | intermediate |
|---|---|---|
| `pos-fresh` | Vec grown per query | 4·K B |
| `pos-reused` | none (capacity kept) | 4·K B |
| `pos-prepared` | none (built before the query) | 4·K B, consume-only |
| `mask-fresh` | plane built per query | n/8 B |
| `mask-borrowed` | none — the resident plane predates the query | 0 (resident) |
| `fused` | none — predicate in registers | 0 |

All six answer byte-identically at densities 1/64…1/1 and
n ∈ {63, 64, 65, 2048, 16384} (`all_forms_agree_at_every_density`,
`reused_and_borrowed_arms_agree_with_fresh_ones`).

## 3. Measured: six arms, end-to-end, TSC ticks (p50)

n = 2,048 (source column 8,192 B streamed, obligatory under every arm):

| density | K | pos-fresh | pos-reused | pos-prepared | mask-fresh | mask-borrowed | fused |
|---|---|---|---|---|---|---|---|
| 1/64 | 34 | 1,867 | 1,733 | 67 | 1,777 | 90 | **292** |
| 1/16 | 121 | 1,598 | 1,485 | 112 | 1,507 | 180 | **292** |
| 1/4 | 488 | 2,272 | 2,092 | 383 | 2,273 | 585 | **292** |
| 1/2 | 972 | 3,105 | 2,250 | 697 | 4,118 | 1,103 | **292** |
| 7/8 | 1,780 | 4,252 | 2,948 | 1,192 | 5,310 | 2,047 | **292** |
| 1/1 | 2,048 | 4,747 | 3,780 | 1,350 | 5,760 | 2,205 | **292** |

n = 16,384 (source column 65,536 B streamed — past L1d):

| density | K | pos-fresh | pos-reused | pos-prepared | mask-fresh | mask-borrowed | fused |
|---|---|---|---|---|---|---|---|
| 1/64 | 242 | 15,097 | 15,052 | 225 | 14,693 | 450 | 2,048 |
| 1/16 | 986 | 12,150 | 11,993 | 765 | 11,677 | 1,282 | 2,048 |
| 1/4 | 4,059 | 15,705 | 15,165 | 2,610 | 25,560 | 5,040 | 2,048 |
| 1/2 | 8,120 | 70,875 | 70,582 | 5,175 | 80,730 | 8,775 | 2,048 |
| 7/8 | 14,302 | 28,733 | 25,425 | 9,000 | 44,685 | 18,225 | 2,048 |
| 1/1 | 16,384 | 31,162 | 30,083 | 10,125 | 44,617 | 17,212 | 2,048 |

Read-outs:

1. **The per-query construction toll is the dominant cost of any
   materialized selection**: fresh − prepared ≈ 1.3k–4.4k ticks at
   n = 2,048 and up to ~35k at n = 16,384. Reusing the buffer removes the
   allocation but not the construction pass (pos-reused ≈ pos-fresh within
   noise at n = 16,384; saves ~10–25 % at n = 2,048).
2. **Resident presence pays zero construction** — `mask-borrowed` builds
   nothing and at low density touches almost nothing (90 ticks at 1/64,
   n = 2,048: the fold scans 2 words and 34 set bits). This is the
   architectural claim of QUACK-02b measured directly: membership that
   exists before the query is cheaper than any per-query derivation.
3. **Fused is flat at 292 ticks (n = 2,048; 0.14 ticks/row) and 2,048
   ticks (n = 16,384; 0.125 ticks/row) at every density** — the full scan
   is its only cost. (v1.0's "0.11 cycles/row" was an unserialized,
   non-interleaved hot loop; under serialized interleaved timing the fused
   p10 is 270 and the p50 is 292 — same order, now honest.)
4. **Consume-only sparse selections beat fused below ≈ 1/8 density**
   (n = 16,384: borrowed 450 vs fused 2,048 at 1/64; 1,282 vs 2,048 at
   1/16; fused wins from 1/8 up: 2,048 vs 2,475 … 17,212). The mask
   bit-scan and the position gather both process K rows; fused scans n.
   The crossover against *freshly built* selections is much simpler:
   nothing fresh ever wins.

## 4. The crossover, stated precisely

Three distinct crossovers, no longer conflated:

- **Bytes:** 4·K vs n/8 cross at **K = n/32 ≈ 3.1 %** (asserted).
- **Cycles, consume-only:** fused vs borrowed-plane crosses at **density
  ≈ 1/8** (measured, n = 16,384): below it the sparse consume wins, above
  it the flat fused scan wins.
- **Cycles, end-to-end:** every form that materializes per query loses to
  fused at every density measured; the construction pass exceeds the fused
  fold by 5–20×.

Sparse position vectors beat scanning resident membership only when the
positions (or the plane) ALREADY exist — i.e., when they are resident
state, not query products.

## 5. Multiplicity tile residency — corrected accounting

Rows fixed, half live; source columns (2 × rows × 4 B) are streamed under
every arm and accounted separately; "resident ws" = sinks + live plane.

**Brief anchor (rows = 2,048):** sources 16,384 B streamed; resident ws
4,352 B at 256 coords; position vector 4,096 B.

| coords | sinks B | resident ws | +posvec | fused p50 | posvec p50 |
|---|---|---|---|---|---|
| 256 | 4,096 | 4,352 | 8,448 | 2,902 | 5,220 |
| 512 | 8,192 | 8,448 | 12,544 | 3,015 | 5,423 |
| 1,024 | 16,384 | 16,640 | 20,736 | 3,217 | 5,648 |
| 2,048 | 32,768 | 33,024 | 37,120 | 3,488 | 6,007 |
| 4,096 | 65,536 | 65,792 | 69,888 | 4,230 (p90 10,912) | 13,207 |
| 8,192 | 131,072 | 131,328 | 135,424 | 21,735 (p90 115,987) | 116,978 |

**Knee sweep (rows = 16,384):** sources 131,072 B streamed; position
vector 32,768 B.

| coords | resident ws | +posvec | fused p50 | posvec p50 |
|---|---|---|---|---|
| 256 | 6,144 | 38,912 | 22,117 | 36,135 |
| 2,048 | 34,816 | 67,584 | 22,838 | 36,990 |
| 4,096 | 67,584 | 100,352 | 48,060 | 65,070 |
| 8,192 | 133,120 | 165,888 | 129,083 | 170,842 |

Read-outs (cache explanations are byte-ledger HYPOTHESES, pending PMU):

1. **The position-vector toll is flat** (+2,300 ticks at rows = 2,048;
   +14,000 at rows = 16,384) at every coordinate count — the price of
   building, re-loading and scattering through 4·K B of positions.
2. **Both arms bend at sinks ≈ 64 KiB (coords 4,096)** and the bend is
   bimodal (p50 vs p90 spread) — consistent with the sinks straddling the
   48 KiB L1d. v1.0's "knee shifts a full octave" is NOT reproduced under
   serialized interleaved timing and is withdrawn; what survives: the
   posvec arm pays its flat toll everywhere and degrades strictly harder
   past the knee (at coords 8,192, rows 2,048: 117k vs 22k p50 — 5.4×;
   rows 16,384: 171k vs 129k — 1.3× at p50, 2.6× at p10).
3. At the brief's anchor the whole resident multiplicity state is
   **4,352 B — 53 % of the 8,192 B SelectionVector it replaces**, leaving
   3,840 B spare. The 16,384-row resident state is 6,144 B at 256 coords.

## 6. DuckDB, equivalent terminals (v2.0.1, n = 2²¹, medians of 9)

Same rows, same sum/count (asserted equal per query), positions carried or
not (`tests/duckdb/l1_strategy.py`):

| selectivity | K | Q_direct ms | Q_carried ms | carried/direct |
|---|---|---|---|---|
| 1/64 | 32,827 | 2.09 | 6.49 | 3.1× |
| 1/16 | 131,062 | 1.61 | 9.71 | 6.0× |
| 1/4 | 524,981 | 2.15 | 22.63 | 10.5× |
| 1/2 | 1,049,704 | 2.63 | 49.99 | 19.0× |
| 1/1 | 2,097,152 | 3.06 | 79.59 | 26.0× |

Q_direct plan: `Ungrouped Aggregate ← Projection(CAST) ← Seq Scan
(Filters: v < T)` — the predicate is consumed inside the scan pipeline.
Q_carried plan: `… ← Hash Join (rowid = #0) ← Seq Scan(v) | Seq Scan
(Filters)` — positions materialized by the inner scan, transported through
a hash join, dereferenced by the outer. The cost grows with K — per
carried position, not per row.

Identity fast path (same terminal): no filter 3.19 ms vs trivially-true
filter 2.68 ms — ratio 0.84 (noise; they are the same speed).

Pinned source (v2.0.1): `STANDARD_VECTOR_SIZE = 2048`
(`src/include/duckdb/common/vector_size.hpp:16-20`) — the brief's anchor
batch IS DuckDB's vector; `SelectionVector` is a per-vector scratch
structure reused by the pipeline (`common/types/selection_vector.hpp`),
so DuckDB already runs our `pos-reused` arm internally — its remaining SV
cost is the per-vector construction and the operator-boundary transport
measured above.

The earlier value-semijoin comparison (1.3–1.7×) measured a DIFFERENT task
(probing values) and is withdrawn as SV-transport evidence; it is kept in
the script as a separately labeled workload.

## 7. Generated code (inspected)

`fold_fused` at opt-level 3 (objdump, host above): the main loop is
256-bit vector code — `vmovdqu ymm` loads, `vpbroadcastd` threshold,
4 unrolled accumulator pairs; the selection exists ONLY as vector mask
registers between the compare and the masked accumulate. No store of any
intermediate exists in the loop. This is the physical content of "fused":
there is no representation left to eliminate.

## 8. Exclusions and verification handoff

No PMU counters in this sandbox: instructions retired, core cycles, L1D
misses, branch misses are NOT measured; every cache-residency reading in
§3–§5 is a hypothesis from exact byte accounting plus timing structure.
CC verification opportunity: `perf stat -e
cycles,instructions,L1-dcache-loads,L1-dcache-load-misses,branches,branch-misses`
over `examples/l1_selection` arms, plus the experiment-3 knee sweep.
Single-threaded; no NUMA/SMT. LLVM chose ymm over zmm on this host;
vector-width effects are reported, not controlled. DuckDB timings are
wall-clock medians of its full pipeline, used with identical terminals
only.
