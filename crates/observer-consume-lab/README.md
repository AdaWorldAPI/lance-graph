# observer-consume-lab (research only, `publish = false`)

Executable research package for `#!KIMI-FPU9-OBSERVER-CONSUMPTION-02` and `#!KIMI-FPU9-COORDINATION-ADDENDUM`.

**What this crate is:** an isolated standalone `[workspace]` lab crate (same pattern as `dr-select-k-lab`). It owns physical numerical consumption research over **existing** primitives: `ndarray::simd`, `ndarray::hpc::{reduce,gather}`, `PackedBf16B` packed BF16 GEMM, `lance-graph-mask-risc::execute_sel`, and `lance-graph-dt64` validity types (`FrameStore`, `Frame`, `Guards`, `CodeTable`, `LaneBinding`).

**What this crate is NOT:**
- No production API change, no new relational representation, no `CountPlanes`, no reciprocal relationship storage, no new mask-risc opcode, no unwired public production API (everything here is `publish = false` and not referenced by any production crate).
- XLOG's #54/PR #55 and relational observation semantics are owned by the XLOG session. Per XLOG's canonical ACK (`aa30de8a`), we own `rank_candidates` as a separate companion module + tests/JSON interface in a separate xlog PR off `main`; `carrier_pass.py` and `run_pass` are never modified.
- Section G (BF16/FPU9 numerical carrier progression) is deferred behind the demonstrated A–F participation/consumption contracts; the single packed-BF16 entry here runs *after* exact presence gating, only as a post-contract physical capability measurement.
- Jan merges. Nothing here is merged by an agent.

## Pinned coordinates and verification

- `lance-graph` base commit: `f7ee3858deaaebf5d3469ed88ac62f830d009974` (`main`).
- `ndarray` resolved commit: `a25a1744c6da2e43e3da5b521d8a5c2e56e5031c` (pinned in committed `Cargo.lock`).
- Toolchain: pinned `1.100.1` (rustfmt 1.100.1; repo `rustfmt.toml` rules apply — format this crate with `cargo +1.100.1 fmt --manifest-path Cargo.toml`, **without** `--all`, since `--all` walks path deps into the root workspace).
- Measurement hardware of the committed `results/`: **AMD EPYC** (2 vCPU visible, AVX-512 + AVX512-BF16 + AVX512-VNNI, **no AMX**). BF16 tile runs on tier `AVX-512 VDPBF16PS`. Prior Intel AMX crossovers from #2524 are **not** assumed and **not** hardcoded.

```bash
cargo +1.100.1 test --manifest-path Cargo.toml --release --locked --offline
cargo +1.100.1 clippy --manifest-path Cargo.toml --all-targets --offline -- -D warnings
cargo +1.100.1 fmt --manifest-path Cargo.toml -- --check
cargo +1.100.1 run --manifest-path Cargo.toml --release --locked --offline --bin evidence
```

Verified status at the recorded run: **27 integration tests + 1 `compile_fail` doctest all pass**, `clippy -D warnings` clean, `fmt --check` clean. Results in `results/`:
- `capability_evidence.json` — measured capability/cost rows (35 rows), Worlds16 and local-interaction cost separation.
- `test_witness_evidence.txt` — exact witness/falsifier counts printed by the test suite.

## A. Borrowed numerical consumption

All adapter entry points in `src/lib.rs` borrow `LaneView<'a>` (`&'a [i32]` values, optional `&'a [u64]` presence words) plus borrowed positions and a `CurrentRead` frame witness. Folds allocate **nothing** (verified with a wrapping counting global allocator in `src/bin/evidence.rs`).

Reuse map:
- `ndarray::simd::{sum_i32_at, count_gt_i32_at, count_set_at, masked_sum_i32}` and `lance_graph_mask_risc::execute_sel` (`SelFold::{SumI32, CountSet}`) called directly. Both paths tested for identical answers.
- `execute_sel` also inherits `validate_sel_frame` checks: exact plane length `n_rows.div_ceil(64)` for `CountSet`, out-of-range refusal before fold. Measured `sum_i32_at` doc fact: **it is a plain scalar indexed loop today** ("no typed wrapper here carries an i32 gather word"), whereas `masked_sum_i32` IS SIMD/sparse-word-walk optimized.
- Presence popcount (`popcount_participating`) computes word-local `(epistemic & observer).count_ones()` with tail masking — **zero scratch words** written, unlike materializing an AND plane into scratch.
- Bag ordinals with repeats are **never** converted into a support mask. Positions `[2,0,2,1]` keep every occurrence through `sum_i32_at`, `execute_sel` `CountSet`/`SumI32`, and participation-gated loops.

## C. Observer-dependent participation witnesses (`tests/adapter_c.rs`)

| # | Witness | Verified result |
|---|---|---|
| 1 | One participant referenced by multiple observers | Shared lane/presence plane unchanged; O1 `[0,3]` sums 31, O2 `[0,0,1]` sums 17 (bag repeat preserved); observer masks over same presence popcount to 2 and 2. |
| 2 | Multiple independent participants referencing same resident value | `refs=[0,0,2]` into resident `V=[100,7,42]`: participant-occurrence count **3**, sum **242**; distinct referenced-value support count **2**, sum **142** (different domain). |
| 3 | Identical presence, different observer masks | Same presence popcounts 4 and 4 under two observer masks while explicit sums are **100 vs 140** (count ≠ sum). |
| 4 | Identical observer mask, different participant acceptance | Positions `[2,0,2,1]`: all-accepted count 4 / sum 85; row-1 acceptance bit 0 (row 1's numeric slot still holds 30!) gives count **3** (repeated `2` counted twice) and sum **55** — not support count 2 / sum 35. |
| 5 | Equal numerical totals, different withdrawal behaviour | `[7,3]` vs `[3,7]`: both sum 10, count 2, same value support `{3,7}`; withdrawing position 0 leaves **3 vs 7**. Independent origins `[5,5]` (positions 0,1) vs `[10]` (position 2) both sum 10 but counts are 2 vs 1 and withdrawal leaves 5 vs 0. |
| 6 | Repeated `[2,0,2,1]` (EXO-507 verbatim) | Direct and `execute_sel` bag sum = **85**, bag presence count = **4**; value-support mask gives sum **65**, count **3**. |
| 7 | 240 participating coordinates / 8 owners | Non-uniform owner partition `[12,30,7,45,19,28,55,44]` (=240; no canonical fixture found in repo/Linear — flagged to owner). Sum of per-owner participating popcounts and sums equals global figures; plane popcount equals bag count when each coordinate listed once. |
| 8 | Property-derived & implicit Cartesian addressing + cross-side counterexample | Semijoin by SoA property derived on demand (sum 60, count 3, zero stored edge table). Degree product `2*3 + 1*2 + 3*1 = 11` equals explicit enumeration (11). Cross-side residual predicate `a < b` on `s1=[1,4], s2=[0,11]` gives degree product **4** vs actual **2** — factorization is invalid without conditional independence given `y`. |
| 9 | Partial participation without source mutation | Exercised through production `LaneBinding::borrow_all_at`: lane and presence words bitwise unchanged after filtered folds; stale frame after source advance refused with `LaneRefusal::Frame`. |

**Extra presence-packing falsifier (`lane_codec_polarity_raw_popcount_miscounts_negative_values`):** `lance_graph_contract::lane_codec` / DR512 defines `absent` iff `bit==0 && value==0` (the stored plane bit is polarity at 9 bits). On values `[-5, 0, 0, 9]` with plane bits `0b0010`, raw bit popcount / `count_set_at` on the raw plane gives **1**, whereas true participation is **3** (rows 0, 1, 3) with sum **4**. Epistemic popcount requires a plane whose bit 1 means participating (`PresenceSemantics::EpistemicBit`), or a separate epistemic presence bridge.

### `BagFold SUM` refusal separated into three layers (no production change)
Source-pinned at `crates/lance-graph-r2il/src/binding.rs:571-601`:
1. **Physical availability:** `execute_sel(SelFold::SumI32)` / `sum_i32_at` compute the exact bag sum **85** on `[2,0,2,1]` (tested).
2. **Semantic admission:** `run_bag` checks `plan.gated` and `gate.guard`, then refuses any `FOLDS` opcode other than `POP_COUNT` with `ExecRefusal::BagFold` **before** `run_checked` delegates to `execute_sel(SelFold::CountSet)`.
3. **Selection / scope issuance:** even the PopCount path requires `(Focus, Scope)`, `Gate` and `ExecPermit`, writes a gated mask to the `Terminal::Keep` sink before folding positions, and its doc explicitly says it does **not** verify that `positions` belongs to the source of the planes. Per EXO-507, production `SelectionSource` admission is additionally blocked on Scope issuance (EXO-243). Physical kernel availability does not imply semantic admission or issued scope — admission is left unchanged pending XLOG contract.

## B. Minimum borrowing-validity contract (`src/validity.rs`, `tests/validity_b.rs`)

Reused entirely from existing `lance-graph-dt64` types — no parallel identity infrastructure:
1. **Coordinate owner & domain:** `FrameStore::seal()` issues unforgeable `Frame` seals (weak-pointer identity of issuing store + seal, not numbers). Foreign store at identical numeric revisions → `FrameRefusal::ForeignFrame`; positions slice numerically unchanged. `LaneSource::frames()` ownership pairing is checked by `bind_lanes` / `LaneBinding::check` (`ForeignFrame` if caller passes another store's `FrameStore`).
2. **Structural generation(s):** `FrameRevisions { source, relation_map, coordinates }` separate data/source advances (accept/withdraw/append/rebase → `SourceChanged`) from relation-map rebuilds (`MapChanged`) and coordinate remapping/compaction (`CoordinatesChanged`). A re-seal at **equal numeric** `FrameRevisions` still returns `FrameResealed` (a value-only generation integer would miss it).
3. **Code/value interpretation epoch:** `CodeTable::advance(&mut frames, …)` advances the same `FrameStore` (`source` bumps by 1; `coordinates` unchanged!). With a bijective code permutation, position `0` still holds numeric code `10` and numeric sum is still `10`, yet code `10` resolves to `"paid"` instead of `"shipped"`. Stale `code_frame` fails `ValidityWitness::check()` (`SourceChanged`) and current-meaning lookup refuses it; explicit `meaning_at_historical_frame` returns historical meaning intentionally (for replay, never as silent current fallback). Non-bijection advances refuse with `CodeRead::Duplicate` **atomically** (frame stays valid); wrong store refuses `ForeignStore` with no change. A dedicated `MapTable::advance_codes` witness runs the map-table entry point directly: `source` +1, `coordinates`/`relation_map` and numeric positions unchanged, stale and mixed `(under, code_frame)` witnesses both refused, historical meaning reachable only via explicit replay, and duplicate-code refusal atomic.
4. **Selection scope / observer scope / participant acceptance:** `LaneBinding::admit_selection` already enforces `CoordSpace` (`SelectionSpace`) and reader `Scope` (`SelectionScope`), plus `SelectionUnbound` / `SelectionVanished`; `Guards` checks `Focus` (`FocusChanged`) and `Scope` (`ScopeChanged`) separately from frame identity (`Scope` is policy, not frame identity — verified `frames.check(&frame)` stays `Ok` across scope change). Production tests exercised `borrow_all_selected_present_bound` for all four selection refusal variants.
5. **Borrow lifetime:** static Rust lifetimes. `CurrentRead` holds `&'a FrameStore`; a `compile_fail` doctest proves `fs.advance(...)` (needs `&mut fs`) is rejected by the compiler (E0502) while a `CurrentRead` witness borrowing `fs` is still live. Note: `borrow_all_at` returns `positions` with its own lifetime `'p` and checks the frame **at call time** — holding bare `positions` after dropping all borrows does not extend the borrow lock on `FrameStore`, so folds must run under a checked `CurrentRead` at use time.
6. **Bounds & liveness:** `sum_i32_at`/`count_gt_i32_at` return `None` on out-of-range (adapter maps to `OutOfRange` naming the offending position and enforces list length `< 2^32` for non-wrapping `i64` sums). `count_set_at` / `execute_sel` refuse `position >= n_rows` even when dirty tail bits are 1 (tested). A position `< n_rows` can still be **absent** (presence bit 0): raw un-gated `sum_i32_at` on unfiltered positions sums withdrawn values unless positions are already participation-filtered or gated — our `sum_ordinals_participating` gates per occurrence without allocating a filtered position list.

### Missing capabilities reported to the physical cube owner (via EXO-489)
1. **`positions` ↔ source provenance binding at fold entry:** `run_bag` docs state it cannot check that `positions` came from the same source as the planes and that the receipt names neither. `borrow_all_at` checks frame currency, but a caller-supplied `positions` slice is not tied to an issuer/frame seal by type — it is a raw `&[u32]`. Existing `SelectionSource` binds source-owned selections; caller-held position lists rely on caller discipline (matching `borrow_all_at`'s doc). A frame-witnessed position-list wrapper (or issuer-stamped slice handle) at the source boundary would close this without new relation types — *owner decision, not built here*.
2. **Codebook mutation outside `CodeTable` on a shared `FrameStore` is invisible:** proven executable test — mutating an external meaning table in place leaves `ValidityWitness::check()` returning `Ok(())` while meaning changes. Minimum contract therefore requires code-meaning owners to route every meaning change through `CodeTable` on the frame's own `FrameStore` (or expose an equivalent epoch on the shared frame). Reported, not solved with parallel identity infra.
3. **Packed polarity plane vs epistemic presence plane (`PresenceSource`):** `lane.rs` docs state the trait cannot prove the plane describes the lane's bytes or length — that is the implementer's obligation, and our polarity falsifier shows bit-popcount ≠ participation on 9-bit lanes. Adapter needs the caller to declare `PresenceSemantics` (or supply an explicit epistemic presence plane) and checks exact word length `n_rows.div_ceil(64)`.

## D. Measured physical capability evidence (`results/capability_evidence.json`)

Hardware: **AMD EPYC (AVX-512, AVX512-BF16/VNNI, no AMX)**, 2 vCPUs. Median of 31 warm-cache runs. `fresh_alloc_*` measured by wrapping `System` allocator; scratch preallocated outside timed region.

Key measured numbers (and what they refute):

- **Allocation-free folds:** `sum_i32_at` (adapter + `execute_sel`), `count_set_at`/`execute_sel` `CountSet`, `popcount_participating` and `masked_sum_i32` all measured with **0 `alloc` / 0 `realloc` calls**. `FrameStore::check` costs ~**50 ns** (0 allocs); `FrameStore::check + Guards` ~**70 ns** (0 allocs).
- **Sparse position list beats scanning all mask words on this CPU:** on `n_rows = 65,536` (`1,024` words), for distinct positions where `sum_i32_at` and `masked_sum_i32` compute the **identical sum** (parity asserted before timing):
  - K=64: `sum_i32_at` **60 ns** vs `masked_sum_i32` **1,120 ns** (18.7× faster ordinal fold in committed JSON run; ~16× in prior run).
  - K=1024: `sum_i32_at` **451 ns** vs `masked_sum_i32` **1,720 ns** (3.8× faster).
  - K=8192: `sum_i32_at` **3,180 ns** vs `masked_sum_i32` **3,930 ns** (nearly tied — crossover region on *this* hardware; run-to-run medians vary by ~10–15% on this shared 2-vCPU VM).
  - `execute_sel(SumI32)` measured **60 ns** vs **60 ns** direct adapter at K=64 and **3,190 ns** vs **3,180 ns** at K=8192 (within run noise).
  - Word-local `popcount_participating` is ~**110 ns** flat across presence occupancies 0.3%..90%, vs **140 ns + 8,192 bytes of scratch writes** when materializing the AND mask first. Zero marginal storage ≠ zero execution or zero scratch traffic — and avoiding the scratch saves both.
- **Gather-then-`ReduceFn` vs direct scalar fold:** `gather_rows_f32` into caller scratch (4 KB / 64 KB) + `ReduceFn::Sum` performs **4 heap allocations (52 bytes)** per call (`ArrayD` output + internal `Vec`s) and measures **1,150 ns** (K=64) / **13,530 ns** (K=1024), whereas direct `f64` indexed fold over table ordinals without materializing rows takes **0 allocations, 640 ns / 9,780 ns**. Conclusion: never gather-then-`ReduceFn` for a pure scalar sum; reserve `gather_rows_f32` for consumers that demand gathered row vectors downstream.
- **Shared packed BF16 operand (`bf16.wide_gemm_packed_16x16`, tier `AVX-512 VDPBF16PS`):** packed B resident **8,192 B**, packing once **2,230 ns** (1 alloc of 8,192 B) or re-packing in place via `pack_from` with **0 allocations**. Shared packed B across passes: **1,633 ns/pass** (including `c_out.fill(0.0)` because kernel accumulates `C += A·B`) vs **3,536 ns/pass** with repack-per-pass — **2.17× faster** by reusing the packed operand. `max_abs_err_vs_f32_oracle = 0.0` on the exact-dyadic test fixture (fixture-specific, not a general BF16 accuracy claim). Presence was gated from an exact presence plane **before** conversion; presence was never read from `C`.
- **AMX exact INT8 limb / tile paths:** reported `unavailable_on_this_cpu` in the capability JSON (no `amx_tile` on AMD EPYC). No prior AMX timings hardcoded.

For XLOG's candidate-ranking contract, rows separate `semantic_eligibility` / `numerical_validity` (exact i64 ordinals/sums/counts vs approximate numerical residual vs domain-limited distinct set support), `physical_availability` (`available` vs `available_via_tier` vs `unavailable_on_this_cpu`), and measured profitability (`measured_execution_ns` tied to pinned `hardware` + `occupancy`/`positions_k`) from unmeasured profitability. Semantic carrier identity reuses `exact_ordinal_plane` and `bf16_limb`, with `capability` naming the physical operation entry point.

## E. Worlds16 — two independent modes (`tests/worlds_e.rs`, `src/worlds.rs`)

Semantic world count is decoupled from the 16 physical columns:
1. **Mode 1 — columns carry complete worlds:** exact base-256 limbs (`u8` planes) with `D[q]` added to digit sums **before carry on every hop**, per-world merged delta lists, and `admit()`/`fit()` before every hop (unique `(row,col)` per world; world cells in `0..=255`; i32 plane headroom; limb capacity and `<2^62` total bound). Verified exact against an independent plain-`i64` oracle per world over all 16 worlds × 4 hops. Negative controls verified: skipping `D` on hop 0 corrupts results; unmerged duplicate `(row,col)` → `DuplicateUnmergedEdit`; cell >255 → `MultiplicityOutOfByte`; capacity/total bound → `DigitCapacity` / `TotalBoundExceeded`. A nonlinear boundary step per world is **exact** when each column carries the complete world state (reproduces #2524's correction).
2. **Mode 2 — columns carry independent basis causes under common linear propagation:** `BasisCauses` propagates 16 impulse basis columns once through constant `A` and records 16 scalar linear responses. Reproduced 16 basis causes → **65,536** subset worlds against an **independent scalar per-world propagation oracle**: **0 linear mismatches, 0 boundary-ReLU mismatches, 0 boundary-saturation mismatches** across **all 65,536** subsets (N=12, H=4 fixture).

Measured cost separation (fixture N=32, H=4 in `evidence` binary; N=12 in test `WORLDS_E_EVIDENCE`):
- Basis prep: ~**49.5 µs** (allocates internal column temporaries — reported, not hidden); combine all 65,536 `z(w)` via low-bit recurrence into preallocated buffer: ~**34.7 µs with 0 allocations** vs exhaustive scalar per-world oracle over all 65,536: **~195.2 ms**.
- Requested-only observation (`observe(w, g)` directly per demanded subset, without building the full 65,536 table): **16 requested worlds in ~70 ns (~4.4 ns/world)**, 1,024 in ~3.2 µs — consumer determines how much gets combined.

Exact invalidation boundaries (never combine independently propagated causes across an unproven boundary):
- Summing `g` of individual basis responses instead of `g` of their sum: wrong on **65,536 / 65,536** subsets of the test fixture (nonlinearity belongs **after** combination at the boundary, not before).
- Nonlinearity **inside** propagation (per-hop ReLU with signed weights/impulses): precomputed linear basis combination mismatches on **65,536 / 65,536** subsets — precomputed basis reuse only survives internal nonlinearity if columns carry complete worlds (Mode 1).
- Operator perturbations (`A_w = A + Σ_{m∈w} D_m`, intervention-dependent operator): linear superposition of singleton total responses is exact for **0 singleton mismatches** and wrong on **65,519 / 65,519 multi-cause subsets** (cross terms `D_e A^{…} D_f`).

## F. Local interaction (`tests/local_f.rs`, `src/local.rs`)

Exact dependency rule: deterministic `F: {0,1}^16 → i64` depends on coordinate `m` iff some assignment of the other 15 differs under flipping `m`. Our exhaustive pairwise-flip scan over the 65,536-entry output table is an **exact global certificate** (0 false negatives over the declared domain), never a sampled heuristic. Results (all verified for equality with global `F(w)` across **all 65,536** global masks):
1. **Independent local decisions** on disjoint `S1` (k=3) and `S2` (k=4) demanded as a pair: union support k=7 (joint cube `2^7 = 128`), yet two local factor tables need only **`2^3 + 2^4 = 24`** entries (`F1_EVIDENCE`).
2. **Overlapping causal subsets** `S1` (k=4), `S2` (k=4) sharing `{2,3}`: `2^4 + 2^4 = 32` local entries preserve the pair `(d1,d2)` AND downstream `h(d1,d2)` for all 65,536 w (joint union cube `2^6 = 64` also works, global `2^16` unnecessary).
3. **Threshold / ReLU / saturation** consumer with true support k=6: exact scan finds k=6 (ignoring an observer-invisible extra input bit) and **`2^6 = 64`** local entries reproduce all 65,536 global outputs.
4. **Decisions affecting subsequent dependencies (regime-gated feedback switch):** exact global support k=7 (union factor `2^7 = 128` exact). **Negative control:** freezing dependency analysis at baseline regime `r=0` finds `base_ctx_dep_k = 6`, misses cause 7 entirely, and produces **`16,384` wrong worlds** out of 65,536 (`F4_EVIDENCE`).
5. **Shared resource contention** (pooled sum capped at budget): exact support is **k=16** → local factor `2^16` gives **0 savings** (factorization honestly refuses to shrink global coupling).
6. **Observer changes & intervention-dependent connectivity:** observer A's subset reused for observer B fails broadly (tested >40,000 wrong); intervention I0 (pinning cause 5 to 0) dependency scan finds `{0,1}` and fails on **16,384** worlds under intervention I1 where cause 5 enables cause 2's edge, whereas global support `{0,1,2,5}` computed over the full admitted intervention alphabet is exact everywhere.
7. **Baseline-sensitivity negative control (AND/threshold interaction):** `F = w0 AND w3` has zero single-variable influence at `(0,0)` → baseline-local sensitivity claims `k=0` (1 combination) and gets **16,384** of 65,536 worlds wrong; exact global scan finds `{0,3}` (k=2, `2^2 = 4` combinations) and is exact everywhere (`F7_EVIDENCE`).

**Measured dependency-analysis economics and query overhead (`capability_evidence.json`):**
- Full exhaustive `F` evaluation (65,536 evaluations, one stored table): ~0.21 ms in the closure/table loop (note the optimizer loops a trivial inline expression faster without per-index stores: direct repeat loop ~21.7 µs (21,671 ns in JSON) — both reported; exact machine figures in JSON). Full pairwise scan comparisons: 524,288 max (early-exit count 458,759 in `F7`).
- Local `2^6` table build: ~**0.32 µs** (`2^6` consumer evaluations vs 65,536 exhaustive).
- **Query-cost caveat (anti-hype finding):** for a *trivial* closed-form consumer, `local_lookup` over 65,536 queries took **~58 µs vs ~21.7 µs for direct consumer evaluation** because `compress()` bit extraction per query costs more than the consumer itself. Local factorization reduces **consumer evaluation count** (build-time / oracle cost); per-query lookup overhead must be priced, and precomputing direct-indexed tables (no per-query bit packing) or caching direct inputs changes that tradeoff. For one-shot black-box probes, paying 65,536 exhaustive `F` evaluations just to certify a smaller support costs more than evaluating `F` directly — the certificate pays **amortized** across many queries on the same consumer contract, or when demand is derived structurally.

### Coordination with XLOG on Magic Sets and causal restriction
Baseline demand freezing failed in exactly the way `F4` and `F7` quantify: restricting demand/analysis to what looks active in one baseline context misses branches activated by other admitted interventions. This parallels `carrier_pass.py`'s `exact_word_sufficiency` checking **all admitted intervention words**, and is directly relevant to Magic Sets demand restriction. Proposed split (to coordinate on EXO-489, XLOG owns semantics): XLOG derives candidate restricted cause/demand sets **structurally** from rule bodies, semijoin/property predicates, and Magic Sets demand closure over the admitted intervention alphabet (no brute-force `2^16` probing in production); our exact global pairwise-flip / exhaustive-intervention check serves as the ground-truth falsification oracle for research witnesses and candidate contracts.

## Reproducing measurements
See `results/` for committed artifacts and `cargo` commands above. When citing numbers from another machine, re-run `evidence` and label its hardware — especially before making any AMX crossover claim.
