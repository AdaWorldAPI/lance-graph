# 2026-12-05 — ndarray #453 against #452 under the unchanged #2320 consumer: identical execution, one codegen regression outside it

**Status:** MEASURED (lab). **Consumer:** `crates/lance-graph-tflite` at #2320's head `5dc4b2e10`, no file changed. **Harness:** `crates/lance-graph-tflite/tools/ab_ndarray/run.sh`.

## The two baselines

| arm | ndarray | what it is |
|---|---|---|
| A | `c25e7421d7eb988127f74afd6b244556da176b38` | #452 (merged; CPU features read once through a LazyLock) |
| B | `09281b97dc983ba63784667dd59101850d42c9c4` | #453 head (baseline ISA chosen at compile time; LazyLock only for extensions) |

**Isolation.**
- Each arm builds against its own ndarray worktree, wired in by a command-line `[patch]` (no manifest edit), into its own target directory.
- Both arms use the same flags: the repo's `.cargo/config.toml` (`-Ctarget-cpu=native`, debug 0), toolchain 1.100.1 and the release profile, on the same host (Intel Xeon @ 2.10 GHz, avx512bw).
- Both lockfiles resolve identically apart from the ndarray path.
- Fixtures, certified plans and benchmark inputs are identical, and timed runs alternate in ABBA order.
- Rebuilding either arm from scratch gives a byte-identical binary.

Binary checksums, for confirming a later rebuild reproduces these baselines:

| binary | A | B |
|---|---|---|
| `bench_resident` | `4ea465b1…f36e` | `45766d0f…d490` |
| `certify` | `23053708…8469` | `7b6b50c8…f7f2` |
| `test-easyocr` | `e3a884ad…c23c` | `74eb8e56…ff60` |
| `lutbench` | `453550ff…414c` | `01fa241a…7086` |

## Results

| dimension | A vs B |
|---|---|
| correctness | identical. 17/17 unit, 5/5 operator falsifiers, and the 38-site × 9-stratum gate pass on both. `certify`'s full output (every site register for all 7 lanes, both plans, interventions, resident output on 9 strata) is byte-identical |
| representation transitions | identical: 1 encode + 2 decodes per inference on all 9 strata (per-operator plan 7 + 8) |
| generated instructions | 206 of 209 hot functions are identical once only code layout is normalized (rechecked 2026-12-06 with `asmnorm.py`, which keeps immediates, offsets and callees; the first normalizer also hid immediates). That covers every resident and reference kernel, the executor, lanes, certification, `codec9`, `abakus::pm`, requantization and the masked dot. Changed: `ndarray::simd_stride::lut9` (678 → 251 instructions), `lut_u8` (170 → 117), and a `Debug` formatter |
| runtime capability reads | identical. 177 `cpuid` sites, all in `ndarray::cpu_guard`'s startup checks. 47 `cpu_guard` executions per full benchmark pass, a constant at startup, never per operation. No `simd_caps` read appears in either binary's executed paths |
| intermediate memory traffic | identical per pass: 3 428 092 allocations, 21 906 446 958 bytes requested, 76 161 376 bytes peak live heap. Peak RSS 79.5–79.6 MB on both (noise) |
| per-operator time, certified kernels | no attributable change: B/A of the minima 0.86–1.20, and the same spread on functions whose machine code is identical in both arms. Max-pool sites 6 and 12 run slower in B in 5–6 of 6 paired rounds, but so do the identical-code scalar reference and encoder on those rows, which points to a placement effect, not a kernel change |
| end to end (B/A of medians) | reference plan 0.940, per-operator 1.046, resident 0.976. Run-to-run spread is 9–25 %, so no attributable change |

## The one real difference: `lut9` / `lut_u8` are 2.1–2.5× slower in B

`simd_stride.rs` is byte-identical between the pins. The change is an inlining decision.

- **A inlines** the 16-byte `positions.map(|v| table[v])` of `lut_u8` and unrolls the gathers.
- **B outlines** it as `<[u8; 16]>::try_map::<…lut_u8::{closure}>` and calls it 9 times: once from `lut_u8`, 8 times from `lut9`'s inlined fill.
- **Where it shows:** the same call appears in the consumer binary and in a standalone harness built against each pin.
- **Which configuration (added 2026-12-06):** it appears when ndarray is built as a dependency with `default-features = false, features = ["std"]` (this consumer's configuration), with the release defaults: 16 codegen units, no LTO, non-incremental. It does not appear in ndarray built with its default features, nor with `codegen-units=1`. With `CARGO_INCREMENTAL=1` it disappears from `lut9` but not from `abakus::pm::rem_pm`, which calls the outlined map 8 times at #453 and none at #452.
- **Not build history:** cold, repeated cold, touch-rebuild and warm builds switching between the pins give byte-identical binaries, for `lut9` and for `rem_pm`.
- **The materialization it adds:** #452 also spills some looked-up bytes to the stack (all 16 are live before the stores), but writes them straight to the destination. #453 writes each 16-byte result through the return pointer into a stack slot of the caller, which then reloads it and stores it to the destination: a second copy of every facet, plus a call per 16 bytes.
- **Not build noise:** both arms rebuild byte-identically.

Harness (`tools/ab_ndarray/lutbench`, 51 200 codes, the EasyOCR site-2 size, best of 200, ABBA × 3), outputs equal (same checksum):

| | A ns/code | B ns/code | B/A of minima | B slower in |
|---|---|---|---|---|
| `lut9` | 0.296–0.377 | 0.616–0.784 | 2.08 | 6/6 pairs |
| `lut_u8` | 0.203–0.259 | 0.500–0.637 | 2.46 | 6/6 pairs |

**Effect on this consumer:** none on execution. No certified plan runs `lut9` or `lut_u8`: the MUL at site 2 runs W1, so W3/W5 appear only in certification sweeps. The next Codec9 step (site 2 emitting lanes through `lut9`) and every other `lut9` / `lut_u8` caller would pay it.

## Verdict

- **Safe to advance for #2320's certified execution.** Arithmetic, outputs, transitions, capability reads, heap traffic and the executed machine code are identical.
- **Not cost-free for the workspace.** B carries a 2.1–2.5× regression in `lut9` / `lut_u8`, caused by a code-generation side effect that #453's diff does not touch.
- **Make `lut_u8` write each position into the borrowed destination** instead of building an owned `[u8; 16]`, so the result no longer depends on the inliner removing that array. Forcing inlining or a single codegen unit would hide the symptom, not remove the materialization. Rerun `run.sh` before the next step routes MUL through `lut9`.
- **No code was changed in either arm.**

## Open

- No ARM run: no ARM machine is reachable.
- No hardware counters (no `perf` in this VM), so "memory traffic" is heap traffic, not cache traffic.
- The max-pool row effect on identical code is unexplained beyond placement.
