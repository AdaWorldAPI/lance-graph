# ndarray A/B under this crate, unchanged

`run.sh <ndarray-checkout> <rev-A> <rev-B> <workdir>` builds this crate twice, once per ndarray revision. Each arm gets its own worktree, wired in by a command-line `[patch]`, and its own target directory. A worktree left in `<workdir>` by an earlier run is reused only if it is at the requested revision with no local changes; otherwise the script stops. Both arms use the same flags and toolchain. The script then compares:

1. **Correctness:** unit tests, operator falsifiers, the 38-site × 9-stratum gate, and `certify`'s full register output. The two `certify` outputs must be byte-identical.
2. **Generated instructions:** `fndiff.py` diffs every function and `hotdiff.py` the consumer and ndarray hot paths. Both use `asmnorm.py`, which normalizes only code layout: branch and call target addresses and rip-relative displacements. Immediates, stack offsets and callees are kept, a call through the GOT is resolved to its callee, and a constant load is compared by the bytes it reads (`python3 -I asmnorm.py` runs its self-check).
3. **Runtime capability reads:** `capcount.py` counts `cpu_guard` executions under gdb.
4. **Heap traffic and peak RSS:** `alloccount.c`, an `LD_PRELOAD` counter that only observes.
5. **Timing:** `bench_resident` in ABBA order with `summarize.py`, plus `lutbench`, which times `lut9` / `lut_u8` alone.

The first run (#452 `c25e7421` against #453 `09281b97`) and the binary checksums identifying each baseline are in `.claude/board/entries/2026-12-05-ndarray-453-ab-baseline.md`.

Requirements: `fixtures/easyocr` (see `tools/README.md`), gcc, gdb, objdump and python3. The harness never edits a crate file.
