# 2026-12-27 — D-64K-RERUN-0: 65,536 mailboxes, one thought each, computed concurrently, one writer (repeat of the 5 August run)

**Status:** MEASURED. No code changed. Repeats `EXP-KIA-A2-64K` from
`.claude/plans/measure-64k-axes-v1.md` (Answer 4) on current main, at the
owner's request, for the record.

## What ran

`crates/lance-graph-supervisor/examples/measure_wal_curve.rs`, unmodified, at
main `d4f2a2c54`, rustc 1.100.1, release build:

1. 65,536 real `MailboxSoA<4>`, one owner each.
2. 65,536 thought bodies (one MUL gate decision per mailbox) on
   1 / 2 / 4 / 8 / 16 threads. The fleet is borrowed shared; no lock.
3. One `BatchWriter` takes all 65,536 casts, each on behalf of its own mailbox.
4. One seal, one commit, one version; 65,536 moves applied.

Six runs, one after another, on an otherwise idle machine. Run 1 is the
warm-up and is left out of the medians.

## Result

**Same sealed cycle as in August.** The digest over all (owner, position)
pairs is `248c6e7b991d3b25` in all 30 cells (6 runs × 5 thread counts), and it
is the digest the August runs recorded. In every cell 65,536 transitions were
sealed, 65,536 applied, one version published.

Compute phase only, median of runs 2..6 (reported, not a gate):

| threads | whole fleet | per mailbox | against 1 thread | most at once |
|---|---|---|---|---|
| 1 | 17,251 µs | 263 ns | 1.00 | 1 |
| 2 | 9,551 µs | 146 ns | 1.81 | 2 |
| 4 | 7,049 µs | 108 ns | 2.45 | 4 |
| 8 | 5,210 µs | 79 ns | 3.31 | 5 |
| 16 | 6,631 µs | 101 ns | 2.60 | 8 |

"Most at once" is the highest `max_active_workers` over the five runs. August
recorded about 3.2 to 3.5 times at 16 threads, also on 4 cores.

**The whole cycle gains far less.** Think, cast, collect, seal and apply
together (the build of the fleet left out), median of runs 2..6: 88,129 µs
with 1 thread, 80,028 µs with 8, so 1.10 times. With thoughts this small the
sequential steps after the thinking take about four fifths of the time. More
threads do not change that; cheaper cast, collect, seal and apply would.

## What this does not show

- **Not D-KIA-A2.** That gate asks for bodies of at least 100 µs. These take
  well under 1 µs, so it stays Queued.
- **Not 65,536 things in the same instant.** Four cores do the work; the 65,536
  thoughts are independent of each other and share the cores.
- **Not a fold result.** The whole-fleet times are above the no-millisecond
  rule. The phase looks up each owner in a `HashMap` and builds one heap
  payload per owner. No in-fold number may cite this table.
- **No durability.** The commit goes to the in-process `MemWal`.
- **No disk numbers.** The binary's WAL files were on tmpfs for this run, so
  its WAL-curve output is not reported here.
- Machine: 4 vCPU Xeon 2.1 GHz, shared host. Times vary between runs: one
  thread took 16,047 to 29,509 µs.

## Reproduce

```text
cargo run --release -p lance-graph-supervisor --features cycle-driver \
    --example measure_wal_curve
```

The block is `EXP-KIA-A2-64K` in stderr, rows `exp_kia_a2_64k` in `$MEASURE_OUT`.
