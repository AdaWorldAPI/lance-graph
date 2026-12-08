# 2026-12-08 — EXO-555 / EXO-552: canonical write-path convergence (investigation)

**Status:** VERIFIED-IN-CODE (every claim below cites the line it was read at, on
`origin/main` 719c575) · MEASURED (cited; nothing re-run here) · OPEN (the convergence
design and its probe).
**D-ids:** none new. Inputs: `.claude/temporal/08-memwal-vs-batchwriter.md`,
`.claude/plans/wal-shootout-v1.md`, entries `2026-09-23-freeze-at-64k-is-hash-and-copy-not-order`,
`2026-09-24-background-cycle-writer-takes-the-seal-off-the-loop`, `2026-10-15-d-wal-shootout`;
PR #2160 (read side).

## 0. The five stages are one writer, not five

| stage | code | what it is |
|---|---|---|
| resident mutation | `MailboxSoA` `&mut` ops (`cognitive-shader-driver/src/mailbox_soa.rs:829ff`) | the owner changing its own columns |
| intent staging | `BatchWriter::cast` (`lance-graph-planner/src/batch_writer.rs:132`) | a report of what the owner changed, no I/O (`:22-25`) |
| cycle sealing | `seal_cycle` → `persist_cycle` → `DetachedCycleBatch::freeze` (`lance-graph-supervisor/src/cycle_driver.rs:434`, `persist_sink.rs:596`, `:377`) | order, fold, hash, detach |
| background scheduling | `CycleWriter::run` (`lance-graph-supervisor/src/cycle_writer.rs:302`) | moves the seal off the loop; calls the same `seal_cycle` (`:323`) |
| physical durability | `LanceCycleWriter::commit_cycle` (`lance-graph/src/graph/cycle_sink.rs:1050`) | one Lance append per cycle |

There is exactly one semantic writer per cycle store **within a process**:
`WalSink::commit_cycle(&mut self)` (`persist_sink.rs:551`), held by one task
(`cycle_writer.rs:255-262`), with a process-local claim per store identity
(`cycle_sink.rs:229-297`). Across processes nothing fences at Lance's commit point; see §6
(durable-rs #10). Nothing below proposes a second writer.

## 1. Why the payload is `Vec<u8>`: there is no resident row to borrow

The substrate offers a borrowable 512-byte row: `NodeRow` is `repr(C, align(64))`, 16|16|480
(`lance-graph-contract/src/canonical_node.rs:837-848`), 32 × 16-byte slots (`:918-923`),
`NodeRowPacket::as_le_bytes` lends `&[NodeRow]` as bytes (`:1873-1899`) and
`node_rows_from_le_bytes` reads a 64-aligned `FixedSizeBinary(512)` buffer back in place
(`:1929-1951`).

The write path never reaches it, because the owner does not hold rows:

- `MailboxSoA<N>` is column arrays (`energy`, `edges`, `qualia`, `meta`, … `[T; N]` and
  `Box<[u64]>` planes, `mailbox_soa.rs:58-230`). Its own comment says the style lanes are
  held as columns, "NOT a deprecated symbiont `Vec<NodeRow>`" (`:155-160`).
- No production type implements `SoaEnvelope` except `NodeRowPacket`
  (`canonical_node.rs:1860`; the other two impls are tests in `soa_envelope.rs:303,357`).
  `MailboxSoA` does not, so `mailbox_owner()` is never stamped by a real owner.
- The only `NodeRow`-backed owner, `symbiont`'s `Vec<NodeRow>` (`symbiont/src/kanban_loop.rs:56-62`),
  is deprecated and drives no writer.

So the descriptor contract written in `batch_writer.rs:30-39` ("`P` is a DESCRIPTOR … the sink
reads them through `NodeRowPacket::as_le_bytes` at flush time") has nothing to read from.
`SweepSlot::payload: Vec<u8>` (`persist_sink.rs:193`) and `BatchWriter<Vec<u8>>`
(`cycle_driver.rs:358,404,661`) are the honest consequence. The one descriptor test
(`DirtyRange`, `mailbox_soa.rs:1828-1832`) never reaches a sink. This confirms
`08-memwal-vs-batchwriter.md` §"Correction" on current main.

## 2. Every copy of a payload byte on the durable path

For one artifact cast through the only library composition that reaches Lance
(`lance-graph-dt64-lance` `MapLog`, §4):

| # | where | copy | needed for |
|---|---|---|---|
| C0 | `LaneValues::payloads` collects all values into one `Vec<u8>`, then copies each 512-byte chunk into a fresh `Vec` (`lance-graph-dt64-lance/src/lib.rs:138-152`); tile and marker casts encode once (`:647-679`) | 1–2 | encoding from the owner's typed values; one copy is the snapshot |
| C1 | `seal_cycle`: `let frozen = casts.clone()` (`cycle_driver.rs:459`) | 1 full | retry cache for `ResubmitFrozen` (`:222-225`) |
| C2 | `freeze`: `image.insert(s.row, s.payload.clone())` (`persist_sink.rs:381`) | 1 per landing | builds the coalesced image; the landing keeps its own payload too |
| H | `content_hash`: FNV-1a byte by byte over every payload (`persist_sink.rs:401-429`) | read, no copy | durable idempotency key `(cycle, batch_hash)` |
| C3 | `build_batch`: `FixedSizeBinaryBuilder::append_value` for each image row (`cycle_sink.rs:556-566`) | 1 per image row | Arrow needs an owned buffer |
| — | landing payloads are read only for the 512-byte ABI length check (`cycle_sink.rs:529-534`) and written as NULL (`:552`) | — | — |
| C4 | restore: `scan_image` → `payload.value(i).to_vec()` into a `BTreeMap` (`cycle_sink.rs:1200-1235`) | 1 per row read | read side only |

At peak, before the commit returns, the same payload is resident three times (the landing,
the retry clone and the image), and a fourth time in the Arrow builder.

### Which copies are necessary

- **One copy for snapshot isolation is necessary** once sealing runs on a background task:
  the owner keeps mutating while the writer seals (`cycle_writer.rs:13-20`), and
  `DetachedCycleBatch` is defined as "a snapshot, never a borrow of live mutable SoA"
  (`persist_sink.rs:349`). The only alternative is to block the owner for the seal, which the
  background writer exists to avoid.
- **That copy and the Arrow copy can be the same copy.** `FixedSizeBinary(512)` buffers are
  64-byte aligned (`canonical_node.rs:1914-1918`). Writing each dirty row once into such a
  buffer gives the snapshot, the Lance input and a buffer `node_rows_from_le_bytes` can lend
  back. C0 + C3 collapse to one copy.
- **Durable replay needs the frozen bytes kept until the outcome is known**, but not a second
  copy: `ResubmitFrozen` resubmits the same batch, so an `Arc` of the one buffer is enough. C1
  is historical overhead.
- **The fold clone C2 is historical overhead.** The per-row fold only has to pick which cast's
  payload wins. Its key is `row_of(owner)`, injective by the ownership rule (entry
  2026-09-23, "contended-row fraction 0"), so for the 1:1 model the image is the landings.
- **The hash is necessary in function and dominant in cost**: 55–65 % of `freeze` at 64k × 512 B
  (entry 2026-09-23: 61 400 of 109 000 µs scrambled, 43 900 of 66 700 µs ordered). Every figure
  in this entry above a few hundred µs is over the P0 latency bound: it is cited as the defect
  the copies cause, never as an acceptable cost. Changing FNV changes
  the key existing stores reconcile against, so it is a separate decision, not a copy to remove.
- **64k heap `Vec<u8>` allocations per cycle** come from the missing row store (§1), not from
  any durability requirement.
- **C4 is a read-side copy**; `scan_image` could lend `&[NodeRow]` from the decoded buffer
  (one decode if Lance compressed the column, per `canonical_node.rs:1921-1923`).

## 3. Native writer vs MemWAL — the measurements, and what they compare

Original measurements: `.claude/plans/wal-shootout-v1.md` §2a–§4a and §8 (harness
`lance-graph/tests/wal_common/mod.rs`, example `lance-graph/examples/wal_shootout.rs`), and
D-MW-P2 in `.claude/temporal/08-memwal-vs-batchwriter.md` (raw `ShardWriter::put`, 5,000 rows,
0-or-all under SIGKILL).

| property | L = `LanceCycleWriter` | M = lancedb MemWAL | equal? |
|---|---|---|---|
| row geometry | frame + N landing + N image rows, `FixedSizeBinary(512)` | the same rows plus `pk: Int64` (`wal_common/mod.rs:100-109,183`) | yes, plus one column |
| pre-write work timed | `frozen()` builds casts and runs `freeze` inside the timed call (`wal_common/mod.rs:64-78`) | the same `frozen()` and `m_batch` | yes |
| durability | process crash, local FS; atomic per cycle (§2a V1) | same, only with `durable_write = true` (§2a V2 disable run) | yes, process crash only; no fsync or power-loss claim on either |
| publication horizon | a sealed Lance version every reader can open (§2a V4) | visible to the writing handle; others after flush or WAL replay; base after compaction (§2a V4, §3b) | **no** |
| recovery | none needed; the manifest is the record | replay by opening a shard writer (§2a V1/V2) | **no** |
| idempotency | reconcile `(cycle, batch_hash)` (`cycle_sink.rs:866-904`) | upsert dedup by `pk` (`wal_common/mod.rs:207-215`) | equivalent result, different mechanism |
| maintenance | none run; files and scan grow per version (§8) | none run; WAL never removed, ~2× disk (§3a, §4a) | both unmaintained |

Results that hold under that comparison:
- Per commit, M at a 10 000 µs flush interval is faster than L from 1,024 casts per cycle
  (5 400 vs 8 500 µs; 34 000 vs 76 000 µs at 8,192) and slower at 64 (7 000–8 000 vs
  3 500–4 800 µs) (§3a). At the default 100 000 µs flush every M write waits ~95 000 µs. At DR64
  sizes (1–64 tiles) L is faster at p50 and p99 in all three runs (§8). All of these are over
  the P0 bound for a seal; the comparison ranks two failing paths.
- The soak (§4a) ran before the session cache cap (D-WAL-4/5, §7), so L's p50 growth from
  5 800 to ~10 500 µs over 1,649 versions is not separated from the uncapped manifest cache. No
  capped soak exists.
- M's numbers are not for the same guarantee: an acknowledged M write is not visible to
  another reader until a flush. Matching L's sealed horizon on M needs a flush per cycle,
  which no arm measured.
- **No measurement isolates the writer's own copies.** L's commit time includes `freeze`
  (fold + hash) and the Arrow build; the only split is the in-process `freeze` table above
  (no Lance I/O).

Decisions on record: D-LNC-7 keeps L as default and MemWAL as an option (§7);
D-DR64-WAL-1 routes DR map advances through L behind `CycleWriter` (§8).

## 4. Writer entry points and their actual callers

Production here means a library or binary target, not `tests/`, `examples/` or `#[cfg(test)]`.

| entry point | production callers |
|---|---|
| `BatchWriter::cast` (`batch_writer.rs:132`) | `owner_adapter::emit_bootstrap_intent` (`owner_adapter.rs:92-101`), `MailboxSoA::cast_on_behalf` (`mailbox_soa.rs:804-811`, feature `with-planner`), `restage_held` (`cycle_driver.rs:404`) |
| `emit_bootstrap_intent` | `cycle_driver::cognitive_pass` (`:726`), reached only from `run_cognitive_work*`, which have test and example callers only |
| `cast_on_behalf` | tests only (`mailbox_soa.rs:1820-1903`) |
| `collect_casts` / `seal_cycle` / `run_cycle` | supervisor library; callers are supervisor tests, `examples/measure_wal_curve.rs`, `jc/examples/dav_active_observation_probe.rs`, thought-git tests |
| `cycle_writer(...)` (`cycle_writer.rs:274`) | constructed in tests only (dt64-lance tests, `drf-focus-probe` tests, supervisor tests) |
| `CycleWriterHandle::try_submit` | `lance-graph-dt64-lance` `MapLog::submit` (`lib.rs:615-632`) — **the only library composition reaching Lance** |
| `MapLog::create` / `resume` | no caller outside `lance-graph-dt64-lance`'s own tests |
| `LanceCycleWriter::open` (`cycle_sink.rs:329`) | tests and examples only (11 files) |
| `impl WalSink` | `LanceCycleWriter`; `lance-graph-codegraph/src/lab_wal.rs` (lab, in-memory); the rest are test fakes |
| `WalMaintain` (EXO-511 spec, `.claude/plans/exo511-compaction-middle-ground-v1.md:88-89`) | not in code |

`cognitive-shader-driver/src/engine_bridge.rs:838` `persist_cycle(bs, row, bus, style)` is a
different function (a BindSpace meta write), not this path.

**No binary constructs a `LanceCycleWriter` or a `CycleWriter`.** The one library that composes
them is `MapLog`, and its payloads are encoded DR map tiles and lane values
(`lance-graph-dt64-lance/src/lib.rs:28-49`), not `NodeRow`s. The cycle/owner path
(`MailboxSoA` → `BatchWriter` → `seal_cycle`) has no production caller at all.

## 5. What convergence would be, without a new writer, WAL, identity or carrier

The target is one owner-backed store, address-native registered mutation, and one lawful
durability boundary per cycle store. The pieces exist and are not joined:

1. **Owner-backed rows.** The owner's resident store has to be readable as the canonical row
   (`NodeRow` / `SoaEnvelope` with a real `mailbox_owner`), or as registered lanes the way #2160
   reads them (`identity[index].key : value`, nothing materialized). Today neither
   `MailboxSoA` nor `MapLog` exposes its state that way, so every cast copies.
2. **A cast is an address.** `(owner, row or lane address, cycle)`. The owner is already on the
   cast (`batch_writer.rs:135`); the row is already a function of the owner
   (`cycle_driver.rs:387`). Only the payload type changes. `SweepSlot`, `CycleFrame`,
   `WalSink`, `CycleWriter` and `LanceCycleWriter` stay.
3. **One copy at the boundary.** The sealer copies each dirty row once, at seal time, from the
   owner's store into the 64-aligned `FixedSizeBinary(512)` buffer that `build_batch` hands to
   Lance. That buffer is the snapshot, the hash input, the retry handle (`Arc`) and the restore
   view. This removes C1 and C2, merges C0 and C3, and leaves the hash as it is.
4. **Seal-time read under the owner's borrow.** This is the one real ordering question: the copy
   must happen while no owner write is in flight for the cycle, i.e. at the point
   `collect_casts` already runs (`cycle_driver.rs:357`), before `try_submit` hands the batch to
   the background writer. After that the writer never touches the owner (as today).

## 6. Cross-reference: durable-rs #10 (D2-R10, merged) — the boundary is one writer per PROCESS

AdaWorldAPI/durable-rs#10 (`docs/d2r/10-authority-closure.md` §3, two-process probes against
this `LanceCycleWriter`, lance-graph `075602c`, Lance 15.0.0, local FS) changes what §0 may claim.
Read at source; graded as that document grades them.

- **The single-writer guarantee in §0 is per process only.** `WriterClaim` is process-global
  (`cycle_sink.rs:274-289`), the fence compares against a cached head and its fast path does not
  read (`:855-872`). D2-R10: "Every fence in the stack today is above Lance's commit point. None
  is at it." (§3.1, IN SOURCE).
- **Lance rebases a stale Append instead of refusing it.** Append vs Append is compatible
  (`conflict_resolver/check.rs:610-621`) and `max(num_retries, 1)` attempts always rebase
  (`transaction.rs:368-372`). So two processes writing the same cycle both land (OBSERVED, C1
  8/8 rounds at v2 and v3), and the stale writer is told `Committed` (C1, C2, C3, C7).
- **The restore reads the loser.** `scan_sealed` hands both writers' landings to `restore` (C6),
  and the last-write-wins fold applies the loser's payload in every round (C9). That fold is the
  same `BTreeMap<u64, Vec<u8>>` image this entry lists as copy C2/C4: it is not only overhead, it
  is where a non-authoritative cycle wins.
- **The hash stays necessary, and for a second reason.** Lance's
  `with_append_idempotency_property` refuses a same-key loser at the commit point (I1, I3) but
  answers `Dup` to a different payload under the same key (I5). The `(cycle, batch_hash)` key in
  §2 is what tells a duplicate from a conflict; it cannot be removed when the copies are.
- **Retention is a correctness input, not maintenance policy.** Idempotency needs the transaction
  history from the submitter's read version onward (I6 fails closed when it is cleaned up), and
  a retry must carry its original read version (I7 republishes otherwise). Authority by
  publication position needs the publishing versions kept (C8). `WalMaintain` (§4, spec only)
  must therefore never clean versions above the minimum outstanding read version.

What this means for §5: "one lawful durability boundary per cycle store" is not yet true across
processes. D2-R10's rows W-1 (the writer compares the landed version with `base + 1` and reports
non-authority), W-2 (restore filters non-authoritative frames) and W-3 (append idempotency keyed
by cycle, pinned to the frame's base) put the fence AT Lance's commit point without a new writer,
WAL or coordination service, which is the constraint EXO-555 sets. They are prerequisites of the
convergence, and W-3 fixes the one-copy boundary's read version to the frame's `base_version`.
They belong to EXO-552 and are not built here.

## OPEN

- Which owner type becomes the row store: `MailboxSoA` (columns, would need a row reading or a
  lane registration) or a `NodeRow` store under the mailbox. This is a design decision, not
  decided here.
- Whether `MapLog` (DR tiles) should adopt the same one-copy boundary or keep its own encoding.
  Its payloads are not `NodeRow`s.
- No measurement isolates the copies inside L's commit; the probe that would is a split timer
  around `freeze`, `build_batch` and `raw_append` on the same N as §3a.
- No capped-session soak of L; no M arm with a flush per cycle (the L-equivalent horizon).
- `WalMaintain` (compaction) is specified, not built; L's file count and scan time grow per
  version until it is.
- `BatchWriter::board` is never cleared (`batch_writer.rs:102,135`; only `pending_payloads`
  drains at `:179-181`), which `08-memwal-vs-batchwriter.md` already recorded. Still unbounded.
- `SoaEnvelope`'s doc says a cast is `&mut` on the owner (`soa_envelope.rs:159-161`);
  `cast_on_behalf` takes `&self` on the owner and `&mut` on the writer (`mailbox_soa.rs:804-811`).
  The compile-time exclusion the doc describes does not exist on that path.
