# 2026-12-08 — EXO-555 / EXO-552: write-path convergence onto #2160 (investigation)

**Status:** VERIFIED-IN-CODE (every claim cites the line it was read at, `origin/main`
719c575) · MEASURED (cited, not re-run) · OPEN (listed at the end). Nothing is built.
**D-ids:** none new. Inputs: PR #2160; `.claude/temporal/08-memwal-vs-batchwriter.md`;
`.claude/plans/wal-shootout-v1.md`; entries `2026-09-23-freeze-at-64k-is-hash-and-copy-not-order`,
`2026-09-24-background-cycle-writer-takes-the-seal-off-the-loop`, `2026-10-15-d-wal-shootout`;
AdaWorldAPI/durable-rs#10 (D2-R10).
**Role:** the shared convergence reference for the EXO-555 / EXO-552 sessions (CC, Flow Kimi,
Durable Kimi). Corrected 2026-12-08: §3 (no payload transfer is shown to be necessary), §6 (B3
qualified), §7 (candidate sequence, pending EXO-552). Independent evidence: durable-rs#13
(D2-R11) §8 R1–R4 witness the relational landing by address, with append semantics only.

## 0. The starting authority

DECISION (operator, 2026-12-08, EXO-555 / EXO-552). This is the premise, not a candidate:

- ONE owner: the SoA.
- ONE access contract: `borrow_all` under #2160.
- Execution posture: fire-and-forget. Submission never waits for durable completion.

SCOPE: every representation between the owner and Lance must justify itself against this.
Snapshot isolation, MVCC, copy-on-write, frozen row generations, secondary ownership and new
carriers are out of scope. REVISIT WHEN: the operator says so.

## 1. What #2160 already provides

- **Lending in place after one check.** `borrow_all`, `borrow_all_present`, `_bound` run one
  check, then lend every bound lane from the source; "Nothing is allocated"
  (`lance-graph-dt64/src/lane.rs:642-680`, `:704-736`). `LaneSource::borrow` "must not copy,
  reorder or allocate a lane" (`:50-53`).
- **Staleness is a frame check, not a copy.** `borrow_all_at` admits caller-held positions only
  under the source's current seal (`lane.rs:829-846`). `FrameStore::check` refuses any
  superseded seal and names what moved (`dr.rs:467-484`). The owner moves to a new frame only
  through `advance(&mut self)` (`dr.rs:429-433`), and every lent lane borrows `&'s S`, so a
  mutation cannot overlap a live borrow (compile time), and a frame held across a mutation is
  refused (run time).
- **Law lanes**: a value that follows from a key by rule is never stored (`borrow_law_bound`,
  `lane.rs:775-799`).

## 2. The durable path does not consume the owner through that contract

The only library that reaches Lance is `lance-graph-dt64-lance` `MapLog` (§5). Its lane input:

- `advance_lanes` takes `LaneTile<'a> = (field, tile, LaneValues<'a>, &'a [u64])`: slices the
  CALLER supplies (`dt64-lance/src/lib.rs:163-166`, `:421-451`). It consults only
  `binding.fields()` and `binding.addr(field)` (`:431-436`). No `check_bound`, no frame, no
  source: the bytes enter the durable path without the #2160 witness. The doc states it: "the
  log does not hold landed lane values, so the caller's fold decides what changed" (`:466-468`).
- Each tile is then encoded into owned `Vec<u8>` casts (§3, R0).

`MailboxSoA` is not on this path at all; neither it nor any production type implements
`SoaEnvelope` except `NodeRowPacket` (`canonical_node.rs:1860`). The `MailboxSoA` →
`BatchWriter<Vec<u8>>` → `collect_casts` → `seal_cycle` path has no production caller (§5).

## 3. Every representation between the owner and Lance, and its justification

For one lane tile through `MapLog`:

| # | representation | where | justification found in code | verdict |
|---|---|---|---|---|
| R0 | owned `Vec<u8>` per 512-byte cast | `LaneValues::payloads`: `flat_map(to_le_bytes).collect()`, then a second copy per chunk (`lib.rs:138-152`); tiles and markers once (`:647-679`) | `try_submit` moves `Vec<SweepSlot>` into the writer task (`lib.rs:615-632`). A lane borrowed `&'s S` cannot cross into a background task, so under fire-and-forget the bytes cross the scheduling boundary by move | **the current code moves owned bytes across the scheduling boundary; that is how it is built, not a proven necessity** (see below). The second copy inside `payloads` has no justification |
| R1 | retry clone `frozen = casts.clone()` | `cycle_driver.rs:459` | "an optional retry cache (dropping it and re-staging is equally correct)" (`:421-425`). `MapLog` never resubmits: an unknown outcome poisons the log and recovery is `restore` (`lib.rs:586-594`) | **no consumer on the only composition** |
| R2 | `BTreeMap<u64, Vec<u8>>` image, a clone of every landing payload | `DetachedCycleBatch::freeze`, `image.insert(s.row, s.payload.clone())` (`persist_sink.rs:377-390`) | coalesces casts by row. Under ONE owner with rows unique per cycle (`MapLog` refuses a duplicate tile or lane tile before claiming, `lib.rs:513-521`, `:442-447`) the image equals the landings | **duplicate of R0 on the only composition** |
| R2b | the landing keeps its own payload | `SweepSlot::payload` (`persist_sink.rs:193`) | read only for the hash and the 512-byte length check, then written as NULL (`cycle_sink.rs:529-534`, `:552`) | bytes held twice inside one batch |
| H | FNV-1a over every payload (read, no copy) | `persist_sink.rs:401-429` | the durable reconciliation key `(cycle, batch_hash)` (D2-R9: committed repeats and conflicts; D2-R10 I5: Lance's append idempotency does not compare payloads) | **justified** |
| R3 | Arrow `FixedSizeBinaryBuilder` copy | `build_batch` (`cycle_sink.rs:556-566`) | Lance writes an owned `RecordBatch` | **physical encoding is justified; the copy is not**: arrow-buffer 59.3.3 builds a `Buffer` from an owned `Vec` "without copying" (`buffer/immutable.rs:128-132`) and `FixedSizeBinaryArray::new` takes that buffer (`arrow-array-59.3.3 fixed_size_binary_array.rs:117`). The R0 bytes, laid out contiguously, can become the column by move |
| R4 | restore `to_vec` into `BTreeMap` | `scan_image` (`cycle_sink.rs:1200-1235`), `SealedImages` (`lib.rs:694-700`) | read side; `replay` decodes into `OwnedLaneValues` (`lib.rs:155-161`, `:949`) | read-side, outside the submit path; not judged here |

So, per tile, the bytes are copied up to four times before Lance (R0 twice, R1, R2) and once
more into the Arrow column (R3).

**Corrected 2026-12-08: no payload transfer is shown to be necessary.** An earlier version of
this paragraph said the topology "gives a reason for exactly one transfer". It does not.
`Buffer::from_vec` (R3) can remove the copy after an owned `Vec` exists; it says nothing about
whether that `Vec` must exist. A borrowed lane cannot cross into a background task, which only
shows that the *current* writer needs something it can own. It does not show that the thing has
to be payload bytes. The Durable Kimi session reports (EXO-552, 2026-12-08) that native
descriptor transport was designed and remains unwired. The writer materializes `Vec<u8>` eagerly
because the background writer lacks the owner/source context it would need to resolve at flush
time. That makes it unfinished composition, not evidence for another architecture. Three
contracts stay separate: native addressing, deferred descriptor validity and physical encoding.
Scoped `borrow_all` access is not itself an asynchronous transport, `MailboxLanes` addresses are
publication-socket-scoped, and `NodeRowPacket`'s contiguous row geometry is not `MailboxSoA`'s
physical layout. This entry makes no claim about the transport until the durable convergence
ledger lands.

The cost figures in `2026-09-23` (`freeze` at 64k × 512 B: 66 700–109 000 µs, hash 55–65 %) are
over the P0 latency bound. They are cited as the defect the intermediaries cause, never as an
acceptable cost.

## 4. Native writer vs MemWAL — what the old measurements compare

Sources: `.claude/plans/wal-shootout-v1.md` §2a–§4a, §8 (harness
`lance-graph/tests/wal_common/mod.rs`, example `lance-graph/examples/wal_shootout.rs`); D-MW-P2 in
`.claude/temporal/08-memwal-vs-batchwriter.md`.

| property | L = `LanceCycleWriter` | M = lancedb MemWAL | equal? |
|---|---|---|---|
| row geometry | frame + N landing + N image rows, `FixedSizeBinary(512)` | the same plus `pk: Int64` (`wal_common/mod.rs:100-109,183`) | yes, plus one column |
| timed work | `frozen()` (casts + `freeze`) inside the timed call (`wal_common/mod.rs:64-78`) | the same | yes |
| durability | process crash, local FS (§2a V1) | same, only with `durable_write = true` (§2a V2) | yes; no fsync or power-loss claim on either |
| publication horizon | a sealed version every reader opens (§2a V4) | the writing handle; others after a flush or replay (§2a V4, §3b) | **no** |
| recovery | none; the manifest is the record | replay on writer open | **no** |
| idempotency | `(cycle, batch_hash)` (`cycle_sink.rs:866-904`) | upsert by `pk` (`wal_common/mod.rs:207-215`) | same result, different mechanism |

The resident hot path is not in either arm: both time durable publication. No arm measured M
with a flush per cycle (L's horizon), the soak ran before the session cache cap, and no
measurement isolates R0–R3 from Lance I/O. Every per-commit figure in §3a/§8 is above the P0
bound; the comparison ranks two failing paths. Decisions on record: D-LNC-7, D-DR64-WAL-1.

## 5. Production call graph

Production = a library or binary target, not `tests/`, `examples/` or `#[cfg(test)]`.

| entry point | production callers |
|---|---|
| `LanceCycleWriter::open` / `create_unknown` | none: tests, examples and probes only (`drf-focus-probe`, `lance-graph-dir-sim/tests/land.rs`, dt64-lance tests, supervisor tests, thought-git tests, `wal_shootout`, `exo511_probe`, `canonical_witness_identity_probe`) |
| `cycle_writer(...)` (`cycle_writer.rs:274`) | none outside tests |
| `MapLog::create` / `resume` / `advance_lanes` / `land_if_agreed` | `lance-graph-dt64-lance`'s own tests only |
| `CycleWriterHandle::try_submit` | `MapLog::submit` (`lib.rs:615-632`) |
| `BatchWriter::cast` | `emit_bootstrap_intent`, `MailboxSoA::cast_on_behalf` (tests only), `restage_held` |
| `collect_casts` / `seal_cycle` / `run_cycle` | supervisor tests, `measure_wal_curve`, a jc example, thought-git tests |

No binary target (`cognitive-shader-driver` `serve`/`grpc`, `cognitive-stack`, `symbiont`,
callcenter, probes) constructs a cycle writer. `MapLog` is the one composition, and its own
doc says: "There is one writer by construction: `MapLog` owns the table mutably and submits
through the writer handle it was given; it does not arbitrate between writers" (`lib.rs:23-27`).

## 6. Is B3 reachable through a lawful production entry point?

**Not through any repository-local entry point. That is not proof of enforced exclusivity.** Two independent owners on one store are outside the intended topology (one owner, EXO-555). This section reports what the repository contains. It does not show that the deployment prevents a second process. D2-R10's B3 cases (C1, C2, C3, C6, C7, C9) open two `LanceCycleWriter`s on one store in
two OS processes. Within a process the second open is refused (`WriterClaim`,
`cycle_sink.rs:274-289`), `MapLog` is one writer by construction (§5), and no production entry
point constructs a writer at all. Inside this repository, B3 is reached only by building a
second owner outside the ONE-owner contract. Whether an old and a new process can overlap during
a restart is a deployment question. It stays OPEN and is not answered with a coordination
mechanism.

What D2-R10 still establishes under ONE owner:

- **C5, crash after publication:** a restarted owner resubmitting its frozen batch gets
  `Reconciled`, a different batch `HashConflict`. The single owner's restart is a lawful path
  and is covered by the existing reconciliation; it needs `batch_hash` (H).
- **I6/I7 and C8, retention:** these bind whoever compacts. `WalMaintain` is a spec, not code
  (`.claude/plans/exo511-compaction-middle-ground-v1.md:88-89`).

Not a requirement derived here: distributed writer coordination, fencing between owners, or
D2-R10 W-1..W-4 as prerequisites of EXO-555. Whether a deployment can run an old and a new
process over one store at once (a restart overlap) is a topology fact this entry did not find
in code; it is listed OPEN, not answered with a mechanism.

## 7. Candidate convergence sequence (pending Kimi evidence; nothing built)

This is a candidate, not a plan. Steps 1 and 3 touch no shared transport interface. Steps 2 and 4
change the cast/landing representation, so they wait for the durable convergence ledger (EXO-552)
and must not pre-empt the descriptor transport.

No new writer, WAL, owner, identity or carrier. Each step removes an intermediary or routes
through an existing primitive:

1. **Bytes enter through #2160.** `MapLog::advance_lanes` admits a tile only through the
   owner's `borrow_all_present_bound` / `borrow_all_at` under the current frame, instead of a
   caller slice checked against `binding.fields()`. Acceptance: a tile from a stale frame or a
   foreign source is refused before a version is claimed; a disable run admits it.
2. **Fewer copies (pending EXO-552).** At minimum the second copy inside `payloads` goes. If an
   owned buffer remains the transport, it becomes the `FixedSizeBinary(512)` column by
   `Buffer::from_vec` (R3 copy gone). If the descriptor transport is wired instead, this step
   follows its contract and is not built separately.
   Acceptance: bytes copied per landed tile measured equal to the tile size; the restore
   round-trip unchanged.
3. **Drop R1 on the `MapLog` path.** Acceptance: every existing `MapLog` failure test
   (`NotDurable`, `OutcomeUnknown`, poisoned log, restore) unchanged.
4. **Drop R2/R2b.** The image IS the landings when rows are unique per cycle; the landing
   carries no second copy. Acceptance: `batch_hash` byte-identical on an existing store
   (reconciliation must still recognise old cycles), and the duplicate-row refusal still fires.

H stays. Steps 2–4 change no published byte if step 4's hash check holds; that is the falsifier.

## 8. The virtual tuple bag: #2160 and `xlog::cube` read together

Read at `origin/main` `719c575`: `crates/lance-graph-xlog/src/cube.rs` (lines 500–1510,
1560–1620, 1780–1975, 2040–2240), `cube/lend.rs` (whole file), and the one production
constructor, `lance-graph-codegraph/src/graph.rs` (`edges_of` 382–417, `open` 582–660,
`commit_refresh` 955–1081). `cube/body.rs` and `cube/prepared.rs` were not read.

**How the pieces compose (VERIFIED-IN-CODE):**

| concept | where it lives | what it is |
|---|---|---|
| tuple | row `i` of a relation: `cols[0][i] : cols[1][i]` (`lend.rs:3-4`) | a position in two lanes, read in place; no pair is built |
| bag multiplicity | the same pair at two row positions | counted by `GroupReduce Count` (`program_degrees_under` 1255–1281); `mults` (1226–1246) keeps it at law address `x·n+y`; `planes` (1068–1085) keeps presence only |
| tuple identity | row ordinal under `rel_space(rel)` = `(cube·rel, generation·Δlen)` (1353–) | moves with every logged edge and refold, so a binding over an old row order is refused |
| register addressing | local position, or wide `ordinal·256+local` on a tiled cube (`coord` 947–959) | the cube's frame is re-checked by every terminal (`check_frame` 934–942) |
| ClassView carving | `CubeLanes::lane_of` maps the class basis `FieldRef::predicate_iri` to lane 0 or 1 (`lend.rs:79-99`) | the class view names the columns; `borrow` lends the lane, `borrow_presence` lends `live` |
| registered operation | `bag_count_view_admitted` (1412–1467) | residency, frame currency (caller and cube), rel-space check, `BindStore::admit(MethodRef)`, shape check, then the existing `bag_count`: no copy |

So the relational model is already the bag over lanes: `support`, `bag_count`, `join_size`,
`column_counts`, `reach` and `closure` answer from counts and masks, and `materialize_rows`
(2062–2117) is the one place rows are built, for a caller that downloads them. `join_size`
gives that row count without building one.

**Where it departs from the diagram (SoA owns → `borrow_all` → bag → Cube).** The Cube does
not borrow from the owner. It copies tuples in, owns the copy, and lends the copy out:

| # | materialization | site | semantically required? |
|---|---|---|---|
| T1 | each relation built as `Vec<(u32,u32)>` from the owner's `subject`/`pred`/`object` lanes, one vec per predicate | codegraph `edges_of` 382–417 | **No.** A predicate's rows are a selection of the owner's rows. `Rel` already carries a presence plane (`live`, built `all_live` today) that can hold that selection |
| T2 | reverse relations (`RCONF` = `CALLS` with its columns swapped) stored as separate copies | `edges_of` 395–396 | **No** for a pure swap. `join` takes `lcol`/`rcol` and the plane is read with `PairDir`, so a swap is a parameter, not data |
| T3 | `NODE` = the diagonal `(p,p)` for every position, stored | `open` 609 | **No.** It is the identity over the map: derivable from `n` |
| T4 | `rel_with` copies the tuple slices into the cube's own `cols` after a map lookup per id | cube 2172–2198 | **Only the placement is.** Global → local is the one inversion the substrate allows, and its output is a position table. In codegraph, coordinate == position == the cube's global id (`open` 612–615), but the owner's `subject`/`object` lanes hold *interner* ids, and the interner also holds non-symbol texts. `Positions::of_id` (`graph.rs` 105–120) is that position table: it stays. What goes is the per-relation copy of the mapped pairs (corrected 2026-12-08, Codex review on #2333) |
| T5 | `CubeLanes` lends the cube's copied lanes through `LaneSource` | `lend.rs` | Inverted direction. Under one owner the Cube is a borrower; the owner's own `LaneSource` lends |
| T6 | `DeltaLog` per relation, `add_edge`/`stage`/`commit`, merged on read by `refold` | cube 1582–2049 | **The semantic need is real; the carrier is a duplicate.** `commit_refresh` writes the same change twice: into the cube's log (1007) and into the owner's lanes (`drop_crate` + `append`, 1034–1035). Incremental closure needs to know which rows changed, and the owner's mutation (a dropped crate's rows plus an appended range) already says that |
| T7 | `planes` (presence bit matrix), `mults` (`n²` counts) | 1068–1085, 1226–1246 | **Yes**, as physical encodings of the same bag: `reach` needs row-addressed adjacency, and a free-column restriction needs multiplicity at the law address. Both are caches keyed to `rel_space` and dropped on every change. They own no fact the lanes do not hold |
| T8 | `eval`/`set_mask`/`support` return `Vec<u64>` masks | 646–697, 1285 | Yes: terminal answers, not inputs. The doc says no computed mask crosses a terminal |
| T9 | `materialize_rows` builds `Vec<(u64,u64,u64)>` | 2062–2117 | Only when a caller asks to download rows; every count answer has a terminal that builds none |

**One real constraint, already handled by #2160.** The owner's row order is not stable:
`drop_crate` + `append` moves a crate's rows to the end. A borrowed bag therefore cannot keep
row ordinals across an owner mutation. That is what `CoordSpace` and the frame checks in
`borrow_all_at` already express: the space moves, an old binding is refused, the reader binds
again. The Cube's private base + log exists partly to keep its own row order stable instead.

**Convergence (proposal; nothing built, no new representation):**

1. A relation is two borrowed owner lanes plus a presence mask (the predicate selection), bound
   through `LaneBinding::borrow_all_at` under the current frame. `Rel` keeps its shape, but its
   columns become borrows read through the one position table: in codegraph the owner's lanes
   hold interner ids, and `Positions::of_id` maps them to cube coordinates (the `$i` of the
   global → local inversion). Borrowing the raw lanes without it would read interner ids as
   coordinates. A lane is borrowed unmapped only where it already holds coordinates. T1, T3 and T4's copy go.
2. Column order is a parameter (`lcol`/`rcol`, `PairDir`), never a stored copy. T2 goes for pure
   swaps.
3. The cube's relation space is the owner's `CoordSpace` from the binding, not
   `(cube·rel, generation·Δlen)`. Identity then belongs to the owner, and T5 is no longer
   needed: readers borrow from the owner directly.
4. The incremental-closure delta is read from the owner's mutation (dropped and appended row
   ranges), not from a second stored log. `stage`/`check_commit` (address resolution, see 8b)
   and `stage_closure`'s semantics stay; only the second stored copy of the landed edges goes.

Acceptance for each: every existing cube and codegraph oracle unchanged; the bytes the cube
holds after `open` measured as zero lane bytes for codegraph (planes/mults excepted, built on
first read); a disable run that re-introduces the copy shows it.

### 8b. The funnel: what the landing resolves today

§8 reads the glove (lanes presented as tuples). The other direction, a contribution landing
in the lanes, is asymmetric: an inbound tuple may carry contributions to several native
addresses, with their own multiplicity and order. The four questions, against code
(`xlog/src/wide.rs` 415–517, `cube.rs` stage/commit, codegraph `edges_of`/`commit_refresh`):

| question | what exists | where |
|---|---|---|
| which contribution → which destination lane | **dissection happens before the cube**, in the producer: one owner row with `pred = calls` lands in `CALLS`, `RCONF` and `RPOSS`; the cube is handed `(RelId, EdgeOp, src, dst)` already split | `edges_of` 391–411; `stage` 1798– |
| which native address | **a coordinate per value, no row.** `coord_in` resolves each id to its coordinate under the staged layout and refuses renumbering. The contribution targets no owner row: the log is keyed by the `(src, dst)` VALUE | `stage` → `coord_in` 977–997; `DeltaLog` 418–423 |
| multiplicity: repeat, aggregate or dedupe | **one fixed rule, not a registered method**: ADD +1, RETIRE −1 floored at 0, counted per `(src, dst)` value (`fold_counts`, pinned by `refold_is_a_multiset`). A retire removes "one occurrence" without naming which: of two call sites with the same pair, which one left is not recorded. `BindStore::admit` gates only the `bag_count` read (§8), never a landing | `wide.rs` 474–495, 697–711 |
| order | append order = version order in the log; `commit` logs in the given order. **`refold` then re-sorts into ascending `(src, dst)`** through a `BTreeMap`, so the base's row order after a refold is value order, not arrival order and not the owner's order | `wide.rs` 502–517 |

Consequences for §8:

- **T6 is corrected.** `stage`/`check_commit` IS the funnel's address resolution (layout
  extension, refusal before mutation, the order of a batch) and stays. What is redundant is
  only the landed result stored twice: once in the cube's log, once in the owner's lanes.
- **T10 (new): `refold`** decodes every pair into a `u64` key, counts in a `BTreeMap`, and
  re-materializes sorted lanes. That is the "sort decoded rows" pattern the substrate refuses
  (row order belongs to the owner's coordinates). It is explicit-only (codegraph `refold`
  1073–1081), not on a query path.
- **The open landing questions are semantic, not mechanical:** whether a contribution names
  an owner row (and so a retire names which occurrence) or only a value; and whether the
  repeat/aggregate/dedupe rule belongs to the method registered for the relation rather than
  to one fixed fold. Neither is decided here.

## 9. XLOG's two directions: glove and funnel

The question in this section: do the cube, the lane bindings, the address contracts and the
registered methods already carry enough information to dissect and land a contribution?
They are not two owners, two writers or a transaction. The SoA owns; `borrow_all` is the
access; landing stays fire-and-forget into the owner's ordered lanes.

**Glove (inside out), as built.** The owner's lanes are bound under a frame
(`borrow_all_at`). Each row is a tuple at its ordinal, and the cube's terminals fold over
masks and counts. One materialization is the cube's own copy (§8 T1–T5). Otherwise the
glove is address-native end to end.

**Funnel (outside in): the one production path, traced.** There is no production caller of
`add_relation` or `materialize_rows` (only tests); the production landing is codegraph refresh
(`graph.rs` `prepare_refresh` 734–889, `commit_refresh` 955–1039):

| step | what is known there | what is passed on | loss |
|---|---|---|---|
| F1 owner change | the crate's old rows (`krate[i] == kid`) and the fresh rows: **a row-range replacement** | — | none |
| F2 `edges_of` (old and fresh) | per owner row `i`: its predicate, so its destination relations, and its two positions | `Vec<(u32,u32)>` per relation | **L1: the owner row `i` is dropped.** Dissection happens here and is correct (the predicate decides the destination), but the contribution keeps no origin address |
| F3 `keys` + `diff_sorted` | the two pair multisets | sorted `u64` keys, gone/came | **L2: a row-range replacement is recomputed as a value multiset difference.** Pairs present in both cancel, so "which row" can no longer be answered |
| F4 `ops` | value pairs, retirements then additions, each ascending by `(src,dst)` | `(RelId, EdgeOp, src, dst)` | **L3: the order is value order**, chosen to match `refold` |
| F5 `stage` / `check_commit` | each id → coordinate under the staged layout (`coord_in`), extension checked, refusal before mutation | `StagedEdges` | none: this is the address resolution, and it is native |
| F6 `commit` → `DeltaLog` | coordinates per value | the log | **L4: a second stored copy** of what F1 lands in the owner |
| F7 owner lanes | `drop_crate` + `append` | — | none: the ordered native landing |
| F8 `refold` (explicit) | — | `BTreeMap<u64,u32>` → sorted lanes | **L5: decode, count, re-sort** (§8b T10) |

**Is each loss necessary?**

- **L1/L2: incomplete, not necessary.** The landing needs only "these owner rows were
  replaced by those owner rows". F1 already holds that as a row range, and the destination
  relation of every row is a function of its own predicate lane, so a mask per destination
  over the owner's rows is the dissection. Pairs, `u64` keys and a sort are not needed. The
  multiset difference earns one real thing: unchanged pairs cancel, so a closure is not
  recomputed for them (`stage_closure`). That is a refinement a mask difference over the same
  rows also gives.
- **L3/L5: incomplete.** The order the substrate owns is the owner's row order: crate
  order, append at the end. Value order is imposed by `refold`, and F4 sorts to match it.
- **L4: incomplete.** It exists because the cube holds its own lanes (§8 T4). Borrowed lanes
  leave nothing to log twice.
- **Multiplicity: semantically open, not mechanically blocked.** Today one fixed fold applies
  (ADD +1, RETIRE −1 floored at 0, per value). A call graph's two call sites with the same pair
  stay two because they are two owner rows. A row-native landing keeps that by construction,
  and a retire then names a row instead of decrementing a count. Whether another relation
  should aggregate or dedupe is a property of its registered method. No registered method
  declares it today: `BindStore::admit` gates only the `bag_count` read.
- **Joined tuples:** the information to dissect them exists one step before it is thrown away.
  `materialize_rows` holds each joined row as a pair of row positions `(i, ir)` into the two
  relations' lanes (2107–2111), plus the bucket permutation `start`/`at`. Then `key()`
  decodes them to global ids. Landing a join result needs those positions, the permutation and
  the destination's class basis. `CubeLanes::lane_of` already maps a basis predicate to a lane.
  It does not need the decoded `(u64,u64,u64)`.

**Where the durable boundary sits (EXO-552).** The funnel ends at F7, the owner's lanes.
Publication is downstream of the owner: a sealed cycle hands the owner's tiles to `MapLog` (§2,
§7 step 1). That is where `Vec<u8>` appears (R0, `LaneValues::payloads`). EXO-552's findings
(B3, append idempotency, retention) apply at that boundary, and only there. Nothing in F1–F8
waits on publication or needs isolation from it: landing is resident and fire-and-forget, and
durable completion is a later, separate fact.

**Summary of loss points:**

- **Funnel:** every loss is an incomplete use of the contract. None is a semantic
  necessity.
- **Glove:** the losses are the cube's private copy (§8 T1–T5).
- **Durable boundary:** the payload copies R0–R3 (§3).
- **Open by design:** only a relation's multiplicity rule (keep, aggregate or dedupe). It has
  no registered home yet.

## 10. One address correspondence, both directions

The model: resolve a key to a position once, then read `lane_a[index_a[i]]`,
`lane_b[index_b[i]]`, … over borrowed lanes. A join builds the correspondence; it moves no
values. Does what exists already express this? Read: `lane.rs` 800–871
(`borrow_all_at`, `borrow_all_selected_present_bound`), `cube/lend.rs`, `cube.rs`
`materialize_rows` 2062–2117.

| operation | contract that expresses it today | status |
|---|---|---|
| key → index | the tile map (`TileMap::local`, `MapTable::locate`) under a sealed frame; the cube resolves each id once (`coord`) | present |
| `lane_x[index_x[i]]`, one source | `borrow_all_at(store, frames, source, positions, under)`: every bound lane plus a caller-held `&[u32]` of positions, **"order and repeats kept"**, refused if `under` is no longer the current seal | present: a one-to-many join is repeated positions, an order is a permuted position list |
| projection | `LaneRequest.fields` (`WideFieldMask`) | present |
| filter | presence planes (`borrow_all_present`), source-issued selections (`borrow_all_selected_present_bound`), cube masks | present |
| join correspondence `(index_a[i], index_b[i])` | `materialize_rows` builds it: left row `i`, right rows `at[start[j]..start[j+1]]` (a counting-sort permutation), 2107–2111 | **built, then discarded**: `key()` decodes both sides to global ids and the function returns `Vec<(u64,u64,u64)>` |
| bag multiplicity | repeated positions in the correspondence; `GroupReduce Count` / `mults` for counts | present on the read side |
| landing by address | — | **absent from the lane contract by design.** `LaneSource::borrow` is read-only and must not copy. Landing is the owner's own mutation (codegraph: `drop_crate` + `append`). No contract hands the owner a correspondence plus destination positions |

**Where the correspondence is lost, precisely:**

1. **The cube's positions are not the owner's.** A cube row is a row of the cube's own copied
   lanes (§8 T4). In codegraph the owner row `i` is already dropped in `edges_of` (§9 L1). A
   correspondence the cube builds therefore indexes its private copy and cannot address the
   owner's other lanes (`lane_b`, `lane_c`).
2. **`materialize_rows` decodes it.** The `(i, ir)` correspondence and its permutation exist,
   then `key()` turns positions back into global ids. A caller then resolves those ids to
   positions again.
3. **Landing re-resolves by value.** codegraph landing re-derives pairs and diffs values
   (§9 L2–L5) where the owner change is a row range.

**Verdict.** For reading, `LaneBinding::borrow_all_at` already is the positional half of the
model, per source: all lanes plus a position list, ordered, repeats kept, frame-witnessed.
`CubeLanes` lends through the same socket. What is missing is not an abstraction but two
connections:

- (a) the cube's relation lanes as borrowed owner lanes, so a cube position is an owner
  position (§8 steps 1–3);
- (b) a join terminal that returns the position correspondence it already computes,
  `(&[u32], &[u32])` per side, instead of decoded keys. Each side then goes to that source's
  `borrow_all_at`.

For landing, the same position lists are the destination addresses. The mutation itself stays
the owner's, and no lane contract writes. Whether the owner's mutation should accept a
position correspondence (and a registered multiplicity rule) is the one open design point.

## OPEN

- `RPOSS` unions three predicates with mixed orientation (`calls` reversed, `implements`
  forward, `may` reversed, plus the dynamic row) into one relation (`edges_of` 395–411). A
  union of differently oriented selections is not one pair of borrowed lanes. Either the
  terminals take a union of views, or this one relation stays a position table. Not decided.
- `cube/body.rs` and `cube/prepared.rs` not read; whether body restrictions or prepared
  operands hold a further copy is unchecked.
- Whether the Cube should carry a lifetime on the owner (borrowed `Rel`) or rebind per
  terminal. This is an API question for the xlog owner, not answered here.
- Whether `MapLog` is the convergence target, or whether the `MailboxSoA` → `BatchWriter` →
  `seal_cycle` path (no production caller) should be retired. Not decided here.
- Restart overlap (two processes over one store) as a deployment fact: not found in code.
- D2-R11 review (durable-rs#13 §8, read against lance-graph 719c575 + #2332):
  - **Binding validity across refold: enforced.** `CubeLanes::space` = `Cube::rel_space`
    (`cube.rs:1353-1363`) moves with every logged edge and every refold, so a row-position
    correspondence is refused after `refold` (`cube.rs:1740`, base re-sorted). Two identity
    domains stay separate: field position → column (schema, #2332) and row position →
    relation state (`CoordSpace`). Neither is a cycle id or a Lance manifest version.
  - **Correspondence before decode: present, then discarded.** `materialize_rows` builds the
    `start`/`at` pointer table (`cube.rs:2082-2098`) and decodes to global ids at the edge
    (`:2099-2104`). The production path from that table to `LaneTile`s is the missing piece.
  - **Multiple occurrences to one destination: no declared semantics.** `act` writes one
    scalar per fired row over a SET population, and on one cell the later `MethodId` wins.
    Bag methods are read-only `PopCount` through `act_over`
    (`mailbox-lanes/src/act.rs:71-87`). A joined contribution that must aggregate or repeat
    into an existing cell has no declaration site. This blocks a funnel into registered
    mutation. It does not block append landing, which is all R1 shows.
  - **SoA owner vs Cube copy: open.** `Cube::new` copies caller tuples into its own lanes. A
    second owner when the source is already an SoA owner.
  - **Authority: `ExecPermit` is a lab permission** with no issuer, version or revocation
    (`r2il/src/binding.rs:140-146`). Map it against Gate / DT64 `BindStore::admit` /
    ClassMethod authority before any production use; do not add a parallel permission system.
- A split timer around `freeze`, `build_batch` and the append, at DR64 sizes, to measure R0–R3
  apart from Lance I/O.
- `WalMaintain` is not built; retention under I6/I7/C8 is unenforced.
- `BatchWriter::board` is never cleared (`batch_writer.rs:102,135`).
- `SoaEnvelope`'s doc claims a cast is `&mut` on the owner (`soa_envelope.rs:159-161`);
  `cast_on_behalf` takes `&self` (`mailbox_soa.rs:804-811`).
