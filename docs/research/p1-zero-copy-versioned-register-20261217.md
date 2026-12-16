# P1: Zero-Copy Virtual Relations over Replayable Versioned Immutability

**Status:** RESEARCH ONLY. No implementation, no PR, no ownership changes.
**Pin:** `AdaWorldAPI/lance-graph@d97ab78b5dd0cb570b72cfd4a337c5a32cbd57e2` (re-verified as current main, 2026-12-17; unchanged since the previous note). All citations read at the pin.
**Reconciles:** `p1-glove-funnel-rebased-20261217.md`, `p1-virtual-cube-over-register-20261217.md`, EXO-547 (P1 unchanged), EXO-555 thread, TORQUE T-2026-12-15-2.
**Central hypothesis under test:** one authoritative, append-addressed, replayable versioned register suffices for zero-copy virtual relational bags, simultaneous borrowing, native continuation and deterministic historical execution, with no second relational population.

---

## 1. Architectural baseline — the simultaneous-borrowing chain

The register: intake appends ordinals (`Table::append` → `append_rows`, intake `lib.rs:1441`); DR owns key→position (`MapTable`, tile logs); presence/liveness define membership; the glove interprets virtual bags over borrowed lanes; the funnel executes registered `MethodBinding` effects over the same addresses; correspondence stays positions; the version names the execution context.

The simultaneous-borrowing primitives, read together:

| primitive | what it atomically establishes | pin |
|---|---|---|
| `LaneBinding::check_bound` | frame (data version) + route + rev + basis digest + per-lane space/scope, one refusal before any borrow | `dt64/lane.rs:737-753` |
| `borrow_all_present` | ONE check → every bound lane **with its presence plane** at the just-admitted address; nothing allocated | `lane.rs:701-713` |
| `borrow_all_at` | caller-held positions admitted iff `under` is the current seal; order/repeats kept | `lane.rs:862-879` |
| `borrow_all_selected_present_bound` | ONE check → source-witnessed selection positions + all lanes + planes | `lane.rs:884-899` |
| #2160 | ordinal register law: `identity[index].key : value`, law lanes, position lists | merged; exercised by all above |
| #2332 | positional `lane_of` + `BasisDigest` — no string on any hot path | `intake/lib.rs:385-398` |
| #2345 (hg5) | the register shape executed: bag ordinals, repeated premise = second ordinal counted twice, decode at the edge only | `planner/tests/hg5_native_correspondence.rs` |

**VERIFIED-IN-CODE.** The composition chain binding → simultaneous borrow → native fold is the EXO-496/`xlog/tests/support/method.rs` precedent (`:254` borrow_all_present → `FieldLanes` → R2IL `run`), carried with no per-occurrence persistent storage beyond the register itself.

Zero additional per-occurrence storage for relational interpretation: holds for the read path. A relation is owner binding + two endpoint field addresses + coordinate-space identity + presence/liveness algebra + versioned ordinals. `Rel.cols` is a *resolved-position cache* of an authoritative read (previous note §1), not content authority.

## 2. Zero-copy relation declaration

### 2.1 Three domains, kept distinct — coordinate compatibility proven by refusal

- **Occurrence ordinals**: append order; position of a row = `tile_ordinal · 256 + local` of its key's placement (intake `lib.rs:1043-1048`). Ordinal continuity is *enforced*: a tile extension that renumbers is refused (`LocalMap::extends`, `dr.rs:1326-1331`; intake `tile_changes` `lib.rs:1648-1652`).
- **Entity coordinates**: the DR local position a key maps to. In intake, occurrence ordinal == the key's coordinate by construction (placement records append order into the tile map).
- **Dictionary codes**: DT `CodeTable` codes, one space per text column, codes start at 1, 0 = absent (intake `:259-284`). **Codes are not positions**: a text lane holds codes; joining a text-code lane as a relation endpoint fails closed, because `Cube::new`/`add_set` resolve endpoint ids through the tile map and an unplaced id is `CubeRefusal::Locate` (`cube.rs:711-721`).

**VERIFIED-IN-CODE.** Treating codes as coordinates is refused, not misread.

### 2.2 `Cube::rebase` × DR `extends` × the borrows — the joint answer

- `Cube::rebase` (`cube.rs:2103-2134`): admits a new frame iff every tile's new map **purely extends** the old (`Renumbered` otherwise, cube unchanged); the old side is read *through the append-only index* — "the cube keeps no copy of it" (:2104-2106); caches are dropped (:2124-2132); a single-tile cube's `n` grows with the map (:2116-2119).
- `borrow_all_at` refuses pre-append positions (`LaneRefusal::Frame`, `lane.rs:851-854, :870-871`).
- Together: domain growth under append is admitted exactly when ordinals never renumber, and every pre-append reference refuses. **VERIFIED-IN-CODE.**

### 2.3 `Rel.cols` elimination

Feasible as *declaration*: relation = (owner `LaneBinding`, field_x, field_y); membership = `live ∧ present(x) ∧ present(y)`; occurrence identity = owner ordinal; endpoint resolution = DR `local()` per occurrence at scan, or cached keyed to (frame, owner space). The translation point is authoritative either way: DR is the only key→position authority. **EXISTING-BUT-UNCONNECTED** — no constructor today declares a relation from an owner binding; `Cube::new` consumes caller tuples (`cube.rs:595-624`, `rel_with` :2315-2330), which is what puts content authority in the caller. This is M1′ of the previous note, unchanged and now sharper.

**Visibility of newly appended occurrences without cube-local mutation:** for the *domain*, `rebase` grows `n` (VERIFIED-IN-CODE). For the *relation's rows*, today's cube still needs its own `add_edge` — under the corrected architecture the declared relation re-reads membership from the owner, so appended occurrences are visible at the next read under the new frame. That visibility path is **INFERRED** (follows from the declaration design; unwitnessed because M1′ is unbuilt).

## 3. Replayable versioned immutability — the dependency audit

The distinction the code itself draws: `FrameStore::check` = current-only, refuses stale with the *named* revision that moved (`SourceChanged`/`MapChanged`/`CoordinatesChanged`/`FrameResealed`, `dr.rs:467-484`); `FrameStore::issued` = "the key for reading history" — does not require currency (`dr.rs:440-449`). The doc at `dr.rs:426-428` states the intent: "a version-keyed reader such as `MapTable::map` still answers [stale frames], at their own version."

For \(R_v = f(DR_v, Register_v, Presence_v, Live_v, Binding_v)\), per dependency:

| dependency | state across V+n | class |
|---|---|---|
| DR mappings | tile logs append-only, "nothing here is updated in place" (`dr.rs:708`); `MapTable::map(old_frame, tile)` executes at the frame's own version via `issued` (`dr.rs:1228-1231`); no compaction (EXO-256, `dr.rs:1136-1139`) | **VERIFIED-IN-CODE — historically executable** |
| Lane contents | append-only `Vec`s; no update-in-place path exists (update = delete+append) | **VERIFIED-IN-CODE — immutable prefix** |
| Presence planes | set at append, never cleared; `delete_key` touches only the live bit (`intake/lib.rs:1257-1264`) | **VERIFIED-IN-CODE — immutable prefix** |
| **Live plane** | **overwritten in place by `delete_key`**; the deletion event is recorded nowhere version-keyed (`advance_data(Vec::new())` — no map change, no log entry) | **FALSIFIED for historical replay — irreversibly overwritten.** Intake's own `SelectionRef` doc admits it: "the live plane after a delete is not versioned per row, so an old selection would not replay what it kept" (`lib.rs:510-513`) |
| Dictionary (codes) | `CodeTable` generations append-only; `code`/`key` read the generation in force at the frame's version (`dr.rs:1508-1522`); a code change advances the bound frame store so no lane frame stays current by accident (`dr.rs:1411-1416`) | **VERIFIED-IN-CODE — historically executable** |
| Registered methods/guards/effects | D5: a classid's behaviour never changes once registered; different re-registration refused (`BehaviourImmutable`); route reads version-keyed (`RouteLog::routed_at`, `dr.rs:163-164`) | **VERIFIED-IN-CODE — immutable** |
| Kept selections/correspondence | append-only version-keyed keep log; `kept` hands the mapping of *its* version (`dr.rs:1162-1177`) | **VERIFIED-IN-CODE — historically readable**; *use* admits current frame only (`dr.rs:1160-1161`) |
| Coordinate spaces / binding revisions | `rel_space` moves on every cube log/refold (`cube.rs:1438-1440`); `check_bound` admits current only (`lane.rs:743-744`) | **current-only by design** |

**A version as a complete immutable execution address:** for DR + codes + content + presence + methods — yes, today. The formula's *executable* half breaks at exactly two places:

1. **FIRST blocker (content): `Live_v` is not reconstructable after a delete.** Deletes are the only in-place mutation in the register, and they leave no version-keyed record. Zero-copy historical execution across V+n is deterministic **iff the interval contains no deletes**. Append-only intervals replay completely from existing structures — no snapshot, no duplicated population.
2. **FIRST blocker (admission): `LaneBinding` admission is current-frame-only.** Historical *reads* of maps/codes execute; historical *folds through the binding* refuse by design (`check_bound` → `Frame`). A lawful historical execution path would need an admission mode keyed to `issued` — a policy/owner decision, explicitly **not proposed here** (it would weaken the staleness refusal that every current path relies on).

## 4. Native continuation — three contribution paths

| contribution | native representation | version behavior | state |
|---|---|---|---|
| genuine incoming fact | authoritative append ordinal (owner, DR tiles, presence+live extended, one version tick) | advance | mechanisms **VERIFIED-IN-CODE**; composition unwitnessed (M2) |
| computed selection | `MapTable::keep` — version-bound **position** list, references not tuples (`dr.rs:1140-1152`), lent via `SelectionSource` (`KEPT_SEL`, intake `:286-339`), consumed by `borrow_all_selected_present_bound` | retain; refused after advance (`Stale`) | **VERIFIED-IN-CODE** per link |
| derived relation | virtual correspondence: degree products / body walks; correspondence exists pre-decode (`start`/`at`, `cube.rs:2165-2183`) | retain; re-derivable under same frame | **EXISTING-BUT-UNCONNECTED** for non-body consumers (M3, narrowed) |

**Do kept selections reach an admitted terminal without PgRows?** The links: kept positions → `borrow_all_selected_present_bound` (lanes+planes+positions, no rows) → `FieldLanes` → R2IL admitted `run` (the method.rs precedent shape; `bag_count_admitted` takes the admitted `MethodBinding`, xlog `lib.rs`). Alternatively positions → `Cube::add_set` — note: `add_set` takes **ids and re-resolves them** (`cube.rs:711-721`), so a positions-held caller pays one lookup per id or the set mask is built directly; sets tolerate later growth ("missing words read as zero", `cube.rs:581-585`). Verdict: **EXISTING-BUT-UNCONNECTED** — every link exists and avoids PgRows; no witnessed chain runs kept-selection → admitted fold end to end. PgRows appears only at egress (`rows_of`), never mid-pipeline.

**Fused correspondence consumption outside conjunctive body walks:** body walks already consume correspondence fused (borrowed planes, no intermediate; `body.rs:265-269`, `cube.rs:2286-2293 "never copies or rebuilds"`); join-of-join is deliberately refused (`NotASide`, `cube.rs:993`). For non-body consumers the pre-decode correspondence has no export. **EXISTING-BUT-UNCONNECTED** (M3).

**Bag multiplicity / uniqueness split:** entity keys unique (`DuplicateKey`, intake `:1587-1622`); relation occurrences = ordinals, repeats counted (hg5). **VERIFIED-IN-CODE / VERIFIED-BY-EXECUTION** (hg5 suite).

## 5. Cache discipline — measurement matrix (designed, not run)

Reference path first (zero caches): per-scan DR resolution, no `cols`/`planes`/`mults`. Then each cache as an independently removable optimization that must prove semantic equivalence against the reference. Measure separately:

| measurement | instrument | existing anchor |
|---|---|---|
| persistent bytes per occurrence added by caching | `Rel.cols` = 8 B/occurrence vs 0 reference | `rel_with`, `cube.rs:2315-2330` |
| temporary allocations per admitted fold | allocator window is impossible under `#![forbid(unsafe_code)]` in codegraph — use the Cube counters discipline (precursor header) | `exo547_native_precursor.rs` stats pattern |
| endpoint resolution lookups | count `LocalMap::local` calls per scan | D2-R11 R4: 1,230 vs 0 (the measured contrast) |
| append + rebind cost | `rows_written`, time around `advance_data`+`rebind` | intake counters exist (`rows_written`, `validity_folds`) |
| historical version admission cost | `issued`+`map` at old frame vs `check`+current | `dr.rs:1228-1231` |
| reconstruction cost | re-derive derived contribution under same frame vs read kept selection | keep log |
| visibility of appended occurrences without cube mutation | next read under new frame after rebase | `rebase` :2103 |

**Class: INFERRED** (matrix designed; no runs authorized or performed).

## 6. The P1 witness — minimal design

```text
V17  internal restriction:   LaneBinding + kept selection over the register (current frame F17)
     external composition:   borrow_all_selected_present_bound / borrow_all_at over the SAME
                             register — simultaneous borrowing, one frame
     contribution:           facts → owner append (F18); derived → keep positions (bound to F17)
V18  re-admission:           rebind; every F17 binding/selection refuses (Frame/Stale) — shown
     internal terminal:      bag_count_view_prepared / admitted R2IL fold over the extended
                             (or selection-qualified) register — consumes the contribution
     continuation:           disable control = bypass ONLY the append/keep → terminal differs
replay determinism:          re-execute the V17 fold against V17 state:
                             DR map, codes, contents, presence readable at F17 (issued-path),
                             interval contains no delete → result identical to the original
refusals:                    F17 references against V18 refused by name at each authority
                             (frame, route, space, basis, selection staleness)
oracle:                      independent row-loop count over fixture lanes — may materialize
```

Disable matrix: one control per required authority (frame currency, basis digest, route, space, selection) plus the continuation control; each goes red independently. This *is* T-2026-12-15-2 rebased: the "externally computed native contribution admitted as an operand" is now the append/kept-selection leg; the zero-marginal masking flaw is gone (no product of marginals); the Kill condition (contribution removable without changing the internal result) is tested directly by the bypass control.
**Class: INFERRED** — composition of verified pieces; the witness itself is unbuilt (M2), implementation unclaimed, unauthorized.

## 7. Verdict on the central hypothesis

**Survives falsification for append-only histories; falsified for histories containing deletes.**

- Zero-copy virtual relational bags over one register: supported (M1′ declaration is the smallest missing connection — a constructor + refusal of cube-local mutation, no new carrier).
- Simultaneous borrowing: VERIFIED-IN-CODE.
- Native continuation: facts leg structurally closed (M2 witness missing); derived leg open at M3 (positions out of the walk for non-body consumers).
- Deterministic historical execution: **holds across append-only intervals** from existing structures alone (DR logs, code generations, immutable lane/presence prefixes) — **fails at the first delete**: `Live_v` is irreversibly overwritten and unrecorded (intake `lib.rs:1257-1264`, `advance_data(Vec::new())`), and binding admission is current-only by design (`lane.rs:743-744`).

**First genuinely unavoidable physical recording:** the historical liveness fact. Not a snapshot and not a duplicated population: a delete's occurrence must be *recorded* (the version-keyed fact "row r not live from V_k"), because the live plane's in-place overwrite destroys it. Everything else inspected proved reconstructable from what already exists. The minimal form of that recording — and whether liveness history is in scope at all — is an owner decision (it rhymes with EXO-552's retention questions and with LC-8's restore-as-new-version line; both untouched here).

**Owner boundaries respected:** no new carrier, registry, snapshot, cache-as-prerequisite or ownership change proposed; MailboxFleet/ThoughtCtx untouched; EXO-552 scope (durable claim/apply ordering) referenced, not entered.
