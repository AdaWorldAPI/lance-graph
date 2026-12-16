# P1 rebased on Glove vs Funnel and lance-graph-intake

**Status:** RESEARCH ONLY. No implementation, no PR, nothing pushed.
**Pin:** `AdaWorldAPI/lance-graph@d97ab78b5dd0cb570b72cfd4a337c5a32cbd57e2` (main, 2026-12-16), read from the zipball; every line cited was read at the pin.
**Supersedes:** the `PairAnswer`/`PresenceAtom` carrier reading of T-2026-12-15-2 in my previous answer. Per the architectural correction, no materialized intermediate plane is the native seam; #2367's planes remain legitimate *internal* continuation state (a recursive SCC's own delta/full), not the external-contribution handoff.

## 0. The correction, restated as a constraint on P1

Native execution never materializes tuples. An external contribution reaches a later internal fold in exactly two lawful ways:

- **Genuine incoming facts** land as **append ordinals** in the same authoritative index (DR `MapTable`) and the same physical SoA ownership domain (the owner's lanes + presence/live planes). The follow-up fold reads them *in place* through the ordinary binding machinery.
- **Derived relational contributions** stay **virtual**. They are reproducible functions of the population; a later fold consumes them by *correspondence* (positions), never by a landed copy.

Only the independent test oracle materializes.

## 1. The mechanisms, verified together

### 1.1 Intake append placement and ordinal continuity — VERIFIED-IN-CODE

`crates/lance-graph-intake/src/lib.rs`:

- `Table::append` / `append_values` → `append_rows` (:1441): all checks (`observe` shape, `new_keys`, `tile_changes`) run **before** anything changes; refusal leaves the table unchanged.
- **Ordinal continuity is enforced, not assumed.** Positions are `tile_ordinal * 256 + local` (:1043-1048). `tile_changes` (:1628) extends the last tile and refuses if the extension renumbered anything: `if !map.view().extends(old) { return Err("a tile extension renumbered a position") }` (:1648-1652). New tiles are appended, never inserted.
- **Presence/liveness:** per-field presence planes and the live plane are extended in place at `n0..total` (:1497-1516). Lanes are append-only; `delete_key` clears the live bit, values stay (:1257-1264).
- **Version:** `advance_data` ticks the data version once per append and applies tile changes to the `MapTable` (:1248-1252); then `rebind()` re-seals the frame and re-binds (:1227-1246). Registration and route are unchanged.

### 1.2 DR / MapTable authoritative addressing — VERIFIED-IN-CODE

`crates/lance-graph-dt64/src/dr.rs`:

- `MapTable::advance` (:1026) ticks the shared clock and recomputes the `coordinates` frame revision from per-tile coordinate terms (:1079-1099) — an append moves the frame, so every artifact carrying the old frame is stale *by construction*.
- `claim` / `advance_at` (:1041-1070): version-then-apply ordering for the durable seam; a claimed-never-applied version is a documented gap, and `advance_at` refuses a version at/before the last applied (`NotAfterLast`) or one the clock never issued (`NotIssued`).
- `keep` / `kept` / `kept_under` (:1140-1185): an append-only, version-keyed mapping log. `kept` hands out the mapping of its own version, but its doc is explicit: using it "still goes through the binding side's own checks, which admit the current frame and the source's current row order only" (:1160-1161). **Replay across an append is refused, not replayed.**

### 1.3 Per-field presence, population liveness, #2160 borrows — VERIFIED-IN-CODE

`crates/lance-graph-dt64/src/lane.rs`:

- `check_bound` (:737-753): frame (source's own store), current route, bound rev + basis digest (O(1), #2332's `BasisDigest`), then every lane's space/scope/row order. One refusal covers all lanes before any is borrowed.
- `borrow_all_present` (:701): ONE check, then every bound lane *with its presence plane*, looked up by the just-admitted address — plane and lane share frame, row order and scope (:694-697). Nothing allocated.
- `borrow_all_at` (:862-879): caller-held positions admitted only while `under` is the current seal (`check_positions_frame`, :838-843). **Positions resolved before an append are refused as `LaneRefusal::Frame` before a lane is borrowed** (:851-854). Order and repeats kept; this is the #2160 register read.
- No lock is held: "The returned lanes are as current as the check" (:673-674). See §3.4 for why that is still safe across an append boundary.
- #2332 landed here and in intake: `Owner::lane_of(class, rev, field, frame)` is a pure positional read (intake `lib.rs:385-394`), `basis()` states the digest (:396-398). No string on any hot path.

### 1.4 Glove — virtual bags, correspondence, multiplicity — VERIFIED-IN-CODE

`crates/lance-graph-xlog/src/cube.rs`:

- Join-last, positions throughout: `materialize_rows` doc (:2140-2146). The correspondence — right positions grouped by join coordinate in one counting pass (`start`/`at`, :2165-2183), left rows meeting their bucket in left-then-right row order (:2192-2197) — **exists before decode and is discarded into keys at :2195** (`out.push((key(fl[i]), key(jl[i]), key(fr[ir])))`). Decode goes through DR's tile view (`views[x / 256].global(...)`, :2184-2189).
- A relation is a **bag**: a pair held twice is two row positions and counts twice (hg5, below).
- `Cube::add_edge` (:1667) appends an occurrence to a relation's `DeltaLog`; `rel_space` (:1438-1440) packs `base_generation` + `delta_len`, so **any append moves the relation's `CoordSpace` even when the frame stands still** — kept per-leaf bindings refuse (U3, pinned by `view_prepared` W4 and Kimi's probe 3).

### 1.5 #2345 hg5 — the register shape, executed — VERIFIED-IN-CODE

`crates/lance-graph-planner/tests/hg5_native_correspondence.rs` (rewritten by #2345):

- `identity[index].key : value`: the `is_a` edge lane is the key lane; truth/source are value lanes at the same ordinal. **A repeated edge is a second ordinal, never merged** (`a_repeated_premise_counts_twice_in_the_bag`: cube counts 2 derivations; the planner's ledger pools to 1 — the difference is recorded, not hidden).
- Term domain declared in **intake order, never sorted**; `Cube::new` takes the edge lane once; figures are column choices over the one relation; transposition is which column is read — **no lane is copied**.
- Answers are masks and per-position counts at the cube's own positions; decode only at the edge via `TileMap::global`/`local`. The oracle counts rows over the fixture's lanes in place (`oracle_count`).

### 1.6 Funnel — registered effects over resident addresses — VERIFIED-IN-CODE

- #2327 `Cube::bag_count_view_admitted` and #2331 `Cube::bag_count_view_prepared`: admission (`store.admit` / `admit_routed`) → reference currency (frame residency, `check_positions_frame`, per-relation `rel_space` vs held) → shape gate → effects zipped against the View's leaves **in Join order** (U1) → the existing native fold. Registered `MethodBinding.effects` (`Arg::Field` positions, ordered) are the only operand authority; `17/17` disable runs went red.

## 2. Facts vs derived — the distinction, operationalized

| | Genuine incoming fact | Derived relational contribution |
|---|---|---|
| Example | a new observed row; an external driver's proposed fact | join middles, counts, a figure's derivations |
| Lawful home | owner append → DR tiles gain ordinals | stays virtual; re-derived or referenced by position |
| Duplicates | `DuplicateKey` refused at the key map (intake :1587-1622, both ordered and unordered tile paths) | bag: repeats are occurrences, counted (hg5) |
| Version effect | advances once; old frames/bindings/selections refuse | none: nothing was written |
| Fails closed by | `extends` refusal, `DuplicateKey`, frame staleness | re-derivation under the same frame; refusal on drift |

The key structural observation: **the two classes have opposite duplicate semantics, and the existing code already enforces both on the right sides.** Entity/keyed populations refuse duplicates at intake; relation populations admit occurrences as bag multiplicities. A contribution's class decides its path; confusing them is exactly the failure the correction pre-empts.

## 3. Does P1 follow from address continuity + presence algebra + registered execution?

### 3.1 The facts leg — YES, structurally; one feed is missing (M1)

The corrected chain, entirely over existing mechanisms:

```text
internal restriction        bound lanes / kept selection over the resident population
external native composition borrow_all_at(positions, under=current frame) → compute →
                            its fact output goes to the OWNER
authoritative append        Table::append / relation append: next ordinals, extends-checked,
                            presence+live extended, version ticks once, frame moves
re-admission                rebind: fresh seal, same route/rev; every pre-append
                            LaneBinding/SelectionRef refused (Frame / Stale)
internal admitted terminal  bag_count_view_prepared / _admitted over the EXTENDED population:
                            the contribution is read in place at its ordinals
```

Why the W5 defects evaporate in this shape: the contribution is **in** the population, so (a) bypassing it changes the fold — the disable control is the missing append, not a swapped comparison; (b) there is no product of marginals, so no zero-degree masking; (c) the external leg can execute the method's own grouped steps because it reads real bound lanes through `borrow_all_at`.

### 3.2 The derived leg — NO, not yet; correspondence is dropped at the edge

A derived contribution that must stay virtual can still influence a later fold only by *positions*. The correspondence exists inside the glove (`start`/`at`, §1.4) and is decoded away at `materialize_rows:2195`; codegraph's `edges_of` drops the owner row the same way (CC's #2333 trace, confirmed by reading `materialize_rows` at the pin). Re-deriving the derived result under the same frame is lawful today; what does not exist is a terminal that *returns* the position correspondence so a subsequent fold can consume it without recompute or materialization. That is a36254c6 §2/§5, still open, and it is the derived leg's only blocker.

### 3.3 Version advancement, staleness, duplicates — findings

- **Version:** one tick per append; `FrameRevisions.coordinates` recomputed per changed tile; `claim`/`advance_at` give the durable order (claim before durable write, apply after) with `NotIssued`/`NotAfterLast` refusals. A gap version is documented as "no advance, no frame, nothing to replay" — fail closed.
- **Stale bindings:** refuse at the *next* admission — frame (`check_bound`), relation drift (`rel_space` in held-spaces/`LeafSpace`), stale kept selection (`Stale`), stale positions (`borrow_all_at` frame check). Every staleness class has a named refusal; none silently succeeds.
- **Duplicate keys:** refused before placement, batch-internal and against existing rows, on both ordered and overlapping-range tile layouts (intake :1596-1620).
- **The refresh discipline is `rebind`, not repair:** intake re-binds under the fresh seal once per append (:1227-1246). Cold, once per version — the right cost shape.

### 3.4 Simultaneous borrowing across the append boundary — VERIFIED-IN-CODE + one stated limit

Within one process and one owner, Rust's ownership already excludes the hazard: append needs `&mut` (owner/MapTable), a borrow holds `&` — the two cannot coexist, so no read ever observes a half-appended population. `borrow_all*`'s "no lock" note is therefore safe *within* the domain, and the frame check catches anything older at the next admission. The stated limits: (a) the claim/apply split (`claim` → durable write → `advance_at`) is caller discipline on the durable seam — EXO-552 scope, not this one; (b) two processes over one store is a second-owner configuration, refused by `WriterClaim` precedent and out of scope here.

## 4. Missing connections (existing capabilities, unconnected — no new types)

- **M1 — owner-append → cube-relation feed.** `Cube::add_edge`/`DeltaLog` and `rel_space` drift exist; intake's ordinal append exists. Nothing connects "the owner gained ordinals `n0..n0+n`" to "the cube's relation gains those occurrences" with correspondence preserved — today `Cube::new` copies tuples and codegraph drops the owner row at `edges_of`. This is the one missing connection on the facts leg in the cube world. The staleness side is already safe (`rel_space` refuses kept bindings); the *feed* side is absent.
- **M2 — the P1 append-boundary witness.** Every primitive is pinned; the composition is unwitnessed: append → stale-binding refusal → rebind → admitted terminal fold over the extended population, with the bypass control (skip only the append) going red and an independent row oracle over the fixture's lanes. This witness *is* the rebased T-2026-12-15-2 probe.
- **M3 — correspondence exposure before decode** (derived leg): a terminal returning the `start`/permutation correspondence instead of decoded keys (a36254c6 §2). Unchanged by this rebase.
- **M4 — named, not required for P1:** `CubeLanes::new` takes `basis` and `fields` separately (construction-time pairing gap, reconciliation §5); a low-cost owner decision can derive both from one authority.

## 5. Consequence for TORQUE T-2026-12-15-2

The row's pre-registered probe — "admit one externally computed native contribution as an operand of a subsequent internal terminal fold" — should be read post-correction as **M2's shape**: the contribution enters as append ordinals (facts) under one authoritative index and owner, or stays virtual and is re-derived under the same frame (derived). The `PresenceAtom` handoff is not the native seam for external contributions; it remains valid for what #2367 built it for (a recursive SCC's own delta/full planes). Kill/Promote conditions carry over unchanged and are *stronger* under this shape, because the disable control is the missing append itself. Implementation stays unclaimed and unauthorized; the witness is test-only when authorized.

**Evidence discipline:** every §1 mechanism is VERIFIED-IN-CODE at `d97ab78` with file:line above. §3.1's chain is INFERRED composition of verified pieces (M2 is exactly the missing witness). §3.2's blocker is VERIFIED-IN-CODE (decode site read at the pin). No tests were run for this note; nothing was built.
