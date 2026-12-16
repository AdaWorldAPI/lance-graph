# The Cube as a virtual relational interpretation over the intake-owned register

**Status:** RESEARCH ONLY, addendum to `p1-glove-funnel-rebased-20261217.md` (M1 reconsidered per Jan's inversion: not "how does the Cube receive the ordinals" but "why does the Cube receive anything"). No implementation, no PR.
**Pin:** `AdaWorldAPI/lance-graph@d97ab78b5dd0cb570b72cfd4a337c5a32cbd57e2`; every citation read at the pin.

## 0. The hypothesis

Glove and Funnel as two access paths over **one** register: intake appends ordinals into DR MapTable + SoA + presence/live; the glove reads virtual relations over the same population through the #2160 borrow primitives; the funnel runs registered `MethodBinding` effects over the same addresses; the correspondence passes between them as positions. The Cube is then a *virtual view*, not a relation store.

**Verdict up front: the read side of the Cube is already 90% that view. The one component that makes it a second owner is its mutation log, not its columns.**

## 1. What the Cube actually owns today — verified

`crates/lance-graph-xlog/src/cube.rs`:

| component | content | class under the hypothesis |
|---|---|---|
| `Rel.cols: [Vec<u32>; 2]` (:519-523) | endpoint **positions**, resolved once through the tile map at build (`rel()` → `map.local(id)` per endpoint, :2306-2330) | a resolved-position **cache** of an authoritative read — reproducible from owner lanes + DR map at any time |
| `Rel.live` | all-ones at build (`all_live`, :1131) | subsumed by owner's `live ∧ present` (§3) |
| `effective: OnceCell<Rel>` (:562-566) | base+log fold | already documented as "a derived read: nothing persistent is written, and it is recomputed by folding" |
| `planes: OnceCell<PairPlane>` (:567-573), `mults` (:574-579) | cross-reference and bag counts, both directions | already caches: built on first read, **dropped on every state change**, "never read past the state it was built from" |
| `logs: Vec<DeltaLog>` + `add_edge` / `retire_edge` / `refold` (:553, :1667, :1825) | cube-local **mutation** | **the second-owner seam.** Under the correction, mutation is owner append only; the virtual reading refuses this path |
| `sets`, `nodes`, `naries` | per-composition state | views, not content |

`CubeLanes` (`cube/lend.rs`) already owns nothing (:9-11: "The socket owns nothing. The lanes are the cube's own effective lanes") and lends by position with frame currency on every call (:97-103, :112-122). The socket contract needs no change — what changes is *whose lanes* stand behind it.

## 2. Can the glove bind the owner directly? — the pieces, verified

The intake `Owner` (`lance-graph-intake/src/lib.rs:295-442`) already implements exactly the socket family the glove consumes:

- `LaneSource` — positional `lane_of` (EXO-469/#2332 shape, :385-394), `basis()` digest (:396-398);
- `PresenceSource` — per-field planes (:411-415);
- `LiveSource` — the population's live plane (:438-442);
- `frames()` returns **the MapTable's own store** (:406-408) — and `dr.rs:1119-1124` documents this as the design: "a key resolved with `MapTable::locate` and a lane read through a `LaneBinding` are checked against one frame: any advance of the table refuses the binding."

So one `LaneBinding` over the owner admits lanes and the DR key resolution **under the same frame** — the address authority and the content authority are already one. The register shape hg5 (#2345) demonstrated (`identity[index].key : value`, bag ordinals, decode at the edge) is the owner register read through the binding; the virtual-cube reading extends the same discipline to relational views.

**The one transformation between register and glove:** the glove computes over *positions*; register lanes hold *keys*. Resolution is DR's `LocalMap::local` / `MapTable::locate` per occurrence — an authoritative read, not a copy of content. Two placements:

- **per scan** (O(rows) resolutions per query — the pattern D2-R11's R4 disable arm measured as the expensive one: 1,230 lookups vs 0), or
- **cached**, keyed to (frame, owner space) — which is exactly what `Rel.cols` is today, except that today the *caller* supplies the tuples (`Cube::new(table, frame, tile, relations: &[&[(u32,u32)]])`, :595-624), so content authority sits with the caller instead of the register.

**Missing connection M1′ (replaces M1):** a constructor that *declares* a relation from an owner binding — `(binding, field_x, field_y)` — and resolves positions through DR under the owner's frame, instead of consuming caller tuples. Then `cols` become a cache of an authoritative read by construction, and `rel_space`-equivalent currency is the owner's frame + version. No new carrier, no second store: the delta is the constructor and the refusal of `add_edge`/`DeltaLog` on a declared relation.

## 3. Presence, liveness, occurrence identity — Jan's table, operationalized

```
Ordinal Key Value Present Live        →  relation membership
0       A   17    1       1           member (x=A present, live)
1       B   —     0       1           NOT a member of any relation needing the value
2       C   42    1       1           member
3       D   17    1       1           member — same value as 0, DISTINCT occurrence (ordinal)
4       E   42    1       0           NOT a member (departed)
```

- **Membership = `live ∧ present(field_x) ∧ present(field_y)`** read from the owner's planes at query time. Incomplete tuples (present=0) are simply not in the bag — the presence bit is what lets the register hold them without polluting relations. Today's `Rel.live = all_live` is the degenerate case of exactly this mask.
- **Occurrence identity = owner ordinal.** Rows 0 and 3 hold the same value and remain two occurrences: position columns are per-ordinal, the bag counts both. This is hg5's `a_repeated_premise_counts_twice_in_the_bag` discipline carried to the register. **Entity-key uniqueness** (`DuplicateKey` refusal at the DR tiles) and **relation-occurrence identity** (ordinal multiplicity) coexist without tension because they live at different layers: the map keys entities; the ordinals carry occurrences.
- **Join multiplicity** = per-ordinal positions + correspondence (degree products or the `start`/`at` bucket permutation), unchanged.

## 4. M3 — correspondence consumed before decode, fused

Verified at the pin:

- `Cube::materialize_rows` builds the correspondence (`start`/`at`, :2165-2183) **only at egress**, then decodes (:2195). The fold terminals (`support`, `bag_count`, degree programs) never build it.
- `side_of` refuses `Node::Join` (`CubeRefusal::NotASide`, :993): a join result cannot be the side of another join **as a View**. Chained relational composition is deliberately routed to the body walk.
- The body walk IS the fused consumer: `body.rs:265-269` borrows each relation's pair plane (`blocks.push(cube.plane(a.rel)?)`), and `RelationSource for Cube`'s doc states "it never copies or rebuilds one for a reader" (:2286-2293). Multi-hop continuation runs over base-relation planes (plus #2367 presence operands) with no intermediate result allocated — the walk emits only the demanded projection.

So "fused continuation without an intermediate correspondence result" **exists today** for conjunctive bodies. The only un-served consumer is a *non-body* subsequent operation wanting the join correspondence as positions — that remains the M3 exposure question from the previous note (a36254c6 §2), now narrowed: expose positions from the walk/degree path, not a decoded row set.

**Computed membership that must be referenced later** (e.g., an external driver's selected subset feeding P1's next fold) already has a lawful, tuple-free home: `MapTable::keep` stores a version-keyed `Vec<u32>` of **positions** (references, not content; `dr.rs:1140-1152`), and intake already lends a kept selection through `SelectionSource` (`KEPT_SEL`, intake :286-339) consumed by `LaneBinding::borrow_all_selected_present_bound` (`lane.rs:884`). Currency rule is fail-closed: kept mappings replay under their own version, use admits the current frame — after an append the selection is refused (`Stale`), and the lawful refresh is recompute-under-new-frame.

## 5. The first unavoidable physical duplication — answer

**None in the read path, semantically.** Every candidate dissolves:

1. Resolved position columns — a cache; validity key (frame + version) exists; reproducible from DR + owner at any time. Caching is a cost decision (per-scan O(n) resolution vs stored positions), not authority duplication. The measurement question belongs to the witness, not the architecture.
2. Reverse-direction access — a column choice (hg5: "transposition is which column is read; no lane is copied"), not a second relation.
3. Computed membership — DR `keep` log: positions by reference, version-keyed.
4. Egress decode — the permitted boundary (only the oracle/egress materializes).

The first **genuinely unavoidable** physical recording appears exactly where a value is **not recomputable under the same frame**: nondeterministic or externally stateful derivations, and genuinely new facts. Both land by **owner append** (facts) — i.e., the recording is the authoritative register itself, not a duplicate beside it. Any other "unavoidable copy" claim should be treated as a falsifiable hypothesis and brought to the witness, because every instance inspected here turned out to be a cache with an existing validity key.

## 6. The rebased P1 witness shape (M2, refined)

```text
1. internal restriction     LaneBinding over owner + kept selection (positions, current frame)
2. external composition     borrow_all_at / borrow_all_selected_present_bound over the same
                            register → the contribution:
                            · facts     → owner append (new ordinals, version ticks, rebind)
                            · derived   → kept position selection under the current frame,
                                          or re-derivation under it
3. internal terminal        bag_count_view_prepared / admitted fold over the EXTENDED or
                            SELECTION-QUALIFIED register, read in place
4. disable control          bypass ONLY the append / the kept selection → terminal result
                            must change (red)
5. oracle                   independent row count over the fixture lanes (may materialize)
```

Negative controls come free from existing gates: stale binding after append (`Frame`), stale selection (`Stale`), foreign frame (`ForeignFrame`), space drift (`rel_space`/`Space`), wrong-order operands (U1 zip). Parity without the append is the non-continuation control — re-derivation establishes parity, only the bypass going red establishes continuation.

## 7. Classified answers to Jan's four rows

| finding | verdict at the pin |
|---|---|
| M1 reconsidered | **Confirmed as the wrong frame.** The feed question dissolves; the real gap is M1′: a relation *declaration* over an owner binding (resolving through DR under the owner's frame) plus refusal of cube-local mutation on declared relations. The read-side socket (`CubeLanes`) is already ownership-free. |
| M2 append witness | Agreed, decisive, and now cheaper: the register path removes the cube-refresh question from the critical path. |
| M3 correspondence | Exists fused for body walks (verified); narrowed to "positions out of the walk for non-body consumers" — no intermediate allocation needed for P1 itself. |
| M4 basis+fields | Unchanged: derive both from one authority in `CubeLanes::new`; orthogonal to the virtual-cube reading but it hardens M1′'s constructor. |

**Evidence discipline:** §1–§4 are VERIFIED-IN-CODE with file:line at `d97ab78`. §5's "none unavoidable" is a falsifiable claim whose disproof would be a concrete counterexample; §6 is composition of verified pieces, itself unwitnessed (that is M2). Nothing was built or run.
