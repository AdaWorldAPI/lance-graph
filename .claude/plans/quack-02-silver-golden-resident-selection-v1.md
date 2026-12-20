# QUACK-02 — Silver/Golden SoA, Resident Selection and Virtual Tuple Bags

**Status:** RESEARCH REPORT + LAB EXTENSION, measured 2026-12-20. Continues
QUACK-01 (PR #2447).
**D-ids:** D-QUACK-02-0 (Silver/Golden census), D-QUACK-02-1 (free-column
set restriction without the dense table), D-QUACK-02-2 (fused terminal),
D-QUACK-02-3 (TORQUE admitted continuation); builds on D-DYNBAG and
D-DR-SELECT-K-SV-1.
 Same lab crate (`crates/quack-mult-lab`), same pins
(lance-graph `d4017f0` base + the QUACK-01 branch; ndarray `0a24b1f`). No
production API changed; no new owner, store, executor or selection type.

---

## 1. Silver vs Golden — verified census (brief §1, §8)

**Silver exists, shipped, and is the intake's actual shape.**
`lance-graph-intake`'s `Owner` (lib.rs:295) holds: one `u32` lane per field
in basis order (EXO-469: field = position, no names), one presence plane
per field, one live plane, a `MapTable` (key → position), a `Frame`, tile
bounds. The row index IS the observation ordinal; the tuple is virtually
reconstructible by positional alignment and is never built. This is the
brief's Silver sketch (`tableA[index]{…presence}` across tables) with the
per-field planes playing the per-table presence bits — one aligned owner,
not N physical tables, but the same correspondence guarantee.

Caveat, honestly: intake is not commitment-free Silver. `Table::from_rows`
detects column types, picks a key and registers a class at ingestion
(lib.rs:1-20) — a detected shape is committed per column (refusable,
versioned, but committed). The brief's "minimal upfront commitment" level
is a valid target and not what intake does today.

**Golden exists as the SoA/NodeRow side** (512-byte rows, properties at
declared positions under one identity; `mailbox_soa` family in
`lance-graph`), with the class/basis authority in DT64/contract. Values
under one identity express correspondence through layout.

**Cube ownership census (brief §8), field by field** (`cube.rs:556-590`):

| structure | classification |
|---|---|
| `rels` (base lanes + live plane) | **authoritative information owned by the cube** — today's cube owns relation lanes; lending them out is `CubeLanes` (zero-copy, lend.rs). Whether relations should instead BORROW from intake/DR is the open M1 question; this report does not settle it |
| `logs` (DeltaLog per relation) | authoritative deltas until `refold` (append/retire; multiplicity-exact, proven by `retire_and_restore_are_exact`) |
| `effective`, `planes`, `mults` | **derived execution state / disposable acceleration**: `OnceCell`s invalidated on every change (`invalidate`, cube.rs:1138); `mults` is the one that also costs `n²` — see §3 |
| `nodes` (view AST) | derived composition record; composing a view runs nothing |
| `sets` | stored restrictions, authoritative within the cube (small) |
| `base_gen` | provenance counter |

No accidental second ownership found at this pin inside the cube: derived
caches borrow or recompute from `rels` and are dropped on change.

## 2. Correspondence classification (brief §2)

| case | established by | relational machinery needed |
|---|---|---|
| shared observation ordinals (Silver) | intake placement | none — positional alignment |
| properties under one identity (Golden) | SoA layout + declared basis | none — same-row read |
| cross-population key correspondence | the versioned `MapTable` (existing immutable mapping) | none at query time; the map's cost is intake-time (measured §4) |
| ad-hoc value equality across relations with no shared basis | none existing | genuine relational composition (join); here: the Cube's shared coordinate map + degree products |
| unordered / permuted answers | none existing | CANNOT be established — no order witness (dr-select-k-v1 §15, unchanged) |

## 3. QUACK-02 core: free-column set restriction without the dense table

**Answer: executable solution exists and wins everywhere measured.**

The candidate (arm G): for `c(p) = [p ∈ S_join]·Σ_{f∈S_free} M(p, f)`,
restrict the free column with `free_col IN (members of S_free)` — one
guarded `GroupReduce Count` program per side, over lanes borrowed through
the existing DT64 lane socket (`CubeLanes` + `LaneBinding::borrow_all_present`).
The members are enumerated from the resident set mask (operand access);
`Filter::in_u32` lowers to a gated OR-chain of `Pred::EqU32` constant
comparisons. ADMISSION B preserved — pinned structurally by
`the_guarded_program_uses_no_value_as_an_address`, which inspects the
lowered program and refuses if any value-as-address primitive appears.

Evidence (`tests/free_column.rs`):

- guarded ≡ dense ≡ scalar oracle over 72 randomized set×set cases
  (domains 2..65, duplicate rates to 70 %, empty and holey sets);
- at 513 coordinates (3 tiles): dense arm refuses `CubeRefusal::Tiled`,
  guarded arm answers and matches the oracle;
- measured crossover sweep (n = 256, 1024+1024 rows, medians of 201,
  release): dense warm 35.5–62.9 µs across |A| = 1..192, guarded warm
  0.56–29.5 µs across the same sweep — **the guarded arm wins at every
  measured set size**, and the dense arm's warm cost is flat-to-growing
  because `restricted_degrees` walks the `n²` table per query. The table's
  only remaining edge would be amortized reuse of set×set restrictions at
  a scale past 256 where it cannot exist at all.

**Consequence:** `Cube::mults` has no measured workload that needs it.
Production proposal in §6.

## 4. Strengthened QUACK-01 measurements (Ada's review, §9 of the brief)

Ada's reproduction was right: the QUACK-01 benchmark's random fixture
produced zero joined occurrences at the demanded pair (2/2/0, 5/1/0,
6/1/0 selected rows). `examples/mult_cost.rs` rewritten:

- every scenario PLANTS a controlled non-empty intersection (witness
  counts, per-side multiplicities and skew as parameters) and asserts the
  join is non-empty before timing;
- relation cardinality varies independently of coordinate cardinality
  (192..4096 rows over 64/256 coordinates);
- phases separated: correspondence (MapTable build) → intake (Cube::new)
  → view composition (runs nothing; ~120 ns) → preparation (first terminal
  per arm) → warm execution;
- allocations counted per phase through a counting global allocator.

Measured (release, this host, medians of 201):

| scenario | coords | rows | corresp. µs | intake µs | guard warm ns | dense warm ns |
|---|---|---|---|---|---|---|
| sparse-uniform | 64 | 192+192 | 19 | 13 | 550 | 4,900 |
| sparse-high-mult | 64 | 192+192 | 10 | 6 | 570 | 4,920 |
| dense-skew | 256 | 1024+1024 | 45 | 45 | 1,030 | 75,050 |
| dense-high-mult | 256 | 4096+4096 | 122 | 174 | 1,970 | 75,180 |

Preparation (cold = single samples, SAME operation both arms — corrected
after review: the first version timed a full three-answer query here):
guarded cold 0.86–17.4 µs (two programs; the 17.4 µs outlier is the first
scenario paying one-time costs); dense cold 5.8 µs (n=64) to 472 µs
(n=256, the n² build). Intake + correspondence (the cost of establishing
the conditions of §2) is tens of µs once per version — µs, reported, not
gated.

**Redistribution witness** (`tests/redistribution.rs`): variants A
(7→3, 8→1) and B (7→1, 8→3) share support mask, witness cardinality 2 and
total 4; only the per-coordinate bag vector differs. DuckDB confirms both
distributions (q11/q12, generated).

**TORQUE** (`tests/torque.rs`): the complete continuation — bind (internal
restriction) → join view (external native composition, runs nothing) →
`bag_count_view_admitted` (internal admitted terminal fold) — over a
store-issued `MethodRef`, resident frame store check, caller-frame
currency, cube-seal currency, per-relation held spaces, and shape-checked
algebra words. Negative controls, each refused before any program runs:
foreign frame store with its own seal, stale caller frame, drifted
relation space (logged edge), wrong step sequence, unread word. The
positive answer equals the scalar oracle and DuckDB q1/q10.

## 5. Multiplicity levels (brief §4) — minimal information per reading

| reading | minimal resident information | witness |
|---|---|---|
| observation multiplicity | physical rows (lanes + live plane) | duplicates are rows; counted by guarded degrees |
| identity cardinality | the identity lane + a distinct fold | `COUNT(DISTINCT identity)` = cardinality of projected support |
| tuple multiplicity | rows modulo the tuple's fields | group counts keyed by the tuple's coordinates |
| relational witness multiplicity | shared coordinate correspondence | guarded degree product (QUACK-01) |
| distribution at equal totals | the per-coordinate product vector | `redistribution.rs` |
| evidence provenance | NOT derivable from positions — needs its own lane (Epi5), by design out of scope |
| temporal multiplicity | frames/versions (TileLog replay) | `historical_frames_keep_their_answers` |

No interpretation got its own persistent representation; each is a
projection + terminal over the same lanes.

## 6. Minimal production proposal

1. **lance-graph-xlog, separately gated PR:** in `Cube::degrees`, replace
   the `restricted_degrees` table read with the guarded program
   (`free_col IN members`, members from the resident set mask). Keeps
   ADMISSION B, deletes the `n²` allocation, removes the `Tiled` refusal
   from this path, and is faster at every measured point. Then `mults` and
   `empty_mults` can be deleted with their tests re-pointed at the guarded
   path. Gate: the lab's equivalence + boundary suite moved into xlog's
   tests; a disable run (guard dropped) must go red.
2. Nothing else: no count lane, no multiplicity store, no new evaluator,
   no API surface.

## 7. Fused terminal (brief §7) — answered

All three answers from ONE pair of degree programs + one O(n)
interpretation pass (`interpret_bag`, shipped in the lab): support =
`∃ p>0`, witnesses = `#[p>0]`, multiplicity = `Σ p`. Bounded tile-local
scratch = the two O(n) sinks (2·n·8 B; 4 KiB at n=256), never n².
Cross-tile: per-tile degree vectors compose by addition over the wide
coordinate space (demonstrated at 513 coordinates). Consumers needing only
support keep the cheaper `support()` mask path (2 programs, no sinks).

## 8. Silver → Golden (brief §5) — recorded, not built

The versioned-mapping machinery for retroactive interpretation exists:
`TileLog` (append-only per-tile generations, frames replay at their own
version), `advance`/`advance_at`, `CodeTable` generations, presence and
live planes. "Knowledge about an observation changes without relocating
the observation" is exactly what a new `LocalMap` generation over the same
observation ordinals expresses; the Silver rows stay replayable at their
frame. The crossover to physical Golden promotion (copying into SoA 512
rows) was NOT measured here — it is a separate bird (QUACK-04 candidate);
nothing in QUACK-02 requires it.

## 9. Exclusions

- No cognitive representation built (§10 of the brief): the transfer note
  is that EPI5/provenance is a LANE question, not a position question.
- The guarded arm's cost grows with |A| (OR-chain length); at |A| → n the
  guard degenerates to a full scan per member-word — the unrestricted
  program is then cheaper. Not a regression path: the dense arm is already
  worse there.
- Rust toolchain note for reproducers: CI pins 1.100.1; the lab is
  clippy/fmt clean on it.
