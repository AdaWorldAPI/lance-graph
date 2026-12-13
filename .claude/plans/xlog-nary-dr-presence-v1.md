# n-ary relations as k key lanes at one ordinal, addressed by a Cartesian law over DR axes (v1)

**Status:** DESIGN, docs only, 2026-12-13. D-ids: D-XLOG-NARY-0 (this design), D-XLOG-NARY-1 (DR type),
D-XLOG-NARY-2 (cube and xlog-cube consume it), D-XLOG-NARY-3 (recursion over it), D-XLOG-NARY-4 (DR64 vs
DR256 measurement). Claim: EXO-377, W4 of `xlog-register-shape-v1.md`. Nothing is built before this merges.

**Anchors (cited, not re-opened):** EXO-330 (a derived answer is a presence mask over coordinates that already
exist; no derived population unless a mask cannot express it); EXO-332 (the register is ordinal, the join is
the last step); `register-contract-reconciliation.md` C5 (relations are bags; coordinates bijective);
`xlog-p2-virtual-correlated-relations-v1.md` §2 (independent supports lose the relation).

## 1. Why this is a DR question

What an n-ary relation *is* in the substrate is a question of identity and addressing: which coordinates
exist, on which axes, under which frame. That is DR's concern (`lance_graph_dt64::dr`), not the cube's. DR
already answers it for arity 2: `dr::PairPlane` (`dt64/src/dr/pair.rs`) is relation presence over two DR
axes, one bit per coordinate pair, built under one frame and refusing every other. The cube only lends it
(`RelationSource`). This design generalizes that type; the cube and XLOG consume it.

## 2. What XLOG needs (VERIFIED-IN-CODE, xlog `0e36e3d`)

- **Shapes in the corpus:** `tri` (arity 3), `cyc` (4), `clique5` (5), n-ary base relations
  (`external_consumer_commit`, 3). The refused class is 59 rules plus 24 cascades; 40 of its 43 distinct heads
  are recursive SCCs through such a head (`.claude/probes/2026-12-13-xlog-runtime-node-map/`).
- **XLOG's own access path is a trie, built per call.** Free join (`xlog-runtime/src/executor/wcoj_dispatch.rs`,
  `try_dispatch_free_join`) reads every atom as a flat sorted trie that "consume[s] columns physically
  left-to-right"; probe keys must be a prefix of an atom's column order, otherwise the body declines.
- **XLOG chooses the column order.** `RirNode::MultiWayJoin` carries `slot_vars` and an optional
  `VariableOrder` (`xlog-ir/src/rir.rs`: `leader_idx`, `lookup_perms`, `kclique`) that rotates inputs and
  permutes their columns.
- **XLOG counts without expanding.** The fused group-by path "multiplies their live trie-range lengths
  instead of expanding the frontier (the d-representation count)".

## 3. The representation: k key lanes at one row ordinal

An n-ary relation of arity `k` is what the cube's binary `Rel` already is, widened: `k` key lanes read at one
row ordinal, `identity[i].col_0 … identity[i].col_(k-1)` (#2160, EXO-332). A repeated tuple stays a second
row, so the relation is a bag (C5, as #2345 keeps it for `is_a`). Lanes are referenced through the cube's own
`CubeLanes` / `borrow_all_at`, never copied, keyed by field position with the basis witnessed (#2332).

- **Axes:** each column's coordinates are placed on one DR axis (`dr::Axis { tile: Width, tiles }`), DR64 or
  DR256 per column, through `MapTable::locate` under one frame. A coordinate outside its axis is refused.
- **The Cartesian address is a law, never stored.** The cell of row `i` is the mixed-radix address
  `a(i) = Σ_j x_j(i) · Π_{l>j} n_l`, `n_l` the positions of axis `l`. For `k = 2` this is exactly the cube's
  `x · n + y`, where `mults` already counts the bag. For DR64 / DR256 tiles it is the same mixed radix the DR
  position map uses (`tile_ordinal × 256 + local`, EXO-329). Overflow of the address is refused by a checked
  multiply, as the cube's sums are today.
- **Column order is an address map, moved by the plan.** XLOG's `slot_vars` / `VariableOrder` choose a
  permutation of the radix digits. Reading in another order permutes the digits of the law, the k-ary form
  of `dr::rotate_yz`; no bit and no row moves, and one relation serves every order.
- **Presence is the rows.** Nothing beyond the key lanes exists at rest. For `k = 2`, `PairPlane` stays the
  presence plane it is; for `k ≥ 3` no presence plane is stored (dense sizes below).

### Why not a dense plane

Dense presence over `k` axes costs `positions^k` bits: arity 3, 32 KiB DR64 / 2 MiB DR256; arity 4, 2 MiB /
512 MiB; arity 5, 128 MiB / 128 GiB. Dense fails at `clique5` on DR64 and at `cyc` on DR256.

### Why not per-column supports or pair planes per column pair

They lose the correlation (P2 §2: `e1={(0,1),(3,4)}`, `e2={(1,2),(4,5)}`, `e3={(0,2),(3,5)}` gives 2 `tri`
witnesses; a product of supports claims 8).

### Why not a trie (the first draft of this plan, withdrawn)

The first draft stored a presence trie: one row mask per present prefix, rows addressed by rank. Read
against #2332 and #2160 it fails four ways:

- **A second numbering.** Row `r` = the `r`-th present prefix is an ordinal no lane owns. #2160 rules that the
  only positions are the register's and DR's (`tile_ordinal × 256 + local` "is DR's position map, not a second
  numbering").
- **A stored ordered index.** A trie keyed by sorted prefixes is the ordered-map shape that #2345 moved off
  (`BTreeSet` of copied pairs → one `Cube` relation read by view); it would be the same shape stored
  sideways.
- **One stored structure per column order.** #2160 makes transposition a view; the trie needed a copy per
  order.
- **No bag.** It had to refuse bags (`BagOverTrie`), against C5 and against #2345, which keeps a repeated edge
  as a second row.

XLOG's own trie is a per-call build (free join sorts the atoms it reads). What survives of it is the access
it gives, a prefix probe, and §6 gives that access over the lanes.

## 4. Is this a derived population? (EXO-330)

Nothing new is stored: the relation is its key lanes, the address is a law, a bag count is a fold keyed by the
law address. A derived answer is a presence mask over row positions of the relations it was read from, as
`Cube::support` is today.

## 5. Bag or set

Bags are kept (C5). XLOG heads are Datalog sets, so XLOG reads the support of the bag; Datafrog, Ascent and
Crepe as oracles compare sets, the bag readers compare counts.

## 6. Operations (each a fold, no tuple)

- **Prefix probe (XLOG's free-join step):** group the rows by the law address of their bound prefix in one
  counting pass, the pointer table over `buckets + 1` offsets that `materialize_rows` builds for its join
  key, built per call and dropped. A bound prefix reads its bucket.
- **Count:** the product over bucket lengths, XLOG's d-representation count, without expanding the frontier.
- **Bag count:** multiplicities at the law address, the k-ary `mults`.
- **Semi-naive delta:** a derived head's presence over its row positions; `delta' = new ∧¬ full`; a recursive
  SCC folds rounds until every delta is zero (EXO-73 / Pregel supersteps).
- **Egress only:** decoding to rows happens at the edge (`materialize_rows` / `materialize_view`).

## 7. The contract boundary (open for the owner)

`lane_law` is single-lane by its own text ("What is NOT here: lookups through a stored table, and anything
that needs a second lane as input"). The Cartesian address takes `k` lanes as input, so it is not a lane law.
This design keeps it where `x · n + y` already lives, inside the cube's addressing, and does not widen
`lane_law`. Widening it to a multi-lane affine form is a contract decision, not part of this plan.

## 8. Falsifiers (D-XLOG-NARY-1..3)

- The correlation twin of §3: 2 `tri` witnesses; a product of supports would claim 8.
- `k = 2` equals the cube's existing `x · n + y` path, row for row and count for count.
- Two column orders over one relation give the same answers with no second lane and no second structure
  (allocation count at rest unchanged).
- Bag: a repeated tuple counts twice; the support counts it once.
- Every corpus recursive SCC through `tri`, `cyc`, `clique5`: the cube's answer equals the naive and Datafrog
  oracles (census, 0 disagree); refused rows must drop.
- DR64 and DR256 axes agree on fixtures that fit DR64; an address overflow is refused, never wrapped.
- Disable runs: a digit order other than the plan's; bucketing on a non-prefix column; delta without `∧¬ full`.

## 9. Open

- **D-XLOG-NARY-4:** measured fold time on the corpus, DR64 against DR256, against the no-millisecond rule.
- §7, whether the Cartesian address stays cube-internal or becomes a contract law.
- Whether the per-call bucket pass is reused across supersteps of one SCC (a cache with a frame witness) or
  rebuilt each round.
- Arity cap: `MAX_BODY_VARS` (8) today; 8 DR256 axes of one tile each span 2^64 cells, exactly a `u64`, so a
  `u64` address refuses any eighth-arity relation with a column above one tile.
