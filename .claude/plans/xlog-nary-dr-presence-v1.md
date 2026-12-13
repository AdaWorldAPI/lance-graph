# n-ary relations as DR presence, aligned with XLOG's own trie order (v1)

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
- **XLOG's own access path is a trie.** Free join (`xlog-runtime/src/executor/wcoj_dispatch.rs`,
  `try_dispatch_free_join`) reads every atom as a flat sorted trie that "consume[s] columns physically
  left-to-right"; probe keys must be a prefix of an atom's column order, otherwise the body declines.
- **XLOG chooses the column order.** `RirNode::MultiWayJoin` carries `slot_vars` and an optional
  `VariableOrder` (`xlog-ir/src/rir.rs`: `leader_idx`, `lookup_perms`, `kclique`) that rotates inputs and
  permutes their columns.
- **XLOG counts without expanding.** The fused group-by path "multiplies their live trie-range lengths
  instead of expanding the frontier (the d-representation count)".

## 3. The representation: a presence trie over DR axes

`dr::PresenceTrie` (name open), for one relation of arity `k` placed under one frame:

- **Axes:** `k` DR axes, one per column (`dr::Axis { tile: Width, tiles }`), so each column is DR64 or DR256
  independently.
- **Levels:** level 0 is one row mask over axis 0: the coordinates present in column 0. Level `j` holds one
  row mask over axis `j` for every prefix `(c0 … c(j-1))` present at level `j-1`: the coordinates that extend
  it. The last level's rows are the relation.
- **Rows are addressed by rank, not by value.** Row `r` of level `j` belongs to the `r`-th present prefix of
  level `j-1` in coordinate order, so a row's parent is found by counting set bits (`popcount` over the
  parent rows), never by storing the prefix. No tuple and no coordinate list is stored; every stored word is
  a presence mask over an axis that already exists.
- **Column order is a parameter, set by XLOG's plan** (`slot_vars` and `VariableOrder`), exactly the order
  free join would sort its trie in. A relation read in two orders holds two tries, as `PairPlane` holds
  forward and backward rows. Arity 2 in both orders is `PairPlane`.
- **Frame discipline as `PairPlane`:** built under one frame issue, every read takes the reader's frame and
  refuses another; an id is placed by `MapTable::locate` before it is inserted.

### Why not a dense plane

Dense presence over `k` axes costs `positions^k` bits:

| arity | DR64 dense | DR256 dense | trie |
|---:|---:|---:|---|
| 2 | 512 B | 8 KiB | = `PairPlane` |
| 3 | 32 KiB | 2 MiB | rows ≤ distinct prefixes |
| 4 | 2 MiB | 512 MiB | rows ≤ distinct prefixes |
| 5 | 128 MiB | 128 GiB | rows ≤ distinct prefixes |

Dense fails at `clique5` on DR64 and at `cyc` on DR256. The trie's size is bounded by the relation's distinct
prefixes (its support), one row mask per prefix: 1 word per row on DR64, 4 on DR256.

### Why not per-column supports or pair planes per column pair

They lose the correlation (P2 §2: `e1={(0,1),(3,4)}`, `e2={(1,2),(4,5)}`, `e3={(0,2),(3,5)}` gives 2 `tri`
witnesses; a product of supports claims 8).

## 4. Is this a derived population? (EXO-330)

The trie stores only presence masks over coordinates that already exist, and only as many as the relation
has distinct prefixes. It holds no tuple, no coordinate value and no row order of its own. Under EXO-330 §3
this is the mask form, the same kind of object as `PairPlane` (arity 2) and `Closure { rows }`. What EXO-330
forbids, a stored derived population of rows, is not built. Open for the owner: whether rank-addressed rows
(row `r` = the `r`-th present prefix) count as "a presence mask over existing coordinates" or as a second
addressing. The design treats rank as a fold over the parent masks, recomputed, never stored.

## 5. Bag or set

XLOG heads are Datalog sets, so presence is enough for XLOG (P2 §7). A bag reader (C5) needs a count per
leaf; that is not in this design and is refused by name (`BagOverTrie`) until a multiplicity lane is ruled.

## 6. Operations (each a fold, no tuple)

- **Insert / build** from placed coordinates, under the owner's frame.
- **Prefix read:** the row mask extending a bound prefix: XLOG's probe step.
- **Count:** the product-sum over trie ranges, XLOG's d-representation count, by popcount.
- **Semi-naive delta:** `delta' = new ∧¬ full` per leaf row; a recursive SCC through `tri` folds rounds until
  every leaf delta is zero (EXO-73 / Pregel supersteps).
- **Egress only:** decoding to rows happens only at the edge, as `materialize_rows` / `materialize_view` do.

## 7. Falsifiers (D-XLOG-NARY-1..3)

- The correlation twin of §3: the trie answers 2 `tri` witnesses; a product of supports would claim 8.
- Every corpus recursive SCC through `tri`, `cyc`, `clique5`: the cube's answer equals the naive and Datafrog
  oracles (census, 0 disagree); refused rows must drop.
- DR64 and DR256 axes give identical answers on fixtures that fit DR64; DR256 is needed above 64 ids.
- A read under a foreign frame is refused; an out-of-axis coordinate is refused.
- Disable runs: rank computed from the wrong parent; delta without `∧¬ full`; a column order other than the
  plan's.

## 8. Open

- **D-XLOG-NARY-4:** measured size and fold time on the corpus, DR64 against DR256, against the no-millisecond
  rule.
- Whether a relation read in several column orders keeps several tries or one trie plus a permutation read.
- Bag readers (multiplicity per leaf), §5.
- Arity cap: `MAX_BODY_VARS` (8) today.
