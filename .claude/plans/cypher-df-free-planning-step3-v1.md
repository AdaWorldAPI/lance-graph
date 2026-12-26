# cypher-df-free-planning-step3-v1 — conditions on joined tables, then top-k

**Status:** D-CDF-3A IMPLEMENTED (2026-12-26); D-CDF-3B not started. Follows
`cypher-df-free-planning-step2-v1.md` (#2509).

## D-CDF-3A — a condition on a node reached by a hop

**What was missing.** The edge table's rows are the walks; a node's property is one
indirection away. Only equality on `u32` could be read through that indirection
(`EqU32Via`). A mask over the node table fed to a `Semijoin` on the edges is the
forbidden two-program shape.

**One primitive, not five.** `lo <= table[index[i]] <= hi`, signed and inclusive, is
every ordered comparison with a constant:

| layer | name |
|---|---|
| ndarray | `simd::range_i32_via_to_mask` ([ndarray #474](https://github.com/AdaWorldAPI/ndarray/pull/474)) |
| mask-risc | `Pred::RangeI32Via` |
| Quack | `Filter::RangeI32Via` |

It cannot be composed from what existed: a grouped count per node times a node mask
answers a condition on one end of a hop, never on both.

**Lowering** (`lance-graph-cypher-quack`)

1. One reader (`Pattern::of`) takes a plan's start node, hops, every `WHERE` and every
   property map on a node, for all shapes. A map is an equality.
2. After a hop each `AND` term must be about one node. It filters the edges through
   that node's endpoint column. In a two-hop count, what must hold of `b` is applied
   on one side: one zero factor is enough.
3. Three-valued: a missing property makes a comparison neither true nor false. `NOT`
   asks for the FALSE rows and never complements.
4. `demand::classify` now looks at `AND` terms one by one; #1305 took the predicate
   whole, so `a.age > 30 AND b.age < 40` counted as a relation between `a` and `b`.
5. A foreign lane of another length than the node table is an error: it would read as
   "no such node".

**Refused:** a term about two nodes or none, a condition on a relationship, an ordered
compare on `u32`, an unbound property, a value outside the lane.

**Gates.** 147 queries (21 conditions; on each node of one hop and two, and a
different one on every node at once) on four graphs, with and without edges that end
nowhere, against a row-at-a-time oracle; DataFusion on the same queries without those
edges. 21 disable runs red here, 3 in ndarray. One more was green: `<>` as the complement of `=` is the same
answer where the endpoint and its value are already required, so that form was kept. No
timing claimed.

## D-CDF-3B — top-k (next)

`MATCH (n:L) [WHERE p] RETURN … ORDER BY n.x [DESC] LIMIT k`. Open before a design:

- The answer has an ORDER, which a mask does not carry. A caller-owned list of `k`
  positions does, and is bounded by the query, not by the rows.
- Where `null` sorts, and which rows win a tie, against DataFusion's answer.
- Whether one bounded pass is a new ndarray primitive or a threshold found with the
  existing folds.
