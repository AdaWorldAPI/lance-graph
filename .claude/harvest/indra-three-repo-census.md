# INDRA, INDRA CoGEx, INDRA Agent: three-repository census (D-INDRA-POLYFILL)

> **REFERENCE / COMPARATOR — NOT DEPENDENCY, NOT AUTHORITY.** Read-only census
> of the AdaWorldAPI forks; nothing upstream was contacted. Classifications are
> PROPOSED unless a row names an executed witness. Mission authority: EXO-616.
> Companion: `.claude/harvest/indra-polyfill-crosswalk.md`.

## 0. Pins

| fork | commit | role tested |
|---|---|---|
| AdaWorldAPI/indra | `7ae3337dcae88baed918d7ae6af2ddc21f9946fa` | statement semantics, identity, assembly, belief |
| AdaWorldAPI/indra_cogex | `f642c1cfea149ca90f58dfd528479fcd1ca265b5` | graph assembly, retrieval, query, enrichment |
| AdaWorldAPI/indra_agent | `df4233c2cf59…` (2026-08-28) | the hypothesised cognitive layer |

What was read: INDRA (two census passes and executed oracles, crosswalk §2–§9);
CoGEx `representation.py`, the INDRA DB, ontology and DepMap processors,
`assembly`, the core of `neo4j_client.py`, most of `client/queries.py`, all of
`client/subnetwork.py`, and the relevant parts of `discrete.py`, `signed.py`,
enrichment `utils.py` and `network_search.py`; indra_agent's whole
`src/indra_agent/mcp_server` except `cache.py` and `schema_discovery.py`
(skimmed).

Not read:
- CoGEx `apps/**`, `analysis/**`, `curation.py`, and the GSEA and metabolite
  bodies;
- about 90 one-hop wrappers in `queries.py:2045-3485`, assumed to share the
  `get_sources` / `get_targets` / `has_relation` shape (UNVERIFIED).

## 1. The pipeline as it actually runs

```
INDRA Statement (+ Evidence[], belief from an imported assembly)
  → CoGEx processor: one Neo4j edge per statement, except a Complex of ≤3
    members, which becomes one edge per ordered member pair, all with the same
    stmt_hash (so stmt_hash is not a unique edge key)
  → Neo4j graph: BioEntity nodes (lowercase bioregistry CURIEs), indra_rel edges
  → CoGEx client: Cypher one-hop / intersection / closure / two-hop subnetwork
  → indra_agent: MCP tool server exposing ~112 CoGEx callables + GILDA grounding
  → an external LLM client (not in any of the three repos) chooses and chains calls
```

**The hypothesis "indra_agent = cognitive orchestration" is refuted.**
- No LLM call exists in indra_agent: `src/` was searched for anthropic,
  openai, llm, langgraph and prompt, and every hit is a docstring about
  formatting output for an LLM.
- It is a FastMCP server (`__main__.py:19-23`) with nine tools: five gateway
  tools and four Cypher tools.
- The reasoning is done by whatever external client drives it. That is not a
  contract and cannot be a parity target.
- What indra_agent contributes that can be tested is deterministic glue:
  grounding gates, rekeying, pagination, rendering.

## 2. Layer findings

### 2.1 INDRA (semantic algebra)

Covered by the crosswalk:
- IND-P01 identity: executed, 21/21 against the structural oracle.
- IND-P03 deduplication: executed, including through a registered `KEY_RUNS`
  method.
- Three upstream identity defects, each executed:
  - R1: the Conversion role boundary.
  - R3: bound-condition order.
  - G01: grounding takes the first element of a list.

### 2.2 CoGEx (graph execution)

- **Statement → graph.** Each statement becomes `indra_rel` edges carrying
  `stmt_hash`, `belief`, `source_counts` (a JSON string) and `evidence_count`
  (`sources/indra_db/__init__.py:165-217`).
  - A Complex of 3 or fewer members becomes one edge per **ordered pair** of
    members, all with the same hash (`itertools.permutations`, `:200-209`).
  - Larger complexes and every Conversion are **dropped**.
  - Belief and source counts are imported, not computed.
  - Evidence nodes link to statements only through the `stmt_hash` value; no
    edge connects them.
- **Queries:**
  - One-hop projections, multi-target intersections, and transitive
    `isa|partof` closures. The closures use `*1..`, which excludes only the
    zero-length path; a cycle (A→B→A) can still return a term as its own
    ancestor, because Cypher allows a path to revisit a node over distinct
    relationships. No other self-exclusion rule was found in the queries read.
    **Executed 2026-12-15 (IND-P08, crosswalk §14)** on a local Neo4j 5.26
    server: confirmed, and without `DISTINCT` the pattern is a bag with a
    node once per path. INDRA's own `isa_or_partof` answers `x isa x` on a
    cycle differently depending on whether its closure cache was built.
  - **Bag versus set is inconsistent between endpoints:** some return bags
    (`get_mesh_annotated_evidence`, drug-target functions), others sets.
  - Several source filters are **substring matches on JSON strings**
    (`queries.py:1182-1185, 1523, 2019`).
  - DepMap codependence is stored in one direction per pair and queried in one
    direction only.
- **No path search.** No shortest-path or signed-path search was found under
  `client/`, `output/`, `analysis/` or `apps/search`. `output/network_search.py`
  only exports a SIF table for an external service.
- **Enrichment:**
  - The integer parts can be expressed natively: the over-representation 2×2
    tables (`discrete.py:52-84`) and the reverse-causal-reasoning tallies
    (`signed.py:91-128`).
  - Fisher, Benjamini–Hochberg, binomial and GSEA tests are float statistics.
  - The gene-set confidence filter takes the **maximum belief and the maximum
    evidence count separately** per regulator–gene pair, then applies both
    thresholds (`enrichment/utils.py:136-199`). A pair can therefore pass
    although no single statement meets both thresholds.
- **Defects, from reading the code (none executed: no Neo4j here):**
  - `subnetwork.py:283` has `NOT n3 IN [ids]`, comparing a node to id
    strings. It is always true, so intermediates are never excluded.
    **Executed 2026-12-15 (IND-P07, crosswalk §13)** on a local Neo4j 5.26
    server: confirmed. For query {A, B, C} upstream returns 28 paths, 27 of
    them through a query node; the intended `NOT n3.id IN [ids]` returns 1.
  - `indra_subnetwork_go` passes `include_db_evidence` to the two-step
    wrappers, which don't accept it; this would raise a TypeError (`:388-408`).
  - `get_evidences_for_mesh` takes 25 hashes with no ORDER BY, so the subset is
    arbitrary.
  - `get_statements` breaks ties on its top-k arbitrarily.

### 2.3 INDRA Agent (tool server)

- **Grounding gate** (`autoclient_tools.py:430-454`): it rejects the top
  candidate if its score is below 0.5, or if another candidate in the top 5 is
  within 0.3 of it.
- **Batch grounding** (`:1308-1326`) takes the first match after namespace
  filtering, with no gate. The same term can therefore be refused alone and
  accepted in a batch.
- The **xref retry** tries up to 20 cross-references from a query with no
  ORDER BY and keeps the first non-empty result, so its outcome depends on
  graph order.
- **PR #6 markdown output** is a presentation contract that loses information:
  types become strings and nulls are dropped. It is an ADAPTER at most.
- `validate_cypher` blocks writes with a keyword regex: it blocks the literal
  `'set'` but does not catch writes done through `CALL` procedures. REFUSE as
  a safety contract.

## 3. Classification (PROPOSED)

| operation | class | reason |
|---|---|---|
| statement identity, dedup with evidence membership | **NATIVE / COMPOSE (executed)** | IND-P01, IND-P03 |
| statement → edges incl. Complex expansion | COMPOSE | binary cube relations; ordered-pair expansion is a stated law; Conversion is dropped upstream and kept natively as an n-ary relation (refuse parity) |
| one-hop source/target/has-relation | NATIVE (candidate) | cube relation projection and presence |
| multi-target intersection | COMPOSE | presence-plane AND; note Cypher's relationship-uniqueness quirk on repeated targets |
| `isa`/`partof` closure | COMPOSE | `Cube::reach` / closure; reflexivity follows the data (a cycle returns the start), not `*1..` |
| two-hop induced subnetwork | COMPOSE | body join; upstream's intermediate exclusion is a no-op (defect) |
| bag vs set endpoints | COMPOSE | cube keeps set and bag readings apart |
| JSON-substring source filters | REFUSE (parity) | a native filter compares keys, not substrings |
| over-representation counts, RCR tallies | COMPOSE | integer counts over masks and groups |
| Fisher / BH / binomial / GSEA | GAP (float), ADAPTER over native counts | F000 is integer |
| independent-max confidence filter | COMPOSE, discriminating | grouped MAX per pair, two thresholds |
| signed reverse causal reasoning path semantics | GAP | no native signed path search |
| grounding gate (single) | COMPOSE | MIN/MAX and compare over a candidate lane |
| batch grounding without gate | REFUSE (parity) | native grounding must not depend on batch vs single |
| xref retry, unordered `LIMIT` | REFUSE (parity) | order-dependent |
| markdown rendering, pagination | ADAPTER | presentation, not semantics |
| `execute_cypher` / `validate_cypher` | REFUSE | arbitrary Cypher is not a native contract |
| LLM-driven chaining | out of scope | not in any repo |

## 4. Highest-value executable parity candidates

Ranked by being deterministic, testable offline, discriminating, and reusing
an existing native capability:

1. **Grounding across all three layers (IND-P02, see crosswalk §9).** INDRA
   `get_grounding` (list order, G01), CoGEx CURIE normalisation, and the
   indra_agent single-vs-batch gate run in one fixture. Three independently
   written implementations make one identity decision, and two of them are
   order- or mode-dependent.
2. **Statement → edge construction plus induced subnetwork.** Fixture: 4
   statement hashes produce 10 edges; query {A, B} gives statements
   {s1, s2, s4}, the 3-member complex included.
3. **Independent-maximum confidence filter.** Expected {g, h} under CoGEx
   semantics against {h} under a per-statement filter. This is grouped MAX,
   which needs the per-group result shape that is GAP C + D in crosswalk §8.1,
   so it doubles as the shared grouped-terminal witness.
4. **Over-representation counts.** Expected `[[1,2],[1,1]]`, against
   `[[1,1],[1,2]]` when the query is intersected with the background first.
5. **Reverse-causal-reasoning tallies.** correct = 2, incorrect = 1,
   ambiguous = 2, including the upstream rule that a gene in neither set counts
   as ambiguous.

## 5. Observed equivalence versus proposed convergence

Observed (executed): IND-P01, IND-P03 and the three upstream identity defects.
Everything in §3 and §4 beyond those is proposed. The convergence hypothesis
for the three layers is now narrower than first stated:
- INDRA supplies the vocabulary and reference semantics.
- CoGEx supplies graph workloads whose core is relation projection,
  intersection, closure and integer counts, all of it already in the cube
  algebra, apart from signed paths and float statistics.
- indra_agent supplies **no** reasoning contract. Its testable part is the
  grounding gate and result handling.

## 6. Grounding: producers, consumers and what list position means (2026-12-14)

Full trace and the revised IND-P02 witness table:
`.claude/harvest/indra-polyfill-crosswalk.md` §9.5. Summary:

- No in-tree INDRA biology producer writes a list into `db_refs`. Standardization
  keeps the lexicographic minimum of a one-to-many mapping; BioPAX drops
  multi-valued xrefs; Gilda and Adeft write one top result and keep the scored
  list only in evidence annotations. G01 is therefore an undeclared contract,
  not an established defect.
- World-modelling concepts carry real scored lists. Upstream sorts them by
  score and pins that as independent of order, but equal scores fall back to
  list position.
- Contextual disambiguation exists only in INDRA, from text, from
  `evidence[0]`. CoGEx grounds at ingestion with `matches[0]` and no gate.
  indra_agent's single-term gate is the only place that keeps ambiguity, by
  returning candidates to its caller. No repository narrows candidates with
  graph knowledge, so the proposed grounding ↔ graph feedback loop has no
  reference implementation.
