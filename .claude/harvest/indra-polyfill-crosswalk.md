# INDRA semantic polyfill crosswalk (D-INDRA-POLYFILL-0)

> **REFERENCE / COMPARATOR — NOT DEPENDENCY, NOT AUTHORITY.** Companion to
> `.claude/harvest/indra-reference-wiring.md` (#1315). That file is the
> reconnaissance; this one classifies which INDRA operations land on an
> existing native capability, and carries the executable evidence for the
> ones that do.
>
> **READ BY:** anyone mapping INDRA (or another independently specified
> knowledge-assembly dialect) onto the cube, DT64 or CE64; anyone touching
> `lance-graph-xlog` n-ary relations as an evidence carrier; anyone preparing
> the Hyperon convergence (#1498).

## 0. Pins

| side | pin |
|---|---|
| upstream INDRA | gyorilab/indra `7ae3337dcae88baed918d7ae6af2ddc21f9946fa` (the #1315 pin; local mirror AdaWorldAPI/indra, same HEAD), BSD-2-Clause |
| lance-graph | `f5c0a3a4d` (main when this file was written) |
| ruff / OGAR / rs-graph-llm (read only) | ruff `5683f25f`, OGAR `7f56300d`, rs-graph-llm `ea210151` |

Status vocabulary per row: **ALIAS** (an admitted operation preserves the
semantics), **COMPOSE** (an admitted composition preserves them),
**ADAPTER** (representation conversion at a boundary, execution native),
**GAP** (existing capabilities are insufficient; typed below), **REFUSE**
(the semantics cannot currently be preserved), **UNVERIFIED** (not enough
evidence to classify). A row is never promoted from UNVERIFIED by name
similarity.

"IND-P01..P10" are local experiment labels, not F### allocations.

## 1. What changed since the #1315 harvest

The harvest's status claims are pinned observations of lance-graph `06061fe`
/ `a7ce59b`. Re-read on `f5c0a3a4d`:

- **n-ary relations now exist in the cube.** `Cube::add_nary_relation(_on)`
  (`crates/lance-graph-xlog/src/cube/nary.rs:204, 241`) stores one row per
  tuple with repeats kept ("the relation is a bag", `:7`).
  `Cube::nary_groups` (`:362`) groups rows by a prefix of a column order with
  stable counting passes over row ordinals (no row copy); full-arity buckets
  give support and multiplicity. The harvest's "no evidence fold over SPO
  rows found" (§13) is superseded for grouping: the fold exists. It has no
  production caller.
- **F### register.** The register is DT64's `BindStore`; F000 holds 17
  executable fold words (`crates/lance-graph-r2il/src/polyfill.rs:116-170`,
  `binding.rs:102`): IntAdd … IntNot, PopCount, SUM, MIN, MAX, ANY, ALL,
  KEY_RUNS. "Position binds; labels are aliases" is `polyfill.rs:7-12`. No
  word exists for identity hashing, grouping, refinement, contradiction,
  joins, path search or sign composition. Bag vs set is a field on
  `MethodBinding` (`Population::{Distinct, Bag}`, `dt64/src/lib.rs:236`),
  not a word. Hash-keyed reuse of a prepared operand is forbidden
  (`.claude/knowledge/dr-dt64-locality-execution-contract.md:113-115`).
- **Registered methods do execute natively, in tests:** `r2il::binding`
  `prepare` → `prepare_native` / `run_native` → mask-risc
  (`crates/lance-graph-r2il/tests/integration/polyfill.rs:314, 434`;
  `crates/lance-graph-xlog/tests/method.rs:31`).
- **CE64 layout:** `crates/causal-edge/src/layout.rs` is authoritative; the
  diagram in `causal-edge/src/lib.rs:7-15` is the old v1 layout. Bits 46..52
  are reconciled in `docs/architecture/ce64-semantic-upper-half.md` (#2368).
- **Python ingestion** reaches OGAR classes, not bindings:
  `ruff_python_spo` (plain-Python arm, `plain.rs:296`) → `ogar-from-ruff`
  `Class` / `ActionDef` through a `PortSpec`. No INDRA port exists;
  `ruff_codegraph` has no Python frontend (`README.md:169`); nothing produces
  a DT64 `MethodBinding` (that stage is EXO-155, PROPOSED).
- **Upstream INDRA executes in a scratch environment.** With networkx, tqdm,
  frozendict, requests and lxml in a throwaway venv, `indra.statements` and
  `Preassembler.combine_duplicate_stmts` run at the pin. That makes upstream
  the executed oracle, rather than a description of it.

## 2. Crosswalk

### A. Statement algebra and identity

| # | upstream (file:line at pin) | contract (short) | native candidate | class | witness |
|---|---|---|---|---|---|
| A1 | `Agent.entity_matches_key` `agent.py:72-92` | preferred grounding `(ns,id)` by `default_ns_order`, else name | OGAR namespace + `MapTable` id | ADAPTER | consumed as coordinates in IND-P03 |
| A2 | `Agent.state_matches_key` `agent.py:94-107` | mods, mutations (sorted, duplicates kept), activity, location, bound conditions (sorted by name) participate in identity | none native; state reaches the cube only inside an upstream-derived coordinate | UNVERIFIED (native derivation) | IND-P03 r6 shows state changes statement identity under the adapter |
| A3 | `Statement.get_hash(shallow=True)` `statements.py:340-345`, `make_hash` `util.py:7-11` | md5 of `matches_key`, first 14 hex digits, signed | consumed as a coordinate; no hash-identity word; hash-keyed reuse forbidden | ADAPTER | IND-P03 |
| A4 | `get_hash(shallow=False)` `statements.py:346-359` | adds sorted evidence matches keys, 16 hex digits | same | ADAPTER | none run |
| A5 | `Complex.matches_key` (members sorted) | member order not significant | ADAPTER (sorted upstream) | ADAPTER | IND-P03 r9/r10 |
| A6 | `Conversion.matches_key` `statements.py:2275-2280` | `obj_to` then `obj_from` keys concatenated, list lengths not recorded | n-ary relation would keep the roles distinct | **REFUSE (parity)** | executed falsifier §4 R1 |
| A7 | `Influence.matches_key` (polarity count + overall polarity) | `+/+` and `-/-` collapse | — | UNVERIFIED | none run |
| A8 | `Event.matches_key` `statements.py:2396-2398` | concept key only: no class, polarity or context | — | UNVERIFIED | none run |
| A9 | entity / qualified state / assertion / evidence / source / computational identity | six identity layers | entity = classid/codebook; assertion = cube row coordinate; evidence = row ordinal; computational = cube/`MapTable` frame | partially ADAPTER, rest UNVERIFIED | — |

### B. Evidence and assembly

| # | upstream | contract | native candidate | class | witness |
|---|---|---|---|---|---|
| B1 | `combine_duplicate_stmts` `preassembler/__init__.py:97-185` | group by `matches_key`; keep one generic statement; append each evidence whose key `ev.matches_key() + raw_text + raw_grounding` is new **within the group** | n-ary relation (statement, evidence), one row per raw extraction; prefix-1 groups = statements; distinct prefix-2 keys per statement = surviving evidence | **COMPOSE** | **IND-P03, executed** |
| B2 | duplicate evidence | statement-scoped, not global | prefix-2 under order `[0,1]` | **COMPOSE** | IND-P03 + negative control (global evidence dedup gives 10, upstream 11) |
| B3 | negation (`epistemics.negated`) | not identity; merges into the same statement | under the adapter | **COMPOSE** | IND-P03 r4 |
| B4 | raw → assembled provenance (`prior_uuids`, raw grounding annotation) | every assembled statement enumerates its raw extractions | bucket row ordinals of the prefix-1 group | **COMPOSE** | IND-P03 asserts each group's occurrence list equals the oracle's |
| B5 | occurrence multiplicity | INDRA drops exact-duplicate evidence | the bag keeps all 12 rows; support 11 | **COMPOSE** (stronger than upstream) | IND-P03 `occurrence_multiplicity_survives_deduplication` |
| B6 | `refinement_of` / `combine_related` / `supports` `statements.py:1063`, `refinement.py:179` | per-class partial order over grounded statements, ontology `isa_or_partof` + agent state | entity side: `ogar-obo` saturation; statement side: none; nearest `Cube::reach` over an is-a relation | UNVERIFIED | none run |
| B7 | `find_contradicts` `preassembler/__init__.py:435` | detection only over opposite class pairs; exact class pair `{Activation, Inhibition}` | none as a fold; nearest `thought-git::resolve::decide`, `fusion.rs` | UNVERIFIED | none run |
| B8 | `SimpleScorer` `belief/__init__.py:136-195` | per source `syst + Π rand`, `belief = P_pos·(1 − P_neg)`, f64 | no native evidence → belief fold; F000 is integer | UNVERIFIED (likely REFUSE inside F000) | none run |
| B9 | `set_hierarchy_probs` `:422` | adds evidence of all descendants | depends on B6 | UNVERIFIED | — |
| B10 | `flatten_evidence` | specific statement gains supporters' evidence | depends on B6 | UNVERIFIED | — |
| B11 | grounding (Gilda / Adeft, `disambiguate.py:150`) | winner written into `db_refs`; alternatives kept only as scores | `deepnsm-v2` readings keep alternatives (different design, harvest §5.3) | UNVERIFIED | — |

### C. Model semantics

| # | upstream | native candidate | class |
|---|---|---|---|
| C1 | IndraNet (`assemblers/indranet/assembler.py:487`): nodes keyed by name, unsigned edges dropped from the signed graph, complexes over 3 members skipped | `causal-edge/src/network.rs` | UNVERIFIED |
| C2 | signed model checking (`explanation/model_checker`): unsigned Influence read as positive; graph cached across filters | none; `Cube::reach` is unsigned Boolean reachability | UNVERIFIED |
| C3 | PySB rule construction, EMMAA maintenance, MIRA correspondence | none; EMMAA and MIRA not in this checkout | REFUSE (no executable model projection; graph-traversal parity would not imply dynamical parity) |

### D. Native execution

| # | requirement | class |
|---|---|---|
| D1 | IND-P10: run the composition through a registered `class :: F###` binding | **GAP (typed: needs an F### grouping word or an admitted composition of existing words; no allocation made here)**. B1 runs as a cube entry point (`Cube::nary_groups`), not through `r2il::binding`. |

**Counts** (rows A1–D1, 24): ALIAS 0 · COMPOSE 5 (B1–B5) · ADAPTER 5
(A1, A3, A4, A5, and A9 in part) · GAP 1 (D1) · REFUSE 2 (A6 parity, C3) ·
UNVERIFIED 11. Executed witnesses: 1 gate (IND-P03, four tests) plus one
executed upstream falsifier (R1). Every other row is unexecuted.

## 3. IND-P03: the executed composition

**Fixture** (12 raw extractions, adversarial): one Phosphorylation four
times with an exact duplicate (r0–r3); negated evidence of it (r4); the same
evidence under different raw surface text (r5); a substrate with a
modification (r6, which shares r0's evidence key under another statement);
residue unknown (r7); the inverse modification class (r8); Complex in two
member orders (r9/r10); an Activation (r11).

**Oracle**, run at the pin (Python, scratch venv; external boundary only):

```python
# identity coordinates are taken BEFORE preassembly: combine mutates
# evidence annotations in place, and Evidence.matches_key reads annotations
sk = stmt.get_hash(shallow=True)
agents = stmt.agent_list(deep_sorted=True)
ek = stmt.evidence[0].matches_key() + str([a.db_refs.get('TEXT') for a in agents]) \
     + str([a.db_refs for a in agents])
uniq = Preassembler(ontology=None, stmts=deepcopy(raw)).combine_duplicate_stmts(deepcopy(raw))
```

Upstream result: 6 unique statements, surviving evidence `[5, 1, 1, 1, 2, 1]`.

**Native:** `crates/lance-graph-xlog/tests/indra_p03_dedup.rs`. One arity-2
n-ary relation, one row per raw extraction; `nary_groups(order [0,1], 1)`
for statements, `nary_groups(order [0,1], 2)` for distinct (statement,
evidence). Result: 6 groups, each group's occurrence list equal to the
oracle's, evidence counts `[5, 1, 1, 1, 2, 1]`; 12 occurrences, support 11.

**Negative controls (in the file):** global evidence dedup (order `[1,0]`)
gives 10 where upstream keeps 11; counting occurrences instead of distinct
evidence gives 6 for statement 0 where upstream keeps 5.

**Disable run:** replacing the prefix-2 count with the occurrence count
turns 3 of the 4 tests red (`duplicate_combination_matches_upstream_indra`,
`occurrence_multiplicity_survives_deduplication`,
`occurrences_are_not_evidence`); restored, all four pass.

**What it does not show:** native derivation of statement or evidence
identity (IND-P01, still upstream); a registered F### execution path
(IND-P10); anything about refinement, contradiction or belief.

Command: `cargo test -p lance-graph-xlog --test indra_p03_dedup` (needs the
`../ndarray` sibling).

## 4. GAP / REFUSE register

| id | kind | statement | falsifier |
|---|---|---|---|
| R1 | REFUSE (parity) | Upstream `Conversion` identity concatenates `obj_to` and `obj_from` keys without their lengths, so `Conversion(a, [b], [X])` and `Conversion(a, [], [b, X])` get one `matches_key` and one shallow hash. A native n-ary relation keeps the roles apart; reproducing the upstream merge would mean deliberately collapsing them. Parity on Conversion is refused; the difference is recorded, never reported as a pass. | executed at the pin: `c1.matches_key() == c2.matches_key()` and `c1.get_hash() == c2.get_hash()` both `True` |
| R2 | REFUSE | PySB / EMMAA / MIRA executable-model projection. | no native model projection; out of scope |
| G1 | GAP (typed: registry allocation) | No F### word for grouping, identity, refinement, contradiction or signed path search; IND-P10 cannot be met without an allocation decision by the register owner. | source: F000 `EXECUTABLE` list, `binding.rs:102` |
| G2 | GAP (higher arity × body) | n-ary relations are not joinable by `body_answer` (binary atoms only), so a query over Complex/Conversion members cannot run as a body. | source: `cube/body.rs` binary-atom restriction (census) |
| G3 | GAP (multiplicity) | No XLOG surface returns a bag of bindings; `body_answer`, `materialize_witnesses` and `PairAnswer` are set-valued. Two-sided join size is kept only as an integer (`Cube::join_size`). See §5. | source; D-ASM-11 marked DO NOT BUILD |
| O1 | OPEN | Evidence ownership: IND-P03 uses row ordinals as evidence identity inside one cube; where evidence identity lives durably (O30 `SourceRef`, `EvidenceSourceId`, `DerivationLedger` roots) is EXO-138's question. | — |

Latent upstream defect, not on the identity path:
`BoundCondition.matches_key` (`agent.py:375-377`) stringifies the uncalled
method `self.agent.matches_key`. Statement identity does not use it:
`Agent.state_matches_key` calls `bc.agent.matches_key()` directly
(`agent.py:104-105`).

## 5. CE64 and evidence ownership

- CE64 is an operational edge, not a container for a Statement. A Statement
  with agent state, n-ary roles and an evidence list does not fit 64 bits and
  is not forced to: roles and members live in cube relations (binary or
  n-ary), evidence membership in row ordinals, identity in coordinates.
- INDRA belief is not EPI5 and not NARS F/C (harvest §7.4). Nothing here
  writes F/C, activation (46..49), maturation (50..52) or EPI5 (59..63).
  Raw zero is not Wisdom; an extracted assertion is never certified by
  import.
- EXO-146 (legacy readers of 46..52) and EXO-138 (evidence independence)
  stay open; this work does not depend on either and does not close them.

## 6. Hyperon convergence (candidates only)

From `.arxiv/2026-10_hyperon_metta_to_lance_graph_parity_map.md` (#1498).
HY-Q01..15 are all OPEN on main; none has an executable witness.

| INDRA | Hyperon | shared native capability, if any | preserve |
|---|---|---|---|
| Statement identity (§A) | Atom identity (HY-Q01) | coordinate identity in the cube | INDRA key excludes evidence; equality ≠ unification |
| qualified Agent | typed ordered expression (HY-Q02) | n-ary relation columns | INDRA Complex members are sorted |
| refinement (B6) | matching / substitution (HY-Q03) | none yet | matching yields a bag of substitutions; refinement is a partial order without variables |
| evidence collection (B1) | multiple results / bag (HY-Q04) | **`nary_groups` bag + prefix groups (IND-P03)** | statements are a set, evidence a bag; empty / unreduced / Error have no INDRA counterpart |
| assembly recipe | rewrite / procedure (HY-Q05) | none | rewrite constructs new terms |
| model query (C2) | evaluation | none | path search ≠ term reduction |
| context | space / view (HY-Q08) | cube frame | scope, not a statement field |
| belief | PLN / NARS | none shared | never averaged or equated |

The `b4_nondeterm.metta` falsifier stands: `(pair (bin) (bin))` gives four
results. A presence mask that selects two rows does not preserve the binding
product; `nary_groups` keeps the multiplicity of stored rows, not of a
binding product computed from a body (G3). Council G5 now routes b4 as a
routing fixture and moves multiplicity to a `bag.metta` fixture that does
not exist yet (`metta-datalog-assimilation-v1-council-v3.md:261-268`).

## 7. Decisions for the operator

1. Whether a grouping word (or an admitted composition) may be allocated in
   the F### register for IND-P10, and by whom (G1).
2. Whether Conversion's upstream identity collision (R1) is recorded only,
   or also reported upstream.
3. Whether IND-P01 (native identity derivation for qualified agents) is in
   scope at all, given that agent state has no native coordinate scheme (A2).
