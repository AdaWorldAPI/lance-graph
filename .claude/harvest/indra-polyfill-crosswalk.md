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
| A2 | `Agent.state_matches_key` `agent.py:94-107` | mods, mutations (sorted, duplicates kept), activity, location, bound conditions (sorted by name) participate in identity | ⊘ was UNVERIFIED (2026-12-13). Now: bag of incidence rows over one entity identity, compared by n-ary grouping (§8.2) | **COMPOSE** (entity grounding itself stays ADAPTER, A1) | IND-P01, executed: agrees with the structural oracle on 21/21 cases |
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

> ⊘ Updated 2026-12-14 (§8): A2 moves UNVERIFIED → COMPOSE (IND-P01), and
> W16 adds a third REFUSE (bound-condition order). Counts now (rows A1–D1
> plus R3, 25): ALIAS 0 · COMPOSE 6 · ADAPTER 5 · GAP 1 · REFUSE 3 ·
> UNVERIFIED 10. D1 is split into typed sub-gaps in §8.1. Executed: IND-P03
> (7 tests), IND-P03 registered part (4 tests), IND-P01 (5 tests), and three
> executed upstream observations (R1, R3, cycle).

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

## 8. Round 2 (2026-12-14): grouped admission, IND-P01, IND-P03 extended

Main at `4aba32027` (#2376 merged). Upstream INDRA `master` is still
`7ae3337`, the pin.

### 8.1 Why grouping is not a registered method yet: six questions, kept apart

Read at lance-graph `f5c0a3a4d` and ndarray `9d45957`.

- The binding seam translates only words that push exactly one value. The
  comment on `EXECUTABLE` (`crates/lance-graph-r2il/src/binding.rs:96-105`)
  reads: "`GROUP_SUM` and `KEEP` write a sink and push nothing; everything
  else is unimplemented in the dialect. They are refused by name".
  `run_steps` refuses any step that does not leave exactly one value
  (`:733-738`, `ResultArity`). The native path returns at most
  `MAX_NATIVE_OUTPUTS = 8` scalars (`binding_native.rs:62`).
- The grouped maths exists below the binding: ndarray
  `masked_group_count_u32`, `masked_group_power_sums_i32`
  (`simd_masking_ops.rs:1987, 2376`); mask-risc `GroupReduce`,
  `GroupPowerSumsI32`, `GroupCrossPowerSumsI32` (`ir.rs:463-506`), all
  writing a caller-owned sink of K groups. Quack's grouped aggregates lower
  onto them and depend on neither dt64 nor r2il.
- `KEY_RUNS` (`ir.rs:390-410`) counts runs of equal keys that contain a
  selected row, on a lane that must be non-decreasing over every row; an
  unordered lane is refused (`LaneNotOrdered`). It pushes one scalar.
- XLOG `nary_groups` runs its own per-call counting sort over row ordinals
  and calls none of the above.

| sub-demand | class | evidence |
|---|---|---|
| (a) number of distinct statements | **E, already met** | executed through a registered method: `KEY_RUNS` over the statement lane = 6 (`r2il tests/integration/indra_key_runs.rs`) |
| (a′) number of distinct (statement, evidence) pairs | **B** (needs a stored key-ordered pair projection) | intake order is refused (`LaneNotOrdered`); over a key-ordered projection the method gives 11 |
| (b) per-group cardinality vector | **C + D** (+ E: no F000 word names grouped COUNT) | maths exists (mask-risc `GroupReduce Count`); a binding returns scalars only and sinks are refused by name |
| (c) per-group distinct secondary count | **B** over (b) | pair-key grouped count, then non-zero slots per statement block; no named step does the last part |
| (d) per-group membership (row ordinals) | **A at the executor layer** | no mask-risc terminal, Quack aggregate or ndarray kernel returns it; only XLOG's host-side `nary_groups` |
| (e) grouped sufficient state (PowerSums per group) | **B / F** | terminal and kernel exist; no Quack aggregate, dialect arm or opcode |
| (f) returning any of (b)–(e) from a registered binding | **C + D** | scalar-only result shape; no lawful grouped sink |

The shared demand (INDRA grouping, conditional-entropy counts, XLOG grouped
body results, Hyperon binding multiplicity) is a grouped terminal with a
per-group result shape. It is not an INDRA operation, and no address is
proposed here: the register owner proposes the representation, the operator
approves an allocation. Repeating a scalar method once per key is named only
as a reference arm and was not run.

### 8.2 IND-P01: qualified identity

**Native authorities** (identity census): `NodeGuid` (16 bytes, byte
equality) is the entity key; OBO grounding maps namespace → classid high half
and CURIE → family:identity rail, for MONDO, HP, UBERON, PATO and RO only.
Fields are `(classid, SchemaRev, position)`. No scheme for modifications,
mutations, activity, location or bound conditions exists in ogar-obo,
ogar-ro, ogar-vocab or the lance-graph crates searched; the contracts argue
against minting an entity per state (fresh slot, never re-minted key).
Nothing composes the parts into a qualified-agent key, and no unordered
n-ary role multiset exists as a contract.

**Law tested:** qualified identity = the bag of incidence rows
`(dimension, a, b, c, d)` over one entity row: MOD and MUT as bags (order
free, repeats kept), ACT and LOC at most one with absence meaning unknown,
BOUND as a bag of (partner class, bound) with the partner classified first.
Equality = equal bags, decided by `nary_groups` at prefix 5 (incidence) and
prefix 6 (incidence, owner). No hash. Statements use role rows; a Complex is
a bag of MEMBER rows, a Conversion has SUBJ, FROM and TO rows.

**Upstream behaviour recovered** (`indra/statements/agent.py` at the pin):
entity key = first grounding in `default_ns_order` (FPLX, UPPRO, HGNC, UP,
CHEBI, GO, MESH, MIRBASE, DOID, HP, EFO), else the name (`:78-92`, `:15`);
state key = sorted mod keys (type, residue, position, is_modified) with
repeats kept, sorted mutation keys (position, from, to), activity (type,
active) or None, location, the number of bound conditions, and the bound
conditions as (partner `matches_key()`, is_bound) **sorted by partner name
only** (`:94-107`).

**Cases** (21 discriminating pairs, upstream executed; independent
structural oracle from constructor arguments):

| case | upstream equal | structural equal | native equal |
|---|---|---|---|
| W01 mods in two orders | yes | yes | yes |
| W02 different modification type | no | no | no |
| W03 / W03b different residue / position | no | no | no |
| W04 active vs inactive | no | no | no |
| W04b inactive vs activity unknown | no | no | no |
| W05 bound vs unbound | no | no | no |
| W06 binding unknown vs explicitly unbound | no | no | no |
| W07 same name, different grounding | no | no | no |
| W08 same grounding, different surface name | yes | yes | yes |
| W08b ungrounded, name fallback | yes | yes | yes |
| W09 two qualified states of one entity | no | no | no |
| W09b duplicate modification | no | no | no |
| W09c nested partner state | no | no | no |
| W10 Complex member permutation | yes | yes | yes |
| W11 Complex multiplicity change | no | no | no |
| W12 Conversion role reversal | no | no | no |
| **W13 Conversion role-boundary collision** | **yes** | no | no — parity refused (R1) |
| W14 different evidence, same statement | yes | yes | yes |
| W15 identical evidence, different statements | no | no | no |
| **W16 two same-name partners, two orders** | **no** | yes | yes — parity refused (R3) |

Evidence identity (W14/W15) is covered by IND-P03: evidence keys differ for
different evidence and are equal across statements, and deduplication is
statement-scoped.

**Witness:** `crates/lance-graph-xlog/tests/indra_p01_qualified_identity.rs`,
5/5. Disable runs: comparing presence instead of counts (set, not bag) fails
both oracle tests; removing the cycle guard fails the refusal test.

**Scope decisions:**
- Grounding choice (which namespace wins) stays ADAPTER (A1).
- Nesting is two levels, bottom-up; a cyclic bound description is refused
  (upstream raises `RecursionError` on one, executed).
- The incidence rows are hand-written per case; no ingestion path produces
  them, and nothing here is a production relation owner.

### 8.3 IND-P03 extended

- **Exact surviving evidence membership per statement** equals upstream's,
  by evidence identity, not only by count; upstream's membership was
  invariant over 200 shuffled inputs.
- **Duplicate provenance:** upstream keeps one `prior_uuids` entry for the
  evidence shared by r0 and r3, and which one depends on input order; the
  native (statement, evidence) bucket holds both occurrences, independent of
  order. Membership parity holds; the provenance choice is a recorded
  difference, not reproduced.
- **Permuted intake** gives the same buckets once ordinals are mapped back.
- Merged annotations (`annotations['agents']`, `prior_uuids`) are Python
  object mutation and are not reproduced on the native path.
- Disable runs: grouping pairs at prefix 1 fails membership and provenance;
  dropping the ordinal map-back fails the permutation test.
- Still a stored n-ary relation grouped by the cube, not borrowed execution
  over a virtual correlated body.

### 8.4 Register additions

| id | kind | statement | falsifier |
|---|---|---|---|
| R3 | REFUSE (parity) | Upstream sorts bound conditions by partner name only, so an agent bound to two same-name partners in different states gets two keys depending on input order. The native bag gives one identity. | executed at the pin (W16) |
| G1a–G1f | GAP (typed) | §8.1 table replaces the single G1. | sources cited there |
| O2 | OPEN | Recursive identity beyond two levels: neither supported nor refused by any native contract found; IND-P01 refuses cycles by construction. | — |

### 8.5 Upstream report

A draft report for the Conversion collision is at
`.claude/harvest/indra-upstream-report-conversion-draft.md`, for operator
review, not submitted. Its reproducer was run as written at the pin (outputs
`True`, `True`, `1`, `2`). Upstream issue #659 (closed 2020) concerns a
non-reproducible Conversion hash and names no role-boundary cause; no report
of this collision was found in the searched issues and PRs.

### 8.5a Report status (2026-12-14)

Both reports are final and publication is pending until actual upstream issue
URLs exist:

- R1: `.claude/harvest/indra-upstream-report-conversion-draft.md`
  (reproducer executed: `True`, `True`, `1`, `2`).
- R3: `.claude/harvest/indra-upstream-report-r3-draft.md`
  (reproducer executed: `False`, `False`, `2`).

Both were verified at `7ae3337`, the commit of the fork `AdaWorldAPI/indra`
and of upstream `HEAD`. All execution in this workspace runs against the
fork checkout.

### 8.6 Boundaries restated

- **Evidence independence:** IND-P03 deduplicates by INDRA's
  statement-scoped evidence key. That is evidence identity, not NARS source
  independence (EXO-138; CogFlow G5-W is INDRA sub-check P.1). Each boundary
  — raw extraction → evidence identity → statement association → independent
  root admission → sufficient-state accumulation → terminal F/C projection —
  keeps its own obligation.
- **EXO-146:** stays Todo and unclaimed. Migration tests must show legacy
  verdict preservation, canonical maturation interpretation, refusal of the
  wrong reading, unbound presence, explicit admitted zero and legacy
  plasticity; the two readings need not return the same value.
- **Hyperon:** IND-P01 is structural equality over grounded identities.
  It is not unification, a qualified state is not a variable binding, and a
  stored bag is not a computed bag of substitutions. No HY-Q gate is
  claimed.

## 9. IND-P02 proposal: grounding identity, alternatives and ambiguity

**Status:** PROPOSAL. The upstream probe below was executed against the fork
checkout at `7ae3337`; no native witness exists yet.

### 9.1 Upstream behaviour, executed

`get_grounding` (`indra/statements/agent.py:695-723` at the pin) walks
`default_ns_order` (FPLX, UPPRO, HGNC, UP, CHEBI, GO, MESH, MIRBASE, DOID, HP,
EFO), skips missing or empty ids, takes the **first element** when the value
is a list, and otherwise falls back to the agent name.

| case | upstream result |
|---|---|
| G01 a namespace holding a list, in two orders | **identity changes** (first element wins) |
| G02 lower-priority alternative differs | ignored (identity equal) |
| G03 extra lower-priority namespace | ignored |
| G04 FPLX present with HGNC | FPLX wins |
| G05 namespace outside the order | name fallback |
| G06 empty id in a higher namespace | skipped, next namespace used |
| G07 only `TEXT` | name fallback; `TEXT` never enters identity |
| G08 grounded vs ungrounded, same name | differ |

G01 is a third input-order dependence in upstream identity, after R1 and R3.
Upstream issue #659 (a Conversion hash that did not reproduce, whose agents
carry multi-element CHEBI lists) is consistent with it. That is an
observation, not a diagnosis.

### 9.2 Proposed native witness (no shared substrate change)

- **Law:** an agent's grounding is a bag of candidate rows
  `(namespace rank, namespace, id, list position)`. Identity reads one
  preferred grounding, chosen by the lowest rank, then by a stated tie rule
  within a list. The other candidates are carried as incidence and never
  dropped. Ambiguity is a list of more than one element under the preferred
  namespace: it is reported, not silently resolved.
- **Executable path:** the preferred-rank selection is `MIN` over a rank lane
  under the agent's row mask, an F000 word already executable through a
  registered method (IND-P03 used `KEY_RUNS` the same way). Comparison of
  identities reuses IND-P01's bag comparator. No new hash, no entity minted
  per grounding, no F### allocation.
- **Oracle:** the fork's `get_grounding`, executed, plus an independent
  structural oracle. Parity is refused on G01: a native preferred grounding
  must not depend on list order. It reports the ambiguity instead.
- **Cases:** G01–G08 plus the native ambiguity flag. Negative controls: set
  instead of bag for alternatives, ignoring rank, and ignoring the empty-id
  skip.
- **Disable runs:** replace `MIN` with first-row, and drop the ambiguity
  report.

### 9.3 Remaining UNVERIFIED rows, ordered for later milestones

1. B7 contradiction: detection only upstream, over exact class pairs; a
   native fold over IND-P01 identities with a polarity column.
2. B6 refinement: needs an entity is-a relation (ogar-obo saturation covers
   MONDO/HP/UBERON/PATO/RO, not HGNC/FPLX). Ask the ontology owner before
   anything is proposed.
3. B8 belief arithmetic: float probabilities, while F000 is integer. Likely
   REFUSE inside F000. A reference arm against `test_belief_engine.py` would
   decide it.
4. A7 / A8 Influence and Event identity: small extensions of the IND-P01 law.
5. C1 / C2 IndraNet and signed model checking: blocked on signed path search
   (none native).

Grounding comes first because every later row (refinement, contradiction,
belief) compares grounded identities, and G01 shows those are unstable
upstream.

### 9.4 IND-P02 widened to three layers (2026-12-14)

The three-repository census (`.claude/harvest/indra-three-repo-census.md`)
found grounding decided in three places, each independently written:

- INDRA `get_grounding`: first element of a list wins (G01).
- CoGEx: lowercase bioregistry CURIE normalisation of node ids
  (`representation.py:281-301`).
- indra_agent: a single-term gate rejects a top score below 0.5, or any of
  the top 5 within 0.3 of it (`autoclient_tools.py:430-454`); batch grounding
  takes the first match with no gate (`:1308-1326`).

IND-P02 therefore uses one candidate fixture for all three. The native
decision must be independent of list order and of single versus batch mode,
and it must report ambiguity, never resolve it silently. Upstream behaviour is
recorded per layer: parity where it is order-free, refused where it depends
on order or mode. Only the INDRA layer has been executed so far (G01–G08);
the CoGEx and indra_agent arms come from reading the code.
