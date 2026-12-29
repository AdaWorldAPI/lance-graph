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
| C2 | signed model checking (`explanation/model_checker`): unsigned Influence read as positive; graph cached across filters | ⊘ was "none, UNVERIFIED". Now: two presence planes grown together by `Cube::body_pair_over`, one relation per sign (§16) | **COMPOSE** (IND-P09, executed) |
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

The report for the Conversion collision is at
`.claude/harvest/indra-upstream-report-conversion-draft.md`. Its text is
final; publication is pending until an upstream issue URL exists (§8.5a). Its reproducer was run as written at the pin (outputs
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

Two calls, kept apart:

- `get_grounding` (`indra/statements/agent.py:695-723` at the pin; the
  `Agent.get_grounding` method at `:110-121` delegates to it) walks
  `default_ns_order` (FPLX, UPPRO, HGNC, UP, CHEBI, GO, MESH, MIRBASE, DOID,
  HP, EFO), skips missing or empty ids, and takes the **first element** when
  the value is a list. With no match it returns `(None, None)`.
- `Agent.entity_matches_key` (`:78-92`) uses that result when present and
  otherwise falls back to the **agent name**. The name fallback in the table
  below belongs to this call, not to `get_grounding`.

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
   (none native). ⊘ C2 done 2026-12-29 (IND-P09, §16).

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

### 9.5 Grounding is not identity (refinement, 2026-12-14; supersedes the §9 and §9.4 framing)

> ⊘ §9 and §9.4 proposed that "`MIN` over a rank lane selects the preferred
> grounding" and that IND-P02 compares *identity* on the result. That joined
> four separate things. The text stays as written; read it through this
> section. EXO-50 /010 asked its questions in the same framing and is
> corrected by /011.

**Four layers, kept apart:**

| layer | question it answers | where it lives natively (proposed) |
|---|---|---|
| entity identity | what the thing is | the resolved entity id; IND-P01's incidence bag over it |
| grounding candidate | what a mention might refer to | a candidate mask over (mention, candidate) incidence rows; every alternative kept |
| preference | which reading is currently favoured | an order or rank over candidates; `MIN` reads it |
| evidence | why that reading is favoured | the score, source and context rows behind each candidate |

`MIN` over a rank lane gives the **preferred namespace or candidate rank**.
It does not make two candidates the same entity, and it does not make a
candidate biologically correct. An authoritative mapping states equivalence
(for example HGNC ↔ UniProt). Disambiguation narrows the candidate mask from
evidence. When evidence does not separate the candidates, the mask keeps all
of them and reports the ambiguity. Nothing picks a winner just to produce a
unique identity.

**What the identity comparator reads.** IND-P01's bag comparator receives
only **resolved entity identities**: no candidate rows, no list positions, no
preference ranks, no scores. Candidates, preference and evidence are incidence
rows outside that comparison. So two agents with the same resolved entity and
different alternatives compare equal (matching upstream G02/G03), and
reordered candidates cannot change the result. If a mention is not resolved
(its candidate mask holds more than one entity), the identity comparison
refuses and reports the ambiguity. It does not fall back to the preferred
candidate, because a preference is not an identity.

**What list position means in the three pinned repositories (read and
executed, not inferred):**

- **INDRA, biology agents.** No in-tree biology producer writes a list into
  `db_refs`. The producers either reduce to one value or refuse:
  - ontology standardization keeps `sorted(mapped_db_ids)[0]` for a
    one-to-many mapping (`ontology/standardize.py:111`). This is a
    lexicographic minimum: deterministic, but it carries no meaning, and the
    other targets are dropped;
  - BioPAX drops any multi-valued xref entirely (`biopax/processor.py:1035-1040`);
  - Gilda and Adeft write the single top result into `db_refs`. Gilda keeps
    the full scored list in `evidence[0].annotations['agents']['gilda']`
    (`grounding_mapper/disambiguate.py:209`).

  So `Agent.get_grounding`'s `db_id[0]` (`agent.py:720-721`, G01) acts on a
  shape that only arrives from outside, such as deserialised JSON, with no
  declared contract. G01 shows order dependence. Without a declared contract
  it does not show an error. Status: **UNDECLARED CONTRACT**, no longer
  "defect".
- **INDRA, concepts (world-modelling).** Scored lists `[(id, score), …]` are
  real and produced in-tree. `Concept.get_grounding` sorts by score
  (`concept.py:65-72`), and upstream's own test pins the result as
  independent of order (`test_statements.py:1755-1762`, d5/d6). The sort is
  stable, so **equal scores are broken by list position**. Two consumers also
  disagree about what position means:
  - preassembler grounding normalisation treats index 0 as "the top
    grounding" for its polarity flip (`preassembler/__init__.py:512-522`);
  - `get_grounding` re-sorts by score instead.
- **INDRA, contextual disambiguation.** Adeft and Gilda disambiguate from
  **text** context, taken from `stmt.evidence[0]` only, so the choice depends
  on evidence order. Adeft refuses below precision 0.5 and removes the
  grounding (`disambiguate.py:137-146`). Using other agents in the statement
  as context is an open NOTE in the source (`:81`, `:190`), not implemented.
- **CoGEx.** Grounding happens at ingestion, before the graph exists:
  - every Gilda call takes `matches[0]`, with no score gate
    (`cellmarker.py:195-200`, `gwas/__init__.py:120-128`,
    `odinson/document.py:268-274`, `cbioportal/__init__.py:185-191`; the last
    also keeps the first *name* that grounds);
  - `indra_db/__init__.py:464-467` re-implements the namespace walk without
    INDRA's list branch or its empty-value skip, so the two implementations
    disagree on those inputs;
  - SIDER keeps every scored candidate, but only in an off-graph curation TSV
    (`sider/__init__.py:212-226`).

  Queries then match exact CURIEs. **No graph-constraint disambiguation
  exists.**
- **indra_agent.**
  - The single-term gate is the only place in the three repositories that
    keeps ambiguity explicitly. Below 0.5, or with another top-5 candidate
    within 0.3, it returns the candidate list to the caller and grounds
    nothing (`autoclient_tools.py:430-454`).
  - It does not collapse candidates that name the same entity in two
    namespaces before that check (`:1225-1236`), so equivalent candidates can
    count as ambiguous (from reading; whether Gilda merges them first is
    UNVERIFIED).
  - Batch mode takes the first candidate after the namespace filter
    (`:1308-1326`).
  - The graph-context enrichment was removed as "minimal value"
    (`enrichment.py:239-241`).

**Consequence for the proposed loop** (grounding → refinement → contradiction
→ mechanistic path → evidence aggregation → contextual disambiguation, fed
back into grounding): none of the three repositories closes it. INDRA
disambiguates from text, and lists graph context as a to-do. CoGEx grounds
before it has a graph. indra_agent defers to an external caller. The loop is
therefore an **architectural hypothesis with no reference implementation**.
The parity witnesses below cover the open links one at a time; the loop
itself would be a native-only experiment, checked only by the structural
oracle.

**Revised IND-P02 witnesses.** Upstream values below were executed at
`7ae3337` (`oracle/ind_p02_refined.py`, `ind_p02_e.py`). The structural
column is the native law to be pinned.

| id | case | upstream (executed) | structural law |
|---|---|---|---|
| P2-01 | unranked candidates, permuted (`HGNC: [1,2]` vs `[2,1]`) | `1` vs `2`: depends on order | candidate mask {1,2} for both; preference undefined; ambiguity reported |
| P2-02 | explicitly ranked (scored), permuted | `a` both: independent of order | same mask; preference = max score = `a`; identical across permutations |
| P2-03 | equal-rank tie (`a`,`b` both 0.9), permuted | `a` vs `b`: tie broken by position | mask {a,b}; preference tie → ambiguity reported, no winner |
| P2-04 | duplicate occurrence (`[1,1]`) vs single (`[1]`) | `1` both | mask {1} for both (candidate identity is a set); occurrence count kept as evidence multiplicity |
| P2-05 | conflicting namespace preference (HGNC and FPLX present) | `ns_order` decides: FPLX default, HGNC when reordered | both candidates kept; preference is a parameter, never stored as identity |
| P2-06 | ungrounded mention | refinement key `('NAME', name)`: identity from a string, case-sensitive | no entity identity; the mention stays unresolved; no candidate is minted |
| P2-07 | same entity in two namespaces with an authoritative mapping (HGNC:6840 / UP:Q02750) | different groundings, `matches_key` differs | equivalent only through the stated mapping; with no mapping, two candidates |
| P2-08 | one-to-many mapping (standardization) | lexicographic minimum kept, others dropped | all mapped targets kept as candidates |
| P2-09 | single vs batch mode (indra_agent) | single: refuse with options; batch: first match | one decision, the same in both modes |
| P2-10 | context narrows the candidates (text or graph) | text only, from `evidence[0]` | narrowing is a mask AND with evidence-supported candidates; an empty result is reported, never filled |

P2-08 needs INDRA's ontology resources, P2-09 needs Gilda results, and P2-10
needs a context fixture. Those three use recorded inputs, not live services.
No reference implementation demonstrates graph-constraint narrowing (P2-10
with graph context). That half has only the structural oracle and is labelled
**native-only, no parity claim**.

**Boundaries:** test-only; test-local integer ids unless an owner names an
authority (EXO-50 /010 is unanswered). `MIN` only reads a rank lane that
already exists. No F### allocation, identity hash, entity per candidate,
registry entry or graph engine.

**Reference oracle (executed at `7ae3337`, upstream INDRA importable from the fork checkout):**

```python
import sys; sys.path.insert(0, '/home/user/indra')
from indra.statements import Agent, Concept
from indra.statements.agent import get_grounding
from indra.preassembler.refinement import get_agent_key
P = print
# W-A unranked permutation on Agent (no score) -> position decides
P('A1', Agent('x', db_refs={'HGNC': ['1', '2']}).get_grounding(), Agent('x', db_refs={'HGNC': ['2', '1']}).get_grounding())
# W-B explicitly ranked (Concept scored list): permutation-invariant (upstream test d5/d6)
P('B1', Concept('c', db_refs={'WM': [('a', 1.0), ('b', 0.8)]}).get_grounding(), Concept('c', db_refs={'WM': [('b', 0.8), ('a', 1.0)]}).get_grounding())
# W-C equal-rank ambiguity: tie resolved by position (stable sort)
P('C1', Concept('c', db_refs={'WM': [('a', 0.9), ('b', 0.9)]}).get_grounding(), Concept('c', db_refs={'WM': [('b', 0.9), ('a', 0.9)]}).get_grounding())
# W-B' scored list given to an Agent (not Concept): no re-sort
P('B2', Agent('x', db_refs={'WM': [('b', 0.8), ('a', 1.0)]}).get_grounding())
# W-D duplicate occurrence vs distinct identity
P('D1', Agent('x', db_refs={'HGNC': ['1', '1']}).get_grounding(), Agent('x', db_refs={'HGNC': ['1']}).get_grounding())
# W-E conflicting namespace preference: ns_order decides
ag = Agent('x', db_refs={'HGNC': '6871', 'FPLX': 'MEK'})
P('E1', ag.get_grounding(), ag.get_grounding(ns_order=['FPLX','HGNC']))
# W-F ungrounded mention: refinement key falls back to NAME
P('F1', get_agent_key(Agent('p53', db_refs={'TEXT': 'p53'})), get_agent_key(Agent('p53', db_refs={'TEXT': 'TP53'})), get_agent_key(Agent('P53', db_refs={})))
# empty string grounding skipped
P('F2', Agent('x', db_refs={'HGNC': '', 'UP': 'P1'}).get_grounding())
ag = Agent('x', db_refs={'HGNC': '6871', 'FPLX': 'MEK'})
print('E1', ag.get_grounding(), ag.get_grounding(ns_order=['HGNC','FPLX']))
a=Agent('MAP2K1', db_refs={'HGNC':'6840'}); b=Agent('MAP2K1', db_refs={'UP':'Q02750'})
print('G1', a.get_grounding(), b.get_grounding(), a.matches_key()==b.matches_key())
```

Output: `A1 (HGNC,1) (HGNC,2)` · `B1 (WM,a) (WM,a)` · `C1 (WM,a) (WM,b)` · `B2 (None,None)` (WM is outside the default order) · `D1 (HGNC,1) (HGNC,1)` · `E1 (FPLX,MEK)` default, `(HGNC,6871)` with HGNC first · `F1 (NAME,p53) (NAME,p53) (NAME,P53)` · `F2 (UP,P1)` · `G1 (HGNC,6840) (UP,Q02750) False`.

**Executed (2026-12-14).** `crates/lance-graph-xlog/tests/indra_p02_grounding.rs`
pins P2-01..P2-10 plus two cross-checks (an ambiguous mention is refused, not
compared by its preference; every answer is independent of row order): 12
tests pass, and five disable runs (preference decides identity, empty context
fills, tie broken by position, mapping ignored, occurrences counted as
candidates) each go red. Board entry
`.claude/board/entries/2026-12-14-indra-polyfill-p02-grounding.md`.

## 10. IND-P04: CoGEx reverse causal reasoning (2026-12-15)

Census candidates #3 (independent-maximum confidence filter) and #5 (RCR
tallies) together. Witness `crates/lance-graph-xlog/tests/indra_p04_rcr.rs`;
board entry `.claude/board/entries/2026-12-15-indra-polyfill-p04-rcr.md`.

| | parity adapter (reproduces upstream) | native law |
|---|---|---|
| confidence | max belief and max evidence per (regulator, sign, gene), separately | both thresholds on one statement |
| size | size of pos plus size of neg | distinct downstream genes |
| tally | ambiguous = conflict + unknown | conflict and unknown apart |

Executed upstream (CoGEx `f642c1c`): without a filter A 3/1/3, C 0/1/6,
D 2/0/5; with belief ≥ 0.5 and evidence ≥ 3, A 3/2/2, D 2/0/5. The native law
gives A 2/2/3 under the filter and skips D in both runs.

**Reference oracle** (run with indra and indra_cogex on the path):

```python
import sys; sys.path[:0]=['/home/user/adaworldapi/indra_cogex/src','/home/user/indra']
import indra_cogex.client.enrichment.signed as s, indra_cogex.client.enrichment.utils as u
# (regulator, gene, belief, evidence_count): one row per statement
POS = [('A','g1',0.9,1),('A','g1',0.2,5),('A','g2',0.8,4),('A','g3',0.7,3),('A','g4',0.6,2),
       ('B','g1',0.9,9),('B','g2',0.9,9),
       ('D','g1',0.9,9),('D','g2',0.9,9),('D','g3',0.9,9),
       ('C','g5',0.4,10),('C','g6',0.99,1),('C','g7',0.8,8),('C','g8',0.8,8)]
NEG = [('A','g4',0.9,6),('A','g5',0.95,7),('B','g3',0.9,9),('C','g6',0.99,10),('D','g3',0.9,9)]
CURIE = {'A':'hgnc:1','B':'hgnc:2','C':'hgnc:3','D':'hgnc:4'}
def rows(stmts):
    by = {}
    for r,g,b,e in stmts: by.setdefault(r, []).append(('hgnc:'+g, b, e))
    return [[CURIE[r], r, v] for r, v in by.items()]
class Fake:
    def __init__(s, r): s.r = r
    def query_tx(s, q): return s.r
pos = u.collect_genes_with_confidence(query='', client=Fake(rows(POS)))
neg = u.collect_genes_with_confidence(query='', client=Fake(rows(NEG)))
def run(mb, me):
    s.get_positive_stmt_sets = lambda **k: u.filter_gene_set_confidences(pos, k['minimum_belief'], k['minimum_evidence_count'])
    s.get_negative_stmt_sets = lambda **k: u.filter_gene_set_confidences(neg, k['minimum_belief'], k['minimum_evidence_count'])
    df = s.reverse_causal_reasoning(['g1','g2','g4','g6'], ['g5','g3','g9'], client=Fake([]), minimum_belief=mb, minimum_evidence_count=me)
    return sorted((r['curie'], int(r['correct']), int(r['incorrect']), int(r['ambiguous'])) for _, r in df.iterrows())
print('FILTER_A', sorted(u.filter_gene_set_confidences(pos, 0.5, 3)[('hgnc:1','A')]))
print('NOFILTER', run(None, None))
print('FILTER', run(0.5, 3))
```

## 11. IND-P05: CoGEx over-representation table (2026-12-15)

Census candidate #4. Witness `crates/lance-graph-xlog/tests/indra_p05_ora.rs`;
board entry `.claude/board/entries/2026-12-15-indra-polyfill-p05-ora.md`.

Upstream table `[[|Q∩T|, |Q\T|], [|T\Q|, universe − |T∪Q|]]`. The callers
trim T to the background, never Q, and take the universe as the length of the
caller's background list. Executed at `f642c1c` with background {g1..g4} and
target {g1, g2}: query {g1, g3} gives `[[1, 1], [1, 1]]`; {g1, g3, x} gives
`[[1, 2], [1, 0]]`; {g1, x, y, z} gives `[[1, 3], [1, -1]]`, on which
`fisher_exact` raises. The native law (background applied once to Q, T and
the universe) gives `[[1, 1], [1, 1]]` and `[[1, 0], [1, 2]]` for the last two.

**Reference oracle** (run with indra and indra_cogex on the path):

```python
import sys; sys.path[:0]=['/home/user/adaworldapi/indra_cogex/src','/home/user/indra']
import indra_cogex.client.enrichment.discrete as d
U = {'g1','g2','g3','g4'}                      # background, count 4
T = {'g1','g2'}                                # target set, already within U
cases = {
  'inside':   {'g1','g3'},                     # query within U
  'outside1': {'g1','g3','x'},                 # one query gene outside U
  'outside3': {'g1','x','y','z'},              # three outside U
}
for k, q in cases.items():
    t = d._prepare_hypergeometric_test(q, T, len(U))
    print(k, t.tolist())
try:
    print('ORA', d._do_ora({('c:1','T'): T}, cases['outside3'], len(U)).to_dict('records'))
except Exception as e:
    print('ORA-ERROR', type(e).__name__, e)
```

## 12. IND-P06: CoGEx statement → graph edges (2026-12-15)

Census candidate #2 (the edge half; the induced-subnetwork half is Cypher and
stays reading-only). Witness `crates/lance-graph-xlog/tests/indra_p06_edges.rs`;
board entry `.claude/board/entries/2026-12-15-indra-polyfill-p06-edges.md`.

Executed at `f642c1c`: s1 Phosphorylation(A, B) → A→B; s2 Complex(A, B, C) →
six ordered pairs; s3 Complex(A, A) → A→A twice; s8 Activation(E, B) with E
grounded HGNC `''` and UP `P1` → `HGNC:`→B. No edge for s4 (four members),
s5 (Conversion), s6 (one agent), s7 (ungrounded agent), s9 (no subject) or the
repeated s1 row. The native law keeps every statement as role rows, projects
pairs as a set per statement (A→A once), grounds by skipping empty ids
(UP:P1→B), and reports each statement without an edge with its reason.

**Reference oracle** (run with indra and indra_cogex on the path, and an
empty `trialsynth` stub for an import that does not affect this processor):

```python
import sys, gzip, csv, json, pickle, tempfile, pathlib
sys.path[:0]=['/tmp/claude-0/s/550583585346/scratchpad/stubs','/home/user/adaworldapi/indra_cogex/src','/home/user/indra']
import types, importlib
import indra_cogex
_pkg = types.ModuleType('indra_cogex.sources')
_pkg.__path__ = ['/home/user/adaworldapi/indra_cogex/src/indra_cogex/sources']
sys.modules['indra_cogex.sources'] = _pkg   # skip the package __init__ (it imports every processor)
m = importlib.import_module('indra_cogex.sources.indra_db')
from indra.statements import *
def ag(n, ns='HGNC', i=None, **extra):
    refs = {'TEXT': n}
    if ns: refs[ns] = i if i is not None else n
    refs.update(extra)
    return Agent(n, db_refs=refs)
A, B, C, D = ag('A','HGNC','1'), ag('B','HGNC','2'), ag('C','HGNC','3'), ag('D','HGNC','4')
UNG = Agent('U', db_refs={'TEXT': 'U'})
EMPTY = Agent('E', db_refs={'TEXT': 'E', 'HGNC': '', 'UP': 'P1'})
ev = lambda: [Evidence(source_api='reach', text='t')]
S = [
  ('s1', Phosphorylation(A, B, evidence=ev())),
  ('s2', Complex([A, B, C], evidence=ev())),
  ('s3', Complex([A, A], evidence=ev())),
  ('s4', Complex([A, B, C, D], evidence=ev())),
  ('s5', Conversion(A, [B], [C], evidence=ev())),
  ('s6', Autophosphorylation(A, evidence=ev())),
  ('s7', Activation(A, UNG, evidence=ev())),
  ('s8', Activation(EMPTY, B, evidence=ev())),
  ('s9', IncreaseAmount(None, B, evidence=ev())),
]
hashes = {k: 100 + i for i, (k, _) in enumerate(S)}
d = pathlib.Path(tempfile.mkdtemp())
def write(name, rows):
    with gzip.open(d / name, 'wt') as f:
        w = csv.writer(f, delimiter='\t')
        for r in rows: w.writerow(r)
rows = [(hashes[k], json.dumps(s.to_json())) for k, s in S]
rows.append(rows[0])  # a repeated hash row
write(m.unique_stmts_fname.name, rows)
write(m.processed_stmts_fname.name, rows)
pickle.dump({h: {'reach': 1} for h in hashes.values()}, open(d / m.source_counts_fname.name, 'wb'))
pickle.dump({h: 0.5 for h in hashes.values()}, open(d / m.belief_scores_pkl_fname.name, 'wb'))
inv = {v: k for k, v in hashes.items()}
for r in m.DbProcessor(d).get_relations():
    print('EDGE', inv[r.data['stmt_hash:int']], f'{r.source_ns}:{r.source_id}', '->', f'{r.target_ns}:{r.target_id}')
```

## 13. IND-P07: CoGEx induced subnetworks (2026-12-15)

Census candidate #2, the subnetwork half. Witness
`crates/lance-graph-xlog/tests/indra_p07_subnetwork.rs`; board entry
`.claude/board/entries/2026-12-15-indra-polyfill-p07-subnetwork.md`.

Upstream is transcribed from the Cypher text of `client/subnetwork.py`
(`indra_subnetwork`, `get_two_step_subnetwork`), not executed. The edges are
the ones IND-P06's executed `DbProcessor` construction yields: t1 A→B, t2
B→C, t3 A→X, t4 X→C, t5 A→D, t6 Complex(A, B, C) as six ordered pairs, t7
Complex(A, A) as A→A twice, t8 C→A.

| query | upstream (`NOT n3 IN`) | intended (`NOT n3.id IN`) | native |
|---|---|---|---|
| one-hop {A, B, C} | t1 t2 t6 t8 | — | same |
| two-step {A, C}, paths | 12 (6 via a query node) | 6 | 4 |
| two-step {A, C}, statements | t1 t2 t3 t4 t6 t7 t8 | t1 t2 t3 t4 t6 | t1 t2 t3 t4 t6 |
| two-step {A, B, C}, paths | 28 (27 via a query node) | 1 | 1 |

Native law: the intermediate is not a query node; the two hops are two
different statements (the intended form still lets one Complex mediate
itself through two of its ordered-pair edges).

Shape: each statement is its own relation over entities; the query and its
complement are stored sets. One-hop is `column_counts` of a statement
restricted to the query on both columns, minus its diagonal; two-step is
`join_size` of two restricted statement views joined on the intermediate,
minus the paths whose ends coincide.

## 14. IND-P08: `isa`/`partof` closure under cycles (2026-12-15)

Census §3's `isa`/`partof` closure. Witness
`crates/lance-graph-xlog/tests/indra_p08_closure.rs`; board entry
`.claude/board/entries/2026-12-15-indra-polyfill-p08-closure.md`.

Fixture: A isa B, B isa C, C partof A, D isa B, D isa A, E isa E, D xref F.
INDRA executed in Python (below); CoGEx transcribed from the Cypher text of
`get_successors` / `get_predecessors` (`[:isa|partof*1..]`, `RETURN
DISTINCT`), not executed.

| reading | A | D | E |
|---|---|---|---|
| INDRA `get_parents` | B C | A B C | — |
| CoGEx `*1..`, distinct | A B C | A B C | E |
| INDRA `isa_or_partof(x, x)`, no closure | true | false | true |
| INDRA `isa_or_partof(x, x)`, closure built | false | false | false |
| native `Cube::closure` | A B C | A B C | E |

Shape: the hierarchy and its reversed reading are two relations, `xref` a
third; the native law is the closure row; INDRA's walk is `reach` from the
node minus the node. The Cypher bag reading (one row per path) enumerates
paths, which is not a fold; it is not reproduced.

**Reference oracle, INDRA half** (indra on the path):

```python
import sys
sys.path[:0] = ['/home/user/indra']
from indra.ontology.ontology_graph import IndraOntology
EDGES = [('A','B','isa'),('B','C','isa'),('C','A','partof'),('D','B','isa'),
         ('D','A','isa'),('E','E','isa'),('D','F','xref')]
NUM = dict(A='1',B='2',C='3',D='4',E='5',F='6'); NAME = {v: k for k, v in NUM.items()}
class Onto(IndraOntology):
    def initialize(self):
        for s, t, ty in EDGES:
            self.add_edge(self.label('HGNC', NUM[s]), self.label('HGNC', NUM[t]), type=ty)
        self._initialized = True
nm = lambda xs: sorted(NAME[i] for _, i in xs)
o = Onto()
for n in 'ABCDE':
    print(n, nm(o.get_parents('HGNC', NUM[n])), nm(o.get_children('HGNC', NUM[n])))
pairs = [('A','A'),('E','E'),('D','D'),('A','C'),('D','A'),('D','F')]
print({a+b: o.isa_or_partof('HGNC', NUM[a], 'HGNC', NUM[b]) for a, b in pairs})
o._build_transitive_closure()
print(len(o.transitive_closure))
print({a+b: o.isa_or_partof('HGNC', NUM[a], 'HGNC', NUM[b]) for a, b in pairs})
```

## 15. The witnesses rewritten as native folds (2026-12-15)

P01 to P08 first shipped with native halves that were row-shaped: tag,
role and kind columns in one relation, answers decoded into tuple sets, and
host-side joins. They were rewritten (board entry
`.claude/board/entries/2026-12-15-indra-polyfill-native-fold-rewrite.md`):

- every kind, role, namespace and statement is its own relation or stored
  set on one shared map; no row says what kind it is;
- every answer is a fold: `set_mask` of set expressions, `column_counts`,
  `join_size`, closure rows, n-ary group sizes, and mask-risc `MinI32`,
  `GroupReduce MaxI32` and `ScatterOrU32` over SoA lanes;
- expected values are masks and counts at the same positions.

Upstream values are unchanged. The CoGEx rows of P07 and P08 were first
observed by running the queries on a local Neo4j server; that oracle was
removed, and those rows are now pinned as transcribed from the Cypher text.

## 16. IND-P09: signed path search (2026-12-29)

Does A raise or lower D along the stored edges? Upstream
(`explanation/model_checker/`, AdaWorldAPI/indra `7ae3337`) doubles the graph:
a node becomes `(n, +)` and `(n, -)`, an edge becomes two. Native keeps one
relation per sign with each edge stored once, and grows two planes together: a
positive edge stays in its plane, a negative one changes planes. The round in
which a pair first appears is its shortest length.

**Agreement:** over 13 nodes and both signs (338 questions) native gives the 30
answers upstream finds, with the same lengths, and no other.

**Differences, each executed upstream:**

| question | upstream | native |
|---|---|---|
| "A activates D" and "A inhibits D" | each found; neither answer mentions the other | both signs in one answer |
| a path over an edge without a sign (phosphorylation) | the edge is dropped, `NO_PATHS_FOUND` | connected, sign unknown |
| an `Influence` of unknown polarity | asked as positive: finds `A -> B`, misses `B -\| C` | the signs there are |
| the shortest path is over the limit | `path_found = True`, `MAX_PATH_LENGTH_EXCEEDED`, no path | not found within the limit |
| `allow_direct = False`, only a direct edge exists | returns the direct edge | no indirect path |
| two questions to one checker, one with an edge filter | the first graph stays: a later unfiltered question is still filtered, a later filter is ignored | reads the edges stored now |

The docstring of `edge_filter_func` says it gets the nodes and a key; it gets
the graph first (`pathfinding/util.py:152`).

**Not covered:** refinement of the subject or object (`get_nodes` also accepts
refined agents), belief weights, sampling, the listing of paths, and row C1's
name-keyed nodes and Complex cap.

**Oracle** (scratch venv: networkx, pandas, scipy, requests, lxml and what the
imports ask for; `kappy` stubbed, it belongs to the PySB checker; the network is
refused):

```python
import os, sys, logging, socket
sys.path.insert(0, "/home/user/indra")
import types; sys.modules["kappy"] = types.ModuleType("kappy")  # PySB checker only
# no network: an attempt is an error, not a download
def refuse(*a, **k): raise OSError("network refused")
socket.socket.connect = refuse
logging.disable(logging.CRITICAL)
from indra.statements import *
from indra.assemblers.indranet import IndraNetAssembler
from indra.explanation.model_checker import SignedGraphModelChecker
N = "ABCDEFGHIJKLM"
ag = {n: Agent(n) for n in N}
act = lambda a, b: Activation(ag[a], ag[b])
inh = lambda a, b: Inhibition(ag[a], ag[b])
pho = lambda a, b: Phosphorylation(ag[a], ag[b])
inf = lambda a, b, p: Influence(Event(Concept(a)), Event(Concept(b), delta=QualitativeDelta(p)))
MODEL = [act("A","B"), inh("B","C"), inh("C","D"), inh("A","D"), act("D","E"),
         pho("E","F"), act("F","G"), inh("H","I"), inh("I","H"), act("J","J"),
         act("A","B"), act("C","K"), act("K","L"), act("L","M")]
def checker(): return SignedGraphModelChecker(IndraNetAssembler(MODEL).make_model(graph_type="signed"))
def ask(stmt, mc=None, **kw):
    r = (mc or checker()).check_statement(stmt, **kw)
    return r.path_found, r.result_code, [m.length for m in r.path_metrics], len(r.paths)
for a in N:
    print(a, [(b, s, ask(st(a, b), max_path_length=20)[2]) for b in N
              for s, st in (("+", act), ("-", inh)) if ask(st(a, b), max_path_length=20)[0]])
print([ask(inh("A","M"), max_path_length=n) for n in (3, 4, 5, 6)])
print(ask(act("A","D")), ask(inh("A","D")))
print(ask(inh("A","D"), allow_direct=False), ask(act("A","B"), allow_direct=False))
print([(p, ask(inf("A","B",p))[:2], ask(inf("B","C",p))[:2]) for p in (1, -1, None)])
print(ask(act("E","G"))[:2], ask(act("E","F"))[:2])
no_ab = lambda graph, u, v, key: (u, v) != ("A", "B")
mc = checker(); print(ask(act("A","B"), mc, edge_filter_func=no_ab)[:2], ask(act("A","B"), mc)[:2])
mc = checker(); print(ask(act("A","B"), mc)[:2], ask(act("A","B"), mc, edge_filter_func=no_ab)[:2])
```
