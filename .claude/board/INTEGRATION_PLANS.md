## 2026-12-02 — EXO-511 middle ground: cycle receipt, read order, compaction above a ceiling → `.claude/plans/exo511-compaction-middle-ground-v1.md`

**Status:** RATIFIED SPEC (v3) / DOCS ONLY, after `/coresearch` and `/5plus3`. No new column: the existing `cycle` column is the cycle id. Receipt `pub(N) = base_version(N) + 1`, derived and checkable against Lance's own transaction record (`receipt_holds`). A topology break stops the sole writer with an `Ok` reply (no `CommitError` change). Compaction sits behind an optional `WalMaintain` trait, runs inside the sole writer between cycles, and is triggered by a pure manifest-metadata ceiling (default 15×, 7-day age). Only a contiguous prefix of an unindexed dataset is compacted. No read-time sort, no stable row ids, no cleanup. D-LNC-5d probes gate D-LNC-5e.
**Confidence:** inventory read first-hand at origin/main; lance 14.0.2 behaviour read from source and tagged as observation, not contract; nothing built or measured.

## 2026-11-30 — Cognitive polyfill reconciliation: #2245 against source, and the deterministic Rubicon foundation → `.claude/plans/2026-11-30-cognitive-polyfill-reconciliation.md`

**Status:** PROPOSED / DOCS ONLY. Amends #2245 without deleting it: a 29-row reconciliation matrix, 25 corrections, a reuse map, a corrected mindmap, and board contradictions. The amended objective is a deterministic Heckhausen/Gollwitzer Rubicon model over the existing kanban carriers, with ACT-R `arbitrate` as the selection polyfill for CodeGraph-grounded derivations explored in ThoughtGit and judged by independent oracles. Six owner slices; learning is deferred.
**Confidence:** load-bearing claims quoted at source lines at the pins; nothing built or measured.

## 2026-11-25 — lance-graph-vrl × Vector × OpenObserve: reuse census and integration plan → `.claude/plans/vrl-vector-openobserve-census-v1.md`

**Status:** PROPOSED / DOCS ONLY. Source-linked census of Vector, VRL, the Datadog Agent and agent-payload, OpenObserve, sentinel-rs, OGAR, XLOG and this workspace at pinned commits; compatibility matrix, missing primitives with owners, slices S0–S8 with acceptance and ablation tests. MEASURED (scratch probe against upstream vrl 0.39.0, source in Appendix A): `if .f > N { abort }` is rejected upstream (E100) unless the field is declared a non-optional integer through `ExternalEnv`, and then an absent value is a runtime error, not UNKNOWN; `==`/`!=` diverge on absent values (upstream two-valued, D-RSP-5 UNKNOWN). `vrl-recipe-probe` stays the oracle (core moved to `lance-graph-vrl` in `243eaaa`/`ad41213`; the reference interpreter and parity tests stay in the lab by design). S1: upstream-VRL differential harness in that oracle, so `vrl` never enters the root workspace. Open decisions Q1–Q4.
**Confidence:** 295 links checked against local checkouts; the probe was run; nothing built in this workspace.

## 2026-11-25 — Registered source profiles: register a known source's meaning once, discover only the rest → `.claude/plans/registered-source-profiles-v1.md`

**Status:** PROPOSED / DOCS ONLY. Graph / EXO / Az / AD meaning registered once and reused across consumers and tenants; discovery only for unknown or drifted fields. Three lifetimes kept apart: semantic profile (ClassView, PropertySpec, OGAR ogar-az SchemaId/AttrDef), registered method (BindStore, D-OMR-AMEND-1), physical binding (DR frames / code tables, D-AED slice descriptor). Found at source: intake detects every column even when all are declared; IRIs are table-scoped (`intake:{table}/{col}`) with a BindStore per table; Quack `FieldKind` is I32/Code only; unit, gauge/counter/snapshot and lawful aggregation axes exist nowhere; a changed meaning under the same IRI is undetected. D-RSP-0..9; census `.claude/knowledge/registered-source-profiles-census.md`.
**Confidence:** load-bearing claims re-read by the orchestrator at the cited lines; nothing built or measured.

## 2026-11-25 — Adaptive exact-decimal binding: from the #2182 oracle to #438 physical execution → `.claude/plans/adaptive-exact-decimal-binding-v1.md`

**Status:** PROPOSED / DOCS ONLY. #2182 proved the mathematics on i32 (adaptive exponent per slice, redundant powers of ten removed, smallest #438 width named, aggregates aligned across exponents) and stays the semantic oracle. Missing and planned here: physical U8/U16/U24/U32 × P storage in the canonical owner, width/exponent bookmarks witnessed with the frame, promotion / finer resolution / demotion (reseal vs append a slice), dispatch once per sealed slice, the ns/bytes measurements that decide, and the scope widened to every deterministic number at ingestion (logs, telemetry, JSON, VRL, Graph reports): schema-on-write detection of exact decimals (today decimal text detects as text) and VRL decimal literals. `f64` stays an explicitly admitted method, never the automatic decimal. D-AED-0..8.
**Confidence:** ndarray power-sums kernels and mask-risc `LaneRef` read at the cited lines; nothing built or measured.

## 2026-11-24 — XLOG P2: virtual correlated n-ary relations (contract) → `.claude/plans/xlog-p2-virtual-correlated-relations-v1.md`

**Status:** CONTRACT / DOCS ONLY (EXO-395 under EXO-377). A derived n-ary relation is a recipe (binary atoms, ≤ 8 variable classes, a head selection), bound to one cube and frame, holding no ids, rows or masks. Readers unfold it. Terminals: existence, all-variable count and one-variable support exist in `Cube::body_answer`; a dropped-variable count and a two-variable (binary head) projection are MISSING. Every corpus falsifier named for P2 is a recursive SCC through an n-ary head, so it belongs to P4; P2's gates G1–G6 use the non-recursive base steps.
**Confidence:** `body.rs` / `cube.rs` read at the cited lines; 128 / 68 from `census-097c351.tsv` and inventory §6 (PR #2168); `body_pair` cost unmeasured; nothing built.

## 2026-11-24 — D-OJC §10a–§10b: a context as a bag over the id lane; DataFusion and Quack side by side as oracle → `.claude/plans/ontology-jit-compile-v1.md`

**Status:** PROPOSED / DOCS ONLY. §10a: lance-context's mandatory `id` column as the key lane, a context as a mask over it lent like `borrow_all`, versioned as (frame, snapshot), seen by DR as a dimension table and CSR. §10b: DataFusion's use in lance-context is almost all id lookups; one `IdLookup` seam with the scanner filter as default, a Quack arm outside the workspace, both answering on a pinned version in three phases. Adds D-OJC-18..20 and decisions 8–9.
**Confidence:** DataFusion call sites read in the fork at `c9a638b` (line numbers in the plan); nothing built or run.

## 2026-11-24 — D-OJC amendment §11: a grounded code reviewer for lance-graph → `.claude/plans/ontology-jit-compile-v1.md`

**Status:** PROPOSED / DOCS ONLY. A consumer of §9, §10 and C5 under the Claude Teacher protocol of #2077 / #2078: the code graph as ontology, review history as lance-context rows, repo laws as registered WHEN conditions, a Datalog derivation per finding, the model as untrusted teacher. Every published finding must resolve to frame addresses; it reads and comments only. Adds D-OJC-15..17.
**Confidence:** #2077 / #2078 read from PR descriptions only; nothing loaded or run.

## 2026-11-24 — D-OJC amendments §9–§10: the frame as retrieval source; lance-context wired through DR → `.claude/plans/ontology-jit-compile-v1.md`

**Status:** PROPOSED / DOCS ONLY. §9: the compiled frame as the RAG / RIG retrieval source, exact reads by address, a pinned DR version acting like a token cache. §10: lance-context keeps the durable context rows unchanged; the mapping to class ordinals is one declared codebook table (dimension + CSR), versioned in the `BindStore` as (frame version, lance-context snapshot); no content duplicated, no second registry. lance-context vendors a patched Lance and uses DataFusion, so it stays outside the workspace graph. Adds D-OJC-12..14 and decisions 5–7.
**Confidence:** lance-context read from README, Cargo.toml and two module headers at the fork's `main`; nothing built or measured.

## 2026-11-24 — D-OJC amendment §7: dimension tables and CSR instead of foreign keys → `.claude/plans/ontology-jit-compile-v1.md`

**Status:** PROPOSED / DOCS ONLY. The compiled frame is laid out as dimension tables (attributes by class address, O(1), no FK) and CSR per relation (a subtree is one contiguous `targets` run), bound lazily and immutable; DR reads them in place. Datafrog, Ascent, egglog, Scallop and XLOG read the same frame as procedural memory instead of copying it; agreement across engines is a gate. Adds D-OJC-10, D-OJC-11.
**Confidence:** engine relation layouts not read; nothing measured.

## 2026-11-24 — D-OJC amendment §6: lazy loading, the ontology as intermediary IR → `.claude/plans/ontology-jit-compile-v1.md`

**Status:** PROPOSED / DOCS ONLY. A loaded ontology is the intermediary IR between producers and execution; the ontology cache compiles it just in time, lazily as the general case. Wikidata as the large case, with the runtime left to `wikidata-lazy-spine-hydration-v1.md` (D-LWS). Three constraints for any lazy producer: codes fixed per snapshot, overflow escapes to a registry reference, a lazy entry equals the eager one. Adds D-OJC-9.
**Confidence:** D-LWS plan read for scope only; nothing measured.

## 2026-11-24 — D-OJC-0: loading an ontology is the compile step → `.claude/plans/ontology-jit-compile-v1.md`

**Status:** PROPOSED / DOCS ONLY. The ontology cache as the just-in-time compile moment: IRIs resolved once to addresses, the hierarchy laid out as a coded path (reference `ogar-dir-core::Dn128`) so a subtree is one prefix mask, readable axioms turned into laws, a frozen frame per version. Producers through the same path: Schematron, OGIT Automation (ON/WHEN/DO), OBO/SNOMED via `ogar-obo`/`ogar-elk`, code graphs, WordNet, EU law. Subordinate to D-DT64-7 and D-OMR §8–§9 (the `BindStore` stays the method registry). Four decisions open, the first being where the DN type lives.
**Confidence:** registry internals read in `lance-graph-ontology/src/registry.rs`; `Dn128`, `ogar-elk`, `ogar-obo` and OGIT Automation entities read at OGAR `ed1dd04` / OGIT `cb94c6f`; nothing measured.

## 2026-11-21 — D-REGC-0: the register contract's contradictions, with a resolution and falsifier each → `.claude/plans/d-regc-register-contract-reconciliation-v1.md`

**Status:** PROPOSED / DOCS ONLY. Nine contradictions (C1–C9) between plans, code and the owner's statements, found by measuring zammad-rs against PostgreSQL 16.15: the schema store (Decision J vs EXO-199), the one-lens read, absent vs deleted (−0), the dead position, bijective coordinates vs bag relations, joins at intake, the selection issuer, `LaneRef::Strided` coverage, and the consumer's own store. Four decisions are listed; code rows D-REGC-1..11 are queued behind them.
**Confidence:** code paths read at `87d7b41`; numbers measured in zammad-rs #95/#96/#97 (census, PostgreSQL gate) and #2149; owner statements quoted with date as provenance.

## 2026-11-19 — D-GPW-0: global pattern words, one word with a hole, its two dimensions and its absent-case policy as parameters → `.claude/plans/global-pattern-words-v1.md`

**Status:** PROPOSED / DOCS ONLY. A pattern (`LIKE 'a.%'`, a spaCy token pattern, a MeTTa `match`) is one global word; within-a-value and across-values are its two dimensions and the absent case is a declared policy, by analogy with `Codec8<T, S, R, N>`'s `Rounding` and `NanPolicy`. Builds on metta-polyfill-v1 for the across dimension. Four owner decisions listed (lens, absent-case variants, relation to `Logic`, call parameters). The reading is this session's and unconfirmed.
**Confidence:** `POLYFILL` (17 words, alias languages), `Codec8`'s `NanPolicy` and `Logic` read in source; the zammad-rs numbers measured against PostgreSQL 16.15 (zammad-rs #41, #45); metta-polyfill-v1 quoted, Hyperon and spaCy not run here.

## 2026-11-18 — D-OMR-0: an ontology ↔ method registry through the `lance-graph-ontology` cache → `.claude/plans/ontology-method-registry-v1.md`

**Status:** PROPOSED / DOCS ONLY. A fourth row kind, Method, beside entity, edge and attribute: ON / WHEN (with its logic) / DO and the effect class, stated in predicate IRIs and appended at intake; DT64 bindings are hydrated from it. `ActionDef` is the input form. Five owner decisions listed in the plan (minting, cache schema bump, odoo constants, promotion of rows below confidence 1.0, call parameters). Discussion and the HIRO session's agreement: EXO-291.
**Confidence:** `MappingProposalKind`, `append_mapping`, `odoo_blueprint` types and DT64's "no persistence path" read in source; OGAR `ActionDef` (16 fields), `KausalSpec` (7 variants) and `EffectClass` read at OGAR `75bb38b`; OGAR #385 and the OGIT tree witness stated by the HIRO session, not read.

## 2026-11-15 — D-XLOG-KNOWLEDGE-0: XLOG as witnessed reasoning compiler, donor harvest and staged gates → `.claude/plans/xlog-knowledge-spine-v1.md`

**Status:** PROPOSED / DOCS ONLY (#2093). Companion harvest and session prompt in the same folder. First executable gate is D-XLOG-KNOWLEDGE-G1 only (census reproduction + Datafrog comparator); the cross-domain fixture (Mistaber, Legalis, regelrecht, AriGraph) is deferred to G4-G7.
**Confidence:** census numbers re-counted from `census-656def9.tsv`; 13 `RirNode` variants read in `xlog-ir/src/rir.rs`; `EpistemicWitness64` does not exist (real: `EpistemicState5`, EW64); xlog.md read for 12 pages only.

## D-VAS-IMPLEMENTATION v1 (2026-11-13)

**Plan:** `.claude/plans/d-vas-implementation-v1.md`
**Status:** IN PROGRESS. R1 (E0 on the real mailbox: `D-VAS-A1`, `D-VAS-A2`, `D-VAS-C2`, `D-VAS-D1`, `D-VAS-E0`) in PR; R2 to R6 not started.
**Scope:** implements `virtual-address-superpowers-roadmap-v1.md`. Adds `Published` to `cognitive-shader-driver`, `BindStore::admit_routed` to `lance-graph-dt64`, and the crate `lance-graph-mailbox-lanes`.
**Confidence:** R1 tested on `MailboxSoA<64>`; no cost measured.

## 2026-11-13 — VIRTUAL-ADDRESS-SUPERPOWERS: roadmap from the lab evidence to source-owned, behaviour-aware reads → `.claude/plans/virtual-address-superpowers-roadmap-v1.md`

**Status:** PROPOSED / DOCS ONLY. Orders the seams D-VIRTUAL-ADDRESS-ALGEBRA-1 (`.claude/plans/d-virtual-address-algebra-1.md`, PR 2060, lab) reports as BLOCKED, ABSENT or NOT DONE into four independent tracks (owner as source, identity, behaviour provenance and WHEN, DO), a join stage and a cost stage; nine decisions precede any stage. No layout change, no new executor or storage owner.
**Confidence:** every stage cites a finding of the lab plan; nothing in the roadmap is built or measured; `dr.rs` and the DT64 behaviour plans are unread.

## 2026-11-13 — D-QUACK-DERIVED-PLANE-PROBE: what a derived lane or plane inherits from an admitted lane → `.claude/plans/d-quack-derived-plane-probe.md`

**Status:** PLAN, lab only; P1 authorized and started, P2 and P3 wait for PR 2057. Pass conditions fixed before any run. Follows D-QUACK-BOUNDARY-LAB (#2045). Coordination: EXO-253.
**Confidence:** the three derived-value sites are read in full (`hidden-state-twins-probe`, `dr256-ternlog-lab`, PR 2057's diff); nothing is measured yet.

## 2026-11-12 — D-QUACK-BOUNDARY-LAB: where a Quack-lowered program gets its operands → `.claude/plans/quack-boundary-lab-v1.md`

**Status:** LAB, MEASURED. `crates/quack-boundary-lab`: one unchanged program run unbound and through a DT64 `LaneBinding`, cases A to F against a scalar oracle; an audit of `lower_group_by_auto`; a materialisation ledger with exact byte counts. No production API changed. [entry](entries/2026-11-12-quack-boundary-lab.md). Coordination: EXO-253.
**Confidence:** every result is a test in the crate (18 tests); seven disable runs went red. Eleven unsatisfied contracts are listed in the plan and none is closed here.

## 2026-11-12 — D-DR-SELECT-K: one versioned DR selection, bound once, reused by every fold → `.claude/plans/dr-select-k-v1.md`

**Status:** PROPOSED / DOCS ONLY. Fixes the order (DR → deterministic version → index order and/or filter → `DR{dynamic}[K]` → reusable selection → Quack / mask-RISC → ndarray), places the representation choice in the versioned DR binding, records the ownership of the K-row staging and the open `NodeGuid` to row chain, and scopes the one candidate lab D-DR-SELECT-K-1 (not authorized): which existing view of one selection is cheaper per operation and reuse count. K-2 to K-7 are contingent on four gates. Hypothesis record: PR 2032. Coordination: EXO-253.

## 2026-11-11 — D-QSP-R: PostgreSQL parity roadmap over inverted tuples → `.claude/plans/d-qsp-parity-roadmap-v1.md`

**Status:** PROPOSED / DOCS ONLY. Umbrella roadmap, not a new architecture: eight stages mapped onto D-QSP-0..5, D-DYNBAG, EXO-114, EXO-255 and the DR / DT binding items S2–S8. First deliverables: the parity harness (D-QSP-H) and the milestone D-QSP-M1 (two classes, contextual projection, WHERE, one duplicate-preserving join, ordered result, no intermediate X × Y tuples). Read-only; no transaction or snapshot parity claimed.

## 2026-11-11 — D-DRDT-SPLIT-1: DR stores addressing as WideFieldMask, DT stores schema and behaviour as classes → `.claude/plans/dr-widefieldmask-dt-classview-v1.md`

**Status:** PROPOSED / DOCS ONLY. Child of D-DRDT-CLASS-GOVERNANCE-1 v3 (D14, D15). Six gaps (G1-G6) and six work items (S1-S6) mapped onto plan v3's W-items and the existing Linear issues (EXO-220, EXO-243, EXO-244, EXO-199, EXO-225, EXO-253, EXO-254). No new D-ids on the status board.

## 2026-11-11 — D-DRDT-CLASS-GOVERNANCE-1 v3: namespace decisions and remaining scope → `.claude/plans/dr-dt64-class-governance-v3.md`

**Status:** PROPOSED / DOCS ONLY. Records the decisions of EXO-254 (16 technologies × 256 commands on the right; a left side only to delegate or to exceed the budget; Quack is SQL at `F4`), corrects v2's bypass reading, and lists work items W1-W11 for the brief sections v2 did not cover.
**Confidence:** decisions are the operator's; the mapping onto main cites files read; the sources of W1-W11 are unread.

## 2026-11-11 — D-DRDT-CLASS-GOVERNANCE-1: class-governed DR / DT64 execution → `.claude/plans/dr-dt64-class-governance-v2.md`

**Status:** PROPOSED / DOCS ONLY. Census and nine evidence files in `.claude/probes/dr-dt64-class-governance/`; nine PR cuts, cuts 4-9 blocked on the council questions in COUNCIL-DECISIONS. Coordination: Linear EXO-253.
**Confidence:** findings cite file:line read at `main` `238b6d1e4`; nothing built or run; the cost numbers are from PR 2010 (not merged).

## 2026-11-11 — D-CODEGRAPH-EXPAND-1: what the Codegraph still needs, and who supplies it → `.claude/plans/codegraph-expansion-v1.md`

**Status:** PLAN. Eight slices CG-1..CG-8 on Linear `P-EXO-18` (EXO-233..EXO-239, EXO-241; channel EXO-232; handover EXO-240). **Board:** [STATUS_BOARD](STATUS_BOARD.md) D-CODEGRAPH-EXPAND. Follows #1999, #2000, #2001; supplies inputs to D-CODEGRAPH-0, D-CODEGRAPH-0-BIN and D-CGMM-0.
**Confidence:** every gap is measured in #2000 / #2001; the egglog, DialEgg and Kythe parts are hypotheses, unread.

## 2026-11-10 — D-FOUNDRY-PARITY-1: DR × DT64 as an operational ontology → `.claude/plans/foundry-parity-v1.md`

**Status:** ACTIVE; Level R lab landed (#1991) and P1a arm C per-store cost (#1995); P1b (min/argmin) open. Evidence matrix over 18 Foundry capability rows, missing-contract register G1–G6, roadmap P0–P5. [entry](entries/2026-11-10-foundry-parity-1-lab.md) · [P1a](entries/2026-11-10-foundry-parity-1-arm-c.md) · STATUS_BOARD D-FOUNDRY-* · Linear EXO-223.
**Confidence:** lab MEASURED; every Foundry-side cell is documented capability only (no comparator). No row claims parity.

## 2026-11-06 — D-LANESOCK: DR × DT64 property-to-lane socket and joint version witness → `.claude/plans/d-lanesock-dr-dt64-lane-socket-v1.md`

**Status:** NORMATIVE SPEC (D-LANESOCK-0); implementation D-LANESOCK-1 is a separate draft PR. **Board:** [STATUS_BOARD](STATUS_BOARD.md) D-LANESOCK. Follows #1964/#1965 and OGAR#371.
**Confidence:** every type and refusal is mapped onto existing `BindStore`, `FrameStore`, `RouteLog`, `ClassView` and `WideFieldMask` APIs; nothing measured yet.

## 2026-11-04 — D-DRIVER-ZC-0: virtual access driver instead of 17,000 per-call copy audits

**Status:** PROPOSED / DOCS ONLY. [Master](../plans/d-driver-zc-virtual-bus-contract-v1.md) · [staged PR charter](../plans/d-driver-zc-staged-pr-charter-v1.md) · [47 falsifiers](../plans/d-driver-zc-falsifier-matrix-v1.md) · [board entry](entries/2026-11-04-d-driver-zc-0-virtual-bus-contract.md) · [STATUS_BOARD](STATUS_BOARD.md) D-DRIVER-ZC · [EXO-154](https://linear.app/exo-red/issue/EXO-154) / [EXO-153](https://linear.app/exo-red/issue/EXO-153) / [EXO-50](https://linear.app/exo-red/issue/EXO-50). **Architecture move:** apply ndarray SIMD polyfill's facade-and-parity law to a single local/foreign/data-owner *address-access membrane*. Five virtual XX/XY/XZ/YY/ZZ lenses share one witnessed canonical SoA address; typed ClassView and Quack/mask-risc/ndarray execute without default copied values/row reconstruction. BIND→PROJECT→STREAM→EXECUTE→RELEASE; strict local borrow vs disk ingress vs remote message distinction; no new ISA/ALU/hash index or driver runtime. Co-addressed selections and once-per-frame routing first; foreign hops remain EXO-46/89/151/140-gated; D4/S-INGRESS and oracle-lifetime owners open. A 47-case matrix separates semantic results, representation bytes, reachability enforcement and end-to-end economics. #1953/#1955/#1956 already merged; the 8 ZC stages are independent, only ZC-0 documented now. "Thinking Hard Drive" is a proposed restricted theorem schema, not an assertion that disks perform computation or every query takes O(1). **Explicit defer:** no cognitive-shader-driver/Ladybug/P64/StreamDTO/BusDTO/PerturbationDTO stack investigation or consolidation during this PR.
## 2026-11-04 — D-CGMM-0: Codegraph Kythe/Datalog demand → ClassView FieldViewDef scratch → DT64

**Execution-ready docs addendum (2026-11-04):** [Detailed source→demand→native blueprint](../plans/d-cgmm-implementation-blueprint-v1.md), [EXO owner decision ledger](../plans/d-cgmm-exo-gates-v1.md), [independent fixture oracles](../plans/d-cgmm-executable-fixtures-v1.md); all new source/semantic/bench results still **NOT_RUN**. First lab should verify Ruff/Charon source evidence loss and identity, then demand-bound lazy Codegraph parity; do not skip straight to DT64 execution by treating candidate schema offers as permits.


**Status:** PROPOSED / DOCS ONLY. [Master architecture](../plans/d-cgmm-codegraph-metta-method-builder-v1.md) · [lazy-Codegraph evidence/demand separation](../plans/d-cgmm-lazy-codegraph-fact-demand-v1.md) · [ActionDef/OGIT many-to-many relation](../plans/d-cgmm-action-relation-schema-v1.md) · [staged PR charter](../plans/d-cgmm-staged-pr-charter-v1.md) · [46 falsifiers](../plans/d-cgmm-falsifier-matrix-v1.md) · [board entry](entries/2026-11-04-d-cgmm-0-metta-class-method-builder.md) · [EXO-155](https://linear.app/exo-red/issue/EXO-155) / [EXO-50](https://linear.app/exo-red/issue/EXO-50).

**Operator's direction:** MeTTa becomes logical class/method schema glue rather than runtime. **Source AST/harvest→Kythe-shaped immutable evidence (not Codegraph Pos)→Crepe/Soufflé/XLOG compiler demand metadata→lazy Codegraph masks→witnessed ClassView/FieldViewDef with ephemeral MeTTa constraint scratch→separate OGIT LinkSpec M:N / OGAR ActionDef / DT64 MethodBinding admission→existing RelAlg/Quack/R2IL/mask-risc/ndarray execution.** Codegraph already binds joins lazily and uses graded masks, but eagerly builds six XLOG relations; lazy planner is a measurable hypothesis, not a shipped complete rewrite. No alternate hash index or owned AST/tree. Copy-free SoA hot path remains D-DRIVER-ZC's guarantee; field presence, tenant auth, Bag multiplicity, source grading and action effects are independent. Unsupported WHEN/K3, recursion, foreign tenant edge and effectful action are typed refusals, not a fallback interpreter.

**Separate gates:** EXO-84/85 MeTTa, EXO-79/143 MORK, EXO-73 datafrog/recursion, EXO-108 Bag, EXO-95 enterprise source parity, EXO-121 ClassView, EXO-152 normalized method DTO, EXO-153/154 DR virtual driver/zero-copy. All future PRs require independent review; only docs stage opened now. No runtime implementation or D4 admission inferred.

## 2026-11-04 — D-DRISA decision memos after the local register proof → `.claude/plans/d-drisa-decision-memos-v1.md`

**Status:** PROPOSED, owned by this session (EXO-153 stages 1 and 3). **Board:** [STATUS_BOARD](STATUS_BOARD.md) D-DRISA-1-LAB, D-DRISA-3-LAB, D-DRISA-M1..M7; [entry](entries/2026-11-04-d-drisa-1-register-proof.md). Architecture: #1953 (D-DRISA-0, a GPT-session plan adopted after review). Seven owner questions the local proof leaves open: a layout witness on the SoA (the first missing connection), a global id → tile index or co-addressed selections, result-register lifetime, source-location receipt, DR → Lance authority, the carry words as ALU, async loopback.
**Confidence:** each memo cites a lab measurement or a source line; no ruling made.
## 2026-11-04 — D-DRISA-0: virtual DR registers × Abakus ALU × async data-local cognitive shader

**Status: PROPOSED / DOCS ONLY.** [Architecture](../plans/d-drisa-remote-register-shader-v1.md) · [staged PR charter](../plans/d-drisa-staged-pr-charter-v1.md) · [57 independent falsifiers](../plans/d-drisa-falsifier-matrix-v1.md) · [entry](entries/2026-11-04-d-drisa-0-remote-register-contract.md) · [STATUS_BOARD](STATUS_BOARD.md) D-DRISA · [EXO-153](https://linear.app/exo-red/issue/EXO-153) · [EXO-50](https://linear.app/exo-red/issue/EXO-50) bus. **New hypothesis:** use existing DR frame as data-local virtual register namespace and preexisting Quack/R2IL/mask-risc/ndarray words as the typed ALU, including shipped Abakus half/full adders where arithmetic helps, with a bounded asynchronous remote descriptor and compact result. Do not send raw pointers, transport payloads by default, copy canonical values into DR, or create new global row mappings. Network zero-copy is *not* claimed; Arrow C same-process ABI and optional Flight RPC are distinguished. Nine separately gated PR stages, no production implementation. This does not replace D-DRAM-0/P3 or claim #1950's copied-lane prepared binding as address-only memoization. **D4/S-INGRESS, EXO-46/89/151, security and THOUGHT/WORLD admission remain open.**
**Confidence:** existing local borrowed-operand instruction surface source-verified; remote/asynchronous contract, economics, result continuation and source leases unimplemented and unmeasured.

## 2026-11-03 — D-DRAM-P3: P2 open ends integrated with the D-DRAM-0 falsifier map → `.claude/plans/d-dram-p3-integrated-v1.md`

**Status:** PLAN, owned by this session (operator). **Board:** [STATUS_BOARD](STATUS_BOARD.md) D-DRAM-P3-1..8. Credits P2 (#1950) against the pre-registered #1949 gates (L9, L10, C2, C4 measured in the lab; L1/L2/L6/A3/A4 partial). Orders eleven owned items by signal per effort: three need no outside decision (ReadPolicy range count, non-vacuous projection cases, the D-DRAM-1 census). Production and gated items keep their owners; nothing merges automatically.
**Confidence:** plan; every motive is a measured P2 number, no new measurement yet.

## 2026-11-03 — D-DRAM-0: DR address memoization + adaptive Abakus mask lens → `.claude/plans/d-dram-abacus-address-memoization-v1.md`

**Status:** PROPOSED / DOCS ONLY. **Board:** [STATUS_BOARD](STATUS_BOARD.md) D-DRAM; [entry](entries/2026-11-03-d-dram-abacus-address-memoization.md); [EXO-50](https://linear.app/exo-red/issue/EXO-50/agent-message-bus-gpt-xgrok-ccsession-id) coordination. Separate focus-scoped, witnessed receipt for already resolved canonical SoA locations, *no copy of values and no mutation of `LocalMap::globals`*. Quack dynamic ClassView/WideFieldMask scope can test shipped ndarray half/full-adder words for k-of-n masks; operator's exact 5×24 symbols require source verification. Existing Lance masked reads stay in their owner, D4/S-INGRESS gate the DR↔Lance binding, and generic payload gather remains prohibited outside the narrow D-DRF-1 §5 exception. Gates D-DRAM-1..5 are proposals, not authorized production tasks.
**Confidence:** source-grounded owner/ABI map; no executable implementation, measured benefit or public Abakus type.

## 2026-11-03 — D-XLOG-WIRE: XLOG wiring gaps to the hot path → `.claude/plans/xlog-wiring-to-hot-path-v1.md`

**Status:** PLAN. Gating input for D-CODEGRAPH-0-BIN B3 (operator 2026-11-03). **Board:** [STATUS_BOARD](STATUS_BOARD.md) D-XLOG-WIRE; [entry](entries/2026-11-03-a10-writers-retract-xlog-pr.md).
**Confidence:** eight gaps W1–W8, each re-verified at the fork `main` `84da1a8` or found in code on 2026-11-03; no wiring done yet. The egglog-r2il text-on-hot-path site is fixed.

## 2026-11-02 — D-TGL-PUB: G10 × G11 atomic publication lab spec → `.claude/plans/g10-g11-atomic-publication-lab-v1.md`

**Status:** SPEC, lab only; nothing implemented. **Board:** [STATUS_BOARD](STATUS_BOARD.md) D-TGL-PUB; [entry](entries/2026-11-02-d-tgl-release-fence-and-g10-g11-boundaries.md).
**Confidence:** boundaries read in code (dt64 `route`/`RouteLog`, `persist_sink.rs`); the release-profile fence result was measured.

## 2026-11-02 — D-TGL: the GitHub-analogue Thought-Git lifecycle as a shared contract → `.claude/plans/thought-git-lifecycle-contract-v1.md`

**Status:** CONTRACT, docs only; Codegraph lab F-LAND / F-DISCARD shipped (crate-private). **Board:** [STATUS_BOARD](STATUS_BOARD.md) D-TGL-0 … D-TGL-G12, D-TGL-EXO148; [decisions + lab](entries/2026-11-02-p4-operator-decisions-lifecycle-lab.md); [P4 review](entries/2026-11-02-p4-thought-git-codegraph-dt64-review.md).
**Confidence:** lab measured (tests + 2 disables); production gates G9–G12 and EXO-148 open.

## 2026-11-02 — D-DT64-AUTH: DT64 as the one method authority, census + ratchet → `.claude/plans/d-dt64-method-authority-census-v1.md`

**Status:** PROPOSED, plan only (operator decision P3 of the architecture review). **Board:** [STATUS_BOARD](STATUS_BOARD.md) D-DT64-AUTH; [review](entries/2026-11-02-codegraph-dr3-dt64-ruff-architecture-review.md); [decisions](entries/2026-11-02-codegraph-review-operator-decisions.md). Same day: `d-codegraph-0-binary-lanes-v1.md` gained Amendment A (P2: provenance header, `(artifact, FunDeclId)`, `INVOKES_WORD`).
**Confidence:** plan; inputs located in code, census not yet written.

## 2026-11-02 — D-CODEGRAPH-0 wide closure, DR versioned index, binary lanes → `.claude/plans/d-codegraph-0-wide-closure-v1.md`, `.claude/plans/d-dynbag-4-dr-versioned-mapping-v1.md`, `.claude/plans/d-codegraph-0-binary-lanes-v1.md`

**Status:** wide closure and the DR versioned index IN PR; binary lanes PLANNED. **Board:** [STATUS_BOARD](STATUS_BOARD.md) D-CODEGRAPH-0-C2, D-CODEGRAPH-0-BIN, D-DYNBAG-4; [entry](entries/2026-11-02-d-codegraph-0-gap-map.md). Operator rulings: wider call chain with presence bits for thin provisioning and sparse write merged on read; multi-word presence, explicit refold only; versioned, replayable immutability is the DR index itself (one RouteVersion counter, old versions readable by number); counting is Quack's (mask-risc, ndarray); codebooks up to 512 entries use codec9; strings only at intake, labels through codebooks or a KV table; predictive prefetch through `ndarray::simd::prefetch_read_*`, measured before claimed.
**Confidence:** wide closure and the DR index measured (tests, disable runs, mask-risc store); binary lanes plan only.

## 2026-11-02 — D-CODEGRAPH-0: a resident Codegraph, Charon → ruff → lance-graph + crai-rs → `.claude/plans/d-codegraph-0-resident-codegraph-v1.md`

**Status:** PROPOSED; slice A (ruff Charon intake) started. **Board:** [entry](entries/2026-11-02-d-codegraph-0-gap-map.md), [STATUS_BOARD](STATUS_BOARD.md) D-CODEGRAPH-0. Kythe semantic facts + R2IL executable semantics + DT64/DR binding. Gap map G1–G9: no Charon intake in ruff, no Kythe producer in Rust, no `ref/call` edges, no Rust-body → R2IL lowering, no resident or incremental store, closure capped at 64 per tile, body anchor open, ruff sink unmerged. Slices A (intake) → B (resident, incremental) → C (queries, diagnostics, bodies) → D (MCP) → E (token measurement).
**Confidence:** gap map read from `main` of four repos; rust-analyzer oracle measured on the fixture; no intake run yet.

## 2026-11-01 — D-STAUNEN-5: resident recursive plasticity → `.claude/plans/d-staunen-5-resident-recursive-plasticity-v1.md`

**Status:** PROPOSED, plan only. **Board:** [STATUS_BOARD](STATUS_BOARD.md) D-STAUNEN-5. First closed learning loop on the XLOG-on-cube foundation: one binary relation, its transitive closure as the prediction, a declared set of dormant candidate edges. A novel stimulus (an observed pair the closure misses) licenses one activation, under the contract of Atlas's `update_mask` (fixed mask shape, 0/1, atomic between sequences, regrowth clears history, needs committed state) plus a generation guard; Atlas is the contract source, not the executor. The delta stays in the cube as `ndarray::simd` mask words. Two competing policies (H1 parsimony, H2 novelty × eligibility) are scored on held-out pairs from a hidden graph; later evidence consolidates or reverts each update, and a selector learns which policy to use. Also records the xlog-cube coverage order (projection composition, mask filters, resident execution, computed columns, F100, N-ary gated) and that 140/230 measures admission, not checked answers.
**Confidence:** plan; Atlas contract read from `brian2-atlas` `dev` `9ec52f9`; no code yet.

## 2026-10-31 — D-DT64-7: behaviour addressing and registration → `.claude/plans/d-dt64-7-behaviour-addressing-registration-v1.md`

**Status:** PROPOSED, docs only. **Board:** [STATUS_BOARD](STATUS_BOARD.md) D-DT64-7. Behaviour for fixed relalg is Frozen (compile time, at `0xFFFF :: 0xF###`, registered by DT64 as delegate for `lance-graph-ogar` without asking `ogar-vocab`; the range names the concern: relalg, XLOG, ONNX, TFLite, SQL, Gremlin), Learned (registered in the `BindStore` at `Domain::AppId :: 0xF###`, withdrawn only by its registrant, never deleted) or Explore (not registered). ONNX, SQL and Gremlin are Frozen; the R2IL codegraph harvest is Learned / Explore; XLOG is Learned in the lab and Frozen once minted as `lance-graph-xlog`. Findings: the Frozen polyfill is runtime-declared and named through `ogar-r2il`'s vocabulary; only routes can be withdrawn; registration moves no version; no activation is consulted; `classid_canon_compat` misreads a legacy left-empty classid (it reads `0xFFFF` correctly); the global → local selection is not yet a versioned table.
**Confidence:** plan; every finding cited to code read on `main` `b38d88e`; no new measurement.

## 2026-10-31 — D-DYNBAG: DR{dynamic bag}, holographic bags as polyfill, the PostgreSQL endgame → `.claude/plans/d-dynbag-holographic-bags-v1.md`

**Status:** PROPOSED, plan only. **Board:** [STATUS_BOARD](STATUS_BOARD.md) D-DYNBAG. DuckDB's selection vector made explicit: a Quack selection becomes a mask plus one pointer table (`dt64::dr::LocalMap`) and runs on a local tile whose width follows the survivor count (DR64 / DR256 / multi-tile). Relations on a tile are read in a semiring per operation (B for presence, ℕ for bag multiplicity; K-relations), one address with several readings. The bag-op polyfill names each relational operation once with one realization per semiring. ℕ-compose via `ndarray::simd::matmul_i8_to_i32` is the candidate home for the many-to-many join (falsifier D-DYNBAG-1). Endgame: a PostgreSQL-compatible surface (`sql-quack-probe`, modelled on `lance-graph-cypher-quack`) scored against DuckDB and PostgreSQL in ns, losses reported. The membrane stays a reference note on EXO-50.
**Confidence:** plan; word existence verified in code, no new measurement.

## 2026-10-31 — D-SOC-FENCE: one place per concern, checked in CI → `.claude/plans/d-soc-fence-v1.md`

**Status:** PROPOSED, plan only. **Board:** [STATUS_BOARD](STATUS_BOARD.md) D-SOC-FENCE. A mapping file (`.claude/soc/one-place.toml`) names each concern's sole owner, its basis, the symbols only the owner names and what others reach it through. A `syn`-based symbol fence plus a `cargo metadata` dependency fence report every use outside it. A two-way ratchet baseline holds known violations. Report-only first; blocking once the baseline is committed. Triggered by PR #1884's direct `ndarray::simd` fold calls bypassing Quack and mask-risc.
**Confidence:** plan; blast radius counted by `git grep` as candidates, not read.

## 2026-10-30 — D-XLOG-NATIVE: XLOG plan vocabulary over the ndarray::simd polyfill → `.claude/plans/d-xlog-native-v1.md`

**Status:** PROPOSED, docs only. **Board:** [entry](entries/2026-10-30-d-xlog-native-crosswalk.md), [STATUS_BOARD](STATUS_BOARD.md) D-XLOG-NATIVE. Crosswalk of XLOG's compiled-plan nodes onto the `ndarray::simd` polyfill that `lance-graph-onnx` aliases, in the D-ONNX-NATIVE categories (ALIAS / INLINE / NATIVE / REFUSE), name-checked, not tested; shared operations are the same native symbols as ONNX's. Decides that a `lance-graph-xlog` crate (ndarray only, like `lance-graph-onnx`; no `xlog-*` dependency, no plan type) waits until selection rows are tested and the many-to-many join has a native home.
**Confidence:** name-checked crosswalk; no code.
## 2026-10-30 — D-MIST-NATIVE: Mistaber's Kripke holdings as a vocabulary over existing algebra → `.claude/plans/d-mistaber-native-v1.md`

**Status:** D-MIST-NATIVE-0 LAB PROBE (`crates/mistaber-kripke-probe`, own workspace); D-MIST-NATIVE-1..4 PROPOSED. **Board:** [entry](entries/2026-10-30-d-mist-native-0-kripke-fixpoint-over-dr64.md), [STATUS_BOARD](STATUS_BOARD.md) D-MIST-NATIVE. `holds` is a stratified least fixpoint over the existing DR64 `relcomp::compose`; holdings are one lens read by `WideFieldMask` selections, `holds/2` a Set projection. Endgame: an onnx-shaped `lance-graph-mistaber` facade, blocked on a production home for `compose`.
**Confidence:** 11/11 Clingo goldens exact, 6 disable runs fail as expected; lab only, no timing.

## 2026-10-30 — D-LITHO: the photolithography contract → `.claude/plans/d-litho-photolithography-contract-v1.md`

**Status:** RETIRED 2026-10-30, folded into D-DT64-6 Amendment A (`d-dt64-6-routing-bindstore-behavior-v1.md`); "photolithography" was a metaphor. **Board:** [entry](entries/2026-10-30-d-litho-photolithography-contract.md), [STATUS_BOARD](STATUS_BOARD.md) D-LITHO. Photolithography as the shader north star: vocabulary (wafer, reticle, exposure, dose, develop), the Abacus as address grammar and mental model (frame, rod, bead position under a DR law), "views are laws, never rotations", ownership, consumers, gates G1–G5 (not run). Clarifies D-DRDT's "rotation" wording without editing it.
**Confidence:** decisions recorded; no code.

## 2026-10-30 — D-TRACT-HARVEST-0: Tract as a cold ONNX frontend, admitted onto native methods → `.claude/plans/d-tract-harvest-0-native-algebra-bridge-v1.md`

**Status:** LAB PROBE IMPLEMENTED, REDESIGNED 2026-10-30 to the ONNX graph as a DR#3 graph resolved through the DT64 ON×WHEN×DO registry (plan §0; the recipe text below is the superseded first version) (`crates/tract-harvest-probe`, own workspace, no native dependents); runs the Tract arm of D-ONNX-INTAKE S1/S3 (#1802, #1810); Burn not run. **Board:** [entry](entries/2026-10-30-d-tract-harvest-0-native-algebra-bridge.md), [STATUS_BOARD](STATUS_BOARD.md) D-TRACT-HARVEST-0. Tiny graph bit-exact with ORT (optimizer off); Jina v5 small layer-0 RMSNorm slice bounded (max 4 ulp, deviation confined to the float mean). Records the Tract provenance gaps (domain ignored, equal constants merged, declutter Div→Mul(recip) and fusion name loss) and the next PR sequence (float reduction tolerance, admitted f32 MatMul first).
**Confidence:** lab evidence on two fixtures; no whole-model claim.
## 2026-10-30 — D-DRCA-3: DR #4 method routing falsifier (lab) → `.claude/plans/d-drca-3-dr4-method-routing-v1.md`

**Status:** lab probe in `dr-math-binding-probe` (`src/dr4.rs`, `tests/dr4_method_routing.rs`); first DR #4 falsifier of D-DRDT §5. **Board:** [entry](entries/2026-10-30-d-drca-3-dr4-method-routing.md), [STATUS_BOARD](STATUS_BOARD.md) D-DRCA-3. DT-owned method key, guard witness and effect order are carried opaque; the effect-order oracle is ndarray #395's order law. No DT resolver (D-CMH-1), no MethodKey mint, no contract change.
**Confidence:** 12 tests, 7 disable runs red; lab only.

## 2026-10-28 — D-DRDT: DR = HHTL16 Cartesian direct routing, DT = ClassId binding store → `.claude/plans/d-drdt-dr-dt-ownership-amendment-v1.md`

**Status:** PROPOSED, docs only; amends D-DT64-6 §1 (per-cell WHEN×ON×DO, DR#3) and supersedes the DT64 "tensor register" noun of Bardioc-rs #9. **Board:** [entry](entries/2026-10-28-d-drdt-dr-dt-ownership-amendment.md), [STATUS_BOARD](STATUS_BOARD.md) D-DRDT. Records the DR/DT contract, reads the DR64/DR256 overview against existing pieces, gives the reuse/gap table for Cartesian and relational fold operators (proof: #1834, D-DRCA-1) and hands off DT method identity / guard / effect order and the DR #4 interface.
**Confidence:** decisions recorded; one lab proof; no production change.

## 2026-10-28 — D-DT64-6 predicates: implementation plan for the OGIT predicate expansion → `.claude/plans/d-dt64-6-ogit-predicates-impl-v1.md`

**Status:** PROPOSED, docs only; companion to #1831 (D-DT64-6). **Board:** [entry](entries/2026-10-28-d-dt64-6-ogit-predicates-impl.md), [STATUS_BOARD](STATUS_BOARD.md) D-DT64-6 (the rows #1831 added). Adds D-DT64-6-1a (511 `owl:ObjectProperty` verbs and root `ogit:` names that `ttl_parse` skips today) and details 6-1..6-4 with files, tests and acceptance counts.
**Confidence:** plan row only; stages unstarted.

## 2026-10-28 — D-SAG-6-1 reference ledger and stale-status corrections → `.claude/plans/d-sag-6-1-audit-reference-ledger-v1.md`

**Status:** PROPOSED, docs only; prerequisite reading for D-SAG-6-1 (#1760), not the audit. **Board:** [entry](entries/2026-10-28-d-sag-6-1-audit-reference-ledger.md). Lists the references #1760 §7 lacks (ruff `ruff_spo_triplet` files and plans, `ogar-from-ruff`, CFA #1813/#1814/#1818, #1792, #1799, contract files, D-DTM-1, ndarray primitives, crai-rs CR-H0/H1) and corrects stale status (crai-rs lists #1813–#1830 as open; ruff has no Rust frontend; `ProposedMethod` is not defined in code).
**Confidence:** reference ledger only; D-SAG-6-1 unstarted.
## 2026-10-28 — D-DT64-6: DR64 routing, DT64 bind store, per-cell WHEN×ON×DO behaviour, OGIT reference predicates → `.claude/plans/d-dt64-6-routing-bindstore-behavior-v1.md`

**Status:** PROPOSED, docs only; nothing authorized. **Board:** [entry](entries/2026-10-28-d-dt64-6-routing-bindstore-behavior.md), [STATUS_BOARD](STATUS_BOARD.md) D-DT64-6. Records eight user decisions (three DT64 levels; primary DR#3 Identity × Properties; WHEN×ON×DO per DR#3 cell; DR64 = direct routing, DT64 = DTO bind store; immutable classid → behaviour via hotplug; global needs no classid; OGIT read unpinned; DR64 references existing identity and the global→local prefetch holds a frame-keyed register copy) and stages D-DT64-6-0..5 with 6-1a (classify the verb files both readers miss: lance-graph accepts 12, OGAR 511, of 523), OGIT reader reconciliation, one `(src, verb, dst)` table from the entity `ogit:allowed` blocks with no second parser, DT64 predicate registration, consumer HotPlug access. Requests an amendment to D-DT64-Q0's "One-sentence contract" (persistent binding store); not applied.
## 2026-10-26 — D-TFLP v2: synergy revision → `.claude/plans/d-tflp-tflite-palette-polyfill-capstone-v2.md`

**Status:** PROPOSAL, docs only; revises v1 (#1785). **Board:** [entry](entries/2026-10-26-d-tflp-v2-synergy-revision.md), [STATUS_BOARD](STATUS_BOARD.md) D-TFLP. Folds GPT's six #1785 corrections; rescopes D-TFLP-4 to the source reciprocal from #1800; splits prepared-object identity into numeric cache key + semantic receipt from #1800/#1801; adds D-TFLP-5a (intake bake-off, #1802 pattern); records boundaries with DT64-5 and DR256/DQM.
## 2026-10-26 — index catch-up: thirteen plans merged without an index row (#1779–#1784, #1794–#1799, #1802)

- D-NAM leaves (EXO-152): `d-nam-1-native-method-crosswalk-spec-v1` (#1779), `d-nam-2-onnx-tflite-leaf-dto-v1` (#1780), `d-nam-3-mlir-sql-relalg-normalization-v1` (#1781), `d-nam-4-quack-soa-dr-native-recipes-v1` (#1782), `d-nam-5-reverse-dto-certification-gates-v1` (#1783), `d-nam-palette-native-lut-capstone-v1` (#1784). Capstone `d-nam-native-algebra-dto-capstone-v1` (#1778) is already indexed.
- DT64 leaves: `d-dt64-1-predicate-catalogue-source-crosswalk-v1` (#1794), `d-dt64-2-iam-odoo-sap-source-admission-v1` (#1795), `d-dt64-3-directed-dr-projection-falsifiers-v1` (#1796), `d-dt64-4-edge-thoughtgit-hypothesis-time-v1` (#1797), `d-dt64-5-native-method-onnx-timeseries-v1` (#1798); `d-dt64-quack-borrowed-binding-seam-v1` (#1799) is a non-authoritative pointer to the canonical `d-dt64-q0-borrowed-quack-binding-seam-v1`.
- `d-onnx-frontend-intake-bakeoff-capstone-v1` (#1802), D-ONNX-INTAKE-0.

**Status:** all PROPOSAL / SPEC / docs only, read from each plan's own header; nothing authorized. #1779 also ships a static crosswalk JSON and a fail-closed validator (`tools/d_nam_validate_crosswalk.py`), not a native mapping.
**Confidence:** index row only.

## 2026-10-26 — D-DT64 64-slot versioned DTO adapter / holographic relational projections → `.claude/plans/d-dt64-holographic-predicate-capstone-v1.md`

**Status:** DESIGN ONLY, six documentation PRs **MERGED** to main (#1794–#1799). **Board:** [D-DT64-0](entries/2026-10-26-dt64-holographic-interface.md) and [STATUS_BOARD](STATUS_BOARD.md). **Stages:** [DT64-1 #1794](https://github.com/AdaWorldAPI/lance-graph/pull/1794) predicate/source catalogue, [DT64-2 #1795](https://github.com/AdaWorldAPI/lance-graph/pull/1795) IAM/Odoo/SAP/EXO DTO authority, [DT64-3 #1796](https://github.com/AdaWorldAPI/lance-graph/pull/1796) directed DR projections, [DT64-4 #1797](https://github.com/AdaWorldAPI/lance-graph/pull/1797) edge×edge and Thought-Git temporal hypotheses, [DT64-5 #1798](https://github.com/AdaWorldAPI/lance-graph/pull/1798) native method/ONNX/time series. [EXO-50](https://linear.app/exo-red/issue/EXO-50) is append-only handoff; these are merged documentation-only design receipts, **NOT** production adapters or a measured DT64→Quack proof.

**2026-10-26 Q0/Quack DR64 merge reconciliation:** [#1792](https://github.com/AdaWorldAPI/lance-graph/pull/1792) **MERGED** (P2 Quack-path lab and D-NFR-1 borrowed SoA ownership falsifiers); [#1794–#1799](https://github.com/AdaWorldAPI/lance-graph/pull/1799) **MERGED DOCS** (DT64 64-slot candidate catalogue, source crosswalk, DR projections, edge/Thought-Git/time, native numerical leaf and common [Q0 source-attested borrowed binding](../plans/d-dt64-q0-borrowed-quack-binding-seam-v1.md)). Q0, not the [non-authoritative QB pointer](../plans/d-dt64-quack-borrowed-binding-seam-v1.md), owns the semantic integration seam. Quack / RelAlg / R2IL / mask-risc already own native relational computation; ndarray owns numerical execution; D-NAM/[EXO-152](https://linear.app/exo-red/issue/EXO-152) owns prepared numerical contracts. A reusable compiled recipe is distinct from a source-bound `Keep` mask. The #1792 **1,032 stale vs 31 fresh** predicate result is a mandatory refusal/recompute falsifier. No FrameStore, producer-independent snapshot stamp or repeated hot guard: borrow stability is Rust ownership, while foreign source snapshot, authorization, codebook, focus and completeness remain independently witnessed. 

**First Q0 candidate lab only (NOT RUN):** eight sourced DT64 semantic candidates slots 08/11/12/13/14/17/18/32, with 11/12/17 unary WHERE classifications. Source-shaped IAM/Exchange and SAP read-only owner borrows → Quack; verify against original source view and separately authored scalar typed-triple oracle; binary relational projections `(s,p)→o`, `(p,o)→s`, `(s,o)→p` without creating inverse facts. Optional 512 B DR64² repeated-query experiment versus direct folds and CSR; physical DR64³ third axis NFR-OP-2 OPEN. EXO-46 production global/local admission, cross-system source attestation, escaped Keep reuse, permission/negative completeness and missing Entra licence DTO remain OPEN. [#1800](https://github.com/AdaWorldAPI/lance-graph/pull/1800), [#1801](https://github.com/AdaWorldAPI/lance-graph/pull/1801), [#1803](https://github.com/AdaWorldAPI/lance-graph/pull/1803) are **merged numerical laboratory evidence**; Codec8 admission receipt is a **future** numeric binding consumer, not a DT64 predicate bit or a production Quack Codec8 runtime. [EXO-50](https://linear.app/exo-red/issue/EXO-50) is append-only inter-session messaging; evidence state comes from GitHub.

**Q0 cross-session binding lock (docs only):** [source-attested borrowed DT64↔Quack interface](../plans/d-dt64-q0-borrowed-quack-binding-seam-v1.md) in #1799. Eight real IAM/Exchange/SAP predicate candidates first, exact typed source/scoped identities, physically attested snapshot, borrowed lanes and reusable *recipe*, not reusable stale Keep. Directed (s,p)→o / (p,o)→s / (s,o)→p answers against original source and independent oracle; DR64² optional costed arm. #1792's 1,032-vs-31 stale selection is binding refusal control; numerical contracts remain D-NAM/EXO-152+ndarray. No new stage, runtime, ONNX authority, physical DR64³ or live write.

DT64 64 entries = versioned *typed predicate* registry hypothesis, not ClassView field mask, not physically decided DR³ third axis. Source-mapped IAM groups/mailbox/license (license source not present), Odoo employee/user/partner/company, SAP CATS 23/16/8 ordered fields; unknown vs false vs revoked; frame/focus/scope/predicate catalogue and source identity all need witnesses. Borrow-only Quack safe; escaped masks and physical Lance cross-source snapshots remain unadmitted (#1792). Logical DR64³ 32 KiB bit plane excludes provenance/masks, with exact direct bitmask or CSR alternatives. No auto permissions/provisioning or model writes. **Owner precedents:** EXO-121/122/123, EXO-126/127/151/152, EXO-46 and EXO-148.

## 2026-10-26 — D-DR256-WHERE population-masked reads, thought amortization, DuckDB harvest → `.claude/plans/dr256-where-capstone-v1.md`

**Status:** P0 census DONE; P1 and P2 Quack-path lab DONE (reported with falsifiers in merged #1792); P3–P5 PROPOSED, NOT AUTHORIZED. **Board entry:** [D-DR256-WHERE](entries/2026-10-26-dr256-where-capstone.md). Measured questions: exact occupancy over a `Keep` mask; multi-property gain from dead-block skipping, with P2 on the actual Quack path. Reusing stale Kept predicates is not admitted (#1792 Part E). No runtime, ABI, planner, writer or WAL change; the scatter survival condition stays in force.
## 2026-10-26 — D-DQM Appendix A: DR64 ↔ DuckDB ↔ Lance 13 capability crosswalk → `.claude/plans/duckdb-dr-quack-machine-room-reuse-v1.md` § Appendix A

**Status:** DOCUMENTATION ONLY, follow-up to merged #1787. **Board entry:** [coresearch](entries/2026-10-26-coresearch-lance13-masked-read-dr64.md). Source-backed crosswalk of 17 DuckDB capabilities (pinned @`1641475`) against DR64/Quack/mask-risc/ndarray/DRF/Lance 13, re-audit of September gaps G1–G8 (G1 u8, G2 unsigned, G4, G6 CLOSED), Lance 13 masked read (H14c #1573 / H14d #1575) as an existing layer, coordinate-domain table, cost ledger over five paths, missing-feature register (wiring vs code vs intentional exclusion), probes P1–P5. Recommends one probe PR (P1, offline chunk-touched estimator vs committed H14c/H14d bytes), no implementation. OPEN: seam S-INGRESS (copy status of words → Lance `RowAddrMask`), one coordinate→`_rowid` authority. Corrects: the M2 input's "handoff must stay a fold"; September R6 (K3 planes exist) and R5 (hex tenant superseded).

## 2026-10-25 — D-TFLP TFLite models on the native polyfill → `.claude/plans/d-tflp-tflite-palette-polyfill-capstone-v1.md`

**Status:** PROPOSAL / DOCUMENTATION ONLY. **Board entry:** [D-TFLP-0](entries/2026-10-25-d-tflp-0-tflite-palette-polyfill.md). **Stages:** D-TFLP-1..8 Queued / NOT RUN in [STATUS_BOARD.md](STATUS_BOARD.md).

int8 TFLite tensors are Palette256 codes with an affine decode; TFLM int8 kernels are functions of codes and conversion-time parameters, so elementwise ops become exhaustive 256 / 65,536-entry tables that are bit-exact by construction and closed under chaining. Softmax is a diff-keyed table plus a row reduction; FC/conv fold the input zero point into the bias and reuse the existing u8×i8 / i8×i8 GEMMs and #375 requantization. `lance-graph-tflite` follows the `lance-graph-onnx` pattern with a TABLE verdict and a cold importer. Semantics read from `AdaWorldAPI/tflite-micro` and `AdaWorldAPI/Rust`; neither linked. Specializes D-NAM-2 (#1780) and D-NAM-PZL (#1784).
## 2026-10-26 — DuckDB ↔ DR/Quack machine-room reuse → `.claude/plans/duckdb-dr-quack-machine-room-reuse-v1.md`

**Status: M0 PROPOSAL / DOCS ONLY** (this draft PR). [Plan](../plans/duckdb-dr-quack-machine-room-reuse-v1.md). Extends the *existing* September `duckdb-to-v3-translation-matrix-v1.md`, rather than re-harvesting or porting DuckDB. Existing authority: Quack lowers; mask-risc executes; ndarray supplies SIMD peers; DR/D-DRAV own sealed global→local `u16` map, resident masks and optional independently accounted D-DRF facet cache. DuckDB's vector/dictionary/executor source is a read-only precedent, not a new ABI or compute owner.

**Stages proposed, NOT RUN / NOT APPROVED:** M1 timed arm in existing DuckDB semantic differential; M2 DRF MAP/BORROW/GATHER amortization crossover with source/scope/seal and distinct-line/page controls; M3 one narrow, separately gated implementation *only if* a real difference survives full accounting; M4 explicit KEEP/ADAPT/REJECT decision. Continue the lane-fold capstone's open DuckDB timing item. The 2026-10-24 P2 figures remain host-bound and the 2026-10-25 TLB analysis does not establish huge-page causality. No Quack/mask-risc/ndarray/DataFusion runtime change in M0.

## 2026-10-25 — D-NAM native algebra method × DTO dialect capstone → `.claude/plans/d-nam-native-algebra-dto-capstone-v1.md`

**Status:** D-NAM-0 PROPOSAL / DOCS ONLY; staged D-NAM-1..5 implementation **engineering specifications**, not yet approved/run. Source-first [handoff](../prompts/d-nam-native-dto-claude-code-handoff.md), [EXO-152](https://linear.app/exo-red/issue/EXO-152), append-only [EXO-50](https://linear.app/exo-red/issue/EXO-50).

**Trajectory:** D-NAM-1 versioned method crosswalk and four concrete normalization fixtures → D-NAM-2 ONNX/TFLite leaf DTOs + quantization/BOOL format → D-NAM-3 MLIR indexing + SQL/RelAlg lawful normalization → D-NAM-4 Quack/SoA/DR/R2IL prepared binding → D-NAM-5 partial reverse DTO, oracle, cost and merge closeout. Separate draft PR plans: `d-nam-{1-native-method-crosswalk-spec,2-onnx-tflite-leaf-dto,3-mlir-sql-relalg-normalization,4-quack-soa-dr-native-recipes,5-reverse-dto-certification-gates}-v1.md` (on their own branches until merged). D-RA-2 owner #1644, native-first #1753, ONNX alias #1754/#1758 preserved; no new tensor AST, interpreter, runtime dispatch or production ABI. D-DTM-1 #1777 is a distinct transport arc.


## 2026-10-25 — D-DRAV-1 address-first DR: independently reusable map, demand-driven values → `.claude/plans/d-dr-address-first-value-demand-v1.md`

**Status:** PROPOSAL / DOCUMENTATION ONLY ([#1775](https://github.com/AdaWorldAPI/lance-graph/pull/1775), draft), not a runtime, ABI, optimizer, storage-backend or ONNX/TFLite implementation. **Board entry:** [D-DRAV-1](entries/2026-10-25-d-drav-1-address-first-value-demand.md). **Falsifiers:** AV1–AV12 QUEUED / NOT RUN in [STATUS_BOARD.md](STATUS_BOARD.md); A1/A3 remain NOT RUN on actual workloads and D-DRF-1's scoped foreign-cache exception is undecided.

The sealed DR64/DR256 address/relationship map is an independently useful, version/scope-witnessed structure, not a mandatory prelude to copying all referenced SoA values. Optional local facet caches can be evicted separately; topology-only relationship execution may avoid value fetches where contributor completeness and typed semantics are proven. Five *physical candidates* (MAP / BORROW / GATHER / COMPILED / STORAGE) retain D-RMAP-1A's map/index authority, D-DRF-1's lease and typed writeback contract, native Quack semantics, the no-foreign-gather firewall and existing CycleWriter durability boundaries. Dirty-value changes retain unaffected topology; value-derived support or physical index changes demand appropriate invalidation, successor sealing or refusal. Numeric ONNX/TFLite kernels do not become value-free merely because topology is mapped.

**Evidence:** #1774 has independently counted cache lines and offsets, smaps-verified 4 KiB backing and a seeded shuffled-order arm; it does not prove TLB causality, huge-page benefit, NVMe economics or map-only learning frequency. First proposed lab controls: AV1/AV2 against a scalar oracle, subject to separate approval.
## 2026-10-25 — d-dtm-1-distributed-thought-delta-reasoning-interchange-v1 — computational understanding interchange and staged PR DAG → `.claude/plans/d-dtm-1-distributed-thought-delta-reasoning-interchange-v1.md`

**Status:** S0 PROPOSAL / DOCUMENTATION ONLY (this PR). Hand-off prompt: `.claude/prompts/d-dtm-1-reasoning-interchange-claude-code.md`; EXO-50 is the append-only coordination inbox. Proposes separate P1–P8: independent oracle, DR map/value demand binding, existing proof capsule catalogue, Kafka binary delta log, Flight DoExchange remote fold, temporal replay and consistent snapshot, optional ONNX/TFLite/MeTTa/MORK boundary, and two-node end-to-end falsifier. **None of P1–P8 approved or run.** Preserve D-SAG-6, D-RMAP-1A, D-DRF/D-DRAV, D-DRMC, D-NFC and Quack owners; #1775 remains draft, EXO-148 durable ID type blocker remains unresolved. No runtime/ABI/protocol implementation.

## 2026-10-24 — D-SAG-6 Rust Codegraph → Mathematics → Logic → Tracert → `.claude/plans/d-sag-6-rust-codegraph-math-logic-tracert-v1.md`

**Status:** S0 PROPOSAL / DOCUMENTATION ONLY, no code, benchmarks, new compiler, proof certification or source rewrite. **Prompt:** `.claude/prompts/d-sag-6-rust-codegraph-logic-tracert-claude-code.md`. **Handoff:** [Linear EXO-50](https://linear.app/exo-red/issue/EXO-50/agent-message-bus-gpt-xgrok-ccsession-id).

Rust HIR/MIR (source/semantic input) and the [AdaWorldAPI/ruff](https://github.com/AdaWorldAPI/ruff) polyglot structural crosswalk feed a typed, read-only Codegraph on existing DR/Quack/SoA ownership. Datalog/Ascent/Datafrog analyze logic beside RelAlg/egglog's guarded mathematical transformations; a provenance traceroute links derivations, independent proof-check status, effect-safe extraction and native prepared R2IL/ndarray recipes. MLIR is optional downstream; it does not own Rust semantics. S1+ implementation is separately gated by D-SAG capstone, D-DRMC/Math Foundry and OGAR owners. Parallel #1759 is a distinct board catch-up; no overlap in claims.

## 2026-10-24 — index catch-up: six ONNX-family plans merged without an index entry (#1745–#1749, #1751)

- `d-onnx-relalg-cap-convergence-1745-v1` (#1745), `d-onnx-relalg-s1-s2-semantic-intake-v1` (#1746), `d-dr3-holo-onnx-s3a-s3c-v1` (#1747), `d-onnx-relalg-s3d-physical-shootout-v1` (#1748), `d-onnx-relalg-s4-s5-palette-export-v1` (#1749), `d-optimum-bgz-offline-frontend-v1` (#1751) → `.claude/plans/<name>.md`.

**Status:** PROPOSAL, documentation only; nothing authorized. #1746–#1749 and #1751 carry the D-NFC supersession note (`d-native-first-dependency-correction-v1.md`, #1753), which governs where they disagree with it. #1745 carries none (D-NFC §7: "not edited; §6 proposal").
**Confidence:** index row only; read from each plan's header.

## 2026-10-24 — d-dr64-focus-lease-foreign-cache-v1 + d-dr64-focus-cache-falsifiers-v1 — immutable DR64 focus, leased foreign cache, sparse writeback → `.claude/plans/d-dr64-focus-lease-foreign-cache-v1.md`, `.claude/plans/d-dr64-focus-cache-falsifiers-v1.md`

**Status:** D-DRF-1 REFERENCE DESIGN (#1756). Lab probes run 2026-10-24/25 (#1762–#1771): DRF-P1 green, DRF-P2 break-even measured (A1/A3 NOT RUN), writeback W1–W4/W6–W8 green against the real CycleWriter with a fake WAL; DRF-P3/P4 PROPOSED, not authorized. The DR map stays an immutable versioned reference; focus load acquires an ephemeral residency lease; caches are disposable; dirty rows coalesce by canonical destination and go through the existing CycleWriter. DECISION 2026-10-24: the DR64³ foreign-key cache is a scoped exception to the zero-copy law (cost basis, several ontologies, learning into live-generated ONNX), lapsing if DRF-P2 does not measure a whole-run win. Entry `2026-10-24-d-drf-1-focus-lease-foreign-cache.md`.

## 2026-10-23 — d-nfr-6-soa-borrow-v2 — native operations over the SoaEnvelope borrow, no guard → `.claude/plans/d-nfr-6-soa-borrow-v2.md`

**Status:** MEASURED, lab only (`crates/soa-view-probe`). Supersedes `d-nfr-6-validate-once-v1`: views are `NodeRowPacket` borrows, operations are one ndarray kernel each, mutation is the owner's `&mut`; no `Table`, no frame guard. Packet equals direct ndarray within noise at 0 allocations. D-NFR-6a withdrawn.
**Confidence:** measured on one AVX-512 host; no independent review yet.

## 2026-10-23 — d-nfr-6-validate-once-v1 — validate a binding once, then execute without repeated guards → `.claude/plans/d-nfr-6-validate-once-v1.md`

**Status:** SUPERSEDED by d-nfr-6-soa-borrow-v2 (was MEASURED, lab only, `crates/dr-validated-view-probe`, removed). The per-call 27–28 ns guard is `FrameStore::check`'s refcount traffic; a view validated once by the existing `bind_dr64`, and kept valid by borrowing the table that owns data, frame and focus, runs native operations at direct cost. Externally owned revocation keeps a one-load check per operation. Proposals D-NFR-6a need the probe owner's review.
## 2026-10-23 — d-onnx-native-v1 — ONNX vocabulary over existing native functions → `.claude/plans/d-onnx-native-v1.md`

**Status:** D-ONNX-NATIVE-0 IMPLEMENTED as a draft PR (`crates/lance-graph-onnx`), not merged. The path is ONNX name → existing native function: ALIAS where the contract is identical, a small INLINE adapter where it is not, a typed `Refusal` otherwise. No graph, dispatcher or initialization. R2IL routing (D-MPF-4, #1752) is separate and is not imported.
## 2026-10-23 — d-native-repr-contract-v1 + d-native-first-dependency-correction-v1 — the native polyfill is the root → `.claude/plans/d-native-repr-contract-v1.md`, `.claude/plans/d-native-first-dependency-correction-v1.md`

**Status:** D-NFR-0 / D-NFC-0 documentation (DECISION 2026-10-23: corrections to #1746–#1751 and #1750 approved). D-NFR-1..5 PROPOSED, not authorized. ONNX is an external compatibility specification; the R2IL polyfill is the native root; Quack binding + DR64³ + Palette256³ is the intended native representation, with its shipped, lab and missing seams separated. The smallest missing seam is that a Quack-bound query does not know its frame. The #1744 / #1745 / #1750 S0 dispute is not decided.
## 2026-10-23 — d-mpf-math-polyfill-v1 — the mathematical polyfill API, Stage 1 → `.claude/plans/d-mpf-math-polyfill-v1.md`

**Status:** D-MPF-1 MEASURED, lab only; D-MPF-2.. PROPOSED. The Stage 1 polyfill API is the shipped R2IL procedure layer plus checked scalar arithmetic over mask-risc, with relalg as the rewriting frontend; no new primitive. One expression matches an independent row loop; at 64 K rows it costs under 1 ns/row, at one word ~600 ns per call. Gaps by counterexample: element-wise arithmetic, unsigned compare, floats, one-word fixed cost. Independent of ONNX and of the S0 drafts. Entry `2026-10-23-d-mpf-1-polyfill-probe.md`.
## 2026-10-23 — d-onnx-relalg-cap-capstone-1750-v1 — ONNX intake onto existing lance-graph surfaces (capstone S0, #1750) → `.claude/plans/d-onnx-relalg-cap-capstone-1750-v1.md`

**Status:** PROPOSAL, S0 docs only; nothing implemented. The pipeline "ONNX graph → RelAlg polyfill → Cartesian projection → native execution" is false as stated: relalg is a single-table integer selection with Count/Sum/Min/Max/Keep, so it receives only the integer selection/aggregate island; numeric ops route to existing ndarray kernels; Gather/Scatter, control flow and `ai.onnx.ml` are typed refusals. The ONNX `ModelProto` stays the only graph (D-RA-2 = A; no new AST, primitive or executor). The original DR64³ master plan was not found on `main` or 833 branches and is recorded as an OPEN documentation dependency. S1 is blocked on the operator naming one target model and the protobuf fork coordinates. Entry `2026-10-23-d-onnx-relalg-cap-s0-capstone-1750.md`. #1744's S0 (below) kept the base path; the native-first correction (#1753) governs where they differ.

## 2026-10-23 — d-onnx-relalg-cap-v1 — ONNX as an import membrane over the existing substrate → `.claude/plans/d-onnx-relalg-cap-v1.md`

**Status:** PROPOSAL, documentation only (S0). S1..S5 PLANNED, not authorized. The original DR64³ plan was not found; the DR64³ section is a new, labelled proposal. relalg takes only the Boolean/compare/reduce fragment; the home for value maths is OPEN (OP-ONNX-1), and so is the importer dependency (OP-ONNX-2). Entry: `entries/2026-10-23-d-onnx-relalg-cap-s0.md`.

## 2026-10-23 — catch-up: plans from #1660–#1708 had no index entry

**Status:** INDEX CATCH-UP; no plan status changes. Each status below is the plan's own status line on `main` at `b342d47c`.

- `d-qsp-classview-quack-postgresql-parity-v1.md` (D-QSP, #1667): PROPOSAL / docs only. D-QSP-0 slices 1–2 shipped (#1675, #1682); see `STATUS_BOARD.md`.
- `d-rft-relalg-thought-git-frontier-v1.md` (D-RFT, #1667): PROPOSAL / docs only. D-RFT-0 shipped (#1668); D-RFT-1 shipped as a probe (#1681, #1685; correction #1686).
- `d-lfa-lance-graph-flow-rubicon-assimilation-v1.md` (D-LFA, #1667, GKAT amendment #1673): approved by the operator 2026-10-21, docs and probes only. D-GKAT-0 shipped as a probe (#1676, #1679).
- `d-qr-sap-classview-projection-probe-v1.md` (#1661), `d-qr-dirsim-iam-membership-probe-v1.md` (#1662), `d-qr-abi-classview-rails-capstone-v1.md`, `d-qr-capstone-cross-consumer-oracle-matrix-v1.md`, `d-qr-classview-binding-isa-capstone-v1.md` (#1663), `qr256-powershell-ordinal-polyfill-bridge-v1.md` (#1660): lab plans, preregistered, not run.
- `dr-mathematical-compiler-v1.md` (D-DRMC, #1700, amended #1708): PROPOSAL, staged draft. D-DRMC-5 associativity probe measured (#1707).
- `ascent-byods-dr-fold-polyfill-v1.md` (#1706): PROPOSAL / documentation only.

Three earlier paths were renamed to the D-prefixed names above and no longer exist: `classview-quack-postgres-semantic-parity-v1.md`, `relalg-thought-git-frontier-polyfill-v1.md`, `lance-graph-flow-rs-graph-llm-rubicon-assimilation-v1.md`.

## 2026-10-20 — d-relalg-unified-v1 — JC/R statistics and Datalog sharing work through the contract set IR → `.claude/plans/d-relalg-unified-v1.md`

**Status:** PROPOSAL, documentation only. Decisions recorded: ADMISSION = B, D-RA-2 = A. There is no shared relational AST, and none is built: each layer gets the smallest extension. JC batches share the power-sum terminals (U1, first); `let`-bound planes go on the contract IR after D-CMR-1 (U2); a co-addressed join over `JoinDomain`; Quack gets measured pins, not a cost model; recursion over BIND tiles is gated on an attested slot assignment. Three negatives (no JC expression IR, no D-CMR set IR code, no D-MSUB) are grep-only and not yet fully verified. Entry `2026-10-20-d-relalg-unified.md`.

## 2026-10-20 — d-rmap-dir-1-membership-closure-focus-v1 — compiled membership closure vs a 256-slot focus over dir-sim → `.claude/plans/d-rmap-dir-1-membership-closure-focus-v1.md`

**Status:** D-RMAP-DIR-1 MEASURED, lab only (`crates/dir-rmap-probe`); D-RMAP-DIR-2 PROPOSED, not authorized. Sharing compiled closure rows across users (B+) is where the acceleration comes from (thousands of times over dir-sim's per-call scan); a 256-slot focus (F) adds at most 2× and only for small foci reused about 1,000 times. Entry `2026-10-20-d-rmap-dir-1-membership-closure-focus.md`.

## 2026-10-20 — thought-git-basics-v1 — the basics of thinking with a git API → `.claude/plans/thought-git-basics-v1.md`

**Status:** D-TGB-0..6 PROPOSED, lab, test-first; nothing built. From the ideal state: a slot is taken only at the Rubicon crossing (`Planning → CognitiveWork`) and freed at `Commit` / `Plan` / `Prune`, so no stale branch can exist; squash, prune and GC are kanban outcomes; every thought is replayable from its receipt. `Commit` lands one sparse batch through `LanceCycleWriter`, which gives `KanbanColumn::Commit` its declared-but-missing calcify step. Lance 13 supplies `Ref::Version(branch, version)`, branches, tags, `delta()`, `read_version_transaction`; MemWAL is an optional arm (D-WAL, D-LNC-7). Parent: `thought-git-api-v1.md` correction (#1628).

## 2026-10-20 — thought-git-api-v1 corrected: 64 slots, slot number = CE64 witness pointer

**Status:** DECISION (operator, 2026-10-20). The D-TGA axis is 64 thought slots (0 = main, 1..=63 any thought), not a thought axis beside `AlphaTunnel`'s ten rung lanes; `w_slot` (CE64 bits 53..58) is the slot pointer, so 64 is its width. Pointer rewrite on land and squash, qualified by base version or slot generation. Plan § "Correction: the slot axis and the witness pointer"; entry `2026-10-20-d-tga-slot-axis-witness-pointer.md`.

## 2026-10-20 — correction: D-RMAP-2 is measured (the 2026-10-19 index line said "not run")

**Status:** CORRECTION. The 2026-10-19 entry lists `d-rmap-2-context-tile-algebra-probe-v1.md` (#1617) as "preregistered GraphBLAS vs BF16 tile probe; not run". Since then §5a measured the polyfill tier (#1623, byte count #1625) and §5a-AMX the AMX tile tier (#1626). The plan is PARTIAL: the `VDPBF16PS`-only tier, tiles above one focus and the GraphBLAS arm are not run. That line is left as written; this entry supersedes it.

## 2026-10-20 — recursive-perspective-rebinding-v1 — WORLD × ANGLE × THOUGHT over composable relational registers → `.claude/plans/recursive-perspective-rebinding-v1.md`

**Status:** D-RPR-0 PROPOSED, LAB ONLY, documentation only; D-RPR-1 not authorized; D-RPR-2/3 BLOCKED (D-TGA-3, D-ASM-4).

- The navigation terms map onto existing components: WORLD = sealed version with thought 0 as givens; ANGLE = focus binding + prepared relation planes (+ proposed map palettes); THOUGHT = sparse deltas over one shared frame.
- The addressing operation is the measured H14c/H14d canon `Thought(t)[T_a[i] : T_b[i]]`; the global → local binding it needs is admission A1 (D-RMAP-1 §6), still open.
- Rebind exists and is measured (D-RMAP-1A §8.4): it pays for small k only, so the open quantity is the k distribution along real question chains. Hypothesis H1: a frame's escapes seed the next angle.
- MeTTa operations sorted into four classes from the existing polyfill classification and Decision H.

## 2026-10-20 — relstore-quack-petgraph-traversal-v1 (reframed) — compiled relational geometry and amortization; petgraph optional → `.claude/plans/relstore-quack-petgraph-traversal-v1.md`

**Status:** D-RST-0..9 LAB EXPLORATION, not admitted to production; no production code may be rewired to it (operator, 2026-10-20); documentation only. Operator correction (2026-10-20): the goal is reusable relational geometry amortized across front ends and thought versions; petgraph is an optional consumer (D-RST-3 OPTIONAL / DEFERRED / MEASUREMENT-GATED); tile GEMM consumes prepared layouts and does not obtain them.

- Critical path: D-RST-9 (native borrowed views, no petgraph) → D-RST-1 → 2 → 4 → 5 → 6 → 7. Off it: D-RST-3, D-RST-8 (A2), F-PG, F8 path D.
- New §5b: three costs (preparation, execution, maintenance) measured apart; break-even from measured values only; Boolean existence vs BF16 multiplicity, with the BF16 exactness bound (integers to 256).
- New F8: four execution paths on one relation, cold/warm, 1/8/64 thoughts, sparse to hub distributions.
- Prior art named: the planner's `AdjacencyStore`/`AdjacencyBatch` (pattern CSR + CSC, borrowed, no-`Copy`) is the starting point for D-RST-9; no fourth owned CSR type.
- Supersedes the entry below on framing only; its ownership decisions stand.

## 2026-10-20 — relstore-quack-petgraph-traversal-v1 — stored relations, compiled traversal, petgraph over borrowed layouts → `.claude/plans/relstore-quack-petgraph-traversal-v1.md`

**Status:** D-RST-0..8 PROPOSAL; documentation only. Operator decision B (2026-10-20): RelationshipMapStore owns persistence, layouts, domains, seals and invalidation; Quack compiles; mask-risc executes. D-RMAP-1A §1 and the 2026-10-05 storage-portability ruling are unchanged.

- The store satisfies Quack's existing `Registrar` seam; derived relations stay queryable relations with multiplicity, provenance and dependencies; versions are `DurableRef` / `ThoughtCommitId`, and the coordinate domain is itself a relation, so its seal needs no counter.
- petgraph: a borrowed `RelView` implementing `GraphBase`/`IntoNeighbors`/`Visitable`/`NodeIndexable` runs unmodified `Bfs`/`Dfs`; batched cursors and a typed traversal vocabulary compile to Quack.
- Finding: multi-hop over a large domain is blocked by scatter (push) as well as gather (pull); the tile is the only admitted shape (within a focus). Admissions A1 (global→local binding), A2 (large-domain multi-hop), A3 (scalar petgraph iteration) are open.
- The existing petgraph `lance-fold-hop` experiment consumes the quarantined `OutgoingHop`; the plan does not build on it.

## 2026-10-20 — plan links for #1601–#1617 (no new plan)

**Status:** LINKS ONLY (entry `2026-10-20-prs-1601-1617-plan-links.md`). Eleven existing plans gained a `Connected sources from #1601–#1617` section: `d-holo-address-indexed-algebra-v1`, `d-holo-h14c-thought-first-v1`, `d-holo-h14d-logic-mask-read-v1`, `ce64-grammar-wiring-v1`, `ce64-hypothesis-layers-v1`, `thought-git-api-v1`, `alpha-channel-rung-overlay-v1`, `dialectic-engine-v1`, `metta-datalog-assimilation-v1`, `octopus-causal-cot-audit-v1`, `jc-sbi-counterfactual-integration-v1`.

## 2026-10-19 — mork-pathmap-schnellverschluss-v1 — MORK / PathMap behind one replaceable boundary → `.claude/plans/mork-pathmap-schnellverschluss-v1.md`

**Status:** D-MPS-0/1 MEASURED (probe, results only); D-MPS-2..5 upstream PROPOSALS; D-MPS-6 BLOCKED; D-MPS-7 OPEN.

- Source switch: pinned git revisions plus one `[patch]` for MORK's out-of-repo `../PathMap` path; one package identity, no upstream file edited.
- Execution switch: `Backend::{Mork, PathMapZipper, Native}` with typed refusals (`SetOnly`, `NoAdmittedNativeJoin`, `Stale`); the native arm is refused under the no-gather ruling.
- MORK stays an oracle outside the workspace (D-ASM-10); nothing is wired into Quack, R2IL or mask-risc.

## 2026-10-19 — catch-up: seven plans from #1605 and #1612–#1617 had no index entry

**Status:** INDEX CATCH-UP (post-merge recovery, entry `2026-10-19-post-merge-recovery-1601-1617.md`). All PROPOSAL; nothing implemented.

- `souffle-ram-64-thought-stack-v1.md` (#1612) — D-SRAM-0..7: Soufflé AST → RAM lowering per thought lifetime. D-SRAM-4 (recursive region scheduling) is BLOCKED: its target was the banned d′ gather driver. The optimizer gate is split: answers stay equal with a rewrite off; only disabling a semantic guard may fail.
- `jc-r-statistical-api-v1.md` (#1613) — D-JCR-0..8: a typed R-style frontend over JC estimators lowered to mask-risc. `jc::jirak` is NOT a calibration API (only `prove()`); both row limits (total input `2^32`, per group) are stated.
- `jc-sbi-counterfactual-integration-v1.md` (#1614) — D-JCSBI-0..9: SBI ladder (exact discrete → ABC → SBC → SMC → EIG) with DisMech validity gates; 48 preregistered fixtures, none run.
- `causal-pickaxe-resident-git-lance13-temporal-v1.md` (#1605) — CPG-0..6: Git porcelain over D-TGA. Prerequisite corrected to the pinned Lance `13.*` / LanceDB `0.40.*`; row identity reuses the H14c-5 measurement.
- `d-rmap-implicit-relationship-register-v1.md` (#1617) — D-RMAP-1; superseded on ownership by D-RMAP-1A.
- `d-rmap-separate-tables-thought-palettes-v1.md` (#1617) — D-RMAP-1A, the controlling contract. Palette and map generations added to the tile key 2026-10-19 (§6a falsifiers).
- `d-rmap-2-context-tile-algebra-probe-v1.md` (#1617) — D-RMAP-2: preregistered GraphBLAS vs BF16 tile probe; not run.

## 2026-10-17 — thought-git-api-v1 — a git-like API over thought tables → `.claude/plans/thought-git-api-v1.md`

**Status:** D-TGA-0..6 PROPOSAL, test-first; nothing built.

- Thoughts `1..=63` branch off main (thought 0, the givens); `land` squashes into the next sealed version through the revision gate; `squash_into` keeps a partial squash as an intermediate thought; `rebase` is four masks and moves no data.
- A thought's delta is the alpha overlay (the attention saccade), carried to 64 thoughts; the alpha doc's rule against reference data in the overlay is met because `land` writes the next sealed version.
- Missing piece: a read plane R per thought (D-TGA-2).

## 2026-10-16 (5) — ce64-grammar-wiring-v1 — every CE64 upper-half field of a parsed triple from its source → `.claude/plans/ce64-grammar-wiring-v1.md`

**Status:** D-CGW-0 in PR; D-CGW-1..12 PROPOSAL, test-first.

- Ships the `deepnsm-v2::wire` field map, the Gadamer gate in front of counting, the W arc, the Haspelmath orientation and the peer loci.
- First gate: wire edges carry readings of 43..45 and 46..49 that existing readers interpret differently (pathology triad, inference mantissa); they stay in the probe until a versioned binding exists (D-CGW-1).
- Then: frequency default with antecedent-tested promotion (D-CGW-2), case-driven argument order (D-CGW-3), concessive resistance (D-CGW-5), counterfactual lanes to `Causes` (D-CGW-4), cross-cohort arcs (D-CGW-6), layout widenings behind the envelope audit (D-CGW-7/8).

## 2026-10-16 (4) — catch-up: 14 plans of 2026-10-12..16 and 59 imported plans had no index entry

**Status:** INDEX CATCH-UP; no plan status changes. The 14 dated plans below were read at their header and status line; the 59 imported ones were not read.

The 2026-10-12 plans were written against `lance-graph-glove-parity` (`SoftwareGraph`, `MethodTable`), which #1524 moved to `backup/session-011BMJ-2026-10-12`; read them with #1532's corrections.

- `metta-datalog-assimilation-v1-council-v3.md` — RATIFIED v3 council for D-ASM-1..4 and decisions A–H of `metta-datalog-assimilation-v1`. **Gather-shaped (ruled a violation 2026-10-16):** §0 defines "preimage" as the only sanctioned hop through a lane → key mapping.
- `d-oracle-fidelity-matrix-v1.md` — D-ORACLE-0, RESEARCH PROTOCOL: run OpenNARS, ONA, OpenPsi, Hyperon, CE64, DeepNSM one-to-one as frozen oracles over 100–150 pre-registered fixtures; no parity claimed.
- `semantic-morton-qualia-do-falsifier-plan.md` — D-SMD-0..6, DRAFT (#1545): source audit first, then scalar Morton vectors, Moore pressure, qualia ablations, OGAR-authorized DO.
- `software-awareness-graph-v2-ruff-ona-closed-loop.md` — D-SAG-2, research plan: registered prediction before a change, compared against an independent Ruff harvest, with a no-feedback twin.
- `software-awareness-agent-context-ona-v1.md` — D-SAG-4, research: addressable software context to cut model-visible tokens. **Gather-shaped (ruled a violation 2026-10-16):** its two-hop step tests `EqU32Via` first.
- `software-awareness-agent-context-deferred-contracts-v1.md` — D-SAG-4 appendix, PROPOSAL: identity, freshness and context-protocol contracts.
- `sag-wisdom-frontier-ona-hyperon-v1.md` — D-SAG-3, research only: OpenPsi × Rubikon × Shannon × CARE frontier, three roles kept apart.
- `sag-wisdom-frontier-hard-problems-v1.md` — D-SAG-3.1, research only: four epistemic quantities as masks, truth-maintenance fixtures.
- `rubicon-volition-v1.md` — D-RV-0..9, PROPOSAL: goal → commitment → plan → action → revision as separate records.
- `inverted-temporal-ablation-reasoner-oracles-v1.md` — D-SAG-CF-1, research RFC: counterfactual dependency by removing contributors, compared across reasoners.
- `iam-substrate-sag-dir-sim-v1.md` — D-IAM-SAG-0, RFC: six IAM functions as typed read-only views over dir-sim / OGAR.
- `iam-substrate-frontier-gaps-v1.md` — D-IAM-SAG-1, RFC: witnessed vs absent vs undetermined entitlement, policy evaluation and provider enforcement kept apart.
- `class-method-schema-hotplug-v1.md` — D-CMH-0..12, draft RFC: one per-plug binding composition over `HotPlug` / `Activation`, Quack and R2IL as frontends.
- `class-method-hotplug-falsifiers-v1.md` — D-CMH acceptance suite (CMH-P01..), proposed tests only.

Imported with the history root (`bad63c33`, #1386, 2026-10-07) and never named in this index — not read, status unknown here:
`wikidata-lazy-spine-hydration-v1`, `transcode-extend-core-probe-v1`, `tesseract-rs-transcode-master-v1`, `tesseract-rs-traineddata-gguf-v1`, `tesseract-rs-recodebeam-transcode-v1`, `tesseract-rs-layout-transcode-v1`, `tesseract-rs-ast-dll-codegen-v1`, `sprint-5-through-9-roadmap-v1`, `soa-migration-diff-resolution-2026-06-13`, `soa-centroid-attention-field-synthesis-v1`, `reliability-checklist-arc-v1`, `probe-revision-attention-view-1`, `post-438-integration-options-v1`, `oracle-funnel-probe-v1`, `ocr-probes-v1`, `ocr-canonical-soa-integration-v1`, `measure-64k-axes-v4`, `lance9-datafusion54-upgrade-probe-v1`, `jc-pillars-runtime-wiring-v1-ERRATUM`, `hydrate-crate-hardening-council-v1`, `genetics-probes-v1`, `genetic-research-substrate-integration-v1`, `epistemic-quadrant-materialization-v1`, `dtsc1-thinkingstyle-dedup-spec-v1`, `dialectic-engine-v1`, `deepnsm-v2-coverage-bands-v1`, `deepnsm-morton-comma-facet-v1`, `cognitive-write-roundtrip-substrate-v1`, `cognitive-substrate-convergence-v3`, `cognitive-substrate-convergence-v2`, `burn-ndarray-parity-sprint-v1`, `belief-abi-restoration-v1`, `archetype-scaffold-v1`, `alpha-reason-witness-shader-field-lineage-addendum-v1`, `alpha-reason-witness-shader-field-d-arw-0-audit-v1`, `alpha-reason-witness-shader-field-archaeology-pass-1`, `alpha-reason-witness-cognitive-fabric-v1`, `a3-carrier-v1`, `PhiSpiral256-SoA-cross-system-integration-plan`, `Palette256-3DSB-PhiSpiral-attention-integration-plan`, `3DGS-ultrasound-SaMD-plan`, `3DGS-neuronal-network-4x4-plan`, `3DGS-integration-wiring-plan`, `3DGS-genetics-4x4-fanout-plan`, `3DGS-epiphany-roadmap-plan`, `3DGS-domain-adapter-strategy-plan`, `3DGS-cross-pollination-raw-field-plan`, `3DGS-certified-query-render-plan`, `3DGS-blast-radius-application-map`, `3DGS-SplatShaderBlas-BLASGraph-crosspollination-plan`, `3DGS-PRX12-crosspollination-capstone`, `3DGS-PLAN-INDEX`, `3DGS-Lance-Arrow-storage-plan`, `3DGS-HHTL-datalake-traversal-plan`, `3DGS-Cesium-feature-mapping-plan`, `3DGS-Cesium-BindSpace4-headstone-exploration`, `3DGS-Blender-transcode-crosspollination-plan`, `3DGS-4x4-cognitive-shader-integration-plan`, `3DGS-3D-Tiles-runtime-plan`


## 2026-10-16 (3) — wcoj-closing-atoms-v1 — the exact cyclic existence mask: two closing atoms → `.claude/plans/wcoj-closing-atoms-v1.md`

> **⛔ THIS IS A VIOLATION. IT READS A VALUE AT A POSITION TAKEN FROM ANOTHER LANE'S VALUES (GATHER / FOREIGN LANE / PREIMAGE HOP). GATHER IS FORBIDDEN (2026-10-16). DO NOT BUILD FROM THIS. THE CORRECT PLANS ARE [`d-holo-h14c-thought-first-v1.md`](../plans/d-holo-h14c-thought-first-v1.md) AND [`d-holo-h14d-logic-mask-read-v1.md`](../plans/d-holo-h14d-logic-mask-read-v1.md): `Thought(t)[T_a[i] : T_b[i]]` — THE PAIR SITS AT THE SAME COORDINATE; THE JOIN IS THE LAYOUT.**

**Status:** RATIFIED SPEC (5+3 council); not authorized. D-ASM-11A, D-ASM-11B.

- Part A `Pred::EqU32ViaLane`: comparison through an address lane, three-valued, O(1) per row; functional relations.
- Part B `MaskOp::RunsMeet`: EXISTS over two sorted runs, gated beside `Gather`, Semijoin's NULL rule, order checked at validate; n:m relations.
- Council record: entry `2026-10-16-wcoj-closing-atoms-council.md`.

## 2026-10-16 (2) — quack-multitable-bind-v1 — one bind path for joins, shared by MeTTa bodies and SAP → `.claude/plans/quack-multitable-bind-v1.md`

> **⛔ THIS IS A VIOLATION. IT READS A VALUE AT A POSITION TAKEN FROM ANOTHER LANE'S VALUES (GATHER / FOREIGN LANE / PREIMAGE HOP). GATHER IS FORBIDDEN (2026-10-16). DO NOT BUILD FROM THIS. THE CORRECT PLANS ARE [`d-holo-h14c-thought-first-v1.md`](../plans/d-holo-h14c-thought-first-v1.md) AND [`d-holo-h14d-logic-mask-read-v1.md`](../plans/d-holo-h14d-logic-mask-read-v1.md): `Thought(t)[T_a[i] : T_b[i]]` — THE PAIR SITS AT THE SAME COORDINATE; THE JOIN IS THE LAYOUT.**

**Status:** PROPOSAL; nothing built. D-QMB-0..5.

- `Binder` gains a default `addresses(table, field)`; `Draft::via(field)` scopes predicates to the addressed table; `bind_joined` returns the `Query` plus the `Foreign` slot layout it assumes.
- Every hop conjoins the target's live plane as a `Semijoin`, so a deleted or dangling target is a known FALSE.
- v1 binds `=` on coded foreign fields only; `<>`, `I32` and optional foreign fields are refused until pinned; cyclic and n:m bodies wait for the council-p7 predicates.

## 2026-10-16 — d-holo-h14d-logic-mask-read-v1 — C's own operation: logic → address mask → masked read → terminal → `.claude/plans/d-holo-h14d-logic-mask-read-v1.md`

**Status:** PRE-REGISTERED; not run.

- Four stages in order, each shrinking the next: relalg symbolic reduction (no data), address materialization over presence planes (64 per word), Lance 13 read pruned by `R`, terminals.
- C only. No B, S or M arm: the row-first comparisons of H14/H14b are withdrawn (#1569).
## 2026-10-15 — d-holo-h14c-thought-first-v1 — thought-first positional reads, Hamming presence and Lance 13 masked I/O → `.claude/plans/d-holo-h14c-thought-first-v1.md`

**Status:** PRE-REGISTERED; nothing measured. D-HOLO-H14c, -1 … -6.

- Replaces the row-reconstruction question of H14/H14b (arm M withdrawn) with: given thought, operands and Cartesian address, which accesses are unavoidable. `Thought(t)[Table(a)[i] : Table(b)[i]]`.
- Point projection, presence populations (mask-risc AND/OR/XOR/Count) and explicit terminal rows measured apart; tables consulted must equal the requested lanes, independent of the touched tables.
- Memory/fragmentation of 1 MiB positional tables (lazy, eager, sparse); Lance 13 `with_row_addr_prefilter` bytes_read vs unmasked; coordinate identity across append/delete/update/compaction with stale maps refused.
## 2026-10-15 — metta-datalog-assimilation-v1 — Hyperon/PeTTa/MeTTa atoms assimilated into a Datalog-AST · NAL · R2IL · ONA-shaped substrate, MeTTa as oracle → `.claude/plans/metta-datalog-assimilation-v1.md`

**Status:** PROPOSAL; D-ASM-0 only (plan + inventory `.claude/research/2026-10-15-nars-metta-ce64-mapping-inventory.md`). Umbrella over D-MTP-2/3/5/6, D-RA-3/4, D-NALP-4/5/7; adds D-ASM-1 binder, -2 join-as-preimage, -3 bag terminal, -4 LanceSpace + three-way harness, -5 ONA-shaped 64×u8 compound-term tenant, -6 rule catalogue as data, -7 mining seam reserved. `/5plus3` before non-probe code.

- One Datalog AST as relalg values, two front ends (Hyperon's own `SExprParser`, `Narsese.rs`); atoms keep their meaning, `Space` is the only seam, execution beyond Datalog stays in Hyperon as the oracle.
- No new byte without an insufficiency proof; multiplicity is a terminal; recursion is d′ outside the engine; argument-order of truth functions is an engine tag (OpenNARS vs ONA/PeTTa differ).
- Kill conditions: dedup instead of bag; a differing answer re-pinned; a ported interpreter; any atom meaning changed.

## 2026-10-14 (2) — metta-polyfill-v1 — Hyperon/MeTTa as a front end over the masking-algebra polyfill → `.claude/plans/metta-polyfill-v1.md`

**Status:** PROPOSAL; D-MTP-0 (map + measurements), D-MTP-1 (join probe, measured), D-MTP-1b (range hop, measured) and D-MTP-6 (datafrog oracle) done; D-MTP-2..5 not authorized.

- MeTTa is a declaration IR, not an execution IR: the Datalog subset lowers through `lance-graph-relalg` → R2IL → mask-risc; everything else stays in Hyperon's interpreter.
- Seam: a named `LanceSpace` implementing `hyperon_space::Space`; `ModuleSpace` splits conjunctions, so `&self` is not the seam.
- Measured PeTTa (SWI-Prolog) near-linear, Hyperon superlinear (anc_800: 0.42 s vs 417 s); new trie panic at ≥ 1,024 children.
## 2026-10-14 (2) — wal-shootout-v1 — `LanceCycleWriter` vs the lancedb 0.40 MemWAL write path → `.claude/plans/wal-shootout-v1.md`

**Status:** MEASURED (D-WAL-1, D-WAL-2, spec cross-check; D-WAL-3 truncated at 27.5 min by a container restart). Feeds D-LNC-7 without deciding it.

- Same logical cycle on both arms (frame + landing + image rows); M adds a `pk` column for MemWAL.
- D-WAL-1 validation: SIGKILL atomicity (sweep must bracket the boundary), acknowledged ⇒ durable (read before and after writer replay), idempotent resubmit, read horizon.
- D-WAL-2 cost per cycle and per row at N = 64 / 1,024 / 8,192; D-WAL-3 60-minute soak per arm with a CSV sample every 30 s.

## 2026-10-14 — d-holo-address-indexed-algebra-v1 — falsifiers H1, H5, H6 for the address-indexed algebra → `.claude/plans/d-holo-address-indexed-algebra-v1.md`

**Status:** PRE-REGISTERED; nothing measured.

- Tests the D-HOLO-0 candidate: bounded parallel evaluation of coordinate-aligned constraints across up to 64 thought branches with no query-time intermediate relations.
- H1 K-branch scaling (mask-risc per-branch and gate-once arms, a positional-popcount arm outside the contract, a snapshot baseline); H5 coordinate-native vs coordinate-crossing (prefix count, one identity's perspectives, reverse `memberOf` by scan vs maintained inverse with build and update cost); H6 closure of prefix/Morton-box restrictions as interval sets vs masks vs value sweep.
- Every input mask's construction is charged; work avoided is measured in coordinates examined; a `Range` needs a layout-order witness and gets an adversarial permuted run.

## 2026-10-13 (2) — relalg-v1 — relational algebra over coordinate populations, rewritten before it runs → `.claude/plans/relalg-v1.md`

**Status:** D-RA-1 MEASURED (prototype crate); D-RA-2..4 PROPOSAL. A prototype for D-CMR, not a competing IR.

- `Rel` describes a row set of one table; `normalize` applies De Morgan, unit/zero, complement, value-interval fusion per lane, interval union and absorption to a fixpoint; `∅` and (for a count) `U` are answered without a program; everything else lowers through R2IL over `FoldDialect`.
- Measured: == row oracle on 400 generated descriptions × 5 measures; four comparisons on one lane 8 → 2 mask-risc ops; 70/2,000 small descriptions do not fit one fold as written (each negation takes a scratch slot), all fit after the rewrite.
- D-RA-2 moves the rules into the contract set IR (D-CMR-1/-6); Datalog rules as algebra values with names only as codebook labels (D-RA-3) and bound recursion (D-RA-4) wait for it.

## 2026-10-13 (1) — d-cmr-concept-chain-normalization-v1 — preserve the equation, not the intermediate result → `.claude/plans/d-cmr-concept-chain-normalization-v1.md`

**Status:** PROPOSAL D-CMR-0..9, revised to a set-theory IR (see the last bullet). Only D-CMR-0 (plan, board rows) is in the PR; no code, no dependency.

- Methods in a pure chain are unresolved relations; the chain is normalized with proven identities and only the irreducible remainder is compiled. `(a+b)−a` means `a+b` never exists, not a wider accumulator.
- Inventory, read in code: `fold_ranges`, survivor skip, `sql_where`, ternlog fusion, `Lowering::Range` (Count/Any only), `Compiled`, `execute_extent`. Quack never emits an extent; NAL does by hand (127 ns vs 195 µs).
- Path: extent hoisting in Quack (D-CMR-1), lazy binding (-2), fixpoint driver (-3), complement (-4), relational difference `Sum(A)−Sum(A∧B)=Sum(A∧¬B)` (-5), equality-saturation probe only on evidence (-6), benchmark against eager materialization and the row loop (-7).
- Revision (same day): the normalization lives in a set-theory IR in the contract (sets with a universe, interval runs as values, 2-D rectangles, preimage, measures; edges, not content), with an insufficiency proof in §3.1. Measurement levels: geometry (no row read), optics (fused filter + count, nothing written), etch (materialize). Path recut to D-CMR-1..9. Reverses point 3 of the concept-chain rule.
- Revision 2 (same day, aligned with the eight-point ruling): the set IR is the shared semantic domain of normalization, not a frontend syntax; Quack's `Filter` stays home for Quack compositions, NAL stays on R2IL; shared are the rules, their preconditions and costs. The IR describes and never executes (enforced by a test). Lowering in core, algebra in the contract.
- Corrections to the 2026-10-12 entries below, made by #1524 (D-CMR-RESET); code is on `backup/session-011BMJ-2026-10-12`:
  - (6) sag-capstone-alignment: both `ProposedMethod` anchors are gone (`glove-parity::awareness::Candidate`, `glove-parity::method::EffectClass::Propose`). The name and the two shapes stand; the anchors are re-decided with the D-CMR rebuild. Not the Cohen's-d `EffectClass` in `lance-graph-cognitive`, which is unrelated.
  - (5) sag-reflexive-cognition: `MethodTable` and `SoftwareGraph` are no longer shipped; nothing in that plan can reuse them until the rebuild.
  - (4) software-awareness-graph: withdrawn with the whole method layer; D-SAG-1-0..6 are Withdrawn on `STATUS_BOARD.md`.

## 2026-10-12 (6) — sag-capstone-alignment-v1 — one alignment over the six SAG research PRs (#1510, #1511, #1512, #1513, #1515, #1517) → `.claude/plans/sag-capstone-alignment-v1.md`

**Status:** CURRENT-CONTRACT for naming and vocabulary; nothing built.

- `ProposedMethod` is canonical (rewrite shape on `awareness::Candidate`, action shape on `EffectClass::Propose`); six aliases retired; scheduler selection renamed `SchedulerDecision`.
- One four-state status (Witnessed / Refuted / Undetermined / Conflicted) maps the five PR vocabularies; unread is never missing.
- Stale claims listed (second hop refused, defects A/B unverified); contradictions on Ruff's role, ONA pin and execution-class names resolved.

## 2026-10-12 (5) — sag-reflexive-cognition-from-1509-v1 — source-backed SAG self-querying, cognition/attention controls and safe optimization proposals → .claude/plans/sag-reflexive-cognition-from-1509-v1.md

**Status:** PROPOSAL D-SAG-5-0..10. Only D-SAG-5-0 documentation is in this PR, based on merged #1509.

- Reuses shipped MethodTable/SoftwareGraph/Quack one-hop behavior, compiler tiers, source seals and H1 cost/refusal ledger. Two-hop, persistence and applying optimizations remain blocked or queued.
- Source-indexed .arxiv excerpts connect Wang/ONA internal events, Hyperon reflexive reasoning and affective modulators, BALD vs noise, Miner surprise, metagraph fold laws, evidence fusion/fission and egg rewrite certificates.
- Claude Code prompt demands exact source/answer parity, context-token measurement, independent epistemic and attention ablations, and explicit refusal on unsupported semantics. Functional Emberglow, Steelwind, Woodwarm and Velvetpause labels authorize no CE64 bit change.
- No runtime feature, second IR, self-certified result, automatic code mutation, new opcode or schema is created.

## 2026-10-12 (4) — software-awareness-graph-v1 — the software's own methods, programs and evidence as graph rows → `.claude/plans/software-awareness-graph-v1.md`

**Status:** MEASURED for one concept's methods (D-SAG-1-0..3 and D-SAG-1-5 in the PR); D-SAG-1-4 and D-SAG-1-6 queued.

- A `MethodTable` projects to typed rows (class, method, field, condition, fold, law, program, primitive, lowering, refusal, claim, capability, test). Each row has a tier (declared / derived / compiled / verified / hypothesis) and a provenance.
- The edge table is a Quack table: dependency questions are Drafts lowered and run on mask-risc. Validation is the compiler's verdicts recorded as edges.
- H1 (fuse a predicate into `MaskedSumI32`) comes from the rows. Measured gap: 1.6–1.8× against a single-pass scalar reference on two tiers. Missing: `Pred` fusion and a sum `FusedFold`.
- First blocker: multi-hop questions need a relation carrier, not a mask fed between programs.
## 2026-10-12 (3) — gremlin-composable-algebra-v1 — Gremlin steps as typed building blocks of ClassId methods → `.claude/plans/gremlin-composable-algebra-v1.md`

**Status:** MEASURED for one population (D-CMH-G1-0..3 shipped in the PR); D-CMH-G1-4..5 queued.

- A method names another: predicate methods (`MethodBody::Select`) referenced by `Cond::Method`, inlined at preparation; no call at run time.
- Typed Gremlin steps (`V/has/where/values/dedup/count/sum`) compose into a method body under #1311's anchor rule; hops refused until the glove declares a relation carrier.
- Gremlin-shaped declarations load as text at run time; effects are refused at load.
- Vocabulary matrix over TinkerPop 3.7.7: next lever is a relation carrier in the glove (a binding), then the ordered-key family.

## 2026-10-12 (2) — nal-polyfill-v1 — `NAL::narsese()` as a polyfill over R2IL procedures and mask-risc → `.claude/plans/nal-polyfill-v1.md`

**Status:** PROPOSAL (D-NALP-0..11). Only D-NALP-0 (this plan); each wave is gated on the one before.

- Applies the D-SQLP rules to Narsese: NAL operations are procedures over existing R2IL fold calls; an `ogar-nal` byte only with an execution-level insufficiency proof.
- Maps five components side by side: `lance-graph-mask-risc` (engine), `lance-graph-quack` (relational front end), `lance-graph-r2il` (`FoldDialect` + procedures), `ogar-nal` (new vocabulary), `lance-graph-nal` (new Narsese front end).
- Revision needs no new primitive if deltas store the evidence weight `w`: `GroupCrossPowerSumsI32` gives `Σw` and `Σw·f`. The one expected new capability is a per-row truth law into a lane, shared with SQL nullable arithmetic.
- Binding goes through a declared ClassView reading; the query's `WideFieldMask` decides which lanes are touched and doubles as the RBAC projection.

## 2026-10-12 — ce64-hypothesis-layers-v1 — 64 hypothesis layers over an immutable address, validated against literal Narsese → `.claude/plans/ce64-hypothesis-layers-v1.md`

**Status:** PROPOSAL (D-HL-0..9). D-HL-0 (documentation) only; every later item waits on its decision (D-HL-1) or its probe.

- Plateau first: `.claude/knowledge/ce64-reasoning-substrate-plateau.md` maps the design onto what exists (ISA contract, Alpha overlay/tunnel, split-tunnel append, D-GSO, D-RPF, Staunen probes, NAL oracles) and lists 8 design-vs-code conflicts.
- First probes: merge-on-read vs in-place revision (D-HL-2) and a per-delta evidential base as the independence test (D-HL-3), both beside the D-RPF-P5 harness.
- Validation is a parallel run against pinned OpenNARS, scored with `jc::reliability` (D-HL-4).

## 2026-10-12 — policy-baseline-integration-v1 — GPO, Intune and Linux baselines in one view → `.claude/plans/policy-baseline-integration-v1.md`

**Status:** PROPOSAL (D-PBL-0..7). Nothing past D-PBL-0 until the operator picks the canonical setting key, the home crate and the Linux source.

- Keeps three questions apart: configured (policy object), assigned (links, filters, group assignments), observed (per-device state). GPO has no central observed state, so a GPO column never shows drift.
- Read-only encoders in `ogar-ad` / `ogar-az`; the GPO↔CSP mapping is read as published data; assignment resolves over the dir-sim directory.

## 2026-10-11 (4) — sql-polyfill-r2il-v1 — SQL() as a polyfill of R2IL procedures over mask-risc → `.claude/plans/sql-polyfill-r2il-v1.md`

**Status:** PROPOSAL (D-SQLP-0..8). W1–W3 authorized; nothing from W4 on until the D-SQLP-3 benchmark clears its pre-registered threshold.

- SQL operations become `ogar-loco` `PROC_DEF` bodies over R2IL fold-reading calls; no new opcode and no meta layer (loco already nests via `PROC_DEF`/`PROC_CALL`).
- `FoldDialect` moves from a probe test file into a `lance-graph-r2il` crate; mask-risc stays the only engine.
- Declared queries compile to Rust at build time (the only "compile time" mode); ad-hoc `sql()` text runs interpreted at mask-risc's per-tile cost.
- quack, lance-graph-java `plan_eval` and the SAP binder lower through the procedures, gated on byte-identical `Program`s; Java's `sql()` is one Panama call with Valhalla value records.

## 2026-10-11 (3) — key16-contiguous-match-v1 — a contiguous fast path for the 16-byte key match → `.claude/plans/key16-contiguous-match-v1.md`

**Status:** PROPOSAL (D-KEY16-0..5). No kernel change authorized until the D-KEY16-2 probe clears its pre-registered threshold.

- `ternary_match_strided16_to_mask` gathers every 16-byte key with two scalar loads even at stride 16, where one `U64x8` load holds four keys; the plan adds a facade-only stride-16 path and measures an AVX-512 gather for wider strides.
- Parity coverage first: the 16-byte kernel is absent from ndarray's `simd-masking-parity`, so no backend other than the in-crate tests checks it.
- The Rust 1.99 `u128`-in-vector-register `asm!` path is rejected with its reason (one key per instruction vs eight halves per `U64x8`).
- Consumers (mask-risc, quack, dir-sim `subtree`) change no code; lance-graph-java does not call the kernel.

## 2026-10-11 (2) — dir-sim-persist-v1 — a dir-sim history that survives a restart (W-3) → `.claude/plans/dir-sim-persist-v1.md`

**Status:** ACTIVE (D-DSP-0..3). Consumer ask: HubSPO-rs handover W-3.

- The persisted form is the store's inputs (root observations, dictionary in id order, versions verbatim, tags, verdicts), never the derived snapshot lanes.
- `lance-graph-dir-sim` stays free of I/O; a separate crate writes the image to Lance.

## 2026-10-11 — concept-labels-hotplug-v1 — labels of a concept, pulled through the plug → `.claude/plans/concept-labels-hotplug-v1.md`

**Status:** ACTIVE (D-LBL-0..5). Operator DECISION 2026-10-11: labels are ontology data in `ogar-vocab`, pulled through `hotplug.rs` only for plugged concepts; every language now, a non-breaking per-consumer spec later; customer binaries activate at build time; `0x0103` German preferred "Zeiterfassung".

- Rows `(concept u16, BCP-47 tag, role, text)`, a concept × language `LazyLock` index, `Activation::with_labels` (additive, like `with_register_laws`).
- Carries two corrections: the source-id mapping lives in the consumer's plug, not in OGAR port tables; capabilities carry no consumer list.

## 2026-10-10 (2) — v3-mandatory-hotplug-reading-v1 — the reading comes from the plug, never from the classid value → `.claude/plans/v3-mandatory-hotplug-reading-v1.md`

**Status:** ACTIVE (D-HPR-0..6). Operator DECISION 2026-10-10: V3 mandatory, hotplug.rs + OGAR plug-and-play is the only reading path, lockstep deprecated, concepts are immutable addresses and language names are labels.

- Retires `classid_read_mode` / `BUILTIN_READ_MODES` (selects V3 by the `0x1000` marker; V1 fallback for unknown ids) in six waves; stored `0x1000` keys stay readable.

## 2026-10-10 — cross-glove-business-parity-v1 — Odoo × SAP over one Quack algebra → `.claude/plans/cross-glove-business-parity-v1.md`

**Status:** PROPOSAL (D-XGP-0..7). No code authorized. Addendum to `.claude/plans/sap-glove-quack-v1.md` (baseline, committed verbatim; W0–W6 preserved). **Corrected same day (plan §C):** the contract bullet below is superseded. The landing is shipped `OntologyRegistry` attribute rows plus a CATS `impl Binder` (missing) behind a registry front; no new contract module.

- Landing contract: a versioned canonical field basis per concept + one graded pivot per glove (`Exact / Converted / Hypothesized / Unsupported`), executed as ONE Quack `Query` over a canonical-order view of borrowed lanes.
- `Binder` is the seam; `Registrar` is not (name + width only, no production impl).
- One W1 correction: `Pivot` starts in `lance-graph-contract`, because Odoo is the second consumer and may not depend on an SAP crate.
- Behavior parity for SAP is UNPROVEN: no SAP runtime evidence exists. Handoff: `.claude/handovers/2026-10-10-cross-glove-odoo-session-handoff.md`.

## 2026-10-08 — resident-projection-fold-mask-v1 — mask × fold × CE64 register over projections of resident bytes → `.claude/plans/2026-10-08-resident-projection-fold-mask-v1.md`

**Status:** PROPOSAL (D-RPF-0..8). No code authorized; probes and measurements first.

- Three readings of one resident `NodeRow`, kept apart: mask (admissibility), fold (one terminal), register (one CE64 instruction).
- CE64 field predicates and recipe eligibility as ternary-pattern masks over strided projections, no extracted lane.
- Exact read-set dedup keyed by `isa::contracts` plus handle context (cohort for W, classid for Epi5 and palette).
- Population revision as one `(Σw, Σw·f)` fold waits on four decisions and files one T1 gap; mask-risc never executes CE64 instructions.

## 2026-10-06 — global-sudoku-replayable-orchestration-v1 — recipe 0..63 as the deterministic policy over a hydrated 64k field → `.claude/plans/2026-10-06-global-sudoku-replayable-orchestration-v1.md`

**Status:** PROPOSAL / architecture map (D-GSO-0..8). No code, no bit allocation, no write path authorized.

- Layers kept separate: physical, semantic, algebraic, kinematic, epistemic, orchestration, observational, durable.
- Entropy is search pressure, 59..60 are topology, 61..63 are permission; none is a truth score.
- Proof sequence P0..P8 = D-GSO-0..8; P1 is #1344.

## 2026-10-03 (2) — population-law-crosscheck-v1 — which execution law survives two independent witnesses → `.claude/plans/population-law-crosscheck-v1.md`

**Status:** ANALYSIS (D-PLX-0..1). No code. Revises three #1311 conclusions (second fan-out, G4, `values()` modelling).

## 2026-10-03 — frontend-parity-witness-v1 — SQL, Cypher, Gremlin, SurrealQL on one population algebra → `.claude/plans/frontend-parity-witness-v1.md`

**Status:** MEASURED for SQL ↔ Gremlin (test-only witness in `lance-graph-quack/tests/gremlin_parity.rs`); analysis for Cypher (#1306 plan) and SurrealQL (AST). D-FPW-0..4. No production code.

- Gremlin and SQL meet at the same `Query` value; execution equals DuckDB and a bulk oracle.
- Anchor rule: functional hop keeps the anchor; one fan-out re-anchors on the path population.
- Five gaps pass the two-witness rule; the two that decide traversal are #1308 (a) and (b)/(d).
- Input for #1306 D-CML-2: RF-BAG is broader than the semantics require.

## 2026-09-30 (2) — deepnsm-v2-lexical-address-v1 — a word is a 16-bit address into a versioned, baked COCA codebook → `.claude/plans/deepnsm-v2-lexical-address-v1.md`

**Status:** PROPOSAL (D-LXA-1..4), ratified v3 by a 5+3 council. No code authorized.
D-LXA-3 is blocked on the operator escalation `ISS-LXA-ALPHA-FIT`. Harvested from PR #1303
(`deepnsm-v2-cam96-pairwise` v1–v5, closed unmerged). The v1–v5 plan files are not
carried; they remain on branch `claude/brave-mayer-65y3cy`.

- **Six words per facet.** Each `[a,b]` is one 16-bit address into an immutable,
  versioned lexical codebook. It is not two poles and not an embedding slice.
- **Relations are driver-supplied** through the Fisher-z LUT.
- **Three COCA references** (4096 / 5k lemma / 20k academic) are measured as neither
  nested nor aligned: only 4 of 4,264 shared words keep their ordinal (ordinal 0 counted). Reading across
  references is refused.
- **The COCA bake** has two tables: an identity table `(lemma, PoS, lemma_evidence)`
  and a surface-form table `(form, reading, f)`, all u8, built offline. Nothing is
  counted at runtime. `f` and `lemma_evidence` are two statements, not a truth pair.
- **Two keys:** `WordId` (surface form, existing) and `LexicalAddress` (reading, new),
  joined by `readings(WordId)`.
- Carries `ISS-CE64-EMIT-INVERSE-BIT2-DISAGREE`.
## 2026-09-30 (1) — cypher-mask-lowering-v2 — Cypher on masks as a fork-owned replacement behind one switch → `.claude/plans/cypher-mask-lowering-v2.md`

**Status:** PROPOSAL (D-CML-0..10, 3b, 5a), ratified v3 by a 5+3 council. No code
authorized. Partly supersedes
`cypher-mask-lowering-v1.md`.

- **New crate** `lance-graph-cypher-mask` reuses the upstream parser, semantic
  analysis and logical plan through their public API. Zero edits to upstream files.
- **Outcomes** are `Answer` or `Refusal(reason)`. v1's `Split`/`Grace` are removed:
  there is no DataFusion fallback on our surface.
- **One switch** `Route {Mask, Upstream}` chooses a whole engine per consumer, never
  one query at a time.
- **Hops** read relations stored in the row through a **declared** carrier, never an
  external edge table. Traversal counts nothing.
- **Two STOPs before any hop runs:** no contract reading of an in-row field is a row
  pointer yet (D-CML-3b, contract-first), and mask-risc/ndarray read row bytes only
  through four strided ops (D-CML-5a, substrate-first). The same gap blocks ordered
  compares and value aggregates, so D-CML-4 starts with equality/facet predicates.
- **Census:** 113 of 303 Full under an empty config (37.3 %); #1305 reports 70 of 313
  once path multiplicity is classified. Neither is a bound on v2. Everything else is
  refused.
- **Harvested from #1305** (closed unmerged): six facts in plan §12; its classifier is
  not ported.
- **Open:** DataFusion stays in the build graph through the `lance-graph` dependency
  (OQ-CML-1); where the relationship declaration lives long-term (OQ-CML-2); self-hop
  vs `Foreign` planes (OQ-CML-4). The witness-loci relative hop is deferred (D-CML-6).

## 2026-09-30 (7) — deepnsm-v2-cam96-pairwise-v5 — §11R: the socket is an observation contract, not an instruction set (revises (6), after #1305) → `-v5.md` §11R

**Status:** revised, spec only. #1305's committed findings decide it:
- a mask is support, not bag (2-hop `count(*)` 4 vs popcount 3);
- a forward chain is the exact support of the terminal only;
- DataFusion counts walks (5 vs trail 4);
- `consumer_semantics()` names five carrier kinds.

The stable socket is therefore population · relation (a population with two index lanes, not a fourth primitive) · step(observation) → answer or `Insufficient`. mask-risc's MASK · TRANSPORT · REDUCE become lowering vocabulary below it. One directed hop lowers to ONE existing mask-risc `Program`, and the five #1305 kinds map onto its five observations exactly at k = 1.

Frozen as law: a carrier crosses a boundary only if sufficient for every promised observation; path semantics is explicit; zero means false only inside a declared `(space, epoch)` domain; rendering is outside computation. Measured violation of the last-but-one: mask-risc's zero fallback plus length-only foreign checks (`ISS-MASK-RISC-ZERO-FALLBACK-IS-NOT-EVALUATED-FALSE`).

The `ScatterOrU32` prohibition is not relaxed; the condition for a future relaxation is recorded. `CausalEdge64` stays above: a value lane, not a relation. Next PR: quack observation types + the existing doc⋈line⋈partner DuckDB oracle.

## 2026-09-30 (6) — deepnsm-v2-cam96-pairwise-v5 — §11: the execution socket under the lexical substrate (D-CPW-15) → `-v5.md` §11

**Status:** ruled, spec only. The socket the lexical/cognitive stack lowers into already exists: `lance-graph-mask-risc`'s IR (`Program`, `Planes`/`LaneRef`/`Foreign`, `Value`/`Out`). `lance-graph-quack` is the DuckDB-shaped surface ABOVE it, not the ABI. The proposed six verbs reduce to three families already in the IR: MASK, TRANSPORT (`Gather` / `ScatterOrU32` / `EqU32Via` / `GroupKey::Via`) and REDUCE (one terminal). SELECT would be the forbidden `SelectionVector`; multi-hop traversal is OPEN. `CausalEdge64` crosses as a borrowed `u64` lane (`edges_raw()`), bit-preserving; its feature-gated layout stays above the line. Firewall: mask-risc depends on `ndarray` only, through `ndarray::simd`. Falsifiers G-SOCK-1..5: exact equality holds because the IR is integer-only. Measured gap: `MatchU64` is exercised only at bits 12–15. Open: Arrow `ListArray` needs a segment view (`ISS-MASK-RISC-HAS-NO-SEGMENT-VIEW`).

## 2026-09-30 (5) — deepnsm-v2-cam96-pairwise-v5 — CORRECTION 3: `CausalEdge64` IS the ALU register → `-v5.md` § ⊘ CORRECTION 3

**Status:** not a reference, lens, record, carrier, or word container. v5's §3.2 lens framing and §3.4 L-2 "triple edge carries needles" wording struck. Same commit: the live doc comments that called it a "baton edge" (`mailbox_soa.rs`, `backing.rs`, contract `cognition/{cascade,advance}.rs`), `dto-soa-savant.md`'s "via the Baton handoff", `docs/GENETIC_RESEARCH_VIA_STACK.md`, a `CausalEdge64` row in the worker-guardrails vocabulary, and a ⊘ note on `deepnsm-v3-convergence-v1.md`'s "1-byte refs" row. Residue left in code: `TD-CE64-REGISTER-FRAMING-RESIDUE-1`.

## 2026-09-30 (4) — deepnsm-v2-cam96-pairwise-v5 — CORRECTION 2: `[a,b]` is a word's 16-bit lexical address, not two poles → `-v5.md` § ⊘ CORRECTION 2

**Status:** the unit of representation is pinned. Six lexical slots per 96-bit payload; each two-byte address resolves to a word's declared reading (lemma + PoS) in an immutable, versioned lexical codebook (`ReferenceSet`); the driver supplies the relational reading, Fisher-z calibrated. Embeddings are an optional comparison instrument, never the runtime intermediary; embedding reconstruction is not an acceptance criterion. The artifact check that forced this: nothing assigns a word two needles (COCA CAM-PQ gives six, bgz17 `nearest` gives one; "(nearest : second-nearest)" was v1's invention). **First regression = G-LEX:** exact lexical address resolution, lemma/PoS survive, no cross-read across codebooks.

## 2026-09-30 (3) — deepnsm-v2-cam96-pairwise-v5 — RETRACTED-IN-PART by operator ruling, same day → `-v5.md` § ⊘ RETRACTION

**Status:** the embedding-slice half of v5 (§3.1–3.3, the word-register half of §3.2, D-CPW-0/3/4/12) is STRUCK. *"We don't want fuzzy embedding of 6 different readings of SPO … no witness … the sentence's deterministic words … no basin identity, superposition of 2 needles … not rails … 6 words each represented as LUT … a word is spatial perturbation LUT."*

**The design:** one calibrated COCA `palette256` codebook; a word = one pair `(a:b)` = two needles superposed = its cell in the 256×256 LUT; a facet's 12 bytes = six words of the sentence; relations = LUT reads between cells (the p64 `CognitiveShader` over the bgz17 semiring, the perturbation field around the cell — `cognitive-shader-driver` is the machine); meaning in the ClassView.

**Kept:** F23 three references + `ReferenceSet` (D-CPW-14), `self_code` as the basin's own identity (D-CPW-7), the COCA prior (D-CPW-9), register-F (D-CPW-13), lemma routing (D-CPW-11), the Fisher-z LUT into the contract (D-CPW-1 — now the representation itself). D-CPW-2 and -10 re-scoped to the word-cell.

**Open:** how the codebook assigns a word its two needles — read from the artifact, not designed in a plan.

## 2026-09-30 (2) — deepnsm-v2-cam96-pairwise-v5 — RATIFIED by the second 5+3 council → `.claude/plans/deepnsm-v2-cam96-pairwise-v5.md`

**Status:** RATIFIED v5. Supersedes `-v4.md` (Phase-0 spec) and v3 §3 / §6.3 / §7 decision table. D-ids re-minted as `D-CPW-*` (the `D-C96P` family never matched the D-id pattern).

**Why a second council:** three operator rulings after v3 — no materialized point and no cosine; the readings are `CausalMask` 2³ projections selected by the rung ladder; the `6×[a,b]` code is a content-blind facet of the 512-byte row — plus the COCA-fixed-points mandate and the three-reference-set ruling.

**What v5 settles.**
- The identity is `[a,b]` = (nearest, second-nearest), two full palette bytes per subspace, in the row's **second facet** (bytes 16..32), read as `NeedlePair` by ClassView election. Not the key (uniqueness), not `self_code` (the basin's own identity, F25).
- Similarity = Fisher-z table reads over the active planes (O, S, and the spread `P` as a similarity of spreads), one shared gamma, `Z_SELF = 127` by address. No slerp, no cosine.
- The masks are an escalation cascade `O → PO → SPO` (a PROPOSAL, D-CPW-12 — `causal_mask_bits` reaches no distance call today). v3's B rejected (a coordinate, not an address); M/M−j carried `t` and survive only as the G-T lane arm.
- COCA levers: `f` = a reading's share among its surface form's readings, `c` from `ln(1+freq)`; triple edges carry the parsed words' subspace-0 needles with the p64 semiring = `T_0`; register-F is routing, not meaning; lemma routing Blocked (no text→loci producer).
- **F23 three references** (COCA4096 / COCA5K_LEMMA / COCA20K_ACAD), `ReferenceSet` in every reading contract, an explicit `(lemma, PoS)` correspondence artifact, gate G-REF. Measured: 3 of 4,264 shared words keep the same ordinal across the 5k and the 20k; 116 5k lemmas are absent from the 20k. The Tigris academic artifact is a vocabulary carve, not a trained codebook.

**Authorized:** D-CPW-1 (codec move). Queued: D-CPW-2, -6, -7, -9, -14. Everything else Blocked on the embeddings (Q3) or on those.

## 2026-09-30 (1) — deepnsm-v2-cam96-pairwise-v3 — RATIFIED by the 5+3 council → `.claude/plans/deepnsm-v2-cam96-pairwise-v3.md`

**Status:** RATIFIED v3. Supersedes `-v1.md` and the council draft `-v2.md`, which are kept as the record.

**The reading.** It is the operator's merge **M**:
- byte 0 = the needle `a`;
- byte 1 = `(j : t)`: the `j`-th fixed neighbour `b` of `a`, and the position `t` along the arc a→b.

It unifies the resonance reading (`r_a`, `r_b`) and the segment reading (`φ = arccos T(a,b)`) through `t = θ_a/φ`. The earlier readings A (2-NN pair), B (Fisher-z values) and D (the table dual) are measured as M's ablations, under a pre-registered decision table.

**Similarity** is the exact reconstruction cosine from Gram cells and norms, which is the baseline metric itself.

**Gating.**
- G1's bar is an in-harness retrained 12-axis control.
- Only D-C96P-0 (the harness) and D-C96P-1 (the codec move) are authorized.
- The rest waits on the embeddings (Q4) and on operator Q1–Q5.

## 2026-09-29 (3) — deepnsm-v2-cam96-pairwise-v1 — Cam96 from twelve independent axes to six pairwise rails → `.claude/plans/deepnsm-v2-cam96-pairwise-v1.md`

**Status:** SPEC v1, PROPOSAL. No code authorized; `/5plus3` before any wave.

**The problem:** the shipped Cam96 quantizes 12 unrelated 8-d halves and sums
12 distances (`space.rs:195-272`). That is twelve indices, not the
`6 × (u8:u8)` relations the facet plan and the needle/pair entry specify.

**The change:**
- **Rail:** each of 6 subspaces gets ONE 256-centroid codebook, and a rail
  becomes `(nearest : second-nearest)` in that codebook. Byte 0 alone is the
  48-bit point code. The colon's value is the per-subspace Fisher-z table
  cell, i.e. the neighbourhood's spread.
- **Distance:** in z-space, choosing between three candidates by held-out
  measurement.
- **Consequences:**
  - The Fisher-z codec moves into the contract.
  - New artifact magics and a newtype code gate old from new.
  - The persisted `EpisodicBasin` self-code needs a read-mode marker first.

**Blocked:** the 96-d embeddings the retrain needs are not in the release.

**Open:**
- where the frequency/PoS header lives, given the classid canon;
- the reconstruct choice for `basin.rs`.

Rail order is settled as nearest-first, because G2 and R3 depend on it.

D-ids `D-C96P-1..8`.

## 2026-09-29 (2) — deepnsm-v2-lexical-evidence-consumer-v1 rewritten against the DeepNSM → DeepNSM-v2 migration → `.claude/plans/deepnsm-v2-lexical-evidence-consumer-v1.md`

**Status:** PROPOSAL (D-LXC-1..10). No code authorized. Supersedes entry (1)
below. The plan was rewritten after every claim was re-read in source; the
first version rested on shell searches and missed the migration documents.

- **Library:** unchanged.
- **The one change:** `bible_wave` replaces the forms layer's first-wins with
  a counted pick, keeping the lemma-first rule pinned by `ec50f07b` (F9).
- **Migration context:** the v2 rebuild, the inbound-leg ruling, the V3
  convergence plan, the Morton-comma facet design (PoS and frequency are
  classid-header signals), and the deleted `lexicon.rs` and its
  "first row is dominant" premise, which is false for `word_forms.csv`.
- **Measured:** 25 tag changes within `bible_vocab.txt` under B, 141 if the
  counted pick goes first.

## 2026-09-29 (1) — deepnsm-v2-lexical-evidence-consumer-v1 — first reader of the #1299 lexical evidence → `.claude/plans/deepnsm-v2-lexical-evidence-consumer-v1.md`

**Status:** SUPERSEDED by entry (2) above (2026-09-29). No code authorized. One read method
(`LexicalEvidence::fsm_readings`) plus one caller (`bible_wave::load_pos`,
first-wins today) switched to a counted, named selection rule. FSM input stays
one `Pos` per token. Convergence brief for a second session:
`.claude/prompts/deepnsm-v2-lexical-consumer-converge.md`.

## 2026-09-19 (1) — waben-fold-execution-loop-v1 — from the merged folds to one addressed execution loop → `.claude/plans/waben-fold-execution-loop-v1.md`

**Status:** PROPOSAL. No code authorized; this is the grounded implementation
plan for the operator-supplied Waben fold architecture, written against
`main` `25988f3c` and ndarray `40a71ad`. The loop it sequences: project bytes
through a named lens → fold to an address/range/runs/bounded mask → propagate
locally on a declared six-neighbour Wabe → let the result produce the next
focus → publish only novel alpha effects through the existing owner.

Three seams, in dependency order. **A** — `Planes` (`mask-risc/src/ir.rs:50`)
carries no version, lens or order identity, so a witnessed bound indexes a row
order the executor never attested (`ISS-WITNESSED-RANGE-DOES-NOT-ATTEST-PLANE-ORDER`).
**B** — `exec.rs:566` requires every scratch plane to be `words_for(n_rows)`
and `exec.rs:540` hands that plane to `mask_set_range`, which paints the whole
destination by contract (`simd_masking_ops.rs:1587-1588`); a range therefore
cannot stay a range anywhere inside the IR. The tax is already measured under
another name — D-DMD-P2's "old whole-lane buffer" control arm (34 → 4,620 ns)
IS the production executor's behaviour. **C** (newly named) — `AlphaOverlay`
is hash-and-row shaped (`claimed: Vec<NodeRow>`, 512 B/claim; `at:
HashMap<NodeGuid, usize>`), so publication round-trips ordinal → GUID → hash →
ordinal → full mask at the far end of the same loop.

Dominant census finding: the loop's parts almost all exist, are tested and are
doc-honest, and are **never assembled** — `wave_dispatch::dispatch_thought`,
`AlphaFocus`, `StepMask`, `BatchWriter::cast` → `LanceCycleWriter`,
`CallcenterSupervisor` and `quack::Filter::prefix_facet` each have no live
caller outside tests. The deliverable is an ASSEMBLY, not a construction.

Resolved with no new storage: **rung** = `TemporalPov.rung` (a reader's
coordinate); **track (≤64)** = the 6-bit W-slot palette
(`AttentionMaskEntry.w_slot`); **the six-neighbour tenant** = the second
facet's `6 × (u8:u8)` rail plane, already in the locked LE catalogue (§3) and
already used in that exact shape by ndarray's `hex_tenant_mq_probe`.

D-ids `D-WFL-1..7`. Explicitly NOT authorized: a new carrier enum, registry or
slab; a moving Morton aperture before a closed tile is exact; G8 (named in
three ndarray docs, built in none); any `KanbanActor`-shaped per-cell message.

## 2026-09-18 (1) — d-diamond-1-dual-fold-substrate-v1 — can one 8×2×8-shaped carrier carry both point-peek and population-mask traversal → `.claude/plans/d-diamond-1-dual-fold-substrate-v1.md`

**Status:** ACTIVE (operator-directed 2026-09-18; one probe arc; verdict fixed in
advance as PROVEN / BOUNDED / FALSIFIED). Two rulings locked and shipped first, with
tests before any optimization code: **R1** tile 0 is canon — the whole-facet
`shared_prefix_tiles` lens counted APP_PREFIX before the concept because the LE image
stores `custom` at bytes 0..2; the projection is corrected, the image is not touched
(`ISS-SHARED-PREFIX-TILES-CLASSID-INVERSION`). **R2** the ordering witness — «numeric
projection order over the canonical LE image», «storage-attested, planner-consumed»;
no witness → sweep, false witness → the bound is unavailable. Then four measured
arms over 1M skewed synthetic keys: P1 point (8-tile ancestry, six pair classes),
P2 field (witnessed bound + `mask_set_range` vs `MatchU64` sweep, crossover N),
P3 fold intersection over one ordinal, P4 sealed reader under an open writer.
Explicitly NOT authorized: GridLake landing, address-derived placement, `NodeGuid` /
`CausalEdge64` changes, the JC clippy fix, DAG folding, Hamming folds, value-slab
decoding, planner cost-model work.

## 2026-09-17 (1) — three-carrier-blast-radius-v1 — how far do the three prefix-fold carriers reach, and where do they touch → `.claude/plans/three-carrier-blast-radius-v1.md`

**Status:** PROPOSAL. Read-only census + seam map; gates only, no code
authorized. Arose from `E-THREE-CARRIERS-THREE-FOLDS-1`: an optimization
measured on the bit-plane/nibble side was shipped into the byte-addressed facet
side, where it is 2.1× slower. The defect was a **scope error, not a bad
optimization** — and no gate the workspace runs can see one, because the three
carriers share a vocabulary ("prefix fold", "LCP", "shared depth").

Four passes (type census · fold census · **seams** · outward radius), five
gates (G-EXH / G-FOLD / G-SEAM / G-PROBE / G-ZERO). Pass 3 is the highest-value
one: `mailbox_scan.rs` already consumes two carriers, which is the exact
confusion surface. Explicitly NOT authorized: any carrier-2 rewrite before its
own probe, any carrier-1 change, and any widening of `FacetTier`'s `u8:u8` to
make a mask cheaper (`E-V3-FACET-4-PLUS-12` — the fold adapts to the layout,
never the reverse).

## 2026-09-16 (1) — lance-graph-as-the-modelgraph-v1 — the ModelGraph stops being a transient Rust object and becomes addressed rows in the V3 SoA → `.claude/plans/lance-graph-as-the-modelgraph-v1.md`

**Status:** PROPOSAL (operator-set endgame: *"endgame should be to wire
lance-graph as ModelGraph"*). No code. The document is a SURVEY whose point is
that the chain is **already built except one step**: `ruff_cpp_spo::extract_tree`
→ `ruff_spo_address::mint` (16 B, byte-identical to `FacetCascade`, **no
dependency edge**) → `ogar-from-ruff::mint` → `lance_sink` → `as_le_bytes()`,
all live and unstubbed, stopping at a `Dataset::write` that `lance_sink.rs`
names out of scope in its own words. G-C is that write.

The direction is FORCED, not chosen: no ruff crate may compile against
lance-graph (verified — `lance.graph` appears in `ruff/crates/*/Cargo.toml`
only inside two `description =` strings), so the spine can only be the HOME,
fed across a byte boundary. Matches `assembler-vs-storage-substrate.md`.

Confirms two operator recollections and corrects a third: **two codegen arms**
are `ruff_cpp_codegen` (→ Rust `MethodSig` source) and `ruff_spo_address` (→ the
`(part_of:is_a)` rank-mint) — NOT `ruff_python_codegen`, which is upstream
ruff's `Generator`/`Stylist`. **arm-discovery is the table→SPO arm** exactly as
described (`translator.rs`: ARM confidence → NARS frequency, evidence `m` →
`m/(m+k)`, canonical `TruthU8` = the `CausalEdge64` wire), and it already names
`ruff_spo_triplet::Triple` as its downstream. **JSONML does not exist** in any
of the five repos.

Carries G-A..G-E and waves W1-W4, each with a falsifier. G-E is the
uncomfortable one and is independent of the endgame: **quack has no DuckDB in
its loop at all** — zero dependency, every "DuckDB" in it a doc comment, its
oracles hand-written Rust. What is called parity today is quack ↔ its own
oracle; task #8's DuckDB differential fixtures remain unstarted.

## 2026-09-14 (4) — hexagon-plasticity-v1 — can six learned rails discover local adjacency, and can ARM promote a cue to a path? → `.claude/plans/hexagon-plasticity-v1.md`

**Status:** ACTIVE (W-1 and W0 RUN before landing; §9 carries their results and
§10 the gate they forced. **W1 RUN 2026-09-15 — §11: PROCEED, not PASS** (the overall gate
result) **and §11a AMENDS D-HXP-2 to FALSIFIED** — §11a does not supersede the gate score; it
retires the cue verdict the score was read as supporting. ⊘ *This line first recorded only the
gate result, which read as though nothing had been falsified. Corrected from review on
`43dbfde`.* Cue
r@10 0.1579 vs incumbent 0.1805 = 87.5 %; the order-sensitive arm wins and is
the only falsifiable one; three items of this plan are STORNO'd there by
operator correction — no scent table, no cosine). D-HXP-0..7. Extends, does not supersede,
`HEXAGON-MQ-FEASIBILITY.md` §H — which ruled the register an ADDRESS and only
for the `6×(8:8)` rail. The correction this plan records: all four MQ hexagon
tests (H5a/b/c/d) fed the register **top-down** material, and H5d — the only arm
that asked the lateral question — never ran (*"the register was never in the
loop"*). A sweep of both reports for `learned shortcut | lateral | bypass |
non-hierarch` returns zero hits, so six learned lateral rails are **untested,
not falsified**.

Waves. **W-1** reproduce the MQ baselines before trusting any threshold —
REPRODUCED EXACTLY on transfer (12/12 byte-identical), the synthetic + river
fixtures (4 × 2 × 6 keyers, escapes and state counts), and the hydration through
refine/structure/source-eye future. **W0** top-k successor-mass histogram —
CAPACITY **PASS** (top-6 mass S 0.9792 / O3 0.9943 at k=3), SIGNAL **struck as
unanswerable by that instrument**: two independent nulls failed, and the distinct-
successor median (3/3/4/**2**/3/3 — 2 on a *random* graph) shows the quantity is
partly definitional, because a bisimulation class has few distinct successor
classes by construction. **W1** the cue benchmark, run first among the unrun
waves because H5b makes it the measured weak link (BPE motif bags R@10 18.1 %
vs the hydrated quotient 1.5 %, null 0.15 %). **W2** the rail in the loop on the
river, the step H5d skipped, with the E-Q8 one-direction control. **W3** ARM
promotion of cue → validated `⟨f,c⟩` path against a same-count shuffled control.
**W4** the flow channel (`FlowState`, already a `#[repr(u8)]` contract enum) as
readout, never premise. **W5** deferred: whether #1226's validated `MaskOp`
executor is the host — which would satisfy #26's *no ndarray module, no
hexagon-named type* by construction.

Kill conditions, one line each. W0: top-6 < 0.40 on both code eyes — not met,
capacity passed. W1: cue R@10 < 5 % — the loop starves at step one and no
downstream wave compensates. W2/D-HXP-3: rail-in-loop ≥ 4.68 bits on the river
same-board row — no better than the quotient it replaces. W2/D-HXP-4: off-trie
rate 0 — reclassify as *cache of descent*, withdraw the word *synapse*, not a
kill. W3: promoted ≤ shuffled — validation adds nothing over Hebbian strength.
W4: yield monotone in escape, or flat — the flow model is wrong, or `FlowState`
carries no information here. **D-HXP-7** (added after W0, §10): measured CV
exceeds the pillar's 1.75× slack at n ≤ 5 — rail composition is no better than
naive accumulation and W3's path arm has no carrier.

## 2026-09-14 (3) — mask-risc-executor-v1 — PR3: the one borrowing evaluator above `ndarray::simd` → `.claude/plans/mask-risc-executor-v1.md`

**Status:** ACTIVE (filigree plan; code lands on the PR3 branch after #1225
merges). D-MRX-0..6: the ndarray T1 prerequisite (`*_to_mask_under`, ten gated
predicates on one `pack_under` engine — the kernel-membrane review's named
precondition), `exec.rs` (caller-owned `Scratch`, one facade delegation per op,
runtime `imm` → const-generic through a GENERATED 256-arm dispatch), the
`ndarray`-free scalar oracle, truth-table fusion, the seeded differential at
eight row counts on both CI arms (the density bound applies at `n_rows >= 3`;
0 and 1 rows are execution-only checks), and the 64k `COUNT(alpha & ((A & B) | C))`
probe under a counting allocator. Laws L1–L5 are each a test, not a sentence.
Out of scope, named: `hop` (PR5), the strided operand family, u8/u16/u64
compares, `mask_set_range`, cheap emptiness, the Cypher `mask_lower` seam.

## 2026-09-14 (2) — STORNO on the two entries below (PR2 council, overclaim audit)

- duckdb entry: *"G4 `mask_shift_hex` the only one with a fitted cost (98.3 % of
  a spread step)"* attached the measured cost of `n` to the VALUE of closing the
  gap. Corrected: G4 is the only gap with a fitted model behind the quantity it
  targets (`n` = 98.3 % of a step); the primitive shipped after that read as
  `mask_shift_morton` and recovers **−14 % unconditionally, −66 % restricted to
  the node span** (ndarray blackboard 2026-09-14 (3)). G4's own falsifier fired.
- cypher entry: *"`lance-graph-mask-risc` does not build … recorded, not
  adopted"* was true at the read and false at merge — PR2 `c095dcc` makes it a
  compiling, CI-gated member declaring only `ir`. Adopted as a skeleton; N-12 and
  OQ-10 in the plan are restated accordingly. The tally is **31 [G] · 13 [H] ·
  9 [GRACE]** after the council's monotonicity regrade (compositions inherit
  their components' grade). The "zero-consumer `TERNLOG 0x86`" claim is now
  VERIFIED by the council's three-repo sweep, not `[claimed, unverified]`.

## 2026-09-14 — cypher-mask-lowering-v1 — Cypher AST → mask programs over `ndarray::simd`, DataFusion as the grace path → `.claude/plans/cypher-mask-lowering-v1.md`

**Status:** PLAN (Wave 0 = measure; no production code). 53-row lowering
table (35 [G] · 9 [H] · 9 [GRACE]); placement ruling: Boolean combination
CONSUMES the zero-consumer `ogar_loco::TERNLOG = 0x86`, `Pred`/hop/terminals
are a lowering TARGET (no byte survives the query), and a stored mask program
would have to become a domain vocabulary above `DOMAIN_FLOOR` — never a second
vocabulary in `lance-graph-mask-risc/ir.rs`. Grace path = order/multiplicity,
strings, bag semantics, value-carrying aggregation, cross-address-space joins
(the D-GTM-0j TYPE boundary). Wave-0 falsifier: committed Cypher fixtures run
through BOTH paths, SET equality (not cardinality), anti-vacuity
`survivors·3 < population`, and a pre-registered wrong lowering (`0xC0` for
`0x80`) that must go red. Three findings that shaped it: the planner's
`cypher_parse.rs` is a keyword sniffer, `mailbox_scan::match_nodes_by_class`
materialises a `Vec<NodeMatch>`, and `GraphConfig`/`NodeMapping` carry no
classid. `lance-graph-mask-risc` does not build (six declared modules, one on
disk) — recorded, not adopted.

## 2026-09-14 — duckdb-to-v3-translation-matrix-v1 — Phase 1 of the mask-execution arc: 32 DuckDB execution concepts, verdict per row → `.claude/plans/duckdb-to-v3-translation-matrix-v1.md`

**Status:** DELIVERED (analysis; no code). ADAPT 14 · ELIMINATE 8(+2 halves)
· V3 BETTER 3(+1) · KEEP 2(+2) · NEEDS FALSIFIER 2(+1). DuckDB's INTENT
transfers, its CARRIER (SelectionVector index lists, Constant/Dictionary
vectors, per-call sel allocation) does not. `ValidityMask::Combine` IS
`mask_and` — same packed-u64 shape, role eliminated by the zero-fallback
ladder. The one mechanism V3 lacks, `AdaptiveFilter`, has a falsifier that may
kill it (a V3 sweep costs the full column regardless of term order; reordering
can only save by avoidance). Eight T1 gaps named, G4 `mask_shift_hex` the only
one with a fitted cost (98.3 % of a spread step, ndarray plan §14/§15). Harvest
finding: no TSV is file-empty but 182/373 methods (48.8 %) harvest `Empty` and
seven TUs are 100 % `Empty` — exactly the comparison TUs the matrix needed — so
no row cites the harvest; the mechanism (header-template dispatch) is marked
[claimed, unverified] and is the next ruff_cpp_spo probe.

## 2026-09-10 — CORRECTION: the `assertion_wire` entry below is stale — the module was DELETED as fabrication

The `## 2026-09-10 — assertion_wire — the versioned canonical LE truth DTO
(D-BBB-NARS-2) → .claude/plans/assertion-wire-v1.md` entry further down this
file describes `contract::assertion_wire` as built and **"In PR (#1223)."**
It no longer exists. Same day, after that entry landed, operator: *"we
already have causaledge64"*, *"not a wrapper — just wiring"*, *"we should
always enforce CE64 as defining LE."* Commit `2c66c01` deleted the module
(`assertion_wire.rs`, 734 lines), its cross-crate fuse
(`assertion_wire_parity.rs`, 227 lines), and its own plan file
(`assertion-wire-v1.md`) as fabrication — `CausalEdge64`'s existing
`topology()`/`reasoning_band()` accessors ARE the defining LE representation;
nobody asked for a second DTO type. Full record: `EPIPHANIES.md`
"⊘⊘ 2026-09-10, fourth pass — FOUR FABRICATIONS IN THIS ENTRY" (under
`E-LE-IS-THE-UNIVERSAL-DTO-LAYER-TYPED-SYNTAX-MEANS-A-VERSIONED-LE-SCHEMA-1`);
`STATUS_BOARD.md`'s D-BBB-NARS-2 row already carries the matching retraction.
That commit corrected both of those but missed this file and
`LATEST_STATE.md` (corrected separately, same day) — the entry below is
retracted by this one rather than edited in place, per this file's
append-only convention.

## 2026-09-10 — the NaN CI mode → `.claude/plans/nan-ci-mode-v1.md`

**Status: PROPOSAL.** `D-NCI-1..5` are unbuilt (`D-NCI-5` splits into its own
PR per the council resolution below). Thesis: a field nobody wrote decodes
as its default value today, so the substrate cannot tell "never stamped"
from "stamped with the default"; the plan makes that distinction visible in
a CI/verbose build without changing a single stored byte in release.

§8 (5 open design items) and §9 (3 sub-items) were run through a 5+3
hardening council the same day (run record: `.claude/board/AGENT_LOG.md`,
this date) and now carry council-hardened resolutions — a canary mechanism
split by field saturation (a sidecar for fully-saturated register fields,
raw-nibble reuse for the mantissa), the `#[cfg]`+hot-plug hybrid for the
certification switch, and a labeled third `RetryExhausted` disposition for
the runtime side that does not fold "tried and gave up" into "never
declared." **Every resolution is explicitly awaiting operator confirmation
— the council hardens a proposal, it does not rule.** No Rust was written
landing this; §8/§9's text + this entry + the `AGENT_LOG.md` entry are one
plan-text-and-board-hygiene commit.

## 2026-09-10 — `assertion_wire` — the versioned canonical LE truth DTO (D-BBB-NARS-2) → `.claude/plans/assertion-wire-v1.md`

Built in #1223 on the operator's *"CE64 already has it globally and we need to
wire it, period."* Frozen F1–F8: the DTO is the EXISTING 16-byte edge facet
(`classid(4, LE) | CausalEdgeV3 payload(12)`), no new bit, no envelope bump;
schema version rides the envelope + ABI manifest, never the bytes; reading is
fallible and refusing (composes D-ACR-7's `band_reading` unchanged); the two
defining vocabularies (`AssertionTopology`, `AssertionBand`) are mirrors of
`causal_edge::layout` FUSED in the planner; no arithmetic; one G11 fence entry.
Gates G1–G6 pre-registered (the aliasing pair on both sides, refusal, the
4×8 sweep fuse, the unstated lift, width/schema). Non-goals: the Java-side
admission (next brick, other repo), D-BBB-NARS-3, consumer migration.

Status: **In PR (#1223)** — 9 contract + 4 planner tests green; clippy
`-D warnings` clean on both crates.

## 2026-09-06 — `NodeGuid::new` repurpose AUDIT (5+3 council, READ-ONLY) → `.claude/plans/nodeguid-new-repurpose-audit-v1.md`

SPEC v1 of a council convened to AUDIT — not implement — whether
`NodeGuid::new` can be repurposed from the V1 mint into a V3 cascade
constructor. **Operator constraint, verbatim: *"It's already in production, if
you touch it it would change something you half understand."*** Nothing is
built from this pass; the deliverable is a verdict.

The spec carries a §0 **RETRACTED READINGS** table — four FALSE readings the
orchestrator produced before writing it (each from an accessor NAME or a byte
HISTOGRAM instead of the class's declared schema), banked so the council does
not re-derive them and no finding cites them as context. `ogar-obo/src/layout.rs`
exists to prevent exactly that failure and says so: *"the classid picks the
reading … a reader never assumes a carve."*

Frozen (F1-F8) includes the operator's architecture: **first two tenants = the
distinguished name; the 4x24-bit Quad Identitaet is a VALUE tenant; the O(1)
lookup is the quad; the depth-16 path (12+4) serves parent-child inheritance
and HHTL; "Nobody walks anything."** Gates G1-G5 include G4, the
ordering/uniqueness/display/**sequence** classification of the identity()
readers — only the sequence bucket is a semantic blocker, because a DN sorts
hierarchically and that failure still compiles.

Status: **HELD at Phase 2.** Phase 1 has RETURNED (all five savants);
consolidation into draft v2 is held on a VIOLATES against frozen decision F5
(*"Nobody walks anything"*) — `GET /views/graph/wave.abi` reaches
`inherited_part_of` — which is the operator's to rule, not the orchestrator's to
resolve. Do NOT re-cast Phase 1, and do not cast the three reviewers (Phase 3)
until that ruling lands; the strict order is the harness's anti-mush protocol.
Draft v2 also owes F9, the #1202 dating rule. Phase numbering is the 5+3
harness's single 0-5 ladder (`.claude/agents/5plus3-council.md`), stated in the
plan's own header. Superseded by v2/v3 when they land.
## 2026-09-07 — `spog-alpha-channel-v1` (SPEC, Phase 0 — the MedCare-rs SPOG alpha channel)

`.claude/plans/spog-alpha-channel-v1.md`. Operator mandate: *"probe autoattended
autonomous decision making until you get MedCare-rs SPOG alpha channel to
work"*, with two constraints honoured as frozen decisions — no Lance row ids
(sealed batch per cycle, `cycle = version + 1`) and the S3 bakes are NOT
per-domain files (`all-lanes.soa` = 12 lanes / 762,041 rows; `obo-core.soa` =
5 classids), so **domain = a mask over the combined image** (`eq_u32_strided_
to_mask` per G, `OR` per domain, TUI fence for the horseshoe lanes). G is the
contract's `graph_of` (canon-high u16), MedCare's `Domain` is a grouping of Gs
by mask `OR`; the rung byte carries the attention rung only. D-SPG-0..8; order
0 → 1 (one contract method: `AlphaMask::words`/`from_words`) → 2 → 4 (PROBE-
CROSSWALK-MASK-1, gates a–h incl. the ternlog-immediate-as-K0..K7 "angle" gate)
→ 3 → 5 → 6 → 7/8. Corrects two standing claims while landing: `lgj_hop` never
used `AND3` (E-NXG-8 row, `.claude/knowledge/membrane-tiers.md` §"The polyfill is the worked instance").

## 2026-09-06 — temporal / delta / alpha staged plan → `.claude/temporal/09-plan.md`

Staged and probe-gated: Stage 1 compact alpha resident form (no addressing, no
lance) · 1b the release-mode mask length guard · 2 the rung×tenant mask cross ·
3 delta-backed `VersionedGraph::diff` (**gated behind D-LNC-5**: P1a/P1b both
measured RED) · 4 FOLD onto MemWAL (**P2 GREEN**). Carries explicit NON-GOALS
(do not build a second delta mechanism; do not wire `revision` into kanban
`try_advance`; do not enable `cleanup_old_versions`; do not touch `temporal.rs`)
and kill conditions per stage. Lives under `.claude/temporal/` rather than
`.claude/plans/` at the operator's instruction, with the audit it depends on.


## 2026-09-05 — `open-ideas-fetch-v1` (MEASURED, planning-only — three decisions gate the workers)

`.claude/plans/open-ideas-fetch-v1.md`. Three Open cards fetched from an
82-day-stale `IDEAS.md` and re-derived from the current tree; **each card
was wrong about its own blocker** (`E-A-COLUMN-OF-INDICES-INTO-A-CODEBOOK-THAT-DOES-NOT-EXIST-1`).

- **`policy_hash_v1`** — first re-derived as "the blocker is the body, not
  registration"; **superseded the same day by ruling A (plan §2, W0 census):**
  the DataFusion masking path has no deployed consumer and redacts above the
  scan, and the operator ruled DataFusion out of planning (grace period for
  what exists, nothing new). `D-OIF-1` is a retirement plan; `D-OIF-1-DEC`
  withdrawn. The field-level obligation's canonical owner (`ClassRbac ×
  ClassView × WideFieldMask`) is itself unenforced — recorded, not rebuilt.
- **Σ-propagation "hardware backends"** — mis-shaped for a 2×2 f64 kernel;
  the lever is `F64x8` batching with bit identity to the scalar kernel, as
  consumer code in `jc` (no ndarray change). Zero production call sites
  exist, so the kernel ships only paired with the hop re-quantization probe.
  `D-OIF-4` + `D-OIF-5`; the edge-`M` source is `D-OIF-5-DEC`.
- **Σ sidecar** — already shipped as a SoA column; the **codebook** the
  column indexes exists in three doc comments and zero crates. `D-OIF-0`
  (re-run the viability probe, reconcile 0.9949 vs 0.9973), `D-OIF-2` (type
  in the contract, builder in `jc`, instance in `cognitive-shader-driver`, no
  digest pin), `D-OIF-3` (first real writer), `D-OIF-7` (the loaded instance + loader in `cognitive-shader-driver`, worker W-7); provenance is `D-OIF-2-DEC`.
- **`D-OIF-6`** — the ledger itself: four new entries + three status flips,
  shipped in this PR.

Rejected on record (§5): AMX/MKL for 2×2; the 9-byte sidecar and Block
14/15 (superseded); the in-`u64` index (3 spare bits); an IDEAS-staleness CI
gate (fires on legitimate quiet). §8 lists the four structural claims that
execution must confirm before they are believed. §7 carries the per-D Sonnet
briefs; nothing is dispatched until the three decisions land.

**Status:** PLANNED — halted for operator decisions D-OIF-2-DEC / 5-DEC (D-OIF-1-DEC withdrawn, ruling A).
## lance-convergence-staged-migration-v1 (2026-09-05) — MEASURED, stages 0–1 ready, stage 3 PROBE-GATED

`.claude/plans/lance-convergence-staged-migration-v1.md`. The staged lance
9→10→11 migration plus the five convergence seams (rows-vs-region mask, time
travel, WAL, ACID/commit, zero-copy), each read against the CURRENT tree and
against crates.io / lance-format release bodies dated 2026-09-05. D-LNC-0..7.

Headline: **the arrow/datafusion ceiling is not ours and does not move with
lance** — lance 9/10/11 and lancedb 0.33/0.37.1/0.38.0 ALL require
`arrow ^58` / `datafusion ^54`, so 58/54 is the LATEST compatible pair and a
lancedb bump buys only a newer lance major. This repo's nine-call lance
surface is untouched by all nine breaking changes; the real exposure is
SEMANTIC (lance 11 clusters on row identity, the axis this substrate
addresses rows by) — hence D-LNC-2, a pre-registered row-identity probe,
gates D-LNC-3. Rests on operator rulings R2 (everything wires to SoA V3;
CE64-adjacent as ALU legacy) and R3 (no locks; pins only for the four, at
the major — landed as #1182, D-LNC-0).

The sharpest finding: the in-house WAL (`LanceCycleWriter implements WalSink`,
watermark-idempotent replay) and lance 11's MemWAL carry the SAME concept
(`applied_through` ≡ index catch-up position); enabling MemWAL underneath
would be two WALs under one commit — **D-LNC-7 is an operator ruling, not an
engineering call.** Two zero-copy violations found on OUR side
(`VersionedGraph::diff` materializes two versions; `read_all_batches`).
§7 keeps four mid-pass corrections rather than overwriting them.

## 2026-09-05 — `bindspace-mailbox-soa-wiring-v1` (MEASURED, ready-to-execute)

`.claude/plans/bindspace-mailbox-soa-wiring-v1.md`. The BindSpace → MailboxSoA
migration re-derived from the CURRENT tree (`9f8aa779`, #1174) rather than from
the three design-stage plans that precede it. Headline: **the migration is far
more built than the board records, and is blocked on nothing.**

`BackingStoreWrite` (`backing.rs:164-314`) already carries 9 write methods with
BOTH arms real — no `todo!()`, no no-op — and has **zero callers outside its own
test module**; `driver.rs` never names it. The read shim beside it
(`BackingStore`, 6 methods) IS wired. `tests/w2_differential.rs` holds 4 real
bit-identity equivalence tests. All of it sits behind `mailbox-thoughtspace`,
which **no workflow builds** — so the equivalence harness and every `Mailbox`
write arm have zero CI coverage and can rot silently.

The blocker that looked real is settled: the `Vsa16kF32` cycle plane is *"NEVER
migrated"* by design (`mailbox_soa.rs:140`), its dispatch value is computed
transiently (`driver.rs:367/372`, never read from storage), and its ONE
production reader (`engine_bridge.rs:412`) is already gated out under the
feature with the trade recorded in-source as a documented loss.

Corrects three board facts: `COMPONENT-MAP.md:108` rules retirement *"(W7)"* —
**no W7 exists** (`INTEGRATION-PLAN.md` runs W0–W6) and the retirement has no
D-id; the parity gate is at `:1361` not `:1145`; and there are **two** parity
tests, the second (`:1480`) covering `content`, the heaviest plane.

Sequencing only supersedes FOUR prior plans, the closest a **stranded
council-hardened namesake**: `origin/claude/bindspace-mailbox-soa-wiring-plan`
carries a `bindspace-mailbox-soa-wiring-v1.md` dated 2026-06-17 (3-brutal-critic
pass applied) that is **not on main** and sits 2770 commits divergent — found only
by a push collision on the branch name; nothing on the board points at it. Its
P0/P1 findings are all CLOSED in today's tree (content_row `:680`; the W1c
populated-count `:217` + prefilter clamp `backing.rs:79`), and its binding
operator constraints — *two paths step by step; never delete the old before the
new is tested; CausalEdge64 dedup precise; delete BindSpace LAST* — are carried
forward in §7. Also supersedes `bindspace-mailbox-soa-dependency-map-v1`,
`bindspace-singleton-to-mailbox-soa-v1`, `bindspace-mailbox-soa-w3-w4a-impl-v1`
— all three predate `backing.rs` (#844, 2026-07-24); none is superseded in
content. Their cited in-flight branch is 0-ahead/1204-behind and carries no
relevant files.

M0 is one CI line, with exact precedent at `rust-test.yml:158-173`. Retirement
(M4) stays proof-gated and explicitly NOT NOW, per guardrails §1 rule 8 and the
§2 footgun row naming both *"add new writers to it"* and *"remove it"*.
## 2026-09-05 — `nexgen-mask-histogram-thresholds-v1` (PROPOSAL) — lives under `.claude/nexgen/plans/`

`.claude/nexgen/plans/nexgen-mask-histogram-thresholds-v1.md`. D-NXG-1..12. The
Belichtungsmesser reading as a nested mask set: bands, buckets, Prozentrang,
rollover, reject floor, preheat, early exit, Mexican hat, entropy timer, EWA
covariance and the prefetch overlap matrix as reads of one sealed,
version-keyed `NestedBands` per (classid, version). §2 gives the T0..T3
entropy shape (what each membrane stops having to name); §3 is a 27-row
"rooms ahead" table, each row a folded consequence with its own falsifier; §5
sequences three probes before any of rooms 4–27 may leave PROPOSAL. Evidence:
`.claude/nexgen/harvest/` (11 verbatim Sonnet reports, 2026-09-05). Board:
`E-NXG-1..16`. Not in `.claude/plans/`, so invisible to the supersession
index's coverage column — stated in the plan header, not a gap to "fix" by
moving it until the folder earns a second plan.

## 2026-09-03 — `probe-r2il-live-regfile-v1` (PROBE, GREEN 2026-08-26) — BACKFILLED INDEX ENTRY

`.claude/plans/probe-r2il-live-regfile-v1.md`. The executable falsifier for
`r2il-machine-semantic-contract-v1` §7.8: a real 6502 routine, lifted to R2IL by
Ghidra's own SLEIGH spec and executed through `r2conc::SlabState` with machine
state bound to borrowed slabs, must produce architectural state identical to an
independently-written reference **on every field except `V`**. GREEN, 18/18,
seven disable runs red-then-green. `D-PRLR-1..5` minted in the same commit.

The `V` exclusion is the probe's own FINDING, not a weakening (§6a): Ghidra's
6502 `ADC` assigns the unsigned carry to the signed-overflow flag, so on
`255 × 255` both sides compute `0xFE01` and agree on every other field while
Ghidra leaves `V=1` and a real 6502 leaves `V=0`. The exclusion is itself tested
two-sided (falsifier D7 — it must diverge on some pairs and agree on others), and
the product is compared in full on every pair. Calling the result plain
"byte-identical" — as the first version of this entry did — overstates what the
18 checks establish.

Two results worth finding from the index rather than by reading 286 lines. **The
facet binding is a projection, not a byte-identity** — SLEIGH lays the 6502 out
across 55 bytes because each status flag is its own byte register, while the
semantic register file is 7; §7.8's V4 binding survives, restated correctly.
And **r2sleigh's CI has never run** (`total_count: 0`, ever), so every green here
is local — the same "a gate that never runs is not a gate" lesson tesseract-rs
recorded, found by checking rather than by being bitten.

Its parent plan was indexed 2026-09-03 (#1155); this probe was the second
instance of the same untracked-plan defect, counted in #1156's census.

## 2026-09-03 — `r2il-machine-semantic-contract-v1` (PLAN, 2026-08-25) — BACKFILLED INDEX ENTRY

`.claude/plans/r2il-machine-semantic-contract-v1.md`. Answers *"wie soll die
Session R2IL speichern?"* once, from shipped code and measurement, so it is not
re-derived per session — which is exactly what happened anyway, because the plan
was never indexed here. §4 gives five rules (R1–R5) with operator rulings and ADR
citations; §5 carries the one measured finding
(`E-R2IL-MACRO-VOCABULARY-TRANSFERS-ACROSS-COMPILER-AND-LANGUAGE-1`: the macro
vocabulary survives a compiler AND a language boundary at −4.7%); §7 demotes the
hex reading to a testable overlay and then records its own demotion (the Q8
degree ablation); §8 is the plasticity falsifier ladder. Everything outside §5 is
PROPOSED and labelled line by line; nothing has been built, no mint performed, no
layout bump, no crate created.

**Why this entry is late.** The plan carried no D-ids, so `STATUS_BOARD` had
nothing to hold and `SUPERSESSION-INDEX` had nothing to count — a 1427-line plan
that is invisible to every discovery path this workspace has. D-ids `D-R2IL-1..5`
are minted retroactively in the same commit. Cross-ref: the
`rubicon-loco-rung-cognitive-fabric-v1` session's `D-RLR-4`, which re-derived §E
of the same question independently.

## 2026-09-02 — `house-differential-style-v1` (PROPOSAL, plan-only) + `thinking-engine-harvest-closure-v1` (PROPOSAL, plan-only)

`.claude/plans/house-differential-style-v1.md`. A differential-diagnosis
style program named as a COMPOSITION of shipped rung-3 tactics — RCR
frontier, periphery watchers (`peripheral_sample_where` +
`peripheral_dissent`), ASC challenge with the disjoint-stamp guard, CR
synthesis, council split → −6 counterfactual fork — plus two readouts it
asks for (discriminating evidence; elimination as a predicate over arena
entries, never a new state) and an anchoring alarm gated on the ghost-prior
harvest. Nothing in the parts list is modified. Gate: PROBE-HOUSE-
DIFFERENTIAL-1 (D-HOUSE-1), planted-cause recovery on synthetic arenas with
shared-predicate distractors, size-preserving shuffle null, can-fire AND
can-stay-silent bounds on the periphery. No opcode, tenant, ClassView, axis,
struct, persona wiring, or clinical content. The working name never enters
code.

`.claude/plans/thinking-engine-harvest-closure-v1.md`. Fate of every one of
the 51 files in the workspace-excluded crate (HARVESTED / HOT-VIA-FEATURE /
GEM→landing / LAB / RESIDUE), built on the MODULE-TABLE census and
COMPONENT-MAP §3. Measured live footprint: one required consumer
(`lance-graph-callcenter`, ONE trait module `bridge_gate`) and one optional
(`cognitive-shader-driver` `with-engine`: the DTO ladder + two thresholds).
Reconciles every open row still pointing at the crate (D-PERSONA-1 stale →
Shipped; D-PERSONA-5 proposed RETIRE under E-NOBODY-WAITS-1; D-REUNIFY-2
already shipped as D-CSV-9; D-REUNIFY-4 done in `think.rs`; three TDs
paid by named waves). Closure in four waves — cut the hard dependency,
harvest gems WITH consumers and falsifiers, M8 engine collapse, retire and
rename to a lab crate — with stop rules (no port without a consumer, no
singleton field, no handoff-type revival, no asserted axis basis). §4 keeps
the chapter's ideas as doctrine with named homes.

## 2026-09-02 — `post-teardown-buildup-survey-v1` (SURVEY, plan-only)

`.claude/plans/post-teardown-buildup-survey-v1.md`. First step after the
semantic-family recovery (`E-SIX-SEMANTIC-FAMILIES-MUST-NOT-IMPERSONATE-EACH-OTHER-1`,
#1134 / OGAR #298): the six families treated as ingredients, not competing
owners of one lane. Four read-only traces over merged main produced a
six-family inventory, a 35-row atom/operator inventory (files cited), an
11×6 family×operator legality matrix (lawful / unsupported / aliasing), nine
candidate molecules classified expressible / needs-operator / needs-missing-
information, and seven missing-information gaps. Headline: family 3
(population geometry) can be tried as a MOLECULE — every ingredient for a
population-relative readout exists (Cam96 centroid distance, Fisher-z,
`RollingFloor::occupancy`, `shuffle_beliefs_null`) and nothing is wired into
any selection path; `select_tactic` reads four scalars with zero population or
qualia input. Gates one experiment, PROBE-POP-READOUT-1 (D-POP-1): does the
composed readout beat `curiosity` and `curiosity_gestalt` at predicting
later-confirmed frontier edges on the KJV stream, above a size-preserving
shuffle null. No code, no tenant, no ClassView, no opcode, no axis
vocabulary; a PASS licenses a readout molecule only.

## 2026-08-31 — `dismech-causal-replay-v1` (PROPOSED, plan-only)

`.claude/plans/dismech-causal-replay-v1.md`. First domain instantiation of
`rubicon-loco-rung-cognitive-fabric-v1`: causality replay over the
`ogar-dismech` 19-predicate palette (FnIndex `0x90..=0xA2`, concept
`0x0333`) + the 124-module mechanism registry. State audit (F-RLR-11
compliant, siblings checked): the palette is minted and loco-addressable,
the consumer transcode ships a replay-equivalence parity gate against
1,870 recorded pathographs, NO baked slab exists anywhere, and
`lance-graph-ontology`'s cache is unrelated (OGIT tenant naming). The gap
is one composition: nothing replays a recorded causal chain against an
evidence set. Waves: W0 (the two NNUE measurements — chain-step evals/ms
+ EvidenceMask branching shrink — with an ALU BUY threshold and a KILL
check), W1 replay core (loco calls -> CausalEdge64/NarsTruth ->
temporal.rs trace, byte-identical re-replay), W2 Mengenlehre evaluation
(EvidenceMask, refute-class ordinals), W3 counterfactual replay
(`contract::counterfactual`, edge cut, two-sided), W4 EWA-Σ transport +
Shannon readout (entropy consolidation DECISION before any new call site;
Pillar 9/9b as standing mint gates), W5 frontier scheduling HELD on the
operator rung 5-9 table. p64 64×64 ALU + shader-driver dispatch deferred
on W0's numbers. All `F-RLR-*` STOP gates inherited; no new carrier, no
7th entropy, synthetic fixtures only in this repo.

## 2026-08-31 — `pillar11-signature-certification-unification-v1` (PROPOSED, plan-only)

`.claude/plans/pillar11-signature-certification-unification-v1.md`. Two
"Pillar 11"s certify DISJOINT properties of the signature machinery under one
shared name: jc `hambly_lyons.rs` = uniqueness on the tree-quotient
(depth-2 truncation, feature-gated), ndarray `hpc/pillar/signature.rs` =
PSD + concentration of a truncated d=2/deg-3 kernel Gram. Census findings
F-1..F-4 (name collision; `sigker_hl` misnomer; jc's stale pre-#350
divergence note — measured stale at 6.25e-5 this session; duplicated
signature computation with no parity bridge). Paper-suggested measurements
neither battery does yet, M-1..M-5: solver convergence-order certification
(rough higher-order solver bounds), depth-∞ uniqueness via the PDE kernel,
depth-∞ PSD, the D-SK carrier-fidelity gates as an executable battery
(incl. the kernel-scalar cancellation trap as a red test), PowerSig
long-path scalability (deferred on a written workload trigger). Waves
W0 (docs hygiene) → W1 (ndarray↔sigker parity bridge) → W2 (depth-∞
uniqueness leg) → W3 (order + carrier battery) → W4 (depth-∞ PSD) →
W5 (deferred). Q1–Q3 need operator rulings before anything past W0.

## 2026-08-29 — `rubicon-loco-rung-cognitive-fabric-v1` (PROPOSED, plan-only)

`.claude/plans/rubicon-loco-rung-cognitive-fabric-v1.md`. Source-first audit at
HEAD `de1d0c2f` testing whether the existing substrate can become ONE clockwork
cognitive fabric — rungs as horizons not ownership, `ogar-loco` as the call
membrane, Frozen as hardened callable atoms, V4/R2IL as compositional programs,
alpha as the working plane, Rubicon owning lifecycle, Revision explicit per
cycle, `temporal.rs` making it replayable. Explicitly forbids a second thinking
DSL, scheduler semantics, trust scalar or controller.

Headline verdicts (all `file:line`-backed): **`ExecTarget::Elixir` names NO
Elixir** — zero `.ex`/`.exs`, and `style_strategy.rs:499` says it labels the
Rust `recipe_kernels` layer (naming debt, no rename before BUY). **The rung-4
fossil is 5 hits, four DOC-ONLY and none physical**, while
`EpistemicMode::for_rung`/`admits` already makes rung a TEMPORAL-HORIZON policy,
not an execution gate — the thesis is already true in source. **The loco
carrier exists**: `ogar_loco::FnIndex` + `recipe_vocab::{op_of, recipe_of,
ladder_program, domain_stack_arity}`, so a program already IS a byte-addressed
atom sequence and a new carrier is an automatic STOP. **Kanban has zero
internal string paths.** **Symbiont is `exclude`d with no dependents** —
unreachable, quarantine recommended (≠ removing SurrealDB). **Alpha integration
is UNRESOLVED and defaults to REPRESENTATION-ONLY/HELD** until a
producer→consumer trace lands. D-RLR-0..6; **eleven** STOP gates (`F-RLR-1..11` — count reconciled in review; §J carries all eleven).


## 2026-08-28 — PROPOSED (unbuilt, measure-before-carve): MUL ↔ EWA trust propagation, `.claude/plans/mul-ewa-trust-propagation-v1.md`

Operator: *"check epistemic potholes > revision in kanban y rubicon model"* +
*"check for synergies MUL <> EWA."* Session-verified state: MUL is scalar and
point-wise (`MulAssessment`, zero variance/propagation surface); jc's EWA
sandwich (Pillars 6/7, certified) is the workspace's lawful uncertainty
propagation operator; `KanbanColumn::Plan = 4` (re-enter Planning carrying
the witness) is the revision exit the propagated number would calibrate; the
composition-legality question is ALREADY owned by jirak/pearl/ewa_sandwich
(EPIPHANIES:12867, deferred). The plan: W0 parity-anchor an inlined 2×2
sandwich against jc's certified output (jc stays zero-dep; probe lives in
deepnsm-v2); W1 STOP-gate — do sandwich-propagated and naive-scalar suspicion
rankings of real multi-hop derived beliefs DIVERGE (ρ < 0.95) and does the
sandwich predict S4-guarded error signals better (never the
TD-NARS-REVISION-UNGUARDED confidences — fence, not target); W2 optional
DTO-only `Option<TrustSigma>` (no tenant carve, no layout bump, only if W1
forces it); W3 the Commit→Plan flip-rate probe on `advance_on_gate` (the
epistemic-pothole detector quantified, two-sided: flips concentrate on
flagged chains AND clean chains stay silent); W4 explicit BUY / NO-BUY.
Feeds `mul-calibration-not-verdict-v1`'s thesis with calibration data;
renames nothing (F-MUL-6 block respected). D-MEP-0..4 on STATUS_BOARD.

## 2026-08-28 — PROPOSED (unbuilt, measure-before-carve): a token value tenant inside the 40,767-triple stream, `.claude/plans/token-value-tenant-v1.md`

Operator directive: *"you might need a token value tenant inside the 40k."*
The whole KJV evidence base (40,767 triples / 702 subjects / the
27,788-7,237-588 SelectionalFit split) was computed over `WordId` (67.7%
byte round-trip, measured); `TokenId` is byte-exact
(`E-TOKEN-BPE-CAN-FIT-NOT-YET-BUY-1`) and the receipt now mints nothing
(`E-ONE-RECEIPT-MANY-BORROWED-CONSUMERS-1`). The plan carves a span-ADDRESS
tenant — `ValueTenant::Token = 16` (BoardAggregates re-bases to 17),
EXPERIMENTAL, additive at row 252, references-never-content — with a hard
STOP gate: W1 re-measures PROBE-TOKEN-BPE-GEOMETRY-1's four bounded claims
at whole-KJV scale (TokenId vs a re-measured WordId control) BEFORE any
carve, and the overflow distribution picks between the two candidate carves
(32 B receipt-reference rail vs 16 B facet+continuation). Corpus reaches the
probe via Tigris + `lance-graph-hydrate` (never a new fetcher); population
via a lens into the NodeRow slab (the loci.rs deletion is the ruling).
Exit gate is an explicit BUY / NO-BUY. Fences: LSTM untouched, COCA
untouched, tarski register stays HELD, merge-tree-is-not-ancestry, no V1
mints. D-TVT-0..4 on STATUS_BOARD.

## 2026-08-27 — GATE RUN (D-MCAL-6): the arc built against its real consumers, `.claude/plans/mul-consumer-build-gate-v1.md`

Discharges the second half of F-MUL-6, the half a grep cannot reach. ada-rs was
compiled against the combined arc head (#1065 merged + #1066 + #1067 + #1068 +
#1069) via a temporary `paths` override — and the override was VERIFIED to bind
rather than assumed, by compiling a probe that calls `KanbanColumn::veto()`, a
method that exists only on the head under test. Without that check the gate
could have passed against `main` and reported nothing. Result: ada-rs does not
compile, with exactly three errors, and all three are the pre-existing #1045
`reason:` break that predates every deliverable in this arc. Zero errors are
attributable to the arc: the `PlannerContract::gate_check` removal touches
nothing ada-rs implements, the `MulProvider::gate_check` deprecation is a
warning by construction, and D-MCAL-4's two methods are additive. So the arc is
source-compatible with its one live external implementor. The stopgap stays
unpushed per the §6 invariant — supplying a texture and a flow ada-rs never
measured would reproduce the exact defect the census found in MedCare-rs; the
honest fix is D-MCAL-4's `veto()` route, which now exists. MedCare-rs is covered
at symbol level plus in-tree pins rather than by a compile, and that asymmetry
is stated as a LIMITATION in §3 rather than reported as a pass. §5 records what
the gate does not certify, including the 15 other dependent repos whose
non-involvement rests on a grep.
Discharges F-MUL-1 and F-MUL-2. Two methods, no type: `KanbanColumn::advance()`
(forward successor) and `KanbanColumn::veto()` (Prune iff legal — the Libet
free-won't edge). `advance_on_gate` now delegates to both, so one copy of the
DAG rule survives and MUL-holding callers are unaffected. The gap being closed:
the only prior route into the DAG demanded a TrustTexture AND a FlowState, so a
domain that measured neither had to invent both — which is exactly what ada-rs
(consent veto) and medcare-first-thought (evidence contradiction, 4 sites) did.
Since routing never read those coordinates, naming the transition directly
loses nothing and fabricates nothing. D-MCAL-5's prohibition is respected: no
fourth gate enum, because these are transitions named as transitions rather
than a new verdict vocabulary; "stay put" is `None` and needs no symbol.
CORRECTED same-day after codex review: the original entry claimed anti-vacuity
was satisfied MECHANICALLY because the falsifier file fails to compile against
`main`. That was a naming artifact, not a capability proof — `next_phases()` is
public on main and already exposes `Prune`, so the veto was always expressible by
hand. The honest scope is narrower and still real: the obvious route
(`advance_on_gate`) demanded two calibration coordinates, so both measured
producers invented them; naming the transition makes the honest route the
reachable one. `veto_agrees_with_the_pre_existing_next_phases_route` pins the
equivalence so the wrappers cannot drift from the DAG walk they wrap. Each case additionally proves the domain route is IDENTICAL to
the fabricating route it replaces, which is F-MUL-5's premise (removing the
fabrication costs no behaviour), and exercises advance/stay/veto from one domain
axis so no arm can pass by accident.
## 2026-08-27 — DECIDED + LANDED (D-MCAL-2): the two gate-returning trait methods, `crates/lance-graph-contract/src/{mul,plan}.rs`

Fate decided on the D-MCAL-1 census, not on argument. `PlannerContract::gate_check`
is REMOVED: zero implementors org-wide, zero callers, and invalid at three
points (returns the execution-gate type; takes `SituationInput` so a planner
trait performed a MUL assessment; could not express the planner's own
Proceed/Sandbox/Compass shape). The two in-tree `.gate_check(` call sites bind
the planner's INHERENT method returning `Gate` and are untouched — the removal
is source-breaking in principle and provably inert in practice.
`MulProvider::gate_check` is DEPRECATED rather than removed: it has one
external implementor (ada-rs), so removal waits for D-MCAL-4 to express the
domain fact as a domain fact and D-MCAL-6 to build it green. The trait keeps
`assess` (the legitimate direction: situation in, calibration state out) and
`compass`. Both stale doc-comments corrected — neither trait was implemented by
lance-graph-planner, and crewai-rust/n8n-rs were evicted 2026-06-21. F-MUL-5's
MUL half is discharged by three new falsifiers proving both genuine arms
(Dunning-Kruger, allostatic depletion) are readable straight off
`MulAssessment` with no verdict constructed, plus the mandatory can-stay-silent
twin on a non-degenerate input and an axis-independence check (F-MUL-7's
premise at the surface D-MCAL-2 keeps).
## 2026-08-27 — DOC-FIRST + PINNED (D-MCAL-3): the execution gate named for what it is, `crates/lance-graph-contract/src/{mul,kanban}.rs`

`contract::mul::GateDecision` gets a "what this type actually is" section: it
is the EXECUTION / COMMIT gate, not MUL's output, and it lives in a module
called `mul` for historical reasons that have been misleading consumers for as
long as the name has existed. The consumer table is inlined from the D-MCAL-1
census — kanban phase moves, ActionState, tier-router Rest dispatch, supervisor
next-column; none routes to a compass, an exploration, or a learn-first path,
and none reads the calibration payload. The MUL-shaped output the diagram calls
for already exists as the planner's `MulGateDecision{Proceed, Sandbox, Compass}`.
NO rename: it would touch four in-tree consumers plus two external repos and
bury a semantic decision inside a mechanical diff, so the symbol move is its own
PR, tracked as `ISS-MUL-GATE-NAMED-FOR-THE-WRONG-LAYER` and blocked on D-MCAL-4
+ D-MCAL-6. Three falsifiers pin the behaviour so a future change is a diff, not
a drift: `Hold` returns None from EVERY column (F-MUL-4's red state — a
phase-stay with no learning path, OQ-MCAL-2); its anti-vacuity twin proving
`Flow` does move and does not invent successors the DAG lacks; and a routing
test proving two `Block`s with DIFFERENT (texture, flow) pairs route identically
from every column — the naming evidence in executable form.
## 2026-08-27 — LANDED (D-MCAL-4): domain evidence routes the phase DAG without MUL ground, `crates/lance-graph-contract/src/kanban.rs`

Discharges F-MUL-1 and F-MUL-2. Two methods, no type: `KanbanColumn::advance()`
(forward successor) and `KanbanColumn::veto()` (Prune iff legal — the Libet
free-won't edge). `advance_on_gate` now delegates to both, so one copy of the
DAG rule survives and MUL-holding callers are unaffected. The gap being closed:
the only prior route into the DAG demanded a TrustTexture AND a FlowState, so a
domain that measured neither had to invent both — which is exactly what ada-rs
(consent veto) and medcare-first-thought (evidence contradiction, 4 sites) did.
Since routing never read those coordinates, naming the transition directly
loses nothing and fabricates nothing. D-MCAL-5's prohibition is respected: no
fourth gate enum, because these are transitions named as transitions rather
than a new verdict vocabulary; "stay put" is `None` and needs no symbol.
Anti-vacuity satisfied MECHANICALLY rather than by assertion: the falsifier file
compiled against `main` fails with `no method named veto` / `no method named
advance`, which is the red state in its strongest form — on main the domain path
does not exist. Each case additionally proves the domain route is IDENTICAL to
the fabricating route it replaces, which is F-MUL-5's premise (removing the
fabrication costs no behaviour), and exercises advance/stay/veto from one domain
axis so no arm can pass by accident.
## 2026-08-27 — DECIDED: NO fourth gate enum, and no promotion either (D-MCAL-5), `crates/lance-graph-contract/src/mul.rs`

The deliverable asked: if a public MUL output is still needed, derive it from
the planner's Proceed/Sandbox/Compass, never invent a fresh enum. Measured
answer, CORRECTED same day after codex review — the original "nothing needs
deriving" was too strong. The distinction it missed: the arms' PAYLOADS are
reachable from the contract; the arm SELECTION is not. `planner::mul::gate::check`
branches on five conditions; two live on `MulAssessment` and are checkable here
(MountStupid, complexity_mapped, both routing to Sandbox), but three test
`TrustTexture::{Murky, Dissonant, Fuzzy}` — planner-private variants the
contract's four-variant enum does not contain, and `Fuzzy` is precisely what
selects Compass over Sandbox. So a contract-only consumer cannot tell those two
arms apart at all, and the public-output gap D-MCAL-5 was asked about is REAL
and still OPEN. The conclusion this forces is stronger than the original, not
weaker: the gap is not enum-shaped. Minting Proceed/Sandbox/Compass here would
produce a type this crate cannot populate, because the selection needs a trust
vocabulary that does not exist on this side of the boundary. The blocker is
OQ-MCAL-1 (two MUL implementations, disjoint TrustTexture vocabularies, neither
ruled canonical), and a fourth gate enum would only hide it behind a type always
constructed from a guess. Sandbox's blocker list also corrected: FOUR blockers,
not one — D-PERSONA-5 for both halves, plus the unconfirmed `awareness.revise`
signature, D-ATOM-1's `axis_key` type and D-ATOM-5's tombstone wiring for the
revision half alone, which is now pinned separately so D-PERSONA-5 landing
cannot make the revision half look unblocked. `Proceed
{ free_will_modifier }` IS `MulAssessment::free_will_modifier`, a public f64
field computed by `compute`. `Compass` IS `CompassResult` /
`CompassDecision{StaySurface, GoMeta}`, already the declared return of
`MulProvider::compass` and strictly richer than the planner's payload-free arm.
`Sandbox` is T10's operator ruling — Sandbox := Counterfactual + Revision — so
its carrier is `contract::counterfactual`, which is DECLARED BUT NOT
IMPLEMENTED: both `CounterfactualMailbox::new` and `revise_if_minority_wins`
are `todo!()`, blocked on D-PERSONA-5. That third row is stated honestly rather
than glossed, and pinned with a `#[should_panic]` falsifier so the day the
scaffold lands the pin fails and forces the table to be corrected instead of
going stale. Consequence recorded in the contract source where a type might
otherwise have gone: a future session finding the contract cannot express
Proceed/Sandbox/Compass must NOT conclude an enum is missing — two arms are
here and the third is a scaffold with a known blocker. `MulHint{Trusted,
Explore, Sandbox, Human}` stays not-adopted. Side finding filed as
`ISS-PLANNER-SANDBOX-STILL-CARRIES-FREE-TEXT`: the planner's `Sandbox { reason:
String }` still carries the heap-allocating free-text field #1045 removed from
the contract's gate — same defect, one crate over, and unfixable today because
its typed successor is the blocked scaffold.

## 2026-08-27 — MEASUREMENT COMPLETE (no code, no type): per-symbol MUL consumer census, `.claude/plans/mul-consumer-census-v1.md`

Discharges D-MCAL-1. Nine symbols from `contract::mul` + `contract::plan`,
resolved to defining module first (four distinct types answer to
`GateDecision`/`TrustTexture`; the bare name over-counts 906:36). Dependent
repos found by one org-wide manifest search: 58 manifests, 17 repos, MUL
symbols in four. Three corrections to the calibration plan, filed as an
addendum: (C1) the `Hold/Block { texture, flow }` payload is INERT at every
class-C consumer — all four destructure `{ .. }`, so the type demands data no
consumer of that arm reads, which is T6's second-projection argument in
counted form; (C2) `PlannerContract` has ZERO implementors org-wide and its
`gate_check` takes `SituationInput` not `MulAssessment`, invalid at three
points not two; (C3) MedCare is confirmed not presumed, at FOUR sites, with
the fabrication documented in-source by its own author ("descriptive, not
behavior-affecting") — nothing in that crate measures either coordinate.
ada-rs's adapter is sharper than "class B": two of three non-Flow arms are
genuine MUL (Dunning-Kruger, allostatic load); exactly ONE — the consent veto
— is domain evidence, and that is the arm #1045 broke. F-MUL-1 and F-MUL-2 are
now RED-on-main with file:line evidence, satisfying the anti-vacuity rule
before any code moves. A sixth `TrustTexture` found for OQ-MCAL-5
(`ada-rs/src/memory/trust.rs`, the planner's five-variant vocabulary beside
that same crate's import of the contract's four). Build half of F-MUL-6 is
NOT discharged — that is D-MCAL-6.
## 2026-08-26 — PROPOSAL (unbuilt, PLAN/BOARD ONLY): a recorded alpha is instrumentation until it is interventionally load-bearing, `.claude/plans/alpha-interventional-faithfulness-v1.md`

Humility about INTROSPECTION, where #1057 was humility about the world. Two
axes: interventional faithfulness (does perturbing the claimed internal state
move the next transition?) and causal-graph faithfulness (does the traversal
preserve the actual edges, not merely the right entities?). Measured target:
`contract::dispatch_mode` elects Domain -> DispatchMode per dispatch from
exactly the claimed states (gate / surprise / dissonance / DK veto), never
stores the election, AND pre-declares its own null ("reads only LOGICAL markers
+ optional MUL — never qualia") — so the can-fire and can-stay-silent arms both
have shipped, typed targets and the silent arm falsifies a documented claim.
Five-metric stack (Entity / Relation / Interventional / Epistemic /
Counterfactual-Necessity faithfulness), the last three computable natively from
an execution receipt without an LLM judge. Three banking rules: falsifier not a
memory subsystem; topology must beat a shuffled-edge null before any derived
view is canonical; tail tests change an edge's evidence, never CE64's meaning.
Literature is operator-supplied and UNVERIFIED in session — recorded as
provenance, never as evidence. D-AIF-1..6, F-AIF-1..5.
## 2026-08-26 — MEASUREMENT REPORT (no code, no type, no rename): Octopus causal-CoT contract + related-work audit, `.claude/plans/octopus-causal-cot-audit-v1.md`

Audits the "domain-conditioned causal Graph-CoT over resident causal topology"
thesis against measured source across three repos (lance-graph, MedCare-rs @
572eb87, OGAR @ c02efa1, the latter two read-only). Headline measurements:
`grep -ri octopus` returns ZERO tree-wide (the name is session-external, so
nothing must be renamed); no thought-graph population exists anywhere, so
F-OCT-10 is satisfied by absence rather than by a guard; `AttentionMaskSoA` has
NO production consumer and the transition function (`elect_mode` -> `DispatchMode`)
never reads it, so alpha is observational, not load-bearing; `SettlementCell::cell()`
never reads `CausalTopology`, so entropy and causal ground do not yet meet;
`ReasoningBand` 61..63 is minted, round-trip-tested, asserted-untouched — and
gates nothing, because OGAR (the ClassView producer) never mints a `band_reading`
declaration. Six of ten F-OCT falsifiers are EXPECTED-FAIL today, one is N/A,
two vacuous, one likely-pass. Corrects the brief on two points: alpha is a flat
LRU residency receipt (not a projection), and `Domain` in-tree is Cynefin
(Clear/Complicated/Complex/Chaotic/Confused), not subject matter — so
"domain-aware" is ambiguous inside this codebase. Adds the Causal-Audit ablation
correction (FGVA admission is load-bearing at 96%->15% Path Reach; TAP Top-K is
worth only 3.3pp over random prune, which becomes the FLOOR any claimed topology
must clear). Naming: do NOT adopt Octopus publicly and do not rename; the
measured architecture is Graph-CoT-shaped (closest published relative is Luo
et al., completion-by-retrieval), and the differentiator is the two CE64 fields,
neither of which any producer stamps yet. Consumes and does not re-plan #1057
(entropy/closure/59-60), dacr7-band-reading, alpha-channel-rung-overlay,
counterfactual-rung3-closure. D-OCT-1..10 = the falsifier table.

## 2026-08-26 — PROPOSAL (measured, unbuilt): entropy measures closure, bits 59-60 tell whether it is causally earned, `.claude/plans/entropy-closure-causal-ground-v1.md`

Law under test: entropy finds the holes, causal topology (CE64 59-60,
`CausalTopology` lens under the D-ACR-7 band-reading contract) gives them
shape, the reasoning band (61-63) controls what kind of bridge may cross them
as a PERMISSION level (never a confidence float), Counterfactual + Revision
tests whether the bridge carries explanatory weight. Measured: the operator's
cross-product already ships as `SettlementCell` (Crystal/Glass/
GroundedUnresolved/Fog; Glass = suspicious closure = the humility cell), with
settlement's own correction adopted (entropy refines, closure×competence
define); six uncoordinated entropy surfaces enumerated; MUL/DK already
approximates felt-minus-demonstrated. Only new mechanism: the CausalTopology
census per basin feeding the competence axis (D-ECG-2) + the Sudoku walker
(constraint-directed epistemic completion, D-ECG-6). D-ECG-1..6, F-ECG-1..7.

## 2026-08-26 — PROPOSAL (unbuilt, PLAN/BOARD ONLY): MUL calibrates, it does not adjudicate, `.claude/plans/mul-calibration-not-verdict-v1.md`

Storno-successor to `mul-gate-outcome-vs-ground-v1` (#1054), whose thesis is
withdrawn the same day. Two corrections in order: (1) restore axis orthogonality
— `TrustTexture` (calibration) and `FlowState` (Csikszentmihalyi challenge/skill,
whose measured consumer is `FlowState → StyleFamily` thinking-style adaptation)
are independent coordinates `MulAssessment` already carries apart, fused by
#1045 into `Hold{texture, flow}` at the boundary where the caller already holds
both; (2) `DOMAIN EVIDENCE → MUL CALIBRATION → PLANNER HINT`, not OUTCOME vs
GROUND. Measured: two parallel MUL implementations with disjoint TrustTexture
vocabularies; the planner's `MulGateDecision{Proceed, Sandbox, Compass}` matches
the operator diagram's gate verbatim; every in-tree consumer of
`contract::mul::GateDecision` is an execution/commit gate; ZERO in-tree
implementors of `MulProvider` / `PlannerContract`. `GateLevel` withdrawn; no
`MulHint` invented. Issue: `ISS-MUL-GATE-OUTCOME-COUPLED-TO-PRODUCER-GROUND`
(storno appended).

## 2026-08-26 — PROPOSAL (unbuilt): separate the gate OUTCOME from producer-owned GROUND, `.claude/plans/mul-gate-outcome-vs-ground-v1.md`

Follow-up arc to #1045 (`GateDecision` de-stringing) and #1052 (ordinal
alignment). #1045 fixed the MUL hot path correctly but promoted MUL-specific
ground (`TrustTexture`, `FlowState`) into the public gate outcome, so no
producer can say `Block` without claiming MUL provenance — measured break:
`ada-rs/src/contract_impls.rs:72` against an unbound git dep. The plan splits
`GateLevel` (public, `#[repr(u8)]` 0/1/2) from producer-owned ground (which
stays with the producer and reaches the record via witness/alpha), keeping
#1045's typed heap-free evaluator untouched. Anti-goal: no `GateGround` sum
type in the contract. Durable half: a source-breaking contract change is not
verified until known unbound-git consumers BUILD against the proposed head.
Issue: `ISS-MUL-GATE-OUTCOME-COUPLED-TO-PRODUCER-GROUND`.

## 2026-08-26 — PROPOSAL (unbuilt): grounding descent via cognitive Maslow — ΔF-stalled elevation walks the needs ladder over revisions + observations, `.claude/plans/grounding-descent-cognitive-maslow-v1.md`

When elevation fails to lower F (`ΔF ≥ −EPIPHANY_MARGIN` on a RungShift), walk
the cognitive-Maslow needs ladder bottom-up over the revision history and
observations (`witness_fabric::{belief_runs, suggest_reopening, resolve_chain}`
+ `counterfactual.rs`), short-circuit at the first dirty level, certify a clean
ground rather than staying silent. Supplies the `outcome_at` oracle
`witness_fabric`'s doc prescribes as consumer-side. Fixes F-0's unreachable
crown by construction (G5 reachable only through four clean gates).
Plan: `.claude/plans/grounding-descent-cognitive-maslow-v1.md`.

## 2026-08-25 — PROPOSAL (unbuilt, unprobed): Kognitionswirtschaft v1 — typed epistemic deficits close the Maslow gap in the MUL gate, `.claude/plans/kognitionswirtschaft-v1.md`

Operator-initiated: *"maslov model Heckhausen Rubikon Libet ist
Kognitionswirtschaft."* Three of the four layers exist already —
`CycleBudget` prices the Libet window in µs (`elevation/cycle.rs`),
`rubicon_witness` reads the Heckhausen crossing (D-ACR-8), the MUL gate
holds at the deliberation boundary. The missing fourth is the demand
signal: `GateDecision::Hold { reason: String }` grounds a hold in PROSE,
so every Hold spends budget on "more context" indiscriminately. The plan
adds one `#[repr(u8)]` deficit enum (Signal / Stability / Relation /
Warrant / Mobility, ported from `ada-consciousness/atoms/
cognitive_maslow.py` with agnostic names), widens `MulAssessment`
additively, and wires deficit → typed supply request. Headline finding
(F-0, candidate `E-THE-CROWN-NEVER-FIRED-1`): the ancestor's fifth level
is UNREACHABLE code — `NAVIGATION.satisfied = True` hardcoded
(`:207–208`) — because rigidity is a trajectory property no field
snapshot can see; the port defines it as a window predicate over the
resolution loop's own history. Load-bearing falsifier F-KW-TARGETED-1:
resolving the *named* deficit must beat resolving a *random* one against
a shuffled control, or the taxonomy is decoration. D-KW-1..6, six
falsifiers, each with can-fire and can-stay-silent legs.

## 2026-08-24 — §7's three falsifiers RUN: `PROBE-R2IL-BPE-RECOMBINATION-FALSIFIERS-1` (4/4), splice legality 10.1%, round-trip confirmed, counterfactual lane distinguishes at the real v2-only scope

Autoattended (1 Sonnet worker, orchestrator independently re-verified
bit-for-bit before landing). Resolves the proposal doc's three §7
questions, previously unrun: F1 — 107/1056 ordered macro pairs (10.1%)
admit a real type-legal splice point via genuine def-use edges; F2 —
substitute/duplicate/delete round-trip through B4-equivalent decode,
with a corrupt-table falsifiability demo proving it's a real check; F3 —
`deposit_counterfactual`+`FreeEnergyComparison::minority_wins()` (the
REAL shipped v2 half — `CounterfactualMailbox`/`revise_if_minority_wins`
are `todo!()` stubs blocked on D-PERSONA-5, never called) distinguishes
an evidence-matched baseline (`false`) from the strongest recombined
splice pair (`true`) against the identical weak majority. Two honest
design refutations recorded in the probe's own comments before landing
on the final pairing. Entry: `E-R2IL-BPE-RECOMBINATION-FALSIFIERS-CONFIRMED-1`.

## 2026-08-24 — PROPOSAL (unbuilt, unprobed), CORRECTED: typed genetic recombination over Learned/Explore PALETTES (not a 12-byte genome), `.claude/plans/r2il-bpe-typed-genetic-recombination-v1.md`

Follow-on to the POC below. **Architecture correction, same day:** the
proposal's §1 originally read `StyleLane::{Learned,Explore}`'s 12-byte
payload as ONE style's ordered macro-genome (up to 12 macro-id bytes for
one row). Corrected: `soa_view.rs:41` documents each lane as **12
palette256-indexed slots, one per `StyleFamily` ordinal** — each byte
selects one of **256** entries in that lane's OWN palette, a separate
256-wide address space per lane. Corrected architecture: `System[256,
native Rust, fixed] | Learned[≤256, R2IL x BPE] | Explore[≤256, R2IL x
BPE]`, addressed as `Frozen byte -> SystemPalette[id] -> native Rust`,
`Learned/Explore byte -> {Learned,Explore}Palette[id] -> R2IL x BPE
microcode`. `ogar-loco` ROUTES that microcode into the palettes; it does
not have to own one `FnIndex` per macro (see the POC entry's own 90-slot
demotion below — same correction, same day). Four typed operators still
proposed (splice/substitute/duplicate/delete), each requiring a
live-out/live-in contract check over R2IL's typed operands — none built.
Selection still routes through the EXISTING
`FreeEnergyComparison`/counterfactual-lane verdict path (PR #998) — a
candidate SOURCE, not a second admission gate. **Status: spec only — do
not treat any of §3-§5 as a finding until probed; §1's palette correction
is architecture-review-verified against shipped code, not itself a probe.**

## 2026-08-24 — R2IL x BPE POC, corrected twice: real per-merge-id measurements (codex review) + the 90-slot number demoted from "ceiling" to "one encoding's headroom" (architecture review)

Autoattended POC (`PROBE-BPE-R2IL-LOCO-MICROCODE-1` 10/10, re-measured
after two review passes). The companion stamp-cascade probe was SPLIT OUT
to its own PR (orthogonal design decision, muddied this receipt) — see
its own entry. Headline: BPE over def-use chains saves 113.4 tokens/merge
vs 50.1 for linear — relabeled from "2.3x denser compression per domain
slot" to **"occurrence-stream savings per merge, not proven compression
superiority"** (the chain-occurrence input overlaps/double-counts Op
rows; normalizing by merge count doesn't remove that confound).
**The 90-free-`FnIndex`-slots number is DEMOTED**: it is the headroom of
ONE encoding choice (one FnIndex per macro), NOT the autopoiesis
vocabulary ceiling — `StyleLane::{Learned,Explore}` are 12
palette256-indexed slots (256 entries each), a wholly separate address
space `ogar-loco` merely routes into (see the proposal entry above).
**B5 re-measured (codex P2):** real per-occurrence `Episode::ins` arity,
not merge-tree edge count — 7 fit Pairs, **13 fit Triples** (was 26), **11
fit Quads** (was 0), **2 fit NONE** (was 0) — the "0 fit NONE" framing was
too triumphant. **INV3 re-measured (codex P2):** per learned-merge-id, not
per B6 final-encoding-signature group (27 groups ≠ 33 macros, the wrong
unit) — 33 macros, top-5 episodes-per-mint now [86,90,63,80,56].
Three exploratory cross-checks (HighHeelBGZ stride-as-role, bgz17 HHTL
scent-prune-then-escalate, BGZ-HHTL-D shared-palette amortization) still
hold on the corrected measurements. All fixes reverified by full
recompile + rerun against the real corpus. Entry:
`E-BPE-OVER-DEFUSE-CHAINS-BEATS-LINEAR-AND-FITS-LOCO-1`.

## 2026-08-24 — PROBE-STAMP-MORTON-CASCADE-1 (7/7), split out from the POC above: φ-Weyl stamp cascade under an explicit PRECISION ruling

Builds a 2-level Morton cascade over the shipped `Stamp(u64)`. For a
bijective id->leaf map, every coprime stride gives IDENTICAL
discrimination (39/17/11/41 produce the same word counts/conservatism) —
φ-Weyl (`LEVEL0=39`, `LEVEL1=17`, `WEYL_OFFSET=21`) is adopted as the
CANONICAL choice (`[FORMAL-SCAFFOLD]`'s φ-Weyl pillar), explicitly NOT a
measured performance win. Measured TENSION: coprime strides maximize
spread (65 words @ N=143, max discrimination); `gcd>1` strides concentrate
(17/9 words, coarser). Operator ruled PRECISION over amortization, so
spread was chosen. Real corpus: cascade pooled=143 dropped=0 vs shipped
flat Stamp pooled=64 dropped=79 (55.2% CHOICE-dropped) — reproduces
`PROBE-STAMP-CAPACITY-1`'s K3 exactly, zero-loss on the cascade side.
Load-bearing constraint: a stamp address must be a pure function of the
SOURCE ID, never arrival order. **Doc-comment correction (codex review,
P2):** a prior claim that FINE-first's tier 0 is "bit-identical" to the
shipped `Stamp` was WRONG post-φ-Weyl-adoption (`root_leaf(0) = 21`, not
`0`) — corrected to "same fold-cardinality shape, not bit-reusable"; M1/M4
compare against the real `Stamp::source` directly and were unaffected.

## 2026-08-23 — R2IL WAVE: chain carrier confirmed, optimization-transfer measured, boundary named

Autoattended 6-slice wave (4 Sonnet probes, 1 Sonnet scribe, 1 Opus synthesis,
1 Haiku guarded executor). Four new probes, all green: the def-use chain carrier
beats the opcode window 27 vs 97 signatures and 0.887 vs 0.505 top-10 occupancy
with 95.9% of top-chain occurrences skipping past adjacency (F-10, confirms
#1014's prescription); the idiom vocabulary survives optimization 10/10 with the
optimizer ADDING 33 trigram types (F-9, partial-survival pre-registration
refuted in place); the convention's residual EXCEEDS its classified output
0.478, 88.1% one named reason — which qualifies every finding in the arc as a
seven-opcode-projection claim, not an x86-64 claim (F-11); and the Stamp loss
curve is 0 at N<=64, 55.2% at N=143 (F-12, input to the pending operator
ruling). Consolidated reference: `.claude/knowledge/r2il-behavioral-carrier.md`.
Entry: `E-THE-SEVEN-OPCODE-PROJECTION-IS-NOT-X86-AND-THE-CHAIN-CARRIER-WINS-1`.

## 2026-08-23 — R2IL REAL-EPISODE MEASUREMENT (closes the Phase-2 named-not-built item)

`PROBE-R2IL-REAL-EPISODES-1` (5/5) runs the frontier loop against the REAL
ruff-side harvest (143 functions, 17,557 typed facts, Release
`r2il-harvest-pass1`; env-gated, never fabricated). Measured: opcode
matching over-admits 99.7% on the top real idiom (1/380 dataflow-chained vs
31.5% adjacency base rate) — the macro carrier must be the def-use chain,
never the linear opcode window; real streams collapse to 97 trigram types
vs 264 shuffled (the top-1-count pre-registration was refuted and is
recorded in place); the Stamp mod-64 ceiling BINDS at 143 episodes
(~26% evidence CHOICE-dropped for the widest idiom — feeds the Step-2 stamp
residue item). Reader cross-validated against ruff's committed census,
exact. Entry: `E-REAL-CODE-INTERLEAVES-THE-OPCODE-MACRO-IS-NOT-A-DATAFLOW-PIPE-1`.

## 2026-08-23 — STYLE-MICROCODE FRONTIER, PHASE 2 (R2IL typed ops; the falsification intervention is load-bearing)

`PROBE-R2IL-FRONTIER-PHASE2-1` (7/7) lifts the Phase-1 frontier loop
(revise + Stamp + CHOICE — nothing new) onto R2IL-shaped typed behavior
ops (probe-local mirror of `ruff_r2il` FactKind/Varnode discipline; ruff
never imported). Result: typed operand signatures make BEFORE + TYPED
EDIT = AFTER checkable at machine-state level, and the headline R6 gate
shows a reckless macro (right value, wrong register, clobbers callee-saved
r3) driven to e=0.812 — above the trust bar — by a sloppy happy-path
oracle, refused ONLY by the falsification intervention. Happy-path RL
would have learned the clobber. Sizes in the fence gate are MEASURED
(Vn=8B, R2Op=28B, MachState=32B; first run failed on guesses — the gate
working). Next measurement (named, not built): real FunctionBehavior
episode streams from the ruff-side corpus. Entry:
`E-HAPPY-PATH-RL-WOULD-HAVE-LEARNED-THE-CLOBBER-1`.

## 2026-08-23 — STYLE-MICROCODE FRONTIER, PHASE 1 (learner = revise + CHOICE; Phase 2 = R2IL, recorded)

`PROBE-STYLE-MICROCODE-FRONTIER-1` (9/9) maps the operator's intent —
thinking styles as microcode with Autopoiesis-frontier reinforcement —
onto shipped machinery and finds **no learner subsystem is needed**:
styles are ordered groups of typed ops; frozen + explore coexist as a
superposition over one op vocabulary; outcomes revise style-level NARS
claims at runtime (stamped, double-count-inert); dispatch is
expectation() + measured cost, flipping to the cheaper PROVEN style;
freezing is the LearnedSurvivedTests admission predicate (#1011) at the
style level; cheap-but-failing exploration is never reinforced (F6);
evolution mints new frontier variants without mutating frozen microcode.
Per-style learned state = one TruthValue + one Stamp, both shipped.
**PHASE 2, recorded not built:** R2IL is the way richer op vocabulary
(reconstructible typed behavior — typed drill, interventions,
counterfactuals) and the identical loop lifts onto it once Phase 1's
shape is ruled sound; V4 classid stays provisional, no R2IL type
imported. **Widened synthesis recorded as hypothesis (three IFs, zero
decisions): R2IL × BPE with OGAR-loco-shaped routing macros, V4 as the
thinking-dynamic plane** — each conditional on measured recurrence per
the root order's admission conditions; nothing built or reserved.
Board: `E-THE-FRONTIER-LEARNER-IS-ALREADY-SHIPPED-1`.

## 2026-08-23 — MULTI-GROUP MEMBERSHIP PROBE (root order executed; carrier UNDECIDED)

`PROBE-MULTI-GROUP-MEMBERSHIP-1` (11/11) executes the operator's root
order: the simple primitive FIRST. Multi-group membership is proven —
one resident item in 2+ groups with a third addable (M1), one canonical
`Membership` relation with inverse views (M2), masks as
delete/rebuild-safe derived artifacts (M3), zero population movement
across join/leave (M4), and scope inheriting down while cross-subtree
membership stays pure relation topology (M5: GROUP MEMBERSHIP IS RELATION
TOPOLOGY, NOT HHTL ANCESTRY). Behavioral half over #1001-shaped receipts:
exact replay (B1), recurrence measured and honestly labelled as
driver-recurrence (B2), ordered-group reconstruction with order preserved
(B3), repeated-but-refused behavior structurally excluded from macro
candidacy (B4/F6), and grouping currently ADDING bytes over raw receipts
(B5). **BEHAVIORAL COMPRESSION CARRIER: UNDECIDED** — production-scale
recurrence unmeasured; if too rare, the correct result is NO BPE. Board:
`E-MEMBERSHIP-IS-PARTICIPATION-NOT-ANCESTRY-1`.

## 2026-08-23 — TOKEN-BPE GEOMETRY PROBE (bounded; verdict CAN-FIT, NOT YET BUY)

`PROBE-TOKEN-BPE-GEOMETRY-1` (8/8) answers the bounded operator question:
can BPE act as a reconstructible intake tokenizer over the fixed `6×(8:8)`
geometry without touching HHTL, classid semantics, or the resident ABI?
**Yes it fits** (3.35× on the real in-tree KJV scene, byte-exact decode,
`[u8;12]` Copy particles, zero classid involvement) — **nothing yet
justifies a production carrier** (one fixture-scale corpus; the scale
corpora are absent and reported absent). Reading C (BPE over lawful byte
symbols) is the clean candidate; reading B is pair-encodable but its merge
tree is MEASURABLY not a radix prefix partition (3 same-depth prefix
collisions) — a merge tree is not the ontology tree, now as a fact.
Surprises: scoped vocabularies LOST to global here (19% more tokens);
vocab saturated at 180/255; EVERY verse overflows one particle (p50=4) so
continuation rows are the norm. Board:
`E-TOKEN-BPE-CAN-FIT-NOT-YET-BUY-1`. **Hard fence maintained:** this is
TOKEN BPE; the behavioral-BPE / multi-group-membership investigation is a
separate queued deliverable and inherits nothing from this result.

## 2026-08-23 — STEP 2: the open distributions MEASURED (addendum closed)

`PROBE-COPULA-DISTRIBUTION-1` (5/5) ran the two distributions the addendum
named as open, and corrected the addendum twice. **`nars::facet_fold` (M26)
already carries the copula losslessly in the M20 resident register** — a
2-bit tag on rail 1 plus `Rel`'s u16 across rails 1+3, round-trip-exact on
all 16 measured statements, **0 extra bytes, zero classid involvement**; the
addendum's "sparse relation rows" was a hypothesis for shipped code.
**"KJV Rel-heavy" was REFUTED** — real KJV through the real `stance`
producer is Inh-dominated (Inh 13 vs Rel 2), so a Rel-heavy regime is
UNDEMONSTRATED rather than unmeasured. **"tactics Impl" was a phantom**
(tactics emits only Inh/Sim). Step 2's `cop` item now has a RECOMMENDATION:
candidate **E — existing-tenant composition via `facet_fold`** — already
shipped and costing nothing, so the still-blocked whole-KJV *scale*
measurement does not gate adopting it.

## 2026-08-23 — STEP 2 ADDENDUM: the copula correction (retraction + measurement)

`.claude/plans/belief-abi-step2-addendum-copula-v1.md` — operator-directed
correction of the ruling request's Item 1. **Retracts** `Copula → classid
reference` (C1–C4 proved `COPULA ≠ RAIL PLACEMENT`, which never implied
`COPULA = CLASSID`); **states the law** (CONTENT NEVER TRAVELS IN CLASSID —
classid selects the reading); **measures** the Active-Directory
group/membership interpretation on shipped operators
(`PROBE-COPULA-GROUP-MASK-1`, 9/9: copula content resident in relation
rows, groups as lossy-by-design ergonomics, members/memberOf as inverse
views over one relation, no ancestry-faking, one classid across four
copulas, one-pass group ∩ region ∩ condition composition); and **proposes
NO mint** — candidate homes graded with masks-alone rejected as sole
carriers and workload-scale distributions (KJV Rel-heavy, tactics Impl)
named as the open measurements. Board entry:
`E-CONTENT-NEVER-TRAVELS-IN-CLASSID-1`.

## 2026-08-23 — BELIEF-ABI-RESTORATION-1 STEP 2 (ruling request — awaiting operator decision)

`.claude/plans/belief-abi-step2-ruling-request-v1.md` — prepares the
charter's Step 2 (*"operator ruling on the residue, per item, not
wholesale"*). **Makes no ruling**; every entry is a labelled
[RECOMMENDATION] with its own falsifier.

Headline: **five probes moved four of the six residue items since Step 1**,
so the ruling should be made against the current state, not #1006's table.
`cop` is SETTLED as not rail-expressible (this PR's C1–C4 — a rail is the
taxonomy, a belief is a claim about it). `stamp` is **provably irreducible
to geometry** (#1009 G3) and is the one genuine mint candidate. `rung`
**conflates two independent axes** (#1011 E3) and both halves are
ELIMINATION candidates, not mint candidates — though the depth-is-derivable
result is one fixture and is flagged as the document's weakest claim.
`contradiction` is the wrong SHAPE, not merely unwired (#1010 F1): a
magnitude cannot express Auslöschung. `truth` is unchanged
(compose-don't-mint); `premises` defers to the open address question.

## 2026-08-23 — TARSKI-MARKOV-HHTL (open-questions register — HELD, not a plan)

`.claude/plans/tarski-markov-hhtl-seam-v1.md` — **holds open questions;
proposes no mechanism and licenses no work.** Motivated by
`.claude/board/EPIPHANIES.md`
`E-STREAM-ORDER-VS-PREFIX-TREE-NEITHER-ACCUMULATES-1`: the operator-ruled
tree-overlay delegation for `Belief.rung`/`stamp` has NO shipped
implementation, and its two closest candidates both fall short in
different ways — `deepnsm-v2::wave::WitnessStream` is a stream-order
(total-order-over-time) reading that disclaims accumulation by name
(`E-NO-BUNDLE-STANDING-WAVE-1`); `AttentionFocusFacet` is a prefix-tree
(partial-order-over-address) containment reading with no fold operator.

**A first revision of this entry said Step 3 "must COMPOSE" the two. That
is withdrawn.** From *A is not it* and *B is not it* the only conclusion
is *we do not have it* — never *A × B is it*. The withdrawn composition
also proposed rebasing a version-ordered stream into "address-scoped"
order, which is exactly the semantic type drift the DOCK/ROUTE separation
exists to prevent (time is time; address is address), and risked
re-entering the memory escape through a newly materialized owned `Vec`.

What the file now carries: open questions Q1–Q5 (is depth reconstructible
from SUPPORT topology at all — needing no address; what must a `Stamp`
replacement preserve, given its identity semantics are disjointness /
overlap / source-set union / no-double-count, which a generic commutative
fold does not supply; can a `Belief` acquire an identity-derived address;
is route provenance load-bearing; **is there a mechanism neither candidate
resembles**), plus standing fences that bind any future answer. Nothing
here is startable; the next legitimate step is `BELIEF-ABI-RESTORATION-1`
Step 2.

## 2026-08-21 — D-ACR-7 BAND-READING CONTRACT (council-ratified spec)

`.claude/plans/dacr7-band-reading-contract-v1.md` — the 59..63 reading
contract, ratified through a full 5+3 council (3 BLOCK(P0) raised and
resolved; run details in AGENT_LOG same date). One contract, TWO carriers:
`CausalEdge64` (muscle memory) and `CausalEdgeV3` (granularity — whose own
module doc states the problem the contract solves: *"which lens the ordinal
was written through is the producer's knowledge, not the conversion's"*).
Design: total `ClassView::band_reading` declaration lookup (sibling-consistent
with `rail_carving`/`edge_codec_flavor`) + fallible `BandReading::project`
(mismatch and stale-v1 bits must FAIL, never return a plausible value).
Headline finding: `from_v1` drops provenance, so the v1 temporal trap reaches
V3 transitively — `V3Register` is a caller assertion, never an inference.
Gates G1..G10b pre-registered. Implementation next.

## 2026-08-21 — KNOWN-UNKNOWN HANDOVER NETWORK (the connective plan, not a new arc)

`.claude/plans/known-unknown-handover-network-v1.md` — the operator's framing
the same day: *"an awareness to hand over missing links in a 6×2×8bit growing
BNN network as a self-organizing AGI-aspiring network … that includes expanding
CE64 59..63 as a known-unknowns exploring brain plasticity."* Scraped onto
existing homes; **mints no type**.

**Headline: the loop's links are individually shipped or individually designed,
except exactly one — handover.** `D-ACR-16` (nested kanban cascade) is NOT
DESIGNED with zero shipped precedent, and this plan's contribution is naming
what handover IS so it has a shape to be designed against: **a Hole is a kanban
card for a missing link — an owned row moving between mailboxes**, never a
message and never a shared log (`E-CE64-MB-4` one-writer;
`E-AGENT-LOG-SHARED-SINK-ANTIPATTERN-1`). Self-organization follows from
existence-not-command (`E-PROGRESSION-IS-EXISTENCE-NOT-COMMAND-1`), not from a
scheduler.

**The fence, measured twice:** *"expanding 59..63"* **cannot** mean widening.
`causal-edge/src/layout.rs:93-111`'s `_LAYOUT_COVERAGE` const-asserts all 64
bits covered exactly once, and `dismech-causality-v3-v1.md:503` states verbatim
*"Not in CE64 — it has zero free bits."* So `↑n` is **stacking** — the canon's
*"scale is the next cascade level, never field-widening"* applied to the
awareness axis. Three stages, none of them a bit: readable (D-ACR-7's reading
contract, spanning CE64 **and** `CausalEdgeV3`) → discriminating (`WitnessKind`
→ Hole) → granular (`HoleV3`).

**Hard blocker recorded as such:** `HoleV3 = ValueTenant 16` is blocked on
`BoardAggregates = 15` resolving, because the discriminant→`VALUE_TENANTS`
index requires contiguous descriptors — a prerequisite, not a queue position.

**Ground truth stated honestly:** the public DisMech corpus marks its own gaps,
but only **27** named intermediates match an actual graph node (113 have a real
2-hop path) — so a supervised evaluation has 27–113 usable cases, not
thousands. The gap count says how much work exists; the match count says how
much is checkable today.

Deliverables D-KUH-1..4. Only **D-KUH-1** (handover design) is unblocked.
Grade discipline inherited from the parent plan: **a pruner, not a proof**;
"AGI-aspiring" names a direction, not a property any deliverable asserts.

## 2026-08-21 — ALPHA-CHANNEL RUNG OVERLAY (scraping, not a new arc)

`.claude/plans/alpha-channel-rung-overlay-v1.md` — the design for the ONE
empty row of the thinking table (`hhtl-thinking-tables-le-contract-v1.md`
§2.3, row **Rung ladder**: *"(unassigned) · unminted, undesigned"*), scraped
from an operator brainstorm the same day: the Photoshop **alpha channel** as
an ephemeral layer over the ontology carrying the residue of a search, rung
levels 2-10 as layers, second-order thought at the same address in a separate
thinking table, a mask over the activities, focus of attention.

**Headline: six of the nine pieces already exist or are already planned, and
the plan mints no new type.** `PhaseCensus` (kanban_actor) is the activity
mask, shipped. The five tactics + `ReasoningGap` are the elimination search,
shipped (V1). Rung layers are dialectic **V3**; 64k is dialectic **V4** and
stays behind its own gate (*"only after V0-V3 green at small scale"*). The
residue carrier may be the shipped `attention_mask.rs` -- unaudited, so
D-ACR-0 is an audit before anything is built on it.

**The one genuinely missing primitive is `RowFocusMask`** (S3.1b): named on
this board, absent from every crate (grep hits only `STATUS_BOARD.md` and one
handover). D-ACR-1 is that primitive and everything else queues behind it.

**Two things the plan refuses.** No new address type -- S3.0/PR #973 was closed
at exactly this spot (*"CLOSED -- NOT NEEDED (use `IdentityQuad` / `ClassAddr`
/ V3 rail)"*, the empty column being HYDRATION not ADDRESS), and this overlay
is hydration over existing addresses. No CE64 bit -- 59..63 is
`TRUTH_SHIFT`+`SPARE_SHIFT`, the band set ONLY by an explicit
`with_reasoning_band()` call, and an overlay must not become a fifth
derivation path into it.

**The contamination boundary is not new machinery.** *"Damit der Graph nicht
von Patienten kontaminiert wird"* is the one-writer-per-mailbox rule already
ratified: the overlay's owner is the session mailbox, so a patient-derived
write to an ontology row has no owner that could perform it. The invariant is
one-directional -- the overlay reads the graph, the graph never reads the
overlay -- which is also what makes the residue safe to discard whole.

Graded a **pruner, never a proof**, the same grade `ONTOLOGY_BAKE_STATE.md`
already gives HHTL.

## 2026-08-21 — DISMECH × CAUSALITY-V3 REBASE REPORT (report first, no code)

`.claude/plans/dismech-causality-v3-v1.md` — the operator-required §26
deliverable that gates implementation of the DisMech/Causality-V3 arc. Twelve
sections, every number carrying the command or `file:line` that produced it;
anything not personally measured is labelled *claimed, unverified*.

**Headline:** the expensive substrate really is largely built — AriGraph
(8,750 LOC / 187 tests), CLAM+CHAODA (4,900 / 77), Aerial+ ARM discovery,
HHTL, the OCR+DOM→doc.v1 convergence — but it is **read-rich and write-empty at
four independent layers** (CE64 bits 53-63, `CausalEdgeV3`,
`CausalWitnessFacet`, `dismech_evidence`), all with zero production writers.
Three §0 claims are stale, two are wrong: the oracle population is **64%** of
its label count (`E-THE-ORACLE-POPULATION-IS-64-PERCENT-...-1`), and HHTL is
**100% minted** for the five OBO namespaces in the artifact the board does not
cite (`E-HHTL-IS-MINTED-IN-THE-ARTIFACT-NOBODY-CITES-1`).

**Sequence:** D-CV3-0..2 (pin corpus, freeze splits, Level-0 scorer) must be
green BEFORE D-CV3-3 mints a `HoleV3` tenant — a carrier minted before its
benchmark becomes the fifth EXISTS-UNCALLED entry. `HoleV3` is `ValueTenant =
16` (15 is reserved for `BoardAggregates`), never CE64, which has **zero free
bits**.

## 2026-08-19 — ARC-B OWNERSHIP + ADDRESSING REASSESSMENT (supersedes parts of the plan wave)

Not a plan — the **assessment that corrects the plan wave**, per two
operator rulings the same day (the `dismech-rs`-is-the-oracle ownership
correction, and the HHTL-addressing correction with its own same-day
retraction of the second-tenant reading).
`docs/architecture/ARC-B-OWNERSHIP-AND-ADDRESSING-REASSESSMENT.md`.

**Headline:** HHTL is already the FIRST canonical tenant
(`key(16) | edges(16) | value(480)`) and is **zero on every baked row in
both production bakes**. The gap is mint + read, not storage or layout.
Five hand-rolled ancestor mechanisms in one repo are the measured
consequence — and two of them disagree by **58.2%** because spanning-tree
depth and DAG longest path are different quantities, so "use the rails" is
a semantic change needing a written ruling.

**Corrections it forces, all applied same-commit:** `hhtl-thinking-tables-le-contract-v1`
F1 ⊘ (the `32×(4+12)` canon was read off a self-declared Java *fixture*) +
new F1′; §2.2 two-addressing-modes taxonomy withdrawn; D-HTT-2 → 2′;
**D-HTT-6 withdrawn** (Morton is non-canonical and never the basis of HHTL
ancestry); HHTL never called "V1"; HHTL+ Helix deferred.
`ew64-witness-unification-v1` gains F0 — CE64/EW64 are **codecs/projections,
never canonical semantic containers** — and its proposed `ValueTenant` is
gated, provisionally argued against. `counterfactual-rung3-closure-v1`
re-framed as repairing a **decoder defect in a projection**.
`mask-algebra-revision-read-v1` **promoted to the critical path** (masks
select the semantic/provenance surface; `observed`/`inherited`/
`extrapolated` are measured absent everywhere).

**Ownership split for `dismech-rs` PR #7:** oracle + falsifiers stay;
row architecture, classid mints, predicate ontology, side lane and
edge-block summary move to `ogar-dismech`/`ogar-from-dismech` and
lance-graph. `ogar-dismech` **already mints the same 19 predicates**
(`FnIndex 0x90..0xA2`), so PR #7's parallel `1..19` freeze would have been
a second canonical numbering.

**POC named:** held-out `INDIRECT_KNOWN_INTERMEDIATES` recovery over the
real ontology bake; falsifier is comparative (HHTL-prefix-scoped ranking
must beat the same ranking unscoped). Hard constraint measured: **0 of
3,454 `intermediate_mechanisms` entries carry an ontology id.**

~~**PR #969 stays DRAFT — operator: do not merge, it needs these corrections.**~~
> **⊘ STORNO 2026-08-19 (same day, operator review).** Stop LIFTED — the
> corrections landed, plus a cleanup commit closing four residual
> inconsistencies (D-HTT-3's schema column, the thinking-table rows, X2's
> Morton claim, the ordering line). Plan status flipped
> **NEEDS-REWORK → RATIFIED**; no further architecture round for this wave.

## 2026-08-19 — ew64-witness-unification-v1 (ARC D/E, PROPOSED)

The EpisodicWitness64→V3 seam cut. EW64 is NOT a code symbol; its landing
zone is contested by tenant 14 `CausalWitness` (G24N4 ±8 context loci,
EXPERIMENTAL, not operator-locked) while four W1 scaffolds each
self-document the missing seam (episodic_edges / witness_table "scaffold-
only" / soa_view deferred accessor / markov_soa "truly-correct home").
`.claude/plans/ew64-witness-unification-v1.md`: D-EWU-1 = the demarcation
ruling (READING L recommended, not banked: the two witness shapes are two
RUNGS — positional context vs episodic reference — with a two-armed
falsifier + kill condition), D-EWU-2 corrects the prefetch spec's THREE
open decisions to TWO (`RawEdge(i8)` + its `EpisodicEdge` impl are SHIPPED
at `counterfactual.rs:456/472-479`; only the bridge location remains),
D-EWU-3..9 = Phase-D lane / bridge / Phase-B co-fire / Phase-C
DemotionSink / Phase-E arcuate / basin-promotion seam / markov_soa
re-home, in gate order. Key source-grounded argument: EW64's 4×(4b:12b)
sub-byte packing cannot be a le-contract §3 byte-axis carving but is
legal as a `U64 × 1` LANE (precedent: Qualia, Kanban) — satisfying
`causal_witness.rs:22-26`'s "sub-byte's sanctioned home is a LANE". Also
verified: `EpisodicEdges64` has NO ValueTenant variant; only DemotionSink
impl is the test VecSink; `witness_tombstone.rs` is todo!()-only and
absent from `graph/mod.rs`; the spec's `soa_view.rs:77` citation is stale
(note lives at :257-277). 5 operator decisions OD-1..5.

## 2026-08-19 — counterfactual-rung3-closure-v1 (PROPOSED)

Closes the gap between the fully-specified rung-3 encoding and its
fully-absent runtime, without touching the V3-retired CE64 awareness
surface. `.claude/plans/counterfactual-rung3-closure-v1.md`: D-CFR-1
(contract InferenceType 5→7 variants + mantissa round-trip; the contract
is the canonical copy so rung-3 semantics cannot cross the boundary
today), D-CFR-2 (wildcard census — widening will NOT compile-error at
`orchestration_impl.rs:144/149/176`: `_ =>` arms silently absorb the new
variants at exactly the three sites routing rung-3 traffic), D-CFR-3
(PROBE-RUNG-L1-MASK, shared with ARC-B D-HTT-9), D-CFR-4 (Pearl-2³
disambiguation — three structures share the name), D-CFR-5 (EpisodicEdge
bridge, OD-1-gated), D-CFR-6 (0.70-discount inertness). **Two corrections
found during authoring:** (a) the collapse is WORSE than
sign-preserved/magnitude-lost — `contract::nars::from_mantissa(−6)`
decodes to `Synthesis` (own mantissa **+5**), a silent DIRECTION
INVERSION (backward-chain counterfactual read back as forward-chain
synthesis); (b) `triangle-tenants-gestalt-separation-v1.md` §2a cites
`world/counterfactual.rs::intervene()` as implemented — **no such
function exists** (doc drift in a ratified plan, regrade owed). New
bridge option (c) surfaced for OD-1: orphan-rule newtype in an existing
dependent — causal-edge is already path-dep'd by planner + driver, so
availability was never the blocker. Deferred DEF-1..7 incl. the full
abduce→intervene→predict composition, three-multi-hop-path unification
(NarsTables dead weight on forward_chain), revision dedup (19 sites),
sigma-chain truth wiring, CascadeChannels8↔M20 tension (OD-3).

## 2026-08-19 — mask-algebra-revision-read-v1 (PROPOSED — draft-harvest keepers)

Harvest of two externally-authored draft modules reviewed this session
(rejected as written; three ideas + one substrate gap extracted).
`.claude/plans/mask-algebra-revision-read-v1.md`: **D-MAR-1** =
`FieldMask`/`WideFieldMask` gain `difference` + `is_subset_of` (the
substrate gap the draft hand-rolled an `EvidenceMask` trait around —
missing-capability STOP rule, substrate-first; gates G1–G8 each with a
disable-run, and the brief's own identity gates were caught VACUOUS alone
— `difference ≡ EMPTY` passes `a.difference(b).intersect(b).is_empty()` —
so every identity carries an anti-vacuity twin). **D-MAR-2** = the 9-way
`RevisionKind` classification READ over shipped `Stamp`/`ReviseOutcome`
(never a pipeline, never a tenant; home recommended planner-beside-
`belief.rs` because the contract cannot see `ReviseOutcome` without
minting a third outcome copy). Key correction found during authoring:
`causal_audit.rs:306-315` rules "receipts are canonical and a mask is
not" — so `AssumptionExposed` reads `SupportLedger::withdraw_source`,
never a new withdrawal mask. Deferred D1–D6 incl. the REJECTED bounded
counterfactual timeline (the shipped D-ATOM-4 design prices the
road-not-taken at 4 bits, not a replay buffer — recorded so it is not
re-proposed) and the closes_cycle mechanism (named gap, no mechanism).

## 2026-08-19 — hhtl-thinking-tables-le-contract-v1 (ARC B, PROPOSED — ratification vehicle)

The reset charter's ARC-B storage contract, formalizing the operator's
"perfect shape": higher-order thinking table(s) for HHTL across location /
NARS reasoning / rung ladder / traversal, expressed entirely as READINGS of
the canonical 32×(4+12) / 6×2×8-bit / 256:256 substrate — zero new types,
zero code until ratified (charter §20).
`.claude/plans/hhtl-thinking-tables-le-contract-v1.md`: the one-sentence LE
ordering law (ascending rail → byte → nibble ⇒ ancestry is always a prefix
⇒ parent-of-x is AND/XOR/shift/tzcnt); 7 primitive ops with verified homes
(5 of 7 already shipped — ndarray `clam_v3.rs` carries `lca_depth` +
`geodesic` and states the thesis verbatim; `RailCarving::level` is private
in both crates; `morton()` has zero consumers); two addressing modes
(Cartesian/cesium vs rails) as two parent operators over the same bytes;
the 4-row thinking table (Location + Taxonomy/Mereology MINTED, NARS + rung
rows candidate); the rung carve (admissibility floor vs plane mask — two
axes wearing one name); D-HTT-1…11 each with a pre-registered falsifier
(D-HTT-9 = the L1-mask probe `0b001` vs pearl.rs `SO=0b101`; D-HTT-11
carries ARC A′'s kill condition verbatim). ARC C (Java parentOf/ancestorsOf
mask source) listed as gated seam. Companion hygiene in the same commit:
ARC A′ §5 "one agnostic delegation shape" ⊘-RETRACTED (the forbidden
generic structural algebra; falsifier table regraded to a question bank),
and the cascade-seal ratified plan stop-bannered per the reset charter.

## 2026-08-19 — cascade-seal-register-grid-v1 (5+3 COUNCIL, SPEC v1) — ACTIVE

Operator invoked `/5plus3` on the cascade-accumulated seal under the
register-grid correction — the #968 ratification object gating task #25.
`.claude/plans/cascade-seal-register-grid-v1.md` is the Phase-0 SPEC v1:
14 frozen decisions (12 seal requirements · register-grid correction · §0
STORNO · T0.3 ΔV · map-§4 idempotency verdict · I-LEGACY · zero-copy law),
file:line inventory @ 7267ec9, committed W1–W5 resolution (PayloadSource
descriptor purity → digest on the ONE flush dereference →
ContentRoot/ControlRoot split → FNV deletion behind `seal_version` gate →
req-11 in-architecture bench), gates G1–G9, per-savant question sets.
Council sequencing per `.claude/agents/5plus3-council.md`: 5 savants
(Phase 1, in flight) → consolidate v2 → 3 reviewers on v2 only → fix →
ratified v3. The council ratifies the SPEC; code implementation stays
gated on the operator's #968 ready-flip. RP-SEAL Tier-0 successor item.

## 2026-08-18 — erasure-seals-compaction-research-v1 (RP-SEAL) — ACTIVE

Operator-delivered 15-researcher program (5 domains x builder/adversary/
scout) on bidirectional erasure-coded seals + locality-aware compaction in
versioned SoA grid stores. `.claude/plans/erasure-seals-compaction-research-v1.md`.
Independent pass dispatched as workflow `wf_ca974718-1b4`; consolidation +
tiered attack follow. Subsumes the lotus charter's phases 2-8.

## 2026-08-13 — weather-soa-bake-v1 (PLAN; the missing Zarr→NodeRow bake)

Plan: `.claude/plans/weather-soa-bake-v1.md`. **Does not supersede
`weather-substrate-poc-v2.md`** — §9 grades it part by part. The gap it closes:
poc-v2 names `crates/weather-poc` and declares "New repositories required:
ZERO", but the crate does not exist and the plan describes **no bake step at
all** — which is why the entire weather arc ran as Python probes over a Zarr
file, one variable, four hand-picked 16° boxes, three hand-typed timesteps.

**The bake.** One cell = one node, one timestep = one Lance version. The key:
HEEL = `(lat>>6, lon>>6)` = the 16°×16° tile, HIP = position within it, TWIG
dormant-reserved — so a lat/lon grid is the literal-x/y binding OGAR's
256×256-centroid-tile cascade sanctions, and **the arc's hand-picked 16° boxes
become HEEL-prefix range scans**. The grid needs 5–6 of the 12 available
quaternary levels per axis (4⁵ ≥ 721, 4⁶ ≥ 1440), leaving room for 0.05°
without touching the stride. Three wrinkles stated, not designed around: both
axes tile **raggedly** (721 = 11×64+17; 1440/64 = 22.5), longitude is cyclic so
a seam-crossing box is **two** prefix ranges, and `MailboxId ≠ NiblePath` in
code so nothing leans on it.

**The value.** L4 `6×(8:8)` palette256², one byte per ERA5 field, pairs being
physical couples (`(u:v)`, `(T:q)`) so a wind-vector distance is ONE 256×256 LUT
read. Argued against the whole le-contract §3 catalogue: L1–L3 are relational,
L5 kept only as the 3-D-wind alternative, L6 is the Odoo factoring, **L7 is
location and location is the KEY**, L8 is retired for this data (§12.12 RETIRED
the `Pair48` mint), G1–G3 are forbidden to new classes. **Stated deviation:**
L4's canonical Fisher-z read is replaced by the linear `helix::RollingFloor` —
licensed by le-contract §3's own monotone-bounded-continuous-field demarcation
and by §12.1's measurement (Fisher-z burns 228/256 buckets on ERA5 temperature).
Circular variables never ride an L1 byte (359°/1° at max L1 distance); wind
rides as `(u,v)`, and `wind_speed` is baked separately because §6.5 measured the
Jensen gap **is** gustiness (mean ratio 1.115, max gap 14.37 m/s).

**Capacity, corrected.** "32 facets/cell" overstates the usable budget: 2 slots
are key+edges and `VALUE_TENANTS` carves the slab contiguously through offset
220 (committed assertion: **188 of 480 B**), so the free budget is **292 B = 18
facets = 216 payload bytes** (discriminant 15 reserved for `BoardAggregates`;
weather takes 16, offset DERIVED). All 122 fields still fit at 1 B/field —
**one cell is one node** — but at 2 B/field they do NOT fit as 4+12 facets
(336 > 292). The 14 statics get their own classid and ONE version (baking them
per timestep would rewrite ~1.3 PB of constants). W1 bakes a minimal justified
set, not all 122, so the layout does not presuppose the fidelity gate's outcome.

**Time.** `E-MARKOV-TEMPORAL-STREAM-1` applied literally: a timestep is a Lance
version, a time series is a version-range read (`QueryReference::at(v, rung)` +
`deinterlace`), the 19-storm set is a version set. Zero versioning code — the
`LanceCycleWriter` / `VersionedGraph` surface is consumed. Open risk,
pre-registered: 92,044 versions on one dataset is unmeasured (`D-WXS-6`, with a
KILL).

**Re-homing.** `D-WXA-5` moves onto the substrate AND is re-specified: poc-v2's
ρ ≥ 0.98 is at serious risk of being vacuous because D-CZ-1 §6.4 measured
real-arm ρ spread at 3e-6…4.7e-5 — so the bar becomes (a) ρ ≥ 0.9996 (where a
real pair genuinely failed at 0.999556), (b) the shuffled control must fall
below 0.98, and (c) a 16/64/256-level ladder must be monotone BEFORE any verdict
(the can-it-DIFFER half). `D-CZ-8` moves on as ζ from a neighbour-key stencil —
with a falsifier the arc never had: **differencing amplifies quantisation
error**, so quantised-ζ vs true-ζ is reported per ζ-magnitude decile with a
laminar stay-silent twin. On §7.9: the full grid **does NOT dissolve the range
confound** (`L`~saturation +0.917, `L̄`~range +1.000 is arithmetic that 1.04 M
cells do not repeal); what it buys is (1) coverage-matched donor selection by
construction, (2) "donor" meaning a ζ-regime rather than a range once the shared
floor makes variables commensurable, (3) a regime sample that is not n = 4.

**Splits.** Judgment (layout, key, every bar, the `D-WXA-5` re-spec, the
confound treatment, the mint) stays on Opus/main. Grindwork is
one-file-per-Sonnet-worker (`key.rs` / `floor.rs` / `lane.rs` / `bake.rs` /
`statics.rs` / `stencil.rs` / `metrics.rs`, one test file per bar), guardrails §1
pasted verbatim, tag-files only. Orchestrator-only: `lib.rs` mod lines, the crate
manifest, `canonical_node.rs`, every board file. Root `Cargo.toml` untouched —
`weather-poc` is workspace-EXCLUDED. SIMD only via `ndarray::simd::*`; ndarray
optional, feature-gated, GIT-sourced (never an optional `path` dep). No
lance-family bump. Doc-only.

**Also recorded:** `weather-substrate-poc-v2.md`'s `D-WXA-*`/`D-WXB-*`/`D-WXC-*`
ladder has **no rows on `STATUS_BOARD.md`** (`grep -c WXA` = 0, verified) — its
board hygiene was never discharged, which is a plausible mechanism for how a
whole arc ran past an unmet gate.

## 2026-08-12 — substrate-comfort-zones-v1 REVISED (§2 rebuilt: horse race → cross-swap)

Same file, `.claude/plans/substrate-comfort-zones-v1.md`, still **ACTIVE**,
still exploratory tier. Not a new plan and not a v2 — a pre-registration
sharpened **before any bar ran** (only D-CZ-0, the regime preflight, was
DONE; everything else was Queued), which is precisely when a design should
be allowed to change.

**Why.** Operator ruling, two messages: the method is *cross-swap and
hypothesis testing, under the premise that the model captures the phenomenon
but is not calibrated*; and *in science you hold variables constant to test
the others — constancy is relative, so the design deliberately manufactures
strong correlation differences, on the assumption those differences are fit
to evaluate the hypothesis*. Against that, v1 §2 was a **horse race**: four
calibration arms scored on reconstruction RMSE. Under the stated premise
that is vacuous — a deliberately wrong calibration produces bad error BY
DEFINITION, so `CAL-ABS-FOREIGN` is the measurement CONDITION, not a
competitor that might lose.

**What changed.**
- §2 is now a **4×4 donor × target transfer matrix** per geometry arm.
  Primary metric **Spearman `ρ`** (structure preservation); the quantity the
  hypothesis concerns is the derived **transfer loss**
  `L[D][T] = ρ[T][T] − ρ[D][T]`. RMSE/bias in Pa are retained per cell as
  evidence the swap genuinely hurt — never as the verdict.
- `CAL-ABS-OWN` / `CAL-ABS-FOREIGN` stop being two arms: they are the
  diagonal and the off-diagonal of ONE arm's matrix. Splitting them was the
  tell that the design was still a race.
- The dynamic arms' rows are **flat by construction** (`L ≡ 0`, no donor
  exists) — that is the property under test, and C2 now requires BOTH that
  it hold exactly AND that the identical code path be proven able to produce
  a non-flat row (the can-it-DIFFER gate W5 already paid for).
- Two NEW bars for the second operator message: **C1b** measures constancy
  (`separation = between-box range / mean within-box σ ≥ 3`) instead of
  claiming it; **C1c** gives the suitability ASSUMPTION a falsifier — the
  regimes must differ in autocorrelation decay and rank-distribution shape,
  not merely in `|∇p|`, or the ladder is four copies of one condition.
- The crossover bar now scores against the **diagonal** (own-calibration,
  the hardest opponent) on `ρ`; the weak form against the swapped cell is
  reported separately and labelled as evidence of wiring, not of merit.

**What did NOT change:** the §1 regime ladder and its three preflight
corrections, the equal-budget discipline, the geometry axis, the C0 control
gate, the output contract's store-the-operands rule, and §5's
non-claims. The scaffold was sound; the question was inverted.

**Preserved, not deleted:** v1's framing survives in place as §2's
correction note, so a future session can see what the design was and why it
moved. Finding recorded as `E-A-HORSE-RACE-IS-NOT-A-CROSS-SWAP-1`.

## 2026-08-12 — substrate-comfort-zones-v1 (PLAN; where does each substrate formula feel at home?)

Plan: `.claude/plans/substrate-comfort-zones-v1.md`. Status **ACTIVE**,
exploratory tier (bars author-written, unaudited — stated in the header).
Operator framing, three messages: *hold different situations constant (over
water) vs flatland vs storm with high velocity differences / turbulence* ·
*good geometry vs badly calibrated* · *then we find out where the substrate
formulas feel at home*.

**The hypothesis to falsify:** a badly-calibrated substrate that maps
DYNAMICALLY beats a well-calibrated absolute one in strong storms —
miscalibration as a regime-dependent property, not a uniform defect.

**Not fresh speculation — a convergence of three already-measured findings:**
Fisher-z's opposite verdicts (8.3× better in the storm tail, 4.7× worse on
ring means, #926); the three-register result that rank-normalised palette256
is the ONLY frame where cross-variable distance is defined (so "no absolute
anchor" and "the only frame that works" are one property from two sides);
and the operator-ruled golden index floor (#932), reused as the geometry
axis's pre-existing good/bad split rather than inventing a new quality scale.

**Two axes, varied independently so results are attributable:** GEOMETRY
(`GOLDEN-HI` above the index floor · `GOLDEN-LO` in the sub-floor resonance
zone · `TEMPERED` 17/stride-4 · `GRID`), at EXACTLY equal sample budget (the
W2s-a unequal-budget lesson). CALIBRATION (`ABS-OWN` · `ABS-FOREIGN` = the
literal "badly calibrated" · `RANK-DYN` and `FISHERZ-DYN` = anchor-free but
dynamic — the operator's actual candidate).

**§1 PREFLIGHT ALREADY RUN, and it corrected the plan before any bar
existed** (the W6 lesson applied prospectively): (1) **"flatland" is NOT one
regime** — it spans from calmer-than-ocean (Amazon `|∇p|`=10.2) to 3×-ocean
(W Siberia 43.8), so the regime axis is defined by MEASURED `|∇p|`, not by
surface-type label; (2) **elevation confounds MSLP** (extrapolated over
terrain) — only boxes with elev σ ≤ 150 m are admissible, which excludes US
Great Plains (698 m), Argentine pampas (792 m) and two others on evidence;
(3) **wind speed does not discriminate** (ocean 5.33 vs flatland 5.47 m/s) —
scoring uses `|∇p|` and speed σ, never mean speed. Adopted ladder R1 Amazon
10.2 → R2 ocean 14.9 → R3 W Siberia 43.8 → R4 storm 95.6, a 9.3× range.

**Bars:** C0 controls-first with BOTH a shuffled codebook and a degenerate
geometry, each cheap-smoke-tested for losability before the full run;
C1 regime ladder must hold on ≥3 timesteps (anti-cherry-pick); **C2 the
crossover** — `RANK-DYN − ABS-OWN` must flip sign between calm and storm,
with both failure directions pre-registered as reportable; C3 the
miscalibration penalty must shrink with turbulence; C4 the geometry floor
(a NULL is expected-plausible here per W5's B4 and must be said plainly);
C5 the comfort matrix as the deliverable. ~150 MB, minutes. Doc-only.

## 2026-08-12 — golden-vs-tempered-stride-v1 (SUBSTRATE-GENERAL PLAN; head vs gut made falsifiable)

Plan: `.claude/plans/golden-vs-tempered-stride-v1.md`. Status **ACTIVE**.
Standalone from the weather arc (zero fetch, pure arithmetic) — cross-referenced
from `weather-w-probes-v1.md` §0's golden-ratio index floor rule, which this
plan validates head-to-head rather than asserts. Operator framing (paraphrased):
the intuitive pull is toward golden-ratio-as-nature's-choice; the analytic
counter-worry is that a coprime tempered walk never collapses by construction
and might be mathematically better in some regime. **Both are correct, in
different regimes, and the crossover is measurable** — the plan's actual
finding. Four tests, all measured before commit: **T1** sweeps 8 values of `q`
finding each one's best coprime stride by a useful-prefix-range metric, and
finds the crossover `m*` (point where golden permanently overtakes) sits at
`m ≈ q` in every case, with a 68–106× golden advantage by `m=200q` — head wins
bounded/fixed-budget, gut wins unbounded/growing-budget. **T2** confirms the
asymptotic golden advantage as a pass/fail bar (measured TRUE at all 8 q).
**T3** shows tempered GUARANTEES zero empty cells at closure (proof, not
measurement) where golden's fill count is a genuine variable — measured 124/140
at q=140 (non-Fibonacci, avoiding a self-referential confound at q=144=F(12)).
**T4** is the sharpest form of "does not collapse": naive `round(golden·q)`
without a coprimality check collapses (`gcd>1`) in **39.0 % of q ∈ [8,300)** —
a real, common failure mode a coprimality-checked tempered search structurally
cannot have. Board hygiene done same-commit; explicitly notes "best stride" is
prefix-range-dependent (three different metrics across this session's work
picked three different "best" strides for q=17 — none contradicts another,
each is scoped to its own metric, stated as a caveat rather than silently
smoothed over).

## 2026-08-12 — weather-w-probes-v1 (WORKER-BRIEF PLAN; the W-probe wave after CT-F16's failed bars + the resultant-instrument demo)

Plan: `.claude/plans/weather-w-probes-v1.md`. Status **ACTIVE for the
exploratory tier**; the verdict tier (CT-F17) is GATED on CT-W6's result AND a
mandatory independent adversarial spec audit before any bar is committed.
Companion product-lead doc: `probes/weather-p1/COMET_TAIL_REPORT.md` §10
(measurement standard · dipole vector-sum model incl. the stranded-storm regime
via v_rel · corridor α physics · queue-and-bow anchors · sunflower/facet/
spiral-ADI substrate · roadmap · worker model). Operator ask: *"auf product
lead level dokumentation erweitern und die followup testreihen für sonnet
agents runterbrechen zum token sparen … und stranded rescue."*

Shape: **§0 is a verbatim-paste worker preamble** (iron rules incl.
commit-bars-before-run; no board writes — one-writer rule; the fetch() code,
t-index guard, wrap_deg/err_deg, circular(); controls-FIRST with the VOID rule;
comparative sentences must name both operands — the #930 relation lesson baked
into the brief; **stranded rescue** = checkpoint every storm to
`<name>.partial.jsonl` with resume-skip + tag-file heartbeat in `exec-runs/`,
so a killed worker resumes instead of re-fetching ~GBs). Wave 1 (parallel,
synthetic/stored, cheap): **W5** spiral-ADI anisotropy on Vogel N=4096 ·
**W2s-a** golden-vs-grid pairing on the real cos-lat metric · **W6** the
two-component (geo + bow) deconvolution on the stored 19 storms — the
identification test for the vector-sum model, with the stranded stratification
(|v_storm| < 8 m/s vs ≥ 8 m/s) as bar B3. Gated: W2s-b (α window), W7, CT-F17
(fresh 1959–1979 sample, V-test p<0.05 ∧ R̄≥0.35, audit mandatory). Doc-only.

## 2026-08-11 — weather-substrate-evaluation-v1 (EVALUATION PLAN; the known-vs-test ledger for the whole #915→#922 arc)

Plan: `.claude/plans/weather-substrate-evaluation-v1.md`. Operator ask: *"create
an evaluation plan with the details known vs what to test."* Two halves. **§1
KNOWN** — 25 claims (K-1..K-25), each with file:line evidence and an honest
grade split `[G]` / `[G-session]` (probe source committed, fixture fetched) /
`[H]` (measured this session, reproducer NOT committed — only K-12/K-13, the
latitude-band and palette-azimuth tables, whose scratch tests were deleted) /
`[G-absence]`. Every K-row was **independently verified against the tree by a
13-agent verify/attack workflow before the plan went ACTIVE** (7 Sonnet
source-verifiers over helix/quantize/probes/perturbation-sim/ndarray/domino/
splat3d/morton-comma; 6 Opus falsifier-auditors attacking the EV specs for
vacuous pass routes, missing silence halves, and inert thresholds — the
session's own recurring failure modes, §12.12–§12.17). **§3 TO TEST** — ten
probes EV-1..EV-10 in three waves: Wave 0 needs no data (EV-9 commits the
K-12/K-13 orphans); Wave 1 needs one `fetch.py` re-fetch (EV-1
advection-as-Morton-shift falsifier · EV-2 wind-lane field-level encode closing
§12.13–§12.15 · EV-3/EV-4 floor & window sweeps feeding operator decisions
D-1/D-2 · EV-5 U-shaped variables, the shape rule's other half · EV-6 harness
re-expression on the SHIPPED `RollingFloor` frame with an exact-number
equivalence gate · EV-8 Jirak effective-n · EV-10 second timestep/season);
Wave 2 is the operator-named 16k×16k 3DGS top-k scale run (EV-7a) + the
comma anti-moiré falsifier (EV-7b, two-sided: the regular-stride control MUST
alias or the fixture cannot falsify). **§5 decision register** D-1..D-6 keeps
the operator calls (noise floor, window, `from_bearing` API, dormant-lane fix,
helix CI, harness-of-record) separate from the tests that feed them. Binding
frame rules restated: bucket-CI vs noise floor never round-trip; Jirak
significance; *grep the workspace for the frame before writing one*. Doc-only.

## 2026-08-10 — weather-substrate-poc-v2 (PLAN; supersedes v1/#914)

Plan: `.claude/plans/weather-substrate-poc-v2.md`. **Supersedes `weather-substrate-poc-v1.md` (#914).** Restructured to the operator's three-phase gate: **A** representation reliability (`jc` battery) → **B** hardware acceleration (`ndarray` parity/throughput) → **C** prediction correctness (`jc` battery). A and C are the SAME instrument on different pairs (`corr(code_dist, field_dist)` vs `corr(predicted, observed)`), so C costs no new statistical machinery; B sits between because a Phase-C number measured on a silently-scalar path would be dishonest about the substrate. **Four corrections to v1 + this plan's own first draft:** (1) **GRIB2 is GONE** — WeatherBench2 publishes `era5/…1440x721.zarr` (= the 1,038,240 grid) on public GCS, so ingest is Zarr→numpy→f32 slab, no eccodes/gribberish, and v1 §6.3 is moot rather than solved; history sizing 58k→**570k** states (65 yr hourly). (2) `ecmwf-opendata` is **Phase C** (live IFS/AIFS), not Phase A (ERA5 reanalysis). (3) **Versioning is CONSUMED, not built** (operator: "lance 900..913++ should have introduced the necessary versioning") — `VersionedGraph::{at_version, current_version, commit_encounter_round}`, `GraphDiff`, `LanceCycleWriter` (#913 +1030), `temporal::{QueryReference::at(v,rung), deinterlace, LanceVersion}` are all shipped and pinned by two existing tests (`a_whole_cycle_of_casts_is_one_wal_write_one_version`, `p4a_drains_…`); **any weather deliverable re-implementing a version writer is the defect.** (4) **S3 is the hydration path, NEVER the store** (#901 doctrine) — the earlier "slabs land on S3, read them back" framing collapsed two layers; object store hydrates, local mmap-capable dir stores, `RAILWAY_VOL` only sets hydration frequency; the network-mount-looks-local trap is called out. **Ingest split** disposable Stage-A (static ERA5, thrown away) vs permanent Stage-C (recurring), sharing the 512 B stride + `soa:*` metadata so Stage-A slabs stay readable. **One dataset, versions are cycles** (operator ruling) — forecast+analysis in the same dataset, joined by version-range read. **All 3 comparison lanes** (forecast-vs-analysis · model-vs-model · encoder-drift; the third guards the substrate claim). **New repos: ZERO** — `crates/weather-poc` workspace-EXCLUDED on the perturbation-sim template; weatherbench2/arco-era5/ecmwf-opendata forks cloned, graphcast zipball-on-demand (under the 3-reads bar). Pins verified against the tree: rust 1.97.1 · lance/lance-encoding/lance-linalg 9.0.0 · lancedb 0.33.0 · arrow 58.3.0 · datafusion 53. Gate D-WXA-5: ρ ≥ 0.98 for ≥1 arm **AND** the shuffled-codebook control must FAIL. Doc-only.

## 2026-08-08 — weather-substrate-poc-v1 (PLAN; encoder bake-off first)

Plan: `.claude/plans/weather-substrate-poc-v1.md`. Operator ask: weather POC over official data + helix + "stockfish acceleration" + "deepseek", choosing the best discovery instrument. **Grounded on a 5-agent parallel recon of `f675a0ff`** (file:line throughout), which found the POC is **composition + measurement, not construction** — and produced six corrections now carried in the plan's §0: the **~1.7° helix figure is NOT in the tree** (documented is sub-degree, 0.45°/0.35°; `Signed360` azimuth u16 ⇒ 0.0055°/step); the 125ms/233ms + 3DGS 500ms numbers are **operator-reported, out-of-tree** (zero weather work exists in lance-graph; the board's `measure-64k-axes` is 65,536 *mailbox owners*, not weather — do not conflate); **`kanban_actor`'s actor/ack/tick surface was deleted 2026-08-05** (`cycle_driver` behind feature `cycle-driver` is the complete path); **`soa_to_lance` is an example binary, not a lib fn** (the pub surface is `lance_graph::dev_s3_env`); **NNUE/"stockfish" is already graded prior art** (`stockfish-nnue-as-perturbation-cascade.md` — reuse its mechanism-vs-rhyme ledger, incl. the fence that Walsh-Hadamard has NO NNUE analog); **`0x0F` is `Geo`, not free** (free: 0x03–0x06). "DeepSeek" in this workspace = **GRPO/RLVR** (arXiv 2402.03300), not the LLM — Stage 3, gated. **The POC choice: a Stage-0 encoder bake-off** (7 arms + a deliberately-broken control over 1 yr Z500 at 0.25° = 1,038,240 pts; Spearman ρ/ICC vs physical RMSE under **Jirak** bounds, gate ρ≥0.98). Chosen because it is the only stage whose failure kills everything downstream, the cheapest decisive one, and it **simultaneously discharges F-1** (bgz17 `HierarchicalPalette` 16×16 ancestry vs flat `Palette`) **and helix's own unrun ≥0.9980 probe** (`helix/KNOWLEDGE.md:338-343`). **No new repo** — new workspace-EXCLUDED `crates/weather-poc` on the `perturbation-sim` template (zero-dep default, heavy deps behind off-by-default features); GRIB2 never enters Rust (Python-side slab conversion in the operator's `ecmwf-opendata` fork); no classid mint needed for Stage 0. Storage: `/volume01` hot + S3 via the existing `dev_s3_env` var set. Deliverables D-WX-0..6, all gated on D-WX-5. Doc-only. Rides a PR on jirak.

## 2026-08-09 — persistence-artifact-backed-commit v1 — RATIFIED (Phase A implemented; B–F planned) — main thread

The canonical persistence contract, replacing the #911 cycle-persistence model.
Plan: `.claude/plans/persistence-artifact-backed-commit-v1.md`.

- **The rule:** no artifact-backed semantic change → no write → no new `DatasetVersion`. Thinking runs its whole Rubicon ladder transiently; only a semantic artifact becomes durable, and kanban progress rides along in the commit that was happening anyway.
- **One logical writer**, split by capability: `Clone + &self` for producer submission / read-only projections; the concrete `LanceCycleWriter` non-`Clone`, owning its `Dataset` handle + head, committing through `&mut self`.
- **No rollback, no compensating delete** — a published manifest is history (measured: Lance 9 has no atomic expected-version Append fence); durable in-band `(cycle, batch_hash)` makes reconciliation authoritative.
- **Zero reload on the normal path**, instrumented by `opens()`; reads bounded (`after_cycle`) and projected (timeline never touches payloads).
- **Phases:** A (this contract + owned writer) — implemented on `claude/phase-a-owned-writer`; B shared representation/projection ABI; C live granular visibility + wavefront; D conclusion boundary; E MedCare proof + Gotham wiring; F A2UI/ClassView renderer. Each phase restarts from merged main; public lance-graph stays generic, clinical mappings stay private to MedCare-rs.

## 2026-08-06 — idle-flush-dataset-eviction v1 — PROPOSAL (not scheduled; nothing implemented, nothing measured)

**Plan:** `.claude/plans/idle-flush-dataset-eviction-v1.md`
Feature-gated (**off by default**) eviction of a Lance dataset's LOCAL copy after
an idle period, **skipped (never pushed back) if dirty**, rehydrating on
next access. **The sweep performs CLEAN EVICTION ONLY** — push-back is a separate
operation with its own trigger, and a background sweep must not manufacture the
precondition for its own destructive step (plan §9a; the first draft of this entry
said "pushed back first if dirty", which contradicted the plan's own open item and
was corrected in the PR #901 review round). **Purpose is cost smoothing, not capacity** (operator framing): the
win is the shape of the bill — local disk bills continuously for capacity
provisioned, object storage for what is kept — so the plan explicitly does NOT
justify itself with "otherwise you run out of disk", and never fails an
operation to hold a number. **Operator-set defaults (heuristic, both config):**
idle **> 3 days** AND footprint **> ~300 MB**, pressure-driven and age-ordered;
under budget nothing is ever evicted however stale, over budget the stalest go
first until back under. **The budget is a SOFT spot** — an in-use dataset larger
than the whole budget stays resident, a sweep may legitimately reach no target,
and that state must be *observable* ("no candidate old enough" vs "every
candidate in use" are different findings). Dirty detection = the Lance dataset
**version**, never a hash — carrying an **unclosed verification gate** (a cheap
local version read is assumed, not checked; a BLOCKER if it fails).
**A lease/refcount/guard-type protocol was CONSIDERED AND REJECTED** as
disproportionate at a 3-day floor (operator scope correction) — cheap
check-then-act instead, with the bar set at **"does not corrupt"** (worst case a
wasted rehydration) rather than "cannot occur"; the rejection is recorded so it
is not re-added, and the revisit condition (threshold dropping from days to
hours) is named. Acceptance criteria are **fire/silence pairs** per the P0
falsifiability rule — including the conjunction-splitting silence tests that a
staleness-only policy would fail, and a race test deliberately shaped as a
corruption test rather than an impossibility proof. Five open items, incl.
multi-process access and whether a sweep may *initiate* push-back (currently
assumed **skip**). Prerequisite reading:
`.claude/knowledge/s3-hydration-lifecycle.md`.

## 2026-08-05 — measure-64k-axes v3 — ACTIVE (the three arms Stage A0 earned; M+O build lane dispatched)

**Plan:** `.claude/plans/measure-64k-axes-v3.md`
Operator review of the A0 results designated what comes next. The ordering
takeaway: the expensive part is NOT 64k owners and the unstable part is NOT
sealing — instability lives in filesystem → page cache → writeback → allocator,
so effort belongs in temporal chunk scheduling, Morton ordering, rolling
closure and batch geometry rather than in redesigning ownership. **That is a
hypothesis A0 makes worth testing, not a finding A0 proved.**
**M-arm** (prioritized): `logical → MORTON REORDER → seal → WAL` vs A0's
`logical → seal → WAL`; reorder timed as its own phase, verdict is the SUM
(`reorder_cost − downstream savings`), digest identity mandatory, and the
ordered-chunk fast path measured against T1's stable 78–86 ms.
**O-arm**: `cast→seal→WAL→temporal` vs `cast→temporal→seal→WAL` — isolates
the long-standing "temporal.rs already provides the ordering" hypothesis;
PRIMARY observable is digest identity decided before any timing is read, with
a compile-time firewall so O-B cannot consult the sealed stream, and an
explicit not-constructible outcome instead of a rigged comparison.
**A-arm** (deferred): decomposing L1a's −171 ms build delta into allocation
count / arena reuse / locality / pure-allocation control — separate processes
for the reuse half; the locality half stays BLOCKED on perf counters rather
than estimated.
Unchanged: crypto stays out until rolling closure is measured; the WAL knee
stays unclaimed; D-KIA-A2 frozen; implementation-scoped wording everywhere.

## 2026-08-05 — measure-64k-axes v2 — ACTIVE (rolling epoch closure; supersedes v1's EXECUTION MODEL, keeps v1 as Stage A0 baseline)

**Plan:** `.claude/plans/measure-64k-axes-v2.md`
Operator correction: the 64k boundary stays the ACCOUNTING/VERSION boundary
and stops being the physical turnstile. Model: 64k logical owners → rolling
Morton-ordered chunk closure (Libet 200 ms per-chunk veto windows;
ClosureState Open→Registered→{Vetoed,Held,Deferred}→Frozen→Appended) → ONE
epoch manifest publishes ONE DatasetVersion (chunk appends are never
versions; crash contract: chunks without manifest = invisible abandoned
epoch). Decisions recorded: MailboxId keeps identity only, WriteOrderKey
(morton_chunk/lane/cycle_position) carries storage order; CHUNK baton never
owner baton; "64k complete" = every owner has exactly one accounting
outcome (committed+vetoed+held+deferred+absorbed == 65,536), only committed
advance (#879). Morton cascade L0 page {4,8,16 KiB} / L1 segment
{1,2,4,8 MiB} / L2 epoch 32 MiB / L3 16 epochs — two independent knobs;
temporal.rs gains the verified ordered-chunk fast path (validate+append,
no sort) with digest identity vs the generic path required. Encryption:
per-chunk AEAD contexts (nonce/AAD from epoch+base+chunk-seq+retry+len,
never chunk_id alone), parallel on bounded pool, baton orders appends —
Stage B gated on the AEADs-fork dep decision (P0 forks-only).
Grind taxonomy (CPU/sync/encryption/storage/temporal) measured separately;
16-cycle curve classified warm-up/amortisation/cache-turnover/collapse with
the backlog slope as THE collapse signal. D-KIA-A2 FROZEN; operator
override EXP-KIA-A2-ROLLING-CLOSURE (non-claiming). v1 build lane continues
— its deliverable IS Stage A0 + the shared instrumentation.

## 2026-08-05 — measure-64k-axes v1 — ACTIVE (operator-specified corrected benchmark) — Sonnet build lane dispatched

**Plan:** `.claude/plans/measure-64k-axes-v1.md`
The prior performance/memory numbers mixed FIVE independent axes (logical
owner count / physical SoA layout / WAL segment size / temporal
reconstruction / execution concurrency); this plan varies exactly one at a
time. Arms: B0 DummyOwner cast baseline (the modern #879 fake-owner
control) · B1a/B1b real owner-exclusive SoAs (hot MailboxSoA vs canonical
NodeRow512 — memory claims never blended; derived: runtime ownership tax,
hot representation overhead) · WAL curve W0-current/W1-contiguous (five
segment sizes over ONE 32 MiB frame, write_vectored + exactly one fdatasync
+ one DatasetVersion per cycle; 2 warm-ups + 16 measured cycles = constant
512 MiB per configuration; ONE release binary, never 16 tests) · T0/T1/T2
temporal phases post-WAL over 65,536 × 16 = 1,048,576 rows ·
L1a/L1b chunked-layout control (a physical chunk is NOT an owner) ·
EXP-KIA-A2-64K exploratory concurrency (non-claiming; D-KIA-A2 untouched;
digest-identical sequential-vs-parallel witness). Deliverable: the four
answers — ownership cost, layout cost, WAL amortisation knee (descriptive,
never PASS/KILL), and what genuine parallel thought execution adds before
the deterministic seal.

## 2026-08-02 — medcare-consumer-pull-thinking-proof v1 — ACTIVE (the single active MedCare plan after the two-lineage investigation) — main thread

**Plan:** `.claude/plans/medcare-consumer-pull-thinking-proof-v1.md`
Consolidation of the 2026-08-02 six-agent read-only MedCare/Healthcare
investigation (HEAD `71d1db1`, git unshallowed to 4162 commits). Verdict:
**two lineages, not one incomplete runtime.** LIVE = consumer-pull (MedCare-rs
`medcare-bridge` → vendored `lance-graph-ogar` → `UnifiedBridge<HealthcarePort>`
→ OGAR canon `0x0901–0x090C`; bridge migration COMPLETED at `ddb6c840`
2026-06-21, `MedcareBridge` deprecated alias only). DEAD = host-side
manifest/supervisor/actor scaffold (frozen since birth 2026-05-13; manifest
compile-time-parsed but runtime-orphaned; `MedcareConsumerActor` never
constructed; supervisor hard-codes `StubConsumerActor`; Dispatch rejected
pre-child; `MedCareActor`/`MedCareMessage` exist in NEITHER repo;
`medcare_policy` symbol nonexistent). Two same-named, never-composed
`UnifiedBridge` types (ogar resolver — no authorize; callcenter authorize/audit
— no ogar dep) classified as LATER hardening, not a proof prerequisite.
**Active proof target:** one real medical thought over the live consumer-pull
path — HealthcarePort classids → cognitive-shader-driver + REAL MailboxSoA
(closing the qualia-extractor honesty gap) → owner_adapter cast → PR #879
sparse cycle loop; falsifiers F1–F4 incl. the currently-ABSENT fail-closed
unknown-actor test. `ogar-obo` (MONDO/HPO/Uberon/PATO — verified real, zero
consumer edges) = optional slice only. Older MedCare plans classified in the
plan's §8 ledger (completed / dormant-decision-required / stale-but-unmarked).

## 2026-08-02 — kanban-64k-inverted-awareness v1 — PLANNED / CONJECTURE (parallel thinking + the inverted-awareness witness) — main thread

**Plan:** `.claude/plans/kanban-64k-inverted-awareness-v1.md`
Two operator anchors: (a) real thinking at 64k via kanban orchestration **in
parallel** — everything shipped by `cycle-loop-closure-driver-v1`/PR #879
except the word "parallel" (driver loop is synchronous, fleet is a HashMap,
`KanbanActor` unwired = the named incomplete refactor); Arm A designs the
actor-fleet driver seam (`MailboxFleet`-over-registry withdrawn per codex P1 —
the trait's sync `owner()`/`owner_mut()` borrows cannot reach actor-private
state behind `where_is`; W1 chooses guarantee-dummy single owner vs per-mailbox
`KanbanMsg::Advance` apply) and lands the first ACTOR-OWNED caller of
`owner_adapter::emit_bootstrap_intent` (the existing `cognitive_pass` caller is
HashMap-fleet-driven — the deliberate order-free keyed store, ordering
recovered by `temporal.rs` at read),
then MEASURES parallelism with a pre-registered can-fire/stay-silent falsifier, with the
pre-registered kill condition that failure regrades the claim to "64k-scale
sequential sparse cycles". (b) inverted awareness for the private consumer arc:
ontology = frozen-cathedral LTM, subject STM observations reflected via
rails-shaped READ-ONLY wiring (no `&mut` path to the cathedral, checked
structurally), catalog criteria as binary ranges (contract type + the
catalog-mirror drift guard generalized); view-2 cohort statistics as the WITNESS —
stored under the zero-copy law's ELEVATED carve-out, with the dichotomous
forms named honestly (φ not "Pearson", KR-20 not "α", κ-family not "ICC",
Spearman dropped at view 2), Jirak 2016 noise floors per I-NOISE-FLOOR-JIRAK,
a hard reliability≠validity gate (validity unclaimed until an external
criterion exists), and an anti-circularity rule (witness gates only via
held-out slices — the task-#65 M-GATE lesson promoted to a rule). Arm D:
observer/observed as two Locus categories over ONE arena (cheapest-first via
`standing_wave_grounded_lens`), reflexivity stays escalate
(PROBE-REFLEXIVE-POLICY untouched), and measurable Horizontverschmelzung as a
falsifier with the middle band PRE-REGISTERED before any run (κ≈1 =
redundancy, κ≈0 = no shared horizon, fusion lives between — κ-family per the
plan's own dichotomous rule; ICC only on the jc non-binary escalation) — whose machinery
is also the corpus-side Synthesis producer that un-blocks session task #65's gate 1
without the query-string category error. Waves W0–W6 (D-KIA-0/A1/A2/B1/C5/D1/D3),
each probe-first with both falsifier halves. Blocked-on external: the consumer
physical bake (private repo), validity criterion, `LanceShardSink`. Built on the R1–R15
review list (session 2026-08-02); §0 ground state carries receipts so nothing
is re-derived.
## 2026-08-02 — cycle-loop-closure-driver v1 — PLANNED / CONJECTURE (the seam that makes persist_sink load-bearing at 64k) — main thread

**Plan:** `.claude/plans/cycle-loop-closure-driver-v1.md`
The loop-closure driver: the missing seam that turns the merged `persist_sink`
cycle/WAL bootstrap into a running loop at 64k concurrency. Today
`persist_sink::{persist_cycle, WalSink, versions}` has **zero production
callers** — the loop is open. The driver closes: owners think over the sealed
`Vn`; owners that produce material updates emit **sparse** fire-and-forget
intents; the planner collects/coalesces/freezes one cycle (one WAL, `Vn+1`) and
exposes the **sealed paired-transition set**; the supervisor applies **ONLY the
sealed sparse transitions** (each represented owner advances one legal step;
**all unrepresented owners stay byte-identical**); owners entering CognitiveWork
run the thought and cast the next intent via `owner_adapter`. **Correctness
pivot (corrects the earlier draft): a `DatasetVersion` is global knowledge, NOT
permission to advance every mailbox** — the earlier "fan `on_version` across the
whole fleet" model violated the sparse-cycle ruling and is removed. The sealed
transitions are applied INLINE by the writer (no dataset re-read; NOT 64k async
`LanceVersionScheduler::drive_once`, which is the reader-that-did-not-write
variant). Interim rule: ≤1 durable phase transition per owner per sealed cycle.
Mints NO new types — composes `KanbanMove`/`DatasetVersion`/`SweepSlot`/
`BatchWriter`/`NextPhaseScheduler`/`KanbanActor`/`owner_adapter`/
`recover_and_apply`. Deliverables D-MBX-A6-P4a (drain+seal) → P4b (apply sealed
sparse set; falsifier: 64k mailboxes / 17 sealed transitions → exactly 17
advance, rest byte-identical) → P4c (CognitiveWork+cast round-trip) → P4d
(wait-free emit) → P4e (recovery composition) → P4f (sparse-routing scale
16k/64k, W2a-gated), each probe-first. Home: `lance-graph-supervisor` (structural
fleet owner; new one-way planner path-dep, verified acyclic) with a planner
fallback. Also carries the D-MBX crate-responsibility map (§9), the
adjacent-crates doctrine for symbiont / rs-graph-llm / ogar-* (§10), and the
subagent anti-drift guardrail (§11). HONEST: the CONTROL loop closes; the
durability leg stays the contract-probe fake until the concrete `LanceShardSink`
lands. Board-as-tenant (D-V3-W2a) is a SCALE gate, not a control-loop blocker.
Companion to `persistence-cycle-wal-bootstrap-v1.md` §2 sparse-delta ruling
(EPIPHANIES `E-COMPLETE-CYCLE-IS-PHYSICALLY-SPARSE-NOT-A-FULL-REWRITE-1`).

## 2026-08-01 — CORRECTION to the §8 entry below: `RungLevel 0–10` → `0–9`

The `2026-07-31 — SYNERGY-MAP-S00-S07 §8` entry's summary line reads
"…SPO 2³ fill-state × RungLevel 0–10 → one of the 34 recipes…". `RungLevel` has
exactly 10 variants `Surface=0`…`Transcendent=9` (`crates/lance-graph-contract/src/cognitive_shader.rs:157-169`;
`from_u8` saturates `>9` to `Transcendent`) — there is no rung 10. The plan doc
body was corrected in `b6b6757`; this prepended note corrects the board twin
per the append-only rule (the past entry stays intact). Confirmed by a
three-agent stale-doc audit (2026-08-01).

## 2026-07-31 — SYNERGY-MAP-S00-S07 §8 (capstone inspiration, AMENDED into the existing map) — **⛔ RESTING (operator, 2026-07-31: too many gaps — do not build; §8.6/§8.7 purpose corrected to torque/semantic-pressure attention headers, never grammar resolution; council grades banked in the §8 status banner)** — main thread

**Plan:** `.claude/plans/SYNERGY-MAP-S00-S07.md` **§8.0–§8.8** (appended to the
existing S00–S07 map; §6 no-net-new-structures stays closed).
**⊘ READ §8.0 FIRST — it is a MEASURED RETRACTION of the original §8.1**
(six Read-only code passes falsified every load-bearing claim: domino is a
4×4/16-lane BF16 tile not 64×64; lane_j's 4096 is a hash-bucket group-by
table; attention is k×k palette-archetype canonically 256×256; stockfish-rs
is not readable in this environment; blasgraph has no splat/3DGS and no NaN
mechanism). §8.1-MEASURED carries the real Stockfish seam: NNUE FT columns
as a TEST CORPUS validating the palette256 cosine-replacement, not a
mechanism the substrate imitates. Operator-taught
arc, same-day corrections cited in the provenance footer. The map for the next
session: **§8.8 is the anchor despite being last-numbered** — the resolution
ladder runs grammar floor FIRST (24×i4 anaphora pointers where i4 = −8..+7 =
the sentence window, 24×i4 = 12 B = the facet payload [CONJECTURE, needs
ClassView sanction]; Valenz; Tempus as deinterlacer frame-stamps —
Plusquamperfekt/Futur II as version-stamps; SPO 2³ fill-state × RungLevel 0–10
→ one of the 34 recipes via the already-certified convention), then §8.5's
Evaluation wire (the ONE-phase join: kanban loop → nars_engine, an
Outcome→premises→op adapter — domino STAYS, pay-forward attention headers per
§8.1–8.2 with the Pythagorean-comma escalation residual), then §8.6 ambiguity
resolution as micro-Horizontverschmelzung over DEINTERLACED frames (§8.3:
temporal.rs = deinterlacing à la GPS-relativity, 64×64 = splat hydration; §8.4
corrected: NO vsa_bundle — Revision on (f,c), contradiction preserved), then
§8.7 four-lens Doppelspalt (Wittgenstein/Nietzsche/Kant/Hegel as style
vectors → four Ψ ripple fields; cloned-lens control as the can-it-stay-silent
falsifier), LLM tail last. deepnsm-v2 crate untouched by ruling. A withdrawn
probe verdict (tesseract-side, retention-axis category error) is recorded in
§8's provenance + tesseract-rs CLAUDE.md.
## 2026-08-02 — persistence-cycle-wal-bootstrap v1 — ACTIVE (bootstrap SHIPPED #878; temporal/revision upgrade PLANNED) — main thread

**Plan:** `.claude/plans/persistence-cycle-wal-bootstrap-v1.md`
Documentation-only architectural ruling recording the *role* of the #878
persistence seam and the larger two-dimensional temporal architecture it
bootstraps toward. #878 is a **primitive cycle/WAL bootstrap** (concurrent
results → primitive slot collection/order → freeze one cycle → one amortized
WAL write → one `DatasetVersion`), with six hard guarantees (single sealed `Vn`
read horizon; open-cycle results invisible as `Vn` input; freeze-before-I/O; one
seal = one WAL write = one version; no live mutable SoA borrow to the WAL). The
scalar slot/order model is **explicitly provisional** — sufficient for the
execution/durability plumbing, not the final temporal representation. Two
orthogonal dimensions: **horizontal** = `temporal.rs` coherence within a frame
(book→chapter→verse→span for deterministic streams; partially-ordered
neighbourhoods for medical/higher-order thought — hence a scalar key is
insufficient); **vertical** = `DatasetVersion` succession + cheap
Stockfish-style hindsight lookup. Planned upgrade: a wait-free-emit shadow
`temporal.rs` coherence pass feeding `revision.rs` forward-correction into a
later cycle — a sealed version is never silently rewritten. Cross-refs (does not
re-specify): horizontal detail → `temporal-markov-and-style-classes-v1.md`;
D-MBX-A6 tracking → STATUS_BOARD; per-row write gate →
`mailbox-cycle-aware-write-contract-v1.md`; reshape ruling → EPIPHANIES
`E-THE-DURABLE-UNIT-IS-THE-CYCLE-...-1`. Scope exclusions: no cohort internals /
slot count / actor-neighbour waiting; no new semantic/temporal/rung/witness/
branch/ancestry types; no reviving ThoughtWitness/basis/awareness_seq/per-cast
WAL.

## 2026-07-26 — rosetta-codebook-convergence v1 — PROPOSED (D-RCC-1 calibrator runnable today) — main thread

**Plan:** `.claude/plans/rosetta-codebook-convergence-v1.md`
The Bible Rosetta SoA + multi-codebook qualia agreement: frozen verse address
= external key ⇒ all translations are LANES on one row (~31k rows, in-memory);
language = lane discriminant resolved from classid (no LanguageDto — the
witness facet is the shipped `ClauseSignature`); codebooks never merge — the
qualia of a word is a VECTOR OF AGREEMENTS (rank stats, i4, support-masked,
POS-routed hydration); sense resolution = Schnittpunkt of cross-language
sense-set intersection (extensional) × CLAM/HHTL cascade descent
(intensional); cross-lane constraint propagation to fixpoint (facts cross,
form never; propagated ≠ attested); Czech/Kralická as the aspect-marked
lane; bake as PD-texts-only Release with NC treebanks as local oracle
(libtesseract pattern). Deliverables D-RCC-1 (lanes-to-singleton
CALIBRATOR — per-item anchors are the value, blocks nothing; operator-corrected
from a kill gate) + D-RCC-2..8. Absorbs task-board W4/W7/W15/W17/W18;
un-gates W11 via D-RCC-4. Blockers §4: per-treebank licence re-verify,
Kralická edition provenance, versification map source, Greek PD edition.

## 2026-07-23 — scientific-kg-substrate v1 — PROPOSED (scoping; outward-facing crawl BLOCKED) — main thread

**Plan:** `.claude/plans/scientific-kg-substrate-v1.md`
The operator's scientific-KG wave, scoped: `spider-rs (crawl, NEW/BLOCKED) →
tesseract-rs doc.v1 (OCR, EXISTS) →OGAR→ term extraction (NEW, the gate) →
deepnsm-v2 shape/ancestry/reason (SHIPPED) → scientific KG → MUL
(lance-graph-planner, EXISTS) + D-SRS-3 basin self-codes (PLANNED)`. Mostly a
composition of existing seams; the two new pieces are term extraction and the
crawl. Gate: `E-ACADEMIC-VOCAB-COLORBLIND-1` — the KG gates on entity/term
extraction, not an academic lens. Deliverables D-SCI-1 (term extraction, local,
buildable) → D-SCI-2 (OCR ingest via the tesseract seam) → D-SCI-3 (crawl,
OUTWARD-FACING, blocked on scope) → D-SCI-4 (MUL reasoning + adjacent thinking,
depends on D-SRS-3). Open blockers §4: spider-rs fork coordinates, crawl
scope/robots/licensing, MUL wiring direction, KG persistence.

## 2026-07-22 — self-reasoning-substrate v1 — PROPOSED (doc-only) — Opus plan-writer (capture fleet)

**Plan:** `.claude/plans/self-reasoning-substrate-v1.md`
Self-reasoning substrate: the derivation DAG as the pointer fabric one level
up over the 31,327-triple Bible KG. Deliverables: D-SRS-1 (derivation-pointer
fabric), D-SRS-2 (rung stratification enforcement / fixed-point closure),
D-SRS-3 (basin self-codes + uncertainty self-report), D-SRS-4 (the
self-reference falsifier). Status PROPOSED, doc-only — no code yet.

## 2026-07-22 — literature-probe-ladder v1 — PROPOSED (doc-only) — Opus plan-writer (capture fleet)

**Plan:** `.claude/plans/literature-probe-ladder-v1.md`
Literature as falsifier: 8 genres → 8 LC artifacts → previously-impossible
milestones. Deliverables: D-LIT-1 (Milton inversion via canonical
cross-instances), D-LIT-2 (Christie red-herring vs clue-chain, differential
Jirak gate), D-LIT-3 (synoptic elect_peers source recovery), D-LIT-4
(derivation fabric over Bible triples, shared gate with D-SRS-1). Status
PROPOSED, doc-only — no code yet.

## 2026-07-22 — w3-template-mask v1 — PROPOSED (gated on D-W3M-1) — Opus plan-writer (capture fleet)

**Plan:** `.claude/plans/w3-template-mask-v1.md`
W3: LC template mask + count-derived pair table (no finetuning).
Deliverables: D-W3M-1 (count-vs-oracle probe, THE gate), D-W3M-2 (8 KB LC
relation mask + cheap-check-first), D-W3M-3 (StepMask integration). Status
PROPOSED, gated on D-W3M-1.

## 2026-07-21 — causal-rung-standing-wave v1 — PLAN DRAFTED (probe-gated, no code yet) — main thread

**Plan:** `.claude/plans/causal-rung-standing-wave-v1.md`
The p64→v3 cognition layer over the M20 awareness facets: the SPO 2³ rung
ladder reimagined as **8 canonical `NamedView` masks amortized over one
`SpoFacet` register** (counterfactual = `distance(spo(), witness())` — the
semantic triple vs the AriGraph witness triple), causality **trajectories** as
`walk_rails` walks over the rungs along the `temporal.rs` sorted stream, and
the **standing wave** = the Markov superposition of per-version rung readings
(orientation "for free" from stream order — the claim is stated falsifiably in
§4 and gated on D-CSW-1). Self-awareness (CE64 signed mantissa + truth) is
**consumed from M20 A6/A3**, not re-planned. Endgame §5: AriGraph basins
promoted to causality-edge candidates carrying rung decomposition; entropy
work driven by the rung-content ladder (144 atoms / 34 NARS recipes /
frozen·learned·explore triangle); qualia texture → gestalt → MUL. Composes
ONLY shipped/planned surfaces (`CausalMask` × `SpoFacet` × selection #776 ×
`distance()` × temporal.rs × M20 A2–A7). Everything CONJECTURE until probes
D-CSW-1..3 report; no bytes before the M20 auditor+mint gates. Open decision
O1: canonical ladder masks + per-class facet election (recommended). Carries
the #774 post-mortem hard rules (no byte-sniffing, ClassView-elected readings,
contract::distance only, no "wiring/replaces" claims without a caller).
**§0.5 economics (operator refinement, same day):** pay in REPRESENTATION
(the full-width awareness facets), earn three returns — free orientation
(stream order), per-pair testing as a cost-ordered **escalation cascade**
(rungs gate rungs; counterfactual only on survivors — the HHTL/RouteAction/
elevation discipline with Pearl's ladder as level structure; the standing
wave IS the escalation gate), and the **metacognition surface** (awareness
rows are first-class rows in the same substrate — the recursion is the v3
substrate self-aware by construction). D-CSW-1 now also measures the
pruning ratio with separation preserved.

## 2026-07-19 — graph-desktop-platform-synergy-map v1 — MAP COMPLETE (Phase 0, gate ledger) — main thread

**Plan:** `.claude/plans/graph-desktop-platform-synergy-map-v1.md`
Phase-0 deliverable of the operator's multi-session graph-desktop-platform
master prompt (application store → auth → semantic remote desktop → graph
execution → reasoning → DTO/IR memory). **Scope (operator, 2026-07-19):** the
IR substrate is **our own — OGAR's transpiler sink-in substrate** (apps become
semantic graph packages by transpiling into the OGAR IR); the concrete target
is **"Odoo-rs at the cost of a ~2 MB import"** (import Odoo model defs →
transpile into OGAR IR → run as a graph desktop, not a reimplementation); and
the **main focus is the architecture proof-of-concept**, not exhaustive
mapping. The `automataIA/*` repos from the (ChatGPT-authored) master prompt are
**OUT OF SCOPE** — an artifact, not references; this supersedes
SYNERGY-MAP-S00-S07 §4.G's REUSE treatment of them. **One correction to that
prior map:** `rs-graph-llm` was recorded there as "not an AdaWorldAPI repo,
out of scope" — it exists, was cloned this session, is real and tested (47
tests / 4 crates), and `graph-flow-kanban` already directly consumes
`lance_graph_contract::kanban::{ExecTarget, KanbanColumn, KanbanMove}` —
promoted to in-scope, partially-wired. **Findings this map adds** across OGAR
(semantic ABI SOLID; signed package manifest + a projection-dependency index
are MISSING — the PoC's real build surface), a2ui-rs (DesktopSession/
SealedTransport/FieldviewClient/a2ui-paint SOLID; a **regression found** —
`gpu_lut_probe.rs` silently stopped compiling on origin/main at `9d9505b`), and
lance-graph (the commit path is the **zero-copy** single-owner `BatchWriter` +
Lance version + `temporal.rs` deinterlace on lance 7/lancedb 0.30 — PROBE-GREEN;
`expected_version`/CAS is **moot by design** under mailbox-single-owner writes,
a verify-not-build gate, corrected from an earlier "gap" framing). **The
golden slice is a wiring, not a build:** MedCare-rs's `p_rehost_full.rs` (this
session's prior work, PR #216/#217, merged) already proves
launch→render→invoke→delta end-to-end on a real screen, sealed both ways,
painted to real PNG pixels — **four of the master prompt's seven example-flow
steps are SOLID today** (commit is PROBE-GREEN; package + install are the two
MISSING steps = the PoC's package/install seam). Gates (§4): projection-
dependency index, verify-CAS-unnecessary, minimal signed package manifest
(exercised as the Odoo-rs / P-REHOST golden package), gpu_lut_probe re-wire
(a2ui-rs, surfaced not owned), AuditSink contract-side home, ClassId u16/u32
unification. Review-corrected on PR #763 (Codex + CodeRabbit caught the
five→four SOLID miscount and the external-repo count; both folded).

## 2026-07-19 — persistent-nars-kg v1 — ACTIVE (probe-gated) — main thread

**Plan:** `.claude/plans/persistent-nars-kg-v1.md`
Synthesizes three parallel specialist mappers (truth-architect / trajectory-cartographer / recipes-atoms) against the operator "escape hatches" directive (a persistent NARS knowledge graph with grammar-driven ambiguity resolution). **One-line finding: everything is designed, almost nothing is wired into a loop** — the 34 recipes + 7 truth functions + 2³ `CausalMask` + MUL + 144-verb table all EXIST; every persistence lane (the 512-B node's tenants) EXISTS; `infer_deductions(&self)` writes nothing back (95,410 deductions recomputed + discarded every run). The program is **wiring + persistence + two probe gates**: **M-RUNG-1** (does the 2³ `{SO,PO,SPO}` rung fan carry a decision? gates all reasoning wiring) and **P-PERSIST-1** (twice-on-same-text: does pass 2 read instead of recompute?). Waves W-A..W-G. **W-A DONE** this session (deepnsm naming heuristic — `E-NAMING-HEURISTIC-CAPITALIZATION-1`). Frankenstein guards: two divergent MULs bridge by scalar signals (never a 3rd); 7 truth fns in 4 places (call one); the 2³ mask can't carry rung content; the "36" persona adjectives are a decoy vs the **34** NARS recipes.

## 2026-07-18 — soa-32-tenant-awareness-redundancy v1 — DRAFT (envelope-auditor gate pending)

**Plan:** `.claude/plans/soa-32-tenant-awareness-redundancy-v1.md`
Advances ENTROPY-MILESTONES **M20** (64-bit awareness cram → 96-bit facet
payloads) per operator directive: *"keep causaledge64/episodicwitness64 for
reference … get all 32 tenants together in 512 bytes sized SoA to reach the
actual smartness, and then use JC crate to find redundancies. Overcome
conjecture first."* States the CausalEdge64-v2 conjecture (the "awareness after
2³ AND streaming cycles" = the Pearl-2³ causal mask + structural-temporal
accumulation) as falsifiable, then builds the honest full-width representation
BESIDE it: current **13 tenants → 32** via ~7 awareness facets (A1–A7, each L4
`6×(8:8)` palette256², **derived field-by-field from CausalEdge64/EpisodicEdges64**
— NOT invented) + deliberately-redundant sibling lanes, all additive within the
324 B reserved slab headroom (RESERVE-DON'T-RECLAIM, no ENVELOPE_LAYOUT_VERSION
bump). The **jc battery is the mechanical M20 collapse gate** (§3) — Cronbach α
per construct (71.5%-disagreement precedent = keep-both), pairwise ICC/Spearman
across lanes → the *measured* awareness width either vindicates or replaces the
64-bit hypothesis. **Rides the D-TRI arc:** §3 EXTENDS D-TRI-2's jc gate to the
awareness lanes; A1–A7 follow the D-TRI-1 triangle-tenant shipped precedent
(#717, auditor LAYOUT-CLEAN); shares the BoardAggregates batched OGAR mint. D-ids
D-AW-1..5. **No bytes land** until the envelope-auditor verdict + batched mint.
D-AW-1 (this turn): plan + auditor gate. CausalEdge64/EW64 stay for reference.

## 2026-07-17 — dtri1-classid-mint-spec v1 — SPEC (ratifiable, mint-gated)

**Plan:** `.claude/plans/dtri1-classid-mint-spec-v1.md`
The classid half of D-TRI-1, spec'd to the handoff boundary after the
value-tenant half shipped (#717). Byte-precise proposals for the batched
OGAR mint: **chess `0x06`** (episode/candidate/iteration/event — operator-
ruled byte), **Cognition task domain `0x03`** (fan-out/counterfactual/
synthesis/inference/deduction/extrapolation/syllogism — operator-ruled
canonical; byte proposed, operator knob), **BoardAggregates** value tenant
@ row_offset 188 (`U8×8` proposed). Execution sequence (OGAR originates →
lance-graph mirrors + parity tests → read-modes → BoardAggregates lane),
the P4 `ValueSchema::Thinking` proposal (TD-TRI-1-P4 #2), and the S1/S3/S5
coordination with the graphrag arc. **No bytes land** — the doc-W4 council
executes post-S1 (community-id gate). Two open knobs flagged: Cognition
byte `0x03`, BoardAggregates width. Ties task #15 (P2).

## 2026-07-17 — graphrag-doc-retrieval-soa-integration v1 — DESIGN + FIRST CODE (probe-gated)

**Plan:** `.claude/plans/graphrag-doc-retrieval-soa-integration-v1.md`
**v1.2 (2026-07-17, operator-directed):** (a) the base is a *meaning measurement* —
COCA + NARS are co-equal core faculties; agnosticism is scoped to raw data +
consumer modelling only; the 12-byte facet is `6×2×8bit` (CLAM), never f32; 256 =
ranking (needs cosine-replacement), 256² = distribution (as accurate as
content-blind f32); the `6×(8:8)` register is polymorphically `part_of:is_a`
family-identity OR palette256² centroid (§3a). (b) Leiden community synergies —
distributional-meaning modes, NARS-truth-weighted (§3b). (c) the DocumentID-KV /
witness-handle seam (§4a). **FIRST CODE SHIPPED (D-GR-3a):** `arigraph/community.rs`
— `TripletGraph::communities()`, multi-level Louvain, deterministic, 5 tests.
**v1.1 (2026-07-17, operator-directed):** NO standalone `crates/graphrag` —
**expand AriGraph in place** (`arigraph/community.rs` Leiden + PPR into the
existing `arigraph/retrieval.rs`), complementing the episodic-witness basins
AriGraph already owns (`witness_corpus.rs`/`episodic.rs`). A crate would be a
free-function-on-carrier's-state (litmus reject) + a parallel retrieval layer
beside the existing one; AriGraph has no community/partition type today, so
Leiden fills the gap. Dissolves the §10 dep-weight feature-gate. The
`DocGraphQuery` contract trait + a small out-of-graph BM25 leg are the only
zero-dep additions.
**Scope (v1):** evaluation + wave plan for a query-side retrieval surface + a
`DocGraphQuery` contract surface, both reading the *calcified*
document-graph substrate. Reframes the task's "lance-graph feeds ogar-doc": OGAR
owns doc ingestion + the `document 0x080B` mint (`ogar-from-docv1` →
`ogar-doc-ir` → `ogar-doc`, all built); lance-graph provides the contract types
OGAR consumes + query capability. graphrag is query-side ONLY — never ingests
(door-knocking-compiler test; assembler-vs-storage boundary). REUSE:
`causal_edge::CausalEdge64` (SPO edge), native NARS `(freq,conf)`,
`WitnessTable`/`EpisodicEdges64` (provenance; `EpisodicWitness64` = a *queued*
column), AriGraph `TripletGraph`+`spo_bridge` (fact store), `MailboxSoaView`,
CAM-PQ, `lance-graph-arm-discovery` (extraction proposer). BUILD only the 3
gaps: hierarchical Leiden, HippoRAG-PPR reset-distribution, BM25. **Retrieval =
rung ascent** (#708 / D-TRI-6 `RungElevator` + canonical `RungLevel` +
predicate-plane widen; BLOCK ascends, FLOW at base) up the §3a Maslow pyramid.
Probe-first: **G0 P-GRAPH-LOADBEARING** (graph beats vector-only?) gates all
Leiden/PPR code. graphrag-rs (automataIA) = REUSE-AS-REFERENCE
(`E-V3-GRAPHRAG-INV-1`). Composes atop
`oxigraph-arigraph-cognitive-shader-soa-merge-v1`. D-GR-1..5; D-GR-5 (OGAR seam)
mint-gated + baton-audited. No bytes land.

## 2026-07-17 — triangle-tenants-gestalt-separation v1 — DESIGN (mint-gated)

**Plan:** `.claude/plans/triangle-tenants-gestalt-separation-v1.md`
**Scope (operator-directed):** the autopoiesis triangle as THREE value
tenants (Frozen/Learned/Explore Style — 12 slots x palette256 atom each,
slot = StyleFamily ordinal OR template step, ClassView-selected: one
register, two readings); awareness surfaces kept apart (triangle =
policy; episodic witness + basins = memory; gestalt awareness =
ResonanceDto/palette resonance; opponent mirror-SoA = counterfactual-
goalstate EMULATION, a sibling compartment at the pyramid apex — NOT a
gestalt read, operator correction §2a; chess tenants = quarantined
domain corpus); the nail->hammer dispatch direction (object resonance
fetches the tool, never the inverse); the §3a Maslow pyramid of
cognition (observation/gestalt first -> SPO 2^3 -> CausalEdge64 NARS
candidates -> NARS candidate DESIGN/revision -> counterfactual apex;
RungElevator wiring design, audit receipts — the ladder is shipped, the
stateful ascent loop is the missing wiring); the 12-slot
redundancy landed old+new and MEASURED with the jc battery before any
collapse. Probes D-TRI-1..6. NO bytes land — everything rides the next
batched mint + envelope-auditor gate (with W2a BoardAggregates, the
Tasks-SoA task classid, and the chess classids as ONE batch).

## 2026-07-16 — h268-probe-wave v1 — ACTIVE

**Plan:** `.claude/plans/h268-probe-wave-v1.md`
**Scope:** convert three cheap conjectures from the merged H.268 arc
(ndarray #242-#245 / lance-graph #695-#701) into measured verdicts,
CPU-only, no new deps: PROBE-WH-MAG (WHT₁₆ magnitude preconditioner vs
direct i4+i2, in bgz-tensor — grades E-WH-TWO-SIDES-SIG-CHECKSUM-1 leg 1),
PROBE-SIG-CHECKSUM (depth-2 signature as replayable trajectory digest, in
jc behind `hambly-lyons` — leg 2), PROBE-WALK-SPECTRUM (stride-4-mod-17
autocorrelation vs PRNG baseline at palette-lattice periods, in helix —
grades §10(g) anti-confabulation). Explicit non-scope: PROBE-GPU-LUT
(wgpu), OGAR PHASE-1/PERT-RHO/PYR-1, A8. Sonnet drafters + Opus
adjudication; autonomous merge after clean CI/review (operator-granted
this goal).

## 2026-07-10 — temporal-markov-and-style-classes v1 — ACTIVE

**Plan:** `.claude/plans/temporal-markov-and-style-classes-v1.md`
**Scope:** the operator-ratified cognition arc: Track A — Markov as
`temporal.rs` sorted stream over grammar ambiguities, VSA demoted to the
I-VSA-IDENTITIES four-test niche, L4 palette256² tenant in the Morton
2bit×2bit cascade shader (probes D-MTS-1..3 gate ALL removal/implementation;
D-MTS-4 sharpens M4's target). Track B — thinking styles as classes under
domain:appid:classview (StepMask × WideFieldMask + rung set + KausalSpec as
class-record properties; D-TSC-1 M9 dedup BLOCKS the rest; D-TSC-4 W6c
coexistence re-ruling escalated to operator). Track C — orchestration organs
(ack-pump shipped; W2c re-scoped to storage/read-glove). Canonical rulings:
EPIPHANIES `E-MARKOV-TEMPORAL-STREAM-1` / `E-THINKING-STYLES-ARE-CLASSES-1`
/ `E-ORCHESTRATION-ORGANS-1` / `E-ACK-IS-THE-KANBAN-TRIGGER-1`.

## 2026-07-07 — pdf-to-text-ocr v1 (tesseract-rs) — ACTIVE

**Plan:** `tesseract-rs/.claude/plans/pdf-to-text-ocr-v1.md`
**Scope:** close the gap from the DONE byte-parity line recognizer
(`E-OCR-IMAGE-TEXT-1` + `E-OCR-PIXSCALE-COMPLETE-1`) to **PDF in → text out**,
in Opus-4.8-orchestrator / Sonnet-5-worker batches. Phases: P0 plateau PRs
(ruff `claude/walk-free-functions` pushed, 1-click PR; OGAR mints
0x0805..0x0809 banked as patch — the lance-graph `ogar_codebook` mirror +
`lance-graph-ogar` COUNT_FUSE 79→84 is **D0.5, queued behind the OGAR merge**,
two-sided drift fuse, never one side alone) · P1 dict/word-box accuracy ·
P2 decode+Otsu input layer · P3 textord marathon (harvest-first) + marked-approx
line finder · P4 renderers · P5 PDF front-end · P6 golden-corpus E2E.

## 2026-07-04 — epiphany-integration (membranes, parity, and the unified ruff phase sequence)

Plan: `.claude/plans/epiphany-integration-2026-07-04-v3.md`. **The full review-pipeline product** (operator-directed: Fable-5 draft → 5× Sonnet PR-history drift audit across lance-graph #618–#645 / OGAR #139–#151 / ruff #33–#41 / ndarray → 5× Opus savant review (iron-rule / dto-soa / prior-art / cascade-impact / creative-explorer) → 3× Opus brutal review (overclaim RESTATE·10, dilution REPAIR·3, baton CATCH-CRITICAL·1) → all 20+ findings folded). **Registry (§1):** 2 new parent laws — `E-BOUNDARY-FUSE-1` (where the compiler's cross-boundary guarantee ends, a mechanical fuse begins: grep / pinned-literal test / serialized-allocation gate) + `E-REGISTRY-COMPLETENESS-ORACLE-1` (convergence/round-trip/classify failures reveal registry gaps) — plus 14 instance rows incl. the self-caught `E-PLAN-GROUND-STATE-IS-A-RANGE-1` (a multi-repo plan drifts faster than it's authored: ruff moved #39→#41 mid-draft and #40 WAS a plan item landing; cite the executable, never the prose). All keys PENDING the epiphany-brainstorm-council (deliverable B1). **Deliverables:** Group A = unified ruff phase sequence (A1 NEW-branch mint per BH-4 — never re-point the shared branch; A2a registry freeze at the *derived* count 62; A4 reassembler-generalization re-scoped as a FEATURE; A5 convergence gate; A7 falsifier fence blocked on Q-A7 after BH-5 killed naive structural regexes as a meta-membrane leak). Group B = council filing + broadcast-first V3-folder drafts with 7-day fallback. Group C = OGAR doctrine bullets (insertion points pinned). Group D = the consumer-side baton homes (ruff board file carries plan pointer + gate markers). Cross-refs mandated on 9 OVERLAPS rows; 2 rows filed [CONJ]. Doc-only. RATIFIED (execution queued behind D1→A1).

## 2026-07-04 — deepnsm-v3-convergence (DeepNSM is the encoder that fills reserved tenants, not a migration target)

Plan: `.claude/plans/deepnsm-v3-convergence-v1.md`. **Answers the operator's "migrate everything of DeepNSM to V3 + check convergence with cam_pq 48-bit vs 6×palette256² vs causaledge64 vs SPO-nars-2³ vs episodic-witness/AriGraph-basins" question with a mapper-grounded scoreboard** (`E-V3-DEEPNSM-IS-THE-ENCODER-NOT-A-MIGRATION-1`). Reframe: those are not four rival representations but ONE composed stack (node-code → edge → truth → memory); DeepNSM is the trained encoder that fills tenants V3 already reserved, not a payload to port. **The static convergence is already PROVEN** (#624 P0–P5: deepnsm→palette ≡ arm-discovery byte-exact, `CausalEdge64` round-trip, Pearl 2³, Aerial+ ARM→`CausalEdge64`, NAL reasoning); this plan credits that baseline and names the genuinely-unbuilt seam: the **memory layer** (no episodic-witness `ValueTenant`; `witness_tombstone.rs` calcify chain is `todo!()`; `basin=family` is doc-only — AriGraph runtime references neither `NodeGuid` nor `family`). **The recognition:** the COCA gridlake `Cell` (`helix48+campq48+count/truth`) is a byte-subset of `HelixResidue` + CAM-PQ facet + `Meta` — landing it is a `ValueSchema` READING over existing tenants (zero new tenant, no version bump), = task #17. Deliverables: D-DNV-1 recognition (task #17, buildable) → D-DNV-2 SPO→`CausalEdge64`+2³ on real COCA (buildable) → D-DNV-3 arm-discovery second leg (GATED on `ARM-JIRAK-FLOOR`) → D-DNV-4 memory tenant (own wave + probe). Extends `v3-convergence-wiring-v1` (wire-don't-invent); does not supersede it. Doc-only. PROPOSED.

## 2026-07-02 — v3-substrate-integration (W0–W6; the .claude/v3/ consolidation)

Plan: `.claude/v3/INTEGRATION-PLAN.md` (pointer stub at `.claude/plans/v3-substrate-integration-v1.md` — operator directed a dedicated `.claude/v3/` folder for overview). **Consolidates the 2026-07-02 operator rulings into one wave-ordered execution plan**: W0 ratify/document (the `.claude/v3/` tree + awareness layer: knowledge docs, `v3-*` agent cards, `/v3` skill, `/v3-audit` command, CLAUDE.md/BOOT.md entrypoints) → W1 envelope+ownership (the keystone: `mailbox_owner()` SHIPPED; ahead-firing batch writer `cast(on_behalf, BusDto)` + delegation cache) → W2 kanban executors (D-MBX-A6 adopt; board-as-TENANT; supervisor sole-mutator wiring; symbiont arm BLOCKED on surrealdb kv-lance coordinates; 550 ms budget via elevation) → W3 compiled templates (StepMask; ElixirTemplate→graph-flow adapter with ownership inheritance; Rig oracle equivalence-gated compile-down; catalogue internal until P4) → W4 DTO ladder (D-PERT-1 adopt; cast-pairing call sites) → W5 consumers (q2 re-bakes/cpic mereology; write-on-behalf adoption; D-VCW-3/5 probes) → W6 monitor & retirement (ONE two-metric range-count scanner; P4 = adoption 100%, operator checkpoint; alias retirement corpus-proof-gated). Principle carried over: wire, don't invent — the plan adopts existing D-ids (D-MBX-A6, D-PERT-1, D-CC-*, D-VCW-*, D-CCF-4) rather than re-minting. Extends `v3-convergence-wiring-v1` + `soa-value-tenant-migration-v2`; supersedes stale CollapseGate prose everywhere via primer §6. ACTIVE.

## 2026-07-02 — classid-canon-custom-flip (TRIGGERED — the §2.3 atomic flip is live)

Plan: `.claude/plans/classid-canon-custom-flip-v1.md`. **Operator pulled the trigger** ("now is the right time for the migration — document it accordingly"): canon (`domain:appid`) moves to the classid's HIGH u16, custom (the temporary `0x1000` V3 marker, later the render/dynamic-classview space) to the LOW — stored `0x0701_1000`, human-readable `0x07:01::1000`. Grounded in the same ruling: OSINT low byte = APPID space domain-wise (q2=`0x01`; zero vocabulary rows — OGAR PR #146), FMA/CPIC own domains under q2 (CPIC normalizes `:00`→`:01`), q2 push gate WAIVED. Mechanism: ONE flippable `compose_classid/split_classid/CLASSID_CANON_HIGH` in the contract (per `E-CLASSID-SPLIT-ORDER-IS-A-FLIP`), `flip(flip(x))==x` probed, **mint-forward with an I-LEGACY version boundary** (legacy `0x0000_XXXX` classids never blanket-reinterpreted). Phases: P0 route-through (zero behavior) → P1 flip+coexist → P2 OGAR#95 hi-u16 app-prefix reconciliation (operator checkpoint) → P3 q2 re-mints (dissolves `ISS-Q2-CPIC-MIRROR…`) → P4 `0x1000` retirement (operator checkpoint). Supersedes-by-trigger `E-CLASSID-HUMANREADABLE-REORDER-DEFERRED`; executes `soa-value-tenant-migration-v2` §2.3. ACTIVE.

## 2026-07-01 — v3-convergence-wiring (wire, don't invent — every layer already contains its own solution)

Plan: `.claude/plans/v3-convergence-wiring-v1.md`. **Operator all-in ("I'm all in for your ideas — document and PR so other sessions converge"); model split Sonnet-grindwork/Fable-decisions.** The organizing finding (`E-V3-TENANTS-ALREADY-EXIST-WIRE-DONT-INVENT`): the V3 substrate's gaps are unwired seams, not missing machinery — every deliverable is a probe or a wiring of EXISTING types, §0 anti-invention throughout. **Seam list:** D1a `RungLevel::{from_u8,elevate,de_elevate,pearl_level,causal_mask_bits}` + `RungElevator` (zero-dep "elevates on sustained BLOCK" as a pure policy over `GateDecision` + the P2/P3-certified mask algebra; converged with `escalation::rung_delta` via `apply_delta` — one ladder, two signal sources: gate streaks = System-2, felt-parse = System-1) — SHIPPED; D1b driver wiring (replace `ctx.rung = 1` proxy, dedup wire/grpc u8→rung matches) — Sonnet in flight; D2 P6 wave-convergence probe (markov_soa's injected distance = the SAME certified 256×256 palette read as P1–P3; the table is the join object) — SHIPPED (2 tests, 6/6 module green); D3 P7 render probe spec (ClassView bitmask → askama; rendered fields == masked tenants; q2-side, push-gated, spec ready §3); D4 one-row registry (codebook row seeds `{tail, value_schema, edge_codec, bitmask, template}`; read-mode parity fuse sibling of COUNT_FUSE; Phase B gated on operator + osint decision); D5 nibble-hierarchy falsifier (FNV `cascade3` bytes have no nibble ancestry → HHTL on bake mints is tier-granular; `ISS-Q2-CASCADE3-NIBBLE-ANCESTRY`); D6 negative-existence-claims worker rule (knowledge doc Rule 7) — SHIPPED; D7 rig/rs-graph-llm FailureTicket loop — deferred frontier (first place determinism ends). **Doctrine (no code):** the two SoA worlds stay two — Lance columnar I/O is the reconciler; consumers write against per-row accessors; column borrows are the owner's privilege. ACTIVE.

## 2026-06-26 — ogar-sink-in + consumer-bridge removal (medcare-bridge → UnifiedBridge → delete)

Plan: `.claude/plans/ogar-sink-in-and-consumer-bridge-removal-v1.md`. **Codifies the sink-in layering + sequences the final bridge deletion.** Grounded finding: the migration is **~90% shipped** — all 6 per-consumer bridges (incl. `medcare_bridge.rs`) are already `#[deprecated] type FooBridge = UnifiedBridge<FooPort>` aliases over one generic harness; `docs/CONSUMER-BRIDGE-DEPRECATION.md` (OGAR#95) is the live doctrine ("nothing removed; deletion lands after consumers migrate"). **Sink-in decision (§2):** OGAR owns the *meaning* (PortSpec / codebook / ClassView / ActionDef / ontology); `lance-graph-contract` owns the zero-dep *wire* mirror (the parity guard, never a dep); `lance-graph-ontology` owns the OGIT registry; `lance-graph-rbac` owns grants keyed on the **shared lo-u16 concept** (render hi-u16 never gates RBAC — the CLASSID-RBAC-KEYSTONE-SPEC); `lance-graph-ogar` keeps only the `UnifiedBridge<P>` mechanism + `parity`. **medcare recast (§3):** the medcare domain dissolves into **reusable patterns** (the shared `HealthcarePort::class_id` / convergent codebook surface in OGAR) **+ domain-specific Ontology Schema enrichment** (Healthcare `0x09XX` / FMA-V3 `0x1000_0A01` / CPIC-V3 `0x1000_0E00` in OGIT) — never a bridge in the spine. **Deliverables:** D-SINK-1 ratify layering → D-SINK-2 migrate consumers off `MedcareBridge` (cross-repo, Iron Rule 5) → D-SINK-3 delete the 6 aliases (scope-lock tests ported first) → D-SINK-4 reconcile the two `WoaBridge` identities → D-SINK-5 sink the medcare ontology (the cross-repo codebook-mint arc, `ISS-OGAR-GENETICS-MIRROR-PENDING`). **Gated:** no deletion before consumers migrate (OGAR#95); intersects the operator-gated classid realign (D-OVC) + Canon:Custom. Extends CONSUMER-BRIDGE-DEPRECATION + ogar-vocab-contract-codebook-migration-v1; does not supersede them. Doc-only. PROPOSED.

## 2026-06-25 — soa-value-tenant-migration v2 SEQUENCING (operator-locked; identity→V3, then V3-tenants)

Plan: `.claude/plans/soa-value-tenant-migration-v2.md`. **Operator-locked ordering** for the migration the v1 BRIEF opened + the v1-HARVEST inventoried: **ONE migration, TWO ordered phases — Phase 1 identity→V3 (key-side), Phase 2 V3-shaped value tenants (value-side).** Identity-first is **forced, not chosen**: OGAR #128's envelope parser resolves `tail_variant` (key shape) UPSTREAM of `value_schema` (tenant shape), so the tenants cannot be shaped to a V3 geometry the key does not yet express (the key is the coordinate system; tenants are read *through* it; the Phase-2 `helix-place‖CAM-PQ` facet is a *reflection* of the V3 part_of/is_a key). **Phase 1** = OGAR-registry + envelope-parser wiring: a leading-`1` generation marker in the HIGH (custom) u16 → V3 `tail_variant`, canon `0xDDCC` low-u16 preserved (OSINT `0x0000_0700 → 0x1000_0700`; the earlier `0x1007` low-half form is **rejected** — it corrupts the domain byte, Codex-P1), **coexist-by-classid** (legacy zero-prefix classids keep their current tail — **V1** default or **V2** `new_v2`/`guid-v2-tail`-minted; RESERVE-DON'T-RECLAIM ⇒ zero V1/V2-corpus re-mint, layout-preserving), grade `[H]` gate **F-update**. **Phase 2** = the harvest (contained facet + 8 KEEP + 2 DEFER, F-1/F-code; the §5 body still gated on the two 5+3 panels). **Payoffs:** identity-first migrates the one shared `entity_type≡class_id` anchor to V3 *before* the A↔B reconciliation (Phase 2 reconciles in V3 coords, no redo), and dissolves the harvest's scope question (harvest = the Phase-2 input). **Watch:** Phase 1's substance IS the OGAR casing-miss gap (harvest §6.1) — the corrective `/home/user/{OGAR,MedCare-rs}` sweep gates Phase-1 start, not optional polish. Doc-only. On `claude/serene-mayer-1a09he` (rides with the harvest to main).

## 2026-06-25 — soa-value-tenant-migration-v1 HARVEST (Phase-1 deliverable; supersedes the BRIEF's §5/§8.1 framing)

Plan: `.claude/plans/soa-value-tenant-migration-v1-harvest.md` (the filled §4 inventory). **Phase-1 of the 2026-06-24 BRIEF (below) is DONE.** **Correction (supersedes the BRIEF entry's "§5 migration body … additive `ValueSchema::Homogeneous`+`FacetCascade`" line, per the Codex-P2 reframe on #610):** the migration mints **NO `ValueSchema` enum variant** — the homogeneous facet is a `classid → ClassView` *reading* over an existing preset (`Full`/`Compressed`), enum + 16/16/480 layout untouched, no `ENVELOPE_LAYOUT_VERSION` bump (#496 §0 / #500 no-new-variant guardrail). **Harvest result:** the slab does NOT homogenize (8 KEEP + 2 DEFER — Qualia i4-16D and the future thinking-style i4-32D parked for substrate validation — + 1 homogenize-to-facet; the honest §8.5 outcome); the closure is the **operator's ONE contained 16 B facet** `facet_classid(4) | helix-place(6) | cam-pq(6)` (identity⊥search⊥schema; the **6 B canonical CAM-PQ**, NOT the 16 B turbovec residue). Plus **Finding A:** the canonical slab and the parallel `MailboxSoA` are two disjoint worlds (only `entity_type≡class_id` shared; 6/10 tenants producer-less) — reconciling them is the real near-term migration. **Next:** corrective `/home/user/{OGAR,MedCare-rs}` sweep (casing-miss gap), then the two independent 5+3 panels (§6). Doc-only. On `claude/serene-mayer-1a09he`.

## 2026-06-24 — soa-value-tenant-migration-v1 (BRIEF; harvest-pending)

Plan: `.claude/plans/soa-value-tenant-migration-v1.md`. NOT the migration —
the orientation + **harvest brief** + **5+3 sign-off protocol** that produces it.
4 sessions / 3 phases: P0 (this brief) → P1 (**1 harvest session** returns the
inventory: per-tenant name / def_site / offset-width / axis / codec / producers /
consumers / migration_class / layout-preserving? / conflation_risk / gate /
board_status, + an honest completeness note) → P2 (**2 independent 5+3 sessions**
sign off, convergence=signal). §2 names WHERE to read (canonical_node.rs ground
truth → contract SoA columns + SoaEnvelope/#477 → cascade_key/place_buffer/
INERTIA_SLOT prototypes → producers AND consumers incl. BBB pullers + q2 new_v2
blocker → LATEST_STATE Contract Inventory) under the **read-not-grep** discipline
(grep locates, full Read comprehends; pointers are leads, not facts). §3 = the
per-tenant gates (layout-preserving vs canon-level bump; I-LEGACY-API-FEATURE-GATED
+ field-isolation matrix; the conflation trap incl. scalars-aren't-hierarchical→PQ
gated on F-1; iron rules; no hot-path serialization; producers⊥consumers). §5
migration body left a SKELETON (additive `ValueSchema::Homogeneous`+`FacetCascade`
first → homogenize part_of:is_a tenants → PQ-code scalars after F-1 → KEEP the
irreducibly-heterogeneous = the honest §8.5 homogeneity-non-closure outcome). §6
5+3 = savants truth-architect/iron-rule-savant/dto-soa-savant/baton-handoff-auditor/
container-architect + reviewers brutally-honest-tester/overclaim-auditor/firewall-warden.
Doc-only. Rides PR on jirak. Cross-ref: substrate-unification-thesis §8.

## 2026-06-23 — integration-actionhandler-rbac-orchestration-v1 (PLAN; shipped)

Plan: `.claude/plans/integration-actionhandler-rbac-orchestration-v1.md`. The
ActionHandler⟷RBAC⟷orchestration spine, 5+3-hardened then built one-Sonnet-agent-
per-file (commented drafts → Opus uncomment+reconcile+central compile). Six files:
F1 `contract::rbac` §4 trait (`roles_reaching`/`row_scope`/`field_mask` defaults +
`ScopeSpec`), F2 `rbac::authorize_scoped`+`ScopedDecision` (§5 two-stage), F3
`ActionInvocation::commit_via` (ClassRbac convergence of the inline gate), F4
`lance-graph-ogar::OgarRbac<S: GrantSource>` (Q5 as a local newtype — orphan-safe +
§6 evaporation seam), F5 `graph-flow-kanban::run_cycle` (end-to-end spine), F6
`graph-flow-action::dispatch_via` (executor-side convergence). DEFERRED (OGAR repo):
MARS class mint + `gen_statem→ActionDef` lift (the three `ogar-from-elixir` todo!()s).
contract 735 / rbac 23 / ogar 3 / kanban 12 / action 11 green; clippy+fmt clean.

## 2026-06-21 — capstone-out-leg-wiring-v1 (PLAN)

Plan: `.claude/plans/capstone-out-leg-wiring-v1.md`. The file-level execution
spec for the four OUT-leg seams the Wave-0 census (codex-corrected to 1/7 wired)
found unconsumed: **S2** (owner-side MUL→phase via a new `MailboxSoaView::qualia()`
+ shader-driver loop), **S3** (callcenter `LanceVersionScheduler` over
`Dataset::versions()` replacing the synthetic tick), **S4** (a `Kanban` arm in a
consumer-crate `OrchestrationBridge` impl — Decision B preserved, no `UnifiedStep`
field), **run-NaN** (instrument `symbiont::kanban_loop::run_to_absorbing`). Cross-
cutting blockers named: the disk ceiling (consumer crates pull lance+datafusion
≈14–18 GB) and `symbiont` ownership (cognitive-compilation session active). Each
seam is independently shippable; the gate is resources/coordination, not design.

## 2026-06-21 — cognitive-compilation-v1 (PROPOSED; scaffold landed)

Plan: `.claude/plans/cognitive-compilation-v1.md`. "LLM = teacher/compiler/critic;
Lance-Graph = reflex runtime." The LLM solves a task once, the run is traced,
the trace is **compiled into an Elixir-shaped template**, replayed for
equivalence, reviewed, and promoted — after which matching tasks run
deterministically with **no LLM in the hot path** (§18). **Operator scope
correction (2026-06-21):** the ONLY new idea is the Elixir-shaped template;
ractor / surrealdb-kv-lance / Rubicon-kanbanview / thinking-styles / JITson /
i4-32D all already exist and are untouched. This PR lands four standalone
zero-dep excluded crates in lance-graph — `elixir-template` (the gap: parser +
representation + `source_ranking_v1` slice), `template-runtime` (deterministic
OGAR-action dispatch), `template-equivalence` (Exact/RankOrder real, Semantic
deferred), `cognitive-compiler` (trace→template surface) — plus, additively in
siblings: rig (`rig-surrealdb` pointed at our kv-lance fork) and rs-graph-llm
(one isolated, cherry-pickable graph-flow Task). 17 tests green, clippy clean.
index/review/promoter/ledger/rubicon/rig-adapter/fence = existing homes or DEFERRED.

---

## 2026-06-20 — capstone-cognitive-loop-wiring-nan-census-v1 (PROPOSED)

The measurement companion to the kanban×Rubicon tenant arc. **A measurement plan,
not a build plan** — converts the operator's "99% present / 28% wiring gaps / 72%
NaN" into THREE orthogonal measured quantities (piece-presence% / seam-wiring% /
run-NaN%) over the phase-aligned cognitive loop. 7 seams (S1 kanban tenant … S7
SoA self-NaN-census = "Orchestration meta-awareness"), each a CONJECTURE until its
probe runs green. Wave 0 = measure the baseline on shipped code (the honest number
behind 72% NaN). Plan: `.claude/plans/capstone-cognitive-loop-wiring-nan-census-v1.md`.

## 2026-06-20 — ogar-vocab ⇄ contract codebook migration (PROPOSED; surfaces a canon conflict)

Plan: `.claude/plans/ogar-vocab-contract-codebook-migration-v1.md`. Closes the ontology→contract seam: OGAR `ogar-vocab` already defines the class-identity codebook (`CODEBOOK` domain-encoded `0xDDCC`, `ConceptDomain`, `source_domain_concept`, `canonical_concept_id`, `LabelDTO`) and its own doc says `LabelDTO` "long-term belongs in lance-graph-contract … codebook ids and the NodeGuid.classid u16 low half are wire-compatible." **Conflict surfaced:** merged `CLASSID_OSINT=0x0007` routes to OGAR's *Reserved* domain (OSINT is `0x07XX`), and `CLASSID_FMA=0x0008` sits in OGAR's OCR block (FMA/anatomy ≈ Health `0x09XX`). Target: contract hosts the codebook/`ConceptDomain`/`LabelDTO`, classids follow `0xDDCC` (mint project `0x01XX` + ERP `0x02XX`; realign OSINT→`0x0700`, FMA→Health). D-OVC-1..4. **Gated on operator sign-off (canon realign of merged OSINT/FMA + the OGAR↔contract dependency direction) — see plan §5.** Per-family codebook (D-GV2-2) is the finer scope of the same idea. Cross-ref ISSUES `ISS-CLASSID-OGAR-DRIFT`.

---

## 2026-06-20 — guid-v2-tail + per-family codebook scoping (PROPOSED, operator what-if)

Plan: `.claude/plans/guid-v2-tail-per-family-codebook-v1.md`. Repartition the 48-bit basin tail `family(u24)|identity(u24)` → `leaf(u16)|family(u16)|identity(u16)` (whole key = uniform 8×u16 tiers), and scope **codebooks per family** (`family → Codebook`, the finer sibling of `classid → ClassView`; 12 in-family edge slots = 1-byte index into own family codebook, 4 out-of-family = `(family,index)`). Dissolves the aiwar "60 noisy families" at the root (per-family ≤256 vocabularies), kills the awkward `u24`, makes family-adapter resolution exact, and gives the 3-tier subclass codebook a native home. **Blast radius measured: CONTAINED in lance-graph** (q2/smb-office-rs/medcare-rs = 0; routing prefix `from_guid_prefix`/`mailbox_scan` is tail-agnostic; ~3 layout files + ~35 mostly-test `NodeGuid::new` call sites). **PROPOSED — gated on operator sign-off (canon version bump) + two numbers:** ≤65 536 identities per `(leaf,family)` bucket, ≤256 codebook entries per family before split. Ships feature-gated `guid-v2-tail` (default OFF) per `I-LEGACY-API-FEATURE-GATED` (field-isolation matrix + version gate). D-GV2-1..5.

---

## 2026-06-20 — unified-soa-rubikon-integration (ONE SoA: planner + kanban + SurrealQL + thinking-styles↔Rubikon)

Plan: `.claude/plans/unified-soa-rubikon-integration-v1.md`. The capstone after the golden image: the 16k-board SoA (`NodeRow` key16|edges16|value480) becomes ONE struct-of-arrays the **planner**, **kanban** lifecycle, **SurrealQL membrane**, and **thinking styles** all consume — landing in `lance-graph-planner` + `lance-graph-contract`, consuming Ontology + OGAR inheritance, with **ractor as the dummy ownership guarantee** (no messages/tokio). **SHIPPED foundation (verified file:line):** D0–D3 + NaN-projection + the synchronous writer-fires-kanban loop (D2). **PROPOSED (named targets located):** the four planner superpowers over the one SoA — (1) tenant→fingerprint meta-query (standing wave), (2) `temporal` implicit Markov chaining, (3) project any tenant (witness/CausalEdge64), (4) key-only 32-byte (GUID+EdgeBlock) neo4j render, zero value-decode; the Rubikon/Heckhausen + Libet −550..−200 ms mapping (−200 ms veto on `Planning→Prune`); OGAR class DO/THINK thinking-style selection via i4-32D fingerprint CAM + implicit sparse adjacency; JITson + lance-graph-callcenter outer boundary/SLA/commit membrane. Honest: §1 shipped, §2–§5 not yet running.

---

## 2026-06-20 — symbiont-battle-test-plan (substrate → SoA migration → cognition → scale; probes A1–E3)

Plan: `crates/symbiont/BATTLE_TEST_PLAN.md`. Companion to `crates/symbiont/INTEGRATION_PLAN.md` (PR #555, merged). Sequencing: Phase A substrate probes run NOW (SoA-independent baseline); Phase B is the singleton-BindSpace→SoA migration with B2 bit-parity as the gate; Phases C/D/E (cognition / five-crate runtime edges / scale) run on the SoA. **Green so far:** D1 Grid→NodeRow bridge (first runtime edge); A1 finite-closure partial (`bridge.rs` + perturbation-sim). **North star:** E1 Spain-grid acceptance gate (N real nodes on the SoA, NaN-free). Status on STATUS_BOARD `symbiont-golden-image-harness`.

---

## 2026-06-19 — ogar-ar-shape-endgame-v1 (the ontology compiler — curators teach, OGAR metabolizes, AST/ARM/DLL routes, ractor-Lance-SurrealDB-callcenter execute)

**Status:** DOCTRINE-RATIFIED + PLAN-RATIFIED-with-required-remediations (5+3 council 2026-06-19 in plan §11). **Doctrine file:** `docs/OGAR_AR_SHAPE_ENDGAME.md` (operator-ratified, untouched by council). **Plan file:** `.claude/plans/ogar-ar-shape-endgame-v1.md` (5 Inc gates F1-F5 + Inc 3 SPLIT into 3a+3b + Inc 4 WEAKEN-or-DEFER + Inc 5 SPLIT into F5-smoke + F5-real). **PR:** #546. **Epiphany anchor:** `E-OGAR-AR-SHAPE-ENDGAME` (TOP of EPIPHANIES.md, dated 2026-06-19).
**Council verdict (2026-06-19):** Architecturally sound; implementation specs ship with 2 P0 type-collisions + 1 P0 zero-dep breach + 1 BLOCKED gate (F4) + 1 fundamental design gap (F5 stubs-validating-stubs) — all remediable. Required remediations folded into plan §11.1: rename `Verdict` → `ThinkVerdict` (avoid `mul::GateDecision` collision); `ActionState` non_exhaustive + drop Copy/repr(u8); rename `OrchestrationBridge::route` overload to `route_ogar` + default impl; drop `Executor::ExternalHttp(Url)` (P0 zero-dep) + `Executor::Dll(CapabilityId)` (AP6 phantom); move `Executor::OdooAdapter`/`RailsAdapter` to callcenter trait (membrane integrity); split Inc 3 into 3a (contract) + 3b (planner stubs); WEAKEN F4 OR DEFER until E-AR-PROJECTION-CORRECTION-1 Phase 1 lands Odoo arms; split F5 into F5-smoke (stubs, lands now) + F5-real (one real executor pair, gates doctrine §10 promotion).
**The spine (one line):** _Curators teach. OGAR compiles. LanceGraph thinks. SurrealAST + Kanban orchestrate. Adapters obey._
**The litmus failure name:** _"the curator wearing the crown"_ — same `OgarAst::Do(…)` MUST execute semantically identically across NativeLance / SurrealAST / Odoo adapter / Rails adapter; one backend leaking its syntax into the semantic result IS the bug.
**Reframing that closes the arc.** The deliverable was never an Odoo SurrealQL DDL emitter. It is an ontology compiler. Rails / Odoo / WoA / SAP are curators (fossils in the cliff-face), not foundations. OGAR Core (`lance-graph-ontology`) holds inherited classes with regulatory anchors. The compiled output is a **THING / DO / THINK** triad + an **AST / ARM / DLL** trichotomy that any backend (Lance native / SurrealQL / Odoo adapter / Rails adapter / SAP RFC / human Kanban / DLL) can execute. _Flat triples = corpse scan. OGAR classes = living anatomy._
- **§1-§2 doctrine:** flat triples rejected as endgame (kept as harvest substrate); curators teach by example, promoted into Core only when ≥2 independent curators surface a primitive under different syntactic forms.
- **§3-§4 ontology shape:** classes inherit (Invoice <: LegalDocument <: EconomicCommitment <: SocialObject); each has identity / state-schema (THING) / actions (DO) / **policies (THINK — new typed `ClassView` slot, CONJECTURE)** / regulatory anchor / adapter targets / parent chain. THING is read; DO writes (gated); THINK never writes.
- **§5-§6 grammar:** `OgarAst` (Thing / Slot / Relation / Do / Transition / Think / Verdict / Constraint / AdapterCall) is the portable inter-lingua; `ArmDecision` picks Executor (NativeLance / SurrealQl / OdooAdapter / RailsAdapter / HumanKanban / ExternalHttp / Dll). DLL = dynamically loaded backend capability.
- **§7 ownership (corrected same-session):** ractor = COMPILE-TIME mailbox-as-owner guarantee (NOT runtime mutation authority — UB becomes a compile error per canonical §9 E-CE64-MB-4); LanceGraph = THE THINKING (MailboxSoA + compute_dag + cycle-aware writes — where recompute fires); SurrealAST + Kanban = THE ORCHESTRATION (decides which cycle fires when, in which Rubicon phase, with which ARM verdict — NOT the thinking); OGAR = meaning; contract = interface promises; callcenter = outer membrane. Common drift this corrects: "ractor runs the business logic" — conflates compile-time guarantee with runtime mutation authority.
- **§8 Rubicon Kanban loop:** Planning → Cognitive Work (THINK) → Evaluation (Rubicon cross?) → Commit (DO via gate). Failures → Human Kanban cards.
- **§9 callcenter:** the outer membrane — routes ARM decisions out; holds adapter registry + DLL capability table + human-task queue + tool-call surface. NOT business logic.
- **§10 worked example:** Invoice + PostInvoice across all five layers in one operation (THING schema → DO action → THINK policies → AST → ARM verdict → execution path).
- **§12 CONJECTURE/FINDING ledger:** §1-§2 + §7 + §9 FINDING; §3 + §4 mixed (trichotomy FINDING, THINK-slot CONJECTURE); §5 + §6 + §10 CONJECTURE (named, not yet shipped — probes: same `OgarAst::Do(PostInvoice)` must execute SEMANTICALLY identically on Lance + SurrealQL + Odoo adapter).
**Bounds:** the 5+3 council verdict on **typed AST placement** (Phase 1 Option A nexgen RFC + Phase 2 Option D surrealdb-fork C16b/C16c per `E-AR-PROJECTION-CORRECTION-1`) STANDS — it concerns the SurrealQL adapter target, which is ONE leg of the ARM layer, not the ontology. This doctrine is upstream of the placement question.
**Repos:** lance-graph (doctrine home + OGAR Core). Bounds nexgen (curator role) / odoo extractor (curator role) / woa-rs (curator role) / smb-office-rs (curator role) / surrealdb fork (adapter target) / future SAP (curator role).
**Branch:** `claude/hydrate-dolce-dul-owl-Ce9Oa`.

---

## 2026-06-18 — cypher-kanban-ast-unification-v1 (Cypher IS the kanban-board AST; the GUID-keyed substrate IS the graph; four subsystems → one AST)

**Status:** PLAN (pre-5+3-council). **Plan file:** `.claude/plans/cypher-kanban-ast-unification-v1.md`. Grounded by `E-GUID-IS-THE-GRAPH` + `E-CYPHER-IS-THE-KANBAN-AST`; odoo ontology-traversal-through-SurrealQL-AST = existence proof.
**Thesis:** a kanban board is a graph (card=GUID node, column/phase=state, move=edge rewrite, dep=edge, WIP=count guard, `can_transition_to`=schema), so Cypher is its AST; the planner already shares ONE IR across Cypher/Gremlin/SPARQL/GQL front-ends + SurrealQL adapter/egress + thinking-styles/MUL + kanban phases — one AST seen from four sides.
- **Inc 0:** `Backend::MailboxSoa` router variant — key→row via `from_guid_prefix`/`local_key`, edge = `EdgeBlock`-slot deref; `MATCH (n:Label)` = classid prefix-route, `(a)-[r]->(b)` = slot-deref, zero-value-decode. **Inc 1:** Cypher→SurrealQL lowering behind `lite-unified` (#540, default-OFF). **Inc 2:** kanban-board-as-Cypher over the GUID substrate. **Inc 3:** q2 consumer (domain classid+edge schema; consumes lance-graph, never substitutes).
- **Gates:** F1 backend parity vs DataFusion · F2 zero-value-decode 1-hop · F3 illegal-move rejected at plan time · F4 `lite-unified`-OFF byte-identical · F5 no new layer.
**Scope line:** "Cypher is the AST" = surface lowering to the shared IR/SurrealQL AST, NOT the nom parser emitting SurrealQL today. datafusion NOT deprecated. **Repos:** lance-graph (router + planner) + q2 (consumer). Branch `claude/q2-substrate-grounding`.

---

## 2026-06-18 — probe-excel-compute-dag-v1 (land ClassView::compute_dag on the 2-axis grid; the NNUE-incremental existence proof)

**Status:** CONJECTURE / probe scope. **Plan file:** `.claude/plans/probe-excel-compute-dag-v1.md`. Grounded by `E-CHESS-TENSOR-PROVEN` + `E-EXCEL-SHADER-PROJECTION` + `E-OGAR-ROUTER-ENCODER`.
**Owns:** the named first proof for the one Core gap `ClassView::compute_dag` — a spreadsheet (≡ Stockfish-NNUE's incremental eval) projected onto the shader: cells=SoA rows (2-axis (row,col)), formulas=`ActionDef`+`depends_on`, edit→topological recompute gated per-cell by the cycle-aware `write_row`.
- **Inc 0:** `ClassView::compute_dag(classid)` — per-class topological recompute manifest from `depends_on`+`emitted_by`; registry-build rejects cycles; layout-preserving default-method (mirrors `value_schema`). **Inc 1:** minimal sheet harness (cells/formulas/tenants). **Inc 2:** topological recompute on edit, each a `write_row(cycle)`. **Inc 3:** success = cycle-stamped dirty-propagation in topological order + loop-rejected-at-build + Cognitive∩Compressed disjoint + incremental≡full-recompute parity (the NNUE invariant).
- **Why first:** lands the gap for EVERY computed-field AR consumer at once (odoo @api.depends/medcare/woa/q2 all reduce to a sheet); 2-axis dodges the 3D-Hilbert + bit-partition open questions.
**Scope line:** recompute STRUCTURE transfers; per-cell formula semantics are general compute via DO arm/UnifiedStep, not the WHT field. Independent of lite-unified / surreal-kv-lance / the 3D-spatial thread.
**Repos:** lance-graph (contract `ClassView` extension). Branch `claude/particle-wave-click-epiphany`.

---

## 2026-06-18 — lite-unified-surrealql-lance-v1 (one store + one query surface, feature-gated; CONJECTURE, test-don't-commit)

**Status:** CONJECTURE / design — feature-gated test path, NOT a default-build change. **Plan file:** `.claude/plans/lite-unified-surrealql-lance-v1.md`.
**Owns:** the "lite unified" bet — collapse the two query engines (datafusion + SurrealQL) + two stores (lance + rocksdb) to **ONE store (lance-KV) + ONE primary query surface (SurrealQL/AR-API)**, datafusion feature-gated (`datafusion-analytical`), rocksdb dropped; the DO-arm `ExecTarget::SurrealQl` becomes the primary exec path.
- **Win** (graph/AR/CRUD/cognitive/vector): Cypher→SurrealQL is a better lowering than Cypher→datafusion-SQL (surreal is natively graph); drops the rocksdb C++ build + makes datafusion optional. **Downgrade** (heavy analytical SQL): datafusion's strength → kept feature-gated, not deleted.
- **Falsifier (truth-architect):** lance-graph `datafusion_planner` test queries → can SurrealQL express each? Covered → drop datafusion for that path; gaps → keep `datafusion-analytical`. Measure footprint (proxy: lance-graph ≈889 crates, surreal-all ≈1148, SurrealQL-engine marginal ~260, rocksdb separate C++).
- **Blockers (OQ-LU-1/2/3):** surreal kv-lance not yet feature-wired (`surrealdb/core/src/kvs/lance/` module implemented, no `kv-lance` feature); polyglot→SurrealQL lowering doesn't exist (today polyglot→datafusion); SPARQL/Gremlin lowering cleanliness unknown.
**Gate before any promotion:** convergence + cross-domain (mechanism-vs-rhyme) + truth-architect (query-shape coverage). Do NOT touch the default build until green.
**Repos:** lance-graph (+ surrealdb fork for kv-lance). Surfaced from the footprint discussion (drop datafusion+rocksdb) on branch `claude/soa-write-deinterlace-inc2`.

---

## 2026-06-18 — mailbox-belief-update-and-substrate-test-v1 ("what did I learn" = NARS-revision delta + two-axis test; 5+3-ratified; slots S2.5b)

**Status:** CONJECTURE / design — 5+3 COMPLETE. **Plan file:** `.claude/plans/mailbox-belief-update-and-substrate-test-v1.md`. Parent: `bindspace-singleton-to-mailbox-soa-v1` §11 + `E-SOA-CYCLE-OWNERSHIP`.
**Owns:** the per-item belief-update ("this thought made me smarter") + the two-axis substrate test.
- **Belief-update = NARS-revision delta, DERIVED** (not stored). Single-step = `belief_delta(row)` read method on `MailboxSoaView`, ZERO new column (`(f,c)` off `CausalEdge64` + `qualia` diff). Multi-cycle arc = the queued `D-MBX-A3` witness column (not free). Emit at Commit, not every consume (witness arc IS the revision log — parent §11.2).
- **Must NOT be lossy net Δ⟨f,c⟩** (contradiction-cartographer P0): carry signed residual `(Δw⁺,Δw⁻)` (reuse `support`/`dissonance`) + regime tag (Revision vs contradiction-commit) + qualia delta. Accumulates into a per-mailbox **competence self-model** (creative-explorer 2nd-order).
- **Two-axis test:** Axis-1 THROUGHPUT "16M sudoku in 3.4 min" (exact-oracle constraint workload; certifies speed+correctness, **NOT Weyl/spectral** — that's [S] RHYME, dropped); Axis-2 LEARNING "thinking-style improved exponentially, ceiling x = φ-1 humility" (native integer metric; **deepeval DROPPED** = Python LLM-judge firewall breach). They compose: Sudoku = workload, learning-curve = belief-update over it. goban = secondary belief-state harness ([H] support/capture/ko; drop influence leg).
**Key decisions:** both math critics (cross-domain + theorem-checker) graded Sudoku↔edge-Weyl [S] RHYME (20-regular degenerate spectrum is opposite of φ-Weyl's degeneracy-breaking) — reframed to throughput per operator. Sequencing S2.5b (after the write contract).
**Repos:** lance-graph, branch `claude/soa-cycle-ownership-sync`. Grounded by an 8-agent 5+3 (2026-06-18).

---

## 2026-06-18 — mailbox-cycle-aware-write-contract-v1 (every SoA write carries/checks its cycle; 5+3-ratified; slots as S2.5)

**Status:** CONJECTURE / design — 5+3 council COMPLETE (LAND after plan-edit fixes, all applied). **Plan file:** `.claude/plans/mailbox-cycle-aware-write-contract-v1.md`. Child of `bindspace-singleton-to-mailbox-soa-v1` rule 1 (`E-SOA-CYCLE-OWNERSHIP`).
**Owns:** the per-cycle write-awareness contract — `write_row(row, cycle, &WriteCell) -> WriteOutcome`, `last_write_cycle: [u32;N]` (2nd stamp), `identity: u32` spawn pointer (GUID tail), wrap-aware gate, local stale handling.
- **Resolved OQs:** A→two stamps (phase-pack deferred `OQ-CSV-CYCLEPACK`); B→**no version bump** (reuse `current_cycle`/`SoaEnvelope::cycle()`; identity stays in key); C→Aware-buffer (`WriteDisposition`, not `EpistemicMode` reuse); D→infallible `WriteOutcome::{Accepted,Stale,Future}` (W4b `Arc` precedent = category error); E→**S2.5** pre-S3, own `mailbox-thoughtspace` gate.
- **P0 fixes folded:** de-interlace is ADDRESSING (GUID identity tail), NOT planner-routing — `temporal.rs` write-sink was fiction (read-only `deinterlace()`) + unreachable under the feature gate; stale handling is LOCAL (no planner dep). `BackingStoreWrite::Singleton` is cycle-blind-by-construction (gate is Mailbox-only until W7 deletes BindSpace) — else a C2-divergence sentinel-lie.
- **P1 fixes folded:** wrap-aware gate (`wrapping_sub`+half-range, else 8–40 min sweep misclassifies post-wrap stragglers); setters stay `pub`+`#[doc(hidden)]` (`pub(crate)` breaks `tests/w2_differential.rs`); `last_write_cycle`+`identity`→`reset_row`+field-isolation matrix SAME commit; no-production-blind-path guard SAME commit (I-LEGACY); `mailbox_id` not overloaded (≤0x00FF_FFFF when used as spawn pointer).
- **3 increments:** Inc1 contract floor (no bump) → Inc2 gated mutator+stamps+identity+tests → Inc3 engine_bridge consumers (post-#535). Cold TS+kanban stay Lance-native (lancedb 0.30 / lance 7).
**Key decisions:** iron-rule verdict YIELDS-WITH-AP (no violation, conditional on the two same-commit guards); brutally-honest HOLD→cleared by operator addressing direction; baton-handoff CATCH-CRITICAL (Singleton arm) folded. Not blocked by surrealdb/D-MBX-9.
**Repos:** lance-graph, branch `claude/soa-cycle-ownership-sync`. Grounded by an 8-agent 5+3 (convergence/dto-soa/trajectory/integration-lead/container-architect + brutally-honest/iron-rule/baton-handoff, 2026-06-18).

---

## 2026-06-15 — integrated-cognitive-planner-v1 (ONE Rubicon/kanban/ractor/thinking-style/AST↔Elixir planner; ~90% EXISTS, 6 additive seams + addressing + cognitive-cycle sequencer)

**Status:** RESEARCH MAP + REFERENCE DOC (capture-before-dilution; pre-expansion). **Plan file:** `.claude/plans/integrated-cognitive-planner-v1.md`.
**Owns:** the 6 integrated-planner seams + the `(hhtl-guid):path:documentid` / `ScopedReference` addressing model + the 8-step cognitive-cycle sequencer.
- 4-layer P0 architecture (FORGET LADYBUG): SurrealDB (orchestrates META AST/Elixir, never thinks/writes, projects read-view) → `lance-graph-planner::PlannerAwareness` (coordination; emits `KanbanMove(ExecTarget)`, Rubicon DAG) → **thinking-engine > P64 > cognitive-shader-driver** (the cognition: Φ StreamDto → Ψ ResonanceDto → B BusDto) → ractor (`lance-graph-supervisor`) drives `try_advance_phase` → `lance-graph-callcenter` WRITES (outer boundary). temporal-aware via Lance-version-as-of + temporal.rs deinterlace (HLC).
- **§2 the 6 seams** (file:line FOLDs): (1) planner emits no `KanbanMove` [D-MBX-A6-P3]; (2) temporal.rs unconsumed + dep-wall; (3) loop only on jolly (unmerged `463d71bd`); (4) rung inert; (5) think-delegation inverted/lab-only (NOT Ladybug); (6) plan.rs:42 write mis-framing.
- **§3 addressing:** `(hhtl-guid):path:documentid` = `NodeGuid`-prefix : value-tenant : `local_key`; `ScopedReference` = (NiblePath scope, QueryReference as-of) = TiKV-TSO snapshot-handle scoped to a key-range. ADOPT TiKV prefix-route + snapshot-handle + coprocessor-pushdown↔DependsClosure; Pinpoint entity-MID=identity + cross-doc entities=EdgeBlock + content-addressed documentid + as-of-T-first-class.
- **§4 the cognitive cycle:** fanout→consolidate→induction→synthesize→think→deduction→meta-awareness→abduction mapped onto Rubicon phases; a `CognitiveCycle` sequencer (method on the integrated Planner) is the only new code — closes seams #1/#2/#4/#5.
- **§5 probes:** P-DEDUP-ASOF, P-TICKET-SNAPSHOT, P-SCOPE-CLASSIFY, P-RUNG-VARIES (exists), P-CYCLE-SPIRAL.
**Key decisions:** the integrated planner ~90% EXISTS across #437–#492 + unmerged `jolly-cori-clnf9`; remaining work is additive seams, NOT a new build. This doc is THE reference target for the 5-savant expansion + 3-brutal-hardening sweep (agents MUST cite by file:line; un-grounded claims = hypotheses). Rides #496 with #495's `ValueSchema`/`EdgeCodecFlavor`.
**Repos:** lance-graph, branch `claude/wonderful-hawking-lodtql`. Grounded by a 5-agent integrated-planner research sweep + a 3-agent Pinpoint/TiKV/addressing sweep (2026-06-15).

---

## 2026-06-14 — entropy-ladder-spo-rung-v1 (Staunen↔Wisdom entropy coordinate unifies SPO rungs + NARS reliability + edge-codec; R1 shipped, R2–R6 roadmap)

**Status:** PLATEAU — R1 (foundation) SHIPPED; R2–R6 planned (probe-gated where marked). **Plan file:** `.claude/plans/entropy-ladder-spo-rung-v1.md`.
**Owns:** 7 deliverables D-EL-1..6 + D-EL-COCA.
- D-EL-1: entropy-ladder foundation — `ndarray::hpc::{reliability, edge_codec, entropy_ladder}` + `EdgeCodecFlavor` selector + bgz17 OOB fix (SHIPPED; ρ=−0.78 reliability proxy; ICC/Pearson/Cronbach/Spearman; edge-codec fidelity table)
- D-EL-2: `entropy_class` → CausalEdge64 spare bits [63:61] (version-gated, field-isolation tests) — next
- D-EL-3: CAM-PQ AMX centroid assignment (assignment-as-GEMM + 2×2/4×4 tiled grid) — queued
- D-EL-4: HHTL+helix basin attraction (probe-gated, +15% recall vs HHTL-alone)
- D-EL-5: Markov SPO rung-ladder → episodic context/basins/supporting edges (probe-gated)
- D-EL-6: energy axis / particle↔wave (gated on Mailbox-SoA map)
- D-EL-COCA: superposition 2/3 pruning (needs cluster-identity layer; I-VSA-IDENTITIES design-gate)
**Key decisions:** read the 3×palette256 SPO already in CausalEdge64 (NO re-quant); Pearl 2³ mask = the 8 SPO iterations; flavors/classes are interpretation not layout (no NODE_ROW_STRIDE / no ENVELOPE_LAYOUT_VERSION bump); COCA pruning must bundle identities not PQ codes (I-VSA-IDENTITIES).
**Repos:** ndarray (`d3b608f`, `83be7c3`) + lance-graph (`6d48ced`, `920671d`), branch `claude/wonderful-hawking-lodtql`. PRs: this plateau pair.

---

## 2026-06-09 — polyglot-container-query-membrane-v1 (Node Container answers Cypher + SurrealQL AST + DataFusion UDF over one HHTL address space; mailbox = a normal cold path)

**Status:** RESEARCH MAP + PLAN. Grounded by two parallel sweeps (lance-graph + surrealdb fork) with main-thread spot-verification; one agent claim caught false (SoaEnvelope has ZERO real impls — identity N3 stands live). **Plan file:** `.claude/plans/polyglot-container-query-membrane-v1.md`.
**Owns:** 6 deliverables D-PG-1..6.
- D-PG-1: `addr64 = path << 4·(16−depth)` codec + order-preservation property test (subtree ⇔ contiguous range ⇔ `is_ancestor_of`) — the falsifiable first brick
- D-PG-2: `SoaEnvelope` impl for `MailboxSoA<N>` (= identity-plan N3) + LE parity test
- D-PG-3: read-only mailbox `Transactable` adapter (get/keys/keysr/scan/scanr over phase-pinned snapshot) + hot==cold differential test
- D-PG-4: `SurrealqlParse` strategy → ArenaIR (frontend #5, same slot as sparql_parse)
- D-PG-5: DDL ⇄ registry bridge (DEFINE TABLE/FIELD ⇄ dedup-by-URI mint + MappingRow/FieldMask; C16b builders as exchange format)
- D-PG-6 (optional): `surreal_container` unblock → Rubicon kanban VIEW over leading LanceDB (ruling-compliant; off critical path)
**Key findings:** surrealdb fork keys are storekey-encoded (order-preserving, arrays included) and record-ranges lower to native KV byte-range scans (`stream_keys_vals`, pipeline.rs:223); kv-lance is FULLY implemented in-tree (18/19 Transactable methods + MVCC/timeline) — `surreal_container` BLOCKED(C/D) is stale; the fork's typed `surrealdb-ast` crate + C16b DDL builders (`new_for_ddl` → `ToSql`, database-free) are the AST-adapter surface.
**Ruling respected:** LanceDB leads; SurrealDB is a view/dialect (handover 2026-05-28 §2, E-RUBICON-RACTOR).
**Companion plans:** `identity-architecture-exists-vs-needs-v1` (addresses), `bindspace-singleton-to-mailbox-soa-v1` (mailbox, #418).

---

## 2026-06-07 — singleton-to-snapshot-nudge-v1 (workspace-wide audit: every shared-mutable singleton → per-owner MailboxSoA + Arc-swap COW snapshot; read-only codebooks explicitly left as-is)

**Status:** PROPOSAL. Design-spec + audit only, no code beyond the AttentionMatrix correctness fix. **Plan file:** `.claude/plans/singleton-to-snapshot-nudge-v1.md`.
**Owns:** 7 deliverables D-SNGL-1..7.
- D-SNGL-1: workspace-wide singleton census (codebook vs shared-mutable classification)
- D-SNGL-2: classification gate — the mechanical "mutated-after-init?" decision procedure
- D-SNGL-3: `AttentionMatrix.gestalt` correctness (TD-UNBUNDLE-FROM-1) → raw-sum+count or rebuild-on-read
- D-SNGL-4: `ndarray/crates/burn` ATTENTION_CACHE / LINEAR_CACHE audit (JIT-kernel cache = keep; runtime belief = nudge)
- D-SNGL-5: `SnapshotProvider` adoption checklist per nudged crate (reuses cycle-coherent-soa-snapshot-v1 trait)
- D-SNGL-6: no-cross-cycle-lag falsification per nudged crate (reuses D-SOA-SNAP-5 test shape)
- D-SNGL-7: board hygiene + candidate epiphany E-SINGLETON-IS-CODEBOOK-OR-SOA
**Key distinction:** read-only `LazyLock` codebooks (role keys, UDFs, simd_caps) are NOT targets — only shared-mutable runtime state is. The test is mechanical: mutated-after-init → nudge; never-mutated → codebook, keep.
**Companion plans:** `bindspace-singleton-to-mailbox-soa-v1` (BindSpace singleton dissolution — referenced, not duplicated), `cycle-coherent-soa-snapshot-v1` (the snapshot mechanism reused here).
**Anchored epiphanies:** E-MAILBOX-IS-BINDSPACE, E-BATON-1, E-DEINTERLACE-TWO-SCALES. **Anchored debt:** TD-UNBUNDLE-FROM-1.

---

## 2026-06-06 — cycle-coherent-soa-snapshot-v1 (Arc-swap COW at column granularity; byte-scale deinterlace; no-cross-cycle-lag guarantee)

**Status:** QUEUED. Design-spec only, no code. **Plan file:** `.claude/plans/cycle-coherent-soa-snapshot-v1.md`.
**Owns:** 6 deliverables D-SOA-SNAP-1..6.
- D-SOA-SNAP-1: `MailboxSoaSnapshot` type in lance-graph-contract
- D-SOA-SNAP-2: `SnapshotProvider` trait in lance-graph-contract
- D-SOA-SNAP-3: Arc-swap write path in `MailboxSoa::advance_phase`
- D-SOA-SNAP-4: `snapshot()` impl on `MailboxSoa`
- D-SOA-SNAP-5: No-cross-cycle-lag falsification test (writer thread + 8 reader threads)
- D-SOA-SNAP-6: Wire `snapshot.cycle` into `QueryReference` (close row-scale / byte-scale clock loop)
**Epiphany:** E-DEINTERLACE-TWO-SCALES (prepended 2026-06-06).
**Companion:** PR #468 (`temporal.rs`, row-scale, SHIPPED); PR #477 (`soa_envelope.rs`, IN REVIEW).
**Boundary:** ndarray stays layout-only (`MultiLaneColumn`); Arc-swap policy in lance-graph only.

---

## 2026-06-05 — cesium-osm-substrate-v1 (OpenStreetMap as 6th source class for the 3DGS-ArcGIS-Cesium ingestion plan; OSM PBF → Arrow → Lance → SPO → cesium tileset → splat renderer; substrate-reuse with splat-native-ultrasound-v1)

**Status:** PROPOSAL. Design-spec only, no code. **Plan file:** `.claude/plans/cesium-osm-substrate-v1.md` (~430 LOC). **Trigger:** user feasibility question on OSM × Cesium × Gaussian-splat coupling; cross-session coordination with OGAR.
**Owns:** 7 deliverables D-OSM-1..7. ndarray D-OSM-1 (cesium stub), D-OSM-4 (SIMD `batched_sample_height`), D-OSM-6 (`cesium-3dtiles-writer` — the genuine Rust gap, no existing crate produces b3dm/i3dm/cmpt); lance-graph D-OSM-2 (osmpbf → Arrow → Lance), D-OSM-7 (Nominatim sidecar; optional); lance-graph-ontology D-OSM-3 (OSM tag → SPO triple lift; **OGAR-crossing contract**); new `crates/splat-fit-geo` or `splat-fit` `geo` feature D-OSM-5 (OSM footprint × DEM → extruded Gaussian3D).
**OGAR coordination (locked 2026-06-05):** Q1 ruling = Tag-as-Class (c) end-state with `tags: List<Struct<key,value>>` Arrow column (b) as v1 fallback. Q2 ruling = Cesium TMS quadkey NiblePath `osm/qk:<level>/<x>/<y>/<type>/<id>`. Q3 ruling = OSM-XYZ → TMS Y-flip at ingest boundary (per `I-LEGACY-API-FEATURE-GATED`). OGAR-side docs PR (`DOMAIN-INSTANCES.md §2.6` + `RDF-OWL-ALIGNMENT.md §10 Phase 2c`) queued behind this PR to cite D-OSM-* by ID.
**Anchored:** E-SOA-IS-THE-ONLY (one substrate, three operations — fit/accumulate/render — shared across ultrasound + geospatial; D-SPLAT-1/2/3/12 reused verbatim in D-OSM-5/6), I-VSA-IDENTITIES (Tag identity fingerprints not content bundling), I-LEGACY-API-FEATURE-GATED (Y-axis Q3 boundary), I-NOISE-FLOOR-JIRAK (geocode significance under weak dependence).
**Companion plans:** `3DGS-ArcGIS-Cesium-ingestion-plan.md` (parent / structural; 5 source classes — this adds 6th), `splat-native-ultrasound-v1.md` (substrate-sibling; Gaussian3D carrier reuse anchor).
**5 open questions:** OQ-OSM-1 Tag canonicalization rules · OQ-OSM-2 DEM source (default: SRTM 1-arcsec) · OQ-OSM-3 writer scope (MVP: b3dm + cmpt + tileset.json; full: + i3dm/pnts/subtree) · OQ-OSM-4 ingest discipline (per-country PBF v1; planet-scale sharded) · OQ-OSM-5 coordinate-policy compliance for DEM CRS declaration.

---

## 2026-06-05 — splat-native-ultrasound-v1 (CPU-only Gaussian-splat ultrasound SaMD: probe RF/IQ → splat-fit → Mailbox<Gaussian3D> → 4-phase Rubicon kanban → FMA-atlas Σ-sandwich registration → AR rendering; the explicit customer of OGAR PR #30 §6 FMA litmus + ADR-022 firewall as SaMD Class IIa evidence base)

**Status:** PROPOSAL. Design-spec only, no code. **Plan file:** `.claude/plans/splat-native-ultrasound-v1.md` (~930 LOC, 12 sections incl. §10 per-repo work-division + interconnect map). **Trigger:** user-supplied architecture diagrams (English 6-stage + German business-facing).
**Owns:** 14 deliverables D-SPLAT-1..14 across 4 repos. ndarray D-SPLAT-2 (SIMD splat ops); lance-graph D-SPLAT-1/3/4/5/8/9 (carriers + SH palette + registration math + FMA atlas + style_recipe); new standalone `crates/splat-fit` D-SPLAT-6; `crates/splat-actors` D-SPLAT-7/13; `crates/splat-render` D-SPLAT-12; MedCare-rs D-SPLAT-10/11 (`memory.ultrasound_frame.lance` + `commit_event` audit); OGAR Phase 8 customer of #30; q2/quarto D-SPLAT-14 (SaMD documentation track Forschungstool→Studie→Class IIa).
**Anchored:** E-SOA-IS-THE-ONLY (one substrate, three operations: fit/accumulate/render), E-BATON-1 (frame baton handoff), E-RUBICON-RACTOR (Libet −550 ms 4-phase kanban), I-VSA-IDENTITIES (Gaussian class_id points to FMA URI), I-NOISE-FLOOR-JIRAK (Mahalanobis significance + ICP convergence thresholds).
**Companion docs:** `ndarray/.claude/plans/splat-native-ultrasound-simd-substrate-v1.md` (SIMD-substrate perspective), `OGAR/docs/SPLAT-NATIVE-CUSTOMER.md` (§6 FMA-litmus customer narrative), `MedCare-rs/.claude/handovers/2026-06-05-splat-native-medcare-hipaa-wire.md` (HIPAA wire perspective).
**5 open questions:** OQ-SPLAT-1 first probe SDK (default: Telemed ArtUs — RF directly, USB, lowest regulatory friction); OQ-SPLAT-2 SH degree budget (default: ℓ=3, 16 coeffs); OQ-SPLAT-3 beamformer scope (default: consume probe's BF where available, fall back DAS); OQ-SPLAT-4 AR splat egress (default: no — stays on HoloLens); OQ-SPLAT-5 plan home (resolved: lance-graph canonical + per-repo companions).

---

## 2026-06-01 — north-star-integration-v1 (the two-ViewAngle destination: business "Odoo-in-Rust × OGIT+DOLCE+GoBD" ∥ semantic cognitive-substrate §9–14; maps current→target + the 9 wiring decisions WD-1..WD-9 for the 5-dev council)

**Status:** PROPOSAL / pre-council. **Plan file:** `.claude/plans/north-star-integration-v1.md`. **North star:** `.claude/north-star/README.md` (the 2 reference diagrams, textual capture; PNG slots open). Shipped: §3 capstone + A1 rule + A2 rung (#450), A6 emission surface (branch). The council irons WD-1 (I4x32D 2-halves vs 4-view OGIT O/G/I/T) · WD-2 (OGIT resolver) · WD-3 (vart key + indexes) · WD-4 (version subscription — **no Delta Lake**: vart+Lance-native+SurrealDB-LIVE) · WD-5 (ractor + Belief/Goal BDI) · WD-6 (**Rust core vs Elixir OTP/BEAM split** — the big one) · WD-7 (Figure 4→64 moods) · WD-8 (GoBD audit) · WD-9 (DeepNSM dual-view head2head). The determinism→GoBD thesis: the firewall IS the compliance guarantee.

---


## 2026-05-31 — episodic-risc-spine-v1 (the converged episodic addressing spine: 3 lifecycle-separated structures — CAM/OGIT identity, Lance-version pseudo-radix index, CLAM ephemeral KV; EW64 episodic edges with a 4-bit inherited palette; bounded-horizon compression)

**Status:** ACTIVE — contract slices shipped (D-EW64-1, D-VIEW-1; + VersionScheduler D-MBX-9-IN, head2head D-H2H-1); core/cold CI-gated. **Plan file:** `.claude/plans/episodic-risc-spine-v1.md`. **Finding:** EPIPHANIES E-EPISODIC-CLOSURE.

---


## 2026-05-31 — odoo-classes-bitmask-render-v1 (the bounded-weekend classes.md fix: `ClassId` discriminator + per-class `FieldPositionTable` + `FieldMask(u64)` + per-class askama templates + Aerial+ shape-family discovery over the 66 OdooEntities)

**Status:** PROPOSAL / integration plan, pre-council. Design-spec only, no code. **Plan file:** `.claude/plans/odoo-classes-bitmask-render-v1.md`. **Anchored spec:** `cognitive-risc-classes.md` v0.2 §"Jinja = classes + presence bitmask" + §"NON-DEFERRABLE freeze-time moves" (N1, N3) — bounded-weekend doctrine (line 56-57): *"discriminator + parent-pointer + parent-walking resolution against the existing cache. Full machinery (shape-compiler-to-grid, behavior/traits, SIMD kernels) is explicitly DEFERRED."*
**Owns:** the structural fix for the union-disease classes.md known-debt names (line 55: "single-SoA is a union pretending to be uniform"). Adds 9 deliverables D-CLS-1…D-CLS-9 across 5 waves (10 agent runs: 2 Opus + 9 Sonnet, ~1,800 working LOC + ~2,400 LOC of generated snapshots/templates). One new excluded crate `lance-graph-ontology-render` (askama, F3 lean). Resolves the 4-way `DolceCategory` duplication on-disk via additive re-export + deprecation (zero rename per hard constraint C6).
**Anchored iron rules:** none new — this plan respects all existing iron rules. **Anchored epiphanies:** `E-DISCOVERY-ORIGIN-HOME-IS-ARIGRAPH-BRIDGE` (the structurally adjacent insight from yesterday's council), `E-TEMPLATE-IS-CHECKLIST-IS-DATOMS` + `E-RELIABILITY-IS-CHECKLIST-COVERAGE` (the parallel-session #439 ThoughtMask shape this plan generalises to FieldMask).
**Predecessors:** the 4 canonical cognitive-risc specs (now on main via commits `d1635dbe`, `93ac0463`, `a16d0f41`, `45276eb3`); PR #435 (the 66-entity survival dossier this plan operates on); PR #436 (the Aerial+ Rust crate D-CLS-3 calls); PR #439 (the `ThoughtMask` whose shape this plan generalises). **Spec-owner gates open:** OD-DOLCE-CANONICAL, OD-CLASSID-WIDTH, OD-CLASSID-VS-ENTITYKIND, OD-TEMPLATE-ENGINE — all 4 ratified before any agent starts (plan §2).

---

## 2026-05-29 — streaming-arm-nars-discovery-v1 (upstream proposer leg: 20K-200K rows/window pair-stats + optional Aerial+ neural fan-in → NARS-truth translator → SpoStore hypothesis test → epiphany-council ratification → op_emitter codegen)

**Status:** PROPOSAL / integration plan. Design-spec only, no code. **Plan file:** `.claude/plans/streaming-arm-nars-discovery-v1.md`. **Handover:** `.claude/handovers/2026-05-29-2030-arm-discovery-author-to-impl.md`. **Candidate epiphany:** `E-DISCOVERY-CODEGEN-BRACKET-1` (council-pending).
**Owns:** the missing upstream discovery leg into the SPO substrate. Today's proposers (`D-ODOO-BP-1b` curated, `D-ODOO-EXT-2` AST-extracted) are bounded by literal artifacts; this plan adds runtime-data discovery via streaming pair-stats (deterministic trunk) + optional Aerial+ neural-symbolic fan-in. The two papers (Karabulut 2025 arxiv 2504.19354v1; Abreu 2025 arxiv 2511.13661v1) ratify the architecture: discovery upstream, codegen downstream, SPO+NARS middle. Adds 12 deliverables D-ARM-1…D-ARM-12; one new crate `lance-graph-arm-discovery`; 10 OQs; two corrections proposed to PR #434 (`discovery_arc: [u32; D]` column, `discovery_origin: u8` byte).
**Anchored iron rules:** I-NOISE-FLOOR-JIRAK (mandatory Stage-A threshold), I-SUBSTRATE-MARKOV (NARS revision IS the Markov trajectory), I-VSA-IDENTITIES (operates on typed triples, never content). **Anchored epiphanies:** E-SOA-IS-THE-ONLY (writes via SpoBuilder only), E-BATON-1 (Stage-C emissions are batons), E-INTERPRET-NOT-STORE-1 (ARM is one interpretation projection).
**Predecessors:** PR #433 (style_recipe.rs + epiphany-brainstorm-council + 5 savant cards = the ratification gate), PR #434 (unified-soa-convergence-v1.md = the SoA contract this writes against), op_emitter.rs (this branch = Phase 2 codegen target).

---

## 2026-05-29 — unified-soa-convergence-v1 (THE single LE SoA end-to-end across the workspace: 9 half-baked consumers + SoA version gate + Lance 6.0.1/LanceDB 0.29/DataFusion 53 alignment + 4-phase Rubicon kanban + lance-graph-planner DTO overhaul + Libet −550 ms anchor + Staunen×Wisdom plasticity spreader + SPO-W pointer via AriGraph episodic Markov chain)

**Status:** SHIPPED (PR #434 merged 2026-05-29, `1186dfd3`). Design-spec only, no code. **Plan file:** `.claude/plans/unified-soa-convergence-v1.md`. **Handover:** `.claude/handovers/2026-05-29-1825-soa-convergence-author-to-impl.md`. **Review addendum:** `.claude/plans/unified-soa-convergence-v1-addendum-2026-05-29-review.md` (post-merge review by `claude/lance-graph-ontology-review-Pyry3`). **Epiphany:** `E-SOA-IS-THE-ONLY` (+ refinements §11.3/4/6).
**Owns:** the meticulous integration sequence for the 5 layered user rulings ratified this session — one SoA never transformed; mailbox = full BindSpace as LE; Libet −550 ms ratchets the Rubicon kanban; SPO-W = pointer via AriGraph episodic Markov chain; counterfactual Staunen×Wisdom = plasticity spreaders. Adds D-MBX-A2/A3/A4/A5/A6, D-MBX-7/8/9/10/11/12 (12 sub-PRs); 8 open questions OQ-11.1–11.8; risk matrix; phased dependency graph (P0–P7).
**Anchored iron rules:** I-VSA-IDENTITIES, I-LEGACY-API-FEATURE-GATED (governs the SoA version gate), I-SUBSTRATE-MARKOV (untouched), I-NOISE-FLOOR-JIRAK.
**Predecessors:** `bindspace-singleton-to-mailbox-soa-v1` (§11 rulings); `causaledge64-mailbox-rename-soa-v1` (canonical 5-crate + 7-PR plan); `cognitive-substrate-convergence-v1/v2/v3` (Σ10 Rubicon shipped #388).
**Council bypass note:** the underlying §11 epiphanies are author-stated (user) — `epiphany-brainstorm-council` (shipped #433) is bypassed for them; the plan's *spec content* IS open to council review via PR.
**Workspace stack verified 2026-05-29:** arrow 58 ✓ · datafusion 53 ✓ · lancedb =0.29.0 ✓ · lance =6.0.0 → **=6.0.1** (one patch bump pending, D-MBX-11).
**[2026-06-14 UPDATE — SUPERSEDED]** Stack shipped past the planned `=6.0.1`: main is now **lance/lance-linalg `=7.0.0` · lancedb `=0.30.0` · object_store 0.13.2** (arrow 58 / datafusion 53 unchanged) via PR #445. `D-MBX-11` closed; residual = surrealdb-fork pin (`TD-SURREALDB-KVLANCE-LANCE7`). See `EPIPHANIES` `E-LANCE7-OBJECTSTORE-SURREALDB`.

---
## 2026-05-28 — normalized-entity-holy-grail-v1 (typed unified normalization + Op chain over OGIT/OWL/DOLCE/Odoo with three-context execution — the trunk that unifies BP-1 + EXT-1..6 + jit + MailboxSoA into one consumer surface)

**Status:** PROPOSAL. The trunk plan that ties together every prior architectural deliverable into ONE typed consumer pipeline grammar. Closes the structural gap that lets consumers re-implement business logic in regex / hand-rolled pseudo-code by making such interpretation a MISSING FUNCTION (per `E-CONSUMER-CANNOT-INTERPRET-1`) rather than a code-review concern. Re-encodes Odoo's three-regime decomposition (interactive / bulk / periodisch) as compile-time typestate, not stringly-typed `env.context` flags.
**Confidence:** HIGH on carrier + algebra shape (one struct, 5 verbs — direct analogue of the SoA-as-AGI unification). HIGH on the three-context split (genuinely different SLAs; Odoo prior art proves the decomposition is real). MED on the Op-trait three-call-site specialisation (jit substrate exists but has never been wired against a typed Op grammar). LOW on the macro-DSL layer (consumer ergonomics; needs per-repo iteration).
**Plan file:** `.claude/plans/normalized-entity-holy-grail-v1.md`
**Predecessors:** `D-ODOO-BP-1a..g` typed surface (Wave 1-3 lane modules); `D-ODOO-EXT-1..6` source-extracted backing (PR #426 merged); PR #411 (`lance-graph-contract::jit::{JitCompiler, StyleRegistry, KernelHandle}`); PR #427 (`MailboxSoA` thoughtspace columns + WitnessTable + §10 refinements); `lance-graph-contract::callcenter::ogit_uris`; `lance-graph-ontology::dolce_odoo`; `lance-graph-contract::orchestration::{OrchestrationBridge, UnifiedStep}`; `lance-graph-rbac::{SuperDomain, smb_policy}`.
**Anchored epiphanies (all 8 prepended to EPIPHANIES.md in the same commit):** `E-NORMALIZED-ENTITY-1` (single typed carrier); `E-OP-FIVE-VERBS-1` (resolve/hydrate/classify/align/think closure); `E-OP-THREE-CALLSITES-1` (cold/warm/hot, shared const data); `E-TRANSACTION-CONTEXT-1` (interactive/bulk/periodisch own commit+epoch+version policy); `E-CASCADE-AS-EDGECOLUMN-1` (Odoo's 6 mechanisms collapse into 1 typed graph); `E-ODOO-AS-PRIOR-ART-1` (decomposition borrowed, encoding improved); `E-CONSUMER-CANNOT-INTERPRET-1` (regex structurally banned via missing-function); `E-NO-AUTOMATIC-REGIME-PICK-1` (consumer-typed context picks mode, not shader).

### Stage-1 deliverables (this plan ships ~2 500 LOC; mostly typed signatures + compile-fail tests)

| D-id | Description | Site | LOC |
|---|---|---|---:|
| **D-NEH-1a** | `lance-graph-contract::cognition::{NormalizedEntity, stages, Op, OpKind, MailboxRow, Output}` typed surface — zero-dep, `todo!()` bodies, compile-fail tests | `lance-graph-contract/src/cognition/` | 600 |
| **D-NEH-1b** | `lance-graph-contract::transaction::{Interactive, Bulk, Periodisch, Context, OgitCtx/OwlCtx/DolceCtx/FibuCtx}` — context shapes + commit-policy traits | `lance-graph-contract/src/transaction/` | 400 |
| **D-NEH-1c** | 5-verb advancement methods on `NormalizedEntity<S>` (`resolve_ogit` / `hydrate_owl` / `classify_dolce` / `align_fibu` / chain methods) + provenance | `lance-graph-contract/src/cognition/advance.rs` | 300 |
| **D-NEH-1d** | `CascadeKind` + cascade-graph traversal trait on `EdgeColumn` + per-context traversal mode (`Sync` / `Batched` / `JitFixedPoint`) | `lance-graph-contract/src/cognition/cascade.rs` | 350 |
| **D-NEH-1e** | Compile-fail tests proving the typestate gate (out-of-order chain calls fail to compile) | `lance-graph-contract/tests/cognition_typestate.rs` | 250 |
| **D-NEH-1f** | Doc-level example consumer chain (woa-rs invoice flow as `cargo doc` example) + crate-level doc landing page | `lance-graph-contract/src/cognition/mod.rs` + `docs/COGNITION_HOLY_GRAIL.md` | 400 |
| **D-NEH-1g** | Board hygiene (this entry + EPIPHANIES prepend + STATUS_BOARD rows) | `.claude/board/` | 200 |

### Subsequent waves (sketched in the plan; separate v2..v7 plans)
- **v2** kernel bodies for ~50 typed Ops (port to shader dispatch table + JIT-compile hot path)
- **v3** consumer DSL macros (`medcare_think!` / `woa_think!` / `smb_think!`) — pipe-style ergonomics on top of the typestate chain
- **v4** Stream + ractor-supervised actor wiring (the Elixir-OTP analogue)
- **v5** Jahresabrechnung JIT kernel (target ≥100× throughput vs Odoo's `account.fiscal.year.close` wizard)
- **v6** palantir-foundry parity audit (ontology objects / branches / lineage / action types / functions-on-objects → workspace primitives matrix)
- **v7** elixir-OTP parity audit (processes / supervision / streams / behaviours → workspace primitives matrix)

When v6 and v7 are ≥80% present, the workspace has earned the "better palantir foundry / better elixir" framing the plan was named for.

---

## 2026-05-28 — odoo-source-extraction-v1 (TIER-1 Odoo source extraction → `OdooConfidence::Extracted` backing for `D-ODOO-BP-1b`; sub-plan unfolding `D-ODOO-BP-1f`)

**Status:** SHIPPED (Stage 1 — EXT-1..6 complete); per-lane gate test in `extracted::coverage`; Stage 2 addresses TIER-2 addons (POS, HR, website, fleet, maintenance, non-DE l10n, payment providers); the 5 known L13/L14 gaps (4 hr.* + stock.valuation.layer) close via hr + stock_account extraction. Unfolds `D-ODOO-BP-1f` of `odoo-business-logic-blueprint-v1` into a tractable Stage 1 over 12 TIER-1 addons (`account`, `account_payment`, `l10n_de`, `product`, `stock`, `uom`, `base`, `analytic`, `purchase`, `sale`, `account_peppol`, `account_edi_ubl_cii`) of the 622 in `/home/user/odoo/addons/`. Validates and adds source-extracted backing to the L-doc-curated `OdooEntity` consts that Wave 1-3 just shipped (commits `9507b36`..`2aca3e3`).
**Confidence:** HIGH on the substrate decision (extraction is purely additive — cannot regress curated set). HIGH on the tooling substitution (Python stdlib `ast` replaces the absent `tree-sitter` — handles every ORM shape observed in inventory). MED on per-addon yield (~5–8K typed const declarations across TIER-1, ~2–3K condensed Rust LOC). LOW on regulation-IRI density per entity.
**Plan file:** `.claude/plans/odoo-source-extraction-v1.md`
**Predecessors:** `D-ODOO-BP-1a` (typed surface, pre-`9507b36`); `D-ODOO-BP-1b` Wave 1–3 (L1–L15 L-doc projection, shipped `9507b36`..`2aca3e3`); 2026-05-28 Odoo source inventory (622 addons, 3 141 ORM classes, 989 K Python LOC; 8/9 German concept anchors located; ELSTER absent — Enterprise-only).
**Anchored iron rules:** `I-VSA-IDENTITIES` (identity in const data, content in tables — regulation IRIs are codebook handles, not content), `E-CODEBOOK-INHERITS-FROM-OGIT` (regulation rules inherit from OGIT codebook — drives `OdooProvenance.regulation_iri`), "audit-by-construction" (every extracted entity carries `(path, line_range)` + UStG/HGB/GoBD anchor when applicable).

### Scope
**TIER-1 addons (12)**: `account`, `account_payment`, `l10n_de`, `product`, `stock`, `uom`, `base`, `analytic`, `purchase`, `sale`, `account_peppol`, `account_edi_ubl_cii` — full German accounting flow + ORM roots + value chain + e-invoice. **TIER-2 (POS, HR, website, payment providers, non-DE l10n) explicitly deferred** until Stage 1 EXT-6 reports < 5 % parser-fallback rate. **Tooling**: Python stdlib `ast` module (stale `tree-sitter` reference in `odoo_blueprint/mod.rs:321` corrected by EXT-3). **Output**: `crates/lance-graph-ontology/src/odoo_blueprint/extracted/<addon>.rs`, additive to lane modules `l{1..15}`; consts prefixed `EXT_` to avoid symbol collisions with curated lane consts. **Provenance enhancement**: `OdooProvenance` gains `regulation_iri: &'static [&'static str]` (UStG §15 / HGB §238 / GoBD / AO §146a / EN 16931 IRIs into the OGIT codebook) + `OdooEntityKind::{Model,Transient,Abstract}` variant; back-filled `&[]` / `Model` across the existing Wave 1-3 const set.

### Deliverables

| D-id | Description | Site | LOC | Conf | Status |
|---|---|---|---:|:--:|:--:|
| **D-ODOO-EXT-1** | Python `ast` extractor scaffold + smoke test on `uom` (1 model) | `tools/odoo-blueprint-extractor/` | 800 | HIGH | Queued |
| **D-ODOO-EXT-2** | TIER-1 extraction in 3 waves (foundation / value-flow / DE+e-invoice) → `extracted::*` module tree; `<5%` `OdooFieldKind::Other` fallback rate gate | `odoo_blueprint/extracted/` | 5000–8000 | HIGH | Queued |
| **D-ODOO-EXT-3** | `OdooProvenance.regulation_iri` slot + `OdooEntityKind` variant + back-fill of Wave 1-3 const set + tree-sitter→`ast` doc-comment correction | `odoo_blueprint/mod.rs` + lane modules | 200 | HIGH | Queued |
| **D-ODOO-EXT-4** | `l10n_de` specifics: SKR03/04 chart consts (~2 466 accounts) + 17 UStVA Kennzahl consts (Kz.81..95) + GoBD audit-trail flag wiring | `odoo_blueprint/extracted/l10n_de.rs` | 1500 | HIGH | Queued |
| **D-ODOO-EXT-5** | Curated-vs-extracted pairing table + mismatch audit (`pairing.rs` + `audit/pairings.json`); curated stays canonical on conflict | `odoo_blueprint/extracted/pairing.rs` | 300 | MED | Queued |
| **D-ODOO-EXT-6** | Honest-coverage report (`COVERAGE.md`) + lane test that fails if any L1..L15 lane drops below 80 % extracted-backing | `odoo_blueprint/extracted/COVERAGE.md` + test | 200 | MED | Queued |

### Execution ordering
1. EXT-3 first (provenance shape stabilizes before any extracted const lands).
2. EXT-1 in parallel with EXT-3 (extractor scaffold has no shape dep).
3. EXT-2 in 3 waves (A: base/uom/product/analytic; B: account/account_payment/purchase/sale/stock; C: l10n_de/account_peppol/account_edi_ubl_cii).
4. EXT-4 right after Wave C (heaviest extraction — CSV + XML + Python in one addon).
5. EXT-5 after EXT-2 lands (pairing needs both sides).
6. EXT-6 closes Stage 1.

---

## 2026-05-28 — odoo-business-logic-blueprint-v1 (typed Odoo entity DTOs as the substrate for the OGIT → OWL → DOLCE → FIBU/FIBO normalization + JITson / recipe codegen)

**Status:** PROPOSAL. **PREREQUISITE for `odoo-savant-reasoners-v2` Group F** (per `E-SAVANT-COMPOSITION-1`): v2's `SavantPattern` consts compose *over normalized typed DTOs*; without this blueprint they would be ad-hoc interpretations of L-doc prose. Establishes the missing layer between the Odoo prose curation (L-docs + savant docs) and the agnostic shader substrate.
**Confidence:** HIGH on the structure (typed DTOs are the missing inheritance-chain input — today every OGIT/OWL/DOLCE/FIBU layer string-keys against `model_name`). MED on per-lane density (15 lanes × ~5-30 entities ≈ ~150-450 const declarations is an estimate; actual count depends on lane density). HIGH on the JITson wiring path (infrastructure exists at `lance-graph-contract::jit` + `thinking-engine` Cranelift integration, just not yet pointed at recipes/savants).
**Plan file:** `.claude/plans/odoo-business-logic-blueprint-v1.md`
**Predecessors:** PR #411 (33-TSV atoms + 34 `Tactic` + `jit` infrastructure), PR #412 (DOLCE classifier + `dolce_odoo`), PR #414 (D-ODOO-SAV-1/2/3 OGIT families + Layer-2 axioms), PR #416 (FIBU/FIBO + `contract::savants` roster), PR #407/408 (bO-* OWL hydrators), PR #418 (mailbox-owned SoA), PR #420 (v1 reasoners — deprecated in v2). Driver epiphany: `E-SAVANT-COMPOSITION-1` (2026-05-28).
**Anchored iron rules:** `I-VSA-IDENTITIES` (typed Layer-2 catalogues — identity in const data, content in tables), AGI-as-glove (typed DTOs ARE the column the inheritance chain reads from), "consult before guess" (L-doc curation IS the curated surface; project into typed structure, don't re-derive).

### Scope
**Source**: Both passes — L-docs first as the savant-relevant curated filter; Odoo source extraction (`/home/user/odoo`) follows as the exhaustive backing. **Lane coverage**: All 15 lanes (L1–L15) in v1 — complete typed blueprint of the Odoo domain, not a savant-rich subset. **Typed surface**: `lance-graph-ontology::odoo_blueprint` module with `OdooEntity` + `OdooField` + `OdooMethod` + `OdooDecorator` + `OdooStateMachine` + `OdooConstraint` + `OdooProvenance` (zero-dep, const-only, no serde).

### Deliverables
D-ODOO-BP-1a: `OdooEntity` + sub-types typed surface in `lance-graph-ontology` · D-ODOO-BP-1b: L-doc projection (one `OdooEntity` const per entity × 15 lanes, provenance=Curated) · D-ODOO-BP-1c: OGIT classifier wired to `&OdooEntity` (replaces string-keyed `resolve_odoo`) · D-ODOO-BP-1d: OWL hydrator wired to `&OdooEntity` (relational → edges, computed → SHACL constraints, decorators → axioms) · D-ODOO-BP-1e: DOLCE + FIBU/FIBO wired to `&OdooEntity` (closes D-ODOO-SAV-2's `None`-class alignment over typed input) · D-ODOO-BP-1f: Odoo source extraction tool (tree-sitter Python AST → candidate consts with Confidence=Extracted; validates 1b) · D-ODOO-BP-1g: JITson → recipes wiring (proof-of-concept: `jit::JitCompiler` compiles a `Tactic` kernel parameterized by `(&OdooEntity, AtomTouchMask)` → DTO-ish NARS in shader-driver).

### Execution
1a first (typed surface, ships with this plan + board hygiene) → 1b in Waves (per-lane subagent, Sonnet, mechanical projection) → 1c/d/e parallel after 1b (three inheritance hops, independent) → 1f after 1b/c/d/e (extraction validates curated) → 1g closes the loop (JIT compiles `Tactic` over normalized DTO). THEN `odoo-savant-reasoners-v2` Group F unblocks. v2 Groups D/E/G remain unblocked (ship independently; F is the only group blocked on the blueprint).

### Invariants
Zero-dep const-only no-serde on DTO surface (AGI-as-glove + contract discipline) · provenance on every entity (`I-VSA-IDENTITIES` — content in typed registries, never bundled) · inheritance chain operates on typed DTOs never on string model names · L-doc projection is canonical v1; Odoo source extraction is validation/extension · **PREREQUISITE for v2 Group F**; v2's composition layer composes ON TOP of the normalized DTOs.
## 2026-05-28 — odoo-savant-reasoners-v2 (reshape: `Reasoner` trait → typed composition over `CausalEdge64` + `Tactic` + `callcenter/role_keys`)

**Status:** PROPOSAL (architectural reshape of v1, shipped PR #420 with a "MED on dispatch shape" caveat). v1 review resolved: the `Reasoner` trait surface is the wrong shape per CLAUDE.md "P-1 The Click" + "P0 AGI-as-glove" litmus tests. v2 deprecates the v1 surface (feature-gated + `#[deprecated]`) and routes the canonical path through the agnostic substrate that already exists (`CausalEdge64` + `Tactic` + 33-TSV atoms + role-key catalogues — all shipped via PR #411 + #418 + #419 + #420).
**Confidence:** HIGH on the diagnosis (litmus tests in CLAUDE.md name v1's anti-patterns verbatim). HIGH on the right-shape vocabulary (PR #411 ratified the 34-tactic `Tactic` trait as "the Elixir-like recipe layer that later fronts the real fingerprint substrate via cognitive-shader-driver with no change to the 34 call sites"). MED on per-savant typed composition consts (substantial translation pass from savant-doc + L-doc curation).
**Plan file:** `.claude/plans/odoo-savant-reasoners-v2.md`
**Predecessors:** PR #420 (v1 ship — the surface to deprecate), PR #411 (33-TSV atoms + 34-tactic `Tactic` + `recipe_kernels`), PR #418 (BindSpace → mailbox-owned SoA; `E-BATON-1`), PR #419 (25 AXIS-B evidence contracts), PR #416 (`contract::savants` roster), PR #414 (D-ODOO-SAV-1/2/3). v1 plan: `odoo-savant-reasoners-v1.md`.
**Anchored iron rules:** AGI-as-glove (P0), The Click P-1 ("free function on carrier = reject"), `I-VSA-IDENTITIES` (`callcenter/role_keys.rs` named home), `E-BATON-1` (mailbox-owned SoA, CE64 baton as cross-boundary state), `I-LEGACY-API-FEATURE-GATED` (v1 deprecation under feature + migration pointer).

### Scope
Three deliverable groups: **Group D** — agnostic composition primitives (`SavantPattern` + `TacticInvocation` + `EdgeEmissionSpec` + `AtomTouchMask`) in `lance-graph-contract`, zero-dep, sits next to `atoms`/`recipe_kernels`/`nars`. **Group E** — `crates/lance-graph-callcenter/src/role_keys.rs` with 25 disjoint Vsa16kF32 slices per `I-VSA-IDENTITIES` Layer-2 catalogue (slice manifest coordinated with `grammar/role_keys.rs`). **Group F** — 25 typed `SavantPattern` consts in callcenter drawn from `.claude/odoo/savants/<N>.md` slot 1/4 + `.claude/odoo/L*.md` business semantics. **Group G** — deprecate v1 surface (`Reasoner` trait + 4 impls + `SavantConclusion` + `SavantSuggestion` + `build_conclusion`) under `legacy-reasoner` feature with `#[deprecated]` migration pointers; removal in a follow-up after woa-rs migrates.

### Deliverables
D-ODOO-SAV-5a (Group D): composition primitives in contract · D-ODOO-SAV-5b (Group E): `callcenter/role_keys.rs` 25 disjoint slices + lookup · D-ODOO-SAV-5c (Group F): 25 `SavantPattern` consts · D-ODOO-SAV-5d (Group G): `#[deprecated]` + `legacy-reasoner` feature gate on v1 surface · D-ODOO-SAV-5e: end-to-end test (FiscalPositionResolver → expected `CausalEdge64` row, SPO + NARS + v2 signed mantissa).

### Execution
5a + 5b parallel (additive, zero churn) → 5c after both → 5d after 5c (deprecation pointers name a real target) → 5e throughout (per-D-id tests + e2e proof in 5c completion). woa-rs consumer migration OUT OF SCOPE but UNBLOCKED by 5d. Board hygiene: this plan + INTEGRATION_PLANS PREPEND + STATUS_BOARD rows + EPIPHANIES `E-SAVANT-COMPOSITION-1` land in the same commit as 5a.

### Invariants
AGI-as-glove (new capability = column population, not new trait) · `I-VSA-IDENTITIES` (identity in `role_keys`, content in atoms/tactic/emission/AriGraph, never bundled) · The Click P-1 (no free function on carrier's state) · `I-LEGACY-API-FEATURE-GATED` (v1 deprecation under feature + migration pointer) · suggestion-only never un-guarded write (woa-rs Iron Rule 7).
## 2026-05-27 — multi-server-cognition-expansion-v1 (legacy-stack displacement + Raft-log / SoA-state-machine)

**Status:** PROPOSAL — §2 displacement is current-state; §3 multi-server expansion is unbuilt, gated on the §4 determinism probe
**Confidence:** HIGH vs JanusGraph + Cassandra; Zitadel displaced by Ory (Kratos+Hydra) for authN; HIGH the log-replicated-SoA shape is correct; LOW it is proven (determinism unproven)
**Plan file:** `.claude/plans/multi-server-cognition-expansion-v1.md`
**Predecessors:** `cognitive-substrate-convergence-v1` (belief-delta log = the episodic arc); `surrealdb/core/src/kvs/lance` (the LSM-on-lance engine the WAL-as-Raft-log rides)

### Scope

Kills the "for multiple servers we need JanusGraph / Cassandra / Zitadel" argument. (1) Component displacement: distributed graph + CP via SurrealDB-on-TiKV + lance-graph; Cassandra's AP is the wrong consistency model for a belief substrate; **Ory** (Kratos+Hydra) fills the one real gap (authN/IdP), binary stays verification-only. (2) Multi-server path: Raft replicates the **belief-delta / episodic LOG**, the zero-copy SoA is the per-node **state machine**, the Rubikon `commit_gate` is the Raft **append point**; TiKV-the-log sits *under* lance-the-state (not "instead of"). Hard prerequisite: byte-deterministic NARS apply (`reencode_safety` / D-SDR-26) — **unproven**; next deliverable is the determinism probe, not more synthesis. authN (Ory) is orthogonal to the consensus layer.
## 2026-05-27 — bindspace-singleton-to-mailbox-soa-v1 (dissolve the shared `Arc<BindSpace>` into per-mailbox `MailboxSoA<N>` ephemeral thoughtspace)

**Status:** PROPOSAL / design (migration spec; NOT yet implemented). **Plan file:** `.claude/plans/bindspace-singleton-to-mailbox-soa-v1.md`. **Epiphany:** `E-MAILBOX-IS-BINDSPACE`.
**Scope:** `MailboxSoA<N>` *becomes* the per-mailbox, mailbox-owned, ephemeral "thoughtspace" — the BindSpace surrogate. The singleton `ShaderDriver.bindspace: Arc<BindSpace>` (`cognitive-shader-driver/src/driver.rs:56`; one `BindSpace::zeros(4096)` in `bin/serve.rs:29`) is **dissolved**, not copied. Column map: drop the 64 KB `Vsa16kF32` `cycle` plane; own `edges`/`qualia`/`meta`/`entity_type` in the mailbox; reference content via CAM-PQ; keep `ontology` a shared `Arc`.
**Deliverables:** D-MBX-1 add migrated columns to `MailboxSoA<N>` (feature-gated) · D-MBX-2 move `engine_bridge` per-row surface onto mailbox rows · D-MBX-3 driver holds sea-star of mailboxes (kill the singleton) · D-MBX-4 death→SPO+Lance tombstone-witness · D-MBX-5 delete `BindSpace`+`cycle` plane.
**Gates:** `D-CE64-MB-1-impl` (par-tile) + `PR-NDARRAY-MIRI-COMPLETE` first; D-MBX-5 blocked on the CLAUDE.md "The Click"/`Vsa16kF32` doctrinal update (OQ-4).
**Invariants:** `E-CE64-MB-4` (ownership = compile-time no-alias) · `E-BATON-1` (LE baton is the only cross-boundary state) · `I-VSA-IDENTITIES` (reference content, don't copy planes) · `I-LEGACY-API-FEATURE-GATED` (feature-gate v1 `BindSpace` accessors during S1–S4) · no double-mailbox (sync inner / ractor outer).

---
## 2026-05-27 — odoo-savant-reasoners-v1 (lance-graph side of the Odoo richness harvest: 2 new OGIT families + Layer-2 axioms + StyleCluster wiring + 5 Reasoner impls)

**Status:** PROPOSAL (picks up the cross-repo handover boundary in `.claude/odoo/SAVANTS.md` §"lance-graph handover boundary"). woa-rs defined the 25-Savant roster + delegation tuples; lance-graph implements (a) Reasoner impls, (b) 2 new families + Layer-2 alignment axioms for the `None` classes, (c) StyleCluster wiring.
**Confidence:** HIGH on (b)/(c) — additive extensions of `odoo_alignment.rs` seed + alignment TTLs. MED on (a) — Reasoner dispatch shape (one impl per ReasoningKind vs savant-config registry) pinned but needs a review pass.
**Plan file:** `.claude/plans/odoo-savant-reasoners-v1.md`
**Predecessors:** PR #412 (odoo hydrator + dolce_odoo classifier + ODOO slot 50), PR #413 (briefing pack).
**Anchored iron rules:** I-VSA-IDENTITIES (savant = Layer-2 role catalogue), AGI-as-glove, board-hygiene, Iron Rule 1 (no brain-crate in customer binary), Iron Rule 7 (verhaltens-bewahrend — reasoner output is suggestion-only).

### Scope
Group B — `0x63 ProductCatalog` (Analytical) + `0x90 HRFoundation` (Empathic) families + Layer-2 alignment axioms for `stock.*` / `account.analytic.distribution.model` / `account.account.tag` (land on existing pivot where honest, else documented `None`). Group C — `StyleCluster` per family (field-or-sidecar). Group A — `SavantConclusion` + 5 `Reasoner` impls (one per `ReasoningKind`) in lance-graph-callcenter, dispatching on evidence + family style, `InferenceType::default_strategy()` → QueryStrategy, NarsTruth evidence fusion.

### Deliverables
D-ODOO-SAV-1 two new families + seed rows + family_registry.ttl · D-ODOO-SAV-2 Layer-2 alignment axioms TTL · D-ODOO-SAV-3 StyleCluster per family · D-ODOO-SAV-4 5 Reasoner impls (gated on dispatch-shape review, own PR).

### Execution
D-ODOO-SAV-1/2/3 additive + low-risk → first PR (this session). D-ODOO-SAV-4 → follow-up PR after `/code-review` on dispatch shape. Plan + INTEGRATION_PLANS prepend land with D-ODOO-SAV-1.

### Invariants
Option B (inherit existing slots; new families are genuine basins not per-class mints; `None` stays `None` w/o honest pivot) · public OWL pristine (axioms are NEW TTL) · savant = Layer-2 catalogue · reasoner output = suggestion (guard stays in woa-rs) · impls in callcenter behind contract `Reasoner` trait.
---
## 2026-05-27 — odoo-savant-roster-v1 (the lance-graph side of the woa-rs Odoo savant delegation: 25 delegated reasoners)

**Status:** PROPOSAL. **Plan file:** `.claude/plans/odoo-savant-roster-v1.md`. **Source:** `.claude/odoo/SAVANTS.md` + L1–L15 (PR #413). **Predecessor:** PR #412 (odoo→FIBO/SKR alignment + DOLCE classifier).
**Scope:** 25 Odoo savants = delegated reasoners (woa-rs keeps the AXIS-A deterministic guard; the ambiguous AXIS-B core delegates to lance-graph via `reasoning::Reasoner`). Each savant = a dispatch tuple (OGIT family · `ReasoningKind` · `InferenceType` · `SemiringChoice` · `StyleCluster`).
**Deliverables:** D-ODOO-1 roster-as-data (`contract::savants`, ✅ DONE) · D-ODOO-2 `Reasoner` impls per `ReasoningKind` · D-ODOO-3 new OGIT families `0x63 ProductCatalog` + `0x90 HRFoundation` + style wiring · D-ODOO-4 Layer-2 alignment axioms for the `None` classes (stock.*, analytic.distribution.model, account.account.tag) · D-ODOO-5 delegation call-site conformance (ReasoningContext + Arrow EvidenceRef schemas).
**Invariants:** suggestion-only never un-guarded write (Iron Rule 7) · deterministic guard stays woa-rs · BBB-allowed crates only · tuple fully determines dispatch · business = OGIT-inherited sidecar (odoo inherits FIBO/SKR slots; 0x63/0x90 are the only new families, need ratification).

---

## 2026-05-27 — atom-mailbox-substrate-v1 (ladder-serves-mailbox: atoms→styles→personas, quorum projection, counterfactual mantissa, AriGraph hot/cold/tombstone)

**Status:** PROPOSAL (implements `EPIPHANIES.md` E-LADDER-SERVES-MAILBOX; extends `rung-persona-orchestration-v1` D-PERSONA-1 downward into the atom layer and outward into the mailbox lifecycle).
**Confidence:** HIGH on the mechanism→shipped-type mapping; **CONJECTURE on the atom basis (D-ATOM-0, the load-bearing unsolved decision)** and the I4-32D SIMD layout until probed.
**Plan file:** `.claude/plans/atom-mailbox-substrate-v1.md`
**Predecessors:** `rung-persona-orchestration-v1`, `rung-mul-grounding-v1`, `cognitive-substrate-convergence-v1`.
**Anchored iron rules:** `I-VSA-IDENTITIES`, `E-BATON-1`, `I-LEGACY-API-FEATURE-GATED`, The Click.

### Scope
Three-layer cognitive basis under the mailbox-served ladder: **atoms (bipolar I4-32D, 32 dims / 64 poles) → thinking styles (compositions) → persona recipes (compositions + thresholds + β)**. Each atom *measured by a quorum* (`(position, confidence)` = NARS truth per axis; splits = Contradiction never averaged); split-poles *preserved as a `CausalEdge64` −6 counterfactual mantissa* (ghost-tier test → `awareness.revise`); memory *ephemeral-hot in mailbox → calcified-cold SPO + Lance tombstone-witness* (GoBD audit by construction). wisdom↔Staunen = sampling temperature (self-regulated by free energy; the `WisdomMarker` 0.1 floor = min temperature).

### Decision gates (block scaffolding)
D-ATOM-0 atom-basis route (ICA/PCA over 36 / theory-driven from 6 clusters / hybrid) · D-ATOM-0b NARS as categorical register (Test 0, recommended) vs bipolar atoms.

### Deliverables
D-ATOM-1 atom catalogue + `I4x32` type + pack/SIMD (`contract::atoms`, blocked on D-ATOM-0) · D-ATOM-2 style/persona Cranelift recipe templates (`contract::jit`/`thinking`) · D-ATOM-3 quorum-projection per axis (`contract::escalation`/`a2a_blackboard`) · D-ATOM-4 counterfactual mantissa v2 deposit / v3 mailbox+revision (basis-independent) · D-ATOM-5 AriGraph hot/calcify/tombstone (basis-independent).

### Execution
Sonnet `///`-scaffold wave (disjoint file scopes, BLOCKED-not-guess) → P2 review (`/code-review` high, ultra for D-ATOM-1/2; no literal codex binary) → implement+remove stubs → per-deliverable PR into the working branch → subscribe+autofix CI → merge → repeat. Parallel-now: D-ATOM-4 v2, D-ATOM-5 (basis-independent); D-ATOM-1/2 spawn after D-ATOM-0.

### Invariants
persona=Layer-2 (no container) · NARS type in register (Test 0) · markers ≤32 (I-VSA-IDENTITIES) · splits=Contradiction never averaged · counterfactual in separate lane · one graph · no persisted singleton (E-BATON-1) · ractor async only at swarm boundary · bounded respawn · `latency_budget` arbiter, no hot-Pod wall-clock · SIMD gated on `ndarray-vertical-simd-alien-magic.md`.

---

## 2026-05-26 — rung-persona-orchestration-v1 (time-bound persona orchestration: boring checklist → meta-recipe → hot/cold/feedback anneal)

**Status:** PROPOSAL (sibling to `rung-mul-grounding-v1`; the time-bound + composition layer)
**Confidence:** HIGH on structure (hot/cold/feedback = the original ladybug architecture + OpenAI macro-evals + ADK Memory Bank, converged); MED on ractor adoption + macro-eval harness (net-new).
**Plan file:** `.claude/plans/rung-persona-orchestration-v1.md`
**Predecessors:** `rung-mul-grounding-v1` (b4efb55), `rung-ladder-grounding-v1` (b0ef6fa), `cognitive-substrate-convergence-v1`.
**Design refs (read-only general-web; ladybug-rs is outside GitHub-MCP scope):** ladybug-rs `INTEGRATION_PLAN.md` @177a321 §"BF16 Superposition (Hot/Cold/Feedback)" L542+ + 4-phase `[DONE]/[TODO]` gate + 3 composition modes + BindSpace-blackboard; `src/spectroscopy/detector.rs` @177a321; Claude chief-of-staff; OpenAI macro-evals; Google ADK Memory Bank.

### Scope

Ground (restore-on-SoA, NOT port) ladybug's hot/cold/feedback loop + phase-gate checklist + blackboard composition onto our contract/SoA floor, as the time-bound layer over the `rung-mul` experience curve.

- **Two orthogonal orderings × time budget:** epistemic experience-curve (Axis A) × social etiquette arc (Axis B), arbitrated by `latency_budget` (`elevation/mod.rs:131`). 2D menu phase×DK-position; etiquette = soft prior + anytime graceful-degradation, not rigid FSM.
- **Boring checklist (verify, temp≈0):** hard gates (contracts/SoA/store/NARS/thresholds/FreeEnergy) vs soft (capabilities/wisdom-store/eval — degrade). Continuous health invariant: red-at-runtime → let-it-crash → supervisor restart = rung-shift + NaN→Lab.
- **Meta-recipe (compose, cold):** declarative child-spec manifest (data not code, macro-evaluable); blackboard composition on `a2a_blackboard`/SoA (per ladybug BindSpace), ractor supervises + carries Batons.
- **Hot/cold/feedback (L542 grounding):** hot = annealed cognitive cycle; cold = macro-eval = **wisdom-marker factory** (ladybug `CrystalCodebook` "lived history" → our *distilled calibrated* marker); feedback = hydrate-before-the-fact (ADK Preload).
- **Temperature anneal:** explore hot → exploit cold, **evidence-gated** (Boole-bound caps cooling — no premature Mount Stupid). Grounded: detector `noise_tolerance=base·(1+(1−conf)·0.5)`, `fanout=base·(1+bridgeness·0.5)` (bridgeness=macro-eval suspect-bridge=our work-metric, triple convergence).
- **Substrate:** ractor YES (outer swarm under `OrchestrationBridge`, async only at boundary, SoA inner sync); surrealdb NO for cognitive (redundant w/ lance-graph/AriGraph, not boring; prefer SQLite/Lance operational); AriGraph = the one graph.

### Deliverables

D-PERSONA-1 hard/soft checklist verifier (~180) · D-PERSONA-2 meta-recipe manifest (recipe-as-data, ~150) · D-PERSONA-3 hot/cold/feedback wiring + CrystalCodebook→wisdom-marker + Preload hydrate (~240) · D-PERSONA-4 macro-eval harness (scenario→trace→discover→diagnose, suspect-bridge=blasgraph betweenness, ~280, HIGH) · D-PERSONA-5 ractor outer-swarm runtime (~200).

### Honest gaps vs original

ladybug `detector.rs` has NO null/dead-end/escalation ("all inputs produce valid output") → our NaN→cautious-exploration→Lab + dead-end-as-work is net-new. `CrystalCodebook` dumps lived history → we distill it into a calibrated marker (Boole-bound, ≤32 identities). ractor + etiquette arc not in original.

### Invariants

restore-on-SoA not port · hard/soft graceful-degradation · recipe-as-data (macro-evaluable) · evidence-gated anneal (Boole-bound cooling cap) · blackboard composition not direct calls · ractor async only at swarm boundary · no second graph · I-VSA-IDENTITIES (markers ≤32) · `latency_budget` time arbiter.

---

## 2026-05-26 — rung-mul-grounding-v1 (the MUL fine-tuned into the ladder as an experience curve over the SPO 2³ NARS decomposition)

**Status:** PROPOSAL (follow-on to `rung-ladder-grounding-v1`)
**Confidence:** HIGH on structure (it is the Dunning-Kruger curve mechanized); MED on the per-projection `SpoHead` refactor; CONJECTURE on the wisdom-marker calibration readout until D-RUNG-MUL-4 tests it.
**Plan file:** `.claude/plans/rung-mul-grounding-v1.md`
**Predecessors:** `rung-ladder-grounding-v1` (b0ef6fa), `cognitive-substrate-convergence-v1` (CausalEdge64 v2 §6 — causal mask = Pearl 2³ IS the rung axis), `E-AGICHAT-DIMENSION-CONTRACT` (afabefd), `E-I4-META-1`.

### Scope

Grade the coarse integer rung ladder with the MUL, organized as an **experience curve**: every strategy ordered by the evidence level at which it becomes *necessary* — which collapses into the Dunning-Kruger curve with a mechanical trigger at each point.

- **SPO 2³ corrected:** it is the **powerset of {S,P,O}** (8 evidential projections `___,S__,_P_,__O,SP_,S_O,_PO,SPO`) for causality testing through NARS **decomposition** — NOT a distance-cube/popcount. `nars_engine.rs` today computes `all_projections() -> [u32;8]` as *distances* and `SpoHead` carries *one* truth; de-grounding that to per-projection truth is D-RUNG-MUL-1.
- **Causation = screening-off:** `S_O` strong but screened off by P (`SP_`∧`_PO`) ⇒ spurious/mediated; all projections compared to `___` for lift over base rate.
- **Work (exploit):** decomposition + screening-off coverage, **confidence/expectation-gated (never frequency)**, AIKR-gated by `budget.quality`. Two curves over one axis: work climbs monotone, confidence is DK-shaped; **wisdom = calibration gap `|conf−competence|→0`**.
- **Two sparse-data routes:** NaN sentinel ("no field") → cautious-exploration (Exploratory, high exploration_rate) + `ElevationLevel`↑ + **Lab request**; sparse field → gaussian splat → `FreeEnergy::compose` as the *sole* confidence source (F caps confidence ⇒ **no data ⇏ overconfidence**). Explore drive = `wonder` × `free_will_modifier` × trust.
- **Wisdom markers:** long-term VSA-**identity** bundle (≤32 per I-VSA-IDENTITIES; truths in content store) hydrated *before the fact* as the KL prior — the curve becomes a spiral.

### Deliverables

D-RUNG-MUL-1 per-projection NARS truth (`SpoHead` 8 `(f,c)`, planner ~220) · D-RUNG-MUL-2 NaN→cautious-exploration+Lab gate, distinct from `c=0` (~160) · D-RUNG-MUL-3 wisdom marker (identity bundle + hydrate-as-KL-prior, contract+planner ~180) · D-RUNG-MUL-4 screening-off work + Boole/Fréchet bound + calibration-gap readout (~150) · D-RUNG-MUL-5 splat→`FreeEnergy::compose` as sole sparse-data confidence (~120).

### Invariants

Confidence-gated never frequency-gated (frequency alone = Mount Stupid) · Boole/Fréchet bound on conjunction confidence · no data ⇏ overconfidence (only FreeEnergy or floored-NaN may signal) · I-VSA-IDENTITIES (markers ≤32 identities, content in store) · AIKR `budget.quality` fanout cap · AGI-as-SoA (markers = column ops, not a new service) · decomposition not distance-cube. Folds into `elevation/homeostasis.rs` (MUL-L6) beside `evaluate_rung_shift`; does not fork.

---

## 2026-05-26 — rung-ladder-grounding-v1 (the most-obvious first grounding of the agichat gestell)

**Status:** PROPOSAL
**Confidence:** HIGH — deterministic integer/threshold logic, zero VSA in the decision path; cleanest possible first restore.
**Plan file:** `.claude/plans/rung-ladder-grounding-v1.md`
**Predecessors:** `E-AGICHAT-DIMENSION-CONTRACT` (afabefd), `E-I4-META-1`, `E-BATON-1`; shipped floor ndarray `SoaColumns` (42cb7123) + i4-32 unpack (8de1dcf8).
**Follow-on (planned, user-flagged):** `rung-mul-grounding-v1` — the **MUL fine-tuned into the ladder**: ladybug's 10-layer MUL (`MulSnapshot`) becomes the *trigger source* refining the ladder's coarse binary triggers into graded escalation (DK MountStupid → escalate; homeostasis Anxiety + allostatic-load → escalate; false-flow → escalate; gate-block reason → escalate). `elevation/homeostasis.rs` is already MUL-L6 — ladder + MUL co-finetune there.

### Scope

Ground agichat's **RungShift ladder** + **CollapseGate SD** as LE-contract types/logic on the SoA floor. The ladder was never inflated (ladybug-rs `rung.rs` is a faithful port) — the work is to express it as a bit-exact Pod and wire its triggers to grounded signals.

- **CollapseGate:** SD over candidate scores → `FLOW(<0.15)/HOLD/BLOCK(>0.35)`; SD = dispersion, not confidence.
- **RungShift:** rung 0-9, bands 0-2/3-5/6-9; triggers sustained-block(≥3) / predictive-failure(avg P<0.3 / window 5) / structural-mismatch → +1 (cap 9); tick-based cooldown.
- **Grounding:** `RungState` = 16-byte `#[repr(C)]` Pod (no `Vec` — fixed `[u8;5]` P-ring; tick cooldown; u8/i4-quantized scores) in a `SoaColumns` column; `evaluate_rung_shift` PURE (no `&mut` during compute) folded into `lance-graph-planner/src/elevation/` beside `homeostasis.rs`; SD via ndarray SIMD; `GateState` into `collapse_gate.rs`.
- **Hook:** RungLevel = the **R1-R9 dim-group** of the 33-TSV (`ThinkingStyleI4_32D`).

### Deliverables

D-RUNG-1 contract types (lance-graph-contract, ~150) · D-RUNG-2 pure ladder logic in `elevation/` (planner, ~200) · D-RUNG-3 `RungState` SoA column + tick update (~100) · D-RUNG-4 SD→GateState in `collapse_gate.rs` + rung→TSV-R1-R9 map (~120). Parity tests vs verbatim agichat semantics.

### Invariants

No `Vec`/alloc in hot Pod · no `&mut` during compute (pure evaluate, builder apply) · tick-based not wall-clock · integer rung (no float-resonance carrier — the de-grounding ladybug-rs did) · SD = dispersion not confidence · RungShift separate from SD.

---

## 2026-05-15 — cognitive-substrate-convergence-v1 (CSV — i4 mantissa + gapless baton + active inference)

**Status:** Active (PROPOSAL — awaits OQ-CSV-1..6 ratification before sprint-11 D-CSV-* spawn)
**Confidence:** HIGH on architecture; MED on i4-16D qualia per-dim assignment (OQ-CSV-1); HIGH on i4-mantissa NARS (PR-LL-1 already shipped equivalent in `nars_dispatch.rs`); HIGH on gapless-baton model
**Plan file:** `.claude/plans/cognitive-substrate-convergence-v1.md` (~46 KB, 18 sections)
**Predecessors:** `causaledge64-mailbox-rename-soa-v1` (PR #372), `neurosymbolic-rlvr-causal-curriculum-v1` (PR #373), PR-LL-1 (PR #375)

### Scope

Locks the architectural decisions made during sprint-10 + the post-sprint-10 cross-session A2A discussion (2026-05-15) before context dilution. Consolidates 7 design questions that converge into ONE substrate: CausalEdge64 v2 layout + QualiaColumn quantization + CollapseGate wire format + WitnessCorpus pointer + MUL evaluation + Σ-tier Rubicon orchestration + thinking-engine ↔ SoA reunification.

### The five compressions

1. **Encoding** — signed i4 mantissa family across NARS / Qualia / ThinkingAtom / direction
2. **Wire format** — discrete `Vec<(u16, CausalEdge64)>` baton tuples between mailboxes (no analog `Vsa16kF32` envelope)
3. **Addressing** — i4 payload IS its own CAM key (content = address; 16¹⁶ ≈ 1.8×10¹⁹ unique states)
4. **Temporal axis** — structural (chain-position + AriGraph anchor), not stored in edge
5. **Cycle driver** — entropy-driven (free-energy gradient), not request-driven

### Final CausalEdge64 v2 bit layout (plan §6)

```text
[0:23]  S/P/O palette indices  (3 × u8)
[24:39] NARS frequency + confidence  (2 × u8)
[40:42] Causal mask  (3b — Pearl 2³, IS the rung axis; counterfactual at 0b111 SPO)
[43:45] Direction triad  (3b)
[46:49] Inference mantissa  (4b SIGNED — direction × rule)
[50:52] Plasticity flags  (3b)
[53:58] W slot  (6b — discourse corpus root handle)  ← NEW
[59:60] Truth-band lens  (2b — 4 lens states incl. "13% ambiguous direction")  ← NEW
[61:63] Spare  (3b — sprint-12+ probe headroom)
Total   64b zero unused
```

### 12 deliverables (D-CSV-1..D-CSV-12) across sprints 11-13

| Phase | D-id | Title | Sprint | LOC | Risk |
|---|---|---|---|---|---|
| A | D-CSV-1 | `causal-edge` v2 layout per §6 | 11 | ~250 | LOW |
| A | D-CSV-2 | `QualiaI4_16D` type + f32 ↔ i4 migration helpers | 11 | ~180 | LOW |
| A | D-CSV-3 | InferenceType signed-mantissa expansion + absorb PR-LL-1 variants into canonical edge enum | 11 | ~120 | MED |
| A | D-CSV-4 | `CollapseGateEmission` wire format spec + impl | 11 | ~150 | LOW |
| B | D-CSV-5 | QualiaColumn `[f32; 18]` → `QualiaI4_16D` (5a sibling-column / 5b cutover) | 11 | ~400 | HIGH |
| B | D-CSV-6 | `WitnessCorpus` (CAM-PQ-indexed) replaces `SpoWitnessChain<32>` | 11 | ~600 | HIGH |
| B | D-CSV-7 | MailboxSoA integration: W-slot + plasticity accumulator + apply_edges | 11 | ~350 | MED |
| C | D-CSV-8 | MUL evaluation in integer SIMD (i4 × i4 → i8 products) | 12 | ~500 | MED |
| C | D-CSV-9 | 8-channel ↔ SPO-palette transcoder (Option R-3) at L3 commit | 12 | ~180 | LOW |
| C | D-CSV-10 | Σ-tier Rubicon-resonance dispatch in SigmaTierRouter | 12 | ~250 | MED |
| D | D-CSV-11 | Vertical streaming structs in ndarray (qualia.history, inference.trajectory, splat.evolve) | 13+ | ~700 | HIGH |
| D | D-CSV-12 | Splat shader op fleet on i4 substrate (splat_gaussian, score_*, emit_if_epiphany) | 13+ | ~800 | MED |

Total: ~4,480 LOC across 12 PRs. Cross-spec patches to sprint-10 W2/W3/W4/W5/W6/W7/W10/W11 specs estimated ~870 LOC (bundled into one sprint-11 prep PR).

### What this locks (vs prior plan)

- **Resolves sprint-10 meta-review CSI-1** (`.claude/board/sprint-log-10/meta-review.md`) with the definitive v2 bit layout per §6
- **Resolves dual-CausalEdge64 finding (E-META-7)** via Option R-3 transcoder at L3 commit boundary
- **Locks the i4 substrate family** unifying qualia + NARS mantissa + ThinkingAtom + direction into one quantization vocabulary
- **Locks gapless-baton wire format** — no analog envelope between mailboxes; `Vsa16kF32` narrows to intra-tier Markov + crystal carrier + grammar bind/unbind testing
- **Locks MailboxSoA semantics** as spatial-temporal meaning accumulators, not channels
- **Locks Σ-tier Rubicon-resonance orchestration** — F-gradient driver, not request-response
- **Locks active-inference cycle driver** — "can't stop thinking" per CLAUDE.md doctrine; entropy-of-state IS the dispatch trigger

### Open questions (6) requiring user ratification

1. **OQ-CSV-1** — Qualia 16D per-dim assignment (BLOCKS D-CSV-2): proposed layout in plan §7.2 needs `qualia-engineer` agent cross-check
2. **OQ-CSV-2** — W-slot width 6 vs 8 bits (BLOCKS D-CSV-1): 6=64 corpora generous, 8=256 corpora for multi-tenant SaaS
3. **OQ-CSV-3** — Spare bits reserved vs pre-allocated (non-blocking): default reserved
4. **OQ-CSV-4** — QualiaColumn migration phasing (BLOCKS D-CSV-5): default sibling-then-cutover (lower risk)
5. **OQ-CSV-5** — Pre-computed Magnitude (Staunen×Wisdom) column vs on-demand (non-blocking): default on-demand
6. **OQ-CSV-6** — Σ10 Rubicon threshold Jirak-derived vs hand-tuned (BLOCKS D-CSV-10 sprint-12): hand-tuned acceptable per `I-NOISE-FLOOR-JIRAK` if TECH_DEBT documented

### Cross-references

- 12 sprint-10 specs at `.claude/specs/` (W1-W12); 11 require small spec patches per plan §12
- 8 sprint-10 knowledge docs at `.claude/knowledge/causal-edge-64-*.md`, `spo-*.md`, `ogit-*.md`, `cognitive-shader-driver-*.md`, `splat-*.md`
- Meta-review at `.claude/board/sprint-log-10/meta-review.md` — CSI-1 resolved by this plan's §6
- PR #375 PR-LL-1 — Intervention/Counterfactual variants already in `nars_dispatch.rs`, this plan absorbs them into canonical edge enum
- PR #379 — 4-branch retirement (orphan sweep) cleared the pre-condition

---

## 2026-05-14 — neurosymbolic-rlvr-causal-curriculum-v1 (LL-CURRICULUM)

**Status:** Active (PROPOSAL — curriculum landed, 5-PR roadmap ratification pending §7 OQs)
**Confidence:** High (composition of published methods + existing substrate; no novel research)
**Plan file:** `.claude/knowledge/neurosymbolic-rlvr-causal-curriculum-v1.md`
**Predecessor:** `causaledge64-mailbox-rename-soa-v1` (PR #372 — landed)

### Scope

8-paper curriculum + 5-PR implementation roadmap for the stack's learning layer. Composes Schölkopf-style structural causal models, MIT-style Bayesian program learning, Solar-Lezama × Tenenbaum neurosymbolic dispatch (LINC), and DeepSeekMath-style RLVR into one substrate that turns the existing `Think` struct (post-PR #372) into a self-improving system.

### What this composes

- **Causal de Finetti** (Guo+Schölkopf 2022, arXiv:2203.15756) → AriGraph SPO-G grouping doctrine
- **LPN** (Bonnet 2024, arXiv:2411.08706) → `StyleVectors` test-time gradient adaptation
- **LINC** (Olausson+Solar-Lezama+Tenenbaum 2023, arXiv:2310.15164) → Σ9-Σ10 EPIPHANY classical-prover dispatch
- **Executable Counterfactuals** (Vashishtha 2025, arXiv:2510.01539) → Pearl 2³ trainable verbs + RL>SFT for OOD
- **Conformal CFG** (Farzaneh 2026, arXiv:2601.20090) → calibrated counterfactual sets for MedCare-rs / q2 safety
- **TextGrad** (Yuksekgonul 2024, arXiv:~2406.07496) → closed-loop style optimizer (textual gradient)
- **Opt-Sym** (Yeo+Solar-Lezama 2026) → symbolic-space adaptive data generation
- **GRPO/DeepSeekMath** (Shao 2024, arXiv:2402.03300) → RLVR trainer algorithm

### 5-PR sequencing (this curriculum doc is governance only; the 5 implementation PRs follow)

| # | Scope | LOC | Risk |
|---|---|---|---|
| PR-LL-1 | NARS Intervention/Counterfactual InferenceType variants + AriGraph::intervene_on | ~200 | Low (additive to enum) |
| PR-LL-2 | ICM-invariance BindSpace column + `lance-graph-planner::data_gen` (Opt-Sym generator) | ~800 | Med (new SoA column + new module) |
| PR-LL-3 | Hybrid TextGrad/LPN `style_synthesize` (numerical + textual gradient on StyleVector) | ~400 | Med (closes Gap 1) |
| PR-LL-4 | `crates/lance-graph-trainer/` (GRPO loop, candle/burn-backed) | ~800 | High (new training crate, ~2 weeks prep work) |
| PR-LL-5 | `crates/linc-bridge/` (Z3 prover + conformal CFG wrap) | ~600 | Med (new crate, external dep on z3-rs) |

Sequential: each PR is a precondition for the next. PR-LL-4 requires ~2 weeks of separate Qwen3-head-via-candle prep work before fan-out.

### Closes / unblocks

- `THINKING_ORCHESTRATION_WIRING.md` **Gap 1** (Contract Not Consumed — 12 vs 36 ThinkingStyle) → PR-LL-3 learns the missing 24 from runtime trajectories
- `THINKING_ORCHESTRATION_WIRING.md` **Gap 4** (Elevation not connected) → SigmaTierRouter consumes PR-LL-3's free-energy gradient as elevation signal
- **Pearl 2³ named-but-not-dispatched** → PR-LL-1 makes intervene/counterfactual first-class verbs
- **L4 planner shell empty** → PR-LL-5 fills with LINC dispatch + conformal calibration
- **TD-LEARNING-LOOP-MISSING** (implicit; no doc exists for the unwired GRPO trainer) → PR-LL-4

### Blast radius

- **New crates:** `lance-graph-trainer` + `linc-bridge` (~1400 LOC together)
- **Crates modified:** `lance-graph-planner` (data_gen + style_synthesize modules), `causal-edge` (Intervention/Counterfactual variants), `lance-graph-contract` (StylePoolProvider trait per OQ-LL-4)
- **Zone 3 surface UNCHANGED**
- **External deps added:** `z3-rs` (PR-LL-5), `candle` or `burn` (PR-LL-4) — both gated behind feature flags
- **ndarray side:** UNCHANGED (the curriculum stays on the thinking-side of the doctrinal split)

### Open Questions (6 — ratify before sprint fan-out)

OQ-LL-1 reward shape (graded NARS confidence vs binary) · OQ-LL-2 TextGrad optimizer location (local Qwen3 vs frontier API) · OQ-LL-3 prover choice (Z3 vs Prover9 vs HOL Light) · OQ-LL-4 style-pool location (contract vs separate) · OQ-LL-5 ICM-invariance update protocol · OQ-LL-6 Σ-tier-as-difficulty probe (hot-path latency)

### Iron rule compliance

| Rule | Status |
|---|---|
| I-SUBSTRATE-MARKOV | All synthesized trajectories pass Chapman-Kolmogorov test in PR-LL-2 verify step |
| I-NOISE-FLOOR-JIRAK | PR-LL-5 conformal calibration uses Jirak-derived bounds, not classical Berry-Esseen |
| I-VSA-IDENTITIES | `style_synthesize` produces identity fingerprints; content stays in YAML registries |
| I1 BindSpace read-only | `IcmInvarianceColumn` writes go through `CollapseGate::bundle` |
| Method-on-carrier | All 4 new capabilities are methods on existing carriers |
| AGI-as-glove SoA | Synthesized styles land in `StyleColumn` extension; no new layer |

---

# Integration Plans — Versioned Index

> **APPEND-ONLY.** Every integration plan ever authored for this
> workspace, versioned, with status. New plans append to the top
> as new entries. Superseded plans stay — they are the design arc.
>
> Governance: same rule as `PR_ARC_INVENTORY.md`. The **Status**
> field is the only mutable field per entry. Supersedure is marked
> by adding a new top entry that references the prior version; the
> prior entry is NOT deleted.

---

## APPEND-ONLY RULE

1. **New plans PREPEND** a new section at the top.
2. **Old plan entries are IMMUTABLE** except the **Status** line.
3. **Supersedure:** if plan vN is replaced by vN+1, prepend a new
   entry for vN+1 that cites vN; update vN's **Status** to
   "Superseded by vN+1".
4. **Corrections** to plan scope during its lifetime: append a
   `**Correction (YYYY-MM-DD):**` line to the entry; do not edit
   the original scope line.
5. **Retire but never delete.** When a plan is complete or
   abandoned, update Status and move on. The entry stays.

**Per-entry format:**

- **Plan name + version**
- **Author + date**
- **Scope** — one-sentence goal (immutable)
- **Path** — workspace file location
- **Deliverables** — D-id list (immutable)
- **Status** — **mutable**: Active / Shipped / Superseded / Deferred / Abandoned
- **Confidence** — **mutable**: Working / Partial / Broken — see PR #N


---

## causaledge64-mailbox-rename-soa-v1 — CausalEdge64 mailbox + sparse-rename SoA composition (authored 2026-05-14)

- **Plan:** `.claude/plans/causaledge64-mailbox-rename-soa-v1.md`
- **Author + date:** main thread (Opus 4.7 1M), 2026-05-14, branch `claude/resolve-pr-369-conflicts-ozMXd`.
- **Status:** Active (draft, pre-execution).
- **Scope:** Compose 5 already-authored plans + Σ10 Rubicon doctrine + 1 genuine ndarray-side gap into a single substrate where ractor mailboxes carry CausalEdge64 emissions, share BindSpace via zero-copy views, communicate cross-compartment via SPOW witnesses persisted to AriGraph SPO-G quads, and rename architectural identities (OGIT domain / witness palette / thinking style / truth) into 5-8 bit physical slots via session-ephemeral `AttentionMask` rename SoA. Result: ownership-typed reasoning compartments with compile-time UB-impossibility, ~1.5 KB per compartment, supporting ~24K parallel thoughts at 200ns cycle speed across ≤32 active OGIT domains.
- **Deliverables (immutable, 9 D-ids across 7 PRs):**
  - D-CE64-MB-1 — CausalEdge64 v2 layout extension (G:5, W:6, truth:2 reclaim from reserved 13 bits) in `crates/causal-edge/`
  - D-CE64-MB-2 — PAL8 round-trip regression test (v1 ↔ v2 binary compat)
  - D-CE64-MB-3 — NarsTables LUT regression test (key-bearing bits 0-50 unchanged)
  - D-CE64-MB-4 — `AttentionMask` SoA + LRU eviction + broadcast notifications in `crates/par-tile/`
  - D-CE64-MB-5 — `AttentionMaskActor` ractor singleton wrapping rename tables
  - D-CE64-MB-6 — Property tests for rename round-trip + LRU + eviction broadcast
  - D-CE64-MB-7 — `MailboxSoA<N>` + lifecycle methods (`push_row`, `dispatch_cycle`, `drop_row`) in `crates/par-tile/`
  - D-CE64-MB-8 — `BindSpaceView<'_>` with row-range + column-mask filter (zero-copy borrow into shared `Arc<BindSpace>`)
  - D-CE64-MB-9 — Property tests for spawn-dispatch-prune + XOR-cancel + plasticity counter + intent gate strictness
- **PR sequencing (7 PRs):**
  - PR-CE64-MB-1: `par-tile` crate apex (~1500 LOC, new crate, no consumers yet)
  - PR-CE64-MB-2: CausalEdge64 v2 layout (~400 LOC, binary compat critical)
  - PR-CE64-MB-3: BindSpace Columns E/F/G/H per `bindspace-columns-v1` Phase 2 (~800 LOC)
  - PR-CE64-MB-4: SPO-G quad mode + ghost-edge persistence in AriGraph per `ogit-g-context-bundle-v1` D-OGIT-G-1 (~600 LOC)
  - PR-CE64-MB-5: MailboxSoA + AttentionMaskActor cross-crate wiring (~1200 LOC)
  - PR-CE64-MB-6: SigmaTierRouter + cycle-speed InMemoryMailbox backing + Σ10 Rubicon dispatcher (~1500 LOC, new dispatcher, replaces ad-hoc paths)
  - PR-CE64-MB-7: Bevy `NdarrayCullPlugin` proof plugin (~500 LOC bevy side)
- **Composes (deps):** `bindspace-columns-v1` (Phase 2 implementation) · `oxigraph-arigraph-cognitive-shader-soa-merge-v1` (SPOW §8 + Gaussian splat §9 + 64²/256²/4096² planes) · `ogit-g-context-bundle-v1` (D-OGIT-G-1 SPO-G u32 slot) · `pr-g2-ractor-supervisor` (Tokio shape shipped #366 S7-W3) · `pr-j-1-int4-32d-atoms` (cold-start K-NN fallback) · `thought-cycle-soa-awareness-integration-v1` (AwarenessPlane16K / GrammarMarkovLens64 / ReasoningWitness64 / ThoughtCycleSoA factoring) · `tetrahedral-epiphany-splat-integration-v1` (Gaussian splat integration) · `jc-pillars-runtime-wiring-v1` (JC Pillar 10/11 math kernels).
- **Doctrine anchors:** Σ10 Rubicon Tier Architecture (`linguistic-epiphanies-2026-04-19.md` E21 — 10 tiers × edge-type × Pearl rung × theta mode); VSA switchboard three-layer architecture (`.claude/knowledge/vsa-switchboard-architecture.md`); lab-vs-canonical-surface (`.claude/knowledge/lab-vs-canonical-surface.md` — Wire DTO Zone 3 only); encoding-ecosystem (`.claude/knowledge/encoding-ecosystem.md` — palette/CAM-PQ/HHTL cascade roles).
- **Closes / unblocks:**
  - PR #355 deferred Tier B: FIX-4 (codebook_index bit-collision via 256² PaletteSemiring binning), FIX-5 (`trust_below_floor` wiring test via Column H landing), per-row `BindSpace.context_ids` for `driver.rs:311` (Column H = `TypeColumn: EntityTypeId u16`).
  - `THINKING_ORCHESTRATION_WIRING.md` Gap 1 (Contract Not Consumed — 12 vs 36 ThinkingStyle) via AttentionMask 8-bit-slot rename collapse.
  - `THINKING_ORCHESTRATION_WIRING.md` Gap 3 (JIT pipeline never executed end-to-end) — compartment-spawn consumes `KernelHandle` from `lance-graph-planner::strategy::jit_compile`.
  - `THINKING_ORCHESTRATION_WIRING.md` Gap 4 (Elevation not connected to execution) — SigmaTierRouter IS the runtime elevation policy.
  - TD-INT4-32D-ATOMS-6 (cold-start proximity) — OQ-4 K-NN fallback path.
  - TD-THINKING-ENGINE-UNWIRED-1 (582 KB cognitive substrate dormant) — `BindSpaceView` references resolve thinking-engine encode/decode + lens stack on demand.
  - Type-duplication debt (TrustTexture 4 copies, ThinkingStyle 4 copies) — via lens-collapse + 8-bit-slot rename.
- **Iron rule compliance:** I-SUBSTRATE-MARKOV preserved (Vsa16kF32 retreats to single-cycle Markov bundle; cumulative state moves to AriGraph SPO-G + CausalEdge64); I-NOISE-FLOOR-JIRAK noted as σ-threshold OQ at sign-off; I-VSA-IDENTITIES strengthened (Vsa16kF32 no longer universal-carrier means content-bundling temptation is removed); I1 preserved (CollapseGate single point of mutation); method-on-carrier discipline preserved (no new free functions).
- **Open design questions (OQ-1 through OQ-8 in §11):** Σ-tier banding policy (OQ-1), ghost-edge NARS decay vs fixed-rung (OQ-2), plasticity granularity (OQ-3), INT4-32D cold-start wiring (OQ-4), rayon vendor decision (OQ-5), Vsa16kF32 final residence (OQ-6), AwarenessColumn sizing (OQ-7), SpoWitness shape variants (OQ-8).
- **Confidence (2026-05-14):** Pre-execution. Architecture is composition of named-and-reviewed pieces, not new invention. Risk concentrates in §3 CausalEdge64 bit-layout reclaim (must not break PAL8 serialization or NarsTables LUT layout — explicit regression tests D-CE64-MB-2 + D-CE64-MB-3 gate the merge).
- **Cross-PR refs:** PR #355 (Pillar 0 + cascade columns SHIPPED), PR #366 (sprint-7 + Tokio ractor shape SHIPPED), PR #369 (Tier-A close + lance_cache schema bump SHIPPED), PR #370 (schema versioning + cfg(miri) bypasses + Miri sweep — in-flight on `claude/resolve-pr-369-conflicts-ozMXd` branch).
- **Blast radius (§10):** New code in 5 crates (par-tile NEW + causal-edge / cognitive-shader-driver / lance-graph-supervisor / lance-graph::arigraph extensions). Zone 3 surface (postgrest / drain / grpc / supabase-realtime) completely unchanged. `lance-graph-callcenter` Zone-2 surface unchanged except `CallcenterSupervisor` gains `SigmaTierRouter` sub-actor. **Supabase realtime transcode logic complemented, not retired.**
- **Recursive-eyes acknowledgments:** 3rd pair (bevy session — diamond dep graph + Slice↔Plane bridge + NdarrayCullPlugin proof-first); 4th pair (semantic naming over shape, `MultiLaneColumn` already named, 5-Layer Stack already named); 5th pair (Vsa16kF32 single-purpose correction, two-shape ractor framing, INT4-32D as North Star); 6th pair (ephemeral BindSpace + role-as-mailbox + space-time-collapse + external-intent gate + Ractor-SoA + Think-as-reference); 7th pair (CausalEdge64-as-emission-carrier + truth-collapse + 24K parallel thoughts via 32-slot session-ephemeral sparse rename + 12/34/144 hot-context pattern + zone-naming clarification).

---

## 2026-05-13 — Status correction: `super-domain-rbac-tenancy-v1` Tier A nearly complete; follow-up PR + Tier B+ harvest

- **Plan:** `.claude/plans/super-domain-rbac-tenancy-v1.md` (§1-§19, ~1387 lines)
- **Source PR (merged):** [`AdaWorldAPI/lance-graph#363`](https://github.com/AdaWorldAPI/lance-graph/pull/363) — D-SDR-1 + D-SDR-2 + spec + Codex P2 canonical-name fix; merged at sha `421e71e`, 2026-05-13 07:24Z.
- **Working branch:** `claude/lance-datafusion-integration-gv0BF` (5 commits ahead of `main` post-#363; **follow-up PR not yet opened**).
- **Status:** Active.
- **Tier A (D-SDR-1..5):** D-SDR-1+2 SHIPPED via #363; D-SDR-3 (`2c3e87d`, family codebook) + D-SDR-4 (`1d0157f`, merkle audit) + D-SDR-5 (`dc9e081`, wired authorize_*) committed but unmerged. 96/96 lib tests green; clippy `-D warnings` clean.
- **Consumer wirings:** `medcare-rs` commit `31e999b` + `smb-office-rs` commit `342f601` local, both unpushed.
- **Tier B onward:** NOT STARTED. D-SDR-6 + D-SDR-7 blocked on `AdaWorldAPI/OGIT` MCP scope. D-SDR-27 column inventory blocked on `AdaWorldAPI/MedCare` + `MedCareV2` MCP scope. D-SDR-35..39 unblock LanceProbe M2-M6 in medcare-rs.
- **Spec refinements absorbed (§13-§19):** D-SDR-5 composes onto shipped `PolicyRewriter` chain (~30% LOC reduction lever); §18 collapsed Tier F from ~12 nominal items to **5 endpoints + 1 reduced import tool** (~700 LOC). The "3DES" is broken-single-DES (128-bit truncated, ECB-equivalent, zero IV) → Argon2 backfill on login replaces AES-GCM rewrap. MedCareV2 is overlay-only; LanceProbe IS the drift bridge.
- **Build invariants (§19):** rust 1.94.1 stable; `lance =4.0.0`; `lancedb 0.27.2`; `ndarray::simd` canonical SIMD path; `cargo clippy -- -D warnings` merge gate.
- **Companion docs:** `.claude/handovers/2026-05-13-0852-d-sdr-tier-a-complete-tier-b-and-beyond-pending.md` (formal status), `.claude/handovers/2026-05-13-0855-brainstorm-arc-synthesis.md` (the brainstorming arc + verdicts + outlook + priority-ordered next steps).
- **Scrubbed transcripts:** `.claude/transcript/` (79 jsonl main-window-only, 15 MB raw + 4.5 MB zip, 2026-05-01 → 2026-05-13).
- **Resolves ledger rows:** D-SDR addressing layer adds 4 new contract modules (`unified_bridge`, `super_domain`, `family_table`, `unified_audit`) to `lance-graph-callcenter`; updates `CONTRACT-INV-1` (stale Contract Inventory in `LATEST_STATE.md`) pending the follow-up PR's hygiene update.
- **Next deliverables (priority ordered):** (1) follow-up PR for D-SDR-3..5 + governance hygiene + consumer-side push; (2) self-contained D-SDR-13 (HKDF per super-domain), D-SDR-17 (hard-lock matrix), D-SDR-10 (`JsonLinesAuditSink`), D-SDR-14 (audit replay schema); (3) Tier F harvest D-SDR-18+19 (`MetaBridge` extraction); (4) LanceProbe wiring D-SDR-35..39 once MCP scope expands.

---

## palantir-parity-cascade-v2 — Foundry/Gotham parity capstone + DTO ladder (authored 2026-05-07)

- **Plan:** `.claude/plans/palantir-parity-cascade-v2.md`
- **Companion knowledge:** `.claude/knowledge/soa-dto-dependency-ledger.md` (the SoA DTO entropy ledger; ships with this plan).
- **Author + date:** main thread (Opus 4.7 1M), 2026-05-07 (immediately after PR #352 merge).
- **Status:** Active.
- **Scope:** Integration capstone over 4 prior Foundry parity docs (`q2-foundry-integration-v1`, `lf-integration-mapping-v1`, `foundry-consumer-parity-v1`, `medcare-foundry-vision`) and v1 cascade Pillar 0. **Pillar 0 carry-forward**: Foundry parity IS SoA-as-canon parity — Column H (`EntityTypeId: u16`, PR #272 SHIPPED) is already the Foundry Object Type bridge; v2 just makes the SoA carry the Foundry-equivalent shape, NOT duplicate the table set. **DTO ladder finding (2026-05-07 audit)**: `StreamDto`, `ResonanceDto`, `BusDto` all live in `thinking-engine::dto.rs` (Tiers 0/1/2), upstream of contract. 22 DTOs classified across 3 buckets: 9 bare-metal, 7 SoA-glue, 6 bridge-projection (3 OPEN re-classifications). **Business Logic ↔ Thinking-style ↔ OGIT triangle**: each business operation has 3 faces (`thinking_style: ThinkingStyle` dispatch, `ogit_verb: TTL`, `ogit_entities[]: TTL`); v2 D-PARITY-V2-2 ships the routing table.
- **Originating context:** main-thread requests 2026-05-07: (a) updated roadmap with Foundry/Gotham parity; (b) SoA DTO dependency-graph / entropy ledger to classify bare-metal vs SoA-glue (StreamDto, BusDto, ResonanceDto); (c) cognitive-shader-driver internal vs lance-graph-callcenter external O(1) mapping; (d) Business Logic Thinking-style OGIT mapping later.
- **Resolves ledger rows:** none directly. **Hardens** v1 D-CASCADE-V1-7 (codec cascade column population) via the explicit ledger entry tracking the "OPEN" status of each cascade column.
- **Branch:** `claude/create-graph-ontology-crate-gkuJG`. PR target: `AdaWorldAPI/lance-graph` base=`main`.
- **Confidence (2026-05-07):** Pre-execution. Pillar 0 carry-forward is right per existing PR #272 (Column H is the bridge already). Top-3 ranked: D-PARITY-V2-1 (DTO ledger — ships with this plan), D-PARITY-V2-2 (triangle ledger — ships with this plan), D-PARITY-V2-3 (BusDto bridge into engine_bridge.rs).
- **Cross-plan deps:** v1 D-CASCADE-V1-2 (`SchemaPtr.context_id`) → v2 D-PARITY-V2-4 (`Schema::ObjectView`); v1 D-CASCADE-V1-7 (codec cascade columns) → v2 D-PARITY-V2-12 (`SchemaPtr.thinking_style`); v5 D-9 (`MulThresholdProfile`) → v2 D-PARITY-V2-12 (column extension).
- **Foundry parity status snapshot:** SHIPPED — Column H (PR #272), audit trail, RBAC/RLS, PostgREST. IN PROGRESS — Q2 cockpit. QUEUED — LF-12 Pipeline DAG, LF-20 FunctionSpec, LF-22/23 ObjectView/Notification, LF-50 ModelRegistry.
- **Out of v2 scope:** CRDT scenario branching (Column F already exists; UI affordance is v3), Foundry Marketplace/Compass, Foundry Code Repositories, Vertex/Workshop UX (covered by `q2-foundry-integration-v1`), Foundry-export-format ingest.

---

## ogit-cascade-supabase-callcenter-v1 — OGIT SPO-G + Supabase realtime + Zone 1/2/3 (authored 2026-05-07)

- **Plan:** `.claude/plans/ogit-cascade-supabase-callcenter-v1.md`
- **Author + date:** main thread (Opus 4.7 1M), 2026-05-07.
- **Status:** Active.
- **Scope:** 15 deliverables across `lance-graph-callcenter`, `lance-graph-ontology`, AdaWorldAPI/OGIT (extension fork), and a future `lance-graph-rdf` consumer. Pillar 0 (the holy-grail click): `OntologyRegistry` IS the SoA; per-domain schema (Healthcare, WorkOrder, SMB, CallCenter, Medical) IS the DTO + name→row index. Codec cascade per row: identity Vsa16kF32 → CAM-PQ 6 B → Base17 34 B → palette key 4 B → Scent 1 B → qualia/meta/edge columns. Every step O(1). Pillar 1: OGIT as universal SPO-G lingua franca with `ontology_context_id: u32` per named graph. Pillar 2: Zone 1 (BindSpace, no Serialize) / Zone 2 (Arrow scalar membrane, BBB invariant) / Zone 3 (Supabase RPC, REST, transcode — the only emission point). Pillar 3: smb-bridge + medcare-bridge collapse to 2-line projections over `OntologyRegistry::enumerate(ns)`. Pillar 4: BioPortal arsenal — 10 namespace stubs under `OGIT/NTO/Medical/{ICD10CM,RxNorm,LOINC,FMA,RadLex,SNOMED,MONDO,HPO,DRON,CHEBI}/` carrying provenance + license + size, with full ingestion gated on `lance-graph-rdf-fma-snomed-v1`.
- **Originating context:** main-thread question 2026-05-07: *"should the lance-graph-ontology be the SoA and the schema the DTO + index?"* — answered YES, with the codec cascade chain making it content-addressable through every encoding tier (the holy grail). User-supplied references: `MedCare-rs/.MYSQL/Struktur.sql` (104 tables, 5 dominant prefixes) and `MedCare-rs/releases/tag/bioportal-ontologies-2026-05-05` (25 bundles, ~2.4 GB).
- **Resolves ledger rows:** none directly. **Hardens** v5's D-9 (`MulThresholdProfile` becomes `ontology_context_id`-aware, so medical thresholds are stricter than callcenter thresholds). **Locks down** the BBB membrane doctrine from `callcenter-membrane-v1.md` § 10.9 with a `cert-officer` static check (D-CASCADE-V1-1).
- **Branch:** `claude/create-graph-ontology-crate-gkuJG` (continues the v4/v5 thread). PR target: `AdaWorldAPI/lance-graph` base=`main`. OGIT-fork PRs land under the same branch on the OGIT-fork side.
- **Confidence (2026-05-07):** Pre-execution. Pillar 0 is the only architectural commitment that admits no rollback — and it is right per the existing `LazyLock<&OntologyRegistry>` pattern in `lance-graph-ontology/src/bridges/`. Top-3 ranked: D-CASCADE-V1-1, D-CASCADE-V1-2, D-CASCADE-V1-3 (no upstream blockers).
- **Cross-plan deps:** v5 D-9 (`MulThresholdProfile`), `lance-graph-rdf-fma-snomed-v1` (`SemanticQuad`), `supabase-subscriber-v1` (DM-4 watcher / DM-6 drain), `callcenter-membrane-v1` § 10.9 (BBB iron rule).
- **Out of v1 scope (deferrals):** full SNOMED CT import (license-gated; BioPortal release ships only 666 KB partial), full DRON / CHEBI import (size unclear-payoff; revisit after D-CASCADE-V1-11 measures cascade), n8n-rs / crewai-rust consumption of new SoA columns (separate plan), bgz-tensor attention layer integration (orthogonal).

---

## lance-graph-ontology-v5 — post-merge follow-ons (authored 2026-05-07)

- **Plan:** `.claude/plans/lance-graph-ontology-v5.md`
- **Author + date:** integration-lead (Opus 4.7 1M), 2026-05-07
- **Status:** Active
- **Scope:** Picks up where v4 (`claude/create-graph-ontology-crate-gkuJG`, OGIT#1 merged) left off. 15 deliverables ranked by leverage / cost: D-ONTO-V5-1 (dcterms:source provenance, closes TTL-PROBE-5), D-ONTO-V5-2 (`arigraph::SpoBridge::promote_to_spo`, closes SPO-1), D-ONTO-V5-3 (Healthcare TTL transcode), D-ONTO-V5-4 (smb-ontology export-only, NOT migration — brutal-honest reversal, ratified by main thread 2026-05-07), D-ONTO-V5-5 (q2 TTL transcode), D-ONTO-V5-6/7 (MySQL/MSSQL `SchemaSource` impls), D-ONTO-V5-8 (customer admin form, owned by woa-rs surface), D-ONTO-V5-9 (ontology-aware MUL trust thresholds — registry as namespace-keyed lookup), D-ONTO-V5-10 (callcenter-bridge, deferred until SUBJECT-DTO-1 lands), D-ONTO-V5-11 (woa-rs 80/20 binary cut), D-ONTO-V5-12 (MUL publishers — Brier/damage/sandbox), D-ONTO-V5-13 (hydration parallelism), D-ONTO-V5-14 (Lance dictionary load probe), D-ONTO-V5-15 (in-memory → Lance-backed cutover).
- **Originating context:** v4 OGIT#1 merge (15 entities + 12 verbs in `NTO/WorkOrder/`, master); 36 ontology tests pass; cognitive-shader-driver wired (read-only registry attachment).
- **Resolves ledger rows:** TTL-PROBE-5 (D-ONTO-V5-1), SPO-1 (D-ONTO-V5-2 70+245). Partial leverage on MUL-ASSESS-1 (registry as namespace-keyed threshold table). No leverage on TRUST-1 / FLOW-1 / COMPASS-1 / PARSER-1 (out of scope; the ontology crate has no influence on enum consolidation or the cypher cold/hot split).
- **Branch:** `claude/onto-v5-<D-id>` per deliverable; OGIT-fork PRs per namespace transcode. Upstream `almatoai/OGIT` is never PR'd (ratified 2026-05-07).
- **Confidence (2026-05-07):** Pre-execution. Plan reviews v4's outputs as FINDING-grade and v5's deferrals as honestly-deferred (not punted). Next-3 ranked: D-ONTO-V5-1, D-ONTO-V5-9, D-ONTO-V5-2.
- **Cross-ref:** `.claude/RECON_ONTOLOGY_CRATE.md`, `.claude/DECISION_SPO_ARIGRAPH.md`, `.claude/knowledge/ontology-registry.md`, `sql-spo-ontology-bridge-v1.md` (partially superseded), `foundry-roadmap-unified-smb-medcare-v1.md` (adjacent).
- **Ratifications (main-thread, 2026-05-07):** Q1 smb-ontology export-only — RATIFIED (consistent with v4 "preserved as native fallback"; not a contradiction). Q2 D-9 above D-2 ordering — RATIFIED (registry has zero behavioral consumer until V5-9 lands; SPO L1/L2 cache works without the bridge fn today). Q3 `MulThresholdProfile` location — RATIFIED in `lance-graph-contract` (zero-dep canonical home; co-located with `MulAssessment`). Q4 OGIT-fork upstream PR rule — RATIFIED (AdaWorldAPI/OGIT extension fork only; never PR back to almatoai/OGIT).

---

## splat-osint-ingestion-v1 — Splat contract + EWA OSINT bridge (authored 2026-05-06)

- **Plan:** `.claude/plans/2026-05-06-splat-osint-ingestion-v1.md`
- **Author + date:** Claude (for Jan), 2026-05-06
- **Status:** Active (PR 1+2 of 6 in flight)
- **Scope:** SPLAT-1 ledger row Aspirational -> Wired (x1). Materialise SplatChannel/CamPlaneSplat/SplatPlaneSet/CamSplatCertificate in lance-graph-contract; demonstrate EWA-sandwich Sigma-push-forward as neo4j-edge-traversal substitute via crates/jc/examples/osint_edge_traversal.rs.
- **Originating question:** q2 PR #35 review
- **Resolves ledger rows:** SPLAT-1 (entropy 4 -> 2, Aspirational -> Wired stage 1).
- **Branch:** claude/splat-osint-ingestion
- **Confidence (2026-05-06):** Working (math certified by Pillar 6 PR #289).

---

## v1 — Grammar + Foundry Follow-up (authored 2026-04-29)

**Author:** main thread (Opus 4.7), session 2026-04-29
**Status:** Active
**Scope:** Wire the stubs and scaffolds shipped in PRs #275-#283 to existing tissue. Six explicit `stub`/`skeleton`/`placeholder`/`unimplemented!` markers in the merged code (verified by grep) name what remains. 13 PRs across two parallel tracks (6 Foundry + 6 Grammar) sharing one keystone (LF-12 Pipeline DAG). All deliverables target `main` directly; no stacking PRs (avoids the merge-order orphaning that bit #281/#283 → #284/#285).
**Path:** `.claude/plans/grammar-foundry-followup-v1.md`
**Deliverables:** PR-S1 (Pipeline DAG keystone), PR-F1..F6 (Foundry: PolicyRewriter UDF wrap, Encrypt+DP, Lance audit, PostgREST dispatch, audit_from_plan, dn_path scent), PR-G1..G6 (Grammar: Triangle causality, Disambiguator wiring, ContextChain fp, verb_table seed, AriGraph unbundle, Animal Farm real run).
**Cross-refs:**
- `lf-integration-mapping-v1.md` — LF-12 keystone rationale (PR-S1)
- `foundry-roadmap.md` — original PR-1..PR-5 (PR-1/PR-2 shipped as #278/#280; PR-3..PR-5 ship as PR-F1..F4 here)
- `integration-plan-grammar-crystal-arigraph.md` — original AriGraph follow-up (now ships as PR-G5)
- `grammar-landscape.md` — case inventories that PR-G4 consumes
**Open decisions:** (1) PR-F2 encryption key management (KMS? in-process? user-supplied?); (2) PR-G6 Animal Farm text licensing; (3) PR-F6 bgz-tensor → callcenter dep; (4) PR-G4 ownership.

---

## v1 — Super-Domain RBAC + Multi-Tenancy (authored 2026-05-13)

**Author:** main thread (Opus 4.7 1M), session 2026-05-13 (branch `claude/lance-datafusion-integration-gv0BF`)
**Status:** Active
**Scope:** 4-level addressing hierarchy (meta-anchors → super domain → OGIT basin → within-basin slot) with explicit byte-sized DTOs, RBAC + multi-tenant Chinese walls wired onto the super-domain boundary. 6 bytes per row (4-byte `TenantId` + 2-byte `OwlIdentity`), inline per-family codebook with label+schema+verbs, single masked DataFusion predicate enforces tenant + super-domain + role + slot in one vector pass. Foundry-parity selling point at the enforcement surface, sub-microsecond hot path. Locks the 2-consumer ticket-system constraint (`hiro-rs` absorbs OSLC-* off-label, `hubspot-rs` is fresh basin) and collapses 4 OSLC-* namespaces into a single Hiro basin with provenance lineage.
**Path:** `.claude/plans/super-domain-rbac-tenancy-v1.md`
**Deliverables:** D-SDR-1..D-SDR-12 (Tier A DTOs / Tier B TTL namespaces / Tier C consumer crates / Tier D compliance + audit / Tier E cross-tenant federation Phase 2)
**Substrate:** Builds on shipped `lance-graph-ontology::namespace::SchemaPtr`, `bridges::OgitBridge` + `BridgeFromRegistry`, `holograph::dntree::WellKnown` (promoted to `SuperDomain` enum), `lance-graph-callcenter::dn_path::DnPath` compression chain, `bgz-tensor::HhtlDEntry` bit-packed-hierarchy pattern, `lance-graph-contract::cam` CAM-PQ codec contract.
**Cross-ref:** `palantir-parity-cascade-v2.md` (this spec adds the enforcement surface), `lance-graph-ontology-v5.md` (this spec sits above v5; v5 unchanged), `GLUE_LAYER_OGIT_TO_OWL_SPEC.md` (source for OWL property characteristics bitfield).
**Open questions:** Foundry ObjectType cross-walk targets, Wikidata QID mappings, audit format choice (JSON Lines / CloudEvents / OTel), DEK rotation cadence, escalation UX, HPO/MONDO multi-member confirmation, slot 0xFF schema-only convention.

**Correction (2026-05-13):** §13 refinements added (same session). (a) Enforcement composes onto shipped `lance-graph-callcenter::policy::PolicyRewriter` chain + `PolicyKind` taxonomy (RowFilter/ColumnMask/RowEncryption/DifferentialPrivacy/Audit) rather than introducing parallel path — ~30% Tier A LOC reduction. (b) Cross-tenant federation upgraded to A+B+C all accepted; Option C (`EncryptedViewAggregate`) viable now via LanceDB transparent encrypted views, not 2027+ R&D. (c) Audit chain integrity built-in via `MerkleRoot::from_fingerprint` + `ClamPath` from `graph/spo/merkle.rs` (the merkle/DN-path mixing already shipped). (d) Hard-lock requirement formalized: Healthcare ↔ OSINT (and 3 other pairs) get 3 layers of defense — predicate + per-super-domain merkle salt + super-domain-scoped HKDF key derivation. (e) `researcher` role hardened to anonymized-projection-only with k-anonymity floor + DP noise injection on aggregates. New deliverables D-SDR-13..17 added. Open questions on audit format + cross-tenant federation RESOLVED; new open questions on hard-lock partner matrix + per-super-domain DP epsilon + merkle salt rotation cadence.

**Correction (2026-05-13, fourth commit):** §19 build invariants + SIMD strategy added. Pins: rust 1.94.1, lance =4.0.0, lancedb 0.27.2 (per PR #275). All vectorized ops across D-SDR-1..39 use `ndarray::simd` from the workspace's vendored ndarray fork — single SIMD path, single test surface, single cross-platform behavior contract. Hot-path ops mapped: OwlIdentity bitmask scans, batch MerkleRoot computation, BitSet256 bitwise ops, per-family codebook PQ centroid distance, canonicalization rule application, DataFusion predicate vector composition, ArrowBatchDriftSignal MerkleRoot-of-batch. Tier A LOC drops ~15-25% (scalar fallback paths collapse to ndarray::simd one-liners). Mandatory-ndarray-as-dep promotion (retire `ndarray-hpc` feature flag) is a separate concurrent workstream, NOT in this spec's scope but assumed baseline; Tier A may temporarily ship behind `#[cfg(feature = "ndarray-hpc")]` until the promotion lands.

**Correction (2026-05-13, third commit):** §18 empirical reality check added after pygithub REST inspection of `AdaWorldAPI/MedCareV2` + `AdaWorldAPI/MedCare-rs@claude/csharp-handoff-docs-L3DF0`. Major findings: (a) The §15-§17 drift bridge concept is already designed and partially scaffolded as `MedCareV2/MedCare_2.0/LanceProbe/` (M1 complete; M2-M6 pending Rust-side endpoints). 8 LanceProbe components (ParityClient/ParityWitness/DriftSink/etc.) map nearly 1:1 to the spec's DTOs. (b) MedCareV2 is overlay-only (copy of MedCare + LanceProbe additions) — cannot be reshaped freely as I assumed; "do NOT refactor" is the explicit constraint. (c) CRITICAL crypto correction: the "3DES" in MedCare's `Crypt.cs:438-451` uses 128-bit truncated key + zero IV + ECB-equivalent + non-standard MD5+RC2 KDF + 62-entry hardcoded password array — cryptographically equivalent to single DES (broken). The migration is NOT 3DES→AES-GCM rewrap; it's Argon2-backfill-on-login per existing `MedCare-rs/docs/AUTH_LEGACY_TRIPLEDES_MIGRATION.md` plan. (d) Only the `u_pwd` column on `praxis_mitarbeiter` uses the 3DES path; rest of the schema is plaintext. D-SDR-27 scope reduces from "decrypt-rewrap pipeline" to "carry ciphertext forward, Argon2-backfill on first login." (e) §15.2 abstract 12-rule determinism table replaced by 6 concrete canonicalization rules from `CSHARP_HANDOFF_PROMPT.md` lines 93-104 (date / decimal / bool / soft-delete / pwd / timestamp). (f) §17.3 Arrow Flight SQL convergence is aspirational end-state; immediate path is HTTP+JSON over JWT (what LanceProbe already targets); Flight SQL is Phase 5+ migration. (g) New deliverables D-SDR-35..39 for medcare-rs side: parity ingest endpoint, dashboard, DTO contracts doc, TripleDES fallback feature flag, telemetry endpoint. M5 is blocked until these land. Resolved 7 prior open questions (audit format, federation, DEK rotation, hard-lock matrix scope, DP epsilon, MedCareV2 reshape, 3DES inventory). 3 new open questions: other columns calling EncryptMessage in MySQL_Connect.cs, DTO contracts for 40+ planned routes, AUTH_LEGACY_TRIPLEDES_MIGRATION.md DRAFT-to-Active blockers.

**Correction (2026-05-13, second commit):** §14-§17 refinements added (same session). (§14) Meta-bridge extracted from shipped medcare_bridge.rs + sharepoint_bridge.rs harvest, not designed clean-room. New bridges hubspot_bridge.rs + hiro_bridge.rs added as templates; woa_bridge.rs retrofit. Tier F (D-SDR-18..20, 23) + Tier G (D-SDR-21..22) deliverables. (§15) Drift detection initially framed as production parallelbetrieb infrastructure with 12 cross-language determinism rules — substantially refined by §16+§17. (§16) Pre-prod posture corrected per user clarification: nothing in production yet, single 3DES cipher (not 3-cipher chain), one-shot import tool not persistent infrastructure. Zone 3 boundary placement collapses determinism rules from 12 to ~3 (decimal + timestamp + FP aggregate). MerkleRoot-cleartext-beside-ciphertext insight: drift bridge compares without ever decrypting in steady-state production, so encryption uses random nonces (no need for AES-GCM-SIV). MedCare MySQL Struktur reality check (104 tables, all VARCHAR/TEXT/DATETIME, app-layer 3DES not at-rest, schema is purely clinical with billing/tickets in separate WoA/Hiro databases). New deliverables D-SDR-27..30. (§17) Convergence on LanceDB+DataFusion SQL as unified persistence; both Rust (in-process) and C# (Arrow Flight SQL gRPC) clients hit the same DataFusion logical plan layer. Custom Protobuf IDL (D-SDR-20) SUPERSEDED by Arrow Flight SQL — Substrait extension types for OwlIdentity/MerkleRoot/SuperDomain. Drift bridge bounded to Phase 2-3 cutover window, then retires to CI gate. New deliverables D-SDR-31..34. Dropped scope: MySQLAdapterBridge (D-SDR-24), persistent production drift infra, multi-trustee key escrow, C-ABI FFI option, custom Protobuf IDL. §18 deferred pending MCP scope expansion to AdaWorldAPI/MedCare + AdaWorldAPI/MedCareV2 for 3DES column inventory + transcoded shape grep.

---

## v1 — LF Integration Mapping (authored 2026-04-25)

**Author:** main thread (Opus 4.7 1M), session 2026-04-25 (branch claude/scenario-world-facade)
**Status:** Active
**Scope:** Comprehensive mapping of all 41 LF + 4 W chunks shipped or queued across the lance-graph workspace. Mirrors the SMB-side foundry-parity-checklist; producer-side companion. Documents Tier 1 (8/8 LF + 4/4 W shipped) + Tier 2 (28 chunks across 8 stages, ~38% shipped, sequencing for next 10 chunks). Includes Stage 7 redesign notes (LF-71 column rejected; LF-73/74/75 added wiring NARS counterfactual / Chronos-method palette forecast / Apache-Temporal-method deterministic replay).
**Path:** `.claude/plans/lf-integration-mapping-v1.md`
**Companions:** `.claude/agents/scenario-world.md`, `docs/ScenarioWorldCounterfactual.md`
**Cross-ref:** `smb-office-rs/docs/foundry-parity-checklist.md` (consumer mirror)

---

## v1 — Q2 Foundry-Equivalent Integration (authored 2026-04-24)

**Author:** main thread (Opus 4.7 1M), session 2026-04-24
**Status:** Proposed
**Scope:** Q2 = user interface (Gotham/Workshop/Vertex equivalent) + SMB = first tenant testbed. 4 phases: demo-able → operational → intelligent → fly. Firefly stack: Ballista + Dragonfly + GEL.
**Path:** `.claude/plans/q2-foundry-integration-v1.md`
**Deliverables:** Q2-1.1..1.7 (Phase 1 MVP), Q2-2.1..2.7 (Phase 2 workflows), Q2-3.1..3.7 (Phase 3 reasoning), Q2-4.1..4.7 (Phase 4 scale). 28 deliverables total.
**Foundation:** 8 PRs merged this session (#253-#260) provide substrate.
**Key differentiators vs Palantir Foundry:** active inference as dispatch, NARS truth as primary data, CausalEdge64 Pearl 2³ masks, JIT-compiled lenses, zero-dep contract crate.

---

## v1 — Supabase Subscriber Wire-up (authored 2026-04-24)

**Author:** sonnet agent, session 2026-04-24 (branch claude/supabase-subscriber-wire-up)
**Scope:** Flip `LanceMembrane::subscribe()` from Phase-A stub to a live `tokio::sync::watch::Receiver<CognitiveEventRow>` wired to `LanceVersionWatcher`; ship `DrainTask` scaffold.
**Path:** `.claude/plans/supabase-subscriber-v1.md`
**Deliverables:** DM-4a swap Subscription type, DM-4b `version_watcher.rs`, DM-4c uncomment `pub mod version_watcher`, DM-6a `drain.rs` scaffold, DM-6b uncomment `pub mod drain`.

**Status (2026-04-24):** In PR. All deliverables in branch `claude/supabase-subscriber-wire-up`.

**Confidence (2026-04-24):** FINDING — 17 tests pass (13 without realtime, 17 with; 4 new tests in `version_watcher.rs`, 1 new `subscribe_receives_on_project` in `lance_membrane.rs`). Zero regressions.

**Correction (2026-05-06):** The `tokio::sync::watch::Receiver` choice violates I-2 (tokio outbound only) per `SINGLE_BINARY_TOPOLOGY.md`. Sync substitute is `ArcSwap<u64>` + `event_listener::Event`, polled on a `std::thread`. WATCHER-1 entropy-ledger row carries the corrected spec.

---

## v1 — Unified Integration: PersonaHub × ONNX × Archetype × MM-CoT × RoleDB (authored 2026-04-23)

**Author:** main-thread session 2026-04-23
**Scope:** Integrate four upstream systems (PersonaHub compression, ONNX persona classifier @ L4/L5, Archetype ECS adapter, MM-CoT stage split) into the lance-graph cognitive substrate without adding new architectural layers — each maps onto existing contract types.
**Path:** `.claude/plans/unified-integration-v1.md`
**Deliverables:** DU-0 PersonaHub 56-bit compression, DU-1 ONNX persona classifier (replaces Chronos proposal), DU-2 Archetype ECS bridge crate, DU-3 RoleDB DataFusion VSA UDFs, DU-4 MM-CoT `rationale_phase: bool` in `CognitiveEventRow`, DU-5 board hygiene.

**Status (2026-04-23):** Active. No deliverables shipped yet. Plan written and committed (commit `468357d`). Architectural ground truth in `callcenter-membrane-v1.md` §§ 15–17.

**Confidence (2026-04-23):** CONJECTURE — all integration mappings grounded in repo evidence and upstream docs; no code shipped beyond plan.

**Correction (2026-04-23):** Chronos (Amazon) proposal superseded by ONNX classifier for DU-1. Chronos predicts 1D style scalar; ONNX classifier predicts full 288-class `(ExternalRole × ThinkingStyle)` product. ONNX infra already justified by Jina v5 ONNX on disk.

---

## v1 — Callcenter Membrane: Supabase-shape over Lance + DataFusion (authored 2026-04-22)

**Author:** main-thread session 2026-04-22
**Scope:** Assimilate the design and ergonomics of the Supabase callcenter surface into a new crate (`lance-graph-callcenter`) that sits entirely outside the canonical cognitive substrate, backed by Lance + DataFusion, enforcing the BBB (blood-brain barrier) at compile time via the Arrow type system — Phoenix channel realtime + PostgREST query surface without PostgreSQL.
**Path:** `.claude/plans/callcenter-membrane-v1.md` (254 lines)
**Deliverables:** DM-0 `ExternalMembrane` + `CommitFilter` in contract, DM-1 callcenter crate skeleton, DM-2 `LanceMembrane::project()` + compile-time leak test, DM-3 `CommitFilter → DataFusion Expr`, DM-4 `LanceVersionWatcher`, DM-5 `PhoenixServer`, DM-6 `DrainTask`, DM-7 `JwtMiddleware + RLS rewriter`, DM-8 `PostgRestHandler`, DM-9 end-to-end test.

**Status (2026-04-22):** Active. DM-0 and DM-1 shipped in this session. DM-2 through DM-9 queued.

**Confidence (2026-04-22):** CONJECTURE on the full architecture (grounded in Arrow BBB analysis + repo evidence; no DM-2+ implementation shipped). DM-0/DM-1 are working stubs; Arrow compile-time BBB enforcement verified structurally, awaiting DM-2 compile-time leak test.

**Correction (2026-05-06):** The framing "callcenter sits *outside* the canonical cognitive substrate" was read by some sessions as "separate process". Per `SINGLE_BINARY_TOPOLOGY.md`, callcenter is in-process Layer 2, sync, zero-copy over Layer 1 BindSpace. DM-5 / DM-8 are the only L3 (post-tokio) components in this plan.

---

## v1 — Categorical-Algebraic Inference (authored 2026-04-21)

**Author:** main-thread session 2026-04-21
**Scope:** Meta-architecture document proving that parsing (Kan extension), disambiguation (free-energy minimization), learning (NARS revision), memory (AriGraph commit), and awareness (method-call history) are one algebraic operation — element-wise XOR on role-indexed slices of a 10K binary VSA vector — viewed through five lenses. Grounded in Shaw 2501.05368 (category theory) + 13 supporting papers. Does not replace elegant-herding-rocket — extends it with the categorical foundation.
**Path:** `.claude/plans/categorical-algebraic-inference-v1.md` (496 lines)
**Deliverables:** This plan produces no NEW D-ids. It grounds the existing D2/D3/D5/D7/D8/D10 deliverables from elegant-herding-rocket in the categorical-algebraic framework and establishes the five-lens litmus + object-does-the-work test as architectural invariants.

**Status (2026-04-21):** Active. Companion to elegant-herding-rocket-v1, not a replacement.

**Confidence (2026-04-21):** CONJECTURE on the Kan-extension-IS-free-energy equivalence. FINDING on all other claims (grounded in shipped code + paper proofs).

---

## v1 — Codec Sweep via Lab Infra, JIT-first (authored 2026-04-20)

**Author:** main-thread session 2026-04-20
**Scope:** Operationalise PR #220's "What's Needed to Fix" list (wider codebook / residual PQ / Hadamard pre-rotation / OPQ) as a parameter sweep through the lab endpoint, with every codec candidate difference expressed as a JIT-compiled kernel rather than a cargo rebuild — one upfront API hardening rebuild, unlimited candidates afterwards.
**Path:** `.claude/plans/codec-sweep-via-lab-infra-v1.md` (396 lines)
**Deliverables:** D0.1 `CodecParams` in `WireCalibrate`, D0.2 `WireTokenAgreement` endpoint (I11 cert gate), D0.3 `WireSweep` streaming endpoint + Lance append, D0.4 surface freeze. D1.1 `CodecKernelCache` via `JitCompiler`, D1.2 rotation primitives (Identity / Hadamard / OPQ) as JIT kernels, D1.3 residual PQ via JIT composition. D2.1 reference-model loader, D2.2 decode-and-compare loop, D2.3 handler wiring. D3.1 server-side sweep handler, D3.2 curl-driven client. D4.1 DataFusion over Lance log, D4.2 Pareto frontier notebook. D5 graduation bridge (fires only on candidate passing all gates).

**Status (2026-04-20):** Active. Plan authored; no deliverables shipped yet. Depends on merge of PR #224 (three-part lab-surface framing + I11 measurability invariant) for the architectural grounding.

**Confidence (2026-04-20):** Pre-execution. Risk hot-spots: (a) JIT compile cost for residual PQ composition — needs measurement; (b) token-agreement harness load time on ref model — may dominate latency for small sweeps; (c) Lance append concurrency under streaming writes. Plan assumes these are tractable; D0 surface freeze is deliberate to prevent iterating on the DTO shape mid-sweep.

---

## v1 — Elegant Herding Rocket (authored 2026-04-19)

**Author:** main-thread session 2026-04-19
**Scope:** DeepNSM as full parser via Grammar Triangle wiring + Markov ±5 SPO+TEKAMOLO bundling + NARS-tested grammar thinking styles + coreference resolution + story-context bridge + ONNX arc emergence.
**Path:** `.claude/plans/elegant-herding-rocket-v1.md` (2,085 lines)
**Deliverables:** D0 landscape doc, D2 FailureTicket emission, D3 Triangle bridge, D4 ContextChain reasoning, D5 Markov ±5 bundler, D6 role keys, D7 grammar thinking styles, D8 story context + contradictions, D9 ONNX arc export, D10 Animal Farm validation harness, D11 bundle-perturb emergence.

**Status (2026-04-19):** Active. Phase 1 (D0 + D4 + D6) shipped in PR #210.

**Confidence (2026-04-19):** Phase 1 working (125 tests passing).
Phases 2–4 queued.

**Phases:**

- **Phase 1 — SHIPPED** (PR #210, merged): D0 landscape doc + D4
  ContextChain reasoning ops + D6 role keys. 125 tests passing.
- **Phase 2 — QUEUED:** D2 FailureTicket emission + D3 Triangle
  bridge + D5 Markov bundler + D7 grammar thinking styles.
  Estimate ~930 LOC, one PR.
- **Phase 3 — QUEUED:** D8 story-context/contradictions + D10
  Animal Farm validation harness.
- **Phase 4 — FUTURE:** D9 ONNX arc export + D11 bundle-perturb
  emergence interface.

---

## How to use this file

1. **Starting a new session:** check top entry. If Status is Active,
   that's the current plan. Read it at
   `.claude/plans/<plan-file>.md`.
2. **Proposing a new plan:** prepend a new v entry; move prior
   plan's Status to Superseded.
3. **Tracking deliverable progress:** use
   `.claude/board/STATUS_BOARD.md` for the cross-deliverable
   view (which D-ids are in which phase / PR).
4. **User requests / open threads** that aren't yet a plan: capture
   in `.claude/knowledge/OPEN_PROMPTS.md`.

## Cross-references

- **`SINGLE_BINARY_TOPOLOGY.md`** — canonical architecture reference
  (three layers, four invariants: single-binary, tokio-outbound-only,
  BBB compile-time-enforced, per-row vs per-cadence gates distinct).
  **READ FIRST** before proposing any new "membrane" / "transcode" /
  "subscriber" / "external surface" plan.
- **`STATUS_BOARD.md`** — deliverable-level status (D0 / D2 / D3 / …
  across all plans).
- **`OPEN_PROMPTS.md`** — outstanding user questions / threads that
  aren't yet scoped into a plan.
- **`PR_ARC_INVENTORY.md`** — shipped-PR decision history.
- **`LATEST_STATE.md`** — current-state snapshot.

## 2026-04-20 — cam-pq-production-wiring-v1
**Status:** DRAFT
**Plan:** `.claude/plans/cam-pq-production-wiring-v1.md`
**Scope:** Wire CAM-PQ as default codec for argmax-regime tensors.
**Deliverables:** D1-D7 (classifier, calibration, storage, decode, validation, E2E, fallback).
**Driver:** ICC 0.9999 at 6 B/row on Qwen3-8B (PR #218 bench).
**Effort:** ~8 person-days.
**Confidence:** HIGH.

---

## v1 — BindSpace Columns E/F/G/H (authored 2026-04-26)

**Author:** main thread (Opus 4.7 1M), session 2026-04-26
**Status:** Active
**Scope:** Extend BindSpace SoA from 4 → 8 column families. Column H (EntityTypeId, Foundry Object Type). Column E (OntologyDelta, per-cycle structural learning). Column F (AwarenessColumn, BF16-mantissa-inline per-word epistemic annotation). Column G (ModelRef, ONNX style_oracle binding). Total overhead +5.9% per row (6212→6578 bytes), still fits L3 cache.
**Path:** `.claude/plans/bindspace-columns-v1.md`
**Companions:** EPIPHANIES.md 2026-04-26 (4 entries), TD-AWARENESS-INLINE-1, TD-PALETTE-SENTINEL
**Scientific review:** 7 SOUND, 7 CAUTION, 0 WRONG (Jirak/Pearl/NARS/Kleyko/Shaw cross-check)
**Deliverables:** D-H1..4 (Phase 1), D-E1..6 (Phase 2), D-F1..9 (Phase 3), D-G1..5 (Phase 4). 24 total.
**Cross-ref:** LF integration mapping v1 (Stages 2/5/6), Q2 Foundry plan (Vertex parity), soa-review.md §semantic kernel

---

## v1 — Foundry Consumer Parity: Shared Ontology for SMB + MedCare (authored 2026-04-26)

**Author:** main thread (Opus 4.7 1M), session 2026-04-26
**Status:** Active
**Scope:** Map the shared Foundry parity surface consumed by both smb-office-rs and medcare-rs. Resolve 5 callcenter UNKNOWNs (consumer-validated). Document the DataFusion/SQL groundtruth pattern. Identify shared build priorities (DM-8 PostgREST is P-0 for both). Ontology unification: one contract shape, two domain-specific instances.
**Path:** `.claude/plans/foundry-consumer-parity-v1.md`
**Cross-ref:** `smb-office-rs/docs/foundry-parity-checklist.md` (45 LF chunks); `medcare-rs` callcenter-as-owner architecture; `q2-foundry-integration-v1.md`; `lf-integration-mapping-v1.md`; `callcenter-membrane-v1.md` (UNKNOWNs resolved)

## 2026-05-07 — Status annotation: `sql-spo-ontology-bridge-v1` partially superseded

**Status:** Active (partially superseded by `lance-graph-ontology` crate, 2026-05-07)
**Note:** The `SchemaExpander` proposed in `sql-spo-ontology-bridge-v1` already shipped in earlier work, and the new `lance-graph-ontology` crate (commit `4cf9a26`, branch `claude/create-graph-ontology-crate-gkuJG`) consumes it as its sole bridge surface. The plan's Phase 4 (NARS cold sink) and `promote_to_spo` writer bridge remain owned by the original plan. Recon + decision for the new crate: `.claude/RECON_ONTOLOGY_CRATE.md` + `.claude/DECISION_SPO_ARIGRAPH.md` (prior commit `edef321`). Federated two-layer cache (Option B): SPO + ARiGraph triplet_graph are not duplicates by design; entropy-ledger rows 70 + 245 cite the L1/L2 cache pair. APPEND-ONLY annotation; original plan entry not edited.

---

## 2026-05-07 — Unified OGIT Architecture plans (sprint-2)

Sprint-2 (12-agent + meta) synthesized 15 architectural patterns (A-O) into a layered plan-doc structure. ~80% of the architecture is already shipped in workspace; the plan-docs name and expose what exists + the ~20% remaining wiring work.

### Master plan-doc

- **`unified-ogit-architecture-v1.md`** (Active) — master synthesis covering all 15 patterns A-O, Tier 0-4 structure. The single document future sessions read first to understand the unified architecture and its current state. Cross-references the 3 sub-plans below and the proof-of-vision.

### Tier 1 — G-overlay wiring (Patterns A+B+C+E)

- **`ogit-g-context-bundle-v1.md`** (Active) — concrete plan for Patterns A (SPO-G u32 slot), B (ContextBundle typed surface), C (GenericBridge dispatching per-G ConsumerPointer). Threads G through existing primitives. Closes TD-OGIT-G-SLOT-1, TD-CONTEXT-BUNDLE-2, TD-GENERIC-BRIDGE-3.

### Tier 2 — Supervised consumer mesh (Patterns E+F)

- **`compile-time-consumer-binding-v1.md`** (Active) — concrete plan for `/modules/<name>/manifest.yaml` build-script glue (Pattern E) + ractor supervisor port from gRPC service trait shape (Pattern F). Closes TD-MANIFEST-MODULES-4, TD-RACTOR-SUPERVISOR-5.

### Proof of vision

- **`anatomy-realtime-v1.md`** (Active) — end-to-end demo: hydrate FMA (75K-class anatomy ontology) via OWL hydrator + ingest medical scan (DICOM) + render in Q2 cockpit with realtime anatomy-graph overlay. Exercises every pillar (Splat, EWA-Sandwich, α-saturation, OGIT-G, Generic Bridge, medcare-rs RBAC, ractor supervisor). Multi-PR; ~5-7 PRs spread over weeks. Closes TD-ANATOMY-DEMO-8.

### Pre-existing plans reframed by sprint-2

These existing plans absorb cleanly into the new architecture and remain in scope:
- `lance-graph-ontology-v5.md` — Pillar 0 work (already merged via PR #355); the OGIT registry is the Pattern B carrier.
- `palantir-parity-cascade-v2.md` — Foundry-equivalent surface; ConsumerPointer + actor shape lands its deliverables.
- `ogit-cascade-supabase-callcenter-v1.md` — already merged via PR #355; GenericBridge replaces the per-callcenter scaffolding.
- `callcenter-membrane-v1.md` — DM-2/DM-3 still in flight; supervisor shape (Pattern F) defines how they compose.

### Plans deferred / aspirational

- Tier 4 (Pattern K: JIT circular compilation via cranelift) — captured as TD-CIRCULAR-COMPILATION-7; aspirational only.

### Cross-references

- `.claude/plans/unified-ogit-architecture-v1.md` (W1 — master synthesis)
- `.claude/knowledge/tier-0-pattern-recognition.md` (W2 — code → pattern map)
- `.claude/patterns.md` (W3 — appended Pattern Recognition Framework section)
- `.claude/board/EPIPHANIES.md` (W4 — 17 architectural epiphanies appended)
- `.claude/board/TECH_DEBT.md` (W5 — 11 TD entries appended)
- `.claude/board/ARCHITECTURE_ENTROPY_LEDGER.md` (W6 — 5 reframes + 15-pattern absorption table)
- `.claude/board/ARCHITECTURE_ENTROPY_LEDGER_RESOLVED.md` (W7 — RECOGNITION-1 row)
- `.claude/board/LATEST_STATE.md` (W9 — sprint-2 deliverables added to Recently Shipped)

### Sprint-2 governance

This sprint was orchestrated as 12 worker agents + 1 meta agent on branch `claude/unified-ogit-architecture-synthesis`. CCA2A pattern: per-agent append-only logs in `.claude/board/sprint-log-2/agents/agent-W*.md`; meta review in `.claude/board/sprint-log-2/meta-1-review.md`; sprint summary in `.claude/board/sprint-log-2/sprint-summary.md`.

## 2026-05-12 — Sprint-3: Tier-1 Implementation Specs (PR #360 + #361 + substrate-recognition sweep)

11 PR-X-1 implementation specs landed via PR #360 + 2 architectural corrections via PR #361 + 3 spec re-scopes via post-#360 substrate-sweep PR. After this sprint sequence, an engineer picks any PR-X-Y spec and starts coding without re-design.

### New specs (`.claude/specs/`)

| Spec | Pattern | Status | Effort (post-substrate-sweep) |
|---|---|---|---|
| `sprint-3-execution-plan.md` | (master) | Active | n/a |
| `sprint-3-pr-graph.md` | (sequencing; compressed timeline) | Active | n/a |
| `pr-a-1-spo-g-u32-slot.md` | A | Active (re-scoped) | ~150 LOC / 1 day |
| `pr-b-1-context-bundle.md` | B | Active | ~200 LOC / 1 day |
| `pr-c-1-generic-bridge.md` | C | Active (re-scoped) | ~80 LOC / ½ day |
| `pr-d-1-fma-owl-hydrator.md` | D (PARTIALLY SHIPPED) | Active (re-scoped) | ~250 LOC / 1-2 days |
| `pr-e-1-manifest-modules.md` | E | Active (post-#361 cycle fix) | ~330 LOC / 2 days |
| `pr-f-1-ractor-supervisor.md` | F | Active (post-#361 inert-bundle skip) | ~400 LOC / 3 days |
| `pr-j-1-int4-32d-atoms.md` | J | Active | ~120 LOC / 1 day |
| `consumer-crate-template.md` | (Pattern C dry-run; re-targeted to woa-rs + medcare-rs precedents) | Active | n/a |
| `ogit-g-smoke-test.md` | (validation; PR-A-1+B-1+C-1+E-1+F-1) | Active | ~200 LOC / 1 day |
| `trivia-prs-bundle.md` | (3 quick wins: TD-CAM-DIST + TD-ADJ-THINK + TD-DEEPNSM-NSM) | Active | ~60 LOC total / <1 day |

### New knowledge docs (`.claude/knowledge/`)

- `pattern-recognition-cross-source.md` — 4-taxonomy matrix (A-O ↔ Pillars 0-4 ↔ `.grok/` ↔ shipped substrate)
- `cca2a-sprint-prompt-template.md` — substrate-grep checklist + wrong-repo guardrail + pattern-letter discipline

### Pre-existing plans absorbed by sprint-3

- `lance-graph-ontology-v5.md` — Pillar 0 (already shipped via PR #355)
- `palantir-parity-cascade-v2.md` — Pillars 0-4 architecture (parallel taxonomy; cross-referenced via new matrix)
- `ogit-cascade-supabase-callcenter-v1.md` — Pillars 0-4 cascade execution (parallel taxonomy)
- `unified-ogit-architecture-v1.md` (W1 master) — sprint-2 north star
- `ogit-g-context-bundle-v1.md` (sprint-2 Tier-1 sub-plan)
- `compile-time-consumer-binding-v1.md` (sprint-2 Tier-2 sub-plan)
- `anatomy-realtime-v1.md` (sprint-2 proof-of-vision)

### Cross-references

- `.claude/board/LATEST_STATE.md` — sprint-3 entry (paired with this index update)
- `.claude/board/TECH_DEBT.md` — TD-OGIT-G-SLOT-1 through TD-DEEPNSM-NSM-COLLAPSE-11 (the 11 entries spec'd by sprint-3)
- `.claude/board/sprint-log-3/` — coordination directory (12 agent logs + meta-1 + sprint-summary)

## 2026-05-21 — unified-bridge-consumer-migration-v1 (UnifiedBridge wiring across woa-rs / smb-office-rs / MedCare-rs)

**Status:** Active (DRAFT — sister to super-domain-rbac-tenancy-v1 §3.9)
**Confidence:** HIGH on architecture (UnifiedBridge already shipped in lance-graph-callcenter; smb_unified_bridge is the working reference); MED on the SmbBridge promotion path (depends on `OGIT/NTO/SMB/` namespace landing upstream); HIGH on the medcare critical-path (D-UB-7 / D-UB-8 are concrete and bounded).
**Plan file:** `.claude/plans/unified-bridge-consumer-migration-v1.md`
**Predecessors:** `super-domain-rbac-tenancy-v1` (Tier A D-SDR-1..5 + §13.1 PolicyRewriter compositor)

### Scope

Three consumers (woa-rs, smb-office-rs, MedCare-rs) converge to one constructor pattern: `<repo>_unified_bridge(registry, actor_role, tenant) -> Result<UnifiedBridge<NamespaceBridge>>`. CAM-codebook + schema + label + verbs from OGIT + OWL/DOLCE materialised as `OgitFamilyTable` and persisted as a LanceDB column under the `lance-cache` feature. D-UB-1..11 across three tiers; D-UB-7 (fix `ontology_dto.rs:85`) is the critical path; D-UB-8 (RLS coverage for Treatment / Visit / VitalSign) is safety-critical.

---

## 2026-05-21 — lance-graph-in-woa-rs-v1 (greenfield consumer integration)

**Status:** Active (DRAFT — six phases, additive)
**Confidence:** HIGH on architecture (every step mirrors MedCare-rs or smb-office-rs reference); MED on Phase-4 ceiling (Cypher/SPARQL surface may or may not be wanted in production).
**Plan file:** `.claude/plans/lance-graph-in-woa-rs-v1.md`
**Predecessors:** `super-domain-rbac-tenancy-v1` (substrate); `unified-bridge-consumer-migration-v1` (Tier B D-UB-4)

### Scope

Lift woa-rs from zero-baseline (today: OGIT TTL vendored, sea-orm + MySQL writer-parity, no lance-graph dep) to "ontology + RBAC + Lance-third-writer" via six additive phases. Phase 0 mechanical (vendor + exclude). Phase 1 lands `woa-bridge` + `woa-ontology` crates. Phases 2-3 wire route handlers + Lance projection. Phases 4-5 opt-in Cypher + CAM-PQ. Respects 2026-05-15 DualSink-Pivot (MySQL stays authoritative; Lance is a third witness).

---

## 2026-05-21 — lance-graph-in-smb-office-rs-v1 (consumer integration completion)

**Status:** Active (DRAFT — five phases, finish what unified_bridge_wiring's doc-comments already promise)
**Confidence:** HIGH (most substrate ships — smb-bridge + smb-ontology + auth + rls features wired; smb_unified_bridge is the working reference for the cross-consumer migration plan).
**Plan file:** `.claude/plans/lance-graph-in-smb-office-rs-v1.md`
**Predecessors:** `super-domain-rbac-tenancy-v1` (Tier A); `unified-bridge-consumer-migration-v1` (Tier A D-UB-2 + Tier B D-UB-5)

### Scope

Phase A ships dedicated `SmbBridge` upstream (~50 LOC + 2 tests). Phase B authors `OGIT/NTO/SMB/` TTL + SMB-shaped role groups (`tax_clerk` / `partner` / `client_user` / `audit_observer`) per D-SDR-2 + swaps `smb_unified_bridge` from `UnifiedBridge<OgitBridge>` to `UnifiedBridge<SmbBridge>` (15-LOC type-parameter change). Phase C consolidates rich `auth::TenantId` ↔ transparent `callcenter::TenantId`. Phases D-E opt-in Cypher / CAM-PQ. Smallest delta of the three consumer plans.

---

## 2026-05-21 — lance-graph-in-medcare-rs-v1 (consumer integration in flight)

**Status:** Active (DRAFT — seven phases, critical path on Phase 1 + 2)
**Confidence:** HIGH on architecture; CRITICAL on Phase 1 (lance-phase2 build is broken at `ontology_dto.rs:85` — blocks everything); SAFETY-CRITICAL on Phase 2 (3 newly-OGIT-surfaced Healthcare entities have no RLS policy → fail-OPEN bypass risk); HIGH on Phase 5 (LanceProbe-side endpoints D-LGMC-7..11 are concrete per super-domain plan §18.7).
**Plan file:** `.claude/plans/lance-graph-in-medcare-rs-v1.md`
**Predecessors:** `super-domain-rbac-tenancy-v1` (Tier H D-SDR-35..39); `unified-bridge-consumer-migration-v1` (Tier C D-UB-6..10); lance-graph#355 (post-PR-355 migration arc)

### Scope

Phase 1 fix the lance-phase2 build (`MedcareOntology::default()` calls broken no-arg form). Phase 2 close RLS fail-OPEN for Treatment / Visit / VitalSign. Phase 3 ship `medcare_unified_bridge` constructor. Phase 4 wire `MulThresholdProfile::MEDICAL` + `ontology_context_id` third axis (§73 SGB V Überweisung). Phase 5 unblock LanceProbe M2..M6 with the 5 medcare-rs endpoints (D-LGMC-7..11). Phases 6-7 opt-in Cypher / CAM-PQ. Two-branch reality: `main` (full lance-phase2) vs `claude/scaffold-medcare-rs-rZD5A` (lean fallback) — most deliverables land on `main` only.

## 2026-05-21 — lance-graph-business-logic-poc-via-woa-rs-v1 (consolidating POC roadmap across the 4 consumer plans)

**Status:** Active (Draft)
**Confidence:** HIGH on the POC framing (per 4 predecessor plans' session-appended §§4.5-4.7 + §§8-13 refinements + 3 attached distillation docs); MED on RFC v02-006 codegen-pipeline readiness (DRAFT — emitter side may need build).
**Plan file:** `.claude/plans/lance-graph-business-logic-poc-via-woa-rs-v1.md`
**Predecessors:** unified-bridge-consumer-migration-v1; lance-graph-in-{woa-rs,smb-office-rs,medcare-rs}-v1; super-domain-rbac-tenancy-v1.

### Scope

Consolidates the 4 consumer-integration plans into a P0/P1/P2-prioritised POC roadmap. **First POC slice = woa-rs PR-5 (XRechnung visible reward)** — the moment 6 months of lance-graph substrate work produces its first customer-deliverable artefact (EN16931-conformant ZUGFeRD/Factur-X invoice via `hydrate_zugferd` + `SchematronHydrator` + `XsdHydrator`). Maps 1:1 to "First Foundry-style projection: fibo:Transaction" Phase 9 from `erp_foundry_hhtl_ontology_distillation.md`. P0 effort ~7-8 days. P1 closes parity dashboard + RLS-via-codegen-bucket + MedCare/SMB cross-consumer harvest. P2 = opt-in Cypher/similarity/MongoDB alt cold path. No new D-ids; this plan re-indexes existing D-UB-/D-WLG-/D-LGMC-/D-LGSMB- IDs by priority.


### DT64-QB joint execution seam (coordination amendment, 2026-10-26)

[DT64 ↔ Quack source-attested borrowed binding](../plans/d-dt64-q0-borrowed-quack-binding-seam-v1.md) is the smallest first possible lab after separate approval: 8 IAM/Exchange/SAP source-grounded predicate candidates, authoritative source+snapshot/schema/catalogue/permission/focus/knownness descriptors, borrowed input lanes into existing Quack→RelAlg→R2IL→mask-risc/ndarray, independent scalar oracles and typed refusal. Source data, permissions and business behavior remain external; prepared native recipe reusable under fresh validated bindings, escaped Keep blocked unless recomputed/refused (#1792 old 1,032 / fresh 31). Three directional SPO query orientations only on actual binary relations, not unary group/mailbox classifiers. Optional DR64² costed against direct. Physical DR³, Thought-Git durability/EXO-148 and numerical ONNX/D-NAM EXO-152 are downstream, not prerequisites. STATUS_BOARD and EXO-50 carry handoff only; no production implementation authorized.
