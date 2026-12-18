## ISS-INTAKE-APPEND-LEAVES-THE-FOLD — the duplicate-key check scans every tile per key (2026-11-25)

**Status:** PARTLY RESOLVED (2026-11-25, `entries/2026-11-25-append-without-tile-scan.md`).
- Monotone keys, the route's `lg.seq` case: closed. Key resolution is now a binary search over derived tile bounds. DT64's `coordinates` revision is now an incremental sum.
- Overlapping key ranges: still O(tiles) per batch. This is OPEN, pending an operator decision (see the entry).

Was: OPEN. **Basis:** MEASURED on a release build, best of 30 runs, batches of 4,096 events as `vrl::value::Value`.

A route batch through `Table::append_values` fails the nanosecond gate. The time grows with the rows the table already holds. The in-place floor, reading `&Value` into an i32 lane and a code lane, is 30 ns per event (123 µs per batch). A fully duplicate batch, which only checks fit, is 242 ns per event.

- **Where it leaves the fold:**
  - `new_keys` calls `Table::locate` once per new key.
  - `MapTable::locate` (`crates/lance-graph-dt64/src/dr.rs:1259`) walks every tile. For each one it checks the frame, reads the tile map and binary-searches it.
  - So the key check costs (batch keys × tiles held) and grows with the table. New-tile placement and commit also cost more than placing the cells does.
- **Not the cause:** rendering to text, now removed. The event-id dictionary is also gone: the id is a 128-bit hash in four lanes, held in a hash set on the route.
- **What closes it:** a key check that does not walk every tile per key. Options are key bounds per tile, or one sorted merge per batch. It must be decided against D-REGC-7 (the key map stays the DR tiles, no second registry), then measured in the same harness.
**Fruit:** High-signal

## ISS-METHOD-IDENTITY-EXO-50-BLOCKS-FIVE-OPEN-LINES — MethodSignature, MethodRef or MethodKey? (2026-11-22)

**Status:** RESOLVED (regraded 2026-11-22, same day: the row was wrong). The identity is decided: `MethodRef` carries a private `Stamp` with the issuing `BindStore` and the binding digest (`crates/lance-graph-dt64/src/lib.rs:369`, VERIFIED-IN-CODE at `138806961`; decision recorded as EXO-199, implemented in #1979). EXO-50 is the agent-coordination channel, not a method-identity question; the cited entry names the channel the question was raised on. Residual, separate: whether a class basis may change under `SchemaRev` (EXO-370, open). Was: OPEN (EXO-50). **Basis:** CITED, entry re-read 2026-11-22 (`entries/2026-10-31-d-dt64-6-dr-addressing-module.md:13`: "`bind_dr64` waits on the `MethodSignature` vs `MethodRef` identity (EXO-50)").
**Fruit:** High-signal

- Five open lines name the same missing identity: `bind_dr64` and the probe owner switch to `dt64::dr` (d-dt64-6-dr-addressing-module), the XLOG Epi5 declaration (d-xlog-native-5-bindstore-epi5), the DR #4 router ("the method key is test-minted", d-drca-3), and the bind store's router carrying `MethodRef` (d-dt64-6-bs-bind-store-crate). #1979 stamps `MethodRef` with its issuing store and binding digest, which narrows but does not answer the question.
- **What closes it:** one identity named in the contract, then the five lines re-read and closed or re-scoped. Map: `entries/2026-11-22-synergy-fruits-revision-1806-2157.md` (N1, S10).

## ISS-DR-FRAME-TO-LANCE-VERSION-HAS-NO-WITNESS — D4 / S-INGRESS blocks four plans (2026-11-22)

**Status:** OPEN (operator ruling on ownership). **Basis:** CITED, entry re-read 2026-11-22 (`entries/2026-11-03-d-global-where-p2.md`: "Boundary: BLOCKED_D4. No witness binds a DR Frame to a Lance version").
**Fruit:** Heavy

- Blocks D-GLOBAL-WHERE P2, D-DRISA-6 (`_rowid` authority), D-DRIVER-ZC-5 and D-DRAM-4, and the storage-backed arm of D-DR-SELECT-K. The durable cycle writer for the map table (`entries/2026-11-10-dt64-map-table-lance.md`) persists mappings, not frames ("Frames are not restored").
- **What closes it:** the owner of DR → Lance read planning named (d-dr-fold-map D4), then one witness that binds a sealed Frame to a Lance version, with a stale-version refusal test. Map: `entries/2026-11-22-synergy-fruits-revision-1806-2157.md` (N2, S5).

## ISS-DELETE-DOES-NOT-ADVANCE-DATA-VERSION-EXO-337 — a delete leaves the data version unchanged (2026-11-22)

**Status:** SUPERSEDED (regraded 2026-11-22, same day: wrong premise). `Table::delete_key` advances the data version (`crates/lance-graph-intake/src/lib.rs:957`, calls `advance_data`; module doc `:28-30`; VERIFIED-IN-CODE at `138806961`, landed in #2155/#2157). EXO-337 itself is a different, still-open question: how an abort is represented (a mask term in the program, a gated activation, or a result-lane presence state), plus a measured disagreement between the DR512 absence rule and Quack's SQL-style validity on a presence-zero, nonzero-value row. Was: OPEN. **Basis:** cited, not re-measured here (`entries/2026-11-21-d-regc-14-intake.md:33`: "a delete that does not advance the data version (EXO-337)").
**Fruit:** High-signal

- A reader keyed on the data version cannot see the delete, so every version-witnessed read (D-DRDT-SPLIT "a refusal means not witnessed for this version", #2026) can be stale after one.
- **What closes it:** a test that pins the stale read after a delete (red), then the fix, then the test green and disable-verified. Map: `entries/2026-11-22-synergy-fruits-revision-1806-2157.md` (N13).

## ISS-DT64-SCOPE-ID-IS-NOT-A-GRANT — a copied scope id still binds another reader's fields on dt64's raw path (2026-11-12)

**Status:** OPEN (council, plan v3 W11). **Basis:** TEST-PINNED (`crates/lance-graph-rbac/tests/scoped_lane_binding.rs` `finding_a_copied_scope_id_binds_another_readers_fields`).
**Fruit:** Heavy

- `dt64::dr::Scope { id: u64 }` is public, and `bind_lanes` takes the field mask from the caller. Equality of two ids is checked; who may hold the id is not.
- The sealed shape (`mod sealed` in the same file) refuses foreign issuers and other classes and binds only the scope's own visible fields, but only on its own entry point.
- **What closes it:** the council's ruling on a public dt64 change, either a private `Scope` id or `bind_lanes` taking the sealed scope (30 files in 13 crates import dt64's `Scope` today; an import count, not each use read). Then the finding flips to a refusal.
- **Consumers and co-blockers (2026-11-22):** zammad-rs is a second caller: `crates/quack-shadow/src/bound.rs:32` `const SCOPE: Scope = Scope { id: 1 };` (zammad-rs `d81ac8a`). report-rs is a production caller of this exact shape: `src/xverweis.rs:219` declares `const READER: Scope = Scope { id: 1 };` and `:537` passes it to `bind_lanes` (report-rs main `f2e55c3`). Either ruling breaks that call site, so the ruling should name its migration.
- **Postponed (2026-11-22):** all RBAC / authentication work is deferred; Zitadel works in production and no auth change is made in this session. Findings and postponed items: `entries/2026-11-22-rbac-boundary-findings-postponed.md`.
- **⊘ Correction (2026-11-22, same day):** a sibling entry suggested issuing the scope from the consumers' verified login. That is wrong. DECISION recorded as EXO-206: a DR/DT `Scope` is a source-partition compatibility witness, not authorization; current permission is checked by the consumer through the provider-neutral `lance_graph_contract::rbac` contract before a protected read; lance-graph never depends on Zitadel, OIDC or `ogar-auth`/`ogar-rbac`. So the consumers' `Scope { id: 1 }` constants are not to be replaced by a login-derived scope. What this row still asks is only whether the id should be private to the issuing source. The same question blocks `dr-select-k-sv-2` ("no authority issues a reader Scope"), `abibatch-lane-socket` (no authoritative reader-scope witness) and Foundry parity G2 (IAM in the read path); bring them to the council as one question. Map: `entries/2026-11-22-synergy-fruits-revision-1806-2157.md` (S4, S15).

## ISS-ACTIVATION-IGNORES-APP-HALF — does activating a concept admit every app prefix over it? (2026-11-12)

**Status:** RESOLVED 2026-11-12 (operator: DR routes, DT64 gives meaning; plan v3 §2e). Not a gap: activation names classes, DT64 resolves what a full address means, so the right half is DT64's to check. The pinned test stays as the record of that layering. **Basis:** TEST-PINNED (`crates/dt64-hotplug-probe/tests/integration/w12.rs` `the_app_half_of_the_classid_is_not_part_of_the_activation_check`).
**Fruit:** Low-hanging

- `Activation::read_mode_for` is keyed by the 16-bit concept. W12's seam checks it on `classid_concept(class)`, so MedCare's patient plug also passes `render_classid(0x0007, patient)`, another consumer's render prefix over the same concept.
- Whether that is intended (the prefix is render skin only, per the classid canon) or a gap (an activation should bind its consumer's prefix) is not decided.
- **What closes it:** the ruling; if it is a gap, `Activation` carries the consumer's prefix and the pinned test flips to a refusal.

## ISS-MULTIHOP-PRESENCE-ARM-UNRULED — projection or lens for multi-hop existence? (2026-11-03)

**Status:** OPEN (operator decision). **Basis:** MEASURED (`.claude/probes/2026-11-03-d-bag-fold/`, `entries/2026-11-03-d-bag-fold-witnessed-existential.md`).
**Fruit:** High-signal

- `∃d R∧S∧T` evaluates in one Program from resident presence in two arms; both match an oracle on 8 cases.
- Arm P (ADMISSION B prepared projection) is gather-free but copies presence bits; the later zero-copy law admits only `$i`.
- Arm L (`$i` + `Filter::Semijoin` over the table's own planes) is zero-copy but executes `MaskOp::Gather`, which waits on call-site classification (EXO-140).
- Both depend on two unenforced invariants: plane order (`ISS-WITNESSED-RANGE-DOES-NOT-ATTEST-PLANE-ORDER`) and presence version (no contract witness).
- **What closes it:** the ruling on P vs L, then a witness naming the aligned planes; the probe's unchecked arms (cases 5, 8) must become refusals.

## ISS-SOURCE-ROOT-AGENT-OR-REPORT — is a source root the observer or one report? (2026-10-31)

**Status:** RESOLVED 2026-11-01 (regraded 2026-11-22). DECISION (operator, 2026-11-01, `.claude/plans/d-staunen-5-resident-recursive-plasticity-v1.md` §line 157, #1916): a source root is neither the observer nor the report; it identifies the independent evidential origin, and observer identity, report identity and dependency lineage are kept separately beside it. Repeated accounts of one event do not multiply confidence. The ledger kept waiting on a ruling that had been made. Follow-up (not a blocker): re-key the probe `root()` on the evidential origin and replace P-AGENT-VS-REPORT with a test that two accounts of one event give one root. Was: OPEN (operator decision). **Basis:** VERIFIED-IN-CODE (`crates/xlog-relcomp-probe/tests/provenance.rs` `root()` hashes the observer and the report's facts; `unrelated_sources_never_collapse_to_one_root` pins that one observer with two different reports gives two roots).
**Fruit:** High-signal

- Today one observer filing two different reports counts as two independent
  sources. In PROV and evidence-combination terms independence attaches to
  the agent, not to each report (co-research map row 7,
  `entries/2026-10-31-coresearch-d-staunen-arc.md`).
- Every root-disjoint count (X6a, M2, D-HL-3) depends on the answer.
- **What closes it:** the ruling, then P-AGENT-VS-REPORT pinning both readings
  (`roots by report == 2`, `roots by agent == 1`, two observers give 2 under
  both).

## ISS-RA-STATICINDEX-MISSES-MACRO-ARGUMENT-REFS — references inside `assert_eq!` are not recorded (2026-10-31)

**Status:** OPEN. **Basis:** MEASURED (`crates/sag-ra-probe/KYTHE.md` § Result, #1894: 3 of 11 pins fail; moving the calls out of the macro records them).
**Fruit:** Low-hanging

- `ra_ap_ide` 0.0.358 `StaticIndex` records no reference to `count_below`,
  `popcount_mask` or `mask_below` inside `assert_eq!(...)` in
  `fixtures/sag_fixture/tests/law.rs` lines 21 and 31. Calls outside a macro
  are recorded. `add_file` calls `descend_into_macros_exact` on each token, so
  the cause is not yet known.
- Until it is found, any Kythe reading from these facts under-counts
  references inside macro arguments.
- **What closes it:** the cause, from rust-analyzer's source, then either a
  fix upstream or a documented limit on the exporter.

## ISS-RECIPE-LOCO-VOCABULARY-EXISTS-TWICE — two `impl Vocabulary` claim the same 34 op bytes and disagree (2026-10-26)

**Status:** RESOLVED 2026-12-18 by OGAR #444. DECISION (operator, 2026-12-18, answers Q7): a recipe takes one operand. `RecipeVocabulary` (`crates/lance-graph-ogar/src/recipe_vocab.rs`) is the one vocabulary for the 34 recipe bytes; OGAR's `NarsVocabulary` impl is deleted, and `ogar-loco::nars` keeps only the catalogue-derived byte map and tier (`recipe_at`, `tier_of`, `is_mask_op`, `byte_of_id`). Was: OPEN (latent), VERIFIED-IN-CODE (OGAR `nars.rs` read at `68cb29b`; `recipe_vocab.rs` read at `87b2899b`).
**Fruit:** High-signal

- Both map recipe `id` to `FnIndex(DOMAIN_FLOOR + id - 1)` and both
  `impl Vocabulary` over that range. They disagree on two columns:
  `nars.rs:142-147` gives `Datapath` recipes arity 2 and `Gate` / `Control`
  arity 1, with no value codebook; `recipe_vocab.rs:142-144` gives every recipe
  arity 1 (its doc: a second operand "would be a value with no source"), and
  `:171-176` declares `CB_ATTENTION_FOCUS`.
- Latent today: `NarsVocabulary` has no consumer outside its own file, and
  `lance-graph-ogar` is excluded from the workspace. It pulls `ogar-loco` at
  `branch = "main"` (`lance-graph-ogar/Cargo.toml:140`), so both meet the next
  time that crate resolves against a newer OGAR.
- **What closes it:** an operator ruling on the arity (revision (f) Q7), then
  one implementation delegating to the other. The change spans OGAR and
  lance-graph. Ledger: `.claude/research/2026-10-recovery/LEDGER-REVISION-2026-10-26f.md` S1.

## ISS-FISHERZ-ENCODE-SATURATES-SILENTLY — out-of-family cosines encode to the edge code with no flag (2026-10-23)

**Status:** OPEN. **Basis:** VERIFIED-IN-CODE (`crates/bgz-tensor/src/fisher_z.rs:67`, `i8_val.clamp(-128.0, 127.0) as i8`, read at `main` `8f610a85`) + MEASURED.
**Fruit:** Low-hanging

- `FisherZTable::encode` clamps anything beyond the family's
  `[z_min, z_max]` onto the edge code, and nothing reports it. An
  out-of-family pair therefore reads as maximal in-family similarity. Below
  `z_min` the value lands on −128, which `decode` maps one step past `z_min`.
- **Receipt:** P-D3, `crates/bgz-tensor/tests/p_d3_ood_support_probe.rs`
  (`entries/2026-10-22-probes-pd4-pe2-pd3.md`). The clamp condition holds on
  0/120 in-range cosines and 403/403 saturating ones, and
  `encode(1.0) == encode(0.99995)`.
- This is H5 of the H1–H5 falsifiers (EXO-50, session_01G22yT6 /tanh-01). H5
  was proposed and never added.
- **What closes it:** a checked encode that reports out-of-range values (a
  count, or an `Option`) beside the existing one, with no change to the code
  points. Add a can-fire test (a value past `z_max` is reported) and a
  stay-silent test (in-family values are not).
- Note: until TD-BGZ-TENSOR-INTEGRATION-TESTS-UNGATED-1 is fixed, a test under
  `bgz-tensor/tests/` does not run in CI. Put this one in the crate's lib
  tests.
- **Amendment 2026-10-26:** ndarray's ratified codec8 plan (`quantized-codec8-v2.md`, #370, 2026-10-24) lists Fisher-Z as out of scope, so the new checked `encode_checked` there does not cover this. The fix stays here, in `bgz-tensor`. Its shape matches codec8 `encode_checked` (report, do not clamp silently), and reusing that name would keep the two consistent.

## ISS-ORDER-AND-CODEBOOK-WITNESS-HAS-NO-CONTRACT-TYPE — seven open items wait on one witness nobody owns (2026-10-23) — OPEN

ADMISSION B (`entries/2026-10-20-six-decisions.md` §1, ruled in
`ISS-ADMISSION-PREP-BINDING`) admits a frozen-codebook lookup or a
version-witnessed key-range seek in preparation, "under the attestation the
plan defines". No contract type carries that attestation. `OrderedLaneWitness`
(contract `ordered_lane.rs`) covers sealed facet lanes only.

Items that stop at it, each read on main `8f610a85`:
- D-CMR-5: STATUS_BOARD row "BLOCKED: lawful design proposed", a
  version-witnessed projection with frozen-codebook endpoints;
- D-RU-6: "slot assignment must be argued as an attested frozen-codebook
  lookup under ADMISSION = B";
- `ISS-WITNESSED-RANGE-DOES-NOT-ATTEST-PLANE-ORDER` (D-DIAMOND-1);
- #1659's failed gate (lanes sealed in key order);
- the DR256 IAM register's codebook witness (#1666, listed open);
- the D-QR plans in #1661/#1662;
- the DRMC frame seal (who issues it, G1) and the Palette256 "attest the
  codebook at bind" follow-up.

Open question: one witness type with two kinds (frozen codebook, sorted key
per sealed version), or two types. See Linear EXO-114 and BREADCRUMBS trail
T-ADMISSION (crumb BC-2026-10-23-13 asks the same question from the issuer
side).

**Correction (2026-10-23, operator on this session's question):** "no
contract type" is the wrong frame. The witness is the lane dimension of
CE64 (W, bits 53..58): NodeGuids are identical across lanes, so one address
read down through the lanes shows which thoughts wrote to it. A codebook
sealed on main is frozen for a reader when, for every one of its NodeGuids,
only lane 0 holds a value in that reader's merge set; an untouched key range
keeps main's sealed order the same way. That is a fold over existing presence
bits, not a new type. Still open: (a) whether a projection built in
preparation (D-CMR-5) must repeat the vertical read at use time, or pin its
merge set; (b) whether #1659's ordered-lane gate is the same property.

**Correction (2026-10-23, same day, from EXO-114):** the vertical read covers
the frozen codebook fully, but a sorted key only halfway. It shows the rows
are untouched since sealing; it cannot show they were sealed in key order.
Lance keeps no physical order (fragments in write order, `order_by` is
scan-time), so a seek or range still needs the order attest EXO-114 describes:
O(1) or an O(n) check minted once per sealed version. Sorted key = vertical
read (untouched) + per-version order attest (sorted when sealed). (b) above is
that second half.

**Fruit:** Heavy
- **Witness census first (2026-11-22):** five per-site witnesses now exist, each naming the one it lacks: #1977 exact predicate-basis witness, #1982 versioned source-local codes, #2040 a selection witnessed with its lanes, `quack-derived-plane-p2-p4` ("no producer witness for lane contents"), `d-drca-2` (a detached `Keep` accepted under a new seal). Next step: a one-page census of who issues each, what it binds and at which version, before any contract type. Map: `entries/2026-11-22-synergy-fruits-revision-1806-2157.md` (S1).

**Status:** OPEN (reframed, see correction). **Basis:** VERIFIED-IN-CODE
(STATUS_BOARD rows D-CMR-5, D-RU-6; `ordered_lane.rs`); witness reading per
`entries/2026-10-20-d-tga-slot-axis-witness-pointer.md`.

## ISS-ADMISSION-B-CALL-SITE-CLASSIFICATION-NOT-STARTED — Semijoin, EqU32Via and Gather are unclassified, and no owner is named (2026-10-23) — OPEN

#1640 ruled ADMISSION B but nothing classified the call sites it governs.
On main `8f610a85`: `Filter::Semijoin` is defined in
`crates/lance-graph-quack/src/lib.rs:387`; `EqU32Via` appears in
`crepe-plan-probe/src/{native,mork_api}.rs` and
`r2il-mask-abi-probe/tests/row_bridge.rs`; the gather hop sits behind an
opt-in feature (6791e4ac). STATUS_BOARD carries 0 rows for ADMISSION,
ACTION-GATE, FLOAT-REFS, WIRE-50 or O30. NOT IN subqueries, anti-joins and any
gather in the DR math stack wait on the classification. Who owns it is an
operator decision (raised on EXO-50 by session 01G22 /036).

**Fruit:** Heavy
**Status:** OPEN (operator decision on ownership). **Basis:** VERIFIED-IN-CODE
(paths above); STATUS_BOARD census.

## ISS-SIX-DECISIONS-NOT-EXECUTED-ACTION-GATE — `commit` still fails open where the decision says fail closed (2026-10-23)

**Status:** RESOLVED (2026-12-18). lance-graph #2369 merged 2026-12-13 (EXO-144): `ActionDef.access: ActionAccess { Public, Restricted(role) }` with no default, `commit_via` the one gate, legacy `commit` deprecated and delegating to `commit_via` with an empty registry, so it refuses every `Restricted` action. Companions merged: rs-graph-llm #33 (`dispatch` moved to the `commit_via` path, every literal declares `access`) and durable-rs #18 (`probes/d2r-gate/tests/gate.rs`: F23 kept as the historical baseline, Public / Restricted / empty-role witnesses added). Inventory at `main` `0503abf1`: the only remaining `ActionInvocation::commit` callers are the contract's own legacy tests (`action.rs:792-826`); rs-graph-llm and durable-rs have none. Not run: the Foundry G4 end-to-end check below. **Basis:** VERIFIED-IN-CODE (`crates/lance-graph-contract/src/action.rs` at `0503abf1`; rs-graph-llm `ea21015`; durable-rs `8f58a7f`).
The bullets below describe the state before #2369 and are kept as the record.
**Fruit:** High-signal

- DECISION ACTION-GATE A (`entries/2026-10-20-six-decisions.md`): `commit_via` canonical, fail closed, a `Public` / `Restricted` declaration on every action.
- In code: `commit` still exists and checks role names only; `commit_via` adds `grant_permits`; with `required_role: None` both skip RBAC, pinned by `commit_via_no_required_role_proceeds_regardless_of_rbac`. No `Public`/`Restricted` type exists.
- **Falsifier available (2026-11-22):** Foundry parity G4 (action gate) is the same absent gate seen from a consumer lab (`entries/2026-11-10-foundry-parity-1-lab.md`, "OPEN: ... G4 action gate"). Use it as the end-to-end check that `commit` fails closed. Map: `entries/2026-11-22-synergy-fruits-revision-1806-2157.md`.
- **What closes it:** test first: flip the pinning test to expect a refusal for an undeclared action, add the declaration, route `commit` through `commit_via` or deprecate it. Each guard disable-verified red.
- Source: `.claude/research/2026-10-recovery/LEDGER-REVISION-2026-10-23e.md` §3a.

## ISS-SIX-DECISIONS-NOT-EXECUTED-FLOAT-REFS — the fold path still pulls OGAR `main` into the default build (2026-10-23)

**Status:** RESOLVED 2026-12-18 (branch `claude/fold-feature-float-refs`): `fold` is an optional feature of `lance-graph`, off by default; mask-risc, Quack and R2IL are optional deps behind it, and `pub mod fold` plus `tests/fold_path.rs` are gated on it. **Basis:** MEASURED (`cargo tree -p lance-graph -e normal,build --prefix none | grep -c github.com/AdaWorldAPI/OGAR`: default 0, `--features fold` 3; CI `rust-test.yml` asserts both) and TEST-PINNED (default `--lib` 1069 pass; `--features fold`: `fold::` 6 and `fold_path` 2 pass; removing the `cfg` on `pub mod fold` breaks the default build with E0432 on the three optional crates). Census 2026-12-18: across every checkout under `/home/user`, the only reference to `lance_graph::fold` is `crates/lance-graph/tests/fold_path.rs`. Still OPEN from the decision: where the deploying application's lockfile lives. Was: OPEN, VERIFIED-IN-CODE (an unconditional `lance-graph-r2il` dependency in `crates/lance-graph/Cargo.toml`, and OGAR `branch = "main"` in `crates/lance-graph-r2il/Cargo.toml`).
**Fruit:** High-signal

- DECISION FLOAT-REFS B: the fold path off by default.
- **Overlap (2026-11-22):** the same optional-OGAR edit closes `TD-FROZEN-POLYFILL-NAMED-BY-R2IL`; land both in one PR. Re-read 2026-11-22: the `lance-graph-r2il` line in `crates/lance-graph/Cargo.toml` still unconditional (made optional 2026-12-18).
- **What closes it:** first a census of every `lance_graph::fold` import in the workspace and sibling repos (Haiku `harvest-scout`, a closed search space), then the `fold` feature, with the default build checked to no longer resolve OGAR.

## ISS-SIX-DECISIONS-NOT-EXECUTED-WIRE50-ISA-LEGACY — CE64 46..49 activation and 50..52 maturation rung: canonical accessors exist, legacy opcode/plasticity readers and writers not migrated, no declared legacy reader, WIRE-50 presence condition not built (2026-10-23; heading regraded 2026-12-13)

> ⊘ **Heading regraded 2026-12-13** (no new decision). It read "CE64 50..52 presence and the 46..49 legacy reading have no code". That wording put presence in 50..52; WIRE-50 A gives 50..52 to the eight-stage maturation code (7 Staunen / Astonishment … 0 Wisdom, `maturation_ladder.rs`) and puts presence **outside** the field; the `novelty_wisdom()` doc (1 = Staunen … 7 = wisdom) is an implementation divergence, not authority. How per-edge presence is established is an open design question. The canonical accessors (`activation`, `novelty_wisdom`) do exist; they alias the legacy bits, so they are not the migration. Source-backed inventory of the remaining readers and writers: `entries/2026-12-13-ce64-46-52-legacy-reader-inventory.md`. The work stays OPEN.

**Status:** OPEN, narrowed 2026-12-18. DECISION (operator, 2026-12-18): maturation presence is the maturation field's presence-stride plane (`LaneBinding::borrow_all_present`), so no existing edge changes meaning: without the plane, bits 50..52 keep their plasticity reading. Shipped: `causal_edge::Maturation3`, `CausalEdge64::maturation(present) -> Option<Maturation3>` / `with_maturation`, and the declared ISA-LEGACY reader/writer `isa_legacy_opcode` / `with_isa_legacy_opcode` (forward and execute use them); `mailbox_soa` reads `activation()`. Still open: no consumer binds a maturation presence plane yet; the other 46..49 opcode readers (`p64-bridge`, planner `nars_engine`, `stage26_v3_parity`, `tflite certify`, `cognitive-shader-driver/driver.rs`, `thinking-engine/layered.rs`) still decode through `inference()` / `inference_mantissa`; `deepnsm-v2/wire.rs` (EXO-50 area) writes a corroboration counter through `with_novelty_wisdom`, not the codebook. Was: OPEN. **Basis:** VERIFIED-IN-CODE (`crates/causal-edge/src/maturation.rs`; `edge.rs` `maturation`, `isa_legacy_opcode`; tests `maturation_owns_bits_50_to_52_and_needs_presence`, `isa_legacy_opcode_round_trips_on_bits_46_to_49_only`, each disable-verified red).
**Fruit:** High-signal

- DECISIONS WIRE-50 A (pyramid order; presence outside 50..52) and C40 (46..49 = activation i4; `isa.rs`'s opcode reading behind a declared legacy reader).
- Both touch `causal-edge` and the same field-isolation tests (I-LEGACY-API-FEATURE-GATED), so they belong in ONE test-first PR, not two.
- **Receipt (2026-10-23, from `session_019fbZ92dFKQ5BJHrA3YcH9A/010`, re-read at `5f1df420`):** `crates/causal-edge/src/syllogism.rs:185` `syllogize` packs `PlasticityState::ALL_HOT` into every derived edge. Under `causal-edge-v2-layout` that lands in bits 50..52 (`layout.rs:38` `PLAST_SHIFT = 50`, `edge.rs:265`), the bits WIRE-50 A gives to presence. ⊘ 2026-12-13: WIRE-50 A gives these bits to the maturation rung, with presence outside them; the receipt stands, the gloss is corrected. `pack` writes nothing into the epistemic field (bits 59..63, `layout.rs:72` `TRUTH_SHIFT = 59`), so every derived edge reads epistemic code 0. Same PR, same field-isolation tests.

## ISS-SUPERVISOR-DISPATCH-CAPACITY-DRAIN — Health-only dispatch, unread mailbox capacity, unbounded drain (2026-10-23)

**Status:** OPEN. **Basis:** VERIFIED-IN-CODE (`crates/lance-graph-supervisor/src/supervisor.rs:203-213` DispatchToG handles only `ConsumerEnvelope::Health`, else `DispatchNotImplemented`; `:42` `mailbox_capacity`, `:389` `spawn_linked` of a `StubConsumerActor` with no capacity; `crates/lance-graph-callcenter/src/drain.rs:97` `mpsc::unbounded_channel()`).
**Fruit:** High-signal

- Carried unchanged since ledger revision (d) (SUP-DISPATCH, SUP-CAPACITY, SUP-DRAIN).
- **What closes it:** three independent slices, capacity first (a field no one reads), each with a can-fire test (a full mailbox refuses) and a stay-silent test.

## ISS-D-CGW-4-PROMOTION-GATE — the counterfactual verdict is computed but promotes nothing (2026-10-23)

**Status:** RESOLVED 2026-12-18. `Measured::revision_verdict(effect)` pairs the gate's effect with the measured counterfactual leg, and the Rubicon word `KanbanColumn::advance_on_revision` (registered by DT64, run by `lance-graph-flow`) lands an acceptable docket at `Commit`: the W5 counterfactual reaches W0. The gate does not write certification; `Causes` stays intervention-only (`PO`, F3). Test `d_cgw4_the_measured_docket_routes_the_rubicon_word`: `Necessary` without `IncreaseEligible` goes to `Plan` with `CausalCandidate` unchanged; two disable runs red. Was: OPEN. **Basis:** VERIFIED-IN-CODE (`crates/lance-graph-planner/src/pearl.rs` `revision_verdict`; `crates/lance-graph-contract/src/kanban.rs` `advance_on_revision`).
**Fruit:** High-signal

- D-CGW-4: `CausalCandidate` → `Causes` only with `IncreaseEligible` ∧ `Necessary`. The verdict exists; the promotion gate does not.
- **What closes it:** the gate on a production path, with a test where `Necessary` without `IncreaseEligible` stays `CausalCandidate` and a disable run.

## ISS-ADMISSION-PREP-BINDING — may preparation translate global identities into focus slots before a fold? (2026-10-20)

**Status:** RULED 2026-10-20 (ADMISSION option B, `entries/2026-10-20-six-decisions.md` §1): same-table, version-witnessed key-range seeks over an attested sorted key are admitted in preparation; a position derived from another column or table is not, whatever the phase. Frozen codebook lookups are admitted under the attestation the plan defines (`d-relalg-unified-v1.md` § Decisions). D-MPS-8 stays conditionally blocked (a value-to-relationship-table read position is option C); D-RPR-1 and D-RST-4/6 are admitted only where they classify under B. Was: OPEN (operator ruling). **Basis:** VERIFIED-IN-CODE (`crates/mork-pathmap-probe/src/{rmap,join,chain}.rs`) and MEASURED (D-RMAP-1A §8, Schnellverschluss §7b, D-RPR §11.10).

- One question under five names. Each row keeps its own wording and points here:
  - D-RMAP-1 §6, the BIND membrane review;
  - D-MPS-8 "not admitted" (STATUS_BOARD; `mork-pathmap-schnellverschluss-v1.md:185`);
  - admission A1 in D-RST (`relstore-quack-petgraph-traversal-v1.md` §8) and in D-RPR (`recursive-perspective-rebinding-v1.md` §10 item 1);
  - D-RPR-1 "not authorized; waits on A1";
  - GATHER-DECISION in `ISS-GATHER-HOP-1616`, the same question asked from the hop side.
- Evidence for the ruling, all lab:
  - the focus probe translates only in `Csr::prepare` / `rebind`;
  - the native join intersects with one mask-risc `And` over co-addressed planes;
  - the chain's lookup is keyed by the previous fold's escapes and runs in counted preparation, while its fold program contains no `Gather` and no scatter terminal (checked on the program, disable-verified).
- **What closes it:** a written ruling on "a counted, witnessed lookup in preparation, folds co-addressed". It settles D-MPS-8, D-RPR-1, D-RST-4/6 and the fate of `quarantined-gather-hop`.

## ISS-RECURSION-DRIVER — no lawful (co-addressed, non-gather) recursion driver exists (2026-10-20)

**Status:** OPEN. **Basis:** VERIFIED-IN-CODE (`STATUS_BOARD.md` D-RA-4 row: "VIOLATION — GATHER. DO NOT BUILD").
**Fruit:** Heavy

- One missing driver under five names:
  - D-SRAM-4 (BLOCKED, `souffle-ram-64-thought-stack-v1.md:141`);
  - D-MTP-3 (`metta-polyfill-v1.md:391`, through d′);
  - D-RA-4's d′ (the banned preimage gather);
  - the D-RPR loop;
  - the JC-SBI note (`jc-sbi-counterfactual-integration-v1.md:191`).
- `chain::ask` (#1624) is one candidate shape, in the lab: fold, read escapes, admit in preparation, fold again. Translation happens only in preparation. It is Boolean, one variable, and has no cycle refusal, so it is evidence for a design, not the driver.
- **What closes it:** a reviewed driver design under D-HOLO H14c/H14d: least fixpoint equal to Datafrog on set workloads, terminated cycles, refusal past the bound. Gated by `ISS-ADMISSION-PREP-BINDING`.
- **Candidate evidence, not the driver (2026-10-31, #1896):** `xlog-relcomp-probe` `src/recursive.rs` admits XLOG's compiled linear transitive closure (one recursive SCC; mutual recursion and non-linear steps refused) and evaluates it semi-naively on the DR64 register with `relcomp::compose`, against a BFS oracle and a 200-case differential. It is one shape, set semantics, in a lab crate, with no bound-and-refuse. Whether `compose` counts as co-addressed under ADMISSION B is not decided here.

## ISS-RETRACTION-PROVENANCE — per-derived-cell provenance for selective retraction is undecided (2026-10-20)

**Status:** OPEN. **Basis:** VERIFIED-IN-CODE (no source bitset or read-provenance plane in `crates/`).
**Fruit:** Heavy

- One decision under four names:
  - D-TGA-3 (`thought-git-api-v1.md:184`, source bitset or read-provenance plane);
  - D-RPR-2 (BLOCKED);
  - D-RMAP-1A falsifier X9 (`d-rmap-separate-tables-thought-palettes-v1.md:179`, deletion / DRed);
  - D-RST-5 (DRed retraction).
- Until it is decided a changed premise can only be refused, never selectively retracted.
- **What closes it:** the D-TGA-3 decision, then X9 run against it.
- **Candidate evidence, not the decision (2026-10-31, #1896):** `recursive::support` and `affected` compute, from the closure and on demand, the base facts an answer can rest on and the answers a base fact feeds. Nothing is stored per derived cell. A changed fact is handled by refusing the old frame and recomputing, not by retraction. The D-STAUNEN co-research (row 5) notes that counting is exact only for non-recursive rules; DRed^c needs split counters (arXiv 1711.03987).

## ISS-DURABLEREF-THOUGHTCOMMITID — the two identity types four plans depend on do not exist (2026-10-20)

**Status:** RESOLVED 2026-12-04 by the ratified EXO-511 spec, with no new types (`.claude/plans/exo511-compaction-middle-ground-v1.md` line 8, R1, R2): `DurableRef` ≡ `QueryReference::at(version)`, and `ThoughtCommitId` ≡ `(cycle, owner, stream_position)`, all already stored on every row. The publication version is derived as `base_version + 1` and checked by `receipt_holds`; it is never a field. A dedicated struct would reintroduce the removed D-TGB-4 receipt, so lance-graph#2302 was closed unmerged and EXO-534 was withdrawn. **Basis (historical, 2026-10-20):** VERIFIED-IN-CODE (`DurableRef` and `ThoughtCommitId` appear in `crates/` only in doc comments, `mork-pathmap-probe/src/rmap.rs:70` and `:690`).
**Fruit:** High-signal

- Owned by D-RST-1, coordinated with #1605's CPG-00 (no duplicate). Needed by:
  - D-RMAP-1A §7 / D-RMAP-1A-V;
  - D-RST-1 (and blocker B1);
  - the D-RPR witnesses;
  - the Schnellverschluss `generation` stand-in (`mork-pathmap-schnellverschluss-v1.md:145`).
- Every probe witness is a `u64` stand-in until they land. The never-reused rule for `ThoughtCommitId` is not yet written anywhere authoritative.
- **What closes it:** the contract types plus a reuse test (STATUS_BOARD D-RST-1).
- **Amendment 2026-10-26 (re-read at `87b2899bd`; still unresolved, so the dependents grew):** two plans from 2026-10-25 also wait on these types. D-DR64 / D-DRF focus cache: `d-dr64-focus-lease-foreign-cache-v1.md:52` requires a durable reference in the cache key, and falsifier G5 (`d-dr64-focus-cache-falsifiers-v1.md:27`) must reject a reused thought slot. D-DTM-1 (`d-dtm-1-…-v1.md:25`, `:51`) uses them as its source and thought identities and tracks this issue as Linear EXO-148. This is now the most-cited missing type on the board, so it stays High-signal.

## ISS-BF16-POLYFILL-PER-ELEMENT-ALLOC — ndarray's BF16 16×16 polyfill allocates per output element (2026-10-20)

**Status:** RESOLVED 2026-12-18 by ndarray #465 (merged, `de883b1b`): the polyfill is the outer-product form, B rows read in place as one `F32x16` each, one broadcast and one FMA per step, no per-element buffer; two allocations per call remain (the A and B decode). **Basis:** MEASURED (`ndarray::simd::bf16_tile_gemm_16x16`, the polyfill itself, release, `-Ctarget-cpu=native`, best of 7, three runs: one 16 × 16 tile at K = 256 3 926–4 137 ns; the 256 × 256 square as 256 such calls 996–1 051 µs, against the 19 000 µs recorded below) and TEST-PINNED (ndarray #465: the 16 `bf16_tile_gemm` tests on native, `x86-64-v3` and plain `x86-64`; disables of the accumulate and of the B-row read fail 1 and 4 tests). Re-run 2026-12-18: the D-RMAP-2 §5a probe (`examples/tile_gemm_cost.rs`) took the AMX tier on this host and does not exercise the polyfill, so the figures here call the polyfill directly at the probe's shape; this closes the allocation defect, not the bit-arm cost comparison. Still open: `bf16_tile_gemm_16x16_packed` on this tier unpacks the VNNI buffer once per call, and the BF16 decode has no register-level primitive in `ndarray::simd`. Was: OPEN, VERIFIED-IN-CODE and MEASURED (D-RMAP-2 §5a: a 256 × 256 `A·A` takes about 19 ms, about 0.9 GMAC/s, on an AVX-512 host without AMX or `avx512_bf16`).
**Fruit:** High-signal

- Per 16 × 16 call: two decode buffers (`vec!` for A and B), then for each of the 256 output elements a fresh `vec![0.0; k]` filled by a strided read of a B column, an FMA chain and a horizontal `reduce_sum`. About 257 heap allocations per call.
- `bf16_tile_gemm_16x16_packed` on the same tier unpacks the VNNI buffer back to row-major (another allocation) before calling it.
- Consequence: on hosts without the tile tiers, the BF16 tile path cannot be compared with the bit arm on cost; it measures allocation, not arithmetic.
- **What closes it:** an outer-product polyfill in ndarray (broadcast `A[i, kk]`, FMA into a 16-lane accumulator per row, no per-element buffer), with the existing exactness tests, then the D-RMAP-2 §5a probe re-run.
- **Amendment 2026-10-26 (re-read at ndarray `195844bd`):** still open. ndarray #374 (FMA instruction on AVX2+FMA, exact scalar FMA elsewhere, 2026-10-24) changed the multiply-add underneath. It did not touch this loop: `bf16_tile_gemm_16x16` still allocates `vec![0.0f32; k]` inside `for i / for j`. The fix is the same outer-product rewrite, and it now gets #374's FMA for free.

## ISS-MORK-LIBRARY-GLOBAL-ALLOCATOR — linking MORK replaces the binary's allocator (2026-10-19)

**Status:** OPEN. **Basis:** MEASURED (`crates/mork-pathmap-probe`, a `#[global_allocator]` in the probe fails to link: "conflicts with global allocator in: pathmap").

- MORK's workspace enables PathMap feature `jemalloc`, and PathMap then installs a global allocator from inside the library. Any lance-graph binary that links MORK loses control of its allocator.
- **What closes it:** D-MPS-4 upstream (enable `jemalloc` from MORK's binary, not the library), or a MORK consumer that turns the feature off through Cargo feature resolution, measured.

## ISS-GATHER-HOP-1616 — the merged `OutgoingHop` reads positions taken from another lane's values (2026-10-19)

**Status:** BLOCKED (quarantined). GATHER-DECISION recorded 2026-10-20 (`entries/2026-10-20-six-decisions.md` §1): `OutgoingHop` stays quarantined; it closes only by a rewrite as a co-addressed read. Was: BLOCKED (quarantined; waits on GATHER-DECISION). **Basis:** VERIFIED-IN-CODE (`crates/lance-graph-mask-risc/src/graph_hop.rs`: two `MaskOp::Gather` over `frontier[sources[i]]` and `visible[targets[i]]`, then `ScatterOrU32` by `targets[i]`).
**Fruit:** Heavy

- #1616 merged a hop of exactly the shape the 2026-10-16 no-gather ruling bans (D-HOLO H14c/H14d: the join is the layout). The remediation PR does not delete it and does not rename it into a BIND; it compiles only under the off-by-default feature `quarantined-gather-hop`.
- Default build: a `compile_fail` doctest proves `OutgoingHop` is unreachable (disable-verified). The six original tests run in CI with the feature on.
- The petgraph `experiments/lance-fold-hop` pins an older rev (`66636da`); bumping it past the quarantine must enable the feature explicitly.
- **What closes it:** a written GATHER-DECISION. Either the hop is rewritten as a co-addressed read (`Thought(t)[T_a[i] : T_b[i]]`) or the decision lists it as an admitted read and the feature is removed.

## ISS-RELALG-ABSORPTION-AFTER-DE-MORGAN — `normalize` can leave a program wider than as written (2026-10-16)

**Status:** RESOLVED by #1644 (merged `c05a313`; holo-h14d-probe stage 1 now widens 0 of 2,000): absorption is matched against flattened sibling sets in `contract::set_algebra::normalize`; TEST-PINNED by `absorption_after_de_morgan_matches_flattened_siblings` (contract) and `tests/absorption_n17.rs` (relalg), both disable-verified red. **Was:** OPEN. **Basis:** MEASURED (D-HOLO-H14d stage 1, `crates/holo-h14d-probe`, 2 of 2,000 generated programs).

- `¬(x ∧ (x ∨ y))` with `x = P1 ∧ P4` should reduce by absorption to `¬x = ¬P1 ∨ ¬P4`. `lance-graph-relalg::normalize` pushes the negation inward first (De Morgan), flattens, and returns `¬P1 ∨ ¬P4 ∨ ((¬P1 ∨ ¬P4) ∧ ¬P5 ∧ ¬P7)`: the dual absorption pattern `a ∨ (a ∧ b)` is present but `a` is spread across the flattened `Or`, so the rule no longer matches.
- Consequence: the rewritten program needs more scratch slots than the original; the original answers, the rewrite is refused (`MAX_SLOTS` = 8). Answers are never wrong; only width.
- **What closes it:** a relalg test with this case (rewritten no wider than as written, and == the row oracle), red first, then absorption applied before De Morgan or matched against flattened operand sets; disable run red.

## ISS-QUALIA-A2B-CLUT-UNMEASURED — no measured transform from convergence 17D to the calibrated PCS 17D (2026-10-16)

**Status:** OPEN. **Basis:** VERIFIED-IN-CODE (`contract::qualia_profile::SHARED_AXES` maps 5 of 17 axes by name; `device_to_pcs_shared` returns `measured = false` for the other 12). HYPOTHESIS: same-named axes mean the same thing.

- The workspace has two 17-axis "qualia" vectors on different axes: `qualia::AXIS_LABELS` (convergence observables, computed) and `qualia_profile::PCS_AXES` (phenomenological, hand-calibrated, 219 patches). Only valence / arousal / tension / warmth / clarity coincide by name.
- `engine_bridge::classification_distance` compares device telemetry to six Ekman archetypes in a 6-axis device subspace — observer vocabulary applied to mechanism signal, no PCS in between — and after D-CSV-5b the stored value is a constant `1.0`.
- **What closes it:** the chart probe. Drive each of the 219 named patches through the thinking engine (Jina lens → convergence 17D), record the pairs, fit the A2B CLUT, and report per-axis Spearman ρ under Jirak's rate (`I-NOISE-FLOOR-JIRAK`). Shared axes with ρ below the floor falsify the HYPOTHESIS. The `.bin1024` file beside the JSON is the proposal side for Haspelmath adjacency (Hamming between patches), not the CLUT.

## ISS-SUPERVISOR-RESPAWN-BACKOFF-NOT-APPLIED — a crashed consumer actor is respawned at once and the respawn is rescheduled forever (2026-10-13)

**Status:** RESOLVED 2026-10-13 by #1540 (merged `f2bf199`). The delayed cast is now the only respawn path and is scheduled from `ActorTerminated`; the `RespawnG` arm spawns once and does nothing if the slot is already live; the crash count is carried and restarts at 1 when the previous crash is more than five minutes old (spec §5.3); more than 10 crashes in that window escalate and the child stays down. TEST-PINNED in `tests/supervisor_respawn_backoff.rs` (one respawn per crash after its backoff; escalation; window reset), each disable-verified red. The bullets below describe the defect as found. **Was:** OPEN. **Basis:** VERIFIED-IN-CODE (`crates/lance-graph-supervisor/src/supervisor.rs`, `RespawnG` arm); found by the codex review of #1536.

- On `ActorTerminated` the supervisor casts `RespawnG { crash_count: n }`. The arm computes the backoff delay, spawns a task that sleeps that delay and casts `RespawnG { crash_count: 0 }`, and then calls `spawn_consumer_actor` right away (the comment says the delayed cast is a retry "if we need to").
- The delayed `RespawnG` runs the same arm: another immediate spawn, another delayed cast. So the backoff never delays the first respawn, the crash count is reset to 0 on every round, and each round schedules the next one 100 ms later, whether or not the child is alive.
- The `>10` escalation guard cannot trip, because the count it reads is reset.
- What closes it: the delayed cast becomes the only respawn path (no immediate spawn), the count is carried rather than reset, and the arm does nothing when the slot is already alive. Needs a test that crashes a child twice and checks one spawn per crash after the delay.

## ISS-CLASSID-READ-MODE-IS-A-SECOND-RESOLUTION-PATH — the `0x1000` V3 marker still selects the reading (2026-10-10)

**Status:** OPEN. **Basis:** VERIFIED-IN-CODE; DECISION by operator 2026-10-10 (the V3 marker is a fossil; only `hotplug.rs` and the slab metadata envelope decide whether a slab is `Facet96` (32 + 96) or `Register128` (128, classid via SPOG/plug)). Record: `entries/2026-10-10-classid-layout-ruling.md`, plan `cross-glove-business-parity-v1.md` §C.9.3.

- `canonical_node::classid_read_mode(classid)` (`canonical_node.rs:1850`, re-measured 2026-10-11 on `1116c120`; was `:1813`) reads `BUILTIN_READ_MODES` (`:1773`, was `:1743`), keyed by the full classid, including the `*_V3` keys carrying classview `0x1000`.
- Callers: `ocr.rs:105/124`, `aiwar.rs:119`, `nan_projection.rs:167`, `soa_graph.rs:204/457`.
- `hotplug.rs` states it is the ONE resolution path ("there is no second registry"); this table is a second one.
- ⊘ **What closes it** (regraded 2026-10-11): the earlier text ended "then retire the `0x1000` keys on corpus proof that no row needs them". SUPERSEDED by the operator ruling of 2026-10-10 (*"1000 isn't hurting, just document and Mark it as deprecated. No need to force evict"*), recorded as rule 5 of plan `v3-mandatory-hotplug-reading-v1.md`. The legacy keys stay. The issue closes when (a) no NEW reading is selected through this table — every mint path takes its reading from an `Activation` or a `SlabDeclaration` (D-HPR-3), and (b) an unknown classid no longer falls back to `ReadMode::DEFAULT` (D-HPR-6b, operator decision). The table then survives only as the reader of stored legacy keys (D-HPR-5).

## ISS-EPI5-CODEBOOK-LACKS-P7A-CONJUNCTIONS — P7a certifications with no canonical EpistemicState5 code (2026-10-07)

**Status:** RESOLVED 2026-10-07 (same day, before merge) by the operator's Cartesian V1: `EpistemicState5 = Topology2 × Certification3` has a code for every P7a contract under every topology (`CausalCandidate` = 16..19, `Direct × Supports` = 12); validity is only `certification < 6`. The hand-assigned #1370 codebook that lacked these cells is gone. **Was:** OPEN — operator decision. **Basis:** TEST-PINNED in `contract::epistemic_state5` (`the_layout_is_the_two_by_three_product`, `causes_is_meaningful_under_every_topology`), `relational_certification_probe` (every contract stamps under every topology) and `epistemic_reading_conflict_probe` (census 24 agree / 0 disagree / 8 reserved). The bullets below are HISTORICAL: they describe the superseded ten-code draft, not the current contract.

- Codebook V1 (the ten #1370 codes) has no conjunction for: `CausalCandidate` under any grounding (no fact for "ordered" / "explains"); `Contributes` (= `SUPPORTS`) under `Direct`; `Associated` under an indirect grounding; `Causes` / `Related` under `Unknown` grounding; `Causes` under an unknown intermediate (the last is arguably correct to refuse).
- Consequence, measured: P7a's two observational fixtures certify `CausalCandidate`, so the certification is computed but cannot be stamped; it refuses instead of writing 61..63 (no code invented).
- **What closes it:** a V2 codebook generation that declares the missing conjunctions (which codes, and whether a new fact is minted for `CausalCandidate`) — a codebook design decision, not a migration step. Adding codes is a new generation, never an edit of V1.

## ISS-LEGACY-59-63-READINGS-REMAIN — historical half-field readings still live in probes (2026-10-07)

**Status:** OPEN (tracking), narrowed 2026-10-07 by D-EPI-LEGACY-DEPROJECT-0 (`entries/2026-10-07-epi-legacy-deprojection.md`): the kanban hinge migrated (its band was a non-interference witness, now a canonical coordinate), `EdgeRole::band` removed, the V3 lift reads 59..63 jointly. No production path reads or writes 59..63 through a legacy lens. Remaining: the four-plane and `reasoning_band_probe` records, and the compatibility surfaces. **Basis:** VERIFIED-IN-CODE; inventory `entries/2026-10-07-epi-mig-inventory.md`.

- PROBE-ONLY legacy writers of the historical `ReasoningBand` on the certification bits, kept with `#![allow(deprecated)]` because no mapping onto `Certification3` exists (mapping `Causal` → `Supports`/`Causes` would be invention): `cognitive-shader-driver/examples/{reasoning_band_probe, probe_revision_kanban_hinge}.rs`, `lance-graph-planner/examples/probe_four_plane_causal_medium.rs`. (2026-10-07 Cartesian revision: `entropy_topology_probe` migrated — it writes only topology; `with_topology` is the canonical topology-factor writer and no longer deprecated.)
- Compatibility surfaces kept: `contract::band_reading` (regraded legacy), the deprecated `TrustTexture` / historical-band / untyped writers in `causal-edge`, the legacy lens readers (`truth`, `reasoning_band`), `dismech_counterfactual::EdgeRole::band` (beside the canonical `epistemic_raw5`).
- `CausalEdge64::temporal()` (deprecated) still composes bits 52..63 incl. 59..63 and `Network::evidence_trail` sorts by it — documented meaningless ordering, untouched.
- **What closes it:** removing each once no caller needs it; the probes are records, so they may stay as legacy indefinitely.

## ISS-EPISTEMIC-READINGS-DISAGREE-ON-BITS-61-63 — the affordance law reads 59..63 without the D-ACR-7 contract and contradicts P7a (2026-10-07)

**Status:** RESOLVED 2026-10-07 by operator decision + D-EPI-CANON-0 / D-EPI-MIG-0: bits 59..63 are ONE field, `EpistemicState5`, declared in `contract::epistemic_state5` as the Cartesian `Topology2 × Certification3` (`raw5 = topology | certification << 2`, 24 meaningful / 8 reserved; declared per `(classid, rail, generation)`, projection refuses). The affordance law measures only a projected state; P7a stamps by identity packing and reads through the projection. The probe's pins were replaced by agreement tests (census 24 agree / 0 disagree / 8 reserved), not re-pinned. (An earlier same-day draft used the ten #1370 codes and measured 11 / 0 / 13; it was replaced before merge.) No residue: `ISS-EPI5-CODEBOOK-LACKS-P7A-CONJUNCTIONS` is resolved.

**Was:** OPEN. **Basis:** TEST-PINNED in `cognitive-shader-driver/examples/epistemic_reading_conflict_probe.rs` (D-EPI-CONFLICT-0).

- `contract::band_reading` (D-ACR-7) is the unified 59..63 reading contract: per `(classid, rail)` it declares the truth lens (59..60) and band presence (61..63), and projection refuses an undeclared class, an absent band and untrusted provenance. It declares the two fields separately; it has no joint 5-bit lens.
- P7a (D-GSO-7a) goes through it: class `0x0902` declared `BandPresence::Present`, bits 61..63 read through `project_band` as `0 Open … 5 Causes`, 6..7 refuse.
- The affordance law (`shared/affordance_law.rs`, D-GSO-AFF-0; read by the AFF, CE64-TIME, CE64-NEXTSTATE and STREAMDTO probes) reads `raw5 = spare() << 2 | truth_raw()` with its own unordered codebook, takes no class and checks provenance only. So `raw5 >> 2` is the P7a band, read with a different meaning:
  - a contract-projected `Causes` (5) reads as code 20 = `Related` with topology 0 and refuses (codes 21..23) with topology 1..3; `COUNTERFACTUAL_PROBE` (requires `CAUSES`) is never eligible on it;
  - the only two codes asserting `CAUSES` (1 and 17) sit on P7a `Open` and `CausalCandidate`;
  - two declared codes (25, 30) sit on P7a's refused bands 6 and 7;
  - over all 24 contract × topology cells: 16 refuse, and on the 8 shared cells the `ASSOCIATED` / `RELATED` / `CAUSES` facts agree with P7a's entailment on 3, disagree on 5;
  - on a class the contract refuses (undeclared, or band `Absent`) the affordance law still measures.
- Consequence: `ISS-NO-EVIDENCE-WRITER-FOR-EPISTEMIC-STATE` cannot be closed with P7a as the evidence writer: P7a's certified band would steer eligibility through the wrong codebook.
- **What closes it:** one declared reading. Either the eligibility facts are derived from the D-ACR-7 projections (declared truth lens + declared band) per class, or a joint 5-bit lens is added to `band_reading` and P7a writes through it. Which reading wins is an operator decision. The probe's pins are then replaced by agreement tests, not re-pinned.

## ISS-STREAMDTO-INGEST-WRITES-THE-SINGLETON-ONLY — perturbation ingress has no MailboxSoA arm (2026-10-06)

**Status:** RESOLVED 2026-10-06 — `engine_bridge::ingest_codebook_indices_soa` writes a `StreamDto`'s fields into the owner's `MailboxSoA` through `write_row`, sharing the per-index encoding with the singleton arm (BindSpace is superseded by the SoA); the probe no longer mirrors. Residue resolved by D-MBX-CUTOVER-0: a mailbox driver builds without a BindSpace.

**Was:** OPEN. **Basis:** VERIFIED-IN-CODE + TEST-PINNED in `cognitive-shader-driver/examples/streamdto_circuit_probe.rs` (D-STREAMDTO-0).

- `engine_bridge::ingest_codebook_indices` (fed by the lab serve/grpc wire DTOs; `StreamDto` itself has no production constructor) writes only the BindSpace singleton, which is RETIRE (W7). The driver's mailbox arm can only be fed by a manual mirror (the W2 differential pattern), which the probe uses through `write_row`. The write-back half of the circuit is closed (`ShaderDriver::mailbox_mut`); the ingress half is not.

## ISS-NO-EVIDENCE-WRITER-FOR-EPISTEMIC-STATE — accumulated evidence never reaches what the next cycle may do (2026-10-06)

**Status:** OPEN (2026-10-07 note: since D-EPI-MIG-0 a candidate writer must write a DECLARED canonical state jointly — #1379's revision writer and P7a both do; P7a can now feed the law for `Open`/`Associated`/`Related`/`Causes` under `Direct` without the #1378 disagreement. The production decision stays open.) **Basis:** TEST-PINNED in `cognitive-shader-driver/examples/ce64_cycle_survival_probe.rs` (D-CE64-TIME-0).

- `CausalEdge64::learn` (the shipped fold) revises F/C and plasticity only; it never writes bits 59..63. The #1370 eligibility law reads only bits 59..63 and Pearl. So F/C accumulation, however long it survives, cannot change `EligibleRecipes`. The probe declares the missing step locally (code 3 ↔ 7); no production writer of bits 59..63 from evidence exists (the band writers live in probes only), and `CausalEdge64::learn` itself has no production caller.
- Cross-cycle source identity is not carried: the `SupportLedger` lives one cycle, and the register holds no source set, so two different sources seen in two different cycles never count as two (`sources_split_across_cycles_do_not_combine`). Carrying it would need state the register does not have.
- **What closes it:** a declared, versioned transition from evidence to EpistemicState5 in production (and a decision whether cross-cycle corroboration is wanted, and where its state would live). Not decided by the probe.

## ISS-MAILBOX-ROUTES-WITNESS-WITHOUT-GRAPH — `MailboxSoA` accepts same-slot edges from any graph (2026-10-06)

**Status:** RESOLVED 2026-10-06 as not a `MailboxSoA` defect (D-ALPHA-G-0, `alpha_world_provenance_probe`): the cross-graph delivery is constructed by bypassing the Alpha split tunnel. The world is selected upstream by `SpogTenants` (route to `graph_of(addr)`, `NoTenant` for an undeclared world); `MailboxSoA` works inside an already-selected world and stays graph-blind; `apply_edges` has no production caller. Neither closing option below is taken, and no G check goes into `apply_edges`. The residue moves upstream: the attention-to-edge join does not exist yet, and when it is built it must feed mailboxes from the tunnel's per-world output, as the probe does (OPEN in the D-ALPHA-G-0 entry). The bullets below record the issue as filed. **Basis:** TEST-PINNED in `cognitive-shader-driver/examples/spog_witness_probe.rs`
(`across_graphs_routing_diverges_from_the_spog_reading`). `MailboxSoA::apply_edges`
compares only `edge.w_slot()` with the mailbox's slot and reads no classid.

- Under the SPOG reading (G = `graph_of(classid)`, Witness = sub-context inside G) a
  mailbox accepts an edge from another graph that carries the same slot value.
  Within one graph the routing and the reading agree on all 64 × 64 slot pairs.
- **What closes it:** either a documented rule that a mailbox serves exactly one graph,
  enforced where edges are delivered, or a graph check in `apply_edges`. Production
  change; not made by the probe.

## ISS-LXA-ALPHA-FIT — known/unknown for the COCA bake vs the alpha channel's own definition (2026-09-30)

**Status:** RESOLVED 2026-10-03 — known is NOT alpha: it is the reference set's baked coverage plane (`ReferenceCoverage`, no conversion to/from `AlphaMask`); the attention-recorder half of option (d) is a separate §5 open question. Plan §3.1 DECISION; `.claude/knowledge/reference-frame-vs-motion.md`. The bullets below record the escalation as it stood on 2026-09-30 and are SUPERSEDED: their "uses the alpha split tunnel" premise and the option-(d) recommendation were rejected (known is not alpha; the attention recorder is plan §5 open), and their "What closes it" condition is SATISFIED. D-LXA-3's only remaining blocker is D-LXC-4 (the shared `academic_20k.csv` loader, STATUS_BOARD). **Basis:** VERIFIED-IN-CODE (5+3 council on
`deepnsm-v2-lexical-address-v1`, §3.1).
- The ruling says known/unknown uses the alpha channel split tunnel. The alpha channel
  is defined as not a bake (no digest, discardable whole, `alpha.rs:11-16, 857-861`);
  `claim` writes only a stamp (`alpha.rs:683-716`); the overlay sits only over
  `&[NodeRow]` (`alpha.rs:531`); its bit means "attended". "Known" is a baked, digested
  fact, and F3 (nothing counted at runtime) leaves the write side nothing to carry.
- Options (plan §3.1): (a) baked coverage mask shaped like `AlphaMask`; (b) codebook
  entries as `NodeRow`s; (c) a non-`NodeRow` alpha overlay meaning "measured";
  (d) = (a) plus the unchanged overlay as the attention recorder over the codebook.
  Council recommendation: (d).
- **What closes it:** the operator's choice. D-LXA-3 is blocked until then.

## ISS-CE64-EMIT-INVERSE-BIT2-DISAGREE — the driver packs p64 plane bits as a CausalMask; the inverse reads bit 2 differently (2026-09-30)

**Status:** OPEN. **Basis:** VERIFIED-IN-CODE on `main` `0d31c54f`. `cognitive-shader-driver` `driver.rs` (emission stage) packs `CausalMask::from_bits(h.predicates & 0x07)`, where `predicates` is the p64 predicate-plane byte: bit0 CAUSES, bit1 ENABLES, **bit2 SUPPORTS** (`p64-bridge` `SUPPORTS = 2`). `p64-bridge::edge_to_layer_mask` maps mask bit 2 (confounding) to **CONTRADICTS**. Emit and its inverse disagree on bit 2; three mask vocabularies (rung, Pearl, p64) meet at one byte.
- Found during PR #1303 (closed unmerged); recorded with `deepnsm-v2-lexical-address-v1.md` §6, which does not depend on it.
- **What closes it:** one named mapping in `p64-bridge` used by both directions, with a round-trip test that can fail on bit 2.
- **Also (5+3 council, 2026-09-30):** sites `driver.rs:489`, `p64-bridge/src/lib.rs:74-75, 123-124`. Inference type 1 also sets SUPPORTS (`lib.rs:81`), and `driver.rs:706-720` keeps its own local predicate-bit table; the one mapping must cover both.

## ISS-REPORT-NO-COMPOSITE-KEY-GROUP-FOLD — a 2-D fold costs one pass per partition member (2026-09-23)

> **⊘ ROOT CAUSE SUPERSEDED (2026-10-27).** The symptom and the measurement
> below stand. The cause and the closing condition do not: a composite-key
> group fold already exists. What Report lacks is **destination binding /
> coordinate resolution**, not a fold primitive. The original text is kept
> below as history.
>
> **Status:** OPEN, re-scoped. **Basis:** VERIFIED-IN-CODE at lance-graph
> `aa569bc5`, ndarray `af4910a1`:
> - mask-risc `GroupKey::Pair { hi, lo, stride }` (`ir.rs:505`), executed for
>   Count / MinI32 / MaxI32 / SumSymI32 (`exec.rs:1995-2024`) and power sums
>   (`exec.rs:2056`), with a reference oracle (`reference.rs:695, :740`).
> - Quack `GroupAddr::Pair` lowers onto it (`lance-graph-quack/src/lib.rs:2460`);
>   `tests/duckdb_differential.rs:783-823` checks it against DuckDB.
> - ndarray exports `masked_group_count_u32_pair` and the min / max / sum /
>   sum_sym / power-sum `_pair` siblings (`src/simd.rs:933-957`).
> - `lance-graph-report/src/exec.rs:42-69` names the gap itself: once a compact
>   destination ordinal or functional reference is bound, the existing
>   `GroupAddr::Local` / `Via` keyed fold is the execution primitive.
>   `CoordSpec` has only `Field`, `Bucket` and `MaskSet`, so Report cannot bind
>   a functional reference (`user → department`), a composed route, or several
>   semantic coordinates to one compact destination ordinal.
> - Report deliberately does not lower to `Pair`: `hi · stride + lo` addresses
>   the dense Cartesian product, which is valid only where a consumer asks for a
>   dense mixed-radix destination universe.
>
> **History of the stale premise.** `GroupKey::Pair` / `GroupAddr::Pair` landed
> on 2026-09-23 (`869ba24d`, merged in #1275), the day this entry was filed. A
> Report lowering onto `Pair` was tried and reverted before merge in #1331, and
> `9e26e376` (2026-10-05) moved the gap wording in `exec.rs`; the record is
> `entries/2026-10-05-report-pair-key-and-stack-recon.md`. This entry and the
> D-RPT-5 row were not updated then.
>
> **Open question (replaces "what closes it"):** can a source-attested semantic
> destination be bound to a compact, witnessed local coordinate, so that Report
> uses the existing Quack keyed fold (`Local` / `Via`) instead of one pass per
> partition member? Relation to other contracts, none of which provides this
> binding today:
> - **D-DT64-Q0** (`plans/d-dt64-q0-borrowed-quack-binding-seam-v1.md`, #1799)
>   lists a "global↔local coordinate witness" among its binding components and
>   assigns it to the D-RMAP / EXO-46 preparation membrane. DT64 records and
>   validates bindings. It does not issue local ordinals, and its first
>   executable proof is NOT RUN.
> - **EXO-46** (counted global→focus binding membrane for production) is OPEN.
>   ADMISSION-B (`entries/2026-10-20-six-decisions.md` §1) admits same-table,
>   version-witnessed seeks and frozen codebook decoding as representation
>   translation. It does not admit a position read from another table's column.
>   A `Via` destination must stay inside that ruling.
> - **DR64³** (D-NFC, `plans/d-dr3-holo-onnx-s3a-s3c-v1.md`) is the intended
>   native relational/focus representation, but its third axis has no type
>   (NFR-OP-2 OPEN). Like Report refusing dense `Pair`, Q0 Phase Q3 says a dense
>   cube is not a prerequisite and keeps the direct path when construction cost
>   dominates.
>
> **Not measured yet:** whether a bound compact ordinal turns the 25-pass
> 32×12 / 4M-row case into one keyed-fold pass plus binding cost. That needs
> the binding to exist first, and binding cost has to be counted separately
> from fold cost.
>
> **What does NOT close it (unchanged):** a report-side row loop or a
> population-sized composite key lane. Also: automatic lowering to dense
> `Pair`, and a query-local interner presented as the canonical path (it is a
> fallback only).

**Status (historical, 2026-09-23):** OPEN. **Basis:** VERIFIED-IN-CODE. mask-risc's `GroupKey` is one
`U32` lane or a `Via` hop, so `lance-graph-report` folds the widest coordinate as
the key and evaluates every other coordinate as a PARTITION. A partition is a
member conjunct, run tile-local, one pass per member tuple.

- **Measured:** a 32×12 pivot over 4M rows takes 25 scans / 177 ms (report_bench).
- **Consequence:** a high-cardinality, densely-observed partition side exceeds
  `PlannerPolicy::pass_budget`, and the plan is REFUSED (`ReportError::PassBudget`).
  It is never run slowly, and never allocated densely.
- **What closes it (⊘ superseded 2026-10-27; this fold already existed, see above):** a multi-lane (composite-key) masked group fold in `ndarray::simd`,
  named in mask-risc as a `GroupKey` variant, so that ONE pass folds (a, b) → a
  dense or sparse cell.
- **What does NOT close it:** a report-side row loop, or a population-sized composite
  key lane. Both are forbidden by the missing-capability STOP rule.

## ISS-R2IL-PROBE-HAS-NO-CI-LINE-UNTIL-OGAR-305 — RESOLVED (OGAR #305 merged; step restored)

**Status:** RESOLVED 2026-09-20. AdaWorldAPI/OGAR #305 merged (OGAR main
`a5b852e`) and the step is restored in `rust-test.yml`'s `test` job, after the
`lance-graph-ogar` step, byte-identical to the YAML banked below.

**Verified the way this entry prescribed — from the FILE, never the PR state.**
A merge event is a claim about a pull request; the gate depends on a symbol. Read
`crates/ogar-r2il/src/lib.rs` at `?ref=main`: exactly one `impl CallMask`, and
`pub fn words(&self) -> &[u64]` at :492 returning
`&self.words[..(self.len.div_ceil(64) as usize)]` — sliced to the POPULATION, not
the full `MASK_WORDS` carrier, which is precisely what
`both_sides_span_the_same_words` pins and what its disable ("`words()` widened to
the full carrier") reddens. A `words()` that handed out the carrier would have
satisfied the merge event and failed the probe.

**Then reproduced CI's own configuration**, because the job checks the OGAR
sibling out with NO `ref:` and so compiles against the DEFAULT branch: detached
the local sibling to `origin/main` (the same method this entry used to measure
the 16 × E0599), ran
`CARGO_PROFILE_DEV_DEBUG=0 cargo test --manifest-path crates/r2il-mask-abi-probe/Cargo.toml`
→ **6/6 green, exit 0** (`both_sides_span_the_same_words`,
`and_or_xor_andnot_agree_bit_for_bit`, `not_agrees_including_the_tail`,
`count_agrees_with_the_count_terminal`, `ternlog_reproduces_callmask_s_binary_ops`,
`the_fixtures_actually_discriminate`), then restored the sibling branch (clean).
Running on the local feature branch alone would have proven nothing about CI,
since that branch is not what the workflow checks out.

**The risk this entry existed to keep visible is closed:** the probe is no longer
an excluded crate with no CI line. Original OPEN text preserved below as history.

**Status (historical):** OPEN — one-line follow-up, blocked on a cross-repo merge.
**Basis:** measured. `rust-test.yml`'s `test` job checks `AdaWorldAPI/OGAR` out
with no `ref:`, so `crates/r2il-mask-abi-probe` compiles against OGAR's DEFAULT
branch, where `CallMask::words()` does not exist yet (OGAR #305). Complete log
of run 35513415131: **16 × E0599, one class, all `words`**, `exit 101`.
Reproduced locally by detaching the OGAR sibling to `origin/main` (16 errors)
and restoring (6/6 green).

The step was REMOVED from the workflow rather than left red. The earlier
position — keep it red and rely on merging OGAR #305 first — made a green `main`
depend on human merge ordering that this repo cannot enforce; if #1254 merges
first, `main` carries a red job. A gate arriving one merge later is the smaller
cost.

**To close (one line, no design):** after OGAR #305 is on OGAR's default branch,
re-add to the `test` job, after the `lance-graph-ogar` step:

```yaml
      - name: Run r2il-mask-abi-probe mask-ABI differential (excluded tier, OGAR + ndarray siblings)
        run: cargo test --manifest-path crates/r2il-mask-abi-probe/Cargo.toml
```

**Until then the probe is locally-verified only** (6/6, all disable-verified) and
has NO CI enforcement — which is the actual risk this entry exists to keep
visible, since an excluded crate with no CI line rots invisibly.

## ISS-NDARRAY-CANONICAL-COORDINATE-COUPLES-FLEET-MSRV — one canonical ndarray source imposes one MSRV floor; three repos pin below it (2026-09-20)

**Status:** OPEN. Operator decision, not a dependency-pass side effect.

The CARGO COMPUTE SUBSTRATE LAW (`.claude/knowledge/CARGO-COMPUTE-SUBSTRATE.md`,
rule 3) requires ONE canonical `ndarray` source coordinate across the fleet.
Measured 2026-09-20, that has a price nobody had stated: ndarray master
(`e1ef350`) reports **requires Rust 1.98**, and the fleet does not agree on a
toolchain.

| toolchain | repos |
|---|---|
| **1.98.1** | lance-graph, OGAR, a2ui-rs, stockfish-rs, MedCare-rs, q2 |
| 1.97.1 | tesseract-rs |
| 1.95 | odoo-rs |
| 1.94.0 | ladybug-rs |

`tesseract-rs` and `ladybug-rs` both path-dep ndarray DIRECTLY
(`path = "../../../ndarray"` with `features = ["runtime-dispatch"]`, and
`path = "../ndarray"` respectively), so on current master they are measurably
unable to build against it. Whatever they build against today is an older
checkout.

**So "one canonical source" and "each repo keeps its own toolchain pin" cannot
both hold.** The options are a fleet-wide 1.98 bump, a pinned older ndarray
`rev` as the canonical coordinate, or an explicit two-tier split — each with
consequences outside a dependency pass.

**Do NOT resolve this by bumping three toolchains inside a unification PR.**
`cargo-substrate-architect` is instructed to report it and stop; the card names
this issue id.

Method note: `tesseract-rs`'s own CLAUDE.md records a 1.97.1 pin and
`stockfish-rs`'s records 1.95 while its `rust-toolchain.toml` says 1.98.1 — the
FILES were read, not the prose, per this workspace's own rule that a document
is not evidence about the state of the tree.

## ISS-DISMECH-SEAM-INVERTED-BOTH-WAYS — counterfactual adjudication CORRECTED; cleanup pass closed (2026-09-19)

⊘ The census addendum below says the DisMech `Verdict{Consistent,
Inconsistent}` should collapse into `revision::CounterfactualVerdict`.
**Corrected:** collapsing it discards the two-arm measurement. `Consistent →
Inconsistent` supports `Necessary`; `Consistent → Consistent` supports
`Dispensable`; `Inconsistent → Consistent` and `Inconsistent → Inconsistent`
are NOT automatically the same adjudication. The cut therefore preserves the
factual and without-step readings as `CounterfactualAttack { factual,
without_step, … }` with `adjudicate() -> CounterfactualVerdict`, and **a
falsifier over all four quadrants lands before the local reading type is
deleted**. Everything else in the addendum stands: no new
`counterfactual_replay.rs`; the structural mechanics sit beside the generic
replay core.

Also closed by the cleanup pass: `Support / Partial / Refute / NoEvidence` is
NOT promoted to a generic `Stance` (the SPOG / `f,c` model gets first refusal),
and **DisMech archaeology stops here** — the seam is now accurately recorded;
the next DisMech action is the implementation PR, on operator word.

## ISS-DISMECH-SEAM-INVERTED-BOTH-WAYS — census addendum: the generic counterfactual home ALREADY EXISTS (2026-09-19)

⊘ The revised cut below still says "extract counterfactual under a
domain-neutral name" as if a new module were needed. It is not. Read from the
tree, three counterfactual surfaces predate the DisMech one:

| module | what it is | consumers |
|---|---|---|
| `lance-graph-contract/src/counterfactual.rs` (546) | D-ATOM-4 — split resolution: minority pole deposited as the CE64 −6 mantissa (`InferenceType::Counterfactual`), `EpisodicEdge` trait, `CounterfactualMailbox` (ghost tier), `revise_if_minority_wins`, `RevisionOutcome` | `lance-graph/src/reasoning.rs`, `lance-graph-cognitive/world`, planner `nars_engine.rs`, contract `scenario.rs`, + tests/examples — a LIVE generic surface |
| `lance-graph-contract/src/revision.rs` | `CounterfactualVerdict{Necessary, Dispensable, NotRun}` — the load-bearing question, adjudicated in the Fusion → Counterfactual → Revision docket | revision policy |
| `lance-graph-cognitive/src/world/counterfactual.rs` (286) | binding substitution on fingerprint worlds — explicitly NOT do-calculus (its own doc says so) | re-exported by `reasoning.rs:44` |
| `lance-graph-planner/src/dismech_counterfactual.rs` (674) | cut-one-step-and-replay-both-arms over a recorded `CausalEdge64` chain; **already `impl EpisodicEdge for CounterfactualEdge`** (`:64`) — it consumes the generic contract today | none in production |

**Consequence for PR-B:** no `counterfactual_replay.rs`. The cut-one-step
mechanics are the missing *structural* arm (an actual edge severed, which the
cognitive module says it lacks) and land beside the generic replay core as a
method of the recorded chain, and its `Verdict{Consistent, Inconsistent}` +
`EdgeRole::is_load_bearing` collapse into the EXISTING
`revision::CounterfactualVerdict{Necessary, Dispensable, NotRun}` — one verdict
type for one question. Four modules named counterfactual is the drift; the cut
must leave three that each answer a different question (split-pole deposit /
load-bearing adjudication / fingerprint substitution), not add a fourth
generic name.

## ISS-DISMECH-SEAM-INVERTED-BOTH-WAYS — cut REVISED per operator ruling (2026-09-19)

⊘ Supersedes the PR-A/B/C shape in the entries below. Ruling and census:
`E-WE-THINK-WITH-OGAR-GRAPHS-OGAR-DOES-NOT-DO-THE-THINKING-1`.

- **PR-B (lance-graph) lands FIRST and alone** — it needs no new OGAR code:
  delete the mirror and the three source enums from the contract; extract
  replay + counterfactual under domain-neutral names with a GENERIC predicate
  validator; reconcile the counterfactual verdict with
  `revision::CounterfactualVerdict`; delete the stance policy in candidates
  (zero independent consumers); `lance-graph-ogar` test = the same replay
  program under `ogar_dismech::by_index` AND `ogar_ro::by_index`; fence test as
  hygiene. Re-scope `dismech-causal-replay-v1.md`; retarget `nan-ci-mode-v1.md`
  pointers. **No `Stance`. No parser moves into lance-graph or OGAR.**
- **PR-A (source side) waits on the open decision** — where the token parsers
  live (`dismech-rs` vs `ogar-dismech`). Until then the only reader,
  `medcare-dismech/freeze.rs`, keeps its local fail-closed match.
- **PR-C (MedCare)** — `freeze.rs:66-70`'s "known follow-up" is retargeted
  away from the mirror to wherever PR-A's decision lands; no mirror edge is
  ever acquired.

## ISS-DISMECH-SEAM-INVERTED-BOTH-WAYS — the MedCare-rs bank, read (2026-09-19)

The two entries below map the lance-graph and OGAR banks; this reads the
domain consumer itself (MedCare-rs `90eb1f9`). Architecture only — no cohort
content, no codebook, nothing private crosses into this public board.

**Finding: MedCare-rs is already on the correct side of the seam in code, with
ONE pending edge pointed at the contaminated mirror.**

| edge | state | reading |
|---|---|---|
| `medcare-cohorts` → `ogar_dismech::{RELATIONS, CAUSES}` (`provenance.rs:357,390`; Cargo dep `ogar-dismech` from OGAR `main`) | LIVE | the falsifier is written against the REAL mint, and its own doc comment says why: a mirror could drift, the table cannot. Its `Cargo.toml:71` states the rule outright — *lance-graph stays concept-blind*. This is the direction the ruling wants, already practised |
| `medcare-dismech` (offline bake tool, 4,074 lines) → lance-graph / OGAR | **NONE** | deps are `serde`, `serde_yaml`, `serde_json`, `flate2` only; zero consumers outside itself; five standalone binaries. It does not touch the inversion |
| `medcare-dismech/src/bin/freeze.rs:66-70` → `lance_graph_contract::dismech_evidence::DismechTopology::from_source` | **PENDING, documented as a "known follow-up"** blocked only by a lock bump | ⊘ this would be the FIRST real consumer of the contract mirror from a domain repo — it deepens the inversion from the consumer bank the moment the lock moves. **Redirect:** the typed parse of a DisMech source token is DisMech knowledge; it belongs in `ogar-dismech`, which today exports the vocabulary (`RELATIONS`, `CAUSES`, `by_index`, `DisMechVocabulary`, `plug_into`, the search ops) but **no `from_source` typed parse** — that capability exists only in the mirror. Moving it is part of the cut, not a separate task |
| `docs/CAUSALITY_V3_DISMECH_CONTRACT.md` | prose | already commits to the right shape: vocab in `ogar-dismech` (§7.1, :155, :440), corpus as a data artifact never compiled in, lance-graph's role limited to generic `NodeRow` / bake precedents (:932-959). It names `lance-graph-contract` as the *type* provider, not the *vocabulary* provider — consistent with the ruling |

**Consequence for the resolution shape:** the cut has a third acceptance
condition beyond the two negative/positive tests — **no consumer repo may
acquire an edge to the mirror while it still exists.** The MedCare follow-up is
the one known candidate; it is redirected to `ogar-dismech` (which grows the
typed parse) rather than waiting for the mirror to vanish under it. `dismech-rs`
itself is not a local checkout here and was not read; MedCare's plans describe
it as the public oracle that stays boring and as the origin of `graph.rs`'s
port — the domain bank below `ogar-dismech`, exactly where the direction puts it.

## ISS-DISMECH-SEAM-INVERTED-BOTH-WAYS — resolution shape CORRECTED (2026-09-19)

⊘ The entry below proposes, as step (1), *"rename the generic 80 % domain-neutral
… plus a `pub use` shim"*. **Withdrawn.** A rename leaves the inversion
structurally intact under a new spelling, and a `cfg`/feature flag would leave
it intact and asleep. Neither cuts the strip. The dependency direction is the
whole repair:

```
lance-graph      generic substrate ONLY — replay / counterfactual / mask / evidence mechanics
     ▲  reused by
ogar-dismech     (exists: OGAR/crates/ogar-dismech) — DisMech vocabulary, bindings, adapters
     ▲  activated only when composed with
dismech-rs       the disease / mechanism domain
```

**The salvage is asymmetric, per line of code:** genuinely generic → EXTRACT
into domain-neutral lance-graph machinery (a real home, not a renamed file);
knows anything DisMech-specific → MOVE to `ogar-dismech`; exists only because
the two were entangled → DELETE. `lance-graph` neither knows DisMech exists nor
carries a dormant mirror.

**Measured edges, all read from the tree:** the only consumer of
`lance_graph_contract::dismech_evidence` outside itself is
`lance-graph-ogar/src/lib.rs:228,320,342`, which imports it *as `mirror`* to
assert parity against `ogar_dismech::RELATIONS` — i.e. the mirror's sole
purpose is to be compared with the thing it mirrors. That is the "just in case"
copy, and it goes. The three planner modules have zero production consumers
(one doc comment `cache/nars_engine.rs:490`, one example
`examples/house_differential.rs:164`). Origin: `.claude/plans/dismech-causal-replay-v1.md`
(D-DCR-1), which must be re-scoped or archived with the same PR.

**Two acceptance tests, in this order:**
1. **Negative:** `lance-graph` compiles, tests, documents and explains every
   public concept with no `dismech` token in any crate under `crates/` except
   `lance-graph-ogar` (which is the seam and may name the OGAR crate). A grep is
   the finder; the fence test is the decider.
2. **Positive:** `ogar-dismech` + `dismech-rs` bind onto the generic mechanics
   **without modifying lance-graph.** If a binding needs a lance-graph change,
   that change is a generic capability with a generic name — or the binding is
   wrong.

Generic concepts a contract MAY expose because they are lance-graph's own:
vocabulary id, predicate ordinal, evidence stance, replay step, `CausalTopology`.
Concepts it MUST NOT: `DISMECH_PREDICATES`, `DismechTopology`, `dismech:{name}`,
corpus counts, `Supports` semantics — all `ogar-dismech`'s to supply.

## ISS-DISMECH-SEAM-INVERTED-BOTH-WAYS

**Status:** OPEN. **Filed:** 2026-09-19. **Severity:** high — a live
bidirectional domain inversion in the thinking substrate, measured, not fixed.

Present on this branch: `lance-graph-planner/src/{dismech_candidates,
dismech_counterfactual, dismech_replay}.rs` (1,941 lines) and
`lance-graph-contract/src/dismech_evidence.rs`. Per #1224's own measurement
(closed, unmerged), 80 % of the planner lines are generic counterfactual-replay
algebra under a domain filename; `dismech_candidates.rs` (394 lines, 21 domain
refs) is genuinely domain-bound. Both directions of the inversion are therefore
still in the tree.

**Resolution shape (not yet scheduled):** (1) re-home the generic 80 % under
domain-neutral names in the planner with no behaviour change — a rename plus a
`pub use` shim under I-LEGACY-API-FEATURE-GATED; (2) move `dismech_candidates`
and the evidence vocabulary to the MedCare-rs / `ogar-dismech` adapter side of
the loco seam; (3) a fence test: no `dismech` token in `lance-graph-planner` or
`lance-graph-contract` sources afterwards. `nan-ci-mode-v1.md` depends on the
generic half only (its own count: zero references to `dismech_candidates`), so
(1) must land before or with any work on that plan. **Not a #1224 revival** —
#1224 added domain semantics; this removes them.

## ISS-TWO-THINGS-ARE-NAMED-R2IL-AT-OPPOSITE-ENDS-OF-THE-LADDER

**Status:** OPEN. **Filed:** 2026-09-19. **Severity:** high — this is the exact
shape that flattened T1 and T2 earlier the same day.

Two distinct things carry the name **R2IL**:

1. **T3 R2IL** — `.claude/knowledge/membrane-tiers.md:24-25`: *"R2IL | emits T3
   artifacts | T3's vocabulary (names, outcomes) | an outcome | its ceiling IS
   T3's; door-knocker test (layer-boundary-warden)"*, listed beside the Java
   facade, OGAR `ActionDef` and low-code. An INTENT surface.
2. **Microcode R2IL** — `r2sleigh/crates/r2il` (a strongly-typed Ghidra-P-code
   IL: sized varnodes, explicit address spaces, serde) and its proxy
   `OGAR/crates/ogar-r2il` (that opcode set as an `ogar_loco::Vocabulary`, 82
   arities, drift-tested, no `r2sleigh` dep). BEHAVIORAL microcode, far below
   T3 — `ogar-loco/src/basin.rs:94-98` calls it "the thinking IR".

Verified at OGAR `5055b06`, r2sleigh `99d2553`.

**Why it must be resolved before either is built against:** a session reading
`membrane-tiers.md` will place *any* R2IL at T3 and apply the door-knocker test
to behavioral microcode that belongs several tiers down — or, inversely, read
the OGAR vocabulary seam as licence for an intent surface to carry opcodes. The
identical collision (a name used at two tiers) produced
`E-DO-NOT-BACK-DATE-A-NEW-LAW-ONTO-AN-OLD-DOCTRINE-1`'s T1/T2 flattening hours
earlier in this arc.

**Not resolved here** — renaming either is an operator call, and both names are
load-bearing in their own repos. What this issue does is record that the two
exist, that they are NOT the same thing, and that any plan naming "R2IL" must
say which one it means until one is renamed.

Cross-ref: `E-A-VARNODE-IS-NOT-A-BUFFER-R2IL-IS-MICROCODE-FOR-MASKED-THINKING-1`.

## ISS-WITNESSED-RANGE-DOES-NOT-ATTEST-PLANE-ORDER (2026-09-18) — OPEN (D-DIAMOND-1, found in review of #1250)

**What it is.** `Filter::prefix_facet`'s `Bound` lowering emits `Cmp::Range { lo, hi }`
where `lo`/`hi` are **ordinals in the sealed lane's order**. `SealedFacetLane::seal`
sorts its own private key vector. Nothing ties that order to the order of the `Planes`
the program actually executes over: `lane_col` is provenance only, `Pred::Range` reads
no lane, and a `Planes` value carries no order identity. If the planes are in their
original order — or belong to any other same-sized lane — the range selects or
aggregates unrelated rows, and no layer can tell.

**Why it is not closed by this PR.** Closing it needs one of two substrate changes,
neither of which belongs in a probe arc:

- `seal` exposes its permutation, and the caller is required to apply it to every
  aligned plane (making the planes definitionally the lane's order); or
- the execution surface gains a row-order identity that a witness can attest against,
  so the check is mechanical rather than a caller promise.

**What was done instead.** The precondition is now stated explicitly on
`Filter::prefix_facet` as a caller obligation, and `PrefixLowering::Bound` carries the
lane's `version` and order-sensitive `digest` so an execution layer that DOES know its
own row order can reject a mismatch one level up. A test asserts the evidence actually
reaches the caller. That makes the gap detectable and recorded; it does not make it
enforced.

**Falsifier when it is closed.** Build planes in a deliberately different order from
the sealed lane, run a witnessed prefix, and assert the mismatch is refused — not that
it returns a plausible wrong answer. No such test can be written today, which is the
issue.

## ISS-SHARED-PREFIX-TILES-CLASSID-INVERSION (2026-09-18) — RESOLVED at the lens (D-DIAMOND-1 R1, commit 1); recorded because it was latent, not because it was live

**What it was.** `FacetCascade::shared_prefix_tiles` — the whole-facet 8-tile prefix
lens, "classid tiles 0–1 first, then the 6 cascade tiers" — ran `trailing_zeros / 16`
straight over `as_u128()` of the LE image. Since the canon-high flip
(`ogar_codebook::ClassidOrder::CanonHigh => (canon << 16) | custom`,
D-CLASSID-CANON-HIGH-FLIP), the LE image holds **`custom` (APP_PREFIX) at bytes `[0..2)`
and `canon` (the concept) at `[2..4)`**, so the lens read tile 0 = app, tile 1 = concept:

- **the semantic prefix is canon-first** — the concept is the shared, coarse thing; the
  app prefix is the fine, per-render thing (OGAR `OGAR-CONSUMER-BEST-PRACTICES.md`);
- **the raw LE byte order is custom-first at the classid boundary** — a property of
  storing a `u32` little-endian, not a traversal order anyone chose;
- **zero current callers** — verified by reading (`shared_prefix_tiles` /
  `prefix_distance` appear only in `facet.rs` and its tests), so nothing shipped read
  the inverted count;
- **latent until whole-facet traversal used the lens** — which is exactly what
  D-DIAMOND-1 proposes, and how it was found: `shared_prefix_tiles(account.move@odoo,
  account.move@medcare)` was `0`, `shared_prefix_tiles(account.move@odoo,
  res.partner@odoo)` was `1`.

**What changed.** Only the projection: the two classid tiles of the XOR are swapped
(`rotate_left(16)` on the low 32 bits) before counting. **The stored LE image, the ABI and
every serialized form are unchanged** — F1 asserts the bytes byte-for-byte before and after.
One existing test expectation flipped (`redout_is_granularity_free_and_orthogonal`: flipping
image bit 0 flips `custom`, so the corrected lens reports 1 shared tile, not 0), annotated
in place. Red-first: F1 and the F5 depth test failed against `a2a51012` before the fix.

**Why it is worth an entry though nothing shipped read it.** It is the −32 smell of
`three-prefix-fold-carriers.md` §2 one layer down: a coordinate system (LE integer
storage) leaking into an operation that wanted a different one (coarse→fine hierarchy).
The cure is the same doctrine as #1248 — bytes are stored, integers are projected — and
the R2 witness is built on the projections (`semantic_tiles`, `cmp_numeric_projection`),
never on byte order, so the inversion cannot recur on the bound path.

## ISS-EDGE-BLOCK-WAS-A-SECOND-TYPE-FOR-THE-SAME-FACET (2026-09-17) — RESOLVED at the type; the readers that still split at 12 are the named residue

**Operator ruling (verbatim, 2026-09-17):** *"It's forbidden for the edge block to even
know it's an edge block — it's just another content blind facet cascade."* And the diagnosis
that preceded it: *"what you call edge codec flavor … quoting 12+4 in/out family is a V1
contamination."*

**The contamination:** bytes 16..32 of the node row had their own type, `EdgeBlock
{ in_family: [u8; 12], out_family: [u8; 4] }`. The canon had already regraded the `12 + 4`
carving as *"NOT the layout … V1-LEGACY READING"* (CLAUDE.md § CANON), but a struct with
those two field names IS that reading, stated as a type — and every reader that touched
`.in_family` / `.out_family` re-asserted it. A session drafting an ontology edge reading
(this one) reached for a *fourth* `EdgeCodecFlavor` and a *second* view type beside it,
and wrote a test that pinned the 12+4 split as the baseline the new reading sat beside.
That draft was discarded; this is what replaced it.

**Resolved at the type (this branch):** `pub type EdgeBlock = FacetCascade;` — the second
16 bytes are the same `4 + 12` content-blind facet as the key. Byte positions unchanged;
`NodeRow`, `node_rows_from_le_bytes`, every `EdgeBlock::default()` and every equality
compile unchanged (OGAR `lance_sink.rs` pulls the contract from git `main` and uses only
`default()` / `==`, so it is unaffected until merge and unbroken after). 
`FacetCascade::as_bytes_mut` added (same `SAFETY` pattern as `as_bytes`) so the in-place
writers have a lens. `EdgeCodecFlavor` stays: it is how a ClassView READS the second facet,
which was always its job.

**The residue — readers that still split the 16 bytes at 12 on their own authority** (all
migrated to `as_bytes()[..12]` / `[12..]` mechanically so the bytes they read are exactly
the bytes they read before; none was redesigned, per the "alias only" scope):

| site | what it still believes |
|---|---|
| `lance-graph/src/graph/mailbox_scan.rs` `edge_slots_coarse` → `EdgeNeighbors { in_family, external }` | 12 local + 4 external |
| `lance-graph-contract/src/soa_graph.rs` render (`domain.in_family_edge` / `out_family_edge` labels) | two edge kinds by byte position |
| `lance-graph-contract/src/aiwar.rs` (writes bytes 12..16 as "the 4 canonical out-of-family slots") | 4 adapter slots |
| `symbiont/src/{domino,key_render,kanban_loop}.rs` (⊘ deprecated crate) | ring neighbour at byte 0, adapter at byte 12 |
| `lance-graph-callcenter/src/graph_table.rs` test fixture | adapter byte 0x0B at byte 12 |
| `deepnsm/examples/tri_fidelity_edges.rs`, `perturbation-sim/examples/reinforce.rs` (prose only) | "12 in-family + 4 out-of-family" |
| `EdgeCodecFlavor::CoarseOnly` doc comment | "the 12+4 block read literally" |

Each becomes correct the moment its ClassView names what the second facet's prefix and
rails mean for that class — which is the whole point: the READING belongs to the class,
never to the slot. Closing this issue = every row above reads through the ClassView (or is
deleted with its crate).

## ISS-MASK-RISC-HAD-NO-RANGE-OP (2026-09-17) — PARTLY RESOLVED: the IR op shipped; the quack lowering still waits on ordering knowledge

**The chain, as found:** `ndarray::simd::mask_set_range(out_words, lo, hi)` is on the
facade (`simd_masking_ops.rs`, `pub fn mask_set_range`) — a three-pass contiguous fill,
no per-row compare. `lance-graph-mask-risc`'s IR had **no op that reaches it** (`ir.rs`
`Pred` was the ten lane predicates and nothing else). So `lance-graph-quack`'s
`Filter::prefix_u64` — *"the closest DuckDB comes to the V3 address"*, matrix row R5 —
lowered an address prefix to a full `MatchU64` ternary SWEEP, and its own doc said
*"NOT yet a range WRITE … waits on the primitive."* The primitive existed; the IR
name did not. **ndarray has it → mask-risc can't name it → quack sweeps.**

Why it matters: on an address-ordered lane a prefix names ONE contiguous subtree, and
that is the whole reason V3 has the survivor-skip lever at all — `adaptive_order_probe`'s
clustered regime skips **99.61 %** of words precisely because the prefix term's
survivors fill one block. A range write makes that selection free instead of a sweep
that happens to be cheap. It is also the "mask from root, O(1) adjacent" half of the
similarity question (`E-…-POPCOUNT-×-SELF`, LATEST_STATE 2026-09-15 (6)–(8)) as an IR
op rather than a per-row match.

**Resolved 2026-09-17 (this branch):** `Pred::Range { lo: u32, hi: u32 }` — rows
`lo <= i < hi`, reads no lane; exec = `mask_set_range` (+ `mask_and_assign` under a
gate); oracle = row-index predicate; `ExecError::RangeOutOfBounds` for `lo > hi` or
`hi > n_rows`, refused by the shared validator before any write. Three differential
tests across the eight row counts (word-edge shapes incl. 63/64/65; `== hi − lo`
counted through the EXECUTOR; identical refusal). Disable-verified: an off-by-one in
the exec arm fails two of the three.

**Still OPEN — the lowering.** `Filter::prefix_u64` still emits the sweep, and
correctly so: the IR does not know whether a lane is address-ordered (a V3 table's
row address is its rail; a borrowed `&[u64]` of edge targets is not), and quack's
`Filter` carries no ordering evidence. Lowering a prefix to `Range` on an unordered
lane is a wrong answer, not an error. The remaining arm is therefore on the planner
side: an ordering witness on the lane (or on `Col`) that licenses `prefix → Range`.
Until it exists the sweep is the honest lowering, and the quack doc now says exactly
that.

**Also named, not built:** `mask_set_range` has no `_under` sibling on the facade;
the gated form here is two passes (`set_range` then `and_assign`). One fused pass is
a T1 follow-up, measured-then-pinned like every other facade member.

## ISS-NIBLEPATH-FOLD-IS-CARRIER-2-UNMASKED (2026-09-17) — OPEN, the one prefix fold that genuinely wants a mask, and does not have one

`NiblePath::common_prefix_depth` (`crates/lance-graph-contract/src/hhtl.rs`, `fn common_prefix_depth`) is
carrier 2 per `.claude/knowledge/three-prefix-fold-carriers.md`: 16 nibbles packed into
one `u64`, sub-byte, no byte addresses. It walks depth-by-depth, each step a shift, an
`Option` construct and a two-field compare:

```rust
while d < max {
    match (self.prefix(next), other.prefix(next)) {
        (Some(a), Some(b)) if a.path == b.path && a.depth == b.depth => d = next,
        _ => break,
    }
}
```

Up to 16 iterations for what is `((self.path ^ other.path).leading_zeros() >> 2)` clamped
to `min(self.depth, other.depth)` — root-first, so `leading_zeros`, not `trailing_zeros`.

**Live, not hypothetical:** `crates/lance-graph/src/graph/mailbox_scan.rs` (`pa.common_prefix_depth(pb)`) calls it for
CAKES nearest-ranking (`E-PANCAKES-IS-RADIX-IS-HHTL`). Two further local copies of the
same fold shape exist over `HhtlKey` in `crates/perturbation-sim/examples/`
(`outage_over_hhtl_hops.rs:76`, `basin_placement_learning.rs:76`) and should be
classified with it.

**This is the opportunity the 2026-09-16 sweep was reaching for and applied to the wrong
carrier** (`E-THREE-CARRIERS-THREE-FOLDS-1`). Which is exactly why it must NOT be rewritten
on that entry's authority: **CONJECTURE until probed on this carrier.** Gate: the four-arm
harness from `examples/facet_axis_lcp_probe.rs`, re-armed for `NiblePath`, with workloads
covering `EMPTY`, unequal depths, ancestor pairs, and full-16 agreement — the depth clamp
and the edge cases are where a fast prefix fold gets quietly wrong.

Sequencing and the gates: `.claude/plans/three-carrier-blast-radius-v1.md` steps 4–5.

## ISS-LANCEDB-038-NEEDS-REMOTE-TO-COMPILE (2026-09-15) — OPEN, upstream bug, our `lancedb-sdk` feature does not build

`lancedb 0.38.0` does not compile with its own default feature set. Measured, reading the
vendored crate:

| site | fact |
|---|---|
| `Cargo.toml` | `default = []` — so `default-features = false` on our side is a **no-op** |
| `src/error.rs:111` | `Error::Http` is `#[cfg(feature = "remote")]` |
| `src/lib.rs:188` | `pub mod job;` — **not** gated |
| `src/job.rs:56,66` | uses `Error::Http` unconditionally |

Result: `error[E0599]: no variant named 'Http' found for enum 'error::Error'`, twice,
inside lancedb itself. Reproduce with
`cargo check -p lance-graph --features lancedb-sdk`.

**Not ours and not new.** `lancedb = { version = "=0.38.0", default-features = false }` is
on `main` (the `lancedb` key in the root `Cargo.toml`'s `[workspace.dependencies]`),
landed with the lance-11 / lancedb-0.38 bump (#1190). Nothing
caught it because `lancedb-sdk` is optional, off by default, enabled by no workspace
member, and reachable in CI only through `rust-publish.yml`'s `--all-features` — a
workflow that never runs on push. See
`E-A-CHECK-THAT-CANNOT-RUN-IS-INDISTINGUISHABLE-FROM-A-CHECK-THAT-PASSES-1`.

**Candidate fix, NOT applied here:** add `features = ["remote"]` to the workspace `lancedb`
entry. `remote = ["dep:reqwest", "dep:http", "dep:urlencoding", "lance-namespace-impls/rest",
"lance-namespace-impls/rest-adapter"]` — no aws, so it does not reintroduce the
`aws-smithy` breakage. Deliberately deferred: it adds `reqwest` to anyone enabling
`lancedb-sdk`, which is a dependency-graph decision that wants its own measured PR rather
than a tail-end change in a PR about something else. The alternative — report it upstream
and pin the fixed patch — is also open.

**Blast radius, measured** — every crate that can reach the crate, and whether anything
turns it on:

| crate | declaration | default-on? |
|---|---|---|
| `lance-graph` | `lancedb-sdk = ["dep:lancedb"]` | no — its `default` list omits it |
| `surreal_container` | `lancedb-sdk = ["dep:lancedb"]` | no (`default = []`) |
| `holograph` | a feature literally NAMED `lancedb` — but it maps to `["dep:lance"]`, i.e. it does **not** pull the lancedb crate | n/a |

So **two** unbuildable `lancedb-sdk` features exist, not one, and a fix must clear both.
Nothing enables either, which is why `cargo check --workspace` is EXIT 0 and always has
been. The `holograph` entry is a naming trap worth knowing about separately: a feature
called `lancedb` that has nothing to do with lancedb.

Until then `lancedb-sdk` is a declared-but-unbuildable feature, the same status
`aws-sdk` carries, and both are excluded from the publish verification list.

## ISS-PUBLISH-FEATURE-LIST-CAN-DRIFT (2026-09-15) — OPEN, low severity

`.github/workflows/rust-publish.yml` no longer passes `--all-features`; it passes an
explicit list of every `lance-graph` feature except the two that do not build —
`aws-sdk` (ISS-AWS-SMITHY-…) and `lancedb-sdk` (ISS-LANCEDB-038-NEEDS-REMOTE-TO-COMPILE).
That was forced: the publish step runs a verification build, and `--all-features` enables
both. Measured — `cargo check -p lance-graph --all-features` exits **101**; the explicit
list exits **0**.

**The residue:** a feature added to `crates/lance-graph/Cargo.toml` later is silently NOT
covered by the publish verification, where `--all-features` would have picked it up for
free. The list was verified complete at landing by parsing both files and diffing the sets
(`declared - passed == {aws-sdk, lancedb-sdk}`, `passed - declared == {}`) — but that was a
one-off, not a gate.

**The real fix, ~20 lines, not done:** a CI check that parses `[features]` out of
`crates/lance-graph/Cargo.toml`, parses the `args:` line out of `rust-publish.yml`, and
fails when the difference is anything other than the two known-broken names. Same shape as
the existing `append_only_gate.py` / `supersession_index.py` gates, and it would also make
the two exclusions expire loudly instead of silently outliving their cause.

Severity is low: the publish workflow runs only on `release: released` /
`workflow_dispatch`, and a drift there costs one failed release job, not a bad artifact —
the verification build failing is precisely what *stops* the publish.

## ISS-AWS-SMITHY-BREAKS-THE-WORKSPACE-BUILD-AND-THERE-ARE-TWO-REMEDIES (2026-09-15) — ⊘ RESOLVED SAME DAY, and the recorded cost was WRONG

**Resolved by the operator's own framing — "make it optional so that later we fork 1.7 and fix
it if we ever want it"** — which is better than either remedy below, because it keeps the
capability addressable instead of deleting it. `lance` now takes `default-features = false` plus
its own default list MINUS `aws`, and `lance-graph` gains an opt-in `aws-sdk = ["lance/aws"]`.
**Measured after: `cargo check --workspace` EXIT=0 in 2m56s** — the job that had been red on
`main` and every branch.

**⊘ The cost recorded below ("drop lance's `aws` feature → costs S3 object-store support") was
WRONG, and the operator caught it** by asking whether this was the native AWS library rather
than Tigris/Railway S3 slab hydration. It is the native SDK. `lance-io`'s `aws` feature bundles
TWO unrelated things — the AWS SDK (`aws-config`, broken) and `object_store/aws`, the generic
S3-COMPATIBLE backend — and only the first is dropped, because `object_store = { features =
["aws"] }` is declared DIRECTLY by the workspace and by `crates/lance-graph`. Verified:
`aws-smithy-json` ABSENT, `aws-config` ABSENT, `object_store` feature `aws` still ENABLED, and
`--features lance-graph/aws-sdk` brings `aws-config` back (so the switch is real, not
decoration). `lance-graph-hydrate`'s slab hydration is untouched — it drives `object_store`
with `aws_endpoint` + `aws_virtual_hosted_style_request = false`, an S3-compatible endpoint,
and never names the SDK. **Nothing in this workspace references `aws_config` / `aws_sdk_*` /
`aws_credential_types` at all.** What is actually lost: AWS-*native* credential machinery only
(IMDS, SSO, STS assume-role).

**A past session had already built the insurance that makes this safe.**
`crates/lance-graph/Cargo.toml`'s `[dev-dependencies]` `object_store` entry declares
`object_store/aws` directly and says why:
*"slimming them to `default-features = false` is a plausible future move — and it would silently
remove S3 from THIS crate's own S3 callers … it makes the capability this crate USES a thing
this crate ASKS FOR."* That is exactly this move, anticipated.

**Upstream has no fix, and checking told us the root cause.** This repo is a fork of
`lance-format/lance-graph`, which is fully green — because it **tracks a `Cargo.lock`** pinning
`aws-smithy-json 0.61.5` / `aws-smithy-types 1.3.2`, and sits on `lance 1.0.1` /
`object_store 0.12.4`, ten majors behind. It carries no aws-smithy pin, patch or workaround;
grep finds the string nowhere in its tree. So there was nothing to port — its immunity is the
tracked lock we deliberately removed (`ISS-STALE-AUTHORITY-LOCKS-RESIDUE`, 2026-09-04), which
is why our CI re-resolves into newly-published breakage on every run. That is a THIRD remedy
(restore a tracked lock) and the only one that reverses a prior ruling; not taken.

The original entry follows unchanged.

## ISS-AWS-SMITHY-BREAKS-THE-WORKSPACE-BUILD-AND-THERE-ARE-TWO-REMEDIES (2026-09-15) — OPEN, repo-wide, operator decision

**`cargo build --workspace` fails on `main` and on every branch**, in a third-party crate, and
it is NOT a resolver problem — no version selection fixes it:

```text
error[E0308] aws-smithy-json-0.63.0/src/codec/deserializer.rs:707
              expected `DocumentObject`, found `HashMap<String, Document>`
error[E0004] aws-smithy-json-0.63.0/src/serialize.rs:36  non-exhaustive patterns
```

`aws-smithy-types` 1.7.0 changed `Document::Object` to take a `DocumentObject` and marked
`Document` `#[non_exhaustive]`; `aws-smithy-json` 0.63.0 has not caught up. `aws-smithy-json`
declares `aws-smithy-types ^1.6.1`, so it ALWAYS resolves the breaking 1.7.0, and the newest
`aws-config` 1.12.0 requires `aws-smithy-json ^0.63.0` and cannot reach the fixed 0.64.0. This
repo tracks no `Cargo.lock`, so every CI run resolves fresh and picks the incompatible pair.
Jobs affected: `linux-build`, `test`, `member-tests`, `test-with-coverage` — all four die at the
same `cargo build --workspace` step, before any test body runs.

**There are TWO remedies and both are operator decisions. Neither is a pin-vs-nothing choice.**

| remedy | cost | touches the pin whitelist? |
|---|---|---|
| exact-pin `aws-smithy-types` | a FIFTH pinned coordinate | **yes** — `CLAUDE.md`: nothing outside lance/lancedb/arrow/datafusion is pinned at all |
| drop lance's `aws` feature | S3 object-store support | **no** |

**The second one is the newly-established fact, and it is TESTED rather than inferred.**
`aws-config` is an OPTIONAL dependency of `lance-io` behind its `aws` feature; `lance` takes
`lance-io` with `default-features = false` and re-exposes `aws = ["lance-io/aws"]` inside its own
default. So the chain is feature-reachable from our side:

```toml
lance = { version = "=11.0.0", default-features = false, features = [
    "azure", "gcp", "oss", "huggingface", "tencent", "tos", "goosefs", "geo",
] }
```

`cargo tree -i aws-smithy-json` then reports **"did not match any packages"** — gone from the
graph entirely, with every other lance default feature retained. (`default-features = false`
alone works too, but drops eight features instead of one.)

**How real the S3 cost is, stated precisely.** No hard-coded AWS calls in this tree, but
`lance-graph-catalog`'s `storage_options` surface documents and passes through
`aws_access_key_id` / `aws_secret_access_key` / `aws_region`, and `DirNamespace` parses `s3://`
URIs. The capability is exposed to callers even though nothing here exercises it in CI. Whether
a deployment depends on it cannot be determined from the tree.

**Correction recorded on purpose:** the stand-down comment on PR #1235 said the remedy "is a
version pin", naming one option as if it were the only one. That was incomplete, and the missing
option is the one that leaves the pin rule alone. Corrected on the PR.

## ISS-QUACK-AND-BY-SKIP-IS-INERT-UNDER-A-PLANE (2026-09-15) — OPEN, and it is the price of the P1 fix

**`Filter::and_by_skip`'s ordering lever buys exactly zero on any conjunction that carries a
resident plane — which is this crate's own headline query shape.**

Created deliberately by the codex-P1 fix (`b7e6cef`,
`E-THE-ACCUMULATOR-GATE-OUTRANKED-THE-PLANE-AND-SILENTLY-DROPPED-IT-1`): `emit_gated` now
prefers the caller's plane over the accumulator, so every `Pred` inside a planed `AND` gates on
the same FIXED plane regardless of position. Measured at HEAD, each entry `predicate <- its gate`:

```text
PLANE-FREE    And[A,B,C] : [GtI32<-none,      EqU32<-ACC(s0),  LtI32<-ACC(s0)]
              And[C,B,A] : [LtI32<-none,      EqU32<-ACC(s0),  GtI32<-ACC(s0)]

WITH A PLANE  And[P,A,B,C]: [GtI32<-Plane(0), EqU32<-Plane(0), LtI32<-Plane(0)]
              And[P,C,B,A]: [LtI32<-Plane(0), EqU32<-Plane(0), GtI32<-Plane(0)]
```

Order changes which predicate runs first and nothing else; the skipped-word count is
order-independent. Plane-free conjunctions are unaffected — those preds take the `None` arm and
still chain on the accumulator, so **A1's measured lever survives exactly where the probe
measured it and nowhere else.**

**Why it is the right trade anyway.** The alternative is preferring the accumulator, which drops
a conjunct when the accumulator crossed a nesting boundary — a wrong answer, not a slower one
(oracle 29, emitted 204). A lost optimisation beats a lost row.

**Why no gate catches it.** `examples/adaptive_order_probe.rs`'s four scenarios are all
plane-free, so its table cannot measure this and does not claim to. Its
`accumulator_gated == terms.len() - 1` assertion is what keeps it honest and would fire
immediately on a planed scenario — which is why the honest move is to say "not measured" rather
than to add a scenario that would simply assert the inertness.

**The way out, if it is ever worth taking:** gate on `plane ∧ accumulator` rather than choosing
between them. That is strictly narrower than either, so it restores the lever without
reintroducing the hole — at the cost of one extra op per gated predicate, which is exactly the
measurement nobody has made. Not attempted here; recorded so the option is not re-derived.

Found by an independent correctness review of the fix, not by the fix's author.

## ISS-QUACK-LOWER-FUSED-IS-SUPERLINEAR-AND-DEEP-FILTERS-ABORT (2026-09-15) — OPEN, both caller-controlled

Two pre-execution costs on `lance-graph-quack`'s public surface, measured in **release**, both
reachable from ordinary caller input and both hit before a single row is touched.

**1. `lower_fused` is ~cubic in leaf count, reachable from `Filter::in_u32`.**

| | `lower` | `lower_fused` | source |
|---|---|---|---|
| `IN(64)` | 6.02 µs | 97.20 µs | reproduced here (review: 0.12 ms) |
| `IN(256)` | 16.33 µs | 3.08 ms | reproduced here (review: 4.28 ms) |
| `IN(1024)` | 24.40 µs | **158.47 ms** | reproduced here (review: 192.70 ms) |
| `IN(2048)` | 0.13 ms | **1 443 ms** | review only, not re-run |
| flat `AND` w=4096 | — | **10 597 ms** | review only, not re-run |
| flat `AND` w=65 000 | **2.99 ms** | (not attempted) | review only, not re-run |

The first three rows are first-hand, and they agree with the review within ~25 % (machine
variance, not a discrepancy). `lower` is linear across all of them; the blow-up is entirely
`lower_fused` — ×31.7 then ×51.5 for each 4× in leaves. Mechanism verified in source rather than
taken from the report: `distinct_leaves` (`fuse.rs:72`) is `out.contains(o)`, O(k) per leaf;
`leaf_count` (`:87`) allocates a fresh `Vec` and re-walks; `:173` calls it on **both** children
(`leaf_count(l) >= leaf_count(r)`) at every level. Mechanism sits in
`lance-graph-mask-risc/src/fuse.rs` — `Lowering::lower`'s reduction calls `leaf_count` on BOTH
children at every level, `leaf_count` calls `distinct_leaves`, and that uses `Vec::contains`,
O(k) per leaf; quack's `assign_slots` left-folds an n-ary junction into a depth-n binary
`BoolExpr`. Same class as the quadratic-`validate` stall `reference.rs:110-137` already records
and fixed on that side. Cheapest mitigation is a sorted set or `u64` bitset in `distinct_leaves`.
**Not fixed here** because it lives in a different crate and this PR is about the query surface —
widening it on my own is the thing the repo's own push rules forbid.

**2. A deep `Filter` ABORTS the process; `LowerError::TooManySlots` is unreachable on the
in-place path.** Default 8 MiB stack, one process per depth:

```text
depth=15000  -> LOWER OK slots=2 ops=30001
depth=20000  -> fatal runtime error: stack overflow, aborting
```

Construction and `Drop` of the same tree survive to 30,000, so the recursion is
`gate_walk`/`emit_gated`'s, not the data structure's. It is an **abort**, not a catchable panic —
`catch_unwind` and `JoinHandle::join` cannot contain it. Meanwhile `emit_gated`'s
`dst.checked_add(1) → TooManySlots` needs depth 65,535, which the stack cannot reach: **the error
the crate defines for this condition can never fire on `lower`.** An explicit depth budget in
`gate_walk` returning `LowerError` would make the declared refusal real.

Neither is a correctness defect and neither is reachable from the differential suite, which builds
trees to depth 6. Both were found by an independent correctness review.

## ISS-FAMILY-IS-FOUR-WIDTHS-TWO-AT-OPPOSITE-ENDS (2026-09-15) — ⊘ RESOLVED SAME DAY: falsifier ran, hazard CONFIRMED (0 vs 3); see E-THE-TWO-FAMILY-NAMINGS-INVERT-AND-FROM-BE-BYTES-IS-THE-PLAUSIBLE-WRONG-JOIN-1

**"family" denotes four different things in this tree, and the two that share a width sit at
opposite ends of the key.**

| site | declaration | width | position |
|---|---|---|---|
| `canonical_node.rs:30` | `family (u24)`, bytes 10..13 | 16.7 M | v1 key tail |
| `canonical_node.rs:499`/`:552` | v2 `family_v2() -> u16`, bytes 12..14 | 64 k | 5th field, near the FINE end |
| `cascade_key.rs:54` | `pub family: u16` — *"HEEL — coarsest 256×256 tile: the broad basin / family"* | 64 k | **the COARSEST tier** |
| `cascade_key.rs:226` | `CascadeKeyV3 { heel, hip, twig }` — no `family` | — | renamed away |

Rows 2 and 3 are the hazard: identical name, identical width, **opposite ends of the address**.
A prefix or join computed over one is a different quantity than the same computation over the
other, and neither type's name carries the distinction.

**What is NOT wrong, stated so the issue is not over-read:** the v2 accessor is named `family_v2`
and is feature-gated, so I-LEGACY-API-FEATURE-GATED is satisfied — **no function silently changes
semantics**. The exposure is a *reader* (or a doc, or a cross-type design) reasoning about "the
family" as one concept, not a caller receiving wrong bytes.

**Why it is filed rather than noted:** the join/prefix work in
`E-THE-SEMIRING-IS-FREE-THE-COST-IS-CARRIER-WIDTH-AND-THE-JOIN-IS-THE-SAME-XOR-1` and
`ISS-NODEGUID-HAS-NO-JOIN-SURFACE` is about to put a `CLZ`-shaped operation on exactly these
fields. Choosing the wrong "family" there produces a **plausible small number**, which is the
same non-failing failure mode as the byte-order trap in the same arc.

**What would close it:** compute a shared-prefix over `NodeGuid`'s v2 tail and over `CascadeKey`
for the same underlying entity and report whether they agree. Either answer is useful — agreement
means the two namings are safely interchangeable at that depth; disagreement pins the hazard with
a number. Anti-vacuity: the entity pair must differ somewhere in bytes 4..14, or both sides
return the same trivial answer and the test proves nothing.

**Related unit hazard, same arc:** `4096` has five referents here — four confirmed identical
(`EPIPHANIES.md:18836`) and one confirmed distinct (`OQ-BASIN-COUNT`, a 12-**bit** `local`,
`EPIPHANIES.md:23084`). Any new compartment set must declare which it is before a codebook is
read through it.

---
## ISS-SEMIRING-BOOL-CARRIER-SILENTLY-DROPS-EDGE (2026-09-15) — OPEN

**Six of the seven shipped semirings return the annihilator on a `Bool`-carried edge, and `add`
treats the annihilator as identity — so the edge silently disappears from the traversal.**

`HdrSemiring::multiply` (`graph/blasgraph/semiring.rs:85-107`) matches `(Vector, Vector)` for
`XorBundle`, `BindFirst`, `XorField`, `Resonance`, `HammingMin`, `SimilarityMax` and falls to
`_ => HdrScalar::Empty`. Only `Boolean` carries a `(Bool, Bool)` arm. `add` opens with
`if a.is_empty() { return b.clone(); }` (`:110-116`), so an `Empty` product contributes nothing.

**Hand `HammingMin` a Bool-carried edge and there is no panic, no error, no diagnostic — the edge
is simply not in the result.** A wrong answer that looks like a correct one.

**Why no test catches it:** every test carries one type throughout, so the mixed-carrier path is
never entered. This is the vacuity shape the falsifiability rule names — an arm that cannot fire
in the suite is untested there, regardless of coverage.

**What would close it:** either make the six carrier-polymorphic (a `Bool` is a 1-bit vector and
`xor`/`and` are defined on it), or make the mismatch **loud** — the annihilator must not be the
same value as "no edge". Anti-vacuity for the fix: the test must construct a genuinely mixed pair
and assert the edge *survives* (or that the call refuses), not merely that some result is
returned. Related: `E-THE-SEMIRING-IS-FREE-THE-COST-IS-CARRIER-WIDTH-AND-THE-JOIN-IS-THE-SAME-XOR-1`.

---

## ISS-NODEGUID-HAS-NO-JOIN-SURFACE (2026-09-15) — ⊘ INVALID (same day, operator correction)

> **⊘ INVALID — the evidence was a grep of `canonical_node.rs` ALONE.** The join lives one
> module over in the SAME crate: `hhtl::NiblePath` (`pub mod hhtl`, `lib.rs:111`) —
> `from_guid_prefix_v2` / `_v3(&NodeGuid)` pack `heel<<48 | hip<<32 | twig<<16 | leaf`
> root-first from DECODED fields (exactly the recomposition this issue's sibling calls the
> only correct join), then `common_prefix_depth`, `family_hop_count`, `common_ancestor`,
> `is_ancestor_of`. Two of this issue's own six grep terms (`common_prefix`, `is_ancestor`)
> would have hit it. And it is CALLED in production: `lance-graph/src/graph/mailbox_scan.rs:149`
> (per row, inside a scan), `:263` (`DistanceMeans::PrefixDepth`),
> `lance-graph-contract/src/soa_graph.rs:408` (`nearest_anchor`), `holograph/src/dntree.rs:188,1002`.
> Measured on this issue's own probe fixtures (`family-join-v1`, arm added same day): the
> canonical join agrees with `CascadeKey` on every pair at **16-nibble** resolution —
> P1 `3→16`, P2 `0→0`, P3 `3→16`, P4 `0→0`. It reads the HEEL/HIP/TWIG/leaf path ONLY (the
> Abstammung axis — `soa_graph.rs` "two head axes"), so T1 (classid) and T2 (identity) both
> read `16`: invisible BY DESIGN, not a defect. The "fourth instance of the same gap" framing is
> withdrawn for this item. **What survives:** the byte-order trap is real, and
> `from_guid_prefix_v3` AVOIDS it (LE `u16` per tier, then root-first shift). Lesson, second
> time this session: I searched one file and declared a crate empty. The text below stands as
> the record of what was claimed.


**The canonical address type has no way to compute the one operation the canon says the address
exists for — while a parallel key type in the same repo has it, measured.**

`lance-graph-contract/src/canonical_node.rs` has zero hits for
`leading_zeros|common_prefix|lca|is_ancestor|prefix_len|divergen`. Meanwhile
`crates/perturbation-sim/src/cascade_key.rs` ships `shared_prefix_tiers` (`:118`) and
`cascade_distance` (`:134`), with a measured result behind them (blackout epicentre prefix-local,
mean **1.000** vs **2.561** random).

`NodeGuid`'s HEEL/HIP/TWIG are the same `u16 × 3` shape as `CascadeKey`'s family/leaf/identity,
so the port is direct. **The fourth instance of the same gap**: architecture specified, working
implementation on a neighbouring type, canonical type left empty (cf.
`row_for_local_key` → `None`, the `hdr_bfs` scalar visited loop, the `position_of` linear scan).

**The trap any implementation must avoid** — neither raw reinterpretation of the 16 bytes is
correct. Fields are packed **LE within their own span** (`canonical_node.rs:210-215`) while field
*order* is root-first by offset, so `from_le_bytes` counts from the identity end and
`from_be_bytes` reverses nibble order inside every field. Only recomposition from decoded values
works. A wrong version returns a plausible small number, so this needs a two-sided test: a pair
differing in the FIRST nibble and a pair differing in the LAST must not be confusable.

---

## ISS-SHARED-PREFIX-TIERS-IS-TIER-COARSE-AND-BRANCHES (2026-09-15) — OPEN, ⊘ RE-SCOPED same day

> **⊘ RE-SCOPED.** True of `CascadeKey::shared_prefix_tiers` as stated. But the CANONICAL join
> is `hhtl::NiblePath::common_prefix_depth`, not this one, and it splits the finding in two:
> **tier-coarse does NOT apply** — `MAX_DEPTH = 16` nibbles (finer than the canon's 12, and 5.3×
> finer than the 3 tiers here); **branches DOES apply** — it is a
> `while d < max { match (prefix(next), prefix(next)) … }` loop, O(depth) branches per call,
> where the canon pins *"a shift, never a branch."* And it runs **per row inside a scan**
> (`mailbox_scan.rs:149`), so the loop is on a hot path, not a curiosity. `packed()` returns
> `(path: u64, depth: u8)` root-first, so the branchless form is one line:
> `((a.path ^ b.path).leading_zeros() >> 2).min(a.depth.min(b.depth))`. The `morton48()`-unused
> observation in perturbation-sim stands as written.
> ⊘ **2026-09-15, later — the semantic reason (operator):** popcount over the same XOR is
> position-blind and finds *elephant : Wal* — a cousin parting by one bit at the order level
> outranks a sibling parting by four at the leaf. The branchless `leading_zeros` form above is
> the tree's own metric, not only a branch-free rewrite; see
> `E-POPCOUNT-FINDS-ELEPHANT-WHALE-BECAUSE-IT-IS-POSITION-BLIND-THE-TREES-METRIC-IS-LZCNT-AND-THE-BOARD-ALREADY-FILED-IT-1`.


**The shipped join is 4× coarser than the canon's own level granularity and uses a branch chain
where the canon pins a shift — and the correctly-composed integer sits seven lines above it,
unused.**

`CascadeKey::shared_prefix_tiers` (`perturbation-sim/src/cascade_key.rs:118-128`) compares three
`u16` fields with three `if`s, returning 0..=3. The OGAR canon pins 12 uniform path levels
("1 hex digit = 1 nibble = 1 level, FAN_OUT=16") and *"tier-of-level = `level >> 2` — a shift,
never a branch."* `morton48()` (`:111`) already packs `family<<32 | leaf<<16 | identity`,
root-first — exactly the integer the join needs.

The canon's formula reproduces the existing function at 4× resolution, branchlessly:
`d = (a.morton48() ^ b.morton48()).leading_zeros() - 16`; `level = d >> 2` (0..=12);
`tiers = level >> 2` (== `shared_prefix_tiers`). Hand-checked both ends: equal keys `lz=64` →
level 12; family MSB differs `lz=16` → level 0.

**The measurement consequence is the reason this is filed rather than left as a nit:** the
prefix-locality result (1.000 vs 2.561) was taken with a **4-bucket ruler**. Re-running it at 13
buckets is a strictly finer instrument on data already in hand, and whether the separation
sharpens or flattens is informative either way. Cheap — no new probe, no new fixture.

**Anti-vacuity for any fix:** a test asserting only `tiers == shared_prefix_tiers` proves nothing
about the added resolution; it must also show two key pairs that share a *tier* but differ in
*level*, and that the new function separates them where the old one cannot.

---

## ISS-F1-MARKED-UNRUN-BUT-MEASURED (2026-09-15) — OPEN

**`EPIPHANIES.md:13892` lists F-1 (hierarchical-4⁴ vs flat-256 fidelity) as "Named in the OGAR
canon, **un-run**". `AGENT_LOG.md:1621-1623` records it run on real data.**

The AGENT_LOG entry: 4096 `academic_20k` words embedded, Base17-projected, flat-256 +
hierarchical-16×16 built, 4000 held-out pairs, SplitMix64 seed, tag
`.claude/board/exec-runs/probe-codebook-44-realdata.txt`. Verdict **fidelity-neutral** (hier ≈
flat within noise) — "structure is free" confirmed; neither arm cleared the 0.965/0.9973 anchors,
localized to a Base17 fold ceiling rather than the codebook.

**Why it matters rather than being bookkeeping:** F-1 carries a KILL whose blast radius is stated
as *"a large fraction of the `[H]`/`[S]` map collapses at once."* A gate that important being
mis-listed as un-run means a future session either re-runs it needlessly or, worse, treats the
whole downstream map as ungrounded when one arm is measured and a second
(`E-WORDNET-MAKES-THE-4-ARY-ADDRESS-SEMANTIC-1`, 24.71× out-of-cell band lift) is positive.

**Not edited in place** — the board is append-only; the two entries stand and this row records
the disagreement. **What would close it:** a regrade line on the F-1 status naming which arm
answers which half (taxonomic data: positive; continuous-embedding fidelity: neutral), and
whether "un-run" was meant to scope to a third arm neither run covers.

---
## ISS-SPREAD-DOES-NOT-TRANSFER-CROSS-FAMILY (2026-09-15) — ⊘ OPEN, PREMISE FALSIFIED SAME DAY: the "comparable spread" it rests on was a measurement bug; the corrected numbers point the other way

**The path-length-spread dose-response holds WITHIN the MQ family and MONDO does not sit on
the axis.**

Measured (`.claude/probes/density-sweep-v1/`, controlled arm): agreement is monotone in the span
of reachable path lengths across six MQ configs at pinned density, 100.0 % → 26.9 %. But MONDO
braids (mean spread **0.44**, 182/195 pairs) and scores **84.6 %** — *higher* than MQ `(1,2)` at
**55.3 %**, which has comparable spread. So spread predicts within one synthetic family and does
not carry to the one real ontology measured.

⊘ **THE PREMISE IS FALSIFIED (review on `43dbfde`, fixed same day).** `supers_minmax` enqueued a
node only on its FIRST discovery — it wrote `mn`/`mx` on the two lines above the change-test, so
the test compared a depth against the value it had just written and was always false. A later,
longer path therefore widened `mx[p]` without ever propagating that depth to `p`'s own ancestors,
**systematically understating spread**. Corrected: **MQ mean spread 0.73 → 15.55 (21×), MONDO
0.44 → 1.35 (3.1×)**, MONDO's flat set 13 → 9 pairs.

**So "comparable spread" was an artifact.** MQ's spread is **11.5× MONDO's**, and the direction
now *matches* the within-MQ dose-response — more span, lower agreement (MQ 15.55 → 36.0 %;
MONDO 1.35 → 84.6 %). The evidence for non-transfer is gone, and it did not merely weaken: it
points the opposite way.

**This does NOT establish transfer, and the issue stays OPEN.** Two points are not a curve, and
the comparison the issue actually made was against MQ `(1,2)` specifically — whose spread cannot
be read off the fixed code, because `sweep.py` computes no spread at all (verified: zero
`minmax` sites). The honest state is **unmeasured**, not resolved. Note the headline A3/A5
verdicts are untouched by the fix (Δ 48.6 pp identical; braided-only 47.5 → 47.8 pp) because
they read the SIGN of spread, not its size — only magnitude claims are void.

**Why that matters rather than being a curiosity:** the whole point of naming a mechanism was to
turn *"depth-rank is taxonomy-shaped"* into a **checkable precondition** a caller could evaluate
on its own graph. A predictor that works only inside the family it was tuned on is not that.

**What would close it (REVISED after the fix):** teach `sweep.py` to compute spread per MQ config
on the corrected `supers_minmax`, then place MONDO's 1.35 on that axis and check whether ONE
curve fits both. Anti-vacuity is unchanged and now harder: the curve must also *mis*-predict
something, or it is being fit rather than tested.

*(As originally written:)* measure the spread distribution of MONDO (and ideally a second real
ontology) on the same footing as the MQ configs, and check whether a single spread→agreement
curve fits both. If it does not, the honest statement is that spread is an MQ-family artifact and
the taxonomy result remains mechanism-free. Anti-vacuity: the curve must also *mis*-predict
something, or it is being fit rather than tested.

---

## ISS-BOUNDED-K-NEVER-FAILS-ON-ANY-GRAPH-TESTED (2026-09-15) — OPEN

**The torch's recall claim is currently unearned: `k=50` returns 100 % on every MQ config and
99.4 % on MONDO.**

> **⊘ SCOPED 2026-09-15 — this issue is about WIDTH only.** *The sentence above is the
> entry's original text, restored verbatim: an earlier edit in this PR substituted "WIDTH"
> for "recall" IN PLACE, which is a rewrite of a merged governance entry and is not
> permitted (`CLAUDE.md`: append-only, "never edit past entries except the `**Status:**` /
> `**Confidence:**` lines"). CodeRabbit caught it. The scoping belongs here, in a dated
> annotation, not in the original sentence.*
>
> **Read "recall" as WIDTH — whether top-k frontier truncation loses reachability.** The
> DEPTH half is a SEPARATE question and is **predicted, not certified**:
> `jc::ewa_sandwich` (Pillar 6) proves PSD ≥ 0.999 with geometric rather than arithmetic
> error growth on **1,000 synthetic SPD matrix paths at `PATH_LENGTH = 10`** — it never
> traverses MONDO or MQ. Its bound `CV ≤ √(2/n)·√(1+2σ²n)` DECREASES with n, and the
> operator's `0.45..0.65` aperture is its admissible window: `0.65 ⇔ n = 7.62`,
> `0.45 ⇔ n = 47.06` ⇒ **n ∈ [8, 47]** (n=5 outside at 0.7483; n=12 = 0.5715; shipped run
> n=10 = 0.600). **`D-HXP-7` is still `Queued`** and is the gate that would close depth.
> So: nothing here is discharged, depth is open on `D-HXP-7`, and the flat-across-hops
> observation is neither evidence FOR this issue nor a certification against it.

A bound that never costs anything on any graph tested is the **fires-on-everything** shape —
exactly the defect `E-ANTI-EIGENVALUE-MACHINERY-CAN-ITSELF-BECOME-THE-EIGENVALUE-1` names, and
the twin of the `closed_class_guess` 150/150 finding. `k=6` discriminates only mildly (89–100 %).

**Consequence for the architecture entries.** `E-BOUNDED-ATTENTION-…` and
`E-THE-CANON-SPECIFIED-THE-WHOLE-MASKED-O1-CHAIN-…` argue that a bounded frontier buys reach.
The recall measurements are **consistent** with that — and equally consistent with *the bound
never binding on these graphs*. The two readings are separated only by finding a graph where
truncation genuinely costs reachability. Until then the amortization result (recall flat across
hops 4/8/12) should be cited as **flat-and-high**, not as proof the bound is doing work.

**What would close it:** a graph where bounded-k measurably loses recall — high fan-out with low
path redundancy is the shape to hunt (MQ's braiding gives many alternative routes, which is
plausibly *why* truncation is free there). If no such graph can be constructed, that is itself
the finding, and the bound should be described as free rather than as cheap.

---

## ISS-ROW-FOR-LOCAL-KEY-RETURNS-NONE (2026-09-15) — OPEN

**The masked-O(1) key→row lookup the canon specifies is a stub that answers `None` for every
key, and every consumer silently falls back to positional addressing.**

`soa_view.rs:127-130`:

```rust
fn row_for_local_key(&self, _local_key: u64) -> Option<usize> {
    None
}
```

The parameter is `_`-prefixed because it is unused. Its own doc: *"A view that has NOT
materialized a per-row key index returns `None` for every key … **Until then a consumer that
gets `None` falls back to the positional `(mailbox_id, row)` address.**"* The only implementor
in the tree that returns anything is a **test** impl doing a linear `.find()` (`mailbox_scan.rs:434`).

**What makes this the load-bearing stub rather than an ordinary TODO:** `canonical_node.rs:301-303`
specifies the intended behaviour in words — *"After an HHTL radix walk has bound
classid+HEEL+HIP+TWIG, this is the only part that still discriminates — **a single masked load,
no gather**"* — and `local_key()` itself SHIPS. So the discriminator exists and the lookup that
would make it O(1) does not. Without canon-address → row, **trie adjacency can only be
positional or scanned**, which is the whole cost the prefix-reuse architecture exists to remove
(`E-THE-CANON-SPECIFIED-THE-WHOLE-MASKED-O1-CHAIN-AND-ITS-LOAD-BEARING-LINKS-ARE-STUBS-1`).

**Already flagged once.** The doc cites *"the baton-handoff-auditor's CATCH-CRITICAL — the View
previously exposed only `n_rows`, with no way to go from the canon address back to a row."* The
response declared the contract and deferred the implementation; this issue is that deferral,
named.

**Cheapest falsifier in the whole chain — no ternlog, no kernel.** Materialize a `local_key`
column on ONE view and show it stops returning `None`. Two-sided and mandatory: a key that IS
present must resolve to the right row, and a key that is NOT present must still return `None`.
A lookup that answers every key is the fires-on-everything defect.

---

## ISS-THREE-MATERIALIZING-TRAVERSAL-SITES (2026-09-15) — OPEN

**The same "hold the river instead of the frontier" pattern at three scales, none of them
using masks, and the bound and the mask never co-occurring.**

| site | bounded? | materializes |
|---|---|---|
| `hdr_bfs` (`blasgraph/ops.rs:157-195`) | **✗ unbounded** | keeps every newly reached node; `result.get(idx).is_none()` per index; `max_depth` the only cost control |
| `cascade_search` (`heel_hip_twig_leaf.rs:352`) | ✓ `SearchConfig.k` = 50 | **5 heap allocations per query** (`Vec<SearchHit>` ×3 + `Vec<usize>` ×2 between tiers), **3 sequential dependent stages** |
| `Scope::position_of` (`neighborhood.rs:62`) | — | `self.node_ids.iter().position(...)` — **a LINEAR SCAN up to `MAX_SCOPE_SIZE = 10_000`**; plus `scent_column()`/`resolution_column()` allocating a fresh `Vec<u8>` **per call** |

**`cascade_search` has the torch and no mask; `hdr_bfs` has neither.** `SearchConfig.k` bounds
survivors at every tier — the bounded legal set, already present — but the tiers communicate
through materialized `Vec<usize>`, and `twig_search` is *literally* `hip_search` (`:225-226`,
*"Structurally identical to hip_search"*), i.e. the three tiers are the same operation at three
scales and therefore fold into one 3-input immediate (`heel & hip & twig` = `AND3`).

**`Scope::position_of` is the one to read first.** The canon specifies *"a single masked load,
no gather"*; the shipped local lookup is `iter().position()` over ≤10,000 entries. The column
accessors are additionally a plain zero-copy-law violation by this workspace's own rule (*"the
array itself is a ClassView projection"*) — a gathered `Vec<u8>` where a borrowed view exists.

**Not one fix.** Each row has a different shape: `hdr_bfs` needs a *bound* (it has none);
`cascade_search` needs the *fold* (it has the bound already); `Scope` needs an *index or a
borrowed view* (it has neither). Filed together because they are one pattern, to be fixed
separately.

**The fold is not free and its falsifier must say so:** folded HHTL must reproduce
`cascade_search`'s survivor set exactly, **and must LOSE when the cache is cold or the query
count is 1** — sequential narrowing genuinely does less work per tier, so if the folded form
wins even with a cold cache, the cache is not what is paying and the explanation is wrong.

---
## ISS-NO-MASK-HOP-OP (2026-09-15) — OPEN, ⊘ RE-SCOPED same day

> **⊘ RE-SCOPED — "the joining op does not exist" is wrong as a universal.** It exists on the
> PALETTE carrier: `p64-bridge/src/lib.rs::deduce_path` (`:479`) — *"Transitive deduction:
> A→B→C via compose"* — a `visited[]` + `next_frontier` + `bits &= bits - 1` bitmask walk that,
> per hop, calls `semiring.compose(current, target)` AND `semiring.distance(current, target)`.
> That is a masked hop with compose+distance, on 1-byte palette codes, shipped and wired. It is
> ABSENT on the BitVec carrier (blasgraph `hdr_bfs`) and in mask-risc's IR — which is where this
> issue looked, and where it stays correct. The scoping is itself evidence for the sixth arc's
> carrier finding from the other side: **the cheap carrier (1 B/code) already has the walk; the
> expensive one (32 registers/value) does not.**


> **⊘ WIDENED same day** — this issue named ONE absent op. The census went further:
> the canon specifies the **entire** masked-O(1) chain in source, down to the words
> *"a single masked load, no gather"*, and **three** links are stubs — this op, plus
> `ISS-ROW-FOR-LOCAL-KEY-RETURNS-NONE` and `ISS-THREE-MATERIALIZING-TRAVERSAL-SITES`.
> Read all three through
> `E-THE-CANON-SPECIFIED-THE-WHOLE-MASKED-O1-CHAIN-AND-ITS-LOAD-BEARING-LINKS-ARE-STUBS-1`.
> The text below stands; its scope was one link of six.

**Four subsystems implement the mask-native hop; none of them performs it. The joining op
does not exist.**

lance-graph-java's T2 doctrine already *rules* the shape — **"HOP MAY LOOK LIKE HOP. IT MUST
EXECUTE AS MASK × CLASSVIEW/WIDEFIELDMASK → MASK"** — and that ruling was made independently
of this arc, which is why it is evidence rather than a post-hoc fit.

| have | where |
|---|---|
| the instruction | `ndarray::simd` — `ternlog`, 256 immediates; `AND2_ANDNOT = 0x40` is `a & b & !c` |
| the mask algebra | `crates/lance-graph-mask-risc/` — `Pred/And/Or/Xor/AndNot/Not/Ternlog`, ≤3-leaf fusion to one `Ternlog{imm}` |
| the adjacency | blasgraph CSR/CSC/COO/HyperCSR + `vxm`/`mxm`, 7 semirings |
| the contract | lance-graph-java T2 (above) |
| **the op** | **nothing** |

**Verified absence, not assumed.** In `lance-graph-mask-risc/src/ir.rs`:
`Operand = {Plane, Scratch}` · `MaskOp = {Pred, And, Or, Xor, AndNot, Not, Ternlog}` ·
`Terminal = {Count, Any, All, MaskedSumI32, MaskedMinI32, MaskedMaxI32, BlendI32, Keep}`,
and a case-insensitive scan of the whole file for `gather|hop|permute|adjacen|neighbor|csr`
returns **zero hits**. The IR is mask algebra over row *lanes*; no operand says *follow edges*.

**Where the two would meet is a scalar loop.** `blasgraph/ops.rs:157-195` (`hdr_bfs`) computes
`frontier & adj & !visited` — the `AND2_ANDNOT` immediate exactly — as a per-index Rust loop
(`result.get(idx).is_none()`), with no top-k, no bounded legal set, no truncation at the
advance step. `max_depth` is the only cost control.

**The sharpest single symptom:** `HdrSemiring::Boolean` (`blasgraph/semiring.rs:50-51`) is
documented *"AND multiply, OR add. Boolean reachability"* and dispatches `match (a, b)` on
`HdrScalar` **per element pair** (`:101`, `:158`). Boolean reachability is therefore **already
expressible and already slow** — the cheap regime has a name in the semiring enum and pays
semiring cost anyway.

**Why this is filed rather than built:** `graph/refine/` (task #26) is gated on the operator's
go, and the op is an IR-surface addition to a crate currently in PR3 — not a drive-by. The
measurement that would justify it is named in
`E-BOUNDED-ATTENTION-BUYS-REACH-AND-A-DISTANT-HOP-IS-A-TERNLOG-NOT-A-SEMIRING-1`
and is two-sided: a bounded-k ternlog walk must match unbounded `hdr_bfs` recall at the same
depth AND go red when k is raised to unbounded, or the bound is decoration.

**Open sub-question, not yet answered:** whether the hop belongs in the mask-risc IR (a new
`MaskOp` reading a CSR operand) or stays in blasgraph with mask-risc supplying the fused
ternlog kernel. The IR has no non-lane operand today, so adding one is a shape decision about
that crate, not a mechanical insertion.

---
## ISS-ELK-DENSITY-UNISOLATED (2026-09-15) — ⊘ RESOLVED SAME DAY: density FALSIFIED; successor filed

> **⊘ The sweep this issue asked for was run (`.claude/probes/density-sweep-v1/`) and it
> KILLED the hypothesis this issue names.** With width and shifts pinned and advances
> varied alone, **density holds at exactly 45.05 % while agreement spans 26.9 % → 100.0 %**
> — a 73-point swing at identical density — and `advances=(1,)` vs `(2,)` differ ~2× in
> density with **identical** agreement, so density is *inert*, not merely weak. The
> variable is the **SPAN of reachable path lengths**: `(1,2)` vs `(1,3)` have the same
> count and the same density and sit **18 points apart**.
> 
> This also **re-opens A5** — the braid mechanism I closed as falsified this morning. That
> arm used a binary `spread == 0` vs `> 0` split; this one uses a dose. The indicator was
> underpowered, not wrong.
> 
> Full result + what is NOT established:
> `E-DENSITY-IS-FALSIFIED-THE-VARIABLE-IS-PATH-LENGTH-SPREAD-AND-THIS-RE-OPENS-A5-1`.
> Successor: `ISS-SPREAD-DOES-NOT-TRANSFER-CROSS-FAMILY`. The text below is kept verbatim
> as the question that was asked, not deleted.


**The 48.6 pp MQ↔MONDO divergence is measured; its mechanism is not.**

`.claude/probes/elk-generality-v1/` establishes that depth-rank reproduces
`LensClosure::most_specific` on 84.6 % of MONDO pairs and 36.0 % of MQ pairs, and
that the gap survives both confounds tested (A4 vacuity: 48.6 pp; A5 braiding:
47.5 pp). What it does **not** establish is which structural property is
responsible.

The named, unisolated variable is **ancestry density**:

| | ancestors of a typical node | as a fraction of the graph |
|---|---|---|
| MQ river | 69.4 of 151 nodes | **46 %** |
| MONDO `is_a` | 14.1 of 60,467 nodes | **0.02 %** |

MQ was constructed as a *different graph* (different semantics, different degree
profile) — deliberately, because the question was "is this universal". It is
therefore a sound falsifier for a universal claim and an unsound instrument for
attributing the cause, because several variables move at once.

**The measurement that would close this:** a density-swept FAMILY of MQ variants
(hold the semantics, vary branching/advance so ancestry coverage sweeps from
MONDO-like to MQ-like) and check whether agreement tracks the sweep monotonically.
If it does, density is the property and the claim becomes *"depth-rank works while
ancestry stays sparse"* — a testable precondition any caller can check. If it does
not, the cause is elsewhere and the sweep says where to look next.

**Why this is filed rather than fixed:** the sweep is cheap (the MQ builder already
takes the parameters) but it would be a *third* result landed on top of two
reversals in one session, and the entry it would amend is already scoped correctly
without it — the board currently claims non-universality, which is what was
measured. Adding "and the cause is density" without the sweep would be the same
class of error as the descending-depth publication.

---

## ISS-ELK-MEET-CANNOT-SEE-PARENT-CHILD (2026-09-15) — OPEN

**`meet_via` over strict ancestors is structurally unable to answer *"one of these
IS the other's genus"*, and the clinical cases are where it shows.**

Felty's syndrome is a **direct `is_a` child of rheumatoid arthritis** in MONDO.
`LensClosure::supers_of` excludes self, so RA is in Felty's ancestor set but not in
its own — and the intersection `supers(RA) ∩ supers(Felty)` can therefore **never
contain RA**. The meet returns a grandparent-level answer to a question whose
correct answer is one edge away.

I reported that meet as *"the sharper of the two"* before understanding this. It was
not sharper; it was answering a different question.

**The fix is not in the meet.** A meet over strict ancestors is doing exactly what it
says. What is missing is that the caller never asks the *other* question first —
`supers_of` already contains the subsumption test (`b ∈ supers_of(a)`), so
`meet_via` could cheaply report `Subsumes(a, b)` / `SubsumedBy(a, b)` as a distinct
outcome from `Meet(set)` instead of silently degrading to the grandparent. That is a
return-type change on a shipped API and wants its own proposal, not a drive-by.

**Falsifier for any proposed fix:** RA ∩ Felty's must report the RA→Felty's
relationship *as such*, and two genuinely sibling diseases must still report a meet —
a version that reports subsumption for everything is the fires-on-everything defect.

---

## ISS-ELK-MONDO-ASSERTS-AS-IS-RA (2026-09-15) — OPEN (provenance, not a defect in our code)

**Every MONDO-derived number in the D-ELK rows is a measurement *of MONDO*, and
MONDO contains assertions I would not have authored.**

Verified while re-cutting the clinical pairs: MONDO asserts
`ankylosing spondylitis is_a rheumatoid arthritis` — parents read directly from the
bake are *spondylitis; spondyloarthropathy; **rheumatoid arthritis**; vertebral joint
disorder*. AS and RA are distinct entities clinically (seronegative
spondyloarthropathy vs seropositive symmetric polyarthritis); an `is_a` edge between
them changes what every meet through that region returns.

**This is not a bug to fix here.** The bake faithfully carries the source. The
consequence is a *citation rule*: a number measured on this spine supports claims
about the lens's behaviour **on MONDO**, and does not transfer to "the taxonomy of
disease" without saying which taxonomy. Any downstream consumer that treats a meet
result as clinical ground truth inherits the source's assertions wholesale.

**Related:** the 9,809 `Other`-predicate edges in the census are erased — their
original predicate did not survive the bake's 3-bit `Predicate` discriminant. Nothing
in the D-ELK rows depends on them, but a future arm that needs full predicate
fidelity cannot get it from this artifact.

## ISS-TYPEDGRAPH-TRAVERSE-HOP-COUNT (2026-09-15) — OPEN

**Two functions in `graph/blasgraph/typed_graph.rs` compute two hops while
documenting one, and a third that should agree with them computes one.**

```rust
pub fn traverse(&self, rel_type: &str, semiring: &dyn Semiring) -> Option<GrBMatrix> {
    let matrix = self.relations.get(rel_type)?;
    // A × A under the given semiring = one hop        <- the comment is false
    Some(matrix.mxm(matrix, semiring, &desc))          <- A × A is TWO hops
}
```

- `traverse(r)` (`:72`) — doc says *"Single-hop traversal"*, inline comment says
  *"= one hop"*, body is `A × A`. **Two hops.**
- `masked_traverse(r, label)` (`:132`) — same `matrix.mxm(matrix, …)` before the
  label filter. **Also two hops**, and its doc likewise implies one.
- `multi_hop(&[r])` (`:82`) — returns `A` unchanged. **One hop.**

So `traverse(r)` and `multi_hop(&[r])` are the same question asked twice and
answered differently. The disagreement is structural, not suspected: `A` and
`A × A` differ by construction.

**Raised by CodeRabbit on PR #1233** against the `causal-plane-inventory.md`
section that documents it (the doc had already recorded `traverse`; the review
is what made it actionable). The `masked_traverse` half is NOT in the review —
it was found by reading the file while verifying the finding, which is the whole
argument for verifying a review against source instead of applying it.

**Deliberately not fixed there.** #1233 is docs-only ("No code, no crate, no
`ndarray` change, no default flipped"), and this is a behaviour change to a
shipped semiring primitive. Bundling it would falsify that line and put an
unpinned behaviour change in a documentation diff.

**Blast radius, measured before filing:** `TypedGraph::traverse` has **no caller**
outside its own test module (`bgz17`'s `typed_palette_graph.rs:192` calls a
*different* type's method of the same name). `masked_traverse` has two:
`graph/graph_router.rs:332` (test) and
`crates/lance-graph/examples/sigma_probe_masked_traverse.rs:132` (probe). Any fix
has to re-pin both, and the probe's recorded numbers move if its hop count does.

**What a fix owes, before it is called one:** a two-sided test that `traverse(r)`
and `multi_hop(&[r])` agree on a fixture where `A ≠ A × A` — the current suite
cannot distinguish them, which is why this survived. Whether the right repair is
"return `A`" or "rename to `two_hop` and keep the semantics" is a call about
which one has the real consumer, and `masked_traverse`'s probe is the only
evidence either way.

---

## ISS-NO-NON-LINUX-TARGET (2026-09-06) — OPEN

**Neither filed issue covers the defect that opened this one, and the difference
is the generalization.** `crates/lance-graph-hydrate/src/release.rs` gated three
sites `#[cfg(unix)]` and called `libc::posix_fadvise` / `libc::POSIX_FADV_DONTNEED`
inside them. `posix_fadvise` is **Linux/Android, not POSIX-universal** — Apple's
libc does not declare it — so the crate fails to compile on macOS with
`error[E0425]: cannot find function 'posix_fadvise' in crate 'libc'`. `cfg(unix)`
reads as "has fadvise" and is not.

Why the two existing issues miss it:

- `ISS-NO-AARCH64-RUNNER` is about target **arch**. This is target **OS**: the cfg
  selection was proved two-sidedly on the pinned 1.98.1 toolchain with a `#![no_std]`
  rustc probe — `x86_64-apple-darwin` excludes the Linux arm, `x86_64-unknown-linux-gnu`
  selects it. An x86 macOS runner would have caught this; an aarch64 *Linux* one
  would not.
- `ISS-EXCLUDED-CRATES-UNBUILT` is about the **member list**. `lance-graph-hydrate`
  is a workspace member, compiled and linted by CI on every PR. The crate list was
  never the gap here.

**The accurate statement is the union, not either half:** CI compiles exactly ONE
`(target_os, target_arch, crate-list)` tuple — `(linux, x86_64, members)`. Every
`cfg` block outside it is text the parser skips. The three defects found this week
each fall in a different one of those three axes, which is why fixing one axis would
not have caught the other two.

**Found the same way as the other two:** by q2's newly-ungated `macos-latest` job —
a downstream consumer's CI doing this repo's job, for the third time in one week.
Nothing in this repo's own CI was capable of seeing it.

**Fixed here** (the point repair): the three sites are gated
`#[cfg(any(target_os = "linux", target_os = "android"))]` with a fallback arm for
macOS/BSD, and the doc comment records the rule — *widen this gate only to targets
whose libc actually declares the call*. 39/39 crate tests green on Linux.

**Not fixed here:** the axis. A `runs-on: macos-latest` job, or a cheap
`cargo check --target x86_64-apple-darwin` on the existing x86 runners, is a CI
policy change and an operator call. Note the cheap form needs
`rustup target add --toolchain 1.98.1 <target>` — installing a target for the
DEFAULT toolchain while the repo pins 1.98.1 produces a `can't find crate for 'core'`
that reads like a broken probe rather than a missing std; that cost a turn this
session.

## ISS-NO-AARCH64-RUNNER (2026-09-06) — OPEN

**Every `#[cfg(target_arch = "aarch64")]` block in this repo is unverified, because
no CI job has ever compiled one.** Measured: `grep -n runs-on .github/workflows/*.yml`
→ 14 jobs, all `ubuntu-latest` / `ubuntu-24.04`. On x86 an aarch64 `cfg` block is not
compiled, not type-checked, and not linted — it is text the parser skips, functionally
a comment.

**Two defects found this way in one week, both by an EXTERNAL fleet, not by ours:**

- #1200 — `lance-graph-contract/src/mul.rs`: NEON `_n_` intrinsics called with
  non-const shift operands (they require const generics), and
  `is_aarch64_feature_detected!` imported from the wrong module (it lives under
  `std::arch`, unlike its x86 counterpart).
- #1204-adjacent (this issue's PR) — `bgz17/src/prefetch.rs`: three `E0658`s on the
  unstable `stdarch_aarch64_prefetch` feature; **unbuildable on stable, ever**.

Both were surfaced only because q2 #146 un-gated a suite that runs on `macos-latest`
(Apple Silicon). That is a downstream consumer's CI doing this repo's job.

**What would close it:** cross-compiling on the existing x86 runners is the cheap
option — `rustup target add aarch64-unknown-linux-gnu` plus
`cargo check --workspace --target aarch64-unknown-linux-gnu`. A dedicated
`runs-on: ubuntu-24.04-arm` job is the alternative and needs no target plumbing.

**⚠ But `--workspace` alone would NOT have caught the defect that opened this
issue.** `bgz17` is in `exclude`, so no root-manifest invocation selects it — the
cross-check has to be run per excluded crate, `cargo check --manifest-path
crates/<c>/Cargo.toml --target aarch64-unknown-linux-gnu`, which is exactly how it
was reproduced locally this session (all three `E0658`s, exactly). A first draft of
this entry proposed the root-only form and claimed it covered excluded crates
"too"; that was wrong, and wrong in the specific way that would have shipped a gate
blind to its own founding example. Caught by a CodeRabbit review on #1205. So this
issue and `ISS-EXCLUDED-CRATES-UNBUILT` are **not independent**: an aarch64 gate is
only as wide as the crate list it is pointed at, and the member list is not that
list.

**Not done here** — adding a CI job is a policy change and an operator call, not a
drive-by on a compile-fix PR. The point repairs shipped; the hole did not close.
Cf. `EPIPHANIES.md` `E-AN-EXCLUDED-CRATE-ON-AN-X86-ONLY-FLEET-IS-CODE-NO-CI-HAS-EVER-COMPILED-1`.

## ISS-EXCLUDED-CRATES-UNBUILT (2026-09-06) — OPEN

**`Cargo.toml`'s `exclude` list is also an exclude-from-CI list, and nothing says so.**
22 crates sit in `exclude` (`bgz17`, `deepnsm`, `deepnsm-v2`, `causal-edge`,
`thinking-engine`, `p64-bridge`, `highheelbgz`, …). Workspace-level `cargo check` /
`clippy` / `test` never touch them, so a lint sweep scoped `--workspace` silently
skips them while reporting success.

**Measured instance:** the `rust-toolchain.toml` bump log records
`clippy::chunks_exact_to_as_chunks` as swept in #1194 at "ten sites across four
crates". `bgz17` carried an eleventh site and was not one of the four — not because
it was missed by hand, but because `--workspace` cannot see it. It surfaced only when
this session ran clippy with an explicit `--manifest-path`.

**Consequence:** any claim of the form "the workspace passes `clippy -D warnings`"
(a `CLAUDE.md` Hard Rule) is scoped to members only. The Hard Rule reads as if it
covers the repo; it covers roughly half of it.

**What would close it:** a CI matrix step over the `exclude` list running
`cargo clippy --manifest-path crates/<c>/Cargo.toml --all-targets -- -D warnings`.
Cheap — these are the zero/low-dependency crates. Requires first measuring how many
of the 22 are currently red, which is itself the useful number and is NOT yet known:
this session measured `bgz17` only.

## ISS-PIN-RULING-PROSE-DRIFTS-BEHIND-THE-MANIFEST (2026-09-05) — OPEN

**The pin ruling lives in two places and only one of them is checked.**
`Cargo.toml`'s workspace table is what cargo resolves; root `CLAUDE.md`
§ "Key Dependencies" is what a session READS to learn the ruling. Nothing
compares them, so a bump PR that edits the manifest and not the prose leaves
the authoritative-looking text asserting a retired pin.

**Measured (this session, after #1190 merged):** `Cargo.toml:261-264` said
`lance = "=11.0.0"` / `lancedb = "=0.38.0"` while `CLAUDE.md:1255-1262` still
said `=9.0.0` / `=0.33.0` and named lancedb 0.33 as the crate that *imposes*
the exact-equals. Two consecutive bumps left it that way — #1187 (lance 10)
updated only the arrow-ceiling paragraph, #1190 (lance 11) updated neither —
so the ruling lines had been wrong across a full major. Corrected in the
`open-ideas-fetch-v1` PR (#1185); the stale ⊘ ruling is regraded in place on
its lance/lancedb coordinates only, its datafusion half untouched.

**Why it matters more than a typo:** every consumer repo's own `CLAUDE.md`
quotes this block as the cross-repo pin whitelist (MedCare-rs carries it
verbatim as an operator ruling). A session reading the stale text would pin a
consumer to lance 9 against a lance-11 spine and get an unsatisfiable graph —
the exact failure the block itself documents at `Cargo.toml:141-144`.

**Proposed gate (not built — needs a decision):** a `pins-match-the-manifest`
CI check, same shape as `regenerate-and-diff`: parse the four family lines out
of `Cargo.toml` and out of the `CLAUDE.md` toml fence, fail on any mismatch.
Cheap (≈30 LOC), mechanical, and it fires exactly when a bump PR forgets the
prose. Open question for the operator: run it repo-local, or extend it to the
consumer repos that mirror the block.

---

## ISS-STALE-AUTHORITY-LOCKS-RESIDUE (2026-09-04) — RESOLVED

Corrects `ISS-STALE-AUTHORITY-LOCKS` (2026-08-25), whose *"Left open,
deliberately"* item kept 27 tracked locks pending a pin sweep. That entry is
unmodified; this is the sweep and its result.

The "Left open, deliberately" item above kept 27 tracked locks pending "a pin
sweep across those crates". The sweep was run and the premise it rested on is
falsified: the locks were not holding the arrow/datafusion/lance line, and two
were holding a line the pin ruling forbids.

Measured across all 27 locks (`^name = "..."` in each lock, not the manifests —
none of the five declares arrow directly, so a manifest grep sees nothing):

| crate | locked `arrow-schema` | vs `arrow 58` |
|---|---|---|
| `crates/bgz-tensor` | 57.3.0 | below the ruling |
| `crates/cognitive-shader-driver` | 57.3.0 | below the ruling |
| `crates/deepnsm` | 58.3.0 | stale minor |
| `crates/lance-graph-cognitive` | 58.4.0 | current |
| `crates/thinking-engine` | 58.4.0 | current |

The other 22 have no arrow / datafusion / lance / lancedb entry at all. Every
`lance-*` name appearing in these locks is a local path crate
(`lance-graph-contract` ×12, `-planner`, `-cognitive`, `-arm-discovery`,
`-turbovec`, `-osint`, `-ontology`, `-codec-research`), not the storage engine.

So removing them does not release a pin — for two crates it releases a *stale*
one, moving arrow 57.3.0 toward the ruled 58 rather than away. The exposure is
transitive via the `ndarray` / `holograph` path deps
(`lance-graph-contract` is zero-dep), so a fresh resolve follows those crates'
own requirements, which is the authority the rule at the top of this entry
names.

Method note, since it nearly went the other way: the first pass grepped
`^name = "arrow"$` and reported 0/27 exposed. That regex misses the *sub*-crates
(`arrow-schema` / `-data` / `-buffer` / `-array`), which is how arrow actually
appears here — there is no umbrella `arrow` entry. A control probe
(`^name = "serde"$`, expected to match) is what exposed the near-miss. **A
family pin has to be searched by its members, not by the family name.**

## ISS-PLAN-TRACKING-IS-UNENFORCED (2026-09-03) — OPEN

**53 of 208 plans in `.claude/plans/` appear in NEITHER `STATUS_BOARD.md` nor
`INTEGRATION_PLANS.md`.** Measured, not estimated:

```
for f in .claude/plans/*.md; do b=$(basename "$f" .md); \
  grep -qF "$b" .claude/board/STATUS_BOARD.md .claude/board/INTEGRATION_PLANS.md \
  || echo "UNTRACKED: $b"; done
```

**Provenance.** The `rubicon-loco-rung-cognitive-fabric-v1` session reported
`r2il-machine-semantic-contract-v1` as *"the ONLY genuinely untracked standalone
plan in the tree"*, having reviewed candidates by hand. That plan was real and is
now tracked (#1155). The "only" is not: the count is 53, including whole families
(19 `3DGS-*`, 5 `tesseract-rs-*`) and single plans (`archetype-scaffold-v1`,
`belief-abi-restoration-v1`, `lance9-datafusion54-upgrade-probe-v1`,
`probe-r2il-live-regfile-v1`). Spot-checked four by D-id as well as by filename —
none is tracked by either route; the D-ish tokens in them
(`D-AND-SCAFFOLDED`, `D-THE-NEW`) are prose, not ids.

**The finding is not the number, it is that a manual sweep reported 1/208 where a
one-line grep reports 53/208.** Candidate review by reading cannot cover 208
files, so the census must be mechanical or it will keep under-reporting — and it
under-reports in the direction that feels like completion.

**Root cause is upstream of the board.** Several of these carry no D-ids at all
(`probe-r2il-live-regfile-v1` is one), so `STATUS_BOARD` has nothing to hold and
`SUPERSESSION-INDEX`'s coverage column has nothing to count. A plan without a
D-id is unaddressable by every discovery path this workspace has, and the board
rule (`CLAUDE.md` § Mandatory Board-Hygiene) fires on *adding a plan*, so a plan
that lands without one is never caught afterwards.

**Deliberately NOT fixed here.** Backfilling 53 plans is a scope decision, not a
hygiene commit: some are superseded, some are sub-documents of an owner plan
(the three `alpha-reason-witness-shader-field-*` files declare owners and owe
nothing), and several belong to other sessions. What is proposed and unbuilt: a
CI check mirroring the grep above, on the `SUPERSESSION-INDEX` model — the
existing precedent for "a generated artifact with no staleness gate is a
hand-maintained artifact with extra steps."

## ISS-F32-ENGINE-NEVER-CONVERGES-BY-ITS-OWN-DELTA-THRESHOLD (2026-09-03)

`crates/thinking-engine/src/f32_engine.rs`'s `F32ThinkingEngine::cycle()`
(softmax-with-temperature, `T=0.01` default) was measured, on the real baked
Jina lens with a `[10, 20, 30]` perturbation, to NEVER trip its own
`convergence_threshold` delta-based early-exit — it runs the FULL
`max_cycles` budget at every value tried (30, 60, 100, 200), and the energy
vector is bit-identical at `max_cycles=30` and `max_cycles=200`: it settles
into a fixed point the delta check doesn't recognize as converged, it isn't
merely slow. u8/i8/BF16 all converge normally on the identical input (7/15/15
cycles). Not root-caused or fixed — out of scope for D-TEH-4 (the dtype
collapse wave; engine internals are explicitly not this wave's concern) —
recorded so it isn't silently lost. `crates/thinking-engine/src/dtype_parity.rs`'s
`every_dtype_engine_converges_and_commits_a_real_peak` test asserts this
behavior explicitly (F32: `cycle_count == MAX_CYCLES`) rather than hiding it
under a uniform "converges" claim, per Codex review on PR #1151.

Candidate next step: a dedicated probe in `f32_engine.rs` sweeping
`convergence_threshold` and the softmax temperature to find whether ANY
combination lets the delta check fire, or whether the softmax dynamics at
this sharpness structurally oscillate at the margin between near-tied peaks.
Not scheduled; filed as a follow-up, possibly D-TEH-5 or its own D-id.

Refs: `EPIPHANIES.md` `E-M8-COLLAPSE-TARGET-ALREADY-EXISTED-1` addendum;
`thinking-engine-harvest-closure-v1.md` §5 D-TEH-4.

## ISS-SIGKER-TESTS-HAVE-NEVER-COMPILED — `f64` is not `Ord`, and workspace exclusion hid it (2026-08-31)

`cargo test --manifest-path crates/sigker/Cargo.toml --lib` fails to build:
**E0277, 3 errors** — it calls `slice::sort` on a `(Vec<usize>, f64)`, and
`f64` is not `Ord`. This is not a regression: verified against *unmodified*
`sigker` at `c6647fab^`, so it predates #1101 and has presumably been true
since the code was written (`crates/sigker/src` last touched 2026-05-07).

**Why nobody found out.** `sigker` is workspace-**excluded** in `Cargo.toml`,
so `cargo test --workspace` never builds it and no CI job ever did either.
The same exclusion is what let its formatting drift to a rustfmt baseline
nothing was holding (#1101). Exclusion silences *every* gate, not just the
one you were thinking about — the formatting drift was the visible symptom
and this is the load-bearing one.

**Scope of #1101 with respect to this:** formatting only. It added a
`cargo fmt --manifest-path crates/sigker/...` step; it did **not** add a
test or clippy gate, deliberately — arming a test gate on a crate that
cannot compile its tests would fail every subsequent PR for a defect it
did not introduce (the same reasoning `style.yml` already records for
`causal-edge`'s clippy debt).

**The fix is not obvious and is not scoped here.** Sorting by an `f64` key
wants `sort_by` with `partial_cmp` plus an explicit NaN policy, or
`total_cmp` — and which is right depends on whether NaN is reachable in
that path, which nobody has checked. Someone has to read the algorithm,
not just satisfy the type checker.

**Falsifier when it is fixed:** `cargo test --manifest-path
crates/sigker/Cargo.toml --lib` builds and reports a test count > 0. Today
it reports a build failure, which is distinguishable from "0 tests".

> **⊘ CORRECTED + RESOLVED (2026-08-31).** Two corrections to the entry
> above, both from reading the code instead of the error message:
>
> 1. **"The fix is not obvious" was wrong — overstated by its own author.**
>    The failing sorts are in `#[cfg(test)] mod tests` only
>    (`shuffle.rs:122-123`, test `shuffle_is_commutative_in_count`); the
>    *library* always compiled. And no NaN policy decision was actually at
>    stake: the `f64` is a shuffle-multiplicity coefficient — exact small
>    counts accumulated by `+= 1.0` — so NaN is unreachable, and the sort
>    exists only to canonicalize two multisets before `assert_eq!`. Since
>    `shuffle_product` aggregates duplicate words, the word is already a
>    unique key; ordering by word is canonical and the coefficient never
>    breaks a tie. The fix was mechanical: `sort_by` on
>    `word.cmp(...).then(coeff.total_cmp(...))` — `total_cmp` chosen not as
>    a NaN policy but to keep the comparator total without an unwrap.
> 2. **"tests have never run" resolved with a real first run:** the suite
>    passes **40/40** on its first execution ever. Nothing was hiding
>    behind the compile error. Falsifier satisfied (test count 40 > 0).
>
> One observation banked while in the file, relevant to the subset-logic
> front: `shuffle_product` itself is implemented as **binary-mask
> enumeration** — each interleaving is a mask with exactly p ones
> (`mask.count_ones() as usize != p`, `shuffle.rs:51-53`), i.e. the
> size-p subsets of positions. The carrier types share nothing with
> `FieldMask`, but the combinatorial substrate is the same subset logic.

---

## ISS-SUPERSESSION-GENERATOR-DID-RANGE-NARROW — the coverage generator reads `D-XXX-0..4` as one D-id (2026-08-28)

`.claude/tools/supersession_index.py` extracts only the FIRST id from a
plan's `D-XXX-0..N` range notation (so `D-MEP-0..4` counts as `D-MEP-0`
alone), and its board input set excludes `.claude/board/STATUS_BOARD.md` —
where the per-deliverable rows actually live. Net effect: a plan that writes
its D-ids as a range gets a coverage number that cannot reflect its
deliverables. Found by CodeRabbit on #1074.

**Deliberately NOT fixed in #1074, and the reasoning is the tracked part:**
the generator is shared by every plan in the repo and its output is CI-gated
(`regenerate-and-diff`). Changing range expansion or the board-input set
re-scopes EVERY other plan's coverage number in the same commit — a
repo-wide governance change riding inside a plan-only PR, which is the
drive-by this board's hygiene rule exists to prevent. CodeRabbit agreed with
the scope call and recorded it as a review learning.

**The fix, when it lands, needs its own PR carrying the complete before/after
coverage diff across all plans**, so the re-scoping is visible and
reviewable rather than a side effect. Affects every plan using range
notation, not just `mul-ewa-trust-propagation-v1`.

## ISS-TOKEN-TENANT-16-COLLIDES-WITH-HOLEV3 — `token-value-tenant-v1` (merged #1072) assigns an ordinal already reserved (2026-08-28)

**BLOCKS D-TVT-2.** `.claude/plans/token-value-tenant-v1.md` §2 assigns
`ValueTenant::Token = 16` and re-bases only `BoardAggregates` to 17. But
`INTEGRATION_PLANS.md:653` already records **`HoleV3 = ValueTenant 16` as a
hard blocker**, and `:726` repeats it. Two tenants claim discriminant 16 on
`main` today. Found by a CodeRabbit review that landed AFTER #1072 merged.

**Do not implement D-TVT-2 until the reservation is adjudicated.** Either
`HoleV3` rebases, or `Token` takes the next free ordinal and
`BoardAggregates` rebases accordingly — an operator/board call, not a
plan-local one. Whichever way it goes, the descriptor's offset stays DERIVED
(`value_offset()`), never a literal.

**Root cause, recorded because it generalizes:** the plan verified that
`BoardAggregates` re-bases (the *documented* reservation adjacent to the
tenant list) and stopped there — it never swept `INTEGRATION_PLANS.md` for
OTHER pending ordinal claims. A discriminant assignment must grep the whole
board for the target ordinal, not just read the enum's own neighbourhood.

## ISS-TVT-3-DISABLE-RUN-IS-VACUOUS — `token-value-tenant-v1`'s F-TVT-3 gate cannot fail (2026-08-28)

F-TVT-3's disable-run reads: "remove the `VALUE_TENANTS` descriptor →
`verify_layout` goes red." Measured by a codex review (post-merge):
`NodeRowPacket::verify_layout()` inspects only the three fixed
`NODE_ROW_COLUMNS` entries (key, edges, the whole 480-byte value slab) — it
never walks the nested tenant descriptors, so removing one cannot turn it
red. **The prescribed falsifier is vacuous** — the exact defect class this
repo's own falsifiability rule exists to catch, shipped inside a plan that
invokes that rule.

Replacement when D-TVT-2 runs: assert `VALUE_TENANTS` contiguity +
discriminant ordering + the `Full` mask directly, and disable-verify THAT.

## ISS-TVT-HYDRATION-REGION-CLAIM-WRONG — the plan contradicts the code it cites (2026-08-28)

`token-value-tenant-v1` W0 states `HydrationSource::from_env()` returns a
hard `None` on a missing var and lists `AWS_DEFAULT_REGION` among the five
required. Actual (`lance-graph-hydrate/src/env.rs:56-59`):
`env("AWS_DEFAULT_REGION").unwrap_or_else(|| "auto".into())` — the region is
OPTIONAL with an `"auto"` default; only key/secret/endpoint/bucket are
required. A W0 implementation written from the plan's text would reject a
configuration the shared hydration API intentionally supports.

Also open on that plan, same review batch, lower severity: candidate B's
continuation contract is undefined (identity, link fields, ordering,
termination, chain-length budget); W1/W4 name no numeric thresholds; and W3's
`mint_for` step contradicts §5's "No V1 mints, anywhere."

## ISS-KANBAN-PLAN-EXIT-HAS-NO-NAMED-ROUTE — `KanbanColumn::Plan` is legal in the DAG but no routing primitive emits it (2026-08-28)

Surfaced by a codex P1 on #1074 and confirmed by reading
`contract/src/kanban.rs` at HEAD. `advance()` is documented as "the first
non-`Prune` successor"; `Evaluation::next_phases()` is `[Commit, Plan,
Prune]`, so `advance()` returns **`Commit`, always**. `veto()` returns
`Prune`. `Hold` returns `None`. Therefore, **starting from `Evaluation`**,
`advance_on_gate`'s reachable set is exactly `{Commit, Prune, None}` (from
other phases `Flow` yields that phase's own first non-`Prune` successor —
`Planning → CognitiveWork`, `CognitiveWork → Evaluation`, `Plan → Planning`;
`Evaluation` is the only phase whose successors include `Plan` at all). So
**`Plan = 4` — "re-enter Planning carrying the witness", the revision exit —
is emitted by no named primitive**; only a caller hand-walking
`next_phases()` can reach it.

**Open question, for the operator, not for a plan to settle:** is this
intentional Rubicon discipline (revision is a deliberate act, never a gate's
automatic output) or an omission (`revise()` missing beside `advance()` /
`veto()`)? Either answer is defensible; the current state is that the
transition the kanban×Rubicon model names as its re-plan exit has no ergonomic
route, while `Prune` — its sibling terminal — got one in D-MCAL-4.

**Consequence already absorbed:** `mul-ewa-trust-propagation-v1` W3 was
re-scoped from a "Commit→Plan flip rate" (unmeasurable) to a
"Commit→{Hold,Prune} flip rate" before any work started. No code depends on
this issue's resolution today.

# Issues Log — Open + Resolved (double-entry, append-only)

## ISS-F-MUL-6-HALF-BUILT (2026-08-27) — OPEN

D-MCAL-6 built **one** of two known consumers. ada-rs was compiled against the
combined arc head (3 errors, all pre-existing #1045, zero from the arc).
MedCare-rs was **not** built — it is covered by symbol-level reasoning plus the
in-tree pins, which is exactly what F-MUL-6 says is not a substitute for a
build.

The first version of the gate report marked the falsifier *discharged* anyway.
That contradicted its own §0 criterion, and was corrected on review (#1070):
the falsifier is **OPEN**.

**Consequence, and the reason this is an issue rather than a footnote:** the
contract rename tracked by `ISS-MUL-GATE-NAMED-FOR-THE-WRONG-LAYER` is blocked
on D-MCAL-6. If this gate is read as passed, the rename unblocks without the
compatibility proof it is supposed to wait for.

**To close:** stand up the MedCare-rs build (`ogar-obo`, `jc`,
`medcare-cohorts` and the lance stack, all git deps) and compile
`medcare-first-thought` against the arc head. Expected result is green —
MedCare touches no symbol the arc changed — but expected is not measured.


## ISS-MUL-GATE-NAMED-FOR-THE-WRONG-LAYER (2026-08-27) — OPEN

`contract::mul::GateDecision` is measured (D-MCAL-1) as the **execution /
commit gate**: every consumer commits, cancels, or defers work — kanban phase
moves (`Block` → `Prune`, the Libet veto), `ActionState::{Committed, Pending,
Cancelled}`, the tier-router's `Rest` dispatch, the supervisor's next column.
None routes to a compass, an exploration, or a learn-first path. The MUL-shaped
output the architecture diagram calls for exists separately as
`lance_graph_planner::mul::gate::MulGateDecision{Proceed, Sandbox, Compass}`.

So the type is correct and its **module name is wrong**, and the wrong name is
load-bearing: it is why two external repos reached for a MUL type to express a
consent veto and an evidence contradiction (D-MCAL-4). A name that tells a
consumer "this is where decisions about confidence go" will keep attracting
producers that have no confidence state.

**Not fixed in D-MCAL-3, deliberately.** A rename touches four in-tree
consumers plus ada-rs and MedCare-rs, and would bury a semantic decision inside
a mechanical diff. D-MCAL-3 names it correctly in prose and pins the behaviour
with falsifiers (`f_mul_4_*` in `kanban.rs`); the symbol move is its own
reviewable PR.

**Blocked on:** D-MCAL-4 (domain producers off the type) and D-MCAL-6 (consumer
builds green). Renaming before those land would break consumers twice.

**Candidate landing shape** (not decided): the type moves to a module named for
what it gates — `contract::execution_gate` or alongside `contract::kanban` —
with a deprecated re-export at `mul::GateDecision` for one cycle, per
I-LEGACY-API-FEATURE-GATED's rule that a name must not silently change meaning.
## ISS-PLANNER-SANDBOX-STILL-CARRIES-FREE-TEXT (2026-08-27) — OPEN

`lance_graph_planner::mul::gate::MulGateDecision::Sandbox { reason: String }`
still carries the free-text field that #1045 removed from the contract's gate,
for the same reasons: it heap-allocates on a decision path, and it stores a
*rendering* of state that exists in typed form beside it.

Found while measuring D-MCAL-5. The defect is one crate over from where it was
fixed, which is why the earlier sweep missed it.

**The typed successor already exists and is already ruled.** T10
(`mul-calibration-not-verdict-v1.md`, operator-ruled 2026-08-26):

    Sandbox := Counterfactual + Revision

so the arm's payload is not a string describing why a sandbox was chosen — it
is the counterfactual lane the reasoning was routed into
(`contract::counterfactual::CounterfactualMailbox`) and the revision verdict
that lane exits through (`revise_if_minority_wins`).

**Blocked, and honestly so:** both of those entry points are `todo!()`, blocked
on D-PERSONA-5 (ractor outer-swarm registration). So this cannot be fixed by
swapping the field today — the replacement carrier is declared, not built.
`tests/d_mcal_5_arms_already_public.rs::sandbox_arm_carrier_is_declared_but_not_implemented`
pins that unimplemented state with `#[should_panic]`, so when D-PERSONA-5 lands
the pin fails and this issue surfaces again instead of aging quietly.

**Not fixed by minting anything.** D-MCAL-5's prohibition applies here too: the
fix is to finish the counterfactual scaffold, never to add a gate variant that
names the sandbox.
## ISS-NO-CAUSAL-SIGN-ON-EDGES (2026-08-26) — OPEN

`CausalEdge64` carries **no Inc/Dec polarity**. Measured: `grep -niE
"polarity|Increase|Decrease"` over `lance-graph-contract/src` + `causal-edge/src`
returns only clause-level negation cues (`grammar/clause_cues.rs:128`, *"words
that flip a clause's predicate polarity"*) and NARS observation polarity
`f ∈ {0,1}` (`grammar/thinking_styles.rs:151`). Neither is an edge-level causal
sign.

Consequence: the **state axis** of a target-relative admission test has no
carrier, so

```
↑ steroid → ↓ inflammation      admitted silently against a target needing  ↑ inflammation
```

on a perfect entity match. Causal-Audit's expander emits signed triples
`(u, Inc|Dec, v)` and its hard state-conflict kill depends on that sign; ours
cannot express the conflict at all. This is a substrate-tier question — where
does causal sign live: an edge field, a `ValueTenant` lane, or a
`ClassView`-declared reading? — and per the missing-capability STOP rule it is
answered one tier down BEFORE any walker consumes it. Deliberately left open.
Ref: `.claude/plans/octopus-causal-cot-audit-v1.md` §15.3, §16.3.

## ISS-D-ECG-6-BUDGET-WITHOUT-ADMISSION (2026-08-26) — OPEN

D-ECG-6 (`entropy-closure-causal-ground-v1.md:208`) specifies a *"census-ranked
frontier: prefer `IndirectKnown` > `IndirectUnknown` > `Unknown` for
tractability"*. That ranks by how tractable a candidate's **own topology** is —
never by whether the candidate is **relevant to the hole being filled**. It is a
BUDGET with no ADMIT stage in front of it.

Against the measured Causal-Audit ablation that is the failure mode with the
large coefficient: budget without admission is the "simple alignment" arm
(Path Reach 96% → 15%), while the ranking itself is worth 3.3pp over random
prune. D-ECG-6 has the cheap half and is missing the expensive one.

Amendment (that plan's to make, not the audit's): insert ADMIT before the census
rank — a sharpening of the existing FILTER stage from "static constraints" to
"target-relative type check". No new D-id, no new plan.
Ref: `.claude/plans/octopus-causal-cot-audit-v1.md` §15.2.

## ISS-RUNG-VS-BAND-CARDINALITY-COLLISION (2026-08-26) — OPEN

Two ladders share both endpoint names and differ in cardinality and meaning:

| type | file | values |
|---|---|---|
| `RungLevel` | `contract/src/cognitive_shader.rs:157` | **10** — `Surface 0 … Transcendent 9` |
| `ReasoningBand` | `causal-edge/src/layout.rs:353` | **8** — `Surface 0 · Association · Relation · Causal · Counterfactual · Perspective · Meta · Transcendent 7` |

CE64 61..63 is three bits, so it **physically cannot hold a `RungLevel`**
(10 > 2³). Any "8×10" shorthand for the alpha receipt must state which 8 it
means: the 8 is DOMAINS (for which no carrier exists — measured absent), NOT the
eight reasoning bands. A session reading "8×10" inside this codebase will
collide the two by default.
Ref: `.claude/plans/octopus-causal-cot-audit-v1.md` §16.1.

## ISS-ALPHA-NOT-LOAD-BEARING (2026-08-26) — OPEN

`AttentionMaskSoA` (`cognitive-shader-driver/src/attention_mask.rs`) has **no
production consumer**. Measured: every hit outside its own module is a `pub mod`
line or a doc-comment (`lib.rs:93,94`; `mailbox_soa.rs:11`, which explicitly says
*"NO AttentionMask/LRU"*; `attention_facet.rs:103`). The transition function is
`elect_mode(Domain) -> DispatchMode` (`contract/src/dispatch_mode.rs`), and
`Domain` is derived from gate + surprise + contradiction — never from the
attention mask. There is no edge from the attention carrier into the next
transition at all.

Consequence: an intervention on a claimed alpha state would be silent in BOTH
the relevant and the irrelevant arm, so F-OCT-1 fails and F-OCT-2 passes
*vacuously*. A vacuously-passing silent arm is the `closed_class_guess` 150/150
defect one level up (CLAUDE.md falsifiability rule), so F-OCT-2 must be reported
RED until F-OCT-1 is green.

**The fix is NOT to wire alpha into dispatch so the falsifier passes** — that is
building the test's answer. The measurement stands: the "interventionally
load-bearing" axis of the thesis is currently unearned.
Ref: `.claude/plans/octopus-causal-cot-audit-v1.md` §2, D-OCT-1/2.

## ISS-REASONING-BAND-GATES-NOTHING (2026-08-26) — OPEN

`ReasoningBand` (CE64 61..63) is minted, decoded, round-trip-tested
(`causal-edge/src/v2_layout_tests.rs:480`) and asserted untouched by the whole
control loop (`probe_revision_kanban_hinge.rs:1404`) — and **gates nothing**.
Every grep hit is a probe, a test, or a doc-comment; `ogar/recipe_vocab.rs:63`
states outright that it *does not write* one. The sudoku walker's GATE stage
therefore has a carrier and no mechanism, which is what F-OCT-7 measures.
Cross-ref `ISS-BAND-READING-UNMINTED-IN-OGAR` — the blocker is upstream.
Ref: `.claude/plans/octopus-causal-cot-audit-v1.md` §4, §6, D-OCT-7.

## ISS-BAND-READING-UNMINTED-IN-OGAR (2026-08-26) — OPEN

The two halves of the domain lens live in different repos and do not meet.
`ClassView::band_reading` (`lance-graph-contract/src/band_reading.rs`) is a
total, zero-fallback, fallible per-`(classid, rail)` lookup — the consumer side
of the D-ACR-7 contract. `OGAR/crates/ogar-class-view/src/lib.rs` (662 lines,
`OgarClassView` / `known_class_ids()` / `object_view()`) is the producer that
mints class views, and `grep -rn band_reading` over `OGAR/crates` returns
**nothing**. The contract can ask a class which lens it declares; the producer
never answers.

Per the missing-capability STOP rule this lands as an **OGAR-tier change first**
— never a hand-rolled default in the consumer or in the walker. F-OCT-7 is
blocked on it. Measured at OGAR `c02efa1` (read-only clone, this session).
Ref: `.claude/plans/octopus-causal-cot-audit-v1.md` §14.2.

## ISS-DOMAIN-LENS-BY-CONVENTION-ONLY (2026-08-26) — OPEN

`medcare-rs/crates/medcare-first-thought/src/plateau.rs` documents a real
domain-conditioned reading ruling: qualia is a legitimate substrate tenant, but
*for medicine* a proven ontological relation is evidence with a truth value, not
a felt state — so clinical evidence rides the **edge tenant** and the **qualia
tenant stays ZERO**. Same world, same columns, same `CausalEdge64`; the domain
rules one tenant out. This is the strongest empirical support in the stack for
the domain-conditioned-lens thesis.

It is also **prose in one consumer**. Nothing in the spine enforces it, records
it, or could detect its violation, and `medcare-rs` has zero hits for
`CausalTopology` / `ReasoningBand` / `SettlementCell`. A lens honoured by
convention is not a lens the architecture has.
Measured at medcare-rs `572eb87` (read-only clone, this session).
Ref: `.claude/plans/octopus-causal-cot-audit-v1.md` §14.1, §14.3.

## ISS-MUL-GATE-OUTCOME-COUPLED-TO-PRODUCER-GROUND (2026-08-26) — OPEN (thesis storno-corrected same day)

**PR #1045 correctly removed redundant prose from the MUL hot path, but
accidentally promoted MUL-specific ground into the public gate outcome
contract.** `GateDecision::{Hold, Block}` went from `{ reason: String }` to
`{ texture: TrustTexture, flow: FlowState }`. Inside MUL that is strictly
better — typed, `Copy`, heap-free, SIMD-packable, and the pair is exactly what
`gate_decision_i4` already computed. At the **public** boundary it is a
narrowing: every implementor of `MulProvider` must now phrase its verdict in
MUL's vocabulary, whether or not MUL's vocabulary is where its reason lives.

A consent veto is not a trust texture. An evidence contradiction is not a flow
state. The contract offers no way to say `Block` without claiming MUL
provenance.

### The break is real, not hypothetical

`ada-rs/src/contract_impls.rs:72` implements `MulProvider` and constructs
`GateDecision::Block { reason: format!("consent {:?}", …) }` — the removed API.
`ada-rs/Cargo.toml:61` binds `lance-graph-contract` by **git URL with no branch
or rev**, and the repo carries **no `Cargo.lock`**, so the break is live on any
fresh build, not merely on a future `cargo update`. Verified 2026-08-26 against
`origin/main`.

### Why the workspace gates did not catch it

#1045 passed clippy `-D warnings`, member-tests, and the full contract suite.
Every *in-workspace* caller matches with `{ .. }` or constructs through the
evaluator, so nothing in this repo noticed. **Workspace-green is not
contract-green**: the consumer that broke is not in the workspace and pins no
rev. This is the generalizable half of the finding.

### Measured scope

- The public surface is **two traits**, not one: `MulProvider::gate_check`
  (`mul.rs:245`) and `PlannerContract::gate_check` (`plan.rs:160`) — `plan.rs:7`
  imports the same `mul::GateDecision`.
- `MulGateDecision` is **already taken** by
  `lance-graph-planner/src/mul/gate.rs:19` (`Proceed`/`Sandbox`/`Compass`), and
  its doc records that it was renamed from `GateDecision` in M15 *to escape this
  exact collision*. Reusing that name for a new MUL-ground type would re-collide
  it a second time.
- `TrustTexture` exists twice with different variants (contract:
  `Calibrated/Overconfident/Underconfident/Uncertain`; planner:
  `Murky/Dissonant/Fuzzy/…`) — independent corroboration that trust texture is
  producer ground, not a universal gate field.
- In-tree EXCLUDED crates (`lance-graph-ogar`, `symbiont`, `cognitive-stack`)
  reach the contract transitively through OGAR but each `[patch]`es it onto the
  working-tree path copy, so they are **protected** — and correspondingly are
  **not** evidence of consumer coverage.

### The correction

Separate the universal ordinal **outcome** (`GateLevel`: Flow=0, Hold=1,
Block=2 — the ladder #1052 aligned) from **producer-owned provenance**, which
stays with the producer and reaches the record through witness/alpha, never
through the gate type. `#1045 is not reverted`: MUL keeps its typed ground
internally and its hot path stays heap-free.

Explicit anti-goal: **no** `enum GateGround { TrustFlow, Consent, MedicalEvidence, … }`
in the contract. That moves the coupling outward and makes
`lance-graph-contract` own everybody's epistemology.

### Companion rule (the durable half)

> A source-breaking change in `lance-graph-contract` is not verified until
> known unbound-git consumers **build** against the proposed head. Not grep.
> Not "all workspace callers use `{ .. }`."

### Not fixed in this entry

No consumer-side stopgap was pushed. Reconstructing `TrustTexture`/`FlowState`
at an ada-rs consent veto would compile while fabricating provenance the
producer never asserted — a green lie is worse than an honest red build. The
consumer lands after the contract does.

Plan: `.claude/plans/mul-gate-outcome-vs-ground-v1.md` (D-GATE-1..6,
falsifiers F-GATE-1..5). Related: `ISS-GATEDECISION-ORDINAL-COLLISION`
(RESOLVED, #1052) — that one aligned the ordinals this entry's `GateLevel`
would carry.


## ISS-PERTURBATION-P64-ADDRESS-IDENTITY-UNPROVEN (2026-08-26) — OPEN

The dense perturbation field (`PerturbationDto.energy`, canonically 4096
codebook-indexed f32) and the p64 palette field (64×64 = 4096 cells, addressed
`S/4 × O/4` from `CausalEdge64` via `edge_to_block`) were DESIGNED as one
space — the 64×64 field as the COCA codebook LUT, SPO 2³ as its 8×
amortization, CE64's 3×8 = 24 SPO bits carrying the NARS decomposition
(design intent, operator 2026-08-26). But intent is not identity: the code
has never proven `energy[i] ↔ cell[i/64][i%64] ↔ (S/4, O/4)`, and the two
spaces may have drifted apart across the format history. The audit question (Q1),
before any wiring: what was the canonical `codebook_id[0..4095] ↔
(row, col)[0..63]²` map — (A) row-major `id>>6, id&63`, (B) Morton
deinterleave 12→6+6, (C) codebook-specific permutation? No mapping exists in
code today (grep: thinking-engine, p64-bridge, deepnsm — zero hits for the
6+6 split); historical P64/COCA/Morton docs and fixtures are the evidence
base. A row-major cast tests green under bijection even if the truth was
Morton — and still spatially scrambles the field. Until `energy[i] ↔ cell[row][col]`
is proven, no lowering of the perturbation field onto the p64 mask ALU may be
wired — count-equality is not identity, and wiring on it would be
representation-before-generator (grounding-descent plan §7a's named error).

Probe design (CONTROL: today's top_k→min/max window as baseline; EXPERIMENT:
energy → proven 64×64 mask → p64 combine/contra/style; SABOTAGE: permute the
energy↔cell addressing — same result under permutation kills the ALU
hypothesis) recorded in
`E-THE-PERTURBATION-FIELD-NEVER-REACHED-THE-MASK-ALU-1`.

Scope sharpened same day (operator): the FORWARD design question is not to
restore the 4096-lexicon mapping — the idea migrated up into the token seam
(tesseract-paperless → #1017 token receipt → DeepNSM-v2 on the 256:256 rail,
#798). p64's modern role is a WORKING-SET ALU: the question is where in that
intake path a ≤ 4096 active set first arises to justify the 64×64 mask field.
Q1 stays open as history forensics (it decides whether any legacy fixture can
be read spatially at all).

Second gate, sequenced strictly behind Q1 (added same day): the METRIC
hypothesis — helix24/Fisher-2Z as the field's distance (2Z = geodesic ρ, the
exactly-uniform LUT axis per #1040). It must not appear to solve Q1: cell
identity first, distance-between-cells after. Decisive design: same IDs /
energies / masks / Top-K budget, A = Morton+2Z, B = Morton+grid, C =
Morton+permuted-2Z; `A ≈ C` kills the metric, `A > B ∧ A > C` confirms it.
Gate (a) for the energy register is MEASURED (PROBE-ENERGY-ARCTANH-DOMAIN):
domain holds for the field, fails exactly at the attractor (max == 1.0 is the
fixed point) — winner excluded or clamped at documented depth (2Z ceiling
14.5/21.4 ρ for ε = 1e-6/1e-9).

Not actioned: the probe needs real (non-induced) perturbation fields, and the
mapping proof is a measurement, not an inspection.

## ISS-GATEDECISION-ORDINAL-COLLISION (2026-08-26) — RESOLVED (2026-08-26)

**Two live types are named `GateDecision`, and their locked byte mappings are
inverted.** Anything that packs one and reads the other silently swaps *hold*
and *block* — proceed-with-caution becomes reject.

| | 0 | 1 | 2 | doc |
|---|---|---|---|---|
| `mul::GateDecision::to_disc` | Flow | **Hold** | **Block** | *"Mapping is locked"* |
| `collapse_gate::GateDecision.gate` | Flow | **Block** | **Hold** | *"matches ndarray CollapseGate ordinals"* |

`lance_graph_contract::GateDecision` at the crate root (`lib.rs:211`) resolves to
the **collapse_gate** one — a 2-byte `Copy` struct (`gate: u8` + `MergeMode`).
`kanban.rs:26` imports the **mul** one. Both are reachable, both are exported,
and the names do not disambiguate at a call site.

### ⊘ Correction, same day: the substrate backs `mul`, not `collapse_gate`

The first version of this entry said aligning `mul` to ndarray would supersede
`mul`'s lock, on the assumption that `collapse_gate`'s comment — *"matches
ndarray CollapseGate ordinals"* — was true. **It is not.** Measured in the fork:

- `ndarray::hpc::qualia_gate::QualiaGateLevel` is `#[repr(u8)]` with explicit
  discriminants: `Flow = 0`, `Hold = 1`, `Block = 2`.
- `ndarray::hpc::bnn_cross_plane::CollapseGate` declares `Flow, Hold, Block`
  in that order (implicit 0, 1, 2).

Both match `mul::to_disc`. So `collapse_gate::GateDecision` is the side that
disagrees with the substrate, **and its stated justification cites the substrate
incorrectly** — the comment is the defect, not merely the constants.

Independent corroboration inside this repo: `deepnsm-v2/src/evidence.rs:476-493`
asserts `to_disc()` as 0 = Flow, 1 = Hold, 2 = Block, against live evidence
values. A consumer already depends on `mul`'s ordering.

**Blast radius of the fix, measured.** Every consumer of
`collapse_gate::GateDecision` reads it through `is_flow()` / `is_hold()` /
`is_block()` or the named constants (`FLOW_XOR`, `FLOW_BUNDLE`, `FLOW_SUPER`,
`HOLD`, `BLOCK`) — no call site compares the raw `gate: u8`. Searched
`soa_envelope.rs` and `canonical_node.rs` for a persisted gate byte: none (the
hits are version gates and `MailboxId`). `lance-graph-java` names `GateDecision`
only in a plan document, never in `native/lgj-abi`, so no ABI carries it. The
change is three constant values plus three accessor comparisons; behaviour is
preserved through the accessors.

Still not actioned in this PR, and now for a smaller reason than before: it
changes values in a type the crate root exports, which deserves its own diff and
its own review rather than riding along with a hot-path allocation fix.

Found while auditing PR #1033's claims, but it exists independently of that PR
and predates it.


### ⊘ Resolution (2026-08-26, this branch)

`collapse_gate::GateDecision` is now aligned to the substrate ordering:
`HOLD.gate = 1`, `BLOCK.gate = 2`, accessors updated (`is_hold() == 1`,
`is_block() == 2`), and the false "matches ndarray" comment replaced with a
truthful citation of `ndarray::hpc::qualia_gate::QualiaGateLevel`
(Flow = 0, Hold = 1, Block = 2). A cross-type falsifier
(`test_gate_ordinals_agree_with_mul_gate_decision`) pins both `GateDecision`
types to the same ladder — Flow == 0 == Flow, Hold == 1 == Hold,
Block == 2 == Block — so a drift in either type fails the contract suite.
Raw-byte consumer sweep re-run on the final diff: every call site reads
through accessors or named constants; no `gate == 1` comparison exists
outside the type itself; no persisted or serialized gate byte anywhere.

### ⊘ Storno, same day: the thesis was still too close to the old mistake

This entry framed the fix as *separate the universal OUTCOME from producer-owned
GROUND* and proposed `GateLevel`. Measured against the code, that is wrong twice:

1. **`GateLevel` would have generified the EXECUTION gate.** Every in-tree
   consumer of `mul::GateDecision` is a commit/cancel/defer path
   (`kanban::advance_on_gate` phase DAG + Libet veto, `action.rs` ActionState,
   `sigma-tier-router` Rest dispatch, `kanban_actor::mul_target`). Not one routes
   it to a compass, an exploration, or a learn-first path. MUL's actual output
   already exists as the planner's `MulGateDecision{Proceed{free_will_modifier},
   Sandbox{reason}, Compass}`, whose four gate checks match the operator
   diagram's four checkboxes verbatim and in order.
2. **The first correction is not outcome-vs-ground at all — it is axis
   orthogonality.** `TrustTexture` (calibration) and `FlowState`
   (Csikszentmihalyi challenge/skill) are independent coordinates that
   `MulAssessment` already carries apart. `Hold { texture, flow }` fuses them at
   the exact boundary where the caller already holds both (the trait takes
   `&MulAssessment`) — a second projection across axes. The flow axis's measured
   consumer is thinking-style adaptation (`planner/thinking/style.rs:272-275`,
   `FlowState → StyleFamily`), i.e. attention-field modulation, not a reason a
   gate said Hold.

**#1045 is therefore more correct than this entry assumed.** Its core stands
whole: strings out of the hot path, typed `Copy` state, SIMD≡scalar equivalence.
The one step past it was *typed state exists → therefore stuff it into
`GateDecision`*, instead of keeping it in the assessment and deriving planner
behaviour separately. The ada-rs break is the **diagnosis**, not the defect: a
consumer had been using MUL as a generic three-state control channel.
`MulProvider` and `PlannerContract::gate_check` have **zero in-tree
implementors** — the canonical evaluator is the free function
`gate_decision_i4` — so both traits exist only as an external verdict surface.

Corrected thesis: `DOMAIN EVIDENCE → MUL CALIBRATION → PLANNER HINT`, axis
orthogonality first. `GateLevel` (D-GATE-2) and the trait-signature change
(D-GATE-3) are WITHDRAWN. Successor plan:
`.claude/plans/mul-calibration-not-verdict-v1.md` (D-MCAL-0..6, F-MUL-1..7).
What survives verbatim from this entry: the measured break in ada-rs, and the
rule that a source-breaking contract change is unverified until known
unbound-git consumers BUILD against the proposed head.

## ISS-STRINGS-IN-THE-I4-GATE-HOT-PATH (2026-08-26) — RESOLVED (this PR)

**Rule: no strings in a hot path.**

`mul::GateDecision::{Hold, Block}` carried `reason: String`. `gate_decision_i4`
— i4-quantised qualia, the name says hot path — allocated on the heap five times
per call (3× `Hold`, 2× `Block`).

Three things made it worse than a missed optimisation:

1. **The module header already claimed otherwise.** The D-CSV-8 banner
   (`mul.rs`, above the i4 path) reads *"no heap allocation"* and
   *"GateDecision::Hold/Block carry &'static str reason to preserve zero-alloc"*.
   Neither was true of the code directly beneath it.
2. **The workaround was already built.** A separate scalar batch path exists
   *because* the strings cannot be SIMD-packed — stated in the source at two
   places, plus a comment naming the allocation as the bottleneck.
3. **The strings were derived and never read.** Each was a rendering of the
   `(TrustTexture, FlowState)` pair computed two lines earlier and already typed
   `Copy + repr(u8)`. Searched the workspace for a read of the field: none. The
   type's own batch test compared discriminants only.

Storing a second, unpackable projection of state that already exists in typed
form is the defect; the allocation is the symptom.

**Fix:** the payload is the typed pair. `GateDecision` is now
`Copy + PartialEq + Eq`, heap-free, and every payload byte is a `repr(u8)` enum.
`GateDecision::reason()` renders the prose on demand, `&'static str`, derived
from the payload so it cannot drift from the decision it describes.

Falsifier, both legs: `grep -n "to_string()" crates/lance-graph-contract/src/mul.rs`
returns 0; and the batch/scalar equivalence test now asserts full equality
instead of the discriminant, so a divergence in `texture` or `flow` is
observable — it was masked before.

Age at removal: 6 days (`b67f195`, 2026-08-20, PR #969 — the commit whose own
message declares an *"intentionally stupid substrate … all semantics as
interpretations layered above it"*). Prose reasons inside the substrate's own
decision type are semantics baked into the substrate, not layered above it.

Left open deliberately: `Hold` is the `_ =>` catch-all and 3 of 5 match arms
reach it. Whether a state that fires on most inputs is a state or a default with
a name is a distribution question over the qualia space, unmeasured. It is not
answered by this PR and should not be answered by inspection.


## ISS-STALE-AUTHORITY-LOCKS (2026-08-25) — RESOLVED

**Project rule: no tracked `Cargo.lock`.** Dependency authority comes from
`lance-graph-contract` `hotplug.rs` / `ogar-vocab` / `lance-graph-ogar`; a
committed lock beside that authority is a second, silently-diverging reading of
it.

Two tracked locks pinned the OGAR authority at `719471d` — **two commits
stale**, predating both `typed_field` (0x080A) and the `0xC6 Mmio` mint
(OGAR #284, `c02efa1`):

- `Cargo.lock` (workspace root)
- `crates/cognitive-stack/Cargo.lock`

A build routed through either resolved a pre-Mmio, pre-`typed_field` codebook,
while `lance-graph-ogar` — which tracks no lock — resolved the real one. Two
readings of "what the codebook contains" in one repo.

Measured 2026-08-25: 29 tracked locks total; only these two referenced
`AdaWorldAPI/OGAR`. `lance-graph-ogar` correctly tracks none (a lock seen there
during this session was a local build artifact, not a committed pin).

CI never surfaced it: the workflow checks OGAR out as a sibling directory, so
the parity job resolves the authority live regardless of any lock.

### What shipped

Both tracked locks deleted; `.gitignore` carries a blanket `Cargo.lock` rule.
The ignore entry is load-bearing, not cosmetic: `release.yml` regenerates the
root lock (`cargo check`) then runs `git add -A`, which would otherwise
resurrect it on the next release.

Exact `=` pins for `arrow` (58.4.0) and `datafusion` (54.1.0) landed with the
deletion, in the workspace and in the two crates carrying their own ranges
(`lance-graph-python`, `holograph`). The lock was what kept those caret ranges
from moving; unpinned they would take the newest 58.x / 54.x on publication —
the drift `E-PIN-LANCE9-LANCEDB033-DF541-ARROW58-NO-DF53-1` forbids. The pins
match the versions resolving today, so the graph is unchanged.

Verified rather than asserted: a fresh resolve of the root workspace now pins
OGAR at `c02efa1` (Mmio included) where the tracked lock said `719471d`.
`cargo metadata` succeeds and reports one version each — arrow 58.4.0,
datafusion 54.1.0, lance 9.0.0. `lance-graph-ogar` parity 72/72;
`lance-graph-contract` 6/6 suites green. No `--locked` / `--frozen` anywhere in
CI, Dockerfiles, or scripts, so nothing depended on the pinned resolution.

### The consumer the first pass missed

Four Dockerfiles executed `COPY Cargo.toml Cargo.lock ./`, which fails at build
time in a fresh checkout once the root lock is gone: `Dockerfile:30`,
`Dockerfile.avx512:29`, `crates/thinking-engine/Dockerfile:5`, and
`Dockerfile.railway:13` — the last two use a repo-root build context (they
`COPY crates/...`), so their `Cargo.lock` is the root one, despite
thinking-engine tracking a lock of its own. All four now `COPY Cargo.toml ./`
and resolve during the build.

The pre-deletion audit grepped Dockerfiles for `--locked` / `--frozen` and
grepped `.github/`, `docs/`, `.claude/board/` for `Cargo.lock`, but never
grepped Dockerfiles for `COPY ... Cargo.lock`. **A consumer can depend on a
lock by copying it, not only by passing a flag** — that is the reusable lesson,
and the audit shape was wrong, not the tooling that caught it late.

No regression guard added, deliberately: a re-added `COPY Cargo.lock` fails
loudly at image-build time on the missing source file, so the failure mode is
self-detecting at the point of use.

### Left open, deliberately

- **The other 27 tracked locks stay tracked.** `.gitignore` never applies to
  tracked files, so the blanket rule does not untrack them. Doing so needs
  `git rm --cached` plus a pin sweep across those crates — its own change, its
  own review.
- **`build.yml` / `rust-test.yml` / `style.yml`** still list `Cargo.lock` as a
  path trigger. Inert (a filter on a file that cannot change never matches);
  removing it would pull three unrelated workflow files into scope.

### Accepted cost

Without a root lock, two builds at different times may resolve different
versions for the workspace's binaries. That is the cost the rule accepts. The
exact pins confine it to everything except the lance / arrow / datafusion
family, which is where drift would actually break something.

### Related, already merged

`lance_graph_ogar::parity::domains_agree` was a 19-arm hand-written `matches!`
over every domain pair — a lock in substance, needing a bump on every mint. It
went red on `Mmio` for exactly that reason, and the first attempted fix was a
20th arm. Now derived from the two enums' variant names (PR #1030, `d48496d`),
disable-run verified red-then-green.

## ISS-CORPUS-ADDRESSING-OPEN-POINTS (2026-08-22) — OPEN

Three points a 5+3 council left explicitly unresolved rather than settle by
picking the newer text. All three are operator calls.

1. **The `is_a` byte's referent.** Slot purity (`le-contract.md` §2) makes it a
   ClassView matter and, for a taxonomy, an OGAR mint. No consumer may invent it.

2. **Clause placement — within-row ordinal vs key rail slot.** D-RCC-2
   (`plans/rosetta-codebook-convergence-v1.md:110-117`, `Status: PROPOSED`) puts
   the clause as a within-row `clause_index`, for a stated reason: *verses ≠
   sentences*. The corpus-addressing draft put it in a key rail slot. **Neither
   design is ratified**, so this is a divergence between two proposals, not a
   correction of one by the other.

3. **F9 provenance for a derived clause boundary.** A clause split out of a verse
   by punctuation is content-derived. Whether such a value may serve as an
   address does not disappear when the clause moves from a key slot to
   `clause_index` — it relocates onto `clause_index` unanswered. D-RCC-2's own
   parenthetical is the same concern.

Follow-ups filed here rather than actioned (the council ratified a document, not
an implementation): `hhtl.rs`, `routing.md` §2 and `tenants.md` seam 3 carry no
cross-reference to the HHTL name split, so anyone entering through those docs
inherits the collision. Consumers keyed to the 3-slot tail reading, for the
record: `canonical_node.rs`, `ocr.rs`, `aiwar.rs`, `soa_graph.rs`,
`lance-graph-callcenter/src/graph_table.rs`.

## ISS-CI-GATE-IS-AN-ALLOWLIST-NINE-MEMBERS-UNGATED (2026-08-22) — RESOLVED same-day by PR #984

No workflow runs `--workspace` or `--all`. Every gate names one crate by path
(`--manifest-path crates/<name>/Cargo.toml`), so the CI surface is a
hand-maintained allowlist and **adding a crate to `[workspace] members` adds it
to no gate**. `style.yml:152` states this in a comment about `cargo fmt --all`.

Measured 2026-08-22: 11 of 25 members appear in no workflow. Two
(`lance-graph-catalog`, `lance-graph-planner`) are deps of `lance-graph`, so
their libs compile inside a gated build but their tests never run. **Nine are
gated by nothing:** `lance-graph-benches`, `neural-debug`,
`lance-graph-archetype`, `lance-graph-rbac`, `lance-graph-ontology`,
`lance-graph-consumer-conformance`, `sigma-tier-router`,
`cognitive-shader-driver`, `lance-graph-hydrate`.

This is not hypothetical: `lance-graph-hydrate` did not compile at `main`
(#981) — `object_store 0.13.2`, a semver-COMPATIBLE upstream release already
in the lockfile, moved `get`/`put` onto an extension trait. It was also
fmt-dirty and carried a live clippy warning. Full account:
`EPIPHANIES.md` `E-THE-GATE-IS-A-HAND-MAINTAINED-ALLOWLIST-NOT-THE-WORKSPACE-1`.

**Fixed here:** `lance-graph-hydrate` gets its `rust-test.yml` + `style.yml`
lines in this branch, and becomes a dependency of `lance-graph` (so its lib
also compiles inside an existing gate).

**RESOLVED 2026-08-22 by PR #984**, and the resolution went further than what
this entry proposed. The text below is kept as written — it was the state when
filed — with the outcome recorded here rather than edited into it:

- All members are gated now, not just `lance-graph-hydrate`. #984 measured each
  crate locally first and added a test step plus a rustfmt step per crate.
- `cargo build --workspace` landed as the structural net, so a FUTURE member is
  covered the moment it is listed in `[workspace]`. That was the standing
  choice this entry left to the operator; it was taken.
- The count in this entry's own title is WRONG and stays wrong on purpose. It
  says nine; there were eleven, because the member check behind it extracted
  with `"crates/[a-z0-9-]+"` — no underscore — and could not see
  `crates/surreal_container` or `tools/dto-class-check`. A membership check
  blind to two of its inputs is the same defect class this entry describes,
  one level up. Both are gated in #984.
- Not taken, still open: a `cargo test --workspace` job. Measured at 14 GB
  across 86 binaries against 3.5 GB for the compile — the same order as a
  runner's free disk. The per-crate test steps remain, so a new member's TESTS
  still need a line.

Original text, as filed:

**Still open — deliberately not fixed blind:** the other eight. Some exclusions
may be intentional (a benches crate, a research crate), and adding eight jobs
without knowing which are meant to be gated would trade a silent hole for
silent CI cost. What is needed is one decision — either a single `--workspace`
job (cheapest, catches every future member automatically) or an explicit,
per-crate rationale for each omission recorded next to the allowlist. That
decision is the operator's; this entry is the measurement it needs.


## ISS-HYDRATE-CRATE-HAS-NO-BUILD-GATE (2026-08-22) — SUPERSEDED same-day by ISS-CI-GATE-IS-AN-ALLOWLIST-NINE-MEMBERS-UNGATED (the cause was mis-stated; the crate is a workspace MEMBER)

`crates/lance-graph-hydrate` did not compile at `origin/main` (#981) and was
also fmt-dirty; both are fixed in the commit that files this. See
`EPIPHANIES.md`
`E-A-CRATE-WITH-ZERO-CONSUMERS-IS-BUILT-BY-NOTHING-AND-CAN-BE-MERGED-BROKEN-1`
for the measurement and the mechanism.

**What is fixed:** the two `ObjectStoreExt` imports and the formatting.

**What is NOT fixed, and is the actual issue:** nothing in CI compiles this
crate, because no consumer depends on it. The same class of upstream change
can invalidate it again tomorrow with no gate firing. The durable fix is one
of: (a) land the first real consumer — `VersionedGraph::hydrate_from`, the
piece `ISS-REMOTE-URI-CONSTRUCTORS-PREDATE-THE-HYDRATION-DOCTRINE` names — so
the crate enters `lance-graph`'s build graph; or (b) add it explicitly to the
workspace job that runs on every PR. (a) is preferable: it closes two issues
with one edge instead of adding a gate around an unused artifact.
## ISS-CAUSAL-EDGE-CARRIES-SEVEN-PRE-EXISTING-CLIPPY-FINDINGS (2026-08-22) — OPEN

**Fruit:** Low-hanging
**Status:** RESOLVED 2026-10-26. Re-measured at `fff7fd166`: six findings remained (identical-if `edge.rs:120`, too-many-arguments on `pack`/`pack_v2`, collapsible-if ×2, module_inception), plus one in `tests/ce64_isa_contract.rs:229` (precedence) that surfaced once the lib compiled. All fixed with no behaviour change; tests 165 (default) / 66 (v1) unchanged. Clippy `-D warnings` is now gated in `rust-test.yml` on both feature sets.

`crates/causal-edge` is workspace-EXCLUDED but a path-dep of `lance-graph`,
`lance-graph-planner`, `cognitive-shader-driver` and `sigma-tier-router`, so
its LIB compiles inside gated builds while its TESTS ran nowhere but on a
developer machine. #981 landed a `#[test]` there and #982 lands two
falsifiers there; none of them could ever have gone red in CI.

**Fixed in the same PR that files this:** a `cargo test --manifest-path
crates/causal-edge/Cargo.toml` step in `rust-test.yml` (75 green, measured on
the pinned 1.97.1) and a `cargo fmt … -- --check` step in `style.yml` (clean
today).

**Deliberately NOT gated: clippy.** `cargo clippy --manifest-path
crates/causal-edge/Cargo.toml --all-targets -- -D warnings` returns **7
errors**, all pre-existing and none in the file #982 touches:

```
src/edge.rs:118, :120, :200, :685, :743, :748, :835
src/tables.rs:37
src/v2_layout_tests.rs:20
```

(identical-if-blocks ×1, too-many-arguments ×2, wildcard-covers-any ×1,
collapsible-if ×2, doc-list-item-without-indentation ×1)

Gating them in this PR would fail it for defects it did not introduce. They
need their own pass. Until then this crate has a test gate and a format gate
but no lint gate, and that asymmetry is deliberate and recorded here rather
than left to be rediscovered.

Context: `EPIPHANIES.md`
`E-THE-GATE-IS-A-HAND-MAINTAINED-ALLOWLIST-NOT-THE-WORKSPACE-1` — no workflow
runs `--workspace`, so every gate is a hand-maintained allowlist; nine
workspace members plus this excluded crate were reached by nothing.


## ISS-HYDRATE-ENV-READER-IS-A-SECOND-COPY-OF-DEV-S3-ENV (2026-08-17) — OPEN, deliberate-with-a-named-exit

`crates/lance-graph-hydrate/src/env.rs` reproduces
`crates/lance-graph/src/dev_s3_env.rs` near byte-for-byte (same quote-strip
chain, same five option inserts in the same order, same `aws_endpoint ←
AWS_ENDPOINT_URL` line). **This re-creates the exact drift risk `dev_s3_env`
was minted to close** — a CodeRabbit finding on PR #907: *"One shared helper
removes the drift risk between the write path and the verification path."* —
one crate boundary out.

**Why it was accepted rather than fixed** (5+3 council C1, PR #958): the
obvious fix — `lance-graph-hydrate` depends on `lance-graph` and calls
`dev_s3_env` — drags datafusion/arrow/the whole spine into a ~1100-LOC
primitive crate, which is the wrong dependency direction for a leaf.

**The exit, in the right direction:** `lance-graph` re-exports FROM
`lance-graph-hydrate` (spine depends on its own primitive), deleting
`dev_s3_env`'s body rather than this crate's. Not done in #958 because it
edits a shipped module with its own consumers (`soa_to_lance.rs`,
`hydration_probe.rs`, `tests/soa_verbatim.rs`) — a separate, reviewable change.

**Until then:** a change to quote-stripping or the option-map shape in EITHER
file must be mirrored by hand. Both module docs say so; neither can enforce
it, and nothing fails when they diverge. That is the live risk this entry
exists to keep visible.

## ISS-HYDRATE-DIR-AND-FILE-DUPLICATE-THEIR-STAGING-BODIES (2026-08-17) — RESOLVED (follow-up PR)

`copy::hydrate_dir` and `file::hydrate_file` carry near-identical
staging → fetch → verify → publish-by-rename bodies. PR #958 unified only the
**nonce** (`staging::staging_suffix`, closing a real within-process collision)
and deliberately stopped there.

**What survives** (5+3 council, savant 5's F6 + dilution-collapse-sentinel's
P1 on C5 — this entry is that P1's requested durable pointer): the *audit
surface* is still doubled. Each function has its own TOCTOU window, its own
cleanup ladder, and its own rename-race remap, so a future correction to any
of the three must be made twice or silently drift. The two already behave
DIFFERENTLY under the same race by necessity — dir-onto-dir rename fails
ENOTEMPTY, file-onto-file rename silently clobbers — which is exactly the kind
of asymmetry a shared primitive would force an author to confront once instead
of rediscovering per-function.

**Deliberately not merged in #958:** a `hydrate_aside_then_publish(staging_write_fn,
publish_path)` seam is a refactor of two freshly-landed functions with zero
consumers; the council judged the uniqueness fix worth landing immediately and
the merge worth doing deliberately, not as diff-noise inside a hardening PR.
Cheap to do now precisely BECAUSE consumers are still zero — that window closes
the moment q2 or OGAR wires this in.

> **⊘ RESOLVED (follow-up PR, `crates/lance-graph-hydrate/src/publish.rs`).**
> Landed while the zero-consumer window was still open, per this entry's own
> reasoning. Extracted `publish::publish_by_rename` — the PUBLISH half only
> (pre-rename re-check, rename, cleanup-on-error, rename-race remap); the
> FETCH half (list+get many objects vs stream+hash one object) stayed
> per-caller, genuinely different in shape. `copy::hydrate_dir` and
> `file::hydrate_file` now route ALL staging removal (not only the publish
> tail — the fetch-error and empty/checksum-reject paths too) through the
> same `publish::remove_staging`, so the "cleanup ladder" half of this
> entry's finding is closed as completely as the "rename-race remap" half.
>
> **The asymmetry this entry named (dir fails loudly ENOTEMPTY; file
> silently clobbers) is preserved, not flattened** — `publish_by_rename`
> now runs BOTH defenses (a pre-rename re-check AND a post-rename remap) for
> BOTH callers, which is strictly a narrowing of each window, never a
> weakening: the pre-check was file's real defense (its danger case never
> manifests as a rename error to remap) and is now also narrowing dir's
> window further; the post-rename remap was dir's real defense and is inert
> defense-in-depth for file. See `publish.rs`'s own module doc for the
> full reasoning, so it isn't restated in a second place — which was the
> point.
>
> Four new falsifiers in `publish.rs` prove the merge, including two that
> could not be written before this seam existed (the pre-check narrowing
> `hydrate_dir`'s window is a NEW guarantee, not merely a refactor of an old
> one): `publish_by_rename_directory_race_is_reported_as_already_published_
> and_cleans_up` and its file-kind twin construct the exact race (a
> competing publisher already occupies the destination when this caller
> reaches its own publish attempt) and assert BOTH that the loser is
> reported `AlreadyPublished` (not a raw I/O error) AND that the winner's
> content survives untouched — a two-sided proof, not just "it doesn't
> crash". All 4 pre-existing `hydrate_dir`/`hydrate_file` tests pass
> unchanged (the merge is behavior-preserving at every previously-tested
> path); `lib.rs`'s own "does NOT merge" deferral paragraph is replaced with
> a "follow-up landed" pointer to this entry, so a future reader of the
> crate doc sees the resolution without needing to cross-reference here
> first.

## ISS-HYDRATE-NAME-COLLIDES-WITH-TWO-EXISTING-WORKSPACE-MEANINGS (2026-08-17) — OPEN, cosmetic, no-correctness-impact

Two names in `lance-graph-hydrate` already mean something else in this
workspace: `is_dirty` (vs `lance-graph-cognitive`'s `ContainerCache` per-slot
dirty **bitmap**) and "hydrate" itself (vs `lance_graph::graph::hydrate::
hydrate_bgz7`, which runs the OPPOSITE direction — local weights → LanceDB
ingest, not remote → local).

Module-qualified paths disambiguate for the compiler, and `lib.rs` now carries
a "Naming, disambiguated" section so a workspace-wide grep lands correctly.
**What that does not fix** (dilution-collapse-sentinel P2 on C14, recorded
rather than argued away): the concern was human/session confusion, and
"the compiler can tell them apart" answers a narrower question than the one
raised. Optional future fix: rename `graph/hydrate.rs` to name its actual
direction (`ingest_bgz7` / `graph::ingest`). Filed so the collision is a known
state rather than a discovery.

## ISS-HELIX-GOLDEN-STEP-LABEL (2026-08-12) — OPEN, misleading-but-not-wrong-code

`crates/helix/KNOWLEDGE.md:320` labels the `(i·11)%17` walk **"golden-step"**
(rationale: `17/φ = 10.51 → 11`). The label's THEORY is measured wrong twice
over (`E-THE-GOLDEN-STEP-IS-THE-WRONG-STEP-AT-SMALL-Q-1`): (a) stride 4 has
strictly better prefix star-discrepancy than 11 at m=9/13 (0.1111/0.0769 vs
0.1503/0.0905); (b) at q=17 the correct frame is TEMPERAMENT (coprime closure
+ distributed comma — operator framing: not a genuine golden step, yet it
does not collapse), not φ-approximation, so *"golden"* names the wrong mechanism
entirely. **The code is fine** — `CurveRuler` uses stride 4; only the doc
label misleads, and a future session choosing a stride BY that rationale
would pick 11 (the measurably worse one). Fix when helix is next touched:
rename the label (e.g. "tempered-step" / "coprime walk") + one line citing
the epiphany. Not urgent; filed so the rationale cannot silently recruit.

## ISS-D-IGN-B-REAL-CORPUS-PATH-IS-UNVERIFIED (2026-08-06) — OPEN, SURFACED BY THE CORPUS FIX

`crates/lance-graph-supervisor/tests/d_ign_b_lenses.rs` takes one of two corpus
paths: `$BLW_KJV_TSV` (or `/tmp/kjv_verses.tsv`) if present, else the deterministic
synthetic fallback. **Only the synthetic path has ever been executed here.** The
TSV is absent from this environment and from CI, so the real-corpus branch of
`load_or_synthesize_corpus` is, today, dead code that has never run.

**Why that is not merely a coverage note.** The fix in
`E-D-IGN-B-CORPUS-PRODUCED-NOTHING-TO-READ-1` reshaped the synthetic corpus so
every 48-verse owner slice yields all four lens arms non-empty — which is what
**L3** demands (`empty < total` for each of z=1..4). The file's own module doc
records the opposite measurement for the real corpus: Hegel *"is measured (not
assumed) constant-false on this corpus shape (§12.3a″)"*, and Nietzsche is computed
from Hegel (`stance.rs:483-496`) so it degrades with it. If that measurement still
holds slice-for-slice, **setting `BLW_KJV_TSV` could make L3 fail for z=1 and z=2**
— not because anything is broken, but because the two corpora exercise the arms
differently and only one of them has been checked against the L-suite.

**So the two corpora are NOT interchangeable, and that is stated rather than
papered over.** Kant and Wittgenstein: both corpora feed them (any emission feeds
Wittgenstein; the KJV's `saw that` / `knew that` constructions feed Kant, and the
synthetic corpus plants `they knew that they were X` deliberately). Hegel and
Nietzsche: the synthetic corpus plants a reversal in **every** window by
construction; in the KJV reversals are **rare and localized** (the probe fixture's
whole point is that Genesis 2:17 / 3:4 / 3:6 carry them and the surrounding text
does not), so most 48-verse windows would carry none.

**Deliberately NOT done in this PR.** Obtaining, vendoring or generating a real
corpus is out of scope for a CI-failure fix, and guessing at its slice-by-slice
behaviour would be exactly the paraphrase-instead-of-measurement move the
falsifiability rule rejects. **The honest status is: the real-corpus path is
unverified, and this entry exists so the next session that sets `BLW_KJV_TSV` reads
this before concluding it broke something.** Closing it means running the L-suite
against a real corpus and recording the per-arm measurements — at which point the
module doc's §12.3a″ risk note can be re-confirmed or corrected with evidence.

**Not a defect in the fix.** The synthetic path is the one CI runs, it is green,
and its assertions were verified falsifiable in both directions. This is a gap in
what has been *measured*, recorded as such.

## ISS-IDENTITY-CODEBOOK-ORDINAL-STABILITY (2026-08-06) — OPEN, PARTIALLY MITIGATED, RAISED BY REVIEW

`IdentityCodebook` derives each ordinal from a **sorted position**, so the ordinal
of a key depends on the whole key set. Growing a book by a key that sorts early
renumbers every ordinal at or after it, and because `IdentityQuad` is a
**persisted** payload, facets baked against the old book then explain as a
neighbouring key. `verify_bijective()` cannot see this: it is a *within-book*
property and both revisions pass it. Found by review on PR #902 (both reviewers,
independently); reproduced by
`growing_a_codebook_with_an_early_key_renumbers_the_existing_ones`.

**Mitigated, not closed.** `IdentityCodebook::digest()` shipped as the stability
witness — deterministic FNV-1a over the ordered key list, length-delimited per key.
A bake records it beside the rows it wrote; a later read compares and refuses a
shifted book. Fire/silence tested, and the length prefix was mutation-tested.

**What remains open, stated so it is not read as done:**

1. **The digest is a witness, not an enforcement.** Nothing in the contract obliges
   a caller to record or compare it. Whether `QuadJoin` should *carry* the expected
   digest and refuse a mismatched book — making the check structural rather than
   advisory — is a design question, not a bug fix, and it changes a shipped public
   signature, so it is not taken unilaterally.
2. **No append-preserving growth exists, deliberately.** A book that preserved
   assignments would not be sorted and `ordinal()`'s `binary_search` would be
   unsound. Growing a book is a **rebake**. If append-preserving growth is ever
   wanted, it needs its own index structure — a separate design, not a flag.
3. **Interacts with the federation amendment below.** Under federation the
   criterion is cross-bake: the same external key must resolve to the same ordinal
   in *every* bake carrying that space. A digest comparison is the natural
   mechanism for that check too, but the cross-codebook agreement test is still
   unbuilt (see `ISS-IDENTITY-QUAD-WIDE-CARVING-HOME` § Amendment).

## ISS-IDENTITY-QUAD-WIDE-CARVING-HOME (2026-08-06) — RESOLVED 2026-08-17, operator ruled option 1

`lance_graph_contract::identity_quad` (branch `claude/vocab-tenant-bake`) reads and
writes its 96-bit payload through `legacy_outliers::LegacyOutlier::WideTriple` —
the G2 `4 x u24` contiguous carving. It does so **deliberately**, and it does not
duplicate the bit math. But `le-contract.md` §3a is explicit that `legacy_outliers`
is the **V1-migration waiting room**, that the carvings there are strongly
discouraged, and that *"new classes MUST NOT be born into G1-G3; the waiting room is
not a destination."*

**This tenant is new and intended to be permanent.** So it is either a legitimate
exception the §3a text already anticipates, or the §3a text needs a sanctioned
non-legacy home for this shape. Not resolvable in a consumer-facing PR; recorded
here for the ruling.

**The evidence for "legitimate exception":** §3a's discouragement is *conditional*
and names its two conditions, and neither holds.

1. *god-object-related* — no. The carving is four fixed slots of ONE kind (an
   identifier ordinal). It does not grow with the class's concerns. A fifth
   identifier space is a second facet, never a wider field.
2. *lacking proper bucket rollover* — no. Each slot's capacity is the size of its
   own codebook, and `IdentityCodebook` **refuses** to exceed it
   (`CodebookError::TooLarge`) rather than saturating silently. The
   refuse-don't-widen signal is the same one `codebook::Codebook` gives at its own
   256-entry scale.

§3a also names *"the exit"* — migrate to L4 `6x(8:8)` palette256². **That exit is not
available here, and the reason is the point:** L4 is a cosine/similarity
replacement, and this tenant's values are exact identities. Similarity is
lossy by design; this carving's acceptance criterion is bijectivity. There is no
version of "migrate to palette256" that preserves `key -> ordinal -> key`.

**The honest cost, stated so a ruling can price it:** a `u24` slot has no byte axis.
It is not shift-addressable, `group_of` does not apply, and `CascadeShape` (correctly)
refuses to bless it. Everything §3a says a wide carving gives up, this carving does
give up. The claim is only that the trade is correct *for identities*, not that it
is free.

**Three options, none taken here:**

1. Ratify the exception — amend `le-contract.md` §3a so an identity-bearing wide
   carving is a named, sanctioned case rather than a waiting-room resident, and
   leave the code where it is.
2. Mint a new sanctioned layout (an L9-class entry: *contiguous identity quad*),
   move the read/write primitives out of `legacy_outliers` into their own module,
   and leave `legacy_outliers` purely for migration residue.
3. Reject the carving — which requires naming what an exact 24-bit identity should
   be stored as instead, given that the axis-grouped shapes destroy invertibility
   and L4 is lossy.

Until ruled: the module carries the tension in its own doc comment (it does not
claim sanction it does not have), and `LegacyOutlier::WideTriple` gains no new
semantics from this use.

### Amendment 2026-08-06 — the tenant is ONE INSTANCE OF A FEDERATION, and that adds a requirement the module does not currently meet

An operator ruling reframes what this tenant is. There is **not one bake**: several
domain bakes coexist, each with its own classid space, its own ClassView, and its
own quadruple of identifier spaces appropriate to that domain. **The quadruple
varies by class by design** — not as permitted flexibility, but because each bake
serves a different domain. What must NOT vary is the join mechanism, which is
exactly two things: **one shared identity slot present in every quadruple**, and
the **relation edges that cross bakes**.

**The requirement this creates, and which the shipped module does NOT meet.** If
one slot is the cross-bake join key, its **position must be fixed and identical in
every bake**, while the other three stay ClassView-determined. `IdentityQuad`
currently treats all four slots as symmetric: `slot(i)` is positional, and nothing
in the type distinguishes an invariant slot from a domain-specific one. So the
contract **permits** a fixed join-key position; it does not **guarantee** one, and
a consumer that puts its join key at a different index in a different bake gets no
error.

That is not a cosmetic gap. A join key whose position varies by class is a join
key you must *look up before you can use*, which defeats "the position is the
type" precisely where the property is most load-bearing — the one read that
crosses a bake boundary.

**Candidate fix, deliberately not implemented pending the ruling above:** pin the
join key to slot 0 as a contract-level invariant (`JOIN_KEY_SLOT: usize = 0`) with
a constructor that names it, so a bake cannot silently place it elsewhere. This
interacts with the carving-home question — if the carving is promoted out of
`legacy_outliers` into a sanctioned layout (option 2), the invariant slot belongs
in that layout's definition rather than bolted onto a general-purpose quad.

**Bijectivity becomes a CROSS-bake property too.** The shipped
`verify_bijective()` proves `key → ordinal → key` within one codebook. Under
federation the criterion is strictly stronger: the same external key must resolve
to the same ordinal **in every bake that carries that space**, or two bakes
disagree about which concept they are talking about while each remains internally
consistent. **No test covers this**, in this crate or its consumer — a
cross-codebook agreement check is unbuilt and is the natural companion to a pinned
join-key slot.

**One reading in the ruling does NOT hold against the canon, and is recorded here
so it is not built on.** The proposal that the `EdgeBlock`'s split maps onto the
federation — in-family = within a bake, out-of-family = across bakes — does not
survive checking `canonical_node.rs`:

- `in_family: [u8; 12]` is documented **"12 local adjacency slots (basin-local)"**
  and `out_family: [u8; 4]` **"4 inherited adapter slots (out-of-family
  interfaces)"** (`canonical_node.rs:646-649`). **Family is a tier *below* classid**,
  so one classid space (one bake) contains many families. "Out-of-family"
  therefore means *out-of-basin* — which includes other basins **inside the same
  bake** — not "out-of-bake".
- Every slot is **one byte**, i.e. a basin-local reference capped at 256 targets,
  never a global pointer (the rail-cap rule). A one-byte slot **cannot** address a
  node in another bake, whose classid differs entirely; global reach is classid +
  cascade prefix, by construction.

So "4 out-of-family slots is a hard budget on how many domains a node can reach
directly" **does not follow**. The budget is four out-of-basin adapter refs, and
cross-bake reach is not expressible in them at any count. The consequence is
architectural and worth stating: **cross-bake relations must be carried as edge
ROWS with full `(classid, identity)` on both endpoints**, not in the 16-byte
`EdgeBlock`. (The consumer's existing cross-namespace edge lane already has
exactly that shape, which is corroboration rather than a new design.)

**What this raises in priority:** the relation lane stops being an accessory to one
bake and becomes the **federation fabric**. An untyped relation there is not a lost
label — it is a **broken join between bakes**. That makes the edge-side pre-bake
type-resolution stage (recorded in the consumer as the unbuilt half of its own
pipeline) a federation-level dependency, and it makes the still-unmeasured coverage
question about published relation typings matter *more*, not less: those
cross-namespace relations are precisely the inter-bake edges. That coverage has
**not been measured** — see the consumer-side assessment; nothing about it should
be quoted as fact.

### RESOLVED 2026-08-17 — operator ruling, option 1 (ratify in place)

The operator ruled directly on the three options this entry named: *"the 4x24
layout was already sanctioned and added as canonical in lance-graph, look for
quad 4x24"* — i.e. **option 1**. `LegacyOutlier::WideTriple` (G2) is now the
**permanent, sanctioned home** for `IdentityQuad`, not a waiting-room resident
pending promotion. Option 2 (mint an L9-class layout and migrate the
primitives out of `legacy_outliers`) was explicitly NOT taken — the code stays
exactly where it is. `identity_quad.rs`'s module doc and `le-contract.md` §3a
were updated in the same PR to record the ratification and name it as a
single, non-precedential exception to §3a's general discouragement. The
Amendment above's federation requirement (a pinned join-key slot) is
unaffected by this resolution — it now resolves *within* `identity_quad`
rather than in a new layout module, since option 2 was not taken.

## ISS-REMOTE-URI-CONSTRUCTORS-PREDATE-THE-HYDRATION-DOCTRINE (2026-08-06) — OPEN, SURFACED BY REVIEW ON PR #901

`crates/lance-graph/src/graph/versioned.rs` ships `VersionedGraph::{s3, azure, gcs}`.
Each stores a network URI as `base_path`, and the read methods pass it straight to
the dataset open — so a caller using them opens the object store **as the runtime
store**, which is exactly the pattern `.claude/knowledge/s3-hydration-lifecycle.md`
§2/§6 argues against. The constructors are public and tested; the tests explicitly
preserve the remote paths.

**Review on PR #901 was right that the first draft of §6 stated its rule
categorically** and thereby declared those flows architecturally invalid while
offering no replacement. That has been scoped (§6a: the rule binds the hot
zero-copy substrate, not occasional non-hot access), which resolves the
*documentation* defect. It does not resolve the underlying gap.

**The gap:** there is no hydrating counterpart. A caller who *does* have a
zero-copy story and *does* hold a remote URI has nowhere to go except hand-rolling
the fetch. Something of the shape `hydrate_from(remote) -> VersionedGraph` (local
path, published per the plan's §5a rename boundary) is the missing piece.

**Deliberately NOT done in PR #901**, which is documentation-only: adding it is a
new public API on a shipped type, and the eviction plan it would share machinery
with is still a PROPOSAL with an unclosed verification gate (plan §4). Building
the hydration API before that gate closes risks shipping a surface shaped by an
assumption that has not been checked.

**Not a deprecation.** Nothing here proposes removing the constructors, and they
remain correct for occasional non-hot access. The instruction until the gap closes
is in §6a: **choose by read shape, not by constructor availability.**

> **⊘ ADDRESSED (2026-08-17, branch `claude/q2-osm-map-reencoding-56p5e2`) — `crates/lance-graph-hydrate`
> ships `hydrate_dir`/`hydrate_file`.** The missing counterpart named above now
> exists as a generic crate (not scoped to `VersionedGraph` specifically — a
> deliberate widening, since the same gap existed for any consumer, not just
> that one type). See `.claude/board/LATEST_STATE.md`'s 2026-08-17 entry for
> the full inventory. **Not yet wired INTO `VersionedGraph::{s3,azure,gcs}`
> itself** — this PR ships the mechanism the constructors could call, not a
> `hydrate_from(remote) -> VersionedGraph` convenience wrapper; that wiring is
> a natural, still-open follow-up now that the primitive exists. Also
> **unverified by a local build in the authoring session** (container disk
> exhaustion — see the LATEST_STATE entry's honest verification-status note);
> real verification runs on this repo's CI. Regrading this entry in place per
> the append-only rule, not closing it, until both the CI-green confirmation
> and the `VersionedGraph` wiring land.

## ISS-CODEC-RESEARCH-MDCT-ASSERT (2026-08-05) — OPEN, PRE-EXISTING, DISCOVERED NOT CAUSED

**The observation.** `cargo +1.97.1 test --manifest-path
crates/lance-graph-codec-research/Cargo.toml --lib` fails **9 of 65** tests. Every
one of the nine panics at the same line —
`transform.rs:46 assert_eq!(input.len(), n * 2, "MDCT input must be 2N samples")` —
reached through `perframe::encode_perframe`, `metrics::compare_all_strategies`, or
`hybrid::encode_hybrid`. Failing: `hybrid::tests::{test_hybrid_bitrate_breakdown,
test_hybrid_encode_basic, test_hybrid_scent_stream_valid}`,
`metrics::tests::{test_compare_noise, test_compare_sine,
test_hypothesis_tonal_vs_noise}`, `perframe::tests::{test_encode_silence,
test_encode_sine_wave}`, `transform::tests::test_band_energy_roundtrip`.

**Why it is not a regression from the 1.97 clippy sweep.** The sweep's eight-file
diff was stashed and the suite re-run at HEAD: **identical 56 passed / 9 failed,
identical test names.** The sweep is exonerated by measurement, not by argument.
The commit landing those lint fixes says so and links here.

**The arithmetic, which is the whole diagnosis.** `mdct` binds `n2 =
output.len()` (commented "N/2"), `n = n2 * 2`, then requires `input.len() == n * 2`
— i.e. **4× the coefficient count**. Every one of the four call sites passes
`2 * SAMPLES_PER_FRAME` samples for `SAMPLES_PER_FRAME` coefficients, which is the
2N→N contract the doc-comment and the assert message both state. So the assert as
written can never be satisfied by any caller in the crate, and the internal
indexing (`idx0 = (n4 + k) % (n * 2)`) is consistent with the 4N reading, not with
the callers. Either the naming is off by one factor of two throughout the function
or the fold is wrong — **do not "fix" this by relaxing the assert**; that would
silently index a 2N buffer with 4N arithmetic.

**Why nobody noticed.** `lance-graph-codec-research` is workspace-EXCLUDED, so no
`-p` run reaches it, and `.github/workflows/style.yml` gates it at **neither** the
mandatory nor the advisory tier. A crate that no gate runs is a crate whose red is
invisible. That absence of coverage is the second-order finding here.

**Resolution shape.** Decide the intended transform size convention first (read
`imdct`, which asserts nothing, and `test_band_energy_roundtrip`'s expectation),
then correct `mdct` to match and re-anchor. Owner: unassigned. Not a blocker for
the 1.97/lance-9 arc.

## ISS-MARM-T1-4X-A0-GAP (2026-08-05) — OPEN, MEASUREMENT DEFECT NOT A RESULT

**The observation.** The M-arm's temporal-reconstruction baseline (T1) reads
**320–340 ms** over 1,048,576 rows. Stage A0 measured the same nominal row count
at **78–86 ms**. That is a ~4× gap between two runs of the same harness on the
same host, and it is unexplained.

**What it blocks and what it does NOT block.** The M-arm's
natural-vs-Morton comparison is INTERNALLY valid (same run, same harness, same
row count, digest identity `68128e3662df105c` on both pipelines) and stands. What
is void is the **cross-run** comparison: the ordered-chunk fast-path number
(350.9 ms) **must not** be held against A0's 78–86 ms until this is explained.
`measure-64k-axes-v3.md` carries the same caveat inline.

**Named suspects, none confirmed.** (a) the M-arm materialises `BenchRow`
INSIDE the timed region; (b) the `stream_position` relabeling the harness needs
because `freeze` always sorts by that field; (c) a third phenomenon neither of
those covers.

**Resolution shape.** Instrument the T1 region to separate materialisation from
reconstruction, then re-run both arms in one process. Until then the two T1s are
not commensurable and neither number may be quoted against the other.

## ISS-MAILBOXSOA-ROW-COST-VS-512B-CANON (2026-08-04) — OPEN, QUESTION NOT CONCLUSION

**The observation, arithmetic only.** The canonical node row is
`NODE_ROW_STRIDE = 512` bytes — `key(16) | edges(16) | value(480)` — and it is
const-asserted: `const _: () = assert!(core::mem::size_of::<NodeRow>() == 512);`
(`crates/lance-graph-contract/src/canonical_node.rs`, at that assert and again
at the `NODE_ROW_STRIDE` one beside it — cited by symbol, not by line: the
line coordinate decayed once the file grew above it, and the citation-decay
gate's own remedy is *"do NOT correct the number… replace the line number
with a stable anchor"*).

`MailboxSoA<N>` (`crates/cognitive-shader-driver/src/mailbox_soa.rs:58`)
allocates `content` + `topic` + `angle` as `3 × N × WORDS_PER_FP(256) × 8 B`
= **6,144 B/row** (ibid.:322-324), on top of ~82 B/row of fixed-size columns.
That is **12× the canonical 512-byte row** for the identity planes alone.

The type's own comment calls this deliberate — *"the content/topic/angle Hamming
identity planes stay HOT in the mailbox (~6 KB/thought; OQ-1 RESOLVED §2.7 —
NOT reduced to a tiny ref)"* (ibid.:136-141).

**The question, which is NOT answered here.** Is the 6 KB/row a deliberate hot
working set layered *above* the 512 B canonical row (i.e. the canon describes
the persisted/addressed row and `MailboxSoA` is a resident cache of a different
shape), or is it a divergence from the canon that the const-assert does not
reach because `MailboxSoA` is not a `NodeRow`?

**Why this is logged as a question and not a finding.** This axis was reasoned
about wrongly three times in one session: the 6,144 B/row figure was taken for
the corpus cost, which produced a 384 MiB "constraint" that does not exist (the
real bake is 65,536 × 512 B = **32 MiB**), which then motivated a tiling that was
itself a category error (`E-AN-OWNER-IS-A-TENANT-NOT-A-SHARD-1`). Given that
record, asserting a fourth conclusion here would be the same failure again.
**Whoever picks this up: establish which of the two readings is intended before
changing anything.**

**Blast radius if it is a divergence:** any sizing estimate that reasons from
`MailboxSoA` to corpus footprint; any doc quoting "~6 KB/thought" as the node
cost; and the V3 `COMPONENT-MAP` claim that `NodeGuid/EdgeBlock/NodeRow`
16|16|480 is *REUSE — CANON, const-asserted*.

## ISS-DOMINO-WRITES-ENERGY-OUTSIDE-ITS-OWN-SCHEMA (2026-07-29) — OPEN, FOUND WHILE CLOSING T5

Surfaced while landing T5 (the `nan_projection.rs` schema gate, see
`.claude/board/exec-runs/t5-closure-nan-projection-schema-gate.md`). Not fixed
here — it is a design decision, not a mechanical follow-up.

`crates/symbiont/src/domino.rs`'s POC builds every board via `NodeGuid::local(idx)`
(classid 0). `set_energy`/`energy_of`/`read_lanes`/`write_lanes` all write/read the
`Fingerprint` and `Energy` tenants at their fixed reserved offsets, unconditionally
— no `schema.has()` gate, same pattern T5 just fixed in the sweep surface.

**Why this isn't biting today:** `ReadMode::DEFAULT` (what classid 0 resolves to)
is currently a **documented TEMPORARY 2026-06-15 POC pin** to `ValueSchema::Full`
(every tenant materialised), scheduled to flip back to `ValueSchema::Bootstrap`
(zero tenants) "when the POC ends" — see the doc comment on `ReadMode::DEFAULT`
in `canonical_node.rs`. While that pin holds, domino.rs's Bootstrap-classid rows
resolve to `Full`, which DOES include `Fingerprint` + `Energy`, so its writes are
schema-legal by accident of the temporary default, not by design.

**What breaks on the flip:** the instant `ReadMode::DEFAULT` reverts to
`Bootstrap` (`FieldMask::EMPTY`), domino.rs's own writer becomes the same
violation T5 just closed on the reader side — writing real data into a byte range
its own row's declared schema says isn't part of its content. The now-gated
`project_energy_nonfinite` sweep domino.rs calls would then report EVERY row as
`skipped` (schema says no Energy present), turning `assert!(report.is_clean(), ...)`
**vacuously true** — the exact anti-pattern `E-VACUOUS-ASSERTION-IS-THE-HOUSE-STYLE-1`
warns against, and silent: the assertion would keep passing, just for the wrong
reason, with zero rows actually checked.

**Two live options, not decided here:**
1. Mint domino.rs a proper classid into the shared `classid_read_mode` registry
   (e.g. resolving to `ValueSchema::Cognitive`, which already covers exactly
   `Fingerprint` + `Energy` among its tenants — see `ReadMode::OSINT`'s schema).
   Correct per-doctrine, but touches the SAME registry OGAR mints into — heavier
   than "a very basic POC to prove the SoA orchestration" (the file's own framing)
   seems to warrant.
2. Document domino.rs's tenant use as a deliberate raw-byte-region borrow OUTSIDE
   the schema system (it never goes through `SoaEnvelope` for external/shared
   consumption today) and keep it calling an explicitly UNCHECKED sweep variant
   rather than the schema-gated `project_energy_nonfinite` — i.e., add a second,
   clearly-named function (`project_energy_nonfinite_unchecked`?) so callers who
   are knowingly outside the schema system don't get silently zeroed out by a
   gate meant for schema-respecting callers.

Not resolved because it's an architecture call (which of the two, or a third
option) that the T5 scope didn't license me to make unilaterally. Flagging so the
POC-default flip (whenever it lands) doesn't silently turn domino.rs's own
correctness assertion into theater.

> **⊘ ADDENDUM (codex review on PR #873, 2026-07-30) — a sibling instance,
> not a second issue.** `crates/symbiont/src/bridge.rs` has the identical root
> cause: `board()` mints via `NodeGuid::local(idx)` (classid 0), and
> `set_energy`/`energy` read/write the `Energy` tenant at its fixed offset with
> no `schema.has()` gate. Codex's distinction from the domino.rs case: **bridge.rs
> never calls `project_energy_nonfinite`/`energy_all_finite` at all** — its own
> tests (`each_bus_is_one_soa_node_with_finite_energy_tenant`,
> `scale_to_16k_boards_is_8_mib_zero_copy`) check finiteness via plain
> `f32::is_finite()` on the value read straight out of `energy()`, bypassing
> `nan_projection.rs` entirely. So T5's schema gate does not touch bridge.rs's
> behaviour today, in either direction — it is neither protected by the gate
> (like a hypothetical schema-respecting caller would be) nor exposed to the
> vacuous-skip risk described above (since it never calls the gated functions).
> Its exposure is identical to domino.rs's on the SAME `ReadMode::DEFAULT` POC
> pin, just felt differently: when that pin flips to `Bootstrap`, bridge.rs's
> `set_energy`/`energy` keep writing/reading a byte range its own row's declared
> schema no longer materialises — the write-side schema-contract violation, not
> a report-vacuity one (nothing here would start silently passing; the value
> read back would just no longer mean what the row's schema claims it means).
> Tracked here rather than as a separate issue because the fix is the same
> architecture call (mint vs. explicit-unchecked) applied to a second call site —
> whichever of the two live options above gets chosen should cover both files.

## ISS-NO-PER-THREAD-TEMPORAL-PROJECTION-IS-EVER-CONSTRUCTED (2026-07-29) — OPEN, UPSTREAM OF `meta_basin`

> **⊘ RE-GRADED AND RELOCATED (Codex, #869) — my first filing mislocated this.**
> I recorded it as "P1 correctness, shipped in #868". Both halves were wrong:
>
> - **`WitnessLens` is not the defect.** It borrows a caller-supplied
>   `&[NodeRow]` and indexes it. Hand it an as-of projection and it reads that
>   projection **correctly**. The type is agnostic to which version its rows came
>   from — that is a property, not a bug.
> - **#868 did not introduce it.** The gathered `(stream_position, facet)` API it
>   replaced had **no version parameter either**. The migration changed nothing
>   about temporal behaviour in either direction.
>
> The real gap is a **capability that has never existed anywhere**: nothing
> upstream ever *constructs* a per-thread as-of projection to hand down. Filing
> it against `meta_basin` would have aimed the fix — and its regression test — at
> the wrong component, which is worse than not filing it, because a green test on
> the wrong layer reads as coverage.
>
> **Severity: an unbuilt capability, not a regression.** Nothing that works today
> stops working. It bounds what the substrate can express: while every thread is
> handed the same rows, "corpus-as-of" is inexpressible regardless of how
> `meta_basin` is written.

**The defect (Codex, #868, verified against the code).** `WitnessLens::at(pos)`
always reads the **current snapshot**. `visible(pos)` can only *include or
exclude* an address — it structurally **cannot** select the historical row
revision that `QueryReference::at(v, rung)` + `deinterlace` produce. So when the
standing wave holds threads pinned to different Lance versions:

- a thread whose row was modified after its horizon is graded from the **newer**
  register — it reads a future it should not be able to see;
- one invocation shares **one** peer domain, so quorum, trajectory and basin
  membership describe a **global snapshot**, not each thread's corpus-as-of view.

**Why no better predicate fixes it.** Include/exclude is the wrong *arity* for
the question. The row bytes are fetched from the wrong version **before** the
predicate is consulted, so no `visible` implementation can recover the right
ones. The input must carry the focal thread's **temporal projection / address
set**, not a spatial filter over the current lens.

**Scope — CORRECTED (Codex, #869). It subsumes nothing.** My first filing claimed
`GradedRow::pos`, the Θ(N·k) peer scan, and `MetaBasin::members` were all
downstream of one cause and could not be fixed separately. That was the same
flattening reflex as the rest of this arc: three things felt like one, so I made
them one.

**`TD-LENS-QUORUM-SCANS-THE-WHOLE-LENS` STAYS OPEN and is NOT superseded.** For a
plain single-version sparse window with `N` corpus rows and `k` visible,
`grade_rows` calls `quorum_mantissa_lens` once per focal and each call scans all
`N` positions — `Θ(N·k)`, measured at 4608 probes for N=512/k=8 against 64
gathered peer comparisons. **Temporal projection does not reduce that by one
probe.** The two are orthogonal: an as-of projection fixes *which rows* a thread
sees; the address list fixes *how many it touches to find its peers*. Declaring
the address-list plan superseded would have closed a measured performance
regression by rhetoric.

**Why the suite is silent.** Every fixture in `meta_basin` builds one snapshot at
one version, so the entire temporal axis is **constant across every comparison**,
including the equivalence test that feeds the *same* fixture to both sides. Third
instance today of `E-THE-EQUALITY-PASSED-WHILE-AN-AXIS-WAS-CONSTANT-1` — and this
one was found by asking a reviewer "what else is constant across my fixtures?"
rather than by the suite. **Any fix must land with a multi-version fixture**, or
the same silence repeats.

**Operator framing that produced it:** ~64k reasoning threads, each temporally
situated, reconciled through `temporal.rs`. The merged code models rows as data
swept at one instant; the substrate is threads reading their own corpus-as-of.

## 2026-07-27 — ISS-841-856-NEVER-ANSWERED-REVIEW-COMMENTS — the forensic recovery's full ledger of GitHub review/issue comments across #849–#856 that never received a reply, sorted by whether the underlying finding was fixed anyway

> Filed by the arc-841-856-postmortem recovery session. Every item below was
> verified directly against the GitHub API (`pull_request_read` /
> `get_review_comments` / `get_comments`) on 2026-07-27, and every "fixed
> forward" claim was cross-checked against the actual diffs of the PRs named,
> not assumed from a later PR's description. See
> `.claude/board/PR_ARC_INVENTORY.md` (#851–#856 entries) for the full
> per-PR context and `.claude/handovers/2026-07-27-2114-arc-841-856-postmortem.md`
> for the process analysis of why these went unanswered.

### A. #852 — 20 review threads, ZERO replies on the thread itself — content mostly fixed forward in #853, process never closed out

Every one of #852's 20 review threads (`chatgpt-codex-connector` + `coderabbitai`)
is `is_resolved: false` with `total_count: 1` (bot comment only, no author
reply) as of the API read above. Cross-checked against #853's two follow-up
commits (`92742b1`, `8e71483`):

- **Fixed forward, verified in the #853 diff** (11 of 20): `meta_basin.rs`
  ×3 (recompute-on-perturbation over the complete window; `stability_around`
  windowing off a fixed cap; the "marks budget artifacts" test-coverage gap),
  `style_strategy.rs` ×2 (eligibility-before-stride; the `cross_family_dissent`
  monoculture), `witness_fabric.rs` ×1 (an assertion that couldn't fail),
  `cam_pq_scan.rs` ×1 (same), `insight_reason_wired.rs` ×2 (schema-corruption
  visibility), `build_alignment.py` ×1 (`houses`/`prizes` mis-stemming).
- **Fixed forward, verified in the #853 diff, Python generators** (6 of 20):
  `build_rosetta_probe.py` ×2 (dead row cap, report typo), `closed_class_transfer.py`
  ×1 (hardcoded scratch path — **note:** this is a *different* defect in the
  same file than the one #853's own review later found unfixed, see §C below),
  `fetch_greek_lane.py` ×2 (`--no-fetch` silent network + hardcoded scratch
  path), `build_wordnet_rail.py` ×1 (per-POS denominator), `tier_delta.py` ×2
  (WNDB world-writable fallback, `word_b` absence asymmetry — **one of two**
  `tier_delta.py` findings from #852; a *third, unrelated* `tier_delta.py`
  defect surfaced independently in #853's own review, see §C).
- **Acknowledged but deliberately not reverted** (1 of 20): the coderabbitai
  finding that `EPIPHANIES.md` had four historical entries redacted in place
  (a private-archive path reference) — #853's board work records a trace
  entry stating the redaction stands and why, rather than reverting it. This
  is a considered decision, not an oversight, but it was never posted back
  as a reply to the originating thread.
- **Fixed forward via board reorganization** (1 of 20): the `TECH_DEBT.md`
  append-vs-prepend violation — #853 reordered the file newest-first.
- **No reply ever posted to any of the 20 threads on GitHub**, regardless of
  whether the finding was acted on. A reviewer (human or bot) opening PR
  #852 today sees 20 apparently-ignored findings, indistinguishable from a
  stonewalled review without cross-referencing #853's diff by hand — which
  is what this recovery had to do.

**Status:** content CLOSED (verified fixed or deliberately kept, 19/20);
process gap OPEN and will recur unless a merge-time check requires either a
reply or a cross-referencing commit note before a PR with open review
threads can be treated as done. See the postmortem §5 for the proposed guard.

### B. #851 — 2 review threads, both P1, both never answered, both still open

Both threads (`chatgpt-codex-connector`, posted 2026-07-26T10:31:32Z, the PR
merged at 10:34:10Z — three minutes later) dispute the central claim of
`E-CODEBOOK-LICENSE-REGIMES-ONE-ASSET-EACH-1`:

1. The German codebook's PUBLIC/BY-SA verdict drops HDT's own stated
   NC restriction — `build_de_codebook.py:247`'s generated lexicon labels
   itself "CC BY-SA / CC BY-NC-SA," an apparent direct contradiction of the
   ruling's "commercial-OK BY-SA" classification for the combined codebook.
2. The ruling treats packaging location (Release vs. repo tree) as the
   legal ShareAlike/aggregation boundary test; the reviewer argues
   adaptation-vs-collection must be determined by the relationship between
   the works, and that "keep it in a separate Release" is a project policy,
   not itself a legal boundary — a distinction future publishers could miss.

Neither critique was rebutted, revised, or acknowledged anywhere in #852
through #856. **Status: OPEN.** One inconclusive lead: `EPIPHANIES.md` (as it
stands after later, unrelated edits) lists "UD German-HDT | CC BY-SA 4.0
(annotation)" as a table row distinct from GSD, which may gesture at an
annotation-vs-underlying-text licence distinction relevant to critique 1 —
but no commit or comment anywhere in the traced range explicitly connects
that wording to this thread. Treat as UNRECONSTRUCTED, not as a fix.

### C. #853 — 3 review threads, none answered, none fixed forward (verified absent from every #854/#855/#856 diff)

1. `closed_class_transfer.py:224` (codex P1) — the evaluation only iterates
   `predicted.items()`, excluding every unaligned German token from the
   transfer method's false-negative count, while the baseline dictionary
   uses the full codebook vocabulary; whenever alignment coverage is below
   100% (which the script itself measures) the two recall/F1 denominators
   differ and the headline "transfer beats/loses to baseline" claim can be
   wrong. **Distinct from** the hardcoded-scratch-path defect in the same
   file that #852's review found and #853 itself fixed — two independent
   bugs, one paid down, one not.
2. `meta_basin.rs:466` (codex P2) — `coarse_flags` constructs each basin
   from `tail_rows` but reclusters the *complete window* and compares
   against the tail-only member set; a non-tail row sharing the basin's
   shape falsely marks the basin unstable. **Distinct from** the
   `stable_under_perturbation`/`stability_around` findings #852 raised on
   the same file, which #853 itself fixed in the same commit pass.
3. `tier_delta.py:318` (codex P2) — when both inputs resolve to the same
   non-root synset, `lca_depth_from_root` is hardcoded to `0` instead of
   using the same `synset_root_depth` computation every other path uses,
   producing an inconsistent depth for identical-synset pairs in the
   tier-delta report.

Confirmed via `git log --oneline b0b6419..62658af -- <file>` for all three
files: **zero commits touch any of them again anywhere in #854–#856.**
**Status: OPEN**, genuine unpaid technical debt.

### D. #855 — 15 review threads, all eventually answered (4 pre-merge fixed same-day; 11 post-merge closed out one PR later in #856)

Not a gap by the time the range ends, but worth recording precisely because
it is the one case in this range where a PR closed with unanswered threads
and the *next* PR explicitly, itemizedly closed every one of them (posted as
an issue comment on #855 itself, `2026-07-27T16:51:39Z`, listing all 11 by
number with CONFIRMED/rejected verdicts). This is the pattern #852 and #853
should have followed and didn't. **Status: CLOSED**, cited here as the
counter-example.

### E. #856 — 3 review threads posted around merge time, none answered, one substantive and unresolved

1. **(codex P1, substantive, unresolved)** — disputes this PR's own headline
   finding ("the Base17 ceiling is dimensional, not the fold's grouping") by
   citing a **pre-existing measurement already in the same file's history**
   (`EPIPHANIES.md` former lines 3899–3901: naive PCA-17 scored Spearman
   0.72 on raw Jina vs. the golden fold's 0.32). Argues that scoring one
   random Gaussian JL draw with L1 cannot establish that *no* trained or
   data-dependent 17-dim projection escapes the ceiling, and that closing
   the "tighter projection" payable option on this basis risks prematurely
   killing a promising line of work. **This is a live, unresolved challenge
   to a finding this ledger and `TECH_DEBT.md`'s `TD-BASE17-FOLD-CEILING-
   SINGLE-WORD` entry currently treat as settled** (`E-BASE17-CEILING-IS-
   DIMENSIONAL-AND-THE-GOLDEN-STEP-IS-A-RELABEL-1`). Recommended next step:
   re-run the probe with a PCA-fitted (not random) 17-dim projection on the
   *same* sample and readout as the golden fold, and either reconcile the
   0.72-vs-0.32 figure or explain why it doesn't transfer to this probe's
   setup. **Status: OPEN, and should gate reliance on the dimensional-
   ceiling finding until answered.**
2. **(coderabbitai, minor)** — `F32-RETIREMENT-SCOPE.md` is missing a
   required `file:line` citation. **Status: OPEN, trivial.**
3. **(coderabbitai, major, self-referential)** — the very corrections this
   PR made to the trace files (rewriting "6" to "7" call sites, "276" to
   "308" bytes, etc.) were applied by editing historical text in place
   rather than by prepending a dated correction — exactly what CLAUDE.md's
   append-only board-hygiene rule (itself extended by #853 the same week)
   forbids. **Status: OPEN** — ironic given #856 itself closed out a
   similar finding against #852 in its own PR body.

**Confidence (2026-07-27):** all six sub-sections above are sourced directly
from the GitHub review-comment API, cross-checked against `git log` for the
"fixed forward" claims. Section A's 19/20 "fixed" count is the one synthetic
judgment call in this entry — it required matching each thread's file/line
against #853's commit diffs by hand, since no thread was ever marked
resolved with a linking comment; treat individual file attributions in §A as
high-confidence but not GitHub-verified in the way §C's "confirmed absent"
claim is (that one is a mechanical `git log` fact, not a judgment).

## 2026-07-27 — ISS-CONTRACT-DISTANCE-IS-THE-FORBIDDEN-UMBRELLA + ISS-COSINE-REPLACEMENT-SOURCES-CONTRADICT — **section B RESOLVED (dissolved, §E); section A STANDS and is STRENGTHENED (§E, §G measured zero consumers); section D OPEN (typed per-metric surface unbuilt)**

> Status line updated 2026-07-27 (was: `OPEN`) so the heading matches §E/§G
> below. Sections A–G are unedited — this file is append-only and only the
> status marker is revisable. §A is NOT superseded: §E says verbatim
> *"Section A stands and is STRENGTHENED"*.

Source: ndarray `.claude/knowledge/cognitive-distance-typing.md` (operator-cited),
the binding API-design authority for distance typing.

### A. `lance_graph_contract::distance::Distance` is the anti-pattern that doc forbids

> *"No `Box<dyn Distance>` / no `enum DistanceMetric { Palette, Hamming, Base17, … }`
> / no `fn distance<T: HasMetric>(a, b) -> f32` umbrella. The type system
> distinguishes the metrics for a reason."*

`contract::distance::Distance` is exactly that: one trait, `fn distance(&self,
&Self) -> u32`, impl'd for `[u64;256]` (Hamming), `[u8;6]` (PQ byte-L1) and
`[u8;3]` (palette byte-L1) — **three different metrics under one generic API
returning one untyped scalar.** The doc requires instead: one named fn per
metric, newtyped outputs (`PaletteDistance(f32)` / `HammingDistance(u16)` /
`Base17L1(i32)`) so cross-metric arithmetic does not compile, and REQUIRED
`buckets` + `EulerGammaOffset` on every palette-256 call.

This inverts the 2026-07-27 cosine census, which was organised around migrating
call sites TOWARD that umbrella. It also explains the measured ρ = −0.0030 for
`[u8;6]` structurally: the umbrella returns a `u32` the type system cannot
distinguish from a real distance.

### B. Two in-repo sources contradict on WHAT the cosine replacement is — REPORTED, NOT RESOLVED

| source | claim |
|---|---|
| ndarray `cognitive-distance-typing.md` | **HDR popcount early-exit** *"IS the cosine replacement on the cascade — NOT a derivative or approximation of cosine"* (Level 1, ~1M → ~20K). Fisher-z is *"**NOT a distance** — a normalization applied to palette 256 OUTPUT… Calling Fisher-z on a non-correlation value is a category error."* |
| bgz-tensor `nnue_palette_cosine.rs:172` + `EPIPHANIES E-FISHERZ-CANONICAL-COSINE-REPLACEMENT-1` | `FisherZTable` is *"the certified palette256 cosine-replacement"* |

`ISS-FISHERZ-COSINE-REPLACEMENT-IS-SHIPPED-BUT-UNWIRED` (filed earlier today) took
bgz-tensor's wording as settled. That was an assumption; it is **downgraded to
CONTESTED** pending an operator ruling. Both artifacts are in-tree and current.

### C. The three-level cascade — the probes used the wrong level

| Level | metric | scale |
|---|---|---|
| 1 | HDR popcount early-exit (`&Fingerprint256` ×2 + `u16` threshold → `Option<HammingDistance>`) | ~1M → ~20K |
| 2 | Base17 L1 on `[i16; 17]` — *"don't pad to 16 or 18"* | ~20K → ~200 |
| 3 | Palette-256 table lookup + **`buckets` + `EulerGammaOffset`** | ~200 finalists |

`probe_palette256_ndarray` ran a **Level-3** pair LUT across all 4096 candidates,
skipping L1 and L2 — and its "HDR gate" passed `hamming_distance_raw` ONE BYTE
instead of two 256-bit fingerprints, which is the root cause of the
already-reported can't-fire defect. Its LUT also carried neither `buckets` nor
`EulerGammaOffset`, which the doc says *"changes the answer"*.

Also: the direct in-palette fast path (`palette256_bf16_mantissa_transform`,
one typed hop, no cascade) was never considered by any probe this session.

### D. Full-read addendum (doc verified byte-identical to pinned commit 6ff231ad)

**The doc is a binding spec AHEAD of the code.** Its cross-refs and prescribed
types are unbuilt: `src/hpc/distance.rs` does not exist (`layered_distance.rs` /
`palette_distance.rs` do); the `CLAUDE.md § "Three-Level Cascade"` section is
absent; and 5 of 7 prescribed types exist in NEITHER repo (`PaletteIdx`,
`EulerGammaOffset`, `Fingerprint256`, `BF16MantissaCtx`, ndarray-side
`PaletteDistance`). So the answer to "what part of the cosine replacement didn't
you find" is complete: **the mechanisms are shipped in pieces; the typed API
surface the doc mandates is assembled nowhere.**

**Proposed reconciliation of §B (textual, NOT ratified):** the doc scopes
popcount's claim to the SEARCH TOPOLOGY (*"IS the cosine replacement on the
cascade… substitutes for FP cosine in the search topology"* — cosine as metric,
L1), while its Fisher-z row permits exactly what `FisherZTable` does
(*"variance-stabilizing transform of correlation"* — and `FisherZTable.entries`
ARE cosines of centroid representatives, genuine correlations, so no category
error). Two senses of "replacement": popcount replaces cosine-as-METRIC;
FisherZTable replaces cosine-as-STORED-VALUE (i8 value encoding in palette
space). Different axes, no conflict — pending operator confirmation.

**The doc's own audit item, retargeted:** "audit `src/hpc/distance.rs` for a
`fn distance<T>` umbrella" names a nonexistent file; the audit belongs on
`layered_distance.rs` + `palette_distance.rs`, and — if the doc's scope extends
beyond ndarray — on `lance-graph-contract::distance`, which remains the one
LIVE umbrella in code (§A).

### E. RESOLVED-BY-RULING (operator, 2026-07-27 -- "only palette256 and ONLY [a,b]; FisherZ COULD materialize but why, if palette256 has lower entropy: it IS normalized distance")

Section B's "contradiction" **dissolves** -- and not into a "two senses"
arbitration. There is nothing to arbitrate:

- **Only palette256.** One encoding. The census's rival-encoder framing was the
  error (same shape as ClassId-vs-classid: one carrier, many projections --
  transferred from identity to value and re-committed).
- **Only [a,b].** The pair-indexed table read is THE distance operation, and
  because the codes are normalized, that read IS normalized distance. Popcount /
  Base17-L1 / pair-table are this one operation at three cascade scales, not
  three metrics competing for a slot.
- **Fisher-z: could materialize, no reason to.** It decodes palette
  relationships into z-space -- more entropy, same ordering information.
  `FisherZTable` is a materialization ARTIFACT, not the canon. This ruling was
  ALREADY RECORDED in primer section 13 hours earlier ("palette256 could be
  materialized as FisherZ but doesn't need to -- lower entropy and higher value
  when normalized; a stored Fisher-Z column would be a forbidden materialized
  alternate representation") -- and this session then found FisherZTable and
  crowned it "the certified replacement" anyway. The failure was not missing
  information; it was not applying a ruling already on file.

Status: section B CLOSED (dissolved). ISS-FISHERZ-...-UNWIRED closes as INVALID
-- there is nothing to wire; wiring it would ship the unnecessary
materialization. Section A stands and is STRENGTHENED: contract::Distance is
the forbidden umbrella, and a generic distance() over uniform u8 codes is
exactly how a wrong-level read gets applied silently (measured: [u8;6] at rho
-0.0030). Section D's spec-ahead-of-code finding stands: the typed per-metric
surface over the ONE encoding remains unbuilt.

### F. THE CANON PREDATES THE SESSION BY TWO MONTHS (ndarray board, 2026-05-26)

`ndarray/.claude/board/EPIPHANIES.md` (verified at pinned commit 6ff231ad)
already carries, dated **2026-05-26**:

- **"Palette256 + Fisher-z IS the exact cosine replacement (integer, no float)"
  — Status: VALIDATED** (operator: 10 000×10 000 splat, theta ~ 1.45-1.6
  Fisher-z ~ cos 0.90-0.92). Ranking-exact Palette256 ADC integer lookup, gated
  by a Fisher-z aperture theta; no float MAC in the O(D) kernel.
- The section-B "contradiction" resolved in five words: *"popcount IS the cosine
  replacement **by topology, not value**; Fisher-z is a palette-output
  normalization, not a cosine reconstruction."* Sections D/E re-derived this.
- **Two lanes**: SELECT = integer cascade (L1 popcount -> L2 Base17-L1 -> L3
  Palette256 ADC); uncertainty = tiny per-edge float Sigma metadata. Co-certified
  siblings (Pflug-10 certifies the CAM-PQ quantization).
- **The cam.rs gap is a RECORDED MAY DEBT**: *"cam-pq-production-wiring (cam_pq
  shipped, unrouted through CamCodecContract)"* — today's "discovery" was on the
  ledger.
- **Correction to section A**: the validated entry GROUNDS the contract Distance
  trait as part of the design (theta lives at `lance-graph-contract::distance::
  similarity_z = atanh`). The typing rule binds ndarray's per-metric fn surface;
  "contract::Distance is the forbidden umbrella" OVERSTATED. The [u8;6]-is-noise
  measurement stands; the demolition verdict is withdrawn. What remains open is
  the narrower question: whether the [u8;6] byte-L1 fallback impl should be
  removed/renamed so no caller mistakes it for the ADC path.
- **Today's failure mode is a documented epiphany**: *"Grounding-discipline
  (meta — the expensive one)"* — a prior session built float code from ChatGPT
  inspiration without grounding against the integer/palette substrate in the
  same repo, net-zero-usable. Binding fix (2026-05-26): whole-file reads only;
  L0 source/tests/standards, L1 audit (spot-check never inherit), L2
  plans/perspective-docs are NOT evidence. Sibling epiphany: ledger-first,
  code-never-unless-necessary (10^7x cheaper). This session inverted both.

**Net status of this whole issue cluster:** B/D/E were re-derivations of the
2026-05-26 validated canon. A is narrowed as above. What was genuinely new
today: the [u8;6] noise measurement (rho -0.0030), the cost measurements
(276 vs 5-9 ns/cand; 0 B per-query state; table-build vs 550 ms SLA), and the
kmeans-vs-hand-rolled codebook delta (0.8494 -> 0.9725).

### G. MEASURED: the contract `Distance` trait has ZERO production consumers (2026-07-27)

Grep of the whole workspace for `use lance_graph_contract::distance::Distance`
returns exactly ONE hit: `crates/lance-graph-planner/examples/probe_palette256_ndarray.rs:28`
— this session's own probe. `similarity_z` (where the 2026-05-26 VALIDATED entry
places the Fisher-z theta aperture) appears only in `cam.rs:226,240,432`
doc-comments, never in a call. (`helix::distance::DistanceLut` hits are a
different module.)

Consequences:
1. **Removing or renaming the `[u8;6]` byte-L1 impl breaks nothing** — no caller
   to migrate. The section-A open item is therefore free to action, and its
   noise measurement (rho -0.0030 vs exact) is the justification.
2. **The cosine census's "REPLACE #1 = migrate cam.rs onto Distance" pointed at
   an unconsumed trait.** Recorded as a second-order error of that census.
3. **The trait is SPECIFICATION-SHAPED, not load-bearing** — declared,
   in-crate-tested, unwired. Consistent with the standing May debt
   `cam-pq-production-wiring` ("cam_pq shipped, unrouted through
   `CamCodecContract`"). Neither "forbidden umbrella" (section A, already
   withdrawn as overstated) nor "the canonical dispatch consumers use"
   (this session's framing) described it correctly: it is an unwired contract
   surface awaiting that debt's resolution.

## 2026-07-27 — ISS-FISHERZ-COSINE-REPLACEMENT-IS-SHIPPED-BUT-UNWIRED — the certified replacement exists; nothing in the spine reaches it — **CLOSED-INVALID** (operator palette256-ONLY ruling, §E: `FisherZTable` is a materialization artifact; there is nothing to wire, and wiring it would ship the unnecessary materialization. Was `CONTESTED`; history retained — ISS-COSINE-REPLACEMENT-SOURCES-CONTRADICT: ndarray `cognitive-distance-typing.md` says HDR popcount IS the cosine replacement and Fisher-z is NOT a distance; this entry took bgz-tensor's "certified cosine-replacement" wording as settled — an assumption, pending operator ruling; CLOSED-INVALID 2026-07-27 -- palette256-ONLY ruling: FisherZTable is a materialization artifact, nothing to wire, see section E)

**The cosine replacement is not missing. It is shipped, certified, and named** —
and the 2026-07-27 cosine census missed it by asking "is this cosine a violation?"
instead of "is this cosine the replacement?". `fisher_z.rs` was filed LAB /
table-build; `bgz-tensor` was written off as "zero spine imports".

- **`FisherZTable`** — `bgz-tensor/src/fisher_z.rs:100`: `entries: Vec<i8>` =
  *"k×k i8 encoded cosine values (row-major)"* + `gamma: FamilyGamma`, with
  `lookup_i8(a: u8, b: u8) -> i8` / `lookup_f32(a, b)`. **This is `distance is
  [a,b]`** — the pair indexes the table. *"k=256 → 64 KB + 8 bytes. 26 groups ×
  64 KB = 1.6 MB for the entire 1.7B model."*
  `nnue_palette_cosine.rs:172` calls it *"the certified palette256
  cosine-replacement"*.
- **`FamilyGamma`** — `fisher_z.rs:28`, `BYTE_SIZE = 8`, `from_cosines()`
  (atanh over the pairwise distribution → `z_min`/`z_range`), `encode`→i8,
  `decode`→cosine, **`to_le_bytes` / `from_le_bytes`**. The gamma travels WITH
  the table.
- **`CosineGamma`** — `gamma_calibration.rs:136`: *"γ_cosine: cosine replacement
  offset (4 bytes per codebook)"*, *"redistributes u8 levels so the crowded
  center (cosine ≈ 0, where most pairs land) gets more resolution"*; stores
  measured `gamma` / `center` / `spread`.
- Board: **`E-FISHERZ-CANONICAL-COSINE-REPLACEMENT-1`** — *"helix = the analytic
  2z rung"*. Siblings: `E-FREQ-IS-COSINE-REPLACEMENT-1` (rank distance
  `|Δrank|/16`), and deepnsm `fingerprint16k.rs:10` *"replaces cosine with
  popcount — same bucket resolution"*.

**What is actually missing is WIRING, not a mechanism.** Three pieces exist and
none are connected:
1. `FisherZTable::lookup_i8(a,b)` — certified, in a workspace-EXCLUDED crate with
   no spine import;
2. `contract::distance::Distance` — canonical dispatch, **no palette impl**;
3. `impl Distance for [u8;6]` — the nearest existing thing, and it **measures as
   noise** (Spearman −0.0030, recall@10 0.0125 vs exact, probe
   `probe_palette256_ndarray`), because byte-wise L1 over centroid INDICES is not
   a metric.

**Two corrections this supersedes:** (a) the claim that the γ offset is not
stored (it is — `FamilyGamma::to_le_bytes`, 8 B, plus `CosineGamma` 4 B/codebook;
the earlier check looked at `euler_fold::FoldedFamily`, the wrong struct);
(b) `probe_palette256_ndarray`'s hand-built `Vec<u16>` k×k LUT — it
re-implements `FisherZTable` in a worse encoding, so its ρ 0.9725 measures a
hand-roll competing with the certified table, not the certified table itself.

**Shape not proposed.** Where the impl lands, whether `FisherZTable` re-homes,
and how a zero-dep contract reaches a calibrated table are decisions.

## 2026-07-27 — ISS-PALETTE256-HAS-NO-DISTANCE-IMPL — the canonical value carrier and the canonical distance dispatch both live in lance-graph-contract and are NOT connected — OPEN

Verified:
- `pub type Palette256Pair = (u8, u8)` — `awareness_facet.rs:32`, *"a palette256²
  centroid — (basin, identity)"*. `AwarenessFacet::from_rails([Palette256Pair; 6])`
  is the L4 `6×(8:8)` layout; `legacy_outliers.rs:30` calls it *"the exit — the
  real destination"*.
- `Distance::distance(&self, &Self) -> u32` — `distance.rs:19-24`.
- **`impl Distance for` exists for exactly three types**: `[u64;256]` (Hamming),
  `[u8;6]` (CamPq — its own doc at `:95-96` calls it *"an L1 fallback"*,
  explicitly not the real ADC), `[u8;3]` (PaletteEdge — byte-wise L1 **computed
  inline, not a table lookup**).
- **`awareness_facet.rs` contains the string `distance` ZERO times.**

The calibrated LUTs exist and ARE reachable — `ndarray::hpc::palette_distance::
{Palette, DistanceMatrix}` (*"every subsequent distance lookup becomes a single
u16 array load"*), with `ndarray::hpc::cascade::calibrate` supplying the
`mu + 3σ` rolling-floor threshold and `expose()` the HDR bands. ndarray is a
declared path dep of `lance-graph-planner`. (An earlier note claiming these were
unreachable was FALSE and is withdrawn — see the primer §13 addendum.)

**This supersedes the cosine census's "REPLACE #1 = cam.rs".** Migrating `cam.rs`
off float without a palette256 `Distance` impl relocates the hand-roll rather
than removing it. The head of the migration is the missing impl.

**Shape not proposed** — whether the impl belongs on `Palette256Pair`, on
`AwarenessFacet`, or on the 12-byte lane, and how the calibrated table is reached
(the contract is zero-dep; ndarray is not a contract dependency) are decisions,
not inferences. Reported, not designed.

## 2026-07-27 — ISS-PEARL-VOCABULARY-WITHOUT-PEARL-MECHANICS — the substrate has the Pearl TAXONOMY comprehensively and the Pearl OPERATOR not at all; four different kinds of "cause" share one untyped edge — OPEN

**Status:** OPEN (audit result, measured on the main thread — operator asked
directly: *"I'm not convinced that we implemented MIT proposed causality
learning properly"*. The suspicion is correct.) **Priority:** P1 for any claim
of causal capability; P3 for the running system, which does not currently
depend on the missing half.

**What EXISTS (verified, not guessed):** `orchestration_mode::pearl_level()`
returning 1/2/3; the SPO 2³ mask taxonomy mapping S×O → `P(Y|X)` (SEE, L1),
P×O → `P(Y|do(X))` (DO, L2), full SPO → `P(Y|do(X'),X=x)` (IMAGINE, L3);
`InferenceOp::Counterfactual`; `RungLevel::Counterfactual`; recipe 31 (ICR)
carrying the counterfactual label; a `pearl_junction` module. The mask→level
mapping is principled and worth keeping — this is a good taxonomy.

**What does NOT exist:**

1. **No intervention operator.** Nothing in `lance-graph-contract` or
   `lance-graph-planner` severs a node's incoming mechanisms, invalidates
   evidence derived from its old parents, or recomputes descendants. Grep for
   `sever` / `disable_mechanism` / causal-ancestry invalidation returns
   nothing; the only `lineage` hits are property-version lineage
   (`upsert_with_lineage`), which is storage versioning, not evidence ancestry.
   **Overwriting a value while retaining evidence derived from its old parents
   is a contradictory mutation, not `do(X = x)`.**
2. **The one counterfactual kernel is a stub.** `recipe_kernels::Icr` (#31)
   XORs three hardcoded `u32` constants, counts bit divergence, and multiplies
   its confidence contribution by **`0.0`**. Its parameter is `_ctx` — it reads
   nothing, so it returns the same result for every input and **no test over it
   can fail**. It is now labelled as a stub in source (2026-07-27); before that,
   recipe 31's rung was the only "evidence" of counterfactual capability.
   (3 other kernels are also context-blind: `Are`#19, `Zcf`#24, `Hkf`#34.
   31/35 do read context — this is a targeted gap, not a blanket stub problem.)
3. **No `CausalDomain` distinction.** Four structurally different causal claims
   share one untyped edge: **World** (`betrayal → loss of trust`, a claim about
   the represented world), **Interpretive** (`accusative marking → object-role
   resolution` — the case marker did not cause the event, it caused the PARSER
   to choose), **Derivational** (`WordNet rail + recipe 17 → proposition P
   entered the belief field` — why the substrate believes something), and
   **Experiential** (`negative qualia residue → later ambiguity read as
   threatening` — a causal relation inside the reader). Each needs a DIFFERENT
   intervention (`do(event = absent)` / mask grammatical evidence / disable a
   recipe or evidence lineage / lesion one qualia channel). Untyped, an
   intervention proving a token causes a parser decision can be recorded as
   evidence that the token's concept caused the narrated event — a deterministic
   category error.
4. **`InferenceType` duplication is live.** The contract's `nars::InferenceType`
   is `{Deduction, Induction, Abduction, Revision, Synthesis}` — **no
   Intervention, no Counterfactual** — while `CLAUDE.md`'s
   I-LEGACY-API-FEATURE-GATED discusses `InferenceType::Counterfactual` with
   mantissa −6 (the `causal-edge` crate's copy). `TYPE_DUPLICATION_MAP` records
   3 copies; this audit confirms they have DIFFERENT VARIANT SETS, which makes
   "the contract is canonical" false for this type today.

**Why it matters more here than elsewhere:** the substrate genuinely does make
causal EXPERIMENTS cheap (versioned snapshots, deterministic replay, parallel
branches, observable recipes, read-as-of bounds). That is the expensive half in
the external literature. But **cheap experiments do not make causal
IDENTIFICATION free** — observational evidence identifies an equivalence class
of graphs, and orienting the remaining edges needs surgical interventions,
preserved equivalence classes, represented hidden common causes (shared
manuscript, translation genealogy, shared tokenizer, shared WordNet binding,
shared Jina model, shared earlier inferred edge — the false-witness probe
already measured that lanes are not independent), cross-environment invariance,
and negative controls. None of those six are implemented.

**Resolution path (tasks #47/#48, deliberately ordered audit-before-build):**
FIRST classify every existing edge labelled causal into World / Interpretive /
Derivational / Experiential / Unknown, and for each record whether it was
observed, inferred from temporal order, supported by intervention, or supported
only by simulation. THEN type the domain. Do NOT build more causal machinery
before that census — the likely finding is that `preceded` / `enabled` /
`provided evidence for` / `derived` / `predicted` / `caused` are already
travelling under one umbrella, and separating them is the actual unlock.

**Cross-ref:** `E-CONFIDENCE-SHOULD-COMPRESS-KNOWLEDGE-OUT-OF-AWARENESS-1`,
`E-MUTATION-WAVE1-…-1` (measured witness non-independence = a hidden common
cause, already in hand), CLAUDE.md § falsifiability rule ("a doc-comment claim
is not a behaviour" — recipe 31 is the exemplar), `TYPE_DUPLICATION_MAP.md`.

## 2026-07-26 — ISS-VERSIFICATION-SCRIPT-BLIND — the anchor-overlap versification detector cannot measure cross-script lane pairs and reports the tie as `offset=0` — the Greek lane's versification is UNVERIFIED — OPEN

**Status:** OPEN (P1 for any consumer of `versification_map.tsv` rows involving
tischendorf; the German/Czech rows are unaffected — same-script pairs carry real
anchor signal). Surfaced by the `Mutate_VersificationOffset` operator
(`E-MUTATION-WAVE1-VERSIFICATION-DETECTOR-IS-SCRIPT-BLIND-1`).

**Defect.** `build_versification_map.py`'s `fuzzy_present` prefix-matches
Latin-alphabet anchor tokens against Greek-script text — zero shared codepoints,
structurally can never match. All three candidate offsets tie at score 0.0 and
the tie-break silently picks `offset=0`, at confidence 0.0000, on clean and
corrupted data alike (0/258 recovery of an injected +1 shift on anchor-basis
chapters; the length-ratio fallback recovered 2/2). An absent measurement is
being read as a zero offset — the exact absent≠zero violation the substrate
bans, in shipped tooling.

**Fix (task #43).** (1) A script-compatibility guard: when the anchor token set
and the target lane share no script, the chapter's verdict is `CannotMeasure`,
never `offset=0`. (2) A tie at score 0.0 across all candidates is also
`CannotMeasure` regardless of script. (3) Cross-script pairs route to the
length-ratio basis (the only mechanism that worked) with its basis labelled, or
to a transliteration/alignment-based anchor set if one is ever built. The
generator lives on the bake branch (`claude/rosetta-codebook-bakes-z30uij`), so
the fix lands there; consumers of the published map must treat existing
tischendorf rows as unverified until regenerated.

**Cross-ref:** `E-MUTATION-WAVE1-VERSIFICATION-DETECTOR-IS-SCRIPT-BLIND-1`,
`exec-runs/mutate-verseoffset.txt` (tag-file with the full census), the
falsifiability rule (CLAUDE.md P0 — "a guard/channel needs a can-it-fire test":
this detector's first can-it-fire test was this mutation operator, and it
couldn't).

## 2026-07-21 — ISS-BUNDLE-RULING-SCOPE — does E-NO-BUNDLE-STANDING-WAVE-1's niche-closure retire the deepnsm MarkovBundler cluster? The ruling's LETTER says yes; its stated MECHANISM (single-owner SoA violation) does NOT describe this code — ruling-author decision

**Status:** RULED 2026-07-21 (operator, path **(b)**) — KEEP the MarkovBundler cluster as is (path (a) full-retire NOT taken; path (c) unwired-retire deferred). The standing-wave **resolution** complement is built where the parallel rebuild lives: **`deepnsm-v2::wave::WitnessStream`** — version-stamped single-owner loci events, resolved `Causal`/`Escalate` by `witness_fabric::standing_wave_grounded`/`resolve_chain` over `TemporalStream`'s version-range window (out-of-version target → Escalate; the ±8 horizon meets the version read). 10 tests green. NOT in old `deepnsm` (that would have been the redundant third artifact this entry warned against). **Priority:** P2. **Scope:** @truth-architect domain:deepnsm domain:substrate.

**Surfaced by** a full read of the six-file cluster (`markov_bundle`/`trajectory`/`arcs`/`arcuate`/`disambiguator_glue`/`trajectory_audit`) AFTER an earlier session this day deleted it on a pattern-match (never read) as "the bundle violation" and had to fully revert (`AGENT_LOG` 2026-07-21). The read reframes the claim; this entry replaces the reverted, ungrounded `TD-BUNDLE-RESIDUE-1`.

**What the cluster actually is (read, not grepped).** `MarkovBundler::bundle_current` (`markov_bundle.rs:118`) IS a ±radius-window superposition of multiple sentences into one `Trajectory`, kernel-weighted into disjoint role slices (SUBJECT[0..2000)…), Σ|w|-normalized — structurally the "±5 braid" the ruling names. BUT: (a) LOCAL owned computation — `push` returns an owned `Trajectory` by value; it never writes a shared multi-owner SoA (the mechanism the ruling's "single-ownership violation" describes). (b) FIREWALLED — only a sign-binarized `Binary16K` fingerprint crosses into the contract `ContextChain`; the contract takes no deepnsm dep (`arcs.rs:19-22`, `arcuate.rs:28-35`). (c) `disambiguator_glue.rs:29-35` EXPLICITLY frames it as the sanctioned `I-VSA-IDENTITIES` niche (identity superposition of role-bound fingerprints; the Vsa16kF32→Binary16K switchboard hop). (d) UNWIRED from the live pipeline — `arcuate.rs:21-26` states it is a separate, offline-testable seam, NOT in `pipeline.rs`'s live `ContextWindow`. It is the Broca / arcuate-fasciculus / Wernicke faculty (conduction-aphasia gap) — coherent design, not junk.

**The tension (why it needs the ruling author).** The ruling's LETTER closes the I-VSA-IDENTITIES "≤32 within one compartment" niche → this ±radius bundle is out. But the ruling's stated MECHANISM — "mixes multiple owners' contributions into one carrier, breaking single-owner SoA" — does NOT describe this code: one producer bundling its own input window into its own owned, firewalled, unwired output, with none of the shared-SoA aliasing the ruling cites. So: is the niche closed even for a local, owned, firewalled, unwired computation? Ruling-author's call, not a pattern-match.

**Resolution paths (operator decision).** (a) Ruling applies in full → the cluster is real (understood) debt to retire → then a replacement standing-wave faculty must be WRITTEN + tested-to-parity against the current behaviour BEFORE any deletion (never the reverse — the reverted-mistake lesson); moves to `TECH_DEBT.md`. (b) Niche stays open for local owned firewalled computations → the cluster stays; the ruling's niche-closure wording is scoped to shared-SoA carriers. (c) Retire as UNWIRED on its own ruling-independent ground once a consumer sweep confirms zero live callers — separate from the bundle question.

**Cross-ref:** E-NO-BUNDLE-STANDING-WAVE-1 (the ruling — currently unrecorded in EPIPHANIES per its own revert), `I-VSA-IDENTITIES` (CLAUDE.md), `AGENT_LOG` 2026-07-21 (the deletion + revert), `markov_bundle.rs:118` / `arcuate.rs:21-35` / `disambiguator_glue.rs:29-35`.

## 2026-07-21 — ISS-DCSW-REAL-CORPUS-BLOCKED — D-CSW-1 leg 2 + the real-corpus D-CSW-2 are blocked on data + a real `temporal.rs` binding, not code — OPEN

**Status:** OPEN (blocker, not debt — the code path is fine; the inputs don't exist here). Surfaced by the #789/#791 arc.

**What is blocked.** Both the full D-CSW-1 leg 2 (real `temporal.rs`/Lance version stream over a wild corpus) and the real-corpus D-CSW-2 (labeled causal-edge candidate set) need two things this sandbox does not have: (1) a **sourced labeled corpus** (real causal pairs / candidate labels — none is in this repo or session; fabricating one would repeat the numpy-stand-in mistake `E-CODEC-IS-PALETTE256-SQUARED-IMPLICIT-1` corrected); (2) a **real `temporal.rs`/Lance version binding** — the contract-side `temporal_pov.rs` is the zero-dep filter, but the canonical `QueryReference`/`deinterlace` over actual Lance datasets lives in `lance-graph-planner`, which builds here but has no wired real-version stream to read.

**What is NOT the blocker (corrected).** The earlier "#789 leg-2 infra-blocked on `protoc`" claim was WRONG (PR #791, `E-DCSW1-LEG2-BLOCK-CORRECTION-1`): `lance-graph-planner` builds in ~20s and needs no `protoc`; that was a mislabelled too-tight timeout. Do not re-file the block as a build/toolchain problem.

**What IS done (so this issue is scoped, not open-ended).** The contract-level *mechanism* is proven (`E-DCSW2-CONTRACT-MECHANISM-GREEN-1`, PR #789: joint basin+rung precision@25 = 1.000 vs 0.520/0.520 ablations on a synthetic AND-gate fixture using the real `PairPalette`/`witness_fabric` primitives). Leg 1's v5 core standing-wave result is VALIDATED-IN-SCOPE (`E-DCSW1-V5-SPLIT-VERDICT`). The **feasible narrower next step** is a real-`temporal.rs` probe (planner-side, small labeled slice) — operator-gated, flagged not launched. **Resolution path:** source a small labeled causal corpus + wire one real `lance-graph-planner` version-stream read; until then this stays OPEN and neither leg is claimed as more than its scoped result. Refs: plan `causal-rung-standing-wave-v1.md` §6.2/§6.3, `E-DCSW2-CONTRACT-MECHANISM-GREEN-1`, `E-DCSW1-LEG2-BLOCK-CORRECTION-1`, `E-DCSW1-V5-SPLIT-VERDICT`, `TD-CERTIFIED-DISTANCE-TABLE-UNCONSUMED` (the codebook a real D-CSW-2 also needs).

## 2026-07-08 — ISS-V1-TAIL-RESIDUE — woa-rs arm — RESOLVED (`make_account_guid_bytes` migrated to the V3 tail)

**Status:** RESOLVED (operator ruling 2026-07-08, landed in woa-rs — sibling repo,
not this branch). This is a THIRD residue arm under the `ISS-V1-TAIL-RESIDUE`
umbrella, alongside the two lance-graph-contract mint sites (`ocr.rs`/`aiwar.rs`,
resolved 2026-07-07 below) — woa-rs's ERP account-GUID minter carried its own
independent V1-tail residue (`family` hash stuffing the Personenkonten trailing
digits) that the lance-graph-side fix did not touch.

**Landed:** woa-rs `src/erp/canon.rs::make_account_guid_bytes` now produces
`leaf(u16)/family(u16)/identity(u16)` byte-identical to `NodeGuid::new_v2`/
`mint_for(TailVariant::V3, …)` — the V1→V3 semantic move: the Personenkonten
trailing digits (SKR03 70000-99999) that V1 stuffed into the `family` **hash**
now live in the **LEAF tier** as a real `(ten_bucket:final_digit)` `(part_of:is_a)`
rail (`skr_leaf()` decomposes `70123` → LEAF `(2,3)`), matching the same
canonical `HEEL·HIP·TWIG·LEAF·family·identity` cascade shape this branch's
`mint_for` dispatch uses. **Parallelbetrieb invariant pinned** (doc block
"READ THIS FIRST" in `canon.rs`): the MySQL ORM mapping stays authoritative —
`identity` = the MySQL `erp_accounts` row id, converted `u16`-by-signature with
a loud `try_from` (`.expect("Parallelbetrieb: erp_accounts row id must …")`) at
every call site, never a silent `as` alias/truncation. **11/11 tests green** in
woa-rs (`src/erp/canon.rs` — 4-digit accounts, Personenkonten LEAF decompose,
round-trip byte layout, MySQL-id round-trip).

**Scope note:** woa-rs is a sibling repo (not this lance-graph worktree) —
this entry is board-hygiene bookkeeping only, landed same-commit as any other
ISSUES.md bookkeeping in this session per the V3 plan's standing gate 3
("board hygiene same-commit"). No lance-graph-contract code changed for this
arm.

Cross-ref: woa-rs `src/erp/canon.rs` (`make_account_guid_bytes`, `skr_leaf`);
this file's `ISS-V1-TAIL-RESIDUE` 2026-07-07 / 2026-07-04 entries (the
lance-graph-contract arms of the same residue umbrella); `.claude/v3/INTEGRATION-PLAN.md`
standing gate 3.

## 2026-07-07 — ISS-V1-TAIL-RESIDUE — RESOLVED (un-gate + default-on + both mint sites V3-routed; aiwar mints real V3)

**Status:** RESOLVED. Landed in one PR (#663):
- **`mint_for` un-gated** (`canonical_node.rs`): moved to an unconditional `impl NodeGuid` — V1 arm always available, V2/V3 arms feature-gated with a dead V1 fallback so `--no-default-features` still compiles.
- **`guid-v3-tail` default-on** (`lance-graph-contract/Cargo.toml`), per the operator ruling.
- **Both mint sites route through `mint_for`** — `ocr.rs` (classid-param-driven) and `aiwar.rs` (`CLASSID_OSINT_V3` in a normal build; V1 fallback under `--no-default-features`). No hardcoded `NodeGuid::new` remains in either production path.
- **`OSINT_GOTHAM` flipped to the V3 classid** (`soa_graph.rs`), so the projector's exact-classid filter matches the V3-minted aiwar rows; the `node()` test helper now mints via `mint_for` too.
- **`/v3-audit` check #6** forbids `NodeGuid::new(` in non-test production code.

**Correction of the mid-work diagnosis (recorded so it doesn't mislead).** An interim note in this entry claimed the aiwar V3 flip was blocked because `soa_graph::project_snapshot` reads `family` via the V1 `family()` u24 accessor. **That was WRONG** — `soa_graph`'s read path is already tail-aware (`family_of`/`identity_of` route through `classid_read_mode(guid.classid()).tail_variant` → `family_v2`/`identity_v2` for V3; proven by `v3_rows_decode_family_and_identity_via_tail_variant`). The *actual* blocker was a one-line domain-spec pin: `OSINT_GOTHAM.classid = CLASSID_OSINT` (V1), and `project_snapshot` filters rows by **exact** classid, so V3-minted rows were dropped (empty snapshot). Flipping the domain spec to the V3 classid fixed it. Consumers were V3-ready; the straggler was the domain constant, not the read path.

**Verification:** default build **854** lib tests green (V3), `--no-default-features` **840** green (V1 fallback), downstream `lance-graph` + `lance-graph-planner` check clean, fmt + clippy clean.

**Follow-up (separate, non-blocking):** `CLASSID_OSINT` (V1, `0x0700_0000`) remains a registered legacy alias — its retirement is corpus-proof-gated (W6), not part of this issue.

## 2026-07-04 — ISS-V1-TAIL-RESIDUE — two pre-existing `NodeGuid::new` (V1 `u24+u24`) mint sites must migrate to V3 (`mint_for` / V3-marked classid)

**Status:** OPEN — **MIGRATION MANDATORY** (operator ruling 2026-07-04, `E-V1-TAIL-FORBIDDEN-V3-IS-CONTENT-BLIND-1`). Deferred in *timing*, not in *obligation*; NOT to be churned into unrelated PRs. Owner: whoever next moves each output path onto a V3-marked classid.

**The residue.** The flat V1 tail `family(u24) ++ identity(u24)` is forbidden for new units; V3 is the content-blind `classid(4)+12B` facet (`E-V3-FACET-4-PLUS-12`). A read-only conformance audit of the whole repo found the V1 tail *produced* at exactly two live sites, both hardcoding `NodeGuid::new(...)` instead of the canonical `mint_for(classid_read_mode(c).tail_variant, …)` dispatch:
- `crates/lance-graph-contract/src/ocr.rs:121` — the #496 OCR→`NodeRow` keystone.
- `crates/lance-graph-contract/src/aiwar.rs:104` — the aiwar `NodeRow` builder.

Both currently target V1-default/OSINT classids, so they are **behaviorally correct today** — the defect is that they bypass the `mint_for` dispatch that is supposed to make a class's V1→V3 flip a one-line registry change. Everything else in the repo is either a test (`#[cfg(test)]`) or a legitimate legacy-compat *read* (`family()`/`identity()` fallback arms in `soa_graph.rs`, `hhtl.rs` prefix routing) — reads stay, per `I-LEGACY-API-FEATURE-GATED`; only new *mints* are forbidden.

**Resolution (mandatory, when each output path is next touched).** Route each site through `mint_for(classid_read_mode(classid).tail_variant, …)` with a V3-marked classid; add a `/v3-audit` grep that forbids new `NodeGuid::new(` in non-test code so the guard is mechanical. Blocker to note: `mint_for`/`new_v2` sit behind `guid-v2-tail` (default-off) — un-gate `mint_for` (V1 arm unconditional, V2/V3 under the feature) before pointing production mints at it.

**Cross-ref:** `EPIPHANIES.md` `E-V1-TAIL-FORBIDDEN-V3-IS-CONTENT-BLIND-1`, `E-V3-FACET-4-PLUS-12`, `canonical_node.rs` (`TailVariant`, `mint_for`, `new`), OGAR PR (canon supersession) + `D-V1-TAIL-RETIRED`.

## 2026-07-01 — ISS-Q2-CASCADE3-NIBBLE-ANCESTRY — q2 `cascade3` FNV bytes are byte-hierarchical but NOT nibble-hierarchical; HHTL routing over bake mints is sound only at whole-tier granularity

**Status:** OPEN (falsifier specified, not yet run — q2 push gate WAIVED 2026-07-02, "temporary precaution … you can unarm that"; runnable now, D-VCW-5). Owner:
q2 `cpic/src/lib.rs::cascade3` (+ any bake reusing it) vs the OGAR canon's
256=4⁴ hierarchical-codebook condition. Plan: `v3-convergence-wiring-v1.md` §5.

**The claim tension.** OGAR canon: each tier's 256-entry codebook is a 4-level
4-ary centroid HIERARCHY so a byte's nibbles are the centroid's ancestry —
`is_ancestor_of` = containment, prefix routing rigorous at nibble depth. q2's
`cascade3` derives tier byte `i` as the FNV-1a low byte of the cumulative DN
prefix at depth `i`: siblings share leading BYTES (per-tier prefix routing
holds), but a hash byte's nibbles carry NO ancestry — below whole-byte
granularity the tree structure is noise.

**Falsifier (runnable in q2 when opened):** two DNs sharing a 3-deep prefix
must show `common_prefix_depth` at nibble granularity ≈ random beyond the
shared-byte boundary (vs the 4⁴ condition's prediction of structured nibble
sharing). Confirmed ⇒ either (a) HHTL routing over bake mints clamps to tier
granularity (document the boundary), or (b) the cascade generator moves to a
hierarchical codebook (bigger change, operator call). No routing code should
assume sub-byte ancestry on these mints until this runs.

---

## 2026-07-01 — ISS-Q2-CPIC-MIRROR-DIVERGES-FROM-CPIC-V3-REGISTRY — q2's local `cpic::NodeGuid` mirror is V1-layout-parity-true but diverges from the registered CPIC-V3 read-mode on BOTH domain and tail shape

**Status:** RESOLUTION RULED 2026-07-02 (execution queued as flip P3 / D-CCF-3) — the operator ruling ("Same for cpic also under q2, which has a different domain for separation") + the triggered canon:custom flip settle this as shape (a) below, with the target classid updated by the flip: q2's CPIC class = Genetics:q2 = `0x0E:01::…` (post-flip stored `0x0E01_1000`; the pre-flip root `0x1000_0E00` normalizes `:00`→`:01`). q2 push gate WAIVED. cpic re-mints by PULLING the contract (`mint_for(classid_read_mode(…).tail_variant, …)`), retiring the local mirror + the `0x0C` domain. See `classid-canon-custom-flip-v1.md` §2/§4. Owner: q2 `cpic/src/lib.rs` +
`lance-graph-contract::canonical_node` (CPIC-V3 registry). Surfaced 2026-07-01
by a verify-the-mirror read after the V3 tenant-carve certification.

**Ground truth (read, not grepped).** q2 `cpic/src/lib.rs`:
- `NodeGuid::mint(classid, part[3], isa[3], family, identity)` builds
  HEEL/HIP/TWIG as `(part<<8)|isa` — the V3 `(part_of:is_a)` 8:8 tile. ✓ canon.
- `key16()` packs `classid·heel·hip·twig·family(u24)·identity(u24)` LE —
  **byte-identical to the contract's V1 layout** (its parity doc-comment is
  TRUE at the byte-order level). But that is the **V1 tail**, not the V3
  (`leaf·family·identity` 3×u16) tail the registry's
  `ReadMode::CPIC_V3.tail_variant = V3` reads.
- classids are `0x000C_0001..0x000C_0006` (`CID_GENE..CID_REC`) — domain
  **`0x0C`**, NOT the operator-allocated Genetics `0x0E`
  (`CLASSID_CPIC_V3 = 0x1000_0E00`), and no `0x1000` V3 gen-marker.

**So:** V3 *tiles* on a V1 *tail* under an unregistered *domain* — three
divergences from the wired CPIC-V3 read-mode. A bake produced with this mirror
will not resolve to `ReadMode::CPIC_V3` (falls to `ReadMode::DEFAULT`) and its
tail bytes read differently under the registry's V3 lens.

**Stale-brief correction (same sweep):** `soa-value-tenant-migration-v1.md`
§2.5's blocker — "q2 `osint-bake/fma.rs` calls `NodeGuid::new_v2(...)`, a
7-group API that does **not** exist" — is stale on both halves: `new_v2` DOES
exist (7 groups, feature `guid-v2-tail`, shipped + matrix-tested), and no
`new_v2` call site exists in q2 today (grep: only `cpic::NodeGuid::mint`).

**CORRECTION (2026-07-01, same session — the previous paragraph's second half
is WRONG; truncated-grep error, head_limit cut before osint-bake):** q2
`osint-bake` DOES call `new_v2` — `crates/osint-bake/src/lib.rs:606` mints the
classid-`0x0700` OSINT rows via `NodeGuid::new_v2(NodeGuid::CLASSID_OSINT, …)`
(also `:745`), and it imports the REAL contract
(`use lance_graph_contract::canonical_node::{NodeGuid, classid_read_mode}`) —
no mirror in osint-bake; only `cpic` carries the local mirror. What stands:
the brief's "API does not exist" half is stale (`new_v2` exists and q2 links
it fine). NEW observation for the same operator decision: osint-bake's OSINT
rows mint a **V2 tail** directly (`new_v2`) for legacy `CLASSID_OSINT`, whose
registered read-mode is `tail_variant = V1` — the known per-classid-legacy-tail
pending noted in `ReadMode::DEFAULT`'s docs, while its FMA bins already use the
sanctioned `mint_for(classid_read_mode(c).tail_variant, …)` dispatch. The V3
class `CLASSID_OSINT_V3 = 0x1000_0700` exists precisely for that migration.

**Resolution paths (operator decision):** (a) q2 cpic re-mints via the
contract's `mint_for(classid_read_mode(CLASSID_CPIC_V3).tail_variant, …)`
pull (consumer-preflight shape — pull, never mirror); (b) the registry gains
the `0x0C` pharmacogenomics classids q2 actually minted; or (c) the q2 POC is
declared registry-exempt (bake-only) and its parity comment is scoped to
"V1 byte layout" explicitly. No action taken pending direction.

---

## 2026-07-01 — ISS-OSINT-SYSTEM-ROOT-SLOT-VIOLATION — OGAR shipped `osint_system` at the reserved `0x0700` root slot; the lance-graph mirror canon forbids it (`CC==0x00` = domain root, reserved) — the parallel-mirror is BLOCKED on a remap decision

**Status:** RESOLVED 2026-07-02 (operator ruling, executed in OGAR PR #146) — and the resolution is SHARPER than either recorded option: "OSINT Person was a hallucination"; within the OSINT domain the low byte is APPID space applied domain-wise (`00` = the domain itself, `01` = q2 the consumer), so OSINT contributes **zero vocabulary rows**. OGAR #146 removed BOTH #145 mints (`osint_system@0x0700` AND `osint_person@0x0701`); count 67 → 65 == the mirror's 65 — the COUNT_FUSE balances with ZERO mirror-side changes, and the zero-slot invariant is untouched. Options A and B below are preserved as history; neither was taken (B came closest — its addendum's two-id-spaces reading is confirmed, but even the `0x0701` "concept" was a mislabel on q2's appid slot). See `E-CLASSID-CANON-HIGH-TRIGGERED` + `.claude/plans/classid-canon-custom-flip-v1.md` §0 for the full ruling (which also triggers the canon:custom flip).

**The violation.** The shared codebook canon (documented in `ogar_codebook.rs` module header: *"`CC == 0x00` = the domain root, reserved"*) requires every concept id `0xDDCC` to have `CC ≥ 0x01`; `0x__00` is the domain-root/default, NOT a concrete concept. OGAR main ships **`("osint_system", 0x0700)`** — `CC == 0x00`, the reserved root. `("osint_person", 0x0701)` is valid (`CC==01`, operator-frozen). The lance-graph mirror enforces the canon via the workspace-member test `codebook_has_no_duplicate_ids_or_zero_concept_slot` (`assert_ne!(id & 0x00FF, 0x00)`), so **mirroring `0x0700` fails lance-graph's own default CI** (748 pass, 1 fail). The `COUNT_FUSE` (in the *excluded* `lance-graph-ogar`) is a separate, downstream break; this one is in-tree.

**Current blast radius.** lance-graph main's default CI is GREEN (mirror still 65, zero-slot test passes; the `COUNT_FUSE` lives in the excluded `lance-graph-ogar`). Consumers vendoring `lance-graph-ogar` against OGAR-main-67 vs mirror-65 will break on the count fuse. The parallel-mirror fix is **blocked** because the obvious "+2 rows" fix trips the zero-slot invariant.

**Decision needed (operator).** Two coherent reads of `osint_system @ 0x0700`:
- **Option A — it's a concrete concept → remap.** Move `osint_system` to `0x0702` in OGAR (fresh PR; `0x0701` frozen for `osint_person`); mirror `{0x0701, 0x0702}` (count 67); update q2 `OSINT_SYSTEM_CLASS 0x0700 → 0x0702`. Canon satisfied, but a merged id moves + q2 change.
- **Option B (recommended) — `0x0700` IS the OSINT domain root/default class, not a counted concept.** This is exactly what the canon reserves `0x__00` for ("zero = fall through to the broader default"). OGAR drops `osint_system` from the *concept* `CODEBOOK`/`class_ids::ALL` (keep an `OSINT_SYSTEM = 0x0700` const documented as the domain-root class if useful); `ALL` → 66; mirror carries only `("osint_person", 0x0701)` → 66; the fuse balances at 66; q2 keeps `0x0700` as the renderable domain-default class (canon-legal: the root IS a real default class, just not a codebook *concept* row). No id moves; aligns with the user's "0x0701 is the frozen concept" framing.

Both are OGAR-side follow-ups (OGAR #145 is merged) landed in parallel with the lance-graph mirror rows, per `E-OGAR-LANCEGRAPH-MOVE-IN-PARALLEL`.

**ADDENDUM (2026-07-01, later session — ground-truth strengthening of Option B;
still the operator's decision, no action taken):** the codebase ALREADY lives
Option B's distinction. There are two id spaces aliasing in the lo u16: the
**classid space** (what nodes mint under) and the **concept-vocabulary space**
(what the codebook counts). Evidence: `canonical_node.rs` ships
`CLASSID_OSINT = 0x0000_0700` as a LIVE registered class (`ReadMode::OSINT` in
`BUILTIN_READ_MODES`) and q2 `osint-bake/src/lib.rs:606` mints real `0x0700`
rows — while the mirror's zero-slot invariant only ever governed *vocabulary
rows*. So `0xDD00` = "the ONE class per domain" (valid classid, exactly the
operator's "OSINT is ONE class") and simultaneously "not a nameable concept"
(no codebook row) — no contradiction once the spaces are named. Under this
reading OGAR's `osint_system` mint was the same move lance-graph already made,
just landed in the wrong space (a vocabulary row instead of a classid const).
Option B resolves it without deleting the idea or moving any id.

## 2026-07-01 — ISS-OGAR-OSINT-MIRROR-PENDING — OGAR #145's OSINT mint (+2 to `class_ids::ALL`) breaks the contract-mirror `COUNT_FUSE` on merge; the paired lance-graph mirror rows must land in the same arc

**Status:** RESOLVED 2026-07-02 — dissolved by the same operator ruling as `ISS-OSINT-SYSTEM-ROOT-SLOT-VIOLATION`: OGAR PR #146 removes both #145 OSINT mints (67 → 65), so the fuse balances with NO mirror rows to land; the "2 mirror rows in parallel" path below is moot (preserved as history). The fuse itself stays, per the earlier ruling ("keep the fuse — it IS the dependency contract"). · Original: **Resolution path RULED by operator 2026-07-01: keep the fuse (it IS the dependency contract enforcing OGAR↔lance-graph parallel movement); do NOT pin to a rev — "option 1" is REJECTED. Land the 2 mirror rows + `domains_agree` arm in parallel with OGAR #145 (option 2 / coordinated merge; brief transient red is acceptable — "the fuse is okay for now"). See `E-OGAR-LANCEGRAPH-MOVE-IN-PARALLEL`.** · Owner: OGAR `ogar-vocab` (PR #145) + `lance-graph-contract::ogar_codebook` mirror + `lance-graph-ogar::parity::domains_agree`. Surfaced 2026-07-01 while self-reviewing PR #624 / #145. Same cross-repo-arc shape as `ISS-OGAR-AUTH-MIRROR-DRIFT` (which took medcare CI red) and `ISS-OGAR-GENETICS-MIRROR-PENDING`; cited by `E-CODEBOOK-MINT-IS-A-CROSS-REPO-ARC`.

**READY PATCH (apply to lance-graph the moment OGAR #145 is on OGAR main; NOT to #624 while OGAR main is still 65 — that breaks #624's own fuse):** in `crates/lance-graph-contract/src/ogar_codebook.rs` add the two rows `("osint_system", 0x0700), ("osint_person", 0x0701)` to `mirror::CODEBOOK` (65 → 67); add the `(O::Osint, C::Osint)` arm to `lance-graph-ogar::parity::domains_agree` (the `ConceptDomain::Osint` enum + `0x07 => Osint` route already exist). Then `mirror::CODEBOOK.len() == ogar_vocab::class_ids::ALL.len()` (67 == 67) restored.

**The break.** OGAR PR #145 mints `osint_system` (0x0700) + `osint_person` (0x0701) into `ogar_vocab::class_ids::ALL` (+2). `lance-graph-ogar` pins `ogar-vocab = { git = ".../OGAR", branch = "main" }` (tracks main, NOT a rev), and carries the compile-time `COUNT_FUSE`: `assert!(mirror::CODEBOOK.len() == ogar_vocab::class_ids::ALL.len())` (`lance-graph-ogar/src/lib.rs:119`). The contract mirror `lance-graph-contract::ogar_codebook::CODEBOOK` currently has **65 rows with NO osint entries** (it reserved `ConceptDomain::Osint` + the `0x07 => Osint` route + a domain-nibble test, but not the two concept rows). So **the instant #145 merges to OGAR main, `COUNT_FUSE` fires `error[E0080]` in every consumer vendoring `lance-graph-ogar`** — medcare, smb, woa, etc.

**Why the mirror rows can't just be added to PR #624 now.** #624's `lance-graph-ogar` compiles against OGAR **main**, which still has 65 (osint mint is unmerged on #145). Adding +2 to the mirror now → mirror 67 vs OGAR-main 65 → breaks #624's OWN CI. The two sides are chicken-and-egg across the `branch = "main"` tracking.

**Resolution (coordinated arc, per the auth precedent):** land in lock-step —
1. OGAR #145 merges to OGAR main (ALL → 67); **at this moment lance-graph main's `COUNT_FUSE` goes red** (known transient, as with the auth mint).
2. Immediately merge a lance-graph change adding the 2 osint rows to `ogar_codebook::CODEBOOK` (`("osint_system", 0x0700)`, `("osint_person", 0x0701)`) + the `(O::Osint, C::Osint)` arm to `lance-graph-ogar::parity::domains_agree` → 67 == 67 restored.
   - The `ConceptDomain::Osint` enum + `0x07 => Osint` route already exist in the mirror, so only the 2 CODEBOOK rows + the `domains_agree` arm are missing.

**Merge-ordering decision needed from operator:** whether to (a) merge #145 + the mirror follow-up back-to-back accepting the brief transient red, (b) hold #145 until the mirror PR is staged, or (c) pin `lance-graph-ogar` to a rev instead of `branch = "main"` to decouple the cadence. Flagged to the operator 2026-07-01.

## 2026-06-26 — ISS-OGAR-GENETICS-MIRROR-PENDING — contract mirror gained `ConceptDomain::Genetics` (0x0E) ahead of OGAR; the `domains_agree` arm + OGAR side follow

**Status:** OPEN (tracked) · Owner: OGAR `ogar-vocab` + `lance-graph-ogar` · Surfaced by: CodeRabbit on #618. The same cross-repo-arc shape as `ISS-OGAR-AUTH-MIRROR-DRIFT` / `E-CODEBOOK-MINT-IS-A-CROSS-REPO-ARC`, but **domain-only** so it does not break in isolation.

#618 added `ConceptDomain::Genetics` + `0x0E => Genetics` to the contract mirror (`ogar_codebook.rs`) so CPIC-V3 `0x1000_0E00` routes Genetics (operator-allocated 2026-06-26). OGAR's `ogar_vocab::ConceptDomain` has **no Genetics variant yet**, and `lance-graph-ogar::parity::domains_agree` (`lib.rs:128-148`) still stops at `HR`/`Unassigned`. **Why it's safe in isolation (not a build break like the Auth drift):** the addition is a *domain enum variant + route*, NOT a CODEBOOK **concept** — `mirror::CODEBOOK.len()` is unchanged, so the compile-time `COUNT_FUSE` still holds, and `assert_codebook_parity` iterates CODEBOOK concept-ids (none at `0x0E`), so `domains_agree(0x0E00)` is never called. `domains_agree` is a `matches!` (never exhaustiveness-checked), so adding `C::Genetics` does not break compile either; the `(O::Genetics, C::Genetics)` arm **cannot** be added today because `O::Genetics` does not exist.

**Resolution (the coordinated arc, when Genetics concepts are minted):** (1) OGAR `ogar-vocab` adds `ConceptDomain::Genetics` + `0x0E => Genetics` + any Genetics concept rows; (2) the contract mirror's `CODEBOOK` gains the matching concept rows (keeping `COUNT_FUSE` balanced); (3) `lance-graph-ogar::parity::domains_agree` gains the `(O::Genetics, C::Genetics)` arm. Per `E-CODEBOOK-MINT-IS-A-CROSS-REPO-ARC`, those three land together, never split. Until then the drift guard correctly reflects "contract ahead of OGAR on the Genetics domain."

## 2026-06-23 — ISS-OGAR-AUTH-MIRROR-DRIFT — `0x0B` AuthStore mint broke the contract mirror's COUNT_FUSE in every consumer

**Status:** RESOLVED 2026-06-23 (this commit). OGAR `ogar-vocab` PR #110 minted the `0x0B` AuthStore family (4 concepts: auth_store 0x0B01, auth_zitadel 0x0B02, auth_zanzibar 0x0B03, auth_ory_keto 0x0B04) and merged to OGAR `main`, taking `ogar_vocab::class_ids::ALL` from 39 → 43. The paired `lance-graph-contract::ogar_codebook::CODEBOOK` mirror was NOT updated in the same arc, so the compile-time `COUNT_FUSE` in `lance-graph-ogar` (`assert!(mirror::CODEBOOK.len() == ogar_vocab::class_ids::ALL.len())`) fired `error[E0080]` (`vendor/lance-graph/crates/lance-graph-ogar/src/lib.rs:113`) in **every** consumer vendoring the OGAR git dep — medcare CI went red on `cargo build`. **Resolution:** added the 4 auth rows + `ConceptDomain::Auth` + `0x0B => Auth` to the mirror, and the `(O::Auth, C::Auth)` arm to `lance-graph-ogar::parity::domains_agree` (else the runtime `assert_codebook_parity` test panics). 43 == 43 restored; `cargo test -p lance-graph-contract` green. **Process fix (see EPIPHANIES E-CODEBOOK-MINT-IS-A-CROSS-REPO-ARC):** an OGAR concept mint is a cross-repo arc — the OGAR entry + the contract mirror + the `domains_agree` arm land together, never split across sessions. **Merge note (2026-06-23):** main landed #595 (auth sync) + #597 (PRODUCT + ACCOUNTING_ACCOUNT, OGAR #111) first; on merge this branch took main's superset `ogar_codebook.rs` (45 concepts incl. the `AppPrefix` render layer), so the auth mirror rows here are subsumed — the `domains_agree` Auth arm + this finding stand.

## 2026-06-22 — ISS-CONTRACT-APP-PREFIX-MIRROR — `contract::ogar_codebook` lacks the OGAR#97 `APP_PREFIX` / `render_classid_for` mirror, so membrane consumers must hand-stamp the hi-u16 render prefix

**Status:** RESOLVED 2026-06-22 (`claude/contract-app-prefix-mirror`) · Owner: lance-graph-contract · Surfaced by: `.claude/knowledge/ogar-consumer-preflight.md` (the consumer spellbook).

**Resolution:** `contract::ogar_codebook` now mirrors the hi-u16 APP-prefix layer — `AppPrefix` (the OGAR#95 §2 allocation table as typed data: `0x0001` OpenProject / `0x0002` Odoo / `0x0003` WoA / `0x0004` SMB / `0x0005` Healthcare / `0x0007` Redmine), `render_classid` + `render_classid_for_concept` (compose), `classid_app_prefix` + `classid_concept` (decompose). A membrane consumer (BBB-safe) now pulls BOTH halves from one source — no hand-stamped `0x000N`. Wire-compat parity test `app_prefixes_match_ogar_allocation_table` pins the prefixes against OGAR `PortSpec::APP_PREFIX`; `render_classid_composes_decomposes_and_preserves_the_concept_half` pins the `0x0005_0901` MedCare-patient worked example. Mirrors OGAR#97 (`ogar_vocab::app`), following the OGAR#98 `canonical_concept_name` precedent.

`contract::ogar_codebook` mirrors `canonical_concept_id` / `canonical_concept_name` (the lo-u16 concept pull, BBB-safe for membrane consumers woa-rs / medcare-rs / smb-office-rs) but does NOT mirror OGAR#97's `PortSpec::APP_PREFIX` + `render_classid_for` (the hi-u16 render composition: `render_classid = APP << 16 | concept`, OGAR#95 §2). A membrane consumer (BBB-barrier: contract/ontology/callcenter only — `lance_graph_ogar` forbidden) can therefore pull the shared concept but must re-derive the app prefix from the OGAR#95 allocation table by hand. Per Core-First the consumer MUST NOT hard-code `0x000N`. **Fix:** mirror the app-prefix table + a `render_classid` helper into `contract::ogar_codebook` (the `canonical_concept_name` reverse-map mirror, OGAR#98, is the precedent) so the membrane stamps from one source. Interim: the spellbook's Q5 says "stamp from the allocation table." Cross-ref: `.claude/knowledge/ogar-consumer-preflight.md` § "A Core gap this spellbook surfaces"; OGAR#95/#97/#98.

---

## 2026-06-20 — F64-TENANT-VS-F32-ENERGY — perturbation f64 narrows to the F32 `Energy` tenant; a true-f64 tenant is a canon EXTENSION (operator decision)

**Status:** RESOLVED 2026-06-20 (operator) — **NOT F64.** F32 is the fast NaN-hunt tenant (half of f64; NaN test is one integer exponent mask). The compute tenant pivots to **BF16 + AMX** (operator: "use BF16 and add_mul where possible and use amx"); the perturbation/Spain workload is deprioritised in favour of a BF16 4×4-Morton-tile Domino POC. No F64 canon extension. Cross-ref: AGENT_LOG BF16/AMX pivot.

The D1 bridge (`crates/symbiont/src/bridge.rs`) stores each bus's f64 perturbation magnitude in `ValueTenant::Energy` (F32) — "one external f64 → one internal typed tenant," per the operator's architecture. The operator's phrasing was "F64 tenant," but the canon has **no F64 tenant**: `Energy` is F32 (`canonical_node.rs:410`, `VALUE_TENANTS:481`). The f64→f32 narrowing is exact at f32 but lossy vs f64. **Decision needed:** (a) accept F32 `Energy` (the substrate's deliberate accumulator precision; no change), OR (b) extend the canon with a NEW F64 tenant — a value-slab layout addition (RESERVE-DON'T-RECLAIM; bumps `ENVELOPE_LAYOUT_VERSION`; the canon is operator-locked). Not done autonomously. Cross-ref: EPIPHANIES `E-NODE-IS-SOA-IS-KANBAN-BOARD`.

---

## 2026-05-30 — OD-CANONICAL-SPEC-DISAGREEMENT-TIER-SET — `cognitive-risc-core.md` and `wikidata-hhtl-load.md` disagree on the ProvenanceTier value-set; SPEC-OWNER decision, not Claude-session

**Status:** Open · Owner: spec author (NOT a Claude session) · Blocks: D-ARM-1 (ProvenanceTier in `lance-graph-contract`), D-ARM-2 (`Proposer` trait + `CandidateRule`), D-ARM-SYN-1/2/3 (per PR #436 follow-ups).

The four canonical specs at `.claude/specs/` disagree among themselves:
- `cognitive-risc-core.md:58` → tier set `{Curated, Extracted, ArmDiscovered, Ratified}` marked `[stable]`.
- `wikidata-hhtl-load.md:25` → tier set `{Curated, Extracted, Derived}`.
- `faiss-homology-cam-pq.md:14` → "Reasoning layer = separate indexed store, **Derived tier**" — argues `Derived` is a *separate axis*, not a tier value.
- Code today (`crates/lance-graph-ontology/src/odoo_blueprint/mod.rs:450`) → `OdooConfidence::{Curated, Extracted, Conjecture}` — a third value-set, neither matching the core spec nor the wikidata spec.

4-of-4 council reviewers (2026-05-30, recorded in `AGENT_LOG.md` + `post-438-integration-options-v1.md` §4) verdict: do NOT ship `ProvenanceTier` into `lance-graph-contract` until the spec owner reconciles. Two of the four reviewers (R2 + R4) explicitly call this a SPEC FREEZE issue, not a Claude-session decision.

**Council's recommended default if the spec owner wants one to ratify or reject:** keep the core's stable-4 as the on-byte tier; treat `Derived` as a separate orthogonal "reasoning provenance" axis (per faiss-homology + wikidata "orthogonal=beside, not mixed in"); decide `Conjecture`'s fate by either dropping it from code (it's unused per `git grep`) or mapping it to a proposer-local discovery-time label that never crosses the wire.

Cross-ref: `.claude/knowledge/discovery-origin-provenance-reconciliation-v1.md` §2.1 (full conflict matrix), §6 (OD-1/2/3), §8 (specs-on-branch correction).

---

## 2026-05-30 — OD-PROPOSER-ID-WIDTH-CHOICE — 6-bit (64 slots, u8) vs `u16` for `discovery_origin` proposer-id field; SPEC-OWNER lean exists, decision is pending

**Status:** Open · Owner: spec author · Blocks: D-ARM-1, D-MBX-A6-P3 (if `discovery_origin` rides alongside `KanbanMove`).

`cognitive-risc-core.md:62` explicitly says "Widen proposer field (steal reserved → 6 bits/64, or go u16) before surrealkv WAL hardens the LE wire format" — names two alternatives, does not pick. `cognitive-risc-classes.md:64` restates the same problem as freeze-time move N2.

The current `streaming-arm-nars-discovery-v1.md` §7.2 (committed on PR #435 branch, NOT in code) allocates 2 bits = 4 slots and is already full (AstWalker/PairStats/Aerial/Other). #436's PR-note explicitly defers the contract carrier to D-ARM-1.

Council R1 (architectural-fit): u16 (because `class_id`/N1 must ship in the same freeze pass and u16 fits both decisions). Council R3 (integration-coordination): defer this choice until #439 lands (it's mid-flight on `lance-graph-contract`).

**This issue and OD-CANONICAL-SPEC-DISAGREEMENT-TIER-SET are paired** — both touch the same byte grammar; ship them in one council-ratified pass or wait until both are settled.

Cross-ref: `.claude/knowledge/discovery-origin-provenance-reconciliation-v1.md` §6 OD-1; `cognitive-risc-classes.md` §"NON-DEFERRABLE freeze-time moves" N1+N2; PR #439 (open, kanban Phase 2).

---

> **Append-only ledger.** Every issue (bug, regression, invariant
> violation, blocker) gets a dated entry here. Entries move from
> Open → Resolved by status-flip; they are NEVER deleted.
>
> **Format invariant:** every entry starts with `## YYYY-MM-DD — `
> followed by a short title. Body is short — one paragraph of
> problem + cross-references. Full repro / fix / test details go
> in the PR or in a dedicated doc and are LINKED, not duplicated.
>
> **Mutable field:** `**Status:**` line only (Open / Resolved /
> Wontfix / Superseded). Resolved entries keep a `**Resolution:**`
> line pointing at the PR + commit SHA that fixed them.

---

## Double-entry discipline

Every issue has TWO corresponding rows, both in this file:
1. **Open section** — issue captured when first seen.
2. **Resolved section** — same entry, appended when closed, with
   `**Resolution:**` line pointing at fix.

The resolved entry cites the open entry's date as anchor. Old
"Open" entry's **Status:** flips to `Resolved YYYY-MM-DD` — it
stays in the Open section (never moved) so chronology is
preserved. The Resolved section accumulates fixes for discovery.

This is **bookkeeping discipline**, not a storage optimization:
- Open section = what broke and when.
- Resolved section = how and when it was fixed.
- Both sections keep the same row forever; the view depends on
  which section you're reading.

---

## Governance

- **Append-only.** Never delete a row from either section.
- **Mutable:** `**Status:**` and `**Resolution:**` fields only.
- **`permissions.ask` on Edit** (same rule as PR_ARC_INVENTORY).
  Write for appends stays unprompted.
- **Supersedure:** if an issue turns out to be a duplicate of an
  older one, Status → `Superseded by YYYY-MM-DD <title>`; old entry
  stays.

## Cross-references

- `PR_ARC_INVENTORY.md` — which PR shipped the fix.
- `STATUS_BOARD.md` — deliverable-level view (an issue may block
  one or more D-ids).
- `EPIPHANIES.md` — if debugging surfaced an architectural
  insight, that lands in Epiphanies; this file tracks the concrete
  fix.
- `TECH_DEBT.md` — if an issue is knowingly deferred rather than
  fixed, it moves (via cross-ref) into technical debt.

---

## Kanban Format (priority + scope on every entry)

Every issue carries:
- **Priority** — `P0` blocker / `P1` high / `P2` medium / `P3` low.
- **Scope** — which agent / deliverable / domain owns it. One or
  more of: `@<agent-name>`, `D<N>` (plan D-id),
  `domain:<grammar|codec|infra|arigraph|...>`.

Together they form the ticket tag: `[P1 @truth-architect D5 domain:grammar]`.
Agents filter by their own `@`-mention or their domain; nothing
gets buried.

## Open Issues

## 2026-05-30 — [ARM-JIRAK-FLOOR] Aerial+ proposer (D-ARM-13) ships without the mandatory Jirak Stage-A floor

**Status: OPEN.** Surfaced by the 3-savant brutal review of D-ARM-13 (iron-rule-savant #1 finding, brutally-honest-tester P1). The transcoded Aerial+ proposer (`crates/lance-graph-arm-discovery`) gates rule emission only on classical `min_support`/`min_confidence` (`extract.rs` → `rule::CandidateRule::passes`). `I-NOISE-FLOOR-JIRAK` and `streaming-arm-nars-discovery-v1.md` §4 (line 395 "This is not optional") + §11.1 declare the Jirak weak-dependence significance floor **mandatory at Stage A** — but `jirak` exists nowhere in the crate and **D-ARM-7 (the Jirak module) is Queued**. Consequence: with `c = m/(m+k)` saturating as `m = support×n` grows, a thin-but-frequent spurious rule at a 200K window becomes a high-confidence candidate → "substrate calcifies on noise." **Hard prerequisite:** D-ARM-7 MUST land before this proposer is wired into D-ARM-5 (the first stage where `(f,c)` meets a live `SpoStore` + `TruthValue::revision`). Documented honestly in `rule.rs::passes` doc + the synergy doc §4. Resolve by: implement D-ARM-7 and route `extract_rules` emission through `jirak_significance_threshold` BEFORE the classical floor.

## 2026-04-20 — [E-MEMB-1] Python↔Rust slice layouts are incompatible at the 10 kD membrane

**Status:** Open
**Priority:** P1
**Scope:** @integration-lead @truth-architect domain:membrane

PR #210's `role_keys.rs` (Rust) defines disjoint slices of the 10K VSA: Subject [0..2000), Predicate [2000..4000), Object [4000..6000), Modifier [6000..7500), Context [7500..9000), TEKAMOLO [9000..9900), Finnish [9840..9910), tenses [9910..9970), NARS [9970..10000). Python `adarail_mcp/membrane.py::DIMENSION_MAP` uses a different layout entirely: [0..500) "Soul Space" (qualia_16 / stances_16 / verbs_32 / tau_macros / tsv), dim 285 = hot_level, [2000..2018) = qualia_pcs_18. Any vector round-tripped across the two stacks will be reinterpreted by the other side's slice geometry → semantic noise, silent mis-binding.

**Impact:** blocks cross-language reconciliation for the AGI-as-glove surface (Ada σ/τ/q ↔ Rust BindSpace SoA). Until resolved, the Membrane cannot use raw 10K transfer — only serialized σ/τ/q at the REST edge.

**Secondary blocker:** E-MEMB-7 (Ada has its own 3-space incoherence between `membrane.py` 10kD, `rosetta_v2.py` 1024D Jina, and Fingerprint<256> 16K-bit — reconcile internally before Python↔Rust).

**Substrate constraint (added 2026-04-20 per [FORMAL-SCAFFOLD] reclassification):** any bridge between Python-membrane and Rust-role_keys MUST respect E-SUBSTRATE-1. An identity-map between the two layouts would violate bundle associativity — the two layouts encode different algebraic structures over d=10000. The reconciliation doc must EITHER pick one layout as canonical (likely Rust's `role_keys` disjoint slices) and re-express Python's into it, OR define a projector that preserves commutativity of bundle under translation. **A naive bit-by-bit remap is not acceptable** — it would silently break the Markov guarantee that D7 and the rest of the NARS revision stack rely on (see I-SUBSTRATE-MARKOV in CLAUDE.md).

**Next action (when queued):** author a `slice-layout-reconciliation.md` knowledge doc mapping every Python DIMENSION_MAP region to either (a) a Rust role_keys slice, (b) a dropped region, or (c) a new Rust slice to add. The doc MUST include the substrate-respect analysis above. Not yet scheduled.

Cross-ref: `.claude/board/EPIPHANIES.md` 2026-04-20 E-MEMB-1; `.claude/board/EPIPHANIES.md` E-SUBSTRATE-1 + [FORMAL-SCAFFOLD]; Deposit log E-MEMB-7; PR #210 role_keys.rs; `adarail_mcp/membrane.py::DIMENSION_MAP`; CLAUDE.md I-SUBSTRATE-MARKOV.

---

## 2026-05-13 — ndarray:master missing `hpc-extras` feature (latent downstream build break)
**Status:** Open (upstream-blocked)
**Priority:** P2
**Scope:** domain:infra D-NDARRAY-MASTER-HPC-EXTRAS

The `hpc-extras` feature on `ndarray` lives on `AdaWorldAPI/ndarray` branch `claude/burn-A1-dep-gating` (PR #116, **never merged to master**). lance-graph PR #364 (`a3c753f`) declares `features = ["hpc-extras"]` on its `ndarray` path dep — this works for us because the local `/home/user/ndarray` checkout is on the integration branch that carries the feature. **Any consumer that points at `ndarray:master` (post-#142, pre-#116) will hit `feature hpc-extras not found`** — surfaced by MedCare-rs PR #118 (doc-only investigation, merged 2026-05-13). The fix is upstream: `ndarray PR #116 → master`. Outside this session's scope; tracked here so it doesn't get rediscovered.

Cross-ref: MedCare-rs#118, lance-graph PR #364 commit `a3c753f`, ndarray PR #116 (`claude/burn-A1-dep-gating`), ndarray PR #142 (VBMI+Inf clamp, merged but does NOT add hpc-extras to master).

---

## 2026-05-16 — [W-F9-X1] Subagent Edit/Write permission isolation gap — workers must use python3 heredoc fallback

**Status:** Open
**Priority:** P2
**Scope:** domain:infra domain:cca2a @adk-coordinator
**Filed by:** W-F9 (sprint-12 Wave F sweep); originally surfaced per E-META-8

The Claude Code SDK subagent context used in sprint-11 CCA2A workers had `Edit`, `Write`, and `MultiEdit` tools blocked by permission policy. Every worker that needed to write files was forced to use `python3 << 'PYEOF'` heredocs via the Bash tool as a fallback. This pattern works but is awkward, undiscoverable, and error-prone (heredoc quoting rules differ from Edit semantics). Workaround: explicitly instruct workers in their prompt ("Edit/Write blocked — use `python3` heredocs"). Resolution requires either an upstream SDK permission fix or acceptance of the heredoc pattern as the CCA2A standard for write operations in restricted subagent contexts.

Cross-ref: EPIPHANIES.md E-META-8; `.claude/agents/BOOT.md` subagent spawn policy; sprint-11 W-D2/W-F1..W-F9 agent logs.

---

## 2026-05-16 — [W-F9-X2] Stop-hook fires on uncommitted in-flight state during subagent handoff

**Status:** Open
**Priority:** P2
**Scope:** domain:infra domain:cca2a domain:hooks
**Filed by:** W-F9 (sprint-12 Wave F sweep)

When a CCA2A subagent stops mid-task with uncommitted files, the stop-hook fires and may trigger board-hygiene checks or branch guards against a dirty state. Subsequent workers or branch switches then require a stash dance (`git stash` / `git stash pop`) before they can proceed. The workaround is: commit incrementally and stash before any branch switch. A proper resolution would require the stop-hook to detect known-active-worker state (e.g., via a sentinel file or `STATUS_BOARD.md` marker) and tolerate mid-task uncommitted changes without erroring.

Cross-ref: `.claude/hooks/` (stop-hook scripts); `.claude/board/STATUS_BOARD.md`; sprint-11 Wave D multi-step stash dance notes.

---

## 2026-05-16 — [W-F9-X3] Workspace disk quota at 91%+ during cargo builds; ENOSPC risk recurring

**Status:** Open
**Priority:** P1
**Scope:** domain:infra domain:build
**Filed by:** W-F9 (sprint-12 Wave F sweep); first hit during PR #386 rebase cycle

During the sprint-11 PR #386 cycle the workspace hit ENOSPC mid-rebase; 21 GB was freed by running `cargo clean`. The `target/` directory accumulates incrementally built artifacts from multiple workers building different crates in parallel, and the quota ceiling (~91% at the time of the incident) leaves insufficient headroom for rebase + build operations. Risk is recurring: every sprint with heavy parallel cargo work will approach the ceiling. Resolution options: (a) periodic `cargo clean` as a sprint-start hygiene step, (b) smaller per-worker `CARGO_TARGET_DIR` so artifacts don't accumulate in one location, (c) larger disk quota.

Cross-ref: PR #386 (sprint-11); sprint-11 Wave D rebase log.

---

## 2026-05-16 — [W-F9-X4] `cargo check -p lance-graph` may fail locally due to missing `protoc` binary

**Status:** Open
**Priority:** P2
**Scope:** domain:infra domain:build crate:lance-graph
**Filed by:** W-F9 (sprint-12 Wave F sweep)

`lance-encoding` (a transitive dependency of `lance-graph`) requires the `protoc` system binary for its build script. In sprint-11 this binary was absent from the default environment; W-D2 installed it manually. As a result, `cargo check -p lance-graph` (and any other command that pulls `lance-encoding`) will fail with an opaque `protoc not found` error on any worker environment that has not had the binary pre-installed. **CI is the canonical validator**; workers should note that a local compile failure of `lance-graph` may be an environment issue, not a code issue. Resolution: automate `protoc` installation in workspace setup (see TECH_DEBT.md TD-PROTOC-ENV-SETUP-1).

Cross-ref: TECH_DEBT.md TD-PROTOC-ENV-SETUP-1; D-CSV-6a agent log (W-D2 manual install); sprint-11 Wave D build notes.

---

## 2026-05-16 — [W-F9-X5] Background-worker file collisions during main-thread rebase require multi-step stash dance

**Status:** Open
**Priority:** P2
**Scope:** domain:infra domain:cca2a
**Filed by:** W-F9 (sprint-12 Wave F sweep)

During sprint-11 Wave D, a background worker had modified workspace files while the main thread needed to rebase onto updated `main`. The conflict required a multi-step stash dance: stash local changes → rebase → pop stash → resolve conflicts → continue. The pattern works but is fragile: if the stash contains large or structurally complex diffs the pop may produce confusing three-way conflicts. Proper resolution would coordinate worker commits with main-thread rebase windows (e.g., all workers commit before any rebase is initiated), or use per-worker branches that are rebased independently.

Cross-ref: Sprint-11 Wave D / sprint-12 Wave D rebase log; TECH_DEBT.md TD-PROTOC-ENV-SETUP-1 (related infra gap); `.claude/agents/BOOT.md` handover protocol.

(No other tracked open issues. New issues PREPEND here
in reverse chronological order. Format below.)

```
## YYYY-MM-DD — <short title>
**Status:** Open
**Priority:** P0 | P1 | P2 | P3
**Scope:** @<agent> D<N> domain:<tag>

<one paragraph: what's broken, where it surfaces, rough impact>

Cross-ref: <file:line or PR # or knowledge doc>
```

---

## Resolved Issues

(No resolved issues at initial commit. When an Open issue is fixed,
APPEND a copy here with the same date anchor + `**Resolution:**`
line. Old Open entry's Status flips to `Resolved YYYY-MM-DD`. Old
entry stays in the Open section for chronology.)

```
## YYYY-MM-DD — <same title as Open entry>
**Status:** Resolved YYYY-MM-DD
**Resolution:** PR #NNN (commit SHA) — <one-line description>

<original problem paragraph, verbatim>

Cross-ref: <same as Open entry>
```

---

## How to use this file

**When an issue is found** — prepend to **Open Issues** section with
today's date + `**Status:** Open` + one-paragraph description.

**When an issue is fixed** — append to **Resolved Issues** section
with the same title and date anchor + `**Status:** Resolved
YYYY-MM-DD` + `**Resolution:** PR #NNN`. Don't edit the Open entry
body; just flip its Status to `Resolved YYYY-MM-DD`.

**When an issue is a duplicate** — append a new entry in Resolved
section noting `**Resolution:** duplicate of YYYY-MM-DD <title>`;
flip Open entry to Superseded.

**When an issue is deferred knowingly** — leave it Open here but
also append a row to `TECH_DEBT.md` with cross-ref back.

## ISS-CLASSID-OGAR-DRIFT — 2026-06-20 (cont.) — RESOLVING (operator signed off; landed)
**Status:** RESOLVING — operator greenlit the realign (`AskUserQuestion`: "Realign to 0xDDCC", "Wire-compat now", "FMA = Health 0x09XX"). Landed D-OVC-1/2/4 on the jirak branch: `CLASSID_OSINT 0x0007 → 0x0700` (OSINT domain root), `CLASSID_FMA 0x0008 → 0x0901` (anatomy concept in Health, `0x0900` = Health root); minted `CLASSID_PROJECT = 0x0100` + `CLASSID_ERP = 0x0200` with `ReadMode::{PROJECT,ERP}` registered; NEW `contract::ogar_codebook` (wire-compat mirror, zero-dep — `ConceptDomain` / `canonical_concept_domain` / `classid_concept_domain` / `source_domain_concept` / `CODEBOOK` / `canonical_concept_id` / `LabelDTO::from_canonical`); `soa_graph::{PROJECT,ERP}` DomainSpecs. Drift guard test pins the shared `0xDDCC` ids; contract 710 default / 716 v2 green, clippy clean. **Dependency direction = (b) wire-compat (no OGAR↔contract dep);** the `u16` LE wire is the only contract. D-OVC-3 (cutover/version-gate audit of the *value* realign per `I-LEGACY-API-FEATURE-GATED`) remains; the classids are layout-preserving (a const value change, not a bit-layout reclaim), so no `ENVELOPE_LAYOUT_VERSION` bump. Closes when the PR merges.

## ISS-CLASSID-OGAR-DRIFT — 2026-06-20 — OPEN (needs operator sign-off)
**What:** merged `lance-graph-contract` classids drifted from OGAR `ogar-vocab`'s domain-encoded codebook (`0xDDCC`, `crates/ogar-vocab/src/lib.rs:1073` CODEBOOK + `:1163` `canonical_concept_domain`). `CLASSID_OSINT=0x0007` → `0x00` = OGAR *Reserved* domain (OSINT is `0x07XX`); `CLASSID_FMA=0x0008` → OGAR *OCR* block (FMA/anatomy is clinical → Health `0x09XX`). OGAR's own note (`lib.rs:1204-1212`): codebook id == `NodeGuid.classid` low u16, and `LabelDTO` "long-term belongs in lance-graph-contract." So contract + OGAR currently disagree on what `0x07`/`0x08` mean.
**Impact:** the contract↔OGAR↔q2 triangle has an inconsistent classid space; `canonical_concept_domain(id>>8)` mis-routes contract's OSINT/FMA; project/ERP un-minted.
**Fix (proposed):** `.claude/plans/ogar-vocab-contract-codebook-migration-v1.md` D-OVC-1..4 — host the codebook/`ConceptDomain`/`LabelDTO` in contract, classids follow `0xDDCC` (mint project `0x01XX`+ERP `0x02XX`; realign OSINT→`0x0700`, FMA→Health `0x09XX`). **Realigning merged OSINT/FMA rewrites canon (#557/#560 + CLAUDE.md canon block) → operator sign-off required** (plan §5). Origin: `CLASSID_OSINT=0x0007` minted from the early "OSINT is 0x0007" guess before ogar-vocab's `0xDDCC` layout was consulted.
