# ClassId × ClassView × ClassMethod — architectural reconciliation

Date: 2026-12-05
Status: DOCUMENTATION ONLY. Nothing in this document is implemented, allocated or decided by it.

Baselines: lance-graph at `main` 9abc87f34. OGAR at `main` d1057d8. OGAR branch `claude/reserve-global-families` adds one commit, OGAR#432 (open, not merged).

## How to read

Every factual statement carries a grade and a source.

| Grade | Meaning |
|---|---|
| VERIFIED-IN-CODE | Read in source at the stated `repo: path:line`. |
| DOC | Stated in a plan or knowledge document. The document's own status is given. |
| OWNER | Statement by the owner in this conversation, 2026-12-05. |
| AGENT | An assumption this session's agent made. Not authorized. |
| UNKNOWN | Not established. Stays UNKNOWN. |
| mapper-reported | Reported by a fact map, not re-read in full by the orchestrator. |

Source references are repo-relative and prefixed by repo: `lance-graph:` or `OGAR:`.

## Target architecture (OWNER, 2026-12-05)

![ClassId describes scope, ClassView describes concrete meaning](img/classid-classview-classmethod-target.png)

The owner's schematic. It is an additive API and naming clarification, not an address migration. Its principles: a concept is not a synonym for the full 32-bit address; ClassId is the class, permission and ON scope; Concept (`0000..EFFF`, what to show) and Method (`F000..FFFF`, what to do) are two meanings of the right half; global behaviour is an address property, not a separate registry; addresses stay immutable, and changed behaviour gets a new identity.

How each part of the schematic stands in today's code:

| Part of the schematic | Status today | Grade | Where |
|---|---|---|---|
| Left half = Domain:AppId = ClassId | Matches the flip plan; the code names it "canon concept" | DOC; VERIFIED-IN-CODE (name) | §1b, §1c item 4 |
| Right half `F000..FFFF` = Method | Implemented: `is_behaviour_lens` | VERIFIED-IN-CODE | §1b |
| Right half `0000..EFFF` = Concept | Not implemented as such: the half carries the APP render prefix and the `0x1000` V3 marker | VERIFIED-IN-CODE; DOC | §1c item 2 |
| OGAR / HotPlug → ClassView (structural semantics, compile time) | Implemented: `OgarAuthority`, `HOT_PLUG` consts, `resolve_hotplug` | VERIFIED-IN-CODE | §3a |
| ClassView → BindStore (semantic basis) | Implemented: `register` reads the basis through `ClassView::fields` / `lens_fields` | VERIFIED-IN-CODE | §2, §3b |
| BindStore → Quack / R2IL (bound executable behaviour) | Implemented. `lance-graph-mailbox-lanes/src/act.rs`: `BindStore::admit_routed` → Quack lowers WHEN, mask-RISC runs it → DT64 binds `reads` → `lance_graph_r2il::binding` runs DO as R2IL folds through mask-RISC under an execution permit → owner write-back | VERIFIED-IN-CODE | §3c |
| Global behaviour is an address property, not a registry | Holds for `is_behaviour_lens` and O2. Contradicted by the `FAMILIES` table of lance-graph#2315 and the list in OGAR#432 | VERIFIED-IN-CODE; AGENT (the tables) | §7 |
| Addresses immutable, changed behaviour = new identity | Implemented in DT64 (`BehaviourImmutable`, `AlgebraImmutable`, D5) | VERIFIED-IN-CODE | §3b |

## 0. Scope

This document allocates nothing. It removes, renames and registers nothing. It changes no type and no PR.

Its purpose is to recover why the address grammar works. It separates five things: established contract, history, implementation, owner decision, agent assumption.

## 1. Address grammar

### 1a. Grammar as stated by the owner

Grade: OWNER, 2026-12-05.

| Part | Width | Owner's reading |
|---|---|---|
| Domain | 8 bits | Left half, high byte. |
| AppId | 8 bits | Left half, low byte. |
| ClassId | 16 bits | Domain:AppId. Classification, scope, permission scope, ON scope. |
| ConceptId | 16 bits | Right half `0000..EFFF`. Structure, what to show. |
| ClassMethod | 16 bits | Right half `F000..FFFF`. Behaviour: ON, WHEN, DO. |
| ClassView address | 32 bits | The full id. |

Globality is address geometry. `F### :: F###` is a global ClassMethod. `ODOO :: F###` is an Odoo-bound ClassMethod.

### 1b. Where code and plans agree

| Statement | Grade | Source |
|---|---|---|
| "0701 is q2 as the OSINT appid". "within a domain the low byte is APPID space, not concept vocabulary". Human-readable `0x07 : 01 :: 1000` is `domain appid custom`. Stored `0x0701_1000`. "hi u16 = CANON (domain:appid)". "lo u16 = CUSTOM (marker/render, later the 64k dynamic classviews × bitmask)". | DOC, ACTIVE | lance-graph: `.claude/plans/classid-canon-custom-flip-v1.md` §0, lines 22-41 |
| `ClassidOrder` doc: "Which u16 half of a stored classid: u32 carries the CANON (`domain:appid` / concept) and which carries the CUSTOM (render prefix / the temporary 0x1000 V3 marker)". | VERIFIED-IN-CODE | lance-graph: `crates/lance-graph-contract/src/ogar_codebook.rs` (~line 440) |
| `CLASSID_ORDER = CanonHigh`. | VERIFIED-IN-CODE | lance-graph: `crates/lance-graph-contract/src/ogar_codebook.rs:464` |
| `compose_classid(canon, custom)`, `split_classid -> (canon, custom)`, `classid_canon`, `classid_custom`. | VERIFIED-IN-CODE | lance-graph: `crates/lance-graph-contract/src/ogar_codebook.rs` (~lines 470-510) |
| `classid_concept = classid_canon`. `classid_app_prefix = classid_custom`. | VERIFIED-IN-CODE | lance-graph: `crates/lance-graph-contract/src/ogar_codebook.rs:578`, `:566` |
| `is_behaviour_lens(classid) = split_classid(classid).1 >= 0xF000`. It tests the right half. | VERIFIED-IN-CODE | lance-graph: `crates/lance-graph-contract/src/class_view.rs:1053` |
| Behaviour is `class :: F###`. The left 16 bits are the class it applies on (ON, owned by the registering consumer). The right 16 bits, in `0xF000..=0xFFFF`, are the behaviour (DO). WHEN is supplied by `register`. OGAR assigns `0xF001..=0xF7FF`. Consumers use `0xF800..=0xFFFF`. `0xF000` is never assigned ("the class's own polyfill lens, the 0x020C_F000 precedent"). | VERIFIED-IN-CODE | OGAR: `crates/ogar-action-handler/src/dt64.rs` module doc (~lines 25-45) |
| Global behaviour addresses at `0xFFFF :: F###`: `POLYFILL_LENS = compose_classid(HARDCODED, 0xF000)`. | VERIFIED-IN-CODE | lance-graph: `crates/lance-graph-r2il/src/polyfill.rs:44` |
| `XLOG_LENS = compose_classid(HARDCODED_BEHAVIOUR, 0xF100)`. | VERIFIED-IN-CODE | lance-graph: `crates/lance-graph-xlog/src/lens.rs:33` |

Decisions recorded in D-DT64-7. The document's status line is "PROPOSED, docs only". Decisions D11''-D15'' are recorded as owner rulings, 2026-11-18. Grade: DOC, PROPOSED.

| Id | Text (quoted) | Line |
|---|---|---|
| D11'' | "Hardcoded behaviour is `0xFFFF :: 0xF###`: left side `0xFFFF` (domain `0xFF`, app `0xFF`), right side `0xF###` naming the behaviour." | 36 |
| D13'' | "DT64 is the delegate for registering behaviour classids for lance-graph-ogar, without asking ogar-vocab. Separation of concerns is hardcoded by address: the address range says which concern a behaviour belongs to." | 38 |
| D14'' | "Consumers still register behaviour through `0xF###` on the right side, under their own `Domain::AppId` on the left side." | 39 |
| D15'' | "Assigning behaviour classids to DT64 means assigning the concern with them: DT64 holds the registration authority for that range". | 40 |
| O2 | OGAR reserves `0xFFFF` / domain `0xFF`. Marked DONE (OGAR #365). Contract mirror `HARDCODED_BEHAVIOUR` plus a guard test. | 302 |
| O7 | Proposal table (§1a, lines 48-56): `F0__` relalg/mask-risc; `F1__` XLOG after promotion; `F2__` ONNX; `F3__` TensorFlow incl. TFLite; `F4__` SQL-specific; `F5__` Gremlin-specific; `F6__..FF__` reserved. "No implementation commitment for unmeasured operator families." Marked DECIDED at §1d, line 103. | 48-56, 103 |
| O8 | DECIDED. DT64 owns the `0xFFFF` authority. It is composed with OGAR's authority in the host / application assembly layer. It is never composed by a `lance-graph-ogar` → `lance-graph-dt64` dependency. | 104 |

All lines above refer to lance-graph's D-DT64-7 document.

### 1c. Terminology and contradictions (reported, not resolved)

**1. Second byte of the left half.** Two names are in use.

| Name | Source | Grade |
|---|---|---|
| "appid" | flip plan §0; D11'' ("app `0xFF`"); D14'' (`Domain::AppId`) | DOC |
| "concept slot" / "concept index" | lance-graph: `crates/lance-graph-contract/src/ogar_codebook.rs` module doc, lines 3-5 ("`0xDDCC` (DD = the domain high byte, CC = the concept slot"). OGAR: `docs/OGAR-CONSUMER-BEST-PRACTICES.md:41-51` ("hi u16: WHICH CONCEPT (DD = domain, CC = concept index)"). | VERIFIED-IN-CODE (module doc); DOC (OGAR) |

The flip plan says concept vocabularies exist "only in domains that have them" (project management, ERP, Health). Grade: DOC, ACTIVE. That the CC byte was read as a concept index before D-OSINT-APPID-NOT-CONCEPT (2026-07-02) is the agent's reading of the two sources above. Grade: AGENT.

**2. Right half.** The owner grammar reads `0000..EFFF` as ConceptId. Code reads the low half as CUSTOM, an APP render prefix.

- `render_classid(prefix, concept) = compose_classid(concept, prefix)`. Comment: "the #95 prefix table became the CUSTOM-half render catalogue (plan §4 P2)". Grade: VERIFIED-IN-CODE. lance-graph: `crates/lance-graph-contract/src/ogar_codebook.rs:406-412`.
- OGAR: "classid = concept(hi u16) ‖ APP(lo u16)". APP `0x0001` OpenProject, `0x0002` Odoo, `0x0003` WoA, `0x0004` SMB, `0x0005` Healthcare, `0x0007` Redmine. The temporary V3 marker `0x1000` sits in the same half. Grade: DOC. OGAR: `docs/OGAR-CONSUMER-BEST-PRACTICES.md:17-21,107-117`.

The right half therefore carries three readings today. See the table below.

| Reading of the right half | Value range | Grade | Source |
|---|---|---|---|
| APP render prefix | small values (`0x0001`..) | DOC | OGAR: `docs/OGAR-CONSUMER-BEST-PRACTICES.md:17-21,107-117` |
| Temporary V3 marker | `0x1000` | VERIFIED-IN-CODE | lance-graph: `crates/lance-graph-contract/src/ogar_codebook.rs` (~line 440) |
| Behaviour (ClassMethod) | `0xF000..=0xFFFF` | VERIFIED-IN-CODE | lance-graph: `crates/lance-graph-contract/src/class_view.rs:1053` |

The owner's ConceptId reading of `0000..EFFF` is not implemented as such. Whether the render-prefix reading is meant to be subsumed: UNKNOWN. The flip plan flagged exactly this at line 80 as a Phase-2 operator checkpoint: "the #95 table may become the CUSTOM-half render catalogue, or the appid byte subsumes it". Grade: DOC, ACTIVE.

**3. Where "Odoo" lives.** Three placements conflict.

| Placement | Source | Grade |
|---|---|---|
| Left: `ODOO :: F###` | owner example | OWNER |
| Left: consumer's `Domain::AppId` | D14'' | DOC, PROPOSED |
| Right: APP prefix `0x0002` = Odoo (render) | OGAR: `docs/OGAR-CONSUMER-BEST-PRACTICES.md:107-117` | DOC |

The D14'' / owner grammar and the render-prefix table contradict each other. Not resolved here.

**4. What "concept" names.**

- OGAR `docs/DISCOVERY-MAP.md:660-698`, D-CLASSID-CANON-HIGH-FLIP: "classid : u32 = [hi u16: canon concept][lo u16: APP/render prefix]". Concept is the hi half only. Grade: DOC.
- DT64 module doc: "A classid is a codebook lens: its field basis is the ClassView of its concept half ... A behaviour lens (right half 0xF###) is the exception: its basis is read by its FULL classid (ClassView::lens_fields, O9)". Grade: VERIFIED-IN-CODE. lance-graph: `crates/lance-graph-dt64/src/lib.rs` (~lines 49-58).
- In DT64's words the "concept half" is the left half. The owner grammar calls the left half ClassId and reserves ConceptId for the right half.

This is a terminology conflict. It is not a representation failure.

**History of the word "concept", as stated by the owner (OWNER, 2026-12-05).** "Concept" originally named the semantic content of the right-hand 16 bits. Over time the left 16 bits, and then the complete 32-bit identity, were also called a concept. Each usage reads as correct in isolation. Together they erase the compositional grammar.

| | Left 16 bits | Right 16 bits | Whole 32 bits |
|---|---|---|---|
| Original grammar (OWNER) | ClassId = Domain `DD` : AppId `AA` | ConceptId / Method `XXXX` | concrete ClassView identity |
| After the drift (as written in sources) | "canon concept" (`classid_concept`, `ogar_codebook.rs:578`; OGAR D-CLASSID-CANON-HIGH-FLIP, `DISCOVERY-MAP.md:660-698`; DT64 "concept half") | "custom" / render prefix / V3 marker / behaviour address (`classid_custom`, `render_classid`, `is_behaviour_lens`) | also called a concept |

The drift is visible in the sources at the canon-high flip (2026-07-02): the flip plan's own text keeps the original reading ("domain:appid" high, "later the 64k dynamic classviews" low), while the codebook docs and OGAR's DISCOVERY-MAP entry written the same day name the high half "canon concept". Grade: DOC for both sources; the identification of this as the point of drift is the agent's reading (AGENT).

**5. Left range `0xF000..=0xFFFF`.** `canonical_concept_domain` returns `ConceptDomain::Unassigned` for high bytes `0xF0..=0xFF`. There is no domain variant for that range. Only `0xFFFF` is reserved (O2). Grade: VERIFIED-IN-CODE. lance-graph: `crates/lance-graph-contract/src/ogar_codebook.rs:183-216`, mirrored in OGAR.

## 2. ClassId, ConceptId, ClassView, ClassMethod — precise distinctions

| Term | What exists | Grade | Source |
|---|---|---|---|
| `ClassId` (code) | `pub type ClassId = u16`. The 16-bit key used by `ClassView::fields(ClassId)`. Full ids pass as bare `u32` everywhere: DT64 `register(view, class: u32, ...)`, `ActionDef::object_class`, codegen `ClassMethods::classid: u32`. | VERIFIED-IN-CODE | lance-graph: `crates/lance-graph-contract/src/class_view.rs:54`, `:1061` |
| `ClassView` | A trait. `fields(ClassId) -> &[FieldRef]` gives the structure of a class. `lens_fields(lens: u32)` / `lens_fields_at` give the basis of a behaviour address read by FULL classid (O9). | VERIFIED-IN-CODE | lance-graph: `crates/lance-graph-contract/src/class_view.rs:1057`, `:1084`, `:1115` |
| ConceptId (code) | "Concept" means the canon (left) half: `classid_concept`. | VERIFIED-IN-CODE | lance-graph: `crates/lance-graph-contract/src/ogar_codebook.rs:578` |
| ConceptId (owner) | The right half `0000..EFFF`. | OWNER | this task's brief |
| `ClassMethod` | No such type exists. Three nearby things exist: (a) the behaviour address, a full `u32` whose right half is `>= 0xF000`; (b) `MethodId`, an entry inside a registered class (DT64); (c) `codegen_manifest::ClassMethods { classid: u32, methods: &[MethodSig] }`, a C++ signature-only manifest. | (a) VERIFIED-IN-CODE; (b) VERIFIED-IN-CODE; (c) VERIFIED-IN-CODE | (a) lance-graph: `crates/lance-graph-contract/src/class_view.rs:1053`; (c) lance-graph: `crates/lance-graph-contract/src/codegen_manifest.rs:73` |

On (c), the knowledge document `class-method-hotplug-existing-contracts.md` §2.2 says: "none is equivalent to the others". Grade: DOC.

**Behaviour address versus MethodId.** The DT64 module doc says: "its entries are the MethodIds inside it. A codebook item never gets a classid of its own." Grade: VERIFIED-IN-CODE. lance-graph: `crates/lance-graph-dt64/src/lib.rs` (~lines 49-58).

Two valid uses of the same store are observed.

| Use | Shape | Grade | Source |
|---|---|---|---|
| OGAR converter | One method per behaviour classid. `store.register(&bview, behaviour, schema, vec![binding])` with `behaviour = on :: arm`. | VERIFIED-IN-CODE | OGAR: `crates/ogar-action-handler/src/dt64.rs:846-848` |
| Lab method executor (foundry-parity-lab) | Many MethodIds under one class. `method_id(m,q) = MethodId((m<<8)|q)`. | VERIFIED-IN-CODE (lab crate) | lance-graph: `crates/foundry-parity-lab/src/method.rs` (`method_id`) |

## 3. Responsibilities

### 3a. OGAR × HotPlug × ClassView × WideFieldMask (structural, compile-time typed)

| Item | Statement | Grade | Source |
|---|---|---|---|
| HotPlug | `HotPlug { consumer, classids: &[u16], covered }`. `CapabilityAuthority::activate -> Activation`. `Activation::read_mode_for` and `register_law_for` fail closed. | VERIFIED-IN-CODE (trait); DOC (fail-closed, knowledge doc §1) | lance-graph: `crates/lance-graph-contract/src/hotplug.rs:722` |
| Authority | `impl lance_graph_contract::hotplug::CapabilityAuthority for OgarAuthority`. It calls `ogar_vocab::capability_registry::resolve_hotplug`. | VERIFIED-IN-CODE | lance-graph: `crates/lance-graph-ogar/src/lib.rs:567`, `:658` |
| Consumers with `HOT_PLUG` consts | `SAP_HOT_PLUG`, `ODOO_HOT_PLUG`; also lance-graph-sap tests, `ogar-rbac`, `ogar-osm`, tesseract-ogar. | VERIFIED-IN-CODE | lance-graph: `crates/lance-graph-glove-parity/src/basis.rs:33,40`; OGAR: `crates/ogar-rbac/src/plug.rs:48` |
| Consumer duty | Declare a `const HOT_PLUG` and one activation test. | DOC | OGAR: `.claude/knowledge/hotplug-consumer-migration.md` |
| Typed, not parsed | Activation keys on compiled `&[u16]` classid consts. COUNT_FUSE and mirror parity tests exist in lance-graph-ogar. | DOC (knowledge document) | lance-graph knowledge doc, `class-method-hotplug-existing-contracts.md` |

What HotPlug does not do: permission. Knowledge doc §2.5: "HotPlug.covered is capability availability. ClassView, WideFieldMask and OGAR declared ActionDef writes are neither permission nor approval. External DO continues through graph-flow-action-ogar::GatedOgarHandler / ActionInvocation::commit_via." Grade: DOC. `required_role` sits on the gate, not on the method. Grade: VERIFIED-IN-CODE. OGAR: `crates/ogar-action-handler/src/dt64.rs` doc, lines 58 and 112.

OGAR behaviour into DT64: `ogar-action-handler/src/dt64.rs` converts an `ActionDef` into a `MethodBinding`. It calls `resolve_hotplug` first (`TableRefusal::NotActivated`), takes arms from `ogar_vocab::arm_ledger`, and registers once per behaviour. Grade: VERIFIED-IN-CODE. OGAR: `crates/ogar-action-handler/src/dt64.rs:942`, `:848`. Consumer-domain behaviour therefore passes hotplug activation before registration.

### 3b. Quack × DT64 BindStore × R2IL (behavioural)

BindStore, in `lance-graph: crates/lance-graph-dt64/src/lib.rs`. Grade: VERIFIED-IN-CODE for the lines below.

| Operation | Line |
|---|---|
| `register` | 849 |
| `register_derived` | 861 |
| `declare_algebra` (binds a polyfill address; field_count = words, arity per word; immutable, D5) | 952 |
| `resolve` | 1108 |
| `method_ref(class, MethodId) -> Result<MethodRef, Refusal>` | 1176 |
| `Resolved::methods_on(field)` | 712 |
| `methods_touching` | 781 |

Unknown is a named `Refusal`, never empty (module doc, "UNKNOWN is never empty"). Grade: VERIFIED-IN-CODE.

Enumeration. The store keeps `classes: BTreeMap<u32, ClassEntry>` and `algebra: BTreeMap<u32, AlgebraLens>`, keyed by the full classid and therefore ordered by left half then right half (`lib.rs:807-810`). Its public queries are per class (`resolve`, `resolve_at`, `method_ref`, `words_used`), per field (`Resolved::methods_on`, `methods_touching`), reverse by word (`users_of(word) -> Vec<(classid, MethodId)>`, `lib.rs:1029`) and a count (`class_count`, `lib.rs:1042`). There is no public accessor for a classid range such as left half `>= 0xF000`; because the map is ordered, one would be an additive read over the existing store, not a second registry. Grade: VERIFIED-IN-CODE (read in full: the `pub fn` list and `lib.rs:1005-1050`). Whether any operation needs a range query: UNKNOWN.

Registry authority. Grade: DOC, CURRENT-CONTRACT. lance-graph: `.claude/knowledge/classid-on-do-call-shape.md:34-35`: "The BindStore is the registry. ... Do not propose a second one." Line 116: "Is a second authoritative registry allowed? No."

### 3c. Verified execution path (Quack / R2IL)

| Item | Statement | Grade | Source |
|---|---|---|---|
| Global algebra registration | `POLYFILL_LENS` is declared through `BindStore::declare_algebra`. `lens_fields` answers it. | VERIFIED-IN-CODE | lance-graph: `crates/lance-graph-r2il/src/polyfill.rs:44`, `:173` (doc), `:236` |
| Call sites of `declare_algebra` in `src/` | Four, each read: `crates/lance-graph-xlog/src/lens.rs:104-111` (`declare`, the XLOG address); `crates/cg-beh-probe/src/fixture.rs:194` and `crates/virtual-address-lab/src/grid.rs:383` (the polyfill address, lab fixtures); `crates/dt64-admission-probe/src/fixture.rs:164` (probe). No non-lab `src/` declares `POLYFILL_LENS`; tests do. The earlier list of two was a capped search result. | VERIFIED-IN-CODE (each hit read) | lance-graph: those paths |
| XLOG | Declares its address in `declare`. | VERIFIED-IN-CODE | lance-graph: `crates/lance-graph-xlog/src/lens.rs` |
| Method execution (lab executor; the mailbox act path below is the other) | `foundry-parity-lab`, `publish = false`. "DT64 binds behaviour and executes nothing." The executor admits the `MethodRef`, binds exactly the method's `reads` (`borrow_all`, line 229), and lowers the WHEN guard (SetExpr) through relalg once per binding (`run_with_program`, line 264). It keeps the mask-RISC `Program`. `run` executes only that program (`execute_into`). | VERIFIED-IN-CODE | lance-graph: `crates/foundry-parity-lab/src/method.rs:1-20`, `:229`, `:264` |
| R2IL procedures | Compiled Rust functions over `FoldDialect` (`select_lt`, `filter_lt`, `count`, `sum`, `group_sum`, `margin`, `is_null`, `in_u32`, ...). Each is a new provider build. `FoldDialect` invokes mask-RISC per terminal. | VERIFIED-IN-CODE | lance-graph: `crates/lance-graph-r2il/src/procs.rs` |
| Quack and DT64 guards | An admitted method's WHEN reaches Quack through `lance_graph_quack::set::lower_set`: the guard's set becomes a Quack filter, the guard's lanes are bound through DT64 over exactly the fields it names, Quack lowers, mask-RISC runs. Quack's `bind.rs` Binder is a separate table binder and is not on this path. | VERIFIED-IN-CODE | lance-graph: `crates/lance-graph-mailbox-lanes/src/when.rs:1-40` |
| Hotplug at execution | Neither executor consults hotplug / `OgarAuthority`. In `act.rs` (read in full) the reader `Scope` and the `ExecPermit` are supplied by the caller (`ActContext`), checked by `check_scope` and by R2IL's `run`; method discovery is `class.methods_on(field)` then `store.method_ref` (`act.rs:714-728`). The lab executor conjoins an IAM stand-in (gap G2). | VERIFIED-IN-CODE | lance-graph: `crates/lance-graph-mailbox-lanes/src/act.rs:109-120,285-299,714-728`; `crates/foundry-parity-lab/src/method.rs:14-16` |
| Quack ↔ BindStore link | Implemented in the mailbox act path: Quack lowers the admitted method's WHEN guard (step 2). Quack's own `bind.rs` Binder is a separate table binder. | VERIFIED-IN-CODE | lance-graph: `crates/lance-graph-mailbox-lanes/src/act.rs:1-25` |
| BindStore → R2IL | `lance_graph_r2il::binding`: `prepare` resolves once (`BindStore::admit`, `resolve_algebra`, effects to opcodes under `POLYFILL_LENS` or OGAR's R2IL fold reading), `run` executes the bound plan hot, requires an `ExecPermit` for the exact `MethodRef`. `binding_native.rs` keeps the finalized mask-RISC programs and runs only those. | VERIFIED-IN-CODE | lance-graph: `crates/lance-graph-r2il/src/binding.rs:1-60`, `crates/lance-graph-r2il/src/binding_native.rs:1-25` |
| Full ON / WHEN / DO / write-back | `act.rs`: (1) `BindStore::admit_routed`; (2) WHEN lowered by Quack, run by mask-RISC over lent columns; (3) operands bound through DT64 over `reads` only; (4) DO through `lance_graph_r2il::binding` with the guard mask as gate plane and an execution permit; (5) write-back through the owner's cycle-aware `MailboxSoA::write_row`; (6) changed columns become the next ON. | VERIFIED-IN-CODE | lance-graph: `crates/lance-graph-mailbox-lanes/src/act.rs:1-25` |

New primitive versus new composition.

- A new primitive is a new mask-RISC op, polyfill word or R2IL procedure. It is code plus a provider build. Polyfill words are positions in a compiled table. Procedures are Rust functions. Grade: VERIFIED-IN-CODE.
- A new composition is a `MethodBinding` (reads, guard SetExpr, effects) registered in BindStore. WHEN is lowered by Quack or relalg to mask-RISC; DO effects bind to existing polyfill words / R2IL opcodes. Grade: VERIFIED-IN-CODE (`lance-graph-mailbox-lanes/src/act.rs`, `lance-graph-r2il/src/binding.rs`; lab: `foundry-parity-lab/src/method.rs:264`).
- Consumer-domain compositions converted from OGAR `ActionDef`s pass through `resolve_hotplug`. Grade: VERIFIED-IN-CODE. OGAR: `crates/ogar-action-handler/src/dt64.rs:942`.
- Compositions registered directly in BindStore by lance-graph code do not pass through it. DT64 holds the authority per D13'' and D15''. Grade: DOC, PROPOSED.
- The executing path reads only `BindStore`, the `ClassView`, DT64 lanes, Quack/mask-RISC and R2IL (`act.rs` imports, lines 89-107, read in full); it names no ogar-vocab, lance-graph-ogar or hotplug item. So a composition registered in `BindStore` executes without passing through them. Grade: VERIFIED-IN-CODE for this path. Whether another path requires it: UNKNOWN.

## 4. Self-descriptive API

Every item in this section is a proposal, not implemented.

Requirement test applied: calls should read as the object speaking, not as narration.

Existing free functions: `classid_canon`, `classid_custom`, `split_classid`, `compose_classid`, `classid_concept`, `classid_app_prefix`, `classid_concept_domain(u32)`, `canonical_concept_domain(u16)`, `is_behaviour_lens(u32)`. Grade: VERIFIED-IN-CODE. lance-graph: `crates/lance-graph-contract/src/ogar_codebook.rs`, `class_view.rs:1053`. Calls read as narration, for example `canonical_concept_domain(classid_canon(id))`.

| # | Item | Label | Notes |
|---|---|---|---|
| 4.1 | One sealed extension trait in the contract, `ClassAddress for u32`, with `.class_id() -> u16` (left), `.domain() -> u8`, `.app_id() -> u8`, `.right() -> u16`, `.is_concept()`, `.is_method()`, `.is_global()`. It delegates to the existing const fns, so `CLASSID_ORDER` stays the single flip point. Call shape: `id.class_id()`. | proposal, not implemented | Additive. No width, layout or signature change. |
| 4.1 limit | Trait methods are not const on stable. Const declarations such as `XLOG_LENS` keep using `compose_classid`. | proposal, not implemented | Real limitation. |
| 4.1 risk | A trait on bare `u32` applies to every `u32`, not only classids. | proposal, not implemented | Stated risk. |
| 4.2 | A newtype instead of a trait. | not proposed | It breaks every `u32` signature: DT64 `register`, `ActionDef::object_class`, `ClassMethods::classid`, SoA key bytes. |
| 4.3 | `Domain::Global`: a new `ConceptDomain` variant for high bytes `0xF0..=0xFF`. | proposal, not implemented; candidate only | Needs OGAR and the contract mirror to change together (parity test). Necessity UNKNOWN: no failing operation found. `is_behaviour_lens` and the O2 reservation cover current uses. |
| 4.4 | `ClassMethods::global()`. | not proposed | `ClassMethods` is a signature manifest (knowledge doc §2.2). BindStore is the registry. A list would be a second registry (`classid-on-do-call-shape.md:34`). If a view over registered global behaviour is ever required, it is a query on BindStore. That requirement is not demonstrated. |

## 5. Gaps (demonstrated only)

| Id | Gap | Grade |
|---|---|---|
| G-a | Terminology. Left half is "concept/canon" in code and "ClassId (Domain:AppId)" for the owner. Right half is "custom/render" in code and "ConceptId/Method" for the owner. The representation works. The names drift. | DOC, VERIFIED-IN-CODE (see §1c) |
| G-b | Placement of apps. Render prefix (right) versus Domain::AppId (left). See §1c item 3. Already recorded as an open question at flip plan line 80 (Phase-2 checkpoint). | DOC |
| G-c | ~~Quack is not bound to BindStore.~~ WITHDRAWN: the mailbox act path lowers an admitted method's WHEN through Quack (§3c). The first draft searched only Quack's `bind.rs`. | VERIFIED-IN-CODE |
| G-d | ~~No production executor for BindStore methods.~~ WITHDRAWN: `lance-graph-mailbox-lanes` (`act.rs`) and `lance-graph-r2il` (`binding.rs`, `binding_native.rs`) execute admitted BindStore methods. DT64 itself executes nothing, by design. Both crates are `publish = false`. | VERIFIED-IN-CODE |

## 6. Compatibility constraints and falsifiers

| Constraint | Falsifier | Grade |
|---|---|---|
| `CLASSID_ORDER` stays the single flip point. Any new accessor routes through `split_classid`. | Flip `ClassidOrder` in a test. Every accessor result must change consistently. | DOC (derived from `ogar_codebook.rs:464`) |
| `is_behaviour_lens` semantics unchanged (right `>= 0xF000`). | Existing behaviour at `class_view.rs:1053`. | VERIFIED-IN-CODE |
| O2 reservation test `no_codebook_row_lands_in_the_hardcoded_behaviour_block` (OGAR) and the contract mirror stay green. | Those tests. | DOC |
| Integer widths, LE key bytes 0..4 = classid (`canonical_node`), and const declarations (`POLYFILL_LENS`, `XLOG_LENS`) keep compiling in const context. | Compilation. | VERIFIED-IN-CODE (`polyfill.rs:44`, `lens.rs:33`) |
| `0xFFFE` is OGAR's standing "unminted classid" probe. Anything that makes it resolvable breaks the meaning of those tests. | The tests below. | VERIFIED-IN-CODE |

`0xFFFE` references. OGAR: `crates/ogar-vocab/src/capability_registry.rs:144-145,751-752`; `crates/ogar-rbac/src/lib.rs:654-657`; adapters (python 486/626, csharp 518).

## 7. Reconciliation of lance-graph#2315 (merged) and OGAR#432 (open)

### What each change contains

| Change | Content | Grade |
|---|---|---|
| lance-graph#2315, merged 2026-12-05 | Added `lance_graph_contract::polyfill_family`: a reservation `0xF000..=0xFFFF`, a table `FAMILIES` (core `0xFFFF`, onnx `0xFFFE`, tflite `0xFFFD`), `admit`, `compose`, `FamilyRefusal`. Moved tract-harvest-probe `ONNX_LENS` from `0x0F00` to `0xFFFE_F000`. `Registry::build` refuses non-admitted entries. Also: plan Q1 text, STATUS_BOARD D-OCRL-0/-2, LATEST_STATE inventory row. Preserved, not modified, by this document. | DOC (PR content as reported in the outline) |
| OGAR#432, open, not merged | In ogar-vocab: `GLOBAL_POLYFILL_FAMILY_FLOOR`, `is_global_polyfill_family`, `GLOBAL_POLYFILL_FAMILIES` (core/onnx/tflite), `global_polyfill_family`. A reservation test (no `CODEBOOK` / `class_ids::ALL` row `>= 0xF000`; domain Unassigned for `0xF0..0xFF`) and a registration test. | DOC (PR content as reported in the outline) |

### Classification

| Class | Item |
|---|---|
| OWNER | Left half `0xF000..=0xFFFF` is reserved for global patterns. |
| OWNER | `0xFFFF :: F###` is the core polyfill space. It will not suffice for everything. |
| OWNER | Examples of global patterns: work time across ERP / Odoo / OpenProject, TensorFlow (~3800 concepts), doc-ir, askama, RBAC, tickets. |
| OWNER | Consumer-only concepts live below `0xF000` (zammad-rs, odoo-rs) and arrive via OGAR hotplug. |
| OWNER | lance-graph-internal behaviour is not routed through ogar-vocab. In return it is public, and access is decided by the consumer's RBAC. |
| OWNER | NSL and Quack register as BindStore methods. |
| OWNER | Reserved bits also exist in ogar-vocab and lance-graph-ogar, "including the public registration". |
| OWNER | "Do not assign something that you have no clue about, only document". |
| AGENT (unauthorized assumption) | onnx = `0xFFFE`, tflite = `0xFFFD`. |
| AGENT | `ONNX_LENS` move to `0xFFFE_F000`. |
| AGENT | The `FAMILIES` / `GLOBAL_POLYFILL_FAMILIES` tables and `admit`, as a second listing beside BindStore. |
| AGENT | The names `PolyfillFamily`, `FamilyRefusal`, `FAMILY_LENS`, `GLOBAL_FAMILY_FLOOR`, and the "family" / "floor" / "polyfill" vocabulary. |
| AGENT | The plan text "Q1 DECIDED" listing those numbers. |
| AGENT | Reading the expansion as overflow for `0xFFFF` only. |

### Actual contradictions

| # | Contradiction | Sources |
|---|---|---|
| i | `0xFFFE` collides with OGAR's unminted-probe convention. | OGAR: `crates/ogar-vocab/src/capability_registry.rs:144-145,751-752`; `crates/ogar-rbac/src/lib.rs:654-657` |
| ii | O7 already places ONNX at `0xFFFF :: 0xF2__` and TensorFlow / TFLite at `0xFFFF :: 0xF3__` (DECIDED, §1d). #2315 places them at left `0xFFFE` / `0xFFFD`. | lance-graph: D-DT64-7 document |
| iii | "Public registration" (OWNER) versus "BindStore is the registry" (CURRENT-CONTRACT, `classid-on-do-call-shape.md:34-35`). The agent's reading: "public registration" means the BindStore registration is public. Grade: AGENT reading. UNKNOWN until the owner confirms. | lance-graph: `.claude/knowledge/classid-on-do-call-shape.md:34-35` |

### Unverified

Whether the `0x0F00` lab address was in active use by any non-lab consumer. Only tract-harvest-probe was observed. Grade: UNKNOWN.

### Established and kept

- O2's `0xFFFF` reservation.
- `is_behaviour_lens`.
- BindStore authority (D13'', D15'').
- O7 and O8 decisions.
- The reservation of the left range as the owner stated it.

## 8. Inventory of assumptions introduced by the agent in this session

Grade: AGENT for every row.

| # | Assumption |
|---|---|
| 1 | onnx = `0xFFFE`, tflite = `0xFFFD`. |
| 2 | `ONNX_LENS` moved to `0xFFFE_F000`. |
| 3 | The `FAMILIES` / `GLOBAL_POLYFILL_FAMILIES` tables and `admit` as a second listing beside BindStore. |
| 4 | The names `PolyfillFamily`, `FamilyRefusal`, `FAMILY_LENS`, `GLOBAL_FAMILY_FLOOR`, and the "family" / "floor" / "polyfill" vocabulary. |
| 5 | The plan text "Q1 DECIDED" listing those numbers. |
| 6 | Reading the left-range expansion as overflow for patterns too large for `0xFFFF` only. |
| 7 | Proposing OGAR minting / hotplug for ONNX and TFLite. |
| 8 | Proposing `Domain::Global` as an enum variant without a demonstrated requirement. |
| 9 | Proposing `ClassMethods::global` as a list. |
| 10 | Presenting newtype versus extension trait as a choice before the compatibility analysis. |
