# LG flow × ON/WHEN/DO: one behaviour architecture for every execution model (map v1)

**Status:** PROPOSED / DOCS ONLY (2026-12-10). An architecture map written to be tested against.
Nothing is built. Every claim carries a grade: VERIFIED-IN-CODE (path:line, read first-hand at the
pin), CURRENT-CONTRACT (a doc or module comment states it; no running path shown), DECISION (the
owner, this session, quoted), WORKING-MODEL (reasoning, not measured), OPEN, UNVERIFIED, SUPERSEDED.
**D-ids:** D-LGF-0..6 (`STATUS_BOARD.md`).
**Pins:** lance-graph `4aecf935` (main, 2026-12-10); rs-graph-llm `148ec77`; z8run `aac056b`;
zammad-rs `8cd3939`; openproject-nexgen-rs `9433251`; tesseract-rs `2e3174f`; paperless-rs
`99062e6`; report-rs `a02b964`; pg_durable `examples/azure-functions` at its local checkout; Lance
crates `15.0.0` from the cargo registry.
**Owners this maps onto (no new owner):** D-CGMM-0 / EXO-155 (Codegraph → behaviour-lens
declarations → `MethodBinding`), D-XGP / EXO-95 (Rails / Odoo / SAP business parity), EXO-552
(transport contract), `.claude/plans/vrl-vector-openobserve-census-v1.md` (VRL, Vector,
OpenObserve), `.claude/plans/codegraph-behaviour-v1.md`.
**Linear:** every board reference is in §13 (checked through the Linear connector on 2026-12-10).
Read EXO-334, EXO-289 and EXO-471 before this map: they settle vocabulary it uses.
**Neighbours:** `.claude/knowledge/classid-on-do-call-shape.md` (ON :: DO, WHEN at register; read
before this map), `.claude/plans/ocr-lanes-registered-behaviour-v1.md` (operator lenses as
registered behaviour), `.claude/board/entries/2026-12-08-exo555-write-path-convergence.md`.

## 0. The map in one paragraph

Every foreign execution model (Azure Functions, n8n, Power Automate, PowerShell reporting, Vector /
VRL, OpenObserve, PRTG-style monitoring, Supabase, LangGraph, durable orchestration) is a front end
that lowers into one internal behaviour vocabulary. Below the front ends there is exactly one of
each: one vocabulary authority (`hotplug` → `ogar-vocab`), one method registry (DT64 `BindStore`),
one engine (`act` → R2IL / Quack / mask-risc folds), one addressing (DR: global → local, versioned
and replayable), one write path (`MailboxSoA` → `BatchWriter`), one store (Lance, immutable
versions). ON is the class (ClassView), DO is `0xF###`, WHEN is supplied at `register`. Triggers
(RAP `on modify` / `on save`) are not ON: they are LG flow's trigger tables, and `on modify` reduces
to a mask helper over dirty-row planes in DR position space. Hosts (z8run, an Azure Functions route
shim, an OTLP receiver, the Java process) are membranes that own no vocabulary and no registry.

## 1. Decisions recorded in this session (owner, quoted)

Provenance, not proof: each line records a direction the owner chose. Technical claims built on it
are graded separately below.

| id | decision (quoted, 2026-12-09/10) | consequence in this map |
|---|---|---|
| DEC-1 | "We don't want arrow buffer we want everything through Lance-graph and Lance-graph has polyfill and a working batch writer." | the Arrow-buffer handover is out (§9) |
| DEC-2 | "Nobody wants a direct lance writer if Lance-graph batchwriter mailboxsoa is the target" | one write path (§3.6); direct writers are deviations (§8) |
| DEC-3 | Paperless is "a different story": "the endgame is to use paperless tantivy pattern so that tantivy does the heavy lifting and Lance-graph could just use it as KV reference adjacent to pandas<>lucene pattern"; "upstream paperless-ngx is using tantivy"; during transcode Tantivy "might be overkill until everything is properly transcoded using LG PR #2000 Codegraph pattern" | Paperless search is Tantivy at parity; lance-graph holds a key beside it; the lancedb tables in `tesseract-paperless` are interim (§8) |
| DEC-4 | "Durable did a lot of back and forth, I don't want it to be the core for what Lance-graph needs to express for everyone" | the shared vocabulary lives in lance-graph; durable-rs is one consumer (§3, §10) |
| DEC-5 | "The idea for Durable-rs is to run azure functions, the durable later is easy" | Azure Functions is the first external projection; durable semantics come later (§10) |
| DEC-6 | "Check z8run and LG flow first as an intermediate projection, no need to duplicate" | z8run + LG flow are the projection; no new host (§5) |
| DEC-7 | "durable etc publish their internal lenses via hotplug.rs and ogar-vocab<>DT64, then internal registry and external execution model have separation of concerns" | §3.2 / §3.3 split |
| DEC-8 | WideFieldMask is "routing and mapping, similar to selectionvector x ERB fieldview ergonomics but for display and thinking equally (hence classview x widefieldmask could also work for F###" | one projection, four readers (§4.1) |
| DEC-9 | "On initially doesn't mean trigger, it means classview (on what class is it executed)" | ON = class; triggers are not ON (§4.2) |
| DEC-10 | "add the RAP trigger tables as lgflow" | trigger tables live in LG flow (§4.3) |
| DEC-11 | "on modify becomes a cute little helper for dirty rows"; "We already have presence planes" | §4.4, §6 |
| DEC-12 | MailboxSoA's idea is "(256^n) Paging over 256:256 (2 bytes address) — the same shape DR256 uses"; "1024 might be the minimum" | §6.1 |
| DEC-13 | "it's exactly DR concern to have a mapping global to local and have versioned replayable immutability for rows (duckdb dimension table pattern)" | §6.3: lane order vs DR order is a mapping, not a precondition |
| DEC-14 | Lance stable row ids "could be enabled but … we already have an immutable index order of the 64k soa rows over nodeguid" | our order is the authority; Lance row addresses are physical (§6.4) |
| DEC-15 | "the main point is that changes and or dirty through batchwriter become a cheap subscription"; record it "as something to expand on, not gospel to petrify against" | the `BatchWriter` cast record is the trigger feed (§4.5); a starting point, open to extension (EXO-583) |

## 2. Fact base (what the code says at the pins)

### 2.1 Write paths in lance-graph

- VERIFIED-IN-CODE. `MailboxSoA::cast_on_behalf(&self, writer: &mut BatchWriter<P>, moves:
  Vec<KanbanMove>, payload: P)` calls `writer.cast(self.mailbox_id(), moves, payload)`
  (`crates/cognitive-shader-driver/src/mailbox_soa.rs:804-811` `cast_on_behalf`, feature `with-planner`).
- VERIFIED-IN-CODE. `BatchWriter<P>` holds `board: BTreeMap<CastId, (MailboxId, Vec<KanbanMove>)>`,
  a delegation cache and `pending_payloads: Vec<(CastId, P)>`; it never inspects `P`
  (`crates/lance-graph-planner/src/batch_writer.rs:95-138`).
- CURRENT-CONTRACT (module doc, not a type). "`P` is a DESCRIPTOR — (mailbox, dirty row-range,
  cycle) — never owned delta bytes … the sink reads them through `NodeRowPacket::as_le_bytes` at
  flush time" (`batch_writer.rs:30-39`). The type is generic; nothing in code constrains `P` to
  that descriptor.
- CURRENT-CONTRACT, and stale. The module doc says "`cast()` itself has **zero production call
  sites**" and that the durability read side is unwired (`batch_writer.rs:12-20`). The first half is
  out of date. VERIFIED-IN-CODE at `4aecf935` (found in review): two library functions call
  `writer.cast` outside tests, `owner_adapter::emit_bootstrap_intent`
  (`crates/lance-graph-planner/src/owner_adapter.rs:100` `writer.cast`), used by
  `cycle_driver`'s cognitive pass over `MailboxFleet` (quarantined), and `restage_held`
  (`crates/lance-graph-supervisor/src/cycle_driver.rs:407` `restage_held`). `cast_on_behalf`, the
  target path, has no caller outside tests (`mailbox_soa.rs` tests, `ownership_preservation.rs`).
- VERIFIED-IN-CODE. The duplicate path: dt64-lance `MapLog` (`crates/lance-graph-dt64-lance/src/lib.rs:279`,
  `submit` `:615`, `try_submit` `:621`, `cast(…, payload: Vec<u8>)` `:634`) feeds the cycle writer;
  `LanceCycleWriter::build_batch` copies into a `FixedSizeBinaryBuilder`
  (`crates/lance-graph/src/graph/cycle_sink.rs:489` `build_batch`, builder at `:503`). It came in with lance-graph #1993
  (merged 2026-11-10) and was extended by #2238, #2283, #2284. On main it is not removed (29
  mentions in `src/lib.rs`; tests `map_log.rs`, `lane_values.rs`, `nightly.rs`), and no dt64 branch
  removes it.

### 2.2 Consumers' writes (census, 2026-12-09)

| repo | writes to | through lance-graph? |
|---|---|---|
| report-rs | no Lance write; `project_plan/store.rs` keeps JSON in memory or Postgres | n/a |
| paperless-rs | no Lance write; arrow `RecordBatch` feeds its Tantivy index (`paperless-search`) | n/a |
| tesseract-rs `tesseract-paperless` | **lancedb directly**: `merge_insert` in `store.rs:309` and `archive_meta.rs:761-776`, many `table.delete`; lance 14 / lancedb 0.41 | no |
| zammad-rs | JSON state files (`zammad-ticket/src/store.rs`: `base.json` + one record per committed write, fsync + rename) | n/a (reads via `pg-row`) |
| openproject-nexgen-rs | Postgres via sqlx (`op-db`, `PgMutationStore`) | n/a (reads via `pg-row`) |

### 2.3 Vocabulary, registry, lenses

- VERIFIED-IN-CODE. `HotPlug { consumer, classids: &[u16], covered: &[&str] }`
  (`crates/lance-graph-contract/src/hotplug.rs:54` `pub struct HotPlug`); `CapabilityAuthority` (`:722`); OGAR's
  `impl CapabilityAuthority for OgarAuthority` (`crates/lance-graph-ogar/src/lib.rs:567` `for OgarAuthority`).
- VERIFIED-IN-CODE. The erp precedent: test `the_erp_plug_reads_the_storage_class_and_resolves_the_seat`
  (`lance-graph-ogar/src/lib.rs:938`) — `commercial_document` `0x0202` plus the `erp_polyfill` seat
  `0x020C`; its doc says both must read "before the consumer may register its behaviour lens
  `0x020C_F000` in DT64".
- VERIFIED-IN-CODE. SAP is an alias table, not a seat: `lance-graph-sap/src/hotplug.rs:1-28` —
  "SAP behaviour is alias tables over the ERP table's methods on the `erp_polyfill` seat (`0x020C`),
  under the one ERP polyfill lens `0x020C_F000`"; `READING_PLUG` covers no capability;
  `sap_polyfill` `0x020D` is "minted but dormant".
- VERIFIED-IN-CODE. A behaviour lens is a classid whose right half is in `0xF000..=0xFFFF`
  (`is_behaviour_lens`, `class_view.rs:1053`); its basis is `ClassView::lens_fields(full classid)`
  (`:1084`), `None` must be refused, never fall back to the left half.
- VERIFIED-IN-CODE. **Gap:** `crates/lance-graph-dt64/src` has no reference to `hotplug`,
  `Activation` or `CapabilityAuthority`. The activation-before-lens order is stated in a test's doc
  comment only.
- VERIFIED-IN-CODE. `MethodBinding { id, sig_rev, name, on: WideFieldMask, when: Option<Guard>,
  reads: WideFieldMask, effects: Vec<Effect>, population, truth, demand }`
  (`crates/lance-graph-dt64/src/lib.rs:235-251` `pub struct MethodBinding`); the `on` doc comment reads "ON: the field positions
  whose change triggers the method" (`:241`). `ValueDemand::{MapOnly, Values}` (`:227`).
- CURRENT-CONTRACT. ON :: DO and WHEN-at-register; "the classid is already the answer to ON"; the
  `on` field is listed OPEN there (`.claude/knowledge/classid-on-do-call-shape.md` §2).
- DECISION (EXO-334, Done): "Lens is generic prose for classview / F### is behavioral arm / All
  behavior are migrated to methods, period." Every behaviour is a method addressed as
  `class :: F###`; the class view for that id is the reading the method uses. In this map "lens"
  means exactly that and nothing more. Open there: how `F###` numbers are assigned per class
  (append-only, never renumbered).
- DECISION (EXO-289, Done; OGAR #386): `F000` only for folds. Queries and derived values
  (Rails scopes, Odoo `_compute_`, read-only conditions) are `MethodBinding`s with `F000` effects
  behind HotPlug; writes, lifecycle steps, transactions and external calls are **never** `F000`:
  classified by one shared `EffectClass` (8 values, in `ogar-vocab`) and handed to the gate
  (`commit_via`) as an `ActionInvocation`. VRL stays read-only for good.
- DECISION (EXO-471, Backlog, 2026-11-26): identity is numeric end to end (`NodeGuid`; field =
  position in the registered class; no strings in the fabric). Item 6: `F###` with an empty left
  side is global behaviour. Item 7: "A consumer's own polyfill goes through `lance-graph-ogar` ↔
  `ogar-vocab`, using the plug-and-play pattern in `hotplug.rs`" — the same split as DEC-7.
  Revisions only append positions and may add behaviour, never change it.

### 2.4 Addressing and planes

- VERIFIED-IN-CODE. DR positions are `u16` (`MAX_RESERVED = 1 << 16`,
  `crates/lance-graph-dt64/src/dr.rs:154` `MAX_RESERVED`); `DR256_GLOBAL_X64` is "65,536 positions, 256 tiles of
  256" (`:121-128`); `tile_of(p) = p / 256` (`:89-91`). Tile claims are counted, not allocated
  (`RouteLog`, `Claim`, `:143-151`, `:213`). `LocalMap::local(global) -> u8` / `global(u8)`
  (`:627`, `:636`); `MapTable` (`:876`).
- VERIFIED-IN-CODE. Presence planes: "one bit per row, LSB-first, `u64` words (mask-RISC's plane
  order), tail bits past the lane's length zero"; `None` is refused, never "all present"
  (`crates/lance-graph-dt64/src/lane.rs:131-154` `PresenceSource`). Keyed by `LaneAddr { space: CoordSpace, … }`;
  `CoordSpace { population, coordinates }` (`:36-39`). Lent with lanes by `borrow_all_present`
  (`:701`). Mismatched row orders are refused (`LaneRefusal::CoordinateSpace`, `SelectionSpace`).
- VERIFIED-IN-CODE. `MailboxSoA<const N: usize>`, default capacity 1024 rows
  (`cognitive-shader-driver/src/mailbox_soa.rs:232`).

### 2.5 Lance 15 (registry source, read)

- VERIFIED-IN-CODE. `lance_select::RowAddrMask::{AllowList(RowAddrTreeMap), BlockList(RowAddrTreeMap)}`
  (`lance-select-15.0.0/src/mask.rs:27-29`).
- VERIFIED-IN-CODE. `_row_created_at_version`, `_row_last_updated_at_version`
  (`lance-core-15.0.0/src/lib.rs:33-35`), stored per fragment as version sequences
  (`lance-table-15.0.0/src/format/fragment.rs:468-473`).
- UNVERIFIED. Whether these columns require stable row ids on the dataset.

### 2.6 Projections that exist outside lance-graph

- VERIFIED-IN-CODE (z8run `aac056b`). Hook routes `/hook/{flow_id}` and `/hook/{flow_id}/{*path}`;
  only a deployed flow exposing that method and path matches (`crates/z8run-api/src/routes.rs:55-66`,
  `:1103-1117`). Auth types `none | bearer | basic | hmac`, anything else fails closed
  (`:911-976`). `http-out` answers through a oneshot keyed by trace id, under `hook_limits.timeout`.
  Nodes include `http_in`, `http_out`, `webhook_trigger`, `cron_trigger`, `timer`, `function`
  (template / static / pass-through), `text_splitter`.
- VERIFIED-IN-CODE. `text_splitter` `tokens` mode assumes 4 bytes per token
  (`z8run-core/src/nodes/text_splitter.rs:211-229`) and slices bytes; a chunk whose boundary splits a
  multi-byte UTF-8 character fails `from_utf8` and is silently dropped.
- VERIFIED-IN-CODE (rs-graph-llm `148ec77`). graph-flow is hosted as a z8run node
  (`crates/graph-flow-lance/src/z8run.rs`, module doc); `graph-flow-action` is the hard gate
  (`dispatch_via`), `graph-flow-action-ogar` uplinks OGAR's `CapabilityExecutor`. No `HotPlug`,
  `CapabilityAuthority`, `BindStore` or `F###` reference anywhere in rs-graph-llm.
- VERIFIED-IN-CODE (zammad-rs `8cd3939`). `rails-polyfill` implements Rails / ActiveRecord semantics
  once, naming no application; `rails-f000` transposes Rails scopes onto the F000 polyfill lens
  (named verdict, ordered effects → DT64 `BindStore` + R2IL plan).
- VERIFIED-IN-CODE. `ExternalMembrane { project, ingest, subscribe }`
  (`crates/lance-graph-contract/src/external_membrane.rs:167-193` `trait ExternalMembrane`); its signatures carry retired V3
  vocabulary (`ShaderBus`, CollapseGate, `UnifiedStep`).
- VERIFIED-IN-CODE. pg_durable's only Azure Function, `chunk_text`: `function.json` = `httpTrigger`
  (POST, `authLevel: function`, route `chunk_text`) + `http` out bound to `$return`; `host.json`
  version 2.0, extension bundle `[4.*, 5.0.0)`; Python handler validates, tokenises with
  `cl100k_base` (whitespace fallback), cuts overlapping windows, returns JSON. Called by `df.http()`
  with `x-functions-key`.

## 3. The architecture (WORKING-MODEL unless a row says otherwise)

| layer | holds | home | owns no |
|---|---|---|---|
| 3.1 front ends (T3, names only) | each dialect's definitions, lowered at compile time (Codegraph #2000 / `rails-f000` pattern), never interpreted at run time | per dialect | registry, rows, byte positions |
| 3.2 vocabulary | concepts, capability names, read modes | `hotplug` → `ogar-vocab` (`CapabilityAuthority`) | methods |
| 3.3 registry | methods at `class :: F###` (ON × WHEN × DO; EXO-334); `F000` effects only for folds, writes and calls classified by `EffectClass` and handed to `commit_via` (EXO-289) | DT64 `BindStore`, only | scheduling |
| 3.4 LG flow | authoring (graphs → `register` calls), trigger tables, scheduler | LG flow (home OPEN, O-6) | methods, rows |
| 3.5 engine | `act` → R2IL / Quack / mask-risc folds over lent lanes | DT64 + Quack | state between cycles |
| 3.6 writes | intents → one sealed write per cycle | `MailboxSoA` → `BatchWriter` | — |
| 3.7 addressing | global → local, versioned, replayable | DR (`RouteLog`, `MapTable`, frames) | values |
| 3.8 store | immutable versions | Lance | authority over order |
| 3.9 membranes | `ingest` / `project` / `subscribe`; triggers, HTTP, auth, vault, editor, process boundary | z8run, Azure Functions route shim, OTLP receiver, lgj-abi for Java | vocabulary, registry |

Separation of concerns (DEC-7): the internal registry (3.2 + 3.3) does not know which external
model (3.9) triggered a call; an external model resolves an `Activation` and dispatches by classid.

## 4. ON / WHEN / DO and the trigger

### 4.1 One projection, four readers (DEC-8)

| reader | ClassView supplies | WideFieldMask selects |
|---|---|---|
| display (a2ui, askama `FieldView`) | names, order, template | which fields render |
| RBAC | the surface | surface ∩ role mask (absent from the wire, not hidden) |
| thinking (`act`, folds) | the basis lanes are bound by | `reads` |
| behaviour (`F###`) | `lens_fields` | effects map out (write set) |

Two axes are kept apart: WideFieldMask selects **fields**; a row mask (population mask, gate plane,
presence / live / dirty plane) selects **positions**. A step is one fold over their product. Fan-out
(LangGraph `Send`, n8n split) is a row mask over one binding, not N runs.

### 4.2 ON is the class (DEC-9)

ON = the classid's left half, read through its ClassView. Not a trigger. The `MethodBinding.on`
field's doc comment ("the field positions whose change triggers the method") is trigger content
under the name ON — see O-1. Earlier statements in this session that took `on` as the trigger are
SUPERSEDED (§9).

### 4.3 Triggers are LG flow's trigger tables (DEC-10)

| concern | answers | home |
|---|---|---|
| ON | which class | classid left half; DT64 |
| DO | which behaviour | `0xF###`; DT64 `BindStore` |
| WHEN | whether it applies (guard; Kleene allowed, #2132) | supplied at `register`; DT64 |
| trigger | when the scheduler asks at all: which field changes, which phase | LG flow trigger table rows `(field mask, phase) → ON::DO classid` |

LG flow authors triggers and schedules them; it calls the classid. It keeps no copy of methods.
A field → methods index inside LG flow is allowed only as a cache rebuilt from the trigger table.

### 4.4 `on modify` as a helper over dirty rows (DEC-11)

WORKING-MODEL. `on modify { fields }` is WHEN lifted to the delta between version v and v+1, asked on
every new version: a subscription to the derivative. It splits into two stages of different cost:

1. trigger (LG flow): a row is selected when it is dirty and the fields written to it meet the
   trigger mask — mask only, `ValueDemand::MapOnly`. `written_fields` means the fields written to
   that row in this cycle, never a cycle-wide union: with a union, a trigger on `f` would select a
   row where only `g` was written. The dirty plane alone has no field dimension, so the row rule
   needs one of: (a) one dirty plane per field that some trigger mask names, (b) per cast, the
   writing method's write set (known at `register`) applied to the rows that cast touched, or
   (c) every dirty row, followed by a separate check that a trigger field was written to that row.
   An ordinary WHEN guard cannot do this check: `MethodBinding.when` may be `None`, and a guard reads
   values, not write information. (c) therefore needs per-row write information anyway, and the
   trigger stage is no longer mask-only.
   OPEN (O-15); (b) needs no new plane and is the working lean;
2. WHEN (DT64): the guard over values, on the selected rows only.

Phases (from RAP): `on modify` runs inside the cycle on intents; `on save` runs at the seal over the
cycle's accumulated dirty set. The seal belongs to the one writer (3.6), not to the scheduler.

Derived edges: a method's write set is known at `register`, so "A's write set ∩ B's trigger mask ≠ ∅
⇒ B may follow A" is known before anything runs. LG flow's graph is then derivable from
registrations; authored edges compile to the same rows.

### 4.5 The cast record is the subscription feed (DEC-15, EXO-583)

DECISION, explicitly a starting point and not a fixed contract. It records the current direction
so that later work extends it; it is not a constraint to hold later designs against. Anything
below may be widened, split or replaced when a measured need or a new consumer shows it falls
short.

What already exists (VERIFIED-IN-CODE / CURRENT-CONTRACT at `4aecf935`, read in full in
`crates/lance-graph-planner/src/batch_writer.rs`):

- `BatchWriter::cast(on_behalf, moves: Vec<KanbanMove>, payload: P)` records intended kanban moves
  ahead of any storage write and is never refused ("melden macht frei"; test
  `casting_is_fire_and_forget_and_stacks_freely`). Stacked casts are stacked intent records.
- The payload is, by module-doc contract (`.claude/v3/INTEGRATION-PLAN.md` Addendum-6), a
  descriptor `(mailbox, dirty row-range, cycle)`, never bytes; the sink drains eagerly and reads
  the live rows at flush, so stacked casts on a row coalesce (last state wins, move order kept).
  Addendum-7 removed the refusal Addendum-6 had; Addendum-8 put coherence on the read side
  (`temporal.rs`).
- The kanban advance is not done by the writer: `cycle_driver::collect_casts` seals the first move
  per owner per cycle and holds the rest; `persist_sink::recover_and_apply` applies it with
  `try_advance_phase` after the seal.

The direction: a change subscription costs nothing extra because the cast record already carries
it. A trigger row `(field mask, phase) → ON::DO` is evaluated against cast records:

- **on modify** = at the cast: trigger mask ∩ the writing method's write set (known at
  `register`), over the cast's row range. This is O-15's option (b); no new plane is needed.
- **on save** = at the seal, over the casts the seal collected.
- touched vs changed: a cast records writes, so the feed reads as **touched**; "changed" is a WHEN
  guard over values on the selected rows (O-2, EXO-578, still open).

Known limits today, each a place to expand rather than a rule:

- the descriptor is a doc contract only; `P` is generic and no type carries a row range or a
  write set yet;
- the read side (`deinterlace`, durability observation) has no production caller;
- `cast_on_behalf` has no caller outside tests (§2.1);
- at most one move per owner is sealed per cycle; triggers that chain inside one cycle are deferred
  to the next.

REVISIT WHEN (any of): a consumer needs per-field change history the cast record cannot carry; a
measured trigger evaluation leaves the nanosecond fold; a trigger must see another owner's casts
inside the same cycle; the read side lands and offers a cheaper feed.

## 5. External projections (dialects)

Rule (SAP precedent, §2.3): a dialect is an **alias table** onto shared concepts and lenses; it gets
its own seat only when it brings behaviour nothing else has. A dialect's semantics are implemented
once, as methods at `class :: F###` (EXO-334), the way `rails-polyfill` carries Ruby's. Per
EXO-289 a dialect's *folds* (filters, groupings, derived values) lower to `F000`; its *actions*
(HTTP calls, writes, lifecycle steps: an Azure Functions `http` output, a Power Automate action, an
n8n HTTP Request node) are never `F000` — they are `EffectClass`-classified and go through
`commit_via` as an `ActionInvocation` (whether that is the only carrier is EXO-291, open).

| dialect | lowers onto | first fact needed | status |
|---|---|---|---|
| Azure Functions | trigger + bindings → membrane + method `reads` / effects; handler body → transposed via the ruff harvest | `chunk_text` (§2.6) | first worked projection (D-LGF-4) |
| z8run native nodes | words under lenses, or retired | node census at `aac056b` | OPEN (O-8) |
| n8n | nodes / connections / expressions → LG flow authoring | not read | UNVERIFIED |
| Power Automate | Logic Apps workflow definitions (`runAfter`, branches, expressions) → LG flow + WHEN | not read | UNVERIFIED |
| PowerShell reporting | pipelines → folds (`Where-Object` mask, `Group-Object` / `Measure-Object` terminals) | not read | UNVERIFIED |
| Vector / VRL | `lance-graph-vrl` (read / rename / filter subset), frozen `F000` words | `vrl-vector-openobserve-census-v1.md` | in progress there |
| OpenObserve | owns the certified record; lance-graph keeps the gold copy (census plan §0a) | census plan | DECISION there |
| OpenTelemetry / PRTG-style | intake as rows through 3.6; sensors / thresholds / dashboards / export as **read folds** | not read | UNVERIFIED |
| Supabase (`lance-graph-callcenter`) | `ExternalMembrane` verbs | §2.6 | verbs right, types retired |
| LangGraph / graph-flow | Pregel: channel = field lane, node = method, subscription = trigger row, conditional edge = WHEN, super-step = cycle, checkpoint = Lance version, `interrupt` = WHEN on a field only `ingest` sets | §2.6 | WORKING-MODEL |
| SAP S/4HANA / RAP | CDS ≈ ClassView; annotations ≈ WideFieldMask readers; `determination on modify` / `validation on save` ≈ trigger rows + phases; `action` ≈ DO; `side effects` ≈ write mask read by display; feature control ≈ per-field masks; clean core ≈ hotplug + `F###`; ACDOCA ≈ fold, no stored totals | general knowledge, not read here | WORKING-MODEL |
| Java (`lance-graph-java`) | T3 names only (classid, capability names, versions) via the same `Activation` | `.claude/knowledge/membrane-tiers.md` T3 row | CURRENT-CONTRACT |

Not taken from S/4HANA: draft tables (a second copy of the record), the update task (a deferred
second writer), number-range buffers (separate mutable state), BOPF.

## 6. Planes in DR space

### 6.1 Geometry (DEC-12, §2.4)

VERIFIED-IN-CODE for both layouts; WORKING-MODEL for their identity. A DR256 position `p` is
`page = p >> 8`, `slot = p & 0xFF`. In a presence-format plane (LSB-first `u64`), page `P` is words
`4P .. 4P+4` and slot `s` is bit `s % 64` of word `4P + s / 64`. The full space is 1024 words
(8 KiB); `MailboxSoA`'s default 1024 rows are 4 pages / 16 words. The 256:256 paging is a view over
the flat plane, no conversion.

### 6.2 The dirty plane

WORKING-MODEL. Presence answers "is there a value", so presence alone catches inserts (0→1) and
deletes (1→0), never updates (1→1). The dirty plane is one more plane of presence shape, in DR
global order, set by the one writer for the positions it touched in the cycle ("touched" semantics,
no value read) and cleared at the seal. A page-level summary (256 bits per 65,536 positions, or the
OR of each page's 4 words) lets the cascade skip clean pages whole: cost follows the change, not the
capacity.

### 6.3 Lane order versus DR order (DEC-13)

DR owns the global → local mapping, versioned and replayable (`RouteLog`, `RouteVersion`,
`MapTable`, frames). One dirty plane in DR global order serves every source; a source reads its rows
through the map at the frame's version. The `CoordinateSpace` / `SelectionSpace` refusals stop a
plane being read in another space without the map; they are not a precondition. The inversion
materialises only the pointer table (CLAUDE.md zero-copy rule).

### 6.4 Lance's own masks (DEC-14, §2.5)

Our immutable order over NodeGuid is the authority; Lance row addresses are physical and move on
compaction. `RowAddrMask` and the row-version columns are an outside cross-check reached by mapping
back to DR positions, never the source. Stable row ids are not needed for this map.

## 7. Open decisions (owner rulings needed)

| id | question | why it matters |
|---|---|---|
| O-1 | `MethodBinding.on`: rename, move to LG flow, or remove? Changing it changes every binding digest | DEC-9 makes its doc comment wrong |
| O-2 | trigger semantics: **touched** (in the write set; RAP behaviour; no value read) or **changed** (value differs; reads values) | shapes the trigger row and the dirty plane |
| O-3 | phases: exactly `modify` and `save`? does `save` see the accumulated set only? | scheduler and seal contract |
| O-4 | enforce activation before lens registration in DT64 (by mechanism, not convention) | DEC-7 holds only by convention today (§2.3 gap) |
| O-5 | who mints each seat and picks its `F###` number; per-concept seats with dialect alias tables (SAP precedent) confirmed? | prevents N parallel vocabularies |
| O-6 | where LG flow lives: a new lance-graph crate, or graph-flow (rs-graph-llm) moving / projecting in | 3.4 has no home |
| O-7 | graph-flow's `dispatch_via` → `CapabilityExecutor` route: becomes the lens execution path, or retires | two ways to reach one capability otherwise |
| O-8 | z8run native nodes: words under a z8run seat's lens, or retired | no second vocabulary |
| O-9 | the dirty plane's owner is `MailboxSoA`; its lifetime is one cycle; the page summary is a plane or computed | §6.2 |
| O-10 | `ExternalMembrane` signatures need the V3 reading before anything builds on them | §2.6 |
| O-11 | durable-rs probes that measured `MapLog` / `LanceCycleWriter` (§8): strike or regrade | DEC-2, DEC-4 |
| O-12 | `MapLog` / `LanceCycleWriter` in lance-graph: removal is stated by the owner, not on main (§2.1) | DEC-2 |
| O-13 | is `commit_via` + `ActionInvocation` the only carrier for a dialect's external calls? (EXO-291) | every action row in §5 |
| O-14 | the dirty plane needs a version witness: a gate plane has none today (EXO-503) | T-S1 / T-D1 |
| O-15 | the row rule for a field trigger: per-field dirty planes, per-cast write sets, or every dirty row plus a separate write check (§4.4) | DEC-15 takes per-cast write sets as the starting point (§4.5); the others stay available if it falls short |
| O-16 | the two direct `BatchWriter::cast` callers (`emit_bootstrap_intent`, `restage_held`): route them through `cast_on_behalf`, or keep them as named exceptions | T-W2b; without it T-W2 can pass while they bypass the target path |

Already decided elsewhere, so not open here: the hotplug split (EXO-471 item 7, DEC-7); "lens" =
class view, behaviour = method at `class :: F###` (EXO-334); `F000` for folds only (EXO-289);
absent = presence bit 0 with value 0 (EXO-294). O-4 is only the enforcement by mechanism; O-5's
numbering question is EXO-334's open item.

## 8. Known deviations from the target (not fixed here)

- `MapLog` → `LanceCycleWriter` is a second writer beside `BatchWriter` (§2.1).
- `tesseract-paperless` writes lancedb directly (§2.2); interim under DEC-3; its `store.rs:8-17`
  comment argues for lancedb, which conflicts with DEC-3's endgame.
- durable-rs probes drive the duplicate path: `probes/d2r-restart/tests/deferred_capture.rs`
  (`MapLog::create`, `LanceCycleWriter::open`), `authority.rs`, `commit_point.rs`. Its measured
  ledger (docs 11 / 12, rows A–D) measures that path, not `BatchWriter`.
- paperless-rs `docs/PAPERLESS-NGX-TRANSCODE-PLAN.md` §5c ("native Tantivy, fed from Lance rows";
  `ArrowDoc` reading `&str` into the Arrow buffer Lance returns) carries the Arrow-buffer handover
  pattern DEC-1 excludes. Out of scope; recorded only.
- z8run gaps for `chunk_text` parity: no `function` (`x-functions-key`) auth type; URL shape
  `/hook/{flow_id}/…` vs `/api/{name}`; approximate tokenisation; the UTF-8 chunk drop (§2.6).

## 9. Corrections and supersessions in this session

| statement | status |
|---|---|
| a probe arm transferring Arrow buffers (durable-rs D′) | SUPERSEDED by DEC-1; removed in durable-rs #16; lance-graph #2335 struck the passages in #2333 |
| durable-rs docs 11 / 12: "the measured path is `MapLog`, not `BatchWriter`" | correct as a description (durable-rs #17); the measurement itself is off-target (O-11) |
| `on` as the field-change trigger; "keep `on` as the trigger" | SUPERSEDED by DEC-9 |
| "a trigger table in LG flow would be a second registry" | SUPERSEDED: it rested on `on` being the trigger table |
| "the dirty range is already in the cast descriptor" | corrected: it is CURRENT-CONTRACT in the module doc; `P` is generic in code (§2.1) |
| "plane equivalence holds only where lane order = DR order" | SUPERSEDED by DEC-13: DR maps between them |
| "Lance stable row ids needed for change tracking" | not needed (DEC-14) |

## 10. Plan (order; each step gated on the previous one's test)

| step | D-id | what | gate (§11) | owner |
|---|---|---|---|---|
| 0 | D-LGF-0 | this map | — | this PR |
| 1 | — | owner rulings O-1, O-2, O-3, O-5, O-6 | none can be derived from code | owner |
| 2 | D-LGF-1 | activation → lens registration gate in DT64 | T-L1, T-L2 | DT64 / OGAR |
| 3 | D-LGF-2 | plane geometry test + dirty-plane cascade probe | T-P1, T-P2, T-P3, T-NS | DT64 |
| 4 | D-LGF-3 | LG flow trigger table + scheduler (authoring compiles to `register`) | T-F1, T-F2, T-F3 | O-6 decides |
| 5 | D-LGF-4 | Azure Functions `chunk_text` through z8run as the first external projection | T-Z1, T-Z2, T-Z3 | z8run seam |
| 6 | D-LGF-5 | dialect alias tables: VRL (existing), PowerShell reporting, then Power Automate / n8n on LG flow | T-A1 | D-XGP / census plan |
| 7 | D-LGF-6 | durable semantics on the LG flow seat; durable-rs regraded as a consumer | T-W1, T-W2, T-W2b; and O-16 decided (the direct callers converge behind `cast_on_behalf`, or stay as named exceptions the owner approved) | EXO-552 / durable-rs |

OpenTelemetry / PRTG-style projections come after step 6 as read folds; Java rides at T3 throughout.

## 11. Tests this map can be checked against

Each test names what makes it fail and, where it is a guard, what keeps it silent.

| id | assertion | how to check | fails when | stays silent when |
|---|---|---|---|---|
| T-W1 | no consumer writes Lance except through `MailboxSoA` → `BatchWriter` | census: `grep -rn --include=*.rs -e merge_insert -e lancedb::connect -e Dataset::write -e Dataset::commit -e create_table -e '.delete(' -e '.add(' -e '.update(' <consumer>/crates` (fixed strings, one `-e` each, so the command works copied from source or rendered), then Read each hit (the last three also match non-Lance calls; reading decides) | a hit outside the interim allow-list (today: `tesseract-paperless`) | the only hits are allow-listed |
| T-W2 | the target path `MailboxSoA::cast_on_behalf` has a production caller | count non-test callers of `cast_on_behalf` only; today 0. Direct `BatchWriter::cast` callers (today 2, §2.1) are counted separately and do not satisfy this test | `cast_on_behalf` count stays 0 after D-LGF-6 | — |
| T-W2b | direct `BatchWriter::cast` callers converge or are named | list non-test callers of `BatchWriter::cast` other than `cast_on_behalf`; today 2 (`owner_adapter::emit_bootstrap_intent`, `cycle_driver::restage_held`, §2.1). Both already cast on behalf of an explicit owner. Whether they move behind `cast_on_behalf` or stay as named exceptions is OPEN (O-16) | a direct caller not in the named list | the only direct callers are named |
| T-W3 | no second writer in lance-graph | `MapLog` / `LanceCycleWriter` usage outside tests and labs | O-12 ruled and a use remains | removed |
| T-L1 | registering a behaviour lens without its seat's `Activation` is refused | new DT64 test: register `0x____F000` with no activation | today accepted (gap) | refused after D-LGF-1 |
| T-L2 | with the activation, registration succeeds | same test, activated seat | refused | accepted |
| T-O1 | the `on` doc comment matches O-1's ruling | Read `lance-graph-dt64/src/lib.rs:241` | still says "triggers" after O-1 | matches |
| T-P1 | page `P` ↔ words `4P..4P+4`, slot `s` ↔ bit `s % 64` of word `4P + s/64` | unit test over a presence-format plane, all 256 slots of two pages | any position mismaps | — |
| T-P2 | the cascade's cost follows dirty rows, not capacity | probe: k dirty rows in 65,536 reads ≤ page words + k pages' 4 words | reads grow with capacity | reads constant at fixed k |
| T-P3 | presence alone misses updates; the dirty plane catches them | probe: update a present value | dirty plane unset | — |
| T-S1 | the dirty plane does not outlive the seal and is never persisted | after seal: plane zero; no plane column in any Lance schema | non-zero or persisted | cleared |
| T-D1 | replay: same `RouteVersion` + `MapTable` ⇒ same local selection | existing `lance-graph-dt64/tests/dr.rs` plus a dirty-plane case | different rows | same rows |
| T-F1 | LG flow keeps no second trigger list | rebuild the index from trigger rows; compare | differs | equal |
| T-F2 | derived edge fires | A writes field f, B's trigger mask has f | B not scheduled | — |
| T-F3 | derived edge stays silent | A writes g, B's trigger mask lacks g | B scheduled | not scheduled |
| T-Z1 | `chunk_text` parity | the same request corpus to the Python handler (called directly) and the z8run flow; diff the JSON | any difference not listed as accepted | identical |
| T-Z2 | `authLevel: function` honoured | three requests: no `x-functions-key`, a wrong key, the right key | missing or wrong key accepted, or right key refused | only the right key is accepted |
| T-Z3 | no silent chunk loss on multi-byte text | input with a multi-byte character on a chunk boundary | content missing | ASCII input unaffected |
| T-A1 | two dialects converge | an n8n HTTP Request node and an Azure Functions `http` binding resolve to one capability | two capabilities | one |
| T-NS | no millisecond result | every probe above reports ns (µs for a batch) | an ms number | — |

## 12. Not read in this session (do not cite this map for them)

n8n, Power Automate / Logic Apps, OpenTelemetry, PRTG and Supabase realtime sources; SAP RAP / CDS
documentation (the §5 row is general knowledge); `lance-graph-java`; `foundry-parity-lab/src/method.rs`
in full; whether any `LaneSource` keeps its lanes in DR route order; whether Lance's row-version
columns require stable row ids; `graph-flow-kanban` internals.

## 13. Linear board references (team Exo-red, checked 2026-12-10)

Linear is coordination; this file and the code are canonical. Each row names where a topic lives on
the board. "new" = filed with this map.

### 13.1 Decisions recorded here (project `lance-graph · Decisions`, P-EXO-11)

| issue | covers | map |
|---|---|---|
| EXO-573 (new) | ON is the class view; field-change triggers are LG flow trigger tables | DEC-9, DEC-10, §4.2–4.3 |
| EXO-574 (new) | one write path: `MailboxSoA::cast_on_behalf` → `BatchWriter`; no direct Lance writer, no Arrow-buffer handover | DEC-1, DEC-2, §2.1, §8 |
| EXO-575 (new) | paperless endgame: Tantivy + a lance-graph key beside it; direct lancedb tables interim | DEC-3, §2.2 |
| EXO-576 (new) | durable-rs is a consumer, not the core; lenses published via hotplug + ogar-vocab ↔ DT64; LG flow + z8run project | DEC-4..7, §3, §5 |
| EXO-577 (new) | `on modify` = mask helper over a dirty plane in DR global order; DR maps global ↔ local; our order is the authority | DEC-11..14, §4.4, §6 |
| EXO-583 (new) | `BatchWriter` cast records are the cheap trigger subscription; on modify at cast, on save at seal; a starting point to expand, not a fixed contract | DEC-15, §4.5, O-15 |

### 13.2 Open decisions (§7) on the board

| O-id | issue |
|---|---|
| O-1 | EXO-336 (existing; comment added linking EXO-573, no duplicate filed) |
| O-2 | EXO-578 (new) |
| O-3 | EXO-579 (new) |
| O-4 | EXO-580 (new) |
| O-5 | EXO-334's open numbering item (existing) |
| O-6, O-7 | EXO-581 (new) |
| O-8, O-9, O-10 | not filed; they follow O-6 / O-2 / the V3 reading and are filed when one of those is ruled |
| O-11, O-12 | EXO-574 (named there as the deviations it records) |
| O-13 | EXO-291 (existing) |
| O-14 | EXO-503 (existing) |
| O-15 | EXO-583 (starting point: per-cast write sets) and EXO-578 (touched / changed) |
| O-16 | EXO-574 (comment added; the write-path decision covers it) |

### 13.3 Plan steps (§10)

| step | issue |
|---|---|
| D-LGF-0 (this map) | EXO-582 (new, project `lance-graph · Agent2Agent Board`, P-EXO-10) |
| D-LGF-1 | waits on EXO-580 |
| D-LGF-2 | not filed; gated on D-LGF-1 |
| D-LGF-3 | waits on EXO-581, EXO-578, EXO-579 |
| D-LGF-4 | EXO-569 (existing, CC1 flow witness: Rig / graph-flow-lance / z8run) |
| D-LGF-5 | EXO-95 (D-XGP, business parity) and the VRL census plan |
| D-LGF-6 | EXO-552 (durable-rs channel, Done; its successor is filed when the step starts) |

### 13.4 Prior decisions and channels this map relies on

| issue | what it settles or carries |
|---|---|
| EXO-334 | "lens" = class view; every behaviour is a method at `class :: F###` |
| EXO-289 | `F000` for folds only; writes and calls through `EffectClass` → `commit_via` |
| EXO-471 | identity numeric; consumer polyfill via `lance-graph-ogar` ↔ `ogar-vocab` hotplug (Backlog) |
| EXO-294 | absent = presence bit 0 with value 0 |
| EXO-339 | versioned sorted index vs "Lance keeps no order" (relates to DEC-14) |
| EXO-512 | cycle receipt = base_version(N)+1 (relates to O-3) |
| EXO-496, EXO-495 | cube as `LaneSource`; three-valued WHEN (relate to §4, §6) |
| EXO-562 | report-rs Dirty workbook intent (a consumer of the dirty plane) |
| EXO-155 | D-CGMM-0, codegraph → behaviour-lens declarations |
| EXO-547, EXO-555, EXO-552 | the lance-graph and durable-rs A2A channels this work came through |

Boards: Decisions P-EXO-11, Agent2Agent P-EXO-10, Epiphanies P-EXO-12 (nothing filed: no item here
passed the admission gate), Codegraph P-EXO-18.
