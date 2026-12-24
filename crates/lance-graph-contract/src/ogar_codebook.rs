//! `ogar_codebook` — the OGAR concept codebook, wire-compatible mirror (D-OVC-1).
//!
//! OGAR's `ogar-vocab` crate owns the canonical class-identity codebook: a curated
//! `(concept, u16)` table whose ids are **domain-encoded** as `0xDDCC` (`DD` = the
//! domain high byte, `CC` = the concept slot, `CC == 0x00` = the domain root,
//! reserved). Its own doc-comment says the long-term home of these types is
//! `lance-graph-contract`, "alongside `ClassId` and the `NodeGuid` LE layout."
//!
//! This module is that home — but **wire-compatible, not a dependency**. The
//! contract is zero-runtime-dep by design, so it does NOT depend on `ogar-vocab`;
//! instead both crates agree on the **wire**: a concept's id is one `u16`,
//! serialized little-endian, and that id IS the CANON half of
//! [`NodeGuid::classid`](crate::NodeGuid) — the HIGH 16 bits since the
//! 2026-07-02 half-order flip (pre-flip stored ids carried it in the low 16;
//! see [`CLASSID_ORDER`]). Any encoder/decoder that agrees on
//! `u16` LE is compatible regardless of which crate it links. The parity tests
//! below pin the shared values; if OGAR's `CODEBOOK` ever moves an id, BOTH sides
//! must update together (the drift guard).
//!
//! What this mirror carries: the **codebook-id layer** the contract needs to route
//! a `classid` to its domain ([`canonical_concept_domain`], [`classid_concept_domain`])
//! and to resolve a canonical-concept string to its id ([`canonical_concept_id`],
//! [`LabelDTO::from_canonical`]). It also carries the **APP / render-prefix
//! layer** (the CUSTOM half, the low u16 since the flip): [`AppPrefix`] (the §2 allocation table as typed data),
//! [`render_classid`] / [`render_classid_for_concept`] (compose), and
//! [`classid_app_prefix`] / [`classid_concept`] (decompose) — the membrane
//! equivalent of OGAR `render_classid_for::<P>()`, so a zero-dep consumer stamps
//! the prefix from ONE source instead of hardcoding `0x000N`. What it does NOT carry: OGAR's curator-alias
//! normalizer (`canonical_concept` — the large `"Issue"`/`"WorkPackage"` →
//! `"project_work_item"` table). Alias normalization stays in `ogar-vocab`; this
//! module resolves canonical-shaped concept strings only (hence `from_canonical`,
//! not `from_alias` — naming the difference rather than faking parity).
//!
//! Cross-ref: `.claude/plans/ogar-vocab-contract-codebook-migration-v1.md`,
//! OGAR `crates/ogar-vocab/src/lib.rs` (`CODEBOOK` / `ConceptDomain` / `LabelDTO`),
//! [`canonical_node`](crate::canonical_node) (`CLASSID_*`), [`codebook`](crate::codebook)
//! (the FINER per-family scope — this is the coarse concept/classid scope).

/// Codebook **domain** — the high byte of a canonical id (`id >> 8`, the `0xDDCC`
/// layout). Lets a consumer route on domain in O(1) from just the `u16`, no table
/// lookup. Reserved high-byte slots have a stable variant even before a concept
/// lands there, so consumers can branch on them today. Mirrors OGAR
/// `ogar_vocab::ConceptDomain` (wire-compatible — same `id >> 8` discriminant).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ConceptDomain {
    /// `0x00XX` — reserved (`0x0000` is [`NodeGuid::CLASSID_DEFAULT`]).
    Reserved,
    /// `0x01XX` — project-management (OpenProject ↔ Redmine).
    ProjectMgmt,
    /// `0x02XX` — commerce / billing / ERP (Odoo ↔ OSB).
    Commerce,
    /// `0x03XX` — Ontology (OBO reference vocabulary; plug-and-play, never
    /// pulled into ERP consumers). Mirrors OGAR
    /// `ogar_vocab::ConceptDomain::Ontology`.
    Ontology,
    /// `0x04XX` — Weather / Atmosphere. Shared forecast and atmospheric cells.
    Weather,
    /// `0x05XX` — CRM (customer relationship management; consumer hubspo-rs,
    /// app prefix `0x000B`). Mirrors `ogar_vocab::ConceptDomain::Crm`.
    Crm,
    /// `0x07XX` — OSINT (open-source intelligence / Palantir-Gotham).
    Osint,
    /// `0x08XX` — OCR (optical character recognition / document extraction).
    Ocr,
    /// `0x09XX` — Health (clinical / patient / care).
    Health,
    /// `0x0AXX` — Anatomy (FMA reference ontology; bones / skeleton / joints).
    /// Public structural reference, distinct from `Health` PHI — the FMA
    /// anatomy domain (`anatomical_structure` / `skeleton` / `bone` / `joint`).
    Anatomy,
    /// `0x0BXX` — Auth (identity / authz: AuthStore, Zitadel, Zanzibar, Ory Keto).
    Auth,
    /// `0x0CXX` — Automation (the HIRO IT-automation stack: the MARS structural
    /// CMDB — `mars_application` / `mars_resource` / `mars_software` /
    /// `mars_machine` — and the Automation DO-arm actuators — `knowledge_item` /
    /// `mars_node_template` / `action_handler` / `action_applicability` /
    /// `automation_trigger`). Infrastructure config, not PHI. Mirrors OGAR
    /// `ogar_vocab::ConceptDomain::Automation`.
    Automation,
    /// `0x0DXX` — HR (employment / org / contracts; `vcard:Individual` /
    /// `org:OrganizationalUnit` / `org:Role` / `fibo:Contract` alignment).
    /// Public master-data for person + organizational-unit + role +
    /// employment-contract entities; distinct from `Auth` (the IdP→classid
    /// bridge) and from `Health` PHI. Mirrors OGAR
    /// `ogar_vocab::ConceptDomain::HR` (added in OGAR PR #127).
    HR,
    /// `0x0EXX` — Genetics (pharmacogenomics; CPIC gene–drug guidelines, variant
    /// annotations). Public reference knowledge, distinct from `Health` PHI.
    /// Operator-allocated 2026-06-26 (`0x0D` was already HR). Mirror target
    /// `ogar_vocab::ConceptDomain::Genetics` — OGAR catches up under the drift
    /// guard (the parity tests pin `0x0E00 → Genetics`).
    Genetics,
    /// `0x0FXX` — Geo (OpenStreetMap geodata: node / way / relation / changeset /
    /// element-tag / member / note / GPX trace / user). Public spatial reference
    /// data; the Geo domain binds the HHTL tier axes to literal (x, y) tiles
    /// (OGAR canon "256×256 centroid tile", D-BOTHCASC). Mirrors OGAR
    /// `ogar_vocab::ConceptDomain::Geo`; the parity tests pin `0x0F00 → Geo`.
    Geo,
    /// `0x17XX` — Blocks (the `ogar-loco` low-code substrate's domain: the
    /// shared block/call opcode vocabulary; `0x1701`/`0x1702` are loco's node
    /// shapes, `0x1717`+ per-frontend palettes). Mirrors OGAR
    /// `ogar_vocab::ConceptDomain::Blocks` (reserved 2026-08-04).
    Blocks,
    /// `0x18XX` — Chess (game / position / move / piece; the Morpheus Chess
    /// Studio's calibration world, operator ruling 2026-12-05). Mirrors
    /// `ogar_vocab::ConceptDomain::Chess`.
    Chess,
    /// `0x19XX` — Proprioception (an agent's sense of its own state, on the
    /// axes of [`crate::proprioception`]; the consumer that plugs in owns
    /// every name for a state). Mirrors
    /// `ogar_vocab::ConceptDomain::Proprioception`.
    Proprioception,
    /// `0x1AXX` — Myth (classes of the myth engine; `0x1A01` is its face, the
    /// left side of `myth/face :: 0xF###`). What a muscle is stays in
    /// [`Anatomy`](Self::Anatomy). Mirrors `ogar_vocab::ConceptDomain::Myth`.
    Myth,
    /// `0xC0XX` — Java runtime (**Panama FFM alone** — downcalls, segments,
    /// lanes, arenas, masks; the managed-runtime membrane over the SoA
    /// substrate, the FLOOR of the C-band). Valhalla deliberately has no
    /// domain slot: it is integrated as a *property* of the C0 vocabulary
    /// (`value record`-ready descriptor types), never an addressable crossing
    /// concept — canonical text in OGAR's `JavaRuntime` doc comment
    /// (PR #276 + #277). Mirrors `ogar_vocab::ConceptDomain::JavaRuntime`.
    JavaRuntime,
    /// `0xC1XX` — Analytics (the analyst estate: addressable tabular units +
    /// catalog ontology; one shared vocabulary under per-app render
    /// prefixes). Mirrors `ogar_vocab::ConceptDomain::Analytics`.
    Analytics,
    /// `0xC4XX` — Binary lifting (normalized machine-code IR + artifact
    /// ontology; Ghidra and r2sleigh are two consumers of one SLEIGH-derived
    /// vocabulary; the R2IL container concepts mint here in the ruff PR3
    /// arc, replacing `PROVISIONAL_R2IL_VARNODE = 0x0000`). Mirrors
    /// `ogar_vocab::ConceptDomain::BinaryLifting`.
    BinaryLifting,
    /// `0xC6XX` — MMIO hardware platform (memory-mapped hardware as
    /// addressable ontology: chip / register / ROM image / memory map; C64
    /// = founding tenant, "C6, one hex digit short of the C64"). Sits
    /// beside `BinaryLifting`, not inside it: C4 is the architecture-
    /// agnostic lift/IR ontology; a `$D021` register is a platform fact a
    /// lifted program references. Mirrors `ogar_vocab::ConceptDomain::Mmio`
    /// (OGAR PR #284, 2026-08-25).
    Mmio,
    /// Any high-byte slot not yet assigned a domain (`0x06XX`,
    /// `0x10XX`–`0x16XX`, `0x1AXX`–`0xBFXX`, `0xC2XX`–`0xC3XX` — a
    /// DELIBERATE gap, pinned like OGAR's own `0x10`–`0x16` — and
    /// `0x90XX` — reference (domain reference tree). HIGH byte = compartment, LOW
    /// byte = vocabulary, carried 1:1 from the retired `0x03XX` block. Zero
    /// shared rows: the concepts stay plug-and-play in their producers.
    Reference,
    /// `0x91XX` — disease (domain reference tree). HIGH byte = compartment, LOW
    /// byte = vocabulary, carried 1:1 from the retired `0x03XX` block. Zero
    /// shared rows: the concepts stay plug-and-play in their producers.
    Disease,
    /// `0x92XX` — phenomenology (domain reference tree). HIGH byte = compartment, LOW
    /// byte = vocabulary, carried 1:1 from the retired `0x03XX` block. Zero
    /// shared rows: the concepts stay plug-and-play in their producers.
    Phenomenology,
    /// `0x94XX` — lab (domain reference tree). HIGH byte = compartment, LOW
    /// byte = vocabulary, carried 1:1 from the retired `0x03XX` block. Zero
    /// shared rows: the concepts stay plug-and-play in their producers.
    Lab,
    /// `0x95XX` — imaging (domain reference tree). HIGH byte = compartment, LOW
    /// byte = vocabulary, carried 1:1 from the retired `0x03XX` block. Zero
    /// shared rows: the concepts stay plug-and-play in their producers.
    Imaging,
    /// `0x96XX` — biological_process (domain reference tree). HIGH byte = compartment, LOW
    /// byte = vocabulary, carried 1:1 from the retired `0x03XX` block. Zero
    /// shared rows: the concepts stay plug-and-play in their producers.
    BiologicalProcess,
    /// `0x97XX` — substance (domain reference tree). HIGH byte = compartment, LOW
    /// byte = vocabulary, carried 1:1 from the retired `0x03XX` block. Zero
    /// shared rows: the concepts stay plug-and-play in their producers.
    Substance,
    /// `0x98XX` — procedure (domain reference tree). HIGH byte = compartment, LOW
    /// byte = vocabulary, carried 1:1 from the retired `0x03XX` block. Zero
    /// shared rows: the concepts stay plug-and-play in their producers.
    Procedure,
    /// `0x9AXX` — form (domain reference tree). HIGH byte = compartment, LOW
    /// byte = vocabulary, carried 1:1 from the retired `0x03XX` block. Zero
    /// shared rows: the concepts stay plug-and-play in their producers.
    Form,
    /// `0xC5XX`, `0xC7XX`+).
    Unassigned,
}

/// Resolve a canonical id's [`ConceptDomain`] from its high byte. Pure,
/// deterministic, O(1) — no table lookup. The single rule both the contract's
/// `classid → ReadMode` registry and OGAR's promotion gate route on.
#[inline]
#[must_use]
pub fn canonical_concept_domain(id: u16) -> ConceptDomain {
    match id >> 8 {
        0x00 => ConceptDomain::Reserved,
        0x01 => ConceptDomain::ProjectMgmt,
        0x02 => ConceptDomain::Commerce,
        0x03 => ConceptDomain::Ontology,
        0x90 => ConceptDomain::Reference,
        0x91 => ConceptDomain::Disease,
        0x92 => ConceptDomain::Phenomenology,
        0x94 => ConceptDomain::Lab,
        0x95 => ConceptDomain::Imaging,
        0x96 => ConceptDomain::BiologicalProcess,
        0x97 => ConceptDomain::Substance,
        0x98 => ConceptDomain::Procedure,
        0x9A => ConceptDomain::Form,
        0x04 => ConceptDomain::Weather,
        0x05 => ConceptDomain::Crm,
        0x07 => ConceptDomain::Osint,
        0x08 => ConceptDomain::Ocr,
        0x09 => ConceptDomain::Health,
        0x0A => ConceptDomain::Anatomy,
        0x0B => ConceptDomain::Auth,
        0x0C => ConceptDomain::Automation,
        0x0D => ConceptDomain::HR,
        0x0E => ConceptDomain::Genetics,
        0x0F => ConceptDomain::Geo,
        0x17 => ConceptDomain::Blocks,
        0x18 => ConceptDomain::Chess,
        0x19 => ConceptDomain::Proprioception,
        0x1A => ConceptDomain::Myth,
        0xC0 => ConceptDomain::JavaRuntime,
        0xC1 => ConceptDomain::Analytics,
        0xC4 => ConceptDomain::BinaryLifting,
        0xC6 => ConceptDomain::Mmio,
        _ => ConceptDomain::Unassigned,
    }
}

/// Resolve a [`NodeGuid`](crate::NodeGuid) `classid` to its [`ConceptDomain`] (D-OVC-4). The
/// codebook id is the CANON half of the classid (under the active
/// [`CLASSID_ORDER`] — the HIGH u16 since the P1 flip); the other half is the
/// custom/render prefix. So a domain route is
/// `canonical_concept_domain(classid_canon(classid))`. This is the coarse sibling of the
/// per-family scope in [`codebook`](crate::codebook): classid (domain) selects the
/// coarse codebook; `family` selects the sub-codebook (longest-prefix-wins).
///
/// **Legacy boundary:** a persisted pre-flip id (canon in the LOW half, e.g.
/// `0x0000_0700` / `0x1000_0700`) does NOT domain-route through this function
/// — it resolves via its concrete legacy-alias key in `BUILTIN_READ_MODES`
/// (mint-forward, plan §4 P3). New mints always compose via
/// [`compose_classid`] and route correctly here.
#[inline]
#[must_use]
pub fn classid_concept_domain(classid: u32) -> ConceptDomain {
    // Routes the CANON half via the one flippable split (D-CCF-0).
    canonical_concept_domain(classid_canon(classid))
}

/// Every mirrored concept in one domain, in codebook order — the zero-dep
/// twin of `ogar_vocab::concepts_in_domain`.
///
/// # Why a consumer needs this and not just [`canonical_concept_domain`]
///
/// The domain tag answers *"which domain is this id in"*. The question a
/// consumer actually has is the inverse — *"what is IN this domain"* — and
/// without it the options are to hard-code a list (a second source of truth
/// that drifts) or to dep the authority crate (which the plug-and-play posture
/// exists to avoid). This is derived from [`CODEBOOK`] by the same domain
/// function every other reader uses, so it cannot disagree with the mirror it
/// is filtering.
///
/// **`ConceptDomain::Ontology` answers empty**, by the same reserved,
/// zero-vocabulary-row design as `ConceptDomain::Osint` — the OBO reference
/// concepts (mondo/hpo/uberon/…) are minted in the producer crate `ogar-obo`,
/// not in this shared mirror. An empty answer here is the correct, intended
/// reading: "this domain is reserved but carries no shared CODEBOOK rows."
pub fn concepts_in_domain(domain: ConceptDomain) -> impl Iterator<Item = (&'static str, u16)> {
    CODEBOOK
        .iter()
        .filter(move |(_, id)| canonical_concept_domain(*id) == domain)
        .map(|(name, id)| (*name, *id))
}

/// Map a coarse curator `source_domain` tag (`"project"`, `"erp"`, `"german-erp"`)
/// to the [`ConceptDomain`] its promotions live in. `None` for an unrecognised tag
/// (the producer's source-domain → typed-domain seam). Mirrors OGAR
/// `source_domain_concept`.
#[inline]
#[must_use]
pub fn source_domain_concept(source_domain: &str) -> Option<ConceptDomain> {
    match source_domain {
        "project" => Some(ConceptDomain::ProjectMgmt),
        "erp" | "german-erp" => Some(ConceptDomain::Commerce),
        _ => None,
    }
}

// ── APP / render-prefix layer (the CUSTOM half) — wire-compat mirror of OGAR `ogar_vocab::app` ──

/// The **APP / render prefix** — the CUSTOM half of a full 32-bit `classid`
/// (the LOW u16 since the P1 half-order flip).
///
/// A full render classid is two orthogonal halves:
///
/// ```text
/// classid : u32  =  [ hi u16 : CANON concept ]  [ lo u16 : APP / render prefix ]
///                     0xDDCC (shared RBAC+ontology)  0xAAAA (per-app ClassView lens)
/// ```
///
/// `0x0000` ([`AppPrefix::Core`]) is the shared canonical core — every
/// [`canonical_concept_id`] renders under the core lens as `0xDDCC_0000`,
/// additive and invariant. A
/// non-zero prefix selects an app's render lens (its per-app `ClassView` /
/// template set) while the CANON concept — the RBAC + ontology + cross-app
/// identity key — stays shared; concept/domain routing reads only the canon half
/// ([`classid_concept_domain`] routes `classid_canon(..)`), so it is identical under every
/// render prefix. Mirrors OGAR `PortSpec::APP_PREFIX` (the
/// `APP-CLASS-CODEBOOK-LAYOUT.md` §2 allocation table as typed data);
/// wire-compatible, **no `ogar-vocab` dependency**. This is the membrane
/// equivalent of OGAR's `render_classid_for::<P>()` — the contract carries the
/// prefix as an enum value rather than a `PortSpec` generic, so a zero-dep
/// consumer never hand-stamps `0x000N`. Drift is guarded by
/// [`tests::app_prefixes_match_ogar_allocation_table`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum AppPrefix {
    /// `0x0000` — shared canonical core (default `ClassView`, no render lens).
    Core,
    /// `0x0001` — OpenProject (project-mgmt render lens).
    OpenProject,
    /// `0x0002` — Odoo (commerce / ERP render lens).
    Odoo,
    /// `0x0003` — WoA (WorkOrder render lens).
    Woa,
    /// `0x0004` — SMB-Office render lens.
    Smb,
    /// `0x0005` — Healthcare / MedCare render lens.
    Healthcare,
    /// `0x0007` — Redmine (project-mgmt render lens; OpenProject twin at the
    /// shared concept level).
    Redmine,
    /// `0x0008` — OpenStreetMap (geo render lens).
    Osm,
    /// `0x0009` — WeatherNext (weather render lens).
    WeatherNext,
    /// `0x000A` — Spear (mail and document hub render lens).
    Spear,
    /// `0x000B` — HubSPO (CRM render lens).
    HubSpo,
    /// `0x000C` — HIRO (IT-automation render lens; HIRO's `ogit/_type` wire
    /// names onto the `0x0CXX` automation concepts).
    Hiro,
}

impl AppPrefix {
    /// The reserved app-prefix value from the §2 allocation table (the CUSTOM
    /// half — the LOW u16 since the P1 flip; the VALUE is order-invariant).
    /// `const` so it composes in `const` contexts. MUST match OGAR
    /// `PortSpec::APP_PREFIX` (pinned by
    /// [`tests::app_prefixes_match_ogar_allocation_table`]).
    #[inline]
    #[must_use]
    pub const fn prefix(self) -> u16 {
        match self {
            AppPrefix::Core => 0x0000,
            AppPrefix::OpenProject => 0x0001,
            AppPrefix::Odoo => 0x0002,
            AppPrefix::Woa => 0x0003,
            AppPrefix::Smb => 0x0004,
            AppPrefix::Healthcare => 0x0005,
            AppPrefix::Redmine => 0x0007,
            AppPrefix::Osm => 0x0008,
            AppPrefix::WeatherNext => 0x0009,
            AppPrefix::Spear => 0x000A,
            AppPrefix::HubSpo => 0x000B,
            AppPrefix::Hiro => 0x000C,
        }
    }

    /// Resolve an app-prefix value back to its [`AppPrefix`]. `None` for an
    /// unallocated value (`0x0006`, `0x000D`+ — reserved, costs nothing until
    /// an app mints its first private class).
    #[inline]
    #[must_use]
    pub const fn from_prefix(prefix: u16) -> Option<Self> {
        match prefix {
            0x0000 => Some(AppPrefix::Core),
            0x0001 => Some(AppPrefix::OpenProject),
            0x0002 => Some(AppPrefix::Odoo),
            0x0003 => Some(AppPrefix::Woa),
            0x0004 => Some(AppPrefix::Smb),
            0x0005 => Some(AppPrefix::Healthcare),
            0x0007 => Some(AppPrefix::Redmine),
            0x0008 => Some(AppPrefix::Osm),
            0x0009 => Some(AppPrefix::WeatherNext),
            0x000A => Some(AppPrefix::Spear),
            0x000B => Some(AppPrefix::HubSpo),
            0x000C => Some(AppPrefix::Hiro),
            _ => None,
        }
    }

    /// Compose the full render `classid` for this app and a canonical concept
    /// id: `compose_classid(concept, prefix)` — concept in the CANON (high)
    /// half, prefix in the CUSTOM (low) half. The membrane equivalent of OGAR
    /// `render_classid_for::<P>(concept)`, reading the prefix from typed data
    /// rather than a `PortSpec` generic.
    #[inline]
    #[must_use]
    pub const fn render(self, concept: u16) -> u32 {
        render_classid(self.prefix(), concept)
    }
}

/// Compose a full render `classid` from an app `prefix` (CUSTOM half, low u16)
/// and a canonical `concept` id (CANON half, high u16):
/// `compose_classid(concept, prefix)`. Wire-compat mirror of OGAR
/// `ogar_vocab::app::render_classid` (which flips in lockstep).
///
/// `render_classid(0x0005, 0x0901)` → `0x0901_0005` (MedCare's `patient`); the
/// core form `render_classid(0x0000, id)` is `(id as u32) << 16` — the bare
/// concept in the canon half under the core lens (pre-flip it equaled `id`
/// widened; the flip moved the concept to the high half).
#[inline]
#[must_use]
pub const fn render_classid(prefix: u16, concept: u16) -> u32 {
    // The prefix is the CUSTOM half, the concept the CANON half — composed
    // through the one flippable definition (D-CCF-0). This route-through is
    // what reconciled the OGAR#95 hi-u16 app-prefix scheme with the ruling's
    // canon-high order in one place: the #95 prefix table became the
    // CUSTOM-half render catalogue (plan §4 P2).
    compose_classid(concept, prefix)
}

/// Compose a render `classid` from an [`AppPrefix`] and a **canonical-concept
/// string** — looks the concept up in [`CODEBOOK`], then stamps the prefix.
/// `None` if the concept is not promoted. The one-call membrane equivalent of
/// OGAR `render_classid_for::<P>(class_ids::CONCEPT)`: a consumer pulls the id
/// AND the prefix from ONE source instead of hardcoding `0x000N`.
///
/// ```
/// use lance_graph_contract::{render_classid_for_concept, AppPrefix};
/// // MedCare patient under the Healthcare render lens — the canonical example.
/// // Concept 0x0901 in the CANON (high) half, prefix 0x0005 in the CUSTOM (low).
/// assert_eq!(render_classid_for_concept(AppPrefix::Healthcare, "patient"), Some(0x0901_0005));
/// assert_eq!(render_classid_for_concept(AppPrefix::Healthcare, "not_a_concept"), None);
/// ```
#[inline]
#[must_use]
pub fn render_classid_for_concept(app: AppPrefix, concept: &str) -> Option<u32> {
    canonical_concept_id(concept).map(|id| app.render(id))
}

// ═══════════════════════════════════════════════════════════════════════════
// The ONE flippable classid composition (D-CCF-0, `classid-canon-custom-flip-v1`)
// ═══════════════════════════════════════════════════════════════════════════

/// Which u16 half of a stored `classid: u32` carries the CANON (`domain:appid`
/// / concept) and which carries the CUSTOM (render prefix / the temporary
/// `0x1000` V3 marker). This is the operator's "split order that later you can
/// flip" made a type (`E-CLASSID-SPLIT-ORDER-IS-A-FLIP`): the Canon:Custom
/// half-order migration (`.claude/plans/classid-canon-custom-flip-v1.md`,
/// TRIGGERED 2026-07-02) is a one-place change of [`CLASSID_ORDER`], never
/// per-site byte surgery.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ClassidOrder {
    /// Legacy order: canon in the LOW u16, custom in the HIGH (the `0xDDCC`
    /// low-half convention every wired classid used before the 2026-07-02
    /// flip; persisted pre-flip rows still carry it).
    CanonLow,
    /// Target order: canon in the HIGH u16, custom in the LOW — stored
    /// `0x0701_1000`, human-readable `0x07:01::1000` (plan §0).
    CanonHigh,
}

/// The active half-order. **P1 flipped this to the target order**
/// (operator trigger 2026-07-02; P0 landed the route-throughs behavior-
/// identically under `CanonLow` first, probed): stored classids now carry the
/// CANON half HIGH — `0x0701_1000`, human-readable `0x07:01::1000`. The flip
/// is mint-forward with a version boundary — it never reinterprets persisted
/// ids: `BUILTIN_READ_MODES` keeps concrete-keyed legacy aliases
/// (`0x1000_0700`-form / `0x0000_0700`-form) resolving forever until a corpus
/// proof shows zero stored old-form rows remain (plan §4 P3, codex P2 on #627).
pub const CLASSID_ORDER: ClassidOrder = ClassidOrder::CanonHigh;

/// Compose a classid under an explicit half-order.
#[inline]
#[must_use]
pub const fn compose_classid_with(order: ClassidOrder, canon: u16, custom: u16) -> u32 {
    match order {
        ClassidOrder::CanonLow => ((custom as u32) << 16) | (canon as u32),
        ClassidOrder::CanonHigh => ((canon as u32) << 16) | (custom as u32),
    }
}

/// Split a classid under an explicit half-order → `(canon, custom)`.
#[inline]
#[must_use]
pub const fn split_classid_with(order: ClassidOrder, classid: u32) -> (u16, u16) {
    match order {
        ClassidOrder::CanonLow => (classid as u16, (classid >> 16) as u16),
        ClassidOrder::CanonHigh => ((classid >> 16) as u16, classid as u16),
    }
}

/// Compose under the active [`CLASSID_ORDER`].
#[inline]
#[must_use]
pub const fn compose_classid(canon: u16, custom: u16) -> u32 {
    compose_classid_with(CLASSID_ORDER, canon, custom)
}

/// Split under the active [`CLASSID_ORDER`] → `(canon, custom)`.
#[inline]
#[must_use]
pub const fn split_classid(classid: u32) -> (u16, u16) {
    split_classid_with(CLASSID_ORDER, classid)
}

/// The CANON half under the active order — **the** source of the SoA
/// `class_id`/`EntityType` discriminator. Post-flip, a naive `classid as u16`
/// yields the CUSTOM half (`0x1000`) for every V3 class — total class
/// collapse (codex P2 on #627) — so deriving a class discriminator any other
/// way is a forbidden pattern.
#[inline]
#[must_use]
pub const fn classid_canon(classid: u32) -> u16 {
    split_classid(classid).0
}

/// The CUSTOM half under the active order (render prefix / marker).
#[inline]
#[must_use]
pub const fn classid_custom(classid: u32) -> u16 {
    split_classid(classid).1
}

/// **Mint-forward CANON reader** for surfaces that must serve BOTH stored
/// forms — RBAC grant matching, read paths over corpora not yet re-baked to
/// the post-flip order. Strict new-form-only surfaces use [`classid_canon`].
///
/// Returns the canon half under the active order when it is a *plausible*
/// canon — a `0xDDCC` codebook id has domain byte `>= 0x01`, and the canon
/// half never carries the `0x1000` V3 marker — otherwise re-reads the id
/// under the legacy [`CanonLow`](ClassidOrder::CanonLow) order (where every
/// pre-flip form keeps its canon in the LOW half: core `0x0000_0901`, render
/// `0x0005_0901`, V3 `0x1000_0700` all resolve their true canon).
///
/// Documented limitation: a future canon exactly equal to `0x1000` (the
/// domain-root slot of the currently-Unassigned domain `0x10`) would be
/// indistinguishable from the V3 marker under this heuristic — that slot is
/// reserved-unusable until the marker retires (plan §4 P4).
#[inline]
#[must_use]
pub const fn classid_canon_compat(classid: u32) -> u16 {
    let (canon, custom) = split_classid(classid);
    if canon >= 0x0100 && canon != 0x1000 {
        canon
    } else if custom != 0 {
        split_classid_with(ClassidOrder::CanonLow, classid).0
    } else {
        canon
    }
}

/// Recompose a classid under the OTHER order — the flip itself. Involutive:
/// `flip_classid(flip_classid(x)) == x` (probed below).
#[inline]
#[must_use]
pub const fn flip_classid(classid: u32) -> u32 {
    let (canon, custom) = split_classid(classid);
    let other = match CLASSID_ORDER {
        ClassidOrder::CanonLow => ClassidOrder::CanonHigh,
        ClassidOrder::CanonHigh => ClassidOrder::CanonLow,
    };
    compose_classid_with(other, canon, custom)
}

/// The APP / render-prefix half of a full `classid` — the CUSTOM half under
/// the active [`CLASSID_ORDER`] (the LOW u16 since the P1 flip; historically
/// `classid >> 16` under [`CanonLow`](ClassidOrder::CanonLow)).
/// Mirror of OGAR `ogar_vocab::app::app_of`. Pair with
/// [`AppPrefix::from_prefix`] to recover the typed app.
#[inline]
#[must_use]
pub const fn classid_app_prefix(classid: u32) -> u16 {
    classid_custom(classid)
}

/// The canonical concept-id half of a full `classid` — the CANON half under
/// the active [`CLASSID_ORDER`] (the HIGH u16 since the P1 flip; historically
/// `classid as u16` under [`CanonLow`](ClassidOrder::CanonLow)) —
/// the shared RBAC + ontology + cross-app identity key, identical under every
/// render prefix. Mirror of OGAR `ogar_vocab::app::concept_of`; the sibling of
/// [`classid_concept_domain`], which routes this half to its [`ConceptDomain`].
#[inline]
#[must_use]
pub const fn classid_concept(classid: u32) -> u16 {
    classid_canon(classid)
}

/// The left half of every lance-graph hardcoded behaviour classid
/// (`0xFFFF :: 0xF###`, D-DT64-7). Mirror of OGAR
/// `ogar_vocab::HARDCODED_BEHAVIOUR`: the `0xFFXX` block is reserved there
/// (OGAR #365) and no [`CODEBOOK`] row may land in it. lance-graph-dt64 is
/// the registration authority for behaviour lenses under it; the codebook
/// is never asked.
pub const HARDCODED_BEHAVIOUR: u16 = 0xFFFF;

/// The reserved high byte of [`HARDCODED_BEHAVIOUR`].
pub const HARDCODED_BEHAVIOUR_DOMAIN: u16 = HARDCODED_BEHAVIOUR >> 8;

/// The curated `(canonical_concept, u16)` codebook — wire-compatible mirror of
/// OGAR `ogar_vocab::CODEBOOK`. Ids are stable forever (once shipped, never
/// re-assigned); domain-encoded `0xDDCC`. Carries the two domains the contract
/// graph surfaces realize today (project-mgmt `0x01XX`, commerce/ERP `0x02XX`);
/// OSINT (`0x07XX`) and Health/anatomy (`0x09XX`) are represented by their
/// [`NodeGuid`](crate::NodeGuid) classid roots, not yet by promoted concept slots here. Drift is
/// guarded by [`tests::codebook_ids_match_ogar_vocab`].
pub const CODEBOOK: &[(&str, u16)] = &[
    // ── 0x01XX — project-mgmt domain (OpenProject ↔ Redmine) ──
    ("project", 0x0101),
    ("project_work_item", 0x0102),
    ("billable_work_entry", 0x0103),
    ("project_actor", 0x0104),
    ("project_status", 0x0105),
    ("project_type", 0x0106),
    ("priority", 0x0107),
    ("project_membership", 0x0108),
    ("project_journal", 0x0109),
    ("project_repository", 0x010A),
    ("project_version", 0x010B),
    ("project_wiki_page", 0x010C),
    ("project_query", 0x010D),
    ("project_attachment", 0x010E),
    ("project_comment", 0x010F),
    ("project_custom_field", 0x0110),
    ("project_relation", 0x0111),
    ("project_changeset", 0x0112),
    ("project_watcher", 0x0113),
    ("project_news", 0x0114),
    ("project_message", 0x0115),
    ("project_forum", 0x0116),
    ("project_role", 0x0117),
    ("project_member_role", 0x0118),
    ("project_custom_value", 0x0119),
    ("project_enabled_module", 0x011A),
    // ── 0x02XX — commerce / billing / ERP domain (Odoo ↔ OSB) ──
    ("commercial_line_item", 0x0201),
    ("commercial_document", 0x0202),
    ("tax_policy", 0x0203),
    ("billing_party", 0x0204),
    ("payment_record", 0x0205),
    ("currency_policy", 0x0206),
    // Phase-3 mints per OGAR PR #111: both product.template / product.product
    // and account.account / account.account.template converge on these two
    // canonical concepts (same convergence pattern as account.move ↔ sale.order
    // → commercial_document). Closes the cross-axis identity gap surfaced by
    // odoo-rs PR #14.
    ("product", 0x0207),
    ("accounting_account", 0x0208),
    // ProductCatalog cluster (OGAR #126): closes 3 more of the 11 cross-axis
    // gaps surfaced by odoo-rs PR #14. All stay in 0x02XX commerce arm.
    ("pricelist", 0x0209),
    ("pricelist_rule", 0x020A),
    ("unit_of_measure", 0x020B),
    // erp_polyfill (0x020C) — the ERP consumer's behaviour seat, NOT a business
    // entity and with no Active-Record class. Per D-DT64-7 D14'' a consumer
    // registers behaviour lenses as `0xF###` (low u16) under its own concept
    // (high u16); this is that left side for erp-rs (first lens 0x020C_F000).
    ("erp_polyfill", 0x020C),
    // sap_polyfill (0x020D) — the SAP consumer's behaviour seat, same shape as
    // erp_polyfill: the left side for lance-graph-sap (first lens 0x020D_F000).
    // Not a business entity; SAP records are read under the shared concepts.
    ("sap_polyfill", 0x020D),
    // ── 0x03XX — Ontology domain: ZERO vocabulary rows BY DESIGN ──
    // Mirrors OGAR `ogar_vocab::CODEBOOK`'s own posture exactly (OGAR commit
    // e9a2e45, 2026-08-01: "reserve 0x03 Ontology domain (plug-and-play, zero
    // rows)" — same as the 0x07XX OSINT and 0x0EXX-adjacent reserved blocks).
    // The domain slot is RESERVED (`ConceptDomain::Ontology`, so
    // `canonical_concept_domain` returns a stable tag) but the public OBO
    // biomedical reference concepts (mondo/hpo/uberon/pato/ro and the
    // meta-study spine bfo/cob/iao/obi/obcs/sepio/eco/fbbi) are NOT minted as
    // shared CODEBOOK rows here — they live in the producer crate `ogar-obo`
    // (`Namespace::concept_id`), keeping the OBO reference plug-and-play: only
    // a consumer that deps `ogar-obo` compiles the concepts.
    //
    // A prior revision of this block (commit ae8e762e, 2026-08-22) mirrored
    // 14 rows under a doc comment claiming "operator ruling: the domains
    // should be minted in ogar-vocab" and "DeepNSM-v2 wired:
    // deepnsm::ontology_vocab". Neither claim was ever true: OGAR's
    // ogar-vocab has never once minted a 0x03XX CODEBOOK row (its only
    // commit touching the block is the zero-rows reservation above, which
    // predates the mirror commit by three weeks), and `deepnsm` has no
    // `ontology_vocab` module and no reference to this codebook anywhere in
    // its source. That mirror commit was stale-context contamination — the
    // CI parity test (`lance-graph-ogar::parity::
    // mirror_is_a_faithful_copy_of_ogar_codebook`) caught the drift, which is
    // exactly the job that test exists to do. Removed to restore agreement
    // with the actual, unchanged OGAR posture — no OGAR-side change was
    // needed or made.
    // ── 0x04XX — Weather / Atmosphere domain ──
    // Canonical cell meanings minted by OGAR #272. W1 field/level/unit slots
    // remain ClassView-owned payload structure, not promoted concept rows.
    ("weather_cell", 0x0401),
    ("weather_static_cell", 0x0402),
    // ── 0x05XX — CRM domain (consumer hubspo-rs) ──
    // Minted by OGAR (D-ONT-4). Custom objects share `crm_custom_record`;
    // custom properties are tenant data and never minted.
    ("crm_contact", 0x0501),
    ("crm_company", 0x0502),
    ("crm_deal", 0x0503),
    ("crm_ticket", 0x0504),
    ("crm_lead", 0x0505),
    ("crm_pipeline", 0x0506),
    ("crm_pipeline_stage", 0x0507),
    ("crm_call", 0x0508),
    ("crm_meeting", 0x0509),
    ("crm_task", 0x050A),
    ("crm_note", 0x050B),
    ("crm_list", 0x050C),
    ("crm_campaign", 0x050D),
    ("crm_sequence", 0x050E),
    ("crm_custom_record", 0x050F),
    // ── 0x08XX — OCR domain (document extraction; the Tesseract-rs arc) ──
    // Class-level container KINDS only (the 5+3-hardened mint discipline):
    // the concept slots name the container types the OGAR Core resolves —
    // never their content. The 112 unichars of a trained unicharset are
    // content-store rows, NOT concept slots (the Osint zero-rows ruling is
    // the guard precedent; unlike Osint, OCR's container kinds ARE cross-app
    // concepts and do get slots). Mirrors OGAR `ogar_vocab::CODEBOOK` 0x08XX.
    ("unicharset", 0x0801),
    ("recoder", 0x0802),
    ("charset", 0x0803),
    // `network_layer` = the KIND "a Tesseract recognizer network layer" (Series /
    // LSTM / Convolve / …). ONE container slot: the specific subclass is the
    // classid's custom-low half (the `NetworkType` ordinal, `network::NETWORK_LAYER`),
    // not 27 slots — the layer graph sinks onto `FacetCascade` tenants (the
    // ruff→OGAR network harvest lands here).
    ("network_layer", 0x0804),
    // PDF→text plan mints (tesseract-rs `pdf-to-text-ocr-v1.md` Phase 0 D0.3/D0.5;
    // OGAR PR #172 is the authoritative side — this mirror lands PAIRED with its
    // merge per the two-sided drift fuse). Each row names its consumer phase.
    ("textline", 0x0805),
    ("blob", 0x0806),
    ("page_layout", 0x0807),
    ("page_image", 0x0808),
    ("ocr_renderer", 0x0809),
    // typed_field (0x080A) — one harvested key/value field as a graph node:
    // a `document`'s per-field awareness (key/value/confidence/geometry).
    // Mirror of `ogar_vocab::class_ids::TYPED_FIELD`, minted alongside
    // `document` by the W4 5+3 council (`OGAR-DOC-W4-BUILD-SPEC.md`,
    // ratified 2026-08-25; OGAR `docs/DISCOVERY-MAP.md` D-OGAR-DOC-LAYER).
    ("typed_field", 0x080A),
    // document (0x080B) — the generic, source-agnostic document concept the
    // OCR arc converges on: the reusable `ogar-doc-ir::DocIr` DTO produced by
    // `tesseract-rs → doc.v1 → ogar-from-docv1 → DocIr → render`. Mirror of
    // `ogar_vocab::class_ids::DOCUMENT`.
    ("document", 0x080B),
    // ── 0x09XX — Health domain (MedCare; 0x0901..0x0907 = OGIT
    // NTO/Healthcare promotion; 0x0908..0x090C = harvest-derived mints,
    // furnace-exam rounds 2 & 4 — no OGIT entity, no port alias yet;
    // 0x090C external_practice is three-axis-witnessed, FHIR Organization) ──
    ("patient", 0x0901),
    ("diagnosis", 0x0902),
    ("lab_value", 0x0903),
    ("medication", 0x0904),
    ("treatment", 0x0905),
    ("visit", 0x0906),
    ("vital_sign", 0x0907),
    ("anamnesis", 0x0908),
    ("investigation", 0x0909),
    ("examination", 0x090A),
    ("practitioner", 0x090B),
    ("external_practice", 0x090C),
    // ── 0x0AXX — Anatomy domain (FMA reference ontology; public, not PHI) ──
    // FMA anatomy lives HERE, not in Health 0x09 — reference structure is
    // public, a clinical finding *about* it is PHI. `CLASSID_FMA` retargets to
    // `anatomical_structure` (0x0A01), clearing the prior 0x0901 = `patient`
    // collision. Mirrors OGAR `ogar-vocab` ConceptDomain::Anatomy.
    ("anatomical_structure", 0x0A01),
    ("skeleton", 0x0A02),
    ("bone", 0x0A03),
    ("joint", 0x0A04),
    // ── 0x0BXX — Auth domain (identity / authz; OGAR's 0x0B AuthStore family) ──
    ("auth_store", 0x0B01),
    ("auth_zitadel", 0x0B02),
    ("auth_zanzibar", 0x0B03),
    ("auth_ory_keto", 0x0B04),
    // `email` (OGIT `ogit:Email`) in the IAM domain above the AuthStore
    // profiles; spear plugs it.
    ("email", 0x0B05),
    // Directory objects (OGAR ogar-vocab 0x0B06-0x0B09): a directory user
    // and group as observed, one membership edge, one observed license SKU.
    ("directory_user", 0x0B06),
    ("directory_group", 0x0B07),
    ("group_membership", 0x0B08),
    ("license_assignment", 0x0B09),
    // `tenant_credential` (OGAR ogar-vocab 0x0B0A): one tenant-scoped source
    // credential reference (Graph app, ARM workload, collector) that the
    // `ogar-secrets` broker releases to an authorized workload. Identity of the
    // reference only; the secret value is never a row.
    ("tenant_credential", 0x0B0A),
    // `credential_approval` (OGAR ogar-vocab 0x0B0B): one person's MFA-backed
    // approval of a credential release for one run or one schedule (dual
    // control in `ogar-secrets`). Identity of the approval only.
    ("credential_approval", 0x0B0B),
    // ── 0x0DXX — HR domain (employment / org / contracts; OGAR PR #127) ──
    // Closes the final 4-of-11 cross-axis identity gap surfaced by odoo-rs
    // PR #14: hr.employee / hr.department / hr.job / hr.contract.
    ("hr_employee", 0x0D01),
    ("hr_department", 0x0D02),
    ("hr_job", 0x0D03),
    ("hr_employment_contract", 0x0D04),
    // ── 0x0CXX — Automation domain (HIRO IT-automation: MARS CMDB + DO-arm
    // actuators; OGAR's 0x0C Automation domain). One domain spanning the MARS
    // structural CMDB and the Automation behavioral vocabulary. ──
    ("mars_application", 0x0C01),
    ("mars_resource", 0x0C02),
    ("mars_software", 0x0C03),
    ("mars_machine", 0x0C04),
    ("knowledge_item", 0x0C05),
    ("mars_node_template", 0x0C06),
    ("action_handler", 0x0C07),
    ("action_applicability", 0x0C08),
    ("automation_trigger", 0x0C09),
    // ── 0x0FXX — Geo domain (OpenStreetMap geodata; OGAR OSM harvest, PR #152).
    // The core OSM graph — node / way / relation / changeset — plus element tags,
    // relation members, way nodes, notes, GPX traces, and the user. `Old*`
    // versioned rows ground to the same concept (temporal axis, not a new id). ──
    ("osm_node", 0x0F01),
    ("osm_way", 0x0F02),
    ("osm_relation", 0x0F03),
    ("osm_changeset", 0x0F04),
    ("osm_element_tag", 0x0F05),
    ("osm_relation_member", 0x0F06),
    ("osm_way_node", 0x0F07),
    ("osm_note", 0x0F08),
    ("osm_gpx_trace", 0x0F09),
    ("osm_user", 0x0F0A),
    // SYNTHESIZED — no Rails source. OSM has no junction element; the bake
    // derives it from the routable-way graph. It is a distinct concept because
    // its value slots carry per-edge names, adjacency, bearing and a turn
    // matrix, and nothing on disk otherwise separates that reading from an
    // ordinary `osm_node`'s tag slots.
    ("osm_street_node", 0x0F0B),
    // ── 0x18XX — Chess domain (operator ruling 2026-12-05). Board and square
    // are addressed structure, players and reasoning artifacts are not
    // minted; mirrors ogar-vocab's 0x18 block.
    ("chess_game", 0x1801),
    ("chess_position", 0x1802),
    ("chess_move", 0x1803),
    ("chess_piece", 0x1804),
    // ── 0x19XX — Proprioception domain. One container kind; states and
    // expressions are consumer content. Mirrors ogar-vocab's 0x19 block.
    ("proprioception", 0x1901),
    // ── 0x1AXX — Myth domain (OGAR PR #448). One row is one side of a face;
    // its behaviour is registered by the consumer, never minted. Mirrors
    // ogar-vocab's 0x1A block.
    ("myth_face", 0x1A01),
    // ── 0xC6XX — MMIO hardware-platform domain (C64 = founding tenant;
    // OGAR PR #284). Container KINDS only, per the 0x08XX OCR precedent:
    // concrete VIC-II/SID/CIA registers and 6502 mnemonics are CONTENT
    // rows keyed by address/decode, never concept slots.
    ("mmio_chip", 0xC601),
    ("mmio_register", 0xC602),
    ("rom_image", 0xC603),
    ("machine_memory_map", 0xC604),
];

/// Resolve a **canonical-concept** string to its stable `u16` codebook id via
/// [`CODEBOOK`]. `None` for an unpromoted concept (not in the codebook).
///
/// This resolves canonical-shaped names only (e.g. `"project_work_item"`). For
/// curator-shaped aliases (`"Issue"`, `"WorkPackage"`), normalize through OGAR
/// `ogar_vocab::canonical_concept` first — that alias table stays in `ogar-vocab`,
/// out of the zero-dep contract.
#[inline]
#[must_use]
pub fn canonical_concept_id(concept: &str) -> Option<u16> {
    CODEBOOK
        .iter()
        .find_map(|&(name, id)| (name == concept).then_some(id))
}

/// A curator-agnostic label binding: a consumer-local `label`, its OGAR codebook
/// `id` (binary identity), and the portable `canonical` symbol. Mirrors OGAR
/// `ogar_vocab::LabelDTO` (wire-compatible). Identity comparison uses `id`;
/// AST/planner emission uses `canonical`; presentation uses `label`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct LabelDTO {
    /// Consumer-local label. Not normalized by the contract.
    pub label: String,
    /// OGAR codebook binary identity (the classid's canon half — the HIGH u16
    /// since the 2026-07-02 flip).
    pub id: u16,
    /// Canonical-AST label — the portable curator-agnostic symbol.
    pub canonical: String,
}

impl LabelDTO {
    /// Build a `LabelDTO` from a **canonical-shaped** concept string. `None` if the
    /// concept is not in [`CODEBOOK`]. (Contract counterpart of OGAR's
    /// `from_alias`, minus curator-alias normalization — see the module docs:
    /// pass a canonical concept, or normalize via `ogar-vocab` first.)
    #[must_use]
    pub fn from_canonical(concept: impl Into<String>) -> Option<Self> {
        let canonical = concept.into();
        let id = canonical_concept_id(&canonical)?;
        Some(Self {
            label: canonical.clone(),
            id,
            canonical,
        })
    }

    /// `id` rendered as **2 little-endian bytes** — the wire contract. Roundtrips
    /// via `u16::from_le_bytes`. Byte order matches the [`NodeGuid`](crate::NodeGuid) LE layout, so
    /// this is exactly the classid's canon half on the wire: bytes 2..4 of the
    /// little-endian classid since the 2026-07-02 flip (bytes 0..2 before it).
    #[inline]
    #[must_use]
    pub fn id_le(&self) -> [u8; 2] {
        self.id.to_le_bytes()
    }
}

#[cfg(test)]
mod tests {

    /// **Ontology is a reserved, zero-vocabulary-row domain — same posture
    /// as OSINT.** An empty answer here is correct: the OBO reference
    /// concepts live in the producer crate `ogar-obo`, never in this shared
    /// mirror (see the `CODEBOOK` doc comment on the 0x03XX block for the
    /// 2026-08-22 mirror commit that got this wrong and was reverted).
    ///
    /// Both halves, on non-trivial input: a domain deliberately left empty
    /// stays empty, and a domain that genuinely IS populated (`ProjectMgmt`)
    /// reports its members — proving the filter isn't just silent for
    /// everything.
    #[test]
    fn concepts_in_domain_answers_for_ontology_and_stays_silent_for_a_reserved_block() {
        let onto: Vec<_> = concepts_in_domain(ConceptDomain::Ontology).collect();
        assert_eq!(
            onto.len(),
            0,
            "Ontology is reserved+row-free by design (OBO concepts live in \
             ogar-obo, not this shared mirror), got {onto:?}"
        );

        // Silence half, non-trivially: OSINT is a real reserved domain that is
        // deliberately row-free, so it must still come back empty.
        assert_eq!(
            concepts_in_domain(ConceptDomain::Osint).count(),
            0,
            "a reserved domain must stay empty — otherwise this filter passes everything"
        );

        // Anti-vacuity: a genuinely populated domain reports its members —
        // proves the filter isn't just silent for every input.
        let proj: Vec<_> = concepts_in_domain(ConceptDomain::ProjectMgmt).collect();
        assert!(
            !proj.is_empty(),
            "ProjectMgmt is populated; an empty answer here would mean the \
             filter passes nothing, not that it correctly filters"
        );
        for (name, id) in &proj {
            assert_eq!(id >> 8, 0x01, "{name} is not in the 0x01 block");
            assert_eq!(canonical_concept_domain(*id), ConceptDomain::ProjectMgmt);
        }

        // Anti-vacuity: the filter really filters.
        assert!(
            proj.len() < CODEBOOK.len(),
            "one domain cannot be the whole codebook"
        );
    }

    use super::*;

    /// The `0xFFXX` block is lance-graph's hardcoded behaviour
    /// (`0xFFFF :: 0xF###`, D-DT64-7). OGAR reserves it (OGAR #365); the
    /// mirror must never carry a concept there either, or a behaviour lens
    /// and a minted concept would share a left half.
    #[test]
    fn no_mirrored_row_lands_in_the_hardcoded_behaviour_block() {
        assert_eq!(HARDCODED_BEHAVIOUR, 0xFFFF);
        assert_eq!(HARDCODED_BEHAVIOUR_DOMAIN, 0xFF);
        for (name, id) in CODEBOOK {
            assert_ne!(
                id >> 8,
                HARDCODED_BEHAVIOUR_DOMAIN,
                "{name} ({id:#06x}) landed in the reserved 0xFFXX block"
            );
        }
        assert_eq!(canonical_concept_id("hardcoded_behaviour"), None);
        assert_eq!(
            canonical_concept_domain(HARDCODED_BEHAVIOUR),
            ConceptDomain::Unassigned
        );
    }
    use crate::NodeGuid;

    #[test]
    fn domain_routes_on_high_byte() {
        assert_eq!(canonical_concept_domain(0x0000), ConceptDomain::Reserved);
        assert_eq!(canonical_concept_domain(0x0101), ConceptDomain::ProjectMgmt);
        assert_eq!(canonical_concept_domain(0x0206), ConceptDomain::Commerce);
        assert_eq!(canonical_concept_domain(0x0401), ConceptDomain::Weather);
        assert_eq!(canonical_concept_domain(0x0700), ConceptDomain::Osint);
        assert_eq!(canonical_concept_domain(0x0801), ConceptDomain::Ocr);
        assert_eq!(canonical_concept_domain(0x0901), ConceptDomain::Health);
        assert_eq!(canonical_concept_domain(0x0A01), ConceptDomain::Anatomy);
        assert_eq!(canonical_concept_domain(0x0B01), ConceptDomain::Auth);
        assert_eq!(canonical_concept_domain(0x0C01), ConceptDomain::Automation);
        assert_eq!(canonical_concept_domain(0x0C09), ConceptDomain::Automation);
        assert_eq!(canonical_concept_domain(0x0D01), ConceptDomain::HR);
        assert_eq!(canonical_concept_domain(0x0D04), ConceptDomain::HR);
        assert_eq!(canonical_concept_domain(0x0500), ConceptDomain::Crm);
        assert_eq!(canonical_concept_domain(0x0501), ConceptDomain::Crm);
        assert_eq!(canonical_concept_domain(0x0600), ConceptDomain::Unassigned);
        assert_eq!(canonical_concept_domain(0x0E00), ConceptDomain::Genetics);
        assert_eq!(canonical_concept_domain(0x0F00), ConceptDomain::Geo);
        assert_eq!(canonical_concept_domain(0x0300), ConceptDomain::Ontology);
        assert_eq!(canonical_concept_domain(0x0333), ConceptDomain::Ontology);
        // Blocks (0x17), with its deliberate 0x10-0x16 gap pinned on both
        // sides exactly as OGAR pins it.
        assert_eq!(canonical_concept_domain(0x1000), ConceptDomain::Unassigned);
        assert_eq!(canonical_concept_domain(0x1600), ConceptDomain::Unassigned);
        assert_eq!(canonical_concept_domain(0x1701), ConceptDomain::Blocks);
        assert_eq!(canonical_concept_domain(0x17FF), ConceptDomain::Blocks);
        assert_eq!(canonical_concept_domain(0x1800), ConceptDomain::Chess);
        assert_eq!(
            canonical_concept_domain(0x1900),
            ConceptDomain::Proprioception
        );
        assert_eq!(canonical_concept_domain(0x1A00), ConceptDomain::Myth);
        assert_eq!(canonical_concept_domain(0x1B00), ConceptDomain::Unassigned);
        // The C-band (OGAR PR #276): strata above the Rust substrate.
        assert_eq!(canonical_concept_domain(0xC000), ConceptDomain::JavaRuntime);
        assert_eq!(canonical_concept_domain(0xC0FF), ConceptDomain::JavaRuntime);
        assert_eq!(canonical_concept_domain(0xC100), ConceptDomain::Analytics);
        assert_eq!(
            canonical_concept_domain(0xC400),
            ConceptDomain::BinaryLifting
        );
        // The C2-C3 gap stays Unassigned BY INTENT (slots chosen
        // deliberately, C4 = the blast radius), and the band's edges hold.
        assert_eq!(canonical_concept_domain(0xC200), ConceptDomain::Unassigned);
        assert_eq!(canonical_concept_domain(0xC300), ConceptDomain::Unassigned);
        assert_eq!(canonical_concept_domain(0xBF00), ConceptDomain::Unassigned);
        assert_eq!(canonical_concept_domain(0xC500), ConceptDomain::Unassigned);
        // 0x0C Automation is NOT 0xC0 JavaRuntime -- digit swap, pinned
        // two-sided (the same transposition pin OGAR carries).
        assert_eq!(canonical_concept_domain(0x0C01), ConceptDomain::Automation);
        assert_eq!(canonical_concept_domain(0xC001), ConceptDomain::JavaRuntime);
    }

    #[test]
    fn classid_routes_through_canon_half() {
        assert_eq!(
            classid_concept_domain(NodeGuid::CLASSID_PROJECT),
            ConceptDomain::ProjectMgmt
        );
        assert_eq!(
            classid_concept_domain(NodeGuid::CLASSID_ERP),
            ConceptDomain::Commerce
        );
        assert_eq!(
            classid_concept_domain(NodeGuid::CLASSID_OSINT),
            ConceptDomain::Osint
        );
        assert_eq!(
            classid_concept_domain(NodeGuid::CLASSID_FMA),
            ConceptDomain::Anatomy,
            "FMA anatomy lives in the Anatomy domain (0x0AXX), not Health — \
             cleared the 0x0901 = `patient` collision"
        );
        assert_eq!(
            classid_concept_domain(NodeGuid::CLASSID_DEFAULT),
            ConceptDomain::Reserved
        );
    }

    #[test]
    fn source_domain_maps_to_concept_domain() {
        assert_eq!(
            source_domain_concept("project"),
            Some(ConceptDomain::ProjectMgmt)
        );
        assert_eq!(source_domain_concept("erp"), Some(ConceptDomain::Commerce));
        assert_eq!(
            source_domain_concept("german-erp"),
            Some(ConceptDomain::Commerce)
        );
        assert_eq!(source_domain_concept("nope"), None);
    }

    #[test]
    fn codebook_ids_match_ogar_vocab() {
        assert_eq!(canonical_concept_id("project"), Some(0x0101));
        assert_eq!(canonical_concept_id("project_work_item"), Some(0x0102));
        assert_eq!(canonical_concept_id("project_enabled_module"), Some(0x011A));
        assert_eq!(canonical_concept_id("commercial_line_item"), Some(0x0201));
        assert_eq!(canonical_concept_id("commercial_document"), Some(0x0202));
        assert_eq!(canonical_concept_id("currency_policy"), Some(0x0206));
        assert_eq!(canonical_concept_id("unit_of_measure"), Some(0x020B));
        assert_eq!(canonical_concept_id("erp_polyfill"), Some(0x020C));
        assert_eq!(
            canonical_concept_domain(0x020C),
            ConceptDomain::Commerce,
            "erp_polyfill is a commerce-domain (0x02XX) concept"
        );
        assert_eq!(canonical_concept_id("sap_polyfill"), Some(0x020D));
        assert_eq!(
            canonical_concept_domain(0x020D),
            ConceptDomain::Commerce,
            "sap_polyfill is a commerce-domain (0x02XX) concept"
        );
        assert_eq!(canonical_concept_id("chess_game"), Some(0x1801));
        assert_eq!(canonical_concept_id("chess_piece"), Some(0x1804));
        assert_eq!(canonical_concept_domain(0x1803), ConceptDomain::Chess);
        assert_eq!(canonical_concept_id("proprioception"), Some(0x1901));
        assert_eq!(canonical_concept_id("myth_face"), Some(0x1A01));
        assert_eq!(canonical_concept_id("weather_cell"), Some(0x0401));
        assert_eq!(canonical_concept_id("weather_static_cell"), Some(0x0402));
        assert_eq!(canonical_concept_id("crm_contact"), Some(0x0501));
        assert_eq!(canonical_concept_id("crm_custom_record"), Some(0x050F));
        assert_eq!(
            render_classid_for_concept(AppPrefix::HubSpo, "crm_deal"),
            Some(0x0503_000B)
        );
        assert_eq!(canonical_concept_id("email"), Some(0x0B05));
        assert_eq!(canonical_concept_id("directory_user"), Some(0x0B06));
        assert_eq!(canonical_concept_id("license_assignment"), Some(0x0B09));
        assert_eq!(canonical_concept_id("tenant_credential"), Some(0x0B0A));
        assert_eq!(canonical_concept_domain(0x0B0A), ConceptDomain::Auth);
        assert_eq!(canonical_concept_id("credential_approval"), Some(0x0B0B));
        assert_eq!(canonical_concept_domain(0x0B0B), ConceptDomain::Auth);
        assert_eq!(canonical_concept_id("unicharset"), Some(0x0801));
        assert_eq!(canonical_concept_id("charset"), Some(0x0803));
        assert_eq!(canonical_concept_id("patient"), Some(0x0901));
        assert_eq!(canonical_concept_id("vital_sign"), Some(0x0907));
        assert_eq!(canonical_concept_id("auth_store"), Some(0x0B01));
        assert_eq!(canonical_concept_id("auth_ory_keto"), Some(0x0B04));
        assert_eq!(canonical_concept_id("mars_application"), Some(0x0C01));
        assert_eq!(canonical_concept_id("knowledge_item"), Some(0x0C05));
        assert_eq!(canonical_concept_id("mars_node_template"), Some(0x0C06));
        assert_eq!(canonical_concept_id("automation_trigger"), Some(0x0C09));
        assert_eq!(canonical_concept_id("not_a_concept"), None);
    }

    #[test]
    fn codebook_has_no_duplicate_ids_or_zero_concept_slot() {
        let mut seen = std::collections::HashSet::new();
        for &(name, id) in CODEBOOK {
            assert_ne!(
                id & 0x00FF,
                0x00,
                "{name}: concept slot CC must be non-zero"
            );
            assert!(seen.insert(id), "{name}: duplicate id {id:#06x}");
        }
    }

    #[test]
    fn label_dto_roundtrips_canonical_and_wire() {
        let dto = LabelDTO::from_canonical("project_enabled_module").unwrap();
        assert_eq!(dto.id, 0x011A);
        assert_eq!(dto.canonical, "project_enabled_module");
        assert_eq!(dto.id_le(), [0x1A, 0x01]);
        assert_eq!(u16::from_le_bytes(dto.id_le()), 0x011A);
        assert_eq!(canonical_concept_domain(dto.id), ConceptDomain::ProjectMgmt);
        assert_eq!(
            LabelDTO::from_canonical("Issue"),
            None,
            "curator alias unresolved in contract (normalize via ogar-vocab first)"
        );
    }

    #[test]
    fn app_prefixes_match_ogar_allocation_table() {
        assert_eq!(AppPrefix::Core.prefix(), 0x0000);
        assert_eq!(AppPrefix::OpenProject.prefix(), 0x0001);
        assert_eq!(AppPrefix::Odoo.prefix(), 0x0002);
        assert_eq!(AppPrefix::Woa.prefix(), 0x0003);
        assert_eq!(AppPrefix::Smb.prefix(), 0x0004);
        assert_eq!(AppPrefix::Healthcare.prefix(), 0x0005);
        assert_eq!(AppPrefix::Redmine.prefix(), 0x0007);
        assert_eq!(AppPrefix::Osm.prefix(), 0x0008);
        assert_eq!(AppPrefix::WeatherNext.prefix(), 0x0009);
        assert_eq!(AppPrefix::Spear.prefix(), 0x000A);
        assert_eq!(AppPrefix::HubSpo.prefix(), 0x000B);
        assert_eq!(AppPrefix::Hiro.prefix(), 0x000C);
        for app in [
            AppPrefix::Core,
            AppPrefix::OpenProject,
            AppPrefix::Odoo,
            AppPrefix::Woa,
            AppPrefix::Smb,
            AppPrefix::Healthcare,
            AppPrefix::Redmine,
            AppPrefix::Osm,
            AppPrefix::WeatherNext,
            AppPrefix::Spear,
            AppPrefix::HubSpo,
            AppPrefix::Hiro,
        ] {
            assert_eq!(AppPrefix::from_prefix(app.prefix()), Some(app));
        }
        assert_eq!(AppPrefix::from_prefix(0x0006), None);
        assert_eq!(AppPrefix::from_prefix(0x000D), None);
        // A HIRO machine renders with the automation concept in the canon half.
        assert_eq!(
            render_classid_for_concept(AppPrefix::Hiro, "mars_machine"),
            Some(0x0C04_000C)
        );
    }

    #[test]
    fn render_classid_composes_decomposes_and_preserves_the_concept_half() {
        assert_eq!(render_classid(0x0001, 0x0102), 0x0102_0001);
        assert_eq!(render_classid(0x0007, 0x0102), 0x0102_0007);

        let pat = render_classid_for_concept(AppPrefix::Healthcare, "patient").unwrap();
        assert_eq!(pat, 0x0901_0005);
        assert_eq!(classid_app_prefix(pat), 0x0005);
        assert_eq!(classid_concept(pat), 0x0901);
        assert_eq!(
            AppPrefix::from_prefix(classid_app_prefix(pat)),
            Some(AppPrefix::Healthcare)
        );
        assert_eq!(
            canonical_concept_domain(classid_concept(pat)),
            ConceptDomain::Health
        );

        let core = render_classid(0x0000, 0x0102);
        assert_eq!(core, (0x0102u32) << 16);
        assert_eq!(classid_concept(core), 0x0102);

        let op = AppPrefix::OpenProject.render(0x0103);
        let rm = AppPrefix::Redmine.render(0x0103);
        assert_ne!(
            classid_app_prefix(op),
            classid_app_prefix(rm),
            "render lenses differ"
        );
        assert_eq!(
            classid_concept(op),
            classid_concept(rm),
            "concept is shared"
        );

        assert_eq!(
            render_classid_for_concept(AppPrefix::Healthcare, "nope"),
            None
        );
    }

    #[test]
    fn classid_split_compose_round_trips_under_both_orders() {
        let samples: &[(u16, u16)] = &[
            (0x0700, 0x0000),
            (0x0701, 0x1000),
            (0x0A01, 0x1000),
            (0x0E01, 0x1000),
            (0x0901, 0x0005),
            (0x0000, 0x0000),
            (0xFFFF, 0xFFFF),
        ];
        for &(canon, custom) in samples {
            for order in [ClassidOrder::CanonLow, ClassidOrder::CanonHigh] {
                let id = compose_classid_with(order, canon, custom);
                assert_eq!(
                    split_classid_with(order, id),
                    (canon, custom),
                    "split∘compose must be identity under {order:?}"
                );
            }
        }
    }

    #[test]
    fn classid_flip_is_involutive_and_p1_pins_target_order() {
        assert_eq!(CLASSID_ORDER, ClassidOrder::CanonHigh);
        for id in [
            0x0000_0700u32,
            0x1000_0700,
            0x1000_0A01,
            0x1000_0E00,
            0x0701_1000,
            0x0A01_1000,
            0x0E01_1000,
            0x0005_0901,
            0x0000_0000,
            0xFFFF_FFFF,
        ] {
            assert_eq!(
                flip_classid(flip_classid(id)),
                id,
                "flip must be involutive"
            );
        }
    }

    #[test]
    fn classid_route_through_matrix_under_active_and_legacy_order() {
        for &(_, concept) in CODEBOOK {
            for prefix in [0x0000u16, 0x0001, 0x0005, 0x1000] {
                let id = render_classid(prefix, concept);
                assert_eq!(id, ((concept as u32) << 16) | (prefix as u32));
                assert_eq!(classid_concept(id), concept);
                assert_eq!(classid_app_prefix(id), prefix);
                assert_eq!(classid_canon(id), (id >> 16) as u16);
                assert_eq!(classid_custom(id), id as u16);
                assert_eq!(
                    classid_concept_domain(id),
                    canonical_concept_domain(concept),
                    "domain routing invariant under the route-through"
                );

                let legacy = compose_classid_with(ClassidOrder::CanonLow, concept, prefix);
                assert_eq!(legacy, ((prefix as u32) << 16) | (concept as u32));
                assert_eq!(
                    split_classid_with(ClassidOrder::CanonLow, legacy),
                    (concept, prefix)
                );
                assert_eq!(flip_classid(legacy), id);
            }
        }
    }

    #[test]
    fn classid_canon_compat_reads_both_stored_forms() {
        for id in [0x0901_0005u32, 0x0701_1000, 0x0102_0001, 0x0700_0000] {
            assert_eq!(classid_canon_compat(id), classid_canon(id));
        }
        assert_eq!(classid_canon_compat(0x0000_0901), 0x0901);
        assert_eq!(classid_canon_compat(0x0005_0901), 0x0901);
        assert_eq!(classid_canon_compat(0x1000_0700), 0x0700);
        assert_eq!(classid_canon_compat(0x0000_0000), 0x0000);
    }

    #[test]
    fn no_class_collapse_under_canon_high() {
        let osint = compose_classid_with(ClassidOrder::CanonHigh, 0x0701, 0x1000);
        let fma = compose_classid_with(ClassidOrder::CanonHigh, 0x0A01, 0x1000);
        let cpic = compose_classid_with(ClassidOrder::CanonHigh, 0x0E01, 0x1000);
        assert_eq!((osint, fma, cpic), (0x0701_1000, 0x0A01_1000, 0x0E01_1000));

        let canons = [
            split_classid_with(ClassidOrder::CanonHigh, osint).0,
            split_classid_with(ClassidOrder::CanonHigh, fma).0,
            split_classid_with(ClassidOrder::CanonHigh, cpic).0,
        ];
        assert_eq!(
            canons,
            [0x0701, 0x0A01, 0x0E01],
            "canon halves stay distinct"
        );
        assert_eq!(
            [osint as u16, fma as u16, cpic as u16],
            [0x1000, 0x1000, 0x1000],
            "naive `as u16` post-flip = total class collapse (why it is forbidden)"
        );
    }
}
