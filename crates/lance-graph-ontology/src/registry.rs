//! `OntologyRegistry` — the in-memory dictionary + (optional) Lance cache.
//!
//! The registry is the single canonical surface for the new crate. It does
//! three things:
//!
//! 1. Hydrates from a TTL root via [`OntologyRegistry::hydrate_once`] (or
//!    its sync sibling [`OntologyRegistry::hydrate_once_sync`]). Idempotent
//!    via SHA256 of the TTL root.
//! 2. Resolves `(bridge_id, public_name)` → `SchemaPtr` and OGIT URI →
//!    `SchemaPtr` for the hot path.
//! 3. Persists rows to a Lance dataset (under the `lance-cache` feature).
//!    Without that feature the registry is in-memory only — sufficient for
//!    tests and for consumers that re-hydrate from TTL on every start.
//!
//! Carrier-method doctrine throughout: methods on the registry, not free
//! functions on registry state.

use crate::error::{Error, Result};
use crate::field_basis::{next_basis, FieldSlot};
use crate::hydrators::owl::{ContextBundle, EntityId};
use crate::namespace::{NamespaceId, SchemaPtr};
use crate::namespace_registry::NamespaceRegistry;
use crate::proposal::{
    AttributeProvenance, HydrationFailure, HydrationReport, IdentityCodec, MappingHandle,
    MappingProposal, MappingProposalKind, MappingRow, ProvenanceBundle, QualiaMeta,
};
use crate::semantic_types::SemanticTypeMap;
use crate::ttl_parse::{parse_ttl_directory_with_provenance, ttl_root_checksum};
use lance_graph_contract::canonical_node::NodeGuid;
use lance_graph_contract::class_view::ClassId;
use lance_graph_contract::hhtl::NiblePath;
use lance_graph_contract::property::{Marking, SemanticType};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::RwLock;
use std::time::{SystemTime, UNIX_EPOCH};

// Canonical namespace → ontology_context_id lookup for
// `RegistryState::append`. Delegates to
// [`NamespaceRegistry::seed_context_id`] (the public accessor), which
// wraps a process-static `LazyLock<NamespaceRegistry>` constructed
// from `seed_defaults()`. Bridges that synthesize SchemaPtrs use the
// same accessor so the context_id stamping stays consistent across
// the registry's append path and the bridge codebook path.

/// The single ontology registry.
pub struct OntologyRegistry {
    inner: RwLock<RegistryState>,
    sem_map: SemanticTypeMap,
    #[cfg_attr(not(feature = "lance-cache"), allow(dead_code))]
    lance_path: Option<PathBuf>,
}

#[derive(Default)]
struct RegistryState {
    rows: Vec<MappingRow>,
    by_bridge_name: HashMap<(String, String), u32>,
    by_uri: HashMap<String, u32>,
    by_namespace: HashMap<String, NamespaceId>,
    namespace_order: Vec<String>,
    last_root_checksum: Option<String>,
    /// Pattern-D meta-structure bundles, keyed by OGIT `G` slot. Each
    /// bundle owns the per-G IRI interning table plus the cascade edge
    /// whitelist registered via `register_edge_types`. Populated by the
    /// per-ontology hydrators in `crate::hydrators` (e.g. `hydrate_dolce`).
    bundles: HashMap<u32, ContextBundle>,
    /// DECISION-3 (frugal north-star): the bijective class-pair table
    /// `entity_type ↔ NiblePath`. One structure, three readings — the
    /// template registry (same canonical class ⇒ same template id), the
    /// dedup index, and the Eineindeutigkeit witness the round-trip test
    /// proves. In-memory only: hydration / replay re-registers pairs
    /// (lance-cache persistence of the pair table is tracked in TECH_DEBT).
    path_by_type: HashMap<u16, NiblePath>,
    type_by_path: HashMap<NiblePath, u16>,
    /// Each class's ordered field-basis history, by entity type: revision `n`
    /// is element `n - 1`. Grown only by `append` under the register law of
    /// [`crate::field_basis`]; rebuilt on replay from the rows' explicit
    /// `(schema_rev, field_basis)`, never from the order rows are read in.
    bases: HashMap<u16, Vec<Vec<FieldSlot>>>,
    /// How many leading `rows` the Lance dictionary already holds, so a flush
    /// appends only rows it does not.
    #[cfg_attr(not(feature = "lance-cache"), allow(dead_code))]
    persisted: usize,
    /// A row the dictionary already holds was changed in place (provenance
    /// or thinking style attached after it was written): the next flush
    /// rewrites the record instead of appending.
    #[cfg_attr(not(feature = "lance-cache"), allow(dead_code))]
    dirty: bool,
}

impl OntologyRegistry {
    /// In-memory registry. Lance persistence is disabled.
    pub fn new_in_memory() -> Self {
        Self {
            inner: RwLock::new(RegistryState::default()),
            sem_map: SemanticTypeMap::defaults().clone(),
            lance_path: None,
        }
    }

    /// In-memory registry with a custom semantic-type map.
    pub fn with_semantic_types(sem: SemanticTypeMap) -> Self {
        Self {
            inner: RwLock::new(RegistryState::default()),
            sem_map: sem,
            lance_path: None,
        }
    }

    /// Lance-backed registry. Opens the dataset at `lance_path` (creating
    /// it if missing) and replays the dictionary into memory. Async because
    /// Lance's I/O surface is async.
    #[cfg(feature = "lance-cache")]
    pub async fn open(lance_path: &Path) -> Result<Self> {
        use crate::lance_cache::LanceWriter;
        let writer = LanceWriter::open_or_create(lance_path).await?;
        let mut state = RegistryState::default();
        for row in writer.replay().await? {
            state.absorb_row(row);
        }
        state.rebuild_bases().map_err(Error::other)?;
        state.persisted = state.rows.len();
        state.last_root_checksum = writer.last_root_checksum().await?;
        Ok(Self {
            inner: RwLock::new(state),
            sem_map: SemanticTypeMap::defaults().clone(),
            lance_path: Some(lance_path.to_path_buf()),
        })
    }

    /// Sync hydration. Reads TTL files under `ttl_root`, parses each, and
    /// appends every produced `MappingProposal` to the in-memory dictionary.
    /// Idempotent: skips parsing if the TTL root checksum matches the last
    /// hydration. Lance persistence is NOT touched here — see
    /// [`OntologyRegistry::hydrate_once`] for the persisted variant.
    pub fn hydrate_once_sync(
        &self,
        ttl_root: &Path,
        namespaces: &[&str],
    ) -> Result<HydrationReport> {
        let root_checksum = ttl_root_checksum(ttl_root)?;
        if let Some(prev) = &self.inner.read().unwrap().last_root_checksum {
            if prev == &root_checksum {
                return Ok(HydrationReport {
                    from_cache: true,
                    ..Default::default()
                });
            }
        }

        // Codex P2 fix (2026-05-07): single-walk variant returns the
        // ProvenanceBundles too. Previously parse_ttl_directory dropped
        // bundles, so MappingRow.attribute_sources stayed empty in the
        // production hydration path.
        let (proposals, bundles, failures) =
            parse_ttl_directory_with_provenance(ttl_root, "ogit", &self.sem_map, namespaces)?;
        if proposals.is_empty() && failures.is_empty() {
            return Err(Error::EmptyHydration(ttl_root.to_path_buf()));
        }

        let mut report = HydrationReport {
            failures: failures.clone(),
            failed: failures.len() as u32,
            ..Default::default()
        };
        let mut state = self.inner.write().unwrap();
        let mut seen_namespaces: std::collections::BTreeSet<String> = Default::default();
        // URIs whose declaration was refused: their earlier accepted row
        // keeps its provenance.
        let mut refused: std::collections::HashSet<String> = Default::default();
        for proposal in proposals {
            seen_namespaces.insert(proposal.namespace.clone());
            let uri = proposal.ogit_uri.as_str().to_string();
            match state.append(proposal, &self.sem_map) {
                AppendOutcome::Inserted(_) => report.registered += 1,
                AppendOutcome::Idempotent => report.skipped_idempotent += 1,
                AppendOutcome::Failed(reason) => {
                    refused.insert(uri);
                    report.failed += 1;
                    report.failures.push(HydrationFailure {
                        source: ttl_root.display().to_string(),
                        reason,
                    });
                }
            }
        }
        // Codex P2 fix (2026-05-07): attach the harvested provenance
        // bundles AFTER all proposals are appended so by_uri is fully
        // populated. We do this inside the existing write-lock to
        // avoid the deadlock that public attach_provenance would hit
        // (which acquires its own write-lock).
        let mut attached = 0u32;
        for bundle in &bundles {
            if refused.contains(&bundle.entity_uri) {
                continue;
            }
            if let Some(idx) = state.by_uri.get(&bundle.entity_uri).copied() {
                state.set_attribute_sources(idx as usize, &bundle.attribute_sources);
                attached += 1;
            }
        }
        report.provenance_attached = attached;
        state.last_root_checksum = Some(root_checksum);
        report.namespaces_seen = seen_namespaces.into_iter().collect();
        Ok(report)
    }

    /// Async hydration. Same as `hydrate_once_sync` but additionally
    /// persists newly-registered rows to the Lance dataset (when the
    /// crate is built with `lance-cache`). Without `lance-cache` it is
    /// equivalent to `hydrate_once_sync` and is provided for API parity.
    #[cfg(feature = "lance-cache")]
    pub async fn hydrate_once(
        &self,
        ttl_root: &Path,
        namespaces: &[&str],
    ) -> Result<HydrationReport> {
        let report = self.hydrate_once_sync(ttl_root, namespaces)?;
        if report.from_cache {
            return Ok(report);
        }
        if let Some(lance_path) = &self.lance_path {
            use crate::lance_cache::LanceWriter;
            let writer = LanceWriter::open_or_create(lance_path).await?;
            // Append only the rows the dictionary does not hold yet (flushing
            // the whole vector appended every replayed row a second time).
            // Rewrite the whole record instead when a held row changed in
            // place, or when the dictionary is gone (invalidated), so it never
            // holds a later revision without the earlier ones.
            let invalidated = !writer.dictionary_path().exists();
            let (rows, rewrite, len): (Vec<MappingRow>, bool, usize) = {
                let state = self.inner.read().unwrap();
                if invalidated || state.dirty {
                    (state.rows.clone(), true, state.rows.len())
                } else {
                    (
                        state.rows[state.persisted..].to_vec(),
                        false,
                        state.rows.len(),
                    )
                }
            };
            if rewrite {
                writer.rewrite(&rows).await?;
            } else {
                writer.flush(&rows).await?;
            }
            {
                let mut state = self.inner.write().unwrap();
                state.persisted = len;
                state.dirty = false;
            }
            // Clone the checksum out of the read guard before the await so
            // clippy::await_holding_lock stays green.
            let last_checksum = self.inner.read().unwrap().last_root_checksum.clone();
            if let Some(cs) = last_checksum {
                writer.set_last_root_checksum(&cs).await?;
            }
        }
        Ok(report)
    }

    /// Append a single proposal directly. Used by schema scanners and
    /// customer admin forms.
    pub fn append_mapping(&self, proposal: MappingProposal) -> Result<MappingHandle> {
        let mut state = self.inner.write().unwrap();
        match state.append(proposal, &self.sem_map) {
            AppendOutcome::Inserted(handle) => Ok(handle),
            AppendOutcome::Idempotent => {
                // Resolve back the existing handle.
                let bridge_id = state
                    .rows
                    .last()
                    .map(|r| r.bridge_id.clone())
                    .unwrap_or_default();
                let public_name = state
                    .rows
                    .last()
                    .map(|r| r.public_name.clone())
                    .unwrap_or_default();
                let key = (bridge_id, public_name);
                let idx = *state
                    .by_bridge_name
                    .get(&key)
                    .ok_or_else(|| Error::other("idempotent append produced no row index"))?;
                let row = &state.rows[idx as usize];
                Ok(MappingHandle {
                    schema_ptr: row.schema_ptr,
                    row_index: idx,
                })
            }
            AppendOutcome::Failed(reason) => Err(Error::other(reason)),
        }
    }

    /// Resolve `(bridge_id, public_name)` → `SchemaPtr`.
    pub fn resolve(&self, bridge_id: &str, public_name: &str) -> Option<SchemaPtr> {
        let state = self.inner.read().unwrap();
        let key = (bridge_id.to_string(), public_name.to_string());
        state
            .by_bridge_name
            .get(&key)
            .map(|idx| state.rows[*idx as usize].schema_ptr)
    }

    /// Resolve raw OGIT URI → `SchemaPtr`.
    pub fn resolve_uri(&self, ogit_uri: &str) -> Option<SchemaPtr> {
        let state = self.inner.read().unwrap();
        state
            .by_uri
            .get(ogit_uri)
            .map(|idx| state.rows[*idx as usize].schema_ptr)
    }

    /// Get the full row for a given OGIT URI.
    pub fn row_for_uri(&self, ogit_uri: &str) -> Option<MappingRow> {
        let state = self.inner.read().unwrap();
        state
            .by_uri
            .get(ogit_uri)
            .map(|idx| state.rows[*idx as usize].clone())
    }

    /// Look up a namespace's `NamespaceId` (G).
    pub fn namespace_id(&self, name: &str) -> Option<NamespaceId> {
        self.inner.read().unwrap().by_namespace.get(name).copied()
    }

    /// Names of all known namespaces, in registration order (1-indexed in
    /// the returned slice; `NamespaceId(0)` is reserved for unknown).
    pub fn namespace_names(&self) -> Vec<String> {
        self.inner.read().unwrap().namespace_order.clone()
    }

    /// Enumerate all rows under a given namespace.
    pub fn enumerate(&self, namespace: &str) -> Vec<MappingRow> {
        let state = self.inner.read().unwrap();
        let id = match state.by_namespace.get(namespace) {
            Some(id) => *id,
            None => return Vec::new(),
        };
        state
            .rows
            .iter()
            .filter(|r| r.namespace_id == id)
            .cloned()
            .collect()
    }

    /// Count the rows in the dictionary.
    pub fn len(&self) -> usize {
        self.inner.read().unwrap().rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.inner.read().unwrap().rows.is_empty()
    }

    /// Thread a [`ProvenanceBundle`] onto its row (FIX-3, consumes
    /// [`crate::ttl_parse::parse_with_provenance`] — no re-walk).
    pub fn attach_provenance(&self, bundle: &ProvenanceBundle) -> bool {
        let mut s = self.inner.write().unwrap();
        s.by_uri
            .get(&bundle.entity_uri)
            .copied()
            .map(|idx| s.set_attribute_sources(idx as usize, &bundle.attribute_sources))
            .is_some()
    }

    /// Attach a `ThinkingStyle` (D-PARITY-V2-12) to the row at `ogit_uri`.
    pub fn attach_thinking_style(
        &self,
        ogit_uri: &str,
        style: lance_graph_contract::thinking::ThinkingStyle,
    ) -> bool {
        let mut s = self.inner.write().unwrap();
        s.by_uri
            .get(ogit_uri)
            .copied()
            .map(|idx| {
                s.rows[idx as usize].thinking_style = Some(style);
                s.touch(idx as usize);
            })
            .is_some()
    }

    /// Resolve a `BindSpace.entity_type` index to its row (D-CASCADE-V1-7).
    ///
    /// Post-DECISION-3 dedup one template id can own N rows (one per
    /// bridge / namespace mapping of the same canonical class); this
    /// returns the FIRST — the mint row, stable in registration order.
    /// All rows with one id share the canonical URI, so URI-derived
    /// readings (DOLCE classification, shape) are unambiguous. For the
    /// full set use [`OntologyRegistry::rows_with_entity_type`].
    pub fn enumerate_first_with_entity_type_id(&self, entity_type_id: u16) -> Option<MappingRow> {
        let s = self.inner.read().unwrap();
        s.rows
            .iter()
            .find(|r| r.schema_ptr.entity_type_id() == entity_type_id)
            .cloned()
    }

    /// All rows sharing a template `entity_type` — the multi-row reading
    /// after DECISION-3 dedup (one template id, N bridge/namespace rows).
    /// The first element is the mint row.
    pub fn rows_with_entity_type(&self, entity_type_id: u16) -> Vec<MappingRow> {
        let s = self.inner.read().unwrap();
        s.rows
            .iter()
            .filter(|r| r.schema_ptr.entity_type_id() == entity_type_id)
            .cloned()
            .collect()
    }

    /// Pair a minted template `entity_type` with its [`NiblePath`] (the
    /// Abstammung-tree address). Enforces Eineindeutigkeit both ways
    /// (DECISION-2 enforcement (a)): one type ↔ one path; re-registering
    /// the SAME pair is idempotent-`Ok`; a conflicting pair, an unminted
    /// type, or the EMPTY no-route sentinel is an error. Failed
    /// registrations leave no residue.
    pub fn register_class_path(&self, entity_type_id: u16, path: NiblePath) -> Result<()> {
        if path == NiblePath::EMPTY {
            return Err(Error::other(
                "NiblePath::EMPTY is the no-route sentinel, not a class address",
            ));
        }
        let mut state = self.inner.write().unwrap();
        if !state
            .rows
            .iter()
            .any(|r| r.schema_ptr.entity_type_id() == entity_type_id)
        {
            return Err(Error::other(format!(
                "entity_type {entity_type_id} was never minted"
            )));
        }
        match (
            state.path_by_type.get(&entity_type_id).copied(),
            state.type_by_path.get(&path).copied(),
        ) {
            (Some(p), _) if p == path => Ok(()),
            (Some(p), _) => Err(Error::other(format!(
                "bijection conflict: entity_type {entity_type_id} is paired with {p:?}, refusing {path:?}"
            ))),
            (None, Some(t)) => Err(Error::other(format!(
                "bijection conflict: {path:?} is paired with entity_type {t}, refusing {entity_type_id}"
            ))),
            (None, None) => {
                state.path_by_type.insert(entity_type_id, path);
                state.type_by_path.insert(path, entity_type_id);
                Ok(())
            }
        }
    }

    /// The bijective derived view: `entity_type → NiblePath`.
    /// The exact class identity is `entity_type:u16`; the path is the canonical
    /// HHTL tree address (the canon's `classid·HEEL·HIP·TWIG` prefix is resolved
    /// from the class registry, not stored as a key field beyond what the
    /// `NodeGuid` carries).
    pub fn niblepath_of(&self, entity_type_id: u16) -> Option<NiblePath> {
        self.inner
            .read()
            .unwrap()
            .path_by_type
            .get(&entity_type_id)
            .copied()
    }

    /// The bijective reverse: `NiblePath → entity_type`.
    pub fn entity_type_of(&self, path: NiblePath) -> Option<u16> {
        self.inner.read().unwrap().type_by_path.get(&path).copied()
    }

    /// **OGAR → ClassView wiring.** Resolve an OGAR node's [`NodeGuid`] to its
    /// ontology class (`entity_type` / [`ClassId`]) — the single link that lets a
    /// node row carrying a `classid` reach its class shape through
    /// [`RegistryClassView`](crate::class_resolver::RegistryClassView), which keys
    /// on the returned `entity_type`.
    ///
    /// Composes the two halves that already existed but were never chained: the
    /// canon GUID→NiblePath fold ([`NiblePath::from_guid_prefix`] — root-first
    /// `classid_lo · HEEL · HIP · TWIG`) and this registry's `NiblePath →
    /// entity_type` bijection ([`Self::entity_type_of`]).
    ///
    /// Returns `None` when the GUID's classid carries a nonzero CUSTOM half
    /// (a render lens or the V3 marker — the v1 fold refuses the lossy case,
    /// no silent collision; a pre-flip canon-low id still folds) OR when no class is
    /// registered at the folded path (zero-fallback: an unbound GUID resolves to
    /// no class, never a panic). The `classid_lo ↔ entity_type` correspondence is
    /// the registrar's invariant: `register_class_path(t,
    /// NiblePath::from_guid_prefix(guid))` makes `class_id_for_guid(guid) ==
    /// Some(t)` (see `class_id_for_guid_wires_ogar_guid_to_classview`).
    pub fn class_id_for_guid(&self, guid: &NodeGuid) -> Option<ClassId> {
        let path = NiblePath::from_guid_prefix(guid)?;
        self.entity_type_of(path)
    }

    /// Export the registry to an OGIT-shaped TTL fragment for the named
    /// namespace. Used by the Lance ↔ OGIT round-trip and for fork PRs
    /// that promote schema-scanner suggestions back into the canonical
    /// vocabulary.
    pub fn export_ttl(&self, namespace: &str, out: &Path) -> Result<()> {
        let rows = self.enumerate(namespace);
        let mut buf = String::new();
        buf.push_str("@prefix ogit: <http://www.purl.org/ogit/> .\n");
        buf.push_str("@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n");
        buf.push_str("@prefix dcterms: <http://purl.org/dc/terms/> .\n");
        buf.push_str(&format!(
            "@prefix ogit.{ns}: <http://www.purl.org/ogit/{ns}/> .\n\n",
            ns = namespace
        ));
        for row in rows {
            let name = row.ogit_uri.name().unwrap_or("Unknown");
            let kind = row.kind.as_str();
            buf.push_str(&format!("# kind: {kind}; bridge: {}\n", row.bridge_id));
            buf.push_str(&format!("ogit.{}:{}\n", namespace, name));
            buf.push_str("\ta rdfs:Class ;\n");
            buf.push_str("\trdfs:subClassOf ogit:Entity ;\n");
            buf.push_str(&format!("\trdfs:label \"{}\" ;\n", name));
            buf.push_str(&format!(
                "\tdcterms:source \"{}\" .\n\n",
                row.source_uri.replace('"', "'")
            ));
        }
        std::fs::write(out, buf).map_err(|source| Error::Io {
            path: out.to_path_buf(),
            source,
        })?;
        Ok(())
    }

    // ── Pattern D: Meta-Structure Hydration surface ────────────────────────
    //
    // Per-G bundle registration + cascade edge-type whitelist. Populated by
    // the per-ontology hydrators in `crate::hydrators` (DOLCE+DUL today;
    // OWL-Time / PROV-O / QUDT / FIBO / schema.org / … in the bO-* series).

    /// Register a Pattern-D [`ContextBundle`] at `bundle.g`. Re-registering
    /// the same `G` slot overwrites the prior entry — bumping a version is a
    /// new `(g, version)` tuple in `OGIT::*_V*` and a separate slot.
    pub fn register_bundle(&self, bundle: ContextBundle) {
        let mut state = self.inner.write().unwrap();
        state.bundles.insert(bundle.g, bundle);
    }

    /// Clone-out the [`ContextBundle`] registered at `g`. Returns `None`
    /// when nothing is registered yet. Cloning a `ContextBundle` is cheap:
    /// the per-G IRI interning table lives behind an `Arc<OntologySlot>`,
    /// so only the small fields (g, version, domain name, edge-type Vec)
    /// allocate.
    pub fn bundle_for(&self, g: u32) -> Option<ContextBundle> {
        let state = self.inner.read().unwrap();
        state.bundles.get(&g).map(|b| ContextBundle {
            g: b.g,
            version: b.version,
            domain_name: b.domain_name.clone(),
            inherits_from: b.inherits_from,
            ontology: b.ontology.clone(),
            edge_types: b.edge_types.clone(),
        })
    }

    /// Append cascade-edge IRIs to the whitelist for `g`. Idempotent per
    /// IRI: re-registering an already-known edge IRI is a no-op. Fails when
    /// no bundle is registered yet at `g` — register the bundle first
    /// (typically via a `hydrate_*` glue function) and then declare the
    /// edge whitelist.
    pub fn register_edge_types(&self, g: u32, edges: &[&str]) -> std::result::Result<(), String> {
        let mut state = self.inner.write().unwrap();
        let bundle = state
            .bundles
            .get_mut(&g)
            .ok_or_else(|| format!("no ContextBundle registered at G={g}"))?;
        for e in edges {
            if !bundle.edge_types.iter().any(|x| x == *e) {
                bundle.edge_types.push((*e).to_string());
            }
        }
        Ok(())
    }

    /// Return the cascade edge-IRI whitelist registered for `g`, or `None`
    /// when no bundle is registered at that slot. Returns an empty vector
    /// when a bundle exists but no edges have been declared yet.
    pub fn edge_types_for(&self, g: u32) -> Option<Vec<String>> {
        let state = self.inner.read().unwrap();
        state.bundles.get(&g).map(|b| b.edge_types.clone())
    }

    /// Number of named IRIs interned under `g`. `None` when no bundle is
    /// registered.
    pub fn entity_count_for(&self, g: u32) -> Option<u32> {
        let state = self.inner.read().unwrap();
        state.bundles.get(&g).map(|b| b.entity_count())
    }

    /// Resolve an IRI under `g` to its interned `u32` entity id, or `None`
    /// when the IRI was never seen during hydration.
    pub fn resolve_iri_in(&self, g: u32, iri: &str) -> Option<EntityId> {
        let state = self.inner.read().unwrap();
        state.bundles.get(&g).and_then(|b| b.resolve_iri(iri))
    }

    /// The ordered field-basis history of class `entity_type_id`: revision
    /// `n` is element `n - 1`, every register position kept (retired ones
    /// included). `None` when the class declared no basis.
    pub fn field_basis_history(&self, entity_type_id: u16) -> Option<Vec<Vec<FieldSlot>>> {
        let state = self.inner.read().unwrap();
        state.bases.get(&entity_type_id).cloned()
    }

    /// Every class's field-basis history, by entity type.
    pub fn field_basis_histories(&self) -> Vec<(u16, Vec<Vec<FieldSlot>>)> {
        let state = self.inner.read().unwrap();
        state.bases.iter().map(|(t, h)| (*t, h.clone())).collect()
    }
}

enum AppendOutcome {
    Inserted(MappingHandle),
    Idempotent,
    Failed(String),
}

impl RegistryState {
    /// Mark row `idx` changed in place; see `dirty`.
    fn touch(&mut self, idx: usize) {
        if idx < self.persisted {
            self.dirty = true;
        }
    }

    fn set_attribute_sources(&mut self, idx: usize, sources: &[AttributeProvenance]) {
        if self.rows[idx].attribute_sources != sources {
            self.rows[idx].attribute_sources = sources.to_vec();
            self.touch(idx);
        }
    }

    fn append(&mut self, proposal: MappingProposal, sem: &SemanticTypeMap) -> AppendOutcome {
        let key = (proposal.bridge_id.clone(), proposal.public_name.clone());
        if let Some(existing) = self.by_bridge_name.get(&key) {
            let row = &self.rows[*existing as usize];
            if row.checksum == proposal.checksum {
                return AppendOutcome::Idempotent;
            }
        }
        // The class's ordered field basis (`field_basis`), checked before
        // anything is allocated so a refused declaration leaves no trace.
        // `None`: the proposal declares no basis; `Some(None)`: unchanged;
        // `Some(Some(b))`: `b` is the class's next revision.
        let existing_type = self
            .by_uri
            .get(proposal.ogit_uri.as_str())
            .map(|idx| self.rows[*idx as usize].schema_ptr.entity_type_id());
        let basis_step = match &proposal.kind {
            MappingProposalKind::Entity { fields, .. } if !fields.is_empty() => {
                let current = existing_type
                    .and_then(|t| self.bases.get(&t))
                    .and_then(|h| h.last())
                    .map(Vec::as_slice);
                match next_basis(current, fields) {
                    Ok(step) => Some(step),
                    Err(e) => {
                        return AppendOutcome::Failed(format!(
                            "field basis of {}: {e}",
                            proposal.ogit_uri.as_str()
                        ))
                    }
                }
            }
            _ => None,
        };
        // Allocate or look up the namespace id.
        let namespace_id = if let Some(id) = self.by_namespace.get(&proposal.namespace) {
            *id
        } else {
            let next = (self.namespace_order.len() + 1) as u8;
            if next == 0 {
                return AppendOutcome::Failed("namespace overflow".to_string());
            }
            let id = NamespaceId(next);
            self.by_namespace.insert(proposal.namespace.clone(), id);
            self.namespace_order.push(proposal.namespace.clone());
            id
        };

        let kind = proposal.schema_kind();
        // DECISION-3 mint discipline (frugal north-star): the canonical class
        // URI is the template identity — a URI already in the dictionary
        // REUSES its entity_type (new row for another bridge / namespace,
        // SAME template id; `(namespace, entity_type)` = (domain, shared
        // shape)). Fresh mints stay global append-order and monotone: a
        // deduped row still grows `rows`, so `rows.len()+1` strictly exceeds
        // every previously minted id — never renumbered, never reused, gaps
        // allowed (protobuf-field-number discipline).
        let entity_type_id = match self
            .by_uri
            .get(proposal.ogit_uri.as_str())
            .map(|idx| self.rows[*idx as usize].schema_ptr.entity_type_id())
        {
            Some(existing) => existing,
            None => {
                // Id 0 is the "unknown" sentinel; u16 is the ratified ClassId
                // width (OD-CLASSID-WIDTH) — refuse to wrap, never alias.
                if self.rows.len() >= u16::MAX as usize {
                    return AppendOutcome::Failed("entity_type overflow (u16)".to_string());
                }
                (self.rows.len() + 1) as u16
            }
        };
        // Codex P1 fix (2026-05-07): the previous code constructed
        // SchemaPtr::new(...) with the default ontology_context_id = 0,
        // which left every registry-created row with ctx_id 0 — making
        // the MulThresholdProfile MEDICAL/CALLCENTER lookup at
        // driver.rs:303-321 dead-effect (always selected DEFAULT).
        // Look up the seeded context_id by namespace name and stamp it
        // onto the SchemaPtr so the dispatch gate can reach
        // MEDICAL/CALLCENTER for Healthcare / WorkOrder / Medical/* rows.
        let ctx_id = NamespaceRegistry::seed_context_id(&proposal.namespace).unwrap_or(0);
        let schema_ptr = SchemaPtr::new(namespace_id, entity_type_id, kind).with_context_id(ctx_id);
        let (schema_rev, field_basis) = match basis_step {
            None => (0, Vec::new()),
            Some(step) => {
                let history = self.bases.entry(entity_type_id).or_default();
                if let Some(next) = step {
                    history.push(next);
                }
                (
                    history.len() as u32,
                    history.last().cloned().unwrap_or_default(),
                )
            }
        };

        let semantic_type = match &proposal.kind {
            MappingProposalKind::Attribute { semantic_type, .. } => semantic_type.clone(),
            _ => sem.lookup(proposal.ogit_uri.as_str()),
        };
        // D-CASCADE-V1-7: derive subject/object/entity-type strings
        // (META-NUDGE-1); codec/qualia/thinking attach via `attach_*`.
        let entity_name = proposal
            .ogit_uri
            .name()
            .unwrap_or(&proposal.public_name)
            .to_string();
        let (subject_type, object_type, entity_type_ref) = match &proposal.kind {
            MappingProposalKind::Edge { link } => (
                link.subject_type.to_string(),
                link.object_type.to_string(),
                String::new(),
            ),
            MappingProposalKind::Attribute { .. } => (String::new(), String::new(), entity_name),
            MappingProposalKind::Entity { schema, .. } => {
                (String::new(), String::new(), schema.name.to_string())
            }
        };
        let row = MappingRow {
            bridge_id: proposal.bridge_id.clone(),
            public_name: proposal.public_name.clone(),
            ogit_uri: proposal.ogit_uri.clone(),
            namespace_id,
            schema_ptr,
            kind,
            semantic_type,
            marking: proposal.marking,
            confidence: proposal.confidence,
            created_at_us: now_micros(),
            created_by: proposal.created_by.clone(),
            source_uri: proposal.source_uri.clone(),
            active: true,
            checksum: proposal.checksum.clone(),
            identity_codec: IdentityCodec::default(),
            qualia_meta: QualiaMeta::default(),
            thinking_style: None,
            attribute_sources: Vec::new(),
            subject_type,
            object_type,
            entity_type_ref,
            schema_rev,
            field_basis,
        };
        let idx = self.rows.len() as u32;
        self.rows.push(row);
        self.by_bridge_name.insert(key, idx);
        self.by_uri
            .insert(proposal.ogit_uri.as_str().to_string(), idx);
        AppendOutcome::Inserted(MappingHandle {
            schema_ptr,
            row_index: idx,
        })
    }

    /// Rebuild every class's field-basis history from the rows'
    /// `(entity type, schema_rev, field_basis)`, so it does not depend on the
    /// order the dictionary returns rows in. Refused when one revision was
    /// recorded with two bases, a revision is missing, or a revision moves a
    /// position of the one before it.
    #[cfg_attr(not(feature = "lance-cache"), allow(dead_code))]
    fn rebuild_bases(&mut self) -> std::result::Result<(), String> {
        let mut by_type: HashMap<u16, BTreeMap<u32, &Vec<FieldSlot>>> = HashMap::new();
        for row in &self.rows {
            if row.schema_rev == 0 {
                continue;
            }
            let t = row.schema_ptr.entity_type_id();
            let revs = by_type.entry(t).or_default();
            match revs.get(&row.schema_rev) {
                Some(b) if *b != &row.field_basis => {
                    return Err(format!(
                        "entity type {t}: revision {} recorded with two bases",
                        row.schema_rev
                    ))
                }
                Some(_) => {}
                None => {
                    revs.insert(row.schema_rev, &row.field_basis);
                }
            }
        }
        let mut bases = HashMap::with_capacity(by_type.len());
        for (t, revs) in by_type {
            let mut history: Vec<Vec<FieldSlot>> = Vec::with_capacity(revs.len());
            for (rev, basis) in revs {
                if rev as usize != history.len() + 1 {
                    return Err(format!(
                        "entity type {t}: revision {} missing",
                        history.len() + 1
                    ));
                }
                let mut seen = std::collections::HashSet::with_capacity(basis.len());
                if let Some(dup) = basis
                    .iter()
                    .find(|s| !seen.insert(s.predicate_iri.as_str()))
                {
                    return Err(format!(
                        "entity type {t}: revision {rev} holds {} twice",
                        dup.predicate_iri
                    ));
                }
                if let Some(prev) = history.last() {
                    let kept = prev.len() <= basis.len()
                        && prev
                            .iter()
                            .zip(basis.iter())
                            .all(|(a, b)| a.predicate_iri == b.predicate_iri);
                    if !kept {
                        return Err(format!(
                            "entity type {t}: revision {rev} moves a position of revision {}",
                            rev - 1
                        ));
                    }
                }
                history.push(basis.clone());
            }
            bases.insert(t, history);
        }
        self.bases = bases;
        Ok(())
    }

    // Used by `lance_cache::LanceWriter::replay()` when reconstituting the
    // in-memory state from a Lance dataset on `OntologyRegistry::open`.
    // The reader only compiles under the `lance-cache` feature; suppress
    // the dead-code lint when the feature is off.
    #[cfg_attr(not(feature = "lance-cache"), allow(dead_code))]
    fn absorb_row(&mut self, row: MappingRow) {
        let key = (row.bridge_id.clone(), row.public_name.clone());
        if !self
            .by_namespace
            .contains_key(row.ogit_uri.namespace().unwrap_or(""))
        {
            let ns = row.ogit_uri.namespace().unwrap_or("").to_string();
            if !ns.is_empty() {
                self.by_namespace.insert(ns.clone(), row.namespace_id);
                if !self.namespace_order.contains(&ns) {
                    self.namespace_order.push(ns);
                }
            }
        }
        let idx = self.rows.len() as u32;
        self.by_bridge_name.insert(key, idx);
        self.by_uri.insert(row.ogit_uri.as_str().to_string(), idx);
        self.rows.push(row);
    }
}

fn now_micros() -> i64 {
    // Miri's default isolation blocks `clock_gettime(REALTIME)`, so any test
    // that walks through the append path under Miri would abort. Timestamps
    // aren't meaningful inside the sandbox anyway — return a deterministic
    // sentinel so register/replay logic stays exercise-able under Miri.
    #[cfg(miri)]
    {
        return 0;
    }
    #[cfg(not(miri))]
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_micros() as i64)
        .unwrap_or(0)
}

// Suppress unused-warning for `Marking` / `SemanticType` re-exports we
// surface via MappingRow but don't otherwise reference here.
#[allow(dead_code)]
const _MARKER: (Marking, SemanticType) = (Marking::Internal, SemanticType::PlainText);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::namespace::{OgitUri, SchemaKind};
    use crate::proposal::MappingProposalKind;
    use lance_graph_contract::property::Schema;

    /// FAILS IF a replayed record with a missing revision, two bases for one
    /// revision, or a revision that moves a position is rebuilt instead of
    /// refused.
    #[test]
    fn replay_refuses_an_inconsistent_basis_record() {
        use lance_graph_contract::ontology::FieldRef;
        let sem = SemanticTypeMap::defaults().clone();
        let mut state = RegistryState::default();
        for (fields, checksum) in [(vec!["a", "b"], "c1"), (vec!["a", "b", "c"], "c2")] {
            let mut p = proposal("ogit.Test:Thing");
            p.checksum = checksum.to_string();
            p.kind = MappingProposalKind::Entity {
                schema: Schema::builder("Thing").build(),
                fields: fields.iter().map(|f| FieldRef::new(*f, *f)).collect(),
            };
            assert!(matches!(state.append(p, &sem), AppendOutcome::Inserted(_)));
        }
        let rows = state.rows.clone();
        let replay = |rows: Vec<MappingRow>| {
            let mut s = RegistryState::default();
            for r in rows {
                s.absorb_row(r);
            }
            s.rebuild_bases()
        };
        assert!(replay(rows.clone()).is_ok());
        assert!(replay(rows[1..].to_vec()).unwrap_err().contains("missing"));
        let mut moved = rows.clone();
        moved[1].field_basis.swap(0, 1);
        assert!(replay(moved).unwrap_err().contains("moves a position"));
        let mut twice = rows.clone();
        let mut dup = rows[1].clone();
        dup.public_name = "other".to_string();
        dup.field_basis[2].label = "x".to_string();
        dup.field_basis[2].predicate_iri = "x".to_string();
        twice.push(dup);
        assert!(replay(twice).unwrap_err().contains("two bases"));
        let mut doubled = rows[..1].to_vec();
        doubled[0].field_basis[1] = doubled[0].field_basis[0].clone();
        assert!(replay(doubled).unwrap_err().contains("twice"));
    }

    fn proposal(uri: &str) -> MappingProposal {
        let parsed = OgitUri::parse(uri).unwrap();
        let ns = parsed.namespace().unwrap().to_string();
        let name = parsed.name().unwrap().to_string();
        MappingProposal {
            public_name: uri.to_string(),
            bridge_id: "ogit".to_string(),
            ogit_uri: parsed,
            namespace: ns,
            kind: MappingProposalKind::Entity {
                schema: Schema::builder(Box::leak(name.into_boxed_str()))
                    .required("id")
                    .build(),
                fields: Vec::new(),
            },
            marking: Marking::Internal,
            confidence: 1.0,
            source_uri: format!("test://{uri}"),
            checksum: format!("checksum-{uri}"),
            created_by: "test".to_string(),
        }
    }

    #[test]
    fn append_and_resolve() {
        let reg = OntologyRegistry::new_in_memory();
        let h = reg
            .append_mapping(proposal("ogit.Network:IPAddress"))
            .unwrap();
        assert_eq!(reg.len(), 1);
        let resolved = reg.resolve("ogit", "ogit.Network:IPAddress").unwrap();
        assert_eq!(resolved, h.schema_ptr);
        assert_eq!(resolved.kind(), SchemaKind::Entity);
        assert!(resolved.namespace_id().is_known());
    }

    #[test]
    fn idempotent_double_append() {
        let reg = OntologyRegistry::new_in_memory();
        reg.append_mapping(proposal("ogit.Network:IPAddress"))
            .unwrap();
        let h = reg
            .append_mapping(proposal("ogit.Network:IPAddress"))
            .unwrap();
        // Same checksum → idempotent: reuses the existing row.
        assert_eq!(reg.len(), 1);
        assert_eq!(
            reg.resolve("ogit", "ogit.Network:IPAddress").unwrap(),
            h.schema_ptr
        );
    }

    #[test]
    fn enumerate_groups_by_namespace() {
        let reg = OntologyRegistry::new_in_memory();
        reg.append_mapping(proposal("ogit.Network:IPAddress"))
            .unwrap();
        reg.append_mapping(proposal("ogit.Network:MACAddress"))
            .unwrap();
        reg.append_mapping(proposal("ogit.Auth:Account")).unwrap();
        assert_eq!(reg.enumerate("Network").len(), 2);
        assert_eq!(reg.enumerate("Auth").len(), 1);
        assert_eq!(reg.enumerate("Missing").len(), 0);
    }

    #[test]
    fn namespace_ids_are_dense_and_unique() {
        let reg = OntologyRegistry::new_in_memory();
        reg.append_mapping(proposal("ogit.A:X")).unwrap();
        reg.append_mapping(proposal("ogit.B:Y")).unwrap();
        assert_ne!(reg.namespace_id("A"), reg.namespace_id("B"));
        assert_eq!(reg.namespace_id("A").unwrap().raw(), 1);
        assert_eq!(reg.namespace_id("B").unwrap().raw(), 2);
    }

    // ── DECISION-3: frugal north-star mint (dedup + bijection) ──────────────

    fn proposal_from(uri: &str, bridge: &str, namespace: &str) -> MappingProposal {
        let mut p = proposal(uri);
        p.bridge_id = bridge.to_string();
        p.namespace = namespace.to_string();
        p.checksum = format!("checksum-{uri}-{bridge}");
        p
    }

    #[test]
    fn same_uri_across_bridges_and_namespaces_shares_one_template_id() {
        // The north-star model in one test: three domains map the SAME
        // canonical class → three rows, three namespaces, ONE entity_type.
        // `(namespace, entity_type)` = (domain, shared template).
        let reg = OntologyRegistry::new_in_memory();
        let a = reg.append_mapping(proposal("ogit.Person:Person")).unwrap();
        let b = reg
            .append_mapping(proposal_from("ogit.Person:Person", "medcare", "Health"))
            .unwrap();
        let c = reg
            .append_mapping(proposal_from("ogit.Person:Person", "odoo", "Odoo"))
            .unwrap();
        assert_eq!(reg.len(), 3, "one row per bridge");
        assert_eq!(
            a.schema_ptr.entity_type_id(),
            b.schema_ptr.entity_type_id(),
            "same canonical class ⇒ same template id"
        );
        assert_eq!(b.schema_ptr.entity_type_id(), c.schema_ptr.entity_type_id());
        assert_ne!(
            a.schema_ptr.namespace_id(),
            b.schema_ptr.namespace_id(),
            "domains stay distinct on the namespace axis"
        );
        assert_ne!(b.schema_ptr.namespace_id(), c.schema_ptr.namespace_id());
        assert_eq!(
            reg.rows_with_entity_type(a.schema_ptr.entity_type_id())
                .len(),
            3
        );
    }

    #[test]
    fn fresh_mint_is_monotone_with_gaps() {
        let reg = OntologyRegistry::new_in_memory();
        let a = reg.append_mapping(proposal("ogit.A:X")).unwrap(); // mint: 1
        let _dup = reg
            .append_mapping(proposal_from("ogit.A:X", "woa", "Woa"))
            .unwrap(); // dedup: 1 (row 2)
        let c = reg.append_mapping(proposal("ogit.B:Y")).unwrap(); // mint: 3
        assert_eq!(a.schema_ptr.entity_type_id(), 1);
        assert_eq!(
            c.schema_ptr.entity_type_id(),
            3,
            "gap at 2: ids are monotone and never reused, gaps allowed"
        );
    }

    #[test]
    fn changed_checksum_reappend_keeps_the_template_id() {
        // Re-proposing the same class with new content adds a row but NEVER
        // re-mints the class id (pre-dedup this minted a fresh id and
        // orphaned the old one — the anti-frugal latent bug).
        let reg = OntologyRegistry::new_in_memory();
        let a = reg.append_mapping(proposal("ogit.Net:Ip")).unwrap();
        let mut p2 = proposal("ogit.Net:Ip");
        p2.checksum = "checksum-v2".to_string();
        let b = reg.append_mapping(p2).unwrap();
        assert_eq!(reg.len(), 2);
        assert_eq!(a.schema_ptr.entity_type_id(), b.schema_ptr.entity_type_id());
    }

    #[test]
    fn class_path_bijection_round_trips_both_ways() {
        let reg = OntologyRegistry::new_in_memory();
        let a = reg.append_mapping(proposal("ogit.A:X")).unwrap();
        let b = reg.append_mapping(proposal("ogit.B:Y")).unwrap();
        let (ta, tb) = (a.schema_ptr.entity_type_id(), b.schema_ptr.entity_type_id());
        let pa = NiblePath::root(0x0).child(0x3);
        let pb = NiblePath::root(0x1);
        reg.register_class_path(ta, pa).unwrap();
        reg.register_class_path(tb, pb).unwrap();
        for (t, p) in [(ta, pa), (tb, pb)] {
            assert_eq!(reg.niblepath_of(t), Some(p));
            assert_eq!(reg.entity_type_of(p), Some(t));
            assert_eq!(
                reg.entity_type_of(reg.niblepath_of(t).unwrap()),
                Some(t),
                "entity_type_of ∘ niblepath_of = identity (Eineindeutigkeit)"
            );
        }
        reg.register_class_path(ta, pa)
            .expect("re-registering the same pair is idempotent");
    }

    #[test]
    fn class_id_for_guid_wires_ogar_guid_to_classview() {
        let reg = OntologyRegistry::new_in_memory();
        let a = reg
            .append_mapping(proposal("ogit.Tess:UniCharSet"))
            .unwrap();
        let t = a.schema_ptr.entity_type_id();

        // An OGAR node GUID (classid in the low u16 + the HHT cascade). The
        // registrar pairs the class with the GUID-DERIVED path — that is the
        // `classid_lo ↔ entity_type` consistency the wiring relies on.
        let g = NodeGuid::new(0x0000_ABCD, 0x1234, 0x5678, 0x9ABC, 1, 2);
        let path = NiblePath::from_guid_prefix(&g).expect("classid_lo only ⇒ Some");
        reg.register_class_path(t, path).unwrap();

        // The wiring: GUID → from_guid_prefix → entity_type_of → ClassId.
        assert_eq!(reg.class_id_for_guid(&g), Some(t));
        // Equal to the explicit composition (documents exactly what it does).
        assert_eq!(
            reg.class_id_for_guid(&g),
            reg.entity_type_of(NiblePath::from_guid_prefix(&g).unwrap()),
        );

        // Zero-fallback: a GUID whose folded path was never registered → None.
        let unbound = NodeGuid::new(0x0000_1111, 0, 0, 0, 0, 0);
        assert_eq!(reg.class_id_for_guid(&unbound), None);

        // The fold refuses a high-classid-u16 GUID upstream → None (no silent
        // collision onto a folded path).
        let high = NodeGuid::new(0xDEAD_BEEF, 0, 0, 0, 0, 0);
        assert_eq!(
            reg.class_id_for_guid(&high),
            None,
            "high classid u16 ⇒ lossy fold refused, so no class resolves"
        );
    }

    #[test]
    fn class_path_bijection_conflicts_are_rejected() {
        let reg = OntologyRegistry::new_in_memory();
        let a = reg.append_mapping(proposal("ogit.A:X")).unwrap();
        let b = reg.append_mapping(proposal("ogit.B:Y")).unwrap();
        let (ta, tb) = (a.schema_ptr.entity_type_id(), b.schema_ptr.entity_type_id());
        let pa = NiblePath::root(0x0).child(0x3);
        reg.register_class_path(ta, pa).unwrap();
        assert!(
            reg.register_class_path(ta, NiblePath::root(0x2)).is_err(),
            "one type, one path"
        );
        assert!(
            reg.register_class_path(tb, pa).is_err(),
            "one path, one type"
        );
        assert!(
            reg.register_class_path(999, NiblePath::root(0x4)).is_err(),
            "unminted type cannot pair"
        );
        assert!(
            reg.register_class_path(tb, NiblePath::EMPTY).is_err(),
            "EMPTY is the no-route sentinel"
        );
        assert_eq!(
            reg.niblepath_of(tb),
            None,
            "failed registrations leave no residue"
        );
    }
}
