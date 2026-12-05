//! The register law of a class's field basis, carried from the OGIT TTL
//! declaration through the registry's append path into `ClassView`, a DT64
//! `BindStore` and a VRL recipe, and (with `lance-cache`) through a restart.
//!
//! Positions come from the TTL's explicit RDF lists (`mandatory-attributes`,
//! then `optional-attributes`, then `indexed-attributes`, each in list order)
//! and from nothing else: no label sorting, no hash order. The registry
//! records every revision; `RegistryClassView::from_registry` answers
//! `fields` and `fields_at` from that record.
//!
//! The ontology's `ClassId` here is the registry's entity type: it is minted
//! by the registry in append order. A classid's concept half is set to it so
//! DT64's `view_class` reads the registry's basis.

use lance_graph_contract::class_view::{ClassId, ClassView, WideFieldMask};
use lance_graph_contract::ogar_codebook::compose_classid;
use lance_graph_contract::ontology::FieldRef;
use lance_graph_contract::property::{Marking, Schema};
use lance_graph_dt64::dr::{Frame, FrameRevisions, FrameStore, Scope};
use lance_graph_dt64::{
    BindStore, ClassSchema, CoordSpace, Extent, LaneAddr, LaneRequest, LaneSource, PresenceSource,
    RouteAt, SchemaRev,
};
use lance_graph_mask_risc::LaneRef;
use lance_graph_ontology::class_resolver::RegistryClassView;
use lance_graph_ontology::namespace::OgitUri;
use lance_graph_ontology::proposal::{MappingProposal, MappingProposalKind};
use lance_graph_ontology::registry::OntologyRegistry;
use lance_graph_ontology::semantic_types::SemanticTypeMap;
use lance_graph_ontology::ttl_parse::TtlSource;
use lance_graph_vrl::{Recipe, Witness};

const OGIT: &str = "http://www.purl.org/ogit/";

/// An OGIT entity whose mandatory list is `mandatory`, then optional
/// `optional`, as local names under `ogit:`.
fn widget_ttl(mandatory: &[&str], optional: &[&str]) -> String {
    let list = |xs: &[&str]| {
        xs.iter()
            .map(|x| format!("ogit:{x}"))
            .collect::<Vec<_>>()
            .join(" ")
    };
    format!(
        r#"
@prefix ogit:      <http://www.purl.org/ogit/> .
@prefix ogit.Test: <http://www.purl.org/ogit/Test/> .
@prefix rdfs:      <http://www.w3.org/2000/01/rdf-schema#> .

ogit.Test:Widget
    a rdfs:Class;
    rdfs:subClassOf ogit:Entity;
    rdfs:label "Widget";
    ogit:scope "NTO";
    ogit:parent ogit:Node;
    ogit:mandatory-attributes ( {} );
    ogit:optional-attributes ( {} );
.
"#,
        list(mandatory),
        list(optional)
    )
}

fn hydrate(reg: &OntologyRegistry, ttl: &str) -> lance_graph_ontology::error::Result<()> {
    let src = TtlSource::from_bytes("Test/Widget.ttl", ttl.as_bytes().to_vec());
    let proposals = src
        .parse_into_proposals("ogit", SemanticTypeMap::defaults())
        .expect("fixture parses");
    for p in proposals {
        reg.append_mapping(p)?;
    }
    Ok(())
}

fn widget_type(reg: &OntologyRegistry) -> ClassId {
    reg.resolve_uri("ogit.Test:Widget")
        .expect("widget registered")
        .entity_type_id()
}

fn iris(fields: &[FieldRef]) -> Vec<&str> {
    fields
        .iter()
        .map(|f| {
            f.predicate_iri
                .strip_prefix(OGIT)
                .unwrap_or(&f.predicate_iri)
        })
        .collect()
}

/// FAILS IF positions follow anything but the TTL's list order: mandatory
/// list first, in list order, then the optional list. `zeta` before `alpha`
/// rules out lexical sorting.
#[test]
fn an_ordered_ttl_declaration_gives_exact_positions() {
    let reg = OntologyRegistry::new_in_memory();
    hydrate(&reg, &widget_ttl(&["zeta", "alpha"], &["mid", "beta"])).unwrap();
    let t = widget_type(&reg);
    let cv = RegistryClassView::from_registry(&reg);
    assert_eq!(iris(cv.fields(t)), ["zeta", "alpha", "mid", "beta"]);
    assert_eq!(cv.fields(t)[0].label, "zeta");
    assert_eq!(
        iris(cv.fields_at(t, 1).unwrap()),
        ["zeta", "alpha", "mid", "beta"]
    );
    assert!(cv.fields_at(t, 0).is_none());
    assert!(cv.fields_at(t, 2).is_none());
}

/// FAILS IF a new field moves a registered one, or the old revision stops
/// being readable.
#[test]
fn an_appended_field_keeps_every_position_and_the_old_revision() {
    let reg = OntologyRegistry::new_in_memory();
    hydrate(&reg, &widget_ttl(&["id", "status"], &["amount"])).unwrap();
    hydrate(
        &reg,
        &widget_ttl(&["id", "status"], &["amount", "currency"]),
    )
    .unwrap();
    let t = widget_type(&reg);
    let cv = RegistryClassView::from_registry(&reg);
    assert_eq!(iris(cv.fields(t)), ["id", "status", "amount", "currency"]);
    assert_eq!(
        iris(cv.fields_at(t, 1).unwrap()),
        ["id", "status", "amount"]
    );
    assert_eq!(
        iris(cv.fields_at(t, 2).unwrap()),
        ["id", "status", "amount", "currency"]
    );
    // The same entity type: the class was not reminted.
    assert_eq!(reg.rows_with_entity_type(t).len(), 2);
}

/// FAILS IF a reorder, a field placed into a removed field's position, or a
/// field inserted before a registered one is accepted. The refused append
/// leaves the registered basis untouched.
#[test]
fn reorder_and_position_reuse_are_refused() {
    let reg = OntologyRegistry::new_in_memory();
    hydrate(&reg, &widget_ttl(&["id", "status"], &["amount"])).unwrap();
    let t = widget_type(&reg);

    let reorder = hydrate(&reg, &widget_ttl(&["status", "id"], &["amount"]));
    assert!(reorder.unwrap_err().to_string().contains("reorder refused"));
    // `status` removed, `note` declared where it stood: refused, not reused.
    let reuse = hydrate(&reg, &widget_ttl(&["id", "note"], &["amount"]));
    assert!(reuse
        .unwrap_err()
        .to_string()
        .contains("fields only append"));
    let insert = hydrate(&reg, &widget_ttl(&["first", "id", "status"], &["amount"]));
    assert!(insert.is_err());

    assert_eq!(reg.field_basis_history(t).unwrap().len(), 1);
    let cv = RegistryClassView::from_registry(&reg);
    assert_eq!(iris(cv.fields(t)), ["id", "status", "amount"]);
}

/// FAILS IF a removed field's position is compacted away or given to the
/// next field. A removed field stays as a retired slot at its position.
#[test]
fn a_removed_field_leaves_its_position() {
    let reg = OntologyRegistry::new_in_memory();
    hydrate(&reg, &widget_ttl(&["id", "status"], &["amount"])).unwrap();
    hydrate(&reg, &widget_ttl(&["id"], &["amount", "currency"])).unwrap();
    let t = widget_type(&reg);
    let history = reg.field_basis_history(t).unwrap();
    let last = history.last().unwrap();
    let shape: Vec<(&str, bool)> = last
        .iter()
        .map(|s| (s.predicate_iri.strip_prefix(OGIT).unwrap(), s.retired))
        .collect();
    assert_eq!(
        shape,
        [
            ("id", false),
            ("status", true),
            ("amount", false),
            ("currency", false)
        ]
    );
}

fn bridge_proposal(fields: Vec<FieldRef>, checksum: &str) -> MappingProposal {
    MappingProposal {
        public_name: "Invoice".to_string(),
        bridge_id: "acme".to_string(),
        ogit_uri: OgitUri::parse("ogit.Finance:Invoice").unwrap(),
        namespace: "Finance".to_string(),
        kind: MappingProposalKind::Entity {
            schema: Schema::builder("Invoice").build(),
            fields,
        },
        marking: Marking::Internal,
        confidence: 1.0,
        source_uri: "test".to_string(),
        checksum: checksum.to_string(),
        created_by: "test".to_string(),
    }
}

/// FAILS IF a label change moves a field or changes the predicate identity
/// the store binds against.
#[test]
fn a_label_change_moves_nothing() {
    let reg = OntologyRegistry::new_in_memory();
    let v1 = vec![
        FieldRef::new("urn:f:total", "total"),
        FieldRef::new("urn:f:due", "due"),
    ];
    let v2 = vec![
        FieldRef::new("urn:f:total", "Gesamt"),
        FieldRef::new("urn:f:due", "due"),
    ];
    reg.append_mapping(bridge_proposal(v1, "c1")).unwrap();
    let t = reg
        .resolve_uri("ogit.Finance:Invoice")
        .unwrap()
        .entity_type_id();
    let classid = compose_classid(t, 1);
    let schema = |rev| ClassSchema {
        schema_rev: SchemaRev(rev),
        field_count: 2,
        extent: Extent::DR64_CUBE,
    };
    let mut store = BindStore::new();
    store
        .register(
            &RegistryClassView::from_registry(&reg),
            classid,
            schema(1),
            Vec::new(),
        )
        .unwrap();

    reg.append_mapping(bridge_proposal(v2, "c2")).unwrap();
    let cv = RegistryClassView::from_registry(&reg);
    assert_eq!(cv.fields(t)[0].label, "Gesamt");
    assert_eq!(cv.fields(t)[0].predicate_iri, "urn:f:total");
    assert_eq!(cv.fields_at(t, 1).unwrap()[0].label, "total");
    // The binding at revision 1 still resolves: the predicates did not move.
    assert!(store.resolve(&cv, classid, SchemaRev(1)).is_ok());
}

/// FAILS IF the store accepts a field count or a revision the registry does
/// not carry.
#[test]
fn the_bind_store_refuses_a_count_or_revision_the_registry_does_not_hold() {
    let reg = OntologyRegistry::new_in_memory();
    hydrate(&reg, &widget_ttl(&["id", "status"], &["amount"])).unwrap();
    let t = widget_type(&reg);
    let classid = compose_classid(t, 1);
    let cv = RegistryClassView::from_registry(&reg);
    let schema = |rev, n| ClassSchema {
        schema_rev: SchemaRev(rev),
        field_count: n,
        extent: Extent::DR64_CUBE,
    };
    let mut store = BindStore::new();
    store
        .register(&cv, classid, schema(1, 3), Vec::new())
        .unwrap();
    let r = store.resolve(&cv, classid, SchemaRev(1)).unwrap();
    assert!(std::ptr::eq(
        r.fields.as_ptr(),
        cv.fields_at(t, 1).unwrap().as_ptr()
    ));
    assert!(BindStore::new()
        .register(&cv, classid, schema(1, 4), Vec::new())
        .is_err());
    assert!(store.resolve(&cv, classid, SchemaRev(2)).is_err());
}

// ── VRL + Quack over lanes bound through the registry's own basis ─────────

const REVS: FrameRevisions = FrameRevisions {
    source: 1,
    relation_map: 1,
    coordinates: 1,
};
const ROWS: CoordSpace = CoordSpace {
    population: 1,
    coordinates: 1,
};
const READER: Scope = Scope { id: 7 };
const POSITION: u16 = 3;

/// A source owning the widget's three `i32` lanes: `id`, `status`, `amount`.
struct Source {
    classid: u32,
    frames: FrameStore,
    lanes: [Vec<i32>; 3],
    presence: Vec<u64>,
}

impl Source {
    fn new(classid: u32, n: usize) -> Source {
        let mut presence = vec![u64::MAX; n.div_ceil(64)];
        if !n.is_multiple_of(64) {
            *presence.last_mut().unwrap() = (1u64 << (n % 64)) - 1;
        }
        Source {
            classid,
            frames: FrameStore::new(REVS),
            lanes: [
                (0..n as i32).collect(),
                (0..n as i32).map(|i| i % 3).collect(),
                (0..n as i32).map(|i| (i * 37) % 101 - 40).collect(),
            ],
            presence,
        }
    }
}

impl LaneSource for Source {
    type Lane<'a> = LaneRef<'a>;

    fn lane_of(
        &self,
        class: u32,
        rev: SchemaRev,
        field: u8,
        _basis: &FieldRef,
        frame: &Frame,
    ) -> Option<LaneAddr> {
        self.frames.check(frame).ok()?;
        (class == self.classid && rev == SchemaRev(1) && field < 3).then_some(LaneAddr {
            space: ROWS,
            lane: u16::from(field),
            scope: READER,
        })
    }

    fn borrow(&self, addr: &LaneAddr) -> Option<LaneRef<'_>> {
        self.lanes
            .get(usize::from(addr.lane))
            .map(|l| LaneRef::I32(l))
    }

    fn frames(&self) -> &FrameStore {
        &self.frames
    }
}

impl PresenceSource for Source {
    fn borrow_presence(&self, addr: &LaneAddr) -> Option<&[u64]> {
        (addr.lane < 3).then_some(self.presence.as_slice())
    }
}

/// Count `amount >= 0 && status != 2` through a VRL recipe compiled against
/// the registry's labels, over lanes bound through the registry's basis.
/// Returns the count and the positions the recipe resolved its labels to.
fn count_through(reg: &OntologyRegistry) -> (u64, Vec<usize>) {
    let t = widget_type(reg);
    let classid = compose_classid(t, 1);
    let cv = RegistryClassView::from_registry(reg);
    let source = Source::new(classid, 200);
    let mut store = BindStore::new();
    store
        .register(
            &cv,
            classid,
            ClassSchema {
                schema_rev: SchemaRev(1),
                field_count: 3,
                extent: Extent::DR64_CUBE,
            },
            Vec::new(),
        )
        .unwrap();
    let version = store.route(POSITION, classid).unwrap();
    let frame = source.frames.seal();
    let fields = WideFieldMask::from_positions(&[0, 1, 2]);
    let binding = store
        .bind_lanes(
            &cv,
            &source.frames,
            &source,
            LaneRequest {
                route: RouteAt {
                    position: POSITION,
                    version,
                },
                rev: SchemaRev(1),
                fields: &fields,
                frame: &frame,
                scope: READER,
                selection: ROWS,
            },
        )
        .unwrap();
    let recipe = Recipe::compile(
        "if .properties.amount.value < 0 { abort }\nif .properties.status.value == 2 { abort }",
        &cv,
        t,
    )
    .unwrap();
    let w = Witness {
        binding: &binding,
        store: &store,
        view: &cv,
        frames: &source.frames,
        source: &source,
    };
    let positions = ["id", "status", "amount"]
        .iter()
        .map(|l| cv.fields(t).iter().position(|f| f.label == *l).unwrap())
        .collect();
    (recipe.count(&w).unwrap(), positions)
}

fn direct_count() -> u64 {
    (0..200i32)
        .filter(|&i| (i * 37) % 101 - 40 >= 0 && i % 3 != 2)
        .count() as u64
}

/// FAILS IF the recipe's labels resolve to positions other than the TTL
/// declared, or its count differs from a direct scan of the same lanes.
#[test]
fn a_vrl_recipe_counts_over_the_registry_basis() {
    let reg = OntologyRegistry::new_in_memory();
    hydrate(&reg, &widget_ttl(&["id", "status"], &["amount"])).unwrap();
    let direct = direct_count();
    assert!(direct > 0 && direct < 200, "anti-vacuity");
    assert_eq!(count_through(&reg), (direct, vec![0, 1, 2]));
}

/// FAILS IF hydrating the same TTL in two fresh registries mints different
/// entity types or bases: hydration order is fixed by the file, not by hash
/// iteration.
#[test]
fn hydrating_the_same_ttl_twice_restores_the_same_ids_and_bases() {
    let ttl = format!(
        "{}\n{}",
        widget_ttl(&["id", "status"], &["amount"]),
        widget_ttl(&["id", "status"], &["amount"]).replace("Widget", "Gadget")
    );
    let snapshot = || {
        let reg = OntologyRegistry::new_in_memory();
        hydrate(&reg, &ttl).unwrap();
        let mut h = reg.field_basis_histories();
        h.sort_by_key(|(t, _)| *t);
        let ids: Vec<(String, u16)> = ["ogit.Test:Widget", "ogit.Test:Gadget"]
            .iter()
            .map(|u| (u.to_string(), reg.resolve_uri(u).unwrap().entity_type_id()))
            .collect();
        (ids, h)
    };
    let first = snapshot();
    for _ in 0..8 {
        assert_eq!(snapshot(), first);
    }
}

/// The open hazard, pinned so it is not mistaken for a guarantee: with the
/// allocation record lost (no Lance cache, or the cache invalidated by a
/// schema bump), a TTL that gained a field in the MIDDLE of a list hydrates
/// cold into a basis that moves a registered field, and nothing can refuse
/// it, because nothing remembers the old positions. Restoration is only
/// authoritative from the recorded rows (`lance-cache`); the TTL alone is not
/// an allocation record.
#[test]
#[ignore = "known gap: a cold rebuild from changed TTL cannot detect moved positions"]
fn a_cold_rebuild_after_a_mid_list_insertion_must_not_move_a_field() {
    let warm = OntologyRegistry::new_in_memory();
    hydrate(&warm, &widget_ttl(&["id", "status"], &["amount"])).unwrap();
    let before = RegistryClassView::from_registry(&warm)
        .fields(widget_type(&warm))
        .to_vec();

    let cold = OntologyRegistry::new_in_memory();
    hydrate(&cold, &widget_ttl(&["id", "kind", "status"], &["amount"])).unwrap();
    let cv = RegistryClassView::from_registry(&cold);
    let after = cv.fields(widget_type(&cold));
    assert_eq!(after[1].predicate_iri, before[1].predicate_iri);
}

/// The widget with its mandatory list written as named list cells
/// (`<urn:l0> rdf:first … ; rdf:rest <urn:l1>`) instead of `( … )`.
fn widget_named_list_ttl(mandatory: &[&str], optional: &[&str]) -> String {
    let mut cells = String::new();
    for (i, m) in mandatory.iter().enumerate() {
        let rest = if i + 1 == mandatory.len() {
            "rdf:nil".to_string()
        } else {
            format!("<urn:l{}>", i + 1)
        };
        cells.push_str(&format!(
            "<urn:l{i}> rdf:first ogit:{m} ; rdf:rest {rest} .\n"
        ));
    }
    widget_ttl(&[], optional)
        .replace(
            "@prefix rdfs:",
            "@prefix rdf:       <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .\n@prefix rdfs:",
        )
        .replace(
            "ogit:mandatory-attributes (  );",
            "ogit:mandatory-attributes <urn:l0>;",
        )
        + &cells
}

/// FAILS IF a list written with named cells declares a different basis
/// than the same list written with blank cells.
#[test]
fn named_and_blank_list_cells_declare_the_same_basis() {
    let blank = OntologyRegistry::new_in_memory();
    hydrate(&blank, &widget_ttl(&["id", "status"], &["amount"])).unwrap();
    let named = OntologyRegistry::new_in_memory();
    hydrate(
        &named,
        &widget_named_list_ttl(&["id", "status"], &["amount"]),
    )
    .unwrap();
    let a = RegistryClassView::from_registry(&blank);
    let b = RegistryClassView::from_registry(&named);
    assert_eq!(
        iris(a.fields(widget_type(&blank))),
        ["id", "status", "amount"]
    );
    assert_eq!(
        iris(b.fields(widget_type(&named))),
        iris(a.fields(widget_type(&blank)))
    );
}

/// FAILS IF a list that never reaches `rdf:nil` is taken as its prefix.
#[test]
fn a_list_that_does_not_end_is_refused() {
    let cyclic = widget_named_list_ttl(&["id", "status"], &["amount"]).replace(
        "<urn:l1> rdf:first ogit:status ; rdf:rest rdf:nil",
        "<urn:l1> rdf:first ogit:status ; rdf:rest <urn:l0>",
    );
    assert!(cyclic.contains("rdf:rest <urn:l0>"), "fixture is cyclic");
    let src = TtlSource::from_bytes("Test/Widget.ttl", cyclic.into_bytes());
    let err = src
        .parse_into_proposals("ogit", SemanticTypeMap::defaults())
        .unwrap_err();
    assert!(err.reason.contains("cycles"), "{}", err.reason);
}

/// FAILS IF a predicate repeated within one list is silently collapsed, or
/// one an earlier list already named (OGIT indexes mandatory attributes) is
/// refused or moved.
#[test]
fn a_repeat_within_a_list_is_refused_across_lists_kept_first() {
    let reg = OntologyRegistry::new_in_memory();
    hydrate(&reg, &widget_ttl(&["id", "status"], &["status", "amount"])).unwrap();
    let cv = RegistryClassView::from_registry(&reg);
    assert_eq!(
        iris(cv.fields(widget_type(&reg))),
        ["id", "status", "amount"]
    );

    let fresh = OntologyRegistry::new_in_memory();
    let err = hydrate(&fresh, &widget_ttl(&["id", "id"], &["amount"])).unwrap_err();
    assert!(err.to_string().contains("declared twice"), "{err}");
}

/// FAILS IF the provenance of a refused declaration overwrites the accepted
/// row's provenance.
#[test]
fn a_refused_declaration_attaches_no_provenance() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("Test");
    std::fs::create_dir_all(&dir).unwrap();
    let with_source = |ttl: String, source: &str| {
        format!(
            "{ttl}\n@prefix dcterms: <http://purl.org/dc/terms/> .\nogit:status dcterms:source \"{source}\" .\n"
        )
    };
    let reg = OntologyRegistry::new_in_memory();
    std::fs::write(
        dir.join("Widget.ttl"),
        with_source(widget_ttl(&["id", "status"], &["amount"]), "first"),
    )
    .unwrap();
    reg.hydrate_once_sync(root.path(), &[]).unwrap();
    let before = reg
        .row_for_uri("ogit.Test:Widget")
        .unwrap()
        .attribute_sources;
    assert!(
        !before.is_empty(),
        "anti-vacuity: the fixture carries provenance"
    );

    std::fs::write(
        dir.join("Widget.ttl"),
        with_source(widget_ttl(&["status", "id"], &["amount"]), "second"),
    )
    .unwrap();
    let report = reg.hydrate_once_sync(root.path(), &[]).unwrap();
    assert_eq!(report.failed, 1);
    assert_eq!(
        reg.row_for_uri("ogit.Test:Widget")
            .unwrap()
            .attribute_sources,
        before
    );
}

#[cfg(feature = "lance-cache")]
mod lance_replay {
    use super::*;

    fn write_ttl(root: &std::path::Path, ttl: &str) {
        let dir = root.join("Test");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("Widget.ttl"), ttl).unwrap();
    }

    type Snapshot = (u16, Vec<Vec<lance_graph_ontology::field_basis::FieldSlot>>);

    fn snapshot(reg: &OntologyRegistry) -> Snapshot {
        let t = widget_type(reg);
        (t, reg.field_basis_history(t).unwrap())
    }

    /// FAILS IF a restart does not restore the same entity type, positions
    /// and revisions from the Lance record, if a replay duplicates rows, if
    /// a refused change after restart moves a field, or if the VRL count
    /// differs before and after.
    #[tokio::test]
    async fn a_restart_restores_ids_positions_and_revisions() {
        let ttl_root = tempfile::tempdir().unwrap();
        let lance = tempfile::tempdir().unwrap();

        write_ttl(ttl_root.path(), &widget_ttl(&["id", "status"], &["amount"]));
        let reg = OntologyRegistry::open(lance.path()).await.unwrap();
        reg.hydrate_once(ttl_root.path(), &[]).await.unwrap();
        write_ttl(
            ttl_root.path(),
            &widget_ttl(&["id", "status"], &["amount", "currency"]),
        );
        reg.hydrate_once(ttl_root.path(), &[]).await.unwrap();
        let before = snapshot(&reg);
        let rows_before = reg.len();
        let count_before = count_through(&reg);
        assert_eq!(before.1.len(), 2);
        drop(reg);

        let reg = OntologyRegistry::open(lance.path()).await.unwrap();
        assert_eq!(snapshot(&reg), before);
        assert_eq!(reg.len(), rows_before, "replay duplicated rows");
        assert_eq!(count_through(&reg), count_before);
        let cv = RegistryClassView::from_registry(&reg);
        assert_eq!(
            iris(cv.fields_at(before.0, 1).unwrap()),
            ["id", "status", "amount"]
        );

        // A field inserted mid-list after restart is refused against the
        // recorded basis; nothing moves.
        write_ttl(
            ttl_root.path(),
            &widget_ttl(&["id", "kind", "status"], &["amount", "currency"]),
        );
        let report = reg.hydrate_once(ttl_root.path(), &[]).await.unwrap();
        assert_eq!(report.failed, 1);
        assert!(report.failures[0].reason.contains("fields only append"));
        assert_eq!(snapshot(&reg), before);
        drop(reg);

        let reg = OntologyRegistry::open(lance.path()).await.unwrap();
        assert_eq!(snapshot(&reg), before);
        assert_eq!(reg.len(), rows_before);
    }

    /// FAILS IF a row changed in place after it reached Lance (a thinking
    /// style attached) is lost on restart when the next flush appends only
    /// new rows.
    #[tokio::test]
    async fn a_row_changed_in_place_survives_a_restart() {
        use lance_graph_contract::thinking::ThinkingStyle;
        let ttl_root = tempfile::tempdir().unwrap();
        let lance = tempfile::tempdir().unwrap();
        write_ttl(ttl_root.path(), &widget_ttl(&["id", "status"], &["amount"]));
        let reg = OntologyRegistry::open(lance.path()).await.unwrap();
        reg.hydrate_once(ttl_root.path(), &[]).await.unwrap();
        let style = ThinkingStyle::Methodical;
        assert!(reg.attach_thinking_style("ogit.Test:Widget", style));
        write_ttl(
            ttl_root.path(),
            &widget_ttl(&["id", "status"], &["amount", "currency"]),
        );
        reg.hydrate_once(ttl_root.path(), &[]).await.unwrap();
        let rows = reg.len();
        drop(reg);

        let reg = OntologyRegistry::open(lance.path()).await.unwrap();
        assert_eq!(reg.len(), rows, "rewrite duplicated rows");
        assert_eq!(
            reg.rows_with_entity_type(widget_type(&reg))[0].thinking_style,
            Some(style)
        );
    }

    /// FAILS IF a dictionary invalidated between flushes (its meta table
    /// gone) is rebuilt with only the newest rows, losing revision 1.
    #[tokio::test]
    async fn an_invalidated_dictionary_is_rewritten_whole() {
        let ttl_root = tempfile::tempdir().unwrap();
        let lance = tempfile::tempdir().unwrap();
        write_ttl(ttl_root.path(), &widget_ttl(&["id", "status"], &["amount"]));
        let reg = OntologyRegistry::open(lance.path()).await.unwrap();
        reg.hydrate_once(ttl_root.path(), &[]).await.unwrap();
        // The meta table carries the schema version; without it the next
        // `open_or_create` invalidates (deletes) the dictionary.
        let meta = lance_graph_ontology::lance_cache::LanceWriter::open_or_create(lance.path())
            .await
            .unwrap()
            .meta_path();
        std::fs::remove_dir_all(&meta).unwrap();
        write_ttl(
            ttl_root.path(),
            &widget_ttl(&["id", "status"], &["amount", "currency"]),
        );
        reg.hydrate_once(ttl_root.path(), &[]).await.unwrap();
        let before = snapshot(&reg);
        drop(reg);

        let reg = OntologyRegistry::open(lance.path()).await.unwrap();
        assert_eq!(snapshot(&reg), before);
        assert_eq!(before.1.len(), 2);
    }
}
