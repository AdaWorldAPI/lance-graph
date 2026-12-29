//! The ontology's [`ClassView`] as the DT side of a DT64 [`BindStore`].
//!
//! `BindStore::register` and `resolve` read a class's field basis through any
//! `ClassView`, at `view_class(classid)` (the concept half). Every DT64, VRL
//! and Quack test binds against a hand-written view; this file binds against
//! [`RegistryClassView`] over an [`OntologyRegistry`], end to end: register,
//! resolve, bind lanes, compile a VRL recipe against the ontology's labels and
//! count it with mask-risc.
//!
//! No second registry is introduced: the `BindStore` is the registry, the
//! ontology answers the class view, and the lanes stay with their source.

use std::collections::HashMap;

use lance_graph_contract::class_view::{ClassId, ClassView, WideFieldMask};
use lance_graph_contract::ogar_codebook::{classid_concept, compose_classid};
use lance_graph_contract::ontology::{DisplayTemplate, FieldRef, ObjectView};
use lance_graph_dt64::dr::{Frame, FrameRevisions, FrameStore, Scope};
use lance_graph_dt64::{
    BasisDigest, BindStore, ClassSchema, CoordSpace, Extent, LaneAddr, LaneBinding, LaneRequest,
    LaneSource, PresenceSource, RouteAt, SchemaRev,
};
use lance_graph_mask_risc::LaneRef;
use lance_graph_ontology::class_resolver::RegistryClassView;
use lance_graph_ontology::registry::OntologyRegistry;
use lance_graph_vrl::{Recipe, Witness};

const CONCEPT: ClassId = 0x0C1C;
const POSITION: u16 = 3;
const REV: SchemaRev = SchemaRev(1);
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

fn classid() -> u32 {
    compose_classid(CONCEPT, 1)
}

/// The class's field set as the ontology answers it: `key`, `state`, `amount`.
fn ontology_view(reg: &OntologyRegistry) -> RegistryClassView<'_> {
    let view = ObjectView::new(
        DisplayTemplate::Detail,
        vec![
            FieldRef::new("id", "key"),
            FieldRef::new("state", "state"),
            FieldRef::new("amount_total", "amount"),
        ],
    );
    registry_view(reg, view)
}

fn registry_view(reg: &OntologyRegistry, view: ObjectView) -> RegistryClassView<'_> {
    let mut views = HashMap::new();
    views.insert(classid_concept(classid()), view);
    RegistryClassView::new(reg, views)
}

fn schema(field_count: usize) -> ClassSchema {
    ClassSchema {
        schema_rev: REV,
        field_count,
        extent: Extent::DR64_CUBE,
    }
}

/// A source owning three `i32` lanes for the class, issued for its own frame.
struct Source {
    frames: FrameStore,
    lanes: [Vec<i32>; 3],
    presence: Vec<u64>,
    /// Witness of the basis the lane numbering was built over (the class at
    /// `REV`), taken once, cold, from the view the class is registered with.
    basis: BasisDigest,
}

impl Source {
    fn new(amount: Vec<i32>, view: &impl ClassView) -> Source {
        let basis = BasisDigest::registered(view, classid(), REV).expect("the view has a basis");
        let n = amount.len();
        let mut presence = vec![u64::MAX; n.div_ceil(64)];
        if !n.is_multiple_of(64) {
            *presence.last_mut().unwrap() = (1u64 << (n % 64)) - 1;
        }
        Source {
            frames: FrameStore::new(REVS),
            lanes: [
                (0..n as i32).collect(),
                (0..n as i32).map(|i| i % 3).collect(),
                amount,
            ],
            presence,
            basis,
        }
    }
}

impl LaneSource for Source {
    type Lane<'a> = LaneRef<'a>;

    fn lane_of(&self, class: u32, rev: SchemaRev, field: u8, frame: &Frame) -> Option<LaneAddr> {
        self.frames.check(frame).ok()?;
        (class == classid() && rev == REV && field < 3).then_some(LaneAddr {
            space: ROWS,
            lane: u16::from(field),
            scope: READER,
        })
    }

    fn basis(&self, class: u32, rev: SchemaRev) -> Option<BasisDigest> {
        (class == classid() && rev == REV).then_some(self.basis)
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

/// FAILS IF the store does not read the basis through the ontology's view:
/// `resolve` must hand back the ontology's own field slice (borrowed, not a
/// copy), and a field count the ontology does not carry must be refused.
#[test]
fn the_bind_store_reads_its_basis_from_the_ontology() {
    let reg = OntologyRegistry::new_in_memory();
    let cv = ontology_view(&reg);

    let mut store = BindStore::new();
    store
        .register(&cv, classid(), schema(3), Vec::new())
        .unwrap();
    let r = store.resolve(&cv, classid(), REV).unwrap();
    let ontology_fields = cv.fields(classid_concept(classid()));
    assert_eq!(r.fields.len(), 3);
    assert!(
        std::ptr::eq(r.fields.as_ptr(), ontology_fields.as_ptr()),
        "the store borrows the ontology's fields"
    );
    assert_eq!(r.fields[2].label, "amount");

    // The ontology says three fields; a schema claiming four is refused.
    let mut other = BindStore::new();
    assert!(other
        .register(&cv, classid(), schema(4), Vec::new())
        .is_err());
    // A class the ontology carries no fields for cannot be bound.
    let unknown = compose_classid(0x0C1D, 1);
    assert!(other.register(&cv, unknown, schema(3), Vec::new()).is_err());
}

/// FAILS IF a VRL recipe compiled against the ontology's labels, run over
/// lanes bound through that view, counts differently from a direct scan, or
/// if a name the ontology does not carry compiles.
#[test]
fn a_vrl_recipe_runs_over_lanes_bound_through_the_ontology() {
    let reg = OntologyRegistry::new_in_memory();
    let cv = ontology_view(&reg);
    let amount: Vec<i32> = (0..200).map(|i| (i * 37) % 101 - 40).collect();
    let source = Source::new(amount.clone(), &cv);

    let mut store = BindStore::new();
    store
        .register(&cv, classid(), schema(3), Vec::new())
        .unwrap();
    let version = store.route(POSITION, classid()).unwrap();
    let frame = source.frames.seal();
    let fields = WideFieldMask::from_positions(&[0, 1, 2]);
    let binding: LaneBinding = store
        .bind_lanes(
            &cv,
            &source.frames,
            &source,
            LaneRequest {
                route: RouteAt {
                    position: POSITION,
                    version,
                },
                rev: REV,
                fields: &fields,
                frame: &frame,
                scope: READER,
                selection: ROWS,
            },
        )
        .unwrap();

    let recipe = Recipe::compile(
        ".id = .key\nif .properties.amount.value < 0 { abort }\nif .properties.state.value == 2 { abort }",
        &cv,
        classid_concept(classid()),
    )
    .unwrap();
    let w = Witness {
        binding: &binding,
        store: &store,
        view: &cv,
        frames: &source.frames,
        source: &source,
    };
    let direct = (0..amount.len())
        .filter(|&i| amount[i] >= 0 && source.lanes[1][i] != 2)
        .count() as u64;
    assert!(
        direct > 0 && direct < amount.len() as u64,
        "anti-vacuity: the filter drops some rows"
    );
    assert_eq!(recipe.count(&w).unwrap(), direct);

    // A label the ontology does not carry is not a path.
    assert!(Recipe::compile(
        "if .properties.tax.value < 0 { abort }",
        &cv,
        classid_concept(classid())
    )
    .is_err());
}

// A deliberately small, manually translated fixture from OTel semantic
// conventions v1.37.0 (model/{client,server,http,user}/registry.yaml).
// This is an HTTP sign-in observation projection, not an upstream definition
// of an Entra sign-in event. The URN is a local admission identity, not an
// official OTel IRI. The ordered RDF list is the local admitted layout.
// https://github.com/open-telemetry/semantic-conventions/tree/v1.37.0/model
const OTEL_SIGN_IN_TTL: &str = r#"
@prefix ogit: <http://www.purl.org/ogit/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
<http://www.purl.org/ogit/Telemetry/SignIn> a rdfs:Class ;
    rdfs:subClassOf ogit:Entity ;
    ogit:optional-attributes (
        <urn:otel:client.port>
        <urn:otel:server.port>
        <urn:otel:http.response.status_code>
        <urn:otel:client.address>
        <urn:otel:user.id>
    ) .
"#;

/// Cold fixture adapter: derive the view from the existing Turtle parser's
/// ordered schema, rather than hard-coding a second list of FieldRefs.
/// The alias is local to the VRL read/rename/filter grammar (which does not
/// accept dotted property labels); the predicate identity keeps the dots.
///
/// This witnesses the ontology-to-DT seam only. The production YAML importer,
/// schema_url-to-SchemaRev admission and typed text lanes are not implemented
/// here. REV is a local fixture revision, not the upstream release number.
fn otel_view<'a>(reg: &'a OntologyRegistry, ttl: &str) -> RegistryClassView<'a> {
    use lance_graph_ontology::semantic_types::SemanticTypeMap;
    use lance_graph_ontology::ttl_parse::TtlSource;
    use lance_graph_ontology::MappingProposalKind;

    let proposals = TtlSource::from_bytes("otel-v1.37.0-sign-in.ttl", ttl.as_bytes().to_vec())
        .parse_into_proposals("otel", SemanticTypeMap::defaults())
        .unwrap();
    let proposal = proposals.into_iter().next().expect("sign-in class");
    let MappingProposalKind::Entity { schema } = &proposal.kind else {
        panic!("sign-in must hydrate as an entity");
    };
    let fields = schema
        .properties
        .iter()
        .map(|p| {
            FieldRef::new(
                format!("urn:otel:{}", p.predicate),
                p.predicate.replace('.', "_"),
            )
        })
        .collect();
    reg.append_mapping(proposal).unwrap();
    registry_view(reg, ObjectView::new(DisplayTemplate::Detail, fields))
}

#[test]
fn otel_turtle_basis_replays_and_vrl_folds_the_present_lanes() {
    let reg = OntologyRegistry::new_in_memory();
    let cv = otel_view(&reg, OTEL_SIGN_IN_TTL);
    let concept = classid_concept(classid());
    let expected = [
        "urn:otel:client.port",
        "urn:otel:server.port",
        "urn:otel:http.response.status_code",
        "urn:otel:client.address",
        "urn:otel:user.id",
    ];
    assert_eq!(cv.fields(concept).len(), expected.len());
    for (field, iri) in cv.fields(concept).iter().zip(expected) {
        assert_eq!(field.predicate_iri, iri);
    }

    let mut store = BindStore::new();
    store
        .register(&cv, classid(), schema(expected.len()), Vec::new())
        .unwrap();

    // Cold replay from the same fixture in a fresh ontology registry.
    let replay_reg = OntologyRegistry::new_in_memory();
    let replay = otel_view(&replay_reg, OTEL_SIGN_IN_TTL);
    assert_eq!(cv.fields(concept), replay.fields(concept));
    assert_eq!(
        BasisDigest::registered(&cv, classid(), REV),
        BasisDigest::registered(&replay, classid(), REV)
    );
    assert!(store.resolve(&replay, classid(), REV).is_ok());
    assert!(store.resolve(&replay, classid(), SchemaRev(2)).is_err());

    // An altered ordered RDF list cannot reinterpret an already bound revision.
    let reordered_ttl = OTEL_SIGN_IN_TTL.replace(
        "<urn:otel:client.port>\n        <urn:otel:server.port>",
        "<urn:otel:server.port>\n        <urn:otel:client.port>",
    );
    let reordered_reg = OntologyRegistry::new_in_memory();
    let reordered = otel_view(&reordered_reg, &reordered_ttl);
    assert_ne!(cv.fields(concept), reordered.fields(concept));
    assert!(store.resolve(&reordered, classid(), REV).is_err());

    // Reuse the seam's integer lane source, binding only the integer fields.
    // The string definitions are admitted, but no string lane is fabricated.
    let mut source = Source::new(vec![200, 401, 403, 200, 429], &cv);
    // Row 1 is absent in every lane: presence 0 and value 0, as absence is stored.
    source.lanes[0][1] = 0;
    source.lanes[2][1] = 0;
    source.presence[0] &= !(1u64 << 1);
    let version = store.route(POSITION, classid()).unwrap();
    let frame = source.frames.seal();
    let fields = WideFieldMask::from_positions(&[0, 2]);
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
                rev: REV,
                fields: &fields,
                frame: &frame,
                scope: READER,
                selection: ROWS,
            },
        )
        .unwrap();
    let w = Witness {
        binding: &binding,
        store: &store,
        view: &cv,
        frames: &source.frames,
        source: &source,
    };

    let recipe = Recipe::compile(
        "if .properties.http_response_status_code.value < 400 { abort }",
        &cv,
        concept,
    )
    .unwrap();
    let direct = source.lanes[2]
        .iter()
        .enumerate()
        .filter(|&(i, status)| source.presence[i / 64] & (1u64 << (i % 64)) != 0 && *status >= 400)
        .count() as u64;
    assert_eq!(direct, 2);
    assert_eq!(recipe.count(&w).unwrap(), direct);
    assert_eq!(recipe.count_unknown(&w).unwrap(), 1);

    // Both positions 0 and 1 hold zero; only position 0 is present.
    let zero = Recipe::compile(
        "if .properties.client_port.value != 0 { abort }",
        &cv,
        concept,
    )
    .unwrap();
    assert_eq!(zero.count(&w).unwrap(), 1);
    assert_eq!(zero.count_unknown(&w).unwrap(), 1);

    // A sender-defined attribute does not acquire a field position.
    assert!(matches!(
        Recipe::compile(
            "if .properties.unadmitted_attribute.value < 0 { abort }",
            &cv,
            concept,
        ),
        Err(lance_graph_vrl::Refusal::UnknownPath(_))
    ));
    assert_eq!(cv.field_count(concept), 5);
}
