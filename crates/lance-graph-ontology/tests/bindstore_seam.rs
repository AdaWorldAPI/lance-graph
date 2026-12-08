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
