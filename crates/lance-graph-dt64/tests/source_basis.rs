//! EXO-469, cold basis integrity: a lane source's position table must be
//! built over the basis the store bound the class with.
//!
//! `lane_of` takes a position and nothing else, so a position carries no
//! meaning of its own. A source that built its table from another ordering
//! of the same fields would answer position 0 with the wrong field's lane,
//! and the positional path alone could not tell. The source therefore
//! declares the witness of the basis it built from (`LaneSource::basis`),
//! and binding and every check compare it with the store's as one `u128`.
//!
//! - **Reordered basis:** the store registers `[A, B]`, the source builds its
//!   table over `[B, A]` for the same class and revision. The bind is
//!   refused; it never returns `B` for position 0.
//! - **Undeclared basis:** a source that declares none is refused.
//! - **Same basis:** the bind succeeds and position 0 reads `A`'s own lane.
//! - **Display-only rename:** relabelling every field after a lawful
//!   construction keeps the witness, so binding and checking under the
//!   relabelled view address the same lanes.
//!
//! - **Changed after bind:** a source whose declared basis changes after a
//!   lawful bind is refused by `check` and `check_bound`.
//!
//! Disable run: `--features disable-source-basis` skips the comparison; the
//! reordered bind then succeeds and position 0 reads `B`'s lane, and the three
//! refusal tests fail.

use lance_graph_contract::class_view::{ClassId, ClassView, WideFieldMask};
use lance_graph_contract::ontology::{DisplayTemplate, FieldRef};
use lance_graph_dt64::dr::{Frame, FrameRevisions, FrameStore, Scope};
use lance_graph_dt64::{
    registered_basis, BasisDigest, BindStore, ClassSchema, CoordSpace, Extent, LaneAddr,
    LaneBinding, LaneRefusal, LaneRequest, LaneSource, RouteAt, SchemaRev,
};

const CLASS: u32 = 0x0C1C_0001;
const VIEW_CLASS: ClassId = 0x0C1C;
const REV: SchemaRev = SchemaRev(1);
const POSITION: u16 = 2;
const READER: Scope = Scope { id: 7 };
const SPACE: CoordSpace = CoordSpace {
    population: 1,
    coordinates: 1,
};

/// A view of one class whose fields are the given IRIs, in order, each
/// with `label` as its display label.
struct View(Vec<FieldRef>);

impl View {
    fn new(iris: &[&str], label: &str) -> View {
        View(
            iris.iter()
                .map(|iri| FieldRef::new((*iri).to_string(), format!("{label} {iri}")))
                .collect(),
        )
    }
}

impl ClassView for View {
    fn fields(&self, class: ClassId) -> &[FieldRef] {
        if class == VIEW_CLASS {
            &self.0
        } else {
            &[]
        }
    }
    fn template(&self, _class: ClassId) -> DisplayTemplate {
        DisplayTemplate::Detail
    }
    fn dolce_category_id(&self, _class: ClassId) -> u8 {
        0
    }
}

/// The owner's columns, named once at construction: column 0 holds field
/// `a`, column 1 field `b`. Their values differ, so a read tells them apart.
const COLUMNS: [&str; 2] = ["a", "b"];

/// A source that builds its position table once, at construction, from the
/// basis a view answers for the class: position `k` maps to the column named
/// by the basis's `k`th IRI. The comparison of names happens here, cold, and
/// never on `lane_of`.
struct Source {
    columns: Vec<Vec<i32>>,
    /// `table[k]` is the column of basis position `k`.
    table: Vec<u16>,
    basis: Option<BasisDigest>,
    frames: FrameStore,
}

impl Source {
    fn built_over(view: &View) -> Source {
        let fields = registered_basis(view, CLASS, REV).expect("the view answers the class");
        let table = fields
            .iter()
            .map(|f| {
                COLUMNS
                    .iter()
                    .position(|c| *c == f.predicate_iri)
                    .expect("every field is a column") as u16
            })
            .collect();
        Source {
            columns: vec![(0..8).collect(), (100..108).collect()],
            table,
            basis: Some(BasisDigest::of_basis(fields)),
            frames: FrameStore::new(FrameRevisions {
                source: 1,
                relation_map: 1,
                coordinates: 1,
            }),
        }
    }

    fn column(&self, name: &str) -> &[i32] {
        let k = COLUMNS.iter().position(|c| *c == name).unwrap();
        &self.columns[k]
    }
}

impl LaneSource for Source {
    type Lane<'a> = &'a [i32];
    fn lane_of(&self, class: u32, rev: SchemaRev, field: u8, frame: &Frame) -> Option<LaneAddr> {
        self.frames.check(frame).ok()?;
        if class != CLASS || rev != REV {
            return None;
        }
        self.table.get(usize::from(field)).map(|&lane| LaneAddr {
            space: SPACE,
            lane,
            scope: READER,
        })
    }
    fn basis(&self, class: u32, rev: SchemaRev) -> Option<BasisDigest> {
        (class == CLASS && rev == REV)
            .then_some(self.basis)
            .flatten()
    }
    fn borrow(&self, addr: &LaneAddr) -> Option<&[i32]> {
        (addr.space == SPACE)
            .then(|| self.columns.get(usize::from(addr.lane)))
            .flatten()
            .map(Vec::as_slice)
    }
    fn frames(&self) -> &FrameStore {
        &self.frames
    }
}

fn store(view: &View) -> (BindStore, RouteAt) {
    let mut store = BindStore::new();
    store
        .register(
            view,
            CLASS,
            ClassSchema {
                schema_rev: REV,
                field_count: 2,
                extent: Extent::DR64_CUBE,
            },
            Vec::new(),
        )
        .unwrap();
    let version = store.route(POSITION, CLASS).unwrap();
    (
        store,
        RouteAt {
            position: POSITION,
            version,
        },
    )
}

fn bind(
    store: &BindStore,
    route: RouteAt,
    view: &View,
    source: &Source,
) -> Result<LaneBinding, LaneRefusal> {
    let fields = WideFieldMask::from_positions(&[0, 1]);
    let frame = source.frames.seal();
    store.bind_lanes(
        view,
        &source.frames,
        source,
        LaneRequest {
            route,
            rev: REV,
            fields: &fields,
            frame: &frame,
            scope: READER,
            selection: SPACE,
        },
    )
}

/// FAILS IF: a source whose table was built over `[b, a]` binds under a
/// store that registered `[a, b]`, i.e. position 0 would read `b`.
#[test]
fn a_reordered_source_basis_is_refused() {
    let registered = View::new(&["a", "b"], "Field");
    let reordered = View::new(&["b", "a"], "Field");
    let (store, route) = store(&registered);
    let source = Source::built_over(&reordered);
    // The table really is reordered: position 0 is column `b`.
    assert_eq!(source.table, vec![1, 0]);
    match bind(&store, route, &registered, &source) {
        Err(LaneRefusal::SourceBasis { class }) => assert_eq!(class, CLASS),
        Err(other) => panic!("refused for another reason: {other:?}"),
        Ok(b) => {
            let lane = b
                .lane(&store, &registered, &source.frames, &source, 0)
                .unwrap();
            panic!(
                "bound a reordered basis; position 0 reads {:?} (column b is {:?})",
                &lane[..2],
                &source.column("b")[..2]
            );
        }
    }
}

/// FAILS IF: a source that declares no basis is read as matching.
#[test]
fn an_undeclared_source_basis_is_refused() {
    let registered = View::new(&["a", "b"], "Field");
    let (store, route) = store(&registered);
    let mut source = Source::built_over(&registered);
    source.basis = None;
    assert!(matches!(
        bind(&store, route, &registered, &source),
        Err(LaneRefusal::SourceBasis { class: CLASS })
    ));
}

/// FAILS IF: a source built over the registered basis is refused, or its
/// position 0 is not column `a`'s own slice. The positive twin of the two
/// refusals above.
#[test]
fn the_registered_basis_binds_and_reads_its_own_lane() {
    let registered = View::new(&["a", "b"], "Field");
    let (store, route) = store(&registered);
    let source = Source::built_over(&registered);
    let b = bind(&store, route, &registered, &source).unwrap();
    b.check(&store, &registered, &source.frames, &source)
        .unwrap();
    for (field, name) in [(0u8, "a"), (1, "b")] {
        let lane = b
            .lane(&store, &registered, &source.frames, &source, field)
            .unwrap();
        assert!(std::ptr::eq(lane, source.column(name)));
    }
}

/// FAILS IF: relabelling every field after a lawful construction changes the
/// basis witness, refuses the check, or moves a lane. Labels are display
/// only; the witness covers the ordered IRIs.
#[test]
fn a_display_only_rename_after_construction_is_inert() {
    let registered = View::new(&["a", "b"], "Field");
    let relabelled = View::new(&["a", "b"], "Renamed");
    assert_ne!(registered.0[0].label, relabelled.0[0].label);
    assert_eq!(
        BasisDigest::registered(&registered, CLASS, REV),
        BasisDigest::registered(&relabelled, CLASS, REV)
    );
    let (store, route) = store(&registered);
    let source = Source::built_over(&registered);
    let b = bind(&store, route, &registered, &source).unwrap();
    b.check(&store, &relabelled, &source.frames, &source)
        .unwrap();
    let fresh = bind(&store, route, &relabelled, &source).unwrap();
    for field in 0..2u8 {
        assert_eq!(b.addr(field), fresh.addr(field));
        let lane = b
            .lane(&store, &relabelled, &source.frames, &source, field)
            .unwrap();
        assert!(std::ptr::eq(
            lane,
            source.column(COLUMNS[usize::from(field)])
        ));
    }
}

/// FAILS IF: a binding made lawfully keeps passing `check` or `check_bound`
/// after the source's declared basis has changed (to another ordering, or to
/// none). The check path carries the same guard as the bind path; the silent
/// twin is `the_registered_basis_binds_and_reads_its_own_lane`, whose checks
/// pass while the declared basis is unchanged.
#[test]
fn a_changed_source_basis_is_refused_on_check() {
    let registered = View::new(&["a", "b"], "Field");
    let reordered = View::new(&["b", "a"], "Field");
    let (store, route) = store(&registered);
    let mut source = Source::built_over(&registered);
    let b = bind(&store, route, &registered, &source).unwrap();
    b.check_bound(&store, &source.frames, &source).unwrap();

    for declared in [BasisDigest::registered(&reordered, CLASS, REV), None] {
        assert_ne!(declared, source.basis, "the declared basis really changed");
        source.basis = declared;
        assert!(matches!(
            b.check(&store, &registered, &source.frames, &source),
            Err(LaneRefusal::SourceBasis { class: CLASS })
        ));
        assert!(matches!(
            b.check_bound(&store, &source.frames, &source),
            Err(LaneRefusal::SourceBasis { class: CLASS })
        ));
    }
}
