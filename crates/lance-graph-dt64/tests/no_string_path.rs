//! EXO-469: no label or IRI is touched on the bind or check path.
//!
//! `LaneSource::lane_of` takes the field position, and `LaneBinding` holds
//! positions, addresses and the basis digest. This file pins what that buys:
//!
//! - **Label invariance of the cost.** A non-empty `String` allocates when it
//!   is cloned and an empty one does not, so a bind that cloned labels would
//!   allocate more under a labelled view than under an unlabelled one. The two
//!   counts are equal.
//! - **The count itself is pinned** (`BIND_ALLOCATIONS`), so a clone of the
//!   IRIs (non-empty in both views) is caught too.
//! - **A check allocates nothing**, under the bound view or a renamed one.
//! - **Renaming every label and IRI after the bind changes no address.**

use std::cell::Cell;

use lance_graph_contract::class_view::{ClassId, ClassView, WideFieldMask};
use lance_graph_contract::ontology::{DisplayTemplate, FieldRef};
use lance_graph_dt64::dr::{Frame, FrameRevisions, FrameStore, Scope};
use lance_graph_dt64::{
    BasisDigest, BindStore, ClassSchema, CoordSpace, Extent, LaneAddr, LaneBinding, LaneRequest,
    LaneSource, RouteAt, SchemaRev,
};

// ── allocation counter ───────────────────────────────────────────────────────

struct CountingAlloc;
thread_local! {
    static ALLOCATIONS: Cell<u64> = const { Cell::new(0) };
}
// test-only counting allocator
#[allow(unsafe_code)]
// SAFETY: forwards to `System` unchanged; the counter is a const thread-local that never allocates.
unsafe impl std::alloc::GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        let _ = ALLOCATIONS.try_with(|c| c.set(c.get() + 1));
        // SAFETY: forwards the caller's layout to the system allocator.
        unsafe { std::alloc::System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: std::alloc::Layout) {
        // SAFETY: `ptr` came from `alloc`/`realloc` above with this layout.
        unsafe { std::alloc::System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: std::alloc::Layout, size: usize) -> *mut u8 {
        let _ = ALLOCATIONS.try_with(|c| c.set(c.get() + 1));
        // SAFETY: `ptr` came from this allocator with `layout`.
        unsafe { std::alloc::System.realloc(ptr, layout, size) }
    }
}
#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn allocations() -> u64 {
    ALLOCATIONS.with(Cell::get)
}

/// Allocations of one `bind_lanes` over three fields, measured 2026-12-08:
/// the binding's one address table. Raise it only with the reason; a string
/// clone per bound field adds three.
const BIND_ALLOCATIONS: u64 = 1;

// ── fixture ──────────────────────────────────────────────────────────────────

const CLASS: u32 = 0x0C1B_0001;
const VIEW_CLASS: ClassId = 0x0C1B;
const POSITION: u16 = 3;
const READER: Scope = Scope { id: 5 };
const SPACE: CoordSpace = CoordSpace {
    population: 1,
    coordinates: 1,
};
const FIELDS: usize = 3;

struct View(Vec<FieldRef>);

impl View {
    /// `prefix` names the IRIs; `labelled` gives every field a label.
    fn new(prefix: &str, labelled: bool) -> View {
        View(
            (0..FIELDS)
                .map(|k| {
                    let label = if labelled {
                        format!("Field number {k}")
                    } else {
                        String::new()
                    };
                    FieldRef::new(format!("{prefix}:field{k}"), label)
                })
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

/// Field `k` is lane `k`: the position is the field.
struct Source {
    lanes: Vec<Vec<i32>>,
    frames: FrameStore,
    /// Witness of the basis the position-is-lane table was built over (CLASS
    /// at rev 1), taken once, cold. Labels are not part of it, so it equals
    /// the digest of every store these tests register under prefix `t`.
    basis: BasisDigest,
}

impl Source {
    fn new() -> Source {
        let basis = BasisDigest::registered(&View::new("t", false), CLASS, SchemaRev(1)).unwrap();
        Source {
            lanes: (0..FIELDS as i32)
                .map(|k| (0..64).map(|r| k * 100 + r).collect())
                .collect(),
            frames: FrameStore::new(FrameRevisions {
                source: 1,
                relation_map: 1,
                coordinates: 1,
            }),
            basis,
        }
    }
}

impl LaneSource for Source {
    type Lane<'a> = &'a [i32];
    fn lane_of(&self, class: u32, rev: SchemaRev, field: u8, frame: &Frame) -> Option<LaneAddr> {
        self.frames.check(frame).ok()?;
        (class == CLASS && rev == SchemaRev(1) && usize::from(field) < self.lanes.len()).then_some(
            LaneAddr {
                space: SPACE,
                lane: u16::from(field),
                scope: READER,
            },
        )
    }
    fn basis(&self, class: u32, rev: SchemaRev) -> Option<BasisDigest> {
        (class == CLASS && rev == SchemaRev(1)).then_some(self.basis)
    }
    fn borrow(&self, addr: &LaneAddr) -> Option<&[i32]> {
        (addr.space == SPACE)
            .then(|| self.lanes.get(usize::from(addr.lane)))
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
                schema_rev: SchemaRev(1),
                field_count: FIELDS,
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

/// One bind of every field; returns the binding and its allocations.
fn bind(store: &BindStore, route: RouteAt, view: &View, source: &Source) -> (LaneBinding, u64) {
    let fields = WideFieldMask::from_positions(&[0, 1, 2]);
    let frame = source.frames.seal();
    let request = LaneRequest {
        route,
        rev: SchemaRev(1),
        fields: &fields,
        frame: &frame,
        scope: READER,
        selection: SPACE,
    };
    let before = allocations();
    let b = store
        .bind_lanes(view, &source.frames, source, request)
        .unwrap();
    (b, allocations() - before)
}

// ── witnesses ────────────────────────────────────────────────────────────────

/// FAILS IF: binding under a labelled view costs more than under an
/// unlabelled one (a label is cloned), or the count moves off the pin (an
/// IRI is cloned, or anything else per field is allocated).
#[test]
fn a_bind_allocates_the_same_with_or_without_labels() {
    let source = Source::new();
    let bare = View::new("t", false);
    let labelled = View::new("t", true);
    let (s_bare, r_bare) = store(&bare);
    let (s_lab, r_lab) = store(&labelled);
    // Warm once so lazily initialised state does not count.
    let _ = bind(&s_bare, r_bare, &bare, &source);
    let _ = bind(&s_lab, r_lab, &labelled, &source);

    let (_, n_bare) = bind(&s_bare, r_bare, &bare, &source);
    let (_, n_lab) = bind(&s_lab, r_lab, &labelled, &source);
    assert_eq!(n_bare, n_lab, "labels cost allocations on the bind path");
    assert_eq!(n_lab, BIND_ALLOCATIONS);
}

/// FAILS IF: a check allocates, under the bound view or under one whose
/// every label and IRI was renamed after the bind.
#[test]
fn a_check_allocates_nothing() {
    let source = Source::new();
    let view = View::new("t", true);
    let renamed = View::new("renamed-after-bind", true);
    let (store, route) = store(&view);
    let (b, _) = bind(&store, route, &view, &source);
    b.check(&store, &view, &source.frames, &source).unwrap();
    let before = allocations();
    for _ in 0..8 {
        b.check(&store, &view, &source.frames, &source).unwrap();
        b.check(&store, &renamed, &source.frames, &source).unwrap();
    }
    assert_eq!(allocations() - before, 0);
}

/// FAILS IF: renaming every label and IRI after the bind moves a bound lane,
/// or a fresh bind under the renamed view addresses another lane.
#[test]
fn renaming_after_the_bind_moves_no_lane() {
    let source = Source::new();
    let view = View::new("t", true);
    let renamed = View::new("renamed-after-bind", false);
    let (store, route) = store(&view);
    let (b, _) = bind(&store, route, &view, &source);
    let (fresh, _) = bind(&store, route, &renamed, &source);
    for field in 0..FIELDS as u8 {
        assert_eq!(b.addr(field), fresh.addr(field));
        let lane = b
            .lane(&store, &renamed, &source.frames, &source, field)
            .unwrap();
        assert!(std::ptr::eq(
            lane,
            source.lanes[usize::from(field)].as_slice()
        ));
    }
}
