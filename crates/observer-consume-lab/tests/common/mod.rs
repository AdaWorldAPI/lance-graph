//! Shared production `LaneBinding` fixture adapted from `lance-graph-dt64/tests/bound_read.rs`.
//! Numeric lanes are `i32` so `sum_i32_at` folds the exact borrowed lane slice.
#![allow(dead_code)]

use lance_graph_contract::class_view::{ClassId, ClassView, WideFieldMask};
use lance_graph_contract::ontology::{DisplayTemplate, FieldRef};
use lance_graph_dt64::dr::{Frame, FrameRevisions, FrameStore, Scope};
use lance_graph_dt64::{
    BasisDigest, BindStore, ClassSchema, CoordSpace, Extent, LaneAddr, LaneBinding, LaneRequest,
    LaneSource, PresenceSource, RouteAt, SchemaRev, SelAddr, SelectionSource,
};

pub const CLASS: u32 = 0x0D2A_0001;
pub const POSITION: u16 = 9;
pub const READER: Scope = Scope { id: 3 };
pub const OTHER_SCOPE: Scope = Scope { id: 4 };

pub struct View {
    pub class: ClassId,
    pub fields: Vec<FieldRef>,
}

impl View {
    pub fn new(class: u32, names: &[&str]) -> View {
        View {
            class: (class >> 16) as ClassId,
            fields: names
                .iter()
                .map(|n| FieldRef::new(format!("t:{n}"), *n))
                .collect(),
        }
    }
}

impl ClassView for View {
    fn fields(&self, class: ClassId) -> &[FieldRef] {
        if class == self.class {
            &self.fields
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

pub struct TestSource {
    pub at: Vec<u16>,
    pub lanes: Vec<Vec<i32>>,
    pub presence: Vec<Vec<u64>>,
    pub frames: FrameStore,
    /// (coordinate space, reader scope, positions)
    pub selections: Vec<(CoordSpace, Scope, Vec<u32>)>,
    pub vanish_sel: Vec<bool>,
    pub basis: BasisDigest,
    pub row_space: CoordSpace,
}

impl TestSource {
    pub fn new(n_rows: usize, lane: Vec<i32>, presence: Vec<u64>) -> Self {
        assert_eq!(lane.len(), n_rows);
        assert_eq!(presence.len(), n_rows.div_ceil(64));
        let view = View::new(CLASS, &["v"]);
        let basis = BasisDigest::registered(&view, CLASS, SchemaRev(1)).unwrap();
        let row_space = CoordSpace {
            population: n_rows as u64,
            coordinates: 1,
        };
        let other_space = CoordSpace {
            population: n_rows as u64,
            coordinates: 2,
        };
        Self {
            at: vec![0],
            lanes: vec![lane],
            presence: vec![presence],
            frames: FrameStore::new(FrameRevisions {
                source: 1,
                relation_map: 1,
                coordinates: 1,
            }),
            selections: vec![
                (
                    row_space,
                    READER,
                    vec![2, 0, 2, 1]
                        .into_iter()
                        .filter(|&p| (p as usize) < n_rows)
                        .collect(),
                ),
                (other_space, READER, vec![0]),
                (row_space, OTHER_SCOPE, vec![0]),
            ],
            vanish_sel: vec![false, false, false],
            basis,
            row_space,
        }
    }

    /// Bump frame store for an external event (accept/withdraw/append/rebase/code change).
    pub fn advance_source(&mut self, source_rev: Option<u64>, map_rev: u64, coord_rev: u64) {
        let r = self.frames.revisions();
        self.frames.advance(FrameRevisions {
            source: source_rev.unwrap_or(r.source + 1),
            relation_map: map_rev,
            coordinates: coord_rev,
        });
    }
}

impl LaneSource for TestSource {
    type Lane<'a> = &'a [i32];
    fn lane_of(&self, class: u32, rev: SchemaRev, field: u8, _frame: &Frame) -> Option<LaneAddr> {
        if class != CLASS || rev != SchemaRev(1) {
            return None;
        }
        let lane = *self.at.get(usize::from(field))?;
        Some(LaneAddr {
            space: self.row_space,
            lane,
            scope: READER,
        })
    }
    fn basis(&self, class: u32, rev: SchemaRev) -> Option<BasisDigest> {
        (class == CLASS && rev == SchemaRev(1)).then_some(self.basis)
    }
    fn borrow(&self, addr: &LaneAddr) -> Option<&[i32]> {
        self.lanes.get(usize::from(addr.lane)).map(Vec::as_slice)
    }
    fn frames(&self) -> &FrameStore {
        &self.frames
    }
}

impl PresenceSource for TestSource {
    fn borrow_presence(&self, addr: &LaneAddr) -> Option<&[u64]> {
        self.presence.get(usize::from(addr.lane)).map(Vec::as_slice)
    }
}

impl SelectionSource for TestSource {
    fn selection_of(&self, sel: u16, _frame: &Frame) -> Option<SelAddr> {
        let (space, scope, _) = self.selections.get(usize::from(sel))?;
        Some(SelAddr {
            space: *space,
            sel,
            scope: *scope,
        })
    }
    fn borrow_positions(&self, addr: &SelAddr) -> Option<&[u32]> {
        if self.vanish_sel[usize::from(addr.sel)] {
            return None;
        }
        self.selections
            .get(usize::from(addr.sel))
            .map(|(_, _, p)| p.as_slice())
    }
}

pub fn bind_production(source: &TestSource) -> (BindStore, RouteAt, LaneBinding) {
    let view = View::new(CLASS, &["v"]);
    let mut store = BindStore::new();
    store
        .register(
            &view,
            CLASS,
            ClassSchema {
                schema_rev: SchemaRev(1),
                field_count: 1,
                extent: Extent::DR64_CUBE,
            },
            Vec::new(),
        )
        .unwrap();
    let version = store.route(POSITION, CLASS).unwrap();
    let route = RouteAt {
        position: POSITION,
        version,
    };
    let frame = source.frames.seal();
    let fields = WideFieldMask::from_positions(&[0]);
    let binding = store
        .bind_lanes(
            &view,
            &source.frames,
            source,
            LaneRequest {
                route,
                rev: SchemaRev(1),
                fields: &fields,
                frame: &frame,
                scope: READER,
                selection: source.row_space,
            },
        )
        .unwrap();
    (store, route, binding)
}
