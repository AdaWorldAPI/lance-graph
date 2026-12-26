//! D-VCOMP-1: three representations of one adjacency, shared by the tests and
//! the cost example. Lab code over existing public API; no production type.
//!
//! | arm | resident | the relation between members |
//! |---|---|---|
//! | A | one row per related member pair ([`explicit`]) | stored |
//! | B | one property per member, one coarse edge per group pair ([`Coarse`]) | read off the property |
//! | C | one property per member ([`Members`]) and a law lane (`LaneBinding::bind_law`) | calculated |
//!
//! B and C read the property through a registered class and its presence
//! plane. A member's group is `hi * stride + lo`; `stride` is 1 when one
//! property names the group.

// Each test binary and the example use a different part of this module.
#![allow(dead_code)]

pub mod call;

use lance_graph_contract::class_view::{ClassId, ClassView, WideFieldMask};
use lance_graph_contract::lane_law::LawProgram;
use lance_graph_contract::ontology::{DisplayTemplate, FieldRef};
use lance_graph_dt64::dr::{Frame, FrameRevisions, FrameStore, LocalMap, MapTable, Scope, Width};
use lance_graph_dt64::{
    BasisDigest, BindStore, ClassSchema, CoordSpace, Extent, LaneAddr, LaneBinding, LaneRefusal,
    LaneRequest, LaneSource, LawId, PresenceSource, RouteAt, SchemaRev,
};
use lance_graph_mask_risc::{
    execute_extent, execute_into, words_for, Foreign, ForeignPlane, GroupFold, GroupKey, LaneRef,
    MaskOp, Operand, Out, Planes, Program, Scratch, Terminal, Value,
};
use lance_graph_xlog::cube::{Atom, Cube, CubeLanes};

pub const REV: SchemaRev = SchemaRev(1);
pub const READER: Scope = Scope { id: 9 };
pub const MEMBER: u32 = 0x7F0E_0001;
pub const COARSE: u32 = 0x7F0F_0001;
const MEMBER_AT: u16 = 2;
const COARSE_AT: u16 = 3;

/// Field positions of the member class.
pub const LAYER: u8 = 0;
pub const TRACK: u8 = 1;
pub const PRIORITY: u8 = 2;

pub struct View(Vec<FieldRef>, Vec<FieldRef>);

impl View {
    pub fn new() -> Self {
        let f = |names: &[&str]| {
            names
                .iter()
                .map(|n| FieldRef::new(format!("lab:{n}"), *n))
                .collect()
        };
        View(f(&["layer", "track", "priority"]), f(&["src", "dst"]))
    }
}

impl ClassView for View {
    fn fields(&self, class: ClassId) -> &[FieldRef] {
        match u32::from(class) {
            c if c == MEMBER >> 16 => &self.0,
            c if c == COARSE >> 16 => &self.1,
            _ => &[],
        }
    }
    fn template(&self, _class: ClassId) -> DisplayTemplate {
        DisplayTemplate::Card
    }
    fn dolce_category_id(&self, _class: ClassId) -> u8 {
        0
    }
}

/// The resident table: row `i` is `identity[i] : layer, track, priority`,
/// with one presence plane for the row. An absent row holds zeros.
pub struct Members {
    pub layer: Vec<u32>,
    pub track: Vec<u32>,
    pub priority: Vec<i32>,
    pub present: Vec<u64>,
    /// Whether the source lends its presence plane (a test turns it off).
    pub lends_presence: bool,
    revision: u64,
    frames: FrameStore,
    basis: BasisDigest,
}

impl Members {
    pub fn new(n: usize, place: impl Fn(usize) -> (u32, u32)) -> Self {
        let mut present = vec![u64::MAX; words_for(n)];
        if !n.is_multiple_of(64) {
            *present.last_mut().unwrap() = (1 << (n % 64)) - 1;
        }
        Members {
            layer: (0..n).map(|i| place(i).0).collect(),
            track: (0..n).map(|i| place(i).1).collect(),
            priority: vec![0; n],
            present,
            lends_presence: true,
            revision: 1,
            frames: FrameStore::new(FrameRevisions {
                source: 1,
                relation_map: 1,
                coordinates: 1,
            }),
            basis: BasisDigest::registered(&View::new(), MEMBER, REV).unwrap(),
        }
    }

    pub fn len(&self) -> usize {
        self.layer.len()
    }

    pub fn is_present(&self, i: usize) -> bool {
        self.present[i / 64] >> (i % 64) & 1 == 1
    }

    /// Every write moves the frame, so a binding made before it is refused.
    fn written(&mut self) {
        self.revision += 1;
        self.frames.advance(FrameRevisions {
            source: self.revision,
            relation_map: 1,
            coordinates: 1,
        });
    }

    pub fn set_layer(&mut self, i: usize, layer: u32) {
        self.layer[i] = layer;
        self.written();
    }

    pub fn set_priority(&mut self, i: usize, p: i32) {
        self.priority[i] = p;
        self.written();
    }

    /// Absent is presence 0 and value 0.
    pub fn withdraw(&mut self, i: usize) {
        self.present[i / 64] &= !(1 << (i % 64));
        self.layer[i] = 0;
        self.track[i] = 0;
        self.priority[i] = 0;
        self.written();
    }

    fn space(&self) -> CoordSpace {
        CoordSpace {
            population: 1,
            coordinates: 1,
        }
    }
}

impl LaneSource for Members {
    type Lane<'a> = LaneRef<'a>;
    fn lane_of(&self, class: u32, rev: SchemaRev, field: u8, _f: &Frame) -> Option<LaneAddr> {
        (class == MEMBER && rev == REV && field <= PRIORITY).then(|| LaneAddr {
            space: self.space(),
            lane: u16::from(field),
            scope: READER,
        })
    }
    fn basis(&self, class: u32, rev: SchemaRev) -> Option<BasisDigest> {
        (class == MEMBER && rev == REV).then_some(self.basis)
    }
    fn borrow(&self, a: &LaneAddr) -> Option<LaneRef<'_>> {
        match a.lane {
            0 => Some(LaneRef::U32(&self.layer)),
            1 => Some(LaneRef::U32(&self.track)),
            2 => Some(LaneRef::I32(&self.priority)),
            _ => None,
        }
    }
    fn frames(&self) -> &FrameStore {
        &self.frames
    }
}

impl PresenceSource for Members {
    fn borrow_presence(&self, _a: &LaneAddr) -> Option<&[u64]> {
        self.lends_presence.then_some(self.present.as_slice())
    }
}

/// Both classes registered and routed in one store.
pub struct World {
    pub store: BindStore,
    pub view: View,
    pub member: RouteAt,
    pub coarse: RouteAt,
}

pub fn world() -> World {
    let (mut store, view) = (BindStore::new(), View::new());
    let mut add = |class, position, field_count| {
        let schema = ClassSchema {
            schema_rev: REV,
            field_count,
            extent: Extent::DR64_CUBE,
        };
        store.register(&view, class, schema, Vec::new()).unwrap();
        let version = store.route(position, class).unwrap();
        RouteAt { position, version }
    };
    let member = add(MEMBER, MEMBER_AT, 3);
    let coarse = add(COARSE, COARSE_AT, 2);
    World {
        store,
        view,
        member,
        coarse,
    }
}

pub fn bind(w: &World, m: &Members) -> Result<LaneBinding, LaneRefusal> {
    w.store.bind_lanes(
        &w.view,
        &m.frames,
        m,
        LaneRequest {
            route: w.member,
            rev: REV,
            fields: &WideFieldMask::from_positions(&[LAYER, TRACK, PRIORITY]),
            frame: &m.frames.seal(),
            scope: READER,
            selection: m.space(),
        },
    )
}

/// Representation B's second table: one row per related GROUP pair, a plain
/// cube relation over group coordinates. A repeated row is a second
/// occurrence.
pub struct Coarse {
    pub table: MapTable,
    pub cube: Cube,
}

pub fn table(n: u32) -> MapTable {
    let ids: Vec<u64> = (0..u64::from(n)).collect();
    let mut t = MapTable::new(1, 1);
    t.advance(
        1,
        1,
        vec![(0, Some(LocalMap::prepare(Width::W256, &ids).unwrap()))],
    );
    t
}

impl Coarse {
    pub fn new(groups: u32, edges: &[(u32, u32)]) -> Self {
        let table = table(groups);
        let cube = Cube::new(&table, &table.seal(), 0, &[edges]).unwrap();
        Coarse { table, cube }
    }

    pub fn lanes(&self) -> CubeLanes<'_> {
        let basis = BasisDigest::registered(&View::new(), COARSE, REV).unwrap();
        CubeLanes::new(
            &self.cube,
            &self.table,
            0,
            COARSE,
            REV,
            basis,
            [0, 1],
            READER,
        )
    }

    pub fn bind(&self, w: &World, source: &CubeLanes<'_>) -> LaneBinding {
        w.store
            .bind_lanes(
                &w.view,
                self.table.frames(),
                source,
                LaneRequest {
                    route: w.coarse,
                    rev: REV,
                    fields: &WideFieldMask::from_positions(&[0, 1]),
                    frame: &self.table.seal(),
                    scope: READER,
                    selection: source.space(),
                },
            )
            .unwrap()
    }
}

/// How a group's successors are found.
#[derive(Clone, Copy)]
pub enum Step<'a> {
    /// B: the coarse edges' two lanes and their live plane. The cube folds
    /// a withdrawn row out of the lanes it lends, so here the plane is all
    /// ones; it is read because the lane contract says so.
    Edges {
        src: &'a [u32],
        dst: &'a [u32],
        live: &'a [u64],
    },
    /// C: one law per property; a result past its property's range names no
    /// group.
    Laws { hi: LawProgram, lo: LawProgram },
}

impl Step<'_> {
    /// Calls `f(row, src, dst)` once per occurrence.
    pub fn each(&self, groups: usize, stride: usize, mut f: impl FnMut(usize, usize, usize)) {
        match *self {
            Step::Edges { src, dst, live } => {
                for (e, (&s, &d)) in src.iter().zip(dst).enumerate() {
                    if live[e / 64] >> (e % 64) & 1 == 1 {
                        f(e, s as usize, d as usize);
                    }
                }
            }
            Step::Laws { hi, lo } => {
                for g in 0..groups {
                    let next = hi
                        .apply((g / stride) as u32)
                        .zip(lo.apply((g % stride) as u32));
                    if let Some((h, l)) = next {
                        let (h, l) = (h as usize, l as usize);
                        if h < groups / stride && l < stride {
                            f(g, g, h * stride + l);
                        }
                    }
                }
            }
        }
    }
}

/// B's step, read through the registered coarse class.
pub fn edges<'a>(
    w: &World,
    c: &'a Coarse,
    source: &'a CubeLanes<'_>,
    binding: &LaneBinding,
) -> Step<'a> {
    let (mut src, mut dst, mut live): (&[u32], &[u32], &[u64]) = (&[], &[], &[]);
    for item in binding
        .borrow_all_present_bound(&w.store, c.table.frames(), source)
        .unwrap()
    {
        let (field, lane, plane) = item.unwrap();
        let LaneRef::U32(l) = lane else {
            panic!("a relation lane is u32")
        };
        if field == 0 {
            src = l;
        } else {
            dst = l;
        }
        live = plane;
    }
    Step::Edges { src, dst, live }
}

/// The property lanes as the class lends them.
#[derive(Clone, Copy)]
pub struct Lent<'a> {
    pub lanes: [LaneRef<'a>; 3],
    pub present: &'a [u64],
    pub n: usize,
}

pub fn lend<'a>(w: &World, b: &LaneBinding, m: &'a Members) -> Result<Lent<'a>, LaneRefusal> {
    let mut lanes = [LaneRef::U32(&[]); 3];
    let mut present: &[u64] = &[];
    for item in b.borrow_all_present_bound(&w.store, &m.frames, m)? {
        let (field, lane, plane) = item?;
        lanes[usize::from(field)] = lane;
        present = plane;
    }
    Ok(Lent {
        lanes,
        present,
        n: m.len(),
    })
}

/// The two law lanes of a binding, checked and lent.
pub fn laws(
    w: &World,
    b: &LaneBinding,
    m: &Members,
    ids: [LawId; 2],
) -> Result<Step<'static>, LaneRefusal> {
    let (_, _, hi) = b.borrow_law_bound(&w.store, &m.frames, m, ids[0])?;
    let (_, _, lo) = b.borrow_law_bound(&w.store, &m.frames, m, ids[1])?;
    Ok(Step::Laws { hi: *hi, lo: *lo })
}

/// The fold: `k` stations over `groups` groups. Every buffer is allocated
/// here, once; [`Fold::walk`] allocates nothing.
pub struct Fold {
    pub k: usize,
    pub groups: usize,
    pub stride: usize,
    /// Members per group.
    size: Vec<i64>,
    /// `prefix[t * groups + g]`: walks of `t + 1` stations ending in `g`.
    prefix: Vec<u64>,
    /// `suffix[t * groups + g]`: continuations from one member of `g` at `t`.
    suffix: Vec<u64>,
    /// One bit per group.
    live: Vec<u64>,
    count: Program,
    member: Program,
    scratch: Scratch<'static>,
}

impl Fold {
    pub fn new(k: usize, groups: usize, stride: usize, n: usize) -> Self {
        let key = if stride == 1 {
            GroupKey::Lane(0)
        } else {
            GroupKey::Pair {
                hi: 0,
                lo: 1,
                stride: stride as u32,
            }
        };
        let count = Program {
            ops: vec![],
            terminal: Terminal::GroupReduce {
                mask: Operand::Plane(0),
                key,
                fold: GroupFold::Count,
            },
            scratch_slots: 0,
        };
        // "Is my group live": the property is the foreign key into one bit
        // per group.
        let member = Program {
            ops: vec![MaskOp::Gather {
                lane: 0,
                foreign: 0,
                under: Some(Operand::Plane(0)),
                dst: 0,
            }],
            terminal: Terminal::Count {
                mask: Operand::Scratch(0),
            },
            scratch_slots: 1,
        };
        Fold {
            k,
            groups,
            stride,
            size: vec![0; groups],
            prefix: vec![0; k * groups],
            suffix: vec![0; k * groups],
            live: vec![0; words_for(groups)],
            scratch: Scratch::for_program(&member, n).unwrap(),
            count,
            member,
        }
    }

    /// Bytes this fold keeps, all of them per group and station.
    pub fn working_bytes(&self) -> usize {
        8 * (self.size.len() + self.prefix.len() + self.suffix.len() + self.live.len())
    }

    /// Walks of `k` stations; `start` keeps the first station in one group.
    pub fn walk(&mut self, lent: &Lent<'_>, step: &Step<'_>, start: Option<usize>) -> u64 {
        let planes = Planes {
            n_rows: lent.n,
            masks: &[lent.present],
            lanes: &lent.lanes,
        };
        execute_into(
            &self.count,
            &planes,
            &Foreign::NONE,
            &mut self.scratch,
            Out::I64(&mut self.size),
        )
        .unwrap();
        self.compose(step, start)
    }

    /// As [`Fold::walk`], with the group sizes folded one extent at a time.
    pub fn walk_by_extent(
        &mut self,
        lent: &Lent<'_>,
        step: &Step<'_>,
        start: Option<usize>,
        extent: usize,
    ) -> u64 {
        let planes = Planes {
            n_rows: lent.n,
            masks: &[lent.present],
            lanes: &lent.lanes,
        };
        self.size.fill(0);
        let mut part = vec![0i64; self.groups];
        for lo in (0..lent.n).step_by(extent) {
            execute_extent(
                &self.count,
                &planes,
                &Foreign::NONE,
                &mut self.scratch,
                Out::I64(&mut part),
                lo..(lo + extent).min(lent.n),
            )
            .unwrap();
            for (s, p) in self.size.iter_mut().zip(&part) {
                *s += p;
            }
        }
        self.compose(step, start)
    }

    fn compose(&mut self, step: &Step<'_>, start: Option<usize>) -> u64 {
        let (k, g, stride) = (self.k, self.groups, self.stride);
        let size = &self.size;
        for (x, p) in self.prefix[..g].iter_mut().enumerate() {
            *p = if start.is_none_or(|s| s == x) {
                size[x] as u64
            } else {
                0
            };
        }
        for t in 1..k {
            let (done, rest) = self.prefix.split_at_mut(t * g);
            let (from, to) = (&done[(t - 1) * g..], &mut rest[..g]);
            to.fill(0);
            step.each(g, stride, |_, s, d| {
                let add = from[s].checked_mul(size[d] as u64).expect("fits u64");
                to[d] = to[d].checked_add(add).expect("fits u64");
            });
        }
        self.suffix[(k - 1) * g..].fill(1);
        for t in (0..k - 1).rev() {
            let (rest, done) = self.suffix.split_at_mut((t + 1) * g);
            let (to, from) = (&mut rest[t * g..], &done[..g]);
            to.fill(0);
            step.each(g, stride, |_, s, d| {
                let add = from[d].checked_mul(size[d] as u64).expect("fits u64");
                to[s] = to[s].checked_add(add).expect("fits u64");
            });
        }
        self.prefix[(k - 1) * g..].iter().sum()
    }

    /// Walks whose step `t -> t + 1` uses this occurrence.
    pub fn through(&self, t: usize, src: usize, dst: usize) -> u64 {
        let g = self.groups;
        self.prefix[t * g + src] * self.size[dst] as u64 * self.suffix[(t + 1) * g + dst]
    }

    /// Walks that pass one given member of `src` at `t` and one given member
    /// of `dst` at `t + 1`.
    pub fn through_pair(&self, t: usize, src: usize, dst: usize) -> u64 {
        let g = self.groups;
        self.prefix[t * g + src] / self.size[src] as u64 * self.suffix[(t + 1) * g + dst]
    }

    fn mark_live(&mut self, t: usize) {
        self.live.fill(0);
        for x in 0..self.groups {
            let at = t * self.groups + x;
            if self.prefix[at] > 0 && self.suffix[at] > 0 {
                self.live[x / 64] |= 1 << (x % 64);
            }
        }
    }

    /// How many members occur at station `t`. Needs `stride == 1`.
    pub fn members_at(&mut self, lent: &Lent<'_>, t: usize) -> usize {
        self.member_mask(lent, t)
            .iter()
            .map(|w| w.count_ones())
            .sum::<u32>() as usize
    }

    /// The members at station `t`, one bit per row, in the fold's scratch.
    pub fn member_mask(&mut self, lent: &Lent<'_>, t: usize) -> &[u64] {
        assert_eq!(self.stride, 1);
        self.mark_live(t);
        let planes = Planes {
            n_rows: lent.n,
            masks: &[lent.present],
            lanes: &lent.lanes,
        };
        let foreign = [ForeignPlane {
            words: &self.live,
            rows: self.groups,
        }];
        let v = execute_into(
            &self.member,
            &planes,
            &Foreign {
                planes: &foreign,
                lanes: &[],
            },
            &mut self.scratch,
            Out::None,
        )
        .unwrap();
        assert!(matches!(v, Value::Count(_)));
        self.scratch.slot(0).unwrap()
    }
}

/// Representation A: the join written down. One row per related member pair.
pub fn explicit(m: &Members, groups: usize, stride: usize, step: &Step<'_>) -> Vec<(u32, u32)> {
    let group =
        |i: usize| m.layer[i] as usize * stride + if stride == 1 { 0 } else { m.track[i] as usize };
    let mut rows = Vec::new();
    step.each(groups, stride, |_, s, d| {
        for a in (0..m.len()).filter(|&i| m.is_present(i) && group(i) == s) {
            for b in (0..m.len()).filter(|&i| m.is_present(i) && group(i) == d) {
                rows.push((a as u32, b as u32));
            }
        }
    });
    rows
}

/// The body recipe of a walk through `k` stations.
pub fn chain(k: usize) -> Vec<Atom> {
    (1..k as u8)
        .map(|v| Atom {
            rel: 0,
            vars: [v - 1, v],
        })
        .collect()
}
