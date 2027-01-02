//! The resident hypercube: one execution context for every relation, and
//! views into it (D-XLOG-NATIVE-7, PR #1911; board entry `2026-11-01-xlog-resident-hypercube-context.md`).
//!
//! [`support`](crate::support) and [`bag_count`](crate::bag_count) build their
//! lanes per call, oriented for one join. A [`Cube`] builds them once, for
//! every relation and both columns, against one shared coordinate map: each
//! id in either column of any relation is looked up once, at construction,
//! and stored as its local position in the tile. Afterwards any relation can
//! join any other on either column without new lanes, new lookups or a new
//! index.
//!
//! The operations a caller composes ([`Cube::scan`], [`Cube::bind`],
//! [`Cube::join`]) return [`View`]s. A view is a `Copy` handle into the
//! cube's node list; making one touches no rows and runs nothing. Only the
//! terminals run:
//!
//! | terminal | answer | how |
//! |---|---|---|
//! | [`Cube::support`] | which join values have a partner on both sides | two `ScatterOrU32` programs, `and` |
//! | [`Cube::bag_count`] | derivations per join value | per side `popcount(presence & selection)` at each coordinate, or one `GroupReduce Count` program where pairs repeat; checked `i64` product |
//! | [`Cube::materialize_rows`] | the joined tuples | the one named place rows are built |
//!
//! Every terminal re-checks the cube's `MapTable` frame, so a view over a
//! stale coordinate assignment is refused. [`CubeStats`] counts programs run
//! and rows materialized, so a test can show that composing views runs
//! nothing.
//!
//! Scope: one tile (at most 256 ids across all relations), binary relations,
//! a join of two sides, at most one bound per side and only on the side's
//! free column, and at most one [`Cube::restrict`] per column of a side (a
//! bag restriction by a stored set, co-addressed, EXO-327). Union and difference are not
//! here as views.
//!
//! [`Cube::closure`] is the one recursive terminal: `edge⁺` of one binary
//! relation, computed semi-naively over row masks built from the relation's
//! resident lanes (D-STAUNEN-5 P1). The delta difference is `mask_andnot`
//! inside the cube; nothing is added to the cube and no tuple is built.

mod body;
mod counts;
mod lend;
mod nary;
mod prepared;
pub use body::{
    Atom, BodyAnswer, BodyRefusal, BodyScratch, OperandPlane, PairAnswer, PresenceAtom, Restrict,
    MAX_BODY_VARS,
};
pub use lend::CubeLanes;
pub use nary::{CartesianLaw, NaryGroups, NaryId};
pub use prepared::PreparedRefusal;

use std::cell::{Cell, OnceCell};
use std::sync::atomic::{AtomicU64, Ordering};

use lance_graph_dt64::dr::{
    law_ordinal, law_place, Axis, Frame, FrameRefusal, FrameStore, LocalMap, LocateRefusal,
    MapRead, MapRefusal, MapTable, PairDir, PairPlane, StandRefusal, TileId, TileMap, Width,
};
use lance_graph_dt64::{
    relation_reach, AlgebraRef, BindStore, CoordSpace, LaneBinding, LaneRefusal, MethodRef,
    ReachBuf, ReachRefusal, Refusal, RelNo, RelationSource,
};
use lance_graph_mask_risc::{LaneRef, Out};
use lance_graph_quack::{Agg, Cmp, Col, Filter, GroupAddr, GroupAgg, Mask, Query};
use ndarray::simd::{checked_binary_i64, mask_and, mask_andnot, mask_any, mask_or_assign, I64Op};

use counts::{add_masked, add_row, row_of, CountPlanes};

use crate::wide::{self, DeltaLog, WideRefusal, WideRows, WideStats, BLOCK_POSITIONS};
use crate::{all_live, check_bag_count_shape, run_lanes, BoundRefusal, NativeRefusal, Word};

/// A relation's index in the order given to [`Cube::new`].
pub type RelId = u32;

/// A stored one-column set's index, in the order [`Cube::add_set`] added it.
pub type SetId = u32;

/// An expression over stored sets, the input of [`Cube::reach`]
/// (D-XLOG-W5-B, decision D2). The leaves are stored sets and relation
/// columns ([`SetExpr::Column`]). The only operators are and, or and and-not:
/// there are no constants and no complement of the universe. It is plain data; building one runs nothing,
/// and [`Cube::reach`] evaluates it inside the terminal, so no mask computed
/// by one program is handed to another.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SetExpr {
    /// A set [`Cube::add_set`] stored.
    Set(SetId),
    /// The distinct values of column `col` of relation `rel` (EXO-394): the
    /// positions that occur in that column of the relation's effective edges.
    /// XLOG's `h(X) :- r(_, X).` is `Column { rel: r, col: 1 }`. It is read by
    /// the same fold as [`Cube::support`], inside the terminal that evaluates
    /// the expression, so no computed mask is handed between terminals.
    Column {
        /// A relation of the cube.
        rel: RelId,
        /// 0 or 1.
        col: u8,
    },
    /// Both.
    And(Box<SetExpr>, Box<SetExpr>),
    /// Either.
    Or(Box<SetExpr>, Box<SetExpr>),
    /// The first and not the second.
    AndNot(Box<SetExpr>, Box<SetExpr>),
    /// [`Cube::reach`] along relation `rel` from `seed`, every step landing
    /// in `target`, seeds included. As a node, a reachable set composes with
    /// the other operators inside one terminal (`reach ∧ blocked`), so a
    /// recursive head is never stored and handed back as a mask.
    Reach {
        /// The binary relation stepped along.
        rel: RelId,
        /// Which way a step goes: column 0 to column 1, or back.
        dir: ReachDir,
        /// Where the walk starts.
        seed: Box<SetExpr>,
        /// Where each step may land.
        target: Box<SetExpr>,
    },
}

/// The direction a [`SetExpr::Reach`] steps along its relation.
///
/// Both read the relation's one pair plane, in its forward or its backward
/// rows; neither builds a reversed relation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReachDir {
    /// From column 0 to column 1: `h(Y) :- h(X), e(X, Y)`.
    Forward,
    /// From column 1 to column 0: `h(X) :- e(X, Y), h(Y)` (EXO-463).
    Backward,
}

impl ReachDir {
    fn pair(self) -> PairDir {
        match self {
            Self::Forward => PairDir::Forward,
            Self::Backward => PairDir::Backward,
        }
    }
}

impl SetExpr {
    /// Column `col` of relation `rel` as a set.
    pub fn column(rel: RelId, col: u8) -> Self {
        Self::Column { rel, col }
    }
    /// `a ∧ b`.
    pub fn and(a: SetExpr, b: SetExpr) -> Self {
        Self::And(Box::new(a), Box::new(b))
    }
    /// `a ∨ b`.
    pub fn or(a: SetExpr, b: SetExpr) -> Self {
        Self::Or(Box::new(a), Box::new(b))
    }
    /// `a ∧ ¬b`.
    pub fn and_not(a: SetExpr, b: SetExpr) -> Self {
        Self::AndNot(Box::new(a), Box::new(b))
    }
    /// `seed ∪ reach(seed)` along `rel`, column 0 to column 1, steps
    /// landing in `target`.
    pub fn reach(rel: RelId, seed: SetExpr, target: SetExpr) -> Self {
        Self::reach_dir(rel, ReachDir::Forward, seed, target)
    }
    /// `seed ∪ reach(seed)` along `rel` read backwards, column 1 to
    /// column 0, steps landing in `target`: the positions from which `rel`
    /// reaches `seed`.
    pub fn reach_back(rel: RelId, seed: SetExpr, target: SetExpr) -> Self {
        Self::reach_dir(rel, ReachDir::Backward, seed, target)
    }
    /// `seed ∪ reach(seed)` along `rel` in direction `dir`.
    pub fn reach_dir(rel: RelId, dir: ReachDir, seed: SetExpr, target: SetExpr) -> Self {
        Self::Reach {
            rel,
            dir,
            seed: Box::new(seed),
            target: Box::new(target),
        }
    }
}

/// A handle into a [`Cube`]. Copying it copies no rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct View {
    cube: u64,
    node: u32,
}

/// One logged edge operation of a [`Cube::stage`] batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EdgeOp {
    /// [`Cube::add_edge`].
    Add,
    /// [`Cube::retire_edge`].
    Retire,
}

/// A batch of edge operations [`Cube::stage`] has checked, placed at their
/// coordinates and not yet applied. Holds no borrow, so the caller may
/// advance the table between staging and [`Cube::commit`].
#[derive(Debug)]
pub struct StagedEdges {
    cube: u64,
    /// The cube's frame when the batch was staged: every coordinate in the
    /// batch was placed under it. [`Cube::commit`] refuses the batch if the
    /// cube has adopted another frame since.
    staged_under: Frame,
    /// The grown tile and the exact staged map: its width and its local →
    /// global table. [`Cube::commit`] compares the frame's map against all of
    /// it, not only its length: two maps of equal length can assign
    /// different ids to the same positions.
    grown: Option<Grown>,
    n: usize,
    ops: Vec<(RelId, EdgeOp, u32, u32)>,
}

/// How the layout grows with a batch.
#[derive(Debug)]
enum Grown {
    /// One tile takes a longer stored map.
    Tile(StagedMap),
    /// A standing table lets the ids below this stop take part
    /// ([`MapTable::extend_to`]).
    Stop(u32),
}

/// The map a batch was staged under for its grown tile.
#[derive(Debug)]
struct StagedMap {
    tile: TileId,
    width: Width,
    globals: Vec<u64>,
}

impl StagedMap {
    /// Whether `view` is exactly this map: same width, same ids at the same
    /// positions, same length.
    fn is(&self, view: TileMap<'_>) -> bool {
        view.width() == self.width && *view.ids() == *self.globals
    }
}

/// The closure of one relation's BASE lanes (not its log), with the
/// provenance that makes it usable as the starting point of
/// [`Cube::refresh_closure`] and [`Cube::stage_closure`]: the cube, the
/// relation, the base generation and the frame it was computed under. Only
/// [`Cube::base_closure`] makes one, so a caller cannot present arbitrary
/// rows, a closure of the effective edges, or a closure of an older base as
/// a base closure.
#[derive(Clone, Debug)]
pub struct BaseClosure {
    cube: u64,
    rel: RelId,
    generation: u64,
    frame: Frame,
    closure: (WideRows, WideStats),
}

impl BaseClosure {
    /// The closure rows.
    pub fn rows(&self) -> &WideRows {
        &self.closure.0
    }

    /// The rows and the work that computed them.
    pub fn as_pair(&self) -> &(WideRows, WideStats) {
        &self.closure
    }

    /// The relation it is the base closure of.
    pub fn rel(&self) -> RelId {
        self.rel
    }

    /// The base generation it was computed at ([`Cube::base_generation`]).
    pub fn generation(&self) -> u64 {
        self.generation
    }
}

impl StagedEdges {
    /// Operations in the batch.
    pub fn len(&self) -> usize {
        self.ops.len()
    }

    /// Whether the batch holds no operation.
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }
}

#[derive(Clone, Copy, Debug)]
enum Node {
    Scan(RelId),
    /// `col == global`. `value` is `global`'s coordinate under the cube's
    /// frame, `None` while no tile holds it (no row matches). The global id
    /// is kept so an extending rebase can place a value that was unmapped
    /// when the view was built: the view means "column equals this id", and
    /// keeps meaning it under every later frame.
    Bind {
        rel: RelId,
        col: u8,
        value: Option<u32>,
        global: u32,
    },
    /// The rows of a side whose column `col` is in stored set `set`: the
    /// restriction by a one-column relation, counted with multiplicity.
    Restrict {
        of: View,
        col: u8,
        set: SetId,
    },
    /// `left.lcol == right.rcol`.
    Join {
        left: View,
        lcol: u8,
        right: View,
        rcol: u8,
    },
}

/// A standing table's refusal for `tile`, in the words [`CubeRefusal`] has.
fn stand_refusal(e: StandRefusal, tile: TileId) -> CubeRefusal {
    match e {
        StandRefusal::Pages(_) | StandRefusal::PastReservation { .. } => {
            CubeRefusal::Domain(MapRefusal::TooMany)
        }
        StandRefusal::Shrinks { .. } => CubeRefusal::Renumbered(tile),
        StandRefusal::NoSuchTile(_) | StandRefusal::NotStanding => {
            CubeRefusal::Map(MapRead::NoSuchTile(tile))
        }
    }
}

/// Why a view was not built or a terminal did not run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CubeRefusal {
    /// A view from another cube.
    ForeignView,
    /// No relation with this id.
    UnknownRel(RelId),
    /// No stored set with this id.
    UnknownSet(SetId),
    /// A column other than 0 or 1.
    NoSuchColumn(u8),
    /// `bind` takes a scan; `join` takes scans or binds.
    NotASide,
    /// The terminal takes a join.
    NotAJoin,
    /// A bound on the join column (not a free column).
    BoundOnJoinColumn,
    /// [`Cube::restrict`] on a column the side already restricts. Store the
    /// intersection with [`Cube::add_set`] and restrict once.
    RestrictedTwice(u8),
    /// An id in a relation outside the shared map.
    Domain(MapRefusal),
    /// The map is not readable under the cube's frame.
    Map(MapRead),
    /// The computation refused.
    Native(NativeRefusal),
    /// [`Cube::closure`] holds one `u64` per row, so the map may have at most
    /// 64 positions; carries the map's size.
    ClosureWidth(usize),
    /// The fixpoint did not empty its delta within one round per position,
    /// which a correct semi-naive closure cannot do.
    FixpointBound,
    /// An id could not be placed in a tiled cube's tile list (not held by any
    /// tile, held by two, or a tile unreadable under the frame).
    Locate(LocateRefusal),
    /// The wide closure or refresh refused.
    Wide(WideRefusal),
    /// [`Cube::rebase`] was offered a frame under which this tile's map is not
    /// a pure extension of the one the cube was built on: some position would
    /// renumber, so every lane and logged edge would point at the wrong
    /// symbol. Carries the tile.
    Renumbered(TileId),
    /// The terminal reads one tile's map (`materialize_rows`) and the cube
    /// spans several; use [`Cube::closure_wide`] or read the lanes by
    /// coordinate.
    Tiled,
    /// A buffer the caller lent does not fit: `part` holds `have` elements
    /// and `need` are required. Nothing is grown.
    BufferSize {
        part: &'static str,
        need: usize,
        have: usize,
    },
    /// A count total ([`Cube::join_size`], [`Cube::self_join_size`]) does
    /// not fit in `i128`.
    SumOverflow,
    /// A [`StagedEdges`] batch staged by another cube.
    ForeignBatch,
    /// A batch staged under a frame the cube has since left ([`Cube::commit`]
    /// or [`Cube::rebase`] adopted another one): its coordinates were placed
    /// under a layout that is no longer the cube's.
    StaleBatch,
    /// [`Cube::commit`] was given a frame that does not read the staged map
    /// for the grown tile, or that changes the map of a tile the batch did
    /// not grow. Carries the tile.
    FrameMismatch(TileId),
    /// The reach over the relation's lent plane refused.
    Reach(ReachRefusal),
    /// A [`BaseClosure`] made by another cube.
    ForeignClosure,
    /// A [`BaseClosure`] of another relation.
    ClosureRelation {
        /// The relation asked for.
        expected: RelId,
        /// The relation the closure is of.
        found: RelId,
    },
    /// A [`BaseClosure`] of an older base: [`Cube::refold`] replaced the
    /// relation's base lanes after it was computed.
    /// The mutation would leave [`Cube::rel_space`]'s packed domain: the
    /// coordinate packs `generation · 2³² + log length`, injective only
    /// while both stay below 2³². Refused before anything changes.
    SpaceExhausted {
        /// The relation whose log length or base generation is at the
        /// boundary.
        rel: RelId,
    },
    StaleBase {
        /// The generation the closure was computed at.
        minted: u64,
        /// The relation's current base generation.
        current: u64,
    },
    /// A [`BaseClosure`] computed under a frame the cube has since left.
    ClosureFrame,
    /// [`Cube::materialize_rows`] over a side restricted on its free column
    /// ([`Cube::restrict`]): filtering the rows would read each row's free
    /// value as an address into the set, which ADMISSION B does not admit.
    /// Counts over the same view ([`Cube::join_size`], [`Cube::bag_count`])
    /// are answered.
    RestrictedMaterialize,
    /// No n-ary relation with this id.
    UnknownNary(nary::NaryId),
    /// An n-ary row with the wrong number of ids, or an arity outside
    /// `1 ..= 255`.
    Arity {
        /// The relation's arity.
        expected: usize,
        /// The row's length.
        found: usize,
    },
    /// A column order that is not a permutation of the relation's columns.
    NaryOrder,
    /// A prefix length outside `1 ..= arity`.
    NaryPrefix(usize),
    /// The Cartesian space of the relation's columns holds more than `2^64`
    /// cells, so a cell has no `u64` address.
    AddressOverflow,
    /// No row with this ordinal.
    NoSuchRow(usize),
    /// An n-ary column's axis is empty, names a tile twice, or names a tile
    /// that is not one of the cube's. Carries the column.
    NaryAxis(u8),
    /// A [`CartesianLaw`] computed for other radices than the relation has
    /// now (the cube's map grew, or the law is of another relation).
    StaleLaw,
    /// An n-ary relation of more rows than its `u32` row ordinals hold.
    NaryRows(usize),
}

/// Why an admitted view fold did not run
/// ([`Cube::bag_count_view_admitted`], D-COGFLOW-0): one variant per check,
/// in check order, mirroring `LaneRefusal`'s check-then-borrow discipline.
/// The no-evaluation guarantee holds for the ADMISSION refusals
/// ([`ViewFoldRefusal::ForeignView`], [`ViewFoldRefusal::Frame`],
/// [`ViewFoldRefusal::Space`], [`ViewFoldRefusal::Method`],
/// [`ViewFoldRefusal::Shape`]): they are all returned before any program
/// runs. [`ViewFoldRefusal::Cube`] can additionally report an error the
/// underlying terminal hits mid-evaluation (e.g. a tiled-join restriction
/// the count path discovers after the first side already ran), so a `Cube`
/// refusal may surface after [`CubeStats::programs`] has increased.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ViewFoldRefusal {
    /// The view names another cube.
    ForeignView,
    /// The caller-held frame is not current (DR reference validity,
    /// [`LaneBinding::check_positions_frame`]).
    Frame(LaneRefusal),
    /// A scanned relation's row order drifted since the caller composed:
    /// its current space is not the held one (`None` = the caller held no
    /// space for a relation the view scans).
    Space {
        rel: RelId,
        held: Option<CoordSpace>,
        current: CoordSpace,
    },
    /// The method reference is not lawfully bound (DT64 `BindStore::admit`).
    Method(Refusal),
    /// The admitted binding is not a bag count of the admitted shape.
    Shape(BoundRefusal),
    /// The cube itself refused (frame, evaluation).
    Cube(CubeRefusal),
    /// [`Cube::bag_count_view_prepared`]: the leaves, the lowered steps or
    /// the guard do not correspond to the view (refused before evaluation).
    Prepared(PreparedRefusal),
}

/// What the cube has done since it was built.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CubeStats {
    /// mask-risc programs run.
    pub programs: u64,
    /// Tuples built by [`Cube::materialize_rows`].
    pub rows_materialized: u64,
    /// Relations added by [`Cube::add_relation`].
    pub relations_added: u64,
    /// n-ary relations added by [`Cube::add_nary_relation`] and
    /// [`Cube::add_nary_relation_on`].
    pub nary_relations_added: u64,
    /// Presence operands copied for a body walk
    /// ([`OperandPlane::Answer`]): each is re-strided and transposed once per
    /// call. A lent plane is read in place and not counted.
    pub operands_prepared: u64,
    /// Words written preparing those operands (forward plus transposed).
    pub operand_words: u64,
    /// Relations read row by row to count one pair for a retired edge; see
    /// [`Cube::retire_edge`].
    pub pair_scans: u64,
}

/// What a join terminal writes besides its answer: one lane per side.
/// Reserved once by [`Cube::join_scratch`] and lent to any number of calls;
/// a call overwrites what it reads.
pub struct JoinScratch {
    /// One count per position and side.
    counts: Vec<i64>,
    /// One bit per position and side.
    masks: Vec<u64>,
}

impl JoinScratch {
    /// Both sides' count lanes over `n` positions and no masks.
    fn counts(n: usize) -> Self {
        Self {
            counts: vec![0; 2 * n],
            masks: Vec::new(),
        }
    }

    /// Both sides' masks over `n` positions and no counts.
    fn masks(n: usize) -> Self {
        Self {
            counts: Vec::new(),
            masks: vec![0; 2 * n.div_ceil(64)],
        }
    }

    /// Bytes a call may write here.
    pub fn bytes(&self) -> usize {
        std::mem::size_of_val(self.counts.as_slice()) + std::mem::size_of_val(self.masks.as_slice())
    }

    /// Both sides' lanes for `n` positions.
    fn sides<'a, T>(
        buf: &'a mut [T],
        part: &'static str,
        n: usize,
    ) -> Result<[&'a mut [T]; 2], CubeRefusal> {
        let have = buf.len();
        let both = buf.get_mut(..2 * n).ok_or(CubeRefusal::BufferSize {
            part,
            need: 2 * n,
            have,
        })?;
        let (a, b) = both.split_at_mut(n);
        Ok([a, b])
    }
}

/// Refuses an answer buffer that is not exactly `need` long.
fn check_out<T>(out: &[T], need: usize) -> Result<(), CubeRefusal> {
    if out.len() == need {
        Ok(())
    } else {
        Err(CubeRefusal::BufferSize {
            part: "out",
            need,
            have: out.len(),
        })
    }
}

/// `edge⁺` as one row mask per local position: bit `y` of row `x` is set
/// when `y` is reachable from `x` in one or more steps.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Closure {
    rows: Vec<u64>,
}

impl Closure {
    /// One word per local position of the cube's map.
    pub fn rows(&self) -> &[u64] {
        &self.rows
    }

    /// Whether local position `y` is reachable from `x`.
    pub fn contains(&self, x: u8, y: u8) -> bool {
        self.rows
            .get(usize::from(x))
            .is_some_and(|r| y < 64 && r >> y & 1 == 1)
    }
}

/// The work one [`Cube::closure`] did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClosureStats {
    /// Composition rounds, including the last, which found nothing new.
    pub rounds: u32,
    /// Rows of `edge` or'ed into a new frontier: one per bit of every delta
    /// composed. In semi-naive evaluation each closure pair enters a delta
    /// exactly once, so this equals `|edge⁺|`.
    pub rows_composed: u64,
}

/// One relation's lanes: both columns as local positions in the shared map.
struct Rel {
    n: usize,
    cols: [Vec<u32>; 2],
    live: Vec<u64>,
}

/// One side of a join, resolved from a view.
#[derive(Clone, Copy)]
struct Side {
    rel: RelId,
    /// `(free column, value)`; `Some(None)`: bound to an unmapped id.
    bound: Option<(u8, Option<u32>)>,
    /// Per column, the stored set its values must be in ([`Cube::restrict`]).
    only: [Option<SetId>; 2],
}

/// A side with the column it joins on.
type JoinSide = (Side, u8);

static NEXT_CUBE: AtomicU64 = AtomicU64::new(1);

/// The resident hypercube. See the module docs.
pub struct Cube {
    id: u64,
    frame: Frame,
    tile: TileId,
    /// Every tile the cube spans, in coordinate order: tile `i` owns wide
    /// coordinates `i * 256 .. (i + 1) * 256`. One entry for [`Cube::new`].
    tiles: Vec<TileId>,
    /// Built by [`Cube::new_tiled`]: lanes hold wide coordinates
    /// (`tile_ordinal * 256 + local`) instead of one tile's locals.
    tiled: bool,
    n: usize,
    rels: Vec<Rel>,
    /// One append-only delta log per relation, parallel to `rels`.
    logs: Vec<DeltaLog>,
    /// Per relation, how many times [`Cube::refold`] has folded a non-empty
    /// log into the base lanes, whether or not the lanes changed (an add then
    /// a retire of the same edge folds back to the same base and still
    /// counts: a still-valid closure is refused, never a stale one accepted).
    /// A [`BaseClosure`] records the value it was computed at. Parallel to
    /// `rels`.
    base_gen: Vec<u64>,
    /// Per relation, the base lanes folded with the relation's log, built on
    /// first read when the log is non-empty and dropped whenever the base or
    /// the log changes. A derived read: nothing persistent is written, and it
    /// is recomputed by folding. Parallel to `rels`.
    effective: Vec<OnceCell<Rel>>,
    /// Per relation, the presence of its effective pairs over the cube's
    /// coordinates, in both directions: the cross-reference, never rows. Built
    /// from [`Cube::lanes`] on first read under the cube's frame; an edge
    /// change writes its own bit ([`Cube::change`]), and a commit that grew
    /// the map or a rebase drops it with the frame it was built under. Lent through [`RelationSource`]. Parallel to `rels`.
    planes: Vec<OnceCell<PairPlane>>,
    /// Per relation, how often each effective pair occurs, as bit planes at
    /// the presence plane's addresses (a pair held twice counts 2 here and
    /// 1 bit in `planes`). Built from [`Cube::lanes`] on the first counted
    /// restricted read, then changed and dropped with `planes`. One tile
    /// only.
    counts: Vec<OnceCell<CountPlanes>>,
    /// Per relation, whether a retire read the rows since its plane was last
    /// read; see [`Cube::change`].
    rows_read: Vec<Cell<bool>>,
    nodes: Vec<Node>,
    /// One-column sets ([`Cube::add_set`]): one bit per local position of
    /// the shared map, placed under the cube's frame like a relation's lanes.
    /// A set may be shorter than the current map after a commit or rebase
    /// grew it; the missing words read as zero.
    sets: Vec<Vec<u64>>,
    /// n-ary relations ([`Cube::add_nary_relation`]): `k` coordinate lanes
    /// at one row ordinal, placed in the shared map like `rels`.
    naries: Vec<nary::NaryRel>,
    stats: Cell<CubeStats>,
}

impl Cube {
    /// Build the cube: every id of every relation looked up once in the
    /// tile's map, read under `frame`.
    pub fn new(
        table: &MapTable,
        frame: &Frame,
        tile: TileId,
        relations: &[&[(u32, u32)]],
    ) -> Result<Self, CubeRefusal> {
        let map = table.map(frame, tile).map_err(CubeRefusal::Map)?;
        let rels: Vec<Rel> = relations
            .iter()
            .map(|tuples| rel(tuples, map))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            id: NEXT_CUBE.fetch_add(1, Ordering::Relaxed),
            frame: frame.clone(),
            tile,
            tiles: vec![tile],
            tiled: false,
            n: map.len(),
            logs: vec![DeltaLog::new(); rels.len()],
            base_gen: vec![0; rels.len()],
            effective: empty_effective(rels.len()),
            planes: empty_planes(rels.len()),
            counts: empty_counts(rels.len()),
            rows_read: vec![Cell::new(false); rels.len()],
            rels,
            nodes: Vec::new(),
            sets: Vec::new(),
            naries: Vec::new(),
            stats: Cell::new(CubeStats::default()),
        })
    }

    /// Build a cube over several tiles. Every id is looked up once with
    /// [`MapTable::locate`]; its wide coordinate is `tile_ordinal * 256 +
    /// local`, where the ordinal is the tile's index in `tiles`. The 256-wide
    /// block is used whatever the tile's own width, so a DR64 tile simply
    /// occupies the first 64 positions of its block and coordinates stay
    /// stable if the tile later widens.
    ///
    /// `n` is `256 * tiles.len()`: those positions are reserved, and an
    /// unused one costs nothing in a wide row (an absent block reads as
    /// zero). An id held by no tile is refused as [`CubeRefusal::Locate`],
    /// so a selection that outgrows its tiles is a new frame with more
    /// tiles, never an in-place resize. A tiled cube is read by
    /// [`Cube::closure_wide`]; the single-tile terminals that decode a local
    /// through one map refuse it.
    pub fn new_tiled(
        table: &MapTable,
        frame: &Frame,
        tiles: &[TileId],
        relations: &[&[(u32, u32)]],
    ) -> Result<Self, CubeRefusal> {
        let stop = table.stop(frame).map_err(CubeRefusal::Map)?;
        if stop.is_some() {
            // The law places an id without reading the list, so the list is
            // checked here, once.
            let mut highest = None;
            for (i, &t) in tiles.iter().enumerate() {
                table.map(frame, t).map_err(CubeRefusal::Map)?;
                if highest >= Some(t) && tiles[..i].contains(&t) {
                    return Err(CubeRefusal::Locate(LocateRefusal::Ambiguous));
                }
                highest = highest.max(Some(t));
            }
        }
        let place = |id: u32| -> Result<u32, CubeRefusal> {
            let g = u64::from(id);
            let (ordinal, local) = match stop {
                Some(stop) => law_place(tiles, stop, g),
                None => table.locate(frame, tiles, g),
            }
            .map_err(CubeRefusal::Locate)?;
            Ok(ordinal * BLOCK_POSITIONS as u32 + u32::from(local))
        };
        let rels: Vec<Rel> = relations
            .iter()
            .map(|tuples| rel_with(tuples, &place))
            .collect::<Result<_, _>>()?;
        for &t in tiles {
            table.map(frame, t).map_err(CubeRefusal::Map)?;
        }
        Ok(Self {
            id: NEXT_CUBE.fetch_add(1, Ordering::Relaxed),
            frame: frame.clone(),
            tile: tiles.first().copied().unwrap_or(0),
            tiles: tiles.to_vec(),
            tiled: true,
            n: BLOCK_POSITIONS.saturating_mul(tiles.len()),
            logs: vec![DeltaLog::new(); rels.len()],
            base_gen: vec![0; rels.len()],
            effective: empty_effective(rels.len()),
            planes: empty_planes(rels.len()),
            counts: empty_counts(rels.len()),
            rows_read: vec![Cell::new(false); rels.len()],
            rels,
            nodes: Vec::new(),
            sets: Vec::new(),
            naries: Vec::new(),
            stats: Cell::new(CubeStats::default()),
        })
    }

    /// Add a relation under the cube's frame: a rule's output or a fixpoint
    /// delta. Each id of the new tuples is looked up once in the shared map;
    /// relations already in the cube are not touched. Its ids must be in the
    /// map, so a derived relation over the base relations' ids always fits.
    pub fn add_relation(
        &mut self,
        table: &MapTable,
        tuples: &[(u32, u32)],
    ) -> Result<RelId, CubeRefusal> {
        if self.tiled {
            return Err(CubeRefusal::Tiled);
        }
        let map = self.map(table)?;
        let r = rel(tuples, map)?;
        self.rels.push(r);
        self.logs.push(DeltaLog::new());
        self.base_gen.push(0);
        self.effective.push(OnceCell::new());
        self.planes.push(OnceCell::new());
        self.rows_read.push(Cell::new(false));
        self.counts.push(OnceCell::new());
        let mut s = self.stats.get();
        s.relations_added += 1;
        self.stats.set(s);
        Ok((self.rels.len() - 1) as RelId)
    }

    /// Store a one-column set under the cube's frame (D-XLOG-W5-B, decision
    /// D1). Each id is looked up once in the shared map, as for a relation,
    /// and becomes one bit of a position mask. Its ids must be in the map. On
    /// a tiled cube each id is placed at its wide coordinate, as
    /// [`Cube::new_tiled`] places relation ids (D-XLOG-W5-D), and an id no
    /// tile holds is refused as [`CubeRefusal::Locate`].
    pub fn add_set(&mut self, table: &MapTable, ids: &[u32]) -> Result<SetId, CubeRefusal> {
        let mut mask = vec![0u64; self.n.div_ceil(64)];
        for &id in ids {
            let l = self.coord(table, id)? as usize;
            mask[l / 64] |= 1 << (l % 64);
        }
        self.sets.push(mask);
        Ok((self.sets.len() - 1) as SetId)
    }

    /// Words per row of the cube's planes: every reserved position of its
    /// tiles.
    fn plane_words(&self) -> usize {
        self.tiles.len() * (BLOCK_POSITIONS / 64)
    }

    /// What [`Cube::eval_into`] needs for `e`: arena words and hop entries.
    fn set_need(&self, e: &SetExpr) -> (usize, usize) {
        let pair = |a: &SetExpr, b: &SetExpr| {
            let ((aw, ah), (bw, bh)) = (self.set_need(a), self.set_need(b));
            (aw.max(bw), ah.max(bh))
        };
        match e {
            SetExpr::Set(_) | SetExpr::Column { .. } => (0, 0),
            SetExpr::And(a, b) | SetExpr::Or(a, b) | SetExpr::AndNot(a, b) => {
                let (words, hops) = pair(a, b);
                (2 * self.n.div_ceil(64) + words, hops)
            }
            SetExpr::Reach { seed, target, .. } => {
                let (words, hops) = pair(seed, target);
                let w = self.plane_words();
                (5 * w + words, hops.max(64 * w))
            }
        }
    }

    /// The mask of `e`, over one bit per position. A leaf is a stored set or
    /// a relation column.
    fn eval(&self, e: &SetExpr) -> Result<Vec<u64>, CubeRefusal> {
        let (words, hops) = self.set_need(e);
        let mut out = vec![0u64; self.n.div_ceil(64)];
        self.eval_into(e, &mut out, &mut vec![0; words], &mut vec![0; hops])?;
        Ok(out)
    }

    /// [`Cube::eval`] into `out` (one bit per position), with the
    /// intermediate masks in `arena` and the reach's hop table in `hop`, both
    /// at least as long as [`Cube::set_need`] says. Every buffer is
    /// overwritten before it is read.
    fn eval_into(
        &self,
        e: &SetExpr,
        out: &mut [u64],
        arena: &mut [u64],
        hop: &mut [u16],
    ) -> Result<(), CubeRefusal> {
        let words = out.len();
        match e {
            SetExpr::Set(id) => {
                let set = self
                    .sets
                    .get(*id as usize)
                    .ok_or(CubeRefusal::UnknownSet(*id))?;
                out[..set.len()].copy_from_slice(set);
                out[set.len()..].fill(0);
            }
            SetExpr::Column { rel, col } => {
                check_col(*col)?;
                let side = Side {
                    rel: *rel,
                    bound: None,
                    only: [None; 2],
                };
                self.program_reached_into(side, *col, out)?;
            }
            SetExpr::And(a, b) | SetExpr::Or(a, b) | SetExpr::AndNot(a, b) => {
                let (x, rest) = arena.split_at_mut(words);
                let (y, rest) = rest.split_at_mut(words);
                self.eval_into(a, x, rest, hop)?;
                self.eval_into(b, y, rest, hop)?;
                match e {
                    SetExpr::And(..) => mask_and(x, y, out),
                    SetExpr::AndNot(..) => mask_andnot(x, y, out),
                    _ => {
                        out.copy_from_slice(x);
                        mask_or_assign(out, y);
                    }
                }
            }
            SetExpr::Reach {
                rel,
                dir,
                seed,
                target,
            } => {
                let w = self.plane_words();
                let (own, rest) = arena.split_at_mut(5 * w);
                let (from, own) = own.split_at_mut(w);
                let (into, own) = own.split_at_mut(w);
                self.eval_into(seed, &mut from[..words], rest, hop)?;
                self.eval_into(target, &mut into[..words], rest, hop)?;
                from[words..].fill(0);
                into[words..].fill(0);
                self.reach_into(*rel, *dir, from, into, own, &mut hop[..64 * w])?;
                out.copy_from_slice(&own[..words]);
            }
        }
        Ok(())
    }

    /// The positions of a set expression: a read terminal, like
    /// [`Cube::support`]. The frame is re-checked. The mask is an answer to
    /// download, never an input: a later terminal is handed the expression
    /// again, not this mask, so no computed mask crosses a terminal. On a
    /// tiled cube the mask is indexed by wide coordinate.
    pub fn set_mask(&self, table: &MapTable, e: &SetExpr) -> Result<Vec<u64>, CubeRefusal> {
        self.check_frame(table)?;
        self.eval(e)
    }

    /// The positions reachable from `seed` along relation `rel`, every step
    /// landing in `target`, seeds included: `seed ∪ reach(seed)` (D-XLOG-W5-B,
    /// decision D3). Semi-naive over position masks: `next` is the or of the
    /// edge rows of the delta's positions, `delta' = (next ∧ target) andnot
    /// full`, `full |= delta'`, until a delta is empty. `seed` and `target`
    /// are evaluated here, from stored sets, so no computed mask crosses a
    /// terminal. The frame is re-checked; a delta still non-empty after one
    /// round per position is [`CubeRefusal::FixpointBound`], as in
    /// [`Cube::closure`]. One-column heads only; n-ary recursion is not here.
    /// A tiled cube's lanes, sets and answer are all in wide coordinates, so
    /// the same loop runs over `256 * tiles` positions (D-XLOG-W5-D).
    pub fn reach(
        &self,
        table: &MapTable,
        rel: RelId,
        seed: &SetExpr,
        target: &SetExpr,
    ) -> Result<(Vec<u64>, ClosureStats), CubeRefusal> {
        self.log(rel)?;
        self.check_frame(table)?;
        // The plane spans every reserved position, so the cube's masks are
        // widened to it and the answer narrowed back.
        let (words, w) = (self.n.div_ceil(64), self.plane_words());
        let mut seed = self.eval(seed)?;
        let mut target = self.eval(target)?;
        seed.resize(w, 0);
        target.resize(w, 0);
        let mut buf = vec![0u64; 3 * w];
        let mut hop = vec![0u16; 64 * w];
        let stats = self.reach_into(rel, ReachDir::Forward, &seed, &target, &mut buf, &mut hop)?;
        buf.truncate(words);
        Ok((buf, stats))
    }

    /// The semi-naive loop of [`Cube::reach`] over evaluated masks of
    /// [`Cube::plane_words`] words, stepping along `rel` in `dir`. The answer
    /// is the first third of `buf`; the rest is the loop's scratch.
    fn reach_into(
        &self,
        rel: RelId,
        dir: ReachDir,
        seed: &[u64],
        target: &[u64],
        buf: &mut [u64],
        hop: &mut [u16],
    ) -> Result<ClosureStats, CubeRefusal> {
        // The relation's rows are the cube's own plane, lent; nothing is
        // rebuilt per call.
        self.plane(rel)?;
        let (reached, scratch) = buf.split_at_mut(self.plane_words());
        let done = relation_reach(
            self,
            rel,
            &self.frame,
            dir.pair(),
            seed,
            Some(target),
            &mut ReachBuf {
                reached,
                hop,
                scratch,
            },
        )
        .map_err(CubeRefusal::Reach)?;
        Ok(ClosureStats {
            rounds: done.rounds,
            rows_composed: done.rows_read,
        })
    }

    pub fn stats(&self) -> CubeStats {
        self.stats.get()
    }

    fn push(&mut self, node: Node) -> View {
        self.nodes.push(node);
        View {
            cube: self.id,
            node: (self.nodes.len() - 1) as u32,
        }
    }

    fn node(&self, v: View) -> Result<Node, CubeRefusal> {
        if v.cube != self.id {
            return Err(CubeRefusal::ForeignView);
        }
        Ok(self.nodes[v.node as usize])
    }

    /// Every row of a relation.
    pub fn scan(&mut self, rel: RelId) -> Result<View, CubeRefusal> {
        if rel as usize >= self.rels.len() {
            return Err(CubeRefusal::UnknownRel(rel));
        }
        Ok(self.push(Node::Scan(rel)))
    }

    /// The rows of a scan whose column `col` holds `value`. One map lookup
    /// for `value`, under the cube's frame.
    pub fn bind(
        &mut self,
        table: &MapTable,
        scan: View,
        col: u8,
        value: u32,
    ) -> Result<View, CubeRefusal> {
        let Node::Scan(rel) = self.node(scan)? else {
            return Err(CubeRefusal::NotASide);
        };
        check_col(col)?;
        // A value no tile holds binds to nothing; any other refusal is real.
        let global = value;
        let value = match self.coord(table, value) {
            Ok(c) => Some(c),
            Err(CubeRefusal::Domain(_) | CubeRefusal::Locate(LocateRefusal::Unmapped)) => None,
            Err(e) => return Err(e),
        };
        Ok(self.push(Node::Bind {
            rel,
            col,
            value,
            global,
        }))
    }

    /// The rows of `side` whose column `col` holds a member of stored set
    /// `set` (EXO-327): the restriction by a one-column relation. `side` is a
    /// scan, a bind, or an earlier restriction on the other column. Either
    /// column may be restricted, the join column included.
    ///
    /// Unlike a body's [`Restrict`] (which answers distinct witnesses), this
    /// keeps multiplicity: a pair held twice is counted twice by
    /// [`Cube::bag_count`] and [`Cube::join_size`], as `count(*)` counts it.
    ///
    /// Execution stays co-addressed (ADMISSION B): no lane value is used as a
    /// read address. On the join column the side's counts are masked at their
    /// own coordinate `p`. On the free column the counts are folded over the
    /// relation's resident multiplicities at the law address `x · n + y`
    /// against the set at the loop's own coordinate:
    /// `c(p) = [p ∈ S_join] · Σ_f M(p, f) · [f ∈ S_free]`. A free-column
    /// restriction therefore needs a single-tile cube and is
    /// [`CubeRefusal::Tiled`] on a tiled one. Only a stored set may restrict,
    /// never a set expression. [`Cube::materialize_rows`] over a free-column
    /// restriction is [`CubeRefusal::RestrictedMaterialize`]: building those
    /// rows would read a row's value as an address into the set.
    ///
    /// Composing a restriction runs nothing. A column restricted twice is
    /// [`CubeRefusal::RestrictedTwice`]; store the intersection instead.
    pub fn restrict(&mut self, side: View, col: u8, set: SetId) -> Result<View, CubeRefusal> {
        check_col(col)?;
        if set as usize >= self.sets.len() {
            return Err(CubeRefusal::UnknownSet(set));
        }
        let resolved = self.side_of(side)?;
        if resolved.only[col as usize].is_some() {
            return Err(CubeRefusal::RestrictedTwice(col));
        }
        Ok(self.push(Node::Restrict { of: side, col, set }))
    }

    /// `left.lcol == right.rcol`, where each side is a scan, a bind, or a
    /// restriction of either.
    pub fn join(
        &mut self,
        left: View,
        lcol: u8,
        right: View,
        rcol: u8,
    ) -> Result<View, CubeRefusal> {
        check_col(lcol)?;
        check_col(rcol)?;
        self.side(left, lcol)?;
        self.side(right, rcol)?;
        Ok(self.push(Node::Join {
            left,
            lcol,
            right,
            rcol,
        }))
    }

    fn side(&self, v: View, join_col: u8) -> Result<Side, CubeRefusal> {
        let side = self.side_of(v)?;
        match side.bound {
            Some((col, _)) if col == join_col => Err(CubeRefusal::BoundOnJoinColumn),
            _ => Ok(side),
        }
    }

    /// A view resolved as a side, before the join column is known.
    fn side_of(&self, v: View) -> Result<Side, CubeRefusal> {
        match self.node(v)? {
            Node::Scan(rel) => Ok(Side {
                rel,
                bound: None,
                only: [None; 2],
            }),
            Node::Bind {
                rel, col, value, ..
            } => Ok(Side {
                rel,
                bound: Some((col, value)),
                only: [None; 2],
            }),
            Node::Restrict { of, col, set } => {
                let mut side = self.side_of(of)?;
                side.only[col as usize] = Some(set);
                Ok(side)
            }
            Node::Join { .. } => Err(CubeRefusal::NotASide),
        }
    }

    fn sides(&self, v: View) -> Result<(JoinSide, JoinSide), CubeRefusal> {
        let Node::Join {
            left,
            lcol,
            right,
            rcol,
        } = self.node(v)?
        else {
            return Err(CubeRefusal::NotAJoin);
        };
        Ok((
            (self.side(left, lcol)?, lcol),
            (self.side(right, rcol)?, rcol),
        ))
    }

    fn map<'t>(&self, table: &'t MapTable) -> Result<TileMap<'t>, CubeRefusal> {
        table.map(&self.frame, self.tile).map_err(CubeRefusal::Map)
    }

    /// Re-checks the cube's frame against every tile it spans. For a
    /// single-tile cube this is exactly [`Cube::map`]'s check.
    fn check_frame(&self, table: &MapTable) -> Result<(), CubeRefusal> {
        if !self.tiled {
            return self.map(table).map(|_| ());
        }
        for &t in &self.tiles {
            table.map(&self.frame, t).map_err(CubeRefusal::Map)?;
        }
        Ok(())
    }

    /// A global id's coordinate in this cube: the local position for a
    /// single-tile cube, the wide coordinate for a tiled one. Counts one map
    /// lookup per tile read.
    fn coord(&self, table: &MapTable, id: u32) -> Result<u32, CubeRefusal> {
        if self.tiled {
            let g = u64::from(id);
            let (ordinal, local) = match table.stop(&self.frame).map_err(CubeRefusal::Map)? {
                Some(stop) => law_place(&self.tiles, stop, g),
                None => table.locate(&self.frame, &self.tiles, g),
            }
            .map_err(CubeRefusal::Locate)?;
            return Ok(ordinal * BLOCK_POSITIONS as u32 + u32::from(local));
        }
        let l = self
            .map(table)?
            .local(u64::from(id))
            .map_err(CubeRefusal::Domain)?;
        Ok(u32::from(l))
    }

    /// Every tile the cube spans, read under `frame`, in coordinate order.
    fn views_under<'t>(
        &self,
        table: &'t MapTable,
        frame: &Frame,
    ) -> Result<Vec<TileMap<'t>>, CubeRefusal> {
        self.tiles
            .iter()
            .map(|&t| table.map(frame, t).map_err(CubeRefusal::Map))
            .collect()
    }

    /// [`Cube::coord`] over explicit tile views (in `self.tiles` order)
    /// instead of the table under the cube's frame: the same placement and
    /// the same refusals, so a staged layout places ids exactly as the
    /// committed one will.
    fn coord_in(&self, views: &[TileMap<'_>], id: u32) -> Result<u32, CubeRefusal> {
        let g = u64::from(id);
        if self.tiled {
            if views.first().is_some_and(TileMap::is_law) {
                // `new_tiled` refused a tile listed twice.
                let place = || {
                    let at = law_ordinal(&self.tiles, g)?;
                    let local = views.get(at as usize)?.local(g).ok()?;
                    Some(at * BLOCK_POSITIONS as u32 + u32::from(local))
                };
                return place().ok_or(CubeRefusal::Locate(LocateRefusal::Unmapped));
            }
            let mut found = None;
            for (ordinal, v) in views.iter().enumerate() {
                if let Ok(local) = v.local(g) {
                    if found.is_some() {
                        return Err(CubeRefusal::Locate(LocateRefusal::Ambiguous));
                    }
                    let ordinal = u32::try_from(ordinal)
                        .map_err(|_| CubeRefusal::Locate(LocateRefusal::Ambiguous))?;
                    found = Some(ordinal * BLOCK_POSITIONS as u32 + u32::from(local));
                }
            }
            return found.ok_or(CubeRefusal::Locate(LocateRefusal::Unmapped));
        }
        let view = views
            .first()
            .ok_or(CubeRefusal::Map(MapRead::NoSuchTile(self.tile)))?;
        view.local(g).map(u32::from).map_err(CubeRefusal::Domain)
    }

    /// The binds that were unmapped and are placed under `views`: `(node,
    /// coordinate)`. A bind that was mapped keeps its coordinate, because a
    /// layout is only adopted when it extends the old one (no renumbering).
    fn rebind(&self, views: &[TileMap<'_>]) -> Result<Vec<(usize, u32)>, CubeRefusal> {
        let mut out = Vec::new();
        for (i, node) in self.nodes.iter().enumerate() {
            if let Node::Bind {
                value: None,
                global,
                ..
            } = *node
            {
                match self.coord_in(views, global) {
                    Ok(c) => out.push((i, c)),
                    Err(CubeRefusal::Domain(_) | CubeRefusal::Locate(LocateRefusal::Unmapped)) => {}
                    Err(e) => return Err(e),
                }
            }
        }
        Ok(out)
    }

    fn apply_rebind(&mut self, rebind: &[(usize, u32)]) {
        for &(i, c) in rebind {
            if let Some(Node::Bind { value, .. }) = self.nodes.get_mut(i) {
                *value = Some(c);
            }
        }
    }

    /// The lanes every read goes through: relation `rel`'s base folded with
    /// its delta log ("sparse write, merge on read"). With an empty log these
    /// are the base lanes themselves, no copy. Otherwise they are the cached
    /// fold, built on first use. A read never modifies the base or the log;
    /// only [`Cube::refold`] replaces the base.
    fn lanes(&self, rel: RelId) -> Result<&Rel, CubeRefusal> {
        let i = rel as usize;
        let base = self.rels.get(i).ok_or(CubeRefusal::UnknownRel(rel))?;
        let log = self.log(rel)?;
        if log.is_empty() {
            return Ok(base);
        }
        let cell = self.effective.get(i).ok_or(CubeRefusal::UnknownRel(rel))?;
        Ok(cell.get_or_init(|| {
            let (src, dst) = wide::refold(&base.cols[0], &base.cols[1], log);
            Rel {
                n: src.len(),
                live: all_live(src.len()),
                cols: [src, dst],
            }
        }))
    }

    /// Relation `rel`'s pair plane: one bit per effective pair, both
    /// directions, over `256 * tiles` coordinates per axis. Built once per
    /// state of the relation; see the `planes` field.
    pub(crate) fn plane(&self, rel: RelId) -> Result<&PairPlane, CubeRefusal> {
        let cell = self
            .planes
            .get(rel as usize)
            .ok_or(CubeRefusal::UnknownRel(rel))?;
        if let Some(read) = self.rows_read.get(rel as usize) {
            read.set(false);
        }
        // A changed relation keeps its plane current in place, so its lanes
        // are not folded to read one that exists.
        if let Some(plane) = cell.get() {
            return Ok(plane);
        }
        let lanes = self.lanes(rel)?;
        Ok(cell.get_or_init(|| {
            let axis = Axis::new(Width::W256, self.tiles.len() as u32);
            let mut plane = PairPlane::new(&self.frame, axis, axis);
            for (&x, &y) in lanes.cols[0].iter().zip(&lanes.cols[1]) {
                // Lanes hold coordinates placed under this frame, all below
                // `256 * tiles`; a refusal here would be a cube bug.
                let placed = plane.insert(x as usize, y as usize);
                debug_assert!(placed.is_ok(), "lane coordinate past the cube's axis");
            }
            plane
        }))
    }

    fn run(&self, side: Side, query: &Query, out: Out<'_>) -> Result<(), CubeRefusal> {
        let r = self.lanes(side.rel)?;
        let lanes = [LaneRef::U32(&r.cols[0]), LaneRef::U32(&r.cols[1])];
        let mut s = self.stats.get();
        s.programs += 1;
        self.stats.set(s);
        run_lanes(r.n, &r.live, &lanes, query, out).map_err(CubeRefusal::Native)
    }

    /// A side's restricting sets by column, lent in place.
    fn only_masks(&self, side: Side) -> Result<[Option<&[u64]>; 2], CubeRefusal> {
        let mut out = [None, None];
        for (c, only) in side.only.iter().enumerate() {
            if let Some(id) = only {
                let set = self
                    .sets
                    .get(*id as usize)
                    .ok_or(CubeRefusal::UnknownSet(*id))?;
                out[c] = Some(set.as_slice());
            }
        }
        Ok(out)
    }

    /// The filter of a side's own rows, or `None` when it is bound to an
    /// unmapped id and no row can match (nothing runs). A restriction is not a
    /// row filter: it is applied over coordinates (`restricted_degrees`).
    fn filter(side: Side) -> Option<Filter> {
        match side.bound {
            None => Some(Filter::plane(Mask(0))),
            Some((_, None)) => None,
            Some((col, Some(v))) => Some(Filter::cmp(Col(u16::from(col)), Cmp::EqU32(v))),
        }
    }

    /// The join coordinates a side reaches, into `out`, one bit per position.
    ///
    /// Unrestricted on its free column: one `ScatterOrU32` program, masked by
    /// the join column's set. Restricted there it is a semijoin of the pair
    /// plane with the set: the OR of the rows at the free positions in the
    /// set. Only presence is asked, so no multiplicity is counted, and the
    /// set is read at the loop's own coordinate.
    fn reached_into(&self, side: Side, join_col: u8, out: &mut [u64]) -> Result<(), CubeRefusal> {
        let free = 1 - usize::from(join_col);
        let masks = self.only_masks(side)?;
        if let Some(s_free) = masks[free] {
            out.fill(0);
            let plane = self.plane(side.rel)?;
            let dir = if free == 0 {
                PairDir::Forward
            } else {
                PairDir::Backward
            };
            let rows = plane
                .rows(&self.frame, dir)
                .map_err(|_| CubeRefusal::ForeignView)?;
            let (w, words) = (plane.words_per_row(dir), out.len());
            let mut take = |f: usize| mask_or_assign(out, &rows[f * w..f * w + words]);
            match side.bound {
                Some((_, None)) => {}
                Some((_, Some(v))) => {
                    if has_bit(s_free, v as usize) {
                        take(v as usize);
                    }
                }
                None => {
                    for (wi, &word) in s_free.iter().enumerate() {
                        let mut bits = word;
                        while bits != 0 {
                            take(wi * 64 + bits.trailing_zeros() as usize);
                            bits &= bits - 1;
                        }
                    }
                }
            }
        } else {
            self.program_reached_into(side, join_col, out)?;
        }
        if let Some(m) = masks[usize::from(join_col)] {
            // A set stored before the map grew is shorter: the rest is empty.
            for (i, o) in out.iter_mut().enumerate() {
                *o &= m.get(i).copied().unwrap_or(0);
            }
        }
        Ok(())
    }

    /// The join coordinates of a side's own rows: one `ScatterOrU32` program.
    fn program_reached_into(
        &self,
        side: Side,
        join_col: u8,
        out: &mut [u64],
    ) -> Result<(), CubeRefusal> {
        out.fill(0);
        // An empty domain has nothing to reach; mask-risc refuses an empty sink.
        if self.n == 0 {
            return Ok(());
        }
        // A changed relation has no lanes until they are folded again; its
        // plane is current, and holds the same positions.
        if !self.log(side.rel)?.is_empty() {
            return self.plane_reached_into(side, join_col, out);
        }
        if let Some(filter) = Self::filter(side) {
            let q = Query {
                filter,
                agg: Agg::ScatterOrU32 {
                    fk: Col(u16::from(join_col)),
                    out_rows: self.n as u32,
                },
            };
            self.run(side, &q, Out::Mask(out))?;
        }
        Ok(())
    }

    /// [`Cube::program_reached_into`] read off the pair plane: the rows that
    /// hold a bit, or the bound value's own row.
    fn plane_reached_into(
        &self,
        side: Side,
        join_col: u8,
        out: &mut [u64],
    ) -> Result<(), CubeRefusal> {
        let plane = self.plane(side.rel)?;
        let (at_join, at_free) = directions(join_col);
        let rows = |dir| {
            plane
                .rows(&self.frame, dir)
                .map_err(|_| CubeRefusal::ForeignView)
        };
        match side.bound {
            Some((_, None)) => {}
            Some((_, Some(v))) => {
                let (w, words) = (plane.words_per_row(at_free), out.len());
                out.copy_from_slice(&rows(at_free)?[v as usize * w..][..words]);
            }
            None => {
                let w = plane.words_per_row(at_join);
                for (p, row) in rows(at_join)?.chunks_exact(w).take(self.n).enumerate() {
                    out[p / 64] |= u64::from(mask_any(row)) << (p % 64);
                }
            }
        }
        Ok(())
    }

    /// Rows per join coordinate of one side.
    ///
    /// Unrestricted and with no pair held twice, the presence plane addresses
    /// every row, and the count at a coordinate is the popcount of its words;
    /// no program runs. Unrestricted with repeats: one `GroupReduce Count`
    /// program. Restricted, every read is addressed by a coordinate of the loop, never by a value read from a
    /// lane (ADMISSION B: execution stays co-addressed; no gather):
    /// - join column only: the program's counts, masked at their own
    ///   coordinate `p`;
    /// - free column: `c(p) = [p ∈ S_join] · Σ_f M(p, f) · [f ∈ S_free]`
    ///   over the relation's multiplicities `M`, kept as bit planes: an AND
    ///   and a popcount per plane, so a pair held twice counts twice.
    fn degrees_into(&self, side: Side, join_col: u8, out: &mut [i64]) -> Result<(), CubeRefusal> {
        let s_join = self.only_masks(side)?[join_col as usize];
        // Bound to an id that is not in the map: no row, and none is read.
        if matches!(side.bound, Some((_, None))) {
            out.fill(0);
            return Ok(());
        }
        let free = match self.free_mask(side, join_col)? {
            None if self.held_once(side.rel)? => Some(&EVERY[..]),
            free => free,
        };
        let Some(s_free) = free else {
            self.program_degrees_into(side, join_col, None, out)?;
            if let Some(m) = s_join {
                keep_at(m, out);
            }
            return Ok(());
        };
        self.restricted_degrees_into(side, join_col, s_join, s_free, out)
    }

    /// The free positions a side's counts are taken over, when they are read
    /// off the count planes: its set on the free column, or every position of
    /// a changed relation, which has no lanes until they are folded again
    /// while its planes are current. `None` leaves the count to the rows'
    /// program, as on a tiled cube, which holds no counts.
    fn free_mask(&self, side: Side, join_col: u8) -> Result<Option<&[u64]>, CubeRefusal> {
        let set = self.only_masks(side)?[1 - usize::from(join_col)];
        let changed = !self.tiled && !self.log(side.rel)?.is_empty();
        Ok(set.or(changed.then_some(&EVERY[..])))
    }

    /// Whether every row of `rel` is a pair of its own, so that its presence
    /// plane holds them all. Asked only of a relation without a log: a changed
    /// one is counted off the count planes ([`Cube::free_mask`]).
    fn held_once(&self, rel: RelId) -> Result<bool, CubeRefusal> {
        Ok(!self.tiled && self.plane(rel)?.len() == self.lanes(rel)?.n as u64)
    }

    /// The free-column form of [`Cube::degrees_into`].
    fn restricted_degrees_into(
        &self,
        side: Side,
        join_col: u8,
        s_join: Option<&[u64]>,
        s_free: &[u64],
        out: &mut [i64],
    ) -> Result<(), CubeRefusal> {
        if matches!(side.bound, Some((_, None))) {
            out.fill(0);
            return Ok(());
        }
        // Refuses a tiled cube before `out` is touched.
        let counts = self.counts(side.rel)?;
        let plane = self.plane(side.rel)?;
        out.fill(0);
        let rows = |dir| {
            plane
                .rows(&self.frame, dir)
                .map_err(|_| CubeRefusal::ForeignView)
        };
        let (at_join, at_free) = directions(join_col);
        match side.bound {
            Some((_, Some(v))) => {
                let v = v as usize;
                if has_bit(s_free, v) {
                    for (i, p) in counts.planes(rows(at_free)?, at_free).enumerate() {
                        add_row(out, p, i, v);
                    }
                }
            }
            _ => {
                let s_free = row_of(s_free);
                for (i, p) in counts.planes(rows(at_join)?, at_join).enumerate() {
                    add_masked(out, p, i, |_| s_free);
                }
            }
        }
        if let Some(m) = s_join {
            keep_at(m, out);
        }
        Ok(())
    }

    /// Relation `rel`'s multiplicities; see the `counts` field.
    fn counts(&self, rel: RelId) -> Result<&CountPlanes, CubeRefusal> {
        if self.tiled {
            return Err(CubeRefusal::Tiled);
        }
        let cell = self
            .counts
            .get(rel as usize)
            .ok_or(CubeRefusal::UnknownRel(rel))?;
        if let Some(counts) = cell.get() {
            return Ok(counts);
        }
        let lanes = self.lanes(rel)?;
        let plane = self.plane(rel)?;
        let distinct = plane
            .rows(&self.frame, PairDir::Forward)
            .map_err(|_| CubeRefusal::ForeignView)?;
        Ok(cell.get_or_init(|| {
            let distinct = distinct.iter().map(|w| u64::from(w.count_ones())).sum();
            let [xs, ys] = &lanes.cols;
            let pairs = xs.iter().copied().zip(ys.iter().copied());
            CountPlanes::count(pairs, distinct)
        }))
    }

    /// Rows per join coordinate of a side's own rows: one `GroupReduce
    /// Count` program, with an optional row guard conjoined into it. The
    /// guard removes whole rows before they are counted, so a surviving
    /// duplicate row still counts once per row.
    fn program_degrees_into(
        &self,
        side: Side,
        join_col: u8,
        guard: Option<&Filter>,
        out: &mut [i64],
    ) -> Result<(), CubeRefusal> {
        out.fill(0);
        // An empty domain has nothing to count; mask-risc refuses an empty sink.
        if self.n == 0 {
            return Ok(());
        }
        if let Some(own) = Self::filter(side) {
            let filter = match guard {
                None => own,
                Some(g) => Filter::and([own, g.clone()]),
            };
            let q = Query {
                filter,
                agg: Agg::GroupReduce {
                    key: GroupAddr::Local(Col(u16::from(join_col))),
                    agg: GroupAgg::Count,
                },
            };
            self.run(side, &q, Out::I64(out))?;
        }
        Ok(())
    }

    /// The join values with a partner on both sides: one bit per local
    /// position of the shared map.
    pub fn support(&self, table: &MapTable, join: View) -> Result<Vec<u64>, CubeRefusal> {
        let mut out = vec![0u64; self.n.div_ceil(64)];
        self.support_into(table, join, &mut JoinScratch::masks(self.n), &mut out)?;
        Ok(out)
    }

    /// The buffers the join terminals write over this cube.
    pub fn join_scratch(&self) -> JoinScratch {
        JoinScratch {
            masks: JoinScratch::masks(self.n).masks,
            ..JoinScratch::counts(self.n)
        }
    }

    /// [`Cube::support`] into `out`, one bit per position. Allocates nothing
    /// once the lanes and planes it reads exist.
    ///
    /// # Errors
    ///
    /// As [`Cube::support`]; [`CubeRefusal::BufferSize`] when `scratch` is of
    /// a smaller cube or `out` is not exactly this cube's length.
    pub fn support_into(
        &self,
        table: &MapTable,
        join: View,
        scratch: &mut JoinScratch,
        out: &mut [u64],
    ) -> Result<(), CubeRefusal> {
        let ((l, lc), (r, rc)) = self.sides(join)?;
        self.check_frame(table)?;
        let words = self.n.div_ceil(64);
        check_out(out, words)?;
        let [a, b] = JoinScratch::sides(&mut scratch.masks, "masks", words)?;
        self.reached_into(l, lc, a)?;
        self.reached_into(r, rc, b)?;
        mask_and(a, b, out);
        Ok(())
    }

    /// Derivations per join value: one per pair of matching rows, as XLOG's
    /// `count` counts body bindings. A count past `i64` is refused.
    pub fn bag_count(&self, table: &MapTable, join: View) -> Result<Vec<i64>, CubeRefusal> {
        let mut out = vec![0i64; self.n];
        self.bag_count_into(table, join, &mut JoinScratch::counts(self.n), &mut out)?;
        Ok(out)
    }

    /// [`Cube::bag_count`] into `out`, one count per position. Allocates
    /// nothing once the lanes it reads exist.
    ///
    /// # Errors
    ///
    /// As [`Cube::bag_count`]; [`CubeRefusal::BufferSize`] as
    /// [`Cube::support_into`].
    pub fn bag_count_into(
        &self,
        table: &MapTable,
        join: View,
        scratch: &mut JoinScratch,
        out: &mut [i64],
    ) -> Result<(), CubeRefusal> {
        let ((l, lc), (r, rc)) = self.sides(join)?;
        self.check_frame(table)?;
        check_out(out, self.n)?;
        let [a, b] = JoinScratch::sides(&mut scratch.counts, "counts", self.n)?;
        self.degrees_into(l, lc, a)?;
        self.degrees_into(r, rc, b)?;
        checked_binary_i64(I64Op::Mul, a, b, out)
            .map_err(|e| CubeRefusal::Native(NativeRefusal::Count(e)))
    }

    /// Rows per coordinate of column `col` of one side: how often each
    /// position of the shared map occurs there. `side` is a scan, or a bind
    /// on the other column. One `GroupReduce Count` program; no row is built.
    ///
    /// Every relation and both columns are counted over the SAME positions,
    /// so two count vectors of this cube line up position by position: their
    /// product is [`Cube::bag_count`] and its total is [`Cube::join_size`].
    /// A position is a coordinate under the cube's frame, not a value: the
    /// order of positions carries no meaning.
    pub fn column_counts(
        &self,
        table: &MapTable,
        side: View,
        col: u8,
    ) -> Result<Vec<i64>, CubeRefusal> {
        let mut out = vec![0i64; self.n];
        self.column_counts_into(table, side, col, &mut out)?;
        Ok(out)
    }

    /// [`Cube::column_counts`] into `out`, one count per position. Allocates
    /// nothing once the lanes it reads exist.
    ///
    /// # Errors
    ///
    /// As [`Cube::column_counts`]; [`CubeRefusal::BufferSize`] when `out` is
    /// not exactly one count per position.
    pub fn column_counts_into(
        &self,
        table: &MapTable,
        side: View,
        col: u8,
        out: &mut [i64],
    ) -> Result<(), CubeRefusal> {
        check_col(col)?;
        let side = self.side(side, col)?;
        self.check_frame(table)?;
        check_out(out, self.n)?;
        self.degrees_into(side, col, out)
    }

    /// Total derivations of a join: the sum of [`Cube::bag_count`] over every
    /// position, i.e. `Σ_p left(p) · right(p)` of the two sides' column
    /// counts. This is the number of tuples [`Cube::materialize_rows`] would
    /// build, obtained without building one.
    ///
    /// Each product and the total are taken in `i128`, checked, so a position
    /// whose product passes `i64` (which [`Cube::bag_count`] refuses) is still
    /// answered. A total past `i128` is [`CubeRefusal::SumOverflow`].
    pub fn join_size(&self, table: &MapTable, join: View) -> Result<i128, CubeRefusal> {
        self.join_size_with(table, join, &mut JoinScratch::counts(self.n))
    }

    /// [`Cube::join_size`] over the caller's buffers. Allocates nothing once
    /// the lanes it reads exist.
    ///
    /// # Errors
    ///
    /// As [`Cube::join_size`]; [`CubeRefusal::BufferSize`] when `scratch` is
    /// of a smaller cube.
    pub fn join_size_with(
        &self,
        table: &MapTable,
        join: View,
        scratch: &mut JoinScratch,
    ) -> Result<i128, CubeRefusal> {
        let ((l, lc), (r, rc)) = self.sides(join)?;
        self.check_frame(table)?;
        let [a, b] = JoinScratch::sides(&mut scratch.counts, "counts", self.n)?;
        self.degrees_into(l, lc, a)?;
        self.degrees_into(r, rc, b)?;
        dot_counts(a, b).ok_or(CubeRefusal::SumOverflow)
    }

    /// Relation `rel`'s row-order space, the same formula
    /// [`CubeLanes::space`] lends through DT64's lane socket
    /// (`(cube·rel, generation·Δlen)`; lend.rs delegates here). It moves with
    /// every logged edge and every refold, even when the cube's frame did
    /// not advance, and two cubes over one map table never share one.
    /// (Public so an owner-mediated driver — or a crate-internal witness —
    /// can hold the spaces it composed under; comparison is the
    /// admission's, the value is read-only.)
    pub fn rel_space(&self, rel: RelId) -> CoordSpace {
        let generation = self.base_generation(rel).unwrap_or(u64::MAX);
        let logged = self.delta_len(rel) as u64;
        CoordSpace {
            population: self
                .id
                .wrapping_mul(SPACE_PACK)
                .wrapping_add(u64::from(rel) + 1),
            coordinates: generation.wrapping_mul(SPACE_PACK).wrapping_add(logged),
        }
    }

    /// The relations a view reads, each once: its scan (or bind) leaves.
    fn scan_rels(&self, v: View, out: &mut Vec<RelId>) -> Result<(), CubeRefusal> {
        match self.node(v)? {
            Node::Scan(rel) | Node::Bind { rel, .. } => {
                if !out.contains(&rel) {
                    out.push(rel);
                }
            }
            Node::Restrict { of, .. } => self.scan_rels(of, out)?,
            Node::Join { left, right, .. } => {
                self.scan_rels(left, out)?;
                self.scan_rels(right, out)?;
            }
        }
        Ok(())
    }

    /// Fold a composed [`View`] under an admitted method
    /// (D-COGFLOW-0, `docs/research/d-cogflow0-view-admission-delta-v2.md`):
    /// the [`LaneBinding::check`] discipline generalized to a virtual
    /// composition — EVERY refusal (identity, currency, authority) before
    /// ANY evaluation, and nothing is materialized.
    ///
    /// The signature mirrors [`LaneBinding::borrow_all_at`]'s concern
    /// separation: `store` (DT: bound meaning), `frames` (DR: reference
    /// validity), `table` (owner: resident data), `under` (DR: the frame the
    /// caller composed the view under), `held_spaces` (DR: the row-order
    /// space the caller held for each scanned relation at composition time,
    /// as [`CubeLanes::space`] names it). Reference currency is therefore a
    /// comparison of held against current — drift a frame check alone
    /// cannot catch (a logged edge or a refold) refuses as
    /// [`ViewFoldRefusal::Space`].
    ///
    /// Method admission is DT64's, not the caller's word: `store.admit(r)`
    /// re-checks the store-issued [`MethodRef`] (class, signature revision,
    /// guard witness, binding digest, issuer — in that order) and the shape
    /// check runs on the `&MethodBinding` it returns, never on a
    /// caller-built binding.
    ///
    /// Authorization boundary (owner ruling): this function does not read
    /// EPI5 declarations; the declaration basis and authorization remain the
    /// caller's separate lawful obligations, exactly as `borrow_all_at`
    /// leaves authorization to its caller.
    // The arity IS the contract: every argument is one authority dimension
    // (DT store / DR frames / owner table / caller-held frame and spaces),
    // mirroring borrow_all_at; bundling them would hide the separation.
    #[allow(clippy::too_many_arguments)]
    pub fn bag_count_view_admitted(
        &self,
        store: &BindStore,
        frames: &FrameStore,
        r: &MethodRef,
        words: impl Fn(AlgebraRef) -> Option<Word>,
        table: &MapTable,
        view: View,
        under: &Frame,
        held_spaces: &[(RelId, CoordSpace)],
    ) -> Result<Vec<i64>, ViewFoldRefusal> {
        // 1. identity: the view names THIS cube.
        self.node(view).map_err(|_| ViewFoldRefusal::ForeignView)?;
        // 2. DR residency: the frame store is the one the resident table's
        //    data lives with — the lane-socket gate (D-LANESOCK,
        //    `source_owns`). A caller-chosen foreign store together with its
        //    OWN seal would pass the currency check below while proving
        //    nothing about this cube; refuse it first, exactly as
        //    `LaneBinding::check_bound` refuses a non-resident store.
        if !frames.same_store(table.frames()) {
            return Err(ViewFoldRefusal::Frame(LaneRefusal::Frame(
                FrameRefusal::ForeignFrame,
            )));
        }
        // 3. DR currency: the caller-held frame is still current — the
        //    borrow_all_at half, reused unchanged (#2179).
        LaneBinding::check_positions_frame(frames, under).map_err(ViewFoldRefusal::Frame)?;
        // 3b. DR currency, cube side: the cube's OWN seal must be current in
        //    the resident store as well — the `CubeLanes::current`
        //    discipline (caller frame AND cube frame), extended to the
        //    terminal, not a new one. Historical frames stay readable
        //    through `MapTable::map`; this gate only refuses to fold while
        //    the cube holds a seal the store has advanced past.
        frames
            .check(self.frame())
            .map_err(|e| ViewFoldRefusal::Frame(LaneRefusal::Frame(e)))?;
        // 4. XLOG currency: the cube's frame over every tile it spans.
        self.check_frame(table).map_err(ViewFoldRefusal::Cube)?;
        // 5. XLOG structural: every scanned relation is still in the space
        //    the caller held at composition time.
        let mut rels = Vec::new();
        self.scan_rels(view, &mut rels)
            .map_err(|_| ViewFoldRefusal::ForeignView)?;
        for rel in rels {
            let current = self.rel_space(rel);
            let held = held_spaces.iter().find(|(h, _)| *h == rel).map(|(_, s)| *s);
            if held != Some(current) {
                return Err(ViewFoldRefusal::Space { rel, held, current });
            }
        }
        // 6. DT admission, THEN the shape check on the admitted binding.
        let binding = store.admit(r).map_err(ViewFoldRefusal::Method)?;
        check_bag_count_shape(binding, words).map_err(ViewFoldRefusal::Shape)?;
        // 7. the existing terminal — same evaluation, no copy.
        self.bag_count(table, view).map_err(ViewFoldRefusal::Cube)
    }

    /// Total derivations of one side joined with itself on `col`: `Σ_p c(p)²`
    /// over [`Cube::column_counts`]. Equal to [`Cube::join_size`] of that
    /// self-join, from one count program instead of two. Taken in `i128`,
    /// checked, as in [`Cube::join_size`].
    pub fn self_join_size(
        &self,
        table: &MapTable,
        side: View,
        col: u8,
    ) -> Result<i128, CubeRefusal> {
        let c = self.column_counts(table, side, col)?;
        dot_counts(&c, &c).ok_or(CubeRefusal::SumOverflow)
    }

    /// The coordinate with the most rows in column `col` of one side, and that
    /// count. Equal counts go to the lower coordinate. `None` when the side
    /// has no row.
    ///
    /// The coordinate is a position under the cube's frame, not an id:
    /// decode it through the map to name the key.
    pub fn heaviest(
        &self,
        table: &MapTable,
        side: View,
        col: u8,
    ) -> Result<Option<(u32, i64)>, CubeRefusal> {
        let counts = self.column_counts(table, side, col)?;
        let mut best: Option<(u32, i64)> = None;
        for (at, &c) in counts.iter().enumerate() {
            if c > best.map_or(0, |(_, b)| b) {
                best = Some((at as u32, c));
            }
        }
        Ok(best)
    }

    /// `edge⁺` of relation `rel`, semi-naively: `delta' = (delta ∘ edge) andnot
    /// full`, `full |= delta'`, until a delta is empty. Rows come from the
    /// relation's lanes, which already hold local positions, so nothing is
    /// looked up; the difference is a mask word, not a host-side set.
    pub fn closure(
        &self,
        table: &MapTable,
        rel: RelId,
    ) -> Result<(Closure, ClosureStats), CubeRefusal> {
        let mut rows = vec![0u64; self.n.min(64)];
        let stats = self.closure_into(table, rel, &mut rows)?;
        Ok((Closure { rows }, stats))
    }

    /// [`Cube::closure`] into `full`, one row word per position. Allocates
    /// nothing once the lanes it reads exist: at most 64 positions, so the
    /// loop's three planes are on the stack. A refused call leaves `full`
    /// unread and unwritten, except [`CubeRefusal::FixpointBound`].
    ///
    /// # Errors
    ///
    /// As [`Cube::closure`]; [`CubeRefusal::BufferSize`] when `full` is not
    /// exactly one word per position.
    pub fn closure_into(
        &self,
        table: &MapTable,
        rel: RelId,
        full: &mut [u64],
    ) -> Result<ClosureStats, CubeRefusal> {
        self.log(rel)?;
        self.check_frame(table)?;
        if self.n > 64 {
            return Err(CubeRefusal::ClosureWidth(self.n));
        }
        check_out(full, self.n)?;
        let (mut edge, mut delta, mut next) = ([0u64; 64], [0u64; 64], [0u64; 64]);
        let edge = &mut edge[..self.n];
        let delta = &mut delta[..self.n];
        let next = &mut next[..self.n];
        let plane = self.plane(rel)?;
        let rows = plane
            .rows(&self.frame, PairDir::Forward)
            .map_err(|_| CubeRefusal::ForeignView)?;
        let w = plane.words_per_row(PairDir::Forward);
        for (e, row) in edge.iter_mut().zip(rows.chunks_exact(w)) {
            *e = row[0];
        }
        full.copy_from_slice(edge);
        delta.copy_from_slice(edge);
        let mut stats = ClosureStats::default();
        // A path visits each position once, so the delta is empty by round n+1.
        while mask_any(delta) {
            if stats.rounds as usize > self.n {
                return Err(CubeRefusal::FixpointBound);
            }
            stats.rounds += 1;
            for (x, &d) in delta.iter().enumerate() {
                let mut acc = 0u64;
                let mut bits = d;
                while bits != 0 {
                    acc |= edge[bits.trailing_zeros() as usize];
                    bits &= bits - 1;
                    stats.rows_composed += 1;
                }
                next[x] = acc;
            }
            mask_andnot(next, full, delta);
            mask_or_assign(full, delta);
        }
        Ok(stats)
    }

    /// `edge⁺` of relation `rel` over wide coordinates, with no limit on the
    /// number of positions beyond [`wide::MAX_POSITIONS`]. Rows keep block
    /// presence, so a position range nothing reaches costs nothing.
    ///
    /// The edges used are the relation's *effective* edges: its base lanes
    /// folded with the relation's delta log ([`Cube::add_edge`],
    /// [`Cube::retire_edge`]), read through the same accessor as every other
    /// read, so the narrow [`Cube::closure`] and the terminals agree with it.
    /// The base and the log are not changed by a read; replacing the base is
    /// the explicit [`Cube::refold`].
    pub fn closure_wide(
        &self,
        table: &MapTable,
        rel: RelId,
    ) -> Result<(WideRows, WideStats), CubeRefusal> {
        let r = self.lanes(rel)?;
        self.check_frame(table)?;
        let n = u32::try_from(self.n).unwrap_or(u32::MAX);
        wide::closure_wide(n, &r.cols[0], &r.cols[1]).map_err(CubeRefusal::Wide)
    }

    fn log(&self, rel: RelId) -> Result<&DeltaLog, CubeRefusal> {
        self.logs
            .get(rel as usize)
            .ok_or(CubeRefusal::UnknownRel(rel))
    }

    /// Logs an ADD of edge `src -> dst` (global ids) on relation `rel`. The
    /// ids are placed exactly as at build, so an id outside the cube's map is
    /// refused: a new symbol is a rebase to a new frame ([`Cube::rebase`]),
    /// never an in-place resize, because positions must not renumber under
    /// edges already stored. The base lanes are not touched. A pair plane and
    /// counts that are built are changed at the pair's own address; the lanes
    /// are merged with the log on read.
    pub fn add_edge(
        &mut self,
        table: &MapTable,
        rel: RelId,
        src: u32,
        dst: u32,
    ) -> Result<(), CubeRefusal> {
        let (s, d) = self.log_coords(table, rel, src, dst)?;
        if !log_has_room(self.log(rel)?.len(), 1) {
            return Err(CubeRefusal::SpaceExhausted { rel });
        }
        self.change(rel, EdgeOp::Add, s, d);
        Ok(())
    }

    /// Logs a RETIRE of edge `src -> dst` (global ids) on relation `rel`; see
    /// [`Cube::add_edge`] for the placement rule. Retiring an edge that is
    /// not present is a no-op when folded. A closure refresh recomputes every
    /// row that could reach the retired source, because a closure row cannot
    /// be patched for a deletion: the removed edge may or may not have been
    /// the only path to a target.
    pub fn retire_edge(
        &mut self,
        table: &MapTable,
        rel: RelId,
        src: u32,
        dst: u32,
    ) -> Result<(), CubeRefusal> {
        let (s, d) = self.log_coords(table, rel, src, dst)?;
        if !log_has_room(self.log(rel)?.len(), 1) {
            return Err(CubeRefusal::SpaceExhausted { rel });
        }
        self.change(rel, EdgeOp::Retire, s, d);
        Ok(())
    }

    /// Append `op` on `(x, y)` to relation `rel`'s log and bring what is
    /// built of the relation up to date with it: the pair's own bit in the
    /// presence plane and its own count, at its own address. The effective
    /// lanes are dropped, being ordered rows. What is not built stays
    /// unbuilt, except that retiring a present pair needs its count: the
    /// counts are then built, once, so a batch of retires reads the rows one
    /// time. A tiled cube holds no counts: a first retire reads the pair's
    /// rows, and a second one before the plane is read again drops the plane,
    /// which that read then builds, so a batch costs one build here too.
    fn change(&mut self, rel: RelId, op: EdgeOp, x: u32, y: u32) {
        let i = rel as usize;
        // How often the pair occurs now; asked only if the plane is built,
        // and before this operation joins the log.
        let before = self
            .planes
            .get(i)
            .and_then(OnceCell::get)
            .and_then(|plane| {
                let there = plane
                    .contains(&self.frame, x as usize, y as usize)
                    .unwrap_or(false);
                if !there {
                    return Some(0);
                }
                let counted = self.counts.get(i).and_then(OnceCell::get);
                match (counted, op) {
                    (Some(counts), _) => Some(counts.at(x, y)),
                    // An add needs to know only that the pair is there.
                    (None, EdgeOp::Add) => Some(1),
                    (None, EdgeOp::Retire) if !self.tiled => {
                        self.counts(rel).ok().map(|c| c.at(x, y))
                    }
                    (None, EdgeOp::Retire) => {
                        let again = self.rows_read.get(i).is_none_or(|r| r.replace(true));
                        (!again).then(|| self.occurrences(rel, x, y))
                    }
                }
            });
        if let Some(l) = self.logs.get_mut(i) {
            match op {
                EdgeOp::Add => l.add(x, y),
                EdgeOp::Retire => l.retire(x, y),
            }
        }
        if let Some(c) = self.effective.get_mut(i) {
            c.take();
        }
        let Some(before) = before else {
            // Not built, or not to be kept up without a count.
            if let Some(plane) = self.planes.get_mut(i) {
                plane.take();
            }
            return;
        };
        let counts = self.counts.get_mut(i).and_then(OnceCell::get_mut);
        let plane = self.planes.get_mut(i).and_then(OnceCell::get_mut);
        let (Some(plane), at) = (plane, (x as usize, y as usize)) else {
            return;
        };
        // The counts read the presence plane as it was before the change.
        if let Some(counts) = counts {
            let was = [PairDir::Forward, PairDir::Backward]
                .map(|d| plane.rows(&self.frame, d).unwrap_or_default());
            match op {
                EdgeOp::Add if before > 0 => counts.add_repeat(x, y, was),
                EdgeOp::Add => counts.add_new(x, y),
                EdgeOp::Retire if before > 0 => counts.retire(x, y),
                EdgeOp::Retire => {}
            }
        }
        let placed = match (op, before) {
            (EdgeOp::Add, 0) => plane.insert(at.0, at.1),
            (EdgeOp::Retire, 1) => plane.remove(at.0, at.1),
            _ => Ok(false),
        };
        debug_assert!(placed.is_ok(), "a logged coordinate past the cube's axis");
    }

    /// How often `(x, y)` occurs in relation `rel`: the base rows that are
    /// that pair, then the log's operations on it in order. Two comparisons
    /// per row; nothing is folded or allocated.
    fn occurrences(&self, rel: RelId, x: u32, y: u32) -> u64 {
        let i = rel as usize;
        let mut s = self.stats.get();
        s.pair_scans += 1;
        self.stats.set(s);
        let base = self.rels.get(i).map_or(0, |r| {
            let rows = r.cols[0].iter().zip(&r.cols[1]);
            rows.map(|(&a, &b)| u64::from((a == x) & (b == y))).sum()
        });
        let log = self.logs.get(i);
        log.map_or(base, |l| l.occurrences(base, x, y))
    }

    fn log_coords(
        &self,
        table: &MapTable,
        rel: RelId,
        src: u32,
        dst: u32,
    ) -> Result<(u32, u32), CubeRefusal> {
        self.log(rel)?;
        Ok((self.coord(table, src)?, self.coord(table, dst)?))
    }

    /// Relation `rel`'s delta log (read-only), `None` for an unknown relation.
    pub fn delta_log(&self, rel: RelId) -> Option<&DeltaLog> {
        self.logs.get(rel as usize)
    }

    /// The frame the cube reads its tile maps under.
    pub fn frame(&self) -> &Frame {
        &self.frame
    }

    /// Logged operations on relation `rel` not yet folded into its base.
    /// An unknown relation has none.
    pub fn delta_len(&self, rel: RelId) -> usize {
        self.logs.get(rel as usize).map_or(0, DeltaLog::len)
    }

    /// Relation `rel`'s base generation: how many times [`Cube::refold`] has
    /// replaced its base lanes with different ones. `None` for an unknown
    /// relation.
    pub fn base_generation(&self, rel: RelId) -> Option<u64> {
        self.base_gen.get(rel as usize).copied()
    }

    /// `edge⁺` of relation `rel`'s BASE lanes, ignoring its delta log, with
    /// the provenance [`Cube::refresh_closure`] and [`Cube::stage_closure`]
    /// check. With an empty log it equals [`Cube::closure_wide`]; with a
    /// non-empty one it does not, and pending edges are never certified as
    /// base.
    pub fn base_closure(&self, table: &MapTable, rel: RelId) -> Result<BaseClosure, CubeRefusal> {
        let r = self
            .rels
            .get(rel as usize)
            .ok_or(CubeRefusal::UnknownRel(rel))?;
        let generation = self
            .base_generation(rel)
            .ok_or(CubeRefusal::UnknownRel(rel))?;
        self.check_frame(table)?;
        let n = u32::try_from(self.n).unwrap_or(u32::MAX);
        let closure = wide::closure_wide(n, &r.cols[0], &r.cols[1]).map_err(CubeRefusal::Wide)?;
        Ok(BaseClosure {
            cube: self.id,
            rel,
            generation,
            frame: self.frame.clone(),
            closure,
        })
    }

    /// Refuses `old` unless it is this cube's closure of relation `rel`'s
    /// current base, computed under the cube's current frame.
    fn check_base(&self, rel: RelId, old: &BaseClosure) -> Result<(), CubeRefusal> {
        if old.cube != self.id {
            return Err(CubeRefusal::ForeignClosure);
        }
        if old.rel != rel {
            return Err(CubeRefusal::ClosureRelation {
                expected: rel,
                found: old.rel,
            });
        }
        let current = self
            .base_generation(rel)
            .ok_or(CubeRefusal::UnknownRel(rel))?;
        if old.generation != current {
            return Err(CubeRefusal::StaleBase {
                minted: old.generation,
                current,
            });
        }
        if !old.frame.same_issue(&self.frame) {
            return Err(CubeRefusal::ClosureFrame);
        }
        Ok(())
    }

    /// Brings `old` up to date with relation `rel`'s delta log without a full
    /// rebuild ([`wide::refresh`]). `old` must be this cube's
    /// [`BaseClosure`] of `rel` at the current base generation and frame;
    /// otherwise the refresh is refused before anything is computed
    /// ([`CubeRefusal::ForeignClosure`], [`CubeRefusal::ClosureRelation`],
    /// [`CubeRefusal::StaleBase`], [`CubeRefusal::ClosureFrame`]).
    pub fn refresh_closure(
        &self,
        table: &MapTable,
        rel: RelId,
        old: &BaseClosure,
    ) -> Result<(WideRows, WideStats), CubeRefusal> {
        let r = self
            .rels
            .get(rel as usize)
            .ok_or(CubeRefusal::UnknownRel(rel))?;
        self.check_base(rel, old)?;
        self.check_frame(table)?;
        let n = u32::try_from(self.n).unwrap_or(u32::MAX);
        wide::refresh(old.rows(), &r.cols[0], &r.cols[1], self.log(rel)?, n)
            .map_err(CubeRefusal::Wide)
    }

    /// Replaces relation `rel`'s base lanes with the base folded with its
    /// log, and empties the log. Explicit only: nothing in the cube calls
    /// this on a threshold, so the caller decides when a long log is worth
    /// the rewrite. With a non-empty log the base generation advances, so a
    /// [`BaseClosure`] of the old base is refused afterwards
    /// ([`CubeRefusal::StaleBase`]). With an empty log the base is unchanged
    /// and so is its generation.
    pub fn refold(&mut self, rel: RelId) -> Result<(), CubeRefusal> {
        if self.log(rel)?.is_empty() {
            return Ok(());
        }
        // The fold advances the base generation, one half of the packed
        // coordinate. Refuse before anything changes when the next
        // generation would leave the representable domain.
        let generation = self
            .base_generation(rel)
            .ok_or(CubeRefusal::UnknownRel(rel))?;
        if !generation_has_room(generation) {
            return Err(CubeRefusal::SpaceExhausted { rel });
        }
        // A read since the last change already built this fold in `lanes`:
        // the same `wide::refold(base, log)` with every row live. Take it as
        // the new base instead of computing it again.
        let cached = self
            .effective
            .get_mut(rel as usize)
            .and_then(OnceCell::take);
        let folded = match cached {
            Some(folded) => folded,
            None => {
                let log = self.log(rel)?;
                let r = self
                    .rels
                    .get(rel as usize)
                    .ok_or(CubeRefusal::UnknownRel(rel))?;
                let (src, dst) = wide::refold(&r.cols[0], &r.cols[1], log);
                Rel {
                    n: src.len(),
                    live: all_live(src.len()),
                    cols: [src, dst],
                }
            }
        };
        if let Some(r) = self.rels.get_mut(rel as usize) {
            *r = folded;
        }
        if let Some(l) = self.logs.get_mut(rel as usize) {
            *l = DeltaLog::new();
        }
        if let Some(g) = self.base_gen.get_mut(rel as usize) {
            *g += 1;
        }
        // The effective edges are the same bag, so the planes stay.
        Ok(())
    }

    /// Checks a batch of edge operations, optionally under one grown tile map,
    /// against the cube **without changing it or the table**: the grown map
    /// must extend the tile's current map (as [`Cube::rebase`] requires), and
    /// every id must be placed under the resulting layout (as
    /// [`Cube::add_edge`] requires). The map is not handed to the table, so
    /// no version is issued and no frame is sealed. The returned batch is
    /// applied by [`Cube::commit`], which re-checks that the cube is still
    /// under the frame the batch was staged under and that the frame it is
    /// given reads exactly the staged map.
    pub fn stage(
        &self,
        table: &MapTable,
        grown: Option<(TileId, &LocalMap)>,
        ops: &[(RelId, EdgeOp, u32, u32)],
    ) -> Result<StagedEdges, CubeRefusal> {
        let mut views = self.views_under(table, &self.frame)?;
        if let Some((t, map)) = grown {
            let i = self
                .tiles
                .iter()
                .position(|&x| x == t)
                .ok_or(CubeRefusal::Map(MapRead::NoSuchTile(t)))?;
            let candidate = map.view();
            if !candidate.extends(views[i]) {
                return Err(CubeRefusal::Renumbered(t));
            }
            views[i] = candidate;
        }
        let grown = grown.map(|(tile, m)| {
            let v = m.view();
            Grown::Tile(StagedMap {
                tile,
                width: v.width(),
                globals: v.ids().into_owned(),
            })
        });
        self.stage_under(&views, grown, ops)
    }

    /// [`Cube::stage`] for a cube over a standing table that will be extended
    /// to `stop` before the commit. Nothing is handed over but the stop: every
    /// position the batch needs already follows from its id.
    ///
    /// # Errors
    ///
    /// what `stand_refusal` names when the table cannot be extended to `stop`, and
    /// the refusals of [`Cube::stage`].
    pub fn stage_to(
        &self,
        table: &MapTable,
        stop: u32,
        ops: &[(RelId, EdgeOp, u32, u32)],
    ) -> Result<StagedEdges, CubeRefusal> {
        self.check_frame(table)?;
        let views = self
            .tiles
            .iter()
            .map(|&t| table.tile_to(t, stop).map_err(|e| stand_refusal(e, t)))
            .collect::<Result<Vec<_>, _>>()?;
        // Asked apart from the tiles: a cube may have none.
        table.tile_to(0, stop).map_err(|e| stand_refusal(e, 0))?;
        self.stage_under(&views, Some(Grown::Stop(stop)), ops)
    }

    /// Places a batch under the layout `views`.
    fn stage_under(
        &self,
        views: &[TileMap<'_>],
        grown: Option<Grown>,
        ops: &[(RelId, EdgeOp, u32, u32)],
    ) -> Result<StagedEdges, CubeRefusal> {
        let n = if self.tiled {
            self.n
        } else {
            views.first().map_or(self.n, TileMap::len)
        };
        let mut placed = Vec::with_capacity(ops.len());
        for &(rel, op, src, dst) in ops {
            self.log(rel)?;
            placed.push((
                rel,
                op,
                self.coord_in(views, src)?,
                self.coord_in(views, dst)?,
            ));
        }
        Ok(StagedEdges {
            cube: self.id,
            staged_under: self.frame.clone(),
            grown,
            n,
            ops: placed,
        })
    }

    /// The closure of relation `rel` as it will be once `staged` is
    /// committed: [`Cube::refresh_closure`] over the relation's log followed
    /// by the staged operations, at the staged size. Changes nothing, so a
    /// caller can compute it before committing. `old` is checked exactly as
    /// in [`Cube::refresh_closure`], and `staged` must be this cube's batch,
    /// staged under its current frame ([`CubeRefusal::ForeignBatch`],
    /// [`CubeRefusal::StaleBatch`]).
    pub fn stage_closure(
        &self,
        rel: RelId,
        old: &BaseClosure,
        staged: &StagedEdges,
    ) -> Result<(WideRows, WideStats), CubeRefusal> {
        let r = self
            .rels
            .get(rel as usize)
            .ok_or(CubeRefusal::UnknownRel(rel))?;
        self.check_base(rel, old)?;
        self.check_batch(staged)?;
        let mut log = self.log(rel)?.clone();
        for &(r2, op, s, d) in &staged.ops {
            if r2 == rel {
                match op {
                    EdgeOp::Add => log.add(s, d),
                    EdgeOp::Retire => log.retire(s, d),
                }
            }
        }
        let n = u32::try_from(staged.n).unwrap_or(u32::MAX);
        wide::refresh(old.rows(), &r.cols[0], &r.cols[1], &log, n).map_err(CubeRefusal::Wide)
    }

    /// Refuses a batch staged by another cube or under a frame the cube has
    /// since left.
    fn check_batch(&self, staged: &StagedEdges) -> Result<(), CubeRefusal> {
        if staged.cube != self.id {
            return Err(CubeRefusal::ForeignBatch);
        }
        if !staged.staged_under.same_issue(&self.frame) {
            return Err(CubeRefusal::StaleBatch);
        }
        Ok(())
    }

    /// Refuses [`CubeRefusal::SpaceExhausted`] when any relation's log,
    /// grown by its staged operation count, would leave the packed
    /// coordinate domain. The one capacity preflight: [`Cube::check_commit`]
    /// runs it so a caller that must know the outcome in advance (the graph
    /// advancing its table, then committing with no error path left) sees
    /// the refusal BEFORE it advances; [`Cube::commit`] runs the same check
    /// on the same counts before its own no-refusal line, so an accepted
    /// preflight cannot be refused there.
    fn check_log_capacity(&self, grows: &[(RelId, usize)]) -> Result<(), CubeRefusal> {
        for &(rel, more) in grows {
            if !log_has_room(self.delta_len(rel), more) {
                return Err(CubeRefusal::SpaceExhausted { rel });
            }
        }
        Ok(())
    }

    /// The checks [`Cube::commit`] makes, for a caller that must know the
    /// outcome before it advances the [`MapTable`] the commit frame is sealed
    /// from. `grown` is the map the caller will install for the grown tile
    /// (`None` when nothing grows). If this returns `Ok`, the table installs
    /// exactly `grown` and no other tile changes, then `commit` under the
    /// sealed frame accepts. Changes nothing.
    pub fn check_commit(
        &self,
        staged: &StagedEdges,
        grown: Option<(TileId, &LocalMap)>,
    ) -> Result<(), CubeRefusal> {
        self.check_batch(staged)?;
        match (&staged.grown, grown) {
            (None, None) => {}
            (Some(Grown::Tile(g)), Some((t, m))) if g.tile == t && g.is(m.view()) => {
                if !self.tiles.contains(&t) {
                    return Err(CubeRefusal::FrameMismatch(t));
                }
            }
            (Some(Grown::Tile(g)), _) => return Err(CubeRefusal::FrameMismatch(g.tile)),
            (Some(Grown::Stop(_)), _) => return Err(CubeRefusal::FrameMismatch(self.tile)),
            (None, Some((t, _))) => return Err(CubeRefusal::FrameMismatch(t)),
        }
        self.check_log_capacity(&batch_growth(staged))
    }

    /// [`Cube::check_commit`] for a batch of [`Cube::stage_to`]: `stop` is what
    /// the caller will extend the table to.
    pub fn check_commit_to(&self, staged: &StagedEdges, stop: u32) -> Result<(), CubeRefusal> {
        self.check_batch(staged)?;
        if !matches!(staged.grown, Some(Grown::Stop(s)) if s == stop) {
            return Err(CubeRefusal::FrameMismatch(self.tile));
        }
        self.check_log_capacity(&batch_growth(staged))
    }

    /// Applies a batch [`Cube::stage`] accepted. Every check runs before
    /// anything changes, so a refusal leaves the cube exactly as it was:
    ///
    /// - the batch is this cube's ([`CubeRefusal::ForeignBatch`]) and was
    ///   staged under the cube's current frame ([`CubeRefusal::StaleBatch`]);
    /// - when a tile grew, `frame` reads exactly the staged map for that tile
    ///   (same width, same ids at the same positions, not only the same
    ///   length) and the cube's current map for every other tile;
    ///   [`CubeRefusal::FrameMismatch`] names the first tile that differs;
    /// - when nothing grew, `frame` reads the cube's current map for every
    ///   tile (the cube keeps its own frame).
    ///
    /// Then the operations are logged in the order given, the size adopted,
    /// every bind the frame can now place is placed, whether made before or
    /// after the batch was staged, and the affected cached folds dropped.
    pub fn commit(
        &mut self,
        table: &MapTable,
        frame: &Frame,
        staged: StagedEdges,
    ) -> Result<(), CubeRefusal> {
        self.check_batch(&staged)?;
        let current = self.views_under(table, &self.frame)?;
        let offered = self.views_under(table, frame)?;
        if let Some(Grown::Stop(stop)) = staged.grown {
            if table.stop(frame).map_err(CubeRefusal::Map)? != Some(stop) {
                return Err(CubeRefusal::FrameMismatch(self.tile));
            }
        }
        for ((&t, cur), off) in self.tiles.iter().zip(&current).zip(&offered) {
            let ok = match &staged.grown {
                Some(Grown::Tile(g)) if g.tile == t => g.is(*off),
                Some(Grown::Stop(_)) => off.extends(*cur),
                _ => off.len() == cur.len() && off.extends(*cur),
            };
            if !ok {
                return Err(CubeRefusal::FrameMismatch(t));
            }
        }
        if let Some(Grown::Tile(g)) = &staged.grown {
            if !self.tiles.contains(&g.tile) {
                return Err(CubeRefusal::FrameMismatch(g.tile));
            }
        }
        // Space domain: the batch grows every touched relation's log; the
        // packed coordinate stays injective only while the resulting length
        // stays below 2³². The same preflight [`Cube::check_commit`] runs,
        // so a batch that pre-checked `Ok` cannot be refused here.
        self.check_log_capacity(&batch_growth(&staged))?;
        // Not collected by `stage`, which a view may be bound after. An
        // unmapped id is in no tile and one tile grew, so at most one holds
        // it now: `check_commit`'s answer stands.
        let rebind = if staged.grown.is_some() {
            self.rebind(&offered)?
        } else {
            Vec::new()
        };
        // ---- no refusal below ----
        if staged.grown.is_some() {
            self.n = staged.n;
            self.apply_rebind(&rebind);
            self.frame = frame.clone();
            for c in &mut self.effective {
                c.take();
            }
            for c in &mut self.planes {
                c.take();
            }
            for c in &mut self.counts {
                c.take();
            }
        }
        for &(rel, op, s, d) in &staged.ops {
            self.change(rel, op, s, d);
        }
        Ok(())
    }

    /// Adopts `frame`, sealed after the table advanced to add symbols. Allowed
    /// only if, for every tile the cube holds, the new map is a pure
    /// extension of the one the cube was built (or last rebased) on
    /// ([`TileMap::extends`]): positions never renumber, so every stored
    /// coordinate and logged edge keeps naming the same symbol. Otherwise
    /// [`CubeRefusal::Renumbered`] names the tile and the cube is unchanged.
    ///
    /// A single-tile cube's `n` is its map's length, so it grows with the
    /// map; a tiled cube's positions were reserved at build and stay fixed.
    pub fn rebase(&mut self, table: &MapTable, frame: &Frame) -> Result<(), CubeRefusal> {
        // The table is append-only: the cube's own frame still reads the
        // layout it was built on, so the old side of the comparison is read
        // through the index and the cube keeps no copy of it.
        // Everything that can refuse is checked before anything changes.
        let old = self.views_under(table, &self.frame)?;
        let new = self.views_under(table, frame)?;
        for ((&t, o), m) in self.tiles.iter().zip(&old).zip(&new) {
            if !m.extends(*o) {
                return Err(CubeRefusal::Renumbered(t));
            }
        }
        let rebind = self.rebind(&new)?;
        if !self.tiled {
            if let Some(m) = new.first() {
                self.n = m.len();
            }
        }
        self.apply_rebind(&rebind);
        self.frame = frame.clone();
        // `n` may have grown; cached folds were built under the old one.
        for c in &mut self.effective {
            c.take();
        }
        for c in &mut self.planes {
            c.take();
        }
        for c in &mut self.counts {
            c.take();
        }
        Ok(())
    }

    /// The joined tuples `(left free, join value, right free)` as global ids:
    /// the one place this module builds rows, for a caller that downloads the
    /// relation. Restricted to the join's support first.
    ///
    /// The join is the last step: each side is read as row positions of its
    /// relation's lanes (`identity[index]`), the right side's positions are
    /// grouped by join coordinate in one counting pass, and a left row meets
    /// exactly its bucket. A coordinate is decoded to its key only at the
    /// edge, through DR's tile view (`tile_ordinal * 256 + local`), so a
    /// tiled cube answers like a single-tile one. Rows come out in left row
    /// order, then right row order.
    pub fn materialize_rows(
        &self,
        table: &MapTable,
        join: View,
    ) -> Result<Vec<(u64, u64, u64)>, CubeRefusal> {
        let ((l, lc), (r, rc)) = self.sides(join)?;
        // A free-column restriction would need each row's free value read as
        // an address into the set, which ADMISSION B does not admit (EXO-140).
        // A join-column restriction is already in `keep` (the restricted
        // support), so it needs no new read.
        for (side, jc) in [(l, lc), (r, rc)] {
            if side.only[1 - jc as usize].is_some() {
                return Err(CubeRefusal::RestrictedMaterialize);
            }
        }
        let keep = &self.support(table, join)?;
        let views = self.views_under(table, &self.frame)?;
        let (rel_l, rel_r) = (self.lanes(l.rel)?, self.lanes(r.rel)?);
        // Right positions by join coordinate: `start[j]..start[j + 1]` of
        // `at` (a pointer table over the right relation's rows).
        let right: Vec<usize> = side_positions(keep, r, rel_r, rc).collect();
        let jr = &rel_r.cols[rc as usize];
        let fr = &rel_r.cols[1 - rc as usize];
        let mut start = vec![0u32; self.n + 1];
        for &i in &right {
            start[jr[i] as usize + 1] += 1;
        }
        for j in 0..self.n {
            start[j + 1] += start[j];
        }
        let mut fill = start.clone();
        let mut at = vec![0u32; right.len()];
        for &i in &right {
            let slot = &mut fill[jr[i] as usize];
            at[*slot as usize] = i as u32;
            *slot += 1;
        }
        let key = |x: u32| {
            let x = x as usize;
            views[x / BLOCK_POSITIONS]
                .global((x % BLOCK_POSITIONS) as u8)
                .expect("coordinate placed under this frame")
        };
        let (jl, fl) = (&rel_l.cols[lc as usize], &rel_l.cols[1 - lc as usize]);
        let mut out = Vec::new();
        for i in side_positions(keep, l, rel_l, lc) {
            let j = jl[i] as usize;
            for &ir in &at[start[j] as usize..start[j + 1] as usize] {
                out.push((key(fl[i]), key(jl[i]), key(fr[ir as usize])));
            }
        }
        let mut s = self.stats.get();
        s.rows_materialized += out.len() as u64;
        self.stats.set(s);
        Ok(out)
    }

    /// The cells of a single-relation view (a scan or a bind): the egress
    /// for a body that reads one relation, as [`Cube::materialize_rows`] is
    /// for a join. Rows are read in place from the relation's effective
    /// lanes, in row order, and each coordinate is decoded to its key only
    /// here, through DR's tile view, so a tiled cube answers like a
    /// single-tile one. A pair held twice comes back twice: the relation is
    /// a bag. A bind to an id no tile holds answers no rows.
    ///
    /// A restricted view is [`CubeRefusal::RestrictedMaterialize`]: keeping
    /// its rows would read each row's value as an address into the set,
    /// which ADMISSION B does not admit. A join is [`CubeRefusal::NotASide`];
    /// use [`Cube::materialize_rows`].
    pub fn materialize_view(
        &self,
        table: &MapTable,
        view: View,
    ) -> Result<Vec<(u64, u64)>, CubeRefusal> {
        let side = self.side_of(view)?;
        if side.only.iter().any(Option::is_some) {
            return Err(CubeRefusal::RestrictedMaterialize);
        }
        self.check_frame(table)?;
        let views = self.views_under(table, &self.frame)?;
        let rel = self.lanes(side.rel)?;
        let key = |x: u32| {
            let x = x as usize;
            views[x / BLOCK_POSITIONS]
                .global((x % BLOCK_POSITIONS) as u8)
                .expect("coordinate placed under this frame")
        };
        let out: Vec<(u64, u64)> = match side.bound {
            Some((_, None)) => Vec::new(),
            Some((col, Some(v))) => {
                let c = &rel.cols[col as usize];
                (0..rel.n)
                    .filter(|&i| c[i] == v)
                    .map(|i| (key(rel.cols[0][i]), key(rel.cols[1][i])))
                    .collect()
            }
            None => (0..rel.n)
                .map(|i| (key(rel.cols[0][i]), key(rel.cols[1][i])))
                .collect(),
        };
        let mut s = self.stats.get();
        s.rows_materialized += out.len() as u64;
        self.stats.set(s);
        Ok(out)
    }
}

/// The `(join value, free value)` pairs of one side's effective lanes whose
/// join value is in `keep` and which satisfy the side's bound.
/// The row positions of one side whose join coordinate is in `keep` (and
/// whose free column matches a bind): positions into the relation's lanes,
/// read in place.
fn side_positions<'a>(
    keep: &'a [u64],
    side: Side,
    rel: &'a Rel,
    jc: u8,
) -> impl Iterator<Item = usize> + 'a {
    let fc = 1 - jc as usize;
    let (j, f) = (&rel.cols[jc as usize], &rel.cols[fc]);
    let bound = side.bound.map(|(_, v)| v);
    (0..j.len())
        .filter(move |&i| keep[j[i] as usize / 64] >> (j[i] % 64) & 1 == 1)
        .filter(move |&i| bound.is_none_or(|v| v == Some(f[i])))
}

/// Every position of one tile.
const EVERY: [u64; BLOCK_POSITIONS / 64] = [u64::MAX; BLOCK_POSITIONS / 64];

/// How a pair plane is read for a side joined on `join_col`: rows at the join
/// coordinate hold the free ends, rows at the free one the join ends.
fn directions(join_col: u8) -> (PairDir, PairDir) {
    if join_col == 0 {
        (PairDir::Forward, PairDir::Backward)
    } else {
        (PairDir::Backward, PairDir::Forward)
    }
}

/// Zero every count whose position is not in `m`.
fn keep_at(m: &[u64], counts: &mut [i64]) {
    for (p, c) in counts.iter_mut().enumerate() {
        if !has_bit(m, p) {
            *c = 0;
        }
    }
}

/// Bit `x` of a mask; a position past its words reads as 0.
fn has_bit(m: &[u64], x: usize) -> bool {
    m.get(x / 64).is_some_and(|w| w >> (x % 64) & 1 == 1)
}

fn empty_counts(n: usize) -> Vec<OnceCell<CountPlanes>> {
    (0..n).map(|_| OnceCell::new()).collect()
}

fn empty_planes(n: usize) -> Vec<OnceCell<PairPlane>> {
    (0..n).map(|_| OnceCell::new()).collect()
}

/// The cube lends each relation's pair plane; it never copies or rebuilds one
/// for a reader.
impl RelationSource for Cube {
    fn borrow_relation(&self, rel: RelNo) -> Option<&PairPlane> {
        self.plane(rel).ok()
    }
}

fn empty_effective(n: usize) -> Vec<OnceCell<Rel>> {
    (0..n).map(|_| OnceCell::new()).collect()
}

fn check_col(col: u8) -> Result<(), CubeRefusal> {
    if col > 1 {
        Err(CubeRefusal::NoSuchColumn(col))
    } else {
        Ok(())
    }
}

fn rel(tuples: &[(u32, u32)], map: TileMap<'_>) -> Result<Rel, CubeRefusal> {
    rel_with(tuples, &|id| {
        let l = map.local(u64::from(id)).map_err(CubeRefusal::Domain)?;
        Ok(u32::from(l))
    })
}

/// Builds a relation's lanes, placing every id with `place`.
fn rel_with(
    tuples: &[(u32, u32)],
    place: &dyn Fn(u32) -> Result<u32, CubeRefusal>,
) -> Result<Rel, CubeRefusal> {
    let mut cols = [
        Vec::with_capacity(tuples.len()),
        Vec::with_capacity(tuples.len()),
    ];
    for &(a, b) in tuples {
        for (c, id) in [(0, a), (1, b)] {
            cols[c].push(place(id)?);
        }
    }
    Ok(Rel {
        n: tuples.len(),
        live: all_live(tuples.len()),
        cols,
    })
}

/// The modulus [`Cube::rel_space`] packs with: a population is
/// `cube · SPACE_PACK + rel + 1`, a coordinate is
/// `generation · SPACE_PACK + log length`. The packing is injective only
/// while both packed quantities stay below `SPACE_PACK`; the mutation
/// boundaries ([`Cube::add_edge`], [`Cube::retire_edge`], [`Cube::commit`],
/// [`Cube::refold`]) refuse with [`CubeRefusal::SpaceExhausted`] before
/// leaving that domain.
const SPACE_PACK: u64 = 1 << 32;

/// Whether a log of `len` operations can take `more` more and stay inside
/// the packed domain (the resulting length must stay below 2³²).
fn log_has_room(len: usize, more: usize) -> bool {
    (len as u64).saturating_add(more as u64) < SPACE_PACK
}

/// A staged batch's per-relation operation counts, sorted by relation:
/// what [`Cube::check_log_capacity`] measures against each log's remaining
/// room. One pass over the batch, one entry per touched relation.
fn batch_growth(staged: &StagedEdges) -> Vec<(RelId, usize)> {
    // One slot per relation id up to the largest one touched.
    let rels = staged.ops.iter().map(|op| op.0 as usize + 1).max();
    let mut counts = vec![0usize; rels.unwrap_or(0)];
    for &(rel, ..) in &staged.ops {
        counts[rel as usize] += 1;
    }
    let slots = counts.into_iter().enumerate();
    slots
        .filter(|&(_, n)| n > 0)
        .map(|(rel, n)| (rel as RelId, n))
        .collect()
}

/// Whether a base generation can advance once more and stay inside the
/// packed domain (the next generation must stay below 2³²).
fn generation_has_room(generation: u64) -> bool {
    generation.saturating_add(1) < SPACE_PACK
}

/// `Σ a[p] · b[p]` with every product and the running total in `i128`,
/// checked. Each product of two `i64` counts fits in `i128`; only the total
/// can overflow, and then the answer is `None`, never a wrapped value.
/// Both vectors are count vectors over the same positions, so their lengths
/// are equal; a mismatch is a broken invariant, not a short answer, so it
/// panics in every build instead of letting `zip` drop the tail.
fn dot_counts(a: &[i64], b: &[i64]) -> Option<i128> {
    assert_eq!(a.len(), b.len(), "count vectors over one map");
    a.iter().zip(b).try_fold(0i128, |acc, (&x, &y)| {
        acc.checked_add(i128::from(x).checked_mul(i128::from(y))?)
    })
}

#[cfg(test)]
mod dot_counts_tests {
    use super::dot_counts;

    /// A per-position product past `i64` is still answered: this is the
    /// case `bag_count`'s checked `i64` multiply refuses.
    #[test]
    fn a_product_past_i64_is_answered_exactly() {
        let big = i64::MAX;
        assert!(
            big.checked_mul(2).is_none(),
            "the i64 product must overflow"
        );
        assert_eq!(
            dot_counts(&[big, 3], &[2, 5]),
            Some(i128::from(big) * 2 + 15)
        );
    }

    /// A total past `i128` is refused, not wrapped.
    #[test]
    fn a_total_past_i128_is_refused() {
        let big = [i64::MAX; 3];
        // each product is about 2^126; three of them pass 2^127.
        assert_eq!(dot_counts(&big, &big), None);
        assert_eq!(
            dot_counts(&big[..1], &big[..1]),
            Some(i128::from(i64::MAX) * i128::from(i64::MAX))
        );
    }

    #[test]
    fn empty_vectors_sum_to_zero() {
        assert_eq!(dot_counts(&[], &[]), Some(0));
    }

    #[test]
    #[should_panic(expected = "count vectors over one map")]
    fn mismatched_lengths_panic_rather_than_truncate() {
        let _ = dot_counts(&[1, 2], &[3]);
    }
}

#[cfg(test)]
mod refold_tests {
    use super::{wide, Cube};
    use lance_graph_dt64::dr::{LocalMap, MapTable, Width};

    const TILE: u32 = 5;

    fn table() -> MapTable {
        let ids: Vec<u64> = (100..130).collect();
        let mut t = MapTable::new(1, 1);
        t.advance(
            1,
            1,
            vec![(TILE, Some(LocalMap::prepare(Width::W256, &ids).unwrap()))],
        );
        t
    }

    fn edges() -> Vec<(u32, u32)> {
        (0..20u32)
            .map(|i| (100 + (i * 7) % 13, 110 + (i * 5) % 19))
            .collect()
    }

    /// A read cached the fold, so `refold` takes it as the new base: the
    /// base lanes are the cached buffers, the cache, log and old generation
    /// are gone.
    #[test]
    fn a_cached_fold_becomes_the_base_without_a_second_fold() {
        let t = table();
        let mut cube = Cube::new(&t, &t.seal(), TILE, &[&edges()]).unwrap();
        cube.add_edge(&t, 0, 101, 111).unwrap();
        let cached = cube.lanes(0).unwrap();
        let at = [cached.cols[0].as_ptr(), cached.cols[1].as_ptr()];
        let (n, live) = (cached.n, cached.live.clone());

        cube.refold(0).unwrap();
        let base = &cube.rels[0];
        assert_eq!([base.cols[0].as_ptr(), base.cols[1].as_ptr()], at);
        assert_eq!((base.n, &base.live), (n, &live));
        assert!(cube.effective[0].get().is_none(), "the cache was taken");
        assert_eq!((cube.delta_len(0), cube.base_generation(0)), (0, Some(1)));
    }

    /// Nothing cached: `refold` computes the fold, equal to
    /// `wide::refold(base, log)` with every row live.
    #[test]
    fn without_a_cached_fold_refold_computes_it() {
        let t = table();
        let mut cube = Cube::new(&t, &t.seal(), TILE, &[&edges()]).unwrap();
        cube.add_edge(&t, 0, 101, 111).unwrap();
        cube.retire_edge(&t, 0, 100, 110).unwrap();
        assert!(cube.effective[0].get().is_none(), "no read, no cache");
        let (src, dst) = wide::refold(
            &cube.rels[0].cols[0],
            &cube.rels[0].cols[1],
            cube.delta_log(0).unwrap(),
        );

        cube.refold(0).unwrap();
        let base = &cube.rels[0];
        assert_eq!(base.cols, [src.clone(), dst]);
        assert_eq!(base.n, src.len());
        assert_eq!(base.live, super::all_live(src.len()));
        assert_eq!((cube.delta_len(0), cube.base_generation(0)), (0, Some(1)));
    }
}

#[cfg(test)]
mod space_packing_tests {
    use super::{
        batch_growth, generation_has_room, log_has_room, Cube, CubeRefusal, EdgeOp, SPACE_PACK,
    };
    use lance_graph_dt64::dr::{LocalMap, MapTable, Width};

    const TILE: u32 = 5;

    fn table() -> MapTable {
        let ids: Vec<u64> = (100..130).collect();
        let mut t = MapTable::new(1, 1);
        t.advance(
            1,
            1,
            vec![(TILE, Some(LocalMap::prepare(Width::W256, &ids).unwrap()))],
        );
        t
    }

    fn edges() -> Vec<(u32, u32)> {
        (0..20u32)
            .map(|i| (100 + (i * 7) % 13, 110 + (i * 5) % 19))
            .collect()
    }

    /// The arithmetic boundary itself, with exact values — no
    /// population-scale allocation: one entry below the modulus the log
    /// still packs, at it the coordinate would wrap.
    #[test]
    fn the_packed_domain_ends_exactly_at_the_modulus() {
        assert!(log_has_room(0, 1));
        assert!(log_has_room((SPACE_PACK - 2) as usize, 1));
        assert!(!log_has_room((SPACE_PACK - 1) as usize, 1));
        assert!(!log_has_room(usize::MAX, 1));
        // A batch counts against the domain as its full size.
        assert!(log_has_room(10, (SPACE_PACK - 12) as usize));
        assert!(!log_has_room(10, (SPACE_PACK - 10) as usize));
        assert!(generation_has_room(0));
        assert!(generation_has_room(SPACE_PACK - 2));
        assert!(!generation_has_room(SPACE_PACK - 1));
        assert!(!generation_has_room(u64::MAX));
    }

    /// At the generation boundary `refold` refuses BEFORE anything changes:
    /// log, base and generation are all untouched, the space does not move.
    #[test]
    fn refold_at_the_generation_boundary_refuses_without_changing() {
        let t = table();
        let mut cube = Cube::new(&t, &t.seal(), TILE, &[&edges()]).unwrap();
        cube.add_edge(&t, 0, 101, 111).unwrap();
        cube.base_gen[0] = SPACE_PACK - 1;
        let space_before = cube.rel_space(0);
        assert_eq!(cube.refold(0), Err(CubeRefusal::SpaceExhausted { rel: 0 }));
        assert_eq!(cube.delta_len(0), 1, "the log was not folded away");
        assert_eq!(cube.base_generation(0), Some(SPACE_PACK - 1));
        assert_eq!(cube.rel_space(0), space_before, "the space did not move");
    }

    /// One below the boundary the fold still succeeds, and the packed
    /// coordinate does not wrap: `generation · 2³² + 0` at the last
    /// representable generation is exact.
    #[test]
    fn one_below_the_boundary_the_fold_still_packs_injectively() {
        let t = table();
        let mut cube = Cube::new(&t, &t.seal(), TILE, &[&edges()]).unwrap();
        cube.add_edge(&t, 0, 101, 111).unwrap();
        cube.base_gen[0] = SPACE_PACK - 2;
        cube.refold(0).unwrap();
        assert_eq!(cube.base_generation(0), Some(SPACE_PACK - 1));
        let space = cube.rel_space(0);
        assert_eq!(
            space.coordinates,
            (SPACE_PACK - 1) * SPACE_PACK,
            "generation at the boundary, empty log: exact, no wrap"
        );
    }

    /// The commit preflight refuses capacity exhaustion at the exact
    /// boundary, without allocating the entries: the check is arithmetic on
    /// the log's length and the batch's count. With an empty log a batch of
    /// 2³²−1 ops is the largest that still packs (positive boundary); at
    /// 2³² the coordinate would wrap and the preflight refuses.
    #[test]
    fn the_commit_preflight_refuses_at_the_log_boundary() {
        let t = table();
        let cube = Cube::new(&t, &t.seal(), TILE, &[&edges()]).unwrap();
        assert_eq!(
            cube.check_log_capacity(&[(0, (SPACE_PACK - 1) as usize)]),
            Ok(()),
            "one below the modulus the batch still packs"
        );
        assert_eq!(
            cube.check_log_capacity(&[(0, SPACE_PACK as usize)]),
            Err(CubeRefusal::SpaceExhausted { rel: 0 }),
            "at the modulus the packed coordinate would wrap"
        );
    }

    /// An already logged operation counts against the preflight: with one
    /// entry in the log the boundary moves down by one, and the refusal
    /// changes nothing — the log keeps its entry.
    #[test]
    fn a_logged_edge_counts_against_the_preflight_boundary() {
        let t = table();
        let mut cube = Cube::new(&t, &t.seal(), TILE, &[&edges()]).unwrap();
        cube.add_edge(&t, 0, 101, 111).unwrap();
        assert_eq!(
            cube.check_log_capacity(&[(0, (SPACE_PACK - 2) as usize)]),
            Ok(())
        );
        assert_eq!(
            cube.check_log_capacity(&[(0, (SPACE_PACK - 1) as usize)]),
            Err(CubeRefusal::SpaceExhausted { rel: 0 }),
            "the logged entry plus 2³²−1 more reaches the modulus"
        );
        assert_eq!(cube.delta_len(0), 1, "a refusal changes nothing");
    }

    /// The batch the preflight measures is counted per relation in one
    /// pass, and a batch inside the domain passes the full preflight and
    /// commits — the contract `Codegraph::commit_refresh` relies on: an
    /// accepted `check_commit` cannot be refused by `commit`.
    #[test]
    fn check_commit_and_commit_share_the_capacity_check() {
        let t = table();
        let e2: Vec<(u32, u32)> = (0..10u32)
            .map(|i| (105 + (i * 3) % 11, 115 + (i * 7) % 9))
            .collect();
        let mut cube = Cube::new(&t, &t.seal(), TILE, &[&edges(), &e2]).unwrap();
        let staged = cube
            .stage(
                &t,
                None,
                &[
                    (0, EdgeOp::Add, 100, 110),
                    (1, EdgeOp::Add, 101, 111),
                    (1, EdgeOp::Retire, 102, 112),
                ],
            )
            .unwrap();
        assert_eq!(
            batch_growth(&staged),
            vec![(0, 1), (1, 2)],
            "one count per touched relation, sorted"
        );
        assert_eq!(cube.check_commit(&staged, None), Ok(()));
        let f = t.seal();
        assert_eq!(cube.commit(&t, &f, staged), Ok(()));
        assert_eq!((cube.delta_len(0), cube.delta_len(1)), (1, 2));
    }
}
