//! A cube relation lent through DT64's lane socket (D-XLOG-W7-2 step 4a).
//!
//! A relation is two lanes of equal length and a live plane. Row `i` is the
//! tuple `x[i] : y[i]`, read in place: no pair is built. [`CubeLanes`] lends
//! those two lanes and the live plane as their presence, so a caller reaches
//! them through `LaneBinding::borrow_all` / `borrow_all_present` like any
//! other class's fields.
//!
//! The socket owns nothing. The lanes are the cube's own effective lanes
//! ([`Cube::lanes`]); the frames are the map table's, the store the cube's
//! frame was sealed from.

use lance_graph_dt64::dr::{Frame, FrameStore, MapTable, Scope};
use lance_graph_dt64::{CoordSpace, LaneAddr, LaneSource, PresenceSource, SchemaRev};
use lance_graph_mask_risc::LaneRef;

use super::{Cube, RelId};

/// One relation of a cube as a lane source: column 0 (`x`) and column 1
/// (`y`) are the two fields of `class` at `rev` whose positions the caller
/// gives once, at construction (EXO-469). No field name or IRI is read.
pub struct CubeLanes<'a> {
    cube: &'a Cube,
    table: &'a MapTable,
    rel: RelId,
    class: u32,
    rev: SchemaRev,
    /// `at[k]`: the column (0 or 1) holding field `k` of the class basis,
    /// `None` for a field this relation does not lend. Fixed at construction.
    at: Vec<Option<u8>>,
    scope: Scope,
}

impl<'a> CubeLanes<'a> {
    /// Lend relation `rel` of `cube` as the two fields of `class` at `rev`
    /// at positions `fields` (column 0, column 1), to readers of `scope`.
    /// `table` is the map table the cube was built from.
    pub fn new(
        cube: &'a Cube,
        table: &'a MapTable,
        rel: RelId,
        class: u32,
        rev: SchemaRev,
        fields: [u8; 2],
        scope: Scope,
    ) -> Self {
        let mut at = vec![None; usize::from(fields[0].max(fields[1])) + 1];
        at[usize::from(fields[0])] = Some(0);
        at[usize::from(fields[1])] = Some(1);
        Self {
            cube,
            table,
            rel,
            class,
            rev,
            at,
            scope,
        }
    }

    /// The same lanes, with field `field` also reading the column field `of`
    /// reads: for a class whose basis names one column at two positions. The
    /// alias is fixed here, when the lanes are built, never resolved per
    /// call. A position `of` that lends no column leaves `field` unbound.
    #[must_use]
    pub fn with_alias(mut self, field: u8, of: u8) -> Self {
        let column = self.at.get(usize::from(of)).copied().flatten();
        let k = usize::from(field);
        if self.at.len() <= k {
            self.at.resize(k + 1, None);
        }
        self.at[k] = column;
        self
    }

    /// The row order of the relation as lent now: which cube, which
    /// relation, and that relation's state. It moves with every logged edge
    /// and every refold, so a binding made before one is refused after it
    /// even though the cube's frame did not advance. Two cubes over one map
    /// table never share a space, so a binding made over one is refused over
    /// the other.
    pub fn space(&self) -> CoordSpace {
        self.cube.rel_space(self.rel)
    }

    /// Whether `frame` is the frame the cube reads under, still current.
    fn current(&self, frame: &Frame) -> bool {
        let frames = self.table.frames();
        frames.check(frame).is_ok()
            && frames.check(self.cube.frame()).is_ok()
            && self.cube.check_frame(self.table).is_ok()
    }
}

impl LaneSource for CubeLanes<'_> {
    type Lane<'s>
        = LaneRef<'s>
    where
        Self: 's;

    fn lane_of(&self, class: u32, rev: SchemaRev, field: u8, frame: &Frame) -> Option<LaneAddr> {
        if class != self.class || rev != self.rev || !self.current(frame) {
            return None;
        }
        let lane = (*self.at.get(usize::from(field))?)?;
        Some(LaneAddr {
            space: self.space(),
            lane: u16::from(lane),
            scope: self.scope,
        })
    }

    fn borrow(&self, addr: &LaneAddr) -> Option<LaneRef<'_>> {
        if addr.space != self.space() || addr.scope != self.scope {
            return None;
        }
        let rel = self.cube.lanes(self.rel).ok()?;
        rel.cols
            .get(usize::from(addr.lane))
            .map(|lane| LaneRef::U32(lane))
    }

    fn frames(&self) -> &FrameStore {
        self.table.frames()
    }
}

impl PresenceSource for CubeLanes<'_> {
    fn borrow_presence(&self, addr: &LaneAddr) -> Option<&[u64]> {
        if addr.space != self.space() || addr.scope != self.scope || addr.lane > 1 {
            return None;
        }
        Some(&self.cube.lanes(self.rel).ok()?.live)
    }
}
