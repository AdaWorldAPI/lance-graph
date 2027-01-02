//! The artifact rows read as a graph, in place.
//!
//! A row is one occurrence of a relation: `subject -predicate-> object` at a
//! site, with its grade. The `subject` and `object` lanes therefore already are
//! the edges, and nothing is copied out of them.
//!
//! What a walk needs besides the lanes is the same for every relation set, so
//! the graph keeps it once (`RowOrder`): where each symbol's rows are, in both
//! directions, and which rows each predicate holds. A harvest writes its rows
//! grouped by subject, so forward that is only a span in the lanes themselves;
//! backward it is one list of row numbers. Choosing relations, grades or a
//! direction ([`Occurrences::bind`]) is then a mask over the rows and sorts
//! nothing.
//!
//! A walk leaves its own evidence behind: the rows it crossed
//! ([`WalkSpace::fired`]), and per symbol the step and the row that first
//! reached it ([`WalkSpace::hop`], [`WalkSpace::via`]).
//!
//! **When to use which read.** [`Codegraph::impact`] answers from a closure: no
//! depth, three grades, compiler predicates only. This read answers with a
//! depth, over any predicates the store holds, including those of source
//! harvests (`CALLS_NAMED`, `IMPORTS_FROM`, ...), which the cube relations never
//! contain: [`Codegraph::callers`] of a symbol that only such rows call is
//! empty. It adds nothing to the graded masks; a row keeps the grade it has.
//!
//! **Coordinates.** Symbols are the interner ids the lanes hold, not cube
//! positions: only the endpoints of graded predicates have a position, and a row
//! of any other predicate may name a symbol without one. Ids are local to one
//! opened store.

use std::sync::OnceLock;

use ndarray::simd::{mask_gather_u32_under, mask_or_assign, mask_scatter_or_u32};

use crate::artifact::{Lanes, Symbols, P_OTHER};
use crate::graph::Codegraph;

/// [`WalkSpace::hop`] of a symbol the walk did not reach.
pub const UNREACHED: u16 = u16::MAX;

/// [`WalkSpace::via`] of a symbol no row reached: a seed, or an unreached one.
pub const NO_ROW: u32 = u32::MAX;

/// Which way a row is crossed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dir {
    /// From subject to object: what it calls, contains, imports.
    Forward,
    /// From object to subject: who calls, contains, imports it.
    Backward,
}

/// Why a walk was refused. Nothing was written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WalkRefusal {
    /// The [`WalkSpace`] was made for a store of another size.
    Space,
    /// The [`Binding`] points into another store's rows.
    Binding,
    /// The seed mask has the wrong length or names an id past the last symbol.
    Seed,
}

/// What a walk did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WalkStats {
    /// Steps taken, a last one that found nothing new included.
    pub steps: u16,
    /// Symbols reached, seeds included: the support.
    pub reached: u64,
    /// Rows crossed: the multiplicity behind it.
    pub fired: u64,
}

/// Where each symbol's rows are, entered by one of the two lanes.
#[derive(Debug)]
struct Groups {
    /// Per symbol, its rows' first and past-the-last place.
    span: Vec<(u32, u32)>,
    /// The row at each place; `None` when the lane is grouped already and a
    /// place is the row itself.
    at: Option<Vec<u32>>,
}

impl Groups {
    /// The lane's own grouping, if each symbol's rows are adjacent in it.
    fn in_place(lane: &[u32], symbols: usize) -> Option<Self> {
        let mut span = vec![(0u32, 0u32); symbols];
        let mut row = 0;
        for run in lane.chunk_by(|a, b| a == b) {
            let s = &mut span[run[0] as usize];
            if s.1 != 0 {
                return None;
            }
            *s = (row, row + run.len() as u32);
            row = s.1;
        }
        Some(Self { span, at: None })
    }

    /// The rows listed by symbol, ascending within one: count, sum, place.
    fn listed(lane: &[u32], symbols: usize) -> Self {
        let mut span = vec![(0u32, 0u32); symbols];
        for &s in lane {
            span[s as usize].1 += 1;
        }
        let mut next = 0;
        for s in &mut span {
            let n = s.1;
            *s = (next, next);
            next += n;
        }
        let mut at = vec![0u32; lane.len()];
        for (row, &s) in lane.iter().enumerate() {
            let place = &mut span[s as usize].1;
            at[*place as usize] = row as u32;
            *place += 1;
        }
        Self { span, at: Some(at) }
    }

    fn rows_of(&self, id: u32) -> impl Iterator<Item = u32> + '_ {
        let (from, to) = self.span.get(id as usize).copied().unwrap_or((0, 0));
        (from..to).map(|p| self.at.as_ref().map_or(p, |at| at[p as usize]))
    }
}

/// What every walk over a store shares: the rows by symbol in both directions,
/// and a presence plane per predicate. Positions only, no value and no text. The
/// graph makes it once per state of its rows, on the first read, and drops it
/// with the rows a refresh replaces.
#[derive(Debug)]
pub(crate) struct RowOrder {
    by_subject: Groups,
    by_object: Groups,
    /// Per predicate, its first row (which names it) and its rows.
    predicates: Vec<(u32, Vec<u64>)>,
    /// The distinct grades, as interner ids.
    grades: Vec<u32>,
}

impl RowOrder {
    pub(crate) fn new(l: &Lanes, symbols: usize) -> Self {
        let words = l.len().div_ceil(64);
        let mut predicates: Vec<(u32, Vec<u64>)> = Vec::new();
        // The plane of a predicate, by its code, or by its text id past the codes.
        let mut plane = vec![u32::MAX; usize::from(P_OTHER) + symbols];
        let mut others = l.other_predicates().iter();
        let (mut grades, mut seen) = (Vec::new(), vec![0u64; symbols.div_ceil(64)]);
        for row in 0..l.len() {
            let key = match l.pred[row] {
                P_OTHER => usize::from(P_OTHER) + others.next().map_or(0, |o| o.1 as usize),
                code => usize::from(code),
            };
            if plane[key] == u32::MAX {
                plane[key] = predicates.len() as u32;
                predicates.push((row as u32, vec![0; words]));
            }
            set(&mut predicates[plane[key] as usize].1, row);
            let grade = l.grade[row];
            if !has(&seen, grade as usize) {
                set(&mut seen, grade as usize);
                grades.push(grade);
            }
        }
        Self {
            by_subject: Groups::in_place(&l.subject, symbols)
                .unwrap_or_else(|| Groups::listed(&l.subject, symbols)),
            by_object: Groups::listed(&l.object, symbols),
            predicates,
            grades,
        }
    }
}

/// A relation set admitted for walking in one direction: a mask over the rows.
/// It borrows the order it reads through, so the graph cannot be refreshed while
/// one is held and a stale mask cannot be read.
#[derive(Debug)]
pub struct Binding<'a> {
    order: &'a RowOrder,
    dir: Dir,
    rows: Vec<u64>,
    /// The admitted rows one after the other, for [`Binding::rows_of`] only.
    listed: OnceLock<Groups>,
}

impl<'a> Binding<'a> {
    fn groups(&self) -> &'a Groups {
        match self.dir {
            Dir::Forward => &self.order.by_subject,
            Dir::Backward => &self.order.by_object,
        }
    }

    /// The admitted rows entered from symbol `id`, ascending: its occurrences.
    /// The length is its multiplicity. The first call lists the admitted rows
    /// of every symbol once; [`Binding::each_row_of`], which a walk reads, needs
    /// no list.
    pub fn rows_of(&self, id: u32) -> &[u32] {
        let listed = self.listed.get_or_init(|| {
            let mut at = Vec::with_capacity(self.len());
            let symbols = self.groups().span.len() as u32;
            let span = (0..symbols)
                .map(|s| {
                    let from = at.len() as u32;
                    at.extend(self.each_row_of(s));
                    (from, at.len() as u32)
                })
                .collect();
            Groups { span, at: Some(at) }
        });
        match (listed.span.get(id as usize), &listed.at) {
            (Some(&(from, to)), Some(at)) => &at[from as usize..to as usize],
            _ => &[],
        }
    }

    /// [`Binding::rows_of`] one by one, read through the shared order.
    pub fn each_row_of(&self, id: u32) -> impl Iterator<Item = u32> + '_ {
        self.groups()
            .rows_of(id)
            .filter(|&row| has(&self.rows, row as usize))
    }

    /// The admitted rows, one bit each.
    pub fn rows(&self) -> &[u64] {
        &self.rows
    }

    /// Admitted rows.
    pub fn len(&self) -> usize {
        count(&self.rows) as usize
    }

    /// Whether the store holds no row of these relations. Not "no dependents":
    /// the harvest may never emit them.
    pub fn is_empty(&self) -> bool {
        self.rows.iter().all(|&w| w == 0)
    }

    /// The same rows, entered from their other end.
    #[must_use]
    pub fn reversed(self) -> Self {
        let dir = match self.dir {
            Dir::Forward => Dir::Backward,
            Dir::Backward => Dir::Forward,
        };
        Self {
            dir,
            listed: OnceLock::new(),
            ..self
        }
    }
}

/// The buffers of a walk and, after it, its answer. Reserved once per store and
/// reused; a walk allocates nothing and first undoes only what the walk before
/// it set.
#[derive(Debug)]
pub struct WalkSpace {
    reached: Vec<u64>,
    hop: Vec<u16>,
    via: Vec<u32>,
    fired: Vec<u64>,
    frontier: Vec<u64>,
    next: Vec<u64>,
}

impl WalkSpace {
    /// One bit per symbol: reached, seeds included.
    pub fn reached(&self) -> &[u64] {
        &self.reached
    }

    /// Per symbol the step that first reached it (0 for a seed), or [`UNREACHED`].
    pub fn hop(&self) -> &[u16] {
        &self.hop
    }

    /// Per symbol the row that first reached it, or [`NO_ROW`].
    pub fn via(&self) -> &[u32] {
        &self.via
    }

    /// One bit per row: crossed by the walk. With `reached` this is the subgraph
    /// and its evidence.
    pub fn fired(&self) -> &[u64] {
        &self.fired
    }
}

/// Borrowed rows, read as a graph. Owns nothing.
#[derive(Clone, Copy, Debug)]
pub struct Occurrences<'a> {
    lanes: &'a Lanes,
    symbols: &'a Symbols,
    order: &'a RowOrder,
}

fn count(mask: &[u64]) -> u64 {
    mask.iter().map(|w| u64::from(w.count_ones())).sum()
}

fn set(mask: &mut [u64], at: usize) {
    mask[at / 64] |= 1 << (at % 64);
}

fn has(mask: &[u64], at: usize) -> bool {
    mask[at / 64] >> (at % 64) & 1 == 1
}

/// The set bits of `mask`, ascending.
pub fn bits(mask: &[u64]) -> impl Iterator<Item = usize> + '_ {
    mask.iter().enumerate().flat_map(|(w, &word)| {
        std::iter::successors((word != 0).then_some(word), |b| {
            let rest = b & (b - 1);
            (rest != 0).then_some(rest)
        })
        .map(move |b| w * 64 + b.trailing_zeros() as usize)
    })
}

impl<'a> Occurrences<'a> {
    /// The row lanes.
    pub fn lanes(&self) -> &'a Lanes {
        self.lanes
    }

    /// The id of `symbol`, if the store holds that text.
    pub fn id(&self, symbol: &str) -> Option<u32> {
        self.symbols.get(symbol)
    }

    /// The text of `id`.
    pub fn name(&self, id: u32) -> &'a str {
        self.symbols.name(id)
    }

    /// The predicate of `row`.
    pub fn predicate(&self, row: usize) -> &'a str {
        self.lanes.predicate_name(row, self.symbols)
    }

    /// A walk's buffers, sized for this store.
    pub fn space(&self) -> WalkSpace {
        let (s, r) = (self.symbol_words(), self.row_words());
        WalkSpace {
            reached: vec![0; s],
            hop: vec![UNREACHED; self.symbols.len()],
            via: vec![NO_ROW; self.symbols.len()],
            fired: vec![0; r],
            frontier: vec![0; s],
            next: vec![0; s],
        }
    }

    /// Words of a symbol mask.
    pub fn symbol_words(&self) -> usize {
        self.symbols.len().div_ceil(64)
    }

    /// Words of a row mask.
    pub fn row_words(&self) -> usize {
        self.lanes.len().div_ceil(64)
    }

    /// A symbol mask holding `ids`; an id past the last symbol is not set.
    pub fn seed(&self, ids: &[u32]) -> Vec<u64> {
        let mut m = vec![0; self.symbol_words()];
        for &id in ids.iter().filter(|&&id| (id as usize) < self.symbols.len()) {
            set(&mut m, id as usize);
        }
        m
    }

    /// Admit the rows whose predicate is one of `predicates` and whose grade
    /// `keep` admits, for walking in `dir`. `keep` is asked once per distinct
    /// grade. Empty when the store holds no such row ([`Binding::is_empty`]).
    pub fn bind(&self, predicates: &[&str], dir: Dir, keep: impl Fn(&str) -> bool) -> Binding<'a> {
        let order = self.order;
        let mut rows = vec![0; self.row_words()];
        for (first, plane) in &order.predicates {
            if predicates.contains(&self.predicate(*first as usize)) {
                mask_or_assign(&mut rows, plane);
            }
        }
        let kept: Vec<u32> = (order.grades.iter().copied())
            .filter(|&g| keep(self.symbols.name(g)))
            .collect();
        if kept.len() < order.grades.len() {
            let mut graded = vec![0; rows.len()];
            let (kept, n) = (self.seed(&kept), self.symbols.len());
            mask_gather_u32_under(&kept, n, &self.lanes.grade, &rows, &mut graded);
            rows = graded;
        }
        Binding {
            order,
            dir,
            rows,
            listed: OnceLock::new(),
        }
    }

    /// The lane a row is entered by and the lane it leads to.
    fn ends(&self, dir: Dir) -> (&'a [u32], &'a [u32]) {
        match dir {
            Dir::Forward => (&self.lanes.subject, &self.lanes.object),
            Dir::Backward => (&self.lanes.object, &self.lanes.subject),
        }
    }

    /// Walk from `seeds` over the rows of `bound`, at most `depth` steps.
    ///
    /// Every row is crossed at most once. A row between two symbols that were
    /// reached anyway still fires, so [`WalkStats::fired`] counts call sites
    /// where [`WalkStats::reached`] counts symbols.
    pub fn walk(
        &self,
        seeds: &[u64],
        bound: &Binding<'_>,
        depth: u16,
        space: &mut WalkSpace,
    ) -> Result<WalkStats, WalkRefusal> {
        self.walk_until(seeds, bound, depth, None, space)
    }

    fn walk_until(
        &self,
        seeds: &[u64],
        bound: &Binding<'_>,
        depth: u16,
        target: Option<u32>,
        sp: &mut WalkSpace,
    ) -> Result<WalkStats, WalkRefusal> {
        let n = self.symbols.len();
        if sp.hop.len() != n || sp.fired.len() != self.row_words() {
            return Err(WalkRefusal::Space);
        }
        if !std::ptr::eq(bound.order, self.order) {
            return Err(WalkRefusal::Binding);
        }
        let past_end = |w: &u64| !n.is_multiple_of(64) && w >> (n % 64) != 0;
        if seeds.len() != self.symbol_words() || seeds.last().is_some_and(past_end) {
            return Err(WalkRefusal::Seed);
        }
        let far = self.ends(bound.dir).1;
        for s in bits(&sp.reached) {
            sp.hop[s] = UNREACHED;
            sp.via[s] = NO_ROW;
        }
        sp.fired.fill(0);
        sp.reached.copy_from_slice(seeds);
        sp.frontier.copy_from_slice(seeds);
        bits(seeds).for_each(|s| sp.hop[s] = 0);
        let mut steps = 0;
        // UNREACHED is not a step number.
        while steps < depth.min(UNREACHED - 1) && sp.frontier.iter().any(|&w| w != 0) {
            if target.is_some_and(|t| sp.hop[t as usize] != UNREACHED) {
                break;
            }
            steps += 1;
            sp.next.fill(0);
            for s in bits(&sp.frontier) {
                for row in bound.each_row_of(s as u32) {
                    set(&mut sp.fired, row as usize);
                    let to = far[row as usize] as usize;
                    if sp.hop[to] == UNREACHED {
                        sp.hop[to] = steps;
                        sp.via[to] = row;
                        set(&mut sp.reached, to);
                        set(&mut sp.next, to);
                    }
                }
            }
            std::mem::swap(&mut sp.frontier, &mut sp.next);
        }
        Ok(WalkStats {
            steps,
            reached: count(&sp.reached),
            fired: count(&sp.fired),
        })
    }

    /// One shortest path `from -> to` over the rows of `bound`, as row numbers in
    /// walking order: each row is a real occurrence with its own site and grade.
    /// `None` when there is no path, an empty path when `from == to`. Among
    /// equally short paths the answer is fixed for a store; it says nothing about
    /// which one is most relevant.
    ///
    /// Reachability alone does not order a path; the order comes from
    /// [`WalkSpace::via`].
    pub fn path(
        &self,
        from: u32,
        to: u32,
        bound: &Binding<'_>,
        space: &mut WalkSpace,
    ) -> Result<Option<Vec<u32>>, WalkRefusal> {
        let n = self.symbols.len();
        if from as usize >= n || to as usize >= n {
            return Err(WalkRefusal::Seed);
        }
        self.walk_until(&self.seed(&[from]), bound, u16::MAX, Some(to), space)?;
        if space.hop[to as usize] == UNREACHED {
            return Ok(None);
        }
        let near = self.ends(bound.dir).0;
        let (mut at, mut path) = (to, Vec::new());
        while space.via[at as usize] != NO_ROW {
            let row = space.via[at as usize];
            path.push(row);
            at = near[row as usize];
        }
        path.reverse();
        Ok(Some(path))
    }
}

impl Codegraph {
    /// The resident rows, read as a graph ([`Occurrences`]). The first call after
    /// the rows changed makes the order every later one borrows.
    pub fn occurrences(&self) -> Occurrences<'_> {
        Occurrences {
            lanes: self.lanes(),
            symbols: self.symbols(),
            order: self.row_order(),
        }
    }

    /// The cube positions of a mask over symbol ids, `words()` long: the mask the
    /// graded queries speak. An id without a position (an endpoint only ungraded
    /// predicates name) has no bit here.
    pub fn positions_of(&self, ids: &[u64]) -> Vec<u64> {
        let mut out = vec![0; self.words()];
        let (lane, n) = self.position_lane();
        mask_scatter_or_u32(ids, lane, &mut out, n);
        out
    }
}
