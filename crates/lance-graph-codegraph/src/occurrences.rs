//! The artifact rows read as a graph, in place.
//!
//! A row is one occurrence of a relation: `subject -predicate-> object` at a
//! site, with its grade. The `subject` and `object` lanes therefore already are
//! the edges, and nothing is copied out of them. The one thing a [`Binding`]
//! holds is a pointer table: the numbers of the admitted rows, grouped by the
//! symbol they are entered from. It is resolved once per relation set and
//! direction; every walk reads the lanes through it.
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

use crate::artifact::{pred_code, Lanes, Symbols, P_OTHER};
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

/// A relation set admitted for walking in one direction: which rows, and where
/// each symbol's rows are. Positions only, no values. It borrows the lanes it
/// points into, so the graph cannot be refreshed while one is held and a stale
/// table cannot be read.
#[derive(Debug)]
pub struct Binding<'a> {
    lanes: &'a Lanes,
    dir: Dir,
    /// Admitted row numbers, grouped by entry symbol, ascending within one.
    at: Vec<u32>,
    /// `at[stop[s]..stop[s + 1]]` are the rows entered from symbol `s`.
    stop: Vec<u32>,
}

impl Binding<'_> {
    /// The admitted rows entered from symbol `id`, ascending: its occurrences.
    /// The length is its multiplicity.
    pub fn rows_of(&self, id: u32) -> &[u32] {
        match self.stop.get(id as usize..id as usize + 2) {
            Some(s) => &self.at[s[0] as usize..s[1] as usize],
            None => &[],
        }
    }

    /// Admitted rows.
    pub fn len(&self) -> usize {
        self.at.len()
    }

    /// Whether the store holds no row of these relations. Not "no dependents":
    /// the harvest may never emit them.
    pub fn is_empty(&self) -> bool {
        self.at.is_empty()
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
    pub(crate) fn new(lanes: &'a Lanes, symbols: &'a Symbols) -> Self {
        Self { lanes, symbols }
    }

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
    /// `keep` admits, for walking in `dir`. Made once per relation set; empty
    /// when the store holds no such row ([`Binding::is_empty`]).
    pub fn bind(&self, predicates: &[&str], dir: Dir, keep: impl Fn(&str) -> bool) -> Binding<'a> {
        let l = self.lanes;
        let codes: Vec<u8> = predicates.iter().map(|p| pred_code(p)).collect();
        let other = self.seed(
            &predicates
                .iter()
                .filter_map(|p| self.id(p))
                .collect::<Vec<_>>(),
        );
        let mut others = l.other_predicates().iter();
        // Adjacent rows repeat the grade, so the last verdict answers most.
        let mut last: Option<(u32, bool)> = None;
        let mut admitted = |row: usize| {
            let wanted = match l.pred[row] {
                P_OTHER => others
                    .next()
                    .is_some_and(|&(_, id)| has(&other, id as usize)),
                code => codes.contains(&code),
            };
            let grade = l.grade[row];
            wanted
                && match last {
                    Some((g, v)) if g == grade => v,
                    _ => {
                        let v = keep(self.symbols.name(grade));
                        last = Some((grade, v));
                        v
                    }
                }
        };
        let near = self.ends(dir).0;
        let picked: Vec<u32> = (0..l.len())
            .filter(|&r| admitted(r))
            .map(|r| r as u32)
            .collect();
        // A counting sort on the entry symbol: count, sum, place. `stop[s + 1]`
        // starts as the group's first place and ends as the next group's.
        let n = self.symbols.len();
        let mut stop = vec![0u32; n + 2];
        for &r in &picked {
            stop[near[r as usize] as usize + 2] += 1;
        }
        for s in 2..stop.len() {
            stop[s] += stop[s - 1];
        }
        let mut at = vec![0u32; picked.len()];
        for &r in &picked {
            let place = &mut stop[near[r as usize] as usize + 1];
            at[*place as usize] = r;
            *place += 1;
        }
        stop.truncate(n + 1);
        Binding {
            lanes: l,
            dir,
            at,
            stop,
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
        if !std::ptr::eq(bound.lanes, self.lanes) {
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
                for &row in bound.rows_of(s as u32) {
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
    /// The resident rows, read as a graph ([`Occurrences`]).
    pub fn occurrences(&self) -> Occurrences<'_> {
        Occurrences::new(self.lanes(), self.symbols())
    }
}
