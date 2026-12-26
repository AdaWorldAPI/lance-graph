//! Conjunctive bodies over the cube's binary relations (D-XLOG-W7 items 1
//! and 3): `tri(X, Y, Z) :- e1(X, Y), e2(Y, Z), e3(X, Z)`, the four-cycle,
//! `clique5`, and acyclic chains, with one terminal.
//!
//! A body is a list of [`Atom`]s over variables `0..k`. The terminal binds
//! the variables in that order. A variable's candidates are the AND of
//! - for each atom that joins it to an earlier variable, that atom's row at
//!   the earlier variable's bound position (forward for `rel(earlier, v)`,
//!   reverse for `rel(v, earlier)`), and
//! - every atom's column projection it appears in. This one only prunes:
//!   every atom is also checked by its later variable, so the answer does not
//!   depend on it (a disable run removing it stays green); it keeps the walk
//!   from visiting positions with no row in that column.
//!
//! A [`Restrict`] (EXO-457) is the semijoin with a one-column relation:
//! `v ∈ set`, where `set` is a [`SetExpr`] evaluated inside the terminal,
//! under the frame check, like every other read. It is ANDed into `v`'s
//! column projection before the walk is planned. Unlike the atoms' column
//! projections it does change the answer, which it may because every
//! candidate set starts from the projection. No row is decoded for it.
//!
//! Every atom is therefore checked exactly when its later variable is bound,
//! which is what lets a cyclic body close: `e3(X, Z)` is applied to `Z`'s
//! candidates under the `X` already bound, so the walk does not lose the
//! start node the way a forward frontier does. The last variable is answered
//! by a popcount; no tuple is built.
//!
//! [`Cube::body_answer`] returns the number of witnesses (distinct
//! bindings of all `k` variables, Boolean per base relation as cube
//! relations are) and one support mask per variable: the positions that
//! occur in at least one witness, the single-column projection of the head.
//! [`Cube::materialize_witnesses`] is the one named place this module builds
//! rows, for a caller that downloads the answer (the edge).
//! [`Cube::materialize_kept_over`] builds them over some of the variables, each
//! row once.
//!
//! [`Cube::body_group_counts_into`] is the same count per position of one
//! variable: the aggregate `count` of a rule grouped by that variable.
//! [`Cube::body_group_pair_counts`] hands over the count per position of two
//! variables, a group and a value: what `sum`, `min` and `max` fold.
//!
//! Scope: one tile, at most [`MAX_BODY_VARS`] variables, no repeated variable
//! inside one atom.
//!
//! The caller owns the memory: [`Cube::body_answer_into`] and
//! [`Cube::body_pair_into`] write into a [`BodyScratch`] and an answer the
//! caller reserved ([`Cube::body_scratch`], [`Cube::pair_buffer`]) and
//! allocate nothing once those exist. The other terminals reserve both per
//! call and run the same code.

use lance_graph_dt64::dr::{Axis, Frame, MapTable, PairDir, PairPlane, TileId, Width};
use ndarray::simd::{mask_or_assign, mask_ternlog_popcount, ternlog, U64x4, U64x8};

use super::{Cube, CubeRefusal, RelId, SetExpr};

/// The most variables one body may bind.
pub const MAX_BODY_VARS: usize = 8;

/// `rel(vars[0], vars[1])`: column 0 binds `vars[0]`, column 1 binds
/// `vars[1]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Atom {
    pub rel: RelId,
    pub vars: [u8; 2],
}

/// `var ∈ set`: the semijoin of a body variable with a one-column relation
/// (a magic-set seed, a unary base, a routed unary head). The set is an
/// expression, not a mask, so it is evaluated inside the terminal that reads
/// it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Restrict {
    pub var: u8,
    pub set: SetExpr,
}

/// `vars[0], vars[1]` read from a presence plane instead of a cube relation.
/// Bit `(x, y)` of the plane is the row `(x, y)` of the operand. Nothing is
/// decoded: the terminal reads the plane's rows as it reads a relation's pair
/// plane.
#[derive(Clone, Copy, Debug)]
pub struct PresenceAtom<'a> {
    pub plane: OperandPlane<'a>,
    pub vars: [u8; 2],
}

/// The presence plane behind a [`PresenceAtom`], taken under this cube's
/// frame, over its tile.
#[derive(Clone, Copy, Debug)]
pub enum OperandPlane<'a> {
    /// A body's demanded projection, a recursive delta, the fixpoint so far.
    /// It holds one direction, so each call re-strides and transposes it into
    /// the [`BodyScratch`].
    Answer(&'a PairAnswer),
    /// A plane that holds both directions, read in place: what a
    /// [`RelationSource`](lance_graph_dt64::relation::RelationSource) lends, this
    /// cube included. A plane does not record its tile, so the lender names
    /// it. Pairs past this cube's positions are not read.
    Lent { plane: &'a PairPlane, tile: TileId },
}

impl<'a> From<&'a PairAnswer> for OperandPlane<'a> {
    fn from(answer: &'a PairAnswer) -> Self {
        OperandPlane::Answer(answer)
    }
}

/// Why a body did not run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BodyRefusal {
    /// The cube refused (frame, unknown relation, a tiled cube).
    Cube(CubeRefusal),
    /// Zero variables, or more than [`MAX_BODY_VARS`].
    Arity(usize),
    /// An atom names a variable outside `0..k`.
    VarOutOfRange { atom: usize, var: u8 },
    /// An atom names the same variable twice.
    SameVariable { atom: usize },
    /// A variable no atom names: it would range over the whole tile.
    Unused(u8),
    /// The witness count does not fit a `u64`.
    CountOverflow,
    /// A distinctness pair names one variable twice.
    SameDistinct { pair: usize },
    /// A demanded projection names one variable twice.
    SameDemand,
    /// Two answers were combined that were not taken under the same frame
    /// issue, or over different extents: their positions are not one
    /// coordinate domain.
    ForeignAnswer,
    /// A buffer the caller lent does not fit this body: `part` holds `have`
    /// elements and `need` are required. Nothing is grown.
    ScratchTooSmall {
        part: &'static str,
        need: usize,
        have: usize,
    },
}

impl From<CubeRefusal> for BodyRefusal {
    fn from(r: CubeRefusal) -> Self {
        Self::Cube(r)
    }
}

/// What [`Cube::body_answer`] returns.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BodyAnswer {
    /// Witnesses: distinct bindings of all variables.
    pub count: u64,
    /// One mask per variable over the tile's local positions.
    pub support: Vec<Vec<u64>>,
}

/// One atom as seen from one of its two variables.
#[derive(Clone, Copy, Default)]
struct Link {
    /// The atom's other variable.
    other: usize,
    /// Which lent row block: `atom * 2 + dir` (0 forward, 1 backward). The
    /// row at `other`'s bound position holds this variable's candidates.
    base: usize,
    /// That block's mean nonzero row popcount over `n`.
    sel: f64,
}

/// Words per row mask: a tile holds at most 256 positions, so one row is one
/// `U64x4`; the words past the tile's extent stay 0.
const ROW_WORDS: usize = 4;

/// Positions of one tile.
const POSITIONS: usize = ROW_WORDS * 64;

/// One mask over the tile's positions.
type Row = [u64; ROW_WORDS];

/// Every buffer a body terminal writes besides its answer. Reserved once by
/// [`Cube::body_scratch`] and lent to any number of calls: a call overwrites
/// what it reads, so what an earlier body left behind never shows, and a body
/// that does not fit is refused ([`BodyRefusal::ScratchTooSmall`]), never
/// given a larger buffer.
pub struct BodyScratch {
    /// The variables and positions the sizes below were taken for.
    k: usize,
    n: usize,
    /// Per presence operand, its rows forward then transposed.
    operands: Vec<u64>,
    /// Two per atom, grouped by variable.
    links: Vec<Link>,
    /// The row bases [`Walk::bind_leaves`] reads at its bound variable.
    at_v: Vec<usize>,
    /// Two lent row blocks per atom. Empty between calls; only its capacity
    /// is kept ([`recycle`]).
    blocks: Vec<&'static [u64]>,
    steps: Vec<Step>,
    cost: Vec<f64>,
    /// Support blocks of the walk's splits.
    arena: Vec<u64>,
    /// Intermediate masks and hop table of the semijoin sets.
    set: Vec<u64>,
    hop: Vec<u16>,
}

impl BodyScratch {
    /// Bytes a call may write here.
    pub fn bytes(&self) -> usize {
        std::mem::size_of_val(self.operands.as_slice())
            + std::mem::size_of_val(self.links.as_slice())
            + std::mem::size_of_val(self.at_v.as_slice())
            + self.blocks.capacity() * std::mem::size_of::<&[u64]>()
            + std::mem::size_of_val(self.steps.as_slice())
            + std::mem::size_of_val(self.cost.as_slice())
            + std::mem::size_of_val(self.arena.as_slice())
            + std::mem::size_of_val(self.set.as_slice())
            + std::mem::size_of_val(self.hop.as_slice())
    }
}

/// The emptied vector with its allocation kept, free of the borrow its
/// elements had. An in-place `collect` over the same element layout reuses the
/// buffer; `tests/fold_allocations.rs` turns red if it ever stops doing so.
fn recycle(mut v: Vec<&[u64]>) -> Vec<&'static [u64]> {
    v.clear();
    v.into_iter()
        .map(|_| -> &'static [u64] { unreachable!("cleared") })
        .collect()
}

/// `buf[..need]`, or the refusal that names the buffer.
fn fit<'a, T>(
    buf: &'a mut [T],
    part: &'static str,
    need: usize,
) -> Result<&'a mut [T], BodyRefusal> {
    let have = buf.len();
    buf.get_mut(..need)
        .ok_or(BodyRefusal::ScratchTooSmall { part, need, have })
}

/// A body's description, as the caller gave it.
#[derive(Clone, Copy)]
struct Body<'b> {
    atoms: &'b [Atom],
    presence: &'b [PresenceAtom<'b>],
    k: usize,
    distinct: &'b [[u8; 2]],
    restrict: &'b [Restrict],
}

/// The checks of one body over the row masks the cube lends.
struct Plan<'p> {
    n: usize,
    k: usize,
    /// Per atom and direction (`atom * 2 + dir`), the relation's pair-plane
    /// rows, lent by the cube (or the prepared operand's, lent by the
    /// scratch): [`ROW_WORDS`] words per position.
    blocks: &'p [&'p [u64]],
    proj: [Row; MAX_BODY_VARS],
    /// Variable `v`'s links are `links[start[v]..start[v + 1]]`, in atom
    /// order.
    links: &'p [Link],
    start: [usize; MAX_BODY_VARS + 1],
    /// Per variable, the variables it shares an atom with, or must differ
    /// from: a distinctness pair couples its two variables, so a split must
    /// not separate them.
    nbr: [u8; MAX_BODY_VARS],
    /// Per variable, the variables it must differ from. The constraint is
    /// against the implicit diagonal of the two axes: once the partner is
    /// bound at `p`, bit `p` is cleared from this variable's candidates.
    /// Nothing is stored for it.
    distinct: [u8; MAX_BODY_VARS],
    /// The count's step for each set of unbound variables, chosen once by
    /// [`Plan::optimize`]. That set alone names a state: a variable outside
    /// it is either bound or in another component, and one in another
    /// component touches none of it, so the bound variables that matter are
    /// the same whichever way the walk got there.
    steps: &'p mut [Step],
    /// The estimated cost of each state; negative means not yet planned.
    cost: &'p mut [f64],
}

/// What the factorized count does with one set of unbound variables.
#[derive(Clone, Copy)]
enum Step {
    /// The unbound variables fall into independent components.
    Split([u8; MAX_BODY_VARS], u8),
    /// Bind this variable next.
    Bind(u8),
}

/// The variables `0..k` as a set.
fn all_vars(k: usize) -> u8 {
    if k == 8 {
        u8::MAX
    } else {
        (1u8 << k) - 1
    }
}

/// The positions whose row holds a bit.
fn live_rows(rows: &[u64]) -> Row {
    let mut live = [0u64; ROW_WORDS];
    for (x, row) in rows.as_chunks::<ROW_WORDS>().0.iter().enumerate() {
        live[x / 64] |= u64::from(row.iter().any(|&w| w != 0)) << (x % 64);
    }
    live
}

/// `block`'s mean nonzero row popcount over its `n` rows.
fn selectivity(block: &[u64], n: usize) -> f64 {
    let (mut bits, mut live) = (0u64, 0u64);
    for row in block[..n * ROW_WORDS].as_chunks::<ROW_WORDS>().0 {
        let c: u32 = row.iter().map(|x| x.count_ones()).sum();
        bits += u64::from(c);
        live += u64::from(c > 0);
    }
    if live == 0 {
        0.0
    } else {
        bits as f64 / live as f64 / n as f64
    }
}

impl Body<'_> {
    /// Refuses a demanded variable the body does not have.
    fn check_var(&self, var: u8) -> Result<(), BodyRefusal> {
        if usize::from(var) < self.k {
            return Ok(());
        }
        Err(BodyRefusal::VarOutOfRange {
            atom: self.atoms.len() + self.presence.len(),
            var,
        })
    }

    /// Refuses two demanded variables that are not two of the body's.
    fn check_pair(&self, u: u8, v: u8) -> Result<(), BodyRefusal> {
        self.check_var(u)?;
        self.check_var(v)?;
        if u == v {
            return Err(BodyRefusal::SameDemand);
        }
        Ok(())
    }

    /// Every operand's two variables: the atoms, then the presence operands.
    fn vars(&self) -> impl Iterator<Item = [u8; 2]> + '_ {
        let atoms = self.atoms.iter().map(|a| a.vars);
        atoms.chain(self.presence.iter().map(|p| p.vars))
    }
}

/// The scratch buffers planning writes.
struct PlanBufs<'p> {
    k: usize,
    n: usize,
    links: &'p mut [Link],
    steps: &'p mut [Step],
    cost: &'p mut [f64],
    set: &'p mut [u64],
    hop: &'p mut [u16],
}

/// `dst &= src`.
#[inline]
fn and_into(dst: &mut Row, src: &Row) {
    *dst = (U64x4::from_array(*dst) & U64x4::from_array(*src)).to_array();
}

impl<'p> Plan<'p> {
    /// Row `x` of block `b`.
    #[inline]
    fn row(&self, b: usize, x: usize) -> &'p [u64] {
        &self.blocks[b][x * ROW_WORDS..(x + 1) * ROW_WORDS]
    }

    /// Variable `v`'s links.
    #[inline]
    fn links_of(&self, v: usize) -> &'p [Link] {
        &self.links[self.start[v]..self.start[v + 1]]
    }

    /// The distinctness masks of a well-formed body.
    fn check(body: Body<'_>) -> Result<[u8; MAX_BODY_VARS], BodyRefusal> {
        let k = body.k;
        if k == 0 || k > MAX_BODY_VARS {
            return Err(BodyRefusal::Arity(k));
        }
        let mut distinct = [0u8; MAX_BODY_VARS];
        for (i, &[a, b]) in body.distinct.iter().enumerate() {
            for v in [a, b] {
                if usize::from(v) >= k {
                    return Err(BodyRefusal::VarOutOfRange { atom: i, var: v });
                }
            }
            if a == b {
                return Err(BodyRefusal::SameDistinct { pair: i });
            }
            distinct[usize::from(a)] |= 1 << b;
            distinct[usize::from(b)] |= 1 << a;
        }
        let mut used = [false; MAX_BODY_VARS];
        for (i, vars) in body.vars().enumerate() {
            for v in vars {
                if usize::from(v) >= k {
                    return Err(BodyRefusal::VarOutOfRange { atom: i, var: v });
                }
                used[usize::from(v)] = true;
            }
            if vars[0] == vars[1] {
                return Err(BodyRefusal::SameVariable { atom: i });
            }
        }
        if let Some(v) = (0..k).find(|&v| !used[v]) {
            return Err(BodyRefusal::Unused(v as u8));
        }
        Ok(distinct)
    }

    /// Plan `body` over the cube's lent rows and `operands`, writing only
    /// into the lent buffers.
    fn build<'c: 'p>(
        cube: &'c Cube,
        body: Body<'c>,
        operands: &'c [u64],
        blocks: &'p mut Vec<&'c [u64]>,
        bufs: PlanBufs<'p>,
    ) -> Result<Self, BodyRefusal> {
        let distinct = Self::check(body)?;
        let (n, k) = (cube.n, body.k);
        debug_assert!(n <= ROW_WORDS * 64, "one tile is at most 256 positions");
        for (part, need, have) in [("variables", k, bufs.k), ("positions", n, bufs.n)] {
            if need > have {
                return Err(BodyRefusal::ScratchTooSmall { part, need, have });
            }
        }
        let states = 1usize << k;
        let steps = fit(bufs.steps, "steps", states)?;
        let cost = fit(bufs.cost, "cost", states)?;
        let (atoms, presence) = (body.atoms, body.presence);
        let links = fit(bufs.links, "atoms", 2 * (atoms.len() + presence.len()))?;

        let mut full = [0u64; ROW_WORDS];
        for (i, w) in full.iter_mut().enumerate() {
            let bits = n.saturating_sub(i * 64).min(64);
            *w = if bits == 64 {
                u64::MAX
            } else {
                (1u64 << bits) - 1
            };
        }
        let mut proj = [full; MAX_BODY_VARS];
        for a in atoms {
            // The relation's own plane, lent under the cube's frame: no row
            // is built here.
            let plane = cube.plane(a.rel)?;
            debug_assert_eq!(plane.words_per_row(PairDir::Forward), ROW_WORDS);
            for dir in [PairDir::Forward, PairDir::Backward] {
                blocks.push(
                    plane
                        .rows(&cube.frame, dir)
                        .map_err(|_| CubeRefusal::ForeignView)?,
                );
            }
            // Column 0 holds the rows with a bit read forward, column 1
            // those read backward.
            for (rows, &v) in blocks[blocks.len() - 2..].iter().zip(&a.vars) {
                and_into(
                    &mut proj[usize::from(v)],
                    &live_rows(&rows[..n * ROW_WORDS]),
                );
            }
        }
        // The presence operands, read the same way: a lent plane in place, an
        // answer from the copy `prepare` made, in operand order.
        let size = n * ROW_WORDS;
        let mut copies = operands.chunks(size.max(1));
        for op in presence {
            let [fwd, bwd] = match op.plane {
                OperandPlane::Answer(_) => [(); 2].map(|()| copies.next().unwrap_or_default()),
                OperandPlane::Lent { plane, .. } => {
                    let mut rows = [&[][..]; 2];
                    for (r, dir) in rows.iter_mut().zip([PairDir::Forward, PairDir::Backward]) {
                        *r = plane
                            .rows(&cube.frame, dir)
                            .map_err(|_| BodyRefusal::ForeignAnswer)?;
                    }
                    rows
                }
            };
            for (rows, &v) in [fwd, bwd].into_iter().zip(&op.vars) {
                blocks.push(rows);
                and_into(&mut proj[usize::from(v)], &live_rows(&rows[..size]));
            }
        }
        // The links, grouped by variable and in atom order within one.
        let mut start = [0usize; MAX_BODY_VARS + 1];
        for v in body.vars().flatten() {
            start[usize::from(v) + 1] += 1;
        }
        for v in 0..MAX_BODY_VARS {
            start[v + 1] += start[v];
        }
        let mut at = start;
        let mut nbr = distinct;
        for (i, [u, w]) in body.vars().enumerate() {
            let (u, w) = (usize::from(u), usize::from(w));
            // `rel(u, w)`: w's candidates are u's forward row, u's are w's
            // backward row.
            for (v, other, base) in [(w, u, i * 2), (u, w, i * 2 + 1)] {
                links[at[v]] = Link {
                    other,
                    base,
                    sel: selectivity(blocks[base], n),
                };
                at[v] += 1;
                nbr[v] |= 1 << other;
            }
        }
        // The semijoins: `proj[v] &= set`, before the walk is planned.
        let set_words = n.div_ceil(64);
        for (i, r) in body.restrict.iter().enumerate() {
            let v = usize::from(r.var);
            if v >= k {
                return Err(BodyRefusal::VarOutOfRange {
                    atom: atoms.len() + presence.len() + i,
                    var: r.var,
                });
            }
            let (words, hops) = cube.set_need(&r.set);
            let arena = fit(&mut *bufs.set, "set", words)?;
            let hop = fit(&mut *bufs.hop, "hop", hops)?;
            let mut set = [0u64; ROW_WORDS];
            cube.eval_into(&r.set, &mut set[..set_words], arena, hop)?;
            and_into(&mut proj[v], &set);
        }
        cost.fill(-1.0);
        let mut plan = Self {
            n,
            k,
            blocks,
            proj,
            links,
            start,
            nbr,
            distinct,
            steps,
            cost,
        };
        plan.optimize(all_vars(k), 0);
        Ok(plan)
    }

    /// Plan the unbound set `rem` and every set it reaches: independent
    /// components split (their costs add, their counts multiply); otherwise
    /// bind the variable minimising `candidates × (1 + cost of the rest)`,
    /// with candidates estimated as `|proj| × Π selectivity` over the atoms
    /// to bound variables. The last variable costs one popcount.
    fn optimize(&mut self, rem: u8, bound: u8) -> f64 {
        let at = usize::from(rem);
        debug_assert_eq!(
            self.touching(rem) & !bound,
            0,
            "a neighbour of {rem:#b} is neither in it nor bound"
        );
        if self.cost[at] >= 0.0 {
            return self.cost[at];
        }
        let (comps, n) = self.components(rem);
        let (step, cost) = if rem.count_ones() == 1 {
            (Step::Bind(rem.trailing_zeros() as u8), 1.0)
        } else if n > 1 {
            let c = comps[..n].iter().map(|&c| self.optimize(c, bound)).sum();
            (Step::Split(comps, n as u8), c)
        } else {
            let mut best = (usize::MAX, f64::INFINITY);
            for v in (0..self.k).filter(|&v| rem >> v & 1 == 1) {
                let proj: u32 = self.proj[v].iter().map(|x| x.count_ones()).sum();
                let mut cand = f64::from(proj);
                for l in self.links_of(v) {
                    if bound >> l.other & 1 == 1 {
                        cand *= l.sel;
                    }
                }
                let c = cand * (1.0 + self.optimize(rem & !(1 << v), bound | 1 << v));
                if c < best.1 {
                    best = (v, c);
                }
            }
            (Step::Bind(best.0 as u8), best.1)
        };
        self.steps[at] = step;
        self.cost[at] = cost;
        cost
    }

    /// The variables outside `rem` that share an atom or a distinctness pair
    /// with one inside it.
    fn touching(&self, rem: u8) -> u8 {
        (0..self.k)
            .filter(|&v| rem >> v & 1 == 1)
            .fold(0, |t, v| t | self.nbr[v])
            & !rem
    }

    /// The connected components of `rem` over atoms inside it.
    fn components(&self, rem: u8) -> ([u8; MAX_BODY_VARS], usize) {
        let mut out = [0u8; MAX_BODY_VARS];
        let (mut left, mut n) = (rem, 0);
        while left != 0 {
            let mut comp = left.isolate_lowest_one();
            loop {
                let mut grow = comp;
                let mut bits = comp;
                while bits != 0 {
                    let v = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    grow |= self.nbr[v] & rem;
                }
                if grow == comp {
                    break;
                }
                comp = grow;
            }
            out[n] = comp;
            n += 1;
            left &= !comp;
        }
        (out, n)
    }

    /// `v`'s candidates under the bound variables `bound` at `vals`.
    fn candidates(&self, v: usize, bound: u8, vals: &[usize]) -> Row {
        let mut cand = U64x4::from_array(self.proj[v]);
        for l in self.links_of(v) {
            if bound >> l.other & 1 == 1 {
                cand &= U64x4::from_slice(self.row(l.base, vals[l.other]));
            }
        }
        let mut cand = cand.to_array();
        self.clear_distinct(v, bound, vals, &mut cand);
        cand
    }

    /// Clear, from `v`'s candidates, the position of every bound variable
    /// `v` must differ from.
    #[inline]
    fn clear_distinct(&self, v: usize, bound: u8, vals: &[usize], cand: &mut [u64]) {
        let mut partners = self.distinct[v] & bound;
        while partners != 0 {
            let o = partners.trailing_zeros() as usize;
            partners &= partners - 1;
            let p = vals[o];
            cand[p / 64] &= !(1 << (p % 64));
        }
    }
}

/// The walk's state: one bound position per variable, and the caller's buffer
/// for the row bases [`Walk::bind_leaves`] reads. Candidates live in one row
/// on the stack per level.
struct Walk<'w, 'p> {
    plan: &'w Plan<'p>,
    bound: [usize; MAX_BODY_VARS],
    at_v: &'w mut [usize],
}

impl Walk<'_, '_> {
    /// Witnesses over the unbound variables `rem`, given `bound`; marks
    /// support. Independent components multiply; a component's marks are
    /// kept only when every component has a witness.
    fn count(
        &mut self,
        rem: u8,
        bound: u8,
        support: &mut [u64],
        scratch: &mut [u64],
    ) -> Result<u64, BodyRefusal> {
        if rem == 0 {
            return Ok(1);
        }
        let plan = self.plan;
        let (w, k) = (ROW_WORDS, plan.k);
        let step = plan.steps[usize::from(rem)];
        match step {
            Step::Split(comps, n) => {
                let n = usize::from(n);
                // One support block per component from the arena; the rest of
                // the arena goes to the components' own splits.
                let (parts, rest) = scratch.split_at_mut(n * k * w);
                let mut total = 1u64;
                for (comp, part) in comps[..n].iter().zip(parts.chunks_exact_mut(k * w)) {
                    part.fill(0);
                    let c = self.count(*comp, bound, part, rest)?;
                    if c == 0 {
                        return Ok(0);
                    }
                    total = total.checked_mul(c).ok_or(BodyRefusal::CountOverflow)?;
                }
                for part in parts.chunks_exact(k * w) {
                    mask_or_assign(support, part);
                }
                Ok(total)
            }
            Step::Bind(v) => {
                let v = usize::from(v);
                let cand = plan.candidates(v, bound, &self.bound);
                let bit = 1u8 << v;
                if rem == bit {
                    let c = &cand;
                    let n = mask_ternlog_popcount::<{ ternlog::AND2 }>(c, c, c);
                    if n > 0 {
                        mask_or_assign(&mut support[v * w..(v + 1) * w], c);
                    }
                    return Ok(n);
                }
                let rest = rem & !bit;
                if rest.count_ones() == 1 {
                    return self.bind_leaves(v, &cand, &[rest], bound, support);
                }
                if let Step::Split(comps, n) = plan.steps[usize::from(rest)] {
                    let n = usize::from(n);
                    if comps[..n].iter().all(|c| c.count_ones() == 1) {
                        return self.bind_leaves(v, &cand, &comps[..n], bound, support);
                    }
                }
                let mut total = 0u64;
                for (wi, &word) in cand.iter().enumerate() {
                    let mut bits = word;
                    while bits != 0 {
                        let x = wi * 64 + bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        self.bound[v] = x;
                        let sub = self.count(rem & !bit, bound | bit, support, scratch)?;
                        if sub > 0 {
                            support[v * w + x / 64] |= 1 << (x % 64);
                            total = total.checked_add(sub).ok_or(BodyRefusal::CountOverflow)?;
                        }
                    }
                }
                Ok(total)
            }
        }
    }

    /// `Σ_{x ∈ cand(v)} Π_i |cand_i(x)|` for leaves `i` that become
    /// independent once `v` is bound. Each leaf's part fixed by the outer
    /// binding is computed once; per `x` it costs one AND and one popcount
    /// against its rows at `v`.
    fn bind_leaves(
        &mut self,
        v: usize,
        cand: &[u64],
        comps: &[u8],
        bound: u8,
        support: &mut [u64],
    ) -> Result<u64, BodyRefusal> {
        let plan = self.plan;
        let w = ROW_WORDS;
        let m = comps.len();
        // Per leaf: the fixed part, and the row bases it reads at `v` (one
        // per atom between the leaf and `v`, so as many as the body repeats
        // that atom): `at_v[span[i].0..span[i].1]`.
        let mut fixed = [[0u64; 4]; MAX_BODY_VARS];
        // The caller's buffer, refilled here up to `len`; what is read depends
        // only on `comps` and `v`, never on an earlier call.
        let mut len = 0usize;
        let mut span = [(0usize, 0usize); MAX_BODY_VARS];
        let mut var = [0usize; MAX_BODY_VARS];
        for i in 0..m {
            let u = comps[i].trailing_zeros() as usize;
            var[i] = u;
            fixed[i] = plan.candidates(u, bound, &self.bound);
            let start = len;
            for l in plan.links_of(u).iter().filter(|l| l.other == v) {
                self.at_v[len] = l.base;
                len += 1;
            }
            span[i] = (start, len);
        }
        let at_v = &self.at_v[..len];
        let fixed: [U64x4; MAX_BODY_VARS] = std::array::from_fn(|i| U64x4::from_array(fixed[i]));
        let mut sup = [U64x4::splat(0); MAX_BODY_VARS];
        let mut tmp = [U64x4::splat(0); MAX_BODY_VARS];
        let mut total = 0u64;
        for (wi, &word) in cand.iter().enumerate() {
            let mut bits = word;
            'x: while bits != 0 {
                let x = wi * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let mut prod = 1u64;
                for i in 0..m {
                    let mut t = fixed[i];
                    for &base in &at_v[span[i].0..span[i].1] {
                        t &= U64x4::from_slice(plan.row(base, x));
                    }
                    if plan.distinct[var[i]] >> v & 1 == 1 {
                        let mut a = t.to_array();
                        a[x / 64] &= !(1 << (x % 64));
                        t = U64x4::from_array(a);
                    }
                    let c = t.popcnt().reduce_sum();
                    if c == 0 {
                        continue 'x;
                    }
                    tmp[i] = t;
                    prod = prod.checked_mul(c).ok_or(BodyRefusal::CountOverflow)?;
                }
                support[v * w + x / 64] |= 1 << (x % 64);
                for i in 0..m {
                    sup[i] |= tmp[i];
                }
                total = total.checked_add(prod).ok_or(BodyRefusal::CountOverflow)?;
            }
        }
        for i in 0..m {
            let u = var[i];
            mask_or_assign(&mut support[u * w..(u + 1) * w], &sup[i].to_array());
        }
        Ok(total)
    }

    /// Push each binding of the `keep` variables a witness holds, as local
    /// positions, once: the variables `keep[..at]` (`bound`) stay as they are.
    ///
    /// The variables outside `keep` are asked for one witness and never
    /// enumerated. They are asked for at every level, so a binding is only
    /// extended when it leads to a row.
    fn emit(&mut self, keep: &[u8], at: usize, bound: u8, out: &mut Vec<usize>) {
        let v = usize::from(keep[at]);
        let bound = bound | 1 << v;
        let rest = all_vars(self.plan.k) & !bound;
        // With every variable kept, the walk itself is the search.
        let asked = keep.len() < self.plan.k;
        for x in positions(&self.plan.candidates(v, bound & !(1 << v), &self.bound)) {
            self.bound[v] = x;
            if asked && !self.any(rest, bound) {
                continue;
            }
            if at + 1 == keep.len() {
                out.extend(keep.iter().map(|&v| self.bound[usize::from(v)]));
            } else {
                self.emit(keep, at + 1, bound, out);
            }
        }
    }

    /// Whether the unbound variables `rem` have a witness, given `bound`. The
    /// first one found ends the search; independent parts are searched apart.
    fn any(&mut self, rem: u8, bound: u8) -> bool {
        let plan = self.plan;
        let (comps, n) = plan.components(rem);
        comps[..n].iter().all(|&comp| {
            // The variable with the fewest candidates; one with none ends it.
            let fewest = (0..plan.k)
                .filter(|&v| comp >> v & 1 == 1)
                .map(|v| {
                    let cand = plan.candidates(v, bound, &self.bound);
                    (cand.iter().map(|w| w.count_ones()).sum::<u32>(), v, cand)
                })
                .min_by_key(|&(n, v, _)| (n, v));
            let Some((n, v, cand)) = fewest else {
                return true;
            };
            let bit = 1u8 << v;
            if n == 0 || comp == bit {
                return n > 0;
            }
            let found = positions(&cand).any(|x| {
                self.bound[v] = x;
                self.any(comp & !bit, bound | bit)
            });
            found
        })
    }
}

impl Cube {
    /// The witness count and per-variable support of a conjunctive body,
    /// with no tuple built. See the module docs for the order of checks.
    ///
    /// # Errors
    ///
    /// A [`BodyRefusal`]; a tiled cube is [`CubeRefusal::Tiled`].
    pub fn body_answer(
        &self,
        table: &MapTable,
        atoms: &[Atom],
        k: usize,
    ) -> Result<BodyAnswer, BodyRefusal> {
        self.body_answer_restricted(table, atoms, k, &[])
    }

    /// [`Cube::body_answer`] with semijoins: each [`Restrict`] keeps its
    /// variable inside its set.
    ///
    /// # Errors
    ///
    /// As [`Cube::body_answer`]; a restriction naming a variable outside
    /// `0..k` is [`BodyRefusal::VarOutOfRange`] with `atom` counting past the
    /// atoms; an unknown set is [`CubeRefusal::UnknownSet`].
    pub fn body_answer_restricted(
        &self,
        table: &MapTable,
        atoms: &[Atom],
        k: usize,
        restrict: &[Restrict],
    ) -> Result<BodyAnswer, BodyRefusal> {
        let mut scratch = self.body_scratch(k, atoms.len(), 0, restrict);
        let words = self.n.div_ceil(64);
        let vars = k.min(MAX_BODY_VARS);
        let mut flat = vec![0u64; vars * words];
        let count = self.body_answer_into(table, atoms, k, restrict, &mut scratch, &mut flat)?;
        let support = (0..vars)
            .map(|v| flat[v * words..(v + 1) * words].to_vec())
            .collect();
        Ok(BodyAnswer { count, support })
    }

    /// The buffers a body of `k` variables needs over this cube: up to `atoms`
    /// relation atoms, `operands` presence operands and the semijoins
    /// `restrict`. They serve every smaller body too, over any cube with no
    /// more positions.
    pub fn body_scratch(
        &self,
        k: usize,
        atoms: usize,
        operands: usize,
        restrict: &[Restrict],
    ) -> BodyScratch {
        let (k, n) = (k.min(MAX_BODY_VARS), self.n);
        let ends = 2 * (atoms + operands);
        let states = 1usize << k;
        let (set, hop) = restrict
            .iter()
            .map(|r| self.set_need(&r.set))
            .fold((0, 0), |a, b| (a.0.max(b.0), a.1.max(b.1)));
        BodyScratch {
            k,
            n,
            operands: vec![0; operands * 2 * n * ROW_WORDS],
            links: vec![Link::default(); ends],
            at_v: vec![0; ends],
            blocks: Vec::with_capacity(ends),
            steps: vec![Step::Bind(0); states],
            cost: vec![0.0; states],
            // One support block (`k` rows) per part of every split on the
            // walk's stack. Splitting `m` variables into `p` parts leaves at
            // most `m - p + 1` in one of them, and a bind takes one more
            // before the next split, so nested parts sum to at most `m`. A
            // walk starts with one variable bound, or with parts of two or
            // more (every variable has an atom): at most `k - 1` either way.
            arena: vec![0; k.saturating_sub(1) * k * ROW_WORDS],
            set: vec![0; set],
            hop: vec![0; hop],
        }
    }

    /// Plan `body` in `scratch` and run `f` on the plan with the walk's row
    /// base buffer and split arena.
    fn with_plan<R>(
        &self,
        body: Body<'_>,
        scratch: &mut BodyScratch,
        f: impl FnOnce(&mut Plan<'_>, &mut [usize], &mut [u64]) -> Result<R, BodyRefusal>,
    ) -> Result<R, BodyRefusal> {
        self.prepare(body.presence, &mut scratch.operands)?;
        let mut blocks: Vec<&[u64]> = std::mem::take(&mut scratch.blocks);
        let ran = Plan::build(
            self,
            body,
            &scratch.operands,
            &mut blocks,
            PlanBufs {
                k: scratch.k,
                n: scratch.n,
                links: &mut scratch.links,
                steps: &mut scratch.steps,
                cost: &mut scratch.cost,
                set: &mut scratch.set,
                hop: &mut scratch.hop,
            },
        )
        .and_then(|mut plan| f(&mut plan, &mut scratch.at_v, &mut scratch.arena));
        scratch.blocks = recycle(blocks);
        ran
    }

    /// [`Cube::body_answer_restricted`] into buffers the caller owns: the
    /// count is returned, and variable `v`'s support mask is
    /// `support[v * words..(v + 1) * words]` with `words` the positions over
    /// 64, rounded up. Allocates nothing once the relations' planes exist.
    /// `support` is written only when the body ran.
    ///
    /// # Errors
    ///
    /// As [`Cube::body_answer_restricted`];
    /// [`BodyRefusal::ScratchTooSmall`] when `scratch` was reserved for a
    /// smaller body or `support` is not `k * words` long.
    pub fn body_answer_into(
        &self,
        table: &MapTable,
        atoms: &[Atom],
        k: usize,
        restrict: &[Restrict],
        scratch: &mut BodyScratch,
        support: &mut [u64],
    ) -> Result<u64, BodyRefusal> {
        if self.tiled {
            return Err(CubeRefusal::Tiled.into());
        }
        self.check_frame(table)?;
        let body = Body {
            atoms,
            presence: &[],
            k,
            distinct: &[],
            restrict,
        };
        self.with_plan(body, scratch, |plan, at_v, arena| {
            let words = plan.n.div_ceil(64);
            if support.len() != k * words {
                return Err(BodyRefusal::ScratchTooSmall {
                    part: "support",
                    need: k * words,
                    have: support.len(),
                });
            }
            let mut rows = [0u64; MAX_BODY_VARS * ROW_WORDS];
            let mut count = 0;
            if plan.n > 0 {
                let mut walk = Walk {
                    plan,
                    bound: [0; MAX_BODY_VARS],
                    at_v,
                };
                count = walk.count(all_vars(k), 0, &mut rows[..k * ROW_WORDS], arena)?;
            }
            for v in 0..k {
                support[v * words..(v + 1) * words]
                    .copy_from_slice(&rows[v * ROW_WORDS..v * ROW_WORDS + words]);
            }
            Ok(count)
        })
    }

    /// The witnesses of a conjunctive body as global ids, `k` per witness,
    /// in local-position order: the one place this module builds rows, for
    /// a caller that downloads the answer.
    ///
    /// # Errors
    ///
    /// As [`Cube::body_answer`].
    pub fn materialize_witnesses(
        &self,
        table: &MapTable,
        atoms: &[Atom],
        k: usize,
    ) -> Result<Vec<u64>, BodyRefusal> {
        self.materialize_distinct_witnesses(table, atoms, k, &[])
    }

    /// [`Cube::materialize_witnesses`] under distinctness pairs: a witness
    /// binding both variables of a pair to one position is never emitted.
    /// The pair is cleared inside the walk, as in [`Cube::body_pair`].
    ///
    /// # Errors
    ///
    /// As [`Cube::body_answer`]; [`BodyRefusal::SameDistinct`] for a pair
    /// naming one variable twice.
    pub fn materialize_distinct_witnesses(
        &self,
        table: &MapTable,
        atoms: &[Atom],
        k: usize,
        distinct: &[[u8; 2]],
    ) -> Result<Vec<u64>, BodyRefusal> {
        self.materialize_restricted_witnesses(table, atoms, k, distinct, &[])
    }

    /// [`Cube::materialize_distinct_witnesses`] with semijoins.
    ///
    /// # Errors
    ///
    /// As [`Cube::body_answer_restricted`].
    pub fn materialize_restricted_witnesses(
        &self,
        table: &MapTable,
        atoms: &[Atom],
        k: usize,
        distinct: &[[u8; 2]],
        restrict: &[Restrict],
    ) -> Result<Vec<u64>, BodyRefusal> {
        self.materialize_witnesses_over(table, atoms, &[], k, distinct, restrict)
    }

    /// [`Cube::materialize_restricted_witnesses`] with operands read from
    /// presence planes ([`PresenceAtom`]) besides the cube relations. The
    /// edge: the witnesses as global ids, `k` per witness.
    ///
    /// # Errors
    ///
    /// As [`Cube::body_answer_restricted`]; [`BodyRefusal::ForeignAnswer`]
    /// when a plane was taken under another frame issue, from another tile
    /// or over another extent.
    pub fn materialize_witnesses_over(
        &self,
        table: &MapTable,
        atoms: &[Atom],
        presence: &[PresenceAtom<'_>],
        k: usize,
        distinct: &[[u8; 2]],
        restrict: &[Restrict],
    ) -> Result<Vec<u64>, BodyRefusal> {
        let all: [u8; MAX_BODY_VARS] = std::array::from_fn(|v| v as u8);
        let keep = all.get(..k).ok_or(BodyRefusal::Arity(k))?;
        self.materialize_kept_over(table, atoms, presence, k, distinct, restrict, keep)
    }

    /// The distinct bindings of the variables `keep`, as global ids in the
    /// order of `keep`, `keep.len()` per row: the body's witnesses projected
    /// to those variables. The others are existential. Each row is built
    /// once, however many witnesses it has, and the work follows the rows, not
    /// the witnesses.
    ///
    /// # Errors
    ///
    /// As [`Cube::materialize_witnesses_over`]; [`BodyRefusal::Arity`] when
    /// `keep` is empty, [`BodyRefusal::SameDemand`] when it names a variable
    /// twice.
    #[allow(clippy::too_many_arguments)]
    pub fn materialize_kept_over(
        &self,
        table: &MapTable,
        atoms: &[Atom],
        presence: &[PresenceAtom<'_>],
        k: usize,
        distinct: &[[u8; 2]],
        restrict: &[Restrict],
        keep: &[u8],
    ) -> Result<Vec<u64>, BodyRefusal> {
        if self.tiled {
            return Err(CubeRefusal::Tiled.into());
        }
        let map = self.map(table)?;
        let body = Body {
            atoms,
            presence,
            k,
            distinct,
            restrict,
        };
        let mut scratch = self.body_scratch(k, atoms.len(), presence.len(), restrict);
        let mut locals = Vec::new();
        self.with_plan(body, &mut scratch, |plan, at_v, _| {
            if keep.is_empty() {
                return Err(BodyRefusal::Arity(0));
            }
            let mut seen = 0u8;
            for &v in keep {
                body.check_var(v)?;
                if seen >> v & 1 == 1 {
                    return Err(BodyRefusal::SameDemand);
                }
                seen |= 1 << v;
            }
            if plan.n > 0 {
                let mut walk = Walk {
                    plan,
                    bound: [0; MAX_BODY_VARS],
                    at_v,
                };
                walk.emit(keep, 0, 0, &mut locals);
            }
            Ok(())
        })?;
        let out: Vec<u64> = locals
            .iter()
            .map(|&x| map.global(x as u8).expect("local position from intake"))
            .collect();
        let mut s = self.stats.get();
        s.rows_materialized += (out.len() / keep.len()) as u64;
        self.stats.set(s);
        Ok(out)
    }
}

/// What [`Cube::body_pair`] returns: the demanded two-column projection of a
/// body as presence over the tile's local positions. Row `x` (`words` words)
/// holds the `v` positions that occur in a witness with `u` at `x`.
///
/// The answer keeps the coordinate domain it was taken in: the frame issue,
/// as [`Closure`] reuse does, and the tile whose local positions its rows
/// index. One frame can hold several tiles of equal size, so frame and
/// extent alone do not name the domain. Two answers combine, and an answer
/// is read as an operand, only within one domain.
///
/// [`Closure`]: super::Closure
#[derive(Clone, Debug)]
pub struct PairAnswer {
    positions: usize,
    words: usize,
    rows: Vec<u64>,
    pairs: u64,
    frame: Frame,
    tile: TileId,
}

impl PairAnswer {
    /// Positions per axis: the tile's local positions at the time of the call.
    pub fn positions(&self) -> usize {
        self.positions
    }

    /// Words per row.
    pub fn words(&self) -> usize {
        self.words
    }

    /// `positions` rows of `words` words, LSB-first.
    pub fn rows(&self) -> &[u64] {
        &self.rows
    }

    /// Distinct `(u, v)` pairs: the popcount of `rows`.
    pub fn pairs(&self) -> u64 {
        self.pairs
    }

    /// Whether `(x, y)` is in the projection. A coordinate outside
    /// `0..positions` is never in it: it must not alias the padding of its
    /// row or the next row.
    pub fn contains(&self, x: usize, y: usize) -> bool {
        x < self.positions
            && y < self.positions
            && self.rows[x * self.words + y / 64] >> (y % 64) & 1 == 1
    }

    /// `self |= other` on the planes: the union of two projections over one
    /// coordinate domain. Nothing is decoded.
    ///
    /// # Errors
    ///
    /// [`BodyRefusal::ForeignAnswer`] when `other` was taken under another
    /// frame issue, from another tile or over another extent; `self` is left
    /// unchanged.
    pub fn or_assign(&mut self, other: &PairAnswer) -> Result<(), BodyRefusal> {
        if !self.same_domain(other) {
            return Err(BodyRefusal::ForeignAnswer);
        }
        mask_or_assign(&mut self.rows, &other.rows);
        self.pairs = self.rows.iter().map(|w| u64::from(w.count_ones())).sum();
        Ok(())
    }
}

impl PairAnswer {
    /// `self &= !other` on the planes: the pairs of `self` not in `other`.
    /// The semi-naive difference `delta = new ∧¬ full`. Nothing is decoded.
    ///
    /// # Errors
    ///
    /// [`BodyRefusal::ForeignAnswer`], as [`PairAnswer::or_assign`]; `self`
    /// is left unchanged.
    pub fn andnot_assign(&mut self, other: &PairAnswer) -> Result<(), BodyRefusal> {
        if !self.same_domain(other) {
            return Err(BodyRefusal::ForeignAnswer);
        }
        for (a, &b) in self.rows.iter_mut().zip(&other.rows) {
            *a &= !b;
        }
        self.pairs = self.rows.iter().map(|w| u64::from(w.count_ones())).sum();
        Ok(())
    }

    /// The empty projection over the same domain, in place.
    fn clear(&mut self) {
        self.rows.fill(0);
        self.pairs = 0;
    }

    /// Whether the projection holds no pair.
    pub fn is_empty(&self) -> bool {
        self.pairs == 0
    }

    /// The tile whose local positions the rows index.
    pub fn tile(&self) -> TileId {
        self.tile
    }

    /// Whether the answer's coordinates are positions of `tile` under the
    /// frame issue `frame`, over `positions` positions per axis.
    fn in_domain(&self, frame: &Frame, tile: TileId, positions: usize) -> bool {
        self.tile == tile && self.positions == positions && self.frame.same_issue(frame)
    }

    /// Whether `other` was taken in this answer's coordinate domain.
    fn same_domain(&self, other: &PairAnswer) -> bool {
        other.in_domain(&self.frame, self.tile, self.positions)
    }
}

impl Cube {
    /// Check that every presence operand was taken under this cube's frame
    /// issue, from its tile and over its extent, and write each
    /// [`OperandPlane::Answer`] at the walk's row stride, forward and
    /// transposed. Counted in [`CubeStats::operands_prepared`] and
    /// [`CubeStats::operand_words`]; a lent plane is neither copied nor
    /// counted.
    fn prepare(
        &self,
        presence: &[PresenceAtom<'_>],
        operands: &mut [u64],
    ) -> Result<(), BodyRefusal> {
        let n = self.n;
        let w = ROW_WORDS;
        let axis = Axis::new(Width::W256, 1);
        let here = |p: &PresenceAtom<'_>| match p.plane {
            OperandPlane::Answer(a) => a.in_domain(&self.frame, self.tile, n),
            // Its rows are lent under this cube's frame or not at all.
            OperandPlane::Lent { plane, tile } => {
                tile == self.tile && [plane.src(), plane.dst()] == [axis; 2]
            }
        };
        if !presence.iter().all(here) {
            return Err(BodyRefusal::ForeignAnswer);
        }
        let answers = || {
            presence.iter().filter_map(|p| match p.plane {
                OperandPlane::Answer(a) => Some(a),
                OperandPlane::Lent { .. } => None,
            })
        };
        let copied = answers().count();
        let size = n * w;
        let operands = fit(operands, "operands", copied * 2 * size)?;
        operands.fill(0);
        for (j, a) in answers().enumerate() {
            let (fwd, bwd) = operands[2 * j * size..(2 * j + 2) * size].split_at_mut(size);
            for x in 0..n {
                let row = &a.rows[x * a.words..(x + 1) * a.words];
                fwd[x * w..x * w + a.words].copy_from_slice(row);
                for (wi, &word) in row.iter().enumerate() {
                    let mut bits = word;
                    while bits != 0 {
                        let y = wi * 64 + bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        bwd[y * w + x / 64] |= 1 << (x % 64);
                    }
                }
            }
        }
        let mut s = self.stats.get();
        s.operands_prepared += copied as u64;
        s.operand_words += operands.len() as u64;
        self.stats.set(s);
        Ok(())
    }
}

impl Cube {
    /// The demanded projection `(u, v)` of a conjunctive body under
    /// distinctness pairs, as presence over existing coordinates: no tuple
    /// is built. For each position `x` of `u`'s candidates the walk runs with
    /// `u` bound at `x`, and row `x` is the support of `v` under that
    /// binding: `{ y : ∃ the other variables. body ∧ u = x ∧ v = y }`.
    /// Variables other than `u` and `v` are existential.
    ///
    /// # Errors
    ///
    /// As [`Cube::body_answer`]; [`BodyRefusal::SameDemand`] when `u == v`.
    pub fn body_pair(
        &self,
        table: &MapTable,
        atoms: &[Atom],
        k: usize,
        distinct: &[[u8; 2]],
        demand: [u8; 2],
    ) -> Result<PairAnswer, BodyRefusal> {
        self.body_pair_restricted(table, atoms, k, distinct, &[], demand)
    }

    /// [`Cube::body_pair`] with semijoins.
    ///
    /// # Errors
    ///
    /// As [`Cube::body_pair`] and [`Cube::body_answer_restricted`].
    pub fn body_pair_restricted(
        &self,
        table: &MapTable,
        atoms: &[Atom],
        k: usize,
        distinct: &[[u8; 2]],
        restrict: &[Restrict],
        demand: [u8; 2],
    ) -> Result<PairAnswer, BodyRefusal> {
        self.body_pair_over(table, atoms, &[], k, distinct, restrict, demand)
    }

    /// [`Cube::body_pair_restricted`] with operands read from presence
    /// planes ([`PresenceAtom`]) besides the cube relations: the step of a
    /// semi-naive fixpoint whose recursive operand is the previous delta,
    /// kept as presence over the cube's coordinates and never decoded.
    ///
    /// # Errors
    ///
    /// As [`Cube::body_pair_restricted`]; [`BodyRefusal::ForeignAnswer`]
    /// when a plane was taken under another frame issue, from another tile
    /// or over another extent.
    #[allow(clippy::too_many_arguments)]
    pub fn body_pair_over(
        &self,
        table: &MapTable,
        atoms: &[Atom],
        presence: &[PresenceAtom<'_>],
        k: usize,
        distinct: &[[u8; 2]],
        restrict: &[Restrict],
        demand: [u8; 2],
    ) -> Result<PairAnswer, BodyRefusal> {
        let mut out = self.pair_buffer()?;
        let mut scratch = self.body_scratch(k, atoms.len(), presence.len(), restrict);
        self.body_pair_into(
            table,
            atoms,
            presence,
            k,
            distinct,
            restrict,
            demand,
            &mut scratch,
            &mut out,
        )?;
        Ok(out)
    }

    /// An empty projection in this cube's coordinate domain: the buffer
    /// [`Cube::body_pair_into`] answers into.
    ///
    /// # Errors
    ///
    /// [`CubeRefusal::Tiled`] on a tiled cube, which answers no body.
    pub fn pair_buffer(&self) -> Result<PairAnswer, BodyRefusal> {
        if self.tiled {
            return Err(CubeRefusal::Tiled.into());
        }
        let words = self.n.div_ceil(64);
        Ok(PairAnswer {
            positions: self.n,
            words,
            rows: vec![0; self.n * words],
            pairs: 0,
            frame: self.frame.clone(),
            tile: self.tile,
        })
    }

    /// [`Cube::body_pair_over`] into buffers the caller owns. `out` is
    /// overwritten, never merged into; it keeps its allocation, so a fixpoint
    /// swaps two of them between rounds. Allocates nothing once the
    /// relations' planes exist.
    ///
    /// # Errors
    ///
    /// As [`Cube::body_pair_over`]; [`BodyRefusal::ForeignAnswer`] also when
    /// `out` is not a buffer of this cube's domain, and
    /// [`BodyRefusal::ScratchTooSmall`] when `scratch` was reserved for a
    /// smaller body. A refused body leaves `out` as it was. One value of
    /// `demand[0]` holds at most `256^7` bindings, so no count overflows.
    #[allow(clippy::too_many_arguments)]
    pub fn body_pair_into(
        &self,
        table: &MapTable,
        atoms: &[Atom],
        presence: &[PresenceAtom<'_>],
        k: usize,
        distinct: &[[u8; 2]],
        restrict: &[Restrict],
        [u, v]: [u8; 2],
        scratch: &mut BodyScratch,
        out: &mut PairAnswer,
    ) -> Result<(), BodyRefusal> {
        if self.tiled {
            return Err(CubeRefusal::Tiled.into());
        }
        self.check_frame(table)?;
        if !out.in_domain(&self.frame, self.tile, self.n) {
            return Err(BodyRefusal::ForeignAnswer);
        }
        let body = Body {
            atoms,
            presence,
            k,
            distinct,
            restrict,
        };
        self.with_plan(body, scratch, |plan, at_v, arena| {
            body.check_pair(u, v)?;
            out.clear();
            let ran = plan.pair_rows(usize::from(u), usize::from(v), at_v, arena, out);
            if ran.is_err() {
                out.clear();
            }
            ran
        })
    }
}

impl Cube {
    /// The witnesses of a body grouped by variable `group`: `out[x]` is how
    /// many bindings of all `k` variables have `group` at position `x`, zero
    /// where none has. The slots add up to [`BodyAnswer::count`]. Independent
    /// variables multiply; no binding a product covers is visited. A group
    /// holds at most `256^7` bindings, so a body whose whole count overflows
    /// is still answered by group. A [`Restrict`] on `group` limits which
    /// groups are looked at.
    ///
    /// Allocates nothing once the relations' planes exist.
    ///
    /// # Errors
    ///
    /// As [`Cube::body_pair_over`], with `group` for the demand;
    /// [`BodyRefusal::ScratchTooSmall`] when `scratch` was reserved for a
    /// smaller body or `out` is not one slot per position. A refused body
    /// leaves `out` as it was.
    #[allow(clippy::too_many_arguments)]
    pub fn body_group_counts_into(
        &self,
        table: &MapTable,
        atoms: &[Atom],
        presence: &[PresenceAtom<'_>],
        k: usize,
        distinct: &[[u8; 2]],
        restrict: &[Restrict],
        group: u8,
        scratch: &mut BodyScratch,
        out: &mut [u64],
    ) -> Result<(), BodyRefusal> {
        if self.tiled {
            return Err(CubeRefusal::Tiled.into());
        }
        self.check_frame(table)?;
        let body = Body {
            atoms,
            presence,
            k,
            distinct,
            restrict,
        };
        self.with_plan(body, scratch, |plan, at_v, arena| {
            body.check_var(group)?;
            if out.len() != plan.n {
                return Err(BodyRefusal::ScratchTooSmall {
                    part: "out",
                    need: plan.n,
                    have: out.len(),
                });
            }
            out.fill(0);
            plan.each_group(usize::from(group), at_v, arena, |x, c, _| out[x] = c)
        })
    }

    /// The bindings of a body counted by two of its variables: calls
    /// `sink(g, v, count)` for every pair of positions that `group` and
    /// `value` hold in a binding, `count` being how many bindings hold it, by
    /// ascending `g`, then ascending `v`. Nothing is stored.
    ///
    /// This is what an aggregate over `value` grouped by `group` needs: `sum`
    /// is `Σ value(v) · count`, `min` and `max` ask only which pairs there
    /// are. What value a position stands for is the caller's; the cube holds
    /// positions. Over one `g` the counts add up to
    /// [`Cube::body_group_counts_into`]. A pair holds at most `256^6`
    /// bindings, so no count overflows.
    ///
    /// Allocates nothing once the relations' planes exist.
    ///
    /// # Errors
    ///
    /// As [`Cube::body_group_counts_into`]; [`BodyRefusal::SameDemand`] when
    /// `group == value`. Every refusal comes before the first call.
    #[allow(clippy::too_many_arguments)]
    pub fn body_group_pair_counts(
        &self,
        table: &MapTable,
        atoms: &[Atom],
        presence: &[PresenceAtom<'_>],
        k: usize,
        distinct: &[[u8; 2]],
        restrict: &[Restrict],
        [group, value]: [u8; 2],
        scratch: &mut BodyScratch,
        sink: impl FnMut(usize, usize, u64),
    ) -> Result<(), BodyRefusal> {
        if self.tiled {
            return Err(CubeRefusal::Tiled.into());
        }
        self.check_frame(table)?;
        let body = Body {
            atoms,
            presence,
            k,
            distinct,
            restrict,
        };
        self.with_plan(body, scratch, |plan, at_v, arena| {
            body.check_pair(group, value)?;
            plan.each_pair(usize::from(group), usize::from(value), at_v, arena, sink)
        })
    }
}

impl Plan<'_> {
    /// Row `x` of the emptied `out`, for each candidate `x` of `u`: the
    /// support of `v` with `u` bound at `x`.
    fn pair_rows(
        &mut self,
        u: usize,
        v: usize,
        at_v: &mut [usize],
        arena: &mut [u64],
        out: &mut PairAnswer,
    ) -> Result<(), BodyRefusal> {
        let words = out.words;
        self.each_group(u, at_v, arena, |x, _, support| {
            let row = &support[v * ROW_WORDS..v * ROW_WORDS + words];
            out.pairs += row.iter().map(|b| u64::from(b.count_ones())).sum::<u64>();
            out.rows[x * words..(x + 1) * words].copy_from_slice(row);
        })
    }

    /// For each position `x` that `u` holds in a witness, in order: `f(x,
    /// witnesses with u at x, their support by variable)`. The variables `x`
    /// has no part in are counted once, not once per `x`.
    fn each_group(
        &mut self,
        u: usize,
        at_v: &mut [usize],
        arena: &mut [u64],
        mut f: impl FnMut(usize, u64, &[u64]),
    ) -> Result<(), BodyRefusal> {
        if self.n == 0 {
            return Ok(());
        }
        let (k, ubit) = (self.k, 1u8 << u);
        let rest = all_vars(k) & !ubit;
        let (comps, n) = self.components(rest);
        let apart = comps[..n]
            .iter()
            .filter(|&&c| self.touching(c) & ubit == 0)
            .fold(0, |a, c| a | c);
        let joined = rest & !apart;
        // The planner reached only the sets below `all_vars`; the walks here
        // start with `u` bound.
        self.optimize(apart, ubit);
        self.optimize(joined, ubit);
        let cand = self.proj[u];
        let mut walk = Walk {
            plan: self,
            bound: [0; MAX_BODY_VARS],
            at_v,
        };
        let mut always = [0u64; MAX_BODY_VARS * ROW_WORDS];
        let times = walk.count(apart, ubit, &mut always[..k * ROW_WORDS], arena)?;
        if times == 0 {
            return Ok(());
        }
        for (wi, &word) in cand.iter().enumerate() {
            let mut bits = word;
            while bits != 0 {
                let x = wi * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                walk.bound[u] = x;
                let mut support = always;
                let c = walk.count(joined, ubit, &mut support[..k * ROW_WORDS], arena)?;
                if c > 0 {
                    let c = c.checked_mul(times).ok_or(BodyRefusal::CountOverflow)?;
                    f(x, c, &support[..k * ROW_WORDS]);
                }
            }
        }
        Ok(())
    }
}

impl Plan<'_> {
    /// `f(x, y, witnesses with g at x and v at y)` for each pair of positions
    /// in a witness, in order. What `g` has no part in is counted once per
    /// position of `v`; the rest once per `g`, by [`Walk::per_end`].
    fn each_pair(
        &mut self,
        g: usize,
        v: usize,
        at_v: &mut [usize],
        arena: &mut [u64],
        mut f: impl FnMut(usize, usize, u64),
    ) -> Result<(), BodyRefusal> {
        if self.n == 0 {
            return Ok(());
        }
        let gbit = 1u8 << g;
        let rest = all_vars(self.k) & !gbit & !(1 << v);
        let (comps, n) = self.components(rest);
        let beside = comps[..n]
            .iter()
            .filter(|&&c| self.touching(c) & gbit == 0)
            .fold(0, |a, c| a | c);
        let with_g = rest & !beside;
        self.plan_ends(beside, v, gbit);
        self.plan_ends(with_g, v, gbit);
        let plan = &*self;
        let mut walk = Walk {
            plan,
            bound: [0; MAX_BODY_VARS],
            at_v,
        };
        let mut alone = [1u64; POSITIONS];
        let mut values = plan.proj[v];
        walk.per_end(beside, v, gbit, &mut values, &mut alone, arena)?;
        let mut counts = [0u64; POSITIONS];
        for x in positions(&plan.proj[g]) {
            walk.bound[g] = x;
            let mut live = plan.candidates(v, gbit, &walk.bound);
            and_into(&mut live, &values);
            for y in positions(&live) {
                counts[y] = alone[y];
            }
            walk.per_end(with_g, v, gbit, &mut live, &mut counts, arena)?;
            for y in positions(&live) {
                f(x, y, counts[y]);
            }
        }
        Ok(())
    }

    /// The one variable through which the component `c` is joined to `end`,
    /// if there is one.
    fn hinge(&self, c: u8, end: usize) -> Option<usize> {
        let at = self.nbr[end] & c;
        (at.count_ones() == 1).then(|| at.trailing_zeros() as usize)
    }

    /// The rows [`Facing`] reads for `b` beside each position of `end`.
    fn facing(&self, b: usize, end: usize) -> Facing<'_> {
        let links = self.links_of(b);
        let mut joined = links.iter().filter(|l| l.other == end);
        let first = joined.next().map(|l| self.blocks[l.base]);
        Facing {
            blocks: self.blocks,
            first,
            more: if joined.next().is_some() { links } else { &[] },
            end,
            differ: self.distinct[b] >> end & 1 == 1,
        }
    }

    /// Plan every set [`Walk::per_end`] counts for the same arguments.
    fn plan_ends(&mut self, set: u8, end: usize, gbit: u8) {
        let (comps, n) = self.components(set);
        for &c in &comps[..n] {
            match self.hinge(c, end) {
                Some(b) => self.plan_ends(c & !(1 << b), b, gbit),
                None => {
                    self.optimize(c, gbit | 1 << end);
                }
            }
        }
    }
}

impl Walk<'_, '_> {
    /// Multiply `counts[y]`, for every `y` in `live`, by the bindings of the
    /// unbound variables `set` with `end` at `y`, under the bound `gbit`; a
    /// `y` left with none leaves `live`.
    ///
    /// Independent parts multiply. A part joined to `end` through one variable
    /// `b` is counted per position of `b` first, in the same way; those counts
    /// as bit planes give `Σ_i 2^i · popcount(plane_i ∧ b's positions beside
    /// y)` for every `y`, so no binding of the part is visited per `y`.
    fn per_end(
        &mut self,
        set: u8,
        end: usize,
        gbit: u8,
        live: &mut Row,
        counts: &mut [u64; POSITIONS],
        arena: &mut [u64],
    ) -> Result<(), BodyRefusal> {
        let plan = self.plan;
        let ebit = 1u8 << end;
        // The walk marks support as it counts; nothing here reads it.
        let mut marks = [0u64; MAX_BODY_VARS * ROW_WORDS];
        let marks = &mut marks[..plan.k * ROW_WORDS];
        let (comps, n) = plan.components(set);
        for &c in &comps[..n] {
            let among = *live;
            let mut multiply = |y: usize, n: u64| -> Result<(), BodyRefusal> {
                counts[y] = counts[y].checked_mul(n).ok_or(BodyRefusal::CountOverflow)?;
                live[y / 64] &= !(u64::from(n == 0) << (y % 64));
                Ok(())
            };
            if let Some(b) = plan.hinge(c, end) {
                let mut inner = [1u64; POSITIONS];
                let mut at_b = plan.candidates(b, gbit, &self.bound);
                self.per_end(c & !(1 << b), b, gbit, &mut at_b, &mut inner, arena)?;
                // Far fewer positions of `b` than of `end`: ask only those
                // `end` positions that one of them is joined to. The factor
                // is measured (`examples/body_group_cost.rs`); any gives the
                // same counts.
                let mut asked = among;
                if 8 * size(&at_b) < size(&among) {
                    let from_b = plan.facing(end, b);
                    let beside = positions(&at_b).fold(U64x4::splat(0), |m, z| m | from_b.one(z));
                    and_into(&mut asked, &beside.to_array());
                }
                let mut planes = [[0u64; 2 * ROW_WORDS]; 64];
                let planes = count_planes(&inner, &at_b, &mut planes);
                let to_b = plan.facing(b, end);
                for y in pairs(&asked) {
                    let beside = to_b.two(y);
                    // `2·sum + popcount` from the highest plane down.
                    let sums = planes.iter().rev().fold(U64x8::splat(0), |sum, p| {
                        sum + sum + (U64x8::from_array(*p) & beside).popcnt()
                    });
                    let sums = sums.to_array();
                    for (y, sums) in [y, y + 1].into_iter().zip(sums.as_chunks::<ROW_WORDS>().0) {
                        if asked[y / 64] >> (y % 64) & 1 == 1 {
                            multiply(y, sums.iter().sum())?;
                        }
                    }
                }
                and_into(live, &asked);
            } else if plan.nbr[end] & c == 0 {
                let all = self.count(c, gbit, marks, arena)?;
                for y in positions(&among) {
                    multiply(y, all)?;
                }
            } else {
                for y in positions(&among) {
                    self.bound[end] = y;
                    let one = self.count(c, gbit | ebit, marks, arena)?;
                    multiply(y, one)?;
                }
            }
        }
        Ok(())
    }
}

/// The positions of one variable that a body allows beside each position of
/// another, `end`, by what joins the two alone.
struct Facing<'p> {
    blocks: &'p [&'p [u64]],
    /// The rows of the first atom that joins them; none when they only have
    /// to differ.
    first: Option<&'p [u64]>,
    /// The variable's links when several atoms join them, else none.
    more: &'p [Link],
    end: usize,
    /// Whether the two must differ.
    differ: bool,
}

impl Facing<'_> {
    /// Beside `y`, `y` itself included even when the two must differ: enough
    /// to say which positions are worth asking.
    #[inline]
    fn one(&self, y: usize) -> U64x4 {
        let at = |rows: &[u64]| U64x4::from_slice(&rows[y * ROW_WORDS..]);
        let first = self.first.map_or(U64x4::splat(u64::MAX), at);
        let more = self.more.iter().filter(|l| l.other == self.end);
        more.fold(first, |m, l| m & at(self.blocks[l.base]))
    }

    /// Beside `y` in the low words and beside `y + 1` in the high ones; none
    /// beside a position past the tile's extent.
    #[inline]
    fn two(&self, y: usize) -> U64x8 {
        let at = |rows: &[u64]| {
            let rows = &rows[y * ROW_WORDS..];
            if rows.len() >= 2 * ROW_WORDS {
                return U64x8::from_slice(rows);
            }
            let mut last = [0; 2 * ROW_WORDS];
            last[..ROW_WORDS].copy_from_slice(rows);
            U64x8::from_array(last)
        };
        let first = self.first.map_or(U64x8::splat(u64::MAX), at);
        let more = self.more.iter().filter(|l| l.other == self.end);
        let rows = more.fold(first, |m, l| m & at(self.blocks[l.base]));
        if !self.differ {
            return rows;
        }
        // `y` is even, so both positions lie in one word.
        let mut other = rows.to_array();
        other[y / 64] &= !(1 << (y % 64));
        other[y / 64 + ROW_WORDS] &= !(2 << (y % 64));
        U64x8::from_array(other)
    }
}

/// The counts of the positions in `at` as bit planes, lowest first, each row
/// held twice for [`Facing::two`]: one plane per bit of the largest count.
fn count_planes<'a>(
    counts: &[u64; POSITIONS],
    at: &Row,
    planes: &'a mut [[u64; 2 * ROW_WORDS]; 64],
) -> &'a [[u64; 2 * ROW_WORDS]] {
    let eights = || {
        counts
            .as_chunks()
            .0
            .iter()
            .map(|c| U64x8::from_array(*c))
            .enumerate()
    };
    // Counts outside `at` may cost an empty plane, never a wrong one.
    let any = eights().fold(U64x8::splat(0), |any, (_, c)| any | c);
    let used = 64 - any.to_array().iter().fold(0, |m, w| m | w).leading_zeros();
    let planes = &mut planes[..used as usize];
    let one = U64x8::splat(1);
    for (i, plane) in planes.iter_mut().enumerate() {
        for (w, c) in eights() {
            let set = ((c >> U64x8::splat(i as u64)) & one).cmpeq_mask(one);
            plane[w / 8] |= u64::from(set) << (w % 8 * 8);
        }
        for w in 0..ROW_WORDS {
            plane[w] &= at[w];
            plane[w + ROW_WORDS] = plane[w];
        }
    }
    planes
}

/// The even positions `y` with `y` or `y + 1` set in `row`, ascending.
fn pairs(row: &Row) -> impl Iterator<Item = usize> + '_ {
    const EVEN: u64 = 0x5555_5555_5555_5555;
    row.iter().enumerate().flat_map(|(w, &word)| {
        let mut bits = (word | word >> 1) & EVEN;
        std::iter::from_fn(move || {
            let b = (bits != 0).then(|| bits.trailing_zeros() as usize)?;
            bits &= bits - 1;
            Some(w * 64 + b)
        })
    })
}

/// How many positions are set in `row`.
fn size(row: &Row) -> u32 {
    row.iter().map(|w| w.count_ones()).sum()
}

/// The positions set in `row`, ascending.
fn positions(row: &Row) -> impl Iterator<Item = usize> + '_ {
    row.iter().enumerate().flat_map(|(w, &word)| {
        let mut bits = word;
        std::iter::from_fn(move || {
            let b = (bits != 0).then(|| bits.trailing_zeros() as usize)?;
            bits &= bits - 1;
            Some(w * 64 + b)
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use lance_graph_dt64::dr::{LocalMap, Width};

    /// A cube over the 256 ids `0..256` (local position = id) with one
    /// relation, so a plan can be built over a full tile.
    fn full_tile() -> (MapTable, Cube) {
        let ids: Vec<u64> = (0..256).collect();
        let mut t = MapTable::new(1, 1);
        t.advance(
            1,
            1,
            vec![(0, Some(LocalMap::prepare(Width::W256, &ids).unwrap()))],
        );
        let rel: Vec<(u32, u32)> = (0..256).map(|i| (i, (i + 1) % 256)).collect();
        let cube = Cube::new(&t, &t.seal(), 0, &[&rel]).unwrap();
        (t, cube)
    }

    fn atom(a: u8, b: u8) -> Atom {
        Atom {
            rel: 0,
            vars: [a, b],
        }
    }

    /// Run `f` on the plan of `atoms` under `distinct`.
    fn planned(
        cube: &Cube,
        atoms: &[Atom],
        k: usize,
        distinct: &[[u8; 2]],
        f: impl FnOnce(&Plan<'_>),
    ) {
        let body = Body {
            atoms,
            presence: &[],
            k,
            distinct,
            restrict: &[],
        };
        let mut scratch = cube.body_scratch(k, atoms.len(), 0, &[]);
        cube.with_plan(body, &mut scratch, |plan, _, _| {
            f(plan);
            Ok(())
        })
        .unwrap();
    }

    /// Variable 3 must differ from 0, 1 and 2. With 0, 1 and 2 bound at the
    /// word boundaries 63, 64 and 255, exactly those three bits are cleared.
    #[test]
    fn clear_distinct_at_word_boundaries_with_several_partners() {
        let (_t, cube) = full_tile();
        let atoms = [atom(0, 1), atom(1, 2), atom(2, 3)];
        let mut cand = [u64::MAX; 4];
        planned(&cube, &atoms, 4, &[[3, 0], [3, 1], [3, 2]], |plan| {
            plan.clear_distinct(3, 0b0111, &[63, 64, 255, 0], &mut cand);
        });
        for p in 0..256 {
            let set = cand[p / 64] >> (p % 64) & 1 == 1;
            assert_eq!(set, ![63, 64, 255].contains(&p), "position {p}");
        }
    }

    /// A partner that is not yet bound clears nothing, even if its slot
    /// holds a stale position.
    #[test]
    fn clear_distinct_ignores_unbound_partners() {
        let (_t, cube) = full_tile();
        let atoms = [atom(0, 1), atom(1, 2)];
        let mut cand = [u64::MAX; 4];
        // Only variable 1 is bound (at 64); variable 0's slot says 63.
        planned(&cube, &atoms, 3, &[[2, 0], [2, 1]], |plan| {
            plan.clear_distinct(2, 0b010, &[63, 64, 0], &mut cand);
        });
        assert_eq!(cand, [u64::MAX, !1, u64::MAX, u64::MAX]);
    }

    /// The pair is symmetric: either side, bound first, clears the other.
    #[test]
    fn clear_distinct_is_symmetric_for_the_identity() {
        let (_t, cube) = full_tile();
        let atoms = [atom(0, 1)];
        let (mut a, mut b) = ([u64::MAX; 4], [u64::MAX; 4]);
        planned(&cube, &atoms, 2, &[[0, 1]], |plan| {
            plan.clear_distinct(1, 0b01, &[255, 0], &mut a);
            plan.clear_distinct(0, 0b10, &[0, 255], &mut b);
        });
        assert_eq!(a, b);
        assert_eq!(a[3], !(1u64 << 63));
    }

    /// Every state a walk can reach, by the walk's own moves and by nothing
    /// the planner recorded: split into components, or bind any variable of
    /// a connected set. Calls `at` with each `(rem, bound)`.
    fn reach_states(plan: &Plan<'_>, rem: u8, bound: u8, at: &mut impl FnMut(u8, u8)) {
        if rem == 0 {
            return;
        }
        at(rem, bound);
        let (comps, n) = plan.components(rem);
        if n > 1 {
            for &c in &comps[..n] {
                reach_states(plan, c, bound, at);
            }
            return;
        }
        for v in (0..plan.k).filter(|&v| rem >> v & 1 == 1) {
            reach_states(plan, rem & !(1 << v), bound | 1 << v, at);
        }
    }

    /// The planner's rule for one state, evaluated from its text without a
    /// table: the variable to bind (`None`: the state splits) and the cost.
    fn by_rule(plan: &Plan<'_>, rem: u8, bound: u8) -> (Option<u8>, f64) {
        let (comps, n) = plan.components(rem);
        if rem.count_ones() == 1 {
            return (Some(rem.trailing_zeros() as u8), 1.0);
        }
        if n > 1 {
            let cost = comps[..n].iter().map(|&c| by_rule(plan, c, bound).1).sum();
            return (None, cost);
        }
        let mut best = (None, f64::INFINITY);
        for v in (0..plan.k).filter(|&v| rem >> v & 1 == 1) {
            let mut cand = f64::from(plan.proj[v].iter().map(|x| x.count_ones()).sum::<u32>());
            for l in plan
                .links_of(v)
                .iter()
                .filter(|l| bound >> l.other & 1 == 1)
            {
                cand *= l.sel;
            }
            let c = cand * (1.0 + by_rule(plan, rem & !(1 << v), bound | 1 << v).1);
            if c < best.1 {
                best = (Some(v as u8), c);
            }
        }
        best
    }

    /// FAILS IF: two ways to one unbound set leave different bound
    /// neighbours, so the set alone would not name the state; or the planned
    /// step or cost of a reached state differs from the rule applied to that
    /// very `(rem, bound)`. Bodies: chain, star, cycle, two components, a
    /// clique, a component held together by a distinctness pair only.
    #[test]
    fn an_unbound_set_names_its_state() {
        let ids: Vec<u64> = (0..256).collect();
        let mut t = MapTable::new(1, 1);
        t.advance(
            1,
            1,
            vec![(0, Some(LocalMap::prepare(Width::W256, &ids).unwrap()))],
        );
        // Relations of different density, so the costs differ.
        let rels = [3u32, 17, 90].map(|m| -> Vec<(u32, u32)> {
            (0..256)
                .flat_map(|i| (0..m).map(move |j| (i * j % 256, (i + 5 * j) % 256)))
                .collect()
        });
        let cube = Cube::new(&t, &t.seal(), 0, &[&rels[0], &rels[1], &rels[2]]).unwrap();
        let of = |edges: &[(u8, u8)]| -> Vec<Atom> {
            edges
                .iter()
                .enumerate()
                .map(|(i, &(a, b))| Atom {
                    rel: i as u32 % 3,
                    vars: [a, b],
                })
                .collect()
        };
        let clique: Vec<(u8, u8)> = (0..5)
            .flat_map(|a| (a + 1..5).map(move |b| (a, b)))
            .collect();
        type Case<'a> = (&'a [(u8, u8)], usize, &'a [[u8; 2]]);
        let cases: [Case<'_>; 6] = [
            (&[(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)], 6, &[]),
            (&[(0, 1), (2, 0), (0, 3), (4, 0), (0, 5)], 6, &[]),
            (&[(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)], 5, &[]),
            (&[(0, 1), (1, 2), (3, 4), (4, 5)], 6, &[]),
            (&clique, 5, &[]),
            (&[(0, 1), (2, 3), (3, 4)], 5, &[[1, 2]]),
        ];
        let mut met_again = 0;
        for (edges, k, distinct) in cases {
            planned(&cube, &of(edges), k, distinct, |plan| {
                let mut seen = [None::<u8>; 1 << MAX_BODY_VARS];
                let mut visit = |rem: u8, bound: u8| {
                    let near = bound & plan.touching(rem);
                    match seen[usize::from(rem)] {
                        None => {
                            seen[usize::from(rem)] = Some(near);
                            let (bind, cost) = by_rule(plan, rem, bound);
                            assert_eq!(plan.cost[usize::from(rem)], cost, "{rem:#b}");
                            match (plan.steps[usize::from(rem)], bind) {
                                (Step::Bind(a), Some(b)) => assert_eq!(a, b, "{rem:#b}"),
                                (Step::Split(..), None) => {}
                                _ => panic!("bind or split at {rem:#b}"),
                            }
                        }
                        Some(first) => {
                            assert_eq!(near, first, "bound neighbours of {rem:#b}");
                            met_again += 1;
                        }
                    }
                };
                reach_states(plan, all_vars(k), 0, &mut visit);
            });
        }
        assert!(met_again > 100, "states met more than once: {met_again}");
    }
}
