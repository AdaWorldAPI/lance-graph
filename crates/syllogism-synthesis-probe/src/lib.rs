//! Lab probe: one chain-of-thought step is one fold.
//!
//! What it tests. Premises are 64x64 relation tiles (`[u64; 64]`, bit j of
//! row i is the statement i->j), read through a thought lane W with fallback
//! to W0. The figure picks the composition: deduction is A.B, induction is
//! At.B, abduction is B.At. The conclusion's truth is an integer NAL truth
//! function of the two premise statements. The evidence roots of a conclusion
//! are the union of its premises' roots.
//!
//! Shape sources. `relcomp::compose` in
//! crates/dr-math-binding-probe/src/relcomp.rs:212 (the same OR-per-set-bit
//! composition, re-written here because that crate links egglog). The planner
//! `nars/truth.rs:75-98` (figure truth conventions). The #2245
//! reconciliation `.claude/plans/2026-11-30-cognitive-polyfill-reconciliation.md`
//! section 0, 2026-12-01 amendment (a thought step is a fold; W in scope, W0
//! fallback).
//!
//! What it is not. Not a store, not thought-git, not a LaneSource, not a CE64
//! writer. The figure is recorded beside the conclusion, never packed into
//! CE64 bits 46..49 (that meaning is unruled, D5). Multi-middle conclusions
//! are reported, never revised here.

use std::sync::Once;

/// A 64x64 relation: bit j of row i is the statement i->j.
pub type Tile = [u64; 64];

/// Disable switch: `PROBE_DISABLE` holds comma-separated guard names. A guard
/// that is switched off makes the code below behave wrongly on purpose, so a
/// test that claims to bind it must go red.
fn disabled(guard: &str) -> bool {
    static SAY: Once = Once::new();
    let on = std::env::var("PROBE_DISABLE").is_ok_and(|v| v.split(',').any(|g| g.trim() == guard));
    if on {
        SAY.call_once(|| eprintln!("DISABLE {guard} APPLIED"));
    }
    on
}

/// `out[i]` is the OR of `b[j]` over each set bit j of `a[i]`; `work` counts
/// one per set bit.
pub fn compose(a: &Tile, b: &Tile, work: &mut u64) -> Tile {
    let mut out = [0u64; 64];
    for (o, &row) in out.iter_mut().zip(a.iter()) {
        let mut bits = row;
        while bits != 0 {
            // trailing_zeros of a nonzero u64 is at most 63, so it fits usize.
            *o |= b[bits.trailing_zeros() as usize];
            bits &= bits - 1;
            *work += 1;
        }
    }
    out
}

/// Bit (i, j) moves to (j, i).
pub fn transpose(a: &Tile) -> Tile {
    let mut out = [0u64; 64];
    for (i, &row) in a.iter().enumerate() {
        for (j, o) in out.iter_mut().enumerate() {
            if (row >> j) & 1 == 1 {
                *o |= 1u64 << i;
            }
        }
    }
    out
}

/// Mask of the middle terms j with `a[i]` bit j and `b[j]` bit k.
pub fn middles(a: &Tile, b: &Tile, i: usize, k: usize) -> u64 {
    let mut mask = 0u64;
    let mut bits = a[i];
    while bits != 0 {
        // At most 63, see `compose`.
        let j = bits.trailing_zeros() as usize;
        bits &= bits - 1;
        if (b[j] >> k) & 1 == 1 {
            mask |= 1u64 << j;
        }
    }
    mask
}

/// A truth value as two codes over 255.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Truth {
    pub f: u8,
    pub c: u8,
}

const K1: u64 = 255;
const K3: u64 = 255 * 255 * 255;

/// Round half up.
fn round_div(num: u64, den: u64) -> u64 {
    (2 * num + den) / (2 * den)
}

fn code(v: u64) -> u8 {
    u8::try_from(v).unwrap_or(u8::MAX)
}

/// Confidence code of the evidence `x` (scale 255^3): 255 * x / (x + 255^3).
fn confidence(x: u64) -> u8 {
    code(round_div(K1 * x, x + K3))
}

/// f = f1 f2, c = f1 f2 c1 c2.
pub fn deduction(a: Truth, b: Truth) -> Truth {
    let f12 = u64::from(a.f) * u64::from(b.f);
    let cc = u64::from(a.c) * u64::from(b.c);
    Truth {
        f: code(round_div(f12, K1)),
        c: code(round_div(f12 * cc, K3)),
    }
}

/// f = f2, c = w / (w + 1) with w = f1 c1 c2.
pub fn induction(a: Truth, b: Truth) -> Truth {
    let x = u64::from(a.f) * u64::from(a.c) * u64::from(b.c);
    Truth {
        f: b.f,
        c: confidence(x),
    }
}

/// f = f1, c = w / (w + 1) with w = f2 c1 c2.
pub fn abduction(a: Truth, b: Truth) -> Truth {
    let x = u64::from(b.f) * u64::from(a.c) * u64::from(b.c);
    Truth {
        f: a.f,
        c: confidence(x),
    }
}

/// The syllogistic figure. Premise order is (first, second) as in the planner.
/// Deduction: S->M first, M->P second. Induction: S->G first, S->P second,
/// conclusion G->P. Abduction: P->M first, S->M second, conclusion S->P.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Figure {
    Deduction,
    Induction,
    Abduction,
}

impl Figure {
    /// The conclusion truth from the two premise statements.
    pub fn truth(self, a: Truth, b: Truth) -> Truth {
        match self {
            // Guard `truth_swap`: switched off, deduction uses the induction function.
            Figure::Deduction if disabled("truth_swap") => induction(a, b),
            Figure::Deduction => deduction(a, b),
            Figure::Induction => induction(a, b),
            Figure::Abduction => abduction(a, b),
        }
    }

    /// The left and right tiles of the composition for this figure.
    pub fn operands(self, a: &Tile, b: &Tile) -> (Tile, Tile) {
        match self {
            Figure::Deduction => (*a, *b),
            Figure::Induction => (transpose(a), *b),
            Figure::Abduction => (*b, transpose(a)),
        }
    }
}

/// A relation tile with per-statement truth and evidence roots. Truth and
/// roots are meaningful only where the tile bit is set; absent is zero.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Relation {
    pub tile: Tile,
    pub truth: Box<[[Truth; 64]; 64]>,
    pub roots: Box<[[u64; 64]; 64]>,
}

impl Relation {
    /// No statements at all.
    pub fn empty() -> Self {
        Relation {
            tile: [0; 64],
            truth: Box::new([[Truth::default(); 64]; 64]),
            roots: Box::new([[0; 64]; 64]),
        }
    }
}

/// One step's result. `single` holds the cells with exactly one middle (truth
/// computed). `multi` holds the cells with two or more middles: the
/// structural conclusion holds and is set in `rel.tile`, but its truth and
/// roots stay absent (reported, not revised).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Conclusion {
    pub figure: Figure,
    pub rel: Relation,
    pub single: Tile,
    pub multi: Tile,
    pub work: u64,
}

/// The two premise statements (truth, roots) behind the conclusion cell
/// (i, k) through the middle j, respecting the figure's orientation.
fn premises(
    figure: Figure,
    first: &Relation,
    second: &Relation,
    (i, j, k): (usize, usize, usize),
) -> ((Truth, u64), (Truth, u64)) {
    let at = |r: &Relation, x: usize, y: usize| (r.truth[x][y], r.roots[x][y]);
    match figure {
        Figure::Deduction => (at(first, i, j), at(second, j, k)),
        Figure::Induction => (at(first, j, i), at(second, j, k)),
        Figure::Abduction => (at(first, k, j), at(second, i, j)),
    }
}

/// One syllogistic step: compose the operands, then per set cell count the
/// middles. Exactly one: truth from the figure function, roots are the union
/// of the premise roots. Two or more: the cell is set in `multi` and in
/// `rel.tile`, truth and roots stay zero.
pub fn step(figure: Figure, first: &Relation, second: &Relation) -> Conclusion {
    let (x, y) = figure.operands(&first.tile, &second.tile);
    let mut work = 0u64;
    let tile = compose(&x, &y, &mut work);
    let mut rel = Relation::empty();
    rel.tile = tile;
    let mut single = [0u64; 64];
    let mut multi = [0u64; 64];
    for (i, &row) in tile.iter().enumerate() {
        let mut cells = row;
        while cells != 0 {
            // At most 63, see `compose`.
            let k = cells.trailing_zeros() as usize;
            cells &= cells - 1;
            let mids = middles(&x, &y, i, k);
            if mids.count_ones() == 1 {
                let j = mids.trailing_zeros() as usize;
                let ((t1, r1), (t2, r2)) = premises(figure, first, second, (i, j, k));
                let mut roots = r1 | r2;
                // Guard `root_inherit`: switched off, an inherited premise earns a new root.
                if disabled("root_inherit") {
                    roots |= 1u64 << 63;
                }
                rel.truth[i][k] = figure.truth(t1, t2);
                rel.roots[i][k] = roots;
                single[i] |= 1u64 << k;
            } else {
                multi[i] |= 1u64 << k;
            }
        }
    }
    Conclusion {
        figure,
        rel,
        single,
        multi,
        work,
    }
}

#[derive(Clone, Debug)]
struct Lane {
    generation: u32,
    parent: Option<u8>,
    own: Vec<(usize, Relation)>,
}

/// Lab model of "W in scope, W0 fallback": lanes 1..=63 over a shared W0 base.
/// Lane 0 is unused; it names the base itself.
pub struct Space<'a> {
    base: &'a [Relation],
    lanes: Vec<Option<Lane>>,
}

impl<'a> Space<'a> {
    pub fn new(base: &'a [Relation]) -> Self {
        Space {
            base,
            lanes: vec![None; 64],
        }
    }

    /// Open lane `w` (1..=63) over `parent` (`None` is W0). Bumps the
    /// generation and clears what the lane owned.
    pub fn branch(&mut self, w: u8, parent: Option<u8>) {
        assert!((1..=63).contains(&w), "lane out of range");
        assert!(parent != Some(w), "a lane cannot be its own parent");
        let slot = &mut self.lanes[usize::from(w)];
        let generation = slot.as_ref().map_or(1, |l| l.generation + 1);
        *slot = Some(Lane {
            generation,
            parent,
            own: Vec::new(),
        });
    }

    /// How many times lane `w` has been branched; `None` when not open.
    pub fn generation(&self, w: u8) -> Option<u32> {
        self.lanes
            .get(usize::from(w))?
            .as_ref()
            .map(|l| l.generation)
    }

    /// Write relation `rel_id` into lane `w` only.
    pub fn write(&mut self, w: u8, rel_id: usize, rel: Relation) {
        let lane = self.lanes[usize::from(w)]
            .as_mut()
            .expect("write to a lane that was not branched");
        match lane.own.iter_mut().find(|(id, _)| *id == rel_id) {
            Some(entry) => entry.1 = rel,
            None => lane.own.push((rel_id, rel)),
        }
    }

    /// Read through lane `w`: its own relation, else its parent chain, else W0.
    pub fn read(&self, w: u8, rel_id: usize) -> Option<&Relation> {
        let mut cur = w;
        // The chain is at most 63 lanes long.
        for _ in 0..64 {
            if cur == 0 {
                break;
            }
            let Some(lane) = self.lanes.get(usize::from(cur)).and_then(Option::as_ref) else {
                break;
            };
            if let Some((_, rel)) = lane.own.iter().find(|(id, _)| *id == rel_id) {
                return Some(rel);
            }
            match lane.parent {
                Some(p) => cur = p,
                None => break,
            }
        }
        // Guard `w0_fallback`: switched off, a read skips the base.
        if disabled("w0_fallback") {
            return None;
        }
        self.base.get(rel_id)
    }

    /// Close lane `w`.
    pub fn discard(&mut self, w: u8) {
        if let Some(slot) = self.lanes.get_mut(usize::from(w)) {
            *slot = None;
        }
    }
}
