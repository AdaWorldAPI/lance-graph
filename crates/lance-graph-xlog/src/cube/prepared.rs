//! A composed view folded under a method R2IL has lowered (D-COGFLOW-0 P1,
//! EXO-555; `docs/research/d-cogflow0-p1-leafwise-composition-v1.md`).
//!
//! [`Cube::bag_count_view_admitted`] admits the method but takes the reading
//! of its words from the caller (MISSING-1) and checks only their sequence.
//! [`Cube::bag_count_view_prepared`] takes the plan R2IL's `prepare` /
//! `prepare_gated` bound instead: every step's opcode is the one the lowering
//! authority resolved (polyfill position and alias, arity, `EXECUTABLE`), and
//! a `Prepared` cannot be built outside r2il. It also takes the two leaves'
//! DT64 lane bindings, one per side of the join and in join order, and checks
//! that the method's operands, targets and guard correspond to the view
//! before anything is evaluated.
//!
//! The leaf-wise reading: each leaf keeps its own ordinal register (one
//! relation, one row order, one binding); the steps and the guard are
//! realized inside that leaf's own degree program; the join is the last step,
//! the checked product over the shared coordinate (EXO-332). No leaf's rows
//! are read in another leaf's row order and no tuple is built.
//!
//! What the steps mean here. The method is three polyfill words:
//! `COUNT(Present(f_L))`, `COUNT(Present(f_R))`, `*(t0, t1)`. `f_L` must be
//! the left leaf's join column (by its binding's lane address) and `f_R` the
//! right one's. The view's join groups each count by that column, which is
//! Quack's own `GroupBy { key, Agg::Count }` → `GroupReduce { Local(key),
//! Count }` law; the same word run ungrouped by R2IL answers the marginal
//! `Σ_p count(p)`. `*` is the elementwise product, taken checked (a product
//! past `i64` is refused, never wrapped).
//!
//! Not here: self-joins (refused by name in P1: two occurrences of one
//! relation share one row-order space, so a field cannot name its
//! occurrence), three-valued guards (EXO-495), signed guards on the cube's
//! u32 code columns, a guard across leaves, and authorization (the caller's,
//! as for `borrow_all_at`).
//!
//! A guard compares a leaf's two columns with codes, so whether it keeps a
//! row depends only on the row's pair, and a repeated pair is kept or dropped
//! whole. Where the counts are read off the planes, the guard is therefore a
//! mask over the free positions at each join position, ANDed with the
//! restricting set.

use lance_graph_contract::set_algebra::{normalize, Logic, Res, SetExpr};
use lance_graph_contract::set_rules::Population;
use lance_graph_dt64::dr::{FrameRefusal, FrameStore, MapTable};
use lance_graph_dt64::{Arg, BindStore, CoordSpace, Guard, LaneBinding, LaneRefusal, RouteAt};
use lance_graph_quack::set::{lower_set, SetLowerError, SetLowered};
use lance_graph_quack::Filter;
use lance_graph_r2il::binding::Prepared;
use lance_graph_r2il::{INT_MULT, POP_COUNT};
use ndarray::simd::{checked_binary_i64, I64Op, U64x4};

use super::counts::{add_masked, row_of, ROWS};
use super::{
    check_out, directions, keep_at, Cube, CubeLanes, CubeRefusal, JoinScratch, RelId, Side, View,
    ViewFoldRefusal,
};
use crate::NativeRefusal;

/// Why [`Cube::bag_count_view_prepared`] did not evaluate: the plan, the
/// leaves or the guard do not correspond to the view. Every variant is
/// returned before any program runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PreparedRefusal {
    /// Both sides scan the same relation. Their fields share one row-order
    /// space, so a binding cannot say which occurrence a field names (P1
    /// scope restriction, not a permanent prohibition).
    SelfJoin { rel: RelId },
    /// A leaf binding failed its own re-check (`LaneBinding::check_bound`):
    /// frame, route, basis, a lane the source maps differently now (a
    /// logged edge or a refold moves the space), scope.
    Leaf { side: u8, refusal: LaneRefusal },
    /// A leaf binding is in another row order than the view's relation on
    /// that side (another cube, another relation).
    LeafSpace {
        side: u8,
        bound: CoordSpace,
        current: CoordSpace,
    },
    /// A leaf binding is for another class than the plan's method.
    LeafClass { side: u8, class: u32 },
    /// The method's population is not a bag.
    NotBag,
    /// The plan's steps are not the admitted binding's effects.
    PlanDrift,
    /// The lowered opcodes are not `POP_COUNT`, `POP_COUNT`, `INT_MULT`.
    Shape,
    /// A step's operands do not name what its position in the join order
    /// requires (step 0 the left join column's presence, step 1 the right
    /// one's, step 2 the two counts in that order).
    Operand { step: u8 },
    /// A step writes a field it may not: one the method reads, one a leaf
    /// lends, or one another step writes.
    Target { step: u8 },
    /// The plan was prepared gated but the method has no guard, or the
    /// reverse.
    Gate,
    /// A three-valued guard (EXO-495): not realized in P1.
    GuardThreeValued,
    /// The guard names a resident plane (`Sym`), which no leaf lends.
    GuardPlane,
    /// One conjunct of the guard names fields of both leaves: it can only
    /// apply after the join, and the join is the last step.
    GuardCrossLeaf,
    /// The guard names a field neither leaf binds.
    GuardUnbound { field: u16 },
    /// The guard compares a leaf field as a signed value. The cube's columns
    /// are u32 codes, so only `==` / `!=` on a code can read them.
    GuardLaneKind { field: u16 },
    /// The guard did not lower to a filter over the leaf's lanes.
    GuardLower(SetLowerError),
}

/// One leaf's guard over its relation's two columns: as a set over codes, and
/// the same set lowered to a row filter.
struct LeafGuard {
    set: SetExpr,
    filter: Filter,
}

/// A guard split by leaf, or one of the two constant answers.
enum LeafGuards {
    Split([Option<LeafGuard>; 2]),
    /// The guard keeps no row: every count is 0.
    Empty,
}

/// `e` over the leaf's relation columns: every field becomes the column its
/// binding maps it to, so two fields bound to one column both read it. A
/// signed comparison is refused here, before any program runs: the cube's
/// columns are u32 codes.
fn to_columns(e: &SetExpr, b: &LaneBinding) -> Result<SetExpr, PreparedRefusal> {
    let all = |cs: &[SetExpr]| {
        cs.iter()
            .map(|c| to_columns(c, b))
            .collect::<Result<Vec<_>, _>>()
    };
    Ok(match e {
        SetExpr::Res(Res::U32 { lane, eq, v }) => {
            let col = u8::try_from(*lane)
                .ok()
                .and_then(|f| b.addr(f))
                .ok_or(PreparedRefusal::GuardUnbound { field: *lane })?
                .lane;
            SetExpr::Res(Res::U32 {
                lane: col,
                eq: *eq,
                v: *v,
            })
        }
        SetExpr::Res(Res::I32 { lane, .. }) => {
            return Err(PreparedRefusal::GuardLaneKind { field: *lane })
        }
        SetExpr::Sym(_) => return Err(PreparedRefusal::GuardPlane),
        SetExpr::Not(c) => SetExpr::Not(Box::new(to_columns(c, b)?)),
        SetExpr::And(cs) => SetExpr::And(all(cs)?),
        SetExpr::Or(cs) => SetExpr::Or(all(cs)?),
        SetExpr::All => SetExpr::All,
        SetExpr::Empty => SetExpr::Empty,
    })
}

/// Every field a set names, or [`PreparedRefusal::GuardPlane`].
fn fields_of(e: &SetExpr, out: &mut Vec<u16>) -> Result<(), PreparedRefusal> {
    match e {
        SetExpr::Res(Res::I32 { lane, .. }) | SetExpr::Res(Res::U32 { lane, .. }) => {
            out.push(*lane)
        }
        SetExpr::Sym(_) => return Err(PreparedRefusal::GuardPlane),
        SetExpr::Not(c) => fields_of(c, out)?,
        SetExpr::And(cs) | SetExpr::Or(cs) => {
            for c in cs {
                fields_of(c, out)?;
            }
        }
        SetExpr::All | SetExpr::Empty => {}
    }
    Ok(())
}

/// The leaf a conjunct belongs to: every field it names is bound by that
/// leaf and by no other.
fn owner(conjunct: &SetExpr, leaves: [&LaneBinding; 2]) -> Result<usize, PreparedRefusal> {
    let mut named = Vec::new();
    fields_of(conjunct, &mut named)?;
    let mut owner = None;
    for lane in named {
        let field =
            u8::try_from(lane).map_err(|_| PreparedRefusal::GuardUnbound { field: lane })?;
        let side = match (leaves[0].addr(field), leaves[1].addr(field)) {
            (Some(_), None) => 0,
            (None, Some(_)) => 1,
            _ => return Err(PreparedRefusal::GuardUnbound { field: lane }),
        };
        match owner {
            None => owner = Some(side),
            Some(o) if o != side => return Err(PreparedRefusal::GuardCrossLeaf),
            Some(_) => {}
        }
    }
    // A conjunct that names no field is a constant the normal form absorbs;
    // reaching here with one is a lowering question, answered below.
    Ok(owner.unwrap_or(0))
}

/// The guard as one filter per leaf over that leaf's two relation columns.
fn split_guard(
    when: Option<&Guard>,
    leaves: [&LaneBinding; 2],
) -> Result<LeafGuards, PreparedRefusal> {
    let Some(guard) = when else {
        return Ok(LeafGuards::Split([None, None]));
    };
    if guard.logic != Logic::TwoValued {
        return Err(PreparedRefusal::GuardThreeValued);
    }
    let normal = normalize(&guard.expr);
    let conjuncts = match normal {
        SetExpr::All => return Ok(LeafGuards::Split([None, None])),
        SetExpr::Empty => return Ok(LeafGuards::Empty),
        SetExpr::And(cs) => cs,
        other => vec![other],
    };
    let mut per_leaf: [Vec<SetExpr>; 2] = [Vec::new(), Vec::new()];
    for c in conjuncts {
        let side = owner(&c, leaves)?;
        per_leaf[side].push(to_columns(&c, leaves[side])?);
    }
    let mut out: [Option<LeafGuard>; 2] = [None, None];
    for (side, cs) in per_leaf.into_iter().enumerate() {
        if cs.is_empty() {
            continue;
        }
        let set = if cs.len() == 1 {
            cs.into_iter().next().unwrap_or(SetExpr::All)
        } else {
            SetExpr::And(cs)
        };
        match lower_set(&set, Logic::TwoValued).map_err(PreparedRefusal::GuardLower)? {
            SetLowered::All => {}
            SetLowered::Empty => return Ok(LeafGuards::Empty),
            SetLowered::Filter(f) => {
                // The conjuncts already name relation columns, and column i of
                // the side's program reads relation column i. A field bound
                // past column 1 is not supplied and refuses here.
                let filter = f.two_valued(&[0, 1]).map_err(PreparedRefusal::GuardLower)?;
                out[side] = Some(LeafGuard { set, filter });
            }
        }
    }
    Ok(LeafGuards::Split(out))
}

impl Cube {
    /// Fold a composed two-leaf [`View`] under a method R2IL has lowered.
    ///
    /// `plan` is the [`Prepared`] that `lance_graph_r2il::binding::prepare`
    /// (or `prepare_gated`, for a method with a WHEN) returned for the
    /// method: its steps' opcodes are the lowering authority's, so no caller
    /// reads a word. `leaves` are the method's lane bindings over the view's
    /// two sides, in join order (left, right), each with the [`CubeLanes`]
    /// it was bound through. The plan's guard frame is the frame the caller
    /// composed under.
    ///
    /// Checked before any evaluation, in this order: the view names this
    /// cube; `frames` is the resident table's store; the plan's frame and the
    /// cube's seal are current; the view is a join of two distinct relations;
    /// each leaf binding re-checks (`check_bound`) and lies in its side's
    /// row-order space and the plan's class; `store` admits the plan's method
    /// and the plan's steps are its effects; the steps correspond to the
    /// view; the guard splits by leaf. Every check refuses by name
    /// ([`ViewFoldRefusal`], [`PreparedRefusal`]).
    ///
    /// Reuse: the two bindings say whether the leaves' lanes are still
    /// current, and nothing else. A logged edge or a refold moves the
    /// relation's space without advancing the frame, and the leaf's
    /// `check_bound` then refuses ([`PreparedRefusal::Leaf`]). A kept count
    /// vector is reusable only for the same plan's method and the same view:
    /// one pair of bindings folds both an unguarded and a guarded method,
    /// and over another restricted view, to different counts.
    ///
    /// Authorization stays the caller's, as for `borrow_all_at`.
    pub fn bag_count_view_prepared(
        &self,
        store: &BindStore,
        frames: &FrameStore,
        plan: &Prepared,
        table: &MapTable,
        view: View,
        leaves: [(&LaneBinding, &CubeLanes<'_>); 2],
    ) -> Result<Vec<i64>, ViewFoldRefusal> {
        let mut out = vec![0i64; self.n];
        let scratch = &mut JoinScratch::counts(self.n);
        self.bag_count_view_prepared_into(
            store, frames, plan, table, view, leaves, scratch, &mut out,
        )?;
        Ok(out)
    }

    /// [`Cube::bag_count_view_prepared`] into `out`, one count per position,
    /// over the caller's `scratch`. An unguarded fold allocates nothing once
    /// the lanes it reads exist. A guard allocates its expressions and, on a
    /// side counted by its rows' program, a mask of one bit per row.
    ///
    /// # Errors
    ///
    /// As [`Cube::bag_count_view_prepared`]; [`CubeRefusal::BufferSize`] when
    /// `scratch` is of a smaller cube or `out` is not exactly this cube's
    /// length. `out` is written only when every check has passed.
    // One argument per authority, as the allocating form, plus the buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn bag_count_view_prepared_into(
        &self,
        store: &BindStore,
        frames: &FrameStore,
        plan: &Prepared,
        table: &MapTable,
        view: View,
        leaves: [(&LaneBinding, &CubeLanes<'_>); 2],
        scratch: &mut JoinScratch,
        out: &mut [i64],
    ) -> Result<(), ViewFoldRefusal> {
        let refuse = ViewFoldRefusal::Prepared;
        // 1. identity, 2. residency, 3. currency: the #2327 preflight.
        self.node(view).map_err(|_| ViewFoldRefusal::ForeignView)?;
        if !frames.same_store(table.frames()) {
            return Err(ViewFoldRefusal::Frame(LaneRefusal::Frame(
                FrameRefusal::ForeignFrame,
            )));
        }
        LaneBinding::check_positions_frame(frames, &plan.guards().frame)
            .map_err(ViewFoldRefusal::Frame)?;
        frames
            .check(self.frame())
            .map_err(|e| ViewFoldRefusal::Frame(LaneRefusal::Frame(e)))?;
        self.check_frame(table).map_err(ViewFoldRefusal::Cube)?;
        // 4. the view's two sides, two distinct relations.
        let ((l, lc), (r, rc)) = self.sides(view).map_err(ViewFoldRefusal::Cube)?;
        if l.rel == r.rel {
            return Err(refuse(PreparedRefusal::SelfJoin { rel: l.rel }));
        }
        let sides: [(Side, u8); 2] = [(l, lc), (r, rc)];
        // 5. each leaf: still current, in its side's row order, the plan's class.
        let class = plan.method().class;
        for (i, ((b, src), (side, _))) in leaves.iter().zip(sides).enumerate() {
            let side_no = i as u8;
            b.check_bound(store, frames, *src).map_err(|refusal| {
                refuse(PreparedRefusal::Leaf {
                    side: side_no,
                    refusal,
                })
            })?;
            let current = self.rel_space(side.rel);
            if b.selection() != current {
                return Err(refuse(PreparedRefusal::LeafSpace {
                    side: side_no,
                    bound: b.selection(),
                    current,
                }));
            }
            if b.class() != class {
                return Err(refuse(PreparedRefusal::LeafClass {
                    side: side_no,
                    class: b.class(),
                }));
            }
        }
        let bound = [leaves[0].0, leaves[1].0];
        // 6. DT admission at the plan's captured route; the plan is the
        // admitted binding's effects. `admit` alone does not check routing,
        // and the leaves' own `check_bound` covers only the routes they were
        // bound through, which may be other positions of the same class.
        let (version, position) = plan.route();
        let binding = store
            .admit_routed(RouteAt { position, version }, plan.method())
            .map_err(ViewFoldRefusal::Method)?;
        if binding.population != Population::Bag {
            return Err(refuse(PreparedRefusal::NotBag));
        }
        let steps = plan.steps();
        if steps.len() != binding.effects.len()
            || steps
                .iter()
                .zip(&binding.effects)
                .any(|(s, e)| s.target != e.target || s.args != e.args)
        {
            return Err(refuse(PreparedRefusal::PlanDrift));
        }
        // 7. the lowered opcodes, then the order-anchored correspondence.
        if steps.len() != 3
            || steps[0].opcode != POP_COUNT
            || steps[1].opcode != POP_COUNT
            || steps[2].opcode != INT_MULT
        {
            return Err(refuse(PreparedRefusal::Shape));
        }
        for (k, (_, join_col)) in sides.iter().enumerate() {
            let ok = match steps[k].args.as_slice() {
                [Arg::Present(f)] => bound[k]
                    .addr(*f)
                    .is_some_and(|a| a.lane == u16::from(*join_col)),
                _ => false,
            };
            if !ok {
                return Err(refuse(PreparedRefusal::Operand { step: k as u8 }));
            }
        }
        let (t0, t1, t2) = (steps[0].target, steps[1].target, steps[2].target);
        if steps[2].args != [Arg::Field(t0), Arg::Field(t1)] {
            return Err(refuse(PreparedRefusal::Operand { step: 2 }));
        }
        for (k, t) in [t0, t1, t2].into_iter().enumerate() {
            let taken = binding.reads.has(t)
                || bound.iter().any(|b| b.addr(t).is_some())
                || [t0, t1, t2]
                    .iter()
                    .enumerate()
                    .any(|(j, u)| j != k && *u == t);
            if taken {
                return Err(refuse(PreparedRefusal::Target { step: k as u8 }));
            }
        }
        // 8. the caller's buffers.
        check_out(out, self.n).map_err(ViewFoldRefusal::Cube)?;
        let [a, b] = JoinScratch::sides(&mut scratch.counts, "counts", self.n)
            .map_err(ViewFoldRefusal::Cube)?;
        // 9. the guard, split by leaf.
        if plan.is_gated() != binding.when.is_some() {
            return Err(refuse(PreparedRefusal::Gate));
        }
        let guards = match split_guard(binding.when.as_ref(), bound).map_err(refuse)? {
            LeafGuards::Empty => {
                out.fill(0);
                return Ok(());
            }
            LeafGuards::Split(g) => g,
        };
        // 10. evaluate: each leaf's own degree program, then the product.
        self.guarded_degrees_into(l, lc, guards[0].as_ref(), a)
            .map_err(ViewFoldRefusal::Cube)?;
        self.guarded_degrees_into(r, rc, guards[1].as_ref(), b)
            .map_err(ViewFoldRefusal::Cube)?;
        checked_binary_i64(I64Op::Mul, a, b, out)
            .map_err(|e| ViewFoldRefusal::Cube(CubeRefusal::Native(NativeRefusal::Count(e))))
    }

    /// [`Cube::degrees_into`] with a leaf guard. Counted by the rows' program,
    /// the guard is conjoined into it; read off the count planes, it is a
    /// mask per join position, ANDed with the free column's set. A set on the
    /// join column masks the counts at their own coordinate either way.
    fn guarded_degrees_into(
        &self,
        side: Side,
        join_col: u8,
        guard: Option<&LeafGuard>,
        out: &mut [i64],
    ) -> Result<(), CubeRefusal> {
        let Some(g) = guard else {
            return self.degrees_into(side, join_col, out);
        };
        match self.free_mask(side, join_col)? {
            None => self.program_degrees_into(side, join_col, Some(&g.filter), out)?,
            Some(free) => self.guarded_planes_into(side, join_col, &g.set, free, out)?,
        }
        if let Some(m) = self.only_masks(side)?[usize::from(join_col)] {
            keep_at(m, out);
        }
        Ok(())
    }

    /// The rows at each join position `p` that `set` keeps and whose free end
    /// is in `free`: `Σ_i 2^i · popcount(plane_i[p] ∧ free ∧ set at p)`.
    fn guarded_planes_into(
        &self,
        side: Side,
        join_col: u8,
        set: &SetExpr,
        free: &[u64],
        out: &mut [i64],
    ) -> Result<(), CubeRefusal> {
        if matches!(side.bound, Some((_, None))) {
            out.fill(0);
            return Ok(());
        }
        // Refuses a tiled cube, whose sets are longer than one tile's row.
        let counts = self.counts(side.rel)?;
        out.fill(0);
        let free = match side.bound {
            None => row_of(free),
            Some((_, None)) => return Ok(()),
            Some((_, Some(v))) => row_of(free) & one(v),
        };
        let (at_join, _) = directions(join_col);
        let rows = self
            .plane(side.rel)?
            .rows(&self.frame, at_join)
            .map_err(|_| CubeRefusal::ForeignView)?;
        let kept: [U64x4; ROWS] =
            std::array::from_fn(|p| free & free_at(set, u16::from(join_col), p as u32));
        for (i, plane) in counts.planes(rows, at_join).enumerate() {
            add_masked(out, plane, i, |p| kept[p]);
        }
        Ok(())
    }
}

/// The one free position `v`; a code past the tile is no position.
fn one(v: u32) -> U64x4 {
    U64x4::from_array(std::array::from_fn(|w| {
        u64::from(v as usize / 64 == w) << (v % 64)
    }))
}

/// The free positions a leaf's guard keeps beside join position `p`.
fn free_at(set: &SetExpr, join_col: u16, p: u32) -> U64x4 {
    let every = U64x4::splat(u64::MAX);
    let all_if = |b: bool| if b { every } else { U64x4::splat(0) };
    match set {
        SetExpr::All => every,
        SetExpr::Empty => all_if(false),
        SetExpr::Res(Res::U32 { lane, eq, v }) if *lane == join_col => all_if((*v == p) == *eq),
        SetExpr::Res(Res::U32 { eq, v, .. }) => one(*v) ^ all_if(!eq),
        SetExpr::Not(c) => free_at(c, join_col, p) ^ every,
        SetExpr::And(cs) => cs.iter().fold(every, |m, c| m & free_at(c, join_col, p)),
        SetExpr::Or(cs) => cs
            .iter()
            .fold(all_if(false), |m, c| m | free_at(c, join_col, p)),
        SetExpr::Sym(_) | SetExpr::Res(Res::I32 { .. }) => {
            unreachable!("`to_columns` refuses planes and signed comparisons")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lance_graph_dt64::dr::{LocalMap, Width};

    /// A random guard over the two columns, `depth` junctions deep.
    fn guard(next: &mut impl FnMut(u32) -> u32, n: u32, depth: u32) -> SetExpr {
        let kind = if depth == 0 { next(2) } else { next(5) };
        let two = |next: &mut _| vec![guard(next, n, depth - 1), guard(next, n, depth - 1)];
        match kind {
            // Codes of the tile, and one past it.
            0 => SetExpr::eq_u32(next(2) as u16, next(n + 1)),
            1 => SetExpr::ne_u32(next(2) as u16, next(n + 1)),
            2 => SetExpr::And(two(next)),
            3 => SetExpr::Or(two(next)),
            _ => SetExpr::negated(guard(next, n, depth - 1)),
        }
    }

    fn holds(e: &SetExpr, row: [u32; 2]) -> bool {
        match e {
            SetExpr::Res(Res::U32 { lane, eq, v }) => (row[usize::from(*lane)] == *v) == *eq,
            SetExpr::And(cs) => cs.iter().all(|c| holds(c, row)),
            SetExpr::Or(cs) => cs.iter().any(|c| holds(c, row)),
            SetExpr::Not(c) => !holds(c, row),
            _ => unreachable!("not generated"),
        }
    }

    /// FAILS IF: a guard beside a set on the free column drops the set or
    /// itself, reads the wrong column or direction, counts a repeated row
    /// once, forgets a bind or a set on the join column, or sees a changed
    /// relation as it was. The oracle counts rows one by one.
    #[test]
    fn a_guard_beside_any_restriction_counts_the_rows_it_keeps() {
        let mut s = 0x6A2D_u64;
        let mut next = move |m: u32| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % u64::from(m)) as u32
        };
        // How often each case had a non-zero answer: with a free set, a join
        // set, a bind, a changed relation; and how often the guard mattered.
        let (mut seen, mut guarded) = ([0u32; 4], 0);
        for (n, rows) in [(6u32, 40), (70, 500), (256, 1500)] {
            let ids: Vec<u64> = (0..u64::from(n)).collect();
            let mut t = MapTable::new(1, 1);
            let map = LocalMap::prepare(Width::W256, &ids).unwrap();
            t.advance(1, 1, vec![(0, Some(map))]);
            let mut edges: Vec<(u32, u32)> = (0..rows).map(|_| (next(n), next(n))).collect();
            edges.extend_from_within(..rows / 2);
            let mut c = Cube::new(&t, &t.seal(), 0, &[&edges]).unwrap();
            let members: Vec<u32> = (0..n).filter(|x| x % 3 != 1).collect();
            let set = c.add_set(&t, &members).unwrap();
            for i in 0..240 {
                let changed = i >= 120;
                if changed && i % 2 == 0 {
                    let (x, y) = edges[next(edges.len() as u32) as usize];
                    c.retire_edge(&t, 0, x, y).unwrap();
                    let at = edges.iter().position(|&e| e == (x, y)).unwrap();
                    edges.swap_remove(at);
                    let e = (next(n), next(n));
                    c.add_edge(&t, 0, e.0, e.1).unwrap();
                    edges.push(e);
                }
                let join_col = next(2) as u8;
                let free = 1 - join_col;
                // A narrow bind leaves few rows, so bind to a row's value.
                let at = edges[next(edges.len() as u32) as usize];
                let bound = (i % 4 == 0).then_some([at.0, at.1][usize::from(free)]);
                let only = [next(3) != 0, next(2) == 0];
                let mut v = c.scan(0).unwrap();
                if let Some(b) = bound {
                    v = c.bind(&t, v, free, b).unwrap();
                }
                for (on, col) in only.into_iter().zip([free, join_col]) {
                    if on {
                        v = c.restrict(v, col, set).unwrap();
                    }
                }
                let j = c.join(v, join_col, v, join_col).unwrap();
                let ((side, _), _) = c.sides(j).unwrap();

                let g = guard(&mut next, n, 2);
                let leaf = match lower_set(&g, Logic::TwoValued).unwrap() {
                    // A constant never reaches the fold.
                    SetLowered::All | SetLowered::Empty => continue,
                    SetLowered::Filter(f) => LeafGuard {
                        filter: f.two_valued(&[0, 1]).unwrap(),
                        set: g.clone(),
                    },
                };
                let (mut want, mut without) = (vec![0i64; n as usize], 0);
                for &(x, y) in &edges {
                    let row = [x, y];
                    let (p, f) = (row[usize::from(join_col)], row[usize::from(free)]);
                    if bound.is_none_or(|b| f == b)
                        && (!only[0] || f % 3 != 1)
                        && (!only[1] || p % 3 != 1)
                    {
                        without += 1;
                        want[p as usize] += i64::from(holds(&g, row));
                    }
                }
                let mut out = vec![-3i64; n as usize];
                c.guarded_degrees_into(side, join_col, Some(&leaf), &mut out)
                    .unwrap();
                assert_eq!(out, want, "case {i} over {n}: {g:?}");
                let kept: i64 = want.iter().sum();
                if kept > 0 {
                    for (s, case) in
                        seen.iter_mut()
                            .zip([only[0], only[1], bound.is_some(), changed])
                    {
                        *s += u32::from(case);
                    }
                }
                guarded += u32::from(kept > 0 && kept < without);
            }
        }
        assert!(seen.iter().all(|&s| s > 60), "answered cases: {seen:?}");
        assert!(guarded > 200, "the guard dropped rows in {guarded} cases");
    }

    /// FAILS IF: a tiled cube, which holds no counts, answers or panics for a
    /// guard beside a set on the free column instead of refusing it by name.
    #[test]
    fn a_tiled_guard_beside_a_free_set_is_refused() {
        let mut t = MapTable::new(1, 1);
        let map = |at: u64| {
            let ids: Vec<u64> = (at..at + 10).collect();
            Some(LocalMap::prepare(Width::W256, &ids).unwrap())
        };
        t.advance(1, 1, vec![(0, map(0)), (1, map(100))]);
        let edges = [(1u32, 101u32), (2, 102)];
        let mut c = Cube::new_tiled(&t, &t.seal(), &[0, 1], &[&edges]).unwrap();
        let set = c.add_set(&t, &[1, 102]).unwrap();
        let set_guard = SetExpr::ne_u32(0, 5);
        let SetLowered::Filter(f) = lower_set(&set_guard, Logic::TwoValued).unwrap() else {
            panic!("not a constant");
        };
        let leaf = LeafGuard {
            filter: f.two_valued(&[0, 1]).unwrap(),
            set: set_guard,
        };
        let mut run = |bound: Option<u32>| {
            let mut v = c.scan(0).unwrap();
            if let Some(b) = bound {
                v = c.bind(&t, v, 0, b).unwrap();
            }
            let v = c.restrict(v, 0, set).unwrap();
            let j = c.join(v, 1, v, 1).unwrap();
            let ((side, _), _) = c.sides(j).unwrap();
            let mut out = vec![7i64; c.n];
            c.guarded_degrees_into(side, 1, Some(&leaf), &mut out)
                .map(|()| out)
        };
        assert_eq!(run(None), Err(CubeRefusal::Tiled));
        assert_eq!(run(Some(1)), Err(CubeRefusal::Tiled));
        // A value no tile holds has no row, tiled or not.
        assert!(run(Some(55)).unwrap().iter().all(|&x| x == 0));
    }
}
