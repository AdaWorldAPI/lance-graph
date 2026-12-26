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
//! u32 code columns, a guard on a side that is
//! also restricted on its free column, a guard across leaves, and
//! authorization (the caller's, as for `borrow_all_at`).

use lance_graph_contract::set_algebra::{normalize, Logic, Res, SetExpr};
use lance_graph_contract::set_rules::Population;
use lance_graph_dt64::dr::{FrameRefusal, FrameStore, MapTable};
use lance_graph_dt64::{Arg, BindStore, CoordSpace, Guard, LaneBinding, LaneRefusal, RouteAt};
use lance_graph_quack::set::{lower_set, SetLowerError, SetLowered};
use lance_graph_quack::Filter;
use lance_graph_r2il::binding::Prepared;
use lance_graph_r2il::{INT_MULT, POP_COUNT};
use ndarray::simd::{checked_binary_i64, I64Op};

use super::{
    check_out, keep_at, Cube, CubeLanes, CubeRefusal, JoinScratch, RelId, Side, View,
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
    /// The guarded side is also restricted on its free column, whose count
    /// is taken over aggregated multiplicities a row guard cannot reach.
    GuardWithFreeRestrict { side: u8 },
    /// The guard did not lower to a filter over the leaf's lanes.
    GuardLower(SetLowerError),
}

/// A guard split by leaf, or one of the two constant answers.
enum LeafGuards {
    Split([Option<Filter>; 2]),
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
    let mut out: [Option<Filter>; 2] = [None, None];
    for (side, cs) in per_leaf.into_iter().enumerate() {
        if cs.is_empty() {
            continue;
        }
        let expr = if cs.len() == 1 {
            cs.into_iter().next().unwrap_or(SetExpr::All)
        } else {
            SetExpr::And(cs)
        };
        match lower_set(&expr, Logic::TwoValued).map_err(PreparedRefusal::GuardLower)? {
            SetLowered::All => {}
            SetLowered::Empty => return Ok(LeafGuards::Empty),
            SetLowered::Filter(f) => {
                // The conjuncts already name relation columns, and column i of
                // the side's program reads relation column i. A field bound
                // past column 1 is not supplied and refuses here.
                out[side] = Some(f.two_valued(&[0, 1]).map_err(PreparedRefusal::GuardLower)?);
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
    /// the lanes it reads exist. A guard allocates its expressions and, in
    /// the program it is folded into, a mask of one bit per row.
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
        for (i, ((side, join_col), g)) in sides.iter().zip(&guards).enumerate() {
            let free = 1 - usize::from(*join_col);
            if g.is_some() && self.only_masks(*side).map_err(ViewFoldRefusal::Cube)?[free].is_some()
            {
                return Err(refuse(PreparedRefusal::GuardWithFreeRestrict {
                    side: i as u8,
                }));
            }
        }
        // 10. evaluate: each leaf's own degree program, then the product.
        self.guarded_degrees_into(l, lc, guards[0].as_ref(), a)
            .map_err(ViewFoldRefusal::Cube)?;
        self.guarded_degrees_into(r, rc, guards[1].as_ref(), b)
            .map_err(ViewFoldRefusal::Cube)?;
        checked_binary_i64(I64Op::Mul, a, b, out)
            .map_err(|e| ViewFoldRefusal::Cube(CubeRefusal::Native(NativeRefusal::Count(e))))
    }

    /// [`Cube::degrees_into`] with a leaf guard: the guard is conjoined into
    /// the side's own program, and a join-column restriction still masks the
    /// counts at their own coordinate afterwards. A free-column restriction
    /// together with a guard is refused before this runs.
    fn guarded_degrees_into(
        &self,
        side: Side,
        join_col: u8,
        guard: Option<&Filter>,
        out: &mut [i64],
    ) -> Result<(), CubeRefusal> {
        let Some(g) = guard else {
            return self.degrees_into(side, join_col, out);
        };
        self.program_degrees_into(side, join_col, Some(g), out)?;
        if let Some(m) = self.only_masks(side)?[usize::from(join_col)] {
            keep_at(m, out);
        }
        Ok(())
    }
}
