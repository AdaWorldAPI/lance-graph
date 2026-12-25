//! D-CAUSE-0: a chain of causal diamonds stored as its causes, and what is
//! read back from them. Lab code over existing public API.
//!
//! ```text
//!        ┌─ arm 0 ─┐      ┌─ arm 0 ─┐
//!  j0 ───┤         ├─ j1 ─┤         ├─ j2 ...   d diamonds
//!        └─ arm 1 ─┘      └─ arm 1 ─┘
//! ```
//!
//! One resident row per causal edge. `slot = 4 * stage + 2 * arm + hop` is the
//! edge's place in the mechanism; the vertices follow from it and are not
//! stored. A second row at one slot is a second occurrence.
//!
//! An observation is a fold in some algebra ([`Algebra`]): along an arm the
//! two hops combine with `and`, the two arms with `or`, the stages with `and`.
//! No derivation is built. [`Rebuild::read`] takes one value per slot from the
//! rows; [`chain`] combines them.

// Each test binary and the example use a different part of this module.
#![allow(dead_code)]

use lance_graph_contract::class_view::WideFieldMask;
use lance_graph_contract::set_algebra::{Logic, Res, SetExpr};
use lance_graph_contract::set_rules::{Population, Truth};
use lance_graph_dt64::dr::{FrameRevisions, FrameStore};
use lance_graph_dt64::{
    Arg, Guard, LaneBinding, LaneRefusal, MethodBinding, MethodId, SigRev, ValueDemand,
};
use lance_graph_mask_risc::{
    execute_into, words_for, Foreign, GroupFold, GroupKey, LaneRef, Operand, Out, Planes,
    PowerSums, Program, Scratch, Terminal,
};

use crate::constitution::call::{word, Lending, World, ANSWER};

pub const SLOT: u8 = 0;
pub const ORIGIN: u8 = 1;
pub const COST: u8 = 2;
pub const SIGN: u8 = 3;
pub const PROPERTIES: [&str; 4] = ["slot", "origin", "cost", "sign"];

/// One causal edge as a caller writes it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cause {
    pub slot: u32,
    /// Which independent source it comes from, `0..64`.
    pub origin: u32,
    pub cost: i32,
    /// `+1` drives, `-1` opposes.
    pub sign: i32,
}

/// The resident table: `identity[i] : slot, origin, cost, sign`, and presence.
pub struct Causes {
    pub slot: Vec<u32>,
    pub origin: Vec<u32>,
    pub cost: Vec<i32>,
    pub sign: Vec<i32>,
    pub present: Vec<u64>,
    revision: u64,
    pub frames: FrameStore,
}

impl Causes {
    pub fn new(rows: impl IntoIterator<Item = Cause>) -> Self {
        let mut t = Causes {
            slot: vec![],
            origin: vec![],
            cost: vec![],
            sign: vec![],
            present: vec![],
            revision: 1,
            frames: FrameStore::new(FrameRevisions {
                source: 1,
                relation_map: 1,
                coordinates: 1,
            }),
        };
        for c in rows {
            t.slot.push(c.slot);
            t.origin.push(c.origin);
            t.cost.push(c.cost);
            t.sign.push(c.sign);
        }
        let n = t.slot.len();
        t.present = vec![u64::MAX; words_for(n)];
        if !n.is_multiple_of(64) {
            *t.present.last_mut().unwrap() = (1 << (n % 64)) - 1;
        }
        t
    }

    pub fn len(&self) -> usize {
        self.slot.len()
    }

    pub fn is_present(&self, i: usize) -> bool {
        self.present[i / 64] >> (i % 64) & 1 == 1
    }

    /// One presence bit; every write moves the frame.
    pub fn set_present(&mut self, i: usize, on: bool) {
        let bit = 1 << (i % 64);
        if on {
            self.present[i / 64] |= bit;
        } else {
            self.present[i / 64] &= !bit;
        }
        self.revision += 1;
        self.frames.advance(FrameRevisions {
            source: self.revision,
            relation_map: 1,
            coordinates: 1,
        });
    }

    pub fn withdraw_origin(&mut self, origin: u32) {
        for i in 0..self.len() {
            if self.origin[i] == origin {
                self.set_present(i, false);
            }
        }
    }

    pub fn lent<'a>(&'a self, w: &World) -> Lending<'a> {
        w.lending(
            vec![
                LaneRef::U32(&self.slot),
                LaneRef::U32(&self.origin),
                LaneRef::I32(&self.cost),
                LaneRef::I32(&self.sign),
            ],
            &self.present,
            &self.frames,
        )
    }

    /// Bytes of the lanes and the presence plane.
    pub fn resident_bytes(&self) -> usize {
        self.len() * 16 + self.present.len() * 8
    }
}

pub const fn slot(stage: usize, arm: usize, hop: usize) -> u32 {
    (4 * stage + 2 * arm + hop) as u32
}

/// The two vertices of a slot: junctions are `3 * stage`, the middles between
/// them `3 * stage + 1 + arm`.
pub fn ends(slot: u32) -> (u32, u32) {
    let (stage, arm, hop) = (slot / 4, slot / 2 % 2, slot % 2);
    let middle = 3 * stage + 1 + arm;
    if hop == 0 {
        (3 * stage, middle)
    } else {
        (middle, 3 * stage + 3)
    }
}

// ---------------------------------------------------------------- algebras

/// `or` over alternatives, `and` along a derivation. `NONE` is no derivation,
/// `DONE` the empty one.
pub trait Algebra: Copy + PartialEq + core::fmt::Debug {
    const NONE: Self;
    const DONE: Self;
    fn or(self, o: Self) -> Self;
    fn and(self, o: Self) -> Self;
}

/// Combine one value per slot over the stages. Two values of state.
pub fn chain<A: Algebra>(edge: &[A]) -> A {
    let (stages, rest) = edge.as_chunks::<4>();
    assert!(rest.is_empty(), "four edges per stage");
    stages
        .iter()
        .fold(A::DONE, |sofar, e| sofar.and(diamond(e)))
}

pub fn diamond<A: Algebra>(e: &[A; 4]) -> A {
    e[0].and(e[1]).or(e[2].and(e[3]))
}

/// Is there a derivation?
impl Algebra for bool {
    const NONE: Self = false;
    const DONE: Self = true;
    fn or(self, o: Self) -> Self {
        self | o
    }
    fn and(self, o: Self) -> Self {
        self & o
    }
}

/// How many derivations?
impl Algebra for u64 {
    const NONE: Self = 0;
    const DONE: Self = 1;
    fn or(self, o: Self) -> Self {
        self.checked_add(o).expect("fits u64")
    }
    fn and(self, o: Self) -> Self {
        self.checked_mul(o).expect("fits u64")
    }
}

/// What do they add up to when opposing causes cancel?
impl Algebra for i64 {
    const NONE: Self = 0;
    const DONE: Self = 1;
    fn or(self, o: Self) -> Self {
        self.checked_add(o).expect("fits i64")
    }
    fn and(self, o: Self) -> Self {
        self.checked_mul(o).expect("fits i64")
    }
}

/// Count, sum and sum of squares of the derivations' total costs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Moments {
    pub n: i128,
    pub sum: i128,
    pub squares: i128,
}

impl Algebra for Moments {
    const NONE: Self = Moments {
        n: 0,
        sum: 0,
        squares: 0,
    };
    const DONE: Self = Moments {
        n: 1,
        sum: 0,
        squares: 0,
    };
    fn or(self, o: Self) -> Self {
        Moments {
            n: self.n + o.n,
            sum: self.sum + o.sum,
            squares: self.squares + o.squares,
        }
    }
    fn and(self, o: Self) -> Self {
        Moments {
            n: self.n * o.n,
            sum: self.sum * o.n + self.n * o.sum,
            squares: self.squares * o.n + 2 * self.sum * o.sum + self.n * o.squares,
        }
    }
}

/// The cheapest derivation's cost.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cheapest(pub Option<i64>);

impl Algebra for Cheapest {
    const NONE: Self = Cheapest(None);
    const DONE: Self = Cheapest(Some(0));
    fn or(self, o: Self) -> Self {
        Cheapest(match (self.0, o.0) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        })
    }
    fn and(self, o: Self) -> Self {
        Cheapest(self.0.zip(o.0).map(|(a, b)| a + b))
    }
}

/// The origins some derivation uses, and those every derivation needs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Origins {
    pub any: u64,
    pub every: u64,
}

impl Origins {
    pub const fn of(origin: u32) -> Self {
        Origins {
            any: 1 << origin,
            every: 1 << origin,
        }
    }
    fn is_none(self) -> bool {
        self == Self::NONE
    }
}

impl Algebra for Origins {
    const NONE: Self = Origins { any: 0, every: !0 };
    const DONE: Self = Origins { any: 0, every: 0 };
    fn or(self, o: Self) -> Self {
        Origins {
            any: self.any | o.any,
            every: self.every & o.every,
        }
    }
    fn and(self, o: Self) -> Self {
        if self.is_none() || o.is_none() {
            return Self::NONE;
        }
        Origins {
            any: self.any | o.any,
            every: self.every | o.every,
        }
    }
}

// ------------------------------------------------------- reading the causes

/// Everything read back from the rows. No field needed a derivation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Observation {
    pub exists: bool,
    pub count: u64,
    pub influence: i64,
    pub moments: Moments,
    pub cheapest: Cheapest,
    pub origins: Origins,
}

/// One value per slot and algebra. Allocated once; [`Rebuild::read`] and
/// [`Rebuild::observe`] allocate nothing.
pub struct Rebuild {
    n: Vec<i64>,
    sign: Vec<i64>,
    pub count: Vec<u64>,
    pub influence: Vec<i64>,
    power: Vec<PowerSums>,
    pub moments: Vec<Moments>,
    pub cheapest: Vec<Cheapest>,
    pub origins: Vec<Origins>,
    programs: [Program; 3],
    scratch: Scratch<'static>,
}

pub fn all_fields() -> WideFieldMask {
    WideFieldMask::from_positions(&[SLOT, ORIGIN, COST, SIGN])
}

impl Rebuild {
    pub fn new(stages: usize, rows: usize) -> Self {
        let (s, mask) = (4 * stages, Operand::Plane(0));
        let program = |terminal| Program {
            ops: vec![],
            terminal,
            scratch_slots: 0,
        };
        let programs = [
            program(Terminal::GroupReduce {
                mask,
                key: GroupKey::Lane(SLOT.into()),
                fold: GroupFold::Count,
            }),
            program(Terminal::GroupSumI32 {
                mask,
                key: SLOT.into(),
                val: SIGN.into(),
            }),
            program(Terminal::GroupPowerSumsI32 {
                mask,
                key: GroupKey::Lane(SLOT.into()),
                val: COST.into(),
            }),
        ];
        Rebuild {
            n: vec![0; s],
            sign: vec![0; s],
            count: vec![0; s],
            influence: vec![0; s],
            power: vec![PowerSums::default(); s],
            moments: vec![Moments::NONE; s],
            cheapest: vec![Cheapest::NONE; s],
            origins: vec![Origins::NONE; s],
            scratch: Scratch::for_program(&programs[0], rows).unwrap(),
            programs,
        }
    }

    /// One value per slot, from the lanes the class lends under presence.
    /// Three shipped group folds; origins and minima are folded here, because
    /// no terminal ORs a set per group.
    pub fn read(
        &mut self,
        w: &World,
        b: &LaneBinding,
        source: &Lending<'_>,
        frames: &FrameStore,
    ) -> Result<(), LaneRefusal> {
        let mut lanes = [LaneRef::U32(&[]); 4];
        let mut present: &[u64] = &[];
        for item in b.borrow_all_present_bound(&w.store, frames, source)? {
            let (field, lane, plane) = item?;
            lanes[usize::from(field)] = lane;
            present = plane;
        }
        let planes = Planes {
            n_rows: source.rows,
            masks: &[present],
            lanes: &lanes,
        };
        let [count, sign, power] = &self.programs;
        let mut go = |p, out| {
            execute_into(p, &planes, &Foreign::NONE, &mut self.scratch, out).unwrap();
        };
        go(count, Out::I64(&mut self.n));
        go(sign, Out::I64(&mut self.sign));
        go(power, Out::PowerSums(&mut self.power));
        for (i, p) in self.power.iter().enumerate() {
            self.count[i] = self.n[i] as u64;
            self.influence[i] = self.sign[i];
            self.moments[i] = Moments {
                n: p.n.into(),
                sum: p.sum.into(),
                squares: p.sum_sq as i128,
            };
        }

        self.cheapest.fill(Cheapest::NONE);
        self.origins.fill(Origins::NONE);
        let [LaneRef::U32(slot), LaneRef::U32(origin), LaneRef::I32(cost), _] = lanes else {
            unreachable!("the class's lanes")
        };
        for (at, &word) in present.iter().enumerate() {
            let mut bits = word;
            while bits != 0 {
                let i = at * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let s = slot[i] as usize;
                self.cheapest[s] = self.cheapest[s].or(Cheapest(Some(cost[i].into())));
                self.origins[s] = self.origins[s].or(Origins::of(origin[i]));
            }
        }
        Ok(())
    }

    pub fn observe(&self) -> Observation {
        let origins = chain(&self.origins);
        Observation {
            exists: !origins.is_none(),
            count: chain(&self.count),
            influence: chain(&self.influence),
            moments: chain(&self.moments),
            cheapest: chain(&self.cheapest),
            origins,
        }
    }
}

/// Bind, read and observe once.
pub fn observe(w: &World, t: &Causes, stages: usize) -> Observation {
    let source = t.lent(w);
    let b = w.bind(&source, &all_fields()).unwrap();
    let mut r = Rebuild::new(stages, t.len());
    r.read(w, &b, &source, &t.frames).unwrap();
    r.observe()
}

// ------------------------------------------------------ registered methods

#[derive(Clone, Copy, PartialEq)]
pub enum Ask {
    Exists,
    Count,
    Influence,
}

/// The same fold as a registered method, over the stages `from..to`. Each
/// diamond is `(e0 * e1) + (e2 * e3)`; every step overwrites the same few
/// fields, so the words grow with the edges and the fields do not.
///
/// The WHEN names the demanded slots: a row outside the demand does not take
/// part in the DO, and an absent row is UNKNOWN.
pub fn method(id: u32, ask: Ask, from: usize, to: usize) -> MethodBinding {
    const MASK: u8 = 4;
    const E: u8 = 5; // ..=8, one per edge of the current diamond
    let f = Arg::Field;
    let (or, and) = match ask {
        Ask::Exists => ("OR", "AND"),
        _ => ("+", "*"),
    };
    let mut effects = vec![word(ANSWER, "+", vec![Arg::Const(1), Arg::Const(0)])];
    for stage in from..to {
        for e in 0..4u8 {
            let at = 4 * stage as i64 + i64::from(e);
            effects.push(word(MASK, "=", vec![f(SLOT), Arg::Const(at)]));
            effects.push(match ask {
                Ask::Exists => word(E + e, "ANY", vec![f(MASK)]),
                Ask::Count => word(E + e, "COUNT", vec![f(MASK)]),
                Ask::Influence => word(E + e, "SUM", vec![f(MASK), f(SIGN)]),
            });
        }
        effects.push(word(E, and, vec![f(E), f(E + 1)]));
        effects.push(word(E + 2, and, vec![f(E + 2), f(E + 3)]));
        effects.push(word(E, or, vec![f(E), f(E + 2)]));
        effects.push(word(ANSWER, and, vec![f(ANSWER), f(E)]));
    }
    let demand = SetExpr::Or(
        (4 * from as u32..4 * to as u32)
            .map(|v| {
                SetExpr::Res(Res::U32 {
                    lane: SLOT.into(),
                    eq: true,
                    v,
                })
            })
            .collect(),
    );
    let reads = if ask == Ask::Influence {
        WideFieldMask::from_positions(&[SLOT, SIGN])
    } else {
        WideFieldMask::from_positions(&[SLOT])
    };
    MethodBinding {
        id: MethodId(id),
        sig_rev: SigRev(1),
        name: format!("diamonds {from}..{to}"),
        on: reads.clone(),
        when: Some(Guard::new(demand, Logic::Kleene)),
        reads,
        effects,
        population: Population::Bag,
        truth: Truth::TwoValued,
        demand: ValueDemand::Values,
    }
}

pub fn world(methods: Vec<MethodBinding>) -> World {
    World::register(&PROPERTIES, methods).unwrap()
}

// -------------------------------------------------------- the full data

/// Visit every derivation as its row numbers, one at a time. This is what the
/// other side of this module never does.
pub fn every_derivation(t: &Causes, stages: usize, visit: &mut impl FnMut(&[usize])) {
    fn go(
        t: &Causes,
        stage: usize,
        stages: usize,
        path: &mut Vec<usize>,
        visit: &mut impl FnMut(&[usize]),
    ) {
        if stage == stages {
            return visit(path);
        }
        let at = |s: u32| (0..t.len()).filter(move |&i| t.is_present(i) && t.slot[i] == s);
        for arm in 0..2 {
            for a in at(slot(stage, arm, 0)) {
                for b in at(slot(stage, arm, 1)) {
                    path.extend([a, b]);
                    go(t, stage + 1, stages, path, visit);
                    path.truncate(path.len() - 2);
                }
            }
        }
    }
    go(t, 0, stages, &mut Vec::new(), visit);
}

/// [`Observation`] from the full data.
pub fn enumerate(t: &Causes, stages: usize) -> Observation {
    let mut o = Observation {
        exists: false,
        count: 0,
        influence: 0,
        moments: Moments::NONE,
        cheapest: Cheapest(None),
        origins: Origins::NONE,
    };
    every_derivation(t, stages, &mut |rows| {
        let cost: i64 = rows.iter().map(|&i| i64::from(t.cost[i])).sum();
        let sign: i64 = rows.iter().map(|&i| i64::from(t.sign[i])).product();
        let used = rows.iter().fold(0u64, |s, &i| s | 1 << t.origin[i]);
        o.exists = true;
        o.count += 1;
        o.influence += sign;
        o.moments.n += 1;
        o.moments.sum += i128::from(cost);
        o.moments.squares += i128::from(cost) * i128::from(cost);
        o.cheapest.0 = Some(o.cheapest.0.map_or(cost, |c| c.min(cost)));
        o.origins.any |= used;
        o.origins.every &= used;
    });
    o
}

/// A small deterministic generator (SplitMix64).
pub struct Rng(pub u64);

impl Rng {
    pub fn below(&mut self, n: u64) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (z ^ (z >> 31)) % n
    }
}

/// Every edge of `stages` diamonds once, from the mechanism's own law.
pub fn law(stages: usize, cause: impl Fn(u32) -> Cause) -> Vec<Cause> {
    (0..4 * stages as u32).map(cause).collect()
}

pub fn plain(slot: u32) -> Cause {
    Cause {
        slot,
        origin: slot % 64,
        cost: 1,
        sign: 1,
    }
}
