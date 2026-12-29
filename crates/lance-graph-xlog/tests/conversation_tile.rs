//! The three questions of `conversation.rs` over a full tile: 65,536 turns,
//! 64 properties, 64 thoughts at once.
//!
//! There a turn, a person and a claim each took one of a tile's 256 names.
//! Here a turn is an address, `(conversation, turn in it)`, 256 x 256, and what
//! it is about is participation:
//!
//! - A property is one presence plane over the addresses: this turn takes part
//!   in "said by Ben", in "about the rain". 64 properties, 64 planes.
//! - A thought is one bit of a word. Thought 0 believes everybody; thoughts
//!   1..=63 each leave out other people. Whether a turn takes part in a
//!   thought follows from who said it and is not stored.
//! - A reason is `CausalEdge64` words: subject the claim needed, predicate the
//!   reason, object the claim given, `W` the thought it belongs to, 0 for all.
//!
//! Who is responsible for what:
//!
//! | | here |
//! |---|---|
//! | DR, the mapping | `MapTable`: where a person, a topic or a claim has its position, as a dimension table says it |
//! | DT, the types | the `ClassView`: which field stands at which position |
//! | DT, the behaviour | `BindStore`: ON the talk DO `F###`, in polyfill words over `Arg::Present` |
//!
//! No turn is ever put on a list. A question reads the planes where they lie
//! and writes one frame of fixed size, which the next question writes over.
//!
//! The class and `F###` numbers are the lab's and not minted.

use causal_edge::CausalEdge64;
use lance_graph_contract::class_view::{ClassId, ClassView, WideFieldMask};
use lance_graph_contract::ontology::{DisplayTemplate, FieldRef};
use lance_graph_contract::set_rules::{Population, Truth};
use lance_graph_dt64::dr::{Axis, Focus, Guards, LocalMap, MapTable, PairDir, PairPlane};
use lance_graph_dt64::dr::{Scope, TileId, Width};
use lance_graph_dt64::{
    AlgebraRef, Arg, BindStore, ClassSchema, Effect, Extent, MethodBinding, MethodId, SchemaRev,
    SigRev, ValueDemand,
};
use lance_graph_mask_risc::Planes;
use lance_graph_r2il::binding::{
    prepare, ExecPermit, FieldLanes, FieldPresence, R2ilLens, Resolution,
};
use lance_graph_r2il::binding_native::{
    prepare_native_present, run_native, NativePlan, NativeScratch,
};
use lance_graph_r2il::polyfill::{
    polyfill_arities, position_of, HARDCODED, POLYFILL, POLYFILL_LENS,
};
use lance_graph_xlog::cube::{BodyScratch, Cube, OperandPlane, PresenceAtom};

/// The tile both address axes are mapped by: conversations, and turns in one.
const TILE: TileId = 3;
/// The tile the properties are mapped by.
const PROPERTY: TileId = 4;
const SIDE: usize = 256;
const TURNS: usize = SIDE * SIDE;

const PROPERTIES: usize = 64;
const PEOPLE: usize = 8;
const TOPICS: usize = 8;
const GRADES: usize = 8;
const FEW: usize = 4;
const CLAIMS: usize = 32;

/// What a property is, by name. Its position is DR's to say.
fn id(kind: u64, i: usize) -> u64 {
    1_000 * kind + 7 * i as u64
}
fn person(i: usize) -> u64 {
    id(1, i)
}
fn topic(i: usize) -> u64 {
    id(2, i)
}
fn situation(i: usize) -> u64 {
    id(3, i)
}
fn way(i: usize) -> u64 {
    id(4, i)
}
fn grade(i: usize) -> u64 {
    id(5, i)
}
fn claim(i: usize) -> u64 {
    id(6, i)
}

/// ON the talk DO: count the turns about a topic, per person.
const SPOKE: u32 = 0x7F0E_F001;
/// ON the talk DO: count the answers in a situation and way, per grade.
const GRADED: u32 = 0x7F0E_F002;
/// ON the talk DO: count the turns that state a claim, per person.
const STATED: u32 = 0x7F0E_F003;

const REV: SchemaRev = SchemaRev(1);
const NOW: (Focus, Scope) = (Focus { revision: 1 }, Scope { id: 9 });
/// Behind the properties, the fields a method computes in.
const GIVEN: u8 = 64;
const BOTH: u8 = 65;
const COUNT: u8 = 66;
/// How many counts one method leaves: one per person, or per grade.
const COUNTS: usize = 8;
const FIELDS: usize = COUNT as usize + COUNTS;

/// The people a thought may leave out: 2^6 choices, one for each thought.
const DOUBTED: usize = 6;

/// Whether thought `t` believes person `p`.
fn believes(t: usize, p: usize) -> bool {
    p >= DOUBTED || t >> p & 1 == 0
}

/// The fields of the talk, in the order DR gives the properties.
struct View {
    fields: Vec<FieldRef>,
    words: Vec<FieldRef>,
}

impl ClassView for View {
    fn fields(&self, class: ClassId) -> &[FieldRef] {
        if class == HARDCODED {
            &self.words
        } else {
            &[]
        }
    }
    fn lens_fields(&self, lens: u32) -> Option<&[FieldRef]> {
        match lens {
            POLYFILL_LENS => Some(&self.words),
            SPOKE | GRADED | STATED => Some(&self.fields),
            _ => None,
        }
    }
    fn template(&self, _class: ClassId) -> DisplayTemplate {
        DisplayTemplate::Card
    }
    fn dolce_category_id(&self, _class: ClassId) -> u8 {
        0
    }
}

fn word(target: u8, name: &str, args: Vec<Arg>) -> Effect {
    let algebra = AlgebraRef {
        lens: POLYFILL_LENS,
        word: position_of(name).unwrap(),
    };
    Effect {
        target,
        algebra,
        args,
    }
}

/// DO: of the turns that take part in all of `given`, how many take part in
/// each of `per`. It needs no value of any turn, only who takes part.
fn count_per(no: u32, given: &[u8], per: [u8; COUNTS]) -> MethodBinding {
    let mut effects = Vec::new();
    for (i, &p) in per.iter().enumerate() {
        // A mask ends with the count that reads it, so each count starts anew.
        let from = match *given {
            [a] => Arg::Present(a),
            [a, b] => {
                effects.push(word(GIVEN, "AND", vec![Arg::Present(a), Arg::Present(b)]));
                Arg::Field(GIVEN)
            }
            _ => panic!("one or two"),
        };
        effects.push(word(BOTH, "AND", vec![from, Arg::Present(p)]));
        effects.push(word(COUNT + i as u8, "COUNT", vec![Arg::Field(BOTH)]));
    }
    let reads = WideFieldMask::from_positions(&[given, &per].concat());
    MethodBinding {
        id: MethodId(no),
        sig_rev: SigRev(1),
        name: format!("{given:?} per {per:?}"),
        on: reads.clone(),
        when: None,
        reads,
        effects,
        population: Population::Bag,
        truth: Truth::TwoValued,
        demand: ValueDemand::MapOnly,
    }
}

struct Tile {
    t: MapTable,
    store: BindStore,
    /// The registered methods, made ready once: spoke, graded, stated.
    ready: [Vec<NativePlan>; 3],
    /// Holds no relation; it reads the same planes.
    cube: Cube,
    planes: Vec<PairPlane>,
    reasons: Vec<CausalEdge64>,
}

/// Everything a question writes. Its size does not depend on what is found.
struct Frame {
    scratch: NativeScratch,
    body: BodyScratch,
    per_conversation: Vec<u64>,
    /// Per property that is a claim, the thoughts it holds in.
    held: [u64; PROPERTIES],
    /// Per reason, the thoughts it fires in.
    fires: [u64; 256],
}

impl Tile {
    fn new() -> Self {
        // DR: the mapping.
        let sides: Vec<u64> = (0..SIDE as u64).map(|x| 500_000 + 3 * x).collect();
        let mut names: Vec<u64> = (0..PEOPLE).map(person).collect();
        names.extend((0..TOPICS).map(topic));
        names.extend((0..FEW).flat_map(|i| [situation(i), way(i)]));
        names.extend((0..GRADES).map(grade));
        names.extend((0..CLAIMS).map(claim));
        let mut t = MapTable::new(1, 1);
        let map = |w, ids: &[u64]| Some(LocalMap::prepare(w, ids).unwrap());
        t.advance(
            1,
            1,
            vec![
                (TILE, map(Width::W256, &sides)),
                (PROPERTY, map(Width::W64, &names)),
            ],
        );
        let at = |id| position(&t, id);

        // DT: the types. A field is named after what DR put at its position.
        let mut fields: Vec<FieldRef> = (0..PROPERTIES as u8)
            .map(|p| t.map(&t.seal(), PROPERTY).unwrap().global(p).unwrap())
            .map(|id| FieldRef::new(format!("lab:talk/{id}"), id.to_string()))
            .collect();
        fields.extend((PROPERTIES..FIELDS).map(|i| FieldRef::new(format!("lab:t{i}"), "t")));
        let words = POLYFILL
            .iter()
            .map(|w| FieldRef::new(format!("lab:polyfill/{}", w.aliases[0]), w.aliases[0]))
            .collect();
        let view = View { fields, words };

        // DT: the behaviour.
        let people = std::array::from_fn(|p| at(person(p)));
        let grades = std::array::from_fn(|g| at(grade(g)));
        let methods = [
            (0..TOPICS)
                .map(|x| count_per(x as u32, &[at(topic(x))], people))
                .collect(),
            (0..FEW * FEW)
                .map(|n| (n, [at(situation(n / FEW)), at(way(n % FEW))]))
                .map(|(n, given)| count_per(n as u32, &given, grades))
                .collect(),
            (0..CLAIMS)
                .map(|c| count_per(c as u32, &[at(claim(c))], people))
                .collect::<Vec<_>>(),
        ];
        let mut store = BindStore::new();
        store
            .declare_algebra(POLYFILL_LENS, REV, Extent::DR64_CUBE, polyfill_arities())
            .unwrap();
        let schema = ClassSchema {
            schema_rev: REV,
            field_count: FIELDS,
            // 65,536 addresses, 256 properties, 64 predicates.
            extent: Extent::DR256_GLOBAL_X64,
        };
        let cube = Cube::new(&t, &t.seal(), TILE, &[]).unwrap();
        let axis = Axis::new(Width::W256, 1);
        let planes = (0..PROPERTIES)
            .map(|_| PairPlane::new(cube.frame(), axis, axis))
            .collect();
        let mut tile = Tile {
            t,
            store: BindStore::new(),
            ready: Default::default(),
            cube,
            planes,
            reasons: Vec::new(),
        };
        for (n, (class, methods)) in [SPOKE, GRADED, STATED].into_iter().zip(methods).enumerate() {
            let route = n as u16;
            let count = methods.len() as u32;
            store.register(&view, class, schema, methods).unwrap();
            let version = store.route(route, class).unwrap();
            tile.ready[n] = (0..count)
                .map(|no| tile.make_ready(&store, &view, class, no, (version, route)))
                .collect();
        }
        tile.store = store;
        tile
    }

    fn make_ready(
        &self,
        store: &BindStore,
        view: &View,
        class: u32,
        no: u32,
        route: (lance_graph_dt64::RouteVersion, u16),
    ) -> NativePlan {
        let frames = self.t.frames();
        let method = store.method_ref(class, MethodId(no)).unwrap();
        let guards = Guards {
            frame: frames.seal(),
            focus: NOW.0,
            scope: NOW.1,
        };
        let lens = R2ilLens {
            lens: POLYFILL_LENS,
            schema_rev: REV,
        };
        let how = Resolution {
            method: &method,
            schema_rev: REV,
            route,
            guards: &guards,
        };
        let plan = prepare(store, view, lens, &how, frames, NOW).unwrap();
        // A property's plane stands at the property's position.
        let own: Vec<Option<u16>> = (0..PROPERTIES as u16).map(Some).collect();
        let present = FieldPresence { planes: &own };
        let fields = FieldLanes { lanes: &[] };
        let masks = self.masks();
        prepare_native_present(&plan, store, frames, NOW, fields, present, &over(&masks)).unwrap()
    }

    fn frame(&self) -> Frame {
        let plans = self.ready.iter().flatten();
        let widest = plans.max_by_key(|p| p.scratch_words()).unwrap();
        Frame {
            scratch: NativeScratch::for_plan(widest),
            body: self.cube.body_scratch(2, 0, 2, &[]),
            per_conversation: vec![0; SIDE],
            held: [0; PROPERTIES],
            fires: [0; 256],
        }
    }

    fn put(&mut self, turn: usize, id: u64) {
        let p = usize::from(position(&self.t, id));
        self.planes[p].insert(turn / SIDE, turn % SIDE).unwrap();
    }

    /// `needs` together give `gives`, in thought `w` or, for 0, in all.
    fn reason(&mut self, no: u8, needs: &[usize], gives: usize, w: u8) {
        for &n in needs {
            let mut e = CausalEdge64::ZERO.with_w_slot(w);
            e.set_s_idx(position(&self.t, claim(n)));
            e.set_p_idx(no);
            e.set_o_idx(position(&self.t, claim(gives)));
            self.reasons.push(e);
        }
    }

    /// The planes, each the 65,536 addresses in a row, lent under the frame.
    fn masks(&self) -> [&[u64]; PROPERTIES] {
        let frame = self.cube.frame();
        std::array::from_fn(|p| self.planes[p].rows(frame, PairDir::Forward).unwrap())
    }

    // ------------------------------------------------------------ questions

    /// Call a registered method.
    fn call(&self, f: &mut Frame, plan: &NativePlan) -> [u64; COUNTS] {
        let permit = ExecPermit {
            methods: vec![plan.method().clone()],
        };
        let (masks, frames) = (self.masks(), self.t.frames());
        let done = run_native(
            plan,
            &self.store,
            frames,
            NOW,
            &permit,
            &over(&masks),
            &mut f.scratch,
        )
        .unwrap();
        assert_eq!(done.values().len(), COUNTS);
        std::array::from_fn(|i| done.values()[i].1 as u64)
    }

    /// The turns that take part in both, per conversation: the cube over the
    /// planes the methods read.
    fn in_conversations(&self, f: &mut Frame, a: u64, b: u64) {
        let both = [a, b].map(|id| PresenceAtom {
            plane: OperandPlane::Lent {
                plane: &self.planes[usize::from(position(&self.t, id))],
                tile: TILE,
            },
            vars: [0, 1],
        });
        let (scratch, out) = (&mut f.body, &mut f.per_conversation);
        self.cube
            .body_group_counts_into(&self.t, &[], &both, 2, &[], &[], 0, scratch, out)
            .unwrap();
    }

    /// Bit `a * FEW + b`: in this situation an answer in way `a` was graded
    /// above one in way `b`. An answer has one grade, so they are two answers.
    fn better(&self, f: &mut Frame, situation: usize) -> u16 {
        let grades: [u32; FEW] = std::array::from_fn(|w| {
            let counts = self.call(f, &self.ready[1][situation * FEW + w]);
            (0..GRADES).fold(0, |m, g| m | u32::from(counts[g] > 0) << g)
        });
        let mut out = 0;
        for (a, &x) in grades.iter().enumerate() {
            for (b, &y) in grades.iter().enumerate() {
                let above = x != 0 && y != 0 && x.ilog2() > y.trailing_zeros();
                out |= u16::from(above) << (a * FEW + b);
            }
        }
        out
    }

    /// Which claims hold in which thoughts, all 64 thoughts at once.
    fn think(&self, f: &mut Frame) {
        // Whom a thought believes, turned: per person, the thoughts.
        let trust: [u64; PEOPLE] =
            std::array::from_fn(|p| (0..64).fold(0, |m, t| m | u64::from(believes(t, p)) << t));
        f.held = [0; PROPERTIES];
        for (c, stated) in self.ready[2].iter().enumerate() {
            let by = self.call(f, stated);
            let at = usize::from(position(&self.t, claim(c)));
            for (thoughts, _) in trust.iter().zip(by).filter(|(_, n)| *n > 0) {
                f.held[at] |= thoughts;
            }
        }
        // Only what is carried is ever added, so claims that give each other
        // start from nothing.
        loop {
            let before = f.held;
            f.fires = [u64::MAX; 256];
            for e in &self.reasons {
                let takes_part = match e.w_slot() {
                    0 => u64::MAX,
                    w => 1 << w,
                };
                f.fires[usize::from(e.p_idx())] &= takes_part & f.held[usize::from(e.s_idx())];
            }
            for e in &self.reasons {
                f.held[usize::from(e.o_idx())] |= f.fires[usize::from(e.p_idx())];
            }
            if f.held == before {
                return;
            }
        }
    }

    /// The thoughts each claim holds in.
    fn claims(&self, f: &Frame) -> [u64; CLAIMS] {
        std::array::from_fn(|c| f.held[usize::from(position(&self.t, claim(c)))])
    }
}

/// DR's answer: where this property stands.
fn position(t: &MapTable, id: u64) -> u8 {
    t.map(&t.seal(), PROPERTY).unwrap().local(id).unwrap()
}

fn over<'a>(masks: &'a [&'a [u64]]) -> Planes<'a> {
    Planes {
        n_rows: TURNS,
        masks,
        lanes: &[],
    }
}

/// The thoughts a claim falls in: it holds in thought 0 and not there.
fn falls(held: u64) -> u64 {
    if held & 1 == 1 {
        !held
    } else {
        0
    }
}

// ---------------------------------------------------------------- the talk

/// What the reference knows of a turn.
#[derive(Clone, Copy)]
struct Turn {
    person: usize,
    topics: [usize; 2],
    claim: Option<usize>,
    /// Situation, way, grade.
    answer: Option<(usize, usize, usize)>,
}

struct Reason {
    needs: Vec<usize>,
    gives: usize,
    w: u8,
}

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
}

/// Every address is a turn. Two claims in three are stated by one to three
/// people, the rest by nobody.
fn talk(g: &mut Rng) -> (Vec<Turn>, Vec<Reason>, Tile) {
    let speakers: Vec<Vec<usize>> = (0..CLAIMS)
        .map(|c| match c % 3 {
            0 => Vec::new(),
            _ => (0..1 + g.below(3)).map(|_| g.below(PEOPLE)).collect(),
        })
        .collect();
    let turns: Vec<Turn> = (0..TURNS)
        .map(|_| {
            let person = g.below(PEOPLE);
            let c = g.below(CLAIMS);
            Turn {
                person,
                topics: [g.below(8), g.below(8)],
                claim: speakers[c].contains(&person).then_some(c),
                // Few enough that a way can be missing from a situation.
                answer: (g.below(4_000) == 0)
                    .then(|| (g.below(FEW), g.below(FEW), g.below(GRADES))),
            }
        })
        .collect();
    let reasons: Vec<Reason> = (0..48)
        .map(|_| Reason {
            needs: (0..1 + g.below(3)).map(|_| g.below(CLAIMS)).collect(),
            gives: g.below(CLAIMS),
            w: if g.below(2) == 0 {
                1 + g.below(63) as u8
            } else {
                0
            },
        })
        .collect();
    let mut tile = Tile::new();
    for (at, t) in turns.iter().enumerate() {
        tile.put(at, person(t.person));
        t.topics.iter().for_each(|x| tile.put(at, topic(*x)));
        t.claim.iter().for_each(|c| tile.put(at, claim(*c)));
        if let Some((s, w, g)) = t.answer {
            tile.put(at, situation(s));
            tile.put(at, way(w));
            tile.put(at, grade(g));
        }
    }
    for (no, r) in reasons.iter().enumerate() {
        tile.reason(no as u8, &r.needs, r.gives, r.w);
    }
    (turns, reasons, tile)
}

/// The claims that hold in thought `t`, worked out for that thought alone.
fn walked(turns: &[Turn], reasons: &[Reason], t: usize) -> [bool; CLAIMS] {
    let mut held = [false; CLAIMS];
    for x in turns {
        if let (Some(c), true) = (x.claim, believes(t, x.person)) {
            held[c] = true;
        }
    }
    loop {
        let new = reasons.iter().find(|r| {
            (r.w == 0 || usize::from(r.w) == t)
                && !held[r.gives]
                && r.needs.iter().all(|&n| held[n])
        });
        match new {
            Some(r) => held[r.gives] = true,
            None => return held,
        }
    }
}

// ------------------------------------------------------------------- tests

/// FAILS IF: one of the answers over 65,536 turns differs from the walk over
/// the turns, in any of the 64 thoughts; a turn is copied, decoded or listed;
/// or the talks never show a claim that falls, one that falls only when two
/// people are left out together, and one that only a hypothesis gives.
#[test]
fn a_full_tile_answers_as_the_walk_over_its_turns() {
    let mut g = Rng(0x9e37_79b9_7f4a_7c15);
    let (mut fell, mut together, mut supposed, mut ordered) = (0, 0, 0, 0);
    for case in 0..6 {
        let (turns, reasons, tile) = talk(&mut g);
        // One frame for every question, dirty from the one before.
        let mut f = tile.frame();

        for x in 0..TOPICS {
            let by = tile.call(&mut f, &tile.ready[0][x]);
            for (p, &n) in by.iter().enumerate() {
                let mut want = vec![0u64; SIDE];
                for (at, t) in turns.iter().enumerate() {
                    want[at / SIDE] += u64::from(t.person == p && t.topics.contains(&x));
                }
                assert_eq!(n, want.iter().sum::<u64>(), "{case}: {x} {p}");
                tile.in_conversations(&mut f, topic(x), person(p));
                assert_eq!(f.per_conversation, want, "{case}: {x} {p}");
            }
        }

        for s in 0..FEW {
            let given: Vec<_> = turns
                .iter()
                .filter_map(|t| t.answer)
                .filter(|a| a.0 == s)
                .collect();
            let mut want = 0u16;
            for x in &given {
                for y in given.iter().filter(|y| x.2 > y.2) {
                    want |= 1 << (x.1 * FEW + y.1);
                }
            }
            assert_eq!(tile.better(&mut f, s), want, "{case}: situation {s}");
            ordered += want.count_ones();
        }

        tile.think(&mut f);
        let held = tile.claims(&f);
        for t in 0..64 {
            let want = walked(&turns, &reasons, t);
            for (c, &w) in want.iter().enumerate() {
                assert_eq!(held[c] >> t & 1 == 1, w, "{case}: claim {c}, thought {t}");
            }
        }
        for h in held {
            let lost = falls(h);
            fell += u32::from(lost != 0);
            // Lost without p and q, and kept without either alone.
            together += u32::from((0..DOUBTED).any(|p| {
                (0..p).any(|q| {
                    let (p, q) = (1 << p, 1 << q);
                    lost >> (p | q) & 1 == 1 && lost >> p & 1 == 0 && lost >> q & 1 == 0
                })
            }));
            supposed += u32::from(h & 1 == 0 && h != 0);
        }

        let done = tile.cube.stats();
        assert_eq!((done.rows_materialized, done.operands_prepared), (0, 0));
    }
    println!("{fell} {together} {supposed} | {ordered} of 384");
    assert!(fell > 20 && together > 5 && supposed > 5);
    assert!(ordered > 40 && ordered < 340);
}

/// Taking a person's turns out of the planes leaves what the thought that does
/// not believe them had.
///
/// FAILS IF: something a person said, or what followed from it, stays behind.
#[test]
fn forgetting_a_person_is_the_thought_without_them() {
    let mut g = Rng(77);
    let (turns, _, mut tile) = talk(&mut g);
    // Only what holds in every thought: a hypothesis of thought `t` is no part
    // of what is left in thought 0.
    tile.reasons.retain(|e| e.w_slot() == 0);
    let mut f = tile.frame();
    tile.think(&mut f);
    let thoughts = tile.claims(&f);
    let mut without = 0;
    let mut lost = 0;
    for gone in 0..DOUBTED {
        for (at, _) in turns.iter().enumerate().filter(|t| t.1.person == gone) {
            for p in &mut tile.planes {
                p.remove(at / SIDE, at % SIDE).unwrap();
            }
        }
        without |= 1 << gone;
        tile.think(&mut f);
        let left = tile.claims(&f);
        for (c, &h) in thoughts.iter().enumerate() {
            assert_eq!(
                left[c] & 1,
                h >> without & 1,
                "claim {c} without {without:b}"
            );
        }
        let now: u64 = left.iter().map(|h| h & 1).sum();
        lost = thoughts.iter().map(|h| h & 1).sum::<u64>() - now;
    }
    assert!(lost > 3, "{lost}");
}

/// Two claims that give each other, and a chain through all the others.
///
/// FAILS IF: the pair holds itself up, or the rounds stop before the end.
#[test]
fn a_circle_carries_nothing_and_a_chain_is_followed_to_its_end() {
    let mut tile = Tile::new();
    let (said, circle) = (0, 30);
    tile.put(5 * SIDE + 9, person(2));
    tile.put(5 * SIDE + 9, claim(said));
    // Backwards, so that no round can run ahead through the list.
    for c in (0..29).rev() {
        tile.reason(c as u8, &[c], c + 1, 0);
    }
    tile.reason(100, &[circle], circle + 1, 0);
    tile.reason(101, &[circle + 1], circle, 0);
    let mut f = tile.frame();
    tile.think(&mut f);
    let trusting = (0..64).fold(0u64, |m, t| m | u64::from(t >> 2 & 1 == 0) << t);
    assert_eq!(tile.claims(&f)[..30], [trusting; 30]);
    assert_eq!(tile.claims(&f)[30..], [0, 0]);

    // Said once by somebody nobody doubts, both hold in every thought.
    tile.put(0, person(7));
    tile.put(0, claim(circle));
    tile.think(&mut f);
    assert_eq!(tile.claims(&f)[30..], [u64::MAX; 2]);
}
