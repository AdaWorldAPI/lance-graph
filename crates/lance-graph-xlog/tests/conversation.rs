//! A rated conversation as relations of one cube, and three questions a search
//! over text chunks cannot answer.
//!
//! The unit is a turn, not a chunk: who said it, what it is about, what it
//! claims, and for an answer the situation it was given in, the way it was
//! answered and how it was rated. The words themselves are not here; they are
//! what a turn's id stands for, to be read last. Only causes are stored. What
//! follows from them is computed by the question, with terminals the cube
//! already has:
//!
//! | question | terminal |
//! |---|---|
//! | what was said about a topic, and by whom | `set_mask`, `body_group_counts_into` |
//! | which way of answering was rated better in the same situation | `body_pair_restricted` |
//! | which conclusions fall when a source is withdrawn | `set_mask` |
//!
//! For the third, a claim holds if a turn states it, or a reason gives it whose
//! needs all hold: the least such set. So a reason needs every one of its
//! premises, and two claims that only give each other hold nothing.
//!
//! The reference is loops over the pairs. It is compared at the cube's
//! coordinates, mask with mask.
//!
//! Every id here takes one of a tile's 256 names. `conversation_tile.rs` asks
//! the same over 65,536 turns.

use lance_graph_dt64::dr::{LocalMap, MapTable, TileId, Width};
use lance_graph_xlog::cube::{Atom, Cube, PairAnswer, Restrict, SetExpr, SetId};

const TILE: TileId = 3;

type Pairs = Vec<(u32, u32)>;

// The relations, in the cube's order.
const SAID: u32 = 0; // turn, person
const ABOUT: u32 = 1; // turn, topic
const STATES: u32 = 2; // turn, claim
const IN: u32 = 3; // answer, situation
const WAY: u32 = 4; // answer, way of answering
const RATED: u32 = 5; // answer, grade
const ABOVE: u32 = 6; // grade, lower grade
const NEEDS: u32 = 7; // reason, claim
const GIVES: u32 = 8; // reason, claim
const RELATIONS: usize = 9;

/// Ids by kind, scattered so that a coordinate is never an id.
const fn id(kind: u32, i: u32) -> u32 {
    10_000 * (kind + 1) + 7 * i
}
const fn turn(i: u32) -> u32 {
    id(0, i)
}
const fn person(i: u32) -> u32 {
    id(1, i)
}
const fn topic(i: u32) -> u32 {
    id(2, i)
}
const fn claim(i: u32) -> u32 {
    id(3, i)
}
const fn situation(i: u32) -> u32 {
    id(4, i)
}
const fn way(i: u32) -> u32 {
    id(5, i)
}
const fn grade(i: u32) -> u32 {
    id(6, i)
}
const fn reason(i: u32) -> u32 {
    id(7, i)
}

struct Talk {
    rels: [Pairs; RELATIONS],
    ids: Vec<u32>,
    t: MapTable,
    cube: Cube,
}

impl Talk {
    /// `asked` are ids a question may name although no pair does.
    fn new(mut rels: [Pairs; RELATIONS], asked: &[u32]) -> Self {
        for hi in 0..5 {
            rels[ABOVE as usize].extend((0..hi).map(|lo| (grade(hi), grade(lo))));
        }
        let pairs = rels.iter().flatten().flat_map(|&(a, b)| [a, b]);
        let mut ids: Vec<u32> = pairs.chain(asked.iter().copied()).collect();
        ids.sort_unstable();
        ids.dedup();
        let wide: Vec<u64> = ids.iter().copied().map(u64::from).collect();
        let mut t = MapTable::new(1, 1);
        let map = LocalMap::prepare(Width::W256, &wide).unwrap();
        t.advance(1, 1, vec![(TILE, Some(map))]);
        let refs: Vec<&[(u32, u32)]> = rels.iter().map(Vec::as_slice).collect();
        let cube = Cube::new(&t, &t.seal(), TILE, &refs).unwrap();
        Talk { rels, ids, t, cube }
    }

    fn at(&self, id: u32) -> usize {
        let map = self.t.map(self.cube.frame(), TILE).unwrap();
        usize::from(map.local(u64::from(id)).unwrap())
    }

    fn set(&mut self, ids: &[u32]) -> SetId {
        self.cube.add_set(&self.t, ids).unwrap()
    }

    fn mask(&self, e: &SetExpr) -> Vec<u64> {
        self.cube.set_mask(&self.t, e).unwrap()
    }

    /// The reference's answer at the cube's coordinates.
    fn expected(&self, wanted: impl Fn(u32) -> bool) -> Vec<u64> {
        let mut m = vec![0; self.ids.len().div_ceil(64)];
        for &i in self.ids.iter().filter(|&&i| wanted(i)) {
            let p = self.at(i);
            m[p / 64] |= 1 << (p % 64);
        }
        m
    }

    fn rel(&self, r: u32) -> &[(u32, u32)] {
        &self.rels[r as usize]
    }

    // ------------------------------------------------------------ questions

    /// The turns about a topic of `topics`.
    fn turns_about(&self, topics: SetId) -> Vec<u64> {
        self.mask(&back(ABOUT, SetExpr::Set(topics)))
    }

    /// Per person, the turns about a topic of `topics`.
    fn who_spoke_about(&self, topics: SetId) -> Vec<u64> {
        let atoms = [atom(SAID, 0, 1), atom(ABOUT, 0, 2)];
        let only = [within(2, topics)];
        let mut scratch = self.cube.body_scratch(3, atoms.len(), 0, &only);
        let mut out = vec![0; self.ids.len()];
        self.cube
            .body_group_counts_into(
                &self.t,
                &atoms,
                &[],
                3,
                &[],
                &only,
                1,
                &mut scratch,
                &mut out,
            )
            .unwrap();
        out
    }

    /// `(a, b)`: in one situation of `situations`, an answer in way `a` was
    /// graded above another answer in way `b`.
    fn better(&self, situations: SetId) -> PairAnswer {
        // 0, 1 the answers; 2 the situation; 3, 4 their grades; 5, 6 their ways.
        let atoms = [
            atom(IN, 0, 2),
            atom(IN, 1, 2),
            atom(RATED, 0, 3),
            atom(RATED, 1, 4),
            atom(ABOVE, 3, 4),
            atom(WAY, 0, 5),
            atom(WAY, 1, 6),
        ];
        let only = [within(2, situations)];
        self.cube
            .body_pair_restricted(&self.t, &atoms, 7, &[[0, 1]], &only, [5, 6])
            .unwrap()
    }

    /// The claims that hold when the persons `gone` are not believed.
    ///
    /// One expression, a round of reasons deeper until nothing is added, so no
    /// mask is ever handed back to the cube.
    fn holds(&self, gone: SetId) -> SetExpr {
        let col = SetExpr::column;
        let heard = SetExpr::and_not(col(SAID, 0), back(SAID, SetExpr::Set(gone)));
        let stated = ahead(STATES, heard);
        let (mut held, mut before) = (stated.clone(), self.mask(&stated));
        loop {
            let missing = SetExpr::and_not(col(NEEDS, 1), held);
            let good = SetExpr::and_not(col(NEEDS, 0), back(NEEDS, missing));
            held = SetExpr::or(stated.clone(), ahead(GIVES, good));
            let now = self.mask(&held);
            if now == before {
                return held;
            }
            before = now;
        }
    }

    /// The claims that hold now and would not without the persons `gone`.
    fn falls(&self, nobody: SetId, gone: SetId) -> Vec<u64> {
        self.mask(&SetExpr::and_not(self.holds(nobody), self.holds(gone)))
    }

    // ------------------------------------------------------------ reference

    fn says_about(&self, turn: u32, topics: &[u32]) -> bool {
        self.rel(ABOUT)
            .iter()
            .any(|p| p.0 == turn && topics.contains(&p.1))
    }

    fn walked_better(&self, a: u32, b: u32, situations: &[u32]) -> bool {
        let has = |r: u32, x: u32, y: u32| self.rel(r).contains(&(x, y));
        self.rel(IN)
            .iter()
            .filter(|p| situations.contains(&p.1))
            .any(|&(x, s)| {
                self.rel(IN)
                    .iter()
                    .filter(|q| q.1 == s && q.0 != x)
                    .any(|&(y, _)| {
                        let grades = |t: u32| self.rel(RATED).iter().filter(move |p| p.0 == t);
                        has(WAY, x, a)
                            && has(WAY, y, b)
                            && grades(x).any(|g| grades(y).any(|h| g.1 > h.1))
                    })
            })
    }

    /// The claims that hold, one at a time. `all`: a reason needs every
    /// premise; otherwise one is enough. `start`: claims taken to hold before
    /// anything is said, to be dropped again if nothing carries them.
    fn walked(&self, gone: &[u32], all: bool, start: &[u32]) -> Vec<u32> {
        let silent = |t: u32| {
            self.rel(SAID)
                .iter()
                .any(|p| p.0 == t && gone.contains(&p.1))
        };
        let spoken = |t: u32| self.rel(SAID).iter().any(|p| p.0 == t) && !silent(t);
        let mut held = start.to_vec();
        loop {
            let carried = |c: u32| {
                self.rel(STATES).iter().any(|p| p.1 == c && spoken(p.0))
                    || self.rel(GIVES).iter().filter(|g| g.1 == c).any(|g| {
                        let mut needs = self.rel(NEEDS).iter().filter(|n| n.0 == g.0).peekable();
                        needs.peek().is_some()
                            && if all {
                                needs.all(|n| held.contains(&n.1))
                            } else {
                                needs.any(|n| held.contains(&n.1))
                            }
                    })
            };
            let now: Vec<u32> = self.ids.iter().copied().filter(|&c| carried(c)).collect();
            if now == held {
                return held;
            }
            held = now;
        }
    }
}

fn atom(rel: u32, a: u8, b: u8) -> Atom {
    Atom { rel, vars: [a, b] }
}

fn within(var: u8, set: SetId) -> Restrict {
    let set = SetExpr::Set(set);
    Restrict { var, set }
}

/// Column 1 of `rel` at the rows `from`. No id is in both columns of the
/// relations this is used on, so the walk is one step long.
fn ahead(rel: u32, from: SetExpr) -> SetExpr {
    let to = SetExpr::column(rel, 1);
    SetExpr::and(SetExpr::reach(rel, from, to.clone()), to)
}

/// Column 0 of `rel` at the rows that end in `to`.
fn back(rel: u32, to: SetExpr) -> SetExpr {
    let from = SetExpr::column(rel, 0);
    SetExpr::and(SetExpr::reach_back(rel, to, from.clone()), from)
}

fn bits(m: &[u64]) -> u32 {
    m.iter().map(|w| w.count_ones()).sum()
}

// ------------------------------------------------------------------ by hand

const ANNA: u32 = person(0);
const BEN: u32 = person(1);
const CARO: u32 = person(2);
const TRAIN: u32 = topic(0);
const RAIN: u32 = topic(1);
const RIVER: u32 = topic(2);

const TRACK_WET: u32 = claim(0);
const STORM: u32 = claim(1);
const TRAIN_LATE: u32 = claim(2);
const MISS_MEETING: u32 = claim(3);
const MOOD_LOW: u32 = claim(4);
const SLEEPS_BADLY: u32 = claim(5);

const SHORT: u32 = way(0);
const LONG: u32 = way(1);
const QUESTION: u32 = way(2);
const HURRY: u32 = situation(0);
const GRIEF: u32 = situation(1);

/// Three people talk, and seven answers were graded.
fn talk() -> Talk {
    let mut r: [Pairs; RELATIONS] = Default::default();
    let t = turn;
    r[SAID as usize] = vec![
        (t(0), ANNA),
        (t(1), BEN),
        (t(2), CARO),
        (t(3), ANNA),
        (t(4), BEN),
    ];
    r[ABOUT as usize] = vec![
        (t(0), RAIN),
        (t(0), TRAIN),
        (t(1), RAIN),
        (t(2), RAIN),
        (t(3), TRAIN),
        (t(4), RIVER),
    ];
    // Anna and Caro both saw the wet track. Only Ben speaks of the storm and
    // of the low mood.
    r[STATES as usize] = vec![
        (t(0), TRACK_WET),
        (t(2), TRACK_WET),
        (t(1), STORM),
        (t(4), MOOD_LOW),
    ];
    // Wet track and storm: the train is late. Late train: the meeting is
    // missed. Low mood and bad sleep each give the other.
    r[NEEDS as usize] = vec![
        (reason(0), TRACK_WET),
        (reason(0), STORM),
        (reason(1), TRAIN_LATE),
        (reason(2), MOOD_LOW),
        (reason(3), SLEEPS_BADLY),
    ];
    r[GIVES as usize] = vec![
        (reason(0), TRAIN_LATE),
        (reason(1), MISS_MEETING),
        (reason(2), SLEEPS_BADLY),
        (reason(3), MOOD_LOW),
    ];
    // Short answers do well in a hurry, long ones in grief. The question was
    // never set beside another answer in a hurry that has a grade.
    for (a, s, w, g) in [
        (10, HURRY, SHORT, Some(4)),
        (11, HURRY, LONG, Some(1)),
        (12, HURRY, SHORT, Some(4)),
        (13, HURRY, QUESTION, None),
        (14, GRIEF, SHORT, Some(0)),
        (15, GRIEF, LONG, Some(3)),
        (16, GRIEF, QUESTION, Some(3)),
    ] {
        r[IN as usize].push((t(a), s));
        r[WAY as usize].push((t(a), w));
        r[RATED as usize].extend(g.map(|g| (t(a), grade(g))));
    }
    Talk::new(r, &[])
}

/// FAILS IF: a turn on another topic is found, one on the topic is missed, or
/// somebody's turns are miscounted.
#[test]
fn what_was_said_about_the_rain_and_by_whom() {
    let mut w = talk();
    let rain = w.set(&[RAIN]);
    let found = w.turns_about(rain);
    assert_eq!(
        found,
        w.expected(|i| [turn(0), turn(1), turn(2)].contains(&i))
    );
    let either = w.set(&[RAIN, TRAIN]);
    // Turn 0 is about both and counts for each: a turn on two topics is
    // two pieces of what was said.
    let spoke = w.who_spoke_about(either);
    assert_eq!([ANNA, BEN, CARO].map(|p| spoke[w.at(p)]), [3, 1, 1]);
    assert_eq!(spoke.iter().sum::<u64>(), 5);
}

/// FAILS IF: answers from different situations are compared, a tie or an
/// ungraded answer counts, or one of two opposite findings is lost.
#[test]
fn which_way_of_answering_was_rated_better() {
    let mut w = talk();
    let (hurry, grief) = (w.set(&[HURRY]), w.set(&[GRIEF]));
    let both = w.set(&[HURRY, GRIEF]);
    let [short, long, question] = [SHORT, LONG, QUESTION].map(|x| w.at(x));

    let b = w.better(hurry);
    assert!(b.contains(short, long));
    assert_eq!(b.pairs(), 1);

    let b = w.better(grief);
    assert!(b.contains(long, short) && b.contains(question, short));
    assert_eq!(b.pairs(), 2, "long and question are a tie");

    // Without the situation the two contradict each other. Both stay.
    let b = w.better(both);
    assert!(b.contains(short, long) && b.contains(long, short));
    assert_eq!(b.pairs(), 3);
}

/// FAILS IF: a conclusion outlives a premise it needs, falls although another
/// source carries it, or is held up by what it gives itself.
#[test]
fn what_falls_when_a_source_is_withdrawn() {
    let mut w = talk();
    let nobody = w.set(&[]);
    let six = [
        TRACK_WET,
        STORM,
        TRAIN_LATE,
        MISS_MEETING,
        MOOD_LOW,
        SLEEPS_BADLY,
    ];
    assert_eq!(w.mask(&w.holds(nobody)), w.expected(|i| six.contains(&i)));

    // Anna and Caro say the same: one of them is enough.
    for one in [ANNA, CARO] {
        let gone = w.set(&[one]);
        assert_eq!(bits(&w.falls(nobody, gone)), 0);
    }
    let gone = w.set(&[ANNA, CARO]);
    let fallen = [TRACK_WET, TRAIN_LATE, MISS_MEETING];
    assert_eq!(w.falls(nobody, gone), w.expected(|i| fallen.contains(&i)));

    // Without Ben the wet track stands, but it does not delay the train alone.
    // Mood and sleep fall together, though each still gives the other.
    let gone = w.set(&[BEN]);
    assert_eq!(
        w.falls(nobody, gone),
        w.expected(|i| six.contains(&i) && i != TRACK_WET)
    );
}

/// Deleting what a person said leaves what not believing them leaves.
///
/// FAILS IF: a conclusion was stored somewhere and survives its cause.
#[test]
fn deleting_a_person_and_not_believing_them_agree() {
    let mut w = talk();
    let nobody = w.set(&[]);
    for one in [CARO, BEN, ANNA] {
        let gone = w.set(&[one]);
        let want = w.mask(&w.holds(gone));
        let turns: Vec<u32> = w
            .rel(SAID)
            .iter()
            .filter(|p| p.1 == one)
            .map(|p| p.0)
            .collect();
        for &(t, c) in w.rels[STATES as usize]
            .iter()
            .filter(|p| turns.contains(&p.0))
        {
            w.cube.retire_edge(&w.t, STATES, t, c).unwrap();
        }
        assert_eq!(w.mask(&w.holds(nobody)), want);
    }
    assert_eq!(bits(&w.mask(&w.holds(nobody))), 0, "nobody is left");
}

/// Thirty reasons in a row rest on one turn.
///
/// FAILS IF: the rounds stop early.
#[test]
fn a_long_chain_falls_to_its_end() {
    let mut r: [Pairs; RELATIONS] = Default::default();
    r[SAID as usize] = vec![(turn(0), ANNA)];
    r[STATES as usize] = vec![(turn(0), claim(0))];
    r[NEEDS as usize] = (0..30).map(|i| (reason(i), claim(i))).collect();
    r[GIVES as usize] = (0..30).map(|i| (reason(i), claim(i + 1))).collect();
    let mut w = Talk::new(r, &[]);
    let (nobody, gone) = (w.set(&[]), w.set(&[ANNA]));
    assert_eq!(bits(&w.falls(nobody, gone)), 31);
}

// ------------------------------------------------- against the plain reference

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u32) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % u64::from(n)) as u32
    }
    /// Up to `most` pairs, some twice.
    fn pairs(&mut self, most: u32, a: (fn(u32) -> u32, u32), b: (fn(u32) -> u32, u32)) -> Pairs {
        (0..self.below(most + 1))
            .map(|_| ((a.0)(self.below(a.1)), (b.0)(self.below(b.1))))
            .collect()
    }
}

/// People, topics, situations and ways of a random talk.
const FEW: u32 = 4;

fn random(g: &mut Rng) -> Talk {
    let mut r: [Pairs; RELATIONS] = Default::default();
    let turns = 12;
    // One turn, one person.
    r[SAID as usize] = (0..turns)
        .map(|t| (turn(t), person(g.below(FEW))))
        .collect();
    r[ABOUT as usize] = g.pairs(20, (turn, turns), (topic, FEW));
    r[ABOUT as usize].sort_unstable();
    r[ABOUT as usize].dedup();
    r[STATES as usize] = g.pairs(9, (turn, turns), (claim, 10));
    r[IN as usize] = g.pairs(24, (turn, turns), (situation, FEW));
    r[WAY as usize] = g.pairs(24, (turn, turns), (way, FEW));
    r[RATED as usize] = g.pairs(24, (turn, turns), (grade, 5));
    r[NEEDS as usize] = g.pairs(18, (reason, 9), (claim, 10));
    r[GIVES as usize] = g.pairs(14, (reason, 9), (claim, 10));
    let asked: Vec<u32> = (0..FEW)
        .flat_map(|i| [person(i), topic(i), situation(i), way(i)])
        .collect();
    Talk::new(r, &asked)
}

/// FAILS IF: one answer to one question in 1500 random talks differs from the
/// reference, or the talks never tell the right reading from the wrong ones:
/// one premise is enough, or claims that give each other may hold themselves.
#[test]
fn random_talks_match_the_reference() {
    let mut g = Rng(0x9e37_79b9_7f4a_7c15);
    let (mut fell, mut stood, mut torn, mut one_way) = (0, 0, 0, 0);
    let (mut any_errs, mut circle_errs) = (0, 0);
    for case in 0..1500 {
        let mut w = random(&mut g);
        let nobody = w.set(&[]);
        let pick = |g: &mut Rng, make: fn(u32) -> u32| [make(g.below(FEW)), make(g.below(FEW))];

        let topics = pick(&mut g, topic);
        let s = w.set(&topics);
        assert_eq!(
            w.turns_about(s),
            w.expected(|i| w.says_about(i, &topics)),
            "{case}"
        );
        let spoke = w.who_spoke_about(s);
        for p in (0..FEW).map(person) {
            let said = w.rel(SAID).iter().filter(|q| q.1 == p).map(|q| q.0);
            let about = |t| {
                w.rel(ABOUT)
                    .iter()
                    .filter(|a| a.0 == t && topics.contains(&a.1))
                    .count()
            };
            assert_eq!(
                spoke[w.at(p)],
                said.map(about).sum::<usize>() as u64,
                "{case}"
            );
        }

        let places = pick(&mut g, situation);
        let s = w.set(&places);
        let better = w.better(s);
        let mut pairs = 0;
        for a in (0..FEW).map(way) {
            for b in (0..FEW).map(way) {
                let want = w.walked_better(a, b, &places);
                assert_eq!(better.contains(w.at(a), w.at(b)), want, "{case}");
                pairs += u64::from(want);
                if want && a < b {
                    let back = w.walked_better(b, a, &places);
                    torn += u32::from(back);
                    one_way += u32::from(!back);
                }
            }
        }
        assert_eq!(better.pairs(), pairs, "{case}: a pair that is not two ways");

        let people = pick(&mut g, person);
        let gone = w.set(&people);
        let (now, left) = (w.walked(&[], true, &[]), w.walked(&people, true, &[]));
        assert_eq!(
            w.mask(&w.holds(nobody)),
            w.expected(|i| now.contains(&i)),
            "{case}"
        );
        let lost = w.falls(nobody, gone);
        assert_eq!(
            lost,
            w.expected(|i| now.contains(&i) && !left.contains(&i)),
            "{case}"
        );
        fell += u32::from(bits(&lost) > 0);
        stood += u32::from(bits(&lost) == 0 && !now.is_empty());
        any_errs += u32::from(w.walked(&people, false, &[]) != left);
        let every: Vec<u32> = (0..10).map(claim).filter(|c| w.ids.contains(c)).collect();
        circle_errs += u32::from(w.walked(&people, true, &every) != left);
    }
    println!("{fell} {stood} | {torn} {one_way} | {any_errs} {circle_errs}");
    assert!(fell > 300 && stood > 100, "{fell} {stood}");
    assert!(torn > 200 && one_way > 200, "{torn} {one_way}");
    assert!(
        any_errs > 100 && circle_errs > 50,
        "{any_errs} {circle_errs}"
    );
}
