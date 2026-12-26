//! D-CAUSE-0: store the causes, rebuild the consequences.
//!
//! The witness is a chain of 32 causal diamonds: 97 vertices, 128 edges and
//! 2^32 derivations. The resident data is one row per edge. Every observation
//! below is read from those rows; small chains are checked against a full
//! enumeration of their derivations ([`causes::enumerate`]).
//!
//! The second half looks for the limits: multiplicity that no cause explains,
//! causes that one observation cannot tell apart, and observations that no
//! fold of fixed size answers.

mod causes;
mod constitution;

use std::collections::{BTreeMap, BTreeSet};

use causes::*;
use constitution::call::{answer, CallRefusal, World};
use lance_graph_dt64::dr::{LocalMap, MapTable, Width};
use lance_graph_dt64::MethodBinding;
use lance_graph_r2il::binding::ExecRefusal;
use lance_graph_xlog::cube::{Atom, Cube, Restrict, SetExpr};

const D: usize = 32;
const ALL: u64 = 1 << 32;

const EXISTS: u32 = 1;
const COUNT: u32 = 2;
const INFLUENCE: u32 = 3;

fn asks(d: usize) -> World {
    world(vec![
        method(EXISTS, Ask::Exists, 0, d),
        method(COUNT, Ask::Count, 0, d),
        method(INFLUENCE, Ask::Influence, 0, d),
    ])
}

fn plain_chain(d: usize) -> Causes {
    Causes::new(law(d, plain))
}

/// Read the table both ways and insist that they agree.
fn rebuilt(w: &World, t: &Causes, d: usize) -> Observation {
    let o = observe(w, t, d);
    let s = t.lent(w);
    assert_eq!(w.call(&s, EXISTS), i64::from(o.exists));
    assert_eq!(w.call(&s, COUNT), o.count as i64);
    assert_eq!(w.call(&s, INFLUENCE), o.influence);
    o
}

// ------------------------------------------------------------ the witness

/// FAILS IF: any observation of 24 irregular tables (missing causes, repeated
/// occurrences, shared origins, opposing signs) differs from walking every
/// derivation, by the lab fold or by the registered methods.
#[test]
fn the_full_data_is_rebuilt_from_its_causes() {
    const SMALL: usize = 5;
    let w = asks(SMALL);
    let (mut some, mut none, mut cancelled) = (0, 0, 0);
    for seed in 0..24 {
        let mut r = Rng(seed);
        let mut rows = law(SMALL, plain);
        for _ in 0..r.below(6) {
            rows.push(plain(r.below(4 * SMALL as u64) as u32));
        }
        for c in &mut rows {
            c.origin = r.below(6) as u32;
            c.cost = r.below(20) as i32 - 5;
            c.sign = 1 - 2 * r.below(2) as i32;
        }
        let mut t = Causes::new(rows);
        for _ in 0..r.below(7) {
            t.set_present(r.below(t.len() as u64) as usize, false);
        }
        let o = rebuilt(&w, &t, SMALL);
        assert_eq!(o, enumerate(&t, SMALL), "seed {seed}");
        some += u32::from(o.exists);
        none += u32::from(!o.exists);
        cancelled += u32::from(o.exists && o.influence.unsigned_abs() < o.count);
    }
    assert!(
        some > 5 && none > 1 && cancelled > 5,
        "{some} {none} {cancelled}"
    );
}

/// FAILS IF: 128 rows do not answer existence, exact count, moments, cheapest
/// and origins of 2^32 derivations, or the graph is not the stated one.
#[test]
fn four_billion_derivations_from_128_rows() {
    let cost = |s: u32| (s * 37 % 11) as i32;
    let t = Causes::new(law(D, |s| Cause {
        cost: cost(s),
        ..plain(s)
    }));
    let edges: BTreeSet<_> = t.slot.iter().map(|&s| ends(s)).collect();
    let vertices: BTreeSet<_> = edges.iter().flat_map(|&(a, b)| [a, b]).collect();
    assert_eq!((t.len(), edges.len(), vertices.len()), (128, 128, 97));

    let o = rebuilt(&asks(D), &t, D);
    assert!(o.exists);
    assert_eq!(o.count, ALL);
    assert_eq!(o.origins.any, !0, "all 64 origins occur");
    assert_eq!(o.origins.every, 0, "none is indispensable");

    // The stages are independent, so mean and variance add. That is another
    // route to the same moments: N * squares - sum^2 = N^2 * variance.
    let arms = |s: usize| {
        let c = |a, h| i128::from(cost(slot(s, a, h)));
        (c(0, 0) + c(0, 1), c(1, 0) + c(1, 1))
    };
    let n = i128::from(ALL);
    let twice_mean: i128 = (0..D).map(|s| arms(s).0 + arms(s).1).sum();
    let four_variance: i128 = (0..D).map(|s| (arms(s).0 - arms(s).1).pow(2)).sum();
    assert_eq!(o.moments.n, n);
    assert_eq!(2 * o.moments.sum, n * twice_mean);
    let spread = n * o.moments.squares - o.moments.sum.pow(2);
    assert_eq!(4 * spread, n * n * four_variance);
    let low: i128 = (0..D).map(|s| arms(s).0.min(arms(s).1)).sum();
    assert_eq!(o.cheapest, Cheapest(Some(low as i64)));

    // The cube reaches the last vertex over the same edges.
    let ids: Vec<u64> = (0..97).collect();
    let mut m = MapTable::new(1, 1);
    let map = LocalMap::prepare(Width::W256, &ids).unwrap();
    m.advance(1, 1, vec![(0, Some(map))]);
    let edges: Vec<_> = edges.into_iter().collect();
    let mut cube = Cube::new(&m, &m.seal(), 0, &[&edges]).unwrap();
    let first = cube.add_set(&m, &[0]).unwrap();
    let anywhere = cube.add_set(&m, &(0..97).collect::<Vec<_>>()).unwrap();
    let (seed, target) = (SetExpr::Set(first), SetExpr::Set(anywhere));
    let (reached, _) = cube.reach(&m, 0, &seed, &target).unwrap();
    assert_eq!(reached[96 / 64] >> (96 % 64) & 1, 1);
}

/// The factorized provenance is the table itself: 128 leaves, not 2^32 * 64.
/// One derivation is written out only when it is asked for by number.
///
/// FAILS IF: a numbered derivation is not a present path, two numbers give one
/// derivation, or its number cannot be read back from it.
#[test]
fn one_derivation_is_written_on_demand() {
    /// Bit `s` of the number picks the arm of diamond `s`.
    fn derivation(number: u64) -> Vec<u32> {
        (0..D)
            .flat_map(|s| {
                let arm = (number >> s & 1) as usize;
                [slot(s, arm, 0), slot(s, arm, 1)]
            })
            .collect()
    }
    let t = plain_chain(D);
    let mut seen = BTreeSet::new();
    for number in [0, 1, 0xDEAD_BEEF, ALL / 3, ALL - 1] {
        let path = derivation(number);
        assert_eq!(path.len(), 64);
        let mut at = 0;
        for &s in &path {
            let row = t.slot.iter().position(|&x| x == s).unwrap();
            assert!(t.is_present(row));
            let (from, to) = ends(s);
            assert_eq!(from, at);
            at = to;
        }
        assert_eq!(at, 96);
        let back = path
            .chunks(2)
            .rev()
            .fold(0, |n, hop| n << 1 | u64::from(hop[0] / 2 % 2));
        assert_eq!(back, number);
        assert!(seen.insert(path));
    }
}

/// FAILS IF: removing one cause needs more than one presence write, the
/// registered method has to change, or what disappears is not what passed
/// through that cause.
#[test]
fn an_intervention_is_one_presence_bit() {
    let w = asks(D);
    let mut t = plain_chain(D);
    let r = w.method(COUNT);
    let old = w.plan(&t.frames, &r).unwrap();
    assert_eq!(answer(&w.run(&t.lent(&w), &old).unwrap()), ALL as i64);

    let cut = slot(17, 1, 0) as usize;
    t.set_present(cut, false);
    assert!(matches!(
        w.run(&t.lent(&w), &old),
        Err(CallRefusal::Exec(ExecRefusal::Guards(_)))
    ));
    let o = rebuilt(&w, &t, D);
    assert_eq!(o.count, ALL / 2);
    // Its partner hop is still resident and now leads nowhere.
    assert_eq!(
        o.origins.any >> (slot(17, 1, 1) % 64) & 1,
        1,
        "same origin as diamond 1"
    );

    // Both arms of one diamond: every consequence ends, no other row changes.
    t.set_present(slot(17, 0, 1) as usize, false);
    let o = rebuilt(&w, &t, D);
    assert_eq!((o.exists, o.count, o.influence), (false, 0, 0));
    t.set_present(cut, true);
    assert_eq!(rebuilt(&w, &t, D).count, ALL / 2);
    t.set_present(slot(17, 0, 1) as usize, true);
    assert_eq!(rebuilt(&w, &t, D).count, ALL);
}

/// FAILS IF: 300 presence changes in a row leave any observation different
/// from an edge-by-edge walk over the vertices.
#[test]
fn presence_changes_in_any_order() {
    let w = asks(D);
    let mut t = plain_chain(D);
    let mut r = Rng(7);
    let (mut zero, mut partial) = (0, 0);
    for step in 0..300 {
        // Withdraw less often than restore, or everything is soon cut.
        let i = r.below(128) as usize;
        let on = r.below(8) != 0;
        t.set_present(i, on);
        let mut walks = [0u64; 97];
        walks[0] = 1;
        for (i, &s) in t.slot.iter().enumerate() {
            if t.is_present(i) {
                let (from, to) = ends(s);
                walks[to as usize] += walks[from as usize];
            }
        }
        let o = observe(&w, &t, D);
        assert_eq!(
            (o.exists, o.count),
            (walks[96] > 0, walks[96]),
            "step {step}"
        );
        if step % 50 == 0 {
            rebuilt(&w, &t, D);
        }
        zero += u32::from(walks[96] == 0);
        partial += u32::from(walks[96] > 0 && walks[96] < ALL);
    }
    assert!(partial > 50 && zero > 5, "{partial} {zero}");
}

/// A demand limits which edges are folded, not which rows are scanned: the
/// guard and every fold still pass over the whole table. The next test shows
/// which part of the method saves the folds.
///
/// FAILS IF: a question about four diamonds runs more than 16 folds,
/// or notices a change outside them.
#[test]
fn a_question_folds_only_what_it_demands() {
    let w = world(vec![
        method(COUNT, Ask::Count, 0, D),
        method(9, Ask::Count, 10, 14),
    ]);
    let mut t = plain_chain(D);
    let run = |t: &Causes, id| {
        let plan = w.plan(&t.frames, &w.method(id)).unwrap();
        w.run(&t.lent(&w), &plan).unwrap()
    };
    assert_eq!(answer(&run(&t, 9)), 16);
    assert_eq!(
        (run(&t, 9).programs_run, run(&t, COUNT).programs_run),
        (16, 128)
    );

    t.set_present(slot(3, 0, 0) as usize, false);
    t.set_present(slot(3, 1, 0) as usize, false);
    assert_eq!((answer(&run(&t, 9)), answer(&run(&t, COUNT))), (16, 0));
    t.set_present(slot(12, 1, 1) as usize, false);
    assert_eq!(answer(&run(&t, 9)), 8);
}

/// The narrow DO saves the folds, not the narrow WHEN. A guard only decides
/// which rows count: on a wide DO it saves nothing, and the diamonds it hides
/// count as broken.
///
/// FAILS IF: a guard alone changes the number of folds, or a narrow DO needs
/// the narrow guard for its answer.
#[test]
fn the_do_saves_the_folds_and_the_guard_does_not() {
    let narrow = method(1, Ask::Count, 10, 14);
    let wide = method(2, Ask::Count, 0, D);
    let w = world(vec![
        MethodBinding {
            when: wide.when.clone(),
            ..narrow.clone()
        },
        MethodBinding {
            when: narrow.when.clone(),
            ..wide
        },
    ]);
    let t = plain_chain(D);
    let run = |id| {
        let plan = w.plan(&t.frames, &w.method(id)).unwrap();
        let r = w.run(&t.lent(&w), &plan).unwrap();
        (answer(&r), r.programs_run)
    };
    assert_eq!(run(1), (16, 16), "narrow DO, wide guard");
    assert_eq!(run(2), (0, 128), "wide DO, narrow guard");
}

// ---------------------------------------------------- origins and evidence

/// Two tables with the same edges. In one the two arms of every diamond come
/// from two sources, in the other everything comes from one.
fn two_sources() -> Causes {
    Causes::new(law(D, |s| Cause {
        origin: s / 2 % 2,
        ..plain(s)
    }))
}

fn one_source() -> Causes {
    Causes::new(law(D, |s| Cause {
        origin: 0,
        ..plain(s)
    }))
}

/// Which candidates explain what was observed?
fn explain<'a>(
    w: &World,
    candidates: &'a [(&'a str, Causes)],
    seen: impl Fn(&Observation) -> bool,
) -> Vec<&'a str> {
    candidates
        .iter()
        .filter(|(_, t)| seen(&observe(w, t, D)))
        .map(|(name, _)| *name)
        .collect()
}

/// 2^32 derivations are not 2^32 pieces of evidence.
///
/// FAILS IF: the one-source table does not show its source as indispensable,
/// the two-source table does, or `every` mispredicts what withdrawing a source
/// does.
#[test]
fn a_shared_origin_is_not_independent_evidence() {
    let w = asks(D);
    let (two, one) = (
        rebuilt(&w, &two_sources(), D),
        rebuilt(&w, &one_source(), D),
    );
    assert_eq!((two.count, one.count), (ALL, ALL));
    assert_eq!(
        two.origins,
        Origins {
            any: 0b11,
            every: 0
        }
    );
    assert_eq!(
        one.origins,
        Origins {
            any: 0b1,
            every: 0b1
        }
    );

    for (mut t, left) in [(two_sources(), 1), (one_source(), 0)] {
        t.withdraw_origin(0);
        assert_eq!(rebuilt(&w, &t, D).count, left);
    }
}

/// FAILS IF: existence, count, influence, moments and cheapest together tell
/// the two tables apart (then they were not one observation), or withdrawing a
/// source does not.
#[test]
fn two_causes_with_one_observation_are_undecidable() {
    let w = asks(D);
    let both = || [("two sources", two_sources()), ("one source", one_source())];
    let seen = observe(&w, &one_source(), D);
    let same = |o: &Observation| {
        Observation {
            origins: seen.origins,
            ..*o
        } == seen
    };
    let candidates = both();
    assert_eq!(
        explain(&w, &candidates, same),
        ["two sources", "one source"],
        "undecidable from the consequences"
    );

    // Intervene in the world, and in each candidate.
    let mut after = both();
    after.iter_mut().for_each(|(_, t)| t.withdraw_origin(0));
    let mut actual = one_source();
    actual.withdraw_origin(0);
    let actual = observe(&w, &actual, D);
    assert_eq!(
        explain(&w, &after, |o| o.count == actual.count),
        ["one source"]
    );
}

/// `every` finds single indispensable origins. Losing two at once is another
/// question.
///
/// FAILS IF: a chain that survives the loss of any one origin is reported as
/// having an indispensable one, or survives losing both.
#[test]
fn indispensable_pairs_are_not_seen_by_the_fold() {
    let w = asks(D);
    let o = observe(&w, &two_sources(), D);
    assert_eq!(o.origins.every, 0);
    let mut t = two_sources();
    t.withdraw_origin(0);
    t.withdraw_origin(1);
    assert!(!observe(&w, &t, D).exists);
}

/// Three opposing diamonds among 32.
///
/// FAILS IF: opposing causes do not cancel exactly, the cancellation hides the
/// derivations, or removing an opposing cause does not raise the influence.
#[test]
fn competing_causes_cancel_without_disappearing() {
    let w = asks(D);
    let opposed = [slot(4, 1, 0), slot(9, 1, 0), slot(20, 1, 1)];
    let mut t = Causes::new(law(D, |s| Cause {
        sign: if opposed.contains(&s) { -1 } else { 1 },
        ..plain(s)
    }));
    let o = rebuilt(&w, &t, D);
    assert_eq!((o.influence, o.count), (0, ALL));

    // Fewer causes, more influence: no monotone fold gives that.
    for (i, s) in opposed.iter().enumerate() {
        t.set_present(*s as usize, false);
        let o = rebuilt(&w, &t, D);
        assert_eq!(o.count, ALL >> (i + 1));
        let want = if i == 2 { (ALL >> 3) as i64 } else { 0 };
        assert_eq!(o.influence, want);
    }
}

// ----------------------------------------------------------- the limits

/// A second measurement of one edge is a fact of its own.
///
/// FAILS IF: the second occurrence is not counted, or the table that dropped
/// it as a duplicate still gives the same answer.
#[test]
fn a_repeated_observation_is_irreducible() {
    let w = asks(D);
    let mut rows = law(D, |s| Cause {
        origin: 0,
        ..plain(s)
    });
    rows.push(Cause {
        origin: 1,
        ..plain(slot(5, 0, 0))
    });
    let o = rebuilt(&w, &Causes::new(rows.clone()), D);
    assert_eq!(o.count, 3 * (ALL / 2));
    assert_eq!(o.origins.any, 0b11);

    rows.pop();
    let set = rebuilt(&w, &Causes::new(rows), D);
    assert_eq!(set.count, ALL);
    assert_eq!(set.origins.any, 0b1, "the second source is gone for good");
}

/// Resident: the mechanism's law and eleven exceptions, each keyed by its own
/// slot. Several fall into one diamond.
///
/// FAILS IF: law and exceptions together differ from the written-out table, or
/// the law alone already gives the answer.
#[test]
fn a_law_and_its_exceptions_are_exact() {
    let missing = [slot(2, 0, 0), slot(2, 0, 1), slot(8, 1, 1), slot(30, 0, 0)];
    let extra = [
        slot(2, 1, 0),
        slot(2, 1, 1),
        slot(2, 1, 1),
        slot(8, 0, 0),
        slot(8, 1, 1),
        slot(15, 0, 0),
        slot(30, 1, 0),
    ];
    let edge: Vec<u64> = (0..4 * D as u32)
        .map(|s| {
            let n = |l: &[u32]| l.iter().filter(|&&x| x == s).count() as u64;
            1 + n(&extra) - n(&missing)
        })
        .collect();

    let mut rows = law(D, plain);
    rows.extend(extra.map(plain));
    let mut t = Causes::new(rows);
    missing
        .iter()
        .for_each(|&s| t.set_present(s as usize, false));
    let written = rebuilt(&asks(D), &t, D).count;
    assert_eq!(chain(&edge), written);
    // Diamond 2 has 0 + 2*3, 8 has 2 + 1, 15 has 2 + 1, 30 has 0 + 2.
    assert_eq!(written, 6 * 3 * 3 * 2 * (ALL >> 4));
    assert_ne!(written, ALL);
}

/// How many DIFFERENT total costs are there? Folding the set of costs answers
/// it, and that set can be as large as the shadow. This measures the set fold;
/// it does not prove that no smaller state could answer.
///
/// FAILS IF: the set does not stay small for small costs, or does not double
/// per diamond when every choice costs its own power of two.
#[test]
fn distinct_values_can_be_the_whole_shadow() {
    let state = |cost: &dyn Fn(usize, usize) -> u64, d: usize| {
        let mut costs = BTreeSet::from([0u64]);
        for s in 0..d {
            costs = costs
                .iter()
                .flat_map(|c| [c + cost(s, 0), c + cost(s, 1)])
                .collect();
        }
        costs.len()
    };
    for d in [4, 8, 12, 16] {
        assert_eq!(state(&|_, arm| arm as u64, d), d + 1);
        assert_eq!(state(&|s, arm| (arm as u64) << s, d), 1 << d);
    }
}

/// Each origin holds in half of all worlds. In how many can the last vertex be
/// reached? Counted over all worlds, and by a fold over the edges.
///
/// FAILS IF: the edge-wise fold is wrong when every edge has its own origin,
/// is right when two arms share one, or splitting on the shared origin does
/// not repair it.
#[test]
fn shared_uncertainty_does_not_factorize() {
    const D3: usize = 3;
    /// `(worlds it holds in, all worlds)`: `or` assumes independence.
    type Worlds = (u64, u64);
    let and = |a: Worlds, b: Worlds| (a.0 * b.0, a.1 * b.1);
    let or = |a: Worlds, b: Worlds| (a.0 * b.1 + b.0 * a.1 - a.0 * b.0, a.1 * b.1);
    let fold = |edge: &dyn Fn(u32) -> Worlds| {
        (0..D3).fold((1, 1), |sofar, s| {
            let e = |a, h| edge(slot(s, a, h));
            and(sofar, or(and(e(0, 0), e(0, 1)), and(e(1, 0), e(1, 1))))
        })
    };
    let worlds = |origin: &dyn Fn(u32) -> u32| {
        let n = (0..12).map(origin).max().unwrap() + 1;
        let holds = |world: u32| {
            let edge: Vec<bool> = (0..12).map(|s| world >> origin(s) & 1 == 1).collect();
            chain(&edge)
        };
        (
            (0..1u32 << n).filter(|&x| holds(x)).count() as u64,
            1u64 << n,
        )
    };
    let equal = |a: Worlds, b: Worlds| a.0 * b.1 == b.0 * a.1;

    let own = worlds(&|s| s);
    assert_eq!(own, (343, 4096)); // (7/16)^3
    assert!(equal(fold(&|_| (1, 2)), own));

    // Both arms of every diamond start from origin 0.
    let shared = |s: u32| if s.is_multiple_of(2) { 0 } else { 1 + s / 2 };
    let truth = worlds(&shared);
    assert!(!equal(fold(&|_| (1, 2)), truth), "{truth:?}");
    // One split per shared origin: twice the work here, 2^k for k of them.
    let given = |on: u64| fold(&move |s| if s.is_multiple_of(2) { (on, 1) } else { (1, 2) });
    let (yes, no) = (given(1), given(0));
    assert_eq!(yes.1, no.1);
    assert!(equal((yes.0 + no.0, 2 * yes.1), truth));
}

/// A diamond that leads back to its start.
///
/// FAILS IF: existence does not settle on a cycle, or the number of walks does.
#[test]
fn recursion_settles_for_existence_and_not_for_counting() {
    let ids: Vec<u64> = (0..3).collect();
    let mut m = MapTable::new(1, 1);
    let map = LocalMap::prepare(Width::W256, &ids).unwrap();
    m.advance(1, 1, vec![(0, Some(map))]);
    let edges = [(0, 1), (0, 2), (1, 0), (2, 0)];
    let mut cube = Cube::new(&m, &m.seal(), 0, &[&edges]).unwrap();
    let (closure, _) = cube.closure(&m, 0).unwrap();
    assert!((0..3).all(|x| (0..3).all(|y| closure.contains(x, y))));

    let start = cube.add_set(&m, &[0]).unwrap();
    let walks = |k: u8| {
        let body: Vec<Atom> = (1..k)
            .map(|v| Atom {
                rel: 0,
                vars: [v - 1, v],
            })
            .collect();
        let ends = [0, k - 1].map(|var| Restrict {
            var,
            set: SetExpr::Set(start),
        });
        cube.body_answer_restricted(&m, &body, k.into(), &ends)
            .unwrap()
            .count
    };
    assert_eq!([3, 5, 7].map(walks), [2, 4, 8], "doubles with every round");
}

// ------------------------------------------------------ the conditions

/// Which rewrites keep which observation? `x + x = x` and `x * x = x` are what
/// an equality-saturation pass would like to use freely.
fn laws<A: Algebra>(some: &[A]) -> BTreeMap<&'static str, bool> {
    let all = |f: &dyn Fn(A, A, A) -> bool| {
        some.iter()
            .all(|&a| some.iter().all(|&b| some.iter().all(|&c| f(a, b, c))))
    };
    BTreeMap::from([
        (
            "a(b+c) = ab+ac",
            all(&|a, b, c| a.and(b.or(c)) == a.and(b).or(a.and(c))),
        ),
        ("0a = 0", all(&|a, _, _| A::NONE.and(a) == A::NONE)),
        ("1a = a", all(&|a, _, _| A::DONE.and(a) == a)),
        ("0+a = a", all(&|a, _, _| A::NONE.or(a) == a)),
        ("a+a = a", all(&|a, _, _| a.or(a) == a)),
        ("aa = a", all(&|a, _, _| a.and(a) == a)),
        ("a+ab = a", all(&|a, b, _| a.or(a.and(b)) == a)),
    ])
}

/// FAILS IF: an algebra the fold uses is not distributive with a zero that
/// annihilates, or the rewrites that merge derivations are valid where
/// derivations are counted.
#[test]
fn the_algebra_decides_what_may_be_merged() {
    let m = |n, sum, squares| Moments { n, sum, squares };
    let o = |any, every| Origins { any, every };
    let table = [
        ("exists", laws(&[false, true])),
        ("count", laws(&[0u64, 1, 2, 5])),
        ("influence", laws(&[-2i64, -1, 0, 1, 3])),
        (
            "moments",
            laws(&[Moments::NONE, Moments::DONE, m(1, 3, 9), m(2, 1, 5)]),
        ),
        (
            "cheapest",
            laws(&[Cheapest(None), Cheapest(Some(0)), Cheapest(Some(4))]),
        ),
        (
            "origins",
            laws(&[Origins::NONE, Origins::DONE, o(1, 1), o(3, 1), o(6, 2)]),
        ),
    ];
    for (name, l) in &table {
        for need in ["a(b+c) = ab+ac", "0a = 0", "1a = a", "0+a = a"] {
            assert!(l[need], "{name}: {need}");
        }
    }
    let holds = |law: &str| -> Vec<&str> {
        table
            .iter()
            .filter(|(_, l)| l[law])
            .map(|(n, _)| *n)
            .collect()
    };
    assert_eq!(holds("a+a = a"), ["exists", "cheapest", "origins"]);
    assert_eq!(holds("aa = a"), ["exists", "origins"]);
    // Dropping a longer derivation because a shorter one exists loses origins.
    assert_eq!(holds("a+ab = a"), ["exists", "cheapest"]);
}
