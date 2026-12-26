//! D-CAUSE-NAL-0: may the origins a causal fold returns serve as evidence
//! stamps? (Prediction 3 of `docs/research/2026-12-25-causal-holocube-synthesis.md`.)
//!
//! A table of causes answers with [`Origins`]: `any`, the origins some
//! derivation uses, and `every`, those all of them need. A piece of evidence
//! carries a stamp. The link under test is [`stamp`]: the bits of `any`.
//!
//! The reference builds every derivation of both conclusions and compares them
//! two by two. It uses neither `Origins` nor a bit set. Truth values are given,
//! not derived: this is about who may be counted, not about what a chain is
//! worth.

#[path = "../../lance-graph-xlog/tests/causes/mod.rs"]
mod causes;
#[path = "../../lance-graph-xlog/tests/constitution/mod.rs"]
mod constitution;

use std::collections::BTreeSet;

use causes::{every_derivation, law, observe, plain, world, Algebra, Cause, Causes, Origins, Rng};
use constitution::call::World;
use lance_graph_nal::{
    nal, weight, Belief, Beliefs, Copula, Evidence, NalError, Revised, Statement,
};

const CLASS: u32 = 0x0E01_0001;
const STATEMENT: Statement = Statement {
    s: 1,
    copula: Copula::Inheritance,
    p: 2,
};
/// 2^32 derivations.
const D: usize = 32;
const SMALL: usize = 3;

/// `(f, c)` in codes.
type Truth = (u8, u8);
const YES: Truth = (255, 230);
const NO: Truth = (26, 153);

type Answer = Result<Option<Revised>, NalError>;

// ---------------------------------------------------------------- the link

fn bits(set: u64) -> Vec<u64> {
    (0..64).filter(|o| set >> o & 1 == 1).collect()
}

/// `None` when there is no derivation: then there is no conclusion to seal.
/// Sealing it with an empty stamp would say something else, that a conclusion
/// exists and nobody knows from where.
fn stamp(o: Origins) -> Option<Vec<u64>> {
    (o != Origins::NONE).then(|| bits(o.any))
}

fn origins(w: &World, t: &Causes, stages: usize) -> Origins {
    observe(w, t, stages).origins
}

/// The pieces, in this order, as evidence for one statement.
fn revise(pieces: &[(Truth, Vec<u64>)]) -> Answer {
    let evidence: Vec<_> = pieces
        .iter()
        .enumerate()
        .map(|(i, ((f, c), stamp))| Evidence {
            belief: Belief {
                s: STATEMENT.s,
                copula: STATEMENT.copula,
                p: STATEMENT.p,
                id: i as u16,
                f: *f,
                c: *c,
            },
            stamp,
        })
        .collect();
    let beliefs = Beliefs::seal_evidence(CLASS, &evidence, 1)?;
    let b = beliefs.bind(&beliefs.witness())?;
    let r = nal::Revision::bind(&b, STATEMENT)?;
    r.revise(&b, &mut r.scratch(&b)?)
}

fn pool(w: &World, stages: usize, conclusions: &[(Truth, &Causes)]) -> Answer {
    let pieces: Vec<_> = conclusions
        .iter()
        .filter_map(|&(truth, t)| Some((truth, stamp(origins(w, t, stages))?)))
        .collect();
    revise(&pieces)
}

// ----------------------------------------------------------- the reference

/// The origins of each derivation, one set per derivation.
fn derivations(t: &Causes, stages: usize) -> Vec<BTreeSet<u32>> {
    let mut all = Vec::new();
    every_derivation(t, stages, &mut |rows| {
        all.push(rows.iter().map(|&i| t.origin[i]).collect());
    });
    all
}

/// What must happen to two conclusions with different truths.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Verdict {
    /// One of them has no derivation, or neither has.
    Missing(u64),
    Pooled,
    Refused,
}

fn expected(a: &[BTreeSet<u32>], b: &[BTreeSet<u32>]) -> Verdict {
    if a.is_empty() || b.is_empty() {
        return Verdict::Missing(u64::from(!a.is_empty()) + u64::from(!b.is_empty()));
    }
    let shared = a.iter().any(|x| b.iter().any(|y| !x.is_disjoint(y)));
    if shared {
        Verdict::Refused
    } else {
        Verdict::Pooled
    }
}

fn verdict(a: &Answer) -> Verdict {
    match a {
        Ok(None) => Verdict::Missing(0),
        Ok(Some(r)) if r.rows == 1 => Verdict::Missing(1),
        Ok(Some(r)) if r.rows == 2 && r.duplicates == 0 => Verdict::Pooled,
        Err(NalError::DependentEvidence { rows: 1 }) => Verdict::Refused,
        other => panic!("{other:?}"),
    }
}

/// An irregular small table over the origins `from..from + n`: repeated and
/// missing causes, dead ends, origins shared between arms and stages.
fn irregular(r: &mut Rng, from: u32, n: u64) -> Causes {
    let mut rows = law(SMALL, plain);
    for _ in 0..r.below(3) {
        rows.push(plain(r.below(4 * SMALL as u64) as u32));
    }
    for c in &mut rows {
        c.origin = from + r.below(n) as u32;
    }
    let mut t = Causes::new(rows);
    for _ in 0..r.below(7) {
        t.set_present(r.below(t.len() as u64) as usize, false);
    }
    t
}

/// 4000 pairs whose origin ranges lie apart, touch or coincide.
fn pairs() -> impl Iterator<Item = (Causes, Causes)> {
    (0..4000).map(|seed| {
        let mut r = Rng(seed);
        let a = irregular(&mut r, 0, 4);
        let from = r.below(6) as u32;
        (a, irregular(&mut r, from, 4))
    })
}

// ------------------------------------------------------------ the decision

/// FAILS IF: on any of 4000 pairs the fold's stamps lead to another decision
/// than comparing all derivations of one conclusion with all of the other, or
/// a kind of decision hardly occurs.
#[test]
fn the_folds_stamps_decide_as_the_full_data_does() {
    let w = world(vec![]);
    let (mut missing, mut pooled, mut refused, mut close) = (0, 0, 0, 0);
    for (n, (a, b)) in pairs().enumerate() {
        let got = pool(&w, SMALL, &[(YES, &a), (NO, &b)]);
        let want = expected(&derivations(&a, SMALL), &derivations(&b, SMALL));
        assert_eq!(verdict(&got), want, "pair {n}");
        match want {
            Verdict::Missing(_) => missing += 1,
            Verdict::Refused => refused += 1,
            Verdict::Pooled => {
                pooled += 1;
                // An origin both tables hold, but only on dead ends of one.
                let held = |t: &Causes| -> BTreeSet<u32> {
                    (0..t.len())
                        .filter(|&i| t.is_present(i))
                        .map(|i| t.origin[i])
                        .collect()
                };
                close += u32::from(!held(&a).is_disjoint(&held(&b)));
            }
        }
    }
    println!("missing {missing}, pooled {pooled}, refused {refused}, dead ends {close}");
    assert!(missing > 50 && pooled > 50 && refused > 50 && close > 5);
}

/// FAILS IF: `every` would do as a stamp. It must let a pair through that
/// shares a source, and must lose the provenance of a conclusion that has two
/// independent derivations.
#[test]
fn the_indispensable_origins_are_the_wrong_stamp() {
    let w = world(vec![]);
    let (mut let_through, mut lost) = (0, 0);
    for (a, b) in pairs() {
        let (oa, ob) = (origins(&w, &a, SMALL), origins(&w, &b, SMALL));
        if oa == Origins::NONE || ob == Origins::NONE {
            continue;
        }
        let right = pool(&w, SMALL, &[(YES, &a), (NO, &b)]);
        let wrong = revise(&[(YES, bits(oa.every)), (NO, bits(ob.every))]);
        let refused = matches!(right, Err(NalError::DependentEvidence { .. }));
        let_through += u32::from(refused && wrong.is_ok());
        lost += u32::from(matches!(wrong, Err(NalError::MissingProvenance { .. })));
    }
    println!("let through {let_through}, provenance lost {lost}");
    assert!(let_through > 10 && lost > 10);
}

// ------------------------------------------------------------ at full size

/// Both arms of every diamond, one origin each.
fn arms(zero: u32, one: u32) -> Causes {
    Causes::new(law(D, |s| Cause {
        origin: if s / 2 % 2 == 0 { zero } else { one },
        ..plain(s)
    }))
}

/// FAILS IF: 2^32 derivations count as more than the one conclusion they
/// support, or two such conclusions from separate sources do not pool to the
/// sum of their weights.
#[test]
fn four_billion_derivations_are_one_piece() {
    let w = world(vec![]);
    let (a, b) = (arms(0, 1), arms(2, 3));
    assert_eq!(observe(&w, &a, D).count, 1 << 32);
    let [wy, wn] = [YES, NO].map(|t| i64::from(weight(t.1).unwrap()));

    let one = pool(&w, D, &[(YES, &a)]).unwrap().unwrap();
    assert_eq!((one.f, one.c, one.w, one.rows), (YES.0, YES.1, wy, 1));

    let two = pool(&w, D, &[(YES, &a), (NO, &b)]).unwrap().unwrap();
    assert_eq!((two.w, two.rows), (wy + wn, 2));
    assert!(two.c > one.c);
}

/// FAILS IF: one shared origin does not refuse the pair, withdrawing it does
/// not admit the pair, or withdrawing a different one does.
#[test]
fn withdrawing_the_shared_origin_admits_the_pair() {
    let w = world(vec![]);
    let after = |gone: Option<u32>| {
        let (mut a, mut b) = (arms(0, 1), arms(1, 2));
        if let Some(o) = gone {
            a.withdraw_origin(o);
            b.withdraw_origin(o);
        }
        pool(&w, D, &[(YES, &a), (NO, &b)])
    };
    let refused = Err(NalError::DependentEvidence { rows: 1 });
    assert_eq!(after(None), refused);
    assert_eq!(after(Some(0)), refused, "still both on origin 1");
    assert_eq!(after(Some(1)).unwrap().unwrap().rows, 2);
}

/// The same sources and the same truth, reached another way: the second table
/// swaps the arms in half of the diamonds.
///
/// FAILS IF: it counts twice, or a different truth from the same sources is
/// pooled instead of refused.
#[test]
fn another_route_from_the_same_sources_adds_nothing() {
    let w = world(vec![]);
    let a = arms(0, 1);
    let b = Causes::new(law(D, |s| Cause {
        origin: (s / 2 + s / 4) % 2,
        ..plain(s)
    }));
    assert_ne!(a.origin, b.origin);
    let once = pool(&w, D, &[(YES, &a)]).unwrap().unwrap();
    let both = pool(&w, D, &[(YES, &a), (YES, &b)]).unwrap().unwrap();
    assert_eq!(
        both,
        Revised {
            duplicates: 1,
            ..once
        }
    );
    assert_eq!(
        pool(&w, D, &[(YES, &a), (NO, &b)]),
        Err(NalError::DependentEvidence { rows: 1 })
    );
}

/// FAILS IF: "no derivation" and "no known origin" get one answer.
#[test]
fn no_conclusion_is_not_an_unsourced_one() {
    let w = world(vec![]);
    let mut gone = arms(0, 0);
    gone.withdraw_origin(0);
    assert_eq!(stamp(origins(&w, &gone, D)), None);
    assert_eq!(pool(&w, D, &[(YES, &gone)]), Ok(None));

    // What sealing it anyway would have answered.
    let unsourced = vec![(YES, bits(origins(&w, &gone, D).any))];
    assert_eq!(
        revise(&unsourced),
        Err(NalError::MissingProvenance { rows: 1 })
    );
}

// ---------------------------------------------------------------- the limit

/// The two sides agree, and both are strict: a conclusion that could also
/// stand on separate sources is still refused as a whole. Here A follows from
/// 0 or from 1, B from 1 or from 2; A by 0 and B by 2 would be independent.
/// Choosing such derivations is `DerivationLedger::pooled`'s job in the
/// planner; a stamp over the whole conclusion cannot do it.
///
/// FAILS IF: such a pair is admitted, or the random pairs hold none.
#[test]
fn a_refused_pair_may_still_hold_independent_derivations() {
    let w = world(vec![]);
    let independent_choice = |a: &Causes, b: &Causes, stages| {
        let (a, b) = (derivations(a, stages), derivations(b, stages));
        a.iter().any(|x| b.iter().any(|y| x.is_disjoint(y)))
    };
    let mut strict = 0;
    for (a, b) in pairs() {
        let refused = pool(&w, SMALL, &[(YES, &a), (NO, &b)]).is_err();
        strict += u32::from(refused && independent_choice(&a, &b, SMALL));
    }
    println!("refused although an independent choice exists: {strict}");
    assert!(strict > 10);
}
