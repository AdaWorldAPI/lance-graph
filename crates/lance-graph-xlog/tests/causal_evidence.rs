//! D-CAUSE-2: the origins of a propagation fold as NAL evidence stamps
//! (prediction 3 of `docs/research/2026-12-25-causal-holocube-synthesis.md`).
//!
//! Several reports state one conclusion. Each report is a chain of causal
//! diamonds with its own resident causes, and the reports may share sources.
//! May NAL pool them? `lance-graph-nal` decides that from their stamps, and
//! today a caller has to supply the stamp. Here the fold supplies it.
//!
//! The reference is neither the fold nor NAL. A report rests on a source when
//! withdrawing that source changes how many derivations the report has, counted
//! by walking all of them. Two reports are independent when no source does that
//! to both.
//!
//! The truth of a report is given, not derived.

mod causes;
mod constitution;

use causes::*;
use constitution::call::World;
use lance_graph_nal::{nal, Belief, Beliefs, Copula, Evidence, NalError, Revised, Statement};

const CLASS: u32 = 0x0E01_0001;
const SOURCES: u32 = 8;

const CONCLUSION: Statement = Statement {
    s: 1,
    copula: Copula::Implication,
    p: 2,
};

fn asks(stages: usize) -> World {
    world(vec![method(1, Ask::Count, 0, stages)])
}

/// The set bits, as the roots `lance-graph-nal` takes.
fn roots(set: u64) -> Vec<u64> {
    (0..64).filter(|x| set >> x & 1 == 1).collect()
}

/// Pool the reports `(f, c, set of sources)` about the one conclusion.
fn pool(reports: &[(u8, u8, u64)]) -> Result<Option<Revised>, NalError> {
    let stamps: Vec<_> = reports.iter().map(|r| roots(r.2)).collect();
    let evidence: Vec<_> = reports
        .iter()
        .zip(&stamps)
        .enumerate()
        .map(|(i, (&(f, c, _), stamp))| {
            let Statement { s, copula, p } = CONCLUSION;
            let id = i as u16;
            Evidence {
                belief: Belief {
                    s,
                    copula,
                    p,
                    id,
                    f,
                    c,
                },
                stamp,
            }
        })
        .collect();
    let beliefs = Beliefs::seal_evidence(CLASS, &evidence, 1)?;
    let b = beliefs.bind(&beliefs.witness())?;
    let r = nal::Revision::bind(&b, CONCLUSION)?;
    r.revise(&b, &mut r.scratch(&b)?)
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Verdict {
    Pooled,
    Dependent,
    Unprovenanced,
}
use Verdict::*;

/// NAL's verdict on reports with these stamps. The truths differ, so no report
/// passes as a duplicate of another.
fn verdict(stamps: &[u64]) -> Verdict {
    let reports: Vec<_> = stamps
        .iter()
        .enumerate()
        .map(|(i, &s)| (200 + i as u8, 150, s))
        .collect();
    match pool(&reports) {
        Ok(Some(r)) => {
            assert_eq!((r.rows, r.duplicates), (stamps.len() as u64, 0));
            Pooled
        }
        Err(NalError::DependentEvidence { .. }) => Dependent,
        Err(NalError::MissingProvenance { .. }) => Unprovenanced,
        other => panic!("{other:?}"),
    }
}

/// The sources a report rests on, by withdrawing each in turn and walking what
/// is left. Reads no origin set.
fn rests_on(report: &dyn Fn() -> Causes, stages: usize) -> u64 {
    let whole = enumerate(&report(), stages).count;
    (0..SOURCES)
        .filter(|&x| {
            let mut t = report();
            t.withdraw_origin(x);
            enumerate(&t, stages).count != whole
        })
        .fold(0, |s, x| s | 1 << x)
}

fn overlap(sets: &[u64]) -> bool {
    (0..sets.len()).any(|i| sets[..i].iter().any(|s| s & sets[i] != 0))
}

fn want(sets: &[u64]) -> Verdict {
    match (overlap(sets), sets.contains(&0)) {
        (true, _) => Dependent,
        (_, true) => Unprovenanced,
        _ => Pooled,
    }
}

/// Two or three reports of two diamonds each. A report draws on one to three
/// sources; causes may be absent, repeated, or lead nowhere.
fn random_reports(r: &mut Rng) -> Vec<Vec<Cause>> {
    (0..2 + r.below(2))
        .map(|_| {
            let own: Vec<u32> = (0..1 + r.below(3))
                .map(|_| r.below(SOURCES.into()) as u32)
                .collect();
            let mut rows = Vec::new();
            for s in 0..4 * STAGES as u32 {
                for _ in 0..[0, 1, 1, 1, 1, 2][r.below(6) as usize] {
                    let origin = own[r.below(own.len() as u64) as usize];
                    rows.push(Cause { origin, ..plain(s) });
                }
            }
            rows
        })
        .collect()
}
const STAGES: usize = 2;

/// The sources of *some* derivation are the stamp. The two sets a caller could
/// take instead are both wrong: the sources *every* derivation needs let shared
/// evidence be pooled, and the sources resident in the table refuse reports
/// that are independent.
///
/// FAILS IF: the verdict on `any` differs once from the intervention's, or
/// either other set never errs.
#[test]
fn the_sources_of_some_derivation_are_the_stamp() {
    let w = asks(STAGES);
    let mut rng = Rng(11);
    let mut seen = [0; 3];
    let (mut every_pools, mut every_refuses, mut resident_refuses) = (0, 0, 0);
    for case in 0..5000 {
        let reports = random_reports(&mut rng);
        let truth: Vec<u64> = reports
            .iter()
            .map(|rows| rests_on(&|| Causes::new(rows.clone()), STAGES))
            .collect();
        let want = want(&truth);
        let folds: Vec<Origins> = reports
            .iter()
            .map(|rows| observe(&w, &Causes::new(rows.clone()), STAGES).origins)
            .collect();

        let any: Vec<u64> = folds.iter().map(|o| o.any).collect();
        assert_eq!(verdict(&any), want, "case {case}");
        // Which report was sealed first does not matter.
        let back: Vec<u64> = any.iter().rev().copied().collect();
        assert_eq!(verdict(&back), want, "case {case}, reversed");
        seen[want as usize] += 1;

        if want == Unprovenanced || truth.contains(&0) {
            continue;
        }
        let every: Vec<u64> = folds.iter().map(|o| o.every).collect();
        every_pools += u32::from(want == Dependent && verdict(&every) == Pooled);
        every_refuses += u32::from(want == Pooled && verdict(&every) != Pooled);
        let resident: Vec<u64> = reports
            .iter()
            .map(|rows| rows.iter().fold(0, |s, c| s | 1 << c.origin))
            .collect();
        assert!(want != Dependent || verdict(&resident) == Dependent);
        resident_refuses += u32::from(want == Pooled && verdict(&resident) != Pooled);
    }
    println!("{seen:?} {every_pools} {every_refuses} {resident_refuses}");
    assert!(seen.iter().all(|&n| n > 300), "{seen:?}");
    assert!(
        every_pools > 100 && every_refuses > 10 && resident_refuses > 10,
        "{every_pools} {every_refuses} {resident_refuses}"
    );
}

/// 32 diamonds from the sources `origin(slot)`.
fn chain_from(origin: impl Fn(u32) -> u32) -> Causes {
    Causes::new(law(32, |s| Cause {
        origin: origin(s),
        ..plain(s)
    }))
}

/// Two reports with 2^32 derivations each. From two sources they add up. From
/// one source they are the same evidence again: counted once when they agree,
/// refused when they do not. The number of derivations carries no weight.
///
/// FAILS IF: a second source does not raise the confidence, a repeated source
/// does, or a report's confidence depends on its number of derivations.
#[test]
fn two_sources_add_up_and_an_echo_does_not() {
    let w = asks(32);
    let read = |t: &Causes| {
        let o = observe(&w, t, 32);
        (o.count, o.origins.any)
    };
    let (n, first) = read(&chain_from(|_| 0));
    let (m, echo) = read(&chain_from(|_| 0));
    let (k, second) = read(&chain_from(|_| 1));
    assert_eq!((n, m, k), (1 << 32, 1 << 32, 1 << 32));

    let (f, c) = (230, 200);
    let alone = pool(&[(f, c, first)]).unwrap().unwrap();
    let two = pool(&[(f, c, first), (f, c, second)]).unwrap().unwrap();
    assert_eq!((alone.f, two.f), (f, f));
    assert_eq!((alone.c, two.w), (c, 2 * alone.w));
    assert!(two.c > alone.c);

    let again = pool(&[(f, c, first), (f, c, echo)]).unwrap().unwrap();
    assert_eq!((again.c, again.w, again.duplicates), (alone.c, alone.w, 1));
    assert_eq!(
        pool(&[(f, c, first), (f - 1, c, echo)]),
        Err(NalError::DependentEvidence { rows: 1 })
    );

    // One arm of every diamond: one derivation instead of 2^32.
    let mut thin = chain_from(|_| 0);
    for s in 0..32 {
        thin.set_present(slot(s, 1, 0) as usize, false);
    }
    let (one, thin) = read(&thin);
    assert_eq!(one, 1);
    assert_eq!(pool(&[(f, c, thin)]), Ok(Some(alone)));
}

/// NAL refuses two reports that share a source and does not say which. The two
/// sets do: their intersection. What is left without it can be pooled, if both
/// reports still stand.
///
/// FAILS IF: reports stay dependent after the shared sources are withdrawn, or
/// no refused pair is ever rescued, or none is lost that way.
#[test]
fn the_shared_source_is_named_and_withdrawing_it_separates_the_reports() {
    let w = asks(STAGES);
    let mut rng = Rng(23);
    let (mut rescued, mut lost) = (0, 0);
    for _ in 0..5000 {
        let mut pair: Vec<Causes> = random_reports(&mut rng)
            .into_iter()
            .take(2)
            .map(Causes::new)
            .collect();
        let stamps = |pair: &[Causes]| -> Vec<u64> {
            let any = |t| observe(&w, t, STAGES).origins.any;
            pair.iter().map(any).collect()
        };
        let before = stamps(&pair);
        if verdict(&before) != Dependent {
            continue;
        }
        for x in roots(before[0] & before[1]) {
            pair.iter_mut().for_each(|t| t.withdraw_origin(x as u32));
        }
        let standing = pair.iter().all(|t| enumerate(t, STAGES).exists);
        let after = verdict(&stamps(&pair));
        assert_eq!(after, if standing { Pooled } else { Unprovenanced });
        rescued += u32::from(standing);
        lost += u32::from(!standing);
    }
    println!("{rescued} {lost}");
    assert!(rescued > 10 && lost > 10, "{rescued} {lost}");
}

/// A report without a derivation has no sources, so NAL refuses it for missing
/// provenance. `every` would name all 64 sources there: over no derivations,
/// each source is in every one.
///
/// FAILS IF: a report nothing supports is pooled, or passes as evidence from
/// every source.
#[test]
fn a_report_without_a_derivation_is_no_evidence() {
    let w = asks(STAGES);
    let mut t = Causes::new(law(STAGES, |s| Cause {
        origin: 3,
        ..plain(s)
    }));
    t.set_present(slot(0, 0, 0) as usize, false);
    t.set_present(slot(0, 1, 1) as usize, false);
    let o = observe(&w, &t, STAGES).origins;
    assert_eq!((o.any, o.every), (0, u64::MAX));
    assert_eq!(verdict(&[o.any, 0b1]), Unprovenanced);
    assert_eq!(verdict(&[o.every]), Pooled, "why `every` is not a stamp");
}
