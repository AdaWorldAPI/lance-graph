//! D-XHG-2, "how sure?": from the sources of several answers to one strength.
//!
//! XLOG says which sources an answer rests on, the host says how far each
//! answer is trusted, and `lance_graph_nal::nal::Revision` pools the answers
//! that share nothing. [`strength`] is the call between them. The split was
//! agreed on EXO-669; naming the sources is D-XHG-2a and not built, so every
//! source set here is made by hand.
//!
//! What the call must keep:
//!
//! - One answer is one piece of evidence, however many reasons it has.
//! - A source counts once, however many answers repeat it.
//! - Answers that share a source without being repeats are not pooled.
//! - A source set that could not be completed refuses the whole question. Left
//!   out, it would make the rest look complete.
//! - Nothing is made up: no truth value, no number.
//!
//! The strength stands beside the answers. It never says whether one holds.

use lance_graph_nal::{
    nal, weight, Belief, Beliefs, Copula, Evidence, NalError, Revised, Statement,
    MAX_CONFIDENCE_CODE, WEIGHT_SCALE,
};

/// `(frequency, confidence)` in codes.
type Truth = (u8, u8);

/// What an answer rests on, as D-XHG-2a is to report it.
#[derive(Clone, Debug, PartialEq)]
enum Sources {
    /// Every source of every derivation: sorted, not empty, none twice.
    Complete(Vec<u64>),
    /// The answer does not hold.
    NoAnswer,
    /// It holds, and its sources cannot all be named.
    Unknown(Gap),
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Gap {
    /// It also rests on something being absent.
    Absence,
    /// It is a count, a sum or another aggregate.
    Aggregate,
    /// It uses a fact nobody named a source for.
    FactWithoutSource,
}

/// One answer to the question, and the host's trust in it.
#[derive(Clone, Debug)]
struct Piece {
    sources: Sources,
    truth: Option<Truth>,
}

/// Why there is no strength. `piece` counts the pieces as they were given.
#[derive(Clone, Debug, PartialEq)]
enum Refusal {
    Unknown {
        piece: usize,
        gap: Gap,
    },
    /// Not the set [`Sources::Complete`] promises.
    NotASet {
        piece: usize,
    },
    NoTruth {
        piece: usize,
    },
    /// Full confidence has no finite weight.
    Certain {
        piece: usize,
    },
    /// The sources that stand under more than one piece, sorted. NAL only says
    /// that there are some.
    Shared(Vec<u64>),
    Nal(NalError),
}

const CLASS: u32 = 0x0E01_0001;

/// All pieces speak about one conclusion; which one is the caller's business.
const CONCLUSION: Statement = Statement {
    s: 1,
    copula: Copula::Implication,
    p: 2,
};

/// The pooled strength of `pieces`; `None` when no answer holds.
fn strength(pieces: &[Piece]) -> Result<Option<Revised>, Refusal> {
    let mut held: Vec<(&[u64], Truth)> = Vec::new();
    for (piece, p) in pieces.iter().enumerate() {
        let sources = match &p.sources {
            Sources::NoAnswer => continue,
            &Sources::Unknown(gap) => return Err(Refusal::Unknown { piece, gap }),
            Sources::Complete(s) => s,
        };
        if sources.is_empty() || !sources.is_sorted_by(|a, b| a < b) {
            return Err(Refusal::NotASet { piece });
        }
        let truth = p.truth.ok_or(Refusal::NoTruth { piece })?;
        if weight(truth.1).is_none() {
            return Err(Refusal::Certain { piece });
        }
        held.push((sources, truth));
    }
    revise(&held).map_err(|e| match e {
        NalError::DependentEvidence { .. } => Refusal::Shared(shared(&held)),
        e => Refusal::Nal(e),
    })
}

fn revise(held: &[(&[u64], Truth)]) -> Result<Option<Revised>, NalError> {
    if held.is_empty() {
        return Ok(None);
    }
    let evidence: Vec<_> = (0u16..)
        .zip(held)
        .map(|(id, &(stamp, (f, c)))| {
            let Statement { s, copula, p } = CONCLUSION;
            let belief = Belief {
                s,
                copula,
                p,
                id,
                f,
                c,
            };
            Evidence { belief, stamp }
        })
        .collect();
    let beliefs = Beliefs::seal_evidence(CLASS, &evidence, 1)?;
    let b = beliefs.bind(&beliefs.witness())?;
    let r = nal::Revision::bind(&b, CONCLUSION)?;
    r.revise(&b, &mut r.scratch(&b)?)
}

/// The sources two pieces have in common. A repeat, the same sources with the
/// same truth, is one piece and shares nothing with itself.
fn shared(held: &[(&[u64], Truth)]) -> Vec<u64> {
    let mut out = Vec::new();
    for (i, a) in held.iter().enumerate() {
        for b in held[..i].iter().filter(|b| *b != a) {
            out.extend(a.0.iter().filter(|s| b.0.contains(s)));
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

// ---------------------------------------------------------------- by hand

const LIKELY: Truth = (255, 230);
const DOUBTFUL: Truth = (26, 153);

fn from(sources: &[u64], truth: Truth) -> Piece {
    Piece {
        sources: Sources::Complete(sources.to_vec()),
        truth: Some(truth),
    }
}

fn pooled(pieces: &[Piece]) -> Revised {
    strength(pieces).unwrap().expect("an answer holds")
}

/// `f`, `c` and the evidence weight: what a repeat must not move.
fn verdict(r: Revised) -> (u8, u8, i64) {
    (r.f, r.c, r.w)
}

#[test]
fn a_source_counts_once_however_many_answers_repeat_it() {
    let one = pooled(&[from(&[7], LIKELY)]);
    assert_eq!((one.f, one.c), LIKELY);
    for n in [2, 8, 50] {
        let echo = pooled(&vec![from(&[7], LIKELY); n]);
        assert_eq!(verdict(echo), verdict(one), "{n} repeats");
        assert_eq!((echo.rows, echo.duplicates), (1, n as u64 - 1));

        let own: Vec<_> = (0..n as u64).map(|s| from(&[s], LIKELY)).collect();
        let sum = pooled(&own);
        assert_eq!((sum.rows, sum.duplicates), (n as u64, 0));
        assert_eq!(sum.w, n as i64 * one.w);
        assert!(sum.c > one.c, "{n} sources");
    }
}

#[test]
fn an_answer_is_one_piece_however_many_sources_it_has() {
    let few = pooled(&[from(&[1], LIKELY), from(&[2], DOUBTFUL)]);
    let all: Vec<u64> = (10..1_010).collect();
    let many = pooled(&[from(&all, LIKELY), from(&[2], DOUBTFUL)]);
    assert_eq!(few, many);
    assert_eq!(many.rows, 2);
}

#[test]
fn shared_sources_are_refused_and_named() {
    let pieces = [
        from(&[1, 4, 6], LIKELY),
        from(&[2, 3], DOUBTFUL),
        from(&[3, 6, 9], LIKELY),
    ];
    assert_eq!(strength(&pieces), Err(Refusal::Shared(vec![3, 6])));
    // Any two that share nothing are fine.
    assert_eq!(pooled(&pieces[..2]).rows, 2);
    // The same source with another truth is a contradiction, not a repeat.
    let torn = [from(&[5], LIKELY), from(&[5], DOUBTFUL)];
    assert_eq!(strength(&torn), Err(Refusal::Shared(vec![5])));
}

/// The correction agreed on EXO-669. Each answer has two reasons, and source 2
/// stands under both answers. A list that stops after the first reason misses
/// it and pools the pair.
#[test]
fn the_first_reasons_are_not_the_sources() {
    let answers: [[&[u64]; 2]; 2] = [[&[1], &[2]], [&[3], &[2]]];
    let sources = |reasons: usize| {
        answers.map(|a| {
            let mut s = a[..reasons].concat();
            s.sort_unstable();
            from(&s, LIKELY)
        })
    };
    assert_eq!(strength(&sources(2)), Err(Refusal::Shared(vec![2])));
    let wrong = pooled(&sources(1));
    assert_eq!(wrong.rows, 2);
    assert!(wrong.c > LIKELY.1, "confidence rises on a shared source");
}

#[test]
fn an_answer_that_does_not_hold_is_no_evidence() {
    let none = Piece {
        sources: Sources::NoAnswer,
        truth: Some(DOUBTFUL),
    };
    let yes = from(&[1], LIKELY);
    let alone = pooled(std::slice::from_ref(&yes));
    assert_eq!(pooled(&[none.clone(), yes, none.clone()]), alone);
    assert_eq!(strength(&[none.clone(), none]), Ok(None));
    assert_eq!(strength(&[]), Ok(None));
}

#[test]
fn a_source_set_that_could_not_be_completed_refuses_the_question() {
    for gap in [Gap::Absence, Gap::Aggregate, Gap::FactWithoutSource] {
        for piece in 0..3 {
            let mut pieces = vec![from(&[1], LIKELY), from(&[2], LIKELY)];
            let unknown = Piece {
                sources: Sources::Unknown(gap),
                truth: Some(LIKELY),
            };
            pieces.insert(piece, unknown);
            assert_eq!(strength(&pieces), Err(Refusal::Unknown { piece, gap }));
        }
    }
}

#[test]
fn without_a_usable_truth_there_is_no_number() {
    let mut pieces = [from(&[1], LIKELY), from(&[2], LIKELY)];
    pieces[1].truth = None;
    assert_eq!(strength(&pieces), Err(Refusal::NoTruth { piece: 1 }));
    pieces[1].truth = Some((255, 255));
    assert_eq!(strength(&pieces), Err(Refusal::Certain { piece: 1 }));
}

#[test]
fn a_list_that_is_not_a_set_is_refused() {
    for bad in [&[][..], &[2, 1], &[1, 1], &[1, 2, 2, 3]] {
        let pieces = [from(&[9], LIKELY), from(bad, LIKELY)];
        let want = Err(Refusal::NotASet { piece: 1 });
        assert_eq!(strength(&pieces), want, "{bad:?}");
    }
}

// ------------------------------------------------- against a plain reference

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

/// `a / b` to the nearest whole number, halves up.
fn nearest(a: i128, b: i128) -> i128 {
    (a + b / 2).div_euclid(b)
}

/// Compares every two pieces and adds the weights up. Reads neither the call's
/// checks nor NAL's evidence classes.
fn reference(pieces: &[(Vec<u64>, Truth)]) -> Result<Truth, Vec<u64>> {
    let mut both: Vec<u64> = Vec::new();
    let mut kept: Vec<&(Vec<u64>, Truth)> = Vec::new();
    for a in pieces {
        if kept.contains(&a) {
            continue;
        }
        for b in &kept {
            both.extend(a.0.iter().filter(|s| b.0.contains(s)));
        }
        kept.push(a);
    }
    if !both.is_empty() {
        both.sort_unstable();
        both.dedup();
        return Err(both);
    }
    let one = i128::from(WEIGHT_SCALE);
    let (mut w, mut wf) = (0, 0);
    for &&(_, (f, c)) in &kept {
        let weight = nearest(one * i128::from(c), 255 - i128::from(c));
        w += weight;
        wf += weight * i128::from(f);
    }
    let c = nearest(255 * w, w + one).min(i128::from(MAX_CONFIDENCE_CODE));
    Ok((nearest(wf, w) as u8, c as u8))
}

#[test]
fn random_pieces_match_the_reference_in_any_order() {
    let mut r = Rng(0x9e37_79b9_7f4a_7c15);
    let (mut pooled, mut refused, mut repeats) = (0, 0, 0);
    for _ in 0..4_000 {
        let mut pieces: Vec<(Vec<u64>, Truth)> = Vec::new();
        for _ in 0..1 + r.below(4) {
            if !pieces.is_empty() && r.below(5) == 0 {
                let again = r.below(pieces.len() as u64) as usize;
                pieces.push(pieces[again].clone());
                repeats += 1;
                continue;
            }
            // Large ids: a source is a name, not a position.
            let mut s: Vec<u64> = (0..1 + r.below(3))
                .map(|_| u64::MAX - r.below(16) * 0x0123_4567_89ab)
                .collect();
            s.sort_unstable();
            s.dedup();
            pieces.push((s, (r.below(256) as u8, 1 + r.below(254) as u8)));
        }
        let want = reference(&pieces);
        match want {
            Ok(_) => pooled += 1,
            Err(_) => refused += 1,
        }
        for _ in 0..3 {
            let given: Vec<_> = pieces.iter().map(|(s, t)| from(s, *t)).collect();
            let got = match strength(&given) {
                Ok(r) => Ok(r.map(|r| (r.f, r.c)).expect("an answer holds")),
                Err(Refusal::Shared(s)) => Err(s),
                Err(e) => panic!("{e:?}"),
            };
            assert_eq!(got, want, "{pieces:?}");
            let turn = r.below(pieces.len() as u64) as usize;
            pieces.rotate_left(turn);
            pieces.reverse();
        }
    }
    assert!(pooled > 1_000 && refused > 1_000 && repeats > 500);
}
