//! D-CAUSE-3: "there is a mistake in the puzzle, where should I start?"
//!
//! Some conclusions are known to be wrong although they are derived; others
//! are trusted. A *repair* is a set of sources without which every wrong
//! conclusion falls and every trusted one still stands. The search returns the
//! smallest ones: no source in them can be spared.
//!
//! The table of resident edges is read once, for the sources of every link.
//! Suspects are then tried on those sets. No edge, no presence bit and no
//! epistemic state is touched; withdrawing a source for good stays the
//! caller's decision.
//!
//! This is diagnosis by minimal hitting sets: a repair has to break every
//! derivation of every wrong conclusion. The search walks no derivation list;
//! it asks for one that still stands and branches on its sources.

mod causes;
mod constitution;
mod edges;

use std::collections::BTreeSet;

use causal_edge::CausalEdge64;
use causes::{diamond, every_derivation, plain, slot, Algebra, Cause, Causes, Origins, Rng};
use constitution::call::World;
use edges::*;
use lance_graph_contract::band_reading::EdgeProvenance;
use lance_graph_contract::class_view::ClassId;
use lance_graph_contract::epistemic_state5::{
    Certification3 as C, Epi5Declarations, Epi5Gen, Epi5Reading, Topology2 as T,
};
use lance_graph_contract::rail_geometry::RailAxis;
use lance_graph_planner::chain_replay::ChainStep;
use lance_graph_planner::nars::belief::{CStmt, Copula};
use lance_graph_planner::nars::support::{Ablation, ChainId, DerivationLedger, Law};
use lance_graph_planner::nars::truth::TruthValue;
use lance_graph_planner::pearl::{dehydrate, Reading};

/// The conclusion that junction `from` leads to junction `to`.
type Claim = (usize, usize);

fn bits(set: u64) -> impl Iterator<Item = u32> {
    (0..64).filter(move |x| set >> x & 1 == 1)
}

// -------------------------------------------------------------- the search

/// The sources of one derivation, the one with fewer where there is a choice.
#[derive(Clone, Copy, Debug, PartialEq)]
struct One(Option<u64>);

impl Algebra for One {
    const NONE: Self = One(None);
    const DONE: Self = One(Some(0));
    fn or(self, o: Self) -> Self {
        One(match (self.0, o.0) {
            (Some(a), Some(b)) if b.count_ones() < a.count_ones() => Some(b),
            (a, b) => a.or(b),
        })
    }
    fn and(self, o: Self) -> Self {
        One(self.0.zip(o.0).map(|(a, b)| a | b))
    }
}

/// The sources of every link, read once.
struct Board(Vec<u64>);

impl Board {
    fn read(w: &World, t: &Edges, stages: usize) -> Self {
        let mut leaves = Leaves::new(stages, t.edge.len(), GIVENS);
        leaves.read(w, t);
        Board(leaves.origins.iter().map(|o| o.any).collect())
    }

    fn stages(&self) -> usize {
        self.0.len() / 4
    }

    /// Fold one claim as if the sources `without` were gone.
    fn fold<A: Algebra>(&self, (from, to): Claim, without: u64, leaf: impl Fn(u64) -> A) -> A {
        let (stages, _) = self.0[4 * from..4 * to].as_chunks::<4>();
        stages.iter().fold(A::DONE, |sofar, links| {
            sofar.and(diamond(&links.map(|set| leaf(set & !without))))
        })
    }

    fn holds(&self, c: Claim, without: u64) -> bool {
        self.fold(c, without, |set| set != 0)
    }

    /// The sources every derivation of the claim needs.
    fn every(&self, c: Claim) -> u64 {
        self.fold(c, 0, |set| {
            if set == 0 {
                return Origins::NONE;
            }
            let every = if set.is_power_of_two() { set } else { 0 };
            Origins { any: set, every }
        })
        .every
    }

    /// The sources that explain the mistake alone: every wrong claim needs
    /// them, no trusted one does.
    fn suspects(&self, wrong: &[Claim], right: &[Claim]) -> u64 {
        let needed = wrong.iter().fold(!0, |s, &c| s & self.every(c));
        right.iter().fold(needed, |s, &c| s & !self.every(c))
    }

    /// Every smallest repair of at most `most` sources, the shorter ones
    /// first. A set that costs a trusted claim is dropped with everything
    /// above it, because taking more away never brings a claim back.
    fn repairs(&self, wrong: &[Claim], right: &[Claim], most: u32) -> Vec<u64> {
        let mut found: Vec<u64> = vec![];
        let mut open = BTreeSet::from([0]);
        for _ in 0..=most {
            let mut next = BTreeSet::new();
            for gone in open {
                if found.iter().any(|f| f & !gone == 0)
                    || right.iter().any(|&c| !self.holds(c, gone))
                {
                    continue;
                }
                let lowest = |set: u64| One((set != 0).then_some(set.isolate_lowest_one()));
                let standing = wrong.iter().find_map(|&c| self.fold(c, gone, lowest).0);
                match standing {
                    None => found.push(gone),
                    Some(sources) => next.extend(bits(sources).map(|x| gone | 1 << x)),
                }
            }
            open = next;
        }
        found
    }

    /// The single steps `j(k) -> j(k + 1)` that stand now and fall with `gone`.
    fn falls(&self, gone: u64) -> Vec<usize> {
        (0..self.stages())
            .filter(|&k| self.holds((k, k + 1), 0) && !self.holds((k, k + 1), gone))
            .collect()
    }
}

// ----------------------------------------------------------- the reference

type Rows = Vec<(u32, u32)>; // (source, slot)

fn table(rows: &Rows) -> Edges {
    Edges::new(rows.iter().map(|&(from, s)| (from, cause(s))))
}

/// The sources of each derivation of a claim, by walking all of them. Uses no
/// fold and no set algebra of the search.
fn derivations(rows: &Rows, (from, to): Claim) -> Vec<u64> {
    let (low, high) = (slot(from, 0, 0), slot(to, 0, 0));
    let part = Causes::new(rows.iter().filter(|r| (low..high).contains(&r.1)).map(
        |&(origin, s)| Cause {
            origin,
            ..plain(s - low)
        },
    ));
    let mut all = vec![];
    every_derivation(&part, to - from, &mut |path| {
        all.push(path.iter().fold(0, |s, &i| s | 1 << part.origin[i]));
    });
    all
}

/// Try every subset of the first `sources` sources.
fn all_repairs(rows: &Rows, wrong: &[Claim], right: &[Claim], sources: u32) -> Vec<u64> {
    let list = |cs: &[Claim]| -> Vec<_> { cs.iter().map(|&c| derivations(rows, c)).collect() };
    let (wrong, right) = (list(wrong), list(right));
    let stands = |ds: &Vec<u64>, gone: u64| ds.iter().any(|d| d & gone == 0);
    let works: Vec<u64> = (0..1 << sources)
        .filter(|&g| wrong.iter().all(|d| !stands(d, g)) && right.iter().all(|d| stands(d, g)))
        .collect();
    let smaller = |a: u64, b: u64| a != b && a & !b == 0;
    let least = |g: &&u64| !works.iter().any(|&o| smaller(o, **g));
    works.iter().filter(least).copied().collect()
}

fn claims(stages: usize) -> Vec<Claim> {
    let to = |f| (f + 1..=stages).map(move |t| (f, t));
    (0..stages).flat_map(to).collect()
}

/// Each link comes from no, one or two sources.
fn random_rows(r: &mut Rng, stages: usize, sources: u64) -> Rows {
    let mut rows = vec![];
    for s in 0..4 * stages as u32 {
        for _ in 0..[0, 1, 1, 1, 1, 2][r.below(6) as usize] {
            rows.push((r.below(sources) as u32, s));
        }
    }
    rows
}

/// Move up to `n` random claims out of `from`.
fn draw(r: &mut Rng, from: &mut Vec<Claim>, n: u64) -> Vec<Claim> {
    let n = n.min(from.len() as u64);
    (0..n)
        .map(|_| from.swap_remove(r.below(from.len() as u64) as usize))
        .collect()
}

// --------------------------------------------------------------- the tests

/// FAILS IF: on any random table the search misses a smallest repair that
/// trying all subsets finds, or names one that is not; or one read of the sets
/// gives other single suspects than the search; or a kind of answer is rare.
#[test]
fn the_search_finds_every_smallest_repair() {
    const STAGES: usize = 3;
    const SOURCES: u32 = 6;
    let w = world();
    let mut r = Rng(5);
    let mut sizes = [0; 5];
    let mut no_repair = 0;
    for case in 0..2000 {
        let rows = random_rows(&mut r, STAGES, SOURCES.into());
        let board = Board::read(&w, &table(&rows), STAGES);
        let mut held = claims(STAGES);
        held.retain(|&c| board.holds(c, 0));
        let (n, m) = (1 + r.below(2), r.below(3));
        let wrong = draw(&mut r, &mut held, n);
        let right = draw(&mut r, &mut held, m);
        if wrong.is_empty() {
            continue;
        }
        let want = all_repairs(&rows, &wrong, &right, SOURCES);
        let mut got = board.repairs(&wrong, &right, SOURCES);
        got.sort_unstable();
        assert_eq!(got, want, "case {case}: {wrong:?} wrong, {right:?} right");

        let singles = want.iter().filter(|g| g.count_ones() == 1);
        let singles = singles.fold(0, |s, g| s | g);
        assert_eq!(board.suspects(&wrong, &right), singles, "case {case}");

        no_repair += u32::from(want.is_empty());
        for g in want {
            sizes[g.count_ones() as usize] += 1;
        }
    }
    println!("repairs by size {sizes:?}, none possible {no_repair}");
    assert_eq!(sizes[0], 0, "a wrong claim that stands needs a repair");
    assert!(sizes[1..4].iter().all(|&n| n > 50) && no_repair > 50);
}

const D: usize = 32;

/// 32 diamonds, each from a source of its own; the arms of `split` come from
/// two sources, 40 and 41.
fn wide(split: Option<usize>) -> Rows {
    (0..4 * D as u32)
        .map(|s| {
            let stage = s as usize / 4;
            let own = if split == Some(stage) {
                40 + s / 2 % 2
            } else {
                stage as u32
            };
            (own, s)
        })
        .collect()
}

/// A conclusion with 2^32 derivations is wrong. Alone it accuses all 32
/// sources. Two trusted parts of the chain leave one, in the same single read.
/// When that step rests on two independent sources, no single source explains
/// the mistake and the pair does.
///
/// FAILS IF: the trusted parts do not narrow the suspects to the one step
/// between them, or withdrawing the answer from a copy does not do what the
/// search said.
#[test]
fn trusted_parts_narrow_four_billion_derivations_to_one_step() {
    let w = world();
    let whole = (0, D);
    let around = [(0, 5), (6, D)];

    let t = table(&wide(None));
    assert_eq!(read(&w, &t, D, GIVENS).count, 1 << 32);
    let board = Board::read(&w, &t, D);
    assert_eq!(board.suspects(&[whole], &[]).count_ones(), 32);
    assert_eq!(board.suspects(&[whole], &around), 1 << 5);

    let rows = wide(Some(5));
    let board = Board::read(&w, &table(&rows), D);
    assert_eq!(board.suspects(&[whole], &around), 0);
    let pair = 1 << 40 | 1 << 41;
    assert_eq!(board.repairs(&[whole], &around, 2), [pair]);
    assert_eq!(board.falls(pair), [5]);

    let mut copy = table(&rows);
    copy.set_origin(40, false);
    assert!(
        Board::read(&w, &copy, D).holds(whole, 0),
        "one is not enough"
    );
    copy.set_origin(41, false);
    let after = Board::read(&w, &copy, D);
    assert!(!after.holds(whole, 0));
    assert!(around.iter().all(|&c| after.holds(c, 0)));
}

/// The share of `of` that names bad sources only: the chance that a pick
/// among them is right.
fn share(of: &[u64], bad: u64) -> f64 {
    of.iter().filter(|&g| g & !bad == 0).count() as f64 / of.len() as f64
}

/// The entries with the highest score.
fn best(of: &[u64], score: impl Fn(u64) -> i64) -> Vec<u64> {
    let top = of.iter().map(|&g| score(g)).max().unwrap();
    of.iter().copied().filter(|&g| score(g) == top).collect()
}

/// One or two sources of a random table are bad. A claim is wrong when it
/// stands only because of them. The search is told some of the wrong claims
/// and some of the others.
///
/// A repair made of bad sources alone is always in the list. How likely the
/// first pick is one of those depends on how much is reported. Picking among
/// the repairs with the fewest sources is compared with blaming the source
/// that the most wrong claims use, and with going by damage: least first or
/// most first. Damage is no guide. Which of the two is better changes with
/// what was reported. A likely reason, not tested here: a bad source also
/// carries wrong claims that nobody has reported yet.
///
/// FAILS IF: the bad sources are ever missed, more reports do not help, blaming
/// the most used source does as well, or one order by damage always wins.
#[test]
fn more_reports_help_and_damage_is_no_guide() {
    const STAGES: usize = 4;
    const SOURCES: u64 = 8;
    let w = world();
    let mut table_of = vec![];
    for (told_wrong, told_right) in [(1, 0), (1, 3), (99, 99)] {
        let mut r = Rng(9);
        let (mut cases, mut listed) = (0, 0);
        let mut right_pick = [0.0; 4];
        for _ in 0..3000 {
            let rows = random_rows(&mut r, STAGES, SOURCES);
            let bad = 1 << r.below(SOURCES) | 1 << r.below(SOURCES);
            let board = Board::read(&w, &table(&rows), STAGES);
            let mut held = claims(STAGES);
            held.retain(|&c| board.holds(c, 0));
            let (mut sound, mut unsound): (Vec<_>, Vec<_>) =
                held.into_iter().partition(|&c| board.holds(c, bad));
            let wrong = draw(&mut r, &mut unsound, told_wrong);
            let right = draw(&mut r, &mut sound, told_right);
            if wrong.is_empty() {
                continue;
            }
            let repairs = board.repairs(&wrong, &right, 2);
            assert!(share(&repairs, bad) > 0.0, "always in the list");
            cases += 1;
            listed += repairs.len();

            let fewest = best(&repairs, |g| -i64::from(g.count_ones()));
            let damage = |g| board.falls(g).len() as i64;
            let sources: Vec<u64> = (0..SOURCES).map(|x| 1 << x).collect();
            let uses = |x: u64| {
                let any = |&&c: &&Claim| {
                    let leaf = |set| match set {
                        0 => Origins::NONE,
                        any => Origins { any, every: 0 },
                    };
                    board.fold(c, 0, leaf).any & x != 0
                };
                wrong.iter().filter(any).count() as i64
            };
            for (sum, picks) in right_pick.iter_mut().zip([
                &fewest,
                &best(&fewest, |g| -damage(g)),
                &best(&fewest, damage),
                &best(&sources, uses),
            ]) {
                *sum += share(picks, bad);
            }
        }
        let [fewest, least, most, used] = right_pick.map(|s| s / f64::from(cases));
        let listed = listed as f64 / f64::from(cases);
        println!(
            "told {told_wrong}/{told_right}: {cases} cases, {listed:.2} repairs; first pick right: \
             fewest {fewest:.3}, least damage {least:.3}, most damage {most:.3}, most used {used:.3}"
        );
        assert!(cases > 1000 && fewest > used + 0.1);
        table_of.push((fewest, listed, least > most));
    }
    assert!(table_of.is_sorted_by(|a, b| a.0 < b.0 && a.1 > b.1));
    assert!(table_of.iter().any(|t| t.2) && table_of.iter().any(|t| !t.2));
}

// ---------------------------------------------- the shipped second opinions

const CLASS: ClassId = 0x7F0E;
const RAIL: RailAxis = RailAxis::Taxonomy;

fn junction(stage: usize) -> u8 {
    3 * stage as u8
}

/// The present edges as `pearl::dehydrate` takes them.
fn steps(t: &Edges) -> Vec<ChainStep> {
    t.edges().map(|e| (0, e)).collect()
}

/// The conclusions that fall with a repair, said before anything is withdrawn,
/// are the ones `pearl::dehydrate` lowers after it was withdrawn from a copy.
///
/// FAILS IF: the two differ on any step of any repair, a step is said to fall
/// that never stood, or `dehydrate` moves a certification.
#[test]
fn what_falls_with_a_suspect_is_what_dehydrate_lowers() {
    const STAGES: usize = 8;
    let mut d = Epi5Declarations::new();
    let generation = Epi5Gen::V1;
    d.declare(CLASS, RAIL, Epi5Reading { generation });
    let reading = Reading {
        declarations: &d,
        class: CLASS,
        rail: RAIL,
        provenance: EdgeProvenance::V2Stamped,
    };
    let w = world();
    let mut r = Rng(21);
    let (mut lowered, mut kept) = (0, 0);
    for _ in 0..300 {
        let rows = random_rows(&mut r, STAGES, 12);
        let t = table(&rows);
        let board = Board::read(&w, &t, STAGES);
        let mut held = claims(STAGES);
        held.retain(|&c| board.holds(c, 0));
        let wrong = draw(&mut r, &mut held, 1);
        for gone in board.repairs(&wrong, &[], 2) {
            let said = board.falls(gone);
            assert!(said.iter().all(|&k| board.holds((k, k + 1), 0)), "stood");
            let mut copy = table(&rows);
            bits(gone).for_each(|x| copy.set_origin(x, false));
            let sealed = steps(&copy);
            for k in (0..STAGES).filter(|&k| board.holds((k, k + 1), 0)) {
                let with = |t| edge(junction(k), P, junction(k + 1), state(t, C::Causes));
                let e: CausalEdge64 = with(T::IndirectKnown);
                let after = dehydrate(e, &sealed, reading).unwrap();
                let falls = said.contains(&k);
                let want = if falls {
                    T::IndirectUnknown
                } else {
                    T::IndirectKnown
                };
                assert_eq!(after, with(want));
                lowered += u32::from(falls);
                kept += u32::from(!falls);
            }
        }
    }
    assert!(lowered > 200 && kept > 200, "{lowered} {kept}");
}

/// The derivation ledger, which searches proofs, agrees about every repair:
/// under its ablation the wrong claims have no evidence and the trusted ones
/// do. With one source of the repair put back, some wrong claim stands again.
///
/// FAILS IF: the ledger disagrees about any claim.
#[test]
fn the_derivation_ledger_confirms_every_repair() {
    const STAGES: usize = 3;
    let stmt = |(from, to): (u8, u8)| CStmt {
        s: from.into(),
        cop: Copula::Impl,
        p: to.into(),
    };
    let claim = |c: Claim| stmt((junction(c.0), junction(c.1)));
    let w = world();
    let mut r = Rng(33);
    let mut confirmed = 0;
    for _ in 0..150 {
        let rows = random_rows(&mut r, STAGES, 6);
        let mut l = DerivationLedger::new();
        for &(source, s) in &rows {
            let e = cause(s);
            let truth = TruthValue::new(0.9, 0.9);
            l.observe(stmt((e.s_idx(), e.o_idx())), truth, source);
        }
        let mut derive = |a, b, c| {
            let premises = [stmt((a, b)), stmt((b, c))];
            l.derive(ChainId(1), Law::Deduction, premises, stmt((a, c)))
                .unwrap();
        };
        for k in 0..STAGES {
            for middle in [junction(k) + 1, junction(k) + 2] {
                derive(junction(k), middle, junction(k + 1));
            }
            for from in 0..k {
                derive(junction(from), junction(k), junction(k + 1));
            }
        }
        let holds = |c: Claim, gone: u64| {
            let gone: Vec<u32> = bits(gone).collect();
            l.pooled(claim(c), &Ablation::sources(&gone))
                .unwrap()
                .is_some()
        };
        let board = Board::read(&w, &table(&rows), STAGES);
        let mut held = claims(STAGES);
        held.retain(|&c| board.holds(c, 0));
        let wrong = draw(&mut r, &mut held, 2);
        let right = draw(&mut r, &mut held, 1);
        for gone in board.repairs(&wrong, &right, 3) {
            assert!(wrong.iter().all(|&c| !holds(c, gone)));
            assert!(right.iter().all(|&c| holds(c, gone)));
            for x in bits(gone) {
                assert!(wrong.iter().any(|&c| holds(c, gone & !(1 << x))));
            }
            confirmed += 1;
        }
    }
    assert!(confirmed > 100, "{confirmed}");
}

/// The limit: blame falls on whole sources. When one source carries a trusted
/// claim and the wrong one, no set of sources separates them, and the search
/// says so instead of naming the least bad set.
///
/// FAILS IF: it names a source although a trusted claim falls with it, or
/// names none once that claim is no longer trusted.
#[test]
fn a_source_that_is_right_and_wrong_is_not_blamed() {
    let w = world();
    let rows: Rows = (0..8).map(|s| (3, s)).collect();
    let board = Board::read(&w, &table(&rows), 2);
    assert_eq!(board.suspects(&[(1, 2)], &[(0, 1)]), 0);
    assert!(board.repairs(&[(1, 2)], &[(0, 1)], 6).is_empty());
    assert_eq!(board.repairs(&[(1, 2)], &[], 6), [1 << 3]);
}
