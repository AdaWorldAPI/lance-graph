//! D-CAUSE-1: the questions of D-CAUSE-0 asked of resident `CausalEdge64`
//! edges, and what the same fold says about their bits 59..63.
//!
//! D-CAUSE-0 invented a row for its causes. Here a cause is an edge: subject,
//! predicate and object, thought lane and epistemic state, with its source
//! beside it. The references are the shipped `pearl::hydrate`,
//! `pearl::dehydrate` and `DerivationLedger`, and the full enumeration.
//! Nothing here is a writer for bits 59..63.

mod causes;
mod constitution;
mod edges;

use causal_edge::CausalEdge64;
use causes::{ends, enumerate, slot, Algebra, Cause, Causes, Origins, Rng};
use edges::*;
use lance_graph_contract::band_reading::EdgeProvenance;
use lance_graph_contract::class_view::ClassId;
use lance_graph_contract::epistemic_state5::{
    Certification3 as C, Epi5Declarations, Epi5Gen, Epi5Reading, EpistemicState5, Topology2 as T,
};
use lance_graph_contract::rail_geometry::RailAxis;
use lance_graph_planner::chain_replay::ChainStep;
use lance_graph_planner::nars::belief::{CStmt, Copula};
use lance_graph_planner::nars::support::{Ablation, ChainId, DerivationLedger, Law};
use lance_graph_planner::nars::truth::TruthValue;
use lance_graph_planner::pearl::{dehydrate, hydrate, Hydration, Reading};

const D: usize = 32;
const ALL: u64 = 1 << D;
const CLASS: ClassId = 0x7F0E;
const RAIL: RailAxis = RailAxis::Taxonomy;

fn declarations() -> Epi5Declarations {
    let mut d = Epi5Declarations::new();
    let generation = Epi5Gen::V1;
    d.declare(CLASS, RAIL, Epi5Reading { generation });
    d
}

fn reading(d: &Epi5Declarations) -> Reading<'_> {
    Reading {
        declarations: d,
        class: CLASS,
        rail: RAIL,
        provenance: EdgeProvenance::V2Stamped,
    }
}

fn state_of(e: CausalEdge64) -> EpistemicState5 {
    EpistemicState5::decode(Epi5Gen::V1, e.epistemic_raw5()).unwrap()
}

fn plain(stages: usize) -> Edges {
    Edges::new((0..4 * stages as u32).map(|s| (s % 64, cause(s))))
}

/// The present edges as `pearl::hydrate` takes them.
fn steps(t: &Edges) -> Vec<ChainStep> {
    t.edges().map(|e| (0, e)).collect()
}

const fn junction(stage: usize) -> u8 {
    3 * stage as u8
}

/// The two intermediates between a junction and the next.
fn middles(stage: usize) -> [u8; 2] {
    [junction(stage) + 1, junction(stage) + 2]
}

// --------------------------------------------------- the questions, on edges

/// 128 edges answer for 2^32 derivations. On small chains the answers equal
/// the enumeration, with absent and repeated edges, and with frequency,
/// confidence, activation and state set at random.
///
/// FAILS IF: count or origins differ from the full data, or a field the
/// question does not name changes the answer.
#[test]
fn edges_answer_what_their_derivations_would() {
    let w = world();
    let o = read(&w, &plain(D), D, GIVENS);
    assert_eq!(o.count, ALL);
    assert_eq!((o.origins.any, o.origins.every), (u64::MAX, 0));

    const SMALL: usize = 5;
    let mut rng = Rng(1);
    let (mut none, mut repeated) = (0, 0);
    for _ in 0..60 {
        let mut rows = Vec::new();
        for s in 0..4 * SMALL as u32 {
            for _ in 0..[0, 1, 1, 1, 1, 1, 1, 2][rng.below(8) as usize] {
                rows.push((rng.below(6) as u32, s));
            }
        }
        let t = Causes::new(rows.iter().map(|&(origin, slot)| Cause {
            slot,
            origin,
            cost: 1,
            sign: 1,
        }));
        let e = Edges::new(rows.iter().map(|&(origin, s)| {
            let st = state(T::ALL[rng.below(4) as usize], C::ALL[rng.below(6) as usize]);
            let mut e = cause(s)
                .with_epistemic_raw5(st.raw())
                .with_activation(rng.below(16) as i8 - 8);
            e.set_frequency_u8(rng.below(256) as u8);
            e.set_confidence_u8(rng.below(256) as u8);
            (origin, e)
        }));
        let want = enumerate(&t, SMALL);
        let got = read(&w, &e, SMALL, GIVENS);
        assert_eq!((got.count, got.origins), (want.count, want.origins));
        none += u32::from(want.count == 0);
        repeated += u32::from(want.count > 1 << SMALL);
    }
    assert!(none > 5 && repeated > 5, "{none} {repeated}");
}

/// FAILS IF: an edge of another relation, or the same relation the other way
/// round, stands in for a cause.
#[test]
fn only_the_relations_own_edges_take_part() {
    let w = world();
    let d = declarations();
    let (s, o) = (junction(4), middles(4)[0]);
    let direct = state(T::Direct, C::Causes);
    for (foreign, count) in [
        (edge(s, P, o, direct), ALL),
        (edge(s, P + 1, o, direct), ALL / 2),
        (edge(o, P, s, direct), ALL / 2),
    ] {
        let mut t = plain(D);
        t.edge[slot(4, 0, 0) as usize] = foreign.0;
        assert_eq!(read(&w, &t, D, GIVENS).count, count);
        let q = edge(s, P, junction(5), state(T::IndirectUnknown, C::Open));
        let (_, h) = hydrate(q, (s, o, junction(5)), &steps(&t), reading(&d)).unwrap();
        assert_eq!(h == Hydration::Hydrated, count == ALL, "hydrate agrees");
    }
}

/// Subject and object are palette codes, not identities. With 97 vertices in
/// 90 codes, seven vertices share a code with another.
///
/// FAILS IF: shared codes leave the count alone (then the edge names its
/// vertices after all).
#[test]
fn an_edge_names_palette_codes_and_not_vertices() {
    let w = world();
    let code = |v: u32| (v % 90) as u8;
    let direct = state(T::Direct, C::Causes);
    let t = Edges::new((0..4 * D as u32).map(|x| {
        let (s, o) = ends(x);
        (0, edge(code(s), P, code(o), direct))
    }));
    let got = Leaves::coded(D, t.edge.len(), GIVENS, code).read(&w, &t);
    // Two diamonds lie on top of two others: each leaf there counts both, so
    // four diamonds have 2 * 2 * 2 derivations instead of 2.
    assert_eq!(got.count, ALL << (2 * 4));
}

// ------------------------------------------------ topology as a consequence

/// The conclusion `j(k) -> j(k + 1)` that a diamond stands for.
fn conclusion(stage: usize) -> CausalEdge64 {
    let st = state(T::IndirectUnknown, C::Causes);
    edge(junction(stage), P, junction(stage + 1), st)
}

/// Offer both intermediates of a diamond to the shipped gate.
fn hydrated(
    mut e: CausalEdge64,
    stage: usize,
    sealed: &[ChainStep],
    r: Reading<'_>,
) -> CausalEdge64 {
    for m in middles(stage) {
        e = hydrate(e, (junction(stage), m, junction(stage + 1)), sealed, r)
            .unwrap()
            .0;
    }
    e
}

/// Causes come and go 400 times. One copy of the 32 conclusions is carried
/// along and offered to `hydrate` alone after every step, never lowered.
/// Another is hydrated from nothing each time: that is what the evidence says.
///
/// The fold over the causes agrees with the evidence every time, so the
/// topology bits need not be stored to be known. It also names the carried
/// edges that have gone stale, and rewriting those two bits from it gives the
/// evidence's edge in all 64. `pearl::dehydrate` gets the same edge from the
/// chain, without the fold.
///
/// FAILS IF: the fold and a fresh hydration differ on any diamond, a carried
/// edge is wrong in any other way than by outliving its last intermediate, or
/// one of the two corrections misses or touches another bit.
#[test]
fn the_topology_follows_from_the_present_edges() {
    let w = world();
    let d = declarations();
    let r = reading(&d);
    let mut t = plain(D);
    let mut leaves = Leaves::new(D, t.edge.len(), GIVENS);
    let mut carried: Vec<_> = (0..D).map(conclusion).collect();
    let mut rng = Rng(7);
    let (mut stale, mut known) = (0, 0);
    for _ in 0..400 {
        let i = rng.below(t.edge.len() as u64) as usize;
        t.set_present(i, !t.is_present(i));
        leaves.read(&w, &t);
        let sealed = steps(&t);
        for (k, carried) in carried.iter_mut().enumerate() {
            let fold = causes::chain(&leaves.count[4 * k..4 * k + 4]) > 0;
            let fresh = hydrated(conclusion(k), k, &sealed, r);
            assert_eq!(state_of(fresh).topology() == T::IndirectKnown, fold);

            *carried = hydrated(*carried, k, &sealed, r);
            let says = state_of(*carried);
            assert!(says.topology() == T::IndirectKnown || !fold);
            stale += u32::from(*carried != fresh);
            known += u32::from(fold);

            let from_fold = if fold {
                T::IndirectKnown
            } else {
                T::IndirectUnknown
            };
            let corrected = carried.with_epistemic_raw5(says.with_topology(from_fold).raw());
            assert_eq!(corrected, fresh);
            assert_eq!(dehydrate(*carried, &sealed, r).unwrap(), fresh);
        }
    }
    assert!(stale > 1000 && known > 1000, "{stale} {known}");
}

/// `hydrate` asks for one intermediate and two bindings. Over a longer path
/// it needs conclusions stored on the way, and those outlive their causes.
///
/// FAILS IF: some vertex hydrates the whole chain from its causes alone, or
/// the stored halves stop hydrating it once both arms of a diamond under them
/// are broken. `dehydrate` is no way out: it keeps the edge until the stored
/// halves are taken out of the chain.
#[test]
fn a_long_path_is_seen_by_the_fold_and_not_by_one_intermediate() {
    let w = world();
    let d = declarations();
    let r = reading(&d);
    let (a, y) = (junction(0), junction(D));
    let q = edge(a, P, y, state(T::IndirectUnknown, C::Open));
    let mut t = plain(D);
    assert_eq!(read(&w, &t, D, GIVENS).count, ALL);
    for b in 0..=u8::MAX {
        let (after, h) = hydrate(q, (a, b, y), &steps(&t), r).unwrap();
        assert!(h != Hydration::Hydrated && after == q, "through {b}");
    }

    let half = junction(D / 2);
    let known = state(T::IndirectKnown, C::Open);
    let halves = [edge(a, P, half, known), edge(half, P, y, known)];
    // Both arms of diamond 3 go: nothing connects the ends any more.
    t.set_present(slot(3, 0, 0) as usize, false);
    t.set_present(slot(3, 1, 1) as usize, false);
    assert_eq!(read(&w, &t, D, GIVENS).count, 0);
    let mut sealed = steps(&t);
    sealed.extend(halves.map(|e| (0, e)));
    let (_, h) = hydrate(q, (a, half, y), &sealed, r).unwrap();
    assert_eq!(h, Hydration::Hydrated, "a stored consequence, now wrong");
    let q = edge(a, P, y, known);
    assert_eq!(dehydrate(q, &sealed, r).unwrap(), q);
    let lowered = dehydrate(q, &steps(&t), r).unwrap();
    assert_eq!(state_of(lowered).topology(), T::IndirectUnknown);
}

// ------------------------------------------------------ evidence and sources

fn stmt(s: u8, p: u8) -> CStmt {
    let (s, p) = (s.into(), p.into());
    let cop = Copula::Impl;
    CStmt { s, cop, p }
}

/// The present edges as observations, and every deduction the chain allows.
fn ledger(t: &Edges, stages: usize) -> DerivationLedger {
    let mut l = DerivationLedger::new();
    for i in (0..t.edge.len()).filter(|&i| t.is_present(i)) {
        let e = CausalEdge64(t.edge[i]);
        let truth = TruthValue::new(0.9, 0.9);
        l.observe(stmt(e.s_idx(), e.o_idx()), truth, t.origin[i]);
    }
    let mut derive = |a, b, c| {
        l.derive(
            ChainId(1),
            Law::Deduction,
            [stmt(a, b), stmt(b, c)],
            stmt(a, c),
        )
        .unwrap();
    };
    for k in 0..stages {
        for m in middles(k) {
            derive(junction(k), m, junction(k + 1));
        }
        if k > 0 {
            derive(junction(0), junction(k), junction(k + 1));
        }
    }
    l
}

/// The set of origins every derivation needs answers "what if this source
/// were withdrawn?" for each source, without withdrawing it. The ledger,
/// which searches proofs, and the fold after the withdrawal say the same.
/// For two sources at once the set is not enough and the fold still is.
///
/// FAILS IF: the set is wrong about any single source, the fold and the ledger
/// differ about any pair, or no pair defeats the set.
#[test]
fn every_withdrawal_agrees_with_the_derivation_ledger() {
    const SMALL: usize = 3;
    const SOURCES: u32 = 5;
    let w = world();
    let mut rng = Rng(3);
    let (mut needed, mut spared, mut beyond) = (0, 0, 0);
    for _ in 0..40 {
        let rows: Vec<_> = (0..4 * SMALL as u32)
            .map(|s| (rng.below(SOURCES.into()) as u32, s))
            .collect();
        let rows: Vec<_> = rows.into_iter().filter(|_| rng.below(8) > 0).collect();
        let mut t = Edges::new(rows.iter().map(|&(origin, s)| (origin, cause(s))));
        let l = ledger(&t, SMALL);
        let whole = stmt(junction(0), junction(SMALL));
        let holds = |gone: &[u32]| {
            let a = Ablation::sources(gone);
            l.pooled(whole, &a).unwrap().is_some()
        };
        let mut leaves = Leaves::new(SMALL, t.edge.len(), GIVENS);
        let base = leaves.read(&w, &t);
        assert_eq!(base.count > 0, holds(&[]));
        if base.count == 0 {
            continue;
        }
        for x in 0..SOURCES {
            let set_says = base.origins.every >> x & 1 == 0;
            assert_eq!(set_says, holds(&[x]), "without {x}");
            needed += u32::from(!set_says);
            spared += u32::from(set_says);
            for y in 0..x {
                t.set_origin(x, false);
                t.set_origin(y, false);
                let fold = leaves.read(&w, &t).count > 0;
                t.set_origin(x, true);
                t.set_origin(y, true);
                assert_eq!(fold, holds(&[x, y]), "without {x} and {y}");
                let set_says = base.origins.every & (1 << x | 1 << y) == 0;
                assert!(set_says || !fold);
                beyond += u32::from(set_says && !fold);
            }
        }
    }
    assert!(
        needed > 10 && spared > 10 && beyond > 10,
        "{needed} {spared} {beyond}"
    );
}

// ------------------------------------------------- lanes and certifications

/// W names the thought an edge belongs to. A premise is then a choice of
/// lanes: the givens, or the givens and one thought. Nothing is copied and no
/// presence bit moves.
///
/// `hydrate` does not read W. Its caller must leave the thoughts out of the
/// chain it calls sealed.
///
/// FAILS IF: a thought's edge counts among the givens or in another thought,
/// or hydration starts to tell the lanes apart.
#[test]
fn a_premise_is_a_choice_of_thought_lanes() {
    let w = world();
    let d = declarations();
    let broken = [slot(7, 0, 0), slot(7, 1, 0)];
    let mut rows: Vec<_> = (0..4 * D as u32)
        .filter(|s| !broken.contains(s))
        .map(|s| (0, cause(s)))
        .collect();
    // Thought 5 supposes the missing cause of one arm, thought 9 repeats a
    // cause that is there.
    rows.push((1, cause(broken[0]).with_w_slot(5)));
    rows.push((2, cause(slot(7, 0, 1)).with_w_slot(9)));
    let t = Edges::new(rows);
    let ask = |lanes: &[u8]| read(&w, &t, D, Admit { lanes, ..GIVENS });
    assert_eq!(ask(&[0]).count, 0);
    assert_eq!(ask(&[0, 9]).count, 0);
    let supposed = ask(&[0, 5]);
    assert_eq!(supposed.count, ALL / 2);
    assert_eq!(supposed.origins.every, 0b11, "it rests on the supposition");
    assert_eq!(
        ask(&[0, 5, 9]).count,
        ALL,
        "the repeated cause is a second way"
    );
    assert_eq!(ask(&[5]).count, 0, "a thought alone is no chain");

    let after = hydrated(conclusion(7), 7, &steps(&t), reading(&d));
    assert_eq!(state_of(after).topology(), T::IndirectKnown);
    let givens: Vec<_> = steps(&t)
        .into_iter()
        .filter(|s| s.1.w_slot() == 0)
        .collect();
    assert_eq!(
        hydrated(conclusion(7), 7, &givens, reading(&d)),
        conclusion(7)
    );
}

/// EPI5 says which edges are causes and which only candidates, so a question
/// can ask what holds on causes alone. The reserved codes 6 and 7 take part in
/// nothing, as their projection is refused.
///
/// The fold says what a derivation rests on. It certifies nothing.
///
/// FAILS IF: any set of admitted certifications gives another answer than the
/// enumeration over the edges that project to one of them.
#[test]
fn a_question_can_ask_for_causes_alone() {
    const SMALL: usize = 3;
    let w = world();
    let d = declarations();
    let mut rng = Rng(5);
    let (mut causes_alone, mut only_with_candidates, mut refused) = (0, 0, 0);
    for _ in 0..60 {
        let raw: Vec<u8> = (0..8 * SMALL)
            .map(|_| match rng.below(16) {
                0 => 6 << 2,
                1 => 7 << 2,
                2..6 => 4 << 2,
                _ => 5 << 2 | rng.below(4) as u8,
            })
            .collect();
        let e = Edges::new(raw.iter().enumerate().map(|(i, &raw)| {
            let s = (i % (4 * SMALL)) as u32;
            (s, cause(s).with_epistemic_raw5(raw))
        }));
        let mut count = |certified: &[C]| {
            let mut t =
                Causes::new((0..raw.len()).map(|i| causes::plain((i % (4 * SMALL)) as u32)));
            for (i, &raw) in raw.iter().enumerate() {
                let p = EdgeProvenance::V2Stamped;
                let read = d.project_state5(CLASS, RAIL, Epi5Gen::V1, raw, p);
                refused += u32::from(read.is_err());
                if !read.is_ok_and(|s| certified.contains(&s.certification())) {
                    t.set_present(i, false);
                }
            }
            let want = enumerate(&t, SMALL).count;
            let admit = Admit {
                certified,
                ..GIVENS
            };
            assert_eq!(read(&w, &e, SMALL, admit).count, want);
            want
        };
        let on_causes = count(&[C::Causes]);
        let with_candidates = count(&[C::Causes, C::CausalCandidate]);
        assert_eq!(with_candidates, count(&C::ALL));
        assert!(on_causes <= with_candidates);
        causes_alone += u32::from(on_causes > 0);
        only_with_candidates += u32::from(on_causes == 0 && with_candidates > 0);
    }
    assert!(
        causes_alone > 5 && only_with_candidates > 5 && refused > 100,
        "{causes_alone} {only_with_candidates} {refused}"
    );
}

/// A source seen twice is one source, on edges too.
///
/// FAILS IF: a repeated report raises the number of sources, or is lost from
/// the count.
#[test]
fn a_repeated_edge_is_counted_and_is_not_a_second_source() {
    let w = world();
    let again = |origin| {
        let mut rows: Vec<_> = (0..4 * D as u32).map(|s| (0, cause(s))).collect();
        rows.push((origin, cause(slot(4, 0, 0))));
        read(&w, &Edges::new(rows), D, GIVENS)
    };
    assert_eq!(again(0).count, ALL / 2 * 3);
    assert_eq!(again(0).origins, Origins::of(0));
    assert_eq!(again(1).count, ALL / 2 * 3);
    assert_eq!(
        again(1).origins,
        Origins {
            any: 0b11,
            every: 1
        }
    );
    assert_eq!(Origins::of(0).or(Origins::of(0)), Origins::of(0));
}
