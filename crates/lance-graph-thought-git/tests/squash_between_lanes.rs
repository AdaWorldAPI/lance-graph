//! What a squash between thought lanes has to keep, asked of the operators
//! that ship today (EXP-028-028). Tests only: the resident spaces have no
//! squash operator, they have the replay `rebase_onto`; the squash gate runs
//! over the oracle's chains.
//!
//! The rules, from the falsifiers written down before this file: an identical
//! change counts once and does not vanish; disjoint changes commute; different
//! values for one slot stay explicit; order survives where operations do not
//! commute; support is the number of distinct evidence roots within one scope
//! and is never added across scopes; a squash lands nothing.
//!
//! A test named `open_gap_*` pins a behaviour that breaks a rule. It turns red
//! when the gap is closed. The others hold today.
//!
//! Refused divergences and contradictions, blame and the seal of the gate are
//! pinned in `squash_gate.rs`; multiplicity in `protected_readers.rs`.

use std::collections::BTreeSet;

use causal_edge::CausalEdge64;
use lance_graph_contract::alpha::{AlphaAddr, AlphaAllocation};
use lance_graph_contract::canonical_node::{EdgeBlock, NodeGuid, NodeRow, TailVariant};
use lance_graph_planner::nars::belief::{CStmt, Copula};
use lance_graph_planner::nars::support::{Ablation, ChainId, DerivationId, DerivationLedger, Law};
use lance_graph_planner::nars::truth::TruthValue;
use lance_graph_planner::persist_sink::CycleId;
use lance_graph_thought_git::fixtures::{Outcome, Thought, cell, givens};
use lance_graph_thought_git::resolve::{Decision, decide};
use lance_graph_thought_git::slots::Slot;
use lance_graph_thought_git::spaces::branch::Onto;
use lance_graph_thought_git::spaces::reads::{Checkout, Head};
use lance_graph_thought_git::spaces::{
    Placement, RowDelta, SLOT, TableId, ThoughtTables, row_bytes,
};
use lance_graph_thought_git::squash::{Lane, squash_gate};

type Row = [u8; 512];
type Writes = Vec<(AlphaAddr, Row)>;

/// The row every lane meets on.
const R: usize = 1;

fn base(n: u32) -> Vec<NodeRow> {
    (0..n)
        .map(|i| {
            let mut value = [0u8; 480];
            for (k, b) in value.iter_mut().enumerate() {
                *b = (i as u8).wrapping_mul(31).wrapping_add(k as u8);
            }
            NodeRow {
                key: NodeGuid::mint_for(TailVariant::V3, 0x0C0C_0000, 1, 2, 3, 4, 0x22, i + 1),
                edges: EdgeBlock::default(),
                value,
            }
        })
        .collect()
}

fn lane(index: u8) -> Slot {
    Slot {
        index,
        generation: 0,
    }
}

fn head(index: u8) -> Head {
    Head::Thought(lane(index))
}

/// Byte 3 of slot `s`.
fn at(row: &Row, s: usize) -> u8 {
    row[s * SLOT + 3]
}

fn put(row: &Row, s: usize, v: u8) -> Row {
    let mut r = *row;
    r[s * SLOT + 3] = v;
    r
}

/// Lanes `1..=n`, each alone in its table, and four empty tables behind them.
fn tables<'a>(alloc: &'a AlphaAllocation<'a>, n: u8) -> ThoughtTables<'a> {
    let mut tt = ThoughtTables::over(alloc, 1);
    for i in 1..=n {
        let t = tt.open_table().unwrap();
        tt.place(lane(i), Placement::Table(t)).unwrap();
    }
    for _ in 0..4 {
        tt.open_table().unwrap();
    }
    tt
}

/// `a` replayed over `b` into the new lane `into`, which gets table
/// `into - 1`.
fn over<'a>(
    tt: &mut ThoughtTables<'a>,
    a: u8,
    b: u8,
    into: u8,
    rule: impl FnOnce(Slot, &Checkout<'_, 'a>) -> Option<Writes>,
) -> Onto {
    let p = Placement::Table(TableId(into - 1));
    tt.rebase_onto(lane(a), head(b), lane(into), p, rule)
        .unwrap()
}

/// The rule "slot `s` of row `R` becomes `v`", read from the view it is given.
fn sets<'a>(key: AlphaAddr, s: usize, v: u8) -> impl Fn(Slot, &Checkout<'_, 'a>) -> Option<Writes> {
    move |_, view| Some(vec![(key, put(&view.read(key).ok()?, s, v))])
}

fn commit(id: u32, slot: u8, v: u8) -> Thought {
    Thought::new(id, vec![(cell(5, slot), u64::from(v))], Outcome::Commit)
}

/// FAILS IF: replaying a lane over one that made the same change adds, removes
/// or duplicates anything, or the gate stores the shared change other than
/// once. The first half shows the hazard: XOR deltas composed as they are
/// stored cancel for every even number of equal lanes.
#[test]
fn an_identical_change_neither_cancels_nor_repeats() {
    let rows = base(4);
    let w0 = row_bytes(&rows[R]);
    let changed = put(&w0, 5, 0x77);
    let delta = RowDelta::between(&w0, &changed).unwrap();
    for copies in 1..=4 {
        let xored = (0..copies).fold(w0, |r, _| delta.apply(&r));
        let expect = if copies % 2 == 0 { w0 } else { changed };
        assert_eq!(xored, expect, "{copies} copies composed by XOR");
    }

    let alloc = AlphaAllocation::over(&rows);
    let mut tt = tables(&alloc, 3);
    let key = rows[R].key;
    for i in 1..=3 {
        tt.write(lane(i), key, 0, &changed).unwrap();
    }
    assert_eq!(
        over(&mut tt, 1, 2, 4, sets(key, 5, 0x77)),
        Onto::Redundant,
        "an echo adds nothing"
    );
    assert_eq!(
        tt.read(lane(2), key).unwrap(),
        changed,
        "and removes nothing"
    );

    let echoes: Vec<Lane> = (1..=3)
        .map(|i| Lane::new(i, vec![commit(u32::from(i), 3, 0x77)]))
        .collect();
    let s = squash_gate(&givens(), &echoes).unwrap();
    assert_eq!(s.cells.len(), 1);
    assert_eq!(s.cells[&cell(5, 3)], 0x77);
}

/// Three lanes change three different slots of one row.
///
/// FAILS IF: any of the six orders of replaying them reads differently from
/// the row with all three changes.
#[test]
fn disjoint_changes_commute_in_every_order() {
    let rows = base(4);
    let key = rows[R].key;
    let slot_of = |i: u8| usize::from(i) + 3;
    let mut union = row_bytes(&rows[R]);
    for i in 1..=3 {
        union = put(&union, slot_of(i), 0x70 + i);
    }
    let alloc = AlphaAllocation::over(&rows);
    for [a, b, c] in [
        [1, 2, 3],
        [1, 3, 2],
        [2, 1, 3],
        [2, 3, 1],
        [3, 1, 2],
        [3, 2, 1],
    ] {
        let mut tt = tables(&alloc, 3);
        for i in 1..=3 {
            let own = put(&row_bytes(&rows[R]), slot_of(i), 0x70 + i);
            tt.write(lane(i), key, 0, &own).unwrap();
        }
        assert_eq!(
            over(&mut tt, b, a, 4, sets(key, slot_of(b), 0x70 + b)),
            Onto::Kept
        );
        assert_eq!(
            over(&mut tt, c, 4, 5, sets(key, slot_of(c), 0x70 + c)),
            Onto::Kept
        );
        assert_eq!(tt.read(lane(5), key).unwrap(), union, "{a}, {b}, {c}");
    }
}

/// OPEN GAP: the unit of a replay is the 512-byte row. Handing over a lane's
/// stored row, instead of replaying its rule on the view, takes the other
/// lane's slot back to W0. The two changes are disjoint, and nothing reports
/// the loss.
///
/// FAILS IF: the other lane's slot survives, or the call is refused (then the
/// gap is closed).
#[test]
fn open_gap_a_carried_row_drops_the_other_lanes_slot() {
    let rows = base(4);
    let key = rows[R].key;
    let w0 = row_bytes(&rows[R]);
    let alloc = AlphaAllocation::over(&rows);
    let mut tt = tables(&alloc, 2);
    let (one, two) = (put(&w0, 5, 0x71), put(&w0, 4, 0x72));
    tt.write(lane(1), key, 0, &one).unwrap();
    tt.write(lane(2), key, 0, &two).unwrap();
    assert_eq!(
        over(&mut tt, 1, 2, 3, |_, _| Some(vec![(key, one)])),
        Onto::Kept
    );
    assert_eq!(tt.read(lane(3), key).unwrap(), one, "slot 4 is W0 again");
}

/// OPEN GAP: two lanes give one slot different values. The gate refuses that
/// over the oracle's chains; the resident replay takes the value replayed last
/// and says `Kept`, as it does for a harmless replay. The alternatives stay
/// explicit only as long as both lanes stay placed.
///
/// FAILS IF: the replay reports the conflict (then the gap is closed), or it
/// changes one of the two lanes.
#[test]
fn open_gap_a_conflict_is_decided_by_the_order_of_replay() {
    let rows = base(4);
    let key = rows[R].key;
    let w0 = row_bytes(&rows[R]);
    let alloc = AlphaAllocation::over(&rows);
    let mut tt = tables(&alloc, 2);
    tt.write(lane(1), key, 0, &put(&w0, 5, 7)).unwrap();
    tt.write(lane(2), key, 0, &put(&w0, 5, 8)).unwrap();
    assert_eq!(over(&mut tt, 1, 2, 3, sets(key, 5, 7)), Onto::Kept);
    assert_eq!(over(&mut tt, 2, 1, 4, sets(key, 5, 8)), Onto::Kept);
    let value = |tt: &ThoughtTables<'_>, i| at(&tt.read(lane(i), key).unwrap(), 5);
    assert_eq!((value(&tt, 3), value(&tt, 4)), (7, 8));

    // What a squash can ask before it replays anything.
    assert_eq!((value(&tt, 1), value(&tt, 2)), (7, 8));
    assert_eq!(tt.differs(lane(1), lane(2), key), Ok(1 << 5));
}

/// OPEN GAP: lane 1 sets slot 5 from slot 4, lane 2 sets slot 4 from slot 5.
/// Their writes are disjoint, so the gate accepts them and stores the union,
/// but the union is what neither order of replay gives: they do not commute.
/// The gate sees writes, never reads, and its `order` and `seal` list lanes by
/// id, so they do not say which came first either.
///
/// FAILS IF: the gate refuses the pair or records the order it was given (then
/// the gap is closed), or the two orders of replay agree.
#[test]
fn open_gap_lanes_that_read_each_other_pass_as_disjoint() {
    let rows = base(4);
    let key = rows[R].key;
    let alloc = AlphaAllocation::over(&rows);
    let mut tt = tables(&alloc, 2);
    let five_from_four = |_: Slot, v: &Checkout<'_, '_>| {
        let r = v.read(key).ok()?;
        Some(vec![(key, put(&r, 5, at(&r, 4).wrapping_add(1)))])
    };
    let four_from_five = |_: Slot, v: &Checkout<'_, '_>| {
        let r = v.read(key).ok()?;
        Some(vec![(key, put(&r, 4, at(&r, 5).wrapping_mul(2)))])
    };
    let main = tt.checkout(Head::Main).unwrap();
    let one = five_from_four(lane(1), &main).unwrap()[0].1;
    let two = four_from_five(lane(2), &main).unwrap()[0].1;
    tt.write(lane(1), key, 0, &one).unwrap();
    tt.write(lane(2), key, 0, &two).unwrap();
    assert_eq!(over(&mut tt, 1, 2, 3, five_from_four), Onto::Kept);
    assert_eq!(over(&mut tt, 2, 1, 4, four_from_five), Onto::Kept);
    let read = |i| {
        let r = tt.read(lane(i), key).unwrap();
        (at(&r, 4), at(&r, 5))
    };
    let union = (at(&two, 4), at(&one, 5));
    let distinct = BTreeSet::from([read(3), read(4), union]);
    assert_eq!(distinct.len(), 3, "two orders and the union: {distinct:?}");

    let pair = |first: u8| {
        let mut lanes = vec![
            Lane::new(1, vec![commit(1, 2, union.1)]),
            Lane::new(2, vec![commit(2, 1, union.0)]),
        ];
        if first == 2 {
            lanes.reverse();
        }
        squash_gate(&givens(), &lanes).unwrap()
    };
    let (ab, ba) = (pair(1), pair(2));
    assert_eq!(ab.cells[&cell(5, 1)], u64::from(union.0));
    assert_eq!(ab.cells[&cell(5, 2)], u64::from(union.1));
    assert_eq!((&ab.order, ab.seal), (&ba.order, ba.seal));
}

fn inh(s: u16, p: u16) -> CStmt {
    let cop = Copula::Inh;
    CStmt { s, cop, p }
}

/// The claim every lane below concludes.
const CLAIM: (u16, u16) = (1, 3);

/// One lane per entry: it derives the claim through its own middle term, from
/// observations of the given evidence root. Derivation `i` belongs to lane
/// `i + 1`.
fn ledger(roots: &[u32]) -> DerivationLedger {
    let mut l = DerivationLedger::new();
    for (i, &root) in roots.iter().enumerate() {
        let middle = 10 + i as u16;
        let premises = [inh(CLAIM.0, middle), inh(middle, CLAIM.1)];
        for stmt in premises {
            l.observe(stmt, TruthValue::new(0.9, 0.9), root);
        }
        let chain = ChainId(i as u32 + 1);
        l.derive(chain, Law::Deduction, premises, inh(CLAIM.0, CLAIM.1))
            .unwrap();
    }
    l
}

/// Distinct roots under the claim once `without` is removed.
fn support(l: &DerivationLedger, without: &Ablation) -> usize {
    l.pooled(inh(CLAIM.0, CLAIM.1), without)
        .unwrap()
        .map_or(0, |p| p.roots.len())
}

/// Support inside one scope: the lanes outside it are removed first. The
/// ledger has no scope of its own; the caller has to know which lanes apply.
fn scoped(l: &DerivationLedger, applies: &[bool]) -> usize {
    let outside: Vec<DerivationId> = (0u32..)
        .zip(applies)
        .filter(|(_, applies)| !**applies)
        .map(|(i, _)| DerivationId(i))
        .collect();
    support(l, &Ablation::derivations(&outside))
}

/// A name, the root behind each lane, the lanes that apply in scope S and in
/// scope T, and the support expected in S, in T and over both as one scope.
type Case<'t> = (&'t str, &'t [u32], &'t [bool], &'t [bool], [usize; 3]);

/// FAILS IF: copies of one root count as more than one, in any scope; two
/// independent roots in one scope do not count as two; or a root counts in a
/// scope none of its lanes applies to, or over a whole it covers only in part.
#[test]
fn support_counts_roots_within_one_scope() {
    let cases: [Case<'_>; 4] = [
        (
            "one root, three lanes that apply in both",
            &[7, 7, 7],
            &[true; 3],
            &[true; 3],
            [1, 1, 1],
        ),
        (
            "one root, a lane in each scope",
            &[7, 7],
            &[true, false],
            &[false, true],
            [1, 1, 0],
        ),
        (
            "two roots, a lane in each scope",
            &[7, 8],
            &[true, false],
            &[false, true],
            [1, 1, 0],
        ),
        (
            "two roots that apply in both",
            &[7, 8],
            &[true; 2],
            &[true; 2],
            [2, 2, 2],
        ),
    ];
    for (name, roots, s, t, expect) in cases {
        let l = ledger(roots);
        // Over both, only a lane that applies in the whole counts: two roots
        // that cover it piecewise support each part and not the whole.
        let both: Vec<bool> = s.iter().zip(t).map(|(s, t)| *s && *t).collect();
        let got = [scoped(&l, s), scoped(&l, t), scoped(&l, &both)];
        assert_eq!(got, expect, "{name}");
    }
    // One root in two scopes is still one root: the per-scope numbers do not
    // add up to the support of anything.
    assert_eq!(support(&ledger(&[7, 7]), &Ablation::none()), 1);
}

/// OPEN GAP: two roots whose scopes share nothing. Asked without a scope, the
/// ledger pools both and answers two, which holds in neither scope. Nothing
/// stored says that the question needed one.
///
/// FAILS IF: support without a scope is refused or kept apart (then the gap is
/// closed).
#[test]
fn open_gap_support_without_a_scope_adds_across_scopes() {
    let l = ledger(&[7, 8]);
    assert_eq!(
        (scoped(&l, &[true, false]), scoped(&l, &[false, true])),
        (1, 1)
    );
    assert_eq!(support(&l, &Ablation::none()), 2);
}

/// Equal beliefs, value 20 offered by two copies of one root, value 10 by
/// another root. `decide` breaks the tie by counting the keys it is given:
/// keyed by lane the copies win, keyed by root the tie rests. So a squash that
/// has the roots needs no new resolver, only the right key.
///
/// FAILS IF: copies of one root win when keyed by root, or a second
/// independent root no longer decides.
#[test]
fn copies_of_one_root_win_by_lane_and_rest_by_root() {
    let mut belief = CausalEdge64::ZERO;
    belief.set_frequency_u8(200);
    belief.set_confidence_u8(200);
    let b = Some(belief);
    // (value, lane, root)
    let copies = [(10, 1, 7), (20, 2, 8), (20, 3, 8)];
    let by_lane = decide(copies.map(|(v, lane, _)| (v, lane, b)));
    assert_eq!(
        by_lane,
        Decision::Lands {
            value: 20,
            by: vec![2, 3]
        }
    );
    let by_root = decide(copies.map(|(v, _, root)| (v, root, b)));
    assert_eq!(by_root, Decision::Open);

    let independent = [(10, 1, 7), (20, 2, 8), (20, 3, 9)];
    let by_root = decide(independent.map(|(v, _, root)| (v, root, b)));
    assert_eq!(
        by_root,
        Decision::Lands {
            value: 20,
            by: vec![8, 9]
        }
    );
}

/// FAILS IF: withdrawing one of two independent roots costs the claim, or
/// withdrawing the one root behind three lanes leaves it.
#[test]
fn an_independent_root_survives_the_withdrawal_of_another() {
    let gone = Ablation::sources(&[7]);
    let two = ledger(&[7, 8]);
    assert_eq!(support(&two, &Ablation::none()), 2);
    assert_eq!(support(&two, &gone), 1);
    let copies = ledger(&[7, 7, 7]);
    assert_eq!(support(&copies, &Ablation::none()), 1);
    assert_eq!(support(&copies, &gone), 0);
}

/// OPEN GAP: lane 1 is squashed over lane 2, then lane 2 is withdrawn. Its
/// change stays in the result, and blame there names the result for both
/// slots, not the lanes they came from. Taking it out means replaying without
/// it.
///
/// FAILS IF: the withdrawn change leaves the result, or blame names lane 2
/// (then the gap is closed), or the replay without lane 2 still has it.
#[test]
fn open_gap_a_withdrawn_lane_stays_in_the_squash() {
    let rows = base(4);
    let key = rows[R].key;
    let w0 = row_bytes(&rows[R]);
    let alloc = AlphaAllocation::over(&rows);
    let mut tt = tables(&alloc, 2);
    let (one, two) = (put(&w0, 5, 0x71), put(&w0, 4, 0x72));
    tt.write(lane(1), key, 0, &one).unwrap();
    tt.write(lane(2), key, 0, &two).unwrap();
    assert_eq!(over(&mut tt, 1, 2, 3, sets(key, 5, 0x71)), Onto::Kept);
    tt.discard(lane(2)).unwrap();

    assert_eq!(tt.read(lane(3), key).unwrap(), put(&two, 5, 0x71));
    let blame = tt.blame(head(3), key).unwrap();
    assert_eq!((blame.head, blame.from_head), (head(3), 1 << 4 | 1 << 5));

    let replayed = tt
        .rebase_onto(
            lane(1),
            Head::Main,
            lane(4),
            Placement::Table(TableId(3)),
            sets(key, 5, 0x71),
        )
        .unwrap();
    assert_eq!(replayed, Onto::Kept);
    assert_eq!(tt.read(lane(4), key).unwrap(), one);
}

/// W0 is borrowed, so nothing here can write it. What a squash could do is
/// take its lanes along.
///
/// FAILS IF: after a squash, one of the squashed lanes would land something
/// else than before, or the result lands less than both.
#[test]
fn a_squash_leaves_its_lanes_and_their_landing_as_they_were() {
    let rows = base(4);
    let alloc = AlphaAllocation::over(&rows);
    let mut tt = tables(&alloc, 2);
    let row = |i: usize, s, v| put(&row_bytes(&rows[i]), s, v);
    tt.write(lane(1), rows[R].key, 0, &row(R, 5, 0x71)).unwrap();
    tt.write(lane(2), rows[3].key, 0, &row(3, 4, 0x72)).unwrap();
    let lands = |tt: &ThoughtTables<'_>, i: u8| -> Vec<(u64, Vec<u8>)> {
        tt.land(lane(i), CycleId(1), 7, 0)
            .unwrap()
            .into_iter()
            .map(|c| (c.row, c.payload))
            .collect()
    };
    let before = [lands(&tt, 1), lands(&tt, 2)];
    assert_eq!(
        over(&mut tt, 1, 2, 3, sets(rows[R].key, 5, 0x71)),
        Onto::Kept
    );
    assert_eq!([lands(&tt, 1), lands(&tt, 2)], before);
    assert_eq!(lands(&tt, 3), before.concat());
}

/// W0 moved under a squash: its slot 4 and its slot 9 have new values.
///
/// FAILS IF: the squash keeps its old delta over the new W0, loses what W0
/// gained, or a squash whose rule no longer applies is still there.
#[test]
fn a_moved_w0_replays_or_refuses_the_squash() {
    let rows = base(4);
    let key = rows[R].key;
    let w0 = row_bytes(&rows[R]);
    let squashed = put(&put(&w0, 4, 0x72), 5, 0x71);
    let mut moved = rows.clone();
    moved[R].value[2 * SLOT + 3] = 0x31;
    moved[R].value[7 * SLOT + 3] = 0x32;
    let w1 = row_bytes(&moved[R]);
    assert_eq!((at(&w1, 4), at(&w1, 9)), (0x31, 0x32));

    // The stored XOR belongs to the old base: over the new one it reads as
    // neither the squash's value nor W0's.
    let stale = RowDelta::between(&w0, &squashed).unwrap().apply(&w1);
    assert!(![0x72, 0x31, at(&w0, 4)].contains(&at(&stale, 4)));

    let (alloc, alloc1) = (AlphaAllocation::over(&rows), AlphaAllocation::over(&moved));
    for applies in [true, false] {
        let mut tt = tables(&alloc, 1);
        tt.write(lane(1), key, 0, &squashed).unwrap();
        let (next, kept, redundant, refused) = tt.rebase(&alloc1, 2, |_, w0| {
            let view = row_bytes(&w0.base()[R]);
            applies.then(|| vec![(key, put(&put(&view, 4, 0x72), 5, 0x71))])
        });
        if applies {
            assert_eq!((kept, redundant, refused), (1 << 1, 0, 0));
            let expect = put(&put(&w1, 4, 0x72), 5, 0x71);
            assert_eq!(next.read(lane(1), key).unwrap(), expect);
        } else {
            assert_eq!((kept, redundant, refused), (0, 0, 1 << 1));
            assert!(next.read(lane(1), key).is_err());
        }
    }
}

/// OPEN GAP: each lane keeps an alpha overlay of where it looked, and a look
/// that changed nothing is kept on purpose. The squash gets a fresh overlay
/// with the rows it wrote, so once its lanes are discarded, "looked and agreed
/// with W0" reads like "never looked".
///
/// FAILS IF: the result knows where its lanes looked (then the gap is closed),
/// or a row it holds is missing.
#[test]
fn open_gap_a_squash_forgets_the_looks_that_changed_nothing() {
    let rows = base(6);
    let alloc = AlphaAllocation::over(&rows);
    let mut tt = tables(&alloc, 2);
    let row = |i: usize, s, v| put(&row_bytes(&rows[i]), s, v);
    tt.look(lane(1), rows[2].key, 0).unwrap();
    tt.write(lane(1), rows[R].key, 0, &row(R, 5, 0x71)).unwrap();
    tt.write(lane(2), rows[3].key, 0, &row(3, 4, 0x72)).unwrap();
    tt.look(lane(2), rows[4].key, 0).unwrap();
    assert_eq!(
        over(&mut tt, 1, 2, 3, sets(rows[R].key, 5, 0x71)),
        Onto::Kept
    );
    let looked = |i| tt.looked(lane(i)).unwrap().materialize_ordinals();
    assert_eq!((looked(1), looked(2)), (vec![1, 2], vec![3, 4]));
    assert_eq!(looked(3), vec![1, 3], "rows 2 and 4 are gone");
}
