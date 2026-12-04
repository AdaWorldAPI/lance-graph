//! D-TGB-1: the slot pool under its two starting policies, with squashing
//! along dependency chains before anything is evicted.

use lance_graph_thought_git::fixtures::{Outcome, Thought, cell};
use lance_graph_thought_git::oracle;
use lance_graph_thought_git::slots::{Eviction, LIVE_SLOTS, Pressure, Slot, SlotPool, Stale};

/// Fill the pool with root thoughts (branched from main); `parents[t]` names
/// the earlier thought `t` branches from instead.
fn full(policy: Eviction, parents: &[(u32, u32)]) -> (SlotPool, Vec<Slot>) {
    let mut p = SlotPool::new(policy);
    let mut h: Vec<Slot> = Vec::new();
    for t in 0..LIVE_SLOTS as u32 {
        let from = parents
            .iter()
            .find(|&&(c, _)| c == t)
            .map(|&(_, parent)| h[parent as usize]);
        let (s, e) = p.branch(t, from).expect("live parent");
        assert!(e.is_none(), "pressure before the pool was full");
        h.push(s);
    }
    (p, h)
}

/// Without chains, FIFO evicts the oldest.
#[test]
fn fifo_evicts_the_oldest_root() {
    let (mut p, h) = full(Eviction::Fifo, &[]);
    for s in &h[..10] {
        p.touch(*s).unwrap();
    }
    let (_, e) = p.branch(100, None).unwrap();
    assert!(matches!(e, Some(Pressure::Evicted { thought: 0, .. })));
    assert_eq!(p.live(), LIVE_SLOTS);
}

/// Without chains, LeastUsed evicts the idlest; on the same workload FIFO
/// picks a different victim.
#[test]
fn least_used_evicts_the_idlest_root() {
    let (mut p, h) = full(Eviction::LeastUsed, &[]);
    for s in &h[..10] {
        p.touch(*s).unwrap();
    }
    let (_, e) = p.branch(100, None).unwrap();
    assert!(matches!(
        e,
        Some(Pressure::Evicted {
            thought: 10,
            uses: 0,
            ..
        })
    ));
}

/// The least-used thought has a live parent: it is squashed into it, not
/// evicted, and its handle goes stale.
#[test]
fn a_least_used_thought_in_a_chain_is_squashed_into_its_parent() {
    let (mut p, h) = full(Eviction::LeastUsed, &[(20, 5)]);
    for (t, s) in h.iter().enumerate() {
        if t != 20 {
            p.touch(*s).unwrap();
        }
    }
    let (_, e) = p.branch(100, None).unwrap();
    assert_eq!(
        e,
        Some(Pressure::Squashed {
            thought: 20,
            from: h[20],
            into: h[5],
            from_is_older: false,
        })
    );
    assert_eq!(p.thought(h[20]), Err(Stale(h[20])));
    assert_eq!(p.thought(h[5]), Ok(5));
}

/// The FIFO candidate has a live child but no parent: the child is squashed
/// into it, so the oldest thought survives and nothing is lost.
#[test]
fn a_candidate_with_a_child_absorbs_it() {
    let (mut p, h) = full(Eviction::Fifo, &[(1, 0)]);
    let (_, e) = p.branch(100, None).unwrap();
    assert_eq!(
        e,
        Some(Pressure::Squashed {
            thought: 1,
            from: h[1],
            into: h[0],
            from_is_older: false,
        })
    );
    assert_eq!(p.thought(h[0]), Ok(0));
}

/// Branching from the thought the policy would pick must not remove it.
#[test]
fn branching_from_the_candidate_keeps_it() {
    let (mut p, h) = full(Eviction::Fifo, &[]);
    let (s, e) = p.branch(100, Some(h[0])).unwrap();
    assert!(matches!(e, Some(Pressure::Evicted { thought: 1, .. })));
    assert_eq!(p.thought(h[0]), Ok(0));
    assert_eq!(p.thought(s), Ok(100));
}

/// Branching from the oldest child of the candidate root must not squash that
/// child away: the root is squashed into it instead.
#[test]
fn branching_from_the_candidates_child_keeps_the_child() {
    let (mut p, h) = full(Eviction::Fifo, &[(1, 0)]);
    let (s, e) = p.branch(100, Some(h[1])).unwrap();
    assert_eq!(
        p.thought(h[1]),
        Ok(1),
        "the branch parent was removed: {e:?}"
    );
    assert!(
        matches!(
            e,
            Some(Pressure::Squashed { thought: 0, into, from_is_older: true, .. }) if into == h[1]
        ),
        "{e:?}"
    );
    // The child is the younger thought: its writes win the merge.
    let Some(Pressure::Squashed { from_is_older, .. }) = e else {
        unreachable!()
    };
    let root = Thought::new(0, vec![(cell(0, 1), 7)], Outcome::Commit);
    let child = Thought::new(1, vec![(cell(0, 1), 9)], Outcome::Commit);
    let stack = if from_is_older {
        [root, child]
    } else {
        [child, root]
    };
    assert_eq!(oracle::squash(2, &stack).writes, vec![(cell(0, 1), 9)]);
    assert_eq!(p.thought(h[0]), Err(Stale(h[0])));
    assert_eq!(p.thought(s), Ok(100));
    // Thought 1 is a root now: under the next pressure it squashes its own
    // child (100) into itself rather than being dropped.
    let (_, e) = p.branch(101, None).unwrap();
    assert!(
        matches!(e, Some(Pressure::Squashed { thought: 100, .. })),
        "{e:?}"
    );
    assert_eq!(p.thought(h[1]), Ok(1));
}

/// Freeing makes room without pressure, and the freed handle is stale.
#[test]
fn a_freed_slot_is_reused_without_pressure() {
    let (mut p, h) = full(Eviction::LeastUsed, &[]);
    p.free(h[30]).unwrap();
    let (s, e) = p.branch(100, None).unwrap();
    assert!(e.is_none());
    assert_eq!(s.index, h[30].index);
    assert_eq!(p.thought(h[30]), Err(Stale(h[30])));
}

// ── The belief state: one CausalEdge64 per thought, W = its lane ────────────

use causal_edge::CausalEdge64;
use lance_graph_contract::thought_lane::ThoughtLane;

/// A branched thought starts with an edge whose W bits are its own lane.
#[test]
fn every_thought_owns_an_edge_glued_to_its_lane() {
    let (p, h) = full(Eviction::Fifo, &[]);
    for s in &h {
        let e = p.edge(*s).unwrap();
        assert_eq!(e.w_slot(), s.index, "lane {}", s.index);
        assert_eq!(s.lane().index(), s.index);
    }
    let lanes: std::collections::BTreeSet<u8> =
        h.iter().map(|s| p.edge(*s).unwrap().w_slot()).collect();
    assert_eq!(lanes.len(), LIVE_SLOTS, "63 thoughts, 63 distinct W");
    assert!(!lanes.contains(&0), "no live thought sits in main's lane");
}

/// W belongs to the pool: whatever W a caller writes is replaced by the lane,
/// and the rest of the edge is kept.
#[test]
fn set_edge_keeps_the_belief_and_reglues_w() {
    let mut p = SlotPool::new(Eviction::Fifo);
    let (s, _) = p.branch(7, None).unwrap();
    let mut e = CausalEdge64::ZERO.with_w_slot(63);
    e.set_frequency_u8(200);
    e.set_confidence_u8(150);
    p.set_edge(s, e).unwrap();
    let got = p.edge(s).unwrap();
    assert_eq!(got.w_slot(), s.index);
    assert_ne!(
        s.index, 63,
        "fixture: the caller's W must differ from the lane"
    );
    assert_eq!((got.frequency_u8(), got.confidence_u8()), (200, 150));
}

/// A stale handle reads and writes no edge.
#[test]
fn a_stale_handle_has_no_edge() {
    let mut p = SlotPool::new(Eviction::Fifo);
    let (s, _) = p.branch(1, None).unwrap();
    p.free(s).unwrap();
    assert_eq!(p.edge(s), Err(Stale(s)));
    assert_eq!(p.set_edge(s, CausalEdge64::ZERO), Err(Stale(s)));
}

/// The W1 -> W2 -> W3 breadcrumb comes from the pool, back to main.
#[test]
fn lineage_walks_back_to_main() {
    let mut p = SlotPool::new(Eviction::Fifo);
    let (w1, _) = p.branch(1, None).unwrap();
    let (w2, _) = p.branch(2, Some(w1)).unwrap();
    let (w3, _) = p.branch(3, Some(w2)).unwrap();
    let lane = |s: Slot| s.lane();
    assert_eq!(
        p.lineage(w3).unwrap(),
        vec![lane(w3), lane(w2), lane(w1), ThoughtLane::MAIN]
    );
    assert_eq!(p.lineage(w1).unwrap(), vec![lane(w1), ThoughtLane::MAIN]);
    // Freeing the middle hands W3 to W1.
    p.free(w2).unwrap();
    assert_eq!(
        p.lineage(w3).unwrap(),
        vec![lane(w3), lane(w1), ThoughtLane::MAIN]
    );
}

/// A squash keeps the absorbing lane; the younger thought's belief wins, as
/// its writes do.
#[test]
fn a_squash_keeps_the_absorbing_lane_and_the_younger_belief() {
    let (mut p, h) = full(Eviction::LeastUsed, &[(20, 5)]);
    let mut younger = CausalEdge64::ZERO;
    younger.set_frequency_u8(222);
    p.set_edge(h[20], younger).unwrap();
    let mut older = CausalEdge64::ZERO;
    older.set_frequency_u8(11);
    p.set_edge(h[5], older).unwrap();
    for (t, s) in h.iter().enumerate() {
        if t != 20 {
            p.touch(*s).unwrap();
        }
    }
    let (_, e) = p.branch(100, None).unwrap();
    assert!(
        matches!(e, Some(Pressure::Squashed { .. })),
        "fixture squashes 20 into 5"
    );
    let got = p.edge(h[5]).unwrap();
    assert_eq!(got.w_slot(), h[5].index, "W stays the absorbing lane");
    assert_eq!(got.frequency_u8(), 222, "the younger belief wins");
}

/// The younger belief wins across repeated squashes, not only within one: an
/// older child squashed after a younger one never overwrites the younger
/// belief the absorber already holds.
#[test]
fn a_later_squash_of_an_older_child_keeps_the_younger_belief() {
    let (mut p, h) = full(Eviction::LeastUsed, &[(10, 5), (20, 5)]);
    let mut older = CausalEdge64::ZERO;
    older.set_frequency_u8(100);
    p.set_edge(h[10], older).unwrap();
    let mut younger = CausalEdge64::ZERO;
    younger.set_frequency_u8(222);
    p.set_edge(h[20], younger).unwrap();

    for (t, s) in h.iter().enumerate() {
        if t != 20 {
            p.touch(*s).unwrap();
        }
    }
    let (n1, e) = p.branch(100, None).unwrap();
    assert!(
        matches!(e, Some(Pressure::Squashed { thought: 20, .. })),
        "first squash folds 20 into 5: {e:?}"
    );
    assert_eq!(p.edge(h[5]).unwrap().frequency_u8(), 222);

    for (t, s) in h.iter().enumerate() {
        if t != 10 && t != 20 {
            p.touch(*s).unwrap();
        }
    }
    p.touch(n1).unwrap();
    p.touch(n1).unwrap();
    let (_, e) = p.branch(101, None).unwrap();
    assert!(
        matches!(e, Some(Pressure::Squashed { thought: 10, .. })),
        "second squash folds 10 into 5: {e:?}"
    );
    let got = p.edge(h[5]).unwrap();
    assert_eq!(got.w_slot(), h[5].index);
    assert_eq!(got.frequency_u8(), 222, "the older child must not win");
}
