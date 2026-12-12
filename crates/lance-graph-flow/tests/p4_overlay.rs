//! LG-COG-001 P4: the teacher's alternatives as resident thoughts over the
//! P3 bag. Each alternative is a ThoughtGit thought (W1..=63 over W0); a
//! thought is its slot and MethodRef; a replay re-admits, re-borrows and
//! re-runs; stale thoughts are refused; nothing lands.

use foundry_parity_lab::bind::{World, CLASS};
use foundry_parity_lab::fixture::{self as fx, STORES};
use foundry_parity_lab::method::{method_id, PreparedMethod, QS};
use foundry_parity_lab::oracle::{Cook, Oracle};
use foundry_parity_lab::source::{Network, Order};
use lance_graph_contract::thought_lane::ThoughtLane;
use lance_graph_dt64::MethodRef;
use lance_graph_flow::overlay::{Overlay, Thought};
use lance_graph_thought_git::slots::{Eviction, Pressure, Stale};

fn oracle_set(m: usize, q: i32) -> u64 {
    (0..STORES)
        .filter(|&s| {
            matches!(
                Oracle::BASELINE.can_cook(s, m, q),
                Cook::Known { feasible: true, .. }
            )
        })
        .fold(0u64, |w, s| w | 1 << s)
}

/// The runner a replay hands its MethodRef to: admit, borrow, run.
fn run<'a>(world: &'a World, net: &'a Network) -> impl Fn(&MethodRef) -> u64 + 'a {
    move |r| {
        PreparedMethod::prepare(world, net, r, true)
            .and_then(|p| p.run())
            .expect("admitted and run")
            .stores
    }
}

fn mref(world: &World, m: usize, q: i32) -> MethodRef {
    world.store.method_ref(CLASS, method_id(m, q)).unwrap()
}

/// The teacher's alternatives for "which stores can make 3 of item m":
/// every registered quantity of that item, one thought each.
fn place_alternatives(o: &mut Overlay, world: &World, m: usize) -> Vec<(i32, Thought)> {
    QS.iter()
        .enumerate()
        .map(|(i, &q)| {
            let (r, pressure) = o.place(i as u32, None, mref(world, m, q)).unwrap();
            assert_eq!(pressure, None);
            (q, r)
        })
        .collect()
}

#[test]
fn each_alternative_replays_its_own_method_and_one_answers_the_question() {
    let (world, net) = (World::new(), Network::ingest(Order::Identity));
    let mut o = Overlay::new(Eviction::Fifo);
    let m = (0..fx::ITEMS)
        .find(|&m| oracle_set(m, 1) != oracle_set(m, 3))
        .expect("an item separates the quantities");
    let alts = place_alternatives(&mut o, &world, m);
    assert_eq!(o.live(), QS.len());
    let mut answering = 0;
    for (q, r) in &alts {
        assert!(!r.slot.lane().is_main(), "a thought never sits on W0");
        let got = o.replay(r, run(&world, &net)).unwrap();
        assert_eq!(got, oracle_set(m, *q), "the thought runs its own method");
        answering += usize::from(got == oracle_set(m, 3));
    }
    assert_eq!(
        answering, 1,
        "exactly the q 3 alternative answers the question"
    );
}

#[test]
fn a_replay_is_a_full_recompute_with_the_same_answer() {
    let (world, net) = (World::new(), Network::ingest(Order::Identity));
    let mut o = Overlay::new(Eviction::Fifo);
    let (r, _) = o.place(0, None, mref(&world, 2, 3)).unwrap();
    let first = o.replay(&r, run(&world, &net)).unwrap();
    let mut runs = 0;
    let second = o
        .replay(&r, |m| {
            runs += 1;
            run(&world, &net)(m)
        })
        .unwrap();
    assert_eq!(runs, 1, "the runner ran: nothing was served from a cache");
    assert_eq!(first, second);
    // A fresh store and a fresh bag in another row order agree: the thought
    // names a computation, not a stored result.
    let other = Network::ingest(Order::Reversed);
    assert_eq!(run(&world, &other)(&r.method), first);
}

#[test]
fn a_discarded_thought_cannot_be_replayed_even_when_its_slot_is_reused() {
    let (world, net) = (World::new(), Network::ingest(Order::Identity));
    let mut o = Overlay::new(Eviction::Fifo);
    let (old, _) = o.place(0, None, mref(&world, 0, 1)).unwrap();
    o.discard(&old).unwrap();
    assert_eq!(o.live(), 0);
    assert_eq!(o.replay(&old, run(&world, &net)), Err(Stale(old.slot)));
    let (new, _) = o.place(1, None, mref(&world, 0, 3)).unwrap();
    assert_eq!(new.slot.index, old.slot.index, "the slot was reused");
    assert_ne!(new.slot.generation, old.slot.generation);
    assert_eq!(o.replay(&old, run(&world, &net)), Err(Stale(old.slot)));
    assert_eq!(o.replay(&new, run(&world, &net)), Ok(oracle_set(0, 3)));
}

#[test]
fn a_refinement_branches_from_the_plan_it_refines() {
    let world = World::new();
    let mut o = Overlay::new(Eviction::Fifo);
    let (first, _) = o.place(0, None, mref(&world, 2, 1)).unwrap();
    let (refined, _) = o.place(1, Some(&first), mref(&world, 2, 3)).unwrap();
    assert_eq!(
        o.lineage(&refined).unwrap(),
        [refined.slot.lane(), first.slot.lane(), ThoughtLane::MAIN]
    );
    assert_eq!(
        o.lineage(&first).unwrap(),
        [first.slot.lane(), ThoughtLane::MAIN]
    );
    // Discarding the parent re-hangs the refinement on main.
    o.discard(&first).unwrap();
    assert_eq!(
        o.lineage(&refined).unwrap(),
        [refined.slot.lane(), ThoughtLane::MAIN]
    );
    assert!(o.place(2, Some(&first), mref(&world, 2, 1)).is_err());
}

#[test]
fn a_full_pool_makes_room_and_the_displaced_thought_goes_stale() {
    let (world, net) = (World::new(), Network::ingest(Order::Identity));
    let mut o = Overlay::new(Eviction::Fifo);
    let thoughts: Vec<Thought> = (0..63)
        .map(|i| o.place(i, None, mref(&world, 0, 1)).unwrap().0)
        .collect();
    assert_eq!(o.live(), 63);
    let (_, pressure) = o.place(63, None, mref(&world, 0, 3)).unwrap();
    let Some(Pressure::Evicted { slot, .. }) = pressure else {
        panic!("the oldest independent thought gives way: {pressure:?}");
    };
    assert_eq!(slot, thoughts[0].slot, "FIFO: the oldest");
    assert_eq!(o.live(), 63);
    assert!(o.replay(&thoughts[0], run(&world, &net)).is_err());
    assert!(o.replay(&thoughts[1], run(&world, &net)).is_ok());
}
