//! LG-COG-001 P3 over a real bag: the teacher names a registered method; the
//! substrate admits it, borrows the method's reads in place through DT64's
//! `borrow_all` (the #2160 read), runs the guard lowered once into mask-RISC,
//! and an independent scalar oracle checks the answer for the question asked.
//!
//! The candidate lines here are control inputs for the boundary, not a
//! substitute for a model's answer: the live round is `examples/teacher_p3.rs`.

use foundry_parity_lab::bind::{World, CLASS};
use foundry_parity_lab::fixture::{self as fx, STORES};
use foundry_parity_lab::method::{method_id, MethodRefusal, PreparedMethod, QS};
use foundry_parity_lab::oracle::{Cook, Oracle};
use foundry_parity_lab::source::{Network, Order};
use lance_graph_dt64::{MethodId, Refusal};
use lance_graph_flow::{method_question, parse_method_candidate, ParseRefusal};

/// Stores (bit = store row) the oracle says can make `q` of `m`.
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

/// Resolve the candidate, admit it, borrow its reads, run it once.
fn answer(world: &World, net: &Network, text: &str) -> Result<u64, String> {
    let c = parse_method_candidate(text).map_err(|e| format!("{e:?}"))?;
    let r = world
        .store
        .method_ref(c.class, c.method)
        .map_err(|e| format!("{e:?}"))?;
    let run = PreparedMethod::prepare(world, net, &r, true)
        .and_then(|p| p.run())
        .map_err(|e| format!("{e:?}"))?;
    Ok(run.stores)
}

fn line(m: usize, q: i32) -> String {
    format!("CANDIDATE class=0x{CLASS:08X} method={}", method_id(m, q).0)
}

#[test]
fn the_right_method_answers_the_question_over_the_borrowed_bag() {
    let world = World::new();
    let net = Network::ingest(Order::Identity);
    for m in 0..fx::ITEMS {
        for q in QS {
            assert_eq!(
                answer(&world, &net, &line(m, q)),
                Ok(oracle_set(m, q)),
                "item {m} q {q}"
            );
        }
    }
    // Anti-vacuity: some stores qualify, not all.
    let s = oracle_set(0, 3);
    assert!(s != 0 && s.count_ones() < STORES as u32);
}

/// The equal-arity swap: `CanCook(m, 1)` and `CanCook(m, 3)` have the same
/// guard shape. Named in place of the other, it is admitted and runs without a
/// refusal; only the oracle, asked about the question, catches it.
#[test]
fn an_equal_arity_swap_is_admitted_and_caught_by_the_oracle() {
    let world = World::new();
    let net = Network::ingest(Order::Identity);
    let swapped: Vec<usize> = (0..fx::ITEMS)
        .filter(|&m| oracle_set(m, 1) != oracle_set(m, 3))
        .collect();
    assert!(
        !swapped.is_empty(),
        "some item separates the two quantities"
    );
    for m in swapped {
        let got = answer(&world, &net, &line(m, 1)).expect("admitted and run");
        assert_eq!(got, oracle_set(m, 1));
        assert_ne!(got, oracle_set(m, 3), "item {m}: asked q 3, named q 1");
    }
}

#[test]
fn an_unregistered_method_runs_nothing() {
    let world = World::new();
    let net = Network::ingest(Order::Identity);
    let err = answer(&world, &net, &line(0, 2)).unwrap_err();
    assert!(err.contains("UnknownMethod"), "{err}");
    let other = format!("CANDIDATE class=0x7F0C0001 method={}", method_id(0, 1).0);
    assert!(answer(&world, &net, &other)
        .unwrap_err()
        .contains("UnknownClass"));
}

#[test]
fn a_reference_from_another_store_is_refused() {
    let issuer = World::new();
    let other = World::new();
    let net = Network::ingest(Order::Identity);
    let r = issuer.store.method_ref(CLASS, method_id(0, 1)).unwrap();
    assert!(matches!(
        PreparedMethod::prepare(&other, &net, &r, true).map(|_| ()),
        Err(MethodRefusal::Admit(Refusal::ForeignStore { .. }))
    ));
}

#[test]
fn the_question_lists_the_catalog_and_does_not_answer() {
    let world = World::new();
    let catalog: Vec<(MethodId, String)> = (0..fx::ITEMS)
        .flat_map(|m| QS.map(|q| (method_id(m, q), format!("CanCook(item {m}, q {q})"))))
        .collect();
    let q = method_question("Which stores can make 3 of item 2?", CLASS, &catalog);
    assert!(q.contains(&format!("method={}", method_id(2, 3).0)));
    assert!(q.contains("method=<ID>"));
    assert!(matches!(
        parse_method_candidate(&q),
        Err(ParseRefusal::BadValue { key: "method", .. })
    ));
    // Every catalogue entry resolves in the store the question was built from.
    for (id, _) in &catalog {
        assert!(world.store.method_ref(CLASS, *id).is_ok());
    }
}

#[test]
fn a_malformed_method_answer_is_refused_by_name() {
    let class_only = format!("CANDIDATE class=0x{CLASS:08X}");
    assert_eq!(
        parse_method_candidate(&class_only),
        Err(ParseRefusal::MissingKey("method"))
    );
    assert!(matches!(
        parse_method_candidate(&format!("{class_only} method=two")),
        Err(ParseRefusal::BadValue { key: "method", .. })
    ));
    assert_eq!(
        parse_method_candidate("method 515"),
        Err(ParseRefusal::NoCandidate)
    );
}
