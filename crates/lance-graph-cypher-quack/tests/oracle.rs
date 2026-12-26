//! Cypher → Quack against a row-at-a-time oracle. No engine is built.
//!
//! DataFusion is compared with the same oracle on the same queries in
//! `lance-graph-benches/tests/cypher_vs_datafusion.rs`.
//!
//! #1305's two witnesses are among the graphs:
//! - DAG KNOWS = {1→2, 1→3, 2→3, 3→4, 4→5}: 2-hop `count(*)` = 4 paths,
//!   3 distinct end nodes. A lowering that answers a path count with node
//!   support says 3; this crate must REFUSE the 2-hop count instead.
//! - cycle {1→2, 2→1, 2→2}: 2-hop walks = 5, trails = 4. Quack is WALK.
//!
//! Plus a parallel-edge + self-loop graph where one-hop `count(*)` (walks)
//! differs from `count(DISTINCT b)` (support), and a hashed graph with uneven
//! degrees.

mod common;

use std::collections::HashMap;

use common::*;
use lance_graph_cypher_quack::{compile, Answer, Refusal, TableLanes};
use lance_graph_mask_risc::LaneRef;
use lance_graph_quack::Col;

#[test]
fn lowered_queries_agree_with_the_oracle() {
    for (name, g) in fixtures() {
        for &(q, oracle, demand) in CASES {
            let (got, d) = quack(&g, q).unwrap_or_else(|r| panic!("{name}: {q} refused: {r:?}"));
            assert_eq!(int(got), oracle(&g), "{name}: {q}");
            assert_eq!(d, demand, "{name}: demand of {q}");
        }
    }
}

/// FAILS IF: a missing property is read as its stale payload, `null` stops
/// being UNKNOWN under `NOT`, or a value aggregate counts it.
#[test]
fn missing_properties_agree_with_the_oracle() {
    let mut dense_differs = 0;
    for (name, g) in missing_graphs() {
        // The same payloads with nothing missing: what ignoring the plane
        // would answer.
        let edges = g.src.iter().copied().zip(g.dst.iter().copied()).collect();
        let dense = Graph::new(g.age.clone(), edges);
        for &(q, oracle) in MISSING_CASES {
            let want = oracle(&g);
            let (got, _) = quack(&g, q).unwrap_or_else(|r| panic!("{name}: {q} refused: {r:?}"));
            assert_eq!(int(got), want, "{name}: {q}");
            dense_differs += usize::from(oracle(&dense) != want);
        }
    }
    assert!(
        dense_differs > 30,
        "only {dense_differs} answers depend on the plane"
    );
}

/// openCypher's `sum()` over no rows is 0.
#[test]
fn sum_over_no_rows_is_zero() {
    let q = "MATCH (n:Person) WHERE n.age > 50 RETURN sum(n.age)";
    assert_eq!(quack(&parallel(), q).unwrap().0, Answer::Int(0));
}

/// `count(n)` / `count(DISTINCT b)` on a node variable.
#[test]
fn a_node_variable_is_counted() {
    for (name, g) in fixtures() {
        for &(q, _, oracle) in NODE_VARIABLE_CASES {
            assert_eq!(
                quack(&g, q).unwrap().0,
                Answer::Int(oracle(&g)),
                "{name}: {q}"
            );
        }
    }
}

/// A 2-hop count is refused, never answered with support.
#[test]
fn two_hop_counts_are_refused_never_answered_with_support() {
    assert_eq!(walks2(&dag()), 4); // 1→2→3, 1→3→4, 2→3→4, 3→4→5
    assert_eq!(walks2(&cycle()), 5);
    for (name, g) in fixtures() {
        match quack(&g, TWO_HOPS) {
            Err(Refusal::Gap(why)) => assert!(why.contains("two or more hops"), "{name}: {why}"),
            other => panic!("{name}: a 2-hop count must be refused, got {other:?}"),
        }
    }
}

/// A node table's id is what its rows are addressed by, so it cannot be
/// missing; and a program over a nullable column does not run without its
/// plane.
#[test]
fn a_nullable_id_and_an_absent_plane_are_refused() {
    let mut b = binding();
    b.nodes[0].nullable = vec![Col(1)];
    let r = compile("MATCH (n:Person) RETURN count(*)", &HashMap::new(), &b);
    assert!(matches!(r, Err(Refusal::InvalidBinding(_))), "{r:?}");

    b.nodes[0].nullable = vec![Col(0)];
    let g = dag();
    let c = compile("MATCH (n:Person) RETURN count(n.age)", &HashMap::new(), &b).unwrap();
    let person = [LaneRef::I32(&g.age), LaneRef::U32(&g.pid)];
    let bare = TableLanes {
        n_rows: g.n(),
        lanes: &person,
        validity: &[],
    };
    assert!(c.execute(bare, None).is_err());
}

/// The one-hop bag/support distinction, measured on the fixture built to
/// expose it, so a lowering that answered `count(*)` with the target support
/// (or the reverse) fails here.
#[test]
fn one_hop_walks_differ_from_target_support() {
    let g = parallel();
    let walks = quack(&g, "MATCH (a:Person)-[:KNOWS]->(b:Person) RETURN count(*)")
        .unwrap()
        .0;
    let support = quack(
        &g,
        "MATCH (a:Person)-[:KNOWS]->(b:Person) RETURN count(DISTINCT b)",
    )
    .unwrap()
    .0;
    // 0→1, 0→1, 2→1, 2→2: four walks over two distinct targets {1, 2}
    assert_eq!(walks, Answer::Int(4));
    assert_eq!(support, Answer::Int(2));
}

#[test]
fn every_other_shape_is_a_typed_refusal() {
    let g = dag();
    type Expect = fn(&Refusal) -> bool;
    let cases: &[(&str, Expect)] = &[
        (
            "MATCH (a:Person)-[:KNOWS]->(b:Person) RETURN a.age, b.age",
            |r| *r == Refusal::Bindings,
        ),
        (
            "MATCH (a:Person)-[:KNOWS]->(b:Person) WHERE a.age > 30 RETURN count(*)",
            |r| matches!(r, Refusal::Gap(w) if w.contains("WHERE with a hop")),
        ),
        (
            "MATCH (a:Person)-[:KNOWS*1..2]->(b:Person) RETURN count(*)",
            |r| matches!(r, Refusal::Gap(w) if w.contains("variable length")),
        ),
        (
            "MATCH (a:Person)-[:KNOWS]->(b:Person) RETURN count(DISTINCT a)",
            |r| matches!(r, Refusal::Layout(_)),
        ),
        ("MATCH (n:Person) RETURN count(DISTINCT n.age)", |r| {
            matches!(r, Refusal::Value(_))
        }),
        ("MATCH (n:Person) RETURN avg(n.age)", |r| {
            matches!(r, Refusal::Value(_))
        }),
        (
            "MATCH (n:Person) WHERE n.person_id > 1 RETURN count(*)",
            |r| matches!(r, Refusal::Gap(w) if w.contains("u32")),
        ),
        ("MATCH (n:Person) RETURN n.age", |r| {
            matches!(r, Refusal::Shape(_))
        }),
        ("MATCH (n:Person) RETURN count(*) SKIP 1", |r| {
            matches!(r, Refusal::Shape(_))
        }),
        ("MATCH (n:Person) WHERE n.height > 1 RETURN count(*)", |r| {
            matches!(r, Refusal::Unbound(_))
        }),
        // a counted property must be bound too, or its count would be a row
        // count over a lane that does not exist
        ("MATCH (n:Person) RETURN count(n.height)", |r| {
            matches!(r, Refusal::Unbound(_))
        }),
        (
            "MATCH (a:Person)-[:KNOWS]->(b:Person) RETURN count(b.height)",
            |r| matches!(r, Refusal::Unbound(_)),
        ),
        ("MATCH (n:Ghost) RETURN count(*)", |r| {
            matches!(r, Refusal::Unplanned(_) | Refusal::Unbound(_))
        }),
        ("MATCH (n:Person RETURN count(*)", |r| {
            matches!(r, Refusal::Unparsed(_))
        }),
    ];
    for &(q, ok) in cases {
        match quack(&g, q) {
            Err(r) => assert!(ok(&r), "{q}: unexpected refusal {r:?}"),
            Ok(a) => panic!("{q}: must be refused, answered {a:?}"),
        }
    }
}

/// A binding that cannot form a `GraphConfig` is a typed refusal, not a panic.
#[test]
fn an_invalid_binding_is_refused_not_a_panic() {
    let mut b = binding();
    b.nodes[0].id_property = String::new();
    let r = compile("MATCH (n:Person) RETURN count(*)", &HashMap::new(), &b);
    assert!(matches!(r, Err(Refusal::InvalidBinding(_))), "{r:?}");
}

/// An edge table not declared `dst`-ordered refuses `count(DISTINCT b)`
/// rather than computing it some other way.
#[test]
fn distinct_target_needs_the_declared_order() {
    let mut b = binding();
    b.edges[0].dst_ordered = false;
    let r = compile(
        "MATCH (a:Person)-[:KNOWS]->(b:Person) RETURN count(DISTINCT b)",
        &HashMap::new(),
        &b,
    );
    assert!(matches!(r, Err(Refusal::Layout(_))), "{r:?}");
}

/// Query text is user input: a number outside its range is a typed refusal,
/// never a panic and never a silently different query.
#[test]
fn out_of_range_numbers_are_unparsed_not_a_panic() {
    let g = dag();
    for q in [
        "MATCH (n:Person) WHERE n.age = 99999999999999999999 RETURN count(*)",
        "MATCH (n:Person) WHERE n.age > -99999999999999999999 RETURN count(*)",
        "MATCH (n:Person) RETURN count(*) LIMIT 99999999999999999999",
        "MATCH (n:Person) RETURN count(*) LIMIT -1",
        "MATCH (n:Person) RETURN count(*) SKIP -1",
    ] {
        let r = quack(&g, q);
        assert!(matches!(r, Err(Refusal::Unparsed(_))), "{q}: {r:?}");
    }
    // the i64 limit itself parses; the i32 lane then refuses the value
    let q = "MATCH (n:Person) WHERE n.age = -9223372036854775808 RETURN count(*)";
    let r = quack(&g, q);
    assert!(matches!(r, Err(Refusal::Value(_))), "{q}: {r:?}");
}

/// A variable whose name starts like `null`, `true` or `false` is a variable.
#[test]
fn names_that_start_like_a_literal_are_names() {
    let g = dag(); // ages 30, 40, 50, 60, 70
    for var in ["nullable", "trueValue", "falsehood"] {
        for q in [
            format!("MATCH ({var}:Person) WHERE {var}.age > 50 RETURN count(*)"),
            format!("MATCH ({var}:Person) WHERE 50 < {var}.age RETURN count({var})"),
        ] {
            assert_eq!(quack(&g, &q).map(|a| a.0), Ok(Answer::Int(2)), "{q}");
        }
    }
}
