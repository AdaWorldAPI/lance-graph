//! Cypher → Quack against a row-at-a-time oracle. No engine is built.
//!
//! DataFusion is compared with the same oracle on the same queries in
//! `lance-graph-benches/tests/cypher_vs_datafusion.rs`.
//!
//! #1305's two witnesses are among the graphs:
//! - DAG KNOWS = {1→2, 1→3, 2→3, 3→4, 4→5}: 2-hop `count(*)` = 4 paths,
//!   3 distinct end nodes. A lowering that answers a path count with node
//!   support says 3.
//! - cycle {1→2, 2→1, 2→2}: 2-hop walks = 5, trails = 4. Quack is WALK.
//!
//! Plus a parallel-edge + self-loop graph where one-hop `count(*)` (walks)
//! differs from `count(DISTINCT b)` (support), and a hashed graph with uneven
//! degrees.

mod common;

use std::collections::HashMap;

use common::*;
use lance_graph_cypher_quack::{
    compile, Answer, Binding, Column, Compiled, Degree, EdgeTable, FieldKind, On, Refusal,
    RunError, TableLanes,
};
use lance_graph_mask_risc::{LaneRef, MaskOp, Pred, Terminal};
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

/// A 2-hop count is the number of walks, never of the nodes they reach.
#[test]
fn two_hop_counts_are_walks_not_support() {
    let g = dag();
    let mut reached: Vec<u32> = (0..g.src.len())
        .filter(|&j| g.dst.contains(&g.src[j]))
        .map(|j| g.dst[j])
        .collect();
    reached.dedup(); // edges are stored in `dst` order
    assert_eq!((walks2(&g), reached.len()), (Some(4), 3));
    assert_eq!(quack(&g, TWO_HOPS).unwrap().0, Answer::Int(4));
    assert_eq!(quack(&cycle(), TWO_HOPS).unwrap().0, Answer::Int(5));

    let mut unlike_all = [0; 3];
    for (name, g) in fixtures().into_iter().chain(missing_graphs()) {
        for (k, &(q, oracle)) in TWO_HOP_CASES.iter().enumerate() {
            let (got, _) = quack(&g, q).unwrap_or_else(|r| panic!("{name}: {q} refused: {r:?}"));
            assert_eq!(int(got), oracle(&g), "{name}: {q}");
            if k >= 4 {
                unlike_all[k - 4] += usize::from(oracle(&g) != walks2(&g));
            }
        }
        for v in ["a", "b", "c"] {
            let q = TWO_HOPS.replace("(*)", &format!("({v})"));
            assert_eq!(int(quack(&g, &q).unwrap().0), walks2(&g), "{name}: {q}");
        }
    }
    // each counted age changes the answer somewhere
    assert!(unlike_all.iter().all(|&k| k >= 2), "{unlike_all:?}");
}

/// Two relationship types, summed over either table: `KNOWS` carries how many
/// `LIKES` edges go on from its target, or the reverse.
#[test]
fn two_hops_over_two_relationship_types() {
    let (g, h) = (dag(), cycle());
    let q = "MATCH (a:Person)-[:KNOWS]->(b:Person)-[:LIKES]->(c:Person) RETURN count(*)";
    // `LIKES` is stored the other way round: it leaves `Col(1)`
    let want = pairs(g.src.len(), h.src.len(), |i, j| g.dst[i] == h.dst[j]);
    let swapped = pairs(h.src.len(), g.src.len(), |i, j| h.src[i] == g.src[j]);
    assert_ne!(want, swapped);
    let on_by = |rel: &str, at, by| Degree {
        at,
        rel_type: rel.into(),
        by,
        lane: Col(4),
    };
    let mut b = binding();
    b.edges[0].degrees.clear();
    b.edges.push(EdgeTable {
        rel_type: "LIKES".into(),
        src: Col(1),
        dst: Col(0),
        src_properties: vec![],
        dst_properties: vec![],
        ..b.edges[0].clone()
    });
    let none = compile(q, &HashMap::new(), &b);
    assert!(matches!(none, Err(Refusal::Unbound(_))), "{none:?}");

    let answer = |b: &Binding, table: &Graph, lane: &[i32]| {
        let c = compile(q, &HashMap::new(), b).unwrap();
        let live = plane(table.src.len(), |_| true);
        let lanes = [
            LaneRef::U32(&table.src),
            LaneRef::U32(&table.dst),
            LaneRef::I32(lane), // two lanes the query does not name
            LaneRef::I32(lane),
            LaneRef::I32(lane),
        ];
        let on = TableLanes {
            n_rows: table.src.len(),
            live: Some(&live),
            lanes: &lanes,
            validity: &[],
        };
        (c.on.clone(), int(c.execute(on).unwrap()))
    };
    let mut knows = b.clone();
    knows.edges[0].degrees = vec![on_by("LIKES", Col(1), Col(1))];
    let (on, got) = answer(&knows, &g, &degree(&g.dst, &h, &h.dst));
    assert!(matches!(on, On::Edges { ref rel_type, .. } if rel_type == "KNOWS"));
    assert_eq!(got, want);
    let mut likes = b.clone();
    likes.edges[1].degrees = vec![on_by("KNOWS", Col(1), Col(1))];
    let (on, got) = answer(&likes, &h, &degree(&h.dst, &g, &g.dst));
    assert!(matches!(on, On::Edges { ref rel_type, .. } if rel_type == "LIKES"));
    assert_eq!(got, want);

    // a lane that counts another end, or stands at another, is not that one
    for wrong in [
        on_by("LIKES", Col(1), Col(0)),
        on_by("LIKES", Col(0), Col(1)),
        on_by("KNOWS", Col(1), Col(1)),
    ] {
        let mut b = b.clone();
        b.edges[0].degrees = vec![wrong.clone()];
        let r = compile(q, &HashMap::new(), &b);
        assert!(matches!(r, Err(Refusal::Unbound(_))), "{wrong:?}: {r:?}");
    }
}

/// An edge to a row past the node table reaches no person.
#[test]
fn an_edge_that_ends_nowhere_is_no_walk() {
    // 0→1→2 is the only walk; every other edge has an end past row 2
    let mut g = Graph::new(vec![30, 40, 50], vec![(0, 1), (1, 2)]);
    for (s, t) in [(9, 1), (1, 9), (0, 9), (9, 2)] {
        g.src.push(s);
        g.dst.push(t);
    }
    assert_eq!(quack(&g, TWO_HOPS).unwrap().0, Answer::Int(1));
    assert_eq!(walks2(&g), Some(8), "with row 9 as a person");
}

/// The rows a query keeps, read in place through its columns.
#[test]
fn rows_are_a_mask_and_where_the_columns_live() {
    let mut selective = 0;
    for (name, g) in fixtures().into_iter().chain(missing_graphs()) {
        let b = binding_of(&g);
        let validity = g.nullable().then_some(0);
        let age = |name: &str| Column {
            name: name.into(),
            col: Col(0),
            kind: FieldKind::I32,
            validity,
        };
        let id = |name: &str| Column {
            name: name.into(),
            col: Col(1),
            kind: FieldKind::Code,
            validity: None,
        };
        type Keep = fn(&Graph, usize) -> bool;
        let cases: [(&str, Vec<Column>, Keep); 4] = [
            (
                "MATCH (n:Person) RETURN n.age",
                vec![age("n.age")],
                |_, _| true,
            ),
            (
                "MATCH (n:Person) WHERE n.age > 60 RETURN n.person_id AS who, n.age",
                vec![id("who"), age("n.age")],
                |g, r| g.age_of(r).is_some_and(|a| a > 60),
            ),
            (
                "MATCH (n:Person) WHERE n.age IS NULL RETURN n.age",
                vec![age("n.age")],
                |g, r| g.missing[r],
            ),
            // a whole node is its id property
            (
                "MATCH (n:Person) RETURN n",
                vec![id("n.person_id")],
                |_, _| true,
            ),
        ];
        for (q, columns, keep) in cases {
            let c = compile(q, &HashMap::new(), &b).unwrap_or_else(|r| panic!("{q}: {r:?}"));
            assert_eq!(c.columns, columns, "{q}");
            let mut out = vec![u64::MAX; g.n().div_ceil(64)];
            with_tables(&g, |person, _| {
                let kept = c.execute_rows(person, &mut out).unwrap();
                let bit = |w: &[u64], r: usize| w[r / 64] >> (r % 64) & 1 == 1;
                let want = (0..g.n()).filter(|&r| keep(&g, r)).count();
                assert_eq!(kept, want, "{name}: {q}");
                selective += usize::from(kept > 0 && kept * 3 < g.n());
                for r in 0..g.n() {
                    assert_eq!(bit(&out, r), keep(&g, r), "{name}: {q} row {r}");
                    for k in c.columns.iter().filter(|_| keep(&g, r)) {
                        let null = k.validity.is_some_and(|i| !bit(person.validity[i], r));
                        match person.lanes[usize::from(k.col.0)] {
                            LaneRef::I32(l) => {
                                assert_eq!((!null).then(|| l[r]), g.age_of(r), "{name}: {q}")
                            }
                            LaneRef::U32(l) => assert_eq!((null, l[r]), (false, r as u32)),
                            _ => panic!("{q}: lane kind"),
                        }
                    }
                }
            });
        }
    }
    assert!(selective >= 3, "{selective} cases keep under a third");
}

/// Each execute method answers its own plans, and tables that do not fit
/// are refused before anything is answered.
#[test]
fn a_wrong_method_or_table_is_an_error() {
    let g = dag().without_ages(|r| r == 1);
    let b = binding_of(&g);
    let plan = |q: &str| -> Compiled { compile(q, &HashMap::new(), &b).unwrap() };
    let count = plan("MATCH (n:Person) RETURN count(*)");
    let rows = plan("MATCH (n:Person) RETURN n.age");
    let walks = plan(&TWO_HOPS.replace("(*)", "(c.age)"));
    assert!(matches!(walks.on, On::Edges { .. }));
    let tables = |r: Result<Answer, RunError>| matches!(r, Err(RunError::Tables(_)));
    let mut out = [0u64; 1];
    with_tables(&g, |person, knows| {
        assert!(tables(rows.execute(person)));
        for c in [&count, &walks] {
            let r = c.execute_rows(person, &mut out);
            assert!(matches!(r, Err(RunError::Tables(_))), "{r:?}");
        }

        // a returned column the filter never reads
        let bare = TableLanes {
            validity: &[],
            ..person
        };
        let no_lanes = TableLanes {
            lanes: &[],
            ..person
        };
        let other_kind = TableLanes {
            lanes: &[person.lanes[1]],
            ..person
        };
        for t in [bare, no_lanes, other_kind] {
            let r = rows.execute_rows(t, &mut out);
            assert!(matches!(r, Err(RunError::Tables(_))), "{r:?}");
        }
        for wrong in [0, 2] {
            let r = rows.execute_rows(person, &mut vec![0; wrong]);
            assert!(matches!(r, Err(RunError::Exec(_))), "{wrong}: {r:?}");
        }

        // a plane of another length, or with bits past its rows (5 edges);
        // an edge table that does not say which rows join two nodes
        let one = plan("MATCH (a:Person)-[:KNOWS]->(b:Person) RETURN count(b.age)");
        for plane in [&[][..], &[0b11101, 0], &[1 << 5]] {
            let present = TableLanes {
                validity: &[plane, plane],
                ..knows
            };
            let live = TableLanes {
                live: Some(plane),
                ..knows
            };
            for t in [present, live] {
                assert!(tables(walks.execute(t)));
                assert!(tables(one.execute(t)));
            }
        }
        let unstated = TableLanes {
            live: None,
            ..knows
        };
        assert!(tables(one.execute(unstated)));
        assert!(tables(walks.execute(unstated)));

        // a carried lane that is not one value per edge
        let filtered =
            plan("MATCH (a:Person)-[:KNOWS]->(b:Person) WHERE b.age > 1 RETURN count(*)");
        assert!(filtered.execute(knows).is_ok());
        let mut lanes = knows.lanes.to_vec();
        lanes[3] = LaneRef::I32(&g.age[..knows.n_rows - 1]);
        let short = TableLanes {
            lanes: &lanes,
            ..knows
        };
        let r = filtered.execute(short);
        assert!(matches!(r, Err(RunError::Exec(_))), "{r:?}");
    });
}

/// Two hops with a condition on `a` and on `c`: no lane at one edge's row
/// says how many of the other edges are kept.
fn asks_of_both_ends(q: &str) -> bool {
    let (_, asked) = q.split_once(" WHERE ").expect("a condition");
    asked.contains("a.") && asked.contains("c.")
}

/// Conditions on the nodes of one hop and two, missing ages included.
#[test]
fn a_condition_on_any_node_of_a_hop_filters_the_walks() {
    let (mut cases, mut kept_some, mut selective) = (0, 0, 0);
    for (name, mut g) in small_graphs() {
        for dangling in [false, true] {
            if dangling {
                // edges to and from rows that are no node: never counted
                let n = g.n() as u32;
                g.src.extend([n, 0, n + 70, 1]);
                g.dst.extend([1, n, 0, n + 70]);
            }
            for (q, want) in filtered_hops(&g) {
                if asks_of_both_ends(&q) {
                    let r = quack(&g, &q);
                    let why = |w: &str| w.contains("both ends");
                    assert!(matches!(&r, Err(Refusal::Gap(w)) if why(w)), "{q}: {r:?}");
                    continue;
                }
                let (got, _) = quack(&g, &q).unwrap_or_else(|r| panic!("{name}: {q}: {r:?}"));
                assert_eq!(int(got), Some(want), "{name}, dangling {dangling}: {q}");
                let all = if q.contains("(c:") {
                    walks2(&g)
                } else {
                    Some(walks1(&g))
                };
                cases += 1;
                kept_some += usize::from(want > 0);
                selective += usize::from(want > 0 && want * 3 < all.unwrap());
            }
        }
    }
    assert!(kept_some * 2 > cases, "{kept_some} of {cases} keep a walk");
    assert!(selective > 100, "{selective} of {cases} keep under a third");
}

/// A hop reads its own table and no other: no program uses a value as a read
/// position. And a property the edge table does not carry is refused, never
/// fetched from the node table.
#[test]
fn a_hop_reads_the_edge_row_only() {
    let g = &small_graphs()[2].1;
    let mut b = binding_of(g);
    let all = filtered_hops(g).into_iter().map(|(q, _)| q);
    let queries: Vec<String> = all.filter(|q| !asks_of_both_ends(q)).collect();
    for q in &queries {
        let c = compile(q, &HashMap::new(), &b).unwrap();
        let reads_through = c.program.ops.iter().any(|op| match op {
            MaskOp::Gather { .. } => true,
            MaskOp::Pred { pred, .. } => matches!(pred, Pred::EqU32Via { .. }),
            _ => false,
        });
        assert!(!reads_through, "{q}: {:?}", c.program.ops);
        // a selection mask, then one fold over it: no counter per node
        let fold = &c.program.terminal;
        let folds = matches!(fold, Terminal::Count { .. } | Terminal::MaskedSumI32 { .. });
        assert!(folds, "{q}: {fold:?}");
    }

    b.edges[0].src_properties.clear();
    b.edges[0].dst_properties.clear();
    let (mut refused, mut by_id) = (0, 0);
    for q in &queries {
        match compile(q, &HashMap::new(), &b) {
            Err(Refusal::Unbound(_)) if q.contains(".age") => refused += 1,
            // a node's id is the endpoint column itself
            Ok(_) if !q.contains(".age") => by_id += 1,
            other => panic!("{q}: {other:?}"),
        }
    }
    assert!(
        refused > 100 && by_id > 5,
        "{refused} refused, {by_id} by id"
    );
}

/// An edge table must carry a node's property as the node table has it.
#[test]
fn a_carried_property_that_disagrees_with_the_node_is_refused() {
    let q = "MATCH (a:Person)-[:KNOWS]->(b:Person) RETURN count(*)";
    let refused = |change: &dyn Fn(&mut Binding)| {
        let mut b = binding();
        change(&mut b);
        let r = compile(q, &HashMap::new(), &b);
        matches!(r, Err(Refusal::InvalidBinding(_)))
    };
    assert!(!refused(&|_| ()));
    // the node's age may be missing and the edge table does not say so
    assert!(refused(&|b| b.nodes[0].nullable = vec![Col(0)]));
    assert!(refused(&|b| b.edges[0].nullable = vec![Col(3)]));
    assert!(refused(
        &|b| b.edges[0].src_properties[0].2 = FieldKind::Code
    ));
    assert!(refused(
        &|b| b.edges[0].dst_properties[0].0 = "height".into()
    ));
    // the id is the endpoint column, never a second lane
    assert!(refused(&|b| {
        b.edges[0].dst_properties[0] = ("person_id".into(), Col(3), FieldKind::Code)
    }));
}

/// A boolean property is compared with `true` and `false`, and a missing one
/// is neither.
#[test]
fn a_boolean_property_is_compared_with_true_and_false() {
    let mut b = binding();
    let flag = ("flag".into(), Col(2), FieldKind::Bool);
    b.nodes[0].properties.push(flag);
    b.nodes[0].nullable = vec![Col(2)];
    b.edges.clear();
    // rows 0..4: true, false, missing (its payload says true), true
    let g = Graph::new(vec![1, 2, 3, 4], vec![]);
    let on = TableLanes {
        n_rows: 4,
        live: None,
        lanes: &[
            LaneRef::I32(&g.age),
            LaneRef::U32(&g.pid),
            LaneRef::U32(&[1, 0, 1, 1]),
        ],
        validity: &[&[0b1011]],
    };
    let plan = |q: &str| compile(q, &HashMap::new(), &b);
    for (asked, want) in [
        ("n.flag = true", 0b1001),
        ("n.flag <> true", 0b0010),
        ("NOT n.flag = false", 0b1001),
        ("n.flag = false OR n.flag IS NULL", 0b0110),
    ] {
        let c = plan(&format!(
            "MATCH (n:Person) WHERE {asked} RETURN n.flag, n.age"
        ))
        .unwrap();
        assert_eq!(c.columns[0].kind, FieldKind::Bool);
        let mut out = [0];
        c.execute_rows(on, &mut out).unwrap();
        assert_eq!(out, [want], "{asked}");
    }
    // a number is no boolean, a boolean no number, and neither has an order
    for (asked, value) in [
        ("n.flag = 1", true),
        ("n.age = true", true),
        ("n.person_id = true", true),
        ("n.flag < true", false),
    ] {
        let r = plan(&format!("MATCH (n:Person) WHERE {asked} RETURN count(*)"));
        let ok = match &r {
            Err(Refusal::Value(_)) => value,
            Err(Refusal::Gap(w)) => !value && w.contains("ordered"),
            _ => false,
        };
        assert!(ok, "{asked}: {r:?}");
    }
}

/// One edge row holds both of its nodes: a term may be about the two of them,
/// and a value of either is folded once per walk.
#[test]
fn an_edge_row_answers_for_both_its_nodes() {
    type Age = Option<i32>;
    type Holds = fn(Age, Age) -> bool; // is the condition TRUE of (a, b)
    let conditions: &[(&str, Holds)] = &[
        ("a.age < b.age", |a, b| a.zip(b).is_some_and(|(a, b)| a < b)),
        ("a.age >= b.age", |a, b| {
            a.zip(b).is_some_and(|(a, b)| a >= b)
        }),
        ("NOT a.age < b.age", |a, b| {
            a.zip(b).is_some_and(|(a, b)| a >= b)
        }),
        ("(a.age > 60 OR b.age > 60)", |a, b| {
            a.is_some_and(|a| a > 60) || b.is_some_and(|b| b > 60)
        }),
        ("NOT (a.age > 60 OR b.age > 60)", |a, b| {
            a.zip(b).is_some_and(|(a, b)| a <= 60 && b <= 60)
        }),
        ("(a.age IS NULL OR a.age = b.age)", |a, b| {
            a.is_none() || a == b
        }),
        ("a.age IS NOT NULL", |a, _| a.is_some()),
    ];
    let hop = "MATCH (a:Person)-[:KNOWS]->(b:Person)";
    let mut selective = 0;
    for (name, mut g) in small_graphs() {
        // a row past the table is no node; its carried ages would pass
        g.src.push(g.n() as u32);
        g.dst.push(g.n() as u32 + 1);
        let n = g.n() as u32;
        let age = |r: u32| g.age_of(r as usize);
        let edges = g.src.iter().copied().zip(g.dst.iter().copied());
        let walks: Vec<(u32, u32)> = edges.filter(|e| e.0.max(e.1) < n).collect();
        let ask = |q: &str| int(quack(&g, q).unwrap_or_else(|r| panic!("{q}: {r:?}")).0);
        for (asked, holds) in conditions {
            let kept = walks.iter().filter(|e| holds(age(e.0), age(e.1)));
            let kept: Vec<(u32, u32)> = kept.copied().collect();
            selective += usize::from(!kept.is_empty() && kept.len() * 2 < walks.len());
            let ages: [Vec<i64>; 2] = [
                kept.iter()
                    .filter_map(|e| age(e.0))
                    .map(i64::from)
                    .collect(),
                kept.iter()
                    .filter_map(|e| age(e.1))
                    .map(i64::from)
                    .collect(),
            ];
            let mut targets: Vec<u32> = kept.iter().map(|e| e.1).collect();
            targets.dedup(); // stored in `dst` order
            for (returned, want) in [
                ("count(*)", Some(kept.len() as i64)),
                ("count(b.age)", Some(ages[1].len() as i64)),
                ("sum(a.age)", Some(ages[0].iter().sum())),
                ("sum(b.age)", Some(ages[1].iter().sum())),
                ("min(a.age)", ages[0].iter().min().copied()),
                ("max(b.age)", ages[1].iter().max().copied()),
                ("count(DISTINCT b)", Some(targets.len() as i64)),
            ] {
                let q = format!("{hop} WHERE {asked} RETURN {returned}");
                assert_eq!(ask(&q), want, "{name}: {q}");
            }
            // the same column, reached against the arrow
            let q = "MATCH (b:Person)<-[:KNOWS]-(a:Person) WHERE";
            let q = format!("{q} {asked} RETURN count(DISTINCT b)");
            assert_eq!(ask(&q), Some(targets.len() as i64), "{name}: {q}");

            // two hops: a term about both nodes of either
            for (term, first) in [
                (asked.to_string(), true),
                (asked.replace("b.", "c.").replace("a.", "b."), false),
            ] {
                let want: usize = walks
                    .iter()
                    .flat_map(|e| walks.iter().map(move |f| (e, f)))
                    .filter(|(e, f)| e.1 == f.0)
                    .filter(|(e, f)| {
                        let e = if first { e } else { f };
                        holds(age(e.0), age(e.1))
                    })
                    .count();
                let q = TWO_HOPS.replace(" RETURN", &format!(" WHERE {term} RETURN"));
                assert_eq!(ask(&q), Some(want as i64), "{name}: {q}");
            }
        }
    }
    assert!(selective >= 8, "{selective} conditions keep under half");
}

/// A property map on a node is a condition on it, wherever the node stands.
#[test]
fn a_property_map_is_a_condition() {
    let one = "MATCH (a:Person)-[:KNOWS]->(b:Person)";
    let two = "MATCH (a:Person)-[:KNOWS]->(b:Person)-[:KNOWS]->(c:Person)";
    for (name, g) in small_graphs() {
        for v in ["n", "a", "b", "c"] {
            for path in ["MATCH (n:Person)", one, two] {
                let node = format!("({v}:Person)");
                if !path.contains(&node) {
                    continue;
                }
                let mapped =
                    path.replace(&node, &format!("({v}:Person {{age: 50, person_id: 2}})"));
                let ask = |q: String| int(quack(&g, &q).unwrap().0).unwrap();
                let stated = format!("{path} WHERE {v}.age = 50 AND {v}.person_id = 2");
                let got = ask(format!("{mapped} RETURN count(*)"));
                assert_eq!(
                    got,
                    ask(format!("{stated} RETURN count(*)")),
                    "{name}: {mapped}"
                );
                if name == "dag" {
                    let want = match (path == two, v) {
                        (_, "n") => 1,
                        (false, "a") => 1,
                        (false, _) => 2,
                        (true, "b") => 2,
                        (true, _) => 1,
                    };
                    assert_eq!(got, want, "{mapped}");
                }
            }
        }
    }
}

/// `count(DISTINCT b)` counts the targets of the edges that are kept.
#[test]
fn a_condition_filters_distinct_targets() {
    let mut fewer = 0;
    for (name, g) in small_graphs() {
        let q = "MATCH (a:Person)-[:KNOWS]->(b:Person) WHERE a.age > 30 RETURN count(DISTINCT b)";
        let kept = |e: &usize| g.age_of(g.src[*e] as usize).is_some_and(|a| a > 30);
        // edges are stored in `dst` order
        let mut last = None;
        let mut want = 0;
        for e in (0..g.src.len()).filter(kept) {
            want += i64::from(last != Some(g.dst[e]));
            last = Some(g.dst[e]);
        }
        assert_eq!(int(quack(&g, q).unwrap().0), Some(want), "{name}");
        fewer += usize::from(want < distinct_dst(&g));
    }
    assert!(fewer >= 2, "the condition changes {fewer} answers");
}

/// A later pattern is joined on the node it shares, and on nothing else; a
/// shape this crate cannot join is refused.
#[test]
fn a_shared_node_joins_and_nothing_else_does() {
    for (name, g) in fixtures() {
        for &(q, oracle, answered) in SHARED_NODE_CASES {
            match quack(&g, q) {
                Ok((got, _)) if answered => assert_eq!(int(got), oracle(&g), "{name}: {q}"),
                Err(_) if !answered => {}
                other => panic!("{name}: {q}: {other:?}"),
            }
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
    b.edges.clear();
    let g = dag();
    let c = compile("MATCH (n:Person) RETURN count(n.age)", &HashMap::new(), &b).unwrap();
    let person = [LaneRef::I32(&g.age), LaneRef::U32(&g.pid)];
    let bare = TableLanes {
        n_rows: g.n(),
        live: None,
        lanes: &person,
        validity: &[],
    };
    assert!(c.execute(bare).is_err());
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
        // over rows, each of these is part of the answer
        (
            "MATCH (n:Person) RETURN DISTINCT n.age",
            |r| matches!(r, Refusal::Shape(w) if w.contains("Distinct over rows")),
        ),
        (
            "MATCH (n:Person) RETURN n.age ORDER BY n.age",
            |r| matches!(r, Refusal::Shape(w) if w.contains("Sort over rows")),
        ),
        (
            "MATCH (n:Person) RETURN n.age LIMIT 3",
            |r| matches!(r, Refusal::Shape(w) if w.contains("Limit over rows")),
        ),
        ("MATCH (n:Person) RETURN n.age SKIP 1", |r| {
            matches!(r, Refusal::Shape(_))
        }),
        ("MATCH (n:Person) RETURN n.age, count(*)", |r| {
            matches!(r, Refusal::Shape(_))
        }),
        ("MATCH (n:Person) RETURN toUpper(n.age)", |r| {
            matches!(r, Refusal::Shape(_))
        }),
        ("MATCH (n:Person) RETURN n.height", |r| {
            matches!(r, Refusal::Unbound(_))
        }),
        (
            "MATCH (a:Person)-[:KNOWS]->(b:Person) RETURN b.age",
            |r| matches!(r, Refusal::Gap(w) if w.contains("rows after a hop")),
        ),
        // after a hop, a term about two nodes no hop joins, or about none
        (
            "MATCH (a:Person)-[:KNOWS]->(b:Person)-[:KNOWS]->(c:Person) WHERE a.age < c.age \
             RETURN count(*)",
            |r| *r == Refusal::Bindings,
        ),
        // each hop's own pair: no lane at one edge says how many go on
        (
            "MATCH (a:Person)-[:KNOWS]->(b:Person)-[:KNOWS]->(c:Person) \
             WHERE a.age < b.age AND b.age < c.age RETURN count(*)",
            |r| matches!(r, Refusal::Gap(w) if w.contains("both ends")),
        ),
        // identities of two nodes: no comparison of two u32 lanes
        (
            "MATCH (a:Person)-[:KNOWS]->(b:Person) WHERE a.person_id = b.person_id RETURN count(*)",
            |r| matches!(r, Refusal::Gap(w) if w.contains("not two i32 lanes")),
        ),
        (
            "MATCH (a:Person)-[:KNOWS]->(b:Person) RETURN sum(b.person_id)",
            |r| matches!(r, Refusal::Value(_)),
        ),
        (
            "MATCH (a:Person)-[:KNOWS]->(b:Person) RETURN count(DISTINCT b.age)",
            |r| matches!(r, Refusal::Value(_)),
        ),
        // the lane two hops are summed over is no property
        (
            "MATCH (a:Person)-[:KNOWS]->(b:Person)-[:KNOWS]->(c:Person) WHERE b.goes_on_by > 1 \
             RETURN count(*)",
            |r| matches!(r, Refusal::Unbound(_)),
        ),
        (
            "MATCH (a:Person)-[:KNOWS]->(b:Person) WHERE 1 = 1 RETURN count(*)",
            |r| matches!(r, Refusal::Shape(w) if w.contains("reads no property")),
        ),
        (
            "MATCH (a:Person)-[r:KNOWS]->(b:Person) WHERE r.since > 1 RETURN count(*)",
            |r| matches!(r, Refusal::Unbound(w) if w.contains("r.since")),
        ),
        (
            "MATCH (a:Person)-[:KNOWS]->(b:Person) WHERE a.person_id > 1 RETURN count(*)",
            |r| matches!(r, Refusal::Gap(w) if w.contains("u32")),
        ),
        (
            "MATCH (a:Person)-[:KNOWS]->(b:Person) WHERE a.height > 1 RETURN count(*)",
            |r| matches!(r, Refusal::Unbound(_)),
        ),
        (
            "MATCH (a:Person)-[:KNOWS]->(b:Person) WHERE a.age > 99999999999 RETURN count(*)",
            |r| matches!(r, Refusal::Value(_)),
        ),
        // two hops: every part of the pattern is read or refused
        (
            "MATCH (a:Person)-[:KNOWS {since: 1}]->(b:Person)-[:KNOWS]->(c:Person) RETURN count(*)",
            |r| matches!(r, Refusal::Shape(w) if w.contains("map on a relationship")),
        ),
        (
            "MATCH (a:Person)-[r:KNOWS]->(b:Person)-[r:KNOWS]->(c:Person) RETURN count(*)",
            |r| matches!(r, Refusal::Shape(w) if w.contains("one relationship variable")),
        ),
        (
            "MATCH (a:Person)-[:KNOWS]-(b:Person)-[:KNOWS]->(c:Person) RETURN count(*)",
            |r| matches!(r, Refusal::Shape(w) if w.contains("undirected")),
        ),
        (
            "MATCH (a:Person)-[]->(b:Person)-[:KNOWS]->(c:Person) RETURN count(*)",
            |r| matches!(r, Refusal::Shape(w) if w.contains("zero or several")),
        ),
        (
            "MATCH (a:Person)-[:KNOWS]->(b:Person)-[:KNOWS]->(c:Person) RETURN count(DISTINCT c)",
            |r| matches!(r, Refusal::Gap(w) if w.contains("two hops")),
        ),
        (
            "MATCH (a:Person)-[:KNOWS]->(b:Person)-[:KNOWS]->(c:Person) RETURN count(b.height)",
            |r| matches!(r, Refusal::Unbound(_)),
        ),
        (
            "MATCH (a:Person)-[:KNOWS*1..2]->(b:Person)-[:KNOWS]->(c:Person) RETURN count(*)",
            |r| matches!(r, Refusal::Gap(w) if w.contains("variable length")),
        ),
        (
            "MATCH (a:Person)-[:KNOWS]->(b:Person)-[:KNOWS]->(c:Person)-[:KNOWS]->(d:Person) \
             RETURN count(*)",
            |r| matches!(r, Refusal::Gap(w) if w.contains("three or more hops")),
        ),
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
