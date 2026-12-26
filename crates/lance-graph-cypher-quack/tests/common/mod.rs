//! The graphs, the queries and the row-at-a-time oracle, shared by two tests:
//! - `tests/oracle.rs` here: Quack against the oracle, no engine built;
//! - `lance-graph-benches/tests/cypher_vs_datafusion.rs`: DataFusion against
//!   the same oracle on the same queries.
//!
//! One table of queries, so the two halves cannot drift apart.
//!
//! Every edge table is stored in `dst` order (the precondition of
//! `count(DISTINCT b)`); `person_id` equals the row ordinal.
#![allow(dead_code)] // each test uses its half

use std::collections::HashMap;

use lance_graph_cypher_quack::{
    compile, Answer, Binding, Compiled, Degree, Demand, EdgeTable, FieldKind, NodeTable, On,
    Refusal, RunError, TableLanes,
};
use lance_graph_mask_risc::LaneRef;
use lance_graph_quack::Col;

/// What a query must answer on a graph; `None` is `null`.
pub type Oracle = fn(&Graph) -> Option<i64>;

pub struct Graph {
    pub age: Vec<i32>,
    /// Rows whose age is missing. Their `age` entry is a stale payload that
    /// only a reader ignoring the validity plane would see.
    pub missing: Vec<bool>,
    pub pid: Vec<u32>,
    pub src: Vec<u32>,
    pub dst: Vec<u32>,
}

impl Graph {
    pub fn new(age: Vec<i32>, mut edges: Vec<(u32, u32)>) -> Self {
        edges.sort_by_key(|&(s, t)| (t, s));
        let (src, dst) = edges.into_iter().unzip();
        let pid = (0..age.len() as u32).collect();
        Graph {
            missing: vec![false; age.len()],
            age,
            pid,
            src,
            dst,
        }
    }
    pub fn without_ages(mut self, missing: impl Fn(usize) -> bool) -> Self {
        self.missing = (0..self.n()).map(missing).collect();
        self
    }
    pub fn nullable(&self) -> bool {
        self.missing.contains(&true)
    }
    pub fn age_of(&self, r: usize) -> Option<i32> {
        (!self.missing[r]).then(|| self.age[r])
    }
    pub fn n(&self) -> usize {
        self.age.len()
    }
}

/// #1305's DAG, 0-based.
pub fn dag() -> Graph {
    Graph::new(
        vec![30, 40, 50, 60, 70],
        vec![(0, 1), (0, 2), (1, 2), (2, 3), (3, 4)],
    )
}
/// #1305's cycle {1→2, 2→1, 2→2}, 0-based.
pub fn cycle() -> Graph {
    Graph::new(vec![30, 60], vec![(0, 1), (1, 0), (1, 1)])
}
/// Parallel edges 0→1 twice, a self-loop on 2, and 2→1.
pub fn parallel() -> Graph {
    Graph::new(vec![25, 35, 45], vec![(0, 1), (0, 1), (2, 2), (2, 1)])
}
pub fn hashed(n: u64) -> Graph {
    let mix = |mut x: u64| {
        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    };
    let age = (0..n as i32).map(|i| 20 + (i % 60)).collect();
    let edges = (0..n)
        .map(|j| ((mix(2 * j) % n) as u32, (mix(2 * j + 1) % n) as u32))
        .collect();
    Graph::new(age, edges)
}

pub fn binding() -> Binding {
    Binding {
        nodes: vec![NodeTable {
            label: "Person".into(),
            id_property: "person_id".into(),
            properties: vec![
                ("age".into(), Col(0), FieldKind::I32),
                ("person_id".into(), Col(1), FieldKind::Code),
            ],
            nullable: vec![],
        }],
        edges: vec![EdgeTable {
            rel_type: "KNOWS".into(),
            label: "Person".into(),
            src: Col(0),
            dst: Col(1),
            dst_ordered: true,
            src_properties: vec![("age".into(), Col(2), FieldKind::I32)],
            dst_properties: vec![("age".into(), Col(3), FieldKind::I32)],
            nullable: vec![],
            // on by the edges that leave, or arrive at, the row's node
            degrees: [(1, 0, 4), (0, 1, 5), (1, 1, 6), (0, 0, 7)]
                .map(|(at, by, lane)| Degree {
                    at: Col(at),
                    rel_type: "KNOWS".into(),
                    by: Col(by),
                    lane: Col(lane),
                })
                .into(),
        }],
    }
}

/// [`binding`], with the age nullable where `g` misses one.
pub fn binding_of(g: &Graph) -> Binding {
    let mut b = binding();
    if g.nullable() {
        b.nodes[0].nullable = vec![Col(0)];
        b.edges[0].nullable = vec![Col(2), Col(3)];
    }
    b
}

/// The Cypher → Quack answer.
pub fn quack(g: &Graph, q: &str) -> Result<(Answer, Demand), Refusal> {
    let c = compile(q, &HashMap::new(), &binding_of(g))?;
    let a = with_tables(g, |person, knows| run(&c, person, knows)).expect("executes");
    Ok((a, c.demand))
}

/// Execute a one-row query over the table its plan names.
pub fn run(
    c: &Compiled,
    person: TableLanes<'_>,
    knows: TableLanes<'_>,
) -> Result<Answer, RunError> {
    c.execute(match c.on {
        On::Nodes(_) => person,
        On::Edges { .. } => knows,
    })
}

/// At each edge, how many edges of `h` that join two of its people have the
/// person `at[edge]` at their end `by`.
pub fn degree(at: &[u32], h: &Graph, by: &[u32]) -> Vec<i32> {
    let joins = |e: &usize| h.src[*e].max(h.dst[*e]) < h.n() as u32;
    let mut count = HashMap::new();
    for e in (0..by.len()).filter(joins) {
        *count.entry(by[e]).or_insert(0) += 1;
    }
    at.iter()
        .map(|r| count.get(r).copied().unwrap_or(0))
        .collect()
}

/// One bit per row, set where `on`.
pub fn plane(rows: usize, on: impl Fn(usize) -> bool) -> Vec<u64> {
    let mut words = vec![0u64; rows.div_ceil(64)];
    for r in (0..rows).filter(|&r| on(r)) {
        words[r / 64] |= 1 << (r % 64);
    }
    words
}

/// `g` as [`binding`] names it: the node table, then the edge table with its
/// nodes' ages beside each edge. An end that is no node carries age 50, which
/// most conditions admit, so only the live plane keeps it out.
pub fn with_tables<T>(g: &Graph, f: impl FnOnce(TableLanes<'_>, TableLanes<'_>) -> T) -> T {
    let has_age = |r: u32| g.missing.get(r as usize).is_none_or(|m| !m);
    let ages = |of: &[u32]| -> Vec<i32> {
        let age = |&r: &u32| g.age.get(r as usize).copied().unwrap_or(50);
        of.iter().map(age).collect()
    };
    let edges = g.src.len();
    let (src_age, dst_age) = (ages(&g.src), ages(&g.dst));
    let node = |r: u32| (r as usize) < g.n();
    let degrees = [
        degree(&g.dst, g, &g.src),
        degree(&g.src, g, &g.dst),
        degree(&g.dst, g, &g.dst),
        degree(&g.src, g, &g.src),
    ];
    let live = plane(edges, |e| node(g.src[e]) && node(g.dst[e]));
    let present = plane(g.n(), |r| !g.missing[r]);
    let src_present = plane(edges, |e| has_age(g.src[e]));
    let dst_present = plane(edges, |e| has_age(g.dst[e]));
    let (nodes, ends): (&[&[u64]], &[&[u64]]) = if g.nullable() {
        (&[&present], &[&src_present, &dst_present])
    } else {
        (&[], &[])
    };
    let person = TableLanes {
        n_rows: g.n(),
        live: None,
        lanes: &[LaneRef::I32(&g.age), LaneRef::U32(&g.pid)],
        validity: nodes,
    };
    let knows = TableLanes {
        n_rows: edges,
        live: Some(&live),
        lanes: &[
            LaneRef::U32(&g.src),
            LaneRef::U32(&g.dst),
            LaneRef::I32(&src_age),
            LaneRef::I32(&dst_age),
            LaneRef::I32(&degrees[0]),
            LaneRef::I32(&degrees[1]),
            LaneRef::I32(&degrees[2]),
            LaneRef::I32(&degrees[3]),
        ],
        validity: ends,
    };
    f(person, knows)
}

pub fn int(a: Answer) -> Option<i64> {
    match a {
        Answer::Int(v) => Some(v),
        Answer::OptInt(v) => v,
    }
}

/// Oracles, row at a time.
pub fn walks1(g: &Graph) -> i64 {
    g.src.len() as i64
}
pub fn distinct_dst(g: &Graph) -> i64 {
    let mut s = g.dst.clone();
    s.dedup();
    s.len() as i64
}
/// Two-hop walks by their definition: every pair of edges that meet. The
/// code under test multiplies degrees; this must not.
pub fn walks2(g: &Graph) -> Option<i64> {
    pairs(g.src.len(), g.src.len(), |i, j| g.dst[i] == g.src[j])
}
/// The two-hop walks whose person `end(first edge, second edge)` has an age.
fn walks2_with_age(g: &Graph, end: impl Fn(usize, usize) -> u32) -> Option<i64> {
    pairs(g.src.len(), g.src.len(), |i, j| {
        g.dst[i] == g.src[j] && g.age_of(end(i, j) as usize).is_some()
    })
}
pub fn ages(g: &Graph, f: impl Fn(i32) -> bool) -> Vec<i32> {
    g.age.iter().copied().filter(|&a| f(a)).collect()
}

pub fn fixtures() -> Vec<(&'static str, Graph)> {
    vec![
        ("dag", dag()),
        ("cycle", cycle()),
        ("parallel", parallel()),
        ("hashed1000", hashed(1000)),
    ]
}

/// Queries over graphs with every property present.
pub const CASES: &[(&str, Oracle, Demand)] = &[
    (
        "MATCH (n:Person) RETURN count(*)",
        |g| Some(g.n() as i64),
        Demand::TerminalSet,
    ),
    // a bound property: a dense lane, so its count is the row count
    (
        "MATCH (n:Person) RETURN count(n.age)",
        |g| Some(g.n() as i64),
        Demand::TerminalSet,
    ),
    (
        "MATCH (n:Person) WHERE n.age > 50 RETURN count(*)",
        |g| Some(ages(g, |a| a > 50).len() as i64),
        Demand::TerminalSet,
    ),
    (
        "MATCH (n:Person) WHERE n.age >= 40 AND NOT n.age = 60 RETURN count(*)",
        |g| Some(ages(g, |a| a >= 40 && a != 60).len() as i64),
        Demand::TerminalSet,
    ),
    (
        "MATCH (n:Person) WHERE n.age < 31 OR n.age <= 25 RETURN count(*)",
        |g| Some(ages(g, |a| a < 31).len() as i64),
        Demand::TerminalSet,
    ),
    (
        "MATCH (n:Person) WHERE 50 < n.age RETURN count(*)",
        |g| Some(ages(g, |a| a > 50).len() as i64),
        Demand::TerminalSet,
    ),
    (
        "MATCH (n:Person) WHERE n.person_id <> 1 RETURN count(*)",
        |g| Some(g.n() as i64 - 1),
        Demand::TerminalSet,
    ),
    (
        "MATCH (n:Person) WHERE n.age > 50 RETURN sum(n.age)",
        |g| Some(ages(g, |a| a > 50).iter().map(|&a| a as i64).sum()),
        Demand::TerminalSet,
    ),
    (
        "MATCH (n:Person) WHERE n.age > 31 RETURN min(n.age)",
        |g| ages(g, |a| a > 31).into_iter().min().map(i64::from),
        Demand::TerminalSet,
    ),
    (
        "MATCH (n:Person) RETURN max(n.age)",
        |g| g.age.iter().copied().max().map(i64::from),
        Demand::TerminalSet,
    ),
    (
        "MATCH (n:Person) WHERE n.age > 1000 RETURN max(n.age)",
        |_| None,
        Demand::TerminalSet,
    ),
    // one hop: one edge row is one walk
    (
        "MATCH (a:Person)-[:KNOWS]->(b:Person) RETURN count(*)",
        |g| Some(walks1(g)),
        Demand::TerminalCount,
    ),
    (
        "MATCH (b:Person)<-[:KNOWS]-(a:Person) RETURN count(*)",
        |g| Some(walks1(g)),
        Demand::TerminalCount,
    ),
    (
        "MATCH (a:Person)-[:KNOWS]->(b:Person) RETURN count(DISTINCT b.person_id)",
        |g| Some(distinct_dst(g)),
        Demand::TerminalSet,
    ),
    (
        "MATCH (a:Person)-[:KNOWS]->(b:Person) RETURN count(*) LIMIT 5",
        |g| Some(walks1(g)),
        Demand::TerminalCount,
    ),
];

/// The present ages `keep` admits.
pub fn some(g: &Graph, keep: impl Fn(i32) -> bool) -> Vec<i64> {
    let ages = (0..g.n()).filter_map(|r| g.age_of(r));
    ages.filter(|&a| keep(a)).map(i64::from).collect()
}
/// The edge endpoints in `of` whose age is present.
pub fn ends(g: &Graph, of: &[u32]) -> Option<i64> {
    let have = of.iter().filter(|&&r| g.age_of(r as usize).is_some());
    Some(have.count() as i64)
}
/// Queries whose answer depends on missing properties.
pub const MISSING_CASES: &[(&str, Oracle)] = &[
    ("MATCH (n:Person) RETURN count(*)", |g| Some(g.n() as i64)),
    ("MATCH (n:Person) RETURN count(n.age)", |g| {
        Some(some(g, |_| true).len() as i64)
    }),
    ("MATCH (n:Person) WHERE n.age >= 40 RETURN count(*)", |g| {
        Some(some(g, |a| a >= 40).len() as i64)
    }),
    (
        "MATCH (n:Person) WHERE NOT n.age >= 40 RETURN count(*)",
        |g| Some(some(g, |a| a < 40).len() as i64),
    ),
    ("MATCH (n:Person) WHERE n.age <> 40 RETURN count(*)", |g| {
        Some(some(g, |a| a != 40).len() as i64)
    }),
    (
        "MATCH (n:Person) WHERE n.age IS NULL RETURN count(*)",
        |g| Some(g.missing.iter().filter(|&&m| m).count() as i64),
    ),
    (
        "MATCH (n:Person) WHERE n.age IS NOT NULL RETURN count(*)",
        |g| Some(some(g, |_| true).len() as i64),
    ),
    (
        "MATCH (n:Person) WHERE n.person_id IS NULL RETURN count(*)",
        |_| Some(0),
    ),
    (
        "MATCH (n:Person) WHERE n.person_id IS NOT NULL RETURN count(*)",
        |g| Some(g.n() as i64),
    ),
    (
        "MATCH (n:Person) WHERE n.age IS NULL OR n.age > 50 RETURN count(*)",
        |g| Some((g.n() - some(g, |a| a <= 50).len()) as i64),
    ),
    ("MATCH (n:Person) RETURN sum(n.age)", |g| {
        Some(some(g, |_| true).iter().sum())
    }),
    ("MATCH (n:Person) RETURN min(n.age)", |g| {
        some(g, |_| true).into_iter().min()
    }),
    ("MATCH (n:Person) RETURN max(n.age)", |g| {
        some(g, |_| true).into_iter().max()
    }),
    (
        "MATCH (a:Person)-[:KNOWS]->(b:Person) RETURN count(*)",
        |g| Some(walks1(g)),
    ),
    (
        "MATCH (a:Person)-[:KNOWS]->(b:Person) RETURN count(b.age)",
        |g| ends(g, &g.dst),
    ),
    (
        "MATCH (a:Person)-[:KNOWS]->(b:Person) RETURN count(a.age)",
        |g| ends(g, &g.src),
    ),
    (
        "MATCH (b:Person)<-[:KNOWS]-(a:Person) RETURN count(a.age)",
        |g| ends(g, &g.src),
    ),
    (
        "MATCH (a:Person)-[:KNOWS]->(b:Person) RETURN count(DISTINCT b.person_id)",
        |g| Some(distinct_dst(g)),
    ),
];

/// Graphs with missing ages. The stale payloads at those rows would pass the
/// predicates.
pub fn missing_graphs() -> Vec<(&'static str, Graph)> {
    vec![
        // the first and the oldest are missing
        ("dag", dag().without_ages(|r| r == 0 || r == 4)),
        ("parallel", parallel().without_ages(|r| r == 1)),
        ("hashed1000", hashed(1000).without_ages(|r| r % 7 < 3)),
        ("all missing", dag().without_ages(|_| true)),
    ]
}

pub const TWO_HOPS: &str =
    "MATCH (a:Person)-[:KNOWS]->(b:Person)-[:KNOWS]->(c:Person) RETURN count(*)";

/// Two hops: the four arrow pairs, and a count of each node's age.
pub const TWO_HOP_CASES: &[(&str, Oracle)] = &[
    (TWO_HOPS, walks2),
    (
        "MATCH (a:Person)<-[:KNOWS]-(b:Person)<-[:KNOWS]-(c:Person) RETURN count(*)",
        walks2,
    ),
    (
        "MATCH (a:Person)-[:KNOWS]->(b:Person)<-[:KNOWS]-(c:Person) RETURN count(*)",
        |g| pairs(g.src.len(), g.src.len(), |i, j| g.dst[i] == g.dst[j]),
    ),
    (
        "MATCH (a:Person)<-[:KNOWS]-(b:Person)-[:KNOWS]->(c:Person) RETURN count(*)",
        |g| pairs(g.src.len(), g.src.len(), |i, j| g.src[i] == g.src[j]),
    ),
    (
        "MATCH (a:Person)-[:KNOWS]->(b:Person)-[:KNOWS]->(c:Person) RETURN count(a.age)",
        |g| walks2_with_age(g, |i, _| g.src[i]),
    ),
    (
        "MATCH (a:Person)-[:KNOWS]->(b:Person)-[:KNOWS]->(c:Person) RETURN count(b.age)",
        |g| walks2_with_age(g, |i, _| g.dst[i]),
    ),
    (
        "MATCH (a:Person)-[:KNOWS]->(b:Person)-[:KNOWS]->(c:Person) RETURN count(c.age)",
        |g| walks2_with_age(g, |_, j| g.dst[j]),
    ),
];

/// `(query, the column DataFusion wrongly reads, answer)`.
pub type NodeVariableCase = (&'static str, &'static str, fn(&Graph) -> i64);

/// Counts of a node variable.
pub const NODE_VARIABLE_CASES: &[NodeVariableCase] = &[
    (
        "MATCH (a:Person)-[:KNOWS]->(b:Person) RETURN count(DISTINCT b)",
        "b__id",
        distinct_dst,
    ),
    ("MATCH (n:Person) RETURN count(n)", "n__id", |g| {
        g.n() as i64
    }),
];

/// Every pair of an edge and a person, or of two edges, that `keep` admits.
pub fn pairs(n: usize, m: usize, keep: impl Fn(usize, usize) -> bool) -> Option<i64> {
    let row = |i: usize| (0..m).filter(|&j| keep(i, j)).count() as i64;
    Some((0..n).map(row).sum())
}

/// Later patterns that share, or do not share, a node with what came before.
/// The planner must join each on the node it shares, and on nothing else.
/// `false`: this crate refuses the shape, so only DataFusion answers it.
pub const SHARED_NODE_CASES: &[(&str, Oracle, bool)] = &[
    // the repeated node carries a property map
    (
        "MATCH (a:Person) MATCH (a:Person {age: 50}) RETURN count(*)",
        |g| Some(ages(g, |a| a == 50).len() as i64),
        true,
    ),
    (
        "MATCH (a:Person) MATCH (a {age: 50})-[:KNOWS]->(b:Person) RETURN count(*)",
        |g| Some(ages_at(g, &g.src, 50)),
        true,
    ),
    (
        "MATCH (b:Person) MATCH (a:Person)-[:KNOWS]->(b {age: 50}) RETURN count(*)",
        |g| Some(ages_at(g, &g.dst, 50)),
        true,
    ),
    // nothing shared: a cross product
    (
        "MATCH (a:Person) MATCH (:Person)-[:KNOWS]->(b:Person) RETURN count(*)",
        |g| Some(g.n() as i64 * walks1(g)),
        false,
    ),
    (
        "MATCH (a:Person) MATCH (c:Person)-[:KNOWS]->(b:Person) RETURN count(*)",
        |g| Some(g.n() as i64 * walks1(g)),
        false,
    ),
    // the shared node ends the path
    (
        "MATCH (a:Person) MATCH (:Person)-[:KNOWS]->(a) RETURN count(*)",
        |g| Some(walks1(g)),
        true,
    ),
    (
        "MATCH (a:Person) MATCH (c:Person)-[:KNOWS]->(a) RETURN count(*)",
        |g| Some(walks1(g)),
        true,
    ),
    (
        "MATCH (a:Person)-[:KNOWS]->(b:Person), (c:Person)-[:KNOWS]->(b) RETURN count(*)",
        |g| pairs(g.src.len(), g.src.len(), |i, j| g.dst[i] == g.dst[j]),
        true,
    ),
    // the shared node is inside the path
    (
        "MATCH (b:Person) MATCH (a:Person)-[:KNOWS]->(b)-[:KNOWS]->(c:Person) RETURN count(*)",
        |g| pairs(g.src.len(), g.src.len(), |i, j| g.dst[i] == g.src[j]),
        false,
    ),
];

/// The endpoints in `of` whose age is `age`.
fn ages_at(g: &Graph, of: &[u32], age: i32) -> i64 {
    let hit = of.iter().filter(|&&r| g.age_of(r as usize) == Some(age));
    hit.count() as i64
}

/// A condition on one node (`$`), and whether it is TRUE for a node with this
/// age and id. `None` is a missing age: a comparison with it is unknown, and
/// so is its `NOT`.
pub type NodePredicate = (&'static str, fn(Option<i32>, u32) -> bool);

pub const NODE_PREDICATES: &[NodePredicate] = &[
    ("$.age > 50", |a, _| a.is_some_and(|a| a > 50)),
    ("$.age >= 50", |a, _| a.is_some_and(|a| a >= 50)),
    ("$.age < 50", |a, _| a.is_some_and(|a| a < 50)),
    ("$.age <= 50", |a, _| a.is_some_and(|a| a <= 50)),
    ("$.age = 50", |a, _| a == Some(50)),
    ("$.age <> 50", |a, _| a.is_some_and(|a| a != 50)),
    ("50 < $.age", |a, _| a.is_some_and(|a| a > 50)),
    ("NOT $.age > 50", |a, _| a.is_some_and(|a| a <= 50)),
    ("NOT $.age = 50", |a, _| a.is_some_and(|a| a != 50)),
    ("$.age IS NULL", |a, _| a.is_none()),
    ("NOT $.age IS NULL", |a, _| a.is_some()),
    ("$.age IS NOT NULL", |a, _| a.is_some()),
    ("NOT ($.age > 30 AND $.age <= 60)", |a, _| {
        a.is_some_and(|a| a <= 30 || a > 60)
    }),
    ("($.age < 40 OR $.age > 60)", |a, _| {
        a.is_some_and(|a| !(40..=60).contains(&a))
    }),
    ("NOT ($.age = 50 OR $.age IS NULL)", |a, _| {
        a.is_some_and(|a| a != 50)
    }),
    // no value is past the end of the lane
    ("$.age > 2147483647", |_, _| false),
    ("$.age <> 2147483647", |a, _| a.is_some()),
    ("$.person_id = 1", |_, id| id == 1),
    ("$.person_id <> 1", |_, id| id != 1),
    ("NOT $.person_id = 1", |_, id| id != 1),
    ("($.person_id = 1 OR $.age > 50)", |a, id| {
        id == 1 || a.is_some_and(|a| a > 50)
    }),
];

/// Whether node `r` of `g` passes `p`; a row past the node table is no node.
fn passes(g: &Graph, p: NodePredicate, r: u32) -> bool {
    (r as usize) < g.n() && p.1(g.age_of(r as usize), r)
}

/// `(query, answer)` for conditions on the nodes of one hop and of two: on
/// each node alone, and a different one on every node at once.
pub fn filtered_hops(g: &Graph) -> Vec<(String, i64)> {
    const ANY: NodePredicate = ("", |_, _| true);
    let all = NODE_PREDICATES;
    let mut out = Vec::new();
    for (i, &p) in all.iter().enumerate() {
        let (q, r) = (all[(i + 5) % all.len()], all[(i + 11) % all.len()]);
        let one = "MATCH (a:Person)-[:KNOWS]->(b:Person) WHERE";
        let cases = [(p, ANY), (ANY, p), (p, q)];
        for (pa, pb) in cases {
            let terms = [(pa, "a"), (pb, "b")];
            let n = (0..g.src.len())
                .filter(|&e| passes(g, pa, g.src[e]) && passes(g, pb, g.dst[e]))
                .count();
            out.push((
                format!("{one} {} RETURN count(*)", conjunction(&terms)),
                n as i64,
            ));
        }
        let two = "MATCH (a:Person)-[:KNOWS]->(b:Person)-[:KNOWS]->(c:Person) WHERE";
        let cases = [
            (p, ANY, ANY),
            (ANY, p, ANY),
            (ANY, ANY, p),
            (p, q, ANY),
            (ANY, q, r),
            (p, q, r),
        ];
        for (pa, pb, pc) in cases {
            let terms = [(pa, "a"), (pb, "b"), (pc, "c")];
            let n = pairs(g.src.len(), g.src.len(), |i, j| {
                g.dst[i] == g.src[j]
                    && passes(g, pa, g.src[i])
                    && passes(g, pb, g.dst[i])
                    && passes(g, pc, g.dst[j])
            });
            let q = format!("{two} {} RETURN count(*)", conjunction(&terms));
            out.push((q, n.unwrap()));
        }
    }
    return out;

    fn conjunction(terms: &[(NodePredicate, &str)]) -> String {
        let stated = terms.iter().filter(|(p, _)| !p.0.is_empty());
        let texts: Vec<String> = stated.map(|(p, v)| p.0.replace('$', v)).collect();
        texts.join(" AND ")
    }
}

/// Graphs small enough for [`filtered_hops`]' loops.
pub fn small_graphs() -> Vec<(&'static str, Graph)> {
    vec![
        ("dag", dag()),
        ("parallel", parallel()),
        (
            "dag, ages missing",
            dag().without_ages(|r| r == 0 || r == 2),
        ),
        ("hashed", hashed(150).without_ages(|r| r % 7 < 2)),
    ]
}
