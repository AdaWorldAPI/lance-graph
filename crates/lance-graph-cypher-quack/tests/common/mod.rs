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
    compile, Answer, Binding, Demand, EdgeTable, Kind, NodeTable, Refusal, TableLanes,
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
                ("age".into(), Col(0), Kind::I32),
                ("person_id".into(), Col(1), Kind::U32),
            ],
            nullable: vec![],
        }],
        edges: vec![EdgeTable {
            rel_type: "KNOWS".into(),
            label: "Person".into(),
            src: Col(0),
            dst: Col(1),
            dst_ordered: true,
        }],
    }
}

/// The Cypher → Quack answer.
pub fn quack(g: &Graph, q: &str) -> Result<(Answer, Demand), Refusal> {
    let mut b = binding();
    let mut present = vec![0u64; g.n().div_ceil(64)];
    for r in (0..g.n()).filter(|&r| !g.missing[r]) {
        present[r / 64] |= 1 << (r % 64);
    }
    let planes: &[&[u64]] = if g.nullable() {
        b.nodes[0].nullable = vec![Col(0)];
        &[&present]
    } else {
        &[]
    };
    let c = compile(q, &HashMap::new(), &b)?;
    let person = [LaneRef::I32(&g.age), LaneRef::U32(&g.pid)];
    let edges = [LaneRef::U32(&g.src), LaneRef::U32(&g.dst)];
    let p = TableLanes {
        n_rows: g.n(),
        lanes: &person,
        validity: planes,
    };
    let e = TableLanes {
        n_rows: g.src.len(),
        lanes: &edges,
        validity: &[],
    };
    let a = match c.on {
        lance_graph_cypher_quack::On::Nodes(_) => c.execute(p, None),
        lance_graph_cypher_quack::On::Edges { .. } => c.execute(e, Some(p)),
    }
    .expect("executes");
    Ok((a, c.demand))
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
pub fn walks2(g: &Graph) -> i64 {
    let mut o = vec![0i64; g.n()];
    let mut i = vec![0i64; g.n()];
    for (&s, &t) in g.src.iter().zip(&g.dst) {
        o[s as usize] += 1;
        i[t as usize] += 1;
    }
    (0..g.n()).map(|b| i[b] * o[b]).sum()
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
