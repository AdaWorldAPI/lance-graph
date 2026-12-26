//! DataFusion against the row-at-a-time oracle that `lance-graph-cypher-quack`
//! is tested with, on the same queries. The two crates agree with one oracle,
//! so they agree with each other, and `lance-graph-cypher-quack` needs no
//! engine in its build.
//!
//! Goes when DataFusion's Cypher path goes.

#[path = "../../lance-graph-cypher-quack/tests/common/mod.rs"]
mod common;

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::{Array, Int32Array, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use common::*;
use lance_graph::{CypherQuery, GraphConfig};

fn batches(g: &Graph) -> HashMap<String, RecordBatch> {
    let person = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("person_id", DataType::Int32, false),
            Field::new("name", DataType::Utf8, false),
            Field::new("age", DataType::Int32, g.nullable()),
        ])),
        vec![
            Arc::new(Int32Array::from_iter_values(
                g.pid.iter().map(|&v| v as i32),
            )),
            Arc::new(StringArray::from_iter_values(
                (0..g.n()).map(|i| format!("p{i}")),
            )),
            Arc::new(Int32Array::from_iter((0..g.n()).map(|r| g.age_of(r)))),
        ],
    )
    .unwrap();
    let knows = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("src_id", DataType::Int32, false),
            Field::new("dst_id", DataType::Int32, false),
        ])),
        vec![
            Arc::new(Int32Array::from_iter_values(
                g.src.iter().map(|&v| v as i32),
            )),
            Arc::new(Int32Array::from_iter_values(
                g.dst.iter().map(|&v| v as i32),
            )),
        ],
    )
    .unwrap();
    HashMap::from([("Person".to_string(), person), ("KNOWS".to_string(), knows)])
}

fn df_config() -> GraphConfig {
    GraphConfig::builder()
        .with_node_label("Person", "person_id")
        .with_relationship("KNOWS", "src_id", "dst_id")
        .build()
        .unwrap()
}

/// The DataFusion answer, read as an integer (`None` = SQL NULL).
fn datafusion(g: &Graph, q: &str) -> Result<Option<i64>, String> {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let b = rt
        .block_on(
            CypherQuery::new(q)
                .unwrap()
                .with_config(df_config())
                .execute(batches(g), None),
        )
        .map_err(|e| e.to_string())?;
    assert_eq!(b.num_rows(), 1, "{q}: one row");
    let c = b.column(0);
    if let Some(a) = c.as_any().downcast_ref::<Int64Array>() {
        return Ok((!a.is_null(0)).then(|| a.value(0)));
    }
    if let Some(a) = c.as_any().downcast_ref::<Int32Array>() {
        return Ok((!a.is_null(0)).then(|| a.value(0) as i64));
    }
    panic!("{q}: result type {:?}", c.data_type())
}

/// DataFusion's `sum()` over no rows is NULL where openCypher says 0.
/// Inherited from upstream (the planner maps `sum` to SQL `SUM`); pinned so a
/// fix is noticed.
fn sum_of_nothing(q: &str, want: Option<i64>, rows: usize) -> bool {
    q.contains("sum(") && want == Some(0) && rows == 0
}

#[test]
fn datafusion_agrees_with_the_oracle() {
    let dense = CASES.iter().map(|&(q, o, _)| (q, o)).collect::<Vec<_>>();
    let runs = [
        (fixtures(), dense),
        (missing_graphs(), MISSING_CASES.to_vec()),
    ];
    let mut nothing = 0;
    for (graphs, cases) in runs {
        for (name, g) in graphs {
            for &(q, oracle) in &cases {
                let want = oracle(&g);
                let got = datafusion(&g, q)
                    .unwrap_or_else(|e| panic!("{name}: DataFusion failed {q}: {e}"));
                let floor = if q.contains("> 50") { 50 } else { i32::MIN };
                if sum_of_nothing(q, want, some(&g, |a| a > floor).len()) {
                    assert_eq!(got, None, "{name}: {q}");
                    nothing += 1;
                } else {
                    assert_eq!(got, want, "{name}: {q}");
                }
            }
        }
    }
    assert!(nothing > 0, "the empty sum was never reached");
}

/// DataFusion fails to plan a node-variable count because `COUNT(var)` reads
/// a hard-coded `<var>__id` column (`datafusion_planner/expression.rs`), not
/// the label's id field. Inherited from upstream; pinned so a fix is noticed.
#[test]
fn count_of_a_node_variable_is_an_inherited_datafusion_defect() {
    for (name, g) in fixtures() {
        for &(q, col, _) in NODE_VARIABLE_CASES {
            let e = datafusion(&g, q).expect_err("DataFusion plans a node-variable count");
            assert!(e.contains(col), "{name}: {e}");
        }
    }
}

/// #1305's witnesses: 2-hop counts are walks, not end nodes and not trails.
#[test]
fn two_hop_counts_are_walks() {
    assert_eq!(datafusion(&dag(), TWO_HOPS).unwrap(), Some(4));
    assert_eq!(datafusion(&cycle(), TWO_HOPS).unwrap(), Some(5));
    for (name, g) in fixtures().into_iter().chain(missing_graphs()) {
        for &(q, oracle) in TWO_HOP_CASES {
            assert_eq!(datafusion(&g, q).unwrap(), oracle(&g), "{name}: {q}");
        }
    }
}

/// Conditions on the nodes of one hop and two, missing ages included.
#[test]
fn a_condition_on_any_node_of_a_hop_filters_the_walks() {
    for (name, g) in small_graphs() {
        for (q, want) in filtered_hops(&g) {
            assert_eq!(datafusion(&g, &q).unwrap(), Some(want), "{name}: {q}");
        }
    }
}

/// A later pattern is joined on the node it shares, and on nothing else.
#[test]
fn a_shared_node_joins_and_nothing_else_does() {
    for (name, g) in fixtures() {
        for &(q, oracle, _) in SHARED_NODE_CASES {
            assert_eq!(datafusion(&g, q).unwrap(), oracle(&g), "{name}: {q}");
        }
    }
}
