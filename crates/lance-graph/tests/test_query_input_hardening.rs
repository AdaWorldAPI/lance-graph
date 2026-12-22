//! Query text is user input: it must produce a result or an error, never a
//! panic, and never a silently different query.

use arrow_array::{Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use lance_graph::config::GraphConfig;
use lance_graph::{CypherQuery, ExecutionStrategy};
use std::collections::HashMap;
use std::sync::Arc;

async fn names_where(predicate: &str) -> Vec<String> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("name", DataType::Utf8, false),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(vec![1, 2, 3, 4, 5])),
            Arc::new(StringArray::from(vec![
                "100%", "1000", "a_b", "axb", r"c\d",
            ])),
        ],
    )
    .unwrap();
    let config = GraphConfig::builder()
        .with_node_label("Item", "id")
        .build()
        .unwrap();
    let query = format!("MATCH (i:Item) WHERE i.name {predicate} RETURN i.name");
    let result = CypherQuery::new(&query)
        .unwrap()
        .with_config(config)
        .execute(
            HashMap::from([("Item".to_string(), batch)]),
            Some(ExecutionStrategy::DataFusion),
        )
        .await
        .unwrap();
    let column = result
        .column(0)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let mut names: Vec<String> = column.iter().map(|v| v.unwrap().to_string()).collect();
    names.sort();
    names
}

#[tokio::test]
async fn string_predicates_match_wildcard_characters_literally() {
    assert_eq!(names_where("CONTAINS '0%'").await, ["100%"]);
    assert_eq!(names_where("ENDS WITH '%'").await, ["100%"]);
    assert_eq!(names_where("STARTS WITH 'a_'").await, ["a_b"]);
    assert_eq!(names_where(r"CONTAINS '\'").await, [r"c\d"]);
}

#[tokio::test]
async fn like_keeps_its_wildcards() {
    assert_eq!(names_where("LIKE 'a_b'").await, ["a_b", "axb"]);
}

#[test]
fn oversized_and_negative_numbers_are_errors() {
    for query in [
        "MATCH (n:Item) WHERE n.id = 99999999999999999999 RETURN n.id",
        "MATCH (n:Item {id: -99999999999999999999}) RETURN n.id",
        "MATCH (n:Item) RETURN n.id LIMIT 99999999999999999999",
        "MATCH (n:Item) RETURN n.id LIMIT -1",
        "MATCH (n:Item) RETURN n.id SKIP -1",
    ] {
        assert!(CypherQuery::new(query).is_err(), "accepted: {query}");
    }
    assert!(
        CypherQuery::new("MATCH (n:Item) WHERE n.id = -9223372036854775808 RETURN n.id").is_ok()
    );
    assert!(CypherQuery::new("MATCH (n:Item) RETURN n.id SKIP 0 LIMIT 0").is_ok());
}

#[test]
fn names_that_start_like_a_literal_are_names() {
    for query in [
        "MATCH (nullable:Item) RETURN nullable.id",
        "MATCH (trueValue:Item) WHERE trueValue.id = 1 RETURN trueValue.id",
        "MATCH (n:Item) WHERE n.id = 1 RETURN falsehood",
    ] {
        let parsed = CypherQuery::new(query);
        assert!(parsed.is_ok(), "rejected: {query}: {:?}", parsed.err());
    }
}
