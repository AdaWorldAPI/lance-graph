//! What a query text asks for, as [`QueryFeatures`]: hints that strategies
//! score themselves by, never an answer.
//!
//! Text the shared Cypher parser accepts is read from its syntax tree, so a
//! word inside a string or a property name is not a keyword. Other text
//! (writes, GQL, free text) is searched for keywords.

use lance_graph_cypher::ast::{CypherQuery, GraphPattern, ReadingClause, ValueExpression};
use lance_graph_cypher::parser::parse_cypher_query;

use crate::traits::QueryFeatures;

/// Whether the shared parser reads `query` as Cypher. Such a query has one
/// parser: the other languages' strategies stand down.
pub fn is_cypher(query: &str) -> bool {
    parse_cypher_query(query).is_ok()
}

/// The features of `query`.
pub fn detect(query: &str) -> QueryFeatures {
    let q = query.to_uppercase();
    let any = |words: &[&str]| words.iter().any(|w| q.contains(w));
    // No Cypher keyword names these, so they are always a word search.
    let mut f = QueryFeatures {
        has_fingerprint_scan: any(&["HAMMING", "FINGERPRINT", "RESONATE"]),
        has_resonance: any(&["RESONATE"]),
        has_truth_values: any(&["TRUTH", "CONFIDENCE"]),
        has_workflow: any(&["WORKFLOW", "TASK"]),
        ..QueryFeatures::default()
    };
    match parse_cypher_query(query) {
        Ok(ast) => read(&ast, &mut f),
        Err(_) => {
            f.has_graph_pattern = any(&["MATCH"]);
            f.has_variable_length_path = any(&["*..", "*1..", "*2.."]);
            f.has_aggregation = any(&["COUNT", "SUM", "AVG", "COLLECT"]);
            f.has_mutation = any(&["CREATE", "SET", "DELETE", "MERGE"]);
            f.num_match_clauses = q.matches("MATCH").count();
        }
    }
    let mut complexity = f.num_match_clauses as f64 * 0.2;
    if f.has_variable_length_path {
        complexity += 0.3;
    }
    if f.has_fingerprint_scan {
        complexity += 0.2;
    }
    if f.has_aggregation {
        complexity += 0.1;
    }
    f.estimated_complexity = complexity.min(1.0);
    f
}

/// The grammar has no write clause, so a parsed query never mutates.
fn read(ast: &CypherQuery, f: &mut QueryFeatures) {
    let clauses = ast
        .reading_clauses
        .iter()
        .chain(&ast.post_with_reading_clauses);
    for clause in clauses {
        let ReadingClause::Match(m) = clause else {
            continue;
        };
        f.has_graph_pattern = true;
        f.num_match_clauses += 1;
        for pattern in &m.patterns {
            f.num_nodes += 1;
            if let GraphPattern::Path(path) = pattern {
                f.num_nodes += path.segments.len();
                f.num_edges += path.segments.len();
                f.has_variable_length_path |= path
                    .segments
                    .iter()
                    .any(|s| s.relationship.length.is_some());
            }
        }
    }
    let items = ast.with_clause.iter().flat_map(|w| &w.items);
    f.has_aggregation = items
        .chain(&ast.return_clause.items)
        .any(|item| aggregates(&item.expression));
}

fn aggregates(e: &ValueExpression) -> bool {
    match e {
        ValueExpression::AggregateFunction { .. } => true,
        ValueExpression::ScalarFunction { args, .. } => args.iter().any(aggregates),
        ValueExpression::Arithmetic { left, right, .. }
        | ValueExpression::VectorDistance { left, right, .. }
        | ValueExpression::VectorSimilarity { left, right, .. } => {
            aggregates(left) || aggregates(right)
        }
        ValueExpression::Variable(_)
        | ValueExpression::Property(_)
        | ValueExpression::Literal(_)
        | ValueExpression::Parameter(_)
        | ValueExpression::VectorLiteral(_) => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_word_in_a_string_or_a_name_is_no_keyword() {
        let f = detect("MATCH (n:Person) WHERE n.name = 'COUNT the MATCH *1..' RETURN n.dataset");
        assert!(f.has_graph_pattern);
        assert!(!f.has_aggregation && !f.has_mutation && !f.has_variable_length_path);
        assert_eq!((f.num_match_clauses, f.num_nodes, f.num_edges), (1, 1, 0));
    }

    #[test]
    fn the_syntax_tree_is_counted() {
        let f = detect(
            "MATCH (a:P)-[:R]->(b:P)-[:R*3..5]->(c:P), (d:P) MATCH (e:P) \
             WITH count(a) AS k MATCH (f:P) RETURN k",
        );
        assert_eq!((f.num_match_clauses, f.num_nodes, f.num_edges), (3, 6, 2));
        // `*3..` is no word the search knows
        assert!(f.has_variable_length_path && f.has_aggregation);
        assert!((f.estimated_complexity - 1.0).abs() < 1e-9);
    }

    #[test]
    fn other_text_is_searched_for_keywords() {
        for q in ["CREATE (n:Person)", "MATCH (n:Person) SET n.age = 1"] {
            assert!(!is_cypher(q) && detect(q).has_mutation, "{q}");
        }
        let f = detect("MATCH ANY SHORTEST (a)-[:R]->(b) RETURN COUNT(b)");
        assert!(f.has_graph_pattern && f.has_aggregation);
    }
}
