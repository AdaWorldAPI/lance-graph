//! LG-COG-001 P2, live: ask Claude through Rig, then parse, resolve, admit,
//! run and judge. Needs `ANTHROPIC_API_KEY` or `CLAUDE_API_KEY` (the first
//! wins when both are set); one call per verdict case.
//!
//! cargo run --manifest-path crates/lance-graph-flow/Cargo.toml \
//!     --features rig --example teacher_p2 [model]

use lance_graph_contract::kanban::KanbanColumn;
use lance_graph_contract::revision::{CounterfactualVerdict, EvidentialEffect, RevisionVerdict};
use lance_graph_dt64::rubicon::{register_rubicon, RubiconView};
use lance_graph_dt64::BindStore;
use lance_graph_flow::{judge, parse_candidate, question, teacher};

#[tokio::main]
async fn main() {
    let model = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "claude-sonnet-5-5".to_string());
    let mut store = BindStore::new();
    register_rubicon(&mut store, &RubiconView::new()).expect("the Rubicon table registers");

    let cases = [
        (
            EvidentialEffect::IncreaseEligible,
            CounterfactualVerdict::NotRun,
        ),
        (
            EvidentialEffect::IncreaseEligible,
            CounterfactualVerdict::Necessary,
        ),
        (
            EvidentialEffect::NoIncrease,
            CounterfactualVerdict::Necessary,
        ),
        (EvidentialEffect::Suspend, CounterfactualVerdict::NotRun),
    ];
    let mut held = 0;
    for (effect, counterfactual) in cases {
        let verdict = RevisionVerdict {
            effect,
            counterfactual,
        };
        let q = question(KanbanColumn::Evaluation, verdict);
        let text = match teacher::ask(&model, &q).await {
            Ok(t) => t,
            Err(e) => {
                println!("{effect:?}/{counterfactual:?}: teacher call failed: {e}");
                continue;
            }
        };
        println!(
            "{effect:?}/{counterfactual:?}: teacher said {:?}",
            text.trim()
        );
        match parse_candidate(&text) {
            Err(r) => println!("  refused at the boundary: {r:?}"),
            Ok(c) if c.verdict != verdict || c.phase != KanbanColumn::Evaluation => {
                println!("  refused: the candidate restates another case: {c:?}")
            }
            Ok(c) => match judge(&store, &c) {
                Ok(j) => {
                    held += usize::from(j.claim_held);
                    println!(
                        "  decided {:?}; teacher claimed {:?}; claim held: {}",
                        j.next, c.claim, j.claim_held
                    );
                }
                Err(r) => println!("  refused: {r:?}"),
            },
        }
    }
    println!("model {model}: {held} of {} claims held", cases.len());
}
