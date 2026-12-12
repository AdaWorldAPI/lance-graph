//! LG-COG-001 P3, live: Claude names the registered method that answers a
//! question; the substrate admits it, borrows its reads in place
//! (`borrow_all`, the #2160 read), runs the guard's mask-RISC program, and the
//! lab's scalar oracle checks the answer for the question that was asked.
//! Needs `ANTHROPIC_API_KEY` or `CLAUDE_API_KEY` (the first wins when both
//! are set); one call per question.
//!
//! cargo run --manifest-path crates/lance-graph-flow/Cargo.toml \
//!     --features rig --example teacher_p3 [model]

use foundry_parity_lab::bind::{World, CLASS};
use foundry_parity_lab::fixture::{self as fx, STORES};
use foundry_parity_lab::method::{method_id, PreparedMethod, QS};
use foundry_parity_lab::oracle::{Cook, Oracle};
use foundry_parity_lab::source::{Network, Order};
use lance_graph_dt64::MethodId;
use lance_graph_flow::{method_question, parse_method_candidate, teacher};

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

#[tokio::main]
async fn main() {
    let model = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "claude-sonnet-5-5".to_string());
    let world = World::new();
    let net = Network::ingest(Order::Identity);
    let catalog: Vec<(MethodId, String)> = (0..fx::ITEMS)
        .flat_map(|m| QS.map(|q| (method_id(m, q), format!("CanCook(item {m}, q {q})"))))
        .collect();

    let asks = [(2usize, 3i32), (0, 1), (5, 3)];
    let mut verified = 0;
    for (m, q) in asks {
        let ask = format!("Which stores can make {q} of item {m}?");
        let text = match teacher::ask(&model, &method_question(&ask, CLASS, &catalog)).await {
            Ok(t) => t,
            Err(e) => {
                println!("{ask} teacher call failed: {e}");
                continue;
            }
        };
        println!("{ask} teacher said {:?}", text.trim());
        let c = match parse_method_candidate(&text) {
            Ok(c) => c,
            Err(r) => {
                println!("  refused at the boundary: {r:?}");
                continue;
            }
        };
        let r = match world.store.method_ref(c.class, c.method) {
            Ok(r) => r,
            Err(r) => {
                println!("  refused by the store: {r:?}");
                continue;
            }
        };
        match PreparedMethod::prepare(&world, &net, &r, true).and_then(|p| p.run()) {
            Ok(run) => {
                let ok = run.stores == oracle_set(m, q);
                verified += usize::from(ok);
                println!(
                    "  ran method {}: {} stores; oracle for the question agrees: {ok}",
                    c.method.0, run.count
                );
            }
            Err(e) => println!("  refused at execution: {e:?}"),
        }
    }
    println!(
        "model {model}: {verified} of {} answers verified",
        asks.len()
    );
}
