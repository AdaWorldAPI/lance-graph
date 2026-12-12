//! LG-COG-001, the teacher's two answer modes over the same P3 questions:
//!
//! - **inline marker:** one `CANDIDATE class=… method=…` line in the text;
//! - **microcode:** a tool-use `submit` call carrying method plans or an
//!   abstention (Rig's extractor tool definition, read raw).
//!
//! In both modes the prose is a cold artifact: kept, counted, never parsed.
//! Each accepted plan is resolved, admitted, run over the borrowed bag
//! (`borrow_all`, the #2160 read) and checked by the lab's scalar oracle for
//! the question asked. Needs `ANTHROPIC_API_KEY` or `CLAUDE_API_KEY` (the
//! first wins when both are set); two calls per question.
//!
//! cargo run --manifest-path crates/lance-graph-flow/Cargo.toml \
//!     --features rig --example teacher_modes [model]

use foundry_parity_lab::bind::{World, CLASS};
use foundry_parity_lab::fixture::{self as fx, STORES};
use foundry_parity_lab::method::{method_id, PreparedMethod, QS};
use foundry_parity_lab::oracle::{Cook, Oracle};
use foundry_parity_lab::source::{Network, Order};
use lance_graph_dt64::MethodId;
use lance_graph_flow::{
    method_question, parse_method_candidate, teacher, MethodCandidate, Microcode,
};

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

/// Resolve, admit, run and check one candidate; `Ok(true)` when the oracle
/// agrees for the question asked.
fn verify(
    world: &World,
    net: &Network,
    c: MethodCandidate,
    m: usize,
    q: i32,
) -> Result<bool, String> {
    let r = world
        .store
        .method_ref(c.class, c.method)
        .map_err(|e| format!("store: {e:?}"))?;
    let run = PreparedMethod::prepare(world, net, &r, true)
        .and_then(|p| p.run())
        .map_err(|e| format!("execution: {e:?}"))?;
    Ok(run.stores == oracle_set(m, q))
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
    // The last question has no registered method (q 2): an abstention is the
    // right answer there.
    let asks = [(2usize, 3i32), (0, 1), (5, 2)];
    let (mut marker_ok, mut micro_ok) = (0, 0);
    for (m, q) in asks {
        let ask = format!("Which stores can make {q} of item {m}?");
        let question = method_question(&ask, CLASS, &catalog);
        let registered = QS.contains(&q);
        println!("{ask} (registered: {registered})");

        match teacher::ask(&model, &question).await {
            Err(e) => println!("  marker: call failed: {e}"),
            Ok(text) => match parse_method_candidate(&text) {
                Err(r) => println!("  marker: refused at the boundary {r:?}"),
                Ok(c) => match verify(&world, &net, c, m, q) {
                    Ok(ok) => {
                        marker_ok += usize::from(ok);
                        println!("  marker: method {} verified: {ok}", c.method.0)
                    }
                    Err(e) => println!("  marker: method {} refused: {e}", c.method.0),
                },
            },
        }

        match teacher::ask_microcode(&model, &question).await {
            Err(e) => println!("  microcode: call failed: {e}"),
            Ok(turn) => {
                println!(
                    "  microcode: cold prose {} bytes, not read",
                    turn.cold.prose.len()
                );
                match turn.microcode {
                    Err(r) => println!("  microcode: refused at the boundary {r:?}"),
                    Ok(Microcode::Abstain) => {
                        let right = !registered;
                        micro_ok += usize::from(right);
                        println!("  microcode: abstained; correct: {right}");
                    }
                    Ok(Microcode::Plans(plans)) => {
                        let first = plans[0];
                        match verify(&world, &net, first, m, q) {
                            Ok(ok) => {
                                micro_ok += usize::from(ok);
                                println!(
                                    "  microcode: {} plan(s), first method {} verified: {ok}",
                                    plans.len(),
                                    first.method.0
                                )
                            }
                            Err(e) => {
                                println!("  microcode: method {} refused: {e}", first.method.0)
                            }
                        }
                    }
                }
            }
        }
    }
    println!(
        "model {model}: marker {marker_ok}/{n}, microcode {micro_ok}/{n}",
        n = asks.len()
    );
}
