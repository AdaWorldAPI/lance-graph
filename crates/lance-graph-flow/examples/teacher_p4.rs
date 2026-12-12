//! LG-COG-001 P4, live: the teacher's microcode plans (tool use) become
//! resident thoughts, W1..=63 over W0. Each is replayed over the borrowed bag
//! (`borrow_all`, the #2160 read), checked by the lab's oracle for the
//! question asked, and discarded. Nothing lands. Needs `ANTHROPIC_API_KEY` or
//! `CLAUDE_API_KEY` (the first wins when both are set); one call per question.
//!
//! cargo run --manifest-path crates/lance-graph-flow/Cargo.toml \
//!     --features rig --example teacher_p4 [model]

use foundry_parity_lab::bind::{World, CLASS};
use foundry_parity_lab::fixture::{self as fx, STORES};
use foundry_parity_lab::method::{method_id, PreparedMethod, QS};
use foundry_parity_lab::oracle::{Cook, Oracle};
use foundry_parity_lab::source::{Network, Order};
use lance_graph_dt64::MethodId;
use lance_graph_flow::overlay::Overlay;
use lance_graph_flow::{method_question, teacher, Microcode};
use lance_graph_thought_git::slots::Eviction;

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
    let mut overlay = Overlay::new(Eviction::Fifo);
    for (m, q) in [(2usize, 3i32), (0, 1)] {
        let ask = format!(
            "Which stores can make {q} of item {m}? List every method you consider plausible, \
             best first."
        );
        let turn =
            match teacher::ask_microcode(&model, &method_question(&ask, CLASS, &catalog)).await {
                Ok(t) => t,
                Err(e) => {
                    println!("{ask} call failed: {e}");
                    continue;
                }
            };
        println!(
            "{ask}\n  cold prose {} bytes, not read",
            turn.cold.prose.len()
        );
        let plans = match turn.microcode {
            Ok(Microcode::Plans(p)) => p,
            other => {
                println!("  no plans: {other:?}");
                continue;
            }
        };
        let mut thoughts = Vec::new();
        for (i, c) in plans.iter().enumerate() {
            match world.store.method_ref(c.class, c.method) {
                Ok(r) => match overlay.place(i as u32, None, r) {
                    Ok((rec, pressure)) => {
                        println!(
                            "  plan {i}: method {} -> thought W{} (pressure {pressure:?})",
                            c.method.0,
                            rec.slot.lane().index()
                        );
                        thoughts.push(rec);
                    }
                    Err(e) => println!("  plan {i}: not placed {e:?}"),
                },
                Err(e) => println!("  plan {i}: refused by the store {e:?}"),
            }
        }
        for rec in &thoughts {
            let got = overlay.replay(rec, |r| {
                PreparedMethod::prepare(&world, &net, r, true)
                    .and_then(|p| p.run())
                    .map(|run| run.stores)
            });
            match got {
                Ok(Ok(stores)) => println!(
                    "  W{}: replayed, answers the question: {}",
                    rec.slot.lane().index(),
                    stores == oracle_set(m, q)
                ),
                Ok(Err(e)) => {
                    println!("  W{}: refused at execution {e:?}", rec.slot.lane().index())
                }
                Err(stale) => println!("  stale thought {stale:?}"),
            }
            overlay.discard(rec).expect("discarded once");
        }
        println!("  live thoughts after discard: {}", overlay.live());
    }
}
