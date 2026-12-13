//! EAW-8 Part B: does the accumulator-driven ranking put a teacher's best move
//! among the first thoughts more often than simpler orderings, at the same
//! thought budget?
//!
//! The arms are in `common`. Every arm's ranking is fixed before the teacher
//! searches. The teacher is the reference's fixed-depth search; its best move
//! is the target. That teacher uses the same net as the `nnue` arm, which
//! favours it; `part_b_games` grades against the moves players chose instead.
//!
//! Positions: Stockfish's default bench list, read from the sibling
//! `Stockfish/src/benchmark.cpp` (Chess960 entries skipped). Net from
//! `STOCKFISH_NET` or the sibling `networks` checkout. Depth from
//! `TEACHER_DEPTH` (default 6).
//!
//!   cargo run --release --manifest-path crates/halfka-feature-index/Cargo.toml --example part_b

mod common;

use common::{Arms, BUDGET, load_net, sibling};
use halfka_feature_index::rank::Table;
use shakmaty::fen::Fen;
use shakmaty::{CastlingMode, Chess};
use stockfish_rs::search::search;

fn bench_fens() -> Vec<String> {
    let path = sibling("Stockfish/src/benchmark.cpp");
    let src = std::fs::read_to_string(&path).unwrap_or_else(|_| panic!("no bench list at {path}"));
    let start = src.find("Defaults = {").expect("Defaults list");
    let end = start + src[start..].find("};").expect("end of Defaults");
    let mut chess960 = false;
    let mut out = Vec::new();
    for item in src[start..end].split('"').skip(1).step_by(2) {
        if item.starts_with("setoption name UCI_Chess960 value") {
            chess960 = item.ends_with("true");
        } else if !chess960 && item.split('/').count() == 8 {
            out.push(item.to_string());
        }
    }
    out
}

fn main() {
    let net = load_net();
    let depth: u32 = std::env::var("TEACHER_DEPTH")
        .ok()
        .and_then(|d| d.parse().ok())
        .unwrap_or(6);
    let table = Table {
        bias: &net.ft.biases,
        weights: &net.ft.weights,
    };

    let mut arms = Arms::default();
    for fen in bench_fens() {
        let pos: Chess = match fen
            .parse::<Fen>()
            .ok()
            .and_then(|f| f.into_position(CastlingMode::Standard).ok())
        {
            Some(p) => p,
            None => continue,
        };
        let salt = arms.positions as u64;
        arms.measure(&net, &table, &pos, salt, |moves| {
            let teacher = search(&net, &pos, depth)
                .best_move
                .expect("a legal move exists");
            moves
                .iter()
                .position(|m| *m == teacher)
                .expect("teacher move is legal")
        });
    }

    println!(
        "teacher: fixed-depth search, depth {depth}; positions: {}; budget: {BUDGET} thoughts",
        arms.positions
    );
    arms.print();
}
