//! EAW-8 Part B against the moves players actually chose.
//!
//! `part_b` grades the arms against a fixed-depth search that uses the same net
//! as the `nnue` arm, so its numbers favour that arm. Here the target is the
//! move played in the game, which no arm has access to.
//!
//! ## No hindsight
//!
//! Each game is a version stream in the `temporal.rs` sense: version `v` is the
//! position after `v` plies. The ranker at ply `v` reads the board only through
//! `TemporalPov::at(v, STRICT_RUNG)`, which admits versions `0..=v`, so the
//! played move (the transition to `v + 1`), every later position and the
//! game's result are outside what it can read. The grader reads the played
//! move after every arm's ranking is fixed (`Arms::measure` calls it last).
//! The run counts every ranker read of `v + 1` that the point of view refused
//! and every one it admitted; the second number must be zero.
//!
//! ## Data (never committed)
//!
//! `PART_B_PGN` names one PGN file or a directory of `*.pgn` files, for example
//! the pgnmentor.com player archive or a lichess database month. Games are
//! de-duplicated by their move sequence, so a game present in two players'
//! files counts once. Games with variations or a custom start position are
//! skipped.
//!
//! Knobs (all printed): `PART_B_GAMES` games sampled evenly from the kept set
//! (default 2000), plies `PART_B_MIN_PLY..=PART_B_MAX_PLY` every
//! `PART_B_STRIDE` plies (defaults 8, 80, 4), `PART_B_MIN_ELO` (both players,
//! games without ratings dropped; default off).
//!
//! Positions within a game are correlated, so the intervals are clustered by
//! game.
//!
//!   PART_B_PGN=/path/to/pgns cargo run --release --example part_b_games

mod common;

use common::pgn::{Census, Gate, STRICT_RUNG, Stream, clustered, env_usize, interval, load_games};
use common::{Arms, BUDGET, load_net};
use halfka_feature_index::rank::Table;
use lance_graph_contract::temporal_pov::TemporalPov;
use std::path::Path;

fn main() {
    let Ok(root) = std::env::var("PART_B_PGN") else {
        println!("part_b_games: set PART_B_PGN to a PGN file or directory — skipping.");
        return;
    };
    let want_games = env_usize("PART_B_GAMES", 2000);
    let min_ply = env_usize("PART_B_MIN_PLY", 8);
    let max_ply = env_usize("PART_B_MAX_PLY", 80);
    let stride = env_usize("PART_B_STRIDE", 4).max(1);
    let min_elo = std::env::var("PART_B_MIN_ELO")
        .ok()
        .and_then(|v| v.parse().ok());

    let mut census = Census::default();
    let games = load_games(Path::new(&root), min_elo, min_ply + 1, &mut census);
    assert!(!games.is_empty(), "no usable games under {root}");
    let take = want_games.min(games.len());

    let net = load_net();
    let table = Table {
        bias: &net.ft.biases,
        weights: &net.ft.weights,
    };

    let mut total = Arms::default();
    let mut per_game = Vec::with_capacity(take);
    let mut gate = Gate::default();
    for j in 0..take {
        let stream = Stream::new(games[j * games.len() / take].clone());
        let mut arms = Arms::default();
        let last = max_ply.min(stream.played.len() - 1);
        for v in (min_ply..=last).step_by(stride) {
            let pov = TemporalPov::at(v as u64, STRICT_RUNG);
            match stream.view(&pov, v + 1) {
                None => gate.future_refused += 1,
                Some(_) => gate.future_admitted += 1,
            }
            let pos = stream.view(&pov, v).expect("the present is admitted");
            let played = stream.played[v];
            let salt = (j as u64) << 16 | v as u64;
            arms.measure(&net, &table, pos, salt, |moves| {
                moves
                    .iter()
                    .position(|m| *m == played)
                    .expect("played move is legal")
            });
        }
        if arms.positions > 0 {
            total.absorb(&arms);
            per_game.push(arms);
        }
    }

    println!("source: {root}");
    println!(
        "games scanned {}, kept {} (duplicates {}, variations {}, custom start {}, unrated/below Elo {}, unparsed {}, too short {})",
        census.games,
        games.len(),
        census.duplicates,
        census.variations,
        census.custom_start,
        census.unrated,
        census.unparsed,
        census.too_short
    );
    println!(
        "teacher: the move played; games sampled {}, positions {}, plies {min_ply}..={max_ply} every {stride}, min Elo {:?}; budget: {BUDGET} thoughts",
        per_game.len(),
        total.positions,
        min_elo
    );
    println!(
        "no-hindsight gate: future reads refused {}, admitted {}",
        gate.future_refused, gate.future_admitted
    );
    assert_eq!(
        gate.future_admitted, 0,
        "the ranker could read a future ply"
    );
    // With no graded position every tally divides by zero; the reports
    // below say so instead.
    if total.positions > 0 {
        total.print();
    }

    let recall1 = |arm: usize| -> Vec<(f64, f64)> {
        per_game
            .iter()
            .map(|g| (g.arms[arm].hits[0], g.arms[arm].runs))
            .collect()
    };
    for (i, name) in common::NAMES.iter().enumerate() {
        if let Some((p, hw)) = clustered(&recall1(i)) {
            println!("recall@1 {name:<11} {p:.3} {}", interval(hw));
        }
    }
    let diff: Vec<(f64, f64)> = per_game
        .iter()
        .map(|g| (g.arms[0].hits[0] - g.arms[1].hits[0], g.arms[0].runs))
        .collect();
    match clustered(&diff) {
        Some((d, hw)) => println!(
            "recall@1 nnue − mvv-lva {d:+.3} {} (95%, clustered by game)",
            interval(hw)
        ),
        None => println!("no graded position: nothing to report"),
    }
}
