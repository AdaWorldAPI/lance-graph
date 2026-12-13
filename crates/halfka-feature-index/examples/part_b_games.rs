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

use common::{Arms, BUDGET, load_net};
use halfka_feature_index::rank::Table;
use lance_graph_contract::temporal_pov::TemporalPov;
use shakmaty::san::San;
use shakmaty::{Chess, Move, Position};
use std::collections::HashSet;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};

/// `EpistemicMode::Strict` (rungs 0..=4): only contemporary versions.
const STRICT_RUNG: u8 = 0;

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// One game as a version stream: `positions[v]` is the board after `v` plies,
/// `played[v]` the move from version `v` to `v + 1`.
struct Stream {
    positions: Vec<Chess>,
    played: Vec<Move>,
}

impl Stream {
    fn new(played: Vec<Move>) -> Stream {
        let mut pos = Chess::default();
        let mut positions = vec![pos.clone()];
        for &m in &played {
            pos = pos.play(m).expect("validated at parse time");
            positions.push(pos.clone());
        }
        Stream { positions, played }
    }

    /// The board at version `u`, if `pov` admits it.
    fn view(&self, pov: &TemporalPov, u: usize) -> Option<&Chess> {
        pov.admits(u as u64).then(|| &self.positions[u])
    }
}

#[derive(Default)]
struct Gate {
    future_refused: u64,
    future_admitted: u64,
}

#[derive(Default)]
struct Census {
    games: usize,
    duplicates: usize,
    variations: usize,
    custom_start: usize,
    unrated: usize,
    unparsed: usize,
    too_short: usize,
}

fn pgn_files(root: &Path) -> Vec<PathBuf> {
    if root.is_file() {
        return vec![root.to_path_buf()];
    }
    let mut files: Vec<PathBuf> = std::fs::read_dir(root)
        .unwrap_or_else(|_| panic!("cannot read {}", root.display()))
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("pgn")))
        .collect();
    files.sort();
    files
}

fn header<'a>(lines: &[&'a str], key: &str) -> Option<&'a str> {
    lines.iter().find_map(|l| {
        let rest = l.strip_prefix('[')?.strip_prefix(key)?.strip_prefix(' ')?;
        Some(rest.trim().trim_end_matches(']').trim().trim_matches('"'))
    })
}

/// Remove `{...}` and `;` comments.
fn strip_comments(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut depth = 0usize;
    for line in text.lines() {
        for c in line.chars() {
            match c {
                '{' => depth += 1,
                '}' => depth = depth.saturating_sub(1),
                // A `;` comment runs to the end of the line, but only outside braces.
                ';' if depth == 0 => break,
                _ if depth == 0 => out.push(c),
                _ => {}
            }
        }
        out.push(' ');
    }
    out
}

/// Parse one game's movetext into moves. `None` if a move fails to parse.
fn parse_moves(movetext: &str) -> Option<Vec<Move>> {
    let mut pos = Chess::default();
    let mut out = Vec::new();
    for raw in movetext.split_whitespace() {
        if matches!(raw, "1-0" | "0-1" | "1/2-1/2" | "*") || raw.starts_with('$') {
            continue;
        }
        // A move number ("12." / "12..." / "12.e4") ends at its last dot.
        let tok = match raw.rfind('.') {
            Some(i) if raw[..i].chars().all(|c| c.is_ascii_digit() || c == '.') => &raw[i + 1..],
            _ => raw,
        };
        let tok = tok.trim_end_matches(['+', '#', '!', '?']);
        if tok.is_empty() {
            continue;
        }
        // Some archives write castling with zeros.
        let tok = match tok {
            "0-0" => "O-O",
            "0-0-0" => "O-O-O",
            t => t,
        };
        let m = San::from_ascii(tok.as_bytes()).ok()?.to_move(&pos).ok()?;
        pos = pos.play(m).ok()?;
        out.push(m);
    }
    Some(out)
}

fn load_games(
    root: &Path,
    min_elo: Option<u32>,
    min_plies: usize,
    census: &mut Census,
) -> Vec<Vec<Move>> {
    let mut seen = HashSet::new();
    let mut games = Vec::new();
    for file in pgn_files(root) {
        let bytes =
            std::fs::read(&file).unwrap_or_else(|_| panic!("cannot read {}", file.display()));
        let text = String::from_utf8_lossy(&bytes);
        for chunk in text.split("\n[Event ").filter(|c| !c.trim().is_empty()) {
            census.games += 1;
            // The first line is the rest of the `[Event ...]` header.
            let mut head = Vec::new();
            let mut body = Vec::new();
            for (i, line) in chunk.lines().enumerate() {
                if i == 0 || line.starts_with('[') {
                    head.push(line);
                } else {
                    body.push(line);
                }
            }
            if header(&head, "SetUp") == Some("1") || header(&head, "FEN").is_some() {
                census.custom_start += 1;
                continue;
            }
            if let Some(min) = min_elo {
                let elo = |k| header(&head, k).and_then(|v| v.parse::<u32>().ok());
                match (elo("WhiteElo"), elo("BlackElo")) {
                    (Some(w), Some(b)) if w >= min && b >= min => {}
                    _ => {
                        census.unrated += 1;
                        continue;
                    }
                }
            }
            let movetext = strip_comments(&body.join("\n"));
            if movetext.contains('(') {
                census.variations += 1;
                continue;
            }
            let Some(moves) = parse_moves(&movetext) else {
                census.unparsed += 1;
                continue;
            };
            if moves.len() < min_plies {
                census.too_short += 1;
                continue;
            }
            let mut h = DefaultHasher::new();
            for m in &moves {
                m.to_string().hash(&mut h);
            }
            if !seen.insert(h.finish()) {
                census.duplicates += 1;
                continue;
            }
            games.push(moves);
        }
    }
    games
}

/// Ratio estimate `Σa / Σn` with a 95% half-width clustered by game.
/// Ratio estimate and its 95% half-width, clustered by game. Games with no
/// graded position are left out. `None` when no game contributes; the
/// half-width is `None` when only one does (the variance needs two).
fn clustered(per_game: &[(f64, f64)]) -> Option<(f64, Option<f64>)> {
    let games: Vec<(f64, f64)> = per_game.iter().copied().filter(|g| g.1 > 0.0).collect();
    let n: f64 = games.iter().map(|g| g.1).sum();
    if games.is_empty() {
        return None;
    }
    let a: f64 = games.iter().map(|g| g.0).sum();
    let p = a / n;
    if games.len() < 2 {
        return Some((p, None));
    }
    let g = games.len() as f64;
    let ss: f64 = games.iter().map(|(a, n)| (a - p * n).powi(2)).sum();
    let se = (g / (g - 1.0) * ss).sqrt() / n;
    Some((p, Some(1.96 * se)))
}

/// `±` half-width, or a note that one game cannot give an interval.
fn interval(hw: Option<f64>) -> String {
    hw.map_or_else(
        || "(one game: no interval)".to_string(),
        |h| format!("± {h:.3}"),
    )
}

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

#[cfg(test)]
mod tests {
    use super::*;

    fn stream(san: &str) -> Stream {
        Stream::new(parse_moves(san).expect("parses"))
    }

    #[test]
    fn the_ranker_cannot_read_the_move_it_is_graded_on() {
        let s = stream("1. e4 e5 2. Nf3 Nc6 3. Bb5 a6");
        for v in 0..s.played.len() {
            let pov = TemporalPov::at(v as u64, STRICT_RUNG);
            assert!(s.view(&pov, v).is_some(), "the present at {v}");
            assert!(s.view(&pov, v + 1).is_none(), "the future at {v}");
        }
    }

    #[test]
    fn the_point_of_view_still_admits_the_past() {
        // The guard must not refuse everything: a reader at ply 4 can read 0..=4.
        let s = stream("1. e4 e5 2. Nf3 Nc6 3. Bb5 a6");
        let pov = TemporalPov::at(4, STRICT_RUNG);
        assert_eq!((0..=6).filter(|&u| s.view(&pov, u).is_some()).count(), 5);
    }

    #[test]
    fn movetext_with_comments_numbers_and_glyphs_parses() {
        let text =
            strip_comments("1. e4 {best by test} e5 2.Nf3 Nc6!? 3. Bb5 a6 ; Ruy\n4. Ba4 1-0");
        let moves = parse_moves(&text).expect("parses");
        assert_eq!(moves.len(), 7);
    }

    #[test]
    fn a_semicolon_inside_a_brace_comment_does_not_end_the_game() {
        let text = strip_comments("1. e4 {note; still comment} e5 2. Nf3 Nc6");
        assert_eq!(parse_moves(&text).map(|m| m.len()), Some(4));
        // and a real `;` comment still runs to the end of its line
        let text = strip_comments("1. e4 e5 ; 2. Nf3\n2. Nc3");
        assert_eq!(parse_moves(&text).map(|m| m.len()), Some(3));
    }

    #[test]
    fn castling_written_with_zeros_is_castling() {
        let moves = parse_moves("1. e4 e5 2. Nf3 Nc6 3. Bc4 Bc5 4. 0-0 1-0").expect("parses");
        assert_eq!(moves.len(), 7);
        assert!(moves[6].is_castle());
    }

    #[test]
    fn an_illegal_move_fails_the_whole_game() {
        assert!(parse_moves("1. e4 e5 2. Ke3").is_none());
    }

    #[test]
    fn clustered_interval_shrinks_with_more_games() {
        let few: Vec<(f64, f64)> = (0..10).map(|i| ((i % 2) as f64, 1.0)).collect();
        let many: Vec<(f64, f64)> = (0..1000).map(|i| ((i % 2) as f64, 1.0)).collect();
        let (p1, h1) = clustered(&few).unwrap();
        let (p2, h2) = clustered(&many).unwrap();
        let (h1, h2) = (h1.unwrap(), h2.unwrap());
        assert!((p1 - 0.5).abs() < 1e-9 && (p2 - 0.5).abs() < 1e-9);
        assert!(h2 < h1 / 5.0, "{h1} vs {h2}");
    }

    #[test]
    fn fewer_than_two_games_give_no_interval_and_no_nan() {
        assert_eq!(clustered(&[]), None);
        assert_eq!(
            clustered(&[(0.0, 0.0), (0.0, 0.0)]),
            None,
            "games with no graded position"
        );
        assert_eq!(clustered(&[(1.0, 2.0)]), Some((0.5, None)));
        assert_eq!(clustered(&[(1.0, 2.0), (0.0, 0.0)]), Some((0.5, None)));
        let (_, hw) = clustered(&[(1.0, 2.0), (2.0, 2.0)]).unwrap();
        assert!(hw.is_some_and(f64::is_finite));
    }
}
