//! EAW-8 Part C: what verification does a ranking save at matched quality?
//!
//! Part B measured whether an arm puts the played move near the top. Part C
//! asks the economic question: an arm admits its best `W` candidates, a
//! verifier scores only those, and the decision is the best verified one.
//! How much verification does each arm need to reach a decision quality, and
//! what does it cost once the arm's own ranking and branching are counted?
//!
//! ## The verifier and the shared oracle
//!
//! `v(m) = −search(child, d).score`, the exact value of candidate `m` from the
//! mover's view at `d` plies below the candidate (stockfish-rs `search`, full
//! root window). Every candidate of a sampled position is verified **once**,
//! and every arm and every `W` read that one result. That shared oracle makes
//! the experiment affordable; it is not any arm's deployment cost, and its own
//! cost is reported separately.
//!
//! A search that exceeds `PART_C_NODE_CAP` nodes is **unresolved**: it is not
//! an exact value, its result is discarded, and it is charged at the cap. A
//! position with an unresolved candidate has no full-width reference, so the
//! full-width metrics use complete positions only; the played-move metric is
//! reported over all positions with bounds for undetermined decisions.
//!
//! ## Arms
//!
//! `nnue` (the harness scorer of Part B), `nnue-plain` (`evaluate` per child,
//! checked equal to `nnue` on every candidate), `mvv-lva`, `see` (static
//! exchange evaluation, the tactical score), `influence` (the change in the
//! square-control balance, the positional score), `see+infl` (exchange first,
//! influence breaking ties), `generation`,
//! 16-seed `random`, and exact `chance` for a uniformly random `W`-subset.
//! Certification is UNBOUND: no source certifies a chess move today.
//!
//! Ties: an arm picks the best verified value among its admitted candidates,
//! breaking ties by its own rank; chance and random break ties uniformly.
//! Agreement is reported both as the exact move and as value equivalence
//! (same verified value), so an equally good move is not a miss. Mate scores
//! are counted in their own categories, never folded into numeric regret.
//!
//! ## Cost of one decision for an arm at `W`
//!
//! `ranking` (the arm's own scoring of every legal move, plus its sort) +
//! `branch` (`W` thought slots branched and their beliefs set) + the measured
//! verification time of the admitted candidates + `decision` (the argmax).
//! Times are wall clock on one thread, in µs.
//!
//! ## Data (never committed)
//!
//! `PART_C_PGN`, `PART_C_MIN_ELO`, `PART_C_DEPTH` (1), `PART_C_POSITIONS`
//! (1000), `PART_C_NODE_CAP` (200000), `PART_C_WALL_SECS` (1500). Games are
//! read as in `part_b_games` (2000 sampled evenly, plies 8..=80 every 4); the
//! positions are then taken evenly from that list.
//!
//!   PART_C_PGN=/path/to/pgns cargo run --release --example part_c

mod common;

use common::heuristic::{influence_gain, see};
use common::pgn::{Census, STRICT_RUNG, Stream, clustered, env_usize, interval, load_games};
use common::{RANDOM_SEEDS, load_net, mvv_lva, mvv_step, nnue_score, pieces, splitmix};
use halfka_feature_index::accumulate::refresh;
use halfka_feature_index::rank::{
    EVAL_PER_FREQUENCY_STEP, Parent, Ranked, Table, eval_belief, rank_and_branch,
};
use halfka_feature_index::{BLACK, WHITE};
use lance_graph_contract::temporal_pov::TemporalPov;
use lance_graph_thought_git::slots::{Eviction, LIVE_SLOTS, SlotPool};
use shakmaty::{Chess, Move, Position};
use std::path::Path;
use std::time::Instant;
use stockfish_rs::eval::network_eval::evaluate;
use stockfish_rs::net::loader::Network;
use stockfish_rs::search::{MATE_THRESHOLD, search};

/// The W grid. The last entry, `FULL`, admits every legal move: the
/// full-width reference, which differs from W=63 only on positions with more
/// than 63 legal moves.
const WS: [usize; 8] = [1, 2, 4, 8, 16, 32, 63, FULL];
const FULL: usize = usize::MAX;

/// How a W prints: `all` for the full-width reference.
fn wlabel(w: usize) -> String {
    if w == FULL {
        "all".to_string()
    } else {
        w.to_string()
    }
}
/// Arms with their own ordering, in report order. `random` is averaged over
/// [`RANDOM_SEEDS`] orderings.
const ARMS: [&str; 8] = [
    "nnue",
    "nnue-plain",
    "mvv-lva",
    "see",
    "influence",
    "see+infl",
    "generation",
    "random",
];
/// Index of the averaged `random` arm, always last.
const RANDOM: usize = ARMS.len() - 1;

fn micros(t: Instant) -> f64 {
    t.elapsed().as_nanos() as f64 / 1000.0
}

/// One candidate's verification.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Verdict {
    Exact(i32),
    Unresolved,
}

/// Everything recorded for one sampled position. The played move is read only
/// after every ordering is fixed.
struct Record {
    game: usize,
    played: usize,
    verdicts: Vec<Verdict>,
    /// Per-candidate verification cost charged to an arm: an unresolved
    /// search is charged at the node cap.
    verify_us: Vec<f64>,
    verify_nodes: Vec<u64>,
    /// What each search actually cost, cap or not: the shared oracle's
    /// construction cost.
    oracle_us: Vec<f64>,
    oracle_nodes: Vec<u64>,
    /// `orders[a]` best first; `random` holds one per seed.
    orders: Vec<Vec<usize>>,
    random: Vec<Vec<usize>>,
    rank_us: [f64; ARMS.len()],
    branch_us: [f64; WS.len()],
    parity_mismatch: usize,
    /// Candidates whose `rank_and_branch` position differs from `belief_order`.
    order_mismatch: usize,
}

fn order_of(ranked: &[Ranked<usize>]) -> Vec<usize> {
    ranked.iter().map(|r| r.label).collect()
}

/// Scores, ranks and verifies every legal move of `pos`. `None` for a position
/// with fewer than two legal moves.
#[allow(clippy::too_many_arguments)]
fn record(
    net: &Network,
    table: &Table<'_>,
    pos: &Chess,
    depth: u32,
    cap: u64,
    salt: u64,
    game: usize,
    played: Move,
) -> Option<Record> {
    let moves: Vec<Move> = pos.legal_moves().into_iter().collect();
    let n = moves.len();
    if n < 2 {
        return None;
    }
    let afters: Vec<Chess> = moves
        .iter()
        .map(|m| pos.clone().play(*m).unwrap())
        .collect();
    // The nnue arm's preparation: piece lists and the parent refresh. Charged
    // to its ranking cost below.
    let t = Instant::now();
    let candidates: Vec<(usize, Vec<(u8, u8)>)> = afters
        .iter()
        .enumerate()
        .map(|(i, a)| (i, pieces(a)))
        .collect();
    let root = pieces(pos);
    let mut accs = [vec![0i16; table.bias.len()], vec![0i16; table.bias.len()]];
    for persp in [WHITE, BLACK] {
        refresh(
            &mut accs[persp as usize],
            table.bias,
            table.weights,
            &root,
            persp,
        )
        .unwrap();
    }
    let parent = Parent {
        pieces: &root,
        acc: [&accs[0], &accs[1]],
    };
    let prep_us = micros(t);
    let rank = |scorer: &mut dyn FnMut(usize, [&[i16]; 2]) -> i32| {
        let mut pool = SlotPool::new(Eviction::Fifo);
        rank_and_branch(
            &mut pool,
            None,
            table,
            &parent,
            &candidates,
            0,
            |&i, _, acc| scorer(i, acc),
        )
        .unwrap()
    };
    let mut rank_us = [0.0; ARMS.len()];

    // nnue: the Part B path (accumulator update per candidate, two reference
    // refreshes for the threat sums, layer stack), ranked in resolver order.
    let mut harness = vec![0i32; n];
    let t = Instant::now();
    let nnue = order_of(&rank(&mut |i, acc| {
        let s = nnue_score(net, &afters[i], acc);
        harness[i] = s;
        s
    }));
    rank_us[0] = prep_us + micros(t);

    // nnue-plain: `evaluate` per child (one full refresh), the same belief
    // order without the halfka accumulators.
    let t = Instant::now();
    let plain: Vec<i32> = afters.iter().map(|a| -evaluate(net, a)).collect();
    let plain_order = belief_order(&plain);
    rank_us[1] = micros(t);
    let parity_mismatch = harness.iter().zip(&plain).filter(|(a, b)| a != b).count();
    let order_mismatch = belief_order(&harness)
        .iter()
        .zip(&nnue)
        .filter(|(a, b)| a != b)
        .count();

    let t = Instant::now();
    let raw: Vec<i32> = moves.iter().map(mvv_lva).collect();
    let mvv_scores: Vec<i32> = (0..n).map(|i| mvv_step(&raw, i)).collect();
    let mvv = belief_order(&mvv_scores);
    rank_us[2] = micros(t);

    // see: static exchange evaluation, the tactical score.
    let t = Instant::now();
    let see_raw: Vec<i32> = moves.iter().map(|m| see(pos, m)).collect();
    let see_order = belief_order(&(0..n).map(|i| mvv_step(&see_raw, i)).collect::<Vec<_>>());
    rank_us[3] = micros(t);

    // influence: change in the square-control balance, the positional score.
    let t = Instant::now();
    let infl_raw: Vec<i32> = afters.iter().map(|a| influence_gain(pos, a)).collect();
    let infl_order = belief_order(&(0..n).map(|i| mvv_step(&infl_raw, i)).collect::<Vec<_>>());
    rank_us[4] = micros(t);

    // see+infl: exchange first, influence breaks ties (both computed again,
    // so the arm pays for both).
    let t = Instant::now();
    let combo_raw: Vec<i32> = moves
        .iter()
        .zip(&afters)
        .map(|(m, a)| see(pos, m) * 1000 + influence_gain(pos, a).clamp(-499, 499))
        .collect();
    let combo_order = belief_order(&(0..n).map(|i| mvv_step(&combo_raw, i)).collect::<Vec<_>>());
    rank_us[5] = micros(t);

    let t = Instant::now();
    let generation: Vec<usize> = (0..n).collect();
    rank_us[6] = micros(t);

    let t = Instant::now();
    let random: Vec<Vec<usize>> = (0..RANDOM_SEEDS)
        .map(|seed| {
            let s = splitmix(seed ^ salt << 32);
            let scores: Vec<i32> = (0..n)
                .map(|i| ((splitmix(s ^ i as u64) % 256) as i32 - 128) * EVAL_PER_FREQUENCY_STEP)
                .collect();
            belief_order(&scores)
        })
        .collect();
    rank_us[RANDOM] = micros(t) / RANDOM_SEEDS as f64;

    // Branch work alone: W slots branched from main, each holding a belief.
    let mut branch_us = [0.0; WS.len()];
    for (k, &w) in WS.iter().enumerate() {
        // The pool holds at most LIVE_SLOTS lanes; the full-width row is
        // charged the branch cost of the widest pool.
        let w = w.min(n).min(LIVE_SLOTS);
        let t = Instant::now();
        let mut pool = SlotPool::new(Eviction::Fifo);
        for &i in &nnue[..w] {
            let (slot, _) = pool.branch(i as u32, None).unwrap();
            pool.set_edge(slot, eval_belief(harness[i])).unwrap();
        }
        branch_us[k] = micros(t);
        std::hint::black_box(&pool);
    }

    // The shared oracle: every candidate verified once.
    let mut verdicts = Vec::with_capacity(n);
    let mut verify_us = Vec::with_capacity(n);
    let mut verify_nodes = Vec::with_capacity(n);
    let mut oracle_us = Vec::with_capacity(n);
    let mut oracle_nodes = Vec::with_capacity(n);
    for a in &afters {
        let t = Instant::now();
        let r = search(net, a, depth);
        let us = micros(t);
        oracle_us.push(us);
        oracle_nodes.push(r.nodes);
        if r.nodes > cap {
            verdicts.push(Verdict::Unresolved);
            verify_us.push(us * cap as f64 / r.nodes as f64);
            verify_nodes.push(cap);
        } else {
            verdicts.push(Verdict::Exact(-r.score));
            verify_us.push(us);
            verify_nodes.push(r.nodes);
        }
    }

    let played = moves
        .iter()
        .position(|m| *m == played)
        .expect("played move is legal");
    Some(Record {
        game,
        played,
        verdicts,
        verify_us,
        verify_nodes,
        oracle_us,
        oracle_nodes,
        orders: vec![
            nnue,
            plain_order,
            mvv,
            see_order,
            infl_order,
            combo_order,
            generation,
        ],
        random,
        rank_us,
        branch_us,
        parity_mismatch,
        order_mismatch,
    })
}

/// Best first in the resolver's order for these scores' beliefs, ties by index
/// (the order `rank_and_branch` produces).
fn belief_order(scores: &[i32]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..scores.len()).collect();
    idx.sort_by_key(|&i| {
        (
            std::cmp::Reverse(lance_graph_thought_git::resolve::expectation_key(
                eval_belief(scores[i]),
            )),
            i,
        )
    });
    idx
}

fn is_win(v: i32) -> bool {
    v >= MATE_THRESHOLD
}
fn is_loss(v: i32) -> bool {
    v <= -MATE_THRESHOLD
}

/// What one decision scored.
#[derive(Default, Clone, Copy)]
struct Outcome {
    exact_played: f64,
    value_played: f64,
    exact_full: f64,
    value_full: f64,
    /// Numeric regret and whether it was defined (no mate on either side).
    regret: f64,
    regret_n: f64,
    mate_missed: f64,
    mate_slower: f64,
    walked_into_mate: f64,
    all_lose: f64,
}

/// The decision of an arm admitting `order[..w]`, on a complete position.
fn decide(r: &Record, order: &[usize], w: usize) -> usize {
    let v = |i: usize| match r.verdicts[i] {
        Verdict::Exact(x) => x,
        Verdict::Unresolved => unreachable!("complete position"),
    };
    let mut best = order[0];
    for &i in &order[1..w] {
        if v(i) > v(best) {
            best = i;
        }
    }
    best
}

fn values(r: &Record) -> Option<Vec<i32>> {
    r.verdicts
        .iter()
        .map(|v| match v {
            Verdict::Exact(x) => Some(*x),
            Verdict::Unresolved => None,
        })
        .collect()
}

fn outcome(vals: &[i32], played: usize, chosen: usize) -> Outcome {
    let vmax = *vals.iter().max().unwrap();
    let full = vals.iter().position(|&x| x == vmax).unwrap();
    let vc = vals[chosen];
    let mut o = Outcome {
        exact_played: f64::from(u8::from(chosen == played)),
        value_played: f64::from(u8::from(vc == vals[played])),
        exact_full: f64::from(u8::from(chosen == full)),
        value_full: f64::from(u8::from(vc == vmax)),
        ..Outcome::default()
    };
    if is_loss(vmax) {
        o.all_lose = 1.0;
    } else if is_win(vmax) {
        if !is_win(vc) {
            o.mate_missed = 1.0;
        } else if vc < vmax {
            o.mate_slower = 1.0;
        }
    } else if is_loss(vc) {
        o.walked_into_mate = 1.0;
    } else if !is_win(vc) {
        o.regret = f64::from(vmax - vc);
        o.regret_n = 1.0;
    }
    o
}

fn binom(n: usize, k: usize) -> f64 {
    if k > n {
        return 0.0;
    }
    let k = k.min(n - k);
    (0..k).fold(1.0, |acc, i| acc * (n - i) as f64 / (i + 1) as f64)
}

/// `P(the chosen move is j)` for every j, for a uniform `w`-subset with the
/// best value chosen and ties broken uniformly.
fn chance_dist(vals: &[i32], w: usize) -> Vec<f64> {
    let n = vals.len();
    let total = binom(n, w);
    vals.iter()
        .map(|&v| {
            let higher = vals.iter().filter(|&&x| x > v).count();
            let equal = vals.iter().filter(|&&x| x == v).count();
            let lower = n - higher - equal;
            (0..equal)
                .map(|t| {
                    binom(equal - 1, t) * binom(lower, (w - 1).wrapping_sub(t)) / (t + 1) as f64
                })
                .sum::<f64>()
                / total
        })
        .collect()
}

/// `P(the chosen move is `target`)` for a uniform `w`-subset, the best value
/// chosen and ties broken uniformly.
fn chance_exact(vals: &[i32], target: usize, w: usize) -> f64 {
    let n = vals.len();
    let vt = vals[target];
    let b = vals.iter().filter(|&&x| x > vt).count();
    let e = vals.iter().filter(|&&x| x == vt).count() - 1;
    let r = n - 1 - b - e;
    (0..=e.min(w - 1))
        .map(|t| binom(e, t) * binom(r, w - 1 - t) / (t + 1) as f64)
        .sum::<f64>()
        / binom(n, w)
}

/// `P(the chosen value equals vals[target])` for a uniform `w`-subset.
fn chance_value(vals: &[i32], target: usize, w: usize) -> f64 {
    let n = vals.len();
    let vt = vals[target];
    let b = vals.iter().filter(|&&x| x > vt).count();
    let at = vals.iter().filter(|&&x| x == vt).count();
    (binom(n - b, w) - binom(n - b - at, w)) / binom(n, w)
}

/// Expected numeric regret of a uniform `w`-subset; `None` with a mate value.
fn chance_regret(vals: &[i32], w: usize) -> Option<f64> {
    if vals.iter().any(|&x| is_win(x) || is_loss(x)) {
        return None;
    }
    let mut s = vals.to_vec();
    s.sort_unstable_by(|a, b| b.cmp(a));
    let n = s.len();
    Some(
        (0..n)
            .map(|i| binom(n - 1 - i, w - 1) * f64::from(s[0] - s[i]))
            .sum::<f64>()
            / binom(n, w),
    )
}

/// Per-game sums of one metric: `(Σ value, Σ weight)`.
#[derive(Default, Clone, Copy)]
struct Sum {
    a: f64,
    n: f64,
}

impl Sum {
    fn add(&mut self, a: f64, n: f64) {
        self.a += a;
        self.n += n;
    }
}

const METRICS: [&str; 10] = [
    "exact-played",
    "value-played",
    "exact-full",
    "value-full",
    "regret",
    "mate-missed",
    "mate-slower",
    "into-mate",
    "all-lose",
    "cost-us",
];

/// One row of the report: an arm at one W, per game.
#[derive(Clone)]
struct Cell {
    per_game: Vec<[Sum; METRICS.len()]>,
    verifications: f64,
    nodes: f64,
    rank_us: f64,
    branch_us: f64,
    verify_us: f64,
    decide_us: f64,
    decisions: f64,
}

impl Cell {
    fn new(games: usize) -> Cell {
        Cell {
            per_game: vec![[Sum::default(); METRICS.len()]; games],
            verifications: 0.0,
            nodes: 0.0,
            rank_us: 0.0,
            branch_us: 0.0,
            verify_us: 0.0,
            decide_us: 0.0,
            decisions: 0.0,
        }
    }

    fn metric(&self, m: usize) -> Option<(f64, Option<f64>)> {
        let g: Vec<(f64, f64)> = self.per_game.iter().map(|s| (s[m].a, s[m].n)).collect();
        clustered(&g)
    }

    fn cost(&self) -> f64 {
        (self.rank_us + self.branch_us + self.verify_us + self.decide_us) / self.decisions
    }
}

fn add_outcome(c: &mut Cell, game: usize, o: &Outcome, weight: f64) {
    let s = &mut c.per_game[game];
    s[0].add(o.exact_played * weight, weight);
    s[1].add(o.value_played * weight, weight);
    s[2].add(o.exact_full * weight, weight);
    s[3].add(o.value_full * weight, weight);
    s[4].add(o.regret * weight, o.regret_n * weight);
    s[5].add(o.mate_missed * weight, weight);
    s[6].add(o.mate_slower * weight, weight);
    s[7].add(o.walked_into_mate * weight, weight);
    s[8].add(o.all_lose * weight, weight);
}

fn fmt(m: Option<(f64, Option<f64>)>, prec: usize) -> String {
    match m {
        Some((p, hw)) => format!("{p:.prec$} {}", interval(hw)),
        None => "—".to_string(),
    }
}

fn main() {
    let Ok(root) = std::env::var("PART_C_PGN") else {
        println!("part_c: set PART_C_PGN to a PGN file or directory — skipping.");
        return;
    };
    let depth = env_usize("PART_C_DEPTH", 1) as u32;
    let want_positions = env_usize("PART_C_POSITIONS", 1000);
    let cap = env_usize("PART_C_NODE_CAP", 200_000) as u64;
    let wall = env_usize("PART_C_WALL_SECS", 1500) as f64;
    let min_elo: Option<u32> = std::env::var("PART_C_MIN_ELO")
        .ok()
        .and_then(|v| v.parse().ok());
    let (want_games, min_ply, max_ply, stride) = (2000usize, 8usize, 80usize, 4usize);

    let mut census = Census::default();
    let games = load_games(Path::new(&root), min_elo, min_ply + 1, &mut census);
    assert!(!games.is_empty(), "no usable games under {root}");
    let take = want_games.min(games.len());

    // Candidate positions exactly as in part_b_games, then taken evenly.
    let mut streams = Vec::with_capacity(take);
    let mut slots = Vec::new();
    for j in 0..take {
        let stream = Stream::new(games[j * games.len() / take].clone());
        let last = max_ply.min(stream.played.len() - 1);
        for v in (min_ply..=last).step_by(stride) {
            slots.push((j, v));
        }
        streams.push(stream);
    }
    let want = want_positions.min(slots.len());
    let picked: Vec<(usize, usize)> = (0..want).map(|k| slots[k * slots.len() / want]).collect();

    let net = load_net();
    let table = Table {
        bias: &net.ft.biases,
        weights: &net.ft.weights,
    };

    let start = Instant::now();
    let mut records = Vec::new();
    let mut refused = 0u64;
    let mut admitted_future = 0u64;
    let mut interrupted = false;
    let mut few_moves = 0usize;
    for &(j, v) in &picked {
        if start.elapsed().as_secs_f64() > wall {
            interrupted = true;
            break;
        }
        let stream = &streams[j];
        let pov = TemporalPov::at(v as u64, STRICT_RUNG);
        match stream.view(&pov, v + 1) {
            None => refused += 1,
            Some(_) => admitted_future += 1,
        }
        let pos = stream.view(&pov, v).expect("the present is admitted");
        let salt = (j as u64) << 16 | v as u64;
        match record(&net, &table, pos, depth, cap, salt, j, stream.played[v]) {
            Some(r) => records.push(r),
            None => few_moves += 1,
        }
    }
    assert_eq!(admitted_future, 0, "the ranker could read a future ply");
    let elapsed = start.elapsed().as_secs_f64();

    report(
        &root,
        &census,
        games.len(),
        &records,
        take,
        depth,
        cap,
        (want, few_moves, interrupted, elapsed, refused),
    );
}

#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn report(
    root: &str,
    census: &Census,
    kept: usize,
    records: &[Record],
    games: usize,
    depth: u32,
    cap: u64,
    (want, few_moves, interrupted, elapsed, refused): (usize, usize, bool, f64, u64),
) {
    let n_pos = records.len();
    println!("source: {root}");
    println!(
        "games scanned {}, kept {kept}, sampled {games}; positions wanted {want}, measured {n_pos}, fewer than 2 legal moves {few_moves}, interrupted by wall cap: {interrupted} ({elapsed:.0} s)",
        census.games
    );
    println!(
        "verifier: -search(child, depth {depth}); node cap {cap} per candidate; no-hindsight gate: future reads refused {refused}, admitted 0"
    );
    if n_pos == 0 {
        println!("no position measured: nothing to report");
        return;
    }

    // Shared oracle and unresolved census.
    let cand: usize = records.iter().map(|r| r.verdicts.len()).sum();
    let unresolved: usize = records
        .iter()
        .map(|r| {
            r.verdicts
                .iter()
                .filter(|v| **v == Verdict::Unresolved)
                .count()
        })
        .sum();
    let incomplete = records.iter().filter(|r| values(r).is_none()).count();
    let oracle_us: f64 = records.iter().flat_map(|r| &r.oracle_us).sum();
    let oracle_nodes: u64 = records.iter().flat_map(|r| &r.oracle_nodes).sum();
    let parity: usize = records.iter().map(|r| r.parity_mismatch).sum();
    println!(
        "candidates {cand} (mean {:.1} per position); unresolved {unresolved} in {incomplete} positions; complete positions {}",
        cand as f64 / n_pos as f64,
        n_pos - incomplete
    );
    let mut hist = std::collections::BTreeMap::new();
    for r in records {
        let u = r
            .verdicts
            .iter()
            .filter(|v| **v == Verdict::Unresolved)
            .count();
        if u > 0 {
            *hist.entry(u).or_insert(0usize) += 1;
        }
    }
    println!("unresolved candidates per incomplete position: {hist:?}");
    println!(
        "shared oracle (NOT an arm's cost): {:.0} µs per position, {:.0} nodes per position, {:.0} µs per candidate",
        oracle_us / n_pos as f64,
        oracle_nodes as f64 / n_pos as f64,
        oracle_us / cand as f64
    );
    let order: usize = records.iter().map(|r| r.order_mismatch).sum();
    println!(
        "nnue vs nnue-plain score parity: {parity} mismatching candidates of {cand}; rank_and_branch vs belief_order: {order} mismatching positions"
    );
    for (a, name) in ARMS.iter().enumerate() {
        let us: f64 = records.iter().map(|r| r.rank_us[a]).sum::<f64>() / n_pos as f64;
        println!(
            "ranking cost {name:<11} {us:>9.1} µs per position ({:.2} µs per candidate)",
            us * n_pos as f64 / cand as f64
        );
    }
    for (k, &w) in WS.iter().enumerate() {
        let us: f64 = records.iter().map(|r| r.branch_us[k]).sum::<f64>() / n_pos as f64;
        let note = if w == FULL {
            " (pool capped at 63 lanes)"
        } else {
            ""
        };
        println!(
            "branch cost W={:<3} {us:>7.2} µs per position{note}",
            wlabel(w)
        );
    }

    // Part B teacher rank, on all positions and on complete ones (selection check).
    println!("\nplayed-move rank in each arm's order (mean / median), all vs complete positions:");
    for (a, name) in ARMS.iter().enumerate().take(RANDOM) {
        let ranks = |complete: bool| -> Vec<usize> {
            records
                .iter()
                .filter(|r| !complete || values(r).is_some())
                .map(|r| r.orders[a].iter().position(|&i| i == r.played).unwrap() + 1)
                .collect()
        };
        let stat = |mut v: Vec<usize>| -> (f64, usize) {
            v.sort_unstable();
            (
                v.iter().sum::<usize>() as f64 / v.len().max(1) as f64,
                v.get(v.len() / 2).copied().unwrap_or(0),
            )
        };
        let (m_all, md_all) = stat(ranks(false));
        let (m_c, md_c) = stat(ranks(true));
        println!("  {name:<11} {m_all:6.2} / {md_all:<3}   complete {m_c:6.2} / {md_c}");
    }

    // Cells: arm × W on complete positions, plus chance.
    let mut cells: Vec<Vec<Cell>> = (0..=ARMS.len())
        .map(|_| (0..WS.len()).map(|_| Cell::new(games)).collect())
        .collect();
    // Played-move bounds over ALL positions: [lower, upper] per arm × W.
    let mut bounds = vec![vec![(Sum::default(), Sum::default(), 0usize); WS.len()]; ARMS.len()];
    for r in records {
        let n = r.verdicts.len();
        let vals = values(r);
        for (k, &w0) in WS.iter().enumerate() {
            let w = w0.min(n);
            for a in 0..ARMS.len() {
                let (orders, weight): (Vec<&Vec<usize>>, f64) = if a == RANDOM {
                    (r.random.iter().collect(), 1.0 / RANDOM_SEEDS as f64)
                } else {
                    (vec![&r.orders[a]], 1.0)
                };
                for order in orders {
                    let admitted = &order[..w];
                    // Bounds over all positions on the played move.
                    let b = &mut bounds[a][k];
                    let undetermined = admitted
                        .iter()
                        .any(|&i| r.verdicts[i] == Verdict::Unresolved);
                    if undetermined {
                        b.2 += 1;
                        b.0.add(0.0, weight);
                        b.1.add(
                            f64::from(u8::from(admitted.contains(&r.played))) * weight,
                            weight,
                        );
                    } else {
                        let resolved = |i: usize| match r.verdicts[i] {
                            Verdict::Exact(x) => x,
                            Verdict::Unresolved => unreachable!(),
                        };
                        let mut best = admitted[0];
                        for &i in &admitted[1..] {
                            if resolved(i) > resolved(best) {
                                best = i;
                            }
                        }
                        let hit = f64::from(u8::from(best == r.played)) * weight;
                        b.0.add(hit, weight);
                        b.1.add(hit, weight);
                    }
                    // Complete positions: every metric and the cost.
                    let Some(vals) = &vals else { continue };
                    let c = &mut cells[a][k];
                    let t = Instant::now();
                    let chosen = decide(r, order, w);
                    let du = micros(t);
                    let o = outcome(vals, r.played, chosen);
                    add_outcome(c, r.game, &o, weight);
                    let vus: f64 = admitted.iter().map(|&i| r.verify_us[i]).sum();
                    let nodes: u64 = admitted.iter().map(|&i| r.verify_nodes[i]).sum();
                    let total = r.rank_us[a] + r.branch_us[k] + vus + du;
                    c.per_game[r.game][9].add(total * weight, weight);
                    c.verifications += w as f64 * weight;
                    c.nodes += nodes as f64 * weight;
                    c.rank_us += r.rank_us[a] * weight;
                    c.branch_us += r.branch_us[k] * weight;
                    c.verify_us += vus * weight;
                    c.decide_us += du * weight;
                    c.decisions += weight;
                }
            }
            if let Some(vals) = &vals {
                let full = vals
                    .iter()
                    .position(|&x| x == *vals.iter().max().unwrap())
                    .unwrap();
                let c = &mut cells[ARMS.len()][k];
                let s = &mut c.per_game[r.game];
                s[0].add(chance_exact(vals, r.played, w), 1.0);
                s[1].add(chance_value(vals, r.played, w), 1.0);
                s[2].add(chance_exact(vals, full, w), 1.0);
                s[3].add(chance_value(vals, full, w), 1.0);
                if let Some(reg) = chance_regret(vals, w) {
                    s[4].add(reg, 1.0);
                }
                // Mate outcomes, apart from regret: expected over the chosen move.
                let mut mates = [0.0; 3];
                for (j, p) in chance_dist(vals, w).into_iter().enumerate() {
                    if p > 0.0 {
                        let o = outcome(vals, r.played, j);
                        mates[0] += p * o.mate_missed;
                        mates[1] += p * o.mate_slower;
                        mates[2] += p * o.walked_into_mate;
                    }
                }
                for (m, x) in mates.into_iter().enumerate() {
                    s[5 + m].add(x, 1.0);
                }
                // A uniform subset's verification cost: w/n of all candidates.
                let mean_v = r.verify_us.iter().sum::<f64>() / n as f64;
                let mean_nodes = r.verify_nodes.iter().sum::<u64>() as f64 / n as f64;
                s[9].add(w as f64 * mean_v, 1.0);
                c.verifications += w as f64;
                c.nodes += w as f64 * mean_nodes;
                c.verify_us += w as f64 * mean_v;
                c.decisions += 1.0;
            }
        }
    }

    let names: Vec<&str> = ARMS.iter().copied().chain(["chance"]).collect();
    println!(
        "\nExperiment A — matched budget (complete positions; 95% intervals clustered by game)"
    );
    for (k, &w) in WS.iter().enumerate() {
        if w == FULL {
            println!("\nW = all (every legal move: the full-width reference)");
        } else {
            println!("\nW = {w} (capped by legal moves)");
        }
        println!(
            "{:<11} {:>15} {:>15} {:>15} {:>15} {:>15} {:>9} {:>9} {:>9} {:>8} {:>10} {:>10} {:>9} {:>9} {:>11}",
            "arm",
            "exact-played",
            "value-played",
            "exact-full",
            "value-full",
            "regret",
            "missMate",
            "slowMate",
            "intoMate",
            "verif.",
            "nodes",
            "verify µs",
            "rank µs",
            "branch µs",
            "total µs"
        );
        for (a, name) in names.iter().enumerate() {
            let c = &cells[a][k];
            if c.decisions == 0.0 {
                continue;
            }
            let rate = |m: usize| c.metric(m).map_or(0.0, |x| x.0);
            println!(
                "{:<11} {:>15} {:>15} {:>15} {:>15} {:>15} {:>9.4} {:>9.4} {:>9.4} {:>8.2} {:>10.0} {:>10.0} {:>9.1} {:>9.2} {:>11}",
                name,
                fmt(c.metric(0), 3),
                fmt(c.metric(1), 3),
                fmt(c.metric(2), 3),
                fmt(c.metric(3), 3),
                fmt(c.metric(4), 1),
                rate(5),
                rate(6),
                rate(7),
                c.verifications / c.decisions,
                c.nodes / c.decisions,
                c.verify_us / c.decisions,
                c.rank_us / c.decisions,
                c.branch_us / c.decisions,
                fmt(c.metric(9), 0),
            );
        }
    }
    let all_lose = cells[0][0].metric(8).map_or(0.0, |x| x.0);
    println!("\npositions where every move loses to mate: {all_lose:.4} of complete positions");

    println!("\nPlayed-move agreement over ALL positions, bounds for undetermined decisions:");
    for (a, name) in ARMS.iter().enumerate() {
        let row: Vec<String> = WS
            .iter()
            .enumerate()
            .map(|(k, &w)| {
                let (lo, hi, u) = &bounds[a][k];
                format!(
                    "W{}:[{:.3},{:.3}] u{}",
                    wlabel(w),
                    lo.a / lo.n,
                    hi.a / hi.n,
                    if a == RANDOM {
                        u / RANDOM_SEEDS as usize
                    } else {
                        *u
                    }
                )
            })
            .collect();
        println!("  {name:<11} {}", row.join("  "));
    }

    // Experiment B — matched quality.
    println!(
        "\nExperiment B — smallest W reaching value-full ≥ 0.95 and exact-played within 0.005 of the arm's own full width"
    );
    let full_k = WS.len() - 1;
    let mut met = Vec::new();
    for (a, name) in names.iter().enumerate() {
        let full_e = cells[a][full_k].metric(0).map_or(0.0, |x| x.0);
        let hit = WS.iter().enumerate().find(|(k, _)| {
            let c = &cells[a][*k];
            let vf = c.metric(3).map_or(0.0, |x| x.0);
            let ep = c.metric(0).map_or(0.0, |x| x.0);
            vf >= 0.95 && (ep - full_e).abs() <= 0.005
        });
        match hit {
            Some((k, &w)) => {
                let c = &cells[a][k];
                println!(
                    "  {name:<11} W={:<3} value-full {} exact-played {} verifications {:.2} nodes {:.0} total {} µs (rank {:.1}, branch {:.2}, verify {:.0})",
                    wlabel(w),
                    fmt(c.metric(3), 3),
                    fmt(c.metric(0), 3),
                    c.verifications / c.decisions,
                    c.nodes / c.decisions,
                    fmt(c.metric(9), 0),
                    c.rank_us / c.decisions,
                    c.branch_us / c.decisions,
                    c.verify_us / c.decisions
                );
                met.push((name.to_string(), c.cost(), c.verifications / c.decisions));
            }
            None => println!("  {name:<11} target not reached on the W grid"),
        }
    }
    let full = &cells[0][full_k];
    let wide = records
        .iter()
        .filter(|r| values(r).is_some() && r.verdicts.len() > 63)
        .count();
    println!(
        "  full width (every legal move): {:.2} verifications, {:.0} µs verification per decision; complete positions with more than 63 legal moves: {wide}",
        full.verifications / full.decisions,
        full.verify_us / full.decisions
    );

    // Pareto frontier over (total cost, value-full).
    println!(
        "\nQuality-cost Pareto frontier (value-full vs total µs per decision; * = non-dominated):"
    );
    let mut pts: Vec<(String, String, f64, f64)> = Vec::new();
    for (a, name) in names.iter().enumerate() {
        for (k, &w) in WS.iter().enumerate() {
            let c = &cells[a][k];
            if c.decisions > 0.0 {
                pts.push((
                    name.to_string(),
                    wlabel(w),
                    c.cost(),
                    c.metric(3).map_or(0.0, |x| x.0),
                ));
            }
        }
    }
    pts.sort_by(|x, y| x.2.total_cmp(&y.2));
    let mut best_q = f64::NEG_INFINITY;
    for (name, w, cost, q) in &pts {
        let star = if *q > best_q { "*" } else { " " };
        if *q > best_q {
            best_q = *q;
        }
        println!("  {star} {name:<11} W={w:<3} {cost:>10.0} µs  value-full {q:.3}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chance_exact_matches_enumeration() {
        // Values with ties; enumerate every 3-subset with uniform tie-breaking.
        let vals = [5, 3, 5, 1, 3];
        let n = vals.len();
        let w = 3;
        for target in 0..n {
            let mut p = 0.0;
            let mut subsets = 0.0;
            for mask in 0u32..(1 << n) {
                if mask.count_ones() as usize != w {
                    continue;
                }
                subsets += 1.0;
                let members: Vec<usize> = (0..n).filter(|i| mask >> i & 1 == 1).collect();
                let best = members.iter().map(|&i| vals[i]).max().unwrap();
                let tied: Vec<usize> = members
                    .iter()
                    .copied()
                    .filter(|&i| vals[i] == best)
                    .collect();
                if tied.contains(&target) {
                    p += 1.0 / tied.len() as f64;
                }
            }
            let got = chance_exact(&vals, target, w);
            assert!(
                (got - p / subsets).abs() < 1e-12,
                "{target}: {got} vs {}",
                p / subsets
            );
            let mut pv = 0.0;
            for mask in 0u32..(1 << n) {
                if mask.count_ones() as usize != w {
                    continue;
                }
                let best = (0..n)
                    .filter(|i| mask >> i & 1 == 1)
                    .map(|i| vals[i])
                    .max()
                    .unwrap();
                pv += f64::from(u8::from(best == vals[target]));
            }
            assert!((chance_value(&vals, target, w) - pv / subsets).abs() < 1e-12);
        }
    }

    #[test]
    fn chance_dist_is_chance_exact_for_every_move_and_sums_to_one() {
        for (vals, w) in [
            (vec![5, 3, 5, 1, 3], 3),
            (vec![2, 2, 2], 2),
            (vec![9, 1], 1),
        ] {
            let d = chance_dist(&vals, w);
            for (j, p) in d.iter().enumerate() {
                assert!(
                    (p - chance_exact(&vals, j, w)).abs() < 1e-12,
                    "{vals:?} {j}"
                );
            }
            assert!((d.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn chance_misses_a_winning_mate_half_the_time_at_w1() {
        // Two moves, one mates: a uniform single pick misses it half the time,
        // and that miss is a mate outcome, never numeric regret.
        let vals = [MATE_THRESHOLD + 5, 0];
        let d = chance_dist(&vals, 1);
        let missed: f64 = d
            .iter()
            .enumerate()
            .map(|(j, p)| p * outcome(&vals, 0, j).mate_missed)
            .sum();
        assert!((missed - 0.5).abs() < 1e-12, "{missed}");
        assert_eq!(chance_regret(&vals, 1), None);
    }

    #[test]
    fn chance_regret_matches_enumeration() {
        let vals = [40, -10, 25, 25, 0, -60];
        let n = vals.len();
        for w in 1..=n {
            let (mut sum, mut subsets) = (0.0, 0.0);
            for mask in 0u32..(1 << n) {
                if mask.count_ones() as usize != w {
                    continue;
                }
                subsets += 1.0;
                let best = (0..n)
                    .filter(|i| mask >> i & 1 == 1)
                    .map(|i| vals[i])
                    .max()
                    .unwrap();
                sum += f64::from(40 - best);
            }
            assert!((chance_regret(&vals, w).unwrap() - sum / subsets).abs() < 1e-9);
        }
        assert_eq!(chance_regret(&[MATE_THRESHOLD, 0], 1), None);
    }

    #[test]
    fn an_equally_valued_move_is_value_equivalent_not_regret() {
        // Two moves share the best value; choosing the second is not a miss.
        let o = outcome(&[30, 30, -5], 0, 1);
        assert_eq!(o.exact_full, 0.0);
        assert_eq!(o.value_full, 1.0);
        assert_eq!((o.regret, o.regret_n), (0.0, 1.0));
    }

    #[test]
    fn mates_are_counted_apart_from_numeric_regret() {
        let win = MATE_THRESHOLD + 10;
        let o = outcome(&[win, 50], 0, 1);
        assert_eq!((o.mate_missed, o.regret_n), (1.0, 0.0));
        let o = outcome(&[20, -win], 0, 1);
        assert_eq!((o.walked_into_mate, o.regret_n), (1.0, 0.0));
        let o = outcome(&[win, win - 4], 0, 1);
        assert_eq!((o.mate_slower, o.mate_missed), (1.0, 0.0));
        let o = outcome(&[-win, -win - 2], 0, 1);
        assert_eq!(o.all_lose, 1.0);
        let o = outcome(&[120, 20], 0, 1);
        assert_eq!((o.regret, o.regret_n), (100.0, 1.0));
    }

    #[test]
    fn decide_breaks_ties_by_the_arm_rank_and_reads_only_admitted() {
        let r = Record {
            game: 0,
            played: 0,
            verdicts: vec![
                Verdict::Exact(10),
                Verdict::Exact(30),
                Verdict::Exact(30),
                Verdict::Exact(99),
            ],
            verify_us: vec![0.0; 4],
            verify_nodes: vec![0; 4],
            oracle_us: vec![0.0; 4],
            oracle_nodes: vec![0; 4],
            orders: vec![],
            random: vec![],
            rank_us: [0.0; ARMS.len()],
            branch_us: [0.0; WS.len()],
            parity_mismatch: 0,
            order_mismatch: 0,
        };
        assert_eq!(
            decide(&r, &[2, 1, 0, 3], 3),
            2,
            "tie goes to the arm's first"
        );
        assert_eq!(decide(&r, &[1, 2, 0, 3], 3), 1);
        assert_eq!(
            decide(&r, &[0, 3, 1, 2], 1),
            0,
            "only the admitted are read"
        );
        assert_eq!(decide(&r, &[0, 3, 1, 2], 2), 3);
    }

    #[test]
    fn belief_order_is_the_rank_and_branch_order() {
        let scores = [16, -40, 16, 300, 0];
        assert_eq!(belief_order(&scores), vec![3, 0, 2, 4, 1]);
    }
}
