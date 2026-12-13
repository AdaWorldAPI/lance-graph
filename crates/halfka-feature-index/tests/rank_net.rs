//! Thought-Git branch ranking on a real net. Every legal move is a candidate;
//! the scorer evaluates the position after the move from the accumulator the
//! ranking maintained incrementally (HalfKA part), completed with the net's
//! threat part from the reference. The score must equal the reference's own
//! evaluation, so a wrong incremental accumulator changes the ranking.
//!
//! The net is read from `STOCKFISH_NET`, else from the sibling `networks`
//! checkout. Without a net the test says so loudly and returns.

use halfka_feature_index::accumulate::refresh;
use halfka_feature_index::rank::{Parent, Table, rank_and_branch};
use halfka_feature_index::{BLACK, WHITE};
use lance_graph_thought_git::slots::{Eviction, SlotPool};
use shakmaty::fen::Fen;
use shakmaty::{CastlingMode, Chess, Position};
use stockfish_rs::eval::accumulator::Accumulator;
use stockfish_rs::eval::incremental::HalfKaAccumulator;
use stockfish_rs::eval::network_eval::{evaluate, evaluate_accumulator};
use stockfish_rs::net::loader::Network;

const FENS: &[&str] = &[
    "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
];

fn net() -> Option<Network> {
    let path = std::env::var("STOCKFISH_NET").unwrap_or_else(|_| {
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../networks/nn-1b6a82263149.nnue"
        )
        .to_string()
    });
    match std::fs::read(&path) {
        Ok(bytes) => Some(Network::from_bytes(&bytes).expect("net loads")),
        Err(_) => {
            eprintln!("SKIPPED rank_net: no net at {path} (set STOCKFISH_NET)");
            None
        }
    }
}

fn pieces(pos: &Chess) -> Vec<(u8, u8)> {
    pos.board()
        .iter()
        .map(|(sq, piece)| {
            let colour = if piece.color.is_white() { WHITE } else { BLACK };
            (sq as u8, colour * 8 + piece.role as u8)
        })
        .collect()
}

/// The mover's score for `after`, evaluated from `ours` (the HalfKA sums the
/// ranking maintained) plus the reference's threat sums and PSQT.
fn score_from(net: &Network, after: &Chess, ours: [&[i16]; 2]) -> i32 {
    let mut composed = Accumulator::refresh(net, after);
    let halfka = HalfKaAccumulator::refresh(net, after);
    for p in 0..2 {
        for j in 0..composed.values[p].len() {
            // The reference's full sum minus its HalfKA sum is the threat part.
            let threat = composed.values[p][j].wrapping_sub(halfka.values[p][j]);
            composed.values[p][j] = ours[p][j].wrapping_add(threat);
        }
    }
    // `after` has the opponent to move; the mover's view is the negation.
    -evaluate_accumulator(net, &composed, after)
}

#[test]
fn ranking_scores_every_legal_move_from_the_incremental_accumulator() {
    let Some(net) = net() else { return };
    let table = Table {
        bias: &net.ft.biases,
        weights: &net.ft.weights,
    };
    let mut total = 0usize;

    for fen in FENS {
        let pos: Chess = fen
            .parse::<Fen>()
            .unwrap()
            .into_position(CastlingMode::Standard)
            .unwrap();
        let root = pieces(&pos);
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

        let moves: Vec<_> = pos.legal_moves().into_iter().collect();
        let afters: Vec<Chess> = moves
            .iter()
            .map(|m| pos.clone().play(*m).unwrap())
            .collect();
        let candidates: Vec<(usize, Vec<(u8, u8)>)> = afters
            .iter()
            .enumerate()
            .map(|(i, a)| (i, pieces(a)))
            .collect();

        let mut pool = SlotPool::new(Eviction::Fifo);
        let ranked = rank_and_branch(
            &mut pool,
            None,
            &table,
            &parent,
            &candidates,
            8,
            |&i, _, acc| {
                let score = score_from(&net, &afters[i], acc);
                // The accumulator the ranking handed over evaluates exactly like
                // the reference's own full refresh.
                assert_eq!(score, -evaluate(&net, &afters[i]), "{fen} {}", moves[i]);
                score
            },
        )
        .unwrap();

        assert_eq!(ranked.len(), moves.len());
        assert!(
            ranked.windows(2).all(|w| w[0].score >= w[1].score),
            "best first"
        );
        assert_eq!(
            ranked.iter().filter(|r| r.slot.is_some()).count(),
            8.min(moves.len())
        );
        for r in ranked.iter().filter_map(|r| r.slot) {
            let edge = pool.edge(r).unwrap();
            assert_eq!(
                (edge.frequency_u8(), edge.confidence_u8()),
                (0, 0),
                "the score is not a belief"
            );
        }
        // Anti-vacuity: the evaluation separates the moves.
        assert!(ranked.first().unwrap().score > ranked.last().unwrap().score);
        let top: Vec<String> = ranked
            .iter()
            .take(3)
            .map(|r| format!("{} {}", moves[r.label], r.score))
            .collect();
        eprintln!("rank_net {fen}: {} moves, top {top:?}", moves.len());
        total += moves.len();
    }
    eprintln!("rank_net: {total} candidates scored");
}
