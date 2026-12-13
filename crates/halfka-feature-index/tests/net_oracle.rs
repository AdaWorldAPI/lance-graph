//! Behavioural check of the wiring against an external reference on a real
//! net: index + accumulator + the net's feature-transformer weights must give
//! the reference accumulator, from scratch and after every legal move.
//!
//! The net is read from `STOCKFISH_NET`, else from the sibling `networks`
//! checkout. Without a net the test says so loudly and returns.

use halfka_feature_index::accumulate::{Update, refresh, update};
use halfka_feature_index::{BLACK, WHITE};
use shakmaty::fen::Fen;
use shakmaty::{CastlingMode, Chess, Position};
use stockfish_rs::eval::incremental::HalfKaAccumulator;
use stockfish_rs::net::loader::Network;

const FENS: &[&str] = &[
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2",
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
            eprintln!("SKIPPED net_oracle: no net at {path} (set STOCKFISH_NET)");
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

fn ours(net: &Network, pos: &Chess, persp: u8) -> Vec<i16> {
    let mut acc = vec![0i16; net.ft.biases.len()];
    refresh(
        &mut acc,
        &net.ft.biases,
        &net.ft.weights,
        &pieces(pos),
        persp,
    )
    .expect("refresh");
    acc
}

#[test]
fn refresh_and_update_match_the_reference_on_a_real_net() {
    let Some(net) = net() else { return };
    let (mut applied, mut refreshed, mut positions) = (0u32, 0u32, 0u32);

    for fen in FENS {
        let pos: Chess = fen
            .parse::<Fen>()
            .unwrap()
            .into_position(CastlingMode::Standard)
            .unwrap();
        let reference = HalfKaAccumulator::refresh(&net, &pos);
        for persp in [WHITE, BLACK] {
            assert_eq!(
                ours(&net, &pos, persp),
                reference.values[persp as usize],
                "refresh {fen} persp {persp}"
            );
        }
        positions += 1;

        for mv in pos.legal_moves() {
            let after = pos.clone().play(mv).unwrap();
            let want = HalfKaAccumulator::refresh(&net, &after);
            for persp in [WHITE, BLACK] {
                let mut acc = ours(&net, &pos, persp);
                match update(
                    &mut acc,
                    &net.ft.weights,
                    &pieces(&pos),
                    &pieces(&after),
                    persp,
                )
                .unwrap()
                {
                    Update::Applied { .. } => applied += 1,
                    Update::NeedsRefresh => {
                        acc = ours(&net, &after, persp);
                        refreshed += 1;
                    }
                }
                assert_eq!(acc, want.values[persp as usize], "{fen} {mv} persp {persp}");
            }
        }
    }
    eprintln!("net_oracle: {positions} positions, {applied} deltas applied, {refreshed} refreshes");
    // Anti-vacuity: both paths ran, and deltas are the common case.
    assert!(applied > 0 && refreshed > 0);
    assert!(applied > 10 * refreshed);
}
