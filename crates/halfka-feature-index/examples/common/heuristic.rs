//! Cheap move scores for the Part C controls: static exchange evaluation (the
//! tactical, "in-fight" score) and square influence (the positional score).
//!
//! Both read only the board and shakmaty's attack tables. Neither knows the
//! net, so they separate a tactical from a positional explanation of NNUE's
//! advantage. Values are centipawn-like integers; the arms rank them through
//! `mvv_step`, so only their order matters.

use shakmaty::{Bitboard, Board, Chess, Color, Move, Position, Rank, Role, Square, attacks};

/// Piece values for exchanges. The king is large so it is captured last and
/// never traded.
pub fn piece_value(role: Role) -> i32 {
    match role {
        Role::Pawn => 100,
        Role::Knight => 320,
        Role::Bishop => 330,
        Role::Rook => 500,
        Role::Queen => 900,
        Role::King => 20_000,
    }
}

/// The least valuable piece of `side` among `attackers`.
fn least_valuable(board: &Board, attackers: Bitboard) -> Option<(Square, Role)> {
    [
        Role::Pawn,
        Role::Knight,
        Role::Bishop,
        Role::Rook,
        Role::Queen,
        Role::King,
    ]
    .into_iter()
    .find_map(|role| {
        (attackers & board.by_role(role))
            .first()
            .map(|sq| (sq, role))
    })
}

/// Static exchange evaluation of `m` from the mover's view: the material the
/// mover is expected to win on the target square when both sides recapture
/// with their least valuable attacker and may stop at any point (the full
/// swap, no pruning, so the value is exact under that model). A quiet move
/// scores how much the moved piece loses if it can be taken. Pins and checks
/// are ignored (the usual SEE simplification).
pub fn see(pos: &Chess, m: &Move) -> i32 {
    let board = pos.board();
    let Some(from) = m.from() else {
        return 0; // drops do not occur in standard chess
    };
    let to = m.to();
    let mut occupied = board.occupied() ^ Bitboard::from_square(from);
    let mut gain = [0i32; 34];
    gain[0] = match m {
        Move::EnPassant { .. } => {
            // The captured pawn sits beside the target square.
            let captured = Square::from_coords(to.file(), from.rank());
            occupied ^= Bitboard::from_square(captured);
            piece_value(Role::Pawn)
        }
        Move::Castle { .. } => return 0,
        _ => m.capture().map_or(0, piece_value),
    };
    let mut on_square = match m.promotion() {
        Some(p) => {
            gain[0] += piece_value(p) - piece_value(Role::Pawn);
            piece_value(p)
        }
        None => piece_value(m.role()),
    };
    let mut side = pos.turn().other();
    let mut d = 0;
    loop {
        let attackers = board.attacks_to(to, side, occupied) & occupied;
        let Some((sq, role)) = least_valuable(board, attackers) else {
            break;
        };
        d += 1;
        // A pawn recapturing on the first or eighth rank promotes: its side
        // gains the promotion material, and a queen is left on the square.
        let promotes = role == Role::Pawn && matches!(to.rank(), Rank::First | Rank::Eighth);
        let bonus = if promotes {
            piece_value(Role::Queen) - piece_value(Role::Pawn)
        } else {
            0
        };
        gain[d] = on_square + bonus - gain[d - 1];
        occupied ^= Bitboard::from_square(sq);
        on_square = if promotes {
            piece_value(Role::Queen)
        } else {
            piece_value(role)
        };
        side = side.other();
        if d + 1 >= gain.len() {
            break;
        }
    }
    while d > 0 {
        gain[d - 1] = -(-gain[d - 1]).max(gain[d]);
        d -= 1;
    }
    gain[0]
}

/// Squares `color` attacks, counted with multiplicity, plus two for every
/// attack on the enemy king's zone (the king's square and its neighbours).
pub fn influence(board: &Board, color: Color) -> i32 {
    let zone = board.king_of(color.other()).map_or(Bitboard(0), |k| {
        attacks::king_attacks(k) | Bitboard::from_square(k)
    });
    let mut total = 0i32;
    for sq in board.by_color(color) {
        let a = board.attacks_from(sq);
        total += a.count() as i32 + 2 * (a & zone).count() as i32;
    }
    total
}

/// How much `m` changes the influence balance in the mover's favour.
pub fn influence_gain(pos: &Chess, after: &Chess) -> i32 {
    let me = pos.turn();
    let balance = |b: &Board| influence(b, me) - influence(b, me.other());
    balance(after.board()) - balance(pos.board())
}

#[cfg(test)]
mod tests {
    use super::*;
    use shakmaty::CastlingMode;
    use shakmaty::fen::Fen;
    use shakmaty::uci::UciMove;

    fn pos(fen: &str) -> Chess {
        fen.parse::<Fen>()
            .unwrap()
            .into_position(CastlingMode::Standard)
            .unwrap()
    }

    fn mv(p: &Chess, uci: &str) -> Move {
        uci.parse::<UciMove>().unwrap().to_move(p).unwrap()
    }

    #[test]
    fn a_recapture_that_promotes_counts_the_promotion() {
        // The rook steps to b1, where the a2 pawn takes it and promotes:
        // White loses the rook and Black gains a queen for a pawn.
        let p = pos("7k/8/7K/8/8/8/pR6/8 w - - 0 1");
        assert_eq!(see(&p, &mv(&p, "b2b1")), -(500 + 900 - 100));
    }

    #[test]
    fn a_hanging_piece_is_won_in_full() {
        // White rook takes an undefended black knight.
        let p = pos("4k3/8/8/3n4/8/8/8/3RK3 w - - 0 1");
        assert_eq!(see(&p, &mv(&p, "d1d5")), 320);
    }

    #[test]
    fn taking_a_defended_pawn_with_the_queen_loses_material() {
        // The pawn on d5 is defended by the pawn on e6: QxP, PxQ.
        let p = pos("4k3/8/4p3/3p4/8/8/8/3QK3 w - - 0 1");
        assert_eq!(see(&p, &mv(&p, "d1d5")), 100 - 900);
    }

    #[test]
    fn a_pawn_takes_a_defended_knight_and_still_wins() {
        // PxN, then a recapture costs Black the pawn back only: +320 − 100.
        let p = pos("4k3/8/4p3/3n4/4P3/8/8/4K3 w - - 0 1");
        assert_eq!(see(&p, &mv(&p, "e4d5")), 320 - 100);
    }

    #[test]
    fn the_recapturing_side_may_stop() {
        // RxN; the pawn recaptures; the queen behind the rook takes the pawn
        // back. Black recaptures (−80 for White beats +320), White then
        // takes the pawn (−80 beats stopping at −180).
        let p = pos("4k3/8/4p3/3n4/8/8/3R4/3QK3 w - - 0 1");
        assert_eq!(see(&p, &mv(&p, "d2d5")), 320 - 500 + 100);
    }

    #[test]
    fn a_defender_declines_a_losing_recapture() {
        // PxN; the queen could take the pawn back, but the rook behind would
        // then win the queen, so Black stops and White keeps the knight.
        let p = pos("3qk3/8/8/3n4/4P3/8/8/3RK3 w - - 0 1");
        assert_eq!(see(&p, &mv(&p, "e4d5")), 320);
    }

    #[test]
    fn a_quiet_move_onto_an_attacked_square_scores_the_loss() {
        // The knight steps onto a square a black pawn attacks, undefended.
        let p = pos("4k3/8/2p5/8/8/4N3/8/4K3 w - - 0 1");
        assert_eq!(see(&p, &mv(&p, "e3d5")), -320);
        // ... and onto a safe square scores zero.
        assert_eq!(see(&p, &mv(&p, "e3f5")), 0);
    }

    #[test]
    fn a_centralising_knight_gains_influence() {
        let p = pos("4k3/8/8/8/8/8/8/N3K3 w - - 0 1");
        let central = p.clone().play(mv(&p, "a1b3")).unwrap();
        let central_gain = influence_gain(&p, &central);
        assert!(central_gain > 0, "{central_gain}");
        // A move that changes nothing about attacks scores no gain from
        // the other side: the black king's influence is the same.
        assert_eq!(
            influence(central.board(), Color::Black),
            influence(p.board(), Color::Black)
        );
    }
}
