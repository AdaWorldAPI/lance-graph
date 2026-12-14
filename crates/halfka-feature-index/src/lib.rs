//! HalfKAv2_hm sparse feature index.
//!
//! A position is described, separately for each side (the *perspective*), by
//! a set of sparse features. A feature is one non-king-relative fact: "piece
//! `pc` stands on square `s`, while the perspective's own king stands on
//! `ksq`". This crate maps such a fact to its index in `0..DIMENSIONS`.
//!
//! The index is the sum of three parts:
//!
//! - **King bucket.** The board is first seen from the perspective's side
//!   (ranks flipped for Black) and then mirrored left-right whenever the own
//!   king stands on files a–d, so the king always ends up on files e–h. That
//!   leaves 32 king squares, one bucket each. Buckets count from the far
//!   rank down and from the h-file inwards: `bucket = 4·(7 − rank) + (7 − file)`
//!   of the oriented king square.
//! - **Piece plane.** Eleven planes of 64 squares: pawn, knight, bishop, rook
//!   and queen, each twice (own colour first, then the opponent's), and one
//!   plane shared by both kings.
//! - **Square.** The piece's square under the same flip and mirror as the
//!   king.
//!
//! `index = bucket · 704 + plane · 64 + oriented_square`, so there are
//! `32 · 704 = 22 528` features.
//!
//! Inputs use the conventional numbering: squares `0..64` with a1 = 0,
//! b1 = 1, …, h8 = 63; colours White = 0, Black = 1; piece codes
//! `colour · 8 + kind`, kinds pawn = 1, knight = 2, bishop = 3, rook = 4,
//! queen = 5, king = 6.
//!
//! [`accumulate`] wires the index to the `i16` feature accumulator over a
//! borrowed weight table.
//! [`rank`] scores candidate moves from those accumulators and branches the
//! best as live Thought-Git thoughts.

pub mod accumulate;
pub mod rank;

/// Squares per plane.
const SQUARES: u32 = 64;
/// Piece planes: five non-king kinds in two colours, plus one shared king plane.
const PLANES: u32 = 11;
/// Features per king bucket.
pub const PER_BUCKET: u32 = PLANES * SQUARES;
/// King buckets: the 32 squares on files e–h.
pub const BUCKETS: u32 = 32;
/// Number of features.
pub const DIMENSIONS: u32 = BUCKETS * PER_BUCKET;

/// White, as a perspective or a piece colour.
pub const WHITE: u8 = 0;
/// Black, as a perspective or a piece colour.
pub const BLACK: u8 = 1;
/// Piece kind code of the king.
pub const KING: u8 = 6;

/// Maps a perspective and its own king's square to the XOR mask that orients
/// every square: flip ranks for Black, mirror files when the king is on a–d.
fn orientation(perspective: u8, ksq: u8) -> u8 {
    let flip = if perspective == BLACK { 56 } else { 0 };
    let mirror = if ksq & 7 < 4 { 7 } else { 0 };
    flip ^ mirror
}

/// Returns the feature index for `pc` on `s`, seen from `perspective` whose
/// own king stands on `ksq`, or `None` when an input is out of range.
///
/// ```
/// use halfka_feature_index::{feature_index, DIMENSIONS};
/// // White's own pawn on e2 with the white king on e1.
/// let i = feature_index(0, 12, 1, 4).unwrap();
/// assert!(i < DIMENSIONS);
/// ```
pub fn feature_index(perspective: u8, s: u8, pc: u8, ksq: u8) -> Option<u32> {
    if perspective > BLACK || s >= 64 || ksq >= 64 {
        return None;
    }
    let colour = pc >> 3;
    let kind = pc & 7;
    if colour > BLACK || !(1..=KING).contains(&kind) {
        return None;
    }

    let orient = orientation(perspective, ksq);
    let king = ksq ^ orient;
    let bucket = 4 * (7 - u32::from(king >> 3)) + (7 - u32::from(king & 7));

    let plane = if kind == KING {
        PLANES - 1
    } else {
        2 * u32::from(kind - 1) + u32::from(colour != perspective)
    };

    Some(bucket * PER_BUCKET + plane * SQUARES + u32::from(s ^ orient))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_valid_input_lands_in_range() {
        for persp in [WHITE, BLACK] {
            for ksq in 0..64 {
                for s in 0..64 {
                    for pc in (1..=6).chain(9..=14) {
                        assert!(feature_index(persp, s, pc, ksq).unwrap() < DIMENSIONS);
                    }
                }
            }
        }
    }

    #[test]
    fn invalid_inputs_are_refused() {
        assert_eq!(feature_index(2, 0, 1, 4), None);
        assert_eq!(feature_index(WHITE, 64, 1, 4), None);
        assert_eq!(feature_index(WHITE, 0, 1, 64), None);
        for pc in [0u8, 7, 8, 15, 16] {
            assert_eq!(feature_index(WHITE, 0, pc, 4), None, "piece code {pc}");
        }
    }

    #[test]
    fn the_king_plane_is_shared_by_both_colours() {
        // White king and black king on the same square give the same feature.
        assert_eq!(
            feature_index(WHITE, 60, 6, 4),
            feature_index(WHITE, 60, 14, 4)
        );
        // Other kinds keep the colours apart.
        assert_ne!(
            feature_index(WHITE, 20, 1, 4),
            feature_index(WHITE, 20, 9, 4)
        );
    }

    #[test]
    fn colour_swap_with_board_flip_is_symmetric() {
        // White's view of a position equals Black's view of the colour-flipped,
        // rank-flipped position.
        for ksq in 0..64u8 {
            for s in 0..64u8 {
                for kind in 1..=6u8 {
                    let w = feature_index(WHITE, s, kind, ksq);
                    let b = feature_index(BLACK, s ^ 56, 8 + kind, ksq ^ 56);
                    assert_eq!(w, b, "ksq {ksq} s {s} kind {kind}");
                }
            }
        }
    }

    #[test]
    fn mirroring_the_board_left_right_leaves_the_index_unchanged() {
        for ksq in 0..64u8 {
            for s in 0..64u8 {
                assert_eq!(
                    feature_index(WHITE, s, 3, ksq),
                    feature_index(WHITE, s ^ 7, 3, ksq ^ 7)
                );
            }
        }
    }
}
