//! Wiring: positions → feature indices → the `i16` feature accumulator.
//!
//! A position is given as a list of `(square, piece code)` pairs in the
//! numbering of [`feature_index`](crate::feature_index). The weight table is
//! borrowed from whatever loaded the net: one column of `dim` `i16` values per
//! feature, row-major, [`DIMENSIONS`](crate::DIMENSIONS) columns. Nothing here
//! reads a file or owns weights.
//!
//! - [`active_features`] lists a perspective's features for a position.
//! - [`refresh`] builds the accumulator from scratch.
//! - [`update`] moves the accumulator from one position to the next by the
//!   difference of their feature multisets. When the perspective's own king
//!   changed square, every feature's index changes with it, so no delta is
//!   applied and the caller is told to refresh.
//!
//! The arithmetic is `ndarray::hpc::feature_accumulator`: wrapping `i16`
//! columns, so an update equals a refresh of the new position exactly.

use crate::{BLACK, DIMENSIONS, KING, feature_index};
use ndarray::hpc::feature_accumulator::{AccumulatorError, feature_delta_i16, feature_refresh_i16};

/// Why a wiring call refused to run. Nothing is written when an error is
/// returned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WireError {
    /// The perspective is not White or Black.
    Perspective(u8),
    /// The position does not hold exactly one king of the perspective's colour.
    OwnKing {
        /// How many were found.
        found: usize,
    },
    /// A square or piece code is out of range.
    Piece {
        /// The square given.
        square: u8,
        /// The piece code given.
        piece: u8,
    },
    /// The weight table does not hold one column per feature.
    WeightsRows {
        /// Columns the table holds.
        rows: usize,
    },
    /// The accumulator rejected the shapes.
    Accumulator(AccumulatorError),
}

/// What [`update`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Update {
    /// The delta was applied; the accumulator now describes `after`.
    Applied {
        /// Features removed.
        removed: usize,
        /// Features added.
        added: usize,
    },
    /// The perspective's own king changed square. The accumulator was left
    /// untouched; call [`refresh`] with `after`.
    NeedsRefresh,
}

fn own_king(pieces: &[(u8, u8)], perspective: u8) -> Result<u8, WireError> {
    if perspective > BLACK {
        return Err(WireError::Perspective(perspective));
    }
    let code = perspective * 8 + KING;
    let mut kings = pieces.iter().filter(|&&(_, pc)| pc == code);
    match (kings.next(), kings.next()) {
        (Some(&(sq, _)), None) => Ok(sq),
        (None, _) => Err(WireError::OwnKing { found: 0 }),
        (Some(_), Some(_)) => Err(WireError::OwnKing {
            found: 2 + kings.count(),
        }),
    }
}

/// Lists `perspective`'s features for the position `pieces`, in input order.
///
/// # Errors
///
/// [`WireError::Perspective`], [`WireError::OwnKing`] when there is not
/// exactly one own king, or [`WireError::Piece`] for an out-of-range square or
/// piece code.
pub fn active_features(pieces: &[(u8, u8)], perspective: u8) -> Result<Vec<u32>, WireError> {
    let ksq = own_king(pieces, perspective)?;
    pieces
        .iter()
        .map(|&(square, piece)| {
            feature_index(perspective, square, piece, ksq).ok_or(WireError::Piece { square, piece })
        })
        .collect()
}

fn check_rows(acc_len: usize, weights: &[i16]) -> Result<(), WireError> {
    if acc_len == 0 || weights.len() != acc_len * DIMENSIONS as usize {
        return Err(WireError::WeightsRows {
            rows: weights.len().checked_div(acc_len).unwrap_or(0),
        });
    }
    Ok(())
}

/// Builds `out` for `perspective` in the position `pieces`:
/// `out = bias + Σ weights[f]` over its active features.
///
/// `out.len()` is the accumulator width; `weights` must hold exactly
/// [`DIMENSIONS`] columns of that width.
///
/// # Errors
///
/// Any [`WireError`]; `out` is untouched when one is returned.
pub fn refresh(
    out: &mut [i16],
    bias: &[i16],
    weights: &[i16],
    pieces: &[(u8, u8)],
    perspective: u8,
) -> Result<(), WireError> {
    check_rows(out.len(), weights)?;
    let active = active_features(pieces, perspective)?;
    feature_refresh_i16(out, bias, weights, &active).map_err(WireError::Accumulator)
}

/// Moves `acc` for `perspective` from the position `before` to `after`.
///
/// The removed and added features are the multiset difference of the two
/// feature lists, so pieces that did not move cost nothing. If the
/// perspective's own king stands on a different square in `after`, returns
/// [`Update::NeedsRefresh`] and leaves `acc` untouched.
///
/// # Errors
///
/// Any [`WireError`] for either position; `acc` is untouched when one is
/// returned.
pub fn update(
    acc: &mut [i16],
    weights: &[i16],
    before: &[(u8, u8)],
    after: &[(u8, u8)],
    perspective: u8,
) -> Result<Update, WireError> {
    check_rows(acc.len(), weights)?;
    if own_king(before, perspective)? != own_king(after, perspective)? {
        // Validate `after` fully before reporting, so a bad position is an
        // error rather than a refresh request.
        active_features(after, perspective)?;
        return Ok(Update::NeedsRefresh);
    }
    let mut old = active_features(before, perspective)?;
    let mut new = active_features(after, perspective)?;
    old.sort_unstable();
    new.sort_unstable();

    let (mut removed, mut added) = (Vec::new(), Vec::new());
    let (mut i, mut j) = (0, 0);
    while i < old.len() || j < new.len() {
        match (old.get(i), new.get(j)) {
            (Some(a), Some(b)) if a == b => {
                i += 1;
                j += 1;
            }
            (Some(a), Some(b)) if a < b => {
                removed.push(*a);
                i += 1;
            }
            (Some(_), Some(b)) => {
                added.push(*b);
                j += 1;
            }
            (Some(a), None) => {
                removed.push(*a);
                i += 1;
            }
            (None, Some(b)) => {
                added.push(*b);
                j += 1;
            }
            (None, None) => break,
        }
    }
    feature_delta_i16(acc, weights, &removed, &added).map_err(WireError::Accumulator)?;
    Ok(Update::Applied {
        removed: removed.len(),
        added: added.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::WHITE;

    /// A small synthetic table: column f holds `f as i16` in every lane, so an
    /// accumulator lane equals bias + the sum of the active indices (wrapping).
    fn table(dim: usize) -> Vec<i16> {
        (0..DIMENSIONS as usize)
            .flat_map(|f| std::iter::repeat_n(f as i16, dim))
            .collect()
    }

    fn start() -> Vec<(u8, u8)> {
        // Kings on e1/e8, a white pawn on e2, a black knight on g8.
        vec![(4, 6), (60, 14), (12, 1), (62, 10)]
    }

    #[test]
    fn update_equals_refresh_for_a_non_king_move() {
        let dim = 32;
        let (bias, weights) = (vec![3i16; dim], table(dim));
        let before = start();
        let mut after = before.clone();
        after[2] = (28, 1); // e2-e4
        for persp in [WHITE, BLACK] {
            let mut acc = vec![0i16; dim];
            refresh(&mut acc, &bias, &weights, &before, persp).unwrap();
            assert_eq!(
                update(&mut acc, &weights, &before, &after, persp).unwrap(),
                Update::Applied {
                    removed: 1,
                    added: 1
                }
            );
            let mut fresh = vec![0i16; dim];
            refresh(&mut fresh, &bias, &weights, &after, persp).unwrap();
            assert_eq!(acc, fresh, "perspective {persp}");
        }
    }

    #[test]
    fn a_capture_removes_two_features_and_adds_one() {
        let dim = 32;
        let weights = table(dim);
        let before = vec![(4, 6), (60, 14), (28, 1), (35, 9)]; // Pe4, pd5
        let after = vec![(4, 6), (60, 14), (35, 1)]; // exd5
        let mut acc = vec![0i16; dim];
        refresh(&mut acc, &vec![0; dim], &weights, &before, WHITE).unwrap();
        assert_eq!(
            update(&mut acc, &weights, &before, &after, WHITE).unwrap(),
            Update::Applied {
                removed: 2,
                added: 1
            }
        );
    }

    #[test]
    fn an_own_king_move_asks_for_a_refresh_and_writes_nothing() {
        let dim = 32;
        let weights = table(dim);
        let before = start();
        let mut after = before.clone();
        after[0] = (5, 6); // Ke1-f1
        let mut acc = vec![0i16; dim];
        refresh(&mut acc, &vec![0; dim], &weights, &before, WHITE).unwrap();
        let snapshot = acc.clone();
        assert_eq!(
            update(&mut acc, &weights, &before, &after, WHITE).unwrap(),
            Update::NeedsRefresh
        );
        assert_eq!(acc, snapshot);
        // The opponent's perspective keeps its own king, so it can still update.
        let mut theirs = vec![0i16; dim];
        refresh(&mut theirs, &vec![0; dim], &weights, &before, BLACK).unwrap();
        assert!(matches!(
            update(&mut theirs, &weights, &before, &after, BLACK).unwrap(),
            Update::Applied { .. }
        ));
    }

    #[test]
    fn bad_positions_and_tables_are_refused() {
        let dim = 32;
        let weights = table(dim);
        let mut acc = vec![9i16; dim];
        let no_king = vec![(12u8, 1u8)];
        assert_eq!(
            refresh(&mut acc, &vec![0; dim], &weights, &no_king, WHITE),
            Err(WireError::OwnKing { found: 0 })
        );
        let two_kings = vec![(4, 6), (5, 6), (60, 14)];
        assert_eq!(
            active_features(&two_kings, WHITE),
            Err(WireError::OwnKing { found: 2 })
        );
        let bad_piece = vec![(4, 6), (60, 14), (12, 7)];
        assert_eq!(
            active_features(&bad_piece, WHITE),
            Err(WireError::Piece {
                square: 12,
                piece: 7
            })
        );
        assert_eq!(
            refresh(
                &mut acc,
                &vec![0; dim],
                &weights[..dim * 10],
                &start(),
                WHITE
            ),
            Err(WireError::WeightsRows { rows: 10 })
        );
        assert_eq!(active_features(&start(), 2), Err(WireError::Perspective(2)));
        assert!(acc.iter().all(|&v| v == 9), "a refused call must not write");
    }
}
