//! How often each pair of a relation occurs, as bit planes beside its
//! presence plane (D-XCPU-1H).
//!
//! Plane `i` holds bit `i` of every pair's multiplicity at the pair's own
//! `(x, y)` address, in both directions, laid out as the presence plane is.
//! The rows at `x` whose other end is in a mask are then
//! `Σ_i 2^i · popcount(plane_i[x] ∧ mask)`: an AND and a popcount per plane,
//! and no counter is read.

use lance_graph_dt64::dr::PairDir;
use ndarray::simd::U64x4;

/// Words per row: one tile, as the bodies read it.
pub(super) const ROW_WORDS: usize = 4;
/// Rows per direction.
pub(super) const ROWS: usize = ROW_WORDS * 64;
/// Words of one direction of one plane.
const SIDE: usize = ROWS * ROW_WORDS;

/// The multiplicities of one relation over one tile. Holds no plane when no
/// pair repeats: every multiplicity is then the presence bit itself.
pub(super) struct CountPlanes {
    /// `2 · SIDE` words per plane: forward rows, then backward rows.
    words: Vec<u64>,
}

/// Word and bit of `(x, y)` in a plane's forward rows.
fn forward(x: u32, y: u32) -> (usize, u64) {
    (x as usize * ROW_WORDS + y as usize / 64, 1 << (y % 64))
}

/// Word and bit of `(x, y)` in a plane's backward rows.
fn backward(x: u32, y: u32) -> (usize, u64) {
    let (at, bit) = forward(y, x);
    (SIDE + at, bit)
}

/// Add one at an address: a carry leaves a 0 behind and moves to the next
/// plane, which is reserved when the last one overflows.
fn add(words: &mut Vec<u64>, (mut at, bit): (usize, u64)) {
    loop {
        if words.len() <= at {
            words.resize(words.len() + 2 * SIDE, 0);
        }
        words[at] ^= bit;
        if words[at] & bit != 0 {
            break;
        }
        at += 2 * SIDE;
    }
}

impl CountPlanes {
    /// Count `pairs`, of which `distinct` are different. As many planes as
    /// the largest multiplicity has bits, so nothing overflows; the vector
    /// grows only here.
    pub(super) fn count(pairs: impl ExactSizeIterator<Item = (u32, u32)>, distinct: u64) -> Self {
        let mut words: Vec<u64> = Vec::new();
        if pairs.len() as u64 != distinct {
            for (x, y) in pairs {
                add(&mut words, forward(x, y));
            }
            for plane in words.as_chunks_mut::<{ 2 * SIDE }>().0 {
                let (fwd, bwd) = plane.split_at_mut(SIDE);
                for (x, row) in fwd.as_chunks::<ROW_WORDS>().0.iter().enumerate() {
                    for (wi, &word) in row.iter().enumerate() {
                        let mut bits = word;
                        while bits != 0 {
                            let y = wi * 64 + bits.trailing_zeros() as usize;
                            bwd[y * ROW_WORDS + x / 64] |= 1 << (x % 64);
                            bits &= bits - 1;
                        }
                    }
                }
            }
        }
        Self { words }
    }

    /// One direction's rows of every plane, lowest bit first; `presence`,
    /// that direction of the presence plane, when no pair repeats.
    pub(super) fn planes<'a>(
        &'a self,
        presence: &'a [u64],
        dir: PairDir,
    ) -> impl Iterator<Item = &'a [u64]> + 'a {
        let at = match dir {
            PairDir::Forward => 0,
            PairDir::Backward => SIDE,
        };
        let single = self.words.is_empty().then_some(presence);
        let counted = self.words.as_chunks::<{ 2 * SIDE }>().0.iter();
        single
            .into_iter()
            .chain(counted.map(move |p| &p[at..at + SIDE]))
    }

    /// The multiplicity of a pair that is present.
    pub(super) fn at(&self, x: u32, y: u32) -> u64 {
        if self.words.is_empty() {
            return 1;
        }
        let (at, bit) = forward(x, y);
        let planes = self.words.as_chunks::<{ 2 * SIDE }>().0.iter();
        planes
            .enumerate()
            .map(|(i, p)| u64::from(p[at] & bit != 0) << i)
            .sum()
    }

    /// One more of a pair that was absent.
    pub(super) fn add_new(&mut self, x: u32, y: u32) {
        // Without planes the presence bit is the count.
        if !self.words.is_empty() {
            add(&mut self.words, forward(x, y));
            add(&mut self.words, backward(x, y));
        }
    }

    /// One more of a pair that is present. `presence` is the presence plane
    /// before the change, forward and backward: the first repeat of the
    /// relation makes it plane 0, the only time a change reserves planes
    /// except when a multiplicity reaches a new power of two.
    pub(super) fn add_repeat(&mut self, x: u32, y: u32, presence: [&[u64]; 2]) {
        if self.words.is_empty() {
            self.words.reserve_exact(4 * SIDE);
            for side in presence {
                self.words.extend_from_slice(side);
            }
        }
        add(&mut self.words, forward(x, y));
        add(&mut self.words, backward(x, y));
    }

    /// One less of a pair that is present.
    pub(super) fn retire(&mut self, x: u32, y: u32) {
        for (at, bit) in [forward(x, y), backward(x, y)] {
            // A borrow leaves a 1 behind and moves to the next plane; the
            // pair is present, so it ends inside the planes there are.
            for plane in self.words.as_chunks_mut::<{ 2 * SIDE }>().0 {
                plane[at] ^= bit;
                if plane[at] & bit == 0 {
                    break;
                }
            }
        }
    }

    /// Planes held besides the presence plane.
    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.words.len() / (2 * SIDE)
    }
}

/// `m` at the row width; a set stored before the map grew is shorter.
pub(super) fn row_of(m: &[u64]) -> U64x4 {
    let mut a = [0u64; ROW_WORDS];
    a[..m.len()].copy_from_slice(m);
    U64x4::from_array(a)
}

/// Add to `out[p]` the rows at `p` whose other end is in `mask_at(p)`, for
/// one plane of weight `2^bit`.
pub(super) fn add_masked(
    out: &mut [i64],
    rows: &[u64],
    bit: usize,
    mask_at: impl Fn(usize) -> U64x4,
) {
    for (p, (c, row)) in out
        .iter_mut()
        .zip(rows.as_chunks::<ROW_WORDS>().0)
        .enumerate()
    {
        let hits = (U64x4::from_array(*row) & mask_at(p)).popcnt().reduce_sum();
        *c += (hits << bit) as i64;
    }
}

/// Add to `out[p]` the multiplicity of `(v, p)`, read from `v`'s own row of
/// one plane of weight `2^bit`.
pub(super) fn add_row(out: &mut [i64], rows: &[u64], bit: usize, v: usize) {
    for (wi, &word) in rows[v * ROW_WORDS..(v + 1) * ROW_WORDS].iter().enumerate() {
        let mut bits = word;
        while bits != 0 {
            out[wi * 64 + bits.trailing_zeros() as usize] += 1 << bit;
            bits &= bits - 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(c: &CountPlanes, presence: &[u64], dir: PairDir, a: usize, b: usize) -> u64 {
        c.planes(presence, dir)
            .enumerate()
            .map(|(i, p)| (p[a * ROW_WORDS + b / 64] >> (b % 64) & 1) << i)
            .sum()
    }

    /// FAILS IF: a carry is lost or left standing at a power of two, a plane
    /// is missing, or the backward planes disagree with the forward ones.
    /// The pairs sit at the corners and at a word boundary, interleaved.
    #[test]
    fn multiplicities_around_powers_of_two() {
        let want = [
            ((0, 0), 1u64),
            ((255, 255), 2),
            ((0, 255), 3),
            ((255, 0), 4),
            ((63, 64), 7),
            ((64, 63), 8),
            ((7, 9), 1000),
        ];
        let mut pairs = Vec::new();
        for round in 0..1000 {
            pairs.extend(want.iter().filter(|w| round < w.1).map(|w| w.0));
        }
        let c = CountPlanes::count(pairs.iter().copied(), want.len() as u64);
        assert_eq!(c.len(), 10, "1000 has ten bits");
        for ((x, y), n) in want {
            let (x, y) = (x as usize, y as usize);
            assert_eq!(at(&c, &[], PairDir::Forward, x, y), n, "({x}, {y})");
            assert_eq!(at(&c, &[], PairDir::Backward, y, x), n, "({x}, {y})");
        }
        let total: u64 = c
            .planes(&[], PairDir::Forward)
            .enumerate()
            .map(|(i, p)| p.iter().map(|w| u64::from(w.count_ones())).sum::<u64>() << i)
            .sum();
        assert_eq!(total, pairs.len() as u64, "nothing is counted elsewhere");
    }

    /// FAILS IF: a relation without a repeated pair builds planes of its own.
    #[test]
    fn distinct_pairs_need_no_plane() {
        let pairs = [(0u32, 1u32), (1, 2), (2, 0)];
        let c = CountPlanes::count(pairs.iter().copied(), 3);
        assert_eq!(c.len(), 0);
        let presence = [5u64; SIDE];
        let lent: Vec<_> = c.planes(&presence, PairDir::Backward).collect();
        assert_eq!(lent, [&presence[..]]);
    }
}
