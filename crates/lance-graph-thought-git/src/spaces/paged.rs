//! A thought table's deltas, addressed by W0 position: reserve, don't claim.
//!
//! The ordinal is the address. Its four bytes, read high to low, select a
//! shelf, a page, a tile and a row (`256 × 256 × 256 × 256`, the whole `u32`
//! space: 2^32 rows of 512 bytes, 2 TiB of address). A page is one 64k table
//! (`256 × 256` rows, a rail's `u8:u8` address); a tile is 256 rows.
//!
//! Every level is the same [`Level`]: a 256-bit presence plane and the
//! children whose bit is set, packed in position order and found by rank
//! (the popcount below the position), as a [`RowDelta`] packs its slot
//! words. The plane RESERVES all 256 positions for 32 bytes; a child is
//! CLAIMED only when a write reaches it, and released when its last delta
//! goes. A row slot is claimed only for a row that holds a delta, so a tile
//! costs what its written rows cost, never 256 rows.
//!
//! Writes are sparse (only rows that differ from W0 are held) and reads
//! merge on read (`base XOR delta`, in `spaces.rs`). Order is the position
//! order: iteration walks set bits ascending at every level, so ordinals
//! come out ascending without a sort. Nothing here hashes.

use super::RowDelta;

const WORDS: usize = 4;

/// 256 positions: a presence plane and the present children, by rank.
struct Level<T> {
    present: [u64; WORDS],
    kids: Vec<T>,
}

impl<T> Default for Level<T> {
    fn default() -> Self {
        Self {
            present: [0; WORDS],
            kids: Vec::new(),
        }
    }
}

impl<T> Level<T> {
    fn has(&self, i: u8) -> bool {
        self.present[usize::from(i) / 64] >> (i % 64) & 1 == 1
    }

    /// The number of present positions below `i`: the child's index.
    fn rank(&self, i: u8) -> usize {
        let (w, b) = (usize::from(i) / 64, u32::from(i % 64));
        let below: u32 = self.present[..w].iter().map(|x| x.count_ones()).sum();
        (below + (self.present[w] & ((1u64 << b) - 1)).count_ones()) as usize
    }

    fn get(&self, i: u8) -> Option<&T> {
        self.has(i).then(|| &self.kids[self.rank(i)])
    }

    fn get_mut(&mut self, i: u8) -> Option<&mut T> {
        if !self.has(i) {
            return None;
        }
        let k = self.rank(i);
        Some(&mut self.kids[k])
    }

    /// The child at `i`, claimed with `make` if the position was only
    /// reserved.
    fn claim(&mut self, i: u8, make: impl FnOnce() -> T) -> &mut T {
        let k = self.rank(i);
        if !self.has(i) {
            self.kids.insert(k, make());
            self.present[usize::from(i) / 64] |= 1 << (i % 64);
        }
        &mut self.kids[k]
    }

    /// Release the child at `i`; the position stays reserved.
    fn release(&mut self, i: u8) {
        if self.has(i) {
            let k = self.rank(i);
            self.kids.remove(k);
            self.present[usize::from(i) / 64] &= !(1 << (i % 64));
        }
    }

    fn is_empty(&self) -> bool {
        self.kids.is_empty()
    }

    /// Keep the children `f` keeps, in place; a dropped child's position
    /// goes back to reserved. No allocation.
    fn retain(&mut self, mut f: impl FnMut(&mut T) -> bool) {
        let mut pos = [0u8; 256];
        for (slot, (i, _)) in pos.iter_mut().zip(self.iter()) {
            *slot = i;
        }
        let mut k = 0;
        let present = &mut self.present;
        self.kids.retain_mut(|kid| {
            let i = pos[k];
            k += 1;
            let keep = f(kid);
            if !keep {
                present[usize::from(i) / 64] &= !(1 << (i % 64));
            }
            keep
        });
    }

    /// Present children with their position, ascending.
    fn iter(&self) -> impl Iterator<Item = (u8, &T)> + '_ {
        let positions = (0..WORDS).flat_map(move |w| {
            let mut bits = self.present[w];
            std::iter::from_fn(move || {
                (bits != 0).then(|| {
                    let b = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    (w * 64 + b) as u8
                })
            })
        });
        positions.zip(self.kids.iter())
    }
}

type Tile = Level<RowDelta>;
type Page = Level<Tile>;
type Shelf = Level<Page>;

/// The deltas of one thought table, by W0 ordinal.
#[derive(Default)]
pub(crate) struct PagedDeltas {
    shelves: Level<Shelf>,
}

impl PagedDeltas {
    /// The delta at `ord`.
    pub(crate) fn get(&self, ord: u32) -> Option<&RowDelta> {
        let [s, p, t, r] = ord.to_be_bytes();
        self.shelves.get(s)?.get(p)?.get(t)?.get(r)
    }

    /// Whether `ord` holds a delta.
    pub(crate) fn contains(&self, ord: u32) -> bool {
        self.get(ord).is_some()
    }

    /// Store `d` at `ord`, claiming the path to it where only reserved.
    pub(crate) fn insert(&mut self, ord: u32, d: RowDelta) {
        let [s, p, t, r] = ord.to_be_bytes();
        let tile = self
            .shelves
            .claim(s, Shelf::default)
            .claim(p, Page::default)
            .claim(t, Tile::default);
        *tile.claim(r, || RowDelta {
            slots: 0,
            words: Vec::new(),
        }) = d;
    }

    /// Drop the delta at `ord`, releasing each level that empties.
    pub(crate) fn remove(&mut self, ord: u32) {
        let [s, p, t, r] = ord.to_be_bytes();
        let Some(shelf) = self.shelves.get_mut(s) else {
            return;
        };
        let Some(page) = shelf.get_mut(p) else {
            return;
        };
        let Some(tile) = page.get_mut(t) else {
            return;
        };
        tile.release(r);
        if tile.is_empty() {
            page.release(t);
            if page.is_empty() {
                shelf.release(p);
                if shelf.is_empty() {
                    self.shelves.release(s);
                }
            }
        }
    }

    /// Every delta with its ordinal, in ascending position order.
    pub(crate) fn iter(&self) -> impl Iterator<Item = (u32, &RowDelta)> + '_ {
        self.shelves.iter().flat_map(|(s, shelf)| {
            shelf.iter().flat_map(move |(p, page)| {
                page.iter().flat_map(move |(t, tile)| {
                    tile.iter()
                        .map(move |(r, d)| (u32::from_be_bytes([s, p, t, r]), d))
                })
            })
        })
    }

    /// Every delta, in ascending position order.
    pub(crate) fn values(&self) -> impl Iterator<Item = &RowDelta> + '_ {
        self.iter().map(|(_, d)| d)
    }

    /// Keep only the deltas `f` keeps; `f` may rewrite a kept delta.
    pub(crate) fn retain(&mut self, mut f: impl FnMut(&mut RowDelta) -> bool) {
        self.shelves.retain(|shelf| {
            shelf.retain(|page| {
                page.retain(|tile| {
                    tile.retain(&mut f);
                    !tile.is_empty()
                });
                !page.is_empty()
            });
            !shelf.is_empty()
        });
    }

    /// Claimed tiles and claimed rows: what the writes actually cost.
    #[cfg(test)]
    pub(crate) fn claimed(&self) -> (usize, usize) {
        let tiles = self
            .shelves
            .kids
            .iter()
            .flat_map(|s| &s.kids)
            .map(|p| p.kids.len())
            .sum();
        (tiles, self.iter().count())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(x: u8) -> RowDelta {
        RowDelta {
            slots: 1 << 3,
            words: vec![[x; 16]],
        }
    }

    /// FAILS IF: iteration is not ascending by position, a write claims more
    /// than its path and its row, or an emptied level stays claimed.
    #[test]
    fn position_order_reserve_dont_claim() {
        let mut m = PagedDeltas::default();
        assert_eq!(
            m.claimed(),
            (0, 0),
            "the whole space is reserved, nothing claimed"
        );
        // Out of order, across tiles, pages and shelves.
        let ords = [
            0x0300_0001,
            0x0000_FF00,
            5,
            0x0001_0000,
            0x0000_0101,
            4,
            0xFFFF_FFFF,
        ];
        for (i, &o) in ords.iter().enumerate() {
            m.insert(o, d(i as u8 + 1));
        }
        let got: Vec<u32> = m.iter().map(|(o, _)| o).collect();
        let mut want = ords.to_vec();
        want.sort_unstable();
        assert_eq!(got, want, "position order without a sort");
        for (i, &o) in ords.iter().enumerate() {
            assert_eq!(m.get(o), Some(&d(i as u8 + 1)));
            assert!(m.contains(o));
        }
        assert!(!m.contains(6) && m.get(6).is_none());
        // 4 and 5 share tile 0; 0x0101 is tile 1; 0xFF00 tile 0xFF; then one
        // tile each in page 1, shelf 3 and shelf 0xFF. Seven rows claimed,
        // not 6 × 256.
        assert_eq!(m.claimed(), (6, 7));

        // Overwriting a row claims nothing new.
        m.insert(5, d(99));
        assert_eq!(m.claimed(), (6, 7));
        assert_eq!(m.get(5), Some(&d(99)));

        m.remove(0xFFFF_FFFF);
        m.remove(4);
        assert_eq!(m.claimed(), (5, 5), "tile 0 still holds row 5");
        m.remove(5);
        assert_eq!(m.claimed(), (4, 4));
        // Removing something only reserved changes nothing.
        m.remove(0x0200_0000);
        m.remove(7);
        assert_eq!(m.claimed(), (4, 4));

        m.retain(|_| false);
        assert_eq!(m.claimed(), (0, 0));
        assert!(m.shelves.is_empty());
    }

    /// FAILS IF: `retain` keeps what it should drop, or loses a rewrite.
    #[test]
    fn retain_rewrites_and_releases() {
        let mut m = PagedDeltas::default();
        for o in [1u32, 2, 300, 70_000] {
            m.insert(o, d(o as u8));
        }
        m.retain(|x| {
            if x.words[0][0] == 2 {
                return false;
            }
            x.words[0] = [9; 16];
            true
        });
        let got: Vec<(u32, u8)> = m.iter().map(|(o, x)| (o, x.words[0][0])).collect();
        assert_eq!(got, [(1, 9), (300, 9), (70_000, 9)]);
    }

    /// FAILS IF: rank-packed children drift from their positions when a
    /// claim lands below existing ones (the insert-at-rank path).
    #[test]
    fn claims_below_existing_children_keep_positions() {
        let mut m = PagedDeltas::default();
        for o in (0..256u32).rev() {
            m.insert(o, d(o as u8));
        }
        assert!(m.iter().all(|(o, x)| x.words[0][0] == o as u8));
        assert_eq!(m.claimed(), (1, 256));
    }
}
