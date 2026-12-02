//! A thought table's deltas, addressed by W0 position and thin-provisioned.
//!
//! The ordinal is the address: four bytes, read high to low, select a shelf,
//! a page, a tile and a row (`256 × 256 × 256 × 256`). A page is one 64k
//! table (`256 × 256` rows, a rail's `u8:u8` address); a tile is 256 rows.
//! Nothing is reserved up front: a tile, its page and its shelf exist only
//! once a row in them holds a delta, and they go again when the last delta
//! in them does. The directory auto-expands, a shelf at a time, up to the
//! whole `u32` ordinal space (2^32 rows of 512 bytes, 2 TiB of address).
//!
//! Order is the position order. Iteration walks shelves, pages, tiles and
//! the tile's presence bits in ascending order, so it yields ordinals
//! ascending without a sort. Nothing here hashes.

use super::RowDelta;

const FAN: usize = 256;
const WORDS: usize = FAN / 64;

/// 256 rows: a presence bit and a delta per row.
struct Tile {
    present: [u64; WORDS],
    rows: [Option<RowDelta>; FAN],
}

impl Tile {
    fn new() -> Box<Self> {
        Box::new(Self {
            present: [0; WORDS],
            rows: [const { None }; FAN],
        })
    }

    fn is_empty(&self) -> bool {
        self.present.iter().all(|&w| w == 0)
    }
}

/// One 64k table: 256 tiles.
type Page = [Option<Box<Tile>>; FAN];
/// 256 pages: 16M rows.
type Shelf = [Option<Box<Page>>; FAN];

fn split(ord: u32) -> (usize, usize, usize, usize) {
    let [shelf, page, tile, row] = ord.to_be_bytes();
    (
        usize::from(shelf),
        usize::from(page),
        usize::from(tile),
        usize::from(row),
    )
}

fn join(shelf: usize, page: usize, tile: usize, row: usize) -> u32 {
    u32::from_be_bytes([shelf as u8, page as u8, tile as u8, row as u8])
}

/// The deltas of one thought table, by W0 ordinal.
#[derive(Default)]
pub(crate) struct PagedDeltas {
    /// Grows to the highest shelf touched; never past 256.
    shelves: Vec<Option<Box<Shelf>>>,
}

impl PagedDeltas {
    fn tile(&self, ord: u32) -> Option<(&Tile, usize)> {
        let (s, p, t, r) = split(ord);
        let tile = self.shelves.get(s)?.as_ref()?[p].as_ref()?[t].as_ref()?;
        Some((tile, r))
    }

    /// The delta at `ord`.
    pub(crate) fn get(&self, ord: u32) -> Option<&RowDelta> {
        let (tile, r) = self.tile(ord)?;
        tile.rows[r].as_ref()
    }

    /// Whether `ord` holds a delta.
    pub(crate) fn contains(&self, ord: u32) -> bool {
        self.tile(ord)
            .is_some_and(|(tile, r)| tile.present[r / 64] >> (r % 64) & 1 == 1)
    }

    /// Store `d` at `ord`, provisioning its tile, page and shelf if needed.
    pub(crate) fn insert(&mut self, ord: u32, d: RowDelta) {
        let (s, p, t, r) = split(ord);
        if self.shelves.len() <= s {
            self.shelves.resize_with(s + 1, || None);
        }
        let shelf = self.shelves[s].get_or_insert_with(|| Box::new([const { None }; FAN]));
        let page = shelf[p].get_or_insert_with(|| Box::new([const { None }; FAN]));
        let tile = page[t].get_or_insert_with(Tile::new);
        tile.present[r / 64] |= 1 << (r % 64);
        tile.rows[r] = Some(d);
    }

    /// Drop the delta at `ord`; release its tile, page and shelf once empty.
    pub(crate) fn remove(&mut self, ord: u32) {
        let (s, p, t, r) = split(ord);
        let Some(Some(shelf)) = self.shelves.get_mut(s) else {
            return;
        };
        let Some(page) = shelf[p].as_mut() else {
            return;
        };
        let Some(tile) = page[t].as_mut() else {
            return;
        };
        tile.present[r / 64] &= !(1 << (r % 64));
        tile.rows[r] = None;
        if tile.is_empty() {
            page[t] = None;
            if page.iter().all(Option::is_none) {
                shelf[p] = None;
                if shelf.iter().all(Option::is_none) {
                    self.shelves[s] = None;
                    while self.shelves.last().is_some_and(Option::is_none) {
                        self.shelves.pop();
                    }
                }
            }
        }
    }

    /// Every delta with its ordinal, in ascending position order.
    pub(crate) fn iter(&self) -> impl Iterator<Item = (u32, &RowDelta)> + '_ {
        self.shelves.iter().enumerate().flat_map(|(s, shelf)| {
            shelf.iter().flat_map(move |shelf| {
                shelf.iter().enumerate().flat_map(move |(p, page)| {
                    page.iter().flat_map(move |page| {
                        page.iter().enumerate().flat_map(move |(t, tile)| {
                            tile.iter().flat_map(move |tile| {
                                (0..WORDS).flat_map(move |w| {
                                    let mut bits = tile.present[w];
                                    std::iter::from_fn(move || {
                                        if bits == 0 {
                                            return None;
                                        }
                                        let b = bits.trailing_zeros() as usize;
                                        bits &= bits - 1;
                                        let r = w * 64 + b;
                                        tile.rows[r].as_ref().map(|d| (join(s, p, t, r), d))
                                    })
                                })
                            })
                        })
                    })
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
        let drop: Vec<u32> = {
            let mut drop = Vec::new();
            for (s, shelf) in self.shelves.iter_mut().enumerate() {
                let Some(shelf) = shelf else { continue };
                for (p, page) in shelf.iter_mut().enumerate() {
                    let Some(page) = page else { continue };
                    for (t, tile) in page.iter_mut().enumerate() {
                        let Some(tile) = tile else { continue };
                        for (r, row) in tile.rows.iter_mut().enumerate() {
                            if let Some(d) = row
                                && !f(d)
                            {
                                drop.push(join(s, p, t, r));
                            }
                        }
                    }
                }
            }
            drop
        };
        for ord in drop {
            self.remove(ord);
        }
    }

    /// Tiles provisioned: the thin-provisioning claim, in 256-row units.
    #[cfg(test)]
    pub(crate) fn tiles(&self) -> usize {
        self.shelves
            .iter()
            .flatten()
            .flat_map(|s| s.iter().flatten())
            .flat_map(|p| p.iter().flatten())
            .count()
    }

    /// Shelves the directory has grown to.
    #[cfg(test)]
    pub(crate) fn shelf_span(&self) -> usize {
        self.shelves.len()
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

    /// FAILS IF: iteration is not ascending by position, a write outside the
    /// touched tiles provisions anything, or an emptied tile, page or shelf
    /// stays provisioned.
    #[test]
    fn position_order_and_thin_provisioning() {
        let mut m = PagedDeltas::default();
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
        // tile each in page 1, shelf 3 and shelf 0xFF.
        assert_eq!(m.tiles(), 6);
        assert_eq!(m.shelf_span(), 256, "the directory grew to the top shelf");

        // Releasing the top shelf's only delta shrinks the directory back.
        m.remove(0xFFFF_FFFF);
        assert_eq!(m.shelf_span(), 4);
        // Emptying a shared tile releases it only when its last row goes.
        m.remove(4);
        assert_eq!(m.tiles(), 5);
        m.remove(5);
        assert_eq!(m.tiles(), 4);
        // Removing something absent changes nothing.
        m.remove(0x0200_0000);
        m.remove(7);
        assert_eq!(m.tiles(), 4);

        m.retain(|_| false);
        assert_eq!(m.tiles(), 0);
        assert_eq!(m.shelf_span(), 0);
        assert_eq!(m.iter().count(), 0);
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
}
