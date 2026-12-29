//! Global id → `(tile ordinal, local)` as a Cartesian address, for placing many
//! ids at once.
//!
//! [`MapTable::locate`] asks every listed tile whether it holds the id, so
//! placing one id costs one search per tile. [`Places`] is the same answer laid
//! out by the id itself: an id is the cell `(x, y)` with `y` its lowest byte and
//! `x` the bytes above, counted from the lowest one present. A read is two array
//! reads, whatever the number of tiles, and compares no key.
//!
//! ```text
//! id ──► x = (id >> 8) − first ──► rows[x] ──► cells[row · 256 + y] ──► (ordinal, local)
//!        y =  id & 255               0 = no id in this row
//! ```
//!
//! Rows no id falls in are not stored. A plane costs 1 KiB per stored row and
//! 4 bytes per row of the span, so it needs ids that lie close together, as
//! dictionary codes and row numbers do. Ids spread wider are refused
//! ([`PlacesRefusal::Sparse`]); [`MapTable::locate`] answers for them.
//!
//! A plane holds the layout of one frame. It is built, read and dropped by one
//! batch; nothing refreshes it.

use super::{Frame, LocateRefusal, MapRead, MapTable, TileId};

/// Rows a span may have: a 4 MiB directory.
const MAX_SPAN: u64 = 1 << 20;
/// Stored rows per listed tile: at worst 16 KiB for one tile's 256 ids.
const MAX_ROWS_PER_TILE: usize = 16;

/// Why no plane was built.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlacesRefusal {
    /// A listed tile could not be read under the frame.
    Read(MapRead),
    /// The ids lie too far apart to be addressed by their own value.
    Sparse,
}

/// A cell: no id, an id of two listed tiles, or `ordinal · 256 + local + 1`.
const EMPTY: u32 = 0;
const TWICE: u32 = u32::MAX;

/// Where the ids of some listed tiles lie, addressed by the ids themselves.
#[derive(Clone, Debug)]
pub struct Places {
    first: u64,
    /// Per `x`, its stored row plus one; 0 for a row without an id.
    rows: Vec<u32>,
    cells: Vec<[u32; 256]>,
}

impl MapTable {
    /// Lays out the ids of the listed `tiles` under `frame`, so that
    /// [`Places::locate`] answers as [`MapTable::locate`] does for the same
    /// frame and list.
    ///
    /// Reads every id once. Worth it from about ten ids to place.
    ///
    /// ```
    /// use lance_graph_dt64::dr::{LocalMap, MapTable, Width};
    ///
    /// let mut table = MapTable::new(1, 1);
    /// let map = |ids: &[u64]| Some(LocalMap::prepare(Width::W256, ids).unwrap());
    /// table.advance(1, 1, vec![(7, map(&[500, 20])), (8, map(&[21]))]);
    /// let frame = table.seal();
    /// let places = table.places(&frame, &[7, 8]).unwrap();
    /// assert_eq!(places.locate(20), Ok((0, 1)));
    /// assert_eq!(places.locate(21), Ok((1, 0)));
    /// ```
    pub fn places(&self, frame: &Frame, tiles: &[TileId]) -> Result<Places, PlacesRefusal> {
        let views = tiles
            .iter()
            .map(|&t| self.map(frame, t).map_err(PlacesRefusal::Read))
            .collect::<Result<Vec<_>, _>>()?;
        // `ordinal · 256 + local + 1` must stay below TWICE.
        if tiles.len() >= 1 << 24 {
            return Err(PlacesRefusal::Sparse);
        }
        let ids = || views.iter().flat_map(|v| v.globals());
        let (Some(low), Some(high)) = (ids().min(), ids().max()) else {
            return Ok(Places {
                first: 0,
                rows: Vec::new(),
                cells: Vec::new(),
            });
        };
        let first = low >> 8;
        let span = (high >> 8) - first + 1;
        if span > MAX_SPAN {
            return Err(PlacesRefusal::Sparse);
        }
        let mut rows = vec![0u32; span as usize];
        let mut cells: Vec<[u32; 256]> = Vec::with_capacity(tiles.len());
        for (ordinal, view) in views.iter().enumerate() {
            for (local, &id) in view.globals().iter().enumerate() {
                let row = &mut rows[((id >> 8) - first) as usize];
                if *row == 0 {
                    if cells.len() == tiles.len() * MAX_ROWS_PER_TILE {
                        return Err(PlacesRefusal::Sparse);
                    }
                    cells.push([EMPTY; 256]);
                    *row = cells.len() as u32;
                }
                let cell = &mut cells[*row as usize - 1][(id & 255) as usize];
                *cell = if *cell == EMPTY {
                    (ordinal * 256 + local + 1) as u32
                } else {
                    TWICE
                };
            }
        }
        Ok(Places { first, rows, cells })
    }
}

impl Places {
    /// The listed tile that holds `global` and the id's local position there:
    /// what [`MapTable::locate`] returned for the plane's frame and tiles.
    ///
    /// # Errors
    ///
    /// [`LocateRefusal::Unmapped`] or [`LocateRefusal::Ambiguous`].
    #[inline]
    pub fn locate(&self, global: u64) -> Result<(u32, u8), LocateRefusal> {
        let x = (global >> 8).wrapping_sub(self.first);
        let row = usize::try_from(x).ok().and_then(|x| self.rows.get(x));
        let cell = match row {
            Some(&row) if row != 0 => self.cells[row as usize - 1][(global & 255) as usize],
            _ => EMPTY,
        };
        match cell {
            EMPTY => Err(LocateRefusal::Unmapped),
            TWICE => Err(LocateRefusal::Ambiguous),
            at => Ok(((at - 1) >> 8, (at - 1) as u8)),
        }
    }

    /// Bytes the plane holds.
    pub fn bytes(&self) -> usize {
        self.rows.len() * 4 + self.cells.len() * 1024
    }
}
