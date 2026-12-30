//! Global id → `(tile ordinal, local)` for many ids of one frame, read from the
//! tiles' own maps.
//!
//! [`MapTable::locate`] resolves every listed tile again for every id and
//! searches each one. [`Listed`] resolves the tiles once and keeps only the
//! borrowed [`TileMap`]s with the lowest and highest id of each. Where the
//! tiles' ranges follow one another, an id is its own address:
//!
//! ```text
//! id ──► x = (id − lowest id) >> 8 ──► tile x      its range must hold id
//!        y =  id − lowest id of x ──► globals[y]   must be id
//! ```
//!
//! The map confirms the address, so a wrong guess costs a binary search and
//! never a wrong answer. No id and no position is stored a second time.

use super::{Frame, LocateRefusal, MapRead, MapTable, TileId, TileMap};

#[derive(Clone, Copy, Debug)]
struct Lens<'t> {
    map: TileMap<'t>,
    low: u64,
    high: u64,
}

impl Lens<'_> {
    fn holds(&self, global: u64) -> bool {
        self.low <= global && global <= self.high
    }

    #[inline]
    fn local(&self, global: u64) -> Option<u8> {
        // Ids laid down in rising order without gaps sit at their distance
        // from the lowest one.
        match u8::try_from(global.wrapping_sub(self.low)) {
            Ok(y) if self.map.global(y) == Some(global) => Some(y),
            _ => self.map.local(global).ok(),
        }
    }
}

/// The maps of some listed tiles, borrowed at one frame. Built by
/// [`MapTable::listed`].
#[derive(Clone, Debug)]
pub struct Listed<'t> {
    tiles: Vec<Lens<'t>>,
    /// Each range ends before the next begins, so at most one holds an id.
    rising: bool,
}

impl MapTable {
    /// Borrows the maps of `tiles` under `frame`, so that [`Listed::locate`]
    /// answers as [`MapTable::locate`] does for the same frame and list.
    ///
    /// Costs about what one `locate` costs.
    ///
    /// # Errors
    ///
    /// The first tile that cannot be read under the frame.
    ///
    /// ```
    /// use lance_graph_dt64::dr::{LocalMap, MapTable, Width};
    ///
    /// let mut table = MapTable::new(1, 1);
    /// let map = |ids: &[u64]| Some(LocalMap::prepare(Width::W256, ids).unwrap());
    /// table.advance(1, 1, vec![(7, map(&[500, 20])), (8, map(&[21]))]);
    /// let frame = table.seal();
    /// let listed = table.listed(&frame, &[7, 8]).unwrap();
    /// assert_eq!(listed.locate(20), Ok((0, 1)));
    /// assert_eq!(listed.locate(21), Ok((1, 0)));
    /// ```
    pub fn listed(&self, frame: &Frame, tiles: &[TileId]) -> Result<Listed<'_>, MapRead> {
        let tiles = tiles
            .iter()
            .map(|&tile| {
                let map = self.map(frame, tile)?;
                let (low, high) = map.bounds().unwrap_or((0, 0));
                Ok(Lens { map, low, high })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let rising = tiles.windows(2).all(|w| w[0].high < w[1].low);
        Ok(Listed { tiles, rising })
    }
}

impl Listed<'_> {
    /// The listed tile that holds `global` and the id's local position there.
    ///
    /// Tiles whose ranges overlap are each asked, because an id two of them
    /// hold is refused.
    ///
    /// # Errors
    ///
    /// [`LocateRefusal::Unmapped`] or [`LocateRefusal::Ambiguous`].
    #[inline]
    pub fn locate(&self, global: u64) -> Result<(u32, u8), LocateRefusal> {
        let at = |ordinal: usize, local: u8| {
            u32::try_from(ordinal)
                .map(|ordinal| (ordinal, local))
                .map_err(|_| LocateRefusal::Ambiguous)
        };
        if self.rising {
            let x = self.tile_of(global).ok_or(LocateRefusal::Unmapped)?;
            let local = self.tiles[x].local(global);
            return at(x, local.ok_or(LocateRefusal::Unmapped)?);
        }
        let mut found = None;
        for (ordinal, tile) in self.tiles.iter().enumerate() {
            if !tile.holds(global) {
                continue;
            }
            if let Some(local) = tile.local(global) {
                if found.is_some() {
                    return Err(LocateRefusal::Ambiguous);
                }
                found = Some(at(ordinal, local)?);
            }
        }
        found.ok_or(LocateRefusal::Unmapped)
    }

    /// The one tile whose range holds `global`, where the ranges rise.
    #[inline]
    fn tile_of(&self, global: u64) -> Option<usize> {
        let past = global.checked_sub(self.tiles.first()?.low)?;
        let x = usize::try_from(past >> 8).unwrap_or(usize::MAX);
        if self.tiles.get(x).is_some_and(|t| t.holds(global)) {
            return Some(x);
        }
        let x = self.tiles.partition_point(|t| t.low <= global) - 1;
        self.tiles[x].holds(global).then_some(x)
    }
}
