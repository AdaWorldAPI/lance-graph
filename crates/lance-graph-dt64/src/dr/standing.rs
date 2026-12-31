//! The standing identity space: positions by law, versioned by its stop.
//!
//! Think of the dimension table of a star schema. Its keys are positions, its
//! rows are only ever added, and a query reads it as of a version. Here the key
//! IS the position, so there is no key column and no lookup:
//!
//! ```text
//! id   = page · 65,536 + row          page : row = u8 : u16
//! tile = id >> 8,  local = id & 255
//! an id takes part at version v  ⇔  id < stop(v)
//! ```
//!
//! - **Reserved, not claimed.** Every page is there from the start and costs
//!   nothing. Adding ids moves the stop.
//! - **Immutable.** No id ever changes its position, so every address handed
//!   out stays right under every later version.
//! - **Versioned.** All that is kept is one `(version, stop)` per extension. A
//!   frame reads the stop of its own version, so an old frame replays the old
//!   dimension exactly.
//!
//! Which cells hold a value is not said here. That is the presence plane beside
//! each lane, owned by the lane's source and applied as an AND mask.

use std::sync::OnceLock;

use super::{
    Axis, Frame, LocateRefusal, MapRead, MapTable, RouteVersion, TileId, TileMap, Width,
    COORDINATES_BASE,
};

/// Rows of a page: what a `u16` addresses.
pub const PAGE_ROWS: u32 = 1 << 16;
/// Pages a space can reserve: what a `u8` addresses.
pub const MAX_PAGES: u32 = 1 << 8;
const TILE_ROWS: u32 = 256;

/// The most tiles a space can reserve.
const MAX_TILES: u32 = MAX_PAGES * PAGE_ROWS / TILE_ROWS;

/// The written-out ids per tile, for [`written_out`] alone. A slice of ids has
/// to lie somewhere, and a [`TileMap`] is free to outlive its table, so what is
/// lent here stays for the whole process: 2 KiB per tile somebody asked for,
/// 128 MiB when every tile of all 256 pages was asked for. The cells themselves
/// are 1.5 MiB of zeroed memory, touched only where a tile is asked for.
static TILES: [OnceLock<Box<[u64]>>; MAX_TILES as usize] =
    [const { OnceLock::new() }; MAX_TILES as usize];

/// The ids of the tile starting at `first`, for callers that ask a slice of
/// [`TileMap::globals`]. Placing and naming never come here.
pub(super) fn written_out(first: u64) -> &'static [u64] {
    let rows = u64::from(TILE_ROWS);
    TILES[(first / rows) as usize].get_or_init(|| (first..first + rows).collect())
}

/// Why a standing space was not made or not extended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StandRefusal {
    /// No page, or more than [`MAX_PAGES`].
    Pages(u32),
    /// The stop lies past the reserved pages.
    PastReservation { stop: u32, reserved: u32 },
    /// The stop lies before the current one: ids are never taken back.
    Shrinks { stop: u32, current: u32 },
    /// The tile lies past the reserved pages.
    NoSuchTile(TileId),
    /// The table stores its maps and stands on no law.
    NotStanding,
}

#[derive(Debug)]
pub(super) struct Standing {
    /// The tiles reserved.
    axis: Axis,
    /// `(version, stop)`, append-only and in version order. The first
    /// extension is always here, also when it lets no id take part.
    stops: Vec<(RouteVersion, u32)>,
    /// Set for a table that stands where a stored one is expected
    /// ([`MapTable::standing_for`]): the coordinates revision the stored table
    /// has.
    as_stored: Option<u64>,
}

impl Standing {
    fn reserved(&self) -> u32 {
        self.axis.reserved() as u32
    }

    /// The first id of `tile`, and how many of its ids lie below `stop`.
    fn span(&self, tile: TileId, stop: u32) -> (u32, u32) {
        let rows = self.axis.tile.positions() as u32;
        let first = tile * rows;
        (first, stop.saturating_sub(first).min(rows))
    }

    /// Lets the ids below `stop` take part from `version` on.
    fn extend(&mut self, version: RouteVersion, stop: u32) {
        let old = self.stops.last().map(|&(_, stop)| stop);
        if old == Some(stop) {
            return;
        }
        if let Some(mut sum) = self.as_stored {
            // Only the tiles from the old stop on read differently.
            let from = old.map_or(0, |old| old / self.axis.tile.positions() as u32);
            for tile in from..self.axis.tiles {
                let term = |stop| {
                    let (first, len) = self.span(tile, stop);
                    let ids = (first..first + len).map(u64::from);
                    MapTable::digest_term(tile, super::fnv(ids))
                };
                sum = sum
                    .wrapping_sub(old.map_or(0, term))
                    .wrapping_add(term(stop));
            }
            self.as_stored = Some(sum);
        }
        self.stops.push((version, stop));
    }

    /// The events a stored table would have logged for `tile`: one per length
    /// it had. A table that is not asked to read as stored logs none.
    pub(super) fn events(&self, tile: TileId) -> usize {
        if self.as_stored.is_none() || tile >= self.axis.tiles {
            return 0;
        }
        let mut last = None;
        let lens = self.stops.iter().map(|&(_, stop)| self.span(tile, stop).1);
        lens.filter(|&len| last.replace(len) != Some(len)).count()
    }

    fn stop(&self) -> u32 {
        self.stops.last().map_or(0, |&(_, stop)| stop)
    }

    fn stop_at(&self, version: RouteVersion) -> u32 {
        match self.stops.last() {
            Some(&(v, stop)) if v <= version => stop,
            _ => {
                let seen = self.stops.partition_point(|&(v, _)| v <= version);
                seen.checked_sub(1).map_or(0, |i| self.stops[i].1)
            }
        }
    }

    /// The tiles there are at `version`: a stored table has none before its
    /// first map, a reservation is there from the start.
    fn tiles_at(&self, version: RouteVersion) -> u32 {
        let begun = self.stops.first().is_some_and(|&(v, _)| v <= version);
        if self.as_stored.is_some() && !begun {
            return 0;
        }
        self.axis.tiles
    }

    fn tile(&self, tile: TileId, stop: u32) -> Result<TileMap<'static>, MapRead> {
        if tile >= self.axis.tiles {
            return Err(MapRead::NoSuchTile(tile));
        }
        let (first, len) = self.span(tile, stop);
        let width = self.axis.tile;
        Ok(TileMap::by_law(width, u64::from(first), len as usize))
    }

    pub(super) fn view(
        &self,
        version: RouteVersion,
        tile: TileId,
    ) -> Result<TileMap<'static>, MapRead> {
        if tile >= self.tiles_at(version) {
            return Err(MapRead::NoSuchTile(tile));
        }
        self.tile(tile, self.stop_at(version))
    }

    /// The coordinates revision: the stored table's where one is expected, else
    /// it names the reservation and the stop.
    pub(super) fn coordinates(&self) -> u64 {
        self.as_stored.unwrap_or_else(|| {
            let pages = self.reserved() / PAGE_ROWS;
            super::fnv_ids(&[u64::from(pages), u64::from(self.stop())])
        })
    }

    /// Reads the whole list, as the stored maps do: a tile that is not
    /// reserved is refused, and so is an id whose tile is listed twice.
    pub(super) fn locate(
        &self,
        version: RouteVersion,
        tiles: &[TileId],
        global: u64,
    ) -> Result<(u32, u8), LocateRefusal> {
        let there = self.tiles_at(version);
        if let Some(&t) = tiles.iter().find(|&&t| t >= there) {
            return Err(LocateRefusal::Read(MapRead::NoSuchTile(t)));
        }
        let at = law_place(tiles, self.stop_at(version), global)?;
        let tile = tiles[at.0 as usize];
        if tiles.iter().filter(|&&t| t == tile).count() > 1 {
            return Err(LocateRefusal::Ambiguous);
        }
        Ok(at)
    }
}

/// [`MapTable::locate`] on a standing table, for a caller that has checked its
/// tile list once (every tile reserved, none twice) and has asked for the stop
/// of its frame ([`MapTable::stop`]). Computes; reads no table.
///
/// # Errors
///
/// [`LocateRefusal::Unmapped`]: at or past the stop, or in no listed tile.
pub fn law_place(tiles: &[TileId], stop: u32, id: u64) -> Result<(u32, u8), LocateRefusal> {
    if id >= u64::from(stop) {
        return Err(LocateRefusal::Unmapped);
    }
    let ordinal = law_ordinal(tiles, id).ok_or(LocateRefusal::Unmapped)?;
    Ok((ordinal, (id % u64::from(TILE_ROWS)) as u8))
}

/// Where the tile that the law gives `id` stands in `tiles`. Looked for first
/// where a list that counts up from its first tile has it. Says nothing of
/// whether the id takes part.
pub fn law_ordinal(tiles: &[TileId], id: u64) -> Option<u32> {
    let tile = TileId::try_from(id / u64::from(TILE_ROWS)).ok()?;
    let guess = tile.wrapping_sub(*tiles.first()?);
    if tiles.get(guess as usize) == Some(&tile) {
        return Some(guess);
    }
    u32::try_from(tiles.iter().position(|&t| t == tile)?).ok()
}

impl MapTable {
    /// A table whose positions follow from the ids, with `pages` pages of
    /// 65,536 rows reserved and no id taking part yet. It stores no map.
    ///
    /// ```
    /// use lance_graph_dt64::dr::{LocateRefusal, MapTable};
    ///
    /// let mut dim = MapTable::standing(1, 1, 2).unwrap();
    /// dim.extend_to(1, 1, 65_537).unwrap();
    /// let old = dim.seal();
    /// dim.extend_to(2, 1, 65_600).unwrap();
    ///
    /// // Page 1, row 0 is tile 256, local 0, now and at every later version.
    /// assert_eq!(dim.locate(&old, &[256], 65_536), Ok((0, 0)));
    /// // An id added later is not part of the older version.
    /// assert_eq!(dim.locate(&old, &[256], 65_537), Err(LocateRefusal::Unmapped));
    /// assert_eq!(dim.locate(&dim.seal(), &[256], 65_537), Ok((0, 1)));
    /// ```
    ///
    /// # Errors
    ///
    /// [`StandRefusal::Pages`].
    pub fn standing(source: u64, relation_map: u64, pages: u32) -> Result<Self, StandRefusal> {
        if pages == 0 || pages > MAX_PAGES {
            return Err(StandRefusal::Pages(pages));
        }
        let mut table = Self::new(source, relation_map);
        table.standing = Some(Standing {
            axis: Axis::new(Width::W256, pages * (PAGE_ROWS / TILE_ROWS)),
            stops: Vec::new(),
            as_stored: None,
        });
        let genesis = table.frames.version;
        table.advance_frames(genesis, source, relation_map);
        Ok(table)
    }

    /// A standing table with the ids `0..ids` taking part, for a caller whose
    /// readers know a table of stored maps. It reserves the tiles of
    /// [`Axis::for_survivors`] and nothing past them, and a reader finds in it
    /// what it found in the stored table: the tile width, the refusal of a tile
    /// that is not on the axis, the coordinates revision, and the generation
    /// and event counts. Only [`TileMap::lookups`] stays 0, since a law looks
    /// nothing up.
    ///
    /// # Errors
    ///
    /// [`StandRefusal::Pages`]: more ids than [`MAX_PAGES`] pages hold.
    pub fn standing_for(source: u64, relation_map: u64, ids: usize) -> Result<Self, StandRefusal> {
        let axis = Axis::for_survivors(ids);
        if axis.tiles > MAX_TILES {
            let pages = axis.tiles.div_ceil(PAGE_ROWS / TILE_ROWS);
            return Err(StandRefusal::Pages(pages));
        }
        let mut table = Self::new(source, relation_map);
        table.standing = Some(Standing {
            axis,
            stops: Vec::new(),
            as_stored: Some(COORDINATES_BASE),
        });
        // The axis reserves every one of `ids`, so this is not refused.
        table.extend_to(source, relation_map, ids as u32)?;
        Ok(table)
    }

    /// Lets the ids below `stop` take part, at a new version. No position
    /// changes and earlier frames keep their own stop.
    ///
    /// # Errors
    ///
    /// Any [`StandRefusal`]; nothing has changed then.
    pub fn extend_to(
        &mut self,
        source: u64,
        relation_map: u64,
        stop: u32,
    ) -> Result<RouteVersion, StandRefusal> {
        self.check_stop(stop)?;
        let version = self.frames.clock.tick();
        if let Some(s) = &mut self.standing {
            s.extend(version, stop);
        }
        self.advance_frames(version, source, relation_map);
        Ok(version)
    }

    /// `tile` as it will read once the table is extended to `stop`. Changes
    /// nothing, so a caller can check a batch before it extends the table.
    ///
    /// # Errors
    ///
    /// Any refusal of [`MapTable::extend_to`], or [`StandRefusal::NoSuchTile`].
    pub fn tile_to(&self, tile: TileId, stop: u32) -> Result<TileMap<'static>, StandRefusal> {
        let standing = self.check_stop(stop)?;
        standing
            .tile(tile, stop)
            .map_err(|_| StandRefusal::NoSuchTile(tile))
    }

    /// Whether positions follow from the ids.
    pub fn is_standing(&self) -> bool {
        self.standing.is_some()
    }

    /// The first id that takes no part under `frame`, `None` for a table that
    /// stores its maps.
    ///
    /// # Errors
    ///
    /// The frame is another table's.
    pub fn stop(&self, frame: &Frame) -> Result<Option<u32>, MapRead> {
        let version = self.frames.issued(frame).map_err(MapRead::Stale)?;
        Ok(self.standing.as_ref().map(|s| s.stop_at(version)))
    }

    fn check_stop(&self, stop: u32) -> Result<&Standing, StandRefusal> {
        let s = self.standing.as_ref().ok_or(StandRefusal::NotStanding)?;
        if stop > s.reserved() {
            return Err(StandRefusal::PastReservation {
                stop,
                reserved: s.reserved(),
            });
        }
        if stop < s.stop() {
            return Err(StandRefusal::Shrinks {
                stop,
                current: s.stop(),
            });
        }
        Ok(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn written() -> usize {
        TILES.iter().filter(|t| t.get().is_some()).count()
    }

    /// Everything a table does for itself follows the law. The one call that
    /// writes ids out is `globals`, and it writes only the tile it is asked for.
    /// The only test of this module that asks for a tile, so the counts are its.
    #[test]
    fn only_an_ask_for_the_slice_writes_ids_out() {
        let mut dim = MapTable::standing(1, 1, MAX_PAGES).unwrap();
        dim.extend_to(1, 1, 700).unwrap();
        let old = dim.seal();
        dim.extend_to(2, 1, MAX_PAGES * PAGE_ROWS).unwrap();
        let now = dim.seal();
        for tile in [0, 2, MAX_TILES - 1] {
            let (a, b) = (dim.map(&old, tile).unwrap(), dim.map(&now, tile).unwrap());
            assert!(b.extends(a));
            let id = b.global(255).unwrap();
            assert_eq!(b.local(id), Ok(255));
            assert_eq!(dim.locate(&now, &[tile], id), Ok((0, 255)));
            assert_eq!(b.ids().len(), 256);
            let _ = (b.digest(), dim.tile_to(tile, MAX_PAGES * PAGE_ROWS));
        }
        let small = MapTable::standing_for(1, 1, 60).unwrap();
        assert_eq!(small.locate(&small.seal(), &[0], 59), Ok((0, 59)));
        assert_eq!(written(), 0, "the law wrote ids out");

        // Lent for good: the table is gone when it is read.
        let law = small.standing.as_ref().unwrap();
        let lent: &'static [u64] = law.tile(0, 60).unwrap().globals();
        drop(small);
        let again = dim.map(&now, 0).unwrap().globals();
        assert_eq!((lent.len(), lent[59], again[255]), (60, 59, 255));
        assert_eq!(lent.as_ptr(), again.as_ptr(), "one copy for all tables");
        assert_eq!(written(), 1);
    }
}
