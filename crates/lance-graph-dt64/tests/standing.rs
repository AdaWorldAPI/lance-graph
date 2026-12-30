//! The standing identity space answers as stored maps do, for every id and at
//! every version, and stores nothing per id.

use lance_graph_dt64::dr::{
    Frame, LocalMap, LocateRefusal, MapRead, MapTable, StandRefusal, TileId, Width, MAX_PAGES,
    PAGE_ROWS,
};

/// Stored maps that hold the ids `0..stop` in id order, 256 to a tile.
fn stored_change(from: u32, stop: u32) -> Vec<(TileId, Option<LocalMap>)> {
    (from / 256..stop.div_ceil(256))
        .map(|t| {
            let ids: Vec<u64> = (t * 256..stop.min((t + 1) * 256)).map(u64::from).collect();
            (t, Some(LocalMap::prepare(Width::W256, &ids).unwrap()))
        })
        .collect()
}

#[test]
fn every_version_answers_as_stored_maps_do() {
    let stops = [1u32, 255, 256, 257, 700, 1_024, 1_500];
    let mut law = MapTable::standing(1, 1, 1).unwrap();
    let mut stored = MapTable::new(1, 1);
    let mut frames: Vec<(Frame, Frame, u32)> = Vec::new();
    let mut from = 0;
    for (i, &stop) in stops.iter().enumerate() {
        law.extend_to(i as u64 + 2, 1, stop).unwrap();
        stored.advance(i as u64 + 2, 1, stored_change(from, stop));
        frames.push((law.seal(), stored.seal(), stop));
        from = stop;
    }
    // Read after all extensions: every old frame replays its own dimension.
    let lists: [Vec<TileId>; 4] = [vec![0], (0..6).collect(), vec![1, 3], vec![5, 0, 2]];
    for (lf, sf, stop) in &frames {
        assert_eq!(law.stop(lf), Ok(Some(*stop)));
        for tiles in &lists {
            // The stored side knows no tile it has not been given.
            let held: Vec<TileId> = tiles.iter().copied().filter(|t| t * 256 < *stop).collect();
            for id in (0..1_600u64).chain([u64::from(u32::MAX), 1 << 32, u64::MAX]) {
                let want = stored.locate(sf, &held, id);
                assert_eq!(law.locate(lf, &held, id), want, "{id} {held:?} {stop}");
                // A reserved tile past the stop is there and empty.
                let all = law
                    .locate(lf, tiles, id)
                    .map(|(o, l)| (tiles[o as usize], l));
                assert_eq!(all, want.map(|(o, l)| (held[o as usize], l)), "{id}");
            }
        }
        for t in 0..stop.div_ceil(256) {
            let (l, s) = (law.map(lf, t).unwrap(), stored.map(sf, t).unwrap());
            assert_eq!((l.width(), l.len()), (s.width(), s.len()));
            assert_eq!(l.ids(), s.ids());
            assert_eq!(l.digest(), s.digest());
            for local in 0..=255 {
                assert_eq!(l.global(local), s.global(local));
            }
            for id in 0..1_600 {
                assert_eq!(l.local(id), s.local(id));
            }
        }
    }
}

#[test]
fn a_page_is_the_high_byte_of_the_id() {
    let mut dim = MapTable::standing(1, 1, 3).unwrap();
    dim.extend_to(1, 1, 2 * PAGE_ROWS + 1).unwrap();
    let f = dim.seal();
    let tiles: Vec<TileId> = (0..768).collect();
    for (id, at) in [
        (65_535, (255, 255)),
        (65_536, (256, 0)),
        (131_071, (511, 255)),
        (131_072, (512, 0)),
    ] {
        assert_eq!(dim.locate(&f, &tiles, id), Ok(at));
        assert_eq!(dim.map(&f, at.0).unwrap().global(at.1), Some(id));
    }
    let past = dim.locate(&f, &tiles, 131_073);
    assert_eq!(past, Err(LocateRefusal::Unmapped));
    assert!(dim.map(&f, 767).unwrap().is_empty());
    assert_eq!(dim.map(&f, 768).err(), Some(MapRead::NoSuchTile(768)));
    let largest = MapTable::standing(1, 1, MAX_PAGES).unwrap();
    assert!(largest.tile_to(65_535, MAX_PAGES * PAGE_ROWS).is_ok());
}

#[test]
fn a_refused_extension_changes_nothing() {
    assert_eq!(
        MapTable::standing(1, 1, 0).err(),
        Some(StandRefusal::Pages(0))
    );
    assert_eq!(
        MapTable::standing(1, 1, 257).err(),
        Some(StandRefusal::Pages(257))
    );
    let mut dim = MapTable::standing(1, 1, 1).unwrap();
    dim.extend_to(1, 1, 300).unwrap();
    let (before, version) = (dim.revisions(), dim.current_version());
    let shrinks = StandRefusal::Shrinks {
        stop: 299,
        current: 300,
    };
    let past = StandRefusal::PastReservation {
        stop: 65_537,
        reserved: 65_536,
    };
    assert_eq!(dim.extend_to(2, 1, 299), Err(shrinks));
    assert_eq!(dim.extend_to(2, 1, 65_537), Err(past));
    assert_eq!((dim.revisions(), dim.current_version()), (before, version));
    assert_eq!(
        MapTable::new(1, 1).extend_to(1, 1, 1),
        Err(StandRefusal::NotStanding)
    );
}

#[test]
fn asking_for_a_tile_ahead_reads_what_the_extension_will() {
    let mut dim = MapTable::standing(1, 1, 1).unwrap();
    dim.extend_to(1, 1, 300).unwrap();
    let ahead = dim.tile_to(1, 400).unwrap().ids().into_owned();
    assert_eq!(dim.map(&dim.seal(), 1).unwrap().len(), 44);
    dim.extend_to(2, 1, 400).unwrap();
    assert_eq!(*dim.map(&dim.seal(), 1).unwrap().ids(), *ahead);
}

/// The reach is part of the frame's identity, a new source alone is not a new
/// reach, and a frame of another table is refused.
#[test]
fn frames_name_the_reach() {
    let mut dim = MapTable::standing(1, 1, 1).unwrap();
    let empty = dim.revisions().coordinates;
    dim.extend_to(1, 1, 10).unwrap();
    let ten = dim.revisions().coordinates;
    assert_ne!(empty, ten);
    dim.advance(2, 1, Vec::new());
    assert_eq!(dim.revisions().coordinates, ten);
    assert_eq!(dim.stop(&dim.seal()), Ok(Some(10)));
    let other = MapTable::standing(1, 1, 1).unwrap().seal();
    assert!(matches!(dim.stop(&other), Err(MapRead::Stale(_))));
    assert!(matches!(
        dim.locate(&other, &[0], 3),
        Err(LocateRefusal::Read(MapRead::Stale(_)))
    ));
}

#[test]
#[should_panic(expected = "takes no tile maps")]
fn a_standing_table_takes_no_stored_map() {
    let mut dim = MapTable::standing(1, 1, 1).unwrap();
    dim.advance(2, 1, stored_change(0, 10));
}

#[test]
fn a_standing_table_lends_the_list_a_stored_one_lends() {
    let mut dim = MapTable::standing(1, 1, MAX_PAGES).unwrap();
    dim.extend_to(1, 1, 700).unwrap();
    let old = dim.seal();
    for tile in 0..4 {
        let map = dim.map(&old, tile).unwrap();
        assert_eq!(map.globals(), &*map.ids(), "tile {tile}");
    }
    assert_eq!(dim.map(&old, 2).unwrap().globals().len(), 188);
    let last = MAX_PAGES * PAGE_ROWS / 256 - 1;
    dim.extend_to(2, 1, MAX_PAGES * PAGE_ROWS).unwrap();
    let end = dim.map(&dim.seal(), last).unwrap().globals();
    assert_eq!(end.last(), Some(&u64::from(MAX_PAGES * PAGE_ROWS - 1)));
}

#[test]
fn the_whole_list_is_read_as_stored_maps_read_it() {
    let mut law = MapTable::standing(1, 1, 1).unwrap();
    law.extend_to(1, 1, 300).unwrap();
    let mut stored = MapTable::new(1, 1);
    stored.advance(1, 1, stored_change(0, 300));
    let (lf, sf) = (law.seal(), stored.seal());
    for tiles in [
        vec![0, 0],
        vec![0, 1, 0],
        vec![1, 0, 1],
        vec![256, 0],
        vec![0, 256],
    ] {
        for id in [0, 1, 255, 256, 299, 300, 700] {
            assert_eq!(
                law.locate(&lf, &tiles, id),
                stored.locate(&sf, &tiles, id),
                "{id} in {tiles:?}"
            );
        }
    }
}

#[test]
fn an_empty_view_is_a_prefix_of_every_view() {
    let dim = MapTable::standing(1, 1, 1).unwrap();
    let (first, second) = (dim.tile_to(0, 300).unwrap(), dim.tile_to(1, 300).unwrap());
    let none = dim.tile_to(1, 0).unwrap();
    assert!(first.extends(none) && second.extends(none));
    assert!(!first.extends(second) && !second.extends(dim.tile_to(0, 1).unwrap()));
}
