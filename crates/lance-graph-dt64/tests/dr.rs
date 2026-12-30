//! DR addressing in `lance_graph_dt64::dr`: the frame witness and guards
//! (lifted from `dr-math-binding-probe`'s binding tests), the global → local
//! map and addressing at both tile widths, and the module boundary.

use lance_graph_contract::morton8x8::Morton8x8;
use lance_graph_dt64::dr::{
    address, coordinates, rotate_yz, CodeRead, CodeSpaceId, CodeTable, Focus, FrameRefusal,
    FrameRevisions, FrameStore, GuardRefusal, Guards, LocalMap, MapRefusal, Scope, ValueKey, Width,
};

fn revisions() -> FrameRevisions {
    FrameRevisions {
        source: 7,
        relation_map: 11,
        coordinates: 3,
    }
}
const FOCUS: Focus = Focus { revision: 5 };
const SCOPE: Scope = Scope { id: 100 };

fn guards(store: &FrameStore) -> Guards {
    Guards {
        frame: store.seal(),
        focus: FOCUS,
        scope: SCOPE,
    }
}

/// Each moved revision is its own refusal, and a re-seal at equal numbers is
/// still a new frame.
#[test]
fn every_frame_revision_is_a_separate_refusal() {
    let r = revisions();
    let cases = [
        (
            FrameRevisions { source: 8, ..r },
            FrameRefusal::SourceChanged,
        ),
        (
            FrameRevisions {
                relation_map: 12,
                ..r
            },
            FrameRefusal::MapChanged,
        ),
        (
            FrameRevisions {
                coordinates: 4,
                ..r
            },
            FrameRefusal::CoordinatesChanged,
        ),
        (r, FrameRefusal::FrameResealed),
    ];
    for (moved, expected) in cases {
        let mut store = FrameStore::new(r);
        let frame = store.seal();
        assert_eq!(store.check(&frame), Ok(()));
        store.advance(moved);
        assert_eq!(store.check(&frame), Err(expected));
    }
}

/// The seal is store-issued identity, not equality of numbers.
#[test]
fn two_stores_at_equal_revisions_do_not_alias() {
    let first = FrameStore::new(revisions());
    let second = FrameStore::new(revisions());
    assert_eq!(first.revisions(), second.revisions());
    assert!(!first.seal().same_issue(&second.seal()));
    assert!(first.seal().same_issue(&first.seal()));
    assert_eq!(first.check(&second.seal()), Err(FrameRefusal::ForeignFrame));
}

/// Focus is motion and scope is policy: each is its own guard, and moving
/// either leaves the frame valid.
#[test]
fn focus_and_scope_are_guards_apart_from_the_frame() {
    let store = FrameStore::new(revisions());
    let g = guards(&store);
    assert_eq!(
        g.check(&store, (Focus { revision: 6 }, SCOPE)),
        Err(GuardRefusal::FocusChanged)
    );
    assert_eq!(
        g.check(&store, (FOCUS, Scope { id: 101 })),
        Err(GuardRefusal::ScopeChanged)
    );
    assert_eq!(store.check(&g.frame), Ok(()));
    assert_eq!(g.check(&store, (FOCUS, SCOPE)), Ok(()));
    let other = FrameStore::new(revisions());
    assert_eq!(
        g.check(&other, (FOCUS, SCOPE)),
        Err(GuardRefusal::Frame(FrameRefusal::ForeignFrame))
    );
}

/// The local map is per tile and takes the tile's width: a DR64 tile refuses
/// 65 identities, a DR256 tile holds 200. Lookups are counted; the inverse
/// read is not.
#[test]
fn a_local_map_holds_one_tile_of_either_width() {
    let ids: Vec<u64> = (0..200).map(|i| 1_000 + 7 * i).collect();
    assert_eq!(
        LocalMap::prepare(Width::W64, &ids[..65]).unwrap_err(),
        MapRefusal::TooMany
    );
    assert!(LocalMap::prepare(Width::W64, &ids[..64]).is_ok());

    let map = LocalMap::prepare(Width::W256, &ids).unwrap();
    assert_eq!(map.len(), 200);
    assert_eq!(map.local(1_000 + 7 * 199), Ok(199));
    assert_eq!(map.local(3), Err(MapRefusal::Unmapped));
    assert_eq!(map.lookups(), 2);
    assert_eq!(map.global(199), Some(1_000 + 7 * 199));
    assert_eq!(map.lookups(), 2, "the inverse is the table read, uncounted");

    assert_eq!(
        LocalMap::prepare(Width::W256, &[5, 9, 5]).unwrap_err(),
        MapRefusal::Duplicate
    );
    // The digest names the assignment: same ids in the same order agree,
    // another order does not.
    let a = LocalMap::prepare(Width::W64, &[1, 2, 3]).unwrap();
    let b = LocalMap::prepare(Width::W64, &[1, 2, 3]).unwrap();
    let c = LocalMap::prepare(Width::W64, &[3, 2, 1]).unwrap();
    assert_eq!(a.digest(), b.digest());
    assert_ne!(a.digest(), c.digest());
}

/// Addressing reads through the contract's Morton code at the tile's width:
/// (200, 17) is a DR256 cell and outside a DR64 tile. Rotation swaps the
/// axes and is its own inverse.
#[test]
fn addresses_follow_the_tile_width_and_rotation_is_an_involution() {
    let code = address(Width::W256, 200, 17).unwrap();
    assert_eq!(code, Morton8x8::from_xy(200, 17));
    assert_eq!(coordinates(Width::W256, code), Ok((200, 17)));
    assert_eq!(address(Width::W64, 200, 17), Err(MapRefusal::OutOfTile));
    assert_eq!(coordinates(Width::W64, code), Err(MapRefusal::OutOfTile));
    assert_eq!(
        address(Width::W64, 63, 63).map(|c| (c.x(), c.y())),
        Ok((63, 63))
    );

    let rotated = rotate_yz(code);
    assert_eq!((rotated.x(), rotated.y()), (17, 200));
    assert_eq!(rotate_yz(rotated), code);
}

/// "DR routes, DT interprets": the DR module reads nothing from the binding
/// side of the crate.
#[test]
fn dr_does_not_depend_on_the_binding_side() {
    let src = include_str!("../src/dr.rs");
    assert!(
        !src.contains("crate::"),
        "dr.rs must not name the crate root"
    );
    assert!(!src.contains("super::"), "dr.rs must not name its parent");
}

// ------------------------------------------- MapTable (D-DT64-7 O5, §1e)

use lance_graph_dt64::dr::{AdvanceRefusal, MapRead, MapTable};

fn map(ids: &[u64]) -> LocalMap {
    LocalMap::prepare(Width::W64, ids).unwrap()
}

/// RE-PINNED (D-DR-VMAP). Was: an old frame was refused with
/// `Stale(CoordinatesChanged)` after the table advanced. Now the table is an
/// append-only log and a frame carries its version, so the old frame still
/// reads the layout it was sealed under, and the new frame reads the new one.
#[test]
fn a_map_is_read_under_the_version_its_frame_was_sealed_at() {
    let mut t = MapTable::new(7, 11);
    t.advance(7, 11, vec![(1, Some(map(&[10, 20, 30])))]);
    let old = t.seal();
    assert_eq!(t.map(&old, 1).unwrap().local(20), Ok(1));
    t.advance(7, 11, vec![(1, Some(map(&[30, 20, 10])))]);
    // Old assertion, now false: Stale(CoordinatesChanged).
    assert_eq!(t.map(&old, 1).unwrap().local(20), Ok(1));
    assert_eq!(t.map(&old, 1).unwrap().local(30), Ok(2), "old layout");
    let now = t.seal();
    assert_eq!(t.map(&now, 1).unwrap().local(30), Ok(0), "new layout");
    assert_eq!(t.map(&now, 2).unwrap_err(), MapRead::NoSuchTile(2));
}

/// RE-PINNED (D-DR-VMAP). Was: the old frame was refused with
/// `Stale(FrameResealed)`. A reseal is still a distinct frame (identity), but
/// it is no longer a refusal: the old frame reads, `FrameStore::check` still
/// calls it non-current.
#[test]
fn an_advance_that_changes_nothing_still_reseals() {
    let mut t = MapTable::new(7, 11);
    t.advance(7, 11, vec![(1, Some(map(&[10, 20])))]);
    let old = t.seal();
    let before = t.revisions();
    t.advance(7, 11, vec![]);
    assert_eq!(t.revisions(), before, "nothing moved");
    let new = t.seal();
    assert!(!old.same_issue(&new), "a reseal is a new frame");
    assert!(new.version() > old.version());
    // Old assertion, now false: Stale(FrameResealed).
    assert_eq!(t.map(&old, 1).unwrap().local(20), Ok(1));
    assert_eq!(t.map(&new, 1).unwrap().local(20), Ok(1));
}

#[test]
fn the_coordinates_revision_is_a_function_of_the_held_maps() {
    let at = |tiles: Vec<(u32, &[u64])>| {
        let mut t = MapTable::new(7, 11);
        t.advance(
            7,
            11,
            tiles.into_iter().map(|(k, v)| (k, Some(map(v)))).collect(),
        );
        t.revisions().coordinates
    };
    let base = at(vec![(1, &[10, 20]), (2, &[30, 40])]);
    assert_eq!(base, at(vec![(1, &[10, 20]), (2, &[30, 40])]), "same maps");
    assert_ne!(base, at(vec![(1, &[20, 10]), (2, &[30, 40])]), "reordered");
    assert_ne!(
        base,
        at(vec![(1, &[30, 40]), (2, &[10, 20])]),
        "tiles swapped"
    );
    assert_ne!(base, at(vec![(1, &[10, 20])]), "tile removed");
    // Same maps in the same order under another tile name: only the tile id
    // in the digest tells these apart.
    assert_ne!(
        base,
        at(vec![(1, &[10, 20]), (3, &[30, 40])]),
        "tile renamed"
    );
}

#[test]
fn a_removed_tile_is_gone_and_another_tables_frame_is_foreign() {
    let mut a = MapTable::new(7, 11);
    a.advance(7, 11, vec![(1, Some(map(&[10]))), (2, Some(map(&[20])))]);
    a.advance(7, 11, vec![(2, None)]);
    let f = a.seal();
    assert!(a.map(&f, 1).is_ok());
    assert_eq!(a.map(&f, 2).unwrap_err(), MapRead::NoSuchTile(2));

    let mut b = MapTable::new(7, 11);
    b.advance(7, 11, vec![(1, Some(map(&[10])))]);
    assert_eq!(a.revisions(), b.revisions(), "equal numbers");
    assert_eq!(
        a.map(&b.seal(), 1).unwrap_err(),
        MapRead::Stale(FrameRefusal::ForeignFrame)
    );
}

// ------------------------------------------- locate / extends (D-CODEGRAPH-0 wide closure)

mod locate {
    use lance_graph_dt64::dr::{LocalMap, LocateRefusal, MapRead, MapTable, TileId, Width};

    fn table(tiles: Vec<(TileId, Vec<u64>)>) -> MapTable {
        let mut t = MapTable::new(1, 1);
        let changes = tiles
            .into_iter()
            .map(|(id, g)| (id, LocalMap::prepare(Width::W64, &g).ok()))
            .collect();
        t.advance(1, 1, changes);
        t
    }

    /// Fails if the ordinal is the tile id instead of the index in the list,
    /// or the local is not the position within the holding tile.
    #[test]
    fn locate_finds_ordinal_and_local_across_two_tiles() {
        let t = table(vec![(7, vec![10, 20, 30]), (3, vec![40, 50])]);
        let f = t.seal();
        assert_eq!(t.locate(&f, &[7, 3], 20), Ok((0, 1)));
        assert_eq!(t.locate(&f, &[7, 3], 50), Ok((1, 1)));
        // List order defines the ordinal.
        assert_eq!(t.locate(&f, &[3, 7], 50), Ok((0, 1)));
    }

    /// Fails if the first hit wins instead of the overlap being refused.
    #[test]
    fn locate_refuses_an_id_in_two_tiles() {
        let t = table(vec![(1, vec![5, 6]), (2, vec![6, 7])]);
        let f = t.seal();
        assert_eq!(t.locate(&f, &[1, 2], 6), Err(LocateRefusal::Ambiguous));
        // Non-vacuous: a listing that excludes the second tile resolves.
        assert_eq!(t.locate(&f, &[1], 6), Ok((0, 1)));
    }

    /// Fails if an absent id resolves to anything, or a stale frame is read.
    #[test]
    fn locate_refuses_an_absent_id() {
        let t = table(vec![(1, vec![5, 6]), (2, vec![8])]);
        let f = t.seal();
        assert_eq!(t.locate(&f, &[1, 2], 99), Err(LocateRefusal::Unmapped));
        assert_eq!(
            t.locate(&f, &[1, 9], 5),
            Err(LocateRefusal::Read(MapRead::NoSuchTile(9)))
        );
    }

    /// Every id in and around the maps gets the answer `locate` gives: placed,
    /// held twice, absent. Half the tables have tiles whose ranges follow one
    /// another, with and without gaps and in rising and scattered local order.
    /// Old frames keep their layout.
    #[test]
    fn listed_tiles_answer_as_locate_does() {
        let mut s = 5u64;
        let mut draw = |n: u64| {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (s >> 33) % n
        };
        let (mut twice, mut placed) = (0, 0);
        for round in 0..120u64 {
            let base = [0, 250, 70_000, u64::MAX - 6_000][round as usize % 4];
            let spread = [600, 3_000][round as usize % 2];
            let list: Vec<u32> = (0..=draw(5) as u32).map(|t| 9 - t).collect();
            let mut t = MapTable::new(1, 1);
            let mut frames = Vec::new();
            let mut ids: Vec<Vec<u64>> = vec![Vec::new(); list.len()];
            let apart = round >= 60;
            let step = 1 + draw(2);
            for part in 0..3 {
                for (x, (own, &tile)) in ids.iter_mut().zip(&list).enumerate() {
                    if apart {
                        // the last tile is not full, so that a guess can miss
                        let from = base + 512 * x as u64;
                        let turn = [1, 37][draw(2) as usize];
                        own.extend((0..80).map(|i| from + step * (80 * part + i * turn % 80)));
                    } else {
                        for _ in 0..draw(60) {
                            let id = base + draw(spread);
                            if !own.contains(&id) {
                                own.push(id);
                            }
                        }
                    }
                    t.advance(1, 1, vec![(tile, Some(map(Width::W256, own)))]);
                }
                frames.push(t.seal());
            }
            for f in &frames {
                let listed = t.listed(f, &list).unwrap();
                let around = base.saturating_sub(300)..=base.saturating_add(spread + 300);
                for id in around.chain([0, 1 << 40, u64::MAX]) {
                    let want = t.locate(f, &list, id);
                    assert_eq!(listed.locate(id), want, "round {round} id {id}");
                    twice += u32::from(want == Err(LocateRefusal::Ambiguous));
                    placed += u32::from(want.is_ok());
                }
            }
        }
        assert!(twice > 100 && placed > 100, "{twice} {placed}");
    }

    /// Ids any distance apart are placed, a tile listed twice is ambiguous, and a
    /// tile that cannot be read is refused.
    #[test]
    fn listed_tiles_edges() {
        let t = table(vec![
            (1, vec![5, 1 << 40]),
            (2, vec![u64::MAX]),
            (3, vec![]),
        ]);
        let f = t.seal();
        let two = t.listed(&f, &[1, 2]).unwrap();
        assert_eq!(two.locate(1 << 40), Ok((0, 1)));
        assert_eq!(two.locate(u64::MAX), Ok((1, 0)));
        assert_eq!(two.locate(6), Err(LocateRefusal::Unmapped));
        let again = t.listed(&f, &[1, 1]).unwrap();
        assert_eq!(again.locate(5), Err(LocateRefusal::Ambiguous));
        let hollow = t.listed(&f, &[1, 3, 2]).unwrap();
        assert_eq!(hollow.locate(0), Err(LocateRefusal::Unmapped));
        assert_eq!(hollow.locate(u64::MAX), Ok((2, 0)));
        let missing = Some(MapRead::NoSuchTile(4));
        assert_eq!(t.listed(&f, &[1, 4]).err(), missing);
        let other = table(vec![(1, vec![5])]);
        assert!(matches!(other.listed(&f, &[1]), Err(MapRead::Stale(_))));
        let none = t.listed(&f, &[]).unwrap();
        assert_eq!(none.locate(0), Err(LocateRefusal::Unmapped));
    }

    fn map(width: Width, g: &[u64]) -> LocalMap {
        LocalMap::prepare(width, g).expect("fixture")
    }

    /// Fails if appending (even an id smaller than the existing ones) is not
    /// accepted, or if equality is not accepted as a trivial extension.
    #[test]
    fn extends_true_for_pure_prefix_extension() {
        let old = map(Width::W64, &[30, 20]);
        assert!(map(Width::W64, &[30, 20, 10]).extends(&old));
        assert!(old.extends(&old));
    }

    /// Fails if a reorder of the same ids counts as an extension.
    #[test]
    fn extends_false_for_reorder() {
        let old = map(Width::W64, &[1, 2]);
        assert!(!map(Width::W64, &[2, 1, 3]).extends(&old));
    }

    /// Fails if dropping an id counts as an extension.
    #[test]
    fn extends_false_for_removal() {
        let old = map(Width::W64, &[1, 2, 3]);
        assert!(!map(Width::W64, &[1, 2]).extends(&old));
        assert!(!map(Width::W64, &[1, 3]).extends(&old));
    }

    /// Fails if the width is ignored.
    #[test]
    fn extends_false_for_width_change() {
        let old = map(Width::W64, &[1, 2]);
        assert!(!map(Width::W256, &[1, 2, 3]).extends(&old));
    }
}

// ------------------------------------------- D-DR-VMAP falsifiers F1-F6

mod vmap {
    use super::map;
    use lance_graph_dt64::dr::{
        AdvanceRefusal, Axis, FrameRefusal, MapRead, MapRefusal, MapTable, RouteLog, RouteVersion,
        VersionClock, Width,
    };
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;

    struct Counting;

    thread_local! {
        // Const-initialised and drop-free, so touching it inside the
        // allocator never allocates. Per thread: parallel tests cannot
        // pollute the count.
        static ALLOCS: Cell<u64> = const { Cell::new(0) };
    }

    fn bump() {
        let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
    }

    // SAFETY: forwards every call unchanged to the system allocator.
    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, l: Layout) -> *mut u8 {
            bump();
            // SAFETY: the caller's `alloc` contract is passed to `System` unchanged.
            unsafe { System.alloc(l) }
        }
        unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
            // SAFETY: `p` was allocated by `System` through this wrapper with `l`.
            unsafe { System.dealloc(p, l) }
        }
        unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
            bump();
            // SAFETY: `p` came from `System` with `l`; the caller guarantees `n`.
            unsafe { System.realloc(p, l, n) }
        }
    }

    #[global_allocator]
    static A: Counting = Counting;

    /// F1 replay. Fails (disable: `map` ignores `frame.version` and reads the
    /// last event) because f1 would then see the v2 layout.
    #[test]
    fn f1_every_id_replays_under_its_own_version() {
        let mut t = MapTable::new(1, 1);
        t.advance(1, 1, vec![(1, Some(map(&[10, 20, 30])))]);
        let f1 = t.seal();
        t.advance(1, 1, vec![(1, Some(map(&[30, 20, 10])))]);
        let f2 = t.seal();
        let v1 = [(10, 0), (20, 1), (30, 2)];
        let v2 = [(10, 2), (20, 1), (30, 0)];
        for (id, l) in v1 {
            assert_eq!(t.map(&f1, 1).unwrap().local(id), Ok(l));
        }
        for (id, l) in v2 {
            assert_eq!(t.map(&f2, 1).unwrap().local(id), Ok(l));
        }
        // Anti-vacuity: the two versions disagree on 10 and 30.
        assert_ne!(v1[0].1, v2[0].1);
        assert_ne!(v1[2].1, v2[2].1);
        // The numeric read agrees with the frame read.
        assert_eq!(t.diagnose_at(f1.version(), 1).unwrap().local(10), Ok(0));
        assert_eq!(t.diagnose_at(f2.version(), 1).unwrap().local(10), Ok(2));
    }

    /// F2 extension is a length at a version. Fails (disable: drop the
    /// `>= len` guard in `TileMap::local`) because 30 would resolve at v1;
    /// fails if an extension mints a generation.
    #[test]
    fn f2_an_extension_is_a_length_not_a_copy() {
        let mut t = MapTable::new(1, 1);
        t.advance(1, 1, vec![(1, Some(map(&[10, 20])))]);
        let f1 = t.seal();
        t.advance(1, 1, vec![(1, Some(map(&[10, 20, 30])))]);
        let f2 = t.seal();
        let at1 = t.map(&f1, 1).unwrap();
        assert_eq!(at1.len(), 2);
        assert_eq!(at1.local(30), Err(MapRefusal::Unmapped));
        assert_eq!(at1.global(2), None);
        assert_eq!(at1.local(20), Ok(1));
        let at2 = t.map(&f2, 1).unwrap();
        assert_eq!(at2.len(), 3);
        assert_eq!(at2.local(30), Ok(2));
        assert_eq!(at2.global(2), Some(30));
        assert_eq!(t.generation_count(1), 1, "no generation for an extension");
        assert_eq!(t.event_count(1), 2, "one event per version");
        assert!(at2.extends(at1) && !at1.extends(at2));
    }

    /// F3 history survives a replacement and a removal. Fails (disable:
    /// `remove` deletes the tile instead of logging `None`) because f1 and f2
    /// would stop resolving.
    #[test]
    fn f3_a_removal_is_an_event_not_an_erasure() {
        let mut t = MapTable::new(1, 1);
        t.advance(1, 1, vec![(1, Some(map(&[10, 20, 30])))]);
        let f1 = t.seal();
        t.advance(1, 1, vec![(1, Some(map(&[30, 20, 10])))]);
        let f2 = t.seal();
        t.advance(1, 1, vec![(1, None)]);
        let f3 = t.seal();
        assert_eq!(t.map(&f1, 1).unwrap().local(10), Ok(0));
        assert_eq!(t.map(&f2, 1).unwrap().local(10), Ok(2));
        assert_eq!(t.map(&f3, 1).unwrap_err(), MapRead::NoSuchTile(1));
        assert_eq!(t.generation_count(1), 2, "replacement kept both layouts");
        // Re-adding after a removal is a new generation, and f3 stays gone.
        t.advance(1, 1, vec![(1, Some(map(&[10, 20, 30])))]);
        assert_eq!(t.generation_count(1), 3);
        assert_eq!(t.map(&f3, 1).unwrap_err(), MapRead::NoSuchTile(1));
    }

    /// F4 a foreign frame is refused even at equal revisions and equal
    /// version. Fails (disable: `issued` skips the store identity check)
    /// because the foreign frame would read.
    #[test]
    fn f4_a_foreign_frame_is_refused_at_equal_version() {
        let mut a = MapTable::new(1, 1);
        let mut b = MapTable::new(1, 1);
        a.advance(1, 1, vec![(1, Some(map(&[10])))]);
        b.advance(1, 1, vec![(1, Some(map(&[10])))]);
        assert_eq!(a.revisions(), b.revisions());
        let fb = b.seal();
        assert_eq!(fb.version(), a.seal().version(), "equal versions");
        assert_eq!(
            a.map(&fb, 1).unwrap_err(),
            MapRead::Stale(FrameRefusal::ForeignFrame)
        );
        assert!(b.map(&fb, 1).is_ok(), "its own table reads it");
    }

    /// F5 a lookup allocates nothing. Fails (disable: `map` returns an owned
    /// prefix copy) because the counter would move.
    #[test]
    fn f5_map_and_local_allocate_nothing() {
        let mut t = MapTable::new(1, 1);
        t.advance(1, 1, vec![(1, Some(map(&[10, 20, 30])))]);
        let f1 = t.seal();
        t.advance(1, 1, vec![(1, Some(map(&[10, 20, 30, 40])))]);
        let f2 = t.seal();
        let before = ALLOCS.with(Cell::get);
        let mut hits = 0u32;
        for i in 0..10_000u64 {
            let frame = if i % 2 == 0 { &f1 } else { &f2 };
            if let Ok(view) = t.map(frame, 1) {
                if view.local(20 + (i % 2) * 20).is_ok() {
                    hits += 1;
                }
            }
        }
        let after = ALLOCS.with(Cell::get);
        assert_eq!(after - before, 0, "lookups allocated");
        // Anti-vacuity: the loop really resolved ids (20 under both, 40 only
        // under f2), so a skipped body cannot pass.
        assert_eq!(hits, 10_000 / 2 + 10_000 / 2);
        // And the counter can move: building a map allocates.
        let b2 = ALLOCS.with(Cell::get);
        let _ = map(&[1, 2, 3]);
        assert!(ALLOCS.with(Cell::get) > b2);
    }

    /// F6 silence twin: an advance with no changes adds no event and no
    /// generation, yet takes a version. Fails (disable: push an event per
    /// tile on every advance) because the counts would move.
    #[test]
    fn f6_an_empty_advance_adds_a_version_and_no_history() {
        let mut t = MapTable::new(1, 1);
        t.advance(1, 1, vec![(1, Some(map(&[10, 20]))), (2, Some(map(&[5])))]);
        let f_old = t.seal();
        let (g, e) = (t.generation_count(1), t.event_count(1));
        let (g2, e2) = (t.generation_count(2), t.event_count(2));
        let v = t.advance(1, 1, vec![]);
        let f_new = t.seal();
        assert_eq!((t.generation_count(1), t.event_count(1)), (g, e));
        assert_eq!((t.generation_count(2), t.event_count(2)), (g2, e2));
        assert_eq!(f_new.version(), v);
        assert!(v > f_old.version());
        assert!(!f_old.same_issue(&f_new));
        for tile in [1, 2] {
            assert_eq!(
                t.map(&f_old, tile).unwrap().digest(),
                t.map(&f_new, tile).unwrap().digest()
            );
        }
    }

    /// Q1: a RouteLog and a MapTable on one clock advance ONE sequence, so a
    /// frame's version also answers `routed_at`. Fails if the two keep
    /// separate counters (versions would collide / not interleave).
    #[test]
    fn a_shared_clock_makes_one_version_sequence() {
        let clock = VersionClock::new();
        let mut log = RouteLog::with_clock(clock.clone());
        let mut t = MapTable::with_clock(1, 1, clock.clone());
        let id = Axis::new(Width::W64, 1);
        let r1 = log.route(3, 9, id).unwrap();
        let v1 = t.advance(1, 1, vec![(1, Some(map(&[10])))]);
        let r2 = log.route(3, 8, id).unwrap();
        assert_eq!([r1.0, v1.0, r2.0], [1, 2, 3], "one interleaved sequence");
        let f = t.seal();
        assert_eq!(log.routed_at(f.version(), 3), Ok(Some(9)));
        assert_eq!(log.routed_at(r2, 3), Ok(Some(8)));
        assert_eq!(log.current_version(), t.current_version());
        // Separate clocks do not interleave (silence twin).
        let mut solo = RouteLog::new();
        assert_eq!(solo.route(3, 9, id).unwrap(), RouteVersion(1));
        // A clone of a log forks the clock.
        let mut copy = log.clone();
        copy.route(4, 1, id).unwrap();
        assert_eq!(log.current_version(), clock.current());
        assert!(copy.current_version() > log.current_version());
    }

    /// A version claimed before a write is applied exactly, even when another
    /// holder of the shared clock ticks between the claim and the apply (a
    /// cast is sealed by the WAL while a RouteLog keeps routing). Fails if the
    /// apply takes a fresh tick instead of the claimed version.
    #[test]
    fn a_claimed_version_is_applied_exactly_after_the_clock_moves() {
        let clock = VersionClock::new();
        let mut log = RouteLog::with_clock(clock.clone());
        let mut t = MapTable::with_clock(1, 1, clock.clone());
        let id = Axis::new(Width::W64, 1);
        let v = t.claim();
        let moved = log.route(3, 9, id).unwrap();
        assert!(
            moved > v,
            "anti-vacuity: the clock really moved past the claim"
        );
        assert_eq!(
            t.advance_at(v, 1, 1, vec![(1, Some(map(&[10, 11])))]),
            Ok(v)
        );
        assert_eq!(t.seal().version(), v);
        let d = t.diagnose_at(v, 1).unwrap();
        assert_eq!((d.len(), d.global(0), d.global(1)), (2, Some(10), Some(11)));
        assert_eq!(
            t.diagnose_at(RouteVersion(v.0 - 1), 1).unwrap_err(),
            MapRead::NoSuchTile(1)
        );
        // Silence twin: plain advance still takes the next tick.
        let w = t.advance(1, 1, vec![(1, Some(map(&[10, 11, 12])))]);
        assert!(w > moved);
    }

    /// advance_at refuses, and changes nothing, for a version at or before
    /// the last one applied (events would leave version order) and for a
    /// version the clock never issued (a fabricated version).
    #[test]
    fn advance_at_refuses_an_old_or_unissued_version() {
        let mut t = MapTable::new(1, 1);
        let early = t.claim();
        let late = t.claim();
        assert_eq!(
            t.advance_at(late, 1, 1, vec![(1, Some(map(&[5])))]),
            Ok(late)
        );
        assert_eq!(
            t.advance_at(early, 1, 1, vec![(1, Some(map(&[6])))]),
            Err(AdvanceRefusal::NotAfterLast {
                last: late,
                version: early
            })
        );
        let forged = RouteVersion(t.current_version().0 + 5);
        assert_eq!(
            t.advance_at(forged, 1, 1, vec![(1, Some(map(&[7])))]),
            Err(AdvanceRefusal::NotIssued {
                version: forged,
                current: t.current_version()
            })
        );
        let d = t.diagnose_at(late, 1).unwrap();
        assert_eq!((d.len(), d.global(0)), (1, Some(5)));
        assert_eq!(t.seal().version(), late);
    }

    /// Q2: a version past the end is a typed refusal, not a clamp.
    #[test]
    fn diagnose_at_refuses_a_version_past_the_end() {
        let mut t = MapTable::new(1, 1);
        t.advance(1, 1, vec![(1, Some(map(&[10])))]);
        let cur = t.current_version();
        assert!(t.diagnose_at(cur, 1).is_ok());
        let future = RouteVersion(cur.0 + 1);
        assert_eq!(
            t.diagnose_at(future, 1).unwrap_err(),
            MapRead::FutureVersion {
                asked: future,
                current: cur
            }
        );
        assert_eq!(
            t.diagnose_at(RouteVersion(0), 1).unwrap_err(),
            MapRead::NoSuchTile(1),
            "before the tile existed"
        );
    }

    /// P9 (E1): a foreign frame's version, read numerically, must not yield an
    /// executable map. `map(frame)` refuses the frame; `diagnose_at` can still
    /// show the number's layout in THIS table, but only as a `MapDiagnostic`,
    /// which is not a `TileMap` and so cannot reach `MidMap` executors.
    #[test]
    fn p9_equal_version_foreign_frame_is_not_executable() {
        let mut a = MapTable::new(1, 1);
        let mut b = MapTable::new(1, 1);
        a.advance(1, 1, vec![(1, Some(map(&[10, 20])))]);
        b.advance(1, 1, vec![(1, Some(map(&[20, 10])))]);
        let fb = b.seal();
        assert_eq!(fb.version(), a.seal().version(), "equal versions");
        // The executable read refuses the foreign frame.
        assert_eq!(
            a.map(&fb, 1).unwrap_err(),
            MapRead::Stale(FrameRefusal::ForeignFrame)
        );
        // The issuer answers differently from A's layout at that number:
        // the numeric read in A is a different layout than B's frame means.
        assert_eq!(b.map(&fb, 1).unwrap().local(10), Ok(1));
        let d = a.diagnose_at(fb.version(), 1).unwrap();
        assert_eq!(d.local(10), Ok(0), "A's layout, not the frame's");
        assert_ne!(d.digest(), b.map(&fb, 1).unwrap().digest());
    }
}

// ---- CodeTable: the code-space G2L ----------------------------------------

fn status() -> CodeSpaceId {
    CodeSpaceId {
        class: 0x0202_0002,
        property: "status".into(),
    }
}
fn priority() -> CodeSpaceId {
    CodeSpaceId {
        class: 0x0202_0002,
        property: "priority".into(),
    }
}
fn vk(s: &str) -> ValueKey {
    ValueKey(s.into())
}
fn entries(e: &[(&str, u32)]) -> Vec<(ValueKey, u32)> {
    e.iter().map(|(k, c)| (vk(k), *c)).collect()
}

/// t1: a frame reads the generation in force at its own version.
#[test]
fn code_reads_are_frame_keyed_and_historical() {
    let mut fs = FrameStore::new(revisions());
    let mut t: CodeTable<u32> = CodeTable::new(&fs);
    t.advance(
        &mut fs,
        vec![(status(), entries(&[("shipped", 3), ("cancelled", 7)]))],
    )
    .unwrap();
    let f1 = fs.seal();
    t.advance(
        &mut fs,
        vec![(status(), entries(&[("cancelled", 3), ("shipped", 7)]))],
    )
    .unwrap();
    let f2 = fs.seal();
    assert_eq!(t.key(&f1, &status(), 3), Ok(&vk("shipped")));
    assert_eq!(t.key(&f2, &status(), 3), Ok(&vk("cancelled")));
    assert_eq!(t.code(&f2, &status(), &vk("shipped")), Ok(7));
    assert_eq!(t.code(&f1, &status(), &vk("shipped")), Ok(3));
    assert_eq!(
        t.code(&f1, &status(), &vk("lost")),
        Err(CodeRead::UnknownKey)
    );
    assert_eq!(t.key(&f1, &status(), 9), Err(CodeRead::UnknownCode));
}

/// t1b: a frame sealed before any generation of the space reads nothing, and
/// an unknown space reads nothing.
#[test]
fn a_frame_before_the_first_generation_has_no_space() {
    let mut fs = FrameStore::new(revisions());
    let mut t: CodeTable<u32> = CodeTable::new(&fs);
    let before = fs.seal();
    t.advance(&mut fs, vec![(status(), entries(&[("shipped", 3)]))])
        .unwrap();
    let after = fs.seal();
    assert_eq!(
        t.code(&before, &status(), &vk("shipped")),
        Err(CodeRead::NoSpace)
    );
    assert_eq!(
        t.code(&after, &priority(), &vk("shipped")),
        Err(CodeRead::NoSpace)
    );
    assert_eq!(t.code(&after, &status(), &vk("shipped")), Ok(3));
}

/// t2: a frame of another store is refused although its version equals.
#[test]
fn a_frame_of_another_store_is_refused_at_equal_version() {
    let mut fs = FrameStore::new(revisions());
    let mut t: CodeTable<u32> = CodeTable::new(&fs);
    t.advance(&mut fs, vec![(status(), entries(&[("shipped", 3)]))])
        .unwrap();
    let mut other = FrameStore::new(revisions());
    other.advance(revisions());
    let foreign = other.seal();
    let own = fs.seal();
    assert_eq!(foreign.version(), own.version());
    assert_eq!(t.code(&own, &status(), &vk("shipped")), Ok(3));
    assert_eq!(
        t.code(&foreign, &status(), &vk("shipped")),
        Err(CodeRead::ForeignFrame)
    );
    assert_eq!(t.key(&foreign, &status(), 3), Err(CodeRead::ForeignFrame));
}

/// t3: advancing with a store the table is not bound to changes nothing,
/// neither the table nor either store.
#[test]
fn a_foreign_store_is_refused_before_anything_changes() {
    let mut fs = FrameStore::new(revisions());
    let mut t: CodeTable<u32> = CodeTable::new(&fs);
    t.advance(&mut fs, vec![(status(), entries(&[("shipped", 3)]))])
        .unwrap();
    let bound_frame = fs.seal();
    let mut other = FrameStore::new(revisions());
    let other_frame = other.seal();
    let other_rev = other.revisions();
    let r = t.advance(
        &mut other,
        vec![(status(), entries(&[("shipped", 9), ("cancelled", 3)]))],
    );
    assert_eq!(r, Err(CodeRead::ForeignStore));
    assert_eq!(other.revisions(), other_rev);
    assert_eq!(other.check(&other_frame), Ok(()));
    assert_eq!(fs.check(&bound_frame), Ok(()));
    assert_eq!(t.code(&bound_frame, &status(), &vk("shipped")), Ok(3));
    assert_eq!(
        t.code(&bound_frame, &status(), &vk("cancelled")),
        Err(CodeRead::UnknownKey)
    );
}

/// t4: a change set that is not a bijection, or names a space twice, is
/// refused and the store is not advanced.
#[test]
fn a_duplicate_change_set_is_refused_and_the_store_is_not_advanced() {
    let mut fs = FrameStore::new(revisions());
    let mut t: CodeTable<u32> = CodeTable::new(&fs);
    let f = fs.seal();
    let two_keys_one_code = entries(&[("shipped", 3), ("cancelled", 3)]);
    let one_key_two_codes = entries(&[("shipped", 3), ("shipped", 7)]);
    for bad in [
        vec![(status(), two_keys_one_code)],
        vec![(status(), one_key_two_codes)],
        vec![
            (status(), entries(&[("shipped", 3)])),
            (status(), entries(&[("cancelled", 7)])),
        ],
        // the valid space listed first must not leak when a later one fails
        vec![
            (priority(), entries(&[("high", 1)])),
            (status(), entries(&[("a", 1), ("b", 1)])),
        ],
    ] {
        assert_eq!(t.advance(&mut fs, bad), Err(CodeRead::Duplicate));
        assert_eq!(fs.check(&f), Ok(()), "store must not have advanced");
    }
    assert_eq!(t.code(&f, &priority(), &vk("high")), Err(CodeRead::NoSpace));
    // the silence twin: a valid set advances
    t.advance(&mut fs, vec![(status(), entries(&[("shipped", 3)]))])
        .unwrap();
    assert!(fs.check(&f).is_err());
}

/// t5: a code change advances the store, so a lane frame sealed before it is
/// no longer current.
#[test]
fn advancing_the_code_table_retires_lane_frames() {
    let mut fs = FrameStore::new(revisions());
    let mut t: CodeTable<u32> = CodeTable::new(&fs);
    let lane_frame = fs.seal();
    assert_eq!(fs.check(&lane_frame), Ok(()));
    t.advance(&mut fs, vec![(status(), entries(&[("shipped", 3)]))])
        .unwrap();
    assert!(fs.check(&lane_frame).is_err());
    assert_eq!(fs.check(&fs.seal()), Ok(()));
}

/// t6: a space absent from a change set keeps its generation.
#[test]
fn an_unchanged_space_survives_an_advance_of_another() {
    let mut fs = FrameStore::new(revisions());
    let mut t: CodeTable<u32> = CodeTable::new(&fs);
    t.advance(
        &mut fs,
        vec![
            (status(), entries(&[("shipped", 3)])),
            (priority(), entries(&[("high", 1)])),
        ],
    )
    .unwrap();
    t.advance(&mut fs, vec![(status(), entries(&[("shipped", 9)]))])
        .unwrap();
    let f = fs.seal();
    assert_eq!(t.code(&f, &status(), &vk("shipped")), Ok(9));
    assert_eq!(t.code(&f, &priority(), &vk("high")), Ok(1));
    assert_eq!(t.key(&f, &priority(), 1), Ok(&vk("high")));
}

mod genesis_at {
    use lance_graph_dt64::dr::{AdvanceRefusal, MapTable, RouteVersion, VersionClock};

    #[test]
    fn a_table_can_start_at_a_past_version_of_its_clock() {
        let clock = VersionClock::new();
        for _ in 0..4 {
            clock.tick();
        }
        let mut t = MapTable::with_clock_at(1, 1, clock.clone(), RouteVersion(1)).unwrap();
        // The first advance after genesis applies, though the clock is at 4.
        assert_eq!(
            t.advance_at(RouteVersion(2), 1, 1, vec![]),
            Ok(RouteVersion(2))
        );
        // Not at or before genesis.
        let mut t = MapTable::with_clock_at(1, 1, clock.clone(), RouteVersion(3)).unwrap();
        assert_eq!(
            t.advance_at(RouteVersion(3), 1, 1, vec![]),
            Err(AdvanceRefusal::NotAfterLast {
                last: RouteVersion(3),
                version: RouteVersion(3)
            })
        );
        // A genesis the clock has not issued is refused.
        assert!(matches!(
            MapTable::with_clock_at(1, 1, clock, RouteVersion(9)),
            Err(AdvanceRefusal::NotIssued { .. })
        ));
    }
}

// ---------------------------------------------------------------------------
// PairPlane: relation presence over two axes (D-XLOG-W7-2 step 1)
// ---------------------------------------------------------------------------

mod pair_plane {
    use std::collections::BTreeSet;

    use lance_graph_dt64::dr::{Axis, MapTable, PairDir, PairPlane, PairRefusal, Width};

    fn bit(row: &[u64], i: usize) -> bool {
        row[i / 64] >> (i % 64) & 1 == 1
    }

    /// Insert and remove random pairs on non-square axes (DR64 × 2 by DR256 × 1);
    /// after every step both directions equal the oracle set, `len` equals its
    /// size, and the return values say whether the pair was new / present.
    #[test]
    fn both_directions_match_an_oracle_through_inserts_and_removes() {
        let t = MapTable::new(1, 1);
        let f = t.seal();
        let (src, dst) = (Axis::new(Width::W64, 2), Axis::new(Width::W256, 1));
        let mut p = PairPlane::new(&f, src, dst);
        assert_eq!(p.words_per_row(PairDir::Forward), 4);
        assert_eq!(p.words_per_row(PairDir::Backward), 2);
        assert_eq!(
            (p.rows_in(PairDir::Forward), p.rows_in(PairDir::Backward)),
            (128, 256)
        );
        let mut want = BTreeSet::new();
        let mut s = 0x2545_F491_4F6C_DD1Du64;
        let mut removed = 0;
        for _ in 0..4000 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let (x, y) = ((s % 128) as usize, ((s >> 8) % 256) as usize);
            if s >> 20 & 3 == 0 {
                assert_eq!(p.remove(x, y).unwrap(), want.remove(&(x, y)));
                removed += 1;
            } else {
                assert_eq!(p.insert(x, y).unwrap(), want.insert((x, y)));
            }
        }
        assert!(removed > 500 && want.len() > 1000, "fixture exercises both");
        assert_eq!(p.len(), want.len() as u64);
        for x in 0..128 {
            let row = p.row(&f, PairDir::Forward, x).unwrap();
            for y in 0..256 {
                assert_eq!(bit(row, y), want.contains(&(x, y)), "fwd ({x},{y})");
            }
        }
        for y in 0..256 {
            let row = p.row(&f, PairDir::Backward, y).unwrap();
            for x in 0..128 {
                assert_eq!(bit(row, x), want.contains(&(x, y)), "bwd ({x},{y})");
            }
            // Tail bits past the source axis stay zero.
            assert_eq!(row.len(), 2);
        }
        let all = p.rows(&f, PairDir::Forward).unwrap();
        assert_eq!(all.len(), 128 * 4);
        assert_eq!(
            all.iter().map(|w| u64::from(w.count_ones())).sum::<u64>(),
            p.len()
        );
    }

    /// A read under any other frame issue is refused: another table's frame,
    /// and a newer frame of the same table. A re-seal of an unchanged table is
    /// the same issue and reads.
    #[test]
    fn a_plane_reads_only_under_its_own_frame_issue() {
        let mut t = MapTable::new(1, 1);
        let f = t.seal();
        let axis = Axis::new(Width::W64, 1);
        let mut p = PairPlane::new(&f, axis, axis);
        p.insert(3, 5).unwrap();
        assert_eq!(p.contains(&t.seal(), 3, 5), Ok(true));

        let other = MapTable::new(1, 1).seal();
        assert_eq!(
            p.row(&other, PairDir::Forward, 3),
            Err(PairRefusal::ForeignFrame)
        );
        assert_eq!(
            p.rows(&other, PairDir::Backward),
            Err(PairRefusal::ForeignFrame)
        );
        assert_eq!(p.contains(&other, 3, 5), Err(PairRefusal::ForeignFrame));

        t.advance(1, 2, Vec::new());
        let newer = t.seal();
        assert_eq!(
            p.row(&newer, PairDir::Forward, 3),
            Err(PairRefusal::ForeignFrame)
        );
        // The frame it was built under still reads.
        assert!(p.row(&f, PairDir::Forward, 3).is_ok());
    }

    /// Coordinates past an axis are refused, naming the axis, and change
    /// nothing.
    #[test]
    fn coordinates_past_an_axis_are_refused() {
        let f = MapTable::new(1, 1).seal();
        let mut p = PairPlane::new(&f, Axis::new(Width::W64, 1), Axis::new(Width::W64, 2));
        let src = PairRefusal::OutOfAxis {
            axis: PairDir::Forward,
            coord: 64,
            positions: 64,
        };
        let dst = PairRefusal::OutOfAxis {
            axis: PairDir::Backward,
            coord: 128,
            positions: 128,
        };
        assert_eq!(p.insert(64, 0), Err(src));
        assert_eq!(p.insert(0, 128), Err(dst));
        assert_eq!(p.remove(64, 0), Err(src));
        assert_eq!(p.row(&f, PairDir::Forward, 64), Err(src));
        assert_eq!(p.row(&f, PairDir::Backward, 128), Err(dst));
        assert!(p.is_empty());
        assert!(p.insert(63, 127).unwrap());
        assert_eq!(p.len(), 1);
    }
}

// ---- MapTable::advance_codes: tiles and codes under one frame store ---------

/// A table with one tile and a code table bound to that table's own store.
fn table_with_codes() -> (MapTable, CodeTable<u32>) {
    let mut table = MapTable::new(7, 11);
    table.advance(7, 11, vec![(5, Some(map(&[40, 10, 30])))]);
    let codes = CodeTable::new(table.frames());
    (table, codes)
}

/// A code change is one advance of the table's store: a frame sealed before
/// it is no longer current, so a lane binding checked against it is refused,
/// while the frame sealed after it reads the new codes.
#[test]
fn a_code_change_retires_the_frame_the_tiles_were_read_under() {
    let (mut table, mut codes) = table_with_codes();
    let before = table.seal();
    assert_eq!(table.frames().check(&before), Ok(()));
    let at = table
        .advance_codes(
            &mut codes,
            vec![(status(), entries(&[("shipped", 3), ("cancelled", 7)]))],
        )
        .unwrap();
    let after = table.seal();
    assert_eq!(after.version(), at);
    assert!(at > before.version());
    assert_eq!(
        table.frames().check(&before),
        Err(FrameRefusal::SourceChanged)
    );
    assert_eq!(table.frames().check(&after), Ok(()));
    assert_eq!(codes.code(&after, &status(), &vk("shipped")), Ok(3));
    assert_eq!(
        codes.code(&before, &status(), &vk("shipped")),
        Err(CodeRead::NoSpace)
    );
}

/// The tiles do not move: the layout reads the same under the frame sealed
/// before the code change and the one sealed after it, and the coordinates
/// revision is unchanged.
#[test]
fn a_code_change_moves_no_tile_and_no_coordinate() {
    let (mut table, mut codes) = table_with_codes();
    let before = table.seal();
    let coordinates = table.revisions().coordinates;
    table
        .advance_codes(&mut codes, vec![(status(), entries(&[("shipped", 3)]))])
        .unwrap();
    let after = table.seal();
    assert_eq!(table.revisions().coordinates, coordinates);
    for frame in [&before, &after] {
        let tile = table.map(frame, 5).unwrap();
        assert_eq!(tile.local(10), Ok(1));
        assert_eq!(tile.local(30), Ok(2));
        assert_eq!(tile.global(0), Some(40));
    }
    assert_eq!(table.locate(&after, &[5], 40), Ok((0, 0)));
}

/// A later tile advance and a code change share one version sequence: the
/// code generation stays readable at the frame it was sealed under after the
/// tiles moved on.
#[test]
fn tiles_and_codes_share_one_version_sequence() {
    let (mut table, mut codes) = table_with_codes();
    table
        .advance_codes(&mut codes, vec![(status(), entries(&[("shipped", 3)]))])
        .unwrap();
    let with_codes = table.seal();
    let grown = table.advance(8, 11, vec![(5, Some(map(&[40, 10, 30, 20])))]);
    let after_growth = table.seal();
    assert!(grown > with_codes.version());
    table
        .advance_codes(&mut codes, vec![(status(), entries(&[("shipped", 9)]))])
        .unwrap();
    let recoded = table.seal();
    assert_eq!(codes.code(&with_codes, &status(), &vk("shipped")), Ok(3));
    assert_eq!(codes.code(&after_growth, &status(), &vk("shipped")), Ok(3));
    assert_eq!(codes.code(&recoded, &status(), &vk("shipped")), Ok(9));
    assert_eq!(
        table.map(&with_codes, 5).unwrap().local(20),
        Err(MapRefusal::Unmapped)
    );
    assert_eq!(table.map(&recoded, 5).unwrap().local(20), Ok(3));
}

/// A code table bound to another store is refused and nothing changes: not
/// the table's frame, not its revisions, not the codes. The twin that must
/// stay silent is the bound table in the tests above.
#[test]
fn codes_bound_to_another_store_are_refused_before_anything_changes() {
    let (mut table, _) = table_with_codes();
    let other = FrameStore::new(revisions());
    let mut foreign: CodeTable<u32> = CodeTable::new(&other);
    let frame = table.seal();
    let revs = table.revisions();
    let r = table.advance_codes(&mut foreign, vec![(status(), entries(&[("shipped", 3)]))]);
    assert_eq!(r, Err(CodeRead::ForeignStore));
    assert_eq!(table.frames().check(&frame), Ok(()));
    assert_eq!(table.revisions(), revs);
    assert_eq!(table.current_version(), frame.version());
}

/// A change set that is not a bijection is refused and nothing changes.
#[test]
fn a_duplicate_code_change_is_refused_before_anything_changes() {
    let (mut table, mut codes) = table_with_codes();
    let frame = table.seal();
    let r = table.advance_codes(
        &mut codes,
        vec![(status(), entries(&[("shipped", 3), ("cancelled", 3)]))],
    );
    assert_eq!(r, Err(CodeRead::Duplicate));
    assert_eq!(table.frames().check(&frame), Ok(()));
    assert_eq!(table.current_version(), frame.version());
}

/// The code table bumps the store's `source` revision itself, so after a
/// code change it is one past the number the caller last gave `advance`.
#[test]
fn a_code_change_bumps_the_source_revision_by_one() {
    let (mut table, mut codes) = table_with_codes();
    let before = table.revisions();
    assert_eq!(before.source, 7);
    table
        .advance_codes(&mut codes, vec![(status(), entries(&[("shipped", 3)]))])
        .unwrap();
    let after = table.revisions();
    assert_eq!(after.source, 8);
    assert_eq!(after.relation_map, before.relation_map);
    assert_eq!(after.coordinates, before.coordinates);
}

/// A tile advance claimed before a code change cannot be applied after it:
/// the code change took a later version, and versions only move forward.
/// Applied before the code change, the same claim lands.
#[test]
fn a_claim_made_before_a_code_change_is_refused_after_it() {
    let (mut table, mut codes) = table_with_codes();
    let claimed = table.claim();
    let landed = table
        .advance_codes(&mut codes, vec![(status(), entries(&[("shipped", 3)]))])
        .unwrap();
    assert!(landed > claimed);
    let grown = vec![(5, Some(map(&[40, 10, 30, 20])))];
    assert_eq!(
        table.advance_at(claimed, 8, 11, grown),
        Err(AdvanceRefusal::NotAfterLast {
            last: landed,
            version: claimed
        })
    );
    assert_eq!(
        table.map(&table.seal(), 5).unwrap().local(20),
        Err(MapRefusal::Unmapped),
        "the refused advance changed no tile"
    );

    let (mut table, mut codes) = table_with_codes();
    let claimed = table.claim();
    let grown = vec![(5, Some(map(&[40, 10, 30, 20])))];
    assert_eq!(table.advance_at(claimed, 8, 11, grown), Ok(claimed));
    table
        .advance_codes(&mut codes, vec![(status(), entries(&[("shipped", 3)]))])
        .unwrap();
    assert_eq!(table.map(&table.seal(), 5).unwrap().local(20), Ok(3));
}
