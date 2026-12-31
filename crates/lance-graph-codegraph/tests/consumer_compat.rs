//! A consumer of this crate, written against its public interface at
//! `08b8fe103b41` (before #2574). It must compile and pass there and here,
//! byte for byte the same file: `.claude/tools/consumer_compat.sh` runs both.
//! Change this file only by adding to it.

use std::fs;
use std::path::{Path, PathBuf};

use lance_graph_codegraph::{Codegraph, IntakeRefusal};
use lance_graph_dt64::dr::{
    Frame, LocalMap, LocateRefusal, MapRead, MapRefusal, MapTable, RouteVersion, Width,
};

fn data(store: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(store)
}

/// The ids of a tile, kept longer than the view and the frame they came from.
fn ids<'t>(table: &'t MapTable, frame: &Frame, tile: u32) -> &'t [u64] {
    table.map(frame, tile).expect("tile").globals()
}

/// What a reader of [`Codegraph::table`] finds, against stored maps it builds
/// from nothing but the ids: every tile with its width, ids and digest, the
/// tiles that are not there, and the revisions a frame is compared by.
fn reads_as_stored_maps(g: &Codegraph, sizes: &[usize]) {
    let table = g.table();
    let frame = g.cube().frame();
    let n = *sizes.last().expect("a size");
    // The width was chosen when the store was opened.
    let width = if sizes[0] <= 64 {
        Width::W64
    } else {
        Width::W256
    };
    let tiles = sizes[0].div_ceil(256).max(1) as u32;
    let mut stored = MapTable::new(1, 1);
    let mut before: Option<usize> = None;
    for (i, &size) in sizes.iter().enumerate() {
        let from = before.map_or(0, |b| b as u32 / 256);
        let change = |t: u32| {
            let span = u64::from(t) * 256..(size as u64).min((u64::from(t) + 1) * 256);
            let map = LocalMap::prepare(width, &span.collect::<Vec<_>>()).expect("map");
            (t, Some(map))
        };
        stored.advance(i as u64 + 1, 1, (from..tiles).map(change).collect());
        before = Some(size);
    }
    assert_eq!(table.revisions(), stored.revisions());
    assert_eq!(table.current_version(), stored.current_version());
    let old = stored.seal();
    let all: Vec<u32> = (0..tiles).collect();
    for tile in 0..tiles {
        let (a, b) = (
            table.map(frame, tile).unwrap(),
            stored.map(&old, tile).unwrap(),
        );
        assert_eq!((a.width(), a.len()), (b.width(), b.len()), "tile {tile}");
        assert_eq!(a.is_empty(), b.is_empty());
        assert_eq!(ids(table, frame, tile), ids(&stored, &old, tile));
        assert_eq!(a.digest(), b.digest());
        assert!(a.extends(b) && b.extends(a));
        for local in 0..=255 {
            assert_eq!(a.global(local), b.global(local));
        }
        assert_eq!(table.generation_count(tile), stored.generation_count(tile));
        assert_eq!(table.event_count(tile), stored.event_count(tile));
        let version = table.current_version();
        let seen = table.diagnose_at(version, tile).expect("diagnosis");
        assert_eq!((seen.width(), seen.len()), (b.width(), b.len()));
    }
    // Before the first advance there was no map at all.
    let start = RouteVersion(0);
    for t in [table, &stored] {
        let read = t.diagnose_at(start, 0).map(|m| m.len());
        assert_eq!(read, Err(MapRead::NoSuchTile(0)));
    }
    for tile in [tiles, tiles + 1, 65_535, 65_536, u32::MAX] {
        assert_eq!(
            table.map(frame, tile).err(),
            Some(MapRead::NoSuchTile(tile))
        );
        assert_eq!(table.generation_count(tile), 0);
        assert_eq!(table.event_count(tile), 0);
        assert_eq!(
            table.locate(frame, &[0, tile], 0),
            Err(LocateRefusal::Read(MapRead::NoSuchTile(tile)))
        );
    }
    for id in (0..n as u64 + 300).chain([u64::from(u32::MAX), u64::MAX]) {
        assert_eq!(table.locate(frame, &all, id), stored.locate(&old, &all, id));
    }
}

#[test]
fn the_table_of_a_graph_reads_as_stored_maps() {
    let mut widths = [0, 0];
    for store in ["golden", "fnref", "rev1", "effects", "certificate"] {
        let g = Codegraph::open(&data(store)).expect(store);
        let n = (0..).take_while(|&p| g.symbol(p).is_some()).count();
        reads_as_stored_maps(&g, &[n]);
        widths[usize::from(n > 256)] += 1;
    }
    assert!(widths[0] > 0 && widths[1] > 0, "one tile and several");
}

#[test]
fn a_refreshed_graph_reads_as_stored_maps_that_grew() {
    let dir = std::env::temp_dir().join(format!("cg_compat_{}", std::process::id()));
    fs::create_dir_all(&dir).expect("temp dir");
    let copy = |from: PathBuf| {
        fs::copy(&from, dir.join(from.file_name().expect("name"))).expect("copy");
    };
    for e in fs::read_dir(data("rev1")).expect("rev1") {
        copy(e.expect("entry").path());
    }
    let mut g = Codegraph::open(&dir).expect("open");
    let count = |g: &Codegraph| (0..).take_while(|&p| g.symbol(p).is_some()).count();
    let mut sizes = vec![count(&g)];
    let first = g.cube().frame().clone();
    for name in ["cg_lib", "cg_app"] {
        copy(data("rev2").join(format!("{name}.rows.tsv")));
        g.refresh_crate(&dir, name).expect("refresh");
        let now = count(&g);
        if sizes.last() != Some(&now) {
            sizes.push(now);
        }
    }
    let _ = fs::remove_dir_all(&dir);
    assert!(sizes.len() > 1, "the graph grew");
    reads_as_stored_maps(&g, &sizes);
    let old = g.table().map(&first, 0).expect("the old frame");
    assert_eq!(old.len(), sizes[0], "still reads what it was sealed under");
}

/// Every refusal by name and with no arm for the rest. A variant more or less
/// is a compile error here, as it is for a consumer.
fn told(r: &IntakeRefusal) -> &'static str {
    match r {
        IntakeRefusal::Io(_) => "io",
        IntakeRefusal::Version { found: _ } => "version",
        IntakeRefusal::Schema { missing: _ } => "schema",
        IntakeRefusal::Arity { line: _ } => "arity",
        IntakeRefusal::Map(_) => "map",
        IntakeRefusal::Cube(_) => "cube",
        IntakeRefusal::Bin(_) => "bin",
        IntakeRefusal::Residual(_) => "residual",
        IntakeRefusal::Placeholder { row: _, name: _ } => "placeholder",
    }
}

#[test]
fn every_refusal_can_be_named() {
    let missing = Codegraph::open(&data("there-is-no-such-store"));
    assert_eq!(told(&missing.err().expect("refused")), "io");
    assert_eq!(told(&IntakeRefusal::Map(MapRefusal::TooMany)), "map");
}
