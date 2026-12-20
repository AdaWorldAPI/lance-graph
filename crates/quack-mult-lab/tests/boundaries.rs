//! QUACK-01 §11 adversarial boundaries: cardinalities around the tile
//! widths, multi-tile domains, versioned replay, retirement and restore.
//!
//! The decisive observation: the guarded degree path answers at every
//! cardinality, including past 256 coordinates, where the dense `n²`
//! `mults` arm refuses with `CubeRefusal::Tiled` — so the table is not a
//! mathematical prerequisite of multiplicity, only a single-tile cache.

use lance_graph_dt64::dr::{LocalMap, MapTable, Width};
use lance_graph_xlog::cube::{Cube, CubeRefusal};
use quack_mult_lab::{scalar_three, table_over, Gen, Resident};

const TILE: u32 = 7;

/// `n` coordinates split into domain values `0..n`, relations generated
/// deterministically with duplicates.
type Pair = Vec<(u32, u32)>;
fn generated(n: u32, seed: u64) -> (Pair, Pair) {
    let mut g = Gen::new(seed);
    let r = g.relation(n, (n as usize) * 2 + 3, 250);
    let s = g.relation(n, (n as usize) * 2 + 5, 250);
    (r, s)
}

/// Single-tile cardinalities at every word/tile boundary: 63..256.
#[test]
fn single_tile_boundaries_63_to_256() {
    for n in [63u32, 64, 65, 127, 128, 129, 255, 256] {
        let (r, s) = generated(n, 0x0ACE_0100 ^ u64::from(n));
        let rels: [&[(u32, u32)]; 2] = [&r, &s];
        let table = table_over(Width::W256, TILE, &rels);
        let mut res = Resident::new(&table, TILE, &r, &s);
        for (a, y) in [(0, 0), (n / 2, n / 3), (n - 1, n - 1), (n / 3, n - 1)] {
            let want = scalar_three(&r, &s, a, y);
            assert_eq!(res.three(a, y), want, "n={n} pair=({a},{y}) guarded");
            assert_eq!(
                res.multiplicity_via_dense(a, y).unwrap(),
                want.multiplicity,
                "n={n} pair=({a},{y}) dense"
            );
        }
    }
}

/// A cube over several tiles, with ids spread across tile boundaries.
fn tiled_resident(
    _n_tiles_hint: usize,
    r: &[(u32, u32)],
    s: &[(u32, u32)],
) -> (MapTable, lance_graph_dt64::dr::Frame, Cube) {
    let mut all: Vec<u64> = r
        .iter()
        .chain(s.iter())
        .flat_map(|&(a, b)| [u64::from(a), u64::from(b)])
        .collect();
    all.sort_unstable();
    all.dedup();
    // Chunk the sorted ids across tiles of at most 256; only tiles that
    // actually hold ids exist (a tile no id lands in is never claimed).
    let mut t = MapTable::new(1, 1);
    let n_chunks = all.chunks(256).len();
    let tiles: Vec<u32> = (0..n_chunks as u32).collect();
    let mut changes = Vec::new();
    for (i, chunk) in all.chunks(256).enumerate() {
        changes.push((
            tiles[i],
            Some(LocalMap::prepare(Width::W256, chunk).unwrap()),
        ));
    }
    t.advance(1, 1, changes);
    let frame = t.seal();
    let rels: [&[(u32, u32)]; 2] = [r, s];
    let cube = Cube::new_tiled(&t, &frame, &tiles, &rels).unwrap();
    (t, frame, cube)
}

/// Past 256 coordinates the dense arm refuses and the guarded arm answers.
/// This is the brief's "free-column refusal at 257 positions" reproduced —
/// and shown to be a property of the table, not of multiplicity.
#[test]
fn multi_tile_boundaries_257_to_513() {
    for (n_coords, n_tiles) in [(257u32, 2usize), (511, 2), (512, 2), (513, 3)] {
        let (mut r, s) = generated(n_coords, 0xBEEF ^ u64::from(n_coords));
        // Force full domain coverage so the id set spans all tiles.
        for i in 0..n_coords {
            r.push((i, (i * 7 + 1) % n_coords));
        }
        let (table, _frame, mut cube) = tiled_resident(n_tiles, &r, &s);

        for (a, y) in [(0, 1), (n_coords / 2, 3), (n_coords - 1, n_coords - 2)] {
            let want = scalar_three(&r, &s, a, y);
            // Guarded path: bind both sides, join, support + join_size.
            let l = cube.scan(0).unwrap();
            let l = cube.bind(&table, l, 0, a).unwrap();
            let rr = cube.scan(1).unwrap();
            let rr = cube.bind(&table, rr, 1, y).unwrap();
            let j = cube.join(l, 1, rr, 0).unwrap();
            let mask = cube.support(&table, j).unwrap();
            let witnesses: u64 = mask.iter().map(|w| w.count_ones() as u64).sum();
            assert_eq!(witnesses, want.witnesses, "n={n_coords} witnesses");
            assert_eq!(
                cube.join_size(&table, j).unwrap(),
                want.multiplicity,
                "n={n_coords} multiplicity without any n^2 table"
            );
        }

        // The dense arm refuses the tiled cube by name.
        let set = cube.add_set(&table, &[0]).unwrap();
        let l = cube.scan(0).unwrap();
        let l = cube.restrict(l, 0, set).unwrap();
        let rr = cube.scan(1).unwrap();
        let j = cube.join(l, 1, rr, 0).unwrap();
        assert_eq!(
            cube.join_size(&table, j).unwrap_err(),
            CubeRefusal::Tiled,
            "the n^2 table refuses past one tile; multiplicity does not"
        );
    }
}

/// Retirement and restoration change multiplicity exactly, never support
/// bookkeeping by accident.
#[test]
fn retire_and_restore_are_exact() {
    let r = [(1u32, 7u32), (1, 7), (1, 8)];
    let s = [(7u32, 3u32), (8, 3)];
    let rels: [&[(u32, u32)]; 2] = [&r, &s];
    let table = table_over(Width::W256, TILE, &rels);
    let mut res = Resident::new(&table, TILE, &r, &s);

    let before = res.three(1, 3);
    assert_eq!(before.multiplicity, 3); // 2*1 + 1*1

    // Retire one duplicate observation of (1,7): multiplicity 3 -> 2.
    res.cube.retire_edge(&table, 0, 1, 7).unwrap();
    let after = res.three(1, 3);
    assert_eq!(after.witnesses, before.witnesses, "support unchanged");
    assert_eq!(after.multiplicity, before.multiplicity - 1);
    assert_eq!(after, scalar_three(&[(1, 7), (1, 8)], &s, 1, 3));

    // Retire the last (1,7): witness 7 leaves the support of (1,3).
    res.cube.retire_edge(&table, 0, 1, 7).unwrap();
    let after2 = res.three(1, 3);
    assert_eq!(after2.witnesses, 1, "only b=8 remains");
    assert_eq!(after2.multiplicity, 1);
    assert_eq!(after2, scalar_three(&[(1, 8)], &s, 1, 3));

    // Restore twice: back to the original bag.
    res.cube.add_edge(&table, 0, 1, 7).unwrap();
    res.cube.add_edge(&table, 0, 1, 7).unwrap();
    assert_eq!(res.three(1, 3), before, "restoration is multiplicity-exact");
}

/// Versioned replay: a `MapTable` advance seals a new frame; the cube's own
/// frame keeps reading the layout it was sealed under (TileLog), including
/// after the resident tile's map is EXTENDED, and `Cube::rebase` adopts an
/// extension (answers are layout-invariant) while refusing a renumbering
/// (`CubeRefusal::Renumbered`, nothing changed). The cube is not rebuilt.
#[test]
fn historical_frames_keep_their_answers() {
    fn three(cube: &mut Cube, table: &MapTable, a: u32, y: u32) -> (u64, i128) {
        let l = cube.scan(0).unwrap();
        let l = cube.bind(table, l, 0, a).unwrap();
        let r = cube.scan(1).unwrap();
        let r = cube.bind(table, r, 1, y).unwrap();
        let j = cube.join(l, 1, r, 0).unwrap();
        let w: u64 = cube
            .support(table, j)
            .unwrap()
            .iter()
            .map(|w| w.count_ones() as u64)
            .sum();
        (w, cube.join_size(table, j).unwrap())
    }

    let (r, s) = generated(40, 0xCAFE);
    let rels: [&[(u32, u32)]; 2] = [&r, &s];
    let mut table = table_over(Width::W256, TILE, &rels);
    let frame1 = table.seal();
    let mut cube = Cube::new(&table, &frame1, TILE, &rels).unwrap();
    let want = scalar_three(&r, &s, 3, 5);
    assert_eq!(
        three(&mut cube, &table, 3, 5),
        (want.witnesses, want.multiplicity)
    );

    // Advance the table with an UNRELATED tile added; the resident cube
    // still answers at its own frame — replay without rebuild.
    let extra = LocalMap::prepare(Width::W64, &[10_000]).unwrap();
    let v = table.advance(2, 2, vec![(99, Some(extra))]);
    assert!(v.0 >= 2);
    assert_eq!(
        three(&mut cube, &table, 3, 5),
        (want.witnesses, want.multiplicity),
        "the sealed cube replays its own frame after an unrelated advance"
    );

    // Now advance the RESIDENT tile 7 itself to an EXTENDED layout (the
    // original symbols plus new ones — a pure extension, positions of the
    // old symbols unchanged). The sealed cube still reads the layout it was
    // built under, so the answers cannot move (a regression reading the
    // CURRENT layout would only survive if the layouts coincided — they
    // differ in length, and the negative control below proves the cube
    // distinguishes them). The original symbol set is the relations' own
    // (the same set `table_over` mapped) — extending anything else would
    // renumber.
    let mut ids: Vec<u64> = r
        .iter()
        .chain(&s)
        .flat_map(|&(a, b)| [u64::from(a), u64::from(b)])
        .collect();
    ids.sort_unstable();
    ids.dedup();
    let max = *ids.last().unwrap();
    ids.push(max + 1);
    ids.push(max + 2);
    let extended = LocalMap::prepare(Width::W256, &ids).unwrap();
    let v2 = table.advance(3, 3, vec![(TILE, Some(extended))]);
    assert!(v2.0 >= 3);
    let frame2 = table.seal();
    assert_eq!(
        three(&mut cube, &table, 3, 5),
        (want.witnesses, want.multiplicity),
        "the sealed cube replays its own layout after the tile's map grew"
    );

    // The rebase the doc comment promises: adopt the extended frame. The
    // relations are logically unchanged, so the answers hold under the new
    // layout too.
    cube.rebase(&table, &frame2)
        .expect("pure extension rebases");
    assert_eq!(
        three(&mut cube, &table, 3, 5),
        (want.witnesses, want.multiplicity),
        "rebase adopts the extended frame; answers are layout-invariant"
    );

    // Negative control: a layout that is NOT a pure extension (a symbol
    // dropped mid-range, so positions shift) is refused and changes
    // nothing.
    let renumbered = LocalMap::prepare(Width::W256, &ids[..ids.len() - 3]).unwrap();
    let v3 = table.advance(4, 4, vec![(TILE, Some(renumbered))]);
    assert!(v3.0 >= 4);
    let frame3 = table.seal();
    let err = cube.rebase(&table, &frame3).unwrap_err();
    assert!(
        matches!(err, CubeRefusal::Renumbered(t) if t == TILE),
        "a renumbered layout is refused, naming the tile: {err:?}"
    );
    assert_eq!(
        three(&mut cube, &table, 3, 5),
        (want.witnesses, want.multiplicity),
        "the refused rebase changed nothing"
    );
}

/// The delta identity (brief §9) made executable: (R+ΔR)⋈S − R⋈S is
/// ΔR⋈S on bag multiplicity, computed from the same resident lanes.
#[test]
fn delta_identity_on_bags() {
    let r = [(1u32, 7u32), (1, 8)];
    let dr = [(1u32, 7u32), (1, 9)];
    let s = [(7u32, 3u32), (8, 3), (9, 3), (9, 3)];
    let rels: [&[(u32, u32)]; 2] = [&r, &s];
    let table = table_over(Width::W256, TILE, &rels);
    let mut res = Resident::new(&table, TILE, &r, &s);

    let base = res.three(1, 3).multiplicity;
    res.cube.add_edge(&table, 0, 1, 7).unwrap();
    res.cube.add_edge(&table, 0, 1, 9).unwrap();
    let grown = res.three(1, 3).multiplicity;

    let mut r2 = r.to_vec();
    r2.extend_from_slice(&dr);
    let delta = scalar_three(&dr, &s, 1, 3).multiplicity;
    assert_eq!(
        grown - base,
        delta,
        "(R+ΔR)S − RS = ΔRS for one-sided growth"
    );
    assert_eq!(grown, scalar_three(&r2, &s, 1, 3).multiplicity);
}
