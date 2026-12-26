//! One prefix of an n-ary relation is asked with row masks: each bound column
//! narrows the rows of the shorter prefix, and another column is read over
//! what is left. Every oracle is a loop over the rows.

mod counting;

use lance_graph_dt64::dr::{LocalMap, MapTable, TileId, Width};
use lance_graph_xlog::cube::{Cube, CubeRefusal};

fn table(tiles: &[(TileId, Width, u32, u32)]) -> MapTable {
    let mut t = MapTable::new(1, 1);
    let maps = tiles
        .iter()
        .map(|&(tile, w, from, n)| {
            let ids: Vec<u64> = (from..from + n).map(u64::from).collect();
            (tile, Some(LocalMap::prepare(w, &ids).unwrap()))
        })
        .collect();
    t.advance(1, 1, maps);
    t
}

/// The coordinates and counts `rel`'s column `col` holds over the rows whose
/// columns hold `bound`, by masks. Leaves its buffers dirty.
struct Probe {
    rows: Vec<Vec<u64>>,
    reached: Vec<u64>,
    counts: Vec<i64>,
}

impl Probe {
    fn new(c: &Cube, rel: u32) -> Self {
        let radix = c.nary_radix(rel).unwrap().into_iter().max().unwrap();
        Self {
            rows: vec![vec![u64::MAX; c.nary_row_words(rel).unwrap()]; 3],
            reached: vec![u64::MAX; radix.div_ceil(64)],
            counts: vec![-9; radix],
        }
    }

    fn run(
        &mut self,
        c: &Cube,
        t: &MapTable,
        rel: u32,
        bound: &[(u8, u32)],
        col: u8,
        radix: usize,
    ) {
        for (d, &(on, at)) in bound.iter().enumerate() {
            let (done, rest) = self.rows.split_at_mut(d);
            let under = done.last().map(Vec::as_slice);
            c.nary_rows_at_into(t, rel, on, at, under, &mut rest[0])
                .unwrap();
        }
        let rows = &self.rows[bound.len() - 1];
        c.nary_reached_into(t, rel, col, rows, &mut self.reached[..radix.div_ceil(64)])
            .unwrap();
        c.nary_counts_into(t, rel, col, rows, &mut self.counts[..radix])
            .unwrap();
    }
}

/// FAILS IF: a prefix drops or adds a row, a deeper column is not narrowed by
/// the ones before it, a repeated tuple is counted once, an axis's own radix
/// is not used, a buffer's old content shows, or a call allocates.
#[test]
fn a_prefix_is_an_and_of_its_columns() {
    let t = table(&[
        (3, Width::W64, 0, 50),
        (4, Width::W256, 1000, 200),
        (5, Width::W256, 5000, 256),
    ]);
    let c = &mut Cube::new_tiled(&t, &t.seal(), &[3, 4, 5], &[&[]]).unwrap();
    let mut s = 0x9E37_79B9_7F4A_7C15_u64;
    let mut below = move |n: u32| {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s % u64::from(n)) as u32
    };
    // 1,000 rows, a third of them repeats: columns on a narrow tile, on two
    // tiles, and on one wide tile.
    let mut rows: Vec<[u32; 3]> = Vec::new();
    for i in 0..1000 {
        let row = if i % 3 == 2 {
            rows[below(i) as usize]
        } else {
            let y = below(12);
            let y = if y % 2 == 0 { 1000 + y } else { 5000 + y };
            [below(8), y, 5000 + below(256)]
        };
        rows.push(row);
    }
    let ids: Vec<&[u32]> = rows.iter().map(|r| &r[..]).collect();
    let rel = c
        .add_nary_relation_on(&t, &[&[3], &[4, 5], &[5]], &ids)
        .unwrap();
    let radix = c.nary_radix(rel).unwrap();
    assert_eq!(radix, [64, 512, 256]);
    // The coordinate of an id on its column's axis.
    let at = |col: usize, id: u32| match (col, id) {
        (1, 5000..) => 256 + id - 5000,
        (_, 5000..) => id - 5000,
        (_, 1000..) => id - 1000,
        _ => id,
    };
    let mut probe = Probe::new(c, rel);
    let (mut hits, mut repeats) = (0, 0);
    for i in 0..600u32 {
        // Any order of the columns, one or two of them bound; mostly to a
        // row that exists, sometimes to values of two different rows.
        let order = [[0, 1, 2], [1, 0, 2], [2, 1, 0], [1, 2, 0]][below(4) as usize];
        let depth = 1 + below(2) as usize;
        let (r, q) = (rows[below(1000) as usize], rows[below(1000) as usize]);
        let bound: Vec<(u8, u32)> = order[..depth]
            .iter()
            .enumerate()
            .map(|(d, &col)| {
                let id = if d == 1 && i % 4 == 0 { q[col] } else { r[col] };
                (col as u8, at(col, id))
            })
            .collect();
        let read = order[depth];
        let mut want = vec![0i64; radix[read]];
        for row in &rows {
            if bound
                .iter()
                .all(|&(b, x)| at(b.into(), row[usize::from(b)]) == x)
            {
                want[at(read, row[read]) as usize] += 1;
            }
        }
        let before = counting::seen();
        probe.run(c, &t, rel, &bound, read as u8, radix[read]);
        assert_eq!(counting::seen(), before, "probe {i} allocated");
        assert_eq!(probe.counts[..radix[read]], want, "probe {i}: {bound:?}");
        for (p, &n) in want.iter().enumerate() {
            let bit = probe.reached[p / 64] >> (p % 64) & 1 == 1;
            assert_eq!(bit, n > 0, "probe {i}: {bound:?} at {p}");
        }
        hits += u32::from(want.iter().any(|&n| n > 0));
        repeats += u32::from(want.iter().any(|&n| n > 1));
    }
    assert!(hits > 400 && hits < 600, "{hits} of 600 probes had a row");
    assert!(repeats > 100, "{repeats} of 600 probes counted a repeat");
}

/// FAILS IF: a value no row holds, or one past the axis, is an error or a row.
#[test]
fn a_value_no_row_holds_has_no_rows() {
    let t = table(&[(3, Width::W64, 0, 50)]);
    let mut c = Cube::new(&t, &t.seal(), 3, &[&[]]).unwrap();
    let rel = c
        .add_nary_relation(&t, 3, &[&[1, 2, 3], &[1, 4, 5]])
        .unwrap();
    let mut rows = [u64::MAX];
    for (at, want) in [(1, 0b11), (7, 0), (64, 0), (u32::MAX, 0)] {
        c.nary_rows_at_into(&t, rel, 0, at, None, &mut rows)
            .unwrap();
        assert_eq!(rows, [want], "column 0 at {at}");
    }
    let empty = c.add_nary_relation(&t, 3, &[]).unwrap();
    c.nary_rows_at_into(&t, empty, 0, 1, None, &mut []).unwrap();
    let mut counts = vec![5i64; c.nary_radix(empty).unwrap()[2]];
    c.nary_counts_into(&t, empty, 2, &[], &mut counts).unwrap();
    assert!(counts.iter().all(|&n| n == 0));
}

/// FAILS IF: a wrong mask, column, relation or frame is answered.
#[test]
fn a_probe_is_refused_by_name() {
    let t = table(&[(3, Width::W64, 0, 50)]);
    let mut c = Cube::new(&t, &t.seal(), 3, &[&[]]).unwrap();
    let rel = c.add_nary_relation(&t, 3, &[&[1, 2, 3]]).unwrap();
    let size = |part, need, have| Err(CubeRefusal::BufferSize { part, need, have });
    let (mut rows, two) = ([0u64], [0u64; 2]);
    let at = |c: &Cube, t: &MapTable, rel, col, under, rows: &mut [u64]| {
        c.nary_rows_at_into(t, rel, col, 1, under, rows)
    };
    assert_eq!(at(&c, &t, rel, 0, None, &mut [0; 2]), size("out", 1, 2));
    assert_eq!(
        at(&c, &t, rel, 0, Some(&two), &mut rows),
        size("rows", 1, 2)
    );
    let col = at(&c, &t, rel, 3, None, &mut rows);
    assert_eq!(col, Err(CubeRefusal::NoSuchColumn(3)));
    let unknown = at(&c, &t, rel + 1, 0, None, &mut rows);
    assert_eq!(unknown, Err(CubeRefusal::UnknownNary(rel + 1)));
    let radix = c.nary_radix(rel).unwrap()[1];
    let mut counts = vec![0i64; radix];
    assert_eq!(
        c.nary_counts_into(&t, rel, 1, &two, &mut counts),
        size("rows", 1, 2)
    );
    assert_eq!(
        c.nary_counts_into(&t, rel, 1, &rows, &mut counts[1..]),
        size("out", radix, radix - 1)
    );
    let mut long = vec![0u64; radix.div_ceil(64) + 1];
    assert_eq!(
        c.nary_reached_into(&t, rel, 1, &rows, &mut long),
        size("out", radix.div_ceil(64), radix.div_ceil(64) + 1)
    );
    let other = table(&[(3, Width::W64, 0, 50)]);
    let foreign = at(&c, &other, rel, 0, None, &mut rows);
    assert!(matches!(foreign, Err(CubeRefusal::Map(_))), "{foreign:?}");
}
