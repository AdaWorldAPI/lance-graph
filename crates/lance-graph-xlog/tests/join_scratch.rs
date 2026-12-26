//! Join terminals over buffers the caller owns, semijoins on either column
//! included, against scalar loops over the duplicated rows.

use lance_graph_dt64::dr::{LocalMap, MapTable, Width};
use lance_graph_xlog::cube::{Cube, CubeRefusal, JoinScratch, View};

type Rows = Vec<(u32, u32)>;

fn rng(mut s: u64) -> impl FnMut() -> u64 {
    move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    }
}

fn table(n: u32) -> MapTable {
    let ids: Vec<u64> = (0..u64::from(n)).collect();
    let mut t = MapTable::new(1, 1);
    t.advance(
        1,
        1,
        vec![(0, Some(LocalMap::prepare(Width::W256, &ids).unwrap()))],
    );
    t
}

/// One side of a join as the test sees it: rows, join column, the value the
/// other column is bound to, and the id set each column must be in.
struct Side {
    rel: u32,
    col: u8,
    bound: Option<u32>,
    only: [bool; 2],
}

impl Side {
    fn random(next: &mut impl FnMut() -> u64, n: u32) -> Self {
        Self {
            rel: (next() % 2) as u32,
            col: (next() % 2) as u8,
            bound: next()
                .is_multiple_of(3)
                .then(|| (next() % u64::from(n)) as u32),
            only: [next().is_multiple_of(2), next().is_multiple_of(2)],
        }
    }

    fn view(&self, c: &mut Cube, t: &MapTable, sets: [u32; 2]) -> View {
        let mut v = c.scan(self.rel).unwrap();
        if let Some(value) = self.bound {
            v = c.bind(t, v, 1 - self.col, value).unwrap();
        }
        for col in 0..2u8 {
            if self.only[usize::from(col)] {
                v = c.restrict(v, col, sets[usize::from(col)]).unwrap();
            }
        }
        v
    }

    /// Rows per join value, counted row by row.
    fn counts(&self, rels: &[Rows; 2], sets: &[Vec<u32>; 2], n: u32) -> Vec<i64> {
        let mut out = vec![0; n as usize];
        for &(x, y) in &rels[self.rel as usize] {
            let row = [x, y];
            let free = row[usize::from(1 - self.col)];
            let kept = self.bound.is_none_or(|b| b == free)
                && (0..2).all(|c| !self.only[c] || sets[c].contains(&row[c]));
            if kept {
                out[row[usize::from(self.col)] as usize] += 1;
            }
        }
        out
    }
}

/// FAILS IF: a terminal over lent buffers answers a join or a semijoin
/// differently from counting the rows, or shows what an earlier join left in
/// the buffers. Pairs repeat, so a count of presences is not a row count.
#[test]
fn semijoins_equal_counting_the_rows() {
    for (n, len, seed) in [(7u32, 40, 1u64), (70, 900, 2), (256, 3000, 3)] {
        let t = table(n);
        let mut next = rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        // Few enough distinct pairs that many occur several times.
        let mut id = |m: u32| (next() % u64::from(m)) as u32;
        let rels: [Rows; 2] = std::array::from_fn(|r| {
            (0..len)
                .map(|_| {
                    let x = id(n);
                    (x, (x * 5 + id(3) + r as u32) % n)
                })
                .collect()
        });
        let sets: [Vec<u32>; 2] =
            std::array::from_fn(|c| (0..n).filter(|x| x % 3 != c as u32).collect());
        let mut c = Cube::new(&t, &t.seal(), 0, &[&rels[0], &rels[1]]).unwrap();
        let ids = [
            c.add_set(&t, &sets[0]).unwrap(),
            c.add_set(&t, &sets[1]).unwrap(),
        ];
        let mut scratch = c.join_scratch();
        // Dirty from the start, and from each join before.
        let mut mask = vec![u64::MAX; (n as usize).div_ceil(64)];
        let mut out = vec![-1i64; n as usize];
        let (mut hits, mut repeats) = (0, 0);
        for i in 0..80 {
            let (l, r) = (Side::random(&mut next, n), Side::random(&mut next, n));
            let (lv, rv) = (l.view(&mut c, &t, ids), r.view(&mut c, &t, ids));
            let join = c.join(lv, l.col, rv, r.col).unwrap();
            let (a, b) = (l.counts(&rels, &sets, n), r.counts(&rels, &sets, n));
            let want: Vec<i64> = a.iter().zip(&b).map(|(x, y)| x * y).collect();

            c.bag_count_into(&t, join, &mut scratch, &mut out).unwrap();
            assert_eq!(out, want, "join {i}");
            c.support_into(&t, join, &mut scratch, &mut mask).unwrap();
            for (p, &w) in want.iter().enumerate() {
                assert_eq!(mask[p / 64] >> (p % 64) & 1 == 1, w > 0, "join {i} at {p}");
            }
            let total: i64 = want.iter().sum();
            let size = c.join_size_with(&t, join, &mut scratch);
            assert_eq!(size, Ok(i128::from(total)), "join {i}");
            c.column_counts_into(&t, lv, l.col, &mut out).unwrap();
            assert_eq!(out, a, "left side of join {i}");
            hits += u32::from(total > 0);
            repeats += u32::from(a.iter().any(|&x| x > 1));
        }
        assert!(hits > 20 && hits < 80, "{hits} of 80 joins had a partner");
        assert!(repeats > 20, "{repeats} of 80 sides had a repeated value");
    }
}

/// A semijoin on the free column asks only which pairs exist, so its support
/// is answered on a tiled cube, where the count (`n²` multiplicities) is
/// refused. FAILS IF: it is refused too, reads the wrong direction, or
/// confuses a tile's local positions with the cube's.
#[test]
fn a_tiled_semijoin_has_a_support() {
    let (lo, hi): (Vec<u64>, Vec<u64>) = ((1..=4).collect(), (101..=104).collect());
    let mut t = MapTable::new(1, 1);
    t.advance(
        1,
        1,
        vec![
            (1, Some(LocalMap::prepare(Width::W256, &lo).unwrap())),
            (2, Some(LocalMap::prepare(Width::W256, &hi).unwrap())),
        ],
    );
    let edges = [(1, 101), (1, 101), (2, 102), (3, 104)];
    let mut c = Cube::new_tiled(&t, &t.seal(), &[1, 2], &[&edges]).unwrap();
    let only = c.add_set(&t, &[101, 104, 3]).unwrap();
    let s = c.scan(0).unwrap();
    let free = c.restrict(s, 1, only).unwrap();
    let join = c.join(free, 0, s, 0).unwrap();
    assert_eq!(c.join_size(&t, join), Err(CubeRefusal::Tiled));
    let keys = c.add_set(&t, &[1, 3]).unwrap();
    let want = c
        .set_mask(&t, &lance_graph_xlog::cube::SetExpr::Set(keys))
        .unwrap();
    let got = c.support(&t, join).unwrap();
    assert_eq!(got, want, "101 and 104 are reached from 1 and 3");
}

/// FAILS IF: a buffer of the wrong length is read past its end, answered
/// partly, or refused without naming it.
#[test]
fn a_buffer_of_another_length_is_refused_by_name() {
    let (t, small) = (table(70), table(5));
    let mut c = Cube::new(&t, &t.seal(), 0, &[&[(0, 1), (1, 2)]]).unwrap();
    let other = Cube::new(&small, &small.seal(), 0, &[&[(0, 1)]]).unwrap();
    let s = c.scan(0).unwrap();
    let join = c.join(s, 1, s, 0).unwrap();
    let size = |part, need, have| Err(CubeRefusal::BufferSize { part, need, have });
    let mut fits: JoinScratch = c.join_scratch();
    let mut tight = other.join_scratch();
    let (mut mask, mut counts) = ([0u64; 2], [7i64; 70]);
    assert_eq!(
        c.support_into(&t, join, &mut tight, &mut mask),
        size("masks", 4, 2)
    );
    assert_eq!(
        c.support_into(&t, join, &mut fits, &mut mask[..1]),
        size("out", 2, 1)
    );
    assert_eq!(
        c.bag_count_into(&t, join, &mut tight, &mut counts),
        size("counts", 140, 10)
    );
    assert_eq!(
        c.bag_count_into(&t, join, &mut fits, &mut counts[..69]),
        size("out", 70, 69)
    );
    assert_eq!(
        c.join_size_with(&t, join, &mut tight),
        Err(CubeRefusal::BufferSize {
            part: "counts",
            need: 140,
            have: 10
        })
    );
    assert_eq!(
        c.column_counts_into(&t, s, 0, &mut counts[..5]),
        size("out", 70, 5)
    );
    assert_eq!(counts, [7; 70], "a refused call writes nothing");
    // Over 64 positions the narrow closure is refused before the buffer.
    let wide = c.closure_into(&t, 0, &mut mask).unwrap_err();
    assert_eq!(wide, CubeRefusal::ClosureWidth(70));
    let short = other.closure_into(&small, 0, &mut mask).unwrap_err();
    assert_eq!(
        short,
        CubeRefusal::BufferSize {
            part: "out",
            need: 5,
            have: 2
        }
    );
    assert_eq!(c.bag_count_into(&t, join, &mut fits, &mut counts), Ok(()));
    assert_eq!(counts.iter().sum::<i64>(), 1);
}
