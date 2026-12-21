//! KRONECKER-02 arm G. Debug correctness and timing, no production changes.
use lance_graph_dt64::dr::{Axis, LocalMap, MapTable, PairDir, PairPlane, Width};
use lance_graph_xlog::cube::Cube;
use quack_mult_lab::{guarded_degrees, FreeRestriction};
use std::{hint::black_box, time::Instant};
fn ns<T>(mut f: impl FnMut() -> T) -> u128 {
    let mut times = [0; 31];
    for v in &mut times {
        let start = Instant::now();
        let a = black_box(f());
        *v = start.elapsed().as_nanos();
        drop(a);
    }
    times.sort();
    times[15]
}
fn main() {
    mixed();
    let mut a = [0u64; 17];
    let mut b = a;
    let mut c = a;
    for i in 0..17 {
        a[i] = 0xaaaaaaaaaaaaaaaa;
        b[i] = 0xcccccccccccccccc;
        c[i] = 0xf0f0f0f0f0f0f0f0;
    }
    let mut s = [0; 17];
    let mut h = s;
    ndarray::simd::mask_ternlog::<0x96>(&a, &b, &c, &mut s);
    ndarray::simd::mask_ternlog::<0xe8>(&a, &b, &c, &mut h);
    for i in 0..17 {
        assert_eq!(s[i], a[i] ^ b[i] ^ c[i]);
        assert_eq!(h[i], (a[i] & b[i]) | (c[i] & (a[i] | b[i])));
    }
    println!(
        "rows,tiles,occurrences,distinct_y,group_prepare_execute_ns,cube_join_size_ns,pair_fold_ns"
    );
    for n in [64usize, 256, 257, 513] {
        let axis = Axis::for_survivors(n);
        let ids: Vec<_> = (0..n as u64).collect();
        let mut t = MapTable::new(1, 1);
        let tiles: Vec<_> = (0..axis.tiles).collect();
        t.advance(
            1,
            1,
            ids.chunks(axis.tile.positions())
                .enumerate()
                .map(|(i, part)| (i as u32, Some(LocalMap::prepare(axis.tile, part).unwrap())))
                .collect(),
        );
        let frame = t.seal();
        let mut pairs = PairPlane::new(&frame, axis, axis);
        let mut r = vec![];
        let mut rel = vec![];
        let mut live = vec![0u64; axis.reserved().div_ceil(64)];
        let mut x = vec![];
        let mut y = vec![];
        let mut oracle = vec![0i64; n];
        for j in 0..n {
            if j % 4 == 0 {
                rel.push((0, j as u32));
                live[j / 64] |= 1 << (j % 64);
            }
            for k in 0..8 {
                let dest = (j * 17 + k) % n;
                for _ in 0..2 {
                    r.push((j as u32, dest as u32));
                    pairs.insert(j, dest).unwrap();
                    x.push(dest as u32);
                    y.push(j as u32);
                    if j % 4 == 0 {
                        oracle[dest] += 1;
                    }
                }
            }
        }
        let members: Vec<u32> = rel.iter().map(|p| p.1).collect();
        let mut mask = vec![u64::MAX; r.len().div_ceil(64)];
        if r.len() % 64 != 0 {
            *mask.last_mut().unwrap() = (1u64 << (r.len() % 64)) - 1;
        }
        let group = || guarded_degrees(&x, &y, &mask, 0, FreeRestriction::Set(&members), n);
        assert_eq!(group(), oracle);
        let mut cube = if axis.tile == Width::W64 || n == 256 {
            Cube::new(&t, &frame, 0, &[&rel, &r]).unwrap()
        } else {
            Cube::new_tiled(&t, &frame, &tiles, &[&rel, &r]).unwrap()
        };
        let id = cube
            .add_nary_relation(&t, 2, &[&[0, 0], &[(n - 1) as u32, 1], &[0, 0]])
            .unwrap();
        let law = cube.cartesian_law(id, &[0, 1]).unwrap();
        let rad = cube.nary_radix(id).unwrap();
        assert_eq!(
            cube.nary_address(id, &law, 1).unwrap(),
            ((n - 1) * rad[1] + 1) as u64
        );
        assert_eq!(
            cube.nary_address(id, &law, 0),
            cube.nary_address(id, &law, 2)
        );
        assert!(cube.cartesian_law(id, &[0, 0]).is_err());
        if n == 256 {
            let big = cube.add_nary_relation(&t, 9, &[&[0u32; 9]]).unwrap();
            assert!(cube
                .cartesian_law(big, &[0, 1, 2, 3, 4, 5, 6, 7, 8])
                .is_err());
        }
        let l = cube.scan(0).unwrap();
        let m = cube.scan(1).unwrap();
        let m = cube.bind(&t, m, 1, 0).unwrap();
        let j = cube.join(l, 1, m, 0).unwrap();
        let count = || cube.join_size(&t, j).unwrap();
        let distinct = || {
            pairs
                .row(&frame, PairDir::Backward, 0)
                .unwrap()
                .iter()
                .zip(&live)
                .map(|(a, b)| (a & b).count_ones())
                .sum::<u32>()
        };
        assert_eq!(count(), oracle[0] as i128);
        assert_eq!(distinct() as i64 * 2, oracle[0]);
        assert_eq!(
            cube.support(&t, j)
                .unwrap()
                .iter()
                .map(|x| x.count_ones())
                .sum::<u32>(),
            distinct()
        );
        println!(
            "{n},{},{},{},{},{},{}",
            tiles.len(),
            count(),
            distinct(),
            ns(group),
            ns(count),
            ns(distinct)
        );
        let other = MapTable::new(1, 1);
        assert!(pairs.row(&other.seal(), PairDir::Backward, 0).is_err());
        t.advance(2, 1, vec![]);
        assert!(t.frames().check(&frame).is_err());
        assert!(pairs.row(&t.seal(), PairDir::Backward, 0).is_err());
    }
}
// The same DR256 domain can supply five independent logical variables.
// Three observations occupy two distinct coordinates.
fn mixed() {
    let mut t = MapTable::new(1, 1);
    let a: Vec<u64> = (0..256).collect();
    let b: Vec<u64> = (300..364).collect();
    t.advance(
        1,
        1,
        vec![
            (0, Some(LocalMap::prepare(Width::W256, &a).unwrap())),
            (1, Some(LocalMap::prepare(Width::W64, &b).unwrap())),
        ],
    );
    let mut cube = Cube::new_tiled(&t, &t.seal(), &[0, 1], &[]).unwrap();
    let last = [255, 255, 255, 255, 255, 363];
    let id = cube
        .add_nary_relation_on(
            &t,
            &[&[0], &[0], &[0], &[0], &[0], &[1]],
            &[&[0, 0, 0, 0, 0, 300], &last, &last],
        )
        .unwrap();
    let law = cube.cartesian_law(id, &[0, 1, 2, 3, 4, 5]).unwrap();
    let rad = cube.nary_radix(id).unwrap();
    assert_eq!(rad, vec![256, 256, 256, 256, 256, 64]);
    let planes: Vec<Vec<u64>> = rad.iter().map(|n| vec![u64::MAX; n / 64]).collect();
    let cardinality = || {
        planes
            .iter()
            .map(|p| p.iter().map(|w| u64::from(w.count_ones())).sum::<u64>())
            .try_fold(1u64, u64::checked_mul)
            .unwrap()
    };
    assert_eq!(cardinality(), 1 << 46);
    assert_eq!(cube.nary_address(id, &law, 2).unwrap(), cardinality() - 1);
    assert_eq!(cube.nary_rows(id).unwrap(), 3);
    assert_eq!(cube.nary_support(&t, id).unwrap(), 2);
    eprintln!(
        "mixed: {} virtual, 3 observed, 2 distinct, 168 mask bytes, count {} ns (debug)",
        cardinality(),
        ns(cardinality)
    );
}
