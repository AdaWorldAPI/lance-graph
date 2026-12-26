//! An edge change writes its own cell: after every add and retire, a cube
//! whose planes and counts were already built answers as one built from the
//! same rows.

use lance_graph_dt64::dr::{LocalMap, MapTable, PairDir, Width};
use lance_graph_dt64::{relation_rows, RelNo};
use lance_graph_xlog::cube::{Atom, Cube, CubeRefusal, EdgeOp, Restrict, SetExpr};

const N: u32 = 60;

fn rng(mut s: u64) -> impl FnMut() -> u64 {
    move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    }
}

fn table() -> MapTable {
    let ids: Vec<u64> = (0..u64::from(N)).collect();
    let mut t = MapTable::new(1, 1);
    t.advance(
        1,
        1,
        vec![(0, Some(LocalMap::prepare(Width::W256, &ids).unwrap()))],
    );
    t
}

/// Everything the planes and counts answer, for relation 0.
fn answers(c: &mut Cube, t: &MapTable) -> Vec<Vec<u64>> {
    let set = c
        .add_set(t, &(0..N).step_by(3).collect::<Vec<_>>())
        .unwrap();
    let mut out = Vec::new();
    for dir in [PairDir::Forward, PairDir::Backward] {
        let rows = relation_rows(c, RelNo::from(0u32), c.frame(), dir).unwrap();
        out.push(rows.as_words().to_vec());
    }
    for col in 0..2 {
        let s = c.scan(0).unwrap();
        for side in [s, c.restrict(s, 1 - col, set).unwrap()] {
            let counts = c.column_counts(t, side, col).unwrap();
            out.push(counts.iter().map(|&x| x as u64).collect());
        }
        // One bound value, so the count of single pairs is read too.
        let b = c.bind(t, s, 1 - col, 3).unwrap();
        for (left, right) in [(s, s), (b, s), (b, b)] {
            let join = c.join(left, col, right, col).unwrap();
            out.push(c.support(t, join).unwrap());
            let counts = c.bag_count(t, join).unwrap();
            out.push(counts.iter().map(|&x| x as u64).collect());
        }
        let b = c.restrict(b, 1 - col, set).unwrap();
        let counts = c.column_counts(t, b, col).unwrap();
        out.push(counts.iter().map(|&x| x as u64).collect());
    }
    let atom = |a, b| Atom {
        rel: 0,
        vars: [a, b],
    };
    let restrict = [Restrict {
        var: 0,
        set: SetExpr::reach(0, SetExpr::Set(set), SetExpr::column(0, 1)),
    }];
    let body = c
        .body_answer_restricted(t, &[atom(0, 1), atom(1, 2)], 3, &restrict)
        .unwrap();
    out.push(vec![body.count]);
    out.extend(body.support);
    let (closure, stats) = c.closure(t, 0).unwrap();
    out.push(closure.rows().to_vec());
    out.push(vec![stats.rows_composed]);
    out
}

/// The bag the test keeps: retiring an absent edge does nothing.
fn apply(rows: &mut Vec<(u32, u32)>, op: EdgeOp, e: (u32, u32)) {
    match op {
        EdgeOp::Add => rows.push(e),
        EdgeOp::Retire => {
            if let Some(i) = rows.iter().position(|&r| r == e) {
                rows.swap_remove(i);
            }
        }
    }
}

/// FAILS IF: a changed plane or count differs from one built from the rows:
/// a carry or borrow is wrong, a repeat is lost, the last copy of a pair
/// leaves its bit behind, an absent retire writes something, or a refold or a
/// staged batch leaves the planes of another state. Changes hit few pairs, so
/// multiplicities climb and return to zero.
#[test]
fn every_change_equals_a_cube_built_from_the_rows() {
    let t = table();
    for seed in 1..=6u64 {
        let mut next = rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut edge = || {
            let r = next();
            ((r % 6) as u32, (r / 6 % 5) as u32 + 1, r / 30)
        };
        // Odd seeds start without a repeated pair.
        let mut rows: Vec<(u32, u32)> = (0..N - 1).map(|x| (x, x + 1)).collect();
        if seed % 2 == 0 {
            rows.extend([(1, 2), (1, 2), (4, 5)]);
        }
        let mut c = Cube::new(&t, &t.seal(), 0, &[&rows]).unwrap();
        // On half the seeds the counts exist before the first change.
        if seed > 3 {
            answers(&mut c, &t);
        }
        let (mut absent, mut highest) = (0, 0);
        for step in 0..70 {
            let mut batch = Vec::new();
            for _ in 0..1 + step % 3 {
                let (x, y, r) = edge();
                // More adds at first, more retires later.
                let add = r % 10 < if step < 35 { 7 } else { 2 };
                batch.push((if add { EdgeOp::Add } else { EdgeOp::Retire }, (x, y)));
            }
            for &(op, e) in &batch {
                absent += u32::from(op == EdgeOp::Retire && !rows.contains(&e));
                apply(&mut rows, op, e);
                highest = highest.max(rows.iter().filter(|&&r| r == e).count());
            }
            if step % 5 == 4 {
                let ops: Vec<_> = batch.iter().map(|&(op, (x, y))| (0, op, x, y)).collect();
                let staged = c.stage(&t, None, &ops).unwrap();
                c.commit(&t, &t.seal(), staged).unwrap();
            } else {
                for &(op, (x, y)) in &batch {
                    match op {
                        EdgeOp::Add => c.add_edge(&t, 0, x, y).unwrap(),
                        EdgeOp::Retire => c.retire_edge(&t, 0, x, y).unwrap(),
                    }
                }
            }
            if step % 17 == 16 {
                c.refold(0).unwrap();
            }
            // Read on some steps only, so changes also meet each other.
            if step % 2 == 0 {
                let mut fresh = Cube::new(&t, &t.seal(), 0, &[&rows]).unwrap();
                assert_eq!(
                    answers(&mut c, &t),
                    answers(&mut fresh, &t),
                    "seed {seed} step {step}: {batch:?}"
                );
            }
        }
        assert!(absent > 5, "seed {seed}: {absent} absent retires");
        assert!(highest >= 4, "seed {seed}: at most {highest} copies");
    }
}

/// Only presence is ever read here, so no counts exist and a retire has to
/// find out from the rows and the log whether another copy remains. One tile
/// and two. FAILS IF: a retire removes a pair that still has a copy, or
/// leaves one that has none, or takes a copy off a pair for a retire that
/// came before it was added.
#[test]
fn a_presence_read_follows_changes_without_counts() {
    for tiles in [1u32, 2] {
        let mut t = MapTable::new(1, 1);
        let map = |i: u32| {
            let ids: Vec<u64> = (u64::from(i) * 1000..).take(40).collect();
            (i, Some(LocalMap::prepare(Width::W256, &ids).unwrap()))
        };
        t.advance(1, 1, (0..tiles).map(map).collect());
        let own: Vec<u32> = (0..tiles).collect();
        // The far end sits on the last tile.
        let far = (tiles - 1) * 1000;
        let build = |rows: &[(u32, u32)]| match tiles {
            1 => Cube::new(&t, &t.seal(), 0, &[rows]).unwrap(),
            _ => Cube::new_tiled(&t, &t.seal(), &own, &[rows]).unwrap(),
        };
        let planes = |c: &mut Cube| {
            let [f, b] = [PairDir::Forward, PairDir::Backward].map(|dir| {
                let rows = relation_rows(c, RelNo::from(0u32), c.frame(), dir).unwrap();
                rows.as_words().to_vec()
            });
            // The join values, from whole columns and from one bound row.
            let s = c.scan(0).unwrap();
            let one = c.bind(&t, s, 0, 1).unwrap();
            let join = c.join(one, 1, s, 1).unwrap();
            let sources = c.set_mask(&t, &SetExpr::column(0, 0)).unwrap();
            [f, b, c.support(&t, join).unwrap(), sources]
        };
        let mut rows = vec![(1, far + 2), (1, far + 2), (3, far + 4)];
        let mut c = build(&rows);
        let mut next = rng(0xF1A7 + u64::from(tiles));
        assert_eq!(planes(&mut c), planes(&mut build(&rows)));
        let (mut kept, mut gone, mut early) = (0, 0, 0);
        for step in 0..150 {
            let r = next();
            let e = ((r % 3) as u32, far + (r / 3 % 3) as u32);
            let op = if (r / 9).is_multiple_of(2) {
                EdgeOp::Add
            } else {
                EdgeOp::Retire
            };
            let copies = rows.iter().filter(|&&x| x == e).count();
            match (op, copies) {
                (EdgeOp::Retire, 0) => early += 1,
                (EdgeOp::Retire, 1) => gone += 1,
                (EdgeOp::Retire, _) => kept += 1,
                _ => {}
            }
            apply(&mut rows, op, e);
            match op {
                EdgeOp::Add => c.add_edge(&t, 0, e.0, e.1).unwrap(),
                EdgeOp::Retire => c.retire_edge(&t, 0, e.0, e.1).unwrap(),
            }
            assert_eq!(
                planes(&mut c),
                planes(&mut build(&rows)),
                "{tiles} tiles, {step}"
            );
        }
        assert!(
            kept > 10 && gone > 10 && early > 10,
            "{kept} {gone} {early}"
        );
    }
}

/// A batch of retires is not a scan of the rows per retire. FAILS IF: a batch
/// takes more than one pair scan on two tiles, or any on one; the answer after
/// a batch without a read in between differs from a cube built from the rows.
#[test]
fn a_batch_of_retires_equals_a_cube_built_from_the_rows() {
    for tiles in [1u32, 2] {
        let mut t = MapTable::new(1, 1);
        let map = |i: u32| {
            let ids: Vec<u64> = (u64::from(i) * 100..).take(100).collect();
            (i, Some(LocalMap::prepare(Width::W256, &ids).unwrap()))
        };
        t.advance(1, 1, (0..tiles).map(map).collect());
        let own: Vec<u32> = (0..tiles).collect();
        let build = |rows: &[(u32, u32)]| match tiles {
            1 => Cube::new(&t, &t.seal(), 0, &[rows]).unwrap(),
            _ => Cube::new_tiled(&t, &t.seal(), &own, &[rows]).unwrap(),
        };
        let mut next = rng(0xBA7C + u64::from(tiles));
        let mut id = || (next() % u64::from(100 * tiles)) as u32;
        let mut rows: Vec<(u32, u32)> = (0..600).map(|_| (id(), id())).collect();
        rows.extend_from_within(..300);
        let read = |c: &Cube| {
            [PairDir::Forward, PairDir::Backward].map(|dir| {
                let rows = relation_rows(c, RelNo::from(0u32), c.frame(), dir).unwrap();
                rows.as_words().to_vec()
            })
        };
        let mut c = build(&rows);
        for batch in [1usize, 2, 90, 1, 200] {
            // Presence only: no count is built by the read.
            assert_eq!(read(&c), read(&build(&rows)), "before {batch}");
            let scans = c.stats().pair_scans;
            for i in 0..batch {
                let e = rows[(i * 7) % rows.len()];
                c.retire_edge(&t, 0, e.0, e.1).unwrap();
                apply(&mut rows, EdgeOp::Retire, e);
                if i % 5 == 0 {
                    let e = (id(), id());
                    c.add_edge(&t, 0, e.0, e.1).unwrap();
                    apply(&mut rows, EdgeOp::Add, e);
                }
            }
            assert_eq!(c.stats().pair_scans - scans, u64::from(tiles) - 1);
        }
        assert_eq!(read(&c), read(&build(&rows)));
        assert!(rows.len() > 500);
    }
}

/// Edges `(1, 2)` twice, then id 3 joins the map and `(3, 2)` is added.
/// FAILS IF: counts built before the map grew are still read after it, by a
/// commit or by a rebase.
#[test]
fn counts_do_not_outlive_the_map_they_were_built_under() {
    for by_commit in [true, false] {
        let grown = LocalMap::prepare(Width::W256, &[1, 2, 3]).unwrap();
        let mut t = MapTable::new(1, 1);
        let first = LocalMap::prepare(Width::W256, &[1, 2]).unwrap();
        t.advance(1, 1, vec![(0, Some(first))]);
        let mut c = Cube::new(&t, &t.seal(), 0, &[&[(1, 2), (1, 2)]]).unwrap();
        let set = c.add_set(&t, &[1, 2]).unwrap();
        let from = |c: &mut Cube, set| {
            let all = c.scan(0).unwrap();
            c.restrict(all, 0, set).unwrap()
        };
        let old = from(&mut c, set);
        assert_eq!(c.column_counts(&t, old, 1).unwrap(), [0, 2]);
        let staged = c
            .stage(&t, Some((0, &grown)), &[(0, EdgeOp::Add, 3, 2)])
            .unwrap();
        t.advance(1, 1, vec![(0, Some(grown))]);
        let f = t.seal();
        if by_commit {
            c.commit(&t, &f, staged).unwrap();
        } else {
            c.rebase(&t, &f).unwrap();
            c.add_edge(&t, 0, 3, 2).unwrap();
        }
        let all = c.add_set(&t, &[1, 2, 3]).unwrap();
        let now = from(&mut c, all);
        assert_eq!(c.column_counts(&t, now, 1).unwrap(), [0, 3, 0]);
    }
}

/// FAILS IF: a value no tile holds, bound on a changed relation or beside a
/// set, counts or reaches a row.
#[test]
fn an_unmapped_bind_on_a_changed_relation_reaches_nothing() {
    let mut t = MapTable::new(1, 1);
    let map = LocalMap::prepare(Width::W256, &[1, 2, 3]).unwrap();
    t.advance(1, 1, vec![(0, Some(map))]);
    let mut c = Cube::new(&t, &t.seal(), 0, &[&[(1, 2)]]).unwrap();
    let set = c.add_set(&t, &[1, 2]).unwrap();
    for changed in [false, true] {
        if changed {
            c.add_edge(&t, 0, 2, 1).unwrap();
        }
        let all = c.scan(0).unwrap();
        for (id, rows) in [(4242, 0), (1, 1)] {
            let bound = c.bind(&t, all, 0, id).unwrap();
            // Its rows by column 1, and beside a set on that column.
            for v in [bound, c.restrict(bound, 1, set).unwrap()] {
                let counts = c.column_counts(&t, v, 1).unwrap();
                assert_eq!(counts.iter().sum::<i64>(), rows, "{id} {changed}");
                let join = c.join(v, 1, all, 1).unwrap();
                let reached = c.support(&t, join).unwrap();
                assert_eq!(reached[0].count_ones(), rows as u32, "{id} {changed}");
            }
        }
    }
}

/// FAILS IF: a tiled cube, which refuses counts over a set on the free column,
/// has written into the caller's buffer by then.
#[test]
fn a_refused_count_leaves_the_buffer_as_it_was() {
    let mut t = MapTable::new(1, 1);
    let map = |i: u32, ids: &[u64]| (i, Some(LocalMap::prepare(Width::W256, ids).unwrap()));
    t.advance(1, 1, vec![map(0, &[1, 2]), map(1, &[101])]);
    let mut c = Cube::new_tiled(&t, &t.seal(), &[0, 1], &[&[(1, 101)]]).unwrap();
    let set = c.add_set(&t, &[101]).unwrap();
    let all = c.scan(0).unwrap();
    let v = c.restrict(all, 1, set).unwrap();
    let mut out = vec![7i64; 2 * 256];
    let refused = c.column_counts_into(&t, v, 0, &mut out);
    assert_eq!(refused, Err(CubeRefusal::Tiled));
    assert!(out.iter().all(|&x| x == 7));
}
