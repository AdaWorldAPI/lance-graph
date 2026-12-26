//! A fold allocates per call, never per bound position; over buffers the
//! caller owns it allocates nothing.
//!
//! Own test binary: it installs a counting global allocator, which would
//! count every other test in a shared binary.

mod counting;

use counting::seen;
use lance_graph_dt64::dr::{LocalMap, MapTable, Width};
use lance_graph_dt64::relation::{RelNo, RelationSource};
use lance_graph_xlog::cube::{Atom, Cube, OperandPlane, PresenceAtom, Restrict, SetExpr};

/// Allocations this thread has made so far.
fn allocs() -> u64 {
    seen().0
}

/// Allocations of one triangle-body fold over `n` positions, the pair planes
/// already built.
fn fold_allocations(n: u32) -> u64 {
    let edges = |k: u32| -> Vec<(u32, u32)> { (0..n).map(|x| (x, (x + k) % n)).collect() };
    let (e1, e2, e3) = (edges(1), edges(2), edges(3));
    let ids: Vec<u64> = (0..u64::from(n)).collect();
    let mut t = MapTable::new(1, 1);
    t.advance(
        1,
        1,
        vec![(0, Some(LocalMap::prepare(Width::W256, &ids).unwrap()))],
    );
    let cube = Cube::new(&t, &t.seal(), 0, &[&e1, &e2, &e3]).unwrap();
    let body = [
        Atom {
            rel: 0,
            vars: [0, 1],
        },
        Atom {
            rel: 1,
            vars: [1, 2],
        },
        Atom {
            rel: 2,
            vars: [0, 2],
        },
    ];
    // Builds the lazily cached pair planes, so they are not counted below.
    let warm = cube.body_pair(&t, &body, 3, &[], [0, 2]).unwrap();
    assert!(!warm.is_empty(), "every x has a triangle (x, x+1, x+3)");
    let before = allocs();
    let ans = cube.body_pair(&t, &body, 3, &[], [0, 2]).unwrap();
    let after = allocs();
    assert_eq!(ans.pairs(), u64::from(n), "one (x, x+3) per x");
    after - before
}

/// FAILS IF: the walk allocates per bound position: the allocations of one
/// fold grow with the number of positions it binds.
#[test]
fn a_fold_allocates_the_same_at_64_and_256_positions() {
    let small = fold_allocations(64);
    let large = fold_allocations(256);
    assert_eq!(
        small, large,
        "64 positions: {small}, 256 positions: {large}"
    );
}

fn atom(rel: u32, a: u8, b: u8) -> Atom {
    Atom { rel, vars: [a, b] }
}

/// FAILS IF: a body terminal over lent buffers allocates on a second call:
/// a triangle with a semijoin whose set runs a relation column, a boolean
/// node and a reach; a chain of eight variables, which splits; and a
/// projection with a presence operand.
#[test]
fn a_body_over_lent_buffers_allocates_nothing() {
    let n = 256u32;
    let edges = |k: u32| -> Vec<(u32, u32)> { (0..n).map(|x| (x, (x + k) % n)).collect() };
    let (e1, e2, e3) = (edges(1), edges(2), edges(3));
    let ids: Vec<u64> = (0..u64::from(n)).collect();
    let mut t = MapTable::new(1, 1);
    t.advance(
        1,
        1,
        vec![(0, Some(LocalMap::prepare(Width::W256, &ids).unwrap()))],
    );
    let mut cube = Cube::new(&t, &t.seal(), 0, &[&e1, &e2, &e3]).unwrap();
    let low = cube.add_set(&t, &(0..100).collect::<Vec<_>>()).unwrap();
    let one = cube.add_set(&t, &[0]).unwrap();

    let triangle = [atom(0, 0, 1), atom(1, 1, 2), atom(2, 0, 2)];
    let chain: Vec<Atom> = (0..7).map(|i| atom(u32::from(i) % 3, i, i + 1)).collect();
    // Reached from 0 along +1 inside 0..100: all of 0..100.
    let reach = SetExpr::reach(0, SetExpr::Set(one), SetExpr::Set(low));
    let restrict = [Restrict {
        var: 0,
        set: SetExpr::and(SetExpr::column(1, 0), reach),
    }];
    // One scratch for all three bodies.
    let mut scratch = cube.body_scratch(8, 7, 1, &restrict);
    let mut operand = cube.pair_buffer().unwrap();
    let mut out = cube.pair_buffer().unwrap();
    cube.body_pair_into(
        &t,
        &triangle,
        &[],
        3,
        &[],
        &[],
        [0, 2],
        &mut scratch,
        &mut operand,
    )
    .unwrap();
    let (mut sup3, mut sup8) = ([0u64; 3 * 4], [0u64; 8 * 4]);
    for call in 0..2 {
        let before = allocs();
        let tri = cube
            .body_answer_into(&t, &triangle, 3, &restrict, &mut scratch, &mut sup3)
            .unwrap();
        let after_tri = allocs();
        let long = cube
            .body_answer_into(&t, &chain, 8, &[], &mut scratch, &mut sup8)
            .unwrap();
        let after_long = allocs();
        let plane = cube.borrow_relation(RelNo::from(0u32)).unwrap();
        let over = [
            PresenceAtom {
                plane: OperandPlane::Lent { plane, tile: 0 },
                vars: [1, 2],
            },
            PresenceAtom {
                plane: (&operand).into(),
                vars: [0, 1],
            },
        ];
        cube.body_pair_into(
            &t,
            &[],
            &over,
            3,
            &[[0, 2]],
            &[],
            [0, 2],
            &mut scratch,
            &mut out,
        )
        .unwrap();
        let after_pair = allocs();
        assert_eq!((tri, long, out.pairs()), (100, 256, 256));
        assert!(out.contains(0, 4), "3 by the triangle, then 1");
        if call == 1 {
            assert_eq!(
                [
                    after_tri - before,
                    after_long - after_tri,
                    after_pair - after_long
                ],
                [0, 0, 0],
                "triangle, chain of 8, projection over a lent and a copied operand"
            );
        }
    }
}

/// FAILS IF: a join terminal, a semijoin on either column of a side, a column
/// count or a closure over lent buffers allocates on a second call.
#[test]
fn joins_and_semijoins_over_lent_buffers_allocate_nothing() {
    let n = 60u32;
    let ids: Vec<u64> = (0..u64::from(n)).collect();
    let mut t = MapTable::new(1, 1);
    t.advance(
        1,
        1,
        vec![(0, Some(LocalMap::prepare(Width::W256, &ids).unwrap()))],
    );
    // Every pair twice, so a count differs from a presence.
    let e1: Vec<(u32, u32)> = (0..2 * n).map(|x| (x % n, (x + 1) % n)).collect();
    let mut cube = Cube::new(&t, &t.seal(), 0, &[&e1, &e1]).unwrap();
    let low = cube.add_set(&t, &(0..20).collect::<Vec<_>>()).unwrap();
    let (a, b) = (cube.scan(0).unwrap(), cube.scan(1).unwrap());
    let plain = cube.join(a, 1, b, 0).unwrap();
    // Left: semijoin on the free column; right: on the join column; and a
    // bound side restricted on the column it is bound at.
    let free = cube.restrict(a, 0, low).unwrap();
    let on_join = cube.restrict(b, 0, low).unwrap();
    let semi = cube.join(free, 1, on_join, 0).unwrap();
    let bound = cube.bind(&t, a, 0, 3).unwrap();
    let bound = cube.restrict(bound, 0, low).unwrap();
    let one = cube.join(bound, 1, b, 0).unwrap();

    let mut scratch = cube.join_scratch();
    let (mut mask, mut counts, mut rows) = ([0u64; 1], [0i64; 60], [0u64; 60]);
    let mut per_call = [u64::MAX; 2];
    for calls in &mut per_call {
        let before = allocs();
        for (join, positions, total) in [(plain, 60, 240), (semi, 19, 76), (one, 1, 4)] {
            cube.support_into(&t, join, &mut scratch, &mut mask)
                .unwrap();
            assert_eq!(mask[0].count_ones(), positions);
            cube.bag_count_into(&t, join, &mut scratch, &mut counts)
                .unwrap();
            assert_eq!(counts.iter().sum::<i64>(), total);
            assert_eq!(
                cube.join_size_with(&t, join, &mut scratch),
                Ok(i128::from(total))
            );
        }
        cube.column_counts_into(&t, free, 1, &mut counts).unwrap();
        assert_eq!(counts.iter().sum::<i64>(), 40);
        cube.closure_into(&t, 0, &mut rows).unwrap();
        assert!(rows.iter().all(|&r| r == (1 << 60) - 1), "one cycle");
        *calls = allocs() - before;
    }
    assert_eq!(per_call[1], 0);
}

/// FAILS IF: an edge change drops the plane or the counts of its relation, so
/// the read after it builds them again, or folds the lanes to read a body.
/// The log is given room first; its own growth is not what is measured.
#[test]
fn an_edge_change_and_the_read_after_it_allocate_nothing() {
    let n = 60u32;
    let ids: Vec<u64> = (0..u64::from(n)).collect();
    let mut t = MapTable::new(1, 1);
    t.advance(
        1,
        1,
        vec![(0, Some(LocalMap::prepare(Width::W256, &ids).unwrap()))],
    );
    let mut e1: Vec<(u32, u32)> = (0..n).map(|x| (x, (x + 1) % n)).collect();
    e1.push((0, 1));
    let mut cube = Cube::new(&t, &t.seal(), 0, &[&e1]).unwrap();
    let all = cube.add_set(&t, &(0..n).collect::<Vec<_>>()).unwrap();
    let scan = cube.scan(0).unwrap();
    let side = cube.restrict(scan, 0, all).unwrap();
    let join = cube.join(scan, 1, scan, 1).unwrap();
    let mut lanes = cube.join_scratch();
    let mut keys = [0u64; 1];
    let body = [atom(0, 0, 1), atom(0, 1, 2)];
    let mut scratch = cube.body_scratch(3, 2, 0, &[]);
    let (mut counts, mut rows, mut support) = ([0i64; 60], [0u64; 60], [0u64; 3]);
    // Five operations leave the log room for three more.
    for _ in 0..5 {
        cube.add_edge(&t, 0, 7, 8).unwrap();
    }
    let mut read = |cube: &Cube| {
        // An unrestricted join, too: the changed relation's lanes are not
        // folded for it.
        cube.bag_count_into(&t, join, &mut lanes, &mut counts)
            .unwrap();
        cube.support_into(&t, join, &mut lanes, &mut keys).unwrap();
        assert_eq!(keys[0], (1 << 60) - 1);
        let squared = counts[8];
        cube.column_counts_into(&t, side, 1, &mut counts).unwrap();
        assert_eq!(squared, counts[8] * counts[8]);
        cube.closure_into(&t, 0, &mut rows).unwrap();
        let paths = cube
            .body_answer_into(&t, &body, 3, &[], &mut scratch, &mut support)
            .unwrap();
        (counts[8], paths)
    };
    assert_eq!(read(&cube), (6, 60));
    let before = allocs();
    // One copy fewer: the pair stays.
    cube.retire_edge(&t, 0, 7, 8).unwrap();
    assert_eq!(read(&cube), (5, 60));
    // A new pair: 20 -> 40 -> 41 and 19 -> 20 -> 40.
    cube.add_edge(&t, 0, 20, 40).unwrap();
    assert_eq!(read(&cube), (5, 62));
    // Its only copy leaves.
    cube.retire_edge(&t, 0, 20, 40).unwrap();
    assert_eq!(read(&cube), (5, 60));
    assert_eq!(allocs() - before, 0);
}

/// FAILS IF: a form that owns its buffers reserves lanes it never writes: the
/// count lanes for a support, 8 bytes per side and position against its bits.
#[test]
fn a_support_reserves_no_count_lanes() {
    let n = 256u32;
    let ids: Vec<u64> = (0..u64::from(n)).collect();
    let mut t = MapTable::new(1, 1);
    let map = LocalMap::prepare(Width::W256, &ids).unwrap();
    t.advance(1, 1, vec![(0, Some(map))]);
    let next: Vec<_> = (0..n).map(|x| (x, (x + 1) % n)).collect();
    let mut cube = Cube::new(&t, &t.seal(), 0, &[&next]).unwrap();
    let s = cube.scan(0).unwrap();
    let join = cube.join(s, 1, s, 0).unwrap();
    // Folds the lanes, which stay.
    cube.support(&t, join).unwrap();
    cube.bag_count(&t, join).unwrap();
    let bytes = |f: &dyn Fn()| {
        let before = seen().1;
        f();
        seen().1 - before
    };
    let support = bytes(&|| drop(cube.support(&t, join).unwrap()));
    let count = bytes(&|| drop(cube.bag_count(&t, join).unwrap()));
    // The answer and one lane per side, 256 bits or 256 counts each.
    assert_eq!((support, count), (3 * 32, 3 * 2048));
}
