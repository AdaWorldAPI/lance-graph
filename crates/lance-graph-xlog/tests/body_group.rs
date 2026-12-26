//! The witnesses of a body counted by one variable
//! ([`Cube::body_group_counts_into`]) and by two
//! ([`Cube::body_group_pair_counts`]) against nested loops over the pairs.

mod counting;

use std::collections::HashSet;

use lance_graph_dt64::dr::{LocalMap, MapTable, Width};
use lance_graph_xlog::cube::{
    Atom, BodyRefusal, Cube, CubeRefusal, PresenceAtom, Restrict, SetExpr, MAX_BODY_VARS,
};

type Pairs = Vec<(u32, u32)>;

fn cube(n: u32, rels: &[Pairs]) -> (MapTable, Cube) {
    let ids: Vec<u64> = (0..u64::from(n)).collect();
    let mut t = MapTable::new(1, 1);
    let map = LocalMap::prepare(Width::W256, &ids).unwrap();
    t.advance(1, 1, vec![(0, Some(map))]);
    let slices: Vec<&[(u32, u32)]> = rels.iter().map(Vec::as_slice).collect();
    let c = Cube::new(&t, &t.seal(), 0, &slices).unwrap();
    (t, c)
}

fn atoms(list: &[(u32, u8, u8)]) -> Vec<Atom> {
    let atom = |&(rel, a, b)| Atom { rel, vars: [a, b] };
    list.iter().map(atom).collect()
}

/// Every binding of `k` variables over `0..n`, one loop per variable.
fn by_loops(n: u32, k: usize, holds: impl Fn(&[u32]) -> bool) -> Vec<Vec<u32>> {
    let mut out = Vec::new();
    let mut at = vec![0u32; k];
    'all: loop {
        if holds(&at) {
            out.push(at.clone());
        }
        for x in at.iter_mut() {
            *x += 1;
            if *x < n {
                continue 'all;
            }
            *x = 0;
        }
        return out;
    }
}

/// FAILS IF: a group's count drops or repeats a binding, a repeated pair
/// counts twice, a constraint is lost (atom, operand, distinctness, set), an
/// independent part is not multiplied, a buffer's old content shows, a pair
/// of positions is missing, repeated or out of order, or a call allocates.
#[test]
fn a_group_counts_its_bindings() {
    let mut s = 0xB0D1_u64;
    let mut below = move |n: u32| {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s % u64::from(n)) as u32
    };
    let mut seen = [0u32; 4];
    let mut shared = 0;
    for (n, len, most, bodies) in [(9u32, 26, 4usize, 160), (70, 420, 3, 12)] {
        let rels: Vec<Pairs> = (0..4)
            .map(|_| {
                // Repeats included; the last id is in no pair.
                let mut r: Pairs = (0..len).map(|_| (below(n - 1), below(n - 1))).collect();
                r.extend_from_within(..len / 3);
                r
            })
            .collect();
        let has: Vec<HashSet<(u32, u32)>> =
            rels.iter().map(|r| r.iter().copied().collect()).collect();
        let (t, mut c) = cube(n, &rels);
        let thirds: Vec<u32> = (0..n).filter(|x| x % 3 != 1).collect();
        let set = c.add_set(&t, &thirds).unwrap();
        let operand = c
            .body_pair(&t, &atoms(&[(3, 1, 0)]), 2, &[], [0, 1])
            .unwrap();
        let mut scratch = c.body_scratch(MAX_BODY_VARS, 6, 1, &[]);
        let mut out = vec![u64::MAX; n as usize];
        // Builds the planes, which stay.
        c.body_answer(&t, &atoms(&[(0, 0, 1), (1, 0, 1), (2, 0, 1)]), 2)
            .unwrap();
        for i in 0..bodies {
            let k = 2 + below(most as u32 - 1) as usize;
            // Each variable gets an atom, so a body of four can fall apart.
            let mut list = Vec::new();
            for v in 0..k as u8 {
                let o = (v + 1 + below(k as u32 - 1) as u8) % k as u8;
                let (a, b) = if below(2) == 0 { (v, o) } else { (o, v) };
                list.push((below(3), a, b));
            }
            let split = k == 4 && i % 4 == 0;
            if split {
                list = vec![(below(3), 0, 2), (below(3), 3, 1)];
            }
            let body = atoms(&list);
            let over = [PresenceAtom {
                plane: (&operand).into(),
                vars: [1, 0],
            }];
            let over = &over[..usize::from(i % 3 == 0 && !split)];
            let distinct = &[[0, k as u8 - 1]][..usize::from(i % 5 < 2 && !split)];
            let restrict = Restrict {
                var: (i % k) as u8,
                set: SetExpr::Set(set),
            };
            let restrict = &[restrict][..usize::from(i % 2 == 0)];
            let holds = |at: &[u32]| {
                let v = |x: u8| at[usize::from(x)];
                list.iter()
                    .all(|&(r, a, b)| has[r as usize].contains(&(v(a), v(b))))
                    && over.iter().all(|_| has[3].contains(&(at[0], at[1])))
                    && distinct.iter().all(|&[a, b]| v(a) != v(b))
                    && restrict.iter().all(|r| v(r.var) % 3 != 1)
            };
            let bindings = by_loops(n, k, holds);
            for group in 0..k {
                let mut want = vec![0u64; n as usize];
                for b in &bindings {
                    want[b[group] as usize] += 1;
                }
                let before = counting::seen();
                c.body_group_counts_into(
                    &t,
                    &body,
                    over,
                    k,
                    distinct,
                    restrict,
                    group as u8,
                    &mut scratch,
                    &mut out,
                )
                .unwrap();
                assert_eq!(counting::seen(), before, "body {i} allocated");
                assert_eq!(out, want, "body {i} by {group}: {list:?}");
                if over.is_empty() && distinct.is_empty() {
                    let all = c.body_answer_restricted(&t, &body, k, restrict).unwrap();
                    assert_eq!(all.count, want.iter().sum::<u64>(), "body {i}");
                }
                for value in (0..k).filter(|&v| v != group) {
                    let mut pairs = vec![0u64; (n * n) as usize];
                    for b in &bindings {
                        pairs[(b[group] * n + b[value]) as usize] += 1;
                    }
                    let mut left = pairs.iter().enumerate().filter(|(_, &c)| c > 0);
                    let before = counting::seen();
                    c.body_group_pair_counts(
                        &t,
                        &body,
                        over,
                        k,
                        distinct,
                        restrict,
                        [group as u8, value as u8],
                        &mut scratch,
                        |g, v, count| {
                            // In order, each pair once, with its own count.
                            let next = left.next().map(|(at, &c)| (at, c));
                            assert_eq!(
                                next,
                                Some((g * n as usize + v, count)),
                                "body {i} by {group}, {value}: {list:?}"
                            );
                            out[g] -= count;
                            shared += u32::from(count > 1);
                        },
                    )
                    .unwrap();
                    assert_eq!(counting::seen(), before, "body {i} allocated");
                    assert_eq!(left.next(), None, "body {i} by {group}, {value}");
                    // The counts of a group's pairs were the group's count.
                    assert!(out.iter().all(|&x| x == 0), "body {i} by {group}");
                    out.copy_from_slice(&want);
                }
                seen[0] += u32::from(want.iter().any(|&x| x > 1));
                seen[1] += u32::from(split && want.iter().any(|&x| x > 0));
                seen[2] += u32::from(!over.is_empty() && want.iter().any(|&x| x > 0));
                seen[3] += u32::from(!distinct.is_empty() && want.iter().any(|&x| x > 0));
            }
        }
    }
    assert!(seen.iter().all(|&s| s >= 40), "answered cases: {seen:?}");
    assert!(shared > 1000, "{shared} pairs held by several bindings");
}

/// The shapes of the card, by hand: 1 points at 2, 3, 4 and is pointed at by
/// 4; 2 at 3; 3 at 4.
#[test]
fn star_chain_and_triangle_by_hand() {
    let (t, c) = cube(6, &[vec![(1, 2), (1, 3), (1, 4), (4, 1), (2, 3), (3, 4)]]);
    let mut scratch = c.body_scratch(4, 3, 0, &[]);
    let mut by = |list: &[(u32, u8, u8)], k, group| {
        let mut out = [9u64; 6];
        c.body_group_counts_into(
            &t,
            &atoms(list),
            &[],
            k,
            &[],
            &[],
            group,
            &mut scratch,
            &mut out,
        )
        .unwrap();
        out
    };
    // Three leaves of one centre: out-degree cubed.
    let star = [(0, 0, 1), (0, 0, 2), (0, 0, 3)];
    assert_eq!(by(&star, 4, 0), [0, 27, 1, 1, 1, 0]);
    // Two steps from x: 1-2-3, 1-3-4, 1-4-1; 2-3-4; 3-4-1; 4-1-{2,3,4}.
    let chain = [(0, 0, 1), (0, 1, 2)];
    assert_eq!(by(&chain, 3, 0), [0, 3, 1, 1, 3, 0]);
    assert_eq!(by(&chain, 3, 2), [0, 2, 1, 2, 3, 0]);
    // x -> y -> z with x -> z: (1,2,3), (1,3,4), (4,1,?) has none.
    let triangle = [(0, 0, 1), (0, 1, 2), (0, 0, 2)];
    assert_eq!(by(&triangle, 3, 0), [0, 2, 0, 0, 0, 0]);
}

/// FAILS IF: a group is counted in anything smaller than its own size: the
/// whole count of this body passes `u64`, no group's does.
#[test]
fn a_body_too_large_to_count_is_counted_by_group() {
    let all: Pairs = (0..256)
        .flat_map(|x| (0..256).map(move |y| (x, y)))
        .collect();
    let (t, c) = cube(256, &[all]);
    let star: Vec<_> = (1..8).map(|v| (0, 0, v)).collect();
    let star = atoms(&star);
    assert_eq!(c.body_answer(&t, &star, 8), Err(BodyRefusal::CountOverflow));
    let mut scratch = c.body_scratch(8, 7, 0, &[]);
    let mut out = vec![0; 256];
    c.body_group_counts_into(&t, &star, &[], 8, &[], &[], 0, &mut scratch, &mut out)
        .unwrap();
    assert!(out.iter().all(|&x| x == 1 << 56));
}

/// FAILS IF: a part of the body that shares no variable with the group and
/// has no witness is skipped instead of emptying every group.
#[test]
fn an_unconnected_part_without_a_witness_empties_every_group() {
    let (t, c) = cube(6, &[vec![(1, 2), (3, 4)]]);
    // c -> d -> e has no witness: no pair starts where one ends.
    let body = atoms(&[(0, 0, 1), (0, 2, 3), (0, 3, 4)]);
    let mut scratch = c.body_scratch(5, 3, 0, &[]);
    let mut out = [7u64; 6];
    c.body_group_counts_into(&t, &body, &[], 5, &[], &[], 0, &mut scratch, &mut out)
        .unwrap();
    assert_eq!(out, [0; 6]);
    assert!(c.body_pair(&t, &body, 5, &[], [0, 1]).unwrap().is_empty());
    // Whichever two variables are asked for.
    for ends in [[0, 1], [0, 2], [2, 0], [2, 4]] {
        c.body_group_pair_counts(
            &t,
            &body,
            &[],
            5,
            &[],
            &[],
            ends,
            &mut scratch,
            |g, v, n| panic!("{ends:?}: ({g}, {v}) held by {n}"),
        )
        .unwrap();
    }
}

/// FAILS IF: a refusal writes, or a wrong variable, buffer or cube is
/// answered.
#[test]
fn a_refused_group_count_writes_nothing() {
    let (t, c) = cube(6, &[vec![(1, 2)]]);
    let body = atoms(&[(0, 0, 1)]);
    let mut scratch = c.body_scratch(2, 1, 0, &[]);
    let mut out = [7u64; 6];
    let mut run = |c: &Cube, group, out: &mut [u64]| {
        c.body_group_counts_into(&t, &body, &[], 2, &[], &[], group, &mut scratch, out)
    };
    assert_eq!(
        run(&c, 2, &mut out),
        Err(BodyRefusal::VarOutOfRange { atom: 1, var: 2 })
    );
    let short = BodyRefusal::ScratchTooSmall {
        part: "out",
        need: 6,
        have: 5,
    };
    assert_eq!(run(&c, 0, &mut out[..5]), Err(short));
    let tiled = Cube::new_tiled(&t, &t.seal(), &[0], &[&[(1, 2)]]).unwrap();
    let mut other = c.body_scratch(2, 1, 0, &[]);
    let mut pairs = |c: &Cube, ends| {
        c.body_group_pair_counts(&t, &body, &[], 2, &[], &[], ends, &mut other, |_, _, _| {
            panic!("a refused body calls nothing")
        })
    };
    assert_eq!(pairs(&c, [1, 1]), Err(BodyRefusal::SameDemand));
    for ends in [[0, 2], [2, 0]] {
        let refused = Err(BodyRefusal::VarOutOfRange { atom: 1, var: 2 });
        assert_eq!(pairs(&c, ends), refused);
    }
    assert_eq!(pairs(&tiled, [0, 1]), Err(CubeRefusal::Tiled.into()));
    assert_eq!(run(&tiled, 0, &mut out), Err(CubeRefusal::Tiled.into()));
    assert_eq!(out, [7; 6]);
}

/// `e(X, Y), op(Y, Z)` over 5 positions, `Z` reached only through the operand.
/// FAILS IF: the last position of an odd extent, whose row has no neighbour in
/// the operand's block, is lost or read past the block's end.
#[test]
fn the_last_position_of_an_odd_extent_is_counted() {
    let e = vec![(0, 1), (0, 2), (1, 2), (1, 4), (2, 4)];
    let op = vec![(1, 4), (2, 4), (4, 4), (4, 0), (2, 1)];
    let (t, c) = cube(5, &[e, op]);
    let operand = c
        .body_pair(&t, &atoms(&[(1, 0, 1)]), 2, &[], [0, 1])
        .unwrap();
    let over = [PresenceAtom {
        plane: (&operand).into(),
        vars: [1, 2],
    }];
    let mut scratch = c.body_scratch(3, 1, 1, &[]);
    let mut got = Vec::new();
    let body = atoms(&[(0, 0, 1)]);
    c.body_group_pair_counts(
        &t,
        &body,
        &over,
        3,
        &[],
        &[],
        [0, 2],
        &mut scratch,
        |x, z, n| got.push((x, z, n)),
    )
    .unwrap();
    let want = [
        (0, 1, 1),
        (0, 4, 2),
        (1, 0, 1),
        (1, 1, 1),
        (1, 4, 2),
        (2, 0, 1),
        (2, 4, 1),
    ];
    assert_eq!(got, want);
}

/// A chain over 200 positions, where the counts of a middle part take several
/// bit planes and lie in every word of a row.
/// FAILS IF: a count above 1, or one past the first word, is lost or misread.
#[test]
fn long_chains_count_as_products_of_their_matrices() {
    let n = 200usize;
    let mut s = 0x5EED_u64;
    let mut below = |n: u64| {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s % n) as u32
    };
    let rels: Vec<Pairs> = (0..2)
        .map(|_| {
            let mut e: Pairs = (0..5000).map(|_| (below(200), below(200))).collect();
            e.sort_unstable();
            e.dedup();
            e
        })
        .collect();
    let (t, c) = cube(n as u32, &rels);
    let mut scratch = c.body_scratch(5, 4, 0, &[]);
    for k in [3usize, 4, 5] {
        let hops: Vec<(u32, u8, u8)> = (1..k as u8).map(|v| (u32::from(v % 2), v - 1, v)).collect();
        // paths[g][v]: the bindings from g to v, one relation at a time.
        let mut paths = vec![0u64; n * n];
        (0..n).for_each(|x| paths[x * n + x] = 1);
        for &(r, _, _) in &hops {
            let mut next = vec![0u64; n * n];
            for &(x, y) in &rels[r as usize] {
                for g in 0..n {
                    next[g * n + y as usize] += paths[g * n + x as usize];
                }
            }
            paths = next;
        }
        let last = k as u8 - 1;
        for ends in [[0, last], [last, 0]] {
            let mut got = vec![0u64; n * n];
            let mut calls = 0;
            c.body_group_pair_counts(
                &t,
                &atoms(&hops),
                &[],
                k,
                &[],
                &[],
                ends,
                &mut scratch,
                |g, v, count| {
                    let (a, b) = if ends[0] == 0 { (g, v) } else { (v, g) };
                    got[a * n + b] = count;
                    calls += 1;
                },
            )
            .unwrap();
            assert!(got == paths, "chain of {k}, {ends:?}");
            assert_eq!(calls, paths.iter().filter(|&&x| x > 0).count());
        }
        if k == 5 {
            assert!(paths[(n - 1) * n + 150..].iter().any(|&x| x > 1000));
        }
    }
}
