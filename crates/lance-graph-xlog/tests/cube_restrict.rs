//! EXO-327: a join side restricted by a stored set, counted as a bag.
//!
//! `User.find(k).permissions` with `roles.active AND permissions.active`:
//! `roles_users(user, role) ⋈ permissions_roles(role, permission)`, the left
//! side bound on the user and restricted on the role (the join column), the
//! right side restricted on the permission (its free column). The fixture is
//! zammad-rs's seeding with duplicate pairs on both relations, so a count
//! that read the relations as sets would be wrong.
//!
//! The oracle never touches the cube. It is a fold of counts over the input
//! pairs: `Σ_r [r active] · |ru(k, r)| · |{p : pr(r, p), p active}|`.

use lance_graph_dt64::dr::{LocalMap, MapTable, Width};
use lance_graph_xlog::cube::{Cube, CubeRefusal, View};

const TILE: u32 = 3;
const USER: u32 = 1;
const ROLE: u32 = 2;
const PERMISSION: u32 = 3;

fn global(class: u32, key: u32) -> u32 {
    class << 24 | key
}

fn role_active(r: u32) -> bool {
    !r.is_multiple_of(4)
}

fn permission_active(p: u32) -> bool {
    !p.is_multiple_of(5)
}

type Pairs = Vec<(u32, u32)>;

/// `(user, role)` and `(role, permission)` keys, duplicates included.
fn seeded() -> (Pairs, Pairs) {
    let mut ru: Vec<(u32, u32)> = (1..=6)
        .flat_map(|u| (1..=12).map(move |r| (u, r)))
        .filter(|(u, r)| (u + r) % 2 == 0)
        .collect();
    ru.push((1, 3));
    let mut pr: Vec<(u32, u32)> = (1..=12)
        .flat_map(|r| (1..=20).map(move |p| (r, p)))
        .filter(|(r, p)| r * p % 3 == 0)
        .collect();
    pr.push((2, 3));
    pr.push((2, 6));
    (ru, pr)
}

struct Fixture {
    t: MapTable,
    cube: Cube,
    active_roles: u32,
    active_permissions: u32,
    ru: Vec<(u32, u32)>,
    pr: Vec<(u32, u32)>,
}

fn fixture() -> Fixture {
    let (ru, pr) = seeded();
    let mut ids: Vec<u64> = (1..=6)
        .map(|u| global(USER, u))
        .chain((1..=12).map(|r| global(ROLE, r)))
        .chain((1..=20).map(|p| global(PERMISSION, p)))
        .map(u64::from)
        .collect();
    ids.sort_unstable();
    let mut t = MapTable::new(1, 1);
    t.advance(
        1,
        1,
        vec![(TILE, Some(LocalMap::prepare(Width::W256, &ids).unwrap()))],
    );
    let ru_g: Vec<(u32, u32)> = ru
        .iter()
        .map(|&(u, r)| (global(USER, u), global(ROLE, r)))
        .collect();
    let pr_g: Vec<(u32, u32)> = pr
        .iter()
        .map(|&(r, p)| (global(ROLE, r), global(PERMISSION, p)))
        .collect();
    let mut cube = Cube::new(&t, &t.seal(), TILE, &[&ru_g, &pr_g]).unwrap();
    let roles: Vec<u32> = (1..=12)
        .filter(|&r| role_active(r))
        .map(|r| global(ROLE, r))
        .collect();
    let perms: Vec<u32> = (1..=20)
        .filter(|&p| permission_active(p))
        .map(|p| global(PERMISSION, p))
        .collect();
    let active_roles = cube.add_set(&t, &roles).unwrap();
    let active_permissions = cube.add_set(&t, &perms).unwrap();
    Fixture {
        t,
        cube,
        active_roles,
        active_permissions,
        ru,
        pr,
    }
}

/// The filtered statement's row count for user `k`, folded from the input.
fn oracle(f: &Fixture, k: u32, roles: bool, perms: bool) -> i128 {
    (1..=12u32)
        .filter(|&r| !roles || role_active(r))
        .map(|r| {
            let left = f.ru.iter().filter(|&&p| p == (k, r)).count() as i128;
            let right =
                f.pr.iter()
                    .filter(|&&(rr, p)| rr == r && (!perms || permission_active(p)))
                    .count() as i128;
            left * right
        })
        .sum()
}

/// The join view for user `k`: left bound and restricted on the role,
/// right restricted on the permission.
fn filtered_join(f: &mut Fixture, k: u32) -> View {
    let ru = f.cube.scan(0).unwrap();
    let bound = f.cube.bind(&f.t, ru, 0, global(USER, k)).unwrap();
    let left = f.cube.restrict(bound, 1, f.active_roles).unwrap();
    let pr = f.cube.scan(1).unwrap();
    let right = f.cube.restrict(pr, 1, f.active_permissions).unwrap();
    f.cube.join(left, 1, right, 0).unwrap()
}

#[test]
fn restricted_join_size_equals_the_counted_statement() {
    let mut f = fixture();
    let mut narrowed = 0;
    for k in 1..=6 {
        let join = filtered_join(&mut f, k);
        let got = f.cube.join_size(&f.t, join).unwrap();
        assert_eq!(got, oracle(&f, k, true, true), "user {k}");
        // Anti-vacuity: the restriction removes rows for this fixture.
        if got < oracle(&f, k, false, false) {
            narrowed += 1;
        }
        assert!(got > 0, "user {k} keeps some rows");
    }
    assert_eq!(narrowed, 6, "every user loses rows to the filter");
}

#[test]
fn zammad_capture_counts() {
    // The PostgreSQL 16.15 row counts EXO-327 recorded for this statement on
    // zammad-rs's capture (37 roles_users pairs, 130 permissions_roles
    // pairs), filtered and as stored.
    let mut f = fixture();
    assert_eq!((f.ru.len(), f.pr.len()), (37, 130));
    let filtered: Vec<i128> = (1..=6)
        .map(|k| {
            let join = filtered_join(&mut f, k);
            f.cube.join_size(&f.t, join).unwrap()
        })
        .collect();
    assert_eq!(filtered, [68, 28, 52, 28, 52, 28]);
    let stored: Vec<i128> = (1..=6)
        .map(|k| {
            let ru = f.cube.scan(0).unwrap();
            let bound = f.cube.bind(&f.t, ru, 0, global(USER, k)).unwrap();
            let pr = f.cube.scan(1).unwrap();
            let join = f.cube.join(bound, 1, pr, 0).unwrap();
            f.cube.join_size(&f.t, join).unwrap()
        })
        .collect();
    assert_eq!(stored, [84, 66, 64, 66, 64, 66]);
}

#[test]
fn a_pair_held_twice_counts_twice() {
    // permissions_roles holds (2, 3) and (2, 6) twice. Restricting role 2's
    // permissions to {3, 6} must count four rows, not two.
    let mut f = fixture();
    let only = f
        .cube
        .add_set(&f.t, &[global(PERMISSION, 3), global(PERMISSION, 6)])
        .unwrap();
    let pr = f.cube.scan(1).unwrap();
    let side = f.cube.restrict(pr, 1, only).unwrap();
    let counts = f.cube.column_counts(&f.t, side, 0).unwrap();
    let map = f.t.map(&f.t.seal(), TILE).unwrap();
    let role2 = usize::from(map.local(u64::from(global(ROLE, 2))).unwrap());
    assert_eq!(counts[role2], 4);
    assert_eq!(counts.iter().sum::<i64>(), {
        f.pr.iter().filter(|&&(_, p)| p == 3 || p == 6).count() as i64
    });
}

#[test]
fn either_side_may_carry_the_join_column_filter() {
    // Restricting the join column on the left or on the right masks the
    // same product.
    let mut f = fixture();
    for k in 1..=6 {
        let a = filtered_join(&mut f, k);
        let ru = f.cube.scan(0).unwrap();
        let bound = f.cube.bind(&f.t, ru, 0, global(USER, k)).unwrap();
        let pr = f.cube.scan(1).unwrap();
        let on_role = f.cube.restrict(pr, 0, f.active_roles).unwrap();
        let right = f.cube.restrict(on_role, 1, f.active_permissions).unwrap();
        let b = f.cube.join(bound, 1, right, 0).unwrap();
        assert_eq!(
            f.cube.join_size(&f.t, a).unwrap(),
            f.cube.join_size(&f.t, b).unwrap(),
            "user {k}"
        );
    }
}

#[test]
fn materializing_a_free_column_restriction_is_refused() {
    // Filtering rows by a free-column restriction would read each row's free
    // value as an address into the set (ADMISSION B; EXO-140). The view is
    // refused for rows and still answered for counts.
    let mut f = fixture();
    let join = filtered_join(&mut f, 1);
    assert_eq!(
        f.cube.materialize_rows(&f.t, join),
        Err(CubeRefusal::RestrictedMaterialize)
    );
    assert_eq!(f.cube.join_size(&f.t, join), Ok(68));
    // A join-column restriction is carried by the restricted support, which
    // the terminal already reads, so its rows are built and agree with the
    // count.
    let ru = f.cube.scan(0).unwrap();
    let bound = f.cube.bind(&f.t, ru, 0, global(USER, 1)).unwrap();
    let left = f.cube.restrict(bound, 1, f.active_roles).unwrap();
    let pr = f.cube.scan(1).unwrap();
    let on_role = f.cube.join(left, 1, pr, 0).unwrap();
    let rows = f.cube.materialize_rows(&f.t, on_role).unwrap();
    assert_eq!(rows.len() as i128, f.cube.join_size(&f.t, on_role).unwrap());
    assert!(rows
        .iter()
        .all(|&(_, r, _)| role_active((r & 0xFF_FFFF) as u32)));
}

#[test]
fn composing_a_restriction_runs_nothing() {
    let mut f = fixture();
    let before = f.cube.stats();
    let _ = filtered_join(&mut f, 2);
    assert_eq!(f.cube.stats().programs, before.programs);
}

#[test]
fn an_empty_set_restricts_to_nothing() {
    let mut f = fixture();
    let none = f.cube.add_set(&f.t, &[]).unwrap();
    let ru = f.cube.scan(0).unwrap();
    let left = f.cube.restrict(ru, 1, none).unwrap();
    let pr = f.cube.scan(1).unwrap();
    let join = f.cube.join(left, 1, pr, 0).unwrap();
    assert_eq!(f.cube.join_size(&f.t, join).unwrap(), 0);
}

#[test]
fn refusals() {
    let mut f = fixture();
    let ru = f.cube.scan(0).unwrap();
    let once = f.cube.restrict(ru, 1, f.active_roles).unwrap();
    assert_eq!(
        f.cube.restrict(once, 1, f.active_roles),
        Err(CubeRefusal::RestrictedTwice(1))
    );
    assert_eq!(f.cube.restrict(ru, 0, 99), Err(CubeRefusal::UnknownSet(99)));
    assert_eq!(
        f.cube.restrict(ru, 2, f.active_roles),
        Err(CubeRefusal::NoSuchColumn(2))
    );
    let pr = f.cube.scan(1).unwrap();
    let join = f.cube.join(once, 1, pr, 0).unwrap();
    assert_eq!(
        f.cube.restrict(join, 0, f.active_roles),
        Err(CubeRefusal::NotASide)
    );
    // A bind under a restriction still may not sit on the join column.
    let bound = f.cube.bind(&f.t, ru, 1, global(ROLE, 2)).unwrap();
    let restricted = f.cube.restrict(bound, 0, f.active_roles).unwrap();
    assert_eq!(
        f.cube.join(restricted, 1, pr, 0),
        Err(CubeRefusal::BoundOnJoinColumn)
    );
}

#[test]
fn a_free_column_restriction_needs_one_tile() {
    // The free-column fold reads one tile's count planes, so a tiled cube refuses
    // it by name; a join-column restriction still runs there.
    let ids_a: Vec<u64> = (1..=4).collect();
    let ids_b: Vec<u64> = (101..=104).collect();
    let mut t = MapTable::new(1, 1);
    t.advance(
        1,
        1,
        vec![
            (1, Some(LocalMap::prepare(Width::W256, &ids_a).unwrap())),
            (2, Some(LocalMap::prepare(Width::W256, &ids_b).unwrap())),
        ],
    );
    let edges = [(1, 101), (1, 101), (2, 102), (3, 104)];
    let mut cube = Cube::new_tiled(&t, &t.seal(), &[1, 2], &[&edges, &edges]).unwrap();
    let only = cube.add_set(&t, &[101, 102]).unwrap();
    let r = cube.scan(0).unwrap();
    let free = cube.restrict(r, 1, only).unwrap();
    let s = cube.scan(1).unwrap();
    let join = cube.join(free, 0, s, 0).unwrap();
    assert_eq!(cube.join_size(&t, join), Err(CubeRefusal::Tiled));
    let r = cube.scan(0).unwrap();
    let on_join = cube.restrict(r, 1, only).unwrap();
    let s = cube.scan(1).unwrap();
    let join = cube.join(on_join, 1, s, 1).unwrap();
    // (1,101) twice on each side: 2·2; (2,102): 1·1; 104 is outside the set.
    assert_eq!(cube.join_size(&t, join), Ok(5));
}

#[test]
fn a_restricted_read_follows_a_changed_relation() {
    // The free-column fold reads a cached multiplicity lane; every change to
    // the relation must drop it. Read, change, read again.
    let mut f = fixture();
    let join = filtered_join(&mut f, 1);
    assert_eq!(f.cube.join_size(&f.t, join), Ok(68));
    // (role 1, permission 1): user 1 holds role 1 once, both are active, the
    // pair is not in the capture. One more row.
    f.cube
        .add_edge(&f.t, 1, global(ROLE, 1), global(PERMISSION, 1))
        .unwrap();
    assert_eq!(f.cube.join_size(&f.t, join), Ok(69));
    // (role 1, permission 5): permission 5 is inactive, so no change.
    f.cube
        .add_edge(&f.t, 1, global(ROLE, 1), global(PERMISSION, 5))
        .unwrap();
    assert_eq!(f.cube.join_size(&f.t, join), Ok(69));
    f.cube
        .retire_edge(&f.t, 1, global(ROLE, 1), global(PERMISSION, 1))
        .unwrap();
    assert_eq!(f.cube.join_size(&f.t, join), Ok(68));
    // A refold makes the logged state the base; the count stays.
    f.cube.refold(1).unwrap();
    assert_eq!(f.cube.join_size(&f.t, join), Ok(68));
}
