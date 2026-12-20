//! QUACK-02 §6: free-column set restriction WITHOUT the dense `n²` table.
//!
//! Three arms answer `M(A, Y) = Σ_{a∈A, y∈Y} M(a, y)` and the per-join-
//! coordinate restricted degrees:
//!
//! - D (existing): `Cube::restrict` ×2 → `restricted_degrees` → dense
//!   `mults` (single-tile only; refuses tiled cubes).
//! - G (candidate): ONE guarded `GroupReduce Count` program per side over
//!   lanes borrowed through the DT64 lane socket, the guard being
//!   `free_col IN (set members)` — an OR-chain of constant equalities,
//!   gated, word-skipping. No gather, no table, no per-value programs.
//! - O (oracle): scalar enumeration over the tuple lists.
//!
//! ADMISSION B is pinned STRUCTURALLY: the test inspects the lowered
//! program and asserts every predicate is a constant equality — no
//! lane-value-as-address primitive appears.

use lance_graph_dt64::dr::Scope;
use lance_graph_dt64::dr::Width;
use lance_graph_mask_risc::Program;
use lance_graph_quack::lower;
use lance_graph_xlog::cube::CubeLanes;
use quack_mult_lab::{
    guarded_count_query, guarded_degrees, table_over, FreeRestriction, Gen, Resident, Socket,
};

const TILE: u32 = 7;
const READER: Scope = Scope { id: 9 };
const CLASS: u32 = 0x7F0E_0202;
const POSITION: u16 = 2;

/// Scalar oracle: restricted degrees per join COORDINATE. Degree sinks are
/// indexed by local position under the shared map, so the oracle translates
/// global ids through it — the same correspondence the cube established at
/// intake, never a second authority.
fn oracle_degrees(
    rel: &[(u32, u32)],
    join_col: u8,
    free_set: &[u32],
    map: &lance_graph_dt64::dr::TileMap<'_>,
) -> Vec<i64> {
    let mut out = vec![0i64; map.len()];
    for &(a, b) in rel {
        let (j, f) = if join_col == 0 { (a, b) } else { (b, a) };
        if free_set.contains(&f) {
            out[map.local(u64::from(j)).unwrap() as usize] += 1;
        }
    }
    out
}

/// The tiled variant of [`oracle_degrees`].
fn oracle_degrees_tiled(
    rel: &[(u32, u32)],
    join_col: u8,
    free_set: &[u32],
    table: &lance_graph_dt64::dr::MapTable,
    frame: &lance_graph_dt64::dr::Frame,
    tiles: &[u32],
    n: usize,
) -> Vec<i64> {
    let mut out = vec![0i64; n];
    for &(a, b) in rel {
        let (j, f) = if join_col == 0 { (a, b) } else { (b, a) };
        if free_set.contains(&f) {
            let (ordinal, local) = table.locate(frame, tiles, u64::from(j)).unwrap();
            out[ordinal as usize * 256 + local as usize] += 1;
        }
    }
    out
}

/// The guarded arm over the lane socket: borrow the relation's own lanes,
/// run one guarded program.
fn guarded_arm(
    socket: &Socket,
    cube: &lance_graph_xlog::cube::Cube,
    table: &lance_graph_dt64::dr::MapTable,
    rel: u32,
    join_col: u8,
    members: &[u32],
    n: usize,
) -> Vec<i64> {
    let source = CubeLanes::new(
        cube,
        table,
        rel,
        socket.class,
        socket.rev,
        socket.basis(),
        socket.fields,
        socket.scope,
    );
    let frame = table.seal();
    let (x, y, live) = socket.lent(&source, table, &frame).expect("lent");
    guarded_degrees(x, y, live, join_col, FreeRestriction::Set(members), n)
}

/// The lowered guard must be constant comparisons ONLY (ADMISSION B).
/// The inspected program comes from `guarded_count_query` — the SAME
/// builder `guarded_degrees` executes — so this test pins the execution
/// path, not a lookalike. FAILS IF: a lane-value-as-address predicate
/// (EqU32Via, Gather, …) appears in the program.
#[test]
fn the_guarded_program_uses_no_value_as_an_address() {
    let q =
        guarded_count_query(1, &FreeRestriction::Set(&[7, 8, 9])).expect("a non-empty set lowers");
    let program: Program = lower(&q).unwrap();
    let text = format!("{program:?}");
    for forbidden in ["EqU32Via", "Gather", "Semijoin", "Foreign"] {
        assert!(
            !text.contains(forbidden),
            "ADMISSION B violated: {forbidden} in {text}"
        );
    }
    assert!(text.contains("EqU32"), "the guard is constant equalities");
}

/// Equivalence: guarded ≡ dense ≡ oracle, across set sizes, domains and
/// duplicate rates — including sets with holes and empty sets.
#[test]
fn set_restricted_degrees_guarded_equals_dense_equals_oracle() {
    let mut cases = 0u32;
    for seed in 0..24u64 {
        let mut g = Gen::new(0xFEE1_0000 + seed);
        let domain = 2 + g.below(64);
        let rows = g.below(200) as usize + 1;
        let rd = g.below(700);
        let r = g.relation(domain, rows, rd);
        let rows = g.below(200) as usize + 1;
        let sd = g.below(700);
        let s = g.relation(domain, rows, sd);
        let rels: [&[(u32, u32)]; 2] = [&r, &s];
        let table = table_over(Width::W256, TILE, &rels);
        let mut res = Resident::new(&table, TILE, &r, &s);
        // The cube's coordinate count is the shared map's length; the lab
        // reads it from the map (Cube exposes no n getter, and this
        // research adds none).
        let n = table.map(&table.seal(), TILE).unwrap().len();
        let socket = Socket::new(CLASS, POSITION, READER);

        for _ in 0..3 {
            // A random coordinate set (possibly empty, possibly with holes
            // the map does not hold — those simply match nothing).
            let k = g.below(domain + 2);
            // add_set refuses an id the shared map does not hold; a caller
            // filters to mapped ids, exactly the coordinate discipline.
            let map = table.map(&table.seal(), TILE).unwrap();
            let set_vals: Vec<u32> = (0..k)
                .map(|_| g.below(domain + 1))
                .filter(|&v| map.local(u64::from(v)).is_ok())
                .collect();
            let set_id = res.cube.add_set(&table, &set_vals).unwrap();

            // Arm D (dense, via the cube's restrict path). Views are
            // composed first (composition runs nothing), terminals after.
            let lv = {
                let l = res.cube.scan(0).unwrap();
                res.cube.restrict(l, 0, set_id).unwrap()
            };
            let rv = {
                let rr = res.cube.scan(1).unwrap();
                res.cube.restrict(rr, 1, set_id).unwrap()
            };
            let j = res.cube.join(lv, 1, rv, 0).unwrap();
            let dense_l = res.cube.column_counts(&table, lv, 1).unwrap();
            let dense_r = res.cube.column_counts(&table, rv, 0).unwrap();
            let dense_m = res.cube.join_size(&table, j).unwrap();

            // Arm G (guarded) — restrict R on free col 0 joining on col 1,
            // S on free col 1 joining on col 0. The set's members as
            // COORDINATES come from the same map the cube placed them
            // under; ids the map does not hold match nothing.
            let map = table.map(&table.seal(), TILE).unwrap();
            let members: Vec<u32> = set_vals
                .iter()
                .filter_map(|&v| map.local(u64::from(v)).ok().map(u32::from))
                .collect();
            let g_l = guarded_arm(&socket, &res.cube, &table, 0, 1, &members, n);
            let g_r = guarded_arm(&socket, &res.cube, &table, 1, 0, &members, n);
            let g_m = quack_mult_lab::interpret_bag(&g_l, &g_r).multiplicity;

            // Oracle.
            let o_l = oracle_degrees(&r, 1, &set_vals, &map);
            let o_r = oracle_degrees(&s, 0, &set_vals, &map);
            let o_m = {
                let (mut m, _) = (0i128, 0);
                for b in 0..n {
                    m += o_l[b] as i128 * o_r[b] as i128;
                }
                m
            };

            assert_eq!(g_l, o_l, "seed={seed} left degrees guarded");
            assert_eq!(g_r, o_r, "seed={seed} right degrees guarded");
            assert_eq!(dense_l, o_l, "seed={seed} left degrees dense");
            assert_eq!(dense_r, o_r, "seed={seed} right degrees dense");
            assert_eq!(g_m, o_m, "seed={seed} M(A,Y) guarded");
            assert_eq!(dense_m, o_m, "seed={seed} M(A,Y) dense");
            cases += 1;
        }
    }
    assert!(cases >= 60, "the differential actually ran: {cases}");
}

/// The decisive boundary: past 256 coordinates the dense arm refuses and
/// the guarded arm still answers — with sets, not only values.
#[test]
fn set_restriction_past_one_tile() {
    let mut g = Gen::new(0x513);
    let n_coords = 513u32;
    let mut r = g.relation(n_coords, 700, 300);
    for i in 0..n_coords {
        r.push((i, (i * 7 + 1) % n_coords));
    }
    let s = g.relation(n_coords, 700, 300);
    let rels: [&[(u32, u32)]; 2] = [&r, &s];

    // Tiled cube (three W256 tiles), as in boundaries.rs.
    let mut all: Vec<u64> = rels
        .iter()
        .flat_map(|t| t.iter().flat_map(|&(a, b)| [u64::from(a), u64::from(b)]))
        .collect();
    all.sort_unstable();
    all.dedup();
    let mut table = lance_graph_dt64::dr::MapTable::new(1, 1);
    let tiles: Vec<u32> = (0..all.chunks(256).len() as u32).collect();
    let changes: Vec<_> = all
        .chunks(256)
        .enumerate()
        .map(|(i, c)| {
            (
                tiles[i],
                Some(lance_graph_dt64::dr::LocalMap::prepare(Width::W256, c).unwrap()),
            )
        })
        .collect();
    table.advance(1, 1, changes);
    let frame = table.seal();
    let mut cube = lance_graph_xlog::cube::Cube::new_tiled(&table, &frame, &tiles, &rels).unwrap();
    let n = 256 * tiles.len();

    let socket = Socket::new(CLASS, POSITION, READER);
    let set_vals: Vec<u32> = (0..40).map(|i| (i * 13) % n_coords).collect();
    let set_id = cube.add_set(&table, &set_vals).unwrap();

    // Dense arm: refused by name.
    let l = cube.scan(0).unwrap();
    let l = cube.restrict(l, 0, set_id).unwrap();
    let rr = cube.scan(1).unwrap();
    let j = cube.join(l, 1, rr, 0).unwrap();
    assert_eq!(
        cube.join_size(&table, j).unwrap_err(),
        lance_graph_xlog::cube::CubeRefusal::Tiled,
    );

    // Guarded arm: answers, equal to the oracle. Members as coordinates,
    // via the same maps (tiled: locate across the tile list).
    let members: Vec<u32> = set_vals
        .iter()
        .filter_map(|&v| {
            table
                .locate(&frame, &tiles, u64::from(v))
                .ok()
                .map(|(ordinal, local)| ordinal * 256 + u32::from(local))
        })
        .collect();
    let g_l = guarded_arm(&socket, &cube, &table, 0, 1, &members, n);
    let g_r = guarded_arm(&socket, &cube, &table, 1, 0, &members, n);
    // Tiled oracle: wide coordinate = tile ordinal * 256 + local.
    let o_l = oracle_degrees_tiled(&r, 1, &set_vals, &table, &frame, &tiles, n);
    let o_r = oracle_degrees_tiled(&s, 0, &set_vals, &table, &frame, &tiles, n);
    assert_eq!(g_l, o_l, "tiled left degrees guarded");
    assert_eq!(g_r, o_r, "tiled right degrees guarded");
}
