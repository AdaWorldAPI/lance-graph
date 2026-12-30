//! A cube over a standing table answers as one over stored maps does, through
//! building, staging, committing and rebasing, and across pages.

use lance_graph_dt64::dr::{LocalMap, LocateRefusal, MapTable, StandRefusal, TileId, Width};
use lance_graph_xlog::cube::{Cube, CubeRefusal, EdgeOp};
use lance_graph_xlog::wide::WideRows;

fn map_of(t: TileId, stop: u32) -> LocalMap {
    let ids: Vec<u64> = (t * 256..stop.min((t + 1) * 256)).map(u64::from).collect();
    LocalMap::prepare(Width::W256, &ids).unwrap()
}

fn stored(stop: u32) -> MapTable {
    let mut t = MapTable::new(1, 1);
    let maps = (0..stop.div_ceil(256)).map(|i| (i, Some(map_of(i, stop))));
    t.advance(1, 1, maps.collect());
    t
}

fn standing(pages: u32, stop: u32) -> MapTable {
    let mut t = MapTable::standing(1, 1, pages).unwrap();
    t.extend_to(1, 1, stop).unwrap();
    t
}

fn bits(rows: &WideRows, x: u32) -> Vec<u64> {
    let mut row = vec![0; rows.blocks() as usize * 4];
    rows.row_into(x, &mut row);
    row
}

fn same(a: (&mut Cube, &MapTable), b: (&mut Cube, &MapTable), n: u32) {
    let rows = |c: &mut Cube, t: &MapTable| {
        let s = c.scan(0).unwrap();
        let j = c.join(s, 1, s, 0).unwrap();
        c.materialize_rows(t, j).unwrap()
    };
    let got = rows(a.0, a.1);
    assert!(!got.is_empty(), "nothing compared");
    assert_eq!(got, rows(b.0, b.1));
    let ((ca, _), (cb, _)) = (
        a.0.closure_wide(a.1, 0).unwrap(),
        b.0.closure_wide(b.1, 0).unwrap(),
    );
    for x in 0..n {
        assert_eq!(bits(&ca, x), bits(&cb, x), "from {x}");
    }
}

#[test]
fn a_standing_cube_answers_as_a_stored_one_and_grows_the_same() {
    let (n, grown) = (600u32, 700u32);
    let tiles: Vec<TileId> = vec![0, 1, 2];
    let edges: Vec<(u32, u32)> = (0..n)
        .map(|i| (i, i.wrapping_mul(367).wrapping_add(11) % n))
        .collect();
    let (mut lt, mut st) = (standing(1, n), stored(n));
    let mut law = Cube::new_tiled(&lt, &lt.seal(), &tiles, &[&edges]).unwrap();
    let mut old = Cube::new_tiled(&st, &st.seal(), &tiles, &[&edges]).unwrap();
    same((&mut law, &lt), (&mut old, &st), n);

    // An id the layout does not hold yet is refused, and staged once it does.
    let ops = [
        (0, EdgeOp::Add, 3, 650),
        (0, EdgeOp::Add, 650, 5),
        (0, EdgeOp::Retire, edges[7].0, edges[7].1),
    ];
    let unmapped = CubeRefusal::Locate(LocateRefusal::Unmapped);
    assert_eq!(law.stage(&lt, None, &ops).unwrap_err(), unmapped);
    assert_eq!(law.stage_to(&lt, 650, &ops).unwrap_err(), unmapped);
    let shrinks = StandRefusal::Shrinks {
        stop: 599,
        current: 600,
    };
    let refused = law.stage_to(&lt, 599, &ops).unwrap_err();
    assert_eq!(refused, CubeRefusal::Stand(shrinks));

    let sl = law.stage_to(&lt, grown, &ops).unwrap();
    assert_eq!(law.check_commit_to(&sl, grown), Ok(()));
    assert!(law.check_commit_to(&sl, grown - 1).is_err());
    assert!(law.check_commit(&sl, None).is_err());
    let map = map_of(2, grown);
    let so = old.stage(&st, Some((2, &map)), &ops).unwrap();
    assert!(old.check_commit_to(&so, grown).is_err());

    // The table must have been extended to the staged stop, no further.
    let before = lt.seal();
    assert!(law.commit(&lt, &before, sl).is_err());
    let sl = law.stage_to(&lt, grown, &ops).unwrap();
    lt.extend_to(2, 1, grown).unwrap();
    st.advance(2, 1, vec![(2, Some(map))]);
    law.commit(&lt, &lt.seal(), sl).unwrap();
    old.commit(&st, &st.seal(), so).unwrap();
    same((&mut law, &lt), (&mut old, &st), grown);

    // The dimension reaches on without the cube; a rebase picks it up.
    lt.extend_to(3, 1, 760).unwrap();
    st.advance(3, 1, vec![(2, Some(map_of(2, 760)))]);
    law.rebase(&lt, &lt.seal()).unwrap();
    old.rebase(&st, &st.seal()).unwrap();
    same((&mut law, &lt), (&mut old, &st), 760);
    let past = lt.extend_to(4, 1, 768).map(|_| lt.seal()).unwrap();
    let staged = law.stage_to(&lt, 768, &ops[..1]).unwrap();
    lt.extend_to(5, 1, 769).unwrap();
    let further = lt.seal();
    assert!(law.commit(&lt, &further, staged).is_err());
    let staged = law.stage_to(&lt, 769, &ops[..1]).unwrap();
    assert!(law.commit(&lt, &past, staged).is_err());
}

#[test]
fn edges_run_across_a_page() {
    let t = standing(2, 65_600);
    let tiles: Vec<TileId> = (0..257).collect();
    let edges = [(65_535, 65_536), (65_536, 65_599), (65_599, 0)];
    let mut cube = Cube::new_tiled(&t, &t.seal(), &tiles, &[&edges]).unwrap();
    let s = cube.scan(0).unwrap();
    let j = cube.join(s, 1, s, 0).unwrap();
    let rows = cube.materialize_rows(&t, j).unwrap();
    assert_eq!(rows, [(65_535, 65_536, 65_599), (65_536, 65_599, 0)]);
}

#[test]
fn a_tile_listed_twice_is_refused() {
    let t = standing(1, 600);
    for tiles in [vec![0, 0], vec![0, 1, 0], vec![2, 1, 2]] {
        let made = Cube::new_tiled(&t, &t.seal(), &tiles, &[&[(1, 2)]]);
        assert_eq!(
            made.err(),
            Some(CubeRefusal::Locate(LocateRefusal::Ambiguous)),
            "{tiles:?}"
        );
    }
}

#[test]
fn a_cube_without_tiles_still_asks_whether_the_table_can_reach_the_stop() {
    let t = standing(1, 600);
    let cube = Cube::new_tiled(&t, &t.seal(), &[], &[&[]]).unwrap();
    for stop in [599, 65_537] {
        let staged = cube.stage_to(&t, stop, &[]);
        assert!(matches!(staged, Err(CubeRefusal::Stand(_))), "{stop}");
    }
    assert!(cube.stage_to(&t, 601, &[]).is_ok());
    let t = stored(600);
    let cube = Cube::new_tiled(&t, &t.seal(), &[], &[&[]]).unwrap();
    let staged = cube.stage_to(&t, 601, &[]);
    assert!(matches!(
        staged,
        Err(CubeRefusal::Stand(StandRefusal::NotStanding))
    ));
}
