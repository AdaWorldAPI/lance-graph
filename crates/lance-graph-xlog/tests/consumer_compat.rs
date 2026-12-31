//! A consumer of this crate, written against its public interface at
//! `08b8fe103b41` (before #2574). It must compile and pass there and here,
//! byte for byte the same file: `.claude/tools/consumer_compat.sh` runs both.
//! Change this file only by adding to it.

use lance_graph_dt64::dr::{LocalMap, MapTable, Width};
use lance_graph_xlog::cube::{Cube, CubeRefusal, EdgeOp};

/// Every refusal by name and with no arm for the rest. A variant more or less
/// is a compile error here, as it is for a consumer.
fn told(r: &CubeRefusal) -> &'static str {
    match r {
        CubeRefusal::ForeignView => "ForeignView",
        CubeRefusal::UnknownRel(_) => "UnknownRel",
        CubeRefusal::UnknownSet(_) => "UnknownSet",
        CubeRefusal::NoSuchColumn(_) => "NoSuchColumn",
        CubeRefusal::NotASide => "NotASide",
        CubeRefusal::NotAJoin => "NotAJoin",
        CubeRefusal::BoundOnJoinColumn => "BoundOnJoinColumn",
        CubeRefusal::RestrictedTwice(_) => "RestrictedTwice",
        CubeRefusal::Domain(_) => "Domain",
        CubeRefusal::Map(_) => "Map",
        CubeRefusal::Native(_) => "Native",
        CubeRefusal::ClosureWidth(_) => "ClosureWidth",
        CubeRefusal::FixpointBound => "FixpointBound",
        CubeRefusal::Locate(_) => "Locate",
        CubeRefusal::Wide(_) => "Wide",
        CubeRefusal::Renumbered(_) => "Renumbered",
        CubeRefusal::Tiled => "Tiled",
        CubeRefusal::BufferSize { .. } => "BufferSize",
        CubeRefusal::SumOverflow => "SumOverflow",
        CubeRefusal::ForeignBatch => "ForeignBatch",
        CubeRefusal::StaleBatch => "StaleBatch",
        CubeRefusal::FrameMismatch(_) => "FrameMismatch",
        CubeRefusal::Reach(_) => "Reach",
        CubeRefusal::ForeignClosure => "ForeignClosure",
        CubeRefusal::ClosureRelation { .. } => "ClosureRelation",
        CubeRefusal::SpaceExhausted { .. } => "SpaceExhausted",
        CubeRefusal::StaleBase { .. } => "StaleBase",
        CubeRefusal::ClosureFrame => "ClosureFrame",
        CubeRefusal::RestrictedMaterialize => "RestrictedMaterialize",
        CubeRefusal::UnknownNary(_) => "UnknownNary",
        CubeRefusal::Arity { .. } => "Arity",
        CubeRefusal::NaryOrder => "NaryOrder",
        CubeRefusal::NaryPrefix(_) => "NaryPrefix",
        CubeRefusal::AddressOverflow => "AddressOverflow",
        CubeRefusal::NoSuchRow(_) => "NoSuchRow",
        CubeRefusal::NaryAxis(_) => "NaryAxis",
        CubeRefusal::StaleLaw => "StaleLaw",
        CubeRefusal::NaryRows(_) => "NaryRows",
    }
}

fn map(ids: std::ops::Range<u64>) -> LocalMap {
    LocalMap::prepare(Width::W64, &ids.collect::<Vec<_>>()).unwrap()
}

/// Growing one tile by hand: stage with the map to come, check, extend the
/// table, commit. And the refusals on the way, each in its old words.
#[test]
fn a_tile_grows_by_a_map_the_caller_prepares() {
    let mut table = MapTable::new(1, 1);
    table.advance(1, 1, vec![(3, Some(map(10..13)))]);
    let edges: &[(u32, u32)] = &[(10, 11), (11, 12)];
    let mut cube = Cube::new(&table, &table.seal(), 3, &[edges]).unwrap();
    let ops = [(0, EdgeOp::Add, 12, 13)];
    let refused = cube.stage(&table, None, &ops).unwrap_err();
    assert_eq!(told(&refused), "Domain");
    let grown = map(10..14);
    let staged = cube.stage(&table, Some((3, &grown)), &ops).unwrap();
    assert_eq!(cube.check_commit(&staged, Some((3, &grown))), Ok(()));
    let other = cube.check_commit(&staged, Some((4, &grown))).unwrap_err();
    assert_eq!(told(&other), "FrameMismatch");
    assert_eq!(
        told(&cube.check_commit(&staged, None).unwrap_err()),
        "FrameMismatch"
    );
    table.advance(2, 1, vec![(3, Some(grown))]);
    cube.commit(&table, &table.seal(), staged).unwrap();
    let (closure, _) = cube.closure(&table, 0).unwrap();
    assert_eq!(closure.rows(), [0b1110, 0b1100, 0b1000, 0]);
}
