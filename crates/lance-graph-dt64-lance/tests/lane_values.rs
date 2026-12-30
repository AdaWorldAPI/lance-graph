//! Lane values landed through the same advance as the map, read back at
//! restore.
//!
//! - Only fields the owner's binding admits land, at the address it resolved.
//! - Values, presence and the map change share one cycle (one Lance version).
//! - Restore returns each lane tile as of the last cycle that wrote it.

use lance_graph::graph::cycle_sink::LanceCycleWriter;
use lance_graph_dt64::dr::{LocalMap, RouteVersion, VersionClock, Width};
use lance_graph_dt64_lance::{restore, AdvanceError, LaneValues, MapLog, OwnedLaneValues, Settled};
use lance_graph_intake::{ShapeConfig, Table};
use lance_graph_supervisor::cycle_writer::cycle_writer;

const OWNER: u32 = 42;

fn table() -> Table {
    let rows: Vec<Vec<Option<&str>>> = vec![
        vec![Some("K01"), Some("7"), Some("x")],
        vec![Some("K02"), Some("8"), Some("y")],
    ];
    Table::from_rows(
        "lanes",
        0x0301_0000,
        &["code", "n", "s"],
        &rows,
        &ShapeConfig::default(),
    )
    .unwrap()
}

fn words(seed: u64) -> Vec<u64> {
    (0..64)
        .map(|i| seed.wrapping_mul(31).wrapping_add(i))
        .collect()
}

/// FAILS IF: a lane tile lands at another address than its binding resolved,
/// a later cycle's tile does not replace the earlier one at restore, an
/// untouched tile is lost, the map stops replaying, or values and the map
/// change take more than one Lance version per advance.
#[tokio::test(flavor = "multi_thread")]
async fn lane_tiles_land_with_the_advance_and_restore_as_of_their_last_cycle() {
    let t = table();
    let binding = t.witness().binding.clone();
    let lane = |field: u8| binding.addr(field).unwrap().lane;
    let (f_n, f_s) = (1u8, 2u8);
    assert!(binding.fields().has(f_n) && binding.fields().has(f_s));

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("lanes.lance");
    let sink = LanceCycleWriter::open(path.to_str().unwrap())
        .await
        .unwrap();
    let head = sink.head();
    let (writer, handle) = cycle_writer(sink, head, 8);

    let (n1, s1, n2) = (words(1), words(2), words(3));
    let (p1, p2) = ([u64::MAX], [0b1011u64]);
    let (exit, ()) = tokio::join!(writer.run(), async {
        let mut log = MapLog::create(handle, OWNER, 1, 1, VersionClock::new()).unwrap();
        // Advance 1: a map tile and two lane tiles, one cycle.
        let m = Some(LocalMap::prepare(Width::W64, &[10, 11]).unwrap());
        let v1 = log
            .advance_lanes(
                1,
                1,
                vec![(1, m)],
                &binding,
                &[
                    (f_n, 0, LaneValues::U64(&n1), &p1),
                    (f_s, 0, LaneValues::U64(&s1), &p1),
                ],
            )
            .unwrap();
        // Advance 2: only `n` changed; `s` is not passed and casts nothing.
        let v2 = log
            .advance_lanes(
                2,
                1,
                vec![],
                &binding,
                &[(f_n, 0, LaneValues::U64(&n2), &p2)],
            )
            .unwrap();
        assert!(matches!(log.settle_next().await, Some(Settled::Applied(v)) if v == v1));
        assert!(matches!(log.settle_next().await, Some(Settled::Applied(v)) if v == v2));
        assert_eq!(v2, RouteVersion(2));
    });

    // Genesis plus two advances: one Lance version each.
    assert_eq!(exit.sink.head().0, head.0 + 3);

    let r = restore(&exit.sink, OWNER, VersionClock::new())
        .await
        .unwrap();
    assert_eq!(r.last, RouteVersion(2));
    assert_eq!(r.lanes.len(), 2);
    assert_eq!(
        r.lanes[&(lane(f_n), 0)],
        (OwnedLaneValues::U64(n2.clone()), p2.to_vec())
    );
    assert_eq!(
        r.lanes[&(lane(f_s), 0)],
        (OwnedLaneValues::U64(s1.clone()), p1.to_vec())
    );
    // The map still replays: tile 1 holds the two ids from advance 1.
    let d = r.table.diagnose_at(RouteVersion(2), 1).unwrap();
    assert_eq!(d.len(), 2);
}

/// FAILS IF: a field outside the binding, a mis-shaped tile or a repeated tile
/// is accepted, or a refusal still claims a version.
#[tokio::test]
async fn a_lane_tile_outside_the_binding_or_misshaped_is_refused_before_a_claim() {
    let t = table();
    let binding = t.witness().binding.clone();
    let (writer, handle) = cycle_writer(
        lance_graph_planner_sink::Accept::default(),
        lance_graph_contract::scheduler::DatasetVersion(0),
        8,
    );
    let (_exit, ()) = tokio::join!(writer.run(), async {
        let mut log = MapLog::create(handle, OWNER, 1, 1, VersionClock::new()).unwrap();
        let w = words(1);
        let w = LaneValues::U64(&w);
        let n63 = words(1);
        let n63 = LaneValues::U64(&n63[..63]);
        let narrow = [7u32; 256];
        let p = [u64::MAX];
        assert!(matches!(
            log.advance_lanes(1, 1, vec![], &binding, &[(9, 0, w, &p)]),
            Err(AdvanceError::FieldNotBound { field: 9 })
        ));
        assert!(matches!(
            log.advance_lanes(1, 1, vec![], &binding, &[(1, 0, n63, &p)]),
            Err(AdvanceError::LaneShape { field: 1, tile: 0 })
        ));
        assert!(matches!(
            log.advance_lanes(1, 1, vec![], &binding, &[(1, 0, w, &[])]),
            Err(AdvanceError::LaneShape { field: 1, tile: 0 })
        ));
        assert!(matches!(
            log.advance_lanes(1, 1, vec![], &binding, &[(1, 0, w, &p), (1, 0, w, &p)]),
            Err(AdvanceError::DuplicateLaneTile { field: 1, tile: 0 })
        ));
        // 256 u32 values need four presence words, not one.
        assert!(matches!(
            log.advance_lanes(
                1,
                1,
                vec![],
                &binding,
                &[(1, 0, LaneValues::U32(&narrow), &p)]
            ),
            Err(AdvanceError::LaneShape { field: 1, tile: 0 })
        ));
        // Nothing was claimed: the next good advance is version 1.
        let v = log
            .advance_lanes(1, 1, vec![], &binding, &[(1, 0, w, &p)])
            .unwrap();
        assert_eq!(v, RouteVersion(1));
        while log.settle_next().await.is_some() {}
    });
}

/// FAILS IF: a `u32` or `i32` tile is widened, truncated or sign-changed on
/// the way to Lance and back, takes more than two casts' worth of rows for 256
/// values, or restores at a width other than the one it was landed at (the
/// `disable-lane-kind` ablation restores both as `u64` and turns this red).
#[tokio::test(flavor = "multi_thread")]
async fn narrow_lane_tiles_restore_at_their_own_width() {
    let t = table();
    let binding = t.witness().binding.clone();
    let lane = |field: u8| binding.addr(field).unwrap().lane;
    let (f_n, f_s) = (1u8, 2u8);

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("narrow.lance");
    let sink = LanceCycleWriter::open(path.to_str().unwrap())
        .await
        .unwrap();
    let head = sink.head();
    let (writer, handle) = cycle_writer(sink, head, 8);

    // 256 u32 values with high bits set, so a widen or a truncate shows; 64
    // i32 values that straddle zero, so a lost sign shows.
    let u: Vec<u32> = (0..256u32)
        .map(|i| 0xF000_0000 | i.wrapping_mul(2_654_435_761))
        .collect();
    let s: Vec<i32> = (0..64i32).map(|i| (i - 32) * 1_000_003).collect();
    let (pu, ps) = ([u64::MAX, 0, 0b101, u64::MAX >> 1], [0b1101u64]);
    let (exit, ()) = tokio::join!(writer.run(), async {
        let mut log = MapLog::create(handle, OWNER, 1, 1, VersionClock::new()).unwrap();
        let v = log
            .advance_lanes(
                1,
                1,
                vec![],
                &binding,
                &[
                    (f_n, 3, LaneValues::U32(&u), &pu),
                    (f_s, 3, LaneValues::I32(&s), &ps),
                ],
            )
            .unwrap();
        assert!(matches!(log.settle_next().await, Some(Settled::Applied(x)) if x == v));
    });
    assert_eq!(exit.sink.head().0, head.0 + 2);

    let r = restore(&exit.sink, OWNER, VersionClock::new())
        .await
        .unwrap();
    assert_eq!(r.lanes.len(), 2);
    assert_eq!(
        r.lanes[&(lane(f_n), 3)],
        (OwnedLaneValues::U32(u.clone()), pu.to_vec())
    );
    assert_eq!(
        r.lanes[&(lane(f_s), 3)],
        (OwnedLaneValues::I32(s.clone()), ps.to_vec())
    );
}

/// An in-memory sink that accepts every cycle.
mod lance_graph_planner_sink {
    use lance_graph_contract::scheduler::DatasetVersion;
    use lance_graph_planner::persist_sink::{
        CommitError, CommitOutcome, CycleId, DetachedCycleBatch, FrameMeta, LandedSlot, WalSink,
        WriteFailed,
    };

    #[derive(Default)]
    pub struct Accept {
        head: u64,
    }

    impl WalSink for Accept {
        async fn commit_cycle(
            &mut self,
            batch: &DetachedCycleBatch,
        ) -> Result<CommitOutcome, CommitError> {
            self.head += 1;
            Ok(CommitOutcome::Committed {
                version: DatasetVersion(self.head),
                cycle: batch.frame.cycle,
                batch_hash: batch.batch_hash,
            })
        }
        async fn scan_sealed(
            &self,
            _after: Option<CycleId>,
        ) -> Result<Vec<LandedSlot>, WriteFailed> {
            Ok(Vec::new())
        }
        async fn timeline(&self) -> Result<Vec<FrameMeta>, WriteFailed> {
            Ok(Vec::new())
        }
    }
}
