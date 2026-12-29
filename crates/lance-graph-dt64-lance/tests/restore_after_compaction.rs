//! A restore does not depend on the order Lance stores the cycles in.
//!
//! Lance appends the fragment a compaction writes behind the ones it kept, so
//! old cycles can come back from a scan after young ones. That is observed
//! behaviour, not a contract, so each test asserts the order it needs before
//! it restores.

use lance::dataset::optimize::{
    commit_compaction, CompactionOptions, CompactionTask, IgnoreRemap, TaskData,
};
use lance::Dataset;
use lance_graph::graph::cycle_sink::LanceCycleWriter;
use lance_graph_dt64::dr::{LocalMap, MapRead, MapTable, RouteVersion, VersionClock, Width};
use lance_graph_dt64_lance::{restore, LaneValues, MapLog, Restored, Settled};
use lance_graph_intake::{ShapeConfig, Table};
use lance_graph_planner::persist_sink::WalSink;
use lance_graph_supervisor::cycle_writer::cycle_writer;
use std::sync::Arc;

const OWNER: u32 = 42;
const ADVANCES: u64 = 4;

/// Genesis (cycle 0) and four advances. Each advance rewrites map tile 1 and
/// lane tile 0, so replaying any two of them in the wrong order shows.
async fn land(path: &str) {
    let rows: Vec<Vec<Option<&str>>> = vec![
        vec![Some("K01"), Some("7"), Some("x")],
        vec![Some("K02"), Some("8"), Some("y")],
    ];
    let table = Table::from_rows(
        "compacted",
        0x0301_0000,
        &["code", "n", "s"],
        &rows,
        &ShapeConfig::default(),
    )
    .unwrap();
    let binding = table.witness().binding.clone();
    let sink = LanceCycleWriter::open(path).await.unwrap();
    let head = sink.head();
    let (writer, handle) = cycle_writer(sink, head, 8);
    let (_exit, ()) = tokio::join!(writer.run(), async {
        let mut log = MapLog::create(handle, OWNER, 1, 1, VersionClock::new()).unwrap();
        for v in 1..=ADVANCES {
            let map = LocalMap::prepare(Width::W64, &[v, 100 + v]).unwrap();
            let values: Vec<u64> = (0..64).map(|i| v * 1_000 + i).collect();
            log.advance_lanes(
                v,
                1,
                vec![(1, Some(map))],
                &binding,
                &[(1, 0, LaneValues::U64(&values), &[v])],
            )
            .unwrap();
            assert!(matches!(
                log.settle_next().await,
                Some(Settled::Applied(RouteVersion(a))) if a == v
            ));
        }
    });
}

/// Merge the fragments at `places` (positions in the manifest) into one.
async fn compact(path: &str, places: &[usize]) {
    let mut ds = Dataset::open(path).await.unwrap();
    let merged = places.iter().map(|&i| ds.fragments()[i].clone()).collect();
    let options = CompactionOptions::default();
    let task = CompactionTask {
        task: TaskData::rewrite_fragments(merged),
        read_version: ds.version().version,
        options: options.clone(),
    };
    let done = vec![task.execute(&ds).await.unwrap()];
    commit_compaction(&mut ds, done, Arc::new(IgnoreRemap {}), &options)
        .await
        .unwrap();
}

/// The cycles in the order the store returns them.
async fn stored_order(sink: &LanceCycleWriter) -> Vec<u64> {
    let mut cycles: Vec<u64> = sink
        .scan_sealed(None)
        .await
        .unwrap()
        .iter()
        .map(|l| l.cycle.0)
        .collect();
    cycles.dedup();
    cycles
}

fn answer(t: &MapTable, version: u64) -> Result<Vec<u64>, MapRead> {
    let d = t.diagnose_at(RouteVersion(version), 1)?;
    Ok((0..d.len())
        .map(|l| d.global(u8::try_from(l).unwrap()).unwrap())
        .collect())
}

fn assert_same(before: &Restored, after: &Restored) {
    assert_eq!(after.last, before.last);
    assert_eq!(after.next_position, before.next_position);
    assert_eq!(after.lanes, before.lanes);
    for v in 0..=ADVANCES {
        assert_eq!(
            answer(&after.table, v),
            answer(&before.table, v),
            "version {v}"
        );
    }
}

/// Land, restore, compact `places`, check that the store now returns the
/// cycles as `order`, and restore again from a fresh handle.
async fn survives(places: &[usize], order: &[u64]) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("map.lance");
    let path = path.to_str().unwrap();
    land(path).await;

    let sink = LanceCycleWriter::open(path).await.unwrap();
    assert_eq!(stored_order(&sink).await, [0, 1, 2, 3, 4], "as landed");
    let before = restore(&sink, OWNER, VersionClock::new()).await.unwrap();
    // The comparison below is against the newest advance, not an empty table.
    assert_eq!(before.last, RouteVersion(ADVANCES));
    assert_eq!(answer(&before.table, 1), Ok(vec![1, 101]));
    assert_eq!(answer(&before.table, ADVANCES), Ok(vec![4, 104]));
    assert_eq!(before.lanes.values().next().unwrap().1, [ADVANCES]);

    // One live writer per store: this one must go before the store is reopened.
    drop(sink);
    compact(path, places).await;
    let sink = LanceCycleWriter::open(path).await.unwrap();
    assert_eq!(
        stored_order(&sink).await,
        order,
        "the order this test needs"
    );
    match restore(&sink, OWNER, VersionClock::new()).await {
        Ok(after) => assert_same(&before, &after),
        Err(e) => panic!("restore after the compaction failed: {e:?}"),
    }
}

/// FAILS IF: the first stored cycle is taken for the genesis.
#[tokio::test(flavor = "multi_thread")]
async fn a_compacted_prefix_restores_as_before() {
    survives(&[0, 1], &[2, 3, 4, 0, 1]).await;
}

/// FAILS IF: advances are replayed in stored order. The genesis stays first
/// here, so this is not the prefix case again.
#[tokio::test(flavor = "multi_thread")]
async fn a_compacted_middle_restores_as_before() {
    survives(&[1, 2], &[0, 3, 4, 1, 2]).await;
}
