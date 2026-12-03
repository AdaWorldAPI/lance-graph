//! The nightly landing (census S9, landing half): a closed day lands only when
//! every closed window agrees with the oracle.
//!
//! - A day that agrees lands once; an unchanged day writes nothing.
//! - One disagreeing window lands nothing, claims no version, and the previous
//!   landing restores unchanged.
//! - The `disable-nightly-compare` ablation lands the corrupted day and must
//!   turn `a_disagreeing_window_lands_nothing_and_the_previous_landing_stays`
//!   red.

use lance_graph::graph::cycle_sink::LanceCycleWriter;
use lance_graph_dt64::dr::{RouteVersion, VersionClock};
use lance_graph_dt64_lance::{restore, LaneValues, MapLog, Nightly, OwnedLaneValues, Settled};
use lance_graph_intake::{ShapeConfig, Table};
use lance_graph_supervisor::cycle_writer::cycle_writer;

const OWNER: u32 = 42;

fn table() -> Table {
    let rows: Vec<Vec<Option<&str>>> = vec![
        vec![Some("K01"), Some("7"), Some("x")],
        vec![Some("K02"), Some("8"), Some("y")],
    ];
    Table::from_rows(
        "nightly",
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

/// Per-window folds of one closed day (24 hourly windows, non-trivial values).
fn windows(seed: u64) -> Vec<u64> {
    (0..24u64).map(|h| seed * 1_000 + h * h).collect()
}

/// FAILS IF: an agreeing day does not land, lands as more than one Lance
/// version, or does not restore exactly; or an agreeing day with nothing
/// changed submits a cycle (writes a Lance version or claims a route version).
#[tokio::test(flavor = "multi_thread")]
async fn an_agreeing_day_lands_once_and_an_unchanged_day_writes_nothing() {
    let t = table();
    let binding = t.witness().binding.clone();
    let lane = binding.addr(1).unwrap().lane;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("nightly.lance");
    let sink = LanceCycleWriter::open(path.to_str().unwrap())
        .await
        .unwrap();
    let head = sink.head();
    let (writer, handle) = cycle_writer(sink, head, 8);

    let (n1, p1) = (words(1), [u64::MAX]);
    let (w1, w2) = (windows(1), windows(2));
    let (exit, ()) = tokio::join!(writer.run(), async {
        let mut log = MapLog::create(handle, OWNER, 1, 1, VersionClock::new()).unwrap();
        // Day 1: every window agrees and a tile changed.
        let day1 = log
            .land_if_agreed(
                &w1,
                &w1.clone(),
                1,
                1,
                vec![],
                &binding,
                &[(1, 0, LaneValues::U64(&n1), &p1)],
            )
            .unwrap();
        assert_eq!(day1, Nightly::Landed(RouteVersion(1)));
        // Day 2: every window agrees and nothing changed.
        let day2 = log
            .land_if_agreed(&w2, &w2.clone(), 1, 1, vec![], &binding, &[])
            .unwrap();
        assert_eq!(day2, Nightly::Unchanged);
        assert_eq!(log.pending(), 2, "genesis and day 1 only");
        // Genesis settles silently; day 1 is the one applied advance.
        assert!(matches!(
            log.settle_next().await,
            Some(Settled::Applied(RouteVersion(1)))
        ));
        assert!(log.settle_next().await.is_none());
    });

    // Genesis plus day 1: two Lance versions, none for the unchanged day.
    assert_eq!(exit.sink.head().0, head.0 + 2);
    let r = restore(&exit.sink, OWNER, VersionClock::new())
        .await
        .unwrap();
    assert_eq!(r.last, RouteVersion(1));
    assert_eq!(r.lanes.len(), 1);
    assert_eq!(r.lanes[&(lane, 0)], (OwnedLaneValues::U64(n1), p1.to_vec()));
}

/// FAILS IF: a day with one corrupted window lands anything, claims a route
/// version, or changes what restores; or the gate refuses an agreeing day
/// (the day-3 landing). Under `disable-nightly-compare` the corrupted day
/// lands, the store gains a version and restore shows the corrupted tile.
#[tokio::test(flavor = "multi_thread")]
async fn a_disagreeing_window_lands_nothing_and_the_previous_landing_stays() {
    let t = table();
    let binding = t.witness().binding.clone();
    let lane = binding.addr(1).unwrap().lane;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("corrupt.lance");
    let sink = LanceCycleWriter::open(path.to_str().unwrap())
        .await
        .unwrap();
    let head = sink.head();
    let (writer, handle) = cycle_writer(sink, head, 8);

    let (n1, n2, p) = (words(1), words(2), [u64::MAX]);
    let w = windows(7);
    // One event in hour 13 counted twice on the live side.
    let mut corrupted = w.clone();
    corrupted[13] += 1;
    let (exit, ()) = tokio::join!(writer.run(), async {
        let mut log = MapLog::create(handle, OWNER, 1, 1, VersionClock::new()).unwrap();
        let day1 = log
            .land_if_agreed(
                &w,
                &w.clone(),
                1,
                1,
                vec![],
                &binding,
                &[(1, 0, LaneValues::U64(&n1), &p)],
            )
            .unwrap();
        assert_eq!(day1, Nightly::Landed(RouteVersion(1)));
        while log.pending() > 0 {
            log.settle_next().await;
        }

        let day2 = log
            .land_if_agreed(
                &corrupted,
                &w,
                2,
                1,
                vec![],
                &binding,
                &[(1, 0, LaneValues::U64(&n2), &p)],
            )
            .unwrap();
        assert_eq!(day2, Nightly::Disagrees { window: 13 });
        assert_eq!(log.pending(), 0, "nothing submitted");

        // The refusal claimed nothing: the next agreeing day is version 2.
        let day3 = log
            .land_if_agreed(&w, &w.clone(), 2, 1, vec![], &binding, &[])
            .unwrap();
        assert_eq!(day3, Nightly::Unchanged);
    });

    assert_eq!(exit.sink.head().0, head.0 + 2, "genesis and day 1 only");
    let r = restore(&exit.sink, OWNER, VersionClock::new())
        .await
        .unwrap();
    assert_eq!(r.last, RouteVersion(1));
    assert_eq!(r.lanes[&(lane, 0)], (OwnedLaneValues::U64(n1), p.to_vec()));
}

/// FAILS IF: a live tier that closed a different number of windows than the
/// oracle lands anyway, or a missing trailing window reads as agreement.
#[tokio::test(flavor = "multi_thread")]
async fn a_window_count_mismatch_lands_nothing() {
    let t = table();
    let binding = t.witness().binding.clone();

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("count.lance");
    let sink = LanceCycleWriter::open(path.to_str().unwrap())
        .await
        .unwrap();
    let head = sink.head();
    let (writer, handle) = cycle_writer(sink, head, 8);

    let (n1, p) = (words(1), [u64::MAX]);
    let w = windows(3);
    let (exit, ()) = tokio::join!(writer.run(), async {
        let mut log = MapLog::create(handle, OWNER, 1, 1, VersionClock::new()).unwrap();
        // The live tier is missing the last window; the first 23 agree.
        let day = log
            .land_if_agreed(
                &w[..23],
                &w,
                1,
                1,
                vec![],
                &binding,
                &[(1, 0, LaneValues::U64(&n1), &p)],
            )
            .unwrap();
        assert_eq!(
            day,
            Nightly::WindowCount {
                ours: 23,
                oracle: 24
            }
        );
        while log.pending() > 0 {
            log.settle_next().await;
        }
    });

    assert_eq!(exit.sink.head().0, head.0 + 1, "genesis only");
    let r = restore(&exit.sink, OWNER, VersionClock::new())
        .await
        .unwrap();
    assert!(r.lanes.is_empty());
}
