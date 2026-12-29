//! The hour without OpenObserve: rows as its search API returns them.

use serde_json::{json, Value as Json};
use signin_window_lab::*;

const START: i64 = 1_796_036_400_000_000; // 2026-11-30T11:00:00Z
const TENANT: &str = "lab_a";

fn silver(id: usize, at_us: i64, code: i64) -> Json {
    json!({"_timestamp": START + at_us, "tenant": TENANT, "source_profile": "entra_signin",
           "error_code": code, "lg_event_id": format!("e{id}"), "lg_schema_rev": SILVER_REV, "lg_origin": "vector"})
}

/// 300 sign-ins in 53 of the 60 minutes, from the hour's first to its last
/// microsecond; every fourth fails.
fn fixture() -> Vec<Json> {
    let mut rows: Vec<Json> = (0..298)
        .map(|i| {
            let minute = (i * i) % 53;
            let code = if i % 4 == 0 { 50126 } else { 0 };
            silver(i, minute as i64 * 60_000_000 + i as i64 * 190_000, code)
        })
        .collect();
    rows.push(silver(298, 0, 0));
    rows.push(silver(299, HOUR_US - 1, 50053));
    rows
}

fn hour<'a>(silver: &'a [Json], gold: &'a [Json]) -> Hour<'a> {
    Hour {
        tenant: TENANT,
        start_us: START,
        silver,
        gold,
    }
}

/// The oracle: a plain loop over distinct ids.
fn plain(rows: &[Json]) -> [Count; MINUTES] {
    let (mut out, mut seen) = ([Count::default(); MINUTES], Vec::new());
    for r in rows {
        if r["source_profile"] != "entra_signin" || seen.contains(&&r["lg_event_id"]) {
            continue;
        }
        seen.push(&r["lg_event_id"]);
        let c = &mut out[((r["_timestamp"].as_i64().unwrap() - START) / 60_000_000) as usize];
        c.signins += 1;
        c.failures += i64::from(r["error_code"] != 0);
    }
    out
}

/// Gold rows as they come back from OpenObserve: `lg` flattened.
fn stored(rows: &[Json]) -> Vec<Json> {
    rows.iter()
        .map(|r| {
            let mut o = r.as_object().unwrap().clone();
            let lg = o.remove("lg").unwrap();
            for (k, v) in lg.as_object().unwrap() {
                o.insert(format!("lg_{k}"), v.clone());
            }
            Json::Object(o)
        })
        .collect()
}

/// FAILS IF: a minute's count differs from the plain loop (also in the hour's
/// first and last microsecond), or a repeated delivery counts twice.
#[test]
fn counts_equal_a_plain_loop() {
    let mut rows = fixture();
    let want = plain(&rows);
    assert_eq!(hour(&rows, &[]).counts().unwrap(), want);
    assert_eq!(want.iter().map(|c| c.signins).sum::<i64>(), 300);
    assert!(want.iter().any(|c| c.signins == 0) && want[59].failures == 1);
    rows.extend_from_within(10..40);
    assert_eq!(hour(&rows, &[]).counts().unwrap(), want);
    rows[7]["_timestamp"] = json!(START + 58 * 60_000_000);
    assert_ne!(hour(&rows, &[]).counts().unwrap(), want, "one moved event");
}

/// FAILS IF: the first run leaves a minute out, a second run writes anything,
/// or a late event changes another minute than its own.
#[test]
fn a_late_event_revises_only_its_minute() {
    let mut rows = fixture();
    let first = hour(&rows, &[]).gold().unwrap();
    assert_eq!(first.len(), MINUTES, "zeros included");
    assert!(first.iter().all(|r| r["revision"] == 1));
    let mut gold = stored(&first);
    assert_eq!(hour(&rows, &gold).gold().unwrap(), Vec::<Json>::new());

    rows.push(silver(900, 17 * 60_000_000 + 5, 50126));
    let late = hour(&rows, &gold).gold().unwrap();
    assert_eq!(late.len(), 1);
    assert_eq!(late[0]["_timestamp"], START + 17 * 60_000_000);
    assert_eq!(late[0]["revision"], 2);
    let (c, was) = (plain(&rows)[17], plain(&fixture())[17]);
    assert_eq!(c.signins, was.signins + 1);
    assert_eq!(late[0]["signins"], c.signins);
    assert_eq!(late[0]["failures"], c.failures);

    gold.extend(stored(&late));
    gold.reverse(); // the order rows are read in does not matter
    assert_eq!(hour(&rows, &gold).gold().unwrap(), Vec::<Json>::new());
    assert_eq!(hour(&rows, &gold).held().unwrap()[17], (2, c));
}

/// FAILS IF: Gold handed back as input is counted or skipped silently.
#[test]
fn gold_is_refused_as_input() {
    let mut rows = fixture();
    let mut fed = stored(&hour(&rows, &[]).gold().unwrap()).swap_remove(3);
    fed["source_profile"] = json!("entra_signin");
    fed["error_code"] = json!(0);
    fed["lg_schema_rev"] = json!(SILVER_REV);
    rows.push(fed);
    assert_eq!(
        hour(&rows, &[]).gold(),
        Err(Refusal::Origin {
            row: 300,
            origin: ORIGIN.into()
        })
    );
}

/// FAILS IF: an hour read incompletely lowers what Gold already holds.
#[test]
fn an_incomplete_read_is_refused() {
    let rows = fixture();
    let gold = stored(&hour(&rows, &[]).gold().unwrap());
    assert!(matches!(
        hour(&rows[1..], &gold).gold(),
        Err(Refusal::Shrunk { minute: 0, .. })
    ));
}

/// FAILS IF: an hour without sign-ins is an error or leaves minutes out, or
/// another profile's record is counted.
#[test]
fn an_empty_hour_is_sixty_zeros() {
    let mut other = silver(1, 5, 0);
    other["source_profile"] = json!("entra_audit");
    other.as_object_mut().unwrap().remove("error_code");
    for rows in [vec![], vec![other]] {
        let g = hour(&rows, &[]).gold().unwrap();
        assert_eq!(g.len(), MINUTES);
        assert!(g.iter().all(|r| r["signins"] == 0 && r["failures"] == 0));
    }
}

/// FAILS IF: a row of another tenant, another hour or another schema, a
/// foreign Gold row, or two readings of one revision are accepted.
#[test]
fn rows_that_do_not_belong_are_refused() {
    let with = |field: &str, v: Json| {
        let mut rows = fixture();
        rows[5][field] = v;
        hour(&rows, &[]).gold().unwrap_err()
    };
    assert_eq!(with("tenant", json!("lab_b")), Refusal::Tenant { row: 5 });
    assert_eq!(
        with("_timestamp", json!(START + HOUR_US)),
        Refusal::Time { row: 5 }
    );
    assert_eq!(
        with("_timestamp", json!(START - 1)),
        Refusal::Time { row: 5 }
    );
    assert!(matches!(
        with("lg_schema_rev", json!("m365.silver.v2")),
        Refusal::Lanes(_)
    ));
    assert!(matches!(
        with("error_code", json!(null)),
        Refusal::Field { .. }
    ));

    let rows = fixture();
    let gold = stored(&hour(&rows, &[]).gold().unwrap());
    let mut twice = gold.clone();
    twice.push(gold[4].clone());
    assert_eq!(hour(&rows, &twice).gold().unwrap(), Vec::<Json>::new());
    twice[4]["signins"] = json!(99);
    assert!(matches!(
        hour(&rows, &twice).gold(),
        Err(Refusal::Conflict { minute: 4, .. })
    ));
    // Revision 1 read twice with different counts, revision 2 read around it.
    let mut newer = gold[4].clone();
    newer["revision"] = json!(2);
    let (one, other) = (twice[4].clone(), gold[4].clone());
    for order in [
        [&newer, &one, &other],
        [&one, &newer, &other],
        [&one, &other, &newer],
    ] {
        let read: Vec<Json> = order.into_iter().cloned().collect();
        assert_eq!(
            hour(&rows, &read).held(),
            Err(Refusal::Conflict {
                minute: 4,
                revision: 1
            })
        );
    }
    let mut foreign = gold;
    foreign[0]["lg_origin"] = json!("vector");
    assert_eq!(
        hour(&rows, &foreign).gold(),
        Err(Refusal::NotGold { row: 0 })
    );
}
