//! Counts per value over event rows, against a plain loop over the same rows:
//! more than 256 users and IPs, repeated events, rows without a user or an IP.

use lance_graph_intake::{IntakeRefusal, ShapeConfig, Table};
use lance_graph_quack::{Cmp, Col, Filter};

const USERS: usize = 700;
const IPS: usize = 600;
const COLUMNS: [&str; 3] = ["id", "usr", "ip"];
const USR: Col = Col(1);
const IP: Col = Col(2);

type Event = (Option<usize>, Option<usize>);

/// Every seventh event repeats the one before it.
fn events(n: usize) -> Vec<Event> {
    let mut out: Vec<Event> = Vec::new();
    for i in 0..n {
        let e = match i % 7 {
            6 => out[i - 1],
            _ => (
                (i % 19 != 3).then_some(i * 37 % USERS),
                (i % 23 != 5).then_some(i * 31 % IPS),
            ),
        };
        out.push(e);
    }
    out
}

fn cells(from: usize, ev: &[Event]) -> Vec<[Option<String>; 3]> {
    ev.iter()
        .enumerate()
        .map(|(i, (u, p))| {
            [
                Some((from + i + 1).to_string()),
                u.map(|u| format!("user{u}")),
                p.map(|p| format!("ip-{p}")),
            ]
        })
        .collect()
}

fn borrowed(rows: &[[Option<String>; 3]]) -> Vec<Vec<Option<&str>>> {
    rows.iter()
        .map(|r| r.iter().map(Option::as_deref).collect())
        .collect()
}

fn table(ev: &[Event]) -> Table {
    let rows = cells(0, ev);
    Table::from_rows(
        "signin",
        0x2B09_0002,
        &COLUMNS,
        &borrowed(&rows),
        &ShapeConfig::default(),
    )
    .expect("table")
}

fn ip_code(t: &Table, ip: usize) -> u32 {
    let slots = t.group_slots("ip").expect("text") as u32;
    (1..slots)
        .find(|&c| t.code_key("ip", c) == Some(format!("ip-{ip}")))
        .expect("a seen ip")
}

/// `ip IN (list)`.
fn from_ips(t: &Table, list: &[usize]) -> Filter {
    Filter::in_u32(IP, list.iter().map(|&p| ip_code(t, p)))
}

fn counts(t: &Table, filter: &Filter) -> Vec<i64> {
    let mut out = vec![-1; t.group_slots("usr").expect("text")];
    t.count_by("usr", filter, &mut out).expect("count_by");
    out
}

/// The oracle: a plain loop, `weight` rows for each event. Slot 0 is no user.
fn plain(t: &Table, ev: &[Event], weight: impl Fn(Option<usize>) -> i64) -> Vec<i64> {
    let mut by_user = vec![0; USERS];
    let mut none = 0;
    for &(u, p) in ev {
        match u {
            Some(u) => by_user[u] += weight(p),
            None => none += weight(p),
        }
    }
    let slots = t.group_slots("usr").expect("text") as u32;
    std::iter::once(none)
        .chain((1..slots).map(|c| {
            let name = t.code_key("usr", c).expect("a code");
            by_user[name["user".len()..].parse::<usize>().expect("user number")]
        }))
        .collect()
}

fn flagged() -> Vec<usize> {
    (0..IPS).filter(|p| p % 17 == 0).collect()
}

/// FAILS IF: a user past the first 256 is lost, a repeated event counts once,
/// a row without a user is dropped or given to a user, a row without an IP
/// passes `NOT IN`, or the groups do not add up to the popcount of the filter.
#[test]
fn semijoin_counts_equal_a_plain_loop() {
    let ev = events(5_000);
    let t = table(&ev);
    assert!(t.group_slots("usr").expect("text") > 257 && t.group_slots("ip") > Some(257));
    let list = flagged();
    let hit = |p: Option<usize>| p.is_some_and(|p| list.contains(&p));

    let semi = from_ips(&t, &list);
    let got = counts(&t, &semi);
    assert_eq!(got, plain(&t, &ev, |p| i64::from(hit(p))));
    assert!(got[0] > 0 && got.iter().any(|&n| n > 1), "anti-vacuity");
    assert_eq!(
        got.iter().sum::<i64>(),
        t.count_where(&semi).expect("count") as i64
    );

    let anti = Filter::negate(semi);
    let want = plain(&t, &ev, |p| i64::from(p.is_some() && !hit(p)));
    assert_eq!(counts(&t, &anti), want);

    // Each group is the popcount its own filter gives.
    for code in [1, 255, 256, 257, 400] {
        let one = Filter::and([from_ips(&t, &list), Filter::cmp(USR, Cmp::EqU32(code))]);
        let n = t.count_where(&one).expect("count") as i64;
        assert_eq!(got[code as usize], n, "code {code}");
    }
}

/// FAILS IF: a list with repeats is not a bag. Level `k` holds the IPs listed
/// more than `k` times; the levels' counts add up to the join.
#[test]
fn a_join_with_repeats_adds_up_by_level() {
    let ev = events(5_000);
    let t = table(&ev);
    let list = flagged();
    let times = |p: usize| if p.is_multiple_of(34) { 3 } else { 1 };
    let mut join = vec![0; t.group_slots("usr").expect("text")];
    for level in 0..3 {
        let ips: Vec<usize> = list.iter().copied().filter(|&p| times(p) > level).collect();
        let by = counts(&t, &from_ips(&t, &ips));
        join.iter_mut().zip(by).for_each(|(j, n)| *j += n);
    }
    let weight = |p: Option<usize>| p.filter(|p| list.contains(p)).map_or(0, times) as i64;
    assert_eq!(join, plain(&t, &ev, weight));
    assert_ne!(join, counts(&t, &from_ips(&t, &list)), "anti-vacuity");
}

/// FAILS IF: a late event or a deleted row is not seen by the next count, a
/// new user has no slot, or a buffer still holds the count before.
#[test]
fn late_rows_and_deletes_are_counted_at_the_next_call() {
    let mut ev = events(200);
    let mut t = table(&ev);
    let before = t.group_slots("usr").expect("text");
    // One buffer for every count, and a count between the changes, so that
    // anything kept from the call before would show.
    let mut out = vec![-1; before];
    let mut check = |t: &Table, ev: &[Event]| {
        out.resize(t.group_slots("usr").expect("text"), -1);
        t.count_by("usr", &from_ips(t, &[0]), &mut out)
            .expect("count_by");
        assert_eq!(out, plain(t, ev, |p| i64::from(p == Some(0))));
        out.clone()
    };
    let first = check(&t, &ev);

    let late: Vec<Event> = vec![
        (Some(USERS - 1), Some(0)),
        (Some(0), Some(0)),
        (None, Some(0)),
    ];
    let rows = cells(ev.len(), &late);
    ev.extend(&late);
    t.append(&borrowed(&rows)).expect("append");
    let appended = check(&t, &ev);
    assert_eq!(appended.len(), before + 1, "one new user");
    assert_eq!(appended.iter().sum::<i64>(), first.iter().sum::<i64>() + 3);

    t.delete_key(1).expect("delete");
    let deleted = check(&t, &ev[1..]);
    assert_ne!(deleted, appended, "the deleted row was from ip-0");
}

/// FAILS IF: a buffer that would lose or misplace rows, or a column without
/// groups, is accepted, or a refusal writes into the buffer.
#[test]
fn what_cannot_be_grouped_is_refused() {
    let t = table(&events(300));
    let every = Filter::cmp(Col(0), Cmp::GeI32(0));
    let need = t.group_slots("usr").expect("text");
    for have in [0, need - 1, need + 1] {
        let mut out = vec![7; have];
        assert_eq!(
            t.count_by("usr", &every, &mut out),
            Err(IntakeRefusal::GroupSlots { need, have })
        );
        assert!(out.iter().all(|&n| n == 7));
    }
    for column in ["id", "nope"] {
        assert_eq!(t.group_slots(column), None);
        assert_eq!(
            t.count_by(column, &every, &mut []),
            Err(IntakeRefusal::GroupKey(column.to_owned()))
        );
    }
}
