//! Counts per value over event rows, against a plain loop over the same rows:
//! more than 256 users and IPs, repeated events, rows without a user or an IP.

use lance_graph_contract::pg_row::AbsentAs;
use lance_graph_intake::{ColumnConfig, IntakeRefusal, ShapeConfig, Table};
use lance_graph_quack::bind::{table as from, Op, Predicate};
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

fn is(column: &str, value: &str) -> Predicate {
    Predicate::cmp(column, Op::Eq, value)
}

/// FAILS IF: a count, a count per user and a row list of one bound predicate
/// disagree with a plain loop; a value the column never held is an error, or
/// FALSE instead of UNKNOWN for a row without a value; or `IS NULL` or `LIKE`
/// is not counted.
#[test]
fn one_bound_predicate_answers_rows_counts_and_groups() {
    let ev = events(5_000);
    let t = table(&ev);
    // A row without an IP is UNKNOWN, spelled None, as in SQL.
    type Want = fn(Option<usize>) -> Option<bool>;
    let cases: [(Predicate, Want); 12] = [
        (is("ip", "never"), |p| p.map(|_| false)),
        (is("ip", "never").negate(), |p| p.map(|_| true)),
        (Predicate::cmp("ip", Op::Ne, "never"), |p| p.map(|_| true)),
        (is("ip", "never").or(is("ip", "ip-7")), |p| {
            p.map(|p| p == 7)
        }),
        (is("ip", "never").or(is("ip", "ip-7")).negate(), |p| {
            p.map(|p| p != 7)
        }),
        // UNKNOWN OR TRUE is TRUE; NOT (UNKNOWN OR FALSE) keeps nothing.
        (is("ip", "never").or(Predicate::is_null("ip")), |p| {
            Some(p.is_none())
        }),
        (
            is("ip", "never").and(Predicate::is_not_null("ip")).negate(),
            |_| Some(true),
        ),
        (Predicate::is_null("ip"), |p| Some(p.is_none())),
        (Predicate::cmp("ip", Op::Like, "ip-1%"), |p| {
            p.map(|p| p.to_string().starts_with('1'))
        }),
        (Predicate::cmp("ip", Op::Like, "%"), |p| p.map(|_| true)),
        (Predicate::cmp("ip", Op::Like, "%").negate(), |p| {
            p.map(|_| false)
        }),
        (Predicate::cmp("ip", Op::Like, "ip-__%"), |p| {
            p.map(|p| p >= 10)
        }),
    ];
    let mut out = vec![-1; t.group_slots("usr").expect("text")];
    for (i, (p, want)) in cases.into_iter().enumerate() {
        let q = t.bind(&from("signin").where_(p)).expect("bind");
        let kept = |p: Option<usize>| i64::from(want(p) == Some(true));
        let rows: Vec<u32> = (0u32..)
            .zip(&ev)
            .filter(|(_, (_, p))| kept(*p) == 1)
            .map(|(at, _)| at)
            .collect();
        assert_eq!(t.count_bound(&q), Ok(rows.len()), "case {i}");
        assert_eq!(t.positions_bound(&q), Ok(rows), "case {i}");
        t.count_by_bound("usr", &q, &mut out).expect("groups");
        assert_eq!(out, plain(&t, &ev, kept), "case {i}");
    }
}

/// FAILS IF: a value that was unknown when bound is still answered as unknown
/// after an append brought it, or a query of another shape is counted.
#[test]
fn a_bound_count_is_tied_to_its_version_and_shape() {
    let ev = events(300);
    let mut t = table(&ev);
    let new = from("signin").where_eq("ip", "brand new");
    let q = t.bind(&new).expect("bind");
    assert_eq!(t.count_bound(&q), Ok(0));
    t.append(&[vec![Some("9001"), None, Some("brand new")]])
        .expect("append");
    assert_eq!(t.count_bound(&q), Err(IntakeRefusal::Stale));
    let mut out = vec![7; t.group_slots("usr").expect("text")];
    assert_eq!(
        t.count_by_bound("usr", &q, &mut out),
        Err(IntakeRefusal::Stale)
    );
    let q = t.bind(&new).expect("bind");
    assert_eq!(t.count_bound(&q), Ok(1));

    // `COUNT(ip)`: the predicate and a value in `ip`, alone and per user.
    let ips = t.bind(&from("signin").count_of("ip")).expect("bind");
    let with_ip = |p: Option<usize>| i64::from(p.is_some());
    let brand_new = 1;
    let want: i64 = ev.iter().map(|(_, p)| with_ip(*p)).sum::<i64>() + brand_new;
    assert_eq!(t.count_bound(&ips), Ok(want as usize));
    let mut per_user = vec![0; t.group_slots("usr").expect("text")];
    t.count_by_bound("usr", &ips, &mut per_user)
        .expect("groups");
    let mut by = plain(&t, &ev, with_ip);
    by[0] += brand_new;
    assert_eq!(per_user, by);

    // `count()` is the same predicate; a sum of a field is not.
    let q = t.bind(&new.clone().count()).expect("bind");
    assert_eq!(t.count_bound(&q), Ok(1));
    let sum = t.bind(&new.sum("id")).expect("bind");
    assert!(t.count_bound(&sum).is_err());
    assert!(t.count_by_bound("usr", &sum, &mut out).is_err());
    assert!(out.iter().all(|&n| n == 7), "a refusal wrote");
    assert_eq!(
        t.count_by_bound("id", &q, &mut []),
        Err(IntakeRefusal::GroupKey("id".to_owned()))
    );
}

/// FAILS IF: in a column declared to hold '' and no NULL, a pattern that
/// covers most values keeps a '' it does not match, or drops one it does.
#[test]
fn broad_patterns_keep_empty_text_apart() {
    let words = ["", "a", "ab", "b", "", "cd"];
    let ids: Vec<String> = (1..=words.len()).map(|i| i.to_string()).collect();
    let rows: Vec<Vec<Option<&str>>> = ids
        .iter()
        .zip(words)
        .map(|(id, w)| vec![Some(id.as_str()), Some(w)])
        .collect();
    let empty = ColumnConfig {
        absent: Some(AbsentAs::EmptyText),
        ..ColumnConfig::default()
    };
    let shape = ShapeConfig {
        columns: [("word".to_owned(), empty)].into(),
        ..ShapeConfig::default()
    };
    let t = Table::from_rows("words", 0x2B09_0003, &["id", "word"], &rows, &shape).expect("table");
    let is = |op, v: &str| Predicate::cmp("word", op, v);
    for (p, want) in [
        (is(Op::Like, "%"), 6),
        (is(Op::Like, "%").negate(), 0),
        (is(Op::Like, "_%"), 4),
        (is(Op::Like, "_%").negate(), 2),
        (is(Op::Like, "%b%"), 2),
        (is(Op::Eq, "never"), 0),
        (is(Op::Ne, "never"), 6),
        (is(Op::Eq, ""), 2),
    ] {
        let q = t.bind(&from("words").where_(p.clone())).expect("bind");
        assert_eq!(t.count_bound(&q), Ok(want), "{p:?}");
        assert_eq!(t.positions_bound(&q).map(|r| r.len()), Ok(want), "{p:?}");
    }
}
