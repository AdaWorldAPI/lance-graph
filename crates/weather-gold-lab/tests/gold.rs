//! Every check on synthetic months, no data needed. Each "is unchanged" check
//! has a twin that must change.

use lance_graph_intake::Datum;
use weather_gold_lab::*;

const CELLS: usize = 5;
const GROUPS: usize = CELLS * 4;

/// A reproducible month: `steps` six-hourly fields over [`CELLS`] cells.
fn month(sites: &[String], seed: u64, steps: usize) -> Vec<Row<'_>> {
    let mut s = seed;
    let mut rnd = |lo: i64, hi: i64| {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (lo + ((s >> 33) as i64) % (hi - lo)) as i16
    };
    let mut rows = Vec::new();
    for i in 0..steps * CELLS {
        let site = &sites[i % CELLS * 4 + i / CELLS % 4];
        let t = rnd(-2_000, 3_000);
        let v = [
            t,
            rnd(-900, 900) + t / 9,
            rnd(-900, 900),
            rnd(-6_000, 6_000),
            rnd(0, 10_001),
        ];
        rows.push(silver(rows.len() as i64 + 1, site, v));
        if i % 7 == 0 {
            rows.push(junk(rows.len() as i64 + 1, site));
        }
    }
    rows
}

fn fold(rows: &[Row], src: &str, pair: (&str, &str)) -> Gold {
    let t = table(&profile().unwrap(), rows).unwrap();
    gold(&t, &compile(src, &t).unwrap(), pair, GROUPS).unwrap()
}

#[test]
fn gold_equals_a_plain_loop_for_every_pair() {
    let sites = sites(GROUPS);
    let rows = month(&sites, 1, 120);
    for pair in PAIRS {
        let g = fold(&rows, &recipe(), pair);
        assert_eq!(g, plain(&rows, pair, GROUPS).unwrap(), "{pair:?}");
        assert!(g.iter().all(|m| m.n == 30), "{pair:?}");
    }
    assert_ne!(
        fold(&rows, &recipe(), PAIRS[0]),
        fold(&rows, &recipe(), PAIRS[1])
    );
}

#[test]
fn flagged_rows_do_not_reach_gold() {
    let sites = sites(GROUPS);
    let rows = month(&sites, 2, 120);
    let mut clean = rows.clone();
    clean.retain(|r| r[8] == Some(Datum::Int(0)));
    assert!(clean.len() < rows.len());
    let g = fold(&rows, &recipe(), PAIRS[1]);
    assert_eq!(g, fold(&clean, &recipe(), PAIRS[1]));
    assert_ne!(g, fold(&rows, UNGUARDED, PAIRS[1]));
}

#[test]
fn an_absent_value_is_left_out_not_read_as_zero() {
    let sites = sites(GROUPS);
    let mut rows = month(&sites, 3, 120);
    rows.iter_mut().step_by(3).for_each(|r| r[2] = None);
    let g = fold(&rows, &recipe(), PAIRS[1]);
    assert_eq!(g, plain(&rows, PAIRS[1], GROUPS).unwrap());
    for r in &mut rows {
        r[2] = r[2].or(Some(Datum::Int(0)));
    }
    assert_ne!(g, plain(&rows, PAIRS[1], GROUPS).unwrap());
}

#[test]
fn wind_needs_both_components() {
    let r = silver(1, "g0000", [0, i16::MIN, 300, 0, 0]);
    assert_eq!((r[3], r[4]), (None, None));
    assert_eq!(
        silver(1, "g0000", [0, 400, 300, 0, 0])[3],
        Some(Datum::Int(500))
    );
}

#[test]
fn months_merge_in_any_order_and_equal_one_table() {
    let sites = sites(GROUPS);
    let months: Vec<_> = (0..4)
        .map(|m| month(&sites, 10 + m, 112 + 4 * m as usize))
        .collect();
    let parts: Vec<_> = months
        .iter()
        .map(|m| fold(m, &recipe(), PAIRS[2]))
        .collect();
    let mut sums = [parts[0].clone(), parts[3].clone()];
    (1..4).for_each(|i| merge(&mut sums[0], &parts[i]).unwrap());
    (0..3)
        .rev()
        .for_each(|i| merge(&mut sums[1], &parts[i]).unwrap());
    let mut all = months.concat();
    for (i, r) in all.iter_mut().enumerate() {
        r[0] = Some(Datum::Int(i as i64 + 1));
    }
    assert_eq!(sums[0], sums[1]);
    assert_eq!(sums[0], fold(&all, &recipe(), PAIRS[2]));
    assert_ne!(sums[0], parts[0]);
}

/// `x' = 18x + 3200, y' = 5y - 2x` applied to the sums and to the rows.
#[test]
fn a_unit_change_on_the_sums_equals_recomputing() {
    let sites = sites(GROUPS);
    let mut rows = month(&sites, 5, 120);
    let before = fold(&rows, &recipe(), PAIRS[1]);
    let mapped: Gold = before
        .iter()
        .map(|m| m.checked_affine([18, 0, -2, 5], [3200, 0]).unwrap())
        .collect();
    for r in rows.iter_mut().filter(|r| r[8] == Some(Datum::Int(0))) {
        let (Some(Datum::Int(x)), Some(Datum::Int(y))) = (r[2], r[3]) else {
            unreachable!()
        };
        r[2] = Some(Datum::Int(18 * x + 3200));
        r[3] = Some(Datum::Int(5 * y - 2 * x));
    }
    assert_eq!(mapped, fold(&rows, &recipe(), PAIRS[1]));
    assert_ne!(mapped, before);
}

#[test]
fn days_fall_in_the_right_month() {
    let days = |y: usize| (y - 1959) * 365 + (y - 1957) / 4;
    assert_eq!(year_month(0), (1959, 0));
    assert_eq!(year_month(365 + 59), (1960, 1), "29 February 1960");
    assert_eq!(year_month(365 + 60), (1960, 2));
    assert_eq!(year_month(days(2000) + 59), (2000, 1), "29 February 2000");
    assert_eq!(year_month(days(2001) + 59), (2001, 2));
    assert_eq!(year_month(93_543 / 4), (2023, 0), "the archive's last day");
}

#[cfg(feature = "upstream")]
#[test]
fn vectors_own_vrl_gives_the_same_gold() {
    let sites = sites(GROUPS);
    let mut rows = month(&sites, 7, 120);
    rows.iter_mut().step_by(5).for_each(|r| r[2] = None);
    for pair in PAIRS {
        let up = upstream(&rows, pair, GROUPS).unwrap();
        assert_eq!(up, fold(&rows, &recipe(), pair), "{pair:?}");
    }
}
