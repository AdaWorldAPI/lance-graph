//! Every program against a scalar recomputation on synthetic data.

use residual_load_lab::calendar::{berlin_day, civil, day_type, month, ordinal, ymd, DAYS};
use residual_load_lab::engine::{find_node, hop, Daily, Days, Measure, Observations};
use residual_load_lab::graph::Graph;
use residual_load_lab::stats::Calendar;
use std::collections::BTreeMap;

/// A small deterministic generator.
struct Rng(u64);
impl Rng {
    fn below(&mut self, n: u64) -> i32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n) as i32
    }
}

fn winter() -> Days {
    Days {
        months: vec![11, 12, 1, 2],
        years: vec![2024, 2025],
    }
}

fn fixture() -> (Daily, Vec<Option<i32>>) {
    let mut r = Rng(0x9E37_79B9);
    let temp: Vec<Option<i32>> = (0..DAYS)
        .map(|d| (d % 97 != 0).then(|| r.below(4000) - 1500))
        .collect();
    let mut zone = |bias: i32| {
        let load = (0..DAYS)
            .map(|d| {
                (d % 53 != 0).then(|| 50_000 + bias - 4 * temp[d].unwrap_or(0) + r.below(9000))
            })
            .collect::<Vec<_>>();
        let ren = (0..DAYS).map(|_| Some(r.below(40_000))).collect::<Vec<_>>();
        [load, ren]
    };
    let zones = [zone(0), zone(700)];
    (Daily::new(&temp, &zones), temp)
}

#[test]
fn calendar_round_trips_and_switches_clocks() {
    for d in 0..DAYS {
        let (y, m, dd) = ymd(d);
        assert_eq!(ordinal(y, m, dd), Some(d as u32));
    }
    assert_eq!(ordinal(2023, 12, 31), None);
    let utc = |y, m, d, h: i64| civil(y, m, d) * 86_400 + h * 3_600;
    // Winter: 23:00 UTC starts the next Berlin day. Summer: 22:00 UTC does.
    assert_eq!(berlin_day(utc(2023, 12, 31, 23)), Some(0));
    assert_eq!(berlin_day(utc(2024, 3, 30, 22)), ordinal(2024, 3, 30));
    assert_eq!(berlin_day(utc(2024, 3, 31, 22)), ordinal(2024, 4, 1));
    assert_eq!(berlin_day(utc(2025, 10, 25, 22)), ordinal(2025, 10, 26));
    assert_eq!(berlin_day(utc(2025, 10, 26, 22)), ordinal(2025, 10, 26));
    assert_eq!(day_type(ordinal(2024, 10, 3).unwrap() as usize), 2);
    assert_eq!(day_type(ordinal(2025, 4, 18).unwrap() as usize), 2); // Good Friday
}

#[test]
fn lookup_and_hop() {
    let mut g = Graph::default();
    let (de, pl) = (g.node(0, "Germany"), g.node(0, "Poland"));
    let wind = g.node(1, "Wind onshore");
    g.edge(de, 0, wind);
    g.edge(de, 1, pl);
    g.edge(pl, 1, de);
    assert_eq!(find_node(&g, "BiddingZone", "Germany"), Ok(de));
    assert!(find_node(&g, "TimeSeries", "Germany").is_err());
    assert!(find_node(&g, "BiddingZone", "Atlantis").is_err());
    assert_eq!(hop(&g, de, 1), Ok(vec![pl as usize]));
    assert_eq!(hop(&g, de, 0), Ok(vec![wind as usize]));
    assert_eq!(hop(&g, wind, 0), Ok(vec![]));
}

#[test]
fn daily_mean_matches_scalar() {
    let mut r = Rng(7);
    let mut o = Observations::default();
    let mut want: BTreeMap<usize, (i64, i64)> = BTreeMap::new();
    for _ in 0..20_000 {
        let (s, d, v) = (r.below(3), r.below(DAYS as u64 / 2), r.below(1000) - 500);
        o.push(s as u32, d as u32, v);
        let e = want.entry(s as usize * DAYS + d as usize).or_default();
        *e = (e.0 + i64::from(v), e.1 + 1);
    }
    let got = o.daily_mean(3, None).unwrap();
    for (i, g) in got.iter().enumerate() {
        assert_eq!(
            *g,
            want.get(&i).map(|(s, n)| *s as f64 / *n as f64),
            "slot {i}"
        );
    }
}

#[test]
fn slope_matches_demeaned_rows() {
    let (d, temp) = fixture();
    let rows = d.rows(&winter(), 0).unwrap();
    assert!(rows
        .iter()
        .all(|&r| temp[r].is_some() && matches!(ymd(r).1, 11 | 12 | 1 | 2)));
    for cal in [Calendar::DayType, Calendar::MonthDayType] {
        for m in [Measure::Load, Measure::Renewable, Measure::Residual] {
            let key = |r: usize| match cal {
                Calendar::DayType => day_type(r),
                Calendar::MonthDayType => month(r) * 4 + day_type(r),
            };
            let mut mean: BTreeMap<u32, (f64, f64, f64)> = BTreeMap::new();
            for &r in &rows {
                let e = mean.entry(key(r)).or_default();
                *e = (
                    e.0 + f64::from(d.temp()[r]),
                    e.1 + f64::from(d.lane(0, m)[r]),
                    e.2 + 1.0,
                );
            }
            let dev = |r: usize| {
                let e = mean[&key(r)];
                (
                    f64::from(d.temp()[r]) - e.0 / e.2,
                    f64::from(d.lane(0, m)[r]) - e.1 / e.2,
                )
            };
            let xx: f64 = rows.iter().map(|&r| dev(r).0.powi(2)).sum();
            let beta = rows.iter().map(|&r| dev(r).0 * dev(r).1).sum::<f64>() / xx;
            let rss: f64 = rows
                .iter()
                .map(|&r| (dev(r).1 - beta * dev(r).0).powi(2))
                .sum();
            let se = (rss / (rows.len() - mean.len() - 1) as f64 / xx).sqrt();
            let mut score: BTreeMap<u32, f64> = BTreeMap::new();
            for &r in &rows {
                let (x, y) = dev(r);
                *score.entry(month(r)).or_default() += x * (y - beta * x);
            }
            let c = score.len() as f64;
            let clustered =
                (score.values().map(|s| s * s).sum::<f64>() * c / (c - 1.0)).sqrt() / xx;
            let got = d.slope(&winter(), 0, m, cal).unwrap().unwrap();
            let close = |a: f64, b: f64| (a - b).abs() <= 1e-9 * (1.0 + b.abs());
            assert!(
                close(got.beta, beta) && close(got.se, se) && close(got.se_month, clustered),
                "{cal:?} {m:?} {got:?}"
            );
            assert_eq!((got.n, got.cells), (rows.len() as u64, mean.len() as u64));
        }
    }
}

#[test]
fn overlap_matches_sorting() {
    let (d, _) = fixture();
    let rows: Vec<usize> = (0..DAYS)
        .filter(|&r| matches!(ymd(r).1, 11 | 12 | 1 | 2) && r % 53 != 0)
        .collect();
    let kth = |z: usize, k: usize| {
        let mut v: Vec<i32> = rows
            .iter()
            .map(|&r| d.lane(z, Measure::Residual)[r])
            .collect();
        v.sort_unstable_by(|a, b| b.cmp(a));
        v[k - 1]
    };
    for k in [1, 10, 25, 60] {
        let (a, b) = (kth(0, k), kth(1, rows.len() / 4));
        let top = rows
            .iter()
            .filter(|&&r| d.lane(0, Measure::Residual)[r] >= a);
        let hit = top
            .clone()
            .filter(|&&r| d.lane(1, Measure::Residual)[r] >= b)
            .count();
        assert_eq!(d.overlap(&winter(), 0, 1, k), Ok((hit, top.count())));
    }
}

#[test]
fn empty_and_degenerate_selections_have_no_slope() {
    let (d, _) = fixture();
    let one = Days {
        months: vec![1],
        years: vec![],
    };
    // An empty IN-list is refused by the lowering or selects nothing; never a number.
    assert!(!matches!(
        d.slope(&one, 0, Measure::Load, Calendar::DayType),
        Ok(Some(_))
    ));
}
