//! The page's entry points. Numbers in, numbers out through [`BUF`]; the
//! daily table is linked in from `data/daily.bin`.

use crate::calendar::{day_type, month, DAYS, DAY_TYPES};
use crate::engine::{Daily, Days, Measure};
use crate::stats::{group_means, Calendar};
use std::cell::RefCell;

static BIN: &[u8] = include_bytes!("../data/daily.bin");
const ZONES: usize = 11;

thread_local! {
    static DAILY: Daily = load();
    static BUF: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
}

fn load() -> Daily {
    let v: Vec<Option<i32>> = BIN
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| i32::from_le_bytes(*b))
        .map(|x| (x != i32::MIN).then_some(x))
        .collect();
    let lane = |i: usize| v[i * DAYS..(i + 1) * DAYS].to_vec();
    let zones: Vec<_> = (0..ZONES)
        .map(|z| [lane(1 + 2 * z), lane(2 + 2 * z)])
        .collect();
    Daily::new(&lane(0), &zones)
}

/// `months`: bit `m-1`; `years`: bit 0 = 2024, bit 1 = 2025.
fn days(months: u32, years: u32) -> Days {
    Days {
        months: (1..=12).filter(|m| months >> (m - 1) & 1 == 1).collect(),
        years: (0..2)
            .filter(|y| years >> y & 1 == 1)
            .map(|y| 2024 + y)
            .collect(),
    }
}

fn answer(v: Vec<f64>) -> usize {
    BUF.with_borrow_mut(|b| {
        *b = v;
        b.len()
    })
}

/// Where the last answer starts.
#[no_mangle]
pub extern "C" fn buf() -> *const f64 {
    BUF.with_borrow(|b| b.as_ptr())
}

fn measure(m: u32) -> Measure {
    [Measure::Load, Measure::Renewable, Measure::Residual][m as usize % 3]
}
fn calendar(c: u32) -> Calendar {
    if c == 0 {
        Calendar::MonthDayType
    } else {
        Calendar::DayType
    }
}

/// `[beta, se, se_month, n, groups, months]` for Germany; empty if undefined.
#[no_mangle]
pub extern "C" fn slope(months: u32, years: u32, m: u32, cal: u32) -> usize {
    let s = DAILY.with(|d| d.slope(&days(months, years), 0, measure(m), calendar(cal)));
    answer(match s {
        Ok(Some(s)) => vec![
            s.beta,
            s.se,
            s.se_month,
            s.n as f64,
            s.cells as f64,
            s.months as f64,
        ],
        _ => vec![],
    })
}

/// `[day, x, y]*`: kept days with the calendar taken out and the overall mean
/// put back, i.e. the points the fitted line runs through.
#[no_mangle]
pub extern "C" fn points(months: u32, years: u32, m: u32, cal: u32) -> usize {
    let (q, y) = (days(months, years), measure(m));
    answer(DAILY.with(|d| {
        let (Ok(rows), Ok(cells)) = (d.rows(&q, 0), d.moments(&q, 0, y)) else {
            return vec![];
        };
        let means = group_means(&cells, DAY_TYPES, calendar(cal));
        let n = rows.len().max(1) as f64;
        let gx = cells.iter().map(|c| c.sum_x as f64).sum::<f64>() / n;
        let gy = cells.iter().map(|c| c.sum_y as f64).sum::<f64>() / n;
        rows.iter()
            .flat_map(|&r| {
                let c = means[month(r) as usize * DAY_TYPES + day_type(r) as usize];
                let (x, v) = (f64::from(d.temp()[r]), f64::from(d.lane(0, y)[r]));
                [r as f64, x - c.0 + gx, v - c.1 + gy]
            })
            .collect()
    }))
}

/// `[shared, of]*` per neighbour, zones 1..=10.
#[no_mangle]
pub extern "C" fn overlap(months: u32, years: u32, k: u32) -> usize {
    let q = days(months, years);
    answer(DAILY.with(|d| {
        (1..ZONES)
            .flat_map(|z| {
                let (a, b) = d.overlap(&q, 0, z, k as usize).unwrap_or((0, 0));
                [a as f64, b as f64]
            })
            .collect()
    }))
}
