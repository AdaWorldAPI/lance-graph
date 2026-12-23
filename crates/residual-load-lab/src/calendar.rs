//! Day ordinals (day 0 = 2024-01-01, Europe/Berlin) and calendar cells.

/// Days covered: 2024 (leap) and 2025.
pub const DAYS: usize = 366 + 365;
/// Months covered.
pub const MONTHS: usize = 24;
/// Day types per month; see [`day_type`].
pub const DAY_TYPES: usize = 4;
/// Days from 1970-01-01 to 2024-01-01.
const EPOCH: i64 = 19_723;

/// Days since 1970-01-01 of a civil date.
pub fn civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    era * 146_097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719_468
}

/// `(year, month, day)` of a day ordinal.
pub fn ymd(day: usize) -> (i64, i64, i64) {
    let z = day as i64 + EPOCH + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    (y, m, doy - (153 * mp + 2) / 5 + 1)
}

/// Day ordinal of a civil date, `None` outside the covered range.
pub fn ordinal(y: i64, m: i64, d: i64) -> Option<u32> {
    let o = civil(y, m, d) - EPOCH;
    (0..DAYS as i64).contains(&o).then_some(o as u32)
}

/// Monday = 0 … Sunday = 6 (2024-01-01 was a Monday).
pub fn weekday(day: usize) -> usize {
    day % 7
}

/// 01:00 UTC on the last Sunday of `month`, the EU clock-change instant.
fn eu_switch(y: i64, month: i64) -> i64 {
    let last = civil(y, month, 31);
    // 1970-01-01 was a Thursday, so (days + 3) % 7 is Monday-based.
    let back = ((last + 3).rem_euclid(7) + 1) % 7;
    (last - back) * 86_400 + 3_600
}

/// The Berlin day ordinal of a UTC timestamp.
pub fn berlin_day(unix: i64) -> Option<u32> {
    let (y, ..) = ymd_unix(unix);
    let summer = unix >= eu_switch(y, 3) && unix < eu_switch(y, 10);
    let o = (unix + if summer { 7_200 } else { 3_600 }).div_euclid(86_400) - EPOCH;
    (0..DAYS as i64).contains(&o).then_some(o as u32)
}

fn ymd_unix(unix: i64) -> (i64, i64, i64) {
    let o = unix.div_euclid(86_400) - EPOCH;
    if o >= 0 {
        ymd(o as usize)
    } else {
        (2023, 12, 31)
    }
}

/// Nationwide German public holidays (movable feasts from Easter Sunday).
fn holiday(day: usize) -> bool {
    let (y, m, d) = ymd(day);
    let easter = if y == 2024 { (3, 31) } else { (4, 20) };
    let e = civil(y, easter.0, easter.1);
    let rel = civil(y, m, d) - e;
    matches!((m, d), (1, 1) | (5, 1) | (10, 3) | (12, 25) | (12, 26))
        || matches!(rel, -2 | 1 | 39 | 50)
}

/// 0 workday, 1 Saturday, 2 Sunday or public holiday, 3 turn of the year
/// (24 December to 6 January, whatever the weekday).
pub fn day_type(day: usize) -> u32 {
    let (_, m, d) = ymd(day);
    if (m == 12 && d >= 24) || (m == 1 && d <= 6) {
        3
    } else if weekday(day) == 6 || holiday(day) {
        2
    } else {
        u32::from(weekday(day) == 5)
    }
}

/// Month ordinal, January 2024 = 0.
pub fn month(day: usize) -> u32 {
    let (y, m, _) = ymd(day);
    ((y - 2024) * 12 + m - 1) as u32
}
