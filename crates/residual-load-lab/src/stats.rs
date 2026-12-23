//! Fixed-effects OLS projected from grouped cross moments. No row is read here.

use lance_graph_mask_risc::CrossPowerSums;

/// A within-cell slope.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Slope {
    /// Change in `y` per unit of `x`, in lane units.
    pub beta: f64,
    /// Homoskedastic standard error.
    pub se: f64,
    /// Standard error clustered by month (small-sample factor `C/(C-1)`).
    pub se_month: f64,
    /// Rows used.
    pub n: u64,
    /// Non-empty calendar groups absorbed.
    pub cells: u64,
    /// Months contributing.
    pub months: u64,
}

/// Which calendar dummies are absorbed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Calendar {
    /// Day type only.
    DayType,
    /// Month (of a given year) × day type.
    MonthDayType,
}

/// The absorbed group of every fine cell, merged from the cells themselves:
/// both calendars are roll-ups of ONE grouped pass.
fn absorbed(cells: &[CrossPowerSums], per_month: usize, cal: Calendar) -> Vec<CrossPowerSums> {
    match cal {
        Calendar::MonthDayType => cells.to_vec(),
        Calendar::DayType => {
            let mut t = vec![CrossPowerSums::default(); per_month];
            for (i, m) in cells.iter().enumerate() {
                let a = &mut t[i % per_month];
                a.n += m.n;
                a.sum_x += m.sum_x;
                a.sum_y += m.sum_y;
                a.sum_x_sq += m.sum_x_sq;
                a.sum_y_sq += m.sum_y_sq;
                a.sum_xy += m.sum_xy;
            }
            (0..cells.len()).map(|i| t[i % per_month]).collect()
        }
    }
}

/// Mean `(x, y)` of the group each fine cell is absorbed into.
pub fn group_means(cells: &[CrossPowerSums], per_month: usize, cal: Calendar) -> Vec<(f64, f64)> {
    absorbed(cells, per_month, cal)
        .iter()
        .map(|g| {
            let n = g.n.max(1) as f64;
            (g.sum_x as f64 / n, g.sum_y as f64 / n)
        })
        .collect()
}

/// `y ~ x + C(group)`, the calendar-adjusted slope.
///
/// By Frisch-Waugh a regression with one dummy per group equals the regression
/// of group-demeaned `y` on group-demeaned `x`, whose sums follow from the
/// moments the `GROUP BY` returned. Cell `m * per_month + t` belongs to month
/// `m`, so the month-clustered variance needs no second pass either.
///
/// `None` when no group has spread in `x`, or no residual degree of freedom is
/// left.
pub fn fixed_effects_slope(
    cells: &[CrossPowerSums],
    per_month: usize,
    cal: Calendar,
) -> Option<Slope> {
    let groups = absorbed(cells, per_month, cal);
    let g = match cal {
        Calendar::MonthDayType => &groups[..],
        Calendar::DayType => &groups[..per_month],
    }
    .iter()
    .filter(|g| g.n > 0)
    .count() as u64;
    // Cell sums about the mean of the group the cell is absorbed into.
    // Exact integers over the group size, so nothing is lost to cancellation:
    // n_g·Σ(x-x̄_g)(y-ȳ_g) = n_g·Σxy - X_g·Σy - Y_g·Σx + n·X_g·Y_g / n_g.
    let about: Vec<(f64, f64, f64)> = cells
        .iter()
        .zip(&groups)
        .map(|(m, g)| {
            if m.n == 0 {
                return (0.0, 0.0, 0.0);
            }
            let (n, ng) = (i128::from(m.n), i128::from(g.n));
            let (sx, sy) = (i128::from(m.sum_x), i128::from(m.sum_y));
            let (gx, gy) = (i128::from(g.sum_x), i128::from(g.sum_y));
            let sq = (ng * ng) as f64;
            let f = |cross: i128, a: i128, ga: i128, b: i128, gb: i128| {
                (ng * ng * cross - ng * (ga * b + gb * a) + n * ga * gb) as f64 / sq
            };
            (
                f(m.sum_xy, sx, gx, sy, gy),
                f(m.sum_x_sq as i128, sx, gx, sx, gx),
                f(m.sum_y_sq as i128, sy, gy, sy, gy),
            )
        })
        .collect();
    let (xy, xx, yy) = about
        .iter()
        .fold((0.0, 0.0, 0.0), |s, c| (s.0 + c.0, s.1 + c.1, s.2 + c.2));
    let n: u64 = cells.iter().map(|m| m.n).sum();
    if xx <= 0.0 || n < g + 2 {
        return None;
    }
    let beta = xy / xx;
    let se = ((yy - beta * xy).max(0.0) / (n - g - 1) as f64 / xx).sqrt();
    let (mut meat, mut months) = (0.0, 0u64);
    for (month, sums) in cells.chunks(per_month).zip(about.chunks(per_month)) {
        if month.iter().any(|m| m.n > 0) {
            let score: f64 = sums.iter().map(|(a, b, _)| a - beta * b).sum();
            meat += score * score;
            months += 1;
        }
    }
    let c = months as f64;
    let se_month = if months > 1 {
        (meat * c / (c - 1.0)).sqrt() / xx
    } else {
        f64::NAN
    };
    Some(Slope {
        beta,
        se,
        se_month,
        n,
        cells: g,
        months,
    })
}
