//! Every query of the workflow, each lowered once and run by the one evaluator.

use crate::calendar::{day_type, month, ymd, DAYS, DAY_TYPES, MONTHS};
use crate::graph::{full_mask, Graph, EDGE_DST, EDGE_PRED, EDGE_SRC, LIVE};
use crate::stats::{fixed_effects_slope, Calendar, Slope};
use lance_graph_mask_risc::{
    execute_into, materialize_rows, words_for, CrossPowerSums, Foreign, GroupKey, LaneRef, Out,
    Planes, Program, Scratch, Terminal, Value,
};
use lance_graph_quack::bind::table;
use lance_graph_quack::{
    avg_finish, lower, lower_group_avg, Agg, Cmp, Col, Filter, GroupAddr, Mask, Query,
};

/// The one error type of the lab: a message naming the step.
pub type Res<T> = Result<T, String>;

fn run(p: &Program, planes: &Planes<'_>, out: Out<'_>) -> Res<Value> {
    let mut scratch = Scratch::for_program(p, planes.n_rows).map_err(|e| format!("{e:?}"))?;
    execute_into(p, planes, &Foreign::NONE, &mut scratch, out).map_err(|e| format!("{e:?}"))
}

fn plan(filter: Filter, agg: Agg) -> Res<Program> {
    lower(&Query { filter, agg }).map_err(|e| format!("{e:?}"))
}

/// The one node with this type and name.
pub fn find_node(g: &Graph, kind: &str, name: &str) -> Res<u32> {
    let q = table("node")
        .where_eq("type", kind)
        .where_eq("name", name)
        .rows()
        .bind(g)
        .map_err(|e| format!("{e:?}"))?;
    let p = lower(&q).map_err(|e| format!("{e:?}"))?;
    let rows = g.with_nodes(|planes| -> Res<Vec<usize>> {
        let mut m = vec![0; words_for(planes.n_rows)];
        run(&p, planes, Out::Mask(&mut m))?;
        Ok(materialize_rows(&m, planes.n_rows))
    })?;
    match rows[..] {
        [row] => Ok(row as u32),
        _ => Err(format!("{kind} {name}: {} matches", rows.len())),
    }
}

/// `out(pred)` from one node: the target nodes, in row order.
pub fn hop(g: &Graph, from: u32, pred: u32) -> Res<Vec<usize>> {
    let n = g.ntype.len();
    let p = plan(
        Filter::and([
            Filter::plane(LIVE),
            Filter::cmp(EDGE_SRC, Cmp::EqU32(from)),
            Filter::cmp(EDGE_PRED, Cmp::EqU32(pred)),
        ]),
        Agg::ScatterOrU32 {
            fk: EDGE_DST,
            out_rows: n as u32,
        },
    )?;
    let mut m = vec![0; words_for(n)];
    g.with_edges(|planes| run(&p, planes, Out::Mask(&mut m)))?;
    Ok(materialize_rows(&m, n))
}

/// Observations in long form: one row per (series, instant).
#[derive(Default)]
pub struct Observations {
    /// Series ordinal.
    pub series: Vec<u32>,
    /// Day ordinal.
    pub day: Vec<u32>,
    /// Value, in the source's fixed-point unit.
    pub value: Vec<i32>,
}

impl Observations {
    /// Append one observation.
    pub fn push(&mut self, series: u32, day: u32, value: i32) {
        self.series.push(series);
        self.day.push(day);
        self.value.push(value);
    }

    /// `SELECT series, day, AVG(value) GROUP BY series, day` for the `n`
    /// series, optionally only where `keep` is set. Slot `s * DAYS + d`.
    pub fn daily_mean(&self, n: usize, keep: Option<&[u64]>) -> Res<Vec<Option<f64>>> {
        let rows = self.value.len();
        let live = full_mask(rows);
        let planes = Planes {
            n_rows: rows,
            masks: &[&live, keep.unwrap_or(&live)],
            lanes: &[
                LaneRef::U32(&self.series),
                LaneRef::U32(&self.day),
                LaneRef::I32(&self.value),
            ],
        };
        let k = n * DAYS;
        let p = lower_group_avg(
            &Filter::plane(Mask(u16::from(keep.is_some()))),
            GroupAddr::Pair {
                hi: Col(0),
                lo: Col(1),
                stride: DAYS as u32,
            },
            Col(2),
            k as u32,
        )
        .map_err(|e| format!("{e:?}"))?;
        let (mut sum, mut count) = (vec![0i64; k], vec![0i64; k]);
        run(&p.sum, &planes, Out::I64(&mut sum))?;
        run(&p.count, &planes, Out::I64(&mut count))?;
        Ok(sum
            .iter()
            .zip(&count)
            .map(|(&s, &c)| avg_finish(s, c as u64))
            .collect())
    }
}

/// Lane order of the daily table.
const MOY: Col = Col(0);
const YEAR: Col = Col(1);
const MONTH: u16 = 2;
const DTYPE: u16 = 3;
const TEMP: u16 = 4;

/// What a zone's daily lanes measure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Measure {
    /// Grid load.
    Load = 0,
    /// Wind plus solar.
    Renewable = 1,
    /// Load minus wind and solar.
    Residual = 2,
}

/// Which days a query looks at.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Days {
    /// Months of the year, 1..=12.
    pub months: Vec<u32>,
    /// Calendar years.
    pub years: Vec<u32>,
}

/// The daily table. Row `d` of every lane is day `d`.
pub struct Daily {
    cal: [Vec<u32>; 4],
    temp: Vec<i32>,
    lanes: Vec<Vec<i32>>,
    valid: Vec<Vec<u64>>,
}

impl Daily {
    /// Build from daily temperature (0.01 °C) and per-zone `[load, wind+solar]`
    /// (MW); `None` clears the day's validity bit.
    pub fn new(temp: &[Option<i32>], zones: &[[Vec<Option<i32>>; 2]]) -> Self {
        let cal = [
            (0..DAYS).map(|d| ymd(d).1 as u32).collect(),
            (0..DAYS).map(|d| ymd(d).0 as u32).collect(),
            (0..DAYS).map(month).collect(),
            (0..DAYS).map(day_type).collect(),
        ];
        let bits = |f: &dyn Fn(usize) -> bool| {
            let mut m = vec![0u64; words_for(DAYS)];
            (0..DAYS)
                .filter(|&d| f(d))
                .for_each(|d| m[d / 64] |= 1 << (d % 64));
            m
        };
        let mut valid = vec![bits(&|d| temp[d].is_some())];
        let mut lanes = Vec::new();
        for [load, ren] in zones {
            valid.push(bits(&|d| load[d].is_some() && ren[d].is_some()));
            let l: Vec<i32> = load.iter().map(|v| v.unwrap_or(0)).collect();
            let r: Vec<i32> = ren.iter().map(|v| v.unwrap_or(0)).collect();
            let residual = l.iter().zip(&r).map(|(a, b)| a - b).collect();
            lanes.extend([l, r, residual]);
        }
        Self {
            cal,
            temp: temp.iter().map(|t| t.unwrap_or(0)).collect(),
            lanes,
            valid,
        }
    }

    /// Mean temperature lane, 0.01 °C.
    pub fn temp(&self) -> &[i32] {
        &self.temp
    }
    /// One zone's lane, MW.
    pub fn lane(&self, zone: usize, m: Measure) -> &[i32] {
        &self.lanes[zone * 3 + m as usize]
    }

    fn col(zone: usize, m: Measure) -> Col {
        Col(TEMP + 1 + (zone * 3 + m as usize) as u16)
    }
    fn valid(zone: usize) -> Filter {
        Filter::plane(Mask(1 + zone as u16))
    }
    fn filter(days: &Days) -> Filter {
        Filter::and([
            Filter::in_u32(MOY, days.months.iter().copied()),
            Filter::in_u32(YEAR, days.years.iter().copied()),
        ])
    }
    fn run(&self, p: &Program, out: Out<'_>) -> Res<Value> {
        let masks: Vec<&[u64]> = self.valid.iter().map(Vec::as_slice).collect();
        let lanes: Vec<LaneRef<'_>> = self
            .cal
            .iter()
            .map(|l| LaneRef::U32(l))
            .chain([LaneRef::I32(&self.temp)])
            .chain(self.lanes.iter().map(|l| LaneRef::I32(l)))
            .collect();
        let planes = Planes {
            n_rows: DAYS,
            masks: &masks,
            lanes: &lanes,
        };
        run(p, &planes, out)
    }
    fn count(&self, f: Filter) -> Res<usize> {
        match self.run(&plan(f, Agg::Count)?, Out::None)? {
            Value::Count(n) => Ok(n),
            v => Err(format!("count returned {v:?}")),
        }
    }

    /// The days a filter keeps.
    pub fn rows(&self, days: &Days, zone: usize) -> Res<Vec<usize>> {
        let f = Filter::and([
            Filter::plane(Mask(0)),
            Self::valid(zone),
            Self::filter(days),
        ]);
        let mut m = vec![0; words_for(DAYS)];
        self.run(&plan(f, Agg::Rows)?, Out::Mask(&mut m))?;
        Ok(materialize_rows(&m, DAYS))
    }

    /// The program behind [`Self::slope`]: the filter as Quack lowers it, with
    /// the grouped cross-moment terminal in place of the count. Quack has no
    /// `Agg` for that terminal, so the swap happens here.
    pub fn slope_program(days: &Days, zone: usize, y: Measure) -> Res<Program> {
        let f = Filter::and([
            Filter::plane(Mask(0)),
            Self::valid(zone),
            Self::filter(days),
        ]);
        let p = plan(f, Agg::Count)?;
        let Terminal::Count { mask } = p.terminal else {
            return Err("count lowered to another terminal".into());
        };
        Ok(Program::new(
            p.ops,
            Terminal::GroupCrossPowerSumsI32 {
                mask,
                key: GroupKey::Pair {
                    hi: MONTH,
                    lo: DTYPE,
                    stride: DAY_TYPES as u32,
                },
                x: TEMP,
                y: Self::col(zone, y).0,
            },
        ))
    }

    /// The grouped cross moments of temperature and `y`, one slot per
    /// (month, day type).
    pub fn moments(&self, days: &Days, zone: usize, y: Measure) -> Res<Vec<CrossPowerSums>> {
        let mut cells = vec![CrossPowerSums::default(); MONTHS * DAY_TYPES];
        self.run(
            &Self::slope_program(days, zone, y)?,
            Out::CrossPowerSums(&mut cells),
        )?;
        Ok(cells)
    }

    /// `y ~ temperature + calendar`, in MW per 0.01 °C.
    pub fn slope(&self, days: &Days, zone: usize, y: Measure, cal: Calendar) -> Res<Option<Slope>> {
        Ok(fixed_effects_slope(
            &self.moments(days, zone, y)?,
            DAY_TYPES,
            cal,
        ))
    }

    /// The largest `t` with at least `k` kept days at `residual >= t`.
    fn kth_largest(&self, base: &Filter, col: Col, k: usize) -> Res<i32> {
        let (mut lo, mut hi) = (i64::from(i32::MIN), i64::from(i32::MAX) + 1);
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            let f = Filter::and([base.clone(), Filter::cmp(col, Cmp::GeI32(mid as i32))]);
            if self.count(f)? >= k {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        Ok(lo as i32)
    }

    /// Of `zone`'s `k` highest residual-load days, how many fall in the top
    /// quarter of `other`'s: `(shared, k actually compared)`.
    pub fn overlap(&self, days: &Days, zone: usize, other: usize, k: usize) -> Res<(usize, usize)> {
        let base = Filter::and([Self::filter(days), Self::valid(zone), Self::valid(other)]);
        let n = self.count(base.clone())?;
        if n < 4 {
            return Ok((0, 0));
        }
        let k = k.min(n);
        let (a, b) = (
            Self::col(zone, Measure::Residual),
            Self::col(other, Measure::Residual),
        );
        let ta = self.kth_largest(&base, a, k)?;
        let tb = self.kth_largest(&base, b, n / 4)?;
        let top = Filter::and([base, Filter::cmp(a, Cmp::GeI32(ta))]);
        let shared = Filter::and([top.clone(), Filter::cmp(b, Cmp::GeI32(tb))]);
        Ok((self.count(shared)?, self.count(top)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rank search covers the whole lane range, not a plausible MW range.
    #[test]
    fn overlap_ranks_residuals_far_outside_the_megawatt_range() {
        let at = |v: i32| (0..DAYS).map(|d| (d < 4).then_some(v - d as i32)).collect();
        let zone: [Vec<Option<i32>>; 2] = [
            at(-20_000_000),
            at(0)
                .into_iter()
                .map(|v: Option<i32>| v.map(|_| 0))
                .collect(),
        ];
        let daily = Daily::new(&vec![Some(0); DAYS], &[zone.clone(), zone]);
        let days = Days {
            months: vec![1],
            years: vec![2024],
        };
        assert_eq!(daily.overlap(&days, 0, 1, 1), Ok((1, 1)));
    }
}
