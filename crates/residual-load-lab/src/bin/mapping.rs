//! Does the math survive the mapping? Real daily data goes through a VRL
//! recipe instead of the hand-bound table, and on into the grid model.
//!
//! `mapping <daily.bin> <buses.csv> <lines.csv>`
//!
//! Bars, fixed before the first run:
//!
//! | id | claim | pass |
//! |---|---|---|
//! | M1 | two sources with different names, column order and bad rows map to one answer | every cell's six sums equal |
//! | M2 | the recipe's fold is the hand-bound fold | every cell equal |
//! | M3 | Vector's own VRL, event by event, gives the same sums | every cell equal |
//! | M4 | residual = load - renewables, which VRL refuses to compute, follows from the moments | slope within 1e-12 relative |
//! | M5 | two one-year recipes merge to the two-year recipe | every cell equal |
//! | M6 | absent temperatures are left out, not read as 0 degrees | equal to deleting the rows |
//! | M7 | regress then propagate = propagate then regress, on the German grid | 1e-9 of the largest response |
//! | M8 | the electrical Morton prefix fold equals the scalar fold | every tile equal |
//! | M9 | Vector's output values, placed into lanes with no text in between, give the same sums; a replayed batch adds nothing | every cell equal, 0 appended |
//! | S1 | the slope beats time-shifted temperatures (serial dependence kept) | p < 0.05 |
//!
//! Controls that MUST differ: C1 a program with two fields swapped (M1), C6 the
//! absent values read as 0 (M6), C7 a different grid (M7).

use lance_graph_intake::{ShapeConfig, Table};
use lance_graph_mask_risc::{CrossPowerSums, LaneRef, Out, Planes, Scratch, Value};
use lance_graph_quack::{lower, Agg, Col, Filter, Mask, Query};
use lance_graph_vrl::{Recipe, Witness};
use perturbation_sim::cascade_key::cascade_keys;
use perturbation_sim::eigen::symmetric_eigen;
use perturbation_sim::flow::dc_flows;
use residual_load_lab::calendar::{day_type, month, ymd, DAYS, DAY_TYPES, MONTHS};
use residual_load_lab::engine::{Daily, Days, Measure};
use residual_load_lab::graph::full_mask;
use residual_load_lab::stats::{fixed_effects_slope, Calendar};

type R<T> = Result<T, Box<dyn std::error::Error>>;
type Cells = Vec<CrossPowerSums>;
type Rows = Vec<Vec<Option<String>>>;

/// Source A: English names, a quality column, plain order.
const A: &str = "\
.cell = .properties.cell.value
.t = .properties.temp.value
.load = .properties.load.value
.ren = .properties.windsolar.value
if .properties.winter.value != 1 { abort }
if .properties.bad.value != 0 { abort }";
/// Source B: German names, other order, the flag's sense inverted.
const B: &str = "\
if .properties.gueltig.value == 0 { abort }
if .properties.winterhalbjahr.value < 1 { abort }
.ren = .properties.wind_pv.value
.load = .properties.netzlast.value
.t = .properties.temperatur.value
.cell = .properties.zelle.value";

struct Source {
    names: Vec<&'static str>,
    rows: Rows,
}

struct Raw {
    temp: Vec<Option<i32>>,
    load: Vec<Option<i32>>,
    ren: Vec<Option<i32>>,
}

fn winter(d: usize) -> bool {
    matches!(ymd(d).1, 11 | 12 | 1 | 2)
}
fn cell(d: usize) -> usize {
    month(d) as usize * DAY_TYPES + day_type(d) as usize
}
fn text(v: impl ToString) -> Option<String> {
    Some(v.to_string())
}

/// Every seventh day arrives twice in both sources: once good, once as a
/// flagged row with nonsense values.
fn sources(raw: &Raw) -> [Source; 2] {
    let (mut a, mut b) = (Rows::new(), Rows::new());
    let mut key = 0;
    for d in 0..DAYS {
        for bad in [false, true] {
            if bad && d % 7 != 0 {
                continue;
            }
            key += 1;
            let v = |x: Option<i32>, junk: i32| {
                if bad {
                    text(junk)
                } else {
                    x.map(|x| x.to_string())
                }
            };
            let (t, l, r) = (
                v(raw.temp[d], 9_999),
                v(raw.load[d], -1),
                v(raw.ren[d], 777_777),
            );
            let c = text(format!("c{:03}", cell(d)));
            let w = i32::from(winter(d));
            a.push(vec![
                text(key),
                c.clone(),
                t.clone(),
                l.clone(),
                r.clone(),
                text(w),
                text(i32::from(bad)),
                text(ymd(d).0),
            ]);
            b.push(vec![
                text(i32::from(!bad)),
                r,
                text(key),
                l,
                text(w),
                c,
                t,
                text(ymd(d).0),
            ]);
        }
    }
    [
        Source {
            names: vec![
                "id",
                "cell",
                "temp",
                "load",
                "windsolar",
                "winter",
                "bad",
                "year",
            ],
            rows: a,
        },
        Source {
            names: vec![
                "gueltig",
                "wind_pv",
                "nr",
                "netzlast",
                "winterhalbjahr",
                "zelle",
                "temperatur",
                "jahr",
            ],
            rows: b,
        },
    ]
}

/// Intake keeps the key positive and detects the rest; the declared encodings
/// are the ones a comparison needs.
fn table(s: &Source, key: &str, class: u32) -> R<Table> {
    use lance_graph_contract::pg_row::{LaneEncoding, PgType};
    use lance_graph_intake::ColumnConfig;
    let mut config = ShapeConfig {
        key: Some(key.into()),
        ..ShapeConfig::default()
    };
    for n in &s.names {
        if !matches!(*n, "cell" | "zelle") {
            config.columns.insert(
                (*n).into(),
                ColumnConfig {
                    ty: Some(PgType::Int4),
                    encoding: Some(LaneEncoding::Signed),
                    ..ColumnConfig::default()
                },
            );
        }
    }
    let rows: Vec<Vec<Option<&str>>> = s
        .rows
        .iter()
        .map(|r| r.iter().map(|c| c.as_deref()).collect())
        .collect();
    Table::from_rows("daily", class, &s.names, &rows, &config).map_err(|e| format!("{e:?}").into())
}

/// Compile `src` against the table and fold the moments of `(t, y)`, one slot
/// per calendar cell.
fn moments(t: &Table, src: &str, cell_col: &str, x: &str, y: &str) -> R<Cells> {
    let e = |e: lance_graph_vrl::Refusal| format!("{e:?}");
    let tw = t.witness();
    let w = Witness {
        binding: tw.binding,
        store: tw.store,
        view: tw.view,
        frames: tw.frames,
        source: tw.source,
    };
    let r =
        Recipe::compile(src, w.view, lance_graph_dt64::view_class(w.binding.class())).map_err(e)?;
    let p = r
        .prepare_moments(r.n_rows(&w).map_err(e)?, "cell", x, y)
        .map_err(e)?;
    let mut by_code = vec![CrossPowerSums::default(); MONTHS * DAY_TYPES + 1];
    let mut scratch = p.scratch().map_err(e)?;
    r.run_into(&p, &w, &mut scratch, Out::CrossPowerSums(&mut by_code))
        .map_err(e)?;
    // The group key is the column's dictionary code; the cell is its text.
    let mut out = vec![CrossPowerSums::default(); MONTHS * DAY_TYPES];
    for (code, m) in by_code.into_iter().enumerate().filter(|(_, m)| m.n > 0) {
        let name = t
            .code_key(cell_col, code as u32)
            .ok_or("code without text")?;
        out[name[1..].parse::<usize>()?] = m;
    }
    Ok(out)
}

fn add(m: &mut CrossPowerSums, x: i64, y: i64) {
    m.n += 1;
    m.sum_x += x;
    m.sum_y += y;
    m.sum_x_sq += (x * x) as u128;
    m.sum_y_sq += (y * y) as u128;
    m.sum_xy += i128::from(x * y);
}

/// `src` run by Vector's VRL over one event per row, then folded in plain code.
#[cfg(feature = "upstream")]
fn upstream(s: &Source, src: &str, y: &str) -> R<Cells> {
    use vrl::compiler::{
        compile_with_external, runtime::Runtime, state::ExternalEnv, CompileConfig, TargetValue,
        TimeZone,
    };
    use vrl::value::{kind::Collection, Kind, ObjectMap, Secrets, Value as V};
    let mut kinds = std::collections::BTreeMap::new();
    for n in &s.names {
        let k = if matches!(*n, "cell" | "zelle") {
            Kind::bytes()
        } else {
            Kind::integer()
        };
        let value = std::collections::BTreeMap::from([("value".into(), k)]);
        kinds.insert((*n).into(), Kind::object(Collection::from(value)));
    }
    let top = std::collections::BTreeMap::from([(
        "properties".into(),
        Kind::object(Collection::from(kinds)),
    )]);
    let env = ExternalEnv::new_with_kind(
        Kind::object(Collection::from(top)),
        Kind::object(Collection::empty()),
    );
    let program = compile_with_external(src, &vrl::stdlib::all(), &env, CompileConfig::default())
        .map_err(|d| {
            format!(
                "upstream refuses: {:?}",
                d.iter().map(|x| x.code).collect::<Vec<_>>()
            )
        })?
        .program;
    let mut out = vec![CrossPowerSums::default(); MONTHS * DAY_TYPES];
    let mut rt = Runtime::default();
    for row in &s.rows {
        let mut props = ObjectMap::new();
        for (n, c) in s.names.iter().zip(row) {
            let mut v = ObjectMap::new();
            if let Some(c) = c {
                let parsed = c
                    .parse::<i64>()
                    .map_or_else(|_| V::from(c.as_str()), V::Integer);
                v.insert("value".into(), parsed);
            }
            props.insert((*n).into(), V::Object(v));
        }
        let mut target = TargetValue {
            value: V::Object(ObjectMap::from([("properties".into(), V::Object(props))])),
            metadata: V::Object(ObjectMap::new()),
            secrets: Secrets::new(),
        };
        rt.clear();
        if let Err(e) = rt.resolve(&mut target, &program, &TimeZone::default()) {
            // An abort is a drop; any other error would be a silent loss.
            if !matches!(e, vrl::compiler::runtime::Terminate::Abort(_)) {
                return Err(format!("upstream runtime error: {e:?}").into());
            }
            continue;
        }
        let V::Object(o) = &target.value else {
            return Err("not an object".into());
        };
        let int = |k: &str| match o.get(k) {
            Some(V::Integer(i)) => Some(*i),
            _ => None,
        };
        // Text comes back as its own variant in some revisions, bytes in others.
        let cell = o.get("cell").map(|c| c.to_string_lossy().into_owned());
        if let (Some(x), Some(y), Some(c)) = (int("t"), int(y), cell) {
            add(&mut out[c[1..].parse::<usize>()?], x, y);
        }
    }
    Ok(out)
}

/// The in-process route: Vector's VRL runs the program, its `Value`s go into
/// the output table's lanes where they stand (`VectorRoute::receive_values`),
/// and the moments are folded there. Returns the sums and the replay's appends.
#[cfg(feature = "upstream")]
fn intercepted(s: &Source, y: &str) -> R<(Cells, usize)> {
    use lance_graph_contract::pg_row::{AbsentAs, LaneEncoding as E, PgType};
    use lance_graph_intake::{ColumnConfig, SourceProfile};
    use lance_graph_vector::{output_profile, vector_remap, Ack, VectorRoute};
    use vrl::compiler::{
        runtime::Runtime, state::ExternalEnv, CompileConfig, TargetValue, TimeZone,
    };
    use vrl::value::{kind::Collection, Kind, ObjectMap, Secrets, Value as V};
    let mut config = ShapeConfig {
        key: Some("id".into()),
        ..ShapeConfig::default()
    };
    let mut kinds = std::collections::BTreeMap::new();
    for n in &s.names {
        let (ty, encoding, kind) = if *n == "cell" {
            (PgType::Text, E::TextCode, Kind::bytes())
        } else {
            (PgType::Int4, E::Signed, Kind::integer())
        };
        config.columns.insert(
            (*n).into(),
            ColumnConfig {
                ty: Some(ty),
                encoding: Some(encoding),
                absent: Some(AbsentAs::Null),
            },
        );
        kinds.insert(
            (*n).into(),
            Kind::object(Collection::from(std::collections::BTreeMap::from([(
                "value".into(),
                kind,
            )]))),
        );
    }
    let iris: Vec<String> = s.names.iter().map(|n| format!("grid:{n}")).collect();
    let pairs: Vec<(&str, &str)> = s
        .names
        .iter()
        .copied()
        .zip(iris.iter().map(String::as_str))
        .collect();
    let e = |e: &dyn std::fmt::Debug| format!("{e:?}");
    let source = SourceProfile::new(0x2B07_0021, &pairs, config).map_err(|x| e(&x))?;
    // No rows: the table only carries the view the recipe compiles against.
    let empty = Table::from_rows_in("source", &source, &s.names, &[]).map_err(|x| e(&x))?;
    let w = empty.witness();
    let recipe = Recipe::compile(A, w.view, lance_graph_dt64::view_class(w.binding.class()))
        .map_err(|x| e(&x))?;
    let profile = output_profile(&recipe, &source, 0x2B07_0022).map_err(|x| e(&x))?;
    let mut route = VectorRoute::new("landed", &profile, "1").map_err(|x| e(&x))?;

    let lg = std::collections::BTreeMap::from([
        ("event_id".into(), Kind::bytes()),
        ("schema_rev".into(), Kind::bytes()),
    ]);
    let top = std::collections::BTreeMap::from([
        ("properties".into(), Kind::object(Collection::from(kinds))),
        ("lg".into(), Kind::object(Collection::from(lg))),
    ]);
    let env = ExternalEnv::new_with_kind(
        Kind::object(Collection::from(top)),
        Kind::object(Collection::empty()),
    );
    let program = vrl::compiler::compile_with_external(
        &vector_remap(A, &recipe),
        &vrl::stdlib::all(),
        &env,
        CompileConfig::default(),
    )
    .map_err(|d| {
        format!(
            "upstream refuses the remap: {:?}",
            d.iter().map(|x| x.code).collect::<Vec<_>>()
        )
    })?
    .program;
    let mut rt = Runtime::default();
    let mut kept = Vec::new();
    for (i, row) in s.rows.iter().enumerate() {
        let mut props = ObjectMap::new();
        for (n, c) in s.names.iter().zip(row) {
            let v = c.as_deref().map(|c| {
                (
                    "value".into(),
                    c.parse::<i64>().map_or_else(|_| V::from(c), V::Integer),
                )
            });
            props.insert((*n).into(), V::Object(v.into_iter().collect()));
        }
        let lg = ObjectMap::from([
            ("event_id".into(), V::from(format!("e{i}"))),
            ("schema_rev".into(), V::from("1")),
        ]);
        let mut t = TargetValue {
            value: V::Object(ObjectMap::from([
                ("properties".into(), V::Object(props)),
                ("lg".into(), V::Object(lg)),
            ])),
            metadata: V::Object(ObjectMap::new()),
            secrets: Secrets::new(),
        };
        rt.clear();
        if rt.resolve(&mut t, &program, &TimeZone::default()).is_ok() {
            kept.push(t.value);
        }
    }
    let batch: Vec<&V> = kept.iter().collect();
    let appended = |a: Ack| match a {
        Ack::Committed { appended, .. } => Ok(appended),
        Ack::Refused(r) => Err(format!("route refused the batch: {r:?}")),
    };
    if appended(route.receive_values(&batch))? != kept.len() {
        return Err("the first delivery lost events".into());
    }
    let replay = appended(route.receive_values(&batch))?;
    let gold = ".cell = .properties.cell.value\n.t = .properties.t.value\n.load = .properties.load.value\n.ren = .properties.ren.value";
    Ok((moments(route.table(), gold, "cell", "t", y)?, replay))
}

fn slope(c: &[CrossPowerSums]) -> R<f64> {
    Ok(fixed_effects_slope(c, DAY_TYPES, Calendar::MonthDayType)
        .ok_or("no slope")?
        .beta)
}

/// Within-cell slope of an `f64` series on temperature, row by row.
fn slope_rows(days: &[usize], t: &[f64], y: &dyn Fn(usize) -> f64) -> f64 {
    let mut m = vec![(0.0, 0.0, 0.0); MONTHS * DAY_TYPES];
    for (i, &d) in days.iter().enumerate() {
        let e = &mut m[cell(d)];
        *e = (e.0 + t[i], e.1 + y(i), e.2 + 1.0);
    }
    let (mut xy, mut xx) = (0.0, 0.0);
    for (i, &d) in days.iter().enumerate() {
        let e = m[cell(d)];
        let dx = t[i] - e.0 / e.2;
        xy += dx * (y(i) - e.1 / e.2);
        xx += dx * dx;
    }
    xy / xx
}

fn main() -> R<()> {
    let a: Vec<String> = std::env::args().collect();
    let [_, bin, buses, lines] = &a[..] else {
        return Err("usage: mapping <daily.bin> <buses.csv> <lines.csv>".into());
    };
    let bytes = std::fs::read(bin)?;
    let v: Vec<Option<i32>> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| i32::from_le_bytes(*b))
        .map(|x| (x != i32::MIN).then_some(x))
        .collect();
    let lane = |i: usize| v[i * DAYS..(i + 1) * DAYS].to_vec();
    let mut raw = Raw {
        temp: lane(0),
        load: lane(1),
        ren: lane(2),
    };
    // Complete cases only: the load and the renewables fold must see the same
    // days, or their difference is not the residual's slope (M2, M4).
    for d in 0..DAYS {
        if raw.temp[d].is_none() || raw.load[d].is_none() || raw.ren[d].is_none() {
            (raw.temp[d], raw.load[d], raw.ren[d]) = (None, None, None);
        }
    }
    let mut failed = 0;
    let mut check = |id: &str, ok: bool, note: String| {
        println!("{} {id:3} {note}", if ok { "PASS" } else { "FAIL" });
        failed += u32::from(!ok);
    };

    // M1, C1, M2: the mapping.
    let src = sources(&raw);
    let (ta, tb) = (
        table(&src[0], "id", 0x2B07_0011)?,
        table(&src[1], "nr", 0x2B07_0012)?,
    );
    let ma = moments(&ta, A, "cell", "t", "load")?;
    let mb = moments(&tb, B, "zelle", "t", "load")?;
    let ra = moments(&ta, A, "cell", "t", "ren")?;
    let rb = moments(&tb, B, "zelle", "t", "ren")?;
    let n: u64 = ma.iter().map(|m| m.n).sum();
    check(
        "M1",
        ma == mb && ra == rb && n > 0,
        format!(
            "{} and {} rows in, {n} kept, two vocabularies, same sums",
            ta.len(),
            tb.len()
        ),
    );
    let swapped = B
        .replace("netzlast", "@")
        .replace("wind_pv", "netzlast")
        .replace('@', "wind_pv");
    check(
        "C1",
        moments(&tb, &swapped, "zelle", "t", "load")? != ma,
        "swapped mapping is noticed".into(),
    );
    let daily = Daily::new(&raw.temp, &[[raw.load.clone(), raw.ren.clone()]]);
    let q = Days {
        months: vec![11, 12, 1, 2],
        years: vec![2024, 2025],
    };
    let direct = (
        daily.moments(&q, 0, Measure::Load)?,
        daily.moments(&q, 0, Measure::Renewable)?,
    );
    check(
        "M2",
        direct == (ma.clone(), ra.clone()),
        "recipe fold = hand-bound fold".into(),
    );

    #[cfg(feature = "upstream")]
    {
        let ok = upstream(&src[0], A, "load")? == ma && upstream(&src[1], B, "ren")? == ra;
        check(
            "M3",
            ok,
            "Vector's VRL 0.39.0, one event per row, same sums".into(),
        );
        let ((il, r1), (ir, r2)) = (intercepted(&src[0], "load")?, intercepted(&src[0], "ren")?);
        check(
            "M9",
            il == ma && ir == ra && r1 + r2 == 0,
            format!(
                "Vector values into lanes, no text: same sums, replay appended {}",
                r1 + r2
            ),
        );
    }
    #[cfg(not(feature = "upstream"))]
    println!("SKIP M3, M9: need --features upstream");

    // M4: the refused arithmetic, done on moments.
    let refused = moments(
        &ta,
        &format!("{A}\n.res = .load - .ren"),
        "cell",
        "t",
        "load",
    )
    .err();
    let (bl, br) = (slope(&ma)?, slope(&ra)?);
    let want = daily
        .slope(&q, 0, Measure::Residual, Calendar::MonthDayType)?
        .ok_or("no slope")?
        .beta;
    let rel = ((bl - br) - want).abs() / want.abs();
    check(
        "M4",
        refused.is_some() && rel < 1e-12,
        format!(
            "residual {:.4} GW/°C from two folds, off by {rel:.1e}; VRL says {}",
            -(bl - br) * 0.1,
            refused.map(|e| e.to_string()).unwrap_or_default()
        ),
    );

    // M5: partition and merge.
    let year = |y: i32| {
        moments(
            &ta,
            &format!("{A}\nif .properties.year.value != {y} {{ abort }}"),
            "cell",
            "t",
            "load",
        )
    };
    let (y4, y5) = (year(2024)?, year(2025)?);
    let merged: Option<Cells> = y4
        .iter()
        .zip(&y5)
        .map(|(a, b)| a.checked_merge(*b))
        .collect();
    check(
        "M5",
        merged.as_ref() == Some(&ma) && y4 != ma,
        format!(
            "2024 {:.3}, 2025 {:.3}, both {:.3} GW/°C (load)",
            -slope(&y4)? * 0.1,
            -slope(&y5)? * 0.1,
            -bl * 0.1
        ),
    );

    // M6: absence.
    let gone = |d: usize| winter(d) && d.is_multiple_of(5);
    let holes = Raw {
        temp: (0..DAYS)
            .map(|d| raw.temp[d].filter(|_| !gone(d)))
            .collect(),
        load: raw.load.clone(),
        ren: raw.ren.clone(),
    };
    let mh = moments(
        &table(&sources(&holes)[0], "id", 0x2B07_0013)?,
        A,
        "cell",
        "t",
        "load",
    )?;
    let fold = |keep: &dyn Fn(usize) -> bool, zero: bool| {
        let mut c = vec![CrossPowerSums::default(); MONTHS * DAY_TYPES];
        for d in (0..DAYS).filter(|&d| winter(d) && (zero || keep(d))) {
            if let (Some(t), Some(l)) = (raw.temp[d], raw.load[d]) {
                add(
                    &mut c[cell(d)],
                    if keep(d) { t.into() } else { 0 },
                    l.into(),
                );
            }
        }
        c
    };
    let (deleted, zeroed) = (fold(&|d| !gone(d), false), fold(&|d| !gone(d), true));
    check(
        "M6",
        mh == deleted,
        format!(
            "{} of {n} days without a temperature are left out",
            n - mh.iter().map(|m| m.n).sum::<u64>()
        ),
    );
    check(
        "C6",
        mh != zeroed,
        format!(
            "reading them as 0 °C would turn {:.3} into {:.3} GW/°C",
            -slope(&mh)? * 0.1,
            -slope(&zeroed)? * 0.1
        ),
    );

    // M7: into the grid. Placement is a stated assumption, not a finding:
    // wind and solar sit at the buses north of 52.5°N, load at every bus, and
    // every bus shares the balancing.
    let net = perturbation_sim::ingest::from_pypsa_csv(
        &std::fs::read_to_string(buses)?,
        &std::fs::read_to_string(lines)?,
        Some("DE"),
    )?
    .largest_component();
    let (g, k) = (&net.grid, net.grid.n);
    let north: Vec<bool> = net.lat.iter().map(|&l| l > 52.5).collect();
    let nn = north.iter().filter(|&&x| x).count() as f64;
    let days: Vec<usize> = (0..DAYS)
        .filter(|&d| {
            winter(d) && raw.temp[d].is_some() && raw.load[d].is_some() && raw.ren[d].is_some()
        })
        .collect();
    let t: Vec<f64> = days
        .iter()
        .map(|&d| raw.temp[d].unwrap_or(0).into())
        .collect();
    let inject = |load: f64, ren: f64| -> Vec<f64> {
        let p: Vec<f64> = north
            .iter()
            .map(|&x| f64::from(u8::from(x)) * ren / nn - load / k as f64)
            .collect();
        let mean = p.iter().sum::<f64>() / k as f64;
        p.iter().map(|x| x - mean).collect()
    };
    let eig = symmetric_eigen(&g.laplacian(), k);
    let alive = vec![true; g.edges.len()];
    let flow = |p: &[f64]| dc_flows(g, &alive, &eig.pseudo_apply(p, 1e-9));
    let response = flow(&inject(bl, br));
    let by_day: Vec<Vec<f64>> = days
        .iter()
        .map(|&d| {
            flow(&inject(
                raw.load[d].unwrap_or(0).into(),
                raw.ren[d].unwrap_or(0).into(),
            ))
        })
        .collect();
    let top = response.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    let worst = |r: &[f64]| {
        (0..r.len())
            .map(|e| (slope_rows(&days, &t, &|i| by_day[i][e]) - r[e]).abs())
            .fold(0.0, f64::max)
            / top
    };
    let off = worst(&response);
    check(
        "M7",
        off < 1e-9,
        format!(
            "{k} buses, {} lines, {} daily flow solves; largest gap {off:.1e} of the peak response",
            g.edges.len(),
            days.len()
        ),
    );
    let mut other = g.clone();
    other
        .edges
        .iter_mut()
        .step_by(3)
        .for_each(|e| e.susceptance *= 2.0);
    let oe = symmetric_eigen(&other.laplacian(), k);
    let wrong = dc_flows(&other, &alive, &oe.pseudo_apply(&inject(bl, br), 1e-9));
    check(
        "C7",
        worst(&wrong) > 1e-3,
        format!("another grid is off by {:.1e}", worst(&wrong)),
    );

    // M8: the electrical address. Sum the bus response per HEEL tile twice.
    let keys = cascade_keys(g, &alive);
    let m48: Vec<u64> = keys.iter().map(|k| k.morton48()).collect();
    let mw: Vec<i32> = inject(-bl * 100.0, -br * 100.0)
        .iter()
        .map(|x| (x * 1000.0).round() as i32)
        .collect(); // kW per degree colder
    let live = full_mask(k);
    let planes = Planes {
        n_rows: k,
        masks: &[&live],
        lanes: &[LaneRef::U64(&m48), LaneRef::I32(&mw)],
    };
    let (mut ok, mut tiles) = (true, Vec::new());
    // One, two and four nibbles of HEEL: 16, 256 and 65,536 possible tiles.
    for bits in [4u32, 8, 16] {
        let down = 48 - bits;
        let mut prefixes: Vec<u64> = m48.iter().map(|x| x >> down).collect();
        prefixes.sort_unstable();
        prefixes.dedup();
        for &h in &prefixes {
            let scalar: i64 = m48
                .iter()
                .zip(&mw)
                .filter(|(x, _)| **x >> down == h)
                .map(|(_, &v)| i64::from(v))
                .sum();
            // The 48-bit key sits right-aligned in the lane, behind 16 zero bits.
            let f = Filter::and([
                Filter::plane(Mask(0)),
                Filter::prefix_u64(Col(0), h << down, 16 + bits),
            ]);
            let p = lower(&Query {
                filter: f,
                agg: Agg::SumI32(Col(1)),
            })
            .map_err(|e| format!("{e:?}"))?;
            let mut s = Scratch::for_program(&p, k).map_err(|e| format!("{e:?}"))?;
            let got = lance_graph_mask_risc::execute_into(
                &p,
                &planes,
                &lance_graph_mask_risc::Foreign::NONE,
                &mut s,
                Out::None,
            )
            .map_err(|e| format!("{e:?}"))?;
            ok &= got == Value::SumI64(scalar);
        }
        tiles.push(prefixes.len());
    }
    check(
        "M8",
        ok && tiles[0] > 1,
        format!("{k} buses in {tiles:?} tiles at 4, 8 and 16 key bits, prefix fold = scalar fold"),
    );

    // S1: every circular shift of the winter temperatures by at least a week.
    let res: Vec<f64> = days
        .iter()
        .map(|&d| f64::from(raw.load[d].unwrap_or(0) - raw.ren[d].unwrap_or(0)))
        .collect();
    for (name, y) in [
        ("residual", &res),
        (
            "load",
            &days
                .iter()
                .map(|&d| f64::from(raw.load[d].unwrap_or(0)))
                .collect(),
        ),
        (
            "wind+solar",
            &days
                .iter()
                .map(|&d| f64::from(raw.ren[d].unwrap_or(0)))
                .collect(),
        ),
    ] {
        let real = slope_rows(&days, &t, &|i| y[i]).abs();
        let m = days.len();
        let (mut hit, mut total, mut max) = (0, 0, 0.0f64);
        for s in 7..=m - 7 {
            let shifted: Vec<f64> = (0..m).map(|i| t[(i + s) % m]).collect();
            let b = slope_rows(&days, &shifted, &|i| y[i]).abs();
            hit += u32::from(b >= real);
            total += 1;
            max = max.max(b);
        }
        let p = f64::from(hit + 1) / f64::from(total + 1);
        check(
            "S1",
            p < 0.05,
            format!(
                "{name}: |slope| {:.3}, largest of {total} shifts {:.3} GW/°C, p = {p:.4}",
                real * 0.1,
                max * 0.1
            ),
        );
    }
    if failed > 0 {
        return Err(format!("{failed} bars failed").into());
    }
    Ok(())
}
