//! Bronze is the public ERA5 archive, silver is one table of typed lanes per
//! month, and gold is a recipe: six sums `n, Σx, Σy, Σx², Σy², Σxy` per group.
//! Gold merges by adding, so any span of years is a sum of months.

use lance_graph_contract::pg_row::{AbsentAs, LaneEncoding as E, PgType};
use lance_graph_intake::{ColumnConfig, Datum, ShapeConfig, SourceProfile, Table};
use lance_graph_mask_risc::{CrossPowerSums, Out};
use lance_graph_vrl::{Recipe, Witness};
use std::sync::Arc;

pub type R<T> = Result<T, Box<dyn std::error::Error>>;
/// One set of sums per group, indexed by `cell * 4 + (hour / 6)`.
pub type Gold = Vec<CrossPowerSums>;
pub type Row<'a> = Vec<Option<Datum<'a>>>;

/// Silver columns: 0.01 °C, cm/s, half pascals from 1013.25 hPa, 1e-4 cloud cover.
pub const NAMES: [&str; 9] = [
    "id", "site", "t2m", "wind", "u10", "v10", "msl", "cloud", "bad",
];
/// The value pairs folded into gold, as recipe outputs.
pub const PAIRS: [(&str, &str); 4] = [("t", "p"), ("t", "ws"), ("t", "c"), ("u", "v")];
/// Column index in [`NAMES`] of a recipe output.
pub fn column(output: &str) -> usize {
    match output {
        "t" => 2,
        "ws" => 3,
        "u" => 4,
        "v" => 5,
        "p" => 6,
        "c" => 7,
        _ => panic!("no such output: {output}"),
    }
}
/// The mapping without its quality rule, kept as the control.
pub const UNGUARDED: &str = "\
.g = .properties.site.value
.t = .properties.t2m.value
.ws = .properties.wind.value
.u = .properties.u10.value
.v = .properties.v10.value
.p = .properties.msl.value
.c = .properties.cloud.value";
/// The gold recipe: the mapping plus the rule that a flagged row is refused.
pub fn recipe() -> String {
    format!("{UNGUARDED}\nif .properties.bad.value != 0 {{ abort }}")
}

/// `(year, month 0..12)` of a day counted from 1959-01-01.
pub fn year_month(mut day: usize) -> (usize, usize) {
    let mut y = 1959;
    loop {
        let leap = usize::from(y % 4 == 0 && (y % 100 != 0 || y % 400 == 0));
        for (m, n) in [31, 28 + leap, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
            .into_iter()
            .enumerate()
        {
            if day < n {
                return (y, m);
            }
            day -= n;
        }
        y += 1;
    }
}

/// The group key texts, `g0000` upwards.
pub fn sites(groups: usize) -> Vec<String> {
    (0..groups).map(|g| format!("g{g:04}")).collect()
}

/// A silver row. `v` is `t2m, u10, v10, msl, cloud`; `i16::MIN` is absent.
pub fn silver(id: i64, site: &str, v: [i16; 5]) -> Row<'_> {
    let int = |x: i16| (x != i16::MIN).then_some(Datum::Int(x.into()));
    let speed = int(v[1]).and(int(v[2])).map(|_| {
        let s = f64::from(v[1]).hypot(f64::from(v[2]));
        Datum::Int((s + 0.5).floor() as i64)
    });
    vec![
        Some(Datum::Int(id)),
        Some(Datum::Text(site)),
        int(v[0]),
        speed,
        int(v[1]),
        int(v[2]),
        int(v[3]),
        int(v[4]),
        Some(Datum::Int(0)),
    ]
}

/// A flagged duplicate carrying absurd values.
pub fn junk(id: i64, site: &str) -> Row<'_> {
    let x = Some(Datum::Int(29_999));
    let (id, site) = (Some(Datum::Int(id)), Some(Datum::Text(site)));
    vec![id, site, x, x, x, x, x, x, Some(Datum::Int(1))]
}

/// The source profile of the silver table.
pub fn profile() -> R<Arc<SourceProfile>> {
    let mut cfg = ShapeConfig {
        key: Some("id".into()),
        ..ShapeConfig::default()
    };
    for n in NAMES {
        let (ty, enc) = if n == "site" {
            (PgType::Text, E::TextCode)
        } else {
            (PgType::Int4, E::Signed)
        };
        let col = ColumnConfig {
            ty: Some(ty),
            encoding: Some(enc),
            absent: Some(AbsentAs::Null),
        };
        cfg.columns.insert(n.into(), col);
    }
    let iris: Vec<String> = NAMES.iter().map(|n| format!("era5:{n}")).collect();
    let fields: Vec<_> = NAMES
        .iter()
        .copied()
        .zip(iris.iter().map(String::as_str))
        .collect();
    SourceProfile::new(0x2B07_0031, &fields, cfg).map_err(|e| format!("{e:?}").into())
}

/// Typed append, no text round trip.
pub fn table(p: &Arc<SourceProfile>, rows: &[Row]) -> R<Table> {
    let mut t = Table::from_rows_in("era5", p, &NAMES, &[]).map_err(|e| format!("{e:?}"))?;
    for part in rows.chunks(32_768) {
        t.append_values(part).map_err(|e| format!("{e:?}"))?;
    }
    Ok(t)
}

pub fn compile(src: &str, t: &Table) -> R<Recipe> {
    let w = t.witness();
    let class = lance_graph_dt64::view_class(w.binding.class());
    Recipe::compile(src, w.view, class).map_err(|e| format!("{e:?}").into())
}

/// Gold of one pair: the recipe's fold over the kept rows.
pub fn gold(t: &Table, r: &Recipe, (x, y): (&str, &str), groups: usize) -> R<Gold> {
    let e = |e: lance_graph_vrl::Refusal| format!("{e:?}");
    let w = t.witness();
    let w = Witness {
        binding: w.binding,
        store: w.store,
        view: w.view,
        frames: w.frames,
        source: w.source,
    };
    let p = r
        .prepare_moments(r.n_rows(&w).map_err(e)?, "g", x, y)
        .map_err(e)?;
    let mut by = vec![CrossPowerSums::default(); groups + 1];
    let mut scratch = p.scratch().map_err(e)?;
    r.run_into(&p, &w, &mut scratch, Out::CrossPowerSums(&mut by))
        .map_err(e)?;
    let mut out = vec![CrossPowerSums::default(); groups];
    for (code, m) in by.into_iter().enumerate().filter(|(_, m)| m.n > 0) {
        let key = t
            .code_key("site", code as u32)
            .ok_or("a code without text")?;
        out[key[1..].parse::<usize>()?] = m;
    }
    Ok(out)
}

/// Add `b` into `a`.
pub fn merge(a: &mut Gold, b: &Gold) -> R<()> {
    for (a, b) in a.iter_mut().zip(b) {
        *a = a.checked_merge(*b).ok_or("overflow")?;
    }
    Ok(())
}

fn add(m: &mut CrossPowerSums, x: i64, y: i64) {
    m.n += 1;
    m.sum_x += x;
    m.sum_y += y;
    m.sum_x_sq += (x * x) as u128;
    m.sum_y_sq += (y * y) as u128;
    m.sum_xy += i128::from(x * y);
}

/// The oracle: the same sums by a plain loop over the source rows.
pub fn plain(rows: &[Row], (x, y): (&str, &str), groups: usize) -> R<Gold> {
    let (x, y) = (column(x), column(y));
    let mut out = vec![CrossPowerSums::default(); groups];
    for r in rows {
        if let (
            Some(Datum::Text(g)),
            Some(Datum::Int(x)),
            Some(Datum::Int(y)),
            Some(Datum::Int(0)),
        ) = (r[1], r[x], r[y], r[8])
        {
            add(&mut out[g[1..].parse::<usize>()?], x, y);
        }
    }
    Ok(out)
}

/// Vector's own VRL, one event at a time, on the same recipe text.
#[cfg(feature = "upstream")]
pub fn upstream(rows: &[Row], (x, y): (&str, &str), groups: usize) -> R<Gold> {
    use std::collections::BTreeMap as M;
    use vrl::compiler::{
        compile_with_external,
        runtime::{Runtime, Terminate},
        state::ExternalEnv,
        CompileConfig, TargetValue, TimeZone,
    };
    use vrl::value::{kind::Collection, Kind, ObjectMap, Secrets, Value as V};
    let object = |m: M<_, _>| Kind::object(Collection::from(m));
    let kinds: M<_, _> = NAMES
        .iter()
        .map(|n| {
            let k = if *n == "site" {
                Kind::bytes()
            } else {
                Kind::integer()
            };
            ((*n).into(), object(M::from([("value".into(), k)])))
        })
        .collect();
    let env = ExternalEnv::new_with_kind(
        object(M::from([("properties".into(), object(kinds))])),
        Kind::object(Collection::empty()),
    );
    let config = CompileConfig::default();
    let program = compile_with_external(&recipe(), &vrl::stdlib::all(), &env, config)
        .map_err(|d| format!("{:?}", d.iter().map(|x| x.code).collect::<Vec<_>>()))?
        .program;
    let mut out = vec![CrossPowerSums::default(); groups];
    let mut rt = Runtime::default();
    for r in rows {
        let props: ObjectMap = NAMES
            .iter()
            .zip(r)
            .map(|(n, c)| {
                let mut v = ObjectMap::new();
                match c {
                    Some(Datum::Int(i)) => v.insert("value".into(), V::Integer(*i)),
                    Some(Datum::Text(s)) => v.insert("value".into(), V::from(*s)),
                    _ => None,
                };
                ((*n).into(), V::Object(v))
            })
            .collect();
        let mut t = TargetValue {
            value: V::Object(ObjectMap::from([("properties".into(), V::Object(props))])),
            metadata: V::Object(ObjectMap::new()),
            secrets: Secrets::new(),
        };
        rt.clear();
        match rt.resolve(&mut t, &program, &TimeZone::default()) {
            Err(Terminate::Abort(_)) => continue,
            Err(e) => return Err(format!("{e:?}").into()),
            Ok(_) => {}
        }
        let V::Object(o) = &t.value else {
            return Err("the event is not an object".into());
        };
        let int = |k: &str| match o.get(k) {
            Some(V::Integer(i)) => Some(*i),
            _ => None,
        };
        if let (Some(x), Some(y), Some(g)) = (int(x), int(y), o.get("g")) {
            add(&mut out[g.to_string_lossy()[1..].parse::<usize>()?], x, y);
        }
    }
    Ok(out)
}
