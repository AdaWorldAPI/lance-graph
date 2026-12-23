//! Reads the sources, runs the workflow, writes `out.json` and `daily.bin`.
//!
//! `run <energy-charts-dir> <ghcn-dir> <out-dir>`

use residual_load_lab::calendar::{berlin_day, ordinal, ymd, DAYS};
use residual_load_lab::engine::{find_node, hop, Daily, Days, Measure, Observations};
use residual_load_lab::graph::{Graph, PREDS, TYPES};
use residual_load_lab::stats::Calendar;
use serde_json::{json, Value};
use std::collections::BTreeMap;

/// Zone file prefix and the name the flow endpoint uses.
const ZONES: [(&str, &str); 11] = [
    ("de", "Germany"),
    ("at", "Austria"),
    ("be", "Belgium"),
    ("ch", "Switzerland"),
    ("cz", "Czech Republic"),
    ("dk", "Denmark"),
    ("fr", "France"),
    ("nl", "Netherlands"),
    ("no", "Norway"),
    ("pl", "Poland"),
    ("se", "Sweden"),
];
/// Reported by the source as series but derived from the others.
const DERIVED: [&str; 4] = [
    "Residual load",
    "Renewable share of load",
    "Renewable share of generation",
    "Cross border electricity trading",
];

type R<T> = Result<T, Box<dyn std::error::Error>>;

fn read(path: &std::path::Path) -> R<Value> {
    Ok(serde_json::from_slice(&std::fs::read(path)?)?)
}

fn main() -> R<()> {
    let a: Vec<String> = std::env::args().collect();
    let [_, grid, ghcn, out] = &a[..] else {
        return Err("usage: run <grid-dir> <ghcn-dir> <out-dir>".into());
    };

    // Semantic layer: zones, their series, and who is wired to whom.
    let mut g = Graph::default();
    let zone_node: Vec<u32> = ZONES.iter().map(|z| g.node(0, z.1)).collect();
    let mut obs = Observations::default();
    let mut series: BTreeMap<(usize, String), u32> = BTreeMap::new();
    let mut files: Vec<_> = std::fs::read_dir(grid)?
        .map(|e| e.map(|e| e.path()))
        .collect::<Result<_, _>>()?;
    files.sort();
    for path in &files {
        let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
        let Some(z) = ZONES
            .iter()
            .position(|z| stem.starts_with(&format!("{}_", z.0)))
        else {
            continue;
        };
        let doc = read(path)?;
        let days: Vec<Option<u32>> = doc["unix_seconds"]
            .as_array()
            .ok_or("no timestamps")?
            .iter()
            .map(|t| t.as_i64().and_then(berlin_day))
            .collect();
        for s in doc["production_types"].as_array().ok_or("no series")? {
            let name = s["name"].as_str().ok_or("unnamed series")?;
            if DERIVED.contains(&name) {
                continue;
            }
            let id = *series.entry((z, name.to_string())).or_insert_with(|| {
                let n = g.node(1, &format!("{} / {name}", ZONES[z].1));
                g.edge(zone_node[z], 0, n);
                n - zone_node.len() as u32
            });
            for (d, v) in days.iter().zip(s["data"].as_array().ok_or("no data")?) {
                if let (Some(d), Some(v)) = (d, v.as_f64()) {
                    obs.push(id, *d, (v * 10.0).round() as i32); // 0.1 MW
                }
            }
        }
    }
    let flows = read(&std::path::Path::new(grid).join("cbpf.json"))?;
    for c in flows["countries"].as_array().ok_or("no flows")? {
        if let Some(n) = ZONES.iter().position(|z| Some(z.1) == c["name"].as_str()) {
            g.edge(zone_node[0], 1, zone_node[n]);
        }
    }

    // Stations: long form (element, day), with quality-flagged rows masked out.
    let mut wx = Observations::default();
    let (mut ids, mut station, mut good) = (BTreeMap::new(), Vec::new(), Vec::new());
    for y in [2024, 2025] {
        for line in std::fs::read_to_string(format!("{ghcn}/gm_{y}.csv"))?.lines() {
            let f: Vec<&str> = line.split(',').collect();
            let el = match f[2] {
                "TMAX" => 0,
                "TMIN" => 1,
                _ => continue,
            };
            let ymd: i64 = f[1].parse()?;
            let Some(d) = ordinal(ymd / 10_000, ymd / 100 % 100, ymd % 100) else {
                continue;
            };
            let next = ids.len() as u32;
            station.push(*ids.entry(f[0].to_string()).or_insert(next));
            good.push(f[5].is_empty());
            wx.push(el, d, f[3].parse()?); // 0.1 °C
        }
    }

    // Fixed panel: stations with BOTH extremes on at least 99 % of days.
    let mut seen = vec![[false; 2]; ids.len() * DAYS];
    for (i, &s) in station.iter().enumerate().filter(|&(i, _)| good[i]) {
        seen[s as usize * DAYS + wx.day[i] as usize][wx.series[i] as usize] = true;
    }
    let paired: Vec<usize> = seen
        .chunks(DAYS)
        .map(|days| days.iter().filter(|d| d[0] && d[1]).count())
        .collect();
    let panel = |s: u32| paired[s as usize] * 100 >= DAYS * 99;
    let mut keep = vec![0u64; station.len().div_ceil(64)];
    for (i, (&s, &ok)) in station.iter().zip(&good).enumerate() {
        keep[i / 64] |= u64::from(ok && panel(s)) << (i % 64);
    }
    let extremes = wx.daily_mean(2, Some(&keep))?;
    let temp: Vec<Option<i32>> = (0..DAYS)
        .map(|d| Some(((extremes[d]? + extremes[DAYS + d]?) * 5.0).round() as i32))
        .collect();
    let means = obs.daily_mean(series.len(), None)?;

    let pick = |z: usize, name: &str| {
        series
            .get(&(z, name.to_string()))
            .map(|&s| s as usize * DAYS)
    };
    let zones: Vec<[Vec<Option<i32>>; 2]> = (0..ZONES.len())
        .map(|z| {
            let load = pick(z, "Load");
            // Every zone reports onshore wind throughout. Offshore and solar are
            // listed only from the quarter the source starts reporting them
            // (Norway, Sweden): zero before the first reported day, and a gap
            // after it leaves the day unknown.
            let onshore = pick(z, "Wind onshore");
            let rest = [pick(z, "Wind offshore"), pick(z, "Solar")];
            let first = rest.map(|s| {
                s.and_then(|s| (0..DAYS).find(|&d| means[s + d].is_some()))
                    .unwrap_or(DAYS)
            });
            let mw = |x: f64| (x / 10.0).round() as i32;
            [
                (0..DAYS).map(|d| means[load? + d].map(mw)).collect(),
                (0..DAYS)
                    .map(|d| {
                        let more = rest.iter().zip(&first).try_fold(0.0, |sum, (s, &first)| {
                            let Some(s) = s else { return Some(sum) };
                            means[s + d].or((d < first).then_some(0.0)).map(|v| sum + v)
                        });
                        Some(mw(means[onshore? + d]? + more?))
                    })
                    .collect(),
            ]
        })
        .collect();
    let daily = Daily::new(&temp, &zones);

    // The questions.
    let de = find_node(&g, TYPES[0], "Germany")?;
    let gen = hop(&g, de, 0)?;
    let nb = hop(&g, de, 1)?;
    let winter = Days {
        months: vec![11, 12, 1, 2],
        years: vec![2024, 2025],
    };
    let mut slopes = Vec::new();
    for cal in [Calendar::MonthDayType, Calendar::DayType] {
        for m in [Measure::Load, Measure::Renewable, Measure::Residual] {
            let s = daily.slope(&winter, 0, m, cal)?.ok_or("no slope")?;
            // MW per 0.01 °C to GW per °C is a factor 0.1; a DROP flips the sign.
            slopes.push(
                json!({"calendar": format!("{cal:?}"), "measure": format!("{m:?}"),
                "gw_per_degree_colder": -s.beta * 0.1, "se": s.se * 0.1,
                "se_month": s.se_month * 0.1, "n": s.n, "groups": s.cells, "months": s.months}),
            );
        }
    }
    let mut over = Vec::new();
    for &n in &nb {
        let (hit, k) = daily.overlap(&winter, 0, n, 25)?;
        let days = daily.rows(&winter, n)?.len();
        over.push(json!({"zone": g.name(n), "shared": hit, "of": k, "days": days}));
    }

    let table: Vec<Value> = (0..DAYS)
        .map(|d| {
            let (y, m, dd) = ymd(d);
            json!([
                format!("{y}-{m:02}-{dd:02}"),
                temp[d],
                zones[0][0][d],
                zones[0][1][d]
            ])
        })
        .collect();
    let doc = json!({
        "rows": {"grid": obs.value.len(), "weather": wx.value.len(), "stations": (0..ids.len() as u32).filter(|&s| panel(s)).count(), "stations_seen": ids.len()},
        "graph": {"nodes": g.ntype.len(), "edges": g.src.len(), "preds": PREDS,
            "generates": gen.iter().map(|&n| g.name(n)).collect::<Vec<_>>(),
            "interconnectors": nb.iter().map(|&n| g.name(n)).collect::<Vec<_>>()},
        "slopes": slopes, "overlap": over, "daily": table,
        "program": format!("{:#?}", Daily::slope_program(&winter, 0, Measure::Residual)?),
    });
    std::fs::create_dir_all(out)?;
    std::fs::write(format!("{out}/out.json"), serde_json::to_vec(&doc)?)?;

    // daily.bin: temperature, then load and wind+solar per zone; i32::MIN = NULL.
    let mut bin = Vec::new();
    let mut put = |v: &[Option<i32>]| {
        v.iter()
            .for_each(|x| bin.extend(x.unwrap_or(i32::MIN).to_le_bytes()))
    };
    put(&temp);
    zones.iter().flatten().for_each(|v| put(v));
    std::fs::write(format!("{out}/daily.bin"), bin)?;
    let mut brief = doc;
    brief["daily"] = json!(null);
    println!("{}", serde_json::to_string_pretty(&brief)?);
    Ok(())
}
