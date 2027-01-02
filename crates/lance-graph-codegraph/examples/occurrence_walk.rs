//! Every symbol's depth-bounded dependents over the row lanes, as text for an
//! external oracle, or the cost of one walk.
//!
//! ```text
//! cargo run --release --example occurrence_walk -- <store> dump  <PRED,..> <depth>
//! cargo run --release --example occurrence_walk -- <store> paths <PRED,..>   (stdin: from TAB to)
//! cargo run --release --example occurrence_walk -- <store> time  <PRED,..> <depth>
//! ```
//!
//! `dump` prints `symbol TAB dependent@step,..` with the seed's own members
//! (`CONTAINS`, `METHOD`, any depth) as further seeds, the way Graphify's
//! `affected` asks it. Timings are of this machine and are not gates.

use std::io::{BufRead, Write};
use std::path::Path;
use std::time::Instant;

use lance_graph_codegraph::occurrences::{bits, Dir};
use lance_graph_codegraph::Codegraph;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let t = Instant::now();
    let store = Codegraph::open(Path::new(&args[0])).expect("store");
    let open = t.elapsed();
    let t = Instant::now();
    let g = store.occurrences();
    let order = t.elapsed();
    let preds: Vec<&str> = args[2].split(',').collect();
    let t = Instant::now();
    let over = g.bind(&preds, Dir::Backward, |_| true);
    let bind = t.elapsed();
    let members = g.bind(&["CONTAINS", "METHOD"], Dir::Forward, |_| true);
    let (mut inner, mut sp) = (g.space(), g.space());
    let mut nodes: Vec<u32> = (0..g.lanes().len())
        .filter(|&r| g.predicate(r) == "LABEL")
        .map(|r| g.lanes().subject[r])
        .collect();
    nodes.sort_unstable();
    nodes.dedup();
    let depth = || args[3].parse::<u16>().expect("depth");
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    match args[1].as_str() {
        "dump" => {
            for &s in &nodes {
                g.walk(&g.seed(&[s]), &members, u16::MAX, &mut inner)
                    .expect("members");
                g.walk(inner.reached(), &over, depth(), &mut sp)
                    .expect("walk");
                let hits: Vec<String> = bits(sp.reached())
                    .filter(|&i| sp.hop()[i] != 0)
                    .map(|i| format!("{}@{}", g.name(i as u32), sp.hop()[i]))
                    .collect();
                writeln!(out, "{}\t{}", g.name(s), hits.join(",")).expect("write");
            }
        }
        "paths" => {
            let over = g.bind(&preds, Dir::Forward, |_| true);
            for line in std::io::stdin().lock().lines() {
                let line = line.expect("line");
                let (a, b) = line.split_once('\t').expect("from TAB to");
                let id = |s| g.id(s).expect("symbol");
                let (from, to) = (id(a), id(b));
                match g.path(from, to, &over, &mut sp).expect("path") {
                    None => writeln!(out, "{line}\t-"),
                    Some(p) => {
                        // Each step starts where the last one ended, on an admitted row.
                        let mut at = from;
                        for &r in &p {
                            assert_eq!(g.lanes().subject[r as usize], at);
                            assert!(preds.contains(&g.predicate(r as usize)));
                            at = g.lanes().object[r as usize];
                        }
                        assert_eq!(at, to);
                        writeln!(out, "{line}\t{}", p.len())
                    }
                }
                .expect("write");
            }
        }
        _ => {
            let mut planes: Vec<&str> = (0..g.lanes().len()).map(|r| g.predicate(r)).collect();
            planes.sort_unstable();
            planes.dedup();
            let planes = planes.len();
            let t = Instant::now();
            let extracted = g.bind(&preds, Dir::Backward, |g| g.ends_with("EXTRACTED"));
            let graded = t.elapsed();
            assert!(extracted.len() <= over.len());
            let sample: Vec<u32> = nodes
                .iter()
                .copied()
                .step_by(nodes.len() / 200 + 1)
                .collect();
            let mut ns: Vec<(u128, u16, u64)> = sample
                .iter()
                .map(|&s| {
                    let seed = g.seed(&[s]);
                    let t = Instant::now();
                    let st = g.walk(&seed, &over, depth(), &mut sp).expect("walk");
                    (t.elapsed().as_nanos(), st.steps, st.reached)
                })
                .collect();
            ns.sort_unstable();
            let q = |p: usize| ns[(ns.len() - 1) * p / 100].0 as f64 / 1e3;
            writeln!(
                out,
                "rows {} admitted {} symbols {} | open {:.0} us | order {:.0} us | bind {:.1} us, extracted only {:.1} us | walk depth {} us p50 {:.1} p95 {:.1} p99 {:.1} max {:.1} | lanes {} KiB, order {} KiB, binding {} KiB, space {} KiB",
                g.lanes().len(),
                over.len(),
                nodes.len(),
                open.as_secs_f64() * 1e6,
                order.as_secs_f64() * 1e6,
                bind.as_secs_f64() * 1e6,
                graded.as_secs_f64() * 1e6,
                args[3],
                q(50),
                q(95),
                q(99),
                q(100),
                g.lanes().len() * 8 / 1024,
                // Spans both ways, the backward list, a plane per predicate. A store
                // not grouped by subject holds a forward list as well.
                (g.lanes().len() * 4 + sp.hop().len() * 16 + planes * g.row_words() * 8) / 1024,
                g.row_words() * 8 / 1024,
                (g.row_words() * 8 + g.symbol_words() * 24 + sp.hop().len() * 6) / 1024,
            )
            .expect("write");
        }
    }
}
