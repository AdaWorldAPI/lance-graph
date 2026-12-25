//! D-CAUSE-0 and D-CAUSE-1, time: observations of 2^32 derivations from 128 causes, and how
//! the fold scales with the number of causes.
//!
//! `cargo run --release -p lance-graph-xlog --example causal_cost`
//!
//! Cold figures are reported, not gates.

#[path = "../tests/causes/mod.rs"]
mod causes;
#[path = "../tests/constitution/mod.rs"]
mod constitution;
#[path = "../tests/edges/mod.rs"]
mod edges;

use std::hint::black_box;
use std::time::Instant;

use causes::*;
use lance_graph_contract::epistemic_state5::Certification3;

fn time(what: &str, reps: usize, mut f: impl FnMut() -> u64) -> f64 {
    let mut ns: Vec<u128> = (0..reps)
        .map(|_| {
            let t = Instant::now();
            black_box(f());
            t.elapsed().as_nanos()
        })
        .collect();
    ns.sort_unstable();
    let at = |p: usize| ns[(reps - 1) * p / 100] as f64 / 1000.0;
    println!(
        "{what:46} p10 {:9.3}  p50 {:9.3}  p90 {:9.3} us",
        at(10),
        at(50),
        at(90)
    );
    at(50)
}

fn main() {
    const D: usize = 32;
    let mut t = Causes::new(law(D, plain));
    let make = || {
        world(vec![
            method(1, Ask::Count, 0, D),
            method(2, Ask::Count, 10, 14),
        ])
    };
    let w = make();
    time("register two methods (cold)", 501, || {
        u64::from(make().route.position)
    });
    let r = w.method(1);
    time("prepare the count (cold)", 501, || {
        w.plan(&t.frames, &r).unwrap().plan_id()
    });
    let whole = w.plan(&t.frames, &r).unwrap();
    let part = w.plan(&t.frames, &w.method(2)).unwrap();
    let ask = |t: &Causes, p| constitution::call::answer(&w.run(&t.lent(&w), p).unwrap()) as u64;
    time("method: count, 32 diamonds", 2001, || ask(&t, &whole));
    time("method: count, 4 demanded diamonds", 2001, || {
        ask(&t, &part)
    });

    let mut fold = Rebuild::new(D, t.len());
    time("intervene, bind, read, six observations", 2001, || {
        let on = t.is_present(40);
        t.set_present(40, !on);
        let source = t.lent(&w);
        let b = w.bind(&source, &all_fields()).unwrap();
        fold.read(&w, &b, &source, &t.frames).unwrap();
        // The whole observation, so that no unused part is optimized away.
        black_box(fold.observe()).count
    });

    println!("scaling: the method, one fold per edge over the whole table");
    for d in [8usize, 16, 32] {
        let t = Causes::new(law(d, plain));
        let w = world(vec![method(1, Ask::Count, 0, d)]);
        let p = w.plan(&t.frames, &w.method(1)).unwrap();
        time(&format!("method: count, {d} diamonds"), 1001, || {
            constitution::call::answer(&w.run(&t.lent(&w), &p).unwrap()) as u64
        });
    }

    println!("the same chain as CausalEdge64 edges; matches per edge: 6 (any state), 1 (Causes)");
    for d in [8usize, 16, 32] {
        let w = edges::world();
        let t = edges::Edges::new((0..4 * d as u32).map(|s| (s % 64, edges::cause(s))));
        let causes_alone = edges::Admit {
            certified: &[Certification3::Causes],
            ..edges::GIVENS
        };
        for (what, admit) in [("any state", edges::GIVENS), ("Causes", causes_alone)] {
            let mut leaves = edges::Leaves::new(d, t.edge.len(), admit);
            time(&format!("edges: {what}, {d} diamonds"), 2001, || {
                black_box(leaves.read(&w, &t)).count
            });
        }
    }

    // A count overflows past 63 diamonds; existence and origins do not.
    println!("scaling: every leaf read, then existence and origins");
    for d in [32usize, 1024, 8 * 1024] {
        let t = Causes::new(law(d, plain));
        let source = t.lent(&w);
        let b = w.bind(&source, &all_fields()).unwrap();
        let mut fold = Rebuild::new(d, t.len());
        let us = time(
            &format!("{} causes, {} KiB", t.len(), t.resident_bytes() / 1024),
            501,
            || {
                fold.read(&w, &b, &source, &t.frames).unwrap();
                chain(&fold.origins).any
            },
        );
        println!("    {:.2} ns per cause", us * 1000.0 / t.len() as f64);
    }
}
