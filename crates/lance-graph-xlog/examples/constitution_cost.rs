//! D-VCOMP-1, time: the three representations of
//! `tests/constitution/mod.rs` over 256 members, 8 stations, 32^8 walks.
//!
//! `cargo run --release -p lance-graph-xlog --example constitution_cost`
//!
//! Cold figures are reported, not gates.

#[path = "../tests/constitution/mod.rs"]
mod constitution;

use std::hint::black_box;
use std::time::Instant;

use constitution::*;
use lance_graph_contract::lane_law::{LawOp, LawProgram};
use lance_graph_mask_risc::LaneRef;
use lance_graph_xlog::cube::{Cube, Restrict, SetExpr};

const ALL: u64 = 1 << 40;

fn time(what: &str, reps: usize, mut f: impl FnMut() -> u64) {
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
}

fn main() {
    let w = world();
    let m = Members::new(256, |i| ((i / 32) as u32, (i % 32) as u32));
    let hi = LawProgram::identity(0).then(LawOp::add(1)).unwrap();
    let lo = LawProgram::identity(0);
    let law = Step::Laws { hi, lo };

    let rows = explicit(&m, 8, 1, &law);
    let t = table(256);
    let first: Vec<u32> = (0..32).collect();
    let body = chain(8);
    let load = || {
        let mut c = Cube::new(&t, &t.seal(), 0, &[&rows]).unwrap();
        let s = c.add_set(&t, &first).unwrap();
        (c, s)
    };
    let ask = |c: &Cube, set| {
        let r = [Restrict {
            var: 0,
            set: SetExpr::Set(set),
        }];
        let n = c.body_answer_restricted(&t, &body, 8, &r).unwrap().count;
        assert_eq!(n, ALL);
        n
    };
    let reps = 2001;
    time("A load 7,168 pairs", reps, || load().0.stats().programs);
    let mut fresh: Vec<_> = (0..reps).map(|_| load()).collect();
    time("A first question (builds the pair plane)", reps, || {
        let (c, s) = fresh.pop().unwrap();
        ask(&c, s)
    });
    let (c, s) = load();
    ask(&c, s);
    time("A next question", reps, || ask(&c, s));
    // One member per layer: the walk is seven single bits, so what is left is
    // the planner and its 4^8 states.
    let thin: Vec<(u32, u32)> = (1..8).map(|l| (32 * (l - 1), 32 * l)).collect();
    let mut one = Cube::new(&t, &t.seal(), 0, &[&thin]).unwrap();
    let head = one.add_set(&t, &[0]).unwrap();
    time("A next question, 7 pairs instead of 7,168", reps, || {
        let r = [Restrict {
            var: 0,
            set: SetExpr::Set(head),
        }];
        let n = one.body_answer_restricted(&t, &body, 8, &r).unwrap().count;
        assert_eq!(n, 1);
        n
    });

    let coarse = Coarse::new(8, &(1..8).map(|g| (g - 1, g)).collect::<Vec<_>>());
    let source = coarse.lanes();
    let cb = coarse.bind(&w, &source);
    let b = bind(&w, &m).unwrap();
    let mut fold = Fold::new(8, 8, 1, 256);
    time("B question (7 coarse edges, checked borrow)", reps, || {
        let lent = lend(&w, &b, &m).unwrap();
        let mut l: [&[u32]; 2] = [&[]; 2];
        let mut live: &[u64] = &[];
        for item in cb
            .borrow_all_present_bound(&w.store, coarse.table.frames(), &source)
            .unwrap()
        {
            let (f, LaneRef::U32(lane), p) = item.unwrap() else {
                unreachable!("relation lanes are u32")
            };
            (l[usize::from(f)], live) = (lane, p);
        }
        let step = Step::Edges {
            src: l[0],
            dst: l[1],
            live,
        };
        let n = fold.walk(&lent, &step, Some(0));
        assert_eq!(n, ALL);
        n
    });

    let mut b = bind(&w, &m).unwrap();
    let ids = [
        b.bind_law(LAYER, hi).unwrap(),
        b.bind_law(TRACK, lo).unwrap(),
    ];
    time("C bind and size the fold", reps, || {
        let mut b = bind(&w, &m).unwrap();
        b.bind_law(LAYER, hi).unwrap();
        b.bind_law(TRACK, lo).unwrap();
        Fold::new(8, 8, 1, 256).working_bytes() as u64
    });
    time("C question (law lanes, checked borrow)", reps, || {
        let lent = lend(&w, &b, &m).unwrap();
        let step = laws(&w, &b, &m, ids).unwrap();
        let n = fold.walk(&lent, &step, Some(0));
        assert_eq!(n, ALL);
        n
    });
}
