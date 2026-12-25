//! D-FRONTIER-0 item 6: a scratch witness, TEST ONLY.
//!
//! One relation `E` holds arriving bindings. The question "does `a` reach
//! `y` through a mediator" is the self-join `E(a, m) ⋈ E(m, y)` on `m`,
//! composed once as views and answered only by cube terminals:
//!
//! - progress: the first admissible binding `a→m1` is a one-sided partial
//!   (`column_counts` of the bound left side is non-zero at `m1`) while the
//!   join support is still empty;
//! - closure: the first complete witness `m1→y` sets one support bit;
//! - multiplicity: a second, distinct mediator `m2` sets a second bit, so the
//!   witness count is the support popcount, 2.
//!
//! Each arrival is first evaluated counterfactually, by [`Cube::stage`] and
//! [`Cube::stage_closure`], and the cube is shown unchanged by that
//! evaluation; then the SAME staged batch is committed and the predicted
//! closure is compared with the committed one.
//!
//! Reds:
//! - a repeated premise (`a→m1` arriving twice) raises the bag (`join_size`,
//!   `bag_count`) but not the support popcount, so counting the bag as
//!   witnesses is wrong;
//! - no host-side candidate list: `rows_materialized` stays 0 throughout.
//!
//! `stage_closure` is a closure, a set: it certifies "would close" before
//! arrival but cannot tell a second witness from the first. The witness count
//! before arrival comes from a second read ([`Witness::predict`]): the batch
//! alone, as lanes under the SAME frame, is read by the same
//! [`Cube::column_counts`], and per position the side counts add
//! (`R + ΔR` on each side of the join). Support is where both sums are
//! non-zero, the bag is their product. The resident cube is only read.
//!
//! Limit, stated rather than hidden: a retire is subtracted here, so it must
//! name an edge that is present; the cube's own fold floors an absent one at
//! zero. The batch adds no id, so both cubes share one map.

use lance_graph_dt64::dr::{Frame, LocalMap, MapTable, Width};
use lance_graph_xlog::cube::{Cube, EdgeOp, View};
use lance_graph_xlog::wide::WideRows;

const A: u32 = 1;
const M1: u32 = 2;
const M2: u32 = 3;
const Y: u32 = 4;
const OTHER: u32 = 5;

/// Local positions under the map `[1, 2, 3, 4, 5]`.
const P_A: u32 = 0;
const P_M1: u32 = 1;
const P_M2: u32 = 2;
const P_Y: u32 = 3;

const E: u32 = 0;

fn table() -> (MapTable, Frame) {
    let mut t = MapTable::new(1, 1);
    t.advance(
        1,
        1,
        vec![(
            0,
            Some(LocalMap::prepare(Width::W64, &[1, 2, 3, 4, 5]).unwrap()),
        )],
    );
    let f = t.seal();
    (t, f)
}

struct Witness {
    table: MapTable,
    frame: Frame,
    cube: Cube,
    left: View,
    right: View,
    join: View,
}

/// `E` starts with one unrelated edge; the views are composed once and run
/// nothing.
fn witness() -> Witness {
    let (table, frame) = table();
    let base = [(OTHER, OTHER)];
    let mut cube = Cube::new(&table, &frame, 0, &[base.as_slice()]).unwrap();
    let s1 = cube.scan(E).unwrap();
    let s2 = cube.scan(E).unwrap();
    let left = cube.bind(&table, s1, 0, A).unwrap();
    let right = cube.bind(&table, s2, 1, Y).unwrap();
    let join = cube.join(left, 1, right, 0).unwrap();
    assert_eq!(cube.stats().programs, 0, "composing views runs nothing");
    Witness {
        table,
        frame,
        cube,
        left,
        right,
        join,
    }
}

fn popcount(mask: &[u64]) -> u32 {
    mask.iter().map(|w| w.count_ones()).sum()
}

fn bit(mask: &[u64], p: u32) -> bool {
    mask[(p / 64) as usize] >> (p % 64) & 1 == 1
}

fn reaches(rows: &WideRows, x: u32, y: u32) -> bool {
    rows.contains(x, y)
}

impl Witness {
    /// Distinct witnesses: mediators with a partner on both sides.
    fn witnesses(&self) -> u32 {
        popcount(&self.cube.support(&self.table, self.join).unwrap())
    }

    /// Derivations, counted with multiplicity.
    fn bag(&self) -> i128 {
        self.cube.join_size(&self.table, self.join).unwrap()
    }

    /// The bound left side's rows at mediator position `p`: the partial.
    fn partial_at(&self, p: u32) -> i64 {
        self.cube.column_counts(&self.table, self.left, 1).unwrap()[p as usize]
    }

    /// Everything an arrival could change, read through terminals only.
    fn state(&self) -> String {
        let (closure, _) = self.cube.closure_wide(&self.table, E).unwrap();
        let pairs: Vec<(u32, u32)> = (0..closure.n())
            .flat_map(|x| (0..closure.n()).map(move |y| (x, y)))
            .filter(|&(x, y)| closure.contains(x, y))
            .collect();
        format!(
            "{:?} | {} {:?} {:?} | {:?} {} {:?} | {:?} | rows {}",
            self.cube.frame().revisions(),
            self.cube.delta_len(E),
            self.cube.base_generation(E),
            self.cube.rel_space(E),
            self.cube.support(&self.table, self.join).unwrap(),
            self.bag(),
            self.cube.column_counts(&self.table, self.left, 1).unwrap(),
            pairs,
            self.cube.stats().rows_materialized,
        )
    }

    /// Witnesses and derivations as they would be after `ops`, read without
    /// changing the cube: resident side counts plus the batch's own, added
    /// position by position under the one frame.
    fn predict(&self, ops: &[(u32, EdgeOp, u32, u32)]) -> (u32, i128) {
        let of = |want: EdgeOp| -> Vec<(u32, u32)> {
            ops.iter()
                .filter(|&&(_, op, _, _)| op == want)
                .map(|&(_, _, s, d)| (s, d))
                .collect()
        };
        let (add, retire) = (of(EdgeOp::Add), of(EdgeOp::Retire));
        let mut delta = Cube::new(&self.table, &self.frame, 0, &[&add[..], &retire[..]]).unwrap();
        let mut side = |bound: u8, value: u32| -> [Vec<i64>; 2] {
            [0u32, 1].map(|rel| {
                let scan = delta.scan(rel).unwrap();
                let view = delta.bind(&self.table, scan, bound, value).unwrap();
                delta.column_counts(&self.table, view, 1 - bound).unwrap()
            })
        };
        let (dl, dr) = (side(0, A), side(1, Y));
        let l = self.cube.column_counts(&self.table, self.left, 1).unwrap();
        let r = self.cube.column_counts(&self.table, self.right, 0).unwrap();
        (0..l.len()).fold((0, 0), |(witnesses, bag), p| {
            let after = |now: &[i64], d: &[Vec<i64>; 2]| i128::from(now[p] + d[0][p] - d[1][p]);
            let both = after(&l, &dl) * after(&r, &dr);
            (witnesses + u32::from(both != 0), bag + both)
        })
    }

    /// Stage `ops`, evaluate the closure counterfactually, prove nothing
    /// changed, then commit the SAME batch and prove the prediction held.
    /// Returns the predicted closure.
    fn arrive(&mut self, ops: &[(u32, EdgeOp, u32, u32)]) -> WideRows {
        let before = self.state();
        let programs = self.cube.stats().programs;
        let base = self.cube.base_closure(&self.table, E).unwrap();
        let staged = self.cube.stage(&self.table, None, ops).unwrap();
        let (predicted, _) = self.cube.stage_closure(E, &base, &staged).unwrap();
        assert_eq!(
            self.cube.stats().programs,
            programs,
            "the counterfactual runs no program"
        );
        let expected = self.predict(ops);
        assert_eq!(self.state(), before, "the counterfactual changes nothing");

        self.cube.commit(&self.table, &self.frame, staged).unwrap();
        let (committed, _) = self.cube.closure_wide(&self.table, E).unwrap();
        for x in 0..committed.n() {
            for y in 0..committed.n() {
                assert_eq!(
                    predicted.contains(x, y),
                    committed.contains(x, y),
                    "prediction ({x},{y}) held"
                );
            }
        }
        assert_eq!(
            (self.witnesses(), self.bag()),
            expected,
            "the witness count and the bag were known before arrival"
        );
        assert_ne!(self.state(), before, "the commit did change the cube");
        predicted
    }
}

#[test]
fn progress_then_closure_then_multiplicity() {
    let mut w = witness();
    assert_eq!((w.witnesses(), w.bag(), w.partial_at(P_M1)), (0, 0, 0));

    // Progress: one admissible binding, one-sided.
    let p = w.arrive(&[(E, EdgeOp::Add, A, M1)]);
    assert!(reaches(&p, P_A, P_M1) && !reaches(&p, P_A, P_Y));
    assert_eq!(w.partial_at(P_M1), 1, "a partial exists");
    assert_eq!(w.witnesses(), 0, "progress is not closure");

    // Closure: the first complete witness.
    let p = w.arrive(&[(E, EdgeOp::Add, M1, Y)]);
    assert!(
        reaches(&p, P_A, P_Y),
        "predicted before arrival: would close"
    );
    let support = w.cube.support(&w.table, w.join).unwrap();
    assert!(bit(&support, P_M1) && !bit(&support, P_M2));
    assert_eq!((w.witnesses(), w.bag()), (1, 1));

    // Multiplicity: a second, distinct mediator.
    let p = w.arrive(&[(E, EdgeOp::Add, A, M2), (E, EdgeOp::Add, M2, Y)]);
    assert!(
        reaches(&p, P_A, P_Y),
        "the counterfactual is a closure: already true, it cannot see the second witness"
    );
    let support = w.cube.support(&w.table, w.join).unwrap();
    assert!(bit(&support, P_M1) && bit(&support, P_M2));
    assert_eq!(
        (w.witnesses(), w.bag()),
        (2, 2),
        "corroboration: two mediators"
    );

    assert_eq!(
        w.cube.stats().rows_materialized,
        0,
        "no host-side candidate list"
    );
}

#[test]
fn red_a_repeated_premise_is_not_a_second_witness() {
    let mut w = witness();
    w.arrive(&[(E, EdgeOp::Add, A, M1), (E, EdgeOp::Add, M1, Y)]);
    assert_eq!((w.witnesses(), w.bag()), (1, 1));

    // The same premise arrives again.
    w.arrive(&[(E, EdgeOp::Add, A, M1)]);
    let bag_at_m1 = w.cube.bag_count(&w.table, w.join).unwrap()[P_M1 as usize];
    assert_eq!(bag_at_m1, 2, "the bag counts the repeated premise");
    assert_eq!(w.bag(), 2);
    assert_eq!(w.witnesses(), 1, "the witness count does not");
    // Anti-vacuity: reading the bag as witnesses gives a different answer.
    assert_ne!(w.bag(), i128::from(w.witnesses()));
    assert_eq!(w.cube.stats().rows_materialized, 0);
}

/// Before arrival, a second mediator and a repeated premise look alike to the
/// closure and to the bag; only the predicted witness count separates them.
#[test]
fn corroboration_is_known_before_arrival() {
    let mut w = witness();
    w.arrive(&[(E, EdgeOp::Add, A, M1), (E, EdgeOp::Add, M1, Y)]);
    let second = [(E, EdgeOp::Add, A, M2), (E, EdgeOp::Add, M2, Y)];
    let repeat = [(E, EdgeOp::Add, A, M1)];
    let half = [(E, EdgeOp::Add, A, M2)];
    assert_eq!(w.predict(&second), (2, 2), "corroborates");
    assert_eq!(w.predict(&repeat), (1, 2), "same bag, no new witness");
    assert_eq!(
        w.predict(&half),
        (1, 1),
        "a one-sided partial closes nothing"
    );
    assert_eq!((w.witnesses(), w.bag()), (1, 1), "nothing arrived yet");
    assert_eq!(w.cube.delta_len(E), 2, "nothing was logged by asking");
}

/// Withdrawal, the same read with the sign turned: losing one of two
/// mediators keeps the pair explained, losing the last one does not.
#[test]
fn only_the_last_mediator_takes_the_explanation_with_it() {
    let mut w = witness();
    w.arrive(&[
        (E, EdgeOp::Add, A, M1),
        (E, EdgeOp::Add, M1, Y),
        (E, EdgeOp::Add, A, M2),
        (E, EdgeOp::Add, M2, Y),
    ]);
    let first = [(E, EdgeOp::Retire, M1, Y)];
    assert_eq!(w.predict(&first), (1, 1));
    let p = w.arrive(&first);
    assert!(reaches(&p, P_A, P_Y), "the other mediator still holds");

    let last = [(E, EdgeOp::Retire, A, M2)];
    assert_eq!(w.predict(&last), (0, 0));
    let p = w.arrive(&last);
    assert!(!reaches(&p, P_A, P_Y), "no mediator is left");
    assert_eq!(w.partial_at(P_M1), 1, "the one-sided partial stays");
    assert_eq!(w.cube.stats().rows_materialized, 0);
}
