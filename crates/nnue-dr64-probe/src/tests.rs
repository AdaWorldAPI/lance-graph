use super::*;

/// Supports, Direct (`topology 0 | certification 3 << 2`).
const SUPPORTS: u8 = 3 << 2;
/// Associated, Direct: below [`MIN_CERTIFICATION`].
const ASSOCIATED: u8 = 1 << 2;

fn hot(cooccur: u32) -> CausalEdge64 {
    edge_from_counts(cooccur, 100, PlasticityState::ALL_HOT, SUPPORTS)
}

fn uniform() -> [[CausalEdge64; 8]; CELLS] {
    [[hot(90); 8]; CELLS]
}

/// Deterministic LCG, so the sequence replays.
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
}

/// FAILS IF: the incremental accumulators ever differ from a full refresh,
/// across touches, retouches and returns to `-0`.
#[test]
fn incremental_update_equals_a_full_refresh() {
    let mut edges = uniform();
    // Mixed admission, so excluded edges are exercised too.
    for (c, row) in edges.iter_mut().enumerate() {
        for (s, e) in row.iter_mut().enumerate() {
            *e = match (c + s) % 4 {
                0 => edge_from_counts(
                    10 + (c as u32 % 80),
                    100,
                    PlasticityState::ALL_HOT,
                    SUPPORTS,
                ),
                1 => edge_from_counts(50, 100, PlasticityState::ALL_FROZEN, SUPPORTS),
                2 => edge_from_counts(70, 100, PlasticityState::ALL_HOT, ASSOCIATED),
                _ => hot(95),
            };
        }
    }
    let mut f = Field::new(edges);
    let mut r = Lcg(7);
    let mut touched = 0;
    for _ in 0..2_000 {
        let cell = (r.next() % CELLS as u64) as usize;
        let lane = if r.next().is_multiple_of(5) {
            EpiLane9::NEVER_TOUCHED
        } else {
            lane_of(r.next() as i64 % 511 - 255)
        };
        f.set(cell, lane);
        assert_eq!(f.acc, f.refresh());
        touched += usize::from(!lane.never_touched());
    }
    assert!(touched > 1_000, "the sequence touches cells");
    assert!(f.acc.iter().any(|a| a.den > 0), "something is admitted");
}

/// FAILS IF: an untouched neighbour pulls as if it held zero.
#[test]
fn a_never_touched_neighbour_does_not_pull() {
    let mut f = Field::new(uniform());
    let centre = 3 * SIDE + 3;
    f.set(neighbor(centre, 1).unwrap(), lane_of(100));
    // Seven untouched neighbours: the prediction is the one touched value.
    assert_eq!(f.predict(centre).value(), Some(100));
    // And a cell with no touched neighbour stays unknown.
    assert!(f.predict(0).never_touched());
}

/// FAILS IF: a frozen edge pulls, or a hot one does not (two-sided).
#[test]
fn a_frozen_edge_does_not_pull() {
    let centre = 3 * SIDE + 3;
    let mut edges = uniform();
    edges[centre][6] = edge_from_counts(90, 100, PlasticityState::ALL_FROZEN, SUPPORTS);
    let mut f = Field::new(edges);
    f.set(neighbor(centre, 1).unwrap(), lane_of(10));
    f.set(neighbor(centre, 6).unwrap(), lane_of(200));
    assert_eq!(f.predict(centre).value(), Some(10));

    let mut g = Field::new(uniform());
    g.set(neighbor(centre, 1).unwrap(), lane_of(10));
    g.set(neighbor(centre, 6).unwrap(), lane_of(200));
    assert_eq!(g.predict(centre).value(), Some(105), "both pull when hot");
}

/// FAILS IF: an edge below Supports pulls, or one at Supports does not.
#[test]
fn an_uncertified_edge_does_not_pull() {
    let centre = 3 * SIDE + 3;
    let mut edges = uniform();
    edges[centre][6] = edge_from_counts(90, 100, PlasticityState::ALL_HOT, ASSOCIATED);
    let mut f = Field::new(edges);
    f.set(neighbor(centre, 1).unwrap(), lane_of(10));
    f.set(neighbor(centre, 6).unwrap(), lane_of(200));
    assert_eq!(f.predict(centre).value(), Some(10));
}

/// FAILS IF: the arm-discovery truth does not set the pull: the neighbour
/// with more co-occurrence evidence must dominate.
#[test]
fn stronger_rules_pull_harder() {
    let centre = 3 * SIDE + 3;
    let mut edges = uniform();
    edges[centre][1] = hot(90);
    edges[centre][6] = hot(10);
    let mut f = Field::new(edges);
    f.set(neighbor(centre, 1).unwrap(), lane_of(0));
    f.set(neighbor(centre, 6).unwrap(), lane_of(200));
    let p = f.predict(centre).value().unwrap();
    assert!(p < 100, "the 90/100 neighbour dominates: {p}");
    assert!(p > 0, "the 10/100 neighbour still pulls: {p}");
}

/// FAILS IF: the graph term is not zero on an agreeing field, or does not
/// see a disagreement, or counts an unknown cell.
#[test]
fn the_graph_term_measures_disagreement_only_where_known() {
    let mut f = Field::new(uniform());
    for c in 0..CELLS {
        f.set(c, lane_of(40));
    }
    assert_eq!(f.graph_term(), 0);
    let centre = 3 * SIDE + 3;
    f.set(centre, lane_of(140));
    assert!(f.graph_term() > 0);
    let before = f.graph_term();
    // Making a far corner unknown removes only its own term and its pull.
    f.set(0, EpiLane9::NEVER_TOUCHED);
    assert!(f.graph_term() <= before);
}

/// FAILS IF: zero is written as the `-0` sentinel.
#[test]
fn zero_is_plus_zero_never_the_sentinel() {
    assert_eq!(lane_of(0).value(), Some(0));
    assert!(!lane_of(0).never_touched());
    assert_eq!(lane_of(-300).value(), Some(-255));
}

mod tflite_verdicts {
    use super::*;
    use crate::tflite::Verdicts;

    fn of(qs: &[i8]) -> Verdicts {
        let mut v = Verdicts::default();
        for &q in qs {
            v.observe(q);
        }
        v
    }

    /// FAILS IF: the softmax byte is not read with scale 1/256 and zero
    /// point −128.
    #[test]
    fn one_verdict_reads_as_its_probability() {
        assert_eq!(of(&[127]).truth(), Some((254, 127)));
        assert_eq!(of(&[-128]).truth(), Some((0, 127)));
        assert_eq!(of(&[0]).truth(), Some((127, 127)));
        assert_eq!(Verdicts::default().truth(), None);
    }

    /// FAILS IF: the result depends on arrival order.
    #[test]
    fn verdict_order_does_not_matter() {
        let a = of(&[100, -50, 20, -128, 127, 3]);
        let b = of(&[127, 3, -128, 20, 100, -50]);
        assert_eq!(a.truth(), b.truth());
    }

    /// FAILS IF: confidence follows the probabilities instead of the number
    /// of verdicts, or reaches certainty.
    #[test]
    fn confidence_counts_verdicts_and_stays_below_certainty() {
        let low = of(&[-128; 9]).truth().unwrap();
        let high = of(&[127; 9]).truth().unwrap();
        assert_eq!(low.1, high.1, "same count, same confidence");
        assert!(of(&[0; 20]).truth().unwrap().1 > of(&[0; 2]).truth().unwrap().1);
        assert!(of(&[0; 1000]).truth().unwrap().1 < 255);
    }

    /// FAILS IF: an edge filled from verdicts does not pull in the field.
    #[test]
    fn a_verdict_edge_pulls_like_any_other() {
        let centre = 3 * SIDE + 3;
        let mut edges = uniform();
        let strong = of(&[127; 9]).apply(edges[centre][1]);
        let weak = of(&[-100; 9]).apply(edges[centre][6]);
        edges[centre][1] = strong;
        edges[centre][6] = weak;
        let mut f = Field::new(edges);
        f.set(neighbor(centre, 1).unwrap(), lane_of(0));
        f.set(neighbor(centre, 6).unwrap(), lane_of(200));
        let p = f.predict(centre).value().unwrap();
        assert!(p < 100, "the high-probability neighbour dominates: {p}");
    }
}
