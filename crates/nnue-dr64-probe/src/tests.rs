use super::*;

/// Supports, Direct (`topology 0 | certification 3 << 2`).
const SUPPORTS: u8 = 3 << 2;
/// Associated, Direct: below [`MIN_CERTIFICATION`].
const ASSOCIATED: u8 = 1 << 2;
/// Supports, IndirectUnknown (`topology 2`): certified, intermediates unknown.
const UNHYDRATED: u8 = 2 | 3 << 2;

fn hot(cooccur: u32) -> CausalEdge64 {
    edge_from_counts(cooccur, 100, PlasticityState::ALL_HOT, SUPPORTS)
}

/// Every ring-1 edge hot and certified; every ring-2 edge certified but not
/// yet hydrated, so it pulls nothing.
fn uniform() -> [[CausalEdge64; RING]; CELLS] {
    let mut row = [hot(90); RING];
    for e in &mut row[RING1..] {
        *e = edge_from_counts(90, 100, PlasticityState::ALL_HOT, UNHYDRATED);
    }
    [row; CELLS]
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

mod pearl_hydrate {
    use super::*;
    use lance_graph_contract::band_reading::EdgeProvenance;
    use lance_graph_contract::class_view::ClassId;
    use lance_graph_contract::epistemic_state5::{Epi5Declarations, Epi5Gen, Epi5Reading};
    use lance_graph_contract::rail_geometry::RailAxis;
    use lance_graph_planner::pearl::Reading;

    const CLASS: ClassId = 0x0902;
    const RAIL: RailAxis = RailAxis::Taxonomy;
    const CENTRE: usize = 3 * SIDE + 3;
    /// Slot of offset `(2, 2)`: one shared Moore neighbour, `(1, 1)`.
    const SE2: usize = RING - 1;

    fn declarations() -> Epi5Declarations {
        let mut d = Epi5Declarations::new();
        d.declare(
            CLASS,
            RAIL,
            Epi5Reading {
                generation: Epi5Gen::V1,
            },
        );
        d
    }

    fn reading(d: &Epi5Declarations) -> Reading<'_> {
        Reading {
            declarations: d,
            class: CLASS,
            rail: RAIL,
            provenance: EdgeProvenance::V2Stamped,
        }
    }

    /// Ring-2 edges per offset `(dx, dy)` fit `(8 - |dx|)(8 - |dy|)` times.
    fn ring2_edges_in_grid() -> usize {
        SLOTS[RING1..]
            .iter()
            .map(|&(dx, dy)| {
                (SIDE - dx.unsigned_abs() as usize) * (SIDE - dy.unsigned_abs() as usize)
            })
            .sum()
    }

    /// FAILS IF: the slot tables are not point symmetric, so `opposite` would
    /// pair a cell with the wrong viewer.
    #[test]
    fn opposite_negates_every_offset() {
        for s in 0..RING {
            let (dx, dy) = SLOTS[s];
            assert_eq!(SLOTS[opposite(s)], (-dx, -dy), "slot {s}");
        }
        assert_eq!(SE2, RING - 1);
        assert_eq!(SLOTS[SE2], (2, 2));
    }

    /// FAILS IF: an unhydrated ring-2 edge pulls (two-sided: the same field,
    /// once hydrated, does pull).
    #[test]
    fn an_unhydrated_indirect_edge_does_not_pull() {
        let d = declarations();
        let mut f = Field::new(uniform());
        let far = neighbor(CENTRE, SE2).unwrap();
        f.set(far, lane_of(120));
        assert!(
            f.predict(CENTRE).never_touched(),
            "IndirectUnknown pulls nothing"
        );

        f.hydrate_ring2(reading(&d)).unwrap();
        assert_eq!(f.predict(CENTRE).value(), Some(120), "IndirectKnown pulls");
    }

    /// FAILS IF: hydration promotes an edge whose path has a missing binding,
    /// or fails to promote one whose bindings are both sealed.
    #[test]
    fn a_missing_binding_leaves_the_edge_unknown() {
        let d = declarations();
        let mid = neighbor(CENTRE, 7).unwrap(); // (1, 1): the only intermediate.
        let mut edges = uniform();
        // Freeze `mid -> far`: it is no longer a sealed fact.
        edges[mid][7] = edge_from_counts(90, 100, PlasticityState::ALL_FROZEN, SUPPORTS);
        let mut f = Field::new(edges);
        f.hydrate_ring2(reading(&d)).unwrap();
        assert_eq!(
            f.edge(CENTRE, SE2).epistemic_raw5() & 3,
            2,
            "still IndirectUnknown"
        );

        let mut g = Field::new(uniform());
        g.hydrate_ring2(reading(&d)).unwrap();
        assert_eq!(g.edge(CENTRE, SE2).epistemic_raw5() & 3, 1, "IndirectKnown");
    }

    /// FAILS IF: an uncertified binding counts as sealed.
    #[test]
    fn an_uncertified_binding_is_not_sealed() {
        let d = declarations();
        let mut edges = uniform();
        edges[CENTRE][7] = edge_from_counts(90, 100, PlasticityState::ALL_HOT, ASSOCIATED);
        let mut f = Field::new(edges);
        f.hydrate_ring2(reading(&d)).unwrap();
        assert_eq!(f.edge(CENTRE, SE2).epistemic_raw5() & 3, 2);
    }

    /// FAILS IF: hydration moves anything but the topology bits, or is not
    /// idempotent, or skips an in-grid ring-2 edge.
    #[test]
    fn hydration_moves_only_topology_and_settles() {
        let d = declarations();
        let mut f = Field::new(uniform());
        let before = f.clone();
        assert_eq!(f.hydrate_ring2(reading(&d)).unwrap(), ring2_edges_in_grid());
        assert_eq!(ring2_edges_in_grid(), 672);
        for c in 0..CELLS {
            for s in 0..RING {
                let (a, b) = (before.edge(c, s).0, f.edge(c, s).0);
                let topology = 0b11u64 << 59;
                assert_eq!(a & !topology, b & !topology, "cell {c} slot {s}");
            }
        }
        assert_eq!(
            f.hydrate_ring2(reading(&d)).unwrap(),
            0,
            "second pass changes nothing"
        );
    }

    /// FAILS IF: an edge whose bits do not project under the reading is
    /// silently treated as unknown.
    #[test]
    fn an_undeclared_class_is_an_error() {
        let d = Epi5Declarations::new();
        let mut f = Field::new(uniform());
        assert!(f.hydrate_ring2(reading(&d)).is_err());
    }

    /// FAILS IF: the incremental accumulators diverge from a full refresh once
    /// ring-2 edges pull.
    #[test]
    fn incremental_update_equals_refresh_after_hydration() {
        let d = declarations();
        let mut f = Field::new(uniform());
        f.hydrate_ring2(reading(&d)).unwrap();
        let mut r = Lcg(11);
        for _ in 0..2_000 {
            let cell = (r.next() % CELLS as u64) as usize;
            let lane = if r.next().is_multiple_of(5) {
                EpiLane9::NEVER_TOUCHED
            } else {
                lane_of(r.next() as i64 % 511 - 255)
            };
            f.set(cell, lane);
            assert_eq!(f.acc, f.refresh());
        }
    }
}

mod ring2_verdicts {
    use super::*;
    use crate::VerdictRefusal;
    use crate::tflite::Verdicts;
    use lance_graph_contract::band_reading::EdgeProvenance;
    use lance_graph_contract::class_view::ClassId;
    use lance_graph_contract::epistemic_state5::{Epi5Declarations, Epi5Gen, Epi5Reading};
    use lance_graph_contract::rail_geometry::RailAxis;
    use lance_graph_planner::pearl::Reading;

    const CLASS: ClassId = 0x0902;
    const CENTRE: usize = 3 * SIDE + 3;
    /// Offsets `(2, 2)` and `(-2, -2)` from the centre.
    const SE2: usize = RING - 1;
    const NW2: usize = RING1;

    fn declarations() -> Epi5Declarations {
        let mut d = Epi5Declarations::new();
        d.declare(
            CLASS,
            RailAxis::Taxonomy,
            Epi5Reading {
                generation: Epi5Gen::V1,
            },
        );
        d
    }

    fn reading(d: &Epi5Declarations) -> Reading<'_> {
        Reading {
            declarations: d,
            class: CLASS,
            rail: RailAxis::Taxonomy,
            provenance: EdgeProvenance::V2Stamped,
        }
    }

    fn hydrated(d: &Epi5Declarations) -> Field {
        let mut f = Field::new(uniform());
        f.hydrate_ring2(reading(d)).unwrap();
        f
    }

    /// FAILS IF: a verdict is accepted on a ring-1 slot or past the grid.
    #[test]
    fn only_in_grid_ring2_edges_take_verdicts() {
        let mut f = Field::new(uniform());
        assert_eq!(f.observe(CENTRE, 1, 100), Err(VerdictRefusal::NotRing2(1)));
        assert_eq!(
            f.observe(0, NW2, 100),
            Err(VerdictRefusal::OffGrid { cell: 0, slot: NW2 })
        );
        assert_eq!(
            f.verdicts(0, NW2).unwrap().count,
            0,
            "a refusal records nothing"
        );
        assert!(f.observe(CENTRE, SE2, 100).is_ok());
    }

    /// FAILS IF: the edge's F and C are not the verdict sums' truth, or a
    /// verdict moves anything but F and C.
    #[test]
    fn verdicts_set_f_and_c_only() {
        let d = declarations();
        let mut f = hydrated(&d);
        let before = f.edge(CENTRE, SE2);
        for q in [127, 100, -20] {
            f.observe(CENTRE, SE2, q).unwrap();
        }
        let mut expect = Verdicts::default();
        for q in [127, 100, -20] {
            expect.observe(q);
        }
        let e = f.edge(CENTRE, SE2);
        assert_eq!(Some((e.frequency_u8(), e.confidence_u8())), expect.truth());
        assert_ne!(
            e.frequency_u8(),
            before.frequency_u8(),
            "the fixture moves F"
        );
        let fc = (0xFFu64 << 24) | (0xFFu64 << 32);
        assert_eq!(e.0 & !fc, before.0 & !fc);
    }

    /// FAILS IF: the field's result depends on the order verdicts arrive in.
    #[test]
    fn verdict_order_does_not_matter_in_the_field() {
        let d = declarations();
        let (mut a, mut b) = (hydrated(&d), hydrated(&d));
        let qs = [100i8, -50, 20, -128, 127, 3];
        for &q in &qs {
            a.observe(CENTRE, SE2, q).unwrap();
        }
        for &q in qs.iter().rev() {
            b.observe(CENTRE, SE2, q).unwrap();
        }
        assert_eq!(a.edge(CENTRE, SE2), b.edge(CENTRE, SE2));
        assert_eq!(a.acc(CENTRE), b.acc(CENTRE));
    }

    /// FAILS IF: verdicts make an unhydrated edge pull, or a hydrated edge
    /// with verdicts does not pull with their weight.
    #[test]
    fn verdicts_do_not_bypass_hydration() {
        let d = declarations();
        let far = neighbor(CENTRE, SE2).unwrap();
        let near = neighbor(CENTRE, 0).unwrap();
        let mut f = Field::new(uniform());
        f.set(far, lane_of(200));
        for _ in 0..9 {
            f.observe(CENTRE, SE2, 127).unwrap();
        }
        assert!(f.predict(CENTRE).never_touched(), "unhydrated: no pull");

        f.hydrate_ring2(reading(&d)).unwrap();
        assert_eq!(f.predict(CENTRE).value(), Some(200), "hydrated: pulls");

        // Two fields that differ only in the ring-2 edge's verdicts: the
        // high-probability edge pulls the prediction further toward 200.
        let mut strong = hydrated(&d);
        let mut weak = hydrated(&d);
        for g in [&mut strong, &mut weak] {
            g.set(far, lane_of(200));
            g.set(near, lane_of(0));
        }
        for _ in 0..9 {
            strong.observe(CENTRE, SE2, 127).unwrap();
            weak.observe(CENTRE, SE2, -100).unwrap();
        }
        let (ps, pw) = (
            strong.predict(CENTRE).value().unwrap(),
            weak.predict(CENTRE).value().unwrap(),
        );
        assert!(
            ps > pw,
            "high-probability verdicts pull harder: {ps} vs {pw}"
        );
    }

    /// FAILS IF: hydrating then observing differs from observing then
    /// hydrating.
    #[test]
    fn verdicts_and_hydration_commute() {
        let d = declarations();
        let mut a = Field::new(uniform());
        let mut b = Field::new(uniform());
        a.hydrate_ring2(reading(&d)).unwrap();
        for q in [90i8, -10, 127] {
            a.observe(CENTRE, SE2, q).unwrap();
            b.observe(CENTRE, SE2, q).unwrap();
        }
        b.hydrate_ring2(reading(&d)).unwrap();
        for c in 0..CELLS {
            for s in 0..RING {
                assert_eq!(a.edge(c, s), b.edge(c, s), "cell {c} slot {s}");
            }
        }
        assert_eq!(a.refresh(), b.refresh());
    }

    /// FAILS IF: the incremental accumulators drift from a full refresh when
    /// verdicts arrive between value updates.
    #[test]
    fn incremental_update_equals_refresh_with_verdicts() {
        let d = declarations();
        let mut f = hydrated(&d);
        let mut r = Lcg(23);
        let mut observed = 0;
        for i in 0..3_000 {
            let cell = (r.next() % CELLS as u64) as usize;
            if i % 3 == 0 {
                let s = RING1 + (r.next() % (RING - RING1) as u64) as usize;
                if f.observe(cell, s, (r.next() % 256) as u8 as i8).is_ok() {
                    observed += 1;
                }
            } else {
                f.set(cell, lane_of(r.next() as i64 % 511 - 255));
            }
            assert_eq!(f.acc, f.refresh());
        }
        assert!(observed > 500, "the sequence observes verdicts: {observed}");
    }
}
