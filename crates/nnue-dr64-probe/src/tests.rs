use super::*;

/// Supports, Direct (`topology 0 | certification 3 << 2`).
const SUPPORTS: u8 = 3 << 2;
/// Associated, Direct: below [`MIN_CERTIFICATION`].
const ASSOCIATED: u8 = 1 << 2;
/// Supports, IndirectUnknown (`topology 2`): certified, intermediates unknown.
const UNHYDRATED: u8 = 2 | 3 << 2;

fn link(cooccur: u32, antecedent_count: u32, plasticity: PlasticityState, epi5: u8) -> Link {
    Link {
        cooccur,
        antecedent_count,
        plasticity,
        epi5,
    }
}

fn hot(cooccur: u32) -> Link {
    link(cooccur, 100, PlasticityState::ALL_HOT, SUPPORTS)
}

/// Every ring-1 edge hot and certified; every ring-2 edge certified but not
/// yet hydrated, so it pulls nothing.
fn uniform() -> [[Link; RING]; CELLS] {
    let mut row = [hot(90); RING];
    for e in &mut row[RING1..] {
        *e = link(90, 100, PlasticityState::ALL_HOT, UNHYDRATED);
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
                0 => link(
                    10 + (c as u32 % 80),
                    100,
                    PlasticityState::ALL_HOT,
                    SUPPORTS,
                ),
                1 => link(50, 100, PlasticityState::ALL_FROZEN, SUPPORTS),
                2 => link(70, 100, PlasticityState::ALL_HOT, ASSOCIATED),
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
    edges[centre][6] = link(90, 100, PlasticityState::ALL_FROZEN, SUPPORTS);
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
    edges[centre][6] = link(90, 100, PlasticityState::ALL_HOT, ASSOCIATED);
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

    /// FAILS IF: a ring-1 edge with no counts, filled from verdicts alone,
    /// does not pull in the field.
    #[test]
    fn a_verdict_edge_pulls_like_any_other() {
        let centre = 3 * SIDE + 3;
        let mut edges = uniform();
        edges[centre][1] = link(0, 0, PlasticityState::ALL_HOT, SUPPORTS);
        edges[centre][6] = link(0, 0, PlasticityState::ALL_HOT, SUPPORTS);
        let mut f = Field::new(edges);
        f.set(neighbor(centre, 1).unwrap(), lane_of(0));
        f.set(neighbor(centre, 6).unwrap(), lane_of(200));
        assert!(f.predict(centre).never_touched(), "no evidence, no pull");
        for _ in 0..9 {
            f.observe(centre, 1, 127).unwrap();
            f.observe(centre, 6, -100).unwrap();
        }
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

    /// FAILS IF: hydration moves any edge's W off main. Two-sided: the
    /// hydration must have moved some edge, so the check is not vacuous.
    #[test]
    fn hydration_keeps_every_edge_in_main() {
        let d = declarations();
        let before = Field::new(uniform());
        let mut f = before.clone();
        let moved = f.hydrate_ring2(reading(&d)).unwrap();
        assert!(moved > 0, "hydration moved nothing");
        let mut changed = 0;
        for c in 0..CELLS {
            for s in 0..RING {
                assert_eq!(f.edge(c, s).w_slot(), 0, "cell {c} slot {s}");
                changed += usize::from(f.edge(c, s) != before.edge(c, s));
            }
        }
        assert!(changed > 0, "no edge differs after hydration");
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
        edges[mid][7] = link(90, 100, PlasticityState::ALL_FROZEN, SUPPORTS);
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
        edges[CENTRE][7] = link(90, 100, PlasticityState::ALL_HOT, ASSOCIATED);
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
    use crate::{Evidence, VerdictRefusal};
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

    /// FAILS IF: a verdict is accepted past the grid or on a slot that does
    /// not exist, or refused on an in-grid ring-1 or ring-2 edge.
    #[test]
    fn every_in_grid_edge_takes_verdicts() {
        let mut f = Field::new(uniform());
        assert_eq!(
            f.observe(CENTRE, RING, 100),
            Err(VerdictRefusal::NoSuchSlot(RING))
        );
        assert_eq!(
            f.observe(0, NW2, 100),
            Err(VerdictRefusal::OffGrid { cell: 0, slot: NW2 })
        );
        assert_eq!(
            f.observe(0, 0, 100),
            Err(VerdictRefusal::OffGrid { cell: 0, slot: 0 })
        );
        assert_eq!(
            f.evidence(0, NW2).unwrap().verdicts.count,
            0,
            "a refusal records nothing"
        );
        assert!(f.observe(CENTRE, 1, 100).is_ok(), "ring 1");
        assert!(f.observe(CENTRE, SE2, 100).is_ok(), "ring 2");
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
        let mut expect = Evidence::of(link(90, 100, PlasticityState::ALL_HOT, UNHYDRATED));
        for q in [127, 100, -20] {
            expect.verdicts.observe(q);
        }
        let e = f.edge(CENTRE, SE2);
        assert_eq!((e.frequency_u8(), e.confidence_u8()), expect.truth());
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
                let s = (r.next() % RING as u64) as usize;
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

mod revision {
    use super::*;
    use crate::Evidence;
    use crate::tflite::Verdicts;
    use lance_graph_arm_discovery::{CandidateRule, NARS_PERSONALITY_K, arm_to_truth_u8};
    use lance_graph_contract::band_reading::EdgeProvenance;
    use lance_graph_contract::epistemic_state5::{Epi5Declarations, Epi5Gen, Epi5Reading};
    use lance_graph_contract::rail_geometry::RailAxis;
    use lance_graph_planner::pearl::Reading;

    const CENTRE: usize = 3 * SIDE + 3;

    fn arm(cooccur: u32, antecedent_count: u32) -> (u8, u8) {
        let t = arm_to_truth_u8(
            &CandidateRule {
                antecedent: Vec::new(),
                consequent: Vec::new(),
                cooccur,
                antecedent_count,
                window: antecedent_count,
            },
            NARS_PERSONALITY_K,
        );
        (t.frequency, t.confidence)
    }

    fn counts(cooccur: u32, antecedent_count: u32) -> Evidence {
        Evidence::of(link(
            cooccur,
            antecedent_count,
            PlasticityState::ALL_HOT,
            SUPPORTS,
        ))
    }

    /// FAILS IF: with no verdicts the revision differs from arm-discovery's
    /// own translator, over every count pair up to 120.
    #[test]
    fn counts_alone_are_exactly_arm_discovery() {
        for a in 0..=120u32 {
            for c in 0..=a {
                assert_eq!(counts(c, a).truth(), arm(c, a), "cooccur {c} of {a}");
            }
        }
    }

    /// FAILS IF: with no counts the revision differs from the verdicts' own
    /// truth.
    #[test]
    fn verdicts_alone_are_exactly_tflite() {
        let mut r = Lcg(5);
        for n in 1..200 {
            let mut e = counts(0, 0);
            let mut v = Verdicts::default();
            for _ in 0..n {
                let q = (r.next() % 256) as u8 as i8;
                e.verdicts.observe(q);
                v.observe(q);
            }
            assert_eq!(Some(e.truth()), v.truth(), "{n} verdicts");
        }
    }

    /// FAILS IF: verdicts replace the counts instead of revising them: the
    /// frequency must land strictly between the two sources' own, and the
    /// confidence must exceed both.
    #[test]
    fn verdicts_revise_counts_rather_than_replace_them() {
        let mut both = counts(20, 100);
        let mut only = counts(0, 0);
        for _ in 0..30 {
            both.verdicts.observe(127);
            only.verdicts.observe(127);
        }
        let (fa, ca) = arm(20, 100);
        let (fv, cv) = only.truth();
        let (f, c) = both.truth();
        assert!(fa < f && f < fv, "{fa} < {f} < {fv}");
        assert!(c > ca && c > cv, "{c} > {ca}, {cv}");
    }

    /// FAILS IF: the field's edge after verdicts is not the revised truth of
    /// its counts and verdicts, on a ring-1 edge.
    #[test]
    fn a_ring1_edge_is_revised_in_the_field() {
        let mut f = Field::new(uniform());
        for q in [-128i8, -128, 0] {
            f.observe(CENTRE, 1, q).unwrap();
        }
        let mut expect = counts(90, 100);
        for q in [-128i8, -128, 0] {
            expect.verdicts.observe(q);
        }
        let e = f.edge(CENTRE, 1);
        assert_eq!((e.frequency_u8(), e.confidence_u8()), expect.truth());
        assert_ne!((e.frequency_u8(), e.confidence_u8()), arm(90, 100));
    }

    /// FAILS IF: ring-1 verdicts change what hydration sees: verdicts that
    /// drive a binding's F to 0 must neither unseal it nor make hydration
    /// order-dependent.
    #[test]
    fn ring1_verdicts_commute_with_hydration() {
        let mut d = Epi5Declarations::new();
        d.declare(
            0x0902,
            RailAxis::Taxonomy,
            Epi5Reading {
                generation: Epi5Gen::V1,
            },
        );
        let rd = Reading {
            declarations: &d,
            class: 0x0902,
            rail: RailAxis::Taxonomy,
            provenance: EdgeProvenance::V2Stamped,
        };
        let mut edges = uniform();
        // A binding with no counts: verdicts alone set its F.
        edges[CENTRE][7] = link(0, 0, PlasticityState::ALL_HOT, SUPPORTS);
        let (mut a, mut b) = (Field::new(edges), Field::new(edges));
        a.hydrate_ring2(rd).unwrap();
        for _ in 0..5 {
            a.observe(CENTRE, 7, -128).unwrap();
            b.observe(CENTRE, 7, -128).unwrap();
        }
        assert_eq!(
            b.edge(CENTRE, 7).frequency_u8(),
            0,
            "the fixture drives F to 0"
        );
        b.hydrate_ring2(rd).unwrap();
        for c in 0..CELLS {
            for s in 0..RING {
                assert_eq!(a.edge(c, s), b.edge(c, s), "cell {c} slot {s}");
            }
        }
        assert_eq!(
            b.edge(CENTRE, RING - 1).epistemic_raw5() & 3,
            1,
            "still hydrated"
        );
    }
}

/// FAILS IF: an edge carries anything but main's lane in W (a slot, a
/// rank), or F/C/Epi5 moved when W was written, or a revision
/// moves W off main. W is the thought-git lane, never a position. Hydration
/// is checked in `pearl_hydrate::hydration_keeps_every_edge_in_main`.
#[test]
fn every_edge_sits_in_main() {
    let mut f = Field::new(uniform());
    for c in 0..CELLS {
        for s in 0..RING {
            assert_eq!(f.edge(c, s).w_slot(), 0, "cell {c} slot {s}");
        }
    }
    let raw = hot(90).edge();
    let stamped = f.edge(3 * SIDE + 3, 1);
    assert_eq!(
        (
            stamped.frequency_u8(),
            stamped.confidence_u8(),
            stamped.epistemic_raw5()
        ),
        (
            raw.frequency_u8(),
            raw.confidence_u8(),
            raw.epistemic_raw5()
        )
    );
    f.observe(3 * SIDE + 3, 5, -128).unwrap();
    assert_eq!(f.edge(3 * SIDE + 3, 5).w_slot(), 0);
}
