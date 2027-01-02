//! 240 observations of one effect that go back to 12 causes.
//!
//! A count over such a bag finds that something lies between, and it does not say
//! what. So four things are kept apart here, each with the part that owns it:
//!
//! | Question | Answered by |
//! |---|---|
//! | Is every observation still there, and which one is it? | its address: *(cause, which report of it)*, a cell of the cube |
//! | How many causes, how many reports, how many pairs of reports with one cause? | popcounts over those cells; no pair is built |
//! | How much does it all weigh as evidence? | NAL, by where each report comes from |
//! | Is the way from a cause to the effect known? | `pearl::hydrate`, on the topology of the edge |
//!
//! What hydration cannot name stays `IndirectUnknown`, and its observations stay
//! where they are: unexplained is not noise.
//!
//! The 12 groups are given by the fixture, of uneven size and in mixed order. The
//! judge is a plain list of the observations.

use causal_edge::edge::InferenceType;
use causal_edge::{CausalEdge64, CausalMask, Orientation, PlasticityState};
use lance_graph_contract::band_reading::EdgeProvenance;
use lance_graph_contract::epistemic_state5::{
    Certification3, Epi5Declarations, Epi5Gen, Epi5Reading, EpistemicState5, Topology2,
};
use lance_graph_contract::rail_geometry::RailAxis;
use lance_graph_dt64::dr::{LocalMap, MapTable, TileId, Width};
use lance_graph_nal::{
    nal, weight, Belief, Beliefs, Copula, Evidence, NalError, Revised, Statement,
};
use lance_graph_planner::chain_replay::ChainStep;
use lance_graph_planner::pearl::{dehydrate, hydrate, Hydration, Reading};
use lance_graph_xlog::cube::Cube;

const TILE: TileId = 5;
const EFFECT: u8 = 200;
const LEADS_TO: u8 = 0x91;
const IS_A: u8 = 0x92;
/// How many times each cause is reported: 240 in all.
const REPORTS: [usize; 12] = [1, 2, 3, 5, 8, 13, 20, 25, 30, 36, 42, 55];
/// Causes whose way to the effect is recorded in full, and in part. Of the
/// others nothing is recorded.
const NAMED: std::ops::Range<u8> = 0..7;
const HALF_NAMED: std::ops::Range<u8> = 7..10;

fn between(cause: u8) -> u8 {
    100 + cause
}

fn edge(s: u8, p: u8, o: u8, f: u8) -> CausalEdge64 {
    let state = EpistemicState5::new(
        Epi5Gen::V1,
        Topology2::IndirectUnknown,
        Certification3::Associated,
    );
    CausalEdge64::pack(
        s,
        p,
        o,
        f,
        150,
        CausalMask::SO,
        Orientation::from_code(0),
        InferenceType::Abduction,
        PlasticityState::ALL_FROZEN,
        0,
    )
    .with_epistemic_raw5(state.raw())
}

/// The observations as they come in: of one cause after the other, never sorted.
fn observations() -> Vec<CausalEdge64> {
    let mut left = REPORTS;
    let mut out = Vec::new();
    let mut at = 0usize;
    while out.len() < 240 {
        at = (at * 5 + 7) % 12;
        // Past the end of the cycle the next cause that still has reports.
        let c = (0..12).map(|i| (at + i) % 12).find(|&c| left[c] > 0);
        let c = c.expect("240 reports");
        left[c] -= 1;
        out.push(edge(c as u8, LEADS_TO, EFFECT, 180 + c as u8));
    }
    out
}

/// Each observation's address: its cause, and how many of it came before.
fn addressed(seen: &[CausalEdge64]) -> Vec<(u32, u32)> {
    let mut next = [0u32; 256];
    let place = |e: &CausalEdge64| {
        let n = &mut next[usize::from(e.s_idx())];
        *n += 1;
        (u32::from(e.s_idx()), *n - 1)
    };
    seen.iter().map(place).collect()
}

fn cube(rows: &[(u32, u32)]) -> (MapTable, Cube) {
    let ids: Vec<u64> = (0..64).collect();
    let mut table = MapTable::new(1, 1);
    let map = LocalMap::prepare(Width::W256, &ids).unwrap();
    table.advance(1, 1, vec![(TILE, Some(map))]);
    let cube = Cube::new(&table, &table.seal(), TILE, &[rows]).unwrap();
    (table, cube)
}

/// FAILS IF: an observation loses its address or shares it with another, the
/// causes are not the twelve, or asking about pairs builds them.
#[test]
fn every_observation_stays_and_twelve_causes_are_counted() {
    let seen = observations();
    let at = addressed(&seen);
    assert_eq!(seen.len(), 240);
    let changes = seen.windows(2).filter(|w| w[0].s_idx() != w[1].s_idx());
    assert!(changes.count() > 30, "the causes come mixed");

    let (table, mut cube) = cube(&at);
    let scan = cube.scan(0).unwrap();
    let reports = cube.column_counts(&table, scan, 0).unwrap();
    for (cause, &n) in reports.iter().enumerate() {
        let want = seen.iter().filter(|e| usize::from(e.s_idx()) == cause);
        assert_eq!(n, want.count() as i64, "cause {cause}");
    }
    assert_eq!(reports.iter().filter(|&&n| n > 0).count(), 12);
    // Ordered pairs of reports with one cause, each with itself included.
    let join = cube.join(scan, 0, scan, 0).unwrap();
    let mut pairs = 0i128;
    for a in &seen {
        pairs += seen.iter().filter(|b| b.s_idx() == a.s_idx()).count() as i128;
    }
    assert_eq!(cube.join_size(&table, join), Ok(pairs));
    assert_eq!(pairs, REPORTS.iter().map(|n| (n * n) as i128).sum());
    assert_eq!(cube.stats().rows_materialized, 0);

    // One report withdrawn is that one and no other.
    let (cause, which) = at[100];
    cube.retire_edge(&table, 0, cause, which).unwrap();
    let after = cube.column_counts(&table, scan, 0).unwrap();
    for (k, (&before, &after)) in reports.iter().zip(&after).enumerate() {
        assert_eq!(before - after, i64::from(k as u32 == cause));
    }
    let (_, cell) = at[100];
    let cells = cube.column_counts(&table, scan, 1).unwrap();
    let held = REPORTS.iter().filter(|&&n| n > cell as usize).count() as i64;
    assert_eq!(cells[cell as usize], held - 1);
}

const CONCLUSION: Statement = Statement {
    s: 1,
    copula: Copula::Implication,
    p: 2,
};

/// NAL's revision of reports `(cause, frequency)`, a cause of `None` being a
/// report nobody knows the origin of.
fn weigh(reports: &[(Option<u8>, u8)]) -> Result<Option<Revised>, NalError> {
    let stamps: Vec<Vec<u64>> = reports
        .iter()
        .map(|(c, _)| c.iter().map(|&c| u64::from(c)).collect())
        .collect();
    let reports = reports.iter().zip(&stamps).enumerate();
    let evidence: Vec<Evidence<'_>> = reports
        .map(|(i, (&(_, f), stamp))| {
            let Statement { s, copula, p } = CONCLUSION;
            let (id, c) = (i as u16, 150);
            Evidence {
                belief: Belief {
                    s,
                    copula,
                    p,
                    id,
                    f,
                    c,
                },
                stamp,
            }
        })
        .collect();
    let beliefs = Beliefs::seal_evidence(0x0E01_0001, &evidence, 1)?;
    let bound = beliefs.bind(&beliefs.witness())?;
    let revision = nal::Revision::bind(&bound, CONCLUSION)?;
    revision.revise(&bound, &mut revision.scratch(&bound)?)
}

/// FAILS IF: repeating a source adds evidence, independent sources collapse
/// because they say the same, or a report is weighed whose origin is not known or
/// whose source contradicts itself.
#[test]
fn twelve_causes_are_twelve_pieces_of_evidence() {
    let seen = observations();
    let reports: Vec<(Option<u8>, u8)> = seen
        .iter()
        .map(|e| (Some(e.s_idx()), e.frequency_u8()))
        .collect();
    let once: Vec<(Option<u8>, u8)> = (0..12).map(|c| (Some(c), 180 + c)).collect();

    let all = weigh(&reports).unwrap().unwrap();
    let twelve = weigh(&once).unwrap().unwrap();
    assert_eq!((all.rows, all.duplicates), (12, 228));
    assert_eq!((twelve.rows, twelve.duplicates), (12, 0));
    assert_eq!(
        (all.f, all.c, all.w, all.wf),
        (twelve.f, twelve.c, twelve.w, twelve.wf)
    );
    let one = i64::from(weight(150).unwrap());
    assert_eq!(all.w, 12 * one);

    // One cause, however often, is one piece.
    let loud: Vec<_> = reports
        .iter()
        .filter(|r| r.0 == Some(11))
        .copied()
        .collect();
    assert_eq!(loud.len(), 55);
    assert_eq!(weigh(&loud).unwrap().unwrap().w, one);
    // Twelve that say the same are still twelve.
    let agree: Vec<_> = (0..12).map(|c| (Some(c), 200)).collect();
    let agree = weigh(&agree).unwrap().unwrap();
    assert_eq!((agree.rows, agree.w, agree.f), (12, 12 * one, 200));

    // Two reports of one cause that differ are not two pieces, and not one.
    let mut torn = reports.clone();
    torn[17].1 = 20;
    let refused = weigh(&torn);
    assert!(
        matches!(refused, Err(NalError::DependentEvidence { .. })),
        "{refused:?}"
    );
    let mut lost = reports;
    lost[17].0 = None;
    let refused = weigh(&lost);
    assert!(
        matches!(refused, Err(NalError::MissingProvenance { .. })),
        "{refused:?}"
    );
}

/// What is recorded about the ways: in full for some causes, half for others.
fn sealed() -> Vec<ChainStep> {
    let mut steps = Vec::new();
    for c in 0..12u8 {
        let b = between(c);
        if NAMED.contains(&c) || HALF_NAMED.contains(&c) {
            steps.push((LEADS_TO, edge(c, LEADS_TO, b, 200)));
        }
        if NAMED.contains(&c) {
            steps.push((LEADS_TO, edge(b, LEADS_TO, EFFECT, 200)));
        }
        // Something else is known between the same nodes. It explains nothing.
        steps.push((IS_A, edge(c, IS_A, b, 200)));
        steps.push((IS_A, edge(b, IS_A, EFFECT, 200)));
    }
    steps
}

/// FAILS IF: a way is called known without both of its steps, a step of another
/// relation counts as one, naming a way makes the evidence look stronger, or an
/// observation that stays unexplained is dropped or changed.
#[test]
fn what_cannot_be_named_stays_unknown_and_stays() {
    let mut declarations = Epi5Declarations::new();
    let (class, rail) = (0x0902, RailAxis::Taxonomy);
    let generation = Epi5Gen::V1;
    declarations.declare(class, rail, Epi5Reading { generation });
    let reading = Reading {
        declarations: &declarations,
        class,
        rail,
        provenance: EdgeProvenance::V2Stamped,
    };
    let state = |e: CausalEdge64| {
        let s = EpistemicState5::decode(generation, e.epistemic_raw5()).unwrap();
        (s.topology(), s.certification())
    };
    let (seen, mut steps) = (observations(), sealed());
    let mut now = Vec::new();
    for &e in &seen {
        let c = e.s_idx();
        let (after, found) = hydrate(e, (c, between(c), EFFECT), &steps, reading).unwrap();
        let (want, topology) = match c {
            c if NAMED.contains(&c) => (Hydration::Hydrated, Topology2::IndirectKnown),
            c if HALF_NAMED.contains(&c) => (Hydration::Partial, Topology2::IndirectUnknown),
            _ => (Hydration::ProposedOnly, Topology2::IndirectUnknown),
        };
        assert_eq!(found, want, "cause {c}");
        assert_eq!(state(after), (topology, Certification3::Associated));
        if topology == Topology2::IndirectUnknown {
            assert_eq!(after, e, "nothing else says more about it");
        }
        now.push(after);
    }
    // The five causes without a name keep all their observations.
    let unknown = |e: &&CausalEdge64| state(**e).0 == Topology2::IndirectUnknown;
    let open: Vec<CausalEdge64> = now.iter().filter(unknown).copied().collect();
    let want: usize = REPORTS[7..].iter().sum();
    assert_eq!((now.len(), open.len()), (240, want));
    let (table, mut cube) = cube(&addressed(&open));
    let scan = cube.scan(0).unwrap();
    let reports = cube.column_counts(&table, scan, 0).unwrap();
    let left: Vec<i64> = reports.iter().copied().filter(|&n| n > 0).collect();
    assert_eq!(left, [25, 30, 36, 42, 55]);

    // A step that is withdrawn takes the name of that cause's way, and no other.
    steps.retain(|(_, e)| (e.s_idx(), e.p_idx()) != (between(3), LEADS_TO));
    for e in now {
        let (before, after) = (state(e), state(dehydrate(e, &steps, reading).unwrap()));
        assert_eq!(after != before, e.s_idx() == 3, "cause {}", e.s_idx());
    }
}
