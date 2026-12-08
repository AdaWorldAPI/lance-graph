//! PROPOSAL — D-COGFLOW-0 native precursor v2 (EXO-547 working branch, under owner review).
//!
//! Executed against current main (incl. #2322/#2323), resident KAF-1 fixture.
//!
//! ```text
//! NODE  scan → restrict(col0, K)   ┐
//!                                  ├─ join(col0, col0) → bag_count / join_size / support
//! CALLS scan → restrict(col0, C)   ┘
//! ```
//!
//! C = positions certified C::Causes lane 0 (external authority projection).
//! K = internal candidate set over CALLS subjects, minus the certified
//!     position with the largest oracle degree — independently falsifiable:
//!     disabling EITHER restriction changes the terminal fold.
//!
//! Safe borrowing: the composition runs in the proposed #[doc(hidden)] helper
//! on Codegraph (`cube_and_table_mut`), never through a raw pointer.
//!
//! Controls: independent row oracle (position-wise support AND per-position
//! multiplicity), a disable control per side, empty-admitted-population vs
//! authority refusal (foreign-view execution-time refusal), wrong-basis
//! UNBOUND finding, composition-wide workload (CubeStats + a thread-local
//! allocation window around the complete positive path — reported as
//! measured, not generalized).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use lance_graph_codegraph::certificate::{self, Certificate};
use lance_graph_codegraph::graph::{CALLS, NODE};
use lance_graph_codegraph::Codegraph;
use lance_graph_contract::epistemic_state5::{Certification3 as C, Epi5Declarations, Epi5Reading};
use lance_graph_contract::rail_geometry::RailAxis;
use lance_graph_xlog::cube::CubeRefusal;

/// Thread-local allocation window: measures what the complete positive
/// path allocates on THIS thread. A counter reading, not a global claim.
struct Counting;

thread_local! {
    static LOCAL_ALLOCS: Cell<usize> = const { Cell::new(0) };
    static WINDOW_OPEN: Cell<bool> = const { Cell::new(false) };
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        if WINDOW_OPEN.with(|w| w.get()) {
            LOCAL_ALLOCS.with(|c| c.set(c.get() + 1));
        }
        GlobalAlloc::alloc(&System, l)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        System.dealloc(p, l)
    }
}

#[global_allocator]
static A: Counting = Counting;

fn begin_window() {
    LOCAL_ALLOCS.with(|c| c.set(0));
    WINDOW_OPEN.with(|w| w.set(true));
}

fn end_window() -> usize {
    WINDOW_OPEN.with(|w| w.set(false));
    LOCAL_ALLOCS.with(|c| c.get())
}

const CLASS: u16 = 0x0F0F;
const RAIL: RailAxis = RailAxis::Taxonomy;

fn data(sub: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(sub)
}

fn decls() -> Epi5Declarations {
    let mut d = Epi5Declarations::new();
    d.declare(CLASS, RAIL, Epi5Reading::default());
    d
}

fn certs(name: &str) -> Vec<Certificate> {
    certificate::open(&data("certificate"), name).expect("census")
}

/// Bits of a position mask, as positions.
fn positions(mask: &[u64]) -> Vec<u32> {
    let mut out = Vec::new();
    for (w, &bits) in mask.iter().enumerate() {
        for b in 0..64 {
            if bits >> b & 1 == 1 {
                out.push((w * 64 + b) as u32);
            }
        }
    }
    out
}

/// (subject_pos, object_pos) for every CALLS_RESOLVED row — the independent
/// oracle input, read through the public row API only.
fn calls_rows(g: &Codegraph) -> Vec<(u32, u32)> {
    let mut rows = Vec::new();
    for r in 0..g.rows() {
        if g.row_predicate(r) == "CALLS_RESOLVED" {
            rows.push((
                g.pos(g.row_subject(r)).expect("subject resolves"),
                g.pos(g.row_object(r)).expect("object resolves"),
            ));
        }
    }
    rows
}

#[test]
fn native_precursor_certified_restriction_over_join_column() {
    let mut g = Codegraph::open(&data("certificate_store/main")).expect("store");
    g.attach_certificates(certs("kaf1_main")).expect("attach");

    // --- the authority projection C ---
    let certified_mask = g
        .certified(&decls(), CLASS, RAIL, 0, C::Causes)
        .expect("declared");
    let certified: Vec<u32> = positions(&certified_mask)
        .into_iter()
        .filter(|&p| g.symbol(p).is_some())
        .collect();
    assert_eq!(certified.len(), 4, "KAF-1 fixture: four Causes writers");

    // --- the oracle, before any cube work ---
    let rows = calls_rows(&g);
    let subjects: BTreeSet<u32> = rows.iter().map(|&(s, _)| s).collect();
    let oracle_multiplicity: BTreeMap<u32, i64> =
        rows.iter().fold(BTreeMap::new(), |mut m, &(s, _)| {
            *m.entry(s).or_insert(0) += 1;
            m
        });
    let oracle_pos_wise: BTreeMap<u32, i64> = certified
        .iter()
        .map(|&p| (p, oracle_multiplicity.get(&p).copied().unwrap_or(0)))
        .collect();
    let oracle_total: i128 = oracle_pos_wise.values().map(|&c| c as i128).sum();
    assert!(oracle_total > 0, "positive control: oracle sees CALLS rows");

    // --- K: CALLS subjects minus the certified position p* with the
    // largest oracle degree. Both restrictions are now independently
    // falsifiable.
    let p_star = *certified
        .iter()
        .max_by_key(|&&p| oracle_multiplicity.get(&p).copied().unwrap_or(0))
        .expect("a certified position");
    let star_degree = oracle_multiplicity.get(&p_star).copied().unwrap_or(0);
    assert!(
        star_degree > 0,
        "p* must itself carry multiplicity, otherwise K is vacuous"
    );
    let k: Vec<u32> = subjects.iter().copied().filter(|&p| p != p_star).collect();
    let k_full: Vec<u32> = subjects.iter().copied().collect();
    let expected_total = oracle_total - star_degree as i128;

    // --- positive path, measured end to end (window covers composition
    // AND terminals — the complete path) ---
    begin_window();
    let (counts, size, support, stats) = g.precursor_fold(&k, &certified).expect("fold");
    let allocs = end_window();

    let native_total: i128 = counts.iter().map(|&c| c as i128).sum();
    assert_eq!(
        native_total, expected_total,
        "terminal fold equals independent oracle under (K \\ p*) ∩ C"
    );
    assert_eq!(size, native_total, "join_size agrees with bag_count");

    // Position-wise: per-position multiplicity matches the oracle for every
    // certified subject except p*; no other position is admitted.
    for (&p, &want) in &oracle_pos_wise {
        if p == p_star {
            assert_eq!(
                counts.get(p as usize).copied().unwrap_or(0),
                0,
                "p* excluded by K: position {p} must not be admitted"
            );
            continue;
        }
        let got = counts.get(p as usize).copied().unwrap_or(0);
        assert_eq!(
            got, want,
            "position-wise multiplicity at {p} ({})",
            g.symbol(p).expect("symbol")
        );
    }
    let support_pos: BTreeSet<u32> = positions(&support).into_iter().collect();
    let oracle_pos: BTreeSet<u32> = oracle_pos_wise
        .iter()
        .filter(|(&p, &c)| p != p_star && c > 0)
        .map(|(&p, _)| p)
        .collect();
    assert_eq!(
        support_pos, oracle_pos,
        "support admits exactly the oracle's subject positions, position-wise"
    );

    // --- disable control, external side: C replaced by K → all candidates
    // admitted. The certified restriction gates the fold.
    let (ungated_counts, ..) = g.precursor_fold(&k, &k).expect("ungated");
    let ungated: i128 = ungated_counts.iter().map(|&c| c as i128).sum();
    let ungated_oracle: i128 = rows.iter().filter(|&&(s, _)| s != p_star).count() as i128;
    assert_eq!(ungated, ungated_oracle, "ungated fold matches ungated oracle");
    assert!(
        ungated > expected_total,
        "disable control (external): {ungated} > {expected_total} — C gates the fold"
    );

    // --- disable control, internal side: K = all subjects (p* restored).
    // The internal restriction gates the fold too.
    let (kfull_counts, ..) = g.precursor_fold(&k_full, &certified).expect("full K");
    let kfull: i128 = kfull_counts.iter().map(|&c| c as i128).sum();
    assert_eq!(
        kfull, oracle_total,
        "full-K fold matches the full oracle ({} rows)",
        rows.len()
    );
    assert!(
        kfull > expected_total,
        "disable control (internal): {kfull} > {expected_total} — K gates the fold"
    );

    // --- empty admitted population is NOT an authority refusal ---
    let empty: Vec<u32> = Vec::new();
    let (empty_counts, empty_size, ..) = g.precursor_fold(&k_full, &empty).expect("empty");
    assert!(
        empty_counts.iter().all(|&c| c == 0) && empty_size == 0,
        "empty admitted population folds to zero rows — a valid answer, not a refusal"
    );

    // --- execution-time refusal: a view minted by a DIFFERENT resident
    // cube is refused at the terminal (ForeignView), not silently answered.
    let mut other = Codegraph::open(&data("certificate_store/main")).expect("store");
    let foreign_view = {
        let calls = other.cube_mut().scan(CALLS).expect("scan");
        let node = other.cube_mut().scan(NODE).expect("scan");
        other.cube_mut().join(node, 0, calls, 0).expect("join")
    };
    let refused = g.cube().bag_count(g.table(), foreign_view);
    assert!(
        matches!(refused, Err(CubeRefusal::ForeignView)),
        "foreign cube's view is refused at execution time: {refused:?}"
    );

    // --- wrong basis: independently declared basis, identical reading,
    // projects the SAME positions. UNBOUND axis, named not bridged (#2323).
    let mut other_decls = Epi5Declarations::new();
    other_decls.declare(0xBEEF, RAIL, Epi5Reading::default());
    let other_mask = g
        .certified(&other_decls, 0xBEEF, RAIL, 0, C::Causes)
        .expect("readable under second basis");
    let other: Vec<u32> = positions(&other_mask)
        .into_iter()
        .filter(|&p| g.symbol(p).is_some())
        .collect();
    assert_eq!(other, certified, "same bits, different basis — UNBOUND named");

    // --- workload of the complete positive path, reported as measured ---
    assert_eq!(
        stats.rows_materialized, 0,
        "no rows materialized (Cube egress counters)"
    );
    assert!(stats.programs > 0, "native programs ran ({})", stats.programs);
    println!(
        "positive path: programs={}, allocs_in_window={allocs}",
        stats.programs
    );
    println!(
        "oracle total={oracle_total}, gated={expected_total} (p*={p_star}, degree={star_degree})"
    );
    println!("ungated={ungated}, full-K={kfull}, empty=0, foreign view refused");
    println!("support == oracle positions: {}", support_pos == oracle_pos);
}
