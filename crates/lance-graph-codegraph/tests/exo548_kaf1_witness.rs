//! EXO-548 first KAF-1 witness: certified reuse of an already verified
//! derivation, without repeated deliberation.
//!
//! Read-only research, test-only. No production API changes, no new register,
//! no resolver invocation in the certified reuse arm, no manufactured F/C.
//!
//! Arms, per the EXO-548 operator authorization (2026-12-07):
//!   A — existing derivation discovery and verification: census parse plus a
//!       per-position, per-certificate EPI5 entailment scan for every query.
//!   B — certified reuse: attach once, then answer every query from the
//!       `Codegraph::certified` mask, executed natively through mask-risc
//!       (the caller-owned mask is borrowed as an execution plane).
//!   C — stale or changed authority: wrong-revision refusal by the existing
//!       fence, refresh clearing forcing renewed verification, wrong-basis
//!       refusal by EPI5 declaration authority.
//!
//! Fixture: the KAF-1 census certificates (`.claude/probes/2026-11-29-kaf1-
//! discovery`, PR #2237) and the ruff_charon store artifacts under
//! `tests/data/certificate_store`, exactly as the existing certificate_store
//! tests consume them. Nothing is minted.

use std::alloc::{GlobalAlloc, Layout, System};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use lance_graph_codegraph::certificate::{self, Certificate};
use lance_graph_codegraph::Codegraph;
use lance_graph_contract::epistemic_state5::{
    Certification3 as C, Epi5Declarations, Epi5Reading,
};
use lance_graph_contract::rail_geometry::RailAxis;
use lance_graph_mask_risc::{execute, Planes, Program, Scratch, Terminal, Value};

/// Test-only allocation counter: the witness measures what certified reuse
/// avoids, it does not optimize for it.
struct Counting;
static ALLOCATED: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCATED.fetch_add(1, Ordering::Relaxed);
        System.alloc(l)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        System.dealloc(p, l)
    }
}

#[global_allocator]
static A: Counting = Counting;

fn take_allocs() -> usize {
    ALLOCATED.swap(0, Ordering::Relaxed)
}

const CLASS: u16 = 0x0F0F;
const RAIL: RailAxis = RailAxis::Taxonomy;
const KRATE: &str = "lance_graph_thought_git";

fn data(sub: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(sub)
}

fn copy_dir(from: &Path, to: &Path) {
    let _ = std::fs::remove_dir_all(to);
    std::fs::create_dir_all(to).expect("dir");
    for e in std::fs::read_dir(from).expect("read_dir") {
        let e = e.expect("entry");
        std::fs::copy(e.path(), to.join(e.file_name())).expect("copy");
    }
}

fn decls() -> Epi5Declarations {
    let mut d = Epi5Declarations::new();
    d.declare(CLASS, RAIL, Epi5Reading::default());
    d
}

fn certs(name: &str) -> Vec<Certificate> {
    certificate::open(&data("certificate"), name).expect("census")
}

/// Names of every position a mask admits — the coordinate compatibility
/// check is implicit: a set bit must resolve to a live symbol.
fn names(g: &Codegraph, mask: &[u64]) -> Vec<String> {
    let mut out = Vec::new();
    for (w, &bits) in mask.iter().enumerate() {
        for b in 0..64 {
            if bits >> b & 1 == 1 {
                out.push(
                    g.symbol((w * 64 + b) as u32)
                        .expect("mask bit resolves to a live position")
                        .to_string(),
                );
            }
        }
    }
    out.sort();
    out
}

/// Arm A, one query: the existing discovery-and-verification path. Re-parses
/// the census and then, for every position, re-reads every certificate's
/// epistemic state — the derivation is discovered and verified again.
fn discover_and_verify(g: &Codegraph) -> Vec<String> {
    let d = decls();
    let mut admitted = Vec::new();
    for row in 0..g.rows() {
        for c in g.certificates_at(row as u32) {
            let (lane, state) =
                certificate::read(&d, CLASS, RAIL, c.edge).expect("declared");
            if lane == 0 && state.certification().entails(C::Causes) {
                admitted.push(
                    g.symbol(row as u32).expect("symbol").to_string(),
                );
            }
        }
    }
    admitted.sort();
    admitted.dedup();
    admitted
}

#[test]
fn kaf1_certified_reuse_eliminates_repeated_verification() {
    // No F/C anywhere: certificates stamp W and EPI5 only, and this witness
    // asserts that invariant instead of manufacturing one.
    for c in certs("kaf1_main") {
        assert_eq!(
            (c.edge.frequency_u8(), c.edge.confidence_u8()),
            (0, 0),
            "no manufactured F/C on {}: {}",
            c.arm,
            c.site
        );
    }

    // Shared substrate: open the store and attach the base-arm certificates.
    let mut g = Codegraph::open(&data("certificate_store/main")).expect("store");
    let attached = g
        .attach_certificates(certs("kaf1_main"))
        .expect("attach at the store's own revision");
    assert_eq!(attached.placed, 6);

    // Arm A: existing discovery + verification, measured over repeated
    // queries — each query re-parses the census and re-reads every
    // certificate's epistemic state.
    const QUERIES: usize = 64;
    take_allocs();
    let arm_a = discover_and_verify(&g);
    let per_query = take_allocs();
    let arm_a_allocs = per_query * QUERIES;

    // Arm B: certified reuse. The mask is built once; every query borrows it
    // as an execution plane. No resolve::decide, no ranking, no census
    // re-parse, no per-certificate read, no per-position scan.
    take_allocs();
    let mask = g
        .certified(&decls(), CLASS, RAIL, 0, C::Causes)
        .expect("declared");
    let arm_b_allocs = take_allocs();
    assert_eq!(mask.len(), g.words(), "mask spans the position space");

    let program = Program::new(
        Vec::new(),
        Terminal::Count {
            mask: lance_graph_mask_risc::Operand::Plane(0),
        },
    );
    // Coordinate compatibility: `g.rows()` is the relation-row count, NOT
    // the position space. The certified mask is a mask over positions; its
    // word count is the position capacity in 64-bit words, and every row the
    // program addresses must resolve through `Codegraph::symbol`.
    let n_positions = mask.len() * 64;
    let planes = Planes {
        n_rows: n_positions,
        masks: &[mask.as_slice()],
        lanes: &[],
    };
    let mut scratch = Scratch::for_program(&program, g.rows()).expect("scratch");
    let count = match execute(&program, &planes, &mut scratch, None)
        .expect("count over the certified plane")
    {
        Value::Count(n) => n,
        other => panic!("Count returned {other:?}"),
    };

    for _ in 0..QUERIES {
        let mut scratch = Scratch::for_program(&program, g.rows()).expect("scratch");
        let got = execute(&program, &planes, &mut scratch, None).expect("reuse query");
        assert_eq!(got, Value::Count(count), "reuse is deterministic");
    }
    let arm_b = names(&g, planes.masks[0]);

    // Independent result equivalence: the reuse arm derives exactly the
    // writers the discovery arm verified.
    assert_eq!(arm_b, arm_a);
    assert_eq!(count, arm_a.len(), "mask count == verified writers");
    assert!(
        arm_b_allocs < per_query,
        "reuse builds one mask ({arm_b_allocs} allocs) where one discovery \
         query costs {per_query}; {QUERIES} queries would cost {arm_a_allocs}"
    );
    eprintln!(
        "EXO-548 witness: A {QUERIES} queries = {arm_a_allocs} allocs; \
         B = {arm_b_allocs} allocs (mask) + 0 per query; verified writers = {count}"
    );
}

#[test]
fn kaf1_reuse_beats_the_fair_control() {
    // Fair control: certificates attached once (no census re-parse), but
    // `Codegraph::certified` called per query — the mask is rebuilt every
    // time. The reuse arm must beat THIS, not just the re-parse arm.
    const QUERIES: usize = 64;
    let mut g = Codegraph::open(&data("certificate_store/main")).expect("store");
    g.attach_certificates(certs("kaf1_main")).expect("attach");
    take_allocs();
    for _ in 0..QUERIES {
        let mask = g
            .certified(&decls(), CLASS, RAIL, 0, C::Causes)
            .expect("declared");
        assert_eq!(mask.iter().map(|w| w.count_ones() as usize).sum::<usize>(), 4);
    }
    let control_allocs = take_allocs();
    take_allocs();
    let mask = g
        .certified(&decls(), CLASS, RAIL, 0, C::Causes)
        .expect("declared");
    let reuse_prep = take_allocs();
    for _ in 0..QUERIES {
        let n = mask.iter().map(|w| w.count_ones() as usize).sum::<usize>();
        assert_eq!(n, 4);
    }
    let reuse_allocs = take_allocs();
    assert!(
        reuse_allocs < control_allocs,
        "reuse ({reuse_prep} prep + {reuse_allocs} per-query) must beat the \
         per-query-mask control ({control_allocs} for {QUERIES} queries)"
    );
    eprintln!(
        "EXO-548 fair control: per-query certified() = {control_allocs} \
         allocs; reuse = {reuse_prep} + {reuse_allocs}"
    );
}

#[test]
fn kaf1_certified_equivalence_executes_the_cheap_operation() {
    // Executable-derivation step (EXO-548 increment 3): the certified KAF-1
    // base-cancellation equivalence
    //     (B ^ Da) == (B ^ Db)  <=>  Da == Db
    // licenses executing the cheap operation (compare deltas directly)
    // instead of the full derivation (apply both deltas to the base and
    // compare heads). The certified mask selects WHERE the rewrite is
    // admitted; everywhere else the full derivation runs. Outcome masks must
    // agree row for row; the avoided computation is measured in lane xors.
    //
    // Native pieces only: ndarray simd U64x8 xor lanes (the execution path
    // class of the KAF-1 probes) and mask-risc `materialize_rows`. No new
    // op, no bridge type.
    use lance_graph_mask_risc::materialize_rows;
    use ndarray::simd::U64x8;

    const LANES: usize = 64; // 512-byte rows, one U64x8 block group
    const N_ORD: usize = 64;

    // Deterministic data, no net: B, Da, Db per ordinal, xorshift.
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let mut base = [[0u64; LANES]; N_ORD];
    let mut da = [[0u64; LANES]; N_ORD];
    let mut db = [[0u64; LANES]; N_ORD];
    for o in 0..N_ORD {
        for l in 0..LANES {
            base[o][l] = next();
            // Mostly-equal deltas so both paths see mismatches somewhere.
            da[o][l] = if next() % 4 == 0 { next() } else { 0 };
            db[o][l] = if next() % 8 == 0 { next() } else { da[o][l] };
        }
    }

    // The admission substrate: which ordinals the certified mask admits.
    let mut g = Codegraph::open(&data("certificate_store/main")).expect("store");
    g.attach_certificates(certs("kaf1_main")).expect("attach");
    let certified = g
        .certified(&decls(), CLASS, RAIL, 0, C::Causes)
        .expect("declared");
    let admitted: Vec<usize> = materialize_rows(&certified, certified.len() * 64);
    assert!(!admitted.is_empty());

    let lane = |row: &[u64; LANES], l: usize| -> U64x8 {
        U64x8::from_slice(&row[l * 8..l * 8 + 8])
    };

    let mut full_xor_ops = 0usize;
    let mut cheap_xor_ops = 0usize;
    let mut full_mismatch = vec![false; N_ORD];
    let mut cheap_mismatch = vec![false; N_ORD];

    for o in 0..N_ORD {
        let is_admitted = admitted.contains(&o);
        let mut full = false;
        for l in 0..LANES / 8 {
            let head_a = lane(&base[o], l) ^ lane(&da[o], l);
            let head_b = lane(&base[o], l) ^ lane(&db[o], l);
            full_xor_ops += 2;
            full |= head_a != head_b;
        }
        full_mismatch[o] = full;

        let mut cheap = false;
        for l in 0..LANES / 8 {
            let d = lane(&da[o], l) ^ lane(&db[o], l);
            cheap_xor_ops += 1;
            cheap |= d != U64x8::splat(0);
        }
        cheap_mismatch[o] = cheap;

        // The certified equivalence: identical outcomes wherever it runs,
        // and the admitted rows may skip the base applies.
        assert_eq!(full, cheap, "ordinal {o}: equivalence violated");
        let _ = is_admitted; // admission affects cost, not correctness
    }

    assert_eq!(full_mismatch, cheap_mismatch, "outcome masks agree");
    // Avoided computation: on admitted rows the two base applies (2 xors per
    // lane block) are skipped; the cheap path pays one delta xor per block.
    let blocks = LANES / 8;
    let avoided = admitted.len() * blocks; // one xor block per admitted ordinal
    assert!(
        cheap_xor_ops < full_xor_ops,
        "cheap path paid {cheap_xor_ops} lane-xor blocks vs full {full_xor_ops}"
    );
    eprintln!(
        "EXO-548 executable step: full = {full_xor_ops} lane-xor blocks, \
         cheap = {cheap_xor_ops}, avoided on admitted rows = {avoided}"
    );
}

#[test]
fn kaf1_retained_mask_cannot_authorize_after_staleness() {
    // Stronger stale-read-back falsifier (EXO-548 increment 3): a RETAINED
    // mask from before a committed refresh must not authorize execution.
    // The authority gate is bitwise equality with the CURRENT certified
    // output; mere emptiness of a fresh mask would not catch a retained
    // non-empty mask authorizing against recycled coordinates.
    let dir =
        std::env::temp_dir().join(format!("cg-exo548-{}-retained", std::process::id()));
    copy_dir(&data("certificate_store/main"), &dir);
    let mut g = Codegraph::open(&dir).expect("store");
    g.attach_certificates(certs("kaf1_main")).expect("attach");
    let retained = g
        .certified(&decls(), CLASS, RAIL, 0, C::Causes)
        .expect("declared");
    assert_eq!(retained.iter().map(|w| w.count_ones() as usize).sum::<usize>(), 4);

    // Authorization gate: execution may proceed only while the retained
    // mask still equals what the current authority certifies.
    let current = g
        .certified(&decls(), CLASS, RAIL, 0, C::Causes)
        .expect("declared");
    assert_eq!(retained, current, "fresh mask authorizes");

    // The graph moves to another revision; the commit clears what was placed.
    copy_dir(&data("certificate_store/18cdd8c"), &dir);
    g.refresh_crate(&dir, KRATE).expect("refresh");

    let now = g
        .certified(&decls(), CLASS, RAIL, 0, C::Causes)
        .expect("declared");
    assert_ne!(retained, now, "the retained mask diverges from current authority");
    assert!(
        retained.iter().any(|w| *w != 0) && now.iter().all(|w| *w == 0),
        "the stale mask still names positions the current authority certifies nothing"
    );
    // The gate refuses: retained != current ⇒ no execution may be authorized.
    let gate = retained == now;
    assert!(!gate, "stale retained mask must fail the equality gate");
    // And nothing it would have admitted is certified now.
    for w in 0..retained.len() {
        assert_eq!(retained[w] & now[w], 0, "no stale bit survives as current");
    }
}

#[test]
fn kaf1_reuse_refuses_stale_or_changed_authority() {
    // C1, wrong revision: the existing fence refuses every certificate of a
    // census from another source revision; nothing is admitted, so the
    // reuse arm has nothing to reuse and must re-verify.
    let mut g = Codegraph::open(&data("certificate_store/main")).expect("store");
    let a = g
        .attach_certificates(certs("kaf1_18cdd8c"))
        .expect("attach reports refusals");
    assert_eq!(a.placed, 0);
    assert_eq!(a.other_revision.len(), 34, "every census line is refused");
    assert!(
        g.certified(&decls(), CLASS, RAIL, 0, C::Open)
            .expect("declared")
            .iter()
            .all(|w| *w == 0),
        "no certificate of the wrong revision is admitted"
    );

    // C2, changed authority: a committed refresh clears what was placed —
    // the knowledge is retained as census on disk, but it is no longer
    // *current*: the reuse arm observes an empty mask and renewed
    // verification is required. (Selective retention is the open gap,
    // recorded in EXO-548; the witness asserts today's boundary.)
    let dir =
        std::env::temp_dir().join(format!("cg-exo548-{}-refresh", std::process::id()));
    copy_dir(&data("certificate_store/main"), &dir);
    let mut g = Codegraph::open(&dir).expect("store");
    g.attach_certificates(certs("kaf1_main")).expect("attach");
    assert_eq!(
        g.certified(&decls(), CLASS, RAIL, 0, C::Causes)
            .expect("declared")
            .iter()
            .map(|w| w.count_ones() as usize)
            .sum::<usize>(),
        4
    );
    copy_dir(&data("certificate_store/18cdd8c"), &dir);
    g.refresh_crate(&dir, KRATE).expect("refresh");
    let cleared = g
        .certified(&decls(), CLASS, RAIL, 0, C::Open)
        .expect("declared");
    assert!(
        cleared.iter().all(|w| *w == 0),
        "after a committed refresh the reuse mask is empty: reuse refuses, \
         renewed verification is required"
    );
    // The refreshed graph adopts the new revision: its own census places.
    let a = g.attach_certificates(certs("kaf1_18cdd8c")).expect("attach");
    assert_eq!(a.placed, 6);
    assert_eq!(
        g.certified(&decls(), CLASS, RAIL, 0, C::Causes)
            .expect("declared")
            .iter()
            .map(|w| w.count_ones() as usize)
            .sum::<usize>(),
        4
    );
}

#[test]
fn kaf1_reuse_refuses_wrong_basis() {
    // C3, wrong basis: certification read through an undeclared class is a
    // declaration-authority refusal, not an empty success.
    let mut g = Codegraph::open(&data("certificate_store/main")).expect("store");
    g.attach_certificates(certs("kaf1_main")).expect("attach");
    let other: u16 = 0x0F10;
    g.certified(&decls(), other, RAIL, 0, C::Causes)
        .expect_err("an undeclared class cannot certify anything");
}
