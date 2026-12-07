//! EXO-548 KAF-1 witness: certified reuse of an already verified derivation,
//! without repeated deliberation. Test-only correction of draft PR #2322
//! against the EXO-548 source review (GPT:gpt-ada-01/20261207-exo548-review-
//! d18d3397). Increment 3 of 2026-12-07 is historical evidence, not the
//! accepted result.
//!
//! Read-only research, test-only. No production API changes, no new register,
//! no resolver invocation in the certified reuse arm, no manufactured F/C.
//!
//! Measurement contract (review finding 3): the allocation counter is
//! process-global, so the measured numbers are produced under
//! `RUST_TEST_THREADS=1` (serial execution within this test binary):
//!
//! ```sh
//! RUST_TEST_THREADS=1 cargo test -p lance-graph-codegraph \
//!     --test exo548_kaf1_witness -- --nocapture
//! ```
//!
//! Arms, per the EXO-548 operator authorization (2026-12-07):
//!   A — existing derivation discovery and verification: a per-position,
//!       per-certificate EPI5 entailment scan over the position space,
//!       repeated per query.
//!   B — certified reuse: attach once, build the `Codegraph::certified` mask
//!       once (prep), then answer every query by native execution through
//!       mask-risc with the caller-owned mask borrowed as a plane (hot loop,
//!       prepared scratch reused, measured separately).
//!   C — stale or changed authority: wrong-revision refusal by the existing
//!       fence, refresh clearing forcing renewed verification, wrong-basis
//!       refusal by EPI5 declaration authority, and the strengthened
//!       retained-authority gate (revision digest + live mask currency;
//!       the declaration-basis axis is pinned UNBOUND below).
//!
//! Dimensional authority (review finding 2) — reconciled with the original
//! design (Ada Cognitive Fabric proposal, p.17 fig. B2b, "The Bag as a
//! Thinking Object"; recorded on EXO-548 2026-12-08): the certified mask
//! is `select()` — a restriction operator over ONE bag bound to ONE
//! coordinate space, never a bridge between two spaces. Accordingly, the
//! executable equivalence table is the experiment's bag, declared over the
//! native Codegraph position space: row p is data at position p, and
//! `materialize_rows` selects rows in that same coordinate space. An
//! external mask-to-mask mapping would be an undeclared join() and is
//! refused. NAMED REFUSAL: no existing native binding maps certified writer
//! positions to thought-git data ordinals; the #2160 method/ordinal/frame
//! binding is not present on the codegraph surfaces. In-situ
//! `ThoughtTables::diff_generated` remains a target — it would execute
//! inside the thought-git bag, where the derivation's own coordinates live
//! — not a demonstrated connection. This test claims algebraic equivalence
//! by restriction within one bound space, nothing more.
//!
//! Fixture: the KAF-1 census certificates (`.claude/probes/2026-11-29-kaf1-
//! discovery`, PR #2237) and the ruff_charon store artifacts under
//! `tests/data/certificate_store`, exactly as the existing certificate_store
//! tests consume them. Nothing is minted.

use std::alloc::{GlobalAlloc, Layout, System};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use lance_graph_codegraph::certificate::{self, Certificate};
use lance_graph_codegraph::certificate_store::Revision;
use lance_graph_codegraph::Codegraph;
use lance_graph_contract::epistemic_state5::{
    Certification3 as C, Epi5Declarations, Epi5Reading,
};
use lance_graph_contract::rail_geometry::RailAxis;
use lance_graph_mask_risc::{execute, materialize_rows, Planes, Program, Scratch, Terminal, Value};

/// Test-only allocation counter: the witness measures what certified reuse
/// avoids, it does not optimize for it. Process-global by construction; the
/// documented measurement command runs serially (`RUST_TEST_THREADS=1`).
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
const ALT_CLASS: u16 = 0x0F11;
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

/// A second declaration basis with an IDENTICAL reading: used by the
/// same-bits/different-basis negative control. Equal masks under two bases
/// must not authorize each other.
fn alt_decls() -> Epi5Declarations {
    let mut d = Epi5Declarations::new();
    d.declare(ALT_CLASS, RAIL, Epi5Reading::default());
    d
}

fn certs(name: &str) -> Vec<Certificate> {
    certificate::open(&data("certificate"), name).expect("census")
}

/// Names of every position a mask admits — each set bit must resolve to a
/// live symbol through the existing `Codegraph::symbol` projection.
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

/// Arm A, one query: the existing discovery-and-verification path. Scans
/// the POSITION space (not the relation-row count) and, for every position
/// holding a certificate, re-reads that certificate's epistemic state
/// through the declarations — the derivation's standing is verified again.
/// The census file itself is parsed once by `certs` outside the measured
/// region; this arm does NOT re-parse it.
fn discover_and_verify(g: &Codegraph) -> Vec<String> {
    let d = decls();
    let mut admitted = Vec::new();
    for p in 0..g.words() * 64 {
        if g.symbol(p as u32).is_none() {
            continue;
        }
        for c in g.certificates_at(p as u32) {
            let (lane, state) =
                certificate::read(&d, CLASS, RAIL, c.edge).expect("declared");
            if lane == 0 && state.certification().entails(C::Causes) {
                admitted.push(g.symbol(p as u32).expect("symbol").to_string());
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

    // Arm A: existing discovery + verification, measured over 64 ACTUAL
    // repeated queries (not one call multiplied). Everything each query
    // does — position-space scan, per-certificate declaration read — is
    // enclosed by the counter.
    const QUERIES: usize = 64;
    take_allocs();
    let mut arm_a = Vec::new();
    for _ in 0..QUERIES {
        arm_a.push(discover_and_verify(&g));
    }
    let arm_a_allocs = take_allocs();
    for a in &arm_a[1..] {
        assert_eq!(*a, arm_a[0], "discovery is deterministic per query");
    }

    // Arm B, prep phase (enclosed): build the mask once, then assemble the
    // execution substrate — program, planes over the position space, and
    // the scratch buffer every hot query reuses.
    take_allocs();
    let mask = g
        .certified(&decls(), CLASS, RAIL, 0, C::Causes)
        .expect("declared");
    let program = Program::new(
        Vec::new(),
        Terminal::Count {
            mask: lance_graph_mask_risc::Operand::Plane(0),
        },
    );
    let n_positions = mask.len() * 64;
    let planes = Planes {
        n_rows: n_positions,
        masks: &[mask.as_slice()],
        lanes: &[],
    };
    let mut scratch = Scratch::for_program(&program, n_positions).expect("scratch");
    let prep_allocs = take_allocs();
    assert_eq!(mask.len(), g.words(), "mask spans the position space");

    // Arm B, hot phase (enclosed): 64 actual queries, each a native
    // execution borrowing the caller-owned mask. Prepared scratch is
    // reused; a correct reuse arm allocates nothing here.
    for _ in 0..QUERIES {
        let got = execute(&program, &planes, &mut scratch, None).expect("reuse query");
        let Value::Count(n) = got else {
            panic!("Count returned {got:?}");
        };
        assert_eq!(n, arm_a[0].len(), "reuse count == verified writers");
    }
    let hot_allocs = take_allocs();
    let arm_b = names(&g, planes.masks[0]);

    // Independent result equivalence: the reuse arm derives exactly the
    // writers the discovery arm verified, per query.
    assert_eq!(arm_b, arm_a[0]);
    assert!(
        prep_allocs + hot_allocs < arm_a_allocs,
        "reuse costs {prep_allocs} (prep) + {hot_allocs} (hot, {QUERIES} \
         queries) where the discovery arm costs {arm_a_allocs} for the same \
         {QUERIES} queries"
    );
    assert_eq!(
        hot_allocs, 0,
        "hot reuse must not allocate; if this fires under a parallel test \
         run, use the documented serial command"
    );
    eprintln!(
        "EXO-548 witness (serial): A {QUERIES} discovery queries = \
         {arm_a_allocs} allocs; B = {prep_allocs} prep + {hot_allocs} hot; \
         verified writers = {}",
        arm_a[0].len()
    );
}

#[test]
fn kaf1_reuse_beats_the_fair_control() {
    // Fair control: certificates attached once (no census re-parse), but
    // `Codegraph::certified` called per query — the mask is rebuilt every
    // time, exactly what the reuse arm avoids. The reuse arm must beat
    // THIS, not just the re-scan arm. Prep and hot phases are measured
    // separately, as in the main witness.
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
    take_allocs();
    for _ in 0..QUERIES {
        let n = mask.iter().map(|w| w.count_ones() as usize).sum::<usize>();
        assert_eq!(n, 4);
    }
    let reuse_hot = take_allocs();
    assert!(
        reuse_prep + reuse_hot < control_allocs,
        "reuse ({reuse_prep} prep + {reuse_hot} hot) must beat the \
         per-query-mask control ({control_allocs} for {QUERIES} queries)"
    );
    eprintln!(
        "EXO-548 fair control (serial): per-query certified() = \
         {control_allocs} allocs; reuse = {reuse_prep} prep + {reuse_hot} hot"
    );
}

#[test]
fn kaf1_certified_equivalence_gates_the_cheap_operation() {
    // Review findings 1 + 2, corrected witness.
    //
    // GATED EXECUTION (finding 1): the certified mask genuinely selects the
    // operation per row. Admitted positions execute the cheap operation of
    // the KAF-1 base-cancellation equivalence
    //     (B ^ Da) == (B ^ Db)  <=>  Da == Db
    // (compare deltas directly); every other position executes the full
    // derivation (apply both deltas to the base, compare heads). The
    // executed-operation counters increment INSIDE each branch — the
    // avoided computation is measured from what actually ran, never
    // post-hoc arithmetic. A separate ungated baseline runs the full
    // derivation everywhere.
    //
    // DIMENSIONAL AUTHORITY (finding 2): the data table is indexed by the
    // native Codegraph position ordinal — row p is data at position p, and
    // the table's row count IS the position space the mask spans. The
    // admitted-row set comes from `materialize_rows(&certified,
    // n_positions)`: mask bits and row indices live in one coordinate
    // system, and every admitted index resolves through the existing
    // `Codegraph::symbol` projection. NAMED REFUSAL, stated rather than
    // bridged: no existing native binding maps certified writer positions
    // to thought-git data ordinals (the #2160 method/ordinal/frame binding
    // is not present on the codegraph surfaces), so this test claims
    // algebraic equivalence co-addressed in the position space — in-situ
    // `ThoughtTables::diff_generated` remains a target, not a demonstrated
    // connection.
    //
    // INDEPENDENT ORACLE: a scalar per-u64 reference loop, computed
    // separately from both U64x8 arms, decides every row's outcome; both
    // arms must agree with it row for row.
    use ndarray::simd::U64x8;

    const LANES: usize = 64; // 512-byte rows, one U64x8 block group
    const U64_PER_BLOCK: usize = 8;
    const BLOCKS: usize = LANES / U64_PER_BLOCK;

    // The admission substrate, in its own coordinate space.
    let mut g = Codegraph::open(&data("certificate_store/main")).expect("store");
    g.attach_certificates(certs("kaf1_main")).expect("attach");
    let certified = g
        .certified(&decls(), CLASS, RAIL, 0, C::Causes)
        .expect("declared");
    let n_positions = certified.len() * 64;

    // Dimensional authority: each admitted index is a live position.
    let admitted = materialize_rows(&certified, n_positions);
    assert!(!admitted.is_empty(), "positive control: something is admitted");
    assert!(
        admitted.len() < n_positions,
        "negative control exists: some positions are NOT admitted \
         ({} of {n_positions})",
        admitted.len()
    );
    for &p in &admitted {
        assert!(
            g.symbol(p as u32).is_some(),
            "admitted index {p} resolves to a live position"
        );
    }

    // Deterministic data at EVERY position, xorshift-seeded per position
    // so no row is special-cased.
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let mut base = vec![[0u64; LANES]; n_positions];
    let mut da = vec![[0u64; LANES]; n_positions];
    let mut db = vec![[0u64; LANES]; n_positions];
    for p in 0..n_positions {
        for l in 0..LANES {
            base[p][l] = next();
            da[p][l] = if next() % 4 == 0 { next() } else { 0 };
            db[p][l] = if next() % 8 == 0 { next() } else { da[p][l] };
        }
    }

    let lane = |row: &[u64; LANES], l: usize| -> U64x8 {
        U64x8::from_slice(&row[l * U64_PER_BLOCK..(l + 1) * U64_PER_BLOCK])
    };

    // ---- Gated arm: the certified mask selects the operation per row ----
    let mut gated_full_ops = 0usize;
    let mut gated_cheap_ops = 0usize;
    let mut gated = vec![false; n_positions];
    for p in 0..n_positions {
        if admitted.contains(&p) {
            // Cheap operation: compare deltas directly.
            let mut cheap = false;
            for l in 0..BLOCKS {
                let d = lane(&da[p], l) ^ lane(&db[p], l);
                gated_cheap_ops += 1;
                cheap |= d != U64x8::splat(0);
            }
            gated[p] = cheap;
        } else {
            // Full derivation: apply both deltas to the base, compare heads.
            let mut full = false;
            for l in 0..BLOCKS {
                let head_a = lane(&base[p], l) ^ lane(&da[p], l);
                let head_b = lane(&base[p], l) ^ lane(&db[p], l);
                gated_full_ops += 2;
                full |= head_a != head_b;
            }
            gated[p] = full;
        }
    }
    let gated_ops = gated_full_ops + gated_cheap_ops;

    // ---- Ungated baseline: full derivation everywhere ----
    let mut baseline_ops = 0usize;
    let mut baseline = vec![false; n_positions];
    for p in 0..n_positions {
        let mut full = false;
        for l in 0..BLOCKS {
            let head_a = lane(&base[p], l) ^ lane(&da[p], l);
            let head_b = lane(&base[p], l) ^ lane(&db[p], l);
            baseline_ops += 2;
            full |= head_a != head_b;
        }
        baseline[p] = full;
    }

    // ---- Independent scalar oracle ----
    let mut oracle = vec![false; n_positions];
    for p in 0..n_positions {
        let mut o = false;
        for l in 0..LANES {
            o |= da[p][l] != db[p][l];
        }
        oracle[p] = o;
    }

    // All three must agree row for row.
    assert_eq!(gated, baseline, "gated outcomes == ungated baseline");
    assert_eq!(gated, oracle, "gated outcomes == independent scalar oracle");
    assert_eq!(baseline, oracle, "baseline == independent scalar oracle");
    // Both branches of the gate were actually exercised (controls).
    assert!(gated_cheap_ops > 0, "admitted rows ran the cheap operation");
    assert!(gated_full_ops > 0, "non-admitted rows ran the full derivation");
    // Avoided computation, counted from what ran:
    //   baseline 2·BLOCKS/row  vs  gated (1 cheap block on admitted rows,
    //   2 full blocks elsewhere)  ⇒  exactly admitted.len()·BLOCKS avoided.
    assert!(
        gated_ops < baseline_ops,
        "gated arm executed {gated_ops} lane-xor blocks vs ungated \
         baseline {baseline_ops}"
    );
    assert_eq!(
        baseline_ops - gated_ops,
        admitted.len() * BLOCKS,
        "avoided blocks == one xor block per admitted row, counted from \
         executed operations"
    );
    eprintln!(
        "EXO-548 gated execution: baseline = {baseline_ops} lane-xor blocks; \
         gated = {gated_ops} ({} full + {} cheap); avoided = {} on {} \
         admitted rows; oracle agreement = {n_positions}/{n_positions}",
        gated_full_ops,
        gated_cheap_ops,
        baseline_ops - gated_ops,
        admitted.len()
    );
}

#[test]
fn kaf1_retained_authority_binds_digest_and_currency() {
    // Review finding 4, corrected witness. A RETAINED authority record must
    // not authorize execution after its graph revision or declaration basis
    // goes stale. The gate binds the native axes — never mask bits alone:
    //
    //   1. frame/revision: `certificate_store::Revision::read(dir, krate)`
    //      is existing, source-backed admission — the FNV-1a digest the
    //      crate's `files.tsv` records. It is public and needs no wrapper.
    //   2. currency: the mask recomputed LIVE under the recorded basis and
    //      compared bitwise with the retained one.
    //
    // NAMED UNBOUND (pinned below as a fact, not assumed): the declaration
    // BASIS axis is caller-side at this seam — `Epi5Reading` carries only
    // the generation, projection is total for V1, no declaration registry
    // exists here, and no Slot-generation accessor exists anywhere on these
    // surfaces (W-arm labels are not live Slot generations, per the EXO-548
    // source findings). The witness records the basis as metadata and
    // claims no binding for it; no durable identity, witness lane or
    // wrapper is invented to fake one.
    let dir = std::env::temp_dir().join(format!(
        "cg-exo548-{}-retained3",
        std::process::id()
    ));
    copy_dir(&data("certificate_store/main"), &dir);
    let mut g = Codegraph::open(&dir).expect("store");
    g.attach_certificates(certs("kaf1_main")).expect("attach");
    let mask = g
        .certified(&decls(), CLASS, RAIL, 0, C::Causes)
        .expect("declared");
    assert_eq!(mask.iter().map(|w| w.count_ones() as usize).sum::<usize>(), 4);

    // The retained authority record: digest and mask are captured natively;
    // the basis is recorded as metadata (UNBOUND axis, pinned below).
    let retained_digest = Revision::read(&dir, KRATE)
        .expect("revision read")
        .expect("store records a revision")
        .digest;
    let retained = Authority {
        digest: retained_digest,
        class: CLASS,
        rail: RAIL,
        mask: mask.clone(),
    };

    // The gate: every axis must still hold against LIVE native state.
    let gate = |g: &Codegraph, dir: &Path, a: &Authority| -> bool {
        let digest_now = Revision::read(dir, KRATE)
            .expect("revision read")
            .map(|r| r.digest);
        let mut d = Epi5Declarations::new();
        d.declare(a.class, a.rail, Epi5Reading::default());
        let mask_now = g.certified(&d, a.class, a.rail, 0, C::Causes).ok();
        digest_now == Some(a.digest) && mask_now.as_deref() == Some(a.mask.as_slice())
    };
    assert!(gate(&g, &dir, &retained), "fresh record authorizes");

    // LIMIT, PINNED (review finding 4, same-bits control): two classes
    // declared with identical V1 readings produce bit-identical masks, and
    // NOTHING at this seam can tell the bases apart — `Epi5Reading` carries
    // only the generation, projection is total for V1, and the class id is
    // caller-supplied at query time. The declaration-basis axis is therefore
    // NAMED UNBOUND at the Codegraph::certified seam: no declaration
    // registry exists here to bind against, and this witness invents none
    // (no durable identity, no witness lane, no wrapper). A consumer must
    // treat (basis identity, mask) as the admission pair; the restriction
    // contract belongs to the owner that holds declaration authority.
    let mask_alt = g
        .certified(&alt_decls(), ALT_CLASS, RAIL, 0, C::Causes)
        .expect("alt declared");
    assert_eq!(mask_alt, mask, "pinned: identical readings, identical bits");
    assert_ne!(ALT_CLASS, retained.class);
    let impostor = Authority {
        digest: retained.digest,
        class: ALT_CLASS,
        rail: RAIL,
        mask: mask_alt.clone(),
    };
    // Bits and digest alone cannot refuse the impostor — the gate's mask
    // axis is BY CONSTRUCTION self-consistent under the recorded basis.
    // This is the pinned fact that forces basis authority OUT of the mask.
    let bits_and_digest_only =
        Revision::read(&dir, KRATE).ok().flatten().map(|r| r.digest) == Some(impostor.digest)
            && mask_alt == retained.mask;
    assert!(
        bits_and_digest_only,
        "control: bits+digest alone cannot distinguish the basis — \
         the refusal must come from basis authority, which is unbound here"
    );

    // NEGATIVE CONTROL (b): the revision axis is live. The two fixture
    // revisions carry different native digests, so a retained record cannot
    // survive a committed refresh even where a mask still names positions.
    let dir_b = std::env::temp_dir().join(format!(
        "cg-exo548-{}-reva",
        std::process::id()
    ));
    copy_dir(&data("certificate_store/18cdd8c"), &dir_b);
    let digest_b = Revision::read(&dir_b, KRATE)
        .expect("revision read")
        .expect("revision")
        .digest;
    assert_ne!(
        digest_b, retained.digest,
        "the native digest axis distinguishes the fixture revisions"
    );

    // The graph moves to the other revision; the commit clears what was
    // placed (today's boundary, recorded as the selective-invalidation gap).
    copy_dir(&data("certificate_store/18cdd8c"), &dir);
    g.refresh_crate(&dir, KRATE).expect("refresh");
    assert!(
        !gate(&g, &dir, &retained),
        "retained record fails after the revision changes"
    );
    // No stale bit survives as current.
    let mut d = Epi5Declarations::new();
    d.declare(CLASS, RAIL, Epi5Reading::default());
    let now = g
        .certified(&d, CLASS, RAIL, 0, C::Open)
        .expect("declared");
    for w in 0..retained.mask.len() {
        assert_eq!(
            retained.mask[w] & now[w],
            0,
            "no stale bit survives as current"
        );
    }
    // The refreshed graph's own census re-places under the new digest:
    // authority is re-established natively, not carried over.
    let a = g.attach_certificates(certs("kaf1_18cdd8c")).expect("attach");
    assert_eq!(a.placed, 6);
    let renewed = Authority {
        digest: digest_b,
        class: CLASS,
        rail: RAIL,
        mask: g
            .certified(&d, CLASS, RAIL, 0, C::Causes)
            .expect("declared"),
    };
    assert_eq!(
        renewed.mask.iter().map(|w| w.count_ones() as usize).sum::<usize>(),
        4
    );
    assert!(gate(&g, &dir, &renewed), "renewed record authorizes");
}

struct Authority {
    digest: u64,
    class: u16,
    rail: RailAxis,
    mask: Vec<u64>,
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
    let dir = std::env::temp_dir().join(format!(
        "cg-exo548-{}-refresh",
        std::process::id()
    ));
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
