//! Verdicts as `CausalEdge64` certificates, over the real KAF-1 census rows
//! (`tests/data/certificate`) and the real Verus rows (`tests/data/proofs`).
//!
//! Every variant is derived at test time from a fixture with an edit whose anchor must occur
//! exactly once, so a variant that no longer applies fails instead of testing the fixture.

use std::fs;
use std::path::{Path, PathBuf};

use causal_edge::edge::CausalEdge64;
use lance_graph_codegraph::certificate::{
    self, certify, read, Certificate, CertificateRefusal, Evidence, Route,
};
use lance_graph_codegraph::proofs::Proofs;
use lance_graph_contract::epistemic_state5::{
    Certification3 as C, Epi5Declarations, Epi5Gen, Epi5ReadError, Epi5Reading, EpistemicState5,
    Topology2 as T,
};
use lance_graph_contract::rail_geometry::RailAxis;

/// A class for the tests only; minting one is OGAR's job.
const CLASS: u16 = 0x0F0F;
const RAIL: RailAxis = RailAxis::Taxonomy;

fn data(sub: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(sub)
}

fn variant(name: &str, file: &str, old: &str, new: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("cg-cert-{}-{name}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("temp dir");
    for entry in fs::read_dir(data("certificate")).expect("fixture") {
        let entry = entry.expect("entry");
        fs::copy(entry.path(), dir.join(entry.file_name())).expect("copy");
    }
    let target = dir.join(file);
    let text = fs::read_to_string(&target).expect("read");
    assert_eq!(text.matches(old).count(), 1, "anchor moved: {old}");
    fs::write(&target, text.replacen(old, new, 1)).expect("write");
    dir
}

fn state(t: T, c: C) -> EpistemicState5 {
    EpistemicState5::new(Epi5Gen::V1, t, c)
}

fn arm<'a>(certs: &'a [Certificate], name: &str) -> Vec<&'a Certificate> {
    certs.iter().filter(|c| c.arm == name).collect()
}

const HOLDS: Evidence = Evidence {
    holds: true,
    route: Route::Lemma,
    preregistered: false,
    oracle_agrees: false,
    intervention: false,
};

#[test]
fn each_rung_needs_the_one_below() {
    let all = Evidence {
        preregistered: true,
        oracle_agrees: true,
        intervention: true,
        ..HOLDS
    };
    let cases = [
        (
            Evidence {
                holds: false,
                ..all
            },
            C::Open,
        ),
        (HOLDS, C::Supports),
        (
            Evidence {
                preregistered: true,
                ..HOLDS
            },
            C::Supports,
        ),
        (
            Evidence {
                oracle_agrees: true,
                ..HOLDS
            },
            C::Supports,
        ),
        (
            Evidence {
                intervention: true,
                ..HOLDS
            },
            C::Supports,
        ),
        (
            Evidence {
                preregistered: true,
                oracle_agrees: true,
                ..HOLDS
            },
            C::CausalCandidate,
        ),
        (all, C::Causes),
    ];
    for (e, want) in cases {
        assert_eq!(e.certification(), want, "{e:?}");
    }
}

#[test]
fn the_route_is_the_topology() {
    for (route, t) in [
        (Route::Direct, T::Direct),
        (Route::KnownIntermediates, T::IndirectKnown),
        (Route::Lemma, T::IndirectUnknown),
        (Route::Unknown, T::Unknown),
    ] {
        assert_eq!(Evidence { route, ..HOLDS }.state(), state(t, C::Supports));
    }
}

#[test]
fn certify_moves_only_the_lane_and_bits_59_to_63() {
    let moved: u64 = (0x3F << 53) | (0x1F << 59);
    let st = state(T::IndirectUnknown, C::Causes);
    for base in [0u64, u64::MAX, 0x0123_4567_89AB_CDEF] {
        let out = certify(CausalEdge64(base), 17, st).expect("lane 17");
        assert_eq!(
            (out.0 ^ base) & !moved,
            0,
            "a bit outside W and 59..63 moved"
        );
        assert_eq!(out.w_slot(), 17);
        assert_eq!(out.epistemic_raw5(), st.raw());
    }
    assert_eq!(
        certify(CausalEdge64(0), 64, st),
        Err(CertificateRefusal::Lane(64))
    );
    assert!(certify(CausalEdge64(0), 63, st).is_ok());
}

#[test]
fn an_edge_reads_back_only_through_a_declaration() {
    let st = state(T::Direct, C::CausalCandidate);
    let edge = certify(CausalEdge64(0), 5, st).expect("lane");
    let mut decls = Epi5Declarations::new();
    assert_eq!(
        read(&decls, CLASS, RAIL, edge),
        Err(Epi5ReadError::UndeclaredClass(CLASS))
    );
    decls.declare(CLASS, RAIL, Epi5Reading::default());
    assert_eq!(read(&decls, CLASS, RAIL, edge), Ok((5, st)));
    assert_eq!(
        read(&decls, CLASS + 1, RAIL, edge),
        Err(Epi5ReadError::UndeclaredClass(CLASS + 1))
    );
}

#[test]
fn main_after_paged_deltas_certifies_its_writers_and_not_its_mutants() {
    let certs = certificate::open(&data("certificate"), "kaf1_main").expect("open");
    let b0 = arm(&certs, "B0");
    assert_eq!(b0.len(), 6);
    for c in &b0 {
        assert_eq!(c.edge.w_slot(), 0, "{}", c.site);
        assert_eq!(
            c.evidence.state(),
            state(T::IndirectUnknown, C::Causes),
            "{}",
            c.site
        );
    }
    for (name, lane) in [("B2", 1), ("B4", 2), ("B5", 3), ("B6", 4)] {
        let rows = arm(&certs, name);
        assert!(rows.len() >= 6, "{name}: {} rows", rows.len());
        for c in rows {
            assert_eq!(c.edge.w_slot(), lane, "{name} {}", c.site);
            assert_eq!(
                c.evidence.state(),
                state(T::Unknown, C::Open),
                "{name} {}",
                c.site
            );
        }
    }
}

#[test]
fn the_hashmap_base_separates_direct_writes_from_lemma_writes() {
    let certs = certificate::open(&data("certificate"), "kaf1_18cdd8c").expect("open");
    let a0 = arm(&certs, "A0");
    let direct: Vec<_> = a0
        .iter()
        .filter(|c| c.evidence.route == Route::Direct)
        .collect();
    assert_eq!((direct.len(), a0.len()), (3, 6));
    for c in &a0 {
        let t = if c.evidence.route == Route::Direct {
            T::Direct
        } else {
            T::IndirectUnknown
        };
        assert_eq!(
            c.evidence.state(),
            state(t, C::Causes),
            "{} {}",
            c.callee,
            c.site
        );
        let reads_itself = matches!(c.callee.as_str(), "remove" | "<construct Table>");
        assert_eq!(
            reads_itself,
            c.evidence.route == Route::Direct,
            "{}",
            c.site
        );
    }
    // A mutant arm whose census held is certified too, in its own lane.
    for c in arm(&certs, "M3") {
        assert_eq!(c.edge.w_slot(), 3);
        assert_eq!(c.evidence.certification(), C::Causes);
    }
}

#[test]
fn run_evidence_moves_the_certification_of_real_rows() {
    let no_prereg = variant(
        "noprereg",
        "kaf1_main.runs.tsv",
        "B0\tbase\t0\ttrue\ttrue\ttrue",
        "B0\tbase\t0\tfalse\ttrue\ttrue",
    );
    let no_intervention = variant(
        "nointerv",
        "kaf1_main.runs.tsv",
        "B0\tbase\t0\ttrue\ttrue\ttrue",
        "B0\tbase\t0\ttrue\ttrue\tfalse",
    );
    for (dir, want) in [
        (no_prereg, C::Supports),
        (no_intervention, C::CausalCandidate),
    ] {
        let certs = certificate::open(&dir, "kaf1_main").expect("open");
        for c in arm(&certs, "B0") {
            assert_eq!(c.evidence.certification(), want, "{}", c.site);
        }
    }
}

#[test]
fn lanes_and_files_outside_the_format_are_refused() {
    // B0 relabelled a mutant, alone in lane 0: only the base-lane rule can refuse it.
    let lane_zero_mutant = variant("l0", "kaf1_main.runs.tsv", "B0\tbase\t0", "B0\tmutant\t0");
    let shared = variant(
        "shared",
        "kaf1_main.runs.tsv",
        "B4\tmutant\t2",
        "B4\tmutant\t1",
    );
    let wide = variant(
        "wide",
        "kaf1_main.runs.tsv",
        "B4\tmutant\t2",
        "B4\tmutant\t64",
    );
    let unknown = variant(
        "unknown",
        "kaf1_main.runs.tsv",
        "B6\tmutant\t4\tfalse\ttrue\ttrue\n",
        "",
    );
    let schema = variant(
        "schema",
        "kaf1_main.census.tsv",
        "holds\troute",
        "holds\tpath",
    );
    let route = variant(
        "route",
        "kaf1_main.census.tsv",
        "spaces.rs:367\ttrue\tLEMMA",
        "spaces.rs:367\ttrue\tMAYBE",
    );
    // The B0 row at spaces.rs:367 repeated right after itself with a flipped verdict.
    let row = fs::read_to_string(data("certificate").join("kaf1_main.census.tsv"))
        .expect("read")
        .lines()
        .find(|l| l.contains("spaces.rs:367\ttrue\tLEMMA"))
        .expect("row")
        .to_string();
    let flipped = row.replace("\ttrue\tLEMMA", "\tfalse\tUNKNOWN");
    let dup = variant(
        "dup",
        "kaf1_main.census.tsv",
        &format!("{row}\n"),
        &format!("{row}\n{flipped}\n"),
    );
    let open = |d: &Path| certificate::open(d, "kaf1_main").map(|_| ()).unwrap_err();
    assert!(matches!(
        open(&lane_zero_mutant),
        CertificateRefusal::LaneAssignment(_)
    ));
    assert!(matches!(
        open(&shared),
        CertificateRefusal::LaneAssignment(_)
    ));
    assert_eq!(open(&wide), CertificateRefusal::Lane(64));
    assert_eq!(open(&unknown), CertificateRefusal::UnknownArm("B6".into()));
    assert!(matches!(open(&schema), CertificateRefusal::Schema(_)));
    assert!(matches!(
        open(&route),
        CertificateRefusal::Field { line: 3, .. }
    ));
    // The same writer site exported twice with a changed verdict: refused, not returned twice.
    assert!(matches!(
        open(&dup),
        CertificateRefusal::Duplicate { line: 4, .. }
    ));
}

#[test]
fn a_verus_row_supports_at_most_directly() {
    let proofs = Proofs::open(&data("proofs")).expect("proofs");
    let (proved, not): (Vec<_>, Vec<_>) = proofs.rows().iter().partition(|r| r.proved());
    assert!(
        !proved.is_empty() && !not.is_empty(),
        "{} proved, {} not",
        proved.len(),
        not.len()
    );
    for r in proved {
        assert_eq!(
            Evidence::verus(r).state(),
            state(T::Direct, C::Supports),
            "{}",
            r.def_path
        );
    }
    for r in not {
        assert_eq!(
            Evidence::verus(r).certification(),
            C::Open,
            "{}",
            r.def_path
        );
    }
}

#[test]
fn the_invariant_column_must_be_named_and_is_part_of_the_row_key() {
    let row = fs::read_to_string(data("certificate").join("kaf1_main.census.tsv"))
        .expect("read")
        .lines()
        .find(|l| l.contains("spaces.rs:367\ttrue\tLEMMA"))
        .expect("row")
        .to_string();
    assert!(row.starts_with("B0\tkaf1.canonical_delta\t"), "{row}");
    let open = |d: &Path| certificate::open(d, "kaf1_main");
    // An empty invariant certifies nothing and is refused on its line.
    let blank = variant(
        "blank-inv",
        "kaf1_main.census.tsv",
        &format!("{row}\n"),
        &format!("{}\n", row.replacen("\tkaf1.canonical_delta\t", "\t\t", 1)),
    );
    assert!(matches!(
        open(&blank).map(|_| ()).unwrap_err(),
        CertificateRefusal::Field { .. }
    ));
    // The same writer site certified for a second invariant is a second certificate, not a
    // duplicate of the first.
    let twice = variant(
        "two-inv",
        "kaf1_main.census.tsv",
        &format!("{row}\n"),
        &format!(
            "{row}\n{}\n",
            row.replacen("\tkaf1.canonical_delta\t", "\tother.invariant\t", 1)
        ),
    );
    let base = open(&data("certificate")).expect("census").len();
    let certs = open(&twice).expect("two invariants are two rows");
    assert_eq!(certs.len(), base + 1);
    assert_eq!(
        certs
            .iter()
            .filter(|c| c.invariant == "other.invariant")
            .count(),
        1
    );
}
