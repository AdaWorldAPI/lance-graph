//! Certificates placed on a real codegraph store: `lance-graph-thought-git` imported by
//! `ruff_charon` from the KAF-1 LLBC of the base arms (`tests/data/certificate_store`), and
//! the KAF-1 census certificates of every arm (`tests/data/certificate`).
//!
//! Every variant is derived at test time from a fixture with an edit whose anchor must occur
//! exactly once, so a variant that no longer applies fails instead of testing the fixture.

use std::fs;
use std::path::{Path, PathBuf};

use lance_graph_codegraph::certificate::{self, Certificate, Route};
use lance_graph_codegraph::certificate_store::{AttachRefusal, Licence, LicenceRefusal, Revision};
use lance_graph_codegraph::Codegraph;
use lance_graph_contract::epistemic_state5::{
    Certification3 as C, Epi5Declarations, Epi5ReadError, Epi5Reading,
};
use lance_graph_contract::rail_geometry::RailAxis;

/// A class for the tests only; minting one is OGAR's job.
const CLASS: u16 = 0x0F0F;
const RAIL: RailAxis = RailAxis::Taxonomy;
const KRATE: &str = "lance_graph_thought_git";

fn data(sub: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(sub)
}

fn copy_dir(from: &Path, to: &Path) {
    let _ = fs::remove_dir_all(to);
    fs::create_dir_all(to).expect("dir");
    for e in fs::read_dir(from).expect("read_dir") {
        let e = e.expect("entry");
        fs::copy(e.path(), to.join(e.file_name())).expect("copy");
    }
}

/// A copy of `sub` with one anchored replacement in `file`.
fn variant(name: &str, sub: &str, file: &str, old: &str, new: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("cg-cstore-{}-{name}", std::process::id()));
    copy_dir(&data(sub), &dir);
    let target = dir.join(file);
    let text = fs::read_to_string(&target).expect("read");
    assert_eq!(text.matches(old).count(), 1, "anchor moved: {old}");
    fs::write(&target, text.replacen(old, new, 1)).expect("write");
    dir
}

fn decls() -> Epi5Declarations {
    let mut d = Epi5Declarations::new();
    d.declare(CLASS, RAIL, Epi5Reading::default());
    d
}

fn names(g: &Codegraph, mask: &[u64]) -> Vec<String> {
    let mut out = Vec::new();
    for (w, &bits) in mask.iter().enumerate() {
        for b in 0..64 {
            if bits >> b & 1 == 1 {
                out.push(g.symbol((w * 64 + b) as u32).expect("symbol").to_string());
            }
        }
    }
    out.sort();
    out
}

fn certified(g: &Codegraph, lane: u8, required: C) -> Vec<String> {
    names(
        g,
        &g.certified(&decls(), CLASS, RAIL, lane, required)
            .expect("declared"),
    )
}

fn certs(census_dir: &Path, name: &str) -> Vec<Certificate> {
    certificate::open(census_dir, name).expect("census")
}

const SPACES: &str = "lance_graph_thought_git::spaces::{ThoughtTables<'a>}";

#[test]
fn main_places_its_own_writers_and_hands_back_every_mutant() {
    let store = data("certificate_store/main");
    let mut g = Codegraph::open(&store).expect("store");
    let all = certs(&data("certificate"), "kaf1_main");
    let a = g.attach_certificates(all).expect("attach");
    // B0 is the store's revision; B2, B4, B5 and B6 each changed the crate.
    assert_eq!(a.placed, 6);
    assert!(a.file_not_read.is_empty());
    let mut back: Vec<&str> = a.other_revision.iter().map(|c| c.arm.as_str()).collect();
    back.dedup();
    assert_eq!(back, ["B2", "B4", "B5", "B6"]);
    assert_eq!(
        certified(&g, 0, C::Causes),
        [
            format!("{SPACES}::discard"),
            format!("{SPACES}::open_table"),
            format!("{SPACES}::write"),
            format!(
                "{SPACES}::write_parallel::{{closure#2}}::{{impl FnOnce<()> for {SPACES}::write_parallel::{{closure#2}}::{{closure}}<'a, '_1, '_2, '_3, '_4, '_5, '_6>}}::call_once"
            ),
        ]
    );
    for lane in 1..=4 {
        assert!(certified(&g, lane, C::Open).is_empty(), "lane {lane}");
    }
    let write = g.pos(&format!("{SPACES}::write")).expect("write");
    let mut callees: Vec<&str> = g
        .certificates_at(write)
        .map(|c| c.callee.as_str())
        .collect();
    callees.sort_unstable();
    assert_eq!(callees, ["insert", "remove"]);
}

#[test]
fn b5_and_b6_change_only_paged_rs_and_are_still_another_revision() {
    // Their writer file, spaces.rs, is byte-identical to the base: only the crate revision
    // tells them apart, so a per-file digest would have placed them.
    let all = certs(&data("certificate"), "kaf1_main");
    let b0 = all.iter().find(|c| c.arm == "B0").expect("B0");
    for arm in ["B5", "B6"] {
        for c in all.iter().filter(|c| c.arm == arm) {
            assert_ne!(c.revision, b0.revision, "{arm}");
            assert!(
                all.iter().any(
                    |b| b.arm == "B0" && (&b.file, b.start, b.end) == (&c.file, c.start, c.end)
                ),
                "{arm} {}: the same span exists in B0",
                c.site
            );
        }
    }
}

#[test]
fn the_hashmap_base_places_a0_and_reads_direct_and_lemma_apart() {
    let store = data("certificate_store/18cdd8c");
    let mut g = Codegraph::open(&store).expect("store");
    let a = g
        .attach_certificates(certs(&data("certificate"), "kaf1_18cdd8c"))
        .expect("attach");
    assert_eq!((a.placed, a.other_revision.len()), (6, 28));
    let placed = certified(&g, 0, C::Causes);
    assert_eq!(placed.len(), 4, "{placed:?}");
    let mut direct = Vec::new();
    for name in &placed {
        for c in g.certificates_at(g.pos(name).expect("pos")) {
            if c.evidence.route == Route::Direct {
                direct.push(c.callee.as_str());
            }
        }
    }
    direct.sort_unstable();
    assert_eq!(direct, ["<construct Table>", "remove", "remove"]);
    // M3 held on its own source; on this store it is a hypothesis about other code.
    assert!(a
        .other_revision
        .iter()
        .any(|c| c.arm == "M3" && c.evidence.certification() == C::Causes));
    assert!(certified(&g, 3, C::Open).is_empty());
}

#[test]
fn the_mask_follows_the_rung_it_is_asked_for() {
    // Without the intervention B0 reads CausalCandidate: its writers leave the Causes mask and
    // stay in the CausalCandidate one.
    let census = variant(
        "nointerv",
        "certificate",
        "kaf1_main.runs.tsv",
        "B0\tbase\t0\ttrue\ttrue\ttrue",
        "B0\tbase\t0\ttrue\ttrue\tfalse",
    );
    let store = data("certificate_store/main");
    let mut g = Codegraph::open(&store).expect("store");
    g.attach_certificates(certs(&census, "kaf1_main"))
        .expect("attach");
    assert!(certified(&g, 0, C::Causes).is_empty());
    assert_eq!(certified(&g, 0, C::CausalCandidate).len(), 4);
    assert_eq!(certified(&g, 0, C::Supports).len(), 4);
}

#[test]
fn a_certificate_of_the_store_revision_with_no_matching_definition_refuses_all() {
    let store = data("certificate_store/main");
    let census = variant(
        "unplaced",
        "certificate",
        "kaf1_main.census.tsv",
        "spaces.rs\t12803\t13212\nB0",
        "spaces.rs\t12804\t13212\nB0",
    );
    let mut g = Codegraph::open(&store).expect("store");
    let r = g.attach_certificates(certs(&census, "kaf1_main"));
    assert!(matches!(
        r,
        Err(AttachRefusal::Unplaced { ref arm, .. }) if arm == "B0"
    ));
    assert!(certified(&g, 0, C::Open).is_empty(), "nothing placed");
}

#[test]
fn a_store_whose_files_differ_places_nothing() {
    let store = variant(
        "otherrev",
        "certificate_store/main",
        "lance_graph_thought_git.files.tsv",
        "164aaf78949888ae",
        "164aaf78949888af",
    );
    let mut g = Codegraph::open(&store).expect("store");
    let a = g
        .attach_certificates(certs(&data("certificate"), "kaf1_main"))
        .expect("attach");
    assert_eq!((a.placed, a.other_revision.len()), (0, 32));
    let none = variant(
        "nofiles",
        "certificate_store/main",
        "lance_graph_thought_git.files.tsv",
        "crates/lance-graph-thought-git/src/spaces.rs\t",
        "crates/lance-graph-thought-git/src/elsewhere.rs\t",
    );
    let mut g = Codegraph::open(&none).expect("store");
    let a = g
        .attach_certificates(certs(&data("certificate"), "kaf1_main"))
        .expect("attach");
    assert_eq!((a.placed, a.file_not_read.len()), (0, 32));
}

#[test]
fn a_refresh_removes_what_was_placed() {
    let dir = std::env::temp_dir().join(format!("cg-cstore-{}-refresh", std::process::id()));
    copy_dir(&data("certificate_store/main"), &dir);
    let mut g = Codegraph::open(&dir).expect("store");
    g.attach_certificates(certs(&data("certificate"), "kaf1_main"))
        .expect("attach");
    assert_eq!(certified(&g, 0, C::Causes).len(), 4);
    // The crate's file becomes the hashmap revision: the placed certificates are about
    // source the store no longer holds.
    copy_dir(&data("certificate_store/18cdd8c"), &dir);
    let stats = g.refresh_crate(&dir, KRATE).expect("refresh");
    assert!(stats.edges_added + stats.edges_retired > 0, "{stats:?}");
    assert!(certified(&g, 0, C::Open).is_empty());
    // The refresh adopted the new revision: its own certificates now place.
    let a = g
        .attach_certificates(certs(&data("certificate"), "kaf1_18cdd8c"))
        .expect("attach");
    assert_eq!(a.placed, 6);
    assert_eq!(certified(&g, 0, C::Causes).len(), 4);
}

#[test]
fn the_revision_checked_is_the_resident_one_not_the_directory_now() {
    let dir = std::env::temp_dir().join(format!("cg-cstore-{}-resident", std::process::id()));
    copy_dir(&data("certificate_store/main"), &dir);
    let mut g = Codegraph::open(&dir).expect("store");
    // The directory moves to another revision, and nothing refreshes the graph.
    copy_dir(&data("certificate_store/18cdd8c"), &dir);
    let a = g
        .attach_certificates(certs(&data("certificate"), "kaf1_18cdd8c"))
        .expect("attach");
    assert_eq!((a.placed, a.other_revision.len()), (0, 34));
    let a = g
        .attach_certificates(certs(&data("certificate"), "kaf1_main"))
        .expect("attach");
    assert_eq!(a.placed, 6);
}

#[test]
fn reading_the_store_goes_through_a_declaration() {
    let store = data("certificate_store/main");
    let mut g = Codegraph::open(&store).expect("store");
    g.attach_certificates(certs(&data("certificate"), "kaf1_main"))
        .expect("attach");
    assert_eq!(
        g.certified(&Epi5Declarations::new(), CLASS, RAIL, 0, C::Open),
        Err(Epi5ReadError::UndeclaredClass(CLASS))
    );
}

// --- licence: may a rewrite that rests on the certified invariant be emitted? ---

/// The invariant the KAF-1 census certifies.
const INVARIANT: &str = "kaf1.canonical_delta";

/// The store's own revision, read the way the store reads it.
fn main_revision() -> u64 {
    Revision::read(&data("certificate_store/main"), "lance_graph_thought_git")
        .expect("read")
        .expect("files.tsv")
        .digest
}

fn licence(g: &Codegraph, required: C) -> Result<Licence, LicenceRefusal> {
    g.licence(&decls(), CLASS, RAIL, INVARIANT, required, main_revision())
}

fn attached(store: &Path, census: &Path, name: &str) -> Codegraph {
    let mut g = Codegraph::open(store).expect("store");
    g.attach_certificates(certs(census, name)).expect("attach");
    g
}

#[test]
fn main_licenses_at_causes_and_says_it_rests_on_a_lemma() {
    let g = attached(
        &data("certificate_store/main"),
        &data("certificate"),
        "kaf1_main",
    );
    assert_eq!(
        licence(&g, C::Causes),
        Ok(Licence {
            writers: 6,
            weakest: C::Causes,
            rests_on_lemma: true,
        })
    );
}

#[test]
fn a_base_writer_that_does_not_hold_refuses_the_licence() {
    let census = variant(
        "lic-open",
        "certificate",
        "kaf1_main.census.tsv",
        "spaces.rs:367\ttrue\tLEMMA",
        "spaces.rs:367\tfalse\tLEMMA",
    );
    let g = attached(&data("certificate_store/main"), &census, "kaf1_main");
    match licence(&g, C::Supports) {
        Err(LicenceRefusal::Below {
            writer,
            certification,
            ..
        }) => {
            assert!(writer.ends_with("::open_table"), "{writer}");
            assert_eq!(certification, C::Open);
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn the_licence_follows_the_rung_it_is_asked_for() {
    let census = variant(
        "lic-nointerv",
        "certificate",
        "kaf1_main.runs.tsv",
        "B0\tbase\t0\ttrue\ttrue\ttrue",
        "B0\tbase\t0\ttrue\ttrue\tfalse",
    );
    let g = attached(&data("certificate_store/main"), &census, "kaf1_main");
    assert!(matches!(
        licence(&g, C::Causes),
        Err(LicenceRefusal::Below {
            certification: C::CausalCandidate,
            ..
        })
    ));
    assert_eq!(
        licence(&g, C::CausalCandidate).map(|l| l.weakest),
        Ok(C::CausalCandidate)
    );
}

#[test]
fn no_census_of_the_store_revision_never_licenses() {
    let fresh = Codegraph::open(&data("certificate_store/main")).expect("store");
    assert_eq!(
        licence(&fresh, C::Open),
        Err(LicenceRefusal::NoCertificates)
    );
    // The HashMap base's census places nothing on main's store.
    let g = attached(
        &data("certificate_store/main"),
        &data("certificate"),
        "kaf1_18cdd8c",
    );
    assert_eq!(licence(&g, C::Open), Err(LicenceRefusal::NoCertificates));
}

#[test]
fn only_proved_routes_clear_rests_on_lemma() {
    let dir = std::env::temp_dir().join(format!("cg-cstore-{}-lic-direct", std::process::id()));
    copy_dir(&data("certificate"), &dir);
    let target = dir.join("kaf1_main.census.tsv");
    let text = fs::read_to_string(&target).expect("read");
    assert_eq!(text.matches("\ttrue\tLEMMA\t").count(), 6, "anchor moved");
    fs::write(&target, text.replace("\ttrue\tLEMMA\t", "\ttrue\tDIRECT\t")).expect("write");
    let g = attached(&data("certificate_store/main"), &dir, "kaf1_main");
    assert_eq!(licence(&g, C::Causes).map(|l| l.rests_on_lemma), Ok(false));
}

#[test]
fn code_of_another_revision_is_never_licensed() {
    let g = attached(
        &data("certificate_store/main"),
        &data("certificate"),
        "kaf1_main",
    );
    assert!(licence(&g, C::Causes).is_ok());
    // Same store, same placed certificates; only the code asked about differs. The census's
    // B2 arm is such code: its unchecked writer breaks the invariant the B0 rows certify.
    let other = main_revision() ^ 1;
    assert_eq!(
        g.licence(&decls(), CLASS, RAIL, INVARIANT, C::Causes, other),
        Err(LicenceRefusal::OtherRevision { asked: other })
    );
}

#[test]
fn certificates_of_another_invariant_never_license() {
    let g = attached(
        &data("certificate_store/main"),
        &data("certificate"),
        "kaf1_main",
    );
    assert!(licence(&g, C::Causes).is_ok());
    assert_eq!(
        g.licence(
            &decls(),
            CLASS,
            RAIL,
            "other.invariant",
            C::Open,
            main_revision()
        ),
        Err(LicenceRefusal::NoCertificates)
    );
    // A store holding another invariant's census only: placed, readable, and still no licence
    // for the canonical-delta rewrite.
    let dir = std::env::temp_dir().join(format!("cg-cstore-{}-lic-other-inv", std::process::id()));
    copy_dir(&data("certificate"), &dir);
    let target = dir.join("kaf1_main.census.tsv");
    let text = fs::read_to_string(&target).expect("read");
    let rows = text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
        .count();
    assert_eq!(
        text.matches("\tkaf1.canonical_delta\t").count(),
        rows,
        "anchor moved"
    );
    fs::write(
        &target,
        text.replace("\tkaf1.canonical_delta\t", "\tother.invariant\t"),
    )
    .expect("write");
    let mut g = Codegraph::open(&data("certificate_store/main")).expect("store");
    let a = g
        .attach_certificates(certs(&dir, "kaf1_main"))
        .expect("attach");
    assert_eq!(a.placed, 6, "the other invariant's certificates are placed");
    assert_eq!(licence(&g, C::Open), Err(LicenceRefusal::NoCertificates));
}

// --- the census re-run on main at 3d55c284a (`rerun.sh 3d55c284a kaf1_3d55c28`) ---

fn rerun_revision() -> u64 {
    Revision::read(
        &data("certificate_store/kaf1_3d55c28"),
        "lance_graph_thought_git",
    )
    .expect("read")
    .expect("files.tsv")
    .digest
}

#[test]
fn the_3d55c28_store_licenses_its_own_revision_only() {
    let g = attached(
        &data("certificate_store/kaf1_3d55c28"),
        &data("certificate"),
        "kaf1_3d55c28",
    );
    assert_eq!(
        g.licence(
            &decls(),
            CLASS,
            RAIL,
            INVARIANT,
            C::Causes,
            rerun_revision()
        ),
        Ok(Licence {
            writers: 6,
            weakest: C::Causes,
            rests_on_lemma: true,
        })
    );
    // The store fixed at 82f62b216 is another revision: certificates of one never cover the other.
    assert_ne!(rerun_revision(), main_revision());
    assert_eq!(
        g.licence(&decls(), CLASS, RAIL, INVARIANT, C::Causes, main_revision()),
        Err(LicenceRefusal::OtherRevision {
            asked: main_revision()
        })
    );
    let old = attached(
        &data("certificate_store/main"),
        &data("certificate"),
        "kaf1_3d55c28",
    );
    assert_eq!(licence(&old, C::Open), Err(LicenceRefusal::NoCertificates));
}

#[test]
fn the_rerun_runs_file_matches_the_hand_written_one() {
    // A fixture pin only: the re-run's runs file (derived by derive_runs.py) equals the earlier
    // hand-written one. It runs no derivation code; the derivation's own tests are
    // `the_runs_file_derivation_passes_its_self_test`.
    let read =
        |name: &str| fs::read_to_string(data("certificate").join(format!("{name}.runs.tsv")));
    assert_eq!(
        read("kaf1_3d55c28").expect("rerun"),
        read("kaf1_main").expect("main")
    );
}

// --- a store of two crates: certificates of another crate are not evidence about this code ---

/// A temporary store: the 3d55c28 crate plus one synthetic crate `side` with a single
/// definition, and a census of `side` (one writer, `holds` as given) in `dir/census`.
fn two_crate_store(name: &str, side_holds: bool) -> (Codegraph, u64) {
    let dir = std::env::temp_dir().join(format!("cg-cstore-{}-{name}", std::process::id()));
    copy_dir(&data("certificate_store/kaf1_3d55c28"), &dir);
    fs::write(
        dir.join("side.rows.tsv"),
        "#version 2\n#schema predicate\tsubject\tobject\tgrade\tfile\tstart\tend\n\
         CRATE\tside\tCOMPLETE\tCOMPILER\t-\t-\t-\n\
         DEFINES\tside::put\tside::put\tCOMPILER\tside/src/lib.rs\t10\t90\n",
    )
    .expect("rows");
    fs::write(
        dir.join("side.files.tsv"),
        "#version 1\n#schema path\tfnv64\nside/src/lib.rs\t00000000000000aa\n",
    )
    .expect("files");
    let side = Revision::read(&dir, "side")
        .expect("read")
        .expect("side files")
        .digest;
    let census = dir.join("census");
    fs::create_dir_all(&census).expect("census dir");
    fs::write(
        census.join("side.census.tsv"),
        format!(
            "#version 3\n#schema arm\tinvariant\twriter\tcallee\tsite\tholds\troute\trevision\tfile\tstart\tend\n\
             S0\t{INVARIANT}\tside::put\tinsert\tside/src/lib.rs:2\t{side_holds}\tDIRECT\t{side:016x}\tside/src/lib.rs\t10\t90\n"
        ),
    )
    .expect("census");
    fs::write(
        census.join("side.runs.tsv"),
        "#version 1\n#schema arm\tkind\tlane\tpreregistered\toracle_agrees\tintervention\n\
         S0\tbase\t0\ttrue\ttrue\ttrue\n",
    )
    .expect("runs");
    let mut g = Codegraph::open(&dir).expect("store");
    let a = g
        .attach_certificates(certs(&data("certificate"), "kaf1_3d55c28"))
        .expect("attach main");
    assert_eq!(a.placed, 6);
    let a = g
        .attach_certificates(certs(&census, "side"))
        .expect("attach side");
    assert_eq!(a.placed, 1, "the side crate's certificate is placed: {a:?}");
    (g, side)
}

#[test]
fn another_crates_certificates_never_count_for_this_code() {
    let (g, side) = two_crate_store("two-crates", true);
    let lic = |rev| {
        g.licence(&decls(), CLASS, RAIL, INVARIANT, C::Causes, rev)
            .map(|l| l.writers)
    };
    assert_eq!(
        lic(rerun_revision()),
        Ok(6),
        "main's licence counts main's writers only"
    );
    assert_eq!(
        lic(side),
        Ok(1),
        "the side crate's licence counts its own writer only"
    );
}

#[test]
fn a_failing_certificate_of_another_crate_still_refuses() {
    // Fail closed: a lane-0 certificate of the invariant below the rung refuses the licence
    // whatever crate it belongs to.
    let (g, _) = two_crate_store("two-crates-below", false);
    match g.licence(
        &decls(),
        CLASS,
        RAIL,
        INVARIANT,
        C::Supports,
        rerun_revision(),
    ) {
        Err(LicenceRefusal::Below { writer, .. }) => assert_eq!(writer, "side::put"),
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_failing_certificate_of_another_invariant_does_not_block_this_one() {
    // The same store holds the KAF-1 census and a second census of another invariant whose
    // writers do not hold. The KAF-1 licence is unaffected; the other invariant's is refused.
    let dir = std::env::temp_dir().join(format!("cg-cstore-{}-two-inv", std::process::id()));
    copy_dir(&data("certificate"), &dir);
    let text = fs::read_to_string(dir.join("kaf1_3d55c28.census.tsv")).expect("read");
    let rows = text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
        .count();
    assert_eq!(
        text.matches("\tkaf1.canonical_delta\t").count(),
        rows,
        "anchor moved"
    );
    let other = text
        .replace("\tkaf1.canonical_delta\t", "\tother.invariant\t")
        .replace("\ttrue\tLEMMA\t", "\tfalse\tUNKNOWN\t");
    fs::write(dir.join("other.census.tsv"), other).expect("write");
    fs::copy(
        dir.join("kaf1_3d55c28.runs.tsv"),
        dir.join("other.runs.tsv"),
    )
    .expect("runs");
    let mut g = Codegraph::open(&data("certificate_store/kaf1_3d55c28")).expect("store");
    assert_eq!(
        g.attach_certificates(certs(&dir, "kaf1_3d55c28"))
            .expect("kaf1")
            .placed,
        6
    );
    assert_eq!(
        g.attach_certificates(certs(&dir, "other"))
            .expect("other")
            .placed,
        6
    );
    let lic = |inv| g.licence(&decls(), CLASS, RAIL, inv, C::Supports, rerun_revision());
    assert_eq!(lic(INVARIANT).map(|l| l.writers), Ok(6));
    assert!(matches!(
        lic("other.invariant"),
        Err(LicenceRefusal::Below { .. })
    ));
}

#[test]
fn the_runs_file_derivation_passes_its_self_test() {
    // `rerun.sh` derives a runs file with `derive_runs.py`; its rules (what counts as a
    // divergence, when an intervention was observed, when a re-run departs from the expected
    // outcome) are tested there. Running it here puts those tests in this crate's CI.
    let script = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../.claude/probes/2026-12-02-kaf1-diff-equivalence/derive_runs.py");
    let out = std::process::Command::new("python3")
        .arg("-I")
        .arg(&script)
        .arg("--self-test")
        .output()
        .expect("python3 runs");
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success() && text.contains("passed"),
        "{text}{}",
        String::from_utf8_lossy(&out.stderr)
    );
}
