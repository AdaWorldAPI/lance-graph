//! The proofs reader over a real Verus `--codegraph-out` file (`tests/data/proofs`): a model of
//! `BindStore::admit` and `BindStore::method_ref`, linked to them by hand-written `MODELS` rows.
//!
//! Every variant below is derived at test time from that fixture, with an edit whose anchor
//! must occur exactly once, so a variant that no longer applies fails instead of silently
//! testing the unmodified fixture.

use std::fs;
use std::path::{Path, PathBuf};

use lance_graph_codegraph::proofs::{
    Freshness, ModelAnswer, ModelVerdict, Proofs, ProofsRefusal, Verdict,
};

const ADMIT: &str = "lance_graph_dt64::{BindStore}::admit";
const METHOD_REF: &str = "lance_graph_dt64::{BindStore}::method_ref";

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/proofs")
}

/// A copy of the fixture directory in which `file` has `old` replaced by `new` (or is
/// removed, when `old` is `None`).
fn variant(name: &str, file: &str, edit: Option<(&str, &str)>) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("cg-proofs-{}-{name}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("temp dir");
    for entry in fs::read_dir(fixture()).expect("fixture") {
        let entry = entry.expect("entry");
        fs::copy(entry.path(), dir.join(entry.file_name())).expect("copy");
    }
    let target = dir.join(file);
    match edit {
        Some((old, new)) => {
            let text = fs::read_to_string(&target).expect("read");
            assert_eq!(text.matches(old).count(), 1, "anchor moved: {old}");
            fs::write(&target, text.replacen(old, new, 1)).expect("write");
        }
        None => fs::remove_file(&target).expect("remove"),
    }
    dir
}

#[test]
fn the_verus_file_reads_whole() {
    let p = Proofs::open(&fixture()).expect("open");
    assert_eq!(p.rows().len(), 13);
    let proved = p.rows().iter().filter(|r| r.proved()).count();
    assert_eq!(proved, 12, "every lemma verified with a spec");
    let main = p
        .rows()
        .iter()
        .find(|r| r.def_path == "main")
        .expect("main");
    assert_eq!((main.verdict, main.has_spec), (Verdict::Verified, false));
    assert!(!main.proved(), "verified without a spec proves nothing");
    assert_eq!(p.links().len(), 9);
}

#[test]
fn admit_and_method_ref_are_model_proved() {
    let p = Proofs::open(&fixture()).expect("open");
    let ModelAnswer::ModelProved(links) = p.models_of(ADMIT) else {
        panic!("admit: {:?}", p.models_of(ADMIT));
    };
    assert_eq!(links.len(), 7);
    let ModelAnswer::ModelProved(links) = p.models_of(METHOD_REF) else {
        panic!("method_ref: {:?}", p.models_of(METHOD_REF));
    };
    assert_eq!(links.len(), 2);
}

#[test]
fn an_unlinked_function_has_no_model() {
    let p = Proofs::open(&fixture()).expect("open");
    assert_eq!(
        p.models_of("lance_graph_dt64::{BindStore}::register"),
        ModelAnswer::NoModel
    );
}

#[test]
fn a_changed_target_file_makes_every_link_stale() {
    let dir = variant(
        "stale",
        "lance_graph_dt64.files.tsv",
        Some(("d0fb801732b70ead", "d0fb801732b70eae")),
    );
    let p = Proofs::open(&dir).expect("open");
    let ModelAnswer::NotProved(links) = p.models_of(ADMIT) else {
        panic!("a stale link must not prove");
    };
    assert!(links
        .iter()
        .all(|l| matches!(l.freshness, Freshness::Stale { .. })));
    assert!(links
        .iter()
        .all(|l| matches!(l.verdict, ModelVerdict::Row(r) if r.proved())));
}

#[test]
fn without_the_target_digests_freshness_is_unknown() {
    let dir = variant("no-target", "lance_graph_dt64.files.tsv", None);
    let p = Proofs::open(&dir).expect("open");
    let ModelAnswer::NotProved(links) = p.models_of(ADMIT) else {
        panic!("an unknown freshness must not prove");
    };
    assert!(links
        .iter()
        .all(|l| l.freshness == Freshness::TargetNotRead));
}

#[test]
fn one_failed_lemma_withdraws_only_its_subjects() {
    let dir = variant(
        "failed",
        "dt64_admit.proofs.tsv",
        Some((
            "VERIFIED\tSPEC\tproof\tguard_added_exactly",
            "FAILED\tSPEC\tproof\tguard_added_exactly",
        )),
    );
    let p = Proofs::open(&dir).expect("open");
    let ModelAnswer::NotProved(links) = p.models_of(ADMIT) else {
        panic!("admit has a failed lemma");
    };
    let failed: Vec<&str> = links
        .iter()
        .filter(|l| !l.holds())
        .map(|l| l.link.model.as_str())
        .collect();
    assert_eq!(failed, ["guard_added_exactly"]);
    assert!(matches!(
        p.models_of(METHOD_REF),
        ModelAnswer::ModelProved(_)
    ));
}

#[test]
fn a_lemma_without_a_spec_does_not_prove() {
    let dir = variant(
        "no-spec",
        "dt64_admit.proofs.tsv",
        Some((
            "VERIFIED\tSPEC\tproof\twell_formed_never_panics",
            "VERIFIED\tNO_SPEC\tproof\twell_formed_never_panics",
        )),
    );
    let p = Proofs::open(&dir).expect("open");
    assert!(matches!(p.models_of(ADMIT), ModelAnswer::NotProved(_)));
    assert!(matches!(p.models_of(METHOD_REF), ModelAnswer::NotProved(_)));
}

#[test]
fn a_link_to_an_absent_lemma_or_an_unread_crate_does_not_prove() {
    let dir = variant(
        "missing",
        "dt64_admit.models.tsv",
        Some(("guard_mismatch_exactly\t", "guard_mismatch_renamed\t")),
    );
    let p = Proofs::open(&dir).expect("open");
    let ModelAnswer::NotProved(links) = p.models_of(ADMIT) else {
        panic!("a missing lemma must not prove");
    };
    assert!(links.iter().any(|l| l.verdict == ModelVerdict::Missing));

    let dir = variant("unread", "dt64_admit.proofs.tsv", None);
    let p = Proofs::open(&dir).expect("open");
    let ModelAnswer::NotProved(links) = p.models_of(ADMIT) else {
        panic!("unread proofs must not prove");
    };
    assert!(links
        .iter()
        .all(|l| l.verdict == ModelVerdict::ProofsNotRead));
}

#[test]
fn a_site_joins_exactly_one_row() {
    let p = Proofs::open(&fixture()).expect("open");
    let file = ".claude/probes/2026-12-02-dt64-verus-models/verus/dt64_admit.rs";
    let row = p
        .at_site(file, 5904, 6468)
        .expect("admitted_passed_every_check");
    assert_eq!(row.def_path, "admitted_passed_every_check");
    assert!(
        p.at_site(file, 5904, 6467).is_none(),
        "a span is matched exactly"
    );
}

#[test]
fn malformed_files_are_refused_whole() {
    let cases = [
        ("version", "dt64_admit.proofs.tsv", "#version 1", "#version 2"),
        ("schema", "dt64_admit.proofs.tsv", "\tspec\t", "\tspecs\t"),
        ("verdict", "dt64_admit.proofs.tsv", "VERIFIED\tNO_SPEC\texec\tmain", "PROVED\tNO_SPEC\texec\tmain"),
        ("arity", "dt64_admit.proofs.tsv", "\texec\tmain\t", "\texec\tmain\textra\t"),
        ("digest", "dt64_admit.models.tsv", "foreign_digest_reports_binding_mismatch\tlance_graph_dt64::{BindStore}::admit\tcrates/lance-graph-dt64/src/lib.rs\td0fb801732b70ead", "foreign_digest_reports_binding_mismatch\tlance_graph_dt64::{BindStore}::admit\tcrates/lance-graph-dt64/src/lib.rs\tnot-hex"),
    ];
    for (name, file, old, new) in cases {
        let dir = variant(name, file, Some((old, new)));
        let refusal = Proofs::open(&dir).expect_err(name);
        let expected = match name {
            "version" => matches!(refusal, ProofsRefusal::Version { found: 2, .. }),
            "schema" => matches!(refusal, ProofsRefusal::Schema { .. }),
            "arity" => matches!(refusal, ProofsRefusal::Arity { .. }),
            _ => matches!(refusal, ProofsRefusal::Field { .. }),
        };
        assert!(expected, "{name}: {refusal:?}");
    }
}
