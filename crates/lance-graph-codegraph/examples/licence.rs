//! Whether the certificates of one census license a rewrite that rests on their invariant.
//!
//! `cargo run --manifest-path crates/lance-graph-codegraph/Cargo.toml --example licence --
//!  STORE CENSUS_DIR NAME REQUIRED REVISION`
//!
//! Opens the codegraph store in `STORE`, attaches `CENSUS_DIR/NAME.{census,runs}.tsv`, and
//! prints one line: `LICENSED writers=<n> weakest=<rung> lemma=<bool>`, or `REFUSED <why>`
//! with exit status 1. `REQUIRED` is a rung name (`Supports`, `CausalCandidate`, `Causes`).
//! `REVISION` is the hex digest of the code to be rewritten, computed the way the census
//! computes it; the licence refuses code of any revision but the store's.
//! The KAF-1 code generator reads this line before it emits a rewrite that needs the
//! canonical-delta invariant.

use std::path::Path;
use std::process::ExitCode;

use lance_graph_codegraph::certificate;
use lance_graph_codegraph::certificate_store::LicenceRefusal;
use lance_graph_codegraph::Codegraph;
use lance_graph_contract::epistemic_state5::{Certification3, Epi5Declarations, Epi5Reading};
use lance_graph_contract::rail_geometry::RailAxis;

/// A class for this lab tool only; minting one is OGAR's job.
const CLASS: u16 = 0x0F0F;
const RAIL: RailAxis = RailAxis::Taxonomy;
/// The invariant the canonical-delta rewrite rests on, as the KAF-1 census names it.
const INVARIANT: &str = "kaf1.canonical_delta";

fn rung(s: &str) -> Option<Certification3> {
    Certification3::ALL
        .into_iter()
        .find(|c| format!("{c:?}") == s)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [store, census, name, required, revision] = args.as_slice() else {
        eprintln!("usage: licence STORE CENSUS_DIR NAME REQUIRED REVISION");
        return ExitCode::from(2);
    };
    let Some(required) = rung(required) else {
        eprintln!("unknown rung {required}");
        return ExitCode::from(2);
    };
    let Ok(revision) = u64::from_str_radix(revision, 16) else {
        eprintln!("revision is not hex: {revision}");
        return ExitCode::from(2);
    };
    let refuse = |why: String| {
        println!("REFUSED {why}");
        ExitCode::from(1)
    };
    let mut g = match Codegraph::open(Path::new(store)) {
        Ok(g) => g,
        Err(e) => return refuse(format!("store: {e:?}")),
    };
    let certs = match certificate::open(Path::new(census), name) {
        Ok(c) => c,
        Err(e) => return refuse(format!("census: {e:?}")),
    };
    if let Err(e) = g.attach_certificates(certs) {
        return refuse(format!("attach: {e:?}"));
    }
    let mut decls = Epi5Declarations::new();
    decls.declare(CLASS, RAIL, Epi5Reading::default());
    match g.licence(&decls, CLASS, RAIL, INVARIANT, required, revision) {
        Ok(l) => {
            println!(
                "LICENSED writers={} weakest={:?} lemma={}",
                l.writers, l.weakest, l.rests_on_lemma
            );
            ExitCode::SUCCESS
        }
        Err(LicenceRefusal::OtherRevision { asked }) => {
            refuse(format!("OtherRevision asked={asked:016x}"))
        }
        Err(e) => refuse(format!("{e:?}")),
    }
}
