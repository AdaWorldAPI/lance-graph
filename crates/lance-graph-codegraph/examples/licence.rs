//! Whether the certificates of one census license a rewrite that rests on their invariant.
//!
//! `cargo run --manifest-path crates/lance-graph-codegraph/Cargo.toml --example licence --
//!  STORE CENSUS_DIR NAME REQUIRED`
//!
//! Opens the codegraph store in `STORE`, attaches `CENSUS_DIR/NAME.{census,runs}.tsv`, and
//! prints one line: `LICENSED writers=<n> weakest=<rung> lemma=<bool>`, or `REFUSED <why>`
//! with exit status 1. `REQUIRED` is a rung name (`Supports`, `CausalCandidate`, `Causes`).
//! The KAF-1 code generator reads this line before it emits a rewrite that needs the
//! canonical-delta invariant.

use std::path::Path;
use std::process::ExitCode;

use lance_graph_codegraph::certificate;
use lance_graph_codegraph::Codegraph;
use lance_graph_contract::epistemic_state5::{Certification3, Epi5Declarations, Epi5Reading};
use lance_graph_contract::rail_geometry::RailAxis;

/// A class for this lab tool only; minting one is OGAR's job.
const CLASS: u16 = 0x0F0F;
const RAIL: RailAxis = RailAxis::Taxonomy;

fn rung(s: &str) -> Option<Certification3> {
    Certification3::ALL
        .into_iter()
        .find(|c| format!("{c:?}") == s)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [store, census, name, required] = args.as_slice() else {
        eprintln!("usage: licence STORE CENSUS_DIR NAME REQUIRED");
        return ExitCode::from(2);
    };
    let Some(required) = rung(required) else {
        eprintln!("unknown rung {required}");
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
    match g.licence(&decls, CLASS, RAIL, required) {
        Ok(l) => {
            println!(
                "LICENSED writers={} weakest={:?} lemma={}",
                l.writers, l.weakest, l.rests_on_lemma
            );
            ExitCode::SUCCESS
        }
        Err(e) => refuse(format!("{e:?}")),
    }
}
