//! The facial binding against the official FMA release.
//!
//! `fma.owl` is not in the repository (208 MB, licence not settled; see
//! `LICENSES/FMA.txt`), so the test is ignored:
//!
//! ```text
//! curl -L -o fma.owl http://purl.org/sig/ont/fma.owl
//! FMA_OWL=$PWD/fma.owl cargo test --release --manifest-path \
//!     crates/lance-graph-ontology/Cargo.toml --test fma_face_binding -- --ignored
//! ```
#![cfg(not(miri))]

use std::collections::HashMap;

use lance_graph_contract::manifest::OGIT;
use lance_graph_contract::rail_geometry::RAIL_PAIR_LEVELS;
use lance_graph_ontology::fma_face::{
    CERVICAL_SPINE, FACE_PARTS, HEAD_JOINT, JAW_JOINT, MANDIBLE, MUSCLES, SKULL,
};
use lance_graph_ontology::{fma_iri, hydrate_fma_from, OntologyRegistry};

/// Levels of a 16-level rail (one byte per level in a 16-byte register).
const HHTL16_LEVELS: usize = 16;

#[test]
#[ignore = "needs FMA_OWL (fma.owl 5.1.0)"]
fn every_bound_class_is_the_fma_class_it_names() {
    let path = std::path::PathBuf::from(std::env::var_os("FMA_OWL").expect("FMA_OWL"));
    let registry = OntologyRegistry::new_in_memory();
    let g = hydrate_fma_from(&path, &registry).expect("FMA hydrates");
    assert_eq!(g, OGIT::FMA_V1.0);
    let bundle = registry.bundle_for(g).expect("bundle");
    assert_eq!(bundle.inherits_from, Some(OGIT::DOLCE_V1.0));
    assert!(bundle.entity_count() > 100_000, "{}", bundle.entity_count());

    // Labels and the is_a parent, read from the same file.
    let bytes = std::fs::read(&path).expect("read");
    let (mut label, mut parent) = (HashMap::new(), HashMap::new());
    for t in oxrdfxml::RdfXmlParser::new().for_slice(&bytes) {
        let t = t.expect("triple");
        let oxrdf::NamedOrBlankNode::NamedNode(s) = &t.subject else {
            continue;
        };
        match (t.predicate.as_str(), &t.object) {
            ("http://www.w3.org/2000/01/rdf-schema#label", oxrdf::Term::Literal(l)) => {
                label.insert(s.as_str().to_string(), l.value().to_string());
            }
            ("http://www.w3.org/2000/01/rdf-schema#subClassOf", oxrdf::Term::NamedNode(o)) => {
                let old = parent.insert(s.as_str().to_string(), o.as_str().to_string());
                assert!(old.is_none(), "{s} has two is_a parents");
            }
            _ => {}
        }
    }
    let named = |fmaid: u32, want: &str| {
        let iri = fma_iri(fmaid);
        assert!(registry.resolve_iri_in(g, &iri).is_some(), "{iri}");
        assert_eq!(label.get(&iri).map(String::as_str), Some(want), "{iri}");
    };
    named(SKULL, "Skull");
    named(MANDIBLE, "Mandible");
    named(JAW_JOINT, "Temporomandibular joint");
    named(HEAD_JOINT, "Atlanto-occipital joint");
    named(CERVICAL_SPINE, "Cervical vertebral column");
    for m in &MUSCLES {
        named(m.fmaid, m.label);
        for id in m.origins.iter().chain(m.insertions) {
            assert!(label.contains_key(&fma_iri(*id)), "{}: {id}", m.label);
        }
    }
    for p in &FACE_PARTS {
        named(p.fmaid, p.label);
        let mut at = fma_iri(p.fmaid);
        let mut levels = 1;
        while let Some(up) = parent.get(&at) {
            at = up.clone();
            levels += 1;
        }
        println!("{:<22} {levels} is_a levels", p.label);
        assert!(
            levels > RAIL_PAIR_LEVELS && levels <= HHTL16_LEVELS,
            "{}: {levels} levels",
            p.label
        );
    }
}
