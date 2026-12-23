//! FMA (Foundational Model of Anatomy, `http://purl.org/sig/ont/fma.owl`)
//! hydration glue.
//!
//! The FMA file is **not in this repository**: it is 208 MB, and its licence is
//! not settled (see `LICENSES/FMA.txt`). There is therefore no default path;
//! the caller passes a local copy. The binding of facial parts to FMA classes
//! is [`crate::fma_face`] and needs no file.

use std::path::Path;

use lance_graph_contract::manifest::OGIT;

use super::owl::{HydrateErr, MetaStructureHydrator, OwlHydrator};
use crate::registry::OntologyRegistry;

const FMA_EDGE_WHITELIST: &[&str] = &[
    "http://www.w3.org/2000/01/rdf-schema#subClassOf",
    "http://purl.org/sig/ont/fma/regional_part_of",
    "http://purl.org/sig/ont/fma/constitutional_part_of",
    "http://purl.org/sig/ont/fma/member_of",
    "http://purl.org/sig/ont/fma/articulates_with",
    "http://purl.org/sig/ont/fma/has_origin",
    "http://purl.org/sig/ont/fma/has_insertion",
    "http://purl.org/sig/ont/fma/nerve_supply",
];

/// The class IRI of an FMAID without leading zeros.
///
/// Some FMA 5.1.0 IRIs do carry them (`fma0323677`); those cannot be built from
/// a number.
#[must_use]
pub fn fma_iri(fmaid: u32) -> String {
    format!("http://purl.org/sig/ont/fma/fma{fmaid}")
}

/// Hydrate a local copy of `fma.owl` as `OGIT::FMA_V1`.
///
/// # Errors
/// An unreadable or malformed file, or a registry that refuses the slot.
pub fn hydrate_fma_from(owl_path: &Path, registry: &OntologyRegistry) -> Result<u32, HydrateErr> {
    let g = OGIT::FMA_V1.0;
    OwlHydrator {
        g,
        version: OGIT::FMA_V1.1,
        domain_name: "fma".to_string(),
        inherits_from: Some(OGIT::DOLCE_V1.0),
        starting_entity_id: 100,
    }
    .hydrate(owl_path, registry)?;
    registry
        .register_edge_types(g, FMA_EDGE_WHITELIST)
        .map_err(|reason| HydrateErr::Registry { g, reason })?;
    Ok(g)
}

#[cfg(test)]
mod tests {
    use super::*;

    const OWL: &str = r#"<?xml version="1.0"?>
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
         xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#"
         xmlns:owl="http://www.w3.org/2002/07/owl#">
  <owl:Class rdf:about="http://purl.org/sig/ont/fma/fma52748">
    <rdfs:label>Mandible</rdfs:label>
  </owl:Class>
</rdf:RDF>"#;

    #[test]
    fn a_local_file_registers_the_fma_slot_with_its_parent_and_edges() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("fma.owl");
        std::fs::write(&path, OWL).unwrap();
        let registry = OntologyRegistry::new_in_memory();
        let g = hydrate_fma_from(&path, &registry).expect("hydrates");
        assert_eq!(g, OGIT::FMA_V1.0);
        let bundle = registry.bundle_for(g).expect("registered");
        assert_eq!(bundle.version, OGIT::FMA_V1.1);
        assert_eq!(bundle.inherits_from, Some(OGIT::DOLCE_V1.0));
        assert_eq!(bundle.edge_types, FMA_EDGE_WHITELIST);
        assert!(bundle.resolve_iri(&fma_iri(52748)).is_some());
        assert!(bundle.resolve_iri(&fma_iri(1)).is_none());
    }

    #[test]
    fn a_missing_file_is_an_io_error_and_registers_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let registry = OntologyRegistry::new_in_memory();
        let err = hydrate_fma_from(&dir.path().join("none.owl"), &registry);
        assert!(matches!(err, Err(HydrateErr::Io { .. })));
        assert!(registry.bundle_for(OGIT::FMA_V1.0).is_none());
    }
}
