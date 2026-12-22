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

/// The class IRI of an FMAID, as FMA 5.1.0 spells it.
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
