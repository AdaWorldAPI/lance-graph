//! # `class_resolver` — the ontology-side `impl ClassView` (the "parser" over the OGIT cache).
//!
//! This is the layer the contract [`ClassView`](lance_graph_contract::class_view::ClassView)
//! trait inverts onto: the contract owns the *vocabulary* (FieldMask presence bits,
//! the resolver trait); this crate owns the *answers* — it resolves a `class_id`
//! into its shape (template, DOLCE category, field labels) **late, from the live
//! `OntologyRegistry` cache**, so the SoA row never stores a label.
//!
//! ## What "meta lookup" means here (vs the leaf hashtable)
//!
//! [`OntologyRegistry`] today is the hashtable doing *single* lookups:
//! `enumerate_first_with_entity_type_id(class_id) -> MappingRow` is one key → one
//! row. [`RegistryClassView`] composes that leaf lookup with the per-class
//! [`ObjectView`](lance_graph_contract::ontology::ObjectView) field-set into the
//! *meta* lookup the class needs: `class_id -> (ordered fields + labels + template
//! + DOLCE)`.
//!
//! ## Honest scope (what resolves today vs what's deferred)
//!
//! - **Resolves live from the cache:** the class's *existence* + its DOLCE category
//!   (via [`classify_odoo`] over the row's OGIT URI — OD-DOLCE "use the ontology
//!   cache") + its render template.
//! - **Field-set is supplied, not yet enumerated:** a `MappingRow` is a single
//!   entity's leaf row; it does **not** carry an enumerated field-set with labels.
//!   That enumeration is the deferred D-CLS structural-signature audit. Until it
//!   lands, the per-class `ObjectView`s are passed in (the bit-basis), and this
//!   adapter resolves everything *else* from the cache. No field-set is fabricated.

use std::cell::RefCell;
use std::collections::HashMap;

use lance_graph_contract::class_view::{ClassId, ClassView};
use lance_graph_contract::ontology::{DisplayTemplate, FieldRef, ObjectView};

use crate::hydrators::dolce_odoo::{classify_odoo, DolceCategory};
use crate::registry::OntologyRegistry;

/// Stable `u8` ids for the DOLCE upper categories — the opaque category id the
/// contract [`ClassView::dolce_category_id`] returns (the contract has no DOLCE
/// enum; consumers map this back). Positions are append-only (N3 discipline).
///
/// [`ClassView::dolce_category_id`]: lance_graph_contract::class_view::ClassView::dolce_category_id
pub mod dolce_id {
    /// DOLCE Endurant (persistent stateful object) — the default.
    pub const ENDURANT: u8 = 0;
    /// DOLCE Perdurant (event / process).
    pub const PERDURANT: u8 = 1;
    /// DOLCE Quality (inhering property — VAT rate, currency).
    pub const QUALITY: u8 = 2;
    /// DOLCE Abstract object (template, OGIT class).
    pub const ABSTRACT: u8 = 3;
}

/// Map a resolved [`DolceCategory`] to its stable `u8` id (the cache's opaque
/// category id, per the contract `ClassView` contract).
fn dolce_to_id(c: DolceCategory) -> u8 {
    match c {
        DolceCategory::Endurant => dolce_id::ENDURANT,
        DolceCategory::Perdurant => dolce_id::PERDURANT,
        DolceCategory::Quality => dolce_id::QUALITY,
        DolceCategory::AbstractEntity => dolce_id::ABSTRACT,
    }
}

/// The ontology-side [`ClassView`] — resolves a class's shape from the live cache.
///
/// Holds a borrow of the [`OntologyRegistry`] (the cache) plus the per-class
/// [`ObjectView`] field-sets (the bit-basis the registry does not yet enumerate).
/// It RESOLVES; it does not STORE labels on any row (classes.md:39).
pub struct RegistryClassView<'a> {
    registry: &'a OntologyRegistry,
    /// `class_id -> its ObjectView` (ordered fields + template). The field
    /// enumeration is the deferred D-CLS audit; supplied here as the bit-basis.
    views: HashMap<ClassId, ObjectView>,
    /// `class_id -> every revision of its registered field basis`, revision
    /// `n` at index `n - 1` (see [`crate::field_basis`]). Answers
    /// [`ClassView::fields_at`]. Empty for a view built with [`Self::new`].
    history: HashMap<ClassId, Vec<Vec<FieldRef>>>,
    /// Empty fallback so `fields()` can return a `&[FieldRef]` for unknown classes.
    empty: Vec<FieldRef>,
    /// Memo of `class_id -> resolved DOLCE id`. A class's DOLCE category is stable
    /// (its OGIT URI does not change), and the underlying registry lookup is an
    /// O(n) scan + full `MappingRow` clone (`registry::enumerate_first_with_entity_type_id`
    /// — a known perf gap; the `by_entity_type_id` index is a deferred registry slice).
    /// Memoizing here makes the scan happen at most once per class, not per render call.
    dolce_memo: RefCell<HashMap<ClassId, u8>>,
}

impl<'a> RegistryClassView<'a> {
    /// Build over the live registry with the per-class field-set views.
    pub fn new(registry: &'a OntologyRegistry, views: HashMap<ClassId, ObjectView>) -> Self {
        Self {
            registry,
            views,
            history: HashMap::new(),
            empty: Vec::new(),
            dolce_memo: RefCell::new(HashMap::new()),
        }
    }

    /// A snapshot of each class's field basis as the registry recorded it
    /// ([`OntologyRegistry::field_basis_histories`]) when this is called. A
    /// revision registered later is not seen: rebuild the view after
    /// registering. (Existence and DOLCE are still read from the registry.)
    /// From that snapshot,
    /// [`ClassView::fields`] answers the latest revision and
    /// [`ClassView::fields_at`] every earlier one. Nothing is supplied by the
    /// caller and nothing is sorted: positions are the registered ones.
    ///
    /// A retired position keeps its field reference, so every position keeps
    /// its meaning in every revision. Whether a slot is retired is answered by
    /// the registry, not by this view.
    pub fn from_registry(registry: &'a OntologyRegistry) -> Self {
        let mut views = HashMap::new();
        let mut history = HashMap::new();
        for (class, revisions) in registry.field_basis_histories() {
            let revisions: Vec<Vec<FieldRef>> = revisions
                .iter()
                .map(|basis| basis.iter().map(|s| s.field_ref()).collect())
                .collect();
            if let Some(latest) = revisions.last() {
                views.insert(
                    class,
                    ObjectView::new(DisplayTemplate::Card, latest.clone()),
                );
            }
            history.insert(class, revisions);
        }
        Self {
            registry,
            views,
            history,
            empty: Vec::new(),
            dolce_memo: RefCell::new(HashMap::new()),
        }
    }

    /// Does the cache know this class? (a real leaf lookup against the registry)
    pub fn is_known(&self, class: ClassId) -> bool {
        self.registry
            .enumerate_first_with_entity_type_id(class)
            .is_some()
    }
}

impl ClassView for RegistryClassView<'_> {
    fn fields(&self, class: ClassId) -> &[FieldRef] {
        self.views
            .get(&class)
            .map(|v| v.fields.as_slice())
            .unwrap_or(&self.empty)
    }

    fn fields_at(&self, class: ClassId, schema_rev: u32) -> Option<&[FieldRef]> {
        let index = usize::try_from(schema_rev).ok()?.checked_sub(1)?;
        self.history
            .get(&class)
            .and_then(|revisions| revisions.get(index))
            .map(Vec::as_slice)
    }

    fn template(&self, class: ClassId) -> DisplayTemplate {
        self.views
            .get(&class)
            .map(|v| v.display_template.clone())
            // Default render is the compact Card when no per-class view is supplied.
            .unwrap_or(DisplayTemplate::Card)
    }

    fn dolce_category_id(&self, class: ClassId) -> u8 {
        if let Some(&id) = self.dolce_memo.borrow().get(&class) {
            return id;
        }
        // Resolve DOLCE LATE from the cache: class_id -> MappingRow -> OGIT URI ->
        // classify_odoo. Never stored on the row (OD-DOLCE "use the ontology cache").
        let id = match self.registry.enumerate_first_with_entity_type_id(class) {
            Some(row) => dolce_to_id(classify_odoo(row.ogit_uri.as_str())),
            // Unknown class → the default persistent-object category.
            None => dolce_id::ENDURANT,
        };
        self.dolce_memo.borrow_mut().insert(class, id);
        id
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lance_graph_contract::class_view::FieldMask;
    use lance_graph_contract::ontology::DisplayTemplate;

    fn invoice_view() -> ObjectView {
        ObjectView::new(
            DisplayTemplate::Detail,
            vec![
                FieldRef::new("amount_total", "Total"),
                FieldRef::new("amount_tax", "Tax"),
                FieldRef::new("partner_id", "Partner"),
            ],
        )
    }

    #[test]
    fn resolves_field_set_and_template_from_supplied_view() {
        let reg = OntologyRegistry::new_in_memory();
        let mut views = HashMap::new();
        views.insert(7u16, invoice_view());
        let cv = RegistryClassView::new(&reg, views);

        // The class's ordered field-set IS the bit basis (positions 0/1/2).
        assert_eq!(cv.field_count(7), 3);
        assert_eq!(cv.field_label(7, 0), Some("Total"));
        assert_eq!(cv.field_label(7, 2), Some("Partner"));
        assert_eq!(cv.template(7), DisplayTemplate::Detail);

        // Unknown class: empty field-set, default Card template — no panic.
        assert_eq!(cv.field_count(999), 0);
        assert_eq!(cv.template(999), DisplayTemplate::Card);
    }

    #[test]
    fn projects_above_an_agnostic_class_mask_with_labels_from_the_resolver() {
        let reg = OntologyRegistry::new_in_memory();
        let mut views = HashMap::new();
        views.insert(7u16, invoice_view());
        let cv = RegistryClassView::new(&reg, views);

        // The "SoA" supplies only (class_id=7, mask). Tax (pos 1) is off.
        let mask = FieldMask::from_positions(&[0, 2]);
        let rendered: Vec<&str> = cv
            .project(7, mask)
            .filter(|(_, present)| *present)
            .map(|(f, _)| f.label.as_str())
            .collect();
        assert_eq!(
            rendered,
            vec!["Total", "Partner"],
            "labels resolved by the meta-DTO above the SoA; off-bit Tax skipped"
        );
    }

    #[test]
    fn dolce_resolves_from_the_cache_not_the_row() {
        // Empty registry → unknown class falls back to the default category, and
        // `is_known` honestly reports the leaf lookup miss (no fabrication).
        let reg = OntologyRegistry::new_in_memory();
        let cv = RegistryClassView::new(&reg, HashMap::new());
        assert!(!cv.is_known(7), "empty cache: class is not known");
        assert_eq!(
            cv.dolce_category_id(7),
            dolce_id::ENDURANT,
            "unknown class → default persistent-object category"
        );
        // Memoized: a second call returns the same id (and skips the O(n) re-scan).
        assert_eq!(cv.dolce_category_id(7), dolce_id::ENDURANT);
    }

    /// DT64 reads a basis with `view.fields(view_class(classid))`, and
    /// `view_class` is `classid_concept`: the canon half under the codebook's
    /// active split. Keyed by that half, the field basis resolves.
    ///
    /// DEFECT, pinned as it stands (not fixed here): `dolce_category_id` and
    /// `is_known` look the same key up as the registry's `entity_type_id`,
    /// which is minted in append order and is not the OGAR concept. The
    /// category of a registered class is therefore unreachable through the
    /// concept key. When the registry learns a concept → entity_type link,
    /// this test fails and must be re-pinned.
    #[test]
    fn concept_half_keys_the_basis_but_not_the_registry_category() {
        use crate::namespace::OgitUri;
        use crate::{MappingProposal, MappingProposalKind};
        use lance_graph_contract::ogar_codebook::{classid_concept, compose_classid};
        use lance_graph_contract::property::{Marking, Schema};

        let uri = "ogit.Odoo:account.move";
        assert_eq!(classify_odoo(uri), DolceCategory::Perdurant, "precondition");
        let parsed = OgitUri::parse(uri).unwrap();
        let reg = OntologyRegistry::new_in_memory();
        let handle = reg
            .append_mapping(MappingProposal {
                public_name: "AccountMove".into(),
                bridge_id: "odoo".into(),
                namespace: parsed.namespace().unwrap().to_string(),
                ogit_uri: parsed,
                kind: MappingProposalKind::Entity {
                    schema: Schema::builder("account.move").build(),
                    fields: Vec::new(),
                },
                marking: Marking::Internal,
                confidence: 1.0,
                source_uri: "test://account.move".into(),
                checksum: "ck-account.move".into(),
                created_by: "test".into(),
            })
            .unwrap();
        let entity_type = handle.schema_ptr.entity_type_id();

        let concept: ClassId = 0x0C1C;
        let classid = compose_classid(concept, 1);
        assert_eq!(classid_concept(classid), concept);
        assert_ne!(classid as u16, concept, "the low half is not the key");

        let mut views = HashMap::new();
        views.insert(classid_concept(classid), invoice_view());
        let cv = RegistryClassView::new(&reg, views);

        // Compatible: the basis DT64 reads.
        assert_eq!(cv.fields(classid_concept(classid)).len(), 3);
        assert!(cv.fields(classid as u16).is_empty());

        // The defect: the concept key misses the registered row.
        assert_ne!(entity_type, concept);
        assert!(!cv.is_known(concept));
        assert_eq!(cv.dolce_category_id(concept), dolce_id::ENDURANT);
        assert!(cv.is_known(entity_type));
        assert_eq!(cv.dolce_category_id(entity_type), dolce_id::PERDURANT);
    }

    #[test]
    fn dolce_id_mapping_is_total_and_stable() {
        assert_eq!(dolce_to_id(DolceCategory::Endurant), dolce_id::ENDURANT);
        assert_eq!(dolce_to_id(DolceCategory::Perdurant), dolce_id::PERDURANT);
        assert_eq!(dolce_to_id(DolceCategory::Quality), dolce_id::QUALITY);
        assert_eq!(
            dolce_to_id(DolceCategory::AbstractEntity),
            dolce_id::ABSTRACT
        );
    }
}
