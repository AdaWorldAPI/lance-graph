//! The register law of a class's ordered field basis.
//!
//! `ClassView::fields(class)[i]` is the stable register position `i` (N3
//! append-only, `lance_graph_contract::class_view`). This module is the one
//! place that law is checked, when a class declares its fields through the
//! registry's append path ([`crate::OntologyRegistry::append_mapping`] and TTL
//! hydration).
//!
//! A field is identified by its `predicate_iri`. Its `label` is presentation:
//! changing it never moves the field. A declaration is the class's ordered
//! field list as its source states it (an OGIT entity's `mandatory`,
//! `optional` and `indexed` RDF lists, see `ttl_parse`). Against the class's
//! current basis it is:
//!
//! - **the same basis**: no new revision;
//! - **an extension**: every already registered field keeps its position,
//!   new fields take the next positions in declared order, fields the
//!   declaration leaves out stay at their position as retired slots, and a
//!   retired field declared again is revived at its own position;
//! - **refused** when it would move a registered field: a reorder, a new
//!   field declared before a registered one (which would shift that field,
//!   or put a new predicate into a retired position), or a predicate declared
//!   twice.
//!
//! Positions are therefore never moved, compacted or reused. Revision `n`
//! (1-based) is the `n`-th distinct basis a class was given; every revision
//! stays readable (`ClassView::fields_at`).

use lance_graph_contract::ontology::FieldRef;
use std::collections::HashMap;

/// One register position of a class's field basis.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FieldSlot {
    /// The field's identity.
    pub predicate_iri: String,
    /// Its display label at this revision.
    pub label: String,
    /// The field was left out of the declaration that made this revision. Its
    /// position stays reserved for it and is never given to another field.
    pub retired: bool,
}

impl FieldSlot {
    /// The slot as the contract's field reference.
    #[must_use]
    pub fn field_ref(&self) -> FieldRef {
        FieldRef::new(self.predicate_iri.clone(), self.label.clone())
    }
}

/// Why a declaration was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BasisRefusal {
    /// The declaration names the same predicate twice.
    Duplicate { predicate_iri: String },
    /// Two registered fields are declared in an order other than their
    /// positions.
    Reorder {
        predicate_iri: String,
        position: usize,
        after: usize,
    },
    /// A new field is declared before the registered field at `position`; it
    /// could only be placed by moving that field or reusing a position.
    InsertBefore {
        new_iri: String,
        predicate_iri: String,
        position: usize,
    },
}

impl std::fmt::Display for BasisRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BasisRefusal::Duplicate { predicate_iri } => {
                write!(f, "predicate {predicate_iri} declared twice")
            }
            BasisRefusal::Reorder {
                predicate_iri,
                position,
                after,
            } => write!(
                f,
                "reorder refused: {predicate_iri} holds position {position} but is declared after position {after}"
            ),
            BasisRefusal::InsertBefore {
                new_iri,
                predicate_iri,
                position,
            } => write!(
                f,
                "new field {new_iri} declared before {predicate_iri} (position {position}); fields only append"
            ),
        }
    }
}

/// The basis that follows `current` when a class declares `declared`, or
/// `Ok(None)` when nothing changes. See the module documentation for the law.
///
/// # Errors
///
/// A [`BasisRefusal`] when the declaration would move a registered field.
pub fn next_basis(
    current: Option<&[FieldSlot]>,
    declared: &[FieldRef],
) -> Result<Option<Vec<FieldSlot>>, BasisRefusal> {
    let mut seen: HashMap<&str, ()> = HashMap::with_capacity(declared.len());
    for d in declared {
        if seen.insert(d.predicate_iri.as_str(), ()).is_some() {
            return Err(BasisRefusal::Duplicate {
                predicate_iri: d.predicate_iri.clone(),
            });
        }
    }
    let Some(current) = current else {
        return Ok(Some(
            declared
                .iter()
                .map(|d| FieldSlot {
                    predicate_iri: d.predicate_iri.clone(),
                    label: d.label.clone(),
                    retired: false,
                })
                .collect(),
        ));
    };
    let position: HashMap<&str, usize> = current
        .iter()
        .enumerate()
        .map(|(i, s)| (s.predicate_iri.as_str(), i))
        .collect();

    let mut next: Vec<FieldSlot> = current
        .iter()
        .map(|s| FieldSlot {
            retired: true,
            ..s.clone()
        })
        .collect();
    let mut last: Option<usize> = None;
    let mut first_new: Option<&str> = None;
    for d in declared {
        match position.get(d.predicate_iri.as_str()) {
            Some(&p) => {
                if let Some(new_iri) = first_new {
                    return Err(BasisRefusal::InsertBefore {
                        new_iri: new_iri.to_string(),
                        predicate_iri: d.predicate_iri.clone(),
                        position: p,
                    });
                }
                if let Some(after) = last.filter(|&l| p < l) {
                    return Err(BasisRefusal::Reorder {
                        predicate_iri: d.predicate_iri.clone(),
                        position: p,
                        after,
                    });
                }
                last = Some(p);
                next[p].label = d.label.clone();
                next[p].retired = false;
            }
            None => {
                first_new.get_or_insert(d.predicate_iri.as_str());
                next.push(FieldSlot {
                    predicate_iri: d.predicate_iri.clone(),
                    label: d.label.clone(),
                    retired: false,
                });
            }
        }
    }
    Ok((next.as_slice() != current).then_some(next))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decl(iris: &[&str]) -> Vec<FieldRef> {
        iris.iter().map(|i| FieldRef::new(*i, *i)).collect()
    }

    fn iris(b: &[FieldSlot]) -> Vec<(&str, bool)> {
        b.iter()
            .map(|s| (s.predicate_iri.as_str(), s.retired))
            .collect()
    }

    #[test]
    fn the_first_declaration_is_taken_in_declared_order() {
        let b = next_basis(None, &decl(&["c", "a", "b"])).unwrap().unwrap();
        assert_eq!(iris(&b), [("c", false), ("a", false), ("b", false)]);
    }

    #[test]
    fn an_unchanged_declaration_makes_no_revision() {
        let b = next_basis(None, &decl(&["a", "b"])).unwrap().unwrap();
        assert_eq!(next_basis(Some(&b), &decl(&["a", "b"])).unwrap(), None);
    }

    #[test]
    fn new_fields_append_and_keep_every_position() {
        let b = next_basis(None, &decl(&["a", "b"])).unwrap().unwrap();
        let n = next_basis(Some(&b), &decl(&["a", "b", "x", "y"]))
            .unwrap()
            .unwrap();
        assert_eq!(
            iris(&n),
            [("a", false), ("b", false), ("x", false), ("y", false)]
        );
    }

    #[test]
    fn a_left_out_field_is_retired_in_place_and_can_be_revived() {
        let b = next_basis(None, &decl(&["a", "b", "c"])).unwrap().unwrap();
        let n = next_basis(Some(&b), &decl(&["a", "c"])).unwrap().unwrap();
        assert_eq!(iris(&n), [("a", false), ("b", true), ("c", false)]);
        let r = next_basis(Some(&n), &decl(&["a", "b", "c"]))
            .unwrap()
            .unwrap();
        assert_eq!(iris(&r), [("a", false), ("b", false), ("c", false)]);
    }

    #[test]
    fn a_label_change_keeps_positions() {
        let b = next_basis(None, &decl(&["a", "b"])).unwrap().unwrap();
        let relabelled = vec![FieldRef::new("a", "A"), FieldRef::new("b", "b")];
        let n = next_basis(Some(&b), &relabelled).unwrap().unwrap();
        assert_eq!(iris(&n), iris(&b));
        assert_eq!(n[0].label, "A");
    }

    #[test]
    fn a_reorder_is_refused() {
        let b = next_basis(None, &decl(&["a", "b", "c"])).unwrap().unwrap();
        assert!(matches!(
            next_basis(Some(&b), &decl(&["a", "c", "b"])),
            Err(BasisRefusal::Reorder {
                position: 1,
                after: 2,
                ..
            })
        ));
    }

    #[test]
    fn a_new_field_before_a_registered_one_is_refused() {
        // Compaction after a deletion and reuse of a retired position both
        // take this shape: `x` would sit where `b` was.
        let b = next_basis(None, &decl(&["a", "b", "c"])).unwrap().unwrap();
        assert!(matches!(
            next_basis(Some(&b), &decl(&["a", "x", "c"])),
            Err(BasisRefusal::InsertBefore { position: 2, .. })
        ));
    }

    #[test]
    fn a_predicate_declared_twice_is_refused() {
        assert!(matches!(
            next_basis(None, &decl(&["a", "a"])),
            Err(BasisRefusal::Duplicate { .. })
        ));
    }
}
