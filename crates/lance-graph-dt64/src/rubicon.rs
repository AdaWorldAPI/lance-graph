//! The hardcoded Rubicon lifecycle, concern range `0xFFFF :: 0xF6__`
//! (D-DT64-7 §1a; range claimed for the Rubicon lifecycle 2026-12-12).
//!
//! Hardcoded behaviour is `0xFFFF :: 0xF###` and only DT64 registers it, from
//! compiled tables (D11'', D13'', C1). This module is that table for the
//! Rubicon lifecycle; [`register_rubicon`] is the registration. Like the rest
//! of this crate it executes nothing: it binds the words and the one method,
//! and a caller that holds an admitted [`MethodRef`](crate::MethodRef) runs the
//! word itself.
//!
//! Two classids, because a lens's basis is its words and a class's basis is
//! its data fields (O9 keys both by the full classid):
//!
//! | classid | role | basis |
//! |---|---|---|
//! | [`RUBICON_LENS`] `0xFFFF_F600` | the lens | its words, [`RUBICON_WORDS`] |
//! | [`RUBICON_CLASS`] `0xFFFF_F601` | the class the method is ON | [`RUBICON_FIELDS`] |
//!
//! Word [`ADVANCE_ON_REVISION`] names
//! `lance_graph_contract::kanban::KanbanColumn::advance_on_revision`: from the
//! phase and the revision verdict (its evidential effect and its
//! counterfactual), the next phase. Its operands are the class's fields 0..2,
//! by position; it writes field 3. A code in a field is the contract enum's
//! position, read by the caller; DT64 stores no values.
//!
//! **Position binds; labels are aliases.** A view over these classids
//! supplies the labels; [`RubiconView`] supplies the canonical ones.

use lance_graph_contract::class_view::{ClassId, ClassView, WideFieldMask};
use lance_graph_contract::ogar_codebook::{compose_classid, HARDCODED_BEHAVIOUR};
use lance_graph_contract::ontology::{DisplayTemplate, FieldRef};
use lance_graph_contract::set_rules::{Population, Truth};

use crate::{
    AlgebraRef, Arg, BindStore, ClassSchema, Effect, Extent, MethodBinding, MethodId, Refusal,
    SchemaRev, SigRev, ValueDemand,
};

/// The Rubicon lifecycle lens, `0xFFFF :: 0xF600`.
pub const RUBICON_LENS: u32 = compose_classid(HARDCODED_BEHAVIOUR, 0xF600);

/// The class the Rubicon methods are ON, `0xFFFF :: 0xF601`.
pub const RUBICON_CLASS: u32 = compose_classid(HARDCODED_BEHAVIOUR, 0xF601);

/// Revision of both classids. A changed table is a new classid (D5), never a
/// new revision of this one.
pub const RUBICON_REV: SchemaRev = SchemaRev(1);

/// Word 0 of [`RUBICON_LENS`]: `KanbanColumn::advance_on_revision`.
pub const ADVANCE_ON_REVISION: u8 = 0;

/// The lens's words, by position: `(label, arity)`.
pub const RUBICON_WORDS: [(&str, u8); 1] = [("advance_on_revision", 3)];

/// Field positions of [`RUBICON_CLASS`].
pub const PHASE: u8 = 0;
/// The revision verdict's evidential effect.
pub const EFFECT: u8 = 1;
/// The revision verdict's counterfactual.
pub const COUNTERFACTUAL: u8 = 2;
/// The phase the method writes.
pub const NEXT_PHASE: u8 = 3;

/// The class's fields, by position.
pub const RUBICON_FIELDS: [&str; 4] = ["phase", "effect", "counterfactual", "next_phase"];

/// The one method of [`RUBICON_CLASS`]: route the phase on a revision verdict.
pub const ROUTE_ON_REVISION: MethodId = MethodId(0);

/// The canonical view of both classids: each answers its basis by full
/// classid, and no other classid has one here.
pub struct RubiconView {
    words: Vec<FieldRef>,
    fields: Vec<FieldRef>,
}

impl Default for RubiconView {
    fn default() -> Self {
        Self::new()
    }
}

impl RubiconView {
    pub fn new() -> RubiconView {
        RubiconView {
            words: RUBICON_WORDS
                .iter()
                .map(|(l, _)| FieldRef::new(format!("lg:rubicon/word/{l}"), *l))
                .collect(),
            fields: RUBICON_FIELDS
                .iter()
                .map(|l| FieldRef::new(format!("lg:rubicon/{l}"), *l))
                .collect(),
        }
    }
}

impl ClassView for RubiconView {
    fn fields(&self, _class: ClassId) -> &[FieldRef] {
        &[]
    }
    fn lens_fields(&self, lens: u32) -> Option<&[FieldRef]> {
        match lens {
            RUBICON_LENS => Some(&self.words),
            RUBICON_CLASS => Some(&self.fields),
            _ => None,
        }
    }
    fn template(&self, _class: ClassId) -> DisplayTemplate {
        DisplayTemplate::Detail
    }
    fn dolce_category_id(&self, _class: ClassId) -> u8 {
        0
    }
}

/// The binding of [`ROUTE_ON_REVISION`]: ON a change of the phase or of the
/// verdict, unguarded, reads fields 0..2, writes [`NEXT_PHASE`] through
/// [`ADVANCE_ON_REVISION`].
pub fn route_on_revision() -> MethodBinding {
    let reads = [PHASE, EFFECT, COUNTERFACTUAL];
    MethodBinding {
        id: ROUTE_ON_REVISION,
        sig_rev: SigRev(1),
        name: "route_on_revision".to_string(),
        on: WideFieldMask::from_positions(&reads),
        when: None,
        reads: WideFieldMask::from_positions(&reads),
        effects: vec![Effect {
            target: NEXT_PHASE,
            algebra: AlgebraRef {
                lens: RUBICON_LENS,
                word: ADVANCE_ON_REVISION,
            },
            args: reads.iter().map(|&p| Arg::Field(p)).collect(),
        }],
        population: Population::Distinct,
        truth: Truth::TwoValued,
        demand: ValueDemand::Values,
    }
}

/// Register the Rubicon lifecycle in `store`: the lens, then the class and its
/// method, both read through `view`. Idempotent; a store that already holds a
/// different binding for either classid refuses (D5).
pub fn register_rubicon<V: ClassView + ?Sized>(
    store: &mut BindStore,
    view: &V,
) -> Result<(), Refusal> {
    store.declare_algebra(
        RUBICON_LENS,
        RUBICON_REV,
        Extent::DR64_CUBE,
        RUBICON_WORDS.iter().map(|&(_, a)| a).collect(),
    )?;
    store.register(
        view,
        RUBICON_CLASS,
        ClassSchema {
            schema_rev: RUBICON_REV,
            field_count: RUBICON_FIELDS.len(),
            extent: Extent::DR64_CUBE,
        },
        vec![route_on_revision()],
    )
}
