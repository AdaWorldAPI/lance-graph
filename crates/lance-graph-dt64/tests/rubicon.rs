//! The hardcoded Rubicon lifecycle (`0xFFFF :: 0xF6__`) registers from DT64's
//! compiled table, issues a stamped reference to its one method, and refuses
//! any other binding of either classid.

use lance_graph_contract::class_view::is_behaviour_lens;
use lance_graph_contract::ogar_codebook::{split_classid, HARDCODED_BEHAVIOUR};
use lance_graph_dt64::rubicon::{
    register_rubicon, route_on_revision, RubiconView, ADVANCE_ON_REVISION, NEXT_PHASE,
    ROUTE_ON_REVISION, RUBICON_CLASS, RUBICON_FIELDS, RUBICON_LENS, RUBICON_REV,
};
use lance_graph_dt64::{AlgebraRef, BindStore, ClassSchema, Extent, MethodId, Refusal};

#[test]
fn both_classids_sit_in_the_rubicon_concern_range() {
    for (c, right) in [(RUBICON_LENS, 0xF600), (RUBICON_CLASS, 0xF601)] {
        assert_eq!(split_classid(c), (HARDCODED_BEHAVIOUR, right));
        assert!(is_behaviour_lens(c));
    }
}

#[test]
fn the_table_registers_and_issues_an_admissible_reference() {
    let mut store = BindStore::new();
    let view = RubiconView::new();
    register_rubicon(&mut store, &view).expect("the compiled table registers");
    register_rubicon(&mut store, &view).expect("registration is idempotent");

    let word = AlgebraRef {
        lens: RUBICON_LENS,
        word: ADVANCE_ON_REVISION,
    };
    assert_eq!(store.arity(word), Some(3));
    assert_eq!(store.users_of(word), [(RUBICON_CLASS, ROUTE_ON_REVISION)]);

    let r = store
        .method_ref(RUBICON_CLASS, ROUTE_ON_REVISION)
        .expect("a stamped reference");
    let bound = store.admit(&r).expect("admitted");
    assert_eq!(bound, &route_on_revision());
    assert_eq!(bound.effects[0].target, NEXT_PHASE);
    assert_eq!(bound.effects[0].algebra, word);
}

#[test]
fn an_unknown_method_gets_no_reference() {
    let mut store = BindStore::new();
    register_rubicon(&mut store, &RubiconView::new()).unwrap();
    assert!(matches!(
        store.method_ref(RUBICON_CLASS, MethodId(1)),
        Err(Refusal::UnknownMethod { .. })
    ));
    assert!(matches!(
        store.method_ref(RUBICON_LENS, ROUTE_ON_REVISION),
        Err(Refusal::UnknownClass(_))
    ));
}

#[test]
fn another_binding_of_the_class_is_refused() {
    let mut store = BindStore::new();
    let view = RubiconView::new();
    register_rubicon(&mut store, &view).unwrap();
    let mut other = route_on_revision();
    other.effects[0].args.reverse();
    let schema = ClassSchema {
        schema_rev: RUBICON_REV,
        field_count: RUBICON_FIELDS.len(),
        extent: Extent::DR64_CUBE,
    };
    assert_eq!(
        store.register(&view, RUBICON_CLASS, schema, vec![other]),
        Err(Refusal::BehaviourImmutable(RUBICON_CLASS))
    );
}

#[test]
fn the_method_needs_the_lens() {
    // Without the lens declared the method's word has no arity: refused.
    let mut store = BindStore::new();
    let view = RubiconView::new();
    let schema = ClassSchema {
        schema_rev: RUBICON_REV,
        field_count: RUBICON_FIELDS.len(),
        extent: Extent::DR64_CUBE,
    };
    assert!(matches!(
        store.register(&view, RUBICON_CLASS, schema, vec![route_on_revision()]),
        Err(Refusal::UnknownAlgebra { .. })
    ));
}
