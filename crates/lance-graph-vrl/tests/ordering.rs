//! Tiny recipes that pin a recipe's ordering, which is its configuration:
//!
//! - the fields it reads are a set of `ClassView` field positions, kept in
//!   ascending order; reordering statements that only read leaves it
//!   unchanged, but an assignment that rebinds a path changes which field a
//!   later statement reads, so the set can follow statement order there;
//! - its outputs come in name order (VRL's object key order), whatever the
//!   order of the statements that assign them, and `Rows` columns follow it;
//! - statement order decides what a path reads (VRL mutates the event in
//!   place), never the order of the outputs or the rows kept.
//!
//! Fields of the fixture class: 0 `key`, 1 `status`, 2 `region`, 3 `amount`,
//! 4 `code`.

mod common;

use common::{all_fields, bind, witness, Source, View, VIEW_CLASS};
use lance_graph_vrl::{Datum, Recipe};

fn compile(src: &str) -> Recipe {
    Recipe::compile(src, &View::new(), VIEW_CLASS).unwrap()
}

/// FAILS IF the outputs follow statement order, or `Rows` columns do not
/// follow the outputs.
#[test]
fn outputs_come_in_name_order_whatever_the_statement_order() {
    let zfirst = compile(".z = .key\n.a = .properties.amount.value");
    let afirst = compile(".a = .properties.amount.value\n.z = .key");
    assert_eq!(zfirst.outputs(), vec!["a", "z"]);
    assert_eq!(afirst.outputs(), zfirst.outputs());

    let source = Source::random(150, 3);
    let world = bind(&source, &all_fields());
    let w = witness(&world, &source);
    let rows = zfirst.materialize_rows(&w).unwrap();
    assert_eq!(rows.names(), ["a", "z"]);
    for r in 0..rows.len() {
        let at = rows.positions()[r] as usize;
        assert_eq!(
            rows.get(r, 0),
            Datum::I32(source.lanes[3][at]),
            "column 0 is .a = amount"
        );
        assert_eq!(
            rows.get(r, 1),
            Datum::I32(source.lanes[0][at]),
            "column 1 is .z = key"
        );
    }
}

/// FAILS IF the read set depends on statement order or is not the field
/// positions the recipe names.
#[test]
fn the_read_set_does_not_depend_on_statement_order() {
    let a = compile(".a = .properties.amount.value\nif .properties.status.value == 2 { abort }");
    let b = compile("if .properties.status.value == 2 { abort }\n.a = .properties.amount.value");
    for r in [&a, &b] {
        assert_eq!(r.fields().count(), 2);
        assert!(r.fields().has(1) && r.fields().has(3));
        assert!(!r.fields().has(0) && !r.fields().has(2));
    }
}

/// FAILS IF a path ignores an earlier in-place assignment, or if that order
/// leaks into the output order.
#[test]
fn statement_order_decides_what_a_path_reads() {
    // `.key` is reassigned first, so `.x` reads amount.
    let after = compile(".key = .properties.amount.value\n.x = .key");
    // `.x` reads `.key` before it is reassigned.
    let before = compile(".x = .key\n.key = .properties.amount.value");
    assert_eq!(after.output_field("x"), Some(3));
    assert_eq!(before.output_field("x"), Some(0));
    assert_eq!(after.outputs(), vec!["key", "x"]);
    assert_eq!(before.outputs(), vec!["key", "x"]);
}

/// FAILS IF the order of aborts changes which rows are kept, dropped or
/// unknown. Some rows hold absent values, so all three are non-empty.
#[test]
fn the_order_of_aborts_does_not_change_the_answer() {
    let mut source = Source::random(300, 11);
    source.set_absent(1, (0..300).step_by(7));
    let world = bind(&source, &all_fields());
    let w = witness(&world, &source);
    let one = compile(
        ".a = .properties.amount.value\nif .properties.status.value == 1 { abort }\nif .properties.amount.value < 0 { abort }",
    );
    let two = compile(
        ".a = .properties.amount.value\nif .properties.amount.value < 0 { abort }\nif .properties.status.value == 1 { abort }",
    );
    let (kept, unknown) = (one.count(&w).unwrap(), one.count_unknown(&w).unwrap());
    assert!(
        kept > 0 && unknown > 0 && kept + unknown < 300,
        "{kept} {unknown}"
    );
    assert_eq!(two.count(&w).unwrap(), kept);
    assert_eq!(two.count_unknown(&w).unwrap(), unknown);
    assert_eq!(two.sum(&w, "a").unwrap(), one.sum(&w, "a").unwrap());
}
