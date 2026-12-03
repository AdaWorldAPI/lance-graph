//! S10: the fact-to-dimension lookup (D-METHOD-COORDINATE-1's XVERWEIS) over
//! two intake tables. The fact rows carry an actor key; the dimension is the
//! tenant's identity table, one row per immutable key. Many fact rows share one
//! identity, so the relation is many-to-one: every reference resolves to one
//! coordinate, or to no row. The fact side is a message relation that keeps
//! several entries per message (receive, deliver), each kept, none dropped.

use lance_graph_intake::{IntakeRefusal, ShapeConfig, Table};
use lance_graph_vrl::{Datum, Recipe, Refusal, Rows, Witness, NO_ROW};

const FACT: u32 = 0x2B07_0002;
const DIM: u32 = 0x2B07_0003;

/// The identity dimension: key, display name, status code (absent for 30).
fn identities() -> Table {
    let rows: Vec<Vec<Option<&str>>> = vec![
        vec![Some("10"), Some("K01"), Some("1")],
        vec![Some("20"), Some("K02"), Some("2")],
        vec![Some("30"), Some("K03"), None],
    ];
    let config = ShapeConfig {
        key: Some("id".to_owned()),
        ..ShapeConfig::default()
    };
    Table::from_rows("identity", DIM, &["id", "name", "status"], &rows, &config).unwrap()
}

/// Message entries: (row, message, kind, actor). Message 7 has a receive and a
/// deliver entry by the same actor; actor 99 is in no identity row.
fn messages() -> Table {
    let rows: Vec<Vec<Option<&str>>> = vec![
        vec![Some("1"), Some("7"), Some("receive"), Some("20")],
        vec![Some("2"), Some("7"), Some("deliver"), Some("20")],
        vec![Some("3"), Some("8"), Some("receive"), Some("10")],
        vec![Some("4"), Some("9"), Some("receive"), Some("99")],
        vec![Some("5"), Some("9"), Some("deliver"), Some("20")],
    ];
    let config = ShapeConfig {
        key: Some("row".to_owned()),
        ..ShapeConfig::default()
    };
    Table::from_rows(
        "message",
        FACT,
        &["row", "msg", "kind", "actor"],
        &rows,
        &config,
    )
    .unwrap()
}

fn witness(t: &Table) -> Witness<'_, lance_graph_intake::IntakeView, lance_graph_intake::Owner> {
    let w = t.witness();
    Witness {
        binding: w.binding,
        store: w.store,
        view: w.view,
        frames: w.frames,
        source: w.source,
    }
}

fn recipe(t: &Table, src: &str) -> Recipe {
    let w = t.witness();
    let class = lance_graph_dt64::view_class(w.binding.class());
    Recipe::compile(src, w.view, class).unwrap()
}

fn col(rows: &Rows<'_>, name: &str) -> usize {
    rows.names().iter().position(|x| x == name).unwrap()
}

/// The fact rows' actor keys, in row order: the key list the dimension's
/// position table is resolved from.
fn actor_keys(facts: &Rows<'_>) -> Vec<u64> {
    let actor = col(facts, "actor");
    (0..facts.len())
        .map(|r| facts.get(r, actor).as_i32().unwrap() as u64)
        .collect()
}

#[test]
fn every_message_entry_resolves_its_actor_and_none_is_dropped() {
    let (f, d) = (messages(), identities());
    let facts = recipe(
        &f,
        ".msg = .properties.msg.value\n.kind = .properties.kind.value\n.actor = .properties.actor.value",
    )
    .materialize_rows(&witness(&f))
    .unwrap();
    // The bag: all five entries, both entries of message 7 among them.
    assert_eq!(facts.len(), 5);
    let msg = col(&facts, "msg");
    let sevens = (0..5)
        .filter(|&r| facts.get(r, msg).as_i32() == Some(7))
        .count();
    assert_eq!(sevens, 2, "receive and deliver are both kept");

    let keys = actor_keys(&facts);
    let positions = d.live_positions_or(&keys, NO_ROW).unwrap();
    let dim = recipe(
        &d,
        ".name = .properties.name.value\n.status = .properties.status.value",
    );
    let rows = dim.rows_at(&witness(&d), &positions, &d.frame()).unwrap();
    assert_eq!(rows.len(), 5, "one answer per reference");
    let (name, status) = (col(&rows, "name"), col(&rows, "status"));

    // Actor 20 appears three times; each reference reads one coordinate.
    let of_20: Vec<u32> = (0..5)
        .filter(|&r| keys[r] == 20)
        .map(|r| rows.positions()[r])
        .collect();
    assert_eq!(of_20.len(), 3);
    assert!(of_20.iter().all(|&p| p == of_20[0] && p != NO_ROW));

    let names: Vec<Option<String>> = (0..5)
        .map(|r| match rows.get(r, name) {
            Datum::U32(code) if rows.present(r, name) => d.code_key("name", code),
            Datum::U32(_) => None,
            other @ Datum::I32(_) => panic!("name is a text column, got {other:?}"),
        })
        .collect();
    let k = |s: &str| Some(s.to_owned());
    assert_eq!(names, [k("K02"), k("K02"), k("K01"), None, k("K02")]);
    assert_eq!(rows.get(2, status).as_i32(), Some(1));
    assert!(rows.present(4, status));
}

#[test]
fn a_reference_with_no_identity_reads_absent_and_shifts_nothing() {
    let d = identities();
    let dim = recipe(
        &d,
        ".name = .properties.name.value\n.status = .properties.status.value",
    );
    let keys = [99, 10, 99, 30];
    // The refusing lookup refuses the whole call on one unknown key.
    assert!(matches!(
        d.live_positions_for_keys(&keys),
        Err(IntakeRefusal::UnknownKey(99))
    ));
    let positions = d.live_positions_or(&keys, NO_ROW).unwrap();
    assert_eq!(positions[0], NO_ROW);
    assert_eq!(positions[2], NO_ROW);
    assert_ne!(positions[1], NO_ROW);
    let rows = dim.rows_at(&witness(&d), &positions, &d.frame()).unwrap();
    let (name, status) = (col(&rows, "name"), col(&rows, "status"));
    for r in [0, 2] {
        assert!(!rows.present(r, name));
        assert!(!rows.present(r, status));
        assert_eq!(rows.get(r, name), Datum::U32(0));
        assert_eq!(rows.get(r, status), Datum::I32(0));
    }
    // The known references after an unknown one still read their own rows.
    assert!(rows.present(1, name));
    assert_eq!(
        d.code_key("name", rows.get(1, name).as_code().unwrap()),
        Some("K01".to_owned())
    );
    // Key 30 has an identity but no status: absent in the row, unlike 99.
    assert!(rows.present(3, name));
    assert!(!rows.present(3, status));
}

#[test]
fn a_position_past_the_lanes_is_still_refused() {
    let d = identities();
    let dim = recipe(&d, ".name = .properties.name.value");
    assert!(matches!(
        dim.rows_at(&witness(&d), &[NO_ROW - 1], &d.frame())
            .map(|rows| rows.len()),
        Err(Refusal::PositionOutOfRange { .. })
    ));
}

#[test]
fn positions_resolved_before_the_dimension_moved_are_refused() {
    let mut d = identities();
    let dim = recipe(&d, ".name = .properties.name.value");
    let positions = d.live_positions_or(&[20, 99], NO_ROW).unwrap();
    let under = d.frame();
    d.append(&[vec![Some("40"), Some("K04"), Some("1")]])
        .unwrap();
    assert!(matches!(
        dim.rows_at(&witness(&d), &positions, &under)
            .map(|rows| rows.len()),
        Err(Refusal::Binding(lance_graph_dt64::LaneRefusal::Frame(_)))
    ));
    // Re-resolved under the new frame, the new identity answers.
    let fresh = d.live_positions_or(&[20, 40], NO_ROW).unwrap();
    let rows = dim.rows_at(&witness(&d), &fresh, &d.frame()).unwrap();
    assert!(rows.present(1, 0));
}
