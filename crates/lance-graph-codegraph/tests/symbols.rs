//! The store's dictionary: one id per exact text, in first-seen order.

use lance_graph_codegraph::artifact::{Interner, SymbolStage, Symbols, NO_ID};

/// Texts that are only equal to themselves: case, separators, a trailing NUL,
/// the two spellings of an accented letter, and nothing at all.
const DISTINCT: [&str; 12] = [
    "",
    "k::Name",
    "k::name",
    "k::name ",
    "k::name\0",
    "k.name",
    "r#try",
    "try",
    "caf\u{e9}",
    "cafe\u{301}",
    "k::",
    "k",
];

#[test]
fn every_exact_text_has_its_own_id_and_keeps_it() {
    let mut names: Vec<String> = DISTINCT.iter().map(|s| s.to_string()).collect();
    names.extend((0..5_000).map(|i| format!("m{}::f{i}", i % 7)));
    let mut s = Symbols::default();
    assert_eq!((s.len(), s.get(""), s.name(0)), (0, None, ""));
    for round in 0..2 {
        for (i, n) in names.iter().enumerate() {
            assert_eq!(s.intern(n), i as u32, "{n:?} in round {round}");
        }
    }
    assert_eq!(s.len(), names.len());
    for (i, n) in names.iter().enumerate() {
        assert_eq!((s.get(n), s.name(i as u32)), (Some(i as u32), n.as_str()));
    }
    for absent in ["K::name", "k:", "m0::f1", "cafe", " "] {
        assert_eq!(s.get(absent), None, "{absent:?}");
    }
    assert_eq!((s.name(names.len() as u32), s.name(NO_ID)), ("", ""));
}

#[test]
fn a_stage_hands_out_the_ids_the_base_then_gives() {
    let mut base = Symbols::default();
    for n in ["a", "b"] {
        base.intern(n);
    }
    let mut stage = SymbolStage::new(&base);
    assert_eq!(
        ["b", "c", "", "c", "a"].map(|n| stage.intern(n)),
        [1, 2, 3, 2, 0]
    );
    assert_eq!((stage.len(), stage.added()), (4, 2));
    assert_eq!(
        [0, 2, 3, 4].map(|i| stage.name(i).to_string()),
        ["a", "c", "", ""]
    );
    assert_eq!((stage.get("c"), stage.get("d")), (Some(2), None));
    let names = stage.into_names();
    assert_eq!(
        (base.len(), base.get("c")),
        (2, None),
        "the base is untouched"
    );
    base.absorb(names);
    assert_eq!(
        (base.get("c"), base.get(""), base.len()),
        (Some(2), Some(3), 4)
    );
}
