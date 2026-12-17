use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use lance_graph::graph::arigraph::{
    AuthorityFact, AuthorityFacts, AuthorityHoldings, HoldingMode, HoldingStrength,
};

fn golden_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../mistaber-kripke-probe/goldens")
}

fn fixture(path: &Path) -> (AuthorityFacts, BTreeSet<String>) {
    parse(&fs::read_to_string(path).unwrap())
}

/// Removes exactly one donor line, so a control varies one fact and nothing else.
fn without_line(text: &str, line: &str) -> String {
    let kept: Vec<&str> = text.lines().filter(|l| *l != line).collect();
    assert_eq!(
        kept.len() + 1,
        text.lines().count(),
        "the control must remove exactly one line: {line}"
    );
    kept.join("\n")
}

fn parse(text: &str) -> (AuthorityFacts, BTreeSet<String>) {
    let mut facts = AuthorityFacts::new();
    let mut expected = BTreeSet::new();
    for line in text.lines() {
        let cols: Vec<_> = line.split('\t').collect();
        match cols.as_slice() {
            ["fact", "world", w] => facts.insert(AuthorityFact::World((*w).into())),
            ["fact", "accessible", child, parent] => facts.insert(AuthorityFact::Accessible {
                child: (*child).into(),
                parent: (*parent).into(),
            }),
            ["fact", "asserts", w, p] => facts.insert(AuthorityFact::Asserts {
                world: (*w).into(),
                proposition: (*p).into(),
            }),
            ["fact", "endorses", w, p] => facts.insert(AuthorityFact::Endorses {
                world: (*w).into(),
                proposition: (*p).into(),
            }),
            ["fact", "override", w, p, q] => facts.insert(AuthorityFact::Override {
                world: (*w).into(),
                proposition: (*p).into(),
                replacement: (*q).into(),
            }),
            ["fact", "asserts_rule", w, p, r] => facts.insert(AuthorityFact::AssertsRule {
                world: (*w).into(),
                proposition: (*p).into(),
                rule: (*r).into(),
            }),
            ["fact", "endorses_rule", w, p, r] => facts.insert(AuthorityFact::EndorsesRule {
                world: (*w).into(),
                proposition: (*p).into(),
                rule: (*r).into(),
            }),
            ["fact", ..] => panic!("unknown donor fact: {line}"),
            ["atom", atom] => {
                expected.insert((*atom).into());
            }
            [line, ..] if line.starts_with('#') => {}
            _ => panic!("unknown donor line: {line}"),
        }
    }
    (facts, expected)
}

fn atoms(h: &AuthorityHoldings) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for s in h.strengths() {
        let level = match s.strength {
            HoldingStrength::Strong => "strong",
            HoldingStrength::Moderate => "moderate",
            HoldingStrength::Weak => "weak",
        };
        out.insert(format!(
            "holding_strength({level},{},{})",
            s.holding.proposition, s.holding.world
        ));
    }
    for holding in h.holdings() {
        out.insert(format!("holds({},{})", holding.proposition, holding.world));
    }
    for m in h.modes() {
        let mode = match &m.mode {
            HoldingMode::Asserted => "asserted".into(),
            HoldingMode::Endorsed => "endorsed".into(),
            HoldingMode::Inherited { parent } => format!("inherited({parent})"),
        };
        out.insert(format!(
            "holds_via({mode},{},{})",
            m.holding.proposition, m.holding.world
        ));
    }
    for r in h.rules() {
        let mode = match &r.mode.mode {
            HoldingMode::Asserted => "asserted".into(),
            HoldingMode::Endorsed => "endorsed".into(),
            HoldingMode::Inherited { parent } => format!("inherited({parent})"),
        };
        out.insert(format!(
            "holds_via_rule({mode},{},{},{},{})",
            r.mode.holding.proposition, r.mode.holding.world, r.immediate_rule, r.source_rule
        ));
    }
    for o in h.origins() {
        out.insert(format!(
            "inheritance_source({},{},{})",
            o.holding.proposition, o.holding.world, o.origin
        ));
    }
    for o in h.overridden() {
        out.insert(format!("overridden({},{})", o.proposition, o.world));
    }
    out
}

#[test]
fn every_donor_golden_matches_the_native_arigraph_realization() {
    let mut paths: Vec<_> = fs::read_dir(golden_dir())
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "tsv"))
        .collect();
    paths.sort();
    assert!(
        paths.len() >= 11,
        "anti-vacuity: the complete donor corpus runs"
    );
    for path in paths {
        let (facts, expected) = fixture(&path);
        let actual = atoms(&facts.solve().unwrap());
        assert_eq!(actual, expected, "{}", path.display());
    }
}

#[test]
fn accessibility_is_load_bearing_not_a_name_equivalence() {
    // Same donor facts, World declarations included; only the a -> base edge differs.
    let text = fs::read_to_string(golden_dir().join("F1-modes.tsv")).unwrap();
    let (with_edge, expected) = parse(&text);
    let with_edge = with_edge.solve().unwrap();
    assert_eq!(atoms(&with_edge), expected);
    let (without_edge, _) = parse(&without_line(&text, "fact\taccessible\ta\tbase"));
    let without_edge = without_edge.solve().unwrap();

    // The child holds p and g only through its accessibility edge.
    assert!(with_edge.holds("p", "a") && with_edge.holds("g", "a"));
    assert!(!without_edge.holds("p", "a") && !without_edge.holds("g", "a"));
    // The parent's direct holdings do not depend on the child's edge.
    for h in [&with_edge, &without_edge] {
        assert!(h.holds("p", "base") && h.holds("g", "base"));
    }
}

#[test]
fn override_blocks_without_asserting_the_replacement() {
    let (mut facts, _) = fixture(&golden_dir().join("F1-modes.tsv"));
    let held = facts.solve().unwrap();
    assert!(!held.holds("p", "c"));
    assert!(!held.holds("q", "c"));
    assert!(held
        .overridden()
        .iter()
        .any(|h| h.proposition == "p" && h.world == "c"));
    facts.insert(AuthorityFact::Asserts {
        world: "c".into(),
        proposition: "q".into(),
    });
    let replaced = facts.solve().unwrap();
    assert!(
        replaced.holds("q", "c"),
        "only an explicit assertion asserts q"
    );
    assert!(!replaced.holds("p", "c"), "override still blocks p");
}

#[test]
fn origins_are_not_derivation_multiplicity() {
    let (f1, _) = fixture(&golden_dir().join("F1-modes.tsv"));
    let diamond = f1.solve().unwrap();
    assert_eq!(diamond.evidence_origins("p", "d"), 2);
    let derivation_rows = diamond
        .rules()
        .iter()
        .filter(|r| r.mode.holding.proposition == "p" && r.mode.holding.world == "d")
        .count();
    assert_eq!(derivation_rows, 2);
    let (copied, _) = fixture(&golden_dir().join("C-mammal-C6.tsv"));
    assert_eq!(
        copied
            .solve()
            .unwrap()
            .evidence_origins("lays_eggs(platypus)", "reader"),
        1
    );
    let (independent, _) = fixture(&golden_dir().join("C-mammal-C6i.tsv"));
    assert_eq!(
        independent
            .solve()
            .unwrap()
            .evidence_origins("lays_eggs(platypus)", "reader"),
        2
    );
}

#[test]
fn unknown_is_not_false_and_orphan_provenance_mints_no_holding() {
    let (unknown, _) = fixture(&golden_dir().join("C-mammal-C2.tsv"));
    let h = unknown.solve().unwrap();
    assert!(
        h.holdings().is_empty(),
        "no source means no self-supporting holding"
    );
    let (f1, _) = fixture(&golden_dir().join("F1-modes.tsv"));
    let h = f1.solve().unwrap();
    assert!(
        !h.holds("q", "c"),
        "an unasserted replacement stays unknown"
    );
    assert!(
        !h.overridden()
            .contains(&lance_graph::graph::arigraph::Holding {
                proposition: "q".into(),
                world: "c".into(),
            }),
        "unknown is not explicit override/false"
    );
    let (orphan, _) = fixture(&golden_dir().join("F5-gates.tsv"));
    let h = orphan.solve().unwrap();
    assert!(!h.holds("p", "base"));
    assert_eq!(h.rules().len(), 1, "the orphan companion remains visible");
}

#[test]
fn removing_override_is_a_red_disable_control() {
    // In memory: no shared temporary file, so concurrent test runs cannot interfere.
    let text = fs::read_to_string(golden_dir().join("F1-modes.tsv")).unwrap();
    let (mutant, _) = parse(&without_line(&text, "fact\toverride\tc\tp\tq"));
    assert!(mutant.solve().unwrap().holds("p", "c"));
}

#[test]
fn population_boundary_is_64_and_65_refuses_without_aliasing() {
    let mut facts = AuthorityFacts::new();
    for i in 0..64 {
        facts.insert(AuthorityFact::World(format!("w{i}")));
        if i > 0 {
            facts.insert(AuthorityFact::Accessible {
                child: format!("w{i}"),
                parent: format!("w{}", i - 1),
            });
        }
    }
    facts.insert(AuthorityFact::Asserts {
        world: "w0".into(),
        proposition: "p".into(),
    });
    let solved = facts.solve().unwrap();
    assert_eq!(solved.holdings().len(), 64);
    assert!(solved.holds("p", "w63"));

    facts.insert(AuthorityFact::World("w64".into()));
    assert!(facts.solve().is_err());
}
