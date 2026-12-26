//! The evidence ladder, end to end through `reconcile`.

use xlog_coverage_probe::{compare, reconcile, Compare, ProgramRecord, Rung, DEFAULT_SEEDS};
use xlog_cube::CubeExecutor;
use xlog_logic::Compiler;

fn rows(v: &[&[i128]]) -> Vec<Vec<i128>> {
    v.iter().map(|r| r.to_vec()).collect()
}

#[test]
fn equal_sets_agree_whatever_the_order_and_duplicates() {
    let cube = rows(&[&[3, 4], &[1, 2], &[1, 2]]);
    let oracle = rows(&[&[1, 2], &[3, 4]]);
    assert_eq!(compare(&cube, &oracle), Compare::Agree);
    assert_eq!(compare(&[], &[]), Compare::Agree);
}

#[test]
fn an_extra_row_on_each_side_is_named() {
    let cube = rows(&[&[1, 2], &[5, 6]]);
    let oracle = rows(&[&[1, 2], &[7, 8]]);
    assert_eq!(
        compare(&cube, &oracle),
        Compare::Disagree {
            cube_only: rows(&[&[5, 6]]),
            oracle_only: rows(&[&[7, 8]]),
        }
    );
    // One side empty is a disagreement, not agreement.
    assert!(matches!(
        compare(&rows(&[&[1, 2]]), &[]),
        Compare::Disagree { .. }
    ));
}

fn assert_all_agree(rec: &ProgramRecord, expected_rules: usize, host_loop: bool) {
    assert_eq!(rec.program_rung, None, "{rec:?}");
    assert_eq!(rec.rules.len(), expected_rules, "{rec:?}");
    for r in &rec.rules {
        assert_eq!(r.rung, Rung::OracleAgrees, "{r:?}");
        assert_eq!(r.host_loop, host_loop, "{r:?}");
        assert!(r.reason.is_empty(), "{r:?}");
    }
}

/// Program text verbatim from xlog-cube/tests/plans.rs (`PROGRAMS[0]`).
const CHAIN: &str = "q(X,Z) :- r(X,Y), s(Y,Z).";

#[test]
fn a_chain_join_agrees_with_the_reference_evaluator() {
    let rec = reconcile(CHAIN, &DEFAULT_SEEDS);
    assert_all_agree(&rec, 1, false);
}

/// Anti-vacuity for the ground-fact path: the same cube, driven here with the
/// program's own facts, produces rows, so the agreement above is not two empty
/// answers agreeing.
#[test]
fn a_chain_join_over_stated_facts_agrees_and_is_not_empty() {
    let src = "r(1, 2). r(2, 3). s(2, 4). s(3, 5). q(X,Z) :- r(X,Y), s(Y,Z).";
    let rec = reconcile(src, &DEFAULT_SEEDS);
    assert_all_agree(&rec, 1, false);

    let mut c = Compiler::new();
    let plan = c.compile(src).expect("compile");
    let mut ex = CubeExecutor::new();
    for (name, id) in c.rel_ids() {
        ex.register_relation(*id, name);
    }
    ex.put_relation("r", &[(1, 2), (2, 3)]);
    ex.put_relation("s", &[(2, 4), (3, 5)]);
    let report = ex.execute_plan(&plan).expect("plan");
    assert!(report.refused.is_empty(), "{report:?}");
    assert_eq!(ex.relation("q"), Some(vec![vec![1, 4], vec![2, 5]]));
}

/// The transitive closure of plans.rs (`tc(X,Y) :- r(X,Y).` first) is not
/// here: its one-atom base rule is not eligible for the reference evaluator
/// (see `a_one_atom_rule_has_no_oracle`). This closure starts from a
/// two-atom rule, so every rule of the SCC has an oracle.
#[test]
fn a_recursive_closure_agrees_and_is_a_host_loop() {
    let src = "tc(X,Z) :- r(X,Y), r(Y,Z). tc(X,Z) :- tc(X,Y), r(Y,Z).";
    let rec = reconcile(src, &DEFAULT_SEEDS);
    assert_all_agree(&rec, 2, true);
}

/// XLOG's reference evaluator refuses a rule with fewer than two positive
/// body atoms (`InsufficientPositiveAtoms`), so plans.rs's own closure has no
/// answer from it. The independent naive oracle does answer, and agrees. The
/// cross-check column keeps the reference evaluator's silence visible.
#[test]
fn a_one_atom_rule_is_judged_by_the_naive_oracle_alone() {
    let src = "path(X,Y) :- edge(X,Y). path(X,Z) :- path(X,Y), edge(Y,Z).";
    let rec = reconcile(src, &DEFAULT_SEEDS);
    assert_eq!(rec.program_rung, None, "{rec:?}");
    assert_eq!(rec.rules.len(), 2, "{rec:?}");
    for r in &rec.rules {
        assert_eq!(r.rung, Rung::OracleAgrees, "{r:?}");
        assert!(r.host_loop, "{r:?}");
        assert_eq!(r.oracle, "naive", "{r:?}");
        assert_eq!(r.xlog_ref, "unavailable", "{r:?}");
    }
}

/// Where both oracles answer, both agree, and the naive one decides.
#[test]
fn both_oracles_agree_on_the_chain_join() {
    let rec = reconcile(CHAIN, &DEFAULT_SEEDS);
    assert_eq!(rec.rules.len(), 1, "{rec:?}");
    assert_eq!(rec.rules[0].oracle, "naive", "{rec:?}");
    assert_eq!(rec.rules[0].xlog_ref, "agree", "{rec:?}");
}

#[test]
fn a_literal_that_does_not_compile_is_observed() {
    let rec = reconcile("this is not xlog", &DEFAULT_SEEDS);
    assert_eq!(rec.program_rung, Some(Rung::Observed), "{rec:?}");
    assert!(rec.rules.is_empty());
    assert!(!rec.program_reason.is_empty());
    assert!(!rec.program_reason.contains('\n'), "first line only");
}

/// A ternary base is handed to the cube, so a rule joining it is judged over
/// non-empty rows.
#[test]
fn a_ternary_base_relation_is_judged_over_rows() {
    let rec = reconcile("q(X,Z) :- t(X,Y,Z), r(Z,W).", &DEFAULT_SEEDS);
    assert_eq!(rec.rules.len(), 1, "{rec:?}");
    assert_eq!(rec.rules[0].rung, Rung::OracleAgrees, "{rec:?}");
    assert!(rec.rules[0].nonempty_seeds > 2, "{rec:?}");
}

/// A fact the cube has no id for (a negative number) never reaches it, so its
/// empty answer is not judged: neither an agreement nor a disagreement, at
/// any width, for a base or a derived relation.
#[test]
fn a_fact_the_cube_cannot_hold_leaves_its_readers_unverified() {
    for src in [
        "q(X,Z) :- t(X,Y,Z). t(-1, 2, 3).",
        "q(X) :- u(X). u(-1).",
        "q(X,Y) :- e(X,Y). e(-1, 2).",
        "pred e(i64, i64). pred d(i64, i64). pred q(i64, i64). \
         q(X,Y) :- d(X,Y). d(X,Y) :- e(X,Y). d(-1, 2).",
    ] {
        let rec = reconcile(src, &DEFAULT_SEEDS);
        let q = rec.rules.iter().find(|r| r.head == "q").expect("q");
        assert_eq!(q.rung, Rung::LoweredUnverified, "{src}: {q:?}");
        assert!(q.reason.contains("no id for a fact"), "{q:?}");
    }
}

#[test]
fn without_seeds_no_rule_is_verified() {
    let rec = reconcile(CHAIN, &[]);
    assert_eq!(rec.rules.len(), 1, "{rec:?}");
    assert_eq!(rec.rules[0].rung, Rung::LoweredUnverified, "{rec:?}");
    assert_eq!(rec.rules[0].reason, "no seeds");
}

/// Facts stated for a derived predicate are part of its answer (Datalog,
/// and XLOG's own `test_same_head_union_batching.rs` literal 2 expects them).
/// The oracle starts the predicate from its facts and the cube is handed them
/// as any host would. Before xlog-cube kept rows put for a derived predicate
/// this was a disagreement naming exactly the dropped fact (`oracle_only=[[1,
/// 2]]`); now the two agree, on the facts included.
#[test]
fn a_derived_predicate_with_facts_is_judged_with_its_facts() {
    // r and s carry facts too, so XLOG types every column alike and the
    // program compiles (without them `q(1, 2)` types U32 against U64).
    let src = "r(1, 2). s(2, 3). q(1, 2). q(X,Z) :- r(X,Y), s(Y,Z).";
    let rec = reconcile(src, &DEFAULT_SEEDS);
    assert_eq!(rec.program_rung, None, "{rec:?}");
    assert_eq!(rec.rules.len(), 1, "{rec:?}");
    let q = &rec.rules[0];
    assert_eq!(q.rung, Rung::OracleAgrees, "{q:?}");
    assert_eq!(q.oracle, "naive", "{q:?}");
    assert_eq!(q.nonempty_seeds, DEFAULT_SEEDS.len(), "{q:?}");
}

/// `keep` is refused: its two atoms share no variable. Both evaluators have an
/// answer for it, and for the query reading it.
const REFUSED_WITH_READER: &str = "pair(1, 10). pair(1, 20). pair(2, 10). blocked(1, 10). \
     keep(X, Y) :- pair(X, A), blocked(B, Y). ?- keep(X, Y).";

/// A query over a relation the cube refuses is refused too, by name. Before
/// xlog-cube propagated the refusal it ran over an empty stand-in and was an
/// oracle disagreement.
#[test]
fn a_reader_of_a_refused_relation_is_refused() {
    let src = REFUSED_WITH_READER;
    let rec = reconcile(src, &DEFAULT_SEEDS);
    let q = rec
        .rules
        .iter()
        .find(|r| r.head == "__xlog_query_0")
        .expect("generated head");
    assert_eq!(q.rung, Rung::Refused, "{rec:?}");
    assert_eq!(q.reason, "reads refused relation `keep`", "{q:?}");
}

#[test]
fn the_ladder_is_ordered_lowest_to_highest() {
    let ladder = [
        Rung::Observed,
        Rung::Compiled,
        Rung::Refused,
        Rung::RefusedOnData,
        Rung::LoweredUnverified,
        Rung::OracleDisagrees,
        Rung::OracleAgrees,
    ];
    assert!(ladder.windows(2).all(|w| w[0] < w[1]));
    let labels: Vec<&str> = ladder.iter().map(|r| r.label()).collect();
    assert_eq!(
        labels,
        [
            "observed",
            "compiled",
            "refused",
            "refused-on-data",
            "lowered-unverified",
            "oracle-disagrees",
            "oracle-agrees"
        ]
    );
}

/// Agreement over answers that are empty on every seed is not evidence: the
/// rule stays lowered-unverified and the reason says so. The facts make the
/// join empty on every seed (no `s` row starts where an `r` row ends).
#[test]
fn an_agreement_over_only_empty_answers_is_not_oracle_agrees() {
    let src = "r(1, 2). s(3, 4). q(X,Z) :- r(X,Y), s(Y,Z).";
    let rec = reconcile(src, &DEFAULT_SEEDS);
    assert_eq!(rec.rules.len(), 1, "{rec:?}");
    let r = &rec.rules[0];
    assert_eq!(r.rung, Rung::LoweredUnverified, "{r:?}");
    assert_eq!(r.nonempty_seeds, 0, "{r:?}");
    assert!(r.reason.contains("empty answers"), "{r:?}");
}

/// A recursive SCC with a ternary member (shape from
/// test_cross_mode_determinism.rs literal 1). Until xlog#20 the cube held only
/// binary relations, so over non-empty bases it refused these rules and this
/// test pinned them as refused-on-data. The cube now holds wide heads as n-ary
/// relations, so they are judged over data and agree with the oracle. No
/// census fixture is refused only over data any more; the refused-on-data
/// rung has no witness here (open item on the board entry).
#[test]
fn a_ternary_recursive_scc_is_judged_over_data() {
    let src = "tri(X,Y,Z) :- e(X,Y), e(Y,Z), e(Z,X). echo(X,Y,Z) :- tri(X,Y,Z). tri(X,Y,Z) :- echo(X,Y,Z).";
    let rec = reconcile(src, &DEFAULT_SEEDS);
    assert!(!rec.rules.is_empty(), "{rec:?}");
    for r in &rec.rules {
        assert_eq!(r.rung, Rung::OracleAgrees, "{r:?}");
        assert!(r.nonempty_seeds > 0, "{r:?}");
    }
}

/// A base the cube cannot hold makes only the rules that read it
/// unjudgeable; a rule of the same program over other bases gets a verdict.
#[test]
fn a_rule_that_does_not_read_an_unheld_base_is_judged() {
    let src = "t(-1, 2, 3). e(1, 2). e(2, 3). p(X,Z) :- e(X,Y), e(Y,Z). q(X,Z) :- t(X,Y,Z).";
    let rec = reconcile(src, &DEFAULT_SEEDS);
    let p = rec.rules.iter().find(|r| r.head == "p").expect("p");
    assert_eq!(p.rung, Rung::OracleAgrees, "{rec:?}");
    assert!(p.nonempty_seeds > 0, "{p:?}");
    let q = rec.rules.iter().find(|r| r.head == "q").expect("q");
    assert_ne!(q.rung, Rung::OracleAgrees, "{q:?}");
}

/// A query `?- p(X,Y).` compiles to the generated rule
/// `__xlog_query_0(X,Y) :- p(X,Y)`; the oracle builds the same rule from the
/// AST query, so the generated head is judged like any other.
#[test]
fn a_generated_query_head_is_judged() {
    let src = "e(1, 2). e(2, 3). p(X,Z) :- e(X,Y), e(Y,Z). ?- p(X, Y).";
    let rec = reconcile(src, &DEFAULT_SEEDS);
    let q = rec
        .rules
        .iter()
        .find(|r| r.head == "__xlog_query_0")
        .expect("generated head");
    assert_eq!(q.rung, Rung::OracleAgrees, "{rec:?}");
    assert!(q.nonempty_seeds > 0, "{q:?}");
}

/// The dense seed over 0..6 gives this 7-variable path 6^7 = 279,936 rows,
/// over the naive oracle's bound. That seed is skipped for this head, not
/// counted as a verdict, and the small dense seed (0..4, 4^7 = 16,384 rows)
/// still gives a non-empty answer to compare.
#[test]
fn a_seed_over_the_oracle_bound_is_skipped_not_fatal() {
    let src = "k(A,B,C,D,E,F,G) :- e(A,B), e(B,C), e(C,D), e(D,E), e(E,F), e(F,G).";
    let rec = reconcile(src, &DEFAULT_SEEDS);
    assert_eq!(rec.rules.len(), 1, "{rec:?}");
    let k = &rec.rules[0];
    assert_eq!(k.rung, Rung::OracleAgrees, "{k:?}");
    assert!(k.nonempty_seeds > 0, "{k:?}");
    assert!(k.reason.is_empty(), "{k:?}");
}

/// A base relation the naive oracle cannot read (string facts) blocks only
/// the rules that read it; an unrelated rule of the same program is judged.
#[test]
fn an_unreadable_base_blocks_only_its_readers() {
    let src = "w(\"a\", \"b\"). e(1, 2). e(2, 3). p(X,Z) :- e(X,Y), e(Y,Z). v(X,Y) :- w(X,Y).";
    let rec = reconcile(src, &DEFAULT_SEEDS);
    assert_eq!(rec.program_rung, None, "{rec:?}");
    let p = rec.rules.iter().find(|r| r.head == "p").expect("p");
    assert_eq!(p.rung, Rung::OracleAgrees, "{rec:?}");
    let v = rec.rules.iter().find(|r| r.head == "v").expect("v");
    assert_ne!(v.rung, Rung::OracleAgrees, "{v:?}");
}

/// A rule the cube refuses still gets an expected answer: the naive oracle
/// and Datafrog run the same rules over the same seeds without the cube, and
/// agree on non-empty rows. Falsifier: the reference comparison skipped for
/// refused rules, or run over empty relations only.
#[test]
fn a_refused_rule_has_a_reference_answer() {
    let src = REFUSED_WITH_READER;
    let rec = reconcile(src, &DEFAULT_SEEDS);
    let q = rec
        .rules
        .iter()
        .find(|r| r.head == "__xlog_query_0")
        .expect("generated head");
    assert_eq!(q.rung, Rung::Refused, "{rec:?}");
    assert_eq!(q.reference, "agree", "{q:?}");
    assert_eq!(q.reference_nonempty, DEFAULT_SEEDS.len(), "{q:?}");
    assert!(q.reference_reason.is_empty(), "{q:?}");
    // The cube-side columns stay empty: the rung is still the cube's.
    assert_eq!(q.oracle, "", "{q:?}");
    assert_eq!(q.datafrog, "", "{q:?}");
}

/// An agreeing rule gets the same reference verdict as the cube-side check,
/// so the reference column does not contradict the rung where both exist.
#[test]
fn an_oracle_agrees_rule_also_agrees_in_the_reference() {
    let rec = reconcile(CHAIN, &DEFAULT_SEEDS);
    let r = &rec.rules[0];
    assert_eq!(r.rung, Rung::OracleAgrees, "{r:?}");
    assert_eq!(r.reference, "agree", "{r:?}");
    assert_eq!(r.reference_nonempty, r.nonempty_seeds, "{r:?}");
}

/// Silence half: a rule the evaluators do not support is `unavailable` with
/// a reason, never `agree`.
#[test]
fn a_rule_outside_both_evaluators_has_no_reference_agreement() {
    // Shape of an XLOG arithmetic test: an `is` expression neither evaluator
    // supports.
    let src = "add_pair(10, 5). add_pair(20, 3). \
               add_result(X, Y, Z) :- add_pair(X, Y), Z is X + Y.";
    let rec = reconcile(src, &DEFAULT_SEEDS);
    let q = rec
        .rules
        .iter()
        .find(|r| r.head == "add_result")
        .expect("head add_result");
    assert_eq!(q.reference, "unavailable", "{q:?}");
    assert!(!q.reference_reason.is_empty(), "{q:?}");
}

/// Stated facts that never join give both evaluators an empty answer: they
/// agree, and the count of non-empty seeds
/// says so (0), so the census can report it as an empty agreement.
#[test]
fn an_empty_reference_agreement_is_counted_as_empty() {
    let rec = reconcile(
        "r(1, 2). s(5, 6). q(X,Z) :- r(X,Y), s(Y,Z).",
        &DEFAULT_SEEDS,
    );
    let q = rec.rules.iter().find(|r| r.head == "q").expect("head q");
    assert_eq!(q.reference, "agree", "{q:?}");
    assert_eq!(q.reference_nonempty, 0, "{q:?}");
}

/// Without seeds no reference verdict exists.
#[test]
fn without_seeds_there_is_no_reference_verdict() {
    let rec = reconcile(CHAIN, &[]);
    assert_eq!(rec.rules[0].reference, "unavailable");
    assert_eq!(rec.rules[0].reference_reason, "no seeds");
}
