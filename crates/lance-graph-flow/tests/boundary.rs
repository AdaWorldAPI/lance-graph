//! The cold teacher boundary, without a network. Every candidate line here is
//! a control input for the boundary, not a substitute for a model's answer:
//! the live round is `examples/teacher_p2.rs`.

use lance_graph_contract::kanban::KanbanColumn;
use lance_graph_contract::revision::{CounterfactualVerdict, EvidentialEffect, RevisionVerdict};
use lance_graph_dt64::rubicon::{register_rubicon, RubiconView, ROUTE_ON_REVISION, RUBICON_CLASS};
use lance_graph_dt64::{BindStore, MethodId, Refusal};
use lance_graph_flow::{
    judge, parse_candidate, question, resolve, run, Candidate, FlowRefusal, ParseRefusal,
};

const EFFECTS: [EvidentialEffect; 3] = [
    EvidentialEffect::IncreaseEligible,
    EvidentialEffect::NoIncrease,
    EvidentialEffect::Suspend,
];
const COUNTERFACTUALS: [CounterfactualVerdict; 3] = [
    CounterfactualVerdict::Necessary,
    CounterfactualVerdict::Dispensable,
    CounterfactualVerdict::NotRun,
];

fn store() -> BindStore {
    let mut s = BindStore::new();
    register_rubicon(&mut s, &RubiconView::new()).unwrap();
    s
}

/// The independent oracle: the contract's documented route table from
/// Evaluation, written out here rather than read from the contract.
fn oracle(effect: EvidentialEffect, cf: CounterfactualVerdict) -> Option<KanbanColumn> {
    match (effect, cf) {
        (EvidentialEffect::IncreaseEligible, CounterfactualVerdict::Necessary) => {
            Some(KanbanColumn::Commit)
        }
        (EvidentialEffect::IncreaseEligible, _) | (EvidentialEffect::NoIncrease, _) => {
            Some(KanbanColumn::Plan)
        }
        (EvidentialEffect::Suspend, _) => None,
    }
}

fn line(effect: &str, cf: &str, claim: &str) -> String {
    format!(
        "CANDIDATE class=0x{RUBICON_CLASS:08X} method=0 phase=Evaluation effect={effect} \
         counterfactual={cf} claim={claim}"
    )
}

#[test]
fn the_admitted_method_agrees_with_the_oracle_on_every_verdict() {
    let s = store();
    let mut seen = [0usize; 3];
    for effect in EFFECTS {
        for cf in COUNTERFACTUALS {
            let c = Candidate {
                class: RUBICON_CLASS,
                method: ROUTE_ON_REVISION,
                phase: KanbanColumn::Evaluation,
                verdict: RevisionVerdict {
                    effect,
                    counterfactual: cf,
                },
                claim: oracle(effect, cf),
            };
            let j = judge(&s, &c).expect("admitted and run");
            assert_eq!(j.next, oracle(effect, cf), "{effect:?}/{cf:?}");
            assert!(j.claim_held);
            seen[match j.next {
                Some(KanbanColumn::Commit) => 0,
                Some(_) => 1,
                None => 2,
            }] += 1;
        }
    }
    assert_eq!(seen, [1, 5, 3], "Commit, Plan and hold are all reached");
}

#[test]
fn a_claimed_commit_does_not_commit() {
    let c = parse_candidate(&line("IncreaseEligible", "NotRun", "Commit")).unwrap();
    let j = judge(&store(), &c).unwrap();
    assert_eq!(j.next, Some(KanbanColumn::Plan));
    assert!(!j.claim_held);
}

#[test]
fn the_question_asks_and_does_not_answer() {
    let q = question(
        KanbanColumn::Evaluation,
        RevisionVerdict::unadjudicated(EvidentialEffect::IncreaseEligible),
    );
    assert!(q.contains("claim=<ANSWER>"));
    assert!(q.contains(&format!("0x{RUBICON_CLASS:08X}")));
    // The template line itself is not a candidate.
    assert!(matches!(
        parse_candidate(&q),
        Err(ParseRefusal::BadValue { key: "claim", .. })
    ));
}

#[test]
fn a_well_formed_answer_parses_with_surrounding_text() {
    let text = format!("Sure.\n  {}\n", line("NoIncrease", "Necessary", "Plan"));
    let c = parse_candidate(&text).unwrap();
    assert_eq!(c.class, RUBICON_CLASS);
    assert_eq!(c.method, MethodId(0));
    assert_eq!(c.verdict.effect, EvidentialEffect::NoIncrease);
    assert_eq!(c.claim, Some(KanbanColumn::Plan));
    let hold = parse_candidate(&line("Suspend", "NotRun", "Hold")).unwrap();
    assert_eq!(hold.claim, None);
}

#[test]
fn malformed_answers_are_refused_by_name() {
    let ok = line("NoIncrease", "Necessary", "Plan");
    assert_eq!(parse_candidate("Plan."), Err(ParseRefusal::NoCandidate));
    assert_eq!(
        parse_candidate(&format!("{ok}\n{ok}")),
        Err(ParseRefusal::SeveralCandidates)
    );
    assert_eq!(
        parse_candidate(&format!("{ok} mood=sure")),
        Err(ParseRefusal::UnknownKey("mood".into()))
    );
    assert_eq!(
        parse_candidate(&format!("{ok} claim=Commit")),
        Err(ParseRefusal::DuplicateKey("claim"))
    );
    assert_eq!(
        parse_candidate(&ok.replace(" claim=Plan", "")),
        Err(ParseRefusal::MissingKey("claim"))
    );
    assert!(matches!(
        parse_candidate(&line("Maybe", "Necessary", "Plan")),
        Err(ParseRefusal::BadValue { key: "effect", .. })
    ));
}

#[test]
fn an_unregistered_address_runs_nothing() {
    let s = store();
    let mut c = parse_candidate(&line("IncreaseEligible", "Necessary", "Commit")).unwrap();
    c.method = MethodId(7);
    assert!(matches!(
        judge(&s, &c),
        Err(FlowRefusal::Store(Refusal::UnknownMethod { .. }))
    ));
    c.method = ROUTE_ON_REVISION;
    c.class = 0x7F0C_0001;
    assert!(matches!(
        judge(&s, &c),
        Err(FlowRefusal::Store(Refusal::UnknownClass(_)))
    ));
}

#[test]
fn a_reference_from_another_store_is_refused() {
    let issuer = store();
    let other = store();
    let c = parse_candidate(&line("IncreaseEligible", "Necessary", "Commit")).unwrap();
    let r = resolve(&issuer, &c).unwrap();
    assert!(matches!(
        run(&other, &r, c.phase, c.verdict),
        Err(FlowRefusal::Store(Refusal::ForeignStore { .. }))
    ));
    assert_eq!(
        run(&issuer, &r, c.phase, c.verdict),
        Ok(Some(KanbanColumn::Commit))
    );
}
