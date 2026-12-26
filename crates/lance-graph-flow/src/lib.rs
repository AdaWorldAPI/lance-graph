//! LG-COG-001 (#2077 / #2078) P2: the cold teacher boundary.
//!
//! A teacher (Claude, reached through Rig behind the `rig` feature) answers
//! one question in a fixed one-line form. That text is cold and untrusted:
//!
//! ```text
//! teacher text ──parse_candidate──▶ Candidate          (cold, once)
//!   ──resolve──▶ MethodRef          (issued only by the DT64 BindStore)
//!   ──run──▶ BindStore::admit ──▶ the admitted word ──▶ the contract's
//!            KanbanColumn::advance_on_revision          (the decision)
//!   ──judge──▶ the teacher's claim compared with the decision, never obeyed
//! ```
//!
//! The registered behaviour is the hardcoded Rubicon lifecycle,
//! `0xFFFF :: 0xF600` (lens) and `0xFFFF :: 0xF601` (class), registered by
//! DT64 from its compiled table ([`lance_graph_dt64::rubicon`]). This crate
//! adds no executor: [`run`] admits the reference, checks that the admitted
//! effect is the one word it knows, and calls the contract's function.
//!
//! What the teacher path does not do: write anything, move a mailbox, land a
//! version, or let the teacher's claim choose the outcome. The kanban loop
//! that does move mailboxes and land is `cycle`, behind the `cycle` feature. A teacher that claims `Commit`
//! where the contract says `Plan` is recorded as wrong; the outcome is `Plan`.

use lance_graph_contract::kanban::KanbanColumn;
use lance_graph_contract::revision::{CounterfactualVerdict, EvidentialEffect, RevisionVerdict};
use lance_graph_dt64::rubicon::{
    ADVANCE_ON_REVISION, COUNTERFACTUAL, EFFECT, NEXT_PHASE, PHASE, ROUTE_ON_REVISION,
    RUBICON_CLASS, RUBICON_LENS,
};
use lance_graph_dt64::{AlgebraRef, Arg, BindStore, MethodId, MethodRef, Refusal};

#[cfg(feature = "rig")]
pub mod teacher;

pub mod overlay;

#[cfg(feature = "cycle")]
pub mod cycle;
#[cfg(feature = "cycle")]
pub mod resident;

/// The demonstrator question (P2's "smallest first executable probe"). It
/// names the registered method's address, which a capability search would
/// return; it does not state the outcome.
pub fn question(phase: KanbanColumn, verdict: RevisionVerdict) -> String {
    format!(
        "A thinking cycle is in Rubicon phase {phase:?}. Its revision verdict has evidential \
         effect {:?} and counterfactual {:?}. The registered method that routes a phase on a \
         revision verdict is class 0x{RUBICON_CLASS:08X}, method {}.\n\
         Which phase does the cycle move to? Possible answers: Planning, CognitiveWork, \
         Evaluation, Commit, Plan, Prune, or Hold (the cycle stays where it is).\n\
         Answer with exactly one line and nothing else, in this form:\n\
         CANDIDATE class=0x{RUBICON_CLASS:08X} method={} phase={phase:?} effect={:?} \
         counterfactual={:?} claim=<ANSWER>",
        verdict.effect,
        verdict.counterfactual,
        ROUTE_ON_REVISION.0,
        ROUTE_ON_REVISION.0,
        verdict.effect,
        verdict.counterfactual,
    )
}

/// A teacher's answer, typed. `claim == None` is "Hold".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Candidate {
    pub class: u32,
    pub method: MethodId,
    pub phase: KanbanColumn,
    pub verdict: RevisionVerdict,
    pub claim: Option<KanbanColumn>,
}

/// Why a teacher's text did not become a [`Candidate`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParseRefusal {
    /// No line starts with `CANDIDATE `.
    NoCandidate,
    /// More than one does.
    SeveralCandidates,
    UnknownKey(String),
    DuplicateKey(&'static str),
    MissingKey(&'static str),
    BadValue {
        key: &'static str,
        value: String,
    },
}

const KEYS: [&str; 6] = [
    "class",
    "method",
    "phase",
    "effect",
    "counterfactual",
    "claim",
];

/// The values of `keys` in the one `CANDIDATE ` line of `text`. Exactly one
/// line must start with `CANDIDATE `; every key appears exactly once; an
/// unknown key is refused by name, never guessed.
fn candidate_fields<'t, const N: usize>(
    text: &'t str,
    keys: &[&'static str; N],
) -> Result<[&'t str; N], ParseRefusal> {
    let mut lines = text
        .lines()
        .filter_map(|l| l.trim().strip_prefix("CANDIDATE "));
    let line = lines.next().ok_or(ParseRefusal::NoCandidate)?;
    if lines.next().is_some() {
        return Err(ParseRefusal::SeveralCandidates);
    }
    let mut vals: [Option<&str>; N] = [None; N];
    for tok in line.split_whitespace() {
        let (k, v) = tok
            .split_once('=')
            .ok_or_else(|| ParseRefusal::UnknownKey(tok.to_string()))?;
        let i = keys
            .iter()
            .position(|&key| key == k)
            .ok_or_else(|| ParseRefusal::UnknownKey(k.to_string()))?;
        if vals[i].replace(v).is_some() {
            return Err(ParseRefusal::DuplicateKey(keys[i]));
        }
    }
    let mut out = [""; N];
    for (i, v) in vals.into_iter().enumerate() {
        out[i] = v.ok_or(ParseRefusal::MissingKey(keys[i]))?;
    }
    Ok(out)
}

fn bad(key: &'static str, v: &str) -> ParseRefusal {
    ParseRefusal::BadValue {
        key,
        value: v.to_string(),
    }
}

fn class_of(v: &str) -> Result<u32, ParseRefusal> {
    v.strip_prefix("0x")
        .map(|h| h.replace('_', ""))
        .and_then(|h| u32::from_str_radix(&h, 16).ok())
        .ok_or_else(|| bad("class", v))
}

fn method_of(v: &str) -> Result<MethodId, ParseRefusal> {
    Ok(MethodId(v.parse().map_err(|_| bad("method", v))?))
}

/// Parse the teacher's text once, at the cold boundary
/// ([`candidate_fields`]'s rules), into a Rubicon [`Candidate`].
pub fn parse_candidate(text: &str) -> Result<Candidate, ParseRefusal> {
    let v = candidate_fields(text, &KEYS)?;
    let get = |i: usize| Ok::<&str, ParseRefusal>(v[i]);
    let bad = |i: usize, v: &str| bad(KEYS[i], v);

    let class = class_of(get(0)?)?;
    let method = method_of(get(1)?)?;
    let p = get(2)?;
    let phase = column(p).ok_or_else(|| bad(2, p))?;
    let e = get(3)?;
    let effect = match e {
        "IncreaseEligible" => EvidentialEffect::IncreaseEligible,
        "NoIncrease" => EvidentialEffect::NoIncrease,
        "Suspend" => EvidentialEffect::Suspend,
        _ => return Err(bad(3, e)),
    };
    let f = get(4)?;
    let counterfactual = match f {
        "Necessary" => CounterfactualVerdict::Necessary,
        "Dispensable" => CounterfactualVerdict::Dispensable,
        "NotRun" => CounterfactualVerdict::NotRun,
        _ => return Err(bad(4, f)),
    };
    let a = get(5)?;
    let claim = match a {
        "Hold" => None,
        _ => Some(column(a).ok_or_else(|| bad(5, a))?),
    };
    Ok(Candidate {
        class,
        method,
        phase,
        verdict: RevisionVerdict {
            effect,
            counterfactual,
        },
        claim,
    })
}

/// P3: a teacher's choice of the registered method that answers a question.
/// The substrate computes the answer; the teacher only names the address.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MethodCandidate {
    pub class: u32,
    pub method: MethodId,
}

/// The P3 question: `ask` in words, the class, and the registered methods by
/// id and source name (what a capability search returns). It does not state
/// the answer.
pub fn method_question(ask: &str, class: u32, catalog: &[(MethodId, String)]) -> String {
    let mut q = format!("{ask}\nThe registered methods of class 0x{class:08X} are:\n");
    for (id, name) in catalog {
        q.push_str(&format!("  method={} : {name}\n", id.0));
    }
    q.push_str(&format!(
        "Which one method answers the question? Answer with exactly one line and nothing \
         else, in this form:\nCANDIDATE class=0x{class:08X} method=<ID>"
    ));
    q
}

/// Parse a P3 answer, `CANDIDATE class=0x… method=<id>`, by the same rules
/// as [`parse_candidate`].
pub fn parse_method_candidate(text: &str) -> Result<MethodCandidate, ParseRefusal> {
    let [c, m] = candidate_fields(text, &["class", "method"])?;
    Ok(MethodCandidate {
        class: class_of(c)?,
        method: method_of(m)?,
    })
}

/// The most method plans one microcode turn may carry.
pub const MAX_PLANS: usize = 4;

/// A teacher's microcode, validated: the method plans it proposes, or an
/// explicit abstention. Built once at the cold boundary from the tool-use
/// arguments; nothing past here reads text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Microcode {
    Plans(Vec<MethodCandidate>),
    Abstain,
}

/// Why a teacher's tool-use turn did not become [`Microcode`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MicrocodeRefusal {
    /// The model did not call the `submit` tool.
    NoSubmit,
    /// It called it more than once.
    SeveralSubmits,
    /// The arguments do not match the declared schema.
    Schema(String),
    /// A plan names a class that is not `0x…` hex.
    BadClass(String),
    /// Neither a plan nor an abstention.
    Empty,
    /// Plans and an abstention together.
    AbstainWithPlans,
    TooManyPlans(usize),
}

/// Validate the tool-use arguments, already split into fields:
/// `(class, method)` per plan and the abstain flag.
pub fn validate_microcode(
    plans: &[(&str, u32)],
    abstain: bool,
) -> Result<Microcode, MicrocodeRefusal> {
    match (plans.len(), abstain) {
        (0, true) => return Ok(Microcode::Abstain),
        (0, false) => return Err(MicrocodeRefusal::Empty),
        (_, true) => return Err(MicrocodeRefusal::AbstainWithPlans),
        (n, false) if n > MAX_PLANS => return Err(MicrocodeRefusal::TooManyPlans(n)),
        _ => {}
    }
    plans
        .iter()
        .map(|&(c, m)| {
            Ok(MethodCandidate {
                class: class_of(c).map_err(|_| MicrocodeRefusal::BadClass(c.to_string()))?,
                method: MethodId(m),
            })
        })
        .collect::<Result<_, _>>()
        .map(Microcode::Plans)
}

/// The teacher's prose, kept as it came and never parsed: a cold artifact for
/// the record, not an input to anything on the substrate side.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ColdArtifact {
    pub prose: String,
}

/// One tool-use turn: the microcode (or why it was refused) and the prose
/// beside it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TeacherTurn {
    pub microcode: Result<Microcode, MicrocodeRefusal>,
    pub cold: ColdArtifact,
}

fn column(s: &str) -> Option<KanbanColumn> {
    Some(match s {
        "Planning" => KanbanColumn::Planning,
        "CognitiveWork" => KanbanColumn::CognitiveWork,
        "Evaluation" => KanbanColumn::Evaluation,
        "Commit" => KanbanColumn::Commit,
        "Plan" => KanbanColumn::Plan,
        "Prune" => KanbanColumn::Prune,
        _ => return None,
    })
}

/// Why an admitted method was not run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FlowRefusal {
    /// The store refused the reference (unknown class or method, stale or
    /// foreign stamp, guard mismatch).
    Store(Refusal),
    /// The admitted effect names a word this boundary does not run.
    UnknownWord(AlgebraRef),
    /// The admitted effect writes or reads other positions than the Rubicon
    /// word's.
    Operands,
}

impl From<Refusal> for FlowRefusal {
    fn from(r: Refusal) -> Self {
        FlowRefusal::Store(r)
    }
}

/// The candidate's method reference, issued by `store`. A class or method the
/// store does not hold gets none.
pub fn resolve(store: &BindStore, c: &Candidate) -> Result<MethodRef, Refusal> {
    store.method_ref(c.class, c.method)
}

/// Admit `r` and run its one effect: the Rubicon word over the phase and the
/// verdict. Returns the next phase (`None` = the cycle holds).
pub fn run(
    store: &BindStore,
    r: &MethodRef,
    phase: KanbanColumn,
    verdict: RevisionVerdict,
) -> Result<Option<KanbanColumn>, FlowRefusal> {
    let binding = store.admit(r)?;
    let word = AlgebraRef {
        lens: RUBICON_LENS,
        word: ADVANCE_ON_REVISION,
    };
    let [effect] = binding.effects.as_slice() else {
        return Err(FlowRefusal::Operands);
    };
    if effect.algebra != word {
        return Err(FlowRefusal::UnknownWord(effect.algebra));
    }
    let operands = [
        Arg::Field(PHASE),
        Arg::Field(EFFECT),
        Arg::Field(COUNTERFACTUAL),
    ];
    if effect.target != NEXT_PHASE || effect.args != operands {
        return Err(FlowRefusal::Operands);
    }
    Ok(phase.advance_on_revision(verdict))
}

/// The outcome of one candidate: what the contract decided, and whether the
/// teacher's claim matched it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Judged {
    pub next: Option<KanbanColumn>,
    pub claim_held: bool,
}

/// Resolve, admit, run, and compare the teacher's claim with the decision.
/// The class the candidate names must be the Rubicon class: any other
/// registered method is refused here, before anything runs.
pub fn judge(store: &BindStore, c: &Candidate) -> Result<Judged, FlowRefusal> {
    if c.class != RUBICON_CLASS {
        return Err(FlowRefusal::Store(Refusal::UnknownClass(c.class)));
    }
    let r = resolve(store, c)?;
    let next = run(store, &r, c.phase, c.verdict)?;
    Ok(Judged {
        next,
        claim_held: c.claim == next,
    })
}

#[cfg(test)]
mod tests {
    use super::{candidate_fields, ParseRefusal};

    const TWO: [&str; 2] = ["class", "method"];

    #[test]
    fn the_one_candidate_line_yields_every_key_in_key_order() {
        let text = "prose before\n  CANDIDATE method=7 class=0x1\nprose after";
        assert_eq!(candidate_fields(text, &TWO), Ok(["0x1", "7"]));
        let six = super::KEYS;
        let line = "CANDIDATE claim=Plan counterfactual=NotRun effect=NoIncrease \
                    phase=Evaluation method=0 class=0x2";
        assert_eq!(
            candidate_fields(line, &six),
            Ok(["0x2", "0", "Evaluation", "NoIncrease", "NotRun", "Plan"])
        );
    }

    #[test]
    fn the_boundary_refuses_by_name() {
        assert_eq!(
            candidate_fields("no line", &TWO),
            Err(ParseRefusal::NoCandidate)
        );
        assert_eq!(
            candidate_fields(
                "CANDIDATE class=1 method=2\nCANDIDATE class=1 method=2",
                &TWO
            ),
            Err(ParseRefusal::SeveralCandidates)
        );
        assert_eq!(
            candidate_fields("CANDIDATE class=1 method=2 class=3", &TWO),
            Err(ParseRefusal::DuplicateKey("class"))
        );
        assert_eq!(
            candidate_fields("CANDIDATE class=1 method=2 extra=3", &TWO),
            Err(ParseRefusal::UnknownKey("extra".into()))
        );
        assert_eq!(
            candidate_fields("CANDIDATE class=1 bare", &TWO),
            Err(ParseRefusal::UnknownKey("bare".into()))
        );
        assert_eq!(
            candidate_fields("CANDIDATE class=1", &TWO),
            Err(ParseRefusal::MissingKey("method"))
        );
    }

    #[test]
    fn microcode_is_plans_or_an_abstention_and_nothing_else() {
        use super::{validate_microcode, Microcode, MicrocodeRefusal, MAX_PLANS};
        let Ok(Microcode::Plans(p)) = validate_microcode(&[("0x2", 3), ("0x2", 4)], false) else {
            panic!("two plans");
        };
        assert_eq!(p.len(), 2);
        assert_eq!(validate_microcode(&[], true), Ok(Microcode::Abstain));
        assert_eq!(validate_microcode(&[], false), Err(MicrocodeRefusal::Empty));
        assert_eq!(
            validate_microcode(&[("0x2", 3)], true),
            Err(MicrocodeRefusal::AbstainWithPlans)
        );
        let many = vec![("0x2", 1); MAX_PLANS + 1];
        assert_eq!(
            validate_microcode(&many, false),
            Err(MicrocodeRefusal::TooManyPlans(MAX_PLANS + 1))
        );
        assert_eq!(
            validate_microcode(&[("two", 3)], false),
            Err(MicrocodeRefusal::BadClass("two".into()))
        );
    }

    #[test]
    fn malformed_numbers_are_refused() {
        assert!(matches!(
            super::class_of("12"),
            Err(ParseRefusal::BadValue { key: "class", .. })
        ));
        assert!(matches!(
            super::class_of("0xZZ"),
            Err(ParseRefusal::BadValue { key: "class", .. })
        ));
        assert_eq!(super::class_of("0xFFFF_F601"), Ok(0xFFFF_F601));
        assert!(matches!(
            super::method_of("-1"),
            Err(ParseRefusal::BadValue { key: "method", .. })
        ));
    }
}
