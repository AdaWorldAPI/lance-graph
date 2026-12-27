//! XLOG coverage reconciliation.
//!
//! XLOG's census (`xlog-cube/examples/coverage.rs`) counts which compiled
//! rules the cube admits, over EMPTY base relations, so "admitted" says
//! nothing about correctness. This probe runs the same compiled plan on the
//! cube over NON-EMPTY base relations and compares the cube's output with an
//! independent naive Datalog evaluator over the parsed AST ([`naive`]), with
//! XLOG's own reference evaluator
//! (`xlog_logic::hypergraph::evaluate_scc_fixpoint`) as a cross-check. Neither
//! reads the compiled plan the cube runs. Each compiled rule gets a [`Rung`]
//! on an evidence ladder.
//!
//! A lab probe and an oracle arm: cold, correctness only, never a timing gate.

use std::collections::{BTreeMap, BTreeSet};

pub mod datafrog_arm;
pub mod naive;

use xlog_core::{RelId, ScalarType};
use xlog_cube::{CubeExecutor, Report};
use xlog_ir::{ConstValue, ExecutionPlan};
use xlog_logic::hypergraph::{
    evaluate_scc_fixpoint, AppearanceOrder, FixpointConfig, RefRelation, RefRelationStore, RefValue,
};
use xlog_logic::{parse_program, Atom, BodyLiteral, Compiler, Program, Rule, Term};

/// The seed whose base relations are the complete graph over values 0..6
/// (36 rows, self-loops included) instead of random rows. Sparse random rows
/// almost never close a triangle, cycle or clique; this seed always does.
pub const DENSE_SEED: u64 = 0xD15E_0000_0000_0008;

/// The seed whose base relations are the complete graph over values 0..4
/// (16 rows). A wide rule over the dense seed can exceed the naive oracle's
/// bound (a 7-variable path is 6^7 rows); over this one it is 4^7. A seed on
/// which the oracle hits its bound is skipped for that head, not judged.
pub const DENSE_SMALL_SEED: u64 = 0xD15E_0000_0000_0004;

/// Six random seeds and the two dense ones. Each random seed draws one set
/// of random base rows.
pub const DEFAULT_SEEDS: [u64; 8] = [
    DENSE_SEED,
    DENSE_SMALL_SEED,
    0x2545_F491_4F6C_DD1D,
    0x9E37_79B9_7F4A_7C15,
    0xD1B5_4A32_D192_ED03,
    0x5EED_D1A6,
    0x1234_5678_9ABC_DEF1,
    0xC2B2_AE3D_27D4_EB4F,
];

/// The reference evaluator enumerates every assignment of the rule's
/// variables over a value domain. A rule whose bound `values ^ variables`
/// exceeds this is reported oracle-unavailable instead of being run, so a
/// census over large programs terminates. A policy pin, not a measurement.
const MAX_ASSIGNMENTS: f64 = 5_000_000.0;

/// The evidence ladder, lowest to highest. Ord follows declaration order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Rung {
    /// The literal did not compile. Program-level.
    Observed,
    /// Compiled, but `execute_plan` returned `Err` for the whole plan.
    Compiled,
    /// The cube refused this rule's SCC.
    Refused,
    /// The cube reported the rule as ran over EMPTY base relations (the
    /// admission census) and refused it over non-empty ones. In a recursive
    /// SCC an empty seed delta ends the loop before any recursive body is
    /// lowered, so admission over empty bases cannot see these.
    RefusedOnData,
    /// The cube ran it; no oracle answer was available.
    LoweredUnverified,
    /// Oracle answer differs from the cube's on at least one seed.
    OracleDisagrees,
    /// Oracle answer equals the cube's on every seed.
    OracleAgrees,
}

impl Rung {
    /// The rung's name as printed by the census.
    pub fn label(self) -> &'static str {
        match self {
            Rung::Observed => "observed",
            Rung::Compiled => "compiled",
            Rung::Refused => "refused",
            Rung::RefusedOnData => "refused-on-data",
            Rung::LoweredUnverified => "lowered-unverified",
            Rung::OracleDisagrees => "oracle-disagrees",
            Rung::OracleAgrees => "oracle-agrees",
        }
    }
}

/// One compiled rule (same unit as coverage.rs: one entry of
/// `report.ran` or `report.refused`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuleRecord {
    /// The rule's head predicate.
    pub head: String,
    /// Where the rule sits on the ladder.
    pub rung: Rung,
    /// Refusal text, oracle-unavailable reason, or disagreement detail. Empty for OracleAgrees.
    pub reason: String,
    /// The rule's SCC is recursive (xlog-cube evaluates recursive SCCs with a
    /// host loop over owned rows, not on cube masks). From `Scc::is_recursive`,
    /// false for a head the fork routed to a cube set expression.
    pub host_loop: bool,
    /// The fork's route for the head (`Report::routed`): `set`, `reach`, or
    /// empty when the head took the row paths or did not run.
    pub route: &'static str,
    /// Which oracle produced the verdict: `naive` (this crate's independent
    /// evaluator), `xlog-ref` (XLOG's reference evaluator, used only when the
    /// naive one is unavailable), or empty when neither answered.
    pub oracle: &'static str,
    /// XLOG's reference evaluator on the same seeds, as a cross-check:
    /// `agree`, `disagree`, or `unavailable`. Never decides the rung while
    /// the naive oracle has an answer.
    pub xlog_ref: &'static str,
    /// Seeds on which the deciding oracle's answer for this head was
    /// non-empty. Anti-vacuity: an agreement over only empty answers is
    /// reported, not hidden.
    pub nonempty_seeds: usize,
    /// The Datafrog evaluator ([`datafrog_arm`]) on the same seeds, as a
    /// third cross-check: `agree`, `disagree`, `not-applicable`, or empty when
    /// no Datafrog run happened for the rule. Never decides the rung.
    pub datafrog: &'static str,
    /// The first disagreement or not-applicable reason of the Datafrog run.
    /// Empty otherwise.
    pub datafrog_reason: String,
    /// The naive oracle against Datafrog on the same seeds, with no cube
    /// involved: `agree`, `disagree` or `unavailable`. Set for every compiled
    /// rule, refused ones included, so a refusal still has an expected answer
    /// that two independent evaluators agree on. Never decides the rung.
    pub reference: &'static str,
    /// Seeds on which the naive oracle's answer for this head was non-empty
    /// in the reference comparison. An agreement with 0 here is two empty
    /// answers agreeing.
    pub reference_nonempty: usize,
    /// The first disagreement, or why no comparison was possible. Empty when
    /// the two agree.
    pub reference_reason: String,
}

/// The result for one program literal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProgramRecord {
    /// One record per compiled rule.
    pub rules: Vec<RuleRecord>,
    /// The program-level rung when no rule exists (Observed / Compiled).
    pub program_rung: Option<Rung>,
    /// Why the program-level rung was assigned. Empty when `program_rung` is `None`.
    pub program_reason: String,
}

/// Result of comparing two row sets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Compare {
    /// Both sides hold the same set of rows.
    Agree,
    /// The sides differ; both lists are sorted.
    Disagree {
        /// Rows the cube produced and the oracle did not.
        cube_only: Vec<Vec<i128>>,
        /// Rows the oracle produced and the cube did not.
        oracle_only: Vec<Vec<i128>>,
    },
}

/// Every `r#"..."#` literal of `text`, exactly as coverage.rs splits them.
pub fn literals(text: &str) -> Vec<&str> {
    text.split("r#\"")
        .skip(1)
        .filter_map(|t| t.split("\"#").next())
        .collect()
}

/// Set comparison: both sides are deduplicated first.
pub fn compare(cube: &[Vec<i128>], oracle: &[Vec<i128>]) -> Compare {
    let c: BTreeSet<Vec<i128>> = cube.iter().cloned().collect();
    let o: BTreeSet<Vec<i128>> = oracle.iter().cloned().collect();
    let cube_only: Vec<Vec<i128>> = c.difference(&o).cloned().collect();
    let oracle_only: Vec<Vec<i128>> = o.difference(&c).cloned().collect();
    if cube_only.is_empty() && oracle_only.is_empty() {
        Compare::Agree
    } else {
        Compare::Disagree {
            cube_only,
            oracle_only,
        }
    }
}

/// What the oracle stage concluded for one head.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Verdict {
    Agree,
    Disagree(String),
    Unavailable(String),
}

impl Verdict {
    fn label(&self) -> &'static str {
        match self {
            Verdict::Agree => "agree",
            Verdict::Disagree(_) => "disagree",
            Verdict::Unavailable(_) => "unavailable",
        }
    }

    /// Disagreement outranks unavailability, which outranks agreement: a head
    /// is `OracleAgrees` only if every seed agreed.
    fn rank(&self) -> u8 {
        match self {
            Verdict::Agree => 0,
            Verdict::Unavailable(_) => 1,
            Verdict::Disagree(_) => 2,
        }
    }
}

/// One evaluator's rows for a head, sorted, or why it could not answer.
pub type OracleRows = Result<Vec<Vec<i128>>, String>;

/// Per head, across seeds: how many seeds gave each oracle a non-empty
/// answer, and the first seeded run on which the cube refused the rule.
#[derive(Debug, Clone, Default)]
struct Nonempty {
    naive: usize,
    xref: usize,
    refused_on_data: Option<String>,
}

/// Per head: the naive, `xlog-ref` and Datafrog verdicts, and the counts.
type Verdicts = (Verdict, Verdict, Verdict, Nonempty);

/// A base predicate and the rows it gets on each seed.
#[derive(Debug, Clone)]
enum BaseRows {
    /// Binary `u32`: the cube can hold it. The program's facts when it states
    /// any (used on every seed), otherwise `None` (random rows per seed).
    Binary(Option<Vec<(u32, u32)>>),
    /// One-column `u32`: the cube holds it as a set (`put_set`), and the
    /// rules over it the fork routes to set expressions. The program's facts
    /// when it states any, otherwise random ids per seed.
    Unary(Option<Vec<u32>>),
    /// No column: a truth, handed to the cube with `put_truth`. True when
    /// the program states it, otherwise `None` (either truth, per seed).
    Nullary(Option<bool>),
    /// More than two columns, `u32`: handed to the cube with `put_rows`. Its
    /// width, and the program's facts when it states any, otherwise `None`
    /// (random rows per seed).
    Wide(usize, Option<Vec<Vec<u32>>>),
    /// A relation with a float column: handed to the cube as typed rows
    /// (`put_values`). Its column types, and the program's facts when it
    /// states any, otherwise `None` (random rows per seed).
    Typed(Vec<ScalarType>, Option<Vec<Vec<ConstValue>>>),
    /// Any other arity or type: the cube cannot hold it, so it never gets
    /// rows and refuses every rule that reads it. The naive oracle gets the
    /// stated integer facts (none stated is the empty relation), or the
    /// reason it cannot. Only the rules that READ it are affected.
    Other(Result<Vec<Vec<i128>>, String>),
}

type BaseSpec = (String, BaseRows);

/// The column types the compiler inferred, per predicate.
use naive::Types;

/// The column types the compiler inferred for the program it compiled.
fn inferred_types(c: &Compiler) -> Vec<(String, Vec<ScalarType>)> {
    c.schemas()
        .iter()
        .map(|(name, s)| (name.clone(), s.columns.iter().map(|c| c.1).collect()))
        .collect()
}

/// The column types of one predicate.
fn types_of<'a>(types: &'a Types, name: &str) -> Option<&'a Vec<ScalarType>> {
    types.iter().find(|(n, _)| n == name).map(|(_, t)| t)
}

/// What the oracles evaluate for one program, built once from the AST.
struct OracleProgram {
    /// The rules per head: the AST's proper rules, plus one generated rule
    /// per query (`__xlog_query_{i}`, built as the compiler builds it).
    by_head: BTreeMap<String, Vec<Rule>>,
    /// Ground facts the program states for a derived predicate: they seed
    /// that predicate in the naive oracle and are handed to the cube, as
    /// any host would. `Err` when they are not integer rows.
    derived_facts: BTreeMap<String, Result<Vec<Vec<i128>>, String>>,
}

/// The base rows handed to the cube, per relation name.
type Supplied = Vec<(String, Vec<(u32, u32)>)>;

/// The one-column bases handed to the cube as sets, per relation name.
type SuppliedSets = Vec<(String, Vec<u32>)>;

/// The zero-column relations handed to the cube as truths.
type SuppliedTruths = Vec<(String, bool)>;

/// The relations of more than two columns handed to the cube, with their
/// width.
type SuppliedWide = Vec<(String, usize, Vec<Vec<u32>>)>;

/// The relations handed to the cube as typed rows.
type SuppliedTyped = Vec<(String, Vec<ScalarType>, Vec<Vec<ConstValue>>)>;

fn first_line(s: &str) -> String {
    s.lines().next().unwrap_or("").to_string()
}

/// Reconcile one program: compile, run on the cube, and compare each ran
/// head with the reference evaluator on every seed.
pub fn reconcile(src: &str, seeds: &[u64]) -> ProgramRecord {
    let mut c = Compiler::new();
    let plan = match c.compile(src) {
        Ok(p) => p,
        Err(e) => {
            return ProgramRecord {
                rules: Vec::new(),
                program_rung: Some(Rung::Observed),
                program_reason: first_line(&e.to_string()),
            }
        }
    };
    let rel_ids: Vec<(String, RelId)> = c
        .rel_ids()
        .iter()
        .map(|(name, id)| (name.clone(), *id))
        .collect();

    let types = inferred_types(&c);

    // Admission run, as coverage.rs: base relations of arity 2 are empty.
    let mut ex = CubeExecutor::new();
    for (name, types) in &types {
        ex.declare(name, types);
    }
    for (name, id) in c.rel_ids() {
        ex.register_relation(*id, name);
        let derived = plan
            .sccs
            .iter()
            .zip(&plan.rules_by_scc)
            .any(|(s, r)| !r.is_empty() && s.predicates.contains(name));
        if !derived && plan.rel_arities.get(id) == Some(&2) {
            ex.put_relation(name, &[]);
        }
    }
    let report = match ex.execute_plan(&plan) {
        Ok(r) => r,
        Err(e) => {
            return ProgramRecord {
                rules: Vec::new(),
                program_rung: Some(Rung::Compiled),
                program_reason: format!("{e:?}"),
            }
        }
    };

    let mut host_loop_of: BTreeMap<String, bool> = BTreeMap::new();
    for (i, scc_rules) in plan.rules_by_scc.iter().enumerate() {
        let recursive = plan.sccs.get(i).is_some_and(|s| s.is_recursive);
        for r in scc_rules {
            *host_loop_of.entry(r.head.clone()).or_insert(false) |= recursive;
        }
    }
    let route_of = |head: &str| -> &'static str {
        match report
            .routed
            .iter()
            .find(|(h, _)| h == head)
            .map(|(_, r)| r.as_str())
        {
            Some("set") => "set",
            Some("reach") => "reach",
            _ => "",
        }
    };
    let host_loop =
        |head: &str| host_loop_of.get(head).copied().unwrap_or(false) && route_of(head).is_empty();

    let mut rules: Vec<RuleRecord> = Vec::new();
    for head in &report.ran {
        rules.push(RuleRecord {
            head: head.clone(),
            rung: Rung::LoweredUnverified,
            reason: String::new(),
            host_loop: host_loop(head),
            route: route_of(head),
            oracle: "",
            xlog_ref: "",
            nonempty_seeds: 0,
            datafrog: "",
            datafrog_reason: String::new(),
            reference: "",
            reference_nonempty: 0,
            reference_reason: String::new(),
        });
    }
    for (head, why) in &report.refused {
        rules.push(RuleRecord {
            head: head.clone(),
            rung: Rung::Refused,
            reason: why.clone(),
            host_loop: host_loop(head),
            route: route_of(head),
            oracle: "",
            xlog_ref: "",
            nonempty_seeds: 0,
            datafrog: "",
            datafrog_reason: String::new(),
            reference: "",
            reference_nonempty: 0,
            reference_reason: String::new(),
        });
    }

    let ran: BTreeSet<String> = report.ran.iter().cloned().collect();
    if !ran.is_empty() {
        let verdicts = oracle_stage(src, &plan, &rel_ids, &types, seeds, &ran);
        for r in rules
            .iter_mut()
            .filter(|r| r.rung == Rung::LoweredUnverified)
        {
            let (naive, xref, dfrog, nonempty) =
                verdicts.get(&r.head).cloned().unwrap_or_else(|| {
                    let none = Verdict::Unavailable("no oracle verdict".to_string());
                    (none.clone(), none.clone(), none, Nonempty::default())
                });
            if let Some(why) = nonempty.refused_on_data {
                r.rung = Rung::RefusedOnData;
                r.reason = why;
                continue;
            }
            r.xlog_ref = xref.label();
            let (label, why) = datafrog_label(&dfrog);
            r.datafrog = label;
            r.datafrog_reason = why;
            let (chosen, name) = match (&naive, &xref) {
                (Verdict::Unavailable(_), Verdict::Agree | Verdict::Disagree(_)) => {
                    (xref.clone(), "xlog-ref")
                }
                (Verdict::Unavailable(_), _) => (naive.clone(), ""),
                _ => (naive.clone(), "naive"),
            };
            r.oracle = name;
            r.nonempty_seeds = if name == "xlog-ref" {
                nonempty.xref
            } else {
                nonempty.naive
            };
            match chosen {
                // Empty answers agreeing is not evidence (D-XLOG-COV-0 stop
                // condition): such a rule stays unverified, with the reason.
                Verdict::Agree if r.nonempty_seeds == 0 => {
                    r.reason = format!("agreed only on empty answers ({name} oracle)");
                }
                Verdict::Agree => r.rung = Rung::OracleAgrees,
                Verdict::Disagree(detail) => {
                    r.rung = Rung::OracleDisagrees;
                    r.reason = detail;
                }
                Verdict::Unavailable(why) => r.reason = why,
            }
        }
    }

    let heads: BTreeSet<String> = rules.iter().map(|r| r.head.clone()).collect();
    let reference = reference_stage(src, &plan, &types, seeds, &heads);
    for r in &mut rules {
        let (verdict, nonempty) = reference
            .get(&r.head)
            .cloned()
            .unwrap_or_else(|| (Verdict::Unavailable("no reference verdict".to_string()), 0));
        r.reference = verdict.label();
        r.reference_nonempty = nonempty;
        r.reference_reason = match verdict {
            Verdict::Agree => String::new(),
            Verdict::Disagree(why) | Verdict::Unavailable(why) => why,
        };
    }

    ProgramRecord {
        rules,
        program_rung: None,
        program_reason: String::new(),
    }
}

/// The naive oracle against Datafrog for every head in `heads`, on every
/// seed, without the cube: what the two independent evaluators expect a rule
/// to produce, whether or not the cube runs it. Seeds on which the naive
/// oracle hit a size bound are skipped. Per head: the merged verdict
/// (disagreement outranks unavailability, which outranks agreement) and the
/// number of seeds with a non-empty naive answer.
fn reference_stage(
    src: &str,
    plan: &ExecutionPlan,
    types: &Types,
    seeds: &[u64],
    heads: &BTreeSet<String>,
) -> BTreeMap<String, (Verdict, usize)> {
    let all = |why: String| -> BTreeMap<String, (Verdict, usize)> {
        heads
            .iter()
            .map(|h| (h.clone(), (Verdict::Unavailable(why.clone()), 0)))
            .collect()
    };
    if seeds.is_empty() {
        return all("no seeds".to_string());
    }
    let program = match parse_program(src) {
        Ok(p) => p,
        Err(e) => return all(format!("ast parse failed: {}", first_line(&e.to_string()))),
    };
    let mut base = base_relations(&program);
    type_floats(&mut base, &program, types);
    let mut op = oracle_program(&program);
    round_literals(&mut op, types);
    let (pool, floats) = (value_pool(&program), float_pool(&program));

    let mut merged: BTreeMap<String, (Verdict, usize)> = BTreeMap::new();
    let mut judged: BTreeMap<String, usize> = BTreeMap::new();
    let mut skipped: BTreeMap<String, String> = BTreeMap::new();
    for &seed in seeds {
        let seeded = seed_relations(&base, &op, seed, (&pool, &floats));
        let naive_rows = naive_for_seed(&op, &base, plan, types, seeded.naive.clone());
        let dfrog_rows = datafrog_for_seed(&op, &base, plan, seeded.naive);
        for head in heads {
            let verdict = match (naive_rows.get(head), dfrog_rows.get(head)) {
                (Some(Err(why)), _) if is_bound(why) => {
                    skipped.insert(head.clone(), format!("seed {seed}: {why}"));
                    continue;
                }
                (None, _) => Verdict::Unavailable(format!("no AST rule for head {head}")),
                (Some(Err(why)), _) => Verdict::Unavailable(format!("naive: {why}")),
                (_, None) => Verdict::Unavailable(format!("no datafrog answer for head {head}")),
                (_, Some(Err(why))) => Verdict::Unavailable(why.clone()),
                (Some(Ok(naive)), Some(Ok(dfrog))) => {
                    if !naive.is_empty() {
                        merged.entry(head.clone()).or_insert((Verdict::Agree, 0)).1 += 1;
                    }
                    match compare(naive, dfrog) {
                        Compare::Agree => Verdict::Agree,
                        Compare::Disagree {
                            cube_only,
                            oracle_only,
                        } => Verdict::Disagree(format!(
                            "seed={seed} naive_only={:?} datafrog_only={:?}",
                            first_three(&cube_only),
                            first_three(&oracle_only)
                        )),
                    }
                }
            };
            *judged.entry(head.clone()).or_default() += 1;
            let slot = merged.entry(head.clone()).or_insert((Verdict::Agree, 0));
            if slot.0.rank() < verdict.rank() {
                slot.0 = verdict;
            }
        }
    }
    // A head judged on no seed (every seed hit the naive bound).
    for (head, why) in skipped {
        if judged.get(&head).copied().unwrap_or(0) == 0 {
            merged.insert(head, (Verdict::Unavailable(why), 0));
        }
    }
    merged
}

/// Run every seed: cube on the seed's rows, reference evaluator on the same
/// rows, and merge the per-seed verdicts per ran head.
fn oracle_stage(
    src: &str,
    plan: &ExecutionPlan,
    rel_ids: &[(String, RelId)],
    types: &Types,
    seeds: &[u64],
    ran: &BTreeSet<String>,
) -> BTreeMap<String, Verdicts> {
    let all = |why: String| -> BTreeMap<String, Verdicts> {
        ran.iter()
            .map(|h| {
                let v = Verdict::Unavailable(why.clone());
                (h.clone(), (v.clone(), v.clone(), v, Nonempty::default()))
            })
            .collect()
    };
    if seeds.is_empty() {
        return all("no seeds".to_string());
    }
    let program = match parse_program(src) {
        Ok(p) => p,
        Err(e) => return all(format!("ast parse failed: {}", first_line(&e.to_string()))),
    };
    let mut base = base_relations(&program);
    type_floats(&mut base, &program, types);
    let mut op = oracle_program(&program);
    round_literals(&mut op, types);
    // The cube is never given these facts, so its answer over their relation
    // is no answer: the heads reading it are unavailable, not disagreements.
    let unheld = |name: &str| Err(format!("the cube holds no id for a fact of {name}"));
    for (name, rows) in &mut base {
        if let BaseRows::Other(facts) = rows {
            if facts.as_ref().is_ok_and(|f| !f.is_empty()) {
                *facts = unheld(name);
            }
        }
    }
    for (name, facts) in &mut op.derived_facts {
        if facts
            .as_ref()
            .is_ok_and(|f| f.iter().any(|row| ids_of(row).is_none()))
        {
            *facts = unheld(name);
        }
    }

    let (pool, floats) = (value_pool(&program), float_pool(&program));
    let mut merged: BTreeMap<String, Verdicts> = BTreeMap::new();
    let mut counts: BTreeMap<String, Nonempty> = BTreeMap::new();
    // Per head: naive verdicts counted, and the last seed skipped because
    // the naive oracle hit its bound there.
    let mut judged: BTreeMap<String, usize> = BTreeMap::new();
    let mut skipped: BTreeMap<String, String> = BTreeMap::new();
    let mut note = |head: &str, naive: Option<Verdict>, xref: Verdict, dfrog: Verdict| {
        let slot = merged.entry(head.to_string()).or_insert((
            Verdict::Agree,
            Verdict::Agree,
            Verdict::Agree,
            Nonempty::default(),
        ));
        if let Some(naive) = naive {
            if slot.0.rank() < naive.rank() {
                slot.0 = naive;
            }
        }
        if slot.1.rank() < xref.rank() {
            slot.1 = xref;
        }
        if slot.2.rank() < dfrog.rank() {
            slot.2 = dfrog;
        }
    };
    for &seed in seeds {
        let seeded = seed_relations(&base, &op, seed, (&pool, &floats));
        let (ex, seed_report) = match run_cube(plan, rel_ids, types, &seeded) {
            Ok(x) => x,
            Err(e) => {
                for head in ran {
                    let v = Verdict::Unavailable(format!("seed {seed}: cube plan failed: {e}"));
                    note(head, Some(v.clone()), v.clone(), v);
                }
                continue;
            }
        };
        let dfrog_rows = datafrog_for_seed(&op, &base, plan, seeded.naive.clone());
        let naive_rows = naive_for_seed(&op, &base, plan, types, seeded.naive);
        let oracle = oracle_for_seed(&op, &base, plan, seeded.store);
        for head in ran {
            if !seed_report.ran.contains(head) {
                let why = seed_report
                    .refused
                    .iter()
                    .find(|(h, _)| h == head)
                    .map_or("not run", |(_, w)| w.as_str());
                let why = format!("seed {seed}: cube refused it over non-empty bases: {why}");
                counts
                    .entry(head.clone())
                    .or_default()
                    .refused_on_data
                    .get_or_insert(why.clone());
                let v = Verdict::Unavailable(why);
                note(head, Some(v.clone()), v.clone(), v);
                continue;
            }
            let c = counts.entry(head.clone()).or_default();
            if matches!(naive_rows.get(head), Some(Ok(r)) if !r.is_empty()) {
                c.naive += 1;
            }
            if matches!(oracle.get(head), Some(Ok(r)) if !r.is_empty()) {
                c.xref += 1;
            }
            let cube = cube_rows(&ex, head, types);
            let judge = |rows: Option<&OracleRows>| match rows {
                None => Verdict::Unavailable(format!("no AST rule for head {head}")),
                Some(Err(why)) => Verdict::Unavailable(why.clone()),
                Some(Ok(rows)) => match &cube {
                    Ok(cube) => verdict_of(seed, cube, rows),
                    Err(why) => Verdict::Unavailable(why.clone()),
                },
            };
            let naive = match naive_rows.get(head) {
                Some(Err(why)) if is_bound(why) => {
                    skipped.insert(head.clone(), format!("seed {seed}: {why}"));
                    None
                }
                rows => {
                    *judged.entry(head.clone()).or_default() += 1;
                    Some(judge(rows))
                }
            };
            note(
                head,
                naive,
                judge(oracle.get(head)),
                judge(dfrog_rows.get(head)),
            );
        }
    }
    // A head the naive oracle judged on no seed at all has no naive verdict.
    for (head, why) in skipped {
        if judged.get(&head).copied().unwrap_or(0) == 0 {
            if let Some(slot) = merged.get_mut(&head) {
                slot.0 = Verdict::Unavailable(why);
            }
        }
    }
    for (head, c) in counts {
        if let Some(slot) = merged.get_mut(&head) {
            slot.3 = c;
        }
    }
    merged
}

/// The naive oracle stopped at one of its size bounds: that seed says
/// nothing about the rule, so it is skipped rather than judged.
fn is_bound(why: &str) -> bool {
    why.starts_with("naive oracle: more than")
}

/// The number the oracles know a value by.
fn number(v: &ConstValue) -> Option<i128> {
    Some(match v {
        ConstValue::U32(v) => i128::from(*v),
        ConstValue::U64(v) => i128::from(*v),
        ConstValue::I32(v) => i128::from(*v),
        ConstValue::I64(v) => i128::from(*v),
        ConstValue::F32(v) => naive::float(f64::from(*v)),
        ConstValue::F64(v) => naive::float(*v),
        ConstValue::Bool(_) | ConstValue::Symbol(_) => return None,
    })
}

fn numbers(rows: &[Vec<ConstValue>]) -> Option<Vec<Vec<i128>>> {
    let row = |r: &Vec<ConstValue>| r.iter().map(number).collect();
    rows.iter().map(row).collect()
}

fn is_float(t: &ScalarType) -> bool {
    matches!(t, ScalarType::F32 | ScalarType::F64)
}

/// The cube's rows for a head as the oracles' numbers. An id is the number only
/// where the cube has no value for it, as in a relation given as bare ids.
fn cube_rows(ex: &CubeExecutor, head: &str, types: &Types) -> Result<Vec<Vec<i128>>, String> {
    if let Some(rows) = ex.values(head).and_then(|rows| numbers(&rows)) {
        return Ok(rows);
    }
    if types_of(types, head).is_some_and(|t| t.iter().any(is_float)) {
        return Err(format!("the cube has no values for the floats of {head}"));
    }
    let rows = ex.relation(head).unwrap_or_default();
    let row = |r: &Vec<u32>| r.iter().map(|&v| i128::from(v)).collect();
    Ok(rows.iter().map(row).collect())
}

/// One seed, one head: the cube's rows against the oracle's.
fn verdict_of(seed: u64, cube: &[Vec<i128>], oracle: &[Vec<i128>]) -> Verdict {
    match compare(cube, oracle) {
        Compare::Agree => Verdict::Agree,
        Compare::Disagree {
            cube_only,
            oracle_only,
        } => Verdict::Disagree(format!(
            "seed={seed} cube_only={:?} oracle_only={:?}",
            first_three(&cube_only),
            first_three(&oracle_only)
        )),
    }
}

fn first_three(rows: &[Vec<i128>]) -> &[Vec<i128>] {
    &rows[..rows.len().min(3)]
}

/// Base predicates of a program: every predicate some rule or query body
/// reads that is not the head of a rule with a non-empty body. A binary one
/// whose every use and stated fact has arity 2, with ground facts that fit
/// `u32`, is [`BaseRows::Binary`]; a one-column one under the same
/// conditions is [`BaseRows::Unary`], one with no column
/// [`BaseRows::Nullary`], a wider one [`BaseRows::Wide`]; any other is [`BaseRows::Other`] and affects only
/// the rules that read it.
fn base_relations(program: &Program) -> Vec<BaseSpec> {
    let derived: BTreeSet<&str> = program
        .proper_rules()
        .map(|r| r.head.predicate.as_str())
        .collect();
    let mut arities: BTreeMap<&str, BTreeSet<usize>> = BTreeMap::new();
    let bodies = program
        .rules
        .iter()
        .flat_map(|r| r.body.iter().filter_map(BodyLiteral::atom))
        .chain(program.queries.iter().map(|q| &q.atom));
    for atom in bodies {
        if !derived.contains(atom.predicate.as_str()) {
            arities
                .entry(atom.predicate.as_str())
                .or_default()
                .insert(atom.terms.len());
        }
    }
    let facts = facts_by_predicate(program);
    let mut out: Vec<BaseSpec> = Vec::new();
    for (name, used) in &arities {
        let stated = facts.get(name);
        let binary_rows = || -> Option<Option<Vec<(u32, u32)>>> {
            if !used.iter().all(|&n| n == 2) {
                return None;
            }
            let Some(atoms) = stated else {
                return Some(None);
            };
            let mut rows = Vec::with_capacity(atoms.len());
            for atom in atoms {
                match atom.terms.as_slice() {
                    [Term::Integer(x), Term::Integer(y)] => {
                        rows.push((u32::try_from(*x).ok()?, u32::try_from(*y).ok()?));
                    }
                    _ => return None,
                }
            }
            Some(Some(rows))
        };
        let unary_rows = || -> Option<Option<Vec<u32>>> {
            if !used.iter().all(|&n| n == 1) {
                return None;
            }
            let Some(atoms) = stated else {
                return Some(None);
            };
            let mut rows = Vec::with_capacity(atoms.len());
            for atom in atoms {
                match atom.terms.as_slice() {
                    [Term::Integer(x)] => rows.push(u32::try_from(*x).ok()?),
                    _ => return None,
                }
            }
            Some(Some(rows))
        };
        if used.iter().all(|&n| n == 0)
            && stated.is_none_or(|atoms| atoms.iter().all(|a| a.terms.is_empty()))
        {
            let truth = stated.map(|_| true);
            out.push(((*name).to_string(), BaseRows::Nullary(truth)));
            continue;
        }
        if let (1, Some(&k @ 3..)) = (used.len(), used.first()) {
            let facts = stated.map(|atoms| {
                integer_rows(atoms)?
                    .iter()
                    .map(|row| ids_of(row).filter(|r| r.len() == k))
                    .collect::<Option<Vec<_>>>()
            });
            // `None`: some stated fact is no row of `k` ids.
            if facts != Some(None) {
                out.push(((*name).to_string(), BaseRows::Wide(k, facts.flatten())));
                continue;
            }
        }
        let rows = match (binary_rows(), unary_rows()) {
            (Some(rows), _) => BaseRows::Binary(rows),
            (None, Some(rows)) => BaseRows::Unary(rows),
            (None, None) => BaseRows::Other(match stated {
                None => Ok(Vec::new()),
                Some(atoms) => integer_rows(atoms).ok_or_else(|| {
                    format!(
                        "base relation {name} is not binary u32 and its facts are not integer rows"
                    )
                }),
            }),
        };
        out.push(((*name).to_string(), rows));
    }
    out
}

/// A constant term as a value of type `t`, when it is one exactly.
fn constant(term: &Term, t: ScalarType) -> Option<ConstValue> {
    Some(match (term, t) {
        (Term::Integer(n), ScalarType::U32) => ConstValue::U32(u32::try_from(*n).ok()?),
        (Term::Integer(n), ScalarType::U64) => {
            ConstValue::U64(u32::try_from(*n).map(u64::from).ok()?)
        }
        (Term::Integer(n), ScalarType::F64) => constant(&Term::Float(*n as f64), t)?,
        (Term::Integer(n), ScalarType::F32) => constant(&Term::Float(*n as f64), t)?,
        (Term::Float(v), ScalarType::F64) => ConstValue::F64(*v),
        (Term::Float(v), ScalarType::F32) if f64::from(*v as f32).to_bits() == v.to_bits() => {
            ConstValue::F32(*v as f32)
        }
        _ => return None,
    })
}

/// Every float constant of the program's bodies.
fn float_literals(program: &Program) -> Vec<f64> {
    let mut out = Vec::new();
    let mut add = |t: &Term| {
        if let Term::Float(v) = t {
            out.push(*v);
        }
    };
    for lit in program.rules.iter().flat_map(|r| &r.body) {
        match lit {
            BodyLiteral::Comparison(c) => {
                add(&c.left);
                add(&c.right);
            }
            other => {
                if let Some(a) = other.atom() {
                    a.terms.iter().for_each(&mut add);
                }
            }
        }
    }
    out
}

/// Whether every float column of the program holds singles.
fn singles_only(types: &Types) -> bool {
    let mut floats = types
        .iter()
        .flat_map(|(_, t)| t)
        .filter(|t| is_float(t))
        .peekable();
    floats.peek().is_some() && floats.all(|t| *t == ScalarType::F32)
}

/// In a program of singles every float literal is one: the nearest.
fn round_literals(op: &mut OracleProgram, types: &Types) {
    if !singles_only(types) {
        return;
    }
    let round = |t: &mut Term| {
        if let Term::Float(v) = t {
            *v = f64::from(*v as f32);
        }
    };
    for rule in op.by_head.values_mut().flatten() {
        rule.head.terms.iter_mut().for_each(round);
        for lit in &mut rule.body {
            match lit {
                BodyLiteral::Positive(a) | BodyLiteral::Negated(a) => {
                    a.terms.iter_mut().for_each(round);
                }
                BodyLiteral::Comparison(c) => {
                    round(&mut c.left);
                    round(&mut c.right);
                }
                // The evaluator refuses these, and an `is` that computes a
                // single with a literal, which it takes for a double.
                BodyLiteral::Epistemic(_) | BodyLiteral::IsExpr(_) | BodyLiteral::Univ(_) => {}
            }
        }
    }
}

/// Give the base relations with a float column (beside numbers) typed rows.
/// One whose facts are not values of its types stays out of both oracles by
/// name. So does a program with singles and doubles and a literal no single
/// is: which of the two the literal is follows from the column it meets, and
/// the naive evaluator has no columns' types (see [`round_literals`]).
fn type_floats(base: &mut [BaseSpec], program: &Program, all: &Types) {
    let facts = facts_by_predicate(program);
    let literals = float_literals(program);
    for (name, rows) in base {
        let Some(types) = types_of(all, name).filter(|t| t.iter().any(is_float)) else {
            continue;
        };
        let held = |t: &ScalarType| is_float(t) || matches!(t, ScalarType::U32 | ScalarType::U64);
        let rounded = types.contains(&ScalarType::F32)
            && !singles_only(all)
            && literals
                .iter()
                .any(|v| constant(&Term::Float(*v), ScalarType::F32).is_none());
        let stated = facts.get(name.as_str()).map(|atoms| {
            let row = |a: &&Atom| {
                let cells = (a.terms.len() == types.len()).then(|| a.terms.iter().zip(types))?;
                cells.map(|(term, &t)| constant(term, t)).collect()
            };
            atoms.iter().map(row).collect::<Option<Vec<Vec<_>>>>()
        });
        *rows = match stated {
            Some(None) => BaseRows::Other(Err(format!("facts of {name} do not fit its types"))),
            _ if rounded => BaseRows::Other(Err(format!(
                "{name} holds f32 and a literal of the program is no f32"
            ))),
            _ if !types.iter().all(held) => BaseRows::Other(Err(format!(
                "{name} holds floats beside a type the oracles do not read"
            ))),
            Some(Some(rows)) => BaseRows::Typed(types.clone(), Some(rows)),
            None => BaseRows::Typed(types.clone(), None),
        };
    }
}

/// The floats random rows draw from: each literal with its neighbours in both
/// widths, and
/// the values at which orders differ.
fn float_pool(program: &Program) -> Vec<f64> {
    let mut pool: Vec<f64> = float_literals(program)
        .into_iter()
        .flat_map(|v| {
            let single = v as f32;
            let (above, below) = (single.next_up(), single.next_down());
            let singles = [f64::from(above), f64::from(below)];
            [[v, -v], [v.next_up(), v.next_down()], singles].concat()
        })
        .collect();
    pool.extend([
        -0.0,
        0.0,
        1.5,
        -2.5,
        f64::NAN,
        -f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::MAX,
        f64::from_bits(1),
    ]);
    pool.sort_by(f64::total_cmp);
    pool.dedup_by_key(|v| v.to_bits());
    pool
}

/// The rows of one typed base predicate for one seed: the program's facts when
/// it states any; for [`DENSE_SEED`] one row per float of the pool, so every
/// literal is met from both sides; for [`DENSE_SMALL_SEED`] the first four of
/// them; otherwise 1..=12 random rows. A single is the pool's float rounded.
fn rows_typed(
    name: &str,
    types: &[ScalarType],
    facts: &Option<Vec<Vec<ConstValue>>>,
    seed: u64,
    (pool, floats): (&[u32], &[f64]),
) -> Vec<Vec<ConstValue>> {
    if let Some(facts) = facts {
        return facts.clone();
    }
    let mut s = (seed ^ fnv1a64(name)).max(1);
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s as usize
    };
    let dense = seed == DENSE_SEED || seed == DENSE_SMALL_SEED;
    let rows = match seed {
        DENSE_SEED => floats.len(),
        DENSE_SMALL_SEED => floats.len().min(4),
        _ => 1 + next() % 12,
    };
    let row = |i: usize| {
        let cells = types.iter().enumerate().map(|(c, t)| {
            // Dense: the columns run through the pool at different offsets.
            let at = if dense { i + 7 * c } else { next() };
            let (id, float) = (pool[at % pool.len()], floats[at % floats.len()]);
            match t {
                ScalarType::U64 => ConstValue::U64(u64::from(id)),
                ScalarType::F32 => ConstValue::F32(float as f32),
                ScalarType::F64 => ConstValue::F64(float),
                _ => ConstValue::U32(id),
            }
        });
        cells.collect()
    };
    (0..rows).map(row).collect()
}

fn facts_by_predicate(program: &Program) -> BTreeMap<&str, Vec<&Atom>> {
    let mut facts: BTreeMap<&str, Vec<&Atom>> = BTreeMap::new();
    for fact in program.facts() {
        facts
            .entry(fact.head.predicate.as_str())
            .or_default()
            .push(&fact.head);
    }
    facts
}

/// Ground integer rows of `atoms`, or `None` if any term is not an integer.
fn integer_rows(atoms: &[&Atom]) -> Option<Vec<Vec<i128>>> {
    atoms
        .iter()
        .map(|a| {
            a.terms
                .iter()
                .map(|t| match t {
                    Term::Integer(n) => Some(*n),
                    _ => None,
                })
                .collect()
        })
        .collect()
}

/// The generated rule of query `index`, as XLOG's compiler builds it
/// (`xlog-logic/src/compile.rs`): head `__xlog_query_{index}` over the query
/// atom's distinct variables in order of first appearance, or the single
/// constant `1` when it has none; body the query atom.
fn query_rule(index: usize, atom: &Atom) -> Rule {
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    let mut terms: Vec<Term> = Vec::new();
    for t in &atom.terms {
        for name in t.variables() {
            if seen.insert(name) {
                terms.push(Term::Variable(name.to_string()));
            }
        }
    }
    if terms.is_empty() {
        terms.push(Term::Integer(1));
    }
    Rule {
        head: Atom {
            predicate: format!("__xlog_query_{index}"),
            terms,
        },
        body: vec![BodyLiteral::Positive(atom.clone())],
    }
}

fn oracle_program(program: &Program) -> OracleProgram {
    let mut by_head: BTreeMap<String, Vec<Rule>> = BTreeMap::new();
    for r in program.proper_rules() {
        by_head
            .entry(r.head.predicate.clone())
            .or_default()
            .push(r.clone());
    }
    for (i, q) in program.queries.iter().enumerate() {
        let r = query_rule(i, &q.atom);
        by_head.entry(r.head.predicate.clone()).or_default().push(r);
    }
    let derived_facts = facts_by_predicate(program)
        .into_iter()
        .filter(|(p, _)| by_head.contains_key(*p))
        .map(|(p, atoms)| {
            let rows = integer_rows(&atoms)
                .ok_or_else(|| format!("facts of derived predicate {p} are not integer rows"));
            (p.to_string(), rows)
        })
        .collect();
    OracleProgram {
        by_head,
        derived_facts,
    }
}

/// The first predicate a rule reads (positively or under negation) that is
/// unavailable to an oracle, with its reason.
fn blocked_by<'a>(
    rules: impl IntoIterator<Item = &'a Rule>,
    unavailable: &BTreeMap<String, String>,
) -> Option<String> {
    rules
        .into_iter()
        .flat_map(|r| r.body.iter().filter_map(BodyLiteral::atom))
        .find_map(|a| unavailable.get(&a.predicate).cloned())
}

/// Values 0..16 plus every integer constant the program mentions that fits
/// `u32`, sorted and deduplicated.
fn value_pool(program: &Program) -> Vec<u32> {
    let mut pool: BTreeSet<u32> = (0..16).collect();
    let mut add = |t: &Term| {
        if let Term::Integer(n) = t {
            if let Ok(v) = u32::try_from(*n) {
                pool.insert(v);
            }
        }
    };
    for rule in &program.rules {
        rule.head.terms.iter().for_each(&mut add);
        for lit in &rule.body {
            match lit {
                BodyLiteral::Comparison(c) => {
                    add(&c.left);
                    add(&c.right);
                }
                other => {
                    if let Some(a) = other.atom() {
                        a.terms.iter().for_each(&mut add);
                    }
                }
            }
        }
    }
    pool.into_iter().collect()
}

fn fnv1a64(s: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in s.bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// The rows of one base predicate for one seed: the program's own facts when
/// it states any, otherwise 1..=12 random rows over `pool` (values 0..16 plus
/// every integer constant of the program in `u32` range, so a constant
/// selection can hit) from a xorshift64 seeded with `seed ^ fnv1a64(name)`.
/// Sorted, deduplicated.
fn rows_for(
    name: &str,
    facts: &Option<Vec<(u32, u32)>>,
    seed: u64,
    pool: &[u32],
) -> Vec<(u32, u32)> {
    let mut rows: Vec<(u32, u32)> = match facts {
        Some(f) => f.clone(),
        None if seed == DENSE_SEED => (0..6).flat_map(|a| (0..6).map(move |b| (a, b))).collect(),
        None if seed == DENSE_SMALL_SEED => {
            (0..4).flat_map(|a| (0..4).map(move |b| (a, b))).collect()
        }
        None => {
            let mut s = seed ^ fnv1a64(name);
            if s == 0 {
                s = 0x9E37_79B9_7F4A_7C15;
            }
            let mut next = move || {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                s
            };
            let len = 1 + (next() % 12) as usize;
            let mut rows = Vec::with_capacity(len);
            for _ in 0..len {
                let a = pool[(next() % pool.len() as u64) as usize];
                let b = pool[(next() % pool.len() as u64) as usize];
                rows.push((a, b));
            }
            rows
        }
    };
    rows.sort_unstable();
    rows.dedup();
    rows
}

/// The values of one one-column base predicate for one seed, drawn as
/// [`rows_for`] draws pairs: the program's facts when it states any, `0..6`
/// for [`DENSE_SEED`], `0..4` for [`DENSE_SMALL_SEED`], otherwise 1..=12
/// values from `pool`. Sorted, deduplicated.
fn rows_unary(name: &str, facts: &Option<Vec<u32>>, seed: u64, pool: &[u32]) -> Vec<u32> {
    let mut rows: Vec<u32> = match facts {
        Some(f) => f.clone(),
        None if seed == DENSE_SEED => (0..6).collect(),
        None if seed == DENSE_SMALL_SEED => (0..4).collect(),
        None => {
            let mut s = seed ^ fnv1a64(name);
            if s == 0 {
                s = 0x9E37_79B9_7F4A_7C15;
            }
            let mut next = move || {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                s
            };
            let len = 1 + (next() % 12) as usize;
            (0..len)
                .map(|_| pool[(next() % pool.len() as u64) as usize])
                .collect()
        }
    };
    rows.sort_unstable();
    rows.dedup();
    rows
}

/// A row as ids, when every value is one.
fn ids_of(row: &[i128]) -> Option<Vec<u32>> {
    row.iter().map(|&v| u32::try_from(v).ok()).collect()
}

/// The most rows a dense seed gives a wide relation: as many as the cube joins
/// in one tile. All `n^k` of them grow past memory with the width `k`.
const DENSE_ROWS: u32 = 256;

/// The rows of one wide base predicate for one seed, drawn as [`rows_for`]
/// draws pairs: the program's facts when it states any, every row over `0..3`
/// for [`DENSE_SEED`] and over `0..2` for [`DENSE_SMALL_SEED`] (the first
/// [`DENSE_ROWS`] of them when a relation is wide), otherwise
/// 1..=12 rows from `pool`. Sorted, deduplicated.
fn rows_wide(
    name: &str,
    k: usize,
    facts: &Option<Vec<Vec<u32>>>,
    seed: u64,
    pool: &[u32],
) -> Vec<Vec<u32>> {
    // The rows over `0..n` in counting order, column 0 fastest.
    let every = |n: u32| {
        let all = u32::try_from(k).ok().and_then(|k| n.checked_pow(k));
        (0..all.map_or(DENSE_ROWS, |a| a.min(DENSE_ROWS)))
            .map(|i| {
                let mut rest = i;
                (0..k)
                    .map(|_| {
                        let digit = rest % n;
                        rest /= n;
                        digit
                    })
                    .collect()
            })
            .collect()
    };
    let mut rows: Vec<Vec<u32>> = match facts {
        Some(f) => f.clone(),
        None if seed == DENSE_SEED => every(3),
        None if seed == DENSE_SMALL_SEED => every(2),
        None => {
            let mut s = (seed ^ fnv1a64(name)).max(1);
            let mut next = move || {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                s
            };
            let len = 1 + (next() % 12) as usize;
            (0..len)
                .map(|_| {
                    (0..k)
                        .map(|_| pool[(next() % pool.len() as u64) as usize])
                        .collect()
                })
                .collect()
        }
    };
    rows.sort_unstable();
    rows.dedup();
    rows
}

/// The truth of one zero-column base predicate for one seed: what the program
/// states, true for [`DENSE_SEED`], false for [`DENSE_SMALL_SEED`] (so both
/// truths are always tried), otherwise one bit of the seeded name.
fn truth_for(name: &str, stated: Option<bool>, seed: u64) -> bool {
    match stated {
        Some(holds) => holds,
        None if seed == DENSE_SEED => true,
        None if seed == DENSE_SMALL_SEED => false,
        None => (seed ^ fnv1a64(name)).count_ones() % 2 == 1,
    }
}

/// One seed's rows. `store` is the reference evaluator's (binary bases
/// only, schema `[U32, U32]`); `naive` holds every base relation the naive
/// oracle can read, binary or not, plus the stated facts of derived
/// predicates; `supplied` is what the cube gets: the binary bases and the
/// binary `u32` facts of derived predicates, as a host would put them;
/// `sets` is the same for one-column `u32` relations (`put_set`), `truths`
/// for zero-column ones (`put_truth`), `wide` for those of more than two
/// columns (`put_rows`), `typed` for those with a float column (`put_values`).
struct Seeded {
    store: RefRelationStore,
    naive: BTreeMap<String, naive::Relation>,
    supplied: Supplied,
    sets: SuppliedSets,
    truths: SuppliedTruths,
    wide: SuppliedWide,
    typed: SuppliedTyped,
}

fn seed_relations(
    base: &[BaseSpec],
    op: &OracleProgram,
    seed: u64,
    pools @ (pool, _): (&[u32], &[f64]),
) -> Seeded {
    let mut store = RefRelationStore::new();
    let mut naive: BTreeMap<String, naive::Relation> = BTreeMap::new();
    let mut supplied = Vec::with_capacity(base.len());
    let mut sets: SuppliedSets = Vec::new();
    let mut truths: SuppliedTruths = Vec::new();
    let mut wide: SuppliedWide = Vec::new();
    let mut typed: SuppliedTyped = Vec::new();
    for (name, rows) in base {
        match rows {
            BaseRows::Binary(facts) => {
                let rows = rows_for(name, facts, seed, pool);
                store.insert(
                    name.clone(),
                    RefRelation {
                        schema: vec![ScalarType::U32, ScalarType::U32],
                        rows: rows
                            .iter()
                            .map(|&(a, b)| vec![RefValue::U32(a), RefValue::U32(b)])
                            .collect(),
                    },
                );
                naive.insert(
                    name.clone(),
                    rows.iter()
                        .map(|&(a, b)| vec![i128::from(a), i128::from(b)])
                        .collect(),
                );
                supplied.push((name.clone(), rows));
            }
            BaseRows::Unary(facts) => {
                let rows = rows_unary(name, facts, seed, pool);
                naive.insert(
                    name.clone(),
                    rows.iter().map(|&x| vec![i128::from(x)]).collect(),
                );
                sets.push((name.clone(), rows));
            }
            BaseRows::Nullary(stated) => {
                let holds = truth_for(name, *stated, seed);
                naive.insert(name.clone(), holds.then(Vec::new).into_iter().collect());
                truths.push((name.clone(), holds));
            }
            BaseRows::Wide(k, facts) => {
                let rows = rows_wide(name, *k, facts, seed, pool);
                naive.insert(
                    name.clone(),
                    rows.iter()
                        .map(|r| r.iter().map(|&x| i128::from(x)).collect())
                        .collect(),
                );
                wide.push((name.clone(), *k, rows));
            }
            BaseRows::Typed(types, facts) => {
                let rows = rows_typed(name, types, facts, seed, pools);
                let read = numbers(&rows).unwrap_or_default();
                naive.insert(name.clone(), read.into_iter().collect());
                typed.push((name.clone(), types.clone(), rows));
            }
            BaseRows::Other(Ok(rows)) => {
                naive.insert(name.clone(), rows.iter().cloned().collect());
            }
            BaseRows::Other(Err(_)) => {}
        }
    }
    for (name, rows) in &op.derived_facts {
        let Ok(rows) = rows else { continue };
        naive.insert(name.clone(), rows.iter().cloned().collect());
        let pairs: Option<Vec<(u32, u32)>> = rows
            .iter()
            .map(|r| match r.as_slice() {
                [a, b] => Some((u32::try_from(*a).ok()?, u32::try_from(*b).ok()?)),
                _ => None,
            })
            .collect();
        if let Some(pairs) = pairs {
            supplied.push((name.clone(), pairs));
        }
        let singles: Option<Vec<u32>> = rows
            .iter()
            .map(|r| match r.as_slice() {
                [a] => u32::try_from(*a).ok(),
                _ => None,
            })
            .collect();
        if let Some(singles) = singles {
            sets.push((name.clone(), singles));
        }
        if !rows.is_empty() && rows.iter().all(Vec::is_empty) {
            truths.push((name.clone(), true));
        }
        let k = rows.first().map_or(0, Vec::len);
        if k > 2 {
            if let Some(rows) = rows.iter().map(|r| ids_of(r)).collect::<Option<Vec<_>>>() {
                wide.push((name.clone(), k, rows));
            }
        }
    }
    Seeded {
        store,
        naive,
        supplied,
        sets,
        truths,
        wide,
        typed,
    }
}

/// A fresh cube executor over the given base rows.
fn run_cube(
    plan: &ExecutionPlan,
    rel_ids: &[(String, RelId)],
    types: &Types,
    seeded: &Seeded,
) -> Result<(CubeExecutor, Report), String> {
    let mut ex = CubeExecutor::new();
    for (name, id) in rel_ids {
        ex.register_relation(*id, name);
    }
    for (name, types) in types {
        ex.declare(name, types);
    }
    for (name, types, rows) in &seeded.typed {
        let rows: Vec<&[ConstValue]> = rows.iter().map(Vec::as_slice).collect();
        ex.put_values(name, types, &rows)
            .map_err(|e| e.to_string())?;
    }
    for (name, rows) in &seeded.supplied {
        ex.put_relation(name, rows);
    }
    for (name, rows) in &seeded.sets {
        ex.put_set(name, rows);
    }
    for (name, holds) in &seeded.truths {
        ex.put_truth(name, *holds);
    }
    for (name, k, rows) in &seeded.wide {
        let rows: Vec<&[u32]> = rows.iter().map(Vec::as_slice).collect();
        ex.put_rows(name, *k, &rows);
    }
    let report = ex.execute_plan(plan).map_err(|e| format!("{e:?}"))?;
    Ok((ex, report))
}

/// The reference evaluator over the program's AST: walk the plan's SCCs in
/// stratum order, evaluate those whose predicates head oracle rules, and
/// merge each result into the store before the next SCC. A component is
/// unavailable when it reads an unavailable predicate (a non-binary base, a
/// derived predicate with facts, or a component that failed earlier); only
/// the components that depend on it are affected.
fn oracle_for_seed(
    op: &OracleProgram,
    base: &[BaseSpec],
    plan: &ExecutionPlan,
    mut store: RefRelationStore,
) -> BTreeMap<String, OracleRows> {
    let mut unavailable: BTreeMap<String, String> = base
        .iter()
        .filter(|(_, r)| !matches!(r, BaseRows::Binary(_)))
        .map(|(n, _)| {
            (
                n.clone(),
                format!("reads base relation {n}, which is not binary u32"),
            )
        })
        .collect();
    let mut out: BTreeMap<String, OracleRows> = BTreeMap::new();
    for i in scc_order(plan) {
        let Some(scc) = plan.sccs.get(i) else {
            continue;
        };
        let heads: Vec<&str> = scc
            .predicates
            .iter()
            .map(String::as_str)
            .filter(|p| op.by_head.contains_key(*p))
            .collect();
        if heads.is_empty() {
            continue;
        }
        let rules: BTreeMap<String, Vec<Rule>> = heads
            .iter()
            .map(|h| ((*h).to_string(), op.by_head[*h].clone()))
            .collect();
        let why = if let Some(p) = heads.iter().find(|p| op.derived_facts.contains_key(**p)) {
            Some(format!("derived predicate {p} also has ground facts"))
        } else {
            blocked_by(rules.values().flatten(), &unavailable)
        };
        let why = why.or_else(|| {
            let nvars = rules
                .values()
                .flatten()
                .map(variable_count)
                .max()
                .unwrap_or(0);
            let constants: usize = rules.values().flatten().map(integer_constants).sum();
            let values = domain_size(&store) + constants;
            let bound = (values.max(1) as f64).powi(i32::try_from(nvars).unwrap_or(i32::MAX));
            (bound > MAX_ASSIGNMENTS).then(|| {
                format!("exhaustive reference evaluator bound: {values} values ^ {nvars} variables")
            })
        });
        let result = match why {
            Some(why) => Err(why),
            None => evaluate_scc_fixpoint(
                &rules,
                &store,
                &AppearanceOrder,
                &FixpointConfig {
                    max_iterations: 256,
                },
            )
            .map_err(|e| format!("{e:?}")),
        };
        match result {
            Ok(derived) => {
                for (head, mut rel) in derived {
                    narrow_to_u32(&mut rel);
                    out.insert(head.clone(), rows_to_i128(&rel));
                    store.insert(head, rel);
                }
            }
            Err(why) => {
                mark_failed(&mut out, &heads, &why);
                for h in &heads {
                    unavailable.insert((*h).to_string(), why.clone());
                }
            }
        }
    }
    out
}

/// The stratum order of the plan's SCC indices: every SCC named by a
/// stratum, in stratum order, then any SCC no stratum names.
fn scc_order(plan: &ExecutionPlan) -> Vec<usize> {
    let mut order: Vec<usize> = Vec::new();
    for stratum in &plan.strata {
        for &i in &stratum.sccs {
            let i = i as usize;
            if !order.contains(&i) {
                order.push(i);
            }
        }
    }
    for i in 0..plan.sccs.len() {
        if !order.contains(&i) {
            order.push(i);
        }
    }
    order
}

/// The independent naive evaluator over the same seed rows, component by
/// component in the plan's stratum order. Only the ORDER comes from the
/// plan; every row is derived from the AST. A derived predicate starts from
/// the facts the program states for it. A component that reads an
/// unavailable predicate is unavailable; the others are judged.
fn naive_for_seed(
    op: &OracleProgram,
    base: &[BaseSpec],
    plan: &ExecutionPlan,
    types: &Types,
    mut store: BTreeMap<String, naive::Relation>,
) -> BTreeMap<String, OracleRows> {
    let mut unavailable: BTreeMap<String, String> = base
        .iter()
        .filter_map(|(n, r)| match r {
            BaseRows::Other(Err(why)) => Some((n.clone(), why.clone())),
            _ => None,
        })
        .chain(
            op.derived_facts
                .iter()
                .filter_map(|(n, r)| r.as_ref().err().map(|why| (n.clone(), why.clone()))),
        )
        .collect();
    let mut out: BTreeMap<String, OracleRows> = BTreeMap::new();
    for i in scc_order(plan) {
        let Some(scc) = plan.sccs.get(i) else {
            continue;
        };
        let heads: Vec<&str> = scc
            .predicates
            .iter()
            .map(String::as_str)
            .filter(|p| op.by_head.contains_key(*p))
            .collect();
        if heads.is_empty() {
            continue;
        }
        let rules: Vec<&Rule> = heads.iter().flat_map(|h| op.by_head[*h].iter()).collect();
        let blocked = heads
            .iter()
            .find_map(|h| unavailable.get(*h).cloned())
            .or_else(|| blocked_by(rules.iter().copied(), &unavailable));
        let result = match blocked {
            Some(why) => Err(why),
            None => naive::evaluate_component(&rules, &mut store, types),
        };
        match result {
            Ok(()) => {
                for h in &heads {
                    let rows = store.get(*h).cloned().unwrap_or_default();
                    out.insert((*h).to_string(), Ok(rows.into_iter().collect()));
                }
            }
            Err(why) => {
                mark_failed(&mut out, &heads, &why);
                for h in &heads {
                    unavailable.insert((*h).to_string(), why.clone());
                }
            }
        }
    }
    out
}

/// The Datafrog evaluator over the same seed rows, component by component in
/// the plan's stratum order: a structural copy of [`naive_for_seed`] that calls
/// [`datafrog_arm::evaluate_component`]. A component that reads an unavailable
/// predicate is not applicable, with a reason in the arm's own wording.
fn datafrog_for_seed(
    op: &OracleProgram,
    base: &[BaseSpec],
    plan: &ExecutionPlan,
    mut store: BTreeMap<String, naive::Relation>,
) -> BTreeMap<String, OracleRows> {
    let mut unavailable: BTreeMap<String, String> = base
        .iter()
        .filter_map(|(n, r)| match r {
            BaseRows::Other(Err(why)) => Some((n.clone(), why.clone())),
            _ => None,
        })
        .chain(
            op.derived_facts
                .iter()
                .filter_map(|(n, r)| r.as_ref().err().map(|why| (n.clone(), why.clone()))),
        )
        .collect();
    let mut out: BTreeMap<String, OracleRows> = BTreeMap::new();
    for i in scc_order(plan) {
        let Some(scc) = plan.sccs.get(i) else {
            continue;
        };
        let heads: Vec<&str> = scc
            .predicates
            .iter()
            .map(String::as_str)
            .filter(|p| op.by_head.contains_key(*p))
            .collect();
        if heads.is_empty() {
            continue;
        }
        let rules: Vec<&Rule> = heads.iter().flat_map(|h| op.by_head[*h].iter()).collect();
        let result = match datafrog_blocked(&heads, &rules, &unavailable) {
            Some(why) => Err(why),
            None => datafrog_arm::evaluate_component(&rules, &mut store),
        };
        match result {
            Ok(()) => {
                for h in &heads {
                    let rows = store.get(*h).cloned().unwrap_or_default();
                    out.insert((*h).to_string(), Ok(rows.into_iter().collect()));
                }
            }
            Err(why) => {
                mark_failed(&mut out, &heads, &why);
                for h in &heads {
                    unavailable.insert((*h).to_string(), why.clone());
                }
            }
        }
    }
    out
}

/// The first predicate a component's heads or rule bodies read that is
/// unavailable, worded as a Datafrog not-applicable reason. An upstream reason
/// that already is one is reused.
fn datafrog_blocked(
    heads: &[&str],
    rules: &[&Rule],
    unavailable: &BTreeMap<String, String>,
) -> Option<String> {
    let from_heads = heads.iter().find_map(|h| {
        unavailable
            .get(*h)
            .map(|why| ((*h).to_string(), why.clone()))
    });
    let hit = from_heads.or_else(|| {
        rules
            .iter()
            .flat_map(|r| r.body.iter().filter_map(BodyLiteral::atom))
            .find_map(|a| {
                unavailable
                    .get(&a.predicate)
                    .map(|why| (a.predicate.clone(), why.clone()))
            })
    });
    hit.map(|(pred, why)| {
        if why.starts_with(datafrog_arm::NOT_APPLICABLE) {
            why
        } else {
            format!(
                "{}reads {pred}, which is unavailable: {why}",
                datafrog_arm::NOT_APPLICABLE
            )
        }
    })
}

/// The census label and reason of one Datafrog verdict.
fn datafrog_label(v: &Verdict) -> (&'static str, String) {
    match v {
        Verdict::Agree => ("agree", String::new()),
        Verdict::Disagree(detail) => ("disagree", detail.clone()),
        Verdict::Unavailable(why) => ("not-applicable", why.clone()),
    }
}

fn mark_failed(out: &mut BTreeMap<String, OracleRows>, heads: &[&str], why: &str) {
    for h in heads {
        out.insert((*h).to_string(), Err(why.to_string()));
    }
}

fn variable_count(rule: &Rule) -> usize {
    rule.body_variables()
        .into_iter()
        .collect::<BTreeSet<&str>>()
        .len()
}

fn integer_constants(rule: &Rule) -> usize {
    let is_int = |t: &Term| usize::from(matches!(t, Term::Integer(_)));
    let mut n: usize = rule.head.terms.iter().map(is_int).sum();
    for lit in &rule.body {
        match lit {
            BodyLiteral::Comparison(c) => n += is_int(&c.left) + is_int(&c.right),
            other => {
                if let Some(a) = other.atom() {
                    n += a.terms.iter().map(is_int).sum::<usize>();
                }
            }
        }
    }
    n
}

fn domain_size(store: &RefRelationStore) -> usize {
    let mut seen: BTreeSet<&RefValue> = BTreeSet::new();
    for rel in store.values() {
        for row in &rel.rows {
            for v in row {
                seen.insert(v);
            }
        }
    }
    seen.len()
}

fn int_of(v: &RefValue) -> Option<i128> {
    match v {
        RefValue::U32(n) => Some(i128::from(*n)),
        RefValue::U64(n) => Some(i128::from(*n)),
        RefValue::I32(n) => Some(i128::from(*n)),
        RefValue::I64(n) => Some(i128::from(*n)),
        RefValue::Bool(_) | RefValue::Symbol(_) => None,
    }
}

/// The cube holds `u32` only. The reference evaluator emits a head integer
/// constant as `I64`, and equality across variants is false in its matcher
/// (`U32(1) != I64(1)`), so a derived column whose every value is an integer
/// in `u32` range is narrowed to `U32` before a later SCC reads it.
fn narrow_to_u32(rel: &mut RefRelation) {
    let max = i128::from(u32::MAX);
    for col in 0..rel.schema.len() {
        let fits = rel.rows.iter().all(|row| {
            row.get(col)
                .and_then(int_of)
                .is_some_and(|v| (0..=max).contains(&v))
        });
        if !fits {
            continue;
        }
        for row in rel.rows.iter_mut() {
            if let Some(v) = row.get(col).and_then(int_of) {
                row[col] = RefValue::U32(v as u32);
            }
        }
        rel.schema[col] = ScalarType::U32;
    }
    rel.rows.sort();
    rel.rows.dedup();
}

fn rows_to_i128(rel: &RefRelation) -> OracleRows {
    let mut out: Vec<Vec<i128>> = Vec::with_capacity(rel.rows.len());
    for row in &rel.rows {
        let mut cells: Vec<i128> = Vec::with_capacity(row.len());
        for v in row {
            match int_of(v) {
                Some(n) => cells.push(n),
                None => return Err("non-integer cell".to_string()),
            }
        }
        out.push(cells);
    }
    Ok(out)
}

/// What the two cube-independent evaluators answer over rows the caller
/// supplies (D-XLOG-KNOWLEDGE-G1c): no seed, no cube. `rows` holds the base
/// relations by name, any arity, as integer rows; facts the program states for
/// a derived predicate are added as [`reconcile`] adds them. Per head: the
/// naive oracle's rows and Datafrog's rows, each sorted, or why the evaluator
/// could not answer. A program that does not parse or compile is `Err`.
pub fn witness(
    src: &str,
    rows: &BTreeMap<String, Vec<Vec<i128>>>,
) -> Result<BTreeMap<String, (OracleRows, OracleRows)>, String> {
    let mut c = Compiler::new();
    let plan = c
        .compile(src)
        .map_err(|e| format!("compile failed: {}", first_line(&e.to_string())))?;
    let program = parse_program(src)
        .map_err(|e| format!("ast parse failed: {}", first_line(&e.to_string())))?;
    let base = base_relations(&program);
    let op = oracle_program(&program);
    let mut store: BTreeMap<String, naive::Relation> = BTreeMap::new();
    for (name, r) in rows {
        store.insert(name.clone(), r.iter().cloned().collect());
    }
    for (name, facts) in &op.derived_facts {
        if let Ok(facts) = facts {
            store
                .entry(name.clone())
                .or_default()
                .extend(facts.iter().cloned());
        }
    }
    let naive_rows = naive_for_seed(&op, &base, &plan, &inferred_types(&c), store.clone());
    let mut dfrog_rows = datafrog_for_seed(&op, &base, &plan, store);
    Ok(naive_rows
        .into_iter()
        .map(|(head, n)| {
            let d = dfrog_rows
                .remove(&head)
                .unwrap_or_else(|| Err(format!("no datafrog answer for head {head}")));
            (head, (n, d))
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    const POOL: [u32; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

    #[test]
    fn a_disagreement_names_the_first_three_rows_of_each_side() {
        let oracle: Vec<Vec<i128>> = (0..5).map(|i| vec![i, 9]).collect();
        let detail = match verdict_of(7, &[vec![1, 2]], &oracle) {
            Verdict::Disagree(d) => d,
            other => panic!("expected Disagree, got {other:?}"),
        };
        assert!(detail.starts_with("seed=7 "), "{detail}");
        assert!(detail.contains("cube_only=[[1, 2]]"), "{detail}");
        assert!(detail.contains("[2, 9]"), "{detail}");
        assert!(
            !detail.contains("[3, 9]"),
            "only three rows are named: {detail}"
        );
        assert_eq!(verdict_of(7, &[vec![1, 2]], &[vec![1, 2]]), Verdict::Agree);
    }

    #[test]
    fn a_verdict_of_disagreement_outranks_the_rest() {
        let agree = Verdict::Agree;
        let none = Verdict::Unavailable("x".into());
        let bad = Verdict::Disagree("y".into());
        assert!(agree.rank() < none.rank() && none.rank() < bad.rank());
    }

    #[test]
    fn narrowing_turns_i64_head_constants_into_u32_and_leaves_the_rest() {
        let mut rel = RefRelation {
            schema: vec![ScalarType::U32, ScalarType::I64],
            rows: vec![
                vec![RefValue::U32(1), RefValue::I64(1)],
                vec![RefValue::U32(2), RefValue::I64(-1)],
            ],
        };
        narrow_to_u32(&mut rel);
        assert_eq!(rel.schema, vec![ScalarType::U32, ScalarType::I64]);
        assert_eq!(
            rel.rows[0][1],
            RefValue::I64(1),
            "a negative keeps the column wide"
        );
        let mut rel = RefRelation {
            schema: vec![ScalarType::U32, ScalarType::I64],
            rows: vec![vec![RefValue::U32(1), RefValue::I64(1)]],
        };
        narrow_to_u32(&mut rel);
        assert_eq!(rel.schema, vec![ScalarType::U32, ScalarType::U32]);
        assert_eq!(rel.rows[0][1], RefValue::U32(1));
    }

    #[test]
    fn generated_rows_are_small_deterministic_and_seed_dependent() {
        let mut distinct = BTreeSet::new();
        for seed in DEFAULT_SEEDS
            .into_iter()
            .filter(|&s| s != DENSE_SEED && s != DENSE_SMALL_SEED)
        {
            let rows = rows_for("r", &None, seed, &POOL);
            assert!(!rows.is_empty() && rows.len() <= 12, "{rows:?}");
            assert!(rows.iter().all(|&(a, b)| a < 16 && b < 16), "{rows:?}");
            assert_eq!(rows, rows_for("r", &None, seed, &POOL));
            distinct.insert(rows);
        }
        assert!(distinct.len() > 1, "every seed drew the same rows");
        assert_eq!(rows_for("r", &None, DENSE_SEED, &POOL).len(), 36);
        assert_eq!(rows_for("r", &None, DENSE_SMALL_SEED, &POOL).len(), 16);
        assert_ne!(
            rows_for("r", &None, 5, &POOL),
            rows_for("s", &None, 5, &POOL)
        );
        let stated = Some(vec![(3, 4), (1, 2), (3, 4)]);
        assert_eq!(rows_for("r", &stated, 5, &POOL), vec![(1, 2), (3, 4)]);
    }

    #[test]
    fn base_relations_classify_what_is_not_binary_u32() {
        let ternary = parse_program("q(X,Z) :- t(X,Y,Z), r(Z,W).").unwrap();
        let base = base_relations(&ternary);
        assert!(
            matches!(&base[..], [(r, BaseRows::Binary(None)), (t, BaseRows::Wide(3, None))]
                if r == "r" && t == "t"),
            "{base:?}"
        );
        let words = parse_program("q(X,Z) :- r(X,Y), s(Y,Z). r(\"a\", 1).").unwrap();
        let base = base_relations(&words);
        assert!(
            matches!(&base[0], (r, BaseRows::Other(Err(why))) if r == "r" && why.starts_with("base relation r ")),
            "{base:?}"
        );
        let ok = parse_program("q(X,Z) :- r(X,Y), s(Y,Z). r(1, 2). r(2, 3).").unwrap();
        let base = base_relations(&ok);
        assert!(
            matches!(&base[..], [(r, BaseRows::Binary(Some(rows))), (s, BaseRows::Binary(None))]
                if r == "r" && s == "s" && rows == &vec![(1, 2), (2, 3)]),
            "{base:?}"
        );
        let n_ary = parse_program("q(X) :- t(X,1,2). t(5, 1, 2).").unwrap();
        let base = base_relations(&n_ary);
        assert!(
            matches!(&base[..], [(t, BaseRows::Wide(3, Some(rows)))] if t == "t" && rows == &vec![vec![5, 1, 2]]),
            "{base:?}"
        );
        // Silence: a value that is no id, and one name used at two widths.
        for src in [
            "q(X) :- t(X,1,2). t(-5, 1, 2).",
            "q(X) :- t(X,1,2), t(X,1,2,3).",
        ] {
            let base = base_relations(&parse_program(src).unwrap());
            assert!(
                matches!(&base[..], [(t, BaseRows::Other(Ok(_)))] if t == "t"),
                "{base:?}"
            );
        }
    }

    /// A dense seed gives every row of a narrow relation, and a bounded number
    /// of distinct rows however wide the relation is.
    #[test]
    fn dense_wide_rows_are_complete_or_bounded() {
        let dense = |k| rows_wide("t", k, &None, DENSE_SEED, &POOL);
        assert_eq!(dense(3).len(), 27);
        assert!(dense(3).contains(&vec![2, 1, 0]));
        assert_eq!(dense(5).len(), 243);
        for k in [6, 21, 200] {
            let rows = dense(k);
            assert_eq!(rows.len(), 256, "width {k}");
            assert!(rows.iter().all(|r| r.len() == k), "width {k}");
        }
        assert_eq!(rows_wide("t", 3, &None, DENSE_SMALL_SEED, &POOL).len(), 8);
    }

    /// A zero-column base is a truth, and an unstated one takes both truths
    /// over the seeds: a census that only ever tried one would not see a
    /// negation read the wrong way round.
    #[test]
    fn an_unstated_truth_takes_both_values_over_the_seeds() {
        let p = parse_program("dry() :- not rain(). wet() :- cloud(). cloud().").unwrap();
        let base = base_relations(&p);
        assert!(
            matches!(&base[..], [(c, BaseRows::Nullary(Some(true))), (r, BaseRows::Nullary(None))]
                if c == "cloud" && r == "rain"),
            "{base:?}"
        );
        for name in ["rain", "a", "b", "on"] {
            let truths: BTreeSet<bool> = DEFAULT_SEEDS
                .iter()
                .map(|&seed| truth_for(name, None, seed))
                .collect();
            assert_eq!(truths.len(), 2, "{name}");
        }
    }

    #[test]
    fn base_relations_classify_one_column_u32_as_unary() {
        let sets = parse_program("q(X) :- a(X), b(X). a(3). a(7).").unwrap();
        let base = base_relations(&sets);
        assert!(
            matches!(&base[..], [(a, BaseRows::Unary(Some(rows))), (b, BaseRows::Unary(None))]
                if a == "a" && b == "b" && rows == &vec![3, 7]),
            "{base:?}"
        );
        // Silence: a negative constant does not fit u32, a mixed-arity use is not unary.
        let neg = parse_program("q(X) :- a(X). a(-1).").unwrap();
        assert!(
            matches!(&base_relations(&neg)[..], [(_, BaseRows::Other(Ok(_)))]),
            "{:?}",
            base_relations(&neg)
        );
        let mixed = parse_program("q(X) :- a(X), a(X, X).").unwrap();
        assert!(
            matches!(&base_relations(&mixed)[..], [(_, BaseRows::Other(Ok(_)))]),
            "{:?}",
            base_relations(&mixed)
        );
    }

    #[test]
    fn generated_unary_rows_are_deterministic_and_dense_on_the_dense_seeds() {
        assert_eq!(
            rows_unary("a", &None, DENSE_SEED, &POOL),
            (0..6).collect::<Vec<_>>()
        );
        assert_eq!(
            rows_unary("a", &None, DENSE_SMALL_SEED, &POOL),
            (0..4).collect::<Vec<_>>()
        );
        let r = rows_unary("a", &None, 5, &POOL);
        assert!(!r.is_empty() && r.len() <= 12, "{r:?}");
        assert_eq!(r, rows_unary("a", &None, 5, &POOL));
        assert_ne!(
            r,
            rows_unary("b", &None, 5, &POOL),
            "names draw different values"
        );
        assert_eq!(rows_unary("a", &Some(vec![9, 2, 9]), 5, &POOL), vec![2, 9]);
    }

    #[test]
    fn a_query_rule_is_built_as_the_compiler_builds_it() {
        let p = parse_program("p(1, 2). ?- p(X, X). ?- p(1, 2).").unwrap();
        let r0 = query_rule(0, &p.queries[0].atom);
        assert_eq!(r0.head.predicate, "__xlog_query_0");
        assert_eq!(r0.head.terms, vec![Term::Variable("X".to_string())]);
        let r1 = query_rule(1, &p.queries[1].atom);
        assert_eq!(r1.head.terms, vec![Term::Integer(1)]);
        assert_eq!(r1.body.len(), 1);
    }

    /// Anti-vacuity: the probe agreeing with the oracle means little if the
    /// generated base rows never make the join produce anything.
    #[test]
    fn generated_rows_make_the_chain_join_produce_rows() {
        let mut c = Compiler::new();
        let plan = c.compile("q(X,Z) :- r(X,Y), s(Y,Z).").expect("compile");
        let rel_ids: Vec<(String, RelId)> =
            c.rel_ids().iter().map(|(n, i)| (n.clone(), *i)).collect();
        let base = vec![
            ("r".to_string(), BaseRows::Binary(None)),
            ("s".to_string(), BaseRows::Binary(None)),
        ];
        let op = oracle_program(&parse_program("q(X,Z) :- r(X,Y), s(Y,Z).").unwrap());
        let nonempty = DEFAULT_SEEDS
            .iter()
            .filter(|&&seed| {
                let seeded = seed_relations(&base, &op, seed, (&POOL, &[]));
                let (ex, report) = run_cube(&plan, &rel_ids, &[], &seeded).expect("plan");
                assert!(report.refused.is_empty(), "{report:?}");
                !ex.relation("q").unwrap_or_default().is_empty()
            })
            .count();
        assert!(nonempty > 0, "no seed produced a row of q");
    }

    /// Rules over floats run on the cube and equal the naive evaluator on
    /// every seed, with answers to compare.
    #[test]
    fn rules_over_floats_are_judged() {
        for t in ["f64", "f32"] {
            let src = format!(
                "pred r(u32, {t}). pred s({t}).
                 hot(I) :- r(I, V), V > 24.5.
                 mid(I, V) :- r(I, V), V >= -0.0, V < 100.0.
                 same(I) :- r(I, V), s(V).
                 climb(V, W) :- r(I, V), r(I, W), V < W.
                 exact(I) :- r(I, 24.5)."
            );
            let record = reconcile(&src, &DEFAULT_SEEDS);
            assert_eq!(record.rules.len(), 5, "{record:?}");
            for r in &record.rules {
                assert_eq!(r.rung, Rung::OracleAgrees, "{t} {r:?}");
                assert_eq!(r.oracle, "naive");
            }
        }
    }

    /// A literal takes the type of its column. In a program of singles that is
    /// the nearest single, which the dense seed puts among the rows; beside a
    /// double the program is not judged.
    #[test]
    fn a_literal_no_single_is() {
        let src = "pred r(u32, f32). hot(I) :- r(I, V), V = 0.1.";
        let record = reconcile(src, &DEFAULT_SEEDS);
        assert_eq!(record.rules[0].rung, Rung::OracleAgrees, "{record:?}");
        assert!(record.rules[0].nonempty_seeds > 0);
        // Nor is 2^24 + 1: beside a single it is 2^24.
        let src = "pred r(u32, f32). r(1, 16777216.0). q(I) :- r(I, V), V = 16777217.";
        let q = &reconcile(src, &DEFAULT_SEEDS).rules[0];
        assert_eq!(q.rung, Rung::OracleAgrees, "{q:?}");
        assert_eq!(q.nonempty_seeds, DEFAULT_SEEDS.len());
        let src = "pred r(u32, f32). pred d(f64). hot(I) :- r(I, V), V > 0.1. c(X) :- d(X).";
        let record = reconcile(src, &DEFAULT_SEEDS);
        let hot = record.rules.iter().find(|r| r.head == "hot").unwrap();
        assert_ne!(hot.rung, Rung::OracleAgrees);
        assert!(hot.reason.contains("no f32"), "{hot:?}");
    }

    /// A signed column holds its values in the cube as something other than the
    /// numbers they are.
    #[test]
    fn rules_that_compute_signed_values_are_judged() {
        for (t, z) in [
            ("i64", "cast(X, i64)"),
            ("i64", "cast(X, i64) - 3"),
            ("i32", "cast(X, i32) - cast(Y, i32)"),
        ] {
            let src = format!("pred r(u32, u32). pred q({t}). q(Z) :- r(X, Y), Z is {z}.");
            let record = reconcile(&src, &DEFAULT_SEEDS);
            assert_eq!(record.rules[0].rung, Rung::OracleAgrees, "{t} {record:?}");
            assert!(record.rules[0].nonempty_seeds > 0);
        }
    }

    #[test]
    fn stated_float_facts_are_the_rows() {
        let src = "r(1, 2.5). r(2, 7.5). hot(I) :- r(I, V), V > 5.0.";
        let record = reconcile(src, &DEFAULT_SEEDS);
        assert_eq!(record.rules[0].rung, Rung::OracleAgrees, "{record:?}");
        assert_eq!(record.rules[0].nonempty_seeds, DEFAULT_SEEDS.len());
    }
}
