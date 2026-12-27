//! An independent naive bottom-up Datalog evaluator over the parsed AST.
//!
//! It shares nothing with the lowering under test (no RIR, no plan nodes, no
//! cube) and nothing with XLOG's reference evaluator. It exists because that
//! evaluator refuses rules with fewer than two positive atoms, which left most
//! of the census without an oracle.
//!
//! Semantics, stated so a reader can check them: set semantics (Datalog); a
//! rule fires for every assignment of its variables that matches all positive
//! atoms, satisfies every comparison, and finds no row for any negated atom;
//! each component is iterated to its least fixpoint. Components are evaluated
//! in the order the caller gives (the compiler's stratum order). Negation of a
//! predicate of the component being evaluated is refused, not approximated.
//!
//! Supported terms: named variables, `_`, non-negative or negative integers,
//! and floats. A float is the number [`float`] gives it, apart from every
//! integer, so equality and order of the numbers are those of the values.
//! Supported literals: positive atoms, negated atoms, comparisons between
//! variables, integers and floats, and `is` with `+ - * / %`, `min`, `max` and
//! integer casts. A computed value has the type of its operands: integers wrap
//! at its width, division by zero is the type's largest value and a remainder
//! by zero is zero, as XLOG documents; the arithmetic here is this file's own.
//! A head may hold `count`, `sum`, `min` and `max`, each over all bindings of
//! a group. `logsumexp` is refused: its last bits depend on how it is added.
//! Anything else is refused with its name, so a rule
//! the evaluator cannot judge stays unverified rather than looking judged.

use std::collections::{BTreeMap, BTreeSet};

use xlog_core::ScalarType;
use xlog_logic::ast::{AggOp, ArithExpr, CompOp};
use xlog_logic::{BodyLiteral, Rule, Term};

/// A relation: a set of integer rows.
pub type Relation = BTreeSet<Vec<i128>>;

/// Rows above this in any relation abort the component. A policy pin.
const MAX_ROWS: usize = 200_000;
/// Fixpoint rounds above this abort the component. A policy pin.
const MAX_ROUNDS: usize = 10_000;
/// Partial bindings above this in one rule firing abort the component. A
/// policy pin that keeps a census over dense seeds bounded.
pub(crate) const MAX_BINDINGS: usize = 2_000_000;

/// Added to the number of every float.
const FLOATS: i128 = 1 << 100;

/// The number of a float: its place in the IEEE 754 total order, in which
/// `-0.0` is below `0.0`, a negative NaN below everything and a positive one
/// above. A single value and its widening have the same number.
pub fn float(v: f64) -> i128 {
    let bits = i128::from(v.to_bits() & !(1 << 63));
    // `-0.0` is the first below zero, so the negative side starts one lower.
    FLOATS
        + if v.is_sign_negative() {
            -1 - bits
        } else {
            bits
        }
}

/// Two numbers of one kind: an integer beside a float is that float.
fn alike(l: i128, r: i128) -> (i128, i128) {
    let is_float = |v: i128| v > FLOATS / 2;
    match (is_float(l), is_float(r)) {
        (true, false) => (l, float(r as f64)),
        (false, true) => (float(l as f64), r),
        _ => (l, r),
    }
}

/// Why a rule cannot be evaluated here.
fn term_refusal(t: &Term) -> Option<String> {
    match t {
        Term::Variable(_) | Term::Anonymous | Term::Integer(_) | Term::Float(_) => None,
        other => Some(format!(
            "naive oracle: unsupported term {}",
            term_kind(other)
        )),
    }
}

fn term_kind(t: &Term) -> &'static str {
    match t {
        Term::Variable(_) => "variable",
        Term::Anonymous => "anonymous",
        Term::Integer(_) => "integer",
        Term::Float(_) => "float",
        Term::String(_) => "string",
        Term::Symbol(_) => "symbol",
        Term::List(_) => "list",
        Term::Cons { .. } => "cons",
        Term::Compound { .. } => "compound",
        Term::PredRef(_) => "predicate reference",
        Term::Aggregate(_) => "aggregate",
    }
}

/// Check one rule is inside the supported fragment and safe: every head
/// variable and every variable of a negated atom or comparison is bound by a
/// positive atom.
pub fn check_rule(rule: &Rule) -> Result<(), String> {
    for t in &rule.head.terms {
        if matches!(t, Term::Anonymous) {
            return Err("naive oracle: `_` in a head".to_string());
        }
        if let Term::Aggregate(a) = t {
            if a.op == AggOp::LogSumExp {
                return Err("naive oracle: unsupported aggregate logsumexp".to_string());
            }
            continue;
        }
        if let Some(why) = term_refusal(t) {
            return Err(why);
        }
    }
    let mut bound: BTreeSet<&str> = BTreeSet::new();
    for lit in &rule.body {
        match lit {
            BodyLiteral::Positive(a) => {
                for t in &a.terms {
                    if let Some(why) = term_refusal(t) {
                        return Err(why);
                    }
                    if let Term::Variable(v) = t {
                        bound.insert(v);
                    }
                }
            }
            BodyLiteral::Negated(a) => {
                for t in &a.terms {
                    if let Some(why) = term_refusal(t) {
                        return Err(why);
                    }
                }
            }
            BodyLiteral::Comparison(c) => {
                for t in [&c.left, &c.right] {
                    if matches!(t, Term::Anonymous) {
                        return Err("naive oracle: `_` in a comparison".to_string());
                    }
                    if let Some(why) = term_refusal(t) {
                        return Err(why);
                    }
                }
            }
            BodyLiteral::Epistemic(_) => {
                return Err("naive oracle: unsupported literal epistemic".to_string())
            }
            BodyLiteral::IsExpr(e) => {
                expr_refusal(&e.expr)?;
                let unbound = |v: &&str| !bound.contains(v);
                if let Some(v) = e.expr.variables().iter().find(|v| unbound(v)) {
                    return Err(format!(
                        "naive oracle: {v} is computed with before it is bound"
                    ));
                }
                if !bound.insert(&e.target) {
                    return Err(format!("naive oracle: {} is computed twice", e.target));
                }
            }
            BodyLiteral::Univ(_) => {
                return Err("naive oracle: unsupported literal univ".to_string())
            }
        }
    }
    let unbound = |t: &Term| matches!(t, Term::Variable(v) if !bound.contains(v.as_str()));
    let unfolded =
        |t: &Term| matches!(t, Term::Aggregate(a) if !bound.contains(a.variable.as_str()));
    if rule.head.terms.iter().any(|t| unbound(t) || unfolded(t)) {
        return Err("naive oracle: unsafe rule (head variable not bound)".to_string());
    }
    for lit in &rule.body {
        let vars_ok = match lit {
            BodyLiteral::Negated(a) => !a.terms.iter().any(unbound),
            BodyLiteral::Comparison(c) => !unbound(&c.left) && !unbound(&c.right),
            _ => true,
        };
        if !vars_ok {
            return Err(
                "naive oracle: unsafe rule (variable bound only under negation or comparison)"
                    .to_string(),
            );
        }
    }
    Ok(())
}

type Binding = BTreeMap<String, i128>;

/// The column types of a program's predicates.
pub type Types = [(String, Vec<ScalarType>)];

/// Why an expression cannot be evaluated here.
fn expr_refusal(e: &ArithExpr) -> Result<(), String> {
    let kind = match e {
        ArithExpr::Variable(_) | ArithExpr::Integer(_) | ArithExpr::Float(_) => return Ok(()),
        ArithExpr::Add(l, r)
        | ArithExpr::Sub(l, r)
        | ArithExpr::Mul(l, r)
        | ArithExpr::Div(l, r)
        | ArithExpr::Mod(l, r)
        | ArithExpr::Min(l, r)
        | ArithExpr::Max(l, r) => {
            expr_refusal(l)?;
            return expr_refusal(r);
        }
        ArithExpr::Cast(e, t) if width(*t).is_some() => return expr_refusal(e),
        ArithExpr::Cast(..) => "cast to a float, bool or symbol",
        ArithExpr::Abs(_) => "abs",
        ArithExpr::Pow(..) => "pow",
        ArithExpr::Conditional { .. } => "conditional",
        ArithExpr::FuncCall { .. } => "function call",
    };
    Err(format!("naive oracle: unsupported expression {kind}"))
}

/// The bits of an integer type, and whether it is signed.
fn width(t: ScalarType) -> Option<(u32, bool)> {
    match t {
        ScalarType::U32 => Some((32, false)),
        ScalarType::U64 => Some((64, false)),
        ScalarType::I32 => Some((32, true)),
        ScalarType::I64 => Some((64, true)),
        _ => None,
    }
}

/// `v` wrapped into an integer type.
fn wrap(v: i128, (bits, signed): (u32, bool)) -> i128 {
    let size = 1i128 << bits;
    let low = v.rem_euclid(size);
    if signed && low >= size / 2 {
        low - size
    } else {
        low
    }
}

/// The float a number stands for; the inverse of [`float`].
fn to_float(n: i128) -> f64 {
    let place = n - FLOATS;
    if place < 0 {
        -f64::from_bits((-1 - place) as u64)
    } else {
        f64::from_bits(place as u64)
    }
}

/// The value of an expression and its type, over the variables bound so far.
fn compute(
    e: &ArithExpr,
    known: &[(&str, i128, ScalarType)],
) -> Result<(i128, ScalarType), String> {
    let (op, l, r) = match e {
        ArithExpr::Variable(v) => {
            let bound = known.iter().find(|(name, ..)| name == v);
            let bound = bound.map(|&(_, n, t)| (n, t));
            return bound.ok_or_else(|| format!("naive oracle: {v} has no type"));
        }
        ArithExpr::Integer(n) if i64::try_from(*n).is_ok() => return Ok((*n, ScalarType::I64)),
        ArithExpr::Integer(n) => return Ok((*n, ScalarType::U64)),
        ArithExpr::Float(v) => return Ok((float(*v), ScalarType::F64)),
        ArithExpr::Cast(e, to) => {
            let (n, from) = compute(e, known)?;
            return match (width(from), width(*to)) {
                (Some(_), Some(to_width)) => Ok((wrap(n, to_width), *to)),
                _ => Err("naive oracle: unsupported cast of a value that is no integer".into()),
            };
        }
        ArithExpr::Add(l, r) => ('+', l, r),
        ArithExpr::Sub(l, r) => ('-', l, r),
        ArithExpr::Mul(l, r) => ('*', l, r),
        ArithExpr::Div(l, r) => ('/', l, r),
        ArithExpr::Mod(l, r) => ('%', l, r),
        ArithExpr::Min(l, r) => ('<', l, r),
        ArithExpr::Max(l, r) => ('>', l, r),
        other => return Err(expr_refusal(other).unwrap_err()),
    };
    let ((x, t), (y, other)) = (compute(l, known)?, compute(r, known)?);
    if t != other {
        return Err(format!("naive oracle: {t:?} computed with {other:?}"));
    }
    let n = match (op, width(t), t) {
        // Numbers of one type are in the order of their values.
        ('<', ..) => x.min(y),
        ('>', ..) => x.max(y),
        (_, Some(w), _) => {
            let largest = (1i128 << (w.0 - u32::from(w.1))) - 1;
            // Two 64-bit factors can pass `i128`; their low bits are right.
            let v = match op {
                '+' => x + y,
                '-' => x - y,
                '*' => x.wrapping_mul(y),
                '/' if y == 0 => largest,
                '/' => x / y,
                _ if y == 0 => 0,
                _ => x % y,
            };
            wrap(v, w)
        }
        (_, None, ScalarType::F32 | ScalarType::F64) => {
            let (x, y) = (to_float(x), to_float(y));
            let v = match (op, t) {
                ('+', _) => x + y,
                ('-', _) => x - y,
                ('*', _) => x * y,
                ('/', _) => x / y,
                _ => x % y,
            };
            // Doubles hold the operands of a single exactly, and rounding a
            // sum, product or quotient of singles twice is rounding it once.
            let v = if t == ScalarType::F32 {
                f64::from(v as f32)
            } else {
                v
            };
            // A quotient or remainder has one NaN, the positive quiet one. A
            // sum, difference or product keeps the one the hardware gives.
            let one_nan = matches!(op, '/' | '%') && v.is_nan();
            float(if one_nan { f64::NAN.abs() } else { v })
        }
        _ => return Err(format!("naive oracle: unsupported arithmetic on {t:?}")),
    };
    Ok((n, t))
}

/// The type of every variable a positive atom of the rule binds.
fn variable_types<'r>(rule: &'r Rule, types: &Types) -> Vec<(&'r str, ScalarType)> {
    let mut out = Vec::new();
    for lit in &rule.body {
        let BodyLiteral::Positive(a) = lit else {
            continue;
        };
        let columns = types.iter().find(|(n, _)| *n == a.predicate);
        for (term, t) in a.terms.iter().zip(columns.iter().flat_map(|(_, t)| t)) {
            if let Term::Variable(v) = term {
                out.push((v.as_str(), *t));
            }
        }
    }
    out
}

fn value(t: &Term, b: &Binding) -> Option<i128> {
    match t {
        Term::Integer(n) => Some(*n),
        Term::Float(f) => Some(float(*f)),
        Term::Variable(v) => b.get(v).copied(),
        _ => None,
    }
}

/// Extend `b` so `terms` matches `row`, or `None`.
fn unify(terms: &[Term], row: &[i128], b: &Binding) -> Option<Binding> {
    if terms.len() != row.len() {
        return None;
    }
    let mut out = b.clone();
    for (t, &v) in terms.iter().zip(row) {
        match t {
            Term::Anonymous => {}
            Term::Integer(_) | Term::Float(_) => {
                if !value(t, b).is_some_and(|n| compare(CompOp::Eq, n, v)) {
                    return None;
                }
            }
            Term::Variable(name) => match out.get(name) {
                Some(&old) if old != v => return None,
                Some(_) => {}
                None => {
                    out.insert(name.clone(), v);
                }
            },
            _ => return None,
        }
    }
    Some(out)
}

fn compare(op: CompOp, l: i128, r: i128) -> bool {
    let (l, r) = alike(l, r);
    match op {
        CompOp::Eq => l == r,
        CompOp::Ne => l != r,
        CompOp::Lt => l < r,
        CompOp::Le => l <= r,
        CompOp::Gt => l > r,
        CompOp::Ge => l >= r,
    }
}

/// One row per group of `rows`: rows of the head in which each aggregate still
/// is the value it folds, one per binding.
fn folded(head: &[Term], mut rows: Vec<Vec<i128>>) -> Result<Vec<Vec<i128>>, String> {
    let of = |at: usize| match &head[at] {
        Term::Aggregate(a) => Some(a.op),
        _ => None,
    };
    let key = |row: &[i128]| -> Vec<i128> {
        let keys = row.iter().enumerate().filter(|(at, _)| of(*at).is_none());
        keys.map(|(_, v)| *v).collect()
    };
    rows.sort_by_key(|row| key(row));
    let group = |rows: &[Vec<i128>]| {
        let cell = |at: usize| {
            let values = rows.iter().map(|row| row[at]);
            match of(at) {
                None => Ok(rows[0][at]),
                Some(AggOp::Count) => Ok(rows.len() as i128),
                Some(AggOp::Min) => Ok(values.fold(i128::MAX, i128::min)),
                Some(AggOp::Max) => Ok(values.fold(i128::MIN, i128::max)),
                Some(AggOp::Sum) => match values.sum() {
                    n if n > i128::from(u64::MAX) => Err("naive oracle: sum past u64".to_string()),
                    n => Ok(n),
                },
                Some(op) => Err(format!("naive oracle: unsupported aggregate {op:?}")),
            }
        };
        (0..head.len()).map(cell).collect()
    };
    rows.chunk_by(|a, b| key(a) == key(b)).map(group).collect()
}

/// Every head row the rule derives over `store` (one round, no iteration).
fn fire(
    rule: &Rule,
    store: &BTreeMap<String, Relation>,
    types: &Types,
) -> Result<Relation, String> {
    let columns = variable_types(rule, types);
    let empty = Relation::new();
    let positives: Vec<_> = rule
        .body
        .iter()
        .filter_map(|l| match l {
            BodyLiteral::Positive(a) => Some(a),
            _ => None,
        })
        .collect();
    let mut bindings: Vec<Binding> = vec![Binding::new()];
    for atom in positives {
        let rel = store.get(&atom.predicate).unwrap_or(&empty);
        let mut next = Vec::new();
        for b in &bindings {
            for row in rel {
                if let Some(nb) = unify(&atom.terms, row, b) {
                    // Checked while building, so the bound caps the allocation
                    // and not only the result.
                    if next.len() == MAX_BINDINGS {
                        return Err(format!(
                            "naive oracle: more than {MAX_BINDINGS} partial bindings"
                        ));
                    }
                    next.push(nb);
                }
            }
        }
        bindings = next;
        if bindings.is_empty() {
            break;
        }
    }
    let aggregates = rule
        .head
        .terms
        .iter()
        .any(|t| matches!(t, Term::Aggregate(_)));
    let mut unfolded = Vec::new();
    let mut out = Relation::new();
    'binding: for mut b in bindings {
        // Every column is computed before a comparison or a negated atom,
        // wherever it is written: those read the whole binding.
        let values = columns.iter().map(|&(v, t)| (v, b[v], t));
        let mut known: Vec<_> = values.collect();
        for lit in &rule.body {
            if let BodyLiteral::IsExpr(e) = lit {
                let (v, t) = compute(&e.expr, &known)?;
                b.insert(e.target.clone(), v);
                known.push((&e.target, v, t));
            }
        }
        // An integer literal is of the type of the column it is compared with.
        let single = |t: &Term, n: i128, beside: &Term| match (t, beside) {
            (Term::Integer(_), Term::Variable(v))
                if known.iter().any(|k| k.0 == v && k.2 == ScalarType::F32) =>
            {
                float(f64::from(n as f64 as f32))
            }
            _ => n,
        };
        for lit in &rule.body {
            match lit {
                BodyLiteral::Comparison(c) => {
                    let (Some(l), Some(r)) = (value(&c.left, &b), value(&c.right, &b)) else {
                        continue 'binding;
                    };
                    let (l, r) = (single(&c.left, l, &c.right), single(&c.right, r, &c.left));
                    if !compare(c.op, l, r) {
                        continue 'binding;
                    }
                }
                BodyLiteral::Negated(a) => {
                    let rel = store.get(&a.predicate).unwrap_or(&empty);
                    if rel.iter().any(|row| unify(&a.terms, row, &b).is_some()) {
                        continue 'binding;
                    }
                }
                _ => {}
            }
        }
        let cell = |t: &Term| match t {
            Term::Aggregate(a) => b.get(&a.variable).copied(),
            t => value(t, &b),
        };
        let row: Option<Vec<i128>> = rule.head.terms.iter().map(cell).collect();
        match row {
            Some(row) if aggregates => unfolded.push(row),
            Some(row) => _ = out.insert(row),
            None => {}
        }
    }
    out.extend(folded(&rule.head.terms, unfolded)?);
    Ok(out)
}

/// Evaluate one component (the rules whose heads are in `heads`) to its least
/// fixpoint over `store`, then add the result to `store`.
pub fn evaluate_component(
    rules: &[&Rule],
    store: &mut BTreeMap<String, Relation>,
    types: &Types,
) -> Result<(), String> {
    let heads: BTreeSet<&str> = rules.iter().map(|r| r.head.predicate.as_str()).collect();
    for rule in rules {
        check_rule(rule)?;
        let folds = rule
            .head
            .terms
            .iter()
            .any(|t| matches!(t, Term::Aggregate(_)));
        for lit in &rule.body {
            if let BodyLiteral::Positive(a) = lit {
                if folds && heads.contains(a.predicate.as_str()) {
                    return Err(format!(
                        "naive oracle: aggregate over its own component's {}",
                        a.predicate
                    ));
                }
            }
            if let BodyLiteral::Negated(a) = lit {
                if heads.contains(a.predicate.as_str()) {
                    return Err(format!(
                        "naive oracle: negation of {} inside its own component",
                        a.predicate
                    ));
                }
            }
        }
    }
    for h in &heads {
        store.entry((*h).to_string()).or_default();
    }
    for _ in 0..MAX_ROUNDS {
        let mut changed = false;
        for rule in rules {
            let derived = fire(rule, store, types)?;
            let rel = store.entry(rule.head.predicate.clone()).or_default();
            for row in derived {
                changed |= rel.insert(row);
            }
            if rel.len() > MAX_ROWS {
                return Err(format!("naive oracle: more than {MAX_ROWS} rows"));
            }
        }
        if !changed {
            return Ok(());
        }
    }
    Err(format!(
        "naive oracle: no fixpoint after {MAX_ROUNDS} rounds"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use xlog_logic::parse_program;

    fn rel(rows: &[&[i128]]) -> Relation {
        rows.iter().map(|r| r.to_vec()).collect()
    }

    fn run(src: &str, base: &[(&str, Relation)]) -> Result<BTreeMap<String, Relation>, String> {
        let p = parse_program(src).map_err(|e| e.to_string())?;
        let rules: Vec<&Rule> = p.proper_rules().collect();
        let mut c = xlog_logic::Compiler::new();
        let compiled = c.compile(src).is_ok();
        let columns = |s: &xlog_core::Schema| s.columns.iter().map(|c| c.1).collect();
        let types = c.schemas().iter().map(|(n, s)| (n.clone(), columns(s)));
        let types: Vec<_> = types.filter(|_| compiled).collect();
        let mut store: BTreeMap<String, Relation> = base
            .iter()
            .map(|(n, r)| ((*n).to_string(), r.clone()))
            .collect();
        evaluate_component(&rules, &mut store, &types)?;
        Ok(store)
    }

    #[test]
    fn a_one_atom_rule_copies_and_projects() {
        let s = run(
            "q(Y) :- r(X, Y).",
            &[("r", rel(&[&[1, 2], &[3, 2], &[4, 5]]))],
        )
        .unwrap();
        assert_eq!(s["q"], rel(&[&[2], &[5]]));
    }

    #[test]
    fn a_repeated_variable_selects_the_diagonal() {
        let s = run(
            "q(X) :- r(X, X).",
            &[("r", rel(&[&[1, 1], &[1, 2], &[3, 3]]))],
        )
        .unwrap();
        assert_eq!(s["q"], rel(&[&[1], &[3]]));
    }

    #[test]
    fn a_constant_selects_and_a_head_constant_constructs() {
        let s = run(
            "q(Y, 7) :- r(1, Y).",
            &[("r", rel(&[&[1, 2], &[2, 3], &[1, 4]]))],
        )
        .unwrap();
        assert_eq!(s["q"], rel(&[&[2, 7], &[4, 7]]));
    }

    #[test]
    fn transitive_closure_reaches_its_fixpoint() {
        let s = run(
            "tc(X, Y) :- e(X, Y). tc(X, Z) :- tc(X, Y), e(Y, Z).",
            &[("e", rel(&[&[1, 2], &[2, 3], &[3, 1]]))],
        )
        .unwrap();
        assert_eq!(s["tc"].len(), 9, "a 3-cycle closes to all 9 pairs");
    }

    #[test]
    fn a_comparison_filters_and_negation_subtracts() {
        let base = [
            ("r", rel(&[&[1, 2], &[3, 1], &[2, 5]])),
            ("s", rel(&[&[2, 5]])),
        ];
        let s = run("q(X, Y) :- r(X, Y), X < Y, not s(X, Y).", &base).unwrap();
        assert_eq!(s["q"], rel(&[&[1, 2]]));
    }

    /// The numbers of floats are ordered as `total_cmp` orders the floats.
    #[test]
    fn the_number_of_a_float_keeps_the_total_order() {
        let floats = [
            -f64::NAN,
            f64::NEG_INFINITY,
            -2.5,
            -f64::from_bits(1),
            -0.0,
            0.0,
            f64::from_bits(1),
            2.5,
            f64::INFINITY,
            f64::NAN,
        ];
        for a in floats {
            for b in floats {
                assert_eq!(float(a).cmp(&float(b)), a.total_cmp(&b), "{a:?} {b:?}");
            }
            assert!(float(a) > i128::from(u64::MAX));
        }
        assert_eq!(float(f64::from(1.5f32)), float(1.5));
    }

    #[test]
    fn floats_compare_with_floats_and_integers() {
        let base = [("r", {
            let rows = [(1, 24.5), (2, 25.0), (3, f64::NAN), (4, -0.0)];
            rows.map(|(i, v)| vec![i, float(v)]).into_iter().collect()
        })];
        let q = |body: &str| run(&format!("q(I) :- r(I, V), {body}."), &base).unwrap()["q"].clone();
        assert_eq!(q("V > 24.5"), rel(&[&[2], &[3]]));
        assert_eq!(q("V >= 25"), rel(&[&[2], &[3]]));
        assert_eq!(q("V < 0.0"), rel(&[&[4]]));
        let s = run("q(I) :- r(I, 25.0).", &base).unwrap();
        assert_eq!(s["q"], rel(&[&[2]]));
    }

    #[test]
    fn unsafe_and_unsupported_rules_are_refused_not_evaluated() {
        let base = [("r", rel(&[&[1, 2]]))];
        assert!(run("q(X, Z) :- r(X, Y).", &base)
            .unwrap_err()
            .contains("unsafe"));
        assert!(run("q(X) :- r(X, Y), not s(Z).", &base)
            .unwrap_err()
            .contains("unsafe"));
        assert!(run("p(X) :- r(X, Y), not p(Y).", &base)
            .unwrap_err()
            .contains("own component"));
    }

    /// Five independent atoms over 36 rows would build 36^5 bindings; the
    /// refusal must come at the bound, not after the full intermediate.
    #[test]
    fn the_binding_bound_refuses_before_the_intermediate_is_built() {
        let dense: Relation = (0..6)
            .flat_map(|a| (0..6).map(move |b| vec![a, b]))
            .collect();
        let err = run(
            "q(A) :- r(A, B), r(C, D), r(E, F), r(G, H), r(I, J).",
            &[("r", dense)],
        )
        .unwrap_err();
        assert!(err.contains("partial bindings"), "{err}");
    }

    #[test]
    fn an_empty_base_gives_an_empty_answer() {
        let s = run("q(X) :- r(X, Y).", &[("r", Relation::new())]).unwrap();
        assert!(s["q"].is_empty());
    }

    fn slices(rows: &[Vec<i128>]) -> Vec<&[i128]> {
        rows.iter().map(Vec::as_slice).collect()
    }

    /// The evaluator's arithmetic against Rust's own, at the edges of each
    /// type.
    #[test]
    fn computed_columns_wrap_at_their_type() {
        let cases: [(&str, &[i128]); 4] = [
            ("u32", &[0, 1, 7, u32::MAX as i128]),
            ("u64", &[0, 1, 7, u64::MAX as i128]),
            ("i32", &[0, -1, 7, i32::MAX as i128, i32::MIN as i128]),
            ("i64", &[0, -1, 7, i64::MAX as i128, i64::MIN as i128]),
        ];
        macro_rules! want {
            ($t:ty, $op:literal, $x:expr, $y:expr) => {{
                let (x, y) = ($x as $t, $y as $t);
                i128::from(match $op {
                    "+" => x.wrapping_add(y),
                    "-" => x.wrapping_sub(y),
                    "*" => x.wrapping_mul(y),
                    "/" if y == 0 => <$t>::MAX,
                    "/" => x.wrapping_div(y),
                    _ if y == 0 => 0,
                    _ => x.wrapping_rem(y),
                })
            }};
        }
        macro_rules! check {
            ($t:ty, $op:literal, $name:expr, $values:expr) => {{
                let pairs = $values
                    .iter()
                    .flat_map(|&x| $values.iter().map(move |&y| vec![x, y]));
                let pairs: Vec<_> = pairs.collect();
                let src = format!(
                    "pred r({0}, {0}). q(X, Y, Z) :- r(X, Y), Z is X {1} Y.",
                    $name, $op
                );
                let got = run(&src, &[("r", rel(&slices(&pairs)))]).unwrap();
                let want = pairs.iter().map(|r| {
                    let z = want!($t, $op, r[0], r[1]);
                    vec![r[0], r[1], z]
                });
                let want: Vec<_> = want.collect();
                assert_eq!(got["q"], rel(&slices(&want)), "{src}");
            }};
        }
        macro_rules! all {
            ($t:ty, $case:expr) => {{
                check!($t, "+", $case.0, $case.1);
                check!($t, "-", $case.0, $case.1);
                check!($t, "*", $case.0, $case.1);
                check!($t, "/", $case.0, $case.1);
                check!($t, "%", $case.0, $case.1);
            }};
        }
        all!(u32, cases[0]);
        all!(u64, cases[1]);
        all!(i32, cases[2]);
        all!(i64, cases[3]);
    }

    #[test]
    fn computed_columns_chain_compare_and_recurse() {
        let s = run(
            "pred r(u32, u32). q(X, S) :- r(X, Y), A is X * X, S is A + Y, S > 5.",
            &[("r", rel(&[&[1, 2], &[2, 3], &[3, 0]]))],
        )
        .unwrap();
        assert_eq!(s["q"], rel(&[&[2, 7], &[3, 9]]));
        let s = run(
            "pred e(u32, u32). pred v(u32, u32). pred b(u32, u32).
             v(N, X) :- b(N, X). v(M, Y) :- v(N, X), e(N, M), Y is X + X.",
            &[("b", rel(&[&[0, 3]])), ("e", rel(&[&[0, 1], &[1, 2]]))],
        )
        .unwrap();
        assert_eq!(s["v"], rel(&[&[0, 3], &[1, 6], &[2, 12]]));
    }

    #[test]
    fn computed_floats() {
        for v in [1.5, -0.0, 0.0, f64::NAN, -f64::NAN, f64::NEG_INFINITY] {
            assert_eq!(to_float(float(v)).to_bits(), v.to_bits());
        }
        let rows = [(1, 0.0, 0.0), (2, 1.0, 0.0), (3, 1.0, 3.0), (4, -0.0, 2.0)];
        let base = rows.map(|(n, a, b)| vec![n, float(a), float(b)]);
        let s = run(
            "pred r(u32, f64, f64). q(N, V) :- r(N, A, B), V is A / B.",
            &[("r", rel(&slices(&base)))],
        )
        .unwrap();
        let want = [f64::NAN, f64::INFINITY, 1.0 / 3.0, -0.0];
        let want = (1..).zip(want).map(|(n, v)| vec![n, float(v)]);
        let want: Vec<_> = want.collect();
        assert_eq!(s["q"], rel(&slices(&want)));
    }

    /// Each operation on floats against XLOG's own evaluator, bit for bit, in
    /// both widths. Two NaN operands are left out: Rust does not say which of
    /// them a sum keeps.
    #[test]
    fn computed_floats_are_those_of_the_evaluator() {
        use xlog_logic::{evaluate_arithmetic_expression, ArithmeticValue};
        type Make = fn(Box<ArithExpr>, Box<ArithExpr>) -> ArithExpr;
        let ops: [Make; 5] = [
            ArithExpr::Add,
            ArithExpr::Sub,
            ArithExpr::Mul,
            ArithExpr::Div,
            ArithExpr::Mod,
        ];
        let nan = f64::NAN.abs();
        let pool = [
            nan,
            -nan,
            f64::INFINITY,
            f64::NEG_INFINITY,
            -0.0,
            0.0,
            1.5,
            -2.5,
        ];
        let var = |v: &str| Box::new(ArithExpr::Variable(v.to_string()));
        let mut kept_negative = 0;
        for (at, make) in ops.iter().enumerate() {
            let e = make(var("X"), var("Y"));
            for x in pool {
                for y in pool.into_iter().filter(|y| !(x.is_nan() && y.is_nan())) {
                    for t in [ScalarType::F32, ScalarType::F64] {
                        let known = [("X", float(x), t), ("Y", float(y), t)];
                        let single = t == ScalarType::F32;
                        let value = |v: f64| match single {
                            true => ArithmeticValue::F32(v as f32),
                            false => ArithmeticValue::F64(v),
                        };
                        let named = [("X", x), ("Y", y)].map(|(n, v)| (n.to_string(), value(v)));
                        let want = evaluate_arithmetic_expression(&e, &named.into()).unwrap();
                        let want = match want {
                            ArithmeticValue::F32(v) => f64::from(v),
                            ArithmeticValue::F64(v) => v,
                            other => panic!("{other:?}"),
                        };
                        let got = compute(&e, &known).unwrap();
                        assert_eq!(got, (float(want), t), "{x:?} {y:?}, operation {at}");
                        kept_negative += u32::from(want.is_nan() && want.is_sign_negative());
                    }
                }
            }
        }
        assert!(kept_negative > 0, "no operation gave a negative NaN");
    }

    #[test]
    fn expressions_keep_one_type() {
        let var = |v: &str| Box::new(ArithExpr::Variable(v.to_string()));
        let known = [
            ("A", 3, ScalarType::U32),
            ("B", 5, ScalarType::U32),
            ("C", -1, ScalarType::I64),
            ("X", float(1.0), ScalarType::F32),
            ("Y", float(3.0), ScalarType::F32),
        ];
        let got = |e: ArithExpr| compute(&e, &known);
        assert_eq!(got(ArithExpr::Min(var("A"), var("B"))).unwrap().0, 3);
        assert_eq!(got(ArithExpr::Max(var("A"), var("B"))).unwrap().0, 5);
        assert!(got(ArithExpr::Add(var("A"), var("C"))).is_err());
        assert!(got(ArithExpr::Add(var("A"), var("D"))).is_err());
        let cast = ArithExpr::Cast(var("C"), ScalarType::U32);
        let wrapped = (i128::from(u32::MAX), ScalarType::U32);
        assert_eq!(got(cast).unwrap(), wrapped);
        let third = got(ArithExpr::Div(var("X"), var("Y"))).unwrap().0;
        assert_eq!(third, float(f64::from(1.0f32 / 3.0)));
    }

    #[test]
    fn rules_that_compute_unread_values_are_refused() {
        let refused = |body: &str| {
            let p = parse_program(&format!("q(X, Z) :- r(X, Y), {body}.")).unwrap();
            let rule = p.proper_rules().next().unwrap();
            check_rule(rule).unwrap_err()
        };
        assert!(refused("Z is W + 1").contains("before it is bound"));
        assert!(refused("Z is X + 1, Z is Y + 1").contains("computed twice"));
        assert!(refused("Z is cast(X, f64)").contains("cast to a float"));
    }
    #[test]
    fn aggregates_fold_every_binding() {
        // 1 reaches 9 over 2 and over 3.
        let e = rel(&[&[1, 2], &[1, 3], &[2, 9], &[3, 9], &[3, 4]]);
        let src = "pred e(u32, u32).
             a(X, sum(Z), min(Z), count(Z), max(Z)) :- e(X, Y), e(Y, Z).
             z(Z, count(X)) :- e(X, Y), e(Y, Z).
             n(count(Y)) :- e(X, Y), X > 1.
             w(X, count(X)) :- e(X, _).
             none(sum(Y)) :- e(X, Y), X > 5.";
        let s = run(src, &[("e", e)]).unwrap();
        assert_eq!(s["a"], rel(&[&[1, 22, 4, 3, 9]]));
        assert_eq!(s["z"], rel(&[&[4, 1], &[9, 2]]));
        assert_eq!(s["n"], rel(&[&[3]]));
        assert_eq!(s["w"], rel(&[&[1, 2], &[2, 1], &[3, 2]]));
        assert!(s["none"].is_empty());
    }

    #[test]
    fn aggregates_that_are_refused() {
        let top = i128::from(u64::MAX);
        let e = rel(&[&[1, top], &[1, 1]]);
        let why = |src: &str| run(src, &[("e", e.clone())]).unwrap_err();
        assert!(why("s(X, sum(Y)) :- e(X, Y).").contains("past u64"));
        assert!(why("s(X, logsumexp(Y)) :- e(X, Y).").contains("logsumexp"));
        assert!(why("s(X, sum(Z)) :- e(X, Y).").contains("not bound"));
        assert!(why("s(X, max(Y)) :- e(X, Y), s(Y, Z).").contains("own component"));
    }
    /// 2^24 + 1 is no single; beside one it is the nearest, 2^24.
    #[test]
    fn an_integer_beside_a_single_is_a_single() {
        let r = rel(&[&[1, float(16_777_216.0)]]);
        for (t, op, want) in [
            ("f32", "V = 16777217", 1),
            ("f32", "16777217 > V", 0),
            ("f64", "V = 16777217", 0),
            ("f64", "16777217 > V", 1),
        ] {
            let src = format!("pred r(u32, {t}). q(I) :- r(I, V), {op}.");
            let s = run(&src, &[("r", r.clone())]).unwrap();
            assert_eq!(s["q"].len(), want, "{src}");
        }
    }
}
