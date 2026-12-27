//! A consumer's observation contract, written from its XLOG rules: one signed
//! difference per changed atom. The same generated rules are the guard (no
//! term has a row: keep the answer) and the exact difference (add the terms).
//!
//! A non-recursive rule is read through its linear form: how many bindings
//! support each key, or each key and value. What the head shows is a readout:
//!   count, sum   the number itself
//!   a set        the number is above zero
//!   min          the smallest value whose number is above zero
//! For a rule with changed atoms 1..n the difference is the sum over i of
//!   NEW atoms before i, the signed change at i, OLD atoms after i.
//! A negated atom changes with the opposite sign.
//!
//! Research scratch; no production code depends on it.
use std::cell::Cell;

use xlog_core::ScalarType::{self, U32};
use xlog_cube::CubeExecutor;
use xlog_ir::{ConstValue, ExecutionPlan};
use xlog_logic::ast::AggOp;
use xlog_logic::{parse_program, Atom, BodyLiteral, Compiler, Rule, Term};

type Row = Vec<u32>;
/// Distinct rows, sorted.
type Rel = Vec<Row>;
/// Rows with a nonzero number, sorted.
type Tally = Vec<(Row, i64)>;
type State = Vec<(String, Rel)>;

fn at<'a>(s: &'a State, n: &str) -> &'a Rel {
    &s.iter()
        .find(|(m, _)| m == n)
        .unwrap_or_else(|| panic!("no {n}"))
        .1
}
fn sorted(mut r: Rel) -> Rel {
    r.sort_unstable();
    r.dedup();
    r
}
fn less(a: &Rel, b: &Rel) -> Rel {
    a.iter()
        .filter(|r| b.binary_search(r).is_err())
        .cloned()
        .collect()
}
fn add(mut t: Tally) -> Tally {
    t.sort_unstable();
    let sum = |g: &[(Row, i64)]| (g[0].0.clone(), g.iter().map(|x| x.1).sum::<i64>());
    let out = t.chunk_by(|a, b| a.0 == b.0).map(sum);
    out.filter(|x| x.1 != 0).collect()
}

struct Ready {
    src: String,
    plan: ExecutionPlan,
    ids: Vec<(xlog_core::RelId, String)>,
    types: Vec<(String, Vec<ScalarType>)>,
}
fn ready(src: String) -> Ready {
    let mut c = Compiler::new();
    let plan = c.compile(&src).unwrap_or_else(|e| panic!("{e}\n{src}"));
    let ids = c.rel_ids().iter().map(|(n, i)| (*i, n.clone())).collect();
    let of = |s: &xlog_core::Schema| s.columns.iter().map(|c| c.1).collect();
    let types = c
        .schemas()
        .iter()
        .map(|(n, s)| (n.clone(), of(s)))
        .collect();
    Ready {
        src,
        plan,
        ids,
        types,
    }
}
/// The heads `want` of a program run on the cube. A refusal stops the run.
fn run(p: &Ready, given: &[(String, &Rel)], want: &[String]) -> State {
    let mut ex = CubeExecutor::new();
    p.ids.iter().for_each(|(i, n)| ex.register_relation(*i, n));
    p.types.iter().for_each(|(n, t)| ex.declare(n, t));
    for (n, rows) in given {
        let Some((_, t)) = p.types.iter().find(|(m, _)| m == n) else {
            continue;
        };
        let cell = |(&v, t): (&u32, &ScalarType)| match t {
            U32 => ConstValue::U32(v),
            ScalarType::U64 => ConstValue::U64(v.into()),
            t => panic!("{t:?}"),
        };
        let rows: Vec<Vec<_>> = rows
            .iter()
            .map(|r| r.iter().zip(t).map(cell).collect())
            .collect();
        let rows: Vec<&[_]> = rows.iter().map(Vec::as_slice).collect();
        ex.put_values(n, t, &rows).expect("rows");
    }
    let r = ex.execute_plan(&p.plan).expect("plan");
    assert!(r.refused.is_empty(), "{:?}\n{}", r.refused, p.src);
    let rel = |w: &String| (w.clone(), sorted(ex.relation(w).unwrap_or_default()));
    want.iter().map(rel).collect()
}

fn text(t: &Term) -> String {
    match t {
        Term::Variable(v) => v.clone(),
        Term::Integer(n) => n.to_string(),
        t => panic!("{t:?}"),
    }
}
fn atom(prefix: &str, a: &Atom) -> String {
    format!(
        "{prefix}_{}({})",
        a.predicate,
        a.terms.iter().map(text).collect::<Vec<_>>().join(", ")
    )
}
#[derive(Clone, Copy, PartialEq, Debug)]
enum Readout {
    Number,
    Present,
    Least,
}
/// One rule read through its linear form.
struct Observed {
    head: String,
    readout: Readout,
    /// The linear form itself, from OLD rows.
    form: Ready,
    /// One program: a head per changed atom and sign.
    terms: Ready,
    signs: Vec<(String, i64)>,
    /// The same with OLD rows at every other atom: the control.
    old_only: Ready,
}
fn observe(rule: &Rule, changing: &[&str]) -> Observed {
    let mut keys = Vec::new();
    let mut fold = None;
    for t in &rule.head.terms {
        match t {
            Term::Aggregate(a) => fold = Some((a.op, a.variable.clone())),
            t => keys.push(text(t)),
        }
    }
    let atoms: Vec<(&Atom, bool)> = rule
        .body
        .iter()
        .map(|l| match l {
            BodyLiteral::Positive(a) => (a, true),
            BodyLiteral::Negated(a) => (a, false),
            l => panic!("{l:?}"),
        })
        .collect();
    let any = atoms.iter().filter(|a| a.1).flat_map(|a| &a.0.terms);
    let any = any
        .filter_map(|t| matches!(t, Term::Variable(_)).then(|| text(t)))
        .next()
        .unwrap();
    let (readout, last) = match &fold {
        None => (Readout::Present, format!("count({any})")),
        Some((AggOp::Count, _)) => (Readout::Number, format!("count({any})")),
        Some((AggOp::Sum, v)) => (Readout::Number, format!("sum({v})")),
        Some((AggOp::Min, v)) => {
            keys.push(v.clone());
            (Readout::Least, format!("count({any})"))
        }
        f => panic!("{f:?}"),
    };
    let columns = [keys, vec![last]].concat().join(", ");
    let moves = |a: &Atom| changing.contains(&a.predicate.as_str());
    let program = |rules: &[String]| {
        let mut decl = String::new();
        for (a, _) in &atoms {
            for p in ["old", "new", "plus", "minus"] {
                let name = format!("{p}_{}(", a.predicate);
                let line = format!("pred {name}{}).\n", vec!["u32"; a.terms.len()].join(", "));
                if rules.iter().any(|r| r.contains(&name)) && !decl.contains(&line) {
                    decl += &line;
                }
            }
        }
        ready(decl + &rules.join("\n"))
    };
    let literal = |(a, positive): &(&Atom, bool), when: &str| {
        format!("{}{}", if *positive { "" } else { "not " }, atom(when, a))
    };
    let whole: Vec<String> = atoms.iter().map(|a| literal(a, "old")).collect();
    let form = program(&[format!("form({columns}) :- {}.", whole.join(", "))]);
    let mut signs = Vec::new();
    let (mut mixed, mut control) = (Vec::new(), Vec::new());
    for (i, (a, positive)) in atoms.iter().enumerate().filter(|(_, a)| moves(a.0)) {
        for (of, sign) in [("plus", 1), ("minus", -1)] {
            let name = format!("t{i}{of}");
            let body = |before: &str| {
                // The change stands first, so it binds what a negated atom needs.
                let mut b = vec![atom(of, a)];
                for (j, other) in atoms.iter().enumerate().filter(|(j, _)| *j != i) {
                    let when = if j < i && moves(other.0) {
                        before
                    } else {
                        "old"
                    };
                    b.push(literal(other, when));
                }
                format!("{name}({columns}) :- {}.", b.join(", "))
            };
            mixed.push(body("new"));
            control.push(body("old"));
            signs.push((name.clone(), if *positive { sign } else { -sign }));
        }
    }
    Observed {
        head: rule.head.predicate.clone(),
        readout,
        form,
        terms: program(&mixed),
        old_only: program(&control),
        signs,
    }
}
fn split(rows: &Rel) -> Tally {
    let of = |r: &Row| (r[..r.len() - 1].to_vec(), i64::from(r[r.len() - 1]));
    rows.iter().map(of).collect()
}
fn read(o: &Observed, t: &Tally) -> Rel {
    assert!(t.iter().all(|x| x.1 > 0), "a support below zero");
    match o.readout {
        Readout::Number => t
            .iter()
            .map(|(k, n)| [&k[..], &[*n as u32]].concat())
            .collect(),
        Readout::Present => t.iter().map(|x| x.0.clone()).collect(),
        // Sorted by key, then value: the first of a key is its least.
        Readout::Least => {
            let key = |r: &Row| r[..r.len() - 1].to_vec();
            t.chunk_by(|a, b| key(&a.0) == key(&b.0))
                .map(|g| g[0].0.clone())
                .collect()
        }
    }
}
/// The difference of a rule's linear form, and whether any term had a row.
fn difference(o: &Observed, p: &Ready, old: &State, new: &State) -> (Tally, bool) {
    let mut all = Vec::new();
    for ((n, a), (_, b)) in old.iter().zip(new) {
        all.push((format!("old_{n}"), a.clone()));
        all.push((format!("new_{n}"), b.clone()));
        all.push((format!("plus_{n}"), less(b, a)));
        all.push((format!("minus_{n}"), less(a, b)));
    }
    let given: Vec<_> = all.iter().map(|(n, r)| (n.clone(), r)).collect();
    let names: Vec<String> = o.signs.iter().map(|s| s.0.clone()).collect();
    let out = run(p, &given, &names);
    let hit = out.iter().any(|r| !r.1.is_empty());
    let signed = o
        .signs
        .iter()
        .flat_map(|(n, s)| split(at(&out, n)).into_iter().map(move |(k, v)| (k, v * s)));
    (add(signed.collect()), hit)
}

struct Rng(u64);
impl Rng {
    fn n(&mut self, n: u32) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % u64::from(n)) as u32
    }
}
const NODES: u32 = 7;
fn row(g: &mut Rng) -> Row {
    let u = g.n(NODES);
    vec![10 + g.n(4), u, (u + 1 + g.n(NODES - 1)) % NODES]
}
/// 1 to 4 rows in, or out, or both at once.
fn change(g: &mut Rng, s: &Rel, kind: &str) -> Rel {
    let mut t = s.clone();
    if kind != "insert" {
        for _ in 0..1 + g.n(4) {
            let k = g.n(t.len() as u32) as usize;
            if t.len() > 1 {
                t.remove(k);
            }
        }
    }
    if kind != "delete" {
        t.extend((0..1 + g.n(4)).map(|_| row(g)));
    }
    sorted(t)
}

fn main() {
    if std::env::args().nth(1).as_deref() == Some("track") {
        return track();
    }
    let rounds: u32 = std::env::args()
        .nth(1)
        .and_then(|a| a.parse().ok())
        .unwrap_or(3000);
    let show = std::env::args().nth(2).is_some();
    // s(F, U, V): file F says U refers to V. One rule per head, in order.
    let shapes = [
        ("self-join, counted", "w(V, count(F)) :- s(F, 0, A), s(G, A, V)."),
        ("hop chain, 3 hops", "w1(V, count(F)) :- s(F, 0, V).\nw2(V, sum(C)) :- w1(U, C), s(F, U, V).\nw3(V, sum(C)) :- w2(U, C), s(F, U, V)."),
        ("self-join as a set", "p(A) :- s(F, 0, A), s(G, A, 0)."),
        ("dedup, then count", "e(U, V) :- s(F, U, V).\nd(U, count(V)) :- e(U, V)."),
        ("negation of a changing set", "g(U) :- s(F, 0, U).\nn(U, V) :- s(F, U, V), not g(U)."),
        ("min", "m(V, min(F)) :- s(F, U, V)."),
    ];
    println!("| shape | change | changes | some head changed | guard silent | **silent but changed** | fired, nothing changed | of these, the form changed | **difference wrong** | wrong with OLD rows only |");
    println!("|---|---|---|---|---|---|---|---|---|---|");
    for (name, rules) in shapes {
        let src = format!("pred s(u32, u32, u32).\n{rules}");
        let whole = ready(src.clone());
        let parsed = parse_program(&src).unwrap();
        let heads: Vec<String> = parsed
            .rules
            .iter()
            .map(|r| r.head.predicate.clone())
            .collect();
        // Every head may change, so all relations count as changing.
        let changing: Vec<&str> = std::iter::once("s")
            .chain(heads.iter().map(String::as_str))
            .collect();
        let seen: Vec<Observed> = parsed.rules.iter().map(|r| observe(r, &changing)).collect();
        if show {
            seen.iter().for_each(|o| {
                println!(
                    "--- {name}: {} read as {:?}\n{}\n",
                    o.head, o.readout, o.terms.src
                )
            });
        }
        for kind in ["insert", "delete", "both"] {
            let mut g = Rng(0x9e37_79b9_7f4a_7c15);
            let c: [Cell<u32>; 7] = Default::default();
            let up = |i: usize, yes: bool| c[i].set(c[i].get() + u32::from(yes));
            for _ in 0..rounds {
                let n = 8 + g.n(12);
                let s = sorted((0..n).map(|_| row(&mut g)).collect());
                let t = change(&mut g, &s, kind);
                if s == t {
                    continue;
                }
                up(0, true);
                let full = |s: &Rel| run(&whole, &[("s".into(), s)], &heads);
                let (want_old, want_new) = (full(&s), full(&t));
                let mut old: State = vec![("s".into(), s)];
                let mut new: State = vec![("s".into(), t)];
                let (mut fired, mut moved, mut formed) = (false, false, false);
                let (mut wrong, mut control) = (false, false);
                for o in &seen {
                    let given: Vec<_> = old.iter().map(|(n, r)| (format!("old_{n}"), r)).collect();
                    let form = split(&run(&o.form, &given, &["form".into()])[0].1);
                    let before = read(o, &form);
                    assert_eq!(&before, at(&want_old, &o.head), "{}", o.form.src);
                    let (d, hit) = difference(o, &o.terms, &old, &new);
                    let (d_old, _) = difference(o, &o.old_only, &old, &new);
                    let after = add([form.clone(), d.clone()].concat());
                    let want = at(&want_new, &o.head);
                    let negative = after.iter().any(|x| x.1 < 0);
                    wrong |= negative || read(o, &after) != *want;
                    let c_after = add([form, d_old].concat());
                    control |= c_after.iter().any(|x| x.1 < 0) || read(o, &c_after) != *want;
                    fired |= hit;
                    formed |= !d.is_empty();
                    moved |= before != *want;
                    old.push((o.head.clone(), before));
                    new.push((o.head.clone(), want.clone()));
                }
                up(1, moved);
                up(2, !fired);
                up(3, !fired && moved);
                up(4, fired && !moved);
                up(5, fired && !moved && formed);
                up(6, wrong);
                CONTROL.with(|x| x.set(x.get() + u32::from(control)));
            }
            let c: Vec<u32> = c.iter().map(Cell::get).collect();
            println!(
                "| {name} | {kind} | {} | {} | {} | **{}** | {} | {} | **{}** | {} |",
                c[0],
                c[1],
                c[2],
                c[3],
                c[4],
                c[5],
                c[6],
                CONTROL.with(|x| x.replace(0))
            );
        }
    }
    recursion(rounds);
}
thread_local! { static CONTROL: Cell<u32> = const { Cell::new(0) }; }

/// A fixpoint: the guard is sound, a count of supports is not.
fn recursion(rounds: u32) {
    let whole = ready(
        "pred s(u32, u32, u32). pred r(u32).\nr(V) :- s(F, 0, V).\nr(V) :- r(U), s(F, U, V)."
            .into(),
    );
    let guard = ready("pred d(u32, u32, u32). pred old_r(u32). pred hit(u32).\nhit(1) :- d(F, 0, V).\nhit(1) :- d(F, U, V), old_r(U).".into());
    println!("\n| recursion (reach) | changes | changed | guard silent | **silent but changed** | rows a support count keeps alive wrongly |\n|---|---|---|---|---|---|");
    for kind in ["insert", "delete", "both"] {
        let mut g = Rng(0x9e37_79b9_7f4a_7c15);
        let (mut n, mut moved, mut silent, mut bad, mut alive) = (0, 0, 0, 0, 0);
        for _ in 0..rounds {
            let rows = 8 + g.n(12);
            let s = sorted((0..rows).map(|_| row(&mut g)).collect());
            let t = change(&mut g, &s, kind);
            if s == t {
                continue;
            }
            let reach = |s: &Rel| run(&whole, &[("s".into(), s)], &["r".into()]).remove(0).1;
            let (a, b) = (reach(&s), reach(&t));
            let d = sorted([less(&s, &t), less(&t, &s)].concat());
            let hit = !run(
                &guard,
                &[("d".into(), &d), ("old_r".into(), &a)],
                &["hit".into()],
            )[0]
            .1
            .is_empty();
            n += 1;
            moved += u32::from(a != b);
            silent += u32::from(!hit);
            bad += u32::from(!hit && a != b);
            // Drop a node only when no support is left, starting from the old answer.
            let mut kept = a.clone();
            loop {
                let from = |u: u32| u == 0 || kept.contains(&vec![u]);
                let next: Rel = kept
                    .iter()
                    .filter(|v| t.iter().any(|x| x[2] == v[0] && from(x[1])))
                    .cloned()
                    .collect();
                if next == kept {
                    break;
                }
                kept = next;
            }
            alive += u32::from(!less(&kept, &b).is_empty());
        }
        println!("| {kind} | {n} | {moved} | {silent} | **{bad}** | {alive} |");
    }
}

/// A moving ring as three relations: where the observer is (T, C), which cells
/// a centre takes in (C, X), and the field (X, N). Every relation may change.
/// The joined rows are the body of the rule and are never a relation.
fn track() {
    const SIDE: u32 = 6;
    let cell = |x: u32, y: u32| 40 + SIDE * x + y;
    let centre = |x: u32, y: u32| 100 + SIDE * x + y;
    let decl = "pred track(u32, u32). pred near(u32, u32). pred val(u32, u32).\n";
    let body = "track(T, C), near(C, X), val(X, N).";
    let total = format!("{decl}load(T, sum(N)) :- {body}");
    let number = format!("{decl}load(T, count(N)) :- {body}");
    let names = ["track", "near", "val"];
    let seen = |src: &str| observe(&parse_program(src).unwrap().rules[0], &names);
    let (sum, count) = (seen(&total), seen(&number));
    println!("{}\n", sum.terms.src);
    let whole = ready(total);
    println!("| what changes | changes | answer changed | guard silent | silent but changed | wrong from sum and count | wrong from the sum alone |");
    println!("|---|---|---|---|---|---|---|");
    for (what, which) in [
        ("the observer", 1),
        ("ring membership", 2),
        ("the field", 4),
        ("all three at once", 7),
    ] {
        let mut g = Rng(0x9e37_79b9_7f4a_7c15);
        let mut n = [0u32; 6];
        for _ in 0..1500 {
            let mut old: State = names.iter().map(|x| (x.to_string(), Rel::new())).collect();
            for t in 0..5 {
                old[0].1.push(vec![t, centre(1 + g.n(4), 1 + g.n(4))]);
            }
            for x in 0..SIDE {
                for y in 0..SIDE {
                    for (i, j) in [
                        (0, 1),
                        (0, 5),
                        (1, 0),
                        (5, 0),
                        (1, 1),
                        (5, 5),
                        (1, 5),
                        (5, 1),
                    ] {
                        // The eight neighbours, on a torus.
                        old[1]
                            .1
                            .push(vec![centre(x, y), cell((x + i) % SIDE, (y + j) % SIDE)]);
                    }
                    // Many cells are calm: a zero is a value, not an absence.
                    old[2]
                        .1
                        .push(vec![cell(x, y), if g.n(3) < 2 { 0 } else { 1 + g.n(9) }]);
                }
            }
            old.iter_mut()
                .for_each(|r| r.1 = sorted(std::mem::take(&mut r.1)));
            let mut new = old.clone();
            if which & 1 > 0 {
                // One step of the observer, and at times a step it loses.
                let k = g.n(5) as usize;
                if g.n(4) == 0 {
                    new[0].1.remove(k);
                } else {
                    new[0].1[k][1] = centre(1 + g.n(4), 1 + g.n(4));
                }
            }
            if which & 2 > 0 {
                let c = old[0].1[g.n(5) as usize][1];
                let all = g.n(4) == 0;
                let mut gone = false;
                new[1].1.retain(|r| {
                    let cut = r[0] == c && (all || !gone);
                    gone |= cut;
                    !cut
                });
                if !all {
                    new[1].1.push(vec![c, cell(g.n(SIDE), g.n(SIDE))]);
                }
            }
            if which & 4 > 0 {
                for _ in 0..2 {
                    let k = g.n(SIDE * SIDE) as usize;
                    new[2].1[k][1] = g.n(3);
                }
            }
            new.iter_mut()
                .for_each(|r| r.1 = sorted(std::mem::take(&mut r.1)));
            if old == new {
                continue;
            }
            n[0] += 1;
            let full = |s: &State| {
                let given: Vec<_> = s.iter().map(|(n, r)| (n.clone(), r)).collect();
                run(&whole, &given, &["load".into()]).remove(0).1
            };
            let (before, want) = (full(&old), full(&new));
            let next = |o: &Observed| {
                let given: Vec<_> = old.iter().map(|(n, r)| (format!("old_{n}"), r)).collect();
                let form = split(&run(&o.form, &given, &["form".into()])[0].1);
                let (d, hit) = difference(o, &o.terms, &old, &new);
                (add([form, d].concat()), hit)
            };
            let ((s, hit), (c, _)) = (next(&sum), next(&count));
            let of = |k: &Row| s.iter().find(|x| x.0 == *k).map_or(0, |x| x.1 as u32);
            let both: Rel = c.iter().map(|(k, _)| vec![k[0], of(k)]).collect();
            n[1] += u32::from(before != want);
            n[2] += u32::from(!hit);
            n[3] += u32::from(!hit && before != want);
            n[4] += u32::from(both != want);
            n[5] += u32::from(read(&sum, &s) != want);
        }
        println!(
            "| {what} | {} | {} | {} | {} | {} | {} |",
            n[0], n[1], n[2], n[3], n[4], n[5]
        );
    }
}
