//! Can a consumer state its own invalidation condition? A guard program is
//! written from the consumer's XLOG rules, once, and run on the cube beside it.
//!
//! For every rule and every atom over a changed relation:
//!     hit :- changed(atom), the rest of the rule's body.
//! `changed` holds the rows whose image under the rule changed. A rule whose
//! head counts or sums sees every row; any other rule is a set, and sees a row
//! only through the variables used elsewhere in it.
//! Research scratch, in no repository.
use xlog_core::ScalarType::{self, U32};
use xlog_cube::CubeExecutor;
use xlog_ir::{ConstValue, ExecutionPlan};
use xlog_logic::ast::{AggOp, CompOp};
use xlog_logic::{parse_program, BodyLiteral, Compiler, Rule, Term};

const ROUNDS: u32 = 20_000;
/// Distinct rows, sorted.
type Rel = Vec<Vec<u32>>;
/// Relations by name, sorted by name.
type State = Vec<(String, Rel)>;
fn sorted<T: Ord>(mut r: Vec<T>) -> Vec<T> {
    r.sort_unstable();
    r.dedup();
    r
}
fn of<'a, T>(s: &'a [(String, T)], n: &str) -> &'a T {
    &s.iter().find(|x| x.0 == n).unwrap().1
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
    let types = c
        .schemas()
        .iter()
        .map(|(n, s)| (n.clone(), s.columns.iter().map(|c| c.1).collect()))
        .collect();
    Ready {
        src,
        plan,
        ids,
        types,
    }
}
fn run(p: &Ready, given: &State, want: &[String]) -> State {
    let mut ex = CubeExecutor::new();
    for (i, n) in &p.ids {
        ex.register_relation(*i, n);
    }
    for (n, t) in &p.types {
        ex.declare(n, t);
    }
    for (n, rows) in given {
        let Some((_, t)) = p.types.iter().find(|(m, _)| m == n) else {
            continue;
        };
        let rows: Vec<Vec<ConstValue>> = rows
            .iter()
            .map(|r| {
                r.iter()
                    .zip(t)
                    .map(|(&v, t)| match t {
                        U32 => ConstValue::U32(v),
                        ScalarType::U64 => ConstValue::U64(v.into()),
                        t => panic!("{t:?}"),
                    })
                    .collect()
            })
            .collect();
        let rows: Vec<&[ConstValue]> = rows.iter().map(Vec::as_slice).collect();
        ex.put_values(n, t, &rows).expect("rows");
    }
    let r = ex.execute_plan(&p.plan).expect("plan");
    assert!(r.refused.is_empty(), "{:?}\n{}", r.refused, p.src);
    want.iter()
        .map(|w| (w.clone(), sorted(ex.relation(w).unwrap_or_default())))
        .collect()
}
fn term(t: &Term) -> String {
    match t {
        Term::Variable(v) => v.clone(),
        Term::Integer(n) => n.to_string(),
        Term::Anonymous => "_".into(),
        t => panic!("{t:?}"),
    }
}
fn vars(l: &BodyLiteral) -> Vec<String> {
    let v = |t: &Term| match t {
        Term::Variable(v) => Some(v.clone()),
        _ => None,
    };
    match l {
        BodyLiteral::Positive(a) | BodyLiteral::Negated(a) => {
            a.terms.iter().filter_map(v).collect()
        }
        BodyLiteral::Comparison(c) => [&c.left, &c.right].into_iter().filter_map(v).collect(),
        l => panic!("{l:?}"),
    }
}
fn counts(r: &Rule) -> bool {
    r.head
        .terms
        .iter()
        .any(|t| matches!(t, Term::Aggregate(a) if !matches!(a.op, AggOp::Min | AggOp::Max)))
}
/// How one changed relation is seen by one atom.
struct Seen {
    base: String,
    delta: String,
    terms: Vec<Term>,
    keep: Vec<usize>,
}
#[derive(Clone, Copy, PartialEq)]
enum Rest {
    Old,
    OldOrNew,
}
struct Guard {
    program: Ready,
    seen: Vec<Seen>,
}
/// The guard of `rules` when the relations `changing` change. `as_set` reads a
/// counting rule as a set, which is the wrong consumer.
fn guard(
    rules: &[&Rule],
    changing: &[&str],
    types: &[(String, usize)],
    rest: Rest,
    as_set: bool,
) -> Guard {
    let (mut seen, mut text) = (Vec::new(), String::new());
    for r in rules {
        for (at, l) in r.body.iter().enumerate() {
            let a = match l {
                BodyLiteral::Positive(a) | BodyLiteral::Negated(a) => a,
                _ => continue,
            };
            if !changing.contains(&a.predicate.as_str()) {
                continue;
            }
            let mut used: Vec<String> = r
                .body
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != at)
                .flat_map(|(_, l)| vars(l))
                .collect();
            for t in &r.head.terms {
                match t {
                    Term::Variable(v) => used.push(v.clone()),
                    Term::Aggregate(x) => used.push(x.variable.clone()),
                    _ => {}
                }
            }
            let whole = counts(r) && !as_set;
            let keep: Vec<usize> = (0..a.terms.len())
                .filter(|&i| {
                    whole
                        || matches!(&a.terms[i], Term::Variable(v) if used.contains(v))
                        || matches!(a.terms[i], Term::Integer(_))
                })
                .collect();
            let delta = format!("d{}", seen.len());
            let mut body = vec![format!(
                "{delta}({})",
                keep.iter()
                    .map(|&i| term(&a.terms[i]))
                    .collect::<Vec<_>>()
                    .join(", ")
            )];
            for (i, l) in r.body.iter().enumerate() {
                if i == at {
                    continue;
                }
                match l {
                    BodyLiteral::Positive(b) => {
                        let which =
                            if changing.contains(&b.predicate.as_str()) && rest == Rest::OldOrNew {
                                "either_"
                            } else {
                                "old_"
                            };
                        body.push(format!(
                            "{which}{}({})",
                            b.predicate,
                            b.terms.iter().map(term).collect::<Vec<_>>().join(", ")
                        ));
                    }
                    BodyLiteral::Negated(b) if !changing.contains(&b.predicate.as_str()) => body
                        .push(format!(
                            "not old_{}({})",
                            b.predicate,
                            b.terms.iter().map(term).collect::<Vec<_>>().join(", ")
                        )),
                    BodyLiteral::Negated(_) => {}
                    BodyLiteral::Comparison(c) => {
                        let op = match c.op {
                            CompOp::Eq => "=",
                            CompOp::Ne => "!=",
                            CompOp::Lt => "<",
                            CompOp::Le => "<=",
                            CompOp::Gt => ">",
                            CompOp::Ge => ">=",
                        };
                        body.push(format!("{} {op} {}", term(&c.left), term(&c.right)))
                    }
                    l => panic!("{l:?}"),
                }
            }
            text += &format!("hit(1) :- {}.\n", body.join(", "));
            seen.push(Seen {
                base: a.predicate.clone(),
                delta,
                terms: a.terms.clone(),
                keep,
            });
        }
    }
    let mut decl = String::from("pred hit(u32).\n");
    for (n, w) in types {
        for p in ["old_", "either_"] {
            if text.contains(&format!("{p}{n}(")) {
                decl += &format!("pred {p}{n}({}).\n", vec!["u32"; *w].join(", "))
            }
        }
    }
    for s in &seen {
        decl += &format!(
            "pred {}({}).\n",
            s.delta,
            vec!["u32"; s.keep.len()].join(", ")
        )
    }
    Guard {
        program: ready(decl + &text),
        seen,
    }
}
fn matches(terms: &[Term], row: &[u32]) -> bool {
    let mut b: Vec<(&str, u32)> = Vec::new();
    terms.iter().zip(row).all(|(t, &v)| match t {
        Term::Integer(n) => *n == i128::from(v),
        Term::Variable(x) => match b.iter().find(|y| y.0 == x) {
            Some(y) => y.1 == v,
            None => {
                b.push((x, v));
                true
            }
        },
        _ => true,
    })
}
fn fires(g: &Guard, old: &State, new: &State) -> bool {
    let mut given = State::new();
    for (n, r) in old {
        given.push((format!("old_{n}"), r.clone()));
        given.push((
            format!("either_{n}"),
            sorted([r.clone(), of(new, n).clone()].concat()),
        ));
    }
    let mut any = false;
    for s in &g.seen {
        let image = |r: &Rel| -> Rel {
            sorted(
                r.iter()
                    .filter(|x| matches(&s.terms, x))
                    .map(|x| s.keep.iter().map(|&i| x[i]).collect())
                    .collect(),
            )
        };
        let (x, y) = (image(of(old, &s.base)), image(of(new, &s.base)));
        let d: Rel = sorted(
            x.iter()
                .filter(|r| !y.contains(r))
                .chain(y.iter().filter(|r| !x.contains(r)))
                .cloned()
                .collect(),
        );
        any |= !d.is_empty();
        given.push((s.delta.clone(), d));
    }
    any && !run(&g.program, &given, &["hit".into()])[0].1.is_empty()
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

fn main() {
    // s(F, U, V): file F says U refers to V. Rules stand in strata, one per line.
    let decl = "pred s(u32, u32, u32).\n";
    let consumers: &[(&str, &str, &[&[&str]])] = &[
        ("reach from 0", "pred r(u32).\nr(V) :- s(_, 0, V).\nr(V) :- r(U), s(_, U, V).", &[&["r"]]),
        ("walks, 3 hops, kept hop by hop", "w1(V, count(F)) :- s(F, 0, V).\nw2(V, sum(C)) :- w1(U, C), s(F, U, V).\nw3(V, sum(C)) :- w2(U, C), s(F, U, V).", &[&["w1"], &["w2"], &["w3"]]),
        ("walks, 2 hops, one rule", "w(V, count(F)) :- s(F, 0, A), s(G, A, V).", &[&["w"]]),
        ("a 2-cycle through 0", "pred t(u32).\nt(A) :- s(_, 0, A), s(_, A, 0).", &[&["t"]]),
        ("files speaking for a reachable node", "pred r(u32).\npred f(u32).\nr(V) :- s(_, 0, V).\nr(V) :- r(U), s(_, U, V).\nf(F) :- r(U), s(F, U, _).", &[&["r"], &["f"]]),
        ("first file per reachable target", "pred r(u32).\nr(V) :- s(_, 0, V).\nr(V) :- r(U), s(_, U, V).\nm(V, min(F)) :- r(U), s(F, U, V).", &[&["r"], &["m"]]),
        ("nodes that refer out but are unreachable", "pred r(u32).\npred n(u32, u32).\nr(V) :- s(_, 0, V).\nr(V) :- r(U), s(_, U, V).\nn(U, V) :- s(_, U, V), not r(U).", &[&["r"], &["n"]]),
        ("number of distinct edges leaving reach", "pred r(u32).\npred e(u32, u32).\nr(V) :- s(_, 0, V).\nr(V) :- r(U), s(_, U, V).\ne(U, V) :- s(_, U, V).\nd(U, count(V)) :- r(U), e(U, V).", &[&["r"], &["e"], &["d"]]),
    ];
    let shown = std::env::args().nth(1).is_some();
    println!(
        "{:42} {:>5} {:>6} {:>6} {:>6} {:>6} {:>7} {:>7}",
        "consumer (20000 changes each)",
        "chg%",
        "hit%",
        "MISS",
        "as set",
        "old",
        "cut-hit",
        "cutMISS"
    );
    for (name, src, strata) in consumers {
        let whole = ready(format!("{decl}{src}"));
        let parsed = parse_program(&whole.src).unwrap();
        let rules: Vec<&Rule> = parsed.rules.iter().collect();
        let types: Vec<(String, usize)> = sorted(
            rules
                .iter()
                .map(|r| (r.head.predicate.clone(), r.head.terms.len()))
                .chain([("s".into(), 3)])
                .collect(),
        );
        let heads: Vec<String> = types
            .iter()
            .map(|t| t.0.clone())
            .filter(|k| k != "s")
            .collect();
        let last = strata.last().unwrap()[0];
        let sound = guard(&rules, &["s"], &types, Rest::OldOrNew, false);
        let set = guard(&rules, &["s"], &types, Rest::OldOrNew, true);
        let old_only = guard(&rules, &["s"], &types, Rest::Old, false);
        if shown {
            println!("--- {name}\n{}", sound.program.src);
        }
        // Early cut: a stratum's guard asks about what it reads, changed or not.
        let mut cut: Vec<((usize, Vec<String>), Guard)> = Vec::new();
        let mut g = Rng(0x9e37_79b9_7f4a_7c15);
        let mut n = [0u32; 7];
        for _ in 0..ROUNDS {
            let (nodes, files, rows) = (9, 5, 6 + g.n(14));
            let row = |g: &mut Rng| {
                let u = g.n(nodes);
                let v = (u + 1 + g.n(nodes - 1)) % nodes;
                vec![10 + g.n(files), u, v]
            };
            let old: Rel = sorted((0..rows).map(|_| row(&mut g)).collect());
            let mut new = old.clone();
            for _ in 0..1 + g.n(3) {
                if g.n(2) == 0 {
                    let k = g.n(new.len() as u32) as usize;
                    let x = new.iter().nth(k).unwrap().clone();
                    if new.len() > 1 {
                        new.retain(|y| *y != x);
                    }
                } else if g.n(2) == 0 {
                    let k = g.n(new.len() as u32) as usize;
                    let mut x = new.iter().nth(k).unwrap().clone();
                    x[0] = 10 + g.n(files);
                    new.push(x);
                } else {
                    let x = row(&mut g);
                    if g.n(3) == 0 {
                        let mut y = row(&mut g);
                        if y[2] != x[2] {
                            y[1] = x[2];
                            new.push(y);
                        }
                    }
                    new.push(x);
                }
                new = sorted(new);
            }
            if new == old {
                n[0] += 1;
                continue;
            }
            let state = |s: &Rel| {
                let given = vec![("s".to_string(), s.clone())];
                let mut r = run(&whole, &given, &heads);
                r.extend(given);
                r
            };
            let (a, b) = (state(&old), state(&new));
            let any = heads.iter().any(|h| of(&a, h) != of(&b, h));
            let hit = fires(&sound, &a, &b);
            n[1] += u32::from(any);
            n[2] += u32::from(hit);
            n[3] += u32::from(any && !hit);
            n[4] += u32::from(any && !fires(&set, &a, &b));
            n[5] += u32::from(any && !fires(&old_only, &a, &b));
            // The strata in order; one that is not hit keeps its rows.
            let mut moved: Vec<String> = vec!["s".into()];
            let mut wrong = false;
            let mut last_hit = false;
            for (at, st) in strata.iter().enumerate() {
                let own: Vec<&Rule> = rules
                    .iter()
                    .filter(|r| st.contains(&r.head.predicate.as_str()))
                    .copied()
                    .collect();
                let c: Vec<&str> = moved.iter().map(String::as_str).collect();
                let k = cut
                    .iter()
                    .position(|x| x.0 .0 == at && x.0 .1 == moved)
                    .unwrap_or_else(|| {
                        cut.push((
                            (at, moved.clone()),
                            guard(&own, &c, &types, Rest::OldOrNew, false),
                        ));
                        cut.len() - 1
                    });
                let gd = &cut[k].1;
                let h = !gd.seen.is_empty() && fires(gd, &a, &b);
                let really = st.iter().any(|p| of(&a, p) != of(&b, p));
                wrong |= really && !h;
                if really {
                    moved.extend(st.iter().map(|s| s.to_string()))
                }
                if st.contains(&last) {
                    last_hit = h
                }
            }
            n[6] += u32::from(wrong);
            n[0] += 0;
            LAST.with(|l| {
                if last_hit {
                    l.set(l.get() + 1)
                }
            });
            FINAL.with(|l| {
                if of(&a, last) != of(&b, last) {
                    l.set(l.get() + 1)
                }
            });
        }
        let total = f64::from(ROUNDS - n[0]) / 100.0;
        println!(
            "{name:42} {:5.1} {:6.1} {:6} {:6} {:6} {:7.1} {:7}   final head changed {:.1}",
            f64::from(n[1]) / total,
            f64::from(n[2]) / total,
            n[3],
            n[4],
            n[5],
            f64::from(LAST.with(|l| l.replace(0))) / total,
            n[6],
            f64::from(FINAL.with(|l| l.replace(0))) / total
        );
    }
}
thread_local! { static LAST: std::cell::Cell<u32> = const { std::cell::Cell::new(0) }; static FINAL: std::cell::Cell<u32> = const { std::cell::Cell::new(0) }; }
