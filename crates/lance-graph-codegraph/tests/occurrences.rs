//! The row walk against implementations that share nothing with it: Graphify's
//! own `affected_nodes` and NetworkX's shortest paths (recorded by
//! `tests/data/graphify/make.py`), the cube's closure, and a plain
//! gather/scatter fold over the same lanes.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use lance_graph_codegraph::occurrences::{
    bits, Binding, Dir, Occurrences, WalkRefusal, WalkSpace, NO_ROW, UNREACHED,
};
use lance_graph_codegraph::Codegraph;
use ndarray::simd::{
    mask_andnot_assign, mask_gather_u32_under, mask_or_assign, mask_scatter_or_u32,
};

/// Graphify's default `affected` relations, as far as the fixture has them.
const DEPENDS: [&str; 6] = [
    "CALLS_NAMED",
    "REFERENCES_NAMED",
    "IMPORTS",
    "IMPORTS_FROM",
    "INHERITS",
    "USES",
];

fn data(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(name)
}

fn shop() -> Codegraph {
    Codegraph::open(&data("graphify")).expect("open")
}

fn id(g: &Occurrences<'_>, name: &str) -> u32 {
    g.id(&format!("shop::{name}")).expect("symbol")
}

/// Names with a step or a length, sorted by name.
type Found = Vec<(String, u16)>;

/// `kind TAB symbol TAB name@n,..` lines of `expected.tsv`.
fn expected(kind: &str) -> Vec<(String, Found)> {
    let text = fs::read_to_string(data("graphify").join("expected.tsv")).expect("expected");
    let rows: Vec<_> = text
        .lines()
        .filter_map(|l| {
            let mut f = l.split('\t');
            (f.next() == Some(kind)).then(|| {
                let name = f.next().expect("symbol").to_string();
                let hits = f.next().expect("hits").split(',').filter(|h| !h.is_empty());
                let hits = hits.map(|h| {
                    let (n, at) = h.rsplit_once('@').expect("name@n");
                    (n.to_string(), at.parse().expect("number"))
                });
                let mut hits: Found = hits.collect();
                hits.sort();
                (name, hits)
            })
        })
        .collect();
    assert!(rows.len() > 10, "anti-vacuity: {}", rows.len());
    rows
}

/// What the walk reached after its seeds, with the step.
fn reached(g: &Occurrences<'_>, sp: &WalkSpace) -> Found {
    let mut out: Found = bits(sp.reached())
        .filter(|&s| sp.hop()[s] != 0)
        .map(|s| {
            let name = g.name(s as u32).strip_prefix("shop::").expect("namespace");
            (name.to_string(), sp.hop()[s])
        })
        .collect();
    out.sort();
    out
}

#[test]
fn the_dependents_are_those_graphify_finds() {
    let store = shop();
    let g = store.occurrences();
    let members = g.bind(&["CONTAINS", "METHOD"], Dir::Forward, |_| true);
    let users = g.bind(&DEPENDS, Dir::Backward, |_| true);
    let (mut inner, mut sp) = (g.space(), g.space());
    let mut non_empty = 0;
    for (name, want) in expected("affected") {
        // A class or file is asked about together with its members.
        g.walk(&g.seed(&[id(&g, &name)]), &members, u16::MAX, &mut inner)
            .expect("members");
        g.walk(inner.reached(), &users, 2, &mut sp).expect("walk");
        assert_eq!(reached(&g, &sp), want, "{name}");
        non_empty += usize::from(!want.is_empty());
    }
    assert!(non_empty > 5, "anti-vacuity: {non_empty}");
}

#[test]
fn a_path_is_as_short_as_networkx_finds_and_every_step_is_a_row() {
    let store = shop();
    let g = store.occurrences();
    let uses = g.bind(&DEPENDS, Dir::Forward, |_| true);
    let mut sp = g.space();
    let all = expected("paths");
    let mut found = 0;
    for (from, want) in &all {
        for (to, _) in &all {
            let (a, b) = (id(&g, from), id(&g, to));
            let path = g.path(a, b, &uses, &mut sp).expect("path");
            let steps = path.as_ref().map(|p| p.len() as u16);
            assert_eq!(
                steps,
                want.iter().find(|w| w.0 == *to).map(|w| w.1),
                "{from} -> {to}"
            );
            let mut at = a;
            for &row in path.iter().flatten() {
                assert_eq!(g.lanes().subject[row as usize], at);
                assert!(DEPENDS.contains(&g.predicate(row as usize)));
                at = g.lanes().object[row as usize];
                found += 1;
            }
            assert!(path.is_none() || at == b);
        }
    }
    assert_eq!(found, 18, "every step of every path");
}

/// `close` contains `settle` and calls it on two lines. A graph with one edge per
/// pair keeps the containment and reports no caller.
#[test]
fn two_call_sites_are_one_caller_and_two_rows() {
    let store = shop();
    let g = store.occurrences();
    let calls = g.bind(&["CALLS_NAMED"], Dir::Backward, |_| true);
    let settle = id(&g, "shop_shop_close_settle");
    let mut sp = g.space();
    let st = g
        .walk(&g.seed(&[settle]), &calls, 1, &mut sp)
        .expect("walk");
    assert_eq!((st.reached - 1, st.fired), (1, 2));
    assert_eq!(calls.rows_of(settle).len(), 2);
    let sites: Vec<u32> = bits(sp.fired()).map(|r| g.lanes().start[r]).collect();
    assert_eq!(sites.len(), 2);
    assert_ne!(sites[0], sites[1]);
}

/// The graded queries read compiler predicates only. They say nothing about a
/// caller matched by name, and no grade carries it: this is where to ask.
#[test]
fn a_name_matched_caller_is_outside_the_graded_masks() {
    let mut cg = Codegraph::open(&data("graphify")).expect("open");
    let p = cg.pos("shop::store_total").expect("position");
    let calls = cg.callers(p).expect("callers");
    let graded = [
        calls.graded.confirmed,
        calls.graded.possible,
        calls.graded.unknown,
    ];
    assert!(graded.iter().flatten().all(|&w| w == 0));
    let g = cg.occurrences();
    let named = g.bind(&["CALLS_NAMED"], Dir::Backward, |_| true);
    assert_eq!(named.rows_of(id(&g, "store_total")).len(), 4);
}

#[test]
fn a_grade_can_be_left_out() {
    let store = shop();
    let g = store.occurrences();
    let seed = g.seed(&[id(&g, "shop_shop_close_settle")]);
    let mut sp = g.space();
    let mut ask = |keep: fn(&str) -> bool| {
        let b = g.bind(&["CALLS_NAMED"], Dir::Backward, keep);
        g.walk(&seed, &b, u16::MAX, &mut sp).expect("walk");
        reached(&g, &sp)
            .into_iter()
            .map(|(n, _)| n)
            .collect::<Vec<_>>()
    };
    assert_eq!(ask(|_| true), ["shop_run", "shop_shop_close"]);
    assert_eq!(ask(|g| g.ends_with("+EXTRACTED")), ["shop_shop_close"]);
    assert!(ask(|_| false).is_empty());
}

/// Over compiler calls without a depth the walk is the cube's closure.
#[test]
fn without_a_depth_it_is_the_confirmed_impact() {
    let cg = Codegraph::open(&data("mixed")).expect("open");
    let g = cg.occurrences();
    let calls = g.bind(&["CALLS_RESOLVED"], Dir::Backward, |_| true);
    assert!(!calls.is_empty());
    let mut sp = g.space();
    let (mut p, mut non_empty) = (0, 0);
    while let Some(name) = cg.symbol(p) {
        let s = cg.id_of(p).expect("id");
        g.walk(&g.seed(&[s]), &calls, u16::MAX, &mut sp)
            .expect("walk");
        // `edge+` holds the start only when a row leads back to it.
        let back = calls
            .each_row_of(s)
            .chain(bits(sp.fired()).map(|r| r as u32))
            .any(|r| g.lanes().subject[r as usize] == s);
        let mut mine = vec![0u64; cg.words()];
        for r in bits(sp.reached()).filter(|&r| r != s as usize || back) {
            if let Some(q) = cg.pos(g.name(r as u32)) {
                mine[q as usize / 64] |= 1 << (q % 64);
            }
        }
        for (m, f) in mine.iter_mut().zip(cg.fns()) {
            *m &= f;
        }
        let want = cg.impact(p).expect("impact").confirmed;
        assert_eq!(mine, want, "{name}");
        non_empty += usize::from(want.iter().any(|&w| w != 0));
        p += 1;
    }
    assert!(non_empty > 3, "anti-vacuity: {non_empty}");
}

/// The same walk as two folds per step over the whole lanes, with no table.
fn fold(g: &Occurrences<'_>, seed: &[u64], over: &[u64], depth: u16) -> (Vec<u64>, Vec<u64>) {
    let n = seed.len() * 64;
    let (mut reached, mut frontier) = (seed.to_vec(), seed.to_vec());
    let (mut fired, mut hit) = (vec![0; over.len()], vec![0; over.len()]);
    for _ in 0..depth {
        mask_gather_u32_under(&frontier, n, &g.lanes().object, over, &mut hit);
        mask_or_assign(&mut fired, &hit);
        frontier.fill(0);
        mask_scatter_or_u32(&hit, &g.lanes().subject, &mut frontier, n);
        mask_andnot_assign(&mut frontier, &reached);
        mask_or_assign(&mut reached, &frontier);
    }
    (reached, fired)
}

#[test]
fn the_table_changes_the_cost_and_not_the_answer() {
    let store = shop();
    let g = store.occurrences();
    let users = g.bind(&DEPENDS, Dir::Backward, |_| true);
    let mut over = vec![0u64; g.row_words()];
    for r in (0..g.lanes().len()).filter(|&r| DEPENDS.contains(&g.predicate(r))) {
        over[r / 64] |= 1 << (r % 64);
    }
    let mut sp = g.space();
    for depth in 0..5 {
        for (name, _) in expected("affected") {
            let seed = g.seed(&[id(&g, &name)]);
            g.walk(&seed, &users, depth, &mut sp).expect("walk");
            let (reached, fired) = fold(&g, &seed, &over, depth);
            assert_eq!(sp.reached(), reached, "{name} {depth}");
            assert_eq!(sp.fired(), fired, "{name} {depth}");
        }
    }
}

#[test]
fn a_used_space_answers_like_a_fresh_one() {
    let store = shop();
    let g = store.occurrences();
    let users = g.bind(&DEPENDS, Dir::Backward, |_| true);
    let mut used = g.space();
    for (name, _) in expected("affected") {
        let seed = g.seed(&[id(&g, &name)]);
        let mut fresh = g.space();
        let a = g.walk(&seed, &users, 9, &mut used).expect("walk");
        let b = g.walk(&seed, &users, 9, &mut fresh).expect("walk");
        assert_eq!(a, b);
        assert_eq!(
            (used.reached(), used.hop(), used.via(), used.fired()),
            (fresh.reached(), fresh.hop(), fresh.via(), fresh.fired()),
            "{name}"
        );
    }
    g.walk(&g.seed(&[]), &users, 9, &mut used).expect("walk");
    assert!(used.hop().iter().all(|&h| h == UNREACHED));
    assert!(used.via().iter().all(|&v| v == NO_ROW));
}

#[test]
fn what_belongs_to_another_store_is_refused() {
    let (store, other) = (shop(), Codegraph::open(&data("mixed")).expect("open"));
    let (g, o) = (store.occurrences(), other.occurrences());
    fn bind<'a>(g: &Occurrences<'a>) -> Binding<'a> {
        g.bind(&["DEFINES"], Dir::Forward, |_| true)
    }
    let (ours, theirs) = (bind(&g), bind(&o));
    let (seed, mut sp) = (g.seed(&[0]), g.space());
    assert_eq!(
        g.walk(&seed, &ours, 1, &mut o.space()),
        Err(WalkRefusal::Space)
    );
    assert_eq!(
        g.walk(&seed, &theirs, 1, &mut sp),
        Err(WalkRefusal::Binding)
    );
    // The same rows opened twice are two stores: equal sizes do not vouch for a table.
    let twin = shop();
    assert_eq!(
        g.walk(&seed, &bind(&twin.occurrences()), 1, &mut sp),
        Err(WalkRefusal::Binding)
    );
    let mut past = seed.clone();
    *past.last_mut().expect("word") |= 1 << 63;
    assert!(!g.space().hop().len().is_multiple_of(64));
    for bad in [&past[..], &seed[1..]] {
        assert_eq!(g.walk(bad, &ours, 1, &mut sp), Err(WalkRefusal::Seed));
    }
    assert!(g.walk(&seed, &ours, 1, &mut sp).is_ok());
}

/// More symbols than one page of positions holds.
#[test]
fn a_store_past_one_page_is_walked_the_same() {
    let dir = std::env::temp_dir().join(format!("cg_occ_{}", std::process::id()));
    fs::create_dir_all(&dir).expect("dir");
    let n = 70_000;
    let mut text =
        String::from("#version 2\n#schema predicate\tsubject\tobject\tgrade\tfile\tstart\tend\n");
    for i in 0..n {
        writeln!(text, "DEFINES\tw::f{i}\tw::f{i}\tAST\t-\t-\t-").expect("row");
        if i % 1000 != 0 {
            let to = i - 1;
            writeln!(
                text,
                "CALLS_NAMED\tw::f{i}\tw::f{to}\tAST+EXTRACTED\t-\t-\t-"
            )
            .expect("row");
        }
    }
    fs::write(dir.join("w.rows.tsv"), text).expect("write");
    let store = Codegraph::open(&dir).expect("open");
    fs::remove_dir_all(&dir).expect("clean");
    assert!(store.words() * 64 > 1 << 16);
    let g = store.occurrences();
    let calls = g.bind(&["CALLS_NAMED"], Dir::Backward, |_| true);
    let mut sp = g.space();
    let start = g.seed(&[g.id("w::f69000").expect("id")]);
    let st = g.walk(&start, &calls, u16::MAX, &mut sp).expect("walk");
    assert_eq!((st.reached, st.fired, st.steps), (1000, 999, 1000));
    // The same answer as positions, across the page boundary at 65,536.
    let at: Vec<usize> = bits(&store.positions_of(sp.reached())).collect();
    assert_eq!(at.len(), 1000);
    for p in at {
        let name = store.symbol(p as u32).expect("symbol");
        assert_eq!(sp.hop()[g.id(name).expect("id") as usize] as usize, {
            let i: usize = name[4..].parse().expect("number");
            i - 69_000
        });
    }
    let low = g.seed(&[g.id("w::f65000").expect("id")]);
    g.walk(&low, &calls, u16::MAX, &mut sp).expect("walk");
    let at: Vec<usize> = bits(&store.positions_of(sp.reached())).collect();
    assert!(
        at[0] < 1 << 16 && *at.last().expect("one") >= 1 << 16,
        "crosses"
    );
}

/// A store in a fresh directory, from rows of `predicate subject object grade`.
fn written(tag: &str, crates: &[(&str, &[[&str; 4]])]) -> (PathBuf, Codegraph) {
    let dir = std::env::temp_dir().join(format!("cg_occ_{tag}_{}", std::process::id()));
    fs::create_dir_all(&dir).expect("dir");
    write_rows(&dir, crates);
    let g = Codegraph::open(&dir).expect("open");
    (dir, g)
}

fn write_rows(dir: &Path, crates: &[(&str, &[[&str; 4]])]) {
    for (krate, rows) in crates {
        let mut text = String::from(
            "#version 2\n#schema predicate\tsubject\tobject\tgrade\tfile\tstart\tend\n",
        );
        for (i, [p, s, o, g]) in rows.iter().enumerate() {
            writeln!(text, "{p}\t{s}\t{o}\t{g}\tf.rs\t{i}\t{i}").expect("row");
        }
        fs::write(dir.join(format!("{krate}.rows.tsv")), text).expect("write");
    }
}

const COMPILER: &str = "COMPILER";
const AST: &str = "AST+EXTRACTED";
const GUESS: &str = "AST+INFERRED:0.85";

/// Everything a set of pairs would fold away, between two symbols.
const TANGLE: &[[&str; 4]] = &[
    ["DEFINES", "k::a", "k::a", COMPILER],
    ["CALLS_RESOLVED", "k::a", "k::b", COMPILER],
    ["CALLS_RESOLVED", "k::a", "k::b", COMPILER],
    ["CALLS_NAMED", "k::a", "k::b", AST],
    ["CALLS_NAMED", "k::a", "k::b", GUESS],
    ["CONTAINS", "k::a", "k::b", AST],
    ["DEFINES", "k::b", "k::b", COMPILER],
    ["CALLS_RESOLVED", "k::b", "k::a", COMPILER],
    ["CALLS_RESOLVED", "k::b", "k::b", COMPILER],
];

/// Same endpoints, both directions, several predicates, repeated rows, two
/// grades and a self call: every occurrence stays its own row.
#[test]
fn nothing_between_two_symbols_is_folded_away() {
    let (dir, cg) = written("tangle", &[("k", TANGLE)]);
    fs::remove_dir_all(dir).expect("clean");
    let g = cg.occurrences();
    let (a, b) = (g.id("k::a").expect("a"), g.id("k::b").expect("b"));
    let n = |preds: &[&str], dir, keep: fn(&str) -> bool, of| {
        g.bind(preds, dir, keep).rows_of(of).len()
    };
    let all = |_: &str| true;
    assert_eq!(n(&["CALLS_RESOLVED"], Dir::Forward, all, a), 2);
    assert_eq!(n(&["CALLS_RESOLVED"], Dir::Backward, all, a), 1);
    assert_eq!(n(&["CALLS_RESOLVED"], Dir::Backward, all, b), 3);
    assert_eq!(n(&["CALLS_NAMED"], Dir::Forward, all, a), 2);
    assert_eq!(n(&["CALLS_NAMED"], Dir::Forward, |g| g == AST, a), 1);
    assert_eq!(n(&["CONTAINS", "CALLS_NAMED"], Dir::Forward, all, a), 3);
    assert_eq!(n(&["NO_SUCH"], Dir::Forward, all, a), 0);
    let calls = g.bind(&["CALLS_RESOLVED"], Dir::Backward, all);
    let mut sp = g.space();
    let st = g
        .walk(&g.seed(&[a]), &calls, u16::MAX, &mut sp)
        .expect("walk");
    assert_eq!((st.reached, st.fired), (2, 4));
    // Entered from the other end it is the same rows.
    let turned = g.bind(&["CALLS_RESOLVED"], Dir::Forward, all).reversed();
    assert_eq!(turned.rows(), calls.rows());
    assert!(turned.rows_of(b) == calls.rows_of(b));
}

/// The cube's own counts over the same relation: its support is the symbols one
/// step reaches, its bag count the rows crossed.
#[test]
fn one_step_is_the_cubes_support_and_bag_count() {
    let (dir, tangle) = written("cube", &[("k", TANGLE)]);
    fs::remove_dir_all(dir).expect("clean");
    let mut calls = 0;
    for mut cg in [tangle, Codegraph::open(&data("mixed")).expect("open")] {
        let mut p = 0;
        while cg.symbol(p).is_some() {
            for (dir, cube) in [
                (Dir::Backward, cg.callers(p).expect("callers")),
                (Dir::Forward, cg.callees(p).expect("callees")),
            ] {
                let g = cg.occurrences();
                let bound = g.bind(&["CALLS_RESOLVED"], dir, |_| true);
                let s = cg.id_of(p).expect("id");
                let far = |r: u32| match dir {
                    Dir::Backward => g.lanes().subject[r as usize],
                    Dir::Forward => g.lanes().object[r as usize],
                };
                let ends: Vec<u32> = bound.each_row_of(s).map(far).collect();
                assert_eq!(ends.len() as u64, cube.sites, "{dir:?} {p}");
                let support = cg.positions_of(&g.seed(&ends));
                assert_eq!(support, cube.graded.confirmed, "{dir:?} {p}");
                calls += ends.len();
            }
            p += 1;
        }
    }
    assert!(calls > 20, "anti-vacuity: {calls}");
}

/// A harvest groups its rows by subject. Two crates that both state something
/// about one symbol do not, and the answers must not depend on it.
#[test]
fn a_symbol_two_crates_speak_about_keeps_all_its_rows() {
    let row = |o| [["CALLS_NAMED", "k::a", o, AST]];
    let (one, two) = (row("k::b"), row("k::c"));
    let other = [["CALLS_NAMED", "k::z", "k::a", AST]];
    let (dir, cg) = written("split", &[("k", &one), ("m", &other), ("n", &two)]);
    fs::remove_dir_all(dir).expect("clean");
    let g = cg.occurrences();
    let calls = g.bind(&["CALLS_NAMED"], Dir::Forward, |_| true);
    let mut sp = g.space();
    let z = g.seed(&[g.id("k::z").expect("z")]);
    let st = g.walk(&z, &calls, u16::MAX, &mut sp).expect("walk");
    assert_eq!((st.reached, st.fired), (4, 3));
}

/// A refresh replaces the rows, and with them the order the walks share.
#[test]
fn after_a_refresh_the_walk_reads_the_new_rows() {
    let before = [["CALLS_NAMED", "k::a", "k::b", AST]];
    let after = [
        ["CALLS_NAMED", "k::b", "k::a", AST],
        ["USES", "k::b", "k::c", AST],
    ];
    let (dir, mut cg) = written("refresh", &[("k", &before)]);
    let users = |cg: &Codegraph, preds: &[&str], of: &str| {
        let g = cg.occurrences();
        let id = g.id(of).expect("symbol");
        g.bind(preds, Dir::Backward, |_| true).rows_of(id).len()
    };
    assert_eq!(users(&cg, &["CALLS_NAMED"], "k::b"), 1);
    write_rows(&dir, &[("k", &after)]);
    cg.refresh_crate(&dir, "k").expect("refresh");
    fs::remove_dir_all(dir).expect("clean");
    assert_eq!(users(&cg, &["CALLS_NAMED"], "k::b"), 0);
    assert_eq!(users(&cg, &["CALLS_NAMED"], "k::a"), 1);
    assert_eq!(users(&cg, &["USES"], "k::c"), 1);
}

/// A reader of the interface as #2592 published it: a slice that outlives the
/// call, a length, a binding shared between threads.
#[test]
fn a_binding_still_lends_its_rows_as_a_slice() {
    fn lend<'b>(bound: &'b Binding<'_>, id: u32) -> &'b [u32] {
        bound.rows_of(id)
    }
    fn shared<T: Send + Sync>(_: &T) {}
    let store = shop();
    let g = store.occurrences();
    let mut rows = 0;
    for dir in [Dir::Forward, Dir::Backward] {
        let bound = g.bind(&DEPENDS, dir, |_| true);
        shared(&bound);
        for id in 0..g.space().hop().len() as u32 {
            let lent = lend(&bound, id);
            assert!(lent.iter().copied().eq(bound.each_row_of(id)), "{id}");
            assert!(lent.is_sorted());
            rows += lent.len();
        }
        assert!(lend(&bound, u32::MAX).is_empty());
    }
    assert_eq!(rows, 2 * g.bind(&DEPENDS, Dir::Forward, |_| true).len());
    assert!(rows > 0);
}
