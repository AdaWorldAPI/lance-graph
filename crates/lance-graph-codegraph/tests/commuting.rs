//! The landing commutes with the relation (EXO-555).
//!
//! For a substrate `S`, a relational change `R` and its native landing
//! `L_R`, the obligation is
//!
//! ```text
//! glove(L_R(S))  ≡_obs  R(glove(S))
//! ```
//!
//! `≡_obs` is observational equivalence: equal answers through the query
//! surface below, with `sites` carrying the bag multiplicity. The witness is
//! bounded to that surface. It does not claim a zero-copy landing,
//! general `MethodBinding` execution or sole-owner compliance.
//!
//! Left side: the committed `rev1` store, opened, then `refresh_crate` lands
//! the `rev2` rows of the refreshed crates. The queries read the landed state
//! through the cube (masks and counts). `rows_materialized == 0` counts the
//! query path only; the refresh itself (`prepare_refresh`, the store write)
//! materializes, and this file does not measure or bound that.
//!
//! Right side: an independent oracle in this file. It reads the same artifact
//! files as plain `(predicate, subject, object)` tuples, applies `R` to the
//! tuples (each refreshed crate's rows replaced by its `rev2` rows), and
//! answers each query by scanning the tuple bag. The oracle materializes
//! tuples; that is its job and it never runs in the executor.
//!
//! Compared per symbol: confirmed and possible callers and callees, their
//! `sites` (the bag multiplicity: two call rows of one pair count 2), and the
//! confirmed and possible impact. Grades that depend on unread bodies are not
//! compared: the fixtures have none to differ.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use lance_graph_codegraph::{Codegraph, Pos};

fn data(store: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(store)
}

/// A fresh temp dir holding a copy of `store`'s files.
fn copy_store(store: &str, tag: &str) -> PathBuf {
    static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("cg_commuting_{}_{tag}_{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("temp dir");
    for e in fs::read_dir(data(store)).expect("read store") {
        let p = e.expect("entry").path();
        fs::copy(&p, dir.join(p.file_name().expect("name"))).expect("copy");
    }
    dir
}

/// Left side: open `rev1`, then land `rev2` for `crates` with `refresh_crate`.
fn landed(crates: &[&str], tag: &str) -> Codegraph {
    let dir = copy_store("rev1", tag);
    let mut g = Codegraph::open(&dir).expect("open rev1");
    for k in crates {
        let file = format!("{k}.rows.tsv");
        fs::copy(data("rev2").join(&file), dir.join(&file)).expect("copy rev2 rows");
        g.refresh_crate(&dir, k).expect("refresh");
    }
    g
}

// ---------------------------------------------------------------------------
// The oracle: tuples, read and answered independently of the codegraph.
// ---------------------------------------------------------------------------

type Tuple = (String, String, String);

/// A crate's rows as `(predicate, subject, object)` tuples, file order.
fn tuples(store: &Path, krate: &str) -> Vec<Tuple> {
    let text = fs::read_to_string(store.join(format!("{krate}.rows.tsv"))).expect("rows file");
    text.lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
        .map(|l| {
            let mut f = l.split('\t');
            let mut next = || f.next().expect("field").to_string();
            (next(), next(), next())
        })
        .collect()
}

/// `R` on tuples: the bag of `rev1`, with each crate in `refreshed` replaced
/// by its `rev2` rows.
fn related(refreshed: &[&str]) -> Vec<Tuple> {
    ["cg_lib", "cg_app"]
        .iter()
        .flat_map(|k| {
            let store = if refreshed.contains(k) {
                "rev2"
            } else {
                "rev1"
            };
            tuples(&data(store), k)
        })
        .collect()
}

#[derive(Debug, PartialEq, Eq)]
struct Calls {
    confirmed: BTreeSet<String>,
    possible: BTreeSet<String>,
    sites: u64,
}

#[derive(Debug, PartialEq, Eq)]
struct Impact {
    confirmed: BTreeSet<String>,
    possible: BTreeSet<String>,
}

/// The oracle's relations, built by scanning the tuple bag once.
struct Oracle {
    /// `CALLS_RESOLVED` as a bag: `(caller, callee)`, repeats kept.
    calls: Vec<(String, String)>,
    /// `IMPLEMENTS`: `(impl, Trait::method)`.
    impls: Vec<(String, String)>,
    /// `MAY_DISPATCH`: `(caller, Trait::method)`, the target before " via ".
    may: Vec<(String, String)>,
    /// `UNRESOLVED_CALL` subjects.
    dynamic: Vec<String>,
    /// `DEFINES` subjects.
    fns: BTreeSet<String>,
}

const DYNAMIC: &str = "?dynamic";

impl Oracle {
    fn new(bag: &[Tuple]) -> Self {
        let mut o = Oracle {
            calls: Vec::new(),
            impls: Vec::new(),
            may: Vec::new(),
            dynamic: Vec::new(),
            fns: BTreeSet::new(),
        };
        for (p, s, ob) in bag {
            match p.as_str() {
                "CALLS_RESOLVED" => o.calls.push((s.clone(), ob.clone())),
                "IMPLEMENTS" => o.impls.push((s.clone(), ob.clone())),
                "MAY_DISPATCH" => {
                    let t = ob.split(" via ").next().expect("target").to_string();
                    o.may.push((s.clone(), t));
                }
                "UNRESOLVED_CALL" => o.dynamic.push(s.clone()),
                "DEFINES" => {
                    o.fns.insert(s.clone());
                }
                _ => {}
            }
        }
        o
    }

    fn callers(&self, g: &str) -> Calls {
        let confirmed: BTreeSet<String> = self
            .calls
            .iter()
            .filter(|(_, o)| o == g)
            .map(|(s, _)| s.clone())
            .collect();
        let sites = self.calls.iter().filter(|(_, o)| o == g).count() as u64;
        let traits: BTreeSet<&str> = self
            .impls
            .iter()
            .filter(|(i, _)| i == g)
            .map(|(_, t)| t.as_str())
            .collect();
        let possible = self
            .may
            .iter()
            .filter(|(_, t)| traits.contains(t.as_str()))
            .map(|(s, _)| s.clone())
            .filter(|s| !confirmed.contains(s))
            .collect();
        Calls {
            confirmed,
            possible,
            sites,
        }
    }

    fn callees(&self, f: &str) -> Calls {
        let confirmed: BTreeSet<String> = self
            .calls
            .iter()
            .filter(|(s, _)| s == f)
            .map(|(_, o)| o.clone())
            .collect();
        let sites = self.calls.iter().filter(|(s, _)| s == f).count() as u64;
        let traits: BTreeSet<&str> = self
            .may
            .iter()
            .filter(|(s, _)| s == f)
            .map(|(_, t)| t.as_str())
            .collect();
        let possible = self
            .impls
            .iter()
            .filter(|(_, t)| traits.contains(t.as_str()))
            .map(|(i, _)| i.clone())
            .filter(|i| !confirmed.contains(i))
            .collect();
        Calls {
            confirmed,
            possible,
            sites,
        }
    }

    /// Everything reachable from `g` in one or more steps along `next`.
    fn reach(g: &str, next: impl Fn(&str) -> Vec<String>) -> BTreeSet<String> {
        let mut seen = BTreeSet::new();
        let mut stack = next(g);
        while let Some(x) = stack.pop() {
            if seen.insert(x.clone()) {
                stack.extend(next(&x));
            }
        }
        seen
    }

    /// Confirmed: callers, transitively. Possible: also through `IMPLEMENTS`
    /// (an impl reaches its trait method), `MAY_DISPATCH` (a trait method
    /// reaches its dispatching callers) and the dynamic callers, minus the
    /// confirmed. Both restricted to defined functions.
    fn impact(&self, g: &str) -> Impact {
        let callers = |x: &str| -> Vec<String> {
            self.calls
                .iter()
                .filter(|(_, o)| o == x)
                .map(|(s, _)| s.clone())
                .collect()
        };
        let poss = |x: &str| -> Vec<String> {
            let mut out = callers(x);
            out.extend(
                self.impls
                    .iter()
                    .filter(|(i, _)| i == x)
                    .map(|(_, t)| t.clone()),
            );
            out.extend(
                self.may
                    .iter()
                    .filter(|(_, t)| t == x)
                    .map(|(s, _)| s.clone()),
            );
            if x == DYNAMIC {
                out.extend(self.dynamic.iter().cloned());
            }
            out
        };
        let confirmed: BTreeSet<String> = Self::reach(g, callers)
            .into_iter()
            .filter(|x| self.fns.contains(x))
            .collect();
        let possible = Self::reach(g, poss)
            .into_iter()
            .filter(|x| self.fns.contains(x) && !confirmed.contains(x))
            .collect();
        Impact {
            confirmed,
            possible,
        }
    }
}

// ---------------------------------------------------------------------------
// The glove side: decode the native answers to names, for comparison only.
// ---------------------------------------------------------------------------

fn names(g: &Codegraph, mask: &[u64]) -> BTreeSet<String> {
    (0..mask.len() * 64)
        .filter(|&p| mask[p / 64] >> (p % 64) & 1 == 1)
        .filter_map(|p| g.symbol(p as Pos).map(str::to_string))
        .collect()
}

fn all_symbols(g: &Codegraph) -> Vec<String> {
    (0..g.words() * 64)
        .filter_map(|p| g.symbol(p as Pos).map(str::to_string))
        .collect()
}

/// Every symbol of the landed graph, answered both ways, compared. Returns
/// how many answers were compared.
fn commutes(refreshed: &[&str], tag: &str) -> usize {
    let mut g = landed(refreshed, tag);
    let oracle = Oracle::new(&related(refreshed));
    let mut compared = 0;
    for name in all_symbols(&g) {
        let p = g.pos(&name).expect("position");
        let c = g.callers(p).expect("callers");
        assert_eq!(
            Calls {
                confirmed: names(&g, &c.graded.confirmed),
                possible: names(&g, &c.graded.possible),
                sites: c.sites,
            },
            oracle.callers(&name),
            "callers of {name}"
        );
        let c = g.callees(p).expect("callees");
        assert_eq!(
            Calls {
                confirmed: names(&g, &c.graded.confirmed),
                possible: names(&g, &c.graded.possible),
                sites: c.sites,
            },
            oracle.callees(&name),
            "callees of {name}"
        );
        let i = g.impact(p).expect("impact");
        assert_eq!(
            Impact {
                confirmed: names(&g, &i.confirmed),
                possible: names(&g, &i.possible),
            },
            oracle.impact(&name),
            "impact of {name}"
        );
        compared += 3;
    }
    // The executor answered every query from masks and counts.
    assert_eq!(g.cube().stats().rows_materialized, 0);
    compared
}

/// The oracle answers that `R` changes: how many symbols answer differently
/// before and after it. Anti-vacuity for the commuting tests.
fn changed_by(refreshed: &[&str]) -> usize {
    let (before, after) = (Oracle::new(&related(&[])), Oracle::new(&related(refreshed)));
    let symbols: BTreeSet<String> = related(refreshed)
        .into_iter()
        .chain(related(&[]))
        .flat_map(|(_, s, o)| [s, o])
        .collect();
    symbols
        .iter()
        .filter(|n| {
            before.callers(n) != after.callers(n)
                || before.callees(n) != after.callees(n)
                || before.impact(n) != after.impact(n)
        })
        .count()
}

/// Both crates landed. Red if the landing drops, duplicates or misplaces a
/// call row (sites or confirmed sets differ), or misses a dispatch edge.
#[test]
fn landing_both_crates_commutes_with_the_relation() {
    assert!(
        changed_by(&["cg_lib", "cg_app"]) > 0,
        "R must change answers"
    );
    assert!(commutes(&["cg_lib", "cg_app"], "both") > 0);
}

/// One crate landed, the other left at `rev1`: the dependent's stale call to
/// the removed `area_dyn` stays one call row. Red as above.
#[test]
fn landing_one_crate_commutes_with_the_relation() {
    assert!(changed_by(&["cg_lib"]) > 0, "R must change answers");
    assert!(commutes(&["cg_lib"], "one") > 0);
}

/// Nothing landed: the glove over `S` equals the oracle over `S`. This
/// separates a disagreement in the landing from one in the oracle itself.
#[test]
fn the_oracle_agrees_with_the_unlanded_glove() {
    assert!(commutes(&[], "none") > 0);
}

/// Anti-vacuity for multiplicity: after `R`, some pair is called from two
/// rows, so `sites` can only match if the landing keeps the bag.
#[test]
fn the_relation_carries_a_repeated_pair() {
    let o = Oracle::new(&related(&["cg_lib", "cg_app"]));
    let mut count: BTreeMap<&(String, String), u32> = BTreeMap::new();
    for c in &o.calls {
        *count.entry(c).or_default() += 1;
    }
    assert!(count.values().any(|&n| n >= 2), "{count:?}");
}
