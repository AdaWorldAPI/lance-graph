//! W1 parity witness (EXO-585): `reason::DerivationArena` (the D-SRS-1
//! per-predicate transitive closure) against an independent synchronous Pregel
//! oracle.
//!
//! The correspondence under test:
//!
//! | Pregel | `DerivationArena` |
//! |---|---|
//! | vertex | an `(entity, predicate)` pair, holding its reachable set |
//! | superstep `s` | closure pass `s` |
//! | message | a reachable entity's own reachable set (pointer jumping) |
//! | combine | set union, deduplicated |
//! | next-step isolation | a pass composes only entries present at its start |
//! | vote to halt | a pass that adds nothing (`terminated`) |
//! | activation step | a derived triple's rung |
//!
//! The oracle never calls `reason`. Per predicate it keeps `R[a]` (the
//! entities reachable from `a`), and each superstep computes, from a snapshot,
//! `R'[a] = R[a] ∪ ⋃_{b ∈ R[a]} R[b]`. It records the superstep at which each
//! triple first appears. Parity: the arena's triple set equals the oracle's
//! fixed point, every derived triple's rung equals its first superstep, and
//! the arena's pass count equals the oracle's superstep count (including the
//! final superstep that changes nothing).

use deepnsm_v2::reason::DerivationArena;
use deepnsm_v2::Spo;
use std::collections::{BTreeMap, BTreeSet, HashMap};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Fault {
    None,
    /// Linear propagation: compose with BASE edges only, not with derived ones.
    LinearOnly,
    /// Compose across predicates (the forbidden runaway).
    CrossPredicate,
    /// In-place update: later vertices in a superstep see earlier vertices'
    /// new sets (no next-step isolation).
    InPlace,
}

struct OracleRun {
    /// triple → superstep of first appearance (0 for base).
    first: HashMap<Spo, u32>,
    /// supersteps run, including the final one that changed nothing.
    supersteps: u32,
}

fn oracle(base: &[Spo], fault: Fault) -> OracleRun {
    // (predicate, subject) → reachable objects. BTree for a deterministic
    // vertex order (it matters only for the in-place fault).
    let mut r: BTreeMap<(u16, u16), BTreeSet<u16>> = BTreeMap::new();
    let mut first: HashMap<Spo, u32> = HashMap::new();
    for &t in base {
        r.entry((t.predicate, t.subject))
            .or_default()
            .insert(t.object);
        first.entry(t).or_insert(0);
    }
    let base_r = r.clone();
    let mut supersteps = 0u32;
    loop {
        supersteps += 1;
        let snapshot = r.clone();
        let mut changed = false;
        let keys: Vec<(u16, u16)> = r.keys().copied().collect();
        for (p, a) in keys {
            let reach: Vec<u16> = match fault {
                Fault::InPlace => r[&(p, a)].iter().copied().collect(),
                _ => snapshot[&(p, a)].iter().copied().collect(),
            };
            let mut add: BTreeSet<u16> = BTreeSet::new();
            for b in reach {
                let preds: Vec<u16> = if fault == Fault::CrossPredicate {
                    snapshot
                        .keys()
                        .map(|&(q, _)| q)
                        .collect::<BTreeSet<_>>()
                        .into_iter()
                        .collect()
                } else {
                    vec![p]
                };
                for q in preds {
                    let src = match fault {
                        Fault::LinearOnly => &base_r,
                        Fault::InPlace => &r,
                        _ => &snapshot,
                    };
                    if let Some(cs) = src.get(&(q, b)) {
                        add.extend(cs.iter().copied());
                    }
                }
            }
            let set = r.get_mut(&(p, a)).unwrap();
            for c in add {
                if set.insert(c) {
                    changed = true;
                    first.entry(Spo::new(a, p, c)).or_insert(supersteps);
                }
            }
        }
        if !changed {
            return OracleRun { first, supersteps };
        }
    }
}

fn lcg(s: &mut u64) -> u64 {
    *s = s
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *s >> 33
}

/// A graph with every shape the parity must hold on: three predicates over
/// ONE shared entity space (so cross-predicate composition would derive
/// something), a long chain (rungs grow by doubling, not by length), a cycle,
/// a self-loop, fan-in, fan-out, duplicate base triples and random edges.
fn fixture() -> Vec<Spo> {
    let mut base = Vec::new();
    // chain 0→1→…→40 under predicate 1 (the `begat` shape)
    for k in 0..40u16 {
        base.push(Spo::new(k, 1, k + 1));
    }
    // cycle 100→101→102→100 under predicate 2, plus a self-loop
    base.extend([
        Spo::new(100, 2, 101),
        Spo::new(101, 2, 102),
        Spo::new(102, 2, 100),
        Spo::new(103, 2, 103),
    ]);
    // fan-in and fan-out under predicate 3, sharing entities with the chain
    for k in 0..6u16 {
        base.push(Spo::new(200 + k, 3, 5));
        base.push(Spo::new(5, 3, 300 + k));
    }
    // duplicates
    base.push(Spo::new(0, 1, 1));
    base.push(Spo::new(100, 2, 101));
    // random sparse edges across all three predicates
    let mut s = 0xBEEF;
    for _ in 0..400 {
        let a = (lcg(&mut s) % 120) as u16 + 400;
        let c = (lcg(&mut s) % 120) as u16 + 400;
        let p = (lcg(&mut s) % 3) as u16 + 1;
        base.push(Spo::new(a, p, c));
    }
    base
}

fn arena_rungs(arena: &DerivationArena) -> HashMap<Spo, u32> {
    arena.entries().iter().map(|d| (d.triple, d.rung)).collect()
}

#[test]
fn the_closure_matches_the_pregel_oracle_triple_for_triple_and_rung_for_rung() {
    let base = fixture();
    let arena = DerivationArena::derive_transitive(&base);
    let gate = arena.gate();
    assert!(gate.passed(), "{gate:?}");
    let run = oracle(&base, Fault::None);

    let rungs = arena_rungs(&arena);
    // No triple appears twice in the arena.
    assert_eq!(rungs.len(), arena.entries().len());
    // Same triple set.
    assert_eq!(rungs.len(), run.first.len());
    for (t, rung) in &rungs {
        assert_eq!(run.first.get(t), Some(rung), "triple {t:?}");
    }
    // Same number of supersteps, the last one changing nothing.
    assert_eq!(gate.passes, run.supersteps);

    // Anti-vacuity: deep rungs exist (the 40-chain needs ⌈log2 40⌉ = 6), and
    // the closure is far larger than the base.
    let max_rung = rungs.values().copied().max().unwrap();
    assert_eq!(max_rung, 6);
    assert!(gate.derived > 3 * gate.base, "{gate:?}");
}

#[test]
fn each_injected_oracle_fault_breaks_parity() {
    let base = fixture();
    let arena = DerivationArena::derive_transitive(&base);
    let rungs = arena_rungs(&arena);
    for (fault, what) in [
        (Fault::LinearOnly, "linear propagation"),
        (Fault::CrossPredicate, "cross-predicate composition"),
        (Fault::InPlace, "in-place update"),
    ] {
        let bad = oracle(&base, fault);
        let differs = bad.first.len() != rungs.len()
            || rungs.iter().any(|(t, r)| bad.first.get(t) != Some(r));
        assert!(differs, "{what} did not break parity");
    }
}

#[test]
fn linear_propagation_reaches_the_same_fixed_point_with_more_supersteps() {
    // Pins WHICH fault the per-rung check catches: linear propagation derives
    // the same set, so only the rung (activation superstep) separates it.
    let base = fixture();
    let fixed = oracle(&base, Fault::None);
    let linear = oracle(&base, Fault::LinearOnly);
    let a: BTreeSet<u64> = fixed.first.keys().map(|t| t.pack()).collect();
    let b: BTreeSet<u64> = linear.first.keys().map(|t| t.pack()).collect();
    assert_eq!(a, b);
    assert!(linear.supersteps > fixed.supersteps);
}

#[test]
fn a_capped_closure_is_a_prefix_of_the_oracle() {
    // Under the cap every derived triple is still an oracle triple at the same
    // rung, and the run reports that it did not reach the fixed point.
    let base = fixture();
    let run = oracle(&base, Fault::None);
    let capped = DerivationArena::derive_transitive_capped(&base, 200);
    let g = capped.gate();
    assert!(!g.terminated);
    assert!(g.derived >= 200 && g.derived < run.first.len());
    for d in capped.entries() {
        assert_eq!(run.first.get(&d.triple), Some(&d.rung), "{:?}", d.triple);
    }
}
