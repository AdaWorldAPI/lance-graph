//! IND-P02 (D-INDRA-POLYFILL-0): grounding is not identity.
//!
//! Four layers are kept apart (crosswalk
//! `.claude/harvest/indra-polyfill-crosswalk.md` §9.5):
//!
//! | layer | here |
//! |---|---|
//! | grounding candidate | `CAND` rows `(mention, entity, namespace rank, score rank)`, a bag |
//! | preference | the first bucket of the candidates ordered by (namespace rank, score rank) |
//! | evidence | `CTX` rows `(mention, entity)` that support a candidate |
//! | entity identity | the class a candidate belongs to, through stated `MAP` rows |
//!
//! The law, decided by the cube's n-ary grouping (`nary_groups`), never by a
//! hash or a stored product:
//!
//! ```text
//! candidates(m) = distinct entities of m's CAND rows (a set; repeats are multiplicity)
//! narrowed(m)   = candidates(m) ∩ CTX-supported(m), when m has context;
//!                 an empty intersection is reported and narrows nothing
//! classes(m)    = distinct MAP classes of narrowed(m) (an unmapped entity is its own class)
//! identity(m)   = Resolved(k) iff |classes| = 1; Ambiguous(classes) if > 1; Unresolved if 0
//! preference(m) = the entities sharing the lowest (namespace rank, score rank); a tie is reported
//! same(m1, m2)  = identity(m1) == identity(m2), refused unless both are Resolved
//! ```
//!
//! Preference is reported beside identity and never decides it.
//!
//! Oracle. Upstream values were executed against INDRA at the fork pin
//! `7ae3337` (crosswalk §9.5, the embedded script); P2-08 and P2-09 are
//! transcribed from reading only and labelled so. Every case is checked
//! against the structural law; parity with upstream is asserted where
//! upstream does not depend on list order or mode, and refused (the
//! difference is asserted) where it does.
//!
//! Rows are an ADAPTER written by hand: namespaces, entities and scores are
//! small integers. Nothing here mints an entity, a classid or a registry entry.

use std::collections::BTreeSet;

use lance_graph_dt64::dr::{LocalMap, MapTable, Width};
use lance_graph_xlog::cube::Cube;

const TILE: u32 = 5;

// Row tags (column 0).
const CAND: u32 = 200;
const CTX: u32 = 201;
const MAP: u32 = 202;

// Namespace ranks (lower is preferred; mirrors INDRA's default order).
const FPLX: u32 = 1;
const HGNC: u32 = 3;
const UP: u32 = 4;
const WM: u32 = 9;

// Score ranks (lower is better; an unranked candidate carries the same rank
// as its siblings, because a list position is not a rank).
const UNRANKED: u32 = 50;

// Entities (one id per (namespace, id)).
const HGNC_1: u32 = 101;
const HGNC_2: u32 = 102;
const WM_A: u32 = 103;
const WM_B: u32 = 104;
const MAPK1: u32 = 105; // HGNC:6871
const MEK: u32 = 106; // FPLX:MEK
const MAP2K1_HGNC: u32 = 107; // HGNC:6840
const MAP2K1_UP: u32 = 108; // UP:Q02750
const T1: u32 = 109; // one-to-many mapping target
const T2: u32 = 110;
const CLASS_MAP2K1: u32 = 120; // the stated equivalence class of 107 and 108

/// `[tag, mention, entity, a, b]`: CAND (a = namespace rank, b = score
/// rank), CTX (a = b = 0), MAP (mention = 0, a = class).
type Row = [u32; 5];

fn cand(m: u32, e: u32, ns: u32, score: u32) -> Row {
    [CAND, m, e, ns, score]
}
fn ctx(m: u32, e: u32) -> Row {
    [CTX, m, e, 0, 0]
}
fn map(e: u32, class: u32) -> Row {
    [MAP, 0, e, class, 0]
}

/// Group `rows` by the first `prefix` columns of `order` on the cube and
/// return the buckets as row indices, in prefix order. Checks that the
/// bucket order follows the ids' numeric order, which the preference read
/// relies on.
fn groups(rows: &[Row], order: &[u8], prefix: usize) -> Vec<Vec<usize>> {
    if rows.is_empty() {
        return Vec::new();
    }
    let mut ids: Vec<u64> = rows.iter().flatten().map(|&v| u64::from(v)).collect();
    ids.sort_unstable();
    ids.dedup();
    let map = LocalMap::prepare(Width::W256, &ids).expect("fits one tile");
    let mut t = MapTable::new(1, 1);
    t.advance(1, 1, vec![(TILE, Some(map))]);
    let mut cube = Cube::new(&t, &t.seal(), TILE, &[]).unwrap();
    let refs: Vec<&[u32]> = rows.iter().map(|r| r.as_slice()).collect();
    let id = cube.add_nary_relation(&t, 5, &refs).unwrap();
    let g = cube.nary_groups(&t, id, order, prefix).unwrap();
    let buckets: Vec<Vec<usize>> = (0..g.len())
        .map(|b| g.bucket(b).unwrap().1.iter().map(|&o| o as usize).collect())
        .collect();
    let key = |r: &Row| -> Vec<u32> { order[..prefix].iter().map(|&c| r[c as usize]).collect() };
    for w in buckets.windows(2) {
        assert!(
            key(&rows[w[0][0]]) < key(&rows[w[1][0]]),
            "bucket order must follow id order"
        );
    }
    buckets
}

fn rows_of(world: &[Row], tag: u32) -> Vec<Row> {
    world.iter().copied().filter(|r| r[0] == tag).collect()
}

/// Distinct candidate entities of `m`, each with its multiplicity.
fn candidates(world: &[Row], m: u32) -> Vec<(u32, usize)> {
    let cands: Vec<Row> = rows_of(world, CAND)
        .into_iter()
        .filter(|r| r[1] == m)
        .collect();
    groups(&cands, &[2, 0, 1, 3, 4], 1)
        .into_iter()
        .map(|b| (cands[b[0]][2], b.len()))
        .collect()
}

#[derive(Debug, PartialEq, Eq)]
enum Identity {
    Resolved(u32),
    Ambiguous(BTreeSet<u32>),
    Unresolved,
}

#[derive(Debug, PartialEq, Eq)]
struct Report {
    identity: Identity,
    /// Context existed but supported none of the candidates.
    context_empty: bool,
}

/// The class of each entity: its MAP class when one is stated, else itself.
fn class_of(world: &[Row], e: u32) -> u32 {
    let maps: Vec<Row> = rows_of(world, MAP)
        .into_iter()
        .filter(|r| r[2] == e)
        .collect();
    let by_class = groups(&maps, &[3, 0, 1, 2, 4], 1);
    match by_class.as_slice() {
        [] => e,
        [b] => maps[b[0]][3],
        _ => panic!("entity {e} is mapped to more than one class; the fixture must not state that"),
    }
}

fn identity(world: &[Row], m: u32) -> Report {
    let cands: BTreeSet<u32> = candidates(world, m).into_iter().map(|(e, _)| e).collect();
    // Context: group CAND and CTX rows of m by entity; a bucket holding both
    // tags is a supported candidate.
    let ctx_rows: Vec<Row> = rows_of(world, CTX)
        .into_iter()
        .filter(|r| r[1] == m)
        .collect();
    let mut narrowed = cands.clone();
    let mut context_empty = false;
    if !ctx_rows.is_empty() {
        let mut both: Vec<Row> = rows_of(world, CAND)
            .into_iter()
            .filter(|r| r[1] == m)
            .collect();
        both.extend(ctx_rows);
        let supported: BTreeSet<u32> = groups(&both, &[2, 0, 1, 3, 4], 1)
            .into_iter()
            .filter(|b| {
                b.iter().any(|&i| both[i][0] == CAND) && b.iter().any(|&i| both[i][0] == CTX)
            })
            .map(|b| both[b[0]][2])
            .collect();
        if supported.is_empty() {
            context_empty = true;
        } else {
            narrowed = supported;
        }
    }
    let classes: BTreeSet<u32> = narrowed.iter().map(|&e| class_of(world, e)).collect();
    let identity = match classes.len() {
        0 => Identity::Unresolved,
        1 => Identity::Resolved(*classes.iter().next().unwrap()),
        _ => Identity::Ambiguous(classes),
    };
    Report {
        identity,
        context_empty,
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Preference {
    None,
    One(u32),
    Tie(BTreeSet<u32>),
}

/// The entities sharing the lowest (namespace rank, score rank) of `m`.
fn preference(world: &[Row], m: u32) -> Preference {
    let cands: Vec<Row> = rows_of(world, CAND)
        .into_iter()
        .filter(|r| r[1] == m)
        .collect();
    let Some(first) = groups(&cands, &[3, 4, 0, 1, 2], 2).into_iter().next() else {
        return Preference::None;
    };
    let ents: BTreeSet<u32> = first.iter().map(|&i| cands[i][2]).collect();
    if ents.len() == 1 {
        Preference::One(*ents.iter().next().unwrap())
    } else {
        Preference::Tie(ents)
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Refusal {
    Ambiguous,
    Unresolved,
}

fn same(world: &[Row], m1: u32, m2: u32) -> Result<bool, Refusal> {
    match (identity(world, m1).identity, identity(world, m2).identity) {
        (Identity::Resolved(a), Identity::Resolved(b)) => Ok(a == b),
        (Identity::Unresolved, _) | (_, Identity::Unresolved) => Err(Refusal::Unresolved),
        _ => Err(Refusal::Ambiguous),
    }
}

fn set(v: &[u32]) -> BTreeSet<u32> {
    v.iter().copied().collect()
}

// ---------------------------------------------------------------- cases

/// P2-01: unranked candidates, permuted. Upstream (executed): `[1,2]` gives
/// 1, `[2,1]` gives 2. Parity refused: the native answer cannot move.
#[test]
fn p2_01_unranked_permutation_keeps_the_set_and_reports_ambiguity() {
    let a = [
        cand(1, HGNC_1, HGNC, UNRANKED),
        cand(1, HGNC_2, HGNC, UNRANKED),
    ];
    let b = [
        cand(1, HGNC_2, HGNC, UNRANKED),
        cand(1, HGNC_1, HGNC, UNRANKED),
    ];
    for w in [&a[..], &b[..]] {
        assert_eq!(
            identity(w, 1).identity,
            Identity::Ambiguous(set(&[HGNC_1, HGNC_2]))
        );
        assert_eq!(preference(w, 1), Preference::Tie(set(&[HGNC_1, HGNC_2])));
    }
    // Upstream answered HGNC_1 for `a` and HGNC_2 for `b` (doc comment); the
    // native answers above are the same for both orders.
}

/// P2-02: explicitly ranked candidates, permuted. Upstream (executed,
/// `Concept.get_grounding`): `a` in both orders. Parity on preference; the
/// identity is still not decided by a preference.
#[test]
fn p2_02_ranked_preference_is_order_free_but_is_not_identity() {
    let a = [cand(2, WM_A, WM, 1), cand(2, WM_B, WM, 2)];
    let b = [cand(2, WM_B, WM, 2), cand(2, WM_A, WM, 1)];
    for w in [&a[..], &b[..]] {
        assert_eq!(
            preference(w, 2),
            Preference::One(WM_A),
            "parity: upstream a"
        );
        assert_eq!(
            identity(w, 2).identity,
            Identity::Ambiguous(set(&[WM_A, WM_B]))
        );
    }
}

/// P2-03: equal-rank tie. Upstream (executed): `a` vs `b`, the stable sort
/// falls back to list position. Parity refused.
#[test]
fn p2_03_equal_rank_tie_is_reported_never_broken_by_position() {
    let a = [cand(3, WM_A, WM, 1), cand(3, WM_B, WM, 1)];
    let b = [cand(3, WM_B, WM, 1), cand(3, WM_A, WM, 1)];
    for w in [&a[..], &b[..]] {
        assert_eq!(preference(w, 3), Preference::Tie(set(&[WM_A, WM_B])));
    }
}

/// P2-04: a repeated occurrence is multiplicity, not a second candidate.
/// Upstream (executed): `[1,1]` and `[1]` both give 1. Parity.
#[test]
fn p2_04_duplicate_occurrence_is_multiplicity_not_identity() {
    let dup = [
        cand(4, HGNC_1, HGNC, UNRANKED),
        cand(4, HGNC_1, HGNC, UNRANKED),
    ];
    let one = [cand(4, HGNC_1, HGNC, UNRANKED)];
    assert_eq!(candidates(&dup, 4), vec![(HGNC_1, 2)]);
    assert_eq!(candidates(&one, 4), vec![(HGNC_1, 1)]);
    assert_eq!(identity(&dup, 4).identity, Identity::Resolved(HGNC_1));
    assert_eq!(identity(&one, 4).identity, Identity::Resolved(HGNC_1));
}

/// P2-05: conflicting namespace preferences. Upstream (executed): FPLX under
/// the default order, HGNC with HGNC first. Parity on preference; both
/// candidates are kept, so the order parameter never becomes identity.
#[test]
fn p2_05_namespace_order_moves_preference_not_identity() {
    let default = [cand(5, MAPK1, HGNC, UNRANKED), cand(5, MEK, FPLX, UNRANKED)];
    let hgnc_first = [cand(5, MAPK1, FPLX, UNRANKED), cand(5, MEK, HGNC, UNRANKED)];
    assert_eq!(preference(&default, 5), Preference::One(MEK));
    assert_eq!(preference(&hgnc_first, 5), Preference::One(MAPK1));
    for w in [&default[..], &hgnc_first[..]] {
        assert_eq!(
            identity(w, 5).identity,
            Identity::Ambiguous(set(&[MAPK1, MEK]))
        );
    }
}

/// P2-06: ungrounded mentions. Upstream (executed): the refinement key is
/// `('NAME', name)`, so two ungrounded "p53" mentions compare equal on a
/// string. Parity refused: no identity exists to compare.
#[test]
fn p2_06_ungrounded_mentions_are_unresolved_and_not_compared() {
    let world: [Row; 0] = [];
    assert_eq!(identity(&world, 6).identity, Identity::Unresolved);
    assert_eq!(preference(&world, 6), Preference::None);
    assert_eq!(same(&world, 6, 7), Err(Refusal::Unresolved));
}

/// P2-07: one entity under two namespaces. Upstream (executed): HGNC:6840
/// and UP:Q02750 give different groundings and `matches_key` differs.
/// Without a stated mapping the native answer agrees (parity); with one the
/// two resolve to one class.
#[test]
fn p2_07_equivalence_comes_from_a_stated_mapping_only() {
    let unmapped = [
        cand(70, MAP2K1_HGNC, HGNC, UNRANKED),
        cand(71, MAP2K1_UP, UP, UNRANKED),
    ];
    assert_eq!(same(&unmapped, 70, 71), Ok(false), "parity: upstream False");
    let mapped = [
        cand(70, MAP2K1_HGNC, HGNC, UNRANKED),
        cand(71, MAP2K1_UP, UP, UNRANKED),
        map(MAP2K1_HGNC, CLASS_MAP2K1),
        map(MAP2K1_UP, CLASS_MAP2K1),
    ];
    assert_eq!(same(&mapped, 70, 71), Ok(true));
    // A candidate list holding both spellings of one entity is not ambiguous.
    let both = [
        cand(72, MAP2K1_HGNC, HGNC, UNRANKED),
        cand(72, MAP2K1_UP, UP, UNRANKED),
        map(MAP2K1_HGNC, CLASS_MAP2K1),
        map(MAP2K1_UP, CLASS_MAP2K1),
    ];
    assert_eq!(
        identity(&both, 72).identity,
        Identity::Resolved(CLASS_MAP2K1)
    );
}

/// P2-08: a one-to-many mapping. Upstream (from reading
/// `ontology/standardize.py:111`, not executed: it needs the ontology
/// resources) keeps the lexicographically smallest target and drops the
/// rest. Structural only: every target stays a candidate.
#[test]
fn p2_08_one_to_many_mapping_keeps_every_target() {
    let w = [cand(8, T1, HGNC, UNRANKED), cand(8, T2, HGNC, UNRANKED)];
    assert_eq!(
        identity(&w, 8).identity,
        Identity::Ambiguous(set(&[T1, T2]))
    );
}

/// P2-09: single vs batch grounding. Upstream (indra_agent, from reading
/// `autoclient_tools.py:430-454` and `:1308-1326`, not executed): the
/// single-term gate refuses when the top score is below 0.5 or another top-5
/// candidate is within 0.3; batch takes the first match. Structural: the
/// native decision has no mode, so it cannot split the way upstream does.
#[test]
fn p2_09_one_decision_for_single_and_batch() {
    // Recorded Gilda-style candidates, best first: scores 0.80 and 0.70.
    let recorded: [(u32, f64); 2] = [(HGNC_1, 0.80), (HGNC_2, 0.70)];
    // Reference transcriptions of the two upstream modes (from reading).
    let upstream_single = |c: &[(u32, f64)]| -> Option<u32> {
        let (top, top_score) = *c.first()?;
        let close = c.iter().take(5).skip(1).any(|&(_, s)| top_score - s < 0.3);
        (top_score >= 0.5 && !close).then_some(top)
    };
    let upstream_batch = |c: &[(u32, f64)]| -> Option<u32> { c.first().map(|&(e, _)| e) };
    assert_eq!(upstream_single(&recorded), None, "upstream single refuses");
    assert_eq!(
        upstream_batch(&recorded),
        Some(HGNC_1),
        "upstream batch grounds"
    );
    // Native: the same candidates as CAND rows, ranked by score.
    let w = [cand(9, HGNC_1, HGNC, 1), cand(9, HGNC_2, HGNC, 2)];
    assert_eq!(
        identity(&w, 9).identity,
        Identity::Ambiguous(set(&[HGNC_1, HGNC_2]))
    );
    assert_eq!(preference(&w, 9), Preference::One(HGNC_1));
}

/// P2-10: context narrows the candidates by intersection. Upstream INDRA
/// narrows from text, from `evidence[0]` only; no repository narrows from
/// graph knowledge, so this case makes no parity claim.
#[test]
fn p2_10_context_narrows_by_intersection_and_never_fills() {
    let supported = [
        cand(10, HGNC_1, HGNC, UNRANKED),
        cand(10, HGNC_2, HGNC, UNRANKED),
        cand(10, MAPK1, HGNC, UNRANKED),
        cand(10, MEK, FPLX, UNRANKED),
        ctx(10, HGNC_2),
    ];
    // Anti-vacuity: four candidates before narrowing, one kept (1 * 3 < 4).
    let total = candidates(&supported, 10).len();
    assert_eq!(total, 4);
    assert_eq!(
        identity(&supported, 10),
        Report {
            identity: Identity::Resolved(HGNC_2),
            context_empty: false
        }
    );
    // Context that supports no candidate is reported and narrows nothing.
    let unsupported = [
        cand(10, HGNC_1, HGNC, UNRANKED),
        cand(10, HGNC_2, HGNC, UNRANKED),
        ctx(10, MEK),
    ];
    assert_eq!(
        identity(&unsupported, 10),
        Report {
            identity: Identity::Ambiguous(set(&[HGNC_1, HGNC_2])),
            context_empty: true
        }
    );
}

/// Identity is compared only between resolved mentions; an ambiguous one is
/// refused, never compared through its preferred candidate.
#[test]
fn ambiguous_mentions_are_refused_not_compared_by_preference() {
    let w = [
        cand(11, WM_A, WM, 1),
        cand(11, WM_B, WM, 2),
        cand(12, WM_A, WM, 1),
    ];
    assert_eq!(preference(&w, 11), Preference::One(WM_A));
    assert_eq!(same(&w, 11, 12), Err(Refusal::Ambiguous));
}

/// Every answer is independent of row order.
#[test]
fn every_answer_is_independent_of_row_order() {
    let base = vec![
        cand(20, HGNC_1, HGNC, UNRANKED),
        cand(20, HGNC_2, HGNC, UNRANKED),
        cand(20, HGNC_1, HGNC, UNRANKED),
        ctx(20, HGNC_1),
        cand(21, MAP2K1_HGNC, HGNC, 1),
        cand(21, MAP2K1_UP, UP, 2),
        map(MAP2K1_HGNC, CLASS_MAP2K1),
        map(MAP2K1_UP, CLASS_MAP2K1),
    ];
    let want = (
        identity(&base, 20),
        preference(&base, 20),
        identity(&base, 21),
        preference(&base, 21),
    );
    let mut w = base.clone();
    for k in 0..w.len() {
        w.rotate_left(1);
        if k % 2 == 0 {
            w.reverse();
        }
        assert_eq!(
            (
                identity(&w, 20),
                preference(&w, 20),
                identity(&w, 21),
                preference(&w, 21)
            ),
            want
        );
    }
    assert_eq!(want.0.identity, Identity::Resolved(HGNC_1));
    assert_eq!(want.2.identity, Identity::Resolved(CLASS_MAP2K1));
}
