//! IND-P01 (D-INDRA-POLYFILL-0): INDRA qualified identity as a structural
//! law over one entity identity and its independent incidence, decided by the
//! cube's n-ary bag grouping. No hash is computed; equality is coordinate
//! equality of bags.
//!
//! The law under test, as a comparison and never as a stored product:
//!
//! ```text
//! qualified identity(x) = bag of incidence rows (dimension, a, b, c, d)
//!   ENT   (grounded entity)              exactly one
//!   MOD   (type, residue, position, on)  bag, order-free, repeats kept
//!   MUT   (position, from, to)           bag
//!   ACT   (type, active)                 at most one; absent = unknown
//!   LOC   (location)                     at most one; absent = unknown
//!   BOUND (partner class, bound)         bag; absent = unknown
//! x ≡ y  iff  their bags are equal
//! ```
//!
//! A bound partner enters by the class its own identity was given first
//! (bottom-up, two levels here). A cyclic description has no bottom and is
//! refused, not evaluated. Statements use the same law over role rows:
//! a Complex is a bag of MEMBER rows; a Conversion has SUBJ, FROM and TO rows,
//! so the roles cannot exchange members.
//!
//! Oracle: the twenty-one discriminating pairs run against upstream INDRA
//! `matches_key` at gyorilab/indra `7ae3337` and against an independent
//! structural oracle written from constructor arguments (crosswalk §8). The
//! native comparator must agree with the structural oracle on every pair.
//! It agrees with upstream on all but W13 (upstream's Conversion
//! role-boundary collision) and W16 (upstream's bound-condition order
//! dependence), where parity is refused and the difference is asserted.
//!
//! The incidence rows are an ADAPTER written by hand from each case's
//! definition: grounding ids and vocabulary symbols are small integers.
//! Nothing here mints an entity, a classid or a registry entry.

use lance_graph_dt64::dr::{LocalMap, MapTable, Width};
use lance_graph_xlog::cube::Cube;

const TILE: u32 = 5;

// Dimensions and role tags.
const ENT: u32 = 1;
const MOD: u32 = 2;
const ACT: u32 = 4;
const BOUND: u32 = 6;
const MEMBER: u32 = 7;
const SUBJ: u32 = 8;
const FROM: u32 = 9;
const TO: u32 = 10;
const NONE: u32 = 11;

// Vocabulary symbols.
const PHOS: u32 = 20;
const UBIQ: u32 = 21;
const RES_Y: u32 = 22;
const RES_T: u32 = 23;
const RES_S: u32 = 24;
const POS_187: u32 = 30;
const POS_185: u32 = 31;
const POS_218: u32 = 32;
const ON: u32 = 40;
const OFF: u32 = 41;
const KINASE: u32 = 42;

// Grounded entities (one id per (namespace, id); the surface name never
// enters when a grounding exists).
const ERK: u32 = 50; // HGNC:6871, any surface name
const ERK_OTHER: u32 = 51; // HGNC:6877
const MEK: u32 = 52; // HGNC:6840
const X: u32 = 53; // CHEBI:1
const Y: u32 = 54; // CHEBI:2
const NAME_ERK2: u32 = 55; // ungrounded, name fallback

type Row = [u32; 5];

fn ent(e: u32) -> Row {
    [ENT, e, NONE, NONE, NONE]
}
fn phos(res: u32, pos: u32, on: u32) -> Row {
    [MOD, PHOS, res, pos, on]
}

/// Agent identity rows.
fn agent(e: u32, mut state: Vec<Row>) -> Vec<Row> {
    let mut rows = vec![ent(e)];
    rows.append(&mut state);
    rows
}

/// The comparator under test: put both bags in one n-ary relation with the
/// owner as the last column, group by the incidence (prefix 5) and by
/// (incidence, owner) (prefix 6), and compare each incidence's count per
/// owner. Equal bags iff every incidence occurs equally often under both.
fn same_bag(x: &[Row], y: &[Row]) -> bool {
    const OWNER_X: u32 = 200;
    const OWNER_Y: u32 = 201;
    let rows: Vec<[u32; 6]> = x
        .iter()
        .map(|r| (r, OWNER_X))
        .chain(y.iter().map(|r| (r, OWNER_Y)))
        .map(|(r, o)| [r[0], r[1], r[2], r[3], r[4], o])
        .collect();
    let mut ids: Vec<u64> = rows.iter().flatten().map(|&v| u64::from(v)).collect();
    ids.sort_unstable();
    ids.dedup();
    let map = LocalMap::prepare(Width::W256, &ids).expect("fits one tile");
    let mut t = MapTable::new(1, 1);
    t.advance(1, 1, vec![(TILE, Some(map))]);
    let mut cube = Cube::new(&t, &t.seal(), TILE, &[]).unwrap();
    let refs: Vec<&[u32]> = rows.iter().map(|r| r.as_slice()).collect();
    let id = cube.add_nary_relation(&t, 6, &refs).unwrap();
    let order = [0, 1, 2, 3, 4, 5];
    let incidences = cube.nary_groups(&t, id, &order, 5).unwrap();
    let owned = cube.nary_groups(&t, id, &order, 6).unwrap();
    let owner_radix = cube.nary_radix(id).unwrap()[5] as u64;
    (0..incidences.len()).all(|b| {
        let (key, _) = incidences.bucket(b).unwrap();
        let mut per_owner = [0usize; 2];
        for p in 0..owned.len() {
            let (k, ords) = owned.bucket(p).unwrap();
            if k / owner_radix == key {
                let owner = rows[ords[0] as usize][5];
                per_owner[usize::from(owner == OWNER_Y)] += ords.len();
            }
        }
        per_owner[0] == per_owner[1]
    })
}

/// Bottom-up classification of a bound partner: the class of its identity
/// among the partners already classified, or a new class. Two levels only;
/// a partner that refers to an unclassified agent is a cycle and is refused.
struct Classes {
    known: Vec<Vec<Row>>,
}

impl Classes {
    fn class_of(&mut self, partner: &[Row]) -> u32 {
        for (i, k) in self.known.iter().enumerate() {
            if same_bag(k, partner) {
                return 100 + i as u32;
            }
        }
        self.known.push(partner.to_vec());
        100 + (self.known.len() - 1) as u32
    }
}

#[derive(Debug)]
struct Cycle;

/// Resolve a description whose BOUND rows name partners by index into
/// `partners`; a partner must not itself reach back to the agent (no
/// bottom), which is reported as a cycle instead of being evaluated.
fn resolve(
    classes: &mut Classes,
    partners: &[(Vec<Row>, Option<usize>)],
    bound: &[(usize, u32)],
) -> Result<Vec<Row>, Cycle> {
    let mut rows = Vec::new();
    for &(p, on) in bound {
        let (desc, back) = &partners[p];
        if back.is_some() {
            return Err(Cycle);
        }
        rows.push([BOUND, classes.class_of(desc), on, NONE, NONE]);
    }
    Ok(rows)
}

fn bound_rows(partners: &[Vec<Row>], bound: &[(usize, u32)]) -> Vec<Row> {
    let mut c = Classes { known: Vec::new() };
    let p: Vec<(Vec<Row>, Option<usize>)> = partners.iter().map(|d| (d.clone(), None)).collect();
    resolve(&mut c, &p, bound).unwrap()
}

/// (case, upstream `matches_key` equal, structural oracle equal), from the
/// upstream run (crosswalk §8).
const ORACLE: [(&str, bool, bool); 21] = [
    ("W01", true, true),
    ("W02", false, false),
    ("W03", false, false),
    ("W03b", false, false),
    ("W04", false, false),
    ("W04b", false, false),
    ("W05", false, false),
    ("W06", false, false),
    ("W07", false, false),
    ("W08", true, true),
    ("W08b", true, true),
    ("W09", false, false),
    ("W09b", false, false),
    ("W09c", false, false),
    ("W10", true, true),
    ("W11", false, false),
    ("W12", false, false),
    ("W13", true, false),
    ("W14", true, true),
    ("W15", false, false),
    ("W16", false, true),
];

fn oracle(case: &str) -> (bool, bool) {
    let (_, up, st) = ORACLE.iter().find(|c| c.0 == case).unwrap();
    (*up, *st)
}

/// The native verdict for every case.
fn native(case: &str) -> bool {
    let mek = agent(MEK, vec![]);
    let mek_p = agent(MEK, vec![phos(RES_S, POS_218, ON)]);
    match case {
        "W01" => same_bag(
            &agent(
                ERK,
                vec![phos(RES_Y, POS_187, ON), phos(RES_T, POS_185, ON)],
            ),
            &agent(
                ERK,
                vec![phos(RES_T, POS_185, ON), phos(RES_Y, POS_187, ON)],
            ),
        ),
        "W02" => same_bag(
            &agent(ERK, vec![phos(RES_Y, POS_187, ON)]),
            &agent(ERK, vec![[MOD, UBIQ, RES_Y, POS_187, ON]]),
        ),
        "W03" => same_bag(
            &agent(ERK, vec![phos(RES_Y, POS_187, ON)]),
            &agent(ERK, vec![phos(RES_S, POS_187, ON)]),
        ),
        "W03b" => same_bag(
            &agent(ERK, vec![phos(RES_Y, POS_187, ON)]),
            &agent(ERK, vec![phos(RES_Y, POS_185, ON)]),
        ),
        "W04" => same_bag(
            &agent(ERK, vec![[ACT, KINASE, ON, NONE, NONE]]),
            &agent(ERK, vec![[ACT, KINASE, OFF, NONE, NONE]]),
        ),
        // Explicitly inactive vs activity unknown (no ACT row).
        "W04b" => same_bag(
            &agent(ERK, vec![[ACT, KINASE, OFF, NONE, NONE]]),
            &agent(ERK, vec![]),
        ),
        "W05" => same_bag(
            &agent(ERK, bound_rows(&[mek.clone()], &[(0, ON)])),
            &agent(ERK, bound_rows(&[mek.clone()], &[(0, OFF)])),
        ),
        // Binding unknown (no BOUND row) vs explicitly unbound.
        "W06" => same_bag(
            &agent(ERK, vec![]),
            &agent(ERK, bound_rows(&[mek.clone()], &[(0, OFF)])),
        ),
        "W07" => same_bag(&agent(ERK, vec![]), &agent(ERK_OTHER, vec![])),
        // Same grounding, different surface names: one entity id.
        "W08" => same_bag(&agent(ERK, vec![]), &agent(ERK, vec![])),
        "W08b" => same_bag(&agent(NAME_ERK2, vec![]), &agent(NAME_ERK2, vec![])),
        "W09" => same_bag(
            &agent(ERK, vec![phos(RES_Y, POS_187, ON)]),
            &agent(ERK, vec![[ACT, KINASE, ON, NONE, NONE]]),
        ),
        "W09b" => same_bag(
            &agent(
                ERK,
                vec![phos(RES_Y, POS_187, ON), phos(RES_Y, POS_187, ON)],
            ),
            &agent(ERK, vec![phos(RES_Y, POS_187, ON)]),
        ),
        // The partner's own state is part of the agent's identity.
        "W09c" => {
            let mut c = Classes { known: Vec::new() };
            let a = [BOUND, c.class_of(&mek_p), ON, NONE, NONE];
            let b = [BOUND, c.class_of(&mek), ON, NONE, NONE];
            same_bag(&agent(ERK, vec![a]), &agent(ERK, vec![b]))
        }
        "W10" | "W11" => {
            let mut c = Classes { known: Vec::new() };
            let m = c.class_of(&mek);
            let e = c.class_of(&agent(ERK, vec![]));
            let member = |k| [MEMBER, k, NONE, NONE, NONE];
            if case == "W10" {
                same_bag(&[member(m), member(e)], &[member(e), member(m)])
            } else {
                same_bag(&[member(m), member(m), member(e)], &[member(m), member(e)])
            }
        }
        "W12" | "W13" => {
            let mut c = Classes { known: Vec::new() };
            let s = c.class_of(&mek);
            let e = c.class_of(&agent(ERK, vec![]));
            let x = c.class_of(&agent(X, vec![]));
            let y = c.class_of(&agent(Y, vec![]));
            let role = |r, k| [r, k, NONE, NONE, NONE];
            if case == "W12" {
                // Conversion(MEK, from [X], to [Y]) vs (MEK, from [Y], to [X]).
                same_bag(
                    &[role(SUBJ, s), role(FROM, x), role(TO, y)],
                    &[role(SUBJ, s), role(FROM, y), role(TO, x)],
                )
            } else {
                // Conversion(MEK, from [ERK], to [X]) vs (MEK, from [], to [ERK, X]).
                same_bag(
                    &[role(SUBJ, s), role(FROM, e), role(TO, x)],
                    &[role(SUBJ, s), role(TO, e), role(TO, x)],
                )
            }
        }
        // Statement identity excludes evidence: the same statement rows.
        "W14" => {
            let st = [
                [SUBJ, MEK, NONE, NONE, NONE],
                [TO, ERK, RES_T, POS_185, NONE],
            ];
            same_bag(&st, &st)
        }
        // Identical evidence, different statements: residue and position differ.
        "W15" => same_bag(
            &[
                [SUBJ, MEK, NONE, NONE, NONE],
                [TO, ERK, RES_T, POS_185, NONE],
            ],
            &[
                [SUBJ, MEK, NONE, NONE, NONE],
                [TO, ERK, RES_Y, POS_187, NONE],
            ],
        ),
        // Two bound partners of one name, different states, in two orders.
        "W16" => {
            let rows = |first, second| {
                bound_rows(&[mek_p.clone(), mek.clone()], &[(first, ON), (second, ON)])
            };
            same_bag(&agent(ERK, rows(0, 1)), &agent(ERK, rows(1, 0)))
        }
        other => panic!("unknown case {other}"),
    }
}

#[test]
fn native_identity_agrees_with_the_structural_oracle_on_every_case() {
    for (case, _, structural) in ORACLE {
        assert_eq!(native(case), structural, "{case}");
    }
}

#[test]
fn native_identity_agrees_with_upstream_except_the_two_refused_cases() {
    for (case, upstream, _) in ORACLE {
        let n = native(case);
        match case {
            // Upstream merges two different Conversions; the native rows keep
            // the roles apart. Parity refused.
            "W13" => assert!(upstream && !n, "{case}"),
            // Upstream splits one agent by input order; the native bag does not.
            "W16" => assert!(!upstream && n, "{case}"),
            _ => assert_eq!(n, upstream, "{case}"),
        }
    }
}

/// Anti-vacuity: the cases discriminate in both directions.
#[test]
fn the_cases_hold_both_verdicts() {
    let equal = ORACLE.iter().filter(|c| native(c.0)).count();
    assert!(equal >= 5 && equal <= ORACLE.len() - 5, "{equal}");
}

/// Unknown is not absent: no ACT row and an explicit inactive row differ,
/// and so do no BOUND row and an explicit unbound row (W04b, W06).
#[test]
fn unknown_state_is_not_known_absence() {
    assert!(!native("W04b"));
    assert!(!native("W06"));
}

/// A cyclic bound description (an agent bound to a partner bound back to
/// it) has no bottom; it is refused, never evaluated recursively.
#[test]
fn a_cyclic_bound_description_is_refused() {
    let mut c = Classes { known: Vec::new() };
    let partners = vec![(agent(MEK, vec![]), Some(0usize))];
    assert!(resolve(&mut c, &partners, &[(0, ON)]).is_err());
}
