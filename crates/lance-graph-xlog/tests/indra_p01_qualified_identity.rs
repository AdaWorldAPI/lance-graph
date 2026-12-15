//! IND-P01 (D-INDRA-POLYFILL-0): INDRA qualified identity as a structural
//! law over one entity identity and its independent incidence, decided by the
//! cube's n-ary bag grouping. No hash is computed; equality is coordinate
//! equality of bags.
//!
//! The law under test, as a comparison and never as a stored product:
//!
//! ```text
//! qualified identity(x) = one bag per dimension
//!   ENT   (grounded entity)              exactly one
//!   MOD   (type, residue, position, on)  bag, order-free, repeats kept
//!   ACT   (type, active)                 at most one; absent = unknown
//!   BOUND (partner class, bound)         bag; absent = unknown
//! x ≡ y  iff  every dimension's bags are equal
//! ```
//!
//! Shape: each dimension (and each statement role: MEMBER, SUBJ, FROM, TO) is
//! its own n-ary relation whose last column is the owner. No row says which
//! dimension it belongs to. Two descriptions are equal iff, in every
//! dimension relation, every incidence group holds both owners with equal
//! counts. That is read from `Cube::nary_groups` keys and group sizes; no row
//! is read back.
//!
//! A bound partner enters by the class its own identity was given first
//! (bottom-up, two levels here). A cyclic description has no bottom and is
//! refused, not evaluated. A Complex is a bag of MEMBER rows; a Conversion
//! has SUBJ, FROM and TO rows, so the roles cannot exchange members.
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

// Dimensions and roles: one relation each.
const ENT: usize = 0;
const MOD: usize = 1;
const ACT: usize = 2;
const BOUND: usize = 3;
const MEMBER: usize = 4;
const SUBJ: usize = 5;
const FROM: usize = 6;
const TO: usize = 7;
const DIMS: usize = 8;
/// Columns of an incidence per dimension, before the owner column.
const ARITY: [usize; DIMS] = [1, 4, 2, 2, 1, 1, 1, 3];

// Vocabulary symbols.
const NONE: u32 = 11;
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

const OWNER_X: u32 = 200;
const OWNER_Y: u32 = 201;

/// A description: the incidences of each dimension, input to the comparator.
#[derive(Clone, Default)]
struct Desc {
    dims: [Vec<Vec<u32>>; DIMS],
}

impl Desc {
    fn with(mut self, dim: usize, inc: &[u32]) -> Self {
        assert_eq!(inc.len(), ARITY[dim], "dimension {dim}");
        self.dims[dim].push(inc.to_vec());
        self
    }
}

fn agent(e: u32) -> Desc {
    Desc::default().with(ENT, &[e])
}

fn phos(d: Desc, res: u32, pos: u32, on: u32) -> Desc {
    d.with(MOD, &[PHOS, res, pos, on])
}

/// One dimension's bags of two owners are equal iff every incidence group
/// holds both owners, with equal counts.
fn same_dimension(dim: usize, x: &[Vec<u32>], y: &[Vec<u32>]) -> bool {
    if x.is_empty() && y.is_empty() {
        return true;
    }
    let rows: Vec<Vec<u32>> = x
        .iter()
        .map(|r| (r, OWNER_X))
        .chain(y.iter().map(|r| (r, OWNER_Y)))
        .map(|(r, o)| r.iter().copied().chain([o]).collect())
        .collect();
    let mut ids: Vec<u64> = rows.iter().flatten().map(|&v| u64::from(v)).collect();
    ids.sort_unstable();
    ids.dedup();
    let mut t = MapTable::new(1, 1);
    t.advance(
        1,
        1,
        vec![(TILE, Some(LocalMap::prepare(Width::W256, &ids).unwrap()))],
    );
    let mut cube = Cube::new(&t, &t.seal(), TILE, &[]).unwrap();
    let arity = ARITY[dim] + 1;
    let refs: Vec<&[u32]> = rows.iter().map(|r| r.as_slice()).collect();
    let id = cube.add_nary_relation(&t, arity, &refs).unwrap();
    let order: Vec<u8> = (0..arity as u8).collect();
    let g = cube.nary_groups(&t, id, &order, arity).unwrap();
    // The owner is the lowest digit of a group key, with its column's radix:
    // the two owners of one incidence are adjacent groups, and an incidence
    // only one owner holds is a group with no partner.
    let owners = cube.nary_radix(id).unwrap()[arity - 1] as u64;
    let mut b = 0;
    while b < g.len() {
        let (k, here) = g.bucket(b).unwrap();
        let Some((k2, there)) = (b + 1 < g.len()).then(|| g.bucket(b + 1).unwrap()) else {
            return false;
        };
        if k / owners != k2 / owners || here.len() != there.len() {
            return false;
        }
        b += 2;
    }
    true
}

fn same_bag(x: &Desc, y: &Desc) -> bool {
    (0..DIMS).all(|d| same_dimension(d, &x.dims[d], &y.dims[d]))
}

/// Bottom-up classification of a bound partner: the class of its identity
/// among the partners already classified, or a new class. Two levels only.
struct Classes {
    known: Vec<Desc>,
}

impl Classes {
    fn class_of(&mut self, partner: &Desc) -> u32 {
        for (i, k) in self.known.iter().enumerate() {
            if same_bag(k, partner) {
                return 100 + i as u32;
            }
        }
        self.known.push(partner.clone());
        100 + (self.known.len() - 1) as u32
    }
}

#[derive(Debug)]
struct Cycle;

/// Add BOUND incidences naming partners by index into `partners`; a partner
/// that reaches back to the agent has no bottom and is reported as a cycle
/// instead of being evaluated.
fn resolve(
    classes: &mut Classes,
    mut d: Desc,
    partners: &[(Desc, Option<usize>)],
    bound: &[(usize, u32)],
) -> Result<Desc, Cycle> {
    for &(p, on) in bound {
        let (desc, back) = &partners[p];
        if back.is_some() {
            return Err(Cycle);
        }
        d = d.with(BOUND, &[classes.class_of(desc), on]);
    }
    Ok(d)
}

fn with_bound(d: Desc, partners: &[Desc], bound: &[(usize, u32)]) -> Desc {
    let mut c = Classes { known: Vec::new() };
    let p: Vec<(Desc, Option<usize>)> = partners.iter().map(|d| (d.clone(), None)).collect();
    resolve(&mut c, d, &p, bound).unwrap()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Case {
    W01,
    W02,
    W03,
    W03b,
    W04,
    W04b,
    W05,
    W06,
    W07,
    W08,
    W08b,
    W09,
    W09b,
    W09c,
    W10,
    W11,
    W12,
    W13,
    W14,
    W15,
    W16,
}

/// (case, upstream `matches_key` equal, structural oracle equal), from the
/// upstream run (crosswalk §8).
const ORACLE: [(Case, bool, bool); 21] = [
    (Case::W01, true, true),
    (Case::W02, false, false),
    (Case::W03, false, false),
    (Case::W03b, false, false),
    (Case::W04, false, false),
    (Case::W04b, false, false),
    (Case::W05, false, false),
    (Case::W06, false, false),
    (Case::W07, false, false),
    (Case::W08, true, true),
    (Case::W08b, true, true),
    (Case::W09, false, false),
    (Case::W09b, false, false),
    (Case::W09c, false, false),
    (Case::W10, true, true),
    (Case::W11, false, false),
    (Case::W12, false, false),
    (Case::W13, true, false),
    (Case::W14, true, true),
    (Case::W15, false, false),
    (Case::W16, false, true),
];

/// The native verdict for every case.
fn native(case: Case) -> bool {
    let mek = agent(MEK);
    let mek_p = phos(agent(MEK), RES_S, POS_218, ON);
    let kinase = |on| agent(ERK).with(ACT, &[KINASE, on]);
    match case {
        Case::W01 => same_bag(
            &phos(phos(agent(ERK), RES_Y, POS_187, ON), RES_T, POS_185, ON),
            &phos(phos(agent(ERK), RES_T, POS_185, ON), RES_Y, POS_187, ON),
        ),
        Case::W02 => same_bag(
            &phos(agent(ERK), RES_Y, POS_187, ON),
            &agent(ERK).with(MOD, &[UBIQ, RES_Y, POS_187, ON]),
        ),
        Case::W03 => same_bag(
            &phos(agent(ERK), RES_Y, POS_187, ON),
            &phos(agent(ERK), RES_S, POS_187, ON),
        ),
        Case::W03b => same_bag(
            &phos(agent(ERK), RES_Y, POS_187, ON),
            &phos(agent(ERK), RES_Y, POS_185, ON),
        ),
        Case::W04 => same_bag(&kinase(ON), &kinase(OFF)),
        // Explicitly inactive vs activity unknown (no ACT incidence).
        Case::W04b => same_bag(&kinase(OFF), &agent(ERK)),
        Case::W05 => same_bag(
            &with_bound(agent(ERK), std::slice::from_ref(&mek), &[(0, ON)]),
            &with_bound(agent(ERK), std::slice::from_ref(&mek), &[(0, OFF)]),
        ),
        // Binding unknown (no BOUND incidence) vs explicitly unbound.
        Case::W06 => same_bag(
            &agent(ERK),
            &with_bound(agent(ERK), std::slice::from_ref(&mek), &[(0, OFF)]),
        ),
        Case::W07 => same_bag(&agent(ERK), &agent(ERK_OTHER)),
        // Same grounding, different surface names: one entity id.
        Case::W08 => same_bag(&agent(ERK), &agent(ERK)),
        Case::W08b => same_bag(&agent(NAME_ERK2), &agent(NAME_ERK2)),
        Case::W09 => same_bag(&phos(agent(ERK), RES_Y, POS_187, ON), &kinase(ON)),
        Case::W09b => same_bag(
            &phos(phos(agent(ERK), RES_Y, POS_187, ON), RES_Y, POS_187, ON),
            &phos(agent(ERK), RES_Y, POS_187, ON),
        ),
        // The partner's own state is part of the agent's identity.
        Case::W09c => {
            let mut c = Classes { known: Vec::new() };
            let a = agent(ERK).with(BOUND, &[c.class_of(&mek_p), ON]);
            let b = agent(ERK).with(BOUND, &[c.class_of(&mek), ON]);
            same_bag(&a, &b)
        }
        Case::W10 | Case::W11 => {
            let mut c = Classes { known: Vec::new() };
            let m = c.class_of(&mek);
            let e = c.class_of(&agent(ERK));
            let members = |ks: &[u32]| {
                ks.iter()
                    .fold(Desc::default(), |d, &k| d.with(MEMBER, &[k]))
            };
            if case == Case::W10 {
                same_bag(&members(&[m, e]), &members(&[e, m]))
            } else {
                same_bag(&members(&[m, m, e]), &members(&[m, e]))
            }
        }
        Case::W12 | Case::W13 => {
            let mut c = Classes { known: Vec::new() };
            let s = c.class_of(&mek);
            let e = c.class_of(&agent(ERK));
            let x = c.class_of(&agent(X));
            let y = c.class_of(&agent(Y));
            let conv = |subj: u32, from: &[u32], to: &[u32]| {
                let d = Desc::default().with(SUBJ, &[subj]);
                let d = from.iter().fold(d, |d, &k| d.with(FROM, &[k]));
                to.iter().fold(d, |d, &k| d.with(TO, &[k, NONE, NONE]))
            };
            if case == Case::W12 {
                // Conversion(MEK, from [X], to [Y]) vs (MEK, from [Y], to [X]).
                same_bag(&conv(s, &[x], &[y]), &conv(s, &[y], &[x]))
            } else {
                // Conversion(MEK, from [ERK], to [X]) vs (MEK, from [], to [ERK, X]).
                same_bag(&conv(s, &[e], &[x]), &conv(s, &[], &[e, x]))
            }
        }
        // Statement identity excludes evidence: the same statement rows.
        Case::W14 => {
            let st = Desc::default()
                .with(SUBJ, &[MEK])
                .with(TO, &[ERK, RES_T, POS_185]);
            same_bag(&st, &st)
        }
        // Identical evidence, different statements: residue and position differ.
        Case::W15 => same_bag(
            &Desc::default()
                .with(SUBJ, &[MEK])
                .with(TO, &[ERK, RES_T, POS_185]),
            &Desc::default()
                .with(SUBJ, &[MEK])
                .with(TO, &[ERK, RES_Y, POS_187]),
        ),
        // Two bound partners of one name, different states, in two orders.
        Case::W16 => {
            let bound = |first, second| {
                with_bound(
                    agent(ERK),
                    &[mek_p.clone(), mek.clone()],
                    &[(first, ON), (second, ON)],
                )
            };
            same_bag(&bound(0, 1), &bound(1, 0))
        }
    }
}

#[test]
fn native_identity_agrees_with_the_structural_oracle_on_every_case() {
    for (case, _, structural) in ORACLE {
        assert_eq!(native(case), structural, "{case:?}");
    }
}

#[test]
fn native_identity_agrees_with_upstream_except_the_two_refused_cases() {
    for (case, upstream, _) in ORACLE {
        let n = native(case);
        match case {
            // Upstream merges two different Conversions; the native role
            // relations keep them apart. Parity refused.
            Case::W13 => assert!(upstream && !n, "{case:?}"),
            // Upstream splits one agent by input order; the native bag does not.
            Case::W16 => assert!(!upstream && n, "{case:?}"),
            _ => assert_eq!(n, upstream, "{case:?}"),
        }
    }
}

/// Anti-vacuity: the cases discriminate in both directions.
#[test]
fn the_cases_hold_both_verdicts() {
    let equal = ORACLE.iter().filter(|c| native(c.0)).count();
    assert!(equal >= 5 && equal <= ORACLE.len() - 5, "{equal}");
}

/// Unknown is not absent: no ACT incidence and an explicit inactive one
/// differ, and so do no BOUND incidence and an explicit unbound one.
#[test]
fn unknown_state_is_not_known_absence() {
    assert!(!native(Case::W04b));
    assert!(!native(Case::W06));
}

/// A cyclic bound description (an agent bound to a partner bound back to
/// it) has no bottom; it is refused, never evaluated recursively.
#[test]
fn a_cyclic_bound_description_is_refused() {
    let mut c = Classes { known: Vec::new() };
    let partners = vec![(agent(MEK), Some(0usize))];
    assert!(resolve(&mut c, agent(ERK), &partners, &[(0, ON)]).is_err());
}
