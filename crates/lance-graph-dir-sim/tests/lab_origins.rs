//! Which groups each LAB role holder depends on: the origins fold of
//! D-CAUSE-0 (§2, §5), run over the AGDLP nesting of the LAB hydration export.
//!
//! A holder reaches a role along paths user → Global group → … → the role's
//! Domain Local group. For one holder and role, two sets are folded:
//! - **every**: the groups on every path. Losing one of them loses the role;
//! - **some**: the groups on any path.
//!
//! The fold walks the nesting once per holder, intersecting `every` and
//! uniting `some` where paths meet; it is checked against an enumeration of
//! the paths. Its prediction, that a role survives losing a group exactly when
//! the group is not in `every`, is checked by removing memberships.
//!
//! The fixtures are the powershell-rs `scripts/lab_hydrate.py` export (seed
//! 1977), copied unchanged.

use std::collections::{BTreeMap, BTreeSet};

const LDIF: &str = include_str!("fixtures/lab-hydration/lab.ldif");

/// The role a Domain Local group grants (as in `lab_rbac.rs`).
const ROLES: [(&str, &str); 13] = [
    ("DL_Res_Holocron-Archive_RO", "holocron_archive_reader"),
    ("DL_Res_Holocron-Archive_RW", "holocron_archive_writer"),
    ("DL_Res_Fleet-Ops_RO", "fleet_ops_reader"),
    ("DL_Res_Fleet-Ops_RW", "fleet_ops_writer"),
    ("DL_Res_Senate-Records_RO", "senate_records_reader"),
    ("DL_Res_Senate-Records_RW", "senate_records_writer"),
    ("DL_Res_Droid-Foundry_RO", "droid_foundry_reader"),
    ("DL_Res_Droid-Foundry_RW", "droid_foundry_writer"),
    ("DL_Res_Comms-Relay_RO", "comms_relay_reader"),
    ("DL_Res_Comms-Relay_RW", "comms_relay_writer"),
    ("DL_T0_Domain-Control_Admin", "t0_admin"),
    ("DL_T1_Server-Ops_Admin", "t1_admin"),
    ("DL_T2_Workstation-Support_Admin", "t2_helpdesk"),
];

type Set = BTreeSet<String>;

struct Lab {
    /// User DN (lower case) → cn.
    users: BTreeMap<String, String>,
    /// Member (user DN, or group cn) → the groups it is a direct member of.
    parents: BTreeMap<String, Set>,
}

fn lab() -> Lab {
    let entries = ogar_ad::ldif::parse(LDIF).unwrap();
    let text = |e: &ogar_ad::AdEntry, n: &str| {
        e.values(n)
            .first()
            .map(|v| String::from_utf8(v.to_vec()).unwrap())
    };
    let is =
        |e: &ogar_ad::AdEntry, class: &str| e.values("objectClass").contains(&class.as_bytes());
    let mut users = BTreeMap::new();
    let mut group_cn = BTreeMap::new();
    for e in &entries {
        if is(e, "user") {
            users.insert(e.dn.to_lowercase(), text(e, "cn").unwrap());
        } else if is(e, "group") {
            group_cn.insert(e.dn.to_lowercase(), text(e, "cn").unwrap());
        }
    }
    let mut parents: BTreeMap<String, Set> = BTreeMap::new();
    for e in entries.iter().filter(|e| is(e, "group")) {
        let cn = text(e, "cn").unwrap();
        for m in e.values("member") {
            let m = String::from_utf8(m.to_vec()).unwrap().to_lowercase();
            let key = group_cn.get(&m).cloned().unwrap_or(m);
            parents.entry(key).or_default().insert(cn.clone());
        }
    }
    Lab { users, parents }
}

/// `every` and `some` for each group a holder reaches.
#[derive(Clone, Debug, PartialEq)]
struct Origins {
    every: Set,
    some: Set,
}

impl Lab {
    fn parents_of(&self, node: &str) -> impl Iterator<Item = &String> {
        self.parents.get(node).into_iter().flatten()
    }

    /// The fold: one walk of the nesting from the holder. A group's origins are
    /// itself plus the meet (`every`: ∩, `some`: ∪) of the origins of the
    /// members it is reached through; reached directly, that meet is empty.
    /// The nesting is acyclic here; a cycle panics instead of looping.
    fn fold(&self, user: &str) -> BTreeMap<String, Origins> {
        // Reached groups in an order where every member comes before the
        // groups it is nested into.
        let mut order: Vec<String> = Vec::new();
        let mut state: BTreeMap<String, bool> = BTreeMap::new(); // false: open
        fn visit(lab: &Lab, g: &str, state: &mut BTreeMap<String, bool>, order: &mut Vec<String>) {
            match state.get(g) {
                Some(true) => return,
                Some(false) => panic!("nesting cycle through {g}"),
                None => {}
            }
            state.insert(g.to_string(), false);
            for p in lab.parents_of(g) {
                visit(lab, p, state, order);
            }
            state.insert(g.to_string(), true);
            order.push(g.to_string());
        }
        for g in self.parents_of(user) {
            visit(self, g, &mut state, &mut order);
        }
        order.reverse();
        let direct: Set = self.parents_of(user).cloned().collect();
        let mut out: BTreeMap<String, Origins> = BTreeMap::new();
        for g in &order {
            // The members of `g` this holder reaches it through.
            let via: Vec<&Origins> = order
                .iter()
                .filter(|q| self.parents_of(q).any(|p| p == g))
                .filter_map(|q| out.get(q))
                .collect();
            // A direct membership is a path of `g` alone, so its meet is empty.
            let mut every = if direct.contains(g) {
                Set::new()
            } else {
                via.iter().skip(1).fold(via[0].every.clone(), |acc, o| {
                    acc.intersection(&o.every).cloned().collect()
                })
            };
            let mut some: Set = via.iter().flat_map(|o| o.some.iter().cloned()).collect();
            every.insert(g.clone());
            some.insert(g.clone());
            out.insert(g.clone(), Origins { every, some });
        }
        out
    }

    /// Every path from the holder to `target`, as the groups on it.
    fn paths(&self, node: &str, target: &str, seen: &mut Vec<String>) -> Vec<Vec<String>> {
        let mut out = Vec::new();
        for g in self.parents_of(node).cloned().collect::<Vec<_>>() {
            if seen.contains(&g) {
                continue;
            }
            if g == target {
                out.push(vec![g]);
                continue;
            }
            seen.push(g.clone());
            for mut p in self.paths(&g, target, seen) {
                p.insert(0, g.clone());
                out.push(p);
            }
            seen.pop();
        }
        out
    }

    fn user(&self, cn: &str) -> String {
        self.users.iter().find(|(_, c)| *c == cn).unwrap().0.clone()
    }

    /// The role's groups a holder needs, other than the role's own DL.
    fn needs(&self, user: &str, dl: &str) -> Option<Set> {
        self.fold(user)
            .get(dl)
            .map(|o| o.every.iter().filter(|g| *g != dl).cloned().collect())
    }
}

/// Every (holder, role) pair with its origins.
fn holders(lab: &Lab) -> Vec<(String, &'static str, &'static str, Origins)> {
    let mut out = Vec::new();
    for u in lab.users.keys() {
        let f = lab.fold(u);
        for (dl, role) in ROLES {
            if let Some(o) = f.get(dl) {
                out.push((u.clone(), dl, role, o.clone()));
            }
        }
    }
    out
}

// The fold gives what enumerating every path gives, for every holder and
// role: `every` is the intersection of the paths, `some` their union.
#[test]
fn the_fold_equals_the_enumeration() {
    let lab = lab();
    let all = holders(&lab);
    assert_eq!(all.len(), 462);
    let mut paths_per_pair: BTreeMap<usize, usize> = BTreeMap::new();
    for (u, dl, role, o) in &all {
        let ps = lab.paths(u, dl, &mut Vec::new());
        assert!(!ps.is_empty(), "{role}");
        let every: Set = ps
            .iter()
            .skip(1)
            .fold(ps[0].iter().cloned().collect(), |acc: Set, p| {
                acc.intersection(&p.iter().cloned().collect())
                    .cloned()
                    .collect()
            });
        let some: Set = ps.iter().flatten().cloned().collect();
        assert_eq!(o, &Origins { every, some }, "{role}");
        *paths_per_pair.entry(ps.len()).or_default() += 1;
    }
    assert_eq!(paths_per_pair, BTreeMap::from([(1, 444), (2, 18)]));
}

// AGDLP in the fold: apart from the role's DL, a holder needs exactly one
// group, and it is a Global group. 444 of 462 holdings hinge on it.
#[test]
fn a_holding_hinges_on_at_most_one_global_group() {
    let lab = lab();
    let mut hinged = 0;
    for (_, dl, role, o) in holders(&lab) {
        let needs: Vec<&String> = o.every.iter().filter(|g| *g != dl).collect();
        assert!(needs.len() <= 1, "{role}: {needs:?}");
        if let [g] = needs.as_slice() {
            assert!(g.starts_with("GG_"), "{role} hinges on {g}");
            hinged += 1;
        }
    }
    assert_eq!(hinged, 444);
}

// The 18 holdings that hinge on no single group are leads reading a resource
// through both their department's Lead and Member groups.
#[test]
fn only_leads_read_through_two_groups() {
    let lab = lab();
    let redundant: Vec<_> = holders(&lab)
        .into_iter()
        .filter(|(_, dl, _, o)| o.every.len() == 1 && o.every.contains(*dl))
        .collect();
    assert_eq!(redundant.len(), 18);
    for (u, dl, role, o) in &redundant {
        assert!(role.ends_with("_reader"), "{role}");
        let via: Vec<&String> = o.some.iter().filter(|g| g != dl).collect();
        let [a, b] = via.as_slice() else {
            panic!("{role}: {via:?}")
        };
        let dept = a
            .strip_prefix("GG_Role_")
            .unwrap()
            .strip_suffix("_Lead")
            .unwrap();
        assert_eq!(b.as_str(), format!("GG_Role_{dept}_Member"));
        assert!(lab.parents_of(u).any(|g| g == *a) && lab.parents_of(u).any(|g| g == *b));
    }
}

// The fold's prediction holds under intervention: a role survives losing a
// group exactly when the group is not in `every`. A lead taken out of the
// Member group still reads through the Lead group; a member taken out of it
// does not.
#[test]
fn removing_a_group_removes_the_role_exactly_when_the_fold_says_so() {
    let mut lab = lab();
    let dl = "DL_Res_Comms-Relay_RO";
    let lead = lab.user("Anakin Skywalker");
    let member = lab
        .users
        .keys()
        .find(|u| {
            lab.needs(u, dl)
                .is_some_and(|n| n == Set::from(["GG_Role_Empire_Member".to_string()]))
        })
        .unwrap()
        .clone();
    assert_eq!(lab.needs(&lead, dl), Some(Set::new()));

    // Every (holder, group) removal over the Empire's people agrees with the
    // fold made before it.
    let empire: Vec<String> = lab
        .users
        .keys()
        .filter(|u| u.contains(",ou=empire,ou=people,"))
        .cloned()
        .collect();
    let mut checked = 0;
    for u in &empire {
        let before = lab.fold(u);
        for g in lab.parents_of(u).cloned().collect::<Vec<_>>() {
            let saved = lab.parents.clone();
            lab.parents.get_mut(u).unwrap().remove(&g);
            let after = lab.fold(u);
            for (dl, role) in ROLES {
                let Some(o) = before.get(dl) else { continue };
                assert_eq!(
                    after.contains_key(dl),
                    !o.every.contains(&g),
                    "{role} without {g}"
                );
                checked += 1;
            }
            lab.parents = saved;
        }
    }
    assert!(checked > 100, "{checked}");

    for (who, keeps) in [(&lead, true), (&member, false)] {
        lab.parents
            .get_mut(who)
            .unwrap()
            .remove("GG_Role_Empire_Member");
        assert_eq!(lab.fold(who).contains_key(dl), keeps);
    }
}
