//! Which LAB groups follow from a property, and which must be stored
//! (D-VCOMP-1's full-or-empty check, run over the LAB hydration export).
//!
//! A group's user set is derivable from a property when every block of users
//! sharing a value is either wholly in the group or wholly out of it. Its
//! exceptions are, per block, the smaller of the members in it and the
//! non-members in it: a law plus exactly those rows reproduces the group. A
//! block of one person is a list, not a law, so a law is admitted only when
//! each of its blocks holds more than one user.
//!
//! Two property sets are asked:
//! - **AD**: the parent OU, which AD has and the bulkUpload plan does not send
//!   (decision D2: no `onPremises*` attribute);
//! - **cloud**: `department` and whether the account is enabled, both of
//!   which the plan does send.
//!
//! Groups are read transitively: a Domain Local group's users are those of the
//! groups nested into it. The fixtures are the powershell-rs
//! `scripts/lab_hydrate.py` export (seed 1977), copied unchanged.

use std::collections::{BTreeMap, BTreeSet};

const LDIF: &str = include_str!("fixtures/lab-hydration/lab.ldif");

const DEPARTMENTS: [(&str, &str); 7] = [
    ("Empire", "Empire"),
    ("Jedi Order", "JediOrder"),
    ("Outer Rim", "OuterRim"),
    ("Rebel Alliance", "RebelAlliance"),
    ("Republic", "Republic"),
    ("Resistance", "Resistance"),
    ("Separatists", "Separatists"),
];

#[derive(Clone)]
struct User {
    department: String,
    office: String,
    /// The parent DN, lower case.
    ou: String,
    enabled: bool,
}

struct Lab {
    /// DN (lower case) → user.
    users: BTreeMap<String, User>,
    /// cn → member DNs (lower case).
    groups: BTreeMap<String, Vec<String>>,
    /// DN (lower case) → cn, for groups.
    group_dn: BTreeMap<String, String>,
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
    let mut groups = BTreeMap::new();
    let mut group_dn = BTreeMap::new();
    for e in &entries {
        let dn = e.dn.to_lowercase();
        if is(e, "user") {
            let uac: u32 = text(e, "userAccountControl").unwrap().parse().unwrap();
            users.insert(
                dn.clone(),
                User {
                    department: text(e, "department").unwrap_or_default(),
                    office: text(e, "physicalDeliveryOfficeName").unwrap_or_default(),
                    ou: dn.split_once(',').unwrap().1.to_string(),
                    enabled: uac & 2 == 0,
                },
            );
        } else if is(e, "group") {
            let cn = text(e, "cn").unwrap();
            let members = e
                .values("member")
                .iter()
                .map(|v| String::from_utf8(v.to_vec()).unwrap().to_lowercase())
                .collect();
            group_dn.insert(dn, cn.clone());
            groups.insert(cn, members);
        }
    }
    Lab {
        users,
        groups,
        group_dn,
    }
}

/// What a property set reads off a user.
type Key = fn(&User) -> String;

fn by_ou(u: &User) -> String {
    u.ou.clone()
}
fn by_department_enabled(u: &User) -> String {
    format!(
        "{}|{}",
        u.department,
        if u.enabled { "enabled" } else { "disabled" }
    )
}
fn by_department(u: &User) -> String {
    u.department.clone()
}
fn by_office(u: &User) -> String {
    u.office.clone()
}

struct Reading {
    /// Rows the law gets wrong: per block, min(members, non-members).
    exceptions: usize,
    /// The values whose blocks are mostly members, with each block's size.
    law: BTreeMap<String, usize>,
}

impl Reading {
    /// Derivable: no exception, a non-empty law, and no block of one person.
    fn derivable(&self) -> bool {
        self.exceptions == 0 && !self.law.is_empty() && self.law.values().all(|&n| n > 1)
    }
    fn law_values(&self) -> BTreeSet<&str> {
        self.law.keys().map(String::as_str).collect()
    }
}

impl Lab {
    /// The users of a group, through nested groups; a cycle is cut.
    fn users_of(&self, cn: &str) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        let mut seen = BTreeSet::new();
        let mut todo = vec![cn.to_string()];
        while let Some(g) = todo.pop() {
            if !seen.insert(g.clone()) {
                continue;
            }
            for m in &self.groups[&g] {
                if self.users.contains_key(m) {
                    out.insert(m.clone());
                } else {
                    todo.push(self.group_dn[m].clone());
                }
            }
        }
        out
    }

    fn read(&self, set: &BTreeSet<String>, key: Key) -> Reading {
        let mut blocks: BTreeMap<String, (usize, usize)> = BTreeMap::new();
        for (dn, u) in &self.users {
            let b = blocks.entry(key(u)).or_default();
            b.1 += 1;
            b.0 += usize::from(set.contains(dn));
        }
        Reading {
            exceptions: blocks.values().map(|&(i, s)| i.min(s - i)).sum(),
            law: blocks
                .into_iter()
                .filter(|(_, (i, s))| 2 * i > *s)
                .map(|(v, (_, s))| (v, s))
                .collect(),
        }
    }

    fn group(&self, cn: &str, key: Key) -> Reading {
        self.read(&self.users_of(cn), key)
    }
}

fn ou_of(dept: &str) -> String {
    format!("ou={},ou=people,dc=galaxy,dc=test", dept.to_lowercase())
}
fn enabled(dept: &str) -> String {
    format!("{dept}|enabled")
}

/// The department groups: the list, the role and the team.
fn department_groups(slug: &str) -> [String; 3] {
    [
        format!("DG_All_{slug}"),
        format!("GG_Role_{slug}_Member"),
        format!("SG_Team_{slug}"),
    ]
}

// In AD, each department's list, role group and team is exactly the users of
// its OU: a leaver moves out of the OU, a mover into another one.
#[test]
fn in_ad_every_department_group_follows_from_the_ou() {
    let lab = lab();
    for (dept, slug) in DEPARTMENTS {
        for cn in department_groups(slug) {
            let r = lab.group(&cn, by_ou);
            assert!(r.derivable(), "{cn}: {} exceptions", r.exceptions);
            assert_eq!(
                r.law_values(),
                BTreeSet::from([ou_of(dept).as_str()]),
                "{cn}"
            );
        }
    }
}

// The cloud has no OU here. The same groups follow from department and
// enabled together. Department alone is wrong by exactly the department's
// leavers, who keep their department and are disabled.
#[test]
fn in_the_cloud_the_same_groups_follow_from_department_and_enabled() {
    let lab = lab();
    let mut leavers_seen = 0;
    for (dept, slug) in DEPARTMENTS {
        let leavers = lab
            .users
            .values()
            .filter(|u| u.department == dept && !u.enabled)
            .count();
        leavers_seen += leavers;
        for cn in department_groups(slug) {
            let r = lab.group(&cn, by_department_enabled);
            assert!(r.derivable(), "{cn}: {} exceptions", r.exceptions);
            assert_eq!(
                r.law_values(),
                BTreeSet::from([enabled(dept).as_str()]),
                "{cn}"
            );
            assert_eq!(lab.group(&cn, by_department).exceptions, leavers, "{cn}");
        }
    }
    assert_eq!(leavers_seen, 16, "the 16 JML leavers");
}

// Read through their nesting, every read-only resource group and the
// all-staff list are laws over department and enabled: AGDLP's nesting
// carries the law up to the Domain Local group.
#[test]
fn read_groups_follow_through_their_nesting() {
    let lab = lab();
    let all: Vec<&str> = DEPARTMENTS.iter().map(|(d, _)| *d).collect();
    for (cn, depts) in [
        ("DG_All_Staff", all.clone()),
        ("DL_Res_Comms-Relay_RO", all),
        ("DL_Res_Holocron-Archive_RO", vec!["Jedi Order", "Republic"]),
        (
            "DL_Res_Fleet-Ops_RO",
            vec!["Empire", "Rebel Alliance", "Resistance"],
        ),
        ("DL_Res_Senate-Records_RO", vec!["Republic", "Separatists"]),
        ("DL_Res_Droid-Foundry_RO", vec!["Outer Rim", "Separatists"]),
    ] {
        assert!(
            lab.groups[cn].iter().all(|m| !lab.users.contains_key(m)),
            "{cn} nests only groups"
        );
        let r = lab.group(cn, by_department_enabled);
        assert!(r.derivable(), "{cn}: {} exceptions", r.exceptions);
        let want: Vec<String> = depts.iter().map(|d| enabled(d)).collect();
        assert_eq!(
            r.law_values(),
            want.iter().map(String::as_str).collect(),
            "{cn}"
        );
    }
}

// Leads, service groups and writers follow from no property the cloud has:
// every member is an exception, so these must be stored (or synced as
// memberships). The tier admin groups, Global and the Domain Local ones they
// nest into, follow from their OU in AD and from nothing the cloud has.
#[test]
fn leads_services_writers_and_admins_must_be_stored() {
    let lab = lab();
    let mut stored = Vec::new();
    for cn in lab.groups.keys() {
        let r = lab.group(cn, by_department_enabled);
        if r.derivable() {
            continue;
        }
        assert_eq!(
            r.exceptions,
            lab.users_of(cn).len(),
            "{cn}: every member is an exception"
        );
        stored.push(cn.as_str());
    }
    let mut want: Vec<String> = DEPARTMENTS
        .iter()
        .map(|(_, s)| format!("GG_Role_{s}_Lead"))
        .collect();
    want.extend(
        [
            "GG_Svc_CommsRelay",
            "GG_Svc_DroidFoundry",
            "GG_Svc_FleetOps",
            "GG_T0_Admins",
            "GG_T1_Admins",
            "GG_T2_Helpdesk",
            "DL_T0_Domain-Control_Admin",
            "DL_T1_Server-Ops_Admin",
            "DL_T2_Workstation-Support_Admin",
            "DL_Res_Comms-Relay_RW",
            "DL_Res_Droid-Foundry_RW",
            "DL_Res_Fleet-Ops_RW",
            "DL_Res_Holocron-Archive_RW",
            "DL_Res_Senate-Records_RW",
        ]
        .map(String::from),
    );
    want.sort();
    stored.sort();
    assert_eq!(stored, want);
    assert_eq!(
        lab.groups.len() - stored.len(),
        27,
        "27 of 48 groups are laws"
    );
    for (tier, cn) in [
        (0, "GG_T0_Admins"),
        (1, "GG_T1_Admins"),
        (2, "GG_T2_Helpdesk"),
        (0, "DL_T0_Domain-Control_Admin"),
        (1, "DL_T1_Server-Ops_Admin"),
        (2, "DL_T2_Workstation-Support_Admin"),
    ] {
        let r = lab.group(cn, by_ou);
        assert!(r.derivable(), "{cn} follows from its OU in AD");
        let ou = format!("ou=accounts,ou=tier {tier},ou=admin,dc=galaxy,dc=test");
        assert_eq!(r.law_values(), BTreeSet::from([ou.as_str()]));
    }
}

// A per-person property fits a small group with no exception and proves
// nothing: an office names one person per block. The one-person rule
// refuses it.
#[test]
fn a_per_person_property_is_a_list_not_a_law() {
    let lab = lab();
    for cn in [
        "GG_Role_JediOrder_Lead",
        "GG_Role_RebelAlliance_Lead",
        "GG_Role_Separatists_Lead",
    ] {
        let r = lab.group(cn, by_office);
        assert_eq!(r.exceptions, 0, "{cn}: office fits");
        assert!(
            r.law.values().all(|&n| n == 1),
            "{cn}: one person per office"
        );
        assert!(!r.derivable(), "{cn}: a list is refused");
    }
}

// Law plus exceptions reproduces a group, and only the exception is new
// information: one manual member, or one missing member, is one exception and
// leaves the law as it was.
#[test]
fn one_manual_change_is_one_exception_and_keeps_the_law() {
    let lab = lab();
    let team = lab.users_of("SG_Team_Empire");
    let law = lab.read(&team, by_department_enabled).law;

    let outsider = lab
        .users
        .iter()
        .find(|(_, u)| u.enabled && u.department == "Republic")
        .map(|(dn, _)| dn.clone())
        .unwrap();
    let mut added = team.clone();
    added.insert(outsider.clone());
    let r = lab.read(&added, by_department_enabled);
    assert_eq!((r.exceptions, &r.law), (1, &law));

    let mut removed = team.clone();
    removed.remove(team.iter().next().unwrap());
    let r = lab.read(&removed, by_department_enabled);
    assert_eq!((r.exceptions, &r.law), (1, &law));

    // Reproduce: the law's users, plus the added row, minus nothing.
    let rebuilt: BTreeSet<String> = lab
        .users
        .iter()
        .filter(|(_, u)| law.contains_key(&by_department_enabled(u)))
        .map(|(dn, _)| dn.clone())
        .chain([outsider])
        .collect();
    assert_eq!(rebuilt, added);
}
