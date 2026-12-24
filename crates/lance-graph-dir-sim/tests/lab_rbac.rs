//! Role-based access over the LAB hydration population (`actors`, feature
//! `rbac`): who holds which resource role, read through SID chains from one
//! version of the authority's group-role policy.
//!
//! AGDLP puts permissions on Domain Local groups only. The policy below grants
//! each `DL_Res_<Resource>_RO` / `_RW` a reader / writer role, and each tier's
//! `DL_T<N>_<resource>_Admin` that tier's admin role. Every other security
//! group (Global role groups, teams, service groups) is read as granting
//! nothing: a principal reaches a role only through its Global group's nesting
//! into the DL, so the SID chain is the AGDLP chain.
//!
//! The fixtures are the powershell-rs `scripts/lab_hydrate.py` export (seed
//! 1977), copied unchanged.
#![cfg(feature = "rbac")]

use std::collections::{BTreeMap, BTreeSet};

use lance_graph_contract::rbac::RoleId;
use lance_graph_contract::rbac_plug::RbacBinding;
use lance_graph_dir_sim::actors::{GroupRoles, RoleEvidence, RoleImpact, ViewActors};
use lance_graph_dir_sim::observe::{ad_memberships, from_ad};
use lance_graph_dir_sim::*;
use ogar_dir_core::{DirectoryScope, Dn128, Guid128, OuDictionary, ValuePool};
use ogar_dir_sim::{Change, EvidenceRef, RuleId};
use ogar_rbac::group_policy::{GrantProvenance, GroupRolePolicy, PolicyChange};

const LDIF: &str = include_str!("fixtures/lab-hydration/lab.ldif");
const DOMAIN: Guid128 = Guid128([0x6C; 16]);

/// The role a Domain Local group grants, by its name.
fn role_of(dl: &str) -> Option<RoleId> {
    Some(match dl {
        "DL_Res_Holocron-Archive_RO" => "holocron_archive_reader",
        "DL_Res_Holocron-Archive_RW" => "holocron_archive_writer",
        "DL_Res_Fleet-Ops_RO" => "fleet_ops_reader",
        "DL_Res_Fleet-Ops_RW" => "fleet_ops_writer",
        "DL_Res_Senate-Records_RO" => "senate_records_reader",
        "DL_Res_Senate-Records_RW" => "senate_records_writer",
        "DL_Res_Droid-Foundry_RO" => "droid_foundry_reader",
        "DL_Res_Droid-Foundry_RW" => "droid_foundry_writer",
        "DL_Res_Comms-Relay_RO" => "comms_relay_reader",
        "DL_Res_Comms-Relay_RW" => "comms_relay_writer",
        "DL_T0_Domain-Control_Admin" => "t0_admin",
        "DL_T1_Server-Ops_Admin" => "t1_admin",
        "DL_T2_Workstation-Support_Admin" => "t2_helpdesk",
        _ => return None,
    })
}

struct Lab {
    obs: Observation,
    dict: OuDictionary,
    /// cn → (guid, DN lower-cased) for every user and group.
    by_cn: BTreeMap<String, (Guid128, String)>,
    /// Every security group (`groupType` < 0) by cn.
    security: Vec<String>,
}

fn lab() -> Lab {
    let entries = ogar_ad::ldif::parse(LDIF).unwrap();
    let mut dict = OuDictionary::new();
    let mut pool = ValuePool::new();
    let records: Vec<_> = entries
        .iter()
        .map(|e| {
            ogar_ad::encode(e, DOMAIN, &mut dict, &mut pool, 0)
                .unwrap()
                .record
        })
        .collect();
    let mut obs = from_ad(DirectoryScope(DOMAIN), &records, &pool).unwrap();
    let m = ad_memberships(&entries);
    assert!(m.unresolved.is_empty());
    obs.members.extend(m.pairs());
    let text = |e: &ogar_ad::AdEntry, n: &str| {
        e.values(n)
            .first()
            .map(|v| String::from_utf8(v.to_vec()).unwrap())
    };
    let mut by_cn = BTreeMap::new();
    let mut security = Vec::new();
    for e in &entries {
        let Some(cn) = text(e, "cn") else { continue };
        let g = Guid128::from_ms_bytes(e.values("objectGUID")[0]).unwrap();
        if text(e, "groupType").is_some_and(|t| t.starts_with('-')) {
            security.push(cn.clone());
        }
        by_cn.insert(cn, (g, e.dn.to_lowercase()));
    }
    Lab {
        obs,
        dict,
        by_cn,
        security,
    }
}

impl Lab {
    fn g(&self, cn: &str) -> Guid128 {
        self.by_cn[cn].0
    }

    /// The users directly under `ou` (lower case, below the naming context).
    fn under(&self, ou: &str) -> Vec<Guid128> {
        let suffix = format!(",{ou},dc=galaxy,dc=test");
        let depth = suffix.matches(",ou=").count();
        self.by_cn
            .values()
            .filter(|(_, dn)| dn.ends_with(&suffix) && dn.matches(",ou=").count() == depth)
            .map(|(g, _)| *g)
            .filter(|g| {
                self.obs
                    .nodes
                    .iter()
                    .any(|(n, o)| n == g && o.kind == NodeKind::User)
            })
            .collect()
    }

    /// One version of the group-role policy: roles on the DL groups only; and
    /// the grants it reads, with every other security group read as granting
    /// nothing (AGDLP).
    fn grants(&self) -> GroupRoles {
        let by = |e: &str| GrantProvenance {
            by: "lab-iam-owner".into(),
            evidence: e.into(),
            at_ms: 1,
        };
        let mut policy = GroupRolePolicy::new();
        for cn in &self.security {
            if let Some(role) = role_of(cn) {
                policy
                    .apply(
                        PolicyChange::Grant {
                            group: self.g(cn),
                            role,
                        },
                        by("AGDLP: permissions on Domain Local groups"),
                    )
                    .unwrap();
            }
        }
        let mut grants = GroupRoles::from_policy(&policy.as_of(policy.head()).unwrap());
        for cn in &self.security {
            if role_of(cn).is_none() {
                grants.read(self.g(cn), &[]);
            }
        }
        grants
    }
}

fn binding() -> RbacBinding {
    let lab = lab();
    let roles: BTreeSet<RoleId> = lab.security.iter().filter_map(|cn| role_of(cn)).collect();
    RbacBinding::new(
        "lab",
        vec![],
        roles.into_iter().map(|r| (r, vec![])).collect(),
        vec![],
    )
}

fn roles(lab: &Lab, view: &View<'_>, who: &Guid128) -> BTreeSet<RoleId> {
    let a = ViewActors::for_principal(view, who, &lab.grants(), &binding());
    assert!(
        a.unread_groups().is_empty(),
        "every SID the principal carries was read"
    );
    a.roles().iter().copied().collect()
}

/// The LAB's departments: display name, OU name (lower case) and group slug.
const DEPARTMENTS: [(&str, &str, &str); 7] = [
    ("Empire", "empire", "Empire"),
    ("Jedi Order", "jedi order", "JediOrder"),
    ("Outer Rim", "outer rim", "OuterRim"),
    ("Rebel Alliance", "rebel alliance", "RebelAlliance"),
    ("Republic", "republic", "Republic"),
    ("Resistance", "resistance", "Resistance"),
    ("Separatists", "separatists", "Separatists"),
];

/// The resource roles a department's member (and lead) should hold, written
/// out from the LAB's resource table (powershell-rs `RESOURCES`), not read
/// from the directory: `(resource, department, member role, lead role)`.
const ACCESS: &[(&str, &str, &str, &str)] = &[
    ("holocron_archive", "Jedi Order", "reader", "writer"),
    ("holocron_archive", "Republic", "reader", "reader"),
    ("fleet_ops", "Empire", "reader", "writer"),
    ("fleet_ops", "Rebel Alliance", "reader", "writer"),
    ("fleet_ops", "Resistance", "reader", "writer"),
    ("senate_records", "Republic", "reader", "writer"),
    ("senate_records", "Separatists", "reader", "reader"),
    ("droid_foundry", "Separatists", "reader", "writer"),
    ("droid_foundry", "Outer Rim", "reader", "reader"),
];

/// Every role the policy grants, so a computed name maps back to its
/// `&'static str`.
const ROLES: &[RoleId] = &[
    "holocron_archive_reader",
    "holocron_archive_writer",
    "fleet_ops_reader",
    "fleet_ops_writer",
    "senate_records_reader",
    "senate_records_writer",
    "droid_foundry_reader",
    "droid_foundry_writer",
    "comms_relay_reader",
    "comms_relay_writer",
    "t0_admin",
    "t1_admin",
    "t2_helpdesk",
];

fn role(name: &str) -> RoleId {
    ROLES
        .iter()
        .copied()
        .find(|r| *r == name)
        .unwrap_or_else(|| panic!("unknown role {name}"))
}

/// What a member (or lead) of `dept` should hold: its resources' roles, and
/// the relay every department reads.
fn expected(dept: &str, lead: bool) -> BTreeSet<RoleId> {
    let mut want = BTreeSet::from([role("comms_relay_reader")]);
    for (res, d, member, lead_role) in ACCESS {
        if *d == dept {
            want.insert(role(&format!("{res}_{member}")));
            if lead {
                want.insert(role(&format!("{res}_{lead_role}")));
            }
        }
    }
    want
}

// Every department's people hold exactly their department's resource roles,
// through Global role group → Domain Local group; leads add the lead role's
// access. Teams and lists grant nothing.
#[test]
fn people_hold_their_departments_resource_roles() {
    let lab = lab();
    let mut st = VersionStore::new();
    let v = st.observe("ad", 0, lab.obs.clone()).unwrap();
    let view = st.view(v).unwrap();
    let mut checked = 0;
    for (dept, ou, slug) in DEPARTMENTS {
        let leads: BTreeSet<Guid128> = view
            .members_transitive(&lab.g(&format!("GG_Role_{slug}_Lead")))
            .into_iter()
            .collect();
        let people = lab.under(&format!("ou={ou},ou=people"));
        assert!(!people.is_empty(), "{dept}");
        for who in &people {
            assert_eq!(
                roles(&lab, &view, who),
                expected(dept, leads.contains(who)),
                "{dept}"
            );
            checked += 1;
        }
    }
    assert!(checked > 150, "{checked}");
}

// Each tier's admin accounts hold exactly that tier's admin role; no person
// in any department holds an admin role; leavers hold nothing; a service
// account holds exactly the writer role of the resource its own `GG_Svc_*`
// group is nested into.
#[test]
fn admin_service_and_leaver_roles_stay_apart() {
    let lab = lab();
    let mut st = VersionStore::new();
    let v = st.observe("ad", 0, lab.obs.clone()).unwrap();
    let view = st.view(v).unwrap();
    for (ou, admin_role) in [
        ("ou=accounts,ou=tier 0,ou=admin", "t0_admin"),
        ("ou=accounts,ou=tier 1,ou=admin", "t1_admin"),
        ("ou=accounts,ou=tier 2,ou=admin", "t2_helpdesk"),
    ] {
        let accounts = lab.under(ou);
        assert!(!accounts.is_empty(), "{ou}");
        for who in accounts {
            assert_eq!(
                roles(&lab, &view, &who),
                BTreeSet::from([admin_role]),
                "{ou}"
            );
        }
    }
    let admin = |r: &&str| r.starts_with("t0") || r.starts_with("t1") || r.starts_with("t2");
    for (_, ou, _) in DEPARTMENTS {
        for who in lab.under(&format!("ou={ou},ou=people")) {
            assert!(!roles(&lab, &view, &who).iter().any(admin), "{ou}");
        }
    }
    let leavers = lab.under("ou=leavers,ou=people");
    assert!(!leavers.is_empty());
    for who in leavers {
        assert!(roles(&lab, &view, &who).is_empty());
    }
    let name_of: BTreeMap<Guid128, &str> = lab
        .by_cn
        .iter()
        .map(|(cn, (g, _))| (*g, cn.as_str()))
        .collect();
    let svc = lab.under("ou=service accounts");
    assert!(!svc.is_empty());
    for who in svc {
        let groups: Vec<&str> = lab
            .obs
            .members
            .iter()
            .filter(|(m, _)| *m == who)
            .map(|(_, g)| name_of[g])
            .collect();
        let [group] = groups.as_slice() else {
            panic!("a service account holds one group: {groups:?}");
        };
        let resource = ["Droid-Foundry", "Comms-Relay", "Fleet-Ops"]
            .into_iter()
            .find(|r| *group == format!("GG_Svc_{}", r.replace('-', "")))
            .unwrap_or_else(|| panic!("{group} is not a service group"));
        // Spelled from the resource's name, not read back from the policy
        // table under test.
        let want = role(&format!(
            "{}_writer",
            resource.to_lowercase().replace('-', "_")
        ));
        assert_eq!(roles(&lab, &view, &who), BTreeSet::from([want]), "{group}");
    }
}

struct Propose(Vec<Change>);
impl Rule for Propose {
    fn id(&self) -> RuleId {
        RuleId {
            name: "LabJml",
            version: 1,
        }
    }
    fn propose(&self, _: &View<'_>, _: &[EvidenceRef]) -> Vec<Change> {
        self.0.clone()
    }
}

// A simulated mover (Empire → Republic): RoleImpact, read on each version,
// shows exactly the access the move takes and gives.
#[test]
fn a_mover_loses_and_gains_exactly_the_departments_roles() {
    let mut lab = lab();
    let republic = Dn128::from_ou_hhtl(&lab.dict.intern(&["People", "Republic"]).unwrap()).unwrap();
    let mut st = VersionStore::new();
    let v = st.observe("ad", 0, lab.obs.clone()).unwrap();
    let view = st.view(v).unwrap();
    let leads: BTreeSet<Guid128> = view
        .members_transitive(&lab.g("GG_Role_Empire_Lead"))
        .into_iter()
        .collect();
    let who = lab
        .under("ou=empire,ou=people")
        .into_iter()
        .find(|g| !leads.contains(g))
        .unwrap();
    let state = view.node_state(&who).unwrap();
    let direct: Vec<Guid128> = lab
        .obs
        .members
        .iter()
        .filter(|(m, _)| *m == who)
        .map(|(_, g)| *g)
        .collect();
    let mut changes: Vec<Change> = direct
        .iter()
        .map(|&group| Change::RemoveMembership { user: who, group })
        .collect();
    for cn in [
        "GG_Role_Republic_Member",
        "DG_All_Republic",
        "SG_Team_Republic",
    ] {
        changes.push(Change::AddMembership {
            user: who,
            group: lab.g(cn),
        });
    }
    changes.push(Change::SetLocation {
        node: who,
        from: state.dn,
        to: Some(republic),
    });
    drop(view);
    let s = st.simulate(v, &Propose(changes), &[]).unwrap();
    let (before, after) = (st.view(v).unwrap(), st.view(s).unwrap());
    let (grants, b) = (lab.grants(), binding());
    // The whole role set on each side, exactly: an Empire member before, a
    // Republic member after.
    let had = expected("Empire", false);
    let has = expected("Republic", false);
    assert_eq!(roles(&lab, &before, &who), had);
    assert_eq!(roles(&lab, &after, &who), has);
    // RoleImpact agrees on every role the policy grants: lost exactly where
    // the Empire had it and the Republic does not, gained the other way,
    // held where both have it, and no other role moves.
    for &r in ROLES {
        let impact = RoleImpact::between(&before, &after, &who, r, &grants, &b);
        assert_eq!(
            impact.is_lost(),
            had.contains(r) && !has.contains(r),
            "{r} lost"
        );
        assert_eq!(
            impact.is_gained(),
            !had.contains(r) && has.contains(r),
            "{r} gained"
        );
        assert_eq!(impact.before.is_held(), had.contains(r), "{r} before");
        assert_eq!(impact.after.is_held(), has.contains(r), "{r} after");
    }
    assert!(had.contains("fleet_ops_reader") && has.contains("holocron_archive_reader"));
    // The witness of a gained role names the DL and the SID chain through the
    // new Global group.
    let RoleEvidence::Held { grant, path } =
        grants.role_evidence(&after, &who, "senate_records_reader", &b)
    else {
        panic!("held after the move");
    };
    assert_eq!(grant, lab.g("DL_Res_Senate-Records_RO"));
    assert!(path.groups().contains(&lab.g("GG_Role_Republic_Member")));
}

// A simulated leaver loses every role it held: the stripped memberships take
// each SID chain away.
#[test]
fn a_leaver_loses_every_role() {
    let lab = lab();
    let mut st = VersionStore::new();
    let v = st.observe("ad", 0, lab.obs.clone()).unwrap();
    let view = st.view(v).unwrap();
    let who = lab.under("ou=jedi order,ou=people")[0];
    let held = roles(&lab, &view, &who);
    assert!(!held.is_empty());
    let changes: Vec<Change> = lab
        .obs
        .members
        .iter()
        .filter(|(m, _)| *m == who)
        .map(|(_, group)| Change::RemoveMembership {
            user: who,
            group: *group,
        })
        .collect();
    drop(view);
    let s = st.simulate(v, &Propose(changes), &[]).unwrap();
    let (before, after) = (st.view(v).unwrap(), st.view(s).unwrap());
    let (grants, b) = (lab.grants(), binding());
    for role in held {
        assert!(
            RoleImpact::between(&before, &after, &who, role, &grants, &b).is_lost(),
            "{role}"
        );
    }
    assert!(roles(&lab, &after, &who).is_empty());
}
