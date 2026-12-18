//! The LAB hydration (powershell-rs `scripts/lab_hydrate.py`, seed 1977) as
//! the directory simulation reads it: one tiered-IAM population, exported
//! twice — as Active Directory (`ldifde -f` shape) and as Microsoft Graph
//! after an Entra Connect sync of the LAB scope — observed, compared,
//! projected back to AD, and changed by a simulated leaver.
//!
//! The fixtures are copied unchanged from powershell-rs
//! `fixtures/lab-hydration/`; `manifest.json` carries their SHA-256 and the
//! sources (character names: akabab/starwars-api, MIT).

use lance_graph_dir_sim::ad::{project, to_ldif, Origin, Source};
use lance_graph_dir_sim::observe::{ad_memberships, from_ad, from_graph, GroupMembers};
use lance_graph_dir_sim::*;
use ogar_dir_core::{DirRecord, DirectoryScope, Dn128, Guid128, OuDictionary, ValuePool};
use ogar_dir_sim::{
    Change, EvidenceRef, MailboxState, Operation, Recipient, RemoteKind, RemoteMailbox,
    RemoteMailboxOp, RuleId, VersionId,
};
use std::collections::{BTreeMap, BTreeSet, HashSet};

const LDIF: &str = include_str!("fixtures/lab-hydration/lab.ldif");
const USERS: &str = include_str!("fixtures/lab-hydration/graph-users.json");
const GROUPS: &str = include_str!("fixtures/lab-hydration/graph-groups.json");
const MEMBERS: &str = include_str!("fixtures/lab-hydration/graph-members.json");
const MANIFEST: &str = include_str!("fixtures/lab-hydration/manifest.json");
const JML: &str = include_str!("fixtures/lab-hydration/jml.json");
const NC: &str = "DC=galaxy,DC=test";

fn manifest() -> serde_json::Value {
    serde_json::from_str(MANIFEST).unwrap()
}

fn placeholder(key: &str) -> Guid128 {
    Guid128::parse(manifest()[key].as_str().unwrap()).unwrap()
}

fn count(key: &str) -> usize {
    manifest()["counts"][key].as_u64().unwrap() as usize
}

/// The AD side: entries, records, the observation with its memberships, and
/// the `cn → objectGUID` index the assertions name objects by.
struct Ad {
    entries: Vec<ogar_ad::AdEntry>,
    obs: Observation,
    dict: OuDictionary,
    by_cn: BTreeMap<String, Guid128>,
}

fn ad() -> Ad {
    let entries = ogar_ad::ldif::parse(LDIF).unwrap();
    let domain = placeholder("domain_guid_placeholder");
    let mut dict = OuDictionary::new();
    let mut pool = ValuePool::new();
    let records: Vec<DirRecord> = entries
        .iter()
        .map(|e| {
            ogar_ad::encode(e, domain, &mut dict, &mut pool, 0)
                .unwrap()
                .record
        })
        .collect();
    let mut obs = from_ad(DirectoryScope(domain), &records, &pool).unwrap();
    let m = ad_memberships(&entries);
    assert!(m.unresolved.is_empty(), "{:?}", m.unresolved);
    obs.members.extend(m.pairs());
    let by_cn = entries
        .iter()
        .filter_map(|e| {
            let cn = e.values("cn");
            let g = e.values("objectGUID");
            Some((
                String::from_utf8(cn.first()?.to_vec()).ok()?,
                Guid128::from_ms_bytes(g.first()?).ok()?,
            ))
        })
        .collect();
    Ad {
        entries,
        obs,
        dict,
        by_cn,
    }
}

fn sam_of(entries: &[ogar_ad::AdEntry], g: &Guid128) -> String {
    let e = entries
        .iter()
        .find(|e| {
            e.values("objectGUID")
                .first()
                .and_then(|b| Guid128::from_ms_bytes(b).ok())
                == Some(*g)
        })
        .unwrap();
    String::from_utf8(e.values("sAMAccountName")[0].to_vec()).unwrap()
}

fn users_under<'a>(a: &'a Ad, ou: &str) -> impl Iterator<Item = Guid128> + 'a {
    let suffix = format!(",{ou},{NC}").to_lowercase();
    a.entries
        .iter()
        .filter(move |e| {
            e.dn.to_lowercase().ends_with(&suffix)
                && e.values("objectClass").iter().any(|c| *c == b"user")
        })
        .map(|e| Guid128::from_ms_bytes(e.values("objectGUID")[0]).unwrap())
}

#[test]
fn the_ad_export_is_observed_whole() {
    let a = ad();
    let users = a
        .obs
        .nodes
        .iter()
        .filter(|(_, n)| n.kind == NodeKind::User)
        .count();
    assert_eq!(users, count("users"));
    assert_eq!(a.obs.nodes.len() - users, count("groups"));
    assert_eq!(a.obs.members.len(), count("memberships"));
    assert!(
        a.obs.nodes.iter().all(|(_, n)| n.dn.is_some()),
        "every object is located"
    );
    // groupType was read (schema v7): security and distribution groups differ.
    let node = |cn: &str| {
        &a.obs
            .nodes
            .iter()
            .find(|(g, _)| *g == a.by_cn[cn])
            .unwrap()
            .1
    };
    assert_eq!(node("GG_Role_JediOrder_Member").security, Some(true));
    assert_eq!(node("DL_Res_Holocron-Archive_RW").security, Some(true));
    assert_eq!(node("DG_All_Staff").security, Some(false));
}

// The observed LAB is a valid directory: no dangling membership, no duplicate
// or conflicting address, every remote mailbox routed at
// `{alias}@{tenant}.mail.onmicrosoft.com` and holding its routing address as a
// proxy. (A LAB routed at another domain fails here with `RoutingMismatch`.)
#[test]
fn the_observed_lab_validates() {
    let a = ad();
    let mut st = VersionStore::new();
    let v = st.observe("ad", 0, a.obs.clone()).unwrap();
    let view = st.view(v).unwrap();
    assert_eq!(lance_graph_dir_sim::validate::validate(&view), vec![]);
    // Every person is a mail recipient; no admin or service account is.
    let people: Vec<Guid128> = users_under(&a, "OU=People")
        .filter(|g| view.node_state(g).unwrap().active == Some(true))
        .collect();
    assert!(!people.is_empty());
    assert!(people.iter().all(|g| view.is_mail_recipient(g)));
    for ou in ["OU=Service Accounts", "OU=Accounts,OU=Tier 0,OU=Admin"] {
        assert!(
            users_under(&a, ou).all(|g| !view.is_mail_recipient(&g)),
            "{ou}"
        );
    }
    // Leavers: a removed mailbox receives nothing; a mailbox converted to a
    // shared mailbox still receives, though the account is disabled.
    let (shared, removed) = leavers_by_mode(&a);
    assert!(!shared.is_empty() && !removed.is_empty());
    assert!(removed.iter().all(|g| !view.is_mail_recipient(g)));
    assert!(shared.iter().all(|g| view.is_mail_recipient(g)));
}

/// The leavers whose mailbox was converted to a shared mailbox
/// (`msExchRemoteRecipientType` 97) and those whose mailbox was removed (8).
fn leavers_by_mode(a: &Ad) -> (Vec<Guid128>, Vec<Guid128>) {
    let leavers: HashSet<Guid128> = users_under(a, "OU=Leavers,OU=People").collect();
    let mode = |code: &[u8]| -> Vec<Guid128> {
        a.entries
            .iter()
            .filter(|e| e.values("msExchRemoteRecipientType").first() == Some(&code))
            .map(|e| Guid128::from_ms_bytes(e.values("objectGUID")[0]).unwrap())
            .filter(|g| leavers.contains(g))
            .collect()
    };
    (mode(b"97"), mode(b"8"))
}

// A leaver whose mailbox was kept is a disabled account holding a shared
// mailbox: it holds no group (stripped, backed up to `info`), its
// addresses still route to it, and the record says why
// (`jml.json`). Hiding it from the address lists
// (`msExchHideFromAddressLists`) is not read by the simulation: delivery
// does not depend on it.
#[test]
fn a_converted_leaver_is_a_disabled_shared_mailbox_holding_nothing() {
    let a = ad();
    let mut st = VersionStore::new();
    let v = st.observe("ad", 0, a.obs.clone()).unwrap();
    let view = st.view(v).unwrap();
    let (shared, _) = leavers_by_mode(&a);
    for g in &shared {
        let s = view.node_state(g).unwrap();
        assert_eq!(s.active, Some(false));
        let Some(Recipient::RemoteMailbox(m)) = s.recipient else {
            panic!("{g:?}: {:?}", s.recipient);
        };
        assert_eq!(m.kind(), RemoteKind::Shared);
        assert_eq!(m.mailbox(), MailboxState::Provisioned);
        assert!(view.groups_transitive(g).is_empty());
        assert!(s.primary_smtp.is_some(), "its addresses stay");
    }
    let jml: serde_json::Value = serde_json::from_str(JML).unwrap();
    let kept = jml["events"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|e| e["mode"] == "shared")
        .count();
    assert_eq!(kept, shared.len(), "every conversion is recorded");
}

// AGDLP: accounts reach a resource only through a Global role group nested in
// its Domain Local group, so the resource's SID arrives transitively.
#[test]
fn access_follows_agdlp_and_the_tiers_stay_apart() {
    let a = ad();
    let mut st = VersionStore::new();
    let v = st.observe("ad", 0, a.obs.clone()).unwrap();
    let view = st.view(v).unwrap();
    let g = |cn: &str| a.by_cn[cn];
    let ro = g("DL_Res_Holocron-Archive_RO");
    let rw = g("DL_Res_Holocron-Archive_RW");

    let leads: BTreeSet<Guid128> = view
        .members_transitive(&g("GG_Role_JediOrder_Lead"))
        .into_iter()
        .collect();
    assert!(!leads.is_empty());
    for jedi in users_under(&a, "OU=Jedi Order,OU=People") {
        let sids = view.security_identifiers(&jedi);
        assert!(sids.contains(&ro), "every Jedi reads the archive");
        assert_eq!(
            sids.contains(&rw),
            leads.contains(&jedi),
            "only leads write"
        );
        assert!(
            !sids.contains(&g("DG_All_JediOrder")),
            "a distribution group grants nothing"
        );
        // Mail still reaches them through it.
        assert!(view.groups_transitive(&jedi).contains(&g("DG_All_Staff")));
    }

    // Each tier's admin accounts hold exactly that tier's groups; no
    // standard account holds any of them.
    let tiers = [
        (
            "GG_T0_Admins",
            "DL_T0_Domain-Control_Admin",
            "OU=Accounts,OU=Tier 0,OU=Admin",
        ),
        (
            "GG_T1_Admins",
            "DL_T1_Server-Ops_Admin",
            "OU=Accounts,OU=Tier 1,OU=Admin",
        ),
        (
            "GG_T2_Helpdesk",
            "DL_T2_Workstation-Support_Admin",
            "OU=Accounts,OU=Tier 2,OU=Admin",
        ),
    ];
    let mut admins = HashSet::new();
    for (gg, dl, ou) in tiers {
        let mut want = vec![g(gg), g(dl)];
        want.sort();
        let accounts: Vec<Guid128> = users_under(&a, ou).collect();
        assert!(!accounts.is_empty(), "{ou} holds admin accounts");
        for acc in accounts {
            let mut got = view.groups_transitive(&acc);
            got.sort();
            assert_eq!(got, want, "{}", sam_of(&a.entries, &acc));
            assert!(view.mail(&acc).is_none(), "an admin account has no mailbox");
            admins.insert(acc);
        }
        let holders: HashSet<Guid128> = view.members_transitive(&g(gg)).into_iter().collect();
        assert!(holders.is_subset(&admins), "{gg} holds only admin accounts");
    }

    // Leavers: disabled and holding nothing.
    let leavers: Vec<Guid128> = users_under(&a, "OU=Leavers,OU=People").collect();
    assert!(!leavers.is_empty());
    for l in leavers {
        assert_eq!(view.node_state(&l).unwrap().active, Some(false));
        assert!(view.groups_transitive(&l).is_empty());
    }
}

// Projected back to AD, the version is the export it was read from: the same
// OUs, the same objects, the same `member` values.
#[test]
fn the_projection_round_trips_the_export() {
    let a = ad();
    let mut st = VersionStore::new();
    let v = st.observe("ad", 0, a.obs.clone()).unwrap();
    let view = st.view(v).unwrap();
    let p = project(&view, Source::Ad, NC, &a.dict).unwrap();
    assert_eq!(p.dangling_members, 0);
    assert!(p.entries.iter().all(|e| e.origin == Origin::Observed));
    let ous = p.entries.iter().filter(|e| e.node.is_none()).count();
    assert_eq!(ous, count("ous"));
    assert_eq!(
        p.entries.len(),
        count("ous") + count("users") + count("groups")
    );

    let back = ogar_ad::ldif::parse(&to_ldif(&p)).unwrap();
    let again = ad_memberships(&back);
    assert!(again.unresolved.is_empty());
    let pairs = |m: &lance_graph_dir_sim::observe::AdMemberships| -> BTreeSet<(Guid128, Guid128)> {
        m.pairs().collect()
    };
    assert_eq!(pairs(&again), pairs(&ad_memberships(&a.entries)));
    // OU paths survive: every projected OU DN is an OU DN of the export.
    let exported: HashSet<String> = a.entries.iter().map(|e| e.dn.to_lowercase()).collect();
    for e in p.entries.iter().filter(|e| e.node.is_none()) {
        assert!(exported.contains(&e.dn.to_lowercase()), "{}", e.dn);
    }
}

/// The Graph side, read with the AD side's dictionary (a mirrored user's OU
/// is its AD object's).
fn graph(
    a: &mut Ad,
) -> (
    lance_graph_dir_sim::observe::GraphObservation,
    Vec<DirRecord>,
    ValuePool,
) {
    let tenant = placeholder("tenant_placeholder");
    let mut pool = ValuePool::new();
    let users = ogar_az::ingest_page(USERS, tenant, &mut a.dict, &mut pool, 0).unwrap();
    assert!(
        users.ignored.is_empty(),
        "every user property is in the schema: {:?}",
        users.ignored
    );
    let mut recs = users.records;
    let groups = ogar_az::group::ingest_groups_page(GROUPS, tenant, &mut pool, 0).unwrap();
    assert!(
        groups.ignored.is_empty(),
        "every group property is in the schema: {:?}",
        groups.ignored
    );
    recs.extend(groups.records);
    let pages: BTreeMap<String, serde_json::Value> = serde_json::from_str(MEMBERS).unwrap();
    let memberships: Vec<GroupMembers> = pages
        .iter()
        .map(|(group, page)| {
            let p = ogar_az::group::ingest_members_page(&page.to_string()).unwrap();
            assert_eq!(p.skipped, 0);
            GroupMembers {
                group: Guid128::parse(group).unwrap(),
                members: p.members.into_iter().map(|(g, _)| g).collect(),
            }
        })
        .collect();
    let out = from_graph(
        DirectoryScope(tenant),
        &recs,
        &memberships,
        &pool,
        &mut a.dict,
    )
    .unwrap();
    (out, recs, pool)
}

// The synced scope arrives mirrored: every user at its AD object's OU, linked
// to it by onPremisesImmutableId, with the same group closure restricted to
// what was synchronized.
#[test]
fn the_synced_scope_mirrors_the_ad_population() {
    let mut a = ad();
    let (out, recs, pool) = graph(&mut a);
    assert!(
        out.synthetic.is_empty(),
        "every synced user has an on-premises DN"
    );
    assert!(
        out.native.is_empty(),
        "every synced user carries the sync flag"
    );
    let cloud_users = out
        .observation
        .nodes
        .iter()
        .filter(|(_, n)| n.kind == NodeKind::User)
        .count();
    assert_eq!(cloud_users, count("synced_users"));
    assert_eq!(
        out.observation.nodes.len() - cloud_users,
        count("synced_groups")
    );

    let ad_ids: HashSet<Guid128> = a.obs.nodes.iter().map(|(g, _)| *g).collect();
    let edges = ogar_az::sync_edges(&recs, &pool, &ad_ids);
    assert_eq!(
        edges.len(),
        count("synced_users"),
        "each synced user has its anchor"
    );
    let ad_dn: BTreeMap<Guid128, Option<Dn128>> =
        a.obs.nodes.iter().map(|(g, n)| (*g, n.dn)).collect();
    let cloud_dn: BTreeMap<Guid128, Option<Dn128>> = out
        .observation
        .nodes
        .iter()
        .map(|(g, n)| (*g, n.dn))
        .collect();
    let to_ad: BTreeMap<Guid128, Guid128> = edges.iter().map(|e| (e.dst.1, e.src.1)).collect();
    for (cloud, adg) in &to_ad {
        assert_eq!(
            cloud_dn[cloud], ad_dn[adg],
            "mirrored at the AD object's OU"
        );
    }

    // Group closure: name both sides by displayName / cn.
    let mut st = VersionStore::new();
    let va = st.observe("ad", 0, a.obs.clone()).unwrap();
    let vc = st.observe("graph", 1, out.observation.clone()).unwrap();
    let (vad, vcl) = (st.view(va).unwrap(), st.view(vc).unwrap());
    let ad_name: BTreeMap<Guid128, String> = a.by_cn.iter().map(|(n, g)| (*g, n.clone())).collect();
    let groups: serde_json::Value = serde_json::from_str(GROUPS).unwrap();
    let cloud_name: BTreeMap<Guid128, String> = groups["value"]
        .as_array()
        .unwrap()
        .iter()
        .map(|g| {
            (
                Guid128::parse(g["id"].as_str().unwrap()).unwrap(),
                g["displayName"].as_str().unwrap().to_string(),
            )
        })
        .collect();
    let synced: BTreeSet<&String> = cloud_name.values().collect();
    for (cloud, adg) in &to_ad {
        let c: BTreeSet<String> = vcl
            .groups_transitive(cloud)
            .iter()
            .map(|g| cloud_name[g].clone())
            .collect();
        let d: BTreeSet<String> = vad
            .groups_transitive(adg)
            .iter()
            .map(|g| ad_name[g].clone())
            .filter(|n| synced.contains(n))
            .collect();
        assert_eq!(c, d, "{}", ad_name[adg]);
    }
}

struct Propose(Vec<Change>);
impl Rule for Propose {
    fn id(&self) -> RuleId {
        RuleId {
            name: "LabLeaver",
            version: 1,
        }
    }
    fn propose(&self, _: &View<'_>, _: &[EvidenceRef]) -> Vec<Change> {
        self.0.clone()
    }
}

// A leaver, simulated: removed from every group (role, lead role, mail list),
// disabled, moved to People/Leavers and its remote mailbox deprovisioned
// (`Disable-RemoteMailbox`); the plan is exactly those operations, with
// preconditions, and nothing is written anywhere.
#[test]
fn a_simulated_leaver_plans_the_leaver_process() {
    let mut a = ad();
    let leavers = Dn128::from_ou_hhtl(&a.dict.intern(&["People", "Leavers"]).unwrap()).unwrap();
    let mut st = VersionStore::new();
    let v: VersionId = st.observe("ad", 0, a.obs.clone()).unwrap();
    let view = st.view(v).unwrap();
    let lead = view.members_transitive(&a.by_cn["GG_Role_JediOrder_Lead"])[0];
    let direct: Vec<Guid128> = a
        .obs
        .members
        .iter()
        .filter(|(m, _)| *m == lead)
        .map(|(_, g)| *g)
        .collect();
    assert_eq!(
        direct.len(),
        4,
        "a lead holds its member role, its lead role, its mail list and its team"
    );
    let state = view.node_state(&lead).unwrap();
    let Some(Recipient::RemoteMailbox(mailbox)) = state.recipient else {
        panic!("a person has a remote mailbox: {:?}", state.recipient);
    };
    assert_eq!(mailbox.mailbox(), MailboxState::Provisioned);
    assert!(view.is_mail_recipient(&lead));
    let gone = Recipient::RemoteMailbox(
        RemoteMailbox::new(
            mailbox.kind(),
            MailboxState::Deprovisioned,
            mailbox.archive(),
            None,
        )
        .unwrap(),
    );
    let mut changes: Vec<Change> = direct
        .iter()
        .map(|&group| Change::RemoveMembership { user: lead, group })
        .collect();
    changes.push(Change::SetActive {
        node: lead,
        from: state.active,
        to: Some(false),
    });
    changes.push(Change::SetLocation {
        node: lead,
        from: state.dn,
        to: Some(leavers),
    });
    changes.push(Change::SetRecipient {
        node: lead,
        from: state.recipient,
        to: Some(gone),
    });
    drop(view);
    let s = st.simulate(v, &Propose(changes), &[]).unwrap();
    let after = st.view(s).unwrap();
    assert!(after.security_identifiers(&lead).is_empty());
    assert_eq!(after.node_state(&lead).unwrap().active, Some(false));
    assert_eq!(after.node_state(&lead).unwrap().dn, Some(leavers));
    assert!(
        !after.is_mail_recipient(&lead),
        "no mailbox after the leaver process"
    );
    drop(after);

    st.promote_desired(s).unwrap();
    let plan = st.plan(s).unwrap();
    assert_eq!(plan.basis, v);
    let removed = plan
        .ops
        .iter()
        .filter(|p| matches!(p.op, Operation::RemoveGroupMember { member, .. } if member == lead))
        .count();
    assert_eq!(removed, 4);
    assert!(plan.ops.iter().any(|p| p.op
        == Operation::SetEnabled {
            object: lead,
            enabled: false
        }));
    assert!(plan.ops.iter().any(|p| p.op
        == Operation::MoveObject {
            object: lead,
            to: leavers
        }));
    assert!(plan.ops.iter().any(|p| p.op
        == Operation::RemoteMailbox {
            object: lead,
            op: RemoteMailboxOp::Disable
        }));
    assert_eq!(plan.ops.len(), 7, "nothing else is planned");
}

// The cloud side shown as AD: users mirrored at their on-premises OU, groups
// (which Graph gives no on-premises DN) under the synthetic container, and
// the synced memberships as `member` values. Before the projection placed
// cloud groups, this refused with `Unlocated`.
#[test]
fn the_cloud_read_projects_with_its_groups_marked_synthetic() {
    use lance_graph_dir_sim::observe::SYNTHETIC_OU;
    let mut a = ad();
    let (out, _, _) = graph(&mut a);
    let synced_pairs = out.observation.members.len();
    let mut st = VersionStore::new();
    let v = st.observe("graph", 1, out.observation.clone()).unwrap();
    let view = st.view(v).unwrap();
    let source = Source::Cloud {
        synthetic: &out.synthetic,
        native: &out.native,
    };
    let p = project(&view, source, NC, &a.dict).unwrap();
    assert_eq!(p.dangling_members, 0);
    let container = format!("OU={SYNTHETIC_OU},{NC}");
    for e in p.entries.iter().filter(|e| e.node.is_some()) {
        let group = e.text("objectClass").contains(&"group");
        assert_eq!(
            e.origin,
            if group {
                Origin::Synthetic
            } else {
                Origin::Mirrored
            },
            "{}",
            e.dn
        );
        assert_eq!(e.dn.ends_with(&format!(",{container}")), group, "{}", e.dn);
    }
    let syn = p.entries.iter().find(|e| e.dn == container).unwrap();
    assert_eq!(syn.origin, Origin::Synthetic);
    let back = ogar_ad::ldif::parse(&to_ldif(&p)).unwrap();
    let m = ad_memberships(&back);
    assert!(m.unresolved.is_empty());
    assert_eq!(m.pairs().count(), synced_pairs);
    // The AD projection of the AD read still refuses an unlocated node.
    assert!(project(&view, Source::Ad, NC, &a.dict).is_err());
}

// A `member` value naming nothing in the export (here a foreign security
// principal) is reported with its group, never dropped or guessed; spelling
// differences in a DN still resolve.
#[test]
fn an_unresolved_member_is_reported_not_dropped() {
    let a = ad();
    let group = a.by_cn["GG_Role_Empire_Member"];
    let mut entries = a.entries.clone();
    let e = entries
        .iter_mut()
        .find(|e| e.values("cn").first() == Some(&&b"GG_Role_Empire_Member"[..]))
        .unwrap();
    let fsp = "CN=S-1-5-21-1-2-3-1105,CN=ForeignSecurityPrincipals,DC=galaxy,DC=test";
    e.attrs.push(("member".into(), fsp.as_bytes().to_vec()));
    let first = e
        .values("member")
        .first()
        .map(|m| String::from_utf8(m.to_vec()).unwrap())
        .unwrap();
    e.attrs.push((
        "member".into(),
        first.to_uppercase().replace(",", ", ").into_bytes(),
    ));
    let m = ad_memberships(&entries);
    assert_eq!(m.unresolved, vec![(group, fsp.to_string())]);
    let before = ad_memberships(&a.entries).pairs().count();
    assert_eq!(m.pairs().count(), before + 1, "the respelled DN resolves");
}

/// One enabled person of `dept` that is not a lead, with its direct groups.
fn a_staff_member(a: &Ad, view: &View<'_>, dept: &str) -> (Guid128, Vec<Guid128>) {
    let leads: HashSet<Guid128> = view
        .members_transitive(&a.by_cn[&format!("GG_Role_{}_Lead", dept.replace(' ', ""))])
        .into_iter()
        .collect();
    let g = users_under(a, &format!("OU={dept},OU=People"))
        .find(|g| !leads.contains(g))
        .unwrap();
    let direct = a
        .obs
        .members
        .iter()
        .filter(|(m, _)| *m == g)
        .map(|(_, grp)| *grp)
        .collect();
    (g, direct)
}

// The other leaver process, simulated: groups stripped, account disabled and
// moved to People/Leavers, mailbox converted to a shared mailbox
// (`Set-RemoteMailbox -Type Shared`). The converted mailbox still receives;
// the plan's mailbox step is `SetType(Shared)`, not `Disable`.
#[test]
fn a_simulated_conversion_to_shared_plans_set_type() {
    let mut a = ad();
    let leavers = Dn128::from_ou_hhtl(&a.dict.intern(&["People", "Leavers"]).unwrap()).unwrap();
    let mut st = VersionStore::new();
    let v = st.observe("ad", 0, a.obs.clone()).unwrap();
    let view = st.view(v).unwrap();
    let (who, direct) = a_staff_member(&a, &view, "Empire");
    assert_eq!(
        direct.len(),
        3,
        "its role group, its mail list and its team"
    );
    let state = view.node_state(&who).unwrap();
    let Some(Recipient::RemoteMailbox(m)) = state.recipient else {
        panic!("{:?}", state.recipient);
    };
    let shared = Recipient::RemoteMailbox(
        RemoteMailbox::new(RemoteKind::Shared, m.mailbox(), m.archive(), m.routing()).unwrap(),
    );
    let mut changes: Vec<Change> = direct
        .iter()
        .map(|&group| Change::RemoveMembership { user: who, group })
        .collect();
    changes.push(Change::SetActive {
        node: who,
        from: state.active,
        to: Some(false),
    });
    changes.push(Change::SetLocation {
        node: who,
        from: state.dn,
        to: Some(leavers),
    });
    changes.push(Change::SetRecipient {
        node: who,
        from: state.recipient,
        to: Some(shared),
    });
    drop(view);
    let s = st.simulate(v, &Propose(changes), &[]).unwrap();
    let after = st.view(s).unwrap();
    assert!(
        after.is_mail_recipient(&who),
        "a shared mailbox still receives"
    );
    assert!(after.groups_transitive(&who).is_empty());
    drop(after);
    st.promote_desired(s).unwrap();
    let plan = st.plan(s).unwrap();
    assert!(plan.ops.iter().any(|p| p.op
        == Operation::RemoteMailbox {
            object: who,
            op: RemoteMailboxOp::SetType(RemoteKind::Shared)
        }));
    assert!(!plan.ops.iter().any(|p| matches!(
        p.op,
        Operation::RemoteMailbox {
            op: RemoteMailboxOp::Disable,
            ..
        }
    )));
    assert_eq!(plan.ops.len(), 6, "3 removals, disable, move, convert");
}

// A mover, simulated: from the Empire to the Republic. The old role group,
// mail list and team go, the new ones come, the account moves; the mailbox and the
// enabled flag stay. The plan is exactly those seven operations.
#[test]
fn a_simulated_mover_plans_the_move() {
    let mut a = ad();
    let republic = Dn128::from_ou_hhtl(&a.dict.intern(&["People", "Republic"]).unwrap()).unwrap();
    let mut st = VersionStore::new();
    let v = st.observe("ad", 0, a.obs.clone()).unwrap();
    let view = st.view(v).unwrap();
    let (who, old) = a_staff_member(&a, &view, "Empire");
    let state = view.node_state(&who).unwrap();
    let new = [
        a.by_cn["GG_Role_Republic_Member"],
        a.by_cn["DG_All_Republic"],
        a.by_cn["SG_Team_Republic"],
    ];
    let mut changes: Vec<Change> = old
        .iter()
        .map(|&group| Change::RemoveMembership { user: who, group })
        .collect();
    changes.extend(
        new.iter()
            .map(|&group| Change::AddMembership { user: who, group }),
    );
    changes.push(Change::SetLocation {
        node: who,
        from: state.dn,
        to: Some(republic),
    });
    drop(view);
    let s = st.simulate(v, &Propose(changes), &[]).unwrap();
    let after = st.view(s).unwrap();
    let sids = after.security_identifiers(&who);
    assert!(
        sids.contains(&a.by_cn["DL_Res_Senate-Records_RO"]),
        "Republic access"
    );
    assert!(
        !sids.contains(&a.by_cn["DL_Res_Fleet-Ops_RO"]),
        "no Empire access left"
    );
    assert!(
        sids.contains(&a.by_cn["SG_Team_Republic"]),
        "the new team's SID"
    );
    assert!(
        !sids.contains(&a.by_cn["SG_Team_Empire"]),
        "not the old team's"
    );
    assert!(after.is_mail_recipient(&who));
    drop(after);
    st.promote_desired(s).unwrap();
    let plan = st.plan(s).unwrap();
    let count = |f: fn(&Operation) -> bool| plan.ops.iter().filter(|p| f(&p.op)).count();
    assert_eq!(
        count(|o| matches!(o, Operation::RemoveGroupMember { .. })),
        3
    );
    assert_eq!(count(|o| matches!(o, Operation::AddGroupMember { .. })), 3);
    assert_eq!(count(|o| matches!(o, Operation::MoveObject { .. })), 1);
    assert_eq!(plan.ops.len(), 7, "the mailbox and the flag stay");
}
