//! The drift residual of the LAB (D-CAUSE-0 §7: keep what the causes fail to
//! predict): the cloud is rebuilt from the AD export and a sync rule, and the
//! residual is what the Graph export holds that the rebuild does not, or the
//! other way round.
//!
//! - **The causes**: the AD export (`lab.ldif`).
//! - **The rule**: a sync scope (which OUs), an attribute mapping (AD
//!   attribute → Graph property, plus the rule's constants) and direct
//!   memberships restricted to synchronized objects.
//! - **The correspondence**: a user by `onPremisesImmutableId` (its objectGUID,
//!   base64), a group by its domain and `onPremisesSamAccountName`. Nothing is
//!   joined by UPN or display name. A cloud object with no anchor is reported
//!   as unanchored, never matched.
//! - **The observation**: the Graph export (`graph-users.json`,
//!   `graph-groups.json`, `graph-members.json`), which models an Entra Connect
//!   sync of the LAB scope.
//!
//! A residual of zero says the rule and the causes predict the cloud. A
//! residual names the rows that differ; it does not say which cause is
//! missing. Nothing is written, and no delete is inferred.
//!
//! The fixtures are the powershell-rs `scripts/lab_hydrate.py` export (seed
//! 1977), copied unchanged.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{json, Value};

const LDIF: &str = include_str!("fixtures/lab-hydration/lab.ldif");
const USERS: &str = include_str!("fixtures/lab-hydration/graph-users.json");
const GROUPS: &str = include_str!("fixtures/lab-hydration/graph-groups.json");
const MEMBERS: &str = include_str!("fixtures/lab-hydration/graph-members.json");
const DOMAIN: &str = "galaxy.test";
const COMPANY: &str = "Galaxy Lab";

/// One AD object, as the rule reads it.
struct AdObject {
    dn: String,
    group: bool,
    attrs: BTreeMap<String, Vec<String>>,
    guid: Vec<u8>,
    /// Member DNs, lower case.
    members: Vec<String>,
}

impl AdObject {
    fn one(&self, a: &str) -> Option<&str> {
        self.attrs
            .get(a)
            .and_then(|v| v.first())
            .map(String::as_str)
    }
    fn many(&self, a: &str) -> Vec<String> {
        self.attrs.get(a).cloned().unwrap_or_default()
    }
}

fn ad() -> Vec<AdObject> {
    let entries = ogar_ad::ldif::parse(LDIF).unwrap();
    let is = |e: &ogar_ad::AdEntry, c: &str| e.values("objectClass").contains(&c.as_bytes());
    entries
        .iter()
        .filter(|e| is(e, "user") || is(e, "group"))
        .map(|e| {
            let mut attrs: BTreeMap<String, Vec<String>> = BTreeMap::new();
            for (name, v) in &e.attrs {
                if name.eq_ignore_ascii_case("objectGUID") || name.eq_ignore_ascii_case("member") {
                    continue;
                }
                attrs
                    .entry(name.clone())
                    .or_default()
                    .push(String::from_utf8(v.clone()).unwrap());
            }
            AdObject {
                dn: e.dn.clone(),
                group: is(e, "group"),
                attrs,
                guid: e.values("objectGUID")[0].to_vec(),
                members: e
                    .values("member")
                    .iter()
                    .map(|m| String::from_utf8(m.to_vec()).unwrap().to_lowercase())
                    .collect(),
            }
        })
        .collect()
}

fn base64(bytes: &[u8]) -> String {
    const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for c in bytes.chunks(3) {
        let n = (u32::from(c[0]) << 16)
            | (u32::from(*c.get(1).unwrap_or(&0)) << 8)
            | u32::from(*c.get(2).unwrap_or(&0));
        for i in 0..4 {
            if i <= c.len() {
                out.push(A[(n >> (18 - 6 * i) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

/// The sync rule's scope: which AD objects it synchronizes.
#[derive(Clone)]
struct Scope {
    /// OU paths in scope, as DN suffixes below the naming context.
    ous: Vec<&'static str>,
    /// Objects the rule excludes by name, inside an in-scope OU.
    except: Vec<&'static str>,
}

impl Scope {
    /// The scope `manifest.json` states: People/*, Groups/Roles,
    /// Groups/Distribution, Groups/Teams.
    fn stated() -> Self {
        Scope {
            ous: vec![
                "ou=people",
                "ou=roles,ou=groups",
                "ou=distribution,ou=groups",
                "ou=teams,ou=groups",
            ],
            except: vec![],
        }
    }
    fn covers(&self, o: &AdObject) -> bool {
        let dn = o.dn.to_lowercase();
        let parent = dn.split_once(',').unwrap().1;
        let cn = o.one("cn").unwrap_or_default();
        self.ous
            .iter()
            .any(|ou| parent.ends_with(&format!("{ou},dc=galaxy,dc=test")))
            && !self.except.contains(&cn)
    }
}

/// A rebuilt or observed object, keyed by its anchor.
type Objects = BTreeMap<String, BTreeMap<String, Value>>;
/// Group anchor → member anchors.
type Members = BTreeMap<String, BTreeSet<String>>;

struct Side {
    users: Objects,
    groups: Objects,
    members: Members,
    /// Cloud objects with no anchor: reported, never matched.
    unanchored: Vec<String>,
}

fn group_anchor(sam: &str) -> String {
    format!("{DOMAIN}\\{sam}")
}

/// The rule applied to the causes: the cloud the AD export predicts.
fn rebuild(ad: &[AdObject], scope: &Scope) -> Side {
    let synced: Vec<&AdObject> = ad.iter().filter(|o| scope.covers(o)).collect();
    let anchor_of: BTreeMap<String, String> = synced
        .iter()
        .map(|o| {
            let a = if o.group {
                group_anchor(o.one("sAMAccountName").unwrap())
            } else {
                base64(&o.guid)
            };
            (o.dn.to_lowercase(), a)
        })
        .collect();
    let mut side = Side {
        users: Objects::new(),
        groups: Objects::new(),
        members: Members::new(),
        unanchored: vec![],
    };
    for o in &synced {
        let s = |a: &str| o.one(a).map_or(Value::Null, |v| json!(v));
        if o.group {
            let mail = o.one("mail");
            let props = BTreeMap::from([
                ("displayName".into(), s("cn")),
                ("description".into(), s("description")),
                ("mail".into(), s("mail")),
                (
                    "mailNickname".into(),
                    json!(o
                        .one("mailNickname")
                        .map_or_else(|| o.one("cn").unwrap().to_lowercase(), String::from)),
                ),
                ("proxyAddresses".into(), json!(o.many("proxyAddresses"))),
                ("groupTypes".into(), json!([])),
                ("mailEnabled".into(), json!(mail.is_some())),
                (
                    "securityEnabled".into(),
                    json!(o.one("groupType").unwrap().starts_with('-')),
                ),
                ("onPremisesSyncEnabled".into(), json!(true)),
                ("onPremisesSamAccountName".into(), s("sAMAccountName")),
                ("onPremisesDomainName".into(), json!(DOMAIN)),
            ]);
            let a = anchor_of[&o.dn.to_lowercase()].clone();
            side.members.insert(
                a.clone(),
                o.members
                    .iter()
                    .filter_map(|m| anchor_of.get(m).cloned())
                    .collect(),
            );
            side.groups.insert(a, props);
        } else {
            let props = BTreeMap::from([
                ("userPrincipalName".into(), s("userPrincipalName")),
                ("displayName".into(), s("displayName")),
                ("givenName".into(), s("givenName")),
                ("surname".into(), s("sn")),
                ("mail".into(), s("mail")),
                ("mailNickname".into(), s("mailNickname")),
                ("proxyAddresses".into(), json!(o.many("proxyAddresses"))),
                ("employeeId".into(), s("employeeID")),
                ("department".into(), s("department")),
                ("companyName".into(), json!(COMPANY)),
                ("officeLocation".into(), s("physicalDeliveryOfficeName")),
                ("userType".into(), json!("Member")),
                (
                    "accountEnabled".into(),
                    json!(o.one("userAccountControl").unwrap().parse::<u32>().unwrap() & 2 == 0),
                ),
                ("onPremisesSyncEnabled".into(), json!(true)),
                ("onPremisesDistinguishedName".into(), json!(o.dn)),
                ("onPremisesSamAccountName".into(), s("sAMAccountName")),
                ("onPremisesDomainName".into(), json!(DOMAIN)),
            ]);
            side.users.insert(base64(&o.guid), props);
        }
    }
    side
}

/// The observation: the Graph export, keyed by the same anchors.
fn observe(users: &Value, groups: &Value, members: &Value) -> Side {
    let mut side = Side {
        users: Objects::new(),
        groups: Objects::new(),
        members: Members::new(),
        unanchored: vec![],
    };
    let mut by_id: BTreeMap<String, String> = BTreeMap::new();
    for u in users["value"].as_array().unwrap() {
        let id = u["id"].as_str().unwrap().to_string();
        let Some(anchor) = u["onPremisesImmutableId"].as_str() else {
            side.unanchored.push(id);
            continue;
        };
        let mut props: BTreeMap<String, Value> =
            u.as_object().unwrap().clone().into_iter().collect();
        props.remove("id");
        props.remove("onPremisesImmutableId");
        by_id.insert(id, anchor.to_string());
        side.users.insert(anchor.to_string(), props);
    }
    for g in groups["value"].as_array().unwrap() {
        let id = g["id"].as_str().unwrap().to_string();
        let (Some(dom), Some(sam)) = (
            g["onPremisesDomainName"].as_str(),
            g["onPremisesSamAccountName"].as_str(),
        ) else {
            side.unanchored.push(id);
            continue;
        };
        assert_eq!(dom, DOMAIN);
        let mut props: BTreeMap<String, Value> =
            g.as_object().unwrap().clone().into_iter().collect();
        props.remove("id");
        by_id.insert(id, group_anchor(sam));
        side.groups.insert(group_anchor(sam), props);
    }
    for (gid, page) in members.as_object().unwrap() {
        let Some(g) = by_id.get(gid) else { continue };
        side.members.insert(
            g.clone(),
            page["value"]
                .as_array()
                .unwrap()
                .iter()
                .map(|m| {
                    let id = m["id"].as_str().unwrap();
                    by_id
                        .get(id)
                        .cloned()
                        .unwrap_or_else(|| format!("unanchored:{id}"))
                })
                .collect(),
        );
    }
    side
}

/// One row of the residual.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum Drift {
    /// The rule predicts the object; the cloud does not hold it.
    Missing(String),
    /// The cloud holds an anchored object the rule does not predict.
    Unexpected(String),
    /// The cloud holds an object with no anchor.
    Unanchored(String),
    /// One property differs: (anchor, property).
    Property(String, String),
    /// A membership the rule predicts and the cloud lacks: (group, member).
    MemberMissing(String, String),
    /// A membership the cloud holds and the rule does not predict.
    MemberUnexpected(String, String),
}

fn residual(rebuilt: &Side, observed: &Side) -> BTreeSet<Drift> {
    let mut out = BTreeSet::new();
    for (want, have) in [
        (&rebuilt.users, &observed.users),
        (&rebuilt.groups, &observed.groups),
    ] {
        for (a, props) in want {
            let Some(o) = have.get(a) else {
                out.insert(Drift::Missing(a.clone()));
                continue;
            };
            let keys: BTreeSet<&String> = props.keys().chain(o.keys()).collect();
            for k in keys {
                if props.get(k) != o.get(k) {
                    out.insert(Drift::Property(a.clone(), k.clone()));
                }
            }
        }
        for a in have.keys().filter(|a| !want.contains_key(*a)) {
            out.insert(Drift::Unexpected(a.clone()));
        }
    }
    for id in &observed.unanchored {
        out.insert(Drift::Unanchored(id.clone()));
    }
    let empty = BTreeSet::new();
    let groups: BTreeSet<&String> = rebuilt
        .members
        .keys()
        .chain(observed.members.keys())
        .collect();
    for g in groups {
        let (w, h) = (
            rebuilt.members.get(g).unwrap_or(&empty),
            observed.members.get(g).unwrap_or(&empty),
        );
        // A group the cloud lacks is already one `Missing` row.
        if !observed.groups.contains_key(g) || !rebuilt.groups.contains_key(g) {
            continue;
        }
        for m in w.difference(h) {
            out.insert(Drift::MemberMissing(g.clone(), m.clone()));
        }
        for m in h.difference(w) {
            out.insert(Drift::MemberUnexpected(g.clone(), m.clone()));
        }
    }
    out
}

struct Fixture {
    users: Value,
    groups: Value,
    members: Value,
}

fn fixture() -> Fixture {
    Fixture {
        users: serde_json::from_str(USERS).unwrap(),
        groups: serde_json::from_str(GROUPS).unwrap(),
        members: serde_json::from_str(MEMBERS).unwrap(),
    }
}

impl Fixture {
    fn observe(&self) -> Side {
        observe(&self.users, &self.groups, &self.members)
    }
    fn user_mut(&mut self, upn: &str) -> &mut Value {
        self.users["value"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|u| u["userPrincipalName"] == upn)
            .unwrap()
    }
    fn group_id(&self, name: &str) -> String {
        self.groups["value"]
            .as_array()
            .unwrap()
            .iter()
            .find(|g| g["displayName"] == name)
            .unwrap()["id"]
            .as_str()
            .unwrap()
            .to_string()
    }
}

/// The scope the export was made with: the stated scope, minus the three
/// service groups the generator keeps out of the sync.
fn as_exported() -> Scope {
    Scope {
        except: vec![
            "GG_Svc_CommsRelay",
            "GG_Svc_DroidFoundry",
            "GG_Svc_FleetOps",
        ],
        ..Scope::stated()
    }
}

// Under the scope the manifest states, the residual is exactly three groups:
// the service groups live in Groups/Roles, which the statement puts in scope,
// and the export does not hold them. Everything else, every user property and
// every membership, is predicted.
#[test]
fn the_stated_scope_predicts_everything_but_three_service_groups() {
    let (ad, fx) = (ad(), fixture());
    let rebuilt = rebuild(&ad, &Scope::stated());
    assert_eq!((rebuilt.users.len(), rebuilt.groups.len()), (201, 32));
    let r = residual(&rebuilt, &fx.observe());
    let want: BTreeSet<Drift> = [
        "GG_Svc_CommsRelay",
        "GG_Svc_DroidFoundry",
        "GG_Svc_FleetOps",
    ]
    .into_iter()
    .map(|s| Drift::Missing(group_anchor(s)))
    .collect();
    assert_eq!(r, want);
}

// With the generator's exception the rule predicts the export exactly: 201
// users, 29 groups, every property and every direct membership. Storing the
// cloud adds nothing the causes do not give.
#[test]
fn with_the_exception_the_residual_is_zero() {
    let (ad, fx) = (ad(), fixture());
    let rebuilt = rebuild(&ad, &as_exported());
    let observed = fx.observe();
    assert_eq!((observed.users.len(), observed.groups.len()), (201, 29));
    let links: usize = observed.members.values().map(BTreeSet::len).sum();
    assert!(links > 400, "{links} synced memberships compared");
    assert!(residual(&rebuilt, &observed).is_empty());
}

// Planted drift: each change made in the cloud is exactly one residual row of
// its kind, and the rest stays predicted.
#[test]
fn each_planted_drift_is_one_row() {
    let ad = ad();
    let rebuilt = rebuild(&ad, &as_exported());
    let base = fixture();
    let anchor = |fx: &Fixture, upn: &str| {
        fx.users["value"]
            .as_array()
            .unwrap()
            .iter()
            .find(|u| u["userPrincipalName"] == upn)
            .unwrap()["onPremisesImmutableId"]
            .as_str()
            .unwrap()
            .to_string()
    };
    let upn = "ackbar@galaxy.test";
    let ackbar = anchor(&base, upn);
    let empire = group_anchor("SG_Team_Empire");

    // A property edited in the cloud.
    let mut fx = fixture();
    fx.user_mut(upn)["department"] = json!("Republic");
    assert_eq!(
        residual(&rebuilt, &fx.observe()),
        BTreeSet::from([Drift::Property(ackbar.clone(), "department".into())])
    );

    // A property set only in the cloud, which the rule does not map.
    let mut fx = fixture();
    fx.user_mut(upn)["jobTitle"] = json!("Admiral");
    assert_eq!(
        residual(&rebuilt, &fx.observe()),
        BTreeSet::from([Drift::Property(ackbar.clone(), "jobTitle".into())])
    );

    // A member removed in the cloud.
    let mut fx = fixture();
    let ackbar_id = fx.user_mut(upn)["id"].clone();
    let team = fx.group_id("SG_Team_Empire");
    fx.members[&team]["value"]
        .as_array_mut()
        .unwrap()
        .retain(|m| m["id"] != ackbar_id);
    assert_eq!(
        residual(&rebuilt, &fx.observe()),
        BTreeSet::from([Drift::MemberMissing(empire.clone(), ackbar.clone())])
    );

    // A member added in the cloud: a Republic user in the Empire team.
    let mut fx = fixture();
    let other = fx.users["value"]
        .as_array()
        .unwrap()
        .iter()
        .find(|u| u["department"] == "Republic" && u["accountEnabled"] == true)
        .unwrap()
        .clone();
    fx.members[&team]["value"]
        .as_array_mut()
        .unwrap()
        .push(json!({"@odata.type": "#microsoft.graph.user", "id": other["id"]}));
    let other_anchor = other["onPremisesImmutableId"].as_str().unwrap().to_string();
    assert_eq!(
        residual(&rebuilt, &fx.observe()),
        BTreeSet::from([Drift::MemberUnexpected(empire.clone(), other_anchor)])
    );

    // A synced user missing from the cloud.
    let mut fx = fixture();
    fx.users["value"]
        .as_array_mut()
        .unwrap()
        .retain(|u| u["userPrincipalName"] != upn);
    let r = residual(&rebuilt, &fx.observe());
    assert!(r.contains(&Drift::Missing(ackbar.clone())));
    // Its memberships now name an id the cloud does not hold: reported per
    // group, never guessed back to the AD object.
    assert!(r.iter().all(|d| matches!(d, Drift::Missing(_))
        || matches!(d, Drift::MemberMissing(_, m) if *m == ackbar)
        || matches!(d, Drift::MemberUnexpected(_, m) if m.starts_with("unanchored:"))));

    // A cloud-only user with no anchor: reported, not matched by its UPN even
    // though the UPN is a LAB user's.
    let mut fx = fixture();
    let mut ghost = fx.user_mut(upn).clone();
    ghost["id"] = json!("00000000-0000-4000-8000-000000000001");
    ghost
        .as_object_mut()
        .unwrap()
        .remove("onPremisesImmutableId");
    fx.users["value"].as_array_mut().unwrap().push(ghost);
    assert_eq!(
        residual(&rebuilt, &fx.observe()),
        BTreeSet::from([Drift::Unanchored(
            "00000000-0000-4000-8000-000000000001".into()
        )])
    );
}

// The residual depends on the causes, not on the order the cloud lists them
// in, and a drift reverted in the cloud is gone from it.
#[test]
fn the_residual_is_order_free_and_reverts() {
    let ad = ad();
    let rebuilt = rebuild(&ad, &as_exported());
    let mut fx = fixture();
    fx.users["value"].as_array_mut().unwrap().reverse();
    fx.groups["value"].as_array_mut().unwrap().reverse();
    for page in fx.members.as_object_mut().unwrap().values_mut() {
        page["value"].as_array_mut().unwrap().reverse();
    }
    assert!(residual(&rebuilt, &fx.observe()).is_empty());
    let before = fx.user_mut("ackbar@galaxy.test")["officeLocation"].clone();
    fx.user_mut("ackbar@galaxy.test")["officeLocation"] = json!("Coruscant");
    assert_eq!(residual(&rebuilt, &fx.observe()).len(), 1);
    fx.user_mut("ackbar@galaxy.test")["officeLocation"] = before;
    assert!(residual(&rebuilt, &fx.observe()).is_empty());
}
