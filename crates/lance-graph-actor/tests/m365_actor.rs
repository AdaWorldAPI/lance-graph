//! Actors of the Microsoft 365 Silver fixtures
//! (`lance-graph-vector/silver/m365/expected/silver.jsonl`) resolved against
//! a small directory. The sign-ins are landed through `VectorRoute` first and
//! their actor columns read back from the lanes; the other profiles take
//! their keys from Silver directly.

use std::sync::Arc;

use lance_graph_actor::{resolve_actors, ActorKey, ActorRefusal, NO_ROW};
use lance_graph_contract::pg_row::{AbsentAs, LaneEncoding, PgType};
use lance_graph_dir_sim::{
    Observation, ObservedNode, ScopeMismatch, UserOrdinal, VersionStore, View,
};
use lance_graph_intake::{ColumnConfig, ShapeConfig, SourceProfile, Table};
use lance_graph_vector::{output_profile, Ack, Cell, Event, VectorRoute};
use lance_graph_vrl::{Datum, Recipe, Witness};
use ogar_dir_core::{DirectoryScope, Guid128};
use ogar_dir_sim::{Attribute, VersionId};
use serde_json::Value as Json;

const ID1: &str = "00000001-0000-4000-8000-000000000001";
const ID2: &str = "00000002-0000-4000-8000-000000000002";
const LAB_A: &str = "11111111-aaaa-4aaa-8aaa-111111111111";
const LAB_B: &str = "22222222-bbbb-4bbb-8bbb-222222222222";

fn guid(s: &str) -> Guid128 {
    Guid128::parse(s).unwrap()
}

fn scope(s: &str) -> DirectoryScope {
    DirectoryScope(guid(s))
}

/// lab_a's directory: two users, observed under the tenant's scope. The
/// first holds its userPrincipalName in another case than the events do.
fn directory(extra: &[(Guid128, ObservedNode)]) -> (VersionStore, VersionId) {
    let mut nodes = vec![
        (
            guid(ID1),
            ObservedNode::user("Actor01@lab-a.example", "actor01@lab-a.example"),
        ),
        (
            guid(ID2),
            ObservedNode::user("actor02@lab-a.example", "actor02@lab-a.example"),
        ),
    ];
    nodes.extend(extra.iter().cloned());
    let mut st = VersionStore::new();
    let v = st
        .observe(
            "lab",
            0,
            Observation {
                scope: scope(LAB_A),
                nodes,
                ..Observation::default()
            },
        )
        .unwrap();
    (st, v)
}

fn silver(tenant: &str, profile: &str) -> Vec<Json> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../lance-graph-vector/silver/m365/expected/silver.jsonl"
    );
    std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str::<Json>(l).unwrap())
        .filter(|d| d["tenant"] == tenant && d["source_profile"] == profile)
        .collect()
}

fn keys(rows: &[Json]) -> Vec<ActorKey<'_>> {
    rows.iter()
        .map(|d| ActorKey {
            kind: d["actor_kind"].as_str(),
            id: d["actor_id"].as_str(),
            upn: d["actor_upn"].as_str(),
        })
        .collect()
}

/// The identity a position names, read from the view: its object id.
fn who(view: &View<'_>, at: &[u32]) -> Vec<Option<Guid128>> {
    at.iter()
        .map(|&p| (p != NO_ROW).then(|| view.user_guid(UserOrdinal(p as u16)).unwrap()))
        .collect()
}

fn text_column() -> ColumnConfig {
    ColumnConfig {
        ty: Some(PgType::Text),
        encoding: Some(LaneEncoding::TextCode),
        absent: Some(AbsentAs::Null),
    }
}

fn witness(t: &Table) -> Witness<'_, lance_graph_intake::IntakeView, lance_graph_intake::Owner> {
    let w = t.witness();
    Witness {
        binding: w.binding,
        store: w.store,
        view: w.view,
        frames: w.frames,
        source: w.source,
    }
}

fn compile(program: &str, t: &Table) -> Recipe {
    let class = lance_graph_dt64::view_class(t.witness().binding.class());
    Recipe::compile(program, t.witness().view, class).unwrap()
}

fn cell(v: &Json) -> Cell<'_> {
    match v {
        Json::Null => Cell::Absent,
        Json::String(s) => Cell::Text(s),
        other => panic!("actor fields are text, got {other}"),
    }
}

/// Land the sign-ins' actor columns through the route, as Vector would.
fn landed_signins(rows: &[Json]) -> VectorRoute {
    let fields = ["actor_kind", "actor_id", "actor_upn"];
    let mut config = ShapeConfig {
        key: Some("seq".to_owned()),
        ..ShapeConfig::default()
    };
    config.columns.insert(
        "seq".into(),
        ColumnConfig {
            ty: Some(PgType::Int4),
            encoding: Some(LaneEncoding::Signed),
            absent: Some(AbsentAs::Null),
        },
    );
    let mut pairs = vec![("seq".to_owned(), "m365:signin/seq".to_owned())];
    for f in fields {
        config.columns.insert(f.to_owned(), text_column());
        pairs.push((f.to_owned(), format!("m365:signin/{f}")));
    }
    let pairs: Vec<(&str, &str)> = pairs
        .iter()
        .map(|(l, i)| (l.as_str(), i.as_str()))
        .collect();
    let profile: Arc<SourceProfile> = SourceProfile::new(0x2B0A_0111, &pairs, config).unwrap();
    let cols: Vec<&str> = profile.fields().map(|(l, _)| l).collect();
    let empty = Table::from_rows_in("silver", &profile, &cols, &[]).unwrap();
    let program = ".kind = .properties.actor_kind.value
.id = .properties.actor_id.value
.upn = .properties.actor_upn.value";
    let out = output_profile(&compile(program, &empty), &profile, 0x2B0A_0112).unwrap();
    let mut route = VectorRoute::new("lab_a", &out, "m365.silver.v1").unwrap();
    let events: Vec<Event<'_>> = rows
        .iter()
        .map(|d| Event {
            event_id: d["lg"]["event_id"].as_str().unwrap(),
            schema_rev: d["lg"]["schema_rev"].as_str(),
            fields: vec![
                ("kind", cell(&d["actor_kind"])),
                ("id", cell(&d["actor_id"])),
                ("upn", cell(&d["actor_upn"])),
            ],
        })
        .collect();
    assert!(matches!(
        route.receive_events(&events),
        Ack::Committed { appended: 7, .. }
    ));
    route
}

/// FAILS IF: a landed sign-in resolves by its userPrincipalName while it
/// carries an object id (`si-0002` carries the second user's id with the
/// first user's name), or an id the directory does not hold falls back to
/// the name (`si-0003`, `si-0021`), or an absent actor names an identity.
#[test]
fn landed_signins_resolve_by_object_id() {
    assert_eq!(NO_ROW, lance_graph_vrl::NO_ROW);
    let rows = silver("lab_a", "entra_signin");
    let route = landed_signins(&rows);
    let t = route.table();
    let read = compile(
        ".k = .properties.kind.value\n.i = .properties.id.value\n.u = .properties.upn.value",
        t,
    )
    .materialize_rows(&witness(t))
    .unwrap();
    let col = |n: &str| read.names().iter().position(|x| x == n).unwrap();
    let text = |i: usize, out: &str, column: &str| {
        read.present(i, col(out))
            .then(|| match read.get(i, col(out)) {
                Datum::U32(c) => t.code_key(column, c).unwrap(),
                other => panic!("{other:?}"),
            })
    };
    let owned: Vec<[Option<String>; 3]> = (0..read.len())
        .map(|i| {
            [
                text(i, "k", "kind"),
                text(i, "i", "id"),
                text(i, "u", "upn"),
            ]
        })
        .collect();
    let keys: Vec<ActorKey<'_>> = owned
        .iter()
        .map(|[k, i, u]| ActorKey {
            kind: k.as_deref(),
            id: i.as_deref(),
            upn: u.as_deref(),
        })
        .collect();
    assert_eq!(keys.len(), 7);

    let (st, v) = directory(&[]);
    let view = st.view(v).unwrap();
    let before = view.dicts().counters.snapshot();
    let at = resolve_actors(&keys, &view, scope(LAB_A)).unwrap();
    let after = view.dicts().counters.snapshot();
    assert_eq!(after[0], before[0], "no value was minted");
    assert_eq!(after[2], before[2], "no label was resolved");
    let (a, b) = (Some(guid(ID1)), Some(guid(ID2)));
    assert_eq!(who(&view, &at), [a, b, None, None, None, b, None]);
    // Fields are read last, from the view, at the positions answered.
    let upn = view.attr(&guid(ID1), Attribute::Upn).unwrap();
    assert_eq!(st.value(upn), Some("Actor01@lab-a.example"));
}

/// FAILS IF: an application's id is parsed as a user's (and refused as
/// malformed), or an audit record without an initiator names an identity.
#[test]
fn an_app_actor_is_no_row() {
    let rows = silver("lab_a", "entra_audit");
    let (st, v) = directory(&[]);
    let view = st.view(v).unwrap();
    let at = resolve_actors(&keys(&rows), &view, scope(LAB_A)).unwrap();
    let a = Some(guid(ID1));
    assert_eq!(who(&view, &at), [a, None, None, a, a]);
    assert_eq!(rows[1]["actor_kind"], "app");
}

/// FAILS IF: a user's id that is not a GUID is answered as no row instead of
/// refusing the batch.
#[test]
fn a_malformed_user_id_is_refused() {
    let (st, v) = directory(&[]);
    let view = st.view(v).unwrap();
    let key = ActorKey {
        kind: Some("user"),
        id: Some("sp-0001"),
        upn: None,
    };
    assert!(matches!(
        resolve_actors(&[key], &view, scope(LAB_A)),
        Err(ActorRefusal::MalformedId { text, .. }) if text == "sp-0001"
    ));
}

/// FAILS IF: an Office 365 audit record (name only) does not resolve by the
/// directory's comparison key, or each distinct name is looked up more than
/// once.
#[test]
fn o365_audit_resolves_by_upn() {
    let rows = silver("lab_a", "o365_audit");
    assert_eq!(rows.len(), 4);
    assert!(rows.iter().all(|d| d["actor_id"].is_null()));
    let (st, v) = directory(&[]);
    let view = st.view(v).unwrap();
    let before = view.dicts().counters.snapshot();
    let at = resolve_actors(&keys(&rows), &view, scope(LAB_A)).unwrap();
    let after = view.dicts().counters.snapshot();
    assert_eq!(who(&view, &at), [Some(guid(ID1)); 4]);
    assert_eq!(after[1], before[1] + 1, "one lookup for one distinct name");
    assert_eq!(after[0], before[0]);
}

/// FAILS IF: a userPrincipalName two users hold resolves to one of them.
#[test]
fn two_holders_of_a_upn_refuse() {
    let twin = (
        guid("00000009-0000-4000-8000-000000000009"),
        ObservedNode::user("ACTOR01@LAB-A.EXAMPLE", "twin@lab-a.example"),
    );
    let (st, v) = directory(&[twin]);
    let view = st.view(v).unwrap();
    let rows = silver("lab_a", "o365_audit");
    assert_eq!(
        resolve_actors(&keys(&rows), &view, scope(LAB_A)),
        Err(ActorRefusal::AmbiguousUpn {
            upn: "actor01@lab-a.example".into(),
            holders: 2
        })
    );
    // An id still names exactly one of them.
    let by_id = ActorKey {
        kind: Some("user"),
        id: Some(ID1),
        upn: Some("actor01@lab-a.example"),
    };
    let at = resolve_actors(&[by_id], &view, scope(LAB_A)).unwrap();
    assert_eq!(who(&view, &at), [Some(guid(ID1))]);
}

/// FAILS IF: a name held only as a mail address resolves as a
/// userPrincipalName, or a nil object id names the node observed under it.
#[test]
fn a_mail_address_and_a_nil_id_are_no_row() {
    let nil = (
        Guid128([0; 16]),
        ObservedNode::user("nil@lab-a.example", "nil@lab-a.example"),
    );
    let mail_only = (
        guid("00000008-0000-4000-8000-000000000008"),
        ObservedNode::user("other@lab-a.example", "shared@lab-a.example"),
    );
    let (st, v) = directory(&[nil, mail_only]);
    let view = st.view(v).unwrap();
    let keys = [
        ActorKey {
            kind: None,
            id: None,
            upn: Some("shared@lab-a.example"),
        },
        ActorKey {
            kind: Some("user"),
            id: Some("00000000-0000-0000-0000-000000000000"),
            upn: None,
        },
        ActorKey {
            kind: None,
            id: None,
            upn: None,
        },
    ];
    let at = resolve_actors(&keys, &view, scope(LAB_A)).unwrap();
    assert_eq!(at, [NO_ROW; 3]);
}

/// FAILS IF: another tenant's events are resolved against this tenant's
/// directory.
#[test]
fn another_tenants_directory_is_refused() {
    let rows = silver("lab_b", "entra_signin");
    let (st, v) = directory(&[]);
    let view = st.view(v).unwrap();
    assert_eq!(
        resolve_actors(&keys(&rows), &view, scope(LAB_B)),
        Err(ActorRefusal::ForeignDirectory(ScopeMismatch {
            version: scope(LAB_A),
            query: scope(LAB_B)
        }))
    );
}
