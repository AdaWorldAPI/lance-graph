//! Microsoft 365 Silver (`silver/m365`, mapping `m365.silver.v1`) through the
//! route. The Silver rows are the checked-in expectations, which Vector and
//! upstream VRL 0.31 / 0.40 reproduce (`silver/m365/scripts/run_all.sh`).
//! The tenant and the profile a row is routed by are the ones the Silver
//! program read from the delivery path.

use std::sync::Arc;

use lance_graph_contract::pg_row::{AbsentAs, LaneEncoding, PgType};
use lance_graph_intake::{ColumnConfig, ShapeConfig, SourceProfile, Table};
use lance_graph_vector::{output_profile, Ack, Cell, Event, VectorRoute};
use lance_graph_vrl::{Datum, Recipe, Witness};
use serde_json::Value as Json;

const SCHEMA_REV: &str = "m365.silver.v1";

fn silver(tenant: &str, profile: &str) -> Vec<Json> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/silver/m365/expected/silver.jsonl"
    );
    std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str::<Json>(l).unwrap())
        .filter(|d| d["tenant"] == tenant && d["source_profile"] == profile)
        .collect()
}

fn declared(ty: PgType, encoding: LaneEncoding) -> ColumnConfig {
    ColumnConfig {
        ty: Some(ty),
        encoding: Some(encoding),
        absent: Some(AbsentAs::Null),
    }
}

#[derive(Clone, Copy)]
enum Kind {
    Text,
    Int,
    Seconds,
    Bool,
}

/// A Silver class: `(silver field, kind)`, with a row counter as the key.
fn silver_profile(class: u32, iri: &str, fields: &[(&str, Kind)]) -> Arc<SourceProfile> {
    let mut config = ShapeConfig {
        key: Some("seq".to_owned()),
        ..ShapeConfig::default()
    };
    config
        .columns
        .insert("seq".into(), declared(PgType::Int4, LaneEncoding::Signed));
    let mut pairs: Vec<(String, String)> = vec![("seq".into(), format!("{iri}/seq"))];
    for (name, kind) in fields {
        let column = match kind {
            Kind::Text => declared(PgType::Text, LaneEncoding::TextCode),
            Kind::Int => declared(PgType::Int4, LaneEncoding::Signed),
            Kind::Seconds => declared(PgType::Int8, LaneEncoding::Unsigned),
            Kind::Bool => declared(PgType::Bool, LaneEncoding::Bool),
        };
        config.columns.insert((*name).to_owned(), column);
        pairs.push(((*name).to_owned(), format!("{iri}/{name}")));
    }
    let pairs: Vec<(&str, &str)> = pairs
        .iter()
        .map(|(l, i)| (l.as_str(), i.as_str()))
        .collect();
    SourceProfile::new(class, &pairs, config).unwrap()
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

/// The route a Silver class lands in: `program` names the outputs, each read
/// from one Silver field (`.out = .properties.<field>.value`).
fn route(tenant: &str, profile: &Arc<SourceProfile>, program: &str, out_class: u32) -> VectorRoute {
    let cols: Vec<&str> = profile.fields().map(|(l, _)| l).collect();
    let empty = Table::from_rows_in("silver", profile, &cols, &[]).unwrap();
    let recipe = compile(program, &empty);
    let out = output_profile(&recipe, profile, out_class).unwrap();
    VectorRoute::new(tenant, &out, SCHEMA_REV).unwrap()
}

fn cell(v: &Json) -> Cell<'_> {
    match v {
        Json::Null => Cell::Absent,
        Json::Bool(b) => Cell::Bool(*b),
        Json::Number(n) => Cell::Int(n.as_i64().expect("Silver holds no float")),
        Json::String(s) => Cell::Text(s),
        other => panic!("Silver holds only scalars, got {other}"),
    }
}

/// Hand Silver rows to the route: each output takes the Silver field `map`
/// names for it, the event id and revision come from `.lg`.
fn land(route: &mut VectorRoute, rows: &[Json], map: &[(&'static str, &str)]) -> Ack {
    let events: Vec<Event<'_>> = rows
        .iter()
        .map(|d| Event {
            event_id: d["lg"]["event_id"].as_str().unwrap(),
            schema_rev: d["lg"]["schema_rev"].as_str(),
            fields: map.iter().map(|(out, f)| (*out, cell(&d[*f]))).collect(),
        })
        .collect();
    route.receive_events(&events)
}

const SIGNIN: u32 = 0x2B0A_0101;
const SIGNIN_OUT: u32 = 0x2B0A_0102;
const ALERT: u32 = 0x2B0A_0103;
const ALERT_OUT: u32 = 0x2B0A_0104;

const SIGNIN_PROGRAM: &str = ".upn = .properties.actor_upn.value
.ip = .properties.client_ip.value
.outcome = .properties.outcome.value
.code = .properties.error_code.value
.interactive = .properties.is_interactive.value
.at = .properties.event_time_s.value";
const SIGNIN_MAP: &[(&str, &str)] = &[
    ("upn", "actor_upn"),
    ("ip", "client_ip"),
    ("outcome", "outcome"),
    ("code", "error_code"),
    ("interactive", "is_interactive"),
    ("at", "event_time_s"),
];

fn signin_route(tenant: &str) -> VectorRoute {
    let profile = silver_profile(
        SIGNIN,
        "m365:signin",
        &[
            ("actor_upn", Kind::Text),
            ("client_ip", Kind::Text),
            ("outcome", Kind::Text),
            ("error_code", Kind::Int),
            ("is_interactive", Kind::Bool),
            ("event_time_s", Kind::Seconds),
        ],
    );
    route(tenant, &profile, SIGNIN_PROGRAM, SIGNIN_OUT)
}

/// `(upn, error code)` per landed row, read through a VRL projection; with
/// `failures_only`, the recipe drops the successful sign-ins.
fn signins(t: &Table, failures_only: bool) -> Vec<(Option<String>, i32)> {
    let mut program = ".u = .properties.upn.value\n.c = .properties.code.value".to_owned();
    if failures_only {
        program.push_str("\nif .properties.code.value == 0 { abort }");
    }
    let rows = compile(&program, t).materialize_rows(&witness(t)).unwrap();
    let col = |n: &str| rows.names().iter().position(|x| x == n).unwrap();
    (0..rows.len())
        .map(|i| {
            let upn = rows
                .present(i, col("u"))
                .then(|| match rows.get(i, col("u")) {
                    Datum::U32(c) => t.code_key("upn", c).unwrap(),
                    other => panic!("upn is text, got {other:?}"),
                });
            (upn, rows.get(i, col("c")).as_i32().unwrap())
        })
        .collect()
}

/// FAILS IF: a re-delivered sign-in is appended again, a replay of the whole
/// day appends anything, or the landed lanes read other values than Silver
/// holds (an absent userPrincipalName must read absent, never "").
#[test]
fn signins_land_once_and_read_back_as_silver() {
    let rows = silver("lab_a", "entra_signin");
    assert_eq!(rows.len(), 8, "the fixture's lab_a sign-ins");
    let mut route = signin_route("lab_a");
    assert_eq!(
        land(&mut route, &rows, SIGNIN_MAP),
        Ack::Committed {
            appended: 7,
            duplicates: 1
        }
    );
    assert_eq!(
        land(&mut route, &rows, SIGNIN_MAP),
        Ack::Committed {
            appended: 0,
            duplicates: 8
        }
    );
    assert_eq!(route.table().len(), 7);

    let mut seen = std::collections::HashSet::new();
    let expected: Vec<(Option<String>, i32)> = rows
        .iter()
        .filter(|d| seen.insert(d["lg"]["event_id"].as_str().unwrap().to_owned()))
        .map(|d| {
            (
                d["actor_upn"].as_str().map(str::to_owned),
                d["error_code"].as_i64().unwrap() as i32,
            )
        })
        .collect();
    assert_eq!(signins(route.table(), false), expected);
    assert_eq!(expected.iter().filter(|(u, _)| u.is_none()).count(), 2);
}

/// FAILS IF: a gold recipe over the landed lanes (failed sign-ins) or Quack's
/// count over the same table disagrees with the count taken from Silver.
#[test]
fn a_gold_recipe_over_landed_signins_matches_silver() {
    use lance_graph_quack::bind::{table as draft, Op};
    let rows = silver("lab_a", "entra_signin");
    let mut route = signin_route("lab_a");
    land(&mut route, &rows, SIGNIN_MAP);
    let failed = signins(route.table(), true);
    assert_eq!(
        failed,
        [
            (Some("actor01@lab-a.example".to_owned()), 50126),
            (Some("actor01@lab-a.example".to_owned()), 50126),
        ]
    );
    let t = route.table_mut();
    let mut count = |d| {
        let q = t.bind(&d).unwrap();
        let r = t.select_bound(&q).unwrap();
        t.count_of(&r).unwrap()
    };
    assert_eq!(count(draft("lab_a").where_eq("outcome", "failure")), 2);
    assert_eq!(count(draft("lab_a").where_cmp("code", Op::Gt, 0i32)), 2);
    assert_eq!(
        count(draft("lab_a").where_eq("upn", "actor02@lab-a.example")),
        2
    );
}

/// FAILS IF: a provider update of an alert (same alert id, other content) is
/// dropped as a duplicate, or its re-delivery is appended.
#[test]
fn an_alert_update_lands_as_a_second_version() {
    let rows = silver("lab_a", "defender_alert");
    let profile = silver_profile(
        ALERT,
        "m365:alert",
        &[
            ("native_id", Kind::Text),
            ("status", Kind::Text),
            ("severity", Kind::Text),
        ],
    );
    let program = ".alert = .properties.native_id.value
.status = .properties.status.value
.severity = .properties.severity.value";
    let map = [
        ("alert", "native_id"),
        ("status", "status"),
        ("severity", "severity"),
    ];
    let mut route = route("lab_a", &profile, program, ALERT_OUT);
    assert_eq!(
        land(&mut route, &rows, &map),
        Ack::Committed {
            appended: 4,
            duplicates: 0
        }
    );
    assert_eq!(
        land(&mut route, &rows, &map),
        Ack::Committed {
            appended: 0,
            duplicates: 4
        }
    );
    let t = route.table();
    let read = compile(
        ".a = .properties.alert.value\n.s = .properties.status.value",
        t,
    )
    .materialize_rows(&witness(t))
    .unwrap();
    let col = |n: &str| read.names().iter().position(|x| x == n).unwrap();
    let text = |i: usize, out: &str, column: &str| match read.get(i, col(out)) {
        Datum::U32(c) => t.code_key(column, c).unwrap(),
        other => panic!("{other:?}"),
    };
    let versions: Vec<String> = (0..read.len())
        .filter(|&i| text(i, "a", "alert") == "da000001")
        .map(|i| text(i, "s", "status"))
        .collect();
    assert_eq!(versions, ["new", "resolved"]);
}

/// FAILS IF: the same provider record delivered for two tenants has one
/// event id, so that one tenant's delivery could shadow the other's.
#[test]
fn the_same_record_in_two_tenants_is_two_events() {
    let a = silver("lab_a", "entra_signin");
    let b = silver("lab_b", "entra_signin");
    assert_eq!(b.len(), 1);
    assert_eq!(a[0]["raw"], b[0]["raw"]);
    assert_eq!(a[0]["content_hash"], b[0]["content_hash"]);
    assert_ne!(a[0]["obs_id"], b[0]["obs_id"]);
    assert_ne!(a[0]["lg"]["event_id"], b[0]["lg"]["event_id"]);
    let mut route = signin_route("lab_b");
    assert_eq!(
        land(&mut route, &b, SIGNIN_MAP),
        Ack::Committed {
            appended: 1,
            duplicates: 0
        }
    );
}
