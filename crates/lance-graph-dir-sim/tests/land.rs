//! A simulated version lands through the canonical write path: dir-sim →
//! thought-git `land` → `persist_cycle` → `LanceCycleWriter`, read back from a
//! reopened store.

use lance_graph::graph::cycle_sink::LanceCycleWriter;
use lance_graph_contract::scheduler::DatasetVersion;
use lance_graph_dir_sim::land::{land_version, off, value_of, LandRefusal, ObservedRows};
use lance_graph_dir_sim::rule::Rule;
use lance_graph_dir_sim::view::View;
use lance_graph_dir_sim::*;
use lance_graph_planner::persist_sink::{persist_cycle, CommitOutcome, CycleFrame, CycleId};
use ogar_dir_core::{DirectoryScope, Guid128};
use ogar_dir_sim::*;

fn g(n: u8) -> Guid128 {
    Guid128([n; 16])
}
const ALICE: u8 = 0xA1;
const BOB: u8 = 0xB0;
const CAROL: u8 = 0xC4;
const STAFF: u8 = 0xE0;
const SCOPE: DirectoryScope = DirectoryScope(Guid128([0x5C; 16]));
const OWNER: u32 = 9;

fn observed() -> Observation {
    let mut alice = ObservedNode::user("alice@example.test", "alice@example.test");
    alice.active = Some(true);
    let mut bob = ObservedNode::user("bob@example.test", "bob@example.test");
    bob.active = Some(true);
    let mut carol = ObservedNode::user("carol@example.test", "carol@example.test");
    carol.active = Some(true);
    Observation {
        scope: SCOPE,
        nodes: vec![
            (g(ALICE), alice),
            (g(BOB), bob),
            (g(CAROL), carol),
            (g(STAFF), ObservedNode::group()),
        ],
        members: vec![(g(ALICE), g(STAFF))],
    }
}

/// Disables the named users (compare-and-set on the flag they hold).
struct Disable(Vec<Guid128>);

impl Rule for Disable {
    fn id(&self) -> RuleId {
        RuleId {
            name: "Disable",
            version: 1,
        }
    }
    fn propose(&self, v: &View<'_>, _: &[EvidenceRef]) -> Vec<Change> {
        self.0
            .iter()
            .map(|n| Change::SetActive {
                node: *n,
                from: v.node_state(n).and_then(|s| s.active),
                to: Some(false),
            })
            .collect()
    }
}

/// Removes one membership: a change that cannot land yet.
struct Leave(Guid128, Guid128);

impl Rule for Leave {
    fn id(&self) -> RuleId {
        RuleId {
            name: "Leave",
            version: 1,
        }
    }
    fn propose(&self, _: &View<'_>, _: &[EvidenceRef]) -> Vec<Change> {
        vec![Change::RemoveMembership {
            user: self.0,
            group: self.1,
        }]
    }
}

fn ev() -> Vec<EvidenceRef> {
    vec![EvidenceRef("REQ-1".into())]
}

fn run<F: std::future::Future>(f: F) -> F::Output {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(f)
}

/// FAILS IF: a row other than the changed nodes' is cast, a cast is not the
/// target's full row, the cycle does not commit once at the writer's next
/// version, or a reopened store reads anything else back.
#[test]
fn a_disabled_user_lands_through_the_canonical_writer() {
    let mut st = VersionStore::new();
    let g0 = st.observe("lab", 1_000, observed()).unwrap();
    let g1 = st.simulate(g0, &Disable(vec![g(BOB)]), &ev()).unwrap();
    let w0 = ObservedRows::of(&st, g0).unwrap();
    assert_eq!(w0.rows().len(), 4, "three users and one group");

    let casts = land_version(&st, g0, &w0, g1, CycleId(1), OWNER, 0).unwrap();
    // Users are sorted by identity: ALICE 0, BOB 1, CAROL 2.
    let bob = st.view(g1).unwrap().node_state(&g(BOB)).unwrap();
    assert_eq!(casts.iter().map(|c| c.row).collect::<Vec<_>>(), [1]);
    assert_eq!(&casts[0].payload[32..], &value_of(&bob)[..]);
    assert_eq!(casts[0].payload[32 + off::ACTIVE], 1, "disabled");
    assert_eq!(
        w0.rows()[1].value[off::ACTIVE],
        3,
        "W0 still reads the observed, enabled row"
    );
    assert_eq!(&casts[0].payload[..16], w0.rows()[1].key.as_bytes());

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("dirsim.lance");
    let path = path.to_str().unwrap();
    run(async {
        let mut w = LanceCycleWriter::open(path).await.unwrap();
        let out = persist_cycle(
            &mut w,
            CycleFrame::new(CycleId(1), DatasetVersion(0)),
            casts.clone(),
        )
        .await
        .unwrap();
        assert!(
            matches!(out, CommitOutcome::Committed { version, cycle, .. }
                if version == DatasetVersion(1) && cycle == CycleId(1)),
            "{out:?}"
        );
        drop(w);
        let w = LanceCycleWriter::open(path).await.unwrap();
        let image = w.scan_image(CycleId(1)).await.unwrap();
        assert_eq!(image.len(), 1);
        assert_eq!(image.get(&1).unwrap(), &casts[0].payload);
    });
}

/// FAILS IF: an unchanged version casts anything.
#[test]
fn an_unchanged_version_casts_nothing() {
    let mut st = VersionStore::new();
    let g0 = st.observe("lab", 1_000, observed()).unwrap();
    let w0 = ObservedRows::of(&st, g0).unwrap();
    let casts = land_version(&st, g0, &w0, g0, CycleId(1), OWNER, 0).unwrap();
    assert!(casts.is_empty());
}

/// FAILS IF: a change that has no row to land on is half-landed instead of
/// refused, or the refusal does not name it.
#[test]
fn a_removed_membership_is_refused_whole() {
    let mut st = VersionStore::new();
    let g0 = st.observe("lab", 1_000, observed()).unwrap();
    let g1 = st.simulate(g0, &Disable(vec![g(BOB)]), &ev()).unwrap();
    let g2 = st.simulate(g1, &Leave(g(ALICE), g(STAFF)), &ev()).unwrap();
    let w0 = ObservedRows::of(&st, g0).unwrap();
    match land_version(&st, g0, &w0, g2, CycleId(1), OWNER, 0) {
        Err(LandRefusal::Unlandable {
            change: Change::RemoveMembership { user, group },
            ..
        }) => assert_eq!((user, group), (g(ALICE), g(STAFF))),
        other => panic!("{other:?}"),
    }
}

/// FAILS IF: a re-observation that deleted a user cannot build W0, or the
/// survivor's change lands on a shifted position.
#[test]
fn a_reobserved_deletion_leaves_a_vacant_slot_and_positions_stay() {
    let mut st = VersionStore::new();
    st.observe("lab", 1_000, observed()).unwrap();
    let mut next = observed();
    next.nodes.retain(|(id, _)| *id != g(ALICE));
    next.members.clear();
    let g1 = st.reobserve("lab", 2_000, next).unwrap();
    let w0 = ObservedRows::of(&st, g1).unwrap();
    assert_eq!(w0.rows().len(), 4, "ALICE's slot is kept");
    assert_eq!(w0.rows()[0].value, [0u8; 480], "and reads −0");

    let g2 = st.simulate(g1, &Disable(vec![g(CAROL)]), &ev()).unwrap();
    let casts = land_version(&st, g1, &w0, g2, CycleId(1), OWNER, 0).unwrap();
    assert_eq!(casts.iter().map(|c| c.row).collect::<Vec<_>>(), [2]);
}
