//! Ordinals are append-only within a lineage (DTR-CC-050/051 on EXO-489).
//!
//! A node's ordinal is the slot it arrived at, in the order the history log
//! applied its creates: a re-observation's arrivals and a rule's creates
//! alike. No later version of the lineage moves a slot or gives it to another
//! identity. A departed node keeps its slot, vacant; the same identity coming
//! back takes its slot again. Provenance, diffs and plans still carry
//! identities only.

use lance_graph_dir_sim::*;
use ogar_dir_core::{DirectoryScope, Guid128};
use ogar_dir_sim::*;

const SCOPE: DirectoryScope = DirectoryScope(Guid128([0x5C; 16]));

fn g(n: u8) -> Guid128 {
    Guid128([n; 16])
}

/// Observed first; sorts in the middle.
const ALICE: u8 = 0x80;
/// Arrives second; sorts last.
const ZED: u8 = 0xF0;
/// Arrives third; sorts first, before every node already there.
const ABE: u8 = 0x10;

fn user(n: u8) -> (Guid128, ObservedNode) {
    let mail = format!("u{n:02x}@example.test");
    (g(n), ObservedNode::user(&mail, &mail))
}

fn read(users: &[u8]) -> Observation {
    Observation {
        scope: SCOPE,
        nodes: users.iter().map(|&n| user(n)).collect(),
        members: Vec::new(),
    }
}

fn ord(st: &VersionStore, v: VersionId, n: u8) -> Option<u16> {
    st.view(v).unwrap().user_ordinal(&g(n)).map(|o| o.0)
}

/// The sync path: each re-observation is appended to the log as a delta.
/// FAILS IF a later arrival that sorts first takes an earlier arrival's
/// slot (created nodes numbered in `Guid128` order shifted ZED from 1 to 2
/// here), or a restored store numbers them differently.
#[test]
fn a_later_arrival_that_sorts_first_moves_no_ordinal() {
    let mut st = VersionStore::new();
    let r = st.observe("ad", 0, read(&[ALICE])).unwrap();
    let v1 = st.reobserve("ad", 1, read(&[ALICE, ZED])).unwrap();
    assert_eq!(ord(&st, r, ALICE), Some(0));
    assert_eq!(ord(&st, v1, ZED), Some(1));

    let v2 = st.reobserve("ad", 2, read(&[ALICE, ZED, ABE])).unwrap();
    assert_eq!(ord(&st, v2, ALICE), Some(0), "a base ordinal never moves");
    assert_eq!(ord(&st, v2, ZED), Some(1), "ZED keeps its slot");
    assert_eq!(ord(&st, v2, ABE), Some(2), "ABE takes the next slot");

    // The log replays the deltas in order: the same slots come back.
    let back = VersionStore::restore(st.image()).unwrap();
    for n in [ALICE, ZED, ABE] {
        assert_eq!(ord(&back, v2, n), ord(&st, v2, n), "restored {n:#x}");
    }
}

/// FAILS IF a departure pulls a later slot down (deleting a created node
/// used to remove it, moving ABE from 2 to 1), a vacant slot still reads as
/// its node, or a returning identity is given a new slot.
#[test]
fn a_departed_node_keeps_its_slot_vacant_and_gets_it_back() {
    let mut st = VersionStore::new();
    st.observe("ad", 0, read(&[ALICE])).unwrap();
    st.reobserve("ad", 1, read(&[ALICE, ZED])).unwrap();
    st.reobserve("ad", 2, read(&[ALICE, ZED, ABE])).unwrap();

    let gone = st.reobserve("ad", 3, read(&[ALICE, ABE])).unwrap();
    let view = st.view(gone).unwrap();
    assert_eq!(view.user_ordinal(&g(ZED)), None);
    assert_eq!(view.user_guid(UserOrdinal(1)), None, "slot 1 is vacant");
    assert_eq!(view.users_len(), 3, "the vacant slot is kept");
    assert_eq!(ord(&st, gone, ABE), Some(2), "ABE did not move down");

    let back = st.reobserve("ad", 4, read(&[ALICE, ZED, ABE])).unwrap();
    assert_eq!(ord(&st, back, ZED), Some(1), "ZED takes its own slot back");
    assert_eq!(st.view(back).unwrap().users_len(), 3, "no new slot");
}

const R: RuleId = RuleId {
    name: "Propose",
    version: 1,
};

struct Propose(Vec<Change>);
impl Rule for Propose {
    fn id(&self) -> RuleId {
        R
    }
    fn propose(&self, _: &View<'_>, _: &[EvidenceRef]) -> Vec<Change> {
        self.0.clone()
    }
}

fn create(n: u8, state: NodeState) -> Change {
    Change::CreateNode { node: g(n), state }
}

fn group() -> NodeState {
    NodeState {
        kind: NodeKind::Group,
        active: Some(true),
        upn: None,
        primary_smtp: None,
        dn: None,
        recipient: None,
    }
}

/// Simulated nodes get append-only slots too, and a vacant slot is no live
/// row in a query. FAILS IF the created groups are numbered by `Guid128`
/// (ABE before ZED), or a deleted created group is still kept by
/// `NOT mail-enabled`: its slot was counted live by `ones(created.len())`.
#[test]
fn simulated_nodes_are_append_only_and_a_vacant_slot_is_no_live_row() {
    let mut st = VersionStore::new();
    let r = st.observe("ad", 0, read(&[ALICE])).unwrap();
    let ev = [EvidenceRef("REQ".into())];
    let v1 = st
        .simulate(r, &Propose(vec![create(ZED, group())]), &ev)
        .unwrap();
    let v2 = st
        .simulate(v1, &Propose(vec![create(ABE, group())]), &ev)
        .unwrap();
    let view = st.view(v2).unwrap();
    assert_eq!(view.group_ordinal(&g(ZED)).map(|o| o.0), Some(0));
    assert_eq!(view.group_ordinal(&g(ABE)).map(|o| o.0), Some(1));

    let delete = Change::DeleteNode {
        node: g(ZED),
        state: group(),
    };
    let v3 = st.simulate(v2, &Propose(vec![delete]), &ev).unwrap();
    let view = st.view(v3).unwrap();
    assert_eq!(view.group_ordinal(&g(ABE)).map(|o| o.0), Some(1));
    assert_eq!(view.group_guid(GroupOrdinal(0)), None);
    let not_mail = GroupWhere::Not(Box::new(GroupWhere::Is(GroupProperty::MailEnabled)));
    assert_eq!(
        groups_where(&view, &not_mail).rows(),
        vec![1],
        "only ABE: the vacant slot 0 is no group"
    );
    // Provenance still carries identities: the delete is recorded by GUID.
    assert_eq!(
        st.diff(v2, v3).unwrap(),
        vec![Change::DeleteNode {
            node: g(ZED),
            state: group()
        }]
    );
}

/// A user query does not keep a vacant created slot: its key lane is cleared
/// on delete and the live plane leaves it out, so the departed user's own
/// key finds nothing. FAILS IF a departed created user keeps its key and
/// still counts as a live row.
#[test]
fn a_vacant_created_user_matches_no_key() {
    let mut st = VersionStore::new();
    st.observe("ad", 0, read(&[ALICE])).unwrap();
    st.reobserve("ad", 1, read(&[ALICE, ZED])).unwrap();
    let gone = st.reobserve("ad", 2, read(&[ALICE])).unwrap();
    let key = st.dicts().key_lookup("uf0@example.test").unwrap();
    let view = st.view(gone).unwrap();
    assert!(users_with_key(&view, Attribute::Upn, key).is_empty());
    assert_eq!(view.users_len(), 2, "slot 1 stays reserved");
}
