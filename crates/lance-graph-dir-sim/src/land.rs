//! Land a simulated version through the canonical write path (feature `land`).
//!
//! The observed directory is W0: one 512-byte row per node, at the node's
//! position in the register. Users take positions `0..users`, groups follow.
//! A row's key is `(classid, ordinal)`: the class (`directory_user` /
//! `directory_group` from the contract codebook) and the node's ordinal in its
//! population. That is `identity[index]` spelled as a key; nothing is minted.
//! Strings stay codes: a UPN or primary SMTP is the [`ValueId`] the store's
//! dictionary already assigned, never text.
//!
//! [`land_version`] turns `diff(observed, target)` into one resident thought
//! over W0: for every node whose properties change it writes the node's row as
//! the target version reads it. thought-git `land` then returns the casts for
//! `persist_cycle` → `LanceCycleWriter`, the one writer. Nothing here writes.
//!
//! ## Row value (480 bytes, little-endian; everything not listed is zero)
//!
//! ```text
//! 0x00  kind       u8   1 = user, 2 = group
//! 0x01  active     u8   0 = unknown (−0), 1 = disabled, 3 = enabled
//! 0x02  present    u8   bit 0 UPN, bit 1 primary SMTP, bit 2 location
//! 0x04  upn        u32  ValueId (0 when absent: presence 0, value 0)
//! 0x08  smtp       u32  ValueId (0 when absent)
//! 0x0C  dn depth   u8
//! 0x10  dn codes   [u8; 16]
//! ```
//!
//! ## What does not land yet, refused by name
//!
//! - **A new node or a new membership** needs a row past W0, and a thought only
//!   writes rows W0 already has.
//! - **A deleted node or a removed membership** is a row written to −0 with
//!   its live bit cleared (register contract C3, EXO-337 / EXO-294 open).
//! - **A recipient change**: the row does not carry the recipient yet.
//!
//! Memberships are the snapshot's bag (`m_user`, `m_group`, aligned by index):
//! they are read as a virtual tuple bag and are not rows of this W0.

use crate::store::{SimError, VersionStore};
use crate::view::View;
use lance_graph_contract::alpha::AlphaAllocation;
use lance_graph_contract::canonical_node::{EdgeBlock, NodeGuid, NodeRow, TailVariant};
use lance_graph_contract::collapse_gate::MailboxId;
use lance_graph_contract::ogar_codebook::{canonical_concept_id, compose_classid};
use lance_graph_planner::persist_sink::{CycleId, SweepSlot};
use lance_graph_thought_git::slots::Slot;
use lance_graph_thought_git::spaces::{row_bytes, Placement, Refusal, ThoughtTables, TABLE_ROWS};
use ogar_dir_core::Guid128;
use ogar_dir_sim::{Change, NodeKind, NodeState, VersionId};

use crate::snapshot::{GroupOrdinal, UserOrdinal};

/// Byte offsets in the row's 480-byte value.
pub mod off {
    #![allow(missing_docs)]
    pub const KIND: usize = 0x00;
    pub const ACTIVE: usize = 0x01;
    pub const PRESENT: usize = 0x02;
    pub const UPN: usize = 0x04;
    pub const SMTP: usize = 0x08;
    pub const DN_DEPTH: usize = 0x0C;
    pub const DN: usize = 0x10;
}

/// `present` bits.
pub const PRESENT_UPN: u8 = 1;
/// `present` bits.
pub const PRESENT_SMTP: u8 = 2;
/// `present` bits.
pub const PRESENT_DN: u8 = 4;

/// The thought that carries a landing (slot 1, generation 0).
const THOUGHT: Slot = Slot {
    index: 1,
    generation: 0,
};

/// Why a version was not turned into casts. Nothing was written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LandRefusal {
    /// A version could not be read.
    Sim(SimError),
    /// The contract codebook has no class for a node kind.
    NoClass(NodeKind),
    /// Users and groups together exceed one thought table's rows.
    TooManyNodes(usize),
    /// The change cannot land yet (see the module doc).
    Unlandable {
        /// The change.
        change: Change,
        /// Why.
        why: &'static str,
    },
    /// The change names a node W0 does not have.
    NotObserved(Guid128),
    /// thought-git refused the write or the landing.
    Thought(Refusal),
}

impl From<SimError> for LandRefusal {
    fn from(e: SimError) -> Self {
        LandRefusal::Sim(e)
    }
}

impl From<Refusal> for LandRefusal {
    fn from(e: Refusal) -> Self {
        LandRefusal::Thought(e)
    }
}

fn class_of(kind: NodeKind) -> Result<u32, LandRefusal> {
    let name = match kind {
        NodeKind::User => "directory_user",
        NodeKind::Group => "directory_group",
    };
    canonical_concept_id(name)
        .map(|c| compose_classid(c, 0))
        .ok_or(LandRefusal::NoClass(kind))
}

/// The row key of the node at `ordinal` in its population.
pub fn key_of(kind: NodeKind, ordinal: u16) -> Result<NodeGuid, LandRefusal> {
    Ok(NodeGuid::mint_for(
        TailVariant::V3,
        class_of(kind)?,
        0,
        0,
        0,
        0,
        0,
        u32::from(ordinal),
    ))
}

/// The row value of one node state (layout in the module doc).
pub fn value_of(state: &NodeState) -> [u8; 480] {
    let mut v = [0u8; 480];
    v[off::KIND] = match state.kind {
        NodeKind::User => 1,
        NodeKind::Group => 2,
    };
    v[off::ACTIVE] = match state.active {
        None => 0,
        Some(false) => 1,
        Some(true) => 3,
    };
    let mut present = 0u8;
    if let Some(u) = state.upn {
        present |= PRESENT_UPN;
        v[off::UPN..off::UPN + 4].copy_from_slice(&u.0.to_le_bytes());
    }
    if let Some(s) = state.primary_smtp {
        present |= PRESENT_SMTP;
        v[off::SMTP..off::SMTP + 4].copy_from_slice(&s.0.to_le_bytes());
    }
    if let Some(dn) = state.dn {
        present |= PRESENT_DN;
        v[off::DN_DEPTH] = dn.depth() as u8;
        v[off::DN..off::DN + 16].copy_from_slice(&dn.bytes());
    }
    v[off::PRESENT] = present;
    v
}

fn row(kind: NodeKind, ordinal: u16, state: &NodeState) -> Result<NodeRow, LandRefusal> {
    Ok(NodeRow {
        key: key_of(kind, ordinal)?,
        edges: EdgeBlock::default(),
        value: value_of(state),
    })
}

/// W0 holds users then groups in one thought table, so both populations
/// together must fit its rows.
fn within_table(users: usize, groups: usize) -> Result<(), LandRefusal> {
    let total = users + groups;
    if total > TABLE_ROWS as usize {
        return Err(LandRefusal::TooManyNodes(total));
    }
    Ok(())
}

/// The row at a population slot. A vacant slot (a node a re-observation
/// deleted keeps its ordinal) is keyed like any other and reads −0: its value
/// is all zero, so every position after it stays where it is.
fn slot_row(
    kind: NodeKind,
    ordinal: u16,
    state: Option<&NodeState>,
) -> Result<NodeRow, LandRefusal> {
    Ok(NodeRow {
        key: key_of(kind, ordinal)?,
        edges: EdgeBlock::default(),
        value: state.map_or([0u8; 480], value_of),
    })
}

/// W0: the observed version's nodes as rows, users then groups.
#[derive(Clone)]
pub struct ObservedRows {
    rows: Vec<NodeRow>,
}

impl ObservedRows {
    /// The rows of `observed`, in register order.
    ///
    /// # Errors
    /// [`LandRefusal::Sim`], [`LandRefusal::NoClass`] or
    /// [`LandRefusal::TooManyNodes`].
    pub fn of(store: &VersionStore, observed: VersionId) -> Result<Self, LandRefusal> {
        let view = store.view(observed)?;
        let (users, groups) = (view.users_len(), view.groups_len());
        within_table(users, groups)?;
        let mut rows = Vec::with_capacity(users + groups);
        for i in 0..users {
            let o = i as u16;
            let state = view
                .user_guid(UserOrdinal(o))
                .and_then(|g| view.node_state(&g));
            rows.push(slot_row(NodeKind::User, o, state.as_ref())?);
        }
        for i in 0..groups {
            let o = i as u16;
            let state = view
                .group_guid(GroupOrdinal(o))
                .and_then(|g| view.node_state(&g));
            rows.push(slot_row(NodeKind::Group, o, state.as_ref())?);
        }
        Ok(Self { rows })
    }

    /// The rows, borrowed as W0.
    pub fn rows(&self) -> &[NodeRow] {
        &self.rows
    }
}

/// The node a property change touches, or why the change cannot land.
fn touched(c: &Change) -> Result<Guid128, LandRefusal> {
    let refuse = |why| {
        Err(LandRefusal::Unlandable {
            change: c.clone(),
            why,
        })
    };
    match c {
        Change::SetAttribute { node, .. }
        | Change::SetActive { node, .. }
        | Change::SetLocation { node, .. } => Ok(*node),
        Change::SetRecipient { .. } => refuse("the row does not carry the recipient yet"),
        Change::CreateNode { .. } => refuse("a new node needs a row past W0"),
        Change::AddMembership { .. } => refuse("a new membership needs a bag row past W0"),
        Change::DeleteNode { .. } => {
            refuse("a delete writes −0 and clears the live bit (EXO-337 open)")
        }
        Change::RemoveMembership { .. } => {
            refuse("a removed membership writes −0 and clears the live bit (EXO-337 open)")
        }
    }
}

fn ordinal_in(view: &View<'_>, g: &Guid128) -> Option<(NodeKind, u16)> {
    if let Some(o) = view.user_ordinal(g) {
        return Some((NodeKind::User, o.0));
    }
    view.group_ordinal(g).map(|o| (NodeKind::Group, o.0))
}

/// The casts that land `target` over W0 (`observed`): one full row per node
/// whose properties differ, as `target` reads it, in W0 order, from
/// `first_position` up. Hand them to `persist_cycle` with a frame on the
/// writer's head.
///
/// Every change of `diff(observed, target)` is checked before anything is
/// written; one change that cannot land refuses the whole version.
///
/// # Errors
/// See [`LandRefusal`].
pub fn land_version(
    store: &VersionStore,
    observed: VersionId,
    w0: &ObservedRows,
    target: VersionId,
    cycle: CycleId,
    owner: MailboxId,
    first_position: u64,
) -> Result<Vec<SweepSlot>, LandRefusal> {
    let changes = store.diff(observed, target)?;
    let mut nodes = Vec::with_capacity(changes.len());
    for c in &changes {
        nodes.push(touched(c)?);
    }
    let before = store.view(observed)?;
    let after = store.view(target)?;
    let alloc = AlphaAllocation::over(w0.rows());
    let mut tt = ThoughtTables::over(&alloc, 0);
    let table = tt.open_table()?;
    tt.place(THOUGHT, Placement::Table(table))?;
    for g in nodes {
        let (kind, o) = ordinal_in(&before, &g).ok_or(LandRefusal::NotObserved(g))?;
        let s = after.node_state(&g).ok_or(LandRefusal::NotObserved(g))?;
        let r = row(kind, o, &s)?;
        tt.write(THOUGHT, r.key, 1, &row_bytes(&r))?;
    }
    Ok(tt.land(THOUGHT, cycle, owner, first_position)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ogar_dir_core::Dn128;
    use ogar_dir_sim::ValueId;

    fn state(active: Option<bool>) -> NodeState {
        NodeState {
            kind: NodeKind::User,
            active,
            upn: None,
            primary_smtp: None,
            dn: None,
            recipient: None,
        }
    }

    /// FAILS IF: a field lands at another offset or byte order, or absent and
    /// code 0 read the same.
    #[test]
    fn the_value_layout_is_pinned_byte_for_byte() {
        let v = value_of(&state(None));
        let mut unknown = [0u8; 480];
        unknown[0] = 1;
        assert_eq!(
            v, unknown,
            "a user with nothing known is kind 1 and −0 elsewhere"
        );
        assert_eq!(value_of(&state(Some(false)))[1], 1);
        assert_eq!(value_of(&state(Some(true)))[1], 3);

        let mut s = state(Some(true));
        s.upn = Some(ValueId(0));
        s.primary_smtp = Some(ValueId(0x0102_0304));
        s.dn = Some(Dn128::new(&[7, 9]).unwrap());
        let v = value_of(&s);
        assert_eq!(v[2], PRESENT_UPN | PRESENT_SMTP | PRESENT_DN);
        assert_eq!(&v[4..8], &[0, 0, 0, 0], "code 0, present");
        assert_eq!(&v[8..12], &[4, 3, 2, 1], "little-endian");
        assert_eq!(v[12], 2);
        assert_eq!(&v[16..18], &[7, 9]);
        assert!(v[18..].iter().all(|&b| b == 0));

        let mut absent = s;
        absent.upn = None;
        assert_eq!(
            value_of(&absent)[2] & PRESENT_UPN,
            0,
            "absent is not code 0"
        );
    }

    /// FAILS IF: a vacant slot is refused or carries a value, or a group
    /// kind reads as a user.
    #[test]
    fn a_vacant_slot_is_keyed_and_reads_minus_zero() {
        let r = slot_row(NodeKind::User, 4, None).unwrap();
        assert_eq!(r.value, [0u8; 480]);
        assert_eq!(
            r.key.as_bytes(),
            key_of(NodeKind::User, 4).unwrap().as_bytes()
        );
        assert_ne!(
            key_of(NodeKind::User, 4).unwrap().as_bytes(),
            key_of(NodeKind::Group, 4).unwrap().as_bytes()
        );
    }

    /// FAILS IF: the bound admits one row past the table, or refuses a full one.
    #[test]
    fn both_populations_together_must_fit_one_table() {
        assert!(within_table(65_535, 1).is_ok());
        assert!(within_table(65_536, 0).is_ok());
        assert_eq!(
            within_table(65_536, 1),
            Err(LandRefusal::TooManyNodes(65_537))
        );
    }
}
