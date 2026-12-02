//! Probe (no production change): can one index over the durable base W0 serve
//! many resident thought-git branches, with `temporal.rs` as the oracle?
//!
//! The rule under test, for a predicate that reads only its own row:
//!
//! ```text
//! M_branch = (M_W0 \ D_branch) ∪ matches(branch view, D_branch)
//! ```
//!
//! `D_branch` is `checkout(head).changed()`, an `AlphaMask` over W0 ordinals.
//! The W0 side (`M_W0`, the four status masks, the ordered permutation, the
//! per-owner chains) is built once and shared by every branch; per branch only
//! the rows in `D` are read through the branch view. Every answer is compared
//! with `deinterlace_indices` / `classify` / `local_trajectories_indices` run
//! over the whole branch view.
//!
//! Coordinates are translated, never intersected:
//! - `temporal.rs` returns u32 positions into the slice it was given;
//!   `pos_to_ord` maps them to W0 ordinals.
//! - thought-git masks are W0 ordinals.
//! - Lance returns row addresses; a binding (fragment id, offset) -> ordinal,
//!   read once per dataset version, maps them. Compaction moves rows, so the
//!   binding is rebuilt after it.
//!
//! Answers are compared as masks and as ordinal pointer tables; no row is
//! decoded into an owned tuple. Each guard has a disable switch
//! (`PROBE_DISABLE=<name>`) that swaps in the wrong form, and every disable
//! run must fail.
//!
//! Separate fixture from the sealed cycle store: R7 of
//! `.claude/plans/exo511-compaction-middle-ground-v1.md` refuses indexed
//! datasets, so this dataset is its own temporary store.
#![cfg(feature = "land")]

use std::collections::{BTreeMap, HashMap};
use std::sync::Once;

use lance_graph_contract::alpha::{AlphaAllocation, AlphaMask};
use lance_graph_contract::canonical_node::{EdgeBlock, NodeGuid, NodeRow, TailVariant};
use lance_graph_contract::collapse_gate::MailboxId;
use lance_graph_planner::temporal::{
    DeinterlaceRow, DepClosure, DepEdge, DependsClosure, LanceVersion, LocalCausalRow, NoDeps,
    QueryReference, TemporalStatus, classify, deinterlace_indices, local_trajectories_indices,
};
use lance_graph_thought_git::slots::Slot;
use lance_graph_thought_git::spaces::reads::Head;
use lance_graph_thought_git::spaces::{Placement, SLOT, TableId, ThoughtRow, ThoughtTables};

// ─── Disable switches ───────────────────────────────────────────────────────

fn disabled(guard: &str) -> bool {
    static SAY: Once = Once::new();
    let on = std::env::var("PROBE_DISABLE").is_ok_and(|v| v == guard);
    if on {
        SAY.call_once(|| eprintln!("DISABLE {guard} APPLIED"));
    }
    on
}

// ─── Row layout (value slots 2..=4 of the 512-byte row) ─────────────────────
//
// slot 2: ver u64 [0..8], knowable u64 [8..16]
// slot 3: hlc u64 [0..8], flags u8 [8] (bit 0 receipt, bit 1 hlc),
//         dep_ready u8 [9], dep_obj u32 [10..14] (W0 ordinal, NONE = no edge)
// slot 4: owner u32 [0..4], cast_seq u64 [4..12]

const N: u32 = 300;
const NONE: u32 = u32::MAX;
const F_RECEIPT: u8 = 1;
const F_HLC: u8 = 2;

/// Byte offset of `(slot, byte)` in a 512-byte row image.
const fn at(slot: usize, byte: usize) -> usize {
    slot * SLOT + byte
}

fn put_u64(b: &mut [u8; 512], off: usize, v: u64) {
    b[off..off + 8].copy_from_slice(&v.to_le_bytes());
}
fn put_u32(b: &mut [u8; 512], off: usize, v: u32) {
    b[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

/// Field writers on a row image (fixture construction and thought writes).
fn set_ver(b: &mut [u8; 512], v: u64) {
    put_u64(b, at(2, 0), v);
}
fn set_knowable(b: &mut [u8; 512], v: u64) {
    put_u64(b, at(2, 8), v);
}
fn set_hlc(b: &mut [u8; 512], h: Option<u64>) {
    put_u64(b, at(3, 0), h.unwrap_or(0));
    b[at(3, 8)] = (b[at(3, 8)] & !F_HLC) | if h.is_some() { F_HLC } else { 0 };
}
fn set_receipt(b: &mut [u8; 512], r: bool) {
    b[at(3, 8)] = (b[at(3, 8)] & !F_RECEIPT) | if r { F_RECEIPT } else { 0 };
}
fn set_dep_ready(b: &mut [u8; 512], r: u8) {
    b[at(3, 9)] = r;
}
fn set_dep_obj(b: &mut [u8; 512], o: u32) {
    put_u32(b, at(3, 10), o);
}
fn set_owner(b: &mut [u8; 512], o: u32) {
    put_u32(b, at(4, 0), o);
}
fn set_cast_seq(b: &mut [u8; 512], s: u64) {
    put_u64(b, at(4, 4), s);
}

/// One row as a head reads it, in place: a W0 row, or a thought's view (base
/// slot XOR delta word). Fields are read from the 16-byte slot through the
/// layout above; nothing is decoded into an owned value.
#[derive(Clone, Copy)]
enum Src<'t> {
    Base(&'t NodeRow),
    View(ThoughtRow<'t>),
}

impl Src<'_> {
    fn slot(&self, s: usize) -> [u8; SLOT] {
        match self {
            Src::Base(r) => r.value[(s - 2) * SLOT..(s - 1) * SLOT]
                .try_into()
                .expect("16 bytes"),
            Src::View(v) => v.slot(s).expect("slot in row"),
        }
    }
    fn u64_at(&self, s: usize, b: usize) -> u64 {
        let w = self.slot(s);
        u64::from_le_bytes(w[b..b + 8].try_into().expect("8 bytes"))
    }
    fn u32_at(&self, s: usize, b: usize) -> u32 {
        let w = self.slot(s);
        u32::from_le_bytes(w[b..b + 4].try_into().expect("4 bytes"))
    }
    fn flags(&self) -> u8 {
        self.slot(3)[8]
    }
    fn has_receipt(&self) -> bool {
        self.flags() & F_RECEIPT != 0
    }
    /// THE no-receipt translation, stated once: a row with no durable receipt
    /// is pending, i.e. newer than every concrete horizon (`u64::MAX`).
    fn eff_ver(&self) -> LanceVersion {
        if self.has_receipt() {
            self.u64_at(2, 0)
        } else {
            u64::MAX
        }
    }
    fn knowable(&self) -> LanceVersion {
        self.u64_at(2, 8)
    }
    fn hlc(&self) -> Option<u64> {
        (self.flags() & F_HLC != 0).then(|| self.u64_at(3, 0))
    }
    fn dep_ready(&self) -> u8 {
        self.slot(3)[9]
    }
    fn dep_obj(&self) -> u32 {
        self.u32_at(3, 10)
    }
    fn owner(&self) -> u32 {
        self.u32_at(4, 0)
    }
    fn cast_seq(&self) -> u64 {
        self.u64_at(4, 4)
    }
    /// `deinterlace_indices`' sort key, spelled as it does.
    fn key(&self) -> (u64, u64) {
        let v = self.eff_ver();
        (self.hlc().unwrap_or(v), v)
    }
}

// ─── Fixture ────────────────────────────────────────────────────────────────

fn w0() -> Vec<NodeRow> {
    (0..N)
        .map(|i| {
            let mut b = [0u8; 512];
            let i64_ = u64::from(i);
            set_ver(&mut b, 1 + (i64_ * 7) % 40);
            set_knowable(&mut b, if i % 11 == 0 { 25 } else { 0 });
            set_receipt(&mut b, i % 17 != 0);
            set_hlc(&mut b, (i % 3 == 0).then(|| 1 + (i64_ * 11) % 40));
            set_dep_ready(&mut b, (i % 2) as u8);
            set_dep_obj(&mut b, if i % 9 == 0 { (i + 4) % N } else { NONE });
            set_owner(&mut b, 40 + i % 4);
            set_cast_seq(&mut b, (i64_ * 13) % 50);
            NodeRow {
                key: NodeGuid::mint_for(TailVariant::V3, 0x0C0C_0000, 1, 2, 3, 4, 0x22, i + 1),
                edges: EdgeBlock::default(),
                value: b[32..].try_into().expect("480 bytes"),
            }
        })
        .collect()
}

fn subjects() -> Vec<String> {
    (0..N).map(|o| format!("row/{o}")).collect()
}

fn ord_of_subject(s: &str) -> u32 {
    s.strip_prefix("row/")
        .and_then(|n| n.parse().ok())
        .expect("subject is row/<ordinal>")
}

// ─── Oracle side: temporal.rs over the whole branch view ────────────────────

/// One row of the oracle's input slice: a borrowed view plus its subject.
#[derive(Clone, Copy)]
struct Lens<'t> {
    src: Src<'t>,
    subject: &'t str,
}

impl DeinterlaceRow for Lens<'_> {
    fn subject(&self) -> &str {
        self.subject
    }
    fn lance_version(&self) -> LanceVersion {
        self.src.eff_ver()
    }
    fn knowable_from(&self) -> LanceVersion {
        self.src.knowable()
    }
    fn hlc_tick(&self) -> Option<u64> {
        self.src.hlc()
    }
}

impl LocalCausalRow for Lens<'_> {
    fn owner(&self) -> MailboxId {
        self.src.owner()
    }
    fn cast_seq(&self) -> u64 {
        self.src.cast_seq()
    }
}

/// A data-causal closure that reads ANOTHER row of the same view: subject `y`
/// is ready iff the row it depends on carries `dep_ready == 1` in this view.
/// Not row-local, by construction.
struct ViewDeps<'v, 't> {
    lens: &'v [Lens<'t>],
    ord_to_pos: &'v [u32],
}

impl DependsClosure for ViewDeps<'_, '_> {
    fn closure_at(&self, subject: &str, _v: &QueryReference) -> DepClosure {
        let y = ord_of_subject(subject);
        let src = self.lens[self.ord_to_pos[y as usize] as usize].src;
        let obj = src.dep_obj();
        if obj == NONE {
            return DepClosure::ready();
        }
        let ready = self.lens[self.ord_to_pos[obj as usize] as usize]
            .src
            .dep_ready()
            == 1;
        DepClosure {
            edges: vec![DepEdge {
                subject: subject.to_string(),
                predicate: "depends_on".into(),
                object: format!("row/{obj}"),
            }],
            satisfied: ready,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Deps {
    None,
    View,
}

const STATUSES: [TemporalStatus; 4] = [
    TemporalStatus::Contemporary,
    TemporalStatus::Anachronistic,
    TemporalStatus::Spoiler,
    TemporalStatus::Unknowable,
];

fn status_ix(s: TemporalStatus) -> usize {
    STATUSES
        .iter()
        .position(|&x| x == s)
        .expect("four statuses")
}

/// What one query answers, every coordinate a W0 ordinal.
#[derive(Debug, PartialEq, Eq)]
struct Answer {
    member: AlphaMask,
    status: [AlphaMask; 4],
    order: Vec<u32>,
    chains: BTreeMap<MailboxId, Vec<u32>>,
}

fn mask_of(n: u32, ords: impl IntoIterator<Item = u32>) -> AlphaMask {
    let mut w = vec![0u64; (n as usize).div_ceil(64)];
    for o in ords {
        w[(o / 64) as usize] |= 1 << (o % 64);
    }
    AlphaMask::from_words(w.into_boxed_slice(), n)
}

/// Set bits of a mask, word by word.
fn ones(m: &AlphaMask) -> impl Iterator<Item = u32> + '_ {
    m.words().iter().enumerate().flat_map(|(wi, &w)| {
        let mut w = w;
        std::iter::from_fn(move || {
            (w != 0).then(|| {
                let b = w.trailing_zeros();
                w &= w - 1;
                wi as u32 * 64 + b
            })
        })
    })
}

/// The oracle: `temporal.rs` over `lens` (in whatever order it is given),
/// positions translated to ordinals through `pos_to_ord`.
fn oracle(lens: &[Lens<'_>], pos_to_ord: &[u32], q: &QueryReference, deps: Deps) -> Answer {
    let mut ord_to_pos = vec![NONE; N as usize];
    for (p, &o) in pos_to_ord.iter().enumerate() {
        ord_to_pos[o as usize] = p as u32;
    }
    let positions = match deps {
        Deps::None => deinterlace_indices(lens, q, &NoDeps),
        Deps::View => deinterlace_indices(
            lens,
            q,
            &ViewDeps {
                lens,
                ord_to_pos: &ord_to_pos,
            },
        ),
    };
    let order: Vec<u32> = positions.iter().map(|&p| pos_to_ord[p as usize]).collect();
    let mut st: [Vec<u32>; 4] = Default::default();
    for (p, l) in lens.iter().enumerate() {
        let s = classify(l.src.eff_ver(), l.src.knowable(), q);
        st[status_ix(s)].push(pos_to_ord[p]);
    }
    let chains = local_trajectories_indices(lens)
        .into_iter()
        .map(|(owner, ps)| (owner, ps.iter().map(|&p| pos_to_ord[p as usize]).collect()))
        .collect();
    Answer {
        member: mask_of(N, order.iter().copied()),
        status: st.map(|v| mask_of(N, v)),
        order,
        chains,
    }
}

// ─── Index side: built once over W0, patched per branch by D ────────────────

/// The W0 index: query-independent, built once.
struct W0Index {
    /// W0 ordinals ordered by (temporal key, ordinal).
    order: Vec<u32>,
    /// Per owner, W0 ordinals ordered by (cast_seq, ordinal).
    chains: BTreeMap<MailboxId, Vec<u32>>,
    /// Reverse dependency edges over W0 (CSR): who depends on ordinal `o`.
    dep_off: Vec<u32>,
    dep_by: Vec<u32>,
}

/// Tie-break on the ordinal. Under `tie_order` the ties go the other way,
/// which is what an index with unspecified equal-key order may return.
fn tie(o: u32) -> i64 {
    if disabled("tie_order") {
        -i64::from(o)
    } else {
        i64::from(o)
    }
}

fn build_index(w0: &[NodeRow]) -> W0Index {
    let src = |o: u32| Src::Base(&w0[o as usize]);
    let mut order: Vec<u32> = (0..N).collect();
    order.sort_unstable_by_key(|&o| (src(o).key(), tie(o)));
    let mut chains: BTreeMap<MailboxId, Vec<u32>> = BTreeMap::new();
    for o in 0..N {
        chains.entry(src(o).owner()).or_default().push(o);
    }
    for c in chains.values_mut() {
        c.sort_unstable_by_key(|&o| (src(o).cast_seq(), tie(o)));
    }
    let mut count = vec![0u32; N as usize + 1];
    for o in 0..N {
        let obj = src(o).dep_obj();
        if obj != NONE {
            count[obj as usize + 1] += 1;
        }
    }
    for i in 0..N as usize {
        count[i + 1] += count[i];
    }
    let mut fill = count.clone();
    let mut dep_by = vec![0u32; count[N as usize] as usize];
    for o in 0..N {
        let obj = src(o).dep_obj();
        if obj != NONE {
            dep_by[fill[obj as usize] as usize] = o;
            fill[obj as usize] += 1;
        }
    }
    W0Index {
        order,
        chains,
        dep_off: count,
        dep_by,
    }
}

/// The W0 answer for one query: built once per (query, deps), shared by every
/// branch. Order and chains are not here; they are query-independent.
struct W0Answer {
    member: AlphaMask,
    status: [AlphaMask; 4],
}

/// The row-local verdict plus the data axis, read through any view.
fn admitted<'t>(view: &dyn Fn(u32) -> Src<'t>, o: u32, q: &QueryReference, deps: Deps) -> bool {
    let s = view(o);
    let status = classify(s.eff_ver(), s.knowable(), q);
    let ready = match deps {
        Deps::None => true,
        Deps::View => s.dep_obj() == NONE || view(s.dep_obj()).dep_ready() == 1,
    };
    q.mode.admits(status) && ready
}

fn answer_w0(w0: &[NodeRow], q: &QueryReference, deps: Deps) -> W0Answer {
    let view = |o: u32| Src::Base(&w0[o as usize]);
    let mut st: [Vec<u32>; 4] = Default::default();
    for o in 0..N {
        let s = view(o);
        st[status_ix(classify(s.eff_ver(), s.knowable(), q))].push(o);
    }
    W0Answer {
        member: mask_of(N, (0..N).filter(|&o| admitted(&view, o, q, deps))),
        status: st.map(|v| mask_of(N, v)),
    }
}

/// `D` widened by the rows whose data-axis verdict reads a row in `D`: the
/// one-hop reverse closure. Under `deps_closure` it is not widened.
fn widen(idx: &W0Index, d: &AlphaMask) -> AlphaMask {
    if disabled("deps_closure") {
        return d.clone();
    }
    let extra = ones(d).flat_map(|o| {
        idx.dep_by[idx.dep_off[o as usize] as usize..idx.dep_off[o as usize + 1] as usize]
            .iter()
            .copied()
    });
    d.or(&mask_of(N, extra))
}

/// One branch through the shared index: only rows in `D` (or its widening)
/// are read through the branch view.
fn answer_branch<'t>(
    w0: &[NodeRow],
    idx: &W0Index,
    base: &W0Answer,
    view: &dyn Fn(u32) -> Src<'t>,
    d: &AlphaMask,
    q: &QueryReference,
    deps: Deps,
) -> Answer {
    let dx = match deps {
        Deps::None => d.clone(),
        Deps::View => widen(idx, d),
    };
    let hit = mask_of(N, ones(&dx).filter(|&o| admitted(view, o, q, deps)));
    let member = if disabled("plain_union") {
        base.member.or(&hit)
    } else {
        base.member.and_not(&dx).or(&hit)
    };

    // Status is row-local: patch by D alone.
    let mut st_d: [Vec<u32>; 4] = Default::default();
    for o in ones(d) {
        let s = view(o);
        st_d[status_ix(classify(s.eff_ver(), s.knowable(), q))].push(o);
    }
    let status: [AlphaMask; 4] = std::array::from_fn(|k| {
        let patch = mask_of(N, st_d[k].iter().copied());
        if disabled("status_patch") {
            base.status[k].or(&patch)
        } else {
            base.status[k].and_not(d).or(&patch)
        }
    });

    // Order: W0's permutation minus dx, merged with dx's admitted rows
    // ordered by their branch key; ties by ordinal on both sides.
    let base_key = |o: u32| (Src::Base(&w0[o as usize]).key(), tie(o));
    let a: Vec<u32> = idx
        .order
        .iter()
        .copied()
        .filter(|&o| base.member.contains(o) && !dx.contains(o))
        .collect();
    let mut b: Vec<u32> = ones(&hit).collect();
    b.sort_unstable_by_key(|&o| (view(o).key(), tie(o)));
    let mut order = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    while i < a.len() || j < b.len() {
        let take_a =
            j == b.len() || (i < a.len() && base_key(a[i]) <= (view(b[j]).key(), tie(b[j])));
        if take_a {
            order.push(a[i]);
            i += 1;
        } else {
            order.push(b[j]);
            j += 1;
        }
    }

    // Layer 1: per owner, W0 chain minus D merged with D's rows by their
    // branch (owner, cast_seq). Not a membership question: every row is in.
    let mut moved: BTreeMap<MailboxId, Vec<u32>> = BTreeMap::new();
    for o in ones(d) {
        moved.entry(view(o).owner()).or_default().push(o);
    }
    for c in moved.values_mut() {
        c.sort_unstable_by_key(|&o| (view(o).cast_seq(), tie(o)));
    }
    let mut chains: BTreeMap<MailboxId, Vec<u32>> = BTreeMap::new();
    let owners: std::collections::BTreeSet<MailboxId> =
        idx.chains.keys().chain(moved.keys()).copied().collect();
    for owner in owners {
        let a: Vec<u32> = idx
            .chains
            .get(&owner)
            .map(|c| c.iter().copied().filter(|&o| !d.contains(o)).collect())
            .unwrap_or_default();
        let b = moved.remove(&owner).unwrap_or_default();
        let bk = |o: u32| (Src::Base(&w0[o as usize]).cast_seq(), tie(o));
        let mut out = Vec::with_capacity(a.len() + b.len());
        let (mut i, mut j) = (0, 0);
        while i < a.len() || j < b.len() {
            let take_a =
                j == b.len() || (i < a.len() && bk(a[i]) <= (view(b[j]).cast_seq(), tie(b[j])));
            if take_a {
                out.push(a[i]);
                i += 1;
            } else {
                out.push(b[j]);
                j += 1;
            }
        }
        if !out.is_empty() {
            chains.insert(owner, out);
        }
    }

    Answer {
        member,
        status,
        order,
        chains,
    }
}

// ─── Resident fixture: two thoughts with deliberate cases ───────────────────

fn thought(index: u8, generation: u32) -> Slot {
    Slot { index, generation }
}

/// Rewrite one row of `t` through `f`, starting from what `t` reads.
fn edit(
    tt: &mut ThoughtTables<'_>,
    w0: &[NodeRow],
    t: Slot,
    o: u32,
    f: impl FnOnce(&mut [u8; 512]),
) {
    let mut b = tt.read(t, w0[o as usize].key).expect("placed, allocated");
    f(&mut b);
    tt.write(t, w0[o as usize].key, 1, &b)
        .expect("write admitted");
}

/// The first W0 ordinal satisfying `p` that `used` does not hold yet.
fn pick(w0: &[NodeRow], used: &mut Vec<u32>, p: impl Fn(Src<'_>, u32) -> bool) -> u32 {
    let o = (0..N)
        .find(|&o| !used.contains(&o) && p(Src::Base(&w0[o as usize]), o))
        .expect("fixture has a candidate");
    used.push(o);
    o
}

/// Named ordinals the cases hang on.
struct Cases {
    enter: u32,
    leave: u32,
    strip: u32,
    grant: u32,
    tie: u32,
    unknow: u32,
    dep_obj: u32,
    dep_subject: u32,
    moved: u32,
}

/// T1 = slot 1, its own table; T2 = slot 2, slot 2 (ver/knowable) of a shared
/// table.
fn seed(tt: &mut ThoughtTables<'_>, w0: &[NodeRow]) -> Cases {
    let own = tt.open_table().expect("table");
    let shared = tt.open_table().expect("table");
    tt.place(thought(1, 0), Placement::Table(own)).expect("t1");
    tt.place(thought(2, 0), Placement::Slot(shared, 2))
        .expect("t2");
    let t1 = thought(1, 0);
    let plain = |s: Src<'_>| s.has_receipt() && s.hlc().is_none() && s.knowable() == 0;
    let mut used = Vec::new();
    // A dependent the thoughts never touch, and the row it reads.
    // Its object is ready in W0 (odd ordinal), so T1 can make it not ready.
    let dep_subject = pick(w0, &mut used, |s, _| {
        s.dep_obj() != NONE && s.dep_obj() % 2 == 1
    });
    let dep_obj = Src::Base(&w0[dep_subject as usize]).dep_obj();
    used.push(dep_obj);
    let c = Cases {
        enter: pick(w0, &mut used, |s, _| plain(s) && s.eff_ver() > 30),
        leave: pick(w0, &mut used, |s, _| plain(s) && s.eff_ver() <= 3),
        strip: pick(w0, &mut used, |s, _| plain(s) && s.eff_ver() <= 12),
        grant: pick(w0, &mut used, |s, _| !s.has_receipt() && s.knowable() == 0),
        tie: pick(w0, &mut used, |s, _| plain(s) && s.eff_ver() != 7),
        unknow: pick(w0, &mut used, |s, _| plain(s) && s.eff_ver() <= 10),
        dep_obj,
        dep_subject,
        moved: pick(w0, &mut used, |s, _| s.owner() == 41),
    };
    edit(tt, w0, t1, c.enter, |b| set_ver(b, 5));
    edit(tt, w0, t1, c.leave, |b| set_ver(b, 38));
    edit(tt, w0, t1, c.strip, |b| set_receipt(b, false));
    edit(tt, w0, t1, c.grant, |b| {
        set_receipt(b, true);
        set_ver(b, 4);
    });
    // Same key (7, 7) as a run of W0 rows on both sides of its ordinal.
    edit(tt, w0, t1, c.tie, |b| set_ver(b, 7));
    edit(tt, w0, t1, c.unknow, |b| set_knowable(b, 30));
    edit(tt, w0, t1, c.dep_obj, |b| set_dep_ready(b, 0));
    // Moves to owner 43 with a cast_seq other rows of 43 already hold.
    let seq = Src::Base(&w0[3]).cast_seq();
    assert_eq!(Src::Base(&w0[3]).owner(), 43);
    edit(tt, w0, t1, c.moved, |b| {
        set_owner(b, 43);
        set_cast_seq(b, seq);
    });
    // T2: ver/knowable only. Disagrees with T1 on `enter`, adds its own rows.
    let t2 = thought(2, 0);
    edit(tt, w0, t2, c.enter, |b| set_ver(b, 77));
    edit(tt, w0, t2, c.leave, |b| set_ver(b, 0));
    edit(tt, w0, t2, 50, |b| set_knowable(b, 40));
    edit(tt, w0, t2, 61, |b| set_ver(b, 7));
    c
}

/// The branch view of `head` as a function of the W0 ordinal.
fn view_fn<'t>(
    tt: &'t ThoughtTables<'_>,
    w0: &'t [NodeRow],
    head: Head,
) -> impl Fn(u32) -> Src<'t> {
    move |o: u32| match head {
        Head::Main => Src::Base(&w0[o as usize]),
        Head::Thought(t) => Src::View(tt.view(t, w0[o as usize].key).expect("placed")),
    }
}

fn lenses<'t>(view: &dyn Fn(u32) -> Src<'t>, subj: &'t [String], order: &[u32]) -> Vec<Lens<'t>> {
    order
        .iter()
        .map(|&o| Lens {
            src: view(o),
            subject: &subj[o as usize],
        })
        .collect()
}

fn queries() -> Vec<QueryReference> {
    let mut v = Vec::new();
    for r in [3u64, 12, 20, 35, u64::MAX] {
        for rung in [0u8, 5, 9] {
            v.push(QueryReference::at(r, rung));
        }
    }
    v
}

/// The D cache a serving layer keeps per branch. Keyed by the
/// generation-qualified handle; under `handle_generation` by slot index only.
#[derive(Default)]
struct DCache(HashMap<(u8, u32), AlphaMask>);

impl DCache {
    fn get(&mut self, tt: &ThoughtTables<'_>, head: Head) -> AlphaMask {
        let Head::Thought(t) = head else {
            return AlphaMask::empty(N as usize);
        };
        let gen_key = if disabled("handle_generation") {
            0
        } else {
            t.generation
        };
        self.0
            .entry((t.index, gen_key))
            .or_insert_with(|| tt.checkout(head).expect("placed").changed())
            .clone()
    }
}

#[derive(Default, Debug)]
struct Seen {
    queries: u32,
    entered: u32,
    left: u32,
    plain_union_wrong: u32,
    status_seen: [u32; 4],
    no_receipt_admitted: u32,
    no_receipt_excluded: u32,
    ties_across: u32,
    untouched_flipped: u32,
    chain_moves: u32,
}

/// Every head × query × deps mode: index answer == oracle answer.
fn check_all(
    tt: &ThoughtTables<'_>,
    w0: &[NodeRow],
    idx: &W0Index,
    subj: &[String],
    heads: &[Head],
    cache: &mut DCache,
    seen: &mut Seen,
) {
    let ident: Vec<u32> = (0..N).collect();
    for deps in [Deps::None, Deps::View] {
        for q in queries() {
            let base = answer_w0(w0, &q, deps);
            for &head in heads {
                let view = view_fn(tt, w0, head);
                let d = cache.get(tt, head);
                let got = answer_branch(w0, idx, &base, &view, &d, &q, deps);
                let lens = lenses(&view, subj, &ident);
                let want = oracle(&lens, &ident, &q, deps);
                let ctx = format!(
                    "{head:?} ref={} mode={:?} deps={deps:?}",
                    q.ref_version, q.mode
                );
                assert_eq!(got.member, want.member, "membership {ctx}");
                assert_eq!(got.status, want.status, "status {ctx}");
                assert_eq!(got.order, want.order, "order {ctx}");
                assert_eq!(got.chains, want.chains, "chains {ctx}");

                // Anti-vacuity bookkeeping.
                seen.queries += 1;
                seen.entered += want.member.and_not(&base.member).count();
                seen.left += base.member.and_not(&want.member).count();
                let dx = match deps {
                    Deps::None => d.clone(),
                    Deps::View => widen(idx, &d),
                };
                let hit = mask_of(N, ones(&dx).filter(|&o| admitted(&view, o, &q, deps)));
                if base.member.or(&hit) != want.member {
                    seen.plain_union_wrong += 1;
                }
                for k in 0..4 {
                    seen.status_seen[k] += want.status[k].count();
                }
                for o in 0..N {
                    if !view(o).has_receipt() {
                        if want.member.contains(o) {
                            seen.no_receipt_admitted += 1;
                        } else {
                            seen.no_receipt_excluded += 1;
                        }
                    }
                }
                for w in want.order.windows(2) {
                    let (x, y) = (w[0], w[1]);
                    if view(x).key() == view(y).key() && d.contains(x) != d.contains(y) {
                        seen.ties_across += 1;
                    }
                }
                if deps == Deps::View {
                    let narrow = base.member.and_not(&d).or(&mask_of(
                        N,
                        ones(&d).filter(|&o| admitted(&view, o, &q, deps)),
                    ));
                    if narrow != want.member {
                        seen.untouched_flipped += 1;
                    }
                }
                if want.chains != idx.chains {
                    seen.chain_moves += 1;
                }
            }
        }
    }
}

/// FAILS IF: for any of Main, T1, T2 (and T2 after discard and slot reuse),
/// any of 15 queries (refs 3/12/20/35/MAX × Strict/Aware/Retro) and either
/// data axis (none, a closure that reads another row), the shared-index
/// answer differs from `temporal.rs` over the whole branch view in
/// membership, any of the four status masks, output order, or the per-owner
/// chains; or any case below never occurs.
#[test]
fn one_w0_index_serves_resident_branches() {
    let w0 = w0();
    let subj = subjects();
    let alloc = AlphaAllocation::over(&w0);
    let mut tt = ThoughtTables::over(&alloc, 1);
    let cases = seed(&mut tt, &w0);
    let idx = build_index(&w0);
    let mut cache = DCache::default();
    let mut seen = Seen::default();

    let heads = [
        Head::Main,
        Head::Thought(thought(1, 0)),
        Head::Thought(thought(2, 0)),
    ];
    check_all(&tt, &w0, &idx, &subj, &heads, &mut cache, &mut seen);

    // The dependent is untouched by every thought, yet its readiness flips in
    // T1 because the row it reads changed.
    let d1 = tt.checkout(Head::Thought(thought(1, 0))).unwrap().changed();
    assert!(!d1.contains(cases.dep_subject) && d1.contains(cases.dep_obj));

    // Discard T2 and reuse its slot index under a new generation.
    tt.discard(thought(2, 0)).unwrap();
    assert!(
        tt.checkout(Head::Thought(thought(2, 0))).is_err(),
        "stale handle refused"
    );
    let shared = TableId(1);
    let t2b = thought(2, 1);
    tt.place(t2b, Placement::Slot(shared, 2)).unwrap();
    edit(&mut tt, &w0, t2b, 120, |b| set_ver(b, 99));
    edit(&mut tt, &w0, t2b, 121, |b| set_knowable(b, 39));
    let d2b = tt.checkout(Head::Thought(t2b)).unwrap().changed();
    assert_eq!(d2b.materialize_ordinals(), vec![120, 121]);
    let heads = [Head::Main, Head::Thought(thought(1, 0)), Head::Thought(t2b)];
    check_all(&tt, &w0, &idx, &subj, &heads, &mut cache, &mut seen);

    eprintln!("SEEN {seen:?}");
    eprintln!(
        "CASES enter={} leave={} strip={} grant={} tie={} unknow={} dep_obj={} dep_subject={} moved={}",
        cases.enter,
        cases.leave,
        cases.strip,
        cases.grant,
        cases.tie,
        cases.unknow,
        cases.dep_obj,
        cases.dep_subject,
        cases.moved
    );
    // Every case occurred at least once.
    assert_eq!(seen.queries, 2 * 15 * 3 * 2);
    assert!(seen.entered > 0 && seen.left > 0, "{seen:?}");
    assert!(
        seen.plain_union_wrong > 0,
        "the plain union must be wrong somewhere"
    );
    assert!(seen.status_seen.iter().all(|&c| c > 0), "all four statuses");
    assert!(seen.no_receipt_admitted > 0 && seen.no_receipt_excluded > 0);
    assert!(
        seen.ties_across > 0,
        "a tie between an overlay row and a W0 row"
    );
    assert!(
        seen.untouched_flipped > 0,
        "an untouched row changed membership"
    );
    assert!(seen.chain_moves > 0, "a row moved between owner chains");
}

// ─── Lance 14 arm: the W0 index is a real BTree; compaction, then rebind ────

mod lance_arm {
    use super::*;
    use futures::TryStreamExt;
    use lance::Dataset;
    use lance::dataset::optimize::{CompactionOptions, compact_files};
    use lance::dataset::{WriteMode, WriteParams};
    use lance::deps::arrow_array::{
        Array, RecordBatch, RecordBatchIterator, UInt32Array, UInt64Array,
    };
    use lance::deps::arrow_schema::{DataType, Field, Schema};
    use lance::index::DatasetIndexExt;
    use lance_index::IndexType;
    use lance_index::scalar::ScalarIndexParams;
    use std::sync::Arc;

    fn col<'b>(rb: &'b RecordBatch, name: &str) -> &'b dyn Array {
        rb.column_by_name(name)
            .unwrap_or_else(|| panic!("column {name}"))
            .as_ref()
    }

    struct Store(String);
    impl Drop for Store {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn store_path() -> String {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir()
            .join(format!(
                "w0-index-probe-{}-{nanos}.lance",
                std::process::id()
            ))
            .to_string_lossy()
            .into_owned()
    }

    fn schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new("ord", DataType::UInt32, false),
            // No receipt = null: the honest columnar form.
            Field::new("ver", DataType::UInt64, true),
            Field::new("knowable", DataType::UInt64, false),
        ]))
    }

    fn batch(w0: &[NodeRow], ords: std::ops::Range<u32>) -> RecordBatch {
        let src = |o: u32| Src::Base(&w0[o as usize]);
        RecordBatch::try_new(
            schema(),
            vec![
                Arc::new(UInt32Array::from_iter_values(ords.clone())),
                Arc::new(UInt64Array::from_iter(
                    ords.clone()
                        .map(|o| src(o).has_receipt().then(|| src(o).eff_ver())),
                )),
                Arc::new(UInt64Array::from_iter_values(
                    ords.map(|o| src(o).knowable()),
                )),
            ],
        )
        .expect("batch")
    }

    async fn write(path: &str, b: RecordBatch, create: bool) -> Dataset {
        let params = WriteParams {
            mode: if create {
                WriteMode::Create
            } else {
                WriteMode::Append
            },
            ..Default::default()
        };
        let r = RecordBatchIterator::new(vec![Ok(b)], schema());
        Dataset::write(r, path, Some(params)).await.expect("write")
    }

    /// Row address -> W0 ordinal, per fragment, read once per version.
    type Binding = BTreeMap<u32, Vec<u32>>;

    async fn bind(ds: &Dataset) -> Binding {
        let mut scan = ds.scan();
        scan.project(&["ord"]).unwrap().with_row_address();
        let bs: Vec<RecordBatch> = scan
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let mut b: Binding = BTreeMap::new();
        for rb in &bs {
            let ord = col(rb, "ord")
                .as_any()
                .downcast_ref::<UInt32Array>()
                .unwrap();
            let addr = col(rb, "_rowaddr")
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap();
            for i in 0..rb.num_rows() {
                let (frag, off) = ((addr.value(i) >> 32) as u32, addr.value(i) as u32);
                let v = b.entry(frag).or_default();
                if v.len() <= off as usize {
                    v.resize(off as usize + 1, NONE);
                }
                v[off as usize] = ord.value(i);
            }
        }
        b
    }

    /// Scan order of the dataset as W0 ordinals: the slice a reader that
    /// feeds Lance's scan into `temporal.rs` would hand it.
    async fn scan_order(ds: &Dataset) -> Vec<u32> {
        let mut scan = ds.scan();
        scan.project(&["ord"]).unwrap();
        let bs: Vec<RecordBatch> = scan
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        bs.iter()
            .flat_map(|rb| {
                col(rb, "ord")
                    .as_any()
                    .downcast_ref::<UInt32Array>()
                    .unwrap()
                    .values()
                    .to_vec()
            })
            .collect()
    }

    /// The SQL form of the row-local predicate. The no-receipt rule is
    /// spelled explicitly: `NULL <= R` is false in SQL, but `temporal.rs`
    /// reads a pending row as `u64::MAX`, which a `u64::MAX` horizon admits.
    fn predicate(q: &QueryReference) -> String {
        let r = q.ref_version;
        let strict_ver = if disabled("receipt_null") || r != u64::MAX {
            format!("ver <= {r}")
        } else {
            "(ver <= 18446744073709551615 OR ver IS NULL)".to_string()
        };
        match q.mode {
            lance_graph_planner::temporal::EpistemicMode::Strict => {
                format!("{strict_ver} AND knowable <= {r}")
            }
            _ => format!("knowable <= {r}"),
        }
    }

    /// `M_W0` from Lance: filtered row addresses, translated through the
    /// binding. A row address the binding does not know is refused.
    async fn lance_member(ds: &Dataset, binding: &Binding, q: &QueryReference) -> AlphaMask {
        let mut scan = ds.scan();
        scan.filter(&predicate(q))
            .unwrap()
            .project(&["ord"])
            .unwrap()
            .with_row_address();
        let bs: Vec<RecordBatch> = scan
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let mut ords = Vec::new();
        let mut misses = 0u32;
        for rb in &bs {
            let addr = col(rb, "_rowaddr")
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap();
            for i in 0..rb.num_rows() {
                let (frag, off) = ((addr.value(i) >> 32) as u32, addr.value(i) as u32);
                match binding.get(&frag).and_then(|v| v.get(off as usize)) {
                    Some(&o) if o != NONE => ords.push(o),
                    _ => misses += 1,
                }
            }
        }
        if !disabled("stale_binding") {
            assert_eq!(misses, 0, "row address outside the binding: rebind first");
        }
        mask_of(N, ords)
    }

    async fn uses_index(ds: &Dataset, q: &QueryReference) -> String {
        let mut scan = ds.scan();
        scan.filter(&predicate(q)).unwrap().with_row_address();
        scan.explain_plan(true).await.unwrap()
    }

    /// FAILS IF: the W0 membership Lance's BTree index answers, translated
    /// from row addresses through the binding, differs from the resident W0
    /// answer, before or after a prefix compaction (rebinding after it); the
    /// branch rule on top of the Lance answer differs from `temporal.rs`; the
    /// plan stops using the scalar index; or the measured scan-order facts
    /// change (identity before compaction, merged prefix after the suffix).
    #[test]
    fn lance_btree_serves_w0_across_compaction_with_rebinding() {
        let w0 = w0();
        let subj = subjects();
        let alloc = AlphaAllocation::over(&w0);
        let mut tt = ThoughtTables::over(&alloc, 1);
        seed(&mut tt, &w0);
        let heads = [
            Head::Main,
            Head::Thought(thought(1, 0)),
            Head::Thought(thought(2, 0)),
        ];
        let idx = build_index(&w0);
        let ident: Vec<u32> = (0..N).collect();

        let store = Store(store_path());
        let path = store.0.clone();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            write(&path, batch(&w0, 0..40), true).await;
            write(&path, batch(&w0, 40..80), false).await;
            let mut ds = write(&path, batch(&w0, 80..N), false).await;
            for col in ["ver", "knowable"] {
                ds.create_index_builder(&[col], IndexType::BTree, &ScalarIndexParams::default())
                    .name(format!("{col}_idx"))
                    .await
                    .expect("btree");
            }
            let plan = uses_index(&ds, &QueryReference::at(20, 0)).await;
            eprintln!("PLAN before compaction:\n{plan}");
            assert!(plan.contains("ScalarIndexQuery"), "index serves the filter");
            assert_eq!(scan_order(&ds).await, ident, "scan order = W0 order");

            let mut binding = bind(&ds).await;
            let mut compared = 0u32;
            let check = |ds: &Dataset, binding: &Binding, label: &'static str| {
                let ds = ds.clone();
                let binding = binding.clone();
                let tt = &tt;
                let w0 = &w0;
                let idx = &idx;
                let subj = &subj;
                let ident = &ident;
                async move {
                    let mut n = 0u32;
                    for q in queries() {
                        let m = lance_member(&ds, &binding, &q).await;
                        let resident = answer_w0(w0, &q, Deps::None);
                        assert_eq!(
                            m, resident.member,
                            "{label} W0 ref={} {:?}",
                            q.ref_version, q.mode
                        );
                        // The branch rule on top of Lance's W0 answer.
                        let base = W0Answer {
                            member: m,
                            status: resident.status,
                        };
                        for &head in &heads {
                            let view = view_fn(tt, w0, head);
                            let d = match head {
                                Head::Main => AlphaMask::empty(N as usize),
                                h => tt.checkout(h).unwrap().changed(),
                            };
                            let got = answer_branch(w0, idx, &base, &view, &d, &q, Deps::None);
                            let want = oracle(&lenses(&view, subj, ident), ident, &q, Deps::None);
                            assert_eq!(
                                got.member, want.member,
                                "{label} {head:?} ref={}",
                                q.ref_version
                            );
                            assert_eq!(
                                got.order, want.order,
                                "{label} {head:?} ref={}",
                                q.ref_version
                            );
                            n += 1;
                        }
                    }
                    n
                }
            };
            compared += check(&ds, &binding, "before").await;

            // Prefix compaction: fragments 0 and 1 are under target, 2 is not.
            let before: Vec<u64> = ds.fragments().iter().map(|f| f.id).collect();
            let m = compact_files(
                &mut ds,
                CompactionOptions {
                    target_rows_per_fragment: 100,
                    ..Default::default()
                },
                None,
            )
            .await
            .expect("compact");
            let after: Vec<u64> = ds.fragments().iter().map(|f| f.id).collect();
            eprintln!(
                "COMPACTION fragments {before:?} -> {after:?} (removed {}, added {})",
                m.fragments_removed, m.fragments_added
            );
            assert_eq!(before, vec![0, 1, 2]);
            assert_eq!(after, vec![2, 3], "merged prefix behind the suffix");
            let plan = uses_index(&ds, &QueryReference::at(20, 0)).await;
            assert!(
                plan.contains("ScalarIndexQuery"),
                "index still serves after remap"
            );

            // Scan order changed; temporal.rs ties follow the slice it is fed.
            let scanned = scan_order(&ds).await;
            let expect: Vec<u32> = (80..N).chain(0..80).collect();
            assert_eq!(scanned, expect, "scan order after prefix compaction");
            let mut tie_flips = 0u32;
            for q in queries() {
                let view = view_fn(&tt, &w0, Head::Main);
                let by_ord = oracle(&lenses(&view, &subj, &ident), &ident, &q, Deps::None);
                let by_scan = oracle(&lenses(&view, &subj, &scanned), &scanned, &q, Deps::None);
                assert_eq!(by_ord.member, by_scan.member, "membership is order-free");
                tie_flips += u32::from(by_ord.order != by_scan.order);
            }
            eprintln!("TIE ORDER differs between ordinal and scan input in {tie_flips}/15 queries");
            assert!(
                tie_flips > 0,
                "tie order depends on the oracle's input coordinate"
            );

            if !disabled("stale_binding") {
                binding = bind(&ds).await;
            }
            compared += check(&ds, &binding, "after").await;
            eprintln!("LANCE compared {compared} (query, head) answers");
            assert_eq!(compared, 2 * 15 * 3);
        });
        drop(store);
    }
}
