//! D-LNC-5f — EXO-511 / EXO-512 probe, two arms. Probe only: nothing in
//! production changes, the sealed store (`cycle_sink`) is not touched, and
//! each arm runs on its own fixture. `lance-graph-planner::temporal` is the
//! oracle for both arms.
//!
//! **Arm 1 — one index over W0, many resident branches.** A Lance dataset
//! holds W0's temporal columns with a BTree scalar index. For an exact
//! row-local predicate the branch result is
//! `M_branch = (M_W0 \ D_branch) ∪ matches(branch view, D_branch)`, with
//! `D_branch = checkout.changed()` (an `AlphaMask` over W0 ordinals). It is
//! checked against `deinterlace_indices` / `local_trajectories_indices` run
//! over the whole branch view: membership, order, per-owner chains, for
//! Strict / Aware / Retro, with and without a data-causal closure.
//!
//! Three coordinate spaces, translated explicitly and never intersected:
//! temporal returns `u32` positions into the slice it was given (translated
//! through that slice's pointer table); thought-git masks are W0 ordinals;
//! Lance returns row addresses (translated through a binding built by a
//! scan, rebuilt after compaction).
//!
//! **Arm 2 — G2L binding sealed at the write boundary.** A test-side writer
//! groups each cycle's rows into owner-local pages and stores each page's
//! global-to-local binding in the same append as the payload: one cycle, one
//! append, one version. The binding is keyed on logical identity
//! `(cycle, owner, stream_position)`; it holds no publication version and no
//! physical position.
//!
//! Owner-local order is NOT global write order. Arm 2 is evidence for the
//! open R7 decision on EXO-512, not a fix for EXO-511's global stored-order
//! requirement.
//!
//! Every Lance behaviour here is a lance 14.0.2 observation, not a contract.
//!
//! `PROBE_DISABLE=<guard>` sabotages exactly one input; the run must then go
//! red at that guard. The sabotage prints `DISABLE <guard> APPLIED` once.
#![cfg(feature = "land")]

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use futures::TryStreamExt;
use lance::Dataset;
use lance::dataset::optimize::{CompactionOptions, compact_files};
use lance::dataset::{WriteMode, WriteParams};
use lance::deps::arrow_array::{
    Array, RecordBatch, RecordBatchIterator, UInt8Array, UInt32Array, UInt64Array,
};
use lance::deps::arrow_schema::{DataType, Field, Schema};
use lance::index::DatasetIndexExt;
use lance_graph_contract::alpha::AlphaAllocation;
use lance_graph_contract::alpha::AlphaMask;
use lance_graph_contract::canonical_node::{EdgeBlock, NodeGuid, NodeRow, TailVariant};
use lance_graph_planner::temporal::{
    DeinterlaceRow, DepClosure, DepEdge, DependsClosure, EpistemicMode, LanceVersion,
    LocalCausalRow, NoDeps, QueryReference, classify, deinterlace_indices,
    local_trajectories_indices, local_trajectory_indices_of,
};
use lance_graph_thought_git::slots::Slot;
use lance_graph_thought_git::spaces::reads::Head;
use lance_graph_thought_git::spaces::{Placement, Refusal, SLOT, ThoughtTables};
use lance_index::IndexType;
use lance_index::scalar::ScalarIndexParams;

// ── shared ──────────────────────────────────────────────────────────────────

static APPLIED: AtomicBool = AtomicBool::new(false);

fn disabled(guard: &str) -> bool {
    let on = std::env::var("PROBE_DISABLE").as_deref() == Ok(guard);
    if on && !APPLIED.swap(true, Ordering::Relaxed) {
        eprintln!("DISABLE {guard} APPLIED");
    }
    on
}

/// Removes the dataset on drop, so a red assertion leaves nothing behind.
struct Store(String);

impl Drop for Store {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn store(tag: &str) -> Store {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    Store(
        std::env::temp_dir()
            .join(format!("exo511-{tag}-{}-{nanos}.lance", std::process::id()))
            .to_string_lossy()
            .into_owned(),
    )
}

fn rt() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
}

/// A mask over `len` ordinals with exactly `ords` set.
fn mask_from(len: usize, ords: impl IntoIterator<Item = u32>) -> AlphaMask {
    let mut w = vec![0u64; len.div_ceil(64)];
    for o in ords {
        assert!((o as usize) < len, "ordinal {o} outside {len}");
        w[(o / 64) as usize] |= 1u64 << (o % 64);
    }
    AlphaMask::from_words(w.into_boxed_slice(), u32::try_from(len).unwrap())
}

fn key(identity: u64) -> NodeGuid {
    NodeGuid::mint_for(
        TailVariant::V3,
        0x0C0C_0000,
        1,
        2,
        3,
        4,
        0x22,
        u32::try_from(identity + 1).unwrap(),
    )
}

/// Put `bytes` at row-byte offset `off` (>= 32, the value block).
fn put(value: &mut [u8; 480], off: usize, bytes: &[u8]) {
    value[off - 32..off - 32 + bytes.len()].copy_from_slice(bytes);
}

fn u64_col<'b>(b: &'b RecordBatch, name: &str) -> &'b UInt64Array {
    b.column_by_name(name)
        .unwrap_or_else(|| panic!("column {name}"))
        .as_any()
        .downcast_ref::<UInt64Array>()
        .expect("u64")
}

fn u32_col<'b>(b: &'b RecordBatch, name: &str) -> &'b UInt32Array {
    b.column_by_name(name)
        .unwrap_or_else(|| panic!("column {name}"))
        .as_any()
        .downcast_ref::<UInt32Array>()
        .expect("u32")
}

fn fragment_ids(ds: &Dataset) -> Vec<u64> {
    ds.get_fragments().iter().map(|f| f.id() as u64).collect()
}

/// Reads one head's rows in place: the base row for main, the borrowed
/// thought view (`ThoughtTables::view`) for a thought. Fields are read
/// through the row template; nothing is decoded into owned rows.
#[derive(Clone, Copy)]
struct Reader<'t, 'a> {
    tt: &'t ThoughtTables<'a>,
    base: &'t [NodeRow],
    head: Head,
}

impl Reader<'_, '_> {
    fn slot(&self, ord: u32, s: usize) -> [u8; SLOT] {
        assert!(s >= 2, "fields live in the value block");
        match self.head {
            Head::Main => {
                let v = &self.base[ord as usize].value;
                v[(s - 2) * SLOT..(s - 1) * SLOT].try_into().unwrap()
            }
            Head::Thought(t) => self
                .tt
                .view(t, self.base[ord as usize].key)
                .expect("placed head, allocated row")
                .slot(s)
                .unwrap(),
        }
    }

    fn u64_at(&self, ord: u32, off: usize) -> u64 {
        let b = self.slot(ord, off / SLOT);
        let i = off % SLOT;
        u64::from_le_bytes(b[i..i + 8].try_into().unwrap())
    }

    fn u32_at(&self, ord: u32, off: usize) -> u32 {
        let b = self.slot(ord, off / SLOT);
        let i = off % SLOT;
        u32::from_le_bytes(b[i..i + 4].try_into().unwrap())
    }

    fn u8_at(&self, ord: u32, off: usize) -> u8 {
        self.slot(ord, off / SLOT)[off % SLOT]
    }

    fn len(&self) -> usize {
        self.base.len()
    }
}

// ── arm 1 ───────────────────────────────────────────────────────────────────

mod arm1 {
    use super::*;

    pub const CYCLES: u64 = 6;
    pub const PER: u64 = 12;
    pub const N: u64 = CYCLES * PER;
    /// The reader's horizon.
    pub const R: LanceVersion = 24;
    pub const OWNERS: [u32; 3] = [40, 41, 42];
    pub const NONE: u64 = u64::MAX;
    /// Fragments of cycles `0..OLD` are the compacted prefix.
    pub const OLD: usize = 4;

    // Row-byte offsets of the fields (slots 2..=4).
    pub const VER: usize = 32;
    pub const KNOW: usize = 40;
    pub const SP: usize = 48;
    pub const OWN: usize = 56;
    pub const RCPT: usize = 60;
    pub const READY: usize = 61;
    pub const DEP: usize = 64;
    pub const PAY: usize = 72;

    // The fixture. `ver` is a column value here (the row's temporal version),
    // not this fixture dataset's own Lance version, so equal keys occur across
    // fragments: `ver(sp) == ver(sp + 23)`.
    pub fn ver(sp: u64) -> u64 {
        10 + (sp * 5) % 23
    }
    pub fn know(sp: u64) -> u64 {
        8 + (sp * 7) % 19
    }
    pub fn receipt(sp: u64) -> bool {
        sp % 11 != 4
    }
    pub fn dep(sp: u64) -> u64 {
        if sp.is_multiple_of(9) {
            (sp + 1) % N
        } else {
            NONE
        }
    }
    pub fn ready(sp: u64) -> bool {
        sp % 13 != 7
    }

    pub fn w0() -> Vec<NodeRow> {
        (0..N)
            .map(|sp| {
                let mut value = [0u8; 480];
                // A row with no receipt stores the sentinel 0 in `ver`; only
                // the receipt flag says it has no version.
                let v = if receipt(sp) { ver(sp) } else { 0 };
                put(&mut value, VER, &v.to_le_bytes());
                put(&mut value, KNOW, &know(sp).to_le_bytes());
                put(&mut value, SP, &sp.to_le_bytes());
                put(&mut value, OWN, &OWNERS[(sp % 3) as usize].to_le_bytes());
                put(&mut value, RCPT, &[u8::from(receipt(sp))]);
                put(&mut value, READY, &[u8::from(ready(sp))]);
                put(&mut value, DEP, &dep(sp).to_le_bytes());
                put(
                    &mut value,
                    PAY,
                    &sp.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_le_bytes(),
                );
                NodeRow {
                    key: key(sp),
                    edges: EdgeBlock::default(),
                    value,
                }
            })
            .collect()
    }

    fn schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new("sp", DataType::UInt64, false),
            Field::new("ver", DataType::UInt64, true),
            Field::new("knowable", DataType::UInt64, false),
            Field::new("owner", DataType::UInt32, false),
        ]))
    }

    /// W0's temporal columns, one append per cycle; a missing receipt is NULL.
    pub async fn write_index_fixture(path: &str, index: bool) -> Dataset {
        let mut ds = None;
        for c in 0..CYCLES {
            let sps: Vec<u64> = (c * PER..(c + 1) * PER).collect();
            let batch = RecordBatch::try_new(
                schema(),
                vec![
                    Arc::new(UInt64Array::from_iter_values(sps.iter().copied())),
                    Arc::new(UInt64Array::from_iter(
                        sps.iter().map(|&s| receipt(s).then(|| ver(s))),
                    )),
                    Arc::new(UInt64Array::from_iter_values(sps.iter().map(|&s| know(s)))),
                    Arc::new(UInt32Array::from_iter_values(
                        sps.iter().map(|&s| OWNERS[(s % 3) as usize]),
                    )),
                ],
            )
            .unwrap();
            let params = WriteParams {
                mode: if c == 0 {
                    WriteMode::Create
                } else {
                    WriteMode::Append
                },
                ..Default::default()
            };
            let reader = RecordBatchIterator::new(vec![Ok(batch)], schema());
            ds = Some(Dataset::write(reader, path, Some(params)).await.unwrap());
        }
        let mut ds = ds.unwrap();
        if index {
            for col in ["ver", "knowable"] {
                ds.create_index_builder(&[col], IndexType::BTree, &ScalarIndexParams::default())
                    .name(format!("{col}_idx"))
                    .await
                    .unwrap();
            }
        }
        ds
    }

    pub fn filter_for(q: &QueryReference) -> String {
        let r = q.ref_version;
        match q.mode {
            EpistemicMode::Strict => {
                format!("ver IS NOT NULL AND knowable <= {r} AND ver <= {r}")
            }
            EpistemicMode::Aware | EpistemicMode::Retro => {
                format!("ver IS NOT NULL AND knowable <= {r}")
            }
        }
    }

    /// The row addresses the indexed filter returns, in the order Lance
    /// returns them, plus the physical plan.
    pub async fn index_rowaddrs(ds: &Dataset, q: &QueryReference) -> (Vec<u64>, String) {
        let mut s = ds.scan();
        s.filter(&filter_for(q)).unwrap();
        s.project(&["sp"]).unwrap();
        s.with_row_address();
        let plan = s.explain_plan(true).await.unwrap();
        let bs: Vec<RecordBatch> = s
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let mut out = Vec::new();
        for b in &bs {
            let a = u64_col(b, "_rowaddr");
            out.extend((0..b.num_rows()).map(|i| a.value(i)));
        }
        (out, plan)
    }

    /// The binding Lance row address → W0 ordinal, built by one scan and
    /// keyed through the logical identity `sp` (`by_sp`).
    pub async fn bind(ds: &Dataset, by_sp: &HashMap<u64, u32>) -> HashMap<u64, u32> {
        let mut s = ds.scan();
        s.project(&["sp"]).unwrap();
        s.with_row_address();
        let bs: Vec<RecordBatch> = s
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let mut out = HashMap::new();
        for b in &bs {
            let (a, sp) = (u64_col(b, "_rowaddr"), u64_col(b, "sp"));
            for i in 0..b.num_rows() {
                out.insert(a.value(i), by_sp[&sp.value(i)]);
            }
        }
        out
    }

    /// Row addresses → W0 ordinals; `Err(unresolved)` when the binding is
    /// stale for any of them.
    pub fn translate(addrs: &[u64], binding: &HashMap<u64, u32>) -> Result<Vec<u32>, usize> {
        let out: Vec<u32> = addrs
            .iter()
            .filter_map(|a| binding.get(a).copied())
            .collect();
        if out.len() == addrs.len() {
            Ok(out)
        } else {
            Err(addrs.len() - out.len())
        }
    }

    /// One row through a head, as `temporal` sees it.
    #[derive(Clone, Copy)]
    pub struct Lens<'r, 't, 'a> {
        r: &'r Reader<'t, 'a>,
        ord: u32,
        subj: &'r str,
    }

    impl DeinterlaceRow for Lens<'_, '_, '_> {
        fn subject(&self) -> &str {
            self.subj
        }
        fn lance_version(&self) -> LanceVersion {
            self.r.u64_at(self.ord, VER)
        }
        fn knowable_from(&self) -> LanceVersion {
            self.r.u64_at(self.ord, KNOW)
        }
    }

    impl LocalCausalRow for Lens<'_, '_, '_> {
        fn owner(&self) -> u32 {
            self.r.u32_at(self.ord, OWN)
        }
        fn cast_seq(&self) -> u64 {
            self.r.u64_at(self.ord, SP)
        }
    }

    /// Subject names by logical identity, and identity → W0 ordinal.
    pub struct Names {
        pub subjects: Vec<String>,
        pub by_sp: HashMap<u64, u32>,
        /// W0 reverse dependency edges: dep ordinal → dependents.
        pub dependents: HashMap<u32, Vec<u32>>,
    }

    impl Names {
        pub fn over(base: &[NodeRow]) -> Self {
            let main = |o: u32| {
                u64::from_le_bytes(base[o as usize].value[SP - 32..SP - 24].try_into().unwrap())
            };
            let by_sp: HashMap<u64, u32> = (0..base.len() as u32).map(|o| (main(o), o)).collect();
            let mut dependents: HashMap<u32, Vec<u32>> = HashMap::new();
            for o in 0..base.len() as u32 {
                let d = u64::from_le_bytes(
                    base[o as usize].value[DEP - 32..DEP - 24]
                        .try_into()
                        .unwrap(),
                );
                if d != NONE {
                    dependents.entry(by_sp[&d]).or_default().push(o);
                }
            }
            Self {
                subjects: (0..N).map(|sp| format!("s{sp}")).collect(),
                by_sp,
                dependents,
            }
        }

        pub fn lens<'r, 't, 'a>(&'r self, r: &'r Reader<'t, 'a>, ord: u32) -> Lens<'r, 't, 'a> {
            Lens {
                r,
                ord,
                subj: &self.subjects[r.u64_at(ord, SP) as usize],
            }
        }
    }

    /// The data-causal closure read through one head: a subject is ready when
    /// its dependency's `ready` flag is set in that head's view.
    pub enum Deps<'r, 't, 'a> {
        Off,
        View(&'r Reader<'t, 'a>, &'r Names),
    }

    impl DependsClosure for Deps<'_, '_, '_> {
        fn closure_at(&self, subject: &str, v: &QueryReference) -> DepClosure {
            let Deps::View(r, names) = self else {
                return NoDeps.closure_at(subject, v);
            };
            let sp: u64 = subject[1..].parse().unwrap();
            let ord = names.by_sp[&sp];
            let d = r.u64_at(ord, DEP);
            if d == NONE {
                return DepClosure::ready();
            }
            DepClosure {
                edges: vec![DepEdge {
                    subject: subject.to_string(),
                    predicate: "depends_on".into(),
                    object: format!("s{d}"),
                }],
                satisfied: r.u8_at(names.by_sp[&d], READY) == 1,
            }
        }
    }

    pub fn has_receipt(r: &Reader<'_, '_>, ord: u32) -> bool {
        // Guard `a1_no_receipt`: read the sentinel `ver = 0` as a version.
        disabled("a1_no_receipt") || r.u8_at(ord, RCPT) == 1
    }

    /// The oracle: `deinterlace_indices` over every row of the head that has
    /// a receipt. Returns the mask and the order, both in W0 ordinals.
    pub fn oracle(
        r: &Reader<'_, '_>,
        names: &Names,
        q: &QueryReference,
        deps_on: bool,
    ) -> (AlphaMask, Vec<u32>) {
        let table: Vec<u32> = (0..r.len() as u32).filter(|&o| has_receipt(r, o)).collect();
        let lenses: Vec<Lens<'_, '_, '_>> = table.iter().map(|&o| names.lens(r, o)).collect();
        let deps = if deps_on {
            Deps::View(r, names)
        } else {
            Deps::Off
        };
        let pos = deinterlace_indices(&lenses, q, &deps);
        // temporal position → W0 ordinal, through the slice's pointer table.
        let ords: Vec<u32> = pos.iter().map(|&p| table[p as usize]).collect();
        (mask_from(r.len(), ords.iter().copied()), ords)
    }

    /// `matches(view, D)`: the predicate run over D only.
    pub fn matches_over(
        r: &Reader<'_, '_>,
        names: &Names,
        d: &AlphaMask,
        q: &QueryReference,
        deps_on: bool,
    ) -> AlphaMask {
        let table: Vec<u32> = d
            .materialize_ordinals()
            .into_iter()
            .filter(|&o| has_receipt(r, o))
            .collect();
        let lenses: Vec<Lens<'_, '_, '_>> = table.iter().map(|&o| names.lens(r, o)).collect();
        let deps = if deps_on {
            Deps::View(r, names)
        } else {
            Deps::Off
        };
        let pos = deinterlace_indices(&lenses, q, &deps);
        if disabled("a1_translate") {
            // Positions read as ordinals: the spaces intersected, not translated.
            mask_from(r.len(), pos)
        } else {
            mask_from(r.len(), pos.iter().map(|&p| table[p as usize]))
        }
    }

    /// D widened by the W0 reverse dependency edges. A row whose own `dep`
    /// changed in the view is in D already, so W0's edges suffice.
    pub fn widen(d: &AlphaMask, names: &Names) -> AlphaMask {
        let mut out = d.clone();
        let extra: Vec<u32> = d
            .materialize_ordinals()
            .iter()
            .flat_map(|o| names.dependents.get(o).into_iter().flatten().copied())
            .collect();
        out.or_assign(&mask_from(d.len() as usize, extra));
        out
    }

    pub fn rule(m_w0: &AlphaMask, d: &AlphaMask, matches: &AlphaMask) -> AlphaMask {
        if disabled("a1_rule") {
            m_w0.or(matches)
        } else {
            m_w0.and_not(d).or(matches)
        }
    }

    /// Output order from a mask: the temporal key `(hlc or ver, ver)` with
    /// ties broken by `tie` (a pointer table giving each ordinal's rank).
    pub fn order_by(r: &Reader<'_, '_>, m: &AlphaMask, tie: &dyn Fn(u32) -> usize) -> Vec<u32> {
        let mut o = m.materialize_ordinals();
        o.sort_by_key(|&x| (r.u64_at(x, VER), r.u64_at(x, VER), tie(x)));
        o
    }

    /// Per-owner chains of `ords`, each in stream_position order.
    pub fn chains(r: &Reader<'_, '_>, ords: &[u32]) -> BTreeMap<u32, Vec<u32>> {
        let mut out: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        for &o in ords {
            out.entry(r.u32_at(o, OWN)).or_default().push(o);
        }
        for v in out.values_mut() {
            v.sort_by_key(|&o| r.u64_at(o, SP));
        }
        out
    }

    /// `local_trajectories_indices` over the oracle's ordered slice.
    pub fn oracle_chains(
        r: &Reader<'_, '_>,
        names: &Names,
        ords: &[u32],
    ) -> BTreeMap<u32, Vec<u32>> {
        let lenses: Vec<Lens<'_, '_, '_>> = ords.iter().map(|&o| names.lens(r, o)).collect();
        local_trajectories_indices(&lenses)
            .into_iter()
            .map(|(owner, pos)| (owner, pos.iter().map(|&p| ords[p as usize]).collect()))
            .collect()
    }
}

fn thought(index: u8, generation: u32) -> Slot {
    Slot { index, generation }
}

/// The row of `base[ord]` as `head` reads it, with `f` applied to the bytes.
fn edit(
    tt: &mut ThoughtTables<'_>,
    base: &[NodeRow],
    t: Slot,
    ord: u32,
    f: impl FnOnce(&mut [u8; 512]),
) {
    let mut b = tt.read(t, base[ord as usize].key).unwrap();
    f(&mut b);
    tt.write(t, base[ord as usize].key, 1, &b).unwrap();
}

fn set_u64(b: &mut [u8; 512], off: usize, v: u64) {
    b[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

/// Result per (head, mode, deps) of one matrix run.
#[derive(Default)]
struct Tally {
    checks: usize,
    entered: usize,
    left: usize,
    tie_pairs: usize,
    union_wrong: usize,
}

/// FAILS IF: for any head in {main, A, B, C, A′} × {Strict, Aware, Retro} ×
/// {no closure, closure}, the rule's membership, order or per-owner chains
/// differ from `deinterlace_indices` / `local_trajectories_indices` over the
/// full branch view; the index does not answer the W0 filter; a row with no
/// receipt is admitted; a stale binding resolves after compaction; the
/// closure case does not need D widened; a reused slot reads the old
/// generation's D; Lance's own order becomes a valid tie-break.
#[test]
fn arm1_one_index_over_w0_many_resident_branches() {
    use arm1::*;
    let base = w0();
    let alloc = AlphaAllocation::over(&base);
    let names = Names::over(&base);
    let n = base.len();
    let modes = [
        QueryReference::at(R, 0),
        QueryReference::at(R, 5),
        QueryReference::at(R, 9),
    ];
    assert_eq!(
        modes.map(|q| q.mode),
        [
            EpistemicMode::Strict,
            EpistemicMode::Aware,
            EpistemicMode::Retro
        ]
    );

    let mut tt = ThoughtTables::over(&alloc, 1);
    let (a, b, c) = (thought(1, 0), thought(2, 0), thought(3, 0));
    for t in [a, b, c] {
        let tab = tt.open_table().unwrap();
        tt.place(t, Placement::Table(tab)).unwrap();
    }
    let (strict_w0, aware_w0) = {
        let main = Reader {
            tt: &tt,
            base: &base,
            head: Head::Main,
        };
        (
            oracle(&main, &names, &modes[0], false).0,
            oracle(&main, &names, &modes[1], false).0,
        )
    };
    // Picks, by predicate over W0, so the fixture states what each edit does.
    let pick = |f: &dyn Fn(u32) -> bool, not: &[u32]| -> u32 {
        (0..n as u32)
            .find(|&o| f(o) && !not.contains(&o))
            .expect("fixture has a row for every pick")
    };
    let rc = |o: u32| receipt(u64::from(o));
    // A: enters Strict (ver > R → ver 12), leaves every mode (knowable → 99),
    // payload only (stays), loses its receipt, gains a receipt.
    let a_enter = pick(&|o| rc(o) && know(o.into()) <= R && ver(o.into()) > R, &[]);
    let a_leave = pick(&|o| strict_w0.contains(o), &[a_enter]);
    let a_pay = pick(&|o| strict_w0.contains(o), &[a_enter, a_leave]);
    let a_lose = pick(&|o| aware_w0.contains(o), &[a_enter, a_leave, a_pay]);
    let a_gain = pick(&|o| !rc(o) && know(o.into()) <= R, &[]);
    edit(&mut tt, &base, a, a_enter, |r| set_u64(r, VER, 12));
    edit(&mut tt, &base, a, a_leave, |r| set_u64(r, KNOW, 99));
    edit(&mut tt, &base, a, a_pay, |r| set_u64(r, PAY, 7));
    edit(&mut tt, &base, a, a_lose, |r| r[RCPT] = 0);
    edit(&mut tt, &base, a, a_gain, |r| {
        r[RCPT] = 1;
        set_u64(r, VER, 11);
    });
    // B: equal keys across an old and a young cycle. A young row (cycle 5)
    // takes the `ver` of an old matching row (cycle 1); plus one row leaving.
    let b_old = pick(&|o| o / PER as u32 == 1 && strict_w0.contains(o), &[]);
    let b_young = pick(
        &|o| o / PER as u32 == 5 && rc(o) && know(o.into()) <= R,
        &[],
    );
    let tie_ver = ver(b_old.into());
    edit(&mut tt, &base, b, b_young, |r| set_u64(r, VER, tie_ver));
    let b_leave = pick(&|o| aware_w0.contains(o), &[b_old, b_young]);
    edit(&mut tt, &base, b, b_leave, |r| set_u64(r, KNOW, R + 1));
    // C: a dependency change. y is z's dependency; C clears y's ready flag.
    // z is untouched by C and admitted in W0 under Aware.
    let z = pick(
        &|o| dep(o.into()) != NONE && aware_w0.contains(o) && ready(dep(o.into())),
        &[],
    );
    let y = names.by_sp[&dep(z.into())];
    edit(&mut tt, &base, c, y, |r| r[READY] = 0);

    let rt = rt();
    let st = store("arm1");
    let mut ds = rt.block_on(write_index_fixture(&st.0, !disabled("a1_index")));
    let mut binding = rt.block_on(bind(&ds, &names.by_sp));
    let mut d_cache: HashMap<Slot, AlphaMask> = HashMap::new();
    let mut tally = Tally::default();
    let mut timing_ns: Vec<u128> = Vec::new();

    // One matrix run over the given heads with the current dataset + binding.
    let run = |tt: &ThoughtTables<'_>,
               ds: &Dataset,
               binding: &HashMap<u64, u32>,
               heads: &[Head],
               d_cache: &mut HashMap<Slot, AlphaMask>,
               tally: &mut Tally,
               timing_ns: &mut Vec<u128>,
               phase: &str| {
        let main = Reader {
            tt,
            base: &base,
            head: Head::Main,
        };
        for q in &modes {
            let (addrs, plan) = rt.block_on(index_rowaddrs(ds, q));
            assert!(
                plan.contains("ScalarIndexQuery"),
                "{phase}: the W0 filter is not answered by the scalar index:\n{plan}"
            );
            let idx = mask_from(n, translate(&addrs, binding).expect("binding resolves"));
            for deps_on in [false, true] {
                // M_W0 = index (time axis + receipt) ∧ the closure over W0.
                let m_w0 = if deps_on {
                    let ready_w0 = mask_from(
                        n,
                        (0..n as u32).filter(|&o| {
                            Deps::View(&main, &names)
                                .closure_at(&names.subjects[o as usize], q)
                                .satisfied
                        }),
                    );
                    idx.and(&ready_w0)
                } else {
                    idx.clone()
                };
                assert_eq!(
                    m_w0,
                    oracle(&main, &names, q, deps_on).0,
                    "{phase}: M_W0 from the index ≠ temporal over W0 ({:?}, deps {deps_on})",
                    q.mode
                );
                for &h in heads {
                    let r = Reader {
                        tt,
                        base: &base,
                        head: h,
                    };
                    let d = match h {
                        Head::Main => AlphaMask::empty(n),
                        Head::Thought(t) => {
                            let cached = if disabled("a1_cache_gen") {
                                // Keyed by W lane only: a reused slot finds
                                // the former generation's D.
                                d_cache
                                    .iter()
                                    .find(|(k, _)| k.index == t.index)
                                    .map(|(_, v)| v.clone())
                            } else {
                                d_cache.get(&t).cloned()
                            };
                            cached.unwrap_or_else(|| {
                                let d = tt.checkout(h).unwrap().changed();
                                d_cache.insert(t, d.clone());
                                d
                            })
                        }
                    };
                    let d_eff = if deps_on && !disabled("a1_dep_widen") {
                        widen(&d, &names)
                    } else {
                        d.clone()
                    };
                    let t0 = Instant::now();
                    let mm = matches_over(&r, &names, &d_eff, q, deps_on);
                    let m = rule(&m_w0, &d_eff, &mm);
                    timing_ns.push(t0.elapsed().as_nanos());
                    let (om, oorder) = oracle(&r, &names, q, deps_on);
                    assert_eq!(
                        m, om,
                        "{phase}: membership {h:?} {:?} deps {deps_on}",
                        q.mode
                    );
                    let got_order = order_by(&r, &m, &|o| o as usize);
                    assert_eq!(got_order, oorder, "{phase}: order {h:?} {:?}", q.mode);
                    assert_eq!(
                        chains(&r, &got_order),
                        oracle_chains(&r, &names, &oorder),
                        "{phase}: per-owner chains {h:?} {:?}",
                        q.mode
                    );
                    tally.checks += 1;
                    tally.entered += om.and_not(&m_w0).count() as usize;
                    tally.left += m_w0.and_not(&om).count() as usize;
                    tally.tie_pairs += oorder
                        .windows(2)
                        .filter(|w| r.u64_at(w[0], VER) == r.u64_at(w[1], VER))
                        .count();
                    tally.union_wrong += usize::from(m_w0.or(&mm) != om);
                }
            }
        }
    };

    let heads = [
        Head::Main,
        Head::Thought(a),
        Head::Thought(b),
        Head::Thought(c),
    ];
    run(
        &tt,
        &ds,
        &binding,
        &heads,
        &mut d_cache,
        &mut tally,
        &mut timing_ns,
        "pre-compaction",
    );

    // Evidence, outside the guards: the closure case is wrong with D alone.
    let main = Reader {
        tt: &tt,
        base: &base,
        head: Head::Main,
    };
    let d_a = tt.checkout(Head::Thought(a)).unwrap().changed();
    assert_eq!(d_a.count(), 5, "A changed exactly its five rows");
    let rc_ = Reader {
        tt: &tt,
        base: &base,
        head: Head::Thought(c),
    };
    let d_c = tt.checkout(Head::Thought(c)).unwrap().changed();
    assert!(!d_c.contains(z), "z is untouched by C");
    let q_aware = &modes[1];
    let (o_c, _) = oracle(&rc_, &names, q_aware, true);
    assert!(
        oracle(&main, &names, q_aware, true).0.contains(z) && !o_c.contains(z),
        "C's dependency change moves the untouched row z out"
    );
    let ready_w0 = mask_from(
        n,
        (0..n as u32).filter(|&o| {
            Deps::View(&main, &names)
                .closure_at(&names.subjects[o as usize], q_aware)
                .satisfied
        }),
    );
    let m_w0_aware = oracle(&main, &names, q_aware, false).0.and(&ready_w0);
    let narrow = m_w0_aware
        .and_not(&d_c)
        .or(&matches_over(&rc_, &names, &d_c, q_aware, true));
    let narrow_wrong = narrow != o_c;
    assert!(
        narrow_wrong,
        "the closure case needs D widened (D alone is right?)"
    );
    // No receipt: classified as the sentinel 0 it would be Contemporary.
    let nr = (0..n as u32).find(|&o| !rc(o) && o != a_gain).unwrap();
    assert_eq!(
        classify(0, know(nr.into()), &modes[0]),
        if know(nr.into()) <= R {
            lance_graph_planner::temporal::TemporalStatus::Contemporary
        } else {
            lance_graph_planner::temporal::TemporalStatus::Unknowable
        }
    );
    for q in &modes {
        for h in &heads {
            let r = Reader {
                tt: &tt,
                base: &base,
                head: *h,
            };
            let (m, _) = oracle(&r, &names, q, false);
            assert!(
                (0..n as u32).all(|o| has_receipt(&r, o) || !m.contains(o)),
                "a row with no receipt was admitted"
            );
        }
    }

    // Lance's own order as the tie-break, before compaction: the fixture's
    // row addresses follow W0 ordinal order, so it coincides.
    let lance_rank = |ds: &Dataset, binding: &HashMap<u64, u32>| -> HashMap<u32, usize> {
        let (addrs, _) = rt.block_on(index_rowaddrs(ds, &modes[0]));
        translate(&addrs, binding)
            .unwrap()
            .into_iter()
            .enumerate()
            .map(|(i, o)| (o, i))
            .collect()
    };
    let (strict_main_m, strict_main_order) = oracle(&main, &names, &modes[0], false);
    let rank = lance_rank(&ds, &binding);
    let lance_tie_pre = order_by(&main, &strict_main_m, &|o| rank[&o]);
    assert_eq!(
        lance_tie_pre, strict_main_order,
        "pre-compaction Lance order"
    );

    // Compaction of the prefix (cycles 0..OLD), young suffix excluded: the
    // G5 move. Then rebinding.
    let pre_ids = fragment_ids(&ds);
    let young: Vec<u32> = pre_ids[OLD..].iter().map(|&f| f as u32).collect();
    let m = rt
        .block_on(compact_files(
            &mut ds,
            CompactionOptions {
                excluded_fragment_ids: young.clone(),
                ..Default::default()
            },
            None,
        ))
        .unwrap();
    let post_ids = fragment_ids(&ds);
    assert!(m.fragments_removed > 0, "the prefix compacted");
    assert_eq!(
        post_ids[..young.len()],
        pre_ids[OLD..],
        "G5 move: the young suffix leads the manifest"
    );
    let stale = binding.clone();
    let (addrs, _) = rt.block_on(index_rowaddrs(&ds, &modes[1]));
    let unresolved = translate(&addrs, &stale).err().unwrap_or(0);
    assert!(unresolved > 0, "the pre-compaction binding still resolves");
    binding = if disabled("a1_rebind") {
        // Stale binding, unresolved addresses silently dropped.
        let mut b = stale.clone();
        for a in addrs.iter().filter(|a| !stale.contains_key(a)) {
            b.insert(*a, 0);
        }
        b
    } else {
        rt.block_on(bind(&ds, &names.by_sp))
    };

    // A discarded and reused thought slot: A (generation 0) goes, the same
    // W lane comes back as generation 1 on the same table and changes a row
    // outside A's former D.
    tt.discard(a).unwrap();
    assert_eq!(tt.checkout(Head::Thought(a)).err(), Some(Refusal::Unplaced));
    let a2 = thought(1, 1);
    tt.place(
        a2,
        Placement::Table(lance_graph_thought_git::spaces::TableId(0)),
    )
    .unwrap();
    assert!(tt.checkout(Head::Thought(a2)).unwrap().changed().is_empty());
    let g = pick(
        &|o| aware_w0.contains(o),
        &[a_enter, a_leave, a_pay, a_lose, a_gain],
    );
    edit(&mut tt, &base, a2, g, |r| set_u64(r, KNOW, 99));

    let heads2 = [
        Head::Main,
        Head::Thought(a2),
        Head::Thought(b),
        Head::Thought(c),
    ];
    run(
        &tt,
        &ds,
        &binding,
        &heads2,
        &mut d_cache,
        &mut tally,
        &mut timing_ns,
        "post-compaction, rebound",
    );

    // Lance's own order as the tie-break, after compaction: ties across an
    // old and a young cycle now come back young first.
    let main = Reader {
        tt: &tt,
        base: &base,
        head: Head::Main,
    };
    let rank = lance_rank(&ds, &binding);
    let lance_tie_post = order_by(&main, &strict_main_m, &|o| rank[&o]);
    assert_ne!(
        lance_tie_post, strict_main_order,
        "pin: Lance's return order still equals the deinterlace tie order after compaction"
    );
    let probe_tie = if disabled("a1_tie") {
        lance_tie_post.clone()
    } else {
        order_by(&main, &strict_main_m, &|o| o as usize)
    };
    assert_eq!(probe_tie, strict_main_order, "tie-break by W0 ordinal");

    let max_ns = timing_ns.iter().copied().max().unwrap();
    let mut sorted = timing_ns.clone();
    sorted.sort_unstable();
    let median = sorted[sorted.len() / 2];
    eprintln!(
        "ARM1 checks={} entered={} left={} tie_pairs={} plain_union_wrong={}/{} narrow_D_wrong={narrow_wrong} \
         stale_binding_unresolved={unresolved} fragments {pre_ids:?} -> {post_ids:?}",
        tally.checks, tally.entered, tally.left, tally.tie_pairs, tally.union_wrong, tally.checks
    );
    eprintln!(
        "ARM1 rule eval (matches over D + and_not/or), debug profile: median {} ns, max {} ns over {} runs",
        median,
        max_ns,
        timing_ns.len()
    );
    assert!(max_ns < 1_000_000, "STOP: rule eval reached a millisecond");
    // Anti-vacuity.
    assert_eq!(tally.checks, 2 * 3 * 2 * 4);
    assert!(tally.entered > 0 && tally.left > 0 && tally.tie_pairs > 0);
    assert!(tally.union_wrong > 0, "the plain union is never wrong here");
}

// ── arm 2 ───────────────────────────────────────────────────────────────────

mod arm2 {
    use super::*;

    pub const CYCLES: u64 = 6;
    pub const PER: u64 = 8;
    pub const PAGE_ROWS: usize = 2;
    pub const OWNERS: [u32; 3] = [40, 41, 42];
    /// Compacted prefix: cycles `0..OLD`.
    pub const OLD: usize = 4;
    /// The pruning horizon on `t`.
    pub const R: u64 = 33;
    pub const KIND_PAYLOAD: u8 = 0;
    pub const KIND_BINDING: u8 = 1;

    pub fn owner(sp: u64) -> u32 {
        OWNERS[(sp % 3) as usize]
    }
    /// The page-level temporal key, monotone within a cycle.
    pub fn t_of(sp: u64) -> u64 {
        (sp / PER) * 10 + sp % PER
    }
    pub fn payload(sp: u64) -> u64 {
        sp.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x5A5A
    }

    /// One owner-local page of a cycle: its rows' stream positions in local
    /// order.
    #[derive(Clone, Debug)]
    pub struct Page {
        pub cycle: u64,
        pub owner: u32,
        pub page: u32,
        pub sps: Vec<u64>,
    }

    impl Page {
        /// The seal: FNV-1a over the logical identities, in local order.
        pub fn seal(&self) -> u64 {
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            let mut eat = |x: u64| {
                for b in x.to_le_bytes() {
                    h ^= u64::from(b);
                    h = h.wrapping_mul(0x0000_0100_0000_01b3);
                }
            };
            eat(self.cycle);
            eat(u64::from(self.owner));
            eat(u64::from(self.page));
            for &s in &self.sps {
                eat(s);
            }
            h
        }
    }

    /// The writer's grouping: per owner, its rows of the cycle in
    /// stream_position order, cut into pages of `PAGE_ROWS`.
    pub fn pages_of(cycle: u64) -> Vec<Page> {
        let mut out = Vec::new();
        for &o in &OWNERS {
            let mut sps: Vec<u64> = (cycle * PER..(cycle + 1) * PER)
                .filter(|&s| owner(s) == o)
                .collect();
            if disabled("a2_owner_order") {
                sps.reverse();
            }
            for (k, chunk) in sps.chunks(PAGE_ROWS).enumerate() {
                out.push(Page {
                    cycle,
                    owner: o,
                    page: u32::try_from(k).unwrap(),
                    sps: chunk.to_vec(),
                });
            }
        }
        out
    }

    pub fn schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new("kind", DataType::UInt8, false),
            Field::new("cycle", DataType::UInt64, false),
            Field::new("owner", DataType::UInt32, false),
            Field::new("sp", DataType::UInt64, false),
            Field::new("page", DataType::UInt32, false),
            Field::new("local", DataType::UInt32, false),
            Field::new("t", DataType::UInt64, false),
            Field::new("payload", DataType::UInt64, false),
            Field::new("seal", DataType::UInt64, false),
            Field::new("tmin", DataType::UInt64, false),
            Field::new("tmax", DataType::UInt64, false),
            // Only for the `a2_logical_key` sabotage: the row's scan position
            // at seal time, i.e. a physical key.
            Field::new("phys", DataType::UInt64, false),
        ]))
    }

    /// One cycle = one append = one version: payload rows in global write
    /// (stream_position) order, then each page's binding rows.
    pub async fn seal_cycle(path: &str, cycle: u64, first_phys: u64) -> Dataset {
        let pages = pages_of(cycle);
        let mut cols: [Vec<u64>; 12] = Default::default();
        let mut push = |v: [u64; 12]| {
            for (c, x) in cols.iter_mut().zip(v) {
                c.push(x);
            }
        };
        let page_of: HashMap<u64, (&Page, u32)> = pages
            .iter()
            .flat_map(|p| {
                p.sps
                    .iter()
                    .enumerate()
                    .map(move |(l, &s)| (s, (p, l as u32)))
            })
            .collect();
        for (k, sp) in (cycle * PER..(cycle + 1) * PER).enumerate() {
            let (p, l) = page_of[&sp];
            push([
                u64::from(KIND_PAYLOAD),
                cycle,
                u64::from(p.owner),
                sp,
                u64::from(p.page),
                u64::from(l),
                t_of(sp),
                payload(sp),
                p.seal(),
                0,
                0,
                first_phys + k as u64,
            ]);
        }
        for p in &pages {
            let tmin = p.sps.iter().map(|&s| t_of(s)).min().unwrap();
            let tmax = p.sps.iter().map(|&s| t_of(s)).max().unwrap();
            for (l, &sp) in p.sps.iter().enumerate() {
                // The physical key the sabotage would bind on: the payload
                // row's scan position when sealed.
                let phys = first_phys + (sp - cycle * PER);
                push([
                    u64::from(KIND_BINDING),
                    cycle,
                    u64::from(p.owner),
                    sp,
                    u64::from(p.page),
                    l as u64,
                    0,
                    0,
                    p.seal(),
                    tmin,
                    tmax,
                    phys,
                ]);
            }
        }
        let u64a = |v: &Vec<u64>| Arc::new(UInt64Array::from_iter_values(v.iter().copied()));
        let u32a = |v: &Vec<u64>| {
            Arc::new(UInt32Array::from_iter_values(
                v.iter().map(|&x| u32::try_from(x).unwrap()),
            ))
        };
        let batch = RecordBatch::try_new(
            schema(),
            vec![
                Arc::new(UInt8Array::from_iter_values(
                    cols[0].iter().map(|&x| x as u8),
                )),
                u64a(&cols[1]),
                u32a(&cols[2]),
                u64a(&cols[3]),
                u32a(&cols[4]),
                u32a(&cols[5]),
                u64a(&cols[6]),
                u64a(&cols[7]),
                u64a(&cols[8]),
                u64a(&cols[9]),
                u64a(&cols[10]),
                u64a(&cols[11]),
            ],
        )
        .unwrap();
        let params = WriteParams {
            mode: if cycle == 0 {
                WriteMode::Create
            } else {
                WriteMode::Append
            },
            ..Default::default()
        };
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema());
        Dataset::write(reader, path, Some(params)).await.unwrap()
    }

    /// A scan held as Lance returned it, read in place through a pointer
    /// table `(batch, row)` — never decoded into owned rows.
    pub struct Scan {
        pub batches: Vec<RecordBatch>,
        /// Scan position → (batch, row).
        pub at: Vec<(u32, u32)>,
    }

    impl Scan {
        pub async fn of(ds: &Dataset) -> Self {
            let batches: Vec<RecordBatch> = ds
                .scan()
                .try_into_stream()
                .await
                .unwrap()
                .try_collect()
                .await
                .unwrap();
            let at = batches
                .iter()
                .enumerate()
                .flat_map(|(b, rb)| (0..rb.num_rows()).map(move |r| (b as u32, r as u32)))
                .collect();
            Self { batches, at }
        }

        pub fn u64(&self, pos: usize, col: &str) -> u64 {
            let (b, r) = self.at[pos];
            u64_col(&self.batches[b as usize], col).value(r as usize)
        }

        pub fn u32(&self, pos: usize, col: &str) -> u32 {
            let (b, r) = self.at[pos];
            u32_col(&self.batches[b as usize], col).value(r as usize)
        }

        pub fn kind(&self, pos: usize) -> u8 {
            let (b, r) = self.at[pos];
            self.batches[b as usize]
                .column_by_name("kind")
                .unwrap()
                .as_any()
                .downcast_ref::<UInt8Array>()
                .unwrap()
                .value(r as usize)
        }

        pub fn len(&self) -> usize {
            self.at.len()
        }

        /// The logical identity of the row at `pos`.
        pub fn logical(&self, pos: usize) -> (u64, u32, u64) {
            (
                self.u64(pos, "cycle"),
                self.u32(pos, "owner"),
                self.u64(pos, "sp"),
            )
        }
    }

    /// The G2L resolution over one scan: logical identity → payload scan
    /// position (the inversion's pointer table), and each seal's binding as
    /// scan positions of its binding rows in local order.
    pub struct G2l {
        pub payload_at: HashMap<(u64, u32, u64), usize>,
        pub payload_by_phys: HashMap<u64, usize>,
        pub bindings: HashMap<u64, Vec<usize>>,
    }

    impl G2l {
        pub fn over(s: &Scan) -> Self {
            let mut payload_at = HashMap::new();
            let mut payload_by_phys = HashMap::new();
            let mut bindings: HashMap<u64, Vec<(u32, usize)>> = HashMap::new();
            // The physical key: a payload row's position among the payload
            // rows of this scan. At seal time (write order) it equals `phys`.
            let mut k = 0u64;
            for pos in 0..s.len() {
                if s.kind(pos) == KIND_PAYLOAD {
                    payload_at.insert(s.logical(pos), pos);
                    payload_by_phys.insert(k, pos);
                    k += 1;
                } else {
                    bindings
                        .entry(s.u64(pos, "seal"))
                        .or_default()
                        .push((s.u32(pos, "local"), pos));
                }
            }
            let bindings = bindings
                .into_iter()
                .map(|(seal, mut v)| {
                    v.sort_unstable();
                    (seal, v.into_iter().map(|(_, p)| p).collect())
                })
                .collect();
            Self {
                payload_at,
                payload_by_phys,
                bindings,
            }
        }
    }

    /// A page-local mask carried with the seal of the binding it was made
    /// against.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct LocalMask {
        pub seal: u64,
        pub bits: u64,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Refused {
        /// The mask was made against another seal's binding.
        SealMismatch,
        /// This scan holds no binding for the presented seal.
        UnknownSeal,
    }

    /// (count, wrapping sum, xor) of payloads: the comparison fold.
    pub type Fold = (u32, u64, u64);

    pub fn fold_add(f: &mut Fold, x: u64) {
        f.0 += 1;
        f.1 = f.1.wrapping_add(x);
        f.2 ^= x;
    }

    /// Resolve `mask` against the binding sealed as `binding_seal`.
    pub fn resolve(s: &Scan, g: &G2l, mask: LocalMask, binding_seal: u64) -> Result<Fold, Refused> {
        if mask.seal != binding_seal && !disabled("a2_seal") {
            return Err(Refused::SealMismatch);
        }
        let rows = g.bindings.get(&binding_seal).ok_or(Refused::UnknownSeal)?;
        let mut f: Fold = (0, 0, 0);
        for (l, &bpos) in rows.iter().enumerate() {
            if mask.bits >> l & 1 == 0 {
                continue;
            }
            let ppos = if disabled("a2_logical_key") {
                // Bound on the physical position recorded at seal time.
                g.payload_by_phys[&s.u64(bpos, "phys")]
            } else {
                g.payload_at[&s.logical(bpos)]
            };
            fold_add(&mut f, s.u64(ppos, "payload"));
        }
        Ok(f)
    }

    /// The payload rows as `temporal` sees them for layer 1.
    pub struct Causal<'s> {
        pub s: &'s Scan,
        pub pos: usize,
    }

    impl LocalCausalRow for Causal<'_> {
        fn owner(&self) -> u32 {
            self.s.u32(self.pos, "owner")
        }
        fn cast_seq(&self) -> u64 {
            self.s.u64(self.pos, "sp")
        }
    }
}

/// FAILS IF: a binding stops resolving the same rows after a prefix
/// compaction, a reopen, or at a historical checkout; a mask is applied
/// against another seal's binding; owner-local page order differs from the
/// owner's stream_position order (`local_trajectory_indices_of`), or equals
/// global write order; a page summary decides a mixed page; a branch result
/// composed with offset-translated page masks is accepted when the W0
/// ordinals no longer follow the binding.
#[test]
fn arm2_g2l_binding_sealed_at_the_write_boundary() {
    use arm2::*;
    let rt = rt();
    let st = store("arm2");
    let mut versions = Vec::new();
    let mut ds = None;
    for c in 0..CYCLES {
        let d = rt.block_on(seal_cycle(&st.0, c, c * PER));
        versions.push(d.version().version);
        ds = Some(d);
    }
    let mut ds = ds.unwrap();
    // One cycle = one append = one version.
    assert_eq!(versions, (1..=CYCLES).collect::<Vec<_>>());
    let all_pages: Vec<Page> = (0..CYCLES).flat_map(pages_of).collect();

    // Masks per page: every local row, and local 0 only.
    let masks: Vec<(LocalMask, u64)> = all_pages
        .iter()
        .flat_map(|p| {
            let full = (1u64 << p.sps.len()) - 1;
            [
                (
                    LocalMask {
                        seal: p.seal(),
                        bits: full,
                    },
                    p.seal(),
                ),
                (
                    LocalMask {
                        seal: p.seal(),
                        bits: 1,
                    },
                    p.seal(),
                ),
            ]
        })
        .collect();
    let resolve_all = |s: &Scan, g: &G2l, only_cycles: u64| -> Vec<Result<Fold, Refused>> {
        masks
            .iter()
            .zip(all_pages.iter().flat_map(|p| [p, p]))
            .filter(|(_, p)| p.cycle < only_cycles)
            .map(|((m, seal), _)| resolve(s, g, *m, *seal))
            .collect()
    };
    let s0 = rt.block_on(Scan::of(&ds));
    let g0 = G2l::over(&s0);
    let before = resolve_all(&s0, &g0, CYCLES);
    assert!(before.iter().all(Result::is_ok));
    // The expected folds, from the writer's own pages (no Lance read).
    let expect: Vec<Fold> = all_pages
        .iter()
        .flat_map(|p| {
            let mut full = (0, 0, 0);
            for &s in &p.sps {
                fold_add(&mut full, payload(s));
            }
            let mut one = (0, 0, 0);
            fold_add(&mut one, payload(p.sps[0]));
            [full, one]
        })
        .collect();
    assert_eq!(
        before
            .iter()
            .map(|r| *r.as_ref().unwrap())
            .collect::<Vec<_>>(),
        expect
    );

    // Prefix compaction (the G5 move).
    let pre_ids = fragment_ids(&ds);
    let young: Vec<u32> = pre_ids[OLD..].iter().map(|&f| f as u32).collect();
    let m = rt
        .block_on(compact_files(
            &mut ds,
            CompactionOptions {
                excluded_fragment_ids: young,
                ..Default::default()
            },
            None,
        ))
        .unwrap();
    assert!(m.fragments_removed > 0);
    let post_ids = fragment_ids(&ds);
    assert_eq!(post_ids[..pre_ids.len() - OLD], pre_ids[OLD..], "G5 move");
    let s1 = rt.block_on(Scan::of(&ds));
    // The scan order moved: the first payload row now belongs to a young cycle.
    let first_payload = (0..s1.len()).find(|&p| s1.kind(p) == KIND_PAYLOAD).unwrap();
    assert!(
        s1.u64(first_payload, "cycle") >= OLD as u64,
        "scan order did not move"
    );
    let g1 = G2l::over(&s1);
    let after = resolve_all(&s1, &g1, CYCLES);
    assert_eq!(after, before, "binding after a prefix compaction");

    // Evidence, outside the guard: a physical key resolves other rows now.
    let phys_moved = all_pages
        .iter()
        .flat_map(|p| p.sps.iter())
        .filter(|&&sp| {
            let (b, _) = (sp, ());
            let pos = g1.payload_at[&(b / PER, owner(b), b)];
            g1.payload_by_phys.get(&sp).is_some_and(|&q| q != pos)
        })
        .count();
    assert!(phys_moved > 0, "physical positions survived compaction");

    // Reopen.
    let reopened = rt.block_on(Dataset::open(&st.0)).unwrap();
    let s2 = rt.block_on(Scan::of(&reopened));
    let g2 = G2l::over(&s2);
    assert_eq!(
        resolve_all(&s2, &g2, CYCLES),
        before,
        "binding after reopen"
    );

    // Historical checkout: the version after cycle 2 holds cycles 0..=2.
    let hist = rt.block_on(reopened.checkout_version(3)).unwrap();
    let s3 = rt.block_on(Scan::of(&hist));
    let g3 = G2l::over(&s3);
    let hist_res = resolve_all(&s3, &g3, 3);
    assert_eq!(
        hist_res,
        before[..hist_res.len()].to_vec(),
        "binding at a historical checkout"
    );
    // A later page's seal is absent there: refused, not silently empty.
    let late = all_pages.iter().find(|p| p.cycle == 4).unwrap();
    assert_eq!(
        resolve(
            &s3,
            &g3,
            LocalMask {
                seal: late.seal(),
                bits: 1
            },
            late.seal()
        ),
        Err(Refused::UnknownSeal)
    );

    // Seal check: can fire, can stay silent.
    let (p, q) = (&all_pages[0], &all_pages[1]);
    let mask_p = LocalMask {
        seal: p.seal(),
        bits: 1,
    };
    assert!(
        resolve(&s1, &g1, mask_p, p.seal()).is_ok(),
        "matching seal admitted"
    );
    assert_eq!(
        resolve(&s1, &g1, mask_p, q.seal()),
        Err(Refused::SealMismatch),
        "a mask against another seal's binding"
    );

    // Owner-local order = the owner's durable stream_position order, before
    // and after compaction; and it is not global write order.
    for (tag, s) in [("pre", &s0), ("post", &s1)] {
        let payload_pos: Vec<usize> = (0..s.len())
            .filter(|&p| s.kind(p) == KIND_PAYLOAD)
            .collect();
        let rows: Vec<Causal<'_>> = payload_pos.iter().map(|&p| Causal { s, pos: p }).collect();
        for &o in &OWNERS {
            let chain: Vec<u64> = local_trajectory_indices_of(&rows, o)
                .iter()
                .map(|&i| s.u64(payload_pos[i as usize], "sp"))
                .collect();
            let mut pages: Vec<&Page> = all_pages.iter().filter(|p| p.owner == o).collect();
            pages.sort_by_key(|p| (p.cycle, p.page));
            let paged: Vec<u64> = pages.iter().flat_map(|p| p.sps.iter().copied()).collect();
            assert_eq!(paged, chain, "{tag}: owner {o} page order");
        }
    }
    let cycle0: Vec<&Page> = all_pages.iter().filter(|p| p.cycle == 0).collect();
    let owner_local: Vec<u64> = cycle0.iter().flat_map(|p| p.sps.iter().copied()).collect();
    let global: Vec<u64> = (0..PER).collect();
    assert_ne!(
        owner_local, global,
        "owner-local order equals global write order"
    );
    eprintln!(
        "ARM2 cycle 0: owner-local page order {owner_local:?}, global write order {global:?}"
    );

    // Page-level pruning on t <= R.
    let oracle_fold = {
        let mut f: Fold = (0, 0, 0);
        for pos in (0..s1.len()).filter(|&p| s1.kind(p) == KIND_PAYLOAD) {
            if s1.u64(pos, "t") <= R {
                fold_add(&mut f, s1.u64(pos, "payload"));
            }
        }
        f
    };
    let (mut all_n, mut none_n, mut mixed_n) = (0, 0, 0);
    let mut pruned: Fold = (0, 0, 0);
    let mut page_masks: Vec<LocalMask> = Vec::new();
    for (&seal, rows) in &g1.bindings {
        let (tmin, tmax) = (s1.u64(rows[0], "tmin"), s1.u64(rows[0], "tmax"));
        let bits = if tmax <= R {
            all_n += 1;
            (1u64 << rows.len()) - 1
        } else if tmin > R {
            none_n += 1;
            0
        } else {
            mixed_n += 1;
            if disabled("a2_prune_mixed") {
                (1u64 << rows.len()) - 1
            } else {
                // Mixed: the full predicate, row by row.
                rows.iter().enumerate().fold(0u64, |acc, (l, &b)| {
                    let ppos = g1.payload_at[&s1.logical(b)];
                    acc | u64::from(s1.u64(ppos, "t") <= R) << l
                })
            }
        };
        let f = resolve(&s1, &g1, LocalMask { seal, bits }, seal).unwrap();
        pruned.0 += f.0;
        pruned.1 = pruned.1.wrapping_add(f.1);
        pruned.2 ^= f.2;
        page_masks.push(LocalMask { seal, bits });
    }
    assert!(
        all_n > 0 && none_n > 0 && mixed_n > 0,
        "{all_n}/{none_n}/{mixed_n}"
    );
    assert_eq!(pruned, oracle_fold, "pruning by page summary");

    // Branch composition. W0 over the payload rows in binding order
    // (ordinal = page base + local): bindings match. W0 over the payload rows
    // in post-compaction scan order: bindings differ, translate through G2L.
    let mut seals_sorted: Vec<&Page> = all_pages.iter().collect();
    seals_sorted.sort_by_key(|p| (p.cycle, p.owner, p.page));
    let w0_of = |sps: &[u64]| -> Vec<NodeRow> {
        sps.iter()
            .map(|&sp| {
                let mut value = [0u8; 480];
                put(&mut value, 32, &t_of(sp).to_le_bytes());
                put(&mut value, 40, &sp.to_le_bytes());
                NodeRow {
                    key: key(sp),
                    edges: EdgeBlock::default(),
                    value,
                }
            })
            .collect()
    };
    let binding_sps: Vec<u64> = seals_sorted
        .iter()
        .flat_map(|p| p.sps.iter().copied())
        .collect();
    let scan_sps: Vec<u64> = (0..s1.len())
        .filter(|&p| s1.kind(p) == KIND_PAYLOAD)
        .map(|p| s1.u64(p, "sp"))
        .collect();
    assert_ne!(binding_sps, scan_sps, "the two W0 layouts coincide");
    let page_base: HashMap<u64, u32> = {
        let mut acc = 0u32;
        seals_sorted
            .iter()
            .map(|p| {
                let b = acc;
                acc += p.sps.len() as u32;
                (p.seal(), b)
            })
            .collect()
    };
    let mut diffs_by_sp: Vec<Vec<u64>> = Vec::new();
    let mut offset_wrong = false;
    for (layout, sps) in [("binding", &binding_sps), ("scan", &scan_sps)] {
        let base = w0_of(sps);
        let alloc = AlphaAllocation::over(&base);
        let n = base.len();
        let by_sp: HashMap<u64, u32> = sps
            .iter()
            .enumerate()
            .map(|(i, &s)| (s, i as u32))
            .collect();
        // Page masks → W0 ordinals.
        let offset = mask_from(
            n,
            page_masks.iter().flat_map(|m| {
                let b = page_base[&m.seal];
                (0..64u32)
                    .filter(move |l| m.bits >> l & 1 == 1)
                    .map(move |l| b + l)
            }),
        );
        let g2l = mask_from(
            n,
            page_masks.iter().flat_map(|m| {
                let rows = &g1.bindings[&m.seal];
                rows.iter()
                    .enumerate()
                    .filter(move |(l, _)| m.bits >> l & 1 == 1)
                    .map(|(_, &b)| by_sp[&s1.u64(b, "sp")])
            }),
        );
        let bindings_match = layout == "binding";
        let m_w0 = if bindings_match || disabled("a2_g2l_translate") {
            offset.clone()
        } else {
            g2l.clone()
        };
        if bindings_match {
            assert_eq!(offset, g2l, "matching bindings: offset = G2L");
        } else {
            offset_wrong = offset != g2l;
        }
        // A branch: one row enters (t → 0), one leaves (t → 99).
        let mut tt = ThoughtTables::over(&alloc, 1);
        let th = thought(1, 0);
        let tab = tt.open_table().unwrap();
        tt.place(th, Placement::Table(tab)).unwrap();
        let enter = by_sp[&(4 * PER + 1)]; // t = 41 > R
        let leave = by_sp[&(PER + 2)]; // t = 12 <= R
        edit(&mut tt, &base, th, enter, |r| set_u64(r, 32, 0));
        edit(&mut tt, &base, th, leave, |r| set_u64(r, 32, 99));
        let head = Head::Thought(th);
        let d = tt.checkout(head).unwrap().changed();
        let r = Reader {
            tt: &tt,
            base: &base,
            head,
        };
        let matches = mask_from(
            n,
            d.materialize_ordinals()
                .into_iter()
                .filter(|&o| r.u64_at(o, 32) <= R),
        );
        let m_branch = m_w0.and_not(&d).or(&matches);
        let oracle = mask_from(n, (0..n as u32).filter(|&o| r.u64_at(o, 32) <= R));
        assert_eq!(m_branch, oracle, "{layout}: branch over page masks");
        assert!(m_branch.contains(enter) && !m_branch.contains(leave));
        // diff(Main, branch), carried to logical identity.
        let mut by: Vec<u64> = tt
            .diff(Head::Main, head)
            .unwrap()
            .materialize_ordinals()
            .iter()
            .map(|&o| r.u64_at(o, 40))
            .collect();
        by.sort_unstable();
        diffs_by_sp.push(by);
    }
    assert!(
        offset_wrong,
        "offset translation is right under differing bindings"
    );
    assert_eq!(
        diffs_by_sp[0], diffs_by_sp[1],
        "diff through G2L, both layouts"
    );

    eprintln!(
        "ARM2 versions {versions:?}; pages {}; masks {}; fragments {pre_ids:?} -> {post_ids:?}; \
         physical keys moved {phys_moved}; pruning all/none/mixed {all_n}/{none_n}/{mixed_n}; \
         pruned fold count {} = oracle {}",
        all_pages.len(),
        masks.len(),
        pruned.0,
        oracle_fold.0
    );
}
