//! EXO-512 evidence probe: owner-local pages with a sealed DR binding,
//! across compaction. PROBE ONLY, no production change. The oracle is
//! `lance_graph_planner::temporal`.
//!
//! The writer model is test-side. One cycle's casts are grouped by owner into
//! owner-local pages of `PAGE_LANES` lanes, and each page's DR global-to-local
//! binding is sealed in the SAME append as its payload: one cycle = one append
//! = one dataset version. A lane row carries only its logical coordinate
//! `(cycle, owner, stream_position)` and its values; it does NOT carry its page
//! or lane. Only the binding rows map `(binding_id, lane)` to a logical
//! coordinate, so every page-local read must go through the binding. The
//! binding does not store its publication version; that stays on the receipt
//! rule (`base_version + 1`, checked against the version the append returned).
//!
//! **Owner-local order is not global write order.** A cycle whose casts arrive
//! `A0, B0, A1` is stored as `A0, A1 | B0`. Arm 4 measures that and says so.
//!
//! Comparisons are folds over resolved rows or pointer tables (positions into
//! the scanned batches), never decoded tuples. Lance behaviour is a 14.0.2
//! observation, not a contract (lance #3465). No timings are taken.
//!
//! Disable runs: `PROBE_DISABLE=<guard>`; each sabotage prints
//! `DISABLE <guard> APPLIED`. Guards: `a1_rebind`, `a2_binding_check`,
//! `a3_through_binding`, `a4_owner_order`, `a5_mixed_as_settled`,
//! `a5_skip_deps_on_settled`, `a6_compaction_as_landing`,
//! `a6_landing_as_compaction`, `a6_horizon_remaps`.
//!
//! Run: `cargo test -p lance-graph-thought-git --test page_binding_compaction -- --nocapture --test-threads=1`
#![cfg(feature = "land")]

use std::collections::{BTreeMap, BTreeSet};

use futures::TryStreamExt;
use lance::Dataset;
use lance::dataset::optimize::{CompactionOptions, compact_files};
use lance::dataset::{WriteMode, WriteParams};
use lance::deps::arrow_array::{
    Array, RecordBatch, RecordBatchIterator, UInt8Array, UInt32Array, UInt64Array,
};
use lance::deps::arrow_schema::{DataType, Field, Schema, SchemaRef};
use lance_graph_contract::alpha::AlphaAllocation;
use lance_graph_contract::canonical_node::{EdgeBlock, NodeGuid, NodeRow, TailVariant};
use lance_graph_planner::persist_sink::CycleId;
use lance_graph_planner::temporal::{
    DeinterlaceRow, DepClosure, DependsClosure, EpistemicMode, LocalCausalRow, QueryReference,
    TemporalStatus, classify_ready, deinterlace_indices, local_trajectory_indices_of,
};
use lance_graph_thought_git::slots::Slot;
use lance_graph_thought_git::spaces::{Placement, SLOT, ThoughtTables, row_bytes};

fn disabled(guard: &str) -> bool {
    let on = std::env::var("PROBE_DISABLE").as_deref() == Ok(guard);
    if on {
        eprintln!("DISABLE {guard} APPLIED");
    }
    on
}

fn run<F: std::future::Future>(f: F) -> F::Output {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(f)
}

// ── fixture ─────────────────────────────────────────────────────────────────

const PAGE_LANES: usize = 4;
/// Small, so one cycle's append spans several fragments and a page can
/// straddle a fragment boundary (arm 3).
const MAX_ROWS_PER_FILE: usize = 7;
const KIND_LANE: u8 = 0;
const KIND_BINDING: u8 = 1;
const OWNERS: [u32; 3] = [11, 22, 33];

fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn key_hash(cycle: u64, owner: u32, sp: u64) -> u64 {
    mix(mix(mix(cycle) ^ u64::from(owner)) ^ sp)
}

/// The population identity: a content hash over the page's own coordinates
/// and its lanes' logical keys, in lane order. A different population, even
/// one with the same width and lane numbers, has a different id.
fn binding_id(cycle: u64, owner: u32, page_seq: u32, sps: &[u64]) -> u64 {
    let mut h = mix(cycle ^ 0xB1D) ^ mix(u64::from(owner) << 8 | u64::from(page_seq));
    for &sp in sps {
        h = mix(h ^ sp);
    }
    h | 1
}

/// One cast as it arrives at the writer, in global arrival (`tick`) order.
#[derive(Clone, Copy, Debug)]
struct Cast {
    owner: u32,
    sp: u64,
    tick: u64,
    kf: u64,
    value: u64,
}

/// A sealed page binding, as the writer sealed it or as it is read back.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Sealed {
    id: u64,
    cycle: u64,
    owner: u32,
    page_seq: u32,
    /// Lane → stream_position: the global-to-local pointer table.
    sps: Vec<u64>,
    kf_min: u64,
    kf_max: u64,
    /// The cycle's `base_version` (on every row, as in `cycle_sink`). The
    /// publication version is derived, `base + 1`, never stored.
    base: u64,
}

impl Sealed {
    fn row_version(&self) -> u64 {
        self.base + 1
    }
}

/// Order-insensitive fold over rows; compared, never decoded.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Fold {
    n: u64,
    sum_value: u64,
    sum_sp: u64,
    sum_tick: u64,
    keys: u64,
}

impl Fold {
    fn add(&mut self, cycle: u64, owner: u32, sp: u64, tick: u64, value: u64) {
        self.n += 1;
        self.sum_value = self.sum_value.wrapping_add(value);
        self.sum_sp = self.sum_sp.wrapping_add(sp);
        self.sum_tick = self.sum_tick.wrapping_add(tick);
        self.keys ^= key_hash(cycle, owner, sp);
    }
}

/// The deterministic cast stream. Cycle `c` gets `9 + c % 4` casts, owners
/// rotating per cast (so one cycle interleaves owners), stream positions
/// monotonic per owner across cycles. `knowable_from` is shaped so arm 5 has
/// settled, skipped and mixed pages: even cycles 0, cycles `≡ 3 (mod 4)` all
/// past the cycle's version, the rest varied per lane.
fn casts_for(
    cycle: u64,
    expected_pub: u64,
    next_sp: &mut BTreeMap<u32, u64>,
    tick: &mut u64,
) -> Vec<Cast> {
    let n = 9 + cycle % 4;
    (0..n)
        .map(|k| {
            let owner = OWNERS[((k + cycle) % 3) as usize];
            let sp = next_sp.entry(owner).or_insert(0);
            let c = Cast {
                owner,
                sp: *sp,
                tick: *tick,
                kf: if cycle.is_multiple_of(2) {
                    0
                } else if cycle % 4 == 3 {
                    expected_pub + 5
                } else {
                    [0, expected_pub, expected_pub + 2, expected_pub + 5][(*sp % 4) as usize]
                },
                value: mix(*tick ^ 0xFEED),
            };
            *sp += 1;
            *tick += 1;
            c
        })
        .collect()
}

fn schema() -> SchemaRef {
    let u64f = |n: &str| Field::new(n, DataType::UInt64, false);
    std::sync::Arc::new(Schema::new(vec![
        Field::new("kind", DataType::UInt8, false),
        u64f("cycle"),
        Field::new("owner", DataType::UInt32, false),
        u64f("stream_position"),
        u64f("cast_tick"),
        u64f("knowable_from"),
        u64f("value"),
        u64f("base_version"),
        u64f("binding_id"),
        Field::new("page_seq", DataType::UInt32, false),
        Field::new("lane", DataType::UInt32, false),
        u64f("kf_min"),
        u64f("kf_max"),
    ]))
}

// ── the test-side writer ────────────────────────────────────────────────────

struct PageWriter {
    path: String,
    ds: Option<Dataset>,
    /// Sabotage for arm 4: lay this owner's lanes in descending order.
    reverse_owner: Option<u32>,
}

/// What one sealed cycle left behind, as the writer knows it.
struct SealReceipt {
    version: u64,
    pages: Vec<Sealed>,
    /// Writer-side truth per binding, folded from the casts themselves.
    expect: BTreeMap<u64, Fold>,
}

impl PageWriter {
    fn head(&self) -> u64 {
        self.ds.as_ref().map_or(0, |d| d.version().version)
    }

    async fn seal(&mut self, cycle: u64, casts: &[Cast]) -> SealReceipt {
        let base = self.head();
        let mut by_owner: BTreeMap<u32, Vec<Cast>> = BTreeMap::new();
        for c in casts {
            by_owner.entry(c.owner).or_default().push(*c);
        }
        let mut cols: [Vec<u64>; 13] = Default::default();
        let mut pages = Vec::new();
        let mut expect = BTreeMap::new();
        for (&owner, lanes) in &mut by_owner {
            lanes.sort_by_key(|c| c.sp);
            if self.reverse_owner == Some(owner) {
                lanes.reverse();
            }
            for (page_seq, page) in lanes.chunks(PAGE_LANES).enumerate() {
                let page_seq = page_seq as u32;
                let sps: Vec<u64> = page.iter().map(|c| c.sp).collect();
                let s = Sealed {
                    id: binding_id(cycle, owner, page_seq, &sps),
                    cycle,
                    owner,
                    page_seq,
                    sps,
                    kf_min: page.iter().map(|c| c.kf).min().unwrap(),
                    kf_max: page.iter().map(|c| c.kf).max().unwrap(),
                    base,
                };
                let mut f = Fold::default();
                for c in page {
                    f.add(cycle, owner, c.sp, c.tick, c.value);
                    let row = [
                        u64::from(KIND_LANE),
                        cycle,
                        u64::from(owner),
                        c.sp,
                        c.tick,
                        c.kf,
                        c.value,
                        base,
                        0,
                        0,
                        0,
                        0,
                        0,
                    ];
                    for (col, v) in cols.iter_mut().zip(row) {
                        col.push(v);
                    }
                }
                for (lane, &sp) in s.sps.iter().enumerate() {
                    let row = [
                        u64::from(KIND_BINDING),
                        cycle,
                        u64::from(owner),
                        sp,
                        0,
                        0,
                        0,
                        base,
                        s.id,
                        u64::from(page_seq),
                        lane as u64,
                        s.kf_min,
                        s.kf_max,
                    ];
                    for (col, v) in cols.iter_mut().zip(row) {
                        col.push(v);
                    }
                }
                expect.insert(s.id, f);
                pages.push(s);
            }
        }
        let u8a = |v: &Vec<u64>| {
            std::sync::Arc::new(UInt8Array::from_iter_values(v.iter().map(|&x| x as u8))) as _
        };
        let u32a = |v: &Vec<u64>| {
            std::sync::Arc::new(UInt32Array::from_iter_values(v.iter().map(|&x| x as u32))) as _
        };
        let u64a = |v: &Vec<u64>| std::sync::Arc::new(UInt64Array::from(v.clone())) as _;
        let arrays: Vec<std::sync::Arc<dyn Array>> = vec![
            u8a(&cols[0]),
            u64a(&cols[1]),
            u32a(&cols[2]),
            u64a(&cols[3]),
            u64a(&cols[4]),
            u64a(&cols[5]),
            u64a(&cols[6]),
            u64a(&cols[7]),
            u64a(&cols[8]),
            u32a(&cols[9]),
            u32a(&cols[10]),
            u64a(&cols[11]),
            u64a(&cols[12]),
        ];
        let batch = RecordBatch::try_new(schema(), arrays).expect("batch");
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema());
        let mut params = WriteParams {
            max_rows_per_file: MAX_ROWS_PER_FILE,
            max_rows_per_group: MAX_ROWS_PER_FILE,
            ..Default::default()
        };
        match self.ds.as_mut() {
            None => {
                params.mode = WriteMode::Create;
                self.ds = Some(
                    Dataset::write(reader, self.path.as_str(), Some(params))
                        .await
                        .expect("create"),
                );
            }
            Some(ds) => {
                params.mode = WriteMode::Append;
                ds.append(reader, Some(params)).await.expect("append");
            }
        }
        let version = self.head();
        // The receipt rule: sole writer, no foreign commit, so the append
        // published at base + 1.
        assert_eq!(
            version,
            base + 1,
            "receipt: cycle {cycle} published at v{version}, base v{base}"
        );
        SealReceipt {
            version,
            pages,
            expect,
        }
    }
}

/// Seal `cycles` and return every page sealed, the writer-side folds, and
/// `cycle → version`.
struct Store {
    _dir: tempfile_dir::Dir,
    w: PageWriter,
    sealed: BTreeMap<u64, Sealed>,
    expect: BTreeMap<u64, Fold>,
    version_of: BTreeMap<u64, u64>,
    next_sp: BTreeMap<u32, u64>,
    tick: u64,
}

/// A tiny tempdir that removes itself, so a failing assertion leaves nothing.
mod tempfile_dir {
    pub struct Dir(pub std::path::PathBuf);
    impl Dir {
        pub fn new(tag: &str) -> Self {
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let p =
                std::env::temp_dir().join(format!("exo512-{tag}-{}-{nanos}", std::process::id()));
            std::fs::create_dir_all(&p).unwrap();
            Self(p)
        }
    }
    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
}

impl Store {
    fn new(tag: &str, reverse_owner: Option<u32>) -> Self {
        let dir = tempfile_dir::Dir::new(tag);
        let path = dir.0.join("pages.lance").to_string_lossy().into_owned();
        Self {
            _dir: dir,
            w: PageWriter {
                path,
                ds: None,
                reverse_owner,
            },
            sealed: BTreeMap::new(),
            expect: BTreeMap::new(),
            version_of: BTreeMap::new(),
            next_sp: BTreeMap::new(),
            tick: 0,
        }
    }

    async fn seal_cycles(&mut self, cycles: std::ops::Range<u64>) {
        for c in cycles {
            let casts = casts_for(c, self.w.head() + 1, &mut self.next_sp, &mut self.tick);
            let r = self.w.seal(c, &casts).await;
            self.version_of.insert(c, r.version);
            self.expect.extend(r.expect);
            for p in r.pages {
                self.sealed.insert(p.id, p);
            }
        }
    }

    fn ds(&self) -> &Dataset {
        self.w.ds.as_ref().expect("store exists")
    }
}

// ── the resident view: scanned batches + pointer tables into them ───────────

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct At {
    b: u32,
    i: u32,
}

struct View {
    batches: Vec<RecordBatch>,
}

fn col<'a, T: 'static>(rb: &'a RecordBatch, n: &str) -> &'a T {
    rb.column_by_name(n)
        .and_then(|c| c.as_any().downcast_ref::<T>())
        .unwrap_or_else(|| panic!("column {n}"))
}

type Key = (u64, u32, u64);

impl View {
    async fn load(ds: &Dataset) -> Self {
        let mut sc = ds.scan();
        sc.with_row_address();
        let batches: Vec<RecordBatch> = sc
            .try_into_stream()
            .await
            .expect("scan")
            .try_collect()
            .await
            .expect("collect");
        Self { batches }
    }

    fn u64(&self, a: At, n: &str) -> u64 {
        col::<UInt64Array>(&self.batches[a.b as usize], n).value(a.i as usize)
    }
    fn u32(&self, a: At, n: &str) -> u32 {
        col::<UInt32Array>(&self.batches[a.b as usize], n).value(a.i as usize)
    }
    fn kind(&self, a: At) -> u8 {
        col::<UInt8Array>(&self.batches[a.b as usize], "kind").value(a.i as usize)
    }
    fn key(&self, a: At) -> Key {
        (
            self.u64(a, "cycle"),
            self.u32(a, "owner"),
            self.u64(a, "stream_position"),
        )
    }
    fn addr(&self, a: At) -> u64 {
        self.u64(a, "_rowaddr")
    }
    fn fragment(&self, a: At) -> u64 {
        self.addr(a) >> 32
    }

    /// Every position, in stored scan order.
    fn positions(&self) -> Vec<At> {
        self.batches
            .iter()
            .enumerate()
            .flat_map(|(b, rb)| {
                (0..rb.num_rows()).map(move |i| At {
                    b: b as u32,
                    i: i as u32,
                })
            })
            .collect()
    }

    fn lane_rows(&self) -> Vec<At> {
        self.positions()
            .into_iter()
            .filter(|&a| self.kind(a) == KIND_LANE)
            .collect()
    }

    /// Logical key → position of the lane row (the rebinding step).
    fn lanes(&self) -> BTreeMap<Key, At> {
        self.lane_rows()
            .into_iter()
            .map(|a| (self.key(a), a))
            .collect()
    }

    /// The bindings sealed in this view, read back from the binding rows. A
    /// binding whose id does not recompute from its own content panics: the
    /// seal is corrupt.
    fn bindings(&self) -> BTreeMap<u64, Sealed> {
        let mut out: BTreeMap<u64, Sealed> = BTreeMap::new();
        for a in self.positions() {
            if self.kind(a) != KIND_BINDING {
                continue;
            }
            let id = self.u64(a, "binding_id");
            let lane = self.u32(a, "lane") as usize;
            let s = out.entry(id).or_insert_with(|| Sealed {
                id,
                cycle: self.u64(a, "cycle"),
                owner: self.u32(a, "owner"),
                page_seq: self.u32(a, "page_seq"),
                sps: Vec::new(),
                kf_min: self.u64(a, "kf_min"),
                kf_max: self.u64(a, "kf_max"),
                base: self.u64(a, "base_version"),
            });
            if s.sps.len() <= lane {
                s.sps.resize(lane + 1, u64::MAX);
            }
            s.sps[lane] = self.u64(a, "stream_position");
        }
        for s in out.values() {
            assert_eq!(
                binding_id(s.cycle, s.owner, s.page_seq, &s.sps),
                s.id,
                "binding {} does not recompute from its own content",
                s.id
            );
        }
        out
    }

    fn fold_at(&self, f: &mut Fold, a: At) {
        let (c, o, sp) = self.key(a);
        f.add(c, o, sp, self.u64(a, "cast_tick"), self.u64(a, "value"));
    }
}

/// Resolve lane `lane` of binding `s` to a position, through the binding.
fn resolve(s: &Sealed, lane: usize, lanes: &BTreeMap<Key, At>) -> Option<At> {
    lanes.get(&(s.cycle, s.owner, *s.sps.get(lane)?)).copied()
}

fn fold_binding(s: &Sealed, v: &View, lanes: &BTreeMap<Key, At>) -> Fold {
    let mut f = Fold::default();
    for lane in 0..s.sps.len() {
        if let Some(a) = resolve(s, lane, lanes) {
            v.fold_at(&mut f, a);
        }
    }
    f
}

// ── maintenance: a prefix compaction, classified ────────────────────────────

async fn op_name(ds: &Dataset) -> String {
    ds.read_transaction()
        .await
        .ok()
        .flatten()
        .map(|t| {
            format!("{:?}", t.operation)
                .split(|c: char| !c.is_alphanumeric())
                .next()
                .unwrap_or("")
                .to_string()
        })
        .unwrap_or_else(|| "<none>".into())
}

/// Compact the fragments of `checkout(v_cut)` (a manifest prefix), excluding
/// every younger fragment. Returns the ops of the new versions.
async fn compact_prefix(ds: &mut Dataset, v_cut: u64) -> Vec<(u64, String)> {
    let old: Vec<u64> = ds
        .checkout_version(v_cut)
        .await
        .expect("checkout v_cut")
        .fragments()
        .iter()
        .map(|f| f.id)
        .collect();
    let current: Vec<u64> = ds.fragments().iter().map(|f| f.id).collect();
    assert_eq!(
        current[..old.len()],
        old[..],
        "v_cut's fragments are a manifest prefix"
    );
    let excluded = current[old.len()..].iter().map(|&f| f as u32).collect();
    let pre = ds.version().version;
    compact_files(
        ds,
        CompactionOptions {
            excluded_fragment_ids: excluded,
            ..Default::default()
        },
        None,
    )
    .await
    .expect("compact");
    let mut ops = Vec::new();
    for v in pre + 1..=ds.version().version {
        ops.push((v, op_name(&ds.checkout_version(v).await.expect("co")).await));
    }
    ops
}

/// Pages per fragment: how many distinct bindings have a lane row in each
/// fragment (resolved through the binding).
fn pages_per_fragment(
    v: &View,
    bindings: &BTreeMap<u64, Sealed>,
    lanes: &BTreeMap<Key, At>,
) -> BTreeMap<u64, BTreeSet<u64>> {
    let mut out: BTreeMap<u64, BTreeSet<u64>> = BTreeMap::new();
    for s in bindings.values() {
        for lane in 0..s.sps.len() {
            if let Some(a) = resolve(s, lane, lanes) {
                out.entry(v.fragment(a)).or_default().insert(s.id);
            }
        }
    }
    out
}

/// Bindings whose lanes sit in more than one fragment.
fn straddling(v: &View, bindings: &BTreeMap<u64, Sealed>, lanes: &BTreeMap<Key, At>) -> usize {
    bindings
        .values()
        .filter(|s| {
            let frags: BTreeSet<u64> = (0..s.sps.len())
                .filter_map(|l| resolve(s, l, lanes))
                .map(|a| v.fragment(a))
                .collect();
            frags.len() > 1
        })
        .count()
}

// ── arm 1 + arm 3 ───────────────────────────────────────────────────────────

/// FAILS IF: after a prefix compaction that merges several pages into one
/// fragment, on the held handle, after a reopen, or at a historical checkout,
/// any sealed page-local lane resolves to a different logical row than the
/// writer sealed (fold per binding against the writer's own fold); the sealed
/// bindings do not read back identical; the compaction moved no row address
/// (vacuous); or no fragment holds several pages. Disable `a1_rebind`
/// translates through the PRE-compaction addresses instead of rebinding.
#[test]
fn arm1_sealed_lanes_resolve_to_the_same_logical_row_across_compaction() {
    run(async {
        let mut st = Store::new("a1", None);
        st.seal_cycles(0..12).await;
        let v_cut = st.version_of[&7];

        let pre = View::load(st.ds()).await;
        let pre_lanes = pre.lanes();
        assert_eq!(pre.bindings(), st.sealed, "bindings read back as sealed");
        for s in st.sealed.values() {
            assert_eq!(
                fold_binding(s, &pre, &pre_lanes),
                st.expect[&s.id],
                "pre: binding {}",
                s.id
            );
        }
        let pre_addr: BTreeMap<Key, u64> =
            pre_lanes.iter().map(|(k, &a)| (*k, pre.addr(a))).collect();
        let pre_frags = st.ds().fragments().len();

        let ops = compact_prefix(st.w.ds.as_mut().unwrap(), v_cut).await;
        let post_frags = st.ds().fragments().len();

        let held = View::load(st.ds()).await;
        let reopened = View::load(&Dataset::open(&st.w.path).await.expect("reopen")).await;
        let historical = View::load(&st.ds().checkout_version(v_cut).await.expect("co")).await;
        let early = View::load(
            &st.ds()
                .checkout_version(st.version_of[&3])
                .await
                .expect("co"),
        )
        .await;

        let sabotage = disabled("a1_rebind");
        let mut checked = 0usize;
        for (name, v, upto) in [
            ("held", &held, 11u64),
            ("reopened", &reopened, 11),
            ("historical v_cut", &historical, 7),
            ("historical cycle 3", &early, 3),
        ] {
            let lanes = if sabotage {
                // Translate through the old addresses: the row address in a
                // compacted fragment is not the old one.
                let by_addr: BTreeMap<u64, At> =
                    v.lane_rows().into_iter().map(|a| (v.addr(a), a)).collect();
                pre_addr
                    .iter()
                    .filter_map(|(k, ad)| by_addr.get(ad).map(|&a| (*k, a)))
                    .collect()
            } else {
                v.lanes()
            };
            let want: BTreeMap<u64, Sealed> = st
                .sealed
                .iter()
                .filter(|(_, s)| s.cycle <= upto)
                .map(|(k, s)| (*k, s.clone()))
                .collect();
            assert_eq!(
                v.bindings(),
                want,
                "A1 FAIL ({name}): the sealed bindings did not read back"
            );
            for s in want.values() {
                assert_eq!(
                    fold_binding(s, v, &lanes),
                    st.expect[&s.id],
                    "A1 FAIL ({name}): binding {} (cycle {}, owner {}, page {}) resolves to other rows",
                    s.id,
                    s.cycle,
                    s.owner,
                    s.page_seq
                );
                checked += 1;
            }
        }

        let held_lanes = held.lanes();
        let moved = pre_addr
            .iter()
            .filter(|(k, ad)| held.addr(held_lanes[*k]) != **ad)
            .count();
        let ppf = pages_per_fragment(&held, &st.sealed, &held_lanes);
        let max_pages = ppf.values().map(BTreeSet::len).max().unwrap_or(0);
        eprintln!(
            "A1: compaction ops {ops:?}; fragments {pre_frags} -> {post_frags}; lane rows whose address moved: {moved}/{}; \
             most pages in one fragment: {max_pages}; {checked} binding resolutions checked across held/reopen/2 checkouts",
            pre_addr.len()
        );
        assert!(
            ops.iter()
                .all(|(_, op)| op == "Rewrite" || op == "ReserveFragments"),
            "{ops:?}"
        );
        assert!(moved > 0, "anti-vacuity: the compaction moved no lane row");
        assert!(
            max_pages >= 2,
            "anti-vacuity: no fragment holds several pages"
        );
        eprintln!("A1 PASS");
    });
}

/// FAILS IF: no page straddles a fragment boundary before compaction, or no
/// fragment holds several pages after it (the fixture would not separate the
/// two); or resolution does not go through the binding. Disable
/// `a3_through_binding` resolves "lane l of the j-th page of cycle c" as "the
/// l-th lane row of the j-th fragment holding cycle c" (fragment = page),
/// which must go red.
#[test]
fn arm3_fragment_boundaries_are_not_page_boundaries() {
    run(async {
        let mut st = Store::new("a3", None);
        st.seal_cycles(0..8).await;
        let pre = View::load(st.ds()).await;
        let pre_lanes = pre.lanes();
        let straddle_pre = straddling(&pre, &st.sealed, &pre_lanes);
        let ppf_pre = pages_per_fragment(&pre, &st.sealed, &pre_lanes);
        compact_prefix(st.w.ds.as_mut().unwrap(), st.version_of[&5]).await;
        let post = View::load(st.ds()).await;
        let post_lanes = post.lanes();
        let ppf_post = pages_per_fragment(&post, &st.sealed, &post_lanes);
        let multi_post = ppf_post.values().filter(|p| p.len() > 1).count();
        eprintln!(
            "A3: before compaction {straddle_pre}/{} pages straddle a fragment boundary ({} fragments with lane rows); \
             after it {multi_post} fragments hold more than one page (max {})",
            st.sealed.len(),
            ppf_pre.len(),
            ppf_post.values().map(BTreeSet::len).max().unwrap_or(0)
        );
        assert!(
            straddle_pre > 0,
            "anti-vacuity: no page straddles a fragment boundary"
        );
        assert!(
            multi_post > 0,
            "anti-vacuity: no fragment holds several pages"
        );

        let sabotage = disabled("a3_through_binding");
        for (name, v, lanes) in [("pre", &pre, &pre_lanes), ("post", &post, &post_lanes)] {
            // The fragments holding each cycle's lane rows, in stored order.
            let mut frags_of: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
            let mut rows_of: BTreeMap<(u64, u64), Vec<At>> = BTreeMap::new();
            for a in v.lane_rows() {
                let (c, _, _) = v.key(a);
                let fr = v.fragment(a);
                let e = frags_of.entry(c).or_default();
                if !e.contains(&fr) {
                    e.push(fr);
                }
                rows_of.entry((c, fr)).or_default().push(a);
            }
            for s in st.sealed.values() {
                let got = if sabotage {
                    let j = st
                        .sealed
                        .values()
                        .filter(|o| {
                            o.cycle == s.cycle && (o.owner, o.page_seq) < (s.owner, s.page_seq)
                        })
                        .count();
                    let mut f = Fold::default();
                    if let Some(&fr) = frags_of[&s.cycle].get(j) {
                        for &a in rows_of[&(s.cycle, fr)].iter().take(s.sps.len()) {
                            v.fold_at(&mut f, a);
                        }
                    }
                    f
                } else {
                    fold_binding(s, v, lanes)
                };
                assert_eq!(
                    got, st.expect[&s.id],
                    "A3 FAIL ({name}): binding {} resolved to other rows",
                    s.id
                );
            }
        }
        eprintln!("A3 PASS: every page resolves through its binding, before and after compaction");
    });
}

// ── arm 2 ───────────────────────────────────────────────────────────────────

/// A mask over one sealed page.
#[derive(Clone, Copy, Debug)]
struct Mask {
    binding: u64,
    width: usize,
    bits: u64,
}

#[derive(Debug, PartialEq, Eq)]
enum MaskRefused {
    OtherBinding,
    Width,
}

fn apply(
    m: &Mask,
    s: &Sealed,
    v: &View,
    lanes: &BTreeMap<Key, At>,
    check: bool,
) -> Result<Fold, MaskRefused> {
    if check && m.binding != s.id {
        return Err(MaskRefused::OtherBinding);
    }
    if m.width != s.sps.len() {
        return Err(MaskRefused::Width);
    }
    let mut f = Fold::default();
    for lane in 0..m.width {
        if m.bits >> lane & 1 == 1 {
            v.fold_at(&mut f, resolve(s, lane, lanes).expect("lane resolves"));
        }
    }
    Ok(f)
}

/// FAILS IF: a mask from another binding, with the same width and lane
/// numbers, is admitted (can-fire); a mask with its own binding is refused or
/// folds other rows, before or after compaction (silence twin). Also measures
/// that a generation counter alone (the publication version) admits the
/// foreign mask, because two pages of one cycle share it. Disable
/// `a2_binding_check` skips the binding comparison.
#[test]
fn arm2_a_mask_from_another_binding_is_refused() {
    run(async {
        let mut st = Store::new("a2", None);
        st.seal_cycles(0..8).await;
        // Two full pages of the same cycle (cycle 3: 12 casts, 4 per owner; inside the compacted prefix): same width, same lane numbers,
        // same publication version.
        let full: Vec<&Sealed> = st
            .sealed
            .values()
            .filter(|s| s.cycle == 3 && s.sps.len() == PAGE_LANES)
            .collect();
        assert!(
            full.len() >= 2,
            "anti-vacuity: need two full pages in one cycle, got {}",
            full.len()
        );
        let (p, q) = (full[0].clone(), full[1].clone());
        let own = Mask {
            binding: p.id,
            width: PAGE_LANES,
            bits: 0b1011,
        };
        let foreign = Mask {
            binding: q.id,
            width: PAGE_LANES,
            bits: 0b1011,
        };
        let check = !disabled("a2_binding_check");

        let pre = View::load(st.ds()).await;
        let pre_lanes = pre.lanes();
        let own_pre = apply(&own, &p, &pre, &pre_lanes, check)
            .expect("A2 FAIL: own mask refused before compaction");

        // The generation-only check: generation = the page's publication
        // version. It admits the foreign mask for p, because q shares it.
        let gen_admits = q.row_version() == p.row_version();
        let gen_fold = apply(&foreign, &p, &pre, &pre_lanes, false).expect("width matches");
        eprintln!(
            "A2: pages {} and {} of cycle 3 share width {PAGE_LANES} and publication v{}; a generation-only check \
             admits the foreign mask = {gen_admits}, and it would fold p's rows under q's mask (fold equal to own: {})",
            p.id,
            q.id,
            p.row_version(),
            gen_fold == own_pre
        );
        assert!(gen_admits, "fixture: the two pages share a generation");

        compact_prefix(st.w.ds.as_mut().unwrap(), st.version_of[&5]).await;
        let post = View::load(st.ds()).await;
        let post_lanes = post.lanes();
        let own_post = apply(&own, &p, &post, &post_lanes, check)
            .expect("A2 FAIL: own mask refused after compaction");
        assert_eq!(
            own_pre, own_post,
            "A2 FAIL: own mask folds other rows after compaction"
        );
        assert_eq!(own_pre.n, 3, "anti-vacuity: 3 lanes set");
        let mut want = Fold::default();
        for lane in [0, 1, 3] {
            pre.fold_at(&mut want, resolve(&p, lane, &pre_lanes).unwrap());
        }
        assert_eq!(own_pre, want, "A2: own mask folds exactly lanes 0, 1, 3");

        for (name, v, lanes) in [("pre", &pre, &pre_lanes), ("post", &post, &post_lanes)] {
            let r = apply(&foreign, &p, v, lanes, check);
            assert_eq!(
                r,
                Err(MaskRefused::OtherBinding),
                "A2 FAIL ({name}): a mask from binding {} was admitted on {}",
                q.id,
                p.id
            );
        }
        eprintln!(
            "A2 PASS: foreign mask refused before and after compaction; own mask admitted, same fold"
        );
    });
}

// ── arm 4 ───────────────────────────────────────────────────────────────────

/// A lane row read through the oracle's `LocalCausalRow` lens.
struct Lens<'v> {
    v: &'v View,
    at: At,
}

impl LocalCausalRow for Lens<'_> {
    fn owner(&self) -> u32 {
        self.v.u32(self.at, "owner")
    }
    fn cast_seq(&self) -> u64 {
        self.v.u64(self.at, "stream_position")
    }
}

/// FAILS IF: walking an owner's pages in (cycle, page_seq, lane) order yields
/// a pointer table different from the oracle's
/// `local_trajectory_indices_of` over the same scan, after compaction and a
/// reopen. Also pins that the stored order of lane rows is NOT global arrival
/// order (owner-local paging). Disable `a4_owner_order` makes the writer lay
/// one owner's lanes in descending order.
#[test]
fn arm4_owner_order_within_pages_is_stream_position_order() {
    run(async {
        let reverse = disabled("a4_owner_order").then_some(OWNERS[0]);
        let mut st = Store::new("a4", reverse);
        st.seal_cycles(0..10).await;
        compact_prefix(st.w.ds.as_mut().unwrap(), st.version_of[&6]).await;
        let v = View::load(&Dataset::open(&st.w.path).await.expect("reopen")).await;
        let lanes = v.lanes();
        let bindings = v.bindings();
        let rows = v.lane_rows();
        let lens: Vec<Lens<'_>> = rows.iter().map(|&at| Lens { v: &v, at }).collect();
        for owner in OWNERS {
            let oracle: Vec<At> = local_trajectory_indices_of(&lens, owner)
                .into_iter()
                .map(|i| rows[i as usize])
                .collect();
            let mut pages: Vec<&Sealed> = bindings.values().filter(|s| s.owner == owner).collect();
            pages.sort_by_key(|s| (s.cycle, s.page_seq));
            let walk: Vec<At> = pages
                .iter()
                .flat_map(|s| (0..s.sps.len()).map(|l| resolve(s, l, &lanes).expect("resolves")))
                .collect();
            assert!(
                oracle.len() > 20,
                "anti-vacuity: owner {owner} has {} rows",
                oracle.len()
            );
            assert_eq!(
                walk, oracle,
                "A4 FAIL: owner {owner}'s page walk is not its stream_position order"
            );
        }

        // Owner-local order is not global write order: count inversions of
        // the arrival tick along the stored lane-row order, per cycle.
        let mut inversions = 0usize;
        let mut example = String::new();
        for w in rows.windows(2) {
            let (a, b) = (w[0], w[1]);
            if v.u64(a, "cycle") == v.u64(b, "cycle")
                && v.u64(a, "cast_tick") > v.u64(b, "cast_tick")
            {
                inversions += 1;
            }
        }
        let c0: Vec<At> = rows
            .iter()
            .copied()
            .filter(|&a| v.u64(a, "cycle") == 0)
            .collect();
        for a in &c0 {
            let (_, o, sp) = v.key(*a);
            example.push_str(&format!("{o}@{sp}(t{}) ", v.u64(*a, "cast_tick")));
        }
        eprintln!(
            "A4: page walk == local_trajectory_indices_of for owners {OWNERS:?}. Stored lane order is owner-local, not \
             global write order: {inversions} arrival-tick inversions within cycles; cycle 0 stored as [{}]",
            example.trim_end()
        );
        assert!(
            inversions > 0,
            "pin: stored order equals global arrival order"
        );
        eprintln!("A4 PASS");
    });
}

// ── arm 5 ───────────────────────────────────────────────────────────────────

const SUBJECTS: [&str; 3] = ["s/plain", "s/dep", "s/other"];
/// The version at which subject `s/dep`'s dependencies are satisfied.
const DEP_READY_AT: u64 = 9;

/// A non-trivial DATA-causal closure: `s/dep` is ready only from
/// `DEP_READY_AT` on.
struct Deps;
impl DependsClosure for Deps {
    fn closure_at(&self, subject: &str, v_ref: &QueryReference) -> DepClosure {
        DepClosure {
            edges: Vec::new(),
            satisfied: subject != SUBJECTS[1] || v_ref.ref_version >= DEP_READY_AT,
        }
    }
}

struct DLens<'v> {
    v: &'v View,
    at: At,
}

impl DeinterlaceRow for DLens<'_> {
    fn subject(&self) -> &str {
        SUBJECTS[(self.v.u64(self.at, "stream_position") % 3) as usize]
    }
    fn lance_version(&self) -> u64 {
        self.v.u64(self.at, "base_version") + 1
    }
    fn knowable_from(&self) -> u64 {
        self.v.u64(self.at, "knowable_from")
    }
}

#[derive(Debug, Default)]
struct PruneStats {
    skipped: usize,
    settled: usize,
    mixed: usize,
    deps_refused_in_settled: usize,
}

/// Page-level evaluation: the binding's bounds settle a page only when they
/// decide every lane's time status; a settled-admitted page still runs the
/// dependency check per lane; a mixed page runs the full per-row decision.
fn pruned(
    v: &View,
    bindings: &BTreeMap<u64, Sealed>,
    lanes: &BTreeMap<Key, At>,
    q: &QueryReference,
    st: &mut PruneStats,
    sab_mixed: bool,
    sab_deps: bool,
) -> Vec<At> {
    let mut out = Vec::new();
    for s in bindings.values() {
        let rows: Vec<At> = (0..s.sps.len())
            .map(|l| resolve(s, l, lanes).expect("resolves"))
            .collect();
        let lo = if sab_mixed { s.kf_min } else { s.kf_max };
        if s.kf_min > q.ref_version {
            st.skipped += 1; // every lane Unknowable
            continue;
        }
        if lo <= q.ref_version {
            let status = if s.row_version() <= q.ref_version {
                TemporalStatus::Contemporary
            } else if q.mode == EpistemicMode::Retro {
                TemporalStatus::Spoiler
            } else {
                TemporalStatus::Anachronistic
            };
            if !q.mode.admits(status) {
                st.skipped += 1;
                continue;
            }
            st.settled += 1;
            for a in rows {
                let d = DLens { v, at: a };
                let ok = sab_deps || Deps.closure_at(d.subject(), q).satisfied;
                if ok {
                    out.push(a);
                } else {
                    st.deps_refused_in_settled += 1;
                }
            }
            continue;
        }
        st.mixed += 1;
        for a in rows {
            let d = DLens { v, at: a };
            if classify_ready(d.subject(), d.lance_version(), d.knowable_from(), q, &Deps)
                .dispatchable(q.mode)
            {
                out.push(a);
            }
        }
    }
    out.sort_unstable();
    out
}

/// FAILS IF: for any horizon from 0 to past the head and any of rungs
/// {0, 5, 9}, the page-pruned admitted set (a pointer table) differs from the
/// oracle `deinterlace_indices` over every lane row, after compaction; or the
/// fixture never skips, never settles, never mixes, or never has the
/// dependency check refuse a lane inside a settled page. Disables:
/// `a5_mixed_as_settled` settles a page on `kf_min` (wrong bound);
/// `a5_skip_deps_on_settled` admits a settled page without the dependency
/// check.
#[test]
fn arm5_page_pruning_is_exact_only_where_the_bounds_settle_the_answer() {
    run(async {
        let mut st = Store::new("a5", None);
        st.seal_cycles(0..12).await;
        compact_prefix(st.w.ds.as_mut().unwrap(), st.version_of[&7]).await;
        let v = View::load(st.ds()).await;
        let lanes = v.lanes();
        let bindings = v.bindings();
        let rows = v.lane_rows();
        let dl: Vec<DLens<'_>> = rows.iter().map(|&at| DLens { v: &v, at }).collect();
        let (sab_mixed, sab_deps) = (
            disabled("a5_mixed_as_settled"),
            disabled("a5_skip_deps_on_settled"),
        );
        let mut stats = PruneStats::default();
        let head = st.w.head();
        let mut cases = 0usize;
        let mut admitted_total = 0usize;
        for rung in [0u8, 5, 9] {
            for r in 0..=head + 6 {
                let q = QueryReference::at(r, rung);
                let mut oracle: Vec<At> = deinterlace_indices(&dl, &q, &Deps)
                    .into_iter()
                    .map(|i| rows[i as usize])
                    .collect();
                oracle.sort_unstable();
                let got = pruned(&v, &bindings, &lanes, &q, &mut stats, sab_mixed, sab_deps);
                assert_eq!(
                    got, oracle,
                    "A5 FAIL: horizon v{r} rung {rung}: page pruning admitted a different set"
                );
                cases += 1;
                admitted_total += got.len();
            }
        }
        eprintln!(
            "A5: {cases} (horizon, rung) cases equal to deinterlace_indices; page decisions: skipped {}, settled {}, mixed {}; \
             lanes refused by the dependency check inside settled pages {}; admitted lanes summed {admitted_total}",
            stats.skipped, stats.settled, stats.mixed, stats.deps_refused_in_settled
        );
        assert!(
            stats.skipped > 0 && stats.settled > 0 && stats.mixed > 0,
            "anti-vacuity: {stats:?}"
        );
        assert!(
            stats.deps_refused_in_settled > 0,
            "anti-vacuity: deps never refused inside a settled page"
        );
        eprintln!("A5 PASS");
    });
}

// ── arm 6 ───────────────────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Event {
    /// A Rewrite / ReserveFragments version: physical placement changed.
    Compaction,
    /// An Append version: W0's logical state changed.
    Landing,
    /// The reader moved its own horizon; nothing in the store changed.
    Horizon,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Effects {
    remap: bool,
    bind_new: bool,
    rebase: bool,
    readmit: bool,
}

/// Classify a new version from Lance's own transaction record.
fn classify_version(op: &str) -> Event {
    let e = match op {
        "Append" => Event::Landing,
        "Rewrite" | "ReserveFragments" => Event::Compaction,
        other => panic!("unexpected op {other}"),
    };
    match e {
        Event::Compaction if disabled("a6_compaction_as_landing") => Event::Landing,
        Event::Landing if disabled("a6_landing_as_compaction") => Event::Compaction,
        e => e,
    }
}

fn effects(e: Event) -> Effects {
    match e {
        Event::Compaction => Effects {
            remap: true,
            ..Default::default()
        },
        Event::Landing => Effects {
            bind_new: true,
            rebase: true,
            ..Default::default()
        },
        Event::Horizon => Effects {
            readmit: true,
            remap: disabled("a6_horizon_remaps"),
            ..Default::default()
        },
    }
}

/// A reader over one bound population.
struct Reader {
    seen: u64,
    view: View,
    lanes: BTreeMap<Key, At>,
    bound: BTreeMap<u64, Sealed>,
    horizon: QueryReference,
    /// Admitted lanes, as logical keys (the admission is over logical rows;
    /// positions are re-derived through `lanes`).
    admitted: BTreeSet<Key>,
    scans: u32,
    remaps: u32,
    binds: u32,
    readmits: u32,
}

impl Reader {
    async fn bind(ds: &Dataset, horizon: QueryReference) -> Self {
        let view = View::load(ds).await;
        let lanes = view.lanes();
        let bound = view.bindings();
        let mut r = Self {
            seen: ds.version().version,
            view,
            lanes,
            bound,
            horizon,
            admitted: BTreeSet::new(),
            scans: 1,
            remaps: 0,
            binds: 0,
            readmits: 0,
        };
        r.admit_all();
        r
    }

    fn admit_pages<'a>(&self, pages: impl Iterator<Item = &'a Sealed>) -> BTreeSet<Key> {
        let mut out = BTreeSet::new();
        for s in pages {
            for l in 0..s.sps.len() {
                let a = resolve(s, l, &self.lanes).expect("resolves");
                let d = DLens {
                    v: &self.view,
                    at: a,
                };
                if classify_ready(
                    d.subject(),
                    d.lance_version(),
                    d.knowable_from(),
                    &self.horizon,
                    &Deps,
                )
                .dispatchable(self.horizon.mode)
                {
                    out.insert(self.view.key(a));
                }
            }
        }
        out
    }

    fn admit_all(&mut self) {
        self.admitted = self.admit_pages(self.bound.values());
    }

    fn admitted_fold(&self) -> Fold {
        let mut f = Fold::default();
        for k in &self.admitted {
            self.view.fold_at(&mut f, self.lanes[k]);
        }
        f
    }

    /// Read the versions since `seen` and classify each from its op.
    async fn events_since(&self, ds: &Dataset) -> Vec<(u64, Event)> {
        let mut out = Vec::new();
        for v in self.seen + 1..=ds.version().version {
            let op = op_name(&ds.checkout_version(v).await.expect("co")).await;
            out.push((v, classify_version(&op)));
        }
        out
    }

    async fn apply(&mut self, ds: &Dataset, fx: Effects) {
        if fx.remap || fx.bind_new {
            self.view = View::load(ds).await;
            self.lanes = self.view.lanes();
            self.scans += 1;
        }
        if fx.remap {
            self.remaps += 1;
        }
        if fx.bind_new {
            let all = self.view.bindings();
            let new: Vec<Sealed> = all
                .values()
                .filter(|s| !self.bound.contains_key(&s.id))
                .cloned()
                .collect();
            let admitted = self.admit_pages(new.iter());
            self.admitted.extend(admitted);
            self.bound = all;
            self.binds += 1;
        }
        if fx.readmit {
            self.admit_all();
            self.readmits += 1;
        }
        self.seen = ds.version().version;
    }
}

fn w0_rows(n: u32) -> Vec<NodeRow> {
    (0..n)
        .map(|i| {
            let mut value = [0u8; 480];
            for (k, b) in value.iter_mut().enumerate() {
                *b = (i as u8).wrapping_mul(31).wrapping_add(k as u8);
            }
            NodeRow {
                key: NodeGuid::mint_for(TailVariant::V3, 0x0C0C_0000, 1, 2, 3, 4, 0x22, i + 1),
                edges: EdgeBlock::default(),
                value,
            }
        })
        .collect()
}

fn slot(index: u8) -> Slot {
    Slot {
        index,
        generation: 0,
    }
}

/// FAILS IF: a compaction triggers anything but an address refresh (a
/// behavioural replay, a new binding, a readmission), or changes the admitted
/// fold; a landing does not run thought-git's rebase (the live thought must
/// see what landed), or remaps existing rows; a horizon change scans the
/// store, remaps or rebases, or fails to change the admitted set to the
/// oracle's. Disables: `a6_compaction_as_landing`, `a6_landing_as_compaction`
/// (the classifier conflates them), `a6_horizon_remaps` (a horizon change also
/// refreshes addresses).
#[test]
fn arm6_three_events_each_trigger_only_their_own_effect() {
    run(async {
        let mut st = Store::new("a6", None);
        st.seal_cycles(0..8).await;

        // Resident thought-git state: W0 and one live thought (slot 3 of row
        // 1 set to 0x77), plus a thought that will land (row 2, slot 6, and
        // row 1, slot 5).
        let w0 = w0_rows(6);
        let alloc = AlphaAllocation::over(&w0);
        let mut tt = ThoughtTables::over(&alloc, 1);
        for i in 1..=2 {
            let t = tt.open_table().unwrap();
            tt.place(slot(i), Placement::Table(t)).unwrap();
        }
        let set3 = |r: &[u8; 512]| {
            let mut b = *r;
            b[3 * SLOT + 3] = 0x77;
            b
        };
        tt.write(slot(1), w0[1].key, 1, &set3(&row_bytes(&w0[1])))
            .unwrap();
        let mut r1 = row_bytes(&w0[1]);
        r1[5 * SLOT + 3] ^= 0x10;
        let mut r2 = row_bytes(&w0[2]);
        r2[6 * SLOT + 3] ^= 0x22;
        tt.write(slot(2), w0[1].key, 1, &r1).unwrap();
        tt.write(slot(2), w0[2].key, 1, &r2).unwrap();

        let ds_head = st.w.head();
        let mut reader = Reader::bind(st.ds(), QueryReference::at(st.version_of[&3], 0)).await;
        let behaviour_calls = std::cell::Cell::new(0u32);

        // ── event 1: compaction ──
        let fold0 = reader.admitted_fold();
        let ops = compact_prefix(st.w.ds.as_mut().unwrap(), st.version_of[&5]).await;
        let evs = reader.events_since(st.ds()).await;
        let mut fx = Effects::default();
        for (_, e) in &evs {
            let f = effects(*e);
            fx = Effects {
                remap: fx.remap | f.remap,
                bind_new: fx.bind_new | f.bind_new,
                rebase: fx.rebase | f.rebase,
                readmit: fx.readmit | f.readmit,
            };
        }
        let before = (reader.scans, reader.remaps, reader.binds, reader.readmits);
        reader.apply(st.ds(), fx).await;
        if fx.rebase {
            behaviour_calls.set(behaviour_calls.get() + 1);
        }
        eprintln!(
            "A6 compaction: v{ds_head} -> v{} ops {ops:?}, classified {evs:?} -> {fx:?}; (scans, remaps, binds, readmits) {before:?} -> {:?}",
            st.w.head(),
            (reader.scans, reader.remaps, reader.binds, reader.readmits)
        );
        assert_eq!(
            fx,
            Effects {
                remap: true,
                ..Default::default()
            },
            "A6 FAIL: compaction must refresh the address map only"
        );
        assert_eq!(
            behaviour_calls.get(),
            0,
            "A6 FAIL: compaction triggered a behavioural replay"
        );
        assert_eq!(
            reader.admitted_fold(),
            fold0,
            "A6 FAIL: compaction changed the admitted rows"
        );

        // ── event 2: a landing ──
        let casts = tt.land(slot(2), CycleId(8), OWNERS[1], 10_000).unwrap();
        assert_eq!(casts.len(), 2, "two W0 rows land");
        // Land those casts as one cycle through the page writer.
        let pub8 = st.w.head() + 1;
        let lc: Vec<Cast> = casts
            .iter()
            .map(|c| {
                st.tick += 1;
                Cast {
                    owner: c.owner,
                    sp: c.stream_position,
                    tick: st.tick,
                    kf: 0,
                    value: mix(c.row) ^ c.payload.iter().fold(0u64, |h, &b| mix(h ^ u64::from(b))),
                }
            })
            .collect();
        let rec = st.w.seal(8, &lc).await;
        assert_eq!(rec.version, pub8);
        let addr_before: BTreeMap<Key, u64> = reader
            .lanes
            .iter()
            .map(|(k, &a)| (*k, reader.view.addr(a)))
            .collect();
        let evs = reader.events_since(st.ds()).await;
        let mut fx = Effects::default();
        for (_, e) in &evs {
            let f = effects(*e);
            fx = Effects {
                remap: fx.remap | f.remap,
                bind_new: fx.bind_new | f.bind_new,
                rebase: fx.rebase | f.rebase,
                readmit: fx.readmit | f.readmit,
            };
        }
        let before = (reader.scans, reader.remaps, reader.binds, reader.readmits);
        reader.apply(st.ds(), fx).await;
        // W0 advances to what landed; the live thought is rebased onto it.
        let mut w0b = w0.clone();
        w0b[1].value[(5 - 2) * SLOT + 3] ^= 0x10;
        w0b[2].value[(6 - 2) * SLOT + 3] ^= 0x22;
        for c in &casts {
            assert_eq!(
                row_bytes(&w0b[c.row as usize]).to_vec(),
                c.payload,
                "W0' holds what landed"
            );
        }
        let alloc_b = AlphaAllocation::over(&w0b);
        tt.discard(slot(2)).unwrap();
        let t1_sees = if fx.rebase {
            let (next, kept, redundant, refused) = tt.rebase(&alloc_b, 2, |t, a| {
                behaviour_calls.set(behaviour_calls.get() + 1);
                (t.index == 1).then(|| vec![(a.base()[1].key, set3(&row_bytes(&a.base()[1])))])
            });
            eprintln!("A6 rebase: kept {kept:#b}, redundant {redundant:#b}, refused {refused:#b}");
            next.read(slot(1), w0b[1].key).unwrap()
        } else {
            tt.read(slot(1), w0[1].key).unwrap()
        };
        let moved = addr_before
            .iter()
            .filter(|(k, ad)| reader.view.addr(reader.lanes[*k]) != **ad)
            .count();
        eprintln!(
            "A6 landing: classified {evs:?} -> {fx:?}; behaviour replays {}; existing lane rows whose address moved {moved}; \
             (scans, remaps, binds, readmits) {before:?} -> {:?}; bound pages {}",
            behaviour_calls.get(),
            (reader.scans, reader.remaps, reader.binds, reader.readmits),
            reader.bound.len()
        );
        assert_eq!(
            fx,
            Effects {
                bind_new: true,
                rebase: true,
                ..Default::default()
            },
            "A6 FAIL: a landing must rebase and bind its pages, nothing else"
        );
        assert_eq!(
            behaviour_calls.get(),
            1,
            "A6 FAIL: the live thought was not replayed exactly once"
        );
        assert_eq!(
            t1_sees,
            set3(&row_bytes(&w0b[1])),
            "A6 FAIL: the live thought does not see what landed"
        );
        assert_eq!(moved, 0, "an append moved no existing row");
        assert!(
            reader.bound.values().any(|s| s.cycle == 8),
            "the landing's pages are bound"
        );

        // ── event 3: the reader's horizon ──
        let admitted_before = reader.admitted.clone();
        let scans_before = reader.scans;
        let new_h = QueryReference::at(st.w.head(), 0);
        reader.horizon = new_h;
        let fx = effects(Event::Horizon);
        let before = (reader.scans, reader.remaps, reader.binds, reader.readmits);
        reader.apply(st.ds(), fx).await;
        let rows = reader.view.lane_rows();
        let dl: Vec<DLens<'_>> = rows
            .iter()
            .map(|&at| DLens {
                v: &reader.view,
                at,
            })
            .collect();
        let oracle: BTreeSet<Key> = deinterlace_indices(&dl, &new_h, &Deps)
            .into_iter()
            .map(|i| reader.view.key(rows[i as usize]))
            .collect();
        eprintln!(
            "A6 horizon v{} -> v{}: {fx:?}; admitted lanes {} -> {}; (scans, remaps, binds, readmits) {before:?} -> {:?}",
            st.version_of[&3],
            new_h.ref_version,
            admitted_before.len(),
            reader.admitted.len(),
            (reader.scans, reader.remaps, reader.binds, reader.readmits)
        );
        assert_eq!(
            fx,
            Effects {
                readmit: true,
                ..Default::default()
            },
            "A6 FAIL: a horizon change must recompute admission only"
        );
        assert_eq!(
            reader.scans, scans_before,
            "A6 FAIL: a horizon change read the store"
        );
        assert_eq!(
            behaviour_calls.get(),
            1,
            "A6 FAIL: a horizon change replayed behaviour"
        );
        assert_ne!(
            reader.admitted, admitted_before,
            "can-fire: the new horizon admits a different set"
        );
        assert_eq!(
            reader.admitted, oracle,
            "A6 FAIL: readmission != deinterlace_indices at the new horizon"
        );
        eprintln!(
            "A6 PASS: compaction -> remap only; landing -> rebase + bind; horizon -> readmit only"
        );
    });
}
