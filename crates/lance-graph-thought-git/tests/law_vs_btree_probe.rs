//! Probe: NodeGuid position → latest stable row id, the #2160 law register
//! contract against a Lance 15 BTree scalar index on `row`.
//!
//! One table is one 64k identity space. The W0 image is written once, in
//! position order, into a store created with stable row ids; three cycles
//! then append rewrites of some positions (sparse writes, never updates).
//!
//! Arm LAW (#2160, `contract::lane_law`): `rowid = law(position)` for every
//! position never rewritten, read at the position; a rewritten position is an
//! exception, held by the same tile law as `PagedDeltas` (tile = high byte,
//! row = low byte, presence planes, claimed only where written).
//! Arm BTREE: `create_index(["row"], BTree)`, opened once, then
//! `search(Equals(position))` and the largest value returned. MEASURED: on a
//! stable-row-id store the index returns ROW ADDRESSES (fragment << 32 |
//! offset), not stable row ids, so this arm is checked against the latest
//! row address; reaching a stable row id from it would take a second lookup.
//! Oracle: one full scan with `_rowid` and `_rowaddr`, folded to the latest
//! row per position (the latest cycle wins).
//!
//! FAILS IF:
//! - a W0 row's stable row id is not its position (the law does not hold);
//! - a later cycle's row id is not above every earlier one;
//! - either arm differs from the oracle at any of the 64k positions;
//! - the exception store claims a tile no rewrite reached;
//! - either disable goes unnoticed: `PROBE_DISABLE=genesis_order` (W0
//!   written in reverse) or `PROBE_DISABLE=exceptions` (rewrites ignored).
//!
//! Timings: per lookup over all 64k positions, median of 5 (LAW) and 3
//! (BTREE) passes, in ns. Single run on a shared VM. A per-lookup time in
//! milliseconds is a failed gate and is reported as such, not as a number.

use futures::TryStreamExt;
use lance::Dataset;
use lance::dataset::{WriteMode, WriteParams};
use lance::deps::arrow_array::{Array, RecordBatch, RecordBatchIterator, UInt64Array};
use lance::deps::arrow_schema::{DataType, Field, Schema};
use lance::deps::datafusion::scalar::ScalarValue;
use lance::index::{DatasetIndexExt, DatasetIndexInternalExt};
use lance_graph_contract::lane_law::LawProgram;
use lance_index::IndexType;
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::scalar::{SargableQuery, ScalarIndexParams, SearchResult};
use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

const N: u64 = 1 << 16;
const CYCLES: u64 = 3;
const REWRITES: usize = 512;

fn disabled(guard: &str) -> bool {
    let on = std::env::var("PROBE_DISABLE").as_deref() == Ok(guard);
    if on {
        eprintln!("DISABLE {guard} APPLIED");
    }
    on
}

fn schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("row", DataType::UInt64, false),
        Field::new("cycle", DataType::UInt64, false),
    ]))
}

fn batch(rows: Vec<u64>, cycle: u64) -> RecordBatch {
    let n = rows.len();
    RecordBatch::try_new(
        schema(),
        vec![
            Arc::new(UInt64Array::from(rows)),
            Arc::new(UInt64Array::from(vec![cycle; n])),
        ],
    )
    .unwrap()
}

async fn write(path: &str, b: RecordBatch, create: bool) -> Dataset {
    let params = WriteParams {
        mode: if create {
            WriteMode::Create
        } else {
            WriteMode::Append
        },
        enable_stable_row_ids: true,
        ..Default::default()
    };
    Dataset::write(
        RecordBatchIterator::new(vec![Ok(b)], schema()),
        path,
        Some(params),
    )
    .await
    .expect("write")
}

/// SplitMix64, deterministic positions to rewrite.
fn positions(seed: u64) -> Vec<u64> {
    let mut s = seed;
    let mut out: Vec<u64> = Vec::with_capacity(REWRITES);
    while out.len() < REWRITES {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let p = (z ^ (z >> 31)) % N;
        if !out.contains(&p) {
            out.push(p);
        }
    }
    out
}

/// 256 positions: a presence plane and the present values, by rank.
#[derive(Default)]
struct Level<T> {
    present: [u64; 4],
    kids: Vec<T>,
}

impl<T> Level<T> {
    fn has(&self, i: u8) -> bool {
        self.present[usize::from(i) / 64] >> (i % 64) & 1 == 1
    }
    fn rank(&self, i: u8) -> usize {
        let (w, b) = (usize::from(i) / 64, u32::from(i % 64));
        let below: u32 = self.present[..w].iter().map(|x| x.count_ones()).sum();
        (below + (self.present[w] & ((1u64 << b) - 1)).count_ones()) as usize
    }
    fn get(&self, i: u8) -> Option<&T> {
        self.has(i).then(|| &self.kids[self.rank(i)])
    }
    fn claim(&mut self, i: u8, make: impl FnOnce() -> T) -> &mut T {
        let k = self.rank(i);
        if !self.has(i) {
            self.kids.insert(k, make());
            self.present[usize::from(i) / 64] |= 1 << (i % 64);
        }
        &mut self.kids[k]
    }
}

/// Rewritten positions only, by the tile law.
#[derive(Default)]
struct Exceptions {
    tiles: Level<Level<u64>>,
}

impl Exceptions {
    fn get(&self, pos: u32) -> Option<u64> {
        let [_, _, t, r] = pos.to_be_bytes();
        self.tiles.get(t)?.get(r).copied()
    }
    fn set(&mut self, pos: u32, rowid: u64) {
        let [_, _, t, r] = pos.to_be_bytes();
        *self.tiles.claim(t, Level::default).claim(r, || 0) = rowid;
    }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn report(arm: &str, ns: f64) {
    if ns >= 1_000_000.0 {
        eprintln!("{arm}: FAILED GATE (per-lookup time in milliseconds)");
    } else {
        eprintln!("{arm}: {ns:.1} ns per lookup");
    }
}

#[test]
fn law_vs_btree_position_to_stable_row_id() {
    let dir = tempfile_dir();
    let path = dir.clone();
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        // W0 in position order (or reversed, as a disable).
        let mut w0: Vec<u64> = (0..N).collect();
        if disabled("genesis_order") {
            w0.reverse();
        }
        write(&path, batch(w0, 0), true).await;
        let mut rewritten = Vec::new();
        for c in 1..=CYCLES {
            let ps = positions(c.wrapping_mul(0x5851_F42D_4C95_7F2D));
            rewritten.extend_from_slice(&ps);
            write(&path, batch(ps, c), false).await;
        }
        let mut ds = Dataset::open(&path).await.expect("open");
        assert!(ds.manifest().uses_stable_row_ids());

        // Oracle: one scan, the latest cycle's row id per position.
        let mut scan = ds.scan();
        scan.project(&["row", "cycle"])
            .unwrap()
            .with_row_id()
            .with_row_address();
        let batches: Vec<RecordBatch> = scan
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let mut latest = vec![(u64::MAX, 0u64); N as usize]; // (rowid, cycle)
        let mut latest_addr = vec![0u64; N as usize];
        let mut max_by_cycle = [0u64; CYCLES as usize + 1];
        let mut min_by_cycle = [u64::MAX; CYCLES as usize + 1];
        let mut genesis_law_holds = true;
        for b in &batches {
            let u = |name: &str| {
                b.column_by_name(name)
                    .unwrap()
                    .as_any()
                    .downcast_ref::<UInt64Array>()
                    .unwrap()
                    .clone()
            };
            let (row, cycle, rid, addr) = (u("row"), u("cycle"), u("_rowid"), u("_rowaddr"));
            for i in 0..b.num_rows() {
                let (p, c, id) = (row.value(i), cycle.value(i), rid.value(i));
                max_by_cycle[c as usize] = max_by_cycle[c as usize].max(id);
                min_by_cycle[c as usize] = min_by_cycle[c as usize].min(id);
                if c == 0 && id != p {
                    genesis_law_holds = false;
                }
                let slot = &mut latest[p as usize];
                if slot.0 == u64::MAX || c > slot.1 {
                    *slot = (id, c);
                    latest_addr[p as usize] = addr.value(i);
                }
            }
        }
        assert!(
            genesis_law_holds,
            "a W0 row's stable row id is not its position"
        );
        for c in 1..=CYCLES as usize {
            assert!(
                min_by_cycle[c] > max_by_cycle[c - 1],
                "cycle {c} row ids are not above cycle {}",
                c - 1
            );
        }

        // Arm LAW: identity law over 2^32, plus the rewritten positions.
        let law = LawProgram::identity(0);
        assert!(law.is_identity());
        let mut exc = Exceptions::default();
        if !disabled("exceptions") {
            for &p in &rewritten {
                exc.set(p as u32, latest[p as usize].0);
            }
        }
        let law_lookup = |p: u32| -> u64 {
            exc.get(p)
                .unwrap_or_else(|| u64::from(law.apply(p).expect("in modulus")))
        };
        let mut touched = [false; 256];
        rewritten.iter().for_each(|&p| touched[(p >> 8) as usize] = true);
        assert_eq!(
            exc.tiles.kids.len(),
            if disabled("exceptions") {
                0
            } else {
                touched.iter().filter(|&&t| t).count()
            },
            "the exception store claims exactly the tiles rewrites reached"
        );

        // Arm BTREE: an index on `row`, opened once.
        let meta = ds
            .create_index_builder(&["row"], IndexType::BTree, &ScalarIndexParams::default())
            .name("row_idx".to_string())
            .await
            .expect("btree");
        let idx = ds
            .open_scalar_index("row", &meta.uuid, &NoOpMetricsCollector)
            .await
            .expect("open index");
        let btree_lookup = |p: u64| {
            let idx = idx.clone();
            async move {
                let q = SargableQuery::Equals(ScalarValue::UInt64(Some(p)));
                let SearchResult::Exact(set) =
                    idx.search(&q, &NoOpMetricsCollector).await.expect("search")
                else {
                    panic!("BTree equality is exact");
                };
                set.true_rows()
                    .row_addrs()
                    .expect("finite set")
                    .map(u64::from)
                    .max()
                    .expect("every position has a row")
            }
        };

        // Correctness at every position.
        let mut wrong_law = 0u32;
        let mut wrong_btree = 0u32;
        for p in 0..N {
            let want = latest[p as usize].0;
            wrong_law += u32::from(law_lookup(p as u32) != want);
            // The index answers in row addresses, not stable row ids.
            let want = latest_addr[p as usize];
            let got = btree_lookup(p).await;
            if got != want && wrong_btree < 4 {
                eprintln!(
                    "BTREE mismatch at {p}: got address {got:#x} (fragment {}, offset {}), want {want:#x}",
                    got >> 32,
                    got & 0xFFFF_FFFF
                );
            }
            wrong_btree += u32::from(got != want);
        }
        let mut uniq = rewritten.clone();
        uniq.sort_unstable();
        uniq.dedup();
        eprintln!(
            "rewritten positions: {} unique; LAW wrong {wrong_law}, BTREE wrong {wrong_btree}",
            uniq.len()
        );
        assert_eq!(wrong_law, 0, "LAW disagrees with the oracle");
        assert_eq!(wrong_btree, 0, "BTREE disagrees with the oracle");

        // Timings.
        let mut law_ns = Vec::new();
        for _ in 0..5 {
            let t = Instant::now();
            let mut acc = 0u64;
            for p in 0..N as u32 {
                acc = acc.wrapping_add(law_lookup(black_box(p)));
            }
            black_box(acc);
            law_ns.push(t.elapsed().as_nanos() as f64 / N as f64);
        }
        let mut btree_ns = Vec::new();
        for _ in 0..3 {
            let t = Instant::now();
            let mut acc = 0u64;
            for p in 0..N {
                acc = acc.wrapping_add(btree_lookup(black_box(p)).await);
            }
            black_box(acc);
            btree_ns.push(t.elapsed().as_nanos() as f64 / N as f64);
        }
        eprintln!(
            "positions {N}, rewritten {} over {CYCLES} cycles, exception tiles {}",
            rewritten.len(),
            exc.tiles.kids.len()
        );
        report("LAW (#2160 identity law + tile-law exceptions)", median(law_ns));
        report("BTREE (Lance 15 scalar index search)", median(btree_ns));
    });
    let _ = std::fs::remove_dir_all(&dir);
}

fn tempfile_dir() -> String {
    let d = std::env::temp_dir().join(format!(
        "law_vs_btree_{}_{}",
        std::process::id(),
        Instant::now().elapsed().as_nanos()
    ));
    d.to_string_lossy().into_owned()
}
