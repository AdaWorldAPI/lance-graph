//! D-TGB-5, durable half: a `diff` across two durable versions equals what
//! Lance's version API reports between them.
//!
//! A thought is landed through the canonical path (`ThoughtTables::land` →
//! `persist_cycle` → a real `LanceCycleWriter` over a temporary dataset). The
//! image rows a version added, read by checking out two versions and
//! scanning the fragments only the later one holds, must be exactly the rows
//! the resident `diff(Main, thought)` named before the landing, each carrying
//! the row the thought's `checkout` read there.
//!
//! The durable reads themselves are not written here: `log` on main is
//! `WalSink::timeline()`, `checkout` of a durable version is Lance's
//! `checkout_version`, and a durable `diff` reads the versions' fragments.
//! Lance's `delta()` cannot serve between two later versions of this store,
//! which has no stable row ids; the test pins that measured limit.
#![cfg(feature = "land")]

use std::collections::{BTreeMap, BTreeSet};

use futures::TryStreamExt;
use lance::Dataset;
use lance::deps::arrow_array::{Array, FixedSizeBinaryArray, UInt8Array, UInt64Array};
use lance_graph::graph::cycle_sink::LanceCycleWriter;
use lance_graph_contract::alpha::AlphaAllocation;
use lance_graph_contract::canonical_node::{EdgeBlock, NodeGuid, NodeRow, TailVariant};
use lance_graph_planner::persist_sink::{
    CommitOutcome, CycleFrame, CycleId, WalSink, persist_cycle,
};
use lance_graph_thought_git::slots::Slot;
use lance_graph_thought_git::spaces::reads::Head;
use lance_graph_thought_git::spaces::{Placement, SLOT, ThoughtTables, row_bytes};

const OWNER: u32 = 7;
/// The writer's coalesced-image row kind: `row` plus the final 512-byte
/// payload (`cycle_sink::KIND_IMAGE`, private there; pinned by this test).
const KIND_IMAGE: u8 = 2;

fn base(n: u32) -> Vec<NodeRow> {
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

fn thought(index: u8) -> Slot {
    Slot {
        index,
        generation: 0,
    }
}

fn changed(r: &[u8; 512], slot: usize, x: u8) -> [u8; 512] {
    let mut b = *r;
    b[slot * SLOT + 3] ^= x;
    b
}

/// Removes the dataset on drop, so a failing assertion does not leave it behind.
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
        .join(format!("tgb5-durable-{}-{nanos}.lance", std::process::id()))
        .to_string_lossy()
        .into_owned()
}

/// The image rows in `batches`, keyed by W0 ordinal.
fn images(batches: &[lance::deps::arrow_array::RecordBatch]) -> BTreeMap<u64, Vec<u8>> {
    let mut out = BTreeMap::new();
    for b in batches {
        let col = |n: &str| b.column_by_name(n).unwrap().clone();
        let kind = col("kind");
        let kind = kind.as_any().downcast_ref::<UInt8Array>().unwrap();
        let row = col("row");
        let row = row.as_any().downcast_ref::<UInt64Array>().unwrap();
        let payload = col("payload");
        let payload = payload
            .as_any()
            .downcast_ref::<FixedSizeBinaryArray>()
            .unwrap();
        for i in 0..b.num_rows() {
            if kind.value(i) == KIND_IMAGE {
                out.insert(row.value(i), payload.value(i).to_vec());
            }
        }
    }
    out
}

/// The image rows version `at` added after version `since`, read through
/// Lance's version API only: check out both versions and scan the fragments
/// `at` holds and `since` does not. The store is append-only, so those are
/// exactly the rows `at` added. `since == 0` is the empty store.
async fn appended_images(path: &str, since: u64, at: u64) -> BTreeMap<u64, Vec<u8>> {
    let ds = Dataset::open(path).await.unwrap();
    let at_ds = ds.checkout_version(at).await.unwrap();
    let before: BTreeSet<u64> = if since == 0 {
        BTreeSet::new()
    } else {
        let s = ds.checkout_version(since).await.unwrap();
        s.fragments().iter().map(|f| f.id).collect()
    };
    let added: Vec<_> = at_ds
        .fragments()
        .iter()
        .filter(|f| !before.contains(&f.id))
        .cloned()
        .collect();
    if added.is_empty() {
        return BTreeMap::new();
    }
    let mut scan = at_ds.scan();
    scan.with_fragments(added);
    let batches: Vec<_> = scan
        .try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    images(&batches)
}

/// Lance's `delta()` "inserted rows" after `since`: the image rows on
/// success, or Lance's error text.
async fn delta_inserted_images(path: &str, since: u64) -> Result<BTreeMap<u64, Vec<u8>>, String> {
    let ds = Dataset::open(path).await.unwrap();
    let delta = ds
        .delta()
        .compared_against_version(since)
        .build()
        .map_err(|e| e.to_string())?;
    let batches: Vec<_> = delta
        .get_inserted_rows()
        .await
        .map_err(|e| e.to_string())?
        .try_collect()
        .await
        .map_err(|e| e.to_string())?;
    Ok(images(&batches))
}

/// FAILS IF: the image rows a landed version added, read from Lance's
/// versions, differ from the resident `diff(Main, thought)` taken before
/// landing; a row image differs from what the thought's checkout read; an
/// earlier cycle's rows leak into a later version's; or Lance's `delta()`
/// behaviour on this store changes.
#[test]
fn durable_diff_equals_what_lance_versions_hold() {
    let w0 = base(130);
    let alloc = AlphaAllocation::over(&w0);
    let mut tt = ThoughtTables::over(&alloc, 1);
    for i in 1..=2 {
        let t = tt.open_table().unwrap();
        tt.place(thought(i), Placement::Table(t)).unwrap();
    }
    // Disjoint rows, so thought 2 needs no rebase after thought 1 lands.
    for (t, r, s, x) in [
        (1, 2, 4, 0x11),
        (1, 99, 30, 0x12),
        (2, 7, 5, 0x21),
        (2, 64, 9, 0x22),
        (2, 129, 2, 0x23),
    ] {
        let row = changed(&row_bytes(&w0[r]), s, x);
        tt.write(thought(t), w0[r].key, 1, &row).unwrap();
    }
    // Written, then written back: no delta, nothing may land for row 40.
    tt.write(
        thought(2),
        w0[40].key,
        1,
        &changed(&row_bytes(&w0[40]), 3, 0x55),
    )
    .unwrap();
    tt.write(thought(2), w0[40].key, 1, &row_bytes(&w0[40]))
        .unwrap();

    // Resident reads, taken before anything lands.
    let expect = |tt: &ThoughtTables<'_>, t: u8| -> BTreeMap<u64, Vec<u8>> {
        let head = Head::Thought(thought(t));
        let c = tt.checkout(head).unwrap();
        tt.diff(Head::Main, head)
            .unwrap()
            .materialize_ordinals()
            .into_iter()
            .map(|o| (u64::from(o), c.read(w0[o as usize].key).unwrap().to_vec()))
            .collect()
    };
    let want1 = expect(&tt, 1);
    let want2 = expect(&tt, 2);
    assert_eq!(want1.keys().copied().collect::<Vec<_>>(), [2, 99]);
    assert_eq!(want2.keys().copied().collect::<Vec<_>>(), [7, 64, 129]);

    let store = Store(store_path());
    let path = store.0.clone();
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let mut w = LanceCycleWriter::open(path.clone()).await.unwrap();
        let mut versions = vec![w.head().0];
        for (cycle, t) in [(1u64, 1u8), (2, 2)] {
            let casts = tt
                .land(thought(t), CycleId(cycle), OWNER, cycle * 100)
                .unwrap();
            let frame = CycleFrame::new(CycleId(cycle), w.head());
            let outcome = persist_cycle(&mut w, frame, casts).await.unwrap();
            let CommitOutcome::Committed { version, .. } = outcome else {
                panic!("cycle {cycle}: {outcome:?}");
            };
            versions.push(version.0);
            // `land` keeps the thought until the writer settles (#2236).
            tt.discard(thought(t)).unwrap();
        }
        // `log` on main is the writer's timeline: one frame per landed cycle.
        assert_eq!(w.timeline().await.unwrap().len(), 2);

        let (v0, v1, v2) = (versions[0], versions[1], versions[2]);
        assert!(v0 < v1 && v1 < v2, "{versions:?}");
        let mut both = want1.clone();
        both.extend(want2.clone());
        assert_eq!(appended_images(&path, v1, v2).await, want2, "v1..v2");
        assert_eq!(appended_images(&path, v0, v1).await, want1, "v0..v1");
        assert_eq!(appended_images(&path, v0, v2).await, both, "v0..v2");

        // Lance's `delta()` cannot serve this store. It is created without
        // stable row ids. On lance 14.0.2 `delta()` answered anyway, wrongly
        // for later versions: every row reported `_row_created_at_version = 1`,
        // so v0..v2 returned `both` and v1..v2 returned nothing (measured
        // 2026-11-28). Lance 15.0.0 refuses instead (`InvalidInput`: "row
        // changes require stable row ids", `lance-15.0.0/src/dataset/delta.rs`
        // :574), from any base (measured 2026-12-02). Pinned: this fails when
        // the store gains stable row ids or Lance changes the refusal; then
        // v1..v2 should equal `want2`. The durable diff above, read from the
        // versions' fragments, is the path that works.
        for since in [v0, v1] {
            let got = delta_inserted_images(&path, since).await;
            assert!(
                got.as_ref().is_err_and(|e| e.contains("stable row ids")),
                "delta v{since}..v2: expected Lance 15's stable-row-id refusal, got {got:?}"
            );
        }
    });
}
