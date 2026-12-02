//! Probe: stable row ids ON vs OFF, no compaction, against the existing
//! sparse-write / merge-on-read path, on Lance 15.
//!
//! Identity is the NodeGuid, read in place as the 16-byte key facet at the
//! 512-byte image stride. The `row` column (the W0 ordinal) is a position and
//! is checked against that identity, never used as it. Lance's row id is
//! neither.
//!
//! Two stores receive the same three landed cycles through the one canonical
//! writer. Store OFF is created by the writer as in production; store ON is
//! created empty with `enable_stable_row_ids: true` first, and the writer
//! then appends to it unchanged. Cycle 3 rewrites a row cycle 1 already
//! landed, so merge-on-read has to pick the newer image.
//!
//! FAILS IF:
//! - merge-on-read at any version differs from the resident state the landed
//!   thoughts held, in either store;
//! - an image's key facet does not name the W0 row at its ordinal;
//! - the two stores' merge-on-read results differ;
//! - on the ON store, Lance's `delta()` inserted rows differ (by NodeGuid)
//!   from the fragment diff, or it reports any updated row;
//! - on the OFF store, `delta()` stops refusing;
//! - either disable (a swapped key facet, a wrong ordinal) goes unnoticed.
#![cfg(feature = "land")]

use std::collections::{BTreeMap, BTreeSet};

use futures::TryStreamExt;
use lance::Dataset;
use lance::dataset::{WriteMode, WriteParams};
use lance::deps::arrow_array::{
    Array, FixedSizeBinaryArray, RecordBatch, RecordBatchIterator, UInt8Array, UInt64Array,
};
use lance_graph::graph::cycle_sink::{LanceCycleWriter, cycle_store_schema};
use lance_graph_contract::alpha::AlphaAllocation;
use lance_graph_contract::canonical_node::{EdgeBlock, NodeGuid, NodeRow, TailVariant};
use lance_graph_planner::persist_sink::{CommitOutcome, CycleFrame, CycleId, persist_cycle};
use lance_graph_thought_git::slots::Slot;
use lance_graph_thought_git::spaces::{Placement, SLOT, ThoughtTables, row_bytes};

const OWNER: u32 = 7;
/// `cycle_sink::KIND_IMAGE` (private there; pinned by `durable_reads.rs` too).
const KIND_IMAGE: u8 = 2;
const STRIDE: usize = 512;
const KEY: usize = 16;

type Key = [u8; KEY];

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

/// The key facet of a W0 row, read from its canonical bytes.
fn key_of(r: &NodeRow) -> Key {
    row_bytes(r)[..KEY].try_into().unwrap()
}

struct Store(String);

impl Drop for Store {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn store_path(tag: &str) -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir()
        .join(format!("srid-{tag}-{}-{nanos}.lance", std::process::id()))
        .to_string_lossy()
        .into_owned()
}

/// Fold the image rows of `batches`, in the order they arrive (read order is
/// write order, EXO-511), into the latest image per NodeGuid. The key facet
/// is read in place from the payload buffer at the 512-byte stride; the
/// ordinal in `row` must name the W0 row carrying that same key.
fn merge_on_read(
    batches: &[RecordBatch],
    w0: &[NodeRow],
    into: &mut BTreeMap<Key, Vec<u8>>,
) -> Result<(), String> {
    for b in batches {
        let kind = b.column_by_name("kind").unwrap();
        let kind = kind.as_any().downcast_ref::<UInt8Array>().unwrap();
        let row = b.column_by_name("row").unwrap();
        let row = row.as_any().downcast_ref::<UInt64Array>().unwrap();
        let payload = b.column_by_name("payload").unwrap();
        let payload = payload
            .as_any()
            .downcast_ref::<FixedSizeBinaryArray>()
            .unwrap();
        assert_eq!(payload.value_length() as usize, STRIDE);
        assert_eq!(payload.offset(), 0);
        let bytes = payload.value_data();
        for i in 0..b.num_rows() {
            if kind.value(i) != KIND_IMAGE {
                continue;
            }
            let at = i * STRIDE;
            let key: Key = bytes[at..at + KEY].try_into().unwrap();
            let o = row.value(i) as usize;
            if o >= w0.len() || key_of(&w0[o]) != key {
                return Err(format!("image {i}: key facet does not name W0 ordinal {o}"));
            }
            into.insert(key, bytes[at..at + STRIDE].to_vec());
        }
    }
    Ok(())
}

async fn scan(
    ds: &Dataset,
    fragments: Option<Vec<lance::table::format::Fragment>>,
) -> Vec<RecordBatch> {
    let mut s = ds.scan();
    if let Some(f) = fragments {
        s.with_fragments(f);
    }
    s.try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap()
}

/// Merge-on-read of the whole store at version `v`.
async fn mor_at(path: &str, v: u64, w0: &[NodeRow]) -> BTreeMap<Key, Vec<u8>> {
    let ds = Dataset::open(path)
        .await
        .unwrap()
        .checkout_version(v)
        .await
        .unwrap();
    let mut out = BTreeMap::new();
    merge_on_read(&scan(&ds, None).await, w0, &mut out).unwrap();
    out
}

/// The images `at` added after `since`, by fragment diff, keyed by NodeGuid.
async fn fragment_diff(path: &str, since: u64, at: u64, w0: &[NodeRow]) -> BTreeMap<Key, Vec<u8>> {
    let ds = Dataset::open(path).await.unwrap();
    let at_ds = ds.checkout_version(at).await.unwrap();
    let before: BTreeSet<u64> = ds
        .checkout_version(since)
        .await
        .unwrap()
        .fragments()
        .iter()
        .map(|f| f.id)
        .collect();
    let added: Vec<_> = at_ds
        .fragments()
        .iter()
        .filter(|f| !before.contains(&f.id))
        .cloned()
        .collect();
    let mut out = BTreeMap::new();
    if !added.is_empty() {
        merge_on_read(&scan(&at_ds, Some(added)).await, w0, &mut out).unwrap();
    }
    out
}

/// Lance `delta()` since `since` up to head: (inserted images by NodeGuid,
/// number of updated rows), or Lance's error text.
async fn delta(
    path: &str,
    since: u64,
    w0: &[NodeRow],
) -> Result<(BTreeMap<Key, Vec<u8>>, usize), String> {
    let ds = Dataset::open(path).await.unwrap();
    let d = ds
        .delta()
        .compared_against_version(since)
        .build()
        .map_err(|e| e.to_string())?;
    let ins: Vec<RecordBatch> = d
        .get_inserted_rows()
        .await
        .map_err(|e| e.to_string())?
        .try_collect()
        .await
        .map_err(|e| e.to_string())?;
    let upd: Vec<RecordBatch> = d
        .get_updated_rows()
        .await
        .map_err(|e| e.to_string())?
        .try_collect()
        .await
        .map_err(|e| e.to_string())?;
    let mut out = BTreeMap::new();
    merge_on_read(&ins, w0, &mut out)?;
    Ok((out, upd.iter().map(RecordBatch::num_rows).sum()))
}

/// Land the three cycles into a store at `path`; returns the version before
/// the first landing and each landed version.
async fn land_all(
    path: &str,
    stable_row_ids: bool,
    w0: &[NodeRow],
    writes: &[(u8, usize, usize, u8)],
) -> Vec<u64> {
    if stable_row_ids {
        let empty = RecordBatchIterator::new(Vec::new(), cycle_store_schema());
        Dataset::write(
            empty,
            path,
            Some(WriteParams {
                mode: WriteMode::Create,
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    }
    let alloc = AlphaAllocation::over(w0);
    let mut tt = ThoughtTables::over(&alloc, 1);
    let mut w = LanceCycleWriter::open(path.to_string()).await.unwrap();
    let mut versions = vec![w.head().0];
    for (cycle, t) in [(1u64, 1u8), (2, 2), (3, 3)] {
        let table = tt.open_table().unwrap();
        tt.place(thought(t), Placement::Table(table)).unwrap();
        for &(_, r, s, x) in writes.iter().filter(|w| w.0 == t) {
            tt.write(thought(t), w0[r].key, 1, &changed(&row_bytes(&w0[r]), s, x))
                .unwrap();
        }
        let casts = tt
            .land(thought(t), CycleId(cycle), OWNER, cycle * 100)
            .unwrap();
        let frame = CycleFrame::new(CycleId(cycle), w.head());
        let CommitOutcome::Committed { version, .. } =
            persist_cycle(&mut w, frame, casts).await.unwrap()
        else {
            panic!("cycle {cycle} did not commit");
        };
        versions.push(version.0);
        tt.discard(thought(t)).unwrap();
    }
    versions
}

#[test]
fn stable_row_ids_add_nothing_to_nodeguid_merge_on_read() {
    let w0 = base(130);
    // (thought, W0 ordinal, slot, xor). Cycle 3 rewrites ordinal 2, which
    // cycle 1 landed, so merge-on-read must take the newer image.
    let writes: [(u8, usize, usize, u8); 6] = [
        (1, 2, 4, 0x11),
        (1, 99, 30, 0x12),
        (2, 7, 5, 0x21),
        (2, 64, 9, 0x22),
        (3, 2, 6, 0x31),
        (3, 129, 2, 0x32),
    ];
    // The resident state each version must read back: the last write per key.
    let expect = |through: u8| -> BTreeMap<Key, Vec<u8>> {
        let mut m = BTreeMap::new();
        for &(_, r, s, x) in writes.iter().filter(|w| w.0 <= through) {
            m.insert(key_of(&w0[r]), changed(&row_bytes(&w0[r]), s, x).to_vec());
        }
        m
    };

    let off = Store(store_path("off"));
    let on = Store(store_path("on"));
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let v_off = land_all(&off.0, false, &w0, &writes).await;
        let v_on = land_all(&on.0, true, &w0, &writes).await;

        for c in 1..=3u8 {
            let want = expect(c);
            let got_off = mor_at(&off.0, v_off[c as usize], &w0).await;
            let got_on = mor_at(&on.0, v_on[c as usize], &w0).await;
            assert_eq!(got_off, want, "OFF merge-on-read after cycle {c}");
            assert_eq!(got_on, want, "ON merge-on-read after cycle {c}");
        }
        // The newer image of ordinal 2 won, and the older one is still the
        // answer at the earlier version.
        let k2 = key_of(&w0[2]);
        assert_ne!(expect(1)[&k2], expect(3)[&k2]);

        // ON store: delta() now answers and equals the fragment diff.
        for (i, &since) in v_on.iter().enumerate().take(3) {
            let frag = fragment_diff(&on.0, since, v_on[3], &w0).await;
            let (ins, updated) = delta(&on.0, since, &w0)
                .await
                .unwrap_or_else(|e| panic!("ON delta since v{since}: {e}"));
            assert!(!frag.is_empty(), "vacuous: no images after index {i}");
            assert_eq!(
                ins, frag,
                "ON delta inserted vs fragment diff since index {i}"
            );
            assert_eq!(updated, 0, "append-only store reported updated rows");
        }
        // OFF store: still the refusal durable_reads.rs pins.
        let refused = delta(&off.0, v_off[1], &w0).await;
        assert!(
            refused
                .as_ref()
                .is_err_and(|e| e.contains("stable row ids")),
            "OFF delta: {refused:?}"
        );

        // Disables, over the real ON scan at head.
        let ds = Dataset::open(&on.0).await.unwrap();
        let batches = scan(&ds, None).await;
        let mut sink = BTreeMap::new();
        assert!(merge_on_read(&batches, &w0, &mut sink).is_ok());

        // (a) swap the key facets of two images.
        let swapped = mutate(&batches, |payload, rows, kinds| {
            let imgs: Vec<usize> = (0..kinds.len())
                .filter(|&i| kinds[i] == KIND_IMAGE)
                .collect();
            let (a, b) = (imgs[0] * STRIDE, imgs[1] * STRIDE);
            for k in 0..KEY {
                payload.swap(a + k, b + k);
            }
            let _ = rows;
        });
        assert!(
            merge_on_read(&swapped, &w0, &mut BTreeMap::new()).is_err(),
            "swapped facet passed"
        );

        // (b) right NodeGuid, wrong ordinal.
        let shifted = mutate(&batches, |_, rows, kinds| {
            let i = (0..kinds.len()).find(|&i| kinds[i] == KIND_IMAGE).unwrap();
            rows[i] = (rows[i] + 1) % 130;
        });
        assert!(
            merge_on_read(&shifted, &w0, &mut BTreeMap::new()).is_err(),
            "wrong ordinal passed"
        );
    });
}

/// A copy of the first batch holding images, with `f` applied to its payload
/// bytes, `row` values and `kind` values. Test-only disable construction.
fn mutate(
    batches: &[RecordBatch],
    f: impl FnOnce(&mut Vec<u8>, &mut Vec<u64>, &[u8]),
) -> Vec<RecordBatch> {
    let b = batches
        .iter()
        .find(|b| {
            let k = b.column_by_name("kind").unwrap();
            let k = k.as_any().downcast_ref::<UInt8Array>().unwrap();
            k.values().iter().filter(|&&v| v == KIND_IMAGE).count() >= 2
        })
        .expect("a batch with two images");
    let kinds: Vec<u8> = b
        .column_by_name("kind")
        .unwrap()
        .as_any()
        .downcast_ref::<UInt8Array>()
        .unwrap()
        .values()
        .to_vec();
    let mut rows: Vec<u64> = b
        .column_by_name("row")
        .unwrap()
        .as_any()
        .downcast_ref::<UInt64Array>()
        .unwrap()
        .values()
        .to_vec();
    let p = b.column_by_name("payload").unwrap();
    let p = p.as_any().downcast_ref::<FixedSizeBinaryArray>().unwrap();
    let mut bytes = p.value_data().to_vec();
    f(&mut bytes, &mut rows, &kinds);
    let payload =
        FixedSizeBinaryArray::try_new(STRIDE as i32, bytes.into(), p.nulls().cloned()).unwrap();
    let schema = b.schema();
    let cols = schema
        .fields()
        .iter()
        .map(|fld| match fld.name().as_str() {
            "row" => std::sync::Arc::new(UInt64Array::from(rows.clone())) as _,
            "payload" => std::sync::Arc::new(payload.clone()) as _,
            n => b.column_by_name(n).unwrap().clone(),
        })
        .collect();
    vec![RecordBatch::try_new(schema, cols).unwrap()]
}
