//! Probe: on Lance 15, a stable row id follows the #2160 position law.
//!
//! One table is one 64k identity space. Its W0 image is written once, in
//! position order, into a store created with stable row ids. Lance then
//! numbers each row with exactly its position, so Lance's own row id is the
//! identity law over the position (`contract::lane_law`), read where the
//! position is. Nothing maps one to the other.
//!
//! FAILS IF: any W0 row's stable row id differs from its position, or the
//! disable `PROBE_DISABLE=genesis_order` (W0 written in reverse) goes
//! unnoticed.

use futures::TryStreamExt;
use lance::Dataset;
use lance::dataset::{WriteMode, WriteParams};
use lance::deps::arrow_array::{Array, RecordBatch, RecordBatchIterator, UInt64Array};
use lance::deps::arrow_schema::{DataType, Field, Schema};
use lance_graph_contract::lane_law::LawProgram;
use std::sync::Arc;

const N: u64 = 1 << 16;

fn disabled(guard: &str) -> bool {
    let on = std::env::var("PROBE_DISABLE").as_deref() == Ok(guard);
    if on {
        eprintln!("DISABLE {guard} APPLIED");
    }
    on
}

/// Removes the store on drop, so a panicking assertion (the disable run)
/// cleans up too. Declared before the runtime, so it drops after it.
struct Scratch(std::path::PathBuf);
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn w0_stable_row_id_is_its_position() {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let dir = Scratch(std::env::temp_dir().join(format!(
        "stable_row_id_law_{}_{nanos}",
        std::process::id()
    )));
    let path = dir.0.to_string_lossy().into_owned();
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "row",
            DataType::UInt64,
            false,
        )]));
        let mut w0: Vec<u64> = (0..N).collect();
        if disabled("genesis_order") {
            w0.reverse();
        }
        let batch =
            RecordBatch::try_new(schema.clone(), vec![Arc::new(UInt64Array::from(w0))]).unwrap();
        let ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            &path,
            Some(WriteParams {
                mode: WriteMode::Create,
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .expect("write");
        assert!(ds.manifest().uses_stable_row_ids());

        let mut scan = ds.scan();
        scan.project(&["row"]).unwrap().with_row_id();
        let batches: Vec<RecordBatch> = scan
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let law = LawProgram::identity(0);
        let (mut seen, mut off_law) = (0u64, 0u64);
        for b in &batches {
            let col = |name: &str| {
                b.column_by_name(name)
                    .unwrap()
                    .as_any()
                    .downcast_ref::<UInt64Array>()
                    .unwrap()
                    .clone()
            };
            let (row, rid) = (col("row"), col("_rowid"));
            for i in 0..b.num_rows() {
                let pos = u32::try_from(row.value(i)).expect("a 64k position");
                let by_law = u64::from(law.apply(pos).expect("in modulus"));
                off_law += u64::from(rid.value(i) != by_law);
                seen += 1;
            }
        }
        assert_eq!(seen, N, "every W0 row read");
        assert_eq!(off_law, 0, "a W0 row's stable row id is not its position");
    });
}
