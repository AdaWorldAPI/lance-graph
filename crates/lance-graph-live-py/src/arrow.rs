//! The whole table as one Arrow batch, for any reader of Arrow's C stream
//! (DuckDB, DataFusion, pyarrow). An integer lane is an `int32` array, a text
//! lane the keys of a dictionary array, a presence plane an Arrow validity
//! bitmap, and the live plane a boolean column: each is the table's own
//! memory. Copied are only boolean columns (one bit per row) and the distinct
//! strings of a text column.

use std::ptr::NonNull;
use std::sync::{Arc, MutexGuard};

use arrow_array::types::UInt32Type;
use arrow_array::{
    ArrayRef, BooleanArray, DictionaryArray, Int32Array, RecordBatch, StringArray, UInt32Array,
};
use arrow_buffer::{BooleanBuffer, Buffer, NullBuffer, ScalarBuffer};
use arrow_schema::{ArrowError, Field, Schema};
use lance_graph_contract::pg_row::LaneEncoding;
use lance_graph_intake::Table;
use lance_graph_mask_risc::LaneRef;

use crate::lend::{Lease, Shared};
use crate::Planes;

/// `data` as an Arrow buffer that holds a lease instead of a copy.
fn lent<T>(shared: &Arc<Shared>, held: &MutexGuard<'_, Table>, data: &[T]) -> Buffer {
    let lease = Arc::new(Lease::new(shared, held));
    // SAFETY: `data` is memory of the locked table. It neither moves nor
    // changes while the lease lives, and Arrow drops the lease with the last
    // reference to the buffer.
    unsafe {
        Buffer::from_custom_allocation(
            NonNull::from(data).cast(),
            std::mem::size_of_val(data),
            lease,
        )
    }
}

pub fn batch(
    shared: &Arc<Shared>,
    held: &MutexGuard<'_, Table>,
    live_as: Option<&str>,
) -> Result<RecordBatch, String> {
    let planes = Planes::of(held)?;
    let n = planes.rows;
    let bits = |words: &[u64]| BooleanBuffer::new(lent(shared, held, words), 0, n);
    let arrow = |e: ArrowError| e.to_string();
    let mut fields = Vec::new();
    let mut arrays: Vec<ArrayRef> = Vec::new();
    for (k, column) in held.shape().iter().enumerate() {
        let (lane, present) = planes.columns[k];
        let nulls = Some(NullBuffer::new(bits(present))).filter(|b| b.null_count() > 0);
        let array: ArrayRef = match (column.col.encoding, lane) {
            (LaneEncoding::Signed, LaneRef::I32(v)) => Arc::new(Int32Array::new(
                ScalarBuffer::new(lent(shared, held, v), 0, n),
                nulls,
            )),
            (LaneEncoding::Unsigned, LaneRef::U32(v)) => Arc::new(UInt32Array::new(
                ScalarBuffer::new(lent(shared, held, v), 0, n),
                nulls,
            )),
            (LaneEncoding::Bool, LaneRef::U32(v)) => Arc::new(BooleanArray::new(
                BooleanBuffer::collect_bool(n, |i| v[i] != 0),
                nulls,
            )),
            (LaneEncoding::TextCode, LaneRef::U32(v)) => {
                let slots = held.group_slots(&column.name).unwrap_or(0) as u32;
                // Code 0 is absence: a slot no valid key names.
                let values: StringArray = (0..slots)
                    .map(|code| held.code_key(&column.name, code).or(Some(String::new())))
                    .collect();
                let keys = UInt32Array::new(ScalarBuffer::new(lent(shared, held, v), 0, n), nulls);
                Arc::new(
                    DictionaryArray::<UInt32Type>::try_new(keys, Arc::new(values))
                        .map_err(arrow)?,
                )
            }
            (other, _) => {
                return Err(format!(
                    "column {} is held as {other:?}, which has no Arrow form here",
                    column.name
                ))
            }
        };
        fields.push(Field::new(&column.name, array.data_type().clone(), true));
        arrays.push(array);
    }
    match live_as {
        Some(name) if held.shape().iter().any(|c| c.name == name) => {
            return Err(format!("the table already has a column {name}"));
        }
        Some(name) => {
            let array: ArrayRef = Arc::new(BooleanArray::new(bits(planes.live), None));
            fields.push(Field::new(name, array.data_type().clone(), false));
            arrays.push(array);
        }
        None if planes.deleted() > 0 => {
            return Err(format!(
                "{} rows are deleted; name a column for the live rows: arrow(live=\"live\")",
                planes.deleted()
            ));
        }
        None => {}
    }
    RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays).map_err(arrow)
}
