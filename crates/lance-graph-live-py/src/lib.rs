//! A live intake table from Python (EXO-673, EXO-674, EXO-675).
//!
//! ```python
//! t = Table("signin", 0x2B0A0141, [("id", "integer"), ("ip", "text")], key="id")
//! t.append([[1, "ip-1"], [2, None]])
//! q = t.bind(col("ip") != "ip-9")
//! t.count(q)                    # folded to the number, no rows
//! numpy.asarray(t.lane("id"))   # the resident lane, not a copy
//! duckdb.sql("...")             # over t.arrow(live="live")
//! t.sql("SELECT ip, count(*) FROM signin GROUP BY ip")
//! with serve([t]) as server:    # for psql, psycopg, asyncpg, pg8000
//!     psycopg.connect(host="127.0.0.1", port=server.port, user="me")
//! ```
//!
//! Nothing is decided here: conditions are Quack's, answers are the table's,
//! and lanes are borrowed through the table's DT64 binding.

mod arrow;
mod ask;
mod lend;
mod serve;
mod text;

use std::sync::{Arc, MutexGuard};

use arrow_array::ffi_stream::FFI_ArrowArrayStream;
use arrow_array::RecordBatchIterator;
use lance_graph_contract::pg_row::{AbsentAs, LaneEncoding, PgType};
use lance_graph_intake::{BoundQuery, ColumnConfig, Datum, IntakeRefusal, ShapeConfig};
use lance_graph_mask_risc::LaneRef;
use lance_graph_pg_row::LiveSource;
use lance_graph_quack::bind::table;
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyBufferError, PyKeyError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyCapsule, PyDict, PyInt, PyString};

use ask::Condition;
use lend::{Buffer, Lease, Shared};

fn refused(e: IntakeRefusal) -> PyErr {
    match e {
        IntakeRefusal::UnknownColumn(c) => PyKeyError::new_err(c),
        e => PyValueError::new_err(format!("{e:?}")),
    }
}

/// Every lane of a table with its presence plane, and the live plane,
/// borrowed under one check of the table's binding.
struct Planes<'t> {
    rows: usize,
    columns: Vec<(LaneRef<'t>, &'t [u64])>,
    live: &'t [u64],
}

impl<'t> Planes<'t> {
    fn of(t: &'t lance_graph_intake::Table) -> Result<Planes<'t>, String> {
        let w = t.witness();
        let columns = w
            .binding
            .borrow_all_present_bound(w.store, w.frames, w.source)
            .and_then(|lanes| {
                lanes
                    .map(|lane| lane.map(|(_, values, present)| (values, present)))
                    .collect::<Result<Vec<_>, _>>()
            })
            .map_err(|e| format!("{e:?}"))?;
        let live = w
            .source
            .borrow_live(w.binding.selection())
            .ok_or("the table has no live plane")?;
        let rows = match columns.first() {
            Some((LaneRef::I32(v), _)) => v.len(),
            Some((LaneRef::U32(v), _)) => v.len(),
            _ => 0,
        };
        Ok(Planes {
            rows,
            columns,
            live,
        })
    }

    fn deleted(&self) -> usize {
        self.rows - ones(self.live)
    }
}

fn ones(plane: &[u64]) -> usize {
    plane.iter().map(|w| w.count_ones() as usize).sum()
}

/// A plane as bytes, bit `i` of the plane being bit `i % 8` of byte `i / 8`:
/// `numpy.unpackbits(..., bitorder="little")` and Arrow read it so.
#[cfg(target_endian = "little")]
fn bytes(plane: &[u64], rows: usize) -> &[u8] {
    // SAFETY: any `u64` is eight valid bytes, and `u8` has no alignment.
    let all = unsafe { std::slice::from_raw_parts(plane.as_ptr().cast::<u8>(), plane.len() * 8) };
    &all[..rows.div_ceil(8)]
}

/// A cell as Python holds it. `bool` before `int`: a Python `bool` is one.
fn datum<'a>(cell: &'a Bound<'_, PyAny>) -> PyResult<Option<Datum<'a>>> {
    if cell.is_none() {
        Ok(None)
    } else if let Ok(b) = cell.cast::<PyBool>() {
        Ok(Some(Datum::Bool(b.is_true())))
    } else if cell.is_instance_of::<PyInt>() {
        Ok(Some(Datum::Int(cell.extract()?)))
    } else if let Ok(s) = cell.cast::<PyString>() {
        // `extract` borrows from the object, which the row list holds.
        Ok(Some(Datum::Text(s.as_any().extract()?)))
    } else {
        Err(PyTypeError::new_err(
            "a cell is an int, a str, a bool or None",
        ))
    }
}

/// A table of rows held in lanes.
#[pyclass(frozen, module = "lance_graph_live")]
struct Table {
    shared: Arc<Shared>,
}

/// A condition bound to one table at one version of its data.
#[pyclass(frozen, module = "lance_graph_live")]
struct Query(BoundQuery);

/// One column's lane.
#[pyclass(frozen, module = "lance_graph_live")]
struct Lane {
    shared: Arc<Shared>,
    column: usize,
    encoding: LaneEncoding,
}

#[pymethods]
impl Table {
    /// `columns` are `(name, PostgreSQL type)`; `classid` names the class the
    /// table is registered under.
    #[new]
    #[pyo3(signature = (name, classid, columns, *, key))]
    fn new(
        name: &str,
        classid: u32,
        columns: Vec<(String, String)>,
        key: String,
    ) -> PyResult<Self> {
        let mut config = ShapeConfig {
            key: Some(key),
            ..ShapeConfig::default()
        };
        for (column, ty) in &columns {
            let ty = PgType::parse(ty).map_err(|e| PyValueError::new_err(format!("{e:?}")))?;
            let encoding = match ty {
                PgType::Bool => LaneEncoding::Bool,
                PgType::Text | PgType::Varchar(_) => LaneEncoding::TextCode,
                PgType::Int2 | PgType::Int4 | PgType::Int8 => LaneEncoding::Signed,
                PgType::Timestamp(_) => LaneEncoding::EpochSeconds,
                PgType::Date => LaneEncoding::EpochDays,
            };
            let declared = ColumnConfig {
                ty: Some(ty),
                encoding: Some(encoding),
                absent: Some(AbsentAs::Null),
            };
            if config.columns.insert(column.clone(), declared).is_some() {
                return Err(PyValueError::new_err(format!("column {column} twice")));
            }
        }
        let names: Vec<&str> = columns.iter().map(|(n, _)| n.as_str()).collect();
        let empty = lance_graph_intake::Table::from_rows(name, classid, &names, &[], &config);
        Ok(Table {
            shared: Shared::new(empty.map_err(refused)?),
        })
    }

    /// Append rows, all or none. `BufferError` while a lane is borrowed.
    fn append(&self, rows: Vec<Vec<Bound<'_, PyAny>>>) -> PyResult<usize> {
        let cells = rows
            .iter()
            .map(|row| row.iter().map(datum).collect())
            .collect::<PyResult<Vec<Vec<_>>>>()?;
        let mut t = self.shared.change()?;
        Ok(t.append_values(&cells).map_err(refused)?.rows)
    }

    /// Delete the row with this key. `BufferError` while a lane is borrowed.
    fn delete(&self, key: i64) -> PyResult<()> {
        self.shared
            .change()?
            .delete_key(key as u64)
            .map_err(refused)
    }

    /// Live rows.
    fn __len__(&self) -> usize {
        self.shared.read().len()
    }

    #[getter]
    fn columns(&self) -> Vec<(String, String)> {
        let t = self.shared.read();
        let named = t.shape().iter();
        named.map(|c| (c.name.clone(), c.col.ty.gdesc())).collect()
    }

    /// Bind a condition (all rows without one). The query is refused after
    /// the next append or delete; bind again.
    #[pyo3(signature = (condition=None))]
    fn bind(&self, condition: Option<&Condition>) -> PyResult<Query> {
        let t = self.shared.read();
        let mut draft = table(t.name());
        if let Some(c) = condition {
            draft = draft.where_(c.0.clone());
        }
        t.bind(&draft).map(Query).map_err(refused)
    }

    /// `COUNT(*)`, folded to the number.
    fn count(&self, query: &Query) -> PyResult<usize> {
        self.shared.read().count_bound(&query.0).map_err(refused)
    }

    /// Ask in SQL text: `(columns, rows)`, columns as `(name, type)` and rows
    /// as tuples, in no promised order. `$1` is `params[0]`. What is answered
    /// means what it means in PostgreSQL; the rest is a `ValueError`.
    #[pyo3(signature = (text, params=Vec::new()))]
    fn sql<'py>(
        &self,
        py: Python<'py>,
        text: &str,
        params: Vec<Bound<'py, PyAny>>,
    ) -> PyResult<text::Answer<'py>> {
        text::ask(py, &self.shared.read(), text, &params)
    }

    /// Positions of the rows, ascending: an index into any lane.
    fn positions(&self, query: &Query) -> PyResult<Buffer> {
        let found = self.shared.read().positions_bound(&query.0);
        found.map(Buffer::owned).map_err(refused)
    }

    /// How many slots `count_by` fills for a text column.
    fn group_slots(&self, column: &str) -> PyResult<usize> {
        self.shared
            .read()
            .group_slots(column)
            .ok_or_else(|| PyKeyError::new_err(column.to_owned()))
    }

    /// `COUNT(*)` per value of a text column, into the caller's `int64`
    /// memory (a NumPy array, a tensor's array): `out[code]`, and `out[0]`
    /// for the rows without a value.
    fn count_by(&self, column: &str, query: &Query, out: &Bound<'_, PyAny>) -> PyResult<()> {
        let py = out.py();
        let view = PyBuffer::<i64>::get(out)?;
        if view.readonly() || !view.is_c_contiguous() {
            return Err(PyBufferError::new_err(
                "out must be writable and contiguous",
            ));
        }
        let mut counts = vec![0i64; view.item_count()];
        self.shared
            .read()
            .count_by_bound(column, &query.0, &mut counts)
            .map_err(refused)?;
        view.copy_from_slice(py, &counts)
    }

    /// The text a code of `column` stands for; `None` for 0 and unknown ones.
    fn text(&self, column: &str, code: u32) -> Option<String> {
        self.shared.read().code_key(column, code)
    }

    fn lane(&self, column: &str) -> PyResult<Lane> {
        let t = self.shared.read();
        let at = t.shape().iter().position(|c| c.name == column);
        let column = at.ok_or_else(|| PyKeyError::new_err(column.to_owned()))?;
        Ok(Lane {
            shared: Arc::clone(&self.shared),
            column,
            encoding: t.shape()[column].col.encoding,
        })
    }

    /// The table for an Arrow reader. With deleted rows, `live` must name a
    /// boolean column that says which rows still count.
    #[pyo3(signature = (*, live=None))]
    fn arrow(&self, live: Option<String>) -> PyResult<ArrowTable> {
        let t = self.shared.read();
        let batch = arrow::batch(&self.shared, &t, live.as_deref());
        batch.map(ArrowTable).map_err(PyBufferError::new_err)
    }
}

#[pymethods]
impl Lane {
    /// The values as stored: codes for a text column, 0 where there is none.
    #[getter]
    fn values(&self) -> PyResult<Buffer> {
        self.lend(|planes, lease| Buffer::of(&planes.columns[self.column].0, lease))
    }

    /// One bit per row, lowest first: whether the row has a value.
    #[getter]
    fn present(&self) -> PyResult<Buffer> {
        self.lend(|planes, lease| {
            let plane = bytes(planes.columns[self.column].1, planes.rows);
            Ok(Buffer::lent(plane, lease))
        })
    }

    /// One bit per row, lowest first: whether the row is not deleted.
    #[getter]
    fn live(&self) -> PyResult<Buffer> {
        self.lend(|planes, lease| Ok(Buffer::lent(bytes(planes.live, planes.rows), lease)))
    }

    /// `numpy.asarray(lane)`, only when the bare values say everything: NumPy
    /// has no place for a missing value, a deleted row or a code's text.
    #[pyo3(signature = (dtype=None, copy=None))]
    fn __array__<'py>(
        &self,
        py: Python<'py>,
        dtype: Option<Bound<'py, PyAny>>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if !matches!(self.encoding, LaneEncoding::Signed | LaneEncoding::Unsigned) {
            return Err(PyBufferError::new_err(format!(
                "the lane holds {:?}, not the column's values; take .values",
                self.encoding
            )));
        }
        let t = self.shared.read();
        let planes = Planes::of(&t).map_err(PyBufferError::new_err)?;
        let missing = planes.rows - ones(planes.columns[self.column].1);
        let deleted = planes.deleted();
        // Taken under the lock the planes were counted under.
        let values = Buffer::of(&planes.columns[self.column].0, Lease::new(&self.shared, &t))?;
        drop(t);
        if missing + deleted > 0 {
            return Err(PyBufferError::new_err(format!(
                "{missing} rows have no value and {deleted} are deleted; \
                 take .values with .present and .live"
            )));
        }
        let kw = PyDict::new(py);
        kw.set_item("dtype", dtype)?;
        kw.set_item("copy", copy)?;
        let values = Bound::new(py, values)?;
        py.import("numpy")?
            .call_method("asarray", (values,), Some(&kw))
    }
}

impl Lane {
    fn lend(&self, f: impl FnOnce(&Planes<'_>, Lease) -> PyResult<Buffer>) -> PyResult<Buffer> {
        let t: MutexGuard<'_, _> = self.shared.read();
        let planes = Planes::of(&t).map_err(PyBufferError::new_err)?;
        f(&planes, Lease::new(&self.shared, &t))
    }
}

/// A table lent to an Arrow reader (the Arrow PyCapsule interface).
#[pyclass(frozen, module = "lance_graph_live")]
struct ArrowTable(arrow_array::RecordBatch);

#[pymethods]
impl ArrowTable {
    #[pyo3(signature = (requested_schema=None))]
    fn __arrow_c_stream__<'py>(
        &self,
        py: Python<'py>,
        requested_schema: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        // The interface lets a producer ignore a requested schema.
        let _ = requested_schema;
        let one = RecordBatchIterator::new([Ok(self.0.clone())], self.0.schema());
        let stream = FFI_ArrowArrayStream::new(Box::new(one));
        PyCapsule::new_with_value(py, stream, c"arrow_array_stream")
    }
}

#[pymodule]
fn lance_graph_live(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Table>()?;
    m.add_class::<Query>()?;
    m.add_class::<Lane>()?;
    m.add_class::<Buffer>()?;
    m.add_class::<ArrowTable>()?;
    m.add_class::<ask::ColName>()?;
    m.add_class::<Condition>()?;
    m.add_class::<serve::Server>()?;
    m.add_function(wrap_pyfunction!(ask::col, m)?)?;
    m.add_function(wrap_pyfunction!(serve::serve, m)?)?;
    Ok(())
}
