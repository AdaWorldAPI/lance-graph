//! SQL text in, Python values out.

use lance_graph_intake::Table;
use lance_graph_pg_row::sink::CellSink;
use lance_graph_sql_quack::{parse, Refusal};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyTuple};

use crate::{ask::literal, refused};

/// Columns as `(name, type)`, and the rows.
pub type Answer<'py> = (Vec<(String, String)>, Vec<Bound<'py, PyTuple>>);

/// Turns each cell into the Python value of its column's type.
struct Cells<'py> {
    py: Python<'py>,
    types: Vec<String>,
    row: Vec<Bound<'py, PyAny>>,
    rows: PyResult<Vec<Bound<'py, PyTuple>>>,
}

impl<'py> Cells<'py> {
    /// A `datetime.date` or `datetime.datetime`, as psycopg gives them.
    fn moment(&self, class: &str, text: &str) -> PyResult<Bound<'py, PyAny>> {
        let class = self.py.import("datetime")?.getattr(class)?;
        class.call_method1("fromisoformat", (text,))
    }

    fn value(&self, text: Option<&str>) -> PyResult<Bound<'py, PyAny>> {
        let Some(text) = text else {
            return Ok(self.py.None().into_bound(self.py));
        };
        Ok(match self.types[self.row.len()].as_str() {
            "boolean" => PyBool::new(self.py, text == "t").to_owned().into_any(),
            "smallint" | "integer" | "bigint" => {
                let n: i64 = text.parse()?;
                n.into_pyobject(self.py)?.into_any()
            }
            "date" => self.moment("date", text)?,
            ty if ty.starts_with("timestamp") => self.moment("datetime", text)?,
            _ => text.into_pyobject(self.py)?.into_any(),
        })
    }
}

impl CellSink for Cells<'_> {
    fn begin_row(&mut self) {
        self.row.clear();
    }

    fn cell(&mut self, text: Option<&str>) {
        match self.value(text) {
            Ok(v) => self.row.push(v),
            Err(e) => self.rows = Err(e),
        }
    }

    fn end_row(&mut self) {
        if let Ok(rows) = &mut self.rows {
            match PyTuple::new(self.py, self.row.drain(..)) {
                Ok(row) => rows.push(row),
                Err(e) => self.rows = Err(e),
            }
        }
    }
}

pub fn ask<'py>(
    py: Python<'py>,
    t: &Table,
    text: &str,
    params: &[Bound<'py, PyAny>],
) -> PyResult<Answer<'py>> {
    let refuse = |e: Refusal| match e {
        Refusal::Table(e) => refused(e),
        e => PyValueError::new_err(e.to_string()),
    };
    let params = params.iter().map(literal).collect::<PyResult<Vec<_>>>()?;
    let statement = parse(text, &params).map_err(refuse)?;
    let columns = statement.columns(t).map_err(refuse)?;
    let mut cells = Cells {
        py,
        types: columns.iter().map(|c| c.ty.clone()).collect(),
        row: Vec::new(),
        rows: Ok(Vec::new()),
    };
    statement.run(t, &mut cells).map_err(refuse)?;
    let named = columns.into_iter().map(|c| (c.name, c.ty)).collect();
    Ok((named, cells.rows?))
}
