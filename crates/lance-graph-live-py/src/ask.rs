//! Conditions as Python writes them: `(col("ms") > 100) & ~col("ip").like("ip-1%")`.
//! Each operator builds one `lance_graph_quack::bind::Predicate`; what it
//! means is decided there, not here.

use lance_graph_quack::bind::{Literal, Op, Predicate};
use pyo3::basic::CompareOp;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyInt, PyString};

/// A column, by name.
#[pyclass(frozen, name = "Col", module = "lance_graph_live")]
pub struct ColName(String);

/// A condition over a table's columns.
#[pyclass(frozen, module = "lance_graph_live")]
pub struct Condition(pub Predicate);

/// `bool` before `int`: a Python `bool` is an `int`.
fn literal(value: &Bound<'_, PyAny>) -> PyResult<Literal> {
    if let Ok(b) = value.cast::<PyBool>() {
        Ok(Literal::Bool(b.is_true()))
    } else if value.is_instance_of::<PyInt>() {
        Ok(Literal::Int(value.extract()?))
    } else if let Ok(s) = value.cast::<PyString>() {
        Ok(Literal::Text(s.extract()?))
    } else if value.is_none() {
        Err(PyTypeError::new_err(
            "a comparison with None is never true; use is_null()",
        ))
    } else {
        Err(PyTypeError::new_err("compare with an int, a str or a bool"))
    }
}

#[pyfunction]
pub fn col(name: String) -> ColName {
    ColName(name)
}

#[pymethods]
impl ColName {
    fn __richcmp__(&self, other: &Bound<'_, PyAny>, op: CompareOp) -> PyResult<Condition> {
        let op = match op {
            CompareOp::Eq => Op::Eq,
            CompareOp::Ne => Op::Ne,
            CompareOp::Lt => Op::Lt,
            CompareOp::Le => Op::Le,
            CompareOp::Gt => Op::Gt,
            CompareOp::Ge => Op::Ge,
        };
        Ok(Condition(match other.cast::<ColName>() {
            Ok(other) => Predicate::cmp_field(&self.0, op, &other.get().0),
            Err(_) => Predicate::cmp(&self.0, op, literal(other)?),
        }))
    }

    fn like(&self, pattern: &str) -> Condition {
        Condition(Predicate::cmp(&self.0, Op::Like, pattern))
    }

    fn is_null(&self) -> Condition {
        Condition(Predicate::is_null(&self.0))
    }

    fn is_not_null(&self) -> Condition {
        Condition(Predicate::is_not_null(&self.0))
    }

    /// `IN (values)`. SQL has no empty list, and a NULL in it makes `NOT IN`
    /// never true; both are refused.
    fn isin(&self, values: Vec<Bound<'_, PyAny>>) -> PyResult<Condition> {
        let mut any: Option<Predicate> = None;
        for v in &values {
            let one = Predicate::cmp(&self.0, Op::Eq, literal(v)?);
            any = Some(match any {
                Some(p) => p.or(one),
                None => one,
            });
        }
        any.map(Condition)
            .ok_or_else(|| PyValueError::new_err("isin needs at least one value"))
    }
}

#[pymethods]
impl Condition {
    fn __and__(&self, other: &Condition) -> Condition {
        Condition(self.0.clone().and(other.0.clone()))
    }
    fn __or__(&self, other: &Condition) -> Condition {
        Condition(self.0.clone().or(other.0.clone()))
    }
    fn __invert__(&self) -> Condition {
        Condition(self.0.clone().negate())
    }
    /// `a and b` would drop a side without a word.
    fn __bool__(&self) -> PyResult<bool> {
        Err(PyTypeError::new_err(
            "a condition has no truth value; combine with &, | and ~",
        ))
    }
}
