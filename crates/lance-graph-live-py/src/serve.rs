//! Live tables for PostgreSQL clients.

use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::lend::Shared;
use crate::Table;

struct Served(Vec<(String, Arc<Shared>)>);

impl lance_graph_pg_wire::Tables for Served {
    fn read(&self, name: &str, f: &mut dyn FnMut(&lance_graph_intake::Table)) -> bool {
        let found = self.0.iter().find(|(n, _)| n == name);
        found.map(|(_, t)| f(&t.read())).is_some()
    }
}

/// A PostgreSQL server over live tables, until `stop` or the end of `with`.
#[pyclass(module = "lance_graph_live")]
pub struct Server(lance_graph_pg_wire::Server);

/// Serve these tables to PostgreSQL clients of this machine. There is no
/// password, so an address that is not loopback is an `OSError`. Rows
/// appended or deleted meanwhile are seen by the next statement.
#[pyfunction]
#[pyo3(signature = (tables, *, host="127.0.0.1", port=0))]
pub fn serve(tables: Vec<PyRef<'_, Table>>, host: &str, port: u16) -> PyResult<Server> {
    let host: IpAddr = host.parse()?;
    let mut served: Vec<(String, Arc<Shared>)> = Vec::new();
    for t in tables {
        let name = t.shared.read().name().to_owned();
        if served.iter().any(|(n, _)| *n == name) {
            return Err(PyValueError::new_err(format!("table {name} twice")));
        }
        served.push((name, Arc::clone(&t.shared)));
    }
    let at = SocketAddr::new(host, port);
    let server = lance_graph_pg_wire::Server::start(at, Arc::new(Served(served)))?;
    Ok(Server(server))
}

#[pymethods]
impl Server {
    #[getter]
    fn port(&self) -> u16 {
        self.0.address().port()
    }

    /// Stop listening and hang up on every client.
    fn stop(&mut self, py: Python<'_>) {
        py.detach(|| self.0.stop());
    }

    fn __enter__(this: Bound<'_, Self>) -> Bound<'_, Self> {
        this
    }

    #[pyo3(signature = (*_error))]
    fn __exit__(&mut self, py: Python<'_>, _error: &Bound<'_, pyo3::types::PyTuple>) {
        self.stop(py);
    }
}
