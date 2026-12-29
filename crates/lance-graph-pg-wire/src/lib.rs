//! PostgreSQL's protocol over live intake tables, so that a PostgreSQL client
//! can ask them.
//!
//! ```text
//! client ── Query / Parse, Bind, Describe, Execute ──► session
//!                                                        │ lance-graph-sql-quack
//!                                                        ▼
//! client ◄── RowDescription, DataRow, CommandComplete ── the table's answer
//! ```
//!
//! What is answered, PostgreSQL 16 answers with the same messages; the tests
//! in `crates/lance-graph-live-py/tests/test_wire.py` send both the same
//! bytes. The rest is an error with a SQLSTATE, `0A000` for what PostgreSQL
//! has and this does not, and the session goes on.
//!
//! **Read only.** The statements are `SELECT` as `lance-graph-sql-quack` reads
//! it, and `BEGIN`, `COMMIT`, `ROLLBACK`, which clients send around it. Every
//! statement sees the table as it is when it runs, which is PostgreSQL's
//! default, READ COMMITTED; other isolation levels are refused.
//!
//! **Nobody is asked who they are.** There is no password and no TLS, so
//! [`Server::start`] refuses an address that is not loopback. Any user of the
//! same machine can read the tables it serves.
//!
//! A table is locked while an answer is written into memory, not while it is
//! sent: a slow client keeps nobody waiting, and a large answer is held once.
//!
//! Not here: cancelling (the client gets no key for it), `COPY`, `SET`,
//! `SHOW`, cursors in SQL, several statements in one text, the catalog
//! (`\d` in psql), and NULL as a parameter.

#![forbid(unsafe_code)]

mod message;
mod server;
mod session;
mod value;

pub use server::Server;
pub use session::session;

use lance_graph_intake::Table;

/// The tables a client can ask.
pub trait Tables: Send + Sync {
    /// Call `f` once with the table of this name, or return `false`.
    fn read(&self, name: &str, f: &mut dyn FnMut(&Table)) -> bool;
}
