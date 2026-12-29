//! SQL text over one live intake table, as PostgreSQL reads it.
//!
//! ```text
//! "SELECT ip, count(*) FROM signin WHERE ok = $1 GROUP BY ip"
//!   │ sqlparser                       text → syntax tree
//!   │ parse           (this crate)    → quack::bind::Draft + the select list
//!   │ Table::bind                     names and literals → numbers, once
//!   ▼
//! count_bound / count_by_bound / write_bound      the table's own answers
//! ```
//!
//! Nothing is evaluated here. A statement becomes the [`Draft`] a caller could
//! have written by hand, so a condition means what Quack says it means.
//!
//! | text | answered by |
//! |---|---|
//! | `SELECT *` or columns `FROM t [WHERE c]` | `Table::write_bound` |
//! | `SELECT count(*)` or `count(x) FROM t [WHERE c]` | `Table::count_bound` |
//! | `SELECT x, count(*) FROM t [WHERE c] GROUP BY x` | `Table::count_by_bound` |
//!
//! A condition is `= <> < <= > >=` between a column and a literal, a
//! parameter or a column, `[NOT] IN (list)`, `[NOT] BETWEEN`, `[NOT] LIKE`,
//! `IS [NOT] NULL`, a boolean column, and `AND`, `OR`, `NOT` over them.
//!
//! **Accepted means the same as in PostgreSQL.** The parser is more lenient
//! than PostgreSQL and knows more dialects, so the syntax tree is taken apart
//! field by field: a clause this crate does not know is a refusal by name, and
//! one a later parser adds does not compile. Two things follow PostgreSQL
//! where the parser does not: an unquoted name is folded to lower case, and a
//! word that is no column name there (`user`, `current_date`, …) is refused
//! unless quoted.

#![forbid(unsafe_code)]

mod lower;
mod run;

pub use lower::{parse, prepare};
pub use run::Column;

use lance_graph_intake::{IntakeRefusal, Table};
use lance_graph_quack::bind::{Draft, Literal};

/// Why a text was not answered.
#[derive(Debug, Clone, PartialEq)]
pub enum Refusal {
    /// The parser cannot read it.
    Syntax(String),
    /// Read, but outside of what is answered here. Names the part.
    Unsupported(String),
    /// `$n` without a value.
    MissingParameter(usize),
    /// The table refused: an unknown name, a literal of another type.
    Table(IntakeRefusal),
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Refusal::Syntax(e) => write!(f, "{e}"),
            Refusal::Unsupported(what) => write!(f, "not supported: {what}"),
            Refusal::MissingParameter(n) => write!(f, "no value for parameter ${n}"),
            Refusal::Table(e) => write!(f, "{e:?}"),
        }
    }
}

impl std::error::Error for Refusal {}

impl From<IntakeRefusal> for Refusal {
    fn from(e: IntakeRefusal) -> Self {
        Refusal::Table(e)
    }
}

/// One `SELECT`, still in names: [`Statement::run`] binds it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Statement {
    table: String,
    draft: Draft,
    output: Output,
}

/// One `SELECT` whose parameters have no values yet.
#[derive(Debug, Clone)]
pub struct Prepared {
    text: String,
    shape: Statement,
    parameters: Vec<Compared>,
}

/// A column and what it is tested against, when a parameter is among it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Compared {
    pub column: String,
    /// `Some(n)` for `$n`, `None` for a literal. More than one for `IN`,
    /// where columns in the list are left out.
    pub with: Vec<Option<usize>>,
}

impl Prepared {
    /// The table it asks, as PostgreSQL stores the name.
    pub fn table(&self) -> &str {
        &self.shape.table
    }

    /// The answer's columns.
    pub fn columns(&self, t: &Table) -> Result<Vec<Column>, Refusal> {
        self.shape.columns(t)
    }

    /// What the parameters are compared with, in text order.
    pub fn parameters(&self) -> &[Compared] {
        &self.parameters
    }

    /// The statement with `$1` as `params[0]`.
    pub fn statement(&self, params: &[Literal]) -> Result<Statement, Refusal> {
        parse(&self.text, params)
    }
}

impl Statement {
    /// The query without its select list.
    pub fn draft(&self) -> &Draft {
        &self.draft
    }
}

/// The select list.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Output {
    /// Columns of each kept row.
    Rows(Vec<Item>),
    /// The one count of the query, under each of these names.
    Count(Vec<String>),
    /// Per value of `key`: the value (`true`) or the count, by name.
    Groups {
        key: String,
        items: Vec<(String, bool)>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Item {
    /// `*`
    All,
    Column {
        column: String,
        name: String,
    },
}
