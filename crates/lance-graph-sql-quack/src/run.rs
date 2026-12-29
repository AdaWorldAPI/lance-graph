//! A statement asked of a table. Every answer is one call of the table's.

use lance_graph_intake::{BoundQuery, IntakeRefusal, Table};
use lance_graph_pg_row::sink::CellSink;

use crate::{Item, Output, Refusal, Statement};

/// PostgreSQL's MaxTupleAttributeNumber: the most entries of a select list.
const WIDEST: usize = 1664;

/// A column of the answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Column {
    pub name: String,
    /// As PostgreSQL's `format_type` spells it.
    pub ty: String,
}

impl Statement {
    /// The answer's columns, known before anything runs.
    pub fn columns(&self, t: &Table) -> Result<Vec<Column>, Refusal> {
        self.narrow(t)?;
        let of = |k: usize, name: &str| Column {
            name: name.to_owned(),
            ty: t.shape()[k].col.ty.gdesc(),
        };
        let count = |name: &String| Column {
            name: name.clone(),
            ty: "bigint".to_owned(),
        };
        Ok(match &self.output {
            Output::Rows(items) => picks(t, items)?
                .into_iter()
                .map(|(k, name)| of(k, name))
                .collect(),
            Output::Count(names) => names.iter().map(count).collect(),
            Output::Groups { key, items } => {
                let k = index(t, key)?;
                items
                    .iter()
                    .map(|(name, is_key)| if *is_key { of(k, name) } else { count(name) })
                    .collect()
            }
        })
    }

    /// Counted with every `*` written out, before anything is made of it.
    fn narrow(&self, t: &Table) -> Result<(), Refusal> {
        let entries: usize = match &self.output {
            Output::Rows(items) => {
                let of = |i: &Item| match i {
                    Item::All => t.shape().len(),
                    Item::Column { .. } => 1,
                };
                items.iter().map(of).sum()
            }
            Output::Count(names) => names.len(),
            // PostgreSQL adds a key that is not shown to the list.
            Output::Groups { items, .. } => {
                items.len() + usize::from(!items.iter().any(|(_, is_key)| *is_key))
            }
        };
        if entries > WIDEST {
            let why = format!("more than {WIDEST} columns in an answer");
            return Err(Refusal::Unsupported(why));
        }
        Ok(())
    }

    /// Whether `t` answers this statement. Reads no row.
    pub fn check(&self, t: &Table) -> Result<(), Refusal> {
        self.columns(t)?;
        self.bind(t).map(|_| ())
    }

    fn bind(&self, t: &Table) -> Result<(BoundQuery, usize), Refusal> {
        self.narrow(t)?;
        let q = t.bind(&self.draft)?;
        let slots = match &self.output {
            Output::Groups { key, .. } => {
                index(t, key)?;
                t.group_slots(key)
                    .ok_or_else(|| IntakeRefusal::GroupKey(key.clone()))?
            }
            _ => 0,
        };
        Ok((q, slots))
    }

    /// Bind the statement and write its answer into `sink`, cells as
    /// PostgreSQL prints them. Returns the rows written. Rows come in no
    /// promised order.
    ///
    /// Names and literals are refused before anything is written.
    pub fn run(&self, t: &Table, sink: &mut impl CellSink) -> Result<usize, Refusal> {
        let (q, slots) = self.bind(t)?;
        match &self.output {
            Output::Rows(items) => {
                let picks = picks(t, items)?.into_iter().map(|(k, _)| k).collect();
                let mut picked = Picked {
                    picks,
                    cells: vec![(false, String::new()); t.shape().len()],
                    at: 0,
                    sink,
                };
                Ok(t.write_bound(&q, &mut picked)?)
            }
            Output::Count(names) => {
                let n = t.count_bound(&q)?.to_string();
                sink.begin_row();
                names.iter().for_each(|_| sink.cell(Some(&n)));
                sink.end_row();
                Ok(1)
            }
            Output::Groups { key, items } => {
                let mut counts = vec![0i64; slots];
                t.count_by_bound(key, &q, &mut counts)?;
                let mut rows = 0;
                for (code, n) in counts.iter().enumerate().filter(|(_, n)| **n > 0) {
                    let (value, n) = (t.group_key_text(key, code as u32), n.to_string());
                    sink.begin_row();
                    for (_, is_key) in items {
                        sink.cell(if *is_key { value.as_deref() } else { Some(&n) });
                    }
                    sink.end_row();
                    rows += 1;
                }
                Ok(rows)
            }
        }
    }
}

fn index(t: &Table, column: &str) -> Result<usize, Refusal> {
    let at = t.shape().iter().position(|c| c.name == column);
    at.ok_or_else(|| IntakeRefusal::UnknownColumn(column.to_owned()).into())
}

/// The select list as column numbers with their names.
fn picks<'s>(t: &'s Table, items: &'s [Item]) -> Result<Vec<(usize, &'s str)>, Refusal> {
    let mut picks = Vec::new();
    for item in items {
        match item {
            Item::All => {
                let all = t.shape().iter().enumerate();
                picks.extend(all.map(|(k, c)| (k, c.name.as_str())));
            }
            Item::Column { column, name } => picks.push((index(t, column)?, name)),
        }
    }
    Ok(picks)
}

/// Passes on the picked cells of each row, in the picked order. One buffer
/// per column, reused from row to row.
struct Picked<'a, S> {
    picks: Vec<usize>,
    cells: Vec<(bool, String)>,
    at: usize,
    sink: &'a mut S,
}

impl<S: CellSink> CellSink for Picked<'_, S> {
    fn begin_row(&mut self) {
        self.at = 0;
    }

    fn cell(&mut self, text: Option<&str>) {
        let (present, cell) = &mut self.cells[self.at];
        *present = text.is_some();
        cell.clear();
        cell.push_str(text.unwrap_or_default());
        self.at += 1;
    }

    fn end_row(&mut self) {
        self.sink.begin_row();
        for &k in &self.picks {
            let (present, cell) = &self.cells[k];
            self.sink.cell(present.then_some(cell));
        }
        self.sink.end_row();
    }
}
