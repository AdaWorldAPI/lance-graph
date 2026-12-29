//! Generated queries over one live intake table, answered by Quack and by
//! PostgreSQL, compared as bags. What Quack refuses is listed by name, so the
//! run shows coverage as well as parity.
//!
//! The table holds sign-in events: more than 256 users and IPs, NULL in every
//! column but the key, repeated events, `''` beside NULL, upper and lower case,
//! `%` and `_` inside values. It is built, appended to, and has rows deleted
//! before any question is asked. A second relation `f` lists flagged IPs as a
//! bag, some of them twice or three times, with a NULL among them.
//!
//! ```text
//! PGHOST=<socket dir> PGUSER=<user> PGDATABASE=postgres \
//!   cargo run --release -p lance-graph-intake --example event_rows_parity -- <new-out-dir> [rows] [cases] [seed]
//! ```
//!
//! It exits 1 on any difference. Without a server it prints `SKIP` and exits
//! 0: a SKIP is not a pass. `<new-out-dir>` receives the rows, the cases with
//! PostgreSQL's answers, and the times of a fixed set of queries;
//! `event_rows_engines.py` gives the same to DuckDB, DataFusion and
//! OpenObserve. `EVENT_ROWS_BREAK=bag|null|dead|unknown` answers wrongly on
//! purpose (repeats dropped, NULL kept, deleted rows kept, a comparison with a
//! value the column never held FALSE even for NULL); each must be caught.
//!
//! Every case is answered through one bound predicate. Where the numeric
//! `Filter` can spell it too, `count_where` and `count_by` must agree.

use std::alloc::{GlobalAlloc, Layout, System};
use std::fmt::Write as _;
use std::process::ExitCode;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use lance_graph_contract::pg_row::{AbsentAs, LaneEncoding, PgType};

use lance_graph_intake::{BoundQuery, ColumnConfig, IntakeRefusal, ShapeConfig, Table};
use lance_graph_quack::bind::{table, BindError, Op, Predicate};
use lance_graph_quack::{Cmp, Col, Filter};
use pg_parity_harness::{check, text, Answer, Case, Cell, Order, Pg, Refusal, Report, Row, Rows};

/// Counts what each benchmarked query allocates.
struct Counting;
static ALLOCS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);
// SAFETY: every call goes to `System` unchanged; the counters allocate nothing.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        BYTES.fetch_add(layout.size() as u64, Relaxed);
        System.alloc(layout)
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        BYTES.fetch_add(layout.size() as u64, Relaxed);
        System.alloc_zeroed(layout)
    }
    unsafe fn realloc(&self, at: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        BYTES.fetch_add(size as u64, Relaxed);
        System.realloc(at, layout, size)
    }
    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        System.dealloc(at, layout);
    }
}
#[global_allocator]
static COUNTING: Counting = Counting;

const COLUMNS: [&str; 7] = ["id", "usr", "ip", "app", "code", "ms", "ok"];
const TEXTS: [&str; 3] = ["usr", "ip", "app"];
const APPS: [&str; 9] = [
    "mail",
    "Mail",
    "",
    "a%b",
    "a_b",
    "axb",
    "o'neil",
    "\u{fc}ber",
    "crm",
];
const USERS: u64 = 1_000;
const IPS: u64 = 700;

/// xorshift64, so a run repeats from its seed.
struct Rng(u64);
impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
    fn one_in(&mut self, n: u64) -> bool {
        self.below(n) == 0
    }
    fn of<T: Copy>(&mut self, from: &[T]) -> T {
        from[self.below(from.len() as u64) as usize]
    }
}

fn events(rng: &mut Rng, rows: usize) -> Vec<Row> {
    let mut out: Vec<Row> = Vec::with_capacity(rows);
    for i in 0..rows {
        let mut row = if i > 0 && rng.one_in(10) {
            out[i - 1].clone()
        } else {
            let some = |rng: &mut Rng, v: String| (!rng.one_in(20)).then_some(v);
            let u = format!("user{}", rng.below(USERS));
            let p = format!("ip-{}", rng.below(IPS));
            let a = rng.of(&APPS).to_owned();
            let c = rng.of(&[0i32, 0, 0, 50126, 50053, -1, i32::MAX]);
            let ms = rng.below(400) as i32 - 100;
            let ok = if rng.one_in(3) { "f" } else { "t" };
            vec![
                None,
                some(rng, u),
                some(rng, p),
                some(rng, a),
                some(rng, c.to_string()),
                some(rng, ms.to_string()),
                some(rng, ok.to_owned()),
            ]
        };
        row[0] = text(i + 1);
        out.push(row);
    }
    out
}

fn config() -> ShapeConfig {
    let mut config = ShapeConfig {
        key: Some("id".to_owned()),
        ..ShapeConfig::default()
    };
    for name in COLUMNS {
        let (ty, encoding) = match name {
            "usr" | "ip" | "app" => (PgType::Text, LaneEncoding::TextCode),
            "ok" => (PgType::Bool, LaneEncoding::Bool),
            _ => (PgType::Int4, LaneEncoding::Signed),
        };
        let column = ColumnConfig {
            ty: Some(ty),
            encoding: Some(encoding),
            absent: Some(AbsentAs::Null),
        };
        config.columns.insert(name.to_owned(), column);
    }
    config
}

fn borrowed(rows: &[Row]) -> Vec<Vec<Option<&str>>> {
    rows.iter()
        .map(|r| r.iter().map(Option::as_deref).collect())
        .collect()
}

fn col(name: &str) -> Col {
    Col(COLUMNS.iter().position(|c| *c == name).expect("a column") as u16)
}

/// The table, and what a question needs beside it.
struct Quack {
    table: Table,
    /// Position to key: rows are placed in the order they were handed in.
    ids: Vec<Cell>,
    /// Per text column, its values with their codes, sorted by value.
    codes: [Vec<(String, u32)>; 3],
    broken: String,
}

type Refused = (&'static str, String);

fn refused(e: IntakeRefusal) -> Refused {
    let feature = match &e {
        IntakeRefusal::Bind(BindError::UnknownValue { .. }) => "a value the column never held",
        _ => "other",
    };
    (feature, format!("{e:?}"))
}

impl Quack {
    fn new(table: Table, rows: &[Row]) -> Quack {
        let codes = TEXTS.map(|c| {
            let slots = table.group_slots(c).expect("a text column") as u32;
            let mut all: Vec<(String, u32)> = (1..slots)
                .map(|code| (table.code_key(c, code).expect("a code"), code))
                .collect();
            all.sort();
            all
        });
        Quack {
            table,
            ids: rows.iter().map(|r| r[0].clone()).collect(),
            codes,
            broken: std::env::var("EVENT_ROWS_BREAK").unwrap_or_default(),
        }
    }

    fn code(&self, column: &str, value: &str) -> Option<u32> {
        let all = &self.codes[TEXTS.iter().position(|c| *c == column)?];
        let at = all.binary_search_by(|(v, _)| v.as_str().cmp(value)).ok()?;
        Some(all[at].1)
    }

    /// `column IN (values)`; a value the column never held matches nothing.
    fn any_of(&self, column: &str, values: &[&str]) -> Filter {
        let codes = values.iter().filter_map(|v| self.code(column, v));
        Filter::in_u32(col(column), codes)
    }

    /// The one binding every answer to `p` runs.
    fn bound(&self, p: &P) -> Result<BoundQuery, Refused> {
        let p = if self.broken == "unknown" {
            p.collapsed(self).predicate()
        } else {
            p.predicate()
        };
        self.table.bind(&table("s").where_(p)).map_err(refused)
    }

    fn ids(&self, p: &P) -> Result<Vec<Row>, Refused> {
        let q = self.bound(p)?;
        let at = self.table.positions_bound(&q).map_err(refused)?;
        let mut rows: Vec<Row> = at
            .into_iter()
            .map(|p| vec![self.ids[p as usize].clone()])
            .collect();
        if self.broken == "dead" {
            rows.push(vec![self.ids[0].clone()]);
        }
        Ok(rows)
    }

    fn by(&self, column: &str, filter: &Filter) -> Result<Vec<i64>, Refused> {
        let slots = self.table.group_slots(column).expect("a text column");
        let mut out = vec![0; slots];
        self.table
            .count_by(column, filter, &mut out)
            .map_err(refused)?;
        Ok(out)
    }

    fn by_bound(&self, column: &str, p: &P) -> Result<Vec<i64>, Refused> {
        let slots = self.table.group_slots(column).expect("a text column");
        let mut out = vec![0; slots];
        self.table
            .count_by_bound(column, &self.bound(p)?, &mut out)
            .map_err(refused)?;
        Ok(out)
    }

    fn spelled(&self, column: &str, counts: &[i64]) -> Vec<Row> {
        (0u32..)
            .zip(counts)
            .filter(|(_, n)| **n != 0)
            .map(|(code, n)| vec![self.table.code_key(column, code), text(n)])
            .collect()
    }

    /// The bag join `s JOIN list`: one restricted count per level of
    /// repetition, added up. Level `k` holds the values listed more than `k`
    /// times.
    fn join_by(&self, column: &str, on: &str, list: &[&str]) -> Result<Vec<i64>, Refused> {
        let mut sorted = list.to_vec();
        sorted.sort_unstable();
        let mut sum = vec![0; self.table.group_slots(column).expect("a text column")];
        loop {
            let mut level = sorted.clone();
            level.dedup();
            if level.is_empty() {
                return Ok(sum);
            }
            let one = self.by(column, &self.any_of(on, &level))?;
            sum.iter_mut().zip(one).for_each(|(s, n)| *s += n);
            if self.broken == "bag" {
                return Ok(sum);
            }
            // Take one occurrence of every value away.
            let mut last = None;
            sorted.retain(|v| last.replace(*v) == Some(*v));
        }
    }
}

/// One condition, spelled for SQL and for Quack.
#[derive(Clone)]
enum P {
    Text(&'static str, bool, String),
    In(&'static str, Vec<String>),
    Like(&'static str, String),
    Int(&'static str, Op, i32),
    Fields(Op),
    Bool(bool),
    Null(&'static str, bool),
    And(Box<P>, Box<P>),
    Or(Box<P>, Box<P>),
    Not(Box<P>),
}

fn quoted(s: &str) -> String {
    format!("'{}'", s.replace('\'', "''"))
}

fn sign(op: Op) -> &'static str {
    match op {
        Op::Eq => "=",
        Op::Ne => "<>",
        Op::Lt => "<",
        Op::Le => "<=",
        Op::Gt => ">",
        Op::Ge => ">=",
        Op::Like => "LIKE",
    }
}

impl P {
    fn random(rng: &mut Rng, depth: u32) -> P {
        if depth > 0 && !rng.one_in(3) {
            let a = Box::new(P::random(rng, depth - 1));
            return match rng.below(5) {
                0 => P::Not(a),
                1 | 2 => P::And(a, Box::new(P::random(rng, depth - 1))),
                _ => P::Or(a, Box::new(P::random(rng, depth - 1))),
            };
        }
        const OPS: [Op; 6] = [Op::Eq, Op::Ne, Op::Lt, Op::Le, Op::Gt, Op::Ge];
        let column = rng.of(&TEXTS);
        let value = |rng: &mut Rng| match (column, rng.one_in(40)) {
            (_, true) => "never seen".to_owned(),
            ("usr", _) => format!("user{}", rng.below(USERS)),
            ("ip", _) => format!("ip-{}", rng.below(IPS)),
            _ => rng.of(&APPS).to_owned(),
        };
        match rng.below(9) {
            0 | 1 => P::Text(column, rng.one_in(2), value(rng)),
            2 => P::In(column, (0..1 + rng.below(40)).map(|_| value(rng)).collect()),
            3 => P::Like(
                column,
                rng.of(&["%", "", "user1%", "ip-_", "%9", "a_b", "M%", "%'%", "none%"])
                    .to_owned(),
            ),
            4 | 5 => {
                let name = rng.of(&["code", "ms", "id"]);
                let v = match name {
                    "code" => rng.of(&[0, 50126, -1, i32::MAX, i32::MIN]),
                    _ => rng.below(400) as i32 - 100,
                };
                P::Int(name, rng.of(&OPS), v)
            }
            6 => P::Fields(rng.of(&OPS)),
            7 => P::Bool(rng.one_in(2)),
            _ => P::Null(rng.of(&COLUMNS), rng.one_in(2)),
        }
    }

    fn sql(&self) -> String {
        match self {
            P::Text(c, eq, v) => format!("{c} {} {}", if *eq { "=" } else { "<>" }, quoted(v)),
            P::In(c, vs) => {
                let vs: Vec<String> = vs.iter().map(|v| quoted(v)).collect();
                format!("{c} IN ({})", vs.join(", "))
            }
            P::Like(c, v) => format!("{c} LIKE {}", quoted(v)),
            P::Int(c, op, v) => format!("{c} {} {v}", sign(*op)),
            P::Fields(op) => format!("code {} ms", sign(*op)),
            P::Bool(v) => format!("ok = {v}"),
            P::Null(c, null) => format!("{c} IS {}NULL", if *null { "" } else { "NOT " }),
            P::And(a, b) => format!("({} AND {})", a.sql(), b.sql()),
            P::Or(a, b) => format!("({} OR {})", a.sql(), b.sql()),
            P::Not(a) => format!("(NOT {})", a.sql()),
        }
    }

    fn predicate(&self) -> Predicate {
        let eq = |c: &str, v: &String| Predicate::cmp(c, Op::Eq, v.as_str());
        match self {
            P::Text(c, true, v) => eq(c, v),
            P::Text(c, false, v) => Predicate::cmp(c, Op::Ne, v.as_str()),
            P::In(c, vs) => vs[1..]
                .iter()
                .fold(eq(c, &vs[0]), |all, v| all.or(eq(c, v))),
            P::Like(c, v) => Predicate::cmp(c, Op::Like, v.as_str()),
            P::Int(c, op, v) => Predicate::cmp(c, *op, *v),
            P::Fields(op) => Predicate::cmp_field("code", *op, "ms"),
            P::Bool(v) => Predicate::cmp("ok", Op::Eq, *v),
            P::Null(c, true) => Predicate::is_null(c),
            P::Null(c, false) => Predicate::is_not_null(c),
            P::And(a, b) => a.predicate().and(b.predicate()),
            P::Or(a, b) => a.predicate().or(b.predicate()),
            P::Not(a) => a.predicate().negate(),
        }
    }

    /// FALSE, even for NULL, wherever a value the column never held is
    /// compared: wrong on purpose.
    fn collapsed(&self, q: &Quack) -> P {
        let or = |a, b| P::Or(Box::new(a), Box::new(b));
        match self {
            P::Text(c, true, v) if q.code(c, v).is_none() => P::Int("id", Op::Lt, i32::MIN),
            P::In(c, vs) => {
                let one = |v: &String| P::Text(c, true, v.clone()).collapsed(q);
                vs[1..].iter().fold(one(&vs[0]), |all, v| or(all, one(v)))
            }
            P::And(a, b) => P::And(Box::new(a.collapsed(q)), Box::new(b.collapsed(q))),
            P::Or(a, b) => or(a.collapsed(q), b.collapsed(q)),
            P::Not(a) => P::Not(Box::new(a.collapsed(q))),
            other => other.clone(),
        }
    }

    /// The numeric filter `count_where` and `count_by` take. It has no
    /// spelling for `IS NULL`, and a value without a code has no filter.
    fn filter(&self, q: &Quack) -> Result<Filter, Refused> {
        let never = |v: &String| ("a value the column never held", v.clone());
        Ok(match self {
            P::Text(c, eq, v) => {
                let code = q.code(c, v).ok_or_else(|| never(v))?;
                let cmp = if *eq { Cmp::EqU32 } else { Cmp::NeU32 };
                Filter::cmp(col(c), cmp(code))
            }
            P::In(c, vs) => {
                let codes: Result<Vec<u32>, Refused> = vs
                    .iter()
                    .map(|v| q.code(c, v).ok_or_else(|| never(v)))
                    .collect();
                Filter::in_u32(col(c), codes?)
            }
            P::Int(c, op, v) => Filter::cmp(
                col(c),
                match op {
                    Op::Eq => Cmp::EqI32(*v),
                    Op::Ne => Cmp::NeI32(*v),
                    Op::Lt => Cmp::LtI32(*v),
                    Op::Le => Cmp::LeI32(*v),
                    Op::Gt => Cmp::GtI32(*v),
                    _ => Cmp::GeI32(*v),
                },
            ),
            P::Fields(op) => {
                let (a, b) = (col("code"), col("ms"));
                match op {
                    Op::Eq => Filter::eq_lanes(a, b),
                    Op::Ne => Filter::ne_lanes(a, b),
                    Op::Lt => Filter::lt_lanes(a, b),
                    Op::Le => Filter::le_lanes(a, b),
                    Op::Gt => Filter::gt_lanes(a, b),
                    _ => Filter::ge_lanes(a, b),
                }
            }
            P::Bool(v) => Filter::cmp(col("ok"), Cmp::EqU32(u32::from(*v))),
            P::Null(c, _) => return Err(("IS NULL under a count", (*c).to_owned())),
            P::Like(c, v) => return Err(("LIKE under a count", format!("{c} LIKE {v}"))),
            P::And(a, b) => Filter::and([a.filter(q)?, b.filter(q)?]),
            P::Or(a, b) => Filter::or([a.filter(q)?, b.filter(q)?]),
            P::Not(a) => Filter::negate(a.filter(q)?),
        })
    }
}

fn answer(types: &[&str], rows: Result<Vec<Row>, Refused>) -> Answer {
    match rows {
        Ok(rows) => Answer::Rows(Rows {
            types: types.iter().map(|t| (*t).to_owned()).collect(),
            rows,
        }),
        Err((feature, detail)) => Answer::Unsupported(Refusal { feature, detail }),
    }
}

/// Questions SQL answers and a live table does not yet, by name.
const NOT_YET: [(&str, &str); 9] = [
    (
        "COUNT(DISTINCT) of an unordered column",
        "SELECT count(DISTINCT ip) AS n FROM s",
    ),
    (
        "COUNT(DISTINCT) per group",
        "SELECT usr AS k, count(DISTINCT ip) AS n FROM s GROUP BY usr",
    ),
    (
        "GROUP BY two columns",
        "SELECT app AS k, ok AS l, count(*) AS n FROM s GROUP BY app, ok",
    ),
    (
        "GROUP BY an integer",
        "SELECT code AS k, count(*) AS n FROM s GROUP BY code",
    ),
    (
        "SUM, MIN, MAX on a table",
        "SELECT sum(ms) AS a, min(ms) AS b, max(ms) AS c FROM s",
    ),
    (
        "SUM per group",
        "SELECT app AS k, sum(ms) AS n FROM s GROUP BY app",
    ),
    (
        "join cardinality per group",
        "SELECT a.usr AS k, count(*) AS n FROM s a JOIN s b ON a.ip = b.ip GROUP BY a.usr",
    ),
    (
        "CUBE",
        "SELECT app AS k, ok AS l, count(*) AS n FROM s GROUP BY CUBE (app, ok)",
    ),
    (
        "NOT IN a list with NULL",
        "SELECT id AS k FROM s WHERE ip NOT IN (SELECT ip FROM f)",
    ),
];

fn cell_out(out: &mut String, c: &Cell) {
    out.push_str(c.as_deref().unwrap_or("\u{1}"));
}

/// A median time in us, of enough runs to be stable and at most half a second.
fn median_us(mut f: impl FnMut()) -> f64 {
    let begun = Instant::now();
    let mut took: Vec<f64> = Vec::new();
    while took.len() < 9 || (took.len() < 199 && begun.elapsed().as_micros() < 500_000) {
        let b = Instant::now();
        f();
        took.push(b.elapsed().as_nanos() as f64 / 1e3);
    }
    took.sort_by(f64::total_cmp);
    took[took.len() / 2]
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dir = args.first().expect("a new output directory").clone();
    let number = |i: usize, or: usize| args.get(i).map_or(or, |a| a.parse().expect("a number"));
    let (rows, cases, seed) = (number(1, 20_000), number(2, 300), number(3, 7));
    let pg = match Pg::connect() {
        Ok(pg) => pg,
        Err(skip) => {
            println!("SKIP: {}", skip.0);
            return ExitCode::SUCCESS;
        }
    };
    std::fs::create_dir(&dir).expect("a new output directory");
    let mut rng = Rng(seed as u64 * 2 + 1);

    // Built, appended to in two steps, then a fiftieth of the rows deleted.
    let all = events(&mut rng, rows);
    let (first, late) = all.split_at(rows * 9 / 10);
    let (late, last) = late.split_at(late.len() / 2);
    let mut t =
        Table::from_rows("s", 0x2B09_0003, &COLUMNS, &borrowed(first), &config()).expect("table");
    t.append(&borrowed(late)).expect("append");
    t.append(&borrowed(last)).expect("append");
    let dead: Vec<usize> = (0..rows.min(20_000) / 50)
        .map(|i| {
            if i == 0 {
                0
            } else {
                rng.below(rows as u64) as usize
            }
        })
        .collect();
    let mut live = vec![true; rows];
    for &at in &dead {
        if std::mem::replace(&mut live[at], false) {
            t.delete_key(at as u64 + 1).expect("delete");
        }
    }
    let q = Quack::new(t, &all);

    // The flagged IPs, a bag: listed once, twice or three times.
    let list: Vec<String> = (0..IPS)
        .step_by(23)
        .flat_map(|p| std::iter::repeat_n(format!("ip-{p}"), 1 + p as usize % 3))
        .collect();
    let list: Vec<&str> = list.iter().map(String::as_str).collect();

    let tsv = |rows: &mut dyn Iterator<Item = &Row>| {
        rows.fold(String::new(), |mut out, r| {
            for (i, c) in r.iter().enumerate() {
                out.push_str(if i > 0 { "\t" } else { "" });
                out.push_str(c.as_deref().unwrap_or("\\N"));
            }
            out.push('\n');
            out
        })
    };
    let s = tsv(&mut all.iter().zip(&live).filter(|(_, l)| **l).map(|(r, _)| r));
    let f = list.iter().map(|v| format!("{v}\n")).collect::<String>() + "\\N\n";
    pg.script(&format!(
        "CREATE TABLE s (id int PRIMARY KEY, usr text, ip text, app text, code int, ms int, ok boolean);\n\
         COPY s FROM STDIN;\n{s}\\.\nCREATE TABLE f (ip text);\nCOPY f FROM STDIN;\n{f}\\.\nANALYZE;\n"
    ))
    .expect("load PostgreSQL");
    std::fs::write(format!("{dir}/s.tsv"), &s).expect("write");
    std::fs::write(format!("{dir}/f.tsv"), &f).expect("write");

    let mut report = Report::new();
    let mut seen = String::new();
    let mut ask = |name: &str, sql: &str, ours: Answer| {
        let case = Case {
            name,
            sql,
            order: Order::Unordered,
        };
        let refusal = match &ours {
            Answer::Unsupported(r) => r.feature,
            _ => "",
        };
        // name, what Quack refused, SQL, PostgreSQL's rows
        write!(seen, "{name}\u{1f}{refusal}\u{1f}{sql}\u{1f}").expect("write");
        for row in pg.query(sql).expect("PostgreSQL answers").rows {
            for (i, c) in row.iter().enumerate() {
                seen.push_str(if i > 0 { "\u{1d}" } else { "" });
                cell_out(&mut seen, c);
            }
            seen.push('\u{1e}');
        }
        seen.push('\n');
        check(&pg, &mut report, &case, || ours);
    };

    let mut both = 0;
    for i in 0..cases {
        let p = P::random(&mut rng, 3);
        let w = p.sql();
        let kept = if q.broken == "null" {
            q.ids(&P::Or(Box::new(p.clone()), Box::new(P::Null("usr", true))))
        } else {
            q.ids(&p)
        };
        ask(
            &format!("rows {i}"),
            &format!("SELECT id AS k FROM s WHERE {w}"),
            answer(&["integer"], kept),
        );
        let filter = p.filter(&q);
        if i % 2 == 0 {
            let n = q
                .bound(&p)
                .and_then(|b| q.table.count_bound(&b).map_err(refused));
            if let Ok(f) = filter {
                both += 1;
                assert_eq!(q.table.count_where(&f).map_err(refused), n, "{w}");
            }
            ask(
                &format!("count {i}"),
                &format!("SELECT count(*) AS n FROM s WHERE {w}"),
                answer(&["bigint"], n.map(|n| vec![vec![text(n)]])),
            );
        } else {
            let c = rng.of(&TEXTS);
            let by = q.by_bound(c, &p);
            if let Ok(f) = filter {
                both += 1;
                assert_eq!(q.by(c, &f), by, "{w}");
            }
            ask(
                &format!("group {i}"),
                &format!("SELECT {c} AS k, count(*) AS n FROM s WHERE {w} GROUP BY {c}"),
                answer(&["text", "bigint"], by.map(|by| q.spelled(c, &by))),
            );
        }
    }
    for c in ["usr", "app", "ip"] {
        let semi = q.by(c, &q.any_of("ip", &list));
        ask(
            &format!("semijoin by {c}"),
            &format!(
                "SELECT {c} AS k, count(*) AS n FROM s WHERE ip IN (SELECT ip FROM f) GROUP BY {c}"
            ),
            answer(&["text", "bigint"], semi.map(|by| q.spelled(c, &by))),
        );
        let join = q.join_by(c, "ip", &list);
        ask(
            &format!("bag join by {c}"),
            &format!(
                "SELECT s.{c} AS k, count(*) AS n FROM s JOIN f ON s.ip = f.ip GROUP BY s.{c}"
            ),
            answer(&["text", "bigint"], join.map(|by| q.spelled(c, &by))),
        );
    }
    let every = Filter::cmp(col("id"), Cmp::GeI32(i32::MIN));
    let own: Result<Vec<Row>, Refused> = q
        .by("ip", &every)
        .map(|by| vec![vec![text(by[1..].iter().map(|n| n * n).sum::<i64>())]]);
    ask(
        "self join",
        "SELECT count(*) AS n FROM s a JOIN s b ON a.ip = b.ip",
        answer(&["bigint"], own),
    );
    for (feature, sql) in NOT_YET {
        ask(feature, sql, answer(&[], Err((feature, String::new()))));
    }
    std::fs::write(format!("{dir}/cases.txt"), seen).expect("write");

    // The benchmark: the same answers from text literals on, Quack here and
    // PostgreSQL's own execution time beside it.
    let quoted_list = list
        .iter()
        .map(|v| quoted(v))
        .collect::<Vec<_>>()
        .join(", ");
    let semi = || q.any_of("ip", &list);
    let listed = |more: usize| {
        let seen = list.iter().map(|v| (*v).to_owned());
        P::In(
            "ip",
            seen.chain((0..more).map(|i| format!("gone-{i}"))).collect(),
        )
    };
    let (few, many) = (listed(0), listed(1_000));
    let ready = q.bound(&few).expect("bind");
    let absent = P::Null("usr", true);
    let like = |v: &str| P::Like("ip", v.to_owned());
    let (some, all_ips) = (like("ip-1%"), like("%"));
    let count = |p: &P| {
        let b = q.bound(p).expect("bind");
        std::hint::black_box(q.table.count_bound(&b).expect("count"));
    };
    let counted = |p: &P| format!("SELECT count(*) AS n FROM s WHERE {}", p.sql());
    let bench: [(&str, String, &dyn Fn()); 16] = [
        ("count, list of IPs, bound", counted(&few), &|| count(&few)),
        ("count, list of IPs, bound before", counted(&few), &|| {
            std::hint::black_box(q.table.count_bound(&ready).expect("count"));
        }),
        ("positions, list of IPs, bound before", format!("SELECT id AS k FROM s WHERE {}", few.sql()), &|| {
            std::hint::black_box(q.table.positions_bound(&ready).expect("positions"));
        }),
        ("count, list and 1,000 unknown IPs, bound", counted(&many), &|| count(&many)),
        ("count, user IS NULL, bound", counted(&absent), &|| count(&absent)),
        ("count, IP LIKE 'ip-1%', bound", counted(&some), &|| count(&some)),
        ("count, IP LIKE '%', bound", counted(&all_ips), &|| count(&all_ips)),
        ("semijoin by user, bound", format!("SELECT usr AS k, count(*) AS n FROM s WHERE {} GROUP BY usr", few.sql()), &|| {
            std::hint::black_box(q.by_bound("usr", &few).map(|by| q.spelled("usr", &by)).expect("by"));
        }),
        ("count, list of IPs", format!("SELECT count(*) AS n FROM s WHERE ip IN ({quoted_list})"), &|| {
            std::hint::black_box(q.table.count_where(&semi()).expect("count"));
        }),
        ("count, app and code", "SELECT count(*) AS n FROM s WHERE app = 'crm' AND code <> 0".to_owned(), &|| {
            let f = Filter::and([q.any_of("app", &["crm"]), Filter::cmp(col("code"), Cmp::NeI32(0))]);
            std::hint::black_box(q.table.count_where(&f).expect("count"));
        }),
        ("semijoin by user", format!("SELECT usr AS k, count(*) AS n FROM s WHERE ip IN ({quoted_list}) GROUP BY usr"), &|| {
            std::hint::black_box(q.by("usr", &semi()).map(|by| q.spelled("usr", &by)).expect("by"));
        }),
        ("antijoin by user", format!("SELECT usr AS k, count(*) AS n FROM s WHERE ip NOT IN ({quoted_list}) GROUP BY usr"), &|| {
            std::hint::black_box(q.by("usr", &Filter::negate(semi())).map(|by| q.spelled("usr", &by)).expect("by"));
        }),
        ("bag join by user", "SELECT s.usr AS k, count(*) AS n FROM s JOIN f ON s.ip = f.ip GROUP BY s.usr".to_owned(), &|| {
            std::hint::black_box(q.join_by("usr", "ip", &list).map(|by| q.spelled("usr", &by)).expect("by"));
        }),
        ("group by user", "SELECT usr AS k, count(*) AS n FROM s GROUP BY usr".to_owned(), &|| {
            std::hint::black_box(q.by("usr", &every).map(|by| q.spelled("usr", &by)).expect("by"));
        }),
        ("self join", "SELECT count(*) AS n FROM s a JOIN s b ON a.ip = b.ip".to_owned(), &|| {
            std::hint::black_box(q.by("ip", &every).map(|by| by[1..].iter().map(|n| n * n).sum::<i64>()).expect("by"));
        }),
        ("self join, by groups", "SELECT sum(n * n) AS n FROM (SELECT count(*) AS n FROM s WHERE ip IS NOT NULL GROUP BY ip) g".to_owned(), &|| {
            std::hint::black_box(q.by("ip", &every).map(|by| by[1..].iter().map(|n| n * n).sum::<i64>()).expect("by"));
        }),
    ];
    let mut times = String::new();
    for (name, sql, run) in bench {
        let ours = median_us(run);
        let before = (ALLOCS.load(Relaxed), BYTES.load(Relaxed));
        run();
        println!(
            "{name}: {ours:.0} us, {} allocations, {} bytes",
            ALLOCS.load(Relaxed) - before.0,
            BYTES.load(Relaxed) - before.1
        );
        let explain = format!("EXPLAIN (ANALYZE, TIMING OFF, FORMAT JSON) {sql}");
        let mut theirs: Vec<f64> = (0..5)
            .filter_map(|_| {
                let plan = pg.query(&explain).ok()?.rows.first()?.first()?.clone()?;
                let after = plan.split("\"Execution Time\":").nth(1)?;
                let n: String = after
                    .trim_start()
                    .chars()
                    .take_while(|c| c.is_ascii_digit() || *c == '.')
                    .collect();
                Some(n.parse::<f64>().ok()? * 1e3)
            })
            .collect();
        theirs.sort_by(f64::total_cmp);
        writeln!(
            times,
            "{name}\u{1f}{sql}\u{1f}{ours}\u{1f}{}",
            theirs[theirs.len() / 2]
        )
        .expect("write");
    }
    std::fs::write(format!("{dir}/bench.txt"), times).expect("write");

    println!(
        "PostgreSQL {}, {} live rows of {rows}, seed {seed}",
        pg.version(),
        live.iter().filter(|l| **l).count()
    );
    println!("{}", report.summary());
    println!("{both} counts also answered by the numeric filter, equal");
    for (name, outcome) in report.outcomes() {
        if let pg_parity_harness::Outcome::Fail(diff) = outcome {
            println!("FAIL {name}: {diff}");
        }
    }
    let mut features: Vec<&str> = report
        .unsupported()
        .iter()
        .map(|(_, r)| r.feature)
        .collect();
    features.sort_unstable();
    println!("Quack refuses:");
    for f in features.chunk_by(|a, b| a == b) {
        println!("  {:4} x {}", f.len(), f[0]);
    }
    if let Some((name, r)) = report
        .unsupported()
        .iter()
        .find(|(_, r)| r.feature == "other")
    {
        println!("first unnamed refusal, {name}: {}", r.detail);
    }
    // Returned, not `process::exit`: dropping `pg` removes its scratch schema.
    ExitCode::from(u8::from(report.counts().1 > 0))
}
