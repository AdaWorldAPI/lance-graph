//! One client's session, from start-up to hang-up.

use std::io::{self, BufReader, Read, Write};
use std::rc::Rc;

use lance_graph_contract::pg_row::PgType;
use lance_graph_intake::{IntakeRefusal, Table};
use lance_graph_quack::bind::{BindError, Literal};
use lance_graph_sql_quack::{prepare, Compared, Prepared, Refusal};

use crate::message::{self, put, put_report, put_text, refuse, Fields, Out, Refused};
use crate::value::{self, put_columns, Rows, Shown};
use crate::Tables;

const SSL: i32 = 80_877_103;
const GSS: i32 = 80_877_104;
const CANCEL: i32 = 80_877_102;

/// Sent once memory holds this much.
const FULL: usize = 1 << 16;

/// What a client is told about the server. The version is the PostgreSQL whose
/// answers these are.
const STATUS: [(&str, &str); 9] = [
    ("server_version", "16.0 (lance-graph)"),
    ("server_encoding", "UTF8"),
    ("client_encoding", "UTF8"),
    ("DateStyle", "ISO, MDY"),
    ("IntervalStyle", "postgres"),
    ("TimeZone", "UTC"),
    ("integer_datetimes", "on"),
    ("standard_conforming_strings", "on"),
    ("default_transaction_read_only", "on"),
];

/// Where the session stands, as ReadyForQuery spells it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Idle = b'I' as isize,
    Open = b'T' as isize,
    /// A statement of the transaction failed: only its end is taken.
    Failed = b'E' as isize,
}

/// A statement about the session instead of a table.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Step {
    /// With its name: `BEGIN` or `START TRANSACTION`.
    Begin(&'static str),
    Commit,
    Rollback,
    /// `DEALLOCATE` of one prepared statement, or of all.
    Forget(Option<String>),
}

enum What {
    /// A text without a statement.
    Nothing,
    Step(Step),
    Select(Box<Prepared>, Vec<Shown>),
}

struct Planned {
    what: What,
    /// The type of each parameter.
    types: Vec<u32>,
}

impl Planned {
    fn ends(&self) -> bool {
        matches!(self.what, What::Step(Step::Commit | Step::Rollback))
    }

    fn columns(&self) -> Option<&[Shown]> {
        match &self.what {
            What::Select(_, columns) => Some(columns),
            _ => None,
        }
    }
}

struct Portal {
    planned: Rc<Planned>,
    params: Vec<Literal>,
    binary: Vec<bool>,
    /// The answer as messages, and how much of it was sent.
    rows: Option<(Vec<u8>, usize)>,
    /// A transaction step runs once.
    done: bool,
}

impl Portal {
    fn of(planned: Rc<Planned>) -> Portal {
        Portal {
            planned,
            params: Vec::new(),
            binary: Vec::new(),
            rows: None,
            done: false,
        }
    }
}

/// Statements or portals by name. A client has a few.
type Named<T> = Vec<(String, T)>;

fn at<T>(of: &Named<T>, name: &str) -> Option<usize> {
    of.iter().position(|(n, _)| n == name)
}

fn drop_named<T>(of: &mut Named<T>, name: &str) {
    of.retain(|(n, _)| n != name);
}

struct Session<'t, S, T: ?Sized> {
    io: BufReader<S>,
    tables: &'t T,
    out: Vec<u8>,
    state: State,
    statements: Named<Rc<Planned>>,
    portals: Named<Portal>,
}

/// Serve one client on `io` until it leaves. An error of `io` ends the
/// session; `started` is called once the start-up is over.
pub fn session<S: Read + Write, T: Tables + ?Sized>(
    io: S,
    tables: &T,
    started: impl FnOnce(&S) -> io::Result<()>,
) -> io::Result<()> {
    let mut s = Session {
        io: BufReader::new(io),
        tables,
        out: Vec::new(),
        state: State::Idle,
        statements: Vec::new(),
        portals: Vec::new(),
    };
    if s.start()? {
        started(s.io.get_ref())?;
        s.serve()?;
    }
    s.send()
}

impl<S: Read + Write, T: Tables + ?Sized> Session<'_, S, T> {
    fn send(&mut self) -> io::Result<()> {
        self.io.get_mut().write_all(&self.out)?;
        self.io.get_mut().flush()?;
        self.out.clear();
        Ok(())
    }

    /// Whether the client may go on.
    fn start(&mut self) -> io::Result<bool> {
        // Each kind of encryption is offered once at most.
        for _ in 0..3 {
            let Some(packet) = message::start(&mut self.io)? else {
                return self.fatal("08P01", "invalid length of startup packet");
            };
            let mut fields = Fields(&packet);
            match fields.i32() {
                Ok(SSL | GSS) => {
                    self.out.push(b'N');
                    self.send()?;
                }
                // No client has a key, so there is nothing to cancel.
                Ok(CANCEL) => return Ok(false),
                Ok(version) if version >> 16 == 3 => {
                    return match self.greet(version & 0xffff, fields) {
                        Ok(()) => Ok(true),
                        Err(why) => self.fatal(why.code, why.text),
                    };
                }
                _ => return self.fatal("0A000", "unsupported frontend protocol"),
            }
        }
        self.fatal("08P01", "invalid startup packet")
    }

    fn greet(&mut self, minor: i32, mut fields: Fields<'_>) -> Out<()> {
        let mut unknown = Vec::new();
        let mut user = false;
        loop {
            let name = fields.text()?;
            if name.is_empty() {
                break;
            }
            let value = fields.text()?;
            let plain: String = value
                .chars()
                .filter(|c| c.is_ascii_alphanumeric())
                .collect();
            let plain = plain.to_ascii_lowercase();
            let fits = match name.to_ascii_lowercase().as_str() {
                "user" => {
                    user = !value.is_empty();
                    true
                }
                // Nothing served depends on these.
                "database" | "application_name" | "timezone" | "extra_float_digits" => true,
                "client_encoding" => matches!(plain.as_str(), "utf8" | "unicode"),
                "datestyle" => plain.starts_with("iso"),
                "replication" => matches!(plain.as_str(), "false" | "off" | "no" | "0"),
                n if n.starts_with("_pq_.") => {
                    unknown.push(name);
                    true
                }
                _ => false,
            };
            if !fits {
                return refuse(
                    "0A000",
                    format!("not supported: {name} = {value} at start-up"),
                );
            }
        }
        fields.end()?;
        if !user {
            return refuse(
                "28000",
                "no PostgreSQL user name specified in startup packet",
            );
        }
        if minor > 0 || !unknown.is_empty() {
            put(&mut self.out, b'v', |out| {
                out.extend((3i32 << 16).to_be_bytes());
                out.extend((unknown.len() as i32).to_be_bytes());
                unknown.iter().for_each(|name| put_text(out, name));
            });
        }
        put(&mut self.out, b'R', |out| out.extend([0; 4]));
        for (name, value) in STATUS {
            put(&mut self.out, b'S', |out| {
                put_text(out, name);
                put_text(out, value);
            });
        }
        self.ready();
        Ok(())
    }

    fn fatal(&mut self, code: &'static str, text: impl Into<String>) -> io::Result<bool> {
        let text = text.into();
        put_report(&mut self.out, "FATAL", &Refused { code, text });
        self.send()?;
        Ok(false)
    }

    fn ready(&mut self) {
        let state = self.state as u8;
        put(&mut self.out, b'Z', |out| out.push(state));
    }

    fn serve(&mut self) -> io::Result<()> {
        // After an error in a prepared query, all is skipped up to Sync.
        let mut skipping = false;
        self.send()?;
        loop {
            let (kind, body) = match message::next(&mut self.io) {
                Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(()),
                other => other?,
            };
            let Some(body) = body else {
                return self.fatal("08P01", "invalid message length").map(|_| ());
            };
            match kind {
                b'X' => return Ok(()),
                b'S' => {
                    skipping = false;
                    if self.state == State::Idle {
                        self.portals.clear();
                    }
                    self.ready();
                    self.send()?;
                }
                b'Q' | b'P' | b'B' | b'D' | b'E' | b'C' | b'H' | b'F' if skipping => {}
                // Left over from a COPY, which there is none of.
                b'd' | b'c' | b'f' => {}
                b'H' => self.send()?,
                b'Q' => {
                    if let Err(why) = self.query(Fields(&body)) {
                        self.failed(&why);
                    }
                    if self.state == State::Idle {
                        self.portals.clear();
                    }
                    self.ready();
                    self.send()?;
                }
                b'P' | b'B' | b'D' | b'E' | b'C' => {
                    let fields = Fields(&body);
                    let done = match kind {
                        b'P' => self.parse(fields),
                        b'B' => self.bind(fields),
                        b'D' => self.describe(fields),
                        b'E' => self.execute(fields),
                        _ => self.close(fields),
                    };
                    if let Err(why) = done {
                        self.failed(&why);
                        skipping = true;
                        self.send()?;
                    } else if self.out.len() > FULL {
                        self.send()?;
                    }
                }
                b'F' => {
                    let why = refuse::<()>("0A000", "not supported: the function call message");
                    self.failed(&why.unwrap_err());
                    self.ready();
                    self.send()?;
                }
                _ => {
                    let why = format!("invalid frontend message type {kind}");
                    return self.fatal("08P01", why).map(|_| ());
                }
            }
        }
    }

    fn failed(&mut self, why: &Refused) {
        put_report(&mut self.out, "ERROR", why);
        match self.state {
            State::Idle => self.portals.clear(),
            _ => self.state = State::Failed,
        }
    }

    /// Read a text. In a failed transaction only its end is taken, but a text
    /// that cannot be read is reported as that.
    ///
    /// `stated` are the types a client gave; `None` is a text by itself, which
    /// has no parameters.
    fn plan(&self, text: &str, stated: Option<&[u32]>) -> Out<Planned> {
        let alone = stated.is_none();
        let stated = stated.unwrap_or_default();
        let words = text.trim_matches(|c: char| c == ';' || c.is_ascii_whitespace());
        if words.is_empty() {
            let types = stated.to_vec();
            let what = What::Nothing;
            return Ok(Planned { what, types });
        }
        if let Some(step) = step(words) {
            let ends = matches!(step, Step::Commit | Step::Rollback);
            if self.state == State::Failed && !ends {
                return aborted();
            }
            let (what, types) = (What::Step(step), typed(stated, &[])?);
            return Ok(Planned { what, types });
        }
        let read = prepare(text);
        if self.state == State::Failed && !matches!(read, Err(Refusal::Syntax(_))) {
            return aborted();
        }
        let read = read.map_err(told)?;
        let planned = self.with(&read, |t| {
            let columns = read.columns(t).map_err(told)?;
            let columns = columns.into_iter().map(Shown::of).collect::<Out<_>>()?;
            let mut compared = Vec::new();
            for Compared { column, with } in read.parameters() {
                let c = t.shape().iter().find(|c| c.name == *column);
                let Some(c) = c else {
                    return unknown_column(column);
                };
                compared.push((&c.col.ty, with.as_slice()));
            }
            if alone && !compared.is_empty() {
                return refuse("42P02", "there is no parameter $1");
            }
            let types = typed(stated, &compared)?;
            let some = types.iter().map(|oid| value::stand_in(*oid));
            let some = read.statement(&some.collect::<Out<Vec<_>>>()?);
            some.and_then(|s| s.check(t)).map_err(told)?;
            Ok((columns, types))
        });
        let (columns, types) = planned?;
        let what = What::Select(Box::new(read), columns);
        Ok(Planned { what, types })
    }

    fn with<R>(&self, read: &Prepared, f: impl FnOnce(&Table) -> Out<R>) -> Out<R> {
        let (mut f, mut answer) = (Some(f), None);
        self.tables.read(read.table(), &mut |t| {
            if let Some(f) = f.take() {
                answer = Some(f(t));
            }
        });
        answer.unwrap_or_else(|| {
            let why = format!("relation \"{}\" does not exist", read.table());
            refuse("42P01", why)
        })
    }

    /// The answer as DataRow messages, appended to `out`; how many.
    fn answer(
        &self,
        planned: &Planned,
        params: &[Literal],
        binary: &[bool],
        out: &mut Vec<u8>,
    ) -> Out<usize> {
        let What::Select(read, columns) = &planned.what else {
            return Ok(0);
        };
        let statement = read.statement(params).map_err(told)?;
        self.with(read, |t| {
            // Tables can be replaced; a client was told these columns.
            let now = statement.columns(t).map_err(told)?;
            let now = now.into_iter().map(Shown::of).collect::<Out<Vec<_>>>()?;
            if now != *columns {
                return refuse("0A000", "cached plan must not change result type");
            }
            let mut rows = Rows {
                out,
                columns,
                binary,
                row: 0,
                cell: 0,
                broken: false,
            };
            let n = statement.run(t, &mut rows).map_err(told)?;
            if rows.broken {
                return refuse("XX000", "a value without a binary form");
            }
            Ok(n)
        })
    }

    fn step(&mut self, step: &Step) -> Out<()> {
        let warn = |out: &mut Vec<u8>, code, text: &str| {
            let text = text.to_owned();
            put_report(out, "WARNING", &Refused { code, text });
        };
        let tag = match (step, self.state) {
            (Step::Forget(None), _) => {
                self.statements.retain(|(name, _)| name.is_empty());
                "DEALLOCATE ALL"
            }
            (Step::Forget(Some(name)), _) => {
                self.statement(name)?;
                drop_named(&mut self.statements, name);
                "DEALLOCATE"
            }
            (Step::Begin(tag), State::Idle) => {
                self.state = State::Open;
                tag
            }
            (Step::Begin(tag), _) => {
                let text = "there is already a transaction in progress";
                warn(&mut self.out, "25001", text);
                tag
            }
            (step, was) => {
                if was == State::Idle {
                    let text = "there is no transaction in progress";
                    warn(&mut self.out, "25P01", text);
                }
                self.state = State::Idle;
                self.portals.clear();
                // The end of a failed transaction undoes it.
                match step {
                    Step::Commit if was != State::Failed => "COMMIT",
                    _ => "ROLLBACK",
                }
            }
        };
        put(&mut self.out, b'C', |out| put_text(out, tag));
        Ok(())
    }

    fn query(&mut self, mut fields: Fields<'_>) -> Out<()> {
        let text = fields.text()?;
        fields.end()?;
        drop_named(&mut self.statements, "");
        let planned = self.plan(text, None)?;
        if !matches!(planned.what, What::Nothing) {
            drop_named(&mut self.portals, "");
        }
        match &planned.what {
            What::Nothing => put(&mut self.out, b'I', |_| ()),
            What::Step(step) => self.step(step)?,
            What::Select(_, columns) => {
                let mut out = std::mem::take(&mut self.out);
                let before = out.len();
                put_columns(&mut out, columns, &[]);
                let n = self.answer(&planned, &[], &[], &mut out);
                self.out = out;
                match n {
                    Ok(n) => selected(&mut self.out, n),
                    Err(why) => {
                        self.out.truncate(before);
                        return Err(why);
                    }
                }
            }
        }
        Ok(())
    }

    fn parse(&mut self, mut fields: Fields<'_>) -> Out<()> {
        let (name, text) = (fields.text()?, fields.text()?);
        let stated = (0..fields.count()?).map(|_| Ok(fields.i32()? as u32));
        let stated = stated.collect::<Out<Vec<_>>>()?;
        fields.end()?;
        if name.is_empty() {
            drop_named(&mut self.statements, "");
        }
        let planned = self.plan(text, Some(&stated))?;
        if at(&self.statements, name).is_some() {
            let why = format!("prepared statement \"{name}\" already exists");
            return refuse("42P05", why);
        }
        self.statements.push((name.to_owned(), Rc::new(planned)));
        put(&mut self.out, b'1', |_| ());
        Ok(())
    }

    fn statement(&self, name: &str) -> Out<&Rc<Planned>> {
        match at(&self.statements, name) {
            Some(k) => Ok(&self.statements[k].1),
            None if name.is_empty() => refuse("26000", "unnamed prepared statement does not exist"),
            None => {
                let why = format!("prepared statement \"{name}\" does not exist");
                refuse("26000", why)
            }
        }
    }

    fn portal(&self, name: &str) -> Out<usize> {
        match at(&self.portals, name) {
            Some(k) => Ok(k),
            None => refuse("34000", format!("portal \"{name}\" does not exist")),
        }
    }

    fn bind(&mut self, mut fields: Fields<'_>) -> Out<()> {
        let (name, of) = (fields.text()?, fields.text()?);
        let planned = Rc::clone(self.statement(of)?);
        let given = formats(&mut fields)?;
        let count = fields.count()?;
        if given.len() > 1 && given.len() != count {
            let why = format!(
                "bind message has {} parameter formats but {count} parameters",
                given.len()
            );
            return refuse("08P01", why);
        }
        if count != planned.types.len() {
            let why = format!(
                "bind message supplies {count} parameters, but prepared statement \"{of}\" requires {}",
                planned.types.len()
            );
            return refuse("08P01", why);
        }
        if self.state == State::Failed && !(planned.ends() && count == 0) {
            return aborted();
        }
        if name.is_empty() {
            drop_named(&mut self.portals, "");
        } else if at(&self.portals, name).is_some() {
            return refuse("42P03", format!("cursor \"{name}\" already exists"));
        }
        // As in PostgreSQL, the portal exists from here on, empty until all of
        // the message was read.
        let mut portal = Portal::of(Rc::new(Planned {
            what: What::Nothing,
            types: Vec::new(),
        }));
        let read = Self::values(&planned, &given, fields.0).map(|(params, binary)| {
            portal.planned = planned;
            portal.params = params;
            portal.binary = binary;
        });
        self.portals.push((name.to_owned(), portal));
        read?;
        put(&mut self.out, b'2', |_| ());
        Ok(())
    }

    /// The values of a Bind message, and which columns to answer in binary.
    fn values(planned: &Planned, given: &[bool], rest: &[u8]) -> Out<(Vec<Literal>, Vec<bool>)> {
        let mut fields = Fields(rest);
        let mut params = Vec::with_capacity(planned.types.len());
        for (k, oid) in planned.types.iter().enumerate() {
            let size = fields.i32()?;
            if size < 0 {
                return refuse(
                    "0A000",
                    format!("not supported: NULL as parameter ${}", k + 1),
                );
            }
            let bytes = fields.bytes(size as usize)?;
            params.push(value::literal(*oid, chosen(given, k), bytes)?);
        }
        let wanted = formats(&mut fields)?;
        fields.end()?;
        let shown = planned.columns().map_or(0, <[_]>::len);
        if shown > 0 && wanted.len() > 1 && wanted.len() != shown {
            let why = format!(
                "bind message has {} result formats but query has {shown} columns",
                wanted.len()
            );
            return refuse("08P01", why);
        }
        let binary = (0..shown).map(|k| chosen(&wanted, k)).collect();
        Ok((params, binary))
    }

    fn describe(&mut self, mut fields: Fields<'_>) -> Out<()> {
        let (kind, name) = (fields.u8()?, fields.text()?);
        fields.end()?;
        let (planned, binary) = match kind {
            b'S' => (Rc::clone(self.statement(name)?), Vec::new()),
            b'P' => {
                let portal = &self.portals[self.portal(name)?].1;
                (Rc::clone(&portal.planned), portal.binary.clone())
            }
            _ => return refuse("08P01", format!("invalid DESCRIBE message subtype {kind}")),
        };
        if self.state == State::Failed && planned.columns().is_some() {
            return aborted();
        }
        if kind == b'S' {
            put(&mut self.out, b't', |out| {
                out.extend((planned.types.len() as u16).to_be_bytes());
                planned
                    .types
                    .iter()
                    .for_each(|t| out.extend(t.to_be_bytes()));
            });
        }
        match planned.columns() {
            Some(columns) => put_columns(&mut self.out, columns, &binary),
            None => put(&mut self.out, b'n', |_| ()),
        }
        Ok(())
    }

    fn execute(&mut self, mut fields: Fields<'_>) -> Out<()> {
        let (name, most) = (fields.text()?, fields.i32()?);
        fields.end()?;
        let k = self.portal(name)?;
        let planned = Rc::clone(&self.portals[k].1.planned);
        if matches!(planned.what, What::Nothing) {
            put(&mut self.out, b'I', |_| ());
            return Ok(());
        }
        if self.state == State::Failed && !planned.ends() {
            return aborted();
        }
        if let What::Step(step) = &planned.what {
            if std::mem::replace(&mut self.portals[k].1.done, true) {
                return refuse("55000", format!("portal \"{name}\" cannot be run"));
            }
            return self.step(step);
        }
        if self.portals[k].1.rows.is_none() {
            let portal = &self.portals[k].1;
            let mut rows = Vec::new();
            self.answer(&planned, &portal.params, &portal.binary, &mut rows)?;
            self.portals[k].1.rows = Some((rows, 0));
        }
        let Some((rows, sent)) = &mut self.portals[k].1.rows else {
            return Ok(());
        };
        let most = if most > 0 { most as usize } else { usize::MAX };
        let (mut to, mut n) = (*sent, 0);
        while n < most && to < rows.len() {
            let size = [rows[to + 1], rows[to + 2], rows[to + 3], rows[to + 4]];
            to += 1 + u32::from_be_bytes(size) as usize;
            n += 1;
        }
        self.out.extend(&rows[*sent..to]);
        *sent = to;
        // As PostgreSQL: a full page may be followed by an empty one.
        if n == most {
            put(&mut self.out, b's', |_| ());
        } else {
            selected(&mut self.out, n);
        }
        Ok(())
    }

    fn close(&mut self, mut fields: Fields<'_>) -> Out<()> {
        let (kind, name) = (fields.u8()?, fields.text()?);
        fields.end()?;
        match kind {
            b'S' => drop_named(&mut self.statements, name),
            b'P' => drop_named(&mut self.portals, name),
            _ => return refuse("08P01", format!("invalid CLOSE message subtype {kind}")),
        }
        put(&mut self.out, b'3', |_| ());
        Ok(())
    }
}

fn selected(out: &mut Vec<u8>, n: usize) {
    put(out, b'C', |out| put_text(out, &format!("SELECT {n}")));
}

fn aborted<T>() -> Out<T> {
    let why = "current transaction is aborted, commands ignored until end of transaction block";
    refuse("25P02", why)
}

fn unknown_column<T>(name: &str) -> Out<T> {
    refuse("42703", format!("column \"{name}\" does not exist"))
}

/// Format codes, `true` for binary.
fn formats(fields: &mut Fields<'_>) -> Out<Vec<bool>> {
    let codes = (0..fields.count()?).map(|_| match fields.i16()? {
        0 => Ok(false),
        1 => Ok(true),
        other => refuse("22023", format!("unsupported format code: {other}")),
    });
    codes.collect()
}

/// None says text, one says it for all.
fn chosen(formats: &[bool], k: usize) -> bool {
    match formats {
        [one] => *one,
        many => many.get(k).copied().unwrap_or(false),
    }
}

/// The transaction statements without options, and `DEALLOCATE`.
fn step(words: &str) -> Option<Step> {
    let words_of = words;
    let mut words = words.split_ascii_whitespace();
    let mut next = || words.next().map(str::to_ascii_lowercase);
    let first = next()?;
    let (second, third) = (next(), next());
    let noise = matches!(second.as_deref(), None | Some("work" | "transaction"));
    if first == "deallocate" {
        return forget(words_of);
    }
    if third.is_some() {
        return None;
    }
    match first.as_str() {
        "begin" if noise => Some(Step::Begin("BEGIN")),
        "start" if second.as_deref() == Some("transaction") => {
            Some(Step::Begin("START TRANSACTION"))
        }
        "commit" | "end" if noise => Some(Step::Commit),
        "rollback" | "abort" if noise => Some(Step::Rollback),
        _ => None,
    }
}

/// `DEALLOCATE [PREPARE] name` or `ALL`. A name in quotes is taken as it is.
fn forget(text: &str) -> Option<Step> {
    let mut words = text.split_ascii_whitespace().skip(1).peekable();
    words.next_if(|w| w.eq_ignore_ascii_case("prepare"));
    let (name, None) = (words.next()?, words.next()) else {
        return None;
    };
    if name.eq_ignore_ascii_case("all") {
        return Some(Step::Forget(None));
    }
    let quoted = name.strip_prefix('"').and_then(|n| n.strip_suffix('"'));
    let plain = |c: char| c.is_ascii_alphanumeric() || c == '_';
    let bare = quoted.unwrap_or(name);
    if bare.is_empty() || !bare.chars().all(plain) || bare.len() > 63 {
        return None;
    }
    let starts = quoted.is_some() || !bare.starts_with(|c: char| c.is_ascii_digit());
    starts.then(|| match quoted {
        Some(name) => Step::Forget(Some(name.to_owned())),
        None => Step::Forget(Some(bare.to_ascii_lowercase())),
    })
}

/// The type of each parameter: as stated, or from its first use, which is a
/// column's type and what that column is tested against.
fn typed(stated: &[u32], uses: &[(&PgType, &[Option<usize>])]) -> Out<Vec<u32>> {
    let used = uses.iter().flat_map(|(_, with)| with.iter().flatten());
    let count = used.copied().max().unwrap_or(0).max(stated.len());
    if count > usize::from(u16::MAX) {
        return refuse("0A000", "not supported: more than 65535 parameters");
    }
    let mut types = stated.to_vec();
    types.resize(count, 0);
    for (column, with) in uses {
        let known = with.iter().map(|n| n.map(|n| types[n - 1]));
        let common = value::inferred(column, known)?;
        for n in with.iter().flatten() {
            let own = &mut types[n - 1];
            if value::unstated(*own) {
                *own = common;
            } else if !value::comparable(*own, common) {
                let why = format!("operator does not exist: parameter ${n} is of another type");
                return refuse("42883", why);
            }
        }
    }
    match types.iter().position(|oid| value::unstated(*oid)) {
        Some(k) => {
            let why = format!("could not determine data type of parameter ${}", k + 1);
            refuse("42P18", why)
        }
        None => Ok(types),
    }
}

fn told(e: Refusal) -> Refused {
    let code = match &e {
        Refusal::Syntax(_) => "42601",
        Refusal::MissingParameter(_) => "42P02",
        Refusal::Table(IntakeRefusal::UnknownColumn(c))
        | Refusal::Table(IntakeRefusal::Bind(BindError::UnknownField { field: c, .. })) => {
            let text = format!("column \"{c}\" does not exist");
            return Refused {
                code: "42703",
                text,
            };
        }
        _ => "0A000",
    };
    let text = e.to_string();
    Refused { code, text }
}
