//! Types and values as the protocol writes them.

use lance_graph_contract::pg_row::PgType;
use lance_graph_intake::{parse_epoch_days, parse_epoch_seconds};
use lance_graph_pg_row::sink::CellSink;
use lance_graph_quack::bind::Literal;
use lance_graph_sql_quack::Column;

use crate::message::{put, put_text, refuse, sized, utf8, Out};

const BOOL: u32 = 16;
const INT8: u32 = 20;
const INT2: u32 = 21;
const INT4: u32 = 23;
const TEXT: u32 = 25;
const UNKNOWN: u32 = 705;
const VARCHAR: u32 = 1043;
const DATE: u32 = 1082;
const TIMESTAMP: u32 = 1114;

/// Days and seconds from 1970, where a lane starts, to 2000, where
/// PostgreSQL's binary dates start.
const DAYS: i32 = 10_957;
const SECONDS: i64 = DAYS as i64 * 86_400;

/// A column of the answer.
#[derive(Debug, Clone, PartialEq)]
pub struct Shown {
    name: String,
    ty: PgType,
}

impl Shown {
    pub fn of(c: Column) -> Out<Shown> {
        match PgType::parse(&c.ty) {
            Ok(ty) => Ok(Shown { name: c.name, ty }),
            Err(e) => refuse("XX000", format!("{e:?}")),
        }
    }

    /// `(type oid, size, modifier)`.
    fn wire(&self) -> (u32, i16, i32) {
        match self.ty {
            PgType::Bool => (BOOL, 1, -1),
            PgType::Int2 => (INT2, 2, -1),
            PgType::Int4 => (INT4, 4, -1),
            PgType::Int8 => (INT8, 8, -1),
            PgType::Text => (TEXT, -1, -1),
            PgType::Varchar(n) => (VARCHAR, -1, n.map_or(-1, |n| n as i32 + 4)),
            PgType::Date => (DATE, 4, -1),
            PgType::Timestamp(p) => (TIMESTAMP, 8, p.map_or(-1, i32::from)),
        }
    }
}

/// RowDescription. `binary` says so per column.
pub fn put_columns(out: &mut Vec<u8>, columns: &[Shown], binary: &[bool]) {
    put(out, b'T', |out| {
        out.extend((columns.len() as u16).to_be_bytes());
        for (k, c) in columns.iter().enumerate() {
            let (oid, size, modifier) = c.wire();
            put_text(out, &c.name);
            // No catalog, so no table and column number to look up in it.
            out.extend([0; 6]);
            out.extend(oid.to_be_bytes());
            out.extend(size.to_be_bytes());
            out.extend(modifier.to_be_bytes());
            out.extend(i16::from(binary.get(k) == Some(&true)).to_be_bytes());
        }
    });
}

/// Writes each row as a DataRow.
pub struct Rows<'a> {
    pub out: &'a mut Vec<u8>,
    pub columns: &'a [Shown],
    pub binary: &'a [bool],
    pub row: usize,
    pub cell: usize,
    /// A cell that has no binary form, which the table never writes.
    pub broken: bool,
}

impl CellSink for Rows<'_> {
    fn begin_row(&mut self) {
        self.out.push(b'D');
        self.row = self.out.len();
        self.out.extend([0; 4]);
        self.out.extend((self.columns.len() as u16).to_be_bytes());
        self.cell = 0;
    }

    fn cell(&mut self, text: Option<&str>) {
        let k = self.cell;
        self.cell += 1;
        let Some(text) = text else {
            self.out.extend((-1i32).to_be_bytes());
            return;
        };
        let at = self.out.len();
        self.out.extend([0; 4]);
        if self.binary.get(k) == Some(&true) {
            self.broken |= put_binary(self.out, &self.columns[k].ty, text).is_none();
        } else {
            self.out.extend(text.as_bytes());
        }
        let size = (self.out.len() - at - 4) as i32;
        self.out[at..at + 4].copy_from_slice(&size.to_be_bytes());
    }

    fn end_row(&mut self) {
        sized(self.out, self.row);
    }
}

/// The binary form of a cell the table spelled.
fn put_binary(out: &mut Vec<u8>, ty: &PgType, text: &str) -> Option<()> {
    match ty {
        PgType::Bool => out.push(u8::from(text == "t")),
        PgType::Int2 => out.extend(text.parse::<i16>().ok()?.to_be_bytes()),
        PgType::Int4 => out.extend(text.parse::<i32>().ok()?.to_be_bytes()),
        PgType::Int8 => out.extend(text.parse::<i64>().ok()?.to_be_bytes()),
        PgType::Text | PgType::Varchar(_) => out.extend(text.as_bytes()),
        PgType::Date => {
            let days = i32::try_from(parse_epoch_days(text)?).ok()? - DAYS;
            out.extend(days.to_be_bytes());
        }
        PgType::Timestamp(_) => {
            let seconds = i64::from(parse_epoch_seconds(text)?) - SECONDS;
            out.extend((seconds * 1_000_000).to_be_bytes());
        }
    }
    Some(())
}

/// Whether the client left the type of a parameter to the server.
pub fn unstated(oid: u32) -> bool {
    oid == 0 || oid == UNKNOWN
}

/// The type a parameter without one takes: its column's, or in a list the
/// widest integer among it and the `list`, where a literal is `None`.
pub fn inferred(ty: &PgType, list: impl ExactSizeIterator<Item = Option<u32>>) -> Out<u32> {
    let (own, literal) = match ty {
        PgType::Bool => (BOOL, BOOL),
        PgType::Int2 => (INT2, INT4),
        PgType::Int4 => (INT4, INT4),
        PgType::Int8 => (INT8, INT4),
        PgType::Text => (TEXT, UNKNOWN),
        PgType::Varchar(_) => (VARCHAR, UNKNOWN),
        PgType::Date | PgType::Timestamp(_) => {
            return refuse("0A000", format!("a parameter of type {}", ty.gdesc()))
        }
    };
    if list.len() < 2 {
        // `=` has no form of its own for varchar.
        return Ok(if own == VARCHAR { TEXT } else { own });
    }
    let width = |oid: &u32| match *oid {
        INT2 => 1,
        INT4 => 2,
        INT8 => 3,
        _ => 0,
    };
    let list = list.map(|oid| oid.unwrap_or(literal));
    let widest = list.filter(|oid| comparable(own, *oid)).max_by_key(width);
    Ok(widest.filter(|w| width(w) > width(&own)).unwrap_or(own))
}

/// A value of this type that stands in until the real one is known.
pub fn stand_in(oid: u32) -> Out<Literal> {
    Ok(match oid {
        BOOL => Literal::Bool(false),
        INT2 | INT4 | INT8 => Literal::Int(0),
        TEXT | VARCHAR => Literal::Text(String::new()),
        _ => return refuse("0A000", format!("a parameter of the type with oid {oid}")),
    })
}

/// Whether PostgreSQL compares a parameter of type `a` with one of type `b`.
pub fn comparable(a: u32, b: u32) -> bool {
    let family = |oid| match oid {
        INT2 | INT4 | INT8 => INT8,
        VARCHAR => TEXT,
        other => other,
    };
    family(a) == family(b)
}

/// A parameter's value.
pub fn literal(oid: u32, binary: bool, bytes: &[u8]) -> Out<Literal> {
    if (!binary || matches!(oid, TEXT | VARCHAR)) && bytes.contains(&0) {
        let why = "invalid byte sequence for encoding \"UTF8\": 0x00";
        return refuse("22021", why);
    }
    match oid {
        TEXT | VARCHAR => Ok(Literal::Text(utf8(bytes)?.to_owned())),
        BOOL if binary => Ok(Literal::Bool(exactly::<1>(bytes)?[0] != 0)),
        BOOL => {
            let text = utf8(bytes)?;
            let word = text.trim_matches(space).to_ascii_lowercase();
            match word.as_str() {
                "t" | "tr" | "tru" | "true" | "y" | "ye" | "yes" | "on" | "1" => {
                    Ok(Literal::Bool(true))
                }
                "f" | "fa" | "fal" | "fals" | "false" | "n" | "no" | "of" | "off" | "0" => {
                    Ok(Literal::Bool(false))
                }
                _ => refuse(
                    "22P02",
                    format!("invalid input syntax for type boolean: \"{text}\""),
                ),
            }
        }
        INT2 | INT4 | INT8 if binary => {
            let n = match oid {
                INT2 => i16::from_be_bytes(exactly(bytes)?).into(),
                INT4 => i32::from_be_bytes(exactly(bytes)?).into(),
                _ => i64::from_be_bytes(exactly(bytes)?),
            };
            Ok(Literal::Int(n))
        }
        INT2 | INT4 | INT8 => integer(oid, utf8(bytes)?),
        _ => refuse("0A000", format!("a parameter of the type with oid {oid}")),
    }
}

fn exactly<const N: usize>(bytes: &[u8]) -> Out<[u8; N]> {
    match bytes.try_into() {
        Ok(all) => Ok(all),
        Err(_) if bytes.len() < N => refuse("08P01", "insufficient data left in message"),
        Err(_) => refuse("22P03", "incorrect binary data format"),
    }
}

/// C's `isspace`.
fn space(c: char) -> bool {
    matches!(c, ' ' | '\t'..='\r')
}

/// Read as PostgreSQL 16 reads it: `-7`, `0x1F`, `0o17`, `0b11`, `1_000`.
/// It reports the first thing wrong from the left, so a number that is already
/// too large is out of range whatever follows it.
fn integer(oid: u32, text: &str) -> Out<Literal> {
    let (ty, bits) = match oid {
        INT2 => ("smallint", 16),
        INT4 => ("integer", 32),
        _ => ("bigint", 64),
    };
    let invalid = || {
        let why = format!("invalid input syntax for type {ty}: \"{text}\"");
        refuse("22P02", why)
    };
    let too_large = || {
        let why = format!("value \"{text}\" is out of range for type {ty}");
        refuse("22003", why)
    };
    let word = text.trim_start_matches(space);
    let negative = word.starts_with('-');
    let word = word.strip_prefix(['-', '+']).unwrap_or(word);
    let (base, digits) = match word.as_bytes() {
        [b'0', b'x' | b'X', ..] => (16, &word[2..]),
        [b'0', b'o' | b'O', ..] => (8, &word[2..]),
        [b'0', b'b' | b'B', ..] => (2, &word[2..]),
        _ => (10, word),
    };
    // As far from zero as the type goes, on the negative side.
    let most = 1u64 << (bits - 1);
    let mut n = 0u64;
    let mut rest = digits.chars().peekable();
    let mut any = false;
    while let Some(&c) = rest.peek() {
        if let Some(digit) = c.to_digit(base) {
            if n > most / u64::from(base) {
                return too_large();
            }
            n = n * u64::from(base) + u64::from(digit);
        } else if c == '_' && (any || base != 10) {
            // Only between digits, or after the `0x`.
            let mut after = rest.clone();
            after.next();
            if !after.next().is_some_and(|c| c.is_digit(base)) {
                return invalid();
            }
        } else {
            break;
        }
        any = true;
        rest.next();
    }
    if !any || !rest.all(space) {
        return invalid();
    }
    if n > most - u64::from(!negative) {
        return too_large();
    }
    let n = n as i64;
    Ok(Literal::Int(if negative { n.wrapping_neg() } else { n }))
}
