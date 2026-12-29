//! Messages as bytes: one type byte, a length that counts itself, a body.

use std::io::{self, Read};

/// The longest message read. PostgreSQL takes 1 GiB.
const LONGEST: usize = 16 << 20;
/// The longest start-up packet, as in PostgreSQL.
const LONGEST_START: usize = 10_000;

/// What goes back to the client when something is refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Refused {
    pub code: &'static str,
    pub text: String,
}

pub type Out<T> = Result<T, Refused>;

pub fn refuse<T>(code: &'static str, text: impl Into<String>) -> Out<T> {
    let text = text.into();
    Err(Refused { code, text })
}

/// The bytes after the length; `None` if the length is out of bounds. Memory
/// grows with what arrives, not with what is announced.
fn body(from: &mut impl Read, longest: usize) -> io::Result<Option<Vec<u8>>> {
    let mut size = [0; 4];
    from.read_exact(&mut size)?;
    let size = u32::from_be_bytes(size) as usize;
    if size < 4 || size - 4 > longest {
        return Ok(None);
    }
    let mut body = Vec::new();
    from.take(size as u64 - 4).read_to_end(&mut body)?;
    if body.len() < size - 4 {
        return Err(io::ErrorKind::UnexpectedEof.into());
    }
    Ok(Some(body))
}

/// The packet before the first message, which has no type byte.
pub fn start(from: &mut impl Read) -> io::Result<Option<Vec<u8>>> {
    body(from, LONGEST_START)
}

/// The next message, or its type alone if its length is out of bounds.
pub fn next(from: &mut impl Read) -> io::Result<(u8, Option<Vec<u8>>)> {
    let mut kind = [0];
    from.read_exact(&mut kind)?;
    Ok((kind[0], body(from, LONGEST)?))
}

/// Reads the fields of a body.
pub struct Fields<'a>(pub &'a [u8]);

impl<'a> Fields<'a> {
    pub fn bytes(&mut self, n: usize) -> Out<&'a [u8]> {
        match self.0.split_at_checked(n) {
            Some((head, rest)) => {
                self.0 = rest;
                Ok(head)
            }
            None => refuse("08P01", "insufficient data left in message"),
        }
    }

    pub fn u8(&mut self) -> Out<u8> {
        Ok(self.bytes(1)?[0])
    }

    pub fn i16(&mut self) -> Out<i16> {
        let b = self.bytes(2)?;
        Ok(i16::from_be_bytes([b[0], b[1]]))
    }

    pub fn i32(&mut self) -> Out<i32> {
        let b = self.bytes(4)?;
        Ok(i32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    /// A count in 16 bits. PostgreSQL reads it as unsigned.
    pub fn count(&mut self) -> Out<usize> {
        Ok(usize::from(self.i16()? as u16))
    }

    pub fn text(&mut self) -> Out<&'a str> {
        let Some(end) = self.0.iter().position(|b| *b == 0) else {
            return refuse("08P01", "invalid string in message");
        };
        let text = self.bytes(end)?;
        self.bytes(1)?;
        utf8(text)
    }

    pub fn end(&self) -> Out<()> {
        if self.0.is_empty() {
            Ok(())
        } else {
            refuse("08P01", "invalid message format")
        }
    }
}

pub fn utf8(bytes: &[u8]) -> Out<&str> {
    match std::str::from_utf8(bytes) {
        Ok(text) => Ok(text),
        Err(_) => refuse("22021", "invalid byte sequence for encoding \"UTF8\""),
    }
}

/// Append one message: `fill` writes the body, the length is set after it.
pub fn put(out: &mut Vec<u8>, kind: u8, fill: impl FnOnce(&mut Vec<u8>)) {
    out.push(kind);
    let at = out.len();
    out.extend([0; 4]);
    fill(out);
    sized(out, at);
}

/// Write the length of what follows `at`, itself included, at `at`.
pub fn sized(out: &mut [u8], at: usize) {
    let size = (out.len() - at) as u32;
    out[at..at + 4].copy_from_slice(&size.to_be_bytes());
}

pub fn put_text(out: &mut Vec<u8>, text: &str) {
    out.extend(text.as_bytes());
    out.push(0);
}

/// ErrorResponse (`E`) or NoticeResponse (`N`).
pub fn put_report(out: &mut Vec<u8>, severity: &str, why: &Refused) {
    let kind = if severity == "WARNING" { b'N' } else { b'E' };
    put(out, kind, |out| {
        let fields = [
            (b'S', severity),
            (b'V', severity),
            (b'C', why.code),
            (b'M', &why.text),
        ];
        for (field, text) in fields {
            out.push(field);
            // A zero byte would end the field.
            put_text(out, &text.replace('\0', "\u{fffd}"));
        }
        out.push(0);
    });
}
