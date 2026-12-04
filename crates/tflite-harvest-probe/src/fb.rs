//! A bounds-checked FlatBuffers reader: tables, vtables, vectors, strings.
//!
//! Only what the TFLite schema reader needs. Every read checks its range and
//! returns [`FbError`] instead of panicking, so a truncated or hostile file
//! is a refusal, never undefined behaviour.

use core::fmt;

/// Why a FlatBuffer read failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FbError {
    /// A read at `at` of `len` bytes runs past the end of the buffer.
    OutOfBounds { at: usize, len: usize },
    /// An offset points before the start of the buffer.
    NegativeOffset { at: usize },
    /// A vtable is shorter than its own header.
    BadVtable { at: usize },
}

impl fmt::Display for FbError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

/// The whole FlatBuffer.
#[derive(Clone, Copy)]
pub struct Buf<'a>(pub &'a [u8]);

impl<'a> Buf<'a> {
    fn bytes(self, at: usize, len: usize) -> Result<&'a [u8], FbError> {
        at.checked_add(len)
            .and_then(|end| self.0.get(at..end))
            .ok_or(FbError::OutOfBounds { at, len })
    }

    pub fn u8(self, at: usize) -> Result<u8, FbError> {
        Ok(self.bytes(at, 1)?[0])
    }

    pub fn u16(self, at: usize) -> Result<u16, FbError> {
        Ok(u16::from_le_bytes(
            self.bytes(at, 2)?.try_into().expect("2 bytes"),
        ))
    }

    pub fn u32(self, at: usize) -> Result<u32, FbError> {
        Ok(u32::from_le_bytes(
            self.bytes(at, 4)?.try_into().expect("4 bytes"),
        ))
    }

    pub fn i32(self, at: usize) -> Result<i32, FbError> {
        Ok(self.u32(at)? as i32)
    }

    pub fn u64(self, at: usize) -> Result<u64, FbError> {
        Ok(u64::from_le_bytes(
            self.bytes(at, 8)?.try_into().expect("8 bytes"),
        ))
    }

    /// Follow a `uoffset_t` stored at `at`.
    fn follow(self, at: usize) -> Result<usize, FbError> {
        let off = self.u32(at)? as usize;
        at.checked_add(off)
            .ok_or(FbError::OutOfBounds { at, len: off })
    }

    /// The root table.
    pub fn root(self) -> Result<Table<'a>, FbError> {
        let pos = self.follow(0)?;
        Table::at(self, pos)
    }
}

/// A table: its position and its vtable.
#[derive(Clone, Copy)]
pub struct Table<'a> {
    buf: Buf<'a>,
    pos: usize,
    vt: usize,
    vt_len: u16,
}

impl<'a> Table<'a> {
    fn at(buf: Buf<'a>, pos: usize) -> Result<Self, FbError> {
        let soff = buf.i32(pos)? as i64;
        let vt = pos as i64 - soff;
        if vt < 0 {
            return Err(FbError::NegativeOffset { at: pos });
        }
        let vt = vt as usize;
        let vt_len = buf.u16(vt)?;
        if vt_len < 4 {
            return Err(FbError::BadVtable { at: vt });
        }
        Ok(Self {
            buf,
            pos,
            vt,
            vt_len,
        })
    }

    /// Byte position of field `slot`, or `None` when the field is absent.
    fn field(&self, slot: u16) -> Result<Option<usize>, FbError> {
        let entry = 4 + 2 * slot;
        if entry + 2 > self.vt_len {
            return Ok(None);
        }
        let off = self.buf.u16(self.vt + usize::from(entry))?;
        Ok((off != 0).then(|| self.pos + usize::from(off)))
    }

    pub fn u8_or(&self, slot: u16, default: u8) -> Result<u8, FbError> {
        self.field(slot)?.map_or(Ok(default), |p| self.buf.u8(p))
    }

    pub fn i8_or(&self, slot: u16, default: i8) -> Result<i8, FbError> {
        Ok(self.u8_or(slot, default as u8)? as i8)
    }

    pub fn bool_or(&self, slot: u16, default: bool) -> Result<bool, FbError> {
        Ok(self.u8_or(slot, u8::from(default))? != 0)
    }

    pub fn i32_or(&self, slot: u16, default: i32) -> Result<i32, FbError> {
        self.field(slot)?.map_or(Ok(default), |p| self.buf.i32(p))
    }

    pub fn u32_or(&self, slot: u16, default: u32) -> Result<u32, FbError> {
        self.field(slot)?.map_or(Ok(default), |p| self.buf.u32(p))
    }

    pub fn u64_or(&self, slot: u16, default: u64) -> Result<u64, FbError> {
        self.field(slot)?.map_or(Ok(default), |p| self.buf.u64(p))
    }

    /// A sub-table, or `None` when absent.
    pub fn table(&self, slot: u16) -> Result<Option<Table<'a>>, FbError> {
        match self.field(slot)? {
            None => Ok(None),
            Some(p) => Ok(Some(Table::at(self.buf, self.buf.follow(p)?)?)),
        }
    }

    /// A vector: `(first element position, length)`, or `None` when absent.
    fn vector(&self, slot: u16) -> Result<Option<(usize, usize)>, FbError> {
        match self.field(slot)? {
            None => Ok(None),
            Some(p) => {
                let v = self.buf.follow(p)?;
                let len = self.buf.u32(v)? as usize;
                Ok(Some((v + 4, len)))
            }
        }
    }

    /// A vector of bytes, borrowed in place (empty when absent).
    pub fn bytes(&self, slot: u16) -> Result<&'a [u8], FbError> {
        match self.vector(slot)? {
            None => Ok(&[]),
            Some((at, len)) => self.buf.bytes(at, len),
        }
    }

    /// A string, lossily decoded (empty when absent).
    pub fn string(&self, slot: u16) -> Result<String, FbError> {
        Ok(String::from_utf8_lossy(self.bytes(slot)?).into_owned())
    }

    /// A vector of 4-byte scalars, decoded with `f` (empty when absent).
    fn scalars4<T>(&self, slot: u16, f: impl Fn(u32) -> T) -> Result<Vec<T>, FbError> {
        match self.vector(slot)? {
            None => Ok(Vec::new()),
            Some((at, len)) => {
                let raw = self.buf.bytes(
                    at,
                    len.checked_mul(4).ok_or(FbError::OutOfBounds { at, len })?,
                )?;
                Ok(raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f(u32::from_le_bytes(*c)))
                    .collect())
            }
        }
    }

    pub fn i32s(&self, slot: u16) -> Result<Vec<i32>, FbError> {
        self.scalars4(slot, |v| v as i32)
    }

    pub fn f32s(&self, slot: u16) -> Result<Vec<f32>, FbError> {
        self.scalars4(slot, f32::from_bits)
    }

    /// A vector of 8-byte signed scalars (empty when absent).
    pub fn i64s(&self, slot: u16) -> Result<Vec<i64>, FbError> {
        match self.vector(slot)? {
            None => Ok(Vec::new()),
            Some((at, len)) => {
                let raw = self.buf.bytes(
                    at,
                    len.checked_mul(8).ok_or(FbError::OutOfBounds { at, len })?,
                )?;
                Ok(raw
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|c| i64::from_le_bytes(*c))
                    .collect())
            }
        }
    }

    /// A vector of tables (empty when absent).
    pub fn tables(&self, slot: u16) -> Result<Vec<Table<'a>>, FbError> {
        match self.vector(slot)? {
            None => Ok(Vec::new()),
            Some((at, len)) => (0..len)
                .map(|i| {
                    let p = at + 4 * i;
                    Table::at(self.buf, self.buf.follow(p)?)
                })
                .collect(),
        }
    }

    /// Whether field `slot` is present.
    pub fn has(&self, slot: u16) -> Result<bool, FbError> {
        Ok(self.field(slot)?.is_some())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_a_field_and_defaults_an_absent_one() {
        // vtable at 4: [6, 8, 4]; table at 10: soffset = 10-4 = 6, field i32 = 7.
        let mut b = vec![0u8; 18];
        b[0..4].copy_from_slice(&10u32.to_le_bytes());
        b[4..6].copy_from_slice(&6u16.to_le_bytes());
        b[6..8].copy_from_slice(&8u16.to_le_bytes());
        b[8..10].copy_from_slice(&4u16.to_le_bytes());
        b[10..14].copy_from_slice(&6i32.to_le_bytes());
        b[14..18].copy_from_slice(&7i32.to_le_bytes());
        let t = Buf(&b).root().unwrap();
        assert_eq!(t.i32_or(0, -1).unwrap(), 7);
        assert_eq!(
            t.i32_or(1, -1).unwrap(),
            -1,
            "slot 1 is past the vtable: default"
        );
    }

    #[test]
    fn truncated_buffer_is_refused_not_a_panic() {
        let b = [16u8, 0, 0, 0];
        assert!(matches!(Buf(&b).root(), Err(FbError::OutOfBounds { .. })));
    }
}
