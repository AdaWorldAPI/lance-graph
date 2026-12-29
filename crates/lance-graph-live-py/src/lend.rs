//! Lanes lent to Python. A lane leaves as a pointer into the table's own
//! memory, never as a copy, so two things must hold while a consumer has it:
//! the memory does not move, and nobody writes to it.
//!
//! Every loan holds a [`Lease`]. While one exists the table refuses `append`
//! and `delete` with `BufferError`, as Python's own `bytearray` refuses to
//! resize while it is exported. Lending and the check run under one lock.
//! Every loan is read-only.

use std::ffi::{c_int, c_void, CStr};
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use lance_graph_intake::Table;
use lance_graph_mask_risc::LaneRef;
use pyo3::exceptions::PyBufferError;
use pyo3::prelude::*;
use pyo3::{ffi, Py};

/// The table and the number of loans out.
pub struct Shared {
    table: Mutex<Table>,
    leases: AtomicUsize,
}

impl Shared {
    pub fn new(table: Table) -> Arc<Shared> {
        Arc::new(Shared {
            table: Mutex::new(table),
            leases: AtomicUsize::new(0),
        })
    }

    /// The table, to read. A refused call leaves it unchanged, so a panic
    /// elsewhere does not make it unreadable.
    pub fn read(&self) -> MutexGuard<'_, Table> {
        self.table.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The table, to change: refused while any of its memory is lent.
    pub fn change(&self) -> PyResult<MutexGuard<'_, Table>> {
        let table = self.read();
        match self.leases.load(Ordering::Acquire) {
            0 => Ok(table),
            n => Err(PyBufferError::new_err(format!(
                "{n} borrowed lanes are still in use; the table cannot change under them"
            ))),
        }
    }
}

/// One loan. Dropping it needs no Python lock, so a consumer may release it
/// from any thread.
pub struct Lease(Arc<Shared>);

impl Lease {
    /// `_held` proves the table is locked while the loan is counted.
    pub fn new(shared: &Arc<Shared>, _held: &MutexGuard<'_, Table>) -> Lease {
        shared.leases.fetch_add(1, Ordering::AcqRel);
        Lease(Arc::clone(shared))
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        self.0.leases.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Element types a buffer can have, in the `struct` module's spelling.
pub trait Element: Copy {
    const FORMAT: &'static CStr;
}
impl Element for i32 {
    const FORMAT: &'static CStr = c"i";
}
impl Element for u32 {
    const FORMAT: &'static CStr = c"I";
}
impl Element for u8 {
    const FORMAT: &'static CStr = c"B";
}

/// What keeps a buffer's memory alive.
enum Keep {
    Lent { _lease: Lease },
    Owned { _positions: Vec<u32> },
}

/// Read-only memory for Python's buffer protocol: `numpy.asarray(buffer)` and
/// `memoryview(buffer)` read it in place.
#[pyclass(frozen, module = "lance_graph_live")]
pub struct Buffer {
    at: *const c_void,
    len: ffi::Py_ssize_t,
    width: ffi::Py_ssize_t,
    format: &'static CStr,
    keep: Keep,
}

// SAFETY: the memory is read-only for as long as `keep` lives. `Lent` memory
// belongs to a table that refuses every change while the lease exists;
// `Owned` memory is a vector nothing else reaches.
unsafe impl Send for Buffer {}
// SAFETY: as above; no method writes.
unsafe impl Sync for Buffer {}

impl Buffer {
    fn over<T: Element>(data: &[T], keep: Keep) -> Buffer {
        Buffer {
            at: data.as_ptr().cast(),
            len: data.len() as ffi::Py_ssize_t,
            width: size_of::<T>() as ffi::Py_ssize_t,
            format: T::FORMAT,
            keep,
        }
    }

    /// `data` must be memory of the table `lease` was taken on.
    pub fn lent<T: Element>(data: &[T], lease: Lease) -> Buffer {
        Buffer::over(data, Keep::Lent { _lease: lease })
    }

    /// A lane of the table `lease` was taken on.
    pub fn of(lane: &LaneRef<'_>, lease: Lease) -> PyResult<Buffer> {
        match lane {
            LaneRef::I32(v) => Ok(Buffer::lent(v, lease)),
            LaneRef::U32(v) => Ok(Buffer::lent(v, lease)),
            _ => Err(PyBufferError::new_err("a lane width intake does not hold")),
        }
    }

    /// Moving the vector into `keep` does not move its elements.
    pub fn owned(positions: Vec<u32>) -> Buffer {
        let mut b = Buffer::over(&positions, Keep::Owned { _positions: vec![] });
        b.keep = Keep::Owned {
            _positions: positions,
        };
        b
    }
}

#[pymethods]
impl Buffer {
    fn __len__(&self) -> usize {
        self.len as usize
    }

    /// Whether this is the table's own memory.
    #[getter]
    fn borrowed(&self) -> bool {
        matches!(self.keep, Keep::Lent { .. })
    }

    /// Hands out a one-dimensional, contiguous, read-only view.
    ///
    /// # Safety
    /// Called by the interpreter with a `view` it owns.
    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        if view.is_null() {
            return Err(PyBufferError::new_err("no view given"));
        }
        // SAFETY: the interpreter passes a valid, writable view.
        let view = unsafe { &mut *view };
        view.obj = ptr::null_mut();
        if flags & ffi::PyBUF_WRITABLE == ffi::PyBUF_WRITABLE {
            return Err(PyBufferError::new_err("a lane is read-only; copy it"));
        }
        let this = slf.get();
        let asked = |flag: c_int| flags & flag == flag;
        view.buf = this.at.cast_mut();
        view.len = this.len * this.width;
        view.readonly = 1;
        view.itemsize = this.width;
        view.ndim = 1;
        view.format = if asked(ffi::PyBUF_FORMAT) {
            this.format.as_ptr().cast_mut()
        } else {
            ptr::null_mut()
        };
        // The two extents live in the object, which `view.obj` keeps alive.
        view.shape = if asked(ffi::PyBUF_ND) {
            ptr::from_ref(&this.len).cast_mut()
        } else {
            ptr::null_mut()
        };
        view.strides = if asked(ffi::PyBUF_STRIDES) {
            ptr::from_ref(&this.width).cast_mut()
        } else {
            ptr::null_mut()
        };
        view.suboffsets = ptr::null_mut();
        view.internal = ptr::null_mut();
        view.obj = Py::<Self>::from(slf).into_ptr();
        Ok(())
    }
}
