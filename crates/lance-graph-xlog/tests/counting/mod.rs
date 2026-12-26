//! A global allocator that counts what the calling thread allocates. It is
//! installed per test binary by declaring this module.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

struct Counting;
thread_local! {
    /// Allocations and bytes of this thread. A process-wide count would also
    /// see the test harness reporting and starting tests on its own thread.
    static SEEN: Cell<(u64, u64)> = const { Cell::new((0, 0)) };
}

/// Allocations this thread has made so far, and their bytes.
pub fn seen() -> (u64, u64) {
    SEEN.with(Cell::get)
}

// SAFETY: forwards every call to `System` unchanged; only counts.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        // Fails only while the thread is being torn down.
        let _ = SEEN.try_with(|s| {
            let (n, bytes) = s.get();
            s.set((n + 1, bytes + l.size() as u64));
        });
        // SAFETY: the caller's contract is passed through to `System`.
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        // SAFETY: as above.
        unsafe { System.dealloc(p, l) }
    }
}

#[global_allocator]
static A: Counting = Counting;
