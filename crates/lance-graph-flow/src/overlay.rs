//! LG-COG-001 P4: the teacher's alternatives as resident thoughts, replayed
//! and never landed.
//!
//! Each alternative plan becomes one ThoughtGit thought: a slot in W1..=63
//! over W0 (main), from ThoughtGit's own [`SlotPool`]. A plan that refines
//! another branches from it, so [`Overlay::lineage`] reads the W1 → W2 path
//! back to main. Nothing else is kept:
//!
//! - a [`Thought`] is an address, the thought's generation-checked [`Slot`]
//!   and the store-issued [`MethodRef`]; it holds no result;
//! - [`Overlay::replay`] checks the slot's generation, then hands the
//!   `MethodRef` to the caller's runner, which re-admits it, re-borrows the
//!   bag and runs it again: a full recompute, every time;
//! - [`Overlay::discard`] frees the slot. There is no landing path here: no
//!   writer, no thought table, no W0 write.
//!
//! When all 63 lanes are live, the pool makes room by its own policy (FIFO
//! or least used, squashing a dependency chain instead of losing it); a
//! thought whose slot gave way is refused as [`Stale`] from then on.
//!
//! The slot is the state. Nothing is written about a thought: no receipt, no
//! witness, no verification result in its `CausalEdge64` (the pool sets that,
//! W = its lane). What a thought answers is what replaying it computes.

use lance_graph_contract::thought_lane::ThoughtLane;
use lance_graph_dt64::MethodRef;
use lance_graph_thought_git::slots::{Eviction, Pressure, Slot, SlotPool, Stale};

/// One placed alternative: where it lives and what it runs. An address only.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Thought {
    pub slot: Slot,
    pub method: MethodRef,
}

/// The resident overlay: ThoughtGit's slot pool, nothing more.
#[derive(Debug, Clone)]
pub struct Overlay {
    pool: SlotPool,
}

impl Overlay {
    /// An empty overlay; when full, the pool makes room by `policy`.
    #[must_use]
    pub fn new(policy: Eviction) -> Overlay {
        Overlay {
            pool: SlotPool::new(policy),
        }
    }

    /// Live thoughts.
    #[must_use]
    pub fn live(&self) -> usize {
        self.pool.live()
    }

    /// Place alternative `plan` as a thought, from main or from the thought it
    /// refines. Returns the thought and, when the pool was full, how it made
    /// room.
    ///
    /// # Errors
    /// [`Stale`] when `refines` is no longer live.
    pub fn place(
        &mut self,
        plan: u32,
        refines: Option<&Thought>,
        method: MethodRef,
    ) -> Result<(Thought, Option<Pressure>), Stale> {
        let (slot, pressure) = self.pool.branch(plan, refines.map(|r| r.slot))?;
        Ok((Thought { slot, method }, pressure))
    }

    /// Replay the thought: refuse a stale thought, record the use, and run
    /// its method through `run` (a full recompute).
    ///
    /// # Errors
    /// [`Stale`] when the thought's slot was freed, squashed or evicted.
    pub fn replay<T>(
        &mut self,
        r: &Thought,
        run: impl FnOnce(&MethodRef) -> T,
    ) -> Result<T, Stale> {
        self.pool.touch(r.slot)?;
        Ok(run(&r.method))
    }

    /// The thought's lanes back to main: `[W(self), …, W0]`.
    ///
    /// # Errors
    /// [`Stale`] as for [`replay`](Self::replay).
    pub fn lineage(&self, r: &Thought) -> Result<Vec<ThoughtLane>, Stale> {
        self.pool.lineage(r.slot)
    }

    /// Discard the thought: free its slot. Nothing is landed.
    ///
    /// # Errors
    /// [`Stale`] as for [`replay`](Self::replay).
    pub fn discard(&mut self, r: &Thought) -> Result<(), Stale> {
        self.pool.free(r.slot)
    }
}
