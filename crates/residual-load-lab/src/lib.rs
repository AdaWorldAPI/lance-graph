//! One question, one engine: *how much more electricity does Germany need when
//! it gets a degree colder, and do wind and solar cover it?*
//!
//! Every data-touching step is a mask-RISC [`Program`]:
//!
//! | step | program |
//! |---|---|
//! | find the zone by type and name | [`Draft::bind`] → `Keep` |
//! | follow `generates` / `interconnector` | `Filter` on the edge table → `ScatterOrU32` |
//! | quarter-hours → days, stations → days | `GROUP BY` sum + count |
//! | calendar-adjusted slope | `GroupCrossPowerSumsI32`, one group per calendar cell |
//! | "25 worst days", "top quarter" | bisection over `Count` |
//! | overlap with a neighbour | `Count` of a conjunction |
//!
//! Grid and weather are never joined: both `GROUP BY`s write into a sink whose
//! index IS the day, so row `d` of every daily lane is the same day.
//!
//! [`Draft::bind`]: lance_graph_quack::bind::Draft::bind

pub mod calendar;
pub mod engine;
pub mod graph;
pub mod stats;
#[cfg(target_arch = "wasm32")]
pub mod wasm;

pub use lance_graph_mask_risc::Program;
