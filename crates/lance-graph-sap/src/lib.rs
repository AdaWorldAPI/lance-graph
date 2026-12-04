//! CATS boundary adapters. Names and source types live in the cold schema;
//! execution borrows the existing mask-RISC ABI. No SAP evaluator.
pub mod bind;
pub mod binder;
pub mod edge;
pub mod hotplug;
pub mod query;
pub mod schema;
