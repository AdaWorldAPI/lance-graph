//! The SAP crate's hot-plug declaration (`lance_graph_contract::hotplug`).
//!
//! This crate declares a **reading only**. It executes no capability: SAP
//! behaviour is alias tables over the ERP table's methods on the
//! `erp_polyfill` seat (`0x020C`), under the one ERP polyfill lens
//! `0x020C_F000`, executed by `erp-ledger` (erp-rs
//! `docs/proposals/sap-adapters-as-dt64-polyfill.md` §P0 decisions 2 and 3).
//! This crate's part there is the cold binder and the BAPI row sink, which
//! are host functions, not capabilities.
//!
//! | plug | classids | covered |
//! |---|---|---|
//! | [`READING_PLUG`] | `commercial_document` `0x0202` (BKPF / VBRK heads), `commercial_line_item` `0x0201` (BSEG / ACDOCA), `accounting_account` `0x0208` (SKA1 / SKB1), `billable_work_entry` `0x0103` (CATSDB) | none |
//!
//! `sap_polyfill` (`0x020D`) is minted but dormant: no table maps to it, so
//! it is not plugged here.

use lance_graph_contract::hotplug::HotPlug;

/// The consumer name the authority sees.
pub const CONSUMER: &str = "lance-graph-sap";

/// The reading plug: the shared concepts SAP rows are folded under. It covers
/// no capability (D-HPR-8), so the capability join is never consulted.
pub const READING_PLUG: HotPlug = HotPlug {
    consumer: CONSUMER,
    classids: &[0x0202, 0x0201, 0x0208, 0x0103],
    covered: &[],
};
