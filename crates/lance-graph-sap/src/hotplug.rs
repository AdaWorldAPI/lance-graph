//! The SAP consumer's hot-plug declaration: the whole registration surface
//! (`lance_graph_contract::hotplug`). OGAR's `sap_actions` table is the
//! authority; `tests/hotplug.rs` closes the loop against it.
//!
//! Two plugs, the erp-ledger shape:
//!
//! | plug | classids | covered |
//! |---|---|---|
//! | [`HOT_PLUG`] | `commercial_document` `0x0202` (reading-only canon storage: BKPF / VBRK heads), `sap_polyfill` `0x020D` (this consumer's seat) | the seat's three capabilities |
//! | [`READING_PLUG`] | `commercial_line_item` `0x0201` (BSEG / ACDOCA), `accounting_account` `0x0208` (SKA1 / SKB1), `billable_work_entry` `0x0103` (CATSDB) | none: a reading only |
//!
//! The reading ids cannot ride in [`HOT_PLUG`]: they carry no capability, and
//! a capability plug naming them is refused (`NoCapabilitiesFor`).

use lance_graph_contract::hotplug::HotPlug;

/// The consumer name the authority checks against `sap_actions`'
/// expected-executor list.
pub const CONSUMER: &str = "lance-graph-sap";

/// The capabilities this crate's executor covers: exactly the arms OGAR's
/// `sap_actions` declares on the `sap_polyfill` seat.
pub const COVERED_CAPABILITIES: &[&str] = &["record_time_entry", "read_entry", "emit_row"];

/// The capability plug: the SAP seat plus the canon storage domain its
/// documents are kept under.
pub const HOT_PLUG: HotPlug = HotPlug {
    consumer: CONSUMER,
    classids: &[0x0202, 0x020D],
    covered: COVERED_CAPABILITIES,
};

/// The reading plug: the shared concepts SAP rows are folded under.
pub const READING_PLUG: HotPlug = HotPlug {
    consumer: CONSUMER,
    classids: &[0x0201, 0x0208, 0x0103],
    covered: &[],
};
