//! Closes the hot-plug loop against the authority: the SAP reading plug
//! activates through `OgarAuthority` and every plugged concept reads
//! plug-and-play V3; the dormant `sap_polyfill` seat carries no capability.

use lance_graph_contract::canonical_node::ReadMode;
use lance_graph_contract::hotplug::{ActivationDrift, CapabilityAuthority, HotPlug};
use lance_graph_contract::ogar_codebook::canonical_concept_id;
use lance_graph_ogar::OgarAuthority;
use lance_graph_sap::hotplug::{CONSUMER, READING_PLUG};

#[test]
fn the_reading_plug_activates_without_capabilities() {
    let act = OgarAuthority
        .activate(&READING_PLUG)
        .expect("reading plug drifted from the authoritative OGAR codebook");
    assert!(act.capabilities.is_empty());
    for &id in READING_PLUG.classids {
        assert_eq!(act.read_mode_for(id), Ok(ReadMode::PLUG_AND_PLAY_V3));
    }
    // Not plugged, so no reading.
    assert!(act.read_mode_for(0x0204).is_err());
}

/// The dormant seat: claiming a capability on `0x020D` is refused by name,
/// and SAP time-entry behaviour is not this crate's to execute.
#[test]
fn the_dormant_sap_seat_carries_no_capability() {
    let seat = HotPlug {
        consumer: CONSUMER,
        classids: &[0x020D],
        covered: &["record_time_entry"],
    };
    assert_eq!(
        OgarAuthority.activate(&seat),
        Err(ActivationDrift::NoCapabilitiesFor(0x020D))
    );
}

/// The literal ids name the concepts the module doc says they do, by the
/// contract's own mirror, so a moved id fails here before it misroutes.
#[test]
fn the_plugged_ids_are_the_named_concepts() {
    for (concept, id) in [
        ("commercial_document", 0x0202),
        ("commercial_line_item", 0x0201),
        ("accounting_account", 0x0208),
        ("billable_work_entry", 0x0103),
        ("sap_polyfill", 0x020D),
    ] {
        assert_eq!(canonical_concept_id(concept), Some(id), "{concept}");
    }
}
