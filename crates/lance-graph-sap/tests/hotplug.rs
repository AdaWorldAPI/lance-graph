//! Closes the hot-plug loop against the authority: both SAP plugs activate
//! through `OgarAuthority`, and every plugged concept reads plug-and-play V3.
//! Drift on either side (a renamed capability, a dropped mint, a moved id)
//! bangs here by name.

use lance_graph_contract::canonical_node::ReadMode;
use lance_graph_contract::hotplug::CapabilityAuthority;
use lance_graph_contract::ogar_codebook::canonical_concept_id;
use lance_graph_ogar::OgarAuthority;
use lance_graph_sap::hotplug::{COVERED_CAPABILITIES, HOT_PLUG, READING_PLUG};

#[test]
fn the_capability_plug_activates_with_exactly_the_covered_capabilities() {
    let act = OgarAuthority
        .activate(&HOT_PLUG)
        .expect("hot-plug drifted from the authoritative OGAR tables");
    let mut want: Vec<&str> = COVERED_CAPABILITIES.to_vec();
    want.sort_unstable();
    assert_eq!(act.capabilities, want);
    for &id in HOT_PLUG.classids {
        assert_eq!(act.read_mode_for(id), Ok(ReadMode::PLUG_AND_PLAY_V3));
    }
}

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

/// The literal ids name the concepts the module doc says they do, by the
/// contract's own mirror, so a moved id fails here before it misroutes.
#[test]
fn the_plugged_ids_are_the_named_concepts() {
    for (concept, id) in [
        ("commercial_document", 0x0202),
        ("sap_polyfill", 0x020D),
        ("commercial_line_item", 0x0201),
        ("accounting_account", 0x0208),
        ("billable_work_entry", 0x0103),
    ] {
        assert_eq!(canonical_concept_id(concept), Some(id), "{concept}");
    }
}
