//! The facial binding against the official FMA release.
//!
//! `fma.owl` is not in the repository (208 MB, licence not settled; see
//! `LICENSES/FMA.txt`), so the test is ignored:
//!
//! ```text
//! curl -L -o fma.owl http://purl.org/sig/ont/fma.owl
//! FMA_OWL=$PWD/fma.owl cargo test --release --manifest-path \
//!     crates/lance-graph-ontology/Cargo.toml --test fma_face_binding -- --ignored
//! ```
#![cfg(not(miri))]

use std::collections::{BTreeMap, BTreeSet, HashMap};

use lance_graph_contract::manifest::OGIT;
use lance_graph_contract::rail_geometry::RAIL_PAIR_LEVELS;
use lance_graph_ontology::fma_face::{
    Side, CERVICAL_SPINE, FACE_PARTS, HEAD_JOINT, JAW_JOINT, MANDIBLE, MUSCLES, SKULL,
};
use lance_graph_ontology::fma_relations::{FmaRelations, HomeAxis, Via};
use lance_graph_ontology::{fma_iri, hydrate_fma_from, OntologyRegistry};

/// Levels of a 16-level rail (one byte per level in a 16-byte register).
const HHTL16_LEVELS: usize = 16;

#[test]
#[ignore = "needs FMA_OWL (fma.owl 5.1.0)"]
fn every_bound_class_is_the_fma_class_it_names() {
    let path = std::path::PathBuf::from(std::env::var_os("FMA_OWL").expect("FMA_OWL"));
    let registry = OntologyRegistry::new_in_memory();
    let g = hydrate_fma_from(&path, &registry).expect("FMA hydrates");
    assert_eq!(g, OGIT::FMA_V1.0);
    let bundle = registry.bundle_for(g).expect("bundle");
    assert_eq!(bundle.inherits_from, Some(OGIT::DOLCE_V1.0));
    assert!(bundle.entity_count() > 100_000, "{}", bundle.entity_count());

    // Labels and the is_a parent, read from the same file.
    let bytes = std::fs::read(&path).expect("read");
    let (mut label, mut parent) = (HashMap::new(), HashMap::new());
    for t in oxrdfxml::RdfXmlParser::new().for_slice(&bytes) {
        let t = t.expect("triple");
        let oxrdf::NamedOrBlankNode::NamedNode(s) = &t.subject else {
            continue;
        };
        match (t.predicate.as_str(), &t.object) {
            ("http://www.w3.org/2000/01/rdf-schema#label", oxrdf::Term::Literal(l)) => {
                label.insert(s.as_str().to_string(), l.value().to_string());
            }
            ("http://www.w3.org/2000/01/rdf-schema#subClassOf", oxrdf::Term::NamedNode(o)) => {
                let old = parent.insert(s.as_str().to_string(), o.as_str().to_string());
                assert!(old.is_none(), "{s} has two is_a parents");
            }
            _ => {}
        }
    }
    let named = |fmaid: u32, want: &str| {
        let iri = fma_iri(fmaid);
        assert!(registry.resolve_iri_in(g, &iri).is_some(), "{iri}");
        assert_eq!(label.get(&iri).map(String::as_str), Some(want), "{iri}");
    };
    named(SKULL, "Skull");
    named(MANDIBLE, "Mandible");
    named(JAW_JOINT, "Temporomandibular joint");
    named(HEAD_JOINT, "Atlanto-occipital joint");
    named(CERVICAL_SPINE, "Cervical vertebral column");
    for m in &MUSCLES {
        named(m.fmaid, m.label);
        assert_eq!(
            parent.get(&fma_iri(m.fmaid)),
            Some(&fma_iri(m.unsided)),
            "{}",
            m.label
        );
        let (same, other) = match m.side {
            Side::Right => ("right", "left"),
            Side::Left => ("left", "right"),
        };
        assert!(m.label.to_lowercase().starts_with(same), "{}", m.label);
        for id in m.origins.iter().chain(m.insertions) {
            let name = label.get(&fma_iri(*id)).expect("declared").to_lowercase();
            let says = |side| name.split(' ').any(|w| w == side);
            assert!(!says(other), "{} -> {name}", m.label);
            // Where FMA has the class of the muscle's side, it is the one bound.
            assert!(
                says(same)
                    || !parent.iter().any(|(c, up)| *up == fma_iri(*id)
                        && label
                            .get(c)
                            .is_some_and(|l| l.to_lowercase().starts_with(same))),
                "{} -> {name} has a {same} class",
                m.label
            );
        }
    }
    for p in &FACE_PARTS {
        named(p.fmaid, p.label);
        let mut at = fma_iri(p.fmaid);
        let mut levels = 1;
        while let Some(up) = parent.get(&at) {
            at = up.clone();
            levels += 1;
        }
        println!("{:<22} {levels} is_a levels", p.label);
        assert!(
            levels > RAIL_PAIR_LEVELS && levels <= HHTL16_LEVELS,
            "{}: {levels} levels",
            p.label
        );
    }
}

/// Levels folded into the first byte.
const FOLD: usize = 5;

/// The 16-byte `is_a` rail over the whole ontology.
///
/// - Byte 0 names the ancestor at level [`FOLD`]; later bytes are `1 + child
///   index` (0 ends the chain).
/// - One subtree is still too deep, so its root gets a byte-0 entry of its own.
/// - Classes above level [`FOLD`] use one reserved byte-0 value and their plain
///   path.
#[test]
#[ignore = "needs FMA_OWL (fma.owl 5.1.0)"]
fn the_whole_is_a_tree_fits_sixteen_bytes_once_five_levels_are_folded() {
    let bytes = std::fs::read(std::env::var_os("FMA_OWL").expect("FMA_OWL")).expect("read");
    let (mut classes, mut parent) = (BTreeSet::new(), BTreeMap::new());
    let mut deepest_root = None;
    for t in oxrdfxml::RdfXmlParser::new().for_slice(&bytes) {
        let t = t.expect("triple");
        let oxrdf::NamedOrBlankNode::NamedNode(s) = &t.subject else {
            continue;
        };
        match (t.predicate.as_str(), &t.object) {
            ("http://www.w3.org/1999/02/22-rdf-syntax-ns#type", oxrdf::Term::NamedNode(o))
                if o.as_str() == "http://www.w3.org/2002/07/owl#Class" =>
            {
                classes.insert(s.as_str().to_string());
            }
            ("http://www.w3.org/2000/01/rdf-schema#subClassOf", oxrdf::Term::NamedNode(o)) => {
                parent.insert(s.as_str().to_string(), o.as_str().to_string());
            }
            ("http://www.w3.org/2000/01/rdf-schema#label", oxrdf::Term::Literal(l))
                if l.value() == "Segment of hollow tree organ" =>
            {
                deepest_root = Some(s.as_str().to_string());
            }
            _ => {}
        }
    }
    assert_eq!(classes.len(), 104_721);
    let deepest_root = deepest_root.expect("the deep subtree");

    // Child index in IRI order, and the chain from the root.
    let mut children: BTreeMap<Option<&str>, Vec<&str>> = BTreeMap::new();
    for c in &classes {
        let up = parent.get(c).filter(|p| classes.contains(*p));
        children.entry(up.map(String::as_str)).or_default().push(c);
    }
    let fan_out = children.values().map(Vec::len).max();
    assert_eq!(fan_out, Some(226), "a slot byte holds 255");
    let slot: HashMap<&str, u8> = children
        .values()
        .flat_map(|v| v.iter().enumerate())
        .map(|(i, c)| (*c, u8::try_from(i + 1).expect("one byte per level")))
        .collect();
    let chain = |c: &str| {
        let mut up = vec![c.to_string()];
        while let Some(p) = parent.get(up.last().expect("not empty")) {
            if !classes.contains(p) {
                break;
            }
            up.push(p.clone());
        }
        up.reverse();
        up
    };
    let chains: Vec<Vec<String>> = classes.iter().map(|c| chain(c)).collect();
    let at = |level: usize| {
        chains
            .iter()
            .filter(|c| c.len() == level)
            .map(|c| c[level - 1].clone())
            .collect::<BTreeSet<_>>()
    };
    // Five levels are the most one byte can name.
    let folded = at(FOLD);
    assert_eq!((folded.len(), at(FOLD + 1).len()), (233, 639));
    assert_eq!(chains.iter().map(Vec::len).max(), Some(24));

    let mut names: Vec<&str> = folded.iter().map(String::as_str).collect();
    names.push(&deepest_root);
    let byte_of = |c: &str| {
        names
            .iter()
            .position(|n| *n == c)
            .map(|i| u8::try_from(i + 1).expect("byte 0"))
    };
    let shallow = u8::try_from(names.len() + 1).expect("byte 0");

    let mut rails: BTreeMap<[u8; HHTL16_LEVELS], &str> = BTreeMap::new();
    let mut unfolded_fits = 0;
    for c in &chains {
        unfolded_fits += usize::from(c.len() <= HHTL16_LEVELS);
        let (first, from) = match c.iter().rposition(|x| *x == deepest_root) {
            Some(i) => (byte_of(&deepest_root).expect("named"), i + 1),
            None if c.len() >= FOLD => (byte_of(&c[FOLD - 1]).expect("named"), FOLD),
            None => (shallow, 0),
        };
        let mut rail = [0u8; HHTL16_LEVELS];
        rail[0] = first;
        assert!(c.len() - from < HHTL16_LEVELS, "{} levels", c.len());
        for (b, x) in rail[1..].iter_mut().zip(&c[from..]) {
            *b = slot[x.as_str()];
        }
        let class = c.last().expect("not empty");
        assert!(rails.insert(rail, class).is_none(), "{class} shares a rail");
    }
    assert_eq!(rails.len(), classes.len(), "every rail names one class");
    // Without folding 12 % of the classes do not fit.
    assert_eq!(unfolded_fits * 1000 / classes.len(), 881);
    println!("{} classes, {} byte-0 values", rails.len(), shallow);
}

/// Homes and membership nodes of the whole ontology.
///
/// - Together they are exactly the stated relations.
/// - Each home tree fits a 16-byte rail: two bytes name the whole at the top,
///   the rest is one child index per level.
#[test]
#[ignore = "needs FMA_OWL (fma.owl 5.1.0)"]
fn belonging_is_one_home_per_axis_and_groups_are_membership_nodes() {
    let path = std::path::PathBuf::from(std::env::var_os("FMA_OWL").expect("FMA_OWL"));
    let r = FmaRelations::read(&path).expect("FMA reads");
    assert_eq!(r.classes.len(), 104_721);

    let nodes = |via: Via| r.nodes.via.iter().filter(|v| **v == via).count();
    assert_eq!(nodes(Via::MemberOf), 4_542);
    let mut shape = Vec::new();
    for axis in HomeAxis::ALL {
        let homes = r.homes(axis);
        let housed = homes.iter().flatten().count();

        // Children of each class, then of the top (classes without a home that
        // someone lives in).
        let mut children: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        for (c, h) in homes.iter().enumerate() {
            if let Some(h) = h {
                children.entry(*h).or_default().push(c as u32);
            }
        }
        let tops: Vec<u32> = children
            .keys()
            .copied()
            .filter(|c| r.home(axis, *c).is_none())
            .collect();
        let slot: HashMap<u32, u8> = children
            .values()
            .flat_map(|v| v.iter().enumerate())
            .map(|(i, c)| (*c, u8::try_from(i + 1).expect("one byte per level")))
            .collect();
        let mut rails: BTreeSet<[u8; HHTL16_LEVELS]> = BTreeSet::new();
        let mut deepest = 0;
        for c in (0..r.classes.len() as u32).filter(|c| r.home(axis, *c).is_some()) {
            let (mut at, mut path) = (c, Vec::new());
            while let Some(up) = r.home(axis, at) {
                path.push(slot[&at]);
                at = up;
                assert!(path.len() < HHTL16_LEVELS, "{axis:?}: cycle or too deep");
            }
            path.reverse();
            let top = tops.binary_search(&at).expect("a top") + 1;
            let mut rail = [0u8; HHTL16_LEVELS];
            rail[0] = u8::try_from(top / 256).expect("two bytes name the top");
            rail[1] = (top % 256) as u8;
            deepest = deepest.max(2 + path.len());
            rail[2..2 + path.len()].copy_from_slice(&path);
            assert!(rails.insert(rail), "two classes share a rail");
        }
        assert_eq!(rails.len(), housed);
        shape.push((housed, nodes(Via::Also(axis)), tops.len(), deepest));
    }
    // (classes with a home, further targets kept as nodes, tops, longest rail)
    assert_eq!(
        shape,
        [
            (24_852, 2_817, 3_598, 12),
            (19_455, 2_063, 4_414, 11),
            (6_689, 348, 413, 11),
            (1_064, 74, 42, 11),
        ]
    );
    // Homes plus further targets are the stated relations on every axis,
    // counted by a separate reader (Python, ElementTree).
    let stated: Vec<usize> = shape.iter().map(|s| s.0 + s.1).collect();
    assert_eq!(stated, [27_669, 21_518, 7_037, 1_138]);
    assert_eq!(r.skipped, 3);

    let mut ungrouped = 0;
    let class = |fmaid: u32| r.position(&fma_iri(fmaid)).expect("declared");
    let groups_of = |c: u32| -> BTreeSet<u32> {
        (0..r.nodes.len())
            .filter(|i| r.nodes.member[*i] == c && r.nodes.via[*i] == Via::MemberOf)
            .map(|i| r.nodes.group[i])
            .collect()
    };
    for m in &MUSCLES {
        let (sided, both) = (groups_of(class(m.fmaid)), groups_of(class(m.unsided)));
        assert!(sided.len() >= 2, "{}: {} groups", m.label, sided.len());
        ungrouped += usize::from(both.is_empty());
    }
    // Unsided, eight of these 18 bindings had no group.
    assert_eq!(ungrouped, 8);
    // Body part: posterior part of leg (the calf) > leg > free lower limb.
    assert_eq!(r.home(HomeAxis::Region, class(24984)), Some(class(24979)));
    assert_eq!(r.home(HomeAxis::Region, class(24979)), Some(class(24879)));
    // Vessels: arch of aorta in aorta; great saphenous vein feeds the femoral.
    assert_eq!(r.home(HomeAxis::Region, class(3768)), Some(class(3734)));
    assert_eq!(
        r.home(HomeAxis::Tributary, class(21376)),
        Some(class(21185))
    );
    // Left mentalis states no home. Its four groups place it, because the group
    // "Musculature of face" has one: the face.
    let mentalis = class(46827);
    assert!(HomeAxis::ALL.iter().all(|a| r.home(*a, mentalis).is_none()));
    let groups = groups_of(mentalis);
    let (face_muscles, face) = (class(71288), class(24728));
    assert_eq!(groups.len(), 4);
    assert!(groups.contains(&face_muscles));
    assert_eq!(r.home(HomeAxis::Constitution, face_muscles), Some(face));
}
