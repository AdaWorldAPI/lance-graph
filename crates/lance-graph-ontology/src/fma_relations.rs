//! FMA relations split by how many targets one class may have.
//!
//! Two kinds of belonging, kept apart:
//!
//! - **One home per axis (1:n).** A class belongs to one body region, one
//!   constitutional whole, one trunk it branches from, one vein it drains into
//!   ([`HomeAxis`]). Each axis is a tree and can be an address.
//! - **Membership nodes (m:n).** Being in a group is not a place. Each stated
//!   membership is a node of its own ([`MembershipNodes`]); the group is an
//!   ordinary FMA class with its own homes.
//!
//! The axes are not mixed: a class can have a home on several of them, and
//! that is not a conflict. Where FMA states several targets on *one* axis, the
//! most specific becomes the home and each other target becomes a node, so
//! homes and nodes together are exactly the stated relations.
//!
//! A class is its position in [`FmaRelations::classes`]. The digits of an IRI
//! are not used as a number: some FMA IRIs carry leading zeros.
//!
//! This is a cold reading of the file, not a store. No address or class id is
//! minted here.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;

use oxrdf::{NamedOrBlankNode, Term};
use oxrdfxml::RdfXmlParser;

use crate::hydrators::HydrateErr;

/// A relation in which a class has one home.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum HomeAxis {
    /// `regional_part_of`: the body region (arch of aorta in aorta).
    Region,
    /// `constitutional_part_of`: the whole it is a constituent of (a tissue in
    /// its organ).
    Constitution,
    /// `branch_of`: the trunk an artery or nerve leaves.
    Branch,
    /// `tributary_of`: the vein another vein feeds.
    Tributary,
}

impl HomeAxis {
    pub const ALL: [Self; 4] = [
        Self::Region,
        Self::Constitution,
        Self::Branch,
        Self::Tributary,
    ];
}

/// Why a membership node exists.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Via {
    /// `member_of`: the class is in a named group.
    MemberOf,
    /// A further target on an axis whose home is another class.
    Also(HomeAxis),
}

/// Many-to-many nodes as three lanes; node `i` is position `i` in each.
///
/// Members of a group and groups of a member are two filters over the same
/// lanes, never two lists.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MembershipNodes {
    pub member: Vec<u32>,
    pub group: Vec<u32>,
    pub via: Vec<Via>,
}

impl MembershipNodes {
    #[must_use]
    pub fn len(&self) -> usize {
        self.member.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.member.is_empty()
    }

    fn push(&mut self, member: u32, group: u32, via: Via) {
        self.member.push(member);
        self.group.push(group);
        self.via.push(via);
    }
}

/// The relations of one FMA file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FmaRelations {
    /// Class IRIs in ascending order.
    pub classes: Vec<String>,
    /// Per axis, one entry per class.
    homes: [Vec<Option<u32>>; 4],
    pub nodes: MembershipNodes,
    /// Stated relations left out: the target is the class itself or is not a
    /// declared class.
    pub skipped: usize,
}

const FMA: &str = "http://purl.org/sig/ont/fma/";

impl FmaRelations {
    /// Read a local copy of `fma.owl`.
    ///
    /// # Errors
    /// An unreadable or malformed file.
    pub fn read(path: &Path) -> Result<Self, HydrateErr> {
        let bytes = std::fs::read(path).map_err(|source| HydrateErr::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_rdf_xml(&bytes).map_err(|message| HydrateErr::Parse {
            path: path.to_path_buf(),
            message,
        })
    }

    /// Read RDF/XML in the shape FMA uses:
    /// `subClassOf [onProperty P; someValuesFrom C]`.
    ///
    /// # Errors
    /// The parser's message for malformed input.
    pub fn from_rdf_xml(bytes: &[u8]) -> Result<Self, String> {
        let mut classes = BTreeSet::new();
        let (mut property, mut target) = (HashMap::new(), HashMap::new());
        let mut restrictions = Vec::new();
        for t in RdfXmlParser::new().for_slice(bytes) {
            let t = t.map_err(|e| e.to_string())?;
            match (t.subject, t.predicate.as_str(), t.object) {
                (
                    NamedOrBlankNode::NamedNode(s),
                    "http://www.w3.org/1999/02/22-rdf-syntax-ns#type",
                    Term::NamedNode(o),
                ) if o.as_str() == "http://www.w3.org/2002/07/owl#Class" => {
                    classes.insert(s.into_string());
                }
                (
                    NamedOrBlankNode::NamedNode(s),
                    "http://www.w3.org/2000/01/rdf-schema#subClassOf",
                    Term::BlankNode(o),
                ) => restrictions.push((s.into_string(), o)),
                (
                    NamedOrBlankNode::BlankNode(s),
                    "http://www.w3.org/2002/07/owl#onProperty",
                    Term::NamedNode(o),
                ) => {
                    property.insert(s, o.into_string());
                }
                (
                    NamedOrBlankNode::BlankNode(s),
                    "http://www.w3.org/2002/07/owl#someValuesFrom",
                    Term::NamedNode(o),
                ) => {
                    target.insert(s, o.into_string());
                }
                _ => {}
            }
        }
        let classes: Vec<String> = classes.into_iter().collect();
        let at = |iri: &str| position(&classes, iri);
        let mut axes: [BTreeMap<u32, BTreeSet<u32>>; 4] = Default::default();
        let mut member_of: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
        let mut skipped = 0;
        for (s, b) in &restrictions {
            let (Some(p), Some(o)) = (property.get(b), target.get(b)) else {
                continue;
            };
            let into = match p.strip_prefix(FMA) {
                Some("regional_part_of") => &mut axes[HomeAxis::Region as usize],
                Some("constitutional_part_of") => &mut axes[HomeAxis::Constitution as usize],
                Some("branch_of") => &mut axes[HomeAxis::Branch as usize],
                Some("tributary_of") => &mut axes[HomeAxis::Tributary as usize],
                Some("member_of") => &mut member_of,
                _ => continue,
            };
            match (at(s), at(o)) {
                (Some(s), Some(o)) if s != o => {
                    into.entry(s).or_default().insert(o);
                }
                _ => skipped += 1,
            }
        }

        let mut nodes = MembershipNodes::default();
        for (member, groups) in &member_of {
            for group in groups {
                nodes.push(*member, *group, Via::MemberOf);
            }
        }
        let homes = HomeAxis::ALL.map(|axis| {
            let stated = &axes[axis as usize];
            let mut lane = vec![None; classes.len()];
            for (class, home) in most_specific(stated) {
                lane[class as usize] = home;
            }
            for (class, targets) in stated {
                for t in targets {
                    if lane[*class as usize] != Some(*t) {
                        nodes.push(*class, *t, Via::Also(axis));
                    }
                }
            }
            lane
        });
        Ok(Self {
            classes,
            homes,
            nodes,
            skipped,
        })
    }

    /// The position of a class.
    #[must_use]
    pub fn position(&self, iri: &str) -> Option<u32> {
        position(&self.classes, iri)
    }

    /// The one class this class belongs to on `axis`.
    #[must_use]
    pub fn home(&self, axis: HomeAxis, class: u32) -> Option<u32> {
        self.homes[axis as usize]
            .get(class as usize)
            .copied()
            .flatten()
    }

    /// The home lane of `axis`, one entry per class.
    #[must_use]
    pub fn homes(&self, axis: HomeAxis) -> &[Option<u32>] {
        &self.homes[axis as usize]
    }
}

fn position(classes: &[String], iri: &str) -> Option<u32> {
    classes
        .binary_search_by(|c| c.as_str().cmp(iri))
        .ok()
        .and_then(|i| u32::try_from(i).ok())
}

/// The deepest stated target of every class; ties go to the lowest position.
///
/// A class is placed once all its targets are placed, so a home is always
/// placed before the class and homes cannot form a cycle. Where the stated
/// relation has a cycle, the lowest class that already has a placed target
/// goes first (else the lowest class, without a home).
fn most_specific(stated: &BTreeMap<u32, BTreeSet<u32>>) -> BTreeMap<u32, Option<u32>> {
    let mut level: HashMap<u32, usize> = stated
        .values()
        .flatten()
        .filter(|t| !stated.contains_key(t))
        .map(|t| (*t, 0))
        .collect();
    let mut open: BTreeSet<u32> = stated.keys().copied().collect();
    let mut home = BTreeMap::new();
    while let Some(&lowest) = open.first() {
        let placed = |c: &&u32| stated[*c].iter().all(|t| level.contains_key(t));
        let mut ready: Vec<u32> = open.iter().filter(placed).copied().collect();
        if ready.is_empty() {
            let partly = |c: &&u32| stated[*c].iter().any(|t| level.contains_key(t));
            ready.push(open.iter().find(partly).copied().unwrap_or(lowest));
        }
        let round: Vec<_> = ready
            .into_iter()
            .map(|c| {
                let up = stated[&c]
                    .iter()
                    .filter_map(|t| level.get(t).map(|l| (*l, *t)))
                    .max_by_key(|&(l, t)| (l, std::cmp::Reverse(t)));
                (c, up)
            })
            .collect();
        for (c, up) in round {
            level.insert(c, up.map_or(0, |(l, _)| l + 1));
            home.insert(c, up.map(|(_, t)| t));
            open.remove(&c);
        }
    }
    home
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `(class, relation, target)` as FMA writes it.
    fn owl(links: &[(&str, &str, &str)]) -> FmaRelations {
        let mut names = BTreeSet::new();
        let mut body = String::new();
        for (s, p, o) in links {
            names.extend([*s, *o]);
            body += &format!(
                "<owl:Class rdf:about=\"{FMA}{s}\"><rdfs:subClassOf><owl:Restriction>\
                 <owl:onProperty rdf:resource=\"{FMA}{p}\"/>\
                 <owl:someValuesFrom rdf:resource=\"{FMA}{o}\"/>\
                 </owl:Restriction></rdfs:subClassOf></owl:Class>"
            );
        }
        for n in names {
            body += &format!("<owl:Class rdf:about=\"{FMA}{n}\"/>");
        }
        FmaRelations::from_rdf_xml(
            format!(
                "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\" \
                 xmlns:rdfs=\"http://www.w3.org/2000/01/rdf-schema#\" \
                 xmlns:owl=\"http://www.w3.org/2002/07/owl#\">{body}</rdf:RDF>"
            )
            .as_bytes(),
        )
        .expect("well formed")
    }

    fn name(r: &FmaRelations, c: u32) -> &str {
        &r.classes[c as usize][FMA.len()..]
    }

    fn home<'a>(r: &'a FmaRelations, axis: HomeAxis, class: &str) -> Option<&'a str> {
        let c = r.position(&format!("{FMA}{class}")).expect("declared");
        r.home(axis, c).map(|h| name(r, h))
    }

    fn nodes(r: &FmaRelations) -> Vec<String> {
        (0..r.nodes.len())
            .map(|i| {
                format!(
                    "{} {:?} {}",
                    name(r, r.nodes.member[i]),
                    r.nodes.via[i],
                    name(r, r.nodes.group[i])
                )
            })
            .collect()
    }

    #[test]
    fn groups_become_nodes_and_never_a_home() {
        let r = owl(&[
            ("gastrocnemius", "regional_part_of", "triceps_surae"),
            ("gastrocnemius", "member_of", "leg_muscles"),
            ("gastrocnemius", "member_of", "foot_extrinsics"),
            ("tibialis", "member_of", "leg_muscles"),
            ("tibialis", "nerve_supply", "nerve"),
        ]);
        assert_eq!(
            home(&r, HomeAxis::Region, "gastrocnemius"),
            Some("triceps_surae")
        );
        assert_eq!(home(&r, HomeAxis::Region, "tibialis"), None);
        assert_eq!(
            nodes(&r),
            [
                "gastrocnemius MemberOf foot_extrinsics",
                "gastrocnemius MemberOf leg_muscles",
                "tibialis MemberOf leg_muscles",
            ]
        );
    }

    #[test]
    fn homes_on_two_axes_are_not_a_conflict() {
        let r = owl(&[
            ("coronary", "constitutional_part_of", "heart"),
            ("coronary", "branch_of", "ascending_aorta"),
            ("saphenous", "tributary_of", "femoral_vein"),
        ]);
        assert_eq!(home(&r, HomeAxis::Constitution, "coronary"), Some("heart"));
        assert_eq!(
            home(&r, HomeAxis::Branch, "coronary"),
            Some("ascending_aorta")
        );
        assert_eq!(
            home(&r, HomeAxis::Tributary, "saphenous"),
            Some("femoral_vein")
        );
        assert!(r.nodes.is_empty());
    }

    #[test]
    fn the_most_specific_target_is_the_home_and_the_other_stays_as_a_node() {
        // `a_tree` sorts first, so position alone would pick it.
        let r = owl(&[
            ("vein", "tributary_of", "a_tree"),
            ("vein", "tributary_of", "cava"),
            ("cava", "tributary_of", "a_tree"),
        ]);
        assert_eq!(home(&r, HomeAxis::Tributary, "vein"), Some("cava"));
        assert_eq!(nodes(&r), ["vein Also(Tributary) a_tree"]);
    }

    #[test]
    fn a_stated_cycle_leaves_one_home_open_and_keeps_every_relation() {
        let r = owl(&[
            ("a", "regional_part_of", "b"),
            ("b", "regional_part_of", "a"),
            ("c", "regional_part_of", "b"),
            ("c", "regional_part_of", "c"),
        ]);
        assert_eq!(home(&r, HomeAxis::Region, "a"), None);
        assert_eq!(home(&r, HomeAxis::Region, "b"), Some("a"));
        assert_eq!(home(&r, HomeAxis::Region, "c"), Some("b"));
        assert_eq!(nodes(&r), ["a Also(Region) b"]);
        assert_eq!(r.skipped, 1);
    }
}
