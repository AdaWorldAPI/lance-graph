//! Certificates placed on the codegraph store.
//!
//! A [`Certificate`] names its writer by the byte span of the writer function's definition and
//! by the crate revision the census read. [`Codegraph::attach_certificates`] places it on the
//! position whose `DEFINES` row has that span, and only when the store holds the same crate
//! revision: a certificate about other source (a mutant arm, an older or newer commit) is
//! handed back, never placed on code it was not computed on.
//!
//! The revision is FNV-1a 64 over the sorted `path\tfnv64\n` lines of the crate's
//! `<crate>.files.tsv`, the same lines the census hashes from the LLBC. It is read with the
//! crate's rows, at [`Codegraph::open`] and at a committed refresh, so a certificate is checked
//! against the source of the resident rows, never against the directory as it is later.
//!
//! A committed [`Codegraph::refresh_crate`] removes every placed certificate: the store's
//! source changed, so the caller attaches again from certificates of the new revision.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use lance_graph_contract::class_view::ClassId;
use lance_graph_contract::epistemic_state5::{
    Certification3, Epi5Declarations, Epi5ReadError, Topology2,
};
use lance_graph_contract::rail_geometry::RailAxis;

use crate::certificate::{read, Certificate};
use crate::graph::{Codegraph, Pos};

/// What [`Codegraph::attach_certificates`] did with each certificate.
#[derive(Debug, Default)]
pub struct Attached {
    /// Certificates placed, each on every position whose definition has its span.
    pub placed: usize,
    /// Certificates of another revision of a crate the store holds.
    pub other_revision: Vec<Certificate>,
    /// Certificates whose file is in no `<crate>.files.tsv` of the store directory.
    pub file_not_read: Vec<Certificate>,
}

/// Why nothing was attached.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AttachRefusal {
    /// The store holds the certificate's crate revision but no definition with its span: the
    /// census and the store disagree about the same source.
    Unplaced {
        /// The arm.
        arm: String,
        /// The writer, as the census names it.
        writer: String,
        /// `file start end` of the span looked for.
        span: String,
    },
}

/// FNV-1a 64.
fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// A crate's source revision as its `<crate>.files.tsv` records it: the digest the census
/// writes, and the paths it covers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Revision {
    /// FNV-1a 64 over the sorted `path\tfnv64\n` lines.
    pub digest: u64,
    /// The files listed.
    pub paths: Vec<String>,
}

impl Revision {
    /// Read `<krate>.files.tsv` in `dir`; `None` when there is none or it lists no file.
    pub fn read(dir: &Path, krate: &str) -> std::io::Result<Option<Revision>> {
        let text = match fs::read_to_string(dir.join(format!("{krate}.files.tsv"))) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e),
        };
        let mut cols = None;
        let mut lines = Vec::new();
        let mut paths = Vec::new();
        for l in text.lines() {
            if let Some(s) = l.strip_prefix("#schema ") {
                let names: Vec<&str> = s.split('\t').collect();
                cols = names
                    .iter()
                    .position(|c| *c == "path")
                    .zip(names.iter().position(|c| *c == "fnv64"));
                continue;
            }
            if l.starts_with('#') || l.is_empty() {
                continue;
            }
            let f: Vec<&str> = l.split('\t').collect();
            if let Some((p, h)) = cols {
                if let (Some(path), Some(fnv)) = (f.get(p), f.get(h)) {
                    lines.push(format!("{path}\t{fnv}\n"));
                    paths.push((*path).to_owned());
                }
            }
        }
        if paths.is_empty() {
            return Ok(None);
        }
        lines.sort_unstable();
        Ok(Some(Revision {
            digest: fnv1a(lines.concat().as_bytes()),
            paths,
        }))
    }
}

impl Codegraph {
    /// Place `certificates` on the resident store. All or nothing: a certificate of the
    /// store's own revision whose span no definition has refuses the call and places none.
    pub fn attach_certificates(
        &mut self,
        certificates: Vec<Certificate>,
    ) -> Result<Attached, AttachRefusal> {
        let revision_of = |file: &str| {
            self.revisions
                .values()
                .find(|r| r.paths.iter().any(|p| p == file))
                .map(|r| r.digest)
        };
        let mut defines: BTreeMap<(&str, u32, u32), Vec<Pos>> = BTreeMap::new();
        for row in 0..self.rows() {
            if self.row_predicate(row) != "DEFINES" {
                continue;
            }
            if let (Some(site), Some(p)) = (self.site(row), self.pos(self.row_subject(row))) {
                defines.entry(site).or_default().push(p);
            }
        }
        let mut attached = Attached::default();
        let mut staged = Vec::new();
        for c in certificates {
            match revision_of(&c.file) {
                None => attached.file_not_read.push(c),
                Some(r) if r != c.revision => attached.other_revision.push(c),
                Some(_) => {
                    let Some(ps) = defines.get(&(c.file.as_str(), c.start, c.end)) else {
                        return Err(AttachRefusal::Unplaced {
                            span: format!("{} {} {}", c.file, c.start, c.end),
                            arm: c.arm,
                            writer: c.writer,
                        });
                    };
                    staged.extend(ps.iter().map(|&p| (p, c.clone())));
                    attached.placed += 1;
                }
            }
        }
        self.certificates.extend(staged);
        self.certificates.sort_by_key(|(p, _)| *p);
        Ok(attached)
    }

    /// The certificates placed on `p`.
    pub fn certificates_at(&self, p: Pos) -> impl Iterator<Item = &Certificate> {
        let from = self.certificates.partition_point(|(q, _)| *q < p);
        self.certificates[from..]
            .iter()
            .take_while(move |(q, _)| *q == p)
            .map(|(_, c)| c)
    }

    /// The positions holding a certificate in `lane` whose certification, read through the
    /// declarations, entails `required`; as a mask of [`Codegraph::words`] words. It counts
    /// certificates of every invariant on the store; [`Codegraph::licence`] filters by one.
    pub fn certified(
        &self,
        declarations: &Epi5Declarations,
        class: ClassId,
        rail: RailAxis,
        lane: u8,
        required: Certification3,
    ) -> Result<Vec<u64>, Epi5ReadError> {
        let mut mask = vec![0u64; self.words()];
        for (p, c) in &self.certificates {
            let (l, state) = read(declarations, class, rail, c.edge)?;
            if l == lane && state.certification().entails(required) {
                mask[*p as usize / 64] |= 1 << (p % 64);
            }
        }
        Ok(mask)
    }

    /// Whether the invariant the placed certificates are about licenses a rewrite that rests
    /// on it: every lane-0 certificate on the store must entail `required`, and at least one
    /// must be placed. A census of another revision places nothing, so it never licenses.
    /// `revision` is the digest of the code to be rewritten (computed the way the census
    /// computes it); it must be the store's, or the certificates say nothing about that code.
    ///
    /// Only certificates about `invariant` count: a store may hold several censuses, and a
    /// certificate about one invariant is no evidence for another. Of those, only the ones of
    /// `revision` are counted as writers: in a store of several crates, another crate's
    /// certificates are not evidence about this code. Any lane-0 certificate of the invariant
    /// below `required` still refuses, whatever its crate: the licence fails closed.
    pub fn licence(
        &self,
        declarations: &Epi5Declarations,
        class: ClassId,
        rail: RailAxis,
        invariant: &str,
        required: Certification3,
        revision: u64,
    ) -> Result<Licence, LicenceRefusal> {
        // The certificates speak for the store's revision only; code of any other revision,
        // even a sibling arm with the same writers, may break the invariant they certify.
        if !self.revisions.values().any(|r| r.digest == revision) {
            return Err(LicenceRefusal::OtherRevision { asked: revision });
        }
        let mut writers = 0usize;
        let mut weakest: Option<Certification3> = None;
        let mut rests_on_lemma = false;
        for (_, c) in self
            .certificates
            .iter()
            .filter(|(_, c)| c.invariant == invariant)
        {
            let (lane, state) =
                read(declarations, class, rail, c.edge).map_err(LicenceRefusal::Read)?;
            if lane != 0 {
                continue;
            }
            let got = state.certification();
            if !got.entails(required) {
                return Err(LicenceRefusal::Below {
                    writer: c.writer.clone(),
                    site: c.site.clone(),
                    certification: got,
                });
            }
            if c.revision != revision {
                continue;
            }
            writers += 1;
            rests_on_lemma |= !matches!(
                state.topology(),
                Topology2::Direct | Topology2::IndirectKnown
            );
            weakest = Some(match weakest {
                Some(w) if got.entails(w) => w,
                _ => got,
            });
        }
        match weakest {
            Some(weakest) => Ok(Licence {
                writers,
                weakest,
                rests_on_lemma,
            }),
            None => Err(LicenceRefusal::NoCertificates),
        }
    }
}

/// A rewrite resting on the certified invariant may be emitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Licence {
    /// Lane-0 certificates read (one per writer site and callee).
    pub writers: usize,
    /// The weakest certification among them.
    pub weakest: Certification3,
    /// Some certificate reaches the invariant through a pattern-checked or untraced step
    /// (`IndirectUnknown` or `Unknown`), not a proof.
    pub rests_on_lemma: bool,
}

/// Why [`Codegraph::licence`] refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LicenceRefusal {
    /// The code to be rewritten is not of the store's revision.
    OtherRevision {
        /// The revision asked about.
        asked: u64,
    },
    /// No lane-0 certificate about the invariant is placed: no census of it for the store's
    /// revision was attached.
    NoCertificates,
    /// A lane-0 certificate is below the required rung.
    Below {
        /// The writer.
        writer: String,
        /// Its site.
        site: String,
        /// What it earned.
        certification: Certification3,
    },
    /// A certificate could not be read through the declarations.
    Read(Epi5ReadError),
}
