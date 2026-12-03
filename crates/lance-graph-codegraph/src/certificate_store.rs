//! Certificates placed on the codegraph store.
//!
//! A [`Certificate`] names its writer by the byte span of the writer function's definition and
//! by the crate revision the census read. [`Codegraph::attach_certificates`] places it on the
//! position whose `DEFINES` row has that span, and only when the store holds the same crate
//! revision: a certificate about other source (a mutant arm, an older or newer commit) is
//! handed back, never placed on code it was not computed on.
//!
//! The revision is FNV-1a 64 over the sorted `path\tfnv64\n` lines of the crate's
//! `<crate>.files.tsv` in the store directory, the same lines the census hashes from the LLBC.
//!
//! A committed [`Codegraph::refresh_crate`] removes every placed certificate: the store's
//! source changed, so the caller attaches again from certificates of the new revision.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use lance_graph_contract::class_view::ClassId;
use lance_graph_contract::epistemic_state5::{Certification3, Epi5Declarations, Epi5ReadError};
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
    /// The store directory could not be listed or a `files.tsv` read.
    Io(String),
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

/// `path -> crate revision` over every `<crate>.files.tsv` in `dir`.
fn revisions(dir: &Path) -> Result<BTreeMap<String, u64>, AttachRefusal> {
    let io = |e: std::io::Error| AttachRefusal::Io(format!("{}: {e}", dir.display()));
    let mut out = BTreeMap::new();
    for entry in fs::read_dir(dir).map_err(io)? {
        let path = entry.map_err(io)?.path();
        if !path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.ends_with(".files.tsv"))
        {
            continue;
        }
        let text = fs::read_to_string(&path).map_err(io)?;
        let mut cols = None;
        let mut lines = Vec::new();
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
                    lines.push((path.to_string(), format!("{path}\t{fnv}\n")));
                }
            }
        }
        let mut sorted: Vec<&str> = lines.iter().map(|(_, l)| l.as_str()).collect();
        sorted.sort_unstable();
        let revision = fnv1a(sorted.concat().as_bytes());
        for (path, _) in lines {
            out.insert(path, revision);
        }
    }
    Ok(out)
}

impl Codegraph {
    /// Place `certificates` on the store read from `dir`. All or nothing: a certificate of the
    /// store's own revision whose span no definition has refuses the call and places none.
    pub fn attach_certificates(
        &mut self,
        dir: &Path,
        certificates: Vec<Certificate>,
    ) -> Result<Attached, AttachRefusal> {
        let revisions = revisions(dir)?;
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
            match revisions.get(&c.file) {
                None => attached.file_not_read.push(c),
                Some(r) if *r != c.revision => attached.other_revision.push(c),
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
    /// declarations, entails `required`; as a mask of [`Codegraph::words`] words.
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
}
