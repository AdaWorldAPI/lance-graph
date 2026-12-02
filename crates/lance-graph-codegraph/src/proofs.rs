//! A read-only view of verifier verdicts: `<crate>.proofs.tsv`, written by Verus
//! (`--codegraph-out`, AdaWorldAPI fork), and `<crate>.models.tsv`, written by hand next to a
//! Verus model.
//!
//! A proofs file has one row per local `exec` or `proof` function of the verified crate
//! (version 1, columns `verdict spec mode def_path file start end`):
//!
//! - `verdict` is `VERIFIED`, `FAILED`, `ASSUMED` (an `external_body` function: its spec is
//!   trusted, not proven) or `UNCHECKED` (Verus sent no query for it).
//! - `spec` is `SPEC` when the function states a `requires`, `ensures` or `returns` clause, and
//!   `NO_SPEC` otherwise. A function without a spec verifies trivially, so `VERIFIED` with
//!   `NO_SPEC` proves nothing about it.
//!
//! A models file links functions of a model crate to the Codegraph functions they stand for
//! (version 1, columns `model subject target_file target_fnv64`). The link is a person's claim,
//! graded `ASSERTED`; what Verus proved is the model. Each link records the digest of the
//! target's source file when the link was written. When the target crate's `files.tsv` in the
//! same directory records another digest for that file, the link is stale: the code may no
//! longer be what the model describes.
//!
//! These rows are kept apart from the call rows, like the effects rows: they are never folded
//! into [`crate::Codegraph::impact`] or any mask, and nothing here reads or runs a proof.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

/// File-name suffix of a proofs file.
pub const PROOFS_SUFFIX: &str = ".proofs.tsv";
/// File-name suffix of a models file.
pub const MODELS_SUFFIX: &str = ".models.tsv";
/// File-name suffix of a crate's source-file digests.
const FILES_SUFFIX: &str = ".files.tsv";

const PROOFS_SCHEMA: &str = "#schema verdict\tspec\tmode\tdef_path\tfile\tstart\tend";
const MODELS_SCHEMA: &str = "#schema model\tsubject\ttarget_file\ttarget_fnv64";

/// What Verus reported for one function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// Every query for the function was valid.
    Verified,
    /// At least one query failed or ran out of resources.
    Failed,
    /// An `external_body` function: its spec is assumed, not proven.
    Assumed,
    /// No query was sent for the function.
    Unchecked,
}

impl Verdict {
    fn parse(s: &str) -> Option<Verdict> {
        match s {
            "VERIFIED" => Some(Verdict::Verified),
            "FAILED" => Some(Verdict::Failed),
            "ASSUMED" => Some(Verdict::Assumed),
            "UNCHECKED" => Some(Verdict::Unchecked),
            _ => None,
        }
    }
}

/// One function of a verified crate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProofRow {
    /// The crate, from the file name.
    pub krate: String,
    /// What Verus reported.
    pub verdict: Verdict,
    /// Whether the function states a spec.
    pub has_spec: bool,
    /// `exec` or `proof`.
    pub mode: String,
    /// The rustc def path, relative to the crate.
    pub def_path: String,
    /// The function's file and byte span; `None` when the row carries `- - -`.
    pub site: Option<(String, u32, u32)>,
}

impl ProofRow {
    /// Verified with a spec: the only row that proves something.
    pub fn proved(&self) -> bool {
        self.verdict == Verdict::Verified && self.has_spec
    }
}

/// One `MODELS` link: a model function and the Codegraph function it stands for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelLink {
    /// The model crate, from the file name.
    pub model_crate: String,
    /// The model function's def path in that crate.
    pub model: String,
    /// The Codegraph subject the model stands for.
    pub subject: String,
    /// The subject's source file, as the target crate's `files.tsv` records it.
    pub target_file: String,
    /// The digest of that file when the link was written.
    pub target_fnv64: u64,
}

/// Why a proofs or models file was refused. A file that does not match its format is refused
/// whole.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProofsRefusal {
    /// The directory or a file could not be read.
    Io(String),
    /// The `#version` line is not 1 (0 when absent or unparsable).
    Version {
        /// The file.
        file: String,
        /// The version found.
        found: u32,
    },
    /// The `#schema` line is not the format's.
    Schema {
        /// The file.
        file: String,
    },
    /// A data line with the wrong number of fields; 1-based line.
    Arity {
        /// The file.
        file: String,
        /// The offending line.
        line: usize,
    },
    /// A field outside the format: verdict, spec, site or digest; 1-based line.
    Field {
        /// The file.
        file: String,
        /// The offending line.
        line: usize,
    },
}

/// Whether a link still describes the code the Codegraph store was read from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Freshness {
    /// The target crate's `files.tsv` records the digest the link recorded.
    Fresh,
    /// It records another digest.
    Stale {
        /// The digest the link recorded.
        recorded: u64,
        /// The digest `files.tsv` records now.
        current: u64,
    },
    /// No `files.tsv` row for the target file was read: freshness is unknown.
    TargetNotRead,
}

/// What the model function behind one link reported.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ModelVerdict<'a> {
    /// The model crate's proofs file holds the function.
    Row(&'a ProofRow),
    /// The model crate's proofs file was read and has no row for the function.
    Missing,
    /// No proofs file was read for the model crate.
    ProofsNotRead,
}

/// One link with what was found for it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinkAnswer<'a> {
    /// The link.
    pub link: &'a ModelLink,
    /// What the model function reported.
    pub verdict: ModelVerdict<'a>,
    /// Whether the link still describes the code.
    pub freshness: Freshness,
}

impl LinkAnswer<'_> {
    /// The model function verified with a spec, and the link is fresh.
    pub fn holds(&self) -> bool {
        matches!(self.verdict, ModelVerdict::Row(r) if r.proved())
            && self.freshness == Freshness::Fresh
    }
}

/// What the read models say about one Codegraph function.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ModelAnswer<'a> {
    /// Every link to the function holds. Grade `MODEL-PROVED` for the claims, `ASSERTED` for
    /// the links: the proof is about the model, and a person claimed the model is the function.
    ModelProved(Vec<LinkAnswer<'a>>),
    /// At least one link does not hold; every link is listed with what was found.
    NotProved(Vec<LinkAnswer<'a>>),
    /// No read models file links the function. Not a verdict about it.
    NoModel,
}

/// Every proofs and models file of a directory, and the digests of the crates they target.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Proofs {
    rows: Vec<ProofRow>,
    links: Vec<ModelLink>,
    proof_crates: Vec<String>,
    digests: BTreeMap<String, BTreeMap<String, u64>>,
}

fn header(file: &str, lines: &mut std::str::Lines<'_>, schema: &str) -> Result<(), ProofsRefusal> {
    let found = lines
        .next()
        .and_then(|l| l.strip_prefix("#version "))
        .and_then(|v| v.trim().parse::<u32>().ok())
        .unwrap_or(0);
    if found != 1 {
        return Err(ProofsRefusal::Version {
            file: file.to_owned(),
            found,
        });
    }
    if lines.next() != Some(schema) {
        return Err(ProofsRefusal::Schema {
            file: file.to_owned(),
        });
    }
    Ok(())
}

fn parse_proofs(krate: &str, text: &str, rows: &mut Vec<ProofRow>) -> Result<(), ProofsRefusal> {
    let file = format!("{krate}{PROOFS_SUFFIX}");
    let mut lines = text.lines();
    header(&file, &mut lines, PROOFS_SCHEMA)?;
    for (i, l) in lines.enumerate() {
        let line = i + 3;
        if l.is_empty() {
            continue;
        }
        let f: Vec<&str> = l.split('\t').collect();
        let [verdict, spec, mode, def_path, path, start, end] = f[..] else {
            return Err(ProofsRefusal::Arity { file, line });
        };
        let field = || ProofsRefusal::Field {
            file: file.clone(),
            line,
        };
        let verdict = Verdict::parse(verdict).ok_or_else(field)?;
        let has_spec = match spec {
            "SPEC" => true,
            "NO_SPEC" => false,
            _ => return Err(field()),
        };
        if !matches!(mode, "exec" | "proof") || def_path.is_empty() {
            return Err(field());
        }
        let site = match (path, start.parse::<u32>(), end.parse::<u32>()) {
            ("-", _, _) if start == "-" && end == "-" => None,
            (p, Ok(s), Ok(e)) if p != "-" && s <= e => Some((p.to_owned(), s, e)),
            _ => return Err(field()),
        };
        rows.push(ProofRow {
            krate: krate.to_owned(),
            verdict,
            has_spec,
            mode: mode.to_owned(),
            def_path: def_path.to_owned(),
            site,
        });
    }
    Ok(())
}

fn parse_models(krate: &str, text: &str, links: &mut Vec<ModelLink>) -> Result<(), ProofsRefusal> {
    let file = format!("{krate}{MODELS_SUFFIX}");
    let mut lines = text.lines();
    header(&file, &mut lines, MODELS_SCHEMA)?;
    for (i, l) in lines.enumerate() {
        let line = i + 3;
        if l.is_empty() {
            continue;
        }
        let f: Vec<&str> = l.split('\t').collect();
        let [model, subject, target_file, fnv] = f[..] else {
            return Err(ProofsRefusal::Arity { file, line });
        };
        let target_fnv64 = u64::from_str_radix(fnv, 16).map_err(|_| ProofsRefusal::Field {
            file: file.clone(),
            line,
        })?;
        if model.is_empty() || subject.is_empty() || target_file.is_empty() {
            return Err(ProofsRefusal::Field { file, line });
        }
        links.push(ModelLink {
            model_crate: krate.to_owned(),
            model: model.to_owned(),
            subject: subject.to_owned(),
            target_file: target_file.to_owned(),
            target_fnv64,
        });
    }
    Ok(())
}

/// The `path -> fnv64` rows of a `files.tsv`. A file without the two columns reads as empty:
/// every link into that crate is then [`Freshness::TargetNotRead`], never fresh.
fn parse_digests(text: &str) -> BTreeMap<String, u64> {
    let mut out = BTreeMap::new();
    let mut cols: Option<(usize, usize)> = None;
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
        let Some((p, h)) = cols else { continue };
        let f: Vec<&str> = l.split('\t').collect();
        if let (Some(path), Some(Ok(fnv))) =
            (f.get(p), f.get(h).map(|v| u64::from_str_radix(v, 16)))
        {
            out.insert((*path).to_owned(), fnv);
        }
    }
    out
}

impl Proofs {
    /// Read every `<crate>.proofs.tsv` and `<crate>.models.tsv` of `dir`, in crate-name order,
    /// and the `files.tsv` of every crate a link targets.
    pub fn open(dir: &Path) -> Result<Proofs, ProofsRefusal> {
        let io = |e: std::io::Error| ProofsRefusal::Io(e.to_string());
        let mut proof_crates = Vec::new();
        let mut model_crates = Vec::new();
        for entry in fs::read_dir(dir).map_err(io)? {
            let name = entry.map_err(io)?.file_name();
            let Some(name) = name.to_str() else { continue };
            if let Some(stem) = name.strip_suffix(PROOFS_SUFFIX) {
                proof_crates.push(stem.to_owned());
            } else if let Some(stem) = name.strip_suffix(MODELS_SUFFIX) {
                model_crates.push(stem.to_owned());
            }
        }
        proof_crates.sort();
        model_crates.sort();
        let mut rows = Vec::new();
        for k in &proof_crates {
            let text = fs::read_to_string(dir.join(format!("{k}{PROOFS_SUFFIX}"))).map_err(io)?;
            parse_proofs(k, &text, &mut rows)?;
        }
        let mut links = Vec::new();
        for k in &model_crates {
            let text = fs::read_to_string(dir.join(format!("{k}{MODELS_SUFFIX}"))).map_err(io)?;
            parse_models(k, &text, &mut links)?;
        }
        let mut digests = BTreeMap::new();
        for link in &links {
            let target = crate_of(&link.subject).to_owned();
            if digests.contains_key(&target) {
                continue;
            }
            let path = dir.join(format!("{target}{FILES_SUFFIX}"));
            let table = match fs::read_to_string(&path) {
                Ok(text) => parse_digests(&text),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => BTreeMap::new(),
                Err(e) => return Err(io(e)),
            };
            digests.insert(target, table);
        }
        Ok(Proofs {
            rows,
            links,
            proof_crates,
            digests,
        })
    }

    /// Every proofs row, in crate then file order.
    pub fn rows(&self) -> &[ProofRow] {
        &self.rows
    }

    /// Every link, in crate then file order.
    pub fn links(&self) -> &[ModelLink] {
        &self.links
    }

    /// The row of the function whose span is exactly `file`, `start`, `end`: how a verified
    /// crate's own functions join a Codegraph `DEFINES` row. `None` when no row has that site.
    pub fn at_site(&self, file: &str, start: u32, end: u32) -> Option<&ProofRow> {
        self.rows.iter().find(|r| {
            r.site
                .as_ref()
                .is_some_and(|(f, s, e)| f == file && *s == start && *e == end)
        })
    }

    fn answer<'a>(&'a self, link: &'a ModelLink) -> LinkAnswer<'a> {
        let verdict = if !self.proof_crates.contains(&link.model_crate) {
            ModelVerdict::ProofsNotRead
        } else {
            self.rows
                .iter()
                .find(|r| r.krate == link.model_crate && r.def_path == link.model)
                .map_or(ModelVerdict::Missing, ModelVerdict::Row)
        };
        let freshness = match self
            .digests
            .get(crate_of(&link.subject))
            .and_then(|t| t.get(&link.target_file))
        {
            None => Freshness::TargetNotRead,
            Some(&current) if current == link.target_fnv64 => Freshness::Fresh,
            Some(&current) => Freshness::Stale {
                recorded: link.target_fnv64,
                current,
            },
        };
        LinkAnswer {
            link,
            verdict,
            freshness,
        }
    }

    /// What the read models say about `subject`.
    pub fn models_of(&self, subject: &str) -> ModelAnswer<'_> {
        let answers: Vec<LinkAnswer<'_>> = self
            .links
            .iter()
            .filter(|l| l.subject == subject)
            .map(|l| self.answer(l))
            .collect();
        if answers.is_empty() {
            ModelAnswer::NoModel
        } else if answers.iter().all(LinkAnswer::holds) {
            ModelAnswer::ModelProved(answers)
        } else {
            ModelAnswer::NotProved(answers)
        }
    }
}

/// A subject's crate is its first path segment.
fn crate_of(subject: &str) -> &str {
    subject.split("::").next().unwrap_or(subject)
}
