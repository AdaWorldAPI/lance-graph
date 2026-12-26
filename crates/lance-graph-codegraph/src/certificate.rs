//! Verdicts as `CausalEdge64` certificates: one edge per (writer, invariant), with the
//! verdict's grade in bits 59..63 (`EpistemicState5`) and its arm in the W lane (bits 53..58).
//!
//! Two sources feed it:
//!
//! - a census file, `<name>.census.tsv`, written by the KAF-1 writer census
//!   (`.claude/probes/2026-12-02-kaf1-diff-equivalence/census.py --certificate-out`), one row
//!   per writer site and arm (version 3, columns `arm invariant writer callee site holds route
//!   revision file start end`: `invariant` names what the row certifies (the KAF-1 census writes
//!   `kaf1.canonical_delta`: every stored delta is canonical), so certificates of different
//!   invariants sharing one store are never read as evidence for each other; `revision` is the
//!   census's crate revision, FNV-1a 64 over the sorted
//!   `path\tfnv64\n` lines of the crate's files, and `file start end` the byte span of the
//!   writer function's definition, as `ruff_charon` writes it on that function's `DEFINES` row);
//! - a runs file, `<name>.runs.tsv`, one row per arm (version 1, columns `arm kind lane
//!   preregistered oracle_agrees intervention`): written by `rerun.sh` from what it measured
//!   (`derive_runs.py`), or, for the two oldest fixtures, by hand from the probe's report;
//!
//! and a Verus row from [`crate::proofs`] maps the same way.
//!
//! # The evidence ladder (decided 2026-12-03)
//!
//! Certification is cumulative, each level needing the one below:
//!
//! | evidence | `Certification3` |
//! |---|---|
//! | the verdict does not hold | `Open` |
//! | it holds statically (census SAFE in a PROVED run, Verus verified with a spec) | `Supports` |
//! | and the run was preregistered and an execution oracle agreed with it | `CausalCandidate` |
//! | and an intervention was observed: a mutant arm made the oracle diverge and the census refuse it, and disabling the rule flipped the census | `Causes` |
//!
//! `Associated` and `Related` are not produced: no source here reports a weaker-than-static
//! grade. Topology is how the verdict reaches the invariant:
//!
//! | route | `Topology2` |
//! |---|---|
//! | `DIRECT`: the checker read the write itself and needs no other fact | `Direct` |
//! | `KNOWN`: traced through named, checked intermediates | `IndirectKnown` |
//! | `LEMMA`: rests on a step that is pattern-checked or asserted, not proved | `IndirectUnknown` |
//! | `UNKNOWN`: the checker could not trace it | `Unknown` |
//!
//! # Lanes
//!
//! The arm's lane goes in W: the unmodified code is lane 0 (the givens) and each mutant arm
//! is its own hypothesis lane, 1..=63, so a certificate about a hypothetical edit never sits
//! with the facts about the code as it is.
//!
//! # Reading
//!
//! The code in bits 59..63 means nothing without a declaration. [`read`] projects it through
//! `lance_graph_contract::epistemic_state5::Epi5Declarations`, which refuses an undeclared
//! class. This module mints no class: the caller supplies the class the edges belong to.
//!
//! The S, P and O bytes and every other field are left as the caller's edge had them: the
//! row (writer, site) carries which writer the edge is about, because assigning palette
//! indices to writers would need a codebook this module does not own.

use std::fs;
use std::path::Path;

use causal_edge::edge::CausalEdge64;
use lance_graph_contract::band_reading::EdgeProvenance;
use lance_graph_contract::class_view::ClassId;
use lance_graph_contract::epistemic_state5::{
    Certification3, Epi5Declarations, Epi5Gen, Epi5ReadError, EpistemicState5, Topology2,
};
use lance_graph_contract::rail_geometry::RailAxis;

use crate::proofs::ProofRow;

/// File-name suffix of a census file.
pub const CENSUS_SUFFIX: &str = ".census.tsv";
/// File-name suffix of a runs file.
pub const RUNS_SUFFIX: &str = ".runs.tsv";

const CENSUS_VERSION: &str = "#version 3";
const CENSUS_SCHEMA: &str =
    "#schema arm\tinvariant\twriter\tcallee\tsite\tholds\troute\trevision\tfile\tstart\tend";
const RUNS_VERSION: &str = "#version 1";
const RUNS_SCHEMA: &str = "#schema arm\tkind\tlane\tpreregistered\toracle_agrees\tintervention";

/// The highest W lane (6 bits).
pub const MAX_LANE: u8 = 63;

/// How a verdict reaches the invariant it is about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Route {
    /// The checker read the write itself.
    Direct,
    /// Through named intermediates, each checked.
    KnownIntermediates,
    /// Through a step that is pattern-checked or asserted, not proved.
    Lemma,
    /// Not traced.
    Unknown,
}

impl Route {
    fn parse(s: &str) -> Option<Route> {
        match s {
            "DIRECT" => Some(Route::Direct),
            "KNOWN" => Some(Route::KnownIntermediates),
            "LEMMA" => Some(Route::Lemma),
            "UNKNOWN" => Some(Route::Unknown),
            _ => None,
        }
    }

    /// The topology coordinate.
    pub fn topology(self) -> Topology2 {
        match self {
            Route::Direct => Topology2::Direct,
            Route::KnownIntermediates => Topology2::IndirectKnown,
            Route::Lemma => Topology2::IndirectUnknown,
            Route::Unknown => Topology2::Unknown,
        }
    }
}

/// What is known about one verdict.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Evidence {
    /// The verdict holds statically.
    pub holds: bool,
    /// How it reaches the invariant.
    pub route: Route,
    /// The run was preregistered.
    pub preregistered: bool,
    /// An execution oracle agreed with the verdict.
    pub oracle_agrees: bool,
    /// A mutant made the oracle diverge and the checker refuse it, and disabling the rule
    /// flipped the checker.
    pub intervention: bool,
}

impl Evidence {
    /// The certification the evidence earns, by the ladder above.
    pub fn certification(&self) -> Certification3 {
        if !self.holds {
            Certification3::Open
        } else if !(self.preregistered && self.oracle_agrees) {
            Certification3::Supports
        } else if !self.intervention {
            Certification3::CausalCandidate
        } else {
            Certification3::Causes
        }
    }

    /// The state for bits 59..63.
    pub fn state(&self) -> EpistemicState5 {
        EpistemicState5::new(Epi5Gen::V1, self.route.topology(), self.certification())
    }

    /// A Verus row: holds when verified with a spec; the verifier read the function itself.
    /// No run evidence, so at most `Direct × Supports`.
    pub fn verus(row: &ProofRow) -> Evidence {
        Evidence {
            holds: row.proved(),
            route: Route::Direct,
            preregistered: false,
            oracle_agrees: false,
            intervention: false,
        }
    }
}

/// Why an edge or a file was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CertificateRefusal {
    /// A lane above [`MAX_LANE`].
    Lane(u32),
    /// A file could not be read.
    Io(String),
    /// The `#version` line is not the file's (3 for a census, 1 for a runs file).
    Version(String),
    /// The `#schema` line is not the format's.
    Schema(String),
    /// A data line with the wrong arity or a field outside the format; 1-based line.
    Field {
        /// The file.
        file: String,
        /// The offending line.
        line: usize,
    },
    /// Two arms claim one lane, a base arm is not in lane 0, or a mutant arm is.
    LaneAssignment(String),
    /// A census row names an arm the runs file does not.
    UnknownArm(String),
    /// A census row repeats the arm, invariant, writer, callee, site and span of an earlier row;
    /// 1-based line.
    Duplicate {
        /// The file.
        file: String,
        /// The repeated line.
        line: usize,
    },
}

/// `edge` with `lane` in W and `state` in bits 59..63; nothing else moves.
pub fn certify(
    edge: CausalEdge64,
    lane: u8,
    state: EpistemicState5,
) -> Result<CausalEdge64, CertificateRefusal> {
    if lane > MAX_LANE {
        return Err(CertificateRefusal::Lane(u32::from(lane)));
    }
    Ok(edge.with_w_slot(lane).with_epistemic_raw5(state.raw()))
}

/// The lane and state of an edge this module stamped, read through the class's declaration.
pub fn read(
    declarations: &Epi5Declarations,
    class: ClassId,
    rail: RailAxis,
    edge: CausalEdge64,
) -> Result<(u8, EpistemicState5), Epi5ReadError> {
    let state = declarations.project_state5(
        class,
        rail,
        Epi5Gen::V1,
        edge.epistemic_raw5(),
        EdgeProvenance::V2Stamped,
    )?;
    Ok((edge.w_slot(), state))
}

/// One arm of a runs file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Run {
    /// The arm's name.
    pub arm: String,
    /// The unmodified code (`base`) or a hypothetical edit (`mutant`).
    pub base: bool,
    /// Its W lane.
    pub lane: u8,
    /// Preregistered before it ran.
    pub preregistered: bool,
    /// The execution oracle agreed with the census.
    pub oracle_agrees: bool,
    /// The run set observed an intervention (see [`Evidence::intervention`]).
    pub intervention: bool,
}

/// One writer site of one arm, as a certificate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Certificate {
    /// The arm.
    pub arm: String,
    /// The invariant the certificate is about (e.g. `kaf1.canonical_delta`).
    pub invariant: String,
    /// The writer function.
    pub writer: String,
    /// What it calls on the stored map.
    pub callee: String,
    /// `file:line`.
    pub site: String,
    /// The crate revision the census read (see the module docs).
    pub revision: u64,
    /// The writer function's file.
    pub file: String,
    /// Start of the writer function's definition, in bytes.
    pub start: u32,
    /// Its end, in bytes.
    pub end: u32,
    /// The evidence.
    pub evidence: Evidence,
    /// The edge: lane in W, state in bits 59..63, every other bit zero.
    pub edge: CausalEdge64,
}

fn read_file(dir: &Path, name: &str) -> Result<String, CertificateRefusal> {
    let path = dir.join(name);
    fs::read_to_string(&path)
        .map_err(|e| CertificateRefusal::Io(format!("{}: {e}", path.display())))
}

fn body<'a>(
    file: &str,
    text: &'a str,
    version: &str,
    schema: &str,
) -> Result<Vec<(usize, Vec<&'a str>)>, CertificateRefusal> {
    let mut lines = text.lines();
    if lines.next() != Some(version) {
        return Err(CertificateRefusal::Version(file.to_string()));
    }
    if lines.next() != Some(schema) {
        return Err(CertificateRefusal::Schema(file.to_string()));
    }
    let arity = schema.split('\t').count();
    let mut out = Vec::new();
    for (i, l) in lines.enumerate() {
        if l.is_empty() {
            continue;
        }
        let f: Vec<&str> = l.split('\t').collect();
        if f.len() != arity {
            return Err(CertificateRefusal::Field {
                file: file.to_string(),
                line: i + 3,
            });
        }
        out.push((i + 3, f));
    }
    Ok(out)
}

fn flag(s: &str) -> Option<bool> {
    match s {
        "true" => Some(true),
        "false" => Some(false),
        _ => None,
    }
}

fn parse_runs(file: &str, text: &str) -> Result<Vec<Run>, CertificateRefusal> {
    let mut runs: Vec<Run> = Vec::new();
    for (line, f) in body(file, text, RUNS_VERSION, RUNS_SCHEMA)? {
        let bad = || CertificateRefusal::Field {
            file: file.to_string(),
            line,
        };
        let base = match f[1] {
            "base" => true,
            "mutant" => false,
            _ => return Err(bad()),
        };
        let lane: u32 = f[2].parse().map_err(|_| bad())?;
        if lane > u32::from(MAX_LANE) {
            return Err(CertificateRefusal::Lane(lane));
        }
        let run = Run {
            arm: f[0].to_string(),
            base,
            lane: lane as u8,
            preregistered: flag(f[3]).ok_or_else(bad)?,
            oracle_agrees: flag(f[4]).ok_or_else(bad)?,
            intervention: flag(f[5]).ok_or_else(bad)?,
        };
        if base != (run.lane == 0) {
            return Err(CertificateRefusal::LaneAssignment(format!(
                "{}: a base arm takes lane 0 and only a base arm does",
                run.arm
            )));
        }
        if let Some(other) = runs.iter().find(|r| r.lane == run.lane || r.arm == run.arm) {
            return Err(CertificateRefusal::LaneAssignment(format!(
                "{} and {} claim lane {} or one name",
                other.arm, run.arm, run.lane
            )));
        }
        runs.push(run);
    }
    Ok(runs)
}

/// Every certificate of one census, joined with its runs file.
pub fn open(dir: &Path, name: &str) -> Result<Vec<Certificate>, CertificateRefusal> {
    let runs_name = format!("{name}{RUNS_SUFFIX}");
    let census_name = format!("{name}{CENSUS_SUFFIX}");
    let runs = parse_runs(&runs_name, &read_file(dir, &runs_name)?)?;
    let census = read_file(dir, &census_name)?;
    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for (line, f) in body(&census_name, &census, CENSUS_VERSION, CENSUS_SCHEMA)? {
        let bad = || CertificateRefusal::Field {
            file: census_name.clone(),
            line,
        };
        if f[1].is_empty() {
            return Err(bad());
        }
        if !seen.insert((f[0], f[1], f[2], f[3], f[4], f[8], f[9], f[10])) {
            return Err(CertificateRefusal::Duplicate {
                file: census_name,
                line,
            });
        }
        let run = runs
            .iter()
            .find(|r| r.arm == f[0])
            .ok_or_else(|| CertificateRefusal::UnknownArm(f[0].to_string()))?;
        let evidence = Evidence {
            holds: flag(f[5]).ok_or_else(bad)?,
            route: Route::parse(f[6]).ok_or_else(bad)?,
            preregistered: run.preregistered,
            oracle_agrees: run.oracle_agrees,
            intervention: run.intervention,
        };
        let edge = certify(CausalEdge64(0), run.lane, evidence.state())?;
        let revision = u64::from_str_radix(f[7], 16).map_err(|_| bad())?;
        let start: u32 = f[9].parse().map_err(|_| bad())?;
        let end: u32 = f[10].parse().map_err(|_| bad())?;
        if f[7].len() != 16 || start > end {
            return Err(bad());
        }
        out.push(Certificate {
            arm: f[0].to_string(),
            invariant: f[1].to_string(),
            writer: f[2].to_string(),
            callee: f[3].to_string(),
            site: f[4].to_string(),
            revision,
            file: f[8].to_string(),
            start,
            end,
            evidence,
            edge,
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEAD: &str =
        "#version 1\n#schema arm\tkind\tlane\tpreregistered\toracle_agrees\tintervention\n";

    fn runs(rows: &str) -> Result<Vec<Run>, CertificateRefusal> {
        parse_runs("r.tsv", &format!("{HEAD}{rows}"))
    }

    #[test]
    fn a_well_formed_runs_file_parses() {
        let r = runs("A\tbase\t0\ttrue\tfalse\ttrue\nB\tmutant\t7\tfalse\ttrue\tfalse\n")
            .expect("runs");
        assert_eq!(r.len(), 2);
        assert_eq!((r[1].lane, r[1].base, r[1].oracle_agrees), (7, false, true));
    }

    #[test]
    fn a_bad_version_is_refused() {
        let text = HEAD.replacen("#version 1", "#version 2", 1);
        assert_eq!(
            parse_runs("r.tsv", &text).map(|_| ()),
            Err(CertificateRefusal::Version("r.tsv".into()))
        );
    }

    #[test]
    fn a_wrong_field_count_names_its_line() {
        assert_eq!(
            runs("A\tbase\t0\ttrue\ttrue\ttrue\nB\tmutant\t1\ttrue\ttrue\n").map(|_| ()),
            Err(CertificateRefusal::Field {
                file: "r.tsv".into(),
                line: 4
            })
        );
    }

    #[test]
    fn a_boolean_outside_true_and_false_is_refused() {
        assert_eq!(
            runs("A\tbase\t0\ttrue\tyes\ttrue\n").map(|_| ()),
            Err(CertificateRefusal::Field {
                file: "r.tsv".into(),
                line: 3
            })
        );
    }

    #[test]
    fn a_repeated_arm_name_is_refused_even_in_another_lane() {
        assert!(matches!(
            runs("A\tbase\t0\ttrue\ttrue\ttrue\nB\tmutant\t1\ttrue\ttrue\ttrue\nB\tmutant\t2\ttrue\ttrue\ttrue\n"),
            Err(CertificateRefusal::LaneAssignment(_))
        ));
    }
}
