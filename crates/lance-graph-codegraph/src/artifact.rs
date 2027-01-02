//! The reader for `*.rows.tsv` artifacts (version 2).
//!
//! Lines stream straight into integer lanes: one push per field per line, no
//! per-row struct and no per-field `String`. Every distinct text (symbol,
//! grade, file, crate name) is stored once in a shared [`Symbols`] interner
//! and a row holds only `u32` ids, so reading a 17k-row file allocates for
//! the distinct names only, not ~120k times (one `String` per field per
//! row). Millisecond reads were the symptom; the workspace rule is that
//! answers come from folds over integer lanes, never from owned per-row text.
//!
//! Columns are located by name from the `#schema` line, so a file with
//! permuted columns reads identically.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::hash::{BuildHasherDefault, Hasher};
use std::path::{Path, PathBuf};

use crate::artifact_bin::{self, BinRefusal, CrateFile};
use crate::graph::IntakeRefusal;

/// The only artifact version this reader accepts.
pub const ROWS_VERSION: u32 = 2;

/// Columns every artifact must carry.
const REQUIRED: [&str; 7] = [
    "predicate",
    "subject",
    "object",
    "grade",
    "file",
    "start",
    "end",
];

/// Marks an absent (`-`) span bound in [`Lanes::start`] / [`Lanes::end`].
pub const NO_SPAN: u32 = u32::MAX;

/// "No id" in an id lane (for example [`Lanes::may_target`] of a non-MAY row).
pub const NO_ID: u32 = u32::MAX;

/// Predicate code of `DEFINES`.
pub const P_DEFINES: u8 = 0;
/// Predicate code of `CALLS_RESOLVED`.
pub const P_CALLS: u8 = 1;
/// Predicate code of `MAY_DISPATCH`.
pub const P_MAY: u8 = 2;
/// Predicate code of `UNRESOLVED_CALL`.
pub const P_UNRESOLVED: u8 = 3;
/// Predicate code of `PUBLIC`.
pub const P_PUBLIC: u8 = 4;
/// Predicate code of `IMPLEMENTS`.
pub const P_IMPLEMENTS: u8 = 5;
/// Predicate code of `SYNTHETIC`.
pub const P_SYNTHETIC: u8 = 6;
/// Predicate code of `REFERENCES`.
pub const P_REFERENCES: u8 = 7;
/// Predicate code of `CRATE`.
pub const P_CRATE: u8 = 8;
/// Any other predicate; its text is kept in [`Lanes`]'s side table so nothing
/// is lost.
pub const P_OTHER: u8 = 9;

/// Canonical text of each predicate code below [`P_OTHER`].
const PRED_NAMES: [&str; 9] = [
    "DEFINES",
    "CALLS_RESOLVED",
    "MAY_DISPATCH",
    "UNRESOLVED_CALL",
    "PUBLIC",
    "IMPLEMENTS",
    "SYNTHETIC",
    "REFERENCES",
    "CRATE",
];

/// The code of a predicate text.
pub fn pred_code(s: &str) -> u8 {
    match s {
        "DEFINES" => P_DEFINES,
        "CALLS_RESOLVED" => P_CALLS,
        "MAY_DISPATCH" => P_MAY,
        "UNRESOLVED_CALL" => P_UNRESOLVED,
        "PUBLIC" => P_PUBLIC,
        "IMPLEMENTS" => P_IMPLEMENTS,
        "SYNTHETIC" => P_SYNTHETIC,
        "REFERENCES" => P_REFERENCES,
        "CRATE" => P_CRATE,
        _ => P_OTHER,
    }
}

/// The per-crate file digest. Equal digests mean the file is unchanged, which
/// is no delta, so a refresh can skip it entirely. It folds eight bytes per
/// step (the same mix as [`FastHasher`]) with the length in the last step:
/// byte-at-a-time FNV-1a over a 2.5 MB rows file was most of an unchanged
/// refresh's cost. A change detector, not a cryptographic hash.
pub fn digest(bytes: &[u8]) -> u64 {
    let mut h = FastHasher(0xcbf2_9ce4_8422_2325);
    h.write(bytes);
    // Little-endian, never `write_u64`: its default folds native-endian
    // bytes, and the ruff writer (`ruff_charon::store_bin::digest`) folds LE.
    h.write(&(bytes.len() as u64).to_le_bytes());
    h.finish()
}

/// A multiply-rotate hasher folding eight bytes per step. The interner is
/// keyed by short symbol paths and is hit about once per row; SipHash made
/// those lookups the dominant cost. Not DoS-resistant, which is fine for a
/// local artifact reader.
#[derive(Default)]
pub struct FastHasher(u64);

const K: u64 = 0x517c_c1b7_2722_0a95;

impl Hasher for FastHasher {
    fn write(&mut self, bytes: &[u8]) {
        let (chunks, rest) = bytes.as_chunks::<8>();
        for &w in chunks {
            self.0 = (self.0.rotate_left(5) ^ u64::from_le_bytes(w)).wrapping_mul(K);
        }
        if !rest.is_empty() {
            let mut w = [0u8; 8];
            w[..rest.len()].copy_from_slice(rest);
            // The length is folded in so "a" and "a\0" differ.
            let tail = u64::from_le_bytes(w) ^ ((rest.len() as u64) << 56);
            self.0 = (self.0.rotate_left(5) ^ tail).wrapping_mul(K);
        }
    }

    fn write_u8(&mut self, b: u8) {
        self.0 = (self.0.rotate_left(5) ^ u64::from(b)).wrapping_mul(K);
    }

    fn finish(&self) -> u64 {
        // hashbrown reads the low bits for the slot and the top bits for the
        // control byte; a multiply leaves the low bits weak.
        self.0.rotate_left(26)
    }
}

/// Build-hasher for the crate's interner maps.
pub type FastBuild = BuildHasherDefault<FastHasher>;

/// The store's one dictionary of texts: ids are dense `u32`s in first-seen
/// order, and each text's bytes are kept once, one after the other. An id is a
/// place in `end`; a lookup hashes the text to a slot holding an id and compares
/// the bytes that id names. Nothing is allocated per name.
#[derive(Debug, Default)]
pub struct Symbols {
    text: String,
    /// Where each id's text ends; it starts where the one before ends.
    end: Vec<usize>,
    /// Open addressing, [`NO_ID`] when free; a power of two and never full.
    slot: Vec<u32>,
}

impl Symbols {
    /// The slot holding `s`, or the free one it would go to.
    fn slot_of(&self, s: &str) -> usize {
        let mask = self.slot.len() - 1;
        let mut h = FastHasher::default();
        h.write(s.as_bytes());
        let mut at = h.finish() as usize & mask;
        while self.slot[at] != NO_ID && self.name(self.slot[at]) != s {
            at = (at + 1) & mask;
        }
        at
    }

    /// Room for one more name with at least a quarter of the slots free.
    fn reserve(&mut self) {
        if (self.end.len() + 1) * 4 <= self.slot.len() * 3 {
            return;
        }
        self.slot = vec![NO_ID; (self.slot.len() * 2).max(16)];
        for id in 0..self.end.len() as u32 {
            let at = self.slot_of(self.name(id));
            self.slot[at] = id;
        }
    }

    /// The id of `s`, interning it on first sight.
    pub fn intern(&mut self, s: &str) -> u32 {
        self.reserve();
        let at = self.slot_of(s);
        if self.slot[at] == NO_ID {
            self.slot[at] = self.end.len() as u32;
            self.text.push_str(s);
            self.end.push(self.text.len());
        }
        self.slot[at]
    }

    /// The id of `s` if it was interned.
    pub fn get(&self, s: &str) -> Option<u32> {
        if self.slot.is_empty() {
            return None;
        }
        Some(self.slot[self.slot_of(s)]).filter(|&id| id != NO_ID)
    }

    /// The text of `id`; empty for an id never issued.
    pub fn name(&self, id: u32) -> &str {
        let id = id as usize;
        let Some(&end) = self.end.get(id) else {
            return "";
        };
        let start = id.checked_sub(1).map_or(0, |before| self.end[before]);
        &self.text[start..end]
    }

    /// Distinct names interned.
    pub fn len(&self) -> usize {
        self.end.len()
    }

    /// Whether nothing is interned.
    pub fn is_empty(&self) -> bool {
        self.end.is_empty()
    }

    /// Append the names a [`SymbolStage`] over this interner allocated, in
    /// order: they receive exactly the ids the stage handed out, because the
    /// interner did not change while the stage borrowed it. Cannot fail.
    pub fn absorb(&mut self, staged: StagedNames) {
        debug_assert_eq!(
            staged.base_len,
            self.len(),
            "interner changed under the stage"
        );
        for id in 0..staged.names.len() as u32 {
            self.intern(staged.names.name(id));
        }
    }
}

/// What reading rows needs of an interner. [`Symbols`] writes into itself;
/// a [`SymbolStage`] leaves its base untouched and collects new names.
pub trait Interner {
    /// The id of `s`, interning it on first sight.
    fn intern(&mut self, s: &str) -> u32;
    /// The id of `s` if it was interned.
    fn get(&self, s: &str) -> Option<u32>;
    /// The text of `id`; empty for an id never issued.
    fn name(&self, id: u32) -> &str;
    /// Distinct names interned.
    fn len(&self) -> usize;
    /// Whether nothing is interned.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Interner for Symbols {
    fn intern(&mut self, s: &str) -> u32 {
        Symbols::intern(self, s)
    }
    fn get(&self, s: &str) -> Option<u32> {
        Symbols::get(self, s)
    }
    fn name(&self, id: u32) -> &str {
        Symbols::name(self, id)
    }
    fn len(&self) -> usize {
        Symbols::len(self)
    }
}

/// An interner over a borrowed [`Symbols`] that never writes to it: a name
/// the base knows keeps its id, a new name gets the next id past the base
/// and is held here until [`Symbols::absorb`] (a refresh that commits) or
/// dropped (a refresh that refuses, leaving the base exactly as it was).
pub struct SymbolStage<'a> {
    base: &'a Symbols,
    names: Symbols,
}

/// The names a dropped-borrow [`SymbolStage`] allocated, for [`Symbols::absorb`].
pub struct StagedNames {
    base_len: usize,
    names: Symbols,
}

impl<'a> SymbolStage<'a> {
    /// A stage over `base`.
    pub fn new(base: &'a Symbols) -> Self {
        Self {
            base,
            names: Symbols::default(),
        }
    }

    /// Names allocated so far.
    pub fn added(&self) -> usize {
        self.names.len()
    }

    /// The allocated names, releasing the borrow of the base.
    pub fn into_names(self) -> StagedNames {
        StagedNames {
            base_len: self.base.len(),
            names: self.names,
        }
    }
}

impl Interner for SymbolStage<'_> {
    fn intern(&mut self, s: &str) -> u32 {
        match self.base.get(s) {
            Some(id) => id,
            None => self.base.len() as u32 + self.names.intern(s),
        }
    }
    fn get(&self, s: &str) -> Option<u32> {
        self.base
            .get(s)
            .or_else(|| self.names.get(s).map(|id| self.base.len() as u32 + id))
    }
    fn name(&self, id: u32) -> &str {
        let id = id as usize;
        match id.checked_sub(self.base.len()) {
            None => self.base.name(id as u32),
            Some(k) => self.names.name(k as u32),
        }
    }
    fn len(&self) -> usize {
        self.base.len() + self.names.len()
    }
}

/// All rows of a directory as parallel integer lanes; index `i` of every lane
/// is row `i`. Invariant: all per-row lanes have equal length. Texts are ids
/// into the [`Symbols`] the rows were read with.
#[derive(Debug, Default)]
pub struct Lanes {
    /// Predicate code of each row (`P_*`).
    pub pred: Vec<u8>,
    /// Subject text id of each row.
    pub subject: Vec<u32>,
    /// Object text id of each row, verbatim from the artifact.
    pub object: Vec<u32>,
    /// Grade (provenance) text id of each row.
    pub grade: Vec<u32>,
    /// Source file text id of each row, the id of `-` when none.
    pub file: Vec<u32>,
    /// Span start, [`NO_SPAN`] when `-`.
    pub start: Vec<u32>,
    /// Span end, [`NO_SPAN`] when `-`.
    pub end: Vec<u32>,
    /// The crate (`<krate>.rows.tsv` stem) text id each row was read from.
    pub krate: Vec<u32>,
    /// For `MAY_DISPATCH` rows the id of the `Trait::method` part of the
    /// object (before " via "); [`NO_ID`] for every other row. Precomputed so
    /// no query splits a string.
    pub may_target: Vec<u32>,
    /// `(row, predicate text id)` of each [`P_OTHER`] row, ascending by row.
    other_pred: Vec<(u32, u32)>,
    /// `(crate text id, FNV-1a 64 of the file it was read from)`.
    digests: Vec<(u32, u64)>,
    /// `(crate text id, residual counts)`. `None`: no `<krate>.residuals.tsv`
    /// was found, so nothing is known about what the harvest missed.
    residuals: Vec<(u32, Option<ResidualCounts>)>,
    /// `(crate text id, text ids of its unread bodies)`: the
    /// `BODY_NOT_STRUCTURED` subjects of the crate's residuals file, kept and
    /// replaced with its residual counts.
    unread_bodies: Vec<(u32, Vec<u32>)>,
}

impl Lanes {
    /// Rows held.
    pub fn len(&self) -> usize {
        self.pred.len()
    }

    /// Whether no rows are held.
    pub fn is_empty(&self) -> bool {
        self.pred.is_empty()
    }

    /// The predicate text of `row`; the original text for [`P_OTHER`] rows.
    pub fn predicate_name<'a>(&self, row: usize, symbols: &'a Symbols) -> &'a str {
        let code = self.pred[row];
        if let Some(n) = PRED_NAMES.get(code as usize) {
            return n;
        }
        u32::try_from(row)
            .ok()
            .and_then(|r| self.other_pred.binary_search_by_key(&r, |&(r, _)| r).ok())
            .map_or("", |k| symbols.name(self.other_pred[k].1))
    }

    /// `(row, predicate text id)` of each [`P_OTHER`] row, ascending by row.
    pub fn other_predicates(&self) -> &[(u32, u32)] {
        &self.other_pred
    }

    /// The recorded file digest of `krate`, if its file was read.
    pub fn digest_of(&self, krate: u32) -> Option<u64> {
        self.digests.iter().find(|d| d.0 == krate).map(|d| d.1)
    }

    fn set_digest(&mut self, krate: u32, d: u64) {
        match self.digests.iter_mut().find(|e| e.0 == krate) {
            Some(e) => e.1 = d,
            None => self.digests.push((krate, d)),
        }
    }

    /// The residual record of `krate`: `None` when the crate was never read,
    /// `Some(None)` when it was read without a residuals file.
    pub fn residuals_of(&self, krate: u32) -> Option<Option<ResidualCounts>> {
        self.residuals.iter().find(|r| r.0 == krate).map(|r| r.1)
    }

    /// Record the residuals read beside `krate`'s rows.
    pub fn set_residuals(&mut self, krate: u32, counts: Option<ResidualCounts>) {
        match self.residuals.iter_mut().find(|e| e.0 == krate) {
            Some(e) => e.1 = counts,
            None => self.residuals.push((krate, counts)),
        }
    }

    /// The text ids of `krate`'s unread bodies (empty when none, or when the
    /// crate was read without a residuals file).
    pub fn unread_bodies_of(&self, krate: u32) -> &[u32] {
        self.unread_bodies
            .iter()
            .find(|r| r.0 == krate)
            .map_or(&[], |r| r.1.as_slice())
    }

    /// Record the unread bodies read beside `krate`'s rows.
    pub fn set_unread_bodies(&mut self, krate: u32, ids: Vec<u32>) {
        match self.unread_bodies.iter_mut().find(|e| e.0 == krate) {
            Some(e) => e.1 = ids,
            None => self.unread_bodies.push((krate, ids)),
        }
    }

    /// Every unread body of every crate, as text ids.
    pub fn all_unread_bodies(&self) -> impl Iterator<Item = u32> + '_ {
        self.unread_bodies.iter().flat_map(|r| r.1.iter().copied())
    }

    /// The crates read (each has a recorded file digest), in read order.
    pub fn crates(&self) -> impl Iterator<Item = u32> + '_ {
        self.digests.iter().map(|d| d.0)
    }

    /// Drop every row read from `krate`, in place and keeping the order of
    /// the rest. The crate's digest is kept until [`Lanes::append`] replaces it.
    pub fn drop_crate(&mut self, krate: u32) {
        let n = self.pred.len();
        let mut w = 0usize;
        let mut op = 0usize;
        let mut other = Vec::with_capacity(self.other_pred.len());
        for i in 0..n {
            let is_other = self.pred[i] == P_OTHER;
            let entry = if is_other {
                let e = self.other_pred.get(op).copied();
                op += 1;
                e
            } else {
                None
            };
            if self.krate[i] == krate {
                continue;
            }
            if let Some((_, id)) = entry {
                other.push((w as u32, id));
            }
            self.pred[w] = self.pred[i];
            self.subject[w] = self.subject[i];
            self.object[w] = self.object[i];
            self.grade[w] = self.grade[i];
            self.file[w] = self.file[i];
            self.start[w] = self.start[i];
            self.end[w] = self.end[i];
            self.krate[w] = self.krate[i];
            self.may_target[w] = self.may_target[i];
            w += 1;
        }
        self.pred.truncate(w);
        self.subject.truncate(w);
        self.object.truncate(w);
        self.grade.truncate(w);
        self.file.truncate(w);
        self.start.truncate(w);
        self.end.truncate(w);
        self.krate.truncate(w);
        self.may_target.truncate(w);
        self.other_pred = other;
    }

    /// Append every row of `other` after this lane set's rows, and adopt its
    /// file digests.
    pub fn append(&mut self, mut other: Lanes) {
        let base = self.pred.len() as u32;
        self.pred.append(&mut other.pred);
        self.subject.append(&mut other.subject);
        self.object.append(&mut other.object);
        self.grade.append(&mut other.grade);
        self.file.append(&mut other.file);
        self.start.append(&mut other.start);
        self.end.append(&mut other.end);
        self.krate.append(&mut other.krate);
        self.may_target.append(&mut other.may_target);
        self.other_pred
            .extend(other.other_pred.iter().map(|&(r, id)| (r + base, id)));
        for (k, d) in other.digests {
            self.set_digest(k, d);
        }
        for (k, r) in other.residuals {
            self.set_residuals(k, r);
        }
        for (k, ids) in other.unread_bodies {
            self.set_unread_bodies(k, ids);
        }
    }
}

/// Why the harvester could not see part of a crate: the `reason` column of
/// `<krate>.residuals.tsv` (version 1). The set is closed; an unknown reason
/// is refused at intake rather than guessed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidualKind {
    /// A function body that is not structured: its calls and references are
    /// unknown.
    BodyNotStructured,
    /// A call whose callee has no name.
    CalleeNotNamed,
    /// A taken reference with no name.
    ReferenceNotNamed,
    /// A trait method the harvest could not find.
    TraitMethodNotFound,
    /// A trait-impl method the harvest could not find: IMPLEMENTS is
    /// incomplete.
    TraitImplMethodNotFound,
}

impl ResidualKind {
    /// Every kind, in [`ResidualCounts`] index order.
    pub const ALL: [ResidualKind; 5] = [
        ResidualKind::BodyNotStructured,
        ResidualKind::CalleeNotNamed,
        ResidualKind::ReferenceNotNamed,
        ResidualKind::TraitMethodNotFound,
        ResidualKind::TraitImplMethodNotFound,
    ];

    /// The `reason` text the harvester writes.
    pub fn name(self) -> &'static str {
        match self {
            ResidualKind::BodyNotStructured => "BODY_NOT_STRUCTURED",
            ResidualKind::CalleeNotNamed => "CALLEE_NOT_NAMED",
            ResidualKind::ReferenceNotNamed => "REFERENCE_NOT_NAMED",
            ResidualKind::TraitMethodNotFound => "TRAIT_METHOD_NOT_FOUND",
            ResidualKind::TraitImplMethodNotFound => "TRAIT_IMPL_METHOD_NOT_FOUND",
        }
    }

    fn parse(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|k| k.name() == s)
    }

    fn index(self) -> usize {
        self as usize
    }
}

/// Residual counts of one crate (or a sum of crates), one per
/// [`ResidualKind`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResidualCounts([u32; 5]);

impl ResidualCounts {
    /// The count of `kind`.
    pub fn of(&self, kind: ResidualKind) -> u32 {
        self.0[kind.index()]
    }

    /// The count over every kind.
    pub fn total(&self) -> u32 {
        self.0.iter().sum()
    }

    /// Add `other` kind by kind.
    pub fn add(&mut self, other: &ResidualCounts) {
        for (a, b) in self.0.iter_mut().zip(other.0) {
            *a += b;
        }
    }
}

/// Why `<krate>.residuals.tsv` was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResidualRefusal {
    /// The `#version` line is not 1 (0 when absent or unparsable).
    Version {
        /// The version found.
        found: u32,
    },
    /// The `#schema` line is not `reason\tsubject`.
    Schema,
    /// A data line without exactly two fields; 1-based line.
    Arity {
        /// The offending line.
        line: usize,
    },
    /// A reason outside [`ResidualKind`]; 1-based line.
    UnknownReason {
        /// The offending line.
        line: usize,
    },
}

/// Whether `name` has a `?` path segment: the harvest's placeholder for a
/// name it could not resolve. `?` inside a segment (`r#try?x`) is not one.
fn has_placeholder(name: &str) -> bool {
    name.split("::").any(|seg| seg == "?")
}

/// Refuse the first row of `lanes[rows]` that names a placeholder symbol.
///
/// A placeholder is not an identity: every unresolved target would share it,
/// and the IMPLEMENTS join would then read distinct calls as calls of one
/// method. The fact is refused rather than admitted under a guessed name;
/// what the harvest could not resolve belongs in its residuals.
pub fn refuse_placeholders(
    lanes: &Lanes,
    rows: std::ops::Range<usize>,
    symbols: &impl Interner,
) -> Result<(), IntakeRefusal> {
    for i in rows {
        let ids: [u32; 2] = match lanes.pred[i] {
            P_DEFINES | P_CALLS | P_PUBLIC | P_IMPLEMENTS | P_SYNTHETIC | P_REFERENCES => {
                [lanes.subject[i], lanes.object[i]]
            }
            P_MAY => [lanes.subject[i], lanes.may_target[i]],
            P_UNRESOLVED => [lanes.subject[i], lanes.subject[i]],
            _ => continue,
        };
        for id in ids {
            let name = symbols.name(id);
            if has_placeholder(name) {
                return Err(IntakeRefusal::Placeholder {
                    row: i,
                    name: name.to_owned(),
                });
            }
        }
    }
    Ok(())
}

/// The residuals file of `krate` in `dir`.
pub const RESIDUAL_SUFFIX: &str = ".residuals.tsv";

/// Read `<krate>.residuals.tsv` of `dir`: `Ok(None)` when the file does not
/// exist (nothing is known about what was missed), counts by kind otherwise.
pub fn read_residuals(dir: &Path, krate: &str) -> Result<Option<ResidualCounts>, IntakeRefusal> {
    Ok(read_residual_file(dir, krate)?.map(|r| r.counts))
}

/// One `<krate>.residuals.tsv`, as read.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ResidualFile {
    /// Residuals by kind.
    pub counts: ResidualCounts,
    /// The subjects of the `BODY_NOT_STRUCTURED` rows, in file order: the
    /// functions whose bodies the harvest did not read. Their calls and
    /// references are unknown, so a query must not read the absence of a row
    /// from them as "calls nothing".
    pub unread_bodies: Vec<String>,
}

/// [`read_residuals`] with the subjects of the unread bodies.
pub fn read_residual_file(dir: &Path, krate: &str) -> Result<Option<ResidualFile>, IntakeRefusal> {
    let path = dir.join(format!("{krate}{RESIDUAL_SUFFIX}"));
    let text = match fs::read_to_string(&path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(IntakeRefusal::Io(e)),
    };
    parse_residuals(&text)
        .map(Some)
        .map_err(IntakeRefusal::Residual)
}

fn parse_residuals(text: &str) -> Result<ResidualFile, ResidualRefusal> {
    let mut lines = text.lines();
    let version = lines
        .next()
        .and_then(|l| l.strip_prefix("#version "))
        .and_then(|v| v.trim().parse::<u32>().ok())
        .unwrap_or(0);
    if version != 1 {
        return Err(ResidualRefusal::Version { found: version });
    }
    if lines.next() != Some("#schema reason\tsubject") {
        return Err(ResidualRefusal::Schema);
    }
    let mut out = ResidualFile::default();
    for (i, l) in lines.enumerate() {
        let line = i + 3;
        if l.is_empty() {
            continue;
        }
        let mut f = l.split('\t');
        let (Some(reason), Some(subject), None) = (f.next(), f.next(), f.next()) else {
            return Err(ResidualRefusal::Arity { line });
        };
        let kind = ResidualKind::parse(reason).ok_or(ResidualRefusal::UnknownReason { line })?;
        out.counts.0[kind.index()] += 1;
        if kind == ResidualKind::BodyNotStructured {
            out.unread_bodies.push(subject.to_owned());
        }
    }
    Ok(out)
}

const SUFFIX: &str = ".rows.tsv";

/// File-name suffix of the binary artifact, preferred over [`SUFFIX`] when both
/// exist for a crate.
pub const BIN_SUFFIX: &str = ".rows.bin";

/// Which file a crate is read from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CrateSource {
    /// `<krate>.rows.bin`.
    Bin(PathBuf),
    /// `<krate>.rows.tsv`.
    Tsv(PathBuf),
}

/// The file `<krate>` is read from in `dir`: `<krate>.rows.bin` when it
/// exists, otherwise `<krate>.rows.tsv` when that exists, otherwise `None`.
pub fn crate_source(dir: &Path, krate: &str) -> Option<CrateSource> {
    let bin = dir.join(format!("{krate}{BIN_SUFFIX}"));
    if bin.is_file() {
        return Some(CrateSource::Bin(bin));
    }
    let tsv = dir.join(format!("{krate}{SUFFIX}"));
    tsv.is_file().then_some(CrateSource::Tsv(tsv))
}

/// The text of the single file `<krate>.rows.tsv` of `dir`.
pub fn read_crate_text(dir: &Path, krate: &str) -> Result<String, IntakeRefusal> {
    fs::read_to_string(dir.join(format!("{krate}{SUFFIX}"))).map_err(IntakeRefusal::Io)
}

/// Read the single file `<krate>.rows.tsv` of `dir`; its rows carry `krate`.
pub fn read_crate(dir: &Path, krate: &str, symbols: &mut Symbols) -> Result<Lanes, IntakeRefusal> {
    let text = read_crate_text(dir, krate)?;
    let mut lanes = Lanes::default();
    read_text_as(&text, krate, symbols, &mut lanes)?;
    Ok(lanes)
}

/// Read every crate of `dir`, sorted by crate stem so the row order is
/// deterministic. A crate with a `*.rows.bin` is read from it; otherwise from
/// its `*.rows.tsv`.
pub fn read_dir(dir: &Path, symbols: &mut Symbols) -> Result<Lanes, IntakeRefusal> {
    // stem -> whether a binary file exists for it
    let mut stems: BTreeMap<String, bool> = BTreeMap::new();
    for entry in fs::read_dir(dir).map_err(IntakeRefusal::Io)? {
        let name = entry.map_err(IntakeRefusal::Io)?.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        if let Some(stem) = name.strip_suffix(BIN_SUFFIX) {
            stems.insert(stem.to_owned(), true);
        } else if let Some(stem) = name.strip_suffix(SUFFIX) {
            stems.entry(stem.to_owned()).or_insert(false);
        }
    }
    let mut lanes = Lanes::default();
    for (stem, has_bin) in &stems {
        if *has_bin {
            let buf =
                fs::read(dir.join(format!("{stem}{BIN_SUFFIX}"))).map_err(IntakeRefusal::Io)?;
            let file = CrateFile::parse(buf).map_err(IntakeRefusal::Bin)?;
            read_bin_as(&file, stem, symbols, &mut lanes)?;
        } else {
            let text = fs::read_to_string(dir.join(format!("{stem}{SUFFIX}")))
                .map_err(IntakeRefusal::Io)?;
            read_text_as(&text, stem, symbols, &mut lanes)?;
        }
        if let Some(id) = symbols.get(stem) {
            let res = read_residual_file(dir, stem)?;
            let unread = res
                .as_ref()
                .map(|r| r.unread_bodies.iter().map(|s| symbols.intern(s)).collect())
                .unwrap_or_default();
            lanes.set_residuals(id, res.map(|r| r.counts));
            lanes.set_unread_bodies(id, unread);
        }
    }
    Ok(lanes)
}

/// A symbol id of a verified file, translated into the interner's id space.
fn translate(table: &[u32], id: u32, tag: u32, row: usize) -> Result<u32, IntakeRefusal> {
    usize::try_from(id)
        .ok()
        .and_then(|i| table.get(i))
        .copied()
        .ok_or(IntakeRefusal::Bin(BinRefusal::IdRange { tag, row }))
}

/// Append one verified binary file's rows to `lanes`, attributing each to
/// `krate`, and record the file's header digest under `krate`.
///
/// The file's symbol table is interned once, in table order; rows then carry
/// translated ids, so no text is parsed and each distinct symbol, grade, file
/// and predicate label is interned once per file. Every lane [`read_text_as`]
/// fills is filled here in the same row order.
pub fn read_bin_as(
    file: &CrateFile,
    krate: &str,
    sym: &mut impl Interner,
    lanes: &mut Lanes,
) -> Result<(), IntakeRefusal> {
    let kid = sym.intern(krate);
    let mut table: Vec<u32> = Vec::with_capacity(file.n_symbols());
    for i in 0..file.header().n_symbols {
        table.push(sym.intern(file.symbol(i)));
    }
    // predicate codeword -> (P_* code, interned label id for P_OTHER)
    let mut preds: HashMap<u16, (u8, u32)> = HashMap::new();
    let mut grades: HashMap<&str, u32> = HashMap::new();
    let mut files: HashMap<&str, u32> = HashMap::new();
    let mut dash: Option<u32> = None;
    for row in 0..file.n_rows() {
        let (code, label_id) = match preds.get(&file.predicate_id(row)) {
            Some(&hit) => hit,
            None => {
                let label = file.predicate(row);
                let code = pred_code(label);
                let id = if code == P_OTHER {
                    sym.intern(label)
                } else {
                    NO_ID
                };
                preds.insert(file.predicate_id(row), (code, id));
                (code, id)
            }
        };
        let subject = translate(&table, file.subject(row), artifact_bin::tag::SUBJ, row)?;
        let object = translate(&table, file.object(row), artifact_bin::tag::OBJ, row)?;
        let may = match file.may_target(row) {
            Some(t) => translate(&table, t, artifact_bin::tag::MAYT, row)?,
            None => NO_ID,
        };
        let grade = file.grade(row);
        let grade_id = match grades.get(grade) {
            Some(&id) => id,
            None => {
                let id = sym.intern(grade);
                grades.insert(grade, id);
                id
            }
        };
        let file_id = match file.file(row) {
            None => match dash {
                Some(id) => id,
                None => {
                    let id = sym.intern("-");
                    dash = Some(id);
                    id
                }
            },
            Some(label) => match files.get(label) {
                Some(&id) => id,
                None => {
                    let id = sym.intern(label);
                    files.insert(label, id);
                    id
                }
            },
        };
        let (start, end) = file.span(row).unwrap_or((NO_SPAN, NO_SPAN));
        // Every fallible step is done: from here the row is pushed whole.
        if code == P_OTHER {
            lanes.other_pred.push((lanes.pred.len() as u32, label_id));
        }
        lanes.pred.push(code);
        lanes.subject.push(subject);
        lanes.object.push(object);
        lanes.grade.push(grade_id);
        lanes.file.push(file_id);
        lanes.start.push(start);
        lanes.end.push(end);
        lanes.krate.push(kid);
        lanes.may_target.push(may);
    }
    lanes.set_digest(kid, file.header().digest);
    Ok(())
}

fn number(field: &str) -> Option<u32> {
    if field == "-" {
        Some(NO_SPAN)
    } else {
        field.parse().ok()
    }
}

/// The `Trait::method` part of a MAY_DISPATCH object.
pub fn dispatch_target(object: &str) -> &str {
    object.find(" via ").map_or(object, |i| &object[..i])
}

/// A tiny recency cache in front of the interner for fields that repeat from
/// row to row (a function's rows are adjacent, a file's rows are adjacent,
/// grades take a handful of values): a hit costs a short compare instead of a
/// hash. A miss interns and stores round-robin.
struct Memo<'a, const N: usize> {
    slots: [(&'a str, u32); N],
    filled: usize,
    next: usize,
}

impl<'a, const N: usize> Memo<'a, N> {
    fn new() -> Self {
        Self {
            slots: [("", 0); N],
            filled: 0,
            next: 0,
        }
    }

    fn id(&mut self, s: &'a str, sym: &mut impl Interner) -> u32 {
        for &(t, id) in &self.slots[..self.filled] {
            if t == s {
                return id;
            }
        }
        let id = sym.intern(s);
        self.slots[self.next] = (s, id);
        self.next = (self.next + 1) % N;
        self.filled = (self.filled + 1).min(N);
        id
    }
}

/// Append one file's rows to `lanes`, with an empty crate name.
pub fn read_text(
    text: &str,
    symbols: &mut Symbols,
    lanes: &mut Lanes,
) -> Result<(), IntakeRefusal> {
    read_text_as(text, "", symbols, lanes)
}

/// Append one file's rows to `lanes`, attributing each to `krate`, and record
/// the file's digest under `krate`.
pub fn read_text_as(
    text: &str,
    krate: &str,
    symbols: &mut impl Interner,
    lanes: &mut Lanes,
) -> Result<(), IntakeRefusal> {
    let mut lines = text.lines();
    let found = lines
        .next()
        .and_then(|l| l.strip_prefix("#version "))
        .and_then(|v| v.trim().parse::<u32>().ok())
        .unwrap_or(0);
    if found != ROWS_VERSION {
        return Err(IntakeRefusal::Version { found });
    }
    let schema = lines
        .next()
        .and_then(|l| l.strip_prefix("#schema "))
        .ok_or_else(|| IntakeRefusal::Schema {
            missing: "#schema".to_string(),
        })?;
    let names: Vec<&str> = schema.split('\t').collect();
    let mut at = [0usize; 7];
    for (slot, want) in at.iter_mut().zip(REQUIRED) {
        *slot = names
            .iter()
            .position(|n| *n == want)
            .ok_or_else(|| IntakeRefusal::Schema {
                missing: want.to_string(),
            })?;
    }
    let kid = symbols.intern(krate);
    let mut fields: Vec<&str> = Vec::with_capacity(names.len());
    let mut subjects: Memo<4> = Memo::new();
    let mut files: Memo<2> = Memo::new();
    let mut grades: Memo<8> = Memo::new();
    for (i, line) in lines.enumerate() {
        // Lines 1 and 2 were the header; data starts at line 3.
        let lineno = i + 3;
        if line.is_empty() {
            continue;
        }
        fields.clear();
        fields.extend(line.split('\t'));
        if fields.len() != names.len() {
            return Err(IntakeRefusal::Arity { line: lineno });
        }
        let start = number(fields[at[5]]).ok_or(IntakeRefusal::Arity { line: lineno })?;
        let end = number(fields[at[6]]).ok_or(IntakeRefusal::Arity { line: lineno })?;
        let pred_text = fields[at[0]];
        let code = pred_code(pred_text);
        let object_text = fields[at[2]];
        let subject = subjects.id(fields[at[1]], symbols);
        let object = symbols.intern(object_text);
        let may = if code == P_MAY {
            let t = dispatch_target(object_text);
            if t.len() == object_text.len() {
                object
            } else {
                symbols.intern(t)
            }
        } else {
            NO_ID
        };
        if code == P_OTHER {
            let id = symbols.intern(pred_text);
            lanes.other_pred.push((lanes.pred.len() as u32, id));
        }
        lanes.pred.push(code);
        lanes.subject.push(subject);
        lanes.object.push(object);
        lanes.grade.push(grades.id(fields[at[3]], symbols));
        lanes.file.push(files.id(fields[at[4]], symbols));
        lanes.start.push(start);
        lanes.end.push(end);
        lanes.krate.push(kid);
        lanes.may_target.push(may);
    }
    lanes.set_digest(kid, digest(text.as_bytes()));
    Ok(())
}
