//! Durable identity for thought git: [`DurableRef`] and [`ThoughtCommitId`]
//! (EXO-148, D-TGB-3, EXO-379 gate 1).
//!
//! W0 is main, the persisted state; W1..=63 are resident thoughts
//! ([`crate::thought_lane`]). A thought becomes durable only when it lands:
//! `lance-graph-thought-git`'s `ThoughtTables::land` turns it into casts for
//! the one canonical writer (`LanceCycleWriter`), which coalesces every thought
//! landing in one supervisor cycle into one sparse batch and one Lance version
//! (`.claude/plans/thought-git-basics-v1.md`, D-TGB-3).
//!
//! - A [`DurableRef`] names that version: the dataset, the Lance branch, and
//!   the version number. It is Lance's own global version identifier
//!   (`Ref::Version(branch, version)` of a dataset), carried as plain data so
//!   this zero-dependency contract can name it.
//! - A [`ThoughtCommitId`] names one landed thought: the version it landed in
//!   and its ordinal within that version's batch.
//!
//! # Identities kept separate (D-TGL-G12)
//!
//! A slot index and its generation are resident bookkeeping. They are reused
//! (a slot is freed by squash, discard or land and taken again), and once a
//! batch is sealed the W bits are arbitrary. Neither appears in these types,
//! and there is no constructor from a slot, a lane or a generation. A consumer
//! cites a landed thought by its `ThoughtCommitId`, never by its slot.
//!
//! # The never-reused rule
//!
//! A `ThoughtCommitId` is never issued twice for different thoughts:
//!
//! 1. Lance never reuses a version number on a branch. Versions are appended;
//!    `restore` and compaction create new versions rather than rewriting old
//!    ones.
//! 2. One version holds one cycle's batch, and the writer refuses a second,
//!    different batch for the same cycle (`HashConflict`), so a version's batch
//!    is fixed once it is sealed.
//! 3. Within that batch each landed thought has its own ordinal.
//!
//! Rule 1 rests on the branch name naming one branch for the dataset's life.
//! Lance's `delete_branch` followed by `create_branch` with the same name would
//! restart that branch's history; a writer must not reuse a deleted branch's
//! name. That is a writer obligation, not something this type can check.
//!
//! Where these types live was an open operator question on EXO-148; the
//! operator decided on 2026-12-04 that they live here, in the contract, so
//! every driver and consumer can name them without depending on Lance.

use core::fmt;

/// One Lance version of one dataset on one branch: the durable reference a
/// resident thought branched from, or a landed thought lives in.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct DurableRef {
    dataset: Box<str>,
    branch: Option<Box<str>>,
    version: u64,
}

impl DurableRef {
    /// Version `version` of `dataset` on its main line (Lance's reserved
    /// `"main"`, written as no branch).
    #[must_use]
    pub fn main(dataset: &str, version: u64) -> Self {
        Self {
            dataset: dataset.into(),
            branch: None,
            version,
        }
    }

    /// Version `version` of `dataset` on the Lance branch `branch`. The name
    /// `"main"` is the main line itself, as Lance reserves it.
    #[must_use]
    pub fn on_branch(dataset: &str, branch: &str, version: u64) -> Self {
        Self {
            dataset: dataset.into(),
            branch: (branch != "main").then(|| branch.into()),
            version,
        }
    }

    /// The dataset, as the writer names it (its URI).
    #[must_use]
    pub fn dataset(&self) -> &str {
        &self.dataset
    }

    /// The Lance branch; `None` is the main line.
    #[must_use]
    pub fn branch(&self) -> Option<&str> {
        self.branch.as_deref()
    }

    /// The version number on that branch.
    #[must_use]
    pub fn version(&self) -> u64 {
        self.version
    }

    /// Whether `other` is a later version of the same dataset and branch. Two
    /// references on different datasets or branches are not ordered.
    #[must_use]
    pub fn precedes(&self, other: &Self) -> bool {
        self.dataset == other.dataset && self.branch == other.branch && self.version < other.version
    }
}

impl fmt::Display for DurableRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}@{}:{}",
            self.dataset,
            self.branch.as_deref().unwrap_or("main"),
            self.version
        )
    }
}

/// One landed thought: the version its cycle's batch landed in, and the
/// thought's ordinal within that batch. See the module docs for why it is
/// never reused, and why no slot or generation is part of it.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ThoughtCommitId {
    landed_in: DurableRef,
    ordinal: u32,
}

impl ThoughtCommitId {
    /// The thought landed as the `ordinal`-th of the batch sealed as
    /// `landed_in`. Issued by the canonical writer after the version exists.
    #[must_use]
    pub fn new(landed_in: DurableRef, ordinal: u32) -> Self {
        Self { landed_in, ordinal }
    }

    /// The version the thought landed in.
    #[must_use]
    pub fn landed_in(&self) -> &DurableRef {
        &self.landed_in
    }

    /// The thought's ordinal within its version's batch.
    #[must_use]
    pub fn ordinal(&self) -> u32 {
        self.ordinal
    }
}

impl fmt::Display for ThoughtCommitId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}#{}", self.landed_in, self.ordinal)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn main_and_the_main_branch_name_are_one_line() {
        assert_eq!(
            DurableRef::main("s3://a/t.lance", 7),
            DurableRef::on_branch("s3://a/t.lance", "main", 7)
        );
        assert_eq!(DurableRef::main("d", 7).branch(), None);
    }

    #[test]
    fn two_branches_at_the_same_version_are_told_apart() {
        // D-TGB-3 falsifier: "two Lance branches both at version 7 are told
        // apart".
        let a = DurableRef::on_branch("d", "exp-a", 7);
        let b = DurableRef::on_branch("d", "exp-b", 7);
        assert_ne!(a, b);
        assert_ne!(ThoughtCommitId::new(a, 0), ThoughtCommitId::new(b, 0));
    }

    #[test]
    fn thoughts_landed_in_one_version_differ_by_ordinal() {
        // D-TGB-3: two thoughts landing in one cycle produce one version
        // holding both; each keeps its own id.
        let v = DurableRef::main("d", 12);
        let first = ThoughtCommitId::new(v.clone(), 0);
        let second = ThoughtCommitId::new(v.clone(), 1);
        assert_ne!(first, second);
        assert_eq!(first.landed_in(), second.landed_in());
    }

    #[test]
    fn versions_order_only_within_one_dataset_and_branch() {
        let v7 = DurableRef::main("d", 7);
        let v8 = DurableRef::main("d", 8);
        assert!(v7.precedes(&v8));
        assert!(!v8.precedes(&v7));
        assert!(!v7.precedes(&v7));
        assert!(!v7.precedes(&DurableRef::on_branch("d", "exp", 8)));
        assert!(!v7.precedes(&DurableRef::main("other", 8)));
    }

    #[test]
    fn display_names_dataset_branch_version_and_ordinal() {
        let id = ThoughtCommitId::new(DurableRef::on_branch("d", "exp", 3), 2);
        assert_eq!(id.to_string(), "d@exp:3#2");
        assert_eq!(DurableRef::main("d", 3).to_string(), "d@main:3");
    }
}
