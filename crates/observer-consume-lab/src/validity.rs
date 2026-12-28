//! Minimum borrowing-validity contract composed from existing DT64 types:
//! `FrameStore`/`Frame` issuer identity + revisions, `CodeTable` generations on
//! the same `FrameStore`, and `Guards` (`Focus`, `Scope`). No parallel IDs.

use lance_graph_dt64::dr::{
    CodeRead, CodeSpaceId, CodeTable, Focus, Frame, FrameRefusal, FrameStore, GuardRefusal, Guards,
    Scope, ValueKey,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ValidityRefusal {
    Frame(FrameRefusal),
    Guard(GuardRefusal),
    Code(CodeRead),
}

impl From<FrameRefusal> for ValidityRefusal {
    fn from(e: FrameRefusal) -> Self {
        Self::Frame(e)
    }
}
impl From<GuardRefusal> for ValidityRefusal {
    fn from(e: GuardRefusal) -> Self {
        Self::Guard(e)
    }
}
impl From<CodeRead> for ValidityRefusal {
    fn from(e: CodeRead) -> Self {
        Self::Code(e)
    }
}

/// The complete current-read witness: positions were resolved under `frame`
/// and code meanings under `code_frame` (normally the same frame).
pub struct ValidityWitness<'a> {
    pub frames: &'a FrameStore,
    pub frame: &'a Frame,
    pub code_frame: &'a Frame,
}

impl<'a> ValidityWitness<'a> {
    /// Both coordinate assignment and code-value interpretation must belong
    /// to the CURRENT seal of this store. Checking only numeric map_generation
    /// or positions fails `ForeignFrame`, `FrameResealed` and code-epoch drift.
    pub fn check(&self) -> Result<(), ValidityRefusal> {
        self.frames.check(self.frame)?;
        self.frames.check(self.code_frame)?;
        Ok(())
    }

    /// Adds focus (selection focus) and scope (authorization) checks via
    /// the existing `Guards` type against the observed `(now_focus, now_scope)`.
    pub fn check_with_guards(
        &self,
        focus: Focus,
        scope: Scope,
        now: (Focus, Scope),
    ) -> Result<(), ValidityRefusal> {
        self.check()?;
        let guards = Guards {
            frame: self.frame.clone(),
            focus,
            scope,
        };
        guards.check(self.frames, now)?;
        Ok(())
    }

    /// Current meaning of `code` in `space` (refuses a stale `code_frame`).
    pub fn meaning_now(
        &self,
        codes: &CodeTable<u32>,
        space: &CodeSpaceId,
        code: u32,
    ) -> Result<ValueKey, ValidityRefusal> {
        self.check()?;
        Ok(codes.key(self.code_frame, space, code)?.clone())
    }
}

/// Explicit HISTORICAL replay of code meaning at an older frame's version.
/// Never used as a silent fallback for current reads: caller opts in by name.
pub fn meaning_at_historical_frame(
    frames: &FrameStore,
    codes: &CodeTable<u32>,
    frame: &Frame,
    space: &CodeSpaceId,
    code: u32,
) -> Result<ValueKey, ValidityRefusal> {
    // Confirms this store issued `frame` (though it need not be current).
    frames.issued(frame)?;
    Ok(codes.key(frame, space, code)?.clone())
}

#[cfg(test)]
mod unit_tests {
    use super::*;
    use lance_graph_dt64::dr::FrameRevisions;

    fn store() -> FrameStore {
        FrameStore::new(FrameRevisions {
            source: 1,
            relation_map: 2,
            coordinates: 3,
        })
    }

    #[test]
    fn check_with_guards_accepts_matching_focus_and_scope() {
        let fs = store();
        let f = fs.seal();
        let w = ValidityWitness {
            frames: &fs,
            frame: &f,
            code_frame: &f,
        };
        assert_eq!(
            w.check_with_guards(
                Focus { revision: 5 },
                Scope { id: 9 },
                (Focus { revision: 5 }, Scope { id: 9 })
            ),
            Ok(())
        );
    }

    #[test]
    fn check_with_guards_refuses_changed_focus() {
        let fs = store();
        let f = fs.seal();
        let w = ValidityWitness {
            frames: &fs,
            frame: &f,
            code_frame: &f,
        };
        assert_eq!(
            w.check_with_guards(
                Focus { revision: 5 },
                Scope { id: 9 },
                (Focus { revision: 6 }, Scope { id: 9 })
            ),
            Err(ValidityRefusal::Guard(GuardRefusal::FocusChanged))
        );
    }

    #[test]
    fn check_with_guards_refuses_changed_scope() {
        let fs = store();
        let f = fs.seal();
        let w = ValidityWitness {
            frames: &fs,
            frame: &f,
            code_frame: &f,
        };
        assert_eq!(
            w.check_with_guards(
                Focus { revision: 5 },
                Scope { id: 9 },
                (Focus { revision: 5 }, Scope { id: 10 })
            ),
            Err(ValidityRefusal::Guard(GuardRefusal::ScopeChanged))
        );
    }

    #[test]
    fn check_with_guards_refuses_stale_code_frame_even_when_data_frame_current() {
        let mut fs = store();
        let old = fs.seal();
        fs.advance(FrameRevisions {
            source: 2,
            relation_map: 2,
            coordinates: 3,
        });
        let current = fs.seal();
        let w = ValidityWitness {
            frames: &fs,
            frame: &current,
            code_frame: &old,
        };
        assert_eq!(
            w.check_with_guards(
                Focus { revision: 5 },
                Scope { id: 9 },
                (Focus { revision: 5 }, Scope { id: 9 })
            ),
            Err(ValidityRefusal::Frame(FrameRefusal::SourceChanged))
        );
    }
}
