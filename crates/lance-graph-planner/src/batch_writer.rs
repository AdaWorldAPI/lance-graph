//! W1b ahead-firing batch writer — intent recording, nothing else.
//!
//! `cast()` records intent moves AHEAD of any storage write completing.
//! Payload-generic: the writer never inspects `P` (DTO purity — ownership
//! rides the cast pairing, never the DTO).
//!
//! **There is no confirmation bookkeeping here — by ruling (operator,
//! 2026-07-17, E-ACK-ELIMINATED-1).** Durability evidence is the written
//! row's own `LanceVersion` in Lance, read through `crate::temporal`
//! (`QueryReference::at` + deinterlace).
//!
//! > **STATUS: DECLARED — the read side is UNWIRED (verified 2026-07-27,
//! > §12 substrate trace).** The no-confirmation-ledger *ruling* is in force
//! > and this module obeys it. What is NOT yet true is the sentence above
//! > describing how durability is *observed*: `deinterlace` has no production
//! > caller (all call sites are in `temporal.rs`'s own `#[cfg(test)]` module),
//! > there is no production `DeinterlaceRow` implementor, and `cast()` itself
//! > has **zero production call sites**. Treat the paragraph above as the
//! > intended contract, not as a description of a running path. Ledger:
//! > `.claude/board/TECH_DEBT.md` TD-DOC-COMMENTS-CLAIM-UNWIRED-BEHAVIOUR.
//!
//! The intent records in this struct
//! are **ephemeral staging, not a durable WAL**: after a restart they are
//! gone and there is nothing to replay from them. The durable record is
//! the Lance row — a crash mid-write leaves it at an older `LanceVersion`,
//! and recovery is a pinned-reference read of what Lance holds, never a
//! replay from this struct. Do not add a confirmation ledger (a persisted
//! id→version map) under any name.
//!
//! **Zero-copy sink (operator ruling, plan Addendum-6):** `P` is a DESCRIPTOR
//! — (mailbox, dirty row-range, cycle) — never owned delta bytes. Deltas stay
//! in the SoA backing store; the sink reads them through
//! `NodeRowPacket::as_le_bytes` at flush time. The sink drains EAGERLY
//! (ASAP on cast, background), and the write masks the thinking and vice
//! versa: the thinker reports (casts) and moves on — "melden macht frei" —
//! it is NEVER refused. Stacked casts on the same row are stacked intent
//! records; the sink reads the LIVE store at flush, so one physical flush
//! coalesces all earlier intents for a row (last-state-wins; the move log
//! keeps the full ordered history).
//!
//! The kanban advance is the in-stream synchronous kanbanstep, fired inline by
//! whoever already holds the version — never from this module.
//!
//! > **⊘ CORRECTED 2026-08-04 — this paragraph named the wrong mechanism, and
//! > the wrong name propagated.** It used to read
//! > *"(`VersionScheduler::on_version → try_advance_phase(&mut)`)"*. No code
//! > does that. A session took this sentence at face value and carried
//! > `VersionScheduler` into a knowledge doc as part of this write path, where
//! > it then contradicted that same doc's own warning never to let a scheduler
//! > drive the advance. **The function wins over the comment.**
//! >
//! > `VersionScheduler` is real and live, but it belongs to the **version-tick
//! > / LIVE-query arm** — its own doc (`contract/scheduler.rs`) says it is what
//! > a `LIVE` query calls per `versions()` tick, i.e. something outside
//! > observes a new version and asks whether a mailbox should advance. That is
//! > the opposite direction from this module, where a thought *announces* where
//! > it intends to go before the write lands.
//! >
//! > **The actual consumer of this module's `moves` argument** is
//! > `lance_graph_supervisor::cycle_driver::collect_casts`: it drains the
//! > payloads, reads [`BatchWriter::intent_moves`] back, and seals the FIRST
//! > move per owner (in cast order) as that owner's `SweepSlot::paired_move`;
//! > every further move for an already-paired owner is held and re-cast next
//! > cycle rather than dropped. `persist_sink::recover_and_apply` then applies
//! > that paired move via `MailboxSoaOwner::try_advance_phase`, consulting no
//! > scheduler at any point.
//! >
//! > **Consequence a caller must know, stated nowhere else:** at most ONE move
//! > per owner per cycle is sealed. Casting three transitions for one mailbox
//! > performs one and defers two — and because the deferred ones do eventually
//! > apply, code assuming otherwise is wrong in a way nothing reports.
//!
//! Uses the REAL shipped kanban contract types
//! ([`lance_graph_contract::kanban::KanbanMove`],
//! [`lance_graph_contract::collapse_gate::MailboxId`]) — this module does not
//! mint a parallel `KanbanMove`; see the D-MBX-A6 Outcome adapter context in
//! `crate::strategy::style_strategy`.

use lance_graph_contract::collapse_gate::MailboxId;
use lance_graph_contract::kanban::KanbanMove;

/// Identity of one `cast()` — a write-ahead intent record.
///
/// Casts are numbered from 0 without a gap and none is ever taken back, so the
/// id IS the cast's position on the board: its derived `Ord` is cast order, and
/// reading a cast is reading that position.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CastId(pub u64);

/// Answers of a delegation resolver for 64 neighbouring mailbox ids: an answer
/// lies at its id, and it counts only where `present` has the bit.
struct ResolvedPage {
    /// The ids `page * 64 ..= page * 64 + 63`.
    page: MailboxId,
    present: u64,
    answers: [MailboxId; 64],
}

/// Ahead-firing batch writer: intent (`cast`) is visible immediately.
///
/// The cast names the mailbox it is recorded on behalf of, and that is all the
/// ownership this writer knows ([`BatchWriter::on_behalf_of`]). It answers no
/// "may I write?": a move that names another mailbox than its cast is refused
/// downstream by `persist_cycle` and `apply_sealed_transitions`. What
/// [`BatchWriter::resolve_owner`] remembers is a caller's own answer; no cast
/// reads it. Confirmation state does not exist here either (module doc).
pub struct BatchWriter<P> {
    /// Per cast, at the position its [`CastId`] names: the mailbox it was
    /// recorded on behalf of and its intent moves. Only ever appended to.
    board: Vec<(MailboxId, Vec<KanbanMove>)>,
    /// The payloads of the latest casts, not drained yet (payload-generic; the
    /// writer never inspects `P`). A drain takes all of them, so they always
    /// belong to the last `pending_payloads.len()` casts on the board.
    pending_payloads: Vec<P>,
    /// The row a cast lands on, at the position its [`CastId`] names, and one
    /// bit for each that says whether it named one: row 0 is a row. Both end at
    /// the last cast that did, so a writer without such casts keeps neither.
    rows: Vec<u64>,
    has_row: Vec<u64>,
    /// What [`BatchWriter::resolve_owner`] was told, in page order.
    resolved: Vec<ResolvedPage>,
}

impl<P> Default for BatchWriter<P> {
    fn default() -> Self {
        Self::new()
    }
}

impl<P> BatchWriter<P> {
    /// Construct an empty batch writer.
    pub fn new() -> Self {
        Self {
            board: Vec::new(),
            pending_payloads: Vec::new(),
            rows: Vec::new(),
            has_row: Vec::new(),
            resolved: Vec::new(),
        }
    }

    /// AHEAD: records the intent (moves visible immediately). Returns the
    /// cast id.
    ///
    /// "Melden macht frei" (plan Addendum-7): casting is REPORTING, never
    /// refused — stacked casts are stacked intent records, each with its
    /// own `CastId`.
    pub fn cast(&mut self, on_behalf: MailboxId, moves: Vec<KanbanMove>, payload: P) -> CastId {
        let cast = CastId(self.board.len() as u64);
        self.board.push((on_behalf, moves));
        self.pending_payloads.push(payload);
        cast
    }

    /// [`cast`](Self::cast) for a payload that lands on `row`. The row belongs
    /// to this cast from here on ([`row_of`](Self::row_of)), whatever else is
    /// cast before or after it. It is an address of its own: one mailbox may
    /// land on several rows, and several mailboxes on one.
    ///
    /// The writer keeps 8 bytes and 1 bit for each cast up to the last one that
    /// named a row, for as long as it keeps the cast itself: a drain takes the
    /// payloads alone.
    pub fn cast_at(
        &mut self,
        on_behalf: MailboxId,
        moves: Vec<KanbanMove>,
        payload: P,
        row: u64,
    ) -> CastId {
        let cast = self.cast(on_behalf, moves, payload);
        let at = self.board.len() - 1;
        self.rows.resize(at, 0);
        self.rows.push(row);
        self.has_row.resize(at / 64 + 1, 0);
        self.has_row[at / 64] |= 1 << (at % 64);
        cast
    }

    /// The row a cast named ([`cast_at`](Self::cast_at)), `None` for one that
    /// named none.
    #[must_use]
    pub fn row_of(&self, cast: CastId) -> Option<u64> {
        let at = usize::try_from(cast.0).ok()?;
        let named = self.has_row.get(at / 64)? >> (at % 64) & 1 == 1;
        named.then(|| self.rows[at])
    }

    /// The record at the position `cast` names.
    fn record(&self, cast: CastId) -> Option<&(MailboxId, Vec<KanbanMove>)> {
        self.board.get(usize::try_from(cast.0).ok()?)
    }

    /// Recorded casts, in ascending `CastId` (cast) order.
    #[must_use]
    pub fn casts(&self) -> Vec<CastId> {
        (0..self.board.len() as u64).map(CastId).collect()
    }

    /// Intent moves recorded for a cast.
    #[must_use]
    pub fn intent_moves(&self, cast: CastId) -> Option<&[KanbanMove]> {
        self.record(cast).map(|(_, moves)| moves.as_slice())
    }

    /// The mailbox a cast was recorded ON BEHALF OF — the delegation-audit
    /// surface (W4a cast pairing: consumers pair the owner at cast; wardens
    /// verify the pairing here, never on the DTO).
    #[must_use]
    pub fn on_behalf_of(&self, cast: CastId) -> Option<MailboxId> {
        self.record(cast).map(|(on_behalf, _)| *on_behalf)
    }

    /// Ask `resolver` once which mailbox answers for `on_behalf` and remember
    /// the answer for the life of this writer: `(owner, was_cache_hit)`. After
    /// the first call for a mailbox its `resolver` is not called again, also
    /// when a later one would answer differently.
    ///
    /// This is the W1c delegation cache (#631). It is a memo of the caller's
    /// decision and no authority: [`cast`](Self::cast) does not consult it, and
    /// the mailbox a cast names is the one it is recorded for. A mailbox that
    /// writes for itself needs no call, since its id already names it.
    pub fn resolve_owner(
        &mut self,
        on_behalf: MailboxId,
        resolver: impl FnOnce(MailboxId) -> MailboxId,
    ) -> (MailboxId, bool) {
        let (page, at) = (on_behalf / 64, (on_behalf % 64) as usize);
        let found = self.resolved.partition_point(|p| p.page < page);
        let known = self.resolved.get(found).filter(|p| p.page == page);
        if let Some(p) = known.filter(|p| p.present >> at & 1 == 1) {
            return (p.answers[at], true);
        }
        let held = known.is_some();
        let owner = resolver(on_behalf);
        if !held {
            let empty = ResolvedPage {
                page,
                present: 0,
                answers: [0; 64],
            };
            self.resolved.insert(found, empty);
        }
        let p = &mut self.resolved[found];
        p.present |= 1 << at;
        p.answers[at] = owner;
        (owner, false)
    }

    /// Hand the staged payloads to the sink and clear them, preserving
    /// cast order. This is the eager-drain handoff (module doc): the sink
    /// reads the LIVE backing store for the bytes, so draining a payload
    /// only releases the descriptor — it never serializes or copies the
    /// deltas. Without this the staging vector would grow unbounded.
    pub fn drain_pending_payloads(&mut self) -> impl Iterator<Item = (CastId, P)> + '_ {
        let first = (self.board.len() - self.pending_payloads.len()) as u64;
        (first..).map(CastId).zip(self.pending_payloads.drain(..))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn casting_is_fire_and_forget_and_stacks_freely() {
        let mut w: BatchWriter<u8> = BatchWriter::new();

        // The thinker casts and is freed at once — nothing to wait on,
        // and further casts stack freely as independent intent records.
        let c1 = w.cast(7, vec![], 0);
        let c2 = w.cast(7, vec![], 1);
        let c3 = w.cast(7, vec![], 2);
        assert_eq!(w.casts(), vec![c1, c2, c3], "cast (insertion) order");
        assert_eq!(w.on_behalf_of(c2), Some(7));
    }

    #[test]
    fn intent_moves_stay_readable_for_replay_comparison() {
        // Crash-replay is a temporal READ elsewhere; this struct's only
        // job is that recorded intents remain readable to compare against
        // what Lance holds.
        let mut w: BatchWriter<u8> = BatchWriter::new();
        let cast = w.cast(7, vec![], 0);
        assert!(w.intent_moves(cast).is_some(), "intent remains readable");
        assert_eq!(w.intent_moves(CastId(9999)), None, "stray id: nothing");
    }

    #[test]
    fn delegation_cache_resolves_once_then_hits() {
        let mut w: BatchWriter<u8> = BatchWriter::new();
        let (owner, hit) = w.resolve_owner(3, |_| 11);
        assert_eq!((owner, hit), (11, false), "first resolve is a miss");
        let (owner, hit) = w.resolve_owner(3, |_| unreachable!("cached"));
        assert_eq!((owner, hit), (11, true), "second resolve is a cache hit");
    }

    /// Owner 0 and a mailbox nobody asked about are different things, over the
    /// whole id range and in any order of asking.
    #[test]
    fn an_answer_of_zero_is_an_answer_and_no_answer_is_none() {
        let mut w: BatchWriter<u8> = BatchWriter::new();
        let ids = [u32::MAX, 0, 64, 63, 1 << 31, 65_535, 65_536, 62];
        for id in ids {
            assert_eq!(w.resolve_owner(id, |_| 0), (0, false), "{id}");
        }
        for id in ids {
            assert_eq!(w.resolve_owner(id, |_| unreachable!()), (0, true), "{id}");
        }
        for id in [1, 61, 65, u32::MAX - 1] {
            assert_eq!(w.resolve_owner(id, |id| !id), (!id, false), "{id}");
        }
    }

    #[test]
    fn draining_payloads_hands_them_off_in_cast_order_and_clears() {
        let mut w: BatchWriter<u8> = BatchWriter::new();
        let c0 = w.cast(7, vec![], 10);
        let c1 = w.cast(7, vec![], 20);
        let drained: Vec<_> = w.drain_pending_payloads().collect();
        assert_eq!(drained, vec![(c0, 10), (c1, 20)], "cast order preserved");
        // Second drain is empty — the staging vector was cleared.
        assert_eq!(w.drain_pending_payloads().count(), 0, "drain clears");
        // Intent records are independent of payload staging and survive.
        assert_eq!(w.casts(), vec![c0, c1]);
    }

    #[test]
    fn casts_after_a_drain_keep_counting_and_pair_with_their_own_payload() {
        let mut w: BatchWriter<u8> = BatchWriter::new();
        w.cast(7, vec![], 10);
        w.cast(8, vec![], 20);
        // A drain that is dropped unread still takes everything.
        drop(w.drain_pending_payloads());
        let c2 = w.cast(9, vec![], 30);
        let c3 = w.cast(7, vec![], 40);
        assert_eq!((c2, c3), (CastId(2), CastId(3)));
        let drained: Vec<_> = w.drain_pending_payloads().collect();
        assert_eq!(drained, vec![(c2, 30), (c3, 40)]);
        assert_eq!(w.on_behalf_of(c2), Some(9));
        assert_eq!(w.on_behalf_of(CastId(4)), None, "not cast yet");
        assert_eq!(w.on_behalf_of(CastId(u64::MAX)), None);
    }

    /// Row 0 and no row are different things, and a row stays with its cast
    /// through other casts and a drain.
    #[test]
    fn a_row_belongs_to_the_cast_that_named_it() {
        let mut w: BatchWriter<u8> = BatchWriter::new();
        w.cast(7, vec![], 1);
        assert!(w.rows.is_empty() && w.has_row.is_empty(), "nothing is kept");
        let named = |i: u64| (i % 3 == 0).then_some(if i % 2 == 0 { 0 } else { u64::MAX - i });
        for i in 1..200 {
            match named(i) {
                Some(row) => w.cast_at(7, vec![], 2, row),
                None => w.cast(8, vec![], 3),
            };
            if i == 100 {
                drop(w.drain_pending_payloads());
            }
        }
        for i in 1..200 {
            assert_eq!(w.row_of(CastId(i)), named(i), "{i}");
            let owner = if named(i).is_some() { 7 } else { 8 };
            assert_eq!(w.on_behalf_of(CastId(i)), Some(owner), "{i}");
        }
        for stray in [0, 200, u64::MAX] {
            assert_eq!(w.row_of(CastId(stray)), None, "{stray}");
        }
    }
}
