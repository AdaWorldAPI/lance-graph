//! The Rubicon phases trigger the resident thoughts.
//!
//! The loop itself exists: casts go through `BatchWriter`, the supervisor's
//! `cycle_driver` seals them, and `try_advance_phase` applies the sealed move.
//! What was missing is the step from an applied move to thinking, and a caller
//! that goes round. [`ThoughtCycle`] is the step, [`Board`] goes round. Neither
//! owns a phase, a transition rule or an executor; the applied [`KanbanMove`]
//! is the only trigger, and each phase calls what is already there:
//!
//! | the mailbox entered | what runs |
//! |---|---|
//! | `CognitiveWork` | every alternative is an [`Overlay`] thought, replayed over W0 by `ThoughtTables::rebase` |
//! | `Evaluation` | refuted thoughts are discarded, `resolve::decide_with` picks among the rest, [`run`] routes the phase (DT64 `route_on_revision`) |
//! | `Plan`, `Planning` | the contract's `advance()`; the thoughts stay live |
//! | `Commit`, `Prune` | the thoughts are discarded |
//!
//! **Predictive branching.** Up to 63 alternatives are worked out side by side
//! before anything is known to be right. W0 is borrowed and never written.
//! [`Thinking::observe`] then compares each one with what happened.
//!
//! **Ties.** When the beliefs leave several thoughts equally strong, a
//! [`TieRule`] decides. The rule is code the caller passes in
//! ([`ThoughtCycle::with_tie_rule`], [`Board::set_tie_rule`]); without one it
//! is [`lowest_lane`]. It breaks a tie and nothing else: it is not asked when
//! one thought is ahead or when nobody believes the leaders, and the thought
//! it picks still needs a verdict that may land. A rule that answers `None`
//! ([`keep_open`]) sends the tie to the router as `Suspend`, and the mailbox
//! stays in `Evaluation` until the next step asks again.
//!
//! **Landing.** The winner's rows and its `Evaluation -> Commit` move are cast
//! together, the move on the first row, so one seal carries both. The thoughts
//! are discarded only when that move comes back applied. A landing is sealed
//! against the W0 its thought read, so it never overwrites a newer one.
//!
//! The alternatives answer one question, so their beliefs are comparable as
//! wholes. Two thoughts that read the same are one offer, not two votes.
//!
//! Everything here runs inside lance-graph. An outer orchestrator may call
//! [`Board::step`]; nothing here calls or needs one.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

use causal_edge::CausalEdge64;
use lance_graph_contract::alpha::{AlphaAddr, AlphaAllocation};
use lance_graph_contract::canonical_node::NodeRow;
use lance_graph_contract::collapse_gate::MailboxId;
use lance_graph_contract::kanban::{ExecTarget, KanbanColumn, KanbanMove};
use lance_graph_contract::revision::{CounterfactualVerdict, EvidentialEffect, RevisionVerdict};
use lance_graph_contract::scheduler::DatasetVersion;
use lance_graph_dt64::rubicon::{ROUTE_ON_REVISION, RUBICON_CLASS};
use lance_graph_dt64::{BindStore, MethodRef};
use lance_graph_planner::batch_writer::BatchWriter;
use lance_graph_planner::persist_sink::{CommitOutcome, CycleFrame, CycleId, SweepSlot, WalSink};
use lance_graph_supervisor::cycle_driver::{
    apply_sealed_transitions, collect_casts, seal_cycle, CycleError, MailboxFleet, SealRecovery,
};
use lance_graph_thought_git::resolve::{
    certification_rank, decide_with, expectation_key, Decision,
};
use lance_graph_thought_git::slots::{Eviction, Slot, Stale, LIVE_SLOTS};
use lance_graph_thought_git::spaces::reads::{Checkout, Head};
use lance_graph_thought_git::spaces::{Placement, Refusal, TableId, ThoughtTables};

use crate::overlay::{Overlay, Thought};
use crate::{run, FlowRefusal};

/// The rows a thought concludes: `(address, new row image)`.
pub type Rows = Vec<(AlphaAddr, [u8; 512])>;

/// The thinking a phase triggers. The caller supplies it, because admitting
/// and executing a method is the caller's (as in [`Overlay::replay`]).
pub trait Thinking {
    /// Admit `method` and run it over W0. `None`: it does not apply there.
    fn think(&mut self, method: &MethodRef, w0: &[NodeRow]) -> Option<Rows>;

    /// Compare what the thought predicted with what happened. `None`: refuted.
    ///
    /// The belief ranks the thoughts and the verdict decides whether the best
    /// one may land. Both have a producer already: `pearl::revise` writes the
    /// certification `resolve::decide` ranks by, and
    /// `pearl::Measured::revision_verdict` is the verdict, `Necessary` only
    /// after a load-bearing cut. `pearl::hydrate` moves the topology alone and
    /// so never breaks a tie.
    fn observe(
        &mut self,
        method: &MethodRef,
        predicted: &Checkout<'_, '_>,
    ) -> Option<(CausalEdge64, RevisionVerdict)>;
}

/// What decides between thoughts whose beliefs are equally strong: given each
/// of them with its belief, in no promised order, the slot of the one that
/// wins. `None`, or a slot that was not offered, leaves the tie open.
///
/// The beliefs tie on certification and expectation only. They can still
/// differ in what they are about or in their topology, and a rule may use that.
pub type TieRule = fn(&[(Slot, CausalEdge64)]) -> Option<Slot>;

/// The default [`TieRule`]: the lowest lane wins. A choice, not evidence.
#[must_use]
pub fn lowest_lane(tied: &[(Slot, CausalEdge64)]) -> Option<Slot> {
    tied.iter().map(|t| t.0).min_by_key(|s| s.index)
}

/// The [`TieRule`] that breaks no tie: the mailbox rests until something new
/// is observed.
#[must_use]
pub fn keep_open(_: &[(Slot, CausalEdge64)]) -> Option<Slot> {
    None
}

/// Why a triggered step did not run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CycleRefusal {
    /// More alternatives than live lanes. Nothing is evicted to fit them.
    TooManyAlternatives(usize),
    /// DT64 or the Rubicon word refused.
    Flow(FlowRefusal),
    /// The thought tables refused.
    Tables(Refusal),
    /// A thought's slot is no longer live.
    Stale(Stale),
}

impl From<FlowRefusal> for CycleRefusal {
    fn from(r: FlowRefusal) -> Self {
        CycleRefusal::Flow(r)
    }
}
impl From<Refusal> for CycleRefusal {
    fn from(r: Refusal) -> Self {
        CycleRefusal::Tables(r)
    }
}
impl From<Stale> for CycleRefusal {
    fn from(s: Stale) -> Self {
        CycleRefusal::Stale(s)
    }
}

/// One mailbox's thoughts, driven by the moves applied to that mailbox.
pub struct ThoughtCycle<'a> {
    store: &'a BindStore,
    route: MethodRef,
    alternatives: Vec<MethodRef>,
    w0: &'a AlphaAllocation<'a>,
    tables: ThoughtTables<'a>,
    overlay: Overlay,
    live: Vec<Thought>,
    /// The last move applied to the mailbox.
    at: KanbanMove,
    /// The W0 row of each cast staged and not yet collected, in cast order.
    rows: VecDeque<u64>,
    tie: TieRule,
    /// The slot the tie rule picked in the last evaluation.
    picked: Option<Slot>,
}

impl<'a> ThoughtCycle<'a> {
    /// The thoughts of `mailbox` over `w0`. `alternatives` are the methods
    /// that entering `CognitiveWork` triggers, issued by `store`, which must
    /// also hold the Rubicon lifecycle (`register_rubicon`).
    ///
    /// # Errors
    /// [`CycleRefusal::TooManyAlternatives`], or the store does not hold the
    /// routing method.
    pub fn new(
        store: &'a BindStore,
        w0: &'a AlphaAllocation<'a>,
        mailbox: MailboxId,
        alternatives: Vec<MethodRef>,
    ) -> Result<Self, CycleRefusal> {
        if alternatives.len() > LIVE_SLOTS {
            return Err(CycleRefusal::TooManyAlternatives(alternatives.len()));
        }
        let mut tables = ThoughtTables::over(w0, 0);
        for _ in &alternatives {
            tables.open_table()?;
        }
        Ok(ThoughtCycle {
            store,
            route: store
                .method_ref(RUBICON_CLASS, ROUTE_ON_REVISION)
                .map_err(FlowRefusal::from)?,
            alternatives,
            w0,
            tables,
            overlay: Overlay::new(Eviction::Fifo),
            live: Vec::new(),
            at: KanbanMove {
                mailbox,
                from: KanbanColumn::Planning,
                to: KanbanColumn::Planning,
                witness_chain_position: 0,
                exec: ExecTarget::Native,
            },
            rows: VecDeque::new(),
            tie: lowest_lane,
            picked: None,
        })
    }

    /// Decide ties by `rule` instead of [`lowest_lane`].
    #[must_use]
    pub fn with_tie_rule(mut self, rule: TieRule) -> Self {
        self.tie = rule;
        self
    }

    /// The thought the last evaluation chose by the [`TieRule`] and not by its
    /// belief. `None`: there was no tie, or it stayed open. This is kept in
    /// memory only; the landed rows do not say it.
    #[must_use]
    pub fn picked_by_rule(&self) -> Option<Slot> {
        self.picked
    }

    /// The live thoughts.
    #[must_use]
    pub fn thoughts(&self) -> &[Thought] {
        &self.live
    }

    /// The thought tables, for reading.
    #[must_use]
    pub fn tables(&self) -> &ThoughtTables<'a> {
        &self.tables
    }

    /// The mailbox this cycle thinks for.
    #[must_use]
    pub fn mailbox(&self) -> MailboxId {
        self.at.mailbox
    }

    /// The last move applied to the mailbox.
    #[must_use]
    pub fn at(&self) -> KanbanMove {
        self.at
    }

    /// Make sure the next move is staged when nothing triggered it: the first
    /// move out of `Planning`, a cast lost to a failed seal, or a mailbox that
    /// rested in `Evaluation` and is asked again. Does nothing when a cast is
    /// already staged or the mailbox is done.
    ///
    /// # Errors
    /// As [`on_applied`](Self::on_applied).
    pub fn stage(
        &mut self,
        thinking: &mut impl Thinking,
        writer: &mut BatchWriter<Vec<u8>>,
    ) -> Result<Option<KanbanColumn>, CycleRefusal> {
        if !self.rows.is_empty() {
            return Ok(None);
        }
        match self.at.to {
            KanbanColumn::Evaluation => self.evaluate(thinking, writer),
            phase => Ok(self.cast(phase.advance(), Vec::new(), writer)),
        }
    }

    /// The W0 row of the next collected cast: this mailbox's `row_of` for
    /// `cycle_driver::collect_casts`, which asks once per cast, in cast order.
    pub fn next_row(&mut self) -> u64 {
        self.rows.pop_front().unwrap_or(0)
    }

    /// `applied` was applied to the mailbox by `try_advance_phase`: run what
    /// its phase triggers and cast the next move. Returns the phase the cast
    /// asks for, `None` when the mailbox rests or is done. A move of another
    /// mailbox triggers nothing.
    ///
    /// # Errors
    /// See [`CycleRefusal`]. Nothing is cast on an error.
    pub fn on_applied(
        &mut self,
        applied: &KanbanMove,
        thinking: &mut impl Thinking,
        writer: &mut BatchWriter<Vec<u8>>,
    ) -> Result<Option<KanbanColumn>, CycleRefusal> {
        if applied.mailbox != self.at.mailbox {
            return Ok(None);
        }
        self.at = *applied;
        match applied.to {
            KanbanColumn::Evaluation => return self.evaluate(thinking, writer),
            KanbanColumn::CognitiveWork => {
                self.place_missing()?;
                let tables = std::mem::replace(&mut self.tables, ThoughtTables::over(self.w0, 0));
                self.tables = self.replay(tables, self.w0, thinking)?;
            }
            KanbanColumn::Commit | KanbanColumn::Prune => {
                for t in std::mem::take(&mut self.live) {
                    self.drop_thought(&t)?;
                }
            }
            KanbanColumn::Planning | KanbanColumn::Plan => {}
        }
        Ok(self.cast(applied.to.advance(), Vec::new(), writer))
    }

    /// Evaluate the live thoughts and cast the move the router returns.
    fn evaluate(
        &mut self,
        thinking: &mut impl Thinking,
        writer: &mut BatchWriter<Vec<u8>>,
    ) -> Result<Option<KanbanColumn>, CycleRefusal> {
        let phase = KanbanColumn::Evaluation;
        self.picked = None;
        let mut standing: Vec<(Slot, CausalEdge64, RevisionVerdict)> = Vec::new();
        for t in std::mem::take(&mut self.live) {
            let predicted = self.tables.checkout(Head::Thought(t.slot))?;
            match thinking.observe(&t.method, &predicted) {
                Some((belief, verdict)) => {
                    standing.push((t.slot, belief, verdict));
                    self.live.push(t);
                }
                None => self.drop_thought(&t)?,
            }
        }
        if standing.is_empty() {
            return Ok(self.cast(phase.veto(), Vec::new(), writer));
        }
        // Each offer is named by the first thought that reads the same.
        let mut offers = Vec::with_capacity(standing.len());
        for &(slot, belief, _) in &standing {
            let mut value = slot;
            for &(first, ..) in &standing {
                let same = self
                    .tables
                    .diff(Head::Thought(first), Head::Thought(slot))?
                    .is_empty();
                if same {
                    value = first;
                    break;
                }
            }
            offers.push((value, value, Some(belief)));
        }
        let rank = |b: CausalEdge64| (certification_rank(b), expectation_key(b));
        let (rule, mut picked) = (self.tie, None);
        let decision = decide_with(offers.iter().copied(), |values| {
            let offered = || {
                let all = offers.iter().zip(&standing);
                all.filter(|(o, _)| values.contains(&o.0))
                    .map(|(o, &(slot, belief, _))| (o.0, slot, belief))
            };
            let top = offered().map(|(.., b)| rank(b)).max()?;
            let tied: Vec<(Slot, CausalEdge64)> = offered()
                .filter(|&(.., b)| rank(b) == top)
                .map(|(_, slot, b)| (slot, b))
                .collect();
            picked = rule(&tied).filter(|p| tied.iter().any(|t| t.0 == *p));
            offered().find(|o| Some(o.1) == picked).map(|o| o.0)
        });
        let winner = match decision {
            Decision::Lands { value, .. } => Some(value),
            Decision::Open => None,
        };
        self.picked = picked;
        // The verdict belongs to the belief that won, not to the first thought
        // that reads the same. Equal beliefs that judge differently stay open.
        let mut best: Option<((u8, i64), RevisionVerdict)> = None;
        for (offer, &(_, belief, verdict)) in offers.iter().zip(&standing) {
            if Some(offer.0) != winner {
                continue;
            }
            let rank = rank(belief);
            best = match best {
                Some((top, _)) if rank < top => best,
                Some((top, held)) if rank == top && held != verdict => Some((top, OPEN)),
                _ => Some((rank, verdict)),
            };
        }
        let verdict = best.map_or(OPEN, |b| b.1);
        let to = run(self.store, &self.route, phase, verdict)?;
        let landing = match winner {
            Some(slot) if to == Some(KanbanColumn::Commit) => self
                .tables
                // Cycle and position are stamped by `collect_casts`.
                .land(slot, CycleId(0), self.at.mailbox, 0)?
                .into_iter()
                .map(|s| (s.row, s.payload))
                .collect(),
            _ => Vec::new(),
        };
        Ok(self.cast(to, landing, writer))
    }

    /// W0 moved (another landing, or this one was fenced): replay every live
    /// thought over the new W0. The mailbox keeps its phase, and
    /// [`stage`](Self::stage) casts its next move again. Casts staged from the
    /// old W0 and not collected must be dropped by the caller.
    ///
    /// # Errors
    /// See [`CycleRefusal`].
    pub fn onto<'b>(
        mut self,
        w0: &'b AlphaAllocation<'b>,
        thinking: &mut impl Thinking,
    ) -> Result<ThoughtCycle<'b>, CycleRefusal>
    where
        'a: 'b,
    {
        let tables = std::mem::replace(&mut self.tables, ThoughtTables::over(self.w0, 0));
        let tables = self.replay(tables, w0, thinking)?;
        Ok(ThoughtCycle {
            store: self.store,
            route: self.route,
            alternatives: self.alternatives,
            w0,
            tables,
            overlay: self.overlay,
            live: self.live,
            at: self.at,
            rows: VecDeque::new(),
            tie: self.tie,
            picked: self.picked,
        })
    }

    /// Give every alternative that is not live a slot and the table of that
    /// slot. One that is live keeps both, so a repeated trigger adds nothing.
    fn place_missing(&mut self) -> Result<(), CycleRefusal> {
        for (i, method) in self.alternatives.iter().enumerate() {
            if self.live.iter().any(|t| t.method == *method) {
                continue;
            }
            let (t, _) = self.overlay.place(i as u32, None, method.clone())?;
            self.tables
                .place(t.slot, Placement::Table(TableId(t.slot.index - 1)))?;
            self.live.push(t);
        }
        Ok(())
    }

    /// Replay every live thought over `w0`. A thought that no longer applies,
    /// or that concludes what W0 already says, is freed.
    fn replay<'b>(
        &mut self,
        tables: ThoughtTables<'_>,
        w0: &'b AlphaAllocation<'b>,
        thinking: &mut impl Thinking,
    ) -> Result<ThoughtTables<'b>, CycleRefusal> {
        let live = &self.live;
        let (next, kept, _, _) = tables.rebase(w0, self.at.witness_chain_position, |slot, w0| {
            let t = live.iter().find(|t| t.slot == slot)?;
            thinking.think(&t.method, w0.base())
        });
        for t in std::mem::take(&mut self.live) {
            if kept >> t.slot.index & 1 == 1 {
                self.live.push(t);
            } else {
                self.overlay.discard(&t)?;
            }
        }
        Ok(next)
    }

    fn drop_thought(&mut self, t: &Thought) -> Result<(), CycleRefusal> {
        self.tables.discard(t.slot)?;
        self.overlay.discard(t)?;
        Ok(())
    }

    /// Cast `landing` on behalf of the mailbox with the move to `to` on its
    /// first row, or the move alone when there is no row.
    fn cast(
        &mut self,
        to: Option<KanbanColumn>,
        landing: Vec<(u64, Vec<u8>)>,
        writer: &mut BatchWriter<Vec<u8>>,
    ) -> Option<KanbanColumn> {
        let mv = KanbanMove {
            from: self.at.to,
            to: to?,
            ..self.at
        };
        let mut moves = vec![mv];
        let alone = landing.is_empty().then(|| (0, Vec::new()));
        for (row, payload) in landing.into_iter().chain(alone) {
            writer.cast(mv.mailbox, std::mem::take(&mut moves), payload);
            self.rows.push_back(row);
        }
        to
    }
}

/// No thought is strictly ahead: the router's own word for an open tension.
const OPEN: RevisionVerdict = RevisionVerdict {
    effect: EvidentialEffect::Suspend,
    counterfactual: CounterfactualVerdict::NotRun,
};

/// Why a step of the board stopped.
#[derive(Debug)]
pub enum StepError {
    /// The seal or the applying failed. After `Fenced`, W0 moved, also when
    /// this board's own last landing moved it: take the board
    /// [`onto`](Board::onto) the new one and step again. After `Ambiguous`,
    /// step again; the board kept the attempt and submits the same one.
    Cycle(CycleError),
    /// A triggered thought step was refused.
    Thought(MailboxId, CycleRefusal),
}

/// The loop: one board of mailboxes over one W0 and one writer.
///
/// [`step`](Self::step) is the cycle driver's `collect_casts`, `seal_cycle`
/// and `apply_sealed_transitions` (through `try_advance_phase`), followed by
/// the trigger for every move that was applied.
pub struct Board<'a, S, F, T> {
    sink: S,
    fleet: F,
    writer: BatchWriter<Vec<u8>>,
    /// Ordered, so that which of two landings yields does not vary. Boxed,
    /// because a map node holds several entries inline and `T` may be large.
    minds: BTreeMap<MailboxId, Box<(ThoughtCycle<'a>, T)>>,
    /// The version of the W0 the minds read: the base of every seal.
    over: DatasetVersion,
    head: DatasetVersion,
    cycle: CycleId,
    /// Above every stream position used; the writer's cast ids count from it.
    position_base: u64,
    /// A seal whose outcome is unknown or contradicted, byte for byte.
    /// Nothing else is staged until it is settled.
    unsettled: Option<(CycleFrame, Vec<SweepSlot>)>,
    watermarks: HashMap<MailboxId, Option<u64>>,
}

impl<'a, S: WalSink, F: MailboxFleet, T: Thinking> Board<'a, S, F, T> {
    /// A board that seals into `sink`, whose head `head` is the version of the
    /// W0 the minds are over. `after` is the
    /// last cycle already sealed there; `position_base` is above every stream
    /// position already used there.
    pub fn new(
        sink: S,
        fleet: F,
        head: DatasetVersion,
        after: CycleId,
        position_base: u64,
    ) -> Self {
        Board {
            sink,
            fleet,
            writer: BatchWriter::new(),
            minds: BTreeMap::new(),
            over: head,
            head,
            cycle: after,
            position_base,
            unsettled: None,
            watermarks: HashMap::new(),
        }
    }

    /// Think for a mailbox of the fleet that is in `Planning`.
    #[must_use]
    pub fn with(mut self, cycle: ThoughtCycle<'a>, thinking: T) -> Self {
        self.minds
            .insert(cycle.mailbox(), Box::new((cycle, thinking)));
        self
    }

    /// The thoughts of `mailbox`, and its last applied move.
    #[must_use]
    pub fn mind(&self, mailbox: MailboxId) -> Option<&ThoughtCycle<'a>> {
        self.minds.get(&mailbox).map(|m| &m.0)
    }

    /// The caller's thinking for `mailbox`, to hand it new evidence.
    pub fn thinking_mut(&mut self, mailbox: MailboxId) -> Option<&mut T> {
        self.minds.get_mut(&mailbox).map(|m| &mut m.1)
    }

    /// Decide the ties of `mailbox` by `rule` from its next evaluation on. A
    /// mailbox that rests on a tie is evaluated again by the next step.
    /// `false`: the board does not think for that mailbox.
    pub fn set_tie_rule(&mut self, mailbox: MailboxId, rule: TieRule) -> bool {
        let mind = self.minds.get_mut(&mailbox);
        mind.map(|m| m.0.tie = rule).is_some()
    }

    /// The fleet, for reading.
    pub fn fleet(&self) -> &F {
        &self.fleet
    }

    /// The version the last landing published.
    #[must_use]
    pub fn head(&self) -> DatasetVersion {
        self.head
    }

    /// Cast records the writer holds.
    #[must_use]
    pub fn staged(&self) -> usize {
        self.writer.casts().len()
    }

    /// The first stream position not used yet: the `position_base` of a board
    /// that continues this one.
    #[must_use]
    pub fn next_position(&self) -> u64 {
        self.position_base + self.writer.casts().last().map_or(0, |c| c.0 + 1)
    }

    /// Move every mailbox that can move by one phase, sealed as one cycle, and
    /// run what the new phases trigger. Returns the applied moves; empty means
    /// that every mailbox rests or is done, and nothing was sealed.
    ///
    /// Two mailboxes that land the same row do not share a seal: the first one
    /// cast lands, and the other replays over it (see [`StepError::Cycle`]).
    ///
    /// Drive the future to its end. Dropped during the seal, it leaves the
    /// outcome unknown and the attempt is gone.
    ///
    /// # Errors
    /// See [`StepError`]. A mailbox whose move was not applied keeps its phase
    /// and its thoughts, and the next step stages the move again.
    pub async fn step(&mut self) -> Result<Vec<KanbanMove>, StepError> {
        let (frame, casts) = match self.unsettled.take() {
            Some(attempt) => attempt,
            None => match self.collect()? {
                Some(fresh) => fresh,
                None => return Ok(Vec::new()),
            },
        };
        let sealed = match seal_cycle(&mut self.sink, frame, casts).await {
            Ok(sealed) => sealed,
            Err(f) => {
                if matches!(
                    f.recovery(),
                    SealRecovery::ResubmitFrozen | SealRecovery::Escalate
                ) {
                    self.unsettled = Some((f.frame, f.casts.clone()));
                }
                return Err(StepError::Cycle(CycleError::Seal(f)));
            }
        };
        match sealed.outcome {
            CommitOutcome::NoChange { .. } => {}
            CommitOutcome::Committed { version, .. } => self.head = version,
            CommitOutcome::Reconciled { current_head, .. } => self.head = current_head,
        }
        let done = apply_sealed_transitions(&mut self.fleet, &sealed, &mut self.watermarks);
        let (applied, failed) = match done {
            Ok(done) => (done.applied, None),
            // What was applied before the failure still triggers.
            Err((partial, cause)) => (
                partial.applied.clone(),
                Some(CycleError::Apply { partial, cause }),
            ),
        };
        let mut failed = failed.map(StepError::Cycle);
        // Every applied move triggers, also after one of them was refused.
        for mv in &applied {
            if let Some(mind) = self.minds.get_mut(&mv.mailbox) {
                let (cycle, thinking) = &mut **mind;
                if let Err(e) = cycle.on_applied(mv, thinking, &mut self.writer) {
                    failed.get_or_insert(StepError::Thought(mv.mailbox, e));
                }
            }
        }
        failed.map_or(Ok(applied), Err)
    }

    /// Stage every mailbox and collect the casts of one cycle. `None`: there
    /// are none.
    fn collect(&mut self) -> Result<Option<(CycleFrame, Vec<SweepSlot>)>, StepError> {
        let mut staged = false;
        for (id, mind) in &mut self.minds {
            let (cycle, thinking) = &mut **mind;
            cycle
                .stage(thinking, &mut self.writer)
                .map_err(|e| StepError::Thought(*id, e))?;
            staged |= !cycle.rows.is_empty();
        }
        if !staged {
            return Ok(None);
        }
        self.cycle = CycleId(self.cycle.0 + 1);
        let minds = &mut self.minds;
        // A mailbox casts one move per cycle, so none is held.
        let mut casts = collect_casts(&mut self.writer, self.cycle, self.position_base, |id| {
            minds.get_mut(&id).map_or(0, |m| m.0.next_row())
        })
        .slots;
        self.renew_writer();
        // One seal keeps one image per row. The mailbox that lost its casts
        // here stages them again in the next step.
        let mut lands: HashMap<u64, MailboxId> = HashMap::new();
        let mut yields: HashSet<MailboxId> = HashSet::new();
        for s in casts.iter().filter(|s| !s.payload.is_empty()) {
            if *lands.entry(s.row).or_insert(s.owner) != s.owner {
                yields.insert(s.owner);
            }
        }
        casts.retain(|s| !yields.contains(&s.owner));
        Ok(Some((CycleFrame::new(self.cycle, self.over), casts)))
    }

    /// Release the writer's cast records. A new writer counts from zero again,
    /// so the base moves above every position it used.
    fn renew_writer(&mut self) {
        self.position_base = self.next_position();
        self.writer = BatchWriter::new();
    }

    /// W0 moved to `head`: every mailbox's thoughts replay over it, and what
    /// was staged from the old W0 is dropped and staged again by the next step.
    /// An attempt with an unknown outcome is kept and settled first.
    ///
    /// # Errors
    /// See [`StepError::Thought`].
    pub fn onto<'b>(
        mut self,
        w0: &'b AlphaAllocation<'b>,
        head: DatasetVersion,
    ) -> Result<Board<'b, S, F, T>, StepError>
    where
        'a: 'b,
    {
        self.renew_writer();
        let mut minds = BTreeMap::new();
        for (id, mind) in self.minds {
            let (cycle, mut thinking) = *mind;
            let cycle = cycle
                .onto(w0, &mut thinking)
                .map_err(|e| StepError::Thought(id, e))?;
            minds.insert(id, Box::new((cycle, thinking)));
        }
        Ok(Board {
            sink: self.sink,
            fleet: self.fleet,
            writer: self.writer,
            minds,
            over: head,
            head,
            cycle: self.cycle,
            position_base: self.position_base,
            unsettled: self.unsettled,
            watermarks: self.watermarks,
        })
    }
}
