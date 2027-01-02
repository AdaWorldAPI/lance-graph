//! The kanban loop end to end: `BatchWriter` → `run_cycle` →
//! `try_advance_phase` → the phase triggers the thoughts → the winner lands.
//! The alternatives are methods the lab's store issued; what each one predicts
//! and what then happens is this file's. In [`pearl_decides`] the evaluation is
//! the production one: `pearl::{reason, revise, hydrate}`.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::ops::ControlFlow;
use std::rc::Rc;

use causal_edge::edge::{CausalEdge64, InferenceType};
use causal_edge::pearl::CausalMask;
use causal_edge::plasticity::PlasticityState;
use foundry_parity_lab::bind::{World, CLASS};
use foundry_parity_lab::method::{method_id, QS};
use lance_graph_contract::alpha::AlphaAllocation;
use lance_graph_contract::canonical_node::{EdgeBlock, NodeGuid, NodeRow, TailVariant};
use lance_graph_contract::collapse_gate::MailboxId;
use lance_graph_contract::kanban::{ExecTarget, KanbanColumn as K, KanbanMove};
use lance_graph_contract::revision::{CounterfactualVerdict, EvidentialEffect, RevisionVerdict};
use lance_graph_contract::scheduler::DatasetVersion;
use lance_graph_contract::soa_view::{MailboxSoaOwner, MailboxSoaView};
use lance_graph_dt64::rubicon::{register_rubicon, RubiconView};
use lance_graph_dt64::MethodRef;
use lance_graph_flow::cycle::{
    keep_open, lowest_lane, Board, Landing, ParkedBoard, Replay, Rows, RunConfig, RunError,
    StepError, Thinking, ThoughtCycle, TieRule, W0Source,
};
use lance_graph_flow::overlay::Thought;
use lance_graph_flow::resident::{ResidentW0, W0Log};
use lance_graph_planner::batch_writer::BatchWriter;
use lance_graph_planner::persist_sink::{
    CommitError, CommitOutcome, CycleId, DetachedCycleBatch, FrameMeta, LandedSlot, SweepSlot,
    WalSink, WriteFailed,
};
use lance_graph_supervisor::cycle_driver::{
    collect_casts, restage_held, CycleError, HeldIntent, SealRecovery,
};
use lance_graph_thought_git::slots::Slot;
use lance_graph_thought_git::spaces::reads::{Checkout, Head};
use lance_graph_thought_git::spaces::row_bytes;

const BOX: MailboxId = 7;
/// The row and the byte the alternatives disagree about.
const ROW: usize = 2;
const BYTE: usize = 200;

struct Owner(MailboxId, K);

impl MailboxSoaView for Owner {
    fn mailbox_id(&self) -> MailboxId {
        self.0
    }
    fn n_rows(&self) -> usize {
        0
    }
    fn w_slot(&self) -> u8 {
        0
    }
    fn current_cycle(&self) -> u32 {
        0
    }
    fn phase(&self) -> K {
        self.1
    }
    fn energy(&self) -> &[f32] {
        &[]
    }
    fn edges_raw(&self) -> &[u64] {
        &[]
    }
    fn meta_raw(&self) -> &[u32] {
        &[]
    }
    fn entity_type(&self) -> &[u16] {
        &[]
    }
}

impl MailboxSoaOwner for Owner {
    fn advance_phase(&mut self, to: K) -> KanbanMove {
        let from = std::mem::replace(&mut self.1, to);
        KanbanMove {
            mailbox: self.0,
            from,
            to,
            witness_chain_position: 0,
            exec: ExecTarget::Native,
        }
    }
}

/// What the next commit answers instead of its outcome.
#[derive(Clone, Copy, PartialEq)]
enum Lost {
    /// Published, but the acknowledgement is lost.
    Reply,
    /// Never published, and the lookup failed too.
    Write,
}

/// Looks the batch up first, then fences on the base, like the contract asks.
/// Keeps every committed image.
#[derive(Default)]
struct Wal {
    head: u64,
    images: Vec<BTreeMap<u64, Vec<u8>>>,
    sealed: Vec<(CycleId, u64)>,
    /// The stream position of every landing, in the order they were sealed.
    positions: Vec<u64>,
    lost: Option<Lost>,
    /// Refuse every landing and name the current head, whatever its base is.
    stuck: bool,
}

impl Wal {
    fn commit(&mut self, batch: DetachedCycleBatch) -> Result<CommitOutcome, CommitError> {
        let id = (batch.frame.cycle, batch.batch_hash);
        if self.sealed.contains(&id) {
            return Ok(CommitOutcome::Reconciled {
                current_head: DatasetVersion(self.head),
                cycle: id.0,
                batch_hash: id.1,
            });
        }
        let lost = self.lost.take();
        let ambiguous = CommitError::Ambiguous {
            cycle: id.0,
            batch_hash: id.1,
            cause: "no answer".into(),
        };
        if lost == Some(Lost::Write) {
            return Err(ambiguous);
        }
        if self.stuck || batch.frame.base_version != DatasetVersion(self.head) {
            return Err(CommitError::Fenced {
                current_head: DatasetVersion(self.head),
            });
        }
        self.head += 1;
        self.images
            .push(batch.image().map(|(r, p)| (r, p.to_vec())).collect());
        let landed = batch.landings.iter().map(|s| s.stream_position);
        self.positions.extend(landed);
        self.sealed.push(id);
        if lost == Some(Lost::Reply) {
            return Err(ambiguous);
        }
        Ok(CommitOutcome::Committed {
            version: DatasetVersion(self.head),
            cycle: batch.frame.cycle,
            batch_hash: batch.batch_hash,
        })
    }
}

impl WalSink for &mut Wal {
    async fn commit_cycle(
        &mut self,
        batch: DetachedCycleBatch,
    ) -> Result<CommitOutcome, CommitError> {
        self.commit(batch)
    }
    async fn scan_sealed(&self, _: Option<CycleId>) -> Result<Vec<LandedSlot>, WriteFailed> {
        Ok(Vec::new())
    }
    async fn timeline(&self) -> Result<Vec<FrameMeta>, WriteFailed> {
        Ok(Vec::new())
    }
}

/// Each method predicts one byte of one row; `seen` is what then happened.
struct Mind {
    /// The row and the byte it thinks about.
    at: (usize, usize),
    guess: Vec<(MethodRef, u8)>,
    seen: Option<u8>,
    effect: EvidentialEffect,
    /// Per method, its own confidence and effect instead of the common ones.
    judges: Vec<(u8, EvidentialEffect)>,
    runs: usize,
    /// How often it was asked to compare a prediction with what happened.
    asked: usize,
}

impl Thinking for Mind {
    fn think(&mut self, m: &MethodRef, w0: &[NodeRow]) -> Option<Rows> {
        self.runs += 1;
        let (_, byte) = self.guess.iter().find(|(g, _)| g == m)?;
        let (at, b) = self.at;
        let mut row = row_bytes(&w0[at]);
        row[b] = *byte;
        Some(vec![(w0[at].key, row)])
    }

    fn observe(
        &mut self,
        m: &MethodRef,
        predicted: &Checkout<'_, '_>,
    ) -> Option<(CausalEdge64, RevisionVerdict)> {
        self.asked += 1;
        let key = rows()[self.at.0].key;
        let said = predicted.read(key).ok()?[self.at.1];
        assert!(
            self.guess.contains(&(m.clone(), said)),
            "its own prediction"
        );
        if self.seen.is_some_and(|s| s != said) {
            return None;
        }
        let method = self.guess.iter().position(|(g, _)| g == m).unwrap();
        let &(confidence, effect) = self.judges.get(method).unwrap_or(&(200, self.effect));
        let belief = CausalEdge64::pack(
            0,
            0,
            0,
            200,
            confidence,
            CausalMask::None,
            Default::default(),
            InferenceType::Deduction,
            PlasticityState::ALL_FROZEN,
            0,
        );
        let verdict = RevisionVerdict {
            effect,
            counterfactual: CounterfactualVerdict::Necessary,
        };
        Some((belief, verdict))
    }
}

fn rows() -> Vec<NodeRow> {
    (0..8u32)
        .map(|i| NodeRow {
            key: NodeGuid::mint_for(TailVariant::V3, 0x0C0C_0000, 1, 2, 3, 4, 0x22, i + 1),
            edges: EdgeBlock::default(),
            value: [i as u8; 480],
        })
        .collect()
}

fn world() -> World {
    let mut w = World::new();
    register_rubicon(&mut w.store, &RubiconView::new()).unwrap();
    w
}

fn mind(w: &World, guesses: &[u8], seen: Option<u8>) -> Mind {
    Mind {
        at: (ROW, BYTE),
        guess: guesses
            .iter()
            .enumerate()
            .map(|(item, &g)| {
                (
                    w.store.method_ref(CLASS, method_id(item, QS[0])).unwrap(),
                    g,
                )
            })
            .collect(),
        seen,
        effect: EvidentialEffect::IncreaseEligible,
        judges: Vec::new(),
        runs: 0,
        asked: 0,
    }
}

type Loop<'a, 's, T = Mind> = Board<'a, 'a, &'s mut Wal, HashMap<MailboxId, Owner>, T>;

fn board<'a, 's>(
    w: &'a World,
    w0: &'a AlphaAllocation<'a>,
    wal: &'s mut Wal,
    minds: Vec<(MailboxId, Mind)>,
) -> Loop<'a, 's> {
    let fleet = minds
        .iter()
        .map(|&(id, _)| (id, Owner(id, K::Planning)))
        .collect();
    let mut b = Board::new(wal, fleet, DatasetVersion(0), CycleId(0), 0);
    for (id, m) in minds {
        let alternatives = m.guess.iter().map(|(r, _)| r.clone()).collect();
        b = b.with(
            ThoughtCycle::new(&w.store, w0, id, alternatives).unwrap(),
            m,
        );
    }
    b
}

fn step<T: Thinking>(b: &mut Loop<'_, '_, T>) -> Result<Vec<KanbanMove>, StepError> {
    tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(b.step())
}

/// The phases the one mailbox enters until it rests or is done.
fn walk<T: Thinking>(b: &mut Loop<'_, '_, T>, most: usize) -> Vec<K> {
    let mut out = Vec::new();
    while out.len() < most {
        match step(b).unwrap().as_slice() {
            [] => break,
            [mv] => out.push(mv.to),
            more => panic!("one mailbox, {} moves", more.len()),
        }
    }
    out
}

/// FAILS IF: entering `CognitiveWork` does not start every alternative, a
/// refuted one lands, more than the winner's row is written, the landing is
/// not one version, W0 changes before it, or a thought outlives the commit.
#[test]
fn the_phases_think_and_only_the_confirmed_prediction_lands() {
    let (w, base, mut wal) = (world(), rows(), Wal::default());
    let w0 = AlphaAllocation::over(&base);
    let mut b = board(
        &w,
        &w0,
        &mut wal,
        vec![(BOX, mind(&w, &[50, 60, 70], Some(60)))],
    );
    assert_eq!(b.mind(BOX).unwrap().thoughts().len(), 0, "nothing yet");
    assert_eq!(walk(&mut b, 1), [K::CognitiveWork]);
    assert_eq!(b.mind(BOX).unwrap().thoughts().len(), 3);
    assert_eq!(b.head(), DatasetVersion(0), "thinking writes nothing");
    assert_eq!(walk(&mut b, 9), [K::Evaluation, K::Commit]);
    assert_eq!(b.mind(BOX).unwrap().thoughts().len(), 0);
    assert_eq!(b.fleet()[&BOX].phase(), K::Commit);
    assert_eq!(b.head(), DatasetVersion(1));
    drop(b);
    let mut want = row_bytes(&base[ROW]);
    want[BYTE] = 60;
    assert_eq!(wal.images, [BTreeMap::from([(ROW as u64, want.to_vec())])]);
}

/// FAILS IF: a prediction nobody confirmed lands anyway.
#[test]
fn all_refuted_is_pruned_and_writes_nothing() {
    let (w, base, mut wal) = (world(), rows(), Wal::default());
    let w0 = AlphaAllocation::over(&base);
    let mut b = board(
        &w,
        &w0,
        &mut wal,
        vec![(BOX, mind(&w, &[50, 60], Some(99)))],
    );
    assert_eq!(walk(&mut b, 9), [K::CognitiveWork, K::Evaluation, K::Prune]);
    assert_eq!(b.mind(BOX).unwrap().thoughts().len(), 0);
    drop(b);
    assert!(wal.images.is_empty());
}

/// FAILS IF: a tie that is kept open is broken by lane order, or the thoughts
/// are lost or thought again while the mailbox waits.
#[test]
fn a_tie_kept_open_rests_until_something_is_seen() {
    let (w, base, mut wal) = (world(), rows(), Wal::default());
    let w0 = AlphaAllocation::over(&base);
    let mut b = board(&w, &w0, &mut wal, vec![(BOX, mind(&w, &[50, 60], None))]);
    assert!(b.set_tie_rule(BOX, keep_open));
    assert_eq!(walk(&mut b, 9), [K::CognitiveWork, K::Evaluation]);
    assert!(step(&mut b).unwrap().is_empty(), "still resting");
    assert_eq!(b.mind(BOX).unwrap().picked_by_rule(), None);
    assert_eq!(b.mind(BOX).unwrap().thoughts().len(), 2);
    b.thinking_mut(BOX).unwrap().seen = Some(50);
    assert_eq!(walk(&mut b, 9), [K::Commit]);
    assert_eq!(b.thinking_mut(BOX).unwrap().runs, 2, "thought once each");
    drop(b);
    assert_eq!(wal.images[0][&(ROW as u64)][BYTE], 50);
}

/// FAILS IF: two thoughts that say the same outvote a third.
#[test]
fn an_echo_is_not_a_second_vote() {
    let (w, base, mut wal) = (world(), rows(), Wal::default());
    let w0 = AlphaAllocation::over(&base);
    let mut b = board(
        &w,
        &w0,
        &mut wal,
        vec![(BOX, mind(&w, &[50, 50, 60], None))],
    );
    assert!(b.set_tie_rule(BOX, keep_open));
    assert_eq!(walk(&mut b, 9), [K::CognitiveWork, K::Evaluation]);
    drop(b);
    let mut b = board(&w, &w0, &mut wal, vec![(BOX, mind(&w, &[50, 50], None))]);
    assert_eq!(
        walk(&mut b, 9),
        [K::CognitiveWork, K::Evaluation, K::Commit],
        "agreeing thoughts alone are not a tie"
    );
}

/// The rule that must not be asked.
fn never(_: &[(Slot, CausalEdge64)]) -> Option<Slot> {
    panic!("there is no tie to break")
}

/// The opposite of the default.
fn highest_lane(tied: &[(Slot, CausalEdge64)]) -> Option<Slot> {
    tied.iter().map(|t| t.0).max_by_key(|s| s.index)
}

/// Names a slot no thought has.
fn nobody(_: &[(Slot, CausalEdge64)]) -> Option<Slot> {
    Some(Slot {
        index: 63,
        generation: 9,
    })
}

/// Lanes 1, 2, 3 say 70, 50, 60; nothing is seen, so all three tie.
///
/// FAILS IF: a tie rests although no rule was set, the default picks by the
/// value and not by the lane, a rule the caller sets is not the one that
/// decides, a rule can land a thought that was not offered, or the cycle does
/// not say that a rule picked.
#[test]
fn an_exact_tie_is_decided_by_the_callers_rule() {
    let (w, base) = (world(), rows());
    let w0 = AlphaAllocation::over(&base);
    /// The rule, and the lane and value that land.
    type Case = (Option<TieRule>, Option<(u8, u8)>);
    let cases: [Case; 5] = [
        (None, Some((1, 70))),
        (Some(lowest_lane), Some((1, 70))),
        (Some(highest_lane), Some((3, 60))),
        (Some(keep_open), None),
        (Some(nobody), None),
    ];
    for (case, (rule, lands)) in cases.into_iter().enumerate() {
        let mut wal = Wal::default();
        let m = mind(&w, &[70, 50, 60], None);
        let methods = m.guess.iter().map(|(r, _)| r.clone()).collect();
        let mut cycle = ThoughtCycle::new(&w.store, &w0, BOX, methods).unwrap();
        if let Some(rule) = rule {
            cycle = cycle.with_tie_rule(rule);
        }
        let fleet = HashMap::from([(BOX, Owner(BOX, K::Planning))]);
        let mut b = Board::new(&mut wal, fleet, DatasetVersion(0), CycleId(0), 0).with(cycle, m);
        assert_eq!(walk(&mut b, 9).contains(&K::Commit), lands.is_some());
        let picked = b.mind(BOX).unwrap().picked_by_rule();
        drop(b);
        let landed = wal.images.first().map(|i| i[&(ROW as u64)][BYTE]);
        assert_eq!(
            picked.zip(landed).map(|(s, v)| (s.index, v)),
            lands,
            "case {case}"
        );
        assert_eq!(
            (picked.is_some(), landed.is_some()),
            (lands.is_some(), lands.is_some())
        );
    }
}

/// FAILS IF: the rule is asked although one thought is ahead or all say the
/// same, or it is shown a thought that is behind.
#[test]
fn a_rule_sees_only_the_thoughts_that_tie() {
    use EvidentialEffect::IncreaseEligible as Yes;
    fn two(tied: &[(Slot, CausalEdge64)]) -> Option<Slot> {
        let lanes: Vec<u8> = tied.iter().map(|t| t.0.index).collect();
        assert_eq!(lanes, [2, 4], "lane 1 is behind, lane 3 a weaker echo of 2");
        highest_lane(tied)
    }
    let (w, base) = (world(), rows());
    let w0 = AlphaAllocation::over(&base);
    /// What the thoughts say, how sure they are, the rule, and what lands.
    type Case<'t> = (&'t [u8], &'t [u8], TieRule, u8);
    let cases: [Case<'_>; 3] = [
        (&[50, 60], &[100, 200], never, 60),
        (&[50, 50], &[200, 200], never, 50),
        (&[50, 60, 60, 70], &[100, 200, 100, 200], two, 70),
    ];
    for (guesses, confidence, rule, lands) in cases {
        let mut wal = Wal::default();
        let mut m = mind(&w, guesses, None);
        m.judges = confidence.iter().map(|&c| (c, Yes)).collect();
        let mut b = board(&w, &w0, &mut wal, vec![(BOX, m)]);
        assert!(b.set_tie_rule(BOX, rule));
        assert_eq!(walk(&mut b, 9).last(), Some(&K::Commit), "{guesses:?}");
        drop(b);
        assert_eq!(wal.images[0][&(ROW as u64)][BYTE], lands);
    }
}

/// FAILS IF: being picked by a rule is enough to land without a verdict that
/// allows it, or the pick is forgotten when W0 moves or outlives a prune.
#[test]
fn a_rule_cannot_land_what_the_verdict_holds_back() {
    let (w, base, newer) = (world(), rows(), rows());
    let (w0, w1) = (AlphaAllocation::over(&base), AlphaAllocation::over(&newer));
    for (seen, ends) in [(None, K::Commit), (Some(99), K::Prune)] {
        let mut wal = Wal::default();
        let mut m = mind(&w, &[50, 60], None);
        m.effect = EvidentialEffect::Suspend;
        let mut b = board(&w, &w0, &mut wal, vec![(BOX, m)]);
        assert_eq!(walk(&mut b, 9), [K::CognitiveWork, K::Evaluation]);
        let mut b = b.onto(&w1, DatasetVersion(0)).unwrap();
        let picked = |b: &Loop<'_, '_>| b.mind(BOX).unwrap().picked_by_rule().map(|s| s.index);
        assert_eq!(picked(&b), Some(1), "the rule did pick");
        let thinking = b.thinking_mut(BOX).unwrap();
        thinking.effect = EvidentialEffect::IncreaseEligible;
        thinking.seen = seen;
        assert_eq!(walk(&mut b, 9), [ends]);
        assert_eq!(picked(&b), (ends == K::Commit).then_some(1));
        drop(b);
        assert_eq!(wal.images.len(), usize::from(ends == K::Commit));
    }
}

/// FAILS IF: a mailbox that rests on a tie does not use the rule it is given
/// later, one mailbox's rule decides for another, the rule is lost when W0
/// moves, or a rule for an unknown mailbox seems to be set.
#[test]
fn a_rule_can_be_changed_while_the_board_runs() {
    let (w, base, mut wal) = (world(), rows(), Wal::default());
    let w0 = AlphaAllocation::over(&base);
    let minds = vec![
        (7, mind(&w, &[50, 60], None)),
        (8, at(mind(&w, &[50, 60], None), ROW + 1, BYTE)),
    ];
    let mut b = board(&w, &w0, &mut wal, minds);
    assert!(b.set_tie_rule(7, keep_open) && b.set_tie_rule(8, keep_open));
    assert!(!b.set_tie_rule(9, keep_open));
    for n in [2, 2, 0] {
        assert_eq!(step(&mut b).unwrap().len(), n);
    }
    assert!(b.set_tie_rule(7, highest_lane));
    let newer = rows();
    let w1 = AlphaAllocation::over(&newer);
    let mut b = b.onto(&w1, DatasetVersion(0)).unwrap();
    assert_eq!(step(&mut b).unwrap().len(), 1);
    assert!(step(&mut b).unwrap().is_empty(), "8 still rests");
    let phase = |id| b.fleet()[&id].phase();
    assert_eq!([phase(7), phase(8)], [K::Commit, K::Evaluation]);
    drop(b);
    assert_eq!(wal.images.len(), 1);
    assert_eq!(wal.images[0][&(ROW as u64)][BYTE], 60);
}

/// FAILS IF: of two thoughts that say the same, the weaker one's verdict
/// routes the phase, or lane order decides between equal beliefs that judge
/// differently.
#[test]
fn the_verdict_is_the_one_of_the_belief_that_won() {
    use EvidentialEffect::{IncreaseEligible as Yes, Suspend};
    let (w, base) = (world(), rows());
    let w0 = AlphaAllocation::over(&base);
    for (judges, lands) in [
        ([(100, Yes), (200, Suspend)], false),
        ([(200, Suspend), (100, Yes)], false),
        ([(100, Suspend), (200, Yes)], true),
        ([(200, Yes), (100, Suspend)], true),
        ([(200, Yes), (200, Suspend)], false),
        ([(200, Suspend), (200, Yes)], false),
        ([(200, Yes), (200, Yes)], true),
    ] {
        let mut wal = Wal::default();
        let mut m = mind(&w, &[50, 50], None);
        m.judges = judges.to_vec();
        let mut b = board(&w, &w0, &mut wal, vec![(BOX, m)]);
        let phases = walk(&mut b, 9);
        assert_eq!(phases.contains(&K::Commit), lands, "{judges:?}");
        drop(b);
        assert_eq!(wal.images.len(), usize::from(lands), "{judges:?}");
    }
}

/// FAILS IF: a verdict without new evidence commits, or the second
/// deliberation does not think again.
#[test]
fn no_increase_plans_again_and_thinks_again() {
    let (w, base, mut wal) = (world(), rows(), Wal::default());
    let w0 = AlphaAllocation::over(&base);
    let mut m = mind(&w, &[50, 60], Some(60));
    m.effect = EvidentialEffect::NoIncrease;
    let mut b = board(&w, &w0, &mut wal, vec![(BOX, m)]);
    assert_eq!(walk(&mut b, 2), [K::CognitiveWork, K::Evaluation]);
    assert_eq!(
        b.mind(BOX).unwrap().thoughts().len(),
        1,
        "refuted one freed"
    );
    assert_eq!(walk(&mut b, 3), [K::Plan, K::Planning, K::CognitiveWork]);
    assert_eq!(b.thinking_mut(BOX).unwrap().runs, 4);
    b.thinking_mut(BOX).unwrap().effect = EvidentialEffect::IncreaseEligible;
    assert_eq!(walk(&mut b, 9), [K::Evaluation, K::Commit]);
}

/// FAILS IF: a landing over a W0 that moved is written, the mailbox advances
/// without it, or the replay lands bytes of the old W0.
#[test]
fn a_fenced_landing_replays_over_the_new_w0() {
    let (w, base) = (world(), rows());
    let mut wal = Wal {
        head: 1,
        ..Wal::default()
    };
    let w0 = AlphaAllocation::over(&base);
    let mut b = board(
        &w,
        &w0,
        &mut wal,
        vec![(BOX, mind(&w, &[50, 60], Some(60)))],
    );
    assert_eq!(walk(&mut b, 2), [K::CognitiveWork, K::Evaluation]);
    match step(&mut b) {
        Err(StepError::Cycle(CycleError::Seal(f))) => {
            assert_eq!(f.recovery(), SealRecovery::Regenerate);
        }
        other => panic!("expected a fence, got {other:?}"),
    }
    assert_eq!(b.fleet()[&BOX].phase(), K::Evaluation);
    // Someone else's landing changed another byte of the same row.
    let mut newer = rows();
    newer[ROW].value[0] = 0xEE;
    let w0b = AlphaAllocation::over(&newer);
    let mut b = b.onto(&w0b, DatasetVersion(1)).unwrap();
    assert_eq!(walk(&mut b, 9), [K::Commit]);
    drop(b);
    let mut want = row_bytes(&newer[ROW]);
    want[BYTE] = 60;
    assert_eq!(wal.images, [BTreeMap::from([(ROW as u64, want.to_vec())])]);
}

/// FAILS IF: mailboxes do not share a seal, or one's outcome moves another.
#[test]
fn mailboxes_share_the_seal_and_keep_their_own_thoughts() {
    let (w, base, mut wal) = (world(), rows(), Wal::default());
    let w0 = AlphaAllocation::over(&base);
    let minds = vec![
        (7, mind(&w, &[50, 60], Some(60))),
        (8, mind(&w, &[50, 60], Some(99))),
        (9, mind(&w, &[50, 60], None)),
    ];
    let mut b = board(&w, &w0, &mut wal, minds);
    assert!(b.set_tie_rule(9, keep_open));
    assert_eq!(step(&mut b).unwrap().len(), 3);
    assert_eq!(step(&mut b).unwrap().len(), 3);
    assert_eq!(step(&mut b).unwrap().len(), 2, "mailbox 9 rests");
    assert!(step(&mut b).unwrap().is_empty());
    let phase = |id| b.fleet()[&id].phase();
    assert_eq!(
        [phase(7), phase(8), phase(9)],
        [K::Commit, K::Prune, K::Evaluation]
    );
    drop(b);
    assert_eq!(wal.images.len(), 1);
}

fn at(m: Mind, row: usize, byte: usize) -> Mind {
    Mind {
        at: (row, byte),
        ..m
    }
}

/// The board must stop at a fence, not land.
fn fenced(b: &mut Loop<'_, '_>) {
    match step(b) {
        Err(StepError::Cycle(CycleError::Seal(f))) => {
            assert_eq!(f.recovery(), SealRecovery::Regenerate);
        }
        other => panic!("expected a fence, got {other:?}"),
    }
}

/// FAILS IF: a thought worked out over the old W0 lands over a newer one and
/// restores the byte another mailbox landed in between, or a move that writes
/// nothing is held up by that landing.
#[test]
fn a_later_landing_replays_over_the_earlier_one() {
    let (w, base, mut wal) = (world(), rows(), Wal::default());
    let w0 = AlphaAllocation::over(&base);
    let minds = vec![
        (7, mind(&w, &[50, 60], Some(60))),
        (8, at(mind(&w, &[70, 80], None), ROW, BYTE + 1)),
        (9, mind(&w, &[50, 60], None)),
    ];
    let mut b = board(&w, &w0, &mut wal, minds);
    assert!(b.set_tie_rule(8, keep_open) && b.set_tie_rule(9, keep_open));
    for n in [3, 3, 1] {
        assert_eq!(step(&mut b).unwrap().len(), n);
    }
    assert_eq!(b.head(), DatasetVersion(1), "7 landed");
    b.thinking_mut(9).unwrap().seen = Some(99);
    assert_eq!(step(&mut b).unwrap()[0].to, K::Prune, "writes nothing");
    b.thinking_mut(8).unwrap().seen = Some(80);
    fenced(&mut b);
    let mut newer = rows();
    newer[ROW].value[BYTE - 32] = 60;
    let w1 = AlphaAllocation::over(&newer);
    let head = b.head();
    let mut b = b.onto(&w1, head).unwrap();
    assert_eq!(walk(&mut b, 9), [K::Commit]);
    assert_eq!(b.head(), DatasetVersion(2));
    drop(b);
    let row = &wal.images[1][&(ROW as u64)];
    assert_eq!((row[BYTE], row[BYTE + 1]), (60, 80));
    // Six casts came before the first landing, a prune and a fenced landing
    // before the second. Recovery skips a position that repeats.
    assert_eq!(wal.positions.len(), 2);
    assert!(wal.positions[0] >= 6, "{:?}", wal.positions);
    assert!(
        wal.positions[1] >= wal.positions[0] + 3,
        "{:?}",
        wal.positions
    );
}

/// FAILS IF: two mailboxes land the same row in one seal, so that one of them
/// is in `Commit` without its bytes; or landings of different rows do not
/// share a seal.
#[test]
fn two_landings_on_one_row_do_not_share_a_seal() {
    let (w, base, mut wal) = (world(), rows(), Wal::default());
    let w0 = AlphaAllocation::over(&base);
    let minds = vec![
        (7, mind(&w, &[50, 60], Some(60))),
        (8, at(mind(&w, &[70, 80], Some(80)), ROW, BYTE + 1)),
        (9, at(mind(&w, &[50, 60], Some(50)), ROW + 1, BYTE)),
    ];
    let mut b = board(&w, &w0, &mut wal, minds);
    for n in [3, 3, 2] {
        assert_eq!(step(&mut b).unwrap().len(), n);
    }
    let phase = |b: &Loop<'_, '_>, id| b.fleet()[&id].phase();
    assert_eq!(
        [7, 8, 9].map(|id| phase(&b, id)),
        [K::Commit, K::Evaluation, K::Commit]
    );
    fenced(&mut b);
    let mut newer = rows();
    newer[ROW].value[BYTE - 32] = 60;
    newer[ROW + 1].value[BYTE - 32] = 50;
    let w1 = AlphaAllocation::over(&newer);
    let mut b = b.onto(&w1, DatasetVersion(1)).unwrap();
    assert_eq!(walk(&mut b, 9), [K::Commit]);
    drop(b);
    assert_eq!(wal.images[0].len(), 2);
    let row = &wal.images[1][&(ROW as u64)];
    assert_eq!((row[BYTE], row[BYTE + 1]), (60, 80));
}

fn unknown(b: &mut Loop<'_, '_>) {
    match step(b) {
        Err(StepError::Cycle(CycleError::Seal(f))) => {
            assert_eq!(f.recovery(), SealRecovery::ResubmitFrozen);
        }
        other => panic!("expected an unknown outcome, got {other:?}"),
    }
}

/// FAILS IF: a landing whose acknowledgement was lost is sealed a second time
/// under a new cycle, or its mailbox never learns that it landed. The board
/// that moved to the new W0 in between keeps the attempt too.
#[test]
fn a_lost_acknowledgement_is_reconciled_not_repeated() {
    for moved in [false, true] {
        let (w, base) = (world(), rows());
        let mut wal = Wal {
            lost: Some(Lost::Reply),
            ..Wal::default()
        };
        let w0 = AlphaAllocation::over(&base);
        let mut b = board(
            &w,
            &w0,
            &mut wal,
            vec![(BOX, mind(&w, &[50, 60], Some(60)))],
        );
        assert_eq!(walk(&mut b, 2), [K::CognitiveWork, K::Evaluation]);
        unknown(&mut b);
        assert_eq!(b.fleet()[&BOX].phase(), K::Evaluation);
        let mut newer = rows();
        newer[ROW].value[BYTE - 32] = 60;
        let w1 = AlphaAllocation::over(&newer);
        if moved {
            b = b.onto(&w1, DatasetVersion(1)).unwrap();
        }
        assert_eq!(walk(&mut b, 9), [K::Commit]);
        assert_eq!(b.head(), DatasetVersion(1));
        assert_eq!(b.mind(BOX).unwrap().thoughts().len(), 0);
        drop(b);
        assert_eq!(wal.images.len(), 1);
    }
}

/// FAILS IF: an attempt that was never published is dropped instead of sealed.
#[test]
fn a_lost_write_is_sealed_by_the_next_step() {
    let (w, base) = (world(), rows());
    let mut wal = Wal {
        lost: Some(Lost::Write),
        ..Wal::default()
    };
    let w0 = AlphaAllocation::over(&base);
    let mut b = board(
        &w,
        &w0,
        &mut wal,
        vec![(BOX, mind(&w, &[50, 60], Some(60)))],
    );
    assert_eq!(walk(&mut b, 2), [K::CognitiveWork, K::Evaluation]);
    unknown(&mut b);
    assert_eq!(walk(&mut b, 9), [K::Commit]);
    drop(b);
    assert_eq!(wal.images.len(), 1);
    assert_eq!(wal.sealed[0].0, CycleId(3), "the same attempt");
}

/// FAILS IF: the records of sealed casts pile up in the writer, or a stream
/// position repeats once they are gone.
#[test]
fn sealed_casts_are_released_and_positions_keep_rising() {
    let (w, base, mut wal) = (world(), rows(), Wal::default());
    let w0 = AlphaAllocation::over(&base);
    let mut m = mind(&w, &[50, 60], Some(60));
    m.effect = EvidentialEffect::NoIncrease;
    let mut b = board(&w, &w0, &mut wal, vec![(BOX, m)]);
    let mut last = b.next_position();
    for _ in 0..12 {
        assert_eq!(step(&mut b).unwrap().len(), 1);
        assert!(b.staged() <= 1, "{} records", b.staged());
        assert!(b.next_position() > last);
        last = b.next_position();
    }
}

/// The dataset: the board seals into it, the test and the board read from it.
#[derive(Clone, Default)]
struct Store {
    wal: Rc<RefCell<Wal>>,
    /// The version of every load, in order.
    loads: Rc<RefCell<Vec<u64>>>,
    /// How many loads from now on fail.
    broken: Rc<RefCell<usize>>,
}

impl WalSink for Store {
    async fn commit_cycle(
        &mut self,
        batch: DetachedCycleBatch,
    ) -> Result<CommitOutcome, CommitError> {
        self.wal.borrow_mut().commit(batch)
    }
    async fn scan_sealed(&self, _: Option<CycleId>) -> Result<Vec<LandedSlot>, WriteFailed> {
        Ok(Vec::new())
    }
    async fn timeline(&self) -> Result<Vec<FrameMeta>, WriteFailed> {
        Ok(Vec::new())
    }
}

impl W0Source for Store {
    type Rows = Vec<NodeRow>;
    type Error = &'static str;

    async fn rows(&mut self, at: DatasetVersion) -> Result<Vec<NodeRow>, &'static str> {
        self.loads.borrow_mut().push(at.0);
        assert!(
            self.loads.borrow().len() < 20,
            "W0 is loaded again and again"
        );
        if *self.broken.borrow() > 0 {
            *self.broken.borrow_mut() -= 1;
            return Err("no answer");
        }
        let mut out = rows();
        for image in &self.wal.borrow().images[..at.0 as usize] {
            for (&row, bytes) in image {
                out[row as usize].value.copy_from_slice(&bytes[32..]);
            }
        }
        Ok(out)
    }
}

type Parked<'s> = ParkedBoard<'s, Store, HashMap<MailboxId, Owner>, Mind>;
type Running<'s, 'a> = Board<'s, 'a, Store, HashMap<MailboxId, Owner>, Mind>;
type Ended<'s> = RunError<'s, Store, HashMap<MailboxId, Owner>, Mind, &'static str>;

/// A board over `store` that has not started, let go of the W0 it was built on.
fn parked<'s>(w: &'s World, store: &Store, minds: Vec<(MailboxId, Mind)>) -> Parked<'s> {
    let base = rows();
    let w0 = AlphaAllocation::over(&base);
    let phases = minds.iter().map(|m| (m.0, Owner(m.0, K::Planning)));
    let fleet = phases.collect();
    let mut b = Board::new(store.clone(), fleet, DatasetVersion(0), CycleId(0), 0);
    for (id, m) in minds {
        let methods = m.guess.iter().map(|(r, _)| r.clone()).collect();
        let cycle = ThoughtCycle::new(&w.store, &w0, id, methods).unwrap();
        b = b.with(cycle.with_tie_rule(keep_open), m);
    }
    b.park()
}

/// Run until `each` breaks, or until nothing moves any more.
fn drive<'s>(
    b: Parked<'s>,
    store: &Store,
    replay: Replay,
    mut each: impl FnMut(&mut Running<'s, '_>, &Result<Vec<KanbanMove>, StepError>) -> ControlFlow<()>,
) -> Result<Parked<'s>, Ended<'s>> {
    let mut steps = 0;
    let mut source = store.clone();
    let run = b.run(&mut source, RunConfig { replay }, |b, done| {
        steps += 1;
        assert!(steps < 50, "the loop does not end: {done:?}");
        each(b, &done)
    });
    tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(run)
}

/// Break when every mailbox rests or is done.
fn until_rest(done: &Result<Vec<KanbanMove>, StepError>) -> ControlFlow<()> {
    match done {
        Ok(moves) if moves.is_empty() => ControlFlow::Break(()),
        _ => ControlFlow::Continue(()),
    }
}

/// 7 and 8 land different bytes of one row, so the second landing has to be
/// worked out over the first. Nobody but the board loads W0.
///
/// FAILS IF: replaying after a landing is not the default, a policy does not
/// decide what its name says, a replayed landing drops the byte that landed
/// before it, or W0 is loaded when no mailbox is left to use it.
#[test]
fn the_board_replays_by_itself_as_the_config_says() {
    assert_eq!(RunConfig::default().replay, Replay::AfterLanding);
    let w = world();
    for (replay, phases, loads, refused) in [
        (Replay::AfterLanding, [K::Commit, K::Commit], &[0, 1][..], 0),
        (Replay::WhenFenced, [K::Commit, K::Commit], &[0, 1], 0),
        (Replay::Never, [K::Commit, K::Evaluation], &[0], 1),
    ] {
        let store = Store::default();
        let minds = vec![
            (7, mind(&w, &[50, 60], Some(60))),
            (8, at(mind(&w, &[70, 80], Some(80)), ROW, BYTE + 1)),
        ];
        let mut errors = 0;
        let b = drive(parked(&w, &store, minds), &store, replay, |_, done| {
            if let Err(StepError::Cycle(CycleError::Seal(f))) = done {
                assert_eq!(f.recovery(), SealRecovery::Regenerate);
                errors += 1;
                return ControlFlow::Break(());
            }
            until_rest(done)
        })
        .unwrap();
        assert_eq!(errors, refused, "{replay:?}");
        assert_eq!(*store.loads.borrow(), loads, "{replay:?}");
        assert_eq!([7, 8].map(|id| b.fleet()[&id].phase()), phases);
        let wal = store.wal.borrow();
        assert_eq!(b.head(), DatasetVersion(wal.images.len() as u64));
        let last = &wal.images.last().unwrap()[&(ROW as u64)];
        let second = if refused == 0 { 80 } else { ROW as u8 };
        assert_eq!((last[BYTE], last[BYTE + 1]), (60, second), "{replay:?}");
    }
}

/// 8 rests while 7 lands a row that 8 does not touch.
///
/// FAILS IF: `AfterLanding` leaves a resting thought over the old W0, or
/// `WhenFenced` loads W0 although nothing was refused.
#[test]
fn only_after_landing_replays_what_was_not_refused() {
    let w = world();
    for (replay, loads, thought) in [
        (Replay::AfterLanding, &[0, 1][..], 4),
        (Replay::WhenFenced, &[0], 2),
        (Replay::Never, &[0], 2),
    ] {
        let store = Store::default();
        let minds = vec![
            (7, mind(&w, &[50, 60], Some(60))),
            (8, at(mind(&w, &[70, 80], None), ROW + 1, BYTE)),
        ];
        let mut b = drive(parked(&w, &store, minds), &store, replay, |_, d| {
            until_rest(d)
        })
        .unwrap();
        assert_eq!(*store.loads.borrow(), loads, "{replay:?}");
        assert_eq!(b.thinking_mut(8).unwrap().runs, thought, "{replay:?}");
        assert_eq!(b.fleet()[&8].phase(), K::Evaluation);
    }
}

/// While 7 rests, somebody else lands another byte of its row. Then 7 gets its
/// evidence.
///
/// FAILS IF: the refused landing reaches the caller, overwrites the other one,
/// or evidence handed over at rest is lost in the replay.
#[test]
fn a_foreign_landing_is_replayed_over_not_overwritten() {
    let w = world();
    for replay in [Replay::AfterLanding, Replay::WhenFenced] {
        let store = Store::default();
        let minds = vec![(7, mind(&w, &[50, 60], None))];
        let mut foreign = false;
        let b = drive(parked(&w, &store, minds), &store, replay, |b, done| {
            assert!(done.is_ok(), "{done:?}");
            if foreign || until_rest(done).is_continue() {
                return until_rest(done);
            }
            foreign = true;
            let mut row = row_bytes(&rows()[ROW]);
            row[BYTE + 1] = 0xEE;
            let mut wal = store.wal.borrow_mut();
            wal.images
                .push(BTreeMap::from([(ROW as u64, row.to_vec())]));
            wal.head += 1;
            b.thinking_mut(7).unwrap().seen = Some(60);
            ControlFlow::Continue(())
        })
        .unwrap();
        assert_eq!(b.fleet()[&7].phase(), K::Commit);
        assert_eq!(
            (b.head(), &*store.loads.borrow()),
            (DatasetVersion(2), &vec![0, 1])
        );
        let row = &store.wal.borrow().images[1][&(ROW as u64)];
        assert_eq!((row[BYTE], row[BYTE + 1]), (60, 0xEE), "{replay:?}");
    }
}

/// FAILS IF: a W0 that cannot be loaded costs the board, its thoughts or what
/// already landed, or the next run does not continue over the same version.
#[test]
fn a_board_survives_a_w0_that_cannot_be_loaded() {
    let w = world();
    let store = Store::default();
    let minds = vec![
        (7, mind(&w, &[50, 60], Some(60))),
        (8, at(mind(&w, &[70, 80], Some(80)), ROW, BYTE + 1)),
    ];
    let b = drive(
        parked(&w, &store, minds),
        &store,
        Replay::default(),
        |_, d| {
            if matches!(d, Ok(moves) if moves.iter().any(|m| m.to == K::Commit)) {
                *store.broken.borrow_mut() = 1;
            }
            until_rest(d)
        },
    );
    let Err(RunError::Source(b, cause)) = b else {
        panic!("the load failed");
    };
    assert_eq!((cause, b.head()), ("no answer", DatasetVersion(1)));
    let b = drive(*b, &store, Replay::default(), |_, d| until_rest(d)).unwrap();
    assert_eq!([7, 8].map(|id| b.fleet()[&id].phase()), [K::Commit; 2]);
    assert_eq!(*store.loads.borrow(), [0, 1, 1]);
    let wal = store.wal.borrow();
    let row = &wal.images[1][&(ROW as u64)];
    assert_eq!((row[BYTE], row[BYTE + 1]), (60, 80));
    let rising = wal.positions.windows(2).all(|p| p[0] < p[1]);
    assert!(rising, "{:?}", wal.positions);
}

/// FAILS IF: the board loads the W0 it already has, again and again, because a
/// sink refuses the landing without having moved.
#[test]
fn a_refusal_at_the_same_version_reaches_the_caller() {
    let w = world();
    let store = Store::default();
    store.wal.borrow_mut().stuck = true;
    let minds = vec![(7, mind(&w, &[50, 60], Some(60)))];
    let mut refused = 0;
    let b = drive(
        parked(&w, &store, minds),
        &store,
        Replay::default(),
        |_, d| {
            refused += usize::from(d.is_err());
            match refused {
                3 => ControlFlow::Break(()),
                _ => ControlFlow::Continue(()),
            }
        },
    )
    .unwrap();
    assert_eq!(b.fleet()[&7].phase(), K::Evaluation);
    assert_eq!(*store.loads.borrow(), [0]);
}

/// The store as a log. Its reads are counted as loads.
impl W0Log for Store {
    type Error = &'static str;

    async fn landed(
        &mut self,
        after: DatasetVersion,
        at: DatasetVersion,
        each: &mut dyn FnMut(u64, &[u8]),
    ) -> Result<(), &'static str> {
        self.loads.borrow_mut().push(at.0);
        for image in &self.wal.borrow().images[after.0 as usize..at.0 as usize] {
            for (&row, bytes) in image {
                each(row, bytes);
            }
        }
        Ok(())
    }
}

type Sealing<'s, S> = ParkedBoard<'s, S, HashMap<MailboxId, Owner>, Mind>;

/// Run a board over `sink` to its rest, with W0 from `source`.
fn settle<'s, S: WalSink, L: W0Log<Error: std::fmt::Debug>>(
    b: Sealing<'s, S>,
    source: &mut ResidentW0<L>,
    mut at_rest: impl FnMut(&mut Mind) -> ControlFlow<()>,
) -> (Sealing<'s, S>, Vec<[u8; 512]>) {
    let mut steps = 0;
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async {
            let run = b.run(source, RunConfig::default(), |b, done| {
                steps += 1;
                assert!(steps < 50, "the loop does not end: {done:?}");
                match until_rest(&done) {
                    ControlFlow::Break(()) => at_rest(b.thinking_mut(7).unwrap()),
                    go_on => go_on,
                }
            });
            let b = run.await.unwrap();
            let w0 = source.rows(b.head()).await.unwrap();
            (b, w0.iter().map(row_bytes).collect())
        })
}

/// 7, 8 and 9 land in this order: 7 and 8 on one row, 9 on another.
fn three(w: &World) -> Vec<(MailboxId, Mind)> {
    vec![
        (7, mind(w, &[50, 60], Some(60))),
        (8, at(mind(w, &[70, 80], Some(80)), ROW, BYTE + 1)),
        (9, at(mind(w, &[50, 60], Some(50)), ROW + 1, BYTE)),
    ]
}

fn three_landed() -> Vec<[u8; 512]> {
    let mut want: Vec<_> = rows().iter().map(row_bytes).collect();
    (want[ROW][BYTE], want[ROW][BYTE + 1]) = (60, 80);
    want[ROW + 1][BYTE] = 50;
    want
}

/// FAILS IF: the board does not hand over what it published, so that its own
/// landings are read back, or the W0 it replays over is not the one that landed.
#[test]
fn a_board_replays_its_own_landings_without_a_read() {
    let (w, store) = (world(), Store::default());
    let mut source = ResidentW0::new(rows(), DatasetVersion(0), store.clone());
    let b = parked(&w, &store, three(&w));
    let (b, w0) = settle(b, &mut source, |_| ControlFlow::Break(()));
    assert_eq!([7, 8, 9].map(|id| b.fleet()[&id].phase()), [K::Commit; 3]);
    assert_eq!(b.head(), DatasetVersion(2));
    assert_eq!(w0, three_landed());
    assert!(store.loads.borrow().is_empty());
}

/// FAILS IF: a landing of somebody else, or one whose acknowledgement was lost,
/// is missing from the W0 that the next thoughts are worked out over.
#[test]
fn a_board_reads_only_what_it_did_not_publish() {
    for lost in [false, true] {
        let (w, store) = (world(), Store::default());
        let mut source = ResidentW0::new(rows(), DatasetVersion(0), store.clone());
        let mut minds = three(&w);
        minds[0].1.seen = None;
        if lost {
            store.wal.borrow_mut().lost = Some(Lost::Reply);
        }
        let mut rested = false;
        let (b, w0) = settle(parked(&w, &store, minds), &mut source, |seven| {
            if std::mem::replace(&mut rested, true) {
                return ControlFlow::Break(());
            }
            let mut wal = store.wal.borrow_mut();
            if !lost {
                let mut row = row_bytes(&rows()[ROW + 2]);
                row[BYTE] = 0xEE;
                let image = BTreeMap::from([(ROW as u64 + 2, row.to_vec())]);
                wal.images.push(image);
                wal.head += 1;
            }
            seven.seen = Some(60);
            ControlFlow::Continue(())
        });
        assert_eq!(b.fleet()[&7].phase(), K::Commit, "lost: {lost}");
        let mut want = three_landed();
        if !lost {
            want[ROW + 2][BYTE] = 0xEE;
        }
        assert_eq!(w0, want, "lost: {lost}");
        assert_eq!(*store.loads.borrow(), [if lost { 1 } else { 2 }]);
    }
}

/// A store whose rows change places at the first landing. `KEEPS` is what it
/// says about that, and only `false` is true.
struct Turning<const KEEPS: bool>(Store);

impl<const KEEPS: bool> W0Source for Turning<KEEPS> {
    type Rows = Vec<NodeRow>;
    type Error = &'static str;
    const KEEPS_KEYS: bool = KEEPS;

    async fn rows(&mut self, at: DatasetVersion) -> Result<Vec<NodeRow>, &'static str> {
        let mut rows = self.0.rows(at).await?;
        if at.0 > 0 {
            rows.swap(0, 4);
        }
        Ok(rows)
    }
}

/// FAILS IF: the board keeps the address index of a source that does not
/// promise its keys, so that a thought is lost; or builds it anew for one that
/// does (the false promise here then does no harm).
#[test]
fn the_address_index_is_kept_only_for_a_source_that_keeps_its_keys() {
    fn end<const KEEPS: bool>() -> K {
        let (w, store) = (world(), Store::default());
        let minds = vec![
            (7, mind(&w, &[50, 60], Some(60))),
            (8, at(mind(&w, &[70, 80], None), ROW + 1, BYTE)),
        ];
        let b = parked(&w, &store, minds);
        let mut source = Turning::<KEEPS>(store);
        let run = b.run(&mut source, RunConfig::default(), |_, d| until_rest(&d));
        let rt = tokio::runtime::Builder::new_current_thread().build();
        let b = rt.unwrap().block_on(run).unwrap();
        b.fleet()[&8].phase()
    }
    assert_eq!(end::<false>(), K::Evaluation, "both thoughts still stand");
    assert_eq!(end::<true>(), K::Prune, "neither finds its row");
}

/// The same board over a real Lance store.
///
/// FAILS IF: it reads its own landings back from Lance, or a process that
/// starts anew from the unlanded W0 and the store does not get, byte for byte,
/// the W0 the first one held in memory.
#[cfg(feature = "lance")]
#[test]
fn a_restart_gets_from_lance_the_w0_the_board_held() {
    use lance_graph::graph::cycle_sink::{LanceCycleWriter, LandedImages};
    let w = world();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("w0.lance");
    let path = path.to_str().unwrap();
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let sink = rt.block_on(LanceCycleWriter::open(path)).unwrap();
    let base = rows();
    let w0 = AlphaAllocation::over(&base);
    let minds = three(&w);
    let phases = minds.iter().map(|m| (m.0, Owner(m.0, K::Planning)));
    let mut b = Board::new(sink, phases.collect(), DatasetVersion(0), CycleId(0), 0);
    for (id, m) in minds {
        let methods = m.guess.iter().map(|(r, _)| r.clone()).collect();
        b = b.with(ThoughtCycle::new(&w.store, &w0, id, methods).unwrap(), m);
    }
    let mut source = ResidentW0::new(rows(), DatasetVersion(0), LandedImages::new(path));
    let (b, held) = settle(b.park(), &mut source, |_| ControlFlow::Break(()));
    assert_eq!([7, 8, 9].map(|id| b.fleet()[&id].phase()), [K::Commit; 3]);
    assert_eq!(held, three_landed());
    assert_eq!(source.log().reads(), 0);

    let mut again = ResidentW0::new(rows(), DatasetVersion(0), LandedImages::new(path));
    let restored = rt.block_on(again.rows(b.head())).unwrap();
    let restored: Vec<_> = restored.iter().map(row_bytes).collect();
    assert_eq!((restored, again.log().reads()), (held, 1));
}

/// OPEN GAP, pinned as it is today: after `Commit`, evidence against the
/// landed row reaches nobody. The board neither asks its thinking again nor
/// opens a new cycle, also not after `onto` the W0 it landed. A new cycle over
/// that W0 does correct the row, so only the opening is missing.
///
/// FAILS IF: a finished mailbox starts to react to new evidence (then the gap
/// is closed: turn the first half into the test of that), or a new cycle can
/// no longer correct a landed row.
#[test]
fn open_gap_evidence_after_commit_reaches_nobody() {
    let (w, base, mut wal) = (world(), rows(), Wal::default());
    let w0 = AlphaAllocation::over(&base);
    let mut newer = rows();
    newer[ROW].value[BYTE - 32] = 60;
    let w1 = AlphaAllocation::over(&newer);
    let mut b = board(
        &w,
        &w0,
        &mut wal,
        vec![(BOX, mind(&w, &[50, 60], Some(60)))],
    );
    assert_eq!(
        walk(&mut b, 9),
        [K::CognitiveWork, K::Evaluation, K::Commit]
    );
    let asked = b.thinking_mut(BOX).unwrap().asked;
    assert_eq!(asked, 2, "each prediction was judged once");
    b.thinking_mut(BOX).unwrap().seen = Some(50);
    assert!(step(&mut b).unwrap().is_empty(), "over the old W0");
    let head = b.head();
    let mut b = b.onto(&w1, head).unwrap();
    assert!(step(&mut b).unwrap().is_empty(), "over the W0 it landed");
    assert_eq!(b.fleet()[&BOX].phase(), K::Commit);
    assert_eq!(b.thinking_mut(BOX).unwrap().asked, asked, "never asked");
    let after = b.next_position();
    drop(b);
    assert_eq!(wal.images.len(), 1);

    // The same evidence, in a cycle that the caller opened.
    let m = mind(&w, &[50, 60], Some(50));
    let methods = m.guess.iter().map(|(r, _)| r.clone()).collect();
    let last = wal.sealed.last().unwrap().0;
    let fleet = HashMap::from([(BOX, Owner(BOX, K::Planning))]);
    let mut b = Board::new(&mut wal, fleet, head, last, after)
        .with(ThoughtCycle::new(&w.store, &w1, BOX, methods).unwrap(), m);
    assert_eq!(
        walk(&mut b, 9),
        [K::CognitiveWork, K::Evaluation, K::Commit]
    );
    drop(b);
    assert_eq!(wal.images[1][&(ROW as u64)][BYTE], 50);
}

/// OPEN GAP, pinned as it is today: `NoIncrease` plans again, and nothing in
/// the board notices that the evidence is the same one as in the round before.
/// `Suspend` for the same evidence rests at once and still lands later, so a
/// thinking that knows it has no new source can already stop the loop itself.
///
/// FAILS IF: the board starts to stop such rounds (then the gap is closed:
/// turn the first half into the test of that), or `Suspend` no longer rests.
#[test]
fn open_gap_the_same_evidence_plans_again_every_round() {
    const ROUNDS: usize = 100;
    let (w, base, mut wal) = (world(), rows(), Wal::default());
    let w0 = AlphaAllocation::over(&base);
    let judged = |effect| {
        let mut m = mind(&w, &[50, 60], Some(60));
        m.effect = effect;
        m
    };
    let again = judged(EvidentialEffect::NoIncrease);
    let mut b = board(&w, &w0, &mut wal, vec![(BOX, again)]);
    for round in 1..=ROUNDS {
        assert_eq!(
            walk(&mut b, 4),
            [K::CognitiveWork, K::Evaluation, K::Plan, K::Planning],
            "round {round}"
        );
        assert_eq!(b.thinking_mut(BOX).unwrap().asked, 2 * round);
    }
    drop(b);
    assert!(wal.images.is_empty(), "and it never writes");

    let rest = judged(EvidentialEffect::Suspend);
    let mut b = board(&w, &w0, &mut wal, vec![(BOX, rest)]);
    assert_eq!(walk(&mut b, 9), [K::CognitiveWork, K::Evaluation]);
    assert!(step(&mut b).unwrap().is_empty(), "rests");
    b.thinking_mut(BOX).unwrap().effect = EvidentialEffect::IncreaseEligible;
    assert_eq!(walk(&mut b, 9), [K::Commit]);
}

/// Predicts one byte of each of two rows.
struct TwoRows([usize; 2]);

impl Thinking for TwoRows {
    fn think(&mut self, _: &MethodRef, w0: &[NodeRow]) -> Option<Rows> {
        let change = |&r: &usize| {
            let mut row = row_bytes(&w0[r]);
            row[BYTE] = 90;
            (w0[r].key, row)
        };
        Some(self.0.iter().map(change).collect())
    }

    fn observe(
        &mut self,
        _: &MethodRef,
        _: &Checkout<'_, '_>,
    ) -> Option<(CausalEdge64, RevisionVerdict)> {
        let verdict = RevisionVerdict {
            effect: EvidentialEffect::IncreaseEligible,
            counterfactual: CounterfactualVerdict::Necessary,
        };
        let sure = CausalEdge64::pack(
            0,
            0,
            0,
            200,
            200,
            CausalMask::None,
            Default::default(),
            InferenceType::Deduction,
            PlasticityState::ALL_FROZEN,
            0,
        );
        Some((sure, verdict))
    }
}

fn collected(
    c: &mut ThoughtCycle<'_, '_>,
    writer: &mut BatchWriter<Vec<u8>>,
    cycle: u64,
) -> Vec<(MailboxId, u64, bool)> {
    let slots = collect_casts(writer, CycleId(cycle), 0, |_| c.next_row()).slots;
    let read = |s: &SweepSlot| (s.owner, s.row, s.payload.is_empty());
    slots.iter().map(read).collect()
}

fn applied(from: K, to: K) -> KanbanMove {
    KanbanMove {
        mailbox: BOX,
        from,
        to,
        witness_chain_position: 0,
        exec: ExecTarget::Native,
    }
}

/// Which addresses a landing carries: `owner` is the mailbox that thought and
/// `row` is the W0 row it concluded about. They count different things. Mailbox
/// 7 lands rows 2 and 5 here, and in
/// [`two_landings_on_one_row_do_not_share_a_seal`] mailboxes 7 and 8 land the
/// same row. So neither follows from the other, and `row_of(owner)` cannot name
/// a landing of this board.
///
/// FAILS IF: a landing names another mailbox than the one that thought, or its
/// row is not the row of W0 the thought changed.
#[test]
fn a_mailbox_lands_the_rows_it_thought_about_not_a_row_of_its_own() {
    let (w, base) = (world(), rows());
    let w0 = AlphaAllocation::over(&base);
    let method = w.store.method_ref(CLASS, method_id(0, QS[0])).unwrap();
    let mut mind = TwoRows([2, 5]);
    let mut c = ThoughtCycle::new(&w.store, &w0, BOX, vec![method]).unwrap();
    let mut writer = BatchWriter::new();
    let think = applied(K::Planning, K::CognitiveWork);
    c.on_applied(&think, &mut mind, &mut writer).unwrap();
    // A move without a row: no payload, and that is what says so. Its row 0 is
    // no address.
    assert_eq!(collected(&mut c, &mut writer, 1), [(BOX, 0, true)]);
    let judge = applied(K::CognitiveWork, K::Evaluation);
    c.on_applied(&judge, &mut mind, &mut writer).unwrap();
    assert_eq!(
        collected(&mut c, &mut writer, 2),
        [(BOX, 2, false), (BOX, 5, false)]
    );
}

/// A driver of its own may stage casts that a [`ThoughtCycle`] did not make
/// (`restage_held`, say). Each landing still goes to the row it concludes
/// about: it names that row when it is cast, and [`ThoughtCycle::next_row`],
/// which only counts, does not get to say. Before, one foreign cast sent the
/// landing of row 2 to row 0, and the resident W0 could not move on.
///
/// FAILS IF: a landing takes the row of the cast beside it. Row 0 is a row like
/// any other, so a landing there is no landing without a row.
#[test]
fn a_foreign_cast_sends_no_landing_to_another_row() {
    let (w, base) = (world(), rows());
    let w0 = AlphaAllocation::over(&base);
    let method = w.store.method_ref(CLASS, method_id(0, QS[0])).unwrap();
    let judge = applied(K::CognitiveWork, K::Evaluation);
    for foreign in 0..4 {
        for about in [[2, 5], [0, 5]] {
            let mut mind = TwoRows(about);
            let mut c = ThoughtCycle::new(&w.store, &w0, BOX, vec![method.clone()]).unwrap();
            let mut writer = BatchWriter::new();
            let think = applied(K::Planning, K::CognitiveWork);
            c.on_applied(&think, &mut mind, &mut writer).unwrap();
            collected(&mut c, &mut writer, 1);
            let held = (0..foreign).map(|_| HeldIntent {
                owner: BOX,
                mv: judge,
            });
            restage_held(&mut writer, held.collect());
            c.on_applied(&judge, &mut mind, &mut writer).unwrap();
            restage_held(
                &mut writer,
                vec![HeldIntent {
                    owner: BOX + 1,
                    mv: judge,
                }],
            );
            let slots = collect_casts(&mut writer, CycleId(2), 0, |_| c.next_row()).slots;
            assert_eq!(slots.len(), foreign + 3);
            let landed: Vec<&SweepSlot> = slots.iter().filter(|s| !s.payload.is_empty()).collect();
            let at: Vec<u64> = landed.iter().map(|s| s.row).collect();
            assert_eq!(at, about.map(|r| r as u64), "{foreign} foreign casts");
            // The resident W0 takes the landing: each image has its row's key.
            let landing = Landing {
                version: DatasetVersion(1),
                rows: landed.iter().map(|s| (s.row, s.payload.clone())).collect(),
            };
            let mut resident = ResidentW0::new(rows(), DatasetVersion(0), Store::default());
            W0Source::landed(&mut resident, landing);
            let read = tokio::runtime::Builder::new_current_thread()
                .build()
                .unwrap()
                .block_on(resident.rows(DatasetVersion(1)));
            assert!(read.is_ok(), "{foreign} foreign casts about {about:?}");
        }
    }
}

/// The evaluation is `lance_graph_planner::pearl`, not a stub: `PO` earns the
/// certification that ranks the thoughts, `hydrate` moves the topology, and a
/// counterfactual cut supplies the verdict that may land one.
mod pearl_decides {
    use super::*;
    use causal_edge::tables::NarsTables;
    use lance_graph_contract::band_reading::EdgeProvenance;
    use lance_graph_contract::causal_audit::SupportBasis;
    use lance_graph_contract::certification::{CertificationModel, ModelBuilder};
    use lance_graph_contract::class_view::ClassId;
    use lance_graph_contract::epistemic_state5::{
        Certification3, Epi5Declarations, Epi5Gen, Epi5Reading, EpistemicState5, Topology2,
    };
    use lance_graph_contract::rail_geometry::RailAxis;
    use lance_graph_planner::chain_counterfactual::{CutContext, DEFAULT_FREQUENCY_BAR};
    use lance_graph_planner::chain_replay::{ChainStep, ComposeTables};
    use lance_graph_planner::pearl::{
        hydrate, reason, revise, Chain, Edit, Evidence, Hydration, Reading,
    };

    const LENS: ClassId = 0x0902;
    const RAIL: RailAxis = RailAxis::Taxonomy;
    const PREDICATE: u8 = 0x91;
    const A: u8 = 10;
    const B: u8 = 20;
    const Y: u8 = 30;

    fn edge(s: u8, o: u8, freq: u8, conf: u8) -> CausalEdge64 {
        CausalEdge64::pack(
            s,
            PREDICATE,
            o,
            freq,
            conf,
            CausalMask::SPO,
            Default::default(),
            InferenceType::Deduction,
            PlasticityState::ALL_FROZEN,
            0,
        )
    }

    struct Ladder {
        guess: Vec<(MethodRef, u8)>,
        /// The prediction whose cause was tried in randomized arms.
        tried: Option<u8>,
        /// The prediction whose path A -> B -> Y is in the sealed chain.
        chained: Option<u8>,
        /// The step the counterfactual removes.
        cut: usize,
        model: CertificationModel,
        declarations: Epi5Declarations,
        steps: Vec<ChainStep>,
        tables: NarsTables,
        compose: Box<[u8; 256 * 256]>,
        beliefs: HashMap<u8, EpistemicState5>,
    }

    impl Ladder {
        fn new(w: &World, tried: Option<u8>, chained: Option<u8>, cut: usize) -> Self {
            let mut m = ModelBuilder::new();
            m.arm(true, 6, 5);
            m.arm(false, 6, 1);
            m.sources(SupportBasis::InterventionBacked, &[10, 11]);
            let mut declarations = Epi5Declarations::new();
            let generation = Epi5Gen::V1;
            declarations.declare(LENS, RAIL, Epi5Reading { generation });
            Ladder {
                guess: mind(w, &[50, 60], None).guess,
                tried,
                chained,
                cut,
                model: m.build(),
                declarations,
                // Weak first step, strong second: only the second carries Y.
                steps: vec![
                    (PREDICATE, edge(A, B, 40, 220)),
                    (PREDICATE, edge(B, Y, 250, 220)),
                ],
                tables: NarsTables::build(1),
                compose: Box::new([0; 256 * 256]),
                beliefs: HashMap::new(),
            }
        }
    }

    impl Thinking for Ladder {
        fn think(&mut self, m: &MethodRef, w0: &[NodeRow]) -> Option<Rows> {
            let (_, byte) = self.guess.iter().find(|(g, _)| g == m)?;
            let mut row = row_bytes(&w0[ROW]);
            row[BYTE] = *byte;
            Some(vec![(w0[ROW].key, row)])
        }

        fn observe(
            &mut self,
            _: &MethodRef,
            predicted: &Checkout<'_, '_>,
        ) -> Option<(CausalEdge64, RevisionVerdict)> {
            let said = predicted.read(rows()[ROW].key).ok()?[BYTE];
            let reading = Reading {
                declarations: &self.declarations,
                class: LENS,
                rail: RAIL,
                provenance: EdgeProvenance::V2Stamped,
            };
            let evidence = Evidence {
                model: &self.model,
                chain: Some(Chain {
                    steps: &self.steps,
                    seed: edge(A, Y, 200, 200),
                    cx: CutContext {
                        tables: &self.tables,
                        compose: ComposeTables {
                            s: &self.compose,
                            p: &self.compose,
                            o: &self.compose,
                        },
                        owner: BOX,
                        base_seq: 100,
                        bar: DEFAULT_FREQUENCY_BAR,
                    },
                }),
            };
            let mut belief = edge(A, Y, 200, 200).with_epistemic_raw5(
                EpistemicState5::new(
                    Epi5Gen::V1,
                    Topology2::IndirectUnknown,
                    Certification3::Open,
                )
                .raw(),
            );
            if self.tried == Some(said) {
                belief.set_causal_mask(CausalMask::PO);
                belief = revise(&reason(belief, &evidence, Edit::None), reading).ok()?;
                belief.set_causal_mask(CausalMask::SPO);
            }
            if self.chained == Some(said) {
                let (next, found) = hydrate(belief, (A, B, Y), &self.steps, reading).ok()?;
                assert_eq!(found, Hydration::Hydrated);
                belief = next;
            }
            let state = EpistemicState5::decode(Epi5Gen::V1, belief.epistemic_raw5()).ok()?;
            self.beliefs.insert(said, state);
            let cut = reason(belief, &evidence, Edit::CutStep(self.cut));
            Some((
                belief,
                cut.revision_verdict(EvidentialEffect::IncreaseEligible),
            ))
        }
    }

    fn run(tried: Option<u8>, chained: Option<u8>, cut: usize) -> (Vec<K>, Wal, Ladder) {
        let (w, base, mut wal) = (world(), rows(), Wal::default());
        let w0 = AlphaAllocation::over(&base);
        let ladder = Ladder::new(&w, tried, chained, cut);
        let methods = ladder.guess.iter().map(|(r, _)| r.clone()).collect();
        let fleet = HashMap::from([(BOX, Owner(BOX, K::Planning))]);
        let mut b = Board::new(&mut wal, fleet, DatasetVersion(0), CycleId(0), 0).with(
            ThoughtCycle::new(&w.store, &w0, BOX, methods)
                .unwrap()
                .with_tie_rule(keep_open),
            ladder,
        );
        let phases = walk(&mut b, 3);
        let empty = Ladder::new(&w, None, None, 0);
        let ladder = std::mem::replace(b.thinking_mut(BOX).unwrap(), empty);
        drop(b);
        (phases, wal, ladder)
    }

    /// FAILS IF: the earned certification does not break the tie, or a
    /// load-bearing cut does not reach `Commit`.
    #[test]
    fn an_earned_cause_with_a_load_bearing_step_lands() {
        let (phases, wal, l) = run(Some(60), Some(60), 1);
        assert_eq!(l.beliefs[&60].certification(), Certification3::Causes);
        assert_eq!(l.beliefs[&60].topology(), Topology2::IndirectKnown);
        assert_eq!(l.beliefs[&50].certification(), Certification3::Open);
        assert_eq!(phases, [K::CognitiveWork, K::Evaluation, K::Commit]);
        assert_eq!(wal.images[0][&(ROW as u64)][BYTE], 60);
    }

    /// FAILS IF: being ahead is enough to land without a completed docket.
    #[test]
    fn a_cut_that_bears_no_load_plans_again() {
        let (phases, wal, l) = run(Some(60), Some(60), 0);
        assert_eq!(l.beliefs[&60].certification(), Certification3::Causes);
        assert_eq!(phases, [K::CognitiveWork, K::Evaluation, K::Plan]);
        assert!(wal.images.is_empty());
    }

    /// FAILS IF: hydration alone counts as evidence.
    #[test]
    fn hydration_alone_breaks_no_tie() {
        let (phases, wal, l) = run(None, Some(60), 1);
        assert_eq!(l.beliefs[&60].topology(), Topology2::IndirectKnown);
        assert_eq!(l.beliefs[&50].topology(), Topology2::IndirectUnknown);
        assert_eq!(phases, [K::CognitiveWork, K::Evaluation]);
        assert!(wal.images.is_empty());
    }
}

/// What a mailbox shows besides its phase: every live thought (slot and
/// method) with the row it predicts, and the one a rule picked. W0, the
/// methods and the evidence are the caller's and are the same in both halves
/// of each pair below.
fn shown(mind: &ThoughtCycle<'_, '_>) -> (Vec<(Thought, Vec<u8>)>, Option<Slot>) {
    let key = rows()[ROW].key;
    let thoughts = mind.thoughts().iter().map(|t| {
        let predicted = mind.tables().checkout(Head::Thought(t.slot)).unwrap();
        (t.clone(), predicted.read(key).unwrap().to_vec())
    });
    (thoughts.collect(), mind.picked_by_rule())
}

/// Can the phase be derived from W0, the methods, the evidence and the live
/// thoughts? Not whether a mailbox is done: one that was pruned shows the same
/// as one that never started. The first may never move again, the second has
/// to.
///
/// This compares what the two show, not their whole memory. The private
/// generation counters of the slot pool do differ, because pruning freed a
/// slot. That counter is history too: a mailbox rebuilt from the four inputs
/// above starts it at zero.
///
/// FAILS IF: a pruned mailbox shows a thought, a pick or another head (then
/// the phase may follow from that), or moves again.
#[test]
fn counterexample_a_pruned_mailbox_looks_like_one_that_never_started() {
    let (w, base) = (world(), rows());
    let w0 = AlphaAllocation::over(&base);
    let evidence = || vec![(BOX, mind(&w, &[50, 60], Some(99)))];
    let (mut one, mut two) = (Wal::default(), Wal::default());

    let mut pruned = board(&w, &w0, &mut one, evidence());
    assert_eq!(walk(&mut pruned, 9).last(), Some(&K::Prune));
    let mut fresh = board(&w, &w0, &mut two, evidence());

    assert_eq!(
        shown(pruned.mind(BOX).unwrap()),
        shown(fresh.mind(BOX).unwrap()),
        "same thoughts, same pick"
    );
    assert_eq!(pruned.head(), fresh.head());
    assert_eq!(walk(&mut pruned, 1), [], "done");
    assert_eq!(walk(&mut fresh, 1), [K::CognitiveWork], "has to start");
}

/// The other side: between `CognitiveWork` and `Evaluation` the phase adds
/// nothing that the outcome depends on. Both show the same live thoughts, and
/// what lands does not depend on which of the two the walk was read in.
///
/// FAILS IF: entering `Evaluation` changes the thoughts of a mailbox that
/// rests there or what they predict, or asking again gives another outcome.
#[test]
fn working_and_evaluating_show_the_same_thoughts() {
    let (w, base) = (world(), rows());
    let w0 = AlphaAllocation::over(&base);
    let mut wal = Wal::default();
    let mut b = board(&w, &w0, &mut wal, vec![(BOX, mind(&w, &[50, 60], None))]);
    assert!(b.set_tie_rule(BOX, keep_open));

    assert_eq!(walk(&mut b, 1), [K::CognitiveWork]);
    let working = shown(b.mind(BOX).unwrap());
    let said: Vec<u8> = working.0.iter().map(|(_, row)| row[BYTE]).collect();
    assert_eq!(said, [50, 60], "both predictions are compared");
    assert_eq!(walk(&mut b, 9), [K::Evaluation], "rests on the tie");
    assert_eq!(shown(b.mind(BOX).unwrap()), working);

    b.thinking_mut(BOX).unwrap().seen = Some(60);
    assert_eq!(walk(&mut b, 9), [K::Commit]);
    assert_eq!(b.head(), DatasetVersion(1));
}
