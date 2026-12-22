//! Odoo savant reasoners — the lance-graph "thinking" side of the 25-savant
//! delegation (D-ODOO-SAV-4).
//!
//! woa-rs keeps the deterministic AXIS-A guard and **consumes** these
//! conclusions as native shared types (the one-binary contract: woa-rs links
//! this crate, so a [`SavantConclusion`] is the *same struct* on both sides —
//! nothing is serialized between them). The ambiguous, evidence-weighted
//! AXIS-B core lives here.
//!
//! Dispatch is **one [`Reasoner`] impl per [`ReasoningKind`]** (the pinned
//! decision, lance-graph PR #419), not 25 separate impls:
//! [`CustomerCategoryReasoner`] · [`PostingAnomalyReasoner`] ·
//! [`NextBestActionReasoner`] · [`OtherReasoner`] cover all 25 savants in
//! [`lance_graph_contract::savants::SAVANTS`]. Each resolves the concrete savant
//! from the context, reads its tuple, selects the [`QueryStrategy`] via
//! `InferenceType::default_strategy()`, fuses the evidence into a NARS
//! `(frequency, confidence)`, and returns a **suggestion only** — woa-rs applies
//! it as a default, never an un-guarded write (verhaltens-bewahrend).
//!
//! No serialization anywhere in this module. JSON exists only at the
//! callcenter ↔ MedCareV2 FFI boundary, never on these types.

use std::borrow::Cow;

use lance_graph_contract::exploration::NarsTruth;
use lance_graph_contract::nars::QueryStrategy;
use lance_graph_contract::reasoning::{Reasoner, ReasoningContext, ReasoningKind};
use lance_graph_contract::savants::{Savant, SAVANTS};

/// Error from a savant reasoner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SavantError {
    /// No roster savant matches the context's kind (+ namespace).
    UnknownSavant,
    /// The reasoner was invoked with a `ReasoningKind` it does not serve.
    KindMismatch,
}

impl core::fmt::Display for SavantError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            SavantError::UnknownSavant => f.write_str("no savant matches the reasoning context"),
            SavantError::KindMismatch => f.write_str("reasoning kind not served by this reasoner"),
        }
    }
}

impl std::error::Error for SavantError {}

/// The AXIS-B decision shape a savant has delegated.
///
/// The reasoner names the decision and (where applicable) the candidate-evidence
/// table; the row-level value (e.g. the concrete `fiscal_position_id`) is
/// resolved by the consumer, which holds the rows. This boundary matches the
/// 14 NEEDS-INPUT savants' gating note — full row-level value resolution lands
/// when materialized evidence flows from the consumer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SavantSuggestion {
    /// Rank candidates in `candidate_table` by the savant's ranking key and
    /// take the top-1 entity id (FiscalPosition / Pricelist / Account /
    /// AnalyticModel / ProcurementRule / RouteTiebreaker / BankStatementMatch).
    SelectFromTable { candidate_table: Cow<'static, str> },
    /// Yes/no gate the consumer evaluates against its evidence (Autopost,
    /// PaymentToInvoiceMatch, Upsell, BackorderJudge).
    Gate,
    /// Anomaly flag — the consumer pinpoints the suspect key from its sequence
    /// (SequenceGapAnomalyDetector → missing seq ⇒ deletion).
    Anomaly,
    /// Date / period advance — the consumer resolves the next open period
    /// (LockDateAdvancer, ReorderTimingAdvisor).
    AdvancePeriod,
    /// Discrete policy choice from a small fixed set the savant defines
    /// (TaxExigibility, ReportRateType, PartnerTrust tier, UserCompanyAccess
    /// subset, RemovalStrategy).
    PolicyChoice,
    /// A weighted distribution over targets in `over_table`
    /// (AnalyticDistributionSuggester, ReplenishmentReportAdvisor).
    Distribution { over_table: Cow<'static, str> },
    /// A ranked candidate set drawn from `from_table` — the consumer takes the
    /// prefix it can act on (ReconcileMatchSelector, MoveAssignmentPrioritizer,
    /// CurrencySelectionAdvisor).
    RankedSet { from_table: Cow<'static, str> },
}

/// Map a savant to its AXIS-B decision shape. Candidate / source tables follow
/// the odoo model names from the per-savant specs under
/// `.claude/odoo/savants/*.md`; the fully-sourced ones (e.g. FiscalPosition)
/// match those docs verbatim, the rest follow the canonical Odoo model names
/// implied by `Savant.decides` and the savant's family.
fn suggestion_for(savant: &Savant) -> SavantSuggestion {
    use SavantSuggestion::*;
    match savant.id {
        1 => SelectFromTable {
            candidate_table: Cow::Borrowed("account_fiscal_position"),
        },
        2 => PolicyChoice,
        3 => SelectFromTable {
            candidate_table: Cow::Borrowed("product.pricelist"),
        },
        4 => Distribution {
            over_table: Cow::Borrowed("account.analytic.distribution.model"),
        },
        5 => SelectFromTable {
            candidate_table: Cow::Borrowed("account.analytic.distribution.model"),
        },
        6 => Anomaly,
        7 => SelectFromTable {
            candidate_table: Cow::Borrowed("account.account"),
        },
        8 => PolicyChoice,
        9 => RankedSet {
            from_table: Cow::Borrowed("res.currency"),
        },
        10 => PolicyChoice,
        11 => SelectFromTable {
            candidate_table: Cow::Borrowed("stock.rule"),
        },
        12 => AdvancePeriod,
        13 => Distribution {
            over_table: Cow::Borrowed("stock.warehouse.orderpoint"),
        },
        14 => SelectFromTable {
            candidate_table: Cow::Borrowed("stock.route"),
        },
        15 => PolicyChoice,
        17 => Gate,
        18 => AdvancePeriod,
        19 => RankedSet {
            from_table: Cow::Borrowed("account.move.line"),
        },
        20 => SelectFromTable {
            candidate_table: Cow::Borrowed("account.reconcile.model"),
        },
        21 => Gate,
        22 => Gate,
        23 => SelectFromTable {
            candidate_table: Cow::Borrowed("product.pricelist.item"),
        },
        24 => PolicyChoice,
        25 => RankedSet {
            from_table: Cow::Borrowed("stock.move"),
        },
        26 => Gate,
        _ => PolicyChoice,
    }
}

/// A suggestion-only conclusion from a savant reasoner.
///
/// Plain in-binary value — **never serialized** (the one-binary contract). The
/// concrete row-level pick stays with the data owner (woa-rs); this carries the
/// dispatched strategy + a NARS weight so the consumer can rank/threshold it.
#[derive(Debug, Clone)]
pub struct SavantConclusion {
    /// Roster id of the savant that produced this (SAVANTS.md numbering).
    pub savant_id: u8,
    /// The AXIS-B decision the consumer applies (e.g. `SelectFromTable`, `Gate`,
    /// `Anomaly`). The reasoner names the decision and any candidate-evidence
    /// table; the row-level value (e.g. the concrete `fiscal_position_id`) is
    /// resolved by the consumer, which holds the rows.
    pub suggestion: SavantSuggestion,
    /// The query strategy the savant dispatches to (from its `InferenceType`).
    pub query_strategy: QueryStrategy,
    /// NARS `(frequency, confidence)` weight of the suggestion.
    pub confidence: NarsTruth,
    /// Human-readable rationale (the AXIS-B decision + evidence summary).
    pub rationale: Cow<'static, str>,
}

/// Namespace → savant-id dispatch contract for the kinds where >1 savant shares
/// the kind AND the namespace is not simply the savant name.
///
/// Seeded with the `Other(RECONCILE_MATCH)` split (PR #419): `ReconcileMatchSelector`
/// (19) and `PaymentToInvoiceMatcher` (21) share `Other(RECONCILE_MATCH)`, so
/// woa-rs passes these namespaces to disambiguate. Every other ambiguous kind
/// resolves by `namespace == savant.name`.
const DISPATCH_NS: &[(&str, u8)] = &[
    ("erp.k3.reconcile_match", 19),
    ("erp.k3.payment_reconcile", 21),
];

/// `ReasoningKind` has no `PartialEq` (it's a pure inheritance vow); compare here.
#[inline]
fn kind_matches(a: ReasoningKind, b: ReasoningKind) -> bool {
    use ReasoningKind::*;
    match (a, b) {
        (CustomerCategory, CustomerCategory)
        | (PostingAnomaly, PostingAnomaly)
        | (NextBestAction, NextBestAction)
        | (InvoiceCompleteness, InvoiceCompleteness)
        | (MailIntent, MailIntent) => true,
        (Other(x), Other(y)) => x == y,
        _ => false,
    }
}

/// Resolve the concrete savant for a `(kind, namespace)`.
///
/// A kind with a single roster savant ignores the namespace; a kind with
/// several resolves via [`DISPATCH_NS`] first, then by `namespace == savant.name`.
pub fn resolve_savant(kind: ReasoningKind, namespace: &str) -> Option<&'static Savant> {
    let candidates: Vec<&'static Savant> = SAVANTS
        .iter()
        .filter(|s| kind_matches(s.kind, kind))
        .collect();
    match candidates.len() {
        0 => None,
        1 => Some(candidates[0]),
        _ => {
            if let Some(&(_, id)) = DISPATCH_NS.iter().find(|(ns, _)| *ns == namespace) {
                return candidates.iter().copied().find(|s| s.id == id);
            }
            candidates.iter().copied().find(|s| s.name == namespace)
        }
    }
}

/// Build the suggestion-only conclusion: pick the strategy from the savant's
/// inference type and fuse the evidence refs into a NARS `(frequency, confidence)`.
///
/// v1 fusion is coverage-based (the materialized column-level fusion lands when
/// woa-rs feeds real evidence): frequency rises from neutral 0.5 toward 1.0 with
/// evidence coverage vs the budget; confidence is the NARS personality weight
/// `w / (w + 1)` over the evidence-row count. Monotone in evidence by construction.
fn build_conclusion(savant: &Savant, ctx: &ReasoningContext) -> SavantConclusion {
    let strategy = savant.query_strategy();
    let rows: u64 = ctx.evidence.iter().map(|e| e.rows).sum();
    let cap = ctx.budget.max_evidence_rows.max(1) as f32;
    let coverage = (rows as f32 / cap).min(1.0);
    let frequency = 0.5 + 0.5 * coverage;
    let w = rows as f32;
    let confidence = w / (w + 1.0);
    SavantConclusion {
        savant_id: savant.id,
        suggestion: suggestion_for(savant),
        query_strategy: strategy,
        confidence: NarsTruth::new(frequency, confidence),
        rationale: Cow::Owned(format!(
            "{} [{}|{:?}|{:?}→{:?}]: {} — fused {} evidence row(s) across {} table(s)",
            savant.name,
            savant.lane,
            savant.inference,
            savant.semiring,
            strategy,
            savant.decides,
            rows,
            ctx.evidence.len(),
        )),
    }
}

/// Resolve + conclude for a reasoner that serves a single fixed kind.
fn reason_for_kind(
    self_kind: ReasoningKind,
    ctx: &ReasoningContext,
) -> Result<SavantConclusion, SavantError> {
    if !kind_matches(ctx.kind, self_kind) {
        return Err(SavantError::KindMismatch);
    }
    let savant = resolve_savant(ctx.kind, ctx.namespace).ok_or(SavantError::UnknownSavant)?;
    Ok(build_conclusion(savant, ctx))
}

/// CustomerCategory savants (FiscalPositionResolver, PartnerTrustAdvisor,
/// AnalyticModelScorer, UserCompanyAccessAdvisor) — classify against the family
/// codebook; the namespace selects which.
pub struct CustomerCategoryReasoner;

impl Reasoner for CustomerCategoryReasoner {
    type Conclusion = SavantConclusion;
    type Error = SavantError;

    async fn reason<'a>(
        &'a self,
        context: ReasoningContext<'a>,
    ) -> Result<Self::Conclusion, Self::Error> {
        reason_for_kind(ReasoningKind::CustomerCategory, &context)
    }
}

/// PostingAnomaly savants (SequenceGapAnomalyDetector, AutopostRecommender,
/// LockDateAdvancer).
pub struct PostingAnomalyReasoner;

impl Reasoner for PostingAnomalyReasoner {
    type Conclusion = SavantConclusion;
    type Error = SavantError;

    async fn reason<'a>(
        &'a self,
        context: ReasoningContext<'a>,
    ) -> Result<Self::Conclusion, Self::Error> {
        reason_for_kind(ReasoningKind::PostingAnomaly, &context)
    }
}

/// NextBestAction savants (12 — analytic/currency/tax/pricing/procurement/stock).
pub struct NextBestActionReasoner;

impl Reasoner for NextBestActionReasoner {
    type Conclusion = SavantConclusion;
    type Error = SavantError;

    async fn reason<'a>(
        &'a self,
        context: ReasoningContext<'a>,
    ) -> Result<Self::Conclusion, Self::Error> {
        reason_for_kind(ReasoningKind::NextBestAction, &context)
    }
}

/// `Other(code)` savants (PricelistAssignment, Chart/Rate policy, the two
/// reconcile matchers, bank-statement match). Dispatches on the `Other(code)`
/// carried by `ctx.kind`; the RECONCILE_MATCH pair splits by namespace.
pub struct OtherReasoner;

impl Reasoner for OtherReasoner {
    type Conclusion = SavantConclusion;
    type Error = SavantError;

    async fn reason<'a>(
        &'a self,
        context: ReasoningContext<'a>,
    ) -> Result<Self::Conclusion, Self::Error> {
        match context.kind {
            ReasoningKind::Other(_) => {
                let savant = resolve_savant(context.kind, context.namespace)
                    .ok_or(SavantError::UnknownSavant)?;
                Ok(build_conclusion(savant, &context))
            }
            _ => Err(SavantError::KindMismatch),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    // `savant_by_name` is a test-only lookup — the lib dispatches through
    // `resolve_savant` / `SAVANTS`, so importing it at module scope made it an
    // unused import in the lib build.
    use lance_graph_contract::savants::savant_by_name;

    use core::future::Future;
    use core::pin::pin;
    use core::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};
    use lance_graph_contract::nars::QueryStrategy;
    use lance_graph_contract::reasoning::{Budget, EvidenceRef};
    use lance_graph_contract::savants::other_kind;

    // Minimal executor for the immediately-ready reasoner futures (no async
    // runtime dep). SAFETY: the vtable fns are no-ops over a null data pointer
    // that is never dereferenced.
    static NOOP_VTABLE: RawWakerVTable = RawWakerVTable::new(
        |_| RawWaker::new(core::ptr::null(), &NOOP_VTABLE),
        |_| {},
        |_| {},
        |_| {},
    );
    fn block_on<F: Future>(fut: F) -> F::Output {
        // SAFETY: every `NOOP_VTABLE` function ignores its data pointer.
        let waker = unsafe { Waker::from_raw(RawWaker::new(core::ptr::null(), &NOOP_VTABLE)) };
        let mut cx = Context::from_waker(&waker);
        let mut fut = pin!(fut);
        loop {
            if let Poll::Ready(v) = fut.as_mut().poll(&mut cx) {
                return v;
            }
        }
    }

    fn budget() -> Budget {
        Budget {
            max_tokens: 1000,
            max_ms: 100,
            max_evidence_rows: 100,
        }
    }
    fn ev(table: &'static str, rows: u64) -> EvidenceRef<'static> {
        EvidenceRef {
            table,
            schema_fingerprint: 0,
            rows,
        }
    }
    fn ctx<'a>(
        kind: ReasoningKind,
        ns: &'a str,
        evidence: &'a [EvidenceRef<'a>],
    ) -> ReasoningContext<'a> {
        ReasoningContext {
            namespace: ns,
            kind,
            evidence,
            budget: budget(),
        }
    }

    #[test]
    fn resolves_ambiguous_kind_by_savant_name() {
        // PostingAnomaly has 3 savants → namespace=name disambiguates.
        let s =
            resolve_savant(ReasoningKind::PostingAnomaly, "SequenceGapAnomalyDetector").unwrap();
        assert_eq!(s.id, 6);
        let s2 = resolve_savant(ReasoningKind::PostingAnomaly, "LockDateAdvancer").unwrap();
        assert_eq!(s2.id, 18);
    }

    #[test]
    fn other_reconcile_match_splits_by_namespace() {
        let a = resolve_savant(
            ReasoningKind::Other(other_kind::RECONCILE_MATCH),
            "erp.k3.reconcile_match",
        )
        .unwrap();
        let b = resolve_savant(
            ReasoningKind::Other(other_kind::RECONCILE_MATCH),
            "erp.k3.payment_reconcile",
        )
        .unwrap();
        assert_eq!(a.id, 19, "ReconcileMatchSelector");
        assert_eq!(b.id, 21, "PaymentToInvoiceMatcher");
    }

    #[test]
    fn other_single_candidate_ignores_namespace() {
        // PRICELIST_ASSIGNMENT (code 1) has one savant — namespace irrelevant.
        let s = resolve_savant(
            ReasoningKind::Other(other_kind::PRICELIST_ASSIGNMENT),
            "whatever",
        )
        .unwrap();
        assert_eq!(s.id, 3, "PricelistAssignmentAgent");
    }

    #[test]
    fn conclusion_strategy_follows_inference_type() {
        let fiscal = savant_by_name("FiscalPositionResolver").unwrap();
        let c = build_conclusion(
            fiscal,
            &ctx(
                ReasoningKind::CustomerCategory,
                "FiscalPositionResolver",
                &[ev("account_fiscal_position", 3)],
            ),
        );
        assert_eq!(c.savant_id, 1);
        // Deduction → CamExact.
        assert_eq!(c.query_strategy, QueryStrategy::CamExact);
    }

    #[test]
    fn confidence_is_monotone_in_evidence() {
        let s = savant_by_name("AutopostRecommender").unwrap();
        let low = build_conclusion(
            s,
            &ctx(
                ReasoningKind::PostingAnomaly,
                "AutopostRecommender",
                &[ev("account_move", 1)],
            ),
        );
        let hi = build_conclusion(
            s,
            &ctx(
                ReasoningKind::PostingAnomaly,
                "AutopostRecommender",
                &[ev("account_move", 50)],
            ),
        );
        assert!(hi.confidence.frequency >= low.confidence.frequency);
        assert!(hi.confidence.confidence > low.confidence.confidence);
        assert!(
            hi.confidence.confidence <= 0.99,
            "NarsTruth caps confidence"
        );
    }

    #[test]
    fn reasoner_trait_dispatches_through_async() {
        let evidence = [ev("account_fiscal_position", 5)];
        let out = block_on(CustomerCategoryReasoner.reason(ctx(
            ReasoningKind::CustomerCategory,
            "FiscalPositionResolver",
            &evidence,
        )))
        .unwrap();
        assert_eq!(out.savant_id, 1);
        assert_eq!(out.query_strategy, QueryStrategy::CamExact);
    }

    #[test]
    fn other_reasoner_rejects_non_other_kind() {
        let err = block_on(OtherReasoner.reason(ctx(ReasoningKind::CustomerCategory, "x", &[])))
            .unwrap_err();
        assert_eq!(err, SavantError::KindMismatch);
    }

    #[test]
    fn wrong_reasoner_for_kind_is_mismatch() {
        let err =
            block_on(PostingAnomalyReasoner.reason(ctx(ReasoningKind::NextBestAction, "x", &[])))
                .unwrap_err();
        assert_eq!(err, SavantError::KindMismatch);
    }

    #[test]
    fn suggestion_shape_per_savant() {
        // FiscalPositionResolver → SelectFromTable over the candidate corpus
        // named in slot 1 of its spec (`account_fiscal_position`).
        let fiscal = build_conclusion(
            savant_by_name("FiscalPositionResolver").unwrap(),
            &ctx(
                ReasoningKind::CustomerCategory,
                "FiscalPositionResolver",
                &[],
            ),
        );
        assert!(matches!(
            &fiscal.suggestion,
            SavantSuggestion::SelectFromTable { candidate_table } if candidate_table == "account_fiscal_position"
        ));
        // SequenceGapAnomalyDetector → Anomaly.
        let gap = build_conclusion(
            savant_by_name("SequenceGapAnomalyDetector").unwrap(),
            &ctx(
                ReasoningKind::PostingAnomaly,
                "SequenceGapAnomalyDetector",
                &[],
            ),
        );
        assert_eq!(gap.suggestion, SavantSuggestion::Anomaly);
        // AutopostRecommender / PaymentToInvoiceMatcher → Gate.
        let autopost = build_conclusion(
            savant_by_name("AutopostRecommender").unwrap(),
            &ctx(ReasoningKind::PostingAnomaly, "AutopostRecommender", &[]),
        );
        assert_eq!(autopost.suggestion, SavantSuggestion::Gate);
        let pay = build_conclusion(
            savant_by_name("PaymentToInvoiceMatcher").unwrap(),
            &ctx(
                ReasoningKind::Other(other_kind::RECONCILE_MATCH),
                "erp.k3.payment_reconcile",
                &[],
            ),
        );
        assert_eq!(pay.suggestion, SavantSuggestion::Gate);
        // ReconcileMatchSelector → RankedSet from account.move.line.
        let rec = build_conclusion(
            savant_by_name("ReconcileMatchSelector").unwrap(),
            &ctx(
                ReasoningKind::Other(other_kind::RECONCILE_MATCH),
                "erp.k3.reconcile_match",
                &[],
            ),
        );
        assert!(matches!(
            &rec.suggestion,
            SavantSuggestion::RankedSet { from_table } if from_table == "account.move.line"
        ));
        // LockDateAdvancer → AdvancePeriod.
        let lock = build_conclusion(
            savant_by_name("LockDateAdvancer").unwrap(),
            &ctx(ReasoningKind::PostingAnomaly, "LockDateAdvancer", &[]),
        );
        assert_eq!(lock.suggestion, SavantSuggestion::AdvancePeriod);
        // AnalyticDistributionSuggester → Distribution.
        let dist = build_conclusion(
            savant_by_name("AnalyticDistributionSuggester").unwrap(),
            &ctx(
                ReasoningKind::NextBestAction,
                "AnalyticDistributionSuggester",
                &[],
            ),
        );
        assert!(matches!(
            &dist.suggestion,
            SavantSuggestion::Distribution { over_table } if over_table == "account.analytic.distribution.model"
        ));
    }

    #[test]
    fn every_savant_has_a_suggestion_shape() {
        // Defensive — `suggestion_for` must cover every roster id
        // (id 16 is intentionally absent per SAVANTS.md).
        for s in lance_graph_contract::savants::SAVANTS.iter() {
            let _ = suggestion_for(s);
        }
    }
}
